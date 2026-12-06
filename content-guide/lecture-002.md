**Lecture 2（PMPP 第 1–3 章精讲）**是整套 GPU MODE 课程从“会调用 PyTorch 算子”迈向“具备 GPU 微架构级编程直觉”的分水岭。本精学指南彻底拆解课件背后被高度压缩的硬件机制与数学推导：从功耗墙与 CPU/GPU 硅片面积博弈出发，严格推导 1D/2D/3D 线程线性化、`cdiv` 网格配置、32B 内存扇区合并访存（Coalescing）、AoS（HWC）与 SoA（CHW）总线利用率差异，以及朴素 2D 模板滤波（`mean_filter`）和朴素矩阵乘（`MatrixMulKernel`）的 HBM 带宽放大瓶颈，为后续 Lecture 4–5 的 Shared Memory 分块优化建立精确的量化基线。

---

## 一、系统定位与学习地图

在现代 AI 算子全栈中，Lecture 2 负责打通**逻辑张量坐标空间**到**物理硬件执行与访存单元**的第一层映射：

```text
[PyTorch Tensor: (C, H, W) / (H, W, C)]
        │  strides + data_ptr<T>()
        ▼
[CUDA Grid / Block / Thread 3D 坐标: (blockIdx, threadIdx)]
        │  硬件线性化 → 32-thread Warp 划分
        ▼
[SM Warp Scheduler + 256 KiB Register File (零开销上下文切换隐藏 HBM 延迟)]
        │  LDG/STG 全局访存指令 → 32B Memory Sector 事务合并
        ▼
[L1/TEX Cache (128B Line) ──► L2 Cache (32B Sector) ──► HBM DRAM (高带宽、高延迟)]
```

- **承上（衔接 Lecture 1）**：Lecture 1 展示了如何用 `load_inline` 编译 CUDA 核函数并用 Profiler 度量耗时；Lecture 2 给出构成这些核函数的核心编程原语（`__global__`、网格维度、边界检查、多维寻址与错误捕获）。
- **启下（铺垫 Lecture 4–5 & 8）**：本讲末尾的 `mean_filter`（窗口复用因子 $K^2 = 289$）与 `MatrixMulKernel`（算术强度仅 $0.25\ \text{FLOP/Byte}$）刻意暴露了**纯全局显存访问的带宽墙**，直接引出后续课程的 Shared Memory Tiling、Warp 调度与 Occupancy 调优。

---

## 二、硬件微架构深剖：低延迟 CPU vs 高吞吐 GPU

### 2.1 功耗墙的物理公式与并行化必然性

Slide 4 展示的 2003 年 CPU 主频停滞（The Power Wall）并非工艺偶然，而是 CMOS 动态功耗方程的直接物理约束：

$$P_{\text{dyn}} = \alpha \cdot C_{\text{eff}} \cdot V_{dd}^2 \cdot f$$

其中 $\alpha$ 为电路翻转活动因子，$C_{\text{eff}}$ 为等效开关电容，$V_{dd}$ 为供电电压，$f$ 为时钟频率。2003 年前，**登纳德缩放定律（Dennard Scaling）**允许随晶体管尺寸缩小同步降低 $V_{dd}$，从而在恒定功率密度下不断提高 $f$。当栅极氧化层逼近原子厚度、亚阈值漏电流（Static Leakage Power）激增后，$V_{dd}$ 无法继续等比下降；若强行将频率提升 $k$ 倍，通常还需略微抬升 $V_{dd}$ 以满足时序收敛，导致动态功耗以接近 $k^3$ 的速率暴涨，远超风冷/液冷芯片封装的热设计功耗（TDP）极限。

在固定功耗预算 $P$ 下，硬件架构师只能转向**降低单核频率/复杂度、大幅增加并行运算单元数量**：将频率略微降低至 $f' < f$，换取更低的工作电压 $V'_{dd}$，由此节省的功耗可部署数倍乃至数十倍的算术逻辑单元（ALU），实现单位瓦特下的最大吞吐量（FLOPS/Watt）。

### 2.2 晶体管面积预算的根本分化

CPU 与 GPU 并非“快与慢”的差异，而是面向两种截然不同优化目标的硅片面积分配方案：

| 微架构子系统 | 低延迟导向 CPU（Latency-Oriented） | 高吞吐导向 GPU（Throughput-Oriented） | 硬件工程后果 |
| :--- | :--- | :--- | :--- |
| **设计核心目标** | 最小化**单条指令流**的端到端执行时间 | 最大化**海量独立线程**的聚合执行吞吐 | 少量线程任务在 GPU 上极慢，大规模数据并行在 GPU 上快 10–100× |
| **控制逻辑（Control）** | 占据大面积：深度超标量、乱序执行引擎（OoO）、重排序缓冲区（ROB）、复杂动态分支预测器 | 极度精简：顺序发射（In-order）、无复杂分支预测、按 32 线程 **Warp** 共享取指与译码单元（SIMT） | GPU 省下海量控制晶体管，全部投入 FP32/INT32/Tensor Core 运算阵列 |
| **片上缓存（Cache）** | 大容量多级层次缓存（每核数百 KiB–数 MiB L1/L2 + 数十至数百 MiB 共享 L3）以降低平均访存延迟 | 相对较小的 L1/Shared Memory（如 H100 单 SM 共 256 KiB）+ 面向带宽聚合的 L2 | GPU 缓存主要用于**空间合并与块内数据复用**，而非像 CPU 那样靠大缓存吞下整个工作集 |
| **寄存器文件（Register File）** | 物理寄存器较少（数百个），线程上下文切换需将状态压入内存（开销数千周期） | 单 SM 配备高达 **256 KiB（65,536 个 32-bit 寄存器）**，同时常驻多达 64 个 Warp（2048 线程） | **零周期硬件上下文切换**：当 Warp A 因 HBM 读请求（~400 周期）停顿时，Warp Scheduler 下一拍立即发射就绪的 Warp B |
| **内存子系统** | DDR5（低延迟，单路带宽 ~60–100 GB/s） | HBM2e/HBM3/HBM3e（延迟较高，但通过极宽位宽如 5120-bit 实现 **2.0–8.0 TB/s** 极高带宽） | GPU 依赖**线程级并行（TLP）**填满 HBM 流水线，隐藏数百周期访问延迟 |

<div class="callout" markdown="1">
**核心硬件直觉：Latency Hiding（延迟隐藏）的定量条件**

根据利特尔法则（Little's Law），要让 GPU 显存总线持续跑满而不发生算力空转，全芯片同时在飞（in-flight）的未完成访存数据量必须满足：

$$\text{In-Flight Bytes} \ge \text{HBM Bandwidth} \times \text{HBM Latency}$$

以 NVIDIA H100 为例（$\text{BW} = 3.35\ \text{TB/s}$，典型 HBM 访存延迟 $L \approx 400\ \text{ns}$）：

$$\text{In-Flight Bytes} \ge 3.35 \times 10^{12}\ \text{B/s} \times 400 \times 10^{-9}\ \text{s} \approx 1.34\ \text{MB}$$

均摊到 132 个 SM 上，每个 SM 必须时刻保持约 **10 KiB** 的未完成访存请求在途！如果仅启动几个线程块，SM 上没有足够的活跃 Warp 可供切换，流水线将几乎全程处于 `Long Scoreboard Stall` 等待状态——这就是 Slide 5 强调“*programs with few threads perform poorly on GPUs*”的底层硬件原因。
</div>

### 2.3 阿姆达尔定律与 PCIe 传输占比的致命制约

若程序总工作量归一化为 $1$，其中可并行比例为 $p$，串行不可并行比例为 $1 - p$，在并行部分获得 $N$ 倍加速时，完整加速比公式为：

$$S(N) = \frac{1}{(1 - p) + \frac{p}{N}} < \frac{1}{1 - p}$$

在 Slide 12 的朴素向量加法（`vector_addition.cu`）中，除了 GPU 核函数执行时间 $T_{\text{kernel}}$，还包含两次 H2D 拷贝（`A`, `B`）与一次 D2H 拷贝（`C`）。对比总线带宽即可看出端倪：

- **PCIe Gen4 x16 有效双向带宽**：单向约 $25\ \text{GB/s}$；
- **H100 HBM3 显存带宽**：$3{,}350\ \text{GB/s}$（PCIe 的 **$134\times$**）。

对长度为 $n$ 的 FP32 向量加法（总字节数 $3 \times 4n = 12n\ \text{Bytes}$）：

$$T_{\text{PCIe}} \approx \frac{12n}{25\ \text{GB/s}}, \qquad T_{\text{kernel}} \approx \frac{12n}{3350\ \text{GB/s}}$$

此时核函数计算仅占端到端耗时的 $\frac{25}{3350 + 25} \approx 0.74\%$，超过 **99.2%** 的时间浪费在 PCIe 数据搬运上！因此 Slide 12 特别强调：**工程中必须将张量长期驻留在 GPU 显存中**，连续调度数十上百个算子（例如整个 Transformer Layer 甚至完整训练 Step），把 PCIe 传输摊薄至可忽略比例。

---

## 三、多维线程线性化与 `cdiv` 网格配置数学

### 3.1 硬件级线程线性化与 Warp 划分规则

CUDA 允许程序员以 1D/2D/3D 逻辑坐标系声明线程块 `dim3(Bx, By, Bz)`，但 SM 硬件调度器在将线程切分为 **32 线程 Warp** 时，严格遵循**$x$ 维变化最快、$y$ 维次之、$z$ 维最慢**的确定性线性化公式：

$$\text{tid}_{\text{linear}} = \text{threadIdx.x} + \text{blockDim.x} \cdot \text{threadIdx.y} + (\text{blockDim.x} \cdot \text{blockDim.y}) \cdot \text{threadIdx.z}$$

$$\text{warpId} = \left\lfloor \frac{\text{tid}_{\text{linear}}}{32} \right\rfloor, \qquad \text{laneId} = \text{tid}_{\text{linear}} \bmod 32$$

这一公式直接决定了**同一 Warp 内 32 个线程在张量上的空间分布**：

- 在 `rgb_to_grayscale` 中，`blockDim = (16, 16, 1)`，单块共 256 线程（8 个 Warp）：
  - **Warp 0**（`tid = 0..31`）包含 `row_local = 0, col_local = 0..15`（前 16 个线程，Half-Warp 0）和 `row_local = 1, col_local = 0..15`（后 16 个线程，Half-Warp 1）。
- 在 `mean_filter` 中，`blockDim = (16, 16, 3)`，单块共 768 线程（24 个 Warp）：
  - **Warp 0..7** 全部属于 `channel = 0`（R 通道）；
  - **Warp 8..15** 全部属于 `channel = 1`（G 通道）；
  - **Warp 16..23** 全部属于 `channel = 2`（B 通道）。
  - 同一 Warp 内的所有 32 个线程始终落在**同一个颜色平面**内，不发生跨通道分裂。

### 3.2 `cdiv(a, b)` 向上取整推导与整数溢出陷阱

为了让线程网格完全覆盖不能被块大小 $B$ 整除的任意维度 $N$，本讲三个工程文件都定义了向上取整函数：

```cuda
inline unsigned int cdiv(unsigned int a, unsigned int b) {
    return (a + b - 1) / b;
}
```

**数学证明**：设 $a = q \cdot b + r$，其中 $q \ge 0$，$0 \le r \le b - 1$。
- 若 $r = 0$（整除）：$\left\lfloor \frac{qb + b - 1}{b} \right\rfloor = q + \left\lfloor \frac{b-1}{b} \right\rfloor = q = \lceil a / b \rceil$。
- 若 $1 \le r \le b - 1$（有余数）：$b \le r + b - 1 \le 2b - 2 < 2b$，故 $\left\lfloor \frac{qb + r + b - 1}{b} \right\rfloor = q + 1 = \lceil a / b \rceil$。

在 1D 场景下，最后一个 Block 中会有 $B - (N \bmod B)$ 个越界线程（当 $N \bmod B \ne 0$，最多浪费 $B - 1$ 个线程）；在 2D 图像场景下，最右侧整列 Block 与最底部整行 Block 存在越界线程，必须通过 `if (col < width && row < height)` 拦截。

**边界与溢出注意事项**：
1. 当 `a == 0` 时，`(0 + b - 1) / b == 0`，结果安全；
2. 当 `a` 极大接近 `UINT_MAX`（$2^{32} - 1$）时，`a + b - 1` 会发生无符号 32 位整数回绕溢出。工业级内核（如 PyTorch ATen / CUTLASS）通常使用无溢出写法 `a == 0 ? 0 : (a - 1) / b + 1` 或升格为 `uint64_t`。

### 3.3 官方源码中的三个隐蔽工程陷阱（Bug Traps）

逐行审查 `lecture_002/` 官方源码，可以发现三个极易在实际生产环境中踩坑的经典细节：

1. **陷阱一：`mean_filter_kernel.cu` 的 1024 线程硬上限崩溃**
   ```cuda
   dim3 threads_per_block(16, 16, channels);
   ```
   当输入为 3 通道 RGB 图像时，$16 \times 16 \times 3 = 768 \le 1024$，核函数正常启动；当输入为 4 通道 RGBA 时，$16 \times 16 \times 4 = 1024$，刚好踩线；**一旦输入特征图 `channels >= 5`（如多光谱图像或 CNN 中间层激活张量），$16 \times 16 \times 5 = 1280 > 1024$，内核启动立即失败并返回 `cudaErrorInvalidConfiguration`**。此外，768 线程/块在单 SM 最大 2048 线程的 Ampere/Hopper 架构上，每 SM 最多仅能驻留 $\lfloor 2048 / 768 \rfloor = 2$ 个 Block（1536 线程），直接锁死了 75% 的理论最大占用率（Occupancy）。
   - **修复方案**：保持 `dim3 threads_per_block(16, 16)`（或 `(32, 8)`，均整除 2048 实现 100% 占用率），将通道维度放到网格的 $z$ 维：`dim3 number_of_blocks(cdiv(width, 16), cdiv(height, 16), channels)`，核内改用 `int channel = blockIdx.z;`。

2. **陷阱二：`rgb_to_grayscale.py` 的 `.permute()` 步长（Stride）契约隐患**
   ```python
   x = read_image("Grace_Hopper.jpg").permute(1, 2, 0).cuda()
   ```
   `read_image` 返回连续的 `(C, H, W)` 张量，物理步长为 `(H*W, W, 1)`。调用 `.permute(1, 2, 0)` 后逻辑形状变为 `(H, W, C)`，但物理内存并未重排，步长变为非连续的 `(W, 1, H*W)`。此处代码碰巧能够正确运行，是因为 CPU → GPU 的 `.cuda()` 对 3D 非连续张量隐式触发了连续化拷贝。**但若张量原本已在 GPU 上再调用 `.permute(1, 2, 0)`，或者传入了一个非连续视图，底层 `image.data_ptr<unsigned char>()` 将直接按 CHW 字节流读取并被内核当成 HWC 解析，产生严重花屏且无任何报错！**
   - **修复方案**：C++ 绑定层必须强制校验 `TORCH_CHECK(image.is_contiguous(), "Input tensor must be contiguous")`（或主动执行 `image = image.contiguous()`），并且用 `TORCH_CHECK` 替换标准 C `assert`（Release 构建编译加 `-DNDEBUG` 时 `assert` 会被直接抹除）。

3. **陷阱三：异步错误检查与 PyTorch CUDA Stream 同步**
   - `vector_addition.cu` 在核启动后连调两行：
     - `gpuErrchk(cudaPeekAtLastError())`：捕获**同步启动配置错误**（如超过 1024 线程/块、共享内存超限、非法网格维度）；
     - `gpuErrchk(cudaDeviceSynchronize())`：阻塞 Host 等待核执行结束，捕获**异步运行期错误**（如数组越界导致的 `cudaErrorIllegalAddress`）。注意生产代码中不应在每次核启动后插入 `cudaDeviceSynchronize()`，否则会摧毁 CPU/GPU 异步发射流水线。
   - `grayscale_kernel.cu` 与 `mean_filter_kernel.cu` 正确使用了 `torch::cuda::getCurrentCUDAStream()` 与 `C10_CUDA_KERNEL_LAUNCH_CHECK()`：若省略显式 Stream 参数，核函数会被发射到默认流（Stream 0），与 PyTorch 在非默认流上异步执行的算子或显存分配器产生静默数据竞争（Data Race）。

---

## 四、硬件级合并访存（Memory Coalescing）：为何 `threadIdx.x` 必须绑定连续列维

### 4.1 32B Memory Sector 与 128B Cache Line 事务机制

现代 NVIDIA GPU（Volta / Ampere / Hopper / Blackwell）的全局显存访问并非按单个字节向 HBM 发起独立请求，而是以 **Warp（32 个线程）** 为执行粒度，由 SM 的 Load/Store Unit（LSU）将同拍 32 个线程生成的有效地址合并为最少数量的 **32-Byte 内存扇区（Memory Sectors）**事务（4 个连续 32B 扇区构成 1 条 128B L1 Cache Line）：

- 若一个 Warp 内 32 个线程访问连续的 32 个 `float`（128 字节，且首地址按 128B 对齐）：仅触发 **4 个 32B 扇区**（1 条 128B Cache Line），总线有效载荷率 **100%**。
- 若一个 Warp 内 32 个线程访问连续的 32 个 `uint8`（32 字节，按 32B 对齐）：仅触发 **1 个 32B 扇区**，总线有效载荷率 **100%**。
- 反之，若线程地址呈大步长跳跃分布（Strided Access），落在互不相同的 32B 扇区中，硬件被迫为每个被触及的扇区分别传输完整 32 字节——即使该扇区里只有 1 字节或 4 字节是有效数据，其余 28–31 字节全部浪费！

### 4.2 ASCII 硬件图解：2D Block 到行主序内存的合并 vs 跨步灾难

对比两种 2D 索引写法（设图像行主序宽度 `W = 1024`，单像素 `uint8` 或 `float`，`blockDim = (32, 8)`）：

```text
正确映射：col = blockIdx.x * blockDim.x + threadIdx.x  (x 沿列连续)
          row = blockIdx.y * blockDim.y + threadIdx.y  (y 沿行步进)

  Warp 0 (threadIdx.y = 0, threadIdx.x = 0..31):
  lane:   0    1    2    3  ...  31
          │    │    │    │        │
          ▼    ▼    ▼    ▼        ▼
  Row 0: [0]  [1]  [2]  [3] ... [31]  [32] ... [1023]   ◄── 地址完全连续！
         └────────── 1 个 32B Sector (uint8) ────────┘       总线利用率 = 100%
         └────────── 4 个 32B Sector (fp32)  ────────┘

──────────────────────────────────────────────────────────────────────────

错误转置映射：row = blockIdx.x * blockDim.x + threadIdx.x  (x 沿行跨步！)
              col = blockIdx.y * blockDim.y + threadIdx.y

  Warp 0 (threadIdx.y = 0, threadIdx.x = 0..31):
  lane 0  ──► Row 0,  Col 0  → Addr =  0 * 1024 + 0  → Sector #0   (仅用 1B/32B)
  lane 1  ──► Row 1,  Col 0  → Addr =  1 * 1024 + 0  → Sector #32  (仅用 1B/32B)
  lane 2  ──► Row 2,  Col 0  → Addr =  2 * 1024 + 0  → Sector #64  (仅用 1B/32B)
    ...
  lane 31 ──► Row 31, Col 0  → Addr = 31 * 1024 + 0  → Sector #992 (仅用 1B/32B)

  硬件被迫发起 32 次独立 32B Sector 事务（共 1024B）：
  - uint8 有效载荷率 =  32B / 1024B =  3.125%  (带宽浪费 32×！)
  - fp32  有效载荷率 = 128B / 1024B = 12.500%  (带宽浪费  8×！)
```

这就是所有 2D/3D CUDA 内核（包括 `rgb_to_grayscale`、`mean_filter` 与 `MatrixMulKernel`）中铁打不动的黄金定律：**必须把 `threadIdx.x` 映射到物理内存中 stride 为 1（最小步长）的维度！**

### 4.3 定量推导：AoS 交错 HWC（`rgb_to_grayscale`）vs SoA 平面 CHW（`mean_filter`）总线效率

本讲两个图像处理项目恰好分别采用了两种截然不同的多通道内存布局，且均以 Grace Hopper 肖像为输入：

![Grace Hopper 测试输入（HWC 交错 AoS 布局：每像素 R,G,B 紧邻存放，相邻线程加载同一通道时步长为 3 字节）](/assets/images/l002_rgb_to_grayscale_Grace_Hopper.jpg)

![Grace Hopper 测试输入（CHW 平面 SoA 布局：R/G/B 各自构成连续平面，同通道相邻像素步长为 1 字节）](/assets/images/l002_mean_filter_Grace_Hopper.jpg)

我们来精确计算**单个 32 线程 Warp** 在这两种布局下的访存事务与总线效率（假设图像行首地址按 32B 对齐）：

#### 情况 A：`rgb_to_grayscale_kernel` — 交错 HWC（AoS，`blockDim = (16, 16)`）

核函数连续执行三条 1 字节加载指令：
```cuda
unsigned char r = input[inputOffset + 0]; // 步长 3B
unsigned char g = input[inputOffset + 1]; // 步长 3B
unsigned char b = input[inputOffset + 2]; // 步长 3B
```
由于 `blockDim.x = 16`，单个 32 线程 Warp 被拆成**上下两行各 16 个像素**：
- **Half-Warp 0（Row $y$, `col = 0..15`）**：16 个线程所需的全部 RGB 字节占据 $16 \times 3 = 48$ 字节连续区间 `[0..47]`，恰好跨越 **2 个 32B Sector**（`[0..31]` 与 `[32..63]`，共 64B）。
- **Half-Warp 1（Row $y+1$, `col = 0..15`）**：同样占据 48 字节，跨越 **2 个 32B Sector**（共 64B）。
- **指令级效率 vs 缓存合并效果**：
  - 单看第一条指令 `r = input[3*k + 0]`：Half-Warp 0 读取地址 `{0, 3, 6, ..., 45}`，覆盖 2 个 32B Sector（64B），单条指令仅利用其中 16B（25%）。紧接着的 `g` 和 `b` 两条指令落入**相同的 2 个 L1 Cache Line / Sector**，在 L1/L2 缓存命中，不会向 HBM 重复请求。
  - **合并三通道后的总 HBM 有效载荷率**：全 Warp 真正需要 $32 \times 3 = 96\ \text{Bytes}$，实际从 HBM 拉取 $4 \times 32 = 128\ \text{Bytes}$（若行宽 `3 * width` 未按 32B 对齐，跨界可能触发 5–6 个 Sector 即 160–192B），因此总线利用率仅 **50%–75%**，且每线程发射了 **3 条标量字节加载指令**（`LDG.E.U8`），加重了指令发射与 LSU 队列压力。
  - **写回阶段（`output[row * width + col]`）**：Half-Warp 0 写 16B（触发 1 个 32B Sector），Half-Warp 1 写 16B（触发 1 个 32B Sector），写事务有效载荷率同样仅为 **50%**。

#### 情况 B：`mean_filter_kernel` — 平面 CHW（SoA，`blockDim = (16, 16, 3)` vs `blockDim = (32, 8, 1)`）

核函数按平面通道读取 `input[baseOffset + curRow * width + curCol]`，同通道内相邻列步长严格为 **1 字节**：
- **原版 `blockDim = (16, 16, 3)`**：每 Warp 含上下两行各 16 字节。每次迭代读取两行各 16B，落入 2 个互不相邻的 32B Sector（共 64B），有效载荷率为 $32 / 64 = \mathbf{50\%}$（若 `curCol` 起始偏移未对齐 32B，每半 Warp 甚至跨 2 个 Sector，全 Warp 触发 4 个 Sector = 128B，有效率跌至 **25%**）。
- **优化块形状为 `blockDim = (32, 8)`（且 `gridDim.z = channels`）**：单 Warp 全部 32 个线程位于**同一行连续 32 个像素**！在对齐位置仅触发 **1 个 32B Sector（有效率 100%）**；即便在模板滑动的非对齐偏移处，32 连续字节也至多跨 **2 个 32B Sector（有效率 $\ge 50\%$）**，吞吐与对齐鲁棒性全面优于 `16×16`！

| 内存布局与块配置 | 单像素步长 | 单 Warp 跨行数 | 理想对齐下 32B Sector 数 / 有效载荷 | 关键瓶颈与优化方向 |
| :--- | :--- | :--- | :--- | :--- |
| AoS HWC + `block(16,16)`（`rgb_to_grayscale`） | 3B（单通道） | 2 行（每行 16 像素） | 读 4 Sectors（96B/128B = 75%）；写 2 Sectors（32B/64B = 50%） | 3 次标量 `LDG.E.U8` 指令开销大；可改用 `block(32,8)` 或向量化加载 3 个 `uchar4`（12B = 4 像素） |
| SoA CHW + `block(16,16,3)`（`mean_filter` 原版） | 1B | 2 行（每行 16 像素） | 2 Sectors（32B/64B = 50%） | 半 Warp 浪费半个 Sector；且 `C > 4` 触发 1024 线程崩溃 |
| SoA CHW + `block(32,8)` + `grid.z=C`（优化版） | 1B | 1 行（32 连续像素） | **1 Sector（32B/32B = 100%）** | 完整对齐 32B Sector，支持任意通道数且 100% Occupancy |

---

## 五、2D Stencil Halo 边界数学与 HBM 带宽放大分析

### 5.1 ASCII 图解：2D Stencil Halo 区域重叠与 5 类边界截断

在 `mean_filter_kernel` 中，每个输出像素 `(row, col)` 需要读取以自身为中心、半径为 $r$、边长 $K = 2r + 1$ 的方形邻域。对于一个尺寸为 $B_x \times B_y$ 的线程块，该块内全部线程共同依赖的输入像素集合构成一个外扩 $r$ 圈 **Halo（光环/边界晕）** 的矩形，尺寸为 $(B_x + 2r) \times (B_y + 2r)$：

```text
          ◄──── r ────►◄────── Bx (输出 Tile 宽) ──────►◄──── r ────►
        ▲ ┌───────────┬────────────────────────────────┬───────────┐
        │ │  左上 Halo │          上边界 Halo            │  右上 Halo │
        r │  (r × r)  │           (r × Bx)             │  (r × r)  │
        ▼ ├───────────┼────────────────────────────────┼───────────┤
        ▲ │           │ ┌───┬───┬────────────────────┐ │           │
        │ │  左 Halo  │ │ P │ Q │   Block 输出像素    │ │  右 Halo  │
       By │ (By × r)  │ └───┴───┴────────────────────┘ │ (By × r)  │
        │ │           │  ↑   ↑                         │           │
        ▼ ├───────────┼──┼───┼─────────────────────────┼───────────┤
        ▲ │  左下 Halo │  │   │     下边界 Halo         │  右下 Halo │
        r │  (r × r)  │  │   │      (r × Bx)           │  (r × r)  │
        ▼ └───────────┴──┴───┴─────────────────────────┴───────────┘
                         └─相邻像素 P、Q 的 (2r+1)×(2r+1) 窗口高度重叠！
                           水平重叠率 = 2r / (2r + 1)
                           当 r = 8 (17×17) 时，相邻两像素窗口重叠 16/17 = 94.1%！
```

当输出像素靠近整张图像的四条边或四个角时（对应 Slide 30 / PMPP Figure 3.9 的 5 种边界情形），以 `(row, col)` 为中心的窗口会有一部分落出 `[0, height) × [0, width)` 之外。核函数通过条件判断 `curRow >= 0 && curRow < height && curCol >= 0 && curCol < width` 裁剪越界坐标，并用动态计数器 `pixels` 记录真实有效像素数：

$$\text{pixels}(row, col) = \big(\min(H - 1, row + r) - \max(0, row - r) + 1\big) \times \big(\min(W - 1, col + r) - \max(0, col - r) + 1\big)$$

- **图像内部像素**（距四边均 $\ge r$）：$\text{pixels} = (2r + 1)^2$（`r = 1` 时为 9，`r = 8` 时为 289）。
- **图像四角像素**（如 `(0, 0)`）：$\text{pixels} = (r + 1)^2$（`r = 1` 时为 4，`r = 8` 时为 81）。
- **Warp 分歧（Warp Divergence）代价**：仅处于图像边缘 $r$ 像素宽带内的少量 Block 会因上述 `if` 判断产生同一 Warp 内部分线程分支跳过累加；绝大多数内部 Block 的全部 32 个线程条件恒真，无分支分歧。

### 5.2 定量推导：朴素 `mean_filter` 的冗余全局访存放大（为 Shared Memory Tiling 铺路）

尽管 `mean_filter` 的实现极其简洁，但从存储层次视角看，朴素版本的**全局显存读指令放大效应极为惊人**：

1. **朴素版本单块全局读操作数**：每个线程独立执行 $(2r + 1)^2$ 次 `input[...]` 访问，单块（单通道 $B_x \times B_y$ 线程）共发出：
   $$N_{\text{naive}} = B_x \cdot B_y \cdot (2r + 1)^2$$
2. **数据复用下界（Shared Memory Tile + Halo 方案）**：若线程块先协同将覆盖整个 $(B_x + 2r) \times (B_y + 2r)$ 的输入块+Halo 一次性从 Global Memory 加载到片上 **Shared Memory**，经 `__syncthreads()` 同步后，全部 $(2r+1)^2$ 次邻域读取均在延迟仅 ~20 周期、带宽超 15 TB/s 的片上 SRAM 完成，则单块全局显存仅需读取：
   $$N_{\text{tiled}} = (B_x + 2r)(B_y + 2r)$$
3. **全局显存读次数理论缩减倍数（数据复用因子）**：
   $$R_{\text{stencil}} = \frac{N_{\text{naive}}}{N_{\text{tiled}}} = \frac{B_x B_y (2r + 1)^2}{(B_x + 2r)(B_y + 2r)}$$

代入 `mean_filter.py` 的实际运行参数 **`radius = 8`（$K = 17$）、`B_x = B_y = 16`** 进行精确核算：

- **朴素版本单块读取次数**：$16 \times 16 \times 17^2 = 256 \times 289 = \mathbf{73{,}984}$ 次全局内存读指令！
- **Tile + Halo 唯一输入字节数**：$(16 + 2 \times 8) \times (16 + 2 \times 8) = 32 \times 32 = \mathbf{1{,}024\ \text{Bytes}}$（仅占 **1 KiB Shared Memory**，不到 H100 单 SM 228 KiB 容量的 0.5%！）。
- **理论全局访存指令与流量缩减倍数**：
  $$R_{\text{stencil}} = \frac{73{,}984}{1{,}024} = \mathbf{72.25\times}$$
  即便考虑现代 GPU 的 L1/L2 Cache 能够自然吸收很大一部分重复访问，朴素核函数仍需发射多达 $289\times$ 的 `LDG` 地址计算与 Cache 查找指令，成为 LSU/L1 带宽受限算子；而在 Shared Memory 缓存与可分离卷积（Separable 1D Horizontal + 1D Vertical 滤波，将计算复杂度从 $O(K^2)$ 降至 $O(2K)$，在 $K=17$ 时再降 $8.5\times$）结合后，可获得数量级的端到端提速。

### 5.3 Slide 32 朴素矩阵乘法（`MatrixMulKernel`）的 Roofline 瓶颈诊断

Slide 32 给出的朴素方阵乘法（$M, N, P \in \mathbb{R}^{W \times W}$，FP32）：

```cuda
for (int k = 0; k < Width; ++k) {
    Pvalue += M[row * Width + k] * N[k * Width + col];
}
```

我们来精确计算它的**算术强度（Arithmetic Intensity, AI）**：
- 每次 `k` 循环执行 **1 次乘法 + 1 次加法 = 2 FLOPs**；
- 同时从 Global Memory 读取 1 个 `M` 元素（4 Bytes）与 1 个 `N` 元素（4 Bytes）= **8 Bytes**；
- 忽略循环结束时一次性的 4B 写回，该核函数的算术强度恒为：
  $$I_{\text{naive\_matmul}} = \frac{2W\ \text{FLOPs}}{8W\ \text{Bytes}} = \mathbf{0.25\ \text{FLOP/Byte}}$$

<div class="callout" markdown="1">
**Roofline 上限锁定：为什么朴素 Matmul 只能跑出不到 2% 的 GPU 算力？**

在 NVIDIA A100（FP32 非 Tensor Core 峰值 $19.5\ \text{TFLOPS}$，HBM2e 带宽 $2.04\ \text{TB/s}$）上，FP32 的硬件临界算术强度为 $I_{\text{ridge}} = \frac{19.5}{2.04} \approx 9.56\ \text{FLOP/Byte}$。

朴素 `MatrixMulKernel` 仅有 $0.25\ \text{FLOP/Byte}$，因此它能达到的**绝对理论性能上限**仅为：

$$\text{Perf}_{\max} = 0.25\ \text{FLOP/Byte} \times 2.04\ \text{TB/s} = \mathbf{510\ \text{GFLOPS}} \quad (\text{仅占 FP32 峰值的 } 2.6\%！)$$

这正是 **Lecture 4 & Lecture 5** 引入 **Shared Memory 分块（$T \times T$ Tiling）** 的直接动机：将 $M$ 与 $N$ 的 $T \times T$ 子块载入片上 Shared Memory 后，每个元素被块内线程复用 $T$ 次，算术强度线性放大 $T$ 倍至 $I_{\text{tiled}} = \frac{T}{4}\ \text{FLOP/Byte}$（如 $T = 32$ 时跃升至 $8\ \text{FLOP/Byte}$，逼近计算瓶颈）。
</div>

---

## 六、CUDA 编译链与异构执行模型速览

Slide 23 简述了 `nvcc` → PTX → SASS 编译链，在工程实践中理解这一两阶段架构至关重要：

1. **离线前端编译（`nvcc` → Host `.o` + PTX / CUBIN）**：`nvcc` 首先将 `.cu` 拆分为 Host 代码（交给宿主编译器如 `g++`/`clang++`）和 Device 代码（先降级为 LLVM IR / NVVM IR，再生成虚拟指令集 **PTX**）。通过 `-gencode arch=compute_80,code=sm_80` 等编译选项，既可直接嵌入针对目标架构的机器码 **CUBIN（SASS）**，也可保留 PTX 以支持未来更高代际架构的驱动 JIT 编译。
2. **PTX → SASS（`ptxas` 或驱动 JIT）**：PTX 拥有无限虚拟寄存器；`ptxas` 负责物理寄存器分配（若单线程超 255 寄存器则发生 **Register Spilling** 溢出到本地显存）、指令重排与控制码生成，产出 GPU 真实执行的 **SASS** 二进制码。
3. **Host-Device 异步并发与同步边界**：`kernel<<<...>>>(...)` 在 Host 端是非阻塞的（耗时仅数微秒的命令入队开销），随后 Host 继续执行后续 CPU 代码；而默认同步版本的 `cudaMemcpy` 会隐式等待同一流上前序核函数全部执行完毕后再开始传输。

<div class="callout" markdown="1">
**工程 Checklist：编写任何一个新 CUDA 核函数时的 5 项必检清单**

1. **连续维度对齐**：`threadIdx.x` 是否绑定到张量 stride 最小的连续维度？Block 的 `blockDim.x` 是否优先取 32 的倍数（至少 16）以保障 32B Sector 合并访存？
2. **双重边界防护**：是否同时校验了外层线程网格越界（`col < width && row < height`）与内层模板/归约访问越界（`curRow >= 0 && ...`）？
3. **线程块资源上限**：`blockDim.x * blockDim.y * blockDim.z <= 1024` 是否对所有合法输入尺寸恒成立（切勿把无界张量维度如 `channels` 直接塞入 `blockDim.z`）？
4. **张量契约校验**：PyTorch C++ 扩展入口是否显式校验了 `is_cuda()`、`dtype()` 与 `is_contiguous()`，并传入了 `torch::cuda::getCurrentCUDAStream()`？
5. **错误状态检查**：是否调用了 `C10_CUDA_KERNEL_LAUNCH_CHECK()`（PyTorch）或 `cudaPeekAtLastError()`（原生 CUDA C）以第一时间捕获配置错误？
</div>

---

## 七、深度推导与实战自测题

{% details 自测题 1：1080p RGB 图像的网格配置、边界浪费线程与 Sector 效率计算 %}
**题目**：给定一张分辨率为 $W = 1920, H = 1080$ 的平面 CHW（`uint8`）三通道图像，分别采用以下两种启动配置执行逐像素核函数：
- 方案 A：`blockDim = (16, 16, 3)`，`gridDim = (cdiv(W, 16), cdiv(H, 16), 1)`
- 方案 B：`blockDim = (32, 8, 1)`，`gridDim = (cdiv(W, 32), cdiv(H, 8), 3)`

请精确计算：(1) 两种方案的 `gridDim`、总启动线程数及因边界未整除浪费的无效线程数；(2) 单 SM（最大 2048 线程 / 32 Blocks）的理论最大线程占用率（Occupancy）；(3) 单 Warp 读取同一行连续像素时的 32B Sector 总线利用率。

**完整解答**：

1. **网格尺寸与无效线程核算**：
   - **方案 A**：
     - $\text{gridDim.x} = \lceil 1920 / 16 \rceil = 120$（整除），$\text{gridDim.y} = \lceil 1080 / 16 \rceil = \lfloor (1080 + 15) / 16 \rfloor = 68$（余数 $1080 - 67 \times 16 = 8$，底部每个块浪费 $16 - 8 = 8$ 行）。
     - 总启动线程数 $= 120 \times 68 \times (16 \times 16 \times 3) = 8{,}160 \times 768 = 6{,}266{,}880$。
     - 有效像素×通道数 $= 1920 \times 1080 \times 3 = 6{,}220{,}800$。
     - 浪费线程数 $= 1920 \times 8 \times 3 = 46{,}080$（占比 $0.735\%$）。
   - **方案 B**：
     - $\text{gridDim.x} = \lceil 1920 / 32 \rceil = 60$（整除），$\text{gridDim.y} = \lceil 1080 / 8 \rceil = 135$（**完全整除**，$135 \times 8 = 1080$！），$\text{gridDim.z} = 3$。
     - 总启动线程数 $= 60 \times 135 \times 3 \times 256 = 6{,}220{,}800$。
     - 浪费线程数 $= \mathbf{0}$！

2. **理论 SM 占用率（假设不受寄存器/共享内存限制）**：
   - **方案 A**：单块 768 线程，单 SM 最多驻留 $\lfloor 2048 / 768 \rfloor = 2$ 块 $= 1536$ 线程，理论最大占用率 $= 1536 / 2048 = \mathbf{75\%}$。
   - **方案 B**：单块 256 线程，单 SM 可驻留 $\lfloor 2048 / 256 \rfloor = 8$ 块 $= 2048$ 线程（且 $8 \le 32$ 块上限），理论最大占用率 $= \mathbf{100\%}$。

3. **32B Sector 总线效率（CHW `uint8`）**：
   - **方案 A**：单 Warp 由上下两行各 16 个连续字节组成；每行 16B 落入一个独立的 32B Sector（共占 2 个 Sector = 64B），有效载荷率 $= 32 / 64 = \mathbf{50\%}$。
   - **方案 B**：单 Warp 32 个线程在同一行连续访问 32 字节（且 $1920 = 60 \times 32$ 行首天然 32B 对齐），精确命中 **1 个 32B Sector**，有效载荷率 $= 32 / 32 = \mathbf{100\%}$。
{% enddetails %}

{% details 自测题 2：mean_filter 的 HBM 流量放大、Shared Memory 预算与多通道崩溃诊断 %}
**题目**：某视觉流水线将 Lecture 2 的 `mean_filter_kernel.cu` 应用于一张 8 通道特征图（`shape = (8, 512, 512)`，`dtype = uint8`），滤波半径设为 `radius = 4`（$9 \times 9$ 窗口）。
1. 直接调用原始 `mean_filter(x, 4)` 会发生什么？定位具体报错机制并给出修复代码片段。
2. 修复为 `blockDim = (16, 16)`、`gridDim.z = channels` 后，计算整张特征图在**朴素版本**下发出的全局内存读操作总字节数（不计边界截断近似），并与引入 **Shared Memory Tile + Halo** 后的唯一全局读字节数对比，求出复用倍率与单块 Shared Memory 占用字节数。

**完整解答**：

1. **崩溃诊断与修复**：
   - 原始代码构造 `dim3 threads_per_block(16, 16, channels)`，当 `channels = 8` 时单块线程数为 $16 \times 16 \times 8 = 2048 > 1024$，违反 CUDA 单块最大 1024 线程的硬件规格。
   - 启动核函数时 CUDA Runtime 拒绝入队并置位错误码 `cudaErrorInvalidConfiguration`（`invalid configuration argument`），紧接着被 `C10_CUDA_KERNEL_LAUNCH_CHECK()` 捕获并向 Python 抛出 `RuntimeError`。
   - **修复**：改为 2D 线程块 + 3D 网格，核内通道索引改取 `blockIdx.z`：
     ```cuda
     // Kernel 内：
     int channel = blockIdx.z;
     // Host 启动配置：
     dim3 threads_per_block(16, 16);
     dim3 number_of_blocks(cdiv(width, 16), cdiv(height, 16), channels);
     ```

2. **全局访存放大与 Shared Memory 空间预算**：
   - 窗口边长 $K = 2r + 1 = 9$，每像素需读取 $K^2 = 81$ 字节。
   - 特征图总元素数 $= 8 \times 512 \times 512 = 2{,}097{,}152$（2 MiB）。
   - **朴素版本总全局读请求量**（近似忽略边界少读项）：
     $$2{,}097{,}152 \times 81 = 169{,}869{,}312\ \text{Bytes} \approx \mathbf{162.0\ \text{MiB}}$$
   - **Shared Memory Tile + Halo 方案**：
     - 单块覆盖输出 $16 \times 16$，加上四周宽 $r = 4$ 的 Halo，单块需要缓存的共享内存区域尺寸为 $(16 + 8) \times (16 + 8) = 24 \times 24 = \mathbf{576\ \text{Bytes}}$（仅 0.56 KiB！）。
     - 全图共有 $32 \times 32 \times 8 = 8{,}192$ 个线程块，总全局读数据量为：
       $$8{,}192 \times 576 = 4{,}718{,}592\ \text{Bytes} = \mathbf{4.5\ \text{MiB}}$$
     - **全局读请求缩减倍率**：
       $$R_{\text{stencil}} = \frac{16 \times 16 \times 9^2}{24 \times 24} = \frac{20{,}736}{576} = \mathbf{36.0\times}$$
{% enddetails %}

{% details 自测题 3：结合 Amdahl 定律与 PCIe 带宽定量分析向量加法的端到端加速条件 %}
**题目**：设一台服务器配备：
- CPU 内存带宽 $B_{\text{CPU}} = 100\ \text{GB/s}$；
- GPU HBM 带宽 $B_{\text{GPU}} = 2{,}000\ \text{GB/s}$（A100 级别）；
- Host ↔ Device PCIe Gen4 x16 有效单向带宽 $B_{\text{PCIe}} = 25\ \text{GB/s}$。

假设要对长度 $n = 10^8$ 的 FP32 向量执行 $M$ 次连续的逐元素访存受限算子（每次算子读 2 个向量、写 1 个向量，合计 $12n$ 字节显存访问），且仅在最开始将 2 个输入向量 H2D 拷贝至 GPU（$8n$ 字节）、在全部 $M$ 次算子结束后将 1 个最终结果向量 D2H 拷回 CPU（$4n$ 字节）。
1. 当 $M = 1$（即 `vector_addition.cu` 的单次模式）时，计算 GPU 端到端耗时与 CPU 耗时的比值（加速比）。
2. $M$ 至少取多大整数时，GPU 端到端才能实现净加速（$\text{Speedup} > 1$）？当 $M \to \infty$ 时极限加速比是多少？

**完整解答**：

1. **耗时模型建立**（数据量 $4n = 0.4\ \text{GB}$，$12n = 1.2\ \text{GB}$）：
   - **CPU 总耗时**（$M$ 次连续算子均受限于 CPU DRAM 带宽）：
     $$T_{\text{CPU}}(M) = M \cdot \frac{12n}{B_{\text{CPU}}} = M \cdot \frac{1.2}{100} = 12M\ \text{ms}$$
   - **GPU 端到端总耗时**（固定 PCIe 拷贝开销 + $M$ 次 GPU 核函数执行）：
     $$T_{\text{PCIe}} = \frac{8n + 4n}{B_{\text{PCIe}}} = \frac{1.2}{25} = 48\ \text{ms}$$
     $$T_{\text{kernel}}(M) = M \cdot \frac{12n}{B_{\text{GPU}}} = M \cdot \frac{1.2}{2000} = 0.6M\ \text{ms}$$
     $$T_{\text{GPU}}(M) = 48 + 0.6M\ \text{ms}$$

2. **当 $M = 1$ 时**：
   $$\text{Speedup}(1) = \frac{12}{48 + 0.6} = \frac{12}{48.6} \approx \mathbf{0.247\times}$$
   即单次向量加法连拷贝带算，GPU 端到端反而比 CPU **慢了 $4\times$**！

3. **实现净加速的最小 $M$ 与极限加速比**：
   - 令 $T_{\text{CPU}}(M) > T_{\text{GPU}}(M)$：
     $$12M > 48 + 0.6M \implies 11.4M > 48 \implies M > \frac{48}{11.4} \approx 4.21$$
     故至少需要连续常驻显存执行 **$M \ge 5$ 个算子**，GPU 才能抹平 PCIe 搬运开销实现净收益。
   - 若要求达到 $10\times$ 净加速（$12M / (48 + 0.6M) \ge 10$）：解得 $6M \ge 480 \implies M \ge 80$。
   - 当 $M \to \infty$ 时，PCIe 串行占比 $\to 0$，加速比趋近于显存带宽之比：
     $$\lim_{M \to \infty} \text{Speedup}(M) = \frac{B_{\text{GPU}}}{B_{\text{CPU}}} = \frac{2000}{100} = \mathbf{20\times}$$
{% enddetails %}
