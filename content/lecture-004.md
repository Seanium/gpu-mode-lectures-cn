本讲为 GPU MODE 第 4 讲（2024 年 2 月 3 日），由 Thomas Viehmann（MathInf GmbH）主讲，对应教材 *Programming Massively Parallel Processors*（PMPP）第 4 章（计算架构与调度）与第 5 章（内存架构与数据局部性）。下文按原版幻灯片 1 至 27 页逐页完整译注，并附上配套实战 Notebook（`cuda-mode-session-4.ipynb`）的全部代码与工程解析。

## 一、课程导览与第 4 章主题引入

### Slide 01 · CUDA-Mode 第 4 讲：计算与内存基础

![Slide 01：CUDA-Mode 第 4 讲封面](/assets/slides/lecture-004/slide-01.jpg)

**CUDA-Mode 第 4 讲：计算与内存基础**（基于 PMPP 教材第 4 章与第 5 章）

- **日期**：2024 年 2 月 3 日
- **主讲人**：Thomas Viehmann（`tv@lernapparat.de`，MathInf GmbH）
- **预告**：从下周开始：……（And starting next week: ...）
- **页面视觉说明**：右上角附有主讲人个人技术博客 Lernapparat 的手绘风格计算机卡通头像标识。

### Slide 02 · 第 4 章：计算架构与调度

![Slide 02：第 4 章标题页](/assets/slides/lecture-004/slide-02.jpg)

**第 4 章：计算架构与调度**（Chapter 4: Compute Architecture and Scheduling）

别名：**如何让整块 GPU 满载运行**（aka: How to keep all of the GPU busy）

---

## 二、GPU 计算架构与 SM 微架构

### Slide 03 · CPU 核心与 GPU 流多处理器对比（漫画版）

![Slide 03：CPU 核心与 GPU SM 对比示意](/assets/slides/lecture-004/slide-03.jpg)

**CPU 核心 $\approx$ GPU 流多处理器（漫画版）**

本页以左右手绘架构简图直观对比单颗 CPU 核心与单颗 GPU **流多处理器**（Streaming Multiprocessor, SM）的硅片面积分配策略：

| 对比维度 | 左图：CPU Core（低延迟导向） | 右图：GPU Streaming Multiprocessor（高吞吐导向） |
| --- | --- | --- |
| **前端取指/译码** | 左侧上部配备独立 `Fetch / Decode` 单元 | 顶部配备单个宽幅 `Fetch / Decode` 单元，供多组 ALU 共享 |
| **算术逻辑单元** | 左侧中部仅配备少量 `Arithmetic Logic Unit` | 中部平铺大量并行 `ALU` 阵列（图中示意为 2 行 × 4 列共 8 个 ALU） |
| **执行上下文** | 左侧下部配备单个大型 `Execution Context` | 下部平铺大量细粒度的线程级 `CTX`（2 行 × 4 列共 8 组），底部另配一块 `Shared Execution Context`（共享执行上下文） |
| **控制与缓存开销** | 右侧占据大片面积，依次为 `Cache (large)`（大容量缓存）、`Out of order control logic`（乱序执行控制逻辑）、`Branch predictor`（分支预测器）以及 `Memory prefetcher`（内存预取器） | 大幅削减复杂乱序控制、分支预测与巨型私有缓存面积，将晶体管预算集中于并行计算与海量线程上下文切换 |

**页面底部注释**：

- 实际上，**1 个 SM 大致相当于 4 个 CPU 核心**（Actually 1 SM $\sim$ 4 "CPU-Cores"）。
- 最初（**$\le$ Pascal 架构**）同一 Warp 内的 GPU 线程共享单个**程序计数器**（Program Counter, PC）；如今（Volta 及之后架构）每条线程都拥有独立的程序计数器。

### Slide 04 · 支持 CUDA 的 GPU 顶层架构（PMPP Figure 4.1）

![Slide 04：CUDA GPU 顶层架构（PMPP Figure 4.1）](/assets/slides/lecture-004/slide-04.jpg)

**图 4.1（FIGURE 4.1）**：支持 CUDA 的 GPU 架构（Architecture of a CUDA-capable GPU）。

**图示结构解析**：

- **顶层并行 SM 阵列**：整颗 GPU 由多个相互独立的 **SM** 并排构成（图中绘出 8 个 SM）。每个 SM 内部自上而下包含三部分：
  1. **控制单元**（Control）：负责指令取指、译码与 Warp 调度。
  2. **并行计算核心阵列**：图中绿色方块矩阵（每 SM 示意两组 4×2 阵列），执行算术与逻辑运算。
  3. **片上存储**（Memory）：包含共享内存（Shared Memory）、寄存器文件及 L1 缓存等高速片上 SRAM。
- **片上互连与访存通道**：所有 SM 通过底部共享互连总线连接到多组 **Load/store** 访存单元（图中绘出 6 组），再经双向数据通路访问底部容量最大、延迟最高的**全局内存**（Global Memory）。

### Slide 05 · GPU 内部结构：以 RTX 3090（GA102）为例

![Slide 05：RTX 3090（GA102）内部芯片架构](/assets/slides/lecture-004/slide-05.jpg)

**GPU 内部结构（此处以 RTX 3090 为例）**

**左侧核心要点**：

- **82 个 SM**（Streaming Multiprocessor，流多处理器）。
- **1 个公共的 L2 缓存**（1 common L2 cache），由全片所有 SM 共享。
- **消费级 / 非数据中心 GPU 几乎没有 FP64 双精度算力**：每个 SM 仅有 **2 个 FP64 单元**，而 FP32 单精度单元高达 **128 个**。

**右侧 GA102 完整晶片框图解析**：

- **顶部主机接口与调度器**：最上方为 `PCI Express 4.0 Host Interface` 与橙色的 `GigaThread Engine`（负责将内核 Grid 中的线程块分发到各个 SM）。
- **计算集群布局**：晶片包含 **7 个 GPC**（Graphics Processing Cluster，上排 4 个、下排 3 个），每个 GPC 配备 1 个 `Raster Engine` 与 6 个 `TPC`（Texture Processing Cluster），每个 TPC 含 2 个 SM（含绿色计算阵列、黄色 `RT CORE` 及顶部 PolyMorph Engine）。完整 GA102 晶片物理共 84 个 SM，RTX 3090 启用了其中的 **82 个 SM**。
- **共享缓存与显存控制器**：芯片正中是一条横贯全片的浅蓝色统一 `L2 Cache`；左右两侧各分布 6 个 `Memory Controller`（共 12 组 32-bit 显存控制器，构成 384-bit GDDR6X 位宽）。
- **底部高速互连**：依次为 `High-Speed Hub` 与绿色条带 `NVLink - Four x4 Links`。

**底部白皮书原注（Note）完整翻译**：

> **注**：GA102 GPU 还配备了 168 个 FP64 单元（每个 SM 2 个），但未在本图中绘出。其 FP64 的 TFLOP 吞吐率仅为 FP32 运算 TFLOP 吞吐率的 $1/64$。保留这少量 FP64 硬件单元的目的，是确保任何包含 FP64 代码的程序（包括 FP64 Tensor Core 代码）都能正常执行。

### Slide 06 · 流多处理器（GA10x SM）内部剖析

![Slide 06：GA10x 流多处理器内部微架构（Figure 3）](/assets/slides/lecture-004/slide-06.jpg)

**流多处理器（Streaming Multiprocessor）**

**左侧要点完整译文**：

- **线程块到 SM 的分配**：一个线程块（Thread Block）会被完整分配到某一个 SM 上执行（单 SM 最多可分配 **1536 个线程**）。
  - 程序员**无法控制** Grid 中的哪一个线程块在何时被调度到哪一个 SM 上（注：在 Hopper 及之后架构中，可以通过 Thread Block Groups / Clusters 对块组协同做一定约束）。
- **单周期指令发射**：每个时钟周期最多可有 **4 个 Warp**（或部分 Warp，part-warp）同时计算；同一子分区当前执行的线程**共享同一条指令**（但 Volta 及之后架构确实为每条线程配备了独立的程序计数器）。
- **标量计算单元**：每个子分区配备 **32 个 FP32 单元**（对应 Warp 内每条线程 1 个），其中 **16 个同时支持 INT32** 整数运算（整颗 SM 4 个子分区合计 128 个 FP32 单元、64 个 INT32 单元）。
- **寄存器文件**：**16K 个 32-bit 寄存器**由调度在同一子分区 / 线程块上的任务共享（注：如右图所示，GA10x SM 的每个子分区拥有 `16,384 × 32-bit` 寄存器，整颗 SM 4 个子分区合计 64K 个 32-bit 寄存器）。
- **统一的 L1 缓存与共享内存**：L1 缓存与共享内存（Shared Memory）在 SM 片上直接共享同一块 **128 KB** 物理 SRAM 硬件：
  - 共享内存容量可配置为 `0 / 8 / 16 / 32 / 64 / 100 KB`；
  - 剩余容量自动划归 L1 数据缓存（始终 $\ge 28\text{ KB}$）。

**右侧图示解析（Figure 3. GA10x Streaming Multiprocessor）**：

整颗 SM 内部划分为 **4 个完全对称的子分区**（处理块），每个子分区自上而下依次包含：

1. 橙色前端：`L0 I-Cache + Warp Scheduler + Dispatch (32 thread/clk)`（每周期发射 32 条线程的指令）。
2. 深青色寄存器区：`Register File (16,384 x 32-bit)`。
3. 三列绿色计算单元：左列 `FP32 / INT32`（16 个）、中列 `FP32`（16 个）、右列 `TENSOR CORE 3rd Gen`（第 3 代张量核心）。
4. 底部暗红色访存与特殊函数行：4 个 `LD/ST` 访存单元 + 1 个 `SFU`（特殊函数单元，用于超越函数近似计算）。

4 个子分区共同连接 SM 底部的公共硬件资源：`128KB L1 Data Cache / Shared Memory`、4 个蓝色 `Tex` 纹理单元，以及最底部黄色区域 `RT CORE 2nd Generation`（第 2 代光线追踪核心）。

---

## 三、Warp 分支发散、独立线程调度与执行映射

### Slide 07 · Warp 分支发散（Pascal 及之前架构）

![Slide 07：Warp 分支发散（Pascal 及之前架构）](/assets/slides/lecture-004/slide-07.jpg)

**Warp 分支发散（$\le$ Pascal）**

**左侧示例代码**：

```cuda
if (threadIdx.x < 4) {
    A;
    B;
} else {
    X;
    Y;
}
Z;
```

**右侧时序图解析**：

沿横轴 `Time` 从左至右推进，图中以 8 条绿色波浪线代表同一个 Warp 内的线程：进入深灰色 `diverge`（发散）节点后，下方 4 条满足 `threadIdx.x < 4` 的线程率先执行 `A; B;`，上方 4 条线程被屏蔽挂起；紧接着上方 4 条 `else` 分支线程执行 `X; Y;`，下方 4 条线程挂起；随后全部线程到达灰色 `reconverge`（重汇聚）节点，重新合并步调一致地执行 `Z;`。

**底部文字完整译文**：

- **旧机制**：同一 Warp 内的线程共享单个程序计数器（PC），但维护一个**活跃掩码**（active mask）来屏蔽当前不执行分支的线程。
- **注意事项**：切勿在 `if` 分支内部（未指定参与掩码的情况下）执行线程间通信或同步操作！
- **自动重汇聚**（Automatic reconvergence）：分支结束后硬件自动将全部线程重新同步到汇聚点。
- **特别说明（N.B.）**：由于 GPU 具备条件谓词化的加载/存储指令，典型的三元条件模式 `(cond ? x[i] : 0f)` **不会引发真正的控制流分支发散**。

### Slide 08 · Warp 分支发散（Volta 及之后架构：独立线程调度）

![Slide 08：Warp 分支发散（Volta 及之后架构）](/assets/slides/lecture-004/slide-08.jpg)

**Warp 分支发散（$\ge$ Volta）**

**左侧示例代码**：

```cuda
if (threadIdx.x < 4) {
    A;
    B;
} else {
    X;
    Y;
}
Z;
```

**右侧时序图解析**：

沿横轴 `Time` 推进，进入 `diverge` 节点后不再强制将某一分支彻底跑完再切到另一分支，而是以更细粒度交错调度：下方 4 条线程执行 `A;` $\rightarrow$ 上方 4 条线程执行 `X;` $\rightarrow$ 下方 4 条线程执行 `B;` $\rightarrow$ 上方 4 条线程执行 `Y;` $\rightarrow$ 下方 4 条线程**直接继续执行 `Z;`**，经过间隔 `...` 后，上方 4 条线程才各自执行 `Z;`——全过程没有自动的 `reconverge` 汇聚栅栏。

**底部文字完整译文**：

- **新机制**：每条线程都拥有**独立的程序计数器**（individual program counter），GPU 会按当前 PC 相同的线程将 Warp 内线程动态分组发射执行。
- **无自动重汇聚，但延迟隐藏可能更优**：不再保证分支结束后自动重汇聚；不过当两个分支都需要从 DRAM 加载数据时，交错发射能够更好地隐藏访存延迟。

### Slide 09 · Volta 及之后架构的显式重汇聚与同步原语

![Slide 09：Volta 及之后架构使用 __syncwarp 重汇聚](/assets/slides/lecture-004/slide-09.jpg)

**Warp 分支发散（$\ge$ Volta）**

**左侧示例代码**：

```cuda
if (threadIdx.x < 4) {
    A;
    B;
} else {
    X;
    Y;
}
Z;
__syncwarp()
```

**右侧时序图解析**：

沿横轴 `Time` 推进，前面步骤与 Slide 08 相同（`A;` $\rightarrow$ `X;` $\rightarrow$ `B;` $\rightarrow$ `Y;`）；下方 4 条线程先执行完 `Z;` 后进入橙色 `sync` 栅栏区等待，直至上方 4 条线程也执行完 `Z;` 并抵达橙色 `sync` 栅栏；全部 8 条线程在 `__syncwarp()` 处重新对齐后，作为完整 Warp 步调一致地继续后续指令。

**底部文字完整译文**：

- 无自动重汇聚 $\rightarrow$ 必须使用 `__syncwarp()` 让 Warp 内线程重新汇聚。
- Warp 级线程间通信原语（例如 Shuffle 指令）同样会同步所有参与通信的线程。
- `__syncthreads()` 同步的是**整个线程块**（entire block），而不仅仅是单个 Warp。

### Slide 10 · 变长循环上限导致的 Warp 发散

![Slide 10：变长循环上限引起的 Warp 发散](/assets/slides/lecture-004/slide-10.jpg)

**在 Warp 内全部任务结束之前，整个 Warp 都尚未完成**（We're not done with a warp until everything is done）

*注：本页示意图取自 Volta 之前的架构模型（note: this is a pre-volta image）。*

**左侧示例代码**：

```cuda
N = a[threadIdx.x];
for(i = 0; i < N; ++i) {
    A
}
```

**右侧矩阵时序图解析**：

- 顶部列号依次展示 Warp 中的各条线程（图中标示线程 `0, 1, 2, 4, 5, 6, 7, ..., 31`），每条线程从数组 `a` 读取到各不相同的橙色循环上限 `N`，依次为 `8, 6, 7, 4, 5, 6, 8, ..., 7`。
- 下方 8 行对应循环迭代轮次 $i = 0, 1, \dots, 7$：
  - 第 1 至第 4 行（$i = 0..3$）：所有线程均处于蓝色活跃状态，满载执行 `A`。
  - 第 5 行（$i = 4$）：$N=4$ 的线程退出循环并变为浅灰屏蔽态，其余线程继续。
  - 第 6 行（$i = 5$）：$N=5$ 的线程变为灰态。
  - 第 7 行（$i = 6$）：$N=6$ 的线程变为灰态。
  - 第 8 行（$i = 7$）：$N=7$ 的线程变为灰态，此时整个 Warp 中仅有 $N=8$ 的极少数线程（线程 0、7 等）仍在工作，绝大多数通道空转等待。

**左下角结论**：**具有可变循环上限的循环同样会导致分支发散**（Loops with variable upper bound also cause divergence）。

### Slide 11 · 线程块向流多处理器的分配（PMPP Figure 4.2）

![Slide 11：线程块到 SM 的分配（PMPP Figure 4.2）](/assets/slides/lecture-004/slide-11.jpg)

**图 4.2（FIGURE 4.2）**：线程块向流多处理器（SM）的分配（Thread block assignment to streaming multiprocessors (SMs)）。

**图示结构解析**：

- 左右两侧各叠放着多个**线程块**（Blocks），每个线程块内部包含多条并行线程 `t0, t1, t2, ..., tm`（以多条并排波浪箭头表示）。
- 虚线映射区域表明：**每个线程块以整体为单位被指派到某一个 SM 上**，并且单个 SM 在寄存器、共享内存与最大线程槽位允许的前提下，可以同时接纳并驻留多个线程块并发执行。

### Slide 12 · 二维线程块的线性布局映射（PMPP Figure 4.7）

![Slide 12：二维线程块向一维线性顺序的展开（PMPP Figure 4.7）](/assets/slides/lecture-004/slide-12.jpg)

**图 4.7（FIGURE 4.7）**：将二维线程置入一维线性布局（Placing 2D threads into a linear layout）。

**图示结构解析**：

- 上方展示一个 $4 \times 4$ 规模的逻辑二维线程块（`logical 2-D organization`），4 行分别以白、浅灰、深灰、黑四档灰度区分：
  - 第 0 行：$T_{0,0}, T_{0,1}, T_{0,2}, T_{0,3}$
  - 第 1 行：$T_{1,0}, T_{1,1}, T_{1,2}, T_{1,3}$
  - 第 2 行：$T_{2,0}, T_{2,1}, T_{2,2}, T_{2,3}$
  - 第 3 行：$T_{3,0}, T_{3,1}, T_{3,2}, T_{3,3}$
- 箭头将这 4 行按**行主序**（Row-Major）逐行拼接为底部的一维线性序列（`linear order`）：
  $$T_{0,0}, T_{0,1}, T_{0,2}, T_{0,3},\ T_{1,0}, T_{1,1}, T_{1,2}, T_{1,3},\ T_{2,0}, T_{2,1}, T_{2,2}, T_{2,3},\ T_{3,0}, T_{3,1}, T_{3,2}, T_{3,3}$$
- 换言之，在二维线程块划归 Warp 时，`threadIdx.x` 是变化最快的维度，线性线程编号为：
  $$\text{tid} = \text{threadIdx.y} \times \text{blockDim.x} + \text{threadIdx.x}$$
  硬件每连续 32 个线性线程组成一个 Warp。

### Slide 13 · 线程块独立性与透明可扩展性（PMPP Figure 4.5）

![Slide 13：块间无同步约束实现透明可扩展性（PMPP Figure 4.5）](/assets/slides/lecture-004/slide-13.jpg)

**图 4.5（FIGURE 4.5）**：线程块之间缺乏同步约束，为 CUDA 程序带来了透明可扩展性（Lack of synchronization constraints between blocks enables transparent scalability for CUDA programs）。

**图示结构解析**：

- 中间为同一内核启动的 `Kernel grid`，包含 8 个线程块（`Block 0` 至 `Block 7`）。
- **左侧低规格设备**（2 个执行槽位 / SM）：沿向下的时间轴分 4 批顺序完成：`[Block 0, Block 1]` $\rightarrow$ `[Block 2, Block 3]` $\rightarrow$ `[Block 4, Block 5]` $\rightarrow$ `[Block 6, Block 7]`。
- **右侧高规格设备**（4 个执行槽位 / SM）：沿向下的 `time` 轴仅需 2 批即可全部完成：`[Block 0, Block 1, Block 2, Block 3]` $\rightarrow$ `[Block 4, Block 5, Block 6, Block 7]`。
- 图中核心原则标注：**每个线程块都可以相对于其他线程块以任意顺序执行**（Each block can execute in any order relative to other blocks）。正是这种块间独立性，使得同一份 CUDA 代码无需修改即可在不同 SM 数量的 GPU 上自动缩放吞吐性能。

### Slide 14 · 获取高占用率：平衡片上硬件资源

![Slide 14：获取良好占用率与资源平衡策略](/assets/slides/lecture-004/slide-14.jpg)

**获取良好的占用率——平衡各类硬件资源**（Getting good occupancy – balance resources）

- **拥有 82 个 SM $\rightarrow$ 线程块数量越多越好**（对比参考：Jetson Xavier 仅有 8 个 Volta SM）。只有网格中有足够多的 Block，才能填满全部 SM 并避免尾部效应。
- **每个 SM 最多可调度 1536 个线程 $\rightarrow$ 推荐选用小于 512 的 2 的幂次作为线程块大小**（某些其他架构 GPU 上限为 2048）。
  - *注：当上限为 1536 时，选择 256 可精确容纳 6 个块（1536 线程，100% 满载），选择 512 可容纳 3 个块；若选择 1024 则单 SM 仅能塞下 1 个块，浪费 512 个线程槽位。*
- **避免分支发散**，确保每个时钟周期都能满载执行整个 Warp（32 条线程）。
- 在 **Gx102**（GeForce 消费级 / Workstation 工作站 GPU）上尽量**避免使用 FP64 / INT64**。
- **共享内存与寄存器文件 $\rightarrow$ 直接限制单个 SM 上可同时调度的块数 / 线程数**：
  - 可使用 `__launch_bounds__` / `C10_LAUNCH_BOUNDS` 向编译器提示线程数上限，以引导寄存器分配；但需警惕过度压低寄存器预算导致**寄存器溢出**（register spill），溢出到本地内存（DRAM）会严重拖慢性能。
- **占用率计算工具**：过去需要使用 Excel 表格手动计算 Occupancy，如今该功能已内置在 **Nsight Compute** 中。
- **查询硬件规格**：在 PyTorch 中可使用 `torch.cuda.get_device_properties(<gpu_num>)` 获取设备属性（例如 `max_threads_per_multi_processor`）；原生 CUDA Runtime API 提供的设备属性字段比 PyTorch 暴露的更加详尽：
  - [CUDA Runtime API: cudaDeviceProp 文档](https://developer.download.nvidia.com/compute/DevZone/docs/html/C/doc/html/group__CUDART__DEVICE_g5aa4f47938af8276f08074d09b7d520c.html)

---

## 四、第 5 章：内存架构、性能模型与数据局部性

### Slide 15 · 第 5 章：内存架构与数据局部性

![Slide 15：第 5 章标题页](/assets/slides/lecture-004/slide-15.jpg)

**第 5 章：内存架构与数据局部性**（Chapter 5: Memory architecture and data locality）

别名：**编写高速核函数的基础**（aka the basics of getting fast kernels）

### Slide 16 · PyTorch 程序的时间开销分布与工程经验法则

![Slide 16：PyTorch 程序的时间开销拆解与经验法则](/assets/slides/lecture-004/slide-16.jpg)

**PyTorch 程序把时间花在了哪里**（How do PyTorch programs spend their time）

**从极高层次拆解**：

- Python 层逻辑处理（Python processing）；
- 数据**管理开销**（administrative overhead，例如分配 Tensor 元数据结构等）；
- 数据获取（Data acquisition, I/O） $\leftarrow$ **在深入 GPU 核函数优化之前，务必先排查这一项**；
- GPU 计算阶段（The GPU computation）：
  - 固定开销（内核启动开销 kernel launches 等）；
  - **内存访问**（读取输入 / 写入结果） $\leftarrow$ **这就是我们当前第 5 章的核心内容**；
  - **真正计算**（FLOPs 浮点运算） $\leftarrow$ **占用率是其中的关键，即第 4 章内容**。

**Thomas 的工程经验法则（Thomas Rules of Thumb）**：

- 只要你在 `nvidia-smi` 中看到的 GPU 利用率远未接近 100%，就应该优先优化数据加载（Data Acquisition）等瓶颈，而不是急着写自定义 CUDA Kernel。
- 只要张量规模达到数百个元素以上，所谓“Python 很慢”以及张量管理开销通常只占个位数百分比。
- 当然，算法本身同样至关重要（后续章节将系统讲解并行算法）。

**结尾提示**：而在这里，我们已经越过了数据加载阶段，进入 GPU 核函数内部优化的深水区！（But we are beyond this here!）

### Slide 17 · 内存访问瓶颈与算子融合演进

![Slide 17：访存瓶颈、算子融合与 FlashAttention 存储金字塔](/assets/slides/lecture-004/slide-17.jpg)

**内存访问作为性能瓶颈**（Memory access as a bottleneck）

**左侧要点完整译文**：

- Eager 模式下的 PyTorch 对每个算子都执行**加载输入 $\rightarrow$ 计算 $\rightarrow$ 写回输出**（load input, compute, store output）的完整显存往返。
- 如果能把多个核函数合并融合，显然会快得多：**加载输入 $\rightarrow$ 计算、计算、计算、计算、计算、计算 $\rightarrow$ 写回输出**（load inputs, compute × 6, store outputs）。
- 这一直是 PyTorch 长期以来的核心攻关方向：
  - **PyTorch JIT 诞生的最初动因**：将逐点（pointwise）操作融合进单个核函数，这是当年让 PyTorch LSTM 性能逼近 cuDNN 的关键；
  - **第二代 PyTorch JIT 融合器**：进一步支持张量缩并（contractions）等操作（NVFuser 已超越 PyTorch 独立演进于 [NVIDIA/Fuser](https://github.com/NVIDIA/Fuser)，每周都在吸收新能力）；
  - **如今基于 TorchInductor / Triton 的编译优化**：一部分同样建立在算子融合之上，并能支持更复杂的算子模式。
- 这也是 **FlashAttention** 的核心要素之一（结合其他算法技巧） $\rightarrow$ 右图引自 Dao 等人的 FlashAttention 论文。

**右侧存储金字塔图示解析（Memory Hierarchy with Bandwidth & Memory Size）**：

以典型数据中心 GPU（A100 40GB）为例，自顶向下容量递增、带宽呈数量级衰减：

| 存储层级 | 带宽（Bandwidth） | 容量（Memory Size） |
| --- | --- | --- |
| **GPU SRAM（片上高速静态内存）** | `19 TB/s` | `20 MB` |
| **GPU HBM（高带宽显存 / 全局内存）** | `1.5 TB/s` | `40 GB` |
| **Main Memory（CPU DRAM 主机内存）** | `12.8 GB/s` | `> 1 TB` |

### Slide 18 · 访存与计算量化分析：以 rgb2gray 为例

![Slide 18：rgb2gray 的光速访存与计算上限分析](/assets/slides/lecture-004/slide-18.jpg)

**内存访问与计算量分析**（Memory and computation）

- **以 `rgb2gray` 为例，对每个像素执行的操作**：
  - 读取 3 字节（R、G、B 通道各 1 个 `uint8`）；
  - 计算索引 `i`（32 位整数 1 次乘法 + 1 次加法）；
  - 计算 5 次浮点运算（3 次乘法、2 次加法——理想情况下采用 32 位单精度 `float`）以及数据类型转换；
  - 写回 1 字节（灰度值 `uint8`）。

**对于一张 $2048 \times 2048$ 像素的图像，我们理论上最快能跑多快？**

以 **RTX 3090** 为基准：

- **显存带宽光速上限**：NVIDIA 标称显存带宽约 $900\text{ GB/s}$。共 $4\text{M}$ 像素，每像素传输 $3 + 1 = 4\text{ Bytes}$，总搬运量 $4 \times 4\text{M} = 16\text{ MB}$：
  $$t_{\text{mem}} \approx \frac{16\text{ MB}}{900\text{ GB/s}} \approx 18\ \mu\text{s} \quad (\text{即“光速” / speed of light})$$
- **计算时间上限**：FP32 峰值 $35.6\text{ TFLOP/s}$，INT32 峰值 $16.8\text{ TFLOP/s}$，按宽松估算仅需约 $2\ \mu\text{s}$。（此处尚未计入跨 Warp 的延迟隐藏。）
- **核函数启动开销**：若用 `%timeit` 测量，单次 Kernel Launch 约耗时 $3\ \mu\text{s}$（可通过启动空核函数实测验证）。
- （若使用 32-bit 或 16-bit 数据类型，切勿忘记乘以单元素字节数。）

**实测结果与工程备注**：

- **核函数实测耗时**（常量加上 `f` 后缀强制使用 FP32 后）：**$27\ \mu\text{s}$**，达到理论极速的约 **74%**。
- **注（Note）**：配套代码中专门实现了 `out` 版本函数以剥离显存分配耗时；不过只要启用了 PyTorch 的缓存分配器（caching allocator），显存分配本身相对很快。
- **特别说明（N.B.）**：**内存地址对齐**对带宽很有帮助……（可以尝试编写一个带偏移量的拷贝核函数做对照实验）。

### Slide 19 · 引入延迟隐藏的性能模型：Roofline 模型

![Slide 19：Roofline 性能分析模型](/assets/slides/lecture-004/slide-19.jpg)

**引入延迟隐藏的同类性能模型：Roofline 模型**（Similar model with latency hiding: Roofline Model）

**左侧文字完整译文**：

- **核心物理量——计算强度**（computational intensity，亦称算术强度）：每次内存传输字节所对应的浮点运算次数，单位为 $\text{FLOP/Byte}$。
- **延迟隐藏**（Latency hiding）：在 SM 上同时驻留多个 Warp，使得当部分 Warp 等待访存数据时，其他就绪的 Warp 可以同时执行计算。
  - 原本串行的“内存传输时间 $+$ 计算时间”由此转化为两者的最大值 $\max(t_{\text{mem}}, t_{\text{compute}})$ $\rightarrow$ 即导出 **Roofline 模型**：
  $$\text{Achievable Performance} \le \min\!\Big(\text{Peak Throughput},\ \text{Peak Bandwidth} \times \text{Computational Intensity}\Big)$$

**右侧 Roofline 图表解析**：

- **横轴**：计算强度 `Computational intensity (FLOP/B)`。
- **纵轴**：计算吞吐率 `Computational throughput (GFLOPS)`。
- **左侧斜坡顶棚（Memory bound，访存受限区）**：由蓝色箭头标出，斜率等于硬件峰值显存带宽，方程为 `Peak bandwidth (GB/s) × FLOP/B`。
- **右侧水平顶棚（Compute bound，计算受限区）**：由蓝色箭头标出，高度等于硬件算力上限 `Peak throughput (GFLOPS)`。
- **三个典型核函数示例点**：
  - 竖直虚线为脊点（Ridge Point），划分访存受限与计算受限两区；
  - `A1` 与 `A2` 处于访存受限区：`A1` 已贴近带宽斜坡，表明显存带宽利用率较高；`A2` 算术强度相同但吞吐远低于屋檐，说明存在严重访存低效或占用率不足；
  - `A3` 处于计算受限区，且接近硬件峰值计算屋檐。

### Slide 20 · CUDA 设备内存模型总览（PMPP Figure 5.2）

![Slide 20：CUDA 设备内存模型总览（PMPP Figure 5.2）](/assets/slides/lecture-004/slide-20.jpg)

**图 5.2（FIGURE 5.2）**：CUDA 设备内存模型的（非完整）概览。图中未展示另一类重要的 CUDA 内存——纹理内存（texture memory），因其用法不在本教材覆盖范围内。

**图内左侧权限清单完整译文**：

- **设备端代码（Device code）可以**：
  - 读写每条线程私有的**寄存器**（per-thread registers）；
  - 读写每条线程私有的**本地内存**（per-thread local memory）；
  - 读写每个线程块共享的**共享内存**（per-block shared memory）；
  - 读写整个网格共享的**全局内存**（per-grid global memory）；
  - 只读访问整个网格共享的**常量内存**（per-grid constant memory）。
- **主机端代码（Host code）可以**：
  - 向/从整个网格级别的**全局内存**与**常量内存**传输数据。

**图内右侧层级架构解析**：

- 外层大框为 `(Device) Grid`，内部绘出两个并列的线程块（原图两个块均印作 `Block (0, 0)`，右侧逻辑上代表 `Block (1, 0)`）。
- 每个线程块内部包含：一块 `Shared Memory`，以及两条线程 `Thread (0, 0)` 与 `Thread (1, 0)`，每条线程上方挂接各自私有的 `Registers`。
- 双向箭头指示各线程可读写私有寄存器、块内 `Shared Memory` 以及块外的 `Global Memory`；单向箭头指示线程仅可只读 `Constant Memory`。
- 左侧 `Host` 方框通过双向箭头直接与设备端的 `Global Memory` 和 `Constant Memory` 交换数据。

### Slide 21 · CUDA 变量类型限定符与内存属性（PMPP Table 5.1）

![Slide 21：CUDA 变量声明限定符与内存属性表（PMPP Table 5.1）](/assets/slides/lecture-004/slide-21.jpg)

**表 5.1（Table 5.1）**：CUDA 变量声明类型限定符及各类变量的属性（CUDA variable declaration type qualifiers and the properties of each type）。

| 变量声明（Variable declaration） | 所在内存（Memory） | 作用域（Scope） | 生命周期（Lifetime） |
| --- | --- | --- | --- |
| 非数组自动变量（Automatic variables other than arrays） | 寄存器（Register） | 线程（Thread） | 网格（Grid）* |
| 自动数组变量（Automatic array variables） | 本地内存（Local） | 线程（Thread） | 网格（Grid）* |
| `__device__ __shared__ int SharedVar;` | 共享内存（Shared） | 线程块（Block） | 网格（Grid）* |
| `__device__ int GlobalVar;` | 全局内存（Global） | 网格（Grid） | 应用程序（Application） |
| `__device__ __constant__ int ConstVar;` | 常量内存（Constant） | 网格（Grid） | 应用程序（Application） |

*\*注：上表忠实保留了原版幻灯片截图中 PMPP 教材表格的列值；在实际执行语义中，寄存器与本地内存的生命周期对应单个 Thread，共享内存的生命周期对应单个 Block（PMPP 后续修订版已将该列细化为 Thread / Thread / Block）。*

**页面底部思考题**：

**`rgb2gray` 核函数用到了哪些类型的内存？**（What kinds of memory does the rgb2gray kernel use?）

- **全局内存**（Global Memory）：输入图像 `in` 与输出灰度图 `out` 所在的数据缓冲区。
- **寄存器**（Registers）：线程局部标量变量 `i` 及中间浮点运算结果。
- **常量内存 / 参数区**（Constant Memory）：内核形参 `out`、`in`、`n` 由 CUDA 运行时经常量内存参数银行广播给所有线程。

---

## 五、共享内存分块（Tiling）与 FlashAttention

### Slide 22 · 为何需要分块（Tiling）

![Slide 22：分块技术的动机与存储层次](/assets/slides/lecture-004/slide-22.jpg)

**分块（Tiling）——为什么？**

**左侧要点完整译文**：

- 在矩阵乘法（Matmul）中：$n^2$ 个输出元素中的每一个都需要读取 $2n$ 个输入元素；
- 每个输入元素都会被重复使用 $n$ 次；若采用朴素实现，就会从主显存（Global Memory / HBM）重复读取 $n$ 次：
  - $\rightarrow$ 极其低效；
  - $\rightarrow$ 应当设法复用输入数据（try to reuse param）。
- 同样的复用机会也存在于**卷积**（Convolution）、**FlashAttention** 等算子中。

**右侧图示**：再次引用 Dao 等人 FlashAttention 论文的存储金字塔（`GPU SRAM: 19 TB/s (20 MB)` vs `GPU HBM: 1.5 TB/s (40 GB)` vs `CPU DRAM: 12.8 GB/s (>1 TB)`），强调将高频复用的工作集搬入片上高速 SRAM（即 Shared Memory）可带来超过一个数量级的有效带宽跃升。

### Slide 23 · 矩阵乘法的分块策略与访存削减分析

![Slide 23：分块矩阵乘法原理与子块切分图](/assets/slides/lecture-004/slide-23.jpg)

**分块（Tiling）**

**左侧要点完整译文**：

- 将输出矩阵与输入矩阵切分为若干**分块**（tiles，例如 $16 \times 16$）。
- 假设 `TILE_SIZE` 能够整除矩阵维度 $n$：
  - 每个输出分块依赖于 $2n / \text{TILE\_SIZE}$ 个尺寸为 $\text{TILE\_SIZE} \times \text{TILE\_SIZE}$ 的输入分块。
- 输出矩阵共有 $(n / \text{TILE\_SIZE})^2$ 个分块：
  - 因此每个输入元素仅需从主显存读取 $n / \text{TILE\_SIZE}$ 次（相比朴素实现的 $n$ 次，**全局内存流量直接缩减为原来的 $1/\text{TILE\_SIZE}$**）。
- ……为此需要将输入分块暂存在**共享内存**（shmem）中，以便线程块内的各条线程在 `TILE_SIZE` 次乘加计算中反复读取复用。
- 最直观的线程配置：每个线程块分配 $\text{TILE\_SIZE}^2$ 条线程（每条线程负责输出分块中的一个元素）。

**右侧图示解析**：

- 绿色大矩阵分别为左下角的 `A`（尺寸 `A.height × A.width`）、右上角的 `B`（尺寸 `B.height × B.width`）以及右下角的输出矩阵 `C`（尺寸 `A.height × B.width`）。
- 矩阵 `C` 中位于 `(blockRow, blockCol)` 处的黄色方形子块 `Csub`（尺寸 `BLOCK_SIZE × BLOCK_SIZE`），对应矩阵 `A` 中整条横向黄色分块条带与矩阵 `B` 中整条纵向黄色分块条带按 `BLOCK_SIZE` 步长配对相乘并累加。
- 子块内的单条深橙色横线（局部行索引 `row` $\in [0, \text{BLOCK\_SIZE}-1]$）与深橙色竖线（局部列索引 `col` $\in [0, \text{BLOCK\_SIZE}-1]$）交汇于 `Csub` 中的单个输出元素。

### Slide 24 · 分块矩阵乘法的工程实现要点

![Slide 24：分块矩阵乘法的边界填充与同步实现](/assets/slides/lecture-004/slide-24.jpg)

**分块的工程实践实现**（Practical implementation of tiling）

**左侧要点完整译文**：

- **当 `TILE_SIZE` 不能整除 $n$ 时的分块填充**（Tile padding）：
  - 在读写全局内存时处理越界情况，将不存在的越界位置填为 `0`。
  - 主讲人偏好使用三元表达式 `(valid ? x[i] : 0.0f)` 来写，从分支发散角度让人更安心（实际上即使写成 `if`，编译器也会将其翻译为条件加载指令）。
- **权衡共享内存用量以保证占用率**（Balance shmem use for occupancy!）。
- **切勿忘记在读取共享内存之前与之后都调用 `__syncthreads()`！**（原幻灯片拼作 `__synthreads`，并提问：`Q: why?`）
  - *解答*：第一次 `__syncthreads()`（加载完毕后、计算前）确保块内所有线程都已完成当前分块向共享内存的写入，防止“读到尚未加载的脏数据”（RAW 冒险）；第二次 `__syncthreads()`（计算完毕后、进入下一轮加载前）确保块内所有线程都已完成对当前分块的读取，防止跑得快的 Warp 提前覆写共享内存，破坏尚未算完的 Warp 所需的数据（WAR 冒险）。
- 后续章节还将讨论每条线程应当承担多少计算量，即**线程粗化**（thread coarsening）。

**右侧边界填充图示解析**：

以 $3 \times 3$ 矩阵（$M$、$N$、$P$）配 $2 \times 2$ 分块为例（逻辑上补齐为 $4 \times 4$ 网格）：

- **右上角 `N` 矩阵加载**：加载左下角分块时，局部线程 `(0,0)` 与 `(0,1)` 正常载入 `N_{2,0}`、`N_{2,1}` 到 `Shared Memory` 第一行；而 `(1,0)` 与 `(1,1)` 对应的行索引越界，必须特殊处理并填 0（图注：`Threads (1,0) and (1,1) need special treatment in loading N tile`）。
- **左下角 `M` 矩阵加载**：加载右上角分块时，局部线程 `(0,0)` 与 `(1,0)` 正常载入 `M_{0,2}`、`M_{1,2}` 到 `Shared Memory` 第一列；而 `(0,1)` 与 `(1,1)` 对应的列索引越界，必须特殊处理并填 0（图注：`Threads (0,1) and (1,1) need special treatment in loading M tile`）。
- **右下角 `P` 输出矩阵**：写回全局内存时仅允许未越界线程（$r < h$ 且 $c < w$）写入，避免越界写坏显存。

### Slide 25 · 高阶分块与算子融合：FlashAttention

![Slide 25：FlashAttention 的分块融合机制与 GPT-2 加速对比](/assets/slides/lecture-004/slide-25.jpg)

**高阶分块与算子融合：FlashAttention**（Advanced tiling and fusing: FlashAttention）

**左侧文字完整译文**：

- 在 **GPT-2** 上实现了 **3 倍端到端加速**（3x end-to-end speedup on GPT2），对更大规模模型同样具有显著收益。
- **课后练习**：从零实现 FlashAttention（Exercise: Implement flash attention from scratch）。

**中部算法数据流图解析（FlashAttention）**：

- 外层循环（`Outer Loop`，红色箭头）沿序列维度分块遍历 $K^T \in \mathbb{R}^{d \times N}$ 与 $V \in \mathbb{R}^{N \times d}$，将当前块从 HBM 搬运至片上 SRAM（`Copy Block to SRAM`）。
- 内层循环（`Inner Loop`，蓝色箭头）沿序列维度分块遍历 $Q \in \mathbb{R}^{N \times d}$ 与输出 $\text{sm}(QK^T)V \in \mathbb{R}^{N \times d}$，将 $Q$ 块拷贝至 SRAM。
- 在片上 SRAM 内部一次性完成该分块的注意力得分计算、在线 Softmax 归一化以及与 $V$ 块的乘加累加（`Compute Block on SRAM`），**绝不将庞大的 $N \times N$ 中间矩阵 $QK^T$ 物化写回 HBM**（图中以虚线框标示），仅将最终累加结果写回 HBM（`Output to HBM`）。

**右侧柱状图解析（Attention on GPT-2，纵轴 `Time (ms)`）**：

- **标准 PyTorch 实现**（总耗时约 $17\text{ ms}$）：由 5 个独立算子堆叠构成，从下到上依次为 `Matmul`（约 $2.3\text{ ms}$）、`Mask`（约 $4.4\text{ ms}$）、`Softmax`（约 $3.8\text{ ms}$）、`Dropout`（约 $4.5\text{ ms}$）与最终 `Matmul`（约 $1.8\text{ ms}$），绝大部分耗时浪费在中间大矩阵反复读写 HBM。
- **FlashAttention 融合核函数**（总耗时约 $2.2\text{ ms}$）：单个 `Fused Kernel` 消除中间 HBM 往返，注意力层本身提速超过 7 倍。

---

## 六、课程总结与参考资料

### Slide 26 · 第 4 章与第 5 章核心要点总结

![Slide 26：第 4 章与第 5 章总结及下章预告](/assets/slides/lecture-004/slide-26.jpg)

**总结（Conclusion）**

**第 4 章与第 5 章核心收获（Key takeaways from ch 4 and 5）**：

- 理解 GPU 如何以 **线程（threads）/ 线程束（warps）/ 线程块（blocks）** 组织并行计算；
- 尽可能充分调动全部硬件资源（提升**占用率** occupancy），平衡各类片上资源瓶颈；
- 避免**线程分支发散**（thread divergence）；
- 掌握 **Roofline 模型**与**理论最高速度**（光速上限）的估算方法；
- 尽量减少对**全局内存**（global memory）的多余读写。

**下一章预告（Next chapter）**：如何读写连续且对齐的全局内存地址，即**合并内存访问**（coalesced memory access），以及其底层硬件工作机制的详细剖析（详见 [第 5 讲](../lecture-005/)）。

### Slide 27 · 参考资料与延伸阅读

![Slide 27：本讲参考资料列表](/assets/slides/lecture-004/slide-27.jpg)

**参考资料（Sources）**

- **主教材**：Wen-mei W. Hwu、David B. Kirk、Izzat El Hajj，《*Programming Massively Parallel Processors*》（PMPP）。
- **GA102 架构白皮书**（注意仍需以运行时设备属性查询结果为准）：
  - [NVIDIA Ampere GA102 GPU Architecture Whitepaper v2](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf)
- **Volta 独立线程调度解析**：
  - [Inside Volta (NVIDIA Developer Blog)](https://developer.nvidia.com/blog/inside-volta/)
- **FlashAttention 论文**：
  - Tri Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135)

---

## 七、配套实战 Notebook 完整代码与解析（`cuda-mode-session-4.ipynb`）

本节完整收录并解析 Thomas Viehmann 为第 4 讲编写的实战 Notebook（基于 [第 3 讲](../lecture-003/) Jeremy Howard 的 `load_inline` 框架扩展），涵盖 `rgb2gray` 基准测量、GeLU 算子融合、空核函数启动延迟测试，以及朴素与分块矩阵乘法实现。

### 7.1 编译环境配置与通用 CUDA 辅助宏

Notebook 首先安装 `ninja`、`g++-11` 与 `ccache`，加速 PyTorch C++/CUDA 扩展的即时编译：

```python
!pip install ninja
!sudo apt update
!sudo apt install g++-11 -y
!sudo apt install ccache -y
```

```python
import torch
import torch.utils.cpp_extension
import os
os.environ['CXX'] = '/usr/lib/ccache/g++-11'
os.environ['CC'] = '/usr/lib/ccache/gcc-11'
```

### 7.2 RGB 转灰度核函数（`rgb2gray`）与性能剖析

下面代码基于第 3 讲框架构建 `rgb_to_grayscale_kernel`，并新增了复用输出张量的 `rgb_to_grayscale_out` 接口以剔除显存分配影响；同时开启 `--ptxas-options=-v` 以便编译器打印每个核函数的寄存器与共享内存占用情况：

```python
# based on Jeremy's Lecture 3 notebook
cuda_begin = r'''
#include <torch/extension.h>
#include <stdio.h>
#include <c10/cuda/CUDAException.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

inline unsigned int cdiv(unsigned int a, unsigned int b) { return (a + b - 1) / b;}
'''

cuda_src = cuda_begin + r'''
__global__ void rgb_to_grayscale_kernel(unsigned char* out, unsigned char* in, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = 0.2989f*in[i] + 0.5870f*in[i+n] + 0.1140f*in[i+2*n];  // fix with f found by Andreas...
}

torch::Tensor rgb_to_grayscale_out(torch::Tensor output, const torch::Tensor& input) {
    CHECK_INPUT(input);
    int h = input.size(1);
    int w = input.size(2);
    TORCH_CHECK((h == output.size(0)) || (w == output.size(1)) || (output.device() == input.device())
                || (output.scalar_type() == input.scalar_type()));
    int threads = 256;
    rgb_to_grayscale_kernel<<<cdiv(w*h,threads), threads>>>(
        output.data_ptr<unsigned char>(), input.data_ptr<unsigned char>(), w*h);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

torch::Tensor rgb_to_grayscale(const torch::Tensor& input) {
    CHECK_INPUT(input);
    int h = input.size(1);
    int w = input.size(2);
    auto output = torch::empty({h,w}, input.options());
    rgb_to_grayscale_out(output, input);
    return output;
}
'''

cpp_src = """
torch::Tensor rgb_to_grayscale(const torch::Tensor& input);
torch::Tensor rgb_to_grayscale_out(torch::Tensor outpuit, const torch::Tensor& input);
"""

import os
os.environ['CXX'] = '/usr/lib/ccache/g++-11'
os.environ['CC'] = '/usr/lib/ccache/gcc-11'

module = torch.utils.cpp_extension.load_inline(
    "test_ext", cpp_src, cuda_src, 
    functions=['rgb_to_grayscale', 'rgb_to_grayscale_out'], extra_cuda_cflags=['--ptxas-options=-v'], verbose=True)



n = 2048
t = torch.randint(0, 256, (3, n, n), dtype=torch.uint8, device="cuda")
out = module.rgb_to_grayscale(t); torch.cuda.synchronize()

import time
t0 = time.perf_counter_ns()
for i in range(10_000):
    module.rgb_to_grayscale_out(out, t)
torch.cuda.synchronize()
t1 = time.perf_counter_ns()

print((t1-t0) / 10_000 / 1_000, "µs") 


with torch.profiler.profile() as prof:
    for i in range(10_000):
        module.rgb_to_grayscale_out(out, t)
        torch.cuda.synchronize()

print(prof.key_averages().table())
```

**关键工程细节**：

- **浮点字面量后缀 `f` 的巨大影响**：若写成 `0.2989` 而非 `0.2989f`，C++ 会将其视为 `double`（FP64）常量并提升整条表达式为双精度计算。结合 Slide 05 可知，消费级 GA102 的 FP64 吞吐仅为 FP32 的 $1/64$，漏写 `f` 会导致核函数退化为 FP64 计算瓶颈。
- **异步执行与精确计时**：由于 CUDA 核函数发射是异步的，必须在循环结束后调用 `torch.cuda.synchronize()` 才能测得真实 GPU 执行时间；同时可用 `torch.profiler.profile()` 拆分 CPU 启动开销与 CUDA 核函数执行时间。
- **原型代码小瑕疵提示**：原 Notebook 中 `TORCH_CHECK` 误将各条件用 `||` 连接（严谨写法应为 `&&`），且声明中存在 `outpuit` 拼写笔误，生产代码中应修正。

### 7.3 近似 GeLU 算子融合对比（Eager vs 自定义 CUDA Kernel）

在 Eager 模式下按 PyTorch 官方公式手写近似 GeLU：

$$\text{GELU}(x) \approx 0.5 x \left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right)$$

```python
# as per the pytorch doc, implemented manually
def gelu(x):
    return 0.5 * x * (1+ torch.tanh((2/torch.pi)**0.5 * (x+0.044715 * x**3)))

x = torch.randn(1024, 1024, device="cuda")
```

验证数值一致性并对比手写 Eager 版本与 PyTorch 内置融合实现 `torch.nn.functional.gelu` 的耗时：

```python
gelu(x) - torch.nn.functional.gelu(x, approximate='tanh')
```

```python
%timeit gelu(x); torch.cuda.synchronize()
%timeit torch.nn.functional.gelu(x, approximate='tanh'); torch.cuda.synchronize()
```

**为什么手写 Eager 版本明显更慢？** 因为 `x**3`、乘 `0.044715`、加 `x`、乘系数、`tanh`、加 `1`、乘 `x`、乘 `0.5` 会拆分成 8 次独立的 CUDA 核函数启动与 8 轮全局内存读写。将其全部融合进单个 CUDA 核函数 `my_gelu_kernel` 后，每个元素仅读 1 次、写 1 次全局内存：

```python
cuda_src = cuda_begin + r'''
__global__ void my_gelu_kernel(float* out, float* inp, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = inp[i];
    out[i] = 0.5f * x * (1.0f+ tanhf(sqrtf(2.0f/3.141592653589793f) * (x+0.044715f * (x*x*x))));
}

torch::Tensor my_gelu_out(torch::Tensor output, const torch::Tensor& inp) {
    CHECK_INPUT(inp);
    int n = inp.numel();
    TORCH_CHECK((output.sizes() == inp.sizes())  || (output.device() == inp.device())
                || (output.scalar_type() == inp.scalar_type()));
    int threads = 256;
    my_gelu_kernel<<<cdiv(n, threads), threads>>>(
        output.data_ptr<float>(), inp.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

torch::Tensor my_gelu(const torch::Tensor& inp) {
    CHECK_INPUT(inp);
    auto output = torch::empty_like(inp);
    my_gelu_out(output, inp);
    return output;
}
'''

cpp_src = """
torch::Tensor my_gelu(const torch::Tensor& inp);
torch::Tensor my_gelu_out(torch::Tensor output, const torch::Tensor& inp);
"""

import os
os.environ['CXX'] = '/usr/lib/ccache/g++-11'
os.environ['CC'] = '/usr/lib/ccache/gcc-11'

gelu_module = torch.utils.cpp_extension.load_inline(
    "test_ext_gelu", cpp_src, cuda_src, 
    functions=['my_gelu', 'my_gelu_out'], extra_cuda_cflags=['--ptxas-options=-v'], verbose=True)
```

校验最大绝对误差并测速（融合后速度可直接追平 PyTorch 内置的 `F.gelu`）：

```python
(gelu_module.my_gelu(x) - gelu(x)).abs().max()
```

```python
%timeit gelu_module.my_gelu(x); torch.cuda.synchronize()
```

### 7.4 空核函数（Empty Kernel）启动延迟实测

为了量化 Slide 18 中提到的单次 Kernel Launch 固定开销（约 $3\ \mu\text{s}$），编写一个函数体完全为空的核函数 `my_empty_kernel` 并结合 `%timeit` 与 PyTorch Profiler 测量：

```python
cuda_src = cuda_begin + r'''
__global__ void my_empty_kernel(float* out, float* inp, int n) {
}

torch::Tensor my_empty_out(torch::Tensor output, const torch::Tensor& inp) {
    CHECK_INPUT(inp);
    int n = inp.numel();
    TORCH_CHECK((output.sizes() == inp.sizes())  || (output.device() == inp.device())
                || (output.scalar_type() == inp.scalar_type()));
    int threads = 256;
    my_empty_kernel<<<cdiv(n, threads), threads>>>(
        output.data_ptr<float>(), inp.data_ptr<float>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

torch::Tensor my_empty(const torch::Tensor& inp) {
    CHECK_INPUT(inp);
    auto output = torch::empty_like(inp);
    my_empty_out(output, inp);
    return output;
}
'''

cpp_src = """
torch::Tensor my_empty(const torch::Tensor& inp);
torch::Tensor my_empty_out(torch::Tensor output, const torch::Tensor& inp);
"""

import os
os.environ['CXX'] = '/usr/lib/ccache/g++-11'
os.environ['CC'] = '/usr/lib/ccache/gcc-11'

empty_module = torch.utils.cpp_extension.load_inline(
    "test_ext_empty", cpp_src, cuda_src, 
    functions=['my_empty', 'my_empty_out'], extra_cuda_cflags=['--ptxas-options=-v'], verbose=True)
```

```python
%timeit empty_module.my_empty_out(x, x); torch.cuda.synchronize()

with torch.profiler.profile() as prof:
    for i in range(10_000):
        empty_module.my_empty_out(x, x)
        torch.cuda.synchronize()
print(prof.key_averages().table())
```

### 7.5 朴素矩阵乘法（Naive Matmul）

作为分块优化的基线对照，每个线程直接从全局内存读取矩阵 `m` 的整行与矩阵 `n` 的整列，计算一个输出元素 `out[r * w + c]`：

```python
cuda_src = cuda_begin + r'''
__global__ void simple_matmul_k(float* m, float* n, float* out, int h, int w, int k) {
    int r = blockIdx.y*blockDim.y + threadIdx.y;
    int c = blockIdx.x*blockDim.x + threadIdx.x;

    if (r>=h || c>=w) return;
    float o = 0;
    for (int i = 0; i<k; ++i) o += m[r*k+i] * n[i*w+c];
    out[r*w+c] = o;
}

torch::Tensor simple_matmul(const torch::Tensor& m, const torch::Tensor& n) {
    CHECK_INPUT(m); CHECK_INPUT(n);
    int h = m.size(0);
    int w = n.size(1);
    int k = m.size(1);
    TORCH_CHECK(k==n.size(0), "Size mismatch!");
    auto output = torch::zeros({h, w}, m.options());

    dim3 tpb(16,16);
    dim3 blocks(cdiv(w, tpb.x), cdiv(h, tpb.y));
    simple_matmul_k<<<blocks, tpb>>>(
        m.data_ptr<float>(), n.data_ptr<float>(), output.data_ptr<float>(), h, w, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
'''

cpp_src = """
torch::Tensor simple_matmul(const torch::Tensor& m, const torch::Tensor& n);
"""

simple_matmul_module = torch.utils.cpp_extension.load_inline(
    "test_ext_simple_matmul", cpp_src, cuda_src, 
    functions=['simple_matmul'], extra_cuda_cflags=['--ptxas-options=-v'], verbose=True)
```

```python
a = torch.randn(1024, 1024, device="cuda")
b = torch.randn(1024, 1024, device="cuda")
%timeit simple_matmul_module.simple_matmul(a, b)

(simple_matmul_module.simple_matmul(a, b) - a@b).abs().max()
```

### 7.6 共享内存分块矩阵乘法（Tiled Matmul）与边界填充

按照 Slide 23 与 Slide 24 的原理，声明两个 $16 \times 16$ 的共享内存二维数组 `M_tile` 和 `N_tile`，沿归约维度 `k` 以步长 `TILE_SIZE` 滑动加载分块，并以三元表达式完成越界零填充：

```python
cuda_src = cuda_begin + r"""
constexpr int TILE_SIZE = 16;

__global__ void tiled_matmul_kernel(float* out, float* M, float* N, int h, int w, int k) {
  __shared__ float M_tile[TILE_SIZE][TILE_SIZE];
  __shared__ float N_tile[TILE_SIZE][TILE_SIZE];
  
  // idxes into tile
  int ir = threadIdx.y;
  int ic = threadIdx.x;
  
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  int c = blockIdx.x * blockDim.x + threadIdx.x;

  // note: cannot just exit if we want to do padding!
  
  float res = 0.0f;
  for (int K_tileidx = 0; K_tileidx < (k + TILE_SIZE -1) / TILE_SIZE; K_tileidx++) {
    // note how threadIdx.x is the fastes moving bit --> coalesced memory access
    M_tile[ir][ic] = (((r < h) && (K_tileidx * TILE_SIZE + ic < k)) ? M[r * k + K_tileidx * TILE_SIZE + ic] : 0.f);
    N_tile[ir][ic] = ((((K_tileidx * TILE_SIZE + ir) < k) && (c < w)) ? N[(K_tileidx * TILE_SIZE + ir) * w + c] : 0.f);
    //M_tile[ir][ic] = M[r * k + K_tileidx * TILE_SIZE + ic];
    //N_tile[ir][ic] = N[(K_tileidx * TILE_SIZE + ir) * w + c];
    __syncthreads();
    for (int idx = 0; idx < TILE_SIZE; idx++) {
       res += M_tile[ir][idx] * N_tile[idx][ic];
    }
    __syncthreads(); // important! (why?)
  }
  if ((r < h) && (c < w)) {
    out[r * w + c] = res;
  }
}

torch::Tensor tiled_matmul(const torch::Tensor& m, const torch::Tensor& n) {
    CHECK_INPUT(m); CHECK_INPUT(n);
    int h = m.size(0);
    int w = n.size(1);
    int k = m.size(1);
    TORCH_CHECK(k==n.size(0), "Size mismatch");
    //TORCH_CHECK((k % TILE_SIZE == 0) && (h % TILE_SIZE == 0) && (w % TILE_SIZE == 0), "Padding not done");
    auto output = torch::empty({h, w}, m.options());

    dim3 tpb(TILE_SIZE, TILE_SIZE);
    dim3 blocks(cdiv(w, tpb.x), cdiv(h, tpb.y));
    tiled_matmul_kernel<<<blocks, tpb>>>(
        output.data_ptr<float>(), m.data_ptr<float>(), n.data_ptr<float>(), h, w, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

"""
cpp_src = """
torch::Tensor tiled_matmul(const torch::Tensor& m, const torch::Tensor& n);
"""

tiled_matmul_module = torch.utils.cpp_extension.load_inline(
    "test_ext_tiled_matmul", cpp_src, cuda_src, 
    functions=['tiled_matmul'], extra_cuda_cflags=['--ptxas-options=-v'], verbose=True)
```

对整除维度（$1024 \times 1024$）进行测速，并用不能被 16 整除的非方阵（$500 \times 200$ 与 $200 \times 1000$）验证边界零填充的正确性：

```python
%timeit tiled_matmul_module.tiled_matmul(a, b)
```

```python
aa = torch.randn(500, 200, device="cuda")
bb = torch.randn(200, 1000, device="cuda")


(tiled_matmul_module.tiled_matmul(aa, bb) - aa@bb).abs().max()
```

**核函数四大关键点**：

1. **越界线程不能提前 `return`**：即便某条线程的输出坐标 `(r, c)` 越界，它仍然可能负责把合法的输入元素加载到 `M_tile` 或 `N_tile` 中，而且块内包含 `__syncthreads()`——若部分线程提前返回，将直接触发死锁。因此必须把边界检查推迟到最终写回 `out[r * w + c] = res` 处。
2. **合并访问意识**：`threadIdx.x`（即 `ic`）变化最快，无论加载 `M` 还是加载 `N`，相邻线程访问的都是内存地址连续的 `float` 元素，天然满足合并访存。
3. **成对 `__syncthreads()` 栅栏**：第一道同步保证共享内存写入完成（防 RAW），第二道同步保证本轮点积全部读完后才允许下一轮覆写（防 WAR）。

### 7.7 分块矩阵乘法的占用率（Occupancy）资源核算

在 Notebook 末尾，Thomas 对 `TILE_SIZE = 16` 的 `tiled_matmul_kernel` 在 RTX 3090（GA102）上的占用率上限做了快速估算：

- **共享内存限制**：每个线程块占用 2 个 $16 \times 16$ 的 `float` 分块，即 $2 \times 16 \times 16 \times 4\text{ B} = 2\text{ KB}$；若 SM 分配 $64\text{ KB}$ 共享内存，可容纳：
  $$\frac{64\text{ KB}}{2\text{ KB}} = 32\text{ 个线程块 / SM}$$
- **最大线程数限制**：每个线程块包含 $16 \times 16 = 256$ 条线程；GA102 单 SM 最多驻留 1536 条线程，因此最多容纳：
  $$\frac{1536}{256} = 6\text{ 个线程块 / SM}$$

综合受限于最大线程数，当前 6 个并发块总共只用掉了 $6 \times 2\text{ KB} = 12\text{ KB}$ 共享内存，片上 SRAM 仍有极大余量 $\rightarrow$ **我们完全可以选用更大的分块尺寸**（例如 `TILE_SIZE = 32`，每块 1024 线程或配合线程粗化，进一步将全局内存访问量再减半）。
