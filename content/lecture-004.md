本讲为 **GPU MODE Session 4（2024 年 2 月 3 日）**，由 **Thomas Viehmann**（MathInf GmbH）主讲，核心内容基于教材 *Programming Massively Parallel Processors*（PMPP，Wen-mei W. Hwu、David B. Kirk、Izzat El Hajj 著）**第 4 章（计算架构与调度）**与**第 5 章（内存架构与数据局部性）**，并结合完整的 PyTorch `load_inline` CUDA 实战 Notebook（基于第 3 讲 Jeremy Howard 的代码框架扩展），从 SM 硬件微架构、Warp 执行与分支发散、占用率与资源平衡、Roofline 性能模型，一路推演到算子融合与共享内存分块矩阵乘法（Tiled Matmul）。

---

## 第一部分 · 第 4 章：计算架构与调度（如何让整块 GPU 满载运行）

### 1.1 CPU 核心 vs GPU 流多处理器（SM）

从高层微架构定位看，CPU 核心（CPU Core）针对单线程低延迟优化，将大量芯片面积投入**大容量缓存（Large Cache）**、**乱序执行控制逻辑（Out-of-order Control Logic）**、**分支预测器（Branch Predictor）**和**内存预取器（Memory Prefetcher）**，仅配少量算术逻辑单元（ALU）和单一执行上下文（Execution Context）。

相比之下，GPU 的**流多处理器（Streaming Multiprocessor, SM）**针对大规模吞吐量优化：多个并行 ALU 共享同一套**取指/译码前端（Fetch / Decode）**，配备大量细粒度的每线程执行上下文（CTX）以及面向线程块的共享执行上下文（Shared Execution Context）。

- **硬件对应关系**：在实际芯片规模上，**1 个现代 SM 大致相当于 4 个精简向量化“CPU Core”**（即 4 个 SM 子分区 / Sub-partitions）。
- **程序计数器（PC）的演进**：在早期架构（**$\le$ Pascal**）中，同一 Warp 内的所有线程共享单个程序计数器；从 **Volta 及之后架构**起，每个线程都拥有独立的程序计数器（Independent Thread Scheduling）。

### 1.2 CUDA GPU 顶层架构与 RTX 3090（GA102）芯片剖面

根据 PMPP **Figure 4.1（CUDA GPU 顶层架构）**，一颗 CUDA GPU 由多组并行的 **SM** 构成：每个 SM 内部包含控制单元（Control）、并行计算单元阵列以及片上存储器（Memory）；所有 SM 通过片上互连网络经由多组 Load/Store 单元共同访问大容量的**全局内存（Global Memory）**。

以课程实战所用的 **NVIDIA RTX 3090（Ampere 架构 GA102 芯片）** 为例，其芯片级组织如下：

- **主机接口与全局调度**：顶部为 PCI Express 4.0 Host Interface 与 **GigaThread Engine**（负责将 Grid 中的 Thread Blocks 分发至各个 SM）。
- **82 个流多处理器（SM）**：完整 GA102 晶片由 7 个 GPC（Graphics Processing Cluster）组成，每个 GPC 含 6 个 TPC（每 TPC 含 2 个 SM），共 84 个 SM；RTX 3090 产品规格启用了 **82 个 SM**。
- **统一的共享 L2 缓存**：芯片中央为 **1 个所有 SM 共享的 L2 Cache**，两侧分布多组显存控制器（Memory Controller），底部配有 High-Speed Hub 与 4 条 x4 NVLink 链路。
- **消费级 GPU 的 FP64 硬件限制**：消费级/非数据中心 GPU 几乎不配置 FP64 双精度浮点单元。GA102 白皮书特别指出，完整 GA102 仅配备 168 个 FP64 单元（**每 SM 仅 2 个 FP64 单元，而 FP32 单元高达 128 个**），因此 **FP64 的理论 TFLOP 吞吐仅为 FP32 的 $1/64$**。这极少数 FP64 硬件单元仅用于确保任何包含 FP64 指令（含 FP64 Tensor Core 代码）的程序都能正确执行，而非追求双精度性能。

### 1.3 流多处理器（GA10x SM）内部微架构

依据 GA102 白皮书 **Figure 3（GA10x Streaming Multiprocessor）**，每个 SM 划分为 **4 个对称的子分区（Processing Blocks / Sub-partitions）**，关键执行规则与资源规格如下：

1. **线程块（Thread Block）到 SM 的绑定**：
   - 每个 Thread Block 必须完整分配到**同一个 SM** 上执行（GA102 每 SM 最多同时驻留 **1536 个线程**）。
   - 编程模型不提供对 Grid 内各 Block 执行次序和物理 SM 落点的控制权（注：从 Hopper 架构起引入了 Thread Block Clusters/Groups 以支持跨 SM 协作）。
2. **Warp 调度与指令发射**：
   - SM 内有 4 个子分区，每个子分区配备独立的 `L0 I-Cache + Warp Scheduler + Dispatch (32 thread/clk)`。
   - 每个时钟周期最多有 **4 个 Warp（或部分 Warp）**同时执行计算；同一时刻在同一子分区执行的线程**共享同一条指令**（即便 Volta+ 架构赋予了每线程独立 PC，同一周期被发射的活跃子集仍共享指令）。
3. **计算单元（每子分区 / 每 SM）**：
   - 每个子分区拥有 **32 个 FP32 单元**（正好对应 Warp 内每线程 1 个），其中 **16 个为 FP32/INT32 混合单元**，另 **16 个为纯 FP32 单元**（整颗 SM 合计 128 个 FP32、64 个 INT32）。
   - 每个子分区还配备 **1 个第 3 代 Tensor Core**、**4 个 LD/ST 访存单元**以及 **1 个特殊函数单元（SFU）**。
4. **寄存器文件（Register File）**：
   - 每个子分区拥有 **16K（16,384）个 32-bit 寄存器**（整 SM 合计 64K 个 32-bit 寄存器），由调度到该 SM 上的所有线程块和线程共享分配。
5. **片上 L1 数据缓存与共享内存（Shared Memory）**：
   - 4 个子分区共享位于 SM 底部的 **128 KB 统一片上 SRAM 硬件**（同时连接 4 个纹理单元 `Tex` 与 1 个第 2 代 `RT Core`）。
   - Shared Memory 容量可在 **`0 / 8 / 16 / 32 / 64 / 100 KB`** 档位之间按需配置，剩余容量（始终 $\ge 28\text{ KB}$）自动分配给 L1 Data Cache。

### 1.4 Warp 分支发散（Warp Divergence）与同步原语

考虑同一 Warp 内发生条件分支的典型代码：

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

不同代际 GPU 架构对上述分歧的处理机制截然不同：

#### 1. Pascal 及之前架构（$\le$ Pascal）

- **单 PC + 活跃掩码（Active Mask）**：Warp 内所有线程共享同一个程序计数器，硬件通过活跃掩码屏蔽未命中的分支线程。
- 执行路径严格串行化：首先仅激活满足 `threadIdx.x < 4` 的线程执行 `A; B;`，随后翻转掩码激活其余线程执行 `X; Y;`。
- **自动重汇聚（Automatic Reconvergence）**：离开 `if-else` 结构后，硬件自动在汇聚点合并全部线程，同步执行 `Z;`。
- **重要警告**：切勿在未指定参与掩码的情况下，于 `if` 分支内部执行线程间通信或同步操作（极易导致死锁或未定义行为）。
- **注记（N.B.）**：由于 GPU 指令集支持条件/谓词化（Predicated）执行及加载/存储指令，诸如 `(cond ? x[i] : 0.f)` 的典型边界判断模式会被编译器直接翻译为条件指令，**不会引发真正的 Warp 控制流发散**。

#### 2. Volta 及之后架构（$\ge$ Volta：独立线程调度）

- **每线程独立程序计数器（Per-thread PC）**：硬件追踪 Warp 内每条线程各自的 PC，并在调度时按当前 PC 相同的线程子集分组发射执行。
- **无自动重汇聚，但延迟隐藏可能更优**：两个分支的指令可以交错执行（例如先执行 `A;`，再执行 `X;`，接着 `B;`，再 `Y;`，之后满足条件的线程可能直接先执行 `Z;`，而另一组线程稍后才执行 `Z;`）。如果两个分支都需要从 DRAM 加载数据，这种交错执行能带来更好的内存延迟隐藏。
- **显式重汇聚与同步规则**：
  - 由于不再保证自动重汇聚，若需要在分支结束后重新对齐整个 Warp，必须显式调用 **`__syncwarp()`**。
  - Warp 级线程间通信原语（例如 Shuffle 指令 `__shfl_sync`）同样会同步所有参与通信的线程。
  - **`__syncthreads()`** 同步的是**整个 Thread Block 内的全部线程**，而不仅仅是单个 Warp。

#### 3. 变长循环上限导致的分歧

即便没有显式的 `if-else`，循环次数因线程而异同样会触发 Warp Divergence（PMPP 经典示例，pre-Volta 图示）：

```cuda
N = a[threadIdx.x];
for (i = 0; i < N; ++i) {
    A;
}
```

假设同一个 Warp 的 32 条线程读取到的循环上限依次为 `N = 8, 6, 7, 4, 5, 6, 8, ..., 7`。在前 4 轮迭代中全部线程处于活跃状态；从第 5 轮起，已完成循环的线程（如 `N = 4` 的线程）进入非活跃屏蔽状态，但仍占用硬件执行槽位。**在 Warp 内最慢的那条线程完成全部 8 次迭代之前，整个 Warp 都无法结束并释放资源。**

### 1.5 线程块映射、二维线程线性化与透明可扩展性

课件通过 PMPP 第 4 章的三幅核心架构图明确了软件线程网格到硬件执行的映射规则：

1. **PMPP Figure 4.2（线程块到 SM 的分配）**：每个线程块包含线程 `t0, t1, t2, ..., tm`，整块被指派给某个 SM；单个 SM 可以同时接纳并并发驻留多个线程块，只要其线程数、寄存器和共享内存总量不超限。
2. **PMPP Figure 4.7（二维线程块的线性布局）**：逻辑上按二维组织的线程块（如 $4 \times 4$ 的 $T_{0,0} \dots T_{3,3}$）在划分为 Warp 时，按**行主序（Row-Major）**展开为一维线性顺序：
   $$T_{0,0}, T_{0,1}, T_{0,2}, T_{0,3}, T_{1,0}, T_{1,1}, T_{1,2}, T_{1,3}, T_{2,0}, \dots, T_{3,3}$$
   即 **`threadIdx.x` 是变化最快的维度**，线性线程号为 $\text{tid} = \text{threadIdx.y} \times \text{blockDim.x} + \text{threadIdx.x}$（3D 时加上 $\text{threadIdx.z} \times \text{blockDim.y} \times \text{blockDim.x}$），硬件每连续 32 个线性线程组成一个 Warp。
3. **PMPP Figure 4.5（块间无同步约束带来的透明可扩展性，Transparent Scalability）**：由于 CUDA 规定 Grid 内不同 Block 之间没有内置屏障同步约束，每个 Block 可以相对于其他 Block 以任意顺序执行。因此同一个包含 8 个 Block（Block 0–7）的内核，在仅有 2 个 SM 的低端设备上会自动分 4 波依次执行，而在 4 个 SM 的高端设备上则自动分 2 波并行执行，无需修改一行代码即可透明扩展性能。

### 1.6 获取高占用率（Occupancy）与资源平衡清单

要让 GPU 硬件保持高利用率，必须同时平衡多维资源约束：

- **充足的线程块数量**：RTX 3090 拥有 82 个 SM（对比嵌入式平台 Jetson Xavier 仅有 8 个 Volta SM），Grid 中必须启动足够多的 Block 才能填满所有 SM 并实现负载均衡。
- **合理的 Block 大小**：GA102 每 SM 最多调度 **1536 个线程**（部分其他架构如 A100/H100 为 2048 线程），因此通常优先选择 **$< 512$（或能整除 1536）的 2 的幂次**作为 Block 线程数（例如 128、256、512 分别对应 12、6、3 个 Block，可满载 1536 线程；而 1024 线程每 SM 仅能放 1 个 Block，浪费 1/3 槽位）。
- **消除分支发散**：尽量避免 Warp Divergence，确保每个周期发射的指令都能驱动完整的 32 条线程有效计算。
- **规避低吞吐数据类型**：在 Gx102（GeForce / 工作站系列 GPU）上尽量避免使用 **FP64** 与 **INT64** 运算。
- **平衡 Shared Memory 与 Register File 消耗**：这两类片上资源直接决定单个 SM 上能并发驻留的 Block 数量。
  - 可使用 CUDA 的 **`__launch_bounds__`**（或在 PyTorch C++ 扩展中使用 `C10_LAUNCH_BOUNDS`）告知编译器每个 Block 的最大线程数及期望每 SM 最小活跃 Block 数，引导编译器控制每线程寄存器分配量；但需谨防过度限制引发**寄存器溢出（Register Spill）**到慢速本地内存，反而导致性能骤降。
- **占用率分析工具**：早期开发者通过 NVIDIA 提供的 Excel 表格手动核算占用率，如今该功能已完整集成在 **Nsight Compute** 中。
- **运行时查询硬件属性**：在 PyTorch 中可调用 `torch.cuda.get_device_properties(<gpu_num>)` 获取设备参数（例如 `max_threads_per_multi_processor`）；原生 CUDA Runtime API（`cudaGetDeviceProperties`，详见 [CUDA Device Management 文档](https://developer.download.nvidia.com/compute/DevZone/docs/html/C/doc/html/group__CUDART__DEVICE_g5aa4f47938af8276f08074d09b7d520c.html)）提供了更为详尽的硬件属性字段。

---

## 第二部分 · 第 5 章：内存架构与数据局部性（编写高速内核的基础）

### 2.1 PyTorch 程序的时间去向与 Thomas 经验法则

从宏观视角拆解，一个 PyTorch 程序的端到端耗时由四部分组成：

1. **Python 侧解释与控制流处理**；
2. **数据“管理开销（Administrative Overhead）”**（如分配 Tensor 元数据结构体等）；
3. **数据获取（Data Acquisition / I/O）** $\leftarrow$ **在投入 GPU 内核优化前，务必优先排查此项**；
4. **GPU 计算阶段**：
   - **固定开销**：内核启动延迟（Kernel Launch）等；
   - **内存访问**：读取输入张量、写回计算结果 $\leftarrow$ **第 5 章的核心焦点**；
   - **“真实”算术计算（FLOPs）** $\leftarrow$ **第 4 章的占用率与执行调度核心**。

**Thomas 工程经验法则（Rules of Thumb）**：

- 只要 `nvidia-smi` 显示的 GPU 利用率尚未接近 100%，就应该先优化数据加载与预处理管道（Data Acquisition），而不是急于手写 CUDA 内核。
- 只要张量规模达到数百个元素以上，“Python 很慢”以及框架数据结构管理开销通常只占**个位数百分比**。
- 算法复杂度本身当然同样关键（并行归约、扫描等并行算法将在后续章节讨论），而本讲聚焦于硬件访存与计算微架构本身。

### 2.2 内存访问瓶颈与算子融合（Kernel Fusion）

在 PyTorch 的 **Eager（即时执行）模式**下，每一个独立算子都要完整经历一次 **`读输入（HBM）→ 计算 → 写输出（HBM）`** 的往返循环。若能将多个连续算子合并为单个融合内核（Fused Kernel），执行模式便变为 **`读输入 → 连续计算、计算、计算…… → 写输出`**，大幅削减片外显存带宽消耗。

算子融合一直是 PyTorch 性能优化的主线演进方向：

- **第一代 PyTorch JIT**：最初的核心动机正是将逐点（Pointwise）算子融合进单个内核——这曾是让 PyTorch 的 LSTM 性能逼近 cuDNN 的关键技术。
- **第二代 PyTorch JIT Fuser 与 NVFuser**：进一步加入张量缩并（Contractions）等更复杂模式的融合（NVIDIA 独立开源项目 [NVIDIA/Fuser](https://github.com/NVIDIA/Fuser) 持续扩展超出 PyTorch 原生范围的融合能力）。
- **现代 TorchInductor / Triton**：同样以算子融合为核心基石之一，并支持更加复杂的算子图与分块代码生成。
- **FlashAttention**：融合与分块思想在注意力机制上的巅峰体现。

根据 Tri Dao 等人 *FlashAttention* 论文给出的典型 GPU（A100 40GB）内存层级金字塔，不同存储层级的带宽与容量差异高达数个数量级：

| 存储层级 | 典型带宽 | 典型容量 |
| :--- | :--- | :--- |
| **GPU SRAM（片上 Shared Memory / Register）** | **19 TB/s** | **20 MB** |
| **GPU HBM（片外高带宽显存 / Global Memory）** | **1.5 TB/s** | **40 GB** |
| **Main Memory（主机 CPU DRAM，经 PCIe）** | **12.8 GB/s** | **> 1 TB** |

### 2.3 计算与访存的“光速”定量建模：`rgb2gray` 案例

以处理一张 **$2048 \times 2048$**（约 $4\text{M}$ 像素）的 RGB 图像转为灰度图 `rgb2gray` 为例，逐像素分析硬件负载：

- **内存读取**：读取 3 字节（R、G、B 各 1 字节 `uint8`）；
- **索引计算**：计算像素索引 `i`（1 次 32 位整数乘法 + 1 次加法）；
- **算术计算**：5 次浮点运算（3 次乘法 + 2 次加法，务必使用 32 位 FP32）外加数据类型转换；
- **内存写入**：写回 1 字节灰度结果。

在 **RTX 3090** 上计算该内核的理论极限速度（“Speed of Light”）：

1. **显存带宽极限**：NVIDIA 标称显存带宽约 $\sim 900\text{ GB/s}$。每像素共传输 $3 + 1 = 4\text{ B}$，总数据量为 $4 \times 4\text{M} \approx 16\text{ MB}$，纯带宽耗时下限为：
   $$T_{\text{mem}} \approx \frac{16\text{ MB}}{900\text{ GB/s}} \approx 18\ \mu\text{s}$$
2. **算力计算极限**：RTX 3090 提供 $35.6\text{ TFLOP/s}$ FP32 算力与 $16.8\text{ TOP/s}$ INT32 算力，上述计算耗时按宽裕估计仅约 $\sim 2\ \mu\text{s}$（未计跨 Warp 延迟隐藏）。
3. **内核启动开销**：若使用 `%timeit` 测量，单次 Kernel Launch 约 $\sim 3\ \mu\text{s}$（可通过后文空内核实验直接测出）。
4. **注意事项**：计算其他算子的数据量时，切勿遗漏 32-bit（4 字节）或 16-bit（2 字节）的元素字节宽度。

**实测结果与工程细节**：

- 将浮点常量加上 `f` 后缀（确保走 FP32 而非 FP64）后，实测内核耗时约 **$27\ \mu\text{s}$**，已达到理论“光速”上限的 **$\sim 74\%$**。
- 代码中专门编写了 `rgb_to_grayscale_out` 函数将输出张量分配剥离出计时循环（尽管在启用 PyTorch Caching Allocator 时动态分配本身也相当快）。
- **注记（N.B.）**：内存地址对齐对带宽利用率很有帮助（读者可自行编写带偏移量的拷贝内核做对比测试）。

### 2.4 引入延迟隐藏的 Roofline 模型

当 SM 上同时驻留多个 Warp 时，**延迟隐藏（Latency Hiding）**机制允许一部分 Warp 在另一部分 Warp 等待显存数据返回期间继续执行算术指令。因此，总执行时间不再是访存时间与计算时间的简单相加（$T_{\text{mem}} + T_{\text{comp}}$），而是趋近于两者的最大值（$\max(T_{\text{mem}}, T_{\text{comp}})$），这直接导出了经典的 **Roofline 性能模型**：

- **核心横轴指标**：**计算强度（Computational Intensity）**，即每传输 1 字节全局内存所执行的浮点运算次数（$\text{FLOP/Byte}$）。
- **纵轴指标**：实际可达计算吞吐量（$\text{GFLOPS}$）。
- **受限区域划分**：
  - **内存受限区（Memory Bound，斜坡段）**：吞吐量受限于 $\text{Peak Bandwidth (GB/s)} \times \text{FLOP/B}$。课件图示中的内核 $A_1$ 与 $A_2$ 位于斜坡下方，属于内存瓶颈型算子（其中 $A_1$ 比 $A_2$ 更接近硬件带宽屋顶）。
  - **计算受限区（Compute Bound，水平屋顶段）**：当计算强度超过拐点（Ridge Point）后，吞吐量受限于硬件峰值算力 $\text{Peak Throughput (GFLOPS)}$，如图示中的内核 $A_3$。

### 2.5 CUDA 设备内存模型与变量限定符

依据 PMPP **Figure 5.2（CUDA 设备内存模型概览）**：

- **设备端代码（Device Code）**可以：
  - 读写每线程私有的 **Registers（寄存器）**；
  - 读写每线程私有的 **Local Memory（本地内存）**；
  - 读写每线程块共享的 **Shared Memory（共享内存）**；
  - 读写整个网格共享的 **Global Memory（全局内存）**；
  - 只读访问整个网格共享的 **Constant Memory（常量内存）**。
- **主机端代码（Host Code）**可以：向/从 Grid 级别的 **Global Memory** 与 **Constant Memory** 传输数据。
- *(注：另一类重要的 CUDA 内存是 Texture Memory 纹理内存，PMPP 教材未展开，故 Figure 5.2 未绘出。)*

PMPP **Table 5.1** 总结了各类 CUDA 变量声明限定符对应的物理内存空间、作用域（Scope）与生命周期（Lifetime）：

| 变量声明（Variable declaration） | 物理内存（Memory） | 作用域（Scope） | 生命周期（Lifetime） |
| :--- | :--- | :--- | :--- |
| 非数组类型的自动局部标量变量（Automatic variables other than arrays） | **Register** | Thread | Grid（线程执行期） |
| 自动数组变量（Automatic array variables） | **Local** | Thread | Grid（线程执行期） |
| `__device__ __shared__ int SharedVar;` | **Shared** | Block | Grid（块执行期） |
| `__device__ int GlobalVar;` | **Global** | Grid | Application |
| `__device__ __constant__ int ConstVar;` | **Constant** | Grid | Application |

> **课堂思考题（Slide 21）：`rgb2gray` 内核实际用到了哪些种类的内存？**
> - **Global Memory**：指针 `in` 和 `out` 指向显存中的输入 RGB 图像与输出灰度图张量；
> - **Registers**：线程内的自动标量变量 `i`、中间浮点乘加临时值（`ptxas` 实测使用 14 个寄存器）；
> - **Constant Memory（`cmem[0]`）**：内核函数参数（`out`、`in`、`n`）以及编译器放置的常量表（`ptxas` 实测占用 `372 bytes cmem[0]`）。该内核未使用 Shared Memory 与 Local Memory。

### 2.6 分块（Tiling）原理与工程实践

#### 1. 为什么矩阵乘法必须使用 Tiling？

考察两个 $n \times n$ 矩阵相乘：

- 共有 $n^2$ 个输出元素，每个输出元素需要读取 $2n$ 个输入元素（一行 + 一列）；
- 每个输入元素在数学上会被复用 **$n$ 次**，但朴素实现每次计算都直接从 Global Memory（主存）重新读取，导致每个输入元素被重复从 HBM 读取 $n$ 次，效率极低；
- 优化目标是把输入数据加载到片上高速 SRAM（Shared Memory）中**反复复用**。类似的局部性复用结构同样存在于**卷积（Convolution）**与 **FlashAttention** 中。

#### 2. 二维分块策略

将输入矩阵 $A$、$B$ 与输出矩阵 $C$ 均划分为边长为 `TILE_SIZE`（例如 $16 \times 16$）的子块（Tiles）：

- 假设 `TILE_SIZE` 整除 $n$，则每个输出子块 $C_{\text{sub}}$ 仅依赖于 $A$ 对应行带上的 $n / \text{TILE\_SIZE}$ 个子块和 $B$ 对应列带上的 $n / \text{TILE\_SIZE}$ 个子块，合计 **$2n / \text{TILE\_SIZE}$** 个大小为 $\text{TILE\_SIZE} \times \text{TILE\_SIZE}$ 的输入子块；
- 全矩阵共有 $(n / \text{TILE\_SIZE})^2$ 个输出子块，因此每个输入元素仅需从主存读取 **$n / \text{TILE\_SIZE}$ 次**（相比朴素实现减少了 `TILE_SIZE` 倍全局内存读取）；
- 需将当前步的输入子块存入 **Shared Memory**，使其能被同一 Thread Block 内的不同线程复用 `TILE_SIZE` 次；
- 最直观的线程配置是每个 Thread Block 启动 **$\text{TILE\_SIZE}^2$** 个线程（每线程负责加载 1 个 $M$ 元素、1 个 $N$ 元素，并累加 1 个输出元素）。

#### 3. 工程实现要点（Slide 24）

- **非整除边界填充（Tile Padding）**：当 `TILE_SIZE` 不能整除矩阵维度 $n$（如 $3 \times 3$ 矩阵配 $2 \times 2$ 分块）时，需在读写全局内存处进行边界检查：读取越界位置时向 Shared Memory 填入 **`0.0f`**，写回输出时仅合法坐标写入。例如在 $3 \times 3$ 矩阵第 2 步分块中，加载 $M$ 子块时线程 `(0, 1)`、`(1, 1)` 越界，加载 $N$ 子块时线程 `(1, 0)`、`(1, 1)` 越界，均需补零。
- **三元表达式写法**：推荐使用三元运算符 `(valid ? x[i] : 0.0f)` 表达越界补零，它在直观上与无分支发散契合（即使写成 `if` 语句，编译器通常也会将其编译为条件/谓词加载指令）。
- **权衡 Shared Memory 与占用率**：分块越大复用越多，但单块 Shared Memory 消耗按 $\text{TILE\_SIZE}^2$ 增长，需平衡 SM 占用率。
- **两次屏障同步（`__syncthreads()`）**：在完成 Shared Memory 读取（加载）后、以及完成本轮乘加计算进入下一轮加载前，**切勿遗漏两次 `__syncthreads()`**（课堂问题：*为什么两次都必不可少？* —— 详析见精学版双屏障不变量推导）。
- **后续进阶方向**：之后将进一步讨论如何调整单个线程承担的工作量，即**线程粗化（Thread Coarsening）**。

### 2.7 进阶分块与算子融合：FlashAttention

Tri Dao 等人的 **FlashAttention** 是高级分块与深度算子融合的代表作：

- **分块数据流**：外层循环（Outer Loop）遍历 $K^T$（$d \times N$）与 $V$（$N \times d$）分块并拷贝至片上 SRAM，内层循环（Inner Loop）遍历 $Q$（$N \times d$）分块拷贝至 SRAM，在 SRAM 上直接完成 $QK^T$ 矩阵乘、Mask、在线 Softmax、Dropout 以及乘以 $V$ 的全套融合计算，仅将最终输出 $\text{sm}(QK^T)V$（$N \times d$）写回 HBM，彻底避免了 $O(N^2)$ 中间注意力矩阵往返 HBM。
- **实测收益**：在 GPT-2 注意力层基准测试中，PyTorch 原生拆分执行（Matmul → Mask → Softmax → Dropout → Matmul）总计耗时约 **17 ms**，而 FlashAttention 单个融合内核仅耗时约 **2.3 ms**，带来 **3× 的 GPT-2 端到端训练加速**，对更大规模模型收益更加显著。
- **课后挑战练习**：尝试从零手写实现 FlashAttention。

### 2.8 本讲总结与参考文献

**第 4 章与第 5 章核心要点**：

- 理解 GPU 如何按 Thread / Warp / Block 层次组织并行计算；
- 尽可能充分利用硬件资源（Occupancy），平衡线程、寄存器与共享内存瓶颈；
- 避免 Warp 分支发散（Thread Divergence）；
- 运用 Roofline 模型与“理论极限速度”评估内核性能；
- 尽量减少对 Global Memory 的冗余读写。

**下一章预告**：如何读写连续且对齐的全局内存地址（**合并内存访问，Coalesced Memory Access**）及其硬件工作细节。

**官方参考资料（Sources）**：

- Wen-mei W. Hwu, David B. Kirk, Izzat El Hajj: *Programming Massively Parallel Processors* (PMPP)
- NVIDIA Ampere GA102 GPU Architecture Whitepaper（提醒：白皮书参数需结合设备属性查询 API 交叉核对）：[nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf)
- Inside Volta（独立线程调度架构深度解析）：[https://developer.nvidia.com/blog/inside-volta/](https://developer.nvidia.com/blog/inside-volta/)
- Tri Dao et al.: *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, [https://arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)

---

## 第三部分 · 配套实战 Notebook 完整代码与基准实测（`cuda-mode-session-4.ipynb`）

以下完整保留 Thomas Viehmann 课堂演示 Notebook 的全部代码单元，并附注原始运行环境（**RTX 3090 / `sm_86` / CUDA 12.1**）的 `ptxas` 编译器资源统计与实测性能输出。

### 3.1 编译环境配置

安装 `ninja`、`g++-11` 与 `ccache`，并通过环境变量启用 `ccache` 加速 PyTorch C++/CUDA 内联扩展的重复编译：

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

### 3.2 `rgb_to_grayscale` 内核、FP32 常量修复与 Profiler 性能拆解

该代码基于 Lecture 3 中 Jeremy Howard 的模板扩展：添加了 `rgb_to_grayscale_out` 以在基准循环中剥离显存分配开销，修复了浮点常量缺少 `f` 后缀导致触发 FP64 的问题（`// fix with f found by Andreas...`），并在编译参数中传入 `--ptxas-options=-v` 查看寄存器与内存占用。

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

**RTX 3090（`sm_86`）编译与运行输出摘要**：

- **`ptxas` 报告**：`Used 14 registers, 372 bytes cmem[0]`（0 字节栈帧与寄存器溢出）。
- **`perf_counter_ns` 平均耗时**：`26.803 µs`。
- **PyTorch Profiler 摘要（10,000 次调用）**：
  - `rgb_to_grayscale_kernel` 平均 CUDA 耗时：**`26.941 µs`**（占 GPU 总时间 100%）；
  - `cudaLaunchKernel` 平均 CPU 耗时：**`3.259 µs`**；
  - `cudaDeviceSynchronize` 平均 CPU 耗时：**`21.943 µs`**。

### 3.3 近似 GELU 算子融合实战

作为算子融合（Kernel Fusion）的直观范例，首先按照 PyTorch 官方文档在 Python Eager 模式下手写 Tanh 近似版 GELU，并与 PyTorch 内置的融合实现对比：

```python
# as per the pytorch doc, implemented manually
def gelu(x):
    return 0.5 * x * (1+ torch.tanh((2/torch.pi)**0.5 * (x+0.044715 * x**3)))

x = torch.randn(1024, 1024, device="cuda")
```

验证数值等价性并对比执行速度：

```python
gelu(x) - torch.nn.functional.gelu(x, approximate='tanh')
```

```python
%timeit gelu(x); torch.cuda.synchronize()
%timeit torch.nn.functional.gelu(x, approximate='tanh'); torch.cuda.synchronize()
```

**实测结果**：
- 手写 Eager PyTorch `gelu(x)`：**`435 µs ± 1.82 µs`**（每一步逐点运算都独立启动内核并往返 HBM 读写完整 $1024 \times 1024$ 张量）；
- 内置融合版 `torch.nn.functional.gelu(x, approximate='tanh')`：**`61.6 µs ± 1.21 µs`**（快 **7.06×**）。

#### 手写融合 CUDA GELU 内核（为何 Eager 版这么慢？）

将整个公式融合为单次全局内存读取、片上寄存器内连贯计算、单次全局内存写回：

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

校验最大绝对误差并计时：

```python
(gelu_module.my_gelu(x) - gelu(x)).abs().max()
```

```python
%timeit gelu_module.my_gelu(x); torch.cuda.synchronize()
```

**RTX 3090 实测输出**：
- **`ptxas` 报告**：`Used 12 registers, 372 bytes cmem[0]`（0 字节溢出）；
- **最大绝对误差**：`2.3842e-07`；
- **执行耗时**：**`55.9 µs ± 1.32 µs`**，相比 Eager PyTorch 提速 **7.78×**，甚至略快于 PyTorch 内置 `F.gelu`（`61.6 µs`）。

### 3.4 空内核测量 Kernel Launch 固定延迟

为了准确剥离内核启动与同步的固定开销，构造一个完全空函数体的 `my_empty_kernel`：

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

**RTX 3090 实测输出**：
- **`ptxas` 报告**：`Used 4 registers, 372 bytes cmem[0]`；
- **`%timeit` 含同步总耗时**：**`15.6 µs ± 261 ns`**；
- **PyTorch Profiler 细粒度拆分**：
  - `cudaLaunchKernel`（CPU 侧发射）：`4.218 µs`；
  - `my_empty_kernel`（GPU 侧空执行）：**`3.000 µs`**（即课件 Slide 18 所引用的 $\sim 3\ \mu\text{s}$ 启动开销）；
  - `cudaDeviceSynchronize`（CPU 同步等待）：`1.002 µs`。

### 3.5 朴素矩阵乘法（Simple Matmul）

每个线程直接从全局内存读取 $M$ 的一整行和 $N$ 的一整列，计算输出矩阵的一个元素：

```python
## Matmul
```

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

**RTX 3090 实测输出**：
- $1024 \times 1024$ FP32 耗时：**`934 µs ± 1.42 µs`**；
- 与 `a @ b` 最大绝对误差：`0.0002`。

### 3.6 共享内存分块矩阵乘法（Tiled Matmul）与占用率分析

使用 `TILE_SIZE = 16` 的静态共享内存分块，包含完整非整除尺寸的越界补零三元加载与循环内双 `__syncthreads()` 同步：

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

性能基准与非整除矩阵尺寸正确性验证：

```python
%timeit tiled_matmul_module.tiled_matmul(a, b)
```

```python
aa = torch.randn(500, 200, device="cuda")
bb = torch.randn(200, 1000, device="cuda")


(tiled_matmul_module.tiled_matmul(aa, bb) - aa@bb).abs().max()

```

**RTX 3090 实测输出**：
- **`ptxas` 报告**：`Used 36 registers, 2048 bytes smem, 388 bytes cmem[0]`（两块 $16 \times 16 \times 4\text{ B} = 1024\text{ B}$ 共计 2048 字节共享内存）；
- **$1024 \times 1024$ 耗时**：**`707 µs ± 6.36 µs`**（相比朴素版的 `934 µs` 提速约 **1.32×**）；
- **非整除尺寸验证（$500 \times 200$ 乘 $200 \times 1000$）**：最大绝对误差 `4.5776e-05`。

#### Notebook 末尾占用率估算笔记（Occupancy?）

以 `TILE_SIZE = 16`（每块 256 线程、2 KB 共享内存）部署在 RTX 3090（每 SM 1536 线程、假设 64 KB 共享内存档位）为例：

- **Shared Memory 维度**：$64\text{ KB} / 2\text{ KB} \rightarrow 32$ 个 Block；
- **Threads 维度**：$1536 / 256 \rightarrow 6$ 个 Block；
- **结论**：共享内存远未成为瓶颈，$\rightarrow$ **我们完全可以负担更大的分块尺寸（Larger Tiles）**。
