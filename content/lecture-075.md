本讲为 **GPU MODE × ScaleML 2025** 联合专场（Lecture 75），由两份深度互补的硬件与系统报告组成：上半场由 **William Brandon**（MIT 6.S894 联合主创、Anthropic 性能优化工程师）主讲 ***GPU Programming Fundamentals: A Hardware-First Perspective***，从两个反直觉的 CUDA 启动配置谜题出发，自底向上剖析 SM 微架构、Warp 调度器、隐式 SIMD、时间复用与波次量化（Wave Quantization）；下半场由 **Simran Arora**（Stanford Hazy Research）主讲 ***Towards Simple Abstractions for Hardware-Efficient AI Kernel Programming (ThunderKittens)***，从 H100 张量核心算力墙切入，系统阐述 16×16 Tile 抽象（ThunderKittens）、内存布局三原则、生产者-消费者异步调度模板（LCF）、整模型超大核（MegaKernels）以及面向 Hopper++ 硬件协同设计的线性注意力架构（BASED）。

> **内容结构说明**：全文严格按两份原始幻灯片逐页完整整理，保留全部原始代码片段、硬件参数、公式推导、开源仓库链接与工程基准数据。第一部分对应 William Brandon 全部 45 页幻灯片（并补充与下篇衔接的 Roofline、共享内存 Bank 与 Tensor Core 分块层次工程说明）；第二部分对应 Simran Arora 全部 58 页幻灯片（并给出完整的 ThunderKittens C++ 嵌入式 DSL 核心原语与 LCF 模板代码说明）。

---

## 第一部分：GPU 编程基础——硬件优先视角（William Brandon）

> **原始讲义**：*GPU Programming Fundamentals: A Hardware-First Perspective*（William Brandon, August 2025，共 45 页）

### 1.1 讲者背景与课程定位（Slides 1–5）

本场报告面向**任何未来可能编写 GPU 内核（Kernel）的开发者**——无论使用何种编程语言或前端（CUDA、HIP、Triton、Mojo 等）。报告采取**自底向上（Bottom-Up）**的硬件优先构建路径：即便是有一定经验的内核工程师，也能借助物理硬件心智模型重新审视并发配置与性能退化问题。

William Brandon 的研究与工程经历横跨三个方向：
1. **深度学习编译器（Deep Learning Compilers）**；
2. **大语言模型效率研究**，并与 **Jonathan Ragan-Kelley** 和 **Nikita Lazarev** 在 MIT 联合开设课程 **6.S894（"Accelerated Computing"）**；
3. **前沿推理加速工程**（在 Anthropic 优化 Claude 的运行性能）。

MIT 6.S894 课程实验材料已全面公开，讲者特别推荐阅读前两个基础实验：
- **Lab 1**：`http://bit.ly/4lMkoBz`
- **Lab 2**：`http://bit.ly/4mPB2Bu`

---

### 1.2 CUDA 的逻辑编程视图与两个性能谜题（Slides 6–17）

在标准的 CUDA 编程模型中，一个核函数（Kernel）通过 `__global__` 声明，并在主机端使用三重尖括号语法指定**线程块数量（Number of blocks）**与**每块线程数（Number of threads per block）**来启动：

```cpp
__global__ void my_kernel(...) {
    ...
}

// <<<Number of "blocks", Number of "threads per block">>>
my_kernel<<<128, 1024>>>(...);
```

按照 CUDA 呈现给程序员的**逻辑抽象视图**，上述调用启动了一个由 **128 个独立线程块（Blocks）** 组成的网格（Grid），每个线程块内部包含 **1024 个线程（Threads）**，总计 $128 \times 1024 = 131,072$ 个并行线程。然而，这一逻辑视图虽然**有用，却是不完整的（Useful, but incomplete）**——它隐藏了底层物理执行拓扑，从而引发两个经典的反直觉性能谜题。

#### 谜题一：线程数减少为 1/4，速度却常常几乎相同？（Slides 8–12）

对比以下两种启动配置（假设二者完成的总计算量相同，且每个线程块分配到相同数量的工作负载）：

```cpp
// 配置 A：128 个 block × 1024 线程/block = 131,072 线程
my_kernel<<<128, 1024>>>(...);

// 配置 B：128 个 block × 256 线程/block = 32,768 线程（线程数减少 4×）
my_kernel<<<128, 256>>>(...);
```

- **实测现象**：在许多实际核函数中，配置 A 与配置 B 的运行速度**往往几乎相同（Often, ~same speed!）**。
- **核心疑问**：线程并发度骤降为原来的 $1/4$，为何硬件吞吐没有同比下降？

#### 谜题二：Block 数量仅增加约 4%，速度却可能慢 2 倍？（Slides 13–16）

对比以下两种启动配置（在 NVIDIA H100 等典型高端 GPU 上）：

```cpp
// 配置 A：128 个 block × 1024 线程/block
my_kernel<<<128, 1024>>>(...);

// 配置 C：133 个 block × 1024 线程/block（仅增加 5 个 block，工作量增幅 < 4%）
my_kernel<<<133, 1024>>>(...);
```

- **实测现象**：总工作量仅增加约 $3.9\%$（$\approx 4\%$），但配置 C 的墙钟运行时间**有时会变慢约 2 倍（Sometimes, ~2x slower!）**。
- **核心疑问**：为什么跨越某个极小的 Block 数量阈值会导致近乎翻倍的延迟悬崖？

---

### 1.3 GPU 的真实物理硬件结构：SM 与 Warp 调度器（Slides 18–32）

要解开上述两个谜题，必须抛开纯逻辑抽象，直接回答：**一台 GPU 在物理硅片上究竟是什么？**

1. **GPU 是由大量“小方块”构成的阵列**：这些物理微架构模块称为**流式多处理器（Streaming Multiprocessors, SMs）**。
2. **SM 的数量级**：现代数据中心 GPU 的 SM 数量级在 **~100 个**左右（例如 **NVIDIA H100 SXM5** 拥有 **132 个 SM**）。
3. **单个 SM 的内部结构**：`1 SM = 4 个子分区`，在架构文档中常被称为**象限（Quadrants）**、**分区（Partitions / Sub-cores）**或**线程束调度器（Warp Schedulers）**。
4. **什么是 Warp 调度器（Warp Scheduler）？**
   - **本质类比（硬件同构视角）**：**一个 Warp 调度器本质上就像一个特化为执行 SIMD 指令的 CPU 核心（a CPU core specialized for running SIMD instructions）**。
   - 具体体现在三个微架构属性上：
     - **顺序指令发射**：按程序顺序持续发射指令流；
     - **维护执行状态**：保存当前运行程序的程序计数器（Program Counter, PC）与寄存器状态（Registers）；
     - **驱动功能单元**：连接各类硬件功能单元（Functional Units），用于执行算术运算（ALU/FMA/Tensor Core/SFU）以及访问主存/片上存储（LD/ST 单元）等。

---

### 1.4 数量级核对：十万级逻辑线程如何映射到百级物理调度器？（Slides 33–38）

进行一次直接的硬件算术核对（Sanity Check）：

- **软件侧逻辑线程数**：例如 `kernel<<<128, 1024>>>(...)` 一次性声明了 $128 \times 1024 = 131,072$ 个线程。
- **硬件侧物理调度器数**：以 **NVIDIA H100 GPU** 为例，整卡仅有：

$$132\text{ SMs} \times 4\text{ Warp Schedulers/SM} = 528\text{ 个物理 Warp 调度器}$$

逻辑线程数（131,072）与物理调度器数（528）相差超过两个数量级。硬件通过**三层映射机制**弥合这一差距：

#### 机制一：Warp 调度器执行隐式 SIMD 指令（每次 32 线程，Slide 35）

CPU 与 GPU 在向量并行表达方式上存在根本差异——CPU 采用**显式 SIMD（Explicit SIMD）**，程序员或编译器必须显式声明向量类型与向量内建函数；GPU 采用**隐式 SIMD（Implicit SIMD / SIMT）**，程序员编写标量风格代码，硬件调度器自动将每 **32 个连续线程（1 个 Warp）** 打包，用一条指令驱动 32 条标量数据通路同步执行：

| 对比维度 | CPU —— 显式 SIMD（以 AVX-512 为例） | GPU —— 隐式 SIMD（SIMT Warp） |
| :--- | :--- | :--- |
| **代码写法** | `fp32x16 x = {...};`<br>`fp32x16 y = {...};`<br>`fp32x16 z = vector_add_fp32x16(x, y);` | `float x = ...;`<br>`float y = ...;`<br>`float z = x + y;` |
| **单条指令并行度** | 单条指令发射 $\to$ 并行执行 **16 次**标量加法 | 单条指令发射 $\to$ 并行执行 **32 次**标量加法（服务 32 个连续线程） |

仅靠 32 路 SIMD，单个 SM 内的 4 个 Warp 调度器每个时钟周期就能同时驱动 $4 \times 32 = 128$ 个线程；整张 H100 在同一瞬间至少需要：

- **打满单个 SM 的最低线程数**：$4\text{ Warp 调度器} \times 32\text{ 线程/Warp} = \mathbf{128\text{ 线程}}$；
- **打满整卡 H100 的最低线程数**：$132\text{ SMs} \times 128\text{ 线程/SM} = \mathbf{16,896\text{ 线程}}$。

> **注**：$16,896$ 只是填满发射槽位的**绝对下界**；为了掩盖指令流水线延迟与片外显存访存延迟，实际通常需要更多常驻线程（提升 Occupancy / TLP）。

#### 机制二：时间复用（TLP）与单 Warp 指令级重叠（ILP）（Slides 36–37）

指令从发射到结果写回存在多周期的**指令延迟（Instruction Latency）**（例如 FP32 FMA 约 4 周期，SMEM 加载约 20–30 周期，HBM 访存高达数百周期）。Warp 调度器通过两种手段隐藏延迟：

1. **线程级并行——跨 Warp 时间复用（Slide 36）**：当调度器向 `threads 0–31`（Warp 0）发射一条高延迟指令后，无需空等其完成，下一周期即可切换至 `threads 32–63`（Warp 1）发射指令，随后再切回 `threads 0–31` 形成交错执行（CPU 的同步多线程 SMT 同样具备类似思想，但 GPU 依靠超大容量物理寄存器文件实现**零开销上下文切换**）：

```text
Time (cycles) --->
Issue: [Warp 0 (0-31)] [Warp 1 (32-63)] [Warp 0 (0-31)] [Warp 1 (32-63)] ...
       |<---- Instruction Latency ----->|
                       |<---- Instruction Latency ----->|
```

2. **指令级并行——单 Warp 内无依赖指令重叠（Slide 37）**：即使在单个 Warp 内部，只要指令间不存在数据依赖（pattern 合适，例如循环展开后的独立访存或独立 FMA 链），调度器也可以在第一条指令的延迟窗口内连续发射 `threads 0–31` 的后续独立指令（与 CPU 流水线/乱序重叠同理）：

```text
Time (cycles) --->
Issue: [Warp 0 op0] [Warp 0 op1] [Warp 0 op2] [Warp 0 op3] ...
       |<------ op0 Latency ------>|
                    |<------ op1 Latency ------>|
```

#### 机制三：超出 SM 容量的 Block 串行分波执行（Slides 34, 41）

当 Grid 中的线程块总数超过 GPU 上 SM 所能同时驻留的容量时，硬件线程块调度器（GigaThread Engine）会将多出来的 Block **排队串行（Run serially）**分批派发到空闲 SM 上。

- **示例（Slide 41）**：在拥有 **132 个 SM** 的 H100 上启动 **396 个 Block**（假设每个 SM 同时驻留 1 个 Block），则每个 SM 依次执行 $396 / 132 = \mathbf{3}$ 个 Block（即 **3 个完整波次 / Waves**）。

---

### 1.5 谜题揭晓与微架构补充讨论（Slides 39–45）

掌握上述三条硬件机制后，开篇的两个谜题迎刃而解：

1. **解开谜题一（`<<<128, 1024>>>` vs `<<<128, 256>>>` 速度相近，Slides 39–40）**：
   - 两种配置均启动 128 个 Block，恰好一对一映射到 128 个 SM 上。
   - 在单个 SM 内，`1024` 线程对应 32 个 Warp（每个调度器分到 8 个 Warp），而 `256` 线程对应 8 个 Warp（每个调度器分到 2 个 Warp），**二者都已超过打满单 SM 发射槽位所需的 128 线程基线**。
   - 当核函数本身具备一定指令级并行（ILP）或较短依赖链时，每个调度器 2 个 Warp 已经足以将 128 个 SM 的功能单元或带宽打满，因此再把线程数提高 4 倍到 1024 往往不会带来额外加速。

2. **解开谜题二（`<<<128, 1024>>>` vs `<<<133, 1024>>>` 慢近 2 倍，Slides 42–43）**：
   - 在 **132 个 SM** 的 H100 上，假设每个 1024 线程的 Block 占满单个 SM 的常驻资源（每次每 SM 运行 1 个 Block）。
   - 启动 **128 个 Block** 时，$128 \le 132$，全部 Block 在**第 1 个波次（Wave 1）**内并发完成（耗时 $1T$）。
   - 启动 **133 个 Block** 时（增幅 $< 4\%$），前 132 个 Block 填满 132 个 SM 形成 Wave 1，**多出的第 133 个 Block 必须等待某个 SM 空闲后才能进入 Wave 2 串行执行**！结果整卡 131 个 SM 空转等待那 1 个 SM 跑完第 2 个 Block，总延迟直接跳升至接近 $2T$（**波次量化效应 / Wave Quantization / Tail Effect**）。

3. **Bonus 硬件微架构问答（Slides 44–45）**：
   - **不同线程存在不同控制流（分支分歧 / Warp Divergence）怎么办？**
     - 一阶近似机制是**掩码执行（Masking / Predicated Execution）**：由于一个 Warp 内 32 个线程共享指令发射流，遇到 `if/else` 分歧时，硬件依次执行两个分支路径，并在执行其中一条路径时通过活跃掩码（Active Mask）屏蔽掉不满足条件的线程通道（Lane）。
   - **既然 Warp 调度器就像核心，为什么硬件还要把 4 个调度器聚合成 SM，而不是直接堆砌独立调度器？**
     - 核心原因在于**片上共享暂存内存（Shared Scratchpad Memory / Shared Memory）**：将 4 个 Warp 调度器聚合在同一个 SM 内，使属于同一线程块（CTA）的多个 Warp 能够共享同一块低延迟、高带宽的片上 SRAM，以及共享 L1 指令/数据缓存与块内屏障同步，从而实现数据分块复用（Tiling）。
   - **更前沿的硬件特性（Q&A 延伸）**：
     - **Thread Block Clusters**（Hopper 架构引入，允许跨 SM 直接访问分布式共享内存 DSMEM）；
     - **Tensor Cores**（专用矩阵乘加单元，按 Warp 或 Warpgroup 粒度执行 `MMA` / `WGMMA`）；
     - **TMA（Tensor Memory Accelerator）**（硬件异步多维张量搬运引擎，解耦地址计算与数据预取）。

#### 硬件优先视角下的内核瓶颈诊断延伸框架

将 William Brandon 的 SM/Warp 物理模型与现代 AI 计算内核（GEMM / Attention）的实测瓶颈结合，完整诊断链路涵盖五个层级：

| 诊断维度 | 核心硬件机制 | 典型性能退化症状与优化动作 |
| :--- | :--- | :--- |
| **1. Roofline 算力/带宽界定** | 比较核函数算术强度 $\text{AI} = \text{FLOPs}/\text{Bytes}$ 与硬件脊点 $\text{AI}_{\text{ridge}} = \frac{\text{Peak TFLOP/s}}{\text{HBM BW}}$ | $\text{AI} < \text{AI}_{\text{ridge}}$ 受限显存带宽（需算子融合/Tiling）；$\text{AI} > \text{AI}_{\text{ridge}}$ 受限算力（需转入 Tensor Core / 消除发射停顿） |
| **2. 网格与波次量化** | Grid Block 数与 SM 数量（如 H100 132 SM）及每 SM 驻留 Block 数的整除关系 | Tail Effect 导致近 2× 退化；优化：按 SM 数对齐分块，或采用**持久化核函数（Persistent Kernel）**动态领取 Tile 任务 |
| **3. 全局合并访存（Coalescing）** | Warp 内 32 线程访问连续对齐的 128B 缓存行（Cache Line）或 32B 扇区（Sector） | 跨步/随机访存导致多倍内存事务放大；优化：重排张量主序（Row/Col Major）、向量化 `float4`/16B 载入或使用 Hopper TMA |
| **4. 共享内存 Bank 冲突** | 共享内存按 4B 宽度划分为 32 个物理 Bank（NVIDIA）；同周期不同地址落入同 Bank 触发串行化 | $N$-way Bank Conflict 使 SRAM 有效带宽骤降为 $1/N$；优化：Padding 或 **XOR Swizzling**（128B 原子块重映射） |
| **5. Tensor Core 分块与异步流水** | **Grid $\to$ CTA（SMEM Tile）$\to$ Warp/Warpgroup $\to$ MMA Atom**（如 `m16n8k16` / `wgmma.m64nNk16`） | 同步加载导致 Tensor Core 周期性空转；优化：双缓冲/多级环形缓冲区 + `cp.async` 或 TMA + Warp Specialization 重叠搬运与计算 |

---

## 第二部分：面向硬件高效 AI 内核的简洁抽象——ThunderKittens（Simran Arora）

> **原始讲义**：*Towards simple abstractions for hardware-efficient AI kernel programming*（Simran Arora, ScaleML 2025，共 58 页）

### 2.1 动机：为何 AI 软件抽象价值数十亿美元？（Slides 1–4）

现代大模型沿着“**海量参数模型 + 海量算力训练**”的规模化路径高速演进（Slide 3 引用 NVIDIA 首席科学家 Bill Dally 2023 年算力增长曲线），使底层内核效率直接演变为巨大的经济问题：

- **硬件支出规模**：NVIDIA 2025 年第二季度单季营收已超过 **470 亿美元（> 47Bn USD）**。
- **集群运行成本**：核心 AI 内核往往在价值**数亿美元（100M+ USD 级）**的 GPU 集群上连续运行数月之久（同时覆盖训练与推理阶段）。
- **跨代硬件性能塌方**：针对上一代 GPU 精心调优的“硬件高效算法”，在迁移至下一代架构（如 **Ampere $\to$ Hopper**、**Hopper $\to$ Blackwell**）时往往会出现严重的性能退化。
- **核心结论**：**低效软件直接浪费了价值数十亿美元的算力——AI 算力极其昂贵！**

下半场报告围绕四个主题展开（Slide 4）：
1. **AI 硬件导论**（Introduction to AI hardware）；
2. **ThunderKittens：面向 AI 内核的 Tile 级编程抽象**（Tile-based programming for AI kernels）；
3. **硬件真正偏爱怎样的模型架构？**（What architecture does the hardware prefer?）；
4. **未来关键方向**（Key directions）。

---

### 2.2 AI 硬件基础：内存层级、张量核心黄金法则与 GPU 并行模型（Slides 5–21）

#### 处理器、存储层级与三大硬件性能指标（Slides 5–8）

- **基本计算模型（Slide 5）**：处理器包含**取指/译码单元（Fetch/Decode）**、**算术逻辑执行单元（ALU / Execution Unit）**以及**执行状态（Execution State：寄存器 R0, R1, R2...）**。处理器通过不同线程（Executors）执行指令，指令修改执行状态；**核函数（Kernel）**是运行在硬件上的基本软件单元，负责**加载数据（Load） $\to$ 执行计算（Compute） $\to$ 写回结果（Store）**。
- **存储层级与缓存（Slides 6–7）**：主存与处理器之间存在显著的**内存访问延迟（Memory access latency）**；引入**存储层级与缓存（Memory Hierarchy / Caching）**的核心目标，是降低高频复用数据的访问延迟。
- **三大硬件性能指标（Slide 8）**：
  1. **内存带宽（Memory bandwidth）**：单位时间内处理器与内存之间能够搬运的数据量；
  2. **计算带宽（Compute bandwidth）**：单位时间内处理器能够完成的浮点运算次数（FLOP/s）；
  3. **通信带宽（Comms bandwidth）**：单位时间内设备之间能够传输的字节数（Bytes/s）。
  - *关键强调*：上述三项均是**物理硬件属性**，而非软件或算法本身的属性。

#### GPU 存储/计算层级与张量核心的绝对主导地位（Slides 9–13）

在物理芯片上（Slides 9–10），GPU 由众多 **SM（Streaming Multiprocessors）**、片上 **L2 Cache**、片外高带宽内存 **HBM** 以及板级供电电路（电感、电容、功率级）组成。每个 SM 内部并非只有一种执行单元，而是包含多种吞吐差异悬殊的专用计算单元。

以 **NVIDIA H100** 为例，单卡不同执行单元的峰值算力对比如下（Slide 12）：

| H100 执行单元类型 | 典型运算 | 峰值算力（TFLOP/s） | 相对 Tensor Core 的算力占比 |
| :--- | :--- | :---: | :---: |
| **SFU（特殊函数单元）** | `exp`、`log`、`rsqrt` 等超越函数 | **7.5 TFLOPs** | $\approx 0.76\%$（慢 **132×**） |
| **FMA（通用标量/向量核心）** | FP32 乘加（原页标注 `60 FLOPs`，实际为 60+ TFLOPs） | **~60 TFLOPs** | $\approx 6.1\%$（慢 **16.5×**） |
| **Tensor Cores（张量核心）** | BF16 矩阵乘加（MMA / WGMMA） | **989 TFLOPs** | **100%**（绝对主力） |

由此得出两句直击本质的硬件定律（Slides 12–13）：
- **本质现状**：**“从效果上看，只有当 Tensor Cores 在运转时，GPU 才算运行在 100%；一旦 Tensor Cores 停工，GPU 几乎等于运行在 0%。”**
- **硬件感知 AI 的黄金法则（Golden Rule）**：**最大化利用 Tensor Cores！**
- **历史演进趋势（Slide 13）**：从 2016 年到 2022 年（`P100 → V100 → A100 → H100`），通用计算算力曲线增长平缓，而 Tensor Core 算力从不足 125 TFLOPs 飙升至近 1000 TFLOPs——在 H100 上，BF16 Tensor Core 算力已经达到通用算力的 **16 倍**。

#### 非张量核心开销的压制：分块（Tile）与算子融合（Fuse）（Slide 14）

既然矩阵乘（Matmul）极快，真正的工程挑战就转变为：**如何最小化非 Tensor Core 操作的延迟与访存开销？**

以 Slide 14 中的复合计算流为例：
1. 从全局张量 $X$ 中切出数据块 $X'$ 载入片上高速存储（**Tile data!**）；
2. $Z_1 = \text{Cumsum}(X')$（非 Tensor Core 操作）；
3. $Z_2 = \text{Matmul}(Z_1, Y)$（**Tensor Core 操作！**）；
4. $Z_3 = \exp(X')$（非 Tensor Core / SFU 操作）；
5. $Z_4 = \text{Add}(Z_2, Z_3)$（非 Tensor Core 操作）。

通过**数据分块（Tiling）**与**算子融合（Kernel Fusion）**，所有中间结果 $X', Z_1, Z_2, Z_3$ 均驻留在寄存器与共享内存中，避免反复读写 HBM，同时尽可能将非 Tensor Core 指令流水化重叠到 Tensor Core 计算周期中。

#### GPU 并行计算的五级简化模型（Slides 15–21）

Simran Arora 沿 GPU 执行层级自底向上梳理了从单线程到多卡集群的完整抽象链条，并指出每一级的核心性能权衡：

1. **Threads & Warps（线程与线程束，Slide 15）**：数万个线程并发运行，每组线程（Warp）同步执行相同指令。此层核心概念是**内存布局（Memory Layouts）**——即**逻辑张量元素如何映射到各个物理线程的寄存器归属**。
2. **Blocks（线程块，Slides 16–17）**：多个 Warp 组成 Block，可在共享内存中高速交换数据。此层核心矛盾是**占用率权衡（Occupancy Tradeoff）**：同时并行执行的线程越多 $\leftrightarrow$ 每个线程可独享的片上资源（寄存器、共享内存）就越少。
3. **Grid（网格与核函数启停开销，Slides 18–19）**：GPU 并行执行大量 Block。墙钟时间（Wall-clock time）不仅包含有效的 `Kernel execution`，还夹杂着 `Kernel launch`、`Block launch`、`Block teardown` 与 `Kernel teardown` 等控制开销。
4. **Model（多层多算子模型，Slide 20）**：真实机器学习模型包含大量层（Layer），每层又包含多个算子（Attention 的 $Q, K, V$ 投影与注意力计算、MLP 等），逐算子启动会不断放大启停与 HBM 落盘代价。
5. **Multi-GPU（多卡协同，Slide 21）**：多张 GPU 通过**纵向扩展网络（Scale-up，如机内 NVLink / XGMI）**与**横向扩展网络（Scale-out，如跨机 InfiniBand / Ethernet）**协同运行超大规模 AI 任务。

---

### 2.3 ThunderKittens：Tile 级 AI 内核编程抽象（Slides 22–45）

#### 核心痛点：算法映射硬件之难与“理论效率 $\neq$ 墙钟效率”（Slides 22–26）

- **跨代退化实证（Slide 23）**：在 A100 上大获成功的 **FlashAttention**（Dao, Fu et al., 2022），直接迁移到 Hopper H100 GPU 时 **TFLOPS 利用率骤降 47%**；整个社区花费了整整 **2 年时间**才在 H100 上写出逼近峰值性能的新一代内核（FlashAttention-3）。连主流 Transformer 都如此艰难，更遑论层出不穷的新型序列架构！
- **替代架构井喷（Slide 24）**：学术界提出了海量替代 Transformer 的候选架构——S4、DSS、GSS、S4D、Liquid S4、H3、S5、BIGS、Hyena、RWKV、RetNet、M2、Mamba、Based、GLA、GateLoop、Hawk/Griffin、Linear Transformers 等。
- **理论效率 $\neq$ 墙钟效率（Slide 25）**：在 Zoology 基准测试（`https://github.com/HazyResearch/zoology`，序列长度 4096，批大小 256）中，综合对比**信息召回准确率（Information Recall Accuracy）**、**工作内存占用（Working Memory Size, bytes）**与**真实墙钟耗时（Wall-clock time, ms）**可见：理论计算量（FLOPs）更低的架构往往因为无法喂饱 Tensor Core 或存在高昂状态落盘代价，在真实硬件上反而更慢。
- **核心研究问题（Slide 26）**：
  > **“我们能用多精简的一组编程抽象，就能为广泛多样的 AI 工作负载编写既简洁又极速的内核？”**

#### 编程边界与抽象帕累托前沿（Slides 27–30）

Slide 27 展示了现实中巅峰性能内核的惊人代码复杂度——包括 AMD `hipBLASLt` BF16 GEMM、AMD `AITER` FA3、NVIDIA `CUTLASS` FA3 以及 Modular `Mojo` 在 MI300X 上的 GEMM 实现。Slide 28 提出内核抽象设计的边界决策问题：应当如何在**基本计算块（Tile Layouts）**、**块级调度（Producer-Consumer Schedules）**以及**整模型融合（MegaKernels）**三个层面上划定编程边界，并让抽象能够平滑扩展至多芯片硬件生态（Multi-silicon future）？

Slide 29 总结了硬件感知 AI 面临的双重挑战：
1. **模型架构选择（Architectural Choices）**：例如并行扫描（Parallel Scans，无矩阵乘且中间状态物化开销高）、非结构化内存访问（Unstructured Memory Accesses）等对 GPU 极不友好的原语；
2. **编程抽象选择（Programming Abstraction Choices）**：在“简洁易用性（Simplicity and Usability）”与“极致性能（Performance）”的二维平面中，现有工具构成了一条权衡带：
   - `PyTorch` $\to$ `torch.compile` $\to$ `Triton` $\to$ `CUTLASS / CK` $\to$ `Raw CUDA / HIP / Assembly`。

**ThunderKittens（TK）** 精准锚定在**右上角“理想区域”**——兼具接近手写 CUDA/CUTLASS 的峰值性能与接近 PyTorch 的代码简洁度，且体量极度轻量化（Slide 30）：

| 内核开发框架 | 代码库体积（Library Size） | 抽象层次与定位 |
| :--- | :---: | :--- |
| **CUTLASS** | **22 MB** | 极致通用 C++ 模板库，编译期布局代数极其复杂 |
| **Triton** | **12.6 MB** | 块级 Python 编译器，自动调度但对 Hopper 异步原语控制受限 |
| **ThunderKittens (TK)** | **< 1 MB** | 轻量头文件 C++ 嵌入式 Tile DSL，直接透明映射硬件原语 |

#### 抽象支柱一：16×16 Tile 数据类型与内存布局三原则（Slides 31–33）

ThunderKittens 将 **16×16 数据块（Tile）** 确立为 GPU AI 内核编程的“基本物理量子”（Slide 31）：底层自动管理内存布局以**消除 Shared Memory Bank 冲突**并**原生对齐 Tensor Core 矩阵指令**。在 TK C++ API 中，核心数据结构按存储层级分为四类基础对象：

- **寄存器块（Register Tiles）**：`rt<T, rows, cols, layout>`（如 `rt_bf<16, 16>`、`rt_fl<64, 64>`，由 $16\times 16$ 基本子块拼接而成）；
- **共享内存块（Shared Tiles）**：`st<T, rows, cols>`（如 `st_bf<64, 64>`，自动应用 128B Swizzle 布局）；
- **寄存器/共享向量（Vectors）**：`rv<T, len>` / `sv<T, len>`（用于 Softmax 行最大值 `row_max`、行求和 `row_sum` 等归约中间量）；
- **全局张量布局描述符（Global Layouts）**：`gl<T, b, d, r, c>`（封装 HBM 指针、维度步长与 TMA Tensor Map 描述符）。

Slide 32 系统总结了跨三级存储的**内存布局三大原则（Principles of Memory Layouts）**：
1. **全局内存（Global Memory）**：优先采用大粒度、合并且对齐的 Global $\to$ Shared 载入指令（减少指令发射次数、契合硬件事务宽度与 TMA 异步引擎）。
2. **寄存器内存（Register Memory —— “急切寄存器布局 / Eager Register Layouts”）**：让每个线程在寄存器中**急切地直接按照 Tensor Core 矩阵乘指令所期望的元素归属排布数据**（Slide 32 并列对比了 **AMD `16×16×16` BF16 A 矩阵**与 **NVIDIA BF16 A 矩阵**在不同线程 `Thread 0, 1, 16, 17` 之间的元素切分差异）。
3. **共享内存（Shared Memory）**：在线程从共享内存拉取数据到寄存器时**最小化 Bank 冲突**；全局载入的事务粒度与目标寄存器布局共同决定了无冲突的 Swizzle 方案。

**跨硬件布局复杂度的极端案例：AMD MI355X 上的 FP6 GEMM（Slide 33）**
- **Global**：从全局内存搬运至共享内存，期望采用最大 **16 字节、4-Bank 粒度**的加载指令；
- **Shared**：共享内存物理上划分为 **64 个 Bank**；
- **Register**：AMD 上形状为 **`32×32×64` 的 FP6 矩阵核心指令**要求每个线程持有 **6 个寄存器（对应 6 个 Bank 宽度的数据）**。
- *工程启示*：如果让算法开发者手工推导 4-Bank 载入、64-Bank SRAM 与 6-Register FP6 碎片之间的地址映射，心智负担将彻底失控；把布局封装进 Tile 类型正是 TK 的核心价值。

#### 抽象支柱二：类 PyTorch 的 Tile 级算子原语（Slides 34–35）

在 16×16 Tile 数据类型之上，ThunderKittens 提供了一套模板化的、**类 NumPy / PyTorch 风格的库函数**（Slide 34），并遵循高度克制的类 ISA 设计哲学（Slide 35）：

- **无副作用、近乎硬件 ISA**：TK 函数是对底层汇编指令（NVIDIA **PTX** / AMD **CDNA ISA**）的极薄封装，**没有任何隐藏副作用**；
- **统一三地址接口**：所有 TK 函数均遵循 `func(dest, src1, src2)` 的规范形式（如 `warp::mma_AB(c_reg, a_reg, b_reg)`、`warpgroup::mma_AB(c_reg, a_smem, b_smem)`、`tma::load_async(s_tile, g_layout, barrier, coord)`、`warp::row_max(max_vec, s_reg)`）；
- **基于最小模板模式的可扩展性**：同类操作（例如 `rowmax`、`rowmin`、`rowsum`）共享同一套极简模板归约模式（如行归约模板），极大压缩代码库体积；
- **优雅降级（Graceful Fallback）**：如果某个算子或新硬件平台尚未被 TK 原生支持，开发者可以**随时在同一个核函数中直接嵌入原生 CUDA / HIP 代码**，不会像黑盒编译器那样陷入“无法表达即彻底卡死”的困境。

以下展示一段典型的 ThunderKittens Warp 级 Tile 算子编写风格（融合矩阵乘与逐元素激活）：

```cpp
#include "kittens.cuh"
using namespace kittens;

// 示例：单 Warp 视角的 ThunderKittens Tile 算子流（32 线程协同操作 16×16 及其倍数 Tile）
__device__ void tk_warp_tile_example(
    const gl<bf16, 1, 1, -1, -1> &g_A,
    const gl<bf16, 1, 1, -1, -1> &g_B,
    const gl<bf16, 1, 1, -1, -1> &g_Out,
    int row_tile, int col_tile, int k_tiles
) {
    // 1. 声明共享内存 Tile（自动 128B Swizzle）与寄存器 Tile（Eager MMA 布局）
    extern __shared__ alignment_dummy __shm[];
    shared_allocator al((int*)&__shm[0]);
    st_bf<64, 64> &sA = al.allocate<st_bf<64, 64>>();
    st_bf<64, 64> &sB = al.allocate<st_bf<64, 64>>();

    rt_bf<16, 16> rA;
    rt_bf<16, 16, ducks::rt_layout::col> rB; // 满足 mma_AB 的列主序 B 片段布局
    rt_fl<16, 16> rC;
    rv_fl<16> row_m;

    warp::zero(rC);                          // 清零 FP32 累加器 Tile

    for (int k = 0; k < k_tiles; ++k) {
        warp::load(sA, g_A, {0, 0, row_tile, k});
        warp::load(sB, g_B, {0, 0, k, col_tile});
        __syncthreads();

        // 从 Swizzled SMEM 无 Bank 冲突加载至 Eager Register Tile，直接发射 Tensor Core MMA
        warp::load(rA, subtile_inplace<16, 16>(sA, {0, 0}));
        warp::load(rB, subtile_inplace<16, 16>(sB, {0, 0}));
        warp::mma_AB(rC, rA, rB, rC);        // 映射到 PTX mma.sync.aligned.m16n8k16
        __syncthreads();
    }

    // 类 PyTorch 的 Tile 归约与逐元素算子（统一 func(dest, src1, src2) 签名）
    warp::row_max(row_m, rC);
    warp::sub_row(rC, rC, row_m);
    warp::exp(rC, rC);
    warp::store(g_Out, rC, {0, 0, row_tile, col_tile});
}
```

#### 抽象支柱三：数据流内核调度模板（LCF）与整模型超大核（MegaKernels）（Slides 36–40）

上升到 Block 与 Grid 层级后，现代 Hopper/Blackwell 架构上获得峰值吞吐的关键在于**异步软件流水线（Software Pipelining）**与**工作线程特化（Warp / Worker Specialization）**——让专职 Producer Warp 负责 TMA 异步搬运，Consumer Warpgroup 专职发射 `warpgroup::mma_AB`（WGMMA）并执行后处理写回。

- **调度模板化（Slides 36–37）**：绝大多数 AI 内核的数据流骨架高度趋同。ThunderKittens 将这些骨架封装为可复用的 **Load-Compute-Store（`lcf`）持久化生产者-消费者模板**。开发者无需手工管理复杂的 `mbarrier` 相位翻转（Phase Parity）、环形缓冲区索引与寄存器重分配，只需填充业务回调函数：
  - `setup`：初始化持久化网格任务坐标与累加器；
  - `producer::load`：使用 `tma::load_async` 将下一阶段输入块预取入环形 SMEM 槽位；
  - `consumer::compute`：在当前 SMEM 槽位上调用 `warpgroup::mma_AB` 与非线性算子；
  - `consumer::finish` / `storer::store`：规约输出并通过 `tma::store_async` 写回 HBM。
- **Grid 级持久化执行（Slides 38–39）**：通过常驻固定数量（如 132 个）的持久化线程块循环消费任务队列，彻底消除逐波次的 `Block launch` / `Block teardown` 气泡与尾波次量化损耗。
- **MegaKernels（Slide 40）**：更进一步，在 ThunderKittens 之上构建跨整张模型计算图（乃至多卡协同）的**单核超大核（MegaKernels）**（作者：Benjamin Spector*, Jordan Juravsky*, Stuart Sul, Owen Dugan, Dylan Lim, Simran Arora, Chris Ré），将注意力、MLP、归一化、通信全部编译为片上持久化指令流，从根本上消灭算子间的 Kernel 启动开销与中间激活 HBM 落盘。

#### ThunderKittens 的设计哲学、性能基准与行业生态影响（Slides 41–45）

Slide 42 将 ThunderKittens 的成功归结为三条核心信条：
1. **AI 工作负载高度集中于少数计算模式**，因此 TK 只需极小规模的原语集合；
2. **原语对底层硬件保持透明**（不隐藏存储层级与 Tensor Core 指令边界）；
3. **有意识地将原语集合限制在能够产生高性能的模式上**（引导开发者自然落入高速路径）。

**极简代码与 H100 实测性能（Slide 43）**：
ThunderKittens 在数十至百余行 C++ 模板代码内，即可在 **NVIDIA H100** 上为多种主流与前沿架构达到甚至超越专家手写库的性能：
- **FlashAttention-2 / FlashAttention-3**：基于 `lcf` Warp-Specialized 流水线与 `warpgroup::mma_AB`，在 H100 上可实现 **~700–750+ TFLOPs**（BF16 前向与反向），大幅超越早期 PyTorch/Triton FA2 实现并与官方 CUTLASS FA3 持平；
- **Mamba-2（SSD 状态空间对偶）与 Based 线性注意力**：将块内与块间状态转移映射为 16×16 / 64×64 Tensor Core GEMM，在 H100 上大幅领先 PyTorch 与 Triton 基线；
- **标准 BF16 GEMM**：以极少代码量逼近 `cuBLAS` / `CUTLASS` 峰值利用率。

**开源、学术与工业界影响力（Slides 44–45）**：
- **开源社区**：上线 1 年内斩获 **2.6K+ GitHub Stars**，并成为 **Meta 与 GPU MODE 内核编程竞赛的三大官方推荐 DSL 之一**；
- **学术研究**：入选 **ICLR 2025 Spotlight**（12,000 篇投稿中的前 5.1%），被 Stanford、NVIDIA、UCSD、UT Austin、UC Berkeley、University of Italy 等机构广泛采用，并快速移植至多个异构硬件平台；
- **工业界落地**：已在 **Cursor、Cruise、Jump Trading、Together AI** 等公司用于编写生产级自定义内核；
- **引领新一代高层高性能 DSL 浪潮（Slide 45）**：站在 Triton、Halide、CUTLASS、FlashAttention 等先驱工作之上，**ThunderKittens（2024 年 5 月）** 开启了“类 Python / Tile 级简洁抽象直通峰值硬件性能”的密集演进波峰：随后涌现出 **TileLang（2024 年 12 月）**、**Triton Linear Layouts（2025 年 1 月）**、**NVIDIA Pythonic CuTe DSL / CUTLASS 4.0（2025 年 5 月）** 以及 **Modular MAX Kernels Library**。

---

### 2.4 硬件真正偏爱怎样的模型架构？Attention vs Linear Attention 与 BASED（Slides 46–56）

在解决了“如何高效编写内核”之后，Simran Arora 提出了一个更根本的算法-硬件协同问题：**既然 GPU 94% 以上的算力集中在 Tensor Core 且受限于 HBM 带宽，硬件本身最偏爱哪一类序列建模架构？**

#### 标准 Softmax 注意力及其显存吞吐悬崖（Slides 47–48）

给定查询、键、值矩阵 $Q, K, V \in \mathbb{R}^{N \times d}$（序列长度 $N$，头维度 $d$），标准因果 Softmax 注意力定义为：

$$y = \text{Softmax}(QK^\top) V, \qquad y_i = \frac{\sum_{j=1}^{i} e^{Q_i \cdot K_j} V_j}{\sum_{j=1}^{i} e^{Q_i \cdot K_j}}$$

- **复杂度**：KV Cache 显存复杂度为 **$O(Nd)$**，总计算复杂度为 **$O(N^2 d)$**。
- **推理吞吐悬崖实测（Slide 48）**：随着 KV Cache 规模增大，自回归解码迅速沦为 HBM 内存带宽瓶颈，峰值吞吐（tokens/s）急剧塌方：
  - **Llama 3.2 3B**：吞吐从短上下文的峰值（$> 20\text{k tokens/s}$）随缓存增大依次跌落 **$121\times \to 44\times \to 11\times \to 3\times \to 1\times$**；
  - **Llama 3.1 8B**：吞吐从峰值（$> 10\text{k tokens/s}$）随缓存增大依次跌落 **$113\times \to 45\times \to 12\times \to 4\times \to 1\times$**。

#### 线性注意力（Linear Attention）与矩阵结合律（Slides 49–52）

线性注意力引入特征映射函数 $\phi(\cdot): \mathbb{R}^{N \times d} \to \mathbb{R}^{N \times f}$，用核内积近似指数相似度 $\phi(Q)\phi(K^\top) \approx \exp(QK^\top)$：

$$y_i = \frac{\sum_{j=1}^{i} \phi(Q_i)^\top \phi(K_j) V_j}{\sum_{j=1}^{i} \phi(Q_i)^\top \phi(K_j)}$$

利用矩阵乘法结合律，两种计算顺序带来截然不同的复杂度权衡（Slide 50）：

| 结合顺序 | 数学表达式 | 状态/缓存显存复杂度 | 计算复杂度 |
| :--- | :--- | :---: | :---: |
| **先算 $Q \cdot K$（Attention 形式）** | $y_i = \bigl(\phi(Q_i^\top)\phi(K_{0:i})\bigr) V_{0:i}$ | $O(Nd)$ | $O(N^2 d)$ |
| **先算 $K \cdot V$（循环状态形式）** | $y_i = \phi(Q_i^\top) \left(\sum_{j=1}^{i} \phi(K_j) V_j^\top\right)$ | **$O(df)$**（与序列长度 $N$ 无关！） | **$O(Ndf)$** |

核心设计挑战在于（Slides 51–52）：**如何选择特征映射 $\phi(\cdot)$ 与状态结构，在模型信息召回质量（Quality）与硬件执行效率（Efficiency）之间取得最佳平衡？**（代表工作包括 Dao et al. 2024 Mamba-2、Arora et al. 2023 Based、Zhang et al. 2024 等。）

#### BASED：面向 Hopper++ GPU 协同设计的线性注意力（Slides 53–56）

- **反直觉的硬件实测结果（Slide 53，序列长度 4096，批大小 256）**：
  - 相比 Mamba，**BASED**（二阶泰勒展开特征映射线性注意力 + 局部滑动窗口注意力）可以使用高达 **Mamba 8 倍的状态内存容量**（从而大幅拉升上下文信息召回准确率 In-context Recall Accuracy）；
  - 与此同时，BASED 在 Hopper H100 GPU 上却实现了 **Mamba 5 倍的硬件利用率（5× hardware utilization）**，墙钟时间反而显著占优！
  - **底层原因**：Mamba-1 依赖低算术强度的标量/逐元素并行扫描（Parallel Scan），难以驱动 Tensor Core；而 BASED 的分块状态累积与查询投影完全规约为密集的矩阵乘法，可由 ThunderKittens 直接映射为高速 WGMMA Tensor Core 流水线。
- **语言建模质量对比（Slide 55）**：在 EleutherAI GPT-NeoX 框架下基于 **Pile 10B 数据集训练 350M 参数模型**的结果显示，**BASED 的困惑度（Perplexity）已非常逼近完整 Softmax Attention**。许多新兴架构都能在困惑度上逼近 Attention，真正决定其能否规模化落地的，是**“硬件更偏爱哪一种架构”**。
- **对新一代高效基础模型的深远影响（Slide 56）**：BASED（2023 年 12 月）所确立的“**大状态容量 + 分块 Tensor Core 矩阵化 + 局部注意力混合**”范式深刻影响了后续一系列工业级与学术级模型：
  - **Mamba-v2**（2024 年 6 月，提出 SSD 结构化状态空间对偶，将递归改写为分块 Matmul）；
  - **RWKV-v6**（2024 年 9 月）；
  - **MiniMax**（2025 年 1 月，大规模混合线性注意力商业模型）；
  - **NVIDIA Nemotron-H**、**Tencent Hunyuan-T1**、**Liger Attention**（2025 年 3 月）。

---

### 2.5 未来方向：多卡互联带宽演进与开源生态（Slides 57–58）

当单卡算力通过 Tensor Core 与 Tile DSL 逼近硬件极限后，**跨卡通信与内存系统**成为下一代核心主战场（Slide 57）：

| 硬件平台 | 纵向扩展（Scale-Up，机内/机柜内） | 横向扩展（Scale-Out，跨机柜/跨节点） |
| :--- | :--- | :--- |
| **NVIDIA GB200 NVL72** | **72 颗超算芯片**（每颗含 Blackwell GPU + Grace CPU），**900 GB/s 单向** NVLink 带宽 | **100 GB/s**（NVL72 机柜 A $\leftrightarrow$ NVL72 机柜 B） |
| **AMD（MI300/MI350 系列）** | **XGMI** 点对点全互联 Mesh，**64 GB/s** | **50 GB/s**（节点 $\leftrightarrow$ 节点） |

#### 核心贡献团队与开源项目地址（Slide 58）

报告最后致谢了 Hazy Research 的核心团队成员——Chris Ré、Sabri Eyuboglu（Based）、Ben Spector（TK, MegaKernels）、Will Hu（AMD TK）、Aaryan Singhal（TK, ThunderMittens）、Dan Fu（TK）、Jordan Juravsky（MegaKernels）、Stuart Sul（MegaKernels）、Conner Takehana（ThunderMittens）、Dylan Lim（MegaKernels）——并公布三大跨平台开源代码库：

- **NVIDIA CUDA 平台（Hopper / Blackwell）**：`https://github.com/HazyResearch/ThunderKittens`
- **Apple Silicon Metal 平台**：`https://github.com/HazyResearch/ThunderMittens`
- **AMD ROCm / HIP 平台（CDNA）**：`https://github.com/HazyResearch/ThunderKittens-HIP`
