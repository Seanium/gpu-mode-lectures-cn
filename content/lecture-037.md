本讲由 **Arun Demeure** 于 2024 年 11 月 23 日在 GPU MODE 社区主讲，系统梳理了 NVIDIA GPU 底层机器码 **SASS（Streaming ASSembly）** 与现代 **SM（Streaming Multiprocessor）微架构**的核心脉络。课程从大规模 AI 集群的能效账本出发，完整覆盖 PTX 与 SASS 的编译映射、开源汇编与逆向工具生态、Volta 至 Hopper 的 ISA 演进、SIMT 独立线程调度、128-bit 指令编码与调度控制码、SM 子分区（SMSP）执行管线、Uniform 标量数据通路、指令吞吐与 Little's Law 停顿分析，最后以 `llm.c` 中的 `gelu_forward` 和 H100 Split-L2 感知内存拷贝作为端到端调优案例收尾。

---

## 1. 为什么研究 SASS？—— 从编译器博弈到集群能效（Slides 1–7）

### 1.1 无法手写 SASS，为何仍需理解它？

讲者开篇提出两个直击 GPU 底层生态现状的问题（Slide 2）：

1. **一款芯片要多成功，才会有人为其编写开源汇编器？** 历史经验显示，似乎需要“营收严格低于 1000 亿美元”——早期几乎所有 GPU 都有社区维护的开源汇编器，但作为当代 AI 算力核心的 Hopper H100 至今没有完备可用的开源 SASS 汇编器。
2. **既然无法直接修改或手写 SASS，研究 GPU 汇编的意义何在？** 就像理解自身 DNA 的结构并不以“随时手动编辑 DNA”为前提一样，如果不理解底层硬件与机器码行为，性能分析就会陷入“盲人摸象（The Blind Men & The GPU）”式的猜测。

### 1.2 编译器与程序员的关系（Slides 3–4）

引用 OpenAI 的 Philippe Tillet 在 *Block-based GPU Programming with Triton* 中的论断，讲者给出了对底层编程定位的核心总结：

- **优秀的编译器可以击败普通程序员**（Great compilers beat average programmers）；
- **但顶尖的程序员能够“驯服”编译器为己所用**（…but great programmers bend compilers to their will）。

工程实践中，**并不需要直接手写 SASS 汇编**；真正需要掌握的能力是编写能够引导编译器（`nvcc` / `ptxas` / Triton / MLIR）生成高效 SASS 的 **CUDA / PTX / CUTLASS / MLIR / Triton** 代码。

### 1.3 迭代时间优先于单纯峰值性能（Slide 5）

讲者强调了一个常被低级优化爱好者忽略的系统工程原则：**Iteration Time > Performance（迭代时间优先于单纯性能）**。

- 在科研中，算子性能只是影响研究员实验迭代周期的因素之一；在生产环境中，性能同样只是影响终端用户交互延迟的因素之一。
- **对比 `modded-nanogpt` 与 `llm.c`**：在 `llm.c` 中验证新模型/训练想法的工程周期明显更长；虽然 `modded-nanogpt` 在底层仍有优化空间（甚至出现 `torch.compile` 编译耗时超过训练运行本身的现象，讲者将其列为 H100/H200 Profiling 待办项），但高生产力框架（PyTorch / Triton）之所以持续占据主导地位，正是因为大幅缩短了端到端迭代时间。
- **吞吐量如何反向影响迭代延迟**：对于耗时约 2 个月的大规模预训练任务，约 $10\%$ 的吞吐提升即可节省约 **1 周**的迭代周期。
- **优化的正确优先级**：
  1. **首先优化算法与渐近复杂度（Big-O）**，典型案例是 FlashAttention；
  2. 掌握那些**实现简单、维护成本低**的底层技巧——很多优化之所以没做，仅仅是因为不知道硬件支持；
  3. 底层微架构知识对编译器工程师尤为关键（能让全体用户的代码自动提速），也能帮助普通开发者读懂 Nsight Compute 对 Triton/PyTorch 算子的剖析报告；
  4. 对于超大规模预训练与超大规模云厂商推理（Hyperscaler Inference），传统的 $O(N)$ 已不再是唯一衡量尺度。

### 1.4 超大规模集群的能耗度量：$O(\text{NR})$（Slide 6）

讲者提出用**小型模块化核反应堆（SMR，Small Modular Reactor，按每座约 $50\,\text{MW}$ 估算）**作为超大规模集群能效优化的直观单位 $O(\text{NR})$（Optimisation per Nuclear Reactor）：

| 参考设施 / 集群规模 | 典型功耗规模 | 1% 性能或功耗优化的等效收益 |
| :--- | :--- | :--- |
| Kairos SMR（Google 计划至 2035 年采购 6–7 座） | 约 $75\,\text{MW}$ / 座 | — |
| Oklo Aurora SMR | $15\,\text{MW} \sim 50\,\text{MW}$ / 座 | — |
| 10 万卡 H100 集群（如 xAI Colossus Phase 1） | 仅 GPU 约 $70\,\text{MW}$ | $1\%$ 功耗降低 $= 0.7\,\text{MW} \approx 1.4\%$ 座 SMR |
| 10 万颗 GB200（NVL72 单机柜 $132\,\text{kW}$） | 仅计算约 $183\,\text{MW}$ | 同功耗下 $+1\%$ 性能 $\approx 2\%$ 座 SMR |
| 全球 Blackwell 生命周期出货估算（按当前约 375 亿美元/季度、Blackwell 周期 2000 亿美元以上、单台 NVL72 约 300 万美元推算） | 6.7 万台以上 NVL72 / 500 万+ GB200 等效，保守估计 **$>10\,\text{GW}$** | **$1\%\text{ Perf/W} \approx 2\text{ 座小型核反应堆}$** |

> 底层深度优化确实具有很高的维护成本，但建造和维护核反应堆的成本同样高昂。

### 1.5 工程心法与课程边界（Slide 7）

- 底层优化能够建立扎实的硬件直觉，从而显著减少盲目在 Profiler 中试错的时间；但也要警惕“过早优化（Premature Optimisation）”带来的时间黑洞。
- **最快写出高性能代码的方式，往往是从一份已经极快的参考实现出发**，且必须接受许多底层优化尝试会失败或耗时超出预期。
- 本讲聚焦于通用 SASS 与 SM 微架构核心；**Tensor Core（MMA/WGMMA）** 与 **TMA / DSMEM（Distributed Shared Memory）** 属于庞大的独立专题，将在后续资料与专题中另行展开。

---

## 2. SASS 工具链生态与 GPU ISA 演进谱系（Slides 8–11）

### 2.1 从 CUDA 到 SASS 的编译与检查流程

NVIDIA CUDA 编译管线分为两个相对独立的阶段：前端将 CUDA C++ 经由 NVVM IR 编译为虚拟指令集 **PTX（Parallel Thread Execution）**；后端汇编优化器 `ptxas` 再将 PTX 针对具体计算能力（如 `sm_80`、`sm_90a`）编译、调度、寄存器分配并打包为真实硬件机器码 **SASS**（存入 CUBIN/ELF 文件）。

在日常开发中，通常使用官方二进制工具直接查看 SASS 与控制码信息：

```bash
# 从可执行文件或 .cubin 提取 PTX 与 SASS 反汇编
cuobjdump -ptx kernel.cubin
cuobjdump -sass kernel.cubin

# 使用 nvdisasm 反汇编并附带源码行号、控制流图与寄存器活跃度分析
nvdisasm -c -g -l kernel.cubin          # -c 打印控制流注释，-g 关联源码
nvdisasm -plr kernel.cubin              # 打印寄存器读写与生命周期(Liveness)矩阵
```

### 2.2 开源汇编器与 SASS 逆向/插桩工具全景（Slide 9）

尽管多数工程师日常不会直接使用第三方汇编器，但理解这些工具的历史与原理对深入微架构大有裨益：

| 工具名称 | 类别 | 支持架构与核心特性 |
| :--- | :--- | :--- |
| **CuAssembler** | 开源 SASS 汇编器 | 覆盖 Pascal 至 Ampere 的较新汇编器，理论上高度灵活；但因缺少对 Hopper 新特性（如 `desc[...]` 描述符操作数）的支持且已不再活跃维护，无法在 H100 上开箱即用。 |
| **maxas**（Scott Gray） | 开源 SASS 汇编器 | 社区引用最广、最完整的 Maxwell/Pascal 汇编器（Perl 编写）。Scott Gray 借此手写出超越 NVIDIA 官方 cuBLAS 的 SGEMM 内核，并引入高效 Winograd 卷积（后加入 OpenAI）。其部分 SGEMM 调优指南极具参考价值（需注意并非全部适用于 Volta+），而其内核仅在特定尺寸占优也印证了手写 SASS 泛化的极高难度。 |
| **cudasm / decuda** | 早期汇编/反汇编器 | 面向 G80（Tesla）的首个 SASS 汇编器与反汇编器，诞生早于 NVIDIA 官方发布 `cuobjdump`。 |
| **TuringAs / KeplerAs / AsFermi** | 社区汇编器 | GitHub 上针对特定代际架构构建的开源汇编器。 |
| **nv_isa_solver**（Kuter Dinel） | ISA 编码解析器 | 首个针对 **Hopper H100 与 Ada** 指令编码的详尽文档与解析工具（含大量边界情况），开源于 `github.com/kuterd/nv_isa_solver`。 |
| **DocumentSASS** | 中间人信息提取器 | 通过拦截 `nvdisasm` 内部字符串，提取出未公开的指令延迟表与管线属性等元数据。 |
| **NVBit**（NVIDIA 官方） | 动态二进制插桩框架 | 允许在运行时拦截 SASS 指令并插入 PTX/CUDA 回调（但不能直接注入自定义 SASS）。极适合深度调试（例如捕获全量访存轨迹）。值得注意的是，**Nsight Compute 对 Shared Memory Bank Conflicts 的分析据悉即基于类似插桩机制，而非纯硬件计数器**。 |

### 2.3 GPU ISA 演进谱系：从 CISC 走向 RISC 与 SIMT 分叉（Slides 10–11）

Slide 10 梳理了近二十年来 NVIDIA 与 AMD GPU 指令集架构（ISA）的完整演进树：

```text
[NVIDIA 阵营演进]
Tesla (SM1.0, G80, 2006)
  ├─ 32-wide SIMT Scalar CISC，革命性引入 Shared Memory
  └─ Tesla+ (SM1.3, GT200, 2008): 强化 HPC，引入 FP64/RNE

Fermi (SM2.0, GF100, 2010): 新 ISA（趋向 RISC），面向 HPC
  └─ Kepler (SM3.0, GK100, 2012): 软件静态调度，ISA 编码大改，能效改善
       └─ Maxwell (SM5.0, GM107, 2014): 引入 Register Cache (.reuse)，能效跃升
            └─ Pascal (SM6.0, GP100, 2016): 增量演进（FP16 等）

Volta (SM7.0, V100, 2017)  ◄── 现代 GPU 微架构分水岭
  ├─ 全新 128-bit ISA 与 SM 4 子分区微架构
  ├─ 全新 SIMT 控制流（独立线程调度）与 Tensor Core
  └─ Turing (SM7.5, TU102, 2018): 引入 Uniform 寄存器与标量数据通路、光追
       └─ Ampere (SM8.0, GA100, 2020): 异步拷贝 (cp.async)、规约指令、Split L2
            ├─ Ada (SM8.9, AD102, 2022): 增量演进（FP8 等）
            └─ Hopper (SM9.0, H100, 2022): Volta 后最大范式变革
                 ├─ TMA、WGMMA、DSMEM
                 └─ 常量内存改由显式 LDC 指令加载 ──► 趋向 100% RISC ISA

[AMD 阵营对照]
AMD R600 (2007, ~SIMT 但为 VLIW 指令束) ──► RV770/RV870（显著能效改进）
AMD GCN (2012, 64-wide ~SIMT ~RISC，独特标量管线与控制流，S_BRANCH_G_FORK 保障前向进展)
  ├─ AMD CDNA (2020+, HPC/AI，保持 64-wide 与 G_FORK，新增矩阵指令)
  └─ AMD RDNA (2019+, 图形导向，32-wide，移除 G_FORK，ISA/uArch 大改)
       └─► AMD UDNA (未来统一 AI/HPC/消费级微架构)
```

Slide 11 指出：如果聚焦当代大模型基础设施，工程上最核心需要掌握的现代谱系就是 **Volta（SM7.0）→ Turing（SM7.5）→ Ampere（SM8.0）→ Ada（SM8.9）/ Hopper（SM9.0）**（以及未来的 Blackwell）。

---

## 3. PTX 与 SASS 实战对照及编译优化控制（Slides 12–15）

### 3.1 检查工具链与 `PTX ≈ SASS` 的简单情形（Slides 12–13）

通过 **Compiler Explorer (Godbolt)**、**Nsight Compute** 或命令行 `cuobjdump` 结合 NVIDIA Binary Utilities 文档，可以直观对比同一段 CUDA 代码在不同代际 GPU（如 V100 与 H100）上生成的 PTX 与 SASS。

对于极简单的算子（例如逐元素 ReLU、基础整数加法、A100 原生规约指令），PTX 与最终生成的 SASS 几乎是一一对应的；在特定指令没有对应 CUDA C++ 内建函数时，**内联 PTX（Inline PTX）** 是直达硬件指令的有效工具。

### 3.2 为什么 `PTX != SASS`？（Slide 14）

在复杂核函数中，仅看 PTX 会产生严重误判，不检查真实 SASS 可能导致性能灾难：

- **多操作数整数累加与指令融合**：多个整数相加在 PTX 中表现为多条 `add.s32`，而 `ptxas` 在 SASS 层会将其折叠为三输入整数加法 `IADD3` 或乘加指令 `IMAD`；反之，如果写法阻碍了折叠，就会白白浪费发射槽位。
- **H100 INT4 矩阵乘法案例**：低比特解包（unpacking）、移位、掩码与类型转换在 PTX 层看似简洁，但在 SASS 层可能展开为大量位操作指令或触发非最优的指令序列（如未能利用 `LOP3`、`PRMT` 等原生指令）。
- **向前兼容性与硬件演进**：PTX 作为虚拟 ISA 承担跨代前向兼容职责，使 NVIDIA 可以在每一代芯片上彻底重构真实 SASS 编码和调度策略而不背负类似 x86 的历史包袱；同时 `ptxas` 在 PTX→SASS 阶段还会执行大量非显式的底层优化以及针对特定芯片的硬件勘误规避（HW bug workarounds）。

### 3.3 控制长距离编译器优化以做精确分析（Slide 15）

现代 `nvcc`/`ptxas` 具备激进的跨基本块指令重排、内联和死代码消除能力，导致微基准测试（Microbenchmark）的 SASS 难以隔离分析。在 Godbolt 或本地实验时，常用以下手段约束编译器行为：

- `__noinline__`：阻止函数内联，保留清晰的函数调用边界以隔离特定片段的指令生成与寄存器开销；
- `__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)`：显式告知 `ptxas` 目标 Block 尺寸与最小驻留 Block 数，直接约束寄存器分配预算，避免盲目溢出或意外降低占用率；
- `__nanosleep(ns)`：在延迟/调度微基准中人为制造时间间隔或打断指令重排窗口。

---

## 4. GPU 的核心：SIMT 与 Volta 独立线程调度（Slide 16）

### 4.1 从单 PC 锁步到独立线程调度（ITS）

在 **Pre-Volta（Pascal 及之前）** 架构中，一个 32 线程的 Warp 共享**单个程序计数器（PC）和单个汇聚调用栈（Call Stack）**，Warp 内发散的分支必须严格以栈式锁步（Lockstep）串行执行，因此隐式依赖 Warp 锁步同步的旧代码可以侥幸工作。

从 **Volta（SM7.0）** 起，NVIDIA 引入了 **独立线程调度（Independent Thread Scheduling, ITS）**：

- Warp 内每个线程均维护各自的 **独立 PC 与调用栈状态（PC, S）**，并配备硬件 **汇聚优化器（Convergence Optimizer）**；
- 硬件可以在细粒度上交错调度发散分支中的不同线程子集（支持基于锁的细粒度线程间同步，避免死锁），但也要求跨线程通信必须显式使用 `__syncwarp()` 或带掩码的 `*_sync` 原语。

```text
Pre-Volta (SM <= 6.x):   [ 共享 PC + 同步栈 S ] ──► 32 线程强制锁步
Volta+    (SM >= 7.0):   [ Convergence Optimizer ] ──► 32 × 独立 (PC, S)
```

### 4.2 控制流与谓词相关 SASS 指令

在 Volta+ SASS 中，条件分支与发散汇聚通过以下核心指令协作完成（更多背景参见 Olivier Giroux 的 GTC 演讲 *Synchronisation is bad, but if you must… (S9329)*）：

| SASS 指令 | 硬件语义与作用 |
| :--- | :--- |
| **`SETP` + 谓词（`@P0` / `@!P0`）** | 比较操作数并设置谓词寄存器 `P0–P6`；短小分支直接通过指令级谓词掩码执行，完全避免分支跳转开销。 |
| **`BSSY B0, target`** | *Barrier Set Sync*：在进入可能发散的分支前，在汇聚屏障寄存器 `B0` 中登记汇聚点地址与参与线程掩码。 |
| **`BRA target`** | 条件或无条件跳转指令，引导不满足条件的活跃线程分叉执行。 |
| **`BSYNC B0`** | *Barrier Sync*：到达汇聚点时等待 `B0` 中登记的所有分支线程重新汇合，恢复满 Warp 并行执行。 |
| **`BREAK` / `BMOV` / `B2R`** | 处理提前跳出循环/多层发散（`BREAK` 修改汇聚屏障参与掩码）以及屏障寄存器与通用寄存器之间的数据移动（`BMOV`、`B2R`）。 |

**对官方交错示意图的重要勘误（Slide 16）**：NVIDIA 白皮书常以如下代码展示 Volta 独立调度下 `A`、`X`、`B`、`Y` 交错执行的时间轴：

```cpp
if (threadIdx.x < 4) {
    A;
    B;
} else {
    X;
    Y;
}
Z;
__syncwarp();
```

讲者特别提醒：**该图在典型场景下具有误导性**。实际硬件调度器并不会平白无故在 `A` 与 `B` 之间频繁切换发散子集——除非 `A` 与 `B` 之间发生了原子操作、显式同步、或长延迟停顿，否则单侧分支的 `A` 与 `B` 通常仍会连续背靠背执行。因此，在常规高性能计算核函数中，开发者往往无需过度担心独立线程调度带来的异常交错。

---

## 5. Nsight Compute 剖析与 128-bit SASS 编码机制（Slides 17–18, 26）

### 5.1 SASS 静态文本看不到什么？（Slide 17）

仅靠 `cuobjdump -sass` 静态阅读汇编，会遗漏两类关键的运行时行为，必须结合 **Nsight Compute**（以及 `nvdisasm -plr` 活跃度视图）进行定位：

1. **连续寄存器的隐式向量读写**：例如一条 128-bit 向量加载 `LDG.E.128 R4, [R2.64]` 在汇编文本中仅列出基址寄存器 `R4`，但实际会连续写入 `R4, R5, R6, R7` 四个 32-bit 寄存器；同样，`STG.E.128` 会隐式读取连续 4 个寄存器。若不借助 Liveness/RW 工具极易误判寄存器依赖与活跃区间。
2. **长延迟依赖合并（Merged Long-Latency Dependencies）**：多条背靠背发出的 `LDG` 指令可能共享同一个记分牌屏障，导致硬件停顿周期集中记账在**首次读取结果的某一条指令**上，而非均匀分摊到每一次访存上。

### 5.2 Volta / Turing / Ampere / Hopper 128-bit 固定长度指令编码（Slide 18）

自 Volta（SM7.0）起，NVIDIA 放弃了 Maxwell/Pascal 时代“每 3 条 64-bit 指令共用 1 个独立 64-bit 调度控制字”的变相捆绑格式，改为**每条指令独立占用 128-bit 固定长度编码**：

- **极低的代码密度（Low Code Density）**：相比 x86/ARM 等 CPU 指令集乃至其他 GPU，128-bit 定长编码导致指令占用空间大、L0/L1 指令缓存有效容量受限，NVIDIA 主要依靠**非常激进的指令预取（Aggressive Prefetching）**加以弥补；
- **学术与开源逆向里程碑**：
  - Volta ISA 最早由经典微基准论文 *Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking*（Jia et al.）系统解剖；
  - Turing ISA 编码可视化出自 Da Yan, Wei Wang, Xiaowen Chu 的 PPoPP '20 论文 *Optimizing Batched Winograd Convolution on GPUs*（Figure 6）；
  - Hopper H100 与 Ada 的首个完备文档与求解器为 Kuter Dinel 开发的 **`nv_isa_solver`**（覆盖包含修饰符、常量寻址等在内的全量边界情况）。

依据 PPoPP '20 Figure 6 与 `nv_isa_solver` 对 `FFMA R, R, c[IMM][IMM], R` 的解析，128-bit 指令划分为**操作码/操作数低 64-bit 字**与**修饰符/调度控制码高 64-bit 字**（表中按逻辑功能列出关键位域）：

| 64-bit 半字 | 位域名称 | 位宽 | 硬件含义 |
| :--- | :--- | :---: | :--- |
| **指令编码半字**（主操作字） | **Opcode** | 12 bits | 指令操作码（区分 `FFMA`、`IADD3`、`LDG` 等类别） |
| | **Pred Mask** | 4 bits | 3-bit 谓词寄存器编号（`P0–P6`, `PT`）+ 1-bit 取反标志（`!`） |
| | **Destination (`Rd`)** | 8 bits | 目标寄存器索引（`R0–R254`, `RZ=255`） |
| | **Source 0 (`Rs0`)** | 8 bits | 第一源寄存器索引 |
| | **Immediate / Constant / `Rs1`** | 32 bits | 第二源操作数（寄存器索引、常量内存偏移或 32-bit 立即数） |
| **控制与扩展半字**（控制字） | **Flags / Source 2 (`Rs2`)** | 41 bits | 第三源寄存器（如 `FFMA` 的累加寄存器 `Rc`）及舍入模式（`RN`/`RM`/`RP`/`RZ`）、`FTZ`、取负/绝对值（`NEG`/`ABS`）等修饰符 |
| | **Stall Count** | **4 bits** | 发射本指令后，Warp 调度器至少等待的周期数（`0–15`），用于隐藏固定延迟算术管线延迟 |
| | **Yield (`Y`)** | **1 bit** | 是否提示调度器在停顿期间切换至同一 SMSP 内的其他就绪 Warp |
| | **Write Barrier (`WR`)** | **3 bits** | 分配给本条可变延迟指令的写依赖屏障编号（`0–5`，`7` 表示不分配），保护后续 RAW/WAW 依赖 |
| | **Read Barrier (`RD`)** | **3 bits** | 分配给本条指令的读依赖屏障编号（`0–5`，`7` 表示不分配），保护源寄存器在读取完成前不被后续写入覆盖（WAR） |
| | **Wait Barrier Mask** | **6 bits** | 6-bit 位掩码（对应屏障 `0–5`），本指令发射前必须等待掩码中所有置位屏障清零 |
| | **Reuse Flags (`.reuse`)** | **4 bits** | 指示对应源操作数是否写入 **Operand Collector Reuse Cache**，供紧随其后的指令直接复用而不必重读物理寄存器文件 |

### 5.3 “Barrier”：CUDA 生态中被重载最严重的术语（Slide 26）

讲者专门用一页幻灯片澄清：在 NVIDIA 文档与论文中，**至少有 4 套完全不同层级的硬件机制都被称作“Barrier”**：

1. **SASS 依赖屏障（Read / Write Dependency Barriers）**：编码在 128-bit 指令控制字中的 6 个硬件记分牌槽位（`0–5`），负责追踪长延迟/可变延迟指令的寄存器数据依赖，在默认 `cuobjdump` 输出中并不显示，与其他同步原语毫无关系；
2. **线程块同步屏障（`BAR` 指令）**：即 CUDA 中的 `__syncthreads()`，负责同一 CTA（Thread Block）内全部线程的控制流与共享内存同步；
3. **异步拷贝屏障（Async-group & `mbarrier`）**：Ampere 引入的 `cp.async` 异步拷贝完成追踪机制；
4. **Hopper TMA 与 Tensor Core（WGMMA）屏障体系**：支持 CTA 级与 Cluster 级组播（Multicast）的异步事务屏障。

Slide 26 同时引用了 PTX 文档中的 **Table 6（异步拷贝方向与完成机制对照表）**：

| 目标内存空间（Destination） | 源内存空间（Source） | 异步拷贝（Asynchronous Copy） | 批量异步拷贝（Bulk-Async / TMA） |
| :--- | :--- | :--- | :--- |
| Global | Global | 不支持 | 不支持 |
| Global | `Shared::cta` | 不支持 | Bulk async-group |
| `Shared::cta` | Global | Async-group, `mbarrier` | `mbarrier` |
| `Shared::cluster` | Global | 不支持 | `mbarrier` (multicast) |
| `Shared::cta` | `Shared::cluster` | 不支持 | `mbarrier` |
| `Shared::cta` | `Shared::cta` | 不支持 | 不支持 |

---

## 6. GPU 存储拓扑、SM 子分区微架构与 Uniform 通路（Slides 19–25）

### 6.1 审慎看待非官方微架构资料与 GPC 缓存层次（Slide 19）

讲者提醒：尽管社区和论文（见文末附录）以及 NVIDIA 官方开发者论坛提供了极高质量的微架构分析，但由于芯片设计变量极多，任何第三方资料都难以保证 100% 精确，甚至内部硬件规格文档也难以兼顾完备与零误差。

作为示例，Slide 19 展示了讲者本人绘制的 **V100 GPC 与 H100 GPC 存储与指令缓存层次对比**（同时坦承 H100 实际具有多行多列 TPC，且每 Sub-Core 的 3 KiB L0 指令缓存对大多数调优并无直接影响）：

| 层级 | V100 GPC | H100 GPC | 关键微架构特征 |
| :--- | :--- | :--- | :--- |
| **L2 Cache 接口** | 物理地址访问 | 物理地址访问 | 128B 缓存行，32B 扇区（Sector） |
| **MMU / TLB** | 每次未命中抓取 $16 \times 2\,\text{MB}$ 页 | 每次未命中抓取 $16 \times 2\,\text{MB}$ 页 | 虚实地址转换（V100 总覆盖约 $8192\,\text{MB} = 256 \times 32\,\text{MiB}$） |
| **L1.5 I-Cache / C-Cache** | $128\,\text{KiB}$ 指令与常量 L1.5 | $128\,\text{KiB}$（估算）指令与常量 L1.5 | 256B 缓存行，配合激进指令预取 |
| **每 TPC 指令 L1** | $12\,\text{KiB}$ Instruction L1（2 SM 共享） | $32\,\text{KiB}$ Instruction L1（2 SM 共享） | 位于 TPC 层级而非每 SM 独立 |
| **每 SM 数据 L1/SMEM** | $128\,\text{KiB}$ 统一 L1/SMEM | $256\,\text{KiB}$ 统一 L1/SMEM | 紧耦合于 SM 内部 |
| **每 Sub-Core L0** | $3\,\text{KiB}$ L0 I-Cache + $2\,\text{KiB}$ L0 C-Cache | $3\,\text{KiB}$ L0 I-Cache | 服务单个 SMSP Warp 调度器 |
| **片上拓扑延迟差异** | 距 L2 越深延迟越高（20+++ 周期） | 多列 TPC，距 L2 越深延迟越高（20+++ 周期） | 导致不同 SM 访问全局 L2 存在非均匀延迟 |

### 6.2 从 H100 全芯片到 SM 与 Sub-Core（Slides 20–24）

讲者指出，近年来 NVIDIA 在 Hot Chips 上的演讲日益偏重系统级互联（Slide 20 展示 Hopper H100：800 亿晶体管、TSMC 4N、132 个 SM、4th Gen Tensor Core、Thread Block Clusters、**两片分割式 50 MB L2 Cache**、HBM3、PCIe Gen5、900 GB/s 4th Gen NVLink），因此要深入 SM 内部必须回溯 **Volta 与 Turing 时代的 Hot Chips 微架构图**（Slides 23–24）并结合 Hopper SM 框图（Slide 21）交叉理解。

#### Hopper H100 单个 SM 的硬件构成（Slide 21）

一个 H100 SM 顶部共享 1 个 L1 指令缓存，底部共享 **Tensor Memory Accelerator（TMA）**、**256 KiB L1 Data Cache / Shared Memory** 和 4 个 Texture 单元；主体均分为 **4 个完全对称的 SM 子分区（SMSP / Sub-Core）**，每个子分区包含：

- 1 × L0 指令缓存、1 × Warp 调度器（32 threads/clk）、1 × 指令分派单元（Dispatch Unit，32 threads/clk）；
- 1 × 物理寄存器文件：**$16,384 \times 32\text{-bit} = 64\,\text{KiB}$**（即 512 个 32 线程宽向量寄存器，整个 SM 共 $65,536 \times 32\text{-bit} = 256\,\text{KiB}$）；
- 执行单元阵列：**16 × INT32**、**32 × FP32**（两列 16 宽，其中一列为全功能 FP32/FMA，另一列为 FMALite/INT32 复用管线）、**16 × FP64**、**1 × 4th Gen Tensor Core**、**8 × LD/ST**、**1 × SFU（特殊函数单元，4 ops/clk）**。

#### Volta vs Turing Sub-Core 微架构与执行管线细节（Slides 23–24）

| 子分区部件 | Volta Sub-Core（Hot Chips 29） | Turing Sub-Core（Hot Chips 31） | 关键说明与后续演进 |
| :--- | :--- | :--- | :--- |
| **Warp Scheduler** | 1 Warp 指令 / 周期 | 1 Warp 指令 / 周期 | **核心发射瓶颈：每 SMSP 每周期仅发射 1 条 Warp 指令（每 SM 4 条）** |
| **BRU（分支单元）** | 1 Branch / 周期 | 1 Branch / 4 周期 | 处理分支与汇聚控制流 |
| **Uniform 通路** | 无 | **URF（2 KiB）+ UDP（1 instr / 2 clk）** | Turing 首次引入标量 Uniform 寄存器与数据通路 |
| **Math Dispatch Unit** | 1 Warp 指令 / 周期（同时驱动 2+ 数据通路） | 1 Warp 指令 / 周期 | 将指令送往各独立算术管线并发执行 |
| **FP32 / INT / FP64 / MUFU** | FP64: 8/clk，INT: 16/clk，FP32: 16/clk，MUFU: 4/clk | FP16: 32/clk，FP32: 16/clk，INT: 16/clk，MUFU: 4/clk | 讲者注：后续架构中 `MUFU`（SFU）经由独立 MIO 队列分派；GA102/H100 新增 **FMALite** 管线使 FP32 达 32/clk/SMSP |
| **Tensor Core** | 两个 $4\times 4\times 4$ Tensor/clk | FP16/INT8/INT4 Tensor / 4–8 clk | 独立于标准标量/向量 Math 管线 |
| **MIO Queue & Scheduler** | 1 Warp 指令 / 2 周期，MIO 数据通路 64B/clk | 1 Warp 指令 / 4 周期，MIO 数据通路 64B/clk | 暂存 Load/Store/TEX/SFU 等长延迟或非固定延迟指令以供后续调度 |

#### 关键微架构“反直觉”细节：管线映射与并发执行（Slide 24）

Turing Hot Chips 实测表明，在典型图形/计算负载中，每执行 100 条 FP 管线指令，平均可以并发执行 **36 条 INT 管线指令**（涵盖 `iadd`、select、fp min/max、compare 等）。讲者特别点破一个**极易误解但极其重要的硬件事实**：

- **32-bit 整数乘加指令 `IMAD` 实际执行在“FP 管线”中**，而非 INT 管线；
- **FP32 最小/最大值指令（`FMNMX`）实际执行在“INT 管线”中**。

这一设计的直接工程红利在于：在地址计算密集型核函数中，编译器可以将 `IADD` / `CMP`（走 INT 管线）与 32-bit `IMAD`（走 FP 管线）交错发射，实现两条算术管线的硬件级并发执行（Concurrent Execution）。而在 Ampere GA102 与 Hopper H100 中，硬件进一步加入了额外的 **FMALite** 管线以翻倍纯 FP32 FMA 吞吐（每 SM 128 FP32/clk），但仍受制于每 SMSP 每周期 1 条指令的发射上限。

### 6.3 寄存器文件 Bank 冲突与操作数收集器（Operand Collector）

为了在有限的芯片面积和功耗下提供极高的寄存器读写带宽（单条 3 源操作数指令如 `FFMA Rd, Ra, Rb, Rc` 需在单个周期为 32 个线程读取 $3 \times 32 \times 4 = 384\,\text{B}$ 并写回 $128\,\text{B}$），SM 物理寄存器文件并不采用昂贵的多端口 SRAM，而是拆分为多个单端口的物理 **Bank**（不同代际通常按寄存器编号模 2 或模 4 映射），并在执行单元前端设置 **操作数收集器（Operand Collector）** 与 **Reuse Cache（`.reuse`）**：

- 当单条指令的多个源操作数落入同一个物理寄存器 Bank 且未命中 Reuse Cache 时，即发生 **Register File Bank Conflict**，操作数收集器必须拆分为多个周期串行读出，引入额外气泡；
- 通过编译器的寄存器着色（Register Coloring）分散源操作数的 Bank 编号，并在外积类循环（如 GEMM）中为被连续复用的操作数打上 **`.reuse` 标志**，可直接从收集器本地缓存提供操作数，既消除 Bank 冲突，又大幅降低寄存器文件动态功耗。

### 6.4 Turing Uniform 寄存器与标量数据通路演进（Slide 25）

从 Turing（SM7.5）起，NVIDIA 引入了 **Uniform Datapath（UDP）与 Uniform Register File（URF，每 SMSP 2 KiB）**，核心理念被称为 **“逆向矢量化（Reverse Vectorization）”**：

- **目标**：在保留 Volta 独立线程调度模型的前提下，消除 Warp 内 32 个线程对相同标量数据（如循环计数器、数组基址、核函数参数、统一谓词）的冗余存储与冗余计算；
- **实现机制**：由编译器与硬件协同自动将 Warp 统一数据提升至标量寄存器（`UR0–UR62`, `URZ`, `UP0–UP6`），交由独立的标量数据通路（UDP）执行（例如在 Forza MS7 中开启 DX12 bindless constants 配合 URF/UDP 带来 $+12.7\%$ 性能提升）。

Slide 25 给出的真实 Turing SASS 代码片段清晰展示了 Uniform 指令与传统向量指令的混编：

```sass
UIADD3            UR13, UR9, 0x300001, URZ
ULDC.64           UR20, [UR6 + 0x18], !UP7
UIADD3            UR6, UR8, UR10, URZ
UIADD3            UR8, UR9, 0x300002, URZ
FSETP.NEU.FTZ.AND P1, PT, R15, cx[UR20][0x64], PT
ULOP3.LUT         UR12, UR13, 0xffffff, URZ, 0xc0, !UP7
```

**从 CISC 走向纯 RISC 的 Hopper 演进（Slide 25 批注）**：注意上述 `FSETP` 指令中的 `cx[UR20][0x64]` 操作数。在 Hopper 之前，NVIDIA 允许算术指令直接内联寻址常量内存（Constant Memory，如核函数参数）。这种极具 CISC 色彩的设计存在严重的延迟不确定性——一旦常量缓存未命中，一条看似普通的“算术指令”可能需要等待 **1000+ 周期**从 DRAM 取回数据。到了 **Hopper（SM9.0）**，NVIDIA 移除了算术指令的内联常量内存寻址，统一改由显式的 **`LDC` / `ULDC`** 加载指令先将常量取入寄存器再参与计算，使指令集更趋纯粹的 RISC 风格。

---

## 7. 指令吞吐量、Warp 停顿与 Little's Law（Slides 27–29）

### 7.1 原生算术指令吞吐量表与发射上限（Slide 27）

CUDA C++ Programming Guide 第 5.4.1 节 *Arithmetic Instructions*（Table 4）是官方文档中少见地直接透露微架构细节的窗口，列出了各计算能力（Compute Capability）下**每个 SM 每个时钟周期可完成的原生算术结果数**：

| 原生算术指令类型 | CC 5.0 / 5.2 | CC 5.3 | CC 6.0 | CC 6.1 | CC 6.2 | CC 7.x | CC 8.0 | CC 8.6 | CC 8.9 | CC 9.0 (H100) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP16 加 / 乘 / 乘加（`HFMA2`）** | N/A | 256 | 128 | 2 | 256 | 128 | 256 | 256 | 128 | 256 |
| **FP32 加 / 乘 / 乘加（`FFMA`）** | 128 | 128 | 64 | 128 | 128 | 64 | 64 | 128 | 128 | 128 |
| **FP64 加 / 乘 / 乘加（`DFMA`）** | 4 | 4 | 32 | 4 | 4 | 32 | 32 | 2 | 2 | 64 |
| **FP32 特殊函数（`rcp`/`rsqrt`/`__log2f`/`exp2f`/`__sinf`/`__cosf`，走 SFU/MUFU）** | 32 | 32 | 16 | 32 | 32 | 16 | 16 | 16 | 16 | 16 |

**如何理解表中的吞吐加总？** 讲者点出了最核心的微架构约束：

- 每个 SM 有 4 个子分区（SMSP），**每个 SMSP 每周期最多发射 1 条 Warp 指令（每 SM 4 条指令/周期）**；
- 一条标准 32 线程宽度的 FP32 指令（如 `FFMA`）产生 32 个结果，4 个 SMSP 每周期各发射 1 条即对应 $4 \times 32 = 128$ 个 FP32 结果/周期（正是 H100/GA102 的峰值）；
- 而每 SM 256 个 FP16 结果/周期是如何实现的？依靠的是 **SIMD 打包指令（`HFMA2` / `2xFP16`）**——单条 Warp 指令在每个线程的 32-bit 寄存器中同时处理 2 个 FP16（`half2`），因此 $4\text{ SMSP} \times 32\text{ threads} \times 2 = 256$ 结果/周期。如果代码没有打包成 `half2` 而是执行标量 FP16，吞吐会直接腰斩！

### 7.2 典型指令延迟参考与 Nsight Compute Warp Stall 诊断（Slide 28）

在理解吞吐的同时，必须区分**固定延迟管线**与**可变延迟管线**的典型延迟量级，以准确解读 Nsight Compute 中的 Warp Stall 统计指标：

| 指令类别 | 代表 SASS 指令 | 典型延迟（周期） | 依赖追踪方式 | Nsight Compute 主要停顿指标 |
| :--- | :--- | :---: | :--- | :--- |
| 常规 FP32 / INT32 算术 | `FFMA`, `FADD`, `IADD3`, `IMAD`, `LOP3`, `HFMA2` | 4–6 cycles | 静态 Stall Count | `stall_wait`（固定延迟依赖）/ `stall_math_pipe_throttle`（算术管线满） |
| 特殊函数单元（SFU） | `MUFU.RCP`, `MUFU.EX2`, `MUFU.TANH` | ~15–25 cycles | 记分牌屏障（MIO） | `stall_short_scoreboard` / `stall_mio_throttle` |
| Shared Memory 访存 | `LDS`, `STS` | ~20–30 cycles（无 Bank 冲突） | 记分牌屏障（MIO） | `stall_short_scoreboard` / `stall_mio_throttle` |
| 全局显存访存（L1 / L2 / HBM） | `LDG`, `STG` | L1 ~35 / L2 ~200–250 / HBM ~500–1000 cycles | 记分牌屏障（TEX/LSU） | `stall_long_scoreboard` / `stall_lg_throttle`（LSU 请求队列满） |
| 同步与排空 | `BAR`, `BSYNC`, `EXIT` | 取决于最慢线程/访存 | 硬件同步单元 | `stall_barrier` / `stall_drain` |
| 就绪但未被选中 | 任意就绪指令 | — | 调度仲裁 | `stall_not_selected`（健康信号：说明可调度 Warp 充裕，算力/发射饱和） |

Slide 28 还专门提及一项在编译器调优中极为实用的技巧——**`2xFP16 or Die Trying`**（强制将标量 FP16 运算向量化打包为 `half2` 以触发 `HFMA2` / `HADD2`，在单条指令发射槽位内实现双倍有效算术吞吐）。

### 7.3 为什么依然会停顿？—— Little's Law 与 Arun 推论（Slide 29）

隐藏从 L2（约 200 周期）到远端 HBM（约 1000 周期）的访存延迟，本质上遵循排队论中的 **Little's Law（利特尔法则）**：

$$\text{In-Flight Work (在途请求总量)} = \text{Bandwidth (目标带宽)} \times \text{Latency (往返延迟)}$$

Slide 29 通过经典的吞吐-延迟管道模型说明：若单步耗时 $2\,\text{s}$（带宽 $0.5/\text{s}$）、管线深度 $20$ 级（总延迟 $40\,\text{s}$），如果全系统只有 1 个请求在途，实测带宽仅 $0.025/\text{s}$；要打满带宽，必须始终保持 $0.5 \times 40 = 20$ 个请求同时在途。在 GPU 上，制造足够多的在途请求必须联合依靠 **TLP（线程级并行 / Occupancy）** 与 **ILP（指令级并行 / 循环展开与向量化）**。

Slide 29 给出了一个直观的 `#pragma unroll 2` CUDA 内核实例，展示编译器如何通过提前发射多组独立加载来扩大单线程在途字节数：

```cpp
__global__
void kernel(const float * __restrict__ a,
            const float * __restrict__ b,
            float * __restrict__ c)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;

    #pragma unroll 2
    for (int i = 0; i < 2; i++) {
        const int idx = tid + i * stride;
        c[idx] += a[idx] * b[idx];
    }
}
```

经过指令调度重排后，该线程的在途访存状态分阶段演变如下：

```text
load a[i1]          ┐
load b[i1]          │
load c[i1]          ├─► 5 条 4B 加载同时在途：20 bytes in-flight / thread
load a[i2]          │
load b[i2]          ┘
fma  c[i1], a[i1], b[i1]
store c[i1]         ┐
load  c[i2]         ┘─► 8 bytes in-flight / thread
fma  c[i2], a[i2], b[i2]
store c[i2]         ──► 4 bytes in-flight / thread
```

**Arun 推论（Arun's Corollary）**：讲者基于统计直觉提出一条颇具工程启发性的经验规律——作为中心极限定理（Central Limit Theorem）的间接后果，即便平均来看活跃 Warp 数量充足，在大规模并发执行过程中，**所有线程在统计上总会不时地“扎堆”同时处于核函数中的“错误区段”**（例如大量 Warp 同时卡在长延迟等待或同步阶段，或者同时集中发起写请求），导致瞬时指令发射或内存管线出现不可避免的波动与停顿。

---

## 8. 进阶实战：GELU 前向优化、Perf/W 与 H100 Split-L2（Slides 30–33）

### 8.1 逐元素算子真的天然受限于 DRAM 带宽吗？（Slide 30）

直观上，像 `GELU` 这样的逐元素激活算子算术强度极低，理应轻松跑满 100% HBM 带宽。但 Slide 30 以 `llm.c` 中的 `gelu_forward` 为解剖对象，展示了从朴素实现逼近硬件物理极限的 5 个递进层次：

1. **`gelu_forward` 微基准与 128-bit 向量化（`x128` / `Vec4`）**：使用 128-bit 宽加载/存储（如 `float4` 或 `8×bf16` 打包结构体 `x128`），将单条 `LDG.E.128`/`STG.E.128` 指令的字节搬运效率提升 4 倍，同时显著降低地址计算指令比例与 LSU 队列压力（减轻 `stall_lg_throttle`）；
2. **在 Nsight Compute 中逐条剖析 `llm.c` 的 GELU SASS**：定位真实瓶颈并不总在 HBM，而可能暴露出过多的指令发射开销、SFU/MUFU 拥塞或不必要的标量变换；
3. **`MUFU.TANH` 与内联 PTX 的必要性**：标准 CUDA 数学库中的 `tanhf(x)` 为满足极高 ULP 精度要求，会编译为多条多项式逼近或指数运算指令序列；而现代 NVIDIA GPU（Hopper/Ampere 等）在 SFU 硬件中直接提供单条指令 **`MUFU.TANH`**（对应内联 PTX `tanh.approx.f32`）。对于 GELU 的 tanh 近似公式，使用内联 PTX 直接调用 `tanh.approx.f32` 可大幅削减指令数并显著提升能效（Perf/W）；
4. **FMA 指令重排与编译器无法跨越的边界**：由于浮点运算不满足严格结合律（$(a \cdot b) \cdot c \neq a \cdot (b \cdot c)$），在未开启破坏数值确定性的激进编译标志时，`nvcc`/`ptxas` 无法擅自重写多项式求值顺序（如 Horner 形式合并或常量预先折叠进系数），必须由开发者在源码层显式重写算式，减少指令依赖链长度并凑齐融合乘加（`FFMA`）；
5. **为何仍低于 100% HBM 带宽？—— HBM 读写切换与 Split-L2 架构**：
   - 即使算术开销近乎归零，HBM 颗粒在读（Read）与写（Write）总线方向切换时存在固有的 **Read-to-Write Turnaround 延迟开销**，同时读写并发会加剧内存控制器仲裁与队列竞争；
   - **极致优化：“L2 Side Aware Memcpy”（以及 GELU / 逐元素算子）**：如 Slide 20 的 H100 芯片图所示，Ampere/Hopper 均采用 **双分区 Split L2 架构**（芯片左半侧 SM 就近连接左侧 L2 分区，右半侧 SM 就近连接右侧 L2 分区，跨侧访问必须穿越片上跨区互联并承受更高延迟与带宽瓶颈）。通过将线程块（CTA）映射的全局内存地址与运行该 CTA 的 SM 所在物理 L2 侧对齐，可减少跨 L2 流量，从而进一步逼近 HBM 物理带宽上限。

### 8.2 总结与延伸阅读附录（Slides 31–33）

- **总结（Slide 31）**：软硬件协同优化（HW/SW Co-optimisation）永无止境——直到硬件停止演进。随着 **Blackwell** 架构的到来，新一轮微架构探索与底层算子优化才刚刚开始。
- **附录参考索引（Slides 32–33）**：讲者整理并持续维护了一份全面的 NVIDIA GPU 微架构论文、Hot Chips 演讲与逆向研究资料清单，托管于 GitHub：
  - `https://github.com/ademeure/ademeure.github.io/blob/master/NVIDIA-Microarchitecture-Sources.md`
  - 课件内重点引用的核心一手文献包括：
    - Jack Choquette 等：*Volta*（Hot Chips 29）、*Turing*（Hot Chips 31）、*Hopper H100*（Hot Chips 34）官方微架构演讲；
    - Zhe Jia 等：*Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking*；
    - Da Yan, Wei Wang, Xiaowen Chu：*Optimizing Batched Winograd Convolution on GPUs*（PPoPP '20）；
    - Kuter Dinel：`nv_isa_solver`（H100 / Ada ISA 编码解析器）；
    - Olivier Giroux：*Synchronisation is bad, but if you must…*（GTC S9329）；
    - NVIDIA 官方文档：*CUDA C++ Programming Guide §5.4.1 Arithmetic Instructions* 与 *Binary Utilities (`cuobjdump` / `nvdisasm`)*；
    - NVIDIA Research 博客：*Designing Arithmetic Circuits with Deep Reinforcement Learning*（Slide 22，PrefixRL 算术电路设计）。
