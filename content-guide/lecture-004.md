前三讲建立了“如何编写可正确运行的 CUDA 内核”的编程模型，而本讲（对应 PMPP 第 4–5 章）则首次揭开 GPU 的物理微架构：深入 **SM 执行调度管线、Warp 延迟隐藏、四维片上资源约束、Roofline 算术强度建模与 Shared Memory 分块数据复用**。能否用数学公式准确诊断一个内核是受限于 HBM 带宽、片上算力、寄存器文件还是共享内存，直接决定了后续 Lecture 5（高性能 GEMM）、Lecture 8（调优清单）与 Lecture 12（FlashAttention）的工程上限。

---

## 一、系统栈定位与知识地图

从 PyTorch 上层算子到底层硅片执行，性能瓶颈按以下因果链逐层下沉：

1. **宿主与数据管道层**：若 `nvidia-smi` 利用率远低于 100%，瓶颈通常在 CPU 数据加载（DataLoader I/O）或频繁小核同步启动（Kernel Launch Overhead），而非单核效率。
2. **算子图与片外访存层（Ch.5 核心）**：Eager PyTorch 为每个逐点操作单独读写 HBM；**算子融合（Kernel Fusion）**与**片上分块（Tiling）**的本质都是提高**算术强度（Arithmetic Intensity, $\text{FLOP/B}$）**，削减 HBM 流量。
3. **SM 调度与延迟隐藏层（Ch.4 核心）**：GPU 没有 CPU 那样的巨型乱序执行窗口和硬件分支预测器，而是依赖**零开销硬件 Warp 上下文切换**与充足的**活跃 Warp 并发度（Occupancy）**来掩盖 20–400 周期的指令与显存延迟。
4. **指令发射与微架构执行层**：规避低吞吐指令（如消费级 GA102 上的 FP64）、消除 Warp Divergence、避免寄存器溢出（Spilling）和共享内存数据竞争（RAW/WAR）。

---

## 二、SM 微架构解剖与基于利特尔法则（Little's Law）的延迟隐藏

### 2.1 GA102（RTX 3090）SM 四分区物理拓扑

现代 NVIDIA GPU（Volta / Turing / Ampere / Hopper）的每个 SM 内部均被硬划分为 **4 个对称子分区（SM Sub-Partitions, SMSP）**。下方的硬件结构图展示了 RTX 3090（GA102, `sm_86`）单个 SM 的核心资源布局：

```text
+================================================================================+
|                   GA102 Streaming Multiprocessor (SM, sm_86)                   |
|   Max Resident: 1536 Threads (48 Warps) | 16 Thread Blocks | 64K x 32b Regs   |
+=======================================+========================================+
|         Sub-Partition 0 (SMSP 0)      |         Sub-Partition 1 (SMSP 1)       |
|  [ L0 I-Cache | Warp Scheduler | Disp]|  [ L0 I-Cache | Warp Scheduler | Disp] |
|  [ Register File: 16,384 x 32-bit   ] |  [ Register File: 16,384 x 32-bit   ]  |
|  +-----------+-----------+----------+ |  +-----------+-----------+----------+  |
|  | 16 FP32/  | 16 FP32   | 3rd-Gen  | |  | 16 FP32/  | 16 FP32   | 3rd-Gen  |  |
|  |   INT32   |  (only)   | Tensor   | |  |   INT32   |  (only)   | Tensor   |  |
|  +-----------+-----------+----------+ |  +-----------+-----------+----------+  |
|  | 4x LD/ST  |  1x SFU   | (FP64*)  | |  | 4x LD/ST  |  1x SFU   | (FP64*)  |  |
+=======================================+========================================+
|         Sub-Partition 2 (SMSP 2)      |         Sub-Partition 3 (SMSP 3)       |
|   (Same: Scheduler, 16K Regs, 32 FP32 [16 INT32], 1 Tensor Core, 4 LD/ST, SFU) |
+================================================================================+
|              Unified On-Chip SRAM: 128 KB (L1 Data Cache / Shared Mem)         |
|           SMEM Config: 0 / 8 / 16 / 32 / 64 / 100 KB  |  L1 >= 28 KB           |
+--------------------------------------------------------------------------------+
|             4x Texture Units (Tex)        |        2nd-Gen RT Core             |
+================================================================================+
        * 注：整颗 GA102 SM 仅配 2 个 FP64 单元（吞吐仅为 FP32 的 1/64）
```

跨代际主流架构关键 SM 硬件上限对比：

| 硬件资源指标（单 SM） | RTX 3090（GA102, `sm_86`） | A100（GA100, `sm_80`） | H100（GH100, `sm_90`） |
| :--- | :--- | :--- | :--- |
| 整卡 SM 数量 | 82 | 108 | 132（SXM5） |
| 最大驻留线程数 / Warp 数 | **1536（48 Warps）** | 2048（64 Warps） | 2048（64 Warps） |
| 最大驻留 Thread Blocks | 16 | 32 | 32 |
| 32-bit 寄存器文件容量 | 65,536（4 × 16K） | 65,536（4 × 16K） | 65,536（4 × 16K） |
| 统一片上 L1/SMEM SRAM | 128 KB（SMEM $\le 100\text{ KB}$） | 192 KB（SMEM $\le 164\text{ KB}$） | 256 KB（SMEM $\le 228\text{ KB}$） |
| 单 SM FP32 / FP64 吞吐比 | **128 : 2（64:1）** | 64 : 32（2:1） | 128 : 64（2:1） |

### 2.2 用利特尔法则（Little's Law）定量推导延迟隐藏

为什么 GPU 可以去掉昂贵的乱序执行重排缓冲区（ROB）而依然跑满流水线？核心机制是**硬件多线程延迟隐藏（Latency Hiding）**。每个驻留 Warp 的寄存器状态常驻片上 Register File 中，当 Warp $A$ 发射一条长延迟指令（例如依赖 Global Memory 加载或高延迟 FMA 流水线）被阻塞时，Warp Scheduler 在**下一个时钟周期以零切换开销**直接从就绪队列（Eligible Warps）中选取另一个 Warp $B$ 发射指令。

根据排队论中的**利特尔法则（Little's Law）**：稳态系统中维持目标吞吐率 $\lambda$ 且单次操作平均驻留延迟为 $L$ 时，系统内必须同时存在至少 $N = \lambda \cdot L$ 个并发在途请求。将其应用于 GPU SM 的两个关键层面：

#### 1. 指令流水线延迟隐藏（算术发射维）

设单个 SM 共有 $S = 4$ 个子分区，每个子分区每周期最多发射 1 条 Warp 指令，则满载发射速率为 $\text{IssueRate} = 4\text{ warps/cycle}$（或单个子分区 $\text{IssueRate}_{\text{SMSP}} = 1\text{ warp/cycle}$）。设某类算术流水线（如 FP32 `FFMA`）的执行延迟为 $L_{\text{pipe}}$ 周期（Ampere/Hopper 上典型值为 $L_{\text{pipe}} = 4\text{ cycles}$），若同一条 Warp 内不存在独立指令（$\text{ILP} = 1$），则要使 4 个子分区每周期均不空转，单 SM 至少需要：

$$N_{\text{warps}} \ge \frac{L_{\text{pipe}} \cdot \text{IssueRate}}{\text{ILP}} = \frac{4 \times 4}{1} = 16\text{ warps}$$

若面对更长延迟的片外显存加载延迟 $L_{\text{mem}}$（例如 $L_{\text{mem}} \approx 300\text{–}400\text{ cycles}$），且在每次访存之间该 Warp 仅插入 $k$ 条独立算术指令，则单个 Warp 每 $L_{\text{mem}}$ 周期只能贡献约 $k$ 次发射，为保持 $\text{IssueRate}$ 满载所需的活跃 Warp 数扩展为：

$$N_{\text{warps}} \ge \frac{L_{\text{mem}} \cdot \text{IssueRate}}{k}$$

可见，当计算密度较低（$k$ 很小）时，需要极高的活跃 Warp 数才能填满 $L_{\text{mem}}$ 的等待窗口。

#### 2. 显存带宽延迟积（内存级并行度 MLP 维）

对于 Memory-Bound 内核（如 `rgb2gray` 或 `my_gelu`），目标不是打满所有 ALU，而是打满 HBM 峰值带宽 $\text{BW}_{\text{peak}}$。以 RTX 3090 为例（$\text{BW}_{\text{peak}} = 936\text{ GB/s}$，82 个 SM，HBM 往返延迟 $T_{\text{lat}} \approx 250\text{ ns}$）：

- 均摊到单个 SM 需维持的带宽：$\text{BW}_{\text{SM}} = 936 / 82 \approx 11.41\text{ GB/s}$；
- 由 Little's Law，单个 SM 上必须同时维持的**在途字节数（In-Flight Bytes）**为：
  $$B_{\text{in-flight}} = \text{BW}_{\text{SM}} \times T_{\text{lat}} \approx 11.41\text{ GB/s} \times 250\text{ ns} \approx 2854\text{ Bytes}$$
- 若每个 Warp 每次发射一条 32 线程合并的 `float`（4 B）全局加载，单次事务搬运 $32 \times 4 = 128\text{ B}$。在无指令级并行（每 Warp 仅 1 条未决 `LDG`）时，单 SM 至少需要：
  $$N_{\text{warps, mem}} \ge \left\lceil \frac{2854\text{ B}}{128\text{ B/warp}} \right\rceil = 23\text{ warps}$$
  即在 GA102（上限 48 Warps）上需要约 **$48\%$ 以上的占用率**，才能把显存控制器队列完全喂饱。

<div class="callout" markdown="1">
**系统架构洞见：高 Occupancy 是延迟隐藏的充分条件，而非绝对必要条件**

从上述公式可见，增加在途字节数 $B_{\text{in-flight}}$ 有两条正交路径：
1. **增加线程级并行度（TLP / Occupancy）**：让更多 Warp 驻留在 SM 上；
2. **增加单线程指令级并行度（ILP / 向量化加载 `float4`）**：若每个线程用 `LDG.128`（`float4`）一次加载 16 B，单 Warp 单条指令即可产生 $512\text{ B}$ 在途流量，仅需 $\lceil 2854 / 512 \rceil = 6$ 个 Warp（12.5% Occupancy）即可打满带宽！这也是 Vasily Volkov 经典论文《Better Performance at Lower Occupancy》及现代高性能 GEMM/FlashAttention 内核敢于以 25%–50% Occupancy 换取大量寄存器分块（Register Blocking）的根本物理原因。
</div>

---

## 三、SM 占用率四维资源约束与交互实验

### 3.1 硬件精确约束方程（含分配粒度对齐）

单个 SM 上实际可并发驻留的活跃 Block 数量 $B_{\text{active}}$，受以下四项物理硬件上限的**木桶最小值**决定：

$$B_{\text{active}} = \min\!\left( B_{\max}^{\text{SM}},\; \left\lfloor \frac{W_{\max}^{\text{SM}}}{W_{\text{blk}}} \right\rfloor,\; \left\lfloor \frac{R_{\text{SM}}}{W_{\text{blk}} \cdot \lceil 32 \cdot r / G_R \rceil \cdot G_R} \right\rfloor,\; \left\lfloor \frac{S_{\text{SM}}}{\lceil S_{\text{blk}} / G_S \rceil \cdot G_S} \right\rfloor \right)$$

其中各项含义为：
- $W_{\text{blk}} = \lceil \text{ThreadsPerBlock} / 32 \rceil$：每 Block 包含的 Warp 数；
- $B_{\max}^{\text{SM}}, W_{\max}^{\text{SM}}$：单 SM 最大 Block 数与最大 Warp 数（GA102 为 16 与 48；H100 为 32 与 64）；
- $r$：编译器为每线程分配的 32-bit 寄存器数，硬件并非按“1 个寄存器”连续分配，而是按 **Warp 级粒度 $G_R = 256$ 个寄存器**向上取整分配（`sm_80`/`sm_86`/`sm_90`）；
- $S_{\text{blk}}$：每 Block 静态 + 动态 Shared Memory 需求，硬件按 **$G_S = 128\text{ B}$** 粒度向上取整分配；
- 最终理论占用率为：$\text{Occupancy} = \dfrac{B_{\text{active}} \cdot W_{\text{blk}}}{W_{\max}^{\text{SM}}} \times 100\%$。

### 3.2 交互计算器：探索 SM 资源瓶颈与占用率悬崖

拖动下方交互控件（基于 H100 SM 参数：64 Warps / 32 Blocks / 65,536 Regs / 228 KiB SMEM），亲自验证三类典型瓶颈切换：

1. **寄存器悬崖测试**：保持 `Threads/Block = 256`、`SMEM = 0 KiB`，将 `Regs/Thread` 从 `32` 缓慢增至 `40`、`64`、`72`、`128`，观察每 SM 活跃 Block 数如何呈阶梯状骤降；
2. **Tile 尺寸 vs SMEM 测试**：模拟较大分块，将 `SMEM` 拖至 `64 KiB`、`96 KiB`、`120 KiB`，观察瓶颈如何从线程上限切换为共享内存上限；
3. **非对齐 Block 尺寸陷阱**：尝试 `Threads/Block = 768`（24 Warps），即使寄存器和共享内存均为最低，由于 $\lfloor 2048 / 768 \rfloor = 2$，占用率也会被硬锁死在 $75\%$。

<div data-widget="gm-occupancy"></div>

### 3.3 读懂 `ptxas --ptxas-options=-v` 编译器诊断报告

本讲 Notebook 在 `load_inline` 中全部开启了 `extra_cuda_cflags=['--ptxas-options=-v']`，这是 CUDA 工程师定位寄存器占用与溢出的第一手观测手段。汇总本讲四个内核在 `sm_86` 上的真实编译报告：

| 内核名称 | 32-bit 寄存器 / 线程 | Static SMEM | Constant Mem `cmem[0]` | Stack / Spill |
| :--- | :--- | :--- | :--- | :--- |
| `my_empty_kernel` | 4 | 0 B | 372 B | 0 B / 0 B |
| `my_gelu_kernel` | 12 | 0 B | 372 B | 0 B / 0 B |
| `rgb_to_grayscale_kernel` | 14 | 0 B | 372 B | 0 B / 0 B |
| `tiled_matmul_kernel` (`T=16`) | **36** | **2048 B** | 388 B | 0 B / 0 B |

- **`cmem[0]`**：存放 CUDA 内核启动参数（指针、维度整型）及运行时网格参数，属于只读常量缓存（Constant Cache），命中延迟极低（仅数周期），几乎不构成瓶颈。
- **`spill stores / spill loads`**：当每线程寄存器需求超过上限（硬件单线程最大 255 个，或被 `__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)` 主动压低）时，编译器会将多余变量溢出至 **Local Memory**。虽然 Local Memory 物理上可经过 L1/L2 缓存，但一旦发生 L1 驱逐就会产生真实 HBM 流量，代价极高。

### 3.4 Warp Divergence 的两代硬件机制与谓词化加载

- **Pre-Volta（$\le$ Pascal）**：单 PC + 32-bit Active Mask + SIMT Stack。硬件在分支处压栈，串行跑完 `then` 和 `else`，在 Immediate Post-Dominator 处强制自动重汇聚。
- **Volta+（$\ge$ Volta，独立线程调度）**：每线程维护独立 PC 与调用栈，硬件的 Convergence Optimizer 动态将处于相同 PC 的线程合并发射。优点是分支间可以细粒度交错以隐藏 DRAM 延迟、允许 Warp 内细粒度锁/无死锁生产者-消费者模式；代价是**不再保证自动重汇聚**，需要显式 `__syncwarp(mask)` 或带掩码的通信原语（如 `__shfl_sync`）。
- **为何 `(cond ? x[i] : 0.f)` 无分歧**：在 SASS 汇编级，nvcc 会先将 `cond` 写入谓词寄存器 `P0`，随后发射带谓词的加载指令 `@P0 LDG.E R1, [addr]` 与 `@!P0 MOV R1, RZ`（或 `SEL`）。Warp 内所有 32 条线程走过完全相同的 PC 序列，不产生分支跳转与控制流分裂。

---

## 四、Roofline 性能模型与算术强度的数学跃迁

### 4.1 从延迟隐藏到 Roofline 包络线

若没有跨 Warp 延迟隐藏，总时间为 $T_{\text{total}} = T_{\text{mem}} + T_{\text{comp}}$；在 SM 具备充足活跃 Warp 并将访存与计算流水重叠后，执行时间收敛为：

$$T_{\text{total}} \approx \max\!\left(T_{\text{mem}},\; T_{\text{comp}}\right) = \max\!\left(\frac{\text{Bytes}}{\text{BW}_{\text{peak}}},\; \frac{\text{FLOPs}}{P_{\text{peak}}}\right)$$

两边同除以 $\text{FLOPs}$ 并取倒数，令**算术强度（Arithmetic Intensity）** $I = \dfrac{\text{FLOPs}}{\text{Bytes}}$，即得 Roofline 性能上限公式：

$$P_{\text{attainable}}(I) = \min\!\left(P_{\text{peak}},\; \text{BW}_{\text{peak}} \cdot I\right)$$

带宽斜坡与算力平台的交点称为**硬件拐点（Ridge Point）**：

$$I_{\text{ridge}} = \frac{P_{\text{peak}}}{\text{BW}_{\text{peak}}}$$

以 **RTX 3090** 与 **H100 SXM5** 为例：
- **RTX 3090（FP32）**：$I_{\text{ridge}} = \dfrac{35.6\text{ TFLOP/s}}{936\text{ GB/s}} \approx \mathbf{38.0\text{ FLOP/B}}$；
- **H100 SXM5（FP32）**：$I_{\text{ridge}} = \dfrac{67\text{ TFLOP/s}}{3350\text{ GB/s}} = \mathbf{20.0\text{ FLOP/B}}$；
- **H100 SXM5（FP16 Tensor Core）**：$I_{\text{ridge}} = \dfrac{989\text{ TFLOP/s}}{3350\text{ GB/s}} \approx \mathbf{295.2\text{ FLOP/B}}$！

任何算术强度 $I < I_{\text{ridge}}$ 的内核都属于 **Memory-Bound**；反之属于 **Compute-Bound**。

### 4.2 案例复盘：`rgb2gray` 与 `GELU` 融合的实测拆解

1. **`rgb2gray` 的 FP64 陷阱（`0.2989` vs `0.2989f`）**：
   - $2048 \times 2048$ 图像共 $4{,}194{,}304$ 像素，读写 $4\text{ B/pixel} \Rightarrow 16.78\text{ MB}$；理论带宽时间 $16.78\text{ MB} / 936\text{ GB/s} \approx 17.9\ \mu\text{s}$。
   - 若代码中遗漏 `f` 后缀写成 `0.2989 * in[i]`，C++ 会将整型提升为 `double`（FP64），触发 GA102 每 SM 仅 **2 个 FP64 单元**（总算力仅 $0.556\text{ TFLOP/s}$！）。仅 5 次 FP64 运算就会将内核强行拖向 Compute-Bound。加上 `f` 后回归 FP32（$35.6\text{ TFLOP/s}$），实测仅需 **`26.94 µs`**（含启动与非完美合并开销，已达理论光速的 $\sim 70\%\text{–}74\%$）。
2. **近似 `GELU` 为何融合后暴涨 7.8×**：
   - 输入/输出为 $1024 \times 1024$ FP32 张量，单个张量占 $4\text{ MB}$。
   - **Eager PyTorch `gelu(x)`**：`x**3`、`0.044715 * ...`、`x + ...`、`scale * ...`、`tanh(...)`、`1 + ...`、`0.5 * x * ...` 等共拆分为 **7–8 个独立内核**，每个内核都要从 HBM 读 $4\text{–}8\text{ MB}$ 并写回 $4\text{ MB}$ 中间张量，总计约 $60\text{–}80\text{ MB}$ 显存读写外加 8 次 Kernel Launch，实测 **`435 µs`**。
   - **手写融合 `my_gelu_kernel`**：仅 1 次读（$4\text{ MB}$）+ 1 次写（$4\text{ MB}$）= **$8\text{ MB}$**，全部中间多项式与 `tanhf` 在 12 个寄存器内完成！算术强度从约 $0.2\text{ FLOP/B}$ 提升至约 $1.5\text{ FLOP/B}$，实测降至 **`55.9 µs`**（甚至快于内置 `F.gelu` 的 `61.6 µs`）。

### 4.3 严格推导：Naive Matmul 到 $T \times T$ Shared Memory Tiled Matmul 的算术强度跃迁

考虑 FP32（每元素 $4\text{ Bytes}$）矩阵乘法 $C_{H \times W} = M_{H \times K} \cdot N_{K \times W}$，为简化表达式设 $H = W = K = n$：

#### 1. 朴素矩阵乘法（`simple_matmul_k`）

- 每个线程计算输出矩阵的一个元素 $C_{r,c} = \sum_{i=0}^{n-1} M_{r,i} N_{i,c}$；
- **浮点运算量**：$n$ 次乘法 + $n$ 次加法 = **$2n\text{ FLOPs}$**（全矩阵共 $2n^3\text{ FLOPs}$）；
- **逻辑 Global Memory 流量**（不计 L1/L2 硬件缓存偶然命中）：每轮循环读 1 个 `float` from $M$、1 个 `float` from $N$，合计读取 $2n \times 4 = 8n\text{ Bytes}$；末尾写回 $C_{r,c}$ 占 $4\text{ Bytes}$。全矩阵总读取流量高达 **$8n^3\text{ Bytes}$**；
- **算术强度**：
  $$I_{\text{naive}} = \frac{2n\text{ FLOPs}}{8n\text{ B} + 4\text{ B}} \xrightarrow{n \gg 1} \frac{2n}{8n} = \mathbf{0.25\text{ FLOP/B}}$$
  在 RTX 3090 上，$0.25\text{ FLOP/B}$ 对应的带宽屋顶算力仅为 $936 \times 0.25 = 234\text{ GFLOP/s}$，连硬件峰值（$35.6\text{ TFLOP/s}$）的 **$0.66\%$** 都不到！

#### 2. $T \times T$ Shared Memory 分块矩阵乘法（`tiled_matmul_kernel`）

将一个 $T \times T$ 线程块负责的 $T \times T$ 输出子块沿 $K$ 维切分为 $n / T$ 个阶段（Phases）：

- **单阶段（1 个 $K$-Tile）的算术工作量**：块内 $T^2$ 条线程每条执行 $T$ 次 FMA（$2T\text{ FLOPs}$），整个 Block 本阶段共执行：
  $$\text{FLOPs}_{\text{phase}} = T^2 \times 2T = 2T^3\text{ FLOPs}$$
- **单阶段的 Global Memory 流量**：块内 $T^2$ 条线程协作从 Global Memory 恰好加载 $1$ 块 $M_{\text{tile}}$（$T^2$ 个 FP32）和 $1$ 块 $N_{\text{tile}}$（$T^2$ 个 FP32）进入片上 Shared Memory：
  $$\text{Bytes}_{\text{phase}} = 2 \times T^2 \times 4\text{ B} = 8T^2\text{ Bytes}$$
- **全矩阵 Global Memory 总读取流量**：共 $(n/T)^2$ 个输出块，每块执行 $n/T$ 个阶段：
  $$\text{TotalBytes}_{\text{tiled}} = \left(\frac{n}{T}\right)^2 \cdot \frac{n}{T} \cdot 8T^2 = \mathbf{\frac{8n^3}{T}\text{ Bytes}}$$
  相比朴素实现的 $8n^3\text{ Bytes}$，**Global Memory 流量严格降低了 $T$ 倍！**
- **分块后的算术强度**：
  $$I_{\text{tiled}}(T) = \frac{2T^3\text{ FLOPs}}{8T^2\text{ Bytes}} = \mathbf{\frac{T}{4}\text{ FLOP/B}}$$

| 实现方案（FP32 GEMM） | HBM 逻辑读取总量 | 算术强度 $I$ | RTX 3090 带宽屋顶上限 | 距拐点（$38.0$）差距 |
| :--- | :--- | :--- | :--- | :--- |
| 朴素版 `simple_matmul_k` | $8n^3\text{ B}$ | **$0.25\text{ FLOP/B}$** | $0.23\text{ TFLOP/s}$ | $152\times$ |
| Shared Mem 分块（$T = 16$） | $8n^3 / 16\text{ B}$ | **$4.0\text{ FLOP/B}$** | $3.74\text{ TFLOP/s}$ | $9.5\times$ |
| Shared Mem 分块（$T = 32$） | $8n^3 / 32\text{ B}$ | **$8.0\text{ FLOP/B}$** | $7.49\text{ TFLOP/s}$ | $4.75\times$ |

> **关键推论**：仅靠 1 线程算 1 输出元素的 Shared Memory Tiling，受限于单块最大 1024 线程（即 $T \le 32$），算术强度上限被死锁在 $8.0\text{ FLOP/B}$，仍远低于 RTX 3090 的 $38.0\text{ FLOP/B}$ 拐点！要真正跨过拐点进入 Compute-Bound，必须引入下一讲的 **Thread Coarsening（2D Register Blocking）**，让每个线程计算 $8 \times 8$ 个输出元素，从而在不突破 1024 线程上限的前提下将逻辑 Tile 扩大至 $128 \times 128$（$I = 32\text{ FLOP/B}$）。

---

## 五、Tiled Matmul 双屏障不变量与共享内存工程细节

### 5.1 K-Loop 中双 `__syncthreads()` 屏障：防止 RAW 与 WAR 冒险

回到课堂中 Thomas 重点提问的 `tiled_matmul_kernel` 主循环：

```cuda
for (int K_tileidx = 0; K_tileidx < (k + TILE_SIZE - 1) / TILE_SIZE; K_tileidx++) {
    // 阶段 A：协作加载第 K_tileidx 轮输入块到 Shared Memory
    M_tile[ir][ic] = valid_M ? M[...] : 0.f;
    N_tile[ir][ic] = valid_N ? N[...] : 0.f;

    __syncthreads(); // <--- Barrier 1 (Load -> Compute)

    // 阶段 B：从 Shared Memory 反复读取并执行 TILE_SIZE 次乘加
    for (int idx = 0; idx < TILE_SIZE; idx++) {
        res += M_tile[ir][idx] * N_tile[idx][ic];
    }

    __syncthreads(); // <--- Barrier 2 (Compute -> 下一轮 Load)
}
```

同一 Thread Block 内的不同 Warp（例如 $16 \times 16 = 256$ 线程包含 8 个 Warp：Warp 0 至 Warp 7）由 SM 异步独立调度，没有任何隐式步调一致保证。下方时序图严格刻画了缺少任一屏障时发生的硬件数据竞争（Data Race）：

```text
时间轴 (Clock Cycles) ──────────────────────────────────────────────────────────────────────►

            [迭代 p: Load]         B1          [迭代 p: Compute]         B2          [迭代 p+1: Load]
Warp 0 (快): ──LDG/STS(p)──► ▓▓▓▓▓▓▓▓▓ ──────► ────FMA(读tile p)────► ▓▓▓▓▓▓▓▓▓ ────► ──LDG/STS(p+1)──►
                               │                                         │
Warp 7 (慢): ─────LDG/STS(p)───► ▓▓▓ ────────► ────────FMA(读tile p)─────► ▓▓▓ ──────► ───LDG/STS(p+1)─►

[1] 若删去 Barrier 1 (Load -> Compute)：
    Warp 0 完成 STS(p) 后立即进入 FMA(p)，读取属于 Warp 7 负责填充的 M_tile/N_tile 元素，
    而此时 Warp 7 尚未写回！ => 触发 RAW (Read-After-Write，先写后读) 冒险，读到未初始化或上轮脏数据！

[2] 若删去 Barrier 2 (Compute -> 下一轮 Load)：
    Warp 0 率先完成 FMA(p) 进入第 p+1 轮，立即执行 STS(p+1) 覆写 Shared Memory 中的 M_tile/N_tile；
    此时慢速的 Warp 7 仍在执行第 p 轮的 FMA(p)！ => 触发 WAR (Write-After-Read，先读后写) 冒险，
    Warp 7 读到了第 p+1 轮的新数据并错误地与第 p 轮数据相乘！
```

### 5.2 静态共享内存 vs 动态共享内存配置

本讲内核采用的是**编译期定长静态声明**，而在通用库（如 PyTorch ATen、CUTLASS、FlashAttention）中经常需要根据运行时矩阵形状或硬件架构动态决定 Tile 大小，此时需使用**动态共享内存**：

| 维度 | 静态共享内存（Static SMEM） | 动态共享内存（Dynamic SMEM） |
| :--- | :--- | :--- |
| **声明语法** | `__shared__ float M_tile[16][16];` | `extern __shared__ float smem[];`（内部手动指针切分） |
| **容量确定时机** | 编译期常量表达式（`constexpr`） | 启动期通过第三个 `<<<grid, block, smem_bytes>>>` 参数传入 |
| **默认容量上限** | 最大 **48 KiB / Block**（传统架构默认硬上限） | 默认 48 KiB，但可通过 `cudaFuncSetAttribute` 解锁至 **100 KB（GA102）/ 164 KB（A100）/ 228 KB（H100）** |
| **解锁 >48 KiB 必备调用** | 不支持超过 48 KiB 的静态声明 | 必须在启动前调用：`cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)` |

动态切分 `M_tile` 与 `N_tile` 的标准写法如下：

```cuda
extern __shared__ float smem[];
float* M_tile = smem;                       // 前 T*T 个 float
float* N_tile = smem + tile_size * tile_size; // 后 T*T 个 float
// 启动时：tiled_matmul_kernel<<<blocks, tpb, 2 * tile_size * tile_size * sizeof(float)>>>(...)
```

<div class="callout" markdown="1">
**工程代码审计：本讲 Notebook 中的两处关键细节与隐蔽陷阱**

1. **切勿在 `tiled_matmul_kernel` 开头写 `if (r >= h || c >= w) return;`**：
   朴素版 `simple_matmul_k` 可以直接提前 `return`，但分块版绝不可以！原因有二：（a）处于边界块内的越界线程虽然最终不写回 `out[r*w+c]`，但仍负责把 `M_tile` / `N_tile` 对应槽位填零，甚至其坐标在另一矩阵维度可能并未越界；（b）更重要的是，**`__syncthreads()` 要求块内所有线程共同抵达**，若有线程提前 `return` 退出而同块其余线程到达循环内屏障，将直接触发硬件死锁（Deadlock）或未定义行为。因此边界判断只能放在最终写回处 `if ((r < h) && (c < w)) out[r * w + c] = res;`。
2. **源码中的两处小瑕疵（生产代码务必修正）**：
   - `rgb_to_grayscale_out` 与 `my_gelu_out` 中的 `TORCH_CHECK((h == output.size(0)) || (w == output.size(1)) || ...)` 误用了逻辑或 `||`（只要一项满足就通过检查），正确逻辑应全部改为 `&&`。
   - 矩阵乘基准单元的 `%timeit simple_matmul_module.simple_matmul(a, b)` 漏写了 `torch.cuda.synchronize()`。虽然 `%timeit` 连续提交数千次核函数后可能因 CUDA 命令队列满载产生背压而趋近真实执行时间，但规范的 GPU 计时应当始终采用 `torch.cuda.Event(enable_timing=True)` 或显式 `torch.cuda.synchronize()`。
</div>

---

## 六、深度推导与工程自测题

{% details 自测题 1：按硬件寄存器粒度精确核算 `tiled_matmul_kernel` 在 RTX 3090 上的占用率（`TILE_SIZE = 16` vs `32`） %}

**题目**：已知 RTX 3090（GA102, `sm_86`）单 SM 参数为：最大 1536 线程（48 Warps）、最大 16 Blocks、65,536 个 32-bit 寄存器（按 256 regs/warp 粒度分配）、共享内存配置为 64 KiB（65,536 B）。实测 `ptxas` 报告 `tiled_matmul_kernel` 每线程使用 **36 个寄存器**。请分别计算：
1. 当 `TILE_SIZE = 16`（每块 256 线程、2048 B SMEM）时，四项资源各自允许多少个 Block？实际 Occupancy 是多少？
2. 若将 `TILE_SIZE` 放大到 `32`（每块 1024 线程、8192 B SMEM），假设每线程仍占 36 个寄存器，四项资源上限与实际 Occupancy 变为多少？若部署在 H100（上限 2048 线程/SM）结果有何变化？

**完整推导**：

首先计算每 Warp 实际占用的物理寄存器数（按 $G_R = 256$ 向上取整）：

$$R_{\text{warp}} = \left\lceil \frac{32 \times 36}{256} \right\rceil \times 256 = \left\lceil \frac{1152}{256} \right\rceil \times 256 = 5 \times 256 = 1280\text{ regs/warp}$$

**情形 1：`TILE_SIZE = 16`（256 线程 = 8 Warps/Block，SMEM = 2048 B/Block）**
- **Block 数上限**：$B_{\text{blk}} = 16$
- **线程/Warp 上限**：$B_{\text{thr}} = \lfloor 48 / 8 \rfloor = \mathbf{6}$
- **寄存器上限**：每 Block 消耗 $8 \times 1280 = 10{,}240$ 个寄存器 $\Rightarrow B_{\text{reg}} = \lfloor 65{,}536 / 10{,}240 \rfloor = \mathbf{6}$（注意：若不考虑 256 粒度误算为 $\lfloor 65536 / (256 \times 36) \rfloor = 7$，就会高估寄存器余量！）
- **共享内存上限**：$B_{\text{smem}} = \lfloor 65{,}536 / 2048 \rfloor = 32$
- **结果**：$B_{\text{active}} = \min(16, 6, 6, 32) = \mathbf{6\text{ blocks}}$，活跃 Warp $= 6 \times 8 = 48 / 48$，**理论占用率 = $100\%$**。

**情形 2：`TILE_SIZE = 32`（1024 线程 = 32 Warps/Block，SMEM = 8192 B/Block）**
- **在 RTX 3090（GA102）上**：
  - 线程上限：$\lfloor 48 / 32 \rfloor = \mathbf{1}$；
  - 寄存器上限：每 Block 消耗 $32 \times 1280 = 40{,}960$ regs $\Rightarrow \lfloor 65{,}536 / 40{,}960 \rfloor = \mathbf{1}$；
  - SMEM 上限：$\lfloor 65{,}536 / 8192 \rfloor = 8$；
  - **结果**：仅能驻留 **1 个 Block（32/48 Warps）**，**占用率反而从 $100\%$ 跌至 $66.7\%$**！同时受线程与寄存器双重限制（即便寄存器降到 32，线程上限 `1536 / 1024 = 1` 依然把占用率锁死在 66.7%）。
- **在 H100（2048 线程 = 64 Warps/SM）上**：
  - 线程上限升为 $\lfloor 64 / 32 \rfloor = 2$，但 **36 寄存器仍导致每 Block 需 40,960 regs**，$\lfloor 65{,}536 / 40{,}960 \rfloor = \mathbf{1}$，瓶颈从线程转移为寄存器文件（占用率仅 $32/64 = 50\%$）！只有用 `__launch_bounds__(1024, 2)` 将每线程寄存器压至 $\le 32$（使每 Warp 降至 1024 regs、每 Block 32,768 regs）且不引发严重 Spilling，才能在 H100 上塞进 2 个 Block 达到 $100\%$ 占用率。

{% enddetails %}

{% details 自测题 2：如何在保证正确性的前提下消除 K-Loop 中的第二个 `__syncthreads()`？双缓冲（Double Buffering）的硬件代价是什么？ %}

**题目**：在标准单缓冲 `tiled_matmul_kernel` 中，每次 $K$-Tile 迭代都需要 2 次 `__syncthreads()`（1 次防 RAW，1 次防 WAR）。能否通过**双缓冲（Double Buffering / Ping-Pong Buffering）**将循环内的同步次数减半，甚至重叠访存与计算？请推导其机制与资源代价。

**解答**：

1. **为什么单缓冲必须有 Barrier 2**：因为迭代 $p+1$ 的全局加载直接覆写了迭代 $p$ 正在读取的同一片物理共享内存地址（WAR 冒险）。
2. **双缓冲消除 WAR 冒险**：在 Shared Memory 中分配两套互不重叠的缓冲区 `M_tile[2][T][T]` 与 `N_tile[2][T][T]`：
   - **Prologue（序言）**：进入主循环前，先异步加载第 0 块数据到 `buf = 0`，执行一次 `__syncthreads()`；
   - **主循环（迭代 $p$）**：
     - 在使用 `buf = p & 1` 进行乘加计算的同时（或之前），向**另一块缓冲区 `next = (p + 1) & 1`** 发射第 $p+1$ 块的异步加载（Ampere+ 支持硬件指令 `cp.async` 直接从 Global Memory 绕过寄存器写入 Shared Memory）；
     - 由于写的是 `next` 而读的是 `buf`，二者物理地址无交集，**WAR 冒险彻底消除**！
     - 在循环末尾仅需 **1 次屏障同步**（确保 `next` 缓冲区的加载全部完成且所有 Warp 已读完 `buf`，以便下下轮复用 `buf`）。
3. **硬件代价与权衡**：
   - **Shared Memory 容量翻倍**：从 $8T^2\text{ B}$ 增至 $16T^2\text{ B}$（若采用 $S$-stage 软件流水线则为 $8 S T^2\text{ B}$），在高 Tile 尺寸下可能压低 SM Occupancy；
   - **寄存器压力上升**：若不使用 `cp.async`，提前加载下一块数据需在寄存器中暂存预取值，增加寄存器消耗。

{% enddetails %}

{% details 自测题 3：理论推导证明 $T=16$ 将 HBM 流量降低了 16 倍，为何 Notebook 实测仅从 `934 µs` 提速至 `707 µs`（仅 1.32×）？ %}

**题目**：在 $1024 \times 1024$ FP32 矩阵乘法中，`tiled_matmul_kernel`（`T = 16`）理论上将逻辑 HBM 读取减少了 $16\times$，但 RTX 3090 实测耗时仅从 `934 µs` 降至 `707 µs`（算力仅 $\dfrac{2 \times 1024^3}{707 \times 10^{-6}} \approx 3.04\text{ TFLOP/s}$，不到峰值 $35.6\text{ TFLOP/s}$ 的 $8.5\%$）。请从硬件微架构层逐一拆解四大根本原因。

**深度硬件诊断**：

1. **朴素版 `simple_matmul_k` 并非真正完全命中 HBM —— 它受益于 L1/L2 硬件缓存**：
   $1024 \times 1024$ FP32 矩阵仅占 $4\text{ MB}$，两个输入矩阵合计 $8\text{ MB}$，而 RTX 3090 拥有 **6 MB 统一 L2 Cache** 以及每 SM 最高 128 KB 的 L1 Cache。同一 Warp 的 32 条线程（在 $16 \times 16$ 块中分属两行）访问 `m[r*k+i]` 时广播命中 L1，访问 `n[i*w+c]` 时连续 16 列自然合并且被相邻行块在 L2 中复用。因此朴素版实际已吃掉了大部分缓存红利，并非裸奔 $0.25\text{ FLOP/B}$。
2. **算术强度仍严重低于硬件拐点**：
   如第四节所证，$T = 16$ 的理论算术强度仅为 $I = 16 / 4 = 4.0\text{ FLOP/B}$，对应 RTX 3090 带宽屋顶上限是 $936 \times 4.0 = 3.74\text{ TFLOP/s}$。实测 **`3.04 TFLOP/s`** 实际上已经跑到了该分块算法带宽理论屋顶的 **$81\%$**！
3. **共享内存带宽成为新的内部瓶颈（SMEM-Bound）**：
   观察内层计算循环 `res += M_tile[ir][idx] * N_tile[idx][ic];`：每执行 **1 次 FMA（2 FLOPs）**，就要发射 **2 条 32-bit 共享内存加载指令（`LDS`，8 Bytes）**！单个 SM 的 Shared Memory 带宽约为 $32\text{ banks} \times 4\text{ B/cycle} = 128\text{ B/cycle}$，每周期最多支撑 $128 / 8 = 16$ 条线程完成 2 次 `LDS`，即最多喂饱 $16\text{ FMA/cycle}$——而单个 GA102 SM 拥有 **128 个 FP32 FMA 单元**！因此仅看 SMEM 到寄存器的搬运速率，就将单 SM 算力硬封顶在峰值的 $16 / 128 = 12.5\%$（约 $4.4\text{ TFLOP/s}$）以内！
4. **缺少线程粗化（Thread Coarsening / 2D Register Blocking）与外积复用**：
   要同时打破“HBM 算术强度天花板”和“SMEM `LDS` 带宽天花板”，必须在下一讲（Lecture 5）中把数据再往上提一级——进入**寄存器文件（Register File）**，让每条线程计算一个 $T_M \times T_N$（如 $8 \times 8$）的微块：每读入 $T_M$ 个 $M$ 元素与 $T_N$ 个 $N$ 元素（$4(T_M + T_N)$ B 的 `LDS`），即可执行 $T_M \cdot T_N$ 次 FMA（$2 T_M T_N$ FLOPs），将 SMEM 计算访存比从 $0.25$ 一举拉升至 $\dfrac{T_M T_N}{2(T_M + T_N)} = 2.0\text{ FLOP/B}_{\text{smem}}$，彻底释放 FP32 乃至 Tensor Core 的全部算力。

{% enddetails %}
