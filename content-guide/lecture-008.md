在编写自定义 CUDA 内核时，真正拉开“能跑通”与“逼近硬件 Roofline 峰值”之间 10×–50× 性能差距的，往往不是高深算法，而是对 GPU 微架构约束的系统性核查。Lecture 8 将 Mark Saroufim 的 **CUDA Performance Checklist** 浓缩为 **6 大可量化、可剖析、可闭环验证的硬件优化支柱**。本精学指南将逐一展开这 6 项检查清单的底层硬件推导公式、Nsight Compute（`ncu`）核心计数器判据、源码中的真实微架构陷阱，并提供交互式 SM 占用率计算器与定量演练题。

---

## 0. 全局视野：6 大优化支柱在 GPU 硬件栈中的定位与排查优先级

在面对一个跑满 GPU 但吞吐低迷的 CUDA 内核时，切忌盲目调参（例如一上来就盲目追求 100% Occupancy）。依据 **Roofline 模型** 与 `ncu` Speed-of-Light（SOL）报告，应按照从**访存子系统 → 同步与竞争 → 指令发射与延迟隐藏**的工程优先级逐项排障：

```text
[1] 检查 Memory Bound 还是 Compute Bound (ncu: sm__throughput vs dram__throughput)
 │
 ├──► 若为 Memory Bound (DRAM/L2 占比高，AI 低):
 │     ├─► 支柱 1: Memory Coalescing   ── 消除 32B Sector 带宽放大 (浪费 2x~8x 带宽)
 │     ├─► 支柱 2: Shared Memory Tiling ── 用片上复用把全局访存降维 (16x~32x 流量削减)
 │     └─► 支柱 6: Privatization        ── 用 SMEM 私有副本消除全局 L2 Atomic 串行化
 │
 └──► 若访存流量已逼近理论下界，或受限于延迟 / 指令吞吐:
       ├─► 支柱 3: Thread Coarsening    ── 分摊冗余 Halo/Tile 加载与调度开销，提升 ILP
       ├─► 支柱 4: Occupancy            ── 在 4 大 SM 资源上限与 Volkov ILP/TLP 间取最优解
       └─► 支柱 5: Warp Divergence      ── 消除长分支 SIMT Active Mask 串行化
```

<div class="callout" markdown="1">
**核心排障准则（Order of Operations）**：当一个内核存在非合并访存（每请求触发 16–32 个 32B Sector）或未做分块复用时，把 Occupancy 从 50% 调到 100% 几乎**零收益**——因为所有活跃 Warp 都会在同一个拥堵的 HBM/L2 队列前集体停顿（`stall_long_scoreboard`）。先压降无效字节流量，再谈延迟隐藏。
</div>

---

## 1. 支柱一：全局内存合并访问（Memory Coalescing）

### 1.1 32B Sector 事务模型与带宽放大公式

现代 NVIDIA GPU（Volta / Ampere / Hopper / Blackwell）的 L1/L2 缓存行大小为 **128 字节**，但全局内存事务的最小传输粒度为 **32 字节扇区（Sector）**（即 $1\text{ Cache Line} = 4\times 32\text{B Sectors}$）。

当一个 Warp（32 个线程）发射一条 4 字节（FP32 / INT32）加载指令 `LDG.E` 时，有效负载恰好为 $32 \times 4\text{ B} = 128\text{ B}$。假设基地址 128B 对齐，按步长（Stride）$s$ 访问 `in[tid * s]` 时，LSU 地址合并器生成的 32B 扇区事务数 $N_{\text{sec}}(s)$ 为：

$$N_{\text{sec}}(s) = \begin{cases} 4s, & s \in \{1, 2, 4\} \\ \min\!\left(32,\; \lceil 32s / 8 \rceil\right), & \text{一般整数步长 } s \text{（无模回绕）} \end{cases}$$

更直观地，一个 32B Sector 恰好容纳 **8 个连续的 FP32 元素**。因此：
- **$s = 1$（连续合并访问，`copyDataCoalesced`）**：32 个线程覆盖 128B，命中 **4 个 Sector**，有效带宽利用率 $\eta = \frac{128}{4 \times 32} = 100\%$。
- **$s = 2$（`coalesce.cu` 中的 `copyDataNonCoalesced`）**：32 个线程覆盖 256B（每 32B Sector 中只取 4 个偶数位 `float`），命中 **8 个 Sector**，有效带宽利用率 $\eta = \frac{128}{8 \times 32} = 50\%$，HBM 流量翻倍！
- **$s \ge 8$（如大跨度列遍历或宽结构体 AoS 访问）**：任意相邻两个线程地址间距 $\ge 32\text{ B}$，32 个线程全部落入互不相同的 32B Sector，触发 **32 个 Sector 事务**（传输 $1024\text{ B}$ 仅用 $128\text{ B}$），有效带宽利用率跌至 **12.5%（8× 带宽浪费）**。

### 1.2 AoS vs SoA 与 Row-Major vs Col-Major 的工程选择

| 数据布局 / 遍历方式 | 线程 `tid` 访问地址 | 相邻线程步长（FP32 计） | 每 Warp 32B Sector 数 | 有效带宽利用率 |
| --- | --- | --- | --- | --- |
| **SoA（Structure of Arrays）** | `pos.x[tid]` | $s = 1$（4 B） | **4 Sectors** | **100%** |
| **AoS（4-float 结构体）** | `particles[tid].x` | $s = 4$（16 B） | **16 Sectors** | **25%** |
| **AoS（8-float 结构体）** | `records[tid].field0` | $s = 8$（32 B） | **32 Sectors** | **12.5%** |
| **Row-Major 行遍历（沿列 `tx`）** | `A[row * N + tx]` | $s = 1$（4 B） | **4 Sectors** | **100%** |
| **Row-Major 列遍历（沿行 `tx`）** | `A[tx * N + col]` | $s = N$（$4N$ B） | **32 Sectors**（$N \ge 8$） | **12.5%** |

> **关键 `ncu` 诊断指标**：
> - `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`（全局加载总扇区数）
> - `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`（全局加载总 Warp 请求数）
> - **核心比率**：$\text{Sectors / Request} = \frac{\text{sectors}}{\text{requests}}$。对 FP32 理想值为 **4.0**（FP16 为 **2.0**，INT8 为 **1.0**，FP64 为 **8.0**）。若测得 FP32 核函数的该比值显著高于 `4.0`，立即检查步长、结构体布局或基地址未对齐。

---

## 2. 支柱二：共享内存分块（Shared Memory Tiling）与 Bank 冲突代数

### 2.1 算术强度（Arithmetic Intensity）的定量跃升

对于 $N \times N$ 的 FP32 矩阵乘法 $C = A B$（总计算量 $2N^3$ FLOPs）：

1. **朴素版本 `matrixMulSimple`**：
   - 每个输出元素读取 $N$ 个 `A` 元素和 $N$ 个 `B` 元素，全矩阵共读取 $2N^3$ 个 `float`（$8N^3$ 字节，忽略极小的 $4N^2$ 写回流量）。
   - 全局内存算术强度：
     $$\text{AI}_{\text{naive}} = \frac{2N^3\text{ FLOPs}}{8N^3\text{ Bytes}} = 0.25\text{ FLOP/Byte}$$
   - 在 H100 SXM5（FP32 峰值约 $67\text{ TFLOP/s}$，HBM3 带宽约 $3.35\text{ TB/s}$，脊点 Ridge Point 约 $20\text{ FLOP/Byte}$）上，朴素 GEMM 的算术强度连脊点的 $1/80$ 都不到，性能上限被 HBM 死死卡在 $3.35 \times 0.25 \approx 0.84\text{ TFLOP/s}$！

2. **分块版本 `matrixMulTiled`（分块大小 $T \times T$）**：
   - 每个线程块负责 $T \times T$ 个输出元素，执行 $2 T^2 N$ 次浮点运算。
   - 外层循环共 $N / T$ 步，每步将 $T^2$ 个 `A` 元素与 $T^2$ 个 `B` 元素加载入 SMEM，每块总全局内存读取量为 $\frac{N}{T} \cdot 2 T^2 \cdot 4\text{ B} = 8 N T\text{ Bytes}$。
   - 分块后的算术强度：
     $$\text{AI}_{\text{tiled}} = \frac{2 T^2 N}{8 N T} = \frac{T}{4}\text{ FLOP/Byte}$$
   - 当 $T = 16$（`tiling.cu`）时，$\text{AI} = 4.0\text{ FLOP/Byte}$（全局内存流量缩减 **16×**）；当 $T = 32$ 时，$\text{AI} = 8.0\text{ FLOP/Byte}$（流量缩减 **32×**）。要进一步突破至脊点以上，则需结合 **支柱 3（线程粗化 / 寄存器分块 Register Tiling）** 让单线程计算 $r_M \times r_N$ 输出子块，将 SMEM 访存也再压缩一个量级。

### 2.2 Shared Memory Bank 冲突的精确数论公式

GPU 片上 Shared Memory 被划分为 **32 个等宽的存储体（Banks）**，每个 Bank 宽度为 **4 字节（32-bit word）**。字节地址 `addr`（或 32 位字索引 `w = addr / 4`）映射到的 Bank 编号为：

$$\text{Bank}(w) = w \bmod 32$$

当同一个 Warp 内的 32 个线程同时按字步长 $s$ 访问 Shared Memory（第 $t$ 个线程访问 `smem[base + t * s]`）时：
- 所有线程落入的**不同 Bank 数量**为 $\frac{32}{\gcd(s, 32)}$；
- 落入同一 Bank 的不同地址必须串行服务，因此产生的 **Bank 冲突路数（Serialization Factor）** 精确等于：

$$\text{Bank Conflict Way} = \gcd(s, 32)$$

| 访存步长 $s$（32-bit word） | $\gcd(s, 32)$ | 硬件行为 | 吞吐效率 |
| --- | --- | --- | --- |
| $s = 1$（或任意奇数 $s = 2k+1$） | **1** | 32 个线程命中 32 个不同 Bank，单周期并发完成（无冲突） | **100%** |
| $s = 0$（所有线程读**同一地址**） | 特例（广播） | 硬件 Broadcast 机制，单周期广播给全部线程（无冲突） | **100%** |
| $s = 2$（如 `TILE_WIDTH = 16` 或 `float2` 错位） | **2** | 2-way Bank Conflict，吞吐减半 | **50%** |
| $s = 16$（如 `TILE_WIDTH = 16` 列读） | **16** | 16-way Bank Conflict（仅用 2 个 Bank） | **6.25%** |
| $s = 32$（如 `float smem[32][32]` 按列访问） | **32** | 32-way Bank Conflict，全部串行至 Bank 0 | **3.125%** |

**经典消除手段**：
1. **+1 列填充（Padding）**：将 `__shared__ float tile[32][32]` 改为 `__shared__ float tile[32][33]`，列步长变为 $s = 33$，$\gcd(33, 32) = 1$，彻底零冲突（代价是额外 ~3% SMEM 容量且可能破坏 16B 向量化对齐）。
2. **XOR Swizzling（现代 CUTLASS / FlashAttention 标配）**：保持行宽为 2 的幂（兼容 `cp.async` / TMA 16B 对齐），但写入与读取逻辑坐标 `(row, col)` 时映射到物理列 `col ^ row`（或按 16B 块异或），在零额外空间开销下保证按行、按列访问均满足无 Bank 冲突。

> **关键 `ncu` 诊断指标**：`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` 与 `..._op_st.sum`（理想值为 `0`）。

---

## 3. 支柱三：线程粗化（Thread Coarsening）——冗余分摊与寄存器权衡

### 3.1 线程粗化真正节省的是什么？

对于纯逐元素算子（如 `VecAdd`），元素间不存在任何数据共享，盲目粗化不仅没有数据复用红利，还可能降低并发度。线程粗化（粗化因子 $c$）在以下三类场景中才能释放巨大收益：

1. **分摊共享分块加载（GEMM / Attention 寄存器分块）**：若一个线程沿 $N$ 维粗化 $c$ 倍，计算 $C[\text{row}, \text{col}], C[\text{row}, \text{col}+T], \dots, C[\text{row}, \text{col}+(c-1)T]$，则加载进寄存器的一次 `As[ty][k]` 可以与 $c$ 个不同的 `Bs` 元素相乘，使 `As` 的 SMEM 带宽需求降低 $c$ 倍，同时在每个循环体内提供 $c$ 条相互独立的 FMA 指令（大幅提升 ILP）。
2. **分摊 Halo 光环加载（Stencil / 卷积）**：半径为 $R$ 的 1D Stencil 若每块处理 $B$ 个元素，Halo 冗余加载比例为 $\frac{2R}{B}$；将线程块粗化 $c$ 倍后冗余降至 $\frac{2R}{c B}$。
3. **分摊 Prologue / Epilogue 与原子提交开销（直方图 / 归约）**：每个 Block 都需要执行一次 `private_hist` 清零、两次 `__syncthreads()` 和一次全局 `atomicAdd` 提交；将 Grid 尺寸缩减 $c$ 倍后，全网格全局原子提交总量同步缩减 $c$ 倍！

### 3.2 剖析 `coarsening.cu` 中的经典工程陷阱

观察上游源码 `coarsening.cu` 第 16–23 行：

```cpp
__global__ void VecAddCoarsened(float* A, float* B, float* C) {
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i < N)     C[i]     = A[i]     + B[i];
    if (i + 1 < N) C[i + 1] = A[i + 1] + B[i + 1];
}
```

如果把 `N` 放大到 $2^{24}$ 并直接用 `ncu` 剖析该写法，会发现一个极易踩中的反模式（Anti-pattern）：
- **陷阱**：线程 `0, 1, 2, ...` 在执行第 20 行 `A[i]` 时，访问地址分别是 `A[0], A[2], A[4], ...`（**步长为 2 的非合并访问**！），紧接着执行第 22 行 `A[i+1]` 访问 `A[1], A[3], A[5], ...`（再次步长为 2）。尽管 L1 缓存可能命中第二次加载，但在 L1 压力大或未合并为 `LDG.E.64` 时，第一条指令就会触发 8 个 Sector（而非 4 个）。
- **正确做法 1（Warp-Strided / Grid-Strided 粗化）**：让相邻线程在每一步始终保持步长为 1 的连续访问：

```cpp
int stride = gridDim.x * blockDim.x;
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
    C[i] = A[i] + B[i];
}
```

- **正确做法 2（显式向量化 `float4` 粗化）**：每线程用单条 128-bit 指令 `LDG.E.128` 读取 4 个连续 `float`（1 个 Warp 单条指令直接搬运 $32 \times 16 = 512\text{ B} = 16$ 个连续 Sector），同时降低指令发射条数（Instruction Fetch/Issue 压力降为 $1/4$）。

### 3.3 粗化因子 $c$ 的倒 U 型权衡曲线

粗化并非越大越好，随着 $c$ 增大：
- **正向收益**：冗余访存减少、指令级并行度（ILP）提高、Block 调度与同步次数减少；
- **负向代价**：
  1. **并行度枯竭（Under-saturation / Wave Quantization）**：若粗化后总 Block 数 $B_{\text{grid}} < N_{\text{SM}} \times B_{\text{active}}$，部分 SM 直接空转；即使略超整数波次（Wave），也会出现“尾部效应（Tail Effect）”。
  2. **寄存器压力陡增**：粗化保存更多中间累加器 $\implies$ 每线程寄存器 $r(c)$ 上升 $\implies$ 跌落 SM 占用率悬崖，甚至超过 255 寄存器上限触发 **Register Spilling（溢出至慢速 Local Memory / L1 / HBM）**。

---

## 4. 支柱四：SM 占用率（Occupancy）、四大硬件上限与 Volkov ILP/TLP 原理

### 4.1 决定 SM 驻留 Block 数的四大硬约束方程

单个 SM 上可并发驻留的活跃 Block 数 $B_{\text{active}}$ 由 4 个硬件天花板的**最小值**决定：

$$B_{\text{active}} = \min\!\left(\left\lfloor\frac{T_{\max}}{T_b}\right\rfloor,\; B_{\max},\; \left\lfloor\frac{R_{\text{SM}}}{R_{\text{block}}(T_b, r)}\right\rfloor,\; \left\lfloor\frac{S_{\text{SM}}}{S_b}\right\rfloor\right)$$

其中，以 **NVIDIA H100 (sm_90)** 为例：
- $T_{\max} = 2048$ 线程（$W_{\max} = 64$ Warps）；
- $B_{\max} = 32$ Blocks / SM；
- $R_{\text{SM}} = 65{,}536$ 个 32 位寄存器（单线程硬上限 255 regs）；
- $S_{\text{SM}} = 228\text{ KiB}$ 最大可配置共享内存（A100 为 $164\text{ KiB}$）。

硬件按 **Warp 分配粒度（256 regs/warp）** 向上对齐每 Warp 的寄存器消耗，因此每 Block 实际占用的寄存器为：

$$R_{\text{block}}(T_b, r) = \left\lceil\frac{T_b}{32}\right\rceil \times \left\lceil\frac{32 \cdot r}{256}\right\rceil \times 256$$

活跃 Warp 数与理论占用率则为：

$$W_{\text{active}} = B_{\text{active}} \cdot \left\lceil\frac{T_b}{32}\right\rceil, \qquad \text{Occupancy} = \frac{W_{\text{active}}}{W_{\max}}$$

拖动下方交互式计算器的三个滑块（每 Block 线程数、每线程寄存器数、每 Block 共享内存），直接观察 H100 SM 的 4 项天花板如何触发**占用率悬崖（Occupancy Cliff）**：

<div data-widget="gm-occupancy"></div>

> **交互实验建议**：将“每 Block 线程数”设为 `256`、“共享内存”设为 `0 KiB”，然后把“每线程寄存器数”从 `32` 逐步拖到 `40`、`64`、`72`、`128`，观察活跃 Block 数如何呈阶梯状暴跌（从 `8 → 6 → 4 → 3 → 2`）；再把共享内存拖到 `120 KiB`，体验 SMEM 如何瞬间取代寄存器成为唯一瓶颈。

### 4.2 为什么 100% Occupancy 往往不是最优解？（Volkov ILP vs TLP 定理）

初学者最常见的误区是把 `cudaOccupancyMaxPotentialBlockSize` 给出的 100% Occupancy 当作最终目标。根据 **利特尔法则（Little's Law）**，要打满流水线吞吐 $X$，只需让在途独立操作数（Concurrency）满足：

$$\text{In-flight Ops} = \text{TLP（活跃 Warp 数）} \times \text{ILP（每 Warp 独立在途指令数）} \ge \text{Latency} \times \text{Throughput}$$

Vasily Volkov 在 GTC 经典报告 *Better Performance at Lower Occupancy* 中通过严格的微架构实验证明了 **ILP vs TLP 权衡定理**：
- **高 TLP / 低寄存器策略（100% Occupancy, $\le 32$ regs/thread）**：单线程可用寄存器太少，无法在寄存器中缓存 $4\times 4$ 或 $8\times 8$ 输出累加块，被迫频繁读写 Shared Memory 或 Global Memory；虽然活跃 Warp 很多，但总访存指令数居高不下。
- **高 ILP / 适中占用率策略（25%–50% Occupancy, 128–255 regs/thread）**：减少驻留 Warp 数量，把 65,536 个寄存器集中分配给更少的活跃线程。每个线程用寄存器同时持有多组独立的乘加累加器（高 ILP），既大幅压缩了 SMEM/GMEM 访问量，又仅凭少量活跃 Warp 叠加高 ILP 就足以完全掩盖 4–6 周期的 FMA 流水线延迟与异步搬运延迟！

因此，生产级 cuBLAS / CUTLASS / FlashAttention 内核的典型实测占用率往往在 **25%–50%** 之间，却能跑出超过 90% 的硬件峰值算力；相反，像 `copyDataCoalesced` 这种几乎无数据复用、ILP 极低、受限于 HBM 延迟的纯访存内核，才确实需要较高的占用率（通常 $\ge 50\%$–$75\%$）来喂饱内存控制器。

<div class="callout" markdown="1">
**警惕 `ncu` 的 Occupancy 警告**：当 `ncu` 报告 `Theoretical Occupancy = 25%` 或 `33%` 时，切勿反射性地加 `__launch_bounds__` 强行压低寄存器数。如果强行限制寄存器导致编译器生成 `LDL` / `STL` 指令（`ncu` 中 `lmem` 本地内存流量非零，即 **Register Spilling**），性能往往会断崖式崩塌。正确的判据是看 **Stall Reasons**：只有当 `smsp__warp_issue_stalled_long_scoreboard_per_warp_active` 居高不下、且计算与带宽均远未打满时，提升 Occupancy 才有价值。
</div>

---

## 5. 支柱五：控制流分歧（Control / Warp Divergence）与 SIMT 谓词化机制

### 5.1 SIMT 活动掩码串行化模型

在 SIMT 架构中，一个 Warp 的 32 条线程（Lanes）共享同一条指令发射通道。若一个 `if / else` 分支导致 Warp 内有 $n_1$ 个线程走 `then` 路径（耗时 $L_1$ 周期）、$n_2 = 32 - n_1$ 个线程走 `else` 路径（耗时 $L_2$ 周期），硬件必须按 **Active Mask** 分两次执行两条路径，因此：

$$T_{\text{warp}} = L_1 + L_2, \qquad \text{有效 Lane 利用率} = \frac{n_1 L_1 + n_2 L_2}{32 (L_1 + L_2)}$$

当 $n_1 = n_2 = 16$ 且 $L_1 = L_2$（如奇偶交替分支）时，Warp 的有效算力直接腰斩至 **50%**；若是 $k$ 路均衡 `switch` 分支，有效利用率将骤降至 $1/k$。

> **Volta+ 独立线程调度（ITS）说明**：自 Volta 架构起，每个线程拥有独立的 PC 与调用栈，支持跨分支细粒度同步与前向进度保证（不再强制隐式在最近的后支配点重新收敛），但**单周期每 Warp 仍只能发射一条指令**——因此分支分歧导致的指令发射串行化开销依然存在，编译器通过 `BSSY`（设置收敛屏障）与 `BSYNC`（显式重收敛）指令管理分歧路径。

### 5.2 谓词化（Predication） vs 真实控制流分歧（Branch Divergence）

剖析 `divergence.cu` 时必须区分两个经常被混淆的底层 SASS 机制：

1. **短分支 → 编译器自动谓词化（If-Conversion / Predication）**：
   对于 `divergence.cu` 中极短的 `if/else`（分支体内各只有 1 条指令），`nvcc -O3` 通常**不会**生成跳转指令 `BRA`，而是生成谓词寄存器比较 `ISETP` 配合带谓词前缀的指令或条件选择 `SEL`：

```text
ISETP.EQ.AND P0, PT, R_mod, RZ, PT    ; P0 = (data[idx] % 2 == 0)
@P0  IMAD.SHL.U32 R_res, R_val, 2, RZ ; 若 P0 为真，写入 val * 2
@!P0 IADD3        R_res, R_val, 1, RZ ; 若 P0 为假，写入 val + 1
```

   此时两条指令都被发射（不会发生分支跳转冲刷），但仍需占据 2 条指令发射槽；而无分支算术版 `isEven * (val * 2) + (!isEven) * (val + 1)` 反而引入了额外乘法与加法指令。**结论**：对极短分支，直接写干净的 `?:` 三元表达式或 `if/else` 让编译器生成 `SEL` 往往比手动构造乘法掩码更高效。
2. **长分支 / 含循环或访存的分支 → 真实 `BRA` 跳转分歧**：
   当 `then` 与 `else` 各自包含数十条指令、复杂数学函数或条件访存时，编译器无法使用谓词化，必须发射 `BRA`。此时如果 Warp 内线程路径不一致，性能就会遭受真实的 $L_1 + L_2$ 串行惩罚。此时真正的治本方案是**数据重排 / 排序分桶（Data Reordering / Warp-Uniform Partitioning）**，让同一 Warp 的 32 个线程全走同一分支（例如在稀疏矩阵或变长序列推理中按长度排序后再打包成 Batch）。

> **关键 `ncu` 诊断指标**：
> - `smsp__thread_inst_executed_per_inst_executed.ratio`：每条发射指令平均激活的活跃线程数（**满分 32.0**；若测得 `16.0`，说明平均每条指令有一半 Lane 被掩码屏蔽）。
> - `smsp__sass_average_branch_targets_threads_uniform.pct`：一致性分支比例（**理想值 100%**；数值越低说明真实分支分歧越严重）。

---

## 6. 支柱六：私有化（Privatization）——消除全局 L2 原子竞争

### 6.1 从 $O(N)$ 全局串行竞争坍缩到 $O(B \cdot K)$ 块级提交

在直方图统计（`upstream/lecture_008/privatization`）中，设输入数组长度为 $N$，直方图桶数为 $K$（`hist_size`），启动的线程块数为 $B$：

- **朴素实现 `histogram_update_naive`**：
  所有 $N$ 个线程直接对全局显存数组 `hist[]` 执行 `atomicAdd`。GPU 的全局原子操作在 **L2 Cache 分区（L2 Slice）的原子单元**上串行执行（Read-Modify-Write）。当输入数据存在热点（Skewed Distribution，例如大面积纯色像素或集中在少数 Token ID）时，全芯片上百个 SM、数万个并发线程同时轰击同一个 L2 缓存行，导致流水线完全锁死在单 L2 分区的 RMW 串行延迟上，有效吞吐可能暴跌 **100× 以上**。
- **共享内存私有化 `histogram_update_privatized`**：
  每个线程块在各自 SM 的片上共享内存中开辟一份独立的私有副本 `private_hist[K]`：
  1. **阶段一（Zero-Init）**：块内线程并行清零 `private_hist[0..K-1]`，共 $K$ 次 SMEM 写，随后 `__syncthreads()`。
  2. **阶段二（SMEM 私有累加）**：所有 $N$ 次元素统计都在各 SM 局部的 Shared Memory 原子单元中完成。不同 SM 之间**零竞争**，且 SMEM 原子延迟远低于 L2 全局原子。
  3. **阶段三（Block-Level Commit）**：第二次 `__syncthreads()` 后，每个 Block 仅需向全局 `hist[]` 提交 $K$ 次 `atomicAdd`（若过滤 `if (private_hist[i] > 0)` 则更少）。

全局原子操作总次数的压缩比精确为：

$$\text{Global Atomic Reduction Ratio} = \frac{N}{B \cdot K}$$

### 6.2 硬件数据流对比图：Naive 全局 L2 原子竞争 vs SMEM 私有化聚合

```text
  [方案 A：Naive 全局原子操作 — O(N) 跨 SM 集中撞击同一 L2 分区]

  SM 0 (Warps) ──┐
  SM 1 (Warps) ──┼──► 全部 N 次 global atomicAdd ──► ┌───────────────────────────┐
  SM 2 (Warps) ──┤      (热点 Bin 严重排队串行)        │ L2 Cache Slice (hist[k])  │
  ...            │                                   │ 单行 RMW 锁死 · 高延迟瓶颈 │
  SM 131       ──┘                                   └───────────────────────────┘


  [方案 B：SMEM 私有化 — SM 内独立并行累加 + O(B·K) 块级低频提交]

  SM 0: [Block 0] ──► atomicAdd ──► [SMEM private_hist_0[K]] ──┐
  SM 1: [Block 1] ──► atomicAdd ──► [SMEM private_hist_1[K]] ──┼──► 仅 B·K 次 global atomicAdd
  SM 2: [Block 2] ──► atomicAdd ──► [SMEM private_hist_2[K]] ──┤       ┌──────────────────────┐
  ...               (零跨 SM 竞争，片上高并发)                   ├───►   │ L2 / HBM hist[0..K-1]│
  SM 131:[Block B]──► atomicAdd ──► [SMEM private_hist_B[K]] ──┘       └──────────────────────┘
```

### 6.3 私有化与线程粗化的“乘数协同”及边界条件

注意公式 $\frac{N}{B \cdot K}$ 中的分母 $B$（启动的 Block 数）：
- 如果按朴素映射 $B = \lceil N / T_b \rceil$（如 $T_b = 256, K = 256$），则 $B \cdot K = \frac{N}{256} \times 256 = N$！此时**如果不结合线程粗化（Grid-Stride Loop），每个 Block 处理的数据量太少，全局原子提交次数 $B \cdot K$ 竟然没有减少**！
- 一旦结合 **Grid-Stride 线程粗化**，将网格固定为 $B = 2 \times N_{\text{SM}}$（如 H100 上 $B = 2 \times 132 = 264$ 个持久化 Block），则对于 $N = 2^{24} \approx 1.68\times 10^7$、$K = 256$：
  $$B \cdot K = 264 \times 256 = 67{,}584 \implies \text{全局原子流量锐减 } \frac{16{,}777{,}216}{67{,}584} \approx \mathbf{248\times}\text{！}$$
- **极致热点与大容量边界处理**：
  - **块内超级热点（Intra-Block SMEM Contention）**：如果同一个 Block 内所有线程都撞向同一个 `private_hist[0]`，SMEM 内部同样会发生原子冲突。高阶优化（CUB `DeviceHistogram` 策略）是在 SMEM 中为每个 Warp 甚至多个副本分配 $R$ 份 `private_hist`（按 `threadIdx.x % R` 分散写入），最后块内归约合并。
  - **大桶数 $K$ 溢出 SMEM**：当 $4K > S_{\text{SM}}$（如 $K = 10^6$）时，无法在 SMEM 放下整个私有副本，此时需退化为 **L2 驻留分块 / 多遍范围切分（Multi-Pass Bin Partitioning）** 或 **基数排序 + 游程编码（Radix Sort + Run-Length Encode）**。

---

## 7. 六大优化支柱 `ncu` 性能诊断矩阵总表

下表将本讲 6 个优化支柱浓缩为一份可直接贴在工位旁对照 `ncu` 报告排查的**定量诊断手册**：

| 优化支柱 | 核心硬件瓶颈 | 关键 `ncu` 性能计数器（Metric） | 健康目标 vs 异常告警信号 | 工程修复策略 |
| --- | --- | --- | --- | --- |
| **1. Memory Coalescing** | 跨步/非对齐访问引发 32B Sector 带宽浪费 | `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` / `..._requests_..._ld.sum` | **健康**：FP32 接近 `4.0`（FP16 接近 `2.0`）<br>**异常**：`8.0`–`32.0`（50%–87.5% 带宽浪费） | AoS 转 SoA；沿最内层连续维映射 `threadIdx.x`；使用 `float4` 对齐向量化；借 SMEM 转置后再写回 |
| **2. Shared Memory Tiling** | 低算术强度（反复从 HBM 读取相同数据）与 SMEM Bank 冲突 | `dram__bytes_read.sum`（对比理论下界）<br>`l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` | **健康**：全局读流量降至 $O(1/T)$；Bank Conflict 为 `0`<br>**异常**：DRAM 带宽打满而 Compute SOL < 10%；大量 Bank 冲突 | 引入 $T \times T$ SMEM 分块与双 `__syncthreads()`；对列访问添加 `+1` Padding 或 XOR Swizzle |
| **3. Thread Coarsening** | 冗余 Halo/Tile 加载、指令发射饱和、ILP 不足或过度粗化导致寄存器溢出 | `smsp__inst_executed.sum`<br>`l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum`（Spilling） | **健康**：Local Memory 流量为 `0`；总发射指令数与全局读下降<br>**异常**：`local_op_ld/st > 0` 或活跃 SM 未填满 | 采用 Grid-Stride / Warp-Strided 或 2D 寄存器分块粗化；严禁 `i = tid * c` 破坏合并性；调优粗化因子 $c$ 避开 Spilling |
| **4. Occupancy** | 活跃 Warp 不足无法隐藏访存延迟，或触发 4 大 SM 资源悬崖 | `sm__warps_active.avg.pct_of_peak_sustained_active`<br>`launch__occupancy_limit_{registers,shared_mem,blocks}` | **健康**：访存密集型 $\ge 50\%$；计算/寄存器分块型 `25%–50%` 且算力逼近峰值<br>**异常**：`stall_long_scoreboard` 极高且带宽/算力双低 | 借助 `cudaOccupancyMaxPotentialBlockSize` 探测；调整 `blockSize` 为 128/256/512；必要时用 `__launch_bounds__` 避免仅超 1–2 个寄存器跌落悬崖 |
| **5. Control / Warp Divergence** | Warp 内长分支引发 SIMT 活动掩码串行执行 | `smsp__thread_inst_executed_per_inst_executed.ratio`<br>`smsp__sass_average_branch_targets_threads_uniform.pct` | **健康**：平均活跃线程接近 `32.0`；一致分支接近 `100%`<br>**异常**：比值接近 `16.0` 或更低，且 `branch_uniform` 低 | 短分支依赖编译器谓词化/三元 `SEL`；长分支按路径重排数据使分支在 Warp 边界对齐 |
| **6. Privatization** | 全芯片线程高并发 `atomicAdd` 撞击热点全局 L2 缓存行 | `l1tex__t_sectors_pipe_lsu_mem_global_op_atom.sum`<br>`lts__t_sectors_op_atom.sum` / `stall_mio_throttle` | **健康**：全局原子次数由 $O(N)$ 坍缩至 $O(B \cdot K)$<br>**异常**：L2 原子队列长时间停顿，耗时随数据偏斜度剧增 | 开辟每块独立 `extern __shared__` 私有副本 + Grid-Stride 粗化限制 $B$；热点极端时在 SMEM 内做多副本分散 |

---

## 8. 深度推导与工程自测题

{% details 练习 1：Memory Coalescing 扇区放大定量计算（`coalesce.cu` 与 AoS vs SoA） %}
**题目**：
在 `coalesce.cu` 中，`n = 1 << 24`（$16{,}777{,}216$ 个 FP32 元素，基地址 128B 对齐），`blockSize = 128`。请计算：
1. `copyDataCoalesced` 与 `copyDataNonCoalesced` 在全局加载指令上的理论 `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum` 与 `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` 分别是多少？
2. 若将一个粒子结构体定义为 `struct Particle { float x, y, z, w, vx, vy, vz, vw; };`（32 字节），内核仅读取 `p[idx].x`，则每 Warp 请求触发多少个 32B Sector？有效带宽利用率是多少？将其重构为 SoA 后，HBM 读取流量下降几倍？

**完整推导与解答**：
1. **Warp 总请求数**：总线程数为 $2^{24}$，每 Warp 32 线程，共发射全局加载 Warp 请求数：
   $$N_{\text{req}} = \frac{2^{24}}{32} = 2^{19} = 524{,}288\text{ requests}$$
   - **`copyDataCoalesced`（步长 $s=1$）**：每个 Warp 连续读取 $32 \times 4 = 128\text{ B} = 4$ 个 32B Sector，故总扇区数：
     $$N_{\text{sec, coalesced}} = 4 \times 2^{19} = 2^{21} = 2{,}097{,}152\text{ sectors}\quad(\text{Sectors/Req} = 4.0,\;\text{总计 } 64\text{ MiB})$$
   - **`copyDataNonCoalesced`（步长 $s=2$）**：每个 Warp 读取下标跨度 64 个 `float`（$256\text{ B}$），跨越 8 个 32B Sector，故总扇区数：
     $$N_{\text{sec, non-coalesced}} = 8 \times 2^{19} = 2^{22} = 4{,}194{,}304\text{ sectors}\quad(\text{Sectors/Req} = 8.0,\;\text{总计 } 128\text{ MiB})$$
   注：虽然当 `index >= n/2` 时 `(index * 2) % n` 回绕到数组前半部分可能获得部分 L2 命中，但 L1/TEX 侧测得的全局加载 Sector 请求数依然严格翻倍（`8.0 sectors/request`）。

2. **AoS（32B 结构体） vs SoA**：
   - `sizeof(Particle) = 32 B`，因此相邻线程 `tid` 与 `tid + 1` 读取的 `p[tid].x` 与 `p[tid+1].x` 地址正好相隔 32 字节（步长 $s = 8$ 个 `float`）。
   - 一个 Warp 的 32 个线程恰好分别落入 **32 个互不相同的 32B Sector**，每次请求向内存子系统传输 $32 \times 32 = 1024\text{ B}$，而实际有用的 `x` 仅占 $32 \times 4 = 128\text{ B}$：
     $$\eta_{\text{AoS}} = \frac{128}{1024} = \mathbf{12.5\%}$$
   - 重构为 SoA（独立数组 `float *x, *y, ...`）后，每 Warp 仅需 **4 个 32B Sector**（$\eta_{\text{SoA}} = 100\%$），HBM 读取流量精确下降 **$8\times$**。
{% enddetails %}

{% details 练习 2：H100 SM 占用率悬崖与寄存器分配粒度计算 %}
**题目**：
在 NVIDIA H100 SM（最大 64 Warps / 2048 线程，32 Blocks，65,536 个 32 位寄存器，228 KiB SMEM；寄存器按每 Warp **256 寄存器**的粒度向上对齐）上运行一个 `blockDim.x = 256`（8 Warps/Block）、使用 `16 KiB` 共享内存的内核：
1. 当每线程寄存器数 $r = 64$ 时，每 SM 活跃 Block 数与理论占用率是多少？
2. 当你在内核中多加了几个临时变量，使 $r$ 从 `64` 涨到 `68` 时，每 SM 活跃 Block 数与理论占用率会跌至多少？为什么仅多 4 个寄存器会导致如此剧烈的跳变？
3. 结合 Volkov 的 ILP/TLP 原则，分析在什么情况下 $r = 72$ 的低占用率内核反而会比强行用 `--maxrregcount=32` 压到 100% 占用率的版本更快？

**完整推导与解答**：
1. **$r = 64$ 时的计算**：
   - 每 Warp 需求寄存器：$32 \times 64 = 2048$（恰为 256 的整数倍，对齐后仍为 `2048`）。
   - 每 Block 需求寄存器：$8 \times 2048 = 16{,}384$。
   - 四个硬件天花板：
     - 线程上限：$\lfloor 2048 / 256 \rfloor = 8$ Blocks
     - Block 上限：$32$ Blocks
     - 寄存器上限：$\lfloor 65536 / 16384 \rfloor = \mathbf{4}$ Blocks
     - SMEM 上限：$\lfloor 228 / 16 \rfloor = 14$ Blocks
   - 最终 $B_{\text{active}} = \min(8, 32, 4, 14) = 4$ Blocks，活跃 Warp 数 $= 4 \times 8 = 32$ Warps，理论占用率 $= 32 / 64 = \mathbf{50.0\%}$。

2. **$r = 68$ 时的占用率悬崖（Occupancy Cliff）**：
   - 每 Warp 原始需求：$32 \times 68 = 2176$。
   - 按 256 粒度向上对齐：$\lceil 2176 / 256 \rceil \times 256 = 9 \times 256 = \mathbf{2304}$ regs/warp（相当于等效每线程占用 72 个寄存器！）。
   - 每 Block 消耗寄存器：$8 \times 2304 = 18{,}432$。
   - 寄存器上限骤降为：$\lfloor 65536 / 18432 \rfloor = \mathbf{3}$ Blocks。
   - 活跃 Warp 数降至 $3 \times 8 = 24$ Warps，理论占用率从 `50.0%` 瞬间跌至 $24 / 64 = \mathbf{37.5\%}$（损失了整整 25% 的并发 Warp 容量！）。

3. **为何 $r = 72$（37.5% Occupancy）可能击败 `--maxrregcount=32`（100% Occupancy）**：
   - 若该内核是一个计算密集型或高复用分块算子（如 $4\times 4$ 寄存器分块 GEMM），72 个寄存器可以让 16 个输出累加器及输入片段全部常驻寄存器文件，消除额外 SMEM 加载，同时在每个循环步提供 16 条独立 FMA（极高 ILP），仅需 24 个活跃 Warp（每 Warp Scheduler 6 个 Warp）即可完全掩盖 4 周期 FMA 延迟。
   - 反之，若强行通过 `--maxrregcount=32` 压低至 32 regs/thread 以换取 100% Occupancy，超出 32 个寄存器的活跃变量将被编译器**溢出（Spill）到 Local Memory**，在最内层循环中插入大量 `LDL`/`STL` 指令，彻底摧毁 L1 带宽与计算吞吐。
{% enddetails %}

{% details 练习 3：直方图私有化与 Grid-Stride 粗化的全局原子流量定量分析 %}
**题目**：
给定上游文件 `upstream/lecture_008/privatization` 中的 `histogram_update_naive` 与 `histogram_update_privatized`，假设输入数据规模 $N = 2^{25}$（$33{,}554{,}432$ 个整数），直方图桶数 $K = 256$（`int`，每桶 4B），线程块大小 $T_b = 256$，运行在 132 SM 的 H100 GPU 上：
1. 若直接按 `blocks = (N + 255) / 256` 启动 `histogram_update_privatized`，请计算全局 `atomicAdd(&hist[i], ...)` 的总执行次数，并与 `histogram_update_naive` 对比——它真的减少了全局原子总数吗？为什么仍然比 Naive 快？
2. 若在 `histogram_update_privatized` 的阶段二改用 **Grid-Stride 粗化循环**，将启动网格固定为 `blocks = 4 * 132 = 528` 个 Block，请重新计算全局 `atomicAdd` 总次数与削减倍率。
3. 若直方图桶数扩大到 $K = 65{,}536$（需要 $256\text{ KiB}$），直接调用该内核会发生什么？应如何改造？

**完整推导与解答**：
1. **未粗化时的全局原子次数**：
   - `blocks` $= 2^{25} / 256 = 131{,}072$ 个 Block。
   - `histogram_update_naive` 执行全局 `atomicAdd` 次数 $= N = 33{,}554{,}432$。
   - `histogram_update_privatized` 阶段三每个 Block 提交 $K = 256$ 次全局 `atomicAdd`，总次数 $= 131{,}072 \times 256 = \mathbf{33{,}554{,}432}$——**总次数一模一样！**
   - 如果加上 `if (private_hist[i] > 0)` 过滤（尤其是偏斜分布中许多桶为 0），次数才会明显下降；即使不加过滤，阶段三按 `i = 0..255` **均匀分散**提交到不同桶，也避免了阶段二热点数据下所有线程同时撞击同一全局 L2 缓存行的灾难性串行化，但这仍然白白浪费了大量可被消除的全局原子事务。

2. **结合 Grid-Stride 粗化（`blocks = 528`）**：
   - 每个 Block 在阶段二通过 `for (int i = idx; i < data_size; i += gridDim.x * blockDim.x)` 连续消化 $33{,}554{,}432 / 528 = 63{,}550$ 个输入元素（全部累加在片上 SMEM 中）。
   - 阶段三全网格总全局 `atomicAdd` 次数仅为：
     $$B \cdot K = 528 \times 256 = \mathbf{135{,}168}\text{ 次}$$
   - 全局原子流量削减倍率：
     $$\frac{33{,}554{,}432}{135{,}168} = \mathbf{248.24\times}$$
   - 此时每 SM 驻留 4 个 Block（共 32 Warps = 50% Occupancy），且每 Block 动态共享内存仅 $256 \times 4 = 1\text{ KiB}$，既完全打满全部 132 个 SM 的 HBM 读取带宽，又几乎彻底抹平了全局原子提交的尾开销！

3. **大桶数 $K = 65{,}536$ 的超限问题与改造**：
   - $65{,}536 \times 4\text{ B} = 256\text{ KiB}$，超过 H100 单 SM 最大共享内存上限（$228\text{ KiB}$），核函数启动将直接返回 `cudaErrorInvalidValue`（超过设备 `maxSharedMemoryPerBlockOptin`）。
   - **工程改造方案**：
     - **方案 A（Multi-Pass Bin Partitioning）**：把 $[0, K)$ 切分为多个大小 $\le 32{,}768$（$128\text{ KiB}$）的桶区间，每遍仅统计落入当前区间的元素（需重读输入数组，适合 pass 数 $\le 4$）。
     - **方案 B（L2-Resident Privatization / Radix Sort）**：当 $K$ 极大（如百万级词表统计）时，SMEM 私有化不再适用，应改用全局基数排序（Radix Sort）后执行分段归约（Reduce-by-Key），将随机原子写转化为全合并的顺序流读写。
{% enddetails %}
