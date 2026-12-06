当你编写 CUDA、Triton 或 CUTLASS 核函数并在 Nsight Compute 中看到 `stall_long_scoreboard`、`stall_short_scoreboard` 或 `stall_wait` 占据总停顿周期的 60% 以上时，源码层面的直觉往往会失效——决定实际吞吐上限的不是 C++ 语句，而是 `ptxas` 生成的 **128-bit SASS 指令流**、**21-bit 硬件调度控制字**以及 **SM 子分区（SMSP）** 内寄存器 Bank 与记分牌屏障的物理约束。本精学版带你直接下钻到硅片微架构层，从位域编码、操作数收集器、固定/可变延迟调度到 Uniform 标量数据通路，建立一套可定量推算的底层性能模型。

---

## 1. 系统定位与全栈抽象映射：SASS 解决什么核心瓶颈？

在现代 GPU 计算栈中，性能损失往往发生在“高层抽象向底层微架构降级（Lowering）”的接缝处。每一层隐藏的硬件语义都对应一类可诊断的瓶颈：

| 抽象层级 | 代表产物 | 关键职责 | 仅看该层会遗漏的底层性能陷阱 |
| :--- | :--- | :--- | :--- |
| **算子与 DSL 层** | PyTorch / Triton / CuTe | 算法复杂度（Big-O）、分块形状、L2 Swizzling | 无法判断内循环是否触发标量降级、指令发射瓶颈或 `MUFU` 拥塞 |
| **虚拟 ISA 层** | **PTX** | 跨代前向兼容、声明异步语义（`cp.async` / `wgmma` / `tanh.approx`） | 无限虚拟寄存器、无物理 Bank 约束、无控制码（Stall / Barrier / `.reuse`） |
| **机器码层** | **SASS（CUBIN）** | 真实 128-bit 指令编码、物理寄存器分配（`R`/`UR`）、静态调度控制码 | 静态文本隐藏隐式连续寄存器读写（如 `LDG.E.128` 写 4 个寄存器）与动态队列背压 |
| **微架构执行层** | **SMSP 硅片流水线** | 1 instr/clk/SMSP 发射上限、RF Bank 仲裁、记分牌屏障、MIO 队列、Split-L2 | 最终决定实际执行的时钟周期数与 Perf/W |

> 核心工程法则：**你不需要手写 SASS，但必须读懂 SASS 才能反推为什么 `ptxas` 没有生成理想代码，并通过重写 CUDA / 内联 PTX / `__launch_bounds__` / 数据打包（`float4`, `half2`）把编译器引导到硬件的最优执行路径。**

---

## 2. SM 子分区（SMSP）、操作数收集器与记分牌微架构全景

自 Volta（SM7.0）至 Hopper（SM9.0），每个 SM 内部划分为 **4 个对称的 SM 子分区（SMSP / Sub-Core）**。Warp 一经分配给某个 SMSP，在整个生命周期内固定驻留于该 SMSP（共享该分区的 $64\,\text{KiB}$ 物理寄存器文件与 $2\,\text{KiB}$ Uniform 寄存器文件）。

下图完整刻画了一个现代 SMSP（以 Turing/Ampere/Hopper 统一微架构模型为准）从取指、记分牌检查、寄存器 Bank 收集到多管线并发执行的数据流：

```text
                       ┌───────────────────────────────────────────┐
                       │         L1 Instruction Cache (每 TPC)      │
                       └─────────────────────┬─────────────────────┘
                                             ▼
                       ┌───────────────────────────────────────────┐
                       │            L0 I$ (3 KiB / SMSP)           │
                       └─────────────────────┬─────────────────────┘
                                             ▼
┌──────────────────────────────────────────────────────────────────────────────────────┐
│                         Warp Scheduler  (上限: 1 Warp Inst / clk)                     │
│  ┌────────────────────────────────────────────────────────────────────────────────┐  │
│  │ Per-Warp 硬件调度状态 (每 SMSP 最多 16 Active Warps):                             │  │
│  │  • Stall Counter [4-bit] : 倒计时归零前禁止发射下一条指令                         │  │
│  │  • Yield Flag    [1-bit] : 是否将发射权让渡给其他就绪 Warp                        │  │
│  │  • Scoreboard    [6-bit] : 6 路依赖屏障计数器 (Bar 0..5)，比对指令 Wait Mask[5:0] │  │
│  └────────────────────────────────────────────────────────────────────────────────┘  │
└───────────┬───────────────────────┬──────────────────────────┬───────────────────────┘
            │ (Branch/Uniform)      │ (Fixed-Latency Math)     │ (Variable-Latency)
            ▼                       ▼                          ▼
   ┌─────────────────┐   ┌─────────────────────┐    ┌─────────────────────────┐
   │  BRU & UDP      │   │  Math Dispatch Unit │    │  MIO Instruction Queue  │
   │  • URF (2 KiB)  │   │  (1 Warp Inst/clk)  │    │  (暂存 LDG/STG/LDS/MUFU) │
   │  • UIADD3/ULDC  │   └──────────┬──────────┘    └────────────┬────────────┘
   └────────┬────────┘              │                            │ MIO Scheduler
            │                       ▼                            ▼
            │        ┌────────────────────────────────────────────────────────┐
            │        │        Operand Collector + Reuse Cache (.reuse)        │
            │        │   • 若源操作数命中 Reuse Cache ──► 直接旁路，零 RF 读能耗  │
            │        │   • 未命中 ──► 按 Bank 仲裁读取，同 Bank 冲突则额外停顿!  │
            │        └──────────────────────────┬─────────────────────────────┘
            │                                   │ 32-thread × 32-bit 宽总线
            │        ┌──────────────────────────┴─────────────────────────────┐
            │        │      Vector Register File: 16,384 × 32-bit (64 KiB)    │
            │        │   [ Bank 0 ]   [ Bank 1 ]   [ Bank 2 ]   [ Bank 3 ]    │
            │        └──────────────────────────┬─────────────────────────────┘
            ▼                                   ▼
   ┌─────────────────┐  ┌──────────┐  ┌─────────────┐  ┌──────────┐  ┌────────────────┐
   │ Scalar UR Pipe  │  │ FP32/FMA │  │ INT32 /     │  │ Tensor   │  │ MIO / LSU /    │
   │ (1 instr/2 clk) │  │ & IMAD!  │  │ FMALite /   │  │ Core     │  │ SFU (MUFU)     │
   │                 │  │ (16/clk) │  │ FMNMX!      │  │ (WGMMA)  │  │ 64B/clk 数据通路│
   └─────────────────┘  └──────────┘  └─────────────┘  └──────────┘  └───────┬────────┘
                                                                             │ 完成后清除
                                                                             ▼ WR/RD 屏障
                                                             [回写 RF & 更新 6-bit Scoreboard]
```

<div class="callout" markdown="1">
**微架构设计第一性原理：为什么 GPU 舍弃 CPU 式乱序执行（OoO）？**
现代高性能 CPU 花费了芯片大量晶体管面积和功耗用于动态寄存器重命名（RAT）、重排序缓冲区（ROB）和复杂的发射队列（Issue Queue），只为在单线程里挖掘 ILP。NVIDIA GPU 从 Kepler/Volta 开始走了截然不同的路线：**把静态依赖分析与固定延迟排布交给离线编译器 `ptxas`，编码进每条指令的 21-bit 控制字中；硬件仅保留极轻量的 4-bit 倒计时器与 6 路记分牌屏障（Scoreboard）**。省下的硅片面积和功耗全部投入到庞大的寄存器文件（每 SM 256 KiB）和高密度 FMA/Tensor Core 阵列中。
</div>

---

## 3. 逐位解剖：128-bit SASS 指令编码与 21-bit 调度控制字

自 Volta（SM7.0）至 Hopper（SM9.0），NVIDIA 采用 **128-bit 定长指令编码**（由两个 64-bit 字组成）。根据 PPoPP '20（Yan, Wang, Chu）与 Kuter Dinel 的 `nv_isa_solver` 对 H100/Turing ISA 的完整逆向，指令位域分布如下（以低 64-bit 主操作字 + 高 64-bit 修饰符/控制字展示）：

```text
[低 64-bit：主操作字 (Instruction Word)]
Bit:  63                    32 31      24 23      16 15    12 11               0
     +------------------------+----------+----------+--------+------------------+
     | Imm / Const / Rs1 (32) | Rs0 (8)  |  Rd (8)  | Pred(4)|   Opcode (12)    |
     +------------------------+----------+----------+--------+------------------+
                                                      ▲
                                                      └─ 3-bit P0..P6/PT + 1-bit 取反(!)

[高 64-bit：修饰符与调度控制字 (Extension & Control Word)]
Bit: 127 126 125  122 121    116 115 113 112 110 109 108  105 104                64
     +------+--------+----------+-------+-------+---+--------+--------------------+
     | 00   | Reuse  | WaitMask |  RD   |  WR   | Y | Stall  | Flags / Mod / Rs2  |
     | (2b) | (4b)   |  (6b)    | (3b)  | (3b)  |(1)| (4b)   |      (41b)         |
     +------+--------+----------+-------+-------+---+--------+--------------------+
              │         │          │       │      │     │
              │         │          │       │      │     └─ 0..15 周期静态停顿计数
              │         │          │       │      └─────── Yield: 允许切换至其他 Warp
              │         │          │       └────────────── Write Barrier 索引 (0..5, 7=无)
              │         │          └────────────────────── Read  Barrier 索引 (0..5, 7=无)
              │         └───────────────────────────────── 等待的屏障位掩码 (Bit0..Bit5)
              └─────────────────────────────────────────── 对应源操作数的 .reuse 标志位
```

> **编码演进对照**：在 Maxwell/Pascal（SM5.x/6.x）中，指令为 64-bit，每 3 条指令共用 1 条独立的 64-bit 调度控制字（恰好 $3 \times 21 = 63\,\text{bits}$）。自 Volta 起，每个指令直接内嵌独立的 21-bit 控制字，消除了 3 指令对齐打包的限制，代际调度更规整；代价是代码体积几乎翻倍，高度依赖 L1.5 指令缓存（256B 缓存行）的激进硬件预取来掩盖 3 KiB L0 指令缓存的容量短板。

### 3.1 实战解码：两条真实 GEMM SASS 指令的控制字语义

在逆向分析工具（如 `CuAssembler` / `maxas` 记法，格式常写作 `[WaitMask : RD : WR : Yield : Stall]`）下，观察一段典型 GEMM 微内核中的“全局加载 + 融合乘加”指令对：

```sass
/* 指令 A：从全局内存加载 128-bit（4 个 FP32）到 R4..R7 */
[--:--:W0:Y:01]   LDG.E.128  R4, [R2.64] ;

/* ... 中间插入若干无关独立指令以隐藏延迟 ... */

/* 指令 B：消费 R4，同时复用 R4 到 Reuse Cache，驱动下一条 FFMA */
[W0:--:--:N:04]   FFMA       R8, R4.reuse, R12, R8 ;
```

逐字段解码其硬件执行行为：

1. **指令 A（`LDG.E.128`）**：
   - `WR = 0`（3-bit 编码为 `000`，代表启用 **Write Barrier #0**）：当 `LDG` 进入 MIO/LSU 队列时，硬件将当前 Warp 的记分牌槽位 `Bar[0]` 计数器加 1（置为未完成状态）。
   - `RD = 7`（`111`，未设置）：因为基址寄存器 `R2` 在进入 LSU 阶段很快就被读出，若紧跟指令不立即覆写 `R2`，则无需分配 Read Barrier。
   - `Stall = 01`、`Yield = Y`：发射 `LDG` 后仅停顿 1 周期（无需死等 500 周期的 HBM 往返！），并提示调度器可切换到其他 Warp，从而让同一 Warp 继续向后发射下一条独立 `LDG` 或计算指令，最大化在途请求（ILP）。
2. **指令 B（`FFMA`）**：
   - `WaitMask = 0x01`（6-bit 二进制 `000001`，对应等待 `Bar[0]`）：在发射指令 B 之前，Warp 调度器硬件检查 `Bar[0] == 0` 是否成立。只要前面那条 `LDG` 尚未把 `R4..R7` 全部写回寄存器文件，该 Warp 就处于 **`stall_long_scoreboard`** 状态，调度器立刻跳过它去发射其他就绪 Warp。
   - `R4.reuse`（`Reuse` 4-bit 掩码中对应 `Rs0` 的位被置 1）：当操作数收集器从 RF Bank 读出 `R4` 时，顺带将这 128 B（32 线程 × 4B）副本锁存进 **Operand Collector Reuse Cache**。紧随其后的 `FFMA R9, R4.reuse, R13, R9` 读取 `R4` 时直接命中该缓存，**完全绕过物理 RF Bank**！
   - `Stall = 04`、`Yield = N`：若下一条指令直接依赖 `R8`（且无其他独立指令可插空），`ptxas` 设置 4 周期静态停顿等待 FP32 FMA 管线写回，且不主动让出调度权（若为背靠背独立 FMA 链，此处通常会设为 `Stall = 01` 以实现每周期发射 1 条）。

---

## 4. 寄存器文件 Bank 冲突与 `.reuse` 缓存数学推导

### 4.1 物理 Bank 映射与冲突成因

以单个 SMSP 内的 $64\,\text{KiB}$ 向量寄存器文件为例，每个物理寄存器 `Rn` 宽 $32\text{ threads} \times 32\text{ bits} = 1024\,\text{bits} = 128\,\text{B}$。为避免制造面积庞大的 3 读 1 写多端口 SRAM，硬件将寄存器文件划分为 $B$ 个独立单端口（或 1R1W）物理 Bank（不同架构常见 $B=2$ 或 $B=4$，例如 Volta/Turing/Ampere 典型模型中可按奇偶或模 4 交错分配）：

$$\text{Bank}(R_n) = n \bmod B$$

考虑一条标准的 3 源操作数融合乘加指令：

```sass
FFMA  Rd, Ra, Rb, Rc    ; Rd = Ra * Rb + Rc
```

该指令需要在发射后的收集阶段从物理寄存器文件读取 3 个源操作数 $\{R_a, R_b, R_c\}$。设集合 $S = \{R_a, R_b, R_c\}$ 中未命中 Reuse Cache 的操作数为 $S_{\text{miss}}$，落入第 $b$ 个 Bank 的读请求数为 $c_b = \left|\{r \in S_{\text{miss}} : \text{Bank}(r) = b\}\right|$。

假设每个物理 Bank 每周期最多提供 1 次 1024-bit Warp 读访问，则操作数收集器完成本条指令全部源操作数收集所需的**最小读周期数**为：

$$T_{\text{collect}} = \max_{0 \le b < B} c_b$$

- **理想无冲突情况（$T_{\text{collect}} = 1$）**：$R_a, R_b, R_c$ 分属 3 个不同 Bank（在 $B=4$ 架构下，例如 `R0`、`R1`、`R2` 分别在 Bank 0, 1, 2），1 个周期内并行读完，流水线吞吐无损；
- **2 路 Bank 冲突（$T_{\text{collect}} = 2$）**：例如 `FFMA R16, R0, R4, R8` 在 $B=4$ 时三个源全在 Bank 0（$T_{\text{collect}} = 3$！），或 `FFMA R16, R0, R4, R1` 中 `R0` 与 `R4` 同在 Bank 0（$T_{\text{collect}} = 2$）。此时操作数收集器必须**串行分拍读取**，白白吞噬额外的 RF 读周期并造成发射停顿（若在 $B=2$ 架构下，由鸽巢原理，任何 3 个不同源操作数若都不命中 `.reuse` 缓存，**必然至少有两个落入同一 Bank**，必发冲突！）。

### 4.2 定量证明：GEMM 外积微内核如何用 `.reuse` + 蛇形遍历消灭 Bank 冲突

考察经典 FP32 GEMM 的单线程 $8 \times 8$ 寄存器外积微内核（`A` 向量驻留 `R0..R7`，`B` 向量驻留 `R8..R15`，累加矩阵 `C` 驻留 `R16..R79`），每轮 K 步需执行 $8 \times 8 = 64$ 条 `FFMA`：

1. **无 `.reuse` 的朴素排布**：
   - 每条 `FFMA` 读取 3 个操作数（`A[i]`, `B[j]`, `C[i][j]`），64 条指令共需从物理 RF 读取 $64 \times 3 = 192$ 次 Warp 寄存器读；
   - 在 $B=2$（或 $B=4$ 着色不佳）时，平均每条指令至少存在 1 次 Bank 冲突，单条 `FFMA` 实际读收集耗时 $2\text{ cycles}$，有效算力腰斩至峰值的 $50\%$！
2. **启用 `.reuse` 缓存 + 蛇形（Z-Order / Serpent）指令排布**：
   - 保持 `A[i]` 固定，连续计算 `j = 0, 1, ..., 7`（对前 7 条的 `A[i]` 标记 `.reuse`），下一行 `i+1` 时反序遍历 `j = 7, 6, ..., 0`（对转折处的 `B[7]` 标记 `.reuse`）：
     ```sass
     FFMA R16, R0.reuse, R8,       R16 ; 读 R0 写入 Reuse Cache；读 R8, R16
     FFMA R17, R0.reuse, R9,       R17 ; R0 命中 Reuse Cache! 仅从 RF 读 R9, R17
     ...
     FFMA R23, R0,       R15.reuse, R23 ; R0 命中最后一次(清标志); R15 写入 Reuse Cache!
     FFMA R31, R1.reuse, R15,       R31 ; R15 命中 Reuse Cache! 仅从 RF 读 R1, R31
     ```
   - **RF 读流量削减率**：在 64 条 `FFMA` 中，`A[0..7]` 仅需从 RF 真实读取 8 次（其余 $64 - 8 = 56$ 次全部命中 Reuse Cache，命中率 $87.5\%$）；在行转折处的 7 次 `B` 复用再省去 7 次 RF 读。总 RF 读次数从 192 次降至 $192 - 63 = 129$ 次（降低 **$32.8\%$**）；
   - **彻底消除 Bank 冲突**：每条中间指令实际只需从物理 RF 读取 **2 个操作数**（`B[j]` 与 `C[i][j]`），只需让 `ptxas` 将 `B[j]` 分配至与 `C[i][j]` 奇偶相反的 Bank（即 `Bank(B[j]) != Bank(C[i][j])`），即便在仅有 $B=2$ 个物理 Bank 的架构上也能严格保证 $T_{\text{collect}} = 1$，实现 **100% 背靠背零气泡 `FFMA` 发射**！

---

## 5. 固定延迟 vs 可变延迟调度，与 Little's Law 占用率分析

### 5.1 为什么 `FFMA` 用静态 Stall Count，而 `LDG`/`STG`/`MUFU` 必须用记分牌屏障？

GPU 硬件将指令按延迟是否确定严格分为两类，采取完全不同的依赖保护策略：

| 对比维度 | 固定延迟管线（Fixed-Latency） | 可变延迟管线（Variable-Latency / MIO / LSU） |
| :--- | :--- | :--- |
| **典型指令** | `FFMA`, `FADD`, `IADD3`, `IMAD`, `LOP3`, `HFMA2` | `LDG`, `STG`, `LDS`, `STS`, `MUFU.*`, `LDC`（未命中时）, `ATOMG` |
| **执行延迟特征** | 确定常数（通常 4–6 周期） | 高度不可预测（L1 35 / L2 220 / HBM 600–1000 周期；`LDS` 遇 32-way Bank Conflict 延迟暴增） |
| **编译器调度手段** | 仅填 **4-bit `Stall Count`**（不消耗稀缺的 6 个屏障槽位） | 分配 **3-bit `WR` / `RD` 屏障**，下游指令设置 **6-bit `WaitMask`** |
| **多 Warp 零气泡隐藏条件** | 若单条 `FFMA` 延迟 $L=4$ 周期，同一 SMSP 只需 **4 个活跃 Warp** 轮转（每条 `Stall=1, Y=1`），4 周期后回到 Warp 0 时结果已就绪 | 需依赖大量 **TLP（活跃 Warp 数）× ILP（独立指令数）** 满足 Little's Law |

#### 深入理解容易被忽略的 Read Barrier（`RD`）—— 保护 WAR 冒险

大多数工程师熟悉 `WR` 屏障（防止读后写 RAW，例如 `LDG R4` 写完之前不准 `FFMA ..., R4` 读取），但常常忽视 **`RD`（Read Barrier）** 的必要性：

```sass
/* 场景：把 R4 存入全局显存，紧接着下一条指令覆写 R4 */
[--:R1:--:N:01]   STG.E   [R2.64], R4 ;   // STG 先进入 MIO 队列，尚未从 RF 读出 R4!
[W1:--:--:N:04]   FFMA    R4, R6, R7, R8; // 必须等待 R1 (WaitMask 置 bit 1)！
```

为什么？因为 `STG` 发射后只是先进入 **MIO 指令队列**排队等待 LSU 调度器分派，**此时 `R4` 里的旧数据还没被真正读走**！如果紧跟其后的 `FFMA` 直接把新值写进 `R4`，就会触发 **WAR（Write-After-Read）数据损坏**。因此 `ptxas` 必须为 `STG` 分配 Read Barrier（如 `RD=1`），直到 LSU 确实将 `R4` 读入写缓冲区后才释放屏障 `Bar[1]`，下游覆写 `R4` 的指令则通过 `WaitMask` 等待 `Bar[1]` 清零。

### 5.2 用 Little's Law 定量推算 H100 隐藏 HBM 延迟的硬件门槛

以 **NVIDIA H100 SXM5** 为例：
- 理论峰值 HBM3 带宽：$BW_{\text{total}} = 3.35\,\text{TB/s}$；
- SM 总数：$N_{\text{SM}} = 132$，Boost 频率 $f \approx 1.83\,\text{GHz}$；
- 单 SM 目标带宽：
  $$BW_{\text{SM}} = \frac{3.35 \times 10^{12}\,\text{B/s}}{132} \approx 25.38\,\text{GB/s} \implies \frac{25.38 \times 10^9}{1.83 \times 10^9} \approx 13.87\,\text{B/cycle}$$
- 假设远端 HBM 往返延迟 $L_{\text{HBM}} \approx 600\,\text{cycles}$，由 **Little's Law**，单个 SM 必须持续维持的**最小在途字节数**为：
  $$\text{In-Flight}_{\text{SM}} = BW_{\text{SM}} \times L_{\text{HBM}} = 13.87\,\text{B/cycle} \times 600\,\text{cycles} \approx 8,322\,\text{Bytes} \approx 8.1\,\text{KiB}$$

将这一物理门槛换算为每线程的向量化与占用率要求：
- 若核函数使用 **标量 32-bit 加载（`float`，4 B/thread）** 且无循环展开（$\text{ILP}=1$）：单 Warp 仅产生 $32 \times 4 = 128\,\text{B}$ 在途数据，填满 $8,322\,\text{B}$ 需要 $8322 / 128 \approx \mathbf{65\text{ Warps/SM}}$ —— **已超出 H100 单 SM 最大硬件容量（64 Warps/SM）**，物理上绝无可能跑满 HBM！
- 若改用 **128-bit 向量化加载（`float4` / `LDG.E.128`，16 B/thread）** 且 **2 路循环展开（$\text{ILP}=2$）**：单 Warp 即可产生 $32 \times 16 \times 2 = 1024\,\text{B}$ 在途数据，仅需 **$9\text{ Warps/SM}$（约 14% Occupancy）** 即可从理论上覆盖 $8.1\,\text{KiB}$ 的 HBM 延迟窗口（再留出余量以对抗 Arun 推论描述的 Warp 扎堆波动，工程上通常目标 25%–50% Occupancy）。

### 5.3 交互实验：探索寄存器预算、共享内存与 SM 占用率的耦合边界

拖动下方 **H100 SM 占用率交互计算器**中的 `Regs/Thread` 与 `Block 大小` 滑块，亲手验证：当单个核函数的向量寄存器占用从 `64` 攀升到 `128`（例如因未将循环变量与基址下沉至 `UR` 寄存器、或过度循环展开）时，每 SM 活跃 Warp 数如何发生断崖式下跌，进而破坏 Little's Law 所需的延迟隐藏窗口：

<div data-widget="gm-occupancy"></div>

---

## 6. Uniform Datapath（`UR`/`ULDC`/`UIADD3`）与双发射边界

### 6.1 逆向矢量化：为什么 `UR` 寄存器是免费的“Occupancy 扩容仪”？

在典型的 GPU 核函数中，大量变量对同一 Warp 内所有 32 个线程完全一致（Warp-Uniform），例如：
- 张量基址指针（64-bit，占 2 个 32-bit 寄存器）；
- 矩阵维度 `M, N, K`、步长 `stride`、外层 K 循环计数器 `k`；
- 核函数参数偏移与分支统一掩码。

在 Volta 之前，每个这样的 32-bit 变量都必须存在向量寄存器 `R` 中，白白耗费 $32 \times 4 = 128\,\text{B}$ 物理向量 RF 空间；32 个线程还在向量 ALU 上重复算了 32 遍完全相同的 `k += 1`。

自 Turing（SM7.5）起引入的 **Uniform Datapath（UDP）与 Uniform Register File（URF，每 SMSP 2 KiB，提供 63 个通用标量寄存器 `UR0–UR62` + `URZ` 与 7 个标量谓词 `UP0–UP6`）** 带来双重硬件收益：

1. **显著降低向量寄存器压力（解放 Occupancy）**：将 16 个 Warp 统一变量从 `R` 迁移到 `UR`，相当于每线程直接节省 16 个向量寄存器，按每 Block 256 线程计算，每个 Block 可少占 $256 \times 16 = 4096$ 个向量寄存器，往往足以让 SM 多驻留 1–2 个活跃 Block；
2. **卸载标量计算到独立管线（缓解向量 ALU 争用）**：`UIADD3`、`ULOP3`、`ULDC` 在独立的 UDP 管线执行（1 instr / 2 clk），同时 Hopper 架构强制通过 `ULDC`/`LDC` 加载常量内存，彻底根除了前代架构算术指令内联常量寻址 `cx[UR20][0x64]` 未命中时阻塞 1000+ 周期的 CISC 隐患。

### 6.2 并发执行、管线映射陷阱与 `2xFP16` 打包法则

审视 SASS 吞吐时，必须牢记以下三条经常颠覆直觉的微架构法则：

1. **每 SMSP 每周期 1 条指令的发射硬顶**：即使 H100 单个 SMSP 拥有 FP32、INT32、FMALite、FP64、Tensor Core、UDP、LSU 多条物理管线，**Warp 调度器每周期最多只能分派 1 条指令**。所谓“双发射 / 并发执行”指的是**第 $t$ 周期发往管线 A（如 FP/IMAD），第 $t+1$ 周期发往管线 B（如 INT/IADD 或 UDP）**，两条管线因各自执行深度（4+ 周期）而在时间上高度重叠执行——而非单周期从同一个 Warp 调度器吐出两条独立向量指令；
2. **`IMAD` 在 FP 管线，`FMNMX` 在 INT 管线**：在索引/步长计算密集型核函数中，编译器会将乘法偏移（`IMAD`）送入 FP 管线、将加法与边界比较（`IADD3`/`ISETP`）送入 INT 管线，使地址计算与逻辑控制天然错峰；反之，如果你的核心算力是纯 FP32 `FFMA`，过多的 32-bit 整数乘法 `IMAD` 会直接与 `FFMA` **抢占同一条 FP 管线**（这也是为什么优化地址计算时应尽量用位移、常量步长累加替代循环内的 32-bit 乘法！）；
3. **单指令双倍吞吐——`HFMA2`（`2xFP16`）**：H100 的每 SM FP16 峰值（256 ops/clk）是 FP32（128 ops/clk）的两倍，物理上完全依赖单条指令同时计算打包在 32-bit 寄存器里的两个半精度数（`half2` / `nv_bfloat162`）。若源码未显式向量化打包，指令发射数翻倍，吞吐立刻退化到 128 ops/clk。

<div class="callout" markdown="1">
**实战 SASS 诊断速查表（从 `ncu` 症状直接映射到源码修复）**
- **`stall_long_scoreboard` 居高不下**：检查 SASS 中 `LDG` 是否为 32-bit 标量而非 `LDG.E.128`；用 `#pragma unroll` 提前发射独立加载扩大在途字节数；确认 `__restrict__` 已加齐，避免编译器因指针别名怀疑而推迟 `LDG` 发射。
- **`stall_short_scoreboard` / `stall_mio_throttle` 偏高**：核查是否大量调用高精度标准库超越函数（如 `tanhf` 编译为数十条指令或密集 `MUFU`），在可接受近似精度的场景（如 `gelu_forward`）改用内联 PTX `tanh.approx.f32` 直接触发单条 `MUFU.TANH`；若为 `LDS` 导致，则用 Swizzle/Padding 消除 Shared Memory Bank Conflict。
- **`stall_wait` 偏高且 Occupancy 低**：检查是否因过深依赖链导致 `Stall=4..6` 无法被其他 Warp 掩盖；显式重排多项式 FMA 表达（破除串行依赖链），并用 `__launch_bounds__` 或将标量状态归入 Uniform 变量降低向量寄存器占用。
- **逐元素算子已零算术瓶颈但仍低于 100% HBM 带宽**：排查 HBM 读写方向切换开销（Read-to-Write Turnaround）与 H100 **Split-L2** 跨分区流量（通过 L2 Side Aware 映射对齐 CTA 与本地 L2 半区）。
</div>

---

## 7. 深度推导与自测思考题

{% details 思考题 1：128-bit SASS 记分牌屏障（WR / RD / WAIT）与 WAR 冒险追踪 %}
**题目**：考察下方一段极简的 SASS 片段（假设 `LDG` 延迟 400 周期，`FFMA` 固定延迟 4 周期，`STG` 进入 MIO 队列后需 12 周期才真正从 RF 读出源寄存器）：

```sass
I0:  LDG.E.128  R4, [R2.64]       ; 写入 R4, R5, R6, R7
I1:  IADD3      R2, R2, 0x10, RZ  ; 更新全局指针 R2
I2:  FFMA       R8, R4, R10, R8   ; 消费 R4
I3:  STG.E      [R12.64], R8      ; 写回 R8
I4:  FFMA       R8, R5, R11, R9   ; 立即覆写 R8，消费 R5
```

1. 哪些指令必须分配 `WR` 屏障？哪些指令必须分配 `RD` 屏障？
2. 请为 `I0`–`I4` 逐条写出合理的控制字 `[WaitMask : RD : WR : Yield : Stall]`，并解释为什么 `I1` 不会破坏 `I0` 的访存地址，而 `I4` 若不等 `I3` 的 `RD` 屏障就会引发数据错误。

---

**参考解答**：

1. **依赖分析与屏障分配**：
   - **`I0 (LDG.E.128)`**：属于可变长延迟访存，隐式写入 `R4..R7`，必须分配写屏障 **`WR = 0`**；同时 `I1` 紧接着就覆写 `I0` 的地址源寄存器 `R2`！由于 `LDG` 先进入 MIO 队列才读取 `R2`，为防止 `I1` 破坏 `R2`（WAR 冒险），`I0` **还必须分配读屏障 `RD = 1`**！
   - **`I1 (IADD3)`**：覆写 `R2`，必须在 `WaitMask` 中等待 **`Bar[1]`（`0x02`）**，待 `I0` 将基址 `R2` 读入 LSU 缓冲后才允许执行。
   - **`I2 (FFMA)`**：读取 `R4`，必须在 `WaitMask` 中等待 **`Bar[0]`（`0x01`）**（`I0` 写完 `R4..R7`）；由于 `FFMA` 是固定 4 周期延迟，无需分配 `WR` 屏障，只需向后设置 `Stall = 4`（给紧邻的 `I3` 留足写回窗口）。
   - **`I3 (STG.E)`**：读取 `R8` 并送入 MIO 队列；由于下一条 `I4` 立刻覆写 `R8`（WAR 冒险），`I3` 必须分配读屏障 **`RD = 2`**。
   - **`I4 (FFMA)`**：读取 `R5`（由 `I0` 的 `Bar[0]` 保护，但此时 `I2` 已经等完 `Bar[0]`，所以 `Bar[0]` 必然已清零，无需再等），但**必须等待 `I3` 的读屏障 `Bar[2]`（`WaitMask = 0x04`）**，防止在 `STG` 从 RF 读走旧 `R8` 之前就将其覆盖！

2. **完整控制字标注**：
   ```sass
   [--:--:W0/R1:Y:01]  I0: LDG.E.128  R4, [R2.64]       ; 分配 WR=0 (保护R4..R7), RD=1 (保护R2)
   [W1:--:--:N:01]     I1: IADD3      R2, R2, 0x10, RZ  ; 等待 Bar[1] (R2 被 LSU 读走)
   [W0:--:--:N:04]     I2: FFMA       R8, R4, R10, R8   ; 等待 Bar[0] (LDG写回); 设 Stall=4 保护 I3 读 R8
   [--:R2:--:Y:01]     I3: STG.E      [R12.64], R8      ; 分配 RD=2 (保护 R8 不被 I4 提前覆写)
   [W2:--:--:N:04]     I4: FFMA       R8, R5, R11, R9   ; 等待 Bar[2] (STG 已读走旧 R8)
   ```
   **工程启示**：这也是为什么高性能核函数中，编译器会尽量把地址更新 `R2` 和新累加目标拆成不同寄存器（双缓冲/寄存器重命名），避免触发不必要的 `RD` 屏障停顿（`stall_short_scoreboard`）。
{% enddetails %}

{% details 思考题 2：寄存器 Bank 冲突定量分析与 GEMM 外积 `.reuse` 收益计算 %}
**题目**：某 GPU SM 子分区采用 **4-Bank 物理寄存器文件**，映射规则为 $\text{Bank}(R_n) = n \bmod 4$，每 Bank 每周期支持 1 次 Warp 读操作。在 $4 \times 4$ 寄存器分块 FP32 GEMM 内循环中：
- `A[0..3]` 分配在 `R0, R1, R2, R3`（分属 Bank 0, 1, 2, 3）；
- `B[0..3]` 分配在 `R4, R5, R6, R7`（分属 Bank 0, 1, 2, 3）；
- `C[0..3][0..3]` 按行优先连续分配在 `R8..R23`（因此 `C[i][j]` 编号为 $8 + 4i + j$，落在 Bank $j$）。

请计算：
1. 若**不使用 `.reuse` 缓存**，执行全部 16 条 `FFMA C[i][j], A[i], B[j], C[i][j]` 时，操作数收集器一共需要多少个读周期？其中哪些 `(i, j)` 组合会发生 **3 路 Bank 冲突**？
2. 若对 `A[i]` 启用 `.reuse`（行内连续遍历 `j = 0,1,2,3`），Bank 冲突是否会彻底消失？如果不消失，原因是什么？应该如何调整 `B[0..3]` 或 `C` 的寄存器着色来达到完美的每指令 1 周期？

---

**参考解答**：

1. **无 `.reuse` 时的 Bank 冲突精确核算**：
   对于任意 `(i, j)`，三个源操作数所在 Bank 分别为：
   - $\text{Bank}(A[i]) = i \bmod 4 = i$
   - $\text{Bank}(B[j]) = (4 + j) \bmod 4 = j$
   - $\text{Bank}(C[i][j]) = (8 + 4i + j) \bmod 4 = j$

   注意！对于**所有 16 条指令**，$B[j]$ 与 $C[i][j]$ 永远落入**同一个 Bank $j$**！
   - 当 $i = j$（即对角线上的 4 条指令 `(0,0), (1,1), (2,2), (3,3)`）：`A[i]`、`B[j]`、`C[i][j]` 全部落入 Bank $j$，发生 **3 路 Bank 冲突**，每条需 $T_{\text{collect}} = 3$ 周期；
   - 当 $i \neq j$（其余 12 条指令）：`B[j]` 与 `C[i][j]` 冲突，每条需 $T_{\text{collect}} = 2$ 周期。
   - **总收集周期数**：$4 \times 3 + 12 \times 2 = 12 + 24 = \mathbf{36\text{ cycles}}$（理想无冲突仅需 16 周期，直接损失超过一半发射带宽！）。

2. **启用 `A[i].reuse` 后的诊断与修复**：
   - 即使 `A[i]` 命中 Reuse Cache（不再读 RF），每条指令仍需同时从 RF 读取 `B[j]` 与 `C[i][j]`。因为 $\text{Bank}(B[j]) = j = \text{Bank}(C[i][j])$，**全部 16 条指令依然存在 2 路 Bank 冲突**（总耗时仍高达 $1 \times 4\text{（首列读 A 遇对角线）} + \dots \ge 32$ 周期）！
   - **彻底修复方案（寄存器 Bank 错位着色）**：将 `B[0..3]` 的寄存器编号整体偏移 1（或奇偶交错），例如分配为 `B[0]=R5 (Bank 1)`, `B[1]=R6 (Bank 2)`, `B[2]=R7 (Bank 3)`, `B[3]=R4 (Bank 0)`，使得 $\text{Bank}(B[j]) = (j+1) \bmod 4 \neq \text{Bank}(C[i][j]) = j$。
   - 验证：对于每行 `i`，在 `j=0..3` 的非首次迭代中，`A[i]` 命中 `.reuse` 缓存，剩余两源 `B[j]` 与 `C[i][j]` 必然位于不同 Bank（$T_{\text{collect}} = 1$）；对于首条需从 RF 读 `A[i]` 的指令，只需将该行起始遍历的 `j_start` 选为满足 $j_{\text{start}} \neq i$ 且 $(j_{\text{start}}+1)\bmod 4 \neq i$ 的列（因为共有 4 列，必存在 2 列满足条件！），即可使全部 16 条 `FFMA` 严格实现 **$T_{\text{collect}} = 1$（总计 16 周期，零 Bank 冲突）**！
{% enddetails %}

{% details 思考题 3：Little's Law、寄存器压力与 GELU 向量化调优定量计算 %}
**题目**：在 H100 SXM5（$132\text{ SM}$、核心频率 $1.83\,\text{GHz}$、HBM3 峰值带宽 $3.35\,\text{TB/s}$、实测 HBM 读延迟 $L = 640\text{ cycles}$）上编写 FP32 `gelu_forward` 核函数（每处理 1 个 `float` 需读 4 B、写 4 B，总显存流量 $8\,\text{B/elem}$）。假设：
- 核函数每个 Block 含 256 线程（8 Warps），不使用 Shared Memory；
- 版本 A（朴素实现）：每线程处理 1 个 `float`（标量 `LDG.E.32`），因调用复杂库函数 `tanhf` 导致 `Regs/Thread = 96`；
- 版本 B（优化实现）：改用 `float4`（`LDG.E.128`）并做 2 路循环展开（每线程每轮独立加载 $2 \times 16 = 32\,\text{B}$），同时用内联 PTX `tanh.approx.f32`（`MUFU.TANH`）并将公共系数/指针下沉至 `UR` 寄存器，使 `Regs/Thread = 48`。

请基于 Little's Law 与 H100 寄存器文件限制（每 SM 65,536 个 32-bit 寄存器，最大 64 Warps/SM），分别计算版本 A 与版本 B 的最大理论 Occupancy、单 SM 最大在途读字节数，并判断是否足以打满 HBM3 读带宽需求。

---

**参考解答**：

1. **计算 H100 单 SM 打满 HBM3 读带宽所需的最小在途字节数**：
   由于读写流量各占一半，满载时单 SM 的总 HBM 带宽目标为 $25.38\,\text{GB/s}$，对应**单 SM 读带宽目标**为：
   $$BW_{\text{read, SM}} = \frac{25.38\,\text{GB/s}}{2} = 12.69\,\text{GB/s} \implies \frac{12.69}{1.83} \approx 6.93\,\text{B/cycle}$$
   由 Little's Law，隐藏 $640\text{ cycles}$ 的 HBM 读延迟需要单 SM 保持的在途读数据量为：
   $$\text{In-Flight}_{\text{read, req}} = 6.93\,\text{B/cycle} \times 640\,\text{cycles} \approx \mathbf{4,435\,\text{Bytes/SM}}$$

2. **版本 A（标量 + `Regs/Thread = 96`）分析**：
   - 单 Block 寄存器需求：$256 \times 96 = 24,576$ 个 32-bit 寄存器；
   - 单 SM 最大活跃 Block 数：$\lfloor 65,536 / 24,576 \rfloor = \mathbf{2\text{ Blocks}}$（即 $16\text{ Warps/SM}$，**Occupancy = 25.0%**，共 $512\text{ threads/SM}$）；
   - 单 SM 最大在途读字节数：$512\text{ threads} \times 4\,\text{B/thread} = \mathbf{2,048\,\text{Bytes/SM}}$。
   - **结论**：$2,048\,\text{B} < 4,435\,\text{B}$，仅满足理论延迟隐藏门槛的 **$46.2\%$**！即使算术完全零开销，版本 A 也会被 `stall_long_scoreboard` 牢牢锁死在不到一半的峰值带宽（外加 `tanhf` 的重度算术开销，实测性能会更低）。

3. **版本 B（`float4` × unroll 2 + `MUFU.TANH` + `UR`，`Regs/Thread = 48`）分析**：
   - 单 Block 寄存器需求：$256 \times 48 = 12,288$ 个 32-bit 寄存器；
   - 单 SM 最大活跃 Block 数：$\lfloor 65,536 / 12,288 \rfloor = \mathbf{5\text{ Blocks}}$（即 $40\text{ Warps/SM}$，**Occupancy = 62.5%**，共 $1,280\text{ threads/SM}$；你可以在上方的 `gm-occupancy` 交互计算器中将滑块调至 `256`、`48`、`0 KiB` 实时复核此数字！）；
   - 单 SM 最大在途读字节数：$1,280\text{ threads} \times 32\,\text{B/thread} = \mathbf{40,960\,\text{Bytes/SM}}$（高达所需门槛 $4,435\,\text{B}$ 的 **9.2 倍**！）。
   - **结论**：版本 B 具备极为充裕的在途请求裕度，不仅能彻底隐藏 640 周期 HBM 延迟，还能充分吸收“Arun 推论”导致的 Warp 瞬时扎堆波动；此时唯一剩余的物理差距就是 HBM 读写切换延迟（Turnaround）与 H100 Split-L2 跨区流量。
{% enddetails %}
