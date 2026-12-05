---
title: GPU 微架构（SASS）、CuTe 布局代数与 DSL（交互精学版）
---

本精学指南打通 GPU 性能工程最底层的四层抽象栈：**硬件真实执行的 SASS 流水线（L37）** $\to$ **CuTe 统一张量与布局代数（L57 / L103）** $\to$ **Python CuTe DSL 与 PyCuTe $\mathbb{F}_2$ 理论（L86 / L114）** $\to$ **Lean 4 形式化 PTX 弱内存证明（L125）**。每一节均配有逐步微架构/代数推导、完整坐标映射表与自测练习。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">L37 · SASS 与 SM 微架构</div>
    <p>拆解 128 位定长控制码（Stall / SB / Reuse）、4×SMSP 发射瓶颈、FP/INT 管线并发与 Little's Law 延迟隐藏。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">L57 & L103 · CuTe 与布局代数</div>
    <p>从反字典序同构到复合、补集、逻辑除/积与 <code>Nest</code> 范畴互精化算法，掌握分区与 Swizzle 的数学本质。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">L86 & L114 · CuTe DSL 与 PyCuTe</div>
    <p>在 Python 中以 >100× 编译提速编写 Blackwell TMA/TMEM/NVFP4 核函数，用 $\mathbb{F}_2$ 矩阵统一 Swizzle 理论。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">L125 · Lean 4 形式化 PTX</div>
    <p>用公理化弱内存模型与 Oracle 语义在 Lean 4 中证明 Megakernel、FlashAttention 与 Hopper TMA/WGMMA 正确性。</p>
  </div>
</div>

---

## 模块一：SASS 控制码流水线与 SM 微架构解剖（L37）

<div markdown="1" class="intuition-box">
<p class="box-label">核心微架构直觉</p>
PTX 是面向前向兼容的虚拟 ISA，假设无限寄存器且不编码硬件调度；<strong>SASS 才是 SM 译码器真正执行的 128 位机器码</strong>。GPU 不像现代乱序 CPU 那样耗费海量晶体管做动态重排与推测执行，而是将绝大多数流水线调度工作前移至 <code>ptxas</code> 编译期——直接把等待周期、记分板屏障与寄存器复用提示写进每条指令的高 64 位控制码中。
</div>

### 1. SM 四子分区（SMSP）与指令发射的硬性天花板

每个现代 SM（Volta / Ampere / Hopper）对称划分为 **4 个 SM 子分区（SMSP / Sub-Core）**。每个 SMSP 包含：
- **1 个 Warp Scheduler + 1 个 Dispatch Unit**：每周期最多发射 **1 条 Warp 指令**（全 SM 上限 = **4 条 Warp 指令/周期**）。
- **独立寄存器文件切片**：16,384 个 32 位寄存器（全 SM 65,536 个），外加 Turing+ 引入的 **Uniform Register File（URF，`UR0`–`UR62`）**。
- **独立执行管线与 MIO 队列**：
  - **FP 管线**：承担 `FFMA`、以及反直觉的 32 位整数乘加 **`IMAD`**（H100 额外配备 `FMALite` 管线）；
  - **INT 管线**：承担 `IADD3`、`ICMP`、`ISEL`、以及 FP32 极值 **`FMNMX`**；
  - **MIO 队列与调度器**：集中承载 `LDG`/`STG`、`LDS`/`STS`、`MUFU`（特殊函数如 `tanh`/`exp2`）等长延迟或共享端口指令（64 B/clk，每 2–4 周期消费一条指令）。

<div class="compare-grid">
  <div class="compare-card">
    <h4>为什么地址计算不会完全阻塞 FP？</h4>
    <p>因为 <code>IADD3</code> / 移位在 INT 管线，而 <code>IMAD</code> 在 FP 管线，两者可在不同周期由同一 Math Dispatch Unit 喂给两条独立执行通路并发运行；且 Warp 一致标量地址被 URF/UDP 卸载（<code>UIADD3</code>/<code>ULDC</code>），进一步减少普通寄存器文件压力。</p>
  </div>
  <div class="compare-card">
    <h4>为什么算术指令突然卡顿 1000 周期？</h4>
    <p>Hopper 之前支持 CISC 风格直接读取常量内存（<code>cx[UR20][0x64]</code>），常量缓存未命中会直接拖垮算术指令；Hopper 改为 RISC 风格的显式 <code>LDC</code> 指令加载到寄存器。此外 <code>MUFU</code> 与 <code>LDS</code> 共享 MIO 队列，突发发射会触发 <code>Stall MIO Throttle</code>。</p>
  </div>
</div>

### 2. 逐步推导：128 位 SASS 控制码与记分板流水线时间线

在 Volta / Turing / Hopper 的 128 位定长指令中，高 64 位包含静态调度控制码：

| 控制码字段 | 位宽 | 硬件作用 |
|---|---|---|
| `Stall` | 4 bits（0–15） | 发射本指令后，Warp Scheduler 至少等待 `Stall` 个周期再考虑本 Warp 的下一条指令（匹配固定延迟算术管线） |
| `Yield` | 1 bit | 提示调度器主动让出当前发射槽给其他就绪 Warp |
| `Write Barrier` | 3 bits（`SB0`–`SB5`） | 变长延迟写指令（如 `LDG`、`LDS`、`MUFU`）占用一个记分板槽位，写回寄存器时递减归零 |
| `Read Barrier` | 3 bits（`SB0`–`SB5`） | 追踪变长操作数读取完成，避免后续指令提前覆写源寄存器（WAR 冒险） |
| `Wait Mask` | 6 bits（位掩码） | 发射前必须等待掩码内所有 `SB` 归零（`WAIT`） |
| `.reuse` | 源操作数标志 | 将源寄存器值暂存至 Operand Collector 的 **Reuse Cache**，后续指令直接命中，避免读取同一寄存器 Bank 引发 **Register Bank Conflict** |

<span class="step-badge">Step 1</span> **观察一段典型的带控制码 SASS 序列**

假设某 Warp 需要加载 `a[i]`（来自 HBM，延迟约 400 周期），同时有两条独立 `FFMA` 指令（固定流水线延迟 4 周期），且其中 `R4` 被两条 `FFMA` 连续复用：

```sass
/* 0000 */  LDG.E.128  R8, [R2.64] ;              /* Stall=1, WriteSB=SB0, WaitMask=0x00 */
/* 0010 */  FFMA       R12, R4.reuse, R5, R12 ;   /* Stall=1, WriteSB=--,  WaitMask=0x00 */
/* 0020 */  FFMA       R13, R4,       R6, R13 ;   /* Stall=4, WriteSB=--,  WaitMask=0x00 */
/* 0030 */  FFMA       R14, R8,       R12, R13 ;  /* Stall=4, WriteSB=--,  WaitMask=0x01 (等待 SB0) */
```

<span class="step-badge">Step 2</span> **逐周期追踪 Warp 调度器与硬件记分板状态**

1. **周期 $t=0$**：发射 `LDG.E.128 R8, [R2.64]`。由于 `LDG` 是变长延迟指令，`ptxas` 仅设 `Stall=1`，同时将 `WriteSB=SB0` 置为活跃（计数器 +1），随后交由 LSU 异步访存。
2. **周期 $t=1$**：`Stall=1` 结束，发射第一条 `FFMA R12, R4.reuse, R5, R12`。因为不依赖 `R8`，`WaitMask=0x00`，无需等待 `SB0`！同时硬件将 `R4` 缓存进 Reuse Cache。
3. **周期 $t=2$**：发射第二条 `FFMA R13, R4, R6, R13`。若 `R4` 与 `R6` 恰好落在同一个物理 Register Bank（4 Bank 结构中 `reg_id % 4` 相同），原本会产生 1 周期 Bank Conflict；但因为上一条标记了 `R4.reuse`，操作数收集器直接从 Reuse Cache 供给 `R4`，零冲突发射！由于下一条指令依赖 `R13`（固定 4 周期延迟），此处控制码写为 `Stall=4`。
4. **周期 $t=6$**：固定延迟已过，调度器检查 `0030` 的 `WaitMask=0x01`（检查 `SB0`）。此时 HBM 数据仍在途（`SB0 != 0`），该 Warp 进入 **`Stall Long Scoreboard`** 状态，Warp Scheduler 立即零开销切换到同 SMSP 内的其他就绪 Warp 发射指令。
5. **周期 $t \approx 400$**：HBM 返回 128-bit 数据写入 `R8..R11`，硬件将 `SB0` 清零，该 Warp 立即恢复就绪并发射 `0030`。

<div markdown="1" class="formula-card">
<p class="box-label">微架构推导 · Little's Law 量化延迟隐藏需求</p>
以 H100 SXM（132 SM，HBM3 带宽 $B \approx 3.35\text{ TB/s}$，主频 $f \approx 1.83\text{ GHz}$，远端 HBM 访存延迟 $L \approx 800\text{ cycles} \approx 437\text{ ns}$）为例，打满全卡 HBM 带宽所需的在途字节数为：

$$\text{In-Flight}_{\text{GPU}} = B \times L = 3.35 \times 10^{12}\text{ B/s} \times 437 \times 10^{-9}\text{ s} \approx 1.46\text{ MB}$$

分摊到 132 个 SM 上，每个 SM 需要维持约 **11.1 KB** 的在途访存请求。若每个线程仅发一条标量 `LDG.E.32`（4 B），每 SM 需要 $11100 / 4 \approx 2775$ 个线程同时阻塞在访存上——这已经**超过了单 SM 2048 线程的硬件上限**！因此必须结合 **128-bit 向量化（`LDG.E.128`，16 B/thread）** 与 **指令级并行（ILP，单线程在 `WAIT SB` 之前连续发射多条独立 `LDG`）**，将每线程在途字节提升 4–8 倍，才能在有限占用率下吃满 HBM 带宽。
</div>

{% details 思考题：某 Elementwise 核函数在 Nsight Compute 中显示 DRAM 吞吐仅 60%，且主要停顿原因为 Stall MIO Throttle 与 Stall Long Scoreboard。结合 L37 给出两条直接作用于 SASS 的优化手段？ %}
**参考推导：**
1. **消除 `Stall Long Scoreboard`**：将标量 `float` 访存改为 `float4`（128-bit `LDG.E.128` / `STG.E.128`），并在每个线程内展开 2–4 倍循环（Thread Coarsening），使 `ptxas` 在插入 `WAIT SB` 前先连续发射多条独立 `LDG`，提高每 Warp 的在途字节数（满足 Little's Law）。
2. **消除 `Stall MIO Throttle`**：向量化加载已将 `LDG` 指令数减少为 $1/4$；若核函数包含 `tanh`/`exp` 等特殊函数（如 GELU），改用内联 PTX `tanh.approx.f32`（映射到 `MUFU.TANH`）替代冗长泰勒/多项式展开，并将 `MUFU` 指令与 `FFMA` 指令交错排布，避免连续向 MIO 队列塞入过多指令导致队列满溢。
{% enddetails %}

---

## 模块二：CuTe 布局代数完全推导与交互实验（L57 & L103）

### 1. 从反字典序同构到布局函数 $\Phi_L$

<div markdown="1" class="formula-card">
<p class="box-label">核心定义 · 布局函数 $\Phi_L$</p>
对于嵌套形状 $S$（展平后为 $(s_1, \dots, s_m)$，总规模 $N = \prod_{i=1}^m s_i$）与同构步长 $D = (d_1, \dots, d_m)$，一维逻辑索引 $x \in [0, N)$ 到物理偏移的映射分两步完成：

$$\text{colex}^{-1}(x) = \left( \left\lfloor \frac{x}{s_1 \cdots s_{i-1}} \right\rfloor \bmod s_i \right)_{i=1}^m \in [0, S)$$

$$\Phi_L(x) = D \cdot \text{colex}^{-1}(x) = \sum_{i=1}^{m} d_i \cdot \left( \left\lfloor \frac{x}{s_1 \cdots s_{i-1}} \right\rfloor \bmod s_i \right)$$
</div>

**为什么必须引入 1D 整数接口 $\Phi_L$？** 因为坐标函数 $D \cdot X$ 的输入是嵌套元组 $X \in [0, S)$、输出是整数 $\mathbb{Z}$，输入输出类型不同无法直接复合；经由 $\text{colex}^{-1}$ 将定义域统一为 $[0, N) \subset \mathbb{Z}$ 后，任意两个布局的复合就可以严格定义为函数复合 $\Phi_{B \circ A} = \Phi_B \circ \Phi_A$。

先通过下方的交互式实验直观观察行主序、列主序与 XOR Swizzle 的逻辑坐标到物理偏移映射：

<div class="interactive-widget widget-box" data-widget="gm-cute-layout"></div>

### 2. 逐步推导：Coalesce、Complement 与 Composition（$B \circ A$）

#### 推导 A：合并（`coalesce`）
规则：将 $L$ 展平后，从左向右扫描相邻模态 $(s_i, s_{i+1}) : (d_i, d_{i+1})$，若满足连续性条件 $s_i \cdot d_i = d_{i+1}$（或尺寸为 1 的退化模态），则合并为 $(s_i s_{i+1}) : d_i$。

- **例**：$L = (2, 3, 2, 3) : (12, 6, 1, 2)$
  1. 检查前两项：$(2,3):(12,6)$，$s_1 d_1 = 2 \times 12 = 24 \neq 6$，不可合并；
  2. 检查中间两项：$(3,2):(6,1)$，$3 \times 6 = 18 \neq 1$，不可合并；
  3. 检查后两项：$(2,3):(1,2)$，$2 \times 1 = 2 = d_4$，**可合并为 $6 : 1$**！
  4. 结果：$\text{coal}(L) = (2, 3, 6) : (12, 6, 1)$。验证任意索引，例如 $x = 18 \implies \text{colex}^{-1}_{(2,3,2,3)}(18) = (0, 0, 1, 1) \implies 1\cdot 1 + 1\cdot 2 = 3$；在合并后 $(2,3,6)$ 中 $\text{colex}^{-1}(18) = (0,0,3) \implies 3\cdot 1 = 3$，完全等价。

#### 推导 B：补集（`complement(L, N)`）
目标：给定单射布局 $L$ 与目标域总大小 $N$，构造 $L' = \text{comp}(L, N)$，使拼接 $(L, L')$ 恰好双射覆盖整个 $[0, N)$ 且 $\text{size}(L)\cdot\text{size}(L') = N$。

- **例**（L103 Slide 32）：$L = (3, 7) : (2, 30)$，$N = 210$。
  - <span class="step-badge">Step 1</span> 按步长从小到大排序 $L$ 的模态：$(3:2),\; (7:30)$。
  - <span class="step-badge">Step 2</span> 填补每个步长之间的"空洞"（步长比商）：
    - 步长 $1 \to 2$：缺一个尺寸 $2/1 = 2$、步长 $1$ 的模态 $\Rightarrow 2:1$；
    - 跨过 $3:2$ 后当前覆盖到 $3 \times 2 = 6$；步长 $6 \to 30$：缺一个尺寸 $30/6 = 5$、步长 $6$ 的模态 $\Rightarrow 5:6$；
    - 跨过 $7:30$ 后当前覆盖到 $7 \times 30 = 210 = N$，恰好结束！
  - <span class="step-badge">Step 3</span> 收集全部空洞模态得 $\text{comp}(L, 210) = (2, 5) : (1, 6)$。
  - **验证**：$(L, L')$ 展平并按步长重排为 $(2,3,5,7):(1,2,6,30)$，相邻满足 $2\cdot 1=2,\, 3\cdot 2=6,\, 5\cdot 6=30$，完美紧致且 $2\cdot 3\cdot 5\cdot 7 = 210$！

#### 推导 C：复合（$B \circ A$）的互精化算法（L103 Slide 86–90）

计算 $B \circ A$，其中 $A = (4, 6) : (6, 1)$，$B = (12, 4) : (4, 1)$。

- <span class="step-badge">Step 1</span> **写出 $A$ 与 $B$ 的 `Nest`-态射标准表示**
  - $A = (4,6):(6,1)$ 把 $(4,6)$ 映射到列主序目标域 $T = (6, 4)$（第 1 模态 $6$ 步长 1，第 0 模态 $4$ 步长 6）：
    $$f : (4, 6) \to (6, 4),\quad \alpha_f(0) = 1\ (\text{size }4),\; \alpha_f(1) = 0\ (\text{size }6)$$
  - $B = (12,4):(4,1)$ 把定义域 $U = (12, 4)$ 映射到目标域 $V = (4, 12)$：
    $$g : (12, 4) \to (4, 12),\quad \alpha_g(0) = 1\ (\text{size }12),\; \alpha_g(1) = 0\ (\text{size }4)$$

- <span class="step-badge">Step 2</span> **对齐 $T = (6, 4)$ 与 $U = (12, 4)$ 的互精化（Mutual Refinement）**
  - $T$ 总规模 24，$U$ 总规模 48（先截断/扩展到公共部分）：比较首部 $T_0 = 6$ 与 $U_0 = 12$，需把 $U_0 = 12$ 拆成 $(6, 2)$，相应把 $T_1 = 4$ 拆成 $(2, 2)$，于是公共前缀精化为 $(6, 2, 2)$！

- <span class="step-badge">Step 3</span> **拉回（Pull back）$f$ 与前推（Push forward）$g$**
  - 拉回 $f$：由于 $T_1 = 4$ 被拆成 $(2, 2)$，原像 $S_0 = 4$ 也拆成 $(2, 2)$，得 $S' = ((2,2), 6)$，映射到 $(6, 2, 2)$ 的位置依次为 $(1, 2)$ 与 $0$；
  - 前推 $g$：由于 $U_0 = 12$ 拆成 $(6, 2)$，$U_1 = 4$ 拆成 $(2, 2)$，在目标域 $V = (4, 12)$ 中，原本步长为 4 的 $U_0=(6,2)$ 拆分后两项步长分别为 **$4$（size 6）** 与 **$4 \times 6 = 24$（size 2）**；而 $U_1$ 的首项（size 2）落回步长 **$1$**！

- <span class="step-badge">Step 4</span> **读出复合布局 $B \circ A = ((2, 2), 6) : ((24, 1), 4)$ 并逐点验算**

| 1D 坐标 $x$ | $A$ 的坐标 $\text{colex}^{-1}_{(4,6)}(x)$ | $\Phi_A(x) = 6i+j$ | $B$ 的坐标 $\text{colex}^{-1}_{(12,4)}(\Phi_A(x))$ | $\Phi_B(\Phi_A(x))$ | $B \circ A$ 坐标 $((i_0,i_1), j)$ | $\Phi_{B\circ A}(x) = 24 i_0 + 1 i_1 + 4 j$ |
|---:|---|---:|---|---:|---|---:|
| $0$ | $(0,0)$ | $0$ | $(0,0)$ | $0$ | $((0,0),0)$ | $0$ |
| $1$ | $(1,0)$ | $6$ | $(6,0)$ | $24$ | $((1,0),0)$ | $24$ |
| $2$ | $(2,0)$ | $12$ | $(0,1)$ | $1$ | $((0,1),0)$ | $1$ |
| $3$ | $(3,0)$ | $18$ | $(6,1)$ | $25$ | $((1,1),0)$ | $25$ |
| $4$ | $(0,1)$ | $1$ | $(1,0)$ | $4$ | $((0,0),1)$ | $4$ |
| $7$ | $(3,1)$ | $19$ | $(7,1)$ | $29$ | $((1,1),1)$ | $24+1+4 = 29$ |

每一项均完全吻合！由此可见，当外部布局 $B$ 的模态边界跨过内部布局 $A$ 的步长边界时，复合算法自动将 $A$ 的单个模态 `4` 精化分裂为 `(2, 2)`，无需人工推算任何取模/整除表达式。

### 3. 逻辑除（$A \oslash B$）、逻辑积（$A \otimes B$）与 Blocked vs Raked

<div markdown="1" class="formula-card">
<p class="box-label">核心恒等式 · 用复合与补集定义一切分块与平铺</p>

$$A \oslash B \;=\; \big(A \circ B,\;\; A \circ \text{comp}(B, \text{size}(A))\big)$$

$$A \otimes B \;=\; \big(A,\;\; \text{comp}(A, \text{size}(A)\cdot\text{cosize}(B)) \circ B\big)$$
</div>

**实战推导：用逻辑除对 $6 \times 8$ 列主序矩阵切出 $2 \times 4$ 瓦片（L103 Slide 25）**
- 设 $A = (6, 8) : (1, 6)$（总大小 48），瓦片布局 $B = (2, 4) : (1, 6)$（一个 $2 \times 4$ 子块，内部行步长 1、列步长 6）。
- 求补集 $B^c = \text{comp}((2,4):(1,6), 48)$：
  - $2:1$ 覆盖到 $2$，距下一个步长 $6$ 差因子 $6/2 = 3 \Rightarrow 3:2$；
  - $4:6$ 覆盖到 $24$，距 $48$ 差因子 $48/24 = 2 \Rightarrow 2:24$；
  - 故 $B^c = (3, 2) : (2, 24)$（恰好对应 3 个行瓦片 $\times$ 2 个列瓦片！）。
- 因为 $A$ 是紧致列主序恒等映射 $\Phi_A(x)=x$，所以 $A \circ B = B$、$A \circ B^c = B^c$，立即得到：
  $$A \oslash B = \big((2, 4),\; (3, 2)\big) : \big((1, 6),\; (2, 24)\big)$$
  - Mode 0 `(2,4):(1,6)` 索引**瓦片内部元素**；
  - Mode 1 `(3,2):(2,24)` 索引**哪一块瓦片（Tile ID）**！调用 `local_tile(tensor, tile, coord)` 实质就是先 `logical_divide` 再对 Mode 1 按 `coord` 切片。

<div class="compare-grid">
  <div class="compare-card">
    <h4>Blocked Product（块状积）</h4>
    <p>对 $A \otimes B$ 将 $A$ 的模态与 $B$ 的对应模态配对为 $((M_A, M_B), (N_A, N_B))$。若 $A$ 为每线程寄存器块、$B$ 为线程网格，则每个线程持有<strong>空间连续的一小块子矩阵</strong>（典型用于线程粗化、Morton 曲线构造与共享内存瓦片平铺）。</p>
  </div>
  <div class="compare-card">
    <h4>Raked Product（交错积）</h4>
    <p>反序配对为 $((M_B, M_A), (N_B, N_A))$，将不同线程的元素<strong>交错（interleaved）</strong>排布在同一行/列上。当 Warp 内相邻线程执行全局内存加载时，Raked Product 保证相邻 <code>lane_id</code> 访问相邻内存地址，实现 100% <strong>内存合并（Memory Coalescing）</strong>。</p>
  </div>
</div>

### 4. TV-Layout 分区与 `right_inverse` 的真正威力

在 GPU 核函数中，硬件文档或指令（如 `mma.sync` / `wgmma`）给出的是 **TV-Layout** $L_{\text{TV}} : (\text{Thr}, \text{Val}) \to \text{Coord}$。
- 若要把数据张量 $D$ 按指令要求分发给每个线程，只需一步复合与切片：`composition(D, L_TV)(tid, _)`；
- 反过来，若已知每个线程持有寄存器布局，想知道**逻辑坐标 `(m, n)` 究竟存放在哪个线程的哪个寄存器里**，则直接求 **右逆（`right_inverse`）**：
  $$L_{\text{Coord}\to\text{TV}} = \text{right\_inverse}(L_{\text{TV}})$$
  满足 $L_{\text{TV}} \circ L_{\text{TV}}^{-1} = \text{Id}$。这也是 PyCuTe 在 Stage 3 中用来将任意源/目标布局对齐到连续向量 `N:1` 的代数武器！

{% details 思考题：计算 $A = (4, 8) : (1, 4)$ 与 $B = (2, 2) : (1, 4)$ 的逻辑除 $A \oslash B$，并说明结果两个顶层模态各自的物理含义。 %}
**分步解答：**
1. $\text{size}(A) = 4 \times 8 = 32$，且 $A$ 为标准列主序（$\Phi_A(x) = x$）。
2. 计算补集 $B^c = \text{comp}((2, 2) : (1, 4),\, 32)$：
   - 模态 $2:1$ 覆盖 $[0,2)$，到下一步长 $4$ 的间隙为 $4/2 = 2 \Rightarrow$ 补入模态 $2:2$；
   - 模态 $2:4$ 覆盖到 $2 \times 4 = 8$，到总规模 $32$ 的间隙为 $32/8 = 4 \Rightarrow$ 补入模态 $4:8$；
   - 因此 $B^c = (2, 4) : (2, 8)$。
3. 复合：$A \circ B = (2,2):(1,4)$，$A \circ B^c = (2,4):(2,8)$。
4. 合并拼接得：
   $$A \oslash B = \big((2, 2),\; (2, 4)\big) : \big((1, 4),\; (2, 8)\big)$$
   - **Mode 0 `(2,2):(1,4)`**：每个 $2 \times 2$ 瓦片内部的局部行列坐标；
   - **Mode 1 `(2,4):(2,8)`**：整个 $4 \times 8$ 矩阵被划分成的 $2 \times 4$ 个瓦片的网格坐标（行方向 2 块、每块跨 2 个元素；列方向 4 块、每块跨 8 个元素）。
{% enddetails %}

---

## 模块三：Python CuTe DSL（CUTLASS 4.0）与 PyCuTe $\mathbb{F}_2$ Swizzle（L86 & L114）

### 1. CuTe DSL 编程心智模型：编译期追踪 + MLIR 降级

<div markdown="1" class="intuition-box">
<p class="box-label">为什么 CuTe DSL 编译快 100 倍却不损失性能？</p>
C++ CUTLASS 依赖通用 C++ 模板实例化做布局计算，每次改变瓦片尺寸或数据类型都会触发海量递归模板展开。CuTe DSL 将布局代数与参数特化交给 Python 追踪期与专用 <strong>CuTeIR / MLIR</strong>，直接生成 PTX/CUBIN，既省去 <code>nvcc</code> C++ 前端与 pybind 胶水代码，又完整保留对 Hopper TMA/WGMMA 与 Blackwell <code>tcgen05</code>/TMEM 的裸机控制。
</div>

编写 Blackwell 块缩放 GEMM 的五大标准模式（L86）：
1. **静态 vs 动态边界清晰**：用 `cutlass.Constexpr`、`cutlass.range_constexpr` 表达编译期完全展开的结构（如融合进 Epilogue 的 SwiGLU lambda），用 `range` / `cutlass.range(..., unroll_full=True)` 生成 MLIR SCF 循环；
2. **`Tensor` 与 `TensorSSA` 分工**：`cute.Tensor` 是带布局的内存/寄存器视图；调用 `.load()` 返回不可变向量寄存器 **`TensorSSA`**（如 `vector<64xf4E2M1FN>`），可直接执行 `.to(cutlass.Float32)` 与向量算术重载，再 `.store()` 写回；
3. **`@cute.struct` + `SmemAllocator`**：显式控制 `ab_mbar_ptr`、`acc_mbar_ptr`、`tmem_holding_buf` 的自然对齐与 128B 对齐的 Swizzled SMEM 张量；
4. **双层 Warp-Specialized 异步流水线**：`PipelineTmaUmma` 衔接 TMA 生产者与 Tensor Core 消费者，`PipelineUmmaAsync` 衔接 Tensor Core 累加器（TMEM）与 Epilogue SIMT 消费者（T2R $\to$ 寄存器融合 $\to$ GMEM）；
5. **动态 Grouped GEMM & 逃生舱**：设备端借助 `TensorMapManager` 四步原地更新 TMA 描述符；当新硬件指令尚未封装进 Python wheel 时，直接用 `llvm.inline_asm` 嵌入 PTX（例如 HSTU Attention 中的 `tanh.approx.f32`）。

### 2. PyCuTe 深度推导：$\mathbb{F}_2$ 步长如何将 Swizzle 统一进线性代数？

在传统 CuTe（C++ 3.x）中，Shared Memory 消除 Bank Conflict 需要把 `Swizzle<B, M, S>` 作为外层特殊函数包在 `Layout` 外面（PISL：`Pointer ∘ (Swizzle ∘ Offset ∘ Layout)`；或 Hopper WGMMA 使用的 PDSL：`(Swizzle ∘ Pointer) ∘ Layout`），导致 `Swizzle` 破坏了布局代数的求逆与右侧复合封闭性。

**Lecture 114（PyCuTe）的突破性洞察**：如果把步长加法从整数加法 $+$ 替换为 **$\mathbb{F}_2$ 上的按位异或 $\oplus$**（即每个 2 的幂子模态的步长是一个二进制位向量），那么 **Swizzle 根本不需要特殊类型——它本身就是一个 $\mathbb{F}_2$ 步长 Layout！**

<span class="step-badge">Step 1</span> **把 $4 \times 4$ XOR Swizzle 写成 $\mathbb{F}_2$ 布局**

考虑交互实验中的 $4 \times 4$ XOR Swizzle：$\text{offset}(r, c) = 4r + (c \oplus r)$，其中 $r = r_0 + 2 r_1 \in [0, 4)$，$c = c_0 + 2 c_1 \in [0, 4)$。将坐标拆为 4 个单比特坐标 $(r_0, r_1, c_0, c_1) \in \mathbb{F}_2^4$：
- 当 $r_0 = 1$（其余为 0）：$\text{offset} = 4 \cdot 1 + 1 = 5 = (0101)_2$；
- 当 $r_1 = 1$（其余为 0）：$\text{offset} = 4 \cdot 2 + 2 = 10 = (1010)_2$；
- 当 $c_0 = 1$（其余为 0）：$\text{offset} = 1 = (0001)_2$；
- 当 $c_1 = 1$（其余为 0）：$\text{offset} = 2 = (0010)_2$。

<span class="step-badge">Step 2</span> **等价为 $\mathbb{F}_2$ 上的 $4 \times 4$ 矩阵乘法**

这 4 个步长（记为 $f_5, f_{10}, f_1, f_2$）恰好是线性变换矩阵 $M \in \mathbb{F}_2^{4 \times 4}$ 的四列：

$$\begin{bmatrix} b_0 \\ b_1 \\ b_2 \\ b_3 \end{bmatrix} = \underbrace{\begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \end{bmatrix}}_{M = [f_5,\; f_{10},\; f_1,\; f_2]} \begin{bmatrix} r_0 \\ r_1 \\ c_0 \\ c_1 \end{bmatrix} \pmod{2}$$

<span class="step-badge">Step 3</span> **求逆与 Bank Conflict 验证变得极其平凡**
- **验证列访问无 Bank 冲突**：固定列 $c$（即 $c_0, c_1$ 固定），让行 $r$ 遍历 $0..3$，低两位 $(b_0, b_1) = (r_0 \oplus c_0,\; r_1 \oplus c_1)$ 恰好取遍 $\{0,1,2,3\}$ 全部 4 个 Bank，**零 Bank Conflict**！
- **验证行访问无 Bank 冲突**：固定行 $r$，让列 $c$ 遍历 $0..3$，$(b_0, b_1)$ 同样取遍全部 4 个 Bank！
- **布局求逆**：由于 $M$ 在 $\mathbb{F}_2$ 上可逆（且本例中 $M^{-1}$ 可直接用 $\mathbb{F}_2$ 高斯消元求得：$r_0 = b_2,\; r_1 = b_3,\; c_0 = b_0 \oplus b_2,\; c_1 = b_1 \oplus b_3$），**Swizzle 布局的 `right_inverse` 就是 $\mathbb{F}_2$ 矩阵逆**！同时这证明了 2 的幂尺寸的 $\mathbb{F}_2$ CuTe 布局与 Triton 的 **Linear Layouts** 严格同构。

{% details 思考题：在 PyCuTe 的四阶段 COPY 布局分析中，为什么 Stage 2（Nullspace Elimination）能静态检测 Write-After-Write（WAW）数据竞争？请用具体布局举例说明。 %}
**参考推导：**
`nullspace(L)` 提取所有映射到偏移 0 的广播模态（stride 为 0）。假设目标张量存在广播模态 `DstNull = 4:0`（即 4 个逻辑坐标写入同一个物理目标地址）：
- **情形 1（安全冗余写）**：若源张量对应模态也是 `SrcNull = 4:0`（同一源元素被写入同一目标地址 4 次），4 次写入的值完全相同，Stage 2 直接消除该冗余模态，减少 $4\times$ 无效访存。
- **情形 2（WAW 竞争，静态拒绝）**：若源张量对应模态是 `SrcNull = 4:1`（4 个不同的源元素试图写入同一个目标地址），并行执行时写入结果取决于未定义的线程调度顺序，构成 WAW 竞争。Stage 2 无需运行核函数即可在代数层直接报错拒绝。
{% enddetails %}

---

## 模块四：Lean 4 形式化 PTX 弱内存模型与证明实践（L125）

<div markdown="1" class="intuition-box">
<p class="box-label">为什么需要用 Lean 4 证明 PTX 核函数？</p>
当 AI Agent 开始自动生成高度优化的 Megakernel、MoE 与 Hopper TMA/WGMMA 核函数时，传统单元测试只能覆盖有限输入与个别调度，无法捕捉偶发的弱内存数据竞争或边界越界。而在 Lean 4 中，<strong>LLM 可以承担繁重的证明编写工作，而人类只需要信任体量极小的数学规范、PTX 模型与 Lean 类型检查器内核</strong>。
</div>

### 1. 逐步推导：公理化弱内存模型如何证明 `bar.sync` 的可见性？

考虑两个同一 CTA 内的线程执行如下 PTX（初始 `[x] = 0`）：

```ptx
// Thread 0                        // Thread 1
W: st.global.u32 [x], 1;           // (predicated off)
B0: bar.sync 0;                    B1: bar.sync 0;
                                   R: ld.global.u32 %r, [x];
```

<span class="step-badge">Step 1</span> **构建事件图关系**
- 初始写事件 $W_0$ 写入 `[x] = 0`，线程 0 的写事件 $W_1$ 写入 `[x] = 1`；
- 程序序（`po`）：$W_1 \xrightarrow{\text{po}} B_0$，$B_1 \xrightarrow{\text{po}} R$；
- 同步序（`sw`）：屏障配对建立 $B_0 \xrightarrow{\text{sw}} B_1$；
- 因果序（Causality）：复合得到 $W_1 \xrightarrow{\text{po}} B_0 \xrightarrow{\text{sw}} B_1 \xrightarrow{\text{po}} R$，即 **$W_1$ 对 $R$ 因果可见**；
- 一致性序（`co`）：因为初始写 $W_0$ 早于核函数内所有写，有 $W_0 \xrightarrow{\text{co}} W_1$。

<span class="step-badge">Step 2</span> **反证法应用 Causality 公理**
- 假设 $R$ 读到了初始值 $0$，即存在读自边 $W_0 \xrightarrow{\text{rf}} R$；
- 结合 $W_0 \xrightarrow{\text{co}} W_1$，按 From-Reads（`fr`）定义，立得 $R \xrightarrow{\text{fr}} W_1$（$R$ 读到了比 $W_1$ 更旧的值）；
- 然而 Step 1 已证明 $W_1$ 对 $R$ 因果可见——这就与 **Causality 公理**（"不得读到比已因果可见写更旧的值"，即 `causality ; fr` 无自环）直接矛盾！
- 因此假设不成立，唯一合法的 `rf` 边是 $W_1 \xrightarrow{\text{rf}} R$，必有 `%r = 1`。

### 2. Oracle 语义与 PTX 未定义行为（UB）的深层陷阱

<div class="compare-grid">
  <div class="compare-card">
    <h4>Oracle 语义如何解开"鸡生蛋"循环？</h4>
    <p>动态分支依赖 <code>ld</code> 返回值，而内存模型又需要完整事件图才能判定 <code>ld</code> 返回值。解法是给每线程配一个预言机 $o(k)$：先将每线程按固定预言机当作<strong>纯确定性顺序程序</strong>跑出事件轨迹，再在事后用公理筛除与 <code>rf/co/sw</code> 矛盾的假轨迹，最后在核函数尾部挂接合成读 $R_{\text{obs}}$ 定义输出内存。</p>
  </div>
  <div class="compare-card">
    <h4>为什么 PTX 层的 UB 证明极难？</h4>
    <p>考虑 <code>T0: r1 = ld.relaxed [x]; if (r1==1) UB; st.relaxed [y], 1</code> 与 <code>T1: r2 = ld.relaxed [y]; st.relaxed [x], r2</code>。按源码前缀推理，似乎 <code>[x]</code> 永远为 0、UB 不可达；但 <code>ptxas</code> 发现 <code>st [y], 1</code> 不依赖 <code>r1</code>，可将其<strong>提前到 <code>if</code> 之前</strong>，导致 T1 读到 1 写回 <code>x</code>，使 T0 触发 UB！</p>
  </div>
</div>

<div markdown="1" class="takeaway">
<strong>全章工程总结：从硅片到数学证明的闭环</strong>
<ul>
  <li><strong>看懂硬件真相（L37）</strong>：用 <code>cuobjdump --dump-sass</code> 与 Nsight Compute 核查控制码、<code>.reuse</code>、MIO 压力与 Little's Law 在途字节，才能精准定位编译器生成低效代码的原因。</li>
  <li><strong>用代数替代手写索引（L57 / L103 / L114）</strong>：一切分块、转置、Tensor Core 分区、隐式卷积与 Bank-Conflict-Free Swizzle，本质上都是 <code>Layout</code>（及 $\mathbb{F}_2$ 步长）上的复合、补集、逻辑除/积与求逆。</li>
  <li><strong>用 Python 释放生产力与验证闭环（L86 / L125）</strong>：CuTe DSL + PyCuTe 消除了 C++ 模板编译瓶颈，使快速迭代与 AI Agent 搜索成为可能；而 Lean 4 对 PTX 弱内存与异步原语的形式化验证，正逐步建立起面向下一代 GPU 核函数的数学级可靠性防线。</li>
</ul>
</div>

{% details 思考题：为什么在 Lecture 125 的异步 PTX 模型中，单靠 `cp.async` 或 TMA 写入共享内存后再紧跟同一线程的 `ld.shared`，并不能保证读到新数据？需要满足哪两个条件？ %}
**参考推导：**
1. **异步操作不在 `po` 中**：在 PTX 形式化模型里，发起线程发出 `cp.async` / TMA 指令后，底层的源读与目标写事件是异步进行的，不自动与后续 `ld.shared` 建立程序序（`po`）；必须执行显式的完成同步（如 `cp.async.wait_group` 或等待 `mbarrier` 完成），才能在事件图中建立 `sw` 边。
2. **跨代理需要 Proxy Fence**：`cp.async` / TMA 的写入携带 `async` 代理标签，而普通 `ld.shared` 携带 `generic` 代理标签。若缺少 **Proxy Fence**（例如 `fence.proxy.async`），不同内存代理之间不存在因果可见性路径，Causality 公理无法阻止 `ld.shared` 读到旧值！
{% enddetails %}
