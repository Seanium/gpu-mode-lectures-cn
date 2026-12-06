本讲由 **The San Francisco Tensor Company** 的 **Ben Koska** 与 **Tom Koska** 在 **GPU MODE（第 125 讲）** 主讲，主题为《**在 Lean 中形式化 PTX：证明 GPU 核函数正确性**》（*Formalizing PTX in Lean: Proving GPU Kernel Correctness*）。随着代码智能体（Agents）开始自动编写高性能 GPU 核函数，传统的有限用例测试已难以覆盖海量输入与弱内存调度组合。本讲系统展示了为何应当绕过对核函数结构的静态限制、直接在 **PTX 虚拟指令集** 层面用 **Lean 4** 形式化 GPU 机器语义（涵盖公理化弱内存模型、预言机单步解释、异步 TMA/WGMMA/Shuffle 建模），并深入剖析了未定义行为（UB）与凭空取值（No-Thin-Air）等前沿开放难题。

全讲按以下六个部分及附录展开（Slide 2）：

1. **为什么需要形式化证明，以及为什么选择 PTX（Why）**：测试的根本局限、可信计算基边界与编译器层级选型；
2. **结构化子集（Structured subsets）**：过去十年 GPU 验证工具的通用套路及其能力边界；
3. **Megakernel 与动态工作负载（Megakernels）**：现代 GPU 核函数如何击穿“结构化”假设；
4. **在 Lean 中建模 PTX（Modelling PTX）**：从操作语义的失败走向公理化弱内存模型、预言机解耦与真实核函数验证结果；
5. **未定义行为与凭空取值（Undefined behavior）**：编译重排引发的前缀推理失效与 SASS 层的破局思路；
6. **未来展望（Outlook）** 与 **附录（Appendix）**：Proxy 围栏、TMA、WGMMA、Warp Shuffle 与多核函数流水线的形式化方法。

---

## 一、为什么需要形式化验证，以及为什么选择 PTX？（Slides 1–5）

### 1.1 智能体写核时代：谁来检验它们？（Slide 3）

在 AI 辅助甚至 AI 主导编写 GPU 核函数的背景下，核心瓶颈已经从“能否写出更快的核函数”转向“**Agents write kernels. Who checks them?**（智能体负责写核，谁来确保它们正确？）”。

考虑一个由横轴 **输入空间（inputs）** 与纵轴 **并发调度空间（schedules）** 张成的二维验证平面：

```text
  schedules ▲
            │   ·     ·            │████████████████████████│
            │       ·       ·      │████████████████████████│
            │  ·        ·          │████████████████████████│
            │     ·   ·            │████████████████████████│
            └──────────────────►   └────────────────────────►
                  inputs                    inputs
               测试（Tests）             证明（Proof）
             仅覆盖有限个离散点      覆盖每一个输入与每一种调度
```

- **测试（Tests）**：本质上只是在二维平面中采样**有限个离散点**（finitely many cases）。对于 GPU 核函数而言，微小的竞态条件、特定 Warp 调度交错、弱内存重排或极端形状边界极易漏出测试网。
- **形式化证明（Proof）**：通过数学定理覆盖**所有满足前置条件的输入与所有硬件允许的并发调度**（every input, every schedule）。

### 1.2 可信计算基（TCB）：你真正需要信任什么？（Slide 4）

采用交互式定理证明器（Lean 4）的一个核心工程优势在于：**不需要信任生成证明的 LLM 或人类作者**。整个验证体系的信任边界划分如下：

| 信任层级 | 组成部件 | 角色说明 |
| :--- | :--- | :--- |
| **TRUSTED（必须信任）** | **规约（Specification）** | 数学上定义核函数应当计算的精确功能（如矩阵乘、FlashAttention、MoE 语义） |
| **TRUSTED（必须信任）** | **PTX 模型 + Printer** | Lean 4 中对 PTX 指令集与内存模型的形式化定义，以及将其对应到实际 PTX 文本的打印/解析层 |
| **TRUSTED（必须信任）** | **Lean 内核（Lean kernel）** | 极小、高度可信的依赖类型检查内核 |
| **NOT TRUSTED（无需信任）** | **LLM 编写的证明（LLM-written proof）** | 无论证明是由人手写还是由 Agent 搜索生成，都必须经过 Lean 内核逐条机械校验；任何逻辑跳跃或漏洞都会被直接拒收 |

### 1.3 为什么选择在 PTX 层建模？（Slide 5）

现代 GPU 编程生态呈现典型的“多前端、单中间层、专有后端”漏斗结构：

```text
   CUDA C++       Triton       CuTe DSL       ...
       \            |            /            /
        \           |           /            /
         ▼          ▼          ▼            ▼
      ┌────────────────────────────────────────┐
      │                 PTX                    │  ◀── 最低的公开文档化层级
      │     （lowest documented level）        │      建模这一层，即可覆盖其上所有语言
      └────────────────────────────────────────┘
                         │
                         ▼  ptxas（优化、寄存器分配、指令重排）
      ┌────────────────────────────────────────┐
      │                 SASS                   │  ◀── GPU 实际执行的机器码
      │          （what the GPU runs）         │      （未完全公开文档化）
      └────────────────────────────────────────┘
```

**核心原则**：*Model one level, cover every language above it.*（只需形式化 PTX 这一层，就能同时覆盖 CUDA C++、Triton、CuTe DSL 以及任何其他编译到 PTX 的前端 DSL。）同时，PTX 也是 NVIDIA 官方提供完整 ISA 规范与正式内存一致性模型文档的最低层级。

---

## 二、结构化子集与 GPU 验证的十年演进（Slides 6–9）

### 2.1 GPU 形式化验证十年路线图（Slide 6）

GPU 验证技术大致经历了三个阶段：

| 时期 | 验证目标 | 代表系统 | 作用层级与核心方法 |
| :--- | :--- | :--- | :--- |
| **2012 起** | **竞态自由（Race-freedom）** | `GPUVerify`、`Faial` | CUDA / OpenCL 源码级静态分析，主要检查数据竞争与屏障分歧 |
| **2025–2026** | **结构化等价（Structured equivalence）** | `Volta`、`SentryWard` | PTX 层符号执行，针对受限的结构化核函数证明功能等价 |
| **如今（本讲）** | **完整语义（Full semantics）** | **PTX formalized in Lean** | 在 Lean 4 中对 PTX 弱内存与执行模型做完整公理化建模，直接证明任意核函数的端到端正确性 |

### 2.2 传统与结构化验证器的“三步配方”（Slide 7）

早期及结构化等价验证器（`GPUVerify` / `Faial` / `Volta` / `SentryWard`）普遍采用同一套三步法（Their recipe）：

1. **步骤 1 — 限制为结构化核函数（Restrict to structured kernels）**：要求核函数具备静态可分析的屏障分阶段结构、确定性控制流和规整访存模式；
2. **步骤 2 — 证明无数据竞争（Prove race-free）**：利用“**无数据竞争 $\implies$ 每一种线程调度交错都产生完全相同的输出**（*Race-free $\to$ every schedule gives the same output*）”这一经典归约定理，消除并发组合爆炸；
3. **步骤 3 — 符号执行单一调度（Symbolically execute one schedule）**：既然所有调度等价，只需任选一种最简单的顺序/锁步调度进行符号执行，即可验证输出与规约一致。

### 2.3 “结构化”假设排除了哪些关键特性？（Slides 8–9）

这一套“三步配方”在面对现代高性能 GPU 核函数时遭遇了根本性的覆盖盲区。幻灯片第 8 页对比了 `Volta` 与 `SentryWard` 对四类核心特性的支持边界（标示为 `✓ handled` 已处理、`✗ out of scope` 超出范围、`– not discussed` 未讨论）：

1. **数据依赖控制流（Data-dependent control flow）**：分支走向或循环次数取决于运行时从内存读取的数据；
2. **异步操作（Asynchronous ops：TMA、`mbarrier`）**：张量内存加速器（TMA）的异步块拷贝与分阶段异步屏障（`mbarrier`）；
3. **通用原子操作（General atomics）**：任意跨线程/跨 CTA 的原子读改写操作；
4. **弱内存与围栏（Weak memory, fences）**：非顺序一致的访存可见性、acquire/release 作用域同步与显式内存/代理围栏。

正因如此，沿用“在结构化子集上不断打补丁”的路线必然陷入 **“永远还差下一个模式”（Always one more pattern，Slide 9）** 的泥潭：

```text
structured model（结构化模型）
   + warp barriers
   + mma.sync
   + cp.async
   + mbarrier
   + ...
   + megakernels ?   ◀── 团队此前的探索路线（our previous approach）
```

每当硬件或算法社区引入一种新原语或新并行模式，结构化验证器就必须重新设计特化规则，永远疲于奔命。

---

## 三、Megakernel 与动态并行：结构化假设在哪里崩溃？（Slides 10–12）

### 3.1 Megakernel：单核函数 + 动态任务队列（Slide 10）

现代大模型推理与算子融合中广泛采用 **Megakernel（持久化超级核函数）** 模式：整个计算图或多个阶段被融合成单一核函数，全局内存中维护一个任务队列（`WORK QUEUE`）与原子计数器（`counter`）：

```text
                    WORK QUEUE（全局工作队列）
  ┌────────┬────────┬────────┬────────┬────────┬────────┐
  │ item 0 │ item 1 │ item 2 │ item 3 │ item 4 │ item 5 │
  └────────┴────────┴────────┴────────┴────────┴────────┘
       ▲               ▲        ▲
       │   counter ──► atomic increment = pop（原子自增即出队）
       │               │        │
    [CTA 0]         [CTA 1]  [CTA 2]

  核心特征：Who gets which item is decided at run time.
           （哪个 CTA 领取哪一项任务，完全在运行时动态决定。）
```

在这个模型中，不同调度下 `CTA 0`、`CTA 1`、`CTA 2` 领取的任务编号完全不同，原子计数器本身就存在有意为之的跨 CTA 并发竞争——**“单一调度代表所有调度”的锁步假设彻底崩塌**。

### 3.2 同类问题无处不在（Slide 11）

动态调度与非结构化同步绝非 Megakernel 的专利，而是现代 GPU 内核的常态：

- **Acquire-Release 跨线程标志同步**：线程 `T0` 写完数据后以 release 语义置位 `flag`，线程 `T1` 以 acquire 语义自旋等待另一线程设置的 `flag`。这里既没有静态全 CTA 屏障，也直接依赖弱内存序与作用域。
- **混合专家模型（Mixture of Experts, MoE）**：
  ```c
  for (i = 0; i < n; i++)  // n = tokens routed here
  ```
  每个专家处理的循环边界 `n` 来自上游路由核函数在运行时动态计算的结果（数据依赖控制流）。

### 3.3 范式转向（Slide 12）

面对上述现实，讲者给出了全讲最核心的设计宣言：

> **Don't restrict the kernels. Formalize the machine.**
> （**不要去限制核函数的写法，而要去形式化底层机器本身。**）

---

## 四、在 Lean 中建模 PTX：公理化内存模型与预言机语义（Slides 13–44）

### 4.1 先形式化，再推理（Slide 13）

整体形式化验证框架极为简洁：

```text
  Kernel (PTX)          ┐
  Launch configuration  ├──► [ Model of PTX ] ──► all allowed executions
  Initial memory        ┘                                   │
                                                            ▼
                                               ∀ execution: output = spec
```

给定一段 PTX 核函数代码、启动配置（Grid/Block 维度等）以及初始内存状态，**PTX 形式化模型**唯一确定该程序**所有被允许的执行（all allowed executions）**集合；验证的目标则是用 Lean 4 证明：对于该集合中的**任意**一次执行，其输出结果都严格等于数学规约 `spec`。

### 4.2 PTX 虚拟汇编与 CUDA 映射（Slides 14–15）

以简化版单线程单元素 AXPY 计算 $y = a x + \beta$ 为例（Slide 14），一段 PTX 虚拟汇编清晰地由 **寄存器（Registers：`%r1`, `%rd4`, `%f3`）**、**访存（Memory：`ld`, `st`）** 与 **算术（Arithmetic：`add`, `mul`, `fma`）** 构成：

```ptx
mov.u32       %r1, %tid.x;         // i   = threadIdx.x
mul.wide.u32  %rd3, %r1, 4;        // off = 4 * i
add.u64       %rd4, %rd1, %rd3;    // px  = x + off
ld.global.f32 %f3, [%rd4];         // xi  = x[i]
fma.rn.f32    %f4, %f1, %f3, %f2;  // yi  = a * xi + β
add.u64       %rd5, %rd2, %rd3;    // py  = y + off
st.global.f32 [%rd5], %f4;         // y[i] = yi
ret;
```

高级语言 CUDA C++ 中的常见结构直接对应到少量规整的 PTX 指令（Slide 15）：

| CUDA C++ 语义 | 对应 PTX 指令 |
| :--- | :--- |
| `a + b` | `add` |
| `a * b + c` | `fma` |
| `x[i]` | `ld` / `st` |
| `if (...)` | `setp`，随后 `@p bra` |
| `__syncthreads()` | `bar.sync 0` |
| `atomicAdd(...)` | `atom.add` |

### 4.3 尝试 1：非确定性小步操作语义及其失败（Slides 16–18）

直觉上，建模多线程机器最自然的第一个尝试是 **非确定性小步操作语义（Nondeterministic Small Step Semantics，Slides 16–17）**：

- 机器维护每个线程的局部状态（如 `T0: pc=4, add %r2, %r1`；`T1: pc=9, ld %r1, [y]`；`T2: pc=7, st [x], 1`；`T3: pc=2, setp.lt %p`；`T4: pc=5, bar.sync 0 [blocked]`；`T5: pc=11, ld %r3, [x]`）以及一块全局共享的扁平内存（`a[0]=3, a[1], a[2], flag=1, out=5`）；
- 每一步由调度器（scheduler）非确定性地挑选任意一个就绪线程推进一条指令。
- 在某一条具体交错调度（one schedule）中：
  1. `T1`: `st [x], 1`
  2. `T0`: `add %r2, %r2, 1`
  3. `T2`: `st [x], 2`（成为对 `x` 的最新写入）
  4. `T0`: `ld %r1, [x] → 2`（直接读到最新写入的值）

**然而，小步交错语义对真实 GPU 来说是根本错误的（Slide 18：“Write, then read?”）**。哪怕在某条调度里 `T0` 先执行了 `st [x], 1`，紧接着 `T1` 执行 `ld %r1, [x]`，也未必读到 `1`，原因有二：

1. **写入可能尚未对其他线程可见（The write may not be visible yet）**：由于 GPU 存在逐 SM 私有 L1 缓存、写缓冲与多级一致性域，`T0` 的 `st [x], 1` 之后，`T1` 的 `ld %r1, [x]` 依然可能读回旧值 `0`；
2. **编译器（`ptxas`）可能重排指令（The compiler may reorder them）**：源码顺序写的是先 `st` 后 `ld`（例如对无关地址的操作），经 `ptxas` 编译优化后完全可能被重排为先 `ld` 后 `st`。

这意味着，单纯靠线程指令交错（即顺序一致性 SC）无法表达真实 GPU 与 PTX 的合法行为。

### 4.4 形式化 PTX 弱内存一致性模型（Slides 19–31）

内存模型要回答的本质问题只有一个（Slide 20）：

> 执行 `ld.global.u32 %r1, [x];` 时，**这条加载指令究竟允许返回哪些值？**

#### 1. 非确定性与弱内存（Slides 21–22）

- **同一加载可能允许多个返回值（Slide 21）**：初始 `x = 0`，线程 0 执行 `st.relaxed.gpu.global.u32 [x], 1;`，线程 1 执行 `ld.relaxed.gpu.global.u32 %r, [x];`。由于两线程之间没有任何同步排序关系，结果 $r \in \{0, 1\}$ 两者皆合法。
- **PTX 是弱内存模型（It's weak，Slide 22）**：考虑经典的 **Store Buffering（SB）** 例子，初始 `x = y = 0`：
  - 线程 0：`st [x], 1; ld r0, [y];`
  - 线程 1：`st [y], 1; ld r1, [x];`

| 观测结果 `(r0, r1)` | 是否存在某种顺序交错能解释？ | PTX 内存模型是否允许？ |
| :---: | :---: | :---: |
| `(1, 1)` | 是（yes） | 允许 |
| `(0, 1)` | 是（yes） | 允许 |
| `(1, 0)` | 是（yes） | 允许 |
| **`(0, 0)`** | **否（no）** | **允许（no, yet PTX allows it）** |

**弱内存（Weak）的精确含义**：允许出现**任何线程顺序交错都无法解释**的执行结果。

#### 2. 公理化执行图推导全过程（Slides 23–29）

讲者用一段极简的屏障同步 PTX 程序，逐步构建出公理化内存模型的完整事件图与证明方法（初始 `x = 0`，谓词 `p0` 仅对线程 0 为真，`p1` 仅对线程 1 为真）：

```ptx
@p0 st.global.u32 [x], 1;
bar.sync 0;
@p1 ld.global.u32 r, [x];
```

- **第 1 步 — 事件（Events，Slide 23）**：
  - 初始写事件 $W_0$：`x = 0`；
  - 线程 0 产生写事件 $W$（`st [x], 1`）与屏障事件 $A_0$（`bar.sync`）；
  - 线程 1 产生屏障事件 $A_1$（`bar.sync`）与读事件 $R$（`ld r, [x]`）。
- **第 2 步 — 程序序（Program order, `po`，Slide 24）**：同一线程内的先后顺序（`then (same thread)`）：
  $$W \xrightarrow{\text{po}} A_0, \qquad A_1 \xrightarrow{\text{po}} R$$
- **第 3 步 — 一致性写序（Coherence, `co`，Slide 25）**：针对同一内存地址 `x` 的所有写操作构成全序（`overwritten by`），初始写排在最前：
  $$W_0 \xrightarrow{\text{co}} W$$
- **第 4 步 — 同步关系（Synchronizes-with, `sw`）导出因果性（Causality，Slide 26）**：屏障对齐建立跨线程释放-获取同步 $A_0 \xrightarrow{\text{sw}} A_1$（`releases`）。沿着路径
  $$W \xrightarrow{\text{po}} A_0 \xrightarrow{\text{sw}} A_1 \xrightarrow{\text{po}} R$$
  便建立了**因果序（causality）**：**$W$ 对 $R$ 可见（$W$ is visible to $R$）**。
- **第 5 步 — 读自关系（Reads-from, `rf`，Slide 27）**：读事件 $R$ 必须从同一地址的某个写事件读取值（`read by`），候选来源只有两个：$W_0 \xrightarrow{\text{rf}} R$（读到 `0`）或 $W \xrightarrow{\text{rf}} R$（读到 `1`）。
- **第 6 步 — 反证：假设 $R$ 读到了初始值 $W_0$（Slide 28）**：
  如果假设 $W_0 \xrightarrow{\text{rf}} R$，再结合 $W_0 \xrightarrow{\text{co}} W$，就自动推导出 **From-Reads（`fr`）** 边：
  $$R \xrightarrow{\text{fr}} W \qquad (\text{含义：} R \text{ 看到了比 } W \text{ 更旧的写入})$$
  此时出现致命冲突：

```text
          W0 (x = 0) ──────── co ────────► W (st [x], 1)
              │                              │       ▲
         rf (假设)                           po      │ fr
              │                              ▼       │（R 看到了比 W 更旧的值）
              │                           A0 (bar)   │
              │                              │       │
              │                             sw       │
              │                              ▼       │
              │                           A1 (bar)   │
              │                              │       │
              │                             po       │
              ▼                              ▼       │
              └─────────────────────────► R (ld r,[x])

     矛盾：既有 W 对 R 可见（causality），又有 R 看到了比 W 更旧的值（fr）！
```

- **第 7 步 — 推出矛盾 $\implies r = 1$（Slide 29）**：由于因果性公理禁止“跳过一个已可见的写入去读更旧的值”（即 $\text{causality}$ 与 $\text{fr}$ 不可构成环），假设 $W_0 \xrightarrow{\text{rf}} R$ 不成立；唯一合法的读自边是 $W \xrightarrow{\text{rf}} R$，因此必然有 $r = 1$。

#### 3. 其余核心公理（Slide 30）

除了上述推导用到的因果性之外，完整 PTX 公理体系还包含以下公理：

| 公理名称 | 直观含义 | 是否纳入当前 Lean 模型 |
| :--- | :--- | :---: |
| **Coherence（一致性写序）** | 对同一内存地址的所有写操作具有一致的全序 | **包含** |
| **Atomicity（原子性）** | 没有任何写操作能插队进入一次读-改-写（RMW）原子操作的读与写之间 | **包含** |
| **SC-per-location（单地址顺序一致）** | 单独观察任意一个内存地址时，其读写行为表现为顺序一致 | **包含** |
| **Causality（因果性）** | 不能越过一个已对当前读可见的写入去读取更旧的值 | **包含** |
| **No-thin-air（无凭空取值）** | 每个被读出的值都必须有真实的因果起源，不能自举产生 | **暂略（后续详述）** |
| **Fence-SC（顺序一致围栏）** | 所有 `fence.sc` 指令构成全局全序 | **暂略（后续详述）** |

### 4.5 用预言机（Oracles）打破“先有鸡还是先有蛋”（Slides 32–41）

#### 1. 事后判定引发的循环依赖（Slides 32–33）

公理化内存模型本质上是**事后判定（after-the-fact）**：它接收“所有线程发射出来的完整事件集合”，再判定哪些加载返回值是合法的。这就构成了一个经典的“**鸡生蛋、蛋生鸡（Chicken and egg）**”循环：

```text
    load values（加载得到的值） ──► control flow（分支与循环控制流）
          ▲                                      │
          │                                      ▼
    memory model（内存模型）  ◄──  events emitted（线程发射的访存事件）
```

不知道 `ld` 返回什么值，就不知道条件分支 `@%p bra` 往哪边跳；不知道分支走向，就不知道线程会发射哪些访存事件；没有完整的事件集合，公理化内存模型就无法运转！

#### 2. 线程 + 预言机 = 确定性顺序程序（Slides 34–37）

借鉴 **Batty 等人（POPL 2011，《Mathematizing C++ concurrency》）** 的经典构造，模型为每个线程引入一个 **预言机（Oracle）** $o : \mathbb{N} \to \text{Value}$，负责为该线程第 $k$ 次加载（或原子读）提前“猜测”一个返回值 $o(k)$。

一旦固定了预言机 $o$，单个线程的解释器状态简化为三元组 $\text{state} = (\text{pc}, R, k)$（程序计数器 $\text{pc}$、寄存器堆 $R$、下一次查询预言机的索引 $k$），其执行变为**完全确定性的顺序程序**，并顺次吐出事件流（如 `R x = 0`、`W y = 1`、`R z = 7`）。

每条指令对状态的影响与事件发射规则如下（Slides 35, 37）：

| 指令类别 | 示例 PTX 指令 | 寄存器 $R$ 变化 | $\text{pc}$ 变化 | 预言机索引 $k$ / 是否询问 | 发射的事件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **算术（Arithmetic）** | `add %r3, %r1, %r2` | $R[r_3] \leftarrow R[r_1] + R[r_2]$ | $\text{pc} + 1$ | 不变（否） | 无（nothing） |
| **分支（Branch）** | `@%p bra L` | 不变 | 若 $R[p]$ 为真则 $L$，否则 $\text{pc} + 1$ | 不变（否） | 无（仅移动 $\text{pc}$） |
| **存储（Store）** | `st [x], %r1` | 不变 | $\text{pc} + 1$ | 不变（否） | `Write(x, R[r1])` |
| **加载（Load）** | `ld %r1, [x]` | $R[r_1] \leftarrow o(k)$ | $\text{pc} + 1$ | $k + 1$（**是**） | `Read(x, o(k))` |
| **原子操作（Atomic）** | `atom.add %r0, [c], 1` | $R[r_0] \leftarrow o(k)$ | $\text{pc} + 1$ | $k + 1$（**是**） | `Read + Write c (atomic)` |

> **关键洞察（Slide 35）**：在基础指令中，只有 `ld`（及带读语义的原子/外部指令）会询问预言机；其余全部退化为普通顺序执行。

**事后一致性筛选（Slide 36）**：所有线程 $T_0, T_1, T_2, \dots$ 各自在预言机驱动下独立跑完并汇总所有事件后，模型检验：
$$\exists\, \text{rf},\, \text{co},\, \text{sw} \quad \text{使得所有内存模型公理成立，且每一次预言机猜测值都等于其 }\text{rf}\text{ 所指向写事件写入的值。}$$
- 若存在这样的见证关系 $\implies$ **保留：这是一次真实合法的执行（keep: a real execution）**；
- 若不存在 $\implies$ **丢弃（discard）**。

#### 3. 核函数的输出如何定义？——合成观测读 $R_{\text{obs}}$（Slides 38–40）

给定 `st.global.u32 [x], 1;`（初始 `x = 0`），公理化事件图中并不存在“全局统一时刻的最终内存快照”，那么“核函数结束后 `x` 的值是多少”该如何精确定义？（Slide 38）

讲者采用了极其优雅的构造（Slide 39）：**在核函数结束之后人为添加一个合成观测读事件 $R_{\text{obs}}$（synthetic read of `x`, after everything）**。
- 每个线程的结束点（`thread end`）与全局核函数结束点（`kernel end`）之间存在 `sw` 同步边，而 `kernel end` 又位于 $R_{\text{obs}}$ 之前；
- 由此直接导出 $W(x = 1)$ 对 $R_{\text{obs}}$ 因果可见；若反设 $R_{\text{obs}}$ 读到初始值 `0`（$W_0 \xrightarrow{\text{rf}} R_{\text{obs}}$），则形成 $R_{\text{obs}} \xrightarrow{\text{fr}} W$ 与因果序冲突；故 $R_{\text{obs}}$ 必然读到 `1`！

最终，在 Lean 4 中证明的**核函数正确性总定理（Slide 40）** 表述为：
$$\forall\,\text{满足前置条件的启动配置 (launch)},\quad \forall\,\text{一致且完整的执行 (consistent, complete execution)}:\quad \text{final memory} = \text{spec}$$

#### 4. 过近似的可靠性（Sound by over-approximation，Slide 41）

前面提到当前 Lean 模型刻意省去了 **No-thin-air** 与 **Fence-SC** 两条公理。由于去掉约束只会**扩大**被允许的执行集合，因此有严格的集合包含关系：

$$\text{what PTX allows} \;\subseteq\; \text{what our model allows}$$

这意味着该模型是真实 PTX 语义的**可靠过近似（Sound over-approximation）**：只要 Lean 4 证明了“模型允许的所有执行都满足 $\text{output} = \text{spec}$”，该性质就**无条件自动适用于真实 PTX 规范下的所有执行**。

### 4.6 真实核函数验证结果与终止性（Slides 42–44）

研究团队已在 Lean 4 中对 7 类具有代表性的真实 GPU 核函数完成了端到端正确性证明，各核函数的 Lean 证明代码规模如下（Slide 42）：

| 已验证 GPU 核函数 | Lean 证明行数（proof lines） | 技术亮点与涵盖特性 |
| :--- | :---: | :--- |
| **Hopper Matmul（TMA + WGMMA）** | **16,973** | Hopper 异步张量拷贝（TMA）、代理围栏、`mbarrier` 与异步矩阵乘指令 `wgmma.mma_async` |
| **Mixture of Experts（3 kernels）** | **5,722** | 路由 + 专家计算 + 聚合三阶段多核函数流水线，含数据依赖循环边界 |
| **Ampere Tiled Matmul** | **5,418** | 共享内存分块矩阵乘法与同步屏障 |
| **FlashAttention** | **2,045** | 在线 Softmax 归约、分块注意力计算与 Warp Shuffle |
| **Scalar Matmul** | **1,923** | 标量级基础矩阵乘法 |
| **Elementwise** | **1,077** | 逐元素向量运算 |
| **Megakernel** | **876** | 全局动态任务队列 + 跨 CTA 原子计数器抢占任务 |

#### 尚未完全覆盖的活性问题：终止性（Termination，Slide 43）

上述总定理针对的是“一致且 **完整（complete）** 的执行”（即部分正确性）。对于自旋等待循环：

```ptx
LOOP:
  ld.acquire.gpu.global.u32 %r1, [flag];
  setp.eq.u32 %p1, %r1, 0;
  @%p1 bra LOOP;   // spin until set（自旋直到 flag 被置位）
```

**开放问题**：`%r1 = 1` 究竟是否一定会在有限步内发生？这涉及 GPU 线程调度公平性（Forward Progress / 独立线程调度 ITS）等活性（Liveness）公理，与静态安全性质截然不同。

---

## 五、仍未关闭的硬骨头：凭空取值（No-Thin-Air）与未定义行为（UB）（Slides 45–59）

### 5.1 凭空取值（No-Thin-Air，Slides 45–49）

先看经典的 **Out-of-Thin-Air（OOTA）** 例子（Slide 46），初始 `x = y = 0`：

```ptx
// THREAD 0              // THREAD 1
ld %r1, [x];             ld %r2, [y];
st [y], %r1;             st [x], %r2;
```

如果没有 No-thin-air 公理，两个线程的预言机完全可以同时猜测 `42`：线程 0 读到 `42` 并写入 `y`，线程 1 从 `y` 读到 `42` 并写入 `x`，反过来满足线程 0 的读自边——于是 `r1 = r2 = 42` 竟凭空产生且满足 `rf`/`co`/`causality`！

为了禁止这种荒谬执行，直观规则是引入依赖关系 `dep`（Slide 47）：
$$\text{acyclic}(\text{dep} \cup \text{rf}) \qquad (\text{依赖边与读自边不得构成环})$$

**但“究竟什么算依赖？”在编译器优化面前立刻陷入两难（Slides 48–49）**：

```ptx
// THREAD 0（原始 PTX）                    // THREAD 1
ld  %r1, [x];                             ld %r2, [y];
mul %r2, %r1, 0;  // 结果恒为 0            st [x], %r2;
st  [y], %r2;
```

- **纸面上（On paper，Slide 48）**：`st [y], %r2` 语法上依赖 `mul`，`mul` 又语法上依赖 `ld %r1, [x]`，似乎依然构成 `dep ∪ rf` 环；
- **实际经 `ptxas` 编译后（Slide 49）**：`ptxas` 静态发现 `%r2` 恒等于 `0`，直接消除乘法并将写操作提前重排：
  ```ptx
  // THREAD 0, AS COMPILED
  st [y], 0;       // moved up（被提前！）
  ld %r1, [x];
  ```
  此时依赖荡然无存，环消失了。如何在 PTX 抽象层精确区分“真正的语义依赖”与“可被编译器消去的伪语法依赖”，至今仍是并发内存模型领域著名的开放难题。

### 5.2 未定义行为（Undefined Behavior, UB，Slides 50–58）

在 PTX 规范中，一旦程序触发**未定义行为（UB）**，意味着**任何事情都可能发生（Undefined = anything may happen，Slide 51）**。例如，32 位加载指令要求 4 字节对齐（`0x100`, `0x104`, `0x108`），若对地址 `0x102` 执行 `ld.global.u32`，便直接触发 UB。

我们的目标是：**证明核函数永远不会触发 UB（Slide 52：“Let's prove UB can't occur”）**。

#### 尝试 1：基于执行前缀推理（Execution Prefixes，Slides 53–56）

在单线程情形下（Slide 53），考虑执行前缀非常自然：

```ptx
ld.global.u64 %rd1, [p];       // 已知 [p] 中存放地址 24
st.global.u64 [%rd1], %rd2;    // 是否 8 字节对齐？
```

检查到达 `st` 之前的**执行前缀（prefix: every execution up to here）**：`%rd1` 必为 `24`，满足 $24 \bmod 8 = 0$，因此存储必然对齐、安全无 UB。

**然而，放到双线程弱内存 + 编译器重排下，前缀推理彻底失效！（Slides 54–56）** 观察如下双线程程序（初始 `x = y = 0`，均使用 `.relaxed.gpu` 访问）：

```text
// THREAD 0                      // THREAD 1
r1 = load x;                     r2 = load y;
if r1 == 1: UB;  ◄── prefix      store x, r2;
store y, 1;
```

- **如果只看程序序前缀（Slide 54）**：在到达 `if r1 == 1: UB` 之前，`store y, 1` 尚未执行，因此 `y` 只能是 `0`，`T1` 读到的 `r2` 也是 `0`，写回 `x` 的也是 `0`——看起来 `r1 == 1` 永远不可能发生，程序似乎“安全”？
- **现实：`ptxas` 重排使 UB 变为可达！（Slide 55）** 因为 `store y, 1` 并不依赖于 `r1 = load x`，`ptxas` 完全合法地将其提前：
  ```text
  // THREAD 0, AS COMPILED         // THREAD 1
  store y, 1;      // moved up!    r2 = load y;  // reads 1
  r1 = load x;     // reads 1      store x, r2;  // writes 1 to x
  if r1 == 1: UB;  // 触发 UB！
  ```
- **本质原因（Slide 56）**：**后面的指令可以在更早的时刻执行（Later instructions can run earlier）**。程序序（Program Order）上的“前缀”与真实执行序并不一致，从而击穿了前缀推理的可靠性。

#### 尝试 2：允许指令重排（Slides 57–58）

若为了修补前缀模型，允许模型把后面的“独立”指令提到潜在 UB 点之前执行：

```ptx
ld  %r1, [x];        // may be UB
add %r2, %r1, 4;     // uses %r1: stays behind（依赖 %r1，留在后面）
st  [y], %r2;        // uses %r1: stays behind（依赖 %r1，留在后面）
st  [z], 1;          // independent: may run first（独立，可提前执行）
```

这一修补立刻撞上了同一堵墙（Slide 58）：**Problem: No Thin Air**！要精确刻画哪些后续指令“真正独立、可以提前到 UB 之前”，等价于解决 PTX 层的语义依赖问题——与 No-Thin-Air 完全同构。

### 5.3 破局曙光：下沉至 SASS 层（Slide 59）

讲者指出了一个极具硬件洞见的出路——**Hope: SASS**：

```text
  PTX  ──► [ ptxas：重排、优化 ] ──►  SASS  ──► [ GPU：按序发射、无推测执行 ]
```

在最终生成的 **SASS** 机器码层级：
1. **所有编译器优化与指令重排已经完成**；
2. **GPU 硬件按程序序发射 Warp 指令，且不做 CPU 式的乱序推测执行（runs in order, no speculation）**；
3. 因此，**前缀推理重新恢复有效（prefix reasoning works again）**，且**数据依赖彻底退化为纯语法依赖（dependencies become syntactic）**！
4. **唯一的现实障碍**：SASS 指令集并未获得 NVIDIA 的完整公开文档化（not fully documented）。

---

## 六、未来展望与开源参考（Slides 60–61）

团队规划了下一阶段的四大演进方向（Slide 60）：

1. **未定义行为（Undefined behavior）**：实现完整的 UB-freedom 证明，大概率下沉至 **SASS 层** 落地；
2. **指令集覆盖率（Coverage）**：补齐 PTX ISA 的其余指令与特性；
3. **验证规模化（Scale）**：提升自动化程度、沉淀可复用 Lean 引理库，并直接对接真实编译器（`nvcc`/`triton`）产物；
4. **多硬件平台（Hardware）**：将同一套形式化方法论推广至 **AMD GPU、Google TPU 与 AWS Trainium** 等加速器 ISA。

**公开论文与工程博客（Slide 61）**：
- Paper：`arxiv.org/abs/2611.04447`
- Blog：`sf-tensor.com/engineering/formalizing-ptx`

---

## 七、附录：现代 Hopper/Blackwell 原语在 Lean PTX 模型中的建模（Slides 62–67）

附录详细揭示了团队如何仅靠极简的公理化 + 预言机框架，就把最棘手的现代 GPU 异步与跨线程原语全部纳入统一的形式化体系中。

### 7.1 代理与代理围栏（Proxies and Fences，Slide 63）

在 PTX 内存模型中，**每一个内存事件都携带一个代理标签（proxy tag）**：`generic`、`async` 或 `tensormap`。不同代理通道之间的访存天然不具备跨代理排序保证：

```text
  【有代理围栏（WITH A FENCE）】
  async write (bulk copy) ──► proxy fence ──► generic read (ld)
  （因果路径完整建立：The causality path requires a fence）

  【无代理围栏（WITHOUT）】
  async write (bulk copy) ······ ✗ ······ generic read (ld)
  （跨代理无序：no ordering across proxies）
```

### 7.2 异步拷贝与 TMA（Async copies and TMA，Slide 64）

对于 `cp.async` 与 TMA 批量张量拷贝，拷贝数据本身执行的读源地址与写目的地址事件**并不位于发射线程的程序序（`po`）中**（*Async ops are not in program order (po)*）：

```text
  ISSUING THREAD（发射线程）                 THE COPY（异步拷贝代理）
  ┌──────────────────┐                      ┌──────────────────┐
  │ issue cp.async   │ ───────────────────► │ reads source     │
  └────────┬─────────┘                      └────────┬─────────┘
           │ po                                      │
           ▼                                         ▼
  ┌──────────────────┐                      ┌──────────────────┐
  │ wait returns     │ ◄─── completion ──── │ writes dest      │
  └────────┬─────────┘                      └──────────────────┘
           │ po
           ▼
  ┌──────────────────┐
  │ ld destination   │
  └──────────────────┘
```

发射线程通过 `issue` 触发异步拷贝后，必须经过显式的完成同步（`wait returns` / `mbarrier` 完成机制 + 必要的代理围栏），才能把异步拷贝的 `writes destination` 纳入后续 `ld destination` 的因果可见链中。

### 7.3 WGMMA（`wgmma.mma_async`，Slide 65）

Hopper 的异步 Warp Group 矩阵乘指令 `wgmma.mma_async` 同样通过**受约束的预言机**优雅建模（*Output values come from the outside world*）：

- `wgmma.mma_async` 写回的结果寄存器取自预言机值（`result registers = oracle values`）；
- **若核函数严格遵守 ISA 要求的同步协议**（例如 `wgmma.fence.sync.aligned`、commit/wait group 等）：模型将预言机输出约束为精确矩阵乘加结果 $= A \cdot B + C$；
- **若未遵守同步协议**：预言机值**完全不受约束（unconstrained）**——因此任何试图证明核函数输出正确的 Lean 证明都会立即卡死失败（*proofs can't rely on it*），从而倒逼核函数必须先证同步合规！

### 7.4 Warp Shuffle（Slide 66）

Warp 级寄存器洗牌指令（`shfl.sync`）同样无需复杂的锁步执行模型即可纳入预言机框架：

```text
  Lane:   0    1    2    3    4    5    6    7   ...
  输入:  a0   a1   a2   a3   a4   a5   a6   a7   (每条 lane 记录自身输入)
  输出:  o0   o1   o2   o3   o4   o5   o6   o7   (每条 lane 接收预言机值)
```

所有参与同一次同步洗牌的 lane 构成一个**配对集合（Matched set）**：公理要求集合中每一条 lane 接收到的预言机输出 $o_i$，必须严格等于其目标伙伴 lane（partner lane）所记录的输入 $a_{\text{partner}(i)}$。

### 7.5 多核函数流水线（Multi-kernel Pipelines，Slide 67）

依托第 4.5 节引入的**终态观测读 $R_{\text{obs}}$**，多个串联核函数的端到端证明（如 MoE 三阶段核函数）可以实现无缝组合：

```text
  ┌──────────────┐   observed output   ┌──────────────┐   observed output   ┌──────────────┐
  │   KERNEL 1   │ ══════════════════► │   KERNEL 2   │ ══════════════════► │   KERNEL 3   │
  │   routing    │  = initial memory   │   experts    │  = initial memory   │   combine    │
  └──────────────┘                     └──────────────┘                     └──────────────┘
```

前一个核函数定理证明出的“观测终态内存（observed output）”直接作为下一个核函数定理的前置条件与“初始内存（initial memory）”，从而在不把整个多核应用塞进单张超大事件图的前提下，完成模块化、可组合的系统级端到端正确性证明。
