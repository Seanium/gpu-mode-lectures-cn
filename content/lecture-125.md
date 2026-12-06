本讲为 **GPU MODE 第 125 讲**，由 **The San Francisco Tensor Company** 主讲，主题为《在 Lean 中形式化 PTX：证明 GPU 核函数正确性》（*Formalizing PTX in Lean: Proving GPU kernel correctness*）。全讲共 67 页幻灯片，依次涵盖形式化验证动机与 PTX 选型、结构化子集方法的能力边界、Megakernel 与动态工作负载对既有假设的冲击、基于公理化弱内存模型与预言机的 Lean 4 PTX 形式化建模及实证结果、凭空取值与未定义行为的开放难题，以及代理围栏、异步 TMA、WGMMA、Warp Shuffle 与多核流水线的形式化附录。

---

## 一、引言与动机：形式化证明与 PTX 选型（Slides 01–05）

### Slide 01 · 封面：在 Lean 中形式化 PTX

![Slide 01：在 Lean 中形式化 PTX：证明 GPU 核函数正确性](/assets/slides/lecture-125/slide-01.jpg)

- **系列标识**：GPU MODE
- **主标题**：在 Lean 中形式化 PTX（Formalizing PTX in Lean）
- **副标题**：证明 GPU 核函数正确性（Proving GPU kernel correctness）
- **机构标识**：The San Francisco Tensor Company
- **封面图示说明**：右侧展示了一个典型的公理化弱内存执行图，提前勾勒出全讲的核心数学对象。初始写事件 $W_0$ 通过一致性序边 `co`（蓝色虚线箭头）指向写事件 $W$；$W$ 经由同一线程内的程序序 `po` 到达屏障事件 $A_0$，$A_0$ 通过同步关系 `sw`（黑色实线箭头）指向另一线程的屏障事件 $A_1$，$A_1$ 再沿程序序 `po` 到达读事件 $R$。$W \xrightarrow{\text{po}} A_0 \xrightarrow{\text{sw}} A_1 \xrightarrow{\text{po}} R$ 路径上的灰色高亮带代表因果可见性路径，配合绿色实线读自关系 `rf` 边 $W \xrightarrow{\text{rf}} R$，保证读操作 $R$ 必然观测到 $W$ 写入的值。

### Slide 02 · 演讲路线图

![Slide 02：演讲路线图 Where we're going](/assets/slides/lecture-125/slide-02.jpg)

**我们将走向何方（Where we're going）**

幻灯片以一条从左向右的时间轴列出全讲六个主干部分，其中第 4 部分以加粗放大圆点标出为全文核心：

1. **为什么（Why）**：形式化证明的价值，以及为何选择 PTX 层（formal proofs, and why PTX）。
2. **结构化子集（Structured subsets）**：早期与近期验证器采用的做法（what earlier checkers do）。
3. **Megakernel（Megakernels）**：结构化假设在何处失效（where that breaks）。
4. **建模 PTX（Modelling PTX）**：内存模型与实际验证结果（memory model, results）——**全讲核心重点**。
5. **未定义行为（Undefined behavior）**：目前仍处于开放状态的难题（the part still open）。
6. **未来展望（Outlook）**：下一步演进方向（what comes next）。

### Slide 03 · 智能体写核时代：谁来检验正确性？

![Slide 03：智能体编写核函数，谁来检验它们](/assets/slides/lecture-125/slide-03.jpg)

**智能体负责编写核函数，谁来检验它们？（Agents write kernels. Who checks them?）**

幻灯片左右并列两张二维覆盖空间示意图，横轴为**输入空间**（`inputs →`），纵轴为**并发调度空间**（`schedules ↑`）：

- **左侧——测试（Tests）**：在二维平面中仅散布着 11 个离散黑点，说明测试本质上只能覆盖**有限个具体用例**（finitely many cases）。
- **右侧——证明（Proof）**：整个二维矩形区域被绿色完全填满，说明形式化证明覆盖**每一个输入与每一种并发调度**（every input, every schedule）。

### Slide 04 · 可信计算基：你必须信任什么

![Slide 04：可信计算基 What you have to trust](/assets/slides/lecture-125/slide-04.jpg)

**你必须信任什么（What you have to trust）**

图示将验证体系明确划分为左右两个信任边界：

| 信任层级 | 组成部件 | 关系与职责说明 |
| :--- | :--- | :--- |
| **需要信任（TRUSTED）** | **规约（Specification）** | 定义核函数在数学上应当计算的预期结果 |
| **需要信任（TRUSTED）** | **PTX 模型 + 打印器（PTX model + printer）** | Lean 中对 PTX 语义的形式化模型及其与实际 PTX 文本的对应输出层 |
| **需要信任（TRUSTED）** | **Lean 内核（Lean kernel）** | 负责机械校验证明正确性的核心类型检查器 |
| **无需信任（NOT TRUSTED）** | **LLM 编写的证明（LLM-written proof）** | 置于虚线框中，通过标注为 **checked by** 的箭头指向 **Lean kernel**——证明本身无需信任，必须由 Lean 内核逐条检验 |

### Slide 05 · 为什么选择在 PTX 层建模？

![Slide 05：为什么选择 PTX](/assets/slides/lecture-125/slide-05.jpg)

**为什么选择 PTX？（Why PTX?）**

图示展示了 GPU 编译栈的漏斗结构：

- **上游多前端**：左侧排列 `CUDA C++`、`Triton`、`CuTe DSL` 及 `...` 等多个前端语言框，所有箭头汇入中间的粗实线框 **PTX**。
- **中间层 PTX**：标注为**最低的公开文档化层级**（lowest documented level）。
- **下游后端 SASS**：从 **PTX** 经由标注为 `ptxas` 的箭头指向右侧虚线框 **SASS**，标注为**GPU 实际执行的机器码**（what the GPU runs）。

**核心结论**：只需建模这一个层级，即可覆盖其上所有语言（Model one level, cover every language above it.）。

---

## 二、结构化子集：GPU 验证的十年范式与边界（Slides 06–09）

### Slide 06 · GPU 验证的十年演进

![Slide 06：GPU 验证的十年演进 A decade of GPU verification](/assets/slides/lecture-125/slide-06.jpg)

**GPU 验证的十年历程（A decade of GPU verification）**

幻灯片沿水平时间轴将 GPU 形式化验证划分为三个演进阶段：

| 时间节点 | 阶段目标 | 代表工作 | 建模层级与核心技术 |
| :--- | :--- | :--- | :--- |
| **2012 起（2012 →）** | **无数据竞争（Race-freedom）** | GPUVerify、Faial | 面向 CUDA / OpenCL 源码（CUDA / OpenCL source） |
| **2025–26** | **结构化等价（Structured equivalence）** | Volta、SentryWard | 面向 PTX 层，采用符号执行（PTX, symbolic execution） |
| **当下（now）** | **完整语义（Full semantics）** | 本讲工作（this talk） | 在 Lean 中完整形式化 PTX（PTX, formalized in Lean） |

### Slide 07 · 结构化验证器的三步套路

![Slide 07：既有验证器的三步配方 Their recipe](/assets/slides/lecture-125/slide-07.jpg)

**他们的通用配方（Their recipe）**

图示呈现了一个由三个步骤串联而成的验证流水线：

1. **限制为结构化核函数**（Restrict to structured kernels）
2. **证明无数据竞争**（Prove race-free）
3. **对单一调度执行符号执行**（Symbolically execute one schedule）

底部给出这套套路赖以成立的核心逻辑前提：

$$\text{无数据竞争（Race-free）} \implies \text{每一种调度都产生相同的输出（every schedule gives the same output）}$$

### Slide 08 · “结构化”假设排除了哪些特性？

![Slide 08：结构化假设排除了什么](/assets/slides/lecture-125/slide-08.jpg)

**“结构化”排除了什么（What "structured" rules out）**

幻灯片通过对比表列出 **Volta** 与 **SentryWard** 对四类现代 GPU 关键特性的支持状况：

| 核函数特性 | Volta | SentryWard |
| :--- | :---: | :---: |
| **数据依赖控制流（Data-dependent control flow）** | $\times$ | $\times$ |
| **异步操作（Asynchronous ops：TMA、`mbarrier`）** | $\times$ | $\checkmark$ |
| **通用原子操作（General atomics）** | — | $\times$ |
| **弱内存与围栏（Weak memory, fences）** | $\times$ | $\times$ |

图例说明：$\checkmark$ 表示**已处理**（handled），$\times$ 表示**超出范围**（out of scope），— 表示**未讨论**（not discussed）。

### Slide 09 · 永远还有下一个新模式

![Slide 09：永远还有下一个模式 Always one more pattern](/assets/slides/lecture-125/slide-09.jpg)

**永远还有下一个模式（Always one more pattern）**

图示刻画了结构化子集方法的根本困境：

- 中央白框标示为 **structured model**，下方注明**我们此前的做法**（our previous approach）。
- 在该方框的四个角落上，不断打着各种临时补丁式扩展标签：`+ warp barriers`（Warp 屏障）、`+ mma.sync`（矩阵乘加同步指令）、`+ cp.async`（异步拷贝）、`+ mbarrier`（异步屏障）。
- 右侧由一条虚线箭头引向虚线框 **megakernels ?**，说明每当硬件或核函数工程出现新范式时，修补结构化子集模型就会疲于奔命。

---

## 三、Megakernel 与动态工作负载（Slides 10–11）

### Slide 10 · Megakernel：单个核函数与动态工作队列

![Slide 10：Megakernel 单个核函数与工作队列](/assets/slides/lecture-125/slide-10.jpg)

**Megakernel：单个核函数，一条工作队列（Megakernel: one kernel, a queue of work）**

图示描绘了持久化 Megakernel 的运行时动态任务分发机制：

- **左侧全局计数器**：方框 `counter`，下方注释 **原子自增即出队**（`atomic increment = pop`）。
- **上方工作队列（WORK QUEUE）**：包含 6 个任务槽位，其中 `item 0`、`item 1`、`item 2` 为已被认领的白色方块，`item 3`、`item 4`、`item 5` 为尚未分配的灰色方块。
- **下方线程块（CTA）动态认领关系**：箭头交叉指向不同任务——**CTA 0** 指向 `item 1`，**CTA 1** 指向 `item 0`，**CTA 2** 指向 `item 2`。

**核心结论**：究竟由哪个 CTA 获取哪一项任务，完全在**运行时动态决定**（Who gets which item is decided at run time.）。

### Slide 11 · 其他场景中的同类难题

![Slide 11：其他场景中的同类难题 Same problem elsewhere](/assets/slides/lecture-125/slide-11.jpg)

**其他地方存在完全相同的问题（Same problem elsewhere）**

幻灯片左右并列展示了两个在现代 GPU 核函数中极为常见、同样打破静态结构假设的模式：

- **左侧——获取-释放同步（Acquire–release）**：
  - 图示中 `T0` 以实线箭头指向 `flag`（写入标志位），`T1` 以虚线箭头指向 `flag`（轮询读取标志位）。
  - 说明：**等待另一个线程设置标志位**（wait on a flag another thread sets）。
- **右侧——混合专家模型（Mixture of Experts）**：
  - 代码框展示动态循环边界：
    ```c
    for (i = 0; i < n; i++)
    ```
    下方注释：`n = tokens routed here`（`n` 等于路由到当前专家的 token 数量）。
  - 说明：**循环上界来自运行时路由结果**（loop bounds come from routing）。

---

## 四、在 Lean 中建模 PTX：核心理念与小步操作语义的失败（Slides 12–18）

### Slide 12 · 章节宣言：不要限制核函数，而要形式化机器

![Slide 12：不要限制核函数，而要形式化机器](/assets/slides/lecture-125/slide-12.jpg)

> **不要限制核函数。去形式化机器本身。**
> （Don't restrict the kernels. Formalize the machine.）

本页为第四部分首节（Modelling PTX · the idea）的转场标题页，点明整项工作的第一性原理：与其把核函数裁剪进不断破碎的“结构化子集”，不如直接在定理证明器中忠实形式化底层 PTX 抽象机。

### Slide 13 · 先形式化，再推理

![Slide 13：先形式化，再推理 Formalize, then reason](/assets/slides/lecture-125/slide-13.jpg)

**先形式化，再推理（Formalize, then reason）**

图示给出了基于机器模型的端到端验证架构：

1. **三项输入**（左侧三个方框）：
   - **核函数（Kernel (PTX)）**
   - **启动配置（Launch configuration）**
   - **初始内存（Initial memory）**
2. **PTX 形式化模型（Model of PTX）**：接收上述三项输入，刻画机器语义。
3. **所有允许的执行集合（all allowed executions）**：以虚线圆圈内散布多个黑点表示该模型允许的全部合法执行。
4. **全称正确性目标（右侧方框）**：
   $$\forall\ \text{execution}:\ \text{output} = \text{spec}$$
   即对模型允许的每一条执行，最终输出都严格等于数学规约。

### Slide 14 · PTX：虚拟汇编语言

![Slide 14：PTX 虚拟汇编示例](/assets/slides/lecture-125/slide-14.jpg)

**PTX：虚拟汇编（PTX: virtual assembly）**

左侧代码框给出一个简化版向量仿射变换 $y = \alpha \cdot x + \beta$（每线程处理一个元素）的 PTX 代码片段（图中将 `ld.global.f32`、`fma.rn.f32`、`st.global.f32` 加粗突出）：

```ptx
mov.u32       %r1, %tid.x;         // i   = threadIdx.x
mul.wide.u32  %rd3, %r1, 4;        // off = 4 * i
add.u64       %rd4, %rd1, %rd3;    // px  = x + off
ld.global.f32 %f3, [%rd4];         // xi  = x[i]
fma.rn.f32    %f4, %f1, %f3, %f2;  // yi  = α * xi + β
add.u64       %rd5, %rd2, %rd3;    // py  = y + off
st.global.f32 [%rd5], %f4;         // y[i] = yi
ret;
```

- **底部注释**：$y = \alpha \cdot x + \beta$，每线程一个元素（简化版）（`y = α·x + β, one element per thread (simplified)`）。
- **右侧三类基础语法要素**：
  - **寄存器（Registers）**：`%r1`、`%rd4`、`%f3`
  - **内存访存（Memory）**：`ld`、`st`
  - **算术运算（Arithmetic）**：`add`、`mul`、`fma`

### Slide 15 · CUDA 到 PTX 的对照映射

![Slide 15：CUDA 到 PTX 的常见指令映射](/assets/slides/lecture-125/slide-15.jpg)

**CUDA → PTX**

幻灯片列出常见 CUDA 语法结构到 PTX 虚拟指令的直接对应关系：

| CUDA | | PTX |
| :--- | :---: | :--- |
| `a + b` | $\to$ | `add` |
| `a * b + c` | $\to$ | `fma` |
| `x[i]` | $\to$ | `ld / st` |
| `if (...)` | $\to$ | `setp, then @p bra` |
| `__syncthreads()` | $\to$ | `bar.sync 0` |
| `atomicAdd(...)` | $\to$ | `atom.add` |

### Slide 16 · 尝试一：非确定性小步操作语义（机器状态视图）

![Slide 16：尝试一 非确定性小步操作语义 调度器与共享内存](/assets/slides/lecture-125/slide-16.jpg)

**尝试一：非确定性小步语义（Attempt 1: Nondeterministic Small Step Semantics）**

图示展示最直觉的并发操作语义建模方式——全局单步交错执行模型：

- **顶部调度器（scheduler）**：标注为**任意挑选一个就绪线程**（picks any ready thread）。调度器以虚线箭头指向就绪线程 `T0`、`T1`、`T3`、`T5`，并以实线黑箭头选中当前执行步的线程 `T2`。
- **中部线程状态（threads）**：
  - `T0`：`pc = 4`，`add %r2, %r1`
  - `T1`：`pc = 9`，`ld %r1, [y]`
  - `T2`（高亮选中）：`pc = 7`，`st [x], 1`——直接沿黑色实线箭头写入下方全局内存的 `x` 槽位
  - `T3`：`pc = 2`，`setp.lt %p`
  - `T4`（灰显，标注 `blocked`）：`pc = 5`，`bar.sync 0`（因屏障阻塞，不可被调度）
  - `T5`：`pc = 11`，`ld %r3, [x]`
- **底部共享全局内存（memory）**：数组与变量单元依次为 `a[0] = 3`、`a[1] = 8`、`a[2] = 1`、`x = 1`（高亮更新）、`y = 5`、`flag = 0`、`out = 0`、`...`。

### Slide 17 · 尝试一：非确定性小步操作语义（调度树与读最新写）

![Slide 17：尝试一 调度树与单一交错执行示例](/assets/slides/lecture-125/slide-17.jpg)

**尝试一：非确定性小步语义（Attempt 1: Nondeterministic Small Step Semantics）**

幻灯片左右两图说明该交错模型下的推理形式及隐含前提：

- **左侧调度树**：标注**每一种调度**（every schedule）从根节点出发按线程分支（`T0`、`T1`、`T2` 等逐层展开），所有叶子节点均标注绿色对勾，对应**正确输出**（correct output）。图中加粗标出一条具体路径 `T1 → T0 → ...`。
- **右侧单条调度示例（one schedule）**：
  1. `T1`：`st [x], 1`
  2. `T0`：`add %r2, %r2, 1`
  3. `T2`：`st [x], 2`
  4. `T0`：`ld %r1, [x] → 2`

右侧绿色弧线箭头从第 4 步的 `ld %r1, [x] → 2` 回指到第 3 步的 `st [x], 2`，标注为**对 x 的最新一次写入**（latest write to x）。这正是顺序一致性（SC）交错语义的核心隐含假设。

### Slide 18 · 先写后读一定成立吗？

![Slide 18：先写后读在小步交错语义下为何失效](/assets/slides/lecture-125/slide-18.jpg)

**先写，然后读？（Write, then read?）**

幻灯片揭示了小步交错语义（顺序一致性）在真实 GPU 硬件与编译器面前的两大崩溃原因：

- **左侧框——单条交错调度下的天真预期（one schedule）**：
  1. `T0`：`st [x], 1`
  2. `T1`：`ld %r1, [x] → 1`
  在交错语义中，既然第 1 步先写后第 2 步再读，读到的值必然是 `1`。
- **右侧框 ①——写入可能尚未可见（The write may not be visible yet）**：
  - `T0` 执行 `st [x], 1` 后，经虚线标注 `not visible yet`（尚未对其他线程可见）；
  - `T1` 执行 `ld %r1, [x] → 0`，仍然读到旧值 `0`（例如写入仍停留在写缓冲区或私有缓存中）。
- **右侧框 ②——编译器可能重排指令（The compiler may reorder them）**：
  - **源码书写顺序（as written）**：先 `st [x], 1`，后 `ld %r1, [x]`；
  - 经两条交叉箭头变换为**编译后顺序（as compiled）**：先 `ld %r1, [x]`，后 `st [x], 1`。

结论：非确定性小步交错语义过强，无法覆盖真实 GPU 与 `ptxas` 允许的弱内存行为。

---

## 五、形式化 PTX 内存模型（Slides 19–31）

### Slide 19 · 章节标题：形式化 PTX 内存模型

![Slide 19：章节标题 形式化 PTX 内存模型](/assets/slides/lecture-125/slide-19.jpg)

> **形式化 PTX 内存模型**
> （Formal PTX Memory Model）

本页为公理化内存模型专题的引导标题页，正式从操作语义转向基于执行图关系的公理化 PTX 内存一致性模型。

### Slide 20 · 这条加载指令能返回什么值？

![Slide 20：这条加载指令能返回什么值](/assets/slides/lecture-125/slide-20.jpg)

**这条加载指令能返回什么值？（What can this load return?）**

页面中央展示单条 PTX 全局加载指令，目的寄存器 `%r1` 被圆圈圈出，上方标有大号问号 `?`：

```ptx
ld.global.u32 %r1, [x];
```

下方说明：**内存模型回答的正是这个问题**（The memory model answers exactly this.）。

### Slide 21 · 有时允许返回多个值

![Slide 21：无同步约束时允许返回多个值](/assets/slides/lecture-125/slide-21.jpg)

**有时不止一个值（Sometimes more than one value）**

初始状态：`x = 0 initially`。

- **THREAD 0**：
  ```ptx
  st.relaxed.gpu.global.u32 [x], 1;
  ```
- **THREAD 1**：
  ```ptx
  ld.relaxed.gpu.global.u32 %r, [x];
  ```

允许的读值集合：

$$r \in \{0, 1\}$$

下方说明：**两个值都被允许。没有任何机制对这两个线程排序。**（Both are allowed. Nothing orders the two threads.）

### Slide 22 · 它是弱内存模型

![Slide 22：Store Buffering 测试展示 PTX 的弱内存特性](/assets/slides/lecture-125/slide-22.jpg)

**它是弱的（It's weak）**

幻灯片展示经典的 Store Buffering（SB）试金石程序，初始状态 `x = y = 0 initially`：

- **THREAD 0**：
  ```ptx
  st [x], 1;
  ld r0, [y];
  ```
- **THREAD 1**：
  ```ptx
  st [y], 1;
  ld r1, [x];
  ```

右侧真值表对比了各种读值结果 `(r0, r1)` 能否由某种线程交错执行（`some interleaving?`）解释：

| `(r0, r1)` | 存在某种交错调度？（`some interleaving?`） |
| :--- | :--- |
| `(1, 1)` | 是（yes） |
| `(0, 1)` | 是（yes） |
| `(1, 0)` | 是（yes） |
| **`(0, 0)`** | **否，但 PTX 允许它（no, yet PTX allows it）** |

**核心定义**：**弱内存模型允许出现任何线程交错都无法解释的执行结果**（Weak: allows outcomes no interleaving explains.）。

### Slide 23 · 执行图构造第 1 步：事件（Events）

![Slide 23：执行图中的基本事件节点](/assets/slides/lecture-125/slide-23.jpg)

**事件（Events）**

从本页起至第 29 页，幻灯片以一段带屏障同步的跨线程消息传递程序为例，逐步搭建公理化执行图：

```ptx
@p0 st.global.u32 [x], 1;
    bar.sync 0;
@p1 ld.global.u32 r, [x];
```

- 注释：`p0: thread 0 · p1: thread 1`（`p0` 仅在线程 0 为真，`p1` 仅在线程 1 为真）。
- 右侧图中的 5 个圆圈事件节点：
  - **初始写事件** $W_0$：标注 `x = 0`；
  - **THREAD 0 列**：写事件 $W$（标注 `st [x], 1`）与屏障到达事件 $A_0$（标注 `bar.sync`）；
  - **THREAD 1 列**：屏障到达事件 $A_1$（标注 `bar.sync`）与读事件 $R$（标注 `ld r, [x]`）。

### Slide 24 · 执行图构造第 2 步：程序序（po）

![Slide 24：执行图加入程序序 po 边](/assets/slides/lecture-125/slide-24.jpg)

**程序序（Program order (po)）**

在相同的三行代码（注释 `p0: thread 0 only · p1: thread 1 only · x = 0 initially`）基础上，引入第一类关系边：

- **图例新增**：灰色实线箭头 `po` —— **同一线程中的先后顺序**（`then (same thread)`）。
- **图中新增边**：
  - 在 THREAD 0 中添加 $W \xrightarrow{\text{po}} A_0$；
  - 在 THREAD 1 中添加 $A_1 \xrightarrow{\text{po}} R$。

### Slide 25 · 执行图构造第 3 步：一致性序（co）

![Slide 25：执行图加入一致性序 co 边](/assets/slides/lecture-125/slide-25.jpg)

**一致性序（Coherence (co)）：写操作的顺序（order of writes）**

在已有节点与 `po` 边的基础上，引入第二类关系边：

- **图例**：
  - 灰色实线箭头 `po`：同一线程先后顺序（`then (same thread)`）；
  - 蓝色虚线箭头 `co`（新增）：**被覆盖写**（`overwritten by`）。
- **图中新增边**：从初始写 $W_0$ 指向线程 0 的写操作 $W$ 的蓝色虚线箭头 $W_0 \xrightarrow{\text{co}} W$，表示 $W$ 在同一地址 `x` 的写全序中位于初始写 $W_0$ 之后。

### Slide 26 · 执行图构造第 4 步：同步关系（sw）与因果序（causality）

![Slide 26：同步关系 sw 与因果可见性路径 causality](/assets/slides/lecture-125/slide-26.jpg)

**同步关系（Synchronizes-with (sw)）→ 因果性（causality）**

在已有边的基础上，引入跨线程同步边及由此派生的因果可见性：

- **图例新增**：
  - 黑色实线箭头 `sw`：**释放/同步给**（`releases`）；
  - 粗灰色高亮带 `causality`：**对……可见**（`is visible to`）。
- **图中变化**：
  - 线程 0 的屏障事件 $A_0$ 通过黑色实线箭头 `sw` 指向线程 1 的屏障事件 $A_1$（$A_0 \xrightarrow{\text{sw}} A_1$）；
  - 路径 $W \xrightarrow{\text{po}} A_0 \xrightarrow{\text{sw}} A_1 \xrightarrow{\text{po}} R$ 被粗灰色高亮带串联起来，下方加粗标注：**W 对 R 可见**（`W is visible to R`）。

### Slide 27 · 执行图构造第 5 步：读自关系（rf）候选

![Slide 27：读操作 R 的两个候选读自来源 rf](/assets/slides/lecture-125/slide-27.jpg)

**R 从哪里读值？（Where did R read from?）**

引入读自关系边，探讨读操作 $R$ 究竟可能读取哪个写事件的值：

- **图例新增**：绿色实线箭头 `rf` —— **被……读取**（`read by`）。
- **图中两条绿色虚线候选边**（均标注 `rf ?`）：
  1. $W_0 \xrightarrow{\text{rf ?}} R$（读到初始值 `0`）；
  2. $W \xrightarrow{\text{rf ?}} R$（读到线程 0 写入的新值 `1`）。

### Slide 28 · 反证假设：若 R 读到了初始值

![Slide 28：反证法假设 R 读到初始值导致 fr 与因果性冲突](/assets/slides/lecture-125/slide-28.jpg)

**假设 R 读到了初始值……（Suppose R read the initial value...）**

通过反证法排除 $W_0 \xrightarrow{\text{rf}} R$：

- **图例新增**：红色虚线箭头 `fr`（from-read）—— **看到了比某写更旧的值**（`saw something older than`）。
- **推导过程**：
  1. 假设存在绿色虚线边 $W_0 \xrightarrow{\text{rf (assumed)}} R$；
  2. 已知存在一致性序 $W_0 \xrightarrow{\text{co}} W$；
  3. 由此导出红色虚线边 $R \xrightarrow{\text{fr}} W$（数学上 $\text{fr} = \text{rf}^{-1} ; \text{co}$），图中红色文字注明：**R 看到了比 W 更旧的东西**（`R saw something older than W`）；
  4. 然而灰色因果路径已经确立了 **W 对 R 可见**（`W is visible to R`）；
  5. 图中红色加粗结语：**两者不能同时成立**（`Both can't hold.`）——因为 $W \xrightarrow{\text{causality}} R \xrightarrow{\text{fr}} W$ 构成了违反因果公理的矛盾环。

### Slide 29 · 矛盾导出唯一结论：r = 1

![Slide 29：导出矛盾从而严格证明 r 等于 1](/assets/slides/lecture-125/slide-29.jpg)

**矛盾 ⇒ r = 1（Contradiction ⇒ r = 1）**

排除 $W_0 \xrightarrow{\text{rf}} R$ 后，只剩下唯一合法的读自边：

- 图中绿色实线箭头 `rf` 从 $W$ 指向 $R$（$W \xrightarrow{\text{rf}} R$）；
- 在节点 $R$ 右侧加粗标出最终结论：**$r = 1$**。

整个推演完全不依赖任何全局交错时间线，仅凭公理化图关系即严格证明了该核函数的结果。

### Slide 30 · 其余内存模型公理一览

![Slide 30：PTX 内存模型的其余核心公理与暂留项](/assets/slides/lecture-125/slide-30.jpg)

**其余公理（The other axioms）**

幻灯片左侧以黑色竖线列出当前模型纳入的四条核心公理，右侧以虚线框列出**暂时省略、稍后详述**（`LEFT OUT (MORE LATER)`）的两条公理：

- **已形式化的核心公理**：
  - **一致性（Coherence）**：对同一内存位置的所有写操作具有一致的顺序（writes to one location are consistently ordered）。
  - **原子性（Atomicity）**：任何操作都不能插入到一次读-改-写（RMW）原子操作的中间（nothing slips inside a read-modify-write）。
  - **单地址顺序一致性（SC-per-location）**：孤立观察单个内存地址时，其行为看起来是顺序一致的（one location, on its own, looks sequential）。
  - **因果性（Causality）**：不能越过一个已对你可见的写操作去读取更旧的值（you can't read past a visible write）。
- **暂时省略（LEFT OUT — MORE LATER）**：
  - **禁止凭空取值（No-thin-air）**：每个值都需要有真实来源（values need a real origin）。
  - **顺序一致围栏（Fence-SC）**：所有 `fence.sc` 指令构成全序（`fence.sc` are totally ordered）。

### Slide 31 · 过渡页：PTX 内存模型小结

![Slide 31：PTX 内存模型小节过渡页](/assets/slides/lecture-125/slide-31.jpg)

本页为 **Modelling PTX · memory model** 子节结束后的过渡留白页（底部导航栏高亮 `Modelling PTX · memory model`，右下角为 The San Francisco Tensor Company 标识），用于承接下文从公理化内存模型过渡到预言机单线程语义（`Modelling PTX · oracles`）的衔接讨论。

---

## 六、预言机（Oracles）解耦与实际验证成果（Slides 32–44）

### Slide 32 · 内存模型是事后判定的

![Slide 32：公理化内存模型是事后判定的流程](/assets/slides/lecture-125/slide-32.jpg)

**内存模型是事后判定的（The memory model is after-the-fact）**

图示为一个三阶段单向流水线：

$$\text{每个线程产生的事件（events of every thread）} \longrightarrow \text{内存模型（memory model）} \longrightarrow \text{允许的加载返回值（allowed load values）}$$

公理化内存模型并不是在指令逐条执行时动态决定读值的，而是拿到**全部线程的完整事件集**之后，事后校验哪些加载返回值是合法的。

### Slide 33 · 鸡生蛋还是蛋生鸡的循环依赖

![Slide 33：内存模型、加载值、控制流与发出事件之间的循环依赖](/assets/slides/lecture-125/slide-33.jpg)

**先有鸡还是先有蛋（Chicken and egg）**

图示以四个节点构成一个闭合有向环，中央是一个大号灰色问号 `?`：

1. **内存模型**（memory model）$\to$ 决定**加载返回值**（load values）；
2. **加载返回值**（load values）$\to$ 决定数据依赖的**控制流**（control flow）；
3. **控制流**（control flow）$\to$ 决定线程最终**发出的事件**（events emitted）；
4. **发出的事件**（events emitted）$\to$ 又反过来作为**内存模型**（memory model）的输入。

在包含数据依赖控制流（如 Megakernel 工作队列、MoE 路由循环、自旋等待）的核函数中，事件集合在知道读值之前无法预先确定，从而产生定义上的循环依赖。

### Slide 34 · 线程 + 预言机 = 确定性顺序程序

![Slide 34：利用预言机将单线程执行解耦为确定性顺序解释器](/assets/slides/lecture-125/slide-34.jpg)

**线程 + 预言机 = 顺序程序（Thread + oracle = sequential program）**

图示展示了打破上述循环的经典解法——为每个线程配备一个**预言机**（Oracle）：

- **顶部预言机序列（ORACLE: ONE VALUE PER LOAD）**：方格纸带依次存放预猜值 `0`、`7`、`1`、`...`，通过标注为 $o(k)$ 的箭头向解释器提供第 $k$ 次加载的返回值。
- **中部解释器（interpreter）**：维护纯本地状态 $\text{state} = (\text{pc}, \text{registers}, k)$，不访问任何共享内存。
- **右侧发出的事件流（EVENTS EMITTED）**：依次产出确定性的事件列表 `R x = 0`、`W y = 1`、`R z = 7`。
- **核心性质**：**完全确定性**（Deterministic.）。
- **参考文献脚注**：Batty et al., *"Mathematizing C++ concurrency"*, POPL 2011。

### Slide 35 · 每条指令如何更新解释器状态

![Slide 35：四类指令对解释器状态与事件流的影响表](/assets/slides/lecture-125/slide-35.jpg)

**一条指令对状态做了什么（What an instruction does to the state）**

顶部定义：`state = (pc, registers R, k)`，其中 `k: index of the next oracle answer`（下一条预言机答案的索引）。

| 指令类别 | 指令（`instruction`） | 寄存器状态 `registers R` | 程序计数器 `pc` | 预言机索引 `k` | 发出的事件 `event emitted` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **算术（ARITHMETIC）** | `add %r3, %r1, %r2` | `R[r3] ← R[r1] + R[r2]` | `pc + 1` | — | — |
| **分支（BRANCH）** | `@%p bra L` | — | `L if R[p], else pc + 1` | — | — |
| **存储（STORE）** | `st [x], %r1` | — | `pc + 1` | — | `Write(x, R[r1])` |
| **加载（LOAD，高亮行）** | `ld %r1, [x]` | `R[r1] ← o(k)` | `pc + 1` | `k + 1` | `Read(x, o(k))` |

底部总结：**在这些指令中，只有加载指令会询问预言机。其余全部是普通的顺序执行。**（Of these, only the load asks the oracle. The rest is ordinary sequential execution.）

### Slide 36 · 事后过滤：猜测是否符合内存模型？

![Slide 36：通过内存模型公理过滤预言机猜测的合法执行](/assets/slides/lecture-125/slide-36.jpg)

**这些猜测符合内存模型吗？（Do the guesses fit the memory model?）**

图示展示了两阶段“生成—过滤”语义的全局拼装：

- **左侧**：每个线程（`T0`、`T1`、`T2`）在各自预言机驱动下独立运行，各自产出一条事件轨迹（图中每列三个圆角矩形代表该线程发出的事件）。
- **中央判定框**：询问 **$\exists\ \text{rf}, \text{co}, \text{sw}\ ?$**，要求同时满足两条条件：
  1. 所有内存模型公理成立（`axioms hold`）；
  2. 每一个预言机猜测值都等于其所读自的写事件所写入的值（`every guess = the value of the write it reads from`）。
- **右侧分支结果**：
  - 满足条件（绿色实线箭头）$\to$ **保留：这是一次真实执行**（`keep: a real execution`）；
  - 不满足条件（灰色虚线箭头）$\to$ **丢弃**（`discard`）。

### Slide 37 · 解释器单步执行一览（含原子指令）

![Slide 37：解释器单步处理五类典型 PTX 指令的对照表](/assets/slides/lecture-125/slide-37.jpg)

**解释器的单步动作（One interpreter step）**

本页将原子读-改-写指令纳入单步对照表，总结五类代表性指令与预言机及事件流的交互方式：

| 指令（`instruction`） | 是否询问预言机（`asks oracle`） | 发出的事件（`emits`） |
| :--- | :---: | :--- |
| `add %r3, %r1, %r2` | — | 无（nothing） |
| `ld %r1, [x]` | **是（yes）** | `Read x` |
| `st [x], %r1` | — | `Write x` |
| `atom.add %r0, [c], 1` | **是（yes）** | 原子读 + 写 `c`（`Read + Write c (atomic)`） |
| `@%p bra L` | — | 无：仅移动 `pc`（`nothing: only pc moves`） |

### Slide 38 · 核函数的最终输出是什么？

![Slide 38：在无全局内存快照的事件图中如何定义核函数最终输出](/assets/slides/lecture-125/slide-38.jpg)

**核函数的输出是什么？（What's the kernel's output?）**

因为公理化模型中不存在“最后一张全局内存状态快照”，如何形式化定义核函数结束后的内存内容成为一个必须回答的问题：

- 代码框：`st.global.u32 [x], 1;`，下方注释 `x = 0 initially`。
- 左侧事件图：仅有初始写 $W_0$（`x = 0`）经 `co` 指向写事件 $W$（`x = 1`）。
- 右侧虚线框提问：**核函数结束后的 `x` 等于什么？**（`x after the kernel = ?`）。

### Slide 39 · 在核函数结束后添加合成观测读

![Slide 39：通过核函数结束后的合成观测读 R obs 精确刻画最终内存](/assets/slides/lecture-125/slide-39.jpg)

**我们在核函数之后添加一个读操作（We add a read after the kernel）**

图示给出了极具巧思的公理化定义——引入位于一切执行之后的合成观测读事件 $R_{\text{obs}}$（`synthetic read of x, after everything`）：

- **因果链条**：$W_0$（`x = 0`）经 `co` 指向 $W$（`x = 1`）；从 $W$ 出发，经由粗灰色因果可见性带依次穿过：
  $$W \xrightarrow{\text{po}} \text{thread end} \xrightarrow{\text{sw}} \text{kernel end} \xrightarrow{\text{sw}} R_{\text{obs}}$$
  下方加粗标注：**W 对 $R_{\text{obs}}$ 可见**（`W is visible to R obs`）。
- **反证验证**：若假设 $R_{\text{obs}}$ 从初始写 $W_0$ 读值（底部绿色虚线箭头 $W_0 \xrightarrow{\text{rf (assumed)}} R_{\text{obs}}$），则会结合 $W_0 \xrightarrow{\text{co}} W$ 导出顶部红色虚线箭头 $R_{\text{obs}} \xrightarrow{\text{fr}} W$，与 $W$ 对 $R_{\text{obs}}$ 可见构成因果矛盾。因此 $R_{\text{obs}}$ 必然读到 $W$ 写入的 `1`，自然且严密地定义了核函数的最终输出内存。

### Slide 40 · 端到端正确性定理

![Slide 40：端到端核函数正确性定理表述](/assets/slides/lecture-125/slide-40.jpg)

**核心定理（The theorem）**

幻灯片以一条简洁的全称量化定理总结最终在 Lean 中证得的核函数正确性陈述：

$$\begin{aligned}
&\forall\ \text{满足前置条件的启动配置（launch satisfying the preconditions）}, \\
&\forall\ \text{一致且完整的执行（consistent, complete execution）}: \\
&\quad \textbf{最终内存（final memory）} = \textbf{规约（spec）}
\end{aligned}$$

### Slide 41 · 通过过近似保证可靠性

![Slide 41：省略部分公理构成的过近似模型仍保持验证可靠性](/assets/slides/lecture-125/slide-41.jpg)

**通过过近似保证可靠性（Sound by over-approximation）**

图示以两个嵌套椭圆解释为何第 30 页省略 `No-thin-air` 与 `Fence-SC` 两条公理依然是逻辑可靠的：

- **内层白色实线椭圆**：**PTX 实际允许的执行集合**（`what PTX allows`）。
- **外层灰色虚线椭圆**：**我们的模型允许的执行集合**（`what our model allows`）。
- **两层之间的环形差集**：标注为**额外多允许的部分：省略了禁止凭空取值与 Fence-SC**（`extra: no-thin-air and Fence-SC dropped`）。

由于 $\text{PTX 允许的执行} \subseteq \text{模型允许的执行}$，只要在更宽松的外层模型中证明了所有执行都满足 $\text{output} = \text{spec}$，该结论就必然对内层所有真实 PTX 执行成立（过近似保持可靠性，仅可能牺牲少量完备性）。

### Slide 42 · 真实 GPU 核函数的 Lean 验证成果

![Slide 42：已验证的七类真实 GPU 核函数及其 Lean 证明代码行数](/assets/slides/lecture-125/slide-42.jpg)

**应用成果（Applications）**

幻灯片通过水平条形图展示了在 Lean 中已完成端到端正确性证明的七类核函数及其证明代码行数（`proof lines per kernel (Lean)`）：

| 核函数名称 | Lean 证明行数 |
| :--- | ---: |
| **Hopper 矩阵乘法（Hopper matmul (TMA + WGMMA)）** | **16,973** |
| **混合专家模型（Mixture of Experts (3 kernels)）** | **5,722** |
| **Ampere 分块矩阵乘法（Ampere tiled matmul）** | **5,418** |
| **FlashAttention** | **2,045** |
| **标量矩阵乘法（Scalar matmul）** | **1,923** |
| **逐元素核函数（Elementwise）** | **1,077** |
| **Megakernel** | **876** |

### Slide 43 · 附注：终止性问题

![Slide 43：自旋等待循环中的终止性问题](/assets/slides/lecture-125/slide-43.jpg)

**终止性（Termination）**（页脚标注 `Appendix`）

幻灯片给出一段典型的获取语义自旋等待循环，点明上述“对所有一致且完整的执行”定理尚未涵盖的活性/终止性问题：

```ptx
LOOP:
  ld.acquire.gpu.global.u32 %r1, [flag];
  setp.eq.u32 %p1, %r1, 0;
  @%p1 bra LOOP;        // spin until set
```

核心问题：**`%r1 = 1` 究竟会不会最终发生？**（`Will %r1 = 1 ever occur?`）——即在弱内存模型中，证明线程不会被无限期饿死、写操作最终一定变得可见，仍需额外的公平性/进展性假设。

### Slide 44 · 过渡页：验证成果小结

![Slide 44：验证成果小节过渡页](/assets/slides/lecture-125/slide-44.jpg)

本页为 **Modelling PTX · results** 子节结束后的过渡留白页（底部导航栏高亮 `Modelling PTX · results`，右下角为 The San Francisco Tensor Company 标识），用于衔接下一部分关于凭空取值与未定义行为的深度剖析。

---

## 七、凭空取值与未定义行为：尚待攻克的开放难题（Slides 45–59）

### Slide 45 · 章节标题：禁止凭空取值

![Slide 45：章节标题 No Thin Air](/assets/slides/lecture-125/slide-45.jpg)

> **禁止凭空取值**
> （No Thin Air）

本页开启第五部分（Undefined behavior），首先讨论弱内存模型理论中最棘手的难题之一——“凭空取值”（Out-of-Thin-Air, OOTA）及其与编译器优化的深层冲突。

### Slide 46 · 什么是凭空取值？

![Slide 46：经典的凭空取值双线程反例](/assets/slides/lecture-125/slide-46.jpg)

**凭空出现？（Out of thin air?）**

初始状态：`x = y = 0 initially`。

- **THREAD 0**：
  ```ptx
  ld %r1, [x]
  st [y], %r1
  ```
- **THREAD 1**：
  ```ptx
  ld %r2, [y]
  st [x], %r2
  ```

问题：**是否允许出现 `r1 = r2 = 42?`**

若缺少禁止凭空取值公理，仅靠预言机猜测与基础公理，线程 0 可以“猜”读到 `42` 并写入 `y`，线程 1 从 `y` 读到 `42` 并写回 `x`，恰好为线程 0 的猜测提供“自圆其说”的写来源——值 `42` 就这样凭空诞生了。

### Slide 47 · 禁止凭空取值公理：依赖与读不能成环

![Slide 47：依赖关系与读自关系不能形成环路](/assets/slides/lecture-125/slide-47.jpg)

**禁止凭空取值（No-thin-air）**

在同一双线程程序图上叠加两类红色有向边：

- **线程内依赖边 `dep`**：THREAD 0 内 `ld %r1, [x]` $\xrightarrow{\text{dep}}$ `st [y], %r1`；THREAD 1 内 `ld %r2, [y]` $\xrightarrow{\text{dep}}$ `st [x], %r2`。
- **跨线程读自边 `rf`**：`st [y], %r1` $\xrightarrow{\text{rf}}$ `ld %r2, [y]`，以及 `st [x], %r2` $\xrightarrow{\text{rf}}$ `ld %r1, [x]`。

这四条红色边闭合形成一个 $\text{dep} \cup \text{rf}$ 环。

**公理直觉**：**依赖关系加上读自关系不得形成环**（Dependencies + reads may not form a cycle.）。

### Slide 48 · 语法上的假依赖算不算依赖？

![Slide 48：乘以零的伪依赖在纸面上依然形成环路](/assets/slides/lecture-125/slide-48.jpg)

**这算一个依赖吗？（Is this a dependency?）**

将 THREAD 0 修改为引入恒为零的算术操作（初始状态 `x = y = 0 initially`）：

- **THREAD 0**：
  ```ptx
  ld  %r1, [x]
  mul %r2, %r1, 0  // always 0
  st  [y], %r2
  ```
- **THREAD 1**：
  ```ptx
  ld %r2, [y]
  st [x], %r2
  ```

图示依然用红色箭头标出了语法层面的 `dep` 边与跨线程 `rf` 边。

**核心困惑**：**在纸面上（语法层面）：这仍然是一个环。**（On paper: still a cycle.）

### Slide 49 · ptxas 常量折叠消除了依赖与环路

![Slide 49：ptxas 优化将乘零折叠并提前写操作从而消除环路](/assets/slides/lecture-125/slide-49.jpg)

**ptxas：%r2 恒为 0（ptxas: %r2 is always 0）**

初始状态：`x = y = 0 initially`。经 `ptxas` 优化编译后，代码变为：

- **THREAD 0（编译后，THREAD 0, AS COMPILED）**：
  ```ptx
  st [y], 0        // moved up（高亮：被提前）
  ld %r1, [x]
  ```
- **THREAD 1**：
  ```ptx
  ld %r2, [y]
  st [x], %r2      // 右侧保留黑色 dep 边
  ```

图中黑色水平箭头变为：`st [y], 0` $\to$ `ld %r2, [y]`，经 THREAD 1 的 `dep` 到达 `st [x], %r2`，再指向 `ld %r1, [x]`——这是一条无环的直线路径！

底部结语：
- **不再存在依赖，因此写操作可以先执行。**（No dependency left, so the store may run first.）
- **环消失了。**（**The cycle is gone.**）

这说明在允许编译器优化的 PTX 层，纯粹的语法依赖无法定义准确的“真正依赖”（即著名的“薄空气/语义依赖难题”）。

### Slide 50 · 章节标题：未定义行为

![Slide 50：章节标题 未定义行为 Undefined behavior](/assets/slides/lecture-125/slide-50.jpg)

> **未定义行为**
> （Undefined behavior）

本页切入第五部分的第二个核心开放难题：在弱内存与编译器重排背景下，如何严格定义并证明核函数**不含未定义行为**（UB-freedom）。

### Slide 51 · 未定义行为意味着任何事都可能发生

![Slide 51：非对齐 32 位全局内存加载触发未定义行为示意图](/assets/slides/lecture-125/slide-51.jpg)

**未定义 = 任何事都可能发生（Undefined = anything may happen）**

图示以一排 12 个连续字节槽位展示内存对齐规则，每 4 字节处画有加粗竖线，依次标出地址 `0x100`、`0x104`、`0x108`：

- **上方灰色圆角框**（横跨 `0x108` 起的 4 个字节）：**对齐的 u32 加载**（`aligned u32 load`），合法；
- **下方黑框**（起始于 `0x102`，横跨 `0x104` 边界至 `0x105`）：`ld.global.u32 at 0x102`，下方加粗标注：**不是 4 的倍数：未定义**（`not a multiple of 4: undefined`）。

### Slide 52 · 目标：证明未定义行为不会发生

![Slide 52：尝试证明未定义行为不会发生](/assets/slides/lecture-125/slide-52.jpg)

> **让我们来证明未定义行为不可能发生**
> （Let's prove UB can't occur）

提出直接目标：在形式化语义中建立“无未定义行为（UB-freedom）”的证明机制。

### Slide 53 · 思路一：考察执行前缀

![Slide 53：基于执行前缀验证地址对齐的示例](/assets/slides/lecture-125/slide-53.jpg)

**考察执行前缀（Considering execution prefixes）**

代码框展示两行顺序指令，第一行被灰色高亮并加侧注 **前缀：截至此处的每一条执行**（`prefix: every execution up to here`）：

```ptx
ld.global.u64 %rd1, [p];    // [p] holds 24
st.global.u64 [%rd1], %rd2; // aligned?
```

推导结论：

$$\checkmark\ 24 \bmod 8 = 0,\quad \text{因此该存储操作是对齐的（so the store is aligned.）}$$

在单线程或顺序执行直觉中，只要证明“到达潜在 UB 点之前的所有执行前缀都不可能触发 UB 条件”，似乎就能证明整个程序无 UB。

### Slide 54 · 双线程下的前缀陷阱

![Slide 54：双线程程序中基于前缀推理看起来安全的代码](/assets/slides/lecture-125/slide-54.jpg)

**双线程场景（Two threads）**

初始状态：`x = y = 0 initially`。

- **THREAD 0**：
  前两行被灰色框标为 `prefix`（前缀）：
  ```text
  r1 = load x
  if r1 == 1: UB
  store y, 1
  ```
- **THREAD 1**：
  ```text
  r2 = load y
  store x, r2
  ```

页面下方提出关键问题：**这段程序安全吗？（Safe?）**

按前缀推理来看，在执行到 `if r1 == 1: UB` 之前，`store y, 1` 尚未发生，`x` 和 `y` 全为 `0`，似乎 `r1` 绝不可能等于 `1`，UB 似乎不可达。

### Slide 55 · ptxas 重排使“前缀”后的写操作提前，UB 变为可达

![Slide 55：ptxas 重排写操作至加载之前导致 UB 可达](/assets/slides/lecture-125/slide-55.jpg)

**ptxas 进行重排（ptxas reorders）**

初始条件与内存序：`x = y = 0 initially · .relaxed.gpu accesses`。

图示以编号 ①–⑤ 演示了 `ptxas` 编译重排后的完整执行时序：

- **THREAD 0（编译后，THREAD 0, AS COMPILED）**：
  - **①** `store y, 1 // moved up`（灰色高亮，被编译器提前到加载之前）$\longrightarrow$ 指向 THREAD 1 的 ②；
  - **④** `r1 = load x // reads 1` $\longleftarrow$ 接收来自 THREAD 1 的 ③；
  - **⑤（红色编号）** `if r1 == 1: UB`（`UB` 红色标出，成功触发）。
- **THREAD 1**：
  - **②** `r2 = load y // reads 1`
  - **③** `store x, r2`

底部结语：
- **该存储不依赖于该加载，因此编译器可以将其提前。**（The store doesn't depend on the load, so the compiler may move it up.）
- **现在 UB 变为可达了。**（**Now the UB is reachable.**）

### Slide 56 · 根本症结：后面的指令可能先于“前缀”运行

![Slide 56：程序序前缀与实际重排后执行序的对比](/assets/slides/lecture-125/slide-56.jpg)

**后续指令可能提前运行（Later instructions can run earlier）**

幻灯片左右对照两栏指令排列，直观揭示“前缀推理”失效的几何结构：

- **左栏——程序序（PROGRAM ORDER）**：左侧黑色竖线将前两行 `r1 = load x` 和 `if r1 == 1: UB` 括为 `"prefix"`，其下方是 `store y, 1`。
- **右栏——一种可能的执行序（ONE POSSIBLE EXECUTION ORDER）**：底部 `store y, 1` 经由黑色斜上箭头跃升至顶部加粗方框，原先的“前缀” `r1 = load x` 与 `if r1 == 1: UB` 则经灰色箭头顺延至其后。

因此，在 PTX 层按静态程序序切分“前缀”本身就是不健全的。

### Slide 57 · 尝试二：允许无依赖指令重排

![Slide 57：尝试二 允许独立指令提前执行的依赖链示意图](/assets/slides/lecture-125/slide-57.jpg)

**尝试二：允许重排（Attempt 2: Allow reorders）**

图示展示为了在 PTX 语义中捕捉重排效应而尝试构造的规则：

- `ld %r1, [x]`（粗框）—— **可能触发 UB**（`may be UB`）；
- $\downarrow$ `add %r2, %r1, 4` —— **使用了 `%r1`：留在后面**（`uses %r1: stays behind`）；
- $\downarrow$ `st [y], %r2` —— **使用了 `%r1`：留在后面**（`uses %r1: stays behind`）；
- `st [z], 1`（粗框，无箭头相连）—— **相互独立：可以先运行**（`independent: may run first`）。

### Slide 58 · 尝试二撞上同一堵墙：凭空取值难题

![Slide 58：尝试二允许重排最终重新撞上 No Thin Air 难题](/assets/slides/lecture-125/slide-58.jpg)

**尝试二：允许重排（Attempt 2: Allow reorders）**

本页在 Slide 57 完全相同的四指令依赖链下方揭示了该思路的死胡同：

> **问题：禁止凭空取值（Problem: No Thin Air）**

一旦试图在 PTX 层界定“哪些指令相互独立、可以重排到潜在 UB 之前”，本质上就需要刻画经过编译器优化后究竟哪些依赖是真正的语义依赖——这与第 48–49 页遇到的 **No Thin Air** 难题完全同源，至今仍是编程语言语义学领域的公开难题。

### Slide 59 · 破局之望：下沉至 SASS 层

![Slide 59：下沉至 SASS 层恢复前缀推理与语法依赖的路线图](/assets/slides/lecture-125/slide-59.jpg)

**希望所在：SASS（Hope: SASS）**

图示重新审视完整的编译与执行链路，以粗黑框突出 **SASS**：

$$\text{PTX} \longrightarrow \underset{\text{重排、优化（reorders, optimizes）}}{\text{ptxas}} \longrightarrow \textbf{SASS} \longrightarrow \underset{\text{顺序发射、无推测执行（runs in order, no speculation）}}{\text{GPU}}$$

下方三个胶囊标签概括了转向 SASS 层验证的收益与代价：

- 绿色边框：**前缀推理重新生效**（`prefix reasoning works again`）——因为 `ptxas` 的指令重排已经全部完成，硬件按序发射且不做推测执行；
- 绿色边框：**依赖关系回归纯粹语法层面**（`dependencies become syntactic`）——常量折叠等编译优化已经结束，无需区分伪依赖与真依赖；
- 灰色虚线边框：**未完全公开文档化**（`not fully documented`）——这是下沉至 SASS 层需要克服的工程壁垒。

---

## 八、未来展望与延伸阅读（Slides 60–61）

### Slide 60 · 下一步演进方向

![Slide 60：未来四大演进方向 Next](/assets/slides/lecture-125/slide-60.jpg)

**下一步（Next）**

幻灯片以四栏编号列出团队接下来的四项核心工作：

1. **未定义行为（Undefined behavior）**：证明无未定义行为（UB-freedom），很可能会在 SASS 层完成（prove UB-freedom, probably at SASS level）。
2. **指令集覆盖度（Coverage）**：覆盖 PTX ISA 的其余指令（the rest of the PTX ISA）。
3. **规模化（Scale）**：提升自动化证明能力、沉淀可复用引理库、对接真实编译器输出（automation, reusable lemmas, compiler output）。
4. **多硬件平台（Hardware）**：拓展至 AMD GPU、TPU 与 Trainium（AMD, TPU, Trainium）。

### Slide 61 · 问答与论文 / 工程博客

![Slide 61：Questions 与论文、工程博客链接](/assets/slides/lecture-125/slide-61.jpg)

**欢迎提问（Questions?）**

- **论文（Paper）**：`arxiv.org/abs/2611.04447`
- **工程博客（Blog）**：`sf-tensor.com/engineering/formalizing-ptx`

---

## 九、附录：高级硬件特性与多核流水线的形式化（Slides 62–67）

### Slide 62 · 章节标题：附录

![Slide 62：章节标题 附录 Appendix](/assets/slides/lecture-125/slide-62.jpg)

> **附录**
> （Appendix）

以下五页附录拆解了在 Hopper 等现代 GPU 上形式化真实高性能核函数（如 TMA + WGMMA 矩阵乘与三核 MoE 流水线）所依赖的五项关键建模技术。

### Slide 63 · 内存代理与代理围栏

![Slide 63：内存代理标签与跨代理围栏建模](/assets/slides/lecture-125/slide-63.jpg)

**内存代理与围栏（Proxies and fences）**

顶部说明：**每个内存事件都携带一个代理标签**（`every memory event carries a proxy tag`），图中列出三个标签胶囊：`generic`（通用代理）、`async`（异步代理）、`tensormap`（张量映射代理）。

图示对比了有无代理围栏（proxy fence）时的排序行为：

- **有围栏（WITH A FENCE）**：
  $$\text{异步写：批量拷贝（async write (bulk copy)）} \longrightarrow \text{代理围栏（proxy fence）} \longrightarrow \text{通用读（generic read (ld)）}$$
- **无围栏（WITHOUT）**：
  $$\text{异步写：批量拷贝（async write (bulk copy)）} \ \text{- - - 跨代理无序（no ordering across proxies） - - -}\ \text{通用读（generic read (ld)）}$$

底部核心规则：**跨代理建立因果路径必须经过围栏**（The causality path requires a fence）。

### Slide 64 · 异步拷贝与 TMA

![Slide 64：异步拷贝与 TMA 的分离事件流与完成边建模](/assets/slides/lecture-125/slide-64.jpg)

**异步拷贝与 TMA（Async copies and TMA）**

图示将异步搬运拆分为两条并行的事件轨道：

- **左侧——发起线程（ISSUING THREAD）**：
  $$\text{发起拷贝（issue cp.async）} \xrightarrow{\text{po}} \text{等待返回（wait returns）} \xrightarrow{\text{po}} \text{加载目标地址（ld destination）}$$
- **右侧——后台拷贝引擎（THE COPY）**：
  $$\text{读取源地址（reads source）} \longrightarrow \text{写入目标地址（writes destination）}$$
- **跨轨道连接**：
  - `issue cp.async` 以灰色虚线箭头触发 `reads source`；
  - `writes destination` 以黑色实线箭头标注 **完成（completion）** 指向发起线程的 `wait returns`，从而将写入结果通过因果链传递到随后的 `ld destination`。

底部原则：**异步操作不位于发起线程的程序序（po）中**（Async ops are not in program order (po)）。

### Slide 65 · WGMMA 的形式化建模

![Slide 65：WGMMA 异步张量核心指令的预言机与条件约束建模](/assets/slides/lecture-125/slide-65.jpg)

**WGMMA**

图示展示了如何借助同一套预言机框架优雅地建模 Hopper 异步 Warp-Group 矩阵乘加指令 `wgmma.mma_async`：

- 指令 `wgmma.mma_async` $\longrightarrow$ **结果寄存器 = 预言机值**（`result registers = oracle values`）；
- 事后公理检验产生两条分支：
  - **绿色实线分支**——**若满足 ISA 要求的同步条件**（`if synchronized as the ISA requires`）：结果严格约束为 **$ = A \cdot B + C$**；
  - **灰色虚线分支**——**否则：证明不能依赖该结果**（`otherwise: proofs can't rely on it`）：结果处于**无约束状态**（`unconstrained`）。

底部斜体结语：**输出值来自外部世界**（*Output values come from the outside world*）。由此，只要核函数漏掉了必需的 `wgmma.fence` 或 `wgmma.wait_group`，预言机就可以取任意值，正确性证明将必然失败。

### Slide 66 · Warp Shuffle 的形式化建模

![Slide 66：Warp Shuffle 跨通道交换的预言机与匹配集合建模](/assets/slides/lecture-125/slide-66.jpg)

**Warp 洗牌指令（Warp shuffles）**

图示以 8 条通道（lane 0 至 lane 7）为例展示跨通道寄存器交换的解耦建模：

- **上排（每条通道记录自己的输入，`each lane records its input`）**：方框 `a0`、`a1`、`a2`、`a3`、`a4`、`a5`、`a6`、`a7`。
- **下排（并接收一个预言机值作为输出，`and receives an oracle value as output`）**：粗框 `o0`、`o1`、`o2`、`o3`、`o4`、`o5`、`o6`、`o7`。
- **绿色对应箭头**（演示步长为 1 的向下洗牌 `shfl.sync.down`）：`a1 → o0`、`a2 → o1`、`a3 → o2`、`a4 → o3`、`a5 → o4`、`a6 → o5`、`a7 → o6`，最右侧通道因边界钳制满足 `a7 → o7`。

底部约束规则：**匹配集合：每个输出必须等于其搭档通道记录的输入**（Matched set: every output must equal its partner lane's recorded input.）。通过这种记录+预言机匹配的方式，单线程解释器仍无需跨线程共享寄存器状态。

### Slide 67 · 多核函数流水线的组合验证

![Slide 67：三阶段多核函数流水线的端到端组合验证](/assets/slides/lecture-125/slide-67.jpg)

**多核函数流水线（Multi-kernel pipelines）**

图示以第 42 页验证过的三核混合专家模型（MoE）为例，展示单个核函数的验证定理如何无缝组合成多核流水线：

$$\underset{\text{KERNEL 1}}{\fbox{\text{routing}}} \xrightarrow[\text{initial memory}]{\text{observed output =}} \underset{\text{KERNEL 2}}{\fbox{\text{experts}}} \xrightarrow[\text{initial memory}]{\text{observed output =}} \underset{\text{KERNEL 3}}{\fbox{\text{combine}}}$$

- **KERNEL 1（routing）** 的观测输出内存（由第 39 页的合成观测读 $R_{\text{obs}}$ 定义）直接等于 **KERNEL 2（experts）** 的初始内存（`observed output = initial memory`）；
- **KERNEL 2（experts）** 的观测输出内存再直接等于 **KERNEL 3（combine）** 的初始内存。

借助这一首尾相接的接口，各个核函数的独立正确性定理可以直接复合为整条多核流水线的端到端正确性定理。
