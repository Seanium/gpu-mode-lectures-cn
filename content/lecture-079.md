本讲为 GPU MODE 第 79 讲，主讲团队来自卡内基梅隆大学（CMU）Catalyst 研究组及其合作机构，主题为 **Mirage: A Multi-Level Superoptimizer for Tensor Programs**（OSDI 2025）。Mirage 针对 GPU 多层计算与存储架构提出统一的多级图表示 $\mu\text{Graph}$，将代数变换、调度变换与定制内核生成纳入同一有界穷举搜索框架，并通过基于一阶逻辑的抽象表达式剪枝、有限域概率等价验证以及前后端关注点分离，在仅需数行 Python 代码的前提下自动发现面向 A100/H100 的硬件定制高性能内核，最高超越现有最优系统达 3.3 倍。

---

## 1. 背景动机与 GPU 内核设计挑战

### Slide 01 · 封面：Mirage——面向张量程序的多级超优化器

![Slide 01：Mirage 多级张量程序超优化器封面](/assets/slides/lecture-079/slide-01.jpg)

- **论文与演讲标题**：Mirage: A Multi-Level Superoptimizer for Tensor Programs（Mirage：面向张量程序的多级超优化器）
- **作者列表**：Mengdi Wu、Xinhao Cheng、Shengyu Liu、Chunan Shi、Jianan Ji、Man Kit Ao、Praveen Velliengiri、Xupeng Miao、Oded Padon、Zhihao Jia
- **合作机构**（底部徽标）：
  - Carnegie Mellon University（卡内基梅隆大学）
  - Catalyst 研究组
  - Peking University（北京大学）
  - Penn State（宾夕法尼亚州立大学）
  - Purdue University（普渡大学）
  - Weizmann Institute of Science（魏茨曼科学研究所）

---

### Slide 02 · GPU 的复杂计算与存储层级

![Slide 02：GPU 的复杂计算与存储层级](/assets/slides/lecture-079/slide-02.jpg)

**标题**：GPUs: Complex Computation and Memory Hierarchy（GPU：复杂的计算与存储层级）

幻灯片以从左到右逐层放大的三级结构图，展示了现代 GPU 在带宽与容量上高度非对称的硬件层级：

| 硬件层级 | 存储介质 | 典型带宽量级 | 典型容量量级 | 对应计算资源 |
| :--- | :--- | :---: | :---: | :--- |
| **GPU 全局层** | Device Memory（设备显存） | $\sim 1\text{ TB/s}$ | $\sim 10\text{ GB}$ | 约 $\sim 100$ 个流多处理器（SM） |
| **单个 SM 展开层** | Shared Memory（共享内存） | $\sim 10\text{ TB/s}$ | $\sim 10\text{ MB}$ | Tensor Cores 与 CUDA Cores |
| **线程执行展开层** | Register File（寄存器堆） | $\sim 100\text{ TB/s}$ | $\sim 10\text{ MB}$ | 大量并行执行的线程通道（图中竖直向下箭头阵列） |

**图解说明**：从设备显存经由单个 SM 的共享内存逐级深入到 CUDA Cores 对应的寄存器堆，访存带宽每级提升约一个数量级（$\sim 1\text{ TB/s} \to \sim 10\text{ TB/s} \to \sim 100\text{ TB/s}$），而存储容量则从 $\sim 10\text{ GB}$ 急剧收缩至 $\sim 10\text{ MB}$ 量级。

**底部结论**：**难以设计高性能 GPU 内核**（Hard to design high-performance GPU kernels）。

---

### Slide 03 · 现有系统为单个算子分别启动内核

![Slide 03：现有系统逐算子启动内核及其缺失优化](/assets/slides/lecture-079/slide-03.jpg)

**标题**：Existing Systems Launch Kernels for Individual Operators（现有系统为单个算子分别启动内核）

**左侧计算图与执行流水线**：
- 输入张量 $Q$ 先经过 `RMSNorm`，再与输入 $K$ 执行 `Matmul`，随后经过 `Softmax`，最后与输入 $V$ 执行 `Matmul` 得到输出 $O$。
- 交由 **PyTorch** 执行时，系统按算子边界分别调度独立的 GPU 内核：
  - `RMSNorm Kernel`
  - `Softmax Kernel`
  - `Matmul Kernel`

**右侧性能诊断框**：因缺失以下优化导致性能次优（Suboptimal performance due to missing optimizations）：

1. **内核融合**（Kernel fusion）
2. **代数变换**（Algebraic transformations）
3. **局部存储复用**（Local memory reuse）
4. ……

---

### Slide 04 · 针对特定计算模式手工实现优化内核

![Slide 04：面向特定计算模式的手工优化内核及其代码开销](/assets/slides/lecture-079/slide-04.jpg)

**标题**：Manually Implement Optimized Kernels for Certain Computation Patterns（针对特定计算模式手工实现优化内核）

**图示分流路径**：
- 在左侧同一张 `Q → RMSNorm → Matmul(K) → Softmax → Matmul(V) → O` 计算图中，橙色矩形仅框选出高频子图 `Matmul → Softmax → Matmul`，而前置的 `RMSNorm` 仍落在融合边界之外：
  - **上路**（PyTorch）：`RMSNorm` 仍回退至 PyTorch 独立启动 `RMSNorm Kernel`。
  - **下路**（CUDA、Triton，配工程师人工编码图标）：针对框选的注意力子图手工编写 **Optimized Attention Kernels**（优化注意力内核）。

**手工实现的工程成本**：
- 使用 **CUDA** 编写约 **~7,000 行 C++ 代码**（~7,000 lines of C++ code in CUDA）
- 使用 **Triton** 编写约 **~700 行 Python 代码**（~700 lines of Python code in Triton）

---

## 2. Mirage 核心抽象：多级图表示 μGraph 与搜索空间挑战

### Slide 05 · Mirage：统一的多级张量程序超优化器

![Slide 05：Mirage 统一三类优化范式与核心收益](/assets/slides/lecture-079/slide-05.jpg)

**标题**：Mirage: A *Multi-Level* Superoptimizer（Mirage：一种多级超优化器）

幻灯片上方以大括号将以往割裂的三类优化技术整合到统一的 `Tensor Program → Mirage → Optimized GPU Kernels` 流程中：

1. **代数变换**（Algebraic Transformation，代表系统：TASO [SOSP'19]、PET [OSDI'21] 等）
   - 配图示例：利用矩阵乘法结合律，将计算图 `matmul(A, matmul(B, C)) → X` 重写为等价的 `matmul(matmul(A, B), C) → X`。
2. **调度变换**（Schedule Transformation，代表系统：TVM [OSDI'18]、Ansor [OSDI'20] 等）
   - 配图代码展示了典型的多层循环分块（Loop Tiling）调度：

```python
for yo in range(128):
  for xo in range(128):
    C[yo*8:yo*8+8][xo*8:xo*8+8] = 0
    for ko in range(128):
      for yi in range(8):
        for xi in range(8):
          for ki in range(8):
            C[yo*8+yi][xo*8+xi] += \
              A[ko*8+ki][yo*8+yi] * B[ko*8+ki][xo*8+xi]
```

3. **定制内核生成**（Custom Kernel Generation）
   - 配图示例：将连续算子链 `Op1 → Op2 → Op3` 自动融合并生成全新的定制内核（图中标注为 Custom Kernel / Costom Kernel）。

**核心优势**（底部三条要点）：
- **更低的工程投入**（Less engineering effort）：将 7,000 行 CUDA 代码 / 700 行 Triton 代码缩减为 Mirage 中的数行 Python 代码
- **更优的执行性能**（Better performance）：最高超越现有系统达 **3.3 倍**（up to 3.3x）
- **易于适配**（Easy adaptation）：不依赖人工针对特定模式或硬件的手工实现

---

### Slide 06 · μGraph：对齐 GPU 三层硬件的多级图表示

![Slide 06：μGraph 多级图表示与 GPU 三层硬件架构的严格对应](/assets/slides/lecture-079/slide-06.jpg)

**标题**：$\mu\text{Graph}$: Multi-Level Graph Representation（$\mu\text{Graph}$：多级图表示）

幻灯片分三列将软件计算图的三个嵌套层级与 GPU 硬件的三层架构一一对应：

| 层级 | 对应硬件层次 | 计算图类型 | 底层存储与执行单元 | 图中示例拓扑 |
| :--- | :--- | :--- | :--- | :--- |
| **第一层** | **GPU Architecture**（GPU 整体架构） | **Kernel graph**（内核图） | Device Memory + 多个 SM | 输入 $Q$、$K$ 经 `AllReduce`、$V$ 经 `Matmul`，三路汇聚进入红框标出的自定义内核节点 `GraphDef Op 1` |
| **第二层** | **Streaming Multiprocessors**（流多处理器） | **Thread block graph**（线程块图） | Shared Memory + Tensor Cores / CUDA Cores | 定义 `GraphDef Op 1`（蓝色虚线展开）：3 个 `Input Iterator`；第 1 路经 `Reshape` 与第 2 路输入 `Matmul`，结果与第 3 路共同输入红框标出的 `GraphDef Op1` |
| **第三层** | **CUDA Cores / Tensor Cores** | **Thread graph**（线程图） | Register File + 并行线程通道 | 定义块级 `GraphDef Op1`（橙色虚线展开）：`Input Iterator → Exp`，随后分叉为 `Exp → Sum → Output Accum` 与旁路 `Exp → Output Accum` |

**表示语义要点**：在 $\mu\text{Graph}$ 中，每一层图的节点既可以是预定义算子，也可以是由下一层子图定义的 `GraphDef Op`；每一层图的边则自然对应驻留在该硬件层级存储器（设备显存、共享内存或寄存器堆）中的张量。

---

### Slide 07 · 搜索空间探索挑战（一）：单层级内规则变换

![Slide 07：单层级内的规则变换示例](/assets/slides/lecture-079/slide-07.jpg)

**标题**：Challenge: Search Space Exploration（挑战：搜索空间探索）

**基于变换的方法**（Transformation-based approach）：定义变换规则

$$\mathcal{T}: G_{\text{pattern}} \mapsto G_{\text{opt}}$$

**图中展示的两条单层级重写规则**：
- **内核级代数变换**（绿色行）：将双输入 `Div → Matmul`（接收另一输入张量）重写为 `Matmul → Div`，即将除法推迟至矩阵乘法之后执行。
- **线程块级分块映射变换**（蓝色行）：将 `Input`（输入迭代器映射 `fmap: {i ↔ ∅}`）`→ Matmul` 重写为 `Input`（输入迭代器映射 `fmap: {i ↔ k}`）`→ Matmul → Accum`，即将循环维度映射到归约维 $k$ 并在 `Matmul` 输出后插入片上累加节点 `Accum`。

**底部小结**：**单层级内的优化较为容易**（Easy for optimizations within one level，变换可以归纳为有限条规则），**但是……**（*but ...*）。

---

### Slide 08 · 搜索空间探索挑战（二）：跨多层级联合优化之难

![Slide 08：跨多层级联合优化无法归纳为有限规则](/assets/slides/lecture-079/slide-08.jpg)

**标题**：Challenge: Search Space Exploration（挑战：搜索空间探索）

**基于变换的方法**：定义变换规则 $\mathcal{T}: G_{\text{pattern}} \mapsto G_{\text{opt}}$

**图示对比**：
- **左侧输入模式**：任意长度的算子序列 `Operator 1 → Operator 2 → Operator 3 → ... → Operator n`。下方橙色标注：**存在无穷多种可能的模式**（Infinitely many possible patterns）。
- **右侧目标形态**：单个绿色节点 `Optimized Kernel`，通过蓝色虚线展开为由底层多个算子（`Operator x`、`Operator y`、`Operator z`）组成的复杂子图。下方橙色标注：**优化后的内核不存在通用规则**（No common rules for optimized kernels）。

**底部结论**：**跨多层级优化非常困难**（Hard for multi-level optimizations），因为此类跨层变换本质上是**稠密且不规则的函数**（Transformations are *dense* and *irregular* functions），无法通过人工预定义有限条模式匹配规则来覆盖。

---

## 3. Mirage 系统架构、抽象表达式剪枝与概率等价验证

### Slide 09 · Mirage 系统总览

![Slide 09：Mirage 三阶段系统架构总览](/assets/slides/lecture-079/slide-09.jpg)

**标题**：Mirage Overview（Mirage 系统总览）

幻灯片给出了 Mirage 从输入张量程序到最终高性能 GPU 内核的完整三阶段流水线：

```text
Tensor Program
  ──> [ μGraph Generator ] ──> μGraph Candidates
  ──> [ Equivalence Verifier ] ──> Verified μGraphs
  ──> [ μGraph Optimizer ] ──> Fast GPU Kernels
```

三个核心模块的职责如下（对应图中底部三个说明框）：

1. **μGraph 生成器**（$\mu\text{Graph}$ Generator）：在有界规模上限内，使用**穷举搜索**生成所有可能的 $\mu\text{Graph}$（Generate all possible $\mu\text{Graphs}$ up to a bounded size using **exhaustive search**），输出一批候选图（$\mu\text{Graph}$ Candidates）。
2. **等价验证器**（Equivalence Verifier）：通过带有**理论保证**的**随机测试**，检验生成的候选 $\mu\text{Graph}$ 是否与原程序语义等价（Check whether generated $\mu\text{Graphs}$ are correct by **random testing** with **theoretical guarantee**），筛选出通过验证的 $\mu\text{Graph}$（Verified $\mu\text{Graphs}$）。
3. **μGraph 优化器**（$\mu\text{Graph}$ Optimizer）：执行**不影响 $\mu\text{Graph}$ 正确性**的底层优化（Optimizations that do not affect correctness of $\mu\text{Graphs}$），最终产出高性能 GPU 内核（Fast GPU Kernels）：
   - 张量布局（Tensor layouts）
   - 内存规划（Memory planning）
   - 算子调度（Operator scheduling）

---

### Slide 10 · μGraph 生成器与组合搜索空间

![Slide 10：μGraph 生成器的三层原语与穷举搜索树](/assets/slides/lecture-079/slide-10.jpg)

**标题**：$\mu\text{Graph}$ Generator（$\mu\text{Graph}$ 生成器）

**顶部橙色说明框**：使用可用算子在限定规模上限内穷举搜索所有可能的 $\mu\text{Graph}$（Exhaustively search for all possible $\mu\text{Graphs}$ using available operators up to a size）。

**左侧输入**：
- **张量程序**（Tensor Program，虚线框内）：输入 $A, B$ 经 `RMS Norm`，再与输入 $C$ 经 `MatMul` 得到输出 $Z$。
- **内核级、线程块级与线程级可用算子库**（Operators at the kernel, thread block, and thread levels）：
  - **GPU-level**：`Matmul`、`Norm`、`Exp`、……
  - **SM-level**：`Matmul`、`Mul`、`Sum`、……
  - **Thread-level**：`Add`、`Mul`、`Div`、……

**右侧穷举搜索树展开过程**：
- 从初始输入张量集合 $\{A, B, C\}$ 出发，每一步在当前部分图上尝试追加新算子或嵌套下层自定义图：
  - **上分支**：先添加内核级 `Matmul(A, B)`；下一步再将结果与 $C$ 做 `Matmul`；第三步追加 `GraphDef Op 1`，并在下层线程块图中引入分块输入 $\bar{X}, \bar{Y}$。
  - **中分支**：对 $A$ 添加内核级 `Exp` 算子。
  - **下分支**：由 $A, B$ 构造自定义内核 `GraphDef Op 1` 并在线程块层引入 $\bar{A}, \bar{B}$；随后分化为两条子路径——一条在线程块层添加 `Matmul(Ā, B̄)` 并继续追加 `Sum`，另一条在线程块层进一步嵌套 `GraphDef Op 1(Ā)` 并在线程层引入寄存器级张量 $\bar{\bar{A}}$。
- 多处省略号 `...` 表明搜索树随层数与算子数急剧膨胀。

**右下角结论框**：**挑战：搜索空间极其庞大**（Challenge: Extremely large search space）。

---

### Slide 11 · 表达式引导剪枝

![Slide 11：基于目标表达式的搜索树剪枝机制](/assets/slides/lecture-079/slide-11.jpg)

**标题**：Expression-Guided Pruning（表达式引导剪枝）

**左侧输入与目标表达式**：
- 输入程序：`X, G → RMS Norm → MatMul(·, W) → Z`。
- 目标表达式（Desired Expression）：

$$z_k = \sum w_{ki} \frac{x_i g_i}{\sqrt{\sum x_j^2 / N}}$$

**中间搜索树剪枝示意**（从 $\{X, G, W\}$ 出发）：
- **上方被剪枝分支**（箭头处标有剪刀图标）：向 $X$ 施加 `Exp` 得到中间结果 $y_i = e^{x_i}$。无论后续继续组合出 $w_i e^{x_i}$、$e^{x_i} / g_j$ 还是 $\sum w_{ik} e^{x_{kj}} g_i$，都无法构成目标表达式的有效部分，因此该分支被直接剪除。
  - **右侧剪枝前提**（Assumption）：**最优 $\mu\text{Graph}$ 中不存在冗余计算**（No redundant computation in the optimal $\mu\text{Graph}$）。
- **下方保留分支**：对 $X, W$ 施加 `Matmul` 得到中间结果 $y_k = \sum w_{ki} x_i$，下方注明其在代数性质意义下属于 $z_k$ 的子表达式（subexpression of $z_k$ up to algebraic properties）。继续探索该分支会生成如 $\frac{\sum w_{ki} x_i}{g_k}$ 等中间分支，并最终构造出红色高亮的目标输出：

$$\frac{\sum w_{ki} x_i g_i}{\sqrt{\sum x_j^2 / N}} = z_k$$

**底部痛点框**：**保留完整下标信息的全信息表达式过于复杂，难以直接推理**（Full-information expressions are too complicated to reason about）。

---

### Slide 12 · 抽象表达式

![Slide 12：抽象表达式的定义与递归计算示例](/assets/slides/lecture-079/slide-12.jpg)

**标题**：Abstract Expression（抽象表达式）

**核心思想**（Key idea）：抽象掉具体的索引细节（abstract away the index details）。

- **示例**：对于矩阵乘法 $C = A \times B$，其带完整下标的表达式为

$$c_{ij} = \sum_{k=1}^{64} a_{ik} b_{kj} \implies \text{抽象表达式为 } \sum_{64} ab$$

**为 $\mu\text{Graph}$ 递归计算抽象表达式**（Recursively compute abstract expressions for a $\mu\text{Graph}$）：

图中展示了沿算子链逐节点递推抽象表达式的过程：
1. 输入张量 `A` 对应 $a$，输入张量 `B` 对应 $b$；
2. `A` 经过 `Exp` 后得到 $e^a$；
3. 再经过归约长度为 64 的 `Sum` 后得到 $\sum_{64} e^a$；
4. `Div` 接收来自 `Exp` 的旁路分子 $e^a$ 与来自 `Sum` 的分母 $\sum_{64} e^a$，输出 $\frac{e^a}{\sum_{64} e^a}$；
5. 与输入 `B`（对应 $b$）共同进入归约长度为 64 的 `Matmul`，最终输出 `O` 的抽象表达式为：

$$\sum_{64} b \frac{e^a}{\sum_{64} e^a}$$

**底部总结框**：
- **保留了绝大多数语义信息**（Capture most semantic information）
- **易于进行形式化推理**（Easy to reason about）

---

### Slide 13 · 抽象表达式的一阶逻辑公理

![Slide 13：用于抽象表达式推理的等价公理与子表达式公理](/assets/slides/lecture-079/slide-13.jpg)

**标题**：Axioms for Abstract Expression（抽象表达式的公理体系）

**核心机制**：Mirage 使用**一阶逻辑**（first-order logic）推理抽象表达式之间的代数等价与子表达式关系（Mirage uses first-order logic to reason about abstract expression relations）。

**左侧：等价公理**（Equivalence axioms）

| 公理公式 | 原文标注性质 | 中文释义 |
| :--- | :--- | :--- |
| $\forall x, y.\ \operatorname{add}(x, y) = \operatorname{add}(y, x)$ | commutativity | 加法交换律 |
| $\forall x, y.\ \operatorname{mul}(x, y) = \operatorname{mul}(y, x)$ | commutativity | 乘法交换律 |
| $\forall x, y, z.\ \operatorname{add}(x, \operatorname{add}(y, z)) = \operatorname{add}(\operatorname{add}(x, y), z)$ | associativity | 加法结合律 |
| $\forall x, y, z.\ \operatorname{mul}(x, \operatorname{mul}(y, z)) = \operatorname{mul}(\operatorname{mul}(x, y), z)$ | associativity | 乘法结合律 |
| $\forall x, y, z.\ \operatorname{add}(\operatorname{mul}(x, z), \operatorname{mul}(y, z)) = \operatorname{mul}(\operatorname{add}(x, y), z)$ | distributivity | 乘法对加法分配律 |
| $\forall x, y, z.\ \operatorname{add}(\operatorname{div}(x, z), \operatorname{div}(y, z)) = \operatorname{div}(\operatorname{add}(x, y), z)$ | associativity | 同分母除法加法结合律 |
| $\forall x, y, z.\ \operatorname{mul}(x, \operatorname{div}(y, z)) = \operatorname{div}(\operatorname{mul}(x, y), z)$ | associativity | 乘除结合律 |
| $\forall x, y, z.\ \operatorname{div}(\operatorname{div}(x, y), z) = \operatorname{div}(x, \operatorname{mul}(y, z))$ | associativity | 连除结合律 |
| $\forall x.\ x = \operatorname{sum}(1, x)$ | identity reduction | 单位长度归约恒等律 |
| $\forall x, i, j.\ \operatorname{sum}(i, \operatorname{sum}(j, x)) = \operatorname{sum}(i * j, x)$ | associativity | 嵌套归约结合律 |
| $\forall x, y, i.\ \operatorname{sum}(i, \operatorname{add}(x, y)) = \operatorname{add}(\operatorname{sum}(i, x), \operatorname{sum}(i, y))$ | associativity | 归约对加法线性结合律 |
| $\forall x, y, i.\ \operatorname{sum}(i, \operatorname{mul}(x, y)) = \operatorname{mul}(\operatorname{sum}(i, x), y)$ | distributivity | 归约对乘法分配律 |
| $\forall x, y, i.\ \operatorname{sum}(i, \operatorname{div}(x, y)) = \operatorname{div}(\operatorname{sum}(i, x), y)$ | distributivity | 归约对除法分配律 |

**右侧：子表达式公理**（Subexpression axioms）

| 公理公式 | 原文标注性质 | 中文释义 |
| :--- | :--- | :--- |
| $\forall x, y.\ \operatorname{subexpr}(x, \operatorname{add}(x, y))$ | — | 加法项子表达式 |
| $\forall x, y.\ \operatorname{subexpr}(x, \operatorname{mul}(x, y))$ | — | 乘法因子子表达式 |
| $\forall x, y.\ \operatorname{subexpr}(x, \operatorname{div}(x, y))$ | — | 除法分子子表达式 |
| $\forall x, y.\ \operatorname{subexpr}(y, \operatorname{div}(x, y))$ | — | 除法分母子表达式 |
| $\forall x.\ \operatorname{subexpr}(x, \exp(x))$ | — | 指数底数子表达式 |
| $\forall x, i.\ \operatorname{subexpr}(x, \operatorname{sum}(i, x))$ | — | 归约被加项子表达式 |
| $\forall x.\ \operatorname{subexpr}(x, x)$ | reflexivity | 自反性 |
| $\forall x, y, z.\ \operatorname{subexpr}(x, y) \land \operatorname{subexpr}(y, z) \rightarrow \operatorname{subexpr}(x, z)$ | transitivity | 传递性 |

---

### Slide 14 · 抽象表达式引导的穷举搜索

![Slide 14：结合自动定理证明器的抽象表达式引导搜索流程](/assets/slides/lecture-079/slide-14.jpg)

**标题**：Abstract Expression-Guided Search（抽象表达式引导的搜索）

**左侧输入**：
- **输入张量程序**（Input tensor program）：`X, S → RMS Norm → MatMul(·, W) → Z`。
- **目标抽象表达式**（Desired abstract expression）：

$$E_{\text{std}} = \sum \frac{xs}{\sqrt{\sum x^2}} w$$

**右侧穷举搜索与定理证明闭环**（Exhaustive search）：
1. 从初始张量集合 $\{X, W, S\}$ 出发，第 1 步添加 `MatMul(X, W)`，递推得到中间抽象表达式 $E_1 = \sum xw$，构造判定查询：$\operatorname{subexpr}(E_1, E_{\text{std}})?$
2. 第 2 步继续将 `MatMul` 输出与 $S$ 执行 `Mul`，得到中间抽象表达式 $E_2 = (\sum xw)s$，构造判定查询：$\operatorname{subexpr}(E_2, E_{\text{std}})?$
3. 将目标表达式 $E_{\text{std}}$、当前候选表达式 $E_i$ 与底部的**等价公理**（Equivalence axioms）及**子表达式公理**（Subexpression axioms）一并输入蓝色模块**自动定理证明器**（Automated Theorem Prover）。
4. 根据证明器返回的判定结果（`?`）决定搜索走向：
   - **绿色对勾**：**继续搜索**（Continue search）
   - **红色叉号**：**剪除该分支**（Prune the branch）

---

### Slide 15 · 抽象表达式剪枝显著提升可扩展性

![Slide 15：启用与不启用抽象表达式剪枝的搜索时间对比曲线](/assets/slides/lecture-079/slide-15.jpg)

**标题**：Abstract Expression Significantly Improves Scalability（抽象表达式显著提升可扩展性）

**折线图坐标与标注**：
- 横轴：`Max # operators in a thread block graph`（单个线程块图允许的最大算子数，取值 5 到 12）。
- 纵轴（对数刻度）：`Search Time (minutes)`（搜索耗时，单位：分钟，刻度 1、10、100、1000）。
- 图例：蓝线为 `w/o Abstract Expression`（不启用抽象表达式），橙线为 `w/ Abstract Expression`（启用抽象表达式）。
- 红色竖虚线位于横轴 `11` 处，标注：**示例 $\mu\text{Graph}$ 需要 11 个算子**（The example $\mu\text{Graph}$ needs 11 operators）。

**完整实测数据表**：

| 线程块图最大算子数 | 不启用抽象表达式（w/o Abstract Expression） | 启用抽象表达式（w/ Abstract Expression） |
| :---: | :---: | :---: |
| **5** | 12.8 分钟 | 1.0 分钟 |
| **6** | 332.2 分钟 | 1.6 分钟 |
| **7** | 无数据（搜索超时/组合爆炸） | 2.5 分钟 |
| **8** | 无数据 | 2.5 分钟 |
| **9** | 无数据 | 2.8 分钟 |
| **10** | 无数据 | 2.8 分钟 |
| **11**（示例最优 $\mu\text{Graph}$ 所需规模） | 无数据 | **3.1 分钟** |
| **12** | 无数据 | 3.1 分钟 |

不启用抽象表达式时，算子上限仅从 5 增至 6，搜索耗时便从 12.8 分钟飙升至 332.2 分钟，完全无法触及示例所需的 11 个算子；启用抽象表达式剪枝后，即便扩展到 11–12 个算子，总搜索时间仍平稳控制在 3.1 分钟以内。

---

### Slide 16 · 概率等价验证器

![Slide 16：基于有限域随机输入的概率等价验证器与两条核心定理](/assets/slides/lecture-079/slide-16.jpg)

**标题**：Probabilistic Equivalence Verifier（概率等价验证器）

**核心思想**（Idea）：在**有限域**（finite fields）上使用随机输入检验 $\mu\text{Graph}$ 的等价性（use random inputs in *finite fields* to examine $\mu\text{Graph}$ equivalence）。

**左侧验证架构图**：
- 同一份蓝色 `Random Input`（有限域随机输入）同时送入原计算图 $G_1$（图中示意为包含内核层与线程块层的两级 $\mu\text{Graph}$）与候选图 $G_2$（图中示意为包含内核层、线程块层与线程层的三级 $\mu\text{Graph}$），分别执行并产出输出 $O_1$ 与 $O_2$，随后比对 $O_1 \stackrel{?}{=} O_2$。

**右侧理论保证**：
- **定理 1**（Theorem 1）：如果 $G_1$ 与 $G_2$ 等价，则必有

$$O_1 = O_2$$

- **定理 2**（Theorem 2）：如果 $G_1$ 与 $G_2$ 不等价，则 $O_1 \neq O_2$ 以至少概率 $p^*$ 成立。

**底部脚注**：

$$^* \quad p \ge \frac{1}{T}$$

其中 $T$ 为中间张量的规模（where $T$ is the size of intermediate tensors）。在有限域中进行精确模运算彻底消除了浮点舍入误差干扰，结合多次独立随机测试可将不等价图漏检的概率压低至任意小。

---

### Slide 17 · μGraph 优化器与关注点分离

![Slide 17：μGraph 生成器与 μGraph 优化器之间的关注点分离](/assets/slides/lecture-079/slide-17.jpg)

**标题**：$\mu\text{Graph}$ Optimizer（$\mu\text{Graph}$ 优化器）

**顶部流水线**：`PyTorch Program → μGraph Generator → μGraphs → Equivalence Verifier → Verified μGraphs → μGraph Optimizer → Fast GPU Code`。

**左右两侧的职责拆分与工程收益**：

| 阶段模块 | 负责的优化类别 | 核心收益（底部绿条） |
| :--- | :--- | :--- |
| **μGraph 生成器**（左侧橙框） | 仅考虑会改变输出/计算形态的优化（Only consider output-alternating optimizations，原文即 output-altering）：<br>1. 代数变换（Algebraic transformations）<br>2. 内核实例化（Kernel instantiation）<br>3. 计算组织（Compute organization） | **缩减生成器的搜索空间**（Reduce generator's search space） |
| **μGraph 优化器**（右侧蓝框） | 其余优化均延后交由 $\mu\text{Graph}$ 优化器处理（Other optimizations are deferred to $\mu\text{Graph}$ Optimizer）：<br>1. 张量布局（Tensor layouts）<br>2. 内存规划（Memory planning）<br>3. 算子调度（Operator scheduling） | **对这些任务进行最优求解**（Solve these tasks optimally） |

---

## 4. 实验评估、硬件定制 μGraph 发现与总结

### Slide 18 · H100 性能基准：Mirage 超越现有最优方案

![Slide 18：NVIDIA H100 上 Mirage 与现有最优方案的相对性能柱状图](/assets/slides/lecture-079/slide-18.jpg)

**标题**：Mirage Outperforms Existing Approaches（Mirage 超越现有方案）

**图表标题**：H100 上的相对性能，越高越好（Relative performance on H100, higher is better）；纵轴刻度为 `0.0`、`0.8`、`1.5`、`2.3`、`3.0`。蓝色柱表示归一化为 `1.0x` 的现有最优方案（`Best existing approaches*`），橙色柱表示 `Mirage`。

| 测试工作负载 | 现有最优方案（Best existing approaches*） | Mirage 相对性能 |
| :--- | :---: | :---: |
| **nTrans** | 1.0× | 0.4× |
| **QKNorm** | 1.0× | **1.4×** |
| **RMSNorm** | 1.0× | **1.6×** |
| **GQA** | 1.0× | **2.2×** |
| **LoRA** | 1.0× | **2.3×** |
| **GatedMLP** | 1.0× | **2.7×** |

**底部脚注与基线分类**：
- `*Best existing approaches are the best of cuDNN/cuBLAS, FlashAttention, PyTorch, TensorRT, Triton, and TVM.`（现有最优方案取以下三类实现中的最高性能者）：
  - **厂商提供**（Vendor-provided，原文拼写 Vender-provided）：`cuDNN/cuBLAS`
  - **专家手写**（Expert-written）：`FlashAttention`、`PyTorch`、`TensorRT`
  - **编译器生成**（Compiler-generated）：`Triton`、`TVM`

---

### Slide 19 · 自动发现硬件定制 μGraph（一）：A100 注意力双核方案

![Slide 19：Mirage 在 A100 上自动发现类 FlashDecoding++ 的注意力双核 μGraph](/assets/slides/lecture-079/slide-19.jpg)

**标题**：Mirage Discovers Hardware-Customized $\mu\text{Graphs}$（Mirage 自动发现硬件定制的 $\mu\text{Graph}$）

**副标题**：在 A100 上为注意力计算找到与专家手写实现*相似的 $\mu\text{Graph}$（Find $\mu\text{Graphs}$ similar to expert-written implementations* for attention on A100）。

**左侧输入**：
- 标准注意力计算图：`Q, K → MatMul → Softmax → MatMul(·, V) → Z`。
- 三层可用算子库：
  - **GPU-level**：`Matmul`、`Norm`、`Exp`、……
  - **SM-level**：`Matmul`、`Mul`、`Sum`、……
  - **Thread-level**：`Add`、`Mul`、`Div`、……

**右侧 Mirage 自动发现的 A100 双核 $\mu\text{Graph}$ 结构**：
- **Kernel graph**（内核图）：输入 $Q, K, V$ 先进入第一个自定义内核 `GraphDef Op 1`，产出两个中间张量 $A$ 和 $B$；随后 $A, B$ 进入第二个自定义内核 `GraphDef Op 2`，产出最终输出 $O$。
- **Thread block graph 1**（蓝色虚线展开，定义 `GraphDef Op 1`）：
  - 输入分块 $\bar{Q}, \bar{K}, \bar{V}$ 分别经由三个 `Input Iterator` 载入。
  - $\bar{Q}, \bar{K}$ 首先进入 `MatMul`，输出传入线程级自定义算子 `GraphDef Op 3`。
  - 经过局部指数与归约计算后，一条支路经 `Output Accum` 累加输出分块局部归约量 $\bar{A}$，另一条支路与 $\bar{V}$ 进行第二次 `MatMul` 并输出局部未归一化结果 $\bar{B}$。
- **Thread block graph 2**（蓝色虚线展开，定义 `GraphDef Op 2`）：
  - 将前序产出的分块 $\bar{A}', \bar{B}'$ 经由两个 `Input Iterator` 载入，各自执行跨分块 `Sum` 归约后送入 `Div` 延迟执行最终除法，经 `Output Accum` 写出最终分块 $\bar{O}$。
- **Thread graph 3**（橙色虚线展开，定义 `GraphDef Op 3`）：
  - 输入 $\bar{\bar{C}}$ 经 `Input Iterator` 载入寄存器后，一条支路执行 `Exp → Sum → Output Accum` 输出 $\bar{\bar{D}}$，另一条支路经 `Output Accum` 输出 $\bar{\bar{E}}$。

**底部脚注**：
- `* FlashDecoding++: Faster LLM Inference with Asynchronization, Flat GEMM Optimization, and Heuristics. MLSys'24`

---

### Slide 20 · 自动发现硬件定制 μGraph（二）：H100 GPC 级 AllReduce 单核方案

![Slide 20：Mirage 在 H100 上利用 GPC 级 AllReduce 自动发现单核注意力 μGraph](/assets/slides/lecture-079/slide-20.jpg)

**标题**：Mirage Discovers Hardware-Customized $\mu\text{Graphs}$（Mirage 自动发现硬件定制的 $\mu\text{Graph}$）

**副标题与核心结果**：
- 利用 **GPC 级 AllReduce** 加速 H100 上的注意力计算（Leverage **GPC-level AllReduce** to accelerate attention on H100）
- **比现有最优内核快 2.2 倍**（2.2x faster than best existing kernels）

**左侧输入变化**：
- 注意力输入图保持不变（`Q, K → MatMul → Softmax → MatMul(·, V) → Z`）。
- 算子库在 `GPU-level` 与 `SM-level` 之间新增橙色 **GPC-level** 集合原语列：`AllReduce`、`Broadcast`、`AllGather`、……（其余 `GPU-level`、`SM-level`、`Thread-level` 保持不变）。

**右侧 Mirage 自动发现的 H100 单核 $\mu\text{Graph}$ 结构**：
- **Kernel graph**（内核图）：输入 $Q, K, V$ 仅经过**单个**自定义内核 `GraphDef Op 1` 直接产出最终结果 $O$，彻底消除了 Slide 19 中 A100 方案所需的第二个内核以及中间张量 $A, B$ 的全局显存读写。
- **Thread block graph 1**（蓝色虚线展开，定义 `GraphDef Op 1`）：
  - $\bar{Q}, \bar{K}, \bar{V}$ 经由三个 `Input Iterator` 载入，先执行首轮 `MatMul` 并调用下层 `GraphDef Op 2`（由底部 `Thread graph 2` 定义：$\bar{\bar{C}}$ 经 `Input Iterator`、`Exp`、`Sum` 与两个 `Output Accum` 产出寄存器级输出 $\bar{\bar{D}}$ 和 $\bar{\bar{E}}$）。
  - 两条支路分别经 `Output Accum` 以及第二次 `MatMul → Output Accum` 后，直接接入两个橙色 **GPC 级 `AllReduce`** 节点在片上完成跨 SM 归约，随即送入 `Div` 直接产出最终输出分块 $\bar{O}$。

---

### Slide 21 · 总结、开源仓库与 OSDI 2025 论文

![Slide 21：Mirage 总结、USENIX Artifact 认证徽章与论文仓库链接](/assets/slides/lecture-079/slide-21.jpg)

**标题**：Mirage: A Multi-Level Superoptimizer（Mirage：一种多级超优化器）

**三大核心总结**：
- *代数变换 + 调度变换 + 全新内核生成*（*Algebraic transformation + Schedule transformation + New kernel generation*）
- **极低工程开销**（Minimal engineering effort）：用户仅需编写数行 Python 代码（A few lines of Python codes from users）
- **卓越性能**（High performance）：最高超越现有系统达 **3.3 倍**（Outperform existing systems by up to 3.3x）

**认证徽章与官方链接**：
- **USENIX Artifact Evaluation 全部三项认证**（左下角徽章）：`ARTIFACT EVALUATED — AVAILABLE`、`FUNCTIONAL`、`REPRODUCED`
- **OSDI 2025 论文页面**（Our Paper @ OSDI 2025，附二维码）：[`https://www.usenix.org/conference/osdi25/presentation/wu-mengdi`](https://www.usenix.org/conference/osdi25/presentation/wu-mengdi)
- **开源代码仓库**（Our Repo，GitHub，附二维码）：[`https://github.com/mirage-project/mirage`](https://github.com/mirage-project/mirage)
