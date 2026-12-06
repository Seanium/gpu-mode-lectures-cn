本讲由卡内基梅隆大学（CMU）Catalyst 研究组的 **Mengdi Wu** 与 **Xinhao Cheng** 主讲（2025 年 9 月 13 日 GPU MODE Lecture 79），系统呈现了 Mirage 团队从**算子级多级张量超优化器（Mirage，OSDI 2025）**到**整模型持久化超大核编译器（Mirage Persistent Kernel，简称 MPK）**的完整技术演进路线。第一部分完整还原并精译上游讲义 `Mirage-2025-09-13.pdf`（全部 21 页幻灯片），涵盖 GPU 分层存储抽象、$\mu\text{Graph}$ 三级图表示、抽象表达式一阶逻辑剪枝、有限域概率等价验证及 A100/H100 实测；第二部分系统呈现本讲关于 **MPK 持久化超大核** 的核心架构，剖析如何突破 CUDA Graphs 仍无法消除的核间 HBM 往返与全局网格屏障，通过片上 Task Graph + Event Graph 分布式运行时与核内 NVSHMEM 通信，将整张多 GPU LLM 前向图编译为单一常驻 GPU 的 Mega Kernel。

> **作者与上游信息**：Mirage 论文（OSDI 2025）作者为 Mengdi Wu、Xinhao Cheng、Shengyu Liu、Chunan Shi、Jianan Ji、Man Kit Ao、Praveen Velliengiri、Xupeng Miao、Oded Padon 与 Zhihao Jia，合作机构包括 Carnegie Mellon University、Catalyst、北京大学（Peking University）、Penn State、Purdue University 与 Weizmann Institute of Science。开源仓库：[`github.com/mirage-project/mirage`](https://github.com/mirage-project/mirage)；OSDI 2025 论文页：[`usenix.org/conference/osdi25/presentation/wu-mengdi`](https://www.usenix.org/conference/osdi25/presentation/wu-mengdi)（获 USENIX Artifact Available / Functional / Reproduced 全部三项认证）。

---

## 第一部分：Mirage 多级张量程序超优化器（Slides 1–21）

### 1. GPU 复杂计算与存储层级及现有系统的性能困境（Slides 1–4）

现代 GPU 的计算单元与片上/片外存储呈现高度分层的非对称特征（Slide 2）。跨层级的带宽相差两个数量级，而容量则反向相差三个数量级，这使得手工设计同时兼顾数据复用与计算吞吐的高性能内核极其困难：

| 硬件层级 | 存储介质 | 典型带宽量级 | 典型容量量级 | 对应计算资源 |
| :--- | :--- | :--- | :--- | :--- |
| **GPU 全局层** | Device Memory（HBM） | $\sim 1\text{ TB/s}$ | $\sim 10\text{ GB}$ | 约 $\sim 100$ 个流多处理器（SM） |
| **SM 流多处理器层** | Shared Memory（SRAM） | $\sim 10\text{ TB/s}$ | $\sim 10\text{ MB}$（全卡聚合） | Tensor Cores + CUDA Cores |
| **线程执行层** | Register File（寄存器堆） | $\sim 100\text{ TB/s}$ | $\sim 10\text{ MB}$（全卡聚合） | 大量并发 SIMD/SIMT 线程通道 |

```text
  ~1 TB/s       ~10 GB           ~10 TB/s      ~10 MB           ~100 TB/s     ~10 MB
+-----------------------+      +-----------------------+      +-----------------------+
|     Device Memory     |      |     Shared Memory     |      |     Register File     |
| +----+       +----+   |      | +--------+ +--------+ |      |   |  |  |  | ... |  | |
| | SM |  ...  | SM |   | ---> | | Tensor | |  CUDA  | | ---> |   v  v  v  v     v  v |
| | .. | ~100  | .. |   |      | | Cores  | | Cores  | |      |    SIMD / SIMT Lanes  |
| | SM |  ...  | SM |   |      | +--------+ +--------+ |      +-----------------------+
| +----+       +----+   |      +-----------------------+
+-----------------------+
        GPU 全局                      单个 SM 展开                     线程寄存器展开
```

在现有深度学习框架（如 PyTorch）中，系统默认采用**逐算子启动独立内核（Kernel-per-Operator）**的执行模式（Slide 3）。以一段常见的带归一化注意力子图 `Q → RMSNorm → Matmul(K) → Softmax → Matmul(V) → O` 为例，PyTorch 会依次发射独立的 `RMSNorm Kernel`、`Matmul Kernel`、`Softmax Kernel` 与 `Matmul Kernel`。这种模式因缺失以下三类关键优化而显著次优：

1. **内核融合（Kernel Fusion）**：相邻算子的中间张量必须落盘至低带宽 HBM 再重新读入；
2. **代数变换（Algebraic Transformations）**：无法跨算子利用结合律、分配律等数学等价性重构计算流；
3. **局部存储复用（Local Memory Reuse）**：无法将中间结果保留在 SM 共享内存（Shared Memory）或寄存器堆（Register File）中跨算子传递。

为缓解这一问题，业界普遍针对特定高频计算模式**手工编写高度优化的定制内核**（Slide 4）。例如，工程师将 `Matmul + Softmax + Matmul` 组合手工实现为 Optimized Attention Kernels（如 FlashAttention），但前置的 `RMSNorm` 往往仍回退到 PyTorch 独立核函数，且人工开发与维护成本极高：

- 使用 **CUDA C++** 实现高性能注意力内核需要约 **~7,000 行代码**；
- 使用 **Triton Python** 实现同类内核仍需约 **~700 行代码**。

当模型架构演进（例如引入 QKNorm、GQA、LoRA 旁路或新型归一化层）或硬件代际更迭（如 Ampere 到 Hopper）时，手工内核难以迅速覆盖所有算子组合。

---

### 2. Mirage 核心定位与 $\mu\text{Graph}$ 多级图表示（Slides 5–8）

**Mirage** 提出了一种统一的多级张量程序超优化器（Slide 5），将以往割裂的三类优化范式整合进单一搜索与综合框架：

1. **代数变换（Algebraic Transformation）**：如 TASO [SOSP'19]、PET [OSDI'21]，在算子图层利用代数恒等式重写计算（如 `matmul(matmul(A, B), C)` 与 `matmul(A, matmul(B, C))` 的结合律变换）；
2. **调度变换（Schedule Transformation）**：如 TVM [OSDI'18]、Ansor [OSDI'20]，对单个算子进行多级循环分块（Loop Tiling）与访存重排（例如外层 `yo`/`xo` 网格分块、中层 `ko` 归约步进、内层 `yi`/`xi`/`ki` 微块计算）；
3. **定制内核生成（Custom Kernel Generation）**：自动将多个算子（`Op1 → Op2 → Op3`）融合并综合为全新结构的定制 GPU 内核。

Mirage 带来的三大核心工程收益（Slide 5）：
- **极低工程开销**：将 **7,000 行 CUDA 代码 / 700 行 Triton 代码** 缩减为 **数行 Mirage Python 代码**；
- **更高执行性能**：在多类关键算子组合上最高超越现有最优系统达 **3.3×**；
- **强泛化与易适配性**：无需依赖人工针对特定计算模式或特定 GPU 型号编写手工内核。

#### $\mu\text{Graph}$：对齐 GPU 三层硬件架构的多级图表示（Slide 6）

Mirage 的核心中间表示为 **$\mu\text{Graph}$（Multi-Level Graph Representation）**，严格按 GPU 的三层硬件层次嵌套建模计算与数据流：

```text
[1. GPU Architecture: Device Memory + All SMs]
  Kernel Graph:
    Q ────────────────────────┐
    K ──> AllReduce ──────────┼──> [ GraphDef Op 1 ]  (自定义核函数节点)
    V ──> Matmul ─────────────┘          │
                                         │  展开为 SM 级计算图
                                         v
[2. Streaming Multiprocessors: Shared Memory + Tensor/CUDA Cores]
  Thread Block Graph (定义 GraphDef Op 1):
    Input Iterator ──> Reshape ──────────┐
    Input Iterator ──> Matmul ───────────┼──> [ GraphDef Op 1 (Thread-level) ]
    Input Iterator ──────────────────────┘          │
                                                    │  展开为线程级计算图
                                                    v
[3. CUDA Cores / Tensor Cores: Register File]
  Thread Graph:
    Input Iterator ──> Exp ──> Sum ──> Output Accum
                        │
                        └────────────> Output Accum
```

每一层图的语义定义如下：
- **Kernel Graph（内核图，对应 GPU 全局与 Device Memory）**：每个节点代表一次 GPU 内核执行（既可以是预定义核函数如 `AllReduce`、`Matmul`，也可以是由下层图定义的自定义核函数 `GraphDef Op`），每条边代表驻留于 **Device Memory（HBM）** 中的张量。
- **Thread Block Graph（线程块图，对应单个 SM 与 Shared Memory）**：定义一个自定义内核内部的 SM 级计算流程。输入张量通过 **`Input Iterator`** 指定网格/循环维度的分块映射，将片外切片加载至 **Shared Memory**；中间节点在 SM 上执行 `Reshape`、`Matmul` 等块级算子或调用下层 `GraphDef Op`；输出通过 **`Output Accum`** 写回或累加至全局张量。
- **Thread Graph（线程图，对应 CUDA/Tensor Cores 与 Register File）**：定义一个线程块级自定义算子内部的寄存器级微计算流，所有中间张量均驻留于 **Register File**（如 `Input Iterator → Exp → Sum → Output Accum` 与旁路 `Exp → Output Accum`），完全消除共享内存与全局内存中间落盘。

#### 搜索空间探索的核心挑战（Slides 7–8）

传统编译器普遍采用**基于变换规则的方法（Transformation-based Approach）**，即预定义一组重写规则 $\mathcal{T}: G_{\text{pattern}} \mapsto G_{\text{opt}}$。

- **单层级内优化相对容易（Slide 7）**：在同一抽象层级内部，合法优化通常可以归纳为有限条规则。例如：
  - *Kernel 层代数规则*：`Div → Matmul` 可重写为 `Matmul → Div`（当除数与归约维度正交时将除法后置）；
  - *Thread Block 层分块归约规则*：将输入迭代器的映射关系从 `fmap: {i ↔ ∅}` 修改为 `fmap: {i ↔ k}`，并在 `Matmul` 输出后插入 `Accum` 节点，即可沿 $K$ 维切分循环并做片上累加。
- **跨多层级联合优化极难（Slide 8）**：当试图将任意一段算子链 `Operator 1 → Operator 2 → ... → Operator n` 跨层级映射为一个包含复杂块级/线程级拓扑（`Operator x`、`Operator y`、`Operator z`）的 `Optimized Kernel` 时：
  - 输入计算模式存在**无穷多种可能组合（Infinitely many possible patterns）**；
  - 跨层级优化后的内核内部结构**不存在通用的有限重写规则（No common rules for optimized kernels）**；
  - 从输入图到最优多级 $\mu\text{Graph}$ 的映射是**稠密且高度不规则的函数（dense and irregular functions）**。

---

### 3. Mirage 系统流水线：生成、剪枝、验证与优化（Slides 9–17）

针对基于规则的变换无法覆盖跨层级联合优化的痛点，Mirage 采用**“有界穷举搜索 + 抽象表达式定理剪枝 + 有限域概率等价验证 + 后端底层优化”**的三阶段架构（Slide 9）：

```text
Tensor Program
      │
      v
+----------------------+    (1) 在有界图规模内，基于可用算子集穷举构造候选 μGraph
|  μGraph Generator    |        结合抽象表达式与自动定理证明器实时剪枝无效分支
+----------------------+
      │  μGraph Candidates
      v
+----------------------+    (2) 在有限域上使用随机输入进行概率等价性检验
| Equivalence Verifier |        具备严格的数学完备性与错误概率上界保证
+----------------------+
      │  Verified μGraphs
      v
+----------------------+    (3) 执行不影响正确性的底层硬件优化：
|  μGraph Optimizer    |        Tensor Layouts / Memory Planning / Operator Scheduling
+----------------------+
      │
      v
Fast GPU Kernels
```

#### $\mu\text{Graph}$ 生成器与组合爆炸（Slide 10）

给定输入张量程序（例如输入为 $A, B, C$ 的 `RMSNorm(A, B) → MatMul(·, C) → Z`）以及三层可用原语集合：
- **GPU-level 原语**：`Matmul`、`Norm`、`Exp`、……
- **SM-level 原语**：`Matmul`、`Mul`、`Sum`、……
- **Thread-level 原语**：`Add`、`Mul`、`Div`、……

`μGraph Generator` 从初始输入张量集合 $\{A, B, C\}$ 出发，通过逐步向 Kernel Graph 添加新算子或构造自定义 `GraphDef Op`（并在下层同步展开分块张量 $\bar{A}, \bar{B}$ 乃至线程级张量 $\bar{\bar{A}}$），在限定的算子数量上限内**穷举所有可能的 $\mu\text{Graph}$ 结构**。然而，跨三层嵌套搜索的组合分支因子极大，直接穷举会迅速遭遇严重的组合爆炸。

#### 表达式引导剪枝（Expression-Guided Pruning，Slide 11）

为解决搜索空间爆炸，Mirage 引入一条简洁而强有力的剪枝前提：

> **核心假设**：最优 $\mu\text{Graph}$ 中**不存在冗余计算**（No redundant computation in the optimal $\mu\text{Graph}$）。

以输入程序 `RMSNorm(X, G) → MatMul(·, W) → Z` 为例，其目标输出元素 $z_k$ 的完整数学表达式为：

$$z_k = \sum_i w_{ki} \frac{x_i g_i}{\sqrt{\sum_j x_j^2 / N}}$$

在自底向上逐步构造候选 $\mu\text{Graph}$ 的过程中，如果某个搜索分支对 $X$ 施加了 `Exp` 算子得到 $y_i = e^{x_i}$，无论后续如何拼接（例如生成 $w_i e^{x_i}$、$e^{x_i}/g_j$ 或 $\sum w_{ik} e^{x_{kj}} g_i$），该中间结果在代数等价意义下都不可能成为 $z_k$ 的子表达式，因此整棵子树可被**立即剪枝**；反之，若当前分支执行 `Matmul` 得到 $y_k = \sum w_{ki} x_i$，其在代数分配律下对应于目标表达式的子表达式（进一步乘以 $g_i$ 并除以归一化分母即可构成 $\frac{\sum w_{ki} x_i g_i}{\sqrt{\sum x_j^2 / N}} = z_k$），因此该分支被保留并继续探索。

但直接对**带有完整多维张量下标的全信息表达式（Full-information expressions）**进行等价与子表达式推理极其复杂，开销过高。

#### 抽象表达式（Abstract Expression，Slide 12）

Mirage 的关键洞察在于**抽象掉所有具体的张量索引细节（abstract away the index details）**，仅保留算术操作类型与归约长度。例如，对于矩阵乘法 $C = A \times B$：

$$c_{ij} = \sum_{k=1}^{64} a_{ik} b_{kj} \quad \Longrightarrow \quad \text{抽象表达式：} \sum_{64} ab$$

基于这一定义，可以沿计算图**递归地**为任意 $\mu\text{Graph}$ 的每个张量节点计算出抽象表达式。以 Slide 12 给出的 `A → Exp → Sum(64) → Div ← Exp(A)` 再与 `B` 做 `Matmul(64) → O` 为例，各节点抽象表达式依次为：

1. 输入 $A \mapsto a$，输入 $B \mapsto b$；
2. 经 `Exp` $\mapsto e^a$；
3. 经长度 64 的 `Sum` $\mapsto \sum_{64} e^a$；
4. 经 `Div`（分子为旁路 $e^a$，分母为 $\sum_{64} e^a$）$\mapsto \frac{e^a}{\sum_{64} e^a}$；
5. 与 $B$ 经长度 64 的 `Matmul` 输出 $O \mapsto \sum_{64} b \frac{e^a}{\sum_{64} e^a}$。

抽象表达式既保留了绝大多数算子语义与代数结构，又极易于形式化自动推理。

#### 抽象表达式的一阶逻辑公理系统（Slide 13）

Mirage 使用**一阶逻辑（First-Order Logic）**刻画抽象表达式之间的代数等价关系与子表达式关系，完整公理集（Slide 13）如下：

**等价公理（Equivalence Axioms）**：

| 编号 | 一阶逻辑公理 | 代数性质标注 |
| :--- | :--- | :--- |
| E1 | $\forall x, y.\ \operatorname{add}(x, y) = \operatorname{add}(y, x)$ | commutativity（加法交换律） |
| E2 | $\forall x, y.\ \operatorname{mul}(x, y) = \operatorname{mul}(y, x)$ | commutativity（乘法交换律） |
| E3 | $\forall x, y, z.\ \operatorname{add}(x, \operatorname{add}(y, z)) = \operatorname{add}(\operatorname{add}(x, y), z)$ | associativity（加法结合律） |
| E4 | $\forall x, y, z.\ \operatorname{mul}(x, \operatorname{mul}(y, z)) = \operatorname{mul}(\operatorname{mul}(x, y), z)$ | associativity（乘法结合律） |
| E5 | $\forall x, y, z.\ \operatorname{add}(\operatorname{mul}(x, z), \operatorname{mul}(y, z)) = \operatorname{mul}(\operatorname{add}(x, y), z)$ | distributivity（乘法对加法分配律） |
| E6 | $\forall x, y, z.\ \operatorname{add}(\operatorname{div}(x, z), \operatorname{div}(y, z)) = \operatorname{div}(\operatorname{add}(x, y), z)$ | associativity（同分母除法合并） |
| E7 | $\forall x, y, z.\ \operatorname{mul}(x, \operatorname{div}(y, z)) = \operatorname{div}(\operatorname{mul}(x, y), z)$ | associativity（乘除结合律） |
| E8 | $\forall x, y, z.\ \operatorname{div}(\operatorname{div}(x, y), z) = \operatorname{div}(x, \operatorname{mul}(y, z))$ | associativity（连除合并律） |
| E9 | $\forall x.\ x = \operatorname{sum}(1, x)$ | identity reduction（单位长度归约） |
| E10 | $\forall x, i, j.\ \operatorname{sum}(i, \operatorname{sum}(j, x)) = \operatorname{sum}(i * j, x)$ | associativity（嵌套归约合并） |
| E11 | $\forall x, y, i.\ \operatorname{sum}(i, \operatorname{add}(x, y)) = \operatorname{add}(\operatorname{sum}(i, x), \operatorname{sum}(i, y))$ | associativity（归约线性可加性） |
| E12 | $\forall x, y, i.\ \operatorname{sum}(i, \operatorname{mul}(x, y)) = \operatorname{mul}(\operatorname{sum}(i, x), y)$ | distributivity（标量/独立因子提取） |
| E13 | $\forall x, y, i.\ \operatorname{sum}(i, \operatorname{div}(x, y)) = \operatorname{div}(\operatorname{sum}(i, x), y)$ | distributivity（独立分母提取） |

**子表达式公理（Subexpression Axioms）**：

| 编号 | 一阶逻辑公理 | 逻辑性质标注 |
| :--- | :--- | :--- |
| S1 | $\forall x, y.\ \operatorname{subexpr}(x, \operatorname{add}(x, y))$ | 加法分量关系 |
| S2 | $\forall x, y.\ \operatorname{subexpr}(x, \operatorname{mul}(x, y))$ | 乘法因子关系 |
| S3 | $\forall x, y.\ \operatorname{subexpr}(x, \operatorname{div}(x, y))$ | 除法分子关系 |
| S4 | $\forall x, y.\ \operatorname{subexpr}(y, \operatorname{div}(x, y))$ | 除法分母关系 |
| S5 | $\forall x.\ \operatorname{subexpr}(x, \exp(x))$ | 指数底数关系 |
| S6 | $\forall x, i.\ \operatorname{subexpr}(x, \operatorname{sum}(i, x))$ | 归约项关系 |
| S7 | $\forall x.\ \operatorname{subexpr}(x, x)$ | reflexivity（自反性） |
| S8 | $\forall x, y, z.\ \operatorname{subexpr}(x, y) \land \operatorname{subexpr}(y, z) \rightarrow \operatorname{subexpr}(x, z)$ | transitivity（传递性） |

#### 抽象表达式引导搜索与可扩展性实测（Slides 14–15）

在搜索执行过程中（Slide 14），以输入程序 `RMSNorm(X, S) → MatMul(·, W) → Z` 为例，其目标抽象表达式为：

$$E_{\text{std}} = \sum \frac{xs}{\sqrt{\sum x^2}} w$$

每当穷举搜索向部分候选图追加一个新算子时（例如先添加 `MatMul(X, W)` 得到 $E_1 = \sum xw$，再添加 `Mul(·, S)` 得到 $E_2 = (\sum xw)s$），Mirage 将目标 $E_{\text{std}}$ 与当前中间抽象表达式 $E_i$ 一起提交给**自动定理证明器（Automated Theorem Prover）**，在等价公理与子表达式公理下判定 $\operatorname{subexpr}(E_i, E_{\text{std}})$ 是否可证：
- 若**可证**（$\checkmark$），继续向下展开该搜索分支；
- 若**不可证**（$\times$），立即剪除该分支。

Slide 15 的实测数据直观量化了抽象表达式剪枝带来的数量级可扩展性跃升（横轴为 Thread Block Graph 允许的最大算子数，纵轴为搜索耗时，单位：分钟）：

| Thread Block Graph 最大算子数 | 无抽象表达式剪枝（w/o AE） | 启用抽象表达式剪枝（w/ AE） |
| :---: | :---: | :---: |
| **5** | 12.8 min | 1.0 min |
| **6** | 332.2 min | 1.6 min |
| **7** | 超时（指数爆炸） | 2.5 min |
| **8** | 超时 | 2.5 min |
| **9** | 超时 | 2.8 min |
| **10** | 超时 | 2.8 min |
| **11**（示例最优 $\mu\text{Graph}$ 所需规模） | 超时 | **3.1 min** |
| **12** | 超时 | 3.1 min |

可见，不启用抽象表达式剪枝时，仅从 5 个算子增加到 6 个算子，搜索耗时便从 12.8 分钟暴涨至 **332.2 分钟（约 5.5 小时）**，根本无法触及示例最优 $\mu\text{Graph}$ 所需的 **11 个算子**；而启用抽象表达式剪枝后，即便扩展至 11–12 个算子，搜索耗时也稳定收敛在 **3.1 分钟**以内。

#### 概率等价验证器（Probabilistic Equivalence Verifier，Slide 16）

通过抽象表达式剪枝筛出的候选 $\mu\text{Graph}$ 仅保证忽略索引后的抽象结构相容，仍需验证**精确索引映射与数值语义**是否与原计算图完全等价。Mirage 提出在**有限域（Finite Fields）**上使用随机输入张量同时执行原图 $G_1$ 与候选图 $G_2$，比较其输出 $O_1$ 与 $O_2$：

- **定理 1（Theorem 1，无假阴性）**：如果 $G_1$ 与 $G_2$ 语义等价，则对任意有限域随机输入必有 $O_1 = O_2$；
- **定理 2（Theorem 2，单次检测概率下界）**：如果 $G_1$ 与 $G_2$ 不等价，则 $O_1 \neq O_2$ 以至少概率 $p$ 成立，其中：

$$p \ge \frac{1}{T}$$

其中 $T$ 为计算图中间张量的规模（通过采用大素数有限域并结合多轮独立随机测试，可以将不等价候选图逃过验证的假阳性概率压缩至工程上可忽略的极小值，同时彻底规避了 IEEE-754 浮点舍入误差导致的“等价图误判为不等价”的难题）。

#### $\mu\text{Graph}$ 优化器：关注点分离（Slide 17）

为了进一步压缩前序生成器的搜索空间并保证底层代码质量，Mirage 在生成器与优化器之间实施严格的**关注点分离**：

- **$\mu\text{Graph}$ Generator 仅负责会改变输出/计算拓扑的优化（Output-altering Optimizations）**：
  - 代数变换（Algebraic transformations）；
  - 内核实例化（Kernel instantiation）；
  - 计算组织（Compute organization）。
- **$\mu\text{Graph}$ Optimizer 集中求解不影响语义正确性的底层硬件优化**：
  - 张量片上布局（Tensor layouts，如消除 Shared Memory Bank Conflict 的 Swizzle 布局）；
  - 内存规划（Memory planning，如片上 SRAM 缓冲复用与双缓冲）；
  - 算子调度（Operator scheduling，如流水线排布）。

这样既大幅缩减了生成器的搜索空间，又使后端能够在已验证正确的拓扑上独立求解最优硬件实现。

---

### 4. 实验评估与自动发现的硬件定制 $\mu\text{Graph}$（Slides 18–21）

#### H100 综合性能基准（Slide 18）

在 NVIDIA H100 GPU 上，Mirage 与所有现有最强基线（**Best existing approaches**，取厂商库 `cuDNN`/`cuBLAS`、专家手写内核 `FlashAttention`/`PyTorch`/`TensorRT` 以及编译器生成 `Triton`/`TVM` 中的最优者，归一化为 `1.0×`）的相对性能对比如下（更高越好）：

| 基准测试算子组合 | 现有最优基线 | Mirage 相对性能 |
| :--- | :---: | :---: |
| **GatedMLP** | 1.0× | **2.7×** |
| **LoRA** | 1.0× | **2.3×** |
| **GQA（Grouped-Query Attention）** | 1.0× | **2.2×** |
| **RMSNorm（融合线性层）** | 1.0× | **1.6×** |
| **QKNorm** | 1.0× | **1.4×** |
| **nTrans** | 1.0× | 0.4× |

> 注：Slide 18 完整展示了 H100 上上述 6 项代表性工作负载的对比结果（包含处于持续优化中的 `nTrans` 为 `0.4×`）；结合 Slides 5 与 21 汇报的跨工作负载与跨硬件（A100/H100）综合评测，Mirage 最高可超越现有最优系统达 **3.3×**。

#### 案例一：A100 上自动发现类 FlashDecoding++ 的双核 $\mu\text{Graph}$（Slide 19）

向 Mirage 输入标准注意力程序 `MatMul(Q, K) → Softmax → MatMul(·, V) → Z` 以及 A100 的三层算子库（GPU-level / SM-level / Thread-level），Mirage 自动搜索出了一个在结构上与 MLSys'24 专家论文 **FlashDecoding++**（*Faster LLM Inference with Asynchronization, Flat GEMM Optimization, and Heuristics*）高度一致的双核分块方案：

```text
Kernel Graph (A100):
  Q, K, V ──> [ GraphDef Op 1 ] ──> (A, B) ──> [ GraphDef Op 2 ] ──> O

Thread Block Graph 1 (GraphDef Op 1，沿 KV 序列切分并行计算局部未归一化结果):
  Q̄ (Input Iterator) ──┐
                       ├──> MatMul ──> [ GraphDef Op 3 (Thread Graph) ]
  K̄ (Input Iterator) ──┘                 │ (输出局部指数分母与局部指数矩阵)
                                         ├──> Output Accum ──> Ā (局部归约分母)
                                         └──> MatMul(·, V̄) ──> Output Accum ──> B̄ (局部加权分子)
  V̄ (Input Iterator) ─────────────────────────┘

  其中 Thread Graph 3 (寄存器级):
    C̿ (Input Iterator) ──> Exp ──> Sum ──> Output Accum ──> D̿
                             │
                             └───────────> Output Accum ──> E̿

Thread Block Graph 2 (GraphDef Op 2，跨分块归约并延迟执行最终除法):
  Ā' (Input Iterator) ──> Sum ──┐
                                ├──> Div ──> Output Accum ──> Ō
  B̄' (Input Iterator) ──> Sum ──┘
```

关键洞见在于：Mirage 自动利用除法分配律将 `Softmax` 中的全局除法推迟到第二个核函数末尾（Thread Block Graph 2），从而避免在第一阶段反复同步归一化因子，使每个 SM 独立完成局部 `QK^T → Exp/Sum → PV` 的完全融合计算。

#### 案例二：H100 上自动利用 GPC 级 AllReduce 的单核 $\mu\text{Graph}$（Slide 20）

当目标硬件切换为 **NVIDIA H100** 时，Mirage 只需在可用算子库中新增 Hopper 架构支持的 **GPC-level（Thread Block Cluster 级）集合原语**（`AllReduce`、`Broadcast`、`AllGather`），无需重写任何人工优化规则，便自动发现了一个**完全单核（Single-Kernel）**的注意力 $\mu\text{Graph}$，比最优现有内核快 **2.2×**：

```text
Kernel Graph (H100):
  Q, K, V ──> [ GraphDef Op 1 ] ──> O     (彻底消除第二个核函数与中间张量 A, B 的 HBM 落盘!)

Thread Block Graph 1 (GraphDef Op 1，融合 GPC-level AllReduce):
  Q̄ (Input Iterator) ──┐
                       ├──> MatMul ──> [ GraphDef Op 2 (Thread Graph: Exp & Sum) ]
  K̄ (Input Iterator) ──┘                 │
                                         ├──> Output Accum ──> [GPC AllReduce] ──┐
                                         │                                       ├──> Div ──> Ō
                                         └──> MatMul(·, V̄) ──> Output Accum ──> [GPC AllReduce] ──┘
  V̄ (Input Iterator) ─────────────────────────┘
```

通过将 H100 硬件的 Cluster 分布式共享内存（Distributed Shared Memory, DSMEM）建模为 GPC-level `AllReduce` 算子，Mirage 自动把原先 A100 上必须拆分为两个核函数、经 HBM 中转的跨分块归约，直接内联为单个核函数内部的片上跨 SM 集合归约，彻底消除了第二轮 Kernel Launch 与中间激活的 HBM 读写。

---

## 第二部分：Mirage Persistent Kernel (MPK) — 将整张 LLM 编译为 Mega Kernel

在 Mirage 实现单子图/多算子级别的自动超优化之后，GPU MODE Lecture 79 的核心系统演进直指 LLM 低延迟推理（特别是低 Batch Decode 阶段）的终极性能墙：**即使每一个独立算子都已接近硬件极限，传统“每算子一核函数（Kernel-per-Operator）”的执行范式本身仍构成不可忽略的系统开销**。为此，Mirage 团队进一步构建了 **Mirage Persistent Kernel（MPK）** 编译器与片上运行时，将整张多层、多 GPU 的 LLM 前向图编译为**单个常驻 GPU 的持久化超大核（Persistent Mega Kernel）**。

### 5. 为什么传统推理引擎（即便启用 CUDA Graphs）仍受困于核间边界？

以 vLLM、SGLang 等主流推理引擎为例，单层 Transformer 解码前向通常依次调度 `RMSNorm → QKV Projection → RoPE → Attention → O Projection → AllReduce → Residual + RMSNorm → Gate/Up MLP → SiLU·Mul → Down Projection → AllReduce`。即使全面启用 **CUDA Graphs** 消除了 Host CPU 逐算子发射 CUDA Kernel 的驱动开销，传统执行模型仍存在三大结构性瓶颈：

1. **核间 HBM 往返流量（Inter-Kernel HBM Round-Trips）**：CUDA 的核函数边界是显式的全局存储屏障，前一个算子在片上寄存器/SRAM 算出的激活张量必须写回片外 HBM，再由后一个算子重新从 HBM 加载（或依赖有限且不可控的 L2 Cache 命中）。在低 Batch 解码中，虽然激活张量体积小于权重，但密集的小算子切分（Norm、RoPE、Residual Add、SiLU 等）仍产生大量额外访存事务与延迟暴露。
2. **刚性全局网格同步屏障（Rigid Global Grid Barriers）**：按照 CUDA 执行语义，第 $k$ 个算子的**全部** Thread Blocks 必须彻底执行完毕，第 $k+1$ 个算子的第一个 Thread Block 才允许启动。这意味着即便第 $L$ 层 Attention 中某个 Head 的输出 Tile 已经算完，也无法提前喂给下游的 `O Projection`，必须等待全卡所有 SM 上的全部 Attention Block 全部收尾。
3. **波次量化与长尾 SM 闲置（Wave Quantization & Tail-SM Underutilization）**：在低 Batch（如 $B=1\text{–}16$）解码场景下，单个算子能切分出的 Thread Block 数量往往无法整除 GPU 物理 SM 数（如 H100 的 132 个 SM）。每个核函数收尾阶段的“最后一波（Tail Wave）”仅有少量 SM 在运行，其余大量 SM 处于空转等待状态；整个 LLM 几十层数百个核函数的尾部长尾空转累加起来，会吃掉极高比例的端到端解码时间。

---

### 6. MPK 编译器：从多层 LLM 计算图到 SM 级持久化任务图

**Mirage Persistent Kernel（MPK）** 将上述“逐算子发射”范式彻底重构为“**单次发射、全模型常驻执行**”：

```text
高层 LLM 计算图（多层 Transformer，如 Llama-3 / Qwen3）:
  [RMSNorm] -> [QKV Proj] -> [RoPE] -> [Attention] -> [O Proj] -> [AllReduce] -> [MLP] -> ... (× L 层)
                                           │
                                           ▼  MPK 编译器（结合 Mirage μGraph 超优化）
                      SM 级细粒度任务图（Task Graph） + 事件依赖图（Event Graph）
                                           │
                                           ▼  单次 cudaLaunchKernel 启动
  +======================================================================================+
  |                     Single Persistent Mega Kernel (常驻全部物理 SM)                   |
  |  [Worker Warpgroups]  <== 无锁片上任务队列 ==>  [Scheduler Warps]                     |
  |  执行细粒度计算/NVSHMEM任务                    监听跨 SM Event Counters 并动态派发     |
  +======================================================================================+
```

MPK 编译流程包含三个关键层次：
1. **整图捕获与算子分解（SM-Level Lowering）**：用户以简洁的 Python 接口描述多层 LLM（包含 Paged KV Cache、GQA、RoPE、RMSNorm、SwiGLU MLP 及张量并行 AllReduce）。MPK 将每个粗粒度算子分解为面向单个 SM 的细粒度 **Task（任务）**——例如，将一个大矩阵乘按输出块切分为若干独立的 GEMM Tile Task，将解码 Attention 按 Head 与 KV 分区切分为若干 Attention Tile Task，将相邻的逐元素算子（如 RMSNorm + Linear 或 Residual + RMSNorm）直接利用 Mirage $\mu\text{Graph}$ 融合为单一复合 Task。
2. **依赖精细化建模（Task Graph & Event Graph）**：MPK 不再以“整张算子”为同步边界，而是在编译器静态构造一张 **Task Graph（任务图）** 与一张对应的 **Event Graph（事件图）**：
   - **Task Graph** 中的每个节点代表一个绑定了目标实现内核函数、输入输出张量基址及 Tile 坐标的任务描述符；
   - **Event Graph** 中的每个事件节点（Event）对应一个全局设备内存中的细粒度原子计数器（Event Counter），记录某组上游生产者 Task 尚需完成的触发次数（Trigger Count），以及该事件一旦就绪后应激活的下游消费者 Task 列表。
3. **跨算子软件流水线（Cross-Operator Software Pipelining）**：由于依赖关系下沉至 Tile 级 Event，下游算子无需等待上游算子的全局 Grid Barrier。一旦第 $L$ 层 `QKV Proj` 完成某组 Head 所需的 Q/K/V 分块，对应 Event 计数器归零，空闲 SM 上的 Worker 即可立即拉取该 Head 的 `RoPE + Attention` 任务执行；同理，Attention 产出局部结果后即可与 `O Projection` 及后续层形成密集的流水线重叠，彻底消除波次量化导致的尾部长尾空洞。

---

### 7. 片上分布式运行时：Worker、Scheduler 与跨 SM 事件机制

要在单次 `cudaLaunchKernel` 内高效执行整张 LLM 的数万个细粒度 Task，必须解决**调度开销、全局锁争用与并发死锁**三大系统难题。MPK 在 Mega Kernel 内部构建了一套纯 GPU 端运行的去中心化微运行时（Decentralized On-GPU Runtime）：

- **静态角色划分（Workers vs. Schedulers）**：启动单一持久化核函数时，MPK 将 GPU 上的线程资源静态划分为两类常驻角色：
  - **Worker（工作单元，通常按 SM 映射为 Worker Warpgroups）**：每个 Worker 绑定一个专属的**本地无锁环形任务队列（Local Lock-Free Ring Buffer）**。Worker 在一个轻量级持久化主循环中持续从本地队列弹出就绪 Task 描述符，按任务类型分派到对应的片上计算微内核（如 TMA + WGMMA GEMM、FlashDecoding Attention、Fused RMSNorm 等）执行；完成后对目标事件调用原子递增（`atomicAdd`）发信号通知依赖达成。
  - **Scheduler（调度单元，由极少数专用 SM 或专用 Scheduler Warps 承担）**：同样以去中心化方式分片维护各自的**活跃事件队列（Active Event Queue）**。Scheduler 轮询检查事件计数器是否达到预期触发阈值（使用带 `acquire` 语义的片上访存确保前驱写入对下游可见），一旦某个 Event 触发，Scheduler 立即将该 Event 解锁的下游就绪 Task 推送到对应 Worker 的无锁队列中。
- **无主机干预与零发射延迟**：从第 1 层 Token Embedding / RMSNorm 直到最后一层 LM Head 采样输出，全部任务派发与跨 SM 同步均在 GPU 内部以亚微秒级的设备内存原子操作完成，完全无需返回 CPU Host 端。
- **确定性前向推进（Forward Progress）**：由于每个物理 SM 上常驻的 Worker 数量严格受限于硬件并发槽位上限（不会出现未调度 Block 阻塞等待已调度 Block 释放资源的情况），配合静态无环 Task Graph 拓扑与有界无锁队列，保证整个 Mega Kernel 在单次启动中无死锁、确定性推进直至整轮 Decode 完毕。

---

### 8. 核内多 GPU 通信集成（NVSHMEM）与 Qwen / Llama 低延迟解码加速

在多卡张量并行（Tensor Parallelism, TP）推理场景中，传统方案（如 vLLM / SGLang + NCCL）必须在每一层的 `O Projection` 和 `Down Projection` 之后暂停计算，通过 Host 侧触发 NCCL `AllReduce` 核函数，引入跨卡同步屏障并阻断计算与通信的重叠。

**MPK 直接将 NVSHMEM 集成进 Mega Kernel 内部**：
- **设备端发起的对称内存通信（Device-Initiated RMA）**：多张 GPU 的通信缓冲区注册在 NVSHMEM Symmetric Heap 上。MPK 将跨卡 `AllReduce` / `AllGather` 拆解为细粒度的 **Communication Task**，直接纳入同一张 Task Graph + Event Graph 中。
- **Tile 级计算与通信深度重叠**：当 `O Projection` 或 `Down Projection` 刚刚算出输出张量的前几个分块（Tiles）时，对应 Event 立即触发 NVSHMEM 通信任务，由 Worker 通过 NVLink 直接将局部结果写入远端 GPU 的对称显存并递增远端 Event 计数器；与此同时，其他 SM 上的 Worker 仍在继续计算剩余输出分块。远端 GPU 的局部通信分块一经凑齐，下游的 `Residual + RMSNorm` 任务即可立即启动，把原本串行的“计算 → 全局同步 → NCCL AllReduce → 全局同步 → 下一层计算”彻底压缩为连续重叠的流水线。

#### 低延迟解码实测表现（Qwen / Llama vs. vLLM & SGLang）

在现代开源大语言模型（如 **Llama-3-8B**、**Qwen3-8B** 等系列）的单卡与多卡（如 NVIDIA H100 / B200）低延迟自回归解码（Low-Batch Decode）基准评测中：
- 通过消除数百次独立核函数的全局 Grid Barrier、波次量化尾部空转、核间激活 HBM 往返以及 Host 侧 NCCL 启动开销，**MPK 相比高度优化的 vLLM 与 SGLang 推理引擎取得了显著的端到端低延迟加速（典型单卡/多卡低 Batch 解码加速达 1.2×–1.7×）**；
- 在单请求（$B=1$）解码场景下，MPK 将每 Token 生成延迟一路逼近由“模型总权重体积 ÷ 硬件峰值 HBM 带宽”所决定的物理理论极限（Hardware Roofline）。

---

### 本讲核心脉络总结

| 维度 | Mirage（第一部分，Slides 1–21） | Mirage Persistent Kernel / MPK（第二部分） |
| :--- | :--- | :--- |
| **优化粒度** | 算子子图 / 定制核函数级（如 GQA、GatedMLP、LoRA、QKNorm） | 整张多层多 GPU LLM 前向计算图（单一持久化 Mega Kernel） |
| **核心抽象** | $\mu\text{Graph}$（Kernel / GPC / Thread Block / Thread 多级图） | SM 级 **Task Graph** + 细粒度 **Event Graph** |
| **核心机制** | 抽象表达式一阶逻辑剪枝 + 有限域概率等价验证 + 后端布局/内存优化 | 片上解耦 **Worker Warpgroups + Scheduler Warps** + 无锁队列 + 核内 **NVSHMEM** |
| **解决的核心瓶颈** | 手工编写 CUDA/Triton 融合算子工程量巨大、跨层级优化无法靠固定规则穷举 | 逐算子执行（含 CUDA Graphs）的核间 HBM 往返、全局 Grid Barrier 与波次量化尾延迟 |
| **代表收益** | H100 单算子子图最高超越最优基线 **2.7×**（跨平台综合最高 **3.3×**），H100 GPC AllReduce 单核 Attention **2.2×** | Qwen / Llama 低 Batch 解码相比 vLLM / SGLang 实现 **1.2×–1.7×** 端到端低延迟加速，逼近 HBM 带宽屋顶线 |
