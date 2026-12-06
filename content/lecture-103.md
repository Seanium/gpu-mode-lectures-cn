本讲为 GPU MODE Lecture 103（2026 年 4 月 18 日），由 Colfax Research 的 Jack Carlisle、Jay Shah、Reuben Stern 与 Paul VanKoughnett 呈现，系统建立 CuTe 布局代数的严格数学基础与范畴论解释，并据此推导出针对可处理布局的通用复合算法。

## 导览与课程大纲

### Slide 001 · 标题页：CuTe 布局代数基础与范畴论解释

![Slide 001：CuTe 布局代数基础与范畴论解释](/assets/slides/lecture-103/slide-001.jpg)

**标题**：CuTe 布局代数基础与范畴论解释（*Fundamentals of CuTe Layout Algebra and Category-theoretic Interpretation*）

**作者与机构**：Colfax Research —— Jack Carlisle、Jay Shah、Reuben Stern、Paul VanKoughnett

**日期**：2026 年 4 月 18 日

**顶栏导航结构**：大纲（Outline） · CuTe 布局（CuTe layouts） · CuTe 布局代数（CuTe layout algebra） · 范畴（Categories） · 布局的范畴（Categories of layouts） · 复合算法（The composition algorithm）

---

### Slide 002 · 课程目录

![Slide 002：课程目录](/assets/slides/lecture-103/slide-002.jpg)

本讲共包含五个核心部分：

1. **CuTe 布局**（CuTe layouts）
2. **CuTe 布局代数**（CuTe layout algebra）
3. **范畴**（Categories）
4. **布局的范畴**（Categories of layouts）
5. **复合算法**（The composition algorithm）

---

## 第一部分：CuTe 布局（CuTe Layouts）

### Slide 003 · 动机：GEMM 内核

![Slide 003：GEMM 内核动机](/assets/slides/lecture-103/slide-003.jpg)

考虑一个用于计算矩阵乘法 $C = AB$ 的 GEMM 内核。

---

### Slide 004 · 操作数与高秩张量

![Slide 004：GEMM 与高秩张量形状](/assets/slides/lecture-103/slide-004.jpg)

操作数 $A$、$B$ 与输出 $C$ 均为**张量**（tensors）：

| 张量 | 形状（Shape） |
| :---: | :---: |
| $A$ | $(M, K)$ |
| $B$ | $(K, N)$ |
| $C$ | $(M, N)$ |

更高秩（higher rank）的张量同样十分常见（例如多头注意力机制中的 $Q, K, V$）：

| 张量 | 形状（Shape） |
| :---: | :---: |
| $Q$ | $(B, M, H, D)$ |
| $K$ | $(B, N, H, D)$ |
| $V$ | $(B, N, H, D)$ |

---

### Slide 005 · CuTe 中张量与布局的表示

![Slide 005：CuTe 布局表示 L = S : D](/assets/slides/lecture-103/slide-005.jpg)

在 CuTe 中，一个张量由一个**迭代器**（iterator）和一个**布局**（layout）共同指定：

$$L = S : D$$

其中 $S$ 为形状（shape），$D$ 为步幅（stride）。

**示例**：

- $L = (4, 6) : (6, 1)$
- $L = (8, 8) : (1, 0)$
- $L = (5, 5) : (20, 2)$
- $L = ((2, 3), (4, 2)) : ((4, 16), (1, 8))$

---

### Slide 006 · 行主序与列主序布局图示

![Slide 006：行主序与列主序布局](/assets/slides/lecture-103/slide-006.jpg)

本页对比了两个形状同为 $(4, 6)$ 的二维紧凑布局，并附带讲者手写标注（左侧标注 `Row major`，右侧标注 `Column Major`）：

**左图：行主序（Row major）** $L = (4, 6) : (6, 1)$
- 沿列方向（向右）步幅为 $+1$，同一行元素在内存中连续（`contiguous`）；
- 沿行方向（向下）步幅为 $+6$。

| 0 | 1 | 2 | 3 | 4 | 5 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 6 | 7 | 8 | 9 | 10 | 11 |
| 12 | 13 | 14 | 15 | 16 | 17 |
| 18 | 19 | 20 | 21 | 22 | 23 |

**右图：列主序（Column major）** $L = (4, 6) : (1, 4)$
- 沿行方向（向下）步幅为 $+1$，同一列元素在内存中连续（`contiguous`）；
- 沿列方向（向右）步幅为 $+4$。

| 0 | 4 | 8 | 12 | 16 | 20 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 5 | 9 | 13 | 17 | 21 |
| 2 | 6 | 10 | 14 | 18 | 22 |
| 3 | 7 | 11 | 15 | 19 | 23 |

---

### Slide 007 · 广播布局与跨步布局图示

![Slide 007：广播布局与跨步布局](/assets/slides/lecture-103/slide-007.jpg)

本页展示了另外两种典型二维布局（附带讲者手写标注）：

**左图：广播布局（Broadcast layout）** $L = (4, 6) : (1, 0)$
- 列步幅为 $0$，同一行的所有列映射到相同的偏移量；
- 手写批注：将形状为 $4$ 的向量广播为形状为 $4 \times 6$ 的矩阵（`vector of shape 4 ~> matrix of shape 4x6`）。

| 0 | 0 | 0 | 0 | 0 | 0 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1 | 1 | 1 | 1 | 1 |
| 2 | 2 | 2 | 2 | 2 | 2 |
| 3 | 3 | 3 | 3 | 3 | 3 |

**右图：跨步布局（Strided layout）** $L = (4, 6) : (12, 1)$
- 沿列方向步幅为 $+1$，沿行方向步幅为 $+12$（行间跳过 $6$ 个元素的间隔）。

| 0 | 1 | 2 | 3 | 4 | 5 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 12 | 13 | 14 | 15 | 16 | 17 |
| 24 | 25 | 26 | 27 | 28 | 29 |
| 36 | 37 | 38 | 39 | 40 | 41 |

---

### Slide 008 · 交错分块（嵌套）布局图示

![Slide 008：层次化交错分块布局](/assets/slides/lecture-103/slide-008.jpg)

本页展示了嵌套分块布局：

$$L = ((2, 3), (4, 2)) : ((4, 16), (1, 8))$$

**图示与手写批注解析**：
- 逻辑形状为 $6 \times 8$（`Logical shape 6 x 8`，由 $2 \times 3 = 6$ 行与 $4 \times 2 = 8$ 列组成），整体呈现交错排布（`Interleaved`）；
- 图中用黄、红、绿、蓝等色线标记了各个 $2 \times 4$ 的子块（tile），批注指出：**每个 $2 \times 4$ 子块在内存中都是连续存放的**（`Each 2x4 tile is contiguous in memory`）；
- 块内列步幅 $+1$、行步幅 $+4$；跨列子块步幅 $+8$，跨行子块步幅 $+16$。

| 0 | 1 | 2 | 3 | 8 | 9 | 10 | 11 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 5 | 6 | 7 | 12 | 13 | 14 | 15 |
| 16 | 17 | 18 | 19 | 24 | 25 | 26 | 27 |
| 20 | 21 | 22 | 23 | 28 | 29 | 30 | 31 |
| 32 | 33 | 34 | 35 | 40 | 41 | 42 | 43 |
| 36 | 37 | 38 | 39 | 44 | 45 | 46 | 47 |

---

### Slide 009 · `mma.sync` 指令的累加器布局

![Slide 009：mma.sync 累加器布局](/assets/slides/lecture-103/slide-009.jpg)

$$L = ((4, 8), (2, 2)) : ((32, 1), (16, 8))$$

**图注**：`mma.sync` 指令的累加器布局（*Figure: Accumulator layout for a `mma.sync` instruction*）。

**图示与手写批注解析**：
- 形状第一模态 $(4, 8)$ 标注为 `32 threads`（一个 Warp 的 32 个线程），第二模态 $(2, 2)$ 标注为 `4 values`（每个线程持有的 4 个寄存器片段 `{c0, c1, c2, c3}`）；
- 表格（来自 NVIDIA PTX 规范，底部标注 `%laneid:{fragments}`）展示了 $16 \times 8$ 矩阵中各元素到线程与寄存器的映射：
  - 第 0 行：列 0–1 属于 `T0: {c0, c1}`，列 2–3 属于 `T1: {c0, c1}`，列 4–5 属于 `T2: {c0, c1}`，列 6–7 属于 `T3: {c0, c1}`；
  - 第 1 行：由 `T4` 至 `T7` 持有 `{c0, c1}`，依此类推至第 7 行由 `T28` 至 `T31` 持有 `{c0, c1}`；
  - 第 8–15 行重复相同的线程排布，但持有后两个寄存器 `{c2, c3}`（对应行步幅 $8$）。

---

### Slide 010 · `wgmma` 指令的累加器布局

![Slide 010：wgmma 累加器布局](/assets/slides/lecture-103/slide-010.jpg)

$$L = ((4, 8, 4), (2, 2, 8)) : ((128, 1, 16), (64, 8, 512))$$

**图注**：`wgmma` 指令的累加器布局（*Figure: Accumulator layout for a `wgmma` instruction*）。

**图示与手写批注解析**：
- 形状第一模态 $(4, 8, 4)$ 标注为 `128 threads`（其中外层 `4` 标注为 `4 warps`），第二模态 $(2, 2, 8)$ 对应每线程 32 个寄存器值；
- 手写映射说明：`(Thread, Value) ~> logical (M, N)`，即将线程-值坐标映射到 $64 \times 64$ 逻辑矩阵的线性偏移；
- 图表右侧用花括号将 64 行划分为 4 个连续的 16 行条带，分别由 `Warp 0`（行 0–15，T0–T31）、`Warp 1`（行 16–31，T32–T63）、`Warp 2`（行 32–47，T64–T95）与 `Warp 3`（行 48–63，T96–T127）负责；
- 图中方框标出了 `Thread 0` 在前 16 列中持有的 4 组寄存器片段：`T0:{d0, d1}`（行 0 列 0–1）、`T0:{d4, d5}`（行 0 列 8–9）、`T0:{d2, d3}`（行 8 列 0–1）与 `T0:{d6, d7}`（行 8 列 8–9），底部标注 `(tid % 128) : fragments`。

---

### Slide 011 · 反例：并非所有标号都对应合法布局

![Slide 011：非布局反例与 Swizzle 需求](/assets/slides/lecture-103/slide-011.jpg)

并非所有网格标号方式都对应一个合法的（纯线性）布局。

**反例（Non-example）**：考虑如下 $2 \times 2$ 网格标号：

| 0 | 1 |
| :---: | :---: |
| 3 | 2 |

$$L = (2, 2) : (?, ?)$$

- 手写推理标注：第一行向右增量为 $+1$，要求列步幅为 $1$；第一列向下从 $0$ 到 $3$，要求行步幅为 $3$；但由此推出右下角 $(1, 1)$ 的值必为 $3 + 1 = 4 \neq 2$，产生矛盾。
- 需要借助**带 Swizzle 函数的布局**（layout with swizzle function，手写批注称作 `Composed Layout`）才能表示这种映射。

---

### Slide 012 · 坐标函数的定义

![Slide 012：坐标函数定义](/assets/slides/lecture-103/slide-012.jpg)

前面展示的网格图像描绘的正是布局 $L$ 的**坐标函数**（coordinate function）。

**记号（Notation）**：若 $S$ 是一个嵌套元组（nested tuple），记：

$$[0, S) = \{ X \mid \operatorname{prof}(X) = \operatorname{prof}(S) \text{ 且 } 0 \le x_i < s_i \}$$

手写批注举例说明了轮廓相等（profile equality）的含义：$\operatorname{prof}(((3, 2), 2)) = \operatorname{prof}(((1, 1), 4))$，即只要括号嵌套结构一致，轮廓就相同。

**定义（坐标函数，Coordinate function）**：若 $L = S : D$ 是一个布局，则 $L$ 的**坐标函数**由内积映射给出：

$$[0, S) \xrightarrow{\; D \cdot \;} \mathbb{Z}$$

$$X \longmapsto D \cdot X$$

---

### Slide 013 · 坐标函数计算示例

![Slide 013：坐标函数示例](/assets/slides/lecture-103/slide-013.jpg)

以布局 $L = ((3, 2), 2) : ((4, 0), 2)$ 为例，其坐标函数 $[0, S) \xrightarrow{D \cdot} \mathbb{Z}$（其中 $D = ((4, 0), 2)$）将 $[0, S)$ 中的全部 12 个嵌套坐标映射到整数偏移：

| 坐标 $X \in [0, S)$ | 内积计算 $D \cdot X$（按原页展示） | 输出值 |
| :---: | :--- | :---: |
| $((0, 0), 0)$ | $4 \cdot 0 + 0 \cdot 0 + 2 \cdot 0$ | $0$ |
| $((1, 0), 0)$ | $4 \cdot 1 + 0 \cdot 0 + 2 \cdot 0$ | $4$ |
| $((2, 0), 0)$ | $4 \cdot 2 + 0 \cdot 1 + 2 \cdot 0$（注：原页第二项笔误印作 $0 \cdot 1$，乘积仍为 $0$） | $8$ |
| $((0, 1), 0)$ | $4 \cdot 0 + 0 \cdot 1 + 2 \cdot 0$ | $0$ |
| $((1, 1), 0)$ | $4 \cdot 1 + 0 \cdot 0 + 2 \cdot 0$（注：原页第二项印作 $0 \cdot 0$，结果不变） | $4$ |
| $((2, 1), 0)$ | $4 \cdot 2 + 0 \cdot 0 + 2 \cdot 0$（注：原页第二项印作 $0 \cdot 0$，结果不变） | $8$ |
| $((0, 0), 1)$ | $4 \cdot 0 + 0 \cdot 1 + 2 \cdot 1$（注：原页第二项印作 $0 \cdot 1$，结果不变） | $2$ |
| $((1, 0), 1)$ | $4 \cdot 1 + 0 \cdot 1 + 2 \cdot 1$（注：原页第二项印作 $0 \cdot 1$，结果不变） | $6$ |
| $((2, 0), 1)$ | $4 \cdot 2 + 0 \cdot 0 + 2 \cdot 1$ | $10$ |
| $((0, 1), 1)$ | $4 \cdot 0 + 0 \cdot 0 + 2 \cdot 1$（注：原页第二项印作 $0 \cdot 0$，结果不变） | $2$ |
| $((1, 1), 1)$ | $4 \cdot 1 + 0 \cdot 1 + 2 \cdot 1$ | $6$ |
| $((2, 1), 1)$ | $4 \cdot 2 + 0 \cdot 1 + 2 \cdot 1$ | $10$ |

讲者手写圈出了左侧全部 12 个输入集合 $[0, S)$ 与右侧对应的 12 个整数输出值。

---

### Slide 014 · 评注：为何无法直接复合坐标函数

![Slide 014：坐标函数无法直接复合](/assets/slides/lecture-103/slide-014.jpg)

**评注（Remark）**：坐标函数具有如下输入输出类型：

- **输入**：嵌套元组（nested tuples）；
- **输出**：整数（integers）。

**无法对它们直接进行函数复合！**

我们可以允许布局接收更一般的输入（例如不同粒度的元组或单个整数）。为此，首先需要建立一套处理嵌套元组的术语体系。

---

### Slide 015 · 嵌套元组的基本术语

![Slide 015：嵌套元组基本术语](/assets/slides/lecture-103/slide-015.jpg)

**示例定义（Definition by example）**：考虑嵌套元组 $S = (4, (5, 5), (2, (3, 3)))$：

1. $S$ 的**模态**（modes）为：$4$，$(5, 5)$，$(2, (3, 3))$；
2. $S$ 的**条目**（entries）为：$4, 5, 5, 2, 3, 3$；
3. $S$ 的**秩**（rank）即顶层模态的个数：$\operatorname{rank}(S) = 3$；
4. $S$ 的**长度**（length）即所有叶子条目的个数：$\operatorname{len}(S) = 6$；
5. $S$ 的**大小**（size）即所有条目的乘积：$\operatorname{size}(S) = 1800$。

---

### Slide 016 · 嵌套元组的细化关系

![Slide 016：嵌套元组细化定义](/assets/slides/lecture-103/slide-016.jpg)

**定义（Definition）**：

1. 我们称 $S$ **细化**（refines）$S'$，记作：

$$S \twoheadrightarrow S'$$

当且仅当 $S$ 可以通过将 $S'$ 中的若干条目替换为**具有相同大小（size）的嵌套元组**而得到。

**手写批注与示例**：
- `refines` 上方批注：在 CuTe 术语中也常称作“兼容于”（`"compatible with"`）；
- 下方手写示例：$((2, 2), (5, 5)) \twoheadrightarrow (4, 25)$，即 $S \twoheadrightarrow S'$（将 $4$ 替换为 $(2, 2)$，将 $25$ 替换为 $(5, 5)$）。

---

### Slide 017 · 嵌套元组细化格示例

![Slide 017：嵌套元组细化格示例](/assets/slides/lecture-103/slide-017.jpg)

**示例（嵌套元组细化，Nested tuple refinements）**：

所有被 $S = ((2, 3), (4, 2))$ 所细化的嵌套元组构成如下偏序格：

```text
           ((2, 3), (4, 2))
             ↙          ↘
     ((2, 3), 8)      (6, (4, 2))
             ↘          ↙
                (6, 8)
                  ↓
                  48
```

图中所有箭头均为细化箭头 $\twoheadrightarrow$；讲者额外画出了从 $((2, 3), 8)$ 直接指向 $48$ 的虚线与实线箭头，示意细化关系具有传递性。

---

### Slide 018 · 反字典序同构的定义

![Slide 018：反字典序同构定义](/assets/slides/lecture-103/slide-018.jpg)

**定义（Definition）**：若 $S = (s_1, \dots, s_m)$ 是一个大小为 $N$ 的（嵌套）元组，则**反字典序同构**（colexicographic isomorphism）定义为如下双射：

$$[0, S) \xrightarrow{\;\cong\;} [0, N)$$

正向映射 $\operatorname{colex}$：

$$(x_1, \dots, x_m) \xmapsto{\;\operatorname{colex}\;} \sum_{i=1}^{m} s_1 \cdots s_{i-1} x_i$$

逆向映射 $\operatorname{colex}^{-1}$：

$$\left( \left\lfloor \frac{x}{s_1 \cdots s_{i-1}} \right\rfloor \bmod s_i \right)_{i=1}^{m} \xleftarrow{\;\operatorname{colex}^{-1}\;} x$$

---

### Slide 019 · 反字典序同构计算示例

![Slide 019：反字典序同构示例](/assets/slides/lecture-103/slide-019.jpg)

对于 $S = ((3, 2), 2)$（总大小 $N = 12$），反字典序同构 $\operatorname{colex} : [0, S) \xrightarrow{\;\sim\;} [0, 12)$ 的完整映射表如下：

| $[0, ((3, 2), 2))$ | $\operatorname{colex}$ 映射结果 $[0, 12)$ |
| :---: | :---: |
| $((0, 0), 0)$ | $0$ |
| $((1, 0), 0)$ | $1$ |
| $((2, 0), 0)$ | $2$ |
| $((0, 1), 0)$ | $3$ |
| $((1, 1), 0)$ | $4$ |
| $((2, 1), 0)$ | $5$ |
| $((0, 0), 1)$ | $6$ |
| $((1, 0), 1)$ | $7$ |
| $((2, 0), 1)$ | $8$ |
| $((0, 1), 1)$ | $9$ |
| $((1, 1), 1)$ | $10$ |
| $((2, 1), 1)$ | $11$ |

---

### Slide 020 · 一般细化情形的反字典序同构

![Slide 020：逐条目反字典序同构](/assets/slides/lecture-103/slide-020.jpg)

更一般地，若 $S$ 细化 $S'$（$S \twoheadrightarrow S'$），则存在一个反字典序同构（手写标注映射名 $\operatorname{colex}$）：

$$[0, S) \xrightarrow[\;\operatorname{colex}\;]{\;\cong\;} [0, S')$$

其计算方式是将相同的反字典序公式**逐条目**（“entrywise”）应用到 $S'$ 的每个被细化的位置上。

---

### Slide 021 · 细化格上的兼容坐标输入示例

![Slide 021：细化格与等价合法坐标输入](/assets/slides/lecture-103/slide-021.jpg)

本页左右对照展示了 $S = ((2, 3), (4, 2))$ 的细化格与对应坐标点之间的双射关系：

- **左图**（手写标题 `Refinements of S = ((2, 3), (4, 2))`）：
  $((2, 3), (4, 2))$ 分别细化 $((2, 3), 8)$ 与 $(6, (4, 2))$，二者共同细化 $(6, 8)$，最终细化标量 $48$。
- **右图**（各节点间由双向箭头 $\leftrightarrow$ 连接，表示逐条目反字典序同构）：
  - 顶层坐标 $((0, 1), (3, 0))$ 被圈出，标注为：`valid input for coordinate fn of L`（布局 $L$ 坐标函数的原始合法输入）；
  - 下方通过同构对应的坐标 $((0, 1), 3)$、$(2, (3, 0))$、$(2, 3)$ 以及标量 $20$ 被统一圈出，标注为：`ALSO valid inputs!`（同样都是合法输入，因为 $0 + 2 \cdot 1 = 2$，$3 + 4 \cdot 0 = 3$，$2 + 6 \cdot 3 = 20$）。

---

### Slide 022 · 布局函数 $\Phi_L$ 的定义

![Slide 022：布局函数定义](/assets/slides/lecture-103/slide-022.jpg)

我们尤其关注整数输入的情形。

**定义（Definition）**：布局 $L = S : D$ 的**布局函数**（layout function）$\Phi_L$ 定义为如下复合映射：

$$[0, \operatorname{size}(L)) \xrightarrow{\;\operatorname{colex}^{-1}\;} [0, S) \xrightarrow{\;D \cdot\;} \mathbb{Z}$$

即满足交换三角形 $\Phi_L = (D \cdot) \circ \operatorname{colex}^{-1}$：

$$x \longmapsto (x_1, \dots, x_m) \longmapsto d_1 x_1 + \cdots + d_m x_m$$

---

### Slide 023 · 布局函数计算示例

![Slide 023：布局函数计算示例](/assets/slides/lecture-103/slide-023.jpg)

**示例（Example）**：考虑行主序布局 $L = (5, 3) : (3, 1)$。

其布局函数 $\Phi_L : [0, 15) \to \mathbb{Z}$ 分解为两步（讲者用蓝色手写分别圈出两步，称 $\operatorname{colex}^{-1}$ 为 `"Shape fn"`，称 $(3, 1) \cdot$ 为 `"Stride fn"`）：

$$[0, 15) \xrightarrow{\;\operatorname{colex}^{-1}\;} [0, 5) \times [0, 3) \xrightarrow{\;(3, 1) \cdot\;} \mathbb{Z}$$

代入具体输入 $x = 11$：
1. 先经 $\operatorname{colex}^{-1}$ 解码为二维坐标：$(11 \bmod 5,\; \lfloor 11 / 5 \rfloor \bmod 3) = (1, 2)$；
2. 再与步幅 $(3, 1)$ 做内积：$3 \cdot 1 + 1 \cdot 2 = 5$。

因此 $\Phi_L(11) = 5$。

---

## 第二部分：CuTe 布局代数（CuTe Layout Algebra）

### Slide 024 · 布局代数运算概览

![Slide 024：布局代数运算概览](/assets/slides/lecture-103/slide-024.jpg)

交错布局（interleaved layouts）会通过代数运算自然产生：

1. **逻辑除法**（Logical division）：$A \oslash B$
2. **逻辑乘法**（Logical product）：$A \otimes B$
3. 上述运算的各类变体（variants of these）

---

### Slide 025 · 逻辑除法 $A \oslash B$ 可视化示例

![Slide 025：逻辑除法可视化示例](/assets/slides/lecture-103/slide-025.jpg)

本页以彩色网格直观演示**逻辑除法**（手写标题 `Logical division`）：

- **被分块布局** $A = (6, 8) : (1, 6)$（列主序 $6 \times 8$ 矩阵，手写标注外维 $M = 6$、$N = 8$）：

| 0 | 6 | 12 | 18 | 24 | 30 | 36 | 42 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 7 | 13 | 19 | 25 | 31 | 37 | 43 |
| 2 | 8 | 14 | 20 | 26 | 32 | 38 | 44 |
| 3 | 9 | 15 | 21 | 27 | 33 | 39 | 45 |
| 4 | 10 | 16 | 22 | 28 | 34 | 40 | 46 |
| 5 | 11 | 17 | 23 | 29 | 35 | 41 | 47 |

  图中用 6 种颜色将 $A$ 划分为 $3 \times 2$ 个大小为 $2 \times 4$ 的子块（红、黄、草绿、薄荷绿、青、蓝）。

- **分块器（Tiler）** $B = (2, 4) : (1, 6)$（手写标注 `Tile_M` $= 2$，`Tile_N` $= 4$，灰度渐变表示块内元素顺序）：

| 0 | 6 | 12 | 18 |
| :---: | :---: | :---: | :---: |
| 1 | 7 | 13 | 19 |

- **逻辑除法结果**：

$$A \oslash B = ((2, 4), (3, 2)) : ((1, 6), (2, 24))$$

  右侧 $8 \times 6$ 网格将每个颜色子块拉直为单独的一列：
  - 纵轴（第一模态，长度 $\text{Tile\_M} \cdot \text{Tile\_N} = 8$）：手写标注 `Entries within a tile`（单个子块内的 8 个元素）；
  - 横轴（第二模态，长度 $\text{Rest\_M} \cdot \text{Rest\_N} = 6$）：手写标注 `Tiles`（按列主序遍历全部 6 个子块）。

| 0 | 2 | 4 | 24 | 26 | 28 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 3 | 5 | 25 | 27 | 29 |
| 6 | 8 | 10 | 30 | 32 | 34 |
| 7 | 9 | 11 | 31 | 33 | 35 |
| 12 | 14 | 16 | 36 | 38 | 40 |
| 13 | 15 | 17 | 37 | 39 | 41 |
| 18 | 20 | 22 | 42 | 44 | 46 |
| 19 | 21 | 23 | 43 | 45 | 47 |

---

### Slide 026 · 逻辑乘法 $A \otimes B$ 可视化示例

![Slide 026：逻辑乘法可视化示例](/assets/slides/lecture-103/slide-026.jpg)

本页以彩色网格直观演示**逻辑乘法**：

- **基础子块（手写标注 `Tile`）** $A = (3, 3) : (3, 1)$（行主序 $3 \times 3$ 矩阵，灰度渐变）：

| 0 | 1 | 2 |
| :---: | :---: | :---: |
| 3 | 4 | 5 |
| 6 | 7 | 8 |

- **子块排列方式（手写标注 `Arrangements of Tiles`）** $B = (2, 2) : (1, 4)$（4 个彩色格子，注意其跨步步幅 4 使得索引为 0, 1, 4, 5）：

| 0 | 4 |
| :---: | :---: |
| 1 | 5 |

- **逻辑乘法结果**：

$$A \otimes B = ((3, 3), (2, 2)) : ((3, 1), (9, 36))$$

  右侧 $9 \times 4$ 网格中，纵轴标注为 `entries within each tile`（每个 $3 \times 3$ 块内的 9 个元素，按反字典序坐标依次为 $0, 3, 6, 1, 4, 7, 2, 5, 8$），横轴标注为 `Tiles`（4 个按 $B$ 排列的子块，偏移基址分别为 $0, 9, 36, 45$）：

| 0 | 9 | 36 | 45 |
| :---: | :---: | :---: | :---: |
| 3 | 12 | 39 | 48 |
| 6 | 15 | 42 | 51 |
| 1 | 10 | 37 | 46 |
| 4 | 13 | 40 | 49 |
| 7 | 16 | 43 | 52 |
| 2 | 11 | 38 | 47 |
| 5 | 14 | 41 | 50 |
| 8 | 17 | 44 | 53 |

---

### Slide 027 · 逻辑除法与逻辑乘法的严格定义

![Slide 027：逻辑除法与逻辑乘法的定义](/assets/slides/lecture-103/slide-027.jpg)

逻辑除法与逻辑乘法均由更基础的布局运算定义而成。

**定义（Definition）**：

1. $A$ 被 $B$ 的**逻辑除法**（logical division）定义为：

$$A \oslash B = (A \circ B,\; A \circ B^c)$$

其中 $B^c = \operatorname{comp}(B, \operatorname{size}(A))$。

2. $A$ 与 $B$ 的**逻辑乘法**（logical product）定义为：

$$A \otimes B = (A,\; A^c \circ B)$$

其中 $A^c = \operatorname{comp}(A, \operatorname{size}(A) \cdot \operatorname{cosize}(B))$。

手写彩色批注标出了两式内部所依赖的三种基础运算：蓝色指向 $B^c / A^c$（`complementation` 补集）、红色指向 $\circ$（`composition` 复合）、黄色括号指向逗号拼接（`concatenation` 拼接）。

为此，我们需要系统理解四个基础算子：**复合**（composition）、**补集**（complements）、**合并**（coalesce）与**拼接**（concatenation）。

---

### Slide 028 · 什么是布局复合

![Slide 028：布局复合定义](/assets/slides/lecture-103/slide-028.jpg)

什么是**复合**（composition）？

**定义（Definition）**：若 $A$ 与 $B$ 是两个布局，则 $A$ 与 $B$ 的复合是一个布局 $B \circ A$（讲者手写批注：Cris Cecka 在其体系中亦称之为 `"group composition"`），满足以下两个条件：

1. $B \circ A$ 的形状**细化** $A$ 的形状；
2. 布局函数满足函数复合等式：

$$\Phi_{B \circ A} = \Phi_B \circ \Phi_A$$

---

### Slide 029 · 布局复合验证示例

![Slide 029：布局复合示例与验算](/assets/slides/lecture-103/slide-029.jpg)

**示例（复合，Composition）**：

- $A = (4, 6) : (6, 1)$（手写批注：`Row major`）
- $B = (12, 4) : (4, 1)$（手写批注：`Row major`）

二者的复合布局为：

$$B \circ A = ((2, 2), 6) : ((24, 1), 4)$$

**代入 $x = 3$ 进行检验**（Check，手写标出每一步先通过 $\operatorname{colex}^{-1}$ 将整数解码为元组坐标）：
- $\Phi_A(3) = (3, 0) \cdot (6, 1) = 18$
- $\Phi_B(18) = (6, 1) \cdot (4, 1) = 25$
- $\Phi_{B \circ A}(3) = ((1, 1), 0) \cdot ((24, 1), 4) = 25$

结果完全一致（打勾验算通过）。

---

### Slide 030 · 什么是布局拼接

![Slide 030：布局拼接定义与示例](/assets/slides/lecture-103/slide-030.jpg)

什么是**拼接**（concatenation）？

**定义（Definition）**：若 $L = S : D$ 与 $L' = S' : D'$ 是两个布局，则它们的**拼接**定义为：

$$(L, L') = (S, S') : (D, D')$$

**示例（拼接，Concatenation）**：若 $L = (2, 2) : (2, 1)$ 且 $L' = (3, 5) : (1, 3)$，则：

$$(L, L') = ((2, 2), (3, 5)) : ((2, 1), (1, 3))$$

---

### Slide 031 · 什么是布局补集

![Slide 031：布局补集与紧凑布局定义](/assets/slides/lecture-103/slide-031.jpg)

什么是**补集**（complementation）？

**定义（Definition）**：若 $L$ 是一个布局且 $N$ 是一个整数，则 $L' = \operatorname{comp}(L, N)$ 是一个满足以下条件的布局：

1. 拼接布局 $(L, L')$ 是**紧凑的**（compact）；
2. $\operatorname{size}(L) \cdot \operatorname{size}(L') = N$。

**右侧讲者手写补充定义（紧凑布局）**：
若 $A$ 是一个布局，称 $A$ 是**紧凑的**（compact），当且仅当其布局函数 $[0, \operatorname{size}(A)) \xrightarrow{\Phi_A} \mathbb{Z}$ 的像恰好为 $[0, \operatorname{size}(A)) \subseteq \mathbb{Z}$，并且构成双射（`Layout function is a bijection`），即 $[0, \operatorname{size}(A)) \xrightarrow{\;\cong\;} [0, \operatorname{size}(A))$。

---

### Slide 032 · 布局补集示例

![Slide 032：布局补集示例](/assets/slides/lecture-103/slide-032.jpg)

**示例（补集，Complement）**：若 $L = (3, 7) : (2, 30)$ 且 $N = 210$，则：

$$L' = \operatorname{comp}(L, N) = (2, 5) : (1, 6)$$

因为拼接布局：

$$(L', L) = ((2, 5), (3, 7)) : ((1, 6), (2, 30))$$

是大小为 $2 \cdot 5 \cdot 3 \cdot 7 = 210$ 的紧凑布局（注：原页印刷为 $(L, L')$，讲者手写用双向交换箭头更正为 $(L', L)$ 以与右侧顺序对齐，并连线标出了各步幅前缀积关系：$1 \to 2 \to 6 \to 30$）。

---

### Slide 033 · 什么是布局合并

![Slide 033：布局合并定义](/assets/slides/lecture-103/slide-033.jpg)

什么是**合并**（coalesce）？

**定义（Definition）**：若 $L$ 是一个布局，则 $\operatorname{coal}(L)$ 通过以下两步获得：

1. 将 $L$ **展平**（flattening $L$）；
2. 尽可能地**合并相邻模态**（consolidating adjacent modes）：

$$s_i, s_{i+1} : d_i, d_{i+1} \;\leadsto\; s_i s_{i+1} : d_i \qquad \text{当 } s_i d_i = d_{i+1} \text{ 时}$$

这一操作在不改变布局函数 $\Phi_L$ 的前提下“化简”了布局表示。

---

### Slide 034 · 布局合并示例

![Slide 034：布局合并示例](/assets/slides/lecture-103/slide-034.jpg)

**示例（合并，Coalesce）**：若 $L = (2, 3, 2, 3) : (12, 6, 1, 2)$，则：

$$\operatorname{coal}(L) = (2, 3, 6) : (12, 6, 1)$$

**手写验算标注**：对第三、第四模态检查条件 $s_i \cdot d_i = d_{i+1}$，有 $2 \cdot 1 = 2$，满足合并条件，因此将 $(2, 3) : (1, 2)$ 合并为 $6 : 1$（`combine these modes`）。

---

### Slide 035 · 过渡：计算布局运算的微妙之处

![Slide 035：计算布局运算尤其是复合的微妙之处](/assets/slides/lecture-103/slide-035.jpg)

计算这些布局运算——尤其是**复合**（composition）——是非常微妙的：

---

### Slide 036 · 复合的微妙之处（一）：多线性分解与连续复合

![Slide 036：复合的微妙之处与交换图](/assets/slides/lecture-103/slide-036.jpg)

**复合的微妙之处（Composition subtleties）**：

若 $A$ 是一个布局，则其布局函数 $\Phi_A$ 具有如下分解形式（讲者手写批注在 $D \cdot$ 上方标注 `multilinear` 多线性映射）：

$$[0, M) \xrightarrow{\;\operatorname{colex}^{-1}\;} [0, S) \xrightarrow{\;D \cdot\;} [0, N)$$

底部直箭头为 $\Phi_A : [0, M) \to [0, N)$。

若将 $\Phi_A$ 与另一个布局函数 $\Phi_B$ 复合，我们得到两段拼接的分解图：

$$[0, M) \xrightarrow{\;\operatorname{colex}^{-1}\;} [0, S) \xrightarrow{\;D \cdot\;} [0, N) \xrightarrow{\;\operatorname{colex}^{-1}\;} [0, T) \xrightarrow{\;E \cdot\;} [0, K)$$

底部依次为 $[0, M) \xrightarrow{\Phi_A} [0, N) \xrightarrow{\Phi_B} [0, K)$。

---

### Slide 037 · 复合的微妙之处（二）：复合布局何时存在

![Slide 037：复合布局的存在性问题](/assets/slides/lecture-103/slide-037.jpg)

**复合的微妙之处（Composition subtleties）**：

**问题（Q）**：我们能否始终将 $\Phi_B \circ \Phi_A$ 重新分解为单个布局函数的三角形形式（即寻找某个细化形状 $[0, S')$ 与步幅 $D'$）？

$$[0, M) \xrightarrow{\;\operatorname{colex}^{-1}\;} \;?\; \xrightarrow{\;?\cdot\;} [0, K)$$

其中底部直箭头为 $\Phi_B \circ \Phi_A : [0, M) \to [0, K)$（手写批注在问号处写上 $[0, S')$ 与 $D' \cdot$）。

**回答（A）**：**并非总是可以！** 我们的目标是找出能够保证复合布局 $B \circ A$ 必然存在的充分/充要条件。

---

### Slide 038 · 阶段小结

![Slide 038：布局与代数运算阶段小结](/assets/slides/lecture-103/slide-038.jpg)

**回顾（Recap）**：

1. **布局至关重要**：
   - 刻画数据在内存中的存储方式；
   - 刻画数据在计算执行单元（agents，如线程/Warp/Warpgroup）之间的划分方式。
2. **我们需要操作的核心运算**：
   - 逻辑除法（Logical division）；
   - 逻辑乘法（Logical product）；
   - 复合（Composition）；
   - 补集（Complement）。

---

### Slide 039 · 引入可处理布局的动机

![Slide 039：限制到可处理布局的动机](/assets/slides/lecture-103/slide-039.jpg)

通过将研究范围限制在**可处理布局**（tractable layouts）上，我们可以建立一套既直观又强大的布局数学理论。这类布局同时具备两大特质：

1. **表达力足够强**：能够完整支持我们关心的所有核心操作（置换、切片、广播、划分等）；
2. **结构足够简洁**：能够支撑清晰优雅的数学理论。

---

### Slide 040 · 可处理布局的定义

![Slide 040：可处理布局的定义](/assets/slides/lecture-103/slide-040.jpg)

**定义（Definition）**：我们称一个布局 $L$ 是**可处理的**（tractable），如果 $L$ 可以通过对某个**列主序布局**（column major layout）施加以下操作得到：

1. 置换模态（permuting modes）；
2. 删除模态（removing modes）；
3. 插入步幅为 $0$ 的模态（inserting modes with stride 0）；
4. 重新加括号（reparenthesizing）。

**评注（Remark）**：同样可以给出一个显式的**整除性条件**（explicit divisibility condition）来等价刻画可处理布局。

---

### Slide 041 · 可处理布局的三类典型示例

![Slide 041：紧凑、跨步与广播可处理布局示例](/assets/slides/lecture-103/slide-041.jpg)

**示例（紧凑布局，Compact layouts）**：
若 $L$ 是紧凑的，则 $L$ 是可处理的。例如：

$$L = ((2, 2), (2, 2)) : ((8, 1), (4, 2))$$

**示例（跨步布局，Strided layouts）**：
若 $L$ 由某个可处理布局通过删除模态得到，则 $L$ 是可处理的。例如：

$$L = (8, 8) : (1, 16)$$

**示例（广播布局，Broadcast layouts）**：
若 $L$ 由某个可处理布局通过追加步幅为 $0$ 的模态得到，则 $L$ 是可处理的。例如：

$$L = (128, 128) : (1, 0)$$

---

## 第三部分：范畴论基础（Categories）

### Slide 042 · 将布局理论与抽象代数及范畴论相连接

![Slide 042：连接布局理论与范畴论](/assets/slides/lecture-103/slide-042.jpg)

我们的目标是将布局理论与抽象代数中经过充分检验的成熟概念——尤其是**范畴**（categories）——建立联系。范畴结构自然广泛地出现在数学、物理与计算机科学之中。

---

### Slide 043 · 范畴的定义

![Slide 043：范畴的定义](/assets/slides/lecture-103/slide-043.jpg)

**定义（Definition）**：一个**范畴**（category）$\mathbf{C}$ 由以下三部分组成：

1. 一族**对象**（objects）：

$$\operatorname{ob}(\mathbf{C}) = \{X, Y, Z, \dots\}$$

2. 一族**态射**（morphisms）：

$$\operatorname{mor}(\mathbf{C}) = \{f, g, h, \dots\}$$

3. 一条**复合规则**（composition rule）：

$$X \xrightarrow{\;f\;} Y \xrightarrow{\;g\;} Z \quad\leadsto\quad X \xrightarrow{\;g \circ f\;} Z$$

手写标注指出了态射 $f : X \to Y$ 的两端术语：$X$ 称为 $f$ 的**定义域**（`domain of f`），$Y$ 称为 $f$ 的**陪域**（`codomain of f`）。

---

### Slide 044 · 范畴示例 1：有限集范畴 `FinSet`

![Slide 044：有限集范畴 FinSet](/assets/slides/lecture-103/slide-044.jpg)

**示例 1（Example 1）**：在范畴 $\mathbf{FinSet}$ 中：

1. 一个对象是一个有限整数区间集合 $[0, n) = \{0, \dots, n - 1\}$（$n \ge 0$）；
2. 一个态射是一个函数：

$$[0, n) \xrightarrow{\;f\;} [0, m)$$

   右侧手写示例：$f : [0, 3) \to [0, 4)$，满足 $f(0) = 2$，$f(1) = 2$，$f(2) = 3$。
3. 复合即为普通的函数复合：

$$[0, n) \xrightarrow{\;f\;} [0, m) \xrightarrow{\;g\;} [0, p) \quad\leadsto\quad [0, n) \xrightarrow{\;g \circ f\;} [0, p)$$

   手写补充：$(g \circ f)(x) = g(f(x))$。

---

### Slide 045 · 范畴示例 2：向量空间范畴 `Vect`

![Slide 045：向量空间范畴 Vect](/assets/slides/lecture-103/slide-045.jpg)

**示例 2（Example 2）**：在范畴 $\mathbf{Vect}$ 中：

1. 一个对象是一个实向量空间 $\mathbb{R}^n$（$n \ge 0$，手写标注 $\mathbb{R}^n = \{(x_1, \dots, x_n) \mid x_i \in \mathbb{R}\}$）；
2. 一个态射是一个矩阵（手写标注维度为 $m \times n$）：

$$\mathbb{R}^n \xrightarrow{\;A\;} \mathbb{R}^m$$

3. 复合即为矩阵乘法（手写标注各矩阵维度分别为 $m \times n$、$p \times m$ 与 $p \times n$）：

$$\mathbb{R}^n \xrightarrow{\;A\;} \mathbb{R}^m \xrightarrow{\;B\;} \mathbb{R}^p \quad\leadsto\quad \mathbb{R}^n \xrightarrow{\;BA\;} \mathbb{R}^p$$

---

### Slide 046 · 范畴示例 3：正整数整除偏序范畴 `Z_{>0}`

![Slide 046：正整数整除范畴 Z>0](/assets/slides/lecture-103/slide-046.jpg)

**示例 3（Example 3）**：在范畴 $\mathbf{Z}_{>0}$ 中：

1. 一个对象是一个正整数 $a$；
2. 若 $a$ 整除 $b$，则存在唯一的态射 $a \to b$；否则不存在态射（右侧手写示例：$7 \to 21$ 存在，而 $7$ 与 $20$ 之间 `No morphism!` 无态射）；
3. 复合规则等价于**整除关系的传递性**（Composition $\Leftrightarrow$ divisibility is transitive）：

$$a \longrightarrow b \longrightarrow c \quad\leadsto\quad a \longrightarrow c$$

底部手写批注：这是一种典型的**偏序集范畴**（`"Poset category"`，即 Partially Ordered set 诱导的范畴），并附带了从 $1$ 指向 $2, 3, 4$ 以及 $2 \to 4$、$2, 3 \to 6$ 的整除有向图示意。

---

### Slide 047 · 函子的定义

![Slide 047：函子的定义](/assets/slides/lecture-103/slide-047.jpg)

范畴之间同样存在态射，称为**函子**（functors）。

**定义（Definition）**：若 $\mathbf{C}$ 与 $\mathbf{D}$ 是两个范畴，则从 $\mathbf{C}$ 到 $\mathbf{D}$ 的一个**函子**是一个映射指派：

$$\mathbf{C} \xrightarrow{\;F\;} \mathbf{D}$$

它将对象与态射分别映为：

$$X \longmapsto FX, \qquad Y \longmapsto FY, \qquad (X \xrightarrow{f} Y) \longmapsto (FX \xrightarrow{Ff} FY)$$

且与复合运算相容（手写补全公式）：

$$F(g \circ f) = Fg \circ Ff$$

其中左侧的 $g \circ f$ 标注为在范畴 $\mathbf{C}$ 中复合（`compose in C`），右侧的 $Fg \circ Ff$ 标注为在范畴 $\mathbf{D}$ 中复合（`compose in D`）。

---

### Slide 048 · 函子示例：从 `FinSet` 到 `Vect` 的线性化函子

![Slide 048：FinSet 到 Vect 的函子示例](/assets/slides/lecture-103/slide-048.jpg)

**示例（Example）**：构造函子 $F : \mathbf{FinSet} \longrightarrow \mathbf{Vect}$：

- 对对象：$[0, n) \longmapsto \mathbb{R}^n$，$[0, m) \longmapsto \mathbb{R}^m$；
- 对态射 $f : [0, n) \to [0, m)$：将其映为线性变换 $Ff : \mathbb{R}^n \to \mathbb{R}^m$（手写批注：`an m x n matrix!`），其矩阵元素定义为：

$$(Ff)_{i, j} = \begin{cases} 1 & f(j) = i \\ 0 & \text{其他情况（else）} \end{cases}$$

**底部手写练习（Exercise）**：验证对任意可复合函数 $f, g$，均有：

$$F(g \circ f) = (Fg)(Ff)$$

即左侧的函数复合（`functional composition`）恰好对应右侧的矩阵乘法（`matrix mult.`）。

---

## 第四部分：布局的范畴（Categories of Layouts）

### Slide 049 · 构造布局范畴的路线图

![Slide 049：构造编码布局的范畴](/assets/slides/lecture-103/slide-049.jpg)

我们希望定义一个范畴，使其中的**态射能够直接编码布局**。

- 首先从**扁平情形**（flat case）入手；
- 随后推广到**嵌套情形**（nested case）。

---

### Slide 050 · 扁平元组范畴 `Tuple` 的定义

![Slide 050：Tuple 范畴的定义](/assets/slides/lecture-103/slide-050.jpg)

**定义（Definition）**：在范畴 $\mathbf{Tuple}$ 中：

1. 一个对象是一个扁平元组 $(s_1, \dots, s_m)$（手写批注：每个分量均为正整数 `positive integers`）；
2. 一个态射 $f : (s_1, \dots, s_m) \to (t_1, \dots, t_n)$ 由一个带基点函数：

$$\alpha : \{*, 1, \dots, m\} \longrightarrow \{*, 1, \dots, n\}$$

   唯一指定，且满足三条公理：
   - $\alpha(*) = *$；
   - 若 $\alpha(i) = \alpha(i') \neq *$，则 $i = i'$（在非 $*$ 像点上单射）；
   - 若 $\alpha(i) = j$（$j \neq *$），则 $s_i = t_j$（被连线的两端条目必须相等）。
3. 复合即为底层映射的函数复合：

$$S \xrightarrow[\;\alpha\;]{\;f\;} T \xrightarrow[\;\beta\;]{\;g\;} U \quad\leadsto\quad S \xrightarrow[\;\beta \circ \alpha\;]{\;g \circ f\;} U$$

---

### Slide 051 · `Tuple` 态射的图示范例

![Slide 051：Tuple 态射图示示例](/assets/slides/lecture-103/slide-051.jpg)

**示例（Example）**：以下四个连线图展示了合法的 $\mathbf{Tuple}$ 态射（注意纵列中的元组条目按**自下而上**顺序编号，左侧手写标注底层为 $i = 1$、上层为 $i = 2$）：

1. **$f : (4, 6) \to (4, 6)$**（手写标注底层映射 $\alpha(1) = 1,\; \alpha(2) = 2$）：
   底层 $4 \mapsto 4$，上层 $6 \mapsto 6$（恒等态射）。
2. **$g : (4, 6) \to (6, 4)$**：
   底层 $4$ 交叉连向上层 $4$（$\alpha(1) = 2$），上层 $6$ 交叉连向底层 $6$（$\alpha(2) = 1$）（置换态射）。
3. **$h : (6, 4) \to (6, 2, 4)$**（手写标注 $\alpha : \{*, 1, 2\} \to \{*, 1, 2, 3\}$，满足 $\alpha(1) = 1,\; \alpha(2) = 3$）：
   底层 $6 \mapsto 6$，上层 $4 \mapsto 4$，陪域中间的条目 $2$ 没有入边（插入态射）。
4. **$k : (8, 8, 3) \to (8, 8)$**：
   底两层 $8 \mapsto 8$、$8 \mapsto 8$，顶层 $3$ 没有出边，即 $\alpha(3) = *$（投影态射）。

---

### Slide 052 · 反例：不合法的 `Tuple` 态射

![Slide 052：非法的 Tuple 态射反例](/assets/slides/lecture-103/slide-052.jpg)

**反例（Non-example）**：下面两张图并不表示合法的 $\mathbf{Tuple}$ 态射（手写批注均标明 `NOT ALLOWED!`）：

1. **左图 $f$**：定义域 $(4, 6)$ 映向陪域 $(4, 6)$，但底层 $4$ 连向顶层 $6$（图中圈出了 $4$ 与 $6$），顶层 $6$ 连向底层 $4$。这违反了公理“若 $\alpha(i) = j$，则 $s_i = t_j$”。
2. **右图 $g$**：定义域 $(5, 5)$ 映向陪域 $(2, 5)$，两条出边同时指向陪域中的同一个 $5$（图中圈出了目标 $5$）。这违反了公理“若 $\alpha(i) = \alpha(i') \neq *$，则 $i = i'$”。

---

### Slide 053 · 通过拼接连线图计算 `Tuple` 态射复合

![Slide 053：拼接连线图实现态射复合](/assets/slides/lecture-103/slide-053.jpg)

我们只需将两个态射的连线图首尾**粘贴**（pasting diagrams）即可得到它们的复合。

**示例（Example）**：
- 给定 $g : (4, 6) \to (6, 4)$（底层 $4 \mapsto$ 上层 $4$，上层 $6 \mapsto$ 底层 $6$）与 $h : (6, 4) \to (6, 2, 4)$（底层 $6 \mapsto$ 底层 $6$，上层 $4 \mapsto$ 顶层 $4$）；
- 沿连线追踪路径（讲者手写描粗了两条完整通路并标注 $(4, 6) \xrightarrow{g} (6, 4) \xrightarrow{h} (6, 2, 4)$）：
  - 底层 $4 \mapsto 4 \mapsto$ 顶层 $4$；
  - 上层 $6 \mapsto 6 \mapsto$ 底层 $6$；
- 最终得到复合态射 $h \circ g : (4, 6) \to (6, 2, 4)$，将 $4$ 映向顶层 $4$、将 $6$ 映向底层 $6$，陪域中间的 $2$ 无入边。

---

### Slide 054 · 数学注记：与算子代数（Operads）的渊源

![Slide 054：与 Operad 理论的数学联系](/assets/slides/lecture-103/slide-054.jpg)

**数学注记（Mathematical Remark）**：

$\mathbf{Tuple}$ 范畴的构造深受**算子代数理论**（theory of operads）启发，经典算子代数包括：

1. 结合算子代数 $\mathsf{Assoc}$（Associative operad）；
2. 交换算子代数 $\mathsf{Comm}$（Commutative operad）；
3. 李算子代数 $\mathsf{Lie}$（Lie operad）。

更精确地说，我们构造的范畴 $\mathbf{Tuple}$（以及稍后引入的各类变体）自然地作为某些（带色）算子代数（colored operads）的**算子范畴**（category of operators）的子范畴出现。

---

### Slide 055 · 由 `Tuple` 态射编码布局的构造方法

![Slide 055：Tuple 态射编码布局的公式](/assets/slides/lecture-103/slide-055.jpg)

每一个 $\mathbf{Tuple}$ 态射都唯一编码了一个 CuTe 布局：

**构造（Construction）**：给定一个 $\mathbf{Tuple}$ 态射：

$$(s_1, \dots, s_m) \xrightarrow[\;\alpha\;]{\;f\;} (t_1, \dots, t_n)$$

我们定义其编码的布局为：

$$L_f = (s_1, \dots, s_m) : (d_1, \dots, d_m)$$

其中每个步幅 $d_i$ 由陪域条目的**前缀积**（手写标注 `prefix product`）或**零**（手写标注 `zero`）确定：

$$d_i = \begin{cases} t_1 \cdots t_{\alpha(i) - 1} & \alpha(i) \neq * \\ 0 & \alpha(i) = * \end{cases}$$

（约定当 $\alpha(i) = 1$ 时，空前缀积等于 $1$。）

---

### Slide 056 · 由 `Tuple` 态射读出布局的四个算例

![Slide 056：四个 Tuple 态射编码的具体布局](/assets/slides/lecture-103/slide-056.jpg)

**示例（Example）**：对 Slide 051 的四个态射逐一应用前缀积公式（讲者用右侧大括号标出计算步幅所取的前缀区间，并手写列出每个编码结果与布局类别）：

1. **态射 $f : (4, 6) \to (4, 6)$**（$4 \mapsto 4,\; 6 \mapsto 6$）：
   - $d_1 = 1$，$d_2 = 4$；
   - $L_f = (4, 6) : (1, 4)$ —— **列主序**（`Col Major`）。
2. **态射 $g : (4, 6) \to (6, 4)$**（$4 \mapsto 4,\; 6 \mapsto 6$ 交叉）：
   - $d_1 = 6$，$d_2 = 1$；
   - $L_g = (4, 6) : (6, 1)$ —— **行主序**（`Row major`）。
3. **态射 $h : (6, 4) \to (6, 2, 4)$**（$6 \mapsto 6,\; 4 \mapsto 4$，中间夹 $2$）：
   - $d_1 = 1$，$d_2 = 6 \cdot 2 = 12$；
   - $L_h = (6, 4) : (1, 12)$ —— **跨步布局**（`Strided layout`）。
4. **态射 $k : (8, 8, 3) \to (8, 8)$**（$\alpha : \{*, 1, 2, 3\} \to \{*, 1, 2\}$，且 $\alpha(3) = *$）：
   - $d_1 = 1$，$d_2 = 8$，$d_3 = 0$；
   - $L_k = (8, 8, 3) : (1, 8, 0)$ —— **广播布局**（`Broadcast layouts`）。

---

### Slide 057 · 反例：并非所有布局都能由 `Tuple` 态射产生

![Slide 057：不可由 Tuple 态射编码的布局反例](/assets/slides/lecture-103/slide-057.jpg)

并非所有布局都来自这一构造。

**示例（Example）**：布局

$$L = (4, 6) : (1, 5)$$

**无法**作为任何 $\mathbf{Tuple}$ 态射 $f$ 的编码布局 $L_f$ 出现（手写批注：`will never arise from a tuple morphism!`）。

原因如图中连线所示：底层 $4 \mapsto 4$ 占据陪域第一位（步幅 $1$），若要使上层 $6$ 获得步幅 $5$，则陪域在 $4$ 与 $6$ 之间必须插入一个条目 `?`，使其满足 $4 \times (?) = 5$，即右侧手写标注的 $5/4$ —— 这不是整数，因而在 $\mathbf{Tuple}$ 中不可能存在！

因此，我们需要精确刻画**究竟哪些布局能由这一构造产生**。

---

### Slide 058 · 回顾可处理布局的定义

![Slide 058：回顾可处理布局的定义](/assets/slides/lecture-103/slide-058.jpg)

回顾**可处理布局**（tractable layout）的概念：

**定义（Definition）**：我们称一个布局 $L$ 是**可处理的**（tractable），如果 $L$ 可以通过对某个列主序布局依次进行以下操作获得：

1. 置换模态（permuting modes）；
2. 删除模态（removing modes）；
3. 插入步幅为 $0$ 的模态（inserting modes with stride 0）；
4. 重新加括号（reparenthesizing）。

---

### Slide 059 · `Tuple` 对应定理

![Slide 059：扁平可处理布局与标准型 Tuple 态射对应定理](/assets/slides/lecture-103/slide-059.jpg)

**对应定理（Correspondence Theorem）**：

1. 由 $\mathbf{Tuple}$ 态射产生的布局，**恰好就是全部扁平可处理布局**（flat tractable layouts）。
2. 在以下两个集合之间存在**一一对应**（one-to-one correspondence）：

$$\{\text{非退化的扁平可处理布局}\} \;\longleftrightarrow\; \{\text{标准型的非退化 } \mathbf{Tuple}\text{ 态射}\}$$

**手写批注解析**：
- **非退化（Non-degenerate）** 含义（右侧标注）：当某个模态的形状为 $1$ 时，其步幅必须规约为 $0$（`shape = 1 => stride = 0`），以消除长度为 $1$ 的冗余步幅歧义；
- **标准型（Standard form）** 含义（底部手写示例）：对于布局 $(4, 6) : (1, 32)$，在陪域中插入单个 $8$ 的态射 $(4, 6) \to (4, 8, 6)$ 与插入三个 $2$ 的态射 $(4, 6) \to (4, 2, 2, 2, 6)$ 编码了完全相同的布局。要求“标准型”即把陪域中所有相邻未映射的间隔条目合并为单个乘积（如 $2 \cdot 2 \cdot 2 = 8$），从而保证表示的唯一性。

---

### Slide 060 · 三类经典布局与三类 `Tuple` 态射的对应

![Slide 060：紧凑、跨步、广播布局对应的 Tuple 态射](/assets/slides/lecture-103/slide-060.jpg)

本页对照列出了三类基本布局及其对应的标准型 $\mathbf{Tuple}$ 态射（右侧为讲者手绘态射图）：

1. **紧凑布局 $\longleftrightarrow$ 置换（Compact layout $\leftrightarrow$ Permutation）**
   - $L = (4, 6) : (6, 1) \;\longleftrightarrow\;$ 置换态射 $(4, 6) \to (6, 4)$（底层 $4 \mapsto$ 上层 $4$，上层 $6 \mapsto$ 底层 $6$）。
2. **跨步布局 $\longleftrightarrow$ 插入（Strided layout $\leftrightarrow$ Insertion）**
   - $L = (4, 6) : (2, 64) \;\longleftrightarrow\;$ 插入态射 $(4, 6) \to (2, 4, 8, 6)$（底层 $4 \mapsto$ 第 2 位 $4$，步幅 $2$；上层 $6 \mapsto$ 第 4 位 $6$，步幅 $2 \cdot 4 \cdot 8 = 64$）。
3. **广播布局 $\longleftrightarrow$ 投影（Broadcast layout $\leftrightarrow$ Projection）**
   - $L = (128, 128) : (128, 0) \;\longleftrightarrow\;$ 态射 $(128, 128) \to (128, 128)$，其中底层 $128 \mapsto$ 上层 $128$（步幅为底部未映射的 $128$），上层 $128$ 映向基点 $*$（步幅 $0$）。

---

### Slide 061 · 核心洞察：态射运算与布局运算的对应

![Slide 061：Tuple 态射运算与布局运算的对应](/assets/slides/lecture-103/slide-061.jpg)

我们为何如此关心这种对应关系？因为：

$$\mathbf{Tuple}\text{ 态射上的运算} \;\leftrightsquigarrow\; \text{布局上的运算}$$

---

### Slide 062 · `Tuple` 态射复合定理与示例

![Slide 062：Tuple 态射复合与布局复合的等价性](/assets/slides/lecture-103/slide-062.jpg)

**示例（复合，Composition）**：
- 态射 $f : (4, 6) \to (4, 2, 6)$（$4 \mapsto 4$，$6 \mapsto 6$，中间间隔 $2$）：编码布局 $L_f = (4, 6) : (1, 8)$；
- 态射 $g : (4, 2, 6) \to (2, 4, 6)$（底层 $4 \mapsto$ 第 2 位 $4$，第 2 位 $2 \mapsto$ 底层 $2$，顶层 $6 \mapsto$ 顶层 $6$）：编码布局 $L_g = (4, 2, 6) : (2, 1, 8)$；
- 粘贴连线图得到复合态射 $g \circ f : (4, 6) \to (2, 4, 6)$（底层 $4 \mapsto$ 第 2 位 $4$，上层 $6 \mapsto$ 顶层 $6$，底层 $2$ 无入边）：
  编码布局为 $L_{g \circ f} = (4, 6) : (2, 8)$（讲者手写框出结果）。

**定理（Theorem）**：若 $\mathbf{Tuple}$ 态射 $f$ 与 $g$ 可复合（即 $f$ 的陪域等于 $g$ 的定义域），则：

$$L_{g \circ f} = L_g \circ L_f$$

---

### Slide 063 · 范畴论表述：扁平情形的实现函子

![Slide 063：Tuple 到 Set 的实现函子](/assets/slides/lecture-103/slide-063.jpg)

**范畴论表述（Categorical formulation）**：

**定理（Theorem）**：存在一个**实现函子**（realization functor，讲者手写补充陪域亦可写作 $\mathbf{FinSet}$，并将态射箭头更明确地标注为布局函数 $\Phi_{L_f}$）：

$$\mathbf{Tuple} \longrightarrow \mathbf{Set}$$

- 对象映射：$S \longmapsto [0, \operatorname{size}(S))$，$T \longmapsto [0, \operatorname{size}(T))$；
- 态射映射：$(S \xrightarrow{f} T) \longmapsto \bigl([0, \operatorname{size}(S)) \xrightarrow{\Phi_{L_f}} [0, \operatorname{size}(T))\bigr)$。

手写补充展示了三元复合 $S \xrightarrow{f} T \xrightarrow{g} U$ 在实现函子下映为 $[0, \operatorname{size}(S)) \xrightarrow{\Phi_{L_f}} [0, \operatorname{size}(T)) \xrightarrow{\Phi_{L_g}} [0, \operatorname{size}(U))$，直接复合即为 $\Phi_{L_{g \circ f}}$。

特别地，若 $f$ 与 $g$ 可复合，则有：

$$L_g \circ L_f = L_{g \circ f}$$

---

### Slide 064 · `Tuple` 态射的补集定理与示例

![Slide 064：Tuple 态射补集示例与定理](/assets/slides/lecture-103/slide-064.jpg)

**示例（补集，Complement）**：
- 给定单射态射 $f : (8, 8) \to (2, 8, 2, 8)$（底层 $8 \mapsto$ 第 2 位 $8$，上层 $8 \mapsto$ 第 4 位 $8$），其编码布局为（手写）：

$$L_f = (8, 8) : (2, 32)$$

- 取陪域 $(2, 8, 2, 8)$ 中所有**未被 $f$ 命中的条目**（即第 1 位 $2$ 与第 3 位 $2$），构造补态射 $f^c : (2, 2) \to (2, 8, 2, 8)$（底层 $2 \mapsto$ 第 1 位 $2$，上层 $2 \mapsto$ 第 3 位 $2$），其编码布局为（手写）：

$$L_{f^c} = (2, 2) : (1, 16)$$

**定理（Theorem）**：若 $f : S \to T$ 是一个单射（injective）$\mathbf{Tuple}$ 态射，则：

$$L_{f^c} = \operatorname{comp}\bigl(L_f,\; \operatorname{size}(T)\bigr)$$

---

### Slide 065 · `Tuple` 态射的合并定理与示例

![Slide 065：Tuple 态射合并示例与定理](/assets/slides/lecture-103/slide-065.jpg)

**示例（合并，Coalesce）**：
- 给定态射 $f : (2, 2, 5, 5) \to (2, 2, 2, 5, 5)$（底层两对 $2 \mapsto 2$ 相邻平行，顶层两对 $5 \mapsto 5$ 相邻平行，中间夹一个未映射的 $2$），其编码布局为（手写）：

$$L_f = (2, 2, 5, 5) : (1, 2, 8, 40)$$

- 将平行且在定义域与陪域均相邻的箭头束直接捆绑相乘（两束 $2 \mapsto 2$ 合并为 $4 \mapsto 4$，两束 $5 \mapsto 5$ 合并为 $25 \mapsto 25$），得到合并态射 $\operatorname{coal}(f) : (4, 25) \to (4, 2, 25)$，其编码布局为（手写）：

$$L_{\operatorname{coal}(f)} = (4, 25) : (1, 8)$$

**定理（Theorem）**：若 $f : S \to T$ 是一个 $\mathbf{Tuple}$ 态射，则：

$$L_{\operatorname{coal}(f)} = \operatorname{coal}(L_f)$$

---

### Slide 066 · 推广至嵌套布局的记号

![Slide 066：嵌套元组的展平与轮廓记号](/assets/slides/lecture-103/slide-066.jpg)

我们同样希望表达**嵌套布局**（nested layouts）。

**记号（Notation）**：若 $S$ 是一个嵌套元组，记作：

$$S = (s_1, \dots, s_m)^P$$

其中 $(s_1, \dots, s_m) = S^\flat$ 表示 $S$ 的**展平元组**（flattening of $S$），而 $P$ 表示 $S$ 的**轮廓**（profile of $S$，即嵌套括号树结构）。

---

### Slide 067 · 嵌套元组范畴 `Nest` 的定义

![Slide 067：Nest 范畴的定义](/assets/slides/lecture-103/slide-067.jpg)

**定义（Definition）**：在范畴 $\mathbf{Nest}$ 中：

1. 一个对象是一个嵌套元组 $S = (s_1, \dots, s_m)^P$；
2. 一个态射 $f : (s_1, \dots, s_m)^P \to (t_1, \dots, t_n)^Q$ 由一个函数：

$$\alpha : \{*, 1, \dots, m\} \longrightarrow \{*, 1, \dots, n\}$$

   指定，且满足与 $\mathbf{Tuple}$ 相同的三条公理：
   1. $\alpha(*) = *$；
   2. 若 $\alpha(i) = \alpha(i') \neq *$，则 $i = i'$；
   3. 若 $\alpha(i) = j$，则 $s_i = t_j$。
3. 复合即为底层映射的函数复合。

---

### Slide 068 · `Nest` 态射示例：一般示例与 `mma.sync` 布局

![Slide 068：Nest 态射示例与 mma.sync 线程值布局](/assets/slides/lecture-103/slide-068.jpg)

在 $\mathbf{Nest}$ 态射图示中，左侧的树枝表示定义域的括号嵌套轮廓（树根节点标注该子模态的总大小）。

**示例 1（一般嵌套态射 $f$）**：
- 手写标注：$((2, 3), 2, 3) \xrightarrow{f} (3, 2, 3, 2)$；
- 左侧底部树节点 $6$ 分叉出叶子 $(2, 3)$，上方为独立叶子 $2, 3$；
- 箭头将底部 $(2, 3)$ 交叉映向陪域底部的 $(3, 2)$，将顶部 $(2, 3)$ 交叉映向陪域顶部的 $(3, 2)$。

**示例 2（`mma.sync` 累加器线程-值布局态射 $g$）**：
- 手写标注：$((4, 8), (2, 2)) \xrightarrow{g} (8, 2, 2, 4)$；
- 左侧底部树节点 $32$ 分叉出 $(4, 8)$，上部树节点 $4$ 分叉出 $(2, 2)$；
- 四条叶子连线（自下而上按定义域条目编号 $1, 2, 3, 4$）：
  - 第 1 条 $4 \mapsto$ 陪域第 4 位（顶层）$4$；
  - 第 2 条 $8 \mapsto$ 陪域第 1 位（底层）$8$；
  - 第 3 条 $2 \mapsto$ 陪域第 3 位 $2$；
  - 第 4 条 $2 \mapsto$ 陪域第 2 位 $2$。

---

### Slide 069 · `Nest` 态射示例：`wgmma` 累加器线程-值布局

![Slide 069：wgmma 累加器布局对应的 Nest 态射](/assets/slides/lecture-103/slide-069.jpg)

**示例（`wgmma` 累加器线程-值布局，`wgmma` accumulator thread-value layout）**：

图中展示了态射 $h : ((4, 8, 4), (2, 2, 8)) \longrightarrow (8, 2, 4, 2, 4, 8)$：
- 左侧底部树节点 $128$（手写标注 `threads`）分叉出 $(4, 8, 4)$；上部树节点 $32$（手写标注 `values/thread`）分叉出 $(2, 2, 8)$；
- 六条叶子连线（自下而上）：
  - 线程模态：第 1 位 $4 \mapsto$ 陪域第 5 位 $4$；第 2 位 $8 \mapsto$ 陪域第 1 位 $8$；第 3 位 $4 \mapsto$ 陪域第 3 位 $4$；
  - 值模态：第 4 位 $2 \mapsto$ 陪域第 4 位 $2$；第 5 位 $2 \mapsto$ 陪域第 2 位 $2$；第 6 位 $8 \mapsto$ 陪域第 6 位 $8$。

---

### Slide 070 · 由 `Nest` 态射编码嵌套布局

![Slide 070：使用相同前缀积公式编码嵌套布局](/assets/slides/lecture-103/slide-070.jpg)

我们可以使用与之前完全相同的（前缀积）公式来定义任意 $\mathbf{Nest}$ 态射所编码的布局（保持定义域原有的轮廓 $P$，并将各叶子步幅填回相同轮廓即可）。

---

### Slide 071 · `Nest` 态射编码示例 1

![Slide 071：Nest 态射 f 编码的布局结果](/assets/slides/lecture-103/slide-071.jpg)

**示例（Example）**：对 Slide 068 的态射 $f : ((2, 3), 2, 3) \to (3, 2, 3, 2)$ 计算各叶子前缀积：
- 底部 $2$ 映向第 2 位 $2$，前缀积 $3$；
- 第 2 位 $3$ 映向第 1 位 $3$，前缀积 $1$；
- 第 3 位 $2$ 映向第 4 位 $2$，前缀积 $3 \cdot 2 \cdot 3 = 18$；
- 顶部 $3$ 映向第 3 位 $3$，前缀积 $3 \cdot 2 = 6$。

保留定义域轮廓后得到编码布局：

$$L = ((2, 3), 2, 3) : ((3, 1), 18, 6)$$

---

### Slide 072 · `Nest` 态射编码示例 2：`mma.sync` 累加器布局

![Slide 072：mma.sync 态射 g 编码的布局结果](/assets/slides/lecture-103/slide-072.jpg)

**示例（`mma.sync` 累加器线程-值布局）**：对态射 $g : ((4, 8), (2, 2)) \to (8, 2, 2, 4)$ 计算各叶子前缀积：
- 线程模态 $(4, 8)$：
  - $4$ 映向第 4 位 $4$，步幅 $8 \cdot 2 \cdot 2 = 32$；
  - $8$ 映向第 1 位 $8$，步幅 $1$；
- 值模态 $(2, 2)$：
  - 下层 $2$ 映向第 3 位 $2$，步幅 $8 \cdot 2 = 16$；
  - 上层 $2$ 映向第 2 位 $2$，步幅 $8$。

编码布局精确还原了 Slide 009 的硬件布局：

$$L = ((4, 8), (2, 2)) : ((32, 1), (16, 8))$$

---

### Slide 073 · `Nest` 态射编码示例 3：`wgmma` 累加器布局

![Slide 073：wgmma 态射 h 编码的布局结果](/assets/slides/lecture-103/slide-073.jpg)

**示例（`wgmma` 累加器线程-值布局）**：对态射 $h : ((4, 8, 4), (2, 2, 8)) \to (8, 2, 4, 2, 4, 8)$ 计算各叶子前缀积：
- 线程模态 $(4, 8, 4)$：
  - $4 \mapsto$ 第 5 位 $4$，步幅 $8 \cdot 2 \cdot 4 \cdot 2 = 128$；
  - $8 \mapsto$ 第 1 位 $8$，步幅 $1$；
  - $4 \mapsto$ 第 3 位 $4$，步幅 $8 \cdot 2 = 16$；
- 值模态 $(2, 2, 8)$：
  - 下层 $2 \mapsto$ 第 4 位 $2$，步幅 $8 \cdot 2 \cdot 4 = 64$；
  - 中层 $2 \mapsto$ 第 2 位 $2$，步幅 $8$；
  - 上层 $8 \mapsto$ 第 6 位 $8$，步幅 $8 \cdot 2 \cdot 4 \cdot 2 \cdot 4 = 512$。

编码布局精确还原了 Slide 010 的硬件布局：

$$L = ((4, 8, 4), (2, 2, 8)) : ((128, 1, 16), (64, 8, 512))$$

---

### Slide 074 · `Nest` 对应定理

![Slide 074：嵌套可处理布局与标准型 Nest 态射对应定理](/assets/slides/lecture-103/slide-074.jpg)

**定理（Theorem）**：

1. 由 $\mathbf{Nest}$ 态射产生的布局，**恰好就是全部可处理布局**（tractable layouts）。
2. 在以下两个集合之间存在**一一对应**（one-to-one correspondence）：

$$\{\text{非退化的可处理布局}\} \;\longleftrightarrow\; \{\text{标准型的非退化 } \mathbf{Nest}\text{ 态射}\}$$

---

### Slide 075 · `Nest` 态射复合示例

![Slide 075：Nest 态射复合示例](/assets/slides/lecture-103/slide-075.jpg)

**示例（复合，Composition）**：

- 态射 $f : ((4, 2), (2, 4)) \to (2, 2, 4, 4)$（左侧两个树根 $8$ 分别分叉出 $(4, 2)$ 与 $(2, 4)$）：
  - 第 1 位 $4 \mapsto$ 第 3 位 $4$（步幅 $2 \cdot 2 = 4$）；
  - 第 2 位 $2 \mapsto$ 第 1 位 $2$（步幅 $1$）；
  - 第 3 位 $2 \mapsto$ 第 2 位 $2$（步幅 $2$）；
  - 第 4 位 $4 \mapsto$ 第 4 位 $4$（步幅 $2 \cdot 2 \cdot 4 = 16$）；
  - 编码布局：$L_f = ((4, 2), (2, 4)) : ((4, 1), (2, 16))$。
- 态射 $g : (2, 2, 4, 4) \to (2, 2, 3, 4, 4)$（在两个 $2$ 与两个 $4$ 之间插入未映射的条目 $3$）：
  - 编码布局：$L_g = (2, 2, 4, 4) : (1, 2, 12, 48)$。
- 粘贴连线图得到复合态射 $g \circ f : ((4, 2), (2, 4)) \to (2, 2, 3, 4, 4)$：
  - $L_{g \circ f} = ((4, 2), (2, 4)) : ((12, 1), (2, 48))$。

---

### Slide 076 · `Nest` 态射复合定理

![Slide 076：Nest 态射复合定理](/assets/slides/lecture-103/slide-076.jpg)

本页在保留 Slide 075 复合态射示意图的基础上，给出嵌套情形下的复合定理：

**定理（Theorem）**：若 $f : S \to T$ 与 $g : T \to U$ 是两个非退化的 $\mathbf{Nest}$ 态射，则：

$$L_g \circ L_f = L_{g \circ f}$$

---

### Slide 077 · 范畴论表述：嵌套情形的实现函子

![Slide 077：Nest 到 Set 的实现函子](/assets/slides/lecture-103/slide-077.jpg)

**范畴论表述（Categorical formulation）**：

**定理（Theorem）**：存在一个**实现函子**（realization functor）：

$$\mathbf{Nest} \longrightarrow \mathbf{Set}$$

- 对象映射：$S \longmapsto [0, \operatorname{size}(S))$，$T \longmapsto [0, \operatorname{size}(T))$；
- 态射映射：$(S \xrightarrow{f} T) \longmapsto \bigl([0, \operatorname{size}(S)) \xrightarrow{\Phi_{L_f}} [0, \operatorname{size}(T))\bigr)$（注：原页箭头标注 $L_f$，讲者手写补充 $\Phi$ 明确为布局函数 $\Phi_{L_f}$）。

特别地，若 $f$ 与 $g$ 可复合，则有：

$$L_g \circ L_f = L_{g \circ f}$$

---

### Slide 078 · `Nest` 态射合并示例

![Slide 078：Nest 态射合并示例](/assets/slides/lecture-103/slide-078.jpg)

**示例（合并，Coalesce）**：

- 态射 $f : ((2, 2, 2), 2) \to (2, 2, 2, 2)$（底部树节点 $8$ 分叉出 $(2, 2, 2)$，顶部为独立叶子 $2$）：
  - 第 1 位 $2 \mapsto$ 第 4 位 $2$（步幅 $8$）；
  - 第 2、3、4 位的三个 $2$ 依次平行映向第 1、2、3 位的三个 $2$（步幅分别为 $1, 2, 4$）；
  - 编码布局：$L_f = ((2, 2, 2), 2) : ((8, 1, 2), 4)$。
- 展平定义域并把上方三束连续平行的 $2 \mapsto 2$ 合并为单条 $8 \mapsto 8$，得到合并态射 $\operatorname{coal}(f) : (2, 8) \to (8, 2)$：
  - $L_{\operatorname{coal}(f)} = (2, 8) : (8, 1)$。

---

### Slide 079 · `Nest` 态射合并定理

![Slide 079：Nest 态射合并定理](/assets/slides/lecture-103/slide-079.jpg)

本页在 Slide 078 合并态射示意图下方给出对应定理：

**定理（Theorem）**：若 $f : S \to T$ 是一个 $\mathbf{Nest}$ 态射，则：

$$L_{\operatorname{coal}(f)} = \operatorname{coal}(L_f)$$

---

### Slide 080 · `Nest` 态射补集示例

![Slide 080：Nest 态射补集示例](/assets/slides/lecture-103/slide-080.jpg)

**示例（补集，Complement）**：

- 给定单射态射 $f : ((4, 4, 4), 5) \to (5, 2, 4, 4, 4)$（左侧树节点 $64$ 分叉出三个 $4$，上方为独立叶子 $5$）：
  - 三个 $4$ 依次映向陪域顶部的三个 $4$（步幅分别为 $5 \cdot 2 = 10$、$40$、$160$）；
  - 顶层 $5$ 映向陪域底部的 $5$（步幅 $1$）；
  - 编码布局：$L_f = ((4, 4, 4), 5) : ((10, 40, 160), 1)$。
- 陪域中唯一未被命中的条目是第 2 位的 $2$，因此补态射 $f^c : (2) \to (5, 2, 4, 4, 4)$ 将 $2$ 映向第 2 位 $2$，编码布局为：

$$L_{f^c} = (2) : (5)$$

---

### Slide 081 · `Nest` 态射补集定理

![Slide 081：Nest 态射补集定理](/assets/slides/lecture-103/slide-081.jpg)

本页在 Slide 080 补集态射示意图下方给出嵌套情形下的补集定理：

**定理（Theorem）**：若 $f : S \to T$ 是一个单射（injective）$\mathbf{Nest}$ 态射，且 $N = \operatorname{size}(T)$，则：

$$\operatorname{coal}(L_{f^c}) = \operatorname{comp}(L_f, N)$$

---

### Slide 082 · `Nest` 态射拼接示例

![Slide 082：Nest 态射拼接示例](/assets/slides/lecture-103/slide-082.jpg)

**示例（拼接，Concatenation）**：

- 态射 $f : (2, 2) \to (5, 2, 2, 3)$（映向第 2、3 位的两个 $2$）：
  - $L_f = (2, 2) : (5, 10)$；
- 态射 $g : (3, 5) \to (5, 2, 2, 3)$（$3$ 映向第 4 位 $3$，$5$ 映向第 1 位 $5$）：
  - $L_g = (3, 5) : (20, 1)$；
- 由于 $f$ 与 $g$ 在共同陪域 $(5, 2, 2, 3)$ 中的像互不相交，可直接拼接得到态射 $(f, g) : ((2, 2), (3, 5)) \to (5, 2, 2, 3)$（注：原页右侧树图中 $(2, 2)$ 的根节点大小误印为 $2$，实际乘积应为 $4$，顶部 $(3, 5)$ 的根节点标为 $15$）：

$$L_{(f, g)} = ((2, 2), (3, 5)) : ((5, 10), (20, 1))$$

---

### Slide 083 · `Nest` 态射拼接定理

![Slide 083：Nest 态射拼接定理](/assets/slides/lecture-103/slide-083.jpg)

本页在 Slide 082 拼接态射示意图下方给出拼接定理：

**定理（Theorem）**：若 $f : S \to T$ 与 $g : U \to T$ 是两个具有**不相交像**（disjoint images）的 $\mathbf{Nest}$ 态射，则：

$$L_{(f, g)} = (L_f, L_g)$$

---

### Slide 084 · `Nest` 态射上的逻辑除法与逻辑乘法定理

![Slide 084：Nest 态射上的逻辑除法与逻辑乘法定理](/assets/slides/lecture-103/slide-084.jpg)

在运算有定义的情形下，可以直接在 $\mathbf{Nest}$ 态射层面上定义逻辑除法与逻辑乘法：

$$f \oslash g = (f \circ g,\; f \circ g^c)$$

$$f \otimes g = (f,\; f^c \circ g)$$

**定理（逻辑除法）**：若 $f$ 与 $g$ 是非退化的 $\mathbf{Nest}$ 态射，且 $g$ 整除 $f$（$g$ divides $f$），则：

$$\operatorname{coal}(L_{f \oslash g}) = \operatorname{coal}(L_f \oslash L_g)$$

**定理（逻辑乘法）**：若 $f$ 与 $g$ 是非退化的 $\mathbf{Nest}$ 态射，且 $f$ 与 $g$ 满足乘积容许条件（product admissible），则：

$$L_{f \otimes g} = L_f \otimes L_g$$

---

## 第五部分：布局复合算法与展望（The Composition Algorithm）

### Slide 085 · 过渡：利用范畴论计算布局复合

![Slide 085：利用范畴论计算可处理布局复合](/assets/slides/lecture-103/slide-085.jpg)

现在，我们可以运用上述范畴理论，系统地计算任意两个可处理布局 $A$ 与 $B$ 的复合 $B \circ A$。

---

### Slide 086 · 复合算法示例 1：待复合的两个布局

![Slide 086：复合算法示例 1 输入布局](/assets/slides/lecture-103/slide-086.jpg)

**示例 1（复合算法，Composition Algorithm）**：考虑如下两个布局：

$$A = (4, 6) : (6, 1), \qquad B = (12, 4) : (4, 1)$$

---

### Slide 087 · 复合算法示例 1：第一步——取标准态射表示

![Slide 087：示例 1 取标准表示](/assets/slides/lecture-103/slide-087.jpg)

**示例 1（复合算法）**：取它们的标准型态射表示（Take their standard representations）：

$$A = (4, 6) : (6, 1), \qquad B = (12, 4) : (4, 1)$$

- $f : (4, 6) \to (6, 4)$（底层 $4 \mapsto$ 上层 $4$，上层 $6 \mapsto$ 底层 $6$）；
- $g : (12, 4) \to (4, 12)$（底层 $12 \mapsto$ 上层 $12$，上层 $4 \mapsto$ 底层 $4$）。

此时 $f$ 的陪域 $(6, 4)$ 与 $g$ 的定义域 $(12, 4)$ 并不直接匹配，无法立刻粘贴复合。讲者用两个箭头指向 $(6, 4)$ 与 $(12, 4)$ 并手写批注：**以相容的方式分解它们**（`factor these compatibly`）。

---

### Slide 088 · 复合算法示例 1：第二步——公共细化陪域与定义域

![Slide 088：示例 1 修改 f 的陪域与 g 的定义域](/assets/slides/lecture-103/slide-088.jpg)

**示例 1（复合算法）**：对 $f$ 的陪域 $(6, 4)$ 与 $g$ 的定义域 $(12, 4)$ 进行相容细化修改（Modify the codomain of $f$ and domain of $g$）：

居中构造公共细化元组 $(6, 2, 2, 2)$（自下而上）：
- 对应左侧 $f$ 的陪域 $(6, 4)$（总大小 $24$）：$6$ 对应底部 $6$，$4$ 细化为中间的 $(2, 2)$，从而 $T' = (6, 2, 2)$ 嵌入为 $U' = (6, 2, 2, 2)$ 的前缀（顶部的 $2$ 在左侧无连接）；
- 对应右侧 $g$ 的定义域 $(12, 4)$（总大小 $48$）：$12$ 细化为底部的 $(6, 2)$，$4$ 细化为顶部的 $(2, 2)$，形成 $U' = (6, 2, 2, 2)$。

---

### Slide 089 · 复合算法示例 1：第三步——拉回 $f$ 与推前 $g$

![Slide 089：示例 1 同步修改 f 与 g](/assets/slides/lecture-103/slide-089.jpg)

**示例 1（复合算法）**：对 $f$ 与 $g$ 做相应的同步修改（Make a corresponding modification to $f$ and $g$）：

1. **上方（拉回 $f \leadsto f'$）**：
   - 由于 $f$ 陪域中的 $4$ 被拆分为 $(2, 2)$，将其沿 $f$ 拉回到定义域，把定义域底层的 $4$ 同步拆分为嵌套模态 $(2, 2)$，并补上陪域顶层未映射的 $2$；
   - 得到新态射 $f' : ((2, 2), 6) \to (6, 2, 2, 2)$：底层 $(2, 2)$ 依次映向陪域第 2、3 位的 $(2, 2)$，上层 $6$ 映向陪域第 1 位的 $6$，顶层 $2$ 无入边。
2. **下方（推前 $g \leadsto g'$）**：
   - 将定义域 $12 \leftarrow (6, 2)$ 与 $4 \leftarrow (2, 2)$ 沿 $g$ 推前到陪域 $(4, 12)$，使其陪域拆分为 $((2, 2), (6, 2))$，展平为 $(2, 2, 6, 2)$；
   - 得到新态射 $g' : (6, 2, 2, 2) \to (2, 2, 6, 2)$：底部 $(6, 2)$ 映向顶部第 3、4 位的 $(6, 2)$，顶部 $(2, 2)$ 映向底部第 1、2 位的 $(2, 2)$。

---

### Slide 090 · 复合算法示例 1：第四步——复合读出结果

![Slide 090：示例 1 复合 f' 与 g' 得到 B o A](/assets/slides/lecture-103/slide-090.jpg)

**示例 1（复合算法）**：直接复合（Compose!）：

此时 $f'$ 的陪域与 $g'$ 的定义域完全相同，均为 $(6, 2, 2, 2)$。粘贴连线图得到复合态射 $g' \circ f' : ((2, 2), 6) \to (2, 2, 6, 2)$：
- 定义域底层 $4$ 的第一个分量 $2 \mapsto$ 中间第 2 位 $2 \mapsto$ 陪域第 4 位 $2$（前缀积 $2 \cdot 2 \cdot 6 = 24$）；
- 定义域底层 $4$ 的第二个分量 $2 \mapsto$ 中间第 3 位 $2 \mapsto$ 陪域第 1 位 $2$（前缀积 $1$）；
- 定义域上层 $6 \mapsto$ 中间第 1 位 $6 \mapsto$ 陪域第 3 位 $6$（前缀积 $2 \cdot 2 = 4$）；
- 陪域第 2 位 $2$ 无入边。

由此直接读出复合布局（讲者手写框出，与 Slide 029 验算结果完全一致）：

$$B \circ A = L_{g' \circ f'} = ((2, 2), 6) : ((24, 1), 4)$$

---

### Slide 091 · 复合算法示例 2：待复合的两个布局

![Slide 091：复合算法示例 2 输入布局](/assets/slides/lecture-103/slide-091.jpg)

**示例 2（复合算法，Composition Algorithm）**：考虑如下两个布局：

$$A = (6, 6) : (6, 1), \qquad B = (12, 3, 6) : (1, 72, 12)$$

---

### Slide 092 · 复合算法示例 2：第一步——取标准态射表示

![Slide 092：示例 2 取标准表示](/assets/slides/lecture-103/slide-092.jpg)

**示例 2（复合算法）**：取它们的标准型态射表示（Take the standard representations）：

$$A = (6, 6) : (6, 1), \qquad B = (12, 3, 6) : (1, 72, 12)$$

- $f : (6, 6) \to (6, 6)$（底层 $6 \mapsto$ 上层 $6$，上层 $6 \mapsto$ 底层 $6$）；
- $g : (12, 3, 6) \to (12, 6, 3)$（底层 $12 \mapsto$ 底层 $12$，中层 $3 \mapsto$ 顶层 $3$，顶层 $6 \mapsto$ 中层 $6$；检验步幅：$1$、$12 \cdot 6 = 72$、$12$）。

---

### Slide 093 · 复合算法示例 2：第二步——公共细化陪域与定义域

![Slide 093：示例 2 修改 f 的陪域与 g 的定义域](/assets/slides/lecture-103/slide-093.jpg)

**示例 2（复合算法）**：修改 $f$ 的陪域 $(6, 6)$（总大小 $36$）与 $g$ 的定义域 $(12, 3, 6)$（总大小 $216$）：

居中构造公共细化元组 $(6, 2, 3, 6)$（自下而上）：
- 对应左侧 $f$ 的陪域 $(6, 6)$：底层 $6$ 匹配底部 $6$，上层 $6$ 细化为中间的 $(2, 3)$，顶部 $6$ 在左侧无连接（$T' = (6, 2, 3)$ 嵌入为 $U' = (6, 2, 3, 6)$ 的前缀）；
- 对应右侧 $g$ 的定义域 $(12, 3, 6)$：底层 $12$ 细化为底部的 $(6, 2)$，中层 $3$ 匹配第 3 位 $3$，顶层 $6$ 匹配第 4 位 $6$。

---

### Slide 094 · 复合算法示例 2：第三步——拉回 $f$ 与推前 $g$

![Slide 094：示例 2 同步修改 f 与 g](/assets/slides/lecture-103/slide-094.jpg)

**示例 2（复合算法）**：对 $f$ 与 $g$ 做相应的同步修改（Make a corresponding modification to $f$ and $g$）：

1. **上方（拉回 $f \leadsto f'$）**：
   - 将 $f$ 陪域上层 $6 \leftarrow (2, 3)$ 沿 $f$ 拉回到定义域底层，把定义域底层 $6$ 拆分为嵌套模态 $(2, 3)$，并在陪域顶部补齐未映射的 $6$；
   - 得到 $f' : ((2, 3), 6) \to (6, 2, 3, 6)$：底层 $(2, 3)$ 映向第 2、3 位 $(2, 3)$，上层 $6$ 映向第 1 位 $6$。
2. **下方（推前 $g \leadsto g'$）**：
   - 将 $g$ 定义域底层 $12 \leftarrow (6, 2)$ 沿 $g$ 推前到陪域底层，得到 $g' : (6, 2, 3, 6) \to (6, 2, 6, 3)$：底部 $6 \mapsto 6$、$2 \mapsto 2$，上部 $3 \mapsto$ 顶层 $3$、$6 \mapsto$ 第 3 位 $6$。

---

### Slide 095 · 复合算法示例 2：第四步——复合读出结果

![Slide 095：示例 2 复合 f' 与 g' 得到 B o A](/assets/slides/lecture-103/slide-095.jpg)

**示例 2（复合算法）**：直接复合（Compose!）：

将 $f' : ((2, 3), 6) \to (6, 2, 3, 6)$ 与 $g' : (6, 2, 3, 6) \to (6, 2, 6, 3)$ 粘贴复合，得到 $g' \circ f' : ((2, 3), 6) \to (6, 2, 6, 3)$：
- 底层 $6$ 拆分出的 $2 \mapsto$ 第 2 位 $2 \mapsto$ 第 2 位 $2$（前缀积 $6$）；
- 底层 $6$ 拆分出的 $3 \mapsto$ 第 3 位 $3 \mapsto$ 第 4 位 $3$（前缀积 $6 \cdot 2 \cdot 6 = 72$）；
- 上层 $6 \mapsto$ 第 1 位 $6 \mapsto$ 第 1 位 $6$（前缀积 $1$）；
- 陪域第 3 位 $6$ 无入边。

由此读出复合布局：

$$B \circ A = L_{g' \circ f'} = ((2, 3), 6) : ((6, 72), 1)$$

---

### Slide 096 · 通用复合算法（一）：标准化、公共细化、拉回与推前

![Slide 096：通用复合算法前半部分](/assets/slides/lecture-103/slide-096.jpg)

前面两个具体算例都是一个更一般算法的特例。

**复合算法（Composition Algorithm）**

**输入**：两个可处理布局 $A$ 与 $B$。

1. 取 $A$ 与 $\operatorname{coal}(B)$ 的标准型态射表示：

$$f : S \longrightarrow T, \qquad g : U \longrightarrow V$$

2. 计算 $T$ 与 $U$ 的一个**公共细化**（mutual refinement）$(T', U')$；
3. 沿 $T' \to T$ **拉回**（pull back）$f$，得到 $f' : S' \to T' \to U'$；
4. 沿 $g$ **推前**（push forward）$U' \to U$，得到 $g' : U' \to V'$。

（讲者手写下划线强调了三大核心步骤：`mutual refinement`、`Pull back`、`Push forward`。）

---

### Slide 097 · 通用复合算法（二）：复合、输出与一般性推广

![Slide 097：通用复合算法后半部分与评注](/assets/slides/lecture-103/slide-097.jpg)

**复合算法（续，Composition Algorithm cont.）**

5. 复合 $f'$ 与 $g'$，得到：

$$S' \xrightarrow{\;g' \circ f'\;} V'$$

6. 读出该复合态射所编码的布局 $C = L_{g' \circ f'}$。

**输出**：布局 $C = B \circ A$（讲者手写方框标出）。

**评注（Remark）**：经过适当修改，同一个算法同样适用于计算 **$A$ 为可处理布局、而 $B$ 为任意布局** 时的复合 $B \circ A$。

---

### Slide 098 · 复合算法的正确性与良定义定理

![Slide 098：复合算法正确性定理](/assets/slides/lecture-103/slide-098.jpg)

**定理（复合算法，Composition algorithm）**：

上述算法是**良定义的**（well-defined），并且只要两个可处理布局 $A$ 与 $B$ 的复合 $B \circ A$ 存在，该算法就**必然保证能精确产出 $B \circ A$**。

---

### Slide 099 · 未来研究方向

![Slide 099：未来研究方向](/assets/slides/lecture-103/slide-099.jpg)

**未来方向（Future directions）**：

- 跨度范畴（Span category）形式化表述，以及与算子代数（operad）理论更深层的联系；
- 系统刻画逻辑除法、逻辑乘法等运算所满足的代数恒等式与关系；
- 与其他布局抽象体系的交互与统一：Swizzle、线性布局（linear layouts）、整数集合关系（integer set relations）。

---

### Slide 100 · 参考文献与相关工作

![Slide 100：参考文献与相关工作](/assets/slides/lecture-103/slide-100.jpg)

**参考文献与相关工作（References and related work）**：

- *CuTe Layout Representation and Algebra*（Cecka）：https://arxiv.org/abs/2603.02298
- *Categorical foundations for CuTe layouts*（Colfax）：https://arxiv.org/abs/2601.05972（配套博客文章：https://research.colfax-intl.com/categorical-foundations-for-cute-layouts/）
- *Modeling Layout Abstractions using Integer Set Relations*（Bhaskaracharya et. al.）：https://arxiv.org/html/2511.10374v1
- *Linear Layouts: Robust Code Generation of Efficient Tensor Computation Using $\mathbb{F}_2$*（Zhou et. al.）：https://arxiv.org/abs/2505.23819
- CuTe 官方文档：https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/index.html
- Cris Cecka 的 GPU MODE 演讲视频：https://www.youtube.com/watch?v=ufa4pmBOBT8

---

### Slide 101 · 致谢页

![Slide 101：感谢聆听](/assets/slides/lecture-103/slide-101.jpg)

**感谢聆听**！（*Thanks for listening!*）

Colfax Research：Jack Carlisle、Jay Shah、Reuben Stern、Paul VanKoughnett —— *Fundamentals of CuTe Layout Algebra and Category-theoretic Interpretation*
