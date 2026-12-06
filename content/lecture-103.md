本讲为 **GPU MODE Lecture 103**（2026 年 4 月 18 日），由 **Colfax Research** 的 **Jack Carlisle、Jay Shah、Reuben Stern 与 Paul VanKoughnett** 共同呈现（Jack Carlisle 与 Jay Shah 主讲），系统阐述 **CuTe 布局代数（Layout Algebra）的严格数学基础及其范畴论解释（Category-Theoretic Interpretation）**。

在 Hopper（`wgmma` / TMA）与 Blackwell（`tcgen05` / TMEM）时代，GPU 高性能张量内核的核心复杂度已从单纯的算术指令调度转移到**多级存储层次（GMEM $\leftrightarrow$ SMEM $\leftrightarrow$ RMEM/TMEM）与线程/Warp/Warpgroup 之间的复杂数据划分与索引映射**。本讲从最基本的嵌套元组与反字典序同构出发，完整建立了 CuTe 布局代数的五大核心算子（Coalesce、Complement、Composition、Logical Divide、Logical Product）及其派生形式，随后引入扁平布局范畴 $\mathbf{Tuple}$ 与嵌套布局范畴 $\mathbf{Nest}$，证明**可处理布局（Tractable Layouts）与标准型态射之间存在一一对应，布局函数构成实现函子**，并由此导出一个**可证明完备且良定义的通用布局复合算法**。

课程分为五个核心部分：
1. **CuTe 布局（CuTe Layouts）**：张量与 $L = S : D$ 表示、硬件累加器布局、坐标函数、嵌套元组细化与反字典序同构 $\Phi_L$；
2. **CuTe 布局代数（CuTe Layout Algebra）**：逻辑除法、逻辑乘法、复合、拼接、补集、合并、派生划分/乘积与逆布局，以及可处理布局的定义；
3. **范畴论基础（Categories）**：范畴、态射、$\mathbf{FinSet}$ / $\mathbf{Vect}$ / $(\mathbb{Z}_{>0}, \mid)$ 范例与函子；
4. **布局的范畴（Categories of Layouts）**：$\mathbf{Tuple}$ 与 $\mathbf{Nest}$ 范畴、Operad 背景、对应定理、实现函子以及各大代数算子的范畴论刻画；
5. **通用复合算法（The Composition Algorithm）**：基于公共细化（Mutual Refinement）、拉回（Pullback）与推前（Pushforward）的算法推导、完整算例、正确性定理及前沿方向。

---

## 第一部分：CuTe 布局基础（CuTe Layouts）

### 1.1 动机：从 GEMM 到高秩张量

考虑一个计算矩阵乘法 $C = AB$ 的 GEMM 内核。操作数 $A, B$ 与输出 $C$ 均为张量；在现代深度学习算子（如 Multi-Head / FlashAttention）中，更高秩的张量同样无处不在：

| 算子类别 | 张量 | 形状（Shape） |
| :--- | :---: | :--- |
| **GEMM** | $A$ | $(M, K)$ |
| **GEMM** | $B$ | $(K, N)$ |
| **GEMM** | $C$ | $(M, N)$ |
| **Attention** | $Q$ | $(B, M, H, D)$ |
| **Attention** | $K$ | $(B, N, H, D)$ |
| **Attention** | $V$ | $(B, N, H, D)$ |

在 CuTe 中，一个**张量（Tensor）**由两部分唯一确定：**迭代器（Iterator，即底层基址指针或内存引擎）**与**布局（Layout）**：

$$L = S : D$$

其中 $S$ 是**形状（Shape）**，$D$ 是与 $S$ 具有相同嵌套轮廓（Profile）的**步幅（Stride）**。常见示例包括：
- 行主序矩阵：$L = (4, 6) : (6, 1)$
- 列广播布局：$L = (8, 8) : (1, 0)$
- 跨步子张量：$L = (5, 5) : (20, 2)$
- 层次化分块布局：$L = ((2, 3), (4, 2)) : ((4, 16), (1, 8))$

### 1.2 经典二维与层次化布局的坐标映射可视化

以下矩阵网格展示了不同 $L = S : D$ 将二维逻辑坐标 $(i, j)$ 映射到的线性内存偏移量（即布局的**坐标函数**）：

#### 行主序 vs 列主序

**行主序 $L = (4, 6) : (6, 1)$**（沿行步幅为 $6$，沿列步幅为 $1$）：

| $i \backslash j$ | 0 | 1 | 2 | 3 | 4 | 5 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 1 | 2 | 3 | 4 | 5 |
| **1** | 6 | 7 | 8 | 9 | 10 | 11 |
| **2** | 12 | 13 | 14 | 15 | 16 | 17 |
| **3** | 18 | 19 | 20 | 21 | 22 | 23 |

**列主序 $L = (4, 6) : (1, 4)$**（沿行步幅为 $1$，沿列步幅为 $4$）：

| $i \backslash j$ | 0 | 1 | 2 | 3 | 4 | 5 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 4 | 8 | 12 | 16 | 20 |
| **1** | 1 | 5 | 9 | 13 | 17 | 21 |
| **2** | 2 | 6 | 10 | 14 | 18 | 22 |
| **3** | 3 | 7 | 11 | 15 | 19 | 23 |

#### 广播布局 vs 带填充跨步布局

**广播布局 $L = (4, 6) : (1, 0)$**（列步幅为 $0$，同一行所有列映射到同一偏移）：

| $i \backslash j$ | 0 | 1 | 2 | 3 | 4 | 5 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 0 | 0 | 0 | 0 | 0 |
| **1** | 1 | 1 | 1 | 1 | 1 | 1 |
| **2** | 2 | 2 | 2 | 2 | 2 | 2 |
| **3** | 3 | 3 | 3 | 3 | 3 | 3 |

**跨步/填充行主序 $L = (4, 6) : (12, 1)$**（每行跨度为 $12$，隐含每行末尾 $6$ 个元素的填充或大矩阵的子切片）：

| $i \backslash j$ | 0 | 1 | 2 | 3 | 4 | 5 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 1 | 2 | 3 | 4 | 5 |
| **1** | 12 | 13 | 14 | 15 | 16 | 17 |
| **2** | 24 | 25 | 26 | 27 | 28 | 29 |
| **3** | 36 | 37 | 38 | 39 | 40 | 41 |

#### 层次化分块布局

**嵌套布局 $L = ((2, 3), (4, 2)) : ((4, 16), (1, 8))$** 表示一个 $6 \times 8$ 矩阵被划分为 $3 \times 2$ 个大小为 $2 \times 4$ 的行主序子块（Tile）。块内行步幅 $4$、列步幅 $1$；水平相邻块步幅 $8$，垂直相邻块步幅 $16$：

| 行坐标 $(i_0, i_1)$ \ 列坐标 $(j_0, j_1)$ | (0,0) | (1,0) | (2,0) | (3,0) | (0,1) | (1,1) | (2,1) | (3,1) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **(0, 0)** | 0 | 1 | 2 | 3 | 8 | 9 | 10 | 11 |
| **(1, 0)** | 4 | 5 | 6 | 7 | 12 | 13 | 14 | 15 |
| **(0, 1)** | 16 | 17 | 18 | 19 | 24 | 25 | 26 | 27 |
| **(1, 1)** | 20 | 21 | 22 | 23 | 28 | 29 | 30 | 31 |
| **(0, 2)** | 32 | 33 | 34 | 35 | 40 | 41 | 42 | 43 |
| **(1, 2)** | 36 | 37 | 38 | 39 | 44 | 45 | 46 | 47 |

### 1.3 真实 GPU 硬件布局：Tensor Core 累加器 TV-Layout

CuTe 嵌套布局不仅用于描述主存/共享内存排布，更直接描述 **Tensor Core 硬件指令的线程-值（Thread-Value, TV）寄存器分布**：

1. **Ampere/Ada `mma.sync` 累加器布局**（对应一个 Warp 32 线程协同计算 $16 \times 8$ 矩阵块，每线程持有 $4$ 个累加器寄存器）：
   $$L = ((4, 8), (2, 2)) : ((32, 1), (16, 8))$$
   - 模态 0（线程维度 $T$，大小 $4 \times 8 = 32$）：$8$ 个连续线程沿 $M$ 维以步幅 $1$ 覆盖 $8$ 行，$4$ 组线程沿 $N$ 维以步幅 $32$ 覆盖 $4$ 个 $2$-列条带；
   - 模态 1（值/寄存器维度 $V$，大小 $2 \times 2 = 4$）：每个线程持有的 $2$ 个元素沿 $N$ 维步幅为 $16$（对应 $16 \times 8$ 列主序中的相邻列），另 $2$ 个元素沿 $M$ 维步幅为 $8$（对应上半 $8$ 行与下半 $8$ 行）。

2. **Hopper `wgmma` 累加器布局**（对应一个 Warpgroup 128 线程协同计算 $64 \times 64$ 矩阵块，每线程持有 $32$ 个累加器寄存器）：
   $$L = ((4, 8, 4), (2, 2, 8)) : ((128, 1, 16), (64, 8, 512))$$
   - 模态 0（线程维度 $T$，大小 $4 \times 8 \times 4 = 128$）：$4$ 个 Warp 沿 $M$ 维以步幅 $16$ 划分 $64$ 行，每个 Warp 内部的 $(4, 8)$ 结构与 `mma.sync` 同构；
   - 模态 1（值维度 $V$，大小 $2 \times 2 \times 8 = 32$）：在 $64 \times 8$ 基础原子块上沿 $N$ 维重复 $8$ 次（步幅 $64 \times 8 = 512$），总计覆盖 $64 \times 64 = 4096$ 个累加元素。

### 1.4 非布局反例与 Swizzle 的必要性

并非所有离散索引标号表都对应一个合法的纯仿射 CuTe 布局。

**反例**：考虑如下 $2 \times 2$ 映射：

$$\begin{pmatrix} 0 & 1 \\ 3 & 2 \end{pmatrix}, \qquad L = (2, 2) : (?, ?)$$

若假设存在步幅 $(d_0, d_1)$ 使得 $L(i, j) = d_0 i + d_1 j$：
- $L(0, 1) = 1 \implies d_1 = 1$；
- $L(1, 0) = 3 \implies d_0 = 3$；
- 由此必得 $L(1, 1) = d_0 + d_1 = 4 \neq 2$，矛盾！

这类非线性（但在 $\mathbb{F}_2$ 上仿射的）双射映射——例如共享内存消除 Bank 冲突所用的位异或重排 $(i, j) \mapsto 2i + (j \oplus i)$——需要通过**布局与 Swizzle 函数复合（Layout with Swizzle）**来表达。

### 1.5 坐标函数（Coordinate Function）

**记号**：若 $S$ 是一个嵌套整数元组（`IntTuple`），定义其**坐标盒（Coordinate Box）**为：

$$[0, S) = \{ X \mid \operatorname{prof}(X) = \operatorname{prof}(S) \text{ 且对每个叶子条目有 } 0 \le x_i < s_i \}$$

其中 $\operatorname{prof}(S)$ 表示 $S$ 的嵌套括号树结构（Profile）。

**定义（坐标函数）**：给定布局 $L = S : D$（要求 $\operatorname{prof}(S) = \operatorname{prof}(D)$），其**坐标函数**定义为内积映射：

$$D \cdot : [0, S) \longrightarrow \mathbb{Z}, \qquad X \longmapsto D \cdot X = \sum_{i=1}^{\operatorname{len}(S)} d_i x_i$$

**示例**：设 $L = ((3, 2), 2) : ((4, 0), 2)$，其坐标函数 $[0, S) \to \mathbb{Z}$ 的全部 $3 \times 2 \times 2 = 12$ 个映射值如下：

| 嵌套坐标 $X \in [0, ((3, 2), 2))$ | 内积计算 $D \cdot X$ | 输出偏移 |
| :---: | :--- | :---: |
| $((0, 0), 0)$ | $4 \cdot 0 + 0 \cdot 0 + 2 \cdot 0$ | $0$ |
| $((1, 0), 0)$ | $4 \cdot 1 + 0 \cdot 0 + 2 \cdot 0$ | $4$ |
| $((2, 0), 0)$ | $4 \cdot 2 + 0 \cdot 0 + 2 \cdot 0$ | $8$ |
| $((0, 1), 0)$ | $4 \cdot 0 + 0 \cdot 1 + 2 \cdot 0$ | $0$ |
| $((1, 1), 0)$ | $4 \cdot 1 + 0 \cdot 1 + 2 \cdot 0$ | $4$ |
| $((2, 1), 0)$ | $4 \cdot 2 + 0 \cdot 1 + 2 \cdot 0$ | $8$ |
| $((0, 0), 1)$ | $4 \cdot 0 + 0 \cdot 0 + 2 \cdot 1$ | $2$ |
| $((1, 0), 1)$ | $4 \cdot 1 + 0 \cdot 0 + 2 \cdot 1$ | $6$ |
| $((2, 0), 1)$ | $4 \cdot 2 + 0 \cdot 0 + 2 \cdot 1$ | $10$ |
| $((0, 1), 1)$ | $4 \cdot 0 + 0 \cdot 1 + 2 \cdot 1$ | $2$ |
| $((1, 1), 1)$ | $4 \cdot 1 + 0 \cdot 1 + 2 \cdot 1$ | $6$ |
| $((2, 1), 1)$ | $4 \cdot 2 + 0 \cdot 1 + 2 \cdot 1$ | $10$ |

**关键观察**：坐标函数的输入是**嵌套元组**，输出是**整数**——定义域与值域类型不匹配，因此**无法直接对坐标函数做函数复合**！为了允许布局接受更一般的输入（特别是单个线性整数索引，从而使两个布局可以复合），我们需要建立一套处理嵌套元组的严格词汇与坐标编码同构。

### 1.6 嵌套元组（`IntTuple`）术语与细化关系

**示例定义**：考虑嵌套元组 $S = (4, (5, 5), (2, (3, 3)))$：
1. **模态（Modes）**：顶层子元组，即 $4$、$(5, 5)$、$(2, (3, 3))$；
2. **叶子条目（Entries）**：彻底展平后的所有整数，即 $4, 5, 5, 2, 3, 3$；
3. **秩（Rank）**：顶层模态的个数，$\operatorname{rank}(S) = 3$；
4. **长度（Length）**：叶子条目的总数，$\operatorname{len}(S) = 6$；
5. **大小（Size）**：所有叶子条目的乘积，$\operatorname{size}(S) = 4 \cdot 5 \cdot 5 \cdot 2 \cdot 3 \cdot 3 = 1800$。

**定义（细化，Refinement）**：称嵌套元组 $S$ **细化** $S'$，记作：

$$S \preceq S'$$

当且仅当 $S$ 可以通过将 $S'$ 中的若干条目替换为**具有相同总大小（Size）的嵌套元组**而得到。

**示例（嵌套元组细化格）**：由 $S = ((2, 3), (4, 2))$ 所细化的全部嵌套元组构成一个偏序格（Hasse 图）：

```text
         ((2, 3), (4, 2))
            /        \
           v          v
     ((2, 3), 8)   (6, (4, 2))
            \        /
             v      v
              (6, 8)
                |
                v
                48
```

### 1.7 反字典序同构（Colexicographical Isomorphism）与布局函数 $\Phi_L$

**定义（反字典序同构 `colex` / `crd2idx` / `idx2crd`）**：若 $S = (s_1, \dots, s_m)$ 是展平后大小为 $N = \prod_{i=1}^m s_i$ 的（嵌套）元组，则**反字典序同构**定义为双射：

$$\operatorname{colex} : [0, S) \xrightarrow{\;\sim\;} [0, N), \qquad (x_1, \dots, x_m) \longmapsto \sum_{i=1}^{m} \left( \prod_{k=1}^{i-1} s_k \right) x_i$$

其逆映射（即 CuTe 中的 `idx2crd`）为：

$$\operatorname{colex}^{-1} : [0, N) \xrightarrow{\;\sim\;} [0, S), \qquad x \longmapsto \left( \left\lfloor \frac{x}{s_1 \cdots s_{i-1}} \right\rfloor \bmod s_i \right)_{i=1}^{m}$$

**示例**：对于 $S = ((3, 2), 2)$（大小为 $12$，展平为 $(3, 2, 2)$，各位置权重为 $1, 3, 6$），$\operatorname{colex} : [0, S) \xrightarrow{\sim} [0, 12)$ 的完整对应表如下（注意左侧坐标变化最快，右侧变化最慢——这正是“反字典序 / 列主序”的本质）：

| 嵌套坐标 $X \in [0, ((3, 2), 2))$ | 线性索引 $\operatorname{colex}(X) \in [0, 12)$ |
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

**推广（按条目细化同构）**：更一般地，只要 $S \preceq S'$，将上述 $\operatorname{colex}$ 公式按 $S'$ 的每个条目独立应用，就诱导了一个自然的双射同构：

$$[0, S) \xrightarrow{\;\sim\;} [0, S')$$

例如，沿 $S = ((2, 3), (4, 2))$ 的细化格，坐标 $((0, 1), (3, 0))$ 在各层级上的等价表示为：

```text
  Shape 细化格                         对应坐标同构映射
  ((2, 3), (4, 2))                    ((0, 1), (3, 0))
     /        \                          /        \
    v          v                        v          v
((2, 3), 8)  (6, (4, 2))         ((0, 1), 3)   (2, (3, 0))
     \        /                          \        /
      v      v                            v      v
       (6, 8)                              (2, 3)
         |                                   |
         v                                   v
         48                                  20
```

（验证：在 $(2,3)$ 中 $0 + 2\cdot 1 = 2$；在 $(4,2)$ 中 $3 + 4\cdot 0 = 3$；在 $(6,8)$ 中 $2 + 6\cdot 3 = 20$。）

**定义（布局函数 $\Phi_L$）**：在工程与代数中，我们最关心以一维整数作为输入的布局求值。给定布局 $L = S : D$，其**布局函数**定义为反字典序解码与步幅内积的复合：

$$\Phi_L = (D \cdot) \circ \operatorname{colex}^{-1} : [0, \operatorname{size}(L)) \longrightarrow \mathbb{Z}$$

即先经 $\operatorname{colex}^{-1}$ 将整数 $x \in [0, \operatorname{size}(L))$ 映射为嵌套坐标 $(x_1, \dots, x_m) \in [0, S)$，再经 $D \cdot$ 映射为 $d_1 x_1 + \dots + d_m x_m \in \mathbb{Z}$。

**示例**：设 $L = (5, 3) : (3, 1)$，求 $\Phi_L(11)$：
1. $\operatorname{colex}^{-1}(11) = (11 \bmod 5, \lfloor 11 / 5 \rfloor \bmod 3) = (1, 2) \in [0, 5) \times [0, 3)$；
2. $(3, 1) \cdot (1, 2) = 3 \cdot 1 + 1 \cdot 2 = 5$。

因此 $\Phi_L(11) = 5$。由于 $\Phi_L$ 是整数集合 $\mathbb{Z}_M \to \mathbb{Z}$ 上的函数，**布局函数的复合成为可能**！

---

## 第二部分：CuTe 布局代数（CuTe Layout Algebra）

在 GPU 内核设计中，高度交错或分层的内存与线程布局很少手工硬编码，而是通过**布局代数运算**自然构造出来的：
1. **逻辑除法（Logical Division）**：$A \oslash B$（用于将一个大张量按 Tile 形状切分为“块内坐标”与“块间坐标”）
2. **逻辑乘法（Logical Product）**：$A \otimes B$（用于将一个基本模式沿更大的结构平铺/复制）
3. **派生变体（Variants）**：Zipped / Tiled / Flat Divide 与 Blocked / Raked / Zipped / Tiled / Flat Product，以及左/右逆布局。

### 2.1 逻辑除法与逻辑乘法的直观实例

#### 实例 1：逻辑除法 $A \oslash B$

设被除布局 $A = (6, 8) : (1, 6)$（$6 \times 8$ 列主序矩阵，共 $48$ 个元素），除数（Tile 布局）$B = (2, 4) : (1, 6)$（对应 $A$ 左上角的 $2 \times 4$ 子块 $\{0, 1, 6, 7, 12, 13, 18, 19\}$）：

$$A \oslash B = ((2, 4), (3, 2)) : ((1, 6), (2, 24))$$

- **模态 0**：$(2, 4) : (1, 6)$，遍历单个 $2 \times 4$ 子块内的 $8$ 个元素；
- **模态 1**：$(3, 2) : (2, 24)$，遍历整个 $6 \times 8$ 矩阵中排列的 $3 \times 2 = 6$ 个互不相交的 $2 \times 4$ 子块（垂直下一块偏移 $+2$，水平下一块偏移 $+24$）。

将模态 0 作为行（块内 $8$ 个位置）、模态 1 作为列（$6$ 个子块）展开，得到完整的 $8 \times 6$ 索引表：

| 块内索引 \ 块坐标 | 块 (0,0) | 块 (1,0) | 块 (2,0) | 块 (0,1) | 块 (1,1) | 块 (2,1) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0: (0,0)** | 0 | 2 | 4 | 24 | 26 | 28 |
| **1: (1,0)** | 1 | 3 | 5 | 25 | 27 | 29 |
| **2: (0,1)** | 6 | 8 | 10 | 30 | 32 | 34 |
| **3: (1,1)** | 7 | 9 | 11 | 31 | 33 | 35 |
| **4: (0,2)** | 12 | 14 | 16 | 36 | 38 | 40 |
| **5: (1,2)** | 13 | 15 | 17 | 37 | 39 | 41 |
| **6: (0,3)** | 18 | 20 | 22 | 42 | 44 | 46 |
| **7: (1,3)** | 19 | 21 | 23 | 43 | 45 | 47 |

#### 实例 2：逻辑乘法 $A \otimes B$

设基本块 $A = (3, 3) : (3, 1)$（$3 \times 3$ 行主序块，大小为 $9$），平铺布局 $B = (2, 2) : (1, 4)$（大小为 $4$，陪域跨度 $\operatorname{cosize}(B) = 1 + 1\cdot 1 + 1\cdot 4 = 6$，其矩阵元素为 $\begin{pmatrix}0 & 4\\ 1 & 5\end{pmatrix}$）：

$$A \otimes B = ((3, 3), (2, 2)) : ((3, 1), (9, 36))$$

- **模态 0**：保持原始块 $A = (3, 3) : (3, 1)$ 不变（按反字典序展平 $A$ 的 $9$ 个元素依次为 $0, 3, 6, 1, 4, 7, 2, 5, 8$）；
- **模态 1**：将 $B$ 经由 $A$ 的补空间 $A^c = (6) : (9)$ 提升，得到 $(2, 2) : (9, 36)$，将 $A$ 完整复制到基址 $0, 9, 36, 45$ 处（保留了 $B$ 中偏移 $2, 3$ 对应的空隙 $18..35$！）。

展开为 $9 \times 4$ 索引表（行 = 模态 0 的 9 个块内位置，列 = 模态 1 的 4 个副本位置）：

| 块内反字典序 \ 副本坐标 | (0,0) | (1,0) | (0,1) | (1,1) |
| :---: | :---: | :---: | :---: | :---: |
| **0: (0,0)** | 0 | 9 | 36 | 45 |
| **1: (1,0)** | 3 | 12 | 39 | 48 |
| **2: (2,0)** | 6 | 15 | 42 | 51 |
| **3: (0,1)** | 1 | 10 | 37 | 46 |
| **4: (1,1)** | 4 | 13 | 40 | 49 |
| **5: (2,1)** | 7 | 16 | 43 | 52 |
| **6: (0,2)** | 2 | 11 | 38 | 47 |
| **7: (1,2)** | 5 | 14 | 41 | 50 |
| **8: (2,2)** | 8 | 17 | 44 | 53 |

### 2.2 四大核心原语：复合、拼接、补集与合并

逻辑除法与逻辑乘法完全建立在四个更底层的原子操作之上：

**定义（逻辑除法与逻辑乘法）**：
1. **$A$ 被 $B$ 逻辑除（Logical Division）**：
   $$A \oslash B = \left( A \circ B,\; A \circ B^c \right) = A \circ (B, B^c), \qquad \text{其中 } B^c = \operatorname{comp}(B, \operatorname{size}(A))$$
2. **$A$ 与 $B$ 逻辑乘（Logical Product）**：
   $$A \otimes B = \left( A,\; A^c \circ B \right), \qquad \text{其中 } A^c = \operatorname{comp}(A, \operatorname{size}(A) \cdot \operatorname{cosize}(B))$$

下面逐一给出这四个原子操作的严格定义：

#### 1. 复合（Composition：$B \circ A$）

**定义**：给定两个布局 $A$ 与 $B$，它们的**复合**是一个满足如下两条性质的布局 $B \circ A$：
1. **形状细化条件**：$\operatorname{shape}(B \circ A) \preceq \operatorname{shape}(A)$（即复合结果的形状是对 $A$ 的形状的细化，从而保持 $A$ 的逻辑模态边界）；
2. **函数等价条件**：$\Phi_{B \circ A} = \Phi_B \circ \Phi_A$。

**示例**：设 $A = (4, 6) : (6, 1)$，$B = (12, 4) : (4, 1)$，则：

$$B \circ A = ((2, 2), 6) : ((24, 1), 4)$$

**点态验证**（取输入 $x = 3$）：
- $\Phi_A(3) = (3, 0) \cdot (6, 1) = 18$；
- $\Phi_B(18) = (18 \bmod 12, \lfloor 18 / 12 \rfloor) \cdot (4, 1) = (6, 1) \cdot (4, 1) = 25$；
- $\Phi_{B \circ A}(3) = ((1, 1), 0) \cdot ((24, 1), 4) = 24 \cdot 1 + 1 \cdot 1 + 4 \cdot 0 = 25$。完全一致！

#### 2. 拼接（Concatenation：$(L, L')$）

**定义**：给定两个布局 $L = S : D$ 与 $L' = S' : D'$，它们的**拼接**直接将形状与步幅分别并列组成二元元组：

$$(L, L') = (S, S') : (D, D')$$

**示例**：若 $L = (2, 2) : (2, 1)$ 且 $L' = (3, 5) : (1, 3)$，则 $(L, L') = ((2, 2), (3, 5)) : ((2, 1), (1, 3))$。

#### 3. 补集（Complement：$\operatorname{comp}(L, N)$）

**定义**：给定布局 $L$ 与目标陪域大小（正整数）$N$，其**补布局** $L' = \operatorname{comp}(L, N)$ 是一个满足以下两条性质的布局：
1. 拼接布局 $(L, L')$ 是**紧致的（Compact）**（即 $\Phi_{(L, L')} : [0, N) \to [0, N)$ 为双射，所有模态按步幅升序排列后严丝合缝地铺满 $[0, N)$，无空隙且无重叠）；
2. 大小互补：$\operatorname{size}(L) \cdot \operatorname{size}(L') = N$。

**示例**：设 $L = (3, 7) : (2, 30)$ 且 $N = 210$，则：

$$\operatorname{comp}(L, 210) = (2, 5) : (1, 6)$$

**验证**：拼接后的全部模态按步幅升序排列为：
- $2 : 1$（覆盖 $[0, 2)$，下一连续步幅 $2 \cdot 1 = 2$）
- $3 : 2$（下一连续步幅 $3 \cdot 2 = 6$）
- $5 : 6$（下一连续步幅 $5 \cdot 6 = 30$）
- $7 : 30$（覆盖总大小 $7 \cdot 30 = 210$）

因此 $(L, L') = ((3, 7), (2, 5)) : ((2, 30), (1, 6))$（或等价地 $((2, 5), (3, 7)) : ((1, 6), (2, 30))$）确实是大小为 $210$ 的紧致布局。

#### 4. 合并（Coalesce：$\operatorname{coal}(L)$）

**定义**：给定布局 $L$，其**合并布局** $\operatorname{coal}(L)$ 通过以下两步获得：
1. 将 $L$ 彻底**展平（Flatten）**为一维模态序列（同时移除大小为 $1$ 的退化模态）；
2. 只要相邻两个模态满足连续步幅条件 $s_i d_i = d_{i+1}$，就将其合并：
   $$(s_i, s_{i+1}) : (d_i, d_{i+1}) \;\rightsquigarrow\; (s_i s_{i+1}) : d_i \qquad (\text{当 } s_i d_i = d_{i+1})$$

`coalesce` 在**严格保持布局函数 $\Phi_L$ 不变**的前提下，将布局化简为最简规范形式。

**示例**：设 $L = (2, 3, 2, 3) : (12, 6, 1, 2)$：
- $2 \cdot 12 = 24 \neq 6$（不能合并）；
- $3 \cdot 6 = 18 \neq 1$（不能合并）；
- $2 \cdot 1 = 2$（满足条件！合并为 $6 : 1$）。

于是 $\operatorname{coal}(L) = (2, 3, 6) : (12, 6, 1)$。

### 2.3 派生划分、乘积变体与左右逆布局

在实际 CuTe 编程（如 `local_tile`、`local_partition`、`TiledCopy` 与 `TiledMMA`）中，为了处理多维张量并按模态保持语义对齐，CuTe 在逻辑除法与逻辑乘法的基础上定义了一组标准派生运算（以模态级 `Tiler` $\langle B_0, B_1, \dots, B_{r-1} \rangle$ 按各模态独立作用，再通过 `zip` 重排模态层级）：

| 派生算子 | 代数定义（以二维 $A = (A_0, A_1)$ 与 $B = \langle B_0, B_1 \rangle$ 为例） | 输出模态语义 | 典型 GPU 场景 |
| :--- | :--- | :--- | :--- |
| **Zipped Divide** | $\operatorname{zip}(A_0 \oslash B_0,\; A_1 \oslash B_1) = ((B_0\text{-tile}, B_1\text{-tile}),\; (\text{Rest}_0, \text{Rest}_1))$ | `((TileM, TileN), (RestM, RestN))` | `local_tile`（按 CTA 坐标切片提取 Tile） |
| **Tiled Divide** | 将 Zipped Divide 的外层 Rest 模态展平展开 | `((TileM, TileN), RestM, RestN)` | 直接以 `(_, cta_m, cta_n)` 索引 |
| **Flat Divide** | 将内层 Tile 与外层 Rest 全部展平到顶层 | `(TileM, TileN, RestM, RestN)` | 供多维逐模态算子继续分块 |
| **Blocked Product** | $\operatorname{zip}(A_0 \otimes B_0,\; A_1 \otimes B_1)$ | `((TileM, RestM), (TileN, RestN))` | 按块平铺：每个块内元素在逻辑空间相邻 |
| **Raked Product** | 对 Blocked Product 交换每个维度内的 `(Tile, Rest)` 顺序 | `((RestM, TileM), (RestN, TileN))` | 线程交错分区：相邻逻辑坐标交错分配给不同线程 |
| **Zipped / Tiled / Flat Product** | 与 Divide 对偶的模态重组方式 | `((Tile), (Rest))` 等 | 构造 `TiledMMA` 与 `TiledCopy` 原子重复 |

此外，在建立线程坐标到张量坐标（TV $\to$ MN）与张量坐标到线程坐标（MN $\to$ TV）的双向映射时，需要布局的**广义逆**：

- **右逆（Right-Inverse，$L^{-1}_R$）**：满足 $\Phi_L \circ \Phi_{L^{-1}_R} = \operatorname{id}_{[0, M')}$（其中 $M'$ 是 $L$ 的值域从 $0$ 开始的最大连续前缀长度）。右逆将物理偏移量还原为能命中该偏移量的逻辑坐标（常用于从 SMEM/GMEM 物理偏移反推对应元素）。
- **左逆（Left-Inverse，$L^{-1}_L$）**：当 $L$ 是单射（无 stride-0 广播且无碰撞）时，存在左逆满足 $\Phi_{L^{-1}_L} \circ \Phi_L = \operatorname{id}_{[0, \operatorname{size}(L))}$。左逆将由 $L$ 生成的物理偏移量映射回原始逻辑索引（是 `local_partition` 将线程布局映射到张量空间的核心工具）。

### 2.4 复合的微妙边界与可处理布局（Tractable Layouts）

计算上述布局代数运算——特别是**复合 $B \circ A$**——存在本质的数学微妙之处。考察两个布局函数 $\Phi_A$ 与 $\Phi_B$ 的串联：

```text
          colex⁻¹         D·                  colex⁻¹         E·
  [0, M) ────────> [0, S) ──> [0, N) ────────> [0, T) ──────> [0, K)
  \__________________________/        \__________________________/
               Φ_A                                 Φ_B
```

**核心问题**：我们能否总将复合函数 $\Phi_B \circ \Phi_A : [0, M) \to [0, K)$ 重新分解为单个布局的形式：

```text
          colex⁻¹          ?·
  [0, M) ────────> [0, ?) ────> [0, K)
  \__________________________________/
                 Φ_B ∘ Φ_A
```

**答案：并非总是如此！** 因此，我们需要刻画一类既具有足够表达力、又满足良态数学性质的布局子集，以保证复合与代数运算的存在性与闭性。

**定义（可处理布局，Tractable Layout）**：称一个布局 $L$ 是**可处理的（Tractable）**，当且仅当 $L$ 可以通过对某个**列主序（Column-Major）布局**施行以下四种操作的有限次组合得到：
1. **置换模态（Permuting modes）**；
2. **删除模态（Removing modes）**；
3. **插入步幅为 $0$ 的模态（Inserting modes with stride 0）**；
4. **重新加括号 / 改变嵌套轮廓（Reparenthesizing）**。

> **注记（显式整除性刻画）**：可处理布局等价于一条清晰的显式整除条件——将 $L$ 中所有非零步幅模态 $(s_i : d_i)$ 按步幅从小到大排序为 $(s_{\pi(1)} : d_{\pi(1)}), \dots, (s_{\pi(k)} : d_{\pi(k)})$ 后，对所有 $1 \le r < k$ 均满足**步幅整除条件**：
> $$s_{\pi(r)} \cdot d_{\pi(r)} \;\Big|\; d_{\pi(r+1)}$$
> （其中对 $r=1$ 隐含 $1 \mid d_{\pi(1)}$，即所有步幅均为正整数且每个模态所张成的跨度整除下一个更大步幅）。

可处理布局涵盖了 GPU 编程中几乎所有核心模式（置换、切片、广播、分区）：
- **紧致布局（Compact Layouts）**：凡紧致布局必可处理。例如 $L = ((2, 2), (2, 2)) : ((8, 1), (4, 2))$（排序后为 $2:1, 2:2, 2:4, 2:8$）。
- **跨步布局（Strided Layouts）**：从可处理布局删除若干模态所得。例如 $L = (8, 8) : (1, 16)$（可视为从 $(8, 2, 8) : (1, 8, 16)$ 删除 $2:8$ 模态得到）。
- **广播布局（Broadcast Layouts）**：向可处理布局追加步幅为 $0$ 的模态所得。例如 $L = (128, 128) : (1, 0)$。

---

## 第三部分：范畴论基础（Categories）

为了给可处理布局的代数体系建立统一、严谨且直观的数学框架，本讲将其与抽象代数中的核心工具——**范畴（Category）**与**函子（Functor）**联系起来。

### 3.1 范畴的定义与经典范例

**定义（范畴，Category）**：一个范畴 $\mathcal{C}$ 由以下三部分组成：
1. 一个**对象（Objects）**类 $\operatorname{ob}(\mathcal{C}) = \{X, Y, Z, \dots\}$；
2. 一个**态射（Morphisms）**类 $\operatorname{mor}(\mathcal{C}) = \{f, g, h, \dots\}$，每个态射具有定义域与陪域 $f : X \to Y$；
3. 一个满足结合律与恒等态射公理的**复合规则（Composition Rule）**：
   $$X \xrightarrow{\;f\;} Y \xrightarrow{\;g\;} Z \quad\rightsquigarrow\quad X \xrightarrow{\;g \circ f\;} Z$$

#### 范例 1：有限集范畴 $\mathbf{FinSet}$
- **对象**：有限整数区间 $[0, n) = \{0, 1, \dots, n - 1\}$（$n \ge 0$）；
- **态射**：集合间的函数 $f : [0, n) \to [0, m)$；
- **复合**：普通函数复合 $[0, n) \xrightarrow{f} [0, m) \xrightarrow{g} [0, p) \rightsquigarrow g \circ f : [0, n) \to [0, p)$。

#### 范例 2：有限维实向量空间范畴 $\mathbf{Vect}$
- **对象**：欧氏空间 $\mathbb{R}^n$（$n \ge 0$）；
- **态射**：$m \times n$ 矩阵 $A : \mathbb{R}^n \to \mathbb{R}^m$；
- **复合**：矩阵乘法 $\mathbb{R}^n \xrightarrow{A} \mathbb{R}^m \xrightarrow{B} \mathbb{R}^p \rightsquigarrow BA : \mathbb{R}^n \to \mathbb{R}^p$。

#### 范例 3：正整数整除偏序范畴 $(\mathbb{Z}_{>0}, \mid)$
- **对象**：正整数 $a \in \mathbb{Z}_{>0}$；
- **态射**：存在唯一态射 $a \to b$ 当且仅当 $a$ 整除 $b$（$a \mid b$），否则无态射；
- **复合**：等价于整除关系的传递性（$a \mid b$ 且 $b \mid c \implies a \mid c$）。

### 3.2 函子（Functor）

范畴之间的保持结构的映射称为**函子**。

**定义（函子）**：给定两个范畴 $\mathcal{C}$ 与 $\mathcal{D}$，一个**函子** $F : \mathcal{C} \to \mathcal{D}$ 将每个对象 $X \in \operatorname{ob}(\mathcal{C})$ 映为 $FX \in \operatorname{ob}(\mathcal{D})$，将每个态射 $f : X \to Y$ 映为 $Ff : FX \to FY$，且与复合及恒等态射兼容：

$$F(g \circ f) = F(g) \circ F(f), \qquad F(\operatorname{id}_X) = \operatorname{id}_{FX}$$

**范例（线性化函子 $F : \mathbf{FinSet} \to \mathbf{Vect}$）**：
- 对象映射：$[0, n) \longmapsto \mathbb{R}^n$；
- 态射映射：函数 $f : [0, n) \to [0, m)$ 映为 $m \times n$ 置换/指示矩阵 $Ff$：
  $$(Ff)_{i, j} = \begin{cases} 1, & f(j) = i \\ 0, & \text{其他} \end{cases}$$

函数复合在函子 $F$ 下精确对应矩阵乘法：$F(g \circ f) = (Fg)(Ff)$。

---

## 第四部分：布局的范畴——$\mathbf{Tuple}$ 与 $\mathbf{Nest}$

我们的目标是构造一个范畴，使其**态射直接编码 CuTe 布局**，且态射复合直接对应布局复合。下面先从扁平元组情形（$\mathbf{Tuple}$）入手，再推广到完整的嵌套元组情形（$\mathbf{Nest}$）。

### 4.1 扁平布局范畴 $\mathbf{Tuple}$

**定义（范畴 $\mathbf{Tuple}$）**：
1. **对象**：扁平正整数元组 $S = (s_1, \dots, s_m)$；
2. **态射**：从 $(s_1, \dots, s_m)$ 到 $(t_1, \dots, t_n)$ 的态射 $f : (s_1, \dots, s_m) \to (t_1, \dots, t_n)$ 由一个**带基点映射（Pointed Map）**
   $$\alpha : \{*, 1, \dots, m\} \longrightarrow \{*, 1, \dots, n\}$$
   指定，满足三条公理：
   - **保基点**：$\alpha(*) = *$（映射到基点 $*$ 代表广播/丢弃，即步幅为 $0$）；
   - **非基点单射性**：若 $\alpha(i) = \alpha(i') \neq *$，则 $i = i'$（不允许两个源模态映射到同一个目标模态）；
   - **大小保持**：若 $\alpha(i) = j \neq *$，则 $s_i = t_j$；
3. **复合**：直接取底层带基点映射的函数复合：
   $$S \xrightarrow[\alpha]{f} T \xrightarrow[\beta]{g} U \quad\rightsquigarrow\quad S \xrightarrow[\beta \circ \alpha]{g \circ f} U$$

#### 图形化表示（二分连线图）与合法/非法判别

在课件的图示惯例中，源元组 $S$ 写在左侧（**自下而上**依次为索引 $1, 2, \dots, m$），目标元组 $T$ 写在右侧（**自下而上**依次为索引 $1, 2, \dots, n$）；若 $\alpha(i) = j$，则从左侧第 $i$ 项连一条线到右侧第 $j$ 项；若 $\alpha(i) = *$，则左侧该项无连线。

- **合法 $\mathbf{Tuple}$-态射示例**（Slides 51 & 56）：
  - 恒等/平行映射 $f : (4, 6) \to (4, 6)$（$4 \to 4, 6 \to 6$）；
  - 模态交换 $g : (4, 6) \to (6, 4)$（$4 \to 4, 6 \to 6$ 交叉连线）；
  - 含插入与广播的映射 $h : (6, 4) \to (6, 2, 4, 3)$（$6 \to 6, 4 \to 4$，右侧的 $2, 3$ 无入边代表跨步间隙）；
  - 部分广播映射 $k : (8, 8) \to (8, 8)$（仅其中一个 $8$ 连通，另一个映至 $*$）。
- **非法反例**（Slide 52）：
  - **违反单射性**：两条边同时指向目标中的同一个条目（例如 $(4, 6)$ 的两个条目或两个相同的条目汇聚到目标中的同一条目，导致地址叠加冲突）；
  - **违反大小保持**：将大小为 $5$ 的条目连线到大小为 $2$ 的目标条目（$s_i \neq t_j$）。
- **态射复合即图形拼接（Pasting Diagrams）**（Slide 53）：将 $g : (4, 6) \to (6, 4)$ 与 $h : (6, 4) \to (6, 2, 4)$ 首尾相接，沿连线追踪路径，立即得到复合态射 $h \circ g : (4, 6) \to (6, 2, 4)$（$4 \to 4$ 跨过 $6$ 与 $2$，$6 \to 6$ 保持在底端）。

> **数学注记（与 Operad 理论的深层联系）**：范畴 $\mathbf{Tuple}$ 的构造源于代数拓扑与高等代数中的 **Operad（运算子代数）**理论——如结合 Operad $\mathbf{Assoc}$、交换 Operad $\mathbf{Comm}$、李 Operad $\mathbf{Lie}$。更精确地说，$\mathbf{Tuple}$（及其嵌套变体 $\mathbf{Nest}$）自然作为特定**着色 Operad（Colored Operads）的算子范畴（Category of Operators）**的子范畴出现（记号中的基点 $*$ 正是 Segal 范畴与算子范畴中的经典记号）。

### 4.2 从 $\mathbf{Tuple}$-态射到布局的编码构造与对应定理

**构造（编码布局 $L_f$）**：给定 $\mathbf{Tuple}$-态射 $f : (s_1, \dots, s_m) \xrightarrow{\alpha} (t_1, \dots, t_n)$，定义其编码的布局为：

$$L_f = (s_1, \dots, s_m) : (d_1, \dots, d_m)$$

其中每个模态的步幅由目标元组的前缀乘积唯一确定：

$$d_i = \begin{cases} t_1 \cdots t_{\alpha(i)-1}, & \alpha(i) \neq * \\ 0, & \alpha(i) = * \end{cases}$$

（约定当 $\alpha(i) = 1$ 时空乘积为 $1$。）

**不可达反例**（Slide 57）：布局 $L = (4, 6) : (1, 5)$ 无法由任何 $\mathbf{Tuple}$-态射生成。因为 $d_1 = 1$ 要求 $t_1 = 4$ 位于目标最底端，那么后续任何目标位置的步幅 $t_1 \cdots t_{j-1}$ 必为 $4$ 的倍数，不可能等于 $5$（$4 \nmid 5$）！

**扁平对应定理（Correspondence Theorem）**：
1. 由 $\mathbf{Tuple}$-态射编码出的布局**恰好是全体扁平可处理布局（Flat Tractable Layouts）**；
2. 在除去退化情形（如大小为 $1$ 的冗余模态与目标中末尾多余的未命中条目）后，存在严格的一一对应：

$$\text{非退化扁平可处理布局} \;\longleftrightarrow\; \left\{ \text{标准型的非退化 } \mathbf{Tuple}\text{-态射} \right\}$$

其中**标准型（Standard Form）**要求目标元组中仅保留被 $\alpha$ 命中的条目，以及为了产生相邻被命中条目之间的步幅倍增因子所必需的**单个最简间隙条目**（例如步幅从 $s_1 d_1 = 8$ 跳到 $d_2 = 64$，则在目标中插入唯一间隙条目 $64 / 8 = 8$）。

三类基本可处理布局与 $\mathbf{Tuple}$-态射类型的精确字典对应如下：

| 布局类别 | 示例布局 | 对应的 $\mathbf{Tuple}$-态射类型 | 标准态射结构（自下而上） |
| :--- | :--- | :--- | :--- |
| **紧致布局（Compact）** | $L = (4, 6) : (6, 1)$ | **置换（Permutation）**（双射） | $(4, 6) \to (6, 4)$：$4 \mapsto 4, 6 \mapsto 6$ |
| **跨步布局（Strided）** | $L = (4, 6) : (2, 64)$ | **插入（Insertion）**（单射，含间隙） | $(4, 6) \to (2, 4, 8, 6)$：$4 \mapsto 4$（步幅 $2$），$6 \mapsto 6$（步幅 $2\cdot 4\cdot 8=64$） |
| **广播布局（Broadcast）** | $L = (128, 128) : (128, 0)$ | **投影（Projection）**（含映至 $*$） | $(128, 128) \to (128, 128)$：第一个 $128 \mapsto t_2=128$（步幅 $128$），第二个 $128 \mapsto *$（步幅 $0$） |

### 4.3 $\mathbf{Tuple}$ 上的代数运算与实现函子

之所以引入范畴 $\mathbf{Tuple}$，是因为**布局上的所有复杂代数运算都精确对应于 $\mathbf{Tuple}$-态射上的极其简单的组合操作**：

1. **复合定理与实现函子（Realization Functor）**（Slides 62–63）：
   存在一个**实现函子** $\mathbf{Tuple} \to \mathbf{Set}$：
   - 对象映射：$S \longmapsto [0, \operatorname{size}(S))$；
   - 态射映射：$(f : S \to T) \longmapsto (\Phi_{L_f} : [0, \operatorname{size}(S)) \to [0, \operatorname{size}(T)))$。
   特别地，若 $f : S \to T$ 与 $g : T \to U$ 可复合，则：
   $$L_g \circ L_f = L_{g \circ f}$$
   *示例*（Slide 62）：$f : (4, 6) \to (4, 2, 6)$（$4\mapsto 4, 6\mapsto 6$，对应 $L_f = (4,6):(1,8)$）与 $g : (4, 2, 6) \to (2, 4, 6)$（交换前两项），拼接即得 $g \circ f : (4, 6) \to (2, 4, 6)$（对应 $L_{g\circ f} = (4,6):(2,8)$）。

2. **补集定理**（Slide 64）：
   若 $f : S \to T$ 是**单射** $\mathbf{Tuple}$-态射（即所有源条目均不映至 $*$），定义其补态射 $f^c : S^c \to T$ 为将目标 $T$ 中**所有未被 $f$ 命中的条目**按自下而上顺序打包为源元组 $S^c$ 并恒等映入 $T$。则：
   $$L_{f^c} = \operatorname{comp}(L_f, \operatorname{size}(T))$$
   *示例*：$f : (8, 8) \to (2, 8, 2, 8)$ 命中两个 $8$（步幅 $2, 32$），则未命中条目为两个 $2$，故 $f^c : (2, 2) \to (2, 8, 2, 8)$，编码出 $L_{f^c} = (2, 2) : (1, 16) = \operatorname{comp}(L_f, 256)$。

3. **合并定理**（Slide 65）：
   在 $\mathbf{Tuple}$-态射的图示中，**相邻且平行（按相同顺序映至目标中相邻位置）的边束**可以合并为单条边，新条目大小为原条目乘积，记为 $\operatorname{coal}(f)$。则：
   $$L_{\operatorname{coal}(f)} = \operatorname{coal}(L_f)$$
   *示例*：$f : (2, 2, 5, 5) \to (2, 2, 2, 5, 5)$ 平行映射前两个 $2$ 至底端 $(2,2)$、后两个 $5$ 至顶端 $(5,5)$，合并后 $\operatorname{coal}(f) : (4, 25) \to (4, 2, 25)$，对应 $L_{\operatorname{coal}(f)} = (4, 25) : (1, 8)$。

### 4.4 嵌套布局范畴 $\mathbf{Nest}$ 与完整代数定理

为了表达层次化嵌套布局（如 `mma.sync` / `wgmma` TV 布局及分块张量），我们将 $\mathbf{Tuple}$ 推广至嵌套范畴 $\mathbf{Nest}$。

**记号**：任意嵌套元组 $S$ 可唯一写作 $S = (s_1, \dots, s_m)^P$，其中 $S^\flat = (s_1, \dots, s_m)$ 是 $S$ 的展平（Flattening），$P = \operatorname{prof}(S)$ 是 $S$ 的括号轮廓（Profile）。

**定义（范畴 $\mathbf{Nest}$）**：
1. **对象**：嵌套元组 $S = (s_1, \dots, s_m)^P$；
2. **态射**：$f : (s_1, \dots, s_m)^P \to (t_1, \dots, t_n)^Q$ 由满足与 $\mathbf{Tuple}$ 相同三条公理的带基点映射 $\alpha : \{*, 1, \dots, m\} \to \{*, 1, \dots, n\}$ 指定（$\alpha(*)=*$、非基点单射、$s_i = t_{\alpha(i)}$）；
3. **复合**：底层带基点映射的函数复合。

编码公式与 $\mathbf{Tuple}$ 完全一致，只需为步幅向量 $(d_1, \dots, d_m)$ 赋予源对象相同的轮廓 $P$：$L_f = (s_1, \dots, s_m)^P : (d_1, \dots, d_m)^P$。

#### $\mathbf{Nest}$-态射编码真实布局的三大范例（Slides 68–73）

1. **嵌套布局示例**：$L = ((2, 3), 2, 3) : ((3, 1), 18, 6)$
   - 源对象：$S = ((2, 3), 2, 3)$（模态 0 组合为大小 $6$）；
   - 目标对象：$T = (3, 2, 3, 2)$（前缀积步幅依次为 $1, 3, 6, 18$）；
   - 映射 $\alpha$：$s_1=2 \mapsto t_2=2\,(3)$，$s_2=3 \mapsto t_1=3\,(1)$，$s_3=2 \mapsto t_4=2\,(18)$，$s_4=3 \mapsto t_3=3\,(6)$。

2. **`mma.sync` 累加器 TV 布局**：$L = ((4, 8), (2, 2)) : ((32, 1), (16, 8))$
   - 源对象：$S = ((4, 8), (2, 2))$（模态 0 = 32 线程，模态 1 = 4 值）；
   - 目标对象：$T = (8, 2, 2, 4)$（前缀积步幅 $1, 8, 16, 32$，即 $16 \times 8$ 累加矩阵的列主序分解）；
   - 映射 $\alpha$：$s_1=4 \mapsto t_4\,(32)$，$s_2=8 \mapsto t_1\,(1)$，$s_3=2 \mapsto t_3\,(16)$，$s_4=2 \mapsto t_2\,(8)$。

3. **`wgmma` 累加器 TV 布局**：$L = ((4, 8, 4), (2, 2, 8)) : ((128, 1, 16), (64, 8, 512))$
   - 源对象：$S = ((4, 8, 4), (2, 2, 8))$（模态 0 = 128 线程，模态 1 = 32 值）；
   - 目标对象：$T = (8, 2, 4, 2, 4, 8)$（前缀积步幅 $1, 8, 16, 64, 128, 512$，覆盖 $64 \times 64$ 累加块）；
   - 映射 $\alpha$：$s_1=4 \mapsto t_5\,(128)$，$s_2=8 \mapsto t_1\,(1)$，$s_3=4 \mapsto t_3\,(16)$，$s_4=2 \mapsto t_4\,(64)$，$s_5=2 \mapsto t_2\,(8)$，$s_6=8 \mapsto t_6\,(512)$。

#### $\mathbf{Nest}$ 范畴核心定理总览（Slides 74–84）

**定理 1（嵌套对应定理）**：
1. 由 $\mathbf{Nest}$-态射编码出的布局**恰好是全体可处理布局（Tractable Layouts）**；
2. 存在严格的一一对应：
   $$\text{非退化可处理布局} \;\longleftrightarrow\; \left\{ \text{标准型的非退化 } \mathbf{Nest}\text{-态射} \right\}$$

**定理 2（实现函子与复合定理）**：
存在实现函子 $\mathbf{Nest} \to \mathbf{Set}$（$S \mapsto [0, \operatorname{size}(S))$，$f \mapsto \Phi_{L_f}$）。特别地，对任意可复合的非退化 $\mathbf{Nest}$-态射 $f : S \to T$ 与 $g : T \to U$：

$$L_g \circ L_f = L_{g \circ f}$$

*示例*（Slides 75–76）：
- $f : ((4, 2), (2, 4)) \to (2, 2, 4, 4)$，编码 $L_f = ((4, 2), (2, 4)) : ((4, 1), (2, 16))$；
- $g : (2, 2, 4, 4) \to (2, 2, 3, 4, 4)$，编码 $L_g = (2, 2, 4, 4) : (1, 2, 12, 48)$；
- 复合态射 $g \circ f : ((4, 2), (2, 4)) \to (2, 2, 3, 4, 4)$ 直接编码出：
  $$L_{g \circ f} = ((4, 2), (2, 4)) : ((12, 1), (2, 48))$$

**定理 3（合并定理）**：对任意 $\mathbf{Nest}$-态射 $f : S \to T$，先忽略轮廓展平、再合并连续平行边束得 $\operatorname{coal}(f)$，则：

$$L_{\operatorname{coal}(f)} = \operatorname{coal}(L_f)$$

*示例*（Slides 78–79）：$L_f = ((2, 2, 2), 2) : ((8, 1, 2), 4)$，其后三个条目 $(2, 2, 2)$ 连续平行映至目标底端 $(2, 2, 2)$，合并后 $\operatorname{coal}(f) : (2, 8) \to (8, 2)$，得 $L_{\operatorname{coal}(f)} = (2, 8) : (8, 1)$。

**定理 4（补集定理）**：若 $f : S \to T$ 是单射 $\mathbf{Nest}$-态射且 $N = \operatorname{size}(T)$，则补态射 $f^c$ 满足：

$$\operatorname{coal}(L_{f^c}) = \operatorname{comp}(L_f, N)$$

*示例*（Slides 80–81）：$f : ((4, 4, 4), 5) \to (5, 2, 4, 4, 4)$（$N = 640$），编码 $L_f = ((4, 4, 4), 5) : ((10, 40, 160), 1)$；唯一未命中条目为 $t_2 = 2$，故 $f^c : (2) \to (5, 2, 4, 4, 4)$，得 $L_{f^c} = (2) : (5)$。

**定理 5（拼接定理）**：若 $f : S \to T$ 与 $g : U \to T$ 是具有**相同目标且像集不相交（Disjoint Images）**的 $\mathbf{Nest}$-态射，定义拼接态射 $(f, g) : (S, U) \to T$，则：

$$L_{(f, g)} = (L_f, L_g)$$

*示例*（Slides 82–83）：共同目标 $T = (5, 2, 2, 3)$（步幅 $1, 5, 10, 20$），$f : (2, 2) \to T$ 命中 $\{t_2, t_3\}$（$L_f = (2, 2) : (5, 10)$），$g : (3, 5) \to T$ 命中 $\{t_4, t_1\}$（$L_g = (3, 5) : (20, 1)$），像集不相交，故 $L_{(f, g)} = ((2, 2), (3, 5)) : ((5, 10), (20, 1))$。

**定理 6（逻辑除法与逻辑乘法定理）**（Slide 84）：
在态射层面定义：

$$f \oslash g = (f \circ g,\; f \circ g^c), \qquad f \otimes g = (f,\; f^c \circ g)$$

则对任意非退化 $\mathbf{Nest}$-态射 $f, g$：
1. 若 $g$ **整除（Divides）** $f$（即除法可容许），则：
   $$\operatorname{coal}(L_{f \oslash g}) = \operatorname{coal}(L_f \oslash L_g)$$
2. 若 $f$ 与 $g$ **乘积可容许（Product Admissible）**，则：
   $$L_{f \otimes g} = L_f \otimes L_g$$

---

## 第五部分：基于范畴论的通用复合算法（The Composition Algorithm）

定理 2 告诉我们：只要两个态射 $f : S \to T$ 与 $g : U \to V$ 满足 $T = U$，复合就是平凡的连线拼接 $g \circ f$。然而在实际输入两个可处理布局 $A$ 与 $B$ 时，它们标准表示的中间元组 $T$ 与 $U$ 往往**形状不一致**（例如 $T = (6, 4)$ 而 $U = (12, 4)$）。

本节展示如何通过**公共细化（Mutual Refinement）**、**拉回（Pullback）**与**推前（Pushforward）**，将任意两个可复合的可处理布局 $A, B$ 转化为可直接拼接的态射 $f'$ 与 $g'$。

### 5.1 完整算例 1：$A = (4, 6) : (6, 1)$，$B = (12, 4) : (4, 1)$

**第 1 步：取标准型 $\mathbf{Nest}$-态射表示**
- $f : (4, 6) \to (6, 4)$，映射 $s_1 = 4 \mapsto t_2 = 4$（步幅 $6$），$s_2 = 6 \mapsto t_1 = 6$（步幅 $1$）；
- $g : (12, 4) \to (4, 12)$，映射 $u_1 = 12 \mapsto v_2 = 12$（步幅 $4$），$u_2 = 4 \mapsto v_1 = 4$（步幅 $1$）。

**第 2 步：构造 $T = (6, 4)$ 与 $U = (12, 4)$ 的公共细化 $(T', U')$**
目标是将 $T$ 细化为 $T'$、将 $U$ 细化为 $U'$，使 $T'$ 恰好成为 $U'$ 的一个**前缀**（因为 $\operatorname{size}(T) = 24 \le 48 = \operatorname{size}(U)$）：
- 比较最底端：$t_1 = 6$ 整除 $u_1 = 12$，故拆分 $u_1 = 12 = 6 \cdot 2$；
- 剩余 $t_2 = 4$ 与余项 $2$：$2$ 整除 $4$，故拆分 $t_2 = 4 = 2 \cdot 2$；
- 剩余的 $2$ 整除 $u_2 = 4$，故拆分 $u_2 = 4 = 2 \cdot 2$。
- 最终得到公共细化：
  $$T' = (6, 2, 2) \;\hookrightarrow\; U' = (6, 2, 2, 2)$$

**第 3 步：拉回 $f$ 与推前 $g$**
- **沿 $T' \to T$ 拉回 $f$ 得 $f'$**：由于 $t_2 = 4$ 被拆分为 $(2, 2)$，源对象中映射到 $t_2$ 的模态 $s_1 = 4$ 相应细化为嵌套模态 $(2, 2)$，并嵌入 $U'$：
  $$f' : ((2, 2), 6) \longrightarrow (6, 2, 2, 2)$$
  映射关系：$s'_1=2 \mapsto u'_2=2$，$s'_2=2 \mapsto u'_3=2$，$s'_3=6 \mapsto u'_1=6$。
- **沿 $U' \to U$ 推前 $g$ 得 $g'$**：由于 $u_1 = 12$ 拆分为 $(6, 2)$、$u_2 = 4$ 拆分为 $(2, 2)$，目标对象 $V = (4, 12)$ 中对应的 $v_1 = 4, v_2 = 12$ 同步拆分为 $V' = (2, 2, 6, 2)$（步幅 $1, 2, 4, 24$）：
  $$g' : (6, 2, 2, 2) \longrightarrow (2, 2, 6, 2)$$
  映射关系：$u'_1=6 \mapsto v'_3=6\,(4)$，$u'_2=2 \mapsto v'_4=2\,(24)$，$u'_3=2 \mapsto v'_1=2\,(1)$，$u'_4=2 \mapsto v'_2=2\,(2)$。

**第 4 步：直接复合 $g' \circ f'$ 并读出布局**
追踪每条路径：
- $s'_1 = 2 \mapsto u'_2 \mapsto v'_4$（步幅 $24$）
- $s'_2 = 2 \mapsto u'_3 \mapsto v'_1$（步幅 $1$）
- $s'_3 = 6 \mapsto u'_1 \mapsto v'_3$（步幅 $4$）

输出编码布局：

$$B \circ A = L_{g' \circ f'} = ((2, 2), 6) : ((24, 1), 4)$$

### 5.2 完整算例 2：$A = (6, 6) : (6, 1)$，$B = (12, 3, 6) : (1, 72, 12)$

**第 1 步：标准表示**
- $f : (6, 6) \to (6, 6)$（交换两个 $6$）；
- $g : (12, 3, 6) \to (12, 6, 3)$（步幅 $1, 12, 72$，故 $u_1=12 \mapsto v_1$，$u_2=3 \mapsto v_3$，$u_3=6 \mapsto v_2$）。

**第 2 步：公共细化 $T = (6, 6)$ 与 $U = (12, 3, 6)$**
- $t_1 = 6$ 拆解 $u_1 = 12 = 6 \cdot 2$；
- 余下的 $2$ 拆解 $t_2 = 6 = 2 \cdot 3$；
- 余下的 $3$ 恰好与 $u_2 = 3$ 匹配！
- 得到公共细化前缀包含：
  $$T' = (6, 2, 3) \;\hookrightarrow\; U' = (6, 2, 3, 6)$$

**第 3 步：拉回 $f$ 与推前 $g$**
- **拉回 $f'$**：源对象 $s_1 = 6$ 拆分为 $(2, 3)$，得 $f' : ((2, 3), 6) \to (6, 2, 3, 6)$：
  $s'_1=2 \mapsto u'_2=2$，$s'_2=3 \mapsto u'_3=3$，$s'_3=6 \mapsto u'_1=6$。
- **推前 $g'$**：目标对象 $v_1 = 12$ 拆分为 $(6, 2)$，得 $V' = (6, 2, 6, 3)$（前缀积步幅 $1, 6, 12, 72$）：
  $u'_1=6 \mapsto v'_1\,(1)$，$u'_2=2 \mapsto v'_2\,(6)$，$u'_3=3 \mapsto v'_4\,(72)$，$u'_4=6 \mapsto v'_3\,(12)$。

**第 4 步：复合 $g' \circ f'$ 并编码回布局**
- $s'_1 = 2 \mapsto u'_2 \mapsto v'_2$（步幅 $6$）
- $s'_2 = 3 \mapsto u'_3 \mapsto v'_4$（步幅 $72$）
- $s'_3 = 6 \mapsto u'_1 \mapsto v'_1$（步幅 $1$）

最终结果：

$$B \circ A = L_{g' \circ f'} = ((2, 3), 6) : ((6, 72), 1)$$

### 5.3 通用复合算法规范与正确性定理

将上述过程抽象为一般算法：

```text
算法：Tractable Layout Composition（可处理布局通用复合算法）
输入：可处理布局 A 与 B
步骤：
  1. 分别取 A 与 coal(B) 的标准型 Nest-态射表示：
         f : S -> T,     g : U -> V
  2. 计算 T 与 U 的公共细化（Mutual Refinement）(T', U')，
     使得 T' 规范嵌入 U'（当且仅当两者前缀乘积满足逐步整除条件时存在）；
  3. 沿细化映射 T' -> T 拉回（Pull back）f，并复合嵌入 T' -> U'，得到：
         f' : S' -> T' -> U'
  4. 沿细化映射 U' -> U 推前（Push forward）g，得到：
         g' : U' -> V'
  5. 在 Nest 范畴中直接复合态射 f' 与 g'，得到：
         g' ∘ f' : S' -> V'
  6. 取出编码布局 C = L_{g' ∘ f'}。
输出：布局 C = B ∘ A
```

> **推广注记（任意 $B$ 的情形）**：经过适当修改（允许目标侧在 $B$ 不可处理时直接用算术步幅推前，而不强制构造完整的 $V'$ 乘积塔），上述算法同样可以计算**当 $A$ 可处理且 $B$ 为任意布局**时的复合 $B \circ A$。

**定理（复合算法的完备性与正确性）**：
上述算法是**良定义的（Well-defined）**，并且保证只要可处理布局 $A$ 与 $B$ 的复合 $B \circ A$ 存在，该算法必能精确计算出 $B \circ A$。

### 5.4 未来研究方向与参考文献

**前沿开放问题（Future Directions）**：
1. **Span 范畴与 Operad 深化**：采用 Span 范畴（跨度范畴）重新表述细化与拉回/推前，进一步打通与高等 Operad 理论的联系；
2. **代数恒等式公理化**：系统刻画逻辑除法 $\oslash$、逻辑乘法 $\otimes$、补集与复合之间满足的全部代数结合律/分配律关系（用于编译器等价重写与自动化优化）；
3. **与其他布局抽象的统一**：研究 $\mathbf{Nest}$ 范畴如何与 **Swizzle 函数**、基于 $\mathbb{F}_2$ 线性代数的 **Linear Layouts（Triton）** 以及 **Integer Set Relations（ISR，多面体/整数集关系）** 协同交互。

**核心参考文献（References & Related Work）**：
- **Cris Cecka**, *CuTe Layout Representation and Algebra* (`https://arxiv.org/abs/2603.02298`)
- **Colfax Research (Jack Carlisle, Jay Shah, Reuben Stern, Paul VanKoughnett)**, *Categorical Foundations for CuTe Layouts* (`https://arxiv.org/abs/2601.05972`；博客：`https://research.colfax-intl.com/categorical-foundations-for-cute-layouts/`)
- **Bhaskaracharya et al.**, *Modeling Layout Abstractions using Integer Set Relations* (`https://arxiv.org/html/2511.10374v1`)
- **Zhou et al.**, *Linear Layouts: Robust Code Generation of Efficient Tensor Computation Using $\mathbb{F}_2$* (`https://arxiv.org/abs/2505.23819`)
- **NVIDIA CUTLASS CuTe 官方文档**：`https://docs.nvidia.com/cutlass/latest/media/docs/cpp/cute/index.html`
- **Cris Cecka 的 GPU MODE 讲座**（Lecture 57 / YouTube）：`https://www.youtube.com/watch?v=ufa4pmBOBT8`
