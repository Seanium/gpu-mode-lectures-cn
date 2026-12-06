本讲由 NVIDIA 首席研究科学家（Principal Research Scientist）、CuTe 核心作者 **Cris Cecka** 主讲，系统阐述了 CUTLASS 3.x / 4.0 的底层核心抽象 **CuTe（CUDA Tensors）**。全讲围绕 69 页核心课件展开，从 CuTe 的演进历程与 CUTLASS 4.0 Python DSL（`nvidia-cutlass-dsl`）出发，深入剖析**布局表示（Representation）**、**布局代数（Algebra）**、**层次化多模态张量折叠（Hierarchical Tensor Folding）**、**泛型算法（`copy` 与 `gemm`）**、**基于函数复合与切片的线程-数据分区（TV-Layout Partitioning）**，以及跨代 GPU 硬件的 **`MMA_Atom` / `TiledMMA` / `ThrMMA`** 与完整矩阵乘执行流。

> 原始资料来源：`upstream/lecture_057/CuTe - Copy for GPUMode.pdf`（共 69 页幻灯片）与 `upstream/lecture_057/README.md`。

---

## 一、CuTe 演进历程与 CUTLASS 架构体系（Slides 1–8）

### 1.1 CuTe 的诞生与成熟（Slide 2）

CuTe 并非凭空设计的通用 C++ 模板库，而是源于多年高性能数值计算与张量缩并（Tensor Contraction）研究的直接工程痛点：

- **FFT 研究阶段**：围绕快速傅里叶变换与高维张量缩并，探索 BLAS 接口的扩展形式。
- **低秩机器学习（Low-rank ML）研究**：面临的核心疑问是——“我需要更多张量缩并算子，而张量缩并本质上就是 GEMM，为什么实现起来如此困难？”
- **与 cuTensor 合作（Paul Springer）**：在深度使用 **CUTLASS 2.x** 时遭遇了严重的布局与迭代器维护痛点。
- **“这本来不该这么难”的攻坚阶段**：横跨 **Volta、Ampere、Hopper** 三代 Tensor Core 架构，协同 **Mohammad Osama** 推进 **StreamK** 调度，并实现接近硬件光速（Speed-of-Light, SoL）的通用张量缩并（GETT）。
- **CUTLASS 3.x 与未来架构（Vijay Thakkar）**：全面融入 CUTLASS 3.x，原生支撑 **Hopper** 与 **Blackwell** 架构及 **TMA（Tensor Memory Accelerator）**、**TMEM（Tensor Memory）** 等新硬件特性。

### 1.2 CUTLASS 开源生态与分层架构（Slide 3）

CUTLASS（`https://github.com/NVIDIA/cutlass`）定位为“在所有作用域与尺度上兼顾开发效率与极致性能的抽象体系”，曾在 GTC 2018 至 GTC 2025 连续发布演进，目前已累计 7,500+ GitHub Stars、180+ 贡献者、月均 420 万次下载，成为 NVIDIA 最受欢迎的开源项目。

CUTLASS 面向不同需求提供了多层级的编程入口：
- **CuTe 级示例**：直接编写裸核（bare naked）GEMM 与 GETT 内核，精细操控 MMA、TMA、TMEM。
- **CUTLASS 级示例**：涵盖 GETT、CONV、FastAttention、FMHA、GroupedGEMM，以及 FP4、StreamK、融合 Epilogue、分布式并行等完整优化配方。

其自底向上的五层抽象栈在**更强底层控制力（More Control）**与**更多预调优配方（More pre-tuned recipes）**之间形成清晰光谱：

| 抽象层级（由高到低） | 核心组件与典型实例 | 控制粒度定位 |
| :--- | :--- | :--- |
| **Device Layer** | `Gemm Universal`、`Conv` 等设备级调度封装 | 最多预调优配方 |
| **CUTLASS Kernel Layer** | SM90 GEMM TMA Warp Specialized（Ping-pong / Cooperative）、SM100 GEMM TMA Warp Specialized、SM100 GEMM TMA（A 来自 TMEM）等 | 核函数级流水与调度 |
| **Collective Layer** | `Collective MMA SM90 TMA SS`、`Collective MMA SM100 TMA`、`Collective MMA SM100 ATMEM`、`Collective Epilogue TMA` 等 | CTA / Cluster 协作主循环 |
| **CuTe 层** | `Tiled Copy` & `Tiled MMA`、`Layout`、`Tensor` | 线程与数据布局统一抽象 |
| **CuTe Atoms 层** | `TMEM store`、`TMEM load`、`TMA`、`SM90 MMA`、`SM100 MMA` | 最强底层硬件指令控制 |

### 1.3 C++ 模板的工程痛点与 CUTLASS 4.0 Python DSL（Slides 4–8）

Slide 4 直指传统 C++ 模板元编程在深度学习系统中的四大痛点：
1. **C++ 模板使用不便**：编写编译期逻辑带来沉重的心智负担，模板报错信息往往“比长篇小说还长”。
2. **编译时间极其缓慢**：通用 C++ 前端对于 GPU 内核元编程过于笨重，严重阻碍快速迭代，也无法支持大规模 JIT（即时编译）与暴力自动调优（brute-force auto-tuning）。
3. **深度学习生态全面拥抱 Python**：开发者普遍反感手写 C++/Python 绑定代码；强依赖 `nvcc` 限制了部署灵活性。
4. **代码生成趋势**：大语言模型（LLM）在生成 Python 程序方面显著优于复杂 C++ 模板代码。

为此，Slides 5–8 正式引入了 **CUTLASS 4.0：Python 中的 Tensor Core 编程（CuTe DSL）**：
- **首发范围（Slide 6）**：CUTLASS 4.0 首个版本首先开放成熟的 **CuTe** 与 **CuTe Atoms** 底层张量编程模型，使开发者能够在 Python 中以完全控制权直接驱动 Tensor Core，核心原语与 C++ 保持一一对应：
  - `make_shape(Int<1>{}, Int<2>{}, x) -> (1, 2, x)`
  - `make_layout`、`make_identity_tensor`
  - `zipped_divide`、`local_tile`
  - `tiled_mma.get_slice`、`thr_mma.partition_A`、`thr_copy.partition_S`
- **性能与编译收益（Slide 7）**：在 $8192 \times 8192 \times 8192$ 规模的 GEMM 基准测试中，Python 版 CUTLASS 实现了与 C++ 版持平的**峰值算力性能（Peak Performance）**，同时将**编译时间缩短超过 $100\times$**。
- **快速上手示例（Slide 8）**：通过 `pip install nvidia-cutlass-dsl` 安装后即可直接运行原生 Python CUDA 内核：

```python
import cutlass
import cutlass.cute as cute

@cute.kernel
def kernel():
    tidx, _, _ = cutlass.arch.thread_idx()
    if tidx == 0:
        cute.print_("Hello world")

@cute.jit
def host():
    cutlass.cuda.initialize_cuda_context()
    kernel().launch(
        grid=(1, 1, 1),
        block=(32, 1, 1),
    )

host()
```

通过 `python3 hello_world.py` 即可完成 JIT 编译与 GPU 启动。

---

## 二、CuTe 核心哲学：表示（Representation）与代数（Algebra）（Slides 9–16）

### 2.1 一页看懂 CuTe（Slide 9）

CuTe 的全部设计可以浓缩为两大支柱：
- **CuTe Layout 是一种表示（Representation）**：
  - 表达远超行主序（row-major）与列主序（col-major）的复杂数据布局；
  - 支撑 `copy`、`gemm`、`reduce` 等高度泛型的张量算法；
  - 完整封装多维元数据（形状、步长、静态/动态属性）。
- **CuTe Layout 是一套代数（Algebra）**：
  - 通过代数运算将已有 Layout 组合成新 Layout；
  - 用统一数学机制实现通用的分块（tiling）与分区（partitioning）。

### 2.2 循环哲学与规范形式（Loop Philosophy: Canonical Form，Slides 11–12）

CuTe 将任意仿射索引循环（affine-indexed loop）归约为**基指针（Base Pointer）+ 规范零起点循环（Shape）+ 步长（Stride）**的标准形式。

**一维循环规范化（Slide 11）**：
原始循环包含 5 个参数（`start=2`, `end=50` 闭区间, `step=3`, `base-ptr=A`, 仿射变换 `7*i + 5`）：

```cpp
for (int i = 2; i <= 50; i += 3) {
    A[7*i + 5] = 0;
}
```

令 $i = 2 + 3i'$，由于 $(50 - 2)/3 + 1 = 17$，且 $7(2 + 3i') + 5 = 19 + 21i'$，可等价重写为仅需 3 个核心量（`Base-ptr = A+19`, `Size = 17`, `Stride = 21`）的规范形式：

```cpp
for (int i = 0; i < 17; ++i) {
    (A + 14 + 5)[3 * 7 * i] = 0;
}
```

**二维嵌套循环规范化（Slide 12）**：
原始二维循环（`j` 从 3 到 43 开区间步长 2；`i` 从 4 到 20 闭区间步长 5；仿射索引 `10*i - j + 1`）：

```cpp
for (int j = 3; j < 43; j += 2) {
    for (int i = 4; i <= 20; i += 5) {
        A[10*i - j + 1] = 0;
    }
}
```

令 $j = 3 + 2j'$（$j' \in [0, 20)$）、$i = 4 + 5i'$（$i' \in [0, 4)$），代入得 $10(4+5i') - (3+2j') + 1 = 38 + 50i' - 2j'$，归约后仅有 `Base-ptr = A+38`、`Shape = (4, 20)`、`Stride = (50, -2)`：

```cpp
for (int j = 0; j < 20; ++j) {
    for (int i = 0; i < 4; ++i) {
        (A + 4*10 - 3 + 1)[5*10*i - 2*j] = 0;
    }
}
```

可见，**任意规则仿射内存访问模式都可以无损抽象为 `(Pointer, Shape, Stride)`**，而步长甚至可以为负数或零。

### 2.3 Layout 的数学定义：从坐标到索引的函数（Slide 13）

**Layout** 是从逻辑坐标（Coordinate）到物理偏移索引（Index）的映射函数，其核心计算即坐标与步长的内积：

$$\text{idx} = \langle \text{coord}, \text{stride} \rangle = \text{inner\_product}(\text{coord}, \text{stride})$$

Slide 13 给出了四种基础布局的逻辑视图与物理存储对照（以元素 `a, b, c, d, e, f, g, h` 为例）：

| 布局类型 | Shape | Stride | 索引公式 | 物理线性存储序列 |
| :--- | :--- | :--- | :--- | :--- |
| **列主序（Column-major）** | `(2, 3)` | `(1, 2)` | $i \cdot 1 + j \cdot 2$ | `a d b e c f` |
| **行主序（Row-major）** | `(2, 3)` | `(3, 1)` | $i \cdot 3 + j \cdot 1$ | `a b c d e f` |
| **带填充列主序（Padded Col-major）** | `(2, 3)` | `(1, 4)` | $i \cdot 1 + j \cdot 4$ | `a d _ _ b e _ _ c f _ _` |
| **三维张量（3D Tensor）** | `(2, 2, 2)` | `(4, 1, 2)` | $i \cdot 4 + j \cdot 1 + k \cdot 2$ | `a b e f c d g h` |

对于上述三维张量，切片 `(_, _, 0)` 为 $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$，切片 `(_, _, 1)` 为 $\begin{bmatrix} e & f \\ g & h \end{bmatrix}$，在物理内存中按 `a b e f c d g h` 交错排布。

### 2.4 C++ 基础接口：动态维度、静态整数 `Int<N>` 与自定义步长（Slides 14–16）

**动态 Shape 与默认列主序（Slide 14）**：

```cpp
int n_rows = 22;
int n_cols = 19;
thrust::host_vector<float> storage(n_rows * n_cols);

Layout layout = make_layout(make_shape(n_rows, n_cols));
Tensor matrix = make_tensor(storage.data(), layout);

static_assert(rank(matrix) == 2);
for (int i = 0; i < size<0>(matrix); ++i) {
    for (int j = 0; j < size<1>(matrix); ++j) {
        matrix(i, j) = i * stride<0>(matrix) + j * stride<1>(matrix);
    }
}
```

核心概念说明：
- **`Tensor` 是视图（view），而非容器（container）**：它不管理内存生命周期，仅将底层指针/迭代器（Engine）与 `Layout` 绑定。
- **`rank`**：模态（mode）数量（即顶层维度数）。
- **`size`**：某一模态的长度（extent）。
- **`stride`**：某一模态中相邻元素之间的物理偏移量。
- `print(matrix)` 输出：`ptr[32b](0x559ecbf182b0) o (22,19):(_1,22)`（其中 `_1` 表示编译期静态常量 1，默认采用列主序 `LayoutLeft`）。

**混合编译期静态整数 `Int<N>`（Slide 15）**：

```cpp
auto n_rows = Int<22>{};   // 亦支持 cute::C<22>{} 或字面量 22_c
int  n_cols = 19;
thrust::host_vector<float> storage(n_rows * n_cols);

Layout layout = make_layout(make_shape(n_rows, n_cols));
Tensor matrix = make_tensor(storage.data(), layout);

static_assert(rank(matrix) == 2);
static_assert(size<0>(matrix) == 22); // 第 0 维长度在编译期完全已知
for (int i = 0; i < size<0>(matrix); ++i) {
    for (int j = 0; j < size<1>(matrix); ++j) {
        matrix(i, j) = i * stride<0>(matrix) + j * stride<1>(matrix);
    }
}
```

此时 `print(matrix)` 输出：`ptr[32b](0x559ecbf182b0) o (_22,19):(_1,_22)`。由于 `n_rows` 为静态类型 `Int<22>`，不仅 `size<0>` 是编译期常量，连列主序推导出的 `stride<1>` 也自动成为编译期静态常量 `_22`。

**自定义步长与主序标签（Slide 16）**：

```cpp
auto n_rows = Int<22>{};
int  n_cols = 19;
int  d_rows = 47;
auto d_cols = Int<2>{};
thrust::host_vector<float> storage(n_rows * d_rows + n_cols * d_cols);

Layout layout = make_layout(make_shape (n_rows, n_cols),
                            make_stride(d_rows, d_cols));
Tensor matrix = make_tensor(storage.data(), layout);

static_assert(rank(matrix) == 2);
static_assert(size<0>(matrix) == 22);
static_assert(stride<1>(matrix) == 2); // 注：原幻灯片此处笔误写作 stride<0>，实际 d_cols 对应第 1 维
```

- `print(matrix)` 输出：`ptr[32b](0x559ecbf182b0) o (_22,19):(47,_2)`。
- 常用预定义步长构造标签：`LayoutLeft{}` 表示列主序（默认），`LayoutRight{}` 表示行主序，`make_stride(...)` 用于完全自定义步长。

---

## 三、层次化布局（Hierarchical Layouts）与通用张量折叠（Slides 17–29）

### 3.1 通用张量折叠：为什么所有 GETT 都是 GEMM（Slides 17–18）

考虑前述物理存储为 `a b e f c d g h` 的 $2\times 2\times 2$ 张量，其布局为 `Shape: (2, 2, 2)`、`Stride: (4, 1, 2)`。
若将后两个模态折叠为列，可将其视作一个 $2\times 4$ 矩阵：

$$\begin{bmatrix} a & b & e & f \\ c & d & g & h \end{bmatrix}, \quad \text{Shape: }(2, 4), \quad \text{Stride: }(4, 1)$$

这一思想推广到任意高维张量缩并（GETT，General Tensor-Tensor Contraction）即为 **Slide 18 的核心定理**：**所有张量缩并都可以规约到一个规范形式——Batched-GEMM**。只需按指标归属将所有模态分组为 4 类多模态（multi-modes）：
- **$m$-modes（行模态）**：出现在 $C$ 与 $A$ 中，不出现在 $B$ 中（$C \land A \land \neg B$）；
- **$n$-modes（列模态）**：出现在 $C$ 与 $B$ 中，不出现在 $A$ 中（$C \land \neg A \land B$）；
- **$k$-modes（归约模态）**：出现在 $A$ 与 $B$ 中，不出现在 $C$ 中（$\neg C \land A \land B$）；
- **$p$-modes（批处理模态）**：同时出现在 $C$、$A$、$B$ 中（$C \land A \land B$）。

> 参考文献：Shi, Niranjan, Anandkumar, Cecka, *Tensor Contractions with Extended BLAS Kernels on CPU and GPU*, IEEE 2016；Cecka, *Low communication FMM-accelerated FFT on GPUs*, SuperComputing 2017。

### 3.2 为什么需要嵌套（层次化）布局？（Slides 19–23）

现在尝试将同一个 $2\times 2\times 2$ 张量（`Shape (2,2,2), Stride (4,1,2)`，物理存储 `a b e f c d g h`）折叠为一个 $4\times 2$ 矩阵：

$$\begin{bmatrix} a & b \\ c & d \\ e & f \\ g & h \end{bmatrix}$$

观察其第一列 `[a, c, e, g]` 在物理内存中的偏移序列：`[0, 4, 2, 6]`。它**不是等差数列**，因此任何平坦的二维步长 `Stride (?, 1)` 都无法表示这一映射（Slide 19）。

CuTe 的突破在于引入**嵌套（层次化）元组 `IntTuple` / `HTuple`**（Slides 20–21）：将第 0 维和第 2 维组合成一个层次化行模态，得到：

$$\text{Shape: } ((2, 2), 2), \qquad \text{Stride: } ((4, 2), 1)$$

- 逻辑上它依然是 **rank-2**（$4\times 2$ 矩阵），行坐标 $i \in \{0, 1, 2, 3\}$ 自动按列主序（colexicographical）展开为二维子坐标：
  $$0 \mapsto (0,0), \quad 1 \mapsto (1,0), \quad 2 \mapsto (0,1), \quad 3 \mapsto (1,1)$$
- 偏移量依然统一遵循 `idx = inner_product(coord, stride)`：
  - $i=0 \to 0\cdot 4 + 0\cdot 2 = 0$（`a`）
  - $i=1 \to 1\cdot 4 + 0\cdot 2 = 4$（`c`）
  - $i=2 \to 0\cdot 4 + 1\cdot 2 = 2$（`e`）
  - $i=3 \to 1\cdot 4 + 1\cdot 2 = 6$（`g`）

Slides 22–23 对比了同一物理数据的两种折叠视图：
- **$2\times 4$ 视图**：先嵌套为 `Shape (2, (2, 2)), Stride (4, (1, 2))`，由于内层 `(2, 2):(1, 2)` 连续且紧凑，可合并（coalesce）化简为平坦的 `(2, 4):(4, 1)`。
- **$4\times 2$ 视图**：嵌套为 `Shape ((2, 2), 2), Stride ((4, 2), 1)`，因内层步长 4 与 2 不连续，必须保留层次化结构，但对外仍暴露统一的 $4\times 2$ 逻辑矩阵接口。

### 3.3 形式化类型、概念与布局代数总览（Slide 24）

Slide 24 完整定义了 CuTe 的核心概念体系：

- **`Shape`**：满足 `HTuple<Int>` 概念（即单个整数 `Int`，或由 `HTuple<Int>` 递归构成的元组），如 `N`、`(N, M)`、`(N, M, P)`、`((N0, N1), M)`、`((N0, N1), (M0, (M10, M11, M12)))`。
- **`Stride`**：满足 `HTuple<D>` 概念，与 `Shape` **同构（congruent）**（具有相同的嵌套树形结构），其中 `D` 为任意支持与整数做内积的类型（通常为整数，亦可为缩放步长或特殊基元）。
- **`Layout<Shape, Stride>`**：从 `Shape` 定义域内的逻辑坐标到 `D` 的数学映射函数。
- **`Tensor<Ptr, Layout>`**：`Layout` 与底层存储引擎（Engine / Iterator）的复合。底层存储可以是 `T[]`、`T*`、`smem_ptr<T>`、`gmem_ptr<T>`、`counting_iterator`、`transform_iterator` 等任意随机访问迭代器。
- **布局代数核心算子（Algebra of Layouts）**：
  - `concatenation(Layouts...) -> Layout`
  - `composition(LayoutA, LayoutB) -> Layout`
  - `right_inverse(Layout) -> Layout`
  - `left_inverse(Layout) -> Layout`
  - `complement(Layout, Shape) -> Layout`
  - `logical_product(LayoutA, LayoutB) -> Layout`
  - `logical_divide(LayoutA, LayoutB) -> Layout`

### 3.4 四级坐标映射机制：`Shape` 管坐标，`Stride` 管索引（Slide 25）

以 `Shape: (4, (2, 2))`、`Stride: (2, (1, 8))` 为例，Slide 25 揭示了 CuTe 映射的四层流水线：

1. **逻辑 1-D 坐标 `A(I)`**（$I \in [0, 15]$，按列主序排布为 $4\times 4$ 网格：第 0 列 `0..3`，第 1 列 `4..7`，第 2 列 `8..11`，第 3 列 `12..15`）；
2. **逻辑 $n$-D 坐标 `A(i, j)`**（$i \in [0, 3], j \in [0, 3]$，通过 `idx2crd` 与 1-D 双向转换）；
3. **逻辑 $h$-D 层次化坐标 `A(i, (j0, j1))`**（与 `Shape` 完全同构，其中 $j = j_0 + 2 j_1$）；
4. **物理存储索引 `A[k]`**（$k = i\cdot 2 + j_0\cdot 1 + j_1\cdot 8$）：

| $i \backslash j$ | $0 \leftrightarrow (0,0)$ | $1 \leftrightarrow (1,0)$ | $2 \leftrightarrow (0,1)$ | $3 \leftrightarrow (1,1)$ |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 1 | 8 | 9 |
| **1** | 2 | 3 | 10 | 11 |
| **2** | 4 | 5 | 12 | 13 |
| **3** | 6 | 7 | 14 | 15 |

核心原则：**`Shape` 定义所有逻辑坐标之间的双射变换（`idx2crd` / `crd2idx`），`Stride` 定义从层次化坐标到物理存储索引的映射**。

### 3.5 典型层次化布局实例：多模态与 Morton 曲线（Slides 26–28）

**例 1：简单多模态布局（Slide 27）**：

```cpp
Layout layout = make_layout(make_shape (8, make_shape (2,  2)),
                            make_stride(2, make_stride(1, 16)));
Tensor A = make_tensor(counting_iterator{}, layout);
```

该 $8\times 4$ 张量映射表为：
- 逻辑 1D/2D/hD 坐标等价访问：`A(17) = A(1, 2) = A(1, (0, 1)) = 1*2 + 0*1 + 1*16 = 18`。
- 沿逻辑子边界切片（`_` 为全选通配符）：
  - `A(3, _) = [6, 7, 22, 23]`（第 3 行全部 4 个元素）；
  - `A(5, (_, 1)) = [26, 27]`（第 5 行、内层第 1 个 $2$-元素子块）。

**例 2：递归构造的 8×8 Morton（Z-order）空间填充曲线（Slide 28）**：

```cpp
Layout morton1 = make_layout(Shape<_2, _2>{}, Stride<_1, _2>{});
Layout morton2 = blocked_product(morton1, morton1);
Layout morton3 = blocked_product(morton1, morton2);
Tensor A = make_tensor(counting_iterator{}, morton3);
```

生成的布局为 `Shape: ((2, (2, 2)), (2, (2, 2)))`、`Stride: ((1, (4, 16)), (2, (8, 32)))`：

| $i \backslash j$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 2 | 8 | 10 | 32 | 34 | 40 | 42 |
| **1** | 1 | 3 | 9 | 11 | 33 | 35 | 41 | 43 |
| **2** | 4 | 6 | 12 | 14 | 36 | 38 | 44 | 46 |
| **3** | 5 | 7 | 13 | 15 | 37 | 39 | 45 | 47 |
| **4** | 16 | 18 | 24 | 26 | 48 | 50 | 56 | 58 |
| **5** | 17 | 19 | 25 | 27 | 49 | 51 | 57 | 59 |
| **6** | 20 | 22 | 28 | 30 | 52 | 54 | 60 | 62 |
| **7** | 21 | 23 | 29 | 31 | 53 | 55 | 61 | 63 |

> 注：Slide 28 原图第 3 行前两列手填笔误为 `6, 8`，按公式 $i=3=(1,(1,0))$ 精确计算为 $1\cdot 1 + 1\cdot 4 = 5$ 与 $5+2 = 7$，上表已修正。

其多级坐标与子块切片示例：
- `A(37) = A(5, 4) = A((1, 2), (0, 2)) = A((1, (0, 1)), (0, (0, 1))) = 49`；
- 列切片：`A(_, 2) = [8; 9; 12; 13; 24; 25; 28; 29]`；
- 层次化 $2\times 2$ 子块切片：`A((_, 1), (_, 2)) = [[36, 38], [37, 39]]`。

### 3.6 布局兼容性：形状的偏序集（Poset of Shapes，Slide 29）

所有总大小相同（例如大小为 `36`）的层次化 Shape 构成一个**偏序集（Poset）**，按模态细化关系分层展开：
- 顶层：`36`
- 平坦分解：`(36)`, `(1, 36)`, `(2, 18)`, `(3, 12)`, `(4, 9)`, `(6, 6)`, `(9, 4)`, `(3, 4, 3)`, `(3, 3, 4)`, `(2, 6, 3)`, `(3, 2, 3, 2)`, `(2, 2, 3, 3)`, ...
- 二级嵌套：`((1, 6), 6)`, `((2, 3), 6)`, `((3, 2), 6)`, `((3, 2), (6))`, `(6, (6, 1))`, `(6, (2, 3))`, ...
- 三级及更深嵌套：`((2, 3), (2, 3))`, `((3, 2), (2, 3))`, `((2, (3, 1, 1)), (2, 3))`, `((2, 3), ((1, 2, 1), 3))`, ...

若 Shape $A$ 可通过进一步细分模态得到 Shape $B$，则称 $A$ 与 $B$ 兼容（compatible）：**$A$ 的任意合法坐标均可无缝作为 $B$ 的坐标使用**。

---

## 四、为何需要 CuTe？从 CUTLASS 2.x 迭代器到 3.x 统一布局（Slides 30–32）

### 4.1 终结命名布局与定制迭代器的组合爆炸（Slide 30）

在 **CUTLASS 2.x** 中，每一种内存排布与硬件操作数格式都必须编写独立的命名类与专用迭代器，导致严重的类膨胀：
`RowMajor`、`ColMajor`、`RowMajorInterleaved`、`ColumnMajorInterleaved`、`PitchLinear`、`TensorNCHW`、`VoltaTensorOpMultiplicandCongruous`、`ColumnMajorVoltaTensorOpMultiplicandCongruous`、`RowMajorVoltaTensorOpMultiplicandCongruous`、`VoltaTensorOpMultiplicandBCongruous`、`VoltaTensorOpMultiplicandCrosswise` 等不胜枚举。

**CuTe + CUTLASS 3.x** 用单一词汇类型 **`Layout<Shape, Stride>`** 彻底取代了全部定制迭代器：
- 一份统一实现与词汇类型涵盖全部布局；
- 通过形式化代数（`concatenation`、`composition`、`complement`、`right_inverse`、`left_inverse`、`product`、`divide`）自由组合与变换；
- **线程排布与数据排布使用完全相同的 `Layout` 抽象**。

### 4.2 复杂索引与无 Bank 冲突 Swizzle 布局（Slides 31–32）

在 CUTLASS 2.x 中，线程/数据布局隐式硬编码在迭代器内部，复杂索引极难维护且无法组合。而在 CuTe 中，即便是最复杂的共享内存 XOR Swizzle 布局（用于消除共享内存 Bank Conflict 并适配 Tensor Core 宽指令加载），也只需 5 行可组合代数代码：

```cpp
auto swizzle_atom = composition(
    Swizzle<3, 3, 3>{},
    Layout<Shape <Shape <_2,  _4,  _2>, Shape <_8,  _2>>,
           Stride<Stride<_8, _64, _32>, Stride<_1, _16>>>{});

auto swizzle_layout = tile_to_shape(swizzle_atom, Shape<_128, _64>{});
print_latex(swizzle_atom);
```

借助 `print_latex(...)`，开发者还能一键生成 LaTeX/TikZ 矢量可视化图表以直观验证任意复杂布局的映射关系。

---

## 五、泛型张量算法：`copy` 与 `gemm`（Slides 33–40）

### 5.1 Tile 的通用性与 Rank-1 `cute::copy`（Slides 34–38）

将一个 $M\times N$ 张量划分为 $4\times 8$ 子张量（Tile）有无数种物理排布方式：例如紧凑块 `<4:1, 8:1>`、行方向交错 `<(2,2):(1,4), 8:1>`、行列双向跨步 `<(2,2):(1,4), 8:2>` 或 `<4:2, 8:2>`。然而在 CuTe 中，所有情况只需**唯一一个拷贝接口**：`cute::copy(src_4x8_tensor, dst_4x8_tensor);`。

其最基础实现令人惊讶地简洁——无论输入张量是多少维，**拷贝本质上都是 Rank-1 算法**：

```cpp
template <class SrcEngine, class SrcLayout,
          class DstEngine, class DstLayout>
CUTE_HOST_DEVICE void
copy(Tensor<SrcEngine, SrcLayout> const& src,
     Tensor<DstEngine, DstLayout>      & dst)
{
    for (int i = 0; i < size(dst); ++i) {
        dst(i) = src(i);
    }
}
```

对于编译期静态形状（GPU 内核中寄存器 `rmem`、共享内存 `smem`、张量内存 `tmem` 及全局内存 `gmem` 的 Tile 均满足此条件），该实现达到硬件最优：
1. 编译器完全展开循环（Loop unrolled）；
2. 1D 到层次化坐标的转换在编译期静态计算完成；
3. 与步长的内积物理偏移常在编译期直接折叠为立即数偏移。

仅凭这 3 行 `copy` 代码，配合不同源/目的 Layout 即可统一表达 7 类经典数据搬运模式（Slide 38）：

| 应用模式 | Source Layout | Destination Layout | 说明 |
| :--- | :--- | :--- | :--- |
| **1D Arrays** | `8:1` | `8:1` | 连续一维拷贝 |
| **ND Arrays** | `(8,2,3):(1,8,16)` | `(8,2,3):(1,8,16)` | 任意高维张量拷贝 |
| **GATHER** | `(2,2,2):(42,1,128)` | `8:1` | 非连续步长聚集至紧凑内存 |
| **SCATTER** | `8:1` | `(2,2,2):(42,1,128)` | 紧凑内存分散写入非连续位置 |
| **BROADCAST** | `8:0` | `8:1` | 步长为 0 实现单元素广播 |
| **CONSTANT** | `8:0` | `8:0` | 常数标量赋值 |
| **TRANSPOSE** | `(8,3):(1,8)` | `(8,3):(3,1)` | 列主序到行主序原位语义转置 |

### 5.2 Rank-3 泛型 `cute::gemm`（Slides 39–40）

同理，最基础的矩阵乘法是一个 Rank-3 算法（约定 $A:(M,K)$、$B:(N,K)$、$C:(M,N)$）：

```cpp
template <class AEngine, class ALayout,
          class BEngine, class BLayout,
          class CEngine, class CLayout>
CUTE_HOST_DEVICE constexpr void
gemm(Tensor<AEngine, ALayout> const& A, // (M, K)
     Tensor<BEngine, BLayout> const& B, // (N, K)
     Tensor<CEngine, CLayout>      & C) // (M, N)
{
    for (int k = 0; k < size<1>(A); ++k) {
        for (int m = 0; m < size<0>(A); ++m) {
            for (int n = 0; n < size<0>(B); ++n) {
                C(m, n) += A(m, k) * B(n, k);
            }
        }
    }
}
```

仅通过替换张量的 Layout，同一份 `gemm` 代码可以零修改覆盖以下全部算子家族（Slide 40）：

| 应用场景 | A Layout | B Layout | C Layout |
| :--- | :--- | :--- | :--- |
| **NT / TN / NN / TT GEMM** | `(M,K):(1,lda)` 等组合 | `(N,K):(1,ldb)` 等组合 | `(M,N):(1,ldc)` |
| **NTT GEMM（行主序 C）** | `(M,K):(1,lda)` | `(N,K):(1,ldb)` | `(M,N):(ldc,1)` |
| **BLIS 通用步长 GEMM** | `(M,K):(dma,dka)` | `(N,K):(dnb,dkb)` | `(M,N):(dmc,dnc)` |
| **GETT（多 M 模态）** | `((M1,M2),K)` | `(N,K)` | `((M1,M2),N)` |
| **GETT（多 K 模态）** | `(M,(K1,K2))` | `(N,(K1,K2))` | `(M,N)` |
| **3D 卷积（CONV）** | `(K,(C,T,R,S))` | `((N,Z,P,Q),(C,T,R,S))` | `(K,(N,Z,P,Q))` |

---

## 六、布局复合 `cute::composition` 与 TV-Layout 分区原理（Slides 41–58）

### 6.1 布局复合的代数公理（Slides 42–44）

将任意 `Layout` 视为定义在逻辑 1-D 坐标整数域上的函数 $A: \mathbb{Z}_M \to \mathbb{Z}$（Slides 42–43）。**布局复合（Composition）**构造一个新布局 $R = A \circ B = \text{composition}(A, B)$，满足函数复合语义：

$$R(c) = (A \circ B)(c) = A(B(c))$$

Slide 44 指出复合算子满足的核心代数性质：
- **兼容性（Compatibility）**：结果布局 $R$ 与 $B$ 兼容，$B$ 的所有合法逻辑坐标均可直接作为 $R$ 的坐标；
- **左右单位元（Left and Right Identities）**：存在单位布局 $I$ 使 $I \circ A = A \circ I = A$；
- **结合律（Associativity）**：$(A \circ B) \circ C = A \circ (B \circ C)$；
- **左分配律（Left Distributivity）**：当 $B$ 为满射（surjective）时满足左分配律。

### 6.2 复合的威力：构造线程-数据分区（TV-Layout，Slides 45–55）

Slides 45–55 通过一个 $4\times 6$（共 24 元素）的数据数组，分步演示了如何用纯布局代数描述“哪些线程持有哪几个元素”：

1. **单线程持有的值布局（Values）**：每个线程持有 6 个逻辑元素，排布为 `Shape ((2, 3))`、`Stride ((1, 4))`，即线程 0 持有的 1D 坐标集合为 `{0, 1, 4, 5, 8, 9}`（Slide 47）。
2. **线程间的偏移布局（Threads）**：共有 4 个线程，其起始偏移排布为 `Shape ((2, 2))`、`Stride ((2, 12))`，四个线程的起始位置分别为 `0, 2, 12, 14`（Slides 48–50）：
   - 线程 0：`0, 1, 4, 5, 8, 9`
   - 线程 1：`2, 3, 6, 7, 10, 11`
   - 线程 2：`12, 13, 16, 17, 20, 21`
   - 线程 3：`14, 15, 18, 19, 22, 23`
3. **合并为统一的 TV-Layout（Thread-Value Layout）**：将其拼合为一个从 `(thread_idx, value_idx)` 映射到数组 1D 逻辑坐标的双模态布局：
   $$\text{thr\_val} = \big((2, 2), (2, 3)\big) : \big((2, 12), (1, 4)\big)$$
4. **分区只需两行代码（Slides 54–55）**：

```cpp
Tensor input     = make_tensor(...);                 // 任意底层物理布局的数据张量
Tensor tv_input  = composition(input, thr_val);      // (Thr, Val) -> 物理数据地址
Tensor thr_input = tv_input(tid, _);                 // 切出当前线程 tid 专属的 6 个元素视图
```

Slide 55 给出了贯穿整个 CuTe 的核心箴言（Moral of the story）：

> **给定任意数据布局，分区（Partitioning）的数学本质就是“函数复合（Functional Composition）”紧接“切片（Slicing）”。**

### 6.3 线程-值布局与其右逆（Slides 56–58）

Slides 56–58 进一步展示了 $4\times 8$ 数据张量与 $8\times 4$（8 线程、每线程 4 值）TV-Layout 的双向映射：
- **正向 TV-Layout**（`8×4 thr-val -> 4×8 1D coord`）：
  $$\text{Shape: } ((2, 4), (2, 2)), \quad \text{Stride: } ((8, 1), (4, 16))$$
  与任意 $4\times 8$ 数据张量做复合，即得到 `8×4 thr-val -> 4×8 data` 的直接寻址张量。
- **逆向映射（`right_inverse`）**（`4×8 2D coord -> thr-val idx`）：
  $$\text{Shape: } (4, (2, 2, 2)), \quad \text{Stride: } (2, (8, 1, 16))$$
  给定逻辑矩阵中的任意位置 $(r, c)$，逆布局直接告诉你该元素归属哪一个线程的哪一个寄存器槽位（`thr + 8 * val`）。人类通常习惯用逆布局（`MNK -> (thr, val)`）绘制二维矩阵归属图，而 CuTe 内部以正向布局（`(thr, val) -> MNK`）驱动 `composition` 复合分区。

---

## 七、跨代硬件 MMA Atoms、`TiledMMA` 与 `ThrMMA`（Slides 59–69）

### 7.1 标量与 SIMD 级 MMA Atom（Slides 59–60）

- **通用标量 FMA（Slide 59）**：`UniversalFMA<double>`，单线程处理 $1\times 1\times 1$ 乘加。Slide 59 再次强调：CuTe 的 `ALayout/BLayout/CLayout` 均从 `(thr, val)` 映射到 `MNK` 逻辑坐标，可视化时通常观察其 `inverse(): MNK -> (thr, val)`。
- **Pascal SM61 打包 INT8 点积指令 `SM61_DP4A`（Slide 60）**：明确区分了**硬件架构寄存器接口（`uint32_t[1]`）**与**逻辑元素类型（4 个 `int8_t`）**：

```cpp
struct SM61_DP4A
{
    using DRegisters = int32_t[1];
    using ARegisters = uint32_t[1];
    using BRegisters = uint32_t[1];
    using CRegisters = int32_t[1];

    // Arch register view
    CUTE_HOST_DEVICE static void
    fma(int32_t       & d,
        uint32_t const& a,
        uint32_t const& b,
        int32_t  const& c)
    {
        asm volatile("dp4a.s32.s32 %0, %1, %2, %3;"
                     : "=r"(d)
                     : "r"(a), "r"(b), "r"(c));
    }
};

template <>
struct MMA_Traits<SM61_DP4A>
{
    using ElementDVal = int32_t;
    using ElementAVal = int8_t;
    using ElementBVal = int8_t;
    using ElementCVal = int32_t;

    using ThrID   = Layout<Shape<_1>>;
    using ALayout = Layout<Shape<_1, _4>>;
    using BLayout = Layout<Shape<_1, _4>>;
    using CLayout = Layout<Shape<_1, _1>>;
};
```

### 7.2 跨四代 Tensor Core 的 `MMA_Traits` 全景（Slides 61–64）

CuTe 将 Volta、Turing/Ampere 直到 Hopper WGMMA 的奇异寄存器分布全部统一编码为极简的 `MMA_Traits` 元数据：

**1. Volta FP16 $8\times 8\times 4$ MMA（Slide 61：`SM70_8x8x4_F32F16F16F32_NT`）**：
Volta HMMA 以 8 线程（Quadpair，跨 Warp 步长 16）协作完成一个 $8\times 8\times 4$ 矩阵乘：

```cpp
template <>
struct MMA_Traits<SM70_8x8x4_F32F16F16F32_NT>
{
    using ElementDVal = float;
    using ElementAVal = half_t;
    using ElementBVal = half_t;
    using ElementCVal = float;

    using Shape_MNK = Shape<_8, _8, _4>;
    using ThrID     = Layout<Shape <_4,  _2>,
                             Stride<_1, _16>>;
    // (T8, V4) -> (M8, K4)
    using ALayout   = Layout<Shape <Shape <_4, _2>, _4>,
                             Stride<Stride<_8, _4>, _1>>;
    // (T8, V4) -> (N8, K4)   (注：原幻灯片此处印刷笔误重复写作 ALayout)
    using BLayout   = Layout<Shape <Shape <_4, _2>, _4>,
                             Stride<Stride<_8, _4>, _1>>;
    // (T8, V8) -> (M8, N8)
    using CLayout   = Layout<Shape <Shape <_2,  _2, _2>, Shape <_2, _2,  _2>>,
                             Stride<Stride<_1, _16, _4>, Stride<_8, _2, _32>>>;
};
```

**2. Ampere FP64 $8\times 8\times 4$ MMA（Slide 62：`SM80_8x8x4_F64F64F64F64_TN`）**：
Warp 级 32 线程协作，每线程持有 1 个 A 元素、1 个 B 元素与 2 个 C 元素：

```cpp
template <>
struct MMA_Traits<SM80_8x8x4_F64F64F64F64_TN>
{
    using ElementDVal = double;
    using ElementAVal = double;
    using ElementBVal = double;
    using ElementCVal = double;

    using Shape_MNK = Shape<_8, _8, _4>;
    using ThrID     = Layout<_32>;
    // (T32, V1) -> (M8, K4)
    using ALayout   = Layout<Shape <Shape <_4, _8>, _1>,
                             Stride<Stride<_8, _1>, _0>>;
    // (T32, V1) -> (N8, K4)
    using BLayout   = Layout<Shape <Shape <_4, _8>, _1>,
                             Stride<Stride<_8, _1>, _0>>;
    // (T32, V2) -> (M8, N8)
    using CLayout   = Layout<Shape <Shape < _4, _8>, _2>,
                             Stride<Stride<_16, _1>, _8>>;
};
```

**3. Turing/Ampere FP16 $16\times 8\times 8$ MMA（Slide 63：`SM80_16x8x8_F32F16F16F32_TN`）**：
Warp 级 32 线程完成 $16\times 8\times 8$ 乘加，每线程持有 `(T32, V4) -> (M16, K8)` 的 A、`(T32, V2) -> (N8, K8)` 的 B 与 `(T32, V4) -> (M16, N8)` 的 C（注：Slide 63 幻灯片正文中模板体复制了上页 FP64 布局代码，而注释标明了真实逻辑维度；在 CUTLASS 源码中 `ALayout` 为 `((_4,_8),(_2,_2)):((_32,_1),(_16,_8))`，`BLayout` 为 `((_4,_8),_2):((_16,_1),_8)`，`CLayout` 为 `((_4,_8),(_2,_2)):((_32,_1),(_16,_8))`）。

**4. Hopper FP16 Warpgroup MMA（Slide 64：`SM90_64x16x16_F32F16F16_SS`）**：
Hopper WGMMA 将协作粒度提升至 **128 线程（Warpgroup = 4 Warps）**，且 `SS` 模式表示操作数 A 与 B 直接从 **Shared Memory 描述符（`GMMA::smem_desc`）** 馈入，无需先加载进寄存器，仅累加器 C 驻留在 128 个线程的寄存器文件中：

```cpp
template <GMMA::Major tnspA, GMMA::Major tnspB>
struct MMA_Traits<SM90_64x16x16_F32F16F16_SS<tnspA, tnspB>>
{
    using ElementDVal = float;
    using ElementAVal = half_t;
    using ElementBVal = half_t;
    using ElementCVal = float;

    using ElementAFrg = GMMA::smem_desc<tnspA>;
    using ElementBFrg = GMMA::smem_desc<tnspB>;

    using Shape_MNK = Shape<_64, _16, _16>;
    using ThrID     = Layout<_128>;
    using ALayout   = GMMA::ABLayout<64, 16>;
    using BLayout   = GMMA::ABLayout<16, 16>;
    using CLayout   = Layout<Shape <Shape <  _4, _8,  _4>, Shape < _2, _2,   _2>>,
                             Stride<Stride<_128, _1, _16>, Stride<_64, _8, _512>>>;
};
```

> Slide 64 特别注明：工程实践中不会选用如此小的 $N=16$ 指令形状，而是应选取与分块形状匹配的较大 $N$（例如 $N=128$）以最大化共享内存复用率与指令吞吐。

### 7.3 四层 MMA 抽象栈：`MMA_Op → MMA_Traits → MMA_Atom → TiledMMA → ThrMMA`（Slides 65–69）

CuTe 将底层 PTX 矩阵指令逐层封装为 4 个清晰层次：

1. **`MMA_Op`**：原始内联 PTX 指令封装；
2. **`MMA_Traits`**：该 PTX 指令的元数据（数据类型、`Shape_MNK`、`ThrID`、`ALayout/BLayout/CLayout`）；
3. **`MMA_Atom`（Slide 65）**：提供类型检查调用接口与单指令级寄存器片段（Fragment）生成：
   ```cpp
   MMA_Atom mma = MMA_Atom<SM90_16x8x4_F64F64F64F64_TN>{};
   print_latex(mma);
   ```
4. **`TiledMMA`（Slides 66–67）**：通过 `Layout of MMA_Atoms` 将单个原子在多 Warp / 多值维度上平铺放大，并支持可选的置换布局（Permutation Tile）来优化寄存器或共享内存排布：
   ```cpp
   // 在 M、N 方向以 2x2 个 Warp 复制平铺 MMA_Atom
   TiledMMA mma = make_tiled_mma(SM90_16x8x4_F64F64F64F64_TN{},
                                 Layout<Shape<_2, _2>>{});

   // 进一步在 M 方向施加置换布局 Tile<Layout<_8, _2>>{}（重排线程覆盖的行顺序）
   TiledMMA mma_perm = make_tiled_mma(SM90_16x8x4_F64F64F64F64_TN{},
                                      Layout<Shape<_2, _2>>{},
                                      Tile<Layout<_8, _2>>{});
   ```
5. **`ThrMMA` 与完整内核循环（Slides 68–69）**：通过 `mma.get_slice(threadIdx.x)` 获取当前线程的视角，一次性完成分区（`partition_A/B/C`）、寄存器片段分配（`make_fragment_A/B/C`）、拷贝与 MMA 主循环：

```cpp
Tensor sA = make_tensor(ptrA, Shape<_64, _16>{}); // (64, 16)
Tensor sB = make_tensor(ptrB, Shape<_32, _16>{}); // (32, 16)
Tensor gC = make_tensor(ptrC, Shape<_64, _32>{}); // (64, 32)

ThrMMA thr_mma = mma.get_slice(threadIdx.x);

// 1. 按当前线程切分视图：(MMA_Val, MMA_M, MMA_K/N)
Tensor tCsA = thr_mma.partition_A(sA);            // (2, M', K')
Tensor tCsB = thr_mma.partition_B(sB);            // (1, N', K')
Tensor tCgC = thr_mma.partition_C(gC);            // (4, M', N')

// 2. 在寄存器文件中分配与指令格式完全匹配的 Fragment
Tensor tCrA = thr_mma.make_fragment_A(tCsA);      // (2, M', K')
Tensor tCrB = thr_mma.make_fragment_B(tCsB);      // (1, N', K')
Tensor tCrC = thr_mma.make_fragment_C(tCgC);      // (4, M', N')

// 3. Shared -> Register 拷贝并清零累加器
copy(tCsA, tCrA);
copy(tCsB, tCrB); // 注：Slide 69 原文此处笔误写作 rCrB
clear(tCrC);

// 4. 逐子块发射硬件 MMA 指令（亦可直接简写为 cute::gemm(mma, tCrA, tCrB, tCrC)）
for (int m = 0; m < size<1>(tCrC); ++m) {
    for (int n = 0; n < size<2>(tCrC); ++n) {
        for (int k = 0; k < size<2>(tCrA); ++k) {
            mma.call(tCrA(_, m, k), tCrB(_, n, k), tCrC(_, m, n));
        }
    }
}

// 5. Register -> Global 写回结果
copy(tCrC, tCgC);
```

---

## 八、配套完整体系：分块原语、`Copy_Atom` / `TiledCopy` 与端到端 CuTe GEMM

> 注：Slide 3 与 Slide 6 列出了完整的 CuTe 生产级原语栈（`zipped_divide`、`local_tile`、`TiledCopy`、`thr_copy.partition_S` 等），下面将其与 Slides 68–69 的 `ThrMMA` 衔接，给出完整的端到端 CuTe GEMM 参考骨架，以便读者直接落地 CUTLASS 3.x / 4.0 内核。

### 8.1 核心分块与划分算子（Tiling & Partitioning API）

| 原语 | 底层代数构造 | 输出张量模态结构 | 典型用途 |
| :--- | :--- | :--- | :--- |
| `logical_divide(A, Tiler)` | $A \circ (T, T^\perp)$ | `(Tile, Rest)`（逐模态保留） | 基础分块划分 |
| `zipped_divide(A, Tiler)` | `logical_divide` 后将 Tile 与 Rest 各自打包 | `((Tile_M, Tile_N), (Rest_M, Rest_N))` | 将全部块内维度集中到 mode-0，全部块间索引集中到 mode-1 |
| `tiled_divide(A, Tiler)` | 类似 `zipped_divide`，但展开 Rest 模态 | `((Tile_M, Tile_N), Rest_M, Rest_N)` | 便于按 `(blockIdx.x, blockIdx.y)` 直接索引 |
| `local_tile(A, Tiler, Coord)` | `zipped_divide(A, Tiler)(_, Coord)` | `(bM, bN, ...)` | 切出当前 CTA 负责的全局内存分块（如 `gA`, `gB`, `gC`） |
| `local_partition(A, Layout, tid)` | 将线程布局映射到张量并按 `tid` 切片 | 当前线程所持元素视图 | 简单的逐线程静态分区 |

### 8.2 `Copy_Atom` 与 `TiledCopy`：与 `TiledMMA` 完全对称的搬运抽象

正如 `MMA_Atom` 封装一条矩阵乘指令（如 `mma.sync`），**`Copy_Atom`** 封装一条硬件搬运指令（例如 `SM80_CP_ASYNC_CACHEALWAYS<uint128_t>`、`SM75_U32x4_LDSM_N` 或 Hopper `SM90_TMA_LOAD`），并用 `Copy_Traits` 描述其单次指令的源/目的 TV-Layout。通过 **`make_tiled_copy`**，可以将单条指令在线程布局 `ThrLayout` 与每线程向量值布局 `ValLayout` 上平铺，构成 CTA 级协作搬运引擎：

```cpp
// 构造 CTA 级 128-bit 异步全局->共享内存拷贝引擎：32x4 线程阵列，每线程 8 个 half（128 bit）
TiledCopy copyA = make_tiled_copy(
    Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, half_t>{},
    Layout<Shape<_32, _4>>{},          // Thr layout: 128 线程
    Layout<Shape< _8, _1>>{}           // Val layout: 每线程沿 M 连续搬运 8 个 half
);

ThrCopy thr_copy_a = copyA.get_slice(threadIdx.x);
Tensor tAgA = thr_copy_a.partition_S(gA); // (CPY, CPY_M, CPY_K, k_tiles) 源视角
Tensor tAsA = thr_copy_a.partition_D(sA); // (CPY, CPY_M, CPY_K)          目的视角
```

### 8.3 端到端 CuTe GEMM 四阶段主循环骨架

将全局分块（`local_tile`）、协作加载（`TiledCopy`）、寄存器矩阵乘（`TiledMMA`）与结果写回串联，即得到完整的硬件无关 CuTe GEMM 核函数骨架：

```cpp
// 阶段 1：CTA 级全局内存分块（Global Memory -> CTA Tile）
Tensor mA = make_tensor(make_gmem_ptr(A_ptr), make_shape(M, K), make_stride(dA, _1{}));
Tensor mB = make_tensor(make_gmem_ptr(B_ptr), make_shape(N, K), make_stride(dB, _1{}));
Tensor mC = make_tensor(make_gmem_ptr(C_ptr), make_shape(M, N), make_stride(dC, _1{}));

auto cta_tiler = make_shape(Int<128>{}, Int<128>{}, Int<32>{}); // (bM, bN, bK)
auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);
Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1,  X, _1>{}); // (bM, bK, k_tiles)
Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step< X, _1, _1>{}); // (bN, bK, k_tiles)
Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1, _1,  X>{}); // (bM, bN)

// 阶段 2：声明带 Swizzle 的共享内存张量并构造 TiledCopy 分区
Tensor sA = make_tensor(make_smem_ptr(smemA), sA_swizzle_layout);
Tensor sB = make_tensor(make_smem_ptr(smemB), sB_swizzle_layout);

ThrCopy thr_copy_a = copyA.get_slice(threadIdx.x);
ThrCopy thr_copy_b = copyB.get_slice(threadIdx.x);
Tensor tAgA = thr_copy_a.partition_S(gA);  // (CPY, CPY_M, CPY_K, k_tiles)
Tensor tAsA = thr_copy_a.partition_D(sA);  // (CPY, CPY_M, CPY_K)
Tensor tBgB = thr_copy_b.partition_S(gB);  // (CPY, CPY_N, CPY_K, k_tiles)
Tensor tBsB = thr_copy_b.partition_D(sB);  // (CPY, CPY_N, CPY_K)

// 阶段 3：构造 TiledMMA 线程分区与寄存器 Fragment
ThrMMA thr_mma = tiled_mma.get_slice(threadIdx.x);
Tensor tCsA = thr_mma.partition_A(sA);     // (MMA, MMA_M, MMA_K)
Tensor tCsB = thr_mma.partition_B(sB);     // (MMA, MMA_N, MMA_K)
Tensor tCgC = thr_mma.partition_C(gC);     // (MMA, MMA_M, MMA_N)

Tensor tCrA = thr_mma.make_fragment_A(tCsA);
Tensor tCrB = thr_mma.make_fragment_B(tCsB);
Tensor tCrC = thr_mma.make_fragment_C(tCgC);
clear(tCrC);

// 主循环：沿 K 维度迭代（实际工程常配合多级流水线 cp_async_fence/wait）
for (int k_tile = 0; k_tile < size<3>(tAgA); ++k_tile) {
    copy(copyA, tAgA(_, _, _, k_tile), tAsA);
    copy(copyB, tBgB(_, _, _, k_tile), tBsB);
    cp_async_fence();
    cp_async_wait<0>();
    __syncthreads();

    // Shared -> Register + Tensor Core MMA
    copy(tCsA, tCrA); // 或使用 ldmatrix 的 TiledCopy 进行向量化 SMEM->RMEM 加载
    copy(tCsB, tCrB);
    gemm(tiled_mma, tCrA, tCrB, tCrC);
    __syncthreads();
}

// 阶段 4：Epilogue（Register -> Global 写回）
copy(tCrC, tCgC);
```

通过 CuTe 的布局代数与 TV-Layout 统一体系，开发者彻底摆脱了手写多层嵌套索引与硬编码 Warp/Lane 掩码的泥潭：无论是从 Ampere `cp.async + mma.sync` 迁移至 Hopper `TMA + WGMMA` 还是 Blackwell `TMEM + tcgen05`，主循环的高层张量算法结构都保持高度一致。
