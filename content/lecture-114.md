本讲为 **GPU MODE** 系列课程第 114 讲，由 NVIDIA 首席研究科学家、CuTe 创始人 Cris Cecka 于 2026 年 9 月 4 日主讲，围绕 CuTe 布局代数的纯 Python 参考实现 **PyCuTe**（[`NVlabs/CuTe`](https://github.com/NVlabs/CuTe)，理论论文 [`arXiv:2603.02298`](https://arxiv.org/pdf/2603.02298)）展开。全讲系统覆盖编译器与 DSL 集成（CuTeDSL、`cuda.lang`）、层次化张量抽象与 `EinFold`、基于布局代数的通用 `COPY`/`GEMM`/`GETT`/`EinSum` 与隐式 `CONV`（Im2col）、抽象步长与坐标步长（`ArithTuple`），以及基于有限域 $\mathbb{F}_2$ 步长的 Swizzle 统一理论与混合步长扩展。

---

## 1. 导论：PyCuTe、索引映射代数与 Agentic 时代编译观

### Slide 01 · 封面：CuTe — CUDA Tensors

![Slide 01：CuTe CUDA Tensors 封面](/assets/slides/lecture-114/slide-01.jpg)

- **课程标题**：CuTe -- **CU**DA **Te**nsors（CUDA 张量）
- **主讲人**：Cris Cecka
- **职务与机构**：Principal Research Scientist, NVIDIA（NVIDIA 首席研究科学家）
- **场次与日期**：GPU MODE -- Sept 4th, 2026（2026 年 9 月 4 日）

封面以 NVIDIA 经典绿波纹视觉为背景，标题中特意对 **CU** 和 **Te** 加下划线，点明名称 CuTe 源自 **CU**DA **Te**nsors。

---

### Slide 02 · 本讲大纲：PyCuTe 核心主题

![Slide 02：PyCuTe 本讲大纲](/assets/slides/lecture-114/slide-02.jpg)

**PyCuTe** 全讲分为五个递进模块：

- **集成（Integrations）**：PyCuTe 与 CuTeDSL、`cuda.lang` 等编译器的互操作
- **更好的张量抽象（Better tensor abstractions）**：从平坦步长演进到层次化 Shape/Stride 与广义转置 `EinFold`
- **更好的张量算法（Better tensor algorithms）**：以布局代数驱动通用 `COPY`、通用 `GEMM`、`GETT`/`EinSum` 与 `CONV`
- **抽象步长（Abstracted Strides）**：将步长推广为整数半模，引入坐标步长 `ArithTuple` 补全代数体系
- **深入解析 Swizzle（All about Swizzles）**：从 PISL/PDSL 演进到有限域 $\mathbb{F}_2$ 步长、半线性矩阵与完备性理论

---

### Slide 03 · PyCuTe 参考实现与论文概览

![Slide 03：PyCuTe 参考实现与论文概览](/assets/slides/lecture-114/slide-03.jpg)

**左侧内容：PyCuTe 参考实现与进行中的工作**

- **PyCuTe — 参考实现（PyCuTe – reference implementation）**
- **代码仓库**：`https://github.com/NVlabs/CuTe`
- **进行中的工作（Ongoing work）**：
  - 布局分析（*layout analysis*）参考示例：
    - `COPY`（拷贝）
    - `GEMM`（通用矩阵乘法）
    - SMEM 布局求解器（SMEM Layout solver）
    - 瓦片级元编程（Tile-level metaprogramming）
  - 生态集成（Integrations）：
    - `CuTeDSL`
    - `CuTeIR`
    - `cuda.lang`（为其赋能元编程能力）

**左上角配图**

展示三维 MMA 瓦片分块示意图：灰色立方体表示张量核心矩阵乘累加计算体，顶部、左侧与右侧分别以彩色网格标注了不同线程持有的值索引（`V0`–`V7` / `V0`–`V3`），直观体现硬件张量指令规定的复杂数据布局。

**右侧内容：论文预印本首页与摘要**

- **论文链接**：`https://arxiv.org/pdf/2603.02298`
- **标题**：*CuTe Layout Representation and Algebra*（《CuTe 布局表示与代数》，预印本）
- **作者**：Cris Cecka, NVIDIA Research (`ccecka@nvidia.com`)
- **摘要（Abstract）完整译文**：
  - 现代高性能计算与深度学习架构越来越多地引入专用张量指令，包括用于矩阵乘法的 Tensor Core 以及面向多维数据的硬件优化拷贝操作。这些指令规定了固定且往往十分复杂的数据布局，这些布局必须在整个执行流水线中正确传播，才能同时保证正确性与最优性能。本文提出 CuTe——一种用于表示与操控张量的全新数学规范。CuTe 引入了两项关键创新：（1）一种**层次化布局表示（hierarchical layout representation）**，直接推广了传统的平坦形状与平坦步长表示，从而能够表达现代硬件指令所需的复杂映射；（2）一套丰富的**布局操作代数（algebra of layout operations）**——涵盖拼接（concatenation）、合并（coalescence）、复合（composition）、求补（complementation）、除法（division）、分块（tiling）与求逆（inversion）——支持精细的布局操控、推导、验证与静态分析。CuTe 布局提供了一个同时管理数据布局与 GPU 内核线程排布的统一框架，而布局代数则赋予了强大的编译期布局性质推理能力以及通用张量变换的简洁表达能力。
  - 本文展示了与传统方法相比，CuTe 抽象如何显著降低软件开发复杂度、推动架构规定布局的编译期验证、促进泛化至广泛应用场景的算法原语实现，并简洁表达现代专用张量指令所需的分块与划分模式。
  - CuTe 已在生产系统中成功部署，构成了 NVIDIA CUTLASS 库及包括 CuTe DSL 在内的多项相关工作的基础。本文同时给出数学基础与 Python 参考实现（PyCuTe），将 CuTe 确立为面向张量计算时代的、有坚实原则支撑的布局感知编程范式。

---

### Slide 04 · 前置演讲与参考资料

![Slide 04：前置演讲与参考资料](/assets/slides/lecture-114/slide-04.jpg)

**往期演讲与参考资料（Previous Talks · References）**

- **GPU MODE Lecture 57: CuTe**（Cris Cecka）
- **GPU MODE Lecture 114: PyCuTe**（Cris Cecka，本讲）
- **GPU MODE Lecture 86: CuTeDSL**（Alex Zhang, Vicki Wang）
- **GTC 2025: Blackwell with CuTe and CUTLASS**（Cris Cecka, Mihir Awatramani）
- **GTC 2025: Tensor Cores with CUTLASS 4.0**（Brandon Sun, Khiro Bando）
- **LLVM 2025: CUTLASS/CuTe DSL**（Guray Ozen）
- **Open Source 2023: CUTLASS C++**（Vijay Thakkar, Aniket Shivam）

右侧附图展示了 YouTube 上 **GPU MODE Lecture 57: CuTe**（Cris Cecka 主讲，时长 1:24:33）的视频缩略图，作为理解 CuTe 核心概念的前置推荐视频。

---

### Slide 05 · 表示与代数：为什么它们至关重要

![Slide 05：表示与代数为什么至关重要](/assets/slides/lecture-114/slide-05.jpg)

**表示与代数（Representation and Algebra · Why they matter）**

评估任何张量编程表示体系，核心在于回答以下四个问题：

- 能否表达硬件所要求的索引映射？
- 能否在不同层级之间操控索引映射？
- 能否在运行时高效求值该索引映射？
- 能否对该索引映射进行形式化推理？

**索引映射（Index mappings）的统一建模**

- **内存布局（Memory layouts, $L$）**：$\text{Tensor coordinate} \to \text{memory offset}$（张量坐标映射到内存偏移）
- **分块映射（Tilings, $T$）**：$(m_{\text{tile}}, n_{\text{tile}}, m_{\text{grid}}, n_{\text{grid}}) \leftrightarrow \text{Tensor coordinate } (m, n)$（瓦片坐标与网格坐标同张量坐标之间的双向映射）
- **访问分布（Access distributions, $TV$）**：$(\text{agent\_id}, \text{elem\_id}) \leftrightarrow \text{Tensor coordinate}$（执行主体编号与元素编号同张量坐标之间的双向映射）
- **组合映射（Combinations）**：
  - **内存访问模式（Memory access patterns）**：$L \circ TV : (\text{agent\_id}, \text{elem\_id}) \to \text{memory offset}$
  - **瓦片访问模式（Tile access patterns）**：$T^{-1} \circ TV : (\text{agent\_id}, \text{elem\_id}) \to (m_{\text{tile}}, n_{\text{tile}}, m_{\text{grid}}, n_{\text{grid}})$
  - **内存搬运（Memory transfers）**：$L_0 \circ L_1^{-1} : \text{memory}_1\text{ offset} \to \text{memory}_0\text{ offset}$
  - **访问重排（Access transfers）**：$L_0^{-1} \circ L_1 : (\text{agent}_1\text{\_id}, \text{elem}_1\text{\_id}) \to (\text{agent}_0\text{\_id}, \text{elem}_0\text{\_id})$

---

### Slide 06 · 数学性质与内在张力（Stay CuTe）

![Slide 06：布局代数的数学性质与张力](/assets/slides/lecture-114/slide-06.jpg)

**数学性质（Mathematical properties · Stay CuTe）**

- **表示范围（Scope）**：能否表示任意可计算的索引映射
  - $\text{CuTe}(\text{int}) \gg \text{Flat shapes:strides}$（整数步长层次化 CuTe 远强于平坦形状与步长）
  - $\text{CuTe}(\mathbb{F}_2) \gg \text{CuTe}(\text{int})$（有限域 $\mathbb{F}_2$ 步长进一步超越普通整数步长）
  - $\text{CuTe}(\text{Composed})$（复合布局可覆盖全部有限域函数）
- **效率与可解释性（Efficiency and interpretability）**：简单的映射应当拥有简单的表示
  - CuTe 是对现有 `shape:stride` 表示的直接自然推广。
- **封闭性（Closure）**：对映射施加运算后，所得结果仍属于同一种表示
  - CuTe 通过**兼容性**（Compatibility）与**可容许性**（Admissibility）界定运算的封闭条件。
- **内在张力（Tension）**：
  - 封闭性常常限制表示范围；
  - 扩大表示范围会限制封闭性；
  - 追求可解释性也会限制表示范围。

---

### Slide 07 · Agentic 时代的软件、元编程与编译器分工

![Slide 07：Agentic 时代的软件、元编程与编译器](/assets/slides/lecture-114/slide-07.jpg)

**Agentic 时代的软件与编译器（Software vs Compilers in the Agentic Age · Metaprogramming vs Compilation）**

**核心命题**：程序（Programs）、元程序（Metaprograms）、编译器（Compilers）与 AI 智能体（AI Agents）如何协同演进？

- **智能体（Agents）做什么？**
  - 执行性能优化与底层编程；
  - 依托编译器“测试护栏（harness）”提供确定性正确性检查，使优化搜索空间良定义；
  - 将元编程抽象与算法作为配方、参考示例和优化搜索的起点。
- **元程序（Metaprograms）做什么？**
  - 提供局部化且透明的静态算法，用于指令分发、验证与正确性保障；
  - 能够提供透明的启发式策略与抽象。
- **编译器（Compilers）做什么？**
  - 避免内置手工编写的优化启发式规则；
  - 转而聚焦于全局分析、正确性验证以及帮助智能体（与人类）安全高效优化的工具链；
  - 核心信条：*“Compiler knobs and hints are NOT a Programming Model”*（编译器旋钮与提示**不是**编程模型）。

**底部总结论断**

- 智能体正日益主导性能优化与代码生成；
- 编译器演进为面向智能体的平台，提供正确性验证、静态分析与反馈闭环以引导智能体优化；
- 元程序则提供透明的结构化表示、静态校验、局部代码变换以及经典范式示例。

---

## 2. 编译器与 DSL 集成：CuTeDSL 与 `cuda.lang`

### Slide 08 · 章节分隔页：Integrations（生态集成）

![Slide 08：章节分隔页 Integrations](/assets/slides/lecture-114/slide-08.jpg)

章节标题：**Integrations**（生态集成）。本节演示 PyCuTe 如何分别与追踪型编译器 CuTeDSL 以及 AST 编译器 `cuda.lang` 实现互操作。

---

### Slide 09 · CuTeDSL 零修改开箱集成

![Slide 09：CuTeDSL 零修改集成适配器](/assets/slides/lecture-114/slide-09.jpg)

**CuTeDSL 集成（CuTeDSL Integration · Is Done\*）**

- PyCuTe 可与 CuTeDSL 开箱即用，无需修改任何源码。
- 适配器代码完整还原：

```python
# -- Adapter -------------------------------------------------------------------
# Dynamic extents are PyCuTe integers; DSL pointers are PyCuTe accessors.
import cutlass.cute as cute
from cutlass.base_dsl.typing import Integer as _CuteInteger
import pycute
pycute.register_integer_type(_CuteInteger)
pycute.MutableAccessor.register(cute.Pointer)

def from_dsl(t: cute.Tensor) -> pycute.Tensor:
    """
    View a `cute.Tensor` as a `pycute.Tensor`.
    """
    return pycute.Tensor(t.iterator, pycute.Layout(t.layout.shape, t.layout.stride))

def to_dsl(T: pycute.Tensor) -> cute.Tensor:
    """
    View a `pycute.Tensor` as a `cute.Tensor`.
    """
    return cute.make_tensor(T.accessor, cute.make_layout(pycute.shape(T.layout),
                                                         stride=pycute.stride(T.layout)))
```

- 集成过程不拷贝任何数据，也不生成额外 IR——这纯粹是**编译期元编程（compile-time metaprogramming）**。动态维度被注册为 PyCuTe 整数类型，DSL 指针被注册为 PyCuTe 访问器（`MutableAccessor`）。

---

### Slide 10 · `pycute.Tensor` 对比 `cute.Tensor`

![Slide 10：在 CuTeDSL 内核中使用 pycute.Tensor](/assets/slides/lecture-114/slide-10.jpg)

**`pycute.Tensor` vs `cute.Tensor`**

内核代码完整还原：

```python
@cute.kernel
def copy_kernel(a: cute.Tensor, b: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()

    A = from_dsl(a)
    B = from_dsl(b)

    gA = zipped_divide(A, (4, 3))[:, tidx]
    gB = zipped_divide(B, (4, 3))[:, tidx]

    pycute.alg.copy(gA, gB)
```

- CuTeDSL 是一套**追踪编译器（tracing compiler）**，因此在追踪期间全部 Python 能力均可直接使用。内核先通过 `from_dsl` 将 `cute.Tensor` 零成本包装为 `pycute.Tensor`，随后直接调用 PyCuTe 的 `zipped_divide` 瓦片划分、按线程索引 `tidx` 切片，并调用 `pycute.alg.copy(gA, gB)` 完成拷贝代码生成。

---

### Slide 11 · PyCuTe 同时支持静态与动态维度

![Slide 11：CuTeDSL 与 PyCuTe 的静动态混合求值](/assets/slides/lecture-114/slide-11.jpg)

**面向静态与动态值的 PyCuTe（PyCuTe for static and dynamic · CuTeDSL + PyCuTe）**

示例代码完整还原：

```python
@cute.jit
def layout_size_static(M: cutlass.Constexpr,
                       N: cutlass.Constexpr):
    l = pycute.Layout((M, N), (N, 1))
    cute.printf("static  size = {}",
                pycute.size(l))

@cute.jit
def layout_divide(M: cutlass.Int32,
                  N: cutlass.Int32):
    res = pycute.zipped_divide(
        pycute.Layout((M, N), (N, 1)), (2, 2))
```

- `Constexpr` 在编译期直接常量折叠（folds to a constant）；
- `Int32` 保持为符号值，并最终降级（lowers）为设备端乘法指令；
- 传入的 `(2, 2)` 分块器（tiler）被解释为静态常量，从而在编译期完成局部化简。

---

### Slide 12 · `cuda.lang` AST 编译器集成

![Slide 12：cuda.lang AST 编译器集成](/assets/slides/lecture-114/slide-12.jpg)

**`cuda.lang` 集成（cuda.lang Integration）**

- `cuda.lang` 是一套**抽象语法树编译器（AST compiler）**，因此需要对 PyCuTe 做少量改动才能实现互操作。
- 必须显式声明**追踪期代码**（trace-time code）与**设备端编译代码**（compiled code）之间的边界。

**边界声明机制对照表**

| 装饰器 | 作用 |
| :--- | :--- |
| `@static_def` | 将函数标记为追踪期执行（mark a function trace-time） |
| `@dataclass(frozen=True)` | 将布局与张量定义为不可变值类型（make layouts and tensors value types） |

**PyCuTe 关键改动片段还原**

左侧（不可变值类型声明）：

```python
@dataclass(frozen=True, init=False)
class Layout(LayoutBase):
    shape: Shape
    stride: Stride
```

右侧上方（`pycute/algebra.py`）：

```python
# pycute/algebra.py
@ModeOpDecorator
+@_cuda_lang_static_def
def zipped_divide(A, B, *, mode=()):
```

右侧下方（`pycute/layout.py`）：

```python
# pycute/layout.py
+@_cuda_lang_static_def
def __call__(self, *crd) -> StrideScalar:
    crd = crd[0] if len(crd) == 1 else crd
    return inner_product(
        idx2crd(crd, self.shape), self.stride)
```

---

## 3. 更好的张量抽象：层次化布局与 `EinFold`

### Slide 13 · 章节分隔页：Better Tensor Abstractions

![Slide 13：章节分隔页 Better Tensor Abstractions](/assets/slides/lecture-114/slide-13.jpg)

章节标题：**Better Tensor Abstractions**（更好的张量抽象）— **CuTe (CUDA Tensor) Framework**（CuTe 框架）。

---

### Slide 14 · 张量（即多维数组）的三大基本组件

![Slide 14：张量的三大基本组件](/assets/slides/lecture-114/slide-14.jpg)

**张量，又称多维数组（Tensors a.k.a. Arrays）**

通用张量表示包含三个基本组成部分：

1. **形状（Shape）**：定义合法的 $n$ 维坐标空间
   - 示例：矩阵 $\begin{bmatrix} a & b & c \\ d & e & f \end{bmatrix}$，$\text{Shape} = (2, 3)$，$\text{Rank} = 2$。
2. **布局函数（Layout function）**：将 $n$ 维坐标映射到整数
   - $\text{layout} : \mathbb{Z}^n \to \mathbb{Z}$
3. **访问器（Accessor）**：将整数映射到数值（或引用）
   - 例如 C 中的指针、C++ 中的迭代器、Python 中的数组等。

---

### Slide 15 · 布局函数：坐标的线性组合

![Slide 15：布局函数作为坐标与步长的内积](/assets/slides/lecture-114/slide-15.jpg)

**布局函数（Layout functions · Linear combination of coordinates）**

工业界常见做法是将布局定义为坐标与步长的内积：

```python
index = inner_product(coordinate, stride)
```

每个坐标维度对应一个步长（stride）值。

**底部图示解析**

- 左侧逻辑矩阵（`shape: (2, 3)`）：第 0 行 `a, b, c`，第 1 行 `d, e, f`；
- 中间变换箭头标注 `stride: (3, 1)`；
- 右侧一维线性存储：`[a, b, c, d, e, f]`，对应公式 `idx = i*3 + j*1`。

---

### Slide 16 · Python 中的张量步长示例（PyTorch 与 NumPy）

![Slide 16：PyTorch 与 NumPy 中的 Shape 和 Stride](/assets/slides/lecture-114/slide-16.jpg)

**Python 示例（Examples in Python）**

大多数 Python 数组/张量库都大致遵循 NumPy 确立的 Shape/Stride 模式：

```python
>>> import torch
>>> x = torch.tensor([[1,2,3], [4,5,6]])
tensor([[1, 2, 3],
        [4, 5, 6]])
>>> x.shape
torch.Size([2, 3])
>>> x.stride()
(3, 1)
>>> x.ravel()
tensor([1, 2, 3, 4, 5, 6])
```

```python
>>> import numpy
>>> y = numpy.array([[1,2,3], [4,5,6]])
array([[1, 2, 3],
       [4, 5, 6]])
>>> y.shape
(2, 3)
>>> y.strides    # 8x for byte strides（按字节计步长，int64 占 8 字节故乘 8）
(24, 8)
>>> y.ravel()
array([1, 2, 3, 4, 5, 6])
```

---

### Slide 17 · C++23 多维数组视图 `std::mdspan`

![Slide 17：C++23 std::mdspan 定义](/assets/slides/lecture-114/slide-17.jpg)

**C++ 数组视图 `std::mdspan`（C++ array view `std::mdspan`）**

C++23 标准引入的多维数据视图抽象，将元素类型、形状（Extents）、布局策略（LayoutPolicy）与访问器策略（AccessorPolicy）正交解耦：

```cpp
template<
    class T,
    class Extents,
    class LayoutPolicy = std::layout_right,
    class AccessorPolicy = std::default_accessor<T>
> class mdspan;
```

---

### Slide 18 · `std::mdspan` 使用示例

![Slide 18：std::mdspan 代码示例](/assets/slides/lecture-114/slide-18.jpg)

**`std::mdspan`（C++23 多维数据抽象）用法示例**

```cpp
// container for actual values（存放实际数值的容器）
vector<float> storage(20);

// create a view of this data as a 4x5 array（将该数据构造为 4x5 二维数组视图）
mdspan x{storage.data(), 4, 5};

// access multi-dimensional data（访问多维数据）
for(size_t c = 0; c < x.extent(1); ++c) {
    for(size_t r = 0; r < x.extent(0); ++r) {
        x[r, c] = (r + 1.0f) + (c + 1.0f) * x.extent(0);
    }
}
```

---

### Slide 19 · 我们可以表示哪些布局？

![Slide 19：可表示布局集合的初始概念图](/assets/slides/lecture-114/slide-19.jpg)

**我们可以表示哪些布局？（What layouts can we represent?）**

图示绘制了一片浅蓝色云朵，代表“所有可能的索引映射函数全集”；云朵内部右侧有一个深蓝色小椭圆，中间标着问号 `?`。本页由此引出贯穿全讲的核心主线：不同布局表示方法究竟能覆盖函数全集中的多大子集？

---

### Slide 20 · 最常见的四类布局：从逻辑坐标到物理存储

![Slide 20：四种最常见的逻辑到物理布局映射](/assets/slides/lecture-114/slide-20.jpg)

**最常见的布局（The most common layouts · Functions from coordinate to index）**

本页自上而下对比了四种常见布局的逻辑视图（Logical）与物理内存排布（Physical）：

| 布局名称 | Shape | Stride | 索引公式 | 物理存储顺序 |
| :--- | :--- | :--- | :--- | :--- |
| **列主序（Column-major）** | `(2, 3)` | `(1, 2)` | `idx = i*1 + j*2` | `[a, d, b, e, c, f]` |
| **行主序（Row-major）** | `(2, 3)` | `(3, 1)` | `idx = i*3 + j*1` | `[a, b, c, d, e, f]` |
| **带填充列主序（Padded Col-major）** | `(2, 3)` | `(1, 4)` | `idx = i*1 + j*4` | `[a, d, _, _, b, e, _, _, c, f, _, _]`（每列后留 2 个空槽） |
| **三维张量布局（Tensor layout）** | `(2, 2, 2)` | `(4, 1, 2)` | `idx = inner_product(crd, stride)` | `[a, b, e, f, c, d, g, h]` |

其中第四行的三维逻辑张量由两个 $2 \times 2$ 切片组成：前层 `(_, _, 0)` 为 $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$（深绿），后层 `(_, _, 1)` 为 $\begin{bmatrix} e & f \\ g & h \end{bmatrix}$（浅灰）。按步长 `(4, 1, 2)` 展开，第 0 维（行）步长为 4，第 1 维（列）步长为 1，第 2 维（深度）步长为 2，因此物理内存依次交错排列为 `a, b, e, f, c, d, g, h`。

---

### Slide 21 · 广义列主序与广义行主序

![Slide 21：广义列主序与广义行主序步长公式](/assets/slides/lecture-114/slide-21.jpg)

**广义列主序 / 行主序布局（Generalized column/row-major layouts）**

两者都可以直接由任意维度的数组形状计算得到：

- **广义列主序（Generalized column-major）**：
  ```python
  strides = prefix_product(shape)
  ```
- **广义行主序（Generalized row-major）**：
  ```python
  strides = reverse(prefix_product(reverse(shape)))
  ```

---

### Slide 22 · 任意维度置换（Permutation）的步长构造

![Slide 22：三维及以上张量的任意维度置换步长](/assets/slides/lecture-114/slide-22.jpg)

**其他维度置换同样可行（Other permutations certainly work · Which starts to matter for 3D arrays and beyond）**

对于三维及更高维数组，除纯行主序与纯列主序外，任意维度排列顺序都对应一个合法的紧致步长：

```python
strides = unpermute(prefix_product(permute(shape)))
```

适用于任意选定的维度置换（permutation）。

**底部图示**

复现 `(2, 2, 2):(4, 1, 2)` 的 3D 逻辑张量到物理存储 `[a, b, e, f, c, d, g, h]` 的映射：这里将维度按 `(dim1, dim2, dim0)` 排序取前缀积得到 `(1, 2, 4)`，再逆置换回原维度顺序即得步长 `(4, 1, 2)`。

---

### Slide 23 · 平坦步长表示的局限性

![Slide 23：平坦步长表示在张量折叠时的局限性](/assets/slides/lecture-114/slide-23.jpg)

**步长表示的极限（The limits of stride representation）**

假设我们希望在**保持物理存储顺序 `[a, b, e, f, c, d, g, h]` 不变**的前提下，以不同方式折叠（fold）同一个张量：

1. **左侧（可行）**：三维视图 $\text{Shape} = (2, 2, 2)$，$\text{Stride} = (4, 1, 2)$，精确映射到 `[a, b, e, f, c, d, g, h]`。
2. **中间（可行）**：将后两维横向拼接折叠为 $2 \times 4$ 矩阵 $\begin{bmatrix} a & b & e & f \\ c & d & g & h \end{bmatrix}$，只需 $\text{Shape} = (2, 4)$，$\text{Stride} = (4, 1)$。
3. **右侧（失败，标有红色禁止标志）**：将前层与后层纵向堆叠折叠为 $4 \times 2$ 矩阵：
   $$\begin{bmatrix} a & b \\ c & d \\ e & f \\ g & h \end{bmatrix}$$
   此时同一行内列步长为 1（`a->b` 偏移 $+1$），但沿第 0 维向下走时：`a(0) -> c(4)` 跳了 $+4$，`c(4) -> e(2)` 跳了 $-2$，`e(2) -> g(6)` 又跳了 $+4$！单一平坦整数步长 `Stride: (?, 1)` 无法表达这种分段线性跳跃。

---

### Slide 24 · 能否扩展可表示的布局集合？

![Slide 24：传统平坦步长无法覆盖目标布局集合](/assets/slides/lecture-114/slide-24.jpg)

**我们能否扩展可表示集合？（Can we expand the representable set? · Traditional strides don't cover everything we want）**

在映射全集的浅蓝云朵中，最内层的深蓝小椭圆被标为 **flat strides（平坦步长）**，外面包裹着一层更大的亮蓝色椭圆并标有问号 `?`——这正是我们需要扩展到的更广布局家族。

---

### Slide 25 · 核心思想 #1：推广至层次化形状与步长

![Slide 25：核心思想 1 层次化形状与步长](/assets/slides/lecture-114/slide-25.jpg)

**核心思想 #1：推广至层次化形状 / 步长（Key Idea #1: Generalize to hierarchical shapes / strides）**

显著扩展了我们所能表示的布局函数集合。

**图示解析**

针对 Slide 23 右侧失败的 $4 \times 2$ 折叠矩阵 $\begin{bmatrix} a & b \\ c & d \\ e & f \\ g & h \end{bmatrix}$：

- 划掉无法表示的平坦形式：~~`Shape: (4, 2)`，~~ ~~`Stride: (?, 1)`~~；
- 替换为层次化（嵌套元组）形式：
  - `Shape: ((2, 2), 2)`
  - `Stride: ((4, 2), 1)`
- 依然使用完全相同的内积求值：`idx = inner_product(crd, stride)`。其中行坐标 $i \in \{0, 1, 2, 3\}$ 按列主序拆分为二维子坐标 $(i_0, i_1) \in \{0,1\}\times\{0,1\}$（$i = i_0 + 2 i_1$），于是 $\text{idx} = 4 i_0 + 2 i_1 + 1 j$：
  - $i=0 \to (0,0) \to 0$（`a, b`）
  - $i=1 \to (1,0) \to 4$（`c, d`）
  - $i=2 \to (0,1) \to 2$（`e, f`）
  - $i=3 \to (1,1) \to 6$（`g, h`）
  完美无损地映射到物理内存 `[a, b, e, f, c, d, g, h]`。

---

### Slide 26 · 层次化布局示例：多级嵌套模态与逻辑子边界切片

![Slide 26：多级层次化布局的坐标索引与子边界切片](/assets/slides/lecture-114/slide-26.jpg)

**层次化布局（Hierarchical Layout · Example: More multi-modes）**

- **Shape**：`((2, (2, 2)), (2, (2, 2)))`
- **Stride**：`((1, (4, 16)), (2, (8, 32)))`

该布局描述了一个 $8 \times 8$ 矩阵的莫顿/Z-order 分块存储（每级 $2 \times 2$ 递归嵌套），完整偏移矩阵如下：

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

**右侧核心性质与颜色高亮对应**

- **逻辑坐标支持 1D、2D 及任意层次 hD（全指向绿色高亮格 `49`）**：
  - `A(37) = 49`（一维线性索引 $37 = 5 + 4 \times 8$）
  - `A(5, 4) = 49`（二维平坦坐标 $(i=5, j=4)$）
  - `A((1, 2), (0, 2)) = 49`（两级层次坐标）
  - `A((1, (0, 1)), (0, (0, 1))) = 49`（自然坐标：$1\cdot 1 + 0\cdot 4 + 1\cdot 16 + 0\cdot 2 + 0\cdot 8 + 1\cdot 32 = 49$）
- **沿逻辑子边界自由切片（Slice along logical sub-boundaries）**：
  - **红色高亮列**：`A(_, 2) = [8; 9; 12; 13; 24; 25; 28; 29]`（取整条第 2 列）
  - **蓝色高亮 $2 \times 2$ 子块**：`A((_, 1), (_, 2)) = [36, 38; 37, 39]`（在行方向固定外层块索引 1、列方向固定外层块索引 2，直接取出内部 $2 \times 2$ 瓦片）

---

### Slide 27 · 从手写索引函数到声明式布局

![Slide 27：CUTLASS 2.x 手写索引函数与 CuTe 声明式布局对比](/assets/slides/lecture-114/slide-27.jpg)

**从手写函数到声明式布局（From hand-written functions to declarative layouts · Dramatic reduction in code complexity）**

代码复杂度大幅下降。

**左侧：传统 CUTLASS 2.x 手写带 Swizzle 共享内存地址计算函数**

```cpp
/// Returns the offset of a coordinate in linear memory.
CUTLASS_HOST_DEVICE
LongIndex operator()(TensorCoord const &coord) const {
  int vec_contiguous_idx = coord.contiguous() / kElementsPerAccess;
  int vec_strided_idx = coord.strided() / kFactor;

  int tile_contiguous_idx =
    vec_contiguous_idx / (TileShape::kContiguous / kFactor);
  int tile_contiguous_residual =
    vec_contiguous_idx % (TileShape::kContiguous / kFactor) +
    ((coord.strided() % kFactor) * (TileShape::kContiguous / kFactor));
  int tile_strided_residual = vec_strided_idx % TileShape::kStrided;

  int partition_contiguous_idx =
    tile_contiguous_residual / PartitionShape::kContiguous;
  int partition_strided_idx =
    tile_strided_residual / PartitionShape::kStrided;
  int partition_contiguous_residual =
    tile_contiguous_residual % PartitionShape::kContiguous;
  int partition_strided_residual =
    tile_strided_residual % PartitionShape::kStrided;

  int permuted_vec_contiguous_within_partition =
    partition_contiguous_residual ^ (partition_strided_residual % 4);
  int permuted_partition_contiguous_within_tile =
    partition_contiguous_idx ^ (partition_strided_idx % 2);

  int element_contiguous = (tile_contiguous_idx * TileShape::kContiguous +
                            permuted_partition_contiguous_within_tile *
                              PartitionShape::kContiguous +
                            permuted_vec_contiguous_within_partition) *
                           kElementsPerAccess +
                           (coord.contiguous() % kElementsPerAccess);

  int element_strided = vec_strided_idx;
  return element_contiguous + element_strided * stride_[0] * kFactor;
}
```

**右侧：等价的 CuTe 声明式写法（仅 2 条语句）**

```cpp
auto swizzle_layout_atom = composition(
    Swizzle<3,3,3>{},
    Layout<Shape <Shape <_2, _4, _2>,Shape <_8, _2,  _2>>,
           Stride<Stride<_8,_64,_32>,Stride<_1,_16,_256>>>{});

auto smem_layout = tile_to_shape(swizzle_layout_atom, Shape<_128,_128>{});
```

通过绿色大箭头将近 35 行脆弱的整除/取模/异或手写逻辑直接浓缩为两行可组合、可分析的声明式 CuTe 布局表达式。

---

### Slide 28 · `EinFold`：作为广义转置的 PyCuTe 折叠原语

![Slide 28：EinFold 广义转置与模态重排对照表](/assets/slides/lecture-114/slide-28.jpg)

**`EinFold`（PyCuTe folding, as generalized transpose）**

- 支持模态的**置换（permutation）、分组（grouping）、拆组（ungrouping）、复制（replication）与删除（deletion）**。
- 源码路径标注：`CuTe / examples / einfold_test.py`

**基准布局**：`>>> A = Layout(((2, 3), 5, 7), ((1, 2), 6, 30))`

| `subscripts` | `einfold(subscripts, A)` 结果 | 语义说明 |
| :--- | :--- | :--- |
| `ijk -> kji` | `(7, 5, (2, 3)):(30, 6, (1, 2))` | 置换（permute）顶层模态 |
| `ijk -> i(jk)` | `((2, 3), (5, 7)):((1, 2), (6, 30))` | 将 `j, k` 分组（group）为单个嵌套模态 |
| `(ab)c -> abc` | `(2, 3, 5, 7):(1, 2, 6, 30)` | 深入（descend）模态 0 展开子模态；未命名的末尾模态自动保留追加 |
| `(ab)c -> (ba)c` | `((3, 2), 5, 7):((2, 1), 6, 30)` | 在嵌套模态**内部**重排子模态 |
| `i -> (i)` | `(((2, 3), 5, 7),):(((1, 2), 6, 30),)` | 单个孤立名称绑定整个源布局并包裹一层元组 |
| `ijk -> ik` | `((2, 3), 7):((1, 2), 30)` | 删除（drop）`j` 所绑定的模态 |
| `ijk -> iki` | `((2, 3), 7, (2, 3)):((1, 2), 30, (1, 2))` | 重复（repeat）——复制指定模态 |

---

## 4. 更好的张量算法：布局兼容性、通用 COPY 与布局代数

### Slide 29 · 章节分隔页：Better Tensor Algorithms

![Slide 29：章节分隔页 Better Tensor Algorithms](/assets/slides/lecture-114/slide-29.jpg)

章节标题：**Better Tensor Algorithms**（更好的张量算法）— **CuTe (CUDA Tensor) Framework**（CuTe 框架）。

---

### Slide 30 · 多种 $4 \times 8$ 布局实例（Shape : Stride 表示）

![Slide 30：六种兼容 4x8 形状的 CuTe 布局矩阵](/assets/slides/lecture-114/slide-30.jpg)

**示例：各种 $4 \times 8$ 布局（Examples · Various 4x8 layouts）**

底部说明：布局以 `shape : stride` 对的形式表示。

引用自论文第 2.4.2 节 *Layout Examples*：在定义形状、步长与布局之后，下面通过 6 个与形状 `(4, 8)` 兼容的 $4 \times 8$ 布局（Figure 3）说明 CuTe 布局是对常规平坦 $N$ 维布局的严格推广。这些布局采用整数步长与层次化形状定义数据张量的索引函数，矩阵背景中的浅色连线指示布局偏移值的整体递增轨迹：

| 编号与名称 | 布局表示（`shape : stride`） | 4 行 × 8 列偏移矩阵特征 |
| :--- | :--- | :--- |
| **(a) Col-Major（列主序）** | `(4, 8) : (1, 4)` | 每列连续递增 `0..3`, `4..7`, ..., `28..31` |
| **(b) Row-Major（行主序）** | `(4, 8) : (8, 1)` | 每行连续递增 `0..7`, `8..15`, `16..23`, `24..31` |
| **(c) Col-Major Padded（带填充列主序）** | `(4, 8) : (1, 5)` | 列内步长为 1，列间步长为 5（每列尾部预留 1 槽填充，最大偏移 38） |
| **(d) Col-Major Interleave（交错列分块）** | `(4, (4, 2)) : (4, (1, 16))` | 左右拆为两个 $4 \times 4$ 块：左半块行主序 `0..15`，右半块行主序 `16..31` |
| **(e) Mixed（混合嵌套）** | `((2, 2), (4, 2)) : ((1, 8), (2, 16))` | 左右两大块各占 16 个偏移，块内以 $2 \times 1$ 列主序小条带沿列再沿行排布 |
| **(f) Blocked Broadcast（分块广播）** | `((2, 2), (2, 4)) : ((0, 2), (0, 4))` | 行内步长 0 与列内步长 0 产生 $2 \times 2$ 常数广播块，偏移值为 `0, 2, 4, 6, 8, 10, 12, 14` |

---

### Slide 31 · 布局兼容性：形状的偏序集（Poset of Shapes）

![Slide 31：总元素数为 36 的形状兼容性偏序集](/assets/slides/lecture-114/slide-31.jpg)

**布局兼容性：形状的偏序集（Layout Compatibility · A poset of Shapes）**

图示以总元素数（size）为 36 的形状族为例，画出兼容性偏序关系（若形状 $A$ 的任意合法坐标都唯一对应形状 $B$ 的合法坐标，则称 $A$ 兼容于 $B$，箭头指向更粗粒度/更顶层的形状）：

- **第 1 层（最粗，1D 整数）**：`36`
- **第 2 层（平坦多维分解，均指向 `36`）**：`(36)`, `(1, 36)`, `(2, 18)`, `(3, 12)`, `(4, 9)`, `(6, 6)`, `(9, 4)`, `(3, 4, 3)`, `(3, 3, 4)`, `(2, 6, 3)`, `(3, 2, 3, 2)`, `(2, 2, 3, 3)`, `...`
- **第 3 层（单模态细化，指向 `(6, 6)`）**：`((1, 6), 6)`, `((2, 3), 6)`, `((3, 2), 6)`, `((3, 2), (6))`, `(6, (6, 1))`, `(6, (2, 3))`, `((6), (3, 2))`, `((6, 1), (1, 6))`, `...`
- **第 4 层（双模态细化，指向 `(6, (2, 3))`）**：`((2, 3), (2, 3))`, `((3, 2), (2, 3))`, `((6, 1), (2, 3))`, `...`
- **第 5 层（含尺寸 1 冗余细化，指向 `((2, 3), (2, 3))`）**：`((2, (3, 1, 1)), (2, 3))`, `((2, 3), ((1, 2, 1), 3))`, `...`

偏序结构揭示了为何任意层次化布局都可以同时接受 1D 整数坐标、平坦 ND 坐标以及任意兼容细化层级的层次坐标。

---

### Slide 32 · 为何需要多种不同视图：按任务选择合适坐标

![Slide 32：不同分块方式与 4x8 布局统一于单一 copy 接口](/assets/slides/lecture-114/slide-32.jpg)

**为什么需要这些不同的视图？（Why do we want these different views? · Choose coordinates that fit the job）**

- **将一个大张量分块为 $4 \times 8$ 子张量的方式有很多种（Many ways to tile a tensor into 4x8 subtensors）**：
  - 上排四幅灰色网格图展示了同一逻辑网格中选取 32 个元素构成 $4 \times 8$ 子张量的四种不同划分形态：连续左上 $4 \times 8$ 块、按行间隔条带（两段 $2 \times 8$）、按列步长 2 间隔条带，以及二维棋盘格交错采样。
- **构造一个 $4 \times 8$ 布局的方式同样有很多种（Many ways to construct a 4x8 layout）**：
  - 下排列出四类典型布局：(a) Col-Major `(4, 8):(1, 4)`、(b) Row-Major `(4, 8):(8, 1)`、(c) Col-Major Padded `(4, 8):(1, 5)`、(e) Mixed `((2, 2), (4, 2)):((1, 8), (2, 16))`。
- **但算法接口只有一个（One copy interface）**：

```cpp
cute::copy(src_4x8_tensor, dst_4x8_tensor);
```

无论底层内存如何排布、子张量如何切片分块，只要逻辑形状兼容，上层算法完全无需关心布局细节。

---

### Slide 33 · 通用张量拷贝：拷贝本质上是 1 阶算法

![Slide 33：通用张量拷贝参考实现与多场景应用表](/assets/slides/lecture-114/slide-33.jpg)

**通用张量拷贝：Copy 是一个 1 阶算法（Generic tensor copy · Copy is a rank-1 algorithm）**

**参考实现源码（`pycute.alg.ref.copy`）**

```python
def copy(src: Tensor, dst: Tensor) -> None:          # pycute.alg.ref.copy
    if size(src) != size(dst):
        raise ValueError(f"copy: size mismatch {size(src)} != {size(dst)}")

    for i in range(size(dst)):
        dst[i] = src[i]
```

右侧洋红色箭头指向循环体并标注：**对于静态形状，零索引开销（No indexing overhead for static shapes）**——因为编译期展开后每个 `i` 都是常量，索引计算全部折叠为编译期常数偏移。

**Table 2：同一 `COPY` 原语通过不同源/目标布局实现的应用场景**

| 应用场景（Application） | 源布局（Source Layout） | 目标布局（Destination Layout） |
| :--- | :--- | :--- |
| **一维数组（1D Arrays）** | `8 : 1` | `8 : 1` |
| **多维数组（ND Arrays）** | `(8, 2, 3) : (1, 16, 32)` | `(8, 2, 3) : (1, 16, 32)` |
| **聚集（Gather）** | `(2, 3, 2) : (42, 1, 128)` | `12 : 1` |
| **散布（Scatter）** | `12 : 1` | `(2, 3, 2) : (42, 1, 128)` |
| **广播（Broadcast）** | `7 : 0` | `7 : 1` |
| **常量（Constant）** | `7 : 0` | `7 : 0` |
| **矩阵转置（Transpose）** | `(8, 3) : (1, 8)` | `(8, 3) : (3, 1)` |
| **张量转置（Tensor Transpose）** | `(8, (3, 5)) : (1, (57, 8))` | `(8, 15) : (1, 8)` |

---

### Slide 34 · 实战对比：同一 Hopper GEMM 内核的两种实现

![Slide 34：Hopper GEMM Epilogue 的 CuTe 抽象写法与手写索引代码对比](/assets/slides/lecture-114/slide-34.jpg)

**张量拷贝抽象实战：同一个 Hopper GEMM 内核的两种版本（Tensor copy abstraction in action · Two versions of the same Hopper GEMM kernel）**

顶部蓝色框对齐了两个版本完全相同的瓦片循环头，中间洋红色双箭头指出左侧仅一行的 `copy(tCrC, tCgC);` 等价于右侧整整 20 多行嵌套整除/取模/偏移手写代码：

**左侧：CuTe 声明式版本**

```cpp
Layout C_layout = make_layout(make_shape(M,N), make_stride(1_s,M));
Tensor mC = make_tensor(ptr, C_layout);

// Loop over Tiles
for (int tile_num = bid; tile_num < size<1>(mC_tiled); tile_num += 132)
{
    // Tile and slice for tile_num (blockIdx)
    Tensor gC = local_tile(mC, make_tile(_128,_128), tile_num);

    // Tile and slice for MMA (threadIdx)
    ThrMMA thr_mma = mma.get_slice(threadIdx.x);
    Tensor tCgC = thr_mma.partition_C(gC);
    Tensor tCrC = thr_mma.make_fragment_C(tCgC);

    // Perform tile-wise product here

    // Epilogue
    copy(tCrC, tCgC);
}
```

**右侧：等价的手写索引版本**

```cpp
// Loop over Tiles
for (int tile_num = bid_1; tile_num < (M / 128) * (N / 128); tile_num += 132)
{
    // Perform tile-wise product here

    // Epilogue
    int epilogue_tid_1 = ((threadIdx.x / 4) % 8);
    int epilogue_tid_2 = (threadIdx.x % 4);
#pragma unroll
    for (int epilogue_m = 0; epilogue_m < 2; ++epilogue_m) {
#pragma unroll
        for (int epilogue_n = 0; epilogue_n < 32; ++epilogue_n) {
            C[((((((((epilogue_n % 2) * M) + ((epilogue_n / 2) * (M * 8))) +
                   (epilogue_m * 8)) +
                  (((M * 2) * epilogue_tid_2) + epilogue_tid_1)) +
                 (gwid_1 * 16)) +
                (math_group_id_1 * 64)) +
               ((((tile_num / ((M + 127) / 128)) % ((N + 127) / 128)) * (M * 128)) +
                ((tile_num % ((M + 127) / 128)) * 128)))] =
                c_rf[((((epilogue_n / 2) * 4) + (epilogue_n % 2)) +
                      (epilogue_m * 2))];
        } // end-epilogue_n-loop
    } // end-epilogue_m-loop
} // end-tile_num-loop
```

---

### Slide 35 · 章节分隔页：COPY Deep Dive

![Slide 35：章节分隔页 COPY Deep Dive](/assets/slides/lecture-114/slide-35.jpg)

章节标题：**COPY Deep Dive**（深入剖析 COPY）— **Layout Analysis in Algorithms**（算法中的布局分析）。

---

### Slide 36 · 变换通用拷贝的访问模式：置换下的正确性不变性

![Slide 36：在迭代空间施加置换 P 保持拷贝正确性不变](/assets/slides/lecture-114/slide-36.jpg)

**变换通用拷贝的访问模式（Transforming Access Pattern of Generic Copy · Correctness is invariant under permutation）**

参考实现只挑选了一种默认迭代顺序，那么其他遍历顺序呢？

```python
for i in range(size(dst)):
    dst[P(i)] = src[P(i)]
```

洋红色箭头指向 `P(i)` 并注明：**替代访问模式本质上只是置换（Alternative access patterns are just permutations）**：

$$P : \mathbb{Z} \to \mathbb{Z}$$

只要源张量和目标张量施加**同一个**双射置换 $P$，拷贝的数学语义就严格不变。

---

### Slide 37 · 我们想要什么样的置换？

![Slide 37：将各类通用拷贝规约为平凡平坦数组拷贝](/assets/slides/lecture-114/slide-37.jpg)

**我们想要什么样的置换？（What permutation do we want? · In a perfect world, we'd convert every generic copy to a trivial flat copy）**

在理想情况下，我们希望把每一种通用拷贝都转化为最平凡的连续平坦数组拷贝 `array_copy`：

```cpp
template <class T, int N>
void array_copy(std::array<T,N> const& src, std::array<T,N> & dst)
{
    for (int k = 0; k < size(dst); ++k) {
        dst[k] = src[k];
    }
}
```

**底部图示**

三条洋红色大箭头分别将三组源/目标布局一致的复杂拷贝——
1. `copy((4, 8):(1, 4), (4, 8):(1, 4))`（列主序到列主序）
2. `copy(((2, 2), (4, 2)):((1, 8), (2, 16)), ((2, 2), (4, 2)):((1, 8), (2, 16)))`（混合层次化布局到相同布局）
3. `copy((4, 8):(8, 1), (4, 8):(8, 1))`（行主序到行主序）

——全部规约至顶部的平凡连续 `array_copy`（可直接向量化或编译为 `memcpy`）。

---

### Slide 38 · 如何通过代数变换寻找该置换？

![Slide 38：拷贝语句引入置换后的复合结合律推导](/assets/slides/lecture-114/slide-38.jpg)

**我们如何找到这个置换？（How would we find this permutation? · Let's imagine the algebraic transformations we wish we could make）**

设想我们希望进行的代数推演过程：

1. 原始赋值语句：
   $$\text{dst}[i] = \text{src}[i]$$
2. 按张量定义展开为指针与布局求值：
   $$\text{dst\_ptr}[L_D(i)] = \text{src\_ptr}[L_S(i)]$$
   其中 $L_D$ 与 $L_S$ 分别为 `dst` 与 `src` 的布局函数。
3. 引入迭代空间置换 $P$：
   $$\text{dst\_ptr}[L_D(P(j))] = \text{src\_ptr}[L_S(P(j))]$$
4. 利用函数复合的结合律重新结合：
   $$\text{dst\_ptr}[(L_D \circ P)(j)] = \text{src\_ptr}[(L_S \circ P)(j)]$$

---

### Slide 39 · 理想置换指向布局求逆与布局复合

![Slide 39：由恒等映射条件推导出需要布局的逆与复合运算](/assets/slides/lecture-114/slide-39.jpg)

**我们如何设想找到这个置换？（How would we imagine finding this permutation?）**

给定重新结合后的形式：

$$\text{dst\_ptr}[(L_D \circ P)(j)] = \text{src\_ptr}[(L_S \circ P)(j)]$$

若能满足恒等映射条件：

$$I == L_S \circ P \quad \text{and/or} \quad I == L_D \circ P$$

则可直接推出我们想要的置换为：

$$P = L_S^{-1} \quad \text{or} \quad P = L_D^{-1}$$

由此自然引出两个关键问题：
- 等等，**布局也有逆（inverses）吗？**（Wait, Layouts have inverses??）
- 等等，**布局之间可以复合（compose）吗？**（Wait, do Layouts compose?）

---

### Slide 40 · 核心思想 #2：以代数方式对待布局

![Slide 40：核心思想 2 布局代数原语与逻辑积图示](/assets/slides/lecture-114/slide-40.jpg)

**核心思想 #2：以代数方式对待布局（Key Idea #2: Treat Layouts Algebraically · Operations on Layouts result in a Layout）**

对布局施加代数运算，结果依然是一个布局（封闭性）。

**核心代数原语选集（Selection of Algebraic Primitives）**

```python
composition(LayoutA, LayoutB) -> Layout   # 函数复合
concatenation(Layouts...)     -> Layout   # 模态拼接
coalesce(Layout)              -> Layout   # 等价合并化简
right_inverse(Layout)         -> Layout   # 右逆
left_inverse(Layout)          -> Layout   # 左逆
nullspace(Layout)             -> Layout   # 零空间（映射至 0 偏移的子布局）
complement(Layout)            -> Layout   # 补布局
```

**基于原语构建的高阶复合变换（Used to build more complex transforms）**

```python
logical_product(LayoutA, LayoutB) -> Layout   # 逻辑积 A ⊗ B
logical_divide (LayoutA, LayoutB) -> Layout   # 逻辑除
common_layout(LayoutA, LayoutB)   -> Layout   # 公共布局
```

**右侧图示：`logical_product` 示例 $A \otimes B$**

- *Every element of layout B is a layout A*（布局 $B$ 中的每一个元素都被替换为一个完整的布局 $A$）。
- 图中展示 $4 \times 2$ 布局 $A$（列偏移 `0..3` 与 `16..19`）与 $2 \times 2$ 布局 $B$（行主序 `0, 1; 2, 3`）做逻辑积 $A \otimes B$，得到由四个 $4 \times 2$ 瓦片拼成的 $8 \times 4$ 布局，各瓦片基址分别按 $B$ 顺序递增（`0..3/16..19`、`4..7/20..23`、`8..11/24..27`、`12..15/28..31`）。

---

### Slide 41 · 应用于 `COPY`：四阶段推导最优置换

![Slide 41：COPY 布局分析的四阶段流水线汇总表](/assets/slides/lecture-114/slide-41.jpg)

**应用于 COPY：推导最优置换（Applications to COPY · Derive the best permutation!）**

- 根据 `SrcLayout` 与 `DstLayout` 自动推导最优置换。
- 每个阶段对源和目标施加相同的置换，并建立一条明确的不变量（invariant）。

| 阶段（Stage） | 代数工具（Tool） | 建立的不变量（What it establishes） |
| :--- | :--- | :--- |
| **1. 公共定义域（Common domain）** | `greatest_common_domain` | 找到对**两个**布局均可容许（admissible）的分块器 |
| **2. 零空间（Nullspace）** | `nullspace` | 确保不存在步长为 0 的坐标对同一地址重复写入 |
| **3. 向量化（Vectorization）** | `right_inverse`, `coalesce` | 将 `dst` 排为内存顺序，并使最内层连续段在**两者**中均为 `V:1` |
| **4. 分发（Dispatch）** | `slicing` | 每个宽度为 `V` 的切片交由底层拷贝指令执行 |

- **逐阶段正确性保证**：每个阶段的结果始终与 `COPY` 语义一致——**绝不会降低正确性**，最坏情况下优雅退化为标量参考拷贝 `ref.copy`。

---

### Slide 42 · `COPY` 完整源码与 Jupyter Notebook 教程

![Slide 42：PyCuTe COPY 完整实现代码与 copy.ipynb 教程截图](/assets/slides/lecture-114/slide-42.jpg)

**右侧说明**：`COPY` IPython Notebook 教程与讨论，仓库路径为 `CuTe / examples / algorithms / copy.ipynb`（标题 *COPY in Layout Algebra*，对应论文 `arXiv:2603.02298` §2.6.1，分两部分讲解：（1）Applications——同一 `copy(src, dst)` 通过不同布局实现 `memcpy`、gather/scatter、broadcast、transpose 等；（2）Optimizations——`pycute.alg.copy` 如何用 `greatest_common_domain`、`nullspace` 和 `right_inverse` 重塑循环）。

**左侧源码逐行完整还原（`pycute/alg/copy.py`）**

```python
def copy(src: Tensor, dst: Tensor) -> None:
    """COPY with Layout Analysis"""
    if size(src) != size(dst):
        raise ValueError(f"copy: size mismatch {size(src)} != {size(dst)}")

    # Extract the domain-compatible portions
    common_domain = greatest_common_domain(src, dst)
    src_c = logical_divide(src, common_domain)  # (Compat, InCompat)
    dst_c = logical_divide(dst, common_domain)  # (Compat, InCompat)

    # Account for nullspaces of dst and src within compatible portions
    null_dst = nullspace(dst_c.layout[0])
    src_n = logical_divide[0](src_c, null_dst)  # ((Null, NonNull), InCompat)
    dst_n = logical_divide[0](dst_c, null_dst)  # ((Null, NonNull), InCompat)

    if dst_n.layout[0][0](size(null_dst) - 1) != 0:
        raise ValueError(f"Sanity: nullspace definition error")
    if src_n.layout[0][0](size(null_dst) - 1) != 0:
        raise ValueError(f"Write-after-write error detected in dst: {dst}")

    # Slice the common stride-0 modes out
    src_n = src_n[(0,None),None]  # (NonNull, InCompat)
    dst_n = dst_n[(0,None),None]  # (NonNull, InCompat)

    # Vectorization of the compatible portions
    inv_dst = right_inverse(dst_n.layout[0])
    src_v = logical_divide[0](src_n, inv_dst)   # ((Id, NonId), InCompat)
    dst_v = logical_divide[0](dst_n, inv_dst)   # ((Id, NonId), InCompat)

    # This section is technically instruction-aware,
    # we are looking for a common contiguous run (vector) in src and dst
    # but other instructions may look for other patterns completely
    try:
        vec_size = 1
        src_dst_v = coalesce(src_v.layout[0][0])[0]
        if stride(src_dst_v) == 1:
            vec_size = size(src_dst_v)
    except TypeError:
        pass

    src_v = logical_divide(src_v, vec_size)     # (V:1, Rest)
    dst_v = logical_divide(dst_v, vec_size)     # (V:1, Rest)

    # Slice and dispatch to an optimized/vectorized memcpy
    for i in range(size[1](dst_v)):
        _memcpy(src_v[:,i], dst_v[:,i])
```

---

### Slide 43 · `COPY` 代码四阶段结构划分总览

![Slide 43：COPY 源码四个阶段框选标注](/assets/slides/lecture-114/slide-43.jpg)

本页将 Slide 42 的完整 `copy` 函数按洋红色圆角框划分为四个逻辑区块，并在右侧一一对应标注：

1. **第 1 框（`greatest_common_domain` 与 `logical_divide`）**：为可容许置换提取公共定义域（Common Domain for admissible permutations）
2. **第 2 框（`nullspace`、`logical_divide[0]`、WAW 静态检测与切片）**：零空间消除，移除冗余写入并检测写后写（WAW）竞争（Nullspace elimination to remove redundancy and detect WAW）
3. **第 3 框（`right_inverse`、`coalesce`、`vec_size` 探测与再分块）**：“向量化”（"Vectorization"）
4. **第 4 框（按模态 1 循环切片并分发至 `_memcpy`）**：分发与降级，例如在此处直接并行化（Dispatch and lowering, e.g. parallelize here）

---

### Slide 44 · 阶段 1：最大公共定义域（Greatest Common Domain）

![Slide 44：阶段 1 最大公共定义域与典型算例表](/assets/slides/lecture-114/slide-44.jpg)

**最大公共定义域（Greatest Common Domain · Stage 1: A subshape both tensors agree on）**

- 每个阶段都必须对 `SrcTensor` 和 `DstTensor` 施加**一致的**置换。
  - 每次置换总是同时作用于**两者**。
- 然而某些形状之间不存在共同的非平凡分块器（tiler）。
  - 例如 `(5, 7)` 与 `(7, 5)` 互素（*coprime*），无法同时被任何非平凡布局整除（divided）。
- `greatest_common_domain`（GCD）用于找出两者共享的最大子形状（subshape）：
  - 该子形状可以被一致地置换；
  - 用 GCD 划分两个布局后得到 `(Compat, Incompat)` 两部分。

**典型案例对照表**

| 场景（case） | `src` | `dst` | `common domain` | `Compat` 大小 | `InCompat` 大小 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **transpose** | `(4, 8):(8, 1)` | `(4, 8):(1, 4)` | `(4, 8):(1, 4)` | 32 | 1 |
| **gather** | `(2, 3):(4, 1)` | `6:1` | `(2, 3):(1, 2)` | 6 | 1 |
| **subdomain** | `(4, 3, 5):(1, 7, 42)` | `(6, 10):(1, 9)` | `(2, 5):(1, 12)` | 10 | 6 |
| **coprime** | `(5, 7):(7, 1)` | `(7, 5):(5, 1)` | `(1,):(0,)` | 1 | 35 |

---

### Slide 45 · 阶段 2：零空间消除与写后写（WAW）检测

![Slide 45：阶段 2 零空间消除与写后写竞争判定](/assets/slides/lecture-114/slide-45.jpg)

**零空间（Nullspace · Stage 2: Redundant writes and write-after-write）**

- `nullspace` 是布局 `L` 中所有映射到偏移 `0` 的坐标构成的子布局。

```python
>>> dst = Layout((3, 5), (1, 0));  nullspace(dst)
5:3                # 15 coordinates over 3 addresses, 5 per address
                   # 15 个坐标映射到 3 个地址，每个地址对应 5 个坐标
```

- 用该零空间划分双方的 `Compat` 模态，得到 `(Null, NonNull)`，然后检查零空间模态：

| `DstNull` | `SrcNull` | 判定结果（Verdict） |
| :--- | :--- | :--- |
| `5:0` | `5:0` | **Accept（接受）** |
| `5:0` | `5:X` | **Reject – write-after-write（拒绝：写后写竞争）** |

- 当 `src` 在 `dst` 的零空间上同样是 stride-0 时合法：**同一个源值被拷贝到同一个目标地址**（消除冗余写入后只写一次）。
- 当 `src` 在 `dst` 的零空间上是 stride-X（非零步长）时失败：**多个不同的源值竞争写入同一个目标地址**（静态捕获 WAW 错误）。

---

### Slide 46 · 阶段 3：向量化（确定公共连续向量宽度）

![Slide 46：阶段 3 利用右逆与合并推导公共向量宽度](/assets/slides/lecture-114/slide-46.jpg)

**向量化（Vectorization · Stage 3: Determine common vectors w.r.t. instructions）**

- `memcpy` / `array_copy` 本质上就是源布局 `N:1` 到目标布局 `N:1` 的拷贝。
- 什么样的置换能把布局 `L` 变成 `N:1`？
  - 要求 $L \circ P \Rightarrow N:1$，即 $P = \text{right\_inverse}(L)$。
- 因此将该置换同时应用到**两个**张量上，然后检查“另一方在多大程度上也保持连续（stride-1）”：

```python
# Vectorization of the compatible portions
inv_dst = right_inverse(dst_n.layout[0])
src_v = logical_divide[0](src_n, inv_dst)  # ((Id, NonId), InCompat)
dst_v = logical_divide[0](dst_n, inv_dst)  # ((Id, NonId), InCompat)

# This section is technically instruction-aware,
# we are looking for a common contiguous run (vector) in src and dst
# but other instructions may look for other patterns completely
try:
    vec_size = 1
    src_dst_v = coalesce(src_v.layout[0][0])[0]
    if stride(src_dst_v) == 1:
        vec_size = size(src_dst_v)
except TypeError:
    pass

src_v = logical_divide(src_v, vec_size)    # (V:1, Rest)
dst_v = logical_divide(dst_v, vec_size)    # (V:1, Rest)
```

注：中间 `try` 块在技术上是**指令感知**（instruction-aware）的——针对 `memcpy` 我们寻找源和目标共同的连续段（向量）；若针对其他硬件指令（如 `ldmatrix` 或 TMA），则可在此查找对应的硬件访问模式。

---

### Slide 47 · 阶段 4：切片分发与并行化

![Slide 47：阶段 4 按模态 1 切片分发与协同并行拷贝](/assets/slides/lecture-114/slide-47.jpg)

**分发（Dispatch · Stage 4: Consume via slicing or parallelizing）**

- 阶段 3 为我们留下了结构为 `(V:1, Rest)` 的源与目标张量：
  - **模态 0（Mode-0）** 是**指令（instruction）**（或待降级到下一级算法的子张量）；
  - **模态 1（Mode-1）** 是这些指令的**调度空间（schedule）**。

**串行循环分发**

```python
for i in range(size[1](dst_v)):      # pycute.alg.copy
    _memcpy(src_v[:, i], dst_v[:, i])  # _memcpy is pycute.alg.ref.copy
```

- 由于各个切片之间完全相互独立（且阶段 2 已排除了 WAW 竞争）……

**直接并行化**

```python
_memcpy(src_v[:, thread_id], dst_v[:, thread_id])
```

- 仅仅把循环变量 `i` 换成 `thread_id`，我们就立即得到了一个**协同并行拷贝（`cooperative_copy`）**。

---

### Slide 48 · 基于布局分析的 `COPY` 总结

![Slide 48：COPY 布局分析四步总结卡片](/assets/slides/lecture-114/slide-48.jpg)

**基于布局分析的 COPY：迭代空间的置换（COPY with Layout Analysis · Permutation of the iteration space）**

四步核心脉络一目了然：

- `greatest_common_domain` → 确定哪些部分可以被共同置换（what can be permuted together）
- `nullspace` → 判定哪些写入是冗余的、哪些存在数据竞争（which writes are redundant, and which race）
- `right_inverse + coalesce` → 先重排为内存顺序，再探测公共向量宽度（memory order, then the width）
- `slicing` → 每个切片对应一条指令，按循环执行或按线程并行执行（one instruction per slice, looped or threaded）

参考实现与教程路径：`pycute/alg/copy.py` · `examples/algorithms/copy.ipynb`

---

## 5. 通用 GEMM、张量收缩（GETT / EinSum）与隐式卷积（Im2col）

### Slide 49 · 通用 GEMM：另一个结构极简的算法

![Slide 49：通用 GEMM 参考实现代码](/assets/slides/lecture-114/slide-49.jpg)

**通用 GEMM：又一个平凡算法（Generic GEMM · Another trivial algorithm）**

**参考实现源码（`pycute.alg.ref.gemm`）**

```python
def gemm(A, B, C):                        # pycute.alg.ref.gemm
    for l in range(size[2](C)):           # batch      L
        for k in range(size[1](A)):       # reduction  K
            for n in range(size[1](C)):   # column     N
                for m in range(size[0](C)): # row      M
                    C[m,n,l] += A[m,k,l] * B[n,k,l]
```

- `COPY` 是 1D 算法，而 `GEMM` 是 3D/4D 算法（遍历批次 `L`、归约维 `K`、列维 `N` 与行维 `M`）。

---

### Slide 50 · 通用 GEMM 的广泛应用场景

![Slide 50：通用 GEMM 覆盖各类矩阵乘、GETT、Grouped GEMM 与卷积的布局表](/assets/slides/lecture-114/slide-50.jpg)

**通用 GEMM：涵盖大量应用场景（Generic GEMM · With loads of applications）**

| 算子类型 | `A` 布局 | `B` 布局 | `C` 布局 |
| :--- | :--- | :--- | :--- |
| **NT GEMM** | `(M, K) : (1, lda)` | `(N, K) : (1, ldb)` | `(M, N) : (1, ldc)` |
| **TN GEMM** | `(M, K) : (lda, 1)` | `(N, K) : (ldb, 1)` | `(M, N) : (1, ldc)` |
| **BLIS GEMM** | `(M, K) : (dma, dka)` | `(N, K) : (dnb, dkb)` | `(M, N) : (dmc, dnc)` |
| **GETT** | `((M₁, M₂), K) : ((1, W), X)` | `(N, K) : (K, 1)` | `((M₁, M₂), N) : ((1, Y), Z)` |
| **grouped GEMM** | `(M, K, G) : (1, M, M*K)` | `(N, K, G) : (1, N, 0)` | `(M, N, G) : (1, M, M*N)` |
| **CONV** | `((N, (Z, P, Q)), (C, (T, R, S)))` | `(K, (C, (T, R, S)))` | `((N, (Z, P, Q)), K)` |

- `COPY` 作用于逻辑大小为 $N$ 的一维张量，`GEMM` 则作用于逻辑形状为 $M \times K \times L$ 的 $A$、$N \times K \times L$ 的 $B$ 与 $M \times N \times L$ 的 $C$。
- 不要再用容易产生歧义的“转置（transposed）”或“非转置（non-transposed）”来描述矩阵 $B$——直接告诉我 $B$ 是 **N-major**、**K-major**，还是两者皆非。
- 而 **CONV（卷积）** 则格外有意思……

---

### Slide 51 · 通用张量折叠：一切 GETT 皆为 GEMM

![Slide 51：通用张量收缩通过多模态分组规约为 Batched-GEMM](/assets/slides/lecture-114/slide-51.jpg)

**通用张量折叠：一切 GETT 都是 GEMM（General Tensor Folding · All GETTs are GEMMs）**

所有张量收缩（Tensor Contractions）均可映射至标准化的**批处理矩阵乘法（Batched-GEMM）**。

**顶部公式图示**

$$C_{mn\ell p} = A_{mnkpr} B_{\ell nrk} \quad \Longleftrightarrow \quad C_{(mp)(\ell)(n)} = A_{(mp)(kr)(n)} B_{(kr)(\ell)(n)}$$

彩色箭头对四类分组后的多模态（multi-modes）进行了标注：
- **m-modes（“行模态” / Row mode，蓝色）**：出现在 `C & A & !B`（图中为 $(mp)$）
- **n-modes（“列模态” / Col mode，绿色）**：出现在 `C & !A & B`（图中为 $(\ell)$）
- **k-modes（“归约模态” / Reduction mode，紫色）**：出现在 `!C & A & B`（图中为 $(kr)$）
- **p-modes（“批次模态” / Batch mode，红色）**：出现在 `C & A & B`（图中为 $(n)$）

**右侧规范收缩公式**

$$C_{\hat{m}\hat{n}\hat{p}} = A_{\hat{m}\hat{k}\hat{p}} B_{\hat{k}\hat{n}\hat{p}}$$

**底部参考文献**

- Shi, Niranjan, Anandkumar, **Cecka**. *Tensor Contractions with Extended BLAS Kernels on CPU and GPU*, IEEE 2016.
- **Cecka**. *Low communication FMM-accelerated FFT on GPUs*, SuperComputing 2017.

---

### Slide 52 · `EinSum`：基于张量折叠与 `gemm` 的 PyCuTe 工具示例

![Slide 52：examples/einsum.py 将各类爱因斯坦求和规约为 GEMM 的对照表](/assets/slides/lecture-114/slide-52.jpg)

**`EinSum`（PyCuTe example utility）**

`examples/einsum.py` 自动对爱因斯坦求和下标标签进行分类、折叠操作数张量，然后直接调用统一的 `gemm`：

| `subscripts` | `M` | `N` | `K` | `L` | 对应算子与说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `mk,nk->mn` | `m` | `n` | `k` | `–` | **GEMM**（标准矩阵乘） |
| `mk,nk->nm` | `m` | `n` | `k` | `–` | 论文 Table 3 中的 `NTT` —— 仅是重新标号，并非物理转置 |
| `bmk,bnk->bmn` | `m` | `n` | `k` | `b` | **batched GEMM**（批处理矩阵乘） |
| `ijp,np->ijn` | `ij` | `n` | `p` | `–` | **GETT** —— 包含两个行模态 |
| `stupr,qtru->stqp` | `sp` | `q` | `ur` | `t` | 上一页所示的高阶张量收缩 |
| `ij,j->i` | `i` | `–` | `j` | `–` | **gemv** —— 无列模态 |
| `i,i->` | `–` | `–` | `i` | `–` | **dot**（点积）—— 仅保留 `k` 循环 |
| `i,j->ij` | `i` | `j` | `–` | `–` | **ger**（外积）—— $K = 1$ |
| `i,i->i` | `–` | `–` | `–` | `i` | **Hadamard（逐元素乘）**—— `size(i)` 个独立的 `1x1x1` GEMM |
| `mn,->nm` | `mn` | `–` | `–` | `–` | **带缩放转置（scaled transpose）**—— `B` 为 0 阶标量 |

---

### Slide 53 · `CONV`：不只是折叠的 Im2col 布局变换

![Slide 53：_im2col_layout 纯布局变换实现代码](/assets/slides/lecture-114/slide-53.jpg)

**`CONV`：Im2col 布局变换，超越简单折叠（Im2col layout transformation, more than a fold）**

`_im2col_layout` 函数完整源码还原：

```python
def _im2col_layout(A : Layout, *, stencil, shape_zpq,
                   lower_dhw, stride_dhw, lower_trs, stride_trs):
    # Both halves compose the same spatial sublayout; only the tiler differs.
    tiler_zpq = tuple(Layout(s, d) for s, d in zip(shape_zpq, stride_dhw))
    tiler_trs = tuple(Layout(s, d) for s, d in zip(stencil,   stride_trs))
    A_dhw = A[1:-1]                                          # the spatial modes

    layout = make_layout([
        make_layout([A[ 0], composition(A_dhw, tiler_zpq)]), # (N,(Z,P,Q))
        make_layout([A[-1], composition(A_dhw, tiler_trs)]), # (C,(T,R,S))
    ])

    origin = A(ArithTuple(0, *lower_trs, 0) - ArithTuple(0, *lower_dhw, 0))
    return layout, origin
```

核心洞察：Im2col 矩阵的行模态 `(N, (Z, P, Q))` 与列模态 `(C, (T, R, S))` 都与**同一个**空间子布局 `A_dhw` 做复合（`composition`），区别仅在于各自使用的分块器（`tiler_zpq` 对应卷积滑动步幅 `stride_dhw`，`tiler_trs` 对应卷积核膨胀率 `stride_trs`），原点偏移则通过 `ArithTuple` 差值一次性求出。

---

### Slide 54 · Im2col 实例：它真的只是一个布局变换

![Slide 54：4x4 图像与 2x2 卷积核的 Im2col 布局变换图解](/assets/slides/lecture-114/slide-54.jpg)

**Im2col 示例：纯粹是一个布局变换（Im2col example · Just a Layout transform）**

以一张单通道 $4 \times 4$ 图像与 $2 \times 2$ 卷积核（stencil）为例：

- **左侧输入特征图（$4 \times 4$ 网格，值 `0..15` 按行主序编号）**：

```python
>>> print(act.layout)    # (N,H,W,C)
(1, 4, 4, 1):(16, 4, 1, 1)
```

- **右侧 Im2col 视图（$9 \times 4$ 矩阵，9 个 $2 \times 2$ 窗口展开为 9 行，每行 4 个元素）**：
  - 行 0：`[0, 4, 1, 5]`、行 1：`[4, 8, 5, 9]`、行 2：`[8, 12, 9, 13]`
  - 行 3：`[1, 5, 2, 6]`、行 4：`[5, 9, 6, 10]`、行 5：`[9, 13, 10, 14]`
  - 行 6：`[2, 6, 3, 7]`、行 7：`[6, 10, 7, 11]`、行 8：`[10, 14, 11, 15]`

```python
>>> print(im2col(act, (2, 2)).layout)
((1, (3, 3)), (1, (2, 2)))
  :((16, (4, 1)), (1, (4, 1)))
```

可以看到，空间步长 `(4, 1)` 在行模态 `(3, 3)` 和列模态 `(2, 2)` 中被共享复用，无需拷贝一个字节的内存。

---

### Slide 55 · Im2col 空洞卷积（Dilation）：对卷积核施加步幅

![Slide 55：Im2col 空洞卷积对 Mode 1 模板步幅的影响](/assets/slides/lecture-114/slide-55.jpg)

**Im2col 空洞卷积：给卷积模板加步幅（Im2col dilation · Striding the stencil）**

结果的 **Mode 1** 表示卷积核（stencil）的覆盖足迹（footprint）。在 $7 \times 7$ 激活图（索引 `0..48`）上绘制绿色高亮区域：

- **左侧：标准 $3 \times 3$ 卷积核（9 个连续采样点，nine contiguous taps）**
  - 高亮坐标：`{0,1,2} × {0,1,2}`（索引 `0,1,2, 7,8,9, 14,15,16`）
  ```python
  >>> im2col(A, (3, 3)).layout[1]
  (1, (3, 3)):(1, (7, 1))
  ```
- **右侧：`stride_trs=(2, 2)` 空洞卷积（9 个采样点，每隔一个元素采样一次，nine taps, every other element）**
  - 高亮坐标：`{0,2,4} × {0,2,4}`（索引 `0,2,4, 14,16,18, 28,30,32`）
  ```python
  >>> im2col(A, (3, 3),
  ...        stride_trs=(2, 2)).layout[1]
  (1, (3, 3)):(1, (14, 2))
  ```

---

### Slide 56 · Im2col 滑动步幅（Traversal Stride）：对窗口起点施加步幅

![Slide 56：Im2col 滑动步幅对 Mode 0 窗口起点集合的影响](/assets/slides/lecture-114/slide-56.jpg)

**Im2col 遍历步幅：给卷积窗口起点加步幅（Im2col traversal stride · Striding the starts of the stencil）**

结果的 **Mode 0** 表示各滑动窗口的起始位置。在同样的 $7 \times 7$ 激活图上绘制绿色高亮区域：

- **左侧：默认步幅 1（$5 \times 5 = 25$ 个窗口）**
  - 高亮区域：左上 $5 \times 5$ 全部起点（索引 `0..4`, `7..11`, ..., `28..32`）
  ```python
  >>> im2col(A, (3, 3)).layout[0]
  (1, (5, 5)):(49, (7, 1))
  ```
- **右侧：`stride_dhw=(2, 2)`（$3 \times 3 = 9$ 个窗口）**
  - 高亮区域：`{0,2,4} × {0,2,4}` 共 9 个起点（索引 `0,2,4, 14,16,18, 28,30,32`）
  ```python
  >>> im2col(A, (3, 3),
  ...        stride_dhw=(2, 2)).layout[0]
  (1, (3, 3)):(49, (14, 2))
  ```

---

### Slide 57 · Im2col 越界处理与填充（Padding）：基于越界访问器

![Slide 57：通过 OutOfBoundsAccessor 实现零内存开销卷积填充](/assets/slides/lecture-114/slide-57.jpg)

**Im2col 越界与填充：借助 OOB 访问器（Im2col OOB and padding · Via OOB Accessor）**

**复合管线公式**

$$\text{Ptr} \circ [\text{Offset} \leftarrow (N, H, W, C)] \circ \text{Pred}(N, H, W, C) \circ [(n, h, w, c) \leftarrow (M, K)]$$

**`OutOfBoundsAccessor` 源码完整还原**

```python
class OutOfBoundsAccessor(Accessor):
    def __getitem__(self, coord):
        extents = shape(self.tensor)
        # ArithTuple addition is elementwise to any depth, so the origin accumulates
        # into a hierarchical coordinate as readily as a flat one.
        crd = idx2crd(ArithTuple(self.origin) + ArithTuple(coord), extents)
        return self.tensor[crd] if in_bounds(crd, extents) else self.fill
```

**左侧要点翻译**

- 因为 `im2col_coord` 的布局输出的是**坐标**（coordinates）而非扁平内存偏移，访问器可以在实际访存*之前*完成边界检查——这相当于软件层面的 TMA 越界填充（out-of-bounds fill）。
- 填充（Padding）的代价仅为每个元素一次边界比较、**零额外内存占用**，因此带填充的卷积可以直接送入未经任何修改的 `GEMM` 执行。
- 右图 81 个格子中有 **32 个是填充值（占比 40%）**，但内存中**一个都未存储**。

**右侧图示说明**

展示 $3 \times 3$ 图像（元素值 `1..9`）、$3 \times 3$ 卷积核、`pad = 1` 时展开的 $9 \times 9$ Im2col 视图：灰色格子表示越界坐标，读取返回 `fill = 0`，彩色格子读取原始 $3 \times 3$ 特征图对应像素。

---

### Slide 58 · 隐式 GEMM（Implicit GEMM）为何至关重要

![Slide 58：Im2col 显式物化与隐式布局视图的内存放大对比](/assets/slides/lecture-114/slide-58.jpg)

**隐式 GEMM：这很重要（Implicit GEMM · This matters）**

- 业界早已公认：**显式物化（materializing）`im2col` 矩阵是糟糕的策略**，会消耗巨额内存容量与显存带宽。

**内存膨胀对比表**

| 数据形态 | `4x4, 2x2, C=1` | `56x56, 3x3, C=64, pad 1` |
| :--- | :--- | :--- |
| **原始激活（activation）** | `16` | $56 \cdot 56 \cdot 64 = 200{,}704$ |
| **物化 `im2col` 矩阵** | `36`（**2.25x**） | $56 \cdot 56 \cdot 64 \cdot 9 = 1{,}806{,}336$（**9x**） |

- **`im2col` 矩阵本质上只是另一种布局**：
  - 重复的元素读取依然会发生，但全部命中高速缓存（cache）；
  - `im2col` 矩阵布局依然支持**分块（tiled）、置换（permuted）、切片（sliced）**——也就是高性能 GEMM 所需的一切代数操作。
- **核心结论**：**隐式 GEMM 是视图的改变，而不是算法的改变**（The Implicit GEMM is a *change of view*, not a change of algorithm）。

---

## 6. 抽象步长与坐标步长（Coordinate Strides）

### Slide 59 · 章节分隔页：Abstracted Strides（抽象步长）

![Slide 59：章节分隔页 Abstracted Strides](/assets/slides/lecture-114/slide-59.jpg)

章节标题：**Abstracted Strides**（抽象步长）。本节揭示 `Layout` 内部的数学结构——将步长抽象为整数半模（integer-semimodule），并借由坐标步长完备化整个分块与划分代数。

---

### Slide 60 · 布局映射的两阶段分解：坐标映射与索引映射

![Slide 60：Shape 定义坐标映射而 Stride 定义索引映射](/assets/slides/lecture-114/slide-60.jpg)

**布局映射：坐标与索引（Layout Mappings · Coordinates and Indices）**

以布局 `Shape: (4, (2, 2))`、`Stride: (2, (1, 8))` 为例，从一维整数坐标到物理存储索引经历四个等价/递进视图（全为 $4 \times 4$ 网格）：

1. **整数坐标（Integral coordinate, `A(I)`）**：列主序 `0..15`（第 0 列 `0,1,2,3`，第 1 列 `4,5,6,7`，第 2 列 `8,9,10,11`，第 3 列 `12,13,14,15`）。
2. **平坦 ND 坐标（Flat ND coordinate, `A(i, j)`）**：`(0,0)..(3,3)`。
3. **自然坐标（Natural coordinate, `A(i, (j_0, j_1))`）**：将列坐标 $j \in \{0,1,2,3\}$ 拆分为 $(j_0, j_1) \in \{0,1\}\times\{0,1\}$，例如第 0 行为 `0,(0,0)`、`0,(1,0)`、`0,(0,1)`、`0,(1,1)`。
4. **物理存储索引（Physical storage index, `A[k]`）**：按公式 $k = 2i + 1 j_0 + 8 j_1$ 求得偏移矩阵：

| 行 \ 列 | 0 | 1 | 2 | 3 |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 1 | 8 | 9 |
| **1** | 2 | 3 | 10 | 11 |
| **2** | 4 | 5 | 12 | 13 |
| **3** | 6 | 7 | 14 | 15 |

**底部核心结论**

- **Shape 定义坐标映射（Coordinate Mapping）**：
  $$I \iff (i, j) \iff (i, (j_0, j_1))$$
- **Stride 定义索引映射（Index Mapping）**：
  $$(i, (j_0, j_1)) \longrightarrow [k]$$

---

### Slide 61 · Shape 是函数，Stride 也是函数：Layout 是两者的函数复合

![Slide 61：Layout 作为 D 与 S 的函数复合定义](/assets/slides/lecture-114/slide-61.jpg)

**Shape 是函数，Stride 是函数：Layout 是函数复合（Shape is a function, Stride is a function · Layout is a functional composition）**

**数学定义**

$$
\begin{aligned}
\mathbf{L} &= D \circ S \\
S &: \mathbb{Z} \leftrightarrow \mathbb{Z}_S \qquad (\texttt{idx2crd},\ \texttt{crd2idx}) \\
D &: \mathbb{Z}_S \to \mathcal{D} \qquad (\texttt{inner\_product})
\end{aligned}
$$

**PyCuTe 实现代码**

```python
def __call__(self, *crd: Coord) -> StrideScalar:
    return inner_product(idx2crd(crd, self.shape), self.stride)
```

`Shape` 负责将任意兼容坐标双向规约为自然坐标空间 $\mathbb{Z}_S$（`idx2crd`），而 `Stride` 则通过 `inner_product` 将自然坐标映射到目标值域 $\mathcal{D}$。

---

### Slide 62 · 什么是步长（Stride）？它只需要极少的代数公理

![Slide 62：StrideScalar 的最小代数接口要求](/assets/slides/lecture-114/slide-62.jpg)

**什么是步长？其实并不需要太多（What is a Stride? · Doesn't need much）**

内积定义：

$$\operatorname{inner\_product}(c, D) = \sum_i c_i d_i$$

**PyCuTe 实现代码**

```python
def inner_product(a: Coord, b: Stride) -> StrideScalar:
    return sum(x*y for x,y in zip_leaves(a,b))
```

- 一个 `StrideScalar`（步长标量）唯一必须支持的两种运算只有：
  - `*`：与整数坐标做标量乘法（`* by an integer coordinate`）
  - `+`：与其他 `StrideScalar` 做加法（`+ with other StrideScalars`）
- 满足这两条公理的代数结构即**整数半模（integer-semimodule）**，涵盖：
  $$\mathbb{Z},\ \mathbb{Q},\ \mathbb{R},\ \mathbb{Z}^S,\ \mathbb{F}$$
  （整数、有理数、实数、层次化坐标元组空间 $\mathbb{Z}^S$ 以及有限域 $\mathbb{F}$）。

---

### Slide 63 · 坐标步长（Coordinate Strides）：只是另一种 `StrideScalar`

![Slide 63：ArithTuple 整数半模定义与基向量记法对照表](/assets/slides/lecture-114/slide-63.jpg)

**坐标步长：只是又一种 `StrideScalar`（Coordinate Strides · Just another StrideScalar）**

**论文摘录定义**

一个极为有用的整数半模是 $(\mathbb{Z}^S, +, \cdot)$，其中 $\mathbb{Z}^S$ 是所有与形状 $S$ 同构（congruent）的层次整数元组 $\operatorname{HTuple}(\mathbb{Z})$ 的集合。例如，2 阶算术元组的基向量构成一个整数半模：

$$e_0 = (1, 0), \quad e_1 = (0, 1), \quad \mathbb{Z}^{(*,*)} = \{ a \cdot e_0 + b \cdot e_1 \mid a, b \in \mathbb{Z} \}$$

整数数乘与加法按分量定义：

$$a \cdot e_0 + b \cdot e_1 = (a, b)$$

**左下角 Python 交互示例**

```python
>>> ArithTuple(1,2,(3,4)) + (7,8,(9,10))  # Arithmetic tuples
(8,10,(12,14))
>>> E(0) == ArithTuple(1, 0)              # a unit basis element
True
>>> 3*E(0) + 5*E(1)                       # a coordinate sum
(3, 5)
>>> ArithTuple(0, 0) == 0                 # int 0 is the identity, at any depth
True
```

**右侧基向量表示对照表**

| Python 写法 | 展开描述（Description） | 字符串简记（String） |
| :--- | :--- | :--- |
| `E()` | `1` | `1` |
| `E(0)` | `(1, 0, ...)` | `1@0` |
| `E(1)` | `(0, 1, 0, ...)` | `1@1` |
| `E(0, 0)` | `((1, 0, ...), 0, ...)` | `1@0@0` |
| `E(0, 1)` | `((0, 1, 0, ...), 0, ...)` | `1@1@0` |
| `E(1, 0)` | `(0, (1, 0, ...), 0, ...)` | `1@0@1` |
| `E(1, 1)` | `(0, (0, 1, 0, ...), 0, ...)` | `1@1@1` |

---

### Slide 64 · 坐标步长实例：输出坐标的布局与张量

![Slide 64：恒等坐标布局与转置分块坐标布局及 PyCuTe 输出](/assets/slides/lecture-114/slide-64.jpg)

**坐标步长：直接产出坐标的布局与张量（Coordinate Strides · Layouts/Tensors produce coordinates）**

**顶部两幅 $4 \times 8$ 坐标矩阵图示**

- **(a) 恒等坐标布局（Identity Coordinate）**：$(4, 8) : (e_0, e_1)$，元素 $(i, j)$ 的求值结果正是其自身坐标 `(i, j)`，从 `(0,0)` 到 `(3,7)`。
- **(b) 转置分块坐标布局（Transposed Block Coordinate）**：$(4, (4, 2)) : (e_1, (e_0, 6 e_1))$，左半 $4 \times 4$ 块输出转置坐标 `(j, i)`（`(0,0)..(3,3)`），右半 $4 \times 4$ 块沿第二分量平移 $+6$（`(0,6)..(3,9)`）。

**底部 PyCuTe 交互演示还原**

```python
>>> from pycute import *
>>> from pycute.util import *
>>>
>>> A = Tensor(ImplicitAccessor(0), Layout((4,(4,2)), (E(1),(E(0),6*E(1)))))
>>> print_table(A)
{0} o (4, (4, 2)):(1@1, (1@0, 6@1))
+-----+-----+-----+-----+-----+-------+-------+-------+
|  0  | 1@0 | 2@0 | 3@0 | 6@1 | (1,6) | (2,6) | (3,6) |
+-----+-----+-----+-----+-----+-------+-------+-------+
| 1@1 | (1,1) | (2,1) | (3,1) | 7@1 | (1,7) | (2,7) | (3,7) |
+-----+-----+-----+-----+-----+-------+-------+-------+
| 2@1 | (1,2) | (2,2) | (3,2) | 8@1 | (1,8) | (2,8) | (3,8) |
+-----+-----+-----+-----+-----+-------+-------+-------+
| 3@1 | (1,3) | (2,3) | (3,3) | 9@1 | (1,9) | (2,9) | (3,9) |
+-----+-----+-----+-----+-----+-------+-------+-------+
>>>
>>> B = A[2,:]
>>> print_table(B)
{2@1} o ((4, 2),):((1@0, 6@1),)
+-----+-------+-------+-------+-----+-------+-------+-------+
| 2@1 | (1,2) | (2,2) | (3,2) | 8@1 | (1,8) | (2,8) | (3,8) |
+-----+-------+-------+-------+-----+-------+-------+-------+
```

切片 `A[2, :]` 自动把基准偏移 `{2@1}` 吸收进 `ImplicitAccessor`，剩余布局保持为 `((4, 2),):((1@0, 6@1),)`。

---

### Slide 65 · 为何需要坐标布局与坐标张量？

![Slide 65：坐标布局与坐标张量的三大核心用途](/assets/slides/lecture-114/slide-65.jpg)

**为什么需要坐标布局 / 张量？（Why Coordinate Layouts/Tensors?）**

1. **谓词掩码 / 边界检查（Predication）**：
   - 用与数据张量完全相同的方式对 `identity_tensor` 进行分块与划分；
   - 直接将得到的坐标与问题规模边界（problem bounds）做比较，生成越界掩码。
2. **TMA 张量（TMA Tensors）**：
   - Hopper/Blackwell 的 TMA 硬件指令消费的是多维**坐标**，而非指针或扁平地址；
   - 直接通过坐标布局/张量自动生成 TMA 坐标，而无需手工维护坐标计数器。
3. **分块器（Tilers）**：
   - 将坐标布局置于 `composition` 的右侧（RHS），可实现更灵活通用的分块操作——这一点尤为关键……

---

### Slide 66 · 核心寓言：划分等于函数复合加切片

![Slide 66：TVLayout 复合与切片完成线程数据划分的原理图](/assets/slides/lecture-114/slide-66.jpg)

**为什么这很重要？我们需要坐标布局吗？（Why is this important? · Do we need coordinate layouts?）**

**图示解析**

- 顶部为长度为 24 的彩色线性数据数组，颜色（蓝、绿、黄、红）对应 4 个线程（Threads），每线程拥有 6 个值（Values）。
- 左侧构造出线程-值（Thread-Value）二维映射矩阵（4 行 Threads × 6 列 Values）：
  - 线程模态 `Threads`：`((2, 2)) : ((2, 12))`
  - 值模态 `Values`：`((2, 3)) : ((1, 4))`
  - 合并为 2D 布局 `Thr, Val`：`((2, 2), (2, 3)) : ((2, 12), (1, 4))`，其矩阵值如下：
    - 线程 0（蓝）：`0, 1, 4, 5, 8, 9`
    - 线程 1（绿）：`2, 3, 6, 7, 10, 11`
    - 线程 2（黄）：`12, 13, 16, 17, 20, 21`
    - 线程 3（红）：`14, 15, 18, 19, 22, 23`

**右侧核心结论（Moral of the story）**

> 给定一个布局，**划分（partitioning）就是函数复合（composition）后接切片（slicing）**。

```cpp
Tensor tensor        = make_tensor(. . .);
Tensor tv_tensor     = composition(tensor, thr_val);
Tensor thr_subtensor = tv_tensor(tid, _);
```

**底部数据流示意图**

$$(\text{data} \leftarrow \text{coord}) \;\circ\; (\text{coord} \leftarrow (\text{tid}, \text{vid})) \;\Longrightarrow\; (\text{data} \leftarrow (\text{tid}, \text{vid})) \;\Longrightarrow\; (\text{data} \leftarrow \text{vid})$$

最后一步切片固定当前线程 `tid = 1`（高亮绿色整行），直接得到该线程专属的 6 元素局部子张量。

---

### Slide 67 · 二维张量与 TV 布局的复合示例

![Slide 67：4x8 任意数据布局与 8x4 TVLayout 复合示意图](/assets/slides/lecture-114/slide-67.jpg)

本页展示了 $4 \times 8$ 二维数据张量与 $8 \times 4$ 线程-值布局（TVLayout）复合的直观映射过程：

- **左图（`4x8 data`，任意布局）**：4 行 8 列共 32 个逻辑符号，按列主序编号为 `a,b,c,d`, `e,f,g,h`, `i,j,k,l`, `m,n,o,p`, `q,r,s,t`, `u,v,w,x`, `y,z,α,β`, `γ,δ,ε,η`。
- **中图（`8x4 thr-val -> 4x8 1d coord`）**：
  - `Shape ((2, 4), (2, 2))`
  - `Stride ((8, 1), (4, 16))`
  - 将 8 个线程（行 0–7）与每线程 4 个值（列 0–3）映射至 $4 \times 8$ 的 1D 线性坐标（例如线程 0 对应 `0, 4, 16, 20`，线程 1 对应 `8, 12, 24, 28`，以此类推）。
- **右图（复合结果：`8x4 thr-val -> 4x8 data`）**：
  - 线程 0 持有 `[a, e, q, u]`，线程 1 持有 `[i, m, y, γ]`，线程 2 持有 `[b, f, r, v]`，……，线程 7 持有 `[l, p, β, η]`。

---

### Slide 68 · Volta FP16 $8 \times 8 \times 4$ MMA 指令的 TV 布局定义

![Slide 68：SM70_8x8x4_F32F16F16F32_NT MMA Traits 源码与线程值分布图](/assets/slides/lecture-114/slide-68.jpg)

**Volta FP16 $8 \times 8 \times 4$ MMA（`SM70_8x8x4_F32F16F16F32_NT`）**

**左侧 C++ `MMA_Traits` 特化源码完整还原**

```cpp
template <>
struct MMA_Traits<SM70_8x8x4_F32F16F16F32_NT>
{
  using ElementDVal = float;
  using ElementAVal = half_t;
  using ElementBVal = half_t;
  using ElementCVal = float;

  using Shape_MNK = Shape<_8,_8,_4>;

  using ThrID = Layout<Shape <_4, _2>,
                       Stride<_1,_16>>;

  // (T8,V4) -> (M8,K4)
  using ALayout = Layout<Shape <Shape <_4,_2>,_4>,
                         Stride<Stride<_8,_4>,_1>>;

  // (T8,V4) -> (N8,K4)
  using ALayout = Layout<Shape <Shape <_4,_2>,_4>,
                         Stride<Stride<_8,_4>,_1>>;

  // (T8,V8) -> (M8,N8)
  using CLayout = Layout<Shape <Shape <_2, _2,_2>,Shape <_2,_2, _2>>,
                         Stride<Stride<_1,_16,_4>,Stride<_8,_2,_32>>>;
};
```

*(注：原课件中第二个 `ALayout` 为 `BLayout` 的笔误，其注释标明为 `(T8,V4) -> (N8,K4)`。)*

**右侧硬件布局图解**

以三块彩色网格直观画出 8 个参与线程（`T0..T3` 与 `T16..T19`，按 `ThrID = (4,2):(1,16)` 选出）在三个矩阵中的分布：
- **左下（$A$ 矩阵，$8 \times 4$）**：`T0..T3` 占第 0–3 行、每线程沿列持 `V0..V3`；`T16..T19` 占第 4–7 行。
- **右上（$B$ 矩阵，$4 \times 8$）**：`T0..T3` 占第 0–3 列、`T16..T19` 占第 4–7 列，每线程持 `V0..V3`。
- **右下（$C/D$ 累加矩阵，$8 \times 8$）**：每线程交错持有 8 个元素 `V0..V7`（例如 `T0` 持有 `(0,0),(0,1),(2,0),(2,1),(0,4),(0,5),(2,4),(2,5)`）。

---

### Slide 69 · Tiler 与 TVLayout：经典的两步划分法

![Slide 69：利用 Tiler 和 TVLayout 完成两步划分的 PyCuTe 示例](/assets/slides/lecture-114/slide-69.jpg)

**分块器与 TVLayout：划分两步曲（The Tiler and the TVLayout · The partitioning two-step）**

- 对于任意大小的张量 `gC = (M, N)`：
  - **第 1 步（Step 1）**：使用 Tiler 提取出 $8 \times 8$ 子瓦片（subtiles）；
  - **第 2 步（Step 2）**：用 TVLayout 置换该 $8 \times 8$ 瓦片以完成划分。

**右侧图示与定义**

展示 $8 \times 8$ 瓦片被 32 个线程（`T0..T31`）划分，每线程横向持有 2 个相邻元素（`V0, V1`），每行 4 个线程（如第 0 行为 `T0, T1, T2, T3`），共 8 行：
- `Tiler    = (8, 8)`
- `TVLayout = ((4, 8), 2) : ((16, 1), 8)`

**左下角 PyCuTe 交互代码还原**

```python
>>> gC = make_tensor(Layout((96,192), (192,1)), dtype=ctypes.c_float)
>>> gC
Tensor(Array(0x000000000cdafcc0, c_float), (96, 192):(192, 1))
>>>
>>> gC_tiled = zipped_divide(gC, (8,8))
>>> gC_tiled
Tensor(Array(0x000000000cdafcc0, c_float), ((8, 8), (12, 24)):((192, 1), (1536, 8)))
>>>
>>> composition(gC_tiled, (MyTVLayout, None))
Tensor(Array(0x000000000cdafcc0, c_float), (((4, 8), 2), (12, 24)):(((2, 192), 1), (1536, 8)))
```

---

### Slide 70 · 两步划分法的代数表达式

![Slide 70：两步划分法的代数表达式形式](/assets/slides/lecture-114/slide-70.jpg)

本页在 Slide 69 的基础上，于底部给出两步划分法的正式代数表达式（先对 $gC$ 按分块器 $T$ 做逻辑除，再对第 0 模态复合 $(t, v)$、对剩余模态保持恒等 `_`）：

$$(gC \oslash T) \circ \langle (t, v), \_ \rangle$$

---

### Slide 71 · 尝试一步合并：为什么直接写 $gC \oslash (T \circ (t, v))$ 会“炸机”？

![Slide 71：尝试将两步合并为一步逻辑除导致概念困惑](/assets/slides/lecture-114/slide-71.jpg)

本页将 Slide 70 的公式进一步改写为一步操作，右下角配了一台“起火燃烧的笔记本电脑”图标，形象展示传统整数布局代数在此遇到的障碍：

$$gC \oslash (T \circ (t, v))$$

为什么这步化简在纯整数步长体系下会“着火”？因为 $T = (8, 8)$ 是一个 **Shape** 而非普通整数 Layout！下一页将把藏在背后的三个数学难题彻底摊开。

---

### Slide 72 · 数学连环推演（Math Blast）：把两步展开为一步

![Slide 72：两步划分展开为单步逻辑除的代数推导步骤](/assets/slides/lecture-114/slide-72.jpg)

**数学冲击波：一连串问题（Math Blast · A lot of questions）**

图中蓝色方框标出 **Tiler（常为一个 Shape）** $T$，绿色方框标出 **TVLayout** $(t, v)$，尝试进行如下代数化简链条：

$$
\begin{aligned}
&(c \oslash T) \circ \langle (t, v), \_ \rangle \\
=\;& c \circ (T, T^\star) \circ \langle (t, v), \_ \rangle \\
&\quad\text{令 } (t', v') = T \circ (t, v) \\
=\;& c \circ \big((t', v'), (t', v')^\star\big) \\
=\;& c \oslash (t', v')
\end{aligned}
$$

其中 $X^\star$ 表示布局 $X$ 的补布局（complement）。如果上述每一步都良定义，两步划分就能彻底融合成单一的 `zipped_divide(c, (t', v'))`。

---

### Slide 73 · 数学连环追问：三个亟待回答的核心定义

![Slide 73：推演中暴露出的三个核心代数定义问题](/assets/slides/lecture-114/slide-73.jpg)

本页在 Slide 72 的推导链条上，用醒目的深红色标注了三个此前未曾定义的关键追问：

1. 针对 $T^\star$：**……一个 Shape 的补（complement）是什么？**（`... what's the complement of a Shape?`）
2. 针对 $(t', v') = T \circ (t, v)$：**……`composition(Shape, Layout)` 是什么？**（`... what's composition(Shape, Layout)?`）
3. 针对 $(t', v')^\star$：**……那它的补（complement）又是什么？？**（`... what's the complement of that??`）

这三个问题直指传统整数步长表示的盲区——而**坐标步长**（Coordinate Strides）正是解开全部三个谜题的钥匙。

---

### Slide 74 · 坐标步长补全代数：更优雅的 `TVLayout`

![Slide 74：两步划分与基于坐标步长 TVCrdLayout 的一步划分对比](/assets/slides/lecture-114/slide-74.jpg)

**坐标步长完备化了整个代数（Coordinate Strides Complete the Algebra · Better "TVLayout"s）**

左右并排对比旧式两步法与引入坐标步长后的一步法：

**左侧：旧式两步法**
- `Tiler    = (8, 8)`
- `TVLayout = ((4, 8), 2) : ((16, 1), 8)`
- 表达式：$(gC \oslash T) \circ \langle (t, v), \_ \rangle$

```python
>>> gC = make_tensor(Layout((96,192), (192,1)), dtype=ctypes.c_float)
>>> gC
Tensor(Array(0x000000000cdafcc0, c_float), (96, 192):(192, 1))
>>>
>>> gC_tiled = zipped_divide(gC, (8,8))
>>> gC_tiled
Tensor(Array(0x000000000cdafcc0, c_float), ((8, 8), (12, 24)):((192, 1), (1536, 8)))
>>>
>>> composition(gC_tiled, (MyTVLayout, None))
Tensor(Array(0x000000000cdafcc0, c_float), (((4, 8), 2), (12, 24)):(((2, 192), 1), (1536, 8)))
```

**右侧：新式坐标步长一步法**
- `TVLayout = ((4, 8), 2) : ((2@1, 1@0), 1@1)`（直接将 $(t, v)$ 映射到 2D 坐标！）
- 表达式：$gC \oslash (T \circ (t, v))$

```python
>>> gC = make_tensor(Layout((96,192), (192,1)), dtype=ctypes.c_float)
>>> gC
Tensor(Array(0x000000000cdafcc0, c_float), (96, 192):(192, 1))
>>>
>>> TVCrdLayout = composition((8,8), MyTVLayout)
>>> TVCrdLayout
Layout(((4, 8), 2), ((2@1, 1@0), 1@1))
>>>
>>> zipped_divide(gC, TVCrdLayout)
Tensor(Array(0x000000000cdafcc0, c_float), (((4, 8), 2), (12, 24)):(((2, 192), 1), (1536, 8)))
```

两者输出完全一致：`(((4, 8), 2), (12, 24)) : (((2, 192), 1), (1536, 8))`，但右侧用单一的 `TVCrdLayout` 与一次 `zipped_divide` 就彻底统一了 Tiler 和 TVLayout。

---

### Slide 75 · 与坐标布局的复合：本质上就是选择模态

![Slide 75：与坐标布局复合规约为单模态整数基例的公式与代码](/assets/slides/lecture-114/slide-75.jpg)

**与坐标布局复合：只是选择模态（Composition with Coordinate Layouts · Just selects modes）**

当布局 $\mathbf{B}$ 的步长是一个缩放后的基向量 $a \cdot e_i$ 时（引用自白皮书 Whitepaper §3.3.2）：

$$\mathbf{A} \circ \mathbf{B} = \mathbf{A} \circ (a \cdot e_i) \circ s = \mathbf{A}_i \circ a \circ s = \mathbf{A}_i \circ \mathbf{B}'$$

……瞬间坍缩（collapses）回 1 阶整数布局复合的基本情形（base case）！

**PyCuTe 交互示例**

```python
>>> A = Layout((4, 5), (5, 1))
>>> composition(A, Layout(4, E(0)))    # pick mode 0（选中模态 0）
Layout(4, 5)
>>> composition(A, Layout(5, E(1)))    # pick mode 1（选中模态 1）
Layout(5, 1)
>>> composition(A, Layout(2, 2*E(0)))  # pick mode 0, stride 2（选中模态 0，步幅 2）
Layout(2, 10)
```

---

### Slide 76 · 什么是 Shape？Shape 从始至终都是坐标布局

![Slide 76：Shape 等价于恒等坐标布局的统一恒等式与演示](/assets/slides/lecture-114/slide-76.jpg)

**什么是 Shape？Shape 自始至终都是坐标布局（What are Shapes? · Shapes were coordinate layouts the whole time）**

核心恒等式：

$$(4, 8) \;\equiv\; \langle 4, 8 \rangle \;\equiv\; (4{:}1,\ 8{:}1) \;\equiv\; (4, 8){:}(e_0, e_1)$$

- 一个形状的作用（`idx2crd`）与对应的恒等坐标布局的作用完全等价。

**PyCuTe 交互验证代码**

```python
>>> tiler_to_layout((4, 5))                              # (4,5)
Layout((4, 5), (1@0, 1@1))
>>> tiler_to_layout((Layout(4, 1), Layout(5, 1)))        # (4:1,5:1)
Layout((4, 5), (1@0, 1@1))
>>> tiler_to_layout(Layout((4,5), (E(0), E(1))))         # (4,5):(1@0,1@1)
Layout((4, 5), (1@0, 1@1))

>>> zipped_divide(Layout((40,40),(42,1)), (4, 5))
Layout(((4, 5), (10, 8)), ((42, 1), (168, 5)))
>>> zipped_divide(Layout((40,40),(42,1)), (Layout(4, 1), Layout(5, 1)))
Layout(((4, 5), (10, 8)), ((42, 1), (168, 5)))
>>> zipped_divide(Layout((40,40),(42,1)), Layout((4,5), (E(0), E(1))))
Layout(((4, 5), (10, 8)), ((42, 1), (168, 5)))
```

无论是直接传元组 Shape `(4, 5)`、按模态分块器 `(Layout(4, 1), Layout(5, 1))`，还是显式坐标布局 `Layout((4, 5), (E(0), E(1)))`，`tiler_to_layout` 均将其规范化为同一个坐标布局 `Layout((4, 5), (1@0, 1@1))`，`zipped_divide` 的输出完全一致。

---

### Slide 77 · 坐标步长对布局代数的完整支持矩阵

![Slide 77：整数步长 Z 与坐标步长 Z^S 的代数运算支持矩阵](/assets/slides/lecture-114/slide-77.jpg)

**坐标步长补全了代数：全面支持（Coordinate Strides Complete the Algebra · Full Support）**

下表汇总了整数步长 $\mathbb{Z}$ 与坐标步长 $\mathbb{Z}^S$ 对全部核心代数运算的支持情况（两者均实现全覆盖支持）：

| 代数运算（Operation） | 整数步长 $\mathbb{Z}$ | 坐标步长 $\mathbb{Z}^S$ |
| :--- | :---: | :---: |
| `coalesce` | 支持 | 支持 |
| `RHS composition(A, B)`（作为复合右操作数） | 支持 | 支持 |
| `LHS composition(A, B)`（作为复合左操作数） | 支持 | 支持 |
| `complement` | 支持 | 支持 |
| `logical_divide / product` | 支持 | 支持 |
| `right_inverse` | 支持 | 支持 |
| `left_inverse` | 支持 | 支持 |
| `coshape` | 支持 | 支持 |

---

### Slide 78 · 可表示集合的演进：纳入坐标步长

![Slide 78：可表示集合维恩图扩展至 coordinate strides](/assets/slides/lecture-114/slide-78.jpg)

**可表示集合？（The representable set? · Coordinate strides...）**

维恩图进一步扩张，呈现出三层嵌套包含关系（从内向外）：
1. **flat strides**（平坦步长，深蓝小椭圆）
2. **hierarchical strides**（层次化整数步长，亮蓝椭圆）
3. **coordinate strides**（坐标步长，浅蓝大椭圆，包裹层次化步长）

最外层浅蓝云朵的右上角仍留有问号 `?`——还有哪些重要的硬件布局尚未被囊括进来？

---

### Slide 79 · 自定义步长（Bring Your Own Stride）：只需 `+` 和 `*`

![Slide 79：自定义模算术步长 Zmod 实现代码](/assets/slides/lecture-114/slide-79.jpg)

**自带步长：只要实现 `+` 和 `*`（Bring Your Own stride · Just `+` and `*`）**

演示如何仅用十几行 Python 代码定义一个自定义步长标量 `Zmod`（整数模 $n$ 环，可用于环形缓冲区或循环卷积的余域）：

```python
class Zmod(StrideScalar):
    """Integers mod n: the codomain of a ring buffer, or a circular convolution."""
    def __init__(self, v, n):
        self.v, self.n = v % n, n

    def __add__(self, other):
        if other == 0: return self                    # int 0 is the identity
        if isinstance(other, Zmod) and self.n == other.n:
            return Zmod(self.v + other.v, self.n)
        return NotImplemented
    __radd__ = __add__

    def __mul__(self, other):
        if not is_int(other): return NotImplemented
        return Zmod(self.v * other, self.n)
    __rmul__ = __mul__
```

---

### Slide 80 · 抽象步长即插即用：回绕偏移与符号步长

![Slide 80：Zmod 环形回绕布局网格与 SymPy 符号步长示例](/assets/slides/lecture-114/slide-80.jpg)

**而且（大量功能）直接就能跑起来（And (a lot) just runs · Abstracted strides）**

**顶部图示：回绕偏移（Offsets that wrap）**

布局 `(4, 6) : (Zmod(1, 8), Zmod(3, 8))` 生成的 $4 \times 6$ 模 8 偏移矩阵（彩色高亮不同偏移值 `0..7`）：

| 行 \ 列 | 0 | 1 | 2 | 3 | 4 | 5 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 3 | 6 | 1 | 4 | 7 |
| **1** | 1 | 4 | 7 | 2 | 5 | 0 |
| **2** | 2 | 5 | 0 | 3 | 6 | 1 |
| **3** | 3 | 6 | 1 | 4 | 7 | 2 |

**符号步长（Symbolic strides）同样免费获得 — `sympy.Expr`**

- 可直接作为未知或动态值的符号占位符：

```python
L = Layout((4, 8), (1, m))
L(2,3)  =>  3*m + 2
```

---

## 7. Swizzle 统一理论：有限域 $\mathbb{F}_2$ 步长、半线性矩阵与完备性

### Slide 81 · 章节分隔页：All about Swizzles（深入解析 Swizzle）

![Slide 81：章节分隔页 All about Swizzles](/assets/slides/lecture-114/slide-81.jpg)

章节标题：**All about Swizzles**（深入解析 Swizzle）。本节回顾 CuTe 中 Swizzle 的演进历史（PISL 到 PDSL），并展示如何借助有限域 $\mathbb{F}_2$ 步长彻底统一 Swizzle、线性布局（Linear Layouts）与经典 BCP/BMMC 位矩阵理论。

---

### Slide 82 · Swizzle 演进史（一）：位置无关 Swizzle（PISL）

![Slide 82：Swizzle 演进史 PISL 复合布局形式](/assets/slides/lecture-114/slide-82.jpg)

**Swizzle 演进史：PISL、PDSL 与现在（History of Swizzles · PISL, PDSL and Now）**

- 第一代 Swizzle 采用 `ComposedLayout` 复合形式：
  $$\text{Swizzle}\langle B, M, S \rangle \circ \text{Offset} \circ \text{Layout}$$
- `Swizzle` 相对通用地“混合（mixes）”余域偏移量；
- 底层的 `Layout` 仍然支持分块（tiling）、置换（permutation）、切片（slicing）等操作，因此整个复合表达式依然可以进行代数变换；
- 在某些特定场景下可以化简回“普通布局（normal layout）”；
- **局限**：如果不做专门的特判处理，求逆（inverses）、作为复合右操作数（RHS composition）等运算都会失败。
- 张量随后将其绑定到一个访问器（Accessor）：
  $$\text{Pointer} \circ (\text{Swizzle}\langle B, M, S \rangle \circ \text{Offset} \circ \text{Layout})$$
- 这就是所谓的**位置无关 Swizzle**（position-independent swizzle, PISL）布局/张量——异或混淆发生在相对偏移上，与基指针位置无关。

---

### Slide 83 · Swizzle 演进史（二）：位置相关 Swizzle（PDSL）与等价条件

![Slide 83：Swizzle 演进史 Hopper WGMMA 与 PDSL 形式](/assets/slides/lecture-114/slide-83.jpg)

**Swizzle 演进史：PISL、PDSL 与现在（History of Swizzles · PISL, PDSL and Now）**

- 随后 **Hopper WGMMA** 架构登场：
  - TMA 和 MMA 硬件指令自身就能“理解” Swizzle……但硬件究竟是怎么做的？
- 关键顿悟在于：**硬件直接对物理地址（指针）本身执行 Swizzle**！
  - 因此张量模型转而采用带 Swizzle 的指针（swizzled-pointer）：
    $$(\text{Swizzle}\langle B, M, S \rangle \circ \text{Pointer}) \circ \text{Layout}$$
- 这就是**位置相关 Swizzle**（position-dependent swizzle, PDSL）布局/张量：
  - 它保有常规 `Layout`，因而拥有完整的代数支持，只是修改了访问器；
  - 基于描述符（Descriptor-based）的硬件指令（如 TMA / WGMMA）非常喜欢这种形式；
  - 线程独立访存（Thread-independent accesses）则不喜欢——每次解引用都要重新计算 Swizzle，且在指针未知时无法做编译期化简。
- **PISL 与 PDSL 的互转条件**：仅当指针/偏移满足充分对齐（sufficiently aligned），能够证明 Swizzle 与指针满足交换律时，两者才能等价转换：
  $$\text{Swizzle}\langle B, M, S \rangle \circ \text{Pointer} == \text{Pointer} \circ \text{Swizzle}\langle B, M', S \rangle$$

---

### Slide 84 · 可表示集合的挑战：“Linear Layouts” 孤岛

![Slide 84：可表示集合维恩图中的 Linear Layouts 区域](/assets/slides/lecture-114/slide-84.jpg)

**可表示集合？（The representable set?）**

在之前的维恩图（右侧三层嵌套：`flat strides` $\subset$ `hierarchical strides` $\subset$ `coordinate strides`）的左侧，新出现了一个独立的亮蓝色椭圆：**"Linear Layouts"（线性布局）**——以 Triton 等系统为代表的、基于 $\mathbb{F}_2$ 位矩阵的布局族。它似乎游离在传统整数/坐标步长体系之外，能否用统一的步长抽象将两者打通？

---

### Slide 85 · $\mathbb{F}_2$ 步长：在布局求值内部直接完成位混合

![Slide 85：有限域 F2 整数半模定义与 PyCuTe 运算示例](/assets/slides/lecture-114/slide-85.jpg)

**$\mathbb{F}_2$ 步长：在布局求值内部完成混合（F2 Strides · Mixing within a Layout evaluation）**

**论文摘录（Whitepaper §2.3.1）**

> 模 2 算术构成的有限域 $\mathbb{F}_2 = (0, 1, \text{XOR}, \text{AND})$ 是一个整数半模（integer-semimodule）。

**PyCuTe 交互示例还原**

```python
>>> F2(1) + F2(8)                  # XOR（按位异或：0b0001 ^ 0b1000 = 0b1001 = 9）
F9
>>> F2(3) + F2(3)                  # every element is its own inverse（每个元素都是自身的加法逆元）
F0
>>> 3 * F2(3)                      # carry-less: 3 ^ 6 = 5, not 9（无进位乘法：0b11 * 0b11 = 0b11 ^ 0b110 = 0b101 = 5）
F5
>>> divmod(F2(0b1011), 0b11)       # polynomial long division（F2 多项式长除法）
(F6, F1)
```

---

### Slide 86 · $\mathbb{F}_2$ 与共享内存（SMEM）Bank 冲突消除：Swizzle 即 $\mathbb{F}_2$ 布局

![Slide 86：普通布局与 F2 步长布局消除 8x8 SMEM Bank 冲突的对比](/assets/slides/lecture-114/slide-86.jpg)

**$\mathbb{F}_2$ 与 SMEM Bank 冲突：Swizzle（F2 and SMEM Bank Conflicts · Swizzles）**

顶部三幅 $8 \times 8$ 共享内存网格按偏移模 8 对应 8 种颜色（代表 8 个 SMEM Bank）：

1. **左图：常规行主序 `(8, 8) : (8, 1)`**
   - 每一行覆盖全部 8 种颜色（8 个 Bank），但**每一列全部是同一种颜色**（例如第 0 列为 `0, 8, 16, 24, 32, 40, 48, 56`），按列访问触发 8 路冲突：**`column -> 1 bank`**（红字警示）。
2. **中图：列主序 Swizzle `(8, 8) : (F2(1), F2(9))`**
   - 其中 $9 = (1001)_2 = 8 \oplus 1$，因此 $(i, j) \mapsto i \oplus (j \ll 3) \oplus j$（偏移以 `F0..F63` 标示）。无论按行还是按列访问，8 个元素恰好均匀分散到全部 8 种颜色：**`row & col -> 8 banks`**（绿字无冲突）。
3. **右图：行主序 Swizzle `(8, 8) : (F2(9), F2(1))`**
   - 同理实现横竖双向无 Bank 冲突：**`row & col -> 8 banks`**。

**底部核心结论**

- 不需要 `Swizzle<B, M, S>`。不需要 `ComposedLayout`。不需要任何特殊情况处理。
- **Swizzle 本质上就是一个步长恰好取自 $\mathbb{F}_2$ 的普通 Layout。**

---

### Slide 87 · 半线性性（Semilinearity）：一切布局皆为广义矩阵-向量乘积

![Slide 87：布局半线性性与三种步长对应的矩阵乘积形式 Table 1](/assets/slides/lecture-114/slide-87.jpg)

**半线性性：一切都是矩阵乘积（Semilinearity · Everything is a Matrix-product）**

在自然坐标（natural coordinates）$\tilde{c}$ 下，布局求值是线性的：

$$\mathbf{L}(c) = (D \circ S)(c) = d \cdot \tilde{c}, \qquad \mathbf{L}(\alpha \tilde{c}_0 + \beta \tilde{c}_1) = \alpha \mathbf{L}(\tilde{c}_0) + \beta \mathbf{L}(\tilde{c}_1)$$

因此 $d \cdot \tilde{c}$ 本质上是一个**广义矩阵-向量乘积（generalized matrix-vector product）** $r = \mathbf{D}\,\tilde{c}$。

**Table 1：布局及其关联线性形式（Layouts and their associated linear forms）**

| 布局 $\mathbf{L}$ | 线性形式 $r = \mathbf{D}\,\tilde{c}$ | 说明（Comment） |
| :--- | :--- | :--- |
| $((2, 2), (4, 2)) : ((1, 8), (2, 16))$ | $r = \begin{bmatrix} 1 & 8 & 2 & 16 \end{bmatrix} \begin{bmatrix} \tilde{c}_0 \\ \tilde{c}_1 \\ \tilde{c}_2 \\ \tilde{c}_3 \end{bmatrix}$ | 整数步长构成 $1 \times n$ 整数 $\mathbb{Z}$-矩阵的各列 |
| $(4, (4, 2)) : (e_1, (e_0, 6 e_1))$ | $\begin{bmatrix} r_0 \\ r_1 \end{bmatrix} = \begin{bmatrix} 0 & 1 & 0 \\ 1 & 0 & 6 \end{bmatrix} \begin{bmatrix} \tilde{c}_0 \\ \tilde{c}_1 \\ \tilde{c}_2 \end{bmatrix}$ | 坐标步长构成 $m \times n$ 整数 $\mathbb{Z}$-矩阵的各列 |
| $(4, 4) : (f_1, f_5) \equiv ((2, 2), (2, 2)) : ((f_1, f_2), (f_5, f_{10}))$ | $\begin{bmatrix} r_0 \\ r_1 \\ r_2 \\ r_3 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} \tilde{c}_0 \\ \tilde{c}_1 \\ \tilde{c}_2 \\ \tilde{c}_3 \end{bmatrix}$ | 二进制步长构成 $m \times n$ 有限域 $\mathbb{F}_2$-矩阵的各列 |

---

### Slide 88 · $\mathbb{F}_2$ 位矩阵与 `coalesce` 自动合并

![Slide 88：F2 布局的二进制矩阵列分解与 coalesce 等价验证](/assets/slides/lecture-114/slide-88.jpg)

**$\mathbb{F}_2$ 矩阵：一切都是矩阵乘积（The F2 Matrix · Everything is a Matrix-product）**

**等价关系与 $4 \times 4$ $\mathbb{F}_2$ 矩阵**

$$(4, 4){:}(f_1, f_5) \;\equiv\; ((2, 2), (2, 2)){:}((f_1, f_2), (f_5, f_{10}))$$

$$\begin{bmatrix} r_0 \\ r_1 \\ r_2 \\ r_3 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 1 & 0 \\ 0 & 1 & 0 & 1 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} \tilde{c}_0 \\ \tilde{c}_1 \\ \tilde{c}_2 \\ \tilde{c}_3 \end{bmatrix}$$

**PyCuTe 交互验证代码**

```python
>>> L1 = Layout((4, 4), (F2(1), F2(5)))
>>> L2 = Layout(((2, 2), (2, 2)), ((F2(1), F2(2)), (F2(5), F2(10))))
>>> [int(L1(i)) for i in range(16)] == [int(L2(i)) for i in range(16)]
True
>>> coalesce(L2) == L1                       # not just the same map -- the same layout
True
>>> [int(L1(i)) for i in range(16)]
[0, 1, 2, 3, 5, 4, 7, 6, 10, 11, 8, 9, 15, 14, 13, 12]
```

- 直接从细化布局的步长读出二进制矩阵各列（LSB 在上）：$f_1 = (1,0,0,0)^T$、$f_2 = (0,1,0,0)^T$、$f_5 = (1,0,1,0)^T$、$f_{10} = (0,1,0,1)^T$。
- `coalesce` 无需额外改造即可直接工作——不仅映射函数一致，合并后的布局对象本身完全相等。

---

### Slide 89 · $\mathbb{F}_2$ 布局求逆：就是矩阵求逆

![Slide 89：F2 布局的 right_inverse 规则与六组典型求逆算例](/assets/slides/lecture-114/slide-89.jpg)

**$\mathbb{F}_2$ 布局求逆：就是矩阵求逆（F2 Layout Inverses · Just matrix inverse）**

`right_inverse(A)` 是满足 `A(R(i)) == i` 的最大单射布局 `R`，通过沿每个余域坐标轴追踪其步长链条构造而成。

**源码注释摘录（`algebra.py`, `right_inverse`）**

> 在 $\mathbb{F}_2$ 上，一个步长还可以额外携带已被覆盖模态所张成的任意位分量，因为对这些位做异或（XOR）只会置换它们而不会引发碰撞，因此 Swizzle 布局同样可逆。

**典型 $\mathbb{F}_2$ 布局求逆对照表**

| 布局（Layout） | 右逆（`right_inverse`） | 解读（Reading） |
| :--- | :--- | :--- |
| `(8, 8) : (F1, F9)` | `(8, 8) : (F1, F9)` | 自身就是自己的逆（对合，self-inverse） |
| `(4, 4) : (F1, F5)` | `(4, 4) : (F1, F5)` | $4 \times 4$ Swizzle 同样自逆 |
| `(8, 8) : (F9, F1)` | `(8, 8) : (F8, F9)` | 转置版本：依然双射，但不再自逆 |
| `(4, (4, 3)) : (F1, (F5, F16))` | `(4, 4, 3) : (F1, F5, F16)` | 论文 Fig 6：双射（包含非 2 次幂维度 3），层次被展平 |
| `(8, 8) : (F1, F13)` | `8 : F1` | `4 * F13` 溢出了 `F8` 张开的域，步长链在此终止 |
| `(4, 4) : (F1, F1)` | `4 : F1` | 非单射：16 个输入仅产生 4 个不同像值 |

- **底部注记**：该过程依赖 $\mathbb{F}_2$ 上的 `idx2crd` 分解：
  ```python
  idx2crd(F2(0b10110), (4, 8))  =>  (F2, F5)
  ```
  （低 2 位 `0b10 = F2` 对应尺寸 4，高 3 位 `0b101 = F5` 对应尺寸 8）。

---

### Slide 90 · 文献渊源：这就是经典的 BCP / BMMC 与线性代数对应

![Slide 90：F2 布局与 BCP/BMMC 及线性代数概念的深层对应表](/assets/slides/lecture-114/slide-90.jpg)

**这就是 BCP / BMMC（This is BCP / BMMC · Existing literature）**

$\mathbb{F}_2$ 线性形式正是计算机体系结构与并行计算领域的经典索引变换：
- **BCP**：Bit Permute Complement（位内置换补）
- **BMMC**：Bit Matrix Multiply Complement（位矩阵乘补）
- 相关文献：Edelman 等人、Cormen（*Introduction to Algorithms* 作者之一关于外存置换的经典工作），以及近期 Philippe Tillet 面向 SIMT GPU 提出的 *Linear Layouts*。

**这种对应远不止于表示形式，而是深入整个代数体系**

| 布局代数（Layout algebra） | 线性代数（Linear algebra） |
| :--- | :--- |
| `composition`（复合） | 矩阵乘法（matrix multiplication） |
| `right_inverse` / `left_inverse`（右逆 / 左逆） | Moore–Penrose 伪逆（Moore–Penrose pseudo-inverses） |
| `complement`（求补） | 基的扩充 / 补全（completing a basis） |
| `logical_divide` / `logical_product`（逻辑除 / 逻辑积） | 矩阵分解（factorization） |

---

### Slide 91 · 可表示集合：2 的幂次 $\mathbb{F}_2$ 布局同构于 Linear Layouts

![Slide 91：层次化 F2 步长严格包含 Linear Layouts 的集合关系图](/assets/slides/lecture-114/slide-91.jpg)

**可表示集合？2 的幂次 $\mathbb{F}_2$ 布局与 Linear Layouts 同构（The representable set? · Power-of-2 F2 Layouts are isomorphic to Linear Layouts）**

维恩图左侧展示了两者的严格包含关系：
- **"Linear Layouts"** 椭圆完全被包含在更大的 **hierarchical F2 strides（层次化 $\mathbb{F}_2$ 步长）** 椭圆内部——因为层次化 $\mathbb{F}_2$ 布局不仅覆盖全部 2 的幂次线性布局，还天然支持非 2 的幂次形状（如 Slide 89 的 `(4, (4, 3))`）；
- 右侧保留着 **flat strides** 小椭圆，等待与左侧合并全景。

---

### Slide 92 · 可表示集合全景：$\mathbb{F}_2$ 步长与整数/坐标步长的交汇

![Slide 92：hierarchical F2 strides 与 coordinate/hierarchical/flat strides 的全景交集图](/assets/slides/lecture-114/slide-92.jpg)

**可表示集合？坐标步长……（The representable set? · Coordinate strides...）**

本页将左右两大体系合并到同一张维恩图中：
- 左侧大椭圆为 **hierarchical F2 strides**（内含 **"Linear Layouts"**）；
- 右侧大椭圆为 **coordinate strides**（内含 **hierarchical strides** 与 **flat strides**）；
- 两个大椭圆在中部交汇重叠（例如纯 2 的幂次位拼接布局既属于层次化整数步长也属于 $\mathbb{F}_2$ 步长）；
- 最外层浅蓝云朵右上角仍有一个问号 `?`——怎样才能填满整片云朵（所有有限域函数）？

---

### Slide 93 · 布局的完备性（Completeness）：以部分代数为代价覆盖全部函数

![Slide 93：CuTe 复合布局完备性定理与代数操作权衡](/assets/slides/lecture-114/slide-93.jpg)

**布局是完备的，但会牺牲一部分代数性质（Layouts are Complete · But sacrifice some of the algebra）**

**论文第 2.4.3 节 *Completeness* 定理完整翻译**

定义在有限域 $\mathbb{Z}_N$ 上且满足 $f(0) = 0$ 的**任意**函数 $f$，都可以表示为有限个 CuTe 布局序列的函数复合。这意味着 CuTe 布局在函数复合运算下构成一个**生成集（generating set）**。任意此类函数 $f$ 均可写成如下复合序列：

$$f \;\equiv\; (2, 2, 2, \dots) : \big(f(1), f(2), f(3), \dots\big) \;\circ\; (3, 1):(1, 4) \;\circ\; (4, 1):(1, 6) \;\circ\; \cdots \;\circ\; (N - 1, 1):(1, 2(N - 2))$$

对于任意 $i \in \mathbb{Z}_N \setminus \{0\}$，最右侧的 $N - 3$ 个布局将整数 $i$ 逐次映射到独热二进制编码 $2^{i - 1}$，最左侧的布局再将 $2^{i - 1}$ 映射到任意目标值 $f(i)$。（注：此处中间布局求值使用的是扩展定义域 $\mathbb{Z}$ 而非有界定义域 $\mathbb{Z}_N$。）

**工程权衡要点**

- 这类复合序列就是所谓的 **`ComposedLayout`**（复合布局）。
- **一般而言丧失的代数运算**：
  - 无补布局（No complement，因此失去左侧逻辑积 LHS product 与右侧逻辑除 RHS divide）；
  - 无逆布局（No inverses）。
- **但依然完整保留的代数运算**：
  - 分块（Tiling，即左侧逻辑除 LHS divide）；
  - 置换（Permutation，即复合 composition）；
  - 切片（Slicing）。

---

### Slide 94 · 可表示集合最终全景：Composed Layouts 覆盖所有函数

![Slide 94：Composed Layouts 填满所有函数全集的最终维恩图](/assets/slides/lecture-114/slide-94.jpg)

**可表示集合？全部函数（The representable set? · All functions）**

浅蓝云朵右上角的问号彻底消失，整片云朵正式命名为 **Composed Layouts**——至此完整刻画了 CuTe 布局表示谱系的四级全貌：
- **flat strides** $\subset$ **hierarchical strides** $\subset$ **coordinate strides**
- **"Linear Layouts"** $\subset$ **hierarchical F2 strides**（与前者相交）
- 最外层 **Composed Layouts** 完备覆盖一切可计算有限域索引映射函数。

---

### Slide 95 · 可容许性（Admissibility）边界：各项代数运算的成立前提

![Slide 95：Z、Z^S 与 F2^m 三种步长体系的代数运算可容许性对照表](/assets/slides/lecture-114/slide-95.jpg)

**可容许性：并非所有功能都已支持（Admissibility · Not everything is in yet）**

本表精确列出十项核心布局代数运算在整数步长 $\mathbb{Z}$、坐标步长 $\mathbb{Z}^S$ 与有限域步长 $\mathbb{F}_2^m$ 下的支持状态及背后的数学前提条件：

| 代数运算（Operation） | $\mathbb{Z}$ | $\mathbb{Z}^S$ | $\mathbb{F}_2^m$ | 所需前提条件（What it needs） |
| :--- | :---: | :---: | :---: | :--- |
| `coalesce` | ✓ | ✓ | ✓ | 仅需叶节点支持 `+` 与 `*` |
| `make_layout` (*concatenate*) | ✓ | ✓ | ✓ | 所有子布局属于**同一个**半模 |
| `coshape` | ✓ | ✓ | ✓ | 单调加法 `+`，或提供 `_coshape_bound` |
| `right_inverse` | ✓ | ✓ | ✓ | 单射性（XOR 赋予了*额外的*无冲突空间） |
| `logical_divide` | ✓ | ✓ | ✓ | 只对**分块器**（tiler）求补，不对 `A` 求补 |
| `composition(A, B)` — LHS `A` | ✓ | ✓ | ✓ | `A` 的步长仅被缩放和相加 |
| `composition(A, B)` — RHS `B` | ✓ | ✓ | ✗ | `B` 的步长必须整除 `A` 的形状 |
| `complement` | ✓ | ✓ | ✗ | 值域（像集）上存在**全序（total order）** |
| `logical_product` | ✓ | ✓ | ✗ | 需要对 `A` 求补 |
| `left_inverse` | ✓ | ✓ | ✗ | 步长商必须是整数 |

---

## 8. 前沿研究与未来路线图

### Slide 96 · 章节分隔页：Ongoing Research（进行中的研究）

![Slide 96：章节分隔页 Ongoing Research](/assets/slides/lecture-114/slide-96.jpg)

章节标题：**Ongoing Research**（进行中的研究）。本节介绍混合步长布局（Mixed-stride Layouts）以及 PyCuTe 的后续开发计划。

---

### Slide 97 · 混合步长布局（Mixed-stride Layouts）：已经可运行

![Slide 97：ArithTuple 承载 F2 与整数混合步长的交互示例](/assets/slides/lecture-114/slide-97.jpg)

**混合步长布局：已能工作（Mixed-stride Layouts · Already function）**

**PyCuTe 交互示例还原**

```python
>>> L = Layout((8, 8), (F2(3) * E(0), 7 * E(1)))
>>> L
Layout((8, 8), (F3@0, 7@1))
>>> L(2, 3)
(F6,21)                            # axis 0 carry-less 2*3, axis 1 an ordinary 3*7
                                   # 轴 0 执行无进位乘法 2*3 = F6，轴 1 执行普通整数乘法 3*7 = 21
```

**核心要点**

- `ArithTuple`（坐标步长）内部可以容纳**任意类型**的标量，并将运算分发给对应标量各自的代数系统。
- 两种不同类型的步长（如 `F2` 与 `int`）不能直接相加，但它们可以通过这种**乘积类型**（product type）在同一个布局的不同坐标轴上和谐共存。
- 许多代数运算在混合步长下会受限失败；
  - 但**左复合（LHS composition，即分块 tiling、置换 permutation、切片 slicing）始终可用**。

---

### Slide 98 · 后续路线图（Coming Soon / IOUs）

![Slide 98：PyCuTe 后续开发路线图 Coming Soon](/assets/slides/lecture-114/slide-98.jpg)

**即将推出（Coming Soon · IOUs）**

- 持续推进布局代数、$\mathbb{F}_2$ 步长与 Swizzle 理论及实现开发；
- **`GEMM` 算法教程**：包含 `CONV` 以及 `im2col` / `stencil_divide` 参考实现；
- **SMEM 求解器（SMEM Solver）**：给定两个 `TVLayout`（例如分别对应写入与读取共享内存的寄存器线程-值布局），自动求解最优的无冲突 SMEM 布局；
- **生态集成（Integrations）**：
  - `CuTeDSL + PyCuTe` 完整实战示例；
  - `cuda.lang` 编译期元编程集成；
- **C++ 参考实现？（C++ reference implementation?）**

---

### Slide 99 · 结束页

![Slide 99：NVIDIA 结尾视觉页](/assets/slides/lecture-114/slide-99.jpg)

本页为讲座结尾视觉收束页（无正文文字，延续 NVIDIA 绿波纹主视觉），至此 GPU MODE 第 114 讲 *CuTe -- CUDA Tensors (PyCuTe)* 全部 99 页幻灯片讲解完毕。
