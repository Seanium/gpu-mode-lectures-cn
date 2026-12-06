本讲由 NVIDIA 首席研究科学家（Principal Research Scientist）、CuTe 核心作者 Cris Cecka 主讲，系统阐述 CUDA 张量抽象库 **CuTe**（CUDA Tensors）的演进背景、CUTLASS 4.0 Python DSL、布局表示与布局代数、层次化多模态张量折叠、泛型 `copy` 与 `gemm` 算法、基于函数复合与切片的 TV-Layout 分区机制，以及跨代 GPU 硬件的 `MMA_Atom` / `TiledMMA` / `ThrMMA` 分层抽象体系。

---

## 一、背景、CUTLASS 生态与 CUTLASS 4.0 Python DSL（Slides 01–09）

### Slide 01 · 封面：CuTe — CUDA Tensors

![Slide 01：CuTe — CUDA Tensors 封面](/assets/slides/lecture-057/slide-01.jpg)

- **标题**：CuTe — CUDA Tensors
- **主讲人**：Cris Cecka，首席研究科学家（Principal Research Scientist）
- **机构**：NVIDIA

---

### Slide 02 · CuTe 的诞生与演进历程

![Slide 02：CuTe 的诞生与演进历程](/assets/slides/lecture-057/slide-02.jpg)

**主标题**：CuTe 发展史（CuTe History）  
**副标题**：CuTe 的萌芽与成熟（CuTe baby and CuTe maturity）

**左侧演进脉络**：
- **FFT 研究阶段（FFT Research）**
  - 面向张量缩并（tensor contractions）的 BLAS 扩展接口探索。
- **低秩机器学习研究（Low-rank ML research）**
  - 核心追问：“我需要更多张量缩并算子，而张量缩并本质上就是 GEMM，为什么实现起来如此困难？”
- **与 cuTensor 团队合作 — Paul Springer**
  - 在工程实践中遭遇 **CUTLASS 2.x** 的严重维护与表达痛点。
- **“这本来不该这么难”（"Oh, this shouldn't be hard."）**
  - 横跨 Volta、Ampere、Hopper 三代架构；
  - StreamK 调度算法 — Mohammad Osama；
  - Tensor Core 硬件编程；
  - 逼近硬件光速（Speed-of-Light, SoL）的通用张量缩并（GETT）。
- **CUTLASS 3.x — Vijay Thakkar**
  - 全面支撑 Hopper 与 Blackwell 架构；
  - 原生集成 TMA（Tensor Memory Accelerator）。

**右侧图示说明**：
- **右上**：快速多极子方法（FMM）的源树（Source Tree）与目标树（Target Tree）算子关系图（包含 `S2M`、`M2M`、`M2L`、`L2L`、`L2T`、`S2L`、`M2T`、`S2T`）以及下方对应的 FFT 蝶形通信网络，呼应 CuTe 最初的科学计算研究渊源。
- **中右**：低秩张量网络（Tensor Network）缩并示意图，以及 Volta 架构 HMMA 8×8×4 的线程-值（Thread-Value）矩阵分布图。
- **右下**：四格趣味漫画，以不同体型和形态的犬类形象类比 **Scalar**（标量）、**Vector**（向量）、**Matrix**（矩阵）与 **Tensor**（张量）在维度与复杂度上的跃升。

---

### Slide 03 · CUTLASS 开源生态与五层抽象栈

![Slide 03：CUTLASS 开源生态与五层抽象栈](/assets/slides/lecture-057/slide-03.jpg)

**主标题**：CUTLASS  
**副标题**：在所有作用域与尺度上兼顾开发效率与极致性能的抽象体系（Abstractions for productivity and performance at all scopes and scales）

**左侧五层软件抽象架构（自上而下，由“更多预调优配方”过渡至“更强底层控制力”）**：

| 抽象层级 | 核心模块与典型组件 | 定位光谱 |
| :--- | :--- | :--- |
| **Device Layer** | `Gemm Universal`、`Conv` 等设备级调度封装 | 更多预调优配方（More pre-tuned recipes） |
| **CUTLASS Kernel Layer** | `SM90 GEMM TMA Warp Specialized Ping-pong`、`SM90 GEMM TMA Warp Specialized Cooperative`、`SM100 GEMM TMA Warp Specialized`、`SM100 GEMM TMA A from TMEM` 等 | 核函数级流水与 Warp 专业化调度 |
| **Collective Layer** | `Collective MMA SM90 TMA SS`、`Collective MMA SM100 TMA`、`Collective MMA SM100 ATMEM`、`Collective Epilogue TMA` 等 | CTA / Cluster 协作主循环与收尾（Epilogue） |
| **CuTe 层** | `Tiled Copy & Tiled MMA` | 统一线程与数据布局抽象 |
| **CuTe Atoms 层** | `TMEM load`、`TMEM store`、`TMA`、`MMA SM90`、`MMA SM100` 等 | 更强底层控制力（More Control） |

**右侧要点**：
- 开源仓库：https://github.com/NVIDIA/cutlass
- 历届大会发布记录：GTC'18、GTC'19、GTC'20、GTC'21、GTC'22（原页列举两次）、GTC'23、GTC'24、GTC'25。
- 依据工程需求提供多层级接入入口（Multiple entry points depending on your needs）：
  - **CuTe 级示例（CuTe examples）**
    - 裸核（Bare naked）GEMM 与 GETT 内核；
    - 直接使用 MMA、TMA、TMEM 硬件原语。
  - **CUTLASS 级示例（CUTLASS examples）**
    - GETT、CONV、FastAttention、FMHA、GroupedGEMM；
    - FP4、StreamK、Epilogues、Distributed（分布式并行）、各类性能优化技术。
- 社区指标：
  - 7,500 GitHub Stars；
  - 180 位 GitHub 贡献者；
  - 月均下载量 420 万次（4.2M downloads per month）；
  - NVIDIA 最受欢迎的开源项目。

---

### Slide 04 · C++ 模板的四大工程痛点

![Slide 04：C++ 模板的四大工程痛点](/assets/slides/lecture-057/slide-04.jpg)

**主标题**：C++ 的主要痛点（Major pain points with C++）  
**副标题**：C++ 模板及其令人头疼的后果（C++ templates and unfortunate consequences）

**左侧要点**：
- **C++ 模板使用极不便利**
  - 编写编译期逻辑带来额外的沉重心智负担；
  - 模板编译报错信息动辄比长篇小说还长。
- **C++ 模板编译时间极其缓慢**
  - 通用 C++ 前端对于 GPU 内核元编程而言过于庞大；
  - 严重阻碍快速开发迭代；
  - 无法支撑大规模即时编译（JIT-ting at scale）与暴力自动调优（brute force auto-tuning）。
- **深度学习领域本就全面拥抱 Python 生态**
  - 所有开发者都厌恶手写 C++/Python 胶水绑定代码；
  - 强依赖 `nvcc` 编译工具链。
- **大语言模型（LLM）大概率更擅长生成 Python 程序**。

**右侧配图**：经典 xkcd 漫画（“程序员合法摸鱼的头号借口：‘我的代码正在编译。’”——两名程序员踩在办公椅上用塑料剑对决，门外同事呵斥“嘿！快回去干活！”，一人回应“正在编译！”，同事立刻表示理解“哦，那你们继续。”）。

**底部设问**：使用 CUTLASS 就必须忍受这一切吗？（Do I have to tolerate all of this to use CUTLASS?）

---

### Slide 05 · 发布 CUTLASS 4.0：Python 中的 Tensor Core 编程

![Slide 05：发布 CUTLASS 4.0：Python 中的 Tensor Core 编程](/assets/slides/lecture-057/slide-05.jpg)

- **主标题**：正式推出 CUTLASS 4.0（Introducing CUTLASS 4.0）
- **副标题**：在 Python 中进行 Tensor Core 编程（Tensor core programming in Python）

---

### Slide 06 · Python 版 CUTLASS：首发包含完整 CuTe 层

![Slide 06：Python 版 CUTLASS：首发包含完整 CuTe 层](/assets/slides/lecture-057/slide-06.jpg)

**主标题**：Python 中的 CUTLASS（CUTLASS in Python）  
**副标题**：首发版本将包含 CuTe（Initial launch to include CuTe）

**左侧架构高亮说明**：与 Slide 03 的五层架构栈相比，上层三个层级（`Device Layer`、`CUTLASS Kernel Layer`、`Collective Layer`）当前呈灰化状态，底层两层高亮开放：
- **CuTe**：`Tiled Copy & Tiled MMA`
- **CuTe Atoms**：`TMEM load`、`TMEM store`、`TMA`、`MMA SM90`、`MMA SM100` 等

**右侧说明与核心原语列表**：
- 首个发布版本提供一个**成熟**（mature）的底层张量编程模型，让开发者在 Python 中即可获得对 Tensor Core 的完全控制权。
- 更高层级的抽象将在后续版本陆续推出（More to come later…）。
- 首发即提供的核心 CuTe 原语：
  - `make_shape(Int<1>{}, Int<2>{}, x) -> (1, 2, x)`
  - `make_layout`
  - `make_identity_tensor`
  - `zipped_divide`
  - `local_tile`
  - `tiled_mma.get_slice`
  - `thr_mma.partition_A`
  - `thr_copy.partition_S`

---

### Slide 07 · Python 版 CUTLASS 的收益：峰值性能与百倍编译提速

![Slide 07：Python 版 CUTLASS 的收益：峰值性能与百倍编译提速](/assets/slides/lecture-057/slide-07.jpg)

**主标题**：Python 中的 CUTLASS（CUTLASS in Python）  
**副标题**：你能获得什么？（What do you get?）  
**测试基准**：`8k x 8k x 8k GEMM`（$8192 \times 8192 \times 8192$ 矩阵乘法）

**双柱状图量化对比**：

| 对比维度 | C++ 版 CUTLASS | Python 版 CUTLASS | 结论 |
| :--- | :---: | :---: | :--- |
| **峰值性能（Peak Performance，越高越好）** | 约 $100\%\ \text{SOL}$ | 约 $99\%\text{–}100\%\ \text{SOL}$ | 与 C++ 持平，均触及硬件光速（SOL）峰值性能 |
| **编译时间（Compilation time [ms]，越低越好）** | `27,997 ms`（约 28 秒） | `241 ms`（约 0.24 秒） | 编译提速超过 **100 倍**（`>100x`，实测约 $116\times$） |

---

### Slide 08 · Python 版 CUTLASS 快速上手三步流

![Slide 08：Python 版 CUTLASS 快速上手三步流](/assets/slides/lecture-057/slide-08.jpg)

**主标题**：Python 中的 CUTLASS（CUTLASS in Python）  
**副标题**：如何快速开始？（How will you get started?）

页面以绿色箭头串联起极简的三步工作流：

1. **安装软件包**：
   ```bash
   pip install nvidia-cutlass-dsl
   ```

2. **编写 `hello_world.py` 内核与宿主启动代码**：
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

3. **直接运行**：
   ```bash
   python3 hello_world.py
   ```

---

### Slide 09 · 一页看懂 CuTe：表示与代数

![Slide 09：一页看懂 CuTe：表示与代数](/assets/slides/lecture-057/slide-09.jpg)

**主标题**：一页看懂 CuTe（CuTe in a Slide）  
**副标题**：表示 + 代数（Representation + Algebra）

**左侧核心理念**：
- **CuTe Layout 是一种表示（representation）**
  - 表达远超行主序（row-major）与列主序（col-major）的数据布局；
  - 支撑 `copy`、`gemm`、`reduce` 等泛型算法；
  - 完整封装张量元数据（metadata）。
- **CuTe Layout 是一套代数（algebra）**
  - 通过代数运算组合已有 Layout 以构造全新 Layout；
  - 实现通用的分块（tiling）与分区（partitioning）。

**右侧图示说明**：
- **右上（表示示例）**：Figure 1 展示了 5 种与形状 `(4, 8)` 兼容的布局在二维坐标网格上的索引排布：
  - (a) Col-Major：`(4, 8) : (1, 4)`
  - (b) Row-Major：`(4, 8) : (8, 1)`
  - (c) Col-Major Padded：`(4, 8) : (1, 5)`
  - (d) Col-Major Interleave：`(4, (4, 2)) : (4, (1, 16))`
  - (e) Mixed：`((2, 2), (4, 2)) : ((1, 8), (2, 16))`
- **右下（代数运算示例）**：
  - **逻辑积（Logical product）**：
    $$f_A \otimes g_B = (f_A, f_A^* \circ g_B) \to (f_A, h_{B'})$$
    语义：“构造一个新布局，使布局 $B$ 中的每一个元素本身都是一个布局 $A$。”图中展示了一个 $4 \times 2$ 布局与 $2 \times 2$ 布局做逻辑积，按 $2 \times 2$ 格点平铺展开为 $8 \times 4$ 布局。
  - **逻辑除（Logical divide）**：
    $$f_A \oslash g_B = f_A \circ (g_B, g_B^*) \to (h_{B'}, \ell_C)$$
    语义：“将布局 $A$ 切分为由多个布局 $B$ 组成的布局。”图中展示了长度为 12 的一维布局除以 3 元素跨步布局 `[0, 4, 8]`，得到 $3 \times 4$ 的二维分块布局。

---

## 二、CuTe 基础：循环规范化、Layout 表示与 C++ 接口（Slides 10–16）

### Slide 10 · 章节过渡：Introduction（导论）

![Slide 10：Introduction 章节导览](/assets/slides/lecture-057/slide-10.jpg)

**主标题**：导论（Introduction）

**本节目录**：
- 基础概念（Basics）
- 设计动机（Motivation）
- 布局示例（Example Layouts）
- CUTLASS 集成（CUTLASS）

---

### Slide 11 · 循环哲学：一维循环的规范形式

![Slide 11：循环哲学：一维循环的规范形式](/assets/slides/lecture-057/slide-11.jpg)

**主标题**：循环哲学（Loop Philosophy）  
**副标题**：规范形式（Canonical form）

考虑如下一维循环：

```cpp
for (int i = 2; i <= 50; i += 3) {
    A[7*i + 5] = 0;
}
```

该原始循环包含 **5 个参数**：
- `for-start`：`2`
- `for-end`：`50`（闭区间 incl）
- `for-step`：`3`
- `base-ptr`：`A`
- 仿射索引变换（affine idx transform）：`7*i + 5`

令 $i = 2 + 3 i'$（循环次数为 $\lfloor (50 - 2) / 3 \rfloor + 1 = 17$，偏移为 $7(2 + 3i') + 5 = 14 + 5 + 21 i'$），该循环可等价重写为从 0 开始、步进为 1 的规范形式：

```cpp
for (int i = 0; i < 17; ++i) {
    (A+14+5)[3*7*i] = 0;
}
```

规范化后只需 **3 个核心量**：
- `Base-ptr`：`A + 19`
- `Size`：`17`
- `Stride`：`21`

---

### Slide 12 · 循环哲学：二维嵌套循环的规范形式

![Slide 12：循环哲学：二维嵌套循环的规范形式](/assets/slides/lecture-057/slide-12.jpg)

**主标题**：循环哲学（Loop Philosophy）  
**副标题**：规范形式（Canonical form）

考虑如下二维嵌套循环：

```cpp
for (int j = 3; j < 43; j += 2) {
    for (int i = 4; i <= 20; i += 5) {
        A[10*i - j + 1] = 0;
    }
}
```

原始循环包含 **8 个参数**：
- `for-start-j`：`3`，`for-end-j`：`43`（开区间 excl），`for-step-j`：`2`
- `for-start-i`：`4`，`for-end-i`：`20`（闭区间 incl），`for-step-i`：`5`
- `base-ptr`：`A`
- 仿射索引变换：`10*i - j + 1`

令 $j = 3 + 2j'$（$j' \in [0, 20)$）、$i = 4 + 5i'$（$i' \in [0, 4)$），代入偏移式 $10(4 + 5i') - (3 + 2j') + 1 = 38 + 50i' - 2j'$，可等价重写为规范形式：

```cpp
for (int j = 0; j < 20; ++j) {
    for (int i = 0; i < 4; ++i) {
        (A+4*10-3+1)[5*10*i - 2*j] = 0;
    }
}
```

规范化后同样归约为 **3 个核心量**（步长允许为负）：
- `Base-ptr`：`A + 38`
- `Shape`：`(4, 20)`
- `Stride`：`(50, -2)`

---

### Slide 13 · 布局表示：从逻辑坐标到物理索引的函数

![Slide 13：布局表示：从逻辑坐标到物理索引的函数](/assets/slides/lecture-057/slide-13.jpg)

**主标题**：布局表示（Layout Representation）  
**副标题**：从坐标到索引的函数（Function from Coordinate to Index）

页面左侧展示逻辑（Logical）多维网格，中间箭头标注 `Shape`、`Stride` 与布局名称，右侧展示物理（Physical）线性存储序列及索引公式：

| 布局名称 | 逻辑视图（Logical） | Shape | Stride | 物理线性存储（Physical） | 索引公式 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **列主序（Column-major）** | $2 \times 3$ 矩阵 $\begin{bmatrix} a & b & c \\ d & e & f \end{bmatrix}$ | `(2, 3)` | `(1, 2)` | `a d b e c f` | $\text{idx} = i \cdot 1 + j \cdot 2$ |
| **行主序（Row-major）** | $2 \times 3$ 矩阵 $\begin{bmatrix} a & b & c \\ d & e & f \end{bmatrix}$ | `(2, 3)` | `(3, 1)` | `a b c d e f` | $\text{idx} = i \cdot 3 + j \cdot 1$ |
| **带填充列主序（Padded Col-major）** | $2 \times 3$ 矩阵 $\begin{bmatrix} a & b & c \\ d & e & f \end{bmatrix}$ | `(2, 3)` | `(1, 4)` | `a d _ _ b e _ _ c f _ _`（每列后留 2 个空槽） | $\text{idx} = i \cdot 1 + j \cdot 4$ |
| **三维张量布局（Tensor layout）** | 前片 `(_,_,0)`: $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$；后片 `(_,_,1)`: $\begin{bmatrix} e & f \\ g & h \end{bmatrix}$ | `(2, 2, 2)` | `(4, 1, 2)` | `a b e f c d g h` | $\text{idx} = \text{inner\_product}(\text{coord}, \text{stride})$ |

所有布局的索引计算均可统一写为坐标与步长的内积：

$$\text{idx} = \text{inner\_product}(\text{coord}, \text{stride})$$

---

### Slide 14 · CuTe 基础接口：动态 Shape 与默认列主序

![Slide 14：CuTe 基础接口：动态 Shape 与默认列主序](/assets/slides/lecture-057/slide-14.jpg)

**主标题**：导论（Introduction）  
**副标题**：基础用法（Basics）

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

**核心概念注释**：
- **Tensor 是视图，而非容器**（`Tensor is a view, not a container`）：它只持有指向底层存储的指针或迭代器以及 `Layout`，不负责内存分配与释放。
- `rank`：模态（mode）的数量。
- `size`：某一模态的范围/长度（extent of a mode）。
- `stride`：同一模态中相邻元素之间的偏移步距（elements between consecutive elements of a mode）。

**调试输出** `print(matrix)`：
```text
ptr[32b](0x559ecbf182b0) o (22,19):(_1,22)
```
（未显式指定步长时，默认按列主序构造，第 0 维步长为编译期静态常量 `_1`，第 1 维步长为动态值 `22`。）

---

### Slide 15 · CuTe 基础接口：编译期静态整数维度

![Slide 15：CuTe 基础接口：编译期静态整数维度](/assets/slides/lecture-057/slide-15.jpg)

**主标题**：导论（Introduction）  
**副标题**：基础用法（Basics）

```cpp
auto n_rows = Int<22>{};
int n_cols = 19;
thrust::host_vector<float> storage(n_rows * n_cols);

Layout layout = make_layout(make_shape(n_rows, n_cols));
Tensor matrix = make_tensor(storage.data(), layout);

static_assert(rank(matrix) == 2);
static_assert(size<0>(matrix) == 22);
for (int i = 0; i < size<0>(matrix); ++i) {
    for (int j = 0; j < size<1>(matrix); ++j) {
        matrix(i, j) = i * stride<0>(matrix) + j * stride<1>(matrix);
    }
}
```

**关键变化与注释**：
- 使用静态整数表示维度长度（Static integers as extents）：可写为 `cute::Int<N>{}`、`cute::C<N>{}` 或用户定义字面量 `N_c`。
- `size<0>(matrix)` 现在在编译期已知，因此可以直接通过 `static_assert(size<0>(matrix) == 22)` 断言校验。

**调试输出** `print(matrix)`：
```text
ptr[32b](0x559ecbf182b0) o (_22,19):(_1,_22)
```
（带下划线前缀的 `_22` 与 `_1` 表示编译期静态常量，连带推导出的第 1 维步长也自动变为静态值 `_22`。）

---

### Slide 16 · CuTe 基础接口：静态步长与自定义步长

![Slide 16：CuTe 基础接口：静态步长与自定义步长](/assets/slides/lecture-057/slide-16.jpg)

**主标题**：导论（Introduction）  
**副标题**：基础用法（Basics）

```cpp
auto n_rows = Int<22>{};
int n_cols = 19;
int d_rows = 47;
auto d_cols = Int<2>{};
thrust::host_vector<float> storage(n_rows * d_row + n_cols * d_col);

Layout layout = make_layout(make_shape (n_rows, n_cols),
                            make_stride(d_rows, d_cols));
Tensor matrix = make_tensor(storage.data(), layout);

static_assert(rank(matrix) == 2);
static_assert(size<0>(matrix) == 22);
static_assert(stride<0>(matrix) == 2);
for (int i = 0; i < size<0>(matrix); ++i) {
    for (int j = 0; j < size<1>(matrix); ++j) {
        matrix(i, j) = i * stride<0>(matrix) + j * stride<1>(matrix);
    }
}
```
> 校注：原幻灯片代码中有两处轻微笔误——第 5 行变量名 `d_row` / `d_col` 应为 `d_rows` / `d_cols`；第 13 行 `static_assert(stride<0>(matrix) == 2)` 实际对应的是第 1 维静态步长 `stride<1>(matrix) == 2`。

**注释要点**：
- 静态整数同样可用于步长（Static integers as strides）：`cute::Int<2>{}`、`cute::C<2>{}` 或 `2_c`。
- 步长指定方式：
  - `make_stride(...)` —— 自定义任意步长；
  - `LayoutLeft{}` —— 列主序（"Col"-major，默认）；
  - `LayoutRight{}` —— 行主序（"Row"-major）。

**调试输出** `print(matrix)`：
```text
ptr[32b](0x559ecbf182b0) o (_22,19):(47,_2)
```

---

## 三、层次化布局、张量折叠与形状偏序集（Slides 17–29）

### Slide 17 · 张量折叠入门：将 2×2×2 张量折叠为 2×4 矩阵

![Slide 17：将 2×2×2 张量折叠为 2×4 矩阵](/assets/slides/lecture-057/slide-17.jpg)

**主标题**：布局表示（Layout Representation）  
**副标题**：逻辑视图与物理存储（Logical and Physical）

考虑如下 $2 \times 2 \times 2$ 三维张量：
- 逻辑切片 `(_,_,0)` 为 $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$，`(_,_,1)` 为 $\begin{bmatrix} e & f \\ g & h \end{bmatrix}$；
- `Shape: (2, 2, 2)`，`Stride: (4, 1, 2)`；
- 物理线性存储：`a b e f c d g h`。

将其后两维折叠，可直接视为一个 $2 \times 4$ 矩阵（物理内存完全不变）：
- 逻辑矩阵：
  $$\begin{bmatrix} a & b & e & f \\ c & d & g & h \end{bmatrix}$$
- `Shape: (2, 4)`，`Stride: (4, 1)`；
- 物理线性存储依然为：`a b e f c d g h`。

---

### Slide 18 · 通用张量折叠：所有 GETT 本质上都是 GEMM

![Slide 18：通用张量折叠：所有 GETT 本质上都是 GEMM](/assets/slides/lecture-057/slide-18.jpg)

**主标题**：通用张量折叠（General Tensor Folding）  
**副标题**：所有 GETT 都是 GEMM（All GETTs are GEMMs）

**核心等价变换公式**：

$$C_{mn\ell p} = A_{mnkpr} B_{\ell nrk} \iff C_{(mp)(\ell)(n)} = A_{(mp)(kr)(n)} B_{(kr)(\ell)(n)}$$

图示用彩色箭头标出各组合索引所属的模态类别：
- **行模态（"Row mode"，蓝色）**：`(mp)`，出现在 $C$ 与 $A$ 中；
- **列模态（"Col mode"，绿色）**：`(\ell)`，出现在 $C$ 与 $B$ 中；
- **归约模态（"Reduction mode"，紫色）**：`(kr)`，出现在 $A$ 与 $B$ 中；
- **批处理模态（"Batch mode"，红色）**：`(n)`，同时出现在 $C$、$A$、$B$ 中。

**核心结论**：所有张量缩并（tensor contractions）都可以映射到一个规范缩并形式——**Batched-GEMM**：

$$C_{\hat{m}\hat{n}\hat{p}} = A_{\hat{m}\hat{k}\hat{p}} B_{\hat{k}\hat{n}\hat{p}}$$

具体方法是将模态按类型分组并定义**多模态（multi-modes）**：
- **$m$-modes（行模态）**：出现在 `C & A & !B`；
- **$n$-modes（列模态）**：出现在 `C & !A & B`；
- **$k$-modes（归约模态）**：出现在 `!C & A & B`；
- **$p$-modes（批处理模态）**：出现在 `C & A & B`。

**参考文献**：
- Shi, Niranjan, Anandkumar, **Cecka**. *Tensor Contractions with Extended BLAS Kernels on CPU and GPU*, IEEE 2016.
- **Cecka**. *Low communication FMM-accelerated FFT on GPUs*, SuperComputing 2017.

---

### Slide 19 · 折叠困境：为何平坦步长无法表示 4×2 视图？

![Slide 19：为何平坦步长无法表示 4×2 视图](/assets/slides/lecture-057/slide-19.jpg)

**主标题**：布局表示（Layout Representation）  
**副标题**：逻辑视图与物理存储（Logical and Physical）

继续考虑同一个 $2 \times 2 \times 2$ 张量（`Shape: (2, 2, 2)`，`Stride: (4, 1, 2)`，物理内存 `a b e f c d g h`）。

如果我们想将其折叠并视作一个 **$4 \times 2$ 矩阵**呢？（which can be folded and viewed as a 4x2 matrix...?）

$$\begin{bmatrix} a & b \\ c & d \\ e & f \\ g & h \end{bmatrix}$$

- 期望逻辑形状：`Shape: (4, 2)`；
- 步长困境：`Stride: (?, 1)`。

观察第 0 列 `[a, c, e, g]` 在物理存储 `a b e f c d g h` 中的偏移位置分别为 `0, 4, 2, 6`——它们不构成等差数列，因此任何单个整数步长 `?` 都无法描述该行维度。

---

### Slide 20 · 嵌套布局破局：用层次化 Shape 与 Stride 表示 4×2 矩阵

![Slide 20：用嵌套布局表示 4×2 矩阵](/assets/slides/lecture-057/slide-20.jpg)

**主标题**：布局表示（Layout Representation）  
**副标题**：逻辑视图与物理存储（Logical and Physical）

同一个 $2 \times 2 \times 2$ 张量可以借助**嵌套布局**（nested layout）无损折叠为一个 $4 \times 2$ 矩阵：

- `Shape: ((2, 2), 2)`
- `Stride: ((4, 2), 1)`
- 物理存储仍为：`a b e f c d g h`

逻辑矩阵的层次化坐标标注如下（行坐标为二维子元组，列坐标为 `0, 1`）：

| 行子坐标 \ 列坐标 | `0` | `1` |
| :---: | :---: | :---: |
| `(0, 0)` | `a`（索引 0） | `b`（索引 1） |
| `(1, 0)` | `c`（索引 4） | `d`（索引 5） |
| `(0, 1)` | `e`（索引 2） | `f`（索引 3） |
| `(1, 1)` | `g`（索引 6） | `h`（索引 7） |

索引计算依然统一遵循：

$$\text{idx} = \text{inner\_product}(\text{coord}, \text{stride})$$

---

### Slide 21 · 一维行下标到层次化行坐标的自动映射

![Slide 21：一维行下标到层次化行坐标的自动映射](/assets/slides/lecture-057/slide-21.jpg)

**主标题**：布局表示（Layout Representation）  
**副标题**：逻辑视图与物理存储（Logical and Physical）

在 Slide 20 的嵌套 $4 \times 2$ 布局 `Shape: ((2, 2), 2)`、`Stride: ((4, 2), 1)` 基础上，进一步揭示了**一维逻辑行索引与嵌套行坐标之间的一一对应**（按列主序展开）：
- `0 -> (0, 0)` 对应行 `[a, b]`
- `1 -> (1, 0)` 对应行 `[c, d]`
- `2 -> (0, 1)` 对应行 `[e, f]`
- `3 -> (1, 1)` 对应行 `[g, h]`

因此，外部算法仍可以像访问普通 $4 \times 2$ 矩阵一样使用 `(i, j)`（其中 $i \in \{0,1,2,3\}, j \in \{0,1\}$）进行索引，内部自动将 $i$ 转换为层次化坐标再与 `Stride: ((4, 2), 1)` 做内积 `idx = inner_product(coord, stride)`。

---

### Slide 22 · 2×4 视图与 4×2 视图并置对比

![Slide 22：2×4 视图与 4×2 视图并置对比](/assets/slides/lecture-057/slide-22.jpg)

**主标题**：布局表示（Layout Representation）  
**副标题**：逻辑视图与物理存储（Logical and Physical）

页面将同一份物理内存 `a b e f c d g h` 的两种二维折叠视图并列展示：

1. **The 2x4 view（2×4 视图）**
   - 逻辑网格：行 `0, 1` × 列 `0, 1, 2, 3`，内容为 $\begin{bmatrix} a & b & e & f \\ c & d & g & h \end{bmatrix}$；
   - `Shape: (2, 4)`，`Stride: (4, 1)`。

2. **The 4x2 view（4×2 视图）**
   - 逻辑网格：行 `0 -> (0,0), 1 -> (1,0), 2 -> (0,1), 3 -> (1,1)` × 列 `0, 1`，内容为 $\begin{bmatrix} a & b \\ c & d \\ e & f \\ g & h \end{bmatrix}$；
   - `Shape: ((2, 2), 2)`，`Stride: ((4, 2), 1)`；
   - `idx = inner_product(coord, stride)`。

---

### Slide 23 · 2×4 视图的嵌套本质与合并化简

![Slide 23：2×4 视图的嵌套本质与合并化简](/assets/slides/lecture-057/slide-23.jpg)

**主标题**：布局表示（Layout Representation）  
**副标题**：逻辑视图与物理存储（Logical and Physical）

页面进一步展示：**2×4 视图本质上也是由嵌套布局化简（coalesce）而来**。

- 在 **The 2x4 view** 中，原始嵌套形式为：
  - `Shape: (2, (2, 2))`、`Stride: (4, (1, 2))`；
  - 列索引映射：`0 -> (0,0)`、`1 -> (1,0)`、`2 -> (0,1)`、`3 -> (1,1)`。
  - 因为子布局 `(2, 2) : (1, 2)` 在内存中连续且步长满足 $2 = 2 \times 1$，它可以等价化简为平坦形式 `Shape: (2, 4)`、`Stride: (4, 1)`。
- 而在 **The 4x2 view** 中，嵌套形式为 `Shape: ((2, 2), 2)`、`Stride: ((4, 2), 1)`，因内层子布局 `(2, 2) : (4, 2)` 步长非连续，无法压平为单个步长，因此保留嵌套结构。

---

### Slide 24 · 核心类型、概念与布局代数总览

![Slide 24：核心类型、概念与布局代数总览](/assets/slides/lecture-057/slide-24.jpg)

**主标题**：类型与概念（Types and Concepts）  
**副标题**：表示与代数（Representation and Algebra）

1. **`Shape`**
   - 满足概念 `HTuple<Int>`：单个整数 `Int`，或由 `HTuple<Int>` 构成的元组（Tuple of `HTuple<Int>`）。
   - 合法示例：`N`、`(N, M)`、`(N, M, P)`、`((N0, N1), M)`、`((N0, N1), (M0, (M10, M11, M12)))`。

2. **`Stride`**
   - 满足概念 `HTuple<D>`：单个 `D`，或由 `HTuple<D>` 构成的元组（Tuple of `HTuple<D>`）。
   - `D`：任何支持与整数做内积（inner-product with integers）的类型。
   - 必须与 `Shape` **同构**（Congruent with the Shape，即具有完全一致的嵌套树形结构）。

3. **`Layout<Shape, Stride>`**
   - 在 `Shape` 定义域内的逻辑坐标与 `D` 之间的映射函数：
     $$I \Longleftrightarrow (i, j) \Longleftrightarrow (i, (j_0, j_1)) \longrightarrow [k]$$

4. **`Tensor<Ptr, Layout>`**
   - `Layout` 与底层存储（underlying storage）的复合。
   - 支持的底层指针/迭代器示例：`T[]`、`T*`、`smem_ptr<T>`、`gmem_ptr<T>`、`counting_iterator`、`transform_iterator`。

5. **布局代数（Algebra of Layouts）**
   ```text
   concatenation(Layouts...)          -> Layout
   composition(LayoutA, LayoutB)      -> Layout
   right_inverse(Layout)              -> Layout
   left_inverse(Layout)               -> Layout
   complement(Layout, Shape)          -> Layout
   logical_product(LayoutA, LayoutB)  -> Layout
   logical_divide (LayoutA, LayoutB)  -> Layout
   ```

---

### Slide 25 · 布局的四级映射管线：Shape 管坐标，Stride 管索引

![Slide 25：布局的四级映射管线](/assets/slides/lecture-057/slide-25.jpg)

**主标题**：布局映射（Layout Mappings）  
**副标题**：坐标与索引（Coordinates and Indices）

以 `Shape: (4, (2, 2))`、`Stride: (2, (1, 8))` 为例，页面以 4 张 $4 \times 4$ 网格完整展示了从逻辑 1-D 坐标到物理存储索引的映射流程：

1. **逻辑 1-D 坐标 `A(I)`（Logical 1-D coordinate）**：按列主序编号 `0..15`（第 0 列 `0,1,2,3`，第 1 列 `4,5,6,7`，第 2 列 `8,9,10,11`，第 3 列 `12,13,14,15`）。
2. **坐标映射（Coordinate Mapping）$\Longleftrightarrow$ 逻辑 $n$-D 坐标 `A(i, j)`（Logical n-D coordinate）**：$i \in \{0..3\},\ j \in \{0..3\}$。
3. **坐标映射（Coordinate Mapping）$\Longleftrightarrow$ 逻辑 $h$-D 坐标 `A(i, (j0, j1))`（Logical h-D coordinate）**：将列号 $j$ 拆分为 $(j_0, j_1) \in \{(0,0), (1,0), (0,1), (1,1)\}$。
4. **索引映射（Index Mapping）$\Longleftrightarrow$ 物理存储索引 `A[k]`（Physical storage index）**：按 $k = 2i + j_0 + 8j_1$ 计算：

| $i \backslash j$ | `0` / `(0,0)` | `1` / `(1,0)` | `2` / `(0,1)` | `3` / `(1,1)` |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 1 | 8 | 9 |
| **1** | 2 | 3 | 10 | 11 |
| **2** | 4 | 5 | 12 | 13 |
| **3** | 6 | 7 | 14 | 15 |

**底部核心分工定律**：
- **`Shape` 定义坐标映射**（Shape defines the *coordinate* mappings）：
  $$I \Longleftrightarrow (i, j) \Longleftrightarrow (i, (j_0, j_1))$$
- **`Stride` 定义索引映射**（Stride defines the *index* mapping）：
  $$(i, (j_0, j_1)) \longrightarrow [k]$$

---

### Slide 26 · 布局速览示例：覆盖所有常见排布模式

![Slide 26：与形状 (4, 8) 兼容的五种典型布局](/assets/slides/lecture-057/slide-26.jpg)

**主标题**：快速布局示例（Quick Layout Examples）  
**副标题**：覆盖一切（Cover everything）

**图注（Figure 1）**：以二维坐标绘制的 5 种与形状 `(4, 8)` 兼容的布局示例（格内数字表示物理存储索引，浅灰色折线轨迹标出内存连续递增方向）：

1. **(a) Col-Major（列主序）**：`(4, 8) : (1, 4)` — 沿列连续递增（第 0 列 `0..3`，第 1 列 `4..7`，……，第 7 列 `28..31`）。
2. **(b) Row-Major（行主序）**：`(4, 8) : (8, 1)` — 沿行连续递增（第 0 行 `0..7`，第 1 行 `8..15`，……，第 3 行 `24..31`）。
3. **(c) Col-Major Padded（带填充列主序）**：`(4, 8) : (1, 5)` — 每列 4 个元素后空出 1 个填充位（第 0 列 `0..3`，第 1 列 `5..8`，……，第 7 列 `35..38`）。
4. **(d) Col-Major Interleave（列主序交错）**：`(4, (4, 2)) : (4, (1, 16))` — 将 8 列拆为两组 $4 \times 4$ 块，每块内部按行主序排布（左块 `0..15`，右块 `16..31`）。
5. **(e) Mixed（混合层次化分块）**：`((2, 2), (4, 2)) : ((1, 8), (2, 16))` — 行列双向分块，先在 $2 \times 4$ 子块内按列优先排布（`0..7`），再跨行块（`8..15`）与列块（`16..31`）。

---

### Slide 27 · 层次化布局实例 1：简单多模态与子边界切片

![Slide 27：层次化布局实例 1：简单多模态与子边界切片](/assets/slides/lecture-057/slide-27.jpg)

**主标题**：层次化布局（Hierarchical Layout）  
**副标题**：示例：简单多模态（Example: Simple multi-mode）

**布局参数**：`Shape: (8, (2, 2))`，`Stride: (2, (1, 16))`

**构造代码**：
```cpp
Layout layout = make_layout(make_shape (8, make_shape (2,  2)),
                            make_stride(2, make_stride(1, 16)));
Tensor A = make_tensor(counting_iterator{}, layout);
```

**左侧 $8 \times 4$ 映射表**：

| $i \backslash j$ | `0` `(0,0)` | `1` `(1,0)` | `2` `(0,1)` | `3` `(1,1)` |
| :---: | :---: | :---: | :---: | :---: |
| **0** | 0 | 1 | 16 | 17 |
| **1** | 2 | 3 | 18 | 19 |
| **2** | 4 | 5 | 20 | 21 |
| **3** | 6 | 7 | 22 | 23 |
| **4** | 8 | 9 | 24 | 25 |
| **5** | 10 | 11 | 26 | 27 |
| **6** | 12 | 13 | 28 | 29 |
| **7** | 14 | 15 | 30 | 31 |

**右侧演示（与表格中绿/红/蓝手绘框一一对应）**：
- **逻辑坐标同时支持 1D、2D、hD**（绿色方框标出单元格 `18`）：
  - `A(17)        = 18`
  - `A(1, 2)      = 18`
  - `A(1, (0, 1)) = 18`
- **沿逻辑子边界进行切片**（Slice along logical sub-boundaries）：
  - 红色方框：`A(3, _)      = [6, 7, 22, 23]`（切出第 3 行全部 4 个元素）
  - 蓝色方框：`A(5, (_, 1)) = [26, 27]`（切出第 5 行中第 1 个 $2$-元素子块）

---

### Slide 28 · 层次化布局实例 2：递归构造 8×8 Morton（Z-order）曲线

![Slide 28：层次化布局实例 2：8×8 Morton 空间填充曲线](/assets/slides/lecture-057/slide-28.jpg)

**主标题**：层次化布局（Hierarchical Layout）  
**副标题**：示例：更多多模态（Example: More multi-modes）

**布局参数**：
- `Shape:  ((2, (2, 2)), (2, (2, 2)))`
- `Stride: ((1, (4, 16)), (2, (8, 32)))`

**仅需 4 行代码的递归构造**：
```cpp
Layout morton1 = make_layout(Shape<_2, _2>{}, Stride<_1, _2>{});
Layout morton2 = blocked_product(morton1, morton1);
Layout morton3 = blocked_product(morton1, morton2);
Tensor A = make_tensor(counting_iterator{}, morton3);
```

**左侧 $8 \times 8$ 映射表**：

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

> 校注：原幻灯片表格第 3 行前两列手填笔误为 `6, 8`，按公式 $i = 3 = (1, (1, 0))$ 精确计算应为 $1 \cdot 1 + 1 \cdot 4 = 5$ 与 $5 + 2 = 7$，上表已修正。

**右侧演示（与表格中绿/红/蓝手绘框一一对应）**：
- **逻辑坐标同时支持 1D、2D、中间层级与完整 hD**（绿色方框标出单元格 `49`）：
  - `A(37)                    = 49`
  - `A(5, 4)                  = 49`
  - `A((1, 2), (0, 2))        = 49`
  - `A((1, (0, 1)), (0, (0, 1))) = 49`
- **沿逻辑子边界切片**：
  - 红色方框：`A(_, 2) = [8; 9; 12; 13; 24; 25; 28; 29]`（切出第 2 列）
  - 蓝色方框：`A((_, 1), (_, 2)) = [36, 38; 37, 39]`（切出对应 $2 \times 2$ 层次化子块）

---

### Slide 29 · 布局兼容性：形状的偏序集（Poset of Shapes）

![Slide 29：布局兼容性：形状的偏序集](/assets/slides/lecture-057/slide-29.jpg)

**主标题**：布局兼容性（Layout Compatibility）  
**副标题**：形状的偏序集（A poset of Shapes）

**定义 3.4（Definition 3.4）**：若形状 $A$ 的坐标集合满足

$$\mathbb{Z}(A) \subseteq \mathbb{Z}(B)$$

则称形状 $A$ 与形状 $B$ **兼容**（compatible），记作 $A \preceq B$。若 $A$ 与 $B$ 兼容，则 $A$ 的所有坐标列表同时也是 $B$ 的坐标列表，因此 **$A$ 的任意坐标都可以直接作为 $B$ 的坐标使用**。兼容性在形状集合上定义了一个偏序关系（partial order）：

- **自反性（Reflexivity）**：对任意形状 $A$，有 $A \preceq A$。
- **反对称性（Anti-symmetry）**：对任意形状 $A, B$，若 $A \preceq B$ 且 $B \preceq A$，则 $A = B$。
- **传递性（Transitivity）**：对任意形状 $A, B, C$，若 $A \preceq B$ 且 $B \preceq C$，则 $A \preceq C$。
- **极小元（Minimal Elements）**：对任意整数 $n$ 及满足 $n = |S|$ 的任意形状 $S$，均有 $n \preceq S$。
- **极大元（Maximal Elements）**：若形状 $P$ 的所有元素均为素数（prime），则不存在满足 $A \neq P$ 且 $P \preceq A$ 的形状 $A$（注：忽略因子 1 的平凡展开）。

**下方 Hasse 偏序层级图（以总大小 36 为例，箭头由更细化的下层形状指向更粗粒度的上层形状，表示上层兼容于下层）**：
- **第 1 层（极小元）**：`36`
- **第 2 层（平坦分解，指向 `36`）**：`(36)`、`(1,36)`、`(2,18)`、`(3,12)`、`(4,9)`、`(6,6)`、`(9,4)`、`(3,4,3)`、`(3,3,4)`、`(2,6,3)`、`(3,2,3,2)`、`(2,2,3,3)` `...`
- **第 3 层（细化 `(6,6)`，箭头指向 `(6,6)`）**：`((1,6),6)`、`((2,3),6)`、`((3,2),6)`、`((3,2),(6))`、`(6,(6,1))`、`(6,(2,3))`、`((6),(3,2))`、`((6,1),(1,6))` `...`
- **第 4 层（细化 `(6,(2,3))`，箭头指向 `(6,(2,3))`）**：`((2,3),(2,3))`、`((3,2),(2,3))`、`((6,1),(2,3))` `...`
- **第 5 层（继续嵌入单元维度 1，箭头指向 `((2,3),(2,3))`）**：`((2,(3,1,1)),(2,3))`、`((2,3),((1,2,1),3))` `...`

---

## 四、为何需要 CuTe：告别 CUTLASS 2.x 定制迭代器（Slides 30–32）

### Slide 30 · 为什么需要 CuTe？CUTLASS 2.x 与 3.x 的范式跃迁

![Slide 30：为什么需要 CuTe？CUTLASS 2.x 与 3.x 对比](/assets/slides/lecture-057/slide-30.jpg)

**主标题**：CuTe CUTLASS  
**副标题**：为何需要 CuTe？（Why CuTe?）

**左侧核心优势**：
- **`Layout` 统一涵盖了每一种迭代器**（`Layout` subsumes every iterator）
  - 单一实现与单一词汇类型（A single impl. and vocab type）。
- **操纵 `Layout` 的形式化代数**（Formal algebra to manipulate `Layout`）
  - `concatenation`
  - `composition`
  - `complement`
  - `right_inverse`, `left_inverse`
  - `"product"`
  - `"divide"`
- **线程与数据采用完全相同的 `Layout` 抽象**（`Layout` for both threads and data）。

**左下角社区反馈截图（Tri Dao，FlashAttention 作者在 GitHub 上的留言）**：
> `tridao commented 3 weeks ago`  
> “太赞了！非常感谢 @thakkarV 的详细解释。我一直觉得编写高性能 GEMM 时最棘手的部分就是共享内存 Swizzle（smem swizzling）。难以置信，现在只需几行设计精良且可组合的抽象，就能取代过去成千上万行的 smem swizzling 代码。我已经迫不及待要开始折腾 CuTe 了！”

**中间图示**：展示历史上各类难以手写维护的 GPU 内存与寄存器映射图谱——包括 `LDG.128` 寄存器四元组与 `STS.128` 经 XOR Swizzle 后的共享内存映射、Maxwell A/B 矩阵的 `LDS-U` 线程分配图、Volta `HMMA.884.F32.TN` 数据布局图，以及底部复杂的共享内存地址视图电子表格。

**右侧范式对比（绿色大箭头表示整体收束）**：
- **CUTLASS 2.x（爆炸式命名的专用布局类）**：
  - `RowMajor`
  - `ColMajor`
  - `RowMajorInterleaved`
  - `ColumnMajorInterleaved`
  - `PitchLinear`
  - `TensorNCHW`
  - `VoltaTensorOpMultiplicandCongruous`
  - `ColumnMajorVoltaTensorOpMultiplicandCongruous`
  - `RowMajorVoltaTensorOpMultiplicandCongruous`
  - `VoltaTensorOpMultiplicandBCongruous`
  - `ColumnMajorVoltaTensorOpMultiplicandBCongruous`
  - `RowMajorVoltaTensorOpMultiplicandBCongruous`
  - `VoltaTensorOpMultiplicandCrosswise`
  - `ColumnMajorVoltaTensorOpMultiplicandCrosswise`
  - `RowMajorVoltaTensorOpMultiplicandCrosswise`
  - 还有许许多多……（Many, many more...）
- **CuTe + CUTLASS 3.x（统一收束为唯一类型）**：
  - `Layout<Shape, Stride>`

---

### Slide 31 · 狂野索引对比：CUTLASS 2.x 手写仿函数 vs. CuTe 五行代数

![Slide 31：CUTLASS 2.x 手写索引仿函数对比 CuTe 五行 Swizzle 代码](/assets/slides/lecture-057/slide-31.jpg)

**主标题**：狂野的索引计算（Wild Indexing）  
**副标题**：迭代器 vs. 布局（Iterators vs Layouts）

**左侧痛点分析**：
- CUTLASS 2.x 需要实现各种自定义布局仿函数（custom layout functors）
  - 负责将逻辑坐标映射到物理索引（Mapping logical coord -> index）。
- 线程布局与数据布局被写死并隐式耦合在实现代码内部（Thread/Data layouts fixed and implicit in implementations）。
- 索引逻辑**极难实现，几乎无法维护**（Indexing is **hard** to implement, **impossible** to maintain）。
- 布局的可组合性极差（Composability of layouts suffers）
  - 每种布局都是独立的命名类型（Named types for each layout）；
  - 接口僵硬且绑定特定目标硬件（Rigid interfaces and specific targets）。

**左下角 CuTe 实现（仅 5 行声明式组合）**：
```cpp
auto swizzle_atom = composition(
    Swizzle<3,3,3>{},
    Layout<Shape <Shape <_2,  _4,  _2>, Shape <_8,  _2>>,
           Stride<Stride<_8, _64, _32>, Stride<_1, _16>>>{});

auto swizzle_layout = tile_to_shape(swizzle_atom, Shape<_128, _64>{});
```

**右侧 CUTLASS 2.x 等价手写索引代码（完整对比）**：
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

---

### Slide 32 · 用 `print_latex` 一键可视化复杂 Swizzle 布局

![Slide 32：使用 print_latex 可视化 16×16 Swizzle Atom](/assets/slides/lecture-057/slide-32.jpg)

**主标题**：狂野的索引计算（Wild Indexing）  
**副标题**：迭代器 vs. 布局（Iterators vs Layouts）

本页在 Slide 31 的基础上，于左下角绿色代码框末尾追加一行：

```cpp
auto swizzle_atom = composition(
    Swizzle<3,3,3>{},
    Layout<Shape <Shape <_2,  _4,  _2>, Shape <_8,  _2>>,
           Stride<Stride<_8, _64, _32>, Stride<_1, _16>>>{});

auto swizzle_layout = tile_to_shape(swizzle_atom, Shape<_128, _64>{});

print_latex(swizzle_atom);
```

**右侧覆盖层可视化图说明**：`print_latex(swizzle_atom)` 直接生成了该 $16 \times 16$（共 256 个元素）Swizzle Atom 的 TikZ 彩色映射表，覆盖在原先冗长的 CUTLASS 2.x 索引代码之上：
- 逻辑行号 `0..15`、列号 `0..15`；
- 每行被划分为两个连续 8 元素向量块（列 `0..7` 与列 `8..15`）；
- 经 `Swizzle<3,3,3>`（对 3 位高位地址与 3 位低位 bank 索引做异或置换）后，蓝、绿、黄、红四种颜色代表的内存 Bank 组在纵横方向上均实现交错错位（例如第 0 行左半为 `0..7` 蓝、右半为 `16..23` 黄；第 4 行左半置换为 `144..151` 黄、右半为 `128..135` 蓝），从而直观验证该布局可消除共享内存 Bank Conflict。

---

## 五、泛型张量算法：copy 与 gemm（Slides 33–40）

### Slide 33 · 章节过渡：Algorithms（泛型算法）

![Slide 33：Algorithms 章节过渡页](/assets/slides/lecture-057/slide-33.jpg)

- **主标题**：算法（Algorithms）

---

### Slide 34 · Tile 的通用性：为何需要统一的 `copy` 接口

![Slide 34：Tile 的通用性与统一 copy 接口动机](/assets/slides/lecture-057/slide-34.jpg)

**主标题**：分块的通用性（Generality of a Tile）  
**副标题**：Copy 算法的动机（Motivation for Copy）

**上半部分：将一个 $M \times N$ 张量划分为 $4 \times 8$ 子张量（subtensors）的方式千差万别**（Many ways to "tile" a $M \times N$ tensor into $4 \times 8$ subtensors），图中以深灰色高亮格点在 $8 \times 16$ 网格上展示了 4 种分块模式：
1. `<4, 8>` / `<4:1, 8:1>`：左上角连续紧凑的 $4 \times 8$ 矩形块；
2. `<(2,2):(1,4), 8:1>`：行方向每隔 2 行间隔抽取 2 行，列方向连续 8 列；
3. `<(2,2):(1,4), 8:2>`：行方向每 2 行隔 2 行抽取，列方向按步长 2 隔列抽取；
4. `<4:2, 8:2>`：行列双向均按步长 2 呈棋盘式等距采样。

**下半部分：构造一个 $4 \times 8$ 布局的方式同样多种多样**（Many ways to construct a $4 \times 8$ layout）：
- `(a) Col-Major`：`(4, 8) : (1, 4)`
- `(b) Row-Major`：`(4, 8) : (8, 1)`
- `(c) Col-Major Padded`：`(4, 8) : (1, 5)`
- `(e) Mixed`：`((2, 2), (4, 2)) : ((1, 8), (2, 16))`

**底部结论：只需唯一一个拷贝接口**（One copy interface）：
```cpp
cute::copy(src_4x8_tensor, dst_4x8_tensor);
```

---

### Slide 35 · 泛型张量操作：`cute::copy` 函数签名

![Slide 35：cute::copy 函数签名](/assets/slides/lecture-057/slide-35.jpg)

**主标题**：拷贝（Copy）  
**副标题**：泛型张量操作（Generic Tensor Operations）

```cpp
template <class SrcEngine, class SrcLayout,
          class DstEngine, class DstLayout>
CUTE_HOST_DEVICE void
copy(Tensor<SrcEngine, SrcLayout> const& src,
     Tensor<DstEngine, DstLayout>      & dst)
{
}
```

---

### Slide 36 · `copy` 基础实现：三行 Rank-1 循环

![Slide 36：copy 基础实现：三行 Rank-1 循环](/assets/slides/lecture-057/slide-36.jpg)

**主标题**：Copy 基础（Copy Basics）  
**副标题**：一阶算法（Rank-1）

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

---

### Slide 37 · 为何 Rank-1 `copy` 对静态形状达到硬件最优

![Slide 37：为何 Rank-1 copy 对静态形状达到硬件最优](/assets/slides/lecture-057/slide-37.jpg)

**主标题**：Copy 基础（Copy Basics）  
**副标题**：一阶算法（Rank-1）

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

**核心原理说明**：
- 无论传入张量的阶数（rank）有多高，**Copy 本质上都是一个 Rank-1 算法**（Copy is a rank-1 algorithm regardless of the argument tensors' rank）。
- 对于**编译期静态形状**（static shapes），这一极简实现即可达到最优性能：
  - 这在 GPU 内核中极为常见：寄存器内存（`rmem`）、共享内存（`smem`）、张量内存（`tmem`）以及全局内存分块（tiles of `gmem`）均具有静态形状；
  - 循环会被编译器完全展开（Loop unrolled）；
  - 1D 下标到多维/层次化坐标的变换在编译期静态计算完成（Coordinate transform computed statically）；
  - 求解物理偏移的内积运算也通常在编译期直接折叠为常量偏移（Inner product to get physical offset often computed statically）。

---

### Slide 38 · 一份 `copy` 代码覆盖七类数据搬运模式

![Slide 38：一份 copy 代码覆盖七类数据搬运模式](/assets/slides/lecture-057/slide-38.jpg)

**主标题**：Copy 基础（Copy Basics）  
**副标题**：一阶算法（Rank-1）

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

仅通过传入不同的源（Source）与目的（Destination）布局，上述 3 行代码即可零修改表达以下 7 类数据搬运应用：

| 应用模式（Applications） | Source 布局 | Destination 布局 | 语义说明 |
| :--- | :--- | :--- | :--- |
| **1D Arrays** | `8:1` | `8:1` | 连续一维数组拷贝 |
| **ND Arrays** | `(8,2,3):(1,8,16)` | `(8,2,3):(1,8,16)` | 任意高维张量拷贝 |
| **GATHER（聚集）** | `(2,2,2):(42,1,128)` | `8:1` | 从离散步长地址聚集至连续内存 |
| **SCATTER（分散）** | `8:1` | `(2,2,2):(42,1,128)` | 从连续内存分散写入离散地址 |
| **BROADCAST（广播）** | `8:0` | `8:1` | 源步长为 0，将单个值广播至 8 个元素 |
| **CONSTANT（常量赋值）** | `8:0` | `8:0` | 常量/标量位置映射 |
| **TRANSPOSE（转置）** | `(8,3):(1,8)` | `(8,3):(3,1)` | 列主序读入、行主序写出实现转置 |

---

### Slide 39 · `gemm` 基础实现：三阶泛型矩阵乘法

![Slide 39：gemm 基础实现：三阶泛型矩阵乘法](/assets/slides/lecture-057/slide-39.jpg)

**主标题**：Gemm 基础（Gemm Basics）  
**副标题**：三阶算法（Rank-3）

```cpp
template <class AEngine, class ALayout,
          class BEngine, class BLayout,
          class CEngine, class CLayout>
CUTE_HOST_DEVICE constexpr void
gemm(Tensor<AEngine, ALayout> const& A,  // (M,K)
     Tensor<BEngine, BLayout> const& B,  // (N,K)
     Tensor<CEngine, CLayout>      & C)  // (M,N)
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

---

### Slide 40 · 一份 `gemm` 代码覆盖 GEMM、GETT 与卷积

![Slide 40：一份 gemm 代码覆盖 GEMM、GETT 与卷积](/assets/slides/lecture-057/slide-40.jpg)

**主标题**：Gemm 基础（Gemm Basics）  
**副标题**：三阶算法（Rank-3）

```cpp
template <class AEngine, class ALayout,
          class BEngine, class BLayout,
          class CEngine, class CLayout>
CUTE_HOST_DEVICE constexpr void
gemm(Tensor<AEngine, ALayout> const& A,  // (M,K)
     Tensor<BEngine, BLayout> const& B,  // (N,K)
     Tensor<CEngine, CLayout>      & C)  // (M,N)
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

仅凭替换输入张量的 `Layout`，上述同一份 Rank-3 `gemm` 算法即可无缝覆盖如下算子家族：

| 应用场景（Applications） | A Layout | B Layout | C Layout |
| :--- | :--- | :--- | :--- |
| **NT, TN, NN, TT GEMM** | `(M,K):(1,lda)` 等组合 | `(N,K):(1,ldb)` 等组合 | `(M,N):(1,ldc)` |
| **NTT GEMM（行主序 C）** | `(M,K):(1,lda)` | `(N,K):(1,ldb)` | `(M,N):(ldc,1)` |
| **BLIS GEMM（通用双步长）** | `(M,K):(dma,dka)` | `(N,K):(dnb,dkb)` | `(M,N):(dmc,dnc)` |
| **GETT（多 M 模态）** | `((M1,M2),K)` | `(N,K)` | `((M1,M2),N)` |
| **GETT（多 K 模态）** | `(M,(K1,K2))` | `(N,(K1,K2))` | `(M,N)` |
| **CONV（3D 卷积）** | `(K,(C,T,R,S))` | `((N,Z,P,Q),(C,T,R,S))` | `(K,(N,Z,P,Q))` |

---

## 六、布局复合 `cute::composition` 与 TV-Layout 分区原理（Slides 41–58）

### Slide 41 · 章节过渡：`cute::composition`

![Slide 41：cute::composition 章节导览](/assets/slides/lecture-057/slide-41.jpg)

**主标题**：`cute::composition`

**本节目录**：
- 设计动机（Motivation）
- 数学定义（Definition）
- 典型应用（Applications）

---

### Slide 42 · 回顾布局映射：完整四级坐标到索引视图

![Slide 42：回顾布局映射完整四级管线](/assets/slides/lecture-057/slide-42.jpg)

**主标题**：布局映射（Layout Mappings）  
**副标题**：坐标与索引（Coordinates and Indices）

本页复现 Slide 25 的完整四级映射图（`Shape: (4, (2, 2))`、`Stride: (2, (1, 8))`），作为推导布局复合的出发点：
- **逻辑 1-D 坐标 `A(I)`** $\Longleftrightarrow$ **逻辑 $n$-D 坐标 `A(i, j)`** $\Longleftrightarrow$ **逻辑 $h$-D 坐标 `A(i, (j0, j1))`** $\longrightarrow$ **物理存储索引 `A[k]`**；
- `Shape` 定义坐标映射：$I \Leftrightarrow (i,j) \Leftrightarrow (i,(j_0,j_1))$；
- `Stride` 定义索引映射：$(i,(j_0,j_1)) \to [k]$。

---

### Slide 43 · 抽象化简：将 Layout 直接视作 1D 整数域上的函数

![Slide 43：将 Layout 视作逻辑 1-D 坐标到物理索引的函数](/assets/slides/lecture-057/slide-43.jpg)

**主标题**：布局映射（Layout Mappings）  
**副标题**：坐标与索引（Coordinates and Indices）

隐去中间的 $n$-D 与 $h$-D 坐标展开步骤后，`Shape: (4, (2, 2))`、`Stride: (2, (1, 8))` 可以直接抽象为一个从**逻辑 1-D 坐标 `A(I)`**（$I \in \{0..15\}$）到**物理存储索引 `A[k]`**（$k \in \{0..15\}$）的一元整数函数：

$$A : I \longmapsto k$$

由于任意 `Layout` 都是整数集合到整数集合的函数，两个 `Layout` 之间自然可以进行**函数复合（functional composition）**。

---

### Slide 44 · 布局复合的形式化定义与代数性质

![Slide 44：布局复合的形式化定义与代数性质](/assets/slides/lecture-057/slide-44.jpg)

**主标题**：布局复合（Layout Composition）  
**副标题**：代数构造（Algebra Construction）

**形式化定义**：布局 $\mathbf{A}$ 与布局 $\mathbf{B}$ 的复合生成一个新布局 $\mathbf{R}$：

$$\mathbf{A} \circ \mathbf{B} \longrightarrow \mathbf{R}$$

满足兼容性条件

$$\mathbf{B} \preceq \mathbf{R}$$

使得对定义域中的每一个坐标 $c$ 均有：

$$\forall c \in \mathbb{Z}(\mathbf{B}), \qquad \mathbf{R}(c) = \mathbf{A}(\mathbf{B}(c))$$

**核心代数性质**：
- **兼容性（Compatibility）**：结果布局 $\mathbf{R}$ 与布局 $\mathbf{B}$ 兼容，即布局 $\mathbf{B}$ 的所有坐标均可直接作为布局 $\mathbf{R}$ 的坐标使用。
- **左单位元与右单位元（Left and Right Identities）**：
  $$\mathbf{I} \circ \mathbf{B} = \mathbf{B}, \qquad \mathbf{A} \circ \mathbf{I}_A = \mathbf{A}$$
- **结合律（Associativity）**：
  $$(\mathbf{A} \circ \mathbf{B}) \circ \mathbf{C} = \mathbf{A} \circ (\mathbf{B} \circ \mathbf{C})$$
- **左分配律（Left Distributivity，要求 $\mathbf{B}$ 为满射 $B$-surjective）**：
  $$\mathbf{A} \circ \mathbf{B} = \mathbf{A} \circ (\mathbf{B}_1, \mathbf{B}_2) = (\mathbf{A} \circ \mathbf{B}_1, \mathbf{A} \circ \mathbf{B}_2)$$

---

### Slide 45 · 复合的威力（步骤 1）：长度为 24 的一维逻辑数组

![Slide 45：复合的威力步骤 1：长度为 24 的一维逻辑数组](/assets/slides/lecture-057/slide-45.jpg)

**主标题**：复合的威力（Compositional Power）  
**副标题**：示例（Example）

**动画步骤 1**：展示一条包含 24 个连续空白单元格的一维数组（逻辑 1D 坐标为 `0` 至 `23`），接下来将逐步演示如何用单个 CuTe 布局描述多线程对该数组的分工与分区。

---

### Slide 46 · 复合的威力（步骤 2）：标出线程 0 负责的 6 个元素

![Slide 46：复合的威力步骤 2：标出线程 0 负责的元素](/assets/slides/lecture-057/slide-46.jpg)

**主标题**：复合的威力（Compositional Power）  
**副标题**：示例（Example）

**动画步骤 2**：在 24 格数组中以深蓝、中蓝、浅蓝三组双格高亮标出 **线程 0** 所负责访问的 6 个位置：
- 索引 `{0, 1}`（深蓝）；
- 索引 `{4, 5}`（中蓝）；
- 索引 `{8, 9}`（浅蓝）。

即线程 0 每次连续访问 2 个元素，并以步长 4 重复 3 次。

---

### Slide 47 · 复合的威力（步骤 3）：抽象单线程的 Values 布局

![Slide 47：复合的威力步骤 3：单线程 Values 布局](/assets/slides/lecture-057/slide-47.jpg)

**主标题**：复合的威力（Compositional Power）  
**副标题**：示例（Example）

**动画步骤 3**：将线程 0 负责的 6 个坐标抽离为一行 `Values` 表格，并用层次化布局精确表达：
- `Values` 布局：`Shape: ((2, 3))`，`Stride: ((1, 4))`；
- 依次生成的 6 个数组 1D 坐标为：`[0, 1, 4, 5, 8, 9]`。

---

### Slide 48 · 复合的威力（步骤 4）：加入线程 1 交错覆盖前 12 个元素

![Slide 48：复合的威力步骤 4：加入线程 1 的元素分配](/assets/slides/lecture-057/slide-48.jpg)

**主标题**：复合的威力（Compositional Power）  
**副标题**：示例（Example）

**动画步骤 4**：在上方 24 格数组和下方表格中加入 **线程 1**（绿色三阶渐深/浅），负责访问起始偏移为 `2`、同样遵循 `Values` 布局 `((2,3)):((1,4))` 的 6 个元素：
- 线程 0（蓝）：`[0, 1, 4, 5, 8, 9]`
- 线程 1（绿）：`[2, 3, 6, 7, 10, 11]`

此时线程 0 与线程 1 恰好以 2 元素为单位交替铺满前 12 个元素（`0..11`）。

---

### Slide 49 · 复合的威力（步骤 5）：加入线程 2 与线程 3 铺满全部 24 个元素

![Slide 49：复合的威力步骤 5：4 个线程铺满全部 24 个元素](/assets/slides/lecture-057/slide-49.jpg)

**主标题**：复合的威力（Compositional Power）  
**副标题**：示例（Example）

**动画步骤 5**：继续加入 **线程 2**（黄色，起始偏移 `12`）与 **线程 3**（红色，起始偏移 `14`），四个线程各持 6 个元素，完整无重叠地覆盖全部 24 个数组位置：
- 线程 0（蓝）：`[0, 1, 4, 5, 8, 9]`
- 线程 1（绿）：`[2, 3, 6, 7, 10, 11]`
- 线程 2（黄）：`[12, 13, 16, 17, 20, 21]`
- 线程 3（红）：`[14, 15, 18, 19, 22, 23]`

---

### Slide 50 · 复合的威力（步骤 6）：合并为统一的 TV-Layout

![Slide 50：复合的威力步骤 6：合并为统一的 TV-Layout](/assets/slides/lecture-057/slide-50.jpg)

**主标题**：复合的威力（Compositional Power）  
**副标题**：示例（Example）

**动画步骤 6**：为 4 个线程的起始偏移序列 `[0, 2, 12, 14]` 也赋予一个布局 `Threads`：
- `Threads` 布局：`Shape: ((2, 2))`，`Stride: ((2, 12))`；
- `Values` 布局：`Shape: ((2, 3))`，`Stride: ((1, 4))`。

将 `Threads` 与 `Values` 拼接（concatenate）为一个二模态的 **Thr-Val（TV）布局**：

```text
  Thr     Val
((2, 2), (2, 3))
((2,12), (1, 4))
```

其数学语义极为清晰：**一个从 `(thread_idx, value_idx)` 到数组 1D 坐标的函数**（A function from `(thread_idx, value_idx)` to 1D coord of array）。

---

### Slide 51 · 复合的威力（步骤 7）：引入任意布局的底层输入数据

![Slide 51：复合的威力步骤 7：引入任意布局的底层输入数据](/assets/slides/lecture-057/slide-51.jpg)

**主标题**：复合的威力（Compositional Power）  
**副标题**：示例（Example）

**动画步骤 7**：在紫红色分隔线下方引入一个真实的 24 元素输入张量 `input`（图中以白、中灰、浅灰、深灰四段交错色块示意其背后可以具有任意复杂的数据布局或物理内存排布）。

---

### Slide 52 · 复合的威力（步骤 8）：将输入张量与 TV-Layout 做函数复合

![Slide 52：复合的威力步骤 8：输入张量与 TV-Layout 复合](/assets/slides/lecture-057/slide-52.jpg)

**主标题**：复合的威力（Compositional Power）  
**副标题**：示例（Example）

**动画步骤 8**：在底部分隔线下方，将输入张量 `input` 与刚刚构造的 $4 \times 6$ TV-Layout 做函数复合（`input o thr_val`）：
- 左项：24 元素输入张量 `input`（逻辑 1D 坐标 $\to$ 数据元素）；
- 中项：`thr_val` 布局（`(thread_idx, value_idx)` $\to$ 逻辑 1D 坐标）；
- 右项（`=>` 结果）：一个新的 $4 \times 6$ 张量，直接将 `(thread_idx, value_idx)` 映射到对应的底层数据元素，其中每一行（蓝、绿、黄、红）即对应一位线程所持有的 6 个元素。

---

### Slide 53 · 复合的威力（步骤 9）：按当前线程 ID 切片提取专属视图

![Slide 53：复合的威力步骤 9：按线程 ID 切片提取专属视图](/assets/slides/lecture-057/slide-53.jpg)

**主标题**：复合的威力（Compositional Power）  
**副标题**：示例（Example）

**动画步骤 9**：
- 中间文字加粗强调：A **function** from (`thread_idx`, `value_idx`) to 1D **coord** of array（原页将 `function`、`thread_idx`、`value_idx`、`coord` 同步加粗突出）；
- 底部管线末尾追加第二个 `=>` 箭头：在复合得到的 $4 \times 6$ 张量上沿第 0 维（线程维）按当前线程编号切片（图中高亮第 1 行绿色，即线程 1 专属的 6 个元素，其余 3 行置空），即直接获得当前线程的局部数据张量。

---

### Slide 54 · 复合的威力（步骤 10）：三行 CuTe 代码完成分区

![Slide 54：复合的威力步骤 10：三行 CuTe 代码完成分区](/assets/slides/lecture-057/slide-54.jpg)

**主标题**：复合的威力（Compositional Power）  
**副标题**：示例（Example）

**动画步骤 10**：绿色方框揭示了底部整条可视化管线对应的真实 C++ 代码——仅仅需要三行：

```cpp
Tensor input     = make_tensor(. . .);
Tensor tv_input  = composition(input, thr_val);
Tensor thr_input = tv_input(tid, _);
```

- 第 1 行：构造任意底层布局的输入张量 `input`；
- 第 2 行：通过 `composition(input, thr_val)` 将数据张量转换为 `(Thr, Val)` 视角；
- 第 3 行：通过 `tv_input(tid, _)` 切出线程 `tid` 专属的 6 个元素视图 `thr_input`。

---

### Slide 55 · 复合的威力（总结）：分区的数学本质

![Slide 55：复合的威力总结：分区 = 复合 + 切片](/assets/slides/lecture-057/slide-55.jpg)

**主标题**：复合的威力（Compositional Power）  
**副标题**：示例（Example）

**动画步骤 11（最终定格）**：右侧给出本节的终极箴言（Moral of the story）：

> **核心启示（Moral of the story）**：给定任意布局，**分区（partitioning）的本质就是先做函数复合（functional composition），再做切片（slicing）**。

底部对应三行代码与完整图示流程：

```cpp
Tensor input     = make_tensor(. . .);
Tensor tv_input  = composition(input, thr_val);
Tensor thr_input = tv_input(tid, _);
```

---

### Slide 56 · 二维矩阵上的 TV-Layout 复合：4×8 数据与 8×4 线程-值映射

![Slide 56：4×8 数据张量与 8×4 TV-Layout 的复合](/assets/slides/lecture-057/slide-56.jpg)

页面展示二维 $4 \times 8$ 数据张量（任意布局）与 $8 \times 4$ TV-Layout 复合的完整元素级追踪：

1. **左图 — `4x8 data`（`Any layout`）**：32 个逻辑元素按列主序依次记为 `a..d`（第 0 列）、`e..h`（第 1 列）、`i..l`（第 2 列）、`m..p`（第 3 列）、`q..t`（第 4 列）、`u..x`（第 5 列）、`y, z, \alpha, \beta`（第 6 列）、`\gamma, \delta, \epsilon, \eta`（第 7 列）。
2. **中图 — `8x4 thr-val -> 4x8 1d coord`**：
   - `Shape:  ((2, 4), (2, 2))`（8 个线程 `0..7` × 每线程 4 个值 `0..3`）
   - `Stride: ((8, 1), (4, 16))`
   - 各线程映射到的 1D 坐标：
     - 线程 0（蓝）：`[0, 4, 16, 20]`
     - 线程 1（绿）：`[8, 12, 24, 28]`
     - 线程 2（黄）：`[1, 5, 17, 21]`
     - 线程 3（红）：`[9, 13, 25, 29]`
     - 线程 4（蓝）：`[2, 6, 18, 22]`
     - 线程 5（绿）：`[10, 14, 26, 30]`
     - 线程 6（黄）：`[3, 7, 19, 23]`
     - 线程 7（红）：`[11, 15, 27, 31]`
3. **右图（绿色箭头 `o` 复合结果）— `8x4 thr-val -> 4x8 data`**：
   - 线程 0：`[a, e, q, u]`；线程 1：`[i, m, y, \gamma]`；
   - 线程 2：`[b, f, r, v]`；线程 3：`[j, n, z, \delta]`；
   - 线程 4：`[c, g, s, w]`；线程 5：`[k, o, \alpha, \epsilon]`；
   - 线程 6：`[d, h, t, x]`；线程 7：`[l, p, \beta, \eta]`。

---

### Slide 57 · TV-Layout 的逆视角：从 4×8 矩阵坐标到 `(T, V)` 归属图

![Slide 57：4×8 矩阵坐标到 thr-val 索引的逆映射视图](/assets/slides/lecture-057/slide-57.jpg)

上方保留 `4x8 data` 与 `8x4 thr-val -> 4x8 1d coord` 的复合关系，下方展示该 TV-Layout 的**逆布局（`right_inverse`）**：
- **语义**：`4x8 2d coord -> thr-val idx`
- **布局**：`Shape: (4, (2, 2, 2))`，`Stride: (2, (8, 1, 16))`
- **网格直观视图（4 行 × 8 列）**：
  - 第 0 行：`T0 V0`, `T0 V1`, `T1 V0`, `T1 V1`, `T0 V2`, `T0 V3`, `T1 V2`, `T1 V3`
  - 第 1 行：`T2 V0`, `T2 V1`, `T3 V0`, `T3 V1`, `T2 V2`, `T2 V3`, `T3 V2`, `T3 V3`
  - 第 2 行：`T4 V0`, `T4 V1`, `T5 V0`, `T5 V1`, `T4 V2`, `T4 V3`, `T5 V2`, `T5 V3`
  - 第 3 行：`T6 V0`, `T6 V1`, `T7 V0`, `T7 V1`, `T6 V2`, `T6 V3`, `T7 V2`, `T7 V3`

这种 `MN -> (T, V)` 的矩阵归属图正是人类阅读 CUDA / Tensor Core 线程数据划分时最直观的可视化形式。

---

### Slide 58 · 正向 TV-Layout 复合与逆向归属视图的完整对照

![Slide 58：正向 TV-Layout 复合与逆向矩阵归属视图完整对照](/assets/slides/lecture-057/slide-58.jpg)

本页将 Slide 56 与 Slide 57 合并为一张全景对照图：
- **上方（计算执行视角）**：`4x8 data (Any Layout)` $\circ$ `8x4 TV -> 4x8 1D coord (TV Layout)` $\Longrightarrow$ `8x4 TV -> 4x8 data`。CuTe 内部始终以正向 **TV Layout** 存储线程-值映射，以便直接通过 `composition(data, tv_layout)` 完成分区。
- **下方（人类可视化视角）**：`4x8 2d coord -> thr-val idx`，`Shape: (4, (2, 2, 2))`、`Stride: (2, (8, 1, 16))`，即正向 TV Layout 的逆映射，直观呈现矩阵中每个元素归属哪条线程（`T0..T7`）的哪个寄存器值槽位（`V0..V3`）。

---

## 七、跨代硬件 MMA Atoms、`TiledMMA` 与 `ThrMMA`（Slides 59–69）

### Slide 59 · 通用标量 FMA：`UniversalFMA` 与 `MMA_Traits`

![Slide 59：通用标量 FMA：UniversalFMA 与 MMA_Traits](/assets/slides/lecture-057/slide-59.jpg)

**主标题**：通用 FMA（Generic FMA）

**左侧：`MMA_Traits<UniversalFMA<D,A,B,C>>` 元数据定义**

```cpp
template <class D, class A, class B, class C>
struct MMA_Traits<UniversalFMA<D, A, B, C>>
{
  using ElementDVal = D;
  using ElementAVal = A;
  using ElementBVal = B;
  using ElementCVal = C;

  // Logical shape of the MMA
  using Shape_MNK = Shape<_1, _1, _1>;

  // Logical thread id (tid) -> tidx
  using ThrID   = Layout<_1>;

  // (Logical thread id (tid), Logical value id (vid)) -> coord

  // (tid, vid) -> (m, k)
  using ALayout = Layout<Shape<_1, _1>>;
  // (tid, vid) -> (n, k)
  using BLayout = Layout<Shape<_1, _1>>;
  // (tid, vid) -> (m, n)
  using CLayout = Layout<Shape<_1, _1>>;
};
```

**右侧：`UniversalFMA` 硬件执行封装**

```cpp
template <class D, class A = D, class B = A, class C = D>
struct UniversalFMA
{
  using DRegisters = D[1];
  using ARegisters = A[1];
  using BRegisters = B[1];
  using CRegisters = C[1];

  CUTE_HOST_DEVICE static constexpr void
  fma(D      & d,
      A const& a,
      B const& b,
      C const& c)
  {
    // Forward to an ADL/cute free function for these types
    using cute::fma;
    fma(d, a, b, c);
  }
};
```

**右下角图示**：`UniversalFMA<double>` 的 $1 \times 1 \times 1$ 布局图，A（$1 \times 1$）、B（$1 \times 1$）、C（$1 \times 1$）均仅含单个蓝色方格 `T0 V0`。

**左下角重要提示（NOTE）**：这些布局将**线程/值编号**（定义域）映射到 **MNK 逻辑坐标**；在日常思维和画图时，我们通常看的是它们的逆映射 `inverse() : MNK -> thr, val`。

---

### Slide 60 · SIMD MMA Atom：Pascal SM61 打包 INT8 点积 `SM61_DP4A`

![Slide 60：SIMD MMA Atom：SM61_DP4A](/assets/slides/lecture-057/slide-60.jpg)

**主标题**：SIMD MMA 原子 — SM61 打包 int8 FMA（SIMD MMA Atoms – SM61 packed int8 FMA）

**左侧：`MMA_Traits<SM61_DP4A>` 逻辑元素与布局定义**

```cpp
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

**右侧：`struct SM61_DP4A` 架构寄存器视图与内联 PTX**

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
      int32_t  const& c) {
    asm volatile("dp4a.s32.s32 %0, %1, %2, %3;"
                 : "=r"(d)
                 : "r"(a), "r"(b), "r"(c));
  }
};
```

**右下角图示**：`SM61_DP4A` 执行 $M=1, N=1, K=4$ 的单线程 4 路 INT8 点积累加——A 为 $1 \times 4$ 行向量（`T0 V0..V3`），B 为 $4 \times 1$ 列向量（`T0 V0..V3`），C 为 $1 \times 1$ 标量累加器（`T0 V0`）。

**左下角注释**：请注意**硬件架构寄存器接口**（`ARegisters = uint32_t[1]`，单个 32 位寄存器打包 4 字节）与**逻辑元素类型**（`ElementAVal = int8_t`，4 个逻辑值）之间的区分。

---

### Slide 61 · Volta FP16 8×8×4 MMA：`SM70_8x8x4_F32F16F16F32_NT`

![Slide 61：Volta FP16 8×8×4 MMA 布局与 Traits](/assets/slides/lecture-057/slide-61.jpg)

**主标题**：Volta FP16 8x8x4 MMA

**左侧 `MMA_Traits` 代码**：
```cpp
template <>
struct MMA_Traits<SM70_8x8x4_F32F16F16F32_NT>
{
  using ElementDVal = float;
  using ElementAVal = half_t;
  using ElementBVal = half_t;
  using ElementCVal = float;

  using Shape_MNK = Shape<_8, _8, _4>;

  using ThrID = Layout<Shape <_4,  _2>,
                       Stride<_1, _16>>;

  // (T8,V4) -> (M8,K4)
  using ALayout = Layout<Shape <Shape <_4, _2>, _4>,
                         Stride<Stride<_8, _4>, _1>>;

  // (T8,V4) -> (N8,K4)
  using ALayout = Layout<Shape <Shape <_4, _2>, _4>,
                         Stride<Stride<_8, _4>, _1>>;

  // (T8,V8) -> (M8,N8)
  using CLayout = Layout<Shape <Shape <_2,  _2, _2>, Shape <_2, _2,  _2>>,
                         Stride<Stride<_1, _16, _4>, Stride<_8, _2, _32>>>;
};
```
> 校注：原幻灯片中第 2 个 `ALayout` 为排版笔误，实际应为 `using BLayout = ...;`（上方注释已标明 `(T8,V4) -> (N8,K4)`）。

**右侧 `SM70_8x8x4_F32F16F16F32_NT` 线程-值分布图解析**：
- 协作线程集合由 `ThrID = (_4, _2) : (_1, _16)` 确定，共 **8 条线程**（Quadpair：`T0, T1, T2, T3` 与 `T16, T17, T18, T19`），图中按颜色分为蓝（T0/T16）、绿（T1/T17）、黄（T2/T18）、红（T3/T19）；
- **A（$8 \times 4$）**：每列对应同一对线程（如第 0 列前 4 行为 `T0 V0..V3`，后 4 行为 `T16 V0..V3`）；
- **B（$4 \times 8$，即 $K \times N$ 视图）**：每行对应同一对线程（如第 0 行前 4 列为 `T0 V0..V3`，后 4 列为 `T16 V0..V3`）；
- **C（$8 \times 8$）**：每条线程持有 8 个 FP32 累加器（`V0..V7`），按交错 $2 \times 2$ 象限排布在 $8 \times 8$ 输出块中。

---

### Slide 62 · Ampere FP64 8×8×4 MMA：`SM80_8x8x4_F64F64F64F64_TN`

![Slide 62：Ampere FP64 8×8×4 MMA 布局与 Traits](/assets/slides/lecture-057/slide-62.jpg)

**主标题**：Ampere FP64 MMA

**左侧 `MMA_Traits` 代码**：
```cpp
template <>
struct MMA_Traits<SM80_8x8x4_F64F64F64F64_TN>
{
  using ElementDVal = double;
  using ElementAVal = double;
  using ElementBVal = double;
  using ElementCVal = double;

  using Shape_MNK = Shape<_8, _8, _4>;

  using ThrID = Layout<_32>;

  // (T32,V1) -> (M8,K4)
  using ALayout = Layout<Shape <Shape < _4, _8>, _1>,
                         Stride<Stride< _8, _1>, _0>>;

  // (T32,V1) -> (N8,K4)
  using BLayout = Layout<Shape <Shape < _4, _8>, _1>,
                         Stride<Stride< _8, _1>, _0>>;

  // (T32,V2) -> (M8,N8)
  using CLayout = Layout<Shape <Shape < _4, _8>, _2>,
                         Stride<Stride<_16, _1>, _8>>;
};
```

**右侧 `SM80_8x8x4_F64F64F64F64_TN` 线程-值分布图解析**：
- 由整个 Warp 的 **32 条线程**（`T0..T31`）协作执行；
- **A（$8 \times 4$）**：每行 4 条连续线程（第 0 行为 `T0..T3`，第 1 行为 `T4..T7`，……，第 7 行为 `T28..T31`），每线程持有 1 个 `double`（`V0`）；
- **B（$4 \times 8$，$K \times N$ 视图）**：每列 4 条连续线程（第 0 列为 `T0..T3`，第 1 列为 `T4..T7`，……，第 7 列为 `T28..T31`），每线程持有 1 个 `double`（`V0`）；
- **C（$8 \times 8$）**：每行 4 条线程各持相邻 2 个元素（`V0, V1`），例如第 0 行为 `T0 V0, T0 V1, T1 V0, T1 V1, T2 V0, T2 V1, T3 V0, T3 V1`。

---

### Slide 63 · Ampere / Turing FP16 16×8×8 MMA：`SM80_16x8x8_F32F16F16F32_TN`

![Slide 63：Ampere/Turing FP16 16×8×8 MMA 布局与 Traits](/assets/slides/lecture-057/slide-63.jpg)

**主标题**：Ampere/Turing FP16 MMA

**左侧幻灯片代码**：
```cpp
template <>
struct MMA_Traits<SM80_16x8x8_F32F16F16F32_TN>
{
  using ElementDVal = float;
  using ElementAVal = half_t;
  using ElementBVal = half_t;
  using ElementCVal = float;

  using Shape_MNK = Shape<_16, _8, _8>;

  using ThrID = Layout<_32>;

  // (T32,V4) -> (M16,K8)
  using ALayout = Layout<Shape <Shape < _4, _8>, _1>,
                         Stride<Stride< _8, _1>, _0>>;

  // (T32,V2) -> (N8,K8)
  using BLayout = Layout<Shape <Shape < _4, _8>, _1>,
                         Stride<Stride< _8, _1>, _0>>;

  // (T32,V4) -> (M16,N8)
  using CLayout = Layout<Shape <Shape < _4, _8>, _2>,
                         Stride<Stride<_16, _1>, _8>>;
};
```
> 校注：原幻灯片中 `ALayout / BLayout / CLayout` 的模板体误保留了上一页 FP64 8×8×4 的步长文本，但上方注释与右侧 `SM80_16x8x8_F32F16F16F32_TN` 矢量分布图展示了真实的 $16 \times 8 \times 8$ 排布（CUTLASS 真实源码中 `ALayout` 为 `((_4,_8),(_2,_2)):((_32,_1),(_16,_8))`，`BLayout` 为 `((_4,_8),_2):((_16,_1),_8)`，`CLayout` 为 `((_4,_8),(_2,_2)):((_32,_1),(_16,_8))`）。

**右侧 `SM80_16x8x8_F32F16F16F32_TN` 线程-值分布图解析**：
- 32 条线程（`T0..T31`）协作执行 $16 \times 8 \times 8$ 乘加；
- **A（$16 \times 8$）**：每线程持有 4 个 `half_t`（`V0..V3`），上半 $8 \times 8$ 为每线程沿 K 连续的 `V0, V1`，下半 $8 \times 8$（行 `8..15`）为同一线程的 `V2, V3`；
- **B（$8 \times 8$，$K \times N$ 视图）**：每线程持有 2 个 `half_t`（沿 K 方向连续的 `V0, V1`）；
- **C（$16 \times 8$）**：每线程持有 4 个 `float`（上半 $8 \times 8$ 为沿 N 连续的 `V0, V1`，下半 $8 \times 8$ 为 `V2, V3`）。

---

### Slide 64 · Hopper FP16 Warpgroup MMA：`SM90_64x16x16_F32F16F16_SS`

![Slide 64：Hopper FP16 Warpgroup SS MMA 布局与 Traits](/assets/slides/lecture-057/slide-64.jpg)

**主标题**：Hopper FP16 SS MMA

**左侧 `MMA_Traits` 代码**：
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

  using ThrID = Layout<_128>;

  using ALayout = GMMA::ABLayout<64, 16>;
  using BLayout = GMMA::ABLayout<16, 16>;
  using CLayout = Layout<Shape <Shape <  _4, _8,  _4>, Shape < _2, _2,   _2>>,
                         Stride<Stride<_128, _1, _16>, Stride<_64, _8, _512>>>;
};
```
> 校注：原幻灯片第 4 行首词印刷为大写 `Using`，此处按标准 C++ 语法写作 `using`。

**右侧 `SM90_64x16x16_F32F16F16_SS` 布局图解析**：
- 协作粒度升级为 **128 条线程（一个 Warpgroup = 4 个 Warp）**；
- `SS` 表示操作数 A 与 B 均直接来自**共享内存描述符**（`GMMA::smem_desc`），无需先加载到寄存器，因此在右侧图中 A（$64 \times 16$）与 B（$16 \times 16$）呈统一的蓝紫色块（由整个 Warpgroup 共享访问，并非逐线程私有寄存器）；
- 累加器 C（$64 \times 16$）仍驻留在 128 条线程的寄存器中，每条线程持有 8 个 FP32 值（`(_2, _2, _2)`），图中纵向切分为 4 个 16 行 Warp 条带、横向呈现四色线程循环排布。

**左下角工程说明（NOTE）**：在实际工程中，我们不会为指令形状选用如此小的 $N$ 维度（16）——理想情况下，应选择与分块形状匹配的大 $N$ 模式，例如 `128`。

---

### Slide 65 · `MMA_Atom`：基本构造积木

![Slide 65：MMA_Atom 基本构造积木](/assets/slides/lecture-057/slide-65.jpg)

**主标题**：`MMA_Atom`  
**副标题**：基本构造积木（The basic building block）

**左侧架构流**：
- **`MMA_Op`**（原始 PTX 指令，Raw PTX）+ **`MMA_Traits`**（PTX 元信息，PTX meta-info）
- $\Downarrow$ 汇聚构成 **`MMA_Atom`**
  - 带类型检查的调用接口（Checked call interfaces）；
  - 寄存器片段生成（Fragment generation）。

**中间代码示例**：
```cpp
MMA_Atom mma = MMA_Atom<SM90_16x8x4_F64F64F64F64_TN>{};

print_latex(mma);
```

**右侧 `print_latex(mma)` 矢量图解析**：展示 Hopper 架构 32 线程 FP64 $16 \times 8 \times 4$ 原子指令的寄存器布局——A（$16 \times 4$）中每条线程在行 $r$ 与行 $r+8$ 各持 1 个值（`V0, V1`）；B（$4 \times 8$）中每条线程持 1 个值（`V0`）；C（$16 \times 8$）中每条线程在行 $r$ 持相邻 2 个值（`V0, V1`）、在行 $r+8$ 持相邻 2 个值（`V2, V3`）。

---

### Slide 66 · `TiledMMA`：以 2×2 Warp 平铺构造更大矩阵乘

![Slide 66：TiledMMA 以 2×2 Warp 平铺构造更大运算](/assets/slides/lecture-057/slide-66.jpg)

**主标题**：`TiledMMA`  
**副标题**：构造更大规模的运算（Construct larger operations）

**左侧架构流新增一层**：
- `MMA_Op`（Raw PTX）+ `MMA_Traits`（PTX meta-info）$\to$ `MMA_Atom`（Checked call interfaces, Fragment generation）$\to$ **`TiledMMA`**
  - `MMA_Atom` 的布局（Layout of `MMA_Atoms`）；
  - 分区工具集（Partition utilities）。

**底部代码示例**：
```cpp
Tiled_MMA mma = make_tiled_mma(SM90_16x8x4_F64F64F64F64_TN{},
                               Layout<Shape<_2, _2>>{}); // 2x2 warps

print_latex(mma);
```

**右侧 `print_latex(mma)` 矢量图解析**：将 $16 \times 8 \times 4$ 原子按 `2×2` 个 Warp（共 4 个 Warp = 128 条线程 `T0..T127`）在 M、N 方向平铺，整体 MMA 形状扩大至 **$32 \times 16 \times 4$**：
- **A（$32 \times 4$）**：沿 M 方向堆叠 2 个 Warp（上半 16 行由 `T0..T31` 负责，下半 16 行由 `T32..T63` 负责；N 方向的另一组 2 个 Warp 复用相同的 A 数据）；
- **B（$4 \times 16$）**：沿 N 方向并排 2 个 Warp（左 8 列由 `T0..T31`，右 8 列由 `T64..T95`；M 方向的另一组 Warp 复用相同的 B 数据）；
- **C（$32 \times 16$）**：划分为 $2 \times 2$ 四个 $16 \times 8$ 象限，分别由 4 个 Warp 独立累加。

---

### Slide 67 · `TiledMMA` 进阶：施加 M 维置换优化行局部性

![Slide 67：TiledMMA 进阶：对 M 维施加置换布局](/assets/slides/lecture-057/slide-67.jpg)

**主标题**：`TiledMMA`  
**副标题**：构造更大规模的运算（Construct larger operations）

**左侧架构流**：保持 `MMA_Op` + `MMA_Traits` $\to$ `MMA_Atom` $\to$ `TiledMMA`。

**底部代码示例（新增第 3 个置换参数 `Permute M`）**：
```cpp
Tiled_MMA mma = make_tiled_mma(SM90_16x8x4_F64F64F64F64_TN{},
                               Layout<Shape<_2, _2>>{},  // 2x2 warps
                               Tile<Layout<_8, _2>>{});  // Permute M

print_latex(mma);
```

**右侧 `print_latex(mma)` 矢量图变化解析**：对比 Slide 66，在 M 维度施加置换 `Tile<Layout<_8, _2>>{}` 后，原本相隔 8 行的同一线程元素被重排为**相邻行**——例如线程 `T0` 在 A 中的 `V0` 与 `V1` 从原先的第 0 行和第 8 行变为紧邻的第 0 行和第 1 行，在 C 中的 `V0, V1` 与 `V2, V3` 同样从第 0 行和第 8 行变为第 0 行和第 1 行；`T4` 紧随其后占据第 2、3 行，依此类推。这种置换使单线程访问的行片段变得连续紧凑，便于向量化读写并减少指令发射开销。

---

### Slide 68 · `ThrMMA`：获取单线程的分区切片视角

![Slide 68：ThrMMA 获取单线程分区切片视角](/assets/slides/lecture-057/slide-68.jpg)

**主标题**：`ThrMMA`  
**副标题**：单个线程视角的分区（A thread's view of the partition）

**左侧完整四层架构流**：
- `MMA_Op`（Raw PTX）+ `MMA_Traits`（PTX meta-info）
- $\to$ `MMA_Atom`（Checked call interfaces, Fragment generation）
- $\to$ `TiledMMA`（Layout of `MMA_Atoms`, Partition utilities）
- $\to$ **`ThrMMA`**
  - `TiledMMA` 的单线程切片（Thread slice of a `TiledMMA`）；
  - 分区 + 切片工具集（Partition+Slicing utilities）。

**中间代码示例**：
```cpp
ThrMMA thr_mma = tiled_mma.get_slice(threadIdx.x);
```

**右侧矢量图解析**：在 $32 \times 16 \times 4$ 的 `TiledMMA` 全局网格中，其余 127 条线程全部灰化，仅用蓝紫色高亮单个线程 **`T24`** 的视角：
- 在 **A（$32 \times 4$）** 中：仅占用第 12–13 行第 0 列的 2 个单元格（`T24 V0`, `T24 V1`）；
- 在 **B（$4 \times 16$）** 中：仅占用第 0 行第 6 列的 1 个单元格（`T24 V0`）；
- 在 **C（$32 \times 16$）** 中：仅占用第 12–13 行第 0–1 列的 4 个单元格（`T24 V0, V1, V2, V3`）。

---

### Slide 69 · `ThrMMA` 实战：完整分区、寄存器片段与主循环代码

![Slide 69：ThrMMA 完整分区、寄存器片段分配与主循环代码](/assets/slides/lecture-057/slide-69.jpg)

**主标题**：`ThrMMA`  
**副标题**：单个线程视角的分区（A thread's view of the partition）

**左侧架构流与右侧图示**：与 Slide 68 一致，展示完整四层抽象栈及线程 `T24` 在 A、B、C 中的局部视图。

**中间完整内核执行代码（原幻灯片全文）**：
```cpp
Tensor sA = make_tensor(ptrA, Shape<_64, _16>{})); // (64,16)
Tensor sB = make_tensor(ptrB, Shape<_32, _16>{})); // (32,16)
Tensor gC = make_tensor(ptrC, Shape<_64, _32>{})); // (64,32)

ThrMMA thr_mma = mma.get_slice(threadIdx.x);

Tensor tCsA = thr_mma.partition_A(sA);             // (2,M',K')
Tensor tCsB = thr_mma.partition_B(sB);             // (1,N',K')
Tensor tCgC = thr_mma.partition_C(gC);             // (4,M',N')

Tensor tCrA = thr_mma.make_fragment_A(tCsA);       // (2,M',K')
Tensor tCrB = thr_mma.make_fragment_B(tCsB);       // (1,N',K')
Tensor tCrC = thr_mma.make_fragment_C(tCgC);       // (4,M',N')

copy(tCsA, tCrA);
copy(tCsB, rCrB);
clear(tCrC);

for (int m = 0; m < size<1>(rC); ++m) {
  for (int n = 0; n < size<2>(rC); ++n) {
    for (int k = 0; k < size<2>(rA); ++k) {
      mma.call(tCrA(_, m, k), tCrB(_, n, k), tCrC(_, m, n));
} } }

copy(tCrC, tCgC);
```

> 校注：原幻灯片代码存在几处笔误——前 3 行 `make_tensor(...)` 末尾多出一个右括号 `)`；第 16 行 `rCrB` 应为 `tCrB`；循环边界中的 `rC` 与 `rA` 分别对应前文定义的 `tCrC` 与 `tCrA`。此外，三层 `mma.call` 循环在生产代码中可直接等价调用泛型算法 `cute::gemm(mma, tCrA, tCrB, tCrC)`。

**执行流程拆解**：
1. **构造块级张量视图**：`sA`（$64 \times 16$）、`sB`（$32 \times 16$）、`gC`（$64 \times 32$）；
2. **获取线程视角**：`mma.get_slice(threadIdx.x)` 得到 `thr_mma`；
3. **张量分区（Partition）**：`partition_A/B/C` 将源张量重排为 `(MMA_Val, MMA_M/N, MMA_K/N)` 形状，使第 0 维精确匹配单条 MMA 指令每线程所需的值数量（A 为 2、B 为 1、C 为 4），后两维为平铺重复次数 `M', N', K'`；
4. **分配寄存器片段（Fragment）**：`make_fragment_A/B/C` 在寄存器文件中创建与指令寄存器格式完全同构的 `tCrA`、`tCrB`、`tCrC`；
5. **搬运、清零、计算与写回**：先用 `copy` 将 A、B 从共享内存搬入寄存器并 `clear(tCrC)`，再逐 `(m, n, k)` 迭代调用 `mma.call` 发射硬件矩阵乘指令，最终用 `copy(tCrC, tCgC)` 将累加结果写回全局内存。
