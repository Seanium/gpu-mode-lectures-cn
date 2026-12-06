本讲由芬兰阿尔托大学（Aalto University）的 **Erik Schultheis**（GPU MODE Discord `@ngc92`）主讲，主题为 *8-Bit Integer Matmul on Turing GPUs (Part I) — or: Using Tensorcores without Inline Assembly*（2025 年 2 月 8 日）。课程以教学与性能分析为导向，演示如何在不手写内联 PTX/SASS 汇编的前提下，仅借助标准 CUDA C++ 与 `nvcuda::wmma` 接口在 NVIDIA Turing（Quadro RTX 4000 / TU104）上实现并逐步优化 INT8 整数矩阵乘法：从朴素 WMMA 实现出发，依次完成 $B$ 矩阵转置合并访存、$3 \times 3$ 寄存器分块、9-Warp 共享内存复用、Fragment 布局就地重排与离线预重排，将 $n = 15040$ 方阵乘法耗时从 1482.5 ms 降至 178.3 ms（主核函数加速约 8.3 倍，Tensor Core 利用率达约 40%）。

---

## 1. 前置背景与实验环境（Slides 01–09）

### Slide 01 · 封面：Turing GPU 上的 8-Bit 整数矩阵乘法（第一部分）

![Slide 01：封面——Turing GPU 上的 8-Bit 整数矩阵乘法](/assets/slides/lecture-042/slide-01.jpg)

- **标题**：Turing GPU 上的 8-Bit 整数矩阵乘法（第一部分）（*8-Bit Integer Matmul on Turing GPUs (Part I)*）
- **副标题**：或者说：不使用内联汇编驱动 Tensor Core（*or: Using Tensorcores without Inline Assembly*）
- **讲者**：Erik Schultheis¹
- **日期**：2025 年 2 月 8 日
- **机构脚注**：¹ 芬兰赫尔辛基，阿尔托大学（Aalto University, Helsinki, Finland）

---

### Slide 02 · 章节页：前置知识

![Slide 02：章节页——前置知识](/assets/slides/lecture-042/slide-02.jpg)

- **章节标题**：前置知识（*Preliminaries*）

---

### Slide 03 · 演示的核心目标

![Slide 03：本讲核心目标为教学导向](/assets/slides/lecture-042/slide-03.jpg)

本演示文稿的主要目标是**教学**（*The main goal of this presentation is educational*）。

---

### Slide 04 · 为什么选择 8-Bit 整数矩阵乘法作为教学案例？

![Slide 04：为什么选择 8-bit 整数矩阵乘法进行教学](/assets/slides/lecture-042/slide-04.jpg)

**横跨多种现代硬件的有趣计算问题**

- **AVX**：缺乏与浮点乘加（FMA）直接对应的 8-bit 整数指令。
- **AVX512-VNNI**：提供有符号 $\times$ 无符号的点积累加指令。
- **CUDA（非 Tensor Core 路径）**：提供 `dp4a`（4 路 8-bit 整数点积累加）指令。
- **TensorCore（Turing 及更新架构）**：原生硬件支持 8-bit 整数矩阵乘累加。

**可测试性与确定性（Testability and Determinism）**

- 计算结果与运算执行顺序无关。
- 无需为正确性校验费心校准浮点误差容限（tolerance）。

---

### Slide 05 · 目标与非目标

![Slide 05：本讲目标与非目标范围界定](/assets/slides/lecture-042/slide-05.jpg)

- 演示直接在 CUDA 中使用 Tensor Core 的基础方法。
- 代码仅面向「规整（nice）」矩阵：大尺寸、方阵，且矩阵维度可被较大的 2 的幂次整除。
- 针对 **Quadro RTX 4000（Turing TU104 架构）** 进行性能优化。
- 不使用异步内存拷贝（async memcpy），不使用异步 MMA（async mma），不涉及稀疏性（sparsity）；Turing 的硬件特性更少 $\implies$ 复杂度更低。

---

### Slide 06 · 动手实践平台：Aalto 2025 Open 习题列表

![Slide 06：Aalto 2025 Open 习题列表与访问二维码](/assets/slides/lecture-042/slide-06.jpg)

**你可以亲自上手尝试！**

右侧卡片展示 **Aalto 2025 Open** 课程评测网站二维码及网址 `ppc-exercises.cs.aalto.fi`。

左侧截图列出了该公开课中与 8-bit 整数矩阵乘法（I8MM）相关的完整递进任务列表（包含尝试次数、得分、满分、星级难度与满分截止日期）：

| 任务编号与名称 | 任务说明 | 满分 | 难度 |
| --- | --- | --- | --- |
| **I8MM2: CPU baseline** | 实现简单的串行基线方案，暂不使用任何并行化，先确保功能正确 | 3 | ★ |
| **I8MM3: fast CPU** | 使用多线程、指令级并行、向量化及寄存器/缓存复用实现高性能 CPU 方案 | 5 | ★☆ |
| **I8MM4: GPU baseline** | 实现 GPU 基线方案 | 3 | ★ |
| **I8MM5: fast GPU** | 使用常规（可移植）CUDA 实现高性能 GPU 方案 | 3 | ★★ |
| **I8MM6: Tensorcore baseline** | 实现 Tensor Core 基线方案，暂不使用数据复用；属于技术限定题，必须使用 Tensor Core | 4 | ★★ |
| **I8MM9a: CPU AVX512-VNNI** | 使用 AVX512-VNNI 指令实现高性能 CPU 方案 | 4+2 | ★★ |
| **I8MM9b: SIMD GPU** | 使用 Turing 专用 SIMD 指令实现高性能 GPU 方案；技术限定题，必须使用 `__dp4a` 内建函数 | 4+2 | ★★ |
| **I8MM9c: fast Tensorcore** | 实现高性能 Tensor Core 方案 | 7+2 | ★★★ |

---

### Slide 07 · 动手实践平台：在线提交代码界面

![Slide 07：Aalto 2025 Open 在线提交代码界面](/assets/slides/lecture-042/slide-07.jpg)

**你可以亲自上手尝试！**（右侧继续展示 **Aalto 2025 Open** 二维码与 `ppc-exercises.cs.aalto.fi`）

左侧截图展示了任务 `I8MM9c` 的在线提交表单：
- **Upload your solution as a file here...**：提示上传包含 `I8MM9c` 解法的文件 `i8mm.cu`（附 `Browse...` 文件选择按钮）。
- **... or copy-paste your code here**：支持直接粘贴代码文本并点击 `Submit` 提交评测。

---

### Slide 08 · 动手实践平台：自动化测试流水线

![Slide 08：在线评测自动化测试流水线图示](/assets/slides/lecture-042/slide-08.jpg)

**你可以亲自上手尝试！**（在前一页提交表单下方新增自动评测流程图）

图示标题为 **What I have tried to do so far...**，展示了提交后的自动化验证管线：
1. 并行执行内存与越界检查：`test-asan`（CPU 端 AddressSanitizer）与 `test-memcheck`（CUDA 内存检查）。
2. 汇聚进入功能正确性测试：`test`。
3. 通过后进入基准测试前校验：`test-benchmark`。
4. 最终执行性能打分测试：`benchmark`。

---

### Slide 09 · 动手实践平台：基准性能评测报告示例

![Slide 09：在线评测系统输出的基准性能表格示例](/assets/slides/lecture-042/slide-09.jpg)

**你可以亲自上手尝试！**（在流程图下方进一步展示完整基准测试结果表）

评测系统针对不同规模的基准用例输出运行时间、时钟周期、指令数、线程数、运算量及等效算力（以 GFLOPS 计，此处实际对应整数操作每秒 GOPS）：

| Benchmark | Time | Cycles | Instr. | Threads | Operations | GFLOPS |
| --- | --- | --- | --- | --- | --- | --- |
| `benchmarks/1a` | `0.0021 s` | $2.5 \times 10^6$ | $2.6 \times 10^6$ | `1.00` | $2.0 \times 10^9$ | `963.2` |
| `benchmarks/1b` | `0.0013 s` | $3.1 \times 10^6$ | $3.3 \times 10^6$ | `1.00` | $2.0 \times 10^9$ | `1547.9` |
| `benchmarks/2a` | `0.0096 s` | $11.4 \times 10^6$ | $23.4 \times 10^6$ | `1.00` | $432.0 \times 10^9$ | `45210.0` |
| `benchmarks/2b` | `0.1157 s` | $428.0 \times 10^6$ | $1.0 \times 10^9$ | `1.00` | $6804.1 \times 10^9$ | `58805.8` |
| **`benchmarks/3`** | **`0.6145 s`** | $2.7 \times 10^9$ | $6.2 \times 10^9$ | `1.00` | $47775.7 \times 10^9$ | **`77742.6`** |

---

## 2. 自定义矩阵乘法的测试方法论（Slides 10–17）

### Slide 10 · 如何测试自定义矩阵乘法：编码者视角（一）

![Slide 10：编码者视角——仅用随机矩阵检验是否足够](/assets/slides/lecture-042/slide-10.jpg)

**编码者视角（Coder's perspective）**

- 把两个随机矩阵相乘，核对结果，这样就大功告成了吗？

---

### Slide 11 · 如何测试自定义矩阵乘法：编码者视角（二）

![Slide 11：编码者视角——表面上可以，实际上不够](/assets/slides/lecture-042/slide-11.jpg)

**编码者视角（Coder's perspective）**

- 把两个随机矩阵相乘，核对结果，这样就大功告成了吗？

本页在右侧叠出经典海盗表情包配文：**“Well yes, but actually no”**（表面上算是，但实际上并不是）——单纯用随机矩阵只能判断「对或错」，一旦出错几乎无法提供用于定位 Bug 的有效调试线索。

---

### Slide 12 · 如何测试自定义矩阵乘法：从测试用例提取有用信息

![Slide 12：编码者视角——从测试用例中提取有用信息](/assets/slides/lecture-042/slide-12.jpg)

**编码者视角（Coder's perspective）**

- 把两个随机矩阵相乘，核对结果，这样就大功告成了吗？
- **新增要点**：从测试用例中提取**有用**（*useful*）的诊断信息。

---

### Slide 13 · 如何测试自定义矩阵乘法：使用小矩阵

![Slide 13：编码者视角——使用小矩阵便于人工排查](/assets/slides/lecture-042/slide-13.jpg)

**编码者视角（Coder's perspective）**

- 把两个随机矩阵相乘，核对结果，这样就大功告成了吗？
- 从测试用例中提取**有用**的诊断信息。
- **新增要点**：使用小尺寸矩阵（便于直接打印完整矩阵并逐元素核查）。

---

### Slide 14 · 如何测试自定义矩阵乘法：使用特殊矩阵

![Slide 14：编码者视角——大矩阵乘以单位矩阵](/assets/slides/lecture-042/slide-14.jpg)

**编码者视角（Coder's perspective）**

- 把两个随机矩阵相乘，核对结果，这样就大功告成了吗？
- 从测试用例中提取**有用**的诊断信息。
- 使用小尺寸矩阵。
- **新增要点**：使用特殊矩阵——大矩阵 $\times$ 单位矩阵（可直观暴露元素错位、转置或越界）。

---

### Slide 15 · 如何测试自定义矩阵乘法：使用结构化矩阵

![Slide 15：编码者视角——常系数分块结构化矩阵](/assets/slides/lecture-042/slide-15.jpg)

**编码者视角（Coder's perspective）**

- 把两个随机矩阵相乘，核对结果，这样就大功告成了吗？
- 从测试用例中提取**有用**的诊断信息。
- 使用小尺寸矩阵。
- 使用特殊矩阵：大矩阵 $\times$ 单位矩阵。
- **新增要点**：使用结构化矩阵——由常系数子块（tiles of constant coefficients）拼成的矩阵。

---

### Slide 16 · 如何测试自定义矩阵乘法：关注对错空间分布模式

![Slide 16：编码者视角——正确与错误元素的空间模式往往比数值更有价值](/assets/slides/lecture-042/slide-16.jpg)

**编码者视角（Coder's perspective）**

- 把两个随机矩阵相乘，核对结果，这样就大功告成了吗？
- 从测试用例中提取**有用**的诊断信息。
- 使用小尺寸矩阵。
- 使用特殊矩阵：大矩阵 $\times$ 单位矩阵。
- 使用结构化矩阵：由常系数子块拼成的矩阵。
- **新增要点**：结果中「正确 / 错误」位置的空间分布模式（pattern），往往比具体出错的数值本身更有诊断价值。

---

### Slide 17 · 如何测试自定义矩阵乘法：计算验证视角

![Slide 17：计算验证视角——慢速参考算法、Freivalds 算法与 cuBLAS 比对](/assets/slides/lecture-042/slide-17.jpg)

**计算验证视角（Computational perspective）**

- 使用慢速（但易于验证正确性）的算法计算参考结果：两者运行速度相差**多个数量级**！
- 利用恒等式 $C = AB \implies Cx = A(Bx)$，仅通过开销低得多的矩阵-向量乘法，即可**以极高概率**检测出错误ᵃ。
- 与可信赖的高性能数学库（cuBLAS）结果进行比对。

> 脚注 ᵃ：`en.wikipedia.org/wiki/Freivalds%27_algorithm`（Freivalds 随机检验算法）

---

## 3. 朴素 Tensor Core 矩阵乘法实现与基准诊断（Slides 18–39）

### Slide 18 · 章节页：Tensor Core 矩阵乘法的朴素实现

![Slide 18：章节页——Tensor Core 矩阵乘法的朴素实现](/assets/slides/lecture-042/slide-18.jpg)

- **章节标题**：Tensor Core 矩阵乘法：朴素实现（*Tensor core matrix multiplication: The naive implementation*）

---

### Slide 19 · 矩阵乘法的不同视角

![Slide 19：矩阵乘法的自底向上与自顶向下两种视角](/assets/slides/lecture-042/slide-19.jpg)

将矩阵 $A \in \mathcal{I}_8^{m \times k}$ 与 $B \in \mathcal{I}_8^{k \times n}$ 相乘，得到输出矩阵 $C \in \mathcal{I}_{32}^{m \times n}$。

**自底向上（Bottom-up）**

将结果矩阵的单个元素计算为行与列的内积：

$$c_{ij} = \sum_{k} a_{ik} b_{kj}$$

由此导出朴素的 $\mathcal{O}(n^k)$ 算法（注：原幻灯片指数位置笔误，方阵情形应为 $\mathcal{O}(n^3)$，一般维度为 $\mathcal{O}(mnk)$）。

**自顶向下（Top-down）**

将大矩阵乘法分解为更小的子矩阵乘积：

$$C = \begin{pmatrix} A_{11}B_{11} + A_{12}B_{21} & A_{11}B_{12} + A_{12}B_{22} \\ A_{21}B_{11} + A_{22}B_{21} & A_{21}B_{12} + A_{22}B_{22} \end{pmatrix}$$

采用更优的分解方式（Strassen 算法）可将复杂度降至 $\mathcal{O}(n^{2.8})$。

> 脚注：`https://en.wikipedia.org/wiki/Strassen_algorithm`

---

### Slide 20 · 基于矩阵分片（Fragment）的朴素算法（一）：固定尺寸分块

![Slide 20：将矩阵按固定 16×16 尺寸划分为子块矩阵](/assets/slides/lecture-042/slide-20.jpg)

与其将矩阵分解为固定**数量**的子矩阵，我们也可以将其分解为固定**尺寸**的瓦片（tiles）。

从现在开始，假设 $n, m, k \bmod 16 = 0$。令：

$$A = \begin{pmatrix} A_{1:16;\; 1:16} & A_{1:16;\; 17:32} & \dots & A_{1:16;\; k-16:k} \\ \vdots & \ddots & \ddots & \vdots \\ A_{m-16:m;\; 1:16} & A_{m-16:m;\; 17:32} & \dots & A_{m-16:m;\; k-16:k} \end{pmatrix} =: \begin{pmatrix} A_{11} & A_{12} & \dots & A_{1k'} \\ \vdots & \ddots & \ddots & \vdots \\ A_{m'1} & A_{m'2} & \dots & A_{m'k'} \end{pmatrix}$$

那么（*then*）……

---

### Slide 21 · 基于矩阵分片的朴素算法（二）：子块级内积公式

![Slide 21：写出子块矩阵乘法的求和表达式](/assets/slides/lecture-042/slide-21.jpg)

承接 Slide 20 的 $16 \times 16$ 固定尺寸分块定义（假设 $n, m, k \bmod 16 = 0$，且 $A$ 记作块矩阵 $(A_{il})_{m' \times k'}$），本页补出输出分块 $C_{ij}$ 的计算公式：

$$C_{ij} = \sum_{l=1}^{k'} A_{il} B_{lj}$$

---

### Slide 22 · 基于矩阵分片的朴素算法（三）：由 Tensor Core 执行子块乘加

![Slide 22：标注子块乘积 A_il B_lj 由 Tensor Core 硬件完成](/assets/slides/lecture-042/slide-22.jpg)

承接 Slide 21，本页在乘积项下方加入花括号标注，指明每个 $16 \times 16 \times 16$ 子块乘加直接映射为一次 Tensor Core 硬件操作：

$$C_{ij} = \sum_{l=1}^{k'} \underbrace{A_{il} B_{lj}}_{\text{tensor core}}$$

---

### Slide 23 · CUDA 访问 Tensor Core 的编程接口（WMMA）

![Slide 23：CUDA 官方文档中的 WMMA fragment 类与核心函数签名](/assets/slides/lecture-042/slide-23.jpg)

本页展示了 CUDA 编程指南中 `nvcuda::wmma` 的核心 API 声明与文档说明：

```cpp
template<typename Use, int m, int n, int k, typename T, typename Layout=void> class fragment;

void load_matrix_sync(fragment<...> &a, const T* mptr, unsigned ldm);
void load_matrix_sync(fragment<...> &a, const T* mptr, unsigned ldm, layout_t layout);
void store_matrix_sync(T* mptr, const fragment<...> &a, unsigned ldm, layout_t layout);
void fill_fragment(fragment<...> &a, const T& v);
void mma_sync(fragment<...> &d, const fragment<...> &a, const fragment<...> &b, const fragment<...> &c, bool satf=false);
```

- **`fragment` 类说明**：一个重载类，保存分布在整个 Warp 所有线程中的一小块矩阵切片。矩阵元素映射到 `fragment` 内部存储的方式是**未指定**（unspecified）的，且在未来硬件架构上可能发生变化。
- **模板参数限制**：仅允许特定的模板参数组合。第一个模板参数 `Use` 指定该分片在矩阵运算中扮演的角色，允许的取值包括：
  - `matrix_a`：作为第一个被乘数矩阵 $A$；
  - `matrix_b`：作为第二个被乘数矩阵 $B$；
  - `accumulator`：作为源累加器 $C$ 或目标累加器 $D$。

---

### Slide 24 · 朴素算法：标量（单线程）版本

![Slide 24：标量朴素矩阵乘法核心循环代码](/assets/slides/lecture-042/slide-24.jpg)

作为与 WMMA 代码逐行对照的参考，本页给出标量版朴素矩阵乘法内核片段：

```cpp
// (i, j) iterate over output elements
// 1 result accumulator per thread
using result_t = int32_t;
using x_fragment_t = int8_t;
using y_fragment_t = int8_t;

result_t v;
v = 0;

for (int l = 0; l < k; l += 1) {
    x_fragment_t x; y_fragment_t y;
    x = A[i * k + l];
    y = B[j + l * n];
    v += x * y;
}

C[j + i * n] = v
```

- 注释说明：`(i, j)` 遍历输出矩阵的单个元素，每个线程维护 1 个结果累加器 `v`。

---

### Slide 25 · 朴素算法：Tensor Core（WMMA）版本

![Slide 25：将标量朴素算法逐行替换为 CUDA WMMA 接口](/assets/slides/lecture-042/slide-25.jpg)

将 Slide 24 的标量类型与操作逐一替换为 `wmma` 矩阵分片及同步原语，即可得到第一个 Tensor Core 朴素内核：

```cpp
// (i, j) iterate over output fragments
// 16 x 16 results per warp => 8 result accumulators per thread
using result_t = fragment<accumulator, 16, 16, 16, int32_t>;
using x_fragment_t = fragment<matrix_a, 16, 16, 16, int8_t, row_major>;
using y_fragment_t = fragment<matrix_b, 16, 16, 16, int8_t, row_major>;

result_t v;
fill_fragment(v, 0);

for (int l = 0; l < k; l += 16) {
    x_fragment_t x; y_fragment_t y;
    load_matrix_sync(x, A + i * 16 * k + l, k);
    load_matrix_sync(y, B + j * 16 + l * n, n);
    mma_sync(v, x, y, v);
}

store_matrix_sync(C + j * 16 + i * n * 16, v, m, mem_col_major);
```

- 注释说明：`(i, j)` 遍历输出分片；每个 Warp 计算 $16 \times 16 = 256$ 个输出元素 $\implies$ 平均每个线程持有 $256 / 32 = 8$ 个 `int32_t` 结果累加器。
- 内层循环步长由 `1` 变为 `16`，使用 `load_matrix_sync` 加载 $A$、$B$ 分片，由 `mma_sync` 完成 Tensor Core 乘累加，最后通过 `store_matrix_sync` 写回输出矩阵 $C$。

---

### Slide 26 · 悬念揭晓（一）：鼓声响起……

![Slide 26：悬念过渡页——准备揭晓朴素 WMMA 实现的实测性能](/assets/slides/lecture-042/slide-26.jpg)

- **标题**：鼓声响起……（*Drumroll...*）
- 空白过渡页，准备揭晓首个朴素 Tensor Core 核函数提交到评测系统的运行成绩。

---

### Slide 27 · 悬念揭晓（二）：朴素 WMMA 基准测试成绩

![Slide 27：朴素 WMMA 核函数通过全部测试并输出基准成绩](/assets/slides/lecture-042/slide-27.jpg)

评测系统反馈：**All tests passed!**（恭喜，代码通过了全部测试并完成了基准运行；最终评分以 `benchmarks/3.txt` 为准）：

| Benchmark | Time | Cycles | Instr. | Threads | Operations | GFLOPS |
| --- | --- | --- | --- | --- | --- | --- |
| `benchmarks/1a` | `0.0018 s` | $2.1 \times 10^6$ | $3.0 \times 10^6$ | `1.00` | $2.0 \times 10^9$ | `1133.9` |
| `benchmarks/1b` | `0.0017 s` | $2.0 \times 10^6$ | $2.8 \times 10^6$ | `1.00` | $2.0 \times 10^9$ | `1192.7` |
| `benchmarks/2` | `0.1160 s` | $353.4 \times 10^6$ | $854.9 \times 10^6$ | `1.00` | $432.0 \times 10^9$ | `3723.3` |
| **`benchmarks/3`** | **`1.5199 s`** | $6.7 \times 10^9$ | $15.5 \times 10^9$ | `1.00` | $6804.1 \times 10^9$ | **`4476.7`** |

---

### Slide 28 · 悬念揭晓（三）：与 Quadro RTX 4000 理论峰值（Speed of Light）对比

![Slide 28：4.48 TOPS 实测性能与 Quadro RTX 4000 114 TOPS 理论峰值对比](/assets/slides/lecture-042/slide-28.jpg)

在 Slide 27 基准表格下方给出结论，并在右侧贴出 NVIDIA Quadro RTX 4000 官方规格表：

- 每秒 40000 亿次运算（约 4.5 TOPS）听起来已经很多……
- 但这块 GPU 的理论极限（Speed of Light）约为 **114 TOPS**！（实测还不到峰值的 4%）

**右侧 Quadro RTX 4000 规格表要点**：
- 显存：8 GB GDDR6，256-bit 位宽，最高带宽 416 GB/s
- 计算核心：2304 个 CUDA Core、288 个 Tensor Core、36 个 RT Core
- 单精度性能：7.1 TFLOPS
- **Tensor 性能（绿框标出）**：**57.0 TFLOPS**（对应 FP16；INT8 吞吐翻倍，即约 **114 TOPS**）
- 接口与功耗：PCIe 3.0 x16；整板功耗 160 W（TGP 125 W），单槽主动散热

---

### Slide 29 · 性能瓶颈的核心追问：我的数据在哪？

![Slide 29：引用 Stephen Jones GTC 演讲——我的数据在哪？](/assets/slides/lecture-042/slide-29.jpg)

引用 NVIDIA CUDA 首席架构师 Stephen Jones 的经典演讲封面：
- 标题划掉了原本的「HOW GPU COMPUTING WORKS / WHY」，手写强调核心主题：**WHERE'S MY DATA?**（我的数据在哪？）
- 画面内署名：Stephen Jones, GTC 2021；页底引用标注：Stephen Jones, GTC'22。
- 借此点明 GPU 性能优化的首要铁律：算力极低时，几乎总是数据搬运与访存模式出了问题。

---

### Slide 30 · Tensor Core 指令内部的低效访存模式

![Slide 30：分析矩阵 B 行主序加载导致的非合并访存](/assets/slides/lecture-042/slide-30.jpg)

- `load_matrix_sync` 从全局内存读取数据，并将其分发到 Warp 内的各个线程，把输入分片的各部分存入各自线程的寄存器中。
- 对矩阵 $B$ 沿着 $k$ 维度的访问是**跨步**（strided）的。
- $\implies$ 导致**非合并读取（uncoalesced reads）**。

问题代码片段：

```cpp
using y_fragment_t = fragment<matrix_b, 16, 16, 16, int8_t, row_major>;
// ...
load_matrix_sync(y, B + j * 16 + l * n, n);
```

---

### Slide 31 · 朴素核函数的 Nsight Compute 内存视图

![Slide 31：Nsight Compute Memory Chart 展示朴素核函数的海量访存流量](/assets/slides/lecture-042/slide-31.jpg)

Nsight Compute **Memory Chart**（内存流量图）清晰展示了朴素行主序核函数的访存开销：

- **Global 路径**：发出 **8.31 G Inst** 全局内存指令，产生 **8.31 G Req** 全局读请求与 **7.07 M Req** 全局写请求。
- **Local / Texture / Surface 路径**：均为 `0.00 Inst`、`0.00 Req`（无寄存器溢出）。
- **Shared 路径**：`14.14 M Inst`（读、写各 `7.07 M Req`，由 `store_matrix_sync` 或编译器辅助逻辑触发）。
- **L1/TEX Cache**：命中率仅 **50.84%**；从 L2 向上拉取数据高达 **630.78 GB**，向 L2 写回 `3.61 GB`。
- **L2 Cache**：命中率 **84.35%**；仍需从设备显存（Device Memory）读取高达 **206.37 GB**，写回 `906.69 MB`。

---

### Slide 32 · 非合并访存引发的 Warp 停顿剖析

![Slide 32：Nsight Compute Warp State 统计显示严重的 LG Throttle 停顿](/assets/slides/lecture-042/slide-32.jpg)

上方展示 Nsight Compute **Warp State (All Cycles)** 条形图（横轴 0.0–100.0）：
- **`Stall LG Throttle`** 高居榜首，高达约 **63** 周期/每 Selected 周期，远超其他所有停顿原因；
- **`Stall Long Scoreboard`** 次之，约 **9** 周期；
- `Stall Not Selected`、`Stall Wait`、`Selected`、`Stall Barrier` 均不足 2 周期。

下方因果链总结：
- 非合并访存（Uncoalesced access）
- $\implies$ 挂起的加载请求队列（queue of outstanding loads）被迅速填满
- $\implies$ Warp 在尝试发射新的加载指令时被迫停顿（即 `LG Throttle` 停顿）。

---

### Slide 33 · 通过转置矩阵 $B$ 修复访存模式

![Slide 33：将矩阵 B 改为列主序 col_major 布局的修改高亮](/assets/slides/lecture-042/slide-33.jpg)

在代码中仅修改两处（幻灯片以浅蓝底色高亮标出）：将 `y_fragment_t` 的布局从 `row_major` 改为 `col_major`，并同步调整矩阵 $B$ 的指针寻址步长（预先对 $B$ 转置为 $B^T$，使沿 $k$ 维读取变为连续访存）：

```cpp
// (i, j) iterate over output fragments
// 16 x 16 results per warp => 8 result accumulators per thread
using result_t = fragment<accumulator, 16, 16, 16, int32_t>;
using x_fragment_t = fragment<matrix_a, 16, 16, 16, int8_t, row_major>;
using y_fragment_t = fragment<matrix_b, 16, 16, 16, int8_t, col_major>; // 修改 1

result_t v;
fill_fragment(v, 0);

for (int l = 0; l < k; l += 16) {
    x_fragment_t x; y_fragment_t y;
    load_matrix_sync(x, A + i * 16 * k + l, k);
    load_matrix_sync(y, B + j * 16 * k + l, k);                         // 修改 2
    mma_sync(v, x, y, v);
}

store_matrix_sync(C + j * 16 + i * n * 16, v, m, mem_col_major);
```

---

### Slide 34 · 如何获取转置矩阵 $B^T$？开销有多大？

![Slide 34：独立转置预处理核函数开销与 GEMM 加速对比表](/assets/slides/lecture-042/slide-34.jpg)

只需在矩阵乘法之前运行一个独立的转置核函数即可。转置复杂度为 $\mathcal{O}(n^2)$，而矩阵乘法复杂度为 $\mathcal{O}(n^3)$。

$\implies$ 预处理开销几乎可以忽略不计：

| $n = 15040$ | `row-major` | `col-major` |
| --- | --- | --- |
| `preproc`（预处理转置） | – | `6.198 ms` |
| `gemm`（矩阵乘主核函数） | `1482.537 ms` | `922.197 ms` |

仅花费 6.2 ms 的转置预处理，就换来了超过 560 ms 的主核函数耗时缩减。

---

### Slide 35 · 改进后核函数的内存视图对比

![Slide 35：Nsight Compute Memory Chart 对比——修复访存模式大幅降低内存传输量](/assets/slides/lecture-042/slide-35.jpg)

Nsight Compute **Memory Chart**（相较于 Slide 31 `row-major` 基线的差分对比）：

- **Global 路径**：指令数降至 **3.33 G Inst（-59.95%）**，全局读请求降至 **3.32 G Req（-60.00%）**；全局写请求维持 `7.07 M Req（+0.00%）`。
- **L1/TEX Cache**：命中率提升至 **53.31%（+4.87%）**；L2 至 L1 流量降至 **414.54 GB（-34.28%）**，写回 `3.59 GB（-0.57%）`。
- **L2 Cache**：命中率提升至 **86.49%（+2.54%）**；设备显存至 L2 读取流量大幅降至 **115.38 GB（-44.09%）**，写回 `906.31 MB（-0.04%）`。
- **Shared 路径**：保持 `14.14 M Inst`（`7.07 M Req` 读/写）不变。

结论：**修复访存模式显著减少了需要传输的数据总量！**

---

### Slide 36 · 这是否消除了 LG-Throttle 停顿？（一）

![Slide 36：Warp State 对比图显示 LG-Throttle 停顿几乎没有变短](/assets/slides/lecture-042/slide-36.jpg)

**这是否修复了 LG-Throttle 停顿？**

图中对比了新核函数（蓝色条）与旧核函数（绿色条）的 **Warp State (All Cycles)** 统计：
- 令人意外的是，代表 `Stall LG Throttle` 的蓝色条不仅没有明显缩短，反而略微高于绿色条（均在约 64 周期左右）；
- `Stall Long Scoreboard`、`Stall Not Selected`、`Stall Wait`、`Selected` 也几乎持平。

---

### Slide 37 · 这是否消除了 LG-Throttle 停顿？（二）：反问

![Slide 37：为什么 LG-Throttle 指标没有下降？](/assets/slides/lecture-042/slide-37.jpg)

在 Slide 36 的 Warp State 对比图下方提出关键疑问：

**没有？为什么？**（*No? Why?*）

---

### Slide 38 · 这是否消除了 LG-Throttle 停顿？（三）：指令混合比揭示真相

![Slide 38：Executed Instruction Mix 揭示总指令数暴降 45% 导致相对周期占比不变](/assets/slides/lecture-042/slide-38.jpg)

在「没有？为什么？」下方插入 Nsight Compute **Instruction Statistics** 对比面板：
- **Executed Instructions（执行指令总数）**：`17 365 390 800`（**-45.21%**）；平均每调度器 `120 592 991.67`（-45.21%）。
- **Issued Instructions（发射指令总数）**：`17 365 395 757`（**-45.21%**）；平均每调度器 `120 593 026.09`（-45.21%）。
- **Executed Instruction Mix（指令分布）**：
  - `LDG`（全局内存加载指令）出现断崖式下降（绿条超过 80 亿，蓝条降至约 33 亿）；
  - `IMAD`、`IADD3`、`SHF` 等地址计算指令同步大幅减少；
  - `IMMA`（Tensor Core 整数矩阵乘累加指令）保持完全不变（约 33 亿条）。

**核心解释**：停顿统计量衡量的单位是**每个 `Selected` 周期对应的停顿周期数（cycles spent in state per Selected cycle）**。由于我们不再需要大量冗余的加载与地址计算指令，分母（`Selected` 周期总数）大幅减少了，因此「平均每发射一条指令所等待的 LG Throttle 周期数」看起来并没有变小，尽管绝对总耗时已经大幅下降。

---

### Slide 39 · 过渡页：祭出标准核函数优化工具箱

![Slide 39：过渡页——需要动用标准 GPU 核函数优化工具箱](/assets/slides/lecture-042/slide-39.jpg)

**我们需要拿出标准的核函数优化工具箱了**（*We need to get out our standard kernel optimization toolkit*）。

---

## 4. 第一步优化：内存复用——寄存器与共享内存（Slides 40–58）

### Slide 40 · 章节页：第一步——内存复用

![Slide 40：章节页——第一步：内存复用](/assets/slides/lecture-042/slide-40.jpg)

- **章节标题**：第一步：内存复用（*Step 1: Memory reuse*）

---

### Slide 41 · GPU 内存层级结构：带宽与容量权衡

![Slide 41：FlashAttention 内存金字塔与 NVIDIA A100 SM 内存架构图](/assets/slides/lecture-042/slide-41.jpg)

本页并排展示两张经典 GPU 内存架构示意图，说明为什么必须逐级向上层高速存储搬运并复用数据：

- **左图（内存层级与带宽/容量金字塔，引自 FlashAttention）**：
  - 顶层 **GPU SRAM**（片上存储）：带宽约 **19 TB/s**，容量仅 **20 MB**；
  - 中层 **GPU HBM**（高带宽显存）：带宽约 **1.5 TB/s**，容量 **40 GB**；
  - 底层 **Main Memory（CPU DRAM）**：带宽 **12.8 GB/s**，容量 **> 1 TB**。
- **右图（NVIDIA CUDA 编程模型与 SM 内存拓扑，以 A100 为例）**：
  - 多个流式多处理器 `SM-0`、`SM-1`、…、`SM-(N-1)`，每个 SM 内部包含最顶层高速 **Registers**（每 SM 256 KB）与 **L1/SMEM**（每 SM 192 KB）及只读缓存（Read only）；
  - 所有 SM 向下共享统一 **L2 Cache**（40 MB）；
  - 最底层连接 **Global Memory**（DRAM，40 GB）。

> 参考文献与来源：
> - T. Dao, D. Fu, S. Ermon, A. Rudra, and C. Ré. *FlashAttention: Fast and memory-efficient exact attention with io-awareness* (2022). arXiv preprint arXiv:2205.14135.
> - `https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/`

---

### Slide 42 · 从复用最快的存储（寄存器）开始（一）

![Slide 42：每个 Warp 计算 3×3 分片以提升算术密度](/assets/slides/lecture-042/slide-42.jpg)

**从复用最快的存储开始**

与其让每个 Warp 只计算单个分片（每线程 8 个输出元素），不如让每个 Warp 一次同时处理 **$3 \times 3$ 个分片**。

$\implies$ 只需加载 **6 个输入分片**（3 个 $A$ 分片 + 3 个 $B$ 分片），即可计算 **9 个输出分片**；
「算术密度（arithmetic density）」提升至 **$3/2$**，而朴素核函数仅为 **$1/2$**（加载 2 个分片算 1 个输出分片）。

---

### Slide 43 · 从复用最快的存储（寄存器）开始（二）：与标量优化一脉相承

![Slide 43：寄存器分块复用与标量矩阵乘法优化步骤完全一致](/assets/slides/lecture-042/slide-43.jpg)

承接 Slide 42 全部内容（每 Warp 计算 $3 \times 3$ 分片，加载 6 个输入分片产出 9 个输出分片，算术密度由 $1/2$ 提高至 $3/2$），本页新增核心洞见：

- **这与优化普通标量矩阵乘法核函数的步骤完全一模一样！**（*Exactly the same procedure as when optimizing a scalar matmul kernel!*）

---

### Slide 44 · 每 Warp 处理 $3 \times 3$ 分片瓦片的实现代码

![Slide 44：每 Warp 3×3 寄存器分块外积循环代码](/assets/slides/lecture-042/slide-44.jpg)

```cpp
result_t v[3][3];
// ... initialize to zero
for (int l = 0; l < k; l += 16) {
    y_fragment_t y_fragments[3];
    for (int jj = 0; jj < 3; ++jj)
        load_matrix_sync(y_fragments[jj], B + (j + jj) * 16 * k + l, k);
    for (int ii = 0; ii < 3; ++ii) {
        x_fragment_t x;
        load_matrix_sync(x, A + (i + ii) * 16 * k + l, k);
        for (int jj = 0; jj < 3; ++jj) {
            mma_sync(v[jj][ii], x, y_fragments[jj], v[jj][ii]);
        }
    }
}
```

- 每次沿 $k$ 维步进 16 时，先预加载 3 个 $B$ 分片存入寄存器数组 `y_fragments[3]`；
- 外层 `ii` 循环逐个加载 1 个 $A$ 分片 `x`（节省寄存器，无需同时保存 3 个 `x` 分片），立即与已驻留寄存器的 3 个 `y_fragments[jj]` 依次执行 3 次 `mma_sync`，累加至 `v[jj][ii]`。

---

### Slide 45 · 寄存器复用大幅削减内存传输量

![Slide 45：Nsight Compute Memory Chart 展示寄存器复用后的流量骤降](/assets/slides/lecture-042/slide-45.jpg)

Nsight Compute **Memory Chart**（相较于 Slide 35 `col-major` 版本的差分对比）：

- **Global 路径**：全局内存指令锐减至 **1.12 G Inst（-66.38%）**，全局读请求降至 **1.11 G Req（-66.52%）**（恰好降低约 2/3，与算术密度提升 3 倍吻合）；全局写请求 `7.10 M Req（+0.43%）`。
- **Local 路径**：仍为 `0.00 Inst`、`0.00 Req`（尚无寄存器溢出）。
- **L1/TEX Cache**：命中率降至 `29.32%（-45.01%）`（因原本在 L1 中命中的重复读取现在直接由寄存器消化）；L2 至 L1 流量减半至 **206.11 GB（-50.28%）**，写回 `3.59 GB（-0.06%）`。
- **L2 Cache**：命中率 `84.25%（-2.60%）`；设备显存至 L2 读取流量进一步降至 **67.16 GB（-41.79%）**，写回 `909.82 MB（+0.39%）`。

---

### Slide 46 · 终于看到节流停顿（Throttle Stalls）大幅下降（一）

![Slide 46：Warp State 与指令分布对比显示 LG Throttle 与访存/地址指令大幅缩减](/assets/slides/lecture-042/slide-46.jpg)

Nsight Compute 上下两张对比图（蓝条 = $3 \times 3$ 寄存器复用版，绿条 = `col-major` 版）：

- **上图（Warp State, All Cycles）**：
  - **`Stall LG Throttle`** 从约 65 周期腰斩至约 **30 周期**；
  - `Stall Long Scoreboard` 同步下降；`Stall Wait`、`Selected`、`Stall Not Selected` 处于低位。
- **下图（Executed Instruction Mix）**：
  - `IMMA` 指令数完全不变（约 33 亿条），首次跃居所有指令类型**第一位**；
  - `IADD3`、`IMAD`、`LDG`、`SHF`、`ISETP`、`BRA` 等非计算辅助指令全部缩减约 2/3！

---

### Slide 47 · 终于看到节流停顿大幅下降（二）：有什么代价？

![Slide 47：抛出寄存器复用带来的潜在代价问题](/assets/slides/lecture-042/slide-47.jpg)

承接 Slide 46 的 Warp State 与指令分布对比图，在底部以红字追问：

**有什么代价 / 缺点吗？**（*Any drawbacks?*）

---

### Slide 48 · 寄存器压力限制了占用率（一）

![Slide 48：Nsight Compute Launch Statistics 与 Occupancy 显示寄存器翻倍致占用率减半](/assets/slides/lecture-042/slide-48.jpg)

Nsight Compute **Launch Statistics & Occupancy** 面板揭示了 $3 \times 3$ 寄存器复用的代价：

- **Launch Statistics（启动配置统计）**：
  - `Grid Size`：`24 649`（-88.84%，每个线程块承担 9 倍输出工作量）；
  - **`Registers Per Thread`**：暴增至 **`128 register/thread`（+137.04%）**（黄色告警条）；
  - `Block Size`：`128`；总线程数 `Threads`：`3 155 072`（-88.84%）；`Waves Per SM`：`171.17`（-77.68%）；
  - 静态共享内存 `4.10 Kbyte/block`，SM 总数 `36`。
- **Occupancy（占用率统计）**：
  - **Theoretical Occupancy（理论占用率）**：降至 **50%（-50.00%）**，每 SM 理论活跃 Warp 数为 `16`（-50.00%）；
  - **Achieved Occupancy（实测占用率）**：**49.61%（-50.08%）**，每 SM 实测活跃 Warp 数为 `15.87`（-50.08%）；
  - 瓶颈项：`Block Limit Registers` 降至 **4 block（-55.56%）**（远低于 Shared Mem 限制的 8、Warps 限制的 8 与 SM 限制的 16）；
  - Nsight Compute 底部提示：当前占用率下每个调度器仅能发射 4.00 个理论 Warp（低于硬件上限 8），50.0% 的理论占用率受限于所需寄存器数量。

**结论**：$\implies$ 硬件自动延迟隐藏能力变弱，但**需要隐藏的延迟也少得多**（*much less* latency to hide）。

---

### Slide 49 · 寄存器压力限制了占用率（二）：引出共享内存

![Slide 49：寄存器复用已逼近上限，引出尚未利用的共享内存](/assets/slides/lecture-042/slide-49.jpg)

承接 Slide 48 的 Occupancy 分析面板与第一条结论，新增第二条推论：

- $\implies$ 硬件自动延迟隐藏能力变弱，但**需要隐藏的延迟也少得多**。
- $\implies$ 通过寄存器复用继续提升的空间已十分有限。不过，还有一种存储类型目前尚未被利用……

---

### Slide 50 · 将共享内存（Shared Memory）用作「高速」缓存

![Slide 50：跨 Warp 共享数据的 9-Warp 线程块分块设计](/assets/slides/lecture-042/slide-50.jpg)

通过在 `__shared__` 共享内存中存放输入矩阵子块，实现**跨 Warp**（across warps）的数据复用。

为简洁起见，采用如下线程块配置：
- 每个线程块包含 **9 个 Warp**，按 **$3 \times 3$ 个 Warp-tile** 排布；
- 每个 Warp 负责加载 1 组 $3 \times 3$ 分片瓦片对应的输入切片（在全局到共享内存的协作加载阶段，9 个 Warp 各自加载 1 个 $16 \times 16$ 的 $A$ 分片与 1 个 $16 \times 16$ 的 $B$ 分片）。
- （总计每个线程块处理边长为 $3 \times 3 \times 16 = 144$ 个元素的输出瓦片，即 $144 \times 144$）。

---

### Slide 51 · 将数据加载到共享内存

![Slide 51：使用 int4 向量化指令将全局内存数据搬运至共享内存](/assets/slides/lecture-042/slide-51.jpg)

使用**向量化加载**（vectorized loads）以确保最高的传输速度。

```cpp
// prologue
int lane_id = threadIdx.x % 32;
int warp_id = threadIdx.x / 32;
__shared__ int8_t xx[3*3][16*16];

// ... in the main loop
for (int ks = 0; ks < k; ks += K) {
    __syncthreads();
    const int8_t *x_ptr = A + l + (ib + warp_id) * 16 * k;
    int s = (32 * lane_id) % 16;
    for (int t = (32 * lane_id) / 16; t < 16; t += (32 * 32) / 16) {
        int4 l = *reinterpret_cast<const int4 *>(x_ptr + t * k + s);
        *reinterpret_cast<int4 *>(&xx[warp_id][t * 16 + s]) = l;
    }
// ...
```

- 每个 Warp 通过 `reinterpret_cast<const int4 *>` 每次读取 16 字节（即 16 个 `int8_t`，正好覆盖一个 $16 \times 16$ 分片的一整行），并写入共享内存数组 `xx[warp_id]` 中对应位置；
- 每次覆写共享内存前调用 `__syncthreads()` 确保上一轮计算已全部消费完毕。

---

### Slide 52 · 从共享内存读取矩阵分片并计算

![Slide 52：从共享内存调用 load_matrix_sync 执行 3×3 MMA 计算](/assets/slides/lecture-042/slide-52.jpg)

计算逻辑与之前完全相同，唯一的区别是主维度跨距 `ldd`（leading dimension）现在变为 **16**。

```cpp
__syncthreads();
y_fragment_t y_fragments[3];
for (int jj = 0; jj < 3; ++jj) {
    load_matrix_sync(y_fragments[jj], &yy[jj + 3 * js][0], 16);
}
for (int ii = 0; ii < 3; ++ii) {
    x_fragment_t x;
    load_matrix_sync(x, &xx[ii + 3 * is][0], 16);
    for (int jj = 0; jj < 3; ++jj) {
        mma_sync(v[jj][ii], x, y_fragments[jj], v[jj][ii]);
    }
}
```

- 加载完毕后通过 `__syncthreads()` 同步块内所有 9 个 Warp，随后每个 Warp 根据其在 $3 \times 3$ 网格中的坐标 `(is, js)` 从共享内存 `xx`、`yy` 中读出所需分片执行 9 次 `mma_sync`。

---

### Slide 53 · 共享内存复用大幅削减全局内存传输（一）

![Slide 53：Nsight Compute Memory Chart 展示引入共享内存后的访存巨变](/assets/slides/lecture-042/slide-53.jpg)

Nsight Compute **Memory Chart**（相较于 Slide 45 寄存器复用版的差分对比）：

- **Global 路径**：全局内存指令骤降至 **193.69 M Inst（-82.70%）**，全局读请求降至 **186.54 M Req（-83.23%）**，写请求 `7.14 M Req（+0.64%）`。
- **Local 路径**：原本为 0 的本地内存访问突然激增至 **513.49 M Inst（+inf%）**，读请求 **326.65 M Req（+inf%）**，写请求 **186.84 M Req（+inf%）**！
- **Shared 路径**：共享内存指令飙升至 **760.46 M Inst（+5 256.18%）**，读请求 **566.77 M Req（+7 883.94%）**，写请求 **193.69 M Req（+2 628.41%）**。
- **L1/TEX Cache**：命中率降至 `13.25%（-54.80%）`；L2 至 L1 流量降至 **119.52 GB（-42.01%）**，但 L1 至 L2 写回流量暴涨至 **27.44 GB（+664.74%）**（受本地内存溢出影响）。
- **L2 Cache**：命中率飙升至 **96.92%（+15.04%）**；设备显存至 L2 读取流量暴跌至仅 **9.08 GB（-86.48%）**，写回 `1.15 GB（+25.94%）`。

---

### Slide 54 · 共享内存复用大幅削减全局内存传输（二）：寄存器溢出警示

![Slide 54：红框标出 Local Memory 流量激增，系强制 2 并发块导致寄存器溢出](/assets/slides/lecture-042/slide-54.jpg)

本页在 Slide 53 的 Memory Chart 上用**红框**圈出了 `Local` 内存路径（`513.49 M Inst`、`326.65 M Req` 读、`186.84 M Req` 写），并在底部以红字给出诊断原因：

- 为了隐藏 `__syncthreads()` 同步屏障带来的延迟，通过 `__launch_bounds__` 等方式要求每个 SM 至少并发驻留 **2 个线程块** $\implies$ 每线程可用寄存器额度收紧，进而引发了**寄存器溢出**（register spilling）到 Local Memory！

---

### Slide 55 · 节流停顿几乎被彻底消除

![Slide 55：Warp State 与指令混合比显示 LG Throttle 大幅下降但出现新瓶颈与 LDL/STL 溢出指令](/assets/slides/lecture-042/slide-55.jpg)

Nsight Compute 上下两张对比图（蓝条 = 共享内存版，绿条 = 寄存器复用版）：

- **上图（Warp State, All Cycles，横轴缩至 0.0–40.0）**：
  - `Stall LG Throttle` 从约 30 骤降至约 **4.2**；
  - `Stall Long Scoreboard` 从约 7 降至约 **2.5**；
  - 新浮现的停顿项：`Stall Barrier`（约 5.2，来自 `__syncthreads()`）、`Stall MIO Throttle`（约 3.3）和 `Stall Short Scoreboard`（约 2.4）。
- **下图（Executed Instruction Mix）**：
  - 总执行指令数为 `9 085 325 445`（**+19.71%**，平均每调度器 `63 092 537.81`）；
  - `IMMA` 稳居第一（约 34 亿条）；
  - 新出现大量共享内存与本地内存溢出指令：`LDSM`（共享内存矩阵加载）、`STS`（写共享内存）、`BAR`（屏障同步）、`S2R`（特殊寄存器读取），以及由寄存器溢出引入的 `LDL`、`STL` 指令；`LDG` 与 `IADD3` 显著减少，而 `IMAD` 与 `LOP3`、`SHF` 有所增加。

---

### Slide 56 · 阶段性盘点：标准优化带来 4 倍加速

![Slide 56：四种实现耗时对比表——标准优化实现 4 倍加速](/assets/slides/lecture-042/slide-56.jpg)

仅应用这些标准 GPU 优化手段，我们就已经实现了超过 **4 倍的加速**（1482.5 ms $\to$ 331.9 ms，约 $4.47\times$）：

| $n = 15040$ | `row-major` | `col-major` | `register reuse` | `shared memory` |
| --- | --- | --- | --- | --- |
| `preproc` | – | `6.2 ms` | `6.3 ms` | `6.1 ms` |
| `gemm` | `1482.5 ms` | `922.2 ms` | `513.2 ms` | `331.9 ms` |

---

### Slide 57 · 阶段性盘点：新的瓶颈是什么？

![Slide 57：在 4 倍加速汇总表后追问下一阶段的新瓶颈](/assets/slides/lecture-042/slide-57.jpg)

承接 Slide 56 的四阶段性能对比表，在表格下方提出下一阶段优化的切入问题：

**新的瓶颈是什么？**（*What are the new bottlenecks*）

---

### Slide 58 · 共享内存其实并没有想象中那么快

![Slide 58：放大后的 Warp State 图红框标出 MIO Throttle 与 Short Scoreboard 停顿](/assets/slides/lecture-042/slide-58.jpg)

将共享内存版核函数的 **Warp State (All Cycles)** 横轴放大至 0.0–10.0，暴露出共享内存访问带来的两类核心停顿（以**红框**醒目标出）：

- `Stall Barrier`：约 5.2 周期（排第 1）；
- `Stall LG Throttle`：约 4.2 周期（排第 2）；
- **`Stall MIO Throttle`（红框标注）**：约 **3.3 周期**（排第 3）——共享内存 / 特殊函数单元等 MIO 指令队列拥塞；
- `Stall Long Scoreboard`：约 2.5 周期（排第 4）；
- **`Stall Short Scoreboard`（红框标注）**：约 **2.4 周期**（排第 5）——等待短延迟操作（主要是共享内存读取 `LDS`/`LDSM`）的数据依赖就绪；
- 其余依次为 `Stall Wait`（约 2.0）、`Selected`（约 1.0）、`Stall Math Pipe Throttle`（约 0.8）、`Stall Not Selected`（约 0.6）。

---

## 5. 第二步优化：数据布局与预重排（Slides 59–78）

### Slide 59 · 章节页：第二步——数据布局

![Slide 59：章节页——第二步：数据布局](/assets/slides/lecture-042/slide-59.jpg)

- **章节标题**：第二步：数据布局（*Step 2: Data layout*）

---

### Slide 60 · 避免在关键加载阶段执行数据重排（一）

![Slide 60：提出问题——能否避免每次从共享内存读取时都执行数据重排？](/assets/slides/lecture-042/slide-60.jpg)

每次从共享内存执行加载操作时，`load_matrix_sync` 都会把输入矩阵数据重新映射（重排）到各线程的寄存器布局中。我们能避免这一开销吗？

---

### Slide 61 · 避免在关键加载阶段执行数据重排（二）：官方规范限制

![Slide 61：引用 CUDA 文档关于 fragment 内部存储映射未指定的说明](/assets/slides/lecture-042/slide-61.jpg)

承接 Slide 60 的提问，引用 CUDA 官方文档的免责声明：

> “矩阵元素映射到 `fragment` 内部存储的方式是**未指定**的，且在未来的硬件架构上可能发生变化。”（*“The mapping of matrix elements into fragment internal storage is unspecified and subject to change in future architectures.”*）

---

### Slide 62 · 避免在关键加载阶段执行数据重排（三）：合理工程假设

![Slide 62：利用运行期布局不变假设——仅用 load_matrix_sync 重排一次](/assets/slides/lecture-042/slide-62.jpg)

承接 Slide 60 与 Slide 61，给出巧妙的工程破局思路：

- **合理假设**：在同一个程序的**运行期间**，`fragment` 的内部布局是不会发生改变的 :)
- $\implies$ 只需利用 `load_matrix_sync` 将数据**重排一次**，随后直接针对已经重排好的不透明寄存器布局进行按位存取操作即可！

---

### Slide 63 · 直接搬运「未指定布局」的辅助函数

![Slide 63：mma_store_direct 与 mma_load_direct 模板实现代码](/assets/slides/lecture-042/slide-63.jpg)

通过把每个线程所持有的 `frag.x` 原始字节按 `int2`（64-bit / 8 字节，对应每个线程持有的 8 个 `int8_t` 元素，整个 Warp 32 线程合计 $32 \times 8 = 256$ 字节，正好等于一个 $16 \times 16$ 的 `int8_t` 分片）直接线性读写，无需关心内部元素映射关系：

```cpp
template <class Fragment>
__device__ void mma_store_direct(const Fragment &frag, Fragment *target) {
    int lane_id = threadIdx.x % 32;
    reinterpret_cast<int2 *>(target)[lane_id] =
        *reinterpret_cast<const int2 *>(frag.x);
    __syncwarp();
}

template <class Fragment>
__device__ Fragment mma_load_direct(const Fragment *source) {
    int lane_id = threadIdx.x % 32;
    Fragment frag;
    *reinterpret_cast<int2 *>(frag.x) =
        reinterpret_cast<const int2 *>(source)[lane_id];
    __syncwarp();
    return frag;
}
```

---

### Slide 64 · 更新后的共享内存加载流程……

![Slide 64：在全局到共享内存搬运阶段先通过 load_matrix_sync 重排再直接存入共享内存](/assets/slides/lecture-042/slide-64.jpg)

把 `load_matrix_sync` 提前到全局内存向共享内存加载数据（每块每轮每 Warp 仅执行一次）的阶段，再通过 `mma_store_direct` 把已重排的 Fragment 线性写入共享内存：

```cpp
__syncthreads();
x_fragment_t x;
load_matrix_sync(x, A + l + (ib + warp_id) * 16 * k, k);
mma_store_direct(x, &xx[warp_id][0]);
y_fragment_t y;
wmma::load_matrix_sync(y, B + l + (jb + warp_id) * k * 16, k);
mma_store_direct(y, &yy[warp_id][0]);
__syncthreads();
```

---

### Slide 65 · ……以及对应的计算循环

![Slide 65：内层计算循环改用 mma_load_direct 向量化读取共享内存](/assets/slides/lecture-042/slide-65.jpg)

```cpp
y_fragment_t y_fragments[3];
for (int jj = 0; jj < 3; ++jj) {
    y_fragments[jj] = mma_load_direct(&yy[jj + 3 * js][0]);
}
for (int ii = 0; ii < 3; ++ii) {
    x_fragment_t x = mma_load_direct(&xx[ii + 3 * is][0]);
    for (int jj = 0; jj < 3; ++jj) {
        mma_sync(v[jj][ii], x, y_fragments[jj], v[jj][ii]);
    }
}
```

- **最内层计算循环现在使用的是无 Bank 冲突的 64-bit 向量化加载指令！**（*Innermost loop now uses vectorized load instructions!*）

---

### Slide 66 · 共享内存访问与全局内存访问的权衡（一）：内存流量图

![Slide 66：Shuffle 1 版本的 Memory Chart——Local 溢出归零但 Global 读请求翻倍](/assets/slides/lecture-042/slide-66.jpg)

Nsight Compute **Memory Chart**（Shuffle 1 对比 Slide 53 共享内存版）：

- **Global 路径**：全局内存指令翻倍至 **380.23 M Inst（+96.31%）**，全局读请求翻倍至 **373.09 M Req（+100.00%）**，写请求不变（`7.14 M Req`）。
- **Local 路径**：彻底清零至 **0.00 Inst（-100.00%）**，读、写请求均为 **0.00 Req（-100.00%）**！
- **Shared 路径**：保持 `760.46 M Inst（+0.00%）`（读 `566.77 M Req`、写 `193.69 M Req`）。
- **L1/TEX Cache**：命中率小升至 `14.87%（+12.25%）`；L2 至 L1 流量降至 **84.71 GB（-29.13%）**，L1 至 L2 写回流量骤降至 **3.51 GB（-87.19%）**（因消除了寄存器溢出）。
- **L2 Cache**：命中率 `94.91%（-2.07%）`；设备显存至 L2 读取 `8.94 GB（-1.56%）`，写回 `933.70 MB（-18.51%）`。

---

### Slide 67 · 共享内存访问与全局内存访问的权衡（二）：关键观察

![Slide 67：Shuffle 1 内存分析要点——消除溢出，但全局内存请求翻倍的原因何在](/assets/slides/lecture-042/slide-67.jpg)

承接 Slide 66 的 Memory Chart，给出两条关键观察：

- **不再有寄存器溢出（No more register spills）。**
- **为什么我们的全局内存访问指令反而增多了？**（因为原本手动使用 `int4` 每次 128-bit 加载全局内存，改回 `load_matrix_sync` 后，编译器面向 WMMA 布局生成的访存粒度更窄，导致全局加载指令数翻倍！）

---

### Slide 68 · 共享内存访问与全局内存访问的权衡（三）：Warp 停顿对比

![Slide 68：Shuffle 1 的 Warp State 对比图显示 Long Scoreboard 飙升](/assets/slides/lecture-042/slide-68.jpg)

Nsight Compute **Warp State (All Cycles)** 对比（蓝条 = Shuffle 1，绿条 = 共享内存版，横轴 0.0–10.0）：

- `Stall Long Scoreboard` 蓝条飙升至约 **6.8**（绿条仅约 2.5）；
- `Stall Barrier` 从约 5.2 降至约 **3.9**；
- `Stall Wait` 从约 2.0 略升至约 **2.5**；
- `Stall MIO Throttle` 从约 3.3 大幅降至约 **1.3**；
- `Stall Short Scoreboard` 从约 2.4 降至约 **1.2**；
- `Stall LG Throttle` 从约 4.2 暴降至约 **0.6**。

---

### Slide 69 · 共享内存访问与全局内存访问的权衡（四）：停顿归因总结

![Slide 69：Shuffle 1 停顿变化汇总——整体加速仅约 7%](/assets/slides/lecture-042/slide-69.jpg)

承接 Slide 68 的 Warp State 对比图，总结如下：

- **Short scoreboard 停顿降低**（共享内存读取变得干净高效）。
- **Long scoreboard 停顿大幅上升**（`load_matrix_sync` 从全局内存读取效率不如之前的 `int4` 向量化加载）。
- **LG Throttle 停顿大幅降低**（可能归因于彻底消除了寄存器溢出导致的本地内存访问？）。
- **综合端到端加速仅约 7%**（注：对比不含溢出的较优基准或特定评测点；后续总表显示相较于存在严重溢出的 331.9 ms 共享内存版降至 193.8 ms）。

---

### Slide 70 · 将数据重排彻底移出 GEMM 主核函数（一）：复杂度依据

![Slide 70：数据预重排与矩阵转置一样都是 O(n^2) 操作](/assets/slides/lecture-042/slide-70.jpg)

与矩阵转置类似，**预先数据重排**（pre-shuffling）同样是一个 $\mathcal{O}(n^2)$ 复杂度的操作（相对于 $\mathcal{O}(n^3)$ 的主矩阵乘法微不足道）。

---

### Slide 71 · 将数据重排彻底移出 GEMM 主核函数（二）：Swizzle 预处理核函数

![Slide 71：离线预重排核函数 swizzle_kernel_a 完整源码](/assets/slides/lecture-042/slide-71.jpg)

与矩阵转置类似，预先数据重排同样是一个 $\mathcal{O}(n^2)$ 操作。我们可以编写一个独立的预处理核函数，提前将输入矩阵按 Tensor Core 的 Fragment 内部布局重排并紧密写回全局内存：

```cpp
__global__ void swizzle_kernel_a(x_fragment_t *a,
                                 const int8_t *a_raw, int m, int k) {
    int warp_id = threadIdx.x / 32;
    int i = 2 * blockIdx.x + warp_id % 2;
    int j = 2 * blockIdx.y + warp_id / 2;
    if (i * 16 >= m || j * 16 >= k)
        return;

    x_fragment_t x;
    load_matrix_sync(x, a_raw + (j + i * k) * 16, k);
    mma_store_direct(x, a + (j + i * k / 16) * 32);
}
```

- 每个 Warp 负责处理 1 个 $16 \times 16$ 分片：调用 `load_matrix_sync` 将原始矩阵切片重排入寄存器，再调用 `mma_store_direct` 将每个线程的 8 字节连续写回目标缓冲区 `a`（步长为 32 个线程槽位）。对矩阵 $B$ 采用相同思路即可同时合并掉原先的转置步骤。

---

### Slide 72 · 回归全局内存的向量化线性加载（一）

![Slide 72：主核函数改用 mma_load_direct 直接从预重排全局内存加载到共享内存](/assets/slides/lecture-042/slide-72.jpg)

完成离线预重排后，GEMM 主核函数中从全局内存向共享内存的加载代码既简洁又完全向量化：

```cpp
__syncthreads();
x_fragment_t x = mma_load_direct(A + (l/16 + (ib + warp_id) * k/16) * 32);
mma_store_direct(x, &xx[warp_id][0]);
y_fragment_t y = mma_load_direct(B + (l/16 + (jb + warp_id) * k/16) * 32);
mma_store_direct(y, &yy[warp_id][0]);
__syncthreads();
```

---

### Slide 73 · 回归全局内存的向量化线性加载（二）：计算循环不变

![Slide 73：预重排后主计算循环无需任何改动](/assets/slides/lecture-042/slide-73.jpg)

```cpp
__syncthreads();
x_fragment_t x = mma_load_direct(A + (l/16 + (ib + warp_id) * k/16) * 32);
mma_store_direct(x, &xx[warp_id][0]);
y_fragment_t y = mma_load_direct(B + (l/16 + (jb + warp_id) * k/16) * 32);
mma_store_direct(y, &yy[warp_id][0]);
__syncthreads();
```

- **新增说明**：主计算循环保持原封不动（*Computation loop remains unchanged.*），依然通过 `mma_load_direct` 从共享内存向量化读取分片并送入 `mma_sync`。

---

### Slide 74 · 全局内存访问量回归理想水平

![Slide 74：Shuffle 2 的 Nsight Compute Memory Chart——全局加载指令回落 50%](/assets/slides/lecture-042/slide-74.jpg)

Nsight Compute **Memory Chart**（Shuffle 2 对比 Slide 66 Shuffle 1）：

- **Global 路径**：全局内存指令回落至 **193.69 M Inst（-49.06%）**，全局读请求精准减半至 **186.54 M Req（-50.00%）**，重回先前最优值；写请求 `7.14 M Req（+0.00%）`。
- **Local 路径**：继续保持 `0.00 Inst`、`0.00 Req`（零溢出）。
- **Shared 路径**：`756.89 M Inst（-0.47%）`，读 `566.77 M Req（+0.00%）`，写 `190.12 M Req（-1.84%）`。
- **L1/TEX Cache**：命中率 `2.67%（-82.08%）`（线性合并读取几乎不再浪费额外缓存行）；L2 至 L1 流量大幅减少至 **46.42 GB（-45.20%）**，写回仅 **914.46 MB（-73.98%）**。
- **L2 Cache**：命中率 `86.16%（-9.22%）`；设备显存至 L2 读取流量进一步压低至 **6.10 GB（-31.80%）**，写回 `914.77 MB（-2.03%）`。

---

### Slide 75 · Warp 停顿分布变化（Shuffle 2 对比 Shuffle 1）

![Slide 75：Shuffle 2 的 Warp State 对比图——Math Pipe Throttle 上升而 LG/MIO/Short Scoreboard 下降](/assets/slides/lecture-042/slide-75.jpg)

Nsight Compute **Warp State (All Cycles)** 对比（蓝条 = Shuffle 2，绿条 = Shuffle 1，横轴 0.0–10.0）：

- `Stall Long Scoreboard` 蓝条约为 **7.9**（因总指令数继续下降导致每 `Selected` 周期的相对占比略升）；
- `Stall Barrier` 降至约 **3.1**（优于绿条 3.9）；
- `Stall Wait` 约为 **2.9**；
- **`Stall Math Pipe Throttle`** 从约 0.9 翻倍提升至约 **1.7**（说明 Tensor Core 计算流水线越来越饱和，这是积极信号）；
- `Selected` 维持约 1.0；
- `Stall MIO Throttle` 降至约 **1.0**，`Stall Short Scoreboard` 降至约 **0.6**，`Stall LG Throttle` 几乎归零（约 **0.05**）。

---

### Slide 76 · 线性加载带来的指令总数缩减

![Slide 76：Shuffle 2 执行指令数再降 19.14%，地址算术与辅助指令大幅瘦身](/assets/slides/lecture-042/slide-76.jpg)

Nsight Compute **Executed Instruction Mix** 对比（蓝条 = Shuffle 2，绿条 = Shuffle 1）：

- **Executed Instructions**：降至 **`7 869 210 615`（-19.14%）**，平均每调度器 `54 647 295.94`（-19.14%）；
- **Issued Instructions**：降至 **`7 869 213 495`（-19.14%）**，平均每调度器 `54 647 315.94`（-19.14%）。
- **各指令变化**：
  - `IMMA` 牢牢占据绝对主导地位（约 34 亿条，远超其他所有指令）；
  - 地址计算与加载指令大瘦身：`IMAD` 削减逾 60%，`IADD3` 削减逾 70%，`SHF` 削减逾 70%，`LDG` 精准减半，`MOV` 与 `WARPSYNC` 缩减，原本用于线程坐标映射的 `S2R` 指令几乎被彻底消除；
  - `LDS`、`STS`、`ISETP`、`BAR` 基本保持稳定；`NOP`、`BRA`、`LOP3`、`LEA` 略有变化。

---

### Slide 77 · 距离理论极限（Speed-of-Light）还有多远？

![Slide 77：Nsight Compute Pipe Utilization 显示 Tensor Core 利用率达到约 40%](/assets/slides/lecture-042/slide-77.jpg)

Nsight Compute **Pipe Utilization (% of active cycles)** 对比图（蓝条 = Shuffle 2，绿条 = Shuffle 1，横轴 0.0–100.0%）：

- **`Shared (FP16+Tensor)`**：约 **40%**（较绿条约 33% 显著提升）；
- **`Tensor (All)`**：约 **40%**（绿条约 33%）；
- **`Tensor (INT)`**：约 **39.5%**（绿条约 32.5%）；
- `ALU`：约 7.3%（较绿条约 9.5% 下降，说明辅助整数指令占比降低）；
- `FMA`：约 2.8%（较绿条约 6.8% 大幅下降）；
- `Tensor (FP)`：约 0.5%；`FP64`：0%。

**结论**：目前已达到约 **40% 的 Tensor Core 硬件利用率**。

---

### Slide 78 · 验证预处理权衡的最终收益

![Slide 78：全六阶段优化端到端耗时总表——主核函数提速足以弥补预处理翻倍](/assets/slides/lecture-042/slide-78.jpg)

完整对比六个演进版本在 $n = 15040$ 方阵上的预处理与主核函数耗时：

| $n = 15040$ | `row-major` | `col-major` | `registers` | `smem` | `shuffle 1` | `shuffle 2` |
| --- | --- | --- | --- | --- | --- | --- |
| `preproc` | – | `6.2 ms` | `6.3 ms` | `6.1 ms` | `5.1 ms` | `11.2 ms` |
| `gemm` | `1482.5 ms` | `922.2 ms` | `513.2 ms` | `331.9 ms` | `193.8 ms` | `178.3 ms` |

**结论**：更快的 GEMM 主核函数（从 193.8 ms 降至 178.3 ms，节省 15.5 ms）完全弥补了预处理时间翻倍（从 5.1 ms 增至 11.2 ms，增加 6.1 ms）的开销，端到端总耗时净赚约 9.4 ms；相比最初的 `row-major` 朴素实现，总耗时从 1482.5 ms 压降至 189.5 ms（整体加速约 7.8 倍，主核函数加速约 8.3 倍）。

---

## 6. 后续展望与动手实践（Slides 79–81）

### Slide 79 · 章节页：后续展望

![Slide 79：章节页——后续展望](/assets/slides/lecture-042/slide-79.jpg)

- **章节标题**：后续展望（*Outlook*）

---

### Slide 80 · 进一步优化方向（第二部分预告）

![Slide 80：Part II 进阶优化路线——双缓冲、大块尺寸、全向量化与精细指令排布](/assets/slides/lecture-042/slide-80.jpg)

**进一步优化手段（如果对 Part II 感兴趣）：**

- **双缓冲（Double buffering）**：在计算当前共享内存分片的同时预取下一轮全局内存数据，掩盖长延迟与同步屏障开销。
- **更大的分块尺寸（Large block sizes）**：提升共享内存层面的数据复用比。
- **全向量化（Full vectorization）**：进一步拉宽加载与存储位宽（例如全面使用 128-bit 访存指令）。
- **精细的指令排序（Careful instruction sequencing）**：优化访存指令与 `IMMA` 计算指令的交错排布，最大化流水线发射效率。

---

### Slide 81 · 亲自上手挑战！Aalto 2025 Open 课程主页与联系方式

![Slide 81：Aalto 2025 Open 课程主页截图、二维码与讲者联系方式](/assets/slides/lecture-042/slide-81.jpg)

**亲自试试看！**（*Try it out!*）

- **左侧截图**：阿尔托大学开放课程 **Programming Parallel Computers — Open 2025** 主页（`All exercises`），导航栏列出全部习题模块（`Pre`、`CP`、`IS`、`MF`、`SO`、`LLM`、`I8MM`、`X` 等）。页面说明这是一门面向所有人免费开放的在线课程，提供与阿尔托大学正式课程几乎一致的题库与自动评分系统（不含学分与人工辅导，但所有教材在线免费开放）。
- **右侧卡片**：**Aalto 2025 Open** 二维码与网址 `ppc-exercises.cs.aalto.fi`。
- **底部联系方式**：如有疑问、建议或发现 Bug，欢迎随时在 GPUMode 社区联系讲者 `@ngc92`（*questions, suggestions, bugs: feel free to ping me on GPUMode @ngc92.*）。
