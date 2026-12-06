本讲由 PyTorch / TorchAO 团队的 **Scott Roy** 主讲，系统阐述面向 ARM CPU 的 1–8 bit 低比特量化核函数设计与工程架构。内容涵盖仿射量化与整数域点积展开、多线程顶层算子与单线程向量化微核的解耦机制、通用 1–8 bit ARM GEMV 微核、3-bit 位打包布局优化、Apple M1 Pro 运行 Llama 3.1 8B 的全位宽性能实测、PyTorch 与 ExecuTorch 跨运行时代码共享，以及值打包内存重排技术。

---

## 一、背景与量化数学基础

### Slide 01 · 课程标题：低比特核函数

![Slide 01：低比特核函数标题页](/assets/slides/lecture-038/slide-01.jpg)

**低比特核函数**（Lowbit kernels）

本页为讲座封面页，主题聚焦于 PyTorch / TorchAO 中面向 ARM CPU（涵盖移动端芯片、Apple Silicon 及云端 ARM 服务器）的 1–8 bit 低比特量化算子与底层微核（microkernel）工程实现。

### Slide 02 · 引言：ARM CPU 低比特算子族与全栈支持

![Slide 02：引言与支持范围](/assets/slides/lecture-038/slide-02.jpg)

**引言**（Introduction）

- 我们为 ARM CPU 开发了低比特（1–8 bit）算子：
  - **线性算子**（Linear operators）：采用 8-bit 动态量化激活与低比特权重（1–8 bit）。
  - **嵌入算子**（Embedding operators）：采用低比特权重（1–8 bit）。
- 这些算子可跨所有 PyTorch 执行界面运行，包括 Eager 模式、`torch.compile`、AOTI（AOTInductor）和 ExecuTorch，并已在 `torchchat` 与 `ExecuTorch` 中开放使用。

在端侧大语言模型部署场景下，低比特线性算子直接缓解自回归解码（Decode）阶段的内存容量与带宽瓶颈，而低比特嵌入算子可大幅压缩大词表模型（如 Llama 3 的 128K 词表）的 Embedding 表静态内存占用。

### Slide 03 · 仿射量化原理与数值示例

![Slide 03：仿射量化原理与数值示例](/assets/slides/lecture-038/slide-03.jpg)

**量化**（Quantization）

- 在仿射量化（affine quantization）中，我们用 $x$-bit 整数 $q_1, \dots, q_n$、一个 FP32 缩放因子 $s$ 以及一个可选的 $x$-bit 零点 $z$ 来表示一组 FP32 权重 $w_1, \dots, w_n$：
  - 带零点（非对称量化，with zero）：

$$w_i = s \cdot (q_i - z)$$

  - 无零点（对称量化，without zero）：

$$w_i = s \cdot q_i$$

**图中数值示例与标注框解析**

页面下方以长度为 4 的 FP32 权重向量为例，直观展示了带零点仿射量化的还原关系（缩放因子 $s = 1.1$，零点 $z = 2$，低比特整数向量 $q = [-4, 0, 3, 1]^T$）：

$$\begin{bmatrix} -6.6 \\ -2.2 \\ 1.1 \\ -1.1 \end{bmatrix} = 1.1 \times \left( \begin{bmatrix} -4 \\ 0 \\ 3 \\ 1 \end{bmatrix} - 2 \right)$$

逐项核验如下：
- $1.1 \times (-4 - 2) = -6.6$
- $1.1 \times (0 - 2) = -2.2$
- $1.1 \times (3 - 2) = 1.1$
- $1.1 \times (1 - 2) = -1.1$

右侧标注框箭头指向量化后的整数表达，点明核心工程动机：**低比特算子直接在量化域中运行，以减少内存占用**（Low-bit operators work in quantized domain to use less memory）。

### Slide 04 · 量化域点积的代数推导

![Slide 04：量化域点积代数推导](/assets/slides/lecture-038/slide-04.jpg)

**量化点积**（Quantized dot product）

- 权重与激活在 FP32 域中的点积，可以通过 `intx` 域中的点积（整数算术）来计算。

设激活向量为 $v^a \in \mathbb{R}^k$（整行共享激活缩放因子 $s^a$ 与零点 $z^a$，即 $v_i^a = s^a(q_i^a - z^a)$），权重向量为 $v^w \in \mathbb{R}^k$（沿内积维划分为若干分组，映射 $g(i)$ 给出第 $i$ 个元素所属的组号，第 $g$ 组共享权重缩放因子 $s_g^w$ 与零点 $z_g^w$，即 $v_i^w = s_g^w(q_i^w - z_g^w)$）。课件完整展开如下：

$$
\begin{aligned}
v^a \cdot v^w &= \sum_{i=1}^{k} v_i^a v_i^w \\
&= \sum_{g=1}^{G} \sum_{i:g(i)=g} v_i^a v_i^w \\
&= \sum_{g=1}^{G} s^a s_g^w \sum_{i:g(i)=g} \left[ q_i^a q_i^w - q_i^a z_g^w - z^a q_i^w + z^a z_g^w \right] \\
&= \sum_{g=1}^{G} s^a s_g^w \left[ \left(\sum_{i:g(i)=g} q_i^a q_i^w\right) - z_g^w \left(\sum_{i:g(i)=g} q_i^a\right) - z^a \left(\sum_{i:g(i)=g} q_i^w\right) + G z^a z_g^w \right]
\end{aligned}
$$

> **记号说明**：原式末尾常数项写作 $+ G z^a z_g^w$，此处项内系数 $G$ 表示单个量化分组内的元素个数（group size，即 $|\{i : g(i) = g\}|$，常见取值为 32、64、128 或 256），与外层求和上限（分组总数）复用同一字母。

这一展开式直接指导了高性能微核的计算分工：
1. **核心整数点积项** $\sum_{i:g(i)=g} q_i^a q_i^w$：完全在整数算术域执行，可直接映射到 ARM NEON `SDOT` / `UDOT` 或 `I8MM` 指令并在 INT32 累加器中累计，避免内层循环浮点反量化。
2. **激活分组和项** $\sum_{i:g(i)=g} q_i^a$：仅与输入激活相关，在动态量化激活准备阶段计算一次即可被全部输出通道复用。
3. **权重分组和项** $\sum_{i:g(i)=g} q_i^w$：仅与静态权重相关，可在离线权重打包阶段预计算完成；当权重采用无零点对称量化（$z_g^w = 0$）时，含 $z_g^w$ 的两项直接消去。

---

## 二、分层算子框架与通用低比特微核

### Slide 05 · 分层算子设计与 `ukernel_config` 接口

![Slide 05：分层算子设计与两级分块架构](/assets/slides/lecture-038/slide-05.jpg)

**算子设计**（Operator design）

- 顶层（top-level）多线程线性算子对底层（bottom-level）单线程微核保持无感知，从而允许 **第三方厂商直接替换接入** 自研微核。
- 算子与微核之间的接口由 **`ukernel_config`** 定义，该配置指定了三类核函数指针：准备激活数据（preparing activation data）、准备权重数据（preparing weight data）以及执行计算微核（running the kernel）。

**右侧两级分块架构图解析**

页面右侧通过两级矩阵分块图展示了多线程调度与单线程寄存器微核的边界划分：

- **顶层：多线程算子**（Top-level: multithreaded operator）
  - 输入激活矩阵 $M \times K$ 沿 $M$ 维按行切分为若干 $m_c \times K$ 宏观条带（图中高亮中间一条）。
  - 权重矩阵 $K \times N$ 沿 $N$ 维按列切分为若干 $K \times n_c$ 宏观条带（图中高亮第 3 列）。
  - 两者相乘产出输出矩阵 $M \times N$ 中对应的一个 $m_c \times n_c$ 宏观分块（macro-tile）。顶层多线程调度器将这些互不重叠的 $m_c \times n_c$ 输出块并行分配给不同 CPU 线程。
- **底层：单线程向量化微核**（Bottom-level: single-threaded vectorized kernel）
  - 图中斜向黑色箭头将单个 $m_c \times n_c$ 宏观分块进一步展开为单个线程内部的微核分块视图。
  - 激活子块 $m_c \times K$ 细分为 $m_r \times K$ 微条带，权重子块 $K \times n_c$ 细分为 $K \times n_r$ 微条带，在单线程向量寄存器中累加得到输出微块 $m_r \times n_r$（micro-tile），兼顾缓存局部性与向量寄存器复用。

`ukernel_config` 接口抽象示意如下：

```cpp
struct ukernel_config {
  // 1. 激活数据准备：动态量化为 int8、按微核布局打包并统计激活分组和
  prepare_activation_data_fn prepare_activation_data;

  // 2. 权重数据准备：执行位打包、值打包并预计算权重分组和等静态元数据
  prepare_weight_data_fn prepare_weight_data;

  // 3. 单线程向量化微核：消费打包后的激活与权重，计算输出微块
  kernel_fn kernel;
};
```

### Slide 06 · 通用 1–8 bit ARM GEMV 微核架构

![Slide 06：通用 1–8 bit ARM GEMV 微核架构](/assets/slides/lecture-038/slide-06.jpg)

**通用微核设计**（Universal kernel design）

作为使用上述算子框架的底层微核示例，团队为 ARM CPU 实现了一套 **通用低比特 GEMV 微核**，支持 **1–8 bit** 全部位宽。

**数据流与可插拔架构图解析**

页面中央流程图展示了以 3-bit 权重为例的寄存器级解包与计算流水线：

```text
                       [ 可插拔替换不同的矩阵乘微核 ]
             （当前已有 24 个 ARM GEMV 微核，按分块尺寸、是否含权重零点等区分）
                                      |
                                      v
  int8 activations ----------------------------------> +-------------------+
                                                       | int8 matmul       |
  int3 weights ---> +-------------------+              | kernel            |
                    | int3 -> int8      | -> int8      +-------------------+
                    | unpack            |    weights ->^
                    +-------------------+
                              ^
                              |
                [ 可插拔替换不同的位打包/解包例程 ]
               （当前已实现覆盖 1-8 bit 的 ARM 向量化例程）
```

- **数据路径**：`int3` 低比特权重经 `int3 → int8 unpack` 模块在向量寄存器内实时解包为 `int8` 权重，随后与动态量化的 `int8` 激活一同送入 `int8 matmul kernel` 完成点积累加，解包中间结果不落盘回写主存。
- **下方可插拔扩展点**：支持替换不同的 **位打包/解包例程**（bitpacking routines），目前已有面向 ARM CPU 的 1–8 bit 全位宽向量化实现。
- **上方可插拔扩展点**：支持替换不同的 **整数矩阵乘微核**（matmul kernels），目前已实现 24 个 ARM GEMV 微核变体，按分块尺寸（tile size）、是否带权重零点（w/ or w/o weight zeros）等特性组合特化。

通过将位解包例程与 `int8` 矩阵乘微核正交解耦，任意位宽（1–8 bit）均可与任意 GEMV 计算微核自由组合，避免了位宽与微核配置笛卡尔积带来的代码爆炸。

### Slide 07 · 位打包设计思考：3-bit 打包格式对比

![Slide 07：3-bit 位打包格式对比与加速效果](/assets/slides/lecture-038/slide-07.jpg)

**关于位打包的思考**（Thinking about bitpacking）

以 **将 8 个 3-bit 数值打包进 3 个字节**（$8 \times 3 = 24\text{ bits} = 3\text{ bytes}$）为例，对比两种不同的位级布局方案。

**Format 1 与 Format 2 逐比特配色布局解析**

图中用 8 种颜色依次标识 8 个 3-bit 权重值：$v_0$（红）、$v_1$（橙）、$v_2$（黄）、$v_3$（绿）、$v_4$（青）、$v_5$（浅蓝）、$v_6$（深蓝）、$v_7$（紫）。每一行对应 1 个字节（8 bit 格子），3 行共 3 个字节：

- **Format 1**（1-bit + 2-bit 全拆分布局）：
  - Byte 0：`[红(1) | 橙(1) | 黄(1) | 绿(1) | 青(1) | 浅蓝(1) | 深蓝(1) | 紫(1)]` —— 全部 8 个值各取 1 bit 排满第 1 字节。
  - Byte 1：`[红(2) | 橙(2) | 黄(2) | 绿(2)]` —— 前 4 个值 $v_0 \dots v_3$ 各取剩余 2 bit。
  - Byte 2：`[青(2) | 浅蓝(2) | 深蓝(2) | 紫(2)]` —— 后 4 个值 $v_4 \dots v_7$ 各取剩余 2 bit。
  - 缺陷：全部 8 个 3-bit 值均被拆跨两个字节，每个值解包时都必须分别移位、掩码并做 `OR` 拼接。
- **Format 2**（尽可能保留完整 3-bit 值，仅拆分余数项）：
  - Byte 0：`[深蓝(2) | 红(3) | 橙(3)]` —— $v_0$（红）与 $v_1$（橙）各自 3 bit 完整连续存放，高 2 位存放 $v_6$（深蓝）的 2 bit。
  - Byte 1：`[紫(2) | 黄(3) | 绿(3)]` —— $v_2$（黄）与 $v_3$（绿）各自 3 bit 完整连续存放，高 2 位存放 $v_7$（紫）的 2 bit。
  - Byte 2：`[深蓝(1) | 紫(1) | 青(3) | 浅蓝(3)]` —— $v_4$（青）与 $v_5$（浅蓝）各自 3 bit 完整连续存放，高 2 位分别存放 $v_6$（深蓝）与 $v_7$（紫）余下的 1 bit。
  - 优势：前 6 个值完全不跨字节边界，仅需掩码和移位即可提取，零 `OR` 合并；仅最后 2 个值（$v_6, v_7$）需要各执行 1 次 `OR` 拼接。

**位运算指令数与实测收益对比**

| 指标 | Format 1 | Format 2 | 变化 |
| :--- | ---: | ---: | ---: |
| `SHIFTs`（移位指令数） | 13 | 7 | -46.2% |
| `ANDs`（按位与指令数） | 15 | 10 | -33.3% |
| `ORs`（按位或指令数） | 8 | 2 | -75.0% |
| 总位运算指令数 | 36 | 19 | -47.2% |

页面底部实测结论：
- 解包 **Format 2** 的速度比 **Format 1** 快 **1.60 倍**（Unpacking format 2 is 1.60x faster than format 1）。
- 采用 **Format 2** 可将端到端 LLM Decode 性能提升 **1.23 倍**（Using format 2 improves end-to-end LLM decode performance by 1.23x）。

即便在常被视为访存受限的 LLM Decode 阶段，当低比特量化将访存字节数显著压低后，糟糕的位解包指令开销依然会直接拖慢端到端解码速率；贴合字节边界的位布局设计能带来立竿见影的端到端加速。

---

## 三、实测性能、跨框架代码共享与演进路线

### Slide 08 · 端侧性能基准：Apple M1 Pro 运行 Llama 3.1 8B

![Slide 08：Llama 3.1 8B 在 Apple M1 Pro 上的全位宽性能实测](/assets/slides/lecture-038/slide-08.jpg)

**性能测试**（Performance）

测试环境说明（页面底部脚注）：所有数据均使用 **`torchchat`** 在配备 **8 个性能核（performance cores）、2 个能效核（efficiency cores）和 32GB 内存的 M1 Mac Pro** 上，以 **6 线程** 运行测得。

**左侧完整实测数据表**（Llama 3.1 8B Decode）

| 位宽 $x$（Bitwidth x） | `torch.compile`（Decode tokens/sec） | `ExecuTorch`（Decode tokens/sec） | ExecuTorch PTE 模型体积（GiB） |
| ---: | ---: | ---: | ---: |
| 1 | 24.18 | 17.86 | 1.46 |
| 2 | 27.02 | 19.65 | 2.46 |
| 3 | 21.01 | 22.25 | 3.46 |
| 4 | 19.51 | 19.47 | 4.47 |
| 5 | 14.78 | 16.34 | 5.47 |
| 6 | 12.80 | 13.61 | 6.47 |
| 7 | 8.16 | 11.73 | 7.48 |

**右侧分组柱状图（Llama3.1 8B decode, tokens/sec）与趋势分析**

右侧柱状图以浅蓝色柱表示 `torch.compile`、深藏青色柱表示 `ExecuTorch`，横轴为 `1 Bit` 至 `7 Bit`，纵轴刻度为 0–30 tokens/sec，直观呈现以下四项关键现象：

1. **模型体积线性增长**：位宽每增加 1 bit，ExecuTorch `.pte` 文件体积精确增长约 **1.00 GiB**（由 1.46 GiB 线性升至 7.48 GiB；约 0.46 GiB 基底来自未量化层、缩放/零点元数据与运行时开销）。
2. **中位宽区间（3–7 bit）带宽主导**：随位宽增加，权重访存量上升，解码吞吐单调下降；在 4-bit 下 `torch.compile`（19.51 tok/s）与 `ExecuTorch`（19.47 tok/s）几乎完全持平。
3. **极低位宽拐点现象**：`torch.compile` 在 **2-bit** 达到峰值（27.02 tok/s，高于 1-bit 的 24.18 tok/s），而 `ExecuTorch` 在 **3-bit** 达到峰值（22.25 tok/s，高于 2-bit 的 19.65 与 1-bit 的 17.86）。当权重带宽降至极低水平后，非线性层开销、位解包指令吞吐及运行时调度开销取代权重 DRAM 带宽成为主要瓶颈。
4. **ExecuTorch 端侧优势**：在 3-bit、5-bit、6-bit 和 7-bit 上，`ExecuTorch` 的解码吞吐均高于 `torch.compile`（7-bit 下为 11.73 vs 8.16 tok/s）。

### Slide 09 · PyTorch 与 ExecuTorch 之间的跨运行时代码共享

![Slide 09：PyTorch 与 ExecuTorch 之间的跨运行时代码共享](/assets/slides/lecture-038/slide-09.jpg)

**在 PyTorch 与 ExecuTorch 之间共享代码**（Shared code between PyTorch and ExecuTorch）

- 我们希望在 PyTorch 和 ExecuTorch 之间共享核心代码，但 PyTorch 与 ExecuTorch 并不共享 **算子注册机制**（operator registration）、**张量类型**（tensors）或 **并行计算基础设施**（parallel compute）。
- 为实现代码共享，团队采取了三项解耦措施：
  - 底层微核全部基于 **原始裸指针**（raw pointers）实现，而不依赖 PyTorch 张量对象。
  - 将顶层线性算子实现在 **共享头文件**（header）中，由各自独立的 PyTorch 算子注册代码与 ExecuTorch 算子注册代码分别包含调用。
  - 针对多线程并行计算，引入 **`torchao::parallel_1d`** 原语，依据编译期标志（compile-time flags）静态编译为 **`at::parallel_for`** 或 **ExecuTorch 线程池**（ExecuTorch's threadpool）。

编译期切换多线程后端的机制示意如下：

```cpp
namespace torchao {
template <typename Fn>
inline void parallel_1d(int64_t begin, int64_t end, const Fn& fn) {
#if defined(TORCHAO_USE_ATEN_PARALLEL)
  at::parallel_for(begin, end, /*grain_size=*/1, fn);
#elif defined(TORCHAO_USE_EXECUTORCH_THREADPOOL)
  executorch_threadpool_parallel_1d(begin, end, fn);
#else
  fn(begin, end);
#endif
}
} // namespace torchao
```

### Slide 10 · 后续演进方向

![Slide 10：后续演进路线图](/assets/slides/lecture-038/slide-10.jpg)

**潜在后续工作**（Potential Next steps）

- 为其他 CPU 指令集架构（如 **x86**）以及加速器（如 **Apple Metal**）添加低比特微核。
- 为 ARM CPU 新增 **通用低比特 GEMM 微核**，直接复用现有通用 GEMV 微核中的同一套位打包例程（服务于 Prefill 与多并发 Batch 推理）。
- 为基于 **查找表**（look-up table，LUT）的量化方案添加专用微核。
- 将 **KleidiAI** 等第三方高性能微核库集成到本算子框架中。
- 改进 **`ukernel_config`** 的运行时选择策略，综合依据底层指令集架构（ISA）、权重打包格式以及输入激活张量形状自动调度最优微核。

---

## 四、附录：值打包内存布局

### Slide 11 · 值打包与 SIMD 访存重排

![Slide 11：值打包内存布局与访存步骤](/assets/slides/lecture-038/slide-11.jpg)

**值打包**（Valpacking）

页面展示了一种面向 SIMD 点积微核消费顺序的权重矩阵内存重排布局（以每次处理 2 列权重、每组 4 元素点积为例）。

**微核执行步骤**（对每 2 列权重重复执行，Repeat for each 2 weight columns）

1. 加载 **4 个蓝色激活** 与 **8 个蓝色权重**（Load 4 blue activations and 8 blue weights）。
2. 计算 **2 个蓝色点积**（Compute 2 blue dot products）。
3. 加载 **4 个橙色激活** 与 **8 个橙色权重**（Load 4 orange activations and 8 orange weights）。
4. 计算 **2 个橙色点积**（Compute 2 orange dot products）。

**图解与右侧标注说明**

- **左侧 `Activations`**：$1 \times 8$ 行向量，前 4 个元素着色为蓝色，后 4 个元素着色为橙色。
- **中间 `Weights`**：$8 \times 4$ 权重矩阵，前 2 列的前 4 行为 8 个蓝色权重单元（$4 \times 2$ 块），后 4 行为 8 个橙色权重单元（$4 \times 2$ 块），后 2 列留白待下一轮外循环处理。
- **右侧 `Out`**：$1 \times 4$ 输出向量，前 2 格分别以蓝、橙着色表示当前 2 列权重正在累加计算的输出位置，后 2 格留白。
- **右上角标注框**（箭头指向 $4 \times 2$ 蓝色权重块）：**这 8 个蓝色权重在内存中连续存放——权重矩阵既不按行主序（row-major）存储，也不按列主序（column-major）存储**。

逻辑视图与物理内存排布的对应关系如下：

```text
逻辑矩阵视图：
  Activations (1 x 8)        Weights (8 x 4)          Out (1 x 4)
  [ B B B B | O O O O ]  x   [ B  B | .  . ]   =      [ out0 | out1 | . | . ]
                             [ B  B | .  . ]
                             [ B  B | .  . ]
                             [ B  B | .  . ]
                             [ O  O | .  . ]
                             [ O  O | .  . ]
                             [ O  O | .  . ]
                             [ O  O | .  . ]

Valpacking 物理连续内存布局：
  [ 8 个蓝色权重 (前2列, k=0..3) ] -> [ 8 个橙色权重 (前2列, k=4..7) ] -> [ 后2列蓝色块 ] -> ...
```

通过离线阶段完成值打包重排，微核在热路径中读取权重完全退化为单流顺序访存，最大限度触发 CPU 硬件预取器，同时让每次载入的 4 个激活元素在寄存器中直接复用于相邻 2 列权重的点积计算。
