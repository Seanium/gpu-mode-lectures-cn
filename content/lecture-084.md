本讲由 Paulius Micikevicius 于 2025 年 11 月 15 日在 GPU MODE 主讲，系统梳理 AI 计算中的数值表示基础、从 FP32 到 FP16/BF16、FP8、MXFP8 与 FP4/NVFP4 的演进历程、浮点运算硬件特性（非结合律、淹没效应与 FMA），以及真实大语言模型权重张量的分块动态范围实证分析。

## 1. 导论与数表示基础

### Slide 01 · 数值学与人工智能

![Slide 01：数值学与人工智能](/assets/slides/lecture-084/slide-01.jpg)

- **标题**：数值学与人工智能（Numerics and AI）
- **主讲人**：Paulius Micikevicius
- **场次与日期**：GPU Mode，2025 年 11 月 15 日

### Slide 02 · 课程大纲与素材说明

![Slide 02：课程大纲与素材说明](/assets/slides/lecture-084/slide-02.jpg)

- **课程大纲（Outline）**：
  - 数值表示基础（Basics of number representation）
  - AI 数值格式简史（Brief history of AI numerics）
  - 若干浮点运算特性与“怪癖”（Some FP Quirks）
- **说明（Note）**：
  - 本讲大量素材借用自 NVIDIA 的公开技术演讲，主讲人的大部分数值学研究工作均在 NVIDIA 完成。

### Slide 03 · 实数轴

![Slide 03：实数轴](/assets/slides/lecture-084/slide-03.jpg)

- **无穷多个数值（Infinite number of values）**：
  - 整体尺度上：幅值可以任意大，也可以任意小，对应**无限范围**（infinite range）。
  - 局部尺度上：任意两个数值之间仍存在无穷多个数值，对应**无限精度**（infinite precision）。
- **图示说明**：页面下方绘制了一条向右延伸的连续实数轴，标出离散参考点 $-1$、$0$、$1$、$2$ 以及无理数 $\pi$，用以直观对比连续实数轴与计算机离散采样的差异。

### Slide 04 · 计算机数值表示

![Slide 04：计算机数值表示](/assets/slides/lecture-084/slide-04.jpg)

- **硬件无法处理无穷（Cannot do infinite）**：
  - 存储容量有限（Finite memory）。
  - 芯片硅片面积有限，或完成单次运算的时间有限（Finite silicon area / time to complete an operation）。
- **离散采样的本质**：
  - 必须采用某种数值表示法，对实数轴进行有限采样（samples the real number line）。
  - 由定义可知，必然存在无法被精确表示的数值。

### Slide 05 · 术语辨析：精密度与准确度

![Slide 05：术语辨析：精密度与准确度](/assets/slides/lecture-084/slide-05.jpg)

- **精密度（Precision）**：
  - 指采样点之间的间距——采样越精细，精密度越高（finer sampling $\rightarrow$ higher precision）。
  - 注意：某个数值完全可以“高度精密但不准确”（precise but inaccurate）。
- **准确度（Accuracy）**：
  - 指采样值与真实值之间的接近程度（how close a sample is to the actual value）。
- **以圆周率 $\pi$ 为例**：
  - `3.141543` 相比 `3.14`：**既更精密，也更准确**。
  - `3.143738` 相比 `3.14`：**更精密，但准确度更低**。

### Slide 06 · 两类主流二进制格式

![Slide 06：两类主流二进制格式](/assets/slides/lecture-084/slide-06.jpg)

- **仅讨论二进制表示**：
  - 诸如二进制编码十进制（binary-coded decimals，BCD）等格式不在本讲讨论范围内。
  - 核心问题是：**如何解码 $N$ 比特位模式**，也就是如何在实数轴上分布约 $2^N$ 个采样点。
- **整数变体（Integer variants）**：
  - 仅表示整数。
  - 以等间距（步长为 1 个单位）均匀采样实数轴。
- **浮点数（Floating point）**：
  - 同时表示整数与小数。
  - 以可变间距采样实数轴：在每一段相邻的 2 的幂次区间内均匀采样（uniformly for each power of 2 interval）。

### Slide 07 · 整数采样与浮点采样对比

![Slide 07：整数采样与浮点采样对比](/assets/slides/lecture-084/slide-07.jpg)

- **图示说明**：页面上下并列展示两条覆盖 $[-5, 6]$ 的实数轴采样对比图：
  - **上方数轴（整数采样）**：仅在整数位置 $-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6$ 放置等距刻度，相邻样本间距恒为 $1$。
  - **下方数轴（浮点采样）**：在零点附近刻度极为密集（图中标出 $0.25$ 与 $\pm 0.5$ 等小数刻度），随着幅值增大，每经过一个 2 的幂次区间（如 $[0.25, 0.5)$、$[0.5, 1)$、$[1, 2)$、$[2, 4)$、$[4, 8)$），区间内的采样点数量保持相同，但相邻样本的绝对间距成倍拉宽；当幅值处于 $[4, 6]$ 区间时，刻度间距放宽至 $1$（仅落在 $4, 5, 6$）。

### Slide 08 · 整数表示法

![Slide 08：整数表示法](/assets/slides/lecture-084/slide-08.jpg)

- **无符号整数（Unsigned）**：
  - 给定 $N$ 比特，可表示 $2^N$ 个唯一采样点（原文写作 $N$ unique samples，即 $0, 1, \dots, 2^N - 1$）。
  - 在 C 语言中，“溢出”遵循回绕（wrap around）语义：
    - 例如 8 位无符号整数下：$255 + 1 \rightarrow 0$。
    - 正因为标准要求严格回绕，有时无符号整数代码的执行速度反而慢于有符号整数（编译器受限，难以做激进代数化简）。
    - 实例：在一个每线程处理 128 个元素的 LayerNorm GPU 核函数中，使用不同符号整数导致寄存器占用为 **143 个对比 168 个寄存器**（143 vs 168 registers）。
- **符号-幅值（Sign-magnitude）**：
  - 1 比特用于符号，其余 $(N - 1)$ 比特用于幅值。
  - 关于 0 对称采样（正数与负数个数完全相同）。
  - 意味着同时存在正零（$+0$）和负零（$-0$）：
    - 一方面看似浪费了一个采样编码，另一方面可用于 “Lamport” 风格的同步信号传递。
- **二进制补码（Two's-complement）**：
  - 仅存在唯一一种零表示。
  - 关于 0 **非对称**（asymmetric）：负数比正数多一个采样点（例如 8 位补码范围为 $-128, \dots, 0, \dots, 127$）。

### Slide 09 · 整数在 AI 中的采用

![Slide 09：整数在 AI 中的采用](/assets/slides/lecture-084/slide-09.jpg)

- **主要应用场景**：
  - 主要用于**推理**（inference）。
  - 少量场景用于**训练**（training），例如 Google Cloud Blog 介绍的 TPU v5e 准确量化训练方案（Accurate Quantized Training，AQT）。
- **优势（Pros）**：
  - 在早期是突破 32 位或 16 位位宽下限的唯一手段。
  - 显著节省显存占用（memory footprint）与显存带宽（bandwidth），并换取更高的算术吞吐率（higher math rate）。
- **劣势（Cons）**：维持模型精度并不容易：
  - 神经网络默认在浮点空间训练，数值天然带有小数部分。
  - 必须引入**缩放因子**（scaling factors），才能让整数表达小数数值。
  - 需要依赖校准（calibration）、量化感知训练（QAT）等额外流程。

### Slide 10 · 线性运算可低成本处理缩放因子

![Slide 10：线性运算可低成本处理缩放因子](/assets/slides/lecture-084/slide-10.jpg)

（注：原幻灯片标题拼作 “Liner Operations”，意为线性运算 Linear Operations。）

- 设 $x = (x_i \mid 1 \le i \le k)$ 为一个实数向量。
- 设 $x^q$ 为向量 $x$ 的整数量化版本（integer-quantized version）。
- 设 $x' = (x_i^q \cdot \text{dscale}_x \mid 1 \le i \le k)$ 为反量化（dequantization）后对 $x$ 的近似。
- 同理定义向量 $y$ 及其反量化近似 $y'$。
- 于是，两者内积（线性运算）可写为：

$$z' = \sum_i x'_i \cdot y'_i = \text{dscale}_x \cdot \text{dscale}_y \sum_i x_i^q \cdot y_i^q$$

该式表明：反量化缩放因子 $\text{dscale}_x$ 与 $\text{dscale}_y$ 可以从求和内部直接提取到外部，核心的乘累加循环完全在低位宽整数域 $\sum_i x_i^q \cdot y_i^q$ 内高速完成，只需在结果处乘以一次标量缩放因子即可。

### Slide 11 · 整数校准实证示例

![Slide 11：整数校准实证示例](/assets/slides/lecture-084/slide-11.jpg)

- **数据来源**：Wu 等人论文 [arXiv:2004.09602](https://arxiv.org/abs/2004.09602)（*Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation*）。
- **Figure 2（右上图）**：ResNet50 第 3 层输入激活值的对数频次直方图与不同校准策略确定的截断范围（即将哪些阈值映射至最大整数 `max int`）：
  - 横轴激活值分布在 $0.0$ 至 $2.5$，纵轴频次为对数刻度（$10^0$ 至 $10^6$）。
  - 图中三条竖直虚线分别标出：`99.99%` 百分位截断约在 `1.1`、`entropy`（熵/KL 散度校准）约在 `1.4`、`max`（最大值校准）约在 `2.1`。
- **Table 5（右下图）核心观察**：
  - 最佳校准方式因网络结构而异（Best calibration varies by network）。
  - 对比 **BERT-L**（BERT Large）与 **EfficientNet b0**：
    - **99.99%+ 百分位校准**：对 BERT-L 效果最佳，对 EfficientNet b0 表现极差。
    - **熵校准（Entropy）与 99.9% 百分位校准**：对 BERT-L 是灾难性的（Catastrophic），对 EfficientNet b0 却效果最佳。
- **Table 5 完整实证数据**（训练后量化精度；权重采用 per-channel 或 per-column 最大值校准，激活采用表头所列校准方式；每行加粗为该模型最佳量化精度）：

| 模型 | fp32 | Max | Entropy | 99.9% | 99.99% | 99.999% | 99.9999% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MobileNet v1 | 71.88 | 69.51 | 70.19 | **70.39** | 70.29 | 69.97 | 69.57 |
| MobileNet v2 | 71.88 | 69.41 | 70.28 | 70.68 | **71.14** | 70.72 | 70.23 |
| ResNet50 v1.5 | 76.16 | 75.82 | **76.05** | 75.68 | 75.98 | 75.97 | 76.00 |
| ResNet152 v1.5 | 78.32 | 77.93 | **78.21** | 77.62 | 78.17 | 78.17 | 78.19 |
| Inception v3 | 77.34 | 72.53 | **77.54** | 76.21 | 77.52 | 77.43 | 77.37 |
| Inception v4 | 79.71 | 0.12 | 79.60 | 78.16 | **79.63** | 79.12 | 71.19 |
| ResNeXt50 | 77.61 | 77.31 | **77.46** | 77.04 | 77.39 | 77.45 | 77.39 |
| ResNeXt101 | 79.30 | 78.74 | 79.09 | 78.77 | 79.15 | **79.17** | 79.05 |
| EfficientNet b0 | 76.85 | 22.3 | **72.06** | 70.87 | 68.33 | 51.88 | 42.49 |
| EfficientNet b3 | 81.61 | 54.27 | 76.96 | 77.80 | **80.28** | 80.06 | 77.13 |
| Faster R-CNN | 36.95 | 36.38 | **36.82** | 35.22 | 36.69 | 36.76 | 36.78 |
| Mask R-CNN | 37.89 | 37.51 | 37.75 | 36.17 | 37.55 | 37.72 | **37.80** |
| Retinanet | 39.30 | 38.90 | 38.97 | 35.34 | 38.55 | **39.19** | **39.19** |
| FCN | 63.70 | 63.40 | 64.00 | 62.20 | 64.00 | **63.90** | 63.60 |
| DeepLabV3 | 67.40 | 67.20 | 67.40 | 66.40 | 67.40 | **67.50** | 67.40 |
| GNMT | 24.27 | 24.31 | **24.53** | 24.34 | 24.36 | 24.38 | 24.33 |
| Transformer | 28.27 | 21.23 | 21.88 | 24.49 | **27.71** | 20.22 | 20.44 |
| Jasper | 96.09 | 95.99 | **96.11** | 95.77 | 96.09 | 96.09 | 96.03 |
| BERT Large | 91.01 | 85.92 | 37.40 | 26.18 | 89.59 | **90.20** | 90.10 |

## 2. 浮点数编码机制与范围-精度谱系

### Slide 12 · 浮点数

![Slide 12：浮点数](/assets/slides/lecture-084/slide-12.jpg)

- **章节标题页**：浮点数（Floating Point），由此进入浮点编码、次正规数以及各类浮点格式的范围-精度图谱分析。

### Slide 13 · IEEE 浮点编码结构

![Slide 13：IEEE 浮点编码结构](/assets/slides/lecture-084/slide-13.jpg)

- **位域划分（`ExMy`）**：
  - **符号位（Sign）**：1 比特（`0` 表示正数，`1` 表示负数）。
  - **指数位（Exponent）**：$E$ 比特：
    - 表示 2 的幂次指数。
    - 采用偏置整数（biased integer）编码，偏置量为：
      $$\text{bias} = 2^{E-1} - 1$$
  - **尾数位（Mantissa）**：$M$ 比特：
    - 小数位依次对应权重 $2^{-1}, 2^{-2}, \dots$。
    - 二进制小数点前存在一个隐含的 `1`（implied 1 bit），**除非**当前处理的是次正规数（subnormals）。
- **FP16 编码示例**：
  - `E5M10`：1 位符号、5 位指数、10 位尾数。
  - 指数偏置：$\text{bias} = 2^{5-1} - 1 = 15$。
  - 位串 `0.10001.1010000000`（二进制）解码为十进制 $6.5_{10}$：
    $$2^{17 - 15} \times 1.101_2 = 2^2 \times (1 + 2^{-1} + 2^{-3})_{10} = 4 \times 1.625_{10} = 6.5_{10}$$

### Slide 14 · 浮点采样规律

![Slide 14：浮点采样规律](/assets/slides/lecture-084/slide-14.jpg)

- **指数位决定覆盖哪些 2 的幂次区间**：
  - 以 FP16（`E5M10`）为例：指数域可采样 $2^{-15}$ 至 $2^{15}$（准确计入次正规数后实际可下探至 $2^{-25}$ 至 $2^{15}$，后文详述；注：标准 IEEE FP16 最小正规数为 $2^{-14}$，最小次正规数为 $2^{-24}$）。
  - 指数位在很大程度上决定了格式的**动态范围**（dynamic range）。
- **尾数位决定相邻两个 2 的幂次之间的采样点数**：
  - `E5M10` 在每一个 2 的幂次区间内包含 $2^{10} = 1024$ 个采样点。
  - 尾数位决定了格式的**精密度**（precision）。
- **核心观察**：
  - 浮点数在每一对相邻 2 的幂次区间之间布置**相同数量**的采样点。
  - 例如：`E5M10` 在 $[0.25, 0.5)$ 之间有 1024 个采样点，在 $[128, 256)$ 之间同样有 1024 个采样点。

### Slide 15 · ExM2 在实数轴上的采样分布

![Slide 15：ExM2 在实数轴上的采样分布](/assets/slides/lecture-084/slide-15.jpg)

- **图示说明**：以拥有 2 位尾数的浮点格式 `ExM2` 为例，在 $[-5, 6]$ 实数轴上绘制所有采样刻度：
  - 每对相邻 2 的幂次区间内均精确分布 $2^2 = 4$ 个等距样本：
    - 在 $[0.5, 1)$ 区间：步长 $0.125$（$0.5, 0.625, 0.75, 0.875$）；
    - 在 $[1, 2)$ 区间：步长 $0.25$（$1, 1.25, 1.5, 1.75$）；
    - 在 $[2, 4)$ 区间：步长 $0.5$（$2, 2.5, 3, 3.5$）；
    - 在 $[4, 8)$ 区间：步长 $1$（$4, 5, 6, 7$）。
  - 零点附近（$0.25$ 与 $\pm 0.5$ 以内）刻度不断加密，而向绝对值较大方向则成倍稀疏。

### Slide 16 · 浮点编码的特殊值细节

![Slide 16：浮点编码的特殊值细节](/assets/slides/lecture-084/slide-16.jpg)

- 浮点格式包含若干**特殊值**（special values），通常通过保留特定的指数位模式（全 `0` 或全 `1`）进行编码：
  - **零值（正零与负零）**：指数位和尾数位全部置为 `0`。
  - **次正规数（Subnormals）**：指数位全为 `0`，尾数位不全为 `0`（下一页详述）。
  - **无穷大（Infinities，共 2 种编码）**：正无穷（$+\infty$）与负无穷（$-\infty$），指数位全为 `1`，尾数位全为 `0`。
  - **非数（NaNs，IEEE 标准中共 $2^{M+1} - 2$ 种编码，课件记作 $2^{M+1}$ 级编码空间）**：
    - 指数位全为 `1`，尾数位至少包含一个 `1`。
    - 由诸如 $\sqrt{-1}$、$(+\infty) + (-\infty)$ 等无定义运算产生。

### Slide 17 · 浮点次正规数

![Slide 17：浮点次正规数](/assets/slides/lecture-084/slide-17.jpg)

- **指数位的特殊解释**：
  - 当指数域全为 `0` 时，将其解释为最小去偏置正规指数值（例如 FP16 中为 $-14$）。
- **二进制小数点前没有隐含的 `1`（No implied 1 bit）**：
  - 以 FP16 次正规数 `0.00000.1010000000`（二进制）为例：
    $$0.00000.1010000000_2 = 2^{-14} \times 0.101_2 = 2^{-15} \times (1 + 2^{-2})_{10} = \dots$$
- **设计目的（Purpose）**：
  - 充分利用指数位全 `0` 时剩余的尾数位编码空间。
  - 向下扩展动态范围，但代价是精密度逐步递减（decreasing precision）：
    - 额外覆盖 $M$ 个 2 的幂次区间。
    - 尾数前导 `0` 越多，对应的 2 的幂次越低。
    - 同时意味着这些更小量级区间内的采样点数更少（可用剩余尾数位更少）：
      - `0.00000.1xxxx...`：处于 $2^{-15}$ 量级，保留 9 位精密度；
      - `0.00000.001xx...`：处于 $2^{-17}$ 量级，保留 7 位精密度。（注：原课件示例中指数域误多写了一位 `0`。）

### Slide 18 · 范围-精度图（FP32）

![Slide 18：范围-精度图（FP32）](/assets/slides/lecture-084/slide-18.jpg)

- **坐标轴定义**：
  - **横轴（X-axis）**：去偏置指数值（Debiased exponent values），可理解为任意幅值 $x$ 的 $\log_2(x)$。
  - **纵轴（Y-axis）**：该 2 的幂次区间内的采样点数（以比特计，Precision in bits），即**精密度**（precision）。
- **FP32（`e8m23`）曲线解读**：
  - 曲线左端从次正规区起点（指数 $-149$，精度 0 bit）呈阶梯状线性爬升，每增加 1 个指数步长精度提升 1 bit，直至指数 $-126$ 达到正规数满精度 **23 bits**；
  - 此后从指数 $-126$ 到 $+127$ 保持 **23 bits** 水平平台。

### Slide 19 · 16 位浮点格式对比（FP16 与 BF16）

![Slide 19：16 位浮点格式对比（FP16 与 BF16）](/assets/slides/lecture-084/slide-19.jpg)

- **图示解读**：在同一张范围-精度坐标系（横轴 Exponent 为 $-144$ 至 $+128$，纵轴 Precision 为 $0$ 至 $10$ bits）中对比两种 16 位浮点格式：
  - **FP16（`e5m10`，亮红色曲线）**：动态范围窄（次正规区从指数 $-24$ 爬升至 $-14$，正规区仅覆盖 $-14$ 至 $+15$），但在覆盖区间内精度高达 **10 bits**。
  - **BF16（`e8m7`，深红棕色曲线）**：沿用与 FP32 相同的 8 位指数，动态范围极宽（次正规区从 $-133$ 爬升至 $-126$，正规区覆盖 $-126$ 至 $+127$），但全区间精度平台为 **7 bits**。
- 两者呈现经典的**范围与精密度权衡**：BF16 牺牲 3 位尾数换取了与 FP32 一致的超大动态范围。

### Slide 20 · 走向更低位宽：FP8 格式

![Slide 20：走向更低位宽：FP8 格式](/assets/slides/lecture-084/slide-20.jpg)

- **E4M3 突破了传统 IEEE 风格编码的动态范围限制**：
  - 不编码无穷大（Doesn't encode infinities）。
  - 仅保留 1 种 NaN 编码（正负各一，课件中示例标注为 `0.1111.110`；注：OCP E4M3 规范实际将全 `1` 编码 `S.1111.111` 作为 NaN，最大有限幅值为 `S.1111.110` 即 448）。
  - 借此机制，E4M3 额外获得了指数为 $8$ 的区间（$2^8$ 量级），但该区间只有 7 个有效采样点，第 8 个编码留给 NaN。
- **右图曲线解读**（横轴 Exponent 为 $-16$ 至 $+16$，纵轴 Precision 为 $0$ 至 $3$ bits）：
  - **E4M3（蓝色曲线）**：次正规区自 $-9$ 阶梯爬升至 $-6$，正规区在 $[-6, 7]$ 维持 **3 bits** 精度，并在最右端指数 $[7, 8]$ 处出现一个微小下台阶（7 个样本，精度为 $\log_2 7 \approx 2.81$ bits）。
  - **E5M2（黄绿色曲线）**：遵循标准 IEEE 特殊值布局，次正规区自 $-16$ 爬升至 $-14$，正规区在 $[-14, 15]$ 维持 **2 bits** 精度，动态范围显著宽于 E4M3。

### Slide 21 · 全部浮点格式同图对比

![Slide 21：全部浮点格式同图对比](/assets/slides/lecture-084/slide-21.jpg)

- **图示解读**：将六种主流 AI 浮点格式绘制在同一张范围-精度图上（横轴 Exponent 为 $-160$ 至 $+128$，纵轴 Precision 为 $0$ 至 $24$ bits）：
  - **FP32（`e8m23`，黑色）**：高耸宽广的基准平台（23 bits，指数 $-149 \sim 127$）。
  - **BF16（`e8m7`，深棕红）**：宽度几乎与 FP32 重合（指数 $-133 \sim 127$），高度降为 7 bits。
  - **FP16（`e5m10`，亮红）**：宽度明显收缩至 $[-24, 15]$，高度为 10 bits。
  - **FP8-E5M2（黄绿）**：高度 2 bits，宽度 $[-16, 15]$。
  - **FP8-E4M3（深蓝）**：高度 3 bits，宽度 $[-9, 8]$。
  - **FP4-E2M1（青色）**：缩居零点附近的极小区间（高度 1 bit，指数覆盖仅 $-1$ 至 $+2$），直观揭示为何 4 位及 8 位格式必须配合细粒度缩放因子才能覆盖神经网络的真实分布。

### Slide 22 · 8 位浮点格式与 8 位 Posit（es=2）对比

![Slide 22：8 位浮点格式与 8 位 Posit（es=2）对比](/assets/slides/lecture-084/slide-22.jpg)

- **图示解读**：横轴 Exponent 为 $-26$ 至 $+26$，纵轴 Precision 为 $0$ 至 $3$ bits，对比 `e4m3`（蓝）、`e5m2`（黄绿）与 `posit8, es=2`（深绿）：
  - **Posit8（`es=2`）呈现出关于指数 $0$（即幅值 $1$）对称的“阶梯金字塔”型渐进精度分布（tapered precision）**：
    - 在 $[-4, 4)$ 区间提供最高的 **3 bits** 精度（与 E4M3 持平）；
    - 在 $[-8, -4)$ 与 $[4, 8)$ 降至 **2 bits** 精度；
    - 在 $[-12, -8)$ 与 $[8, 12)$ 降至 **1 bit** 精度；
    - 在 $[-24, -12)$ 与 $[12, 24]$ 仅剩 **0 bit** 精度（每个 binade 仅 1 个或更稀疏采样），动态范围最宽但两端精度急剧退化。
  - 相比之下，E4M3 和 E5M2 在正规数全区间内维持恒定尾数精度，硬件解码电路也更规整统一。

## 3. AI 数值演进历程：从 FP32、FP16/BF16 到 FP8 与 FP4

### Slide 23 · AI 数值演进之旅

![Slide 23：AI 数值演进之旅](/assets/slides/lecture-084/slide-23.jpg)

- **章节标题页**：AI 数值演进之旅（AI Numerics Journey），由此进入深度学习训练与推理数值格式的历史演进与实证分析。

### Slide 24 · AI 需要怎样的数值采样

![Slide 24：AI 需要怎样的数值采样](/assets/slides/lecture-084/slide-24.jpg)

- **核心问题**：AI 究竟需要怎样的数值采样？
  - 坦率地说：**我们并不知道理论最优解**（We don't know）。
- **降低单值位宽的强大驱动力**：
  - 减少显存占用（memory footprint）。
  - 降低显存带宽压力（memory bandwidth pressure）。
  - 允许在相同硅片面积内堆叠更多算术计算单元（pack more math units into the same silicon area）。
- **经验驱动的演进路径**：
  - 大量实证研究持续指导并推动混合精度配方（mixed-precision recipes）的迭代。
  - 历史演进轨迹：**FP32 $\rightarrow$ FP16/BF16 $\rightarrow$ FP8 $\rightarrow$ FP4（以及 FP6）**。

### Slide 25 · CNN 训练数值直方图

![Slide 25：CNN 训练数值直方图](/assets/slides/lecture-084/slide-25.jpg)

- **左图解读**：某 CNN 训练过程中四类张量数值的指数直方图（横轴以 C 十六进制浮点记法标出指数，从 `-inf`、`0`、`0x1p-90` 直至 `0x1p15`、`inf`；纵轴为归一化比例 $0.0 \sim 0.9$）：
  - `ag`（绿色）：激活梯度（Activation gradients），包含大量精确零值（在 `0` 柱处高达约 $0.67$），非零主体集中在 $2^{-32} \sim 2^{-20}$ 之间。
  - `wg`（黑色）：权重梯度（Weight gradients），主体分布在 $2^{-18} \sim 2^{-6}$ 之间。
  - `wd`（蓝色）：权重（Weights），主体集中在 $2^{-13} \sim 2^{-4}$ 之间，峰值位于 $2^{-7} \sim 2^{-6}$。
  - `ad`（红色）：激活值（Activations），受 ReLU 等操作影响约半数为 `0`，非零部分幅值最大，分布在 $2^{-4} \sim 2^{10}$ 之间。
- **右图文字（幅值递增顺序 / Order of increasing value magnitudes）**：
  1. 激活梯度（Activation gradients）
  2. 权重梯度（Weight gradients）
  3. 权重（Weights）
  4. 激活值（Activations）

### Slide 26 · CNN 训练的 FP32 全张量直方图

![Slide 26：CNN 训练的 FP32 全张量直方图](/assets/slides/lecture-084/slide-26.jpg)

- **数据采集方式**：在完整训练周期内，对模型所有张量进行统计收集（Collected over all tensors, throughout training）。
- **左侧四联子图说明**（自上而下依次展示四类张量的 FP32 指数分布直方图）：
  1. **Weights（蓝色）**：权重集中在 $-12 \sim 0$ 指数附近。
  2. **Activations（绿色）**：大量元素为 0（最左侧高柱），非零值集中在 $-6 \sim +3$ 指数附近。
  3. **Weight Gradients（红色）**：权重梯度整体偏小，峰值位于约 $-10$ 指数附近。
  4. **Activation Gradients（黑色）**：激活梯度量级最小，主体横跨 $-40 \sim -10$ 指数区间。

### Slide 27 · FP16 可表示范围在训练分布中的覆盖

![Slide 27：FP16 可表示范围在训练分布中的覆盖](/assets/slides/lecture-084/slide-27.jpg)

- **图注**：**蓝色阴影区域表示 FP16 的可表示范围**（Blue indicates FP16 representable range）。
- **图示观察**：
  - 权重（Weights）、激活值（Activations）与权重梯度（Weight Gradients）基本完全落在 FP16 蓝色覆盖区之内；
  - 唯独**激活梯度（Activation Gradients，最下方黑色直方图）有相当大比例的分布跌落到蓝色区域左侧**——在未加处理的 FP16 训练中，这些小梯度会直接下溢归零（underflow to zero），破坏反向传播信号。

### Slide 28 · FP16 在梯度分布中未使用的上界范围

![Slide 28：FP16 在梯度分布中未使用的上界范围](/assets/slides/lecture-084/slide-28.jpg)

- **图注**：**橙色阴影区域表示 FP16 中未被使用的范围**（Orange indicates unused range of FP16）。
- **图示观察**：在权重梯度（Weight Gradients）和激活梯度（Activation Gradients）两幅子图中，FP16 可表示范围的高端部分（从指数约 $0$ 一直到 $+15$）完全处于空置状态，浪费了超过一半的正指数动态空间，而与此同时低端大量激活梯度却在发生下溢。

### Slide 29 · 解决方案：损失缩放（Loss Scaling）

![Slide 29：解决方案：损失缩放](/assets/slides/lecture-084/slide-29.jpg)

- **解决方案（Solution）**：对损失值乘以一个缩放因子（apply a scale factor to loss）：
  - 根据微积分链式法则（by chain rule），该操作会自动等比例放大反向传播中的所有梯度（will scale all gradients）。
  - 将原本偏小的梯度分布整体右移进 FP16 的可表示范围（moves values into FP16 representable range）。
  - 在优化器执行权重更新之前，对梯度执行反缩放（unscale prior to weight update by optimizer）。
- **左侧图示变化**：可以看到红色权重梯度与黑色激活梯度直方图均向右平移，完整落入蓝色 FP16 可表示区间内，同时仍未触及上溢出界限。

### Slide 30 · 损失缩放对训练收敛曲线的影响

![Slide 30：损失缩放对训练收敛曲线的影响](/assets/slides/lecture-084/slide-30.jpg)

（注：原幻灯片右上方残留了一行作者占位文本 `• asdf`。）

- **训练损失曲线解读**（来自 NVIDIA 混合精度训练经典实验，横轴为迭代步数 `0K` 至 `2,000K`，纵轴为训练损失 `2.5` 至 `5.0`）：
  - **蓝色曲线（`F32`）**：FP32 基线训练，损失平稳下降至约 `2.8`。
  - **橙色曲线（`Volta, scale=1`）**：在 Volta GPU 上直接以 FP16 训练而不做损失缩放（缩放因子为 1），在约 `400K` 步后由于梯度大量下溢开始偏离基线，损失持续攀升并在约 `900K` 步前发散。
  - **绿色曲线（`Volta, scale=128`）**：引入固定损失缩放因子 `128` 后，曲线与 `F32` 基线紧密重合。
- **右上角局部放大子图**（聚焦 `1,250K` 至 `1,950K` 步，纵轴 `2.6` 至 `3.1`）：绿色 `Volta, scale=128` 与蓝色 `F32` 在后期高度重合，并稳定收敛至 `2,000K` 步（损失约 `2.8`）。

### Slide 31 · 动态损失缩放因子演化轨迹

![Slide 31：动态损失缩放因子演化轨迹](/assets/slides/lecture-084/slide-31.jpg)

- **折线图解读**：展示动态损失缩放（Dynamic Loss Scaling）过程中，损失缩放因子（纵轴 `Loss scale`，对数刻度从 `524,288` 即 $2^{19}$ 到 `67,108,864` 即 $2^{26}$）随训练迭代步数（横轴 `Iteration`）的自适应阶梯变化：
  - 初始设定较高（从 $2^{25}$ 开始），遇到梯度上溢时减半回退并跳过该步更新；若连续多步无上溢则倍增尝试上探，最终在 $2^{20}$（`1,048,576`）至 $2^{23}$（`8,388,608`）之间形成锯齿状稳定波动。
- **底部核心结论**：
  - `Smallest scaling factor = 2^20 -> max dW magnitude didn't exceed 2^-5`
  - 译文：整个训练过程中最小的缩放因子为 $2^{20}$，这意味着权重梯度 $dW$ 的最大幅值从未超过 $2^{-5}$（因为 FP16 最大正规指数为 $2^{15}$，若 $2^{20} \cdot |dW|$ 未上溢，则 $|dW| \lesssim 2^{15 - 20} = 2^{-5}$）。

### Slide 32 · 梯度更新跳过（Update Skipping）的影响

![Slide 32：梯度更新跳过的影响](/assets/slides/lecture-084/slide-32.jpg)

（注：原幻灯片右上方残留了一行作者占位文本 `• asdf`。）

- **图表解读**：动态损失缩放机制在检测到梯度上溢（`Inf`/`NaN`）时会跳过当次权重更新（Update Skipping）。左图对比了跳过 0.1% 更新步（蓝色圆点 `Skip 0.1%`，带误差棒）与完全不跳过更新（橙色圆点 `No Skip`，带误差棒）在横轴 `200` 至 `380` 区间、纵轴精度指标 `0.56` 至 `0.574` 上的表现：
  - 两条曲线连同误差区间高度重叠（蓝色 `Skip 0.1%` 甚至略微偏高），实证表明偶尔因溢出跳过极少量更新（如 0.1%）对最终模型收敛质量没有负面影响。

### Slide 33 · 16 位训练：BF16 取代 FP16

![Slide 33：16 位训练：BF16 取代 FP16](/assets/slides/lecture-084/slide-33.jpg)

- **16 位训练早已取代 FP32**（Has long replaced FP32）。
- **BF16 进一步取代了 FP16**（BF16 superseded FP16）：
  - 更大的动态范围让工程实现大大简化：不再需要损失缩放因子（no need for scale factors）。
  - 偶尔仍会出现 FP16 更大尾数位带来优势的特殊场景：例如长序列（long sequences）以及注意力机制中的 Softmax 计算存在相关证据。
- **右图**：再次对照展示 `fp16 (e5m10)`（红）与 `bf16 (e8m7)`（深棕红）的范围-精度曲线，直观呼应 BF16 宽范围与 FP16 高尾数精度的差异。

### Slide 34 · FP8 格式与行业变体

![Slide 34：FP8 格式与行业变体](/assets/slides/lecture-084/slide-34.jpg)

- **两种主力格式（Two formats）**：
  - `E4M3`
  - `E5M2`
- **若干行业变体（Several variants）**：
  - OCP、Graphcore、Tesla 以及 IEEE 工作组均提出过各自变体。
  - **主要差异（Differences）**：
    - 保留正负零（`+-0`）还是仅保留单一零表示；
    - 指数偏置值（Exponent bias value）的选取不同。
    - 总体而言，这些差异对 AI 工作负载而言更多是“哲学层面”的分歧，而非产生实质性能或精度差异（More philosophical than impactful on AI workloads）。
- **右图**：对照展示 `e4m3`（蓝）与 `e5m2`（黄绿）的范围-精度曲线。

### Slide 35 · FP8 动态范围与缩放因子粒度

![Slide 35：FP8 动态范围与缩放因子粒度](/assets/slides/lecture-084/slide-35.jpg)

- **FP8 动态范围（FP8 Dynamic range）**：
  - `E5M2`：约 32 个 binade（2 的幂次区间）。
  - `E4M3`：约 18 个 binade。
  - 仅靠一个全局缩放因子覆盖模型全部张量是远远不够的（Insufficient to have a single scale factor for all tensors）。
- **缩放因子粒度（Scale factor granularity）**：
  - **逐张量（Per-tensor）**：适用于部分神经网络。
  - **逐子张量（Per-subtensor）**：另一些网络所必需：
    - **逐行（Per-row）**：计算开销相对低廉。
    - **逐块（Per-block）**：在支持 MXFP 的 Blackwell / MI300 之前，随着分块尺寸变小，硬件计算代价会迅速变得高昂。
- **右图说明**：
  - **右上图**：Transformer 不同线性层（`Proj`、`FC2`、`FC1`、`QKV`、`BMM1`）的指数分布曲线（横轴 `-70` 至 `-10`，纵轴 `0%` 至 `25%`），可见不同层的指数中心和长尾跨度显著错位（例如 `BMM1` 紫线尾部延伸至 `-60` 以下），单一全局缩放因子无法兼顾。
  - **右下图**：两个张量在指数 `-16` 至 `+4` 范围内的分布对比（分别峰值位于 `-5` 与 `-1`），进一步说明不同张量/子张量需要各自独立的缩放因子以对齐 FP8 的窄动态窗口。

### Slide 36 · 缩放因子粒度的精度与性能权衡

![Slide 36：缩放因子粒度的精度与性能权衡](/assets/slides/lecture-084/slide-36.jpg)

- **结果质量（Result quality）**：受益于**更小的分块**（smaller blocks）：
  - 块内所需的动态范围更窄（Required dynamic range is narrower）。
  - 大幅值“离群点”（outlier）造成的“波及半径”（blast radius）更小：
    - 被迫冲刷归零（flush to 0）的其他小数值更少。
- **计算性能与速度（Compute performance / speed）**：
  - 矩阵乘法（Matrix multiplies）更受益于**更大的分块**（larger blocks，减少内积中途重缩放次数）。
  - 编码/量化过程（Encoding）本身则可能受益于**更小的分块**（如在寄存器/局部归约内更易求取块最大绝对值）。
- **右图说明**：
  - **右上（Per-Tensor Scaling Factors）**：整个行向量与列向量各仅配 1 个紫色缩放因子，“每个点积只需处理**一次**缩放因子”（Scaling factor processing once per dot-product）。
  - **右下（Per-Block Scaling Factors）**：行向量与列向量被切分为多个小块，每块自带紫色缩放因子，“每个点积需要处理**多次**缩放因子”（Scaling factor processing many times per dot-product）。

### Slide 37 · OCP MX 微缩放分块格式

![Slide 37：OCP MX 微缩放分块格式](/assets/slides/lecture-084/slide-37.jpg)

- **细粒度缩放（Fine-grained scaling）**：
  - **数据块（Data）**：32 个元素构成一个块（32-element blocks），块内元素采用 OCP FP8、FP6 或 FP4 编码。
  - **元数据（Metadata）**：每个块共享一个 `E8M0` 格式（纯 8 位无符号指数、无尾数，即 2 的整数次幂）的缩放因子。
- **硬件原生支持（HW support）**：
  - GEMM 矩阵乘法**无性能降速**（No slowdowns for GEMMs）。
  - 代表硬件：NVIDIA Blackwell、AMD MI300。
- **右图结构示意**：
  - 左侧紫色方块为 **Metadata**（缩放因子 `16`），右侧绿色序列为低精度数据块 **Block of data values**（`1.5`, `3.0`, `0.5`, `...`, `2.0`）。
  - 箭头展示反缩放解码过程：$16 \times 1.5 = 24$、$16 \times 0.5 = 8$。

### Slide 38 · MXFP8 推理实践与实证数据

![Slide 38：MXFP8 推理实践与实证数据](/assets/slides/lecture-084/slide-38.jpg)

- **出处**：NVIDIA GTC 2025 演讲 [Session S72458](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72458/)。
- **针对高精度（BF16、FP16）训练出的模型**：
  - **无需量化感知训练（QAT），也无需校准式训练后量化（PTQ）**（Don't need QAT, don't need PTQ）。
  - **推理引擎工作流**：
    - 离线将模型参数转换为 MXFP8（Converts model params to MXFP8 offline）。
    - 在运行时动态将激活值转换为 MXFP8，并依据每个数据块的实际数值逐块计算元数据缩放因子（Converts activations to MXFP8 at run-time; metadata is computed per block, based on its values）。
- **实证数据（Empirical data）**：
  - **DeepSeekR1**：FP8 基线 `87.05` vs MXFP8 `87.03`
  - **Llama 3 70B**：BF16 基线 `78.6` vs FP8 `78.4`
  - **Nemotron 340B**：BF16 基线 `81.1` vs MXFP8 `81.0`
- **右下柱状图（MXFP8 5-shot MMLU）**：对比 `baseline`（深蓝；DeepSeek R1 基线为 FP8，其余均为 BF16）与 `MXFP8`（橙色）在 7 个不同规模模型（`8B-3.3T`、`22B-1T`、`22B-3.5T`、`15B-8T`、`340B-15T`、`llama3 70B`、`DeepSeekR1`）上的 5-shot MMLU 得分，各模型柱高几乎完全一致，呈现近乎无损的即插即用推理表现。

### Slide 39 · MXFP8 训练实践

![Slide 39：MXFP8 训练实践](/assets/slides/lecture-084/slide-39.jpg)

- **出处**：论文 [arXiv:2506.08027](https://arxiv.org/abs/2506.08027)。
- **全程仅使用 E4M3（Only E4M3）**：
  - 包括激活梯度（activation gradients）在内也统一采用 E4M3。
  - 过去在采用较粗粒度缩放因子的“标准（vanilla）”FP8 训练中，必须使用 `E5M2` 来承接大动态范围的梯度。
  - 在细粒度分块缩放加持下统一改用 `E4M3`，使得更多原本对精密度要求较高的网络层也能被安全量化。
- **右图（Figure 2：8B LLM 在 15T tokens 上的预训练结果）**：
  - **上方曲线（Validation perplexity）**：BF16（黑色）与 MXFP8（绿色）在 0 至 15T tokens 全程验证困惑度紧密重合；局部放大图（14T–15T tokens，困惑度 `3.22` 至 `3.32`）显示两条曲线几乎无法区分。
  - **下方左图（Avg. 5-shot MMLU score）**：对比 BF16（黑）、FP8（橙）与 MXFP8（绿）从 3T 到 15T tokens 的 MMLU 曲线（约 56% 升至约 70.5%，放大图聚焦 13T–15T），三者走势一致。
  - **下方右图（Avg. 1-shot score across 9 reasoning tasks）**：在 9 项推理任务平均 1-shot 得分上（约 59% 升至约 64.5%，放大图聚焦 13T–15T），MXFP8（采用论文提出的舍入方法与全张量 E4M3 量化）全面追平 BF16 与 FP8。

### Slide 40 · FP4（E2M1）编码规范

![Slide 40：FP4（E2M1）编码规范](/assets/slides/lecture-084/slide-40.jpg)

- **由 OCP MXFP 规范定义编码**（左下角标注 OCP MXFP spec 链接，即 Open Compute Project MX v1.0 规范）：
  - **`E2M1` 格式**：可表示的非负幅值仅有 8 个，分别为 **`0, 0.5, 1, 1.5, 2, 3, 4, 6`**（加上符号位共 16 个编码，含 $\pm 0$）。
  - **无无穷大、无 NaN**（No infinities, no NaNs）：改由块级指数（block exponent / metadata）来传递异常信号。
    - 省去特殊值编码后，可以在 4 比特极小码空间中多换取一个实数轴采样点（即多出幅值 `6`）。

### Slide 41 · NVFP4 训练后量化（PTQ）推理实证

![Slide 41：NVFP4 训练后量化（PTQ）推理实证](/assets/slides/lecture-084/slide-41.jpg)

- **出处**：NVIDIA GTC 2025 演讲 [Session S72458](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72458/)。
- **核心观察（Observations）**：
  - 直接采用 PTQ 通常会带来几个百分点的精度下降（PTQ reduces accuracy by a couple percentage points）。
  - **模型规模越大，精度保持得越好**（Larger models retain more accuracy）：以下超大模型的精度降幅均控制在 **0.5 个百分点以内**：
    - `DeepSeek 671B R1`
    - `Llama3.1 405B instruct`
    - `Nemotron 340B`
- **量化范围（Quantization）**：
  - 量化全部 Transformer 块中线性层的权重与激活值（`QKV`、`Proj`、`MLP`）。
  - MoE 路由器（MoE router）保留在 FP8 精度，对整体推理速度无影响（No impact on speed）。
- **校准方式（Calibration）**：
  - 最大值校准（Max-calibration）。
  - 校准数据集：`Wikitext-103`、`CNN_DailyNews`。
- **右侧柱状图（MMLU 5-shot）**：对比 `BF16`（深蓝）与 `FP4-PTQ`（橙色）在 17 个模型上的表现（`Llama3 8B`、`Llama3 8B Instr`、`Llama3 70B`、`Llama3.1 405B Instr`、`Gemma 2B`、`Gemma 7B`、`Gemma2 9B`、`Mixtral 8x7B`、`Qwen-1.5-1.8B`、`Qwen-1.5-4B`、`Qwen-1.5-7B`、`Qwen-1.5-14B`、`Qwen-1.5-32B`、`Qwen-1.5-72B`、`Nemotron4-15B`、`Nemotron4-340B`、`DeepSeek 671B R1`），清晰呈现小模型略有掉点而百亿/千亿级大模型几乎与 BF16 持平的规律。

### Slide 42 · NVFP4：超越 PTQ 的精度恢复手段

![Slide 42：NVFP4：超越 PTQ 的精度恢复手段](/assets/slides/lecture-084/slide-42.jpg)

- **出处**：NVIDIA GTC 2025 演讲 [Session S72458](https://www.nvidia.com/en-us/on-demand/session/gtc25-s72458/)。
- **当 PTQ 精度不足时的几种恢复选项**：
  - 仅量化一部分算子（Quantize a subset of operations）。
  - 对所有算子实行“仅权重量化”（Quantize only weights for all operations）：
    - 无法加速算术计算（Does not accelerate math）；
    - 但有助于缓解显存占用与显存带宽压力，对推理生成阶段的小批量（low-batch gen-phase）场景可能很有收益。
  - 应用 AWQ 等同类平滑/激活感知量化技术（Apply AWQ and similar techniques）。
  - **量化感知训练（QAT，Quantization Aware Training）**。
- **左下柱状图（MMLU 5-shot）**：在 `Nemotron 15B`、`Nemotron 340B` 与 `llama 3.1 8B` 上对比 `BF16`（蓝）、`FP4 PTQ`（橙）与 `FP4 QAT`（绿），可见经过 QAT 后，`Nemotron 15B` 和 `llama 3.1 8B` 的掉点被完全补齐，恢复至与 BF16 基本一致的水平。
- **右下 QAT 配方说明**：
  - **Nemotron QAT**：使用原始任务损失进行 QAT，仅消耗不到原始训练数据量的 **0.05%**。
  - **Llama QAT**：针对每个线性层开展蒸馏训练，使用 NVIDIA 数据集的一个子集。

### Slide 43 · FP4 预训练：MXFP4 与 NVFP4 对比

![Slide 43：FP4 预训练：MXFP4 与 NVFP4 对比](/assets/slides/lecture-084/slide-43.jpg)

- **出处**：论文 [arXiv:2509.25149](https://arxiv.org/abs/2509.25149)。
- **两种 FP4 块格式规格对比**：
  - **MXFP4**：32 元素分块（32-element block）+ `E8M0` 缩放因子。
  - **NVFP4**：16 元素分块（16-element block）+ `E4M3` 缩放因子。
- **右图（Figure 6：NVFP4 与 MXFP4 预训练对比）**：
  - **(a) 相对 BF16 基线的训练损失相对差异（`0` 至 `1T` tokens）**：纵轴为相对 BF16 的损失百分比差距（`0.0%` 至 `-3.0%`）。绿线 **NVFP4** 稳定保持在 `-0.5%` 至 `-1.5%` 左右；红线 **MXFP4** 差距明显更大，逐步跌至 `-1.5%` 至 `-2.7%`（且在约 `0.8T` 处出现一次尖峰波动）。
  - **(b) 不同 token 预算下的最终验证损失（Validation loss）**：绿点 **NVFP4** 在训练 **`1T` tokens** 时达到约 `1.267` 的验证损失；红线 **MXFP4** 在 `1T` tokens 时验证损失为约 `1.277`、`1.25T` tokens 时为约 `1.2695`，必须多消耗 36% 算力训练至 **`1.36T` tokens** 才能追平 NVFP4 在 `1T` tokens 时的验证损失（训练至 `1.5T` tokens 降至约 `1.264`）。

### Slide 44 · 深入缩放因子选择与格式精度

![Slide 44：深入缩放因子选择与格式精度](/assets/slides/lecture-084/slide-44.jpg)

- **缩放因子的选取策略各不相同**（Scale factor selection recipes can vary）。
- **经典配方（Classical recipe）**：
  - 在高精度数值块中找到最大绝对值 `amax`（maximum absolute value）。
  - 计算编码缩放因子 `encode_scale`，使 `amax * encode_scale` 尽可能接近目标低精度格式的最大可表示值，同时不发生溢出。
  - 经验教训：在部分 FP8 训练实验中，如果允许溢出并采用饱和截断（saturating），训练收敛进度会出现落后。
- **缩放因子自身的数据格式也会带来显著差异**：
  - 更高精度的缩放因子可以更充分地利用目标低精度格式的表示范围（expose more of the format's range）。
  - 更高精度的缩放因子还能在反量化解码时更准确地还原块内原始数值（more accurately represent block values）。

### Slide 45 · 缩放因子精度算例：E8M0 对比 E4M3

![Slide 45：缩放因子精度算例：E8M0 对比 E4M3](/assets/slides/lecture-084/slide-45.jpg)

- **已知条件**：
  - FP4 正幅值采样点：`0, 0.5, 1, 1.5, 2, 3, 4, 6`。
  - 假设某数据块的最大绝对值 `block amax` 为 **`3.6`**。
- **采用 `E8M0` 缩放因子（仅支持 2 的整数次幂）**：
  - 只能取 `scale = 1`（取 `2` 则过大，因为 $2 \times 3.6 = 7.2 > 6$ 会发生溢出）。
  - `3.6` 只能被舍入为 **`4`**——直接“浪费”了 FP4 中的最大采样点 `6`（相当于浪费了约 **15%** 的可用非零采样点）。
- **采用 `E4M3` 缩放因子（具备 3 位小数尾数精度）**：
  - 可选取精细缩放因子 `scale = 1.625`。
  - $1.625 \times 3.6 = 5.85$，舍入到 **`6`**——不再浪费 15% 的编码采样点！
  - 同时，反量化解码后对原始值 `3.6` 的还原准确度也明显更高：
    - `E4M3` 方案解码值：$6 / 1.625 = 3.6923$（误差约 `0.0923`）；
    - `E8M0` 方案解码值：$4 / 1.000 = 4$（误差高达 `0.4`）。

### Slide 46 · 其他低精度方向：二值/三值训练与码本量化

![Slide 46：其他低精度方向：二值/三值训练与码本量化](/assets/slides/lecture-084/slide-46.jpg)

- **二值与三值训练（Binary and Ternary Training）**：
  - 使用 $\{0, 1\}$ 或 $\{-1, 0, 1\}$ 离散集合进行训练（当然同样需要配合缩放因子）。
  - 代表论文之一（该领域还有诸多工作）：[arXiv:2402.17764](https://arxiv.org/abs/2402.17764) *The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*。
- **码本量化（Codebooks）**：
  - 利用查找表（look-up tables，LUT）压缩存储占用。
  - 示例：一张 16 项查找表仅需 4 位索引（4-bit indices），而表内存储的实际数值可以是更高精度。
  - 其在深度神经网络中的应用至少可追溯至 2015 年前后 Song Han 等人的经典工作：[arXiv:1510.00149](https://arxiv.org/abs/1510.00149) *Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding*。

### Slide 47 · 面向低精度的网络适配与张量变换技术

![Slide 47：面向低精度的网络适配与张量变换技术](/assets/slides/lecture-084/slide-47.jpg)

- 这是一个非常活跃的研究领域（Active area of research）。
- **核心思路（General idea）**：
  - 对张量施加特定的数学变换，以压缩其所需的动态范围（reduce the required dynamic range）。
- **代表方法（Examples）**：
  - 额外的归一化层（Additional normalizations）。
  - **AWQ**、**SmoothQuant**、**SVDQuant**、**RHT**（随机哈达玛变换，Randomized Hadamard Transform）等。

## 4. 浮点数运算特性与硬件怪癖

### Slide 48 · 浮点怪癖

![Slide 48：浮点怪癖](/assets/slides/lecture-084/slide-48.jpg)

- **章节标题页**：浮点怪癖（FP Quirks），由此进入浮点运算中的非结合律、淹没效应与融合乘加指令（FMA）解析。

### Slide 49 · 浮点怪癖概览

![Slide 49：浮点怪癖概览](/assets/slides/lecture-084/slide-49.jpg)

- **两大典型现象**：
  - 非结合律（Non-associativity）
  - 融合乘加指令（FMA）
- **根本诱因**：
  - 有限精度下的**舍入**（Rounding）几乎是所有这些反直觉现象的默认根源。

### Slide 50 · 浮点加法非结合律

![Slide 50：浮点加法非结合律](/assets/slides/lecture-084/slide-50.jpg)

- **在浮点运算中，加法求值顺序至关重要**：
  - $(A + B) + C$ 并不总是等于 $A + (B + C)$。
  - 根本原因在于每次运算后都必须向有限个采样点进行舍入（后页展开算例）。
- **现实工程中会导致运算顺序发生变化的因素**：
  - **不同硬件平台**：底层点积（dot-product）指令归约树宽度与尺寸不同。
  - **同一硬件平台**：不同的编译器优化级别、原子操作（atomics）的并发完成顺序、基于任务队列（work-queue）的动态调度实现。

### Slide 51 · 浮点“淹没效应”（Swamping）

![Slide 51：浮点淹没效应](/assets/slides/lecture-084/slide-51.jpg)

- **定义**：当两个数量级悬殊的浮点数相加时，若相加结果仍等于那个较大数本身，这种现象称为**淹没效应**（Swamping）。
- **以 `E5M2`（2 位尾数）为例**：
  - 十进制直观：$32 + 3.5 = 32$。
  - 二进制推导：

$$1.00_2 \times 2^5 + 1.11_2 \times 2^1 = \underbrace{1.00_2 \times 2^5 + 0.000111_2 \times 2^5}_{\text{加法前先对齐二进制小数点（将指数对齐到较大者）}} = \underbrace{1.00\color{red}{0111}_2 \times 2^5 = 1.00_2 \times 2^5}_{\text{将结果尾数舍入至 2 位（此处完全丢失低位精度）}}$$

- **图示标注说明**：
  - 第一段花括号：`Align the binary point prior to addition (make exponents equal to the larger of the 2)`——加法前对齐二进制小数点，使两者指数统一为较大指数 $2^5$；
  - 第二段花括号（图中将舍去的 `0111` 标红）：`Round the result mantissa to 2 bits (in this case loses precision)`——结果尾数截断舍入回 2 位，`0111` 小于半个 ULP 而被舍去，最终仍得 $1.00_2 \times 2^5 = 32$。

### Slide 52 · 浮点加法顺序对结果的影响

![Slide 52：浮点加法顺序对结果的影响](/assets/slides/lecture-084/slide-52.jpg)

- **以 `E5M2` 格式计算三数之和为例**：
  - 十进制表达式：$32 + 3.5 + 4$
  - `E5M2` 二进制表示：$1.00_2 \times 2^5 + 1.11_2 \times 2^1 + 1.00_2 \times 2^2$
- **顺序一：$(32 + 3.5) + 4 = 32$**
  - 先算 $32 + 3.5$：
    $$1.00_2 \times 2^5 + 0.000111_2 \times 2^5 = 1.000111_2 \times 2^5 \xrightarrow{\text{舍入}} 1.00_2 \times 2^5 = 32$$
  - 再算 $32 + 4$：
    $$1.00_2 \times 2^5 + 1.00_2 \times 2^2 = 1.00_2 \times 2^5 + 0.001_2 \times 2^5 = 1.001_2 \times 2^5 \xrightarrow{\text{向偶数舍入}} 1.00_2 \times 2^5 = 32$$
    （图中将第 3 位小数 `1` 与舍入后末位 `0` 标红，说明 $1.001_2$ 恰好处于中点，按 IEEE 754 就近舍入到偶数规则向下舍入为 $1.00_2$。）
- **顺序二：$32 + (3.5 + 4) = 40$**
  - 先算 $3.5 + 4$：
    $$1.11_2 \times 2^1 + 1.00_2 \times 2^2 = 0.111_2 \times 2^2 + 1.00_2 \times 2^2 = 1.111_2 \times 2^2 \xrightarrow{\text{向偶数舍入进位}} 1.00_2 \times 2^3 = 8$$
    （$1.111_2$ 同样位于中点，按就近舍入到偶数规则进位至 $2.00_2 \times 2^2 = 1.00_2 \times 2^3 = 8$。）
  - 再算 $32 + 8$：
    $$1.00_2 \times 2^5 + 1.00_2 \times 2^3 = 1.00_2 \times 2^5 + 0.01_2 \times 2^5 = 1.01_2 \times 2^5 = 40$$
- **底部注释（Note）**：本算例借助淹没效应演示加法顺序差异，但即便在不发生淹没效应的情况下，非结合律同样可能出现。

### Slide 53 · 融合乘加指令（FMA）

![Slide 53：融合乘加指令（FMA）](/assets/slides/lecture-084/slide-53.jpg)

- **单条指令完成 $a \times b + c$**：
  - 由 IEEE 754 标准定义，绝大多数现代芯片（GPU、CPU）均已硬件实现。
  - 规范要求中间乘积 $a \times b$ 必须以**全精度**保留（即在执行加法之前不进行舍入）。
- **大多数情况下，FMA 比分立的 `FMUL` + `FADD` 指令对更准确**。
- **但也可能导致初看令人意外的结果**：
  - **William Kahan 经典反例**：即便 $x = y$，计算 $x \times x - y \times y$ 的结果也可能**不为 0**！
  - 触发条件：当精确乘积 $x \times x$ 所需的有效位超过当前浮点格式所能容纳的尾数位宽（从而发生舍入）时。
  - **FMA 实现方式**：
    ```c
    temp = y * y;        // 会发生舍入（Rounding will happen）
    FMA(x, x, -temp);    // x * x 保留全精度，不舍入（No rounding of x * x）
    ```
    结果即为 $x^2 - \text{round}(x^2) \neq 0$（甚至可能是负数！）。
  - **分立 `FMUL` + `FADD` 实现方式**：对 $x \times x$ 和 $y \times y$ 均执行相同舍入，相减必得 0。
- **编译器优化会影响 FMA 的使用程度**：
  - 编译器通常提供专门的编译选项（flags）来控制是否自动融合生成 FMA 指令（如 GCC/NVCC 的 `-ffp-contract` / `--fmad`）。

## 5. 附录：定点编码与 LLM 权重分块动态范围实证

### Slide 54 · 附录

![Slide 54：附录](/assets/slides/lecture-084/slide-54.jpg)

- **章节标题页**：附录（Backup），包含定点数编码补充说明以及大语言模型真实权重张量的分块动态范围实证实验。

### Slide 55 · 关于定点数编码的说明

![Slide 55：关于定点数编码的说明](/assets/slides/lecture-084/slide-55.jpg)

- **核心思想**：将二进制小数点固定在某一不变位置（binary point is in a fixed position）。
  - 可将普通整数视为小数点固定在最低有效位（LSB）之后的特例。
- **以 4 位 `SI.FF` 定点编码为例**：
  - 1 位符号位（采用符号-幅值编码）；
  - 1 位整数位；
  - 2 位小数位（即二进制小数点后有 2 比特）。
- **不失一般性，列出全部非负值映射**：

| 4 位二进制编码（`SI.FF`） | 对应十进制数值 |
| :---: | :---: |
| `0000`$_2$ | $0.00_{10}$ |
| `0001`$_2$ | $0.25_{10}$ |
| `0010`$_2$ | $0.50_{10}$ |
| `0011`$_2$ | $0.75_{10}$ |
| `0100`$_2$ | $1.00_{10}$ |
| `0101`$_2$ | $1.25_{10}$ |
| `0110`$_2$ | $1.50_{10}$ |
| `0111`$_2$ | $1.75_{10}$ |

- **在本讲讨论语境下，定点数与“符号-幅值整数”本质等价**：
  - 相邻每对采样点之间的间距完全恒定（均匀采样，uniform sampling）。
  - 任何定点数采样分布都可以用“整数 + 固定缩放因子”完全等价地实现（在上例中缩放因子即为 $0.25$）。

### Slide 56 · 探索真实模型权重幅值分布

![Slide 56：探索真实模型权重幅值分布](/assets/slides/lecture-084/slide-56.jpg)

- **章节标题页**：探索权重幅值（Exploring Weight Magnitudes）。

### Slide 57 · 权重幅值直方图：Layer1.up_proj

![Slide 57：权重幅值直方图：Layer1.up_proj](/assets/slides/lecture-084/slide-57.jpg)

- **张量来源（Tensor source）**：[DeepSeek-R1-Distill-Llama-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B) 中的 `Layer1.up_proj` 权重张量。
- **核心读数**：
  - **动态范围（Dynamic range）**：约 **32** 个 binade（图中非零柱横跨指数 `-34` 至 `-2`）。
  - **注意**：坐标轴为双对数刻度（graph is log-log）——横轴为幅值的 $\log_2$ 指数（从 `-40` 到 `+4`），纵轴为元素频次的 2 的幂次刻度（从 $2^1$ 到 $2^{25}$）。
- **直方图特征**：权重主体高度集中在指数 `-12` 至 `-5` 附近（峰值位于指数 `-7`，元素数达约 $2^{24}$），但向左侧长尾一直拖曳至指数 `-34`，右侧延伸至指数 `-2`，形成横跨约 32 个 2 的幂次区间的全局动态范围。

### Slide 58 · 分块动态范围直方图实验方法与观察

![Slide 58：分块动态范围直方图实验方法与观察](/assets/slides/lecture-084/slide-58.jpg)

- **实验步骤（What was done）**：
  1. 将权重张量划分为大小为 $B$ 的一维连续块（1D blocks of size $B$）。
  2. 分别计算每个块内部的动态范围（dynamic range for each block）。
  3. 将所有块的动态范围分箱统计为直方图。
- **关键观察（Observations）**：
  - **更小的块尺寸会将直方图的“质量中心”向左移动**（Smaller blocks "shift" histogram "mass" to the left）：
    - 减小块大小时，切分出的总块数不断增多。
    - 将一个大块细分为若干子块时，所得子块的动态范围必定小于或等于原父块的动态范围。
  - **处于最大动态范围区间的块数量几乎保持恒定**（Number of blocks for the max dynamic ranges stays fairly constant）：
    - 这一现象表明，极端大动态范围是由极少数大幅值离群点（a few outlier large magnitudes）主导造成的——无论块切分得多小，包含这些离群点的块总数大致固定，而其余绝大多数子块的动态范围则大幅收缩。

### Slide 59 · 不同块大小下的分块动态范围直方图

![Slide 59：不同块大小下的分块动态范围直方图](/assets/slides/lecture-084/slide-59.jpg)

- **六联子图解读**（统一为双对数坐标：横轴 `Dynamic Range` 为 `0` 至 `40`，纵轴 `Frequency` 为对数频次；随着块大小缩小，总块数成倍增加，因此各子图纵轴上限逐步抬高）：
  - **`block size = 4096`**（左上）：块动态范围下限约 `10`，峰值集中在 `13–14`，最大约 `29`，纵轴上限约 $2^{11}$。
  - **`block size = 512`**（中上）：分布明显左移，下限降至约 `6`，峰值降至约 `10`，最大仍约 `28`，纵轴上限升至约 $2^{15}$。
  - **`block size = 128`**（右上）：继续左移，下限约 `4`，峰值约 `8`，最大约 `28`，纵轴上限约 $2^{17}$。
  - **`block size = 64`**（左下）：下限约 `3`，峰值约 `6–7`，最大约 `28`，纵轴上限超 $2^{17}$。
  - **`block size = 32`**（中下，对应 OCP MXFP 块大小）：下限约 `2`，峰值约 `5–6`，最大约 `28`，纵轴上限超 $2^{18}$。
  - **`block size = 16`**（右下，对应 NVFP4 块大小）：质量中心最靠左，下限低至约 `1`，峰值降至约 `4`，而最右端 `26–28` 处的极少数离群块计数仍维持在个位数，纵轴上限达 $2^{20}$。
- **底部注释**：请注意坐标轴均为双对数刻度（log-log），且纵轴量程随块大小减小而不断增大（因为切分后的总块数越来越多）。
