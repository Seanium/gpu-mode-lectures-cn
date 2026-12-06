本讲为 GPU MODE 第 74 讲，由 MIT CSAIL 博士生 Songlin Yang（杨松林，Flash Linear Attention 核心作者）主讲，主题为 *Modern Position Encoding in Transformers: RoPE/YaRN and PaTH*。内容涵盖旋转位置编码（RoPE）的矩阵基础与频域分工、长度外推插值方法（PI、NTK-aware、NTK-by-parts、YaRN）、基于电路复杂度 $\mathsf{TC}^0$ 与 $\mathsf{NC}^1$ 的表达能力分析、通过累积广义 Householder 变换实现状态追踪的 PaTH 注意力及其 FlashAttention 风格分块算法，以及融合遗忘门的 PaTH-FoX 架构与长上下文评测。

---

## 1. 封面与旋转位置编码（RoPE）基础

### Slide 01 · 标题页：Transformer 中的现代位置编码

![Slide 01：Transformer 中的现代位置编码——RoPE/YaRN 与 PaTH](/assets/slides/lecture-074/slide-01.jpg)

- **主标题**：Transformer 中的现代位置编码（Modern Position Encoding in Transformers）
- **副标题**：RoPE/YaRN 与 PaTH（RoPE/Yarn and PaTH）
- **主讲人**：Songlin Yang（杨松林）
- **所属机构**：MIT CSAIL
- **个人主页**：[sustcsonglin.github.io/](https://sustcsonglin.github.io/)

### Slide 02 · 为什么需要位置信息

![Slide 02：为什么需要位置信息](/assets/slides/lecture-074/slide-02.jpg)

不带因果掩码（w/o causal mask）的自注意力机制将输入 Token 视为一个**无序集合**（unordered set）。

- **图示说明**：左侧插画是一只神态安详的灰猫坐在垫子上，右侧插画是一张垫子反过来压在一只受惊的灰猫身上，对应下方图注：
  $$\text{"The cat sat on the mat"} \neq \text{"The mat sat on the cat"}$$
  （“猫坐在垫子上” $\neq$ “垫子压在猫身上”）
- **核心问题**：如果没有位置信息，模型无法区分词序。
- **解决方案**：将位置信息注入 Token 嵌入（token embeddings）中。

### Slide 03 · 绝对位置编码

![Slide 03：绝对位置编码](/assets/slides/lecture-074/slide-03.jpg)

Vaswani 等人（2023，指 *Attention Is All You Need* 的 arXiv 2023 修订版）将正弦/余弦位置编码直接加到输入嵌入上：

$$X_{\text{input}} = \text{Embedding}(X) + \text{PE}$$

对于序列位置 $\text{pos}$ 与特征维度索引 $i$，偶数维与奇数维的位置编码分别定义为：

$$\text{PE}_{(\text{pos}, 2i)} = \sin\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right)$$

$$\text{PE}_{(\text{pos}, 2i+1)} = \cos\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right)$$

### Slide 04 · 旋转位置编码（RoPE）总览

![Slide 04：旋转位置编码（RoPE）总览](/assets/slides/lecture-074/slide-04.jpg)

**图注**：RoPE 总览，引自 Su 等人（2023，RoFormer）。

**图示详解**：
- **下方主框（序列级视角）**：以 6 个词元构成的句子 `Enhanced Transformer with Rotary Position Embedding` 为例，每个词元的 Query / Key 向量按相邻两维划分为 $d/2$ 组特征对，分别对应旋转基频 $\theta_1, \theta_2, \dots, \theta_{d/2-1}, \theta_{d/2}$；中间一列标出各词元的绝对位置索引 $m \in \{1, 2, 3, 4, 5, 6\}$。经过旋转变换后，右侧输出带有位置编码的 Query / Key（图中标注为 Position Encoded Query / Key，颜色渐变代表各位置施加了不同角度的相位旋转）。
- **上方虚线放大框（单个二维子空间视角）**：取出第 1 组二维特征 $(x_1, x_2)$ 及其所在位置 $m$，在二维直角坐标系中将向量 $(x_1, x_2)$ 逆时针旋转角度 $m\theta_1$，得到旋转后的新特征对 $(x'_1, x'_2)$，再放回位置编码后的 Query / Key 对应通道中。

### Slide 05 · 旋转矩阵基础

![Slide 05：旋转矩阵基础](/assets/slides/lecture-074/slide-05.jpg)

理解旋转矩阵对于掌握 RoPE 至关重要：

**二维旋转矩阵**：

$$R(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}$$

**关键代数性质**：
- **幂次性质**（Power property）：$R(\theta)^n = R(n\theta)$
- **逆矩阵**（Inverse）：$R^{-1}(\theta) = R(\theta)^T = R(-\theta)$
- **复合性质**（Composition）：$R(\theta_1) \cdot R(\theta_2) = R(\theta_1 + \theta_2)$

### Slide 06 · 分块对角矩阵形式

![Slide 06：分块对角矩阵形式](/assets/slides/lecture-074/slide-06.jpg)

RoPE 将 $d$ 个通道两两划分为 $d/2$ 对，每对分配不同的旋转频率 $\theta_m = 10000^{-2m/d}$，其中 $m$ 为通道对索引：

$$R(\Theta) = \begin{bmatrix} R(\theta_0) & 0 & 0 & \cdots & 0 \\ 0 & R(\theta_1) & 0 & \cdots & 0 \\ 0 & 0 & R(\theta_2) & \cdots & 0 \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & 0 & \cdots & R(\theta_{\frac{d}{2}-1}) \end{bmatrix}$$

分块对角结构完整保留了旋转矩阵的代数性质：

$$R^m(\Theta) = R(m\Theta)$$

$$R^{-1}(\Theta) = R^\top(\Theta) = R(-\Theta)$$

$$R(\Theta_1) \cdot R(\Theta_2) = R(\Theta_1 + \Theta_2)$$

> 注：原幻灯片第二行中间项排版作 $R^{-T}(\Theta)$，按正交矩阵逆等于转置的数学定义实为 $R^\top(\Theta)$。

### Slide 07 · RoPE 的相对位置不变性

![Slide 07：将 RoPE 应用于 Query 和 Key 的相对位置推导](/assets/slides/lecture-074/slide-07.jpg)

将 RoPE 施加于查询向量（query）和键向量（key），并将 $R^i(\Theta)$ 简记为 $R^i$：

$$q_i^{\text{RoPE}} = R^i q_i, \qquad k_j^{\text{RoPE}} = R^j k_j$$

由此可得注意力对数几率（logit）：

$$\begin{aligned} A_{ij} &\propto \left(q_i^{\text{RoPE}}\right)^\top k_j^{\text{RoPE}} \\ &= q_i^\top (R^i)^\top R^j k_j \\ &= q_i^\top R^{i - j} k_j \qquad \text{（相对位置）} \end{aligned}$$

> **核心结论（Takeaway）**：RoPE 的注意力对数几率仅取决于 Query 与 Key 之间的**相对位置** $i - j$，从而使 RoPE 注意力分数对绝对位置平移保持不变。
>
> 注：严格按矩阵转置规则，$(R^i)^\top R^j = R^{-i} R^j = R^{j-i}$；若将标量内积写为 $(k_j^{\text{RoPE}})^\top q_i^{\text{RoPE}} = k_j^\top (R^j)^\top R^i q_i$，则精确得到 $k_j^\top R^{i-j} q_i$（与后文 Slide 27 的连乘记法完全一致）。

### Slide 08 · RoPE 高频与低频通道的功能分工

![Slide 08：RoPE 高频与低频通道的功能分工](/assets/slides/lecture-074/slide-08.jpg)

本页顶部引用了牛津大学与 Google DeepMind 合作论文的标题页截图：*Round and Round We Go! What makes Rotary Positional Encodings useful?*（作者：Federico Barbero、Alex Vitvitskyi、Christos Perivolaropoulos、Razvan Pascanu、Petar Veličković）。

- **高频通道**（$\theta_m \uparrow$，快速旋转）：
  - 用于捕捉位置模式（positional patterns，例如查找最近的第 $k$ 个词）。
  - 无位置编码（NoPE）无法构造这类位置模式。
- **低频通道**（$\theta_m \downarrow$，缓慢旋转）：
  - 用于捕捉语义模式（semantic patterns）。
  - 旋转对向量内积（dot-product）的影响微乎其微。

**核心洞察**：这种频域分工使 RoPE 能够高效地平衡位置信息与语义信息。

---

## 2. 长度外推与频域插值：PI、NTK 与 YaRN

### Slide 09 · 问题：长度外推失效

![Slide 09：RoPE 的长度外推问题](/assets/slides/lecture-074/slide-09.jpg)

**折线图解读**：横轴为上下文长度（Context length，Token 数量，范围 $0$ 至 $8000$），纵轴为困惑度（Perplexity，范围约 $4.00$ 至 $5.65$），对比三条曲线：
- **RoPE**（蓝色）：在训练长度约 $4096$ 以内，困惑度随上下文增长平滑下降至约 $4.04$；一旦越过约 $4100$ Token，困惑度几乎垂直飙升，在 $4800$ Token 处即突破 $5.6$。
- **Dynamic-PI**（橙色）：超过 $4096$ 后避免崩溃，但困惑度随长度缓慢抬升，在 $8000$ Token 处升至约 $4.28$。
- **Dynamic-YaRN**（绿色）：在整个 $4096\text{–}8000$ 外推区间始终保持最低困惑度，长期维持在 $4.00\text{–}4.18$ 左右。

**底部结论**：当测试序列长度超出训练长度时，RoPE 的困惑度（PPL）会急剧恶化。

### Slide 10 · 位置插值（Position Interpolation）

![Slide 10：位置插值（Chen et al. 2023）](/assets/slides/lecture-074/slide-10.jpg)

位置插值（Position Interpolation，PI，Chen et al. 2023）将旋转位置统一按比例缩放：

$$q_i^{\text{RoPE}} = R^{i/s} q_i, \qquad k_j^{\text{RoPE}} = R^{j/s} k_j$$

其中各符号定义为：
- $L$ = 原始上下文长度（original context length）。
- $L'$ = 新目标上下文长度（new context length）。
- $s = L'/L$ = 缩放因子（scale factor）。

每一个位置 $i$ 都被线性插值压缩到 $i/s$。

### Slide 11 · NTK-aware 插值：理论动机

![Slide 11：NTK-aware 插值的神经正切核理论背景](/assets/slides/lecture-074/slide-11.jpg)

神经正切核（NTK, Neural Tangent Kernel）理论指出，当满足以下两个条件时，深度神经网络很难学习高频信息：
- 输入维度较低（例如，位置索引只是 1 维标量）。
- 对应的嵌入表征缺乏高频分量。

直接套用均匀位置插值会压缩高频通道，削弱模型对精细局部位置的分辨力，因此需要引入频率感知的缩放策略。

### Slide 12 · NTK-aware 插值：高低频边界条件

![Slide 12：NTK-aware 插值的高低频边界条件](/assets/slides/lecture-074/slide-12.jpg)

对于频率缩放因子 $\alpha(m)$，我们需要同时满足两个极端频段的边界要求：
- **高频通道**（$m \approx 0$）：保持原始频率不变，直接外推（extrapolate）：
  $$f(\theta_d, L, L') = \theta_d \qquad \text{（外推）}$$
- **低频通道**（$m \approx d/2$）：采用线性缩放，进行插值（interpolate）：
  $$f(\theta_d, L, L') = \theta_d \cdot \frac{L}{L'} \qquad \text{（插值）}$$

### Slide 13 · NTK-aware 插值：指数平滑拟合

![Slide 13：NTK-aware 插值的指数拟合公式](/assets/slides/lecture-074/slide-13.jpg)

为了在两个端点 $(0, 1)$ 与 $(d/2 - 1, L/L')$ 之间实现平滑过渡，NTK-aware 方法使用指数函数进行拟合：

$$\alpha(m) = s^{2m/(d-2)}, \qquad s = \frac{L'}{L}$$

> 注：这里 $\alpha(m)$ 表示施加在频率分母上（或等价于基数缩放后）的波长缩放因子，即缩放后的频率为 $\theta_m / \alpha(m)$：当 $m = 0$ 时 $\alpha(0) = 1$（保持原频率，比例为 $1$），当 $m = d/2 - 1$ 时 $\alpha(d/2 - 1) = s = L'/L$（频率乘以 $1/s = L/L'$，退化为线性位置插值）。

### Slide 14 · 高频插值损害短距精度

![Slide 14：高频插值损害短距精度](/assets/slides/lecture-074/slide-14.jpg)

- 高频分量编码**细粒度的局部顺序**（如 $n$-gram、局部句法结构）。
- 对高频进行缩放会扭曲这些分量 $\Rightarrow$ 损害短距离位置精度。
- 保持高频分量不变 $\Rightarrow$ 保留模型的局部位置分辨能力。

### Slide 15 · 低频外推引发分布外（OOD）问题

![Slide 15：低频外推导致 OOD 问题的余弦曲线示意](/assets/slides/lecture-074/slide-15.jpg)

**图示解读**：横轴为位置 $m$，纵轴为单通道余弦值 $\cos(m\theta_d) \in [-1, 1]$，横轴标出训练最大位置 $(L - 1)$ 与该通道的波长 $\lambda_d = 2\pi / \theta_d$。曲线按训练期是否见过划分为三段：
- **蓝色实线**（`seen during training`，训练期见过）：位置区间 $[0, L-1]$，模型在训练阶段完整经历过这一段的角度与余弦值分布。
- **红色虚线**（`unseen angle & cos value`，未见过的角度与余弦值）：紧接 $(L-1)$ 之后的低频外推区段，一旦某低频维度的波长大于训练长度，外推位置会进入模型训练期从未见过的相位角度乃至全新的余弦取值区间，触发严重的分布外（OOD）失真。
- **蓝色点线**（`unseen angle`，未见过的角度）：继续延伸至一个完整周期 $\lambda_d$ 的剩余区间，即便余弦数值本身曾出现过，对应的旋转角度组合仍是训练期未见的。

### Slide 16 · NTK-by-parts 分段插值

![Slide 16：NTK-by-parts 分段插值公式](/assets/slides/lecture-074/slide-16.jpg)

定义训练长度与第 $d$ 维波长之比 $r(d) = \frac{L}{\lambda_d}$（即该通道在训练长度内完成的旋转圈数），并构造斜坡函数（ramp function）：

$$\gamma(r) = \begin{cases} 0, & r < \alpha, \\ 1, & r > \beta, \\ \dfrac{r - \alpha}{\beta - \alpha}, & \text{其他情况（otherwise）}. \end{cases}$$

由此得到 NTK-by-parts 的频率插值公式：

$$h(\theta_d) = \bigl(1 - \gamma(r(d))\bigr)\frac{\theta_d}{s} + \gamma(r(d))\theta_d$$

三个频段的行为清晰分明：
- $r(d) < \alpha$（极低频，训练期旋转不足 $\alpha$ 圈）：完全线性插值（与 PI 相同）。
- $r(d) > \beta$（高频，训练期已充分旋转超过 $\beta$ 圈）：保持频率不变（直接外推）。
- $\alpha \leqslant r(d) \leqslant \beta$（中频过渡带）：在插值与原频率之间做线性平滑过渡。

### Slide 17 · YaRN：NTK-by-parts 与温度缩放的结合

![Slide 17：YaRN（Peng et al. 2023）](/assets/slides/lecture-074/slide-17.jpg)

YaRN（Peng et al. 2023）将 NTK-by-parts 与注意力温度缩放因子 $t$ 相结合：

$$\sqrt{1/t} = 0.1\ln(s) + 1, \qquad s = L'/L$$

其中 $L'$ 为目标长度，$L$ 为训练长度。加入温度缩放后的注意力权重计算公式为：

$$A = \text{softmax}\!\left(\frac{QK^\top}{t\sqrt{d}}\right)$$

关于熵不变注意力（entropy-invariant attention）的更多深入讨论，参见苏剑林博客：[https://spaces.ac.cn/archives/8823](https://spaces.ac.cn/archives/8823)。

---

## 3. RoPE 的表达能力瓶颈与电路复杂度分析

### Slide 18 · 过渡页：RoPE Transformer 的根本表达局限

![Slide 18：除长度外推外，RoPE Transformer 还存在根本的表达能力局限](/assets/slides/lecture-074/slide-18.jpg)

> 除了长度外推问题之外，基于 RoPE 的 Transformer 还存在一个根本性的表达能力局限（fundamental expressivity limitation）。

### Slide 19 · 电路复杂度层级：$\mathsf{TC}^0$ 与 $\mathsf{NC}^1$

![Slide 19：电路复杂度层级图示与 RoPE 的复杂度上界](/assets/slides/lecture-074/slide-19.jpg)

**图注**：图示引自 Merrill、Petty 与 Sabharwal（2025，*The Illusion of State in State-Space Models*）。

**图示详解**：一个嵌套维恩图直观展示了两类电路复杂度与代表性模型/问题的归属关系：
- **内层紫色椭圆**（$\mathsf{TC}^0$）：包含标准 **Transformers** 与常见状态空间模型 **SSMs**。
- **外层粉色椭圆**（$\mathsf{NC}^1$）：位于 $\mathsf{TC}^0$ 之外、属于 $\mathsf{NC}^1$ 的典型状态追踪与推理任务包括五元置换群 **$S_5$**、国际象棋状态推演（**Chess**）、代码执行追踪（**Code**）以及实体状态追踪（**Entities**）。

**幻灯片要点**：
- 带 RoPE 的 Transformer 其计算能力落入 $\mathsf{TC}^0$ 复杂度类之内（Chen et al. 2024）。
- 因此无法在固定层数下求解代码追踪、实体追踪等复杂状态追踪任务。

### Slide 20 · $\mathsf{TC}^0$ 复杂度类概览

![Slide 20：TC0 复杂度类概览](/assets/slides/lecture-074/slide-20.jpg)

- **电路结构**（Circuits）：常数深度（constant depth）、多项式规模（polynomial size）。
- **逻辑门**（Gates）：无界扇入（unbounded fan-in）的 AND / OR / NOT 门，加上**阈值门**（threshold gates）。
  - 阈值门的定义：当 $\sum x_i \geqslant t$ 时输出 $1$（否则输出 $0$）。
- **直觉理解**（Intuition）：即使是浅层电路，只要拥有阈值门，也能够完成计数（counting）操作。
- **典型问题**（Examples）：加法、大小比较、前缀和（prefix sums）、奇偶校验（parity）、整数乘法与除法。

### Slide 21 · $\mathsf{NC}^1$ 复杂度类概览

![Slide 21：NC1 复杂度类概览](/assets/slides/lecture-074/slide-21.jpg)

- **电路结构**（Circuits）：对数深度 $O(\log n)$、多项式规模（polynomial size）。
- **逻辑门**（Gates）：有界扇入（bounded fan-in）的 AND / OR / NOT 门。
- **直觉理解**（Intuition）：刻画了并行分治（parallel divide-and-conquer）与公式求值（formula evaluation）类计算。
- **典型问题**（Examples）：布尔公式求值（Boolean formula evaluation）、置换复合（permutation composition）。

### Slide 22 · 最小 $\mathsf{NC}^1$-完全问题：五元置换复合

![Slide 22：最小 NC1-完全问题——五元置换群 S5 的置换复合](/assets/slides/lecture-074/slide-22.jpg)

- 考虑五个元素组成的集合 $\{1, 2, 3, 4, 5\}$。
- 一个**置换**（permutation）是对这五个元素的重新排列。
- **对换/交换**（Swaps / transpositions）是构成置换的基本积木：任意置换都可以写成一系列交换操作的复合。
- **问题定义**：给定一串交换操作序列 $s_1, s_2, \dots, s_m$（每次交换这五个元素中的任意两个），计算最终得到的置换结果。
- 这正是对称群 $S_5$ 中的**置换复合**（permutation composition）问题。

### Slide 23 · 为什么 RoPE 会失效（直觉分析）

![Slide 23：为什么 RoPE 在非交换任务上失效](/assets/slides/lecture-074/slide-23.jpg)

幻灯片采用左右双栏对照揭示矛盾根源：

**左栏 · 任务需求（Task Requirements）**：
- **数据依赖的操作**（Data-dependent operations）：不同输入对应不同变换，例如 $\text{swap}(A, B) \neq \text{swap}(C, D)$。
- **非交换行为**（Non-commutative behavior）：操作顺序改变会导致结果不同：
  - $\text{swap}(A, B) \to \text{swap}(B, C) \implies A$ 最终落在 $C$ 处；
  - $\text{swap}(B, C) \to \text{swap}(A, B) \implies A$ 最终落在 $B$ 处。

**右栏 · RoPE 局限（RoPE Limitations）**：
- **仅依赖位置的旋转**（Position-only rotations）：旋转矩阵与 Token 内容完全无关。
- **可交换的角度加法**（Commutative angles）：旋转角满足交换律 $\theta_m + \theta_n = \theta_n + \theta_m$。

**底部总结 · 根本局限（Fundamental Limitation）**：
RoPE 的可交换、分块对角结构决定了其本质上处于 **$\mathsf{TC}^0$ 复杂度** $\implies$ **无法处理非交换任务**（Cannot handle non-commutative tasks）。

---

## 4. Householder 反射变换与 PaTH 注意力机制

### Slide 24 · 反射变换 $\Rightarrow$ 元素交换

![Slide 24：Householder 反射实现基向量交换](/assets/slides/lecture-074/slide-24.jpg)

**左栏 · 直觉与数学**：
- **直觉**（Intuition）：Householder 变换 = 反射（镜像，mirror）。沿恰当的对称轴做反射 $\implies$ 交换两个基向量 $e_i$ 与 $e_j$。
- **数学表达**（Math）：
  $$v = e_j - e_i, \qquad H = I - 2\frac{vv^\top}{v^\top v}$$

**右栏 · 几何图示**：
在由 $x$ 轴与 $y$ 轴张成的二维平面中，基向量 $e_i$ 位于 $x$ 轴正半轴，基向量 $e_j$ 位于 $y$ 轴正半轴；蓝色虚线（直线 $y = x$）标为 **Mirror**（镜面，即与法向量 $v = e_j - e_i$ 正交的超平面）。一条绿色双向弧线跨越镜面连接 $e_i$ 与 $e_j$，直观展示一次 Householder 反射即可精确互换 $e_i$ 与 $e_j$。

### Slide 25 · 累积反射 $\Rightarrow$ 交换的复合

![Slide 25：累积 Householder 反射等价于交换操作的复合](/assets/slides/lecture-074/slide-25.jpg)

- 单次反射 $\implies$ 交换两个坐标轴。
- 一连串反射序列 $\implies$ 复合多次交换操作。
- 累积效果：在基向量上构成任意**置换**（permutations）。
- 代数等价性：Householder 矩阵的连乘积 = 交换操作的连乘积（置换复合）。

**底部图示**：三个节点 $e_1, e_2, e_3$ 排成一行，绿色双向弧连接 $e_1 \leftrightarrow e_2$，红色双向弧连接 $e_2 \leftrightarrow e_3$，下方标注：`two reflections` $\Rightarrow$ `composed permutation`（两次反射 $\Rightarrow$ 复合置换）。

### Slide 26 · 广义 Householder 变换

![Slide 26：广义 Householder 变换及参数 beta 的几何含义](/assets/slides/lecture-074/slide-26.jpg)

广义 Householder 变换定义为：

$$H_t = I - \beta_t \hat{k}_t \hat{k}_t^\top \qquad \text{（其中 } \hat{k}_t = k_t / \|k_t\| \text{）}$$

通过连续可学习的标量门控 $\beta_t$，单个变换矩阵可统一表达三种几何动作：
- $\beta_t = 0$：恒等变换（identity，什么都不做）。
- $\beta_t = 1$：投影到 $\text{span}(\hat{k}_t)$ 上（projection onto $\text{span}(\hat{k}_t)$）。
- $\beta_t = 2$：关于 $\hat{k}_t$ 所张成直线的反射（reflection across the line spanned by $\hat{k}_t$）。

**底部几何图示**：从原点出发的黑色向量 $x$ 对应 $\beta = 0$（原向量不动）；蓝色虚线表示方向 $\hat{k}_t$；橙色短向量标为 $\beta = 1$ 与 $\text{proj}_{\hat{k}_t}(x)$；跨越蓝色虚线对称翻转到另一侧的绿色向量 $x'$ 标为 $\beta = 2$。

> 注：按严格的线性代数定义，算子 $H_t = I - \beta_t \hat{k}_t \hat{k}_t^\top$ 以 $\hat{k}_t$ 为法向量，因此 $\beta_t = 1$ 实为向 $\hat{k}_t$ 的正交补超平面 $\hat{k}_t^\perp$ 做投影，$\beta_t = 2$ 为关于超平面 $\hat{k}_t^\perp$ 做镜像反射（在二维平面中，$\hat{k}_t^\perp$ 是一条与 $\hat{k}_t$ 垂直的直线）；幻灯片此处以蓝色虚线做几何直觉示意。

### Slide 27 · RoPE 与 PaTH 的形式化对比

![Slide 27：RoPE 与 PaTH 注意力公式的直接对比](/assets/slides/lecture-074/slide-27.jpg)

将 RoPE 改写为步进矩阵连乘形式后，RoPE 与 PaTH 的结构对称性一目了然：

$$A_{ij} \propto \exp\!\left(\mathbf{k}_j^\top \left[\prod_{m=j+1}^{i} R(\Theta)\right] \mathbf{q}_i\right) \qquad \text{(RoPE)}$$

$$A_{ij} \propto \exp\!\left(\mathbf{k}_j^\top \left[\prod_{m=j+1}^{i} H_m\right] \mathbf{q}_i\right) \qquad \text{(PaTH)}$$

核心差异与理论结论：
- **RoPE**：采用与数据无关的固定**旋转矩阵** $R(\Theta)$（幻灯片以蓝色高亮）。
- **PaTH**：采用依赖输入数据的**广义 Householder 矩阵** $H_m$（幻灯片以红色高亮）。
- **复杂度定理**：在 $\mathsf{AC}^0$ 归约下，PaTH 是 **$\mathsf{NC}^1$-完全**的（Yang et al. 2025）。

---

## 5. PaTH 的状态追踪验证、蒸馏转换与持续预训练

### Slide 28 · 合成任务：多查询五元交换（Multiquery Swap-5）

![Slide 28：合成任务 Multiquery Swap-5 示意图](/assets/slides/lecture-074/slide-28.jpg)

**图示流程详解**：
1. **初始状态（`state`）**：5 个位置依次存放元素 `0, 1, 2, 3, 4`。
2. **第 1 步操作**（蓝框 `s_1: swap(0, 1)`）：用红色双向弧交换位置 0 与位置 1 的元素，状态更新为 `1, 0, 2, 3, 4`。此时元素 `4`（绿圈高亮）触发查询（红框 `q_1: where is element 4?`，元素 4 在哪？），对应标准答案（绿框 `a_1: position 4`，在位置 4）。
3. **第 2 步操作**（蓝框 `s_2: swap(1, 3)`）：用红色双向弧交换位置 1（当前为 `0`）与位置 3（当前为 `3`）的元素，状态更新为 `1, 3, 2, 0, 4`。随后触发查询（红框 `q_2: where is element m?`，元素 $m$ 在哪？），模型需输出对应位置（绿框 `a_2: position ...`）。

### Slide 29 · Multiquery Swap-5 实验结果

![Slide 29：Multiquery Swap-5 验证准确率曲线（RoPE vs PaTH）](/assets/slides/lecture-074/slide-29.jpg)

模型基于如下交错序列进行语言模型自回归训练（LM auto-regressive training）：

$$s_1, q_1, a_1, s_2, q_2, a_2, \dots, s_m, q_m, a_m$$

**结果折线图解读**：横轴为训练轮数（Epoch，从 1 到 15），纵轴为验证集准确率（Validation Accuracy，20% 至 100%）：
- **PaTH**（红色方形曲线）：第 1 轮从约 23% 起步，第 2 轮跃升至约 80%，第 3 轮达约 98%，第 4 轮起稳定锁死在 **100%** 准确率直至第 15 轮。
- **RoPE**（蓝色圆形曲线）：从第 1 轮到第 15 轮始终停滞在约 23%–27% 区间（仅略高于五选一随机猜测的 20%），完全无法学会长程非交换状态追踪。

### Slide 30 · 实证结果：触发器语言建模（FFLM）

![Slide 30：触发器语言建模（FFLM）错误率对比](/assets/slides/lecture-074/slide-30.jpg)

**左栏 · 任务说明（The Task）**：
Flip-Flop Language Modeling（FFLM）是一项用于诊断序列推理能力的任务。模型依次读取一系列操作指令（`write`、`read`、`ignore`），并在每次遇到 `read` 词元时，必须准确回忆出最近一次 `write` 写入的比特值。

**右栏 · FFLM 错误率对比表（Error Rate (%) on FFLM）**：

| 方法（Method） | 分布内（ID） | 分布外 · 稀疏（OOD Sparse） | 分布外 · 稠密（OOD Dense） |
| :--- | :---: | :---: | :---: |
| RoPE | 6.9% | 40.3% | 0.01% |
| SBA | 9.6% | 38.9% | 0% |
| FoX | 8.3% | 36.3% | 0% |
| **PaTH** | **0%** | **0.0001%** | **0%** |

*表注：所有模型均为 1 层、2 头、64 维（1-layer, 2-head, 64-dim models）。*

**底部强调结论**：作者在论文中从理论上证明了 PaTH 能够可证明地求解（provably solves）FFLM 任务。

### Slide 31 · 实证结果：$A_5$ 词问题（Word Problem）

![Slide 31：A5 词问题求解所需最小层数对比](/assets/slides/lecture-074/slide-31.jpg)

**左栏 · 任务说明（The Task）**：
$A_5$（五元交错群）词问题是一个检验代数推理能力的 $\mathsf{NC}^1$-难（$\mathsf{NC}^1$-hard）问题。模型必须判定一串群元素运算序列（例如 $g_1 \cdot g_2 \cdot g_1^{-1}$）的最终乘积是否等于单位元（identity）。

**右栏 · 求解所需最小层数折线图（Minimum Layers to Solve）**：
横轴为序列长度（Sequence Length：5、10、15、20），纵轴为求解该长度任务所需的最小网络层数（Min. # of Layers：1、2、3、4），对比四种方法：RoPE（红菱形）、PaTH（橙方形）、FoX（蓝圆形）、Stick-Breaking（绿三角形）：
- **RoPE、FoX 与 Stick-Breaking**（三条曲线完全重合）：所需最小层数随序列长度线性增长——长度 5 需 1 层，长度 10 需 2 层，长度 15 需 3 层，长度 20 需 4 层。
- **PaTH**（橙色曲线）：长度 5 需 1 层，长度 10 需 2 层，此后在长度 15 与长度 20 上**始终稳定保持在 2 层**即可完全求解，印证了其常数深度解决 $\mathsf{NC}^1$-难状态追踪的能力。

### Slide 32 · 从 RoPE 低成本转换为 PaTH

![Slide 32：从 RoPE 预训练权重低成本转换为 PaTH](/assets/slides/lecture-074/slide-32.jpg)

由于 PaTH 的表达能力严格强于 RoPE，可以将已有的 RoPE 预训练检查点（pretrained checkpoints）低成本转换为 PaTH 架构，转换分两阶段进行：
- **阶段 1（Stage 1）**：逐层对齐输出向量的 $L_2$ 距离（align per layer output $l_2$ distance）。
- **阶段 2（Stage 2）**：最小化输出对数几率（logit）的 KL 散度，即知识蒸馏（Knowledge Distillation）。

### Slide 33 · RoPE 到 PaTH 蒸馏转换结果

![Slide 33：Qwen2.5-7B-Instruct 蒸馏转换为 PaTH 的评测结果](/assets/slides/lecture-074/slide-33.jpg)

训练预算：阶段 1 使用 100M Token，阶段 2 使用 3B Token。教师模型与蒸馏后 PaTH 学生模型评测结果如下（每行较优值以粗体标出）：

| 评测任务（Task） | 教师模型（Qwen2.5-7B-Instruct） | 学生模型（Distilled PaTH） |
| :--- | :---: | :---: |
| MMLU | **74.21** | 73.28 |
| Hellaswag | **85.20** | 84.83 |
| Winogrande | **71.51** | 68.90 |
| GPQA_Diamond | 33.33 | **34.34** |
| TheoremQA | 18.12 | **21.88** |
| GSM-8K | 80.29 | **80.67** |
| MATH | **69.10** | 65.38 |
| HumanEval | **82.32** | 77.44 |
| MBPP | 74.71 | **75.10** |

**底部说明**：初步实验结果，敬请期待后续更新（Preliminary results. Stay tuned.）。仅用 3.1B Token 蒸馏，PaTH 在 GPQA_Diamond、TheoremQA、GSM-8K 与 MBPP 上已反超原 RoPE 教师模型。

### Slide 34 · 持续预训练结果：实验 1（混合领域 12B Token）

![Slide 34：持续预训练实验 1——混合领域 CPT（12B Token）](/assets/slides/lecture-074/slide-34.jpg)

**实验 1**：混合领域持续预训练（Mixed domain CPT，12B tokens）
- **数据配比**：代码占 33%（python-edu），数学占 33%（MegaMath MathWebPro），通用文本占 33%（DCLM）。

| 模型（Model） | GSM8K | HumanEval | MBPP+ |
| :--- | :---: | :---: | :---: |
| **PaTH** | **20.09** | **25.60** | **51.32** |
| RoPE | 19.86 | 23.10 | 47.09 |
| FoX | 15.54 | 21.30 | 48.15 |
| SmolLM-2-1.7B (pre-decay) | 8.60 | 16.40 | 38.62 |

**底部说明**：初步实验结果，敬请期待后续更新（Preliminary results. Stay tuned.）。

### Slide 35 · 持续预训练结果：实验 2（纯数学领域 50B Token）

![Slide 35：持续预训练实验 2——纯数学领域 CPT（50B Token）](/assets/slides/lecture-074/slide-35.jpg)

**实验 2**：聚焦数学领域的持续预训练（Math-focused CPT，50B tokens）
- **数据配比**：数学数据占 100%（MegaMath MathWebProMax）。

| 模型（Model） | GSM8K |
| :--- | :---: |
| **PaTH** | **31.46** |
| RoPE | 29.57 |
| SmolLM-2-1.7B (pre-decay) | 8.60 |

**底部说明**：初步实验结果，敬请期待后续更新（Preliminary results. Stay tuned.）。

---

## 6. PaTH 的 FlashAttention 风格分块算法与高效推理

### Slide 36 · 计算挑战：累积矩阵连乘的复杂度瓶颈

![Slide 36：PaTH 累积 Householder 矩阵乘积的计算挑战](/assets/slides/lecture-074/slide-36.jpg)

在 PaTH 中，任意一对查询-键 $(i, j)$ 的注意力得分取决于一段矩阵的累积连乘积：

$$\text{score}(i, j) \propto k_j^\top \left(\prod_{s=j+1}^{i} H_s\right) q_i$$

$$H_t = I - \beta_t w_t w_t^\top$$

其中 $\beta_t \in (0, 2)$，$w_t$ 为经过 $L_2$ 归一化的单位向量。若直接按定义逐对计算这些矩阵连乘，其计算与显存开销在工程上将完全不可行（computationally intractable）。

### Slide 37 · 解决方案：基于分块分解的 FlashAttention 风格算法

![Slide 37：PaTH 注意力分数的三段式分块分解与 WY 表示](/assets/slides/lecture-074/slide-37.jpg)

将序列划分为定长分块（blocks），把任意跨块查询-键对 $(i, j)$ 的注意力得分分解为三段（幻灯片以橙、蓝、绿三色底纹对应标出）：

$$\text{score}(i, j) \propto \underbrace{k_j^\top \prod_{s=j+1}^{\text{end}(B_j)} H_s}_{\text{键侧块内变换（橙）}} \cdot \underbrace{\prod_{m=\text{block}(j)+1}^{\text{block}(i)-1} P_{[m]}}_{\text{块间转移变换（蓝）}} \cdot \underbrace{\left(\prod_{s=\text{start}(B_i)}^{i} H_s\right) q_i}_{\text{查询侧块内变换（绿）}}$$

利用紧凑 WY 表示（Compact WY Representation），三段变换均可写成高吞吐的矩阵乘法（GEMM）形式：
- **键侧变换**（Key-side Transform，橙色）：在 Key 所属分块内完成前向累积变换：
  $$\overrightarrow{K}_{[j]} = K_{[j]} - \left(T_{[j]}^{-1}\,\text{strictLower}\!\left(K_{[j]} W_{[j]}^\top\right)\right)^\top W_{[j]}$$
- **块间变换**（Inter-Block Transform，蓝色）：将一整块 $m$ 内的所有 Householder 矩阵合并为单个块级转移矩阵：
  $$P_{[m]} = I - W_{[m]}^\top T_{[m]}^{-1} W_{[m]}$$
- **查询侧变换**（Query-side Transform，绿色）：在 Query 所属分块内完成后向累积变换：
  $$\overleftarrow{Q}_{[i]} = Q_{[i]} - \text{lower}\!\left(Q_{[i]} W_{[i]}^\top\right) \cdot T_{[i]}^{-1} W_{[i]}$$

其中每个分块的三角求逆矩阵定义为：

$$T_{[j]}^{-1} = \left(I + \text{strictLower}\!\left(W_{[j]} W_{[j]}^\top\right)\right)^{-1}$$

### Slide 38 · FlashAttention 风格分块执行流程

![Slide 38：PaTH 的 FlashAttention 风格前向分块扫描伪代码](/assets/slides/lecture-074/slide-38.jpg)

本页以算法框完整展示了 PaTH 跨块注意力的片上 SRAM 执行流程（其中与标准 FlashAttention 的三处核心差异在原图中以粉色高亮标出）：

1. 将经过块内变换的查询块 $\overleftarrow{\mathbf{Q}}_{[i]}$ 加载到 SRAM 中。
2. 对键值块执行**从右到左的逆序扫描**（粉色高亮）：`j = i - 1, ..., 0`（right-to-left scan）：
   - 从 HBM 加载键块 $\overrightarrow{\mathbf{K}}_{[j]}$、值块 $\mathbf{V}_{[j]}$ 以及块间转移矩阵 $\mathbf{P}_{[j]}$（粉色高亮）到 SRAM 中。
   - 计算当前分块对的注意力对数几率：$\widetilde{\mathbf{A}}_{[i],[j]} = \overleftarrow{\mathbf{Q}}_{[i]} \overrightarrow{\mathbf{K}}_{[j]}^\top$。
   - 按照标准 FlashAttention 的方式更新在线 Softmax（online softmax）统计量并累加输出。
   - **递推更新查询块**（粉色高亮）：
     $$\overleftarrow{\mathbf{Q}}_{[i]} \leftarrow \overleftarrow{\mathbf{Q}}_{[i]} \mathbf{P}_{[j]}^\top$$
3. 扫描结束后，按照标准 FlashAttention 的方式对累加输出做归一化并写回 HBM。

> 算法关键点：正因为采用了从 $i-1$ 到 $0$ 的逆序遍历，每处理完一个键块 $j$，只需用 $\mathbf{P}_{[j]}^\top$ 右乘一次片上驻留的 $\overleftarrow{\mathbf{Q}}_{[i]}$，即可把跨块连乘状态无缝传递到更靠左的键块 $j-1$，避免任何 $O(N^2)$ 级别的矩阵乘积物化。

### Slide 39 · PaTH 的高效自回归推理

![Slide 39：PaTH 在推理阶段的原位键更新与解码器兼容性](/assets/slides/lecture-074/slide-39.jpg)

- **原位键更新**（In-place key update）：在当前时间步 $t$，使用本步的 Householder 转移矩阵对 KV Cache 中所有历史键向量做一次原位秩-1 更新：
  $$\mathbf{k}_i^{(t)} \leftarrow \left(\mathbf{I} - \beta_t \mathbf{w}_t \mathbf{w}_t^\top\right)\mathbf{k}_i^{(t-1)} \qquad \text{for } i < t$$
  其中初始值为 $\mathbf{k}_i^{(i)} = \mathbf{k}_i$。这一步只需一次向量内积与一次外积减法，完全消除了缓存或重复计算 Householder 连乘积的需求。
- **解码器兼容性**（Decoder compatibility）：更新后的 KV Cache 直接产生标准的 Softmax 解码形式，能够与 **FlashDecoding**、**PagedAttention** 等主流推理引擎优化无缝兼容。

---

## 7. PaTH-FoX 融合架构与长上下文评测

### Slide 40 · 遗忘 Transformer（Forgetting Transformer, FoX）

![Slide 40：遗忘 Transformer（FoX）机制](/assets/slides/lecture-074/slide-40.jpg)

遗忘 Transformer（Forgetting Transformer，FoX）引入一个**依赖数据的遗忘门**（data-dependent forget gate）$f_s$，以加性偏置（在指数外表现为连乘衰减系数）的方式调制注意力对数几率：

$$A_{ij} \propto \left(\prod_{s=j+1}^{i} f_s\right) \exp\!\left(k_j^\top q_i\right)$$

这种机制使模型能够主动**遗忘陈旧记忆**（forget stale memory），并显著提升**长度泛化能力**（length generalization）。

### Slide 41 · PaTH-FoX 统一注意力机制

![Slide 41：融合状态追踪与遗忘门的 PaTH-FoX 注意力机制](/assets/slides/lecture-074/slide-41.jpg)

PaTH 的状态追踪能力与 FoX 的遗忘门可以自然融合成一个统一的注意力机制：

$$A_{ij} \propto \left(\prod_{s=j+1}^{i} f_s\right) \exp\!\left(k_j^\top \left(\prod_{s=j+1}^{i} H_s\right) q_i\right)$$

这种混合机制兼顾**高表达能力**（expressive）与**强鲁棒性**（robust），能够泛化到远超训练长度的上下文序列。

### Slide 42 · RNN 视角下的 PaTH-FoX 谱系定位

![Slide 42：从 RNN 家族演进视角理解 PaTH-FoX](/assets/slides/lecture-074/slide-42.jpg)

**与 RNN 家族的类比对应（Analogy to RNN Families）**：
- **NoPE**：带 Softmax 的线性注意力（Linear attention with softmax）。
- **FoX**：带 Softmax 的类 Mamba-2 模型（Mamba2-like model with softmax）。
- **PaTH**：带 Softmax 的 DeltaNet（DeltaNet with softmax）。
- **PaTH-FoX**：带 Softmax 的 Gated DeltaNet（Gated DeltaNet with softmax）。

**集两家之所长（Combining the Best of Both Worlds）**：
- **Softmax**：提供精准的长距离信息检索能力。
- **类 Householder 转移**（Householder-like transition）：支持硬件友好的并行状态追踪。
- **遗忘门**（Forget gate）：选择性衰减陈旧记忆，增强长度外推表现。

### Slide 43 · 760M 模型从头预训练实验设置

![Slide 43：760M 模型实验设置](/assets/slides/lecture-074/slide-43.jpg)

- **模型规格**：760M 参数规模，24 层，隐藏层维度 1536，单头维度（head dim）64。
- **训练语料**：50B FineWeb-Edu Token。
- **对比公平性**：所有对比模型均在完全一致的实验配置下从头重新训练（re-trained from scratch）。

### Slide 44 · 常识推理与语言建模评测结果

![Slide 44：760M 模型常识推理与语言建模评测表](/assets/slides/lecture-074/slide-44.jpg)

评测结果汇总如下（**粗体**表示最优，<u>下划线</u>表示次优；LM 指标为 WikiText 与 LAMBADA 困惑度，越低越好；其余均为零样本准确率，越高越好）：

| 模型（Model） | Wiki. ppl $\downarrow$ | LMB. ppl $\downarrow$ | LMB. acc $\uparrow$ | PIQA acc $\uparrow$ | Hella. $\text{acc}_n$ $\uparrow$ | Wino. acc $\uparrow$ | ARC-e acc $\uparrow$ | ARC-c $\text{acc}_n$ $\uparrow$ | 平均（Avg.） $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RoPE | 19.01 | 19.77 | 40.4 | 70.2 | 50.3 | 54.9 | 67.2 | 33.3 | 52.7 |
| FoX | 18.33 | 18.28 | 41.7 | **70.8** | 50.9 | **57.1** | 65.7 | 32.6 | 53.1 |
| PaTH | <u>18.03</u> | <u>16.79</u> | <u>44.0</u> | 70.5 | <u>51.5</u> | 56.0 | **68.9** | **34.4** | **54.2** |
| PaTH-FoX | **17.35** | **16.23** | **44.1** | **70.8** | **52.2** | **57.1** | <u>67.3</u> | <u>33.9</u> | **54.2** |

*表注：最优值加粗，次优值加下划线。LM 指标为 Wiki 与 LAMBADA 困惑度，其余任务为零样本准确率（zero-shot accuracy）。*

### Slide 45 · 长度外推评测（1K 至 64K）

![Slide 45：CodeParrot、PG19 与 Narrative QA 长度外推困惑度曲线](/assets/slides/lecture-074/slide-45.jpg)

**三联折线图解读**：横轴为词元位置索引（Token position indices，1K 至 64K），纵轴为困惑度（Perplexity），对比 FoX（蓝色实线）、PaTH-FoX（橙色虚线）、PaTH（绿色点划线）与 RoPE（红色点线）：
- **CodeParrot**（代码，纵轴 5–20）：RoPE 在超过 4K 训练长度后立刻垂直冲顶失效；PaTH 在 1K–35K 保持极低困惑度（约 7–9），但在 43K 之后明显上扬并在约 55K 突破 20；FoX 全程稳定在 10 左右；**PaTH-FoX** 从 1K 到 64K 全程平稳贴底（约 7–8），显著领先所有基线。
- **PG19**（书籍，纵轴 10–30）：RoPE 同样在 4K 后迅速崩溃；FoX 维持在约 18–19，PaTH 略微随长度爬升至约 19–20；**PaTH-FoX** 全程稳定在约 15–16 最低水平。
- **Narrative QA**（长文问答，纵轴 10–30）：RoPE 迅速失效；FoX 维持在 21–23；PaTH 在 18–22 间温和上升；**PaTH-FoX** 全程维持在约 18–19 最低水平。

**幻灯片要点**：
- 评测覆盖三个领域：**PG-19**（书籍）、**CodeParrot**（代码）与 **NarrativeQA**（问答）。
- **PaTH-FoX** 全程保持最低困惑度，在高度依赖状态追踪的代码领域优势尤为显著。
- 充分凸显了**数据依赖位置编码**与**遗忘机制**在长上下文泛化中的协同价值。

### Slide 46 · 长上下文综合基准与 RULER 任务分解

![Slide 46：长上下文基准测试总表与 RULER 五项子任务性能分解](/assets/slides/lecture-074/slide-46.jpg)

**上半部分 · 长上下文基准汇总表**（训练长度为 4096 的 760M 模型在四大长上下文评测集上的平均得分，每列最优值加粗）：

| 模型（Model） | RULER 4K | RULER 8K | RULER 16K | BABILONG 0K | BABILONG 4K | BABILONG 8K | BABILONG 16K | PhoneBook 2K | PhoneBook 4K | PhoneBook 8K | LongBench-E 4K | LongBench-E 8K | LongBench-E 16K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| RoPE | 35.7 | 1.3 | 0.0 | 33.0 | 13.8 | 0.0 | 0.0 | 32.3 | 15.6 | 0.0 | 18.7 | 3.7 | 2.0 |
| FoX | 41.6 | 29.5 | 4.9 | 23.8 | 20.2 | 8.2 | 4.4 | 62.5 | 38.5 | 17.7 | 23.4 | 16.9 | 11.7 |
| PaTH | **44.6** | **34.8** | 18.7 | **33.8** | 24.6 | 16.8 | **11.6** | 55.2 | 20.8 | 0.0 | **27.2** | **22.5** | 14.4 |
| PaTH-FoX | 42.3 | 34.0 | **22.6** | 28.6 | **25.6** | **19.2** | 10.0 | **89.6** | **93.8** | **66.6** | 23.4 | 21.8 | **16.1** |

*表注：训练长度 4096 的 760M 模型在长上下文任务上的平均得分汇总。*

**下半部分 · RULER 子任务性能分解图**（`Task performance decomposition on RULER`）：
五幅子图分别展示不同序列长度（2k、4k、6k、8k，其中 Question Answering 为 4k、6k、8k）下 PaTH-FoX（蓝圆实线）、FoX（橙方虚线）、RoPE（绿三角实线）与 PaTH（红菱虚线）的准确率：
1. **Single-NIAH**（单针大海捞针）：RoPE 在 6k/8k 跌至 0；FoX 在 2k–6k 最高（约 0.95），8k 降至约 0.76；PaTH 在 8k 保持约 0.76；PaTH-FoX 在 8k 约 0.60。
2. **Multi-NIAH**（多针大海捞针）：RoPE 在 6k 跌至 0；PaTH-FoX 在 6k/8k 略微领先（约 0.32），PaTH 与 FoX 紧随其后（约 0.29）。
3. **Aggregation**（聚合统计）：**PaTH-FoX** 优势最突出，在 4k（约 0.38）、6k（约 0.31）与 8k（约 0.23）均大幅领先；PaTH 次之（8k 约 0.10）；FoX 在 8k 跌至约 0.03；RoPE 在 6k 归零。
4. **Variable Tracking**（变量追踪）：核心状态追踪任务。**PaTH 与 PaTH-FoX** 在 4k 均达约 0.24，在 6k–8k 维持在 0.13–0.17（PaTH-FoX 在 8k 最高约 0.17）；而 FoX 全程低于 0.08，RoPE 在 4k 即跌至近零。
5. **Question Answering**（问答）：PaTH（约 0.29 $\to$ 0.23）与 PaTH-FoX（约 0.27 $\to$ 0.21）全程明显高于 FoX（约 0.23 $\to$ 0.15），RoPE 在 6k/8k 归零。

---

## 8. 参考文献

### Slide 47 · 参考文献（一）

![Slide 47：参考文献 I](/assets/slides/lecture-074/slide-47.jpg)

1. **Chen, Bo et al. (2024).** *Circuit Complexity Bounds for RoPE-based Transformer Architecture*. arXiv: 2411.07602 [cs.LG]. URL: [https://arxiv.org/abs/2411.07602](https://arxiv.org/abs/2411.07602).
2. **Chen, Shouyuan et al. (2023).** *Extending Context Window of Large Language Models via Positional Interpolation*. arXiv: 2306.15595 [cs.CL]. URL: [https://arxiv.org/abs/2306.15595](https://arxiv.org/abs/2306.15595).
3. **Merrill, William, Jackson Petty, and Ashish Sabharwal (2025).** *The Illusion of State in State-Space Models*. arXiv: 2404.08819 [cs.LG]. URL: [https://arxiv.org/abs/2404.08819](https://arxiv.org/abs/2404.08819).
4. **Peng, Bowen et al. (2023).** *YaRN: Efficient Context Window Extension of Large Language Models*. arXiv: 2309.00071 [cs.CL]. URL: [https://arxiv.org/abs/2309.00071](https://arxiv.org/abs/2309.00071).

### Slide 48 · 参考文献（二）

![Slide 48：参考文献 II](/assets/slides/lecture-074/slide-48.jpg)

5. **Su, Jianlin et al. (2023).** *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv: 2104.09864 [cs.CL]. URL: [https://arxiv.org/abs/2104.09864](https://arxiv.org/abs/2104.09864).
6. **Vaswani, Ashish et al. (2023).** *Attention Is All You Need*. arXiv: 1706.03762 [cs.CL]. URL: [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762).
7. **Yang, Songlin et al. (2025).** *PaTH Attention: Position Encoding via Accumulating Householder Transformations*. arXiv: 2505.16381 [cs.CL]. URL: [https://arxiv.org/abs/2505.16381](https://arxiv.org/abs/2505.16381).
