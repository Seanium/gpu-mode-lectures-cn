本讲对应 GPU MODE 第 74 讲（ScaleML Series），由 MIT CSAIL 博士生 **Songlin Yang（杨松林，Flash Linear Attention / `fla` 核心作者）** 主讲，原始讲义为 `upstream/lecture_074/path_talk.pdf`（标题：*Modern Position Encoding in Transformers: RoPE/YaRN and PaTH*）。本讲从 Transformer 位置编码的演进出发，系统梳理了从绝对正弦编码、旋转位置编码（RoPE）到长度外推方法（PI、NTK-aware、NTK-by-parts、YaRN）的数学机制；随后从电路复杂度（$\mathsf{TC}^0$ vs $\mathsf{NC}^1$）揭示了 RoPE 无法解决非交换状态追踪任务的根本局限，并完整介绍了 **PaTH Attention（Position Encoding via Accumulating Householder Transformations）** 及其融合遗忘门的 **PaTH-FoX** 架构、基于 WY 表示的分块并行 FlashAttention 风格算法、推理期原位 KV 更新机制，以及在合成状态追踪、RoPE 蒸馏转换、持续预训练和 760M 全量预训练长上下文基准上的系统评测结果。

---

## 1. 位置编码的动机与绝对正弦编码（Slides 1–3）

### 1.1 为什么 Self-Attention 需要位置信息

在不加因果掩码（Causal Mask）的情况下，标准 Self-Attention 将输入 Token 序列视为一个**无序集合（Unordered Set）**——注意力权重仅由内容向量之间的内积决定，对序列排列具有置换等变性（Permutation Equivariance）。因此，模型无法区分词序不同但词袋相同的句子：

$$\text{"The cat sat on the mat"} \neq \text{"The mat sat on the cat"}$$

缺乏位置信息会导致模型丧失词序判别能力。基本解决方案是将位置信息注入 Token 嵌入（Token Embeddings）或注意力交互算子中。

### 1.2 绝对位置编码（Absolute Positional Encoding）

Vaswani 等人（2017 / arXiv 2023 版）提出将正弦/余弦绝对位置编码直接加到输入嵌入上：

$$X_{\text{input}} = \text{Embedding}(X) + \text{PE}$$

对于序列位置 $\text{pos}$ 与特征维度索引 $i$，正弦位置编码定义为：

$$\text{PE}(\text{pos}, 2i) = \sin\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right), \qquad \text{PE}(\text{pos}, 2i+1) = \cos\!\left(\frac{\text{pos}}{10000^{2i / d_{\text{model}}}}\right)$$

---

## 2. 旋转位置编码（RoPE）的矩阵基础与频域分工（Slides 4–8）

### 2.1 二维旋转矩阵与代数性质

理解旋转位置编码（Rotary Position Embedding, RoPE，Su et al. 2023）的核心在于二维正交旋转矩阵：

$$R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}$$

二维旋转矩阵满足三条关键代数性质：
- **幂次性质（Power Property）**：$R(\theta)^n = R(n\theta)$；
- **正交逆元（Inverse）**：$R^{-1}(\theta) = R(\theta)^\top = R(-\theta)$；
- **可加复合（Composition）**：$R(\theta_1) \cdot R(\theta_2) = R(\theta_1 + \theta_2)$。

### 2.2 分块对角矩阵形式

对于 $d$ 维注意力头向量，RoPE 将 $d$ 个通道两两划分为 $d/2$ 个二维子空间（对），第 $m$ 对通道（$m \in \{0, 1, \dots, d/2 - 1\}$）分配几何递减的旋转频率：

$$\theta_m = 10000^{-2m / d}$$

由此构造 $d \times d$ 分块对角正交旋转矩阵 $R(\Theta)$：

$$R(\Theta) = \begin{bmatrix} R(\theta_0) & 0 & 0 & \cdots & 0 \\ 0 & R(\theta_1) & 0 & \cdots & 0 \\ 0 & 0 & R(\theta_2) & \cdots & 0 \\ \vdots & \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & 0 & \cdots & R(\theta_{d/2 - 1}) \end{bmatrix}$$

分块对角结构完整保留了二维旋转矩阵的群论运算性质：

$$R^m(\Theta) = R(m\Theta), \qquad R^{-1}(\Theta) = R(\Theta)^\top = R(-\Theta), \qquad R(\Theta_1) \cdot R(\Theta_2) = R(\Theta_1 + \Theta_2)$$

### 2.3 相对位置不变性的推导

将位置 $i$ 的旋转矩阵 $R_i \triangleq R(i\Theta)$ 与位置 $j$ 的旋转矩阵 $R_j \triangleq R(j\Theta)$ 分别施加于查询向量 $q_i$ 和键向量 $k_j$：

$$q_i^{\text{RoPE}} = R_i q_i, \qquad k_j^{\text{RoPE}} = R_j k_j$$

则未归一化的注意力对数几率（Logits）为：

$$A_{ij} \propto \left(q_i^{\text{RoPE}}\right)^\top k_j^{\text{RoPE}} = q_i^\top R_i^\top R_j k_j = q_i^\top R_{j - i} k_j = k_j^\top R_{i - j} q_i$$

> **核心结论（Slide 7）**：RoPE 的注意力分数仅依赖于查询位置 $i$ 与键位置 $j$ 之间的**相对位置差 $i - j$**，从而使注意力得分对绝对位置平移保持不变。（注：原幻灯片将 $q_i^\top R_i^\top R_j k_j$ 简记为 $q_i^\top R_{i-j} k_j$，对应于将内积写为 $k_j^\top R_j^\top R_i q_i = k_j^\top R_{i-j} q_i$，即后文 Slide 27 的连乘约定。）

### 2.4 高频与低频通道的功能分工（Slide 8）

讲义引用 Barbero 等人（Oxford & Google DeepMind）的研究 *Round and Round We Go! What makes Rotary Positional Encodings useful?*，阐明了 RoPE 不同频率维度的表征分工：
- **高频通道（$\theta_m \uparrow$，快速旋转）**：
  - 负责构建精细的**局部位置模式**（例如定位最近的第 $k$ 个词）；
  - 无位置编码（NoPE）模型无法构造此类依赖精确相对距离的模式。
- **低频通道（$\theta_m \downarrow$，缓慢旋转）**：
  - 负责承载长程**语义匹配模式**；
  - 缓慢的相位变化对向量内积的扰动极小，允许跨远距离检索语义相关 Token。

这种频谱分工使 RoPE 在位置感知与语义检索之间取得了良好平衡。

---

## 3. 长度外推危机与 RoPE 频域插值方法：PI、NTK 与 YaRN（Slides 9–17）

### 3.1 RoPE 的长度外推失效（Slide 9）

尽管 RoPE 具备相对位置形式，但当测试序列长度超出训练长度 $L$ 时，RoPE 的困惑度（Perplexity, PPL）会急剧飙升。原讲义 Slide 9 给出了在训练上下文长度约为 $4096$ 的模型上测试 $0 \to 8000$ Token 的对比曲线：
- 在 $L \le 4096$ 范围内，RoPE、Dynamic-PI 与 Dynamic-YaRN 的困惑度一致下降至约 $4.04$；
- 一旦超过 $4096$，原生 **RoPE** 的困惑度垂直攀升，在 $4800$ Token 处即突破 $5.6$；
- **Dynamic-PI** 将困惑度稳定在约 $4.10\text{–}4.28$ 区间；
- **Dynamic-YaRN** 在整个 $4096\text{–}8000$ 区间保持最低困惑度（约 $3.98\text{–}4.18$）。

### 3.2 位置插值（Position Interpolation, PI，Chen et al. 2023，Slide 10）

设原训练上下文长度为 $L$，目标扩展长度为 $L'$，定义缩放因子 $s = L' / L$。位置插值将所有位置索引线性压缩为 $i / s$：

$$q_i^{\text{RoPE}} = R_{i/s} q_i, \qquad k_j^{\text{RoPE}} = R_{j/s} k_j$$

所有位置角频率被统一缩小 $s$ 倍，使扩展后的最大相位严格落回训练期间见过的角度区间内。

### 3.3 NTK-aware 插值（Slides 11–13）

**神经正切核（Neural Tangent Kernel, NTK）理论**指出，当满足以下两个条件时，深度神经网络极难学习高频信息：
1. 输入维度极低（例如位置标量是一维的）；
2. 对应的位置嵌入缺乏高频分量。

直接对所有维度做线性位置插值（PI）会同等压缩高频分量，削弱模型对近邻 Token 相对顺序的分辨力。因此，NTK-aware 插值提出按通道频率索引 $m$ 区别对待缩放因子 $\alpha(m)$：
- **高频端（$m \approx 0$）**：保持原始频率不变（外推，extrapolate）：
  $$f(\theta_d, L, L') = \theta_d$$
- **低频端（$m \approx d/2$）**：执行线性缩放（插值，interpolate）：
  $$f(\theta_d, L, L') = \theta_d \cdot \frac{L}{L'}$$

为在两端点 $(0, 1)$ 与 $(d/2 - 1, L/L')$ 之间平滑过渡，NTK-aware 插值采用指数函数拟合频率除数（等价于调大 RoPE 基频 $\text{base}$）：

$$\alpha(m) = s^{2m / (d - 2)}, \qquad s = \frac{L'}{L}$$

### 3.4 频域权衡机理：高频插值伤近程，低频外推致 OOD（Slides 14–15）

讲义进一步从正弦波波长视角剖析了高频与低频外推的非对称性：
- **高频插值损害短程精度（Slide 14）**：高频维度编码了细粒度的局部顺序（如 $n$-gram、局部句法依赖）。线性缩放扭曲了这些近距离相位差，直接拉低短程任务准确率；保持高频不变即可保全局部辨别能力。
- **低频外推引发分布外（OOD）问题（Slide 15）**：对于波长 $\lambda_d = 2\pi / \theta_d$ 较长的低频维度，在训练长度 $L$ 内位置 $m \in [0, L-1]$ 甚至未走完一个完整周期 $\lambda_d$（即 $L - 1 < \lambda_d$）。当测试长度超过 $L$ 时，$\cos(m\theta_d)$ 会进入训练期从未见过的相位区间与余弦取值区（unseen angle & unseen $\cos$ value），触发严重的分布外激活异常。

### 3.5 NTK-by-parts（Slide 16）

针对上述机理，NTK-by-parts 定义了训练长度与第 $d$ 维波长之比（即训练期间经历的完整周期数）：

$$r(d) = \frac{L}{\lambda_d}$$

并引入由超参数 $\alpha, \beta$ 控制的分段线性斜坡函数（Ramp Function）：

$$\gamma(r) = \begin{cases} 0, & r < \alpha, \\ 1, & r > \beta, \\ \dfrac{r - \alpha}{\beta - \alpha}, & \alpha \le r \le \beta. \end{cases}$$

由此得到 NTK-by-parts 的修正角频率：

$$h(\theta_d) = \bigl(1 - \gamma(r(d))\bigr) \frac{\theta_d}{s} + \gamma(r(d))\,\theta_d$$

其分频策略清晰对应三个频段：
- $r(d) < \alpha$（极低频，训练期内未完整旋转足够圈数）：执行线性插值（与 PI 相同）；
- $r(d) > \beta$（高频，训练期内已旋转多圈，全相位均已见过）：保持原始频率不变（直接外推）；
- $\alpha \le r(d) \le \beta$（过渡频段）：在插值与原频率之间平滑过渡。

### 3.6 YaRN（Peng et al. 2023，Slide 17）

**YaRN** 将 NTK-by-parts 与注意力温度缩放（Attention Temperature Scaling）$t$ 结合：

$$\frac{1}{t} = 0.1 \ln(s) + 1, \qquad s = \frac{L'}{L}$$

注意力权重按如下公式计算：

$$A = \text{softmax}\!\left(\frac{Q K^\top}{t \sqrt{d}}\right)$$

通过随上下文长度对数增大注意力 Logits 锐度（等价于将 $Q, K$ 乘以 $\sqrt{1/t}$），补偿长序列下 Softmax 分布熵增问题。讲义同时推荐参考苏剑林关于熵不变性注意力的博客文章（`https://spaces.ac.cn/archives/8823`）。

---

## 4. RoPE 的根本表达力瓶颈：电路复杂度 $\mathsf{TC}^0$ 与状态追踪（Slides 18–23）

除了长度外推问题外，采用 RoPE 的 Transformer 还存在一个更本质的**表达力上限（Fundamental Expressivity Limitation）**。

### 4.1 电路复杂度层级：$\mathsf{TC}^0$ 与 $\mathsf{NC}^1$（Slides 19–21）

讲义引用 Merrill, Petty & Sabharwal (2025)（*The Illusion of State in State-Space Models*）与 Chen et al. (2024)（*Circuit Complexity Bounds for RoPE-based Transformer Architecture*）的结论：
- **RoPE Transformer 与标准对角状态空间模型（SSMs）的表达力均被严格限制在 $\mathsf{TC}^0$ 复杂度类内**；
- 因而无法以固定层数解决需要持续状态演化的复杂任务，包括**对称群 $S_5$ 置换复合、国际象棋棋局推演（Chess）、程序代码执行追踪（Code）与多步实体追踪（Entity Tracking）**——这些任务均位于 $\mathsf{NC}^1 \setminus \mathsf{TC}^0$。

两类电路复杂度的定义对比如下：

| 复杂度类 | 电路深度 | 电路规模 | 逻辑门类型 | 直观计算能力 | 典型问题示例 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **$\mathsf{TC}^0$** | 常数深度 $O(1)$ | 多项式规模 | 无界扇入 AND / OR / NOT + **阈值门**（Threshold Gate：$\sum x_i \ge t$ 时输出 1） | 即使浅层电路也能执行全局计数与求和 | 整数加减、大小比较、前缀和、奇偶校验（Parity）、整数乘除法 |
| **$\mathsf{NC}^1$** | 对数深度 $O(\log n)$ | 多项式规模 | 有界扇入 AND / OR / NOT | 刻画并行分治（Divide-and-Conquer）与树形公式求值 | 布尔公式求值、**群置换复合（Permutation Composition）** |

### 4.2 最小 $\mathsf{NC}^1$-完全问题：五元置换群 $S_5$（Slide 22）

考虑包含 5 个元素的集合 $\{1, 2, 3, 4, 5\}$：
- 任意一个**置换（Permutation）**对应这 5 个元素的一种重新排列；
- **对换/交换（Swaps / Transpositions）**是置换的基本构造块——任何置换都可以分解为一系列两两交换的复合；
- **状态追踪问题**：给定一串交换操作序列 $s_1, s_2, \dots, s_m$（每步交换其中两个元素），计算最终的排列状态。这正是对称群 $S_5$ 中的置换复合问题，也是 Barrington 定理确立的最小 $\mathsf{NC}^1$-完全问题。

### 4.3 为什么 RoPE 必然失败（Slide 23）

从代数结构对比任务需求与 RoPE 机制：

| 维度 | $S_5$ 状态追踪任务需求 | RoPE 机制的固有局限 |
| :--- | :--- | :--- |
| **数据依赖性** | **必须数据依赖**：不同输入指令触发不同变换（$\text{swap}(A,B) \neq \text{swap}(C,D)$） | **仅依赖位置**：旋转矩阵 $R(\Theta)$ 与 Token 内容完全无关 |
| **交换律（Commutativity）** | **必须非交换**：先 $\text{swap}(A,B)$ 再 $\text{swap}(B,C)$ 使 $A \to C$；反序先 $\text{swap}(B,C)$ 再 $\text{swap}(A,B)$ 使 $A \to B$ | **严格可交换**：旋转角满足加法交换律（$\theta_m + \theta_n = \theta_n + \theta_m$），分块 $2\times 2$ 旋转群是阿贝尔群 |

**根本结论**：RoPE 的可交换、数据无关、分块对角结构决定了其本质上停留在 $\mathsf{TC}^0$ 复杂度，无法处理非交换状态追踪任务。

---

## 5. PaTH Attention：累积广义 Householder 变换（Slides 24–27）

为突破 $\mathsf{TC}^0$ 枷锁并保持高效并行化，Yang 等人（2025）提出 **PaTH Attention（Position Encoding via Accumulating Householder Transformations）**。

### 5.1 几何直观：Householder 反射即坐标对换（Slides 24–25）

Householder 矩阵对应高维欧氏空间中的**镜面反射（Reflection）**。若选取单位基向量 $e_i, e_j$ 的差向量作为反射超平面的法向量：

$$v = e_j - e_i, \qquad H = I - 2\frac{v v^\top}{v^\top v}$$

容易验证：$H e_i = e_j$，$H e_j = e_i$，且对任意 $k \notin \{i, j\}$ 有 $H e_k = e_k$。即**单次 Householder 反射精确实现了坐标轴 $e_i$ 与 $e_j$ 的对换（Swap）**。

进一步地：
- 单次反射 $\Rightarrow$ 交换两个坐标；
- 连续反射序列 $\Rightarrow$ 复合多次交换；
- 累积效应 $\Rightarrow$ 在基向量上生成任意置换；
- 代数对应：**Householder 矩阵的连乘积精确对应交换操作的复合**，并且矩阵乘法天然是**非交换的**。

### 5.2 广义 Householder 变换（Slide 26）

PaTH 将标准 Householder 反射推广为**数据依赖的广义 Householder 状态转移矩阵**：

$$H_t = I - \beta_t \hat{k}_t \hat{k}_t^\top, \qquad \hat{k}_t = \frac{k_t}{\|k_t\|_2}$$

（在后文硬件算法记号中，也等价写作 $H_t = I - \beta_t w_t w_t^\top$，其中 $w_t$ 为单位 $\ell_2$ 范数向量，标量门控 $\beta_t \in [0, 2]$ 均由当前输入 Token 动态投影产生。）

不同 $\beta_t$ 取值的几何语义如下：
- **$\beta_t = 0$**：恒等变换 $H_t = I$（保持状态不变，do nothing）；
- **$\beta_t = 1$**：正交投影（移除沿 $\hat{k}_t$ 方向的分量，将向量投影到与 $\hat{k}_t$ 正交的超平面 $\hat{k}_t^\perp$ 上；注：原 Slide 26 简标为 projection onto $\text{span}(\hat{k}_t)$，严格几何含义为沿 $\text{span}(\hat{k}_t)$ 方向消去并投影至其正交补，对应 DeltaNet 的单步遗忘/擦除）；
- **$\beta_t = 2$**：标准 Householder 反射（关于超平面 $\hat{k}_t^\perp$ 镜像翻转，严格保持向量欧氏范数不变且特征值为 $-1$）。

### 5.3 RoPE 与 PaTH 的统一矩阵乘积视图（Slide 27）

将 RoPE 与 PaTH 置于同一累积转移矩阵框架下对比：

$$A_{ij} \propto \exp\!\left(k_j^\top \left[\prod_{m=j+1}^{i} R(\Theta)\right] q_i\right) \qquad (\text{RoPE})$$

$$A_{ij} \propto \exp\!\left(k_j^\top \left[\prod_{m=j+1}^{i} H_m\right] q_i\right) \qquad (\text{PaTH})$$

- **RoPE**：累积乘积中的因子是**数据无关**的固定旋转矩阵 $R(\Theta)$；
- **PaTH**：累积乘积中的因子是**数据依赖**的广义 Householder 矩阵 $H_m$；
- **理论表达力（Yang et al. 2025）**：在 $\mathsf{AC}^0$ 归约下，**PaTH Attention 是 $\mathsf{NC}^1$-完全的（$\mathsf{NC}^1$-complete）**。

---

## 6. 诊断实验、RoPE→PaTH 低成本蒸馏与持续预训练（Slides 28–35）

### 6.1 合成任务一：多查询五元交换（Multiquery Swap-5，Slides 28–29）

任务设定：维护 5 个位置的初始状态 $[0, 1, 2, 3, 4]$。序列交替给出交换指令 $s_t$、状态查询 $q_t$ 与真实答案 $a_t$：
- 例如：$s_1: \text{swap}(0, 1) \implies [1, 0, 2, 3, 4]$；$q_1$: "元素 4 在哪？" $\to a_1$: 位置 4；
- 接着：$s_2: \text{swap}(1, 3) \implies [1, 3, 2, 0, 4]$；$q_2$: "元素 $m$ 在哪？" $\to a_2$: 对应位置。

模型以自回归语言建模方式在序列 $s_1, q_1, a_1, s_2, q_2, a_2, \dots, s_m, q_m, a_m$ 上训练 15 个 Epoch。验证准确率结果显示：**PaTH 快速收敛至接近 100% 准确率**，而 **RoPE 在整个训练过程中均显著受阻**，验证了非交换数据依赖转移对状态追踪的决定性作用。

### 6.2 合成任务二：触发器语言建模（Flip-Flop Language Modeling, FFLM，Slide 30）

**任务定义**：FFLM 是诊断序列状态追踪能力的标准基准。模型接收由 `write`（写入比特）、`read`（读取当前比特）、`ignore`（忽略干扰）构成的指令流，并在每次遇到 `read` Token 时准确回忆最近一次 `write` 写入的比特值。

实验使用 **1 层、2 头、64 维**的极简模型，在分布内（ID）与分布外（OOD Sparse 稀疏写入 / OOD Dense 密集写入）测试错误率（越低越好）：

| 方法（1-layer, 2-head, 64-dim） | ID Error Rate ($\downarrow$) | OOD Sparse Error Rate ($\downarrow$) | OOD Dense Error Rate ($\downarrow$) |
| :--- | :---: | :---: | :---: |
| **RoPE** | $6.9\%$ | $40.3\%$ | $0.01\%$ |
| **SBA（Stick-Breaking Attention）** | $9.6\%$ | $38.9\%$ | $0\%$ |
| **FoX（Forgetting Transformer）** | $8.3\%$ | $36.3\%$ | $0\%$ |
| **PaTH** | **$0\%$** | **$0.0001\%$** | **$0\%$** |

作者同时在论文中从理论上证明了 **PaTH 可以可证明地（provably）精确求解 FFLM**。

### 6.3 合成任务三：$A_5$ 群字问题（$A_5$ Word Problem，Slide 31）

**任务定义**：一个典型的 $\mathsf{NC}^1$-难代数推理问题，要求模型判断一串交替群 $A_5$ 的群元素乘积（如 $g_1 \cdot g_2 \cdot g_1^{-1} \cdots$）最终是否等于单位元。

在序列长度从 $5$ 增长至 $20$ 的测试中（对比求解所需的最少 Transformer 层数，Min. # of Layers 1–4）：
- **PaTH** 以极少且不随长度剧增的层数即可求解；
- **RoPE、FoX 与 Stick-Breaking** 均随着序列长度增加被迫堆叠更多层数以模拟对数深度树形归约，印证了 $\mathsf{TC}^0$ 模型的深度瓶颈。

### 6.4 从 RoPE 到 PaTH 的低成本权重转换（Slides 32–33）

由于 PaTH 的表达能力严格强于 RoPE，可以直接将已预训练好的 RoPE 检查点低成本转换为 PaTH 架构，无需从零训练。转换采用两阶段蒸馏流程：
- **Stage 1（100M tokens）**：逐层输出 $\ell_2$ 距离对齐（Per-layer output $\ell_2$ alignment）；
- **Stage 2（3B tokens）**：最小化输出 Logits 的 KL 散度，即标准知识蒸馏（Knowledge Distillation）。

下表展示了以 `Qwen2.5-7B-Instruct` 为教师模型、仅消耗 3.1B Token 蒸馏得到的 `Distilled PaTH` 学生模型在 9 项基准上的初步结果（Preliminary results）：

| 基准任务（Task） | Teacher (`Qwen2.5-7B-Instruct`) | Student (`Distilled PaTH`) | 差值 ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **MMLU** | $74.21$ | $73.28$ | $-0.93$ |
| **HellaSwag** | $85.20$ | $84.83$ | $-0.37$ |
| **WinoGrande** | $71.51$ | $68.90$ | $-2.61$ |
| **GPQA_Diamond** | $33.33$ | **$34.34$** | $+1.01$ |
| **TheoremQA** | $18.12$ | **$21.88$** | $+3.76$ |
| **GSM-8K** | $80.29$ | **$80.67$** | $+0.38$ |
| **MATH** | $69.10$ | $65.38$ | $-3.72$ |
| **HumanEval** | $82.32$ | $77.44$ | $-4.88$ |
| **MBPP** | $74.71$ | **$75.10$** | $+0.39$ |

值得注意的是，仅用极少量 Token 转换后，蒸馏得到的 PaTH 在多项高阶推理任务（GPQA_Diamond、TheoremQA、GSM-8K、MBPP）上已反超原 RoPE 教师模型。

### 6.5 持续预训练结果（Continual Pretraining, CPT，Slides 34–35）

基于 `SmolLM-2-1.7B (pre-decay)` 检查点开展了两组持续预训练对比实验（Preliminary results）：

**实验 1：混合领域持续预训练（12B tokens）**
数据配比：Code 33%（`python-edu`）、Math 33%（`MegaMath MathWebPro`）、Text 33%（`DCLM`）。

| 模型（Model） | GSM8K | HumanEval | MBPP+ |
| :--- | :---: | :---: | :---: |
| **PaTH** | **$20.09$** | **$25.60$** | **$51.32$** |
| **RoPE** | $19.86$ | $23.10$ | $47.09$ |
| **FoX** | $15.54$ | $21.30$ | $48.15$ |
| **SmolLM-2-1.7B (pre-decay)** | $8.60$ | $16.40$ | $38.62$ |

**实验 2：纯数学领域持续预训练（50B tokens）**
数据配比：Math 100%（`MegaMath MathWebProMax`）。

| 模型（Model） | GSM8K |
| :--- | :---: |
| **PaTH** | **$31.46$** |
| **RoPE** | $29.57$ |
| **SmolLM-2-1.7B (pre-decay)** | $8.60$ |

在代码与数学两类强依赖符号/变量状态追踪的领域中，PaTH 均稳定优于同等训练预算下的 RoPE 与 FoX。

---

## 7. 硬件高效算法：WY 分块并行 FlashAttention 与原位解码（Slides 36–39）

### 7.1 朴素实现的计算瓶颈（Slide 36）

在 PaTH 中，任意一对查询-键 $(i, j)$（$i > j$）的注意力得分依赖于广义 Householder 矩阵的累积连乘：

$$\text{score}(i, j) \propto k_j^\top \left(\prod_{s=j+1}^{i} H_s\right) q_i, \qquad H_t = I - \beta_t w_t w_t^\top$$

其中 $\beta_t \in (0, 2)$ 且 $w_t$ 为 $\ell_2$-归一化向量。如果对所有 $(i, j)$ 对朴素地逐一计算 $d \times d$ 矩阵连乘，计算与显存开销将达到 $O(N^2 d^2)$ 或完全串行化，在 GPU 上不可行。

### 7.2 分块三段分解与 WY 表示（Slide 37）

将长度为 $N$ 的序列划分为大小为 $C$ 的连续块（Block）。对于位于块 $B_i$ 的查询 $i$ 与位于更早块 $B_j$ 的键 $j$，可将两者之间的累积 Householder 乘积精确分解为三部分：

$$\text{score}(i, j) \propto k_j^\top \left(\underbrace{\prod_{s=j+1}^{\text{end}(B_j)} H_s}_{\text{键块内后缀}} \;\cdot\; \underbrace{\prod_{m=\text{block}(j)+1}^{\text{block}(i)-1} P_{[m]}}_{\text{块间完整转移}} \;\cdot\; \underbrace{\prod_{s=\text{start}(B_i)}^{i} H_s}_{\text{查询块内前缀}}\right) q_i$$

借助数值线性代数中的 **WY 表示（UT 变换）**，令每个块内吸收 $\sqrt{\beta_t}$ 后的反射向量按行堆叠为 $W_{[m]} \in \mathbb{R}^{C \times d}$（或等价在主对角线上显式保留 $\beta_t^{-1}$），并定义下三角矩阵的逆：

$$T_{[j]}^{-1} = \left(I + \text{strictLower}\!\left(W_{[j]} W_{[j]}^\top\right)\right)^{-1}$$

则上述三段连乘均可转化为**无需显式串行循环的块级矩阵运算（GEMM）**：
1. **键侧块内变换（Key-side Transform，在键所在块内完成后缀累积）**：
   $$\overrightarrow{K}_{[j]} = K_{[j]} - \left(T_{[j]}^{-1}\,\text{strictLower}\!\left(W_{[j]} K_{[j]}^\top\right)\right)^\top W_{[j]}$$
   （注：原 Slide 37 排版中将 `strictLower` 内参数简写为 $K_{[j]} W_{[j]}^\top$；严格矩阵维数与下三角索引对齐应为 $W_{[j]} K_{[j]}^\top$，其转置展开等价于 $\text{strictUpper}(K_{[j]} W_{[j]}^\top)\,(T_{[j]}^{-1})^\top W_{[j]}$，确保第 $j$ 行准确计算 $k_j^\top \prod_{s=j+1}^{\text{end}(B_j)} H_s$。）
2. **块间转移矩阵（Inter-Block Transform）**：
   $$P_{[m]}^\top = I - W_{[m]}^\top T_{[m]}^{-1} W_{[m]}, \qquad P_{[m]} = I - W_{[m]}^\top \left(T_{[m]}^{-1}\right)^\top W_{[m]}$$
   （注：Slide 37 记为 $P_{[m]} = I - W_{[m]}^\top T_{[m]}^{-1} W_{[m]}$，对应于右向左扫描中对行存储的 $\overleftarrow{Q}_{[i]}$ 右乘 $P_{[m]}^\top$。）
3. **查询侧块内变换（Query-side Transform，在查询所在块内完成前缀累积）**：
   $$\overleftarrow{Q}_{[i]} = Q_{[i]} - \text{lower}\!\left(Q_{[i]} W_{[i]}^\top\right) \cdot T_{[i]}^{-1} W_{[i]}$$

### 7.3 FlashAttention 风格的右向左扫描算法（Slide 38）

完成上述块级预处理后，PaTH 的前向注意力核函数可以直接复用 **FlashAttention 的分块片上 SRAM 融合架构**，核心差异仅在于内层 KV 块循环改为**从右向左（Right-to-Left）反向扫描**，并在每一步顺带演进驻留在 SRAM 中的查询块 $\overleftarrow{Q}_{[i]}$：

1. 将当前查询块的预处理结果 $\overleftarrow{Q}_{[i]}$ 从 HBM 加载到片上 **SRAM**（并先处理对角块 $j = i$ 的块内因果注意力）；
2. 对所有历史键/值块执行**从右向左扫描（right-to-left scan）** $j = i - 1, i - 2, \dots, 0$：
   - 从 HBM 加载 $\overrightarrow{K}_{[j]}$、$V_{[j]}$ 以及块转移算子 $P_{[j]}$（在 `fla` Triton 实际核函数中加载紧凑因子 $W_{[j]}$ 与 $U_{[j]} = T_{[j]}^{-1} W_{[j]}$）至 SRAM；
   - 计算当前块注意力得分：$\widetilde{A}_{[i],[j]} = \overleftarrow{Q}_{[i]} \overrightarrow{K}_{[j]}^\top$；
   - 与标准 FlashAttention 完全一致，执行 Online Softmax 统计量更新并累加输出块 $O_{[i]}$；
   - **就地演进查询状态**：$\overleftarrow{Q}_{[i]} \leftarrow \overleftarrow{Q}_{[i]} P_{[j]}^\top$（将块 $j$ 的累积 Householder 变换吸收到查询块中，供下一个更早的块 $j-1$ 使用）；
3. 扫描结束后，按标准 FlashAttention 完成最终归一化并将输出写回 HBM。

这种设计彻底消除了显式物化 $O(N^2)$ 转移矩阵或注意力矩阵的开销，并将全部计算映射为 Tensor Core 友好的分块 GEMM。

### 7.4 高效自回归推理：原位 KV 更新（Slide 39）

在自回归解码（Decoding）阶段，PaTH 同样无需缓存或重复计算任何历史 Householder 矩阵乘积。只需在每个新时间步 $t$ 对历史 KV Cache 中的键向量执行一次**原位秩-1 更新（In-place Key Update）**：

$$k_i^{(t)} \leftarrow \left(I - \beta_t w_t w_t^\top\right) k_i^{(t-1)} \qquad \forall\, i < t, \qquad \text{且初始化 } k_i^{(i)} = k_i$$

由于 $H_s$ 为对称矩阵，第 $t$ 步时所有历史键均已累积了 $k_i^{(t)} = H_t H_{t-1} \cdots H_{i+1} k_i$，因此当前查询 $q_t$ 与缓存键的内积自动等于：

$$\left(k_i^{(t)}\right)^\top q_t = k_i^\top \left(H_{i+1} \cdots H_t\right) q_t$$

由此产生的**解码器兼容性（Decoder Compatibility）**：注意力计算退化为标准 Softmax 解码形式，可直接复用 **FlashDecoding、PagedAttention** 等现有推理引擎基础设施。

---

## 8. PaTH-FoX 融合架构、RNN 统一谱系与全量预训练评测（Slides 40–48）

### 8.1 Forgetting Transformer（FoX）与 PaTH-FoX（Slides 40–41）

**Forgetting Transformer（FoX）** 引入数据依赖的标量遗忘门 $f_s \in (0, 1]$，在乘性权重空间（等价于在 Logits 空间叠加负偏置 $\sum_{s=j+1}^i \log f_s$）衰减过时记忆：

$$A_{ij} \propto \left(\prod_{s=j+1}^{i} f_s\right) \exp\!\left(k_j^\top q_i\right)$$

该机制允许模型动态遗忘陈旧上下文，显著增强长度外推能力。

PaTH 的状态追踪能力与 FoX 的数据依赖遗忘门可以自然融合为统一的 **PaTH-FoX** 注意力机制：

$$A_{ij} \propto \left(\prod_{s=j+1}^{i} f_s\right) \exp\!\left(k_j^\top \left(\prod_{s=j+1}^{i} H_s\right) q_i\right)$$

该混合架构兼具非交换表达力与远超训练长度的稳健外推能力。

### 8.2 RNN 家族的统一视角（Slide 42）

从线性循环状态转移与 Softmax 注意力的对偶视角，四种注意力架构与现代线性 RNN / SSM 家族呈现一一对应的结构映射：

| 注意力变体（Softmax Attention） | 对应的线性 RNN / SSM 家族 | 转移算子核心特征 |
| :--- | :--- | :--- |
| **NoPE** | Linear Attention + Softmax | 恒等转移 $I$ |
| **FoX** | Mamba-2 类模型 + Softmax | 数据依赖标量衰减门 $f_t I$ |
| **PaTH** | DeltaNet + Softmax | 数据依赖广义 Householder 转移 $I - \beta_t w_t w_t^\top$ |
| **PaTH-FoX** | Gated DeltaNet + Softmax | 遗忘门 + Householder 转移 $f_t (I - \beta_t w_t w_t^\top)$ |

**集两者之所长（Combining the Best of Both Worlds）**：
- **Softmax**：保留精准的长程无损检索能力（突破固定大小压缩状态的记忆容量瓶颈）；
- **类 Householder 转移**：赋予硬件友好、可块并行的非交换状态追踪能力；
- **遗忘门（Forget Gate）**：选择性衰减过时记忆，大幅强化长度外推泛化。

### 8.3 760M 全量预训练实验设置与语言建模/常识推理基准（Slides 43–44）

**实验设置（Slide 43）**：
- 模型规模：**760M 参数**，24 层，隐藏维 1536，注意力头维 64；
- 训练语料：**50B FineWeb-Edu tokens**，训练上下文长度 $4096$；
- 所有对比模型（RoPE、FoX、PaTH、PaTH-FoX）在完全相同的超参数与实验设置下从零重新训练（re-trained from scratch）。

**语言建模与零样本常识推理结果（Slide 44）**（最优项加粗，次优项以斜体标示）：

| Model | Wiki. ppl ($\downarrow$) | LMB. ppl ($\downarrow$) | LMB. acc ($\uparrow$) | PIQA acc ($\uparrow$) | Hella. acc\_n ($\uparrow$) | Wino. acc ($\uparrow$) | ARC-e acc ($\uparrow$) | ARC-c acc\_n ($\uparrow$) | Avg. ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RoPE** | $19.01$ | $19.77$ | $40.4$ | $70.2$ | $50.3$ | $54.9$ | $67.2$ | $33.3$ | $52.7$ |
| **FoX** | $18.33$ | $18.28$ | $41.7$ | **$70.8$** | $50.9$ | **$57.1$** | $65.7$ | $32.6$ | $53.1$ |
| **PaTH** | *$18.03$* | *$16.79$* | *$44.0$* | $70.5$ | *$51.5$* | $56.0$ | **$68.9$** | **$34.4$** | **$54.2$** |
| **PaTH-FoX** | **$17.35$** | **$16.23$** | **$44.1$** | **$70.8$** | **$52.2$** | **$57.1$** | *$67.3$* | *$33.9$* | **$54.2$** |

相比原生 RoPE，PaTH 与 PaTH-FoX 将 LAMBADA 困惑度大幅降低 $3.0\text{–}3.5$ 个点，常识推理平均分提升 $+1.5$ 个百分点。

### 8.4 长度外推至 64K Token（Slide 45）

在三个长文本领域上将训练长度为 4K 的 760M 模型直接外推测试至 **64K Token**（横轴位置 $1\text{K} \to 22\text{K} \to 43\text{K} \to 64\text{K}$）：
- **CodeParrot**（代码领域，PPL 范围 5–20）；
- **PG-19**（长篇书籍，PPL 范围 10–30）；
- **NarrativeQA**（长文档问答，PPL 范围 10–30）。

实验结论：
- **PaTH-FoX 在全部三个领域、整个 1K–64K 范围内始终维持最低困惑度**；
- 在高度依赖变量与作用域状态追踪的 **CodeParrot 代码领域**，PaTH-FoX 的优势尤为显著；
- 验证了数据依赖位置编码与遗忘门协同设计对超长上下文泛化的关键收益。

### 8.5 长上下文综合基准测试（Slide 46）

下表汇总了训练长度为 4096 的 760M 模型在四大长上下文基准（RULER、BABILONG、PhoneBook、LongBench-E）上的平均得分：

| Model | RULER 4K | RULER 8K | RULER 16K | BABILONG 0K | BABILONG 4K | BABILONG 8K | BABILONG 16K | PhoneBook 2K | PhoneBook 4K | PhoneBook 8K | LongBench-E 4K | LongBench-E 8K | LongBench-E 16K |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RoPE** | $35.7$ | $1.3$ | $0.0$ | $33.0$ | $13.8$ | $0.0$ | $0.0$ | $32.3$ | $15.6$ | $0.0$ | $18.7$ | $3.7$ | $2.0$ |
| **FoX** | $41.6$ | $29.5$ | $4.9$ | $23.8$ | $20.2$ | $8.2$ | $4.4$ | $62.5$ | $38.5$ | $17.7$ | $23.4$ | $16.9$ | $11.7$ |
| **PaTH** | **$44.6$** | **$34.8$** | $18.7$ | **$33.8$** | $24.6$ | $16.8$ | **$11.6$** | $55.2$ | $20.8$ | $0.0$ | **$27.2$** | **$22.5$** | $14.4$ |
| **PaTH-FoX** | $42.3$ | $34.0$ | **$22.6$** | $28.6$ | **$25.6$** | **$19.2$** | $10.0$ | **$89.6$** | **$93.8$** | **$66.6$** | $23.4$ | $21.8$ | **$16.1$** |

此外，原讲义 Slide 46 还给出了 **RULER 五大子任务分解图**（覆盖 2K / 4K / 6K / 8K 序列长度），包括 **Single-NIAH（单针检索）**、**Multi-NIAH（多针检索）**、**Aggregation（聚合统计）**、**Variable Tracking（变量追踪）** 与 **Question Answering（长文问答）**：
- 原生 RoPE 在超出 4K 训练长度后几乎全线崩溃（RULER 8K 跌至 1.3，16K 归零；BABILONG 8K/16K 归零）；
- **PaTH** 在 4K/8K 区间（尤其 Variable Tracking 与 BABILONG 多跳推理）表现卓越，但在超长纯检索（如 PhoneBook 8K）上仍会受限于缺乏遗忘衰减；
- **PaTH-FoX** 结合两者优势，在 **PhoneBook（89.6 / 93.8 / 66.6）** 以及 **16K 外推长度下的 RULER（22.6）与 LongBench-E（16.1）** 全面领先。

---

## 9. 参考文献（Slides 47–48）

1. **Chen, Bo et al. (2024).** *Circuit Complexity Bounds for RoPE-based Transformer Architecture.* arXiv:2411.07602 [cs.LG]. `https://arxiv.org/abs/2411.07602`
2. **Chen, Shouyuan et al. (2023).** *Extending Context Window of Large Language Models via Positional Interpolation.* arXiv:2306.15595 [cs.CL]. `https://arxiv.org/abs/2306.15595`
3. **Merrill, William, Jackson Petty, and Ashish Sabharwal (2025).** *The Illusion of State in State-Space Models.* arXiv:2404.08819 [cs.LG]. `https://arxiv.org/abs/2404.08819`
4. **Peng, Bowen et al. (2023).** *YaRN: Efficient Context Window Extension of Large Language Models.* arXiv:2309.00071 [cs.CL]. `https://arxiv.org/abs/2309.00071`
5. **Su, Jianlin et al. (2023).** *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864 [cs.CL]. `https://arxiv.org/abs/2104.09864`
6. **Vaswani, Ashish et al. (2017 / 2023).** *Attention Is All You Need.* arXiv:1706.03762 [cs.CL]. `https://arxiv.org/abs/1706.03762`
7. **Yang, Songlin et al. (2025).** *PaTH Attention: Position Encoding via Accumulating Householder Transformations.* arXiv:2505.16381 [cs.CL]. `https://arxiv.org/abs/2505.16381`
