在 GPU MODE 的注意力算子演进路线中，Lecture 12 与 Lecture 36 解决了标准 Softmax Attention 在 SRAM 分块与 Hopper TMA/WGMMA 上的极限吞吐，Lecture 72 解决了滑动窗口与 Attention Sink 的推理显存上限；而本讲（Lecture 74）则直击注意力机制本身的**数学内核——位置编码（Positional Encoding）的表达力上限与硬件并行化设计**。Songlin Yang 通过将位置编码重构为查询与键之间的**累积状态转移矩阵乘积**，不仅从电路复杂度揭示了 RoPE 无法突破 $\mathsf{TC}^0$ 的根本瓶颈，更展示了如何借助数值线性代数中的 **WY 表示（`UT` 变换）**，将原本高度串行的非交换 Householder 矩阵连乘转化为饱和 H100 Tensor Core 的分块并行 FlashAttention Triton 内核。

---

## 1. 统一矩阵乘积框架：位置编码即状态转移算子

传统视角习惯将位置编码视为加在输入 Embedding 或 $Q/K$ 上的“坐标特征”，但从**状态空间与线性递推（State-Space / RNN）的对偶视角**看，所有主流因果注意力变体的未归一化权重都可统一表达为：

$$A_{ij} \propto \exp\!\left(\sum_{s=j+1}^{i} \log f_s \;+\; k_j^\top \left(\prod_{s=j+1}^{i} M_s\right) q_i\right), \qquad i \ge j$$

其中 $f_s \in (0, 1]$ 是步长 $s$ 的标量遗忘衰减因子，$M_s \in \mathbb{R}^{d \times d}$ 是步长 $s$ 的**状态转移矩阵（State Transition Matrix）**（约定 $i = j$ 时空乘积为 $I$、空和为 $0$）。不同位置编码方案的本质差异，完全由 $(f_s, M_s)$ 的代数结构决定：

- **NoPE**：$f_s = 1,\; M_s = I$（无任何位置/状态演化）；
- **ALiBi**：$f_s = e^{-m}$（数据无关的固定指数衰减，等价于 Logits 加性线性偏置 $-m(i-j)$），$M_s = I$；
- **FoX（Forgetting Transformer）**：$f_s = \sigma(x_s^\top w_f)$（数据依赖遗忘门），$M_s = I$；
- **RoPE**：$f_s = 1,\; M_s = R(\Theta) \in SO(2)^{d/2}$（**数据无关**、**可交换**的分块对角 $2\times 2$ 旋转矩阵）；
- **PaTH**：$f_s = 1,\; M_s = H_s = I - \beta_s w_s w_s^\top$（**数据依赖**、**非交换**的广义 Householder 反射矩阵）；
- **PaTH-FoX**：$f_s = \sigma(x_s^\top w_f),\; M_s = H_s = I - \beta_s w_s w_s^\top$（数据依赖遗忘门 + 非交换 Householder 转移）。

### 1.1 RoPE 的双重天花板：阿贝尔群 $\mathsf{TC}^0$ 与低频 OOD 相位

从群论与频域两个维度拆解 RoPE 的固有局限：

1. **阿贝尔群交换律锁死表达力在 $\mathsf{TC}^0$**：
   RoPE 的转移矩阵 $R(\Theta) = \bigoplus_{m=0}^{d/2-1} R(\theta_m)$ 属于二维旋转群的直积 $SO(2)^{d/2}$，这是一个**阿贝尔（可交换）群**，且 $R(\Theta)$ 与输入 Token $x_s$ 完全无关。因此任意区间连乘必然坍缩为标量加法：
   $$\prod_{s=j+1}^{i} R(\Theta) = R\bigl((i - j)\Theta\bigr)$$
   根据电路复杂度理论（Chen et al. 2024；Merrill et al. 2025），固定深度 Transformer 配合可交换位置转移仅能计算前缀和与计数类函数，严格落入常数深度阈值电路类 $\mathsf{TC}^0$。而五元对称群 $S_5$ 的置换复合是最小 $\mathsf{NC}^1$-完全问题——由于对换操作满足 $\text{swap}(A,B) \circ \text{swap}(B,C) \neq \text{swap}(B,C) \circ \text{swap}(A,B)$，任何可交换的转移群都无法以常数层数精确追踪任意长度的非交换状态演化（反映在代码中即多步变量赋值与控制流状态、国际象棋棋盘状态及长程实体追踪）。

2. **低频波长越界引发的长度外推崩溃**：
   对于第 $m$ 个二维子空间，角频率为 $\theta_m = \text{base}^{-2m/d}$，对应空间波长为：
   $$\lambda_m = \frac{2\pi}{\theta_m} = 2\pi \cdot \text{base}^{2m/d}$$
   当训练长度为 $L$（例如 $L=4096$，$\text{base}=10000$）时，低频通道的波长 $\lambda_m \approx 62832 \gg L$，训练期相对位置 $i-j \in [0, L-1]$ 仅覆盖了极窄的一段圆弧（$r(m) = L / \lambda_m \ll 1$）。测试长度外推至 $L' > L$ 时，低频通道的 $\cos((i-j)\theta_m)$ 进入从未见过的相位区间，导致内积分布剧烈漂移（OOD）。
   **NTK-by-parts 与 YaRN** 的工程修补策略是按周期覆盖率 $r(m) = L / \lambda_m$ 分频段处理：对已旋转多圈的高频维度（$r > \beta$）保持原频率以保留局部 $n$-gram 分辨力，对未转满一圈的低频维度（$r < \alpha$）按 $1/s = L/L'$ 线性压频，并引入熵不变温度缩放 $1/t = 0.1\ln(s) + 1$ 抵消长序列 Softmax 分布平坦化。然而，这类频域插值仅缓解 OOD 崩溃，无法赋予模型数据依赖的状态演化能力。

### 1.2 PaTH 的广义 Householder 反射：正交保范与非交换通用性

PaTH 将每一步状态转移替换为由当前 Token 动态生成的**广义 Householder 矩阵**：

$$H_t = I - \beta_t w_t w_t^\top, \qquad \|w_t\|_2 = 1, \qquad \beta_t \in (0, 2)$$

对 $H_t$ 做完整的谱分析与群论检验，即可明白为何它是状态转移算子的最优结构选择：

1. **特征值与谱范数有界性（数值稳定性根源）**：
   选取包含 $w_t$ 的一组标准正交基 $\{w_t, u_2, \dots, u_d\}$：
   - 对 $w_t$ 自身：$H_t w_t = w_t - \beta_t (w_t^\top w_t) w_t = (1 - \beta_t) w_t$，特征值为 $\lambda_1 = 1 - \beta_t$；
   - 对任意正交向量 $u_k \perp w_t$：$H_t u_k = u_k - \beta_t (w_t^\top u_k) w_t = u_k$，特征值为 $\lambda_2 = \dots = \lambda_d = 1$。

   由此立即得到 $H_t$ 的两个核心不变量：
   - **对称性**：$H_t^\top = H_t$；
   - **谱范数（最大奇异值）**：$\|H_t\|_2 = \max(1, |1 - \beta_t|)$。只要通过 $\beta_t = 2\sigma(\cdot) \in (0, 2)$ 约束门控范围，必有 $|1 - \beta_t| < 1 \implies \|H_t\|_2 = 1$。因此无论序列长度 $N$ 延展到 64K 还是 1M，连乘积的算子范数恒满足：
     $$\left\|\prod_{s=j+1}^{i} H_s\right\|_2 \le \prod_{s=j+1}^{i} \|H_s\|_2 = 1$$
     彻底杜绝了无约束稠密转移矩阵连乘导致的梯度爆炸问题！

2. **精确正交性与置换生成（$\mathsf{NC}^1$-完全性根源）**：
   计算 $H_t^\top H_t$：
   $$H_t^\top H_t = (I - \beta_t w_t w_t^\top)^2 = I - \beta_t(2 - \beta_t) w_t w_t^\top$$
   - 当 $\beta_t \to 2$ 时，$H_t^\top H_t = I$，成为**严格正交镜像反射**，完全保持向量欧氏范数不变（$\|H_t x\|_2 = \|x\|_2$）；
   - 取 $w_t = \frac{e_a - e_b}{\sqrt{2}}$、$\beta_t = 2$，则 $H_t$ 精确执行坐标对换 $\text{swap}(a, b)$；
   - 当 $w_1, w_2$ 既不平行也不正交时，
     $$H_1 H_2 - H_2 H_1 = \beta_1 \beta_2 (w_1^\top w_2)(w_1 w_2^\top - w_2 w_1^\top) \neq 0$$
     天然满足**非交换性**。更进一步，由线性代数中的 **Cartan-Dieudonné 定理**，任意 $d$ 维正交矩阵 $Q \in O(d)$ 均可表示为至多 $d$ 个 Householder 反射矩阵的乘积——这意味着 PaTH 的累积转移覆盖了整个正交群 $O(d)$（自然包含 $S_5$ 的全部置换矩阵），在 $\mathsf{AC}^0$ 归约下达到 **$\mathsf{NC}^1$-完全**。

<div class="callout" markdown="1">
<strong>工程直觉 · 为什么 $\beta_t \in (0, 2)$ 而不是标准 DeltaNet 的 $(0, 1)$？</strong><br>
早期线性注意力变体 DeltaNet（$\beta_t \in (0, 1)$）的特征值 $1 - \beta_t \in (0, 1)$ 始终为正，只能沿 $w_t$ 方向执行“部分擦除/正交投影”，无法反转符号或执行坐标对换（需要特征值 $-1$）。将 $\beta_t$ 放宽至 $(0, 2)$ 后，$1 - \beta_t$ 跨越 $(-1, 1)$：在 $\beta_t \approx 0$ 时跳过无关干扰 Token（如 FFLM 的 <code>ignore</code>），在 $\beta_t \approx 1$ 时执行定向擦除（如覆盖旧变量），在 $\beta_t \approx 2$ 时执行严格保范反射与状态置换（如 $S_5$ / $A_5$ 群运算），同时仍以 $\|H_t\|_2 \le 1$ 严守数值稳定性底线。
</div>

---

## 2. 核心推导：Chunkwise WY 表示（`UT` 变换）映射至 Tensor Core GEMM

表达力提升之后，最棘手的系统问题是**如何在 GPU 上高效训练**。若直接按定义逐时间步相乘计算 $\prod_{s=j+1}^i H_s$，会产生 $O(N)$ 强串行数据依赖，导致 H100 上 132 个 SM 和数百个 Tensor Core 处于严重饥饿状态（算术强度低至 $O(1)$ FLOP/Byte）。

PaTH 与 `fla`（Flash Linear Attention）的核心算法突破，是利用数值线性代数中用于块状 QR 分解的 **WY 表示（Compact WY / `UT` Representation）**，将任意连续 $C$ 步的串行 Householder 连乘坍缩为一次**秩-$C$ 的块级矩阵更新**，从而全部交由 Tensor Core GEMM 高吞吐执行。

### 2.1 分步归纳证明：从 $C$ 次串行反射到 $I - \tilde{W}^\top T^{-1} \tilde{W}$

考虑长度为 $C$（例如块大小 $C = 64$）的一个序列块，为符号简洁，将标量门控 $\beta_r \in (0, 2)$ 吸收进反射向量中，定义缩放反射向量：

$$\tilde{w}_r \triangleq \sqrt{\beta_r}\, w_r \in \mathbb{R}^d \implies H_r = I - \beta_r w_r w_r^\top = I - \tilde{w}_r \tilde{w}_r^\top, \qquad r = 1, 2, \dots, C$$

将这 $C$ 个行向量堆叠成矩阵 $\tilde{W} \in \mathbb{R}^{C \times d}$（第 $r$ 行为 $\tilde{w}_r^\top$）。

**定理（逆序 Householder 连乘的 Compact WY / `UT` 表示）**：
定义 $C \times C$ 单位下三角矩阵：

$$T \triangleq I_C + \text{strictLower}\!\left(\tilde{W} \tilde{W}^\top\right)$$

（若不吸收 $\sqrt{\beta_r}$，直接用单位向量矩阵 $W \in \mathbb{R}^{C \times d}$，则等价形式为 $T_{\beta} = \text{diag}(\beta_1^{-1}, \dots, \beta_C^{-1}) + \text{strictLower}(W W^\top)$，且 $I - W^\top T_{\beta}^{-1} W \equiv I - \tilde{W}^\top T^{-1} \tilde{W}$。）则块内 $C$ 个 Householder 矩阵的逆序乘积恒等于：

$$P^{\top} \triangleq H_C H_{C-1} \cdots H_1 = I_d - \tilde{W}^\top T^{-1} \tilde{W}$$

**数学归纳法严格证明**：
- **基础步（$r = 1$）**：$T_{1:1} = [1]$，显然 $H_1 = I - \tilde{w}_1 \tilde{w}_1^\top = I - \tilde{W}_{1:1}^\top T_{1:1}^{-1} \tilde{W}_{1:1}$ 成立。
- **归纳步（$r - 1 \to r$）**：假设 $H_{r-1} \cdots H_1 = I - \tilde{W}_{1:r-1}^\top T_{1:r-1}^{-1} \tilde{W}_{1:r-1}$ 成立。在左侧再乘一个 $H_r = I - \tilde{w}_r \tilde{w}_r^\top$：
  $$\begin{aligned}
  H_r (H_{r-1} \cdots H_1) &= \left(I - \tilde{w}_r \tilde{w}_r^\top\right)\left(I - \tilde{W}_{1:r-1}^\top T_{1:r-1}^{-1} \tilde{W}_{1:r-1}\right) \\
  &= I - \tilde{W}_{1:r-1}^\top T_{1:r-1}^{-1} \tilde{W}_{1:r-1} - \tilde{w}_r \tilde{w}_r^\top + \tilde{w}_r \underbrace{\left(\tilde{w}_r^\top \tilde{W}_{1:r-1}^\top\right)}_{g_r^\top \in \mathbb{R}^{1 \times (r-1)}} T_{1:r-1}^{-1} \tilde{W}_{1:r-1} \\
  &= I - \begin{bmatrix} \tilde{W}_{1:r-1}^\top & \tilde{w}_r \end{bmatrix} \underbrace{\begin{bmatrix} T_{1:r-1}^{-1} & 0 \\ -g_r^\top T_{1:r-1}^{-1} & 1 \end{bmatrix}}_{M_r} \begin{bmatrix} \tilde{W}_{1:r-1} \\ \tilde{w}_r^\top \end{bmatrix}
  \end{aligned}$$
  验证分块矩阵 $M_r$ 是否正是 $T_{1:r} = \begin{bmatrix} T_{1:r-1} & 0 \\ g_r^\top & 1 \end{bmatrix}$ 的精确逆矩阵：
  $$\begin{bmatrix} T_{1:r-1} & 0 \\ g_r^\top & 1 \end{bmatrix} \begin{bmatrix} T_{1:r-1}^{-1} & 0 \\ -g_r^\top T_{1:r-1}^{-1} & 1 \end{bmatrix} = \begin{bmatrix} I_{r-1} & 0 \\ g_r^\top T_{1:r-1}^{-1} - g_r^\top T_{1:r-1}^{-1} & 1 \end{bmatrix} = I_r$$
  由此 $M_r = T_{1:r}^{-1}$，其中 $g_r^\top = \tilde{w}_r^\top \tilde{W}_{1:r-1}^\top$ 恰好是 $\tilde{W}\tilde{W}^\top$ 第 $r$ 行的严格下三角部分！归纳证毕。

因为每个 $H_r$ 对称，对等式两边取转置，立刻得到**正序连乘积**的封闭形式：

$$P \triangleq H_1 H_2 \cdots H_C = (H_C \cdots H_2 H_1)^\top = I_d - \tilde{W}^\top \left(T^{-1}\right)^\top \tilde{W}$$

### 2.2 一石三鸟：一次下三角求逆同时导出块内前缀 $\overleftarrow{Q}$ 与块内后缀 $\overrightarrow{K}$

分块三角矩阵有一个极其优美的代数性质：对于任何下三角可逆矩阵 $T \in \mathbb{R}^{C \times C}$ 及任意连续索引区间 $[a, b] \subseteq [1, C]$，其主子矩阵的逆严格等于原逆矩阵对应位置的子块：

$$\left(T_{a:b,\, a:b}\right)^{-1} = \left(T^{-1}\right)_{a:b,\, a:b}$$

（只需将 $T$ 按 $[1:a-1,\; a:b,\; b+1:C]$ 做 $3\times 3$ 分块下三角求逆即可立证：块下三角矩阵的逆的对角块就是各对角块的逆。）

这一性质让每个块仅需计算**一次** $C \times C$ 下三角逆 $T^{-1}$（在 Triton 中只需对 $C=64$ 做一次片上极快的前代或迭代求逆），就能以纯 GEMM 一次性并行算出块内所有 Token 的查询前缀变换与键后缀变换：

1. **查询侧块内前缀变换 $\overleftarrow{Q}_{[i]}$**：
   块 $i$ 内第 $r$ 个查询需要吸收前缀 $H_1 H_2 \cdots H_r$，写成行向量形式即：
   $$\overleftarrow{q}_r^\top = \bigl((H_1 \cdots H_r) q_r\bigr)^\top = q_r^\top (H_r \cdots H_1) = q_r^\top \left(I - \tilde{W}_{1:r}^\top T_{1:r}^{-1} \tilde{W}_{1:r}\right)$$
   由于 $T^{-1}$ 本身是下三角矩阵，将 $q_r^\top \tilde{W}^\top$ 保留下三角掩码（第 $r+1 \dots C$ 列置零）后直接右乘完整的 $T^{-1}$，结果在第 $r+1 \dots C$ 列仍严格为零！因此堆叠全部 $C$ 行即得单条批量矩阵公式：
   $$\overleftarrow{Q}_{[i]} = Q_{[i]} - \text{lower}\!\left(Q_{[i]} \tilde{W}_{[i]}^\top\right) \cdot \underbrace{T_{[i]}^{-1} \tilde{W}_{[i]}}_{U_{[i]} \in \mathbb{R}^{C \times d}}$$

2. **键侧块内后缀变换 $\overrightarrow{K}_{[j]}$**：
   块 $j$ 内第 $c$ 个键需要吸收后缀 $H_{c+1} H_{c+2} \cdots H_C$，写成行向量形式即：
   $$\overrightarrow{k}_c^\top = k_c^\top \left(H_{c+1} \cdots H_C\right) = k_c^\top \left(I - \tilde{W}_{c+1:C}^\top \left(T_{c+1:C,\, c+1:C}^{-1}\right)^\top \tilde{W}_{c+1:C}\right)$$
   利用 $(T^{-1})^\top$ 是**上三角矩阵**的性质，对 $K_{[j]} \tilde{W}_{[j]}^\top$ 施加严格上三角掩码 $\text{strictUpper}$ 后再右乘 $(T_{[j]}^{-1})^\top$，索引严格局限在 $s \ge r > c$ 的后缀区域！再由 $\text{strictUpper}(K \tilde{W}^\top) = (\text{strictLower}(\tilde{W} K^\top))^\top$ 得：
   $$\overrightarrow{K}_{[j]} = K_{[j]} - \text{strictUpper}\!\left(K_{[j]} \tilde{W}_{[j]}^\top\right) \left(T_{[j]}^{-1}\right)^\top \tilde{W}_{[j]} = K_{[j]} - \left(T_{[j]}^{-1}\,\text{strictLower}\!\left(\tilde{W}_{[j]} K_{[j]}^\top\right)\right)^\top \tilde{W}_{[j]}$$
   （注：这就是原讲义 Slide 37 中键侧变换公式的精确推导，修正了幻灯片中 `strictLower(K W^T)` 的转置笔误——正确顺序为 `strictLower(W K^T)`。）

3. **块间查询演进的低秩 Tensor Core 技巧（无需物化 $d \times d$ 的 $P_{[m]}$！）**：
   在右向左扫描（$m = \text{block}(i) - 1$ 递减至 $0$）时，SRAM 中驻留的查询块 $\overleftarrow{Q}_{[i]} \in \mathbb{R}^{C \times d}$ 每跨过一个历史块 $m$，需要执行：
   $$\overleftarrow{Q}_{[i]} \leftarrow \overleftarrow{Q}_{[i]} P_{[m]}^\top = \overleftarrow{Q}_{[i]} \left(I - \tilde{W}_{[m]}^\top T_{[m]}^{-1} \tilde{W}_{[m]}\right) = \overleftarrow{Q}_{[i]} - \left(\overleftarrow{Q}_{[i]} \tilde{W}_{[m]}^\top\right) U_{[m]}$$
   其中 $U_{[m]} = T_{[m]}^{-1} \tilde{W}_{[m]} \in \mathbb{R}^{C \times d}$ 已在预处理阶段算好！
   **关键硬件收益**：
   - 当头维 $d > C$（例如 $d = 128, C = 64$）时，避免在 HBM 中存储和反复加载 $d \times d$ 稠密矩阵 $P_{[m]}$，只需加载紧凑因子 $\tilde{W}_{[m]}, U_{[m]} \in \mathbb{R}^{C \times d}$；
   - 更新操作变成两次标准 Tensor Core GEMM：一次 $(C \times d) \times (d \times C) \to (C \times C)$，一次 $(C \times C) \times (C \times d) \to (C \times d)$，彻底消除了逐元素向量访存瓶颈。

### 2.3 硬件级流水线图解：WY 分块并行 $\to$ SRAM 右向左扫描 $\to$ H100 Tensor Core

```text
====================================================================================================
  PaTH Attention 分块并行硬件流水线 (Flash Linear Attention / fla Triton Kernel on H100)
====================================================================================================

[HBM 输入张量]  Q, K, V ∈ R^(N×d),  w ∈ R^(N×d) (||w_t||=1),  β ∈ R^N  (序列划分为 M = N/C 个块)
        │
        ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1 · 块级 WY / UT 预处理核 (跨全部 M = N/C 个块完全并行，无时间步串行依赖!)                      │
│   对每个块 m ∈ {0, ..., M-1} 独立分配一个 Thread Block (CTA):                                       │
│   1. 融合缩放:   W̃[m] = sqrt(β[m]) ⊙ w[m]                                   [C × d]              │
│   2. 格拉姆矩阵: G[m] = strictLower(W̃[m] @ W̃[m]^T)                          [C × C] (TensorCore) │
│   3. 下三角求逆: T_inv[m] = (I_C + G[m])^(-1)                                [C × C] (SRAM前代)    │
│   4. WY 因子:    U[m] = T_inv[m] @ W̃[m]                                     [C × d] (TensorCore) │
│   5. 查询前缀:   Q_left[m]  = Q[m] - lower(Q[m] @ W̃[m]^T) @ U[m]            [C × d] (TensorCore) │
│   6. 键后缀:     K_right[m] = K[m] - (T_inv[m] @ strictLower(W̃[m] @ K[m]^T))^T @ W̃[m]   [C × d]  │
└───────────────────────────────────────┬──────────────────────────────────────────────────────────┘
                                        │ 写回/驻留: Q_left, K_right, W̃, U (均为 O(N·d) 显存!)
                                        ▼
┌──────────────────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 2 · FlashAttention 风格右向左扫描主核 (按查询块 i ∈ {0, ..., M-1} 并行分配 CTA)                │
│                                                                                                  │
│   [SRAM 寄存器/共享内存常驻]:  Q_cur ← Q_left[i] [C×d],   O_acc ← 0 [C×d],   m_i ← -∞, l_i ← 0    │
│                                                                                                  │
│   Step A (对角块 j = i): 块内因果注意力 (沿 C 拆分为子块 B_sub=16，同构应用局部 WY 转移 + Softmax)   │
│                                                                                                  │
│   Step B (跨块右向左扫描: for j = i - 1, i - 2, ..., 0):   <══ 反向扫描确保 Q_cur 按序右乘 P[j]^T! │
│     ┌──────────────────────────────────────────────────────────────────────────────────────────┐ │
│     │ ① TMA/异步加载: 从 HBM 预取 K_right[j], V[j], W̃[j], U[j] 到 SRAM Double Buffer             │ │
│     │ ② Logits GEMM: S_ij = Q_cur @ K_right[j]^T                  (C×d @ d×C → Tensor Core)    │ │
│     │    (若为 PaTH-FoX: 叠加块间累积 log 遗忘门偏置 g_i - g_j)                                  │ │
│     │ ③ Online Softmax: 更新 m_new, l_new, P_ij = exp(S_ij - m_new)  (SFU / CUDA Core 向量单元) │ │
│     │ ④ PV 累加 GEMM:   O_acc = rescale(O_acc) + P_ij @ V[j]      (C×C @ C×d → Tensor Core)    │ │
│     │ ⑤ 状态演进 GEMM:  A_tmp = Q_cur @ W̃[j]^T                    (C×d @ d×C → Tensor Core)    │ │
│     │                   Q_cur = Q_cur - A_tmp @ U[j]              (C×C @ C×d → Tensor Core)    │ │
│     └──────────────────────────────────────────────────────────────────────────────────────────┘ │
│                                                                                                  │
│   Step C (终态归一化): O[i] = O_acc / l_i  ──► 写回 HBM                                           │
└──────────────────────────────────────────────────────────────────────────────────────────────────┘
```

### 2.4 `fla` Triton 核函数骨架与对角块/反向传播工程细节

以下给出与 `fla`（Flash Linear Attention）设计同构的 PaTH 前向右向左扫描核心 Triton 伪代码，帮助直观映射上述公式到寄存器分块：

```python
# Triton 概念内核：PaTH Attention 跨块右向左扫描（已略去边界掩码与 PaTH-FoX 遗忘门偏置细节）
@triton.jit
def path_fwd_inter_chunk_kernel(
    Q_left_ptr, K_right_ptr, V_ptr, W_ptr, U_ptr, O_ptr, L_ptr,
    seq_len, sm_scale,
    BLOCK_C: tl.constexpr,   # 块大小 C，例如 64
    HEAD_D: tl.constexpr,    # 头维 d，例如 64 或 128
):
    # 每个 Program 处理一个查询块 i（跨 batch、head、num_chunks 完全并行）
    pid_i = tl.program_id(0)

    # 1. 将预处理后的 Q_left[i] 常驻片上寄存器 / SRAM: shape [BLOCK_C, HEAD_D]
    q_cur = tl.load(Q_left_ptr + offset_i).to(tl.bfloat16)
    m_i = tl.full([BLOCK_C], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_C], dtype=tl.float32)
    o_acc = tl.zeros([BLOCK_C, HEAD_D], dtype=tl.float32)

    # 2. 先处理对角块 j = pid_i（内部拆分为小步或采用局部 WY 因果掩码计算）
    # ... (intra-chunk causal attention updates m_i, l_i, o_acc) ...

    # 3. 核心：从右向左扫描历史块 j = pid_i - 1, pid_i - 2, ..., 0
    for j in range(pid_i - 1, -1, -1):
        k_j = tl.load(K_right_ptr + offset_j).to(tl.bfloat16)  # [BLOCK_C, HEAD_D]
        v_j = tl.load(V_ptr + offset_j).to(tl.bfloat16)        # [BLOCK_C, HEAD_D]
        w_j = tl.load(W_ptr + offset_j).to(tl.bfloat16)        # [BLOCK_C, HEAD_D]
        u_j = tl.load(U_ptr + offset_j).to(tl.bfloat16)        # [BLOCK_C, HEAD_D]

        # (a) 计算注意力分数：S_ij = Q_cur @ K_right[j]^T  (Tensor Core GEMM #1)
        qk = tl.dot(q_cur, tl.trans(k_j)) * sm_scale

        # (b) 标准 FlashAttention Online Softmax 更新
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        o_acc = o_acc * alpha[:, None]

        # (c) 输出累加：O_acc += P_ij @ V[j]  (Tensor Core GEMM #2)
        o_acc += tl.dot(p.to(tl.bfloat16), v_j)
        m_i = m_ij

        # (d) 低秩 WY 查询状态演进：Q_cur ← Q_cur - (Q_cur @ W̃[j]^T) @ U[j]
        #     (Tensor Core GEMM #3 & #4，零 d×d 稠密矩阵物化！)
        qw = tl.dot(q_cur, tl.trans(w_j))                      # [BLOCK_C, BLOCK_C]
        q_cur = (q_cur - tl.dot(qw.to(tl.bfloat16), u_j)).to(tl.bfloat16)

    # 4. 最终归一化写回 HBM
    o_final = o_acc / l_i[:, None]
    tl.store(O_ptr + offset_i, o_final.to(tl.bfloat16))
    tl.store(L_ptr + offset_l_i, m_i + tl.log(l_i))
```

<div class="callout" markdown="1">
<strong>核函数工程深水区 · 块内对角线（Intra-Chunk）与反向传播重计算陷阱</strong><br>
1. <strong>为什么块内对角线不能直接用 <code>Q_left[i] @ K_right[i]^T</code>？</strong><br>
对于同一块内的 $r \ge c$，目标分数是 $k_c^\top (H_{c+1}\cdots H_r) q_r$；而 $\overrightarrow{k}_c^\top \overleftarrow{q}_r = k_c^\top (H_{c+1}\cdots H_C)(H_1\cdots H_r) q_r$，中间多出了无意义的 $(H_{r+1}\cdots H_C)(H_1\cdots H_c)$！仅当 $\beta_t \equiv 2$（严格正交可逆）时才有 $H_{c+1}\cdots H_r = (H_1\cdots H_c)^{-1}(H_1\cdots H_r)$；但 PaTH 允许 $\beta_t \in (0, 2)$（$H_t$ 在 $\beta_t=1$ 时奇异不可逆），因此对角块必须通过<strong>二级微块切分（Sub-chunking，如 $C=64$ 切为 4 个 $16\times 16$ 微块）</strong>：跨微块继续复用上述右向左 WY 扫描，微块内部（仅 $16\times 16$）再直接处理，保证数值绝对稳定且对任意 $\beta_t \in (0, 2)$ 精确成立。<br>
2. <strong>反向传播的双向状态演进</strong>：<br>
与 FlashAttention 类似，反向传播不存 $O(N^2)$ 注意力矩阵，而是重计算 `qk`；同时为了计算 $\partial \mathcal{L} / \partial W_{[j]}$ 与 $\partial \mathcal{L} / \partial U_{[j]}$，需要在反向扫描中同步维护上游梯度 $d\overleftarrow{Q}$ 的反演传播，并通过 $dT^{-1} = -T^{-1} (dT) T^{-1}$ 将梯度精确回传至原始 $(w_t, \beta_t)$。
</div>

---

## 3. 全景架构对比：PaTH vs RoPE / FoX / DeltaNet / Mamba-2 / Gated DeltaNet

将本讲涉及的 7 种主流序列建模架构置于同一硬件与算法坐标系下进行系统对比（设序列长度 $N$，头维 $d$，分块大小 $C$）：

| 架构 | 状态转移算子 $M_t$ / 衰减 $f_t$ | 表达力与电路复杂度 | 推理状态 / KV Cache 显存 | 训练核函数复杂度与算术强度 | 长上下文外推特性 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RoPE Transformer** | $M_t = R(\Theta)$（数据无关、可交换）、$f_t = 1$ | $\mathsf{TC}^0$（无法解 $S_5$/FFLM） | $O(N d)$ 只读追加（Append-only） | $O(N^2 d)$，FlashAttention 极高 AI（2 次 GEMM/块） | 超过训练长度即崩溃，需 YaRN 频域修补 |
| **FoX (Forgetting Transformer)** | $M_t = I$、$f_t \in (0, 1]$（数据依赖） | $\mathsf{TC}^0$（无非交换状态追踪） | $O(N d)$ 只读追加 + 标量前缀和 | $O(N^2 d)$，与 FlashAttention 几乎零额外开销 | 极佳的遗忘衰减外推，但状态追踪弱 |
| **PaTH Attention** | $M_t = I - \beta_t w_t w_t^\top$（非交换）、$f_t = 1$ | **$\mathsf{NC}^1$-complete**（可证明解 FFLM/$S_5$） | $O(N d)$，每步需**原位更新**历史 $K$ | $O(N^2 d)$，WY 分块后每块 4 次 GEMM（~2× 计算，仍 Compute-Bound） | 变量追踪/多跳推理极强；无衰减时超长纯检索（如 PhoneBook 8K）略降 |
| **PaTH-FoX** | $M_t = I - \beta_t w_t w_t^\top$ + $f_t \in (0, 1]$ | **$\mathsf{NC}^1$-complete** + 动态遗忘 | $O(N d)$，原位更新 $K$ + 标量门 | $O(N^2 d)$，同 PaTH（加性 $\log f$ 偏置几乎免费） | **全场景最优**：64K 外推 PPL 最低，PhoneBook/RULER 16K 全面领跑 |
| **Mamba-2 (SSD)** | $M_t = \alpha_t I$（标量/对角衰减） | $\mathsf{TC}^0$（固定状态压缩，检索受限） | **$O(d^2)$ 常数显存** | $O(N d^2 + N C d)$，Chunkwise SSD 极高吞吐 | 外推平滑，但精准长程逐字检索（NIAH/PhoneBook）弱于 Softmax |
| **DeltaNet** | $M_t = I - \beta_t w_t w_t^\top$（无 Softmax，线性记忆） | 强状态追踪（$\beta \in (0,2)$ 达 $\mathsf{NC}^1$），受限于固定记忆容量 | **$O(d^2)$ 常数显存** | $O(N d^2 + N C d)$，WY 分块并行（`fla` 同源算法） | 状态追踪好，但缺乏 Softmax 精准检索与显式遗忘门 |
| **Gated DeltaNet** | $M_t = \alpha_t (I - \beta_t w_t w_t^\top)$（线性记忆） | 强状态追踪 + 动态遗忘，受限于固定状态维度 | **$O(d^2)$ 常数显存** | $O(N d^2 + N C d)$，WY 分块并行 | 综合表现最强的纯线性 RNN，但精准检索仍逊于带 Softmax 的 PaTH-FoX |

<div class="callout" markdown="1">
<strong>系统权衡 · Prefill 算力饱和 vs Decode 阶段原位 KV 更新的带宽代价</strong><br>
在 <strong>Prefill / 训练阶段</strong>，PaTH 的 WY 分块算法完美契合 H100 Tensor Core：每个 KV 块循环内仅比标准 FlashAttention 多出两次小矩阵 GEMM（<code>Q_cur @ W^T</code> 与 <code>tmp @ U</code>），整体仍牢牢处于 Compute-Bound 区域，且无需像朴素方法那样产生 $O(N)$ 串行停顿。<br>
但在 <strong>自回归 Decode 阶段</strong>（尤其是 $B=1$ 长上下文推理），原位键更新 $K_{\text{cache}}^{(t)} \leftarrow K_{\text{cache}}^{(t-1)} - \beta_t (K_{\text{cache}}^{(t-1)} w_t) w_t^\top$ 引入了一个微妙的系统权衡：标准 RoPE Decode 只需对历史 KV Cache 做<strong>只读（Read-only）</strong>流式扫描（读取 $K, V$），而 PaTH 的原位更新必须把修改后的全部历史 $K$ <strong>写回 HBM（Read-Modify-Write）</strong>，使 $K$ 缓存的 HBM 流量翻倍！同时，由于历史 $K$ 随新 Token 演化，跨请求的 <strong>Prefix Caching（前缀共享，如 SGLang RadixAttention）</strong> 在分叉点之后无法直接共享同一份已演化的 $K$ 物理页，需要在分叉前采用 Copy-on-Write 或与延迟块更新结合的推理引擎适配。
</div>

---

## 4. 深度推导与工程自测题

{% details 自测题 1：为什么 PaTH 严格要求 $\beta_t \in (0, 2)$？如果 $\beta_t > 2$ 或 $\beta_t < 0$，长序列训练会发生什么？ %}
**问题**：设 $H_t = I - \beta_t w_t w_t^\top$，其中 $\|w_t\|_2 = 1$。请计算 $H_t$ 的全部特征值、行列式 $\det(H_t)$ 以及谱范数 $\|H_t\|_2$，并分析 $\beta_t = 2.1$ 在 $L = 4096$ 序列上的数值后果。

**完整解答**：
1. **特征值分解**：构造以 $w_t$ 为第一列的正交基 $Q = [w_t, u_2, \dots, u_d]$。在基 $Q$ 下：
   $$Q^\top H_t Q = \text{diag}(1 - \beta_t, 1, 1, \dots, 1)$$
   因此 $H_t$ 有一个特征值 $\lambda_1 = 1 - \beta_t$ 与 $d - 1$ 个重数为 $d-1$ 的特征值 $1$。
2. **行列式**：
   $$\det(H_t) = 1 - \beta_t$$
   - 当 $\beta_t = 0$ 时，$\det(H_t) = 1$（恒等变换）；
   - 当 $\beta_t = 1$ 时，$\det(H_t) = 0$（矩阵奇异不可逆，沿 $w_t$ 方向彻底擦除信息）；
   - 当 $\beta_t = 2$ 时，$\det(H_t) = -1$（正交镜像反射，保距且改变手性）。
3. **谱范数与长序列稳定性**：
   $$\|H_t\|_2 = \max(1, |1 - \beta_t|)$$
   - 当且仅当 $\beta_t \in [0, 2]$ 时，$|1 - \beta_t| \le 1 \implies \|H_t\|_2 = 1$，任意长连乘积满足 $\|\prod_{s=j+1}^i H_s\|_2 \le 1$，前向激活与反向梯度均严格有界。
   - 若 $\beta_t = 2.1$（或 $\beta_t = -0.1$），则 $|1 - \beta_t| = 1.1 > 1$。当相邻若干步的 $w_t$ 方向存在相干性时，特征值沿该方向按 $1.1^k$ 指数放大：在 $k = 500$ 步后放大倍数可达 $1.1^{500} \approx 4.97 \times 10^{20}$，在 BF16/FP16（最大值 $\sim 3.4\times 10^{38}$ / $65504$）下瞬间触发 `Inf/NaN` 溢出与梯度爆炸。因此在实现中必须通过 `beta = 2.0 * sigmoid(proj(x))` 将其严格锁定在 $(0, 2)$ 开区间内。
{% enddetails %}

{% details 自测题 2：在 Triton Kernel 中，显式物化 $P_{[m]} \in \mathbb{R}^{d \times d}$ vs 保持低秩因子 $(\tilde{W}_{[m]}, U_{[m]}) \in \mathbb{R}^{C \times d}$ 的 FLOPs 与 HBM 访存定量对比 %}
**问题**：设注意力头维 $d = 128$，分块大小 $C = 64$，数据类型为 BF16（每元素 2 Bytes）。在右向左扫描的每一步迭代 $j$ 中，比较两种实现方式执行查询演进 $\overleftarrow{Q}_{[i]} \leftarrow \overleftarrow{Q}_{[i]} P_{[j]}^\top$ 的：
1. 每步额外 HBM 读取字节数；
2. 每步额外 Tensor Core FLOPs；
3. 当 $d = 64, C = 64$ 时，两者孰优孰劣？

**完整解答**：
查询块 $\overleftarrow{Q}_{[i]}$ 的形状为 $C \times d$。

1. **方案 A：显式物化稠密矩阵 $P_{[j]} \in \mathbb{R}^{d \times d}$**
   - **HBM 读取量**：加载 $P_{[j]}$ 需读取 $d^2 \times 2\text{ B}$。当 $d = 128$ 时，为 $128^2 \times 2 = \mathbf{32\text{ KB}}$。
   - **FLOPs**：计算 $(C \times d) \times (d \times d)$ 需 $2 C d^2$ FLOPs。当 $C=64, d=128$ 时，为 $2 \times 64 \times 128^2 = \mathbf{2.097\text{ MFLOPs}}$。

2. **方案 B：保持低秩 WY 因子 $(\tilde{W}_{[j]}, U_{[j]}) \in \mathbb{R}^{C \times d}$**
   - **HBM 读取量**：加载 $\tilde{W}_{[j]}$ 与 $U_{[j]}$ 共需 $2 \cdot (C d) \times 2\text{ B} = 4 C d\text{ B}$。当 $C=64, d=128$ 时，为 $4 \times 64 \times 128 = \mathbf{32\text{ KB}}$（与方案 A 持平；若 $C = 32, d = 128$ 则仅需 $16\text{ KB}$，省一半 HBM 带宽与 SRAM 空间！）。
   - **FLOPs**：两步低秩 GEMM 分别为 $(C \times d)(d \times C)$ 和 $(C \times C)(C \times d)$，总计 $2 C^2 d + 2 C^2 d = 4 C^2 d$ FLOPs。当 $C=64, d=128$ 时，为 $4 \times 64^2 \times 128 = \mathbf{2.097\text{ MFLOPs}}$。
   - **比较临界点**：方案 B 的 FLOPs 与 HBM 流量均比方案 A 缩放了 $\dfrac{2C}{d}$ 倍！
     - 当 $d > 2C$（例如 $d = 128, C = 32$ 或 $d = 256, C = 64$）：**方案 B（低秩 WY 因子）全面胜出**，同时省 HBM 带宽、省 SRAM 空间且省 Tensor Core FLOPs；
     - 当 $d = 64, C = 64$（即 $2C > d$）：方案 A 的 $P_{[j]}$ 仅占 $64^2 \times 2 = 8\text{ KB}$ 且仅需 $2 C d^2 = 0.524\text{ MFLOPs}$，而方案 B 占 $16\text{ KB}$ 且需 $4 C^2 d = 1.049\text{ MFLOPs}$！此时若头维较小（$d = 64$，正是本讲 760M 实验的配置！），在预处理阶段直接物化紧凑的 $64\times 64$ 矩阵 $P_{[j]}$ 反而在 FLOPs 和 HBM 流量上各节省 **2×**，这也是原讲义 Slide 38 伪代码直接写出 `Load P_[j]` 并执行 `Q_[i] ← Q_[i] P_[j]^T` 的精准硬件考量！
{% enddetails %}

{% details 自测题 3：自回归 Decode 阶段原位更新 KV Cache 的 HBM 带宽膨胀与“块级延迟更新”优化 %}
**问题**：考虑 $B = 1$ 的长上下文自回归解码，历史上下文长度 $L = 32768$，采用 BF16 存储每头的 $K, V \in \mathbb{R}^{L \times d}$。
1. 在单步 Decode 中，标准 RoPE Attention 与 PaTH 原位键更新（$K^{(t)} \leftarrow K^{(t-1)} - \beta_t (K^{(t-1)} w_t) w_t^\top$）各自的 HBM 总读写流量是多少（以 $L d$ 元素计）？带宽开销增加了多少？
2. 如果允许牺牲极小的额外缓存（存储最近 $B_{\text{lazy}} = 64$ 步的 $(w_s, \beta_s)$），如何设计**块级延迟更新（Chunked Lazy Update）**将 PaTH Decode 的 HBM 写回流量分摊降低 $64\times$？

**完整解答**：
1. **HBM 流量定量对比**：
   - **标准 RoPE Decode**：读取历史 $K$（$L d$ 元素）和历史 $V$（$L d$ 元素），向 Cache 追加 1 个新 $(k_t, v_t)$（可忽略）。总流量 $\approx \mathbf{2 L d}$ 元素（$4 L d$ Bytes）。
   - **朴素融合原位更新 PaTH Decode**：可以在同一个 FlashDecoding 风格核函数中将 $K$ 更新与 Attention Score 计算**融合**（读入一次 $k_i^{(t-1)}$ 到寄存器，立即算 $k_i^{(t)} = k_i^{(t-1)} - \beta_t (w_t^\top k_i^{(t-1)}) w_t$，用更新后的 $k_i^{(t)}$ 直接算 $(k_i^{(t)})^\top q_t$，同时把 $k_i^{(t)}$ 写回 HBM）。
     - 若融合执行：读取 $K$（$L d$）+ 读取 $V$（$L d$）+ **写回更新后的 $K$（$L d$）** = $\mathbf{3 L d}$ 元素（较 RoPE 增加 **$1.5\times$** 流量）；
     - 若未融合（拆成更新 Kernel + Attention Kernel 两次启动）：更新核读写 $K$ 占 $2 L d$，Attention 核再读 $K, V$ 占 $2 L d$，总计 $\mathbf{4 L d}$ 元素（较 RoPE 增加 **$2.0\times$** 流量）。

2. **块级延迟更新（Chunked Lazy Update）设计**：
   - 在解码步 $t$ 尚未凑满 $B_{\text{lazy}} = 64$ 步时，**完全不修改历史 HBM 中的 $K_{\text{cache}}$**！
   - 仅将最近 $r \in [1, 63]$ 步的新向量 $(w_{t_0+1}, \dots, w_{t_0+r})$ 与 $\beta$ 保存在极小的片上/L2 缓冲区中（仅占 $64 \times d \times 2\text{ B} \approx 8\text{–}16\text{ KB}$）。
   - 在每步生成时，用这 $r$ 个小向量实时计算一个极小的反向变换施加在**单个查询向量 $q_t$** 上：
     $$\tilde{q}_t = (H_{t_0+1} H_{t_0+2} \cdots H_{t_0+r})\, q_t$$
     由于 $q_t$ 只是单个向量，对其连续做 $r < 64$ 次秩-1 反射仅需 $O(r d)$ 寄存器运算（纳秒级，零 HBM 访问）！随后直接拿 $\tilde{q}_t$ 对**只读**的历史 $K_{\text{cache}}$ 执行标准 FlashDecoding（流量降回 **$2 L d$**，与 RoPE 完全一致！仅对缓冲区内最近 $r$ 个 Token 单独计算精确后缀）。
   - 每逢解码满 $B_{\text{lazy}} = 64$ 步，将这 64 步打包成一个 WY 块 $P_{\text{chunk}} = I - \tilde{W}^\top T^{-1} \tilde{W}$，用一次高算术强度的 Tensor Core GEMM 批量原位刷新历史 $K_{\text{cache}}$ 并清空缓冲区。
   - **摊销收益**：原位写回的 $L d$ HBM 写流量被均摊到 64 步中，每步平均 HBM 流量从 $3 L d$ 骤降至 $(2 + 1/64) L d \approx \mathbf{2.016 L d}$——几乎完全抹平了 PaTH 推理期的 HBM 带宽开销！
{% enddetails %}
