本精学指南面向大模型推理系统工程师与底层核函数开发者，对 **GPU MODE Lecture 72（Guangxuan Xiao: StreamingLLM & Efficient Long-Context Modeling）** 进行严格的数学推导、硬件访存建模与系统实现拆解。我们将从 Softmax 单纯形约束出发严格证明 **Attention Sink** 的成因与驱逐崩溃机制，完整推导 **RoPE 缓存内位置重映射（Cache-Position Shifting）** 的群同态旋转算子，并通过 H100 HBM3 屋顶线模型定量对比 **Full Attention**、**StreamingLLM** 与 **DuoAttention** 的显存占用与解码带宽收益。

---

## 一、长上下文推理系统定位：从计算墙到解码带宽墙

在 GPU MODE 的长上下文专题脉络中，不同技术解决的是完全正交的硬件物理瓶颈：

| 课程与技术 | 解决的核心硬件瓶颈 | 显存复杂度（序列长 $N$） | 解码单步 HBM KV 读取量 | 能否精确检索任意历史位置 |
| :--- | :--- | :---: | :---: | :---: |
| **L12 FlashAttention** | 消除注意力分数矩阵 $N \times N$ 的 HBM 物化（Prefill 计算与中间激活墙） | $O(N)$（KV 仍全量保存） | $O(N)$ | 是 |
| **L13 Ring Attention** | 单卡 HBM 容量不足，将全量 KV 按序列维切分到多张 GPU 并隐藏通信 | $O(N / P)$ 每卡 | $O(N / P)$ 每卡 | 是 |
| **L72 StreamingLLM** | 单卡自回归解码的 KV 显存膨胀与超预训练窗口长度外推崩溃 | **$O(S + W) = O(1)$** | **$O(S + W) = O(1)$** | 否（中间已驱逐 token 不可检索） |
| **L72 DuoAttention** | 按注意力头功能分化切分 Full KV（Retrieval Heads）与常驻窗口 KV（Streaming Heads） | **$O(r N + (1-r)(S+W))$** | **$O(r N + (1-r)(S+W))$** | **是（无损保留长程检索精度）** |

自回归解码阶段每次仅输入 1 个新 token（$Q \in \mathbb{R}^{1 \times d}$），其算术强度极低（$\text{AI} \approx 1\text{–}2\text{ FLOP/byte}$，远低于 H100 FP16 屋顶线拐点 $\sim 295\text{ FLOP/byte}$），因此解码延迟几乎**完全由从 HBM 读取模型权重与历史 KV Cache 的字节数决定**。当序列长度 $N$ 达到数万至数百万 token 时，KV Cache 读取量迅速压倒模型权重读取量，成为决定 Token-to-Token 延迟（TPOT）与最大并发批大小（Batch Size）的第一瓶颈。

---

## 二、形式化数学证明：为什么标准 Softmax 必然诱发 Attention Sink？

### 2.1 单纯形约束与“零更新（No-Op）”最优化问题

考虑第 $l$ 层第 $h$ 个因果自注意力头在位置 $i$ 的前向计算。令未归一化注意力 logits 为 $s_{i,j} = \frac{q_i^\top k_j}{\sqrt{d}}$（$1 \le j \le i$），则注意力权重向量 $\boldsymbol{\alpha}_i = (\alpha_{i,1}, \dots, \alpha_{i,i})$ 必须严格落在概率单纯形 $\Delta^{i-1}$ 上：

$$\alpha_{i,j} = \frac{\exp(s_{i,j})}{\sum_{m=1}^{i} \exp(s_{i,m})}, \qquad \sum_{j=1}^{i} \alpha_{i,j} = 1, \quad \alpha_{i,j} > 0$$

注意力输出为值向量的凸组合 $o_i = \sum_{j=1}^{i} \alpha_{i,j} v_j$，随后经输出投影 $W_O$ 加回残差流 $x_i \leftarrow x_i + W_O o_i$。

现在考虑一种在深层 Transformer 中极高频出现的场景（**零相关性 / No-Op 状态**）：对于当前查询 $q_i$，历史上下文中**不存在任何需要融合的强相关特征**，最优的注意力残差更新应接近零向量（$o_i^* \approx \mathbf{0}$）。然而，由于单纯形约束 $\sum_{j=1}^{i} \alpha_{i,j} = 1$ 禁止模型令所有 $\alpha_{i,j} = 0$，梯度下降被迫求解如下受限最小化问题：

$$\min_{\boldsymbol{\alpha}_i \in \Delta^{i-1}} \left\| \sum_{j=1}^{i} \alpha_{i,j} v_j \right\|_2^2$$

为了在不依赖具体输入内容的前提下稳定实现 $o_i \approx \mathbf{0}$，模型必须满足两个协同条件：
1. **存在至少一个全局可见的锚点位置 $j_0$**，其值向量范数被压制到接近零（$\|v_{j_0}\|_2 \approx 0$，或与残差投影零空间对齐 $W_O v_{j_0} \approx \mathbf{0}$）；
2. **该锚点位置的键向量 $k_{j_0}$ 在特征空间中具有高幅值对齐方向**，使得任意处于 No-Op 状态的查询 $q_i$ 都能轻易产生显著大于背景噪声的 logit（$q_i^\top k_{j_0} \gg q_i^\top k_j,\; \forall j \ne j_0$），从而将绝大部分概率质量（如 $70\%\text{–}95\%$）安全倾倒至位置 $j_0$。

### 2.2 因果可见性不对称性：为什么必然收敛到序列起始 1–4 个 Token？

在长度为 $T$ 的自回归训练序列中，任意位置 $j \in \{1, \dots, T\}$ 被后续查询看到的概率（即参与梯度更新的因果可见频次比例）为：

$$P(\text{token } j \text{ visible to } q_i) = \frac{T - j + 1}{T}$$

- 位置 $j = 1$ 的可见率为 **$100\%$**，对所有 $i \in \{1, \dots, T\}$ 均可见；
- 位置 $j = 2, 3, 4$ 的可见率同样逼近 $100\%$；
- 中间位置（如 $j = T/2$）仅对后半段序列可见，且在不同样本中携带完全随机的语义内容。

因此，在跨数万亿 token 的自回归预训练中，**仅有起始位置 $j \in \{1, \dots, S\}$ 具备成为全局确定性汇聚点的几何前提**。梯度下降会沿着以下正反馈闭环不断强化早期 token 的汇聚属性：

$$\text{高因果可见率} \;\Longrightarrow\; \text{接收最多 No-Op 梯度压制 } \|v_{\text{sink}}\| \to 0 \;\Longrightarrow\; \text{进一步吸引更多查询抬高 } q^\top k_{\text{sink}} \;\Longrightarrow\; \text{形成巨大 Key 离群范数}$$

这同时从数学上完美解释了 Slide 14 的核心实证结论：**即使把序列最开头换成四个毫无语义的换行符 `"\n\n\n\n"`，只要它们占据位置 $0\text{–}3$，底层位置编码与深层投影权重依然会将其映射为有效的低范数 Value、高内积 Key 汇聚点**，因此完全可以恢复困惑度——这是纯粹的**位置-可见性机制**，与词元语义无关。

### 2.3 定量推导：驱逐 Sink Token 为何导致 PPL 从 5.4 飙升至 5158？

设第 $i$ 步在完整上下文下，Sink 集合 $\mathcal{S}$ 吸收的总注意力质量为 $p_S = \sum_{j \in \mathcal{S}} \alpha_{i,j} \in (0, 1)$，其余普通上下文集合 $\mathcal{R}$ 的总注意力质量为 $1 - p_S$。原始注意力输出可写为：

$$o_i^{\text{orig}} = \underbrace{\sum_{j \in \mathcal{S}} \alpha_{i,j} v_j}_{\approx\,\mathbf{0}\ (\text{因 } \|v_j\| \approx 0)} + \sum_{j \in \mathcal{R}} \alpha_{i,j} v_j \approx \sum_{j \in \mathcal{R}} \alpha_{i,j} v_j$$

当朴素滑动窗口（Window Attention）将 $\mathcal{S}$ 驱逐出 KV Cache 后，Softmax 分母 $Z_i = \sum_{m \in \mathcal{S} \cup \mathcal{R}} e^{s_{i,m}}$ 瞬间缩水为 $Z_i' = \sum_{m \in \mathcal{R}} e^{s_{i,m}} = (1 - p_S) Z_i$。于是剩余所有非 Sink token 的归一化权重被**整体放大 $\frac{1}{1 - p_S}$ 倍**：

$$\alpha_{i,j}^{\text{evict}} = \frac{e^{s_{i,j}}}{Z_i'} = \frac{\alpha_{i,j}}{1 - p_S}, \qquad \forall j \in \mathcal{R}$$

对应的注意力输出变为：

$$o_i^{\text{evict}} = \sum_{j \in \mathcal{R}} \alpha_{i,j}^{\text{evict}} v_j = \frac{1}{1 - p_S} \sum_{j \in \mathcal{R}} \alpha_{i,j} v_j \approx \frac{1}{1 - p_S} o_i^{\text{orig}}$$

一旦某个深层注意力头原本处于近似 No-Op 状态（例如 $p_S = 0.90$ 或 $0.95$），驱逐 Sink 会瞬间将其残差注入幅度**强制放大 $10\times$ 至 $20\times$**！原本被 Sink 吸收抑制掉的背景噪声值向量被成倍放大后注入残差流，逐层穿透 LayerNorm/RMSNorm 与 SwiGLU 非线性层，导致深层隐藏状态完全偏离训练分布，最终体现为困惑度从 `5.40` 垂直爆炸至 `5158`。

### 2.4 Softmax-Off-By-One 与专用可学习 Sink 的数学等价性

若在预训练架构中为每个注意力头显式添加一个**可学习标量 Sink Logit $s_0^{(l,h)}$**（且其隐式对应值向量恒为 $v_0 = \mathbf{0}$，即 OpenAI GPT-OSS 的每头单 Sink 设计与 Softmax-off-by-one 的广义形式），则注意力计算改写为：

$$\tilde{\alpha}_{i,j} = \frac{\exp(s_{i,j})}{\exp\!\big(s_0^{(l,h)}\big) + \sum_{m=1}^{i} \exp(s_{i,m})}, \qquad o_i = \sum_{j=1}^{i} \tilde{\alpha}_{i,j} v_j$$

此时真实 token 上的注意力权重之和不再受限于等于 1，而是松弛为不等式约束：

$$\sum_{j=1}^{i} \tilde{\alpha}_{i,j} = 1 - \frac{\exp(s_0^{(l,h)})}{\exp(s_0^{(l,h)}) + \sum_{m=1}^{i} \exp(s_{i,m})} \le 1$$

<div class="callout" markdown="1">
**系统与量化工程启示（为什么 GPT-OSS 与 Slide 21 强调 Sink 利于量化）**：在未配备专用 Sink 的标准 Transformer 中，模型被迫把某些真实起始 token 的隐藏激活与 Key 向量推向极端的通道离群值（Massive Activations / Outlier Channels），以保证在任意查询下都能压过其他 token 的点积。这些高达正常值 $100\times$ 以上的离群值会严重拉大 INT8/FP8/INT4 量化时的动态范围（Dynamic Range），导致其余正常通道的量化步长过粗、精度大幅下降。引入独立的 `<sink>` token（Slide 21）或每头可学习标量 sink $s_0^{(l,h)}$（GPT-OSS，Slide 2）后，模型无需在真实激活张量中制造极端离群通道，从而同时收获**单 Sink 流式稳定、训练收敛平滑与低比特量化误差锐减**三重红利。
</div>

---

## 三、RoPE 缓存内位置重映射（Cache-Position Shifting）的严格推导

### 3.1 RoPE 的 $SO(2)$ 分块旋转矩阵与相对距离恒等式

对于隐藏维度为 $d$（偶数）的查询向量 $q$ 与键向量 $k$，旋转位置编码（RoPE）将相邻两维视作二维旋转平面，在绝对位置 $p$ 施加分块对角正交矩阵 $R_{\Theta, p} \in \mathbb{R}^{d \times d}$：

$$R_{\Theta, p} = \mathrm{diag}\!\left(R_{\Theta, p}^{(0)},\; R_{\Theta, p}^{(1)},\; \dots,\; R_{\Theta, p}^{(d/2 - 1)}\right), \qquad R_{\Theta, p}^{(m)} = \begin{pmatrix} \cos(p\theta_m) & -\sin(p\theta_m) \\ \sin(p\theta_m) & \cos(p\theta_m) \end{pmatrix}$$

其中角频率按几何级数衰减 $\theta_m = b^{-2m/d}$（Llama-2 中底数 $b = 10000$）。利用二维旋转群 $SO(2)$ 的正交性 $(R_{\Theta, p})^\top = R_{\Theta, -p}$ 与加法群同态性 $R_{\Theta, a} R_{\Theta, b} = R_{\Theta, a + b}$，查询与键的内积仅依赖于二者的**相对位置差**：

$$\left(R_{\Theta, p_q} q\right)^\top \left(R_{\Theta, p_k} k\right) = q^\top R_{\Theta, p_q}^\top R_{\Theta, p_k} k = q^\top R_{\Theta, p_k - p_q} k$$

### 3.2 为什么保留原始全局位置会导致外推崩溃？

假设模型预训练窗口为 $L_{\text{train}} = 4096$，StreamingLLM 缓存大小为 $L = S + W = 4 + 1020 = 1024$。如果在生成到第 $T = 100{,}000$ 个 token 时，依然按照**原始文本全局位置**编码：
- Sink token 的键位置为 $p_k \in \{0, 1, 2, 3\}$；
- 当前查询位置为 $p_q = 100{,}000$；
- 二者之间的相对位置差达到 $\Delta p = p_q - p_k = 100{,}000 \gg L_{\text{train}} = 4096$！

对于低频旋转维度（$\theta_m \approx 10^{-4}$），$p \theta_m$ 在预训练期间从未超过 $4096 \times 10^{-4} \approx 0.41\text{ rad}$，而在 $T = 100{,}000$ 时旋转角跃升至 $10\text{ rad}$，彻底脱离训练期见过的相位分布（Out-of-Distribution Phase Extrapolation），导致查询 $q_T$ 无法再与 Sink Key 产生正确的内积对齐，即使 Sink KV 留在显存中也会失效。

### 3.3 两种等价的缓存内位置重分配实现（Pre-RoPE vs 增量 Post-RoPE 旋转）

StreamingLLM 的解决方案是将注意力计算中的所有位置索引替换为**缓存槽位索引** $c \in \{0, 1, \dots, S + W - 1\}$：
- 前 $S$ 个 Attention Sink 固定占据槽位 $c \in \{0, 1, \dots, S - 1\}$；
- 最近 $W$ 个滑动窗口 token 始终占据连续槽位 $c \in \{S, S + 1, \dots, S + W - 1\}$；
- 当前最新查询 $q_t$ 始终处于末尾槽位 $c_q = S + W - 1$（缓存未满时为 $t$）。

于是对于任意无限长度 $T \to \infty$，任意一对 $(q, k)$ 的有效相对距离恒满足：

$$0 \le c_q - c_k \le S + W - 1 \le L_{\text{train}}$$

所有 RoPE 相位角 $100\%$ 严格锁定在预训练分布区间内！在推理引擎中，存在两种**数学完全等价**的 GPU 核函数实现路径：

#### 实现路径 A：缓存 Pre-RoPE Key，前向按缓存索引实时旋转
在写入 KV Cache 时直接保存未施加 RoPE 的原始键张量 $k^{\text{raw}}$。每次解码步从缓存取出 $K^{\text{raw}} \in \mathbb{R}^{L \times d}$ 后，使用固定缓存位置表 `[0, 1, ..., L-1]` 施加旋转：

$$\tilde{k}_c = R_{\Theta, c}\, k_c^{\text{raw}}, \qquad \tilde{q} = R_{\Theta, L-1}\, q^{\text{raw}}$$

- **优点**：实现最直观（`mit-han-lab/streaming-llm` 官方 PyTorch 演示版采用此路径），对任意步长驱逐（如批量 prefill/驱逐）均无需额外维护状态。
- **缺点**：每个解码步需对全部 $L$ 个缓存 Key 重新执行一次 RoPE 旋转（虽然可以融合进 FlashDecoding 的 SRAM 加载阶段实现零额外 HBM 写回，但会增加每步的 `cos/sin` 乘加指令数）。

#### 实现路径 B：缓存 Post-RoPE Key + 驱逐时施加增量反向旋转（Group Homomorphism Shift）
利用 $SO(2)$ 的加法群同态性质：当缓存已满且有 $\Delta$ 个旧窗口 token 被驱逐（单步解码时 $\Delta = 1$）时，原本位于槽位 $c$ 的窗口 Key 移动至新槽位 $c - \Delta$，其新的旋转后键向量无需重算原始 $k^{\text{raw}}$，只需对已旋转的 $\tilde{k}_c$ 左乘一个**常角反向旋转矩阵** $R_{\Theta, -\Delta}$：

$$\tilde{k}_{c - \Delta} = R_{\Theta, c - \Delta}\, k^{\text{raw}} = R_{\Theta, -\Delta} \left(R_{\Theta, c}\, k^{\text{raw}}\right) = R_{\Theta, -\Delta}\, \tilde{k}_c$$

具体到每对二维分量 $(x_{2m}, x_{2m+1})$（以单步解码 $\Delta = 1$ 为例，其中 $\cos(-\theta_m) = \cos\theta_m$，$\sin(-\theta_m) = -\sin\theta_m$）：

$$\begin{pmatrix} x'_{2m} \\ x'_{2m+1} \end{pmatrix} = \begin{pmatrix} \cos\theta_m & \sin\theta_m \\ -\sin\theta_m & \cos\theta_m \end{pmatrix} \begin{pmatrix} x_{2m} \\ x_{2m+1} \end{pmatrix}$$

- **Sink 槽位 $0 \dots S-1$ 完全不动**（零访存、零算力开销）；
- 仅对窗口内保留的 $W - 1$ 个 Key 执行一次原地（in-place）旋转或直接在读取时融合偏移；
- **更优的零修改环形缓冲区技巧（Logical Ring-Index Shift）**：实际上在物理 HBM 中根本无需搬移或每步原地重写窗口 Key！只需让物理环形缓冲区中的窗口 Key 保留其写入时的单调递增逻辑位置 $p_{\text{write}}$（或者每累积 $M$ 步再执行一次批量重中心化归零 $R_{\Theta, -M}$），而仅将 Sink Key 的旋转位置按需动态对齐至 $p_{\text{write}}^{\text{head}} - S$，即可将每步修改量从 $O(W)$ 骤降至 **$O(S) = O(4)$**！

> **ALiBi 模型（如 MPT）对比**：ALiBi 不对 $Q, K$ 施加任何旋转，仅在注意力分数矩阵上叠加线性相对距离偏置 $-m_h \cdot (c_q - c_k)$。因此 ALiBi 在 StreamingLLM 中天然支持零旋转的物理环形缓冲区，只需按缓存逻辑顺序生成偏置向量即可。

---

## 四、硬件内存视图：StreamingLLM 环形缓冲与 DuoAttention 头级切分架构

下面两幅硬件内存布局图直观展示了 StreamingLLM 的滚动 KV Cache 状态迁移机制，以及 DuoAttention 如何在 HBM 中分离 Retrieval Heads 与 Streaming Heads 以突破“流式 $\neq$ 无限上下文”的局限。

```text
================================================================================
图 1：StreamingLLM 滚动 KV Cache（S = 4 Sinks, W = 4 Recent Window, L = 8）
================================================================================

  生成 Token 9 时的逻辑序列视图（Token 4, 5 已被驱逐）：
  Original Text Pos:   [ 0 ][ 1 ][ 2 ][ 3 ]   X  4, 5 (Evicted)  X   [ 6 ][ 7 ][ 8 ][ 9 ]
                         |    |    |    |                              |    |    |    |
                         v    v    v    v                              v    v    v    v
  HBM Fixed KV Buffer: +----+----+----+----+-------------------------+----+----+----+----+
  (Constant Size L=8)  | K0 | K1 | K2 | K3 |  (No physical gap!)     | K6 | K7 | K8 | K9 |
                       | V0 | V1 | V2 | V3 |                         | V6 | V7 | V8 | V9 |
                       +----+----+----+----+-------------------------+----+----+----+----+
  Assigned Cache Pos:    0    1    2    3                              4    5    6    7
                       |<-- Fixed Sinks -->|                         |<-- Rolling Win -->|
                       |  (Never Evicted)  |                         | (Ring Write Ptr)  |

  RoPE 相对距离检查（Query = Token 9，分配缓存位置 c_q = 7）：
    - Query -> Sink K0:   c_q - c_0 = 7 - 0 = 7   (<= L_train，严格分布内！)
    - Query -> Recent K6: c_q - c_4 = 7 - 4 = 3   (保持局部 100% 精确相对距离！)
    - 若使用原始位置:     p_q - p_0 = 9 - 0 = 9   (当 T = 100K 时将触发严重相位外推崩溃)


================================================================================
图 2：DuoAttention 异构注意力头 HBM 内存布局与解码带宽切分（以 r = 25% 为例）
================================================================================

  Transformer 层内所有 KV Heads（重排为连续两段，消除 Warp 分支发散）：

  +----------------------------------------------------------------------------+
  | [Group A] Retrieval Heads (r = 25% KV Heads, e.g., 2 / 8 KV Heads in GQA)  |
  |   HBM 存储 Full KV Cache（长度 N = 128K，支持全局大海捞针精确检索）         |
  |   Head 0: [K_0, K_1, K_2, ..............................., K_131071] (Full)|
  |   Head 1: [K_0, K_1, K_2, ..............................., K_131071] (Full)|
  +----------------------------------------------------------------------------+
  | [Group B] Streaming Heads (1 - r = 75% KV Heads, e.g., 6 / 8 KV Heads)     |
  |   HBM 仅存恒定 StreamingLLM KV（S = 4 Sinks + W = 256 Recent = 260）       |
  |   Head 2: [Sinks 0..3 | Recent 256]  (O(1) 恒定显存，省去 99.8% KV 存储！) |
  |   Head 3: [Sinks 0..3 | Recent 256]                                        |
  |   ...                                                                      |
  |   Head 7: [Sinks 0..3 | Recent 256]                                        |
  +----------------------------------------------------------------------------+

  单步自回归解码 HBM KV 读取量对比（N = 128K, S+W = 260）：
    Full Attention : [################################################] 100.0%
    DuoAttention   : [############|.]                                    25.15% (~4.0x 压缩)
    StreamingLLM   : [.]                                                  0.20% (恒定 O(1))
```

<div class="callout" markdown="1">
**GPU Kernel 工程落地细节（为什么必须对 KV Heads 做权重离线重排）**：在 DuoAttention 识别出每一层哪些 KV 头是 Retrieval Head、哪些是 Streaming Head 之后，如果让两类头在内存维度中交错排布，CUDA FlashDecoding 核函数在调度 Thread Block 时就会面临严重的不规则索引和负载均衡难题。标准工程做法是在**模型加载阶段离线重排 $W_Q, W_K, W_V, W_O$ 的头维度通道顺序**（置换矩阵乘以权重，数学完全等价），将同一层的所有 Retrieval Heads 连续排列在前 $H_{\text{ret}}$ 个索引，将所有 Streaming Heads 连续排列在后 $H_{\text{str}}$ 个索引。这样推理时只需分别启动两次完全规整、无分支发散的 FlashAttention / FlashDecoding 核函数（分别读取 Full KV Pool 与 Streaming Ring Pool），再直接拼接输出即可。
</div>

---

## 五、定量系统分析：KV 显存占用与 H100 解码带宽屋顶线模型

### 5.1 通用 KV Cache 显存与单步解码读取带宽公式

设模型具有 $L_{\text{layer}}$ 层、每层 $H_{\text{kv}}$ 个 KV 头（MHA 时 $H_{\text{kv}} = H_q$；GQA 时 $H_{\text{kv}} \ll H_q$）、每头维度 $d_{\text{head}}$、KV 存储精度占 $b_{\text{kv}}$ 字节（FP16/BF16 为 2 bytes，FP8 为 1 byte）、批大小 $\mathrm{BS}$、上下文长度 $N$。定义单样本、单 token 跨全层的 KV 字节数为：

$$\beta_{\text{kv}} = 2 \cdot L_{\text{layer}} \cdot H_{\text{kv}} \cdot d_{\text{head}} \cdot b_{\text{kv}}$$

- **Llama-2-7B（MHA）**：$L_{\text{layer}}=32, H_{\text{kv}}=32, d_{\text{head}}=128, b_{\text{kv}}=2 \implies \beta_{\text{kv}} = 2 \times 32 \times 32 \times 128 \times 2 = 524{,}288\text{ B} = \mathbf{0.5\text{ MB/token}}$（与 Slide 10 完全吻合）。
- **Llama-3-8B（GQA 4:1）**：$L_{\text{layer}}=32, H_{\text{kv}}=8, d_{\text{head}}=128, b_{\text{kv}}=2 \implies \beta_{\text{kv}} = \mathbf{0.125\text{ MB/token}}$（相比 MHA 缩小 $4\times$）。

在此基础上，三种架构在序列长度 $N$ 下的总 KV Cache 显存占用与单步解码 KV 读取字节数分别为：

1. **Full Attention**：
   $$M_{\text{full}} = \mathrm{BS} \cdot N \cdot \beta_{\text{kv}}$$
2. **StreamingLLM（$S$ 个 Sink + $W$ 个窗口）**：
   $$M_{\text{stream}} = \mathrm{BS} \cdot (S + W) \cdot \beta_{\text{kv}} = O(1)$$
3. **DuoAttention（Retrieval Heads 占比 $r \in (0, 1)$）**：
   $$M_{\text{duo}} = \mathrm{BS} \cdot \Big[r N + (1 - r)(S + W)\Big] \cdot \beta_{\text{kv}}$$

由此立即得到 DuoAttention 相对于 Full Attention 的**精确 KV 显存与 KV 读取带宽压缩比**：

$$\rho(N, r) = \frac{M_{\text{duo}}}{M_{\text{full}}} = r + (1 - r)\frac{S + W}{N} \xrightarrow{\;N \gg S + W\;} r$$

当 $r = 0.25$（25% Retrieval Heads + 75% Streaming Heads）、$S + W = 260$、$N = 128\text{K} = 131{,}072$ 时：

$$\rho(128\text{K}, 0.25) = 0.25 + 0.75 \times \frac{260}{131072} \approx 0.2515 \implies \text{KV 显存与 KV 带宽缩减 }\mathbf{3.98\times}$$

### 5.2 H100 SXM5（80 GB / 3.35 TB/s）实战定量对比

考虑在单张 **NVIDIA H100 SXM5（80 GB HBM3，实测峰值带宽 $\text{BW} = 3.35\text{ TB/s}$）** 上部署 **Llama-3-8B（FP16 权重 $W_{\text{model}} \approx 16\text{ GB}$，$\beta_{\text{kv}} = 0.125\text{ MB/token}$）**，服务并发批大小 $\mathrm{BS} = 4$、上下文长度 $N = 128\text{K}$（$131{,}072$ tokens），Streaming 窗口取 $S + W = 260$。

单步解码的理论显存带宽下界延迟（Memory-Bound Lower Bound）为：

$$t_{\text{decode}} \ge \frac{W_{\text{model}} + M_{\text{kv}}}{\text{BW}_{\text{HBM}}}$$

| 推理架构 | $\mathrm{BS}=4, N=128\text{K}$ KV 显存 | 总显存（权重 16 GB + KV） | 单卡 80 GB 能否容纳 | 单步理论最小延迟 $t_{\text{decode}}$ | 相对 Full 的解码加速 | 长程大海捞针检索 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full Attention** | **64.00 GB** | **80.00 GB** | 临界 OOM（无激活余量） | $\frac{16 + 64}{3.35} \approx \mathbf{23.88\text{ ms}}$ | $1.00\times$ | 完整保留 |
| **DuoAttention（$r=25\%$）** | **16.10 GB** | **32.10 GB** | 宽裕（可扩至 $\mathrm{BS} \ge 12$） | $\frac{16 + 16.10}{3.35} \approx \mathbf{9.58\text{ ms}}$ | **$2.49\times$（纯 KV 读加速 $3.98\times$）** | **近乎无损** |
| **StreamingLLM（$S+W=260$）** | **0.127 GB** | **16.13 GB** | 极宽裕（可扩至 $\mathrm{BS} > 100$） | $\frac{16 + 0.13}{3.35} \approx \mathbf{4.81\text{ ms}}$ | **$4.96\times$（几乎贴合权重读取下界）** | 仅限最近 256 tokens |

> **关键系统洞察**：当上下文继续拉长至 $N = 512\text{K}$ 或更大批次（$\mathrm{BS} = 8$）时，模型权重读取占比（16 GB）趋近于可忽略的小量，总解码延迟完全由 KV Cache 读取主导；此时 DuoAttention（$r = 25\%$）的端到端解码延迟加速比将从 $2.49\times$ 进一步逼近理论极限 **$1/r = 4.0\times$**，同时将单卡可承载的最大并发 Batch Size 扩大近 $4\times$！

<div class="callout" markdown="1">
**GQA 架构下的 DuoAttention 粒度约束**：在采用分组查询注意力（GQA，如 Llama-3 的 32 个 Query Heads 共享 8 个 KV Heads）的模型中，DuoAttention 的 Retrieval / Streaming 判别门控 $\alpha_{l,h}$ **必须定义在 KV Head 粒度（8 个门控）而非 Query Head 粒度（32 个门控）**。原因在于：如果同一个 KV Head 组内的 4 个 Query Heads 中只要有 1 个是 Retrieval Head，该组对应的完整历史 KV 张量就必须常驻 HBM，其余 3 个 Query Heads 即使设为 Streaming Head 也无法节省任何 KV 显存（仅能省去少量点积计算）。因此以 KV Head 为原子单元进行优化与切分，才能确保显存压缩比严格等于 $r$。
</div>

---

## 六、深度推导与工程自测思考题

{% details 思考题 1：Sink 驱逐后的激活误差放大倍数的严格定量推导 %}
**题目**：
假设某层注意力头在解码步 $t$ 对 4 个 Attention Sink 的总注意力权重为 $p_S = \sum_{j=0}^{3} \alpha_{t,j} = 0.85$，且 Sink token 的值向量极小，满足 $\left\|\sum_{j=0}^{3} \alpha_{t,j} v_j\right\|_2 = 0$。其余历史窗口 token 的加权输出向量为 $u = \sum_{j \in \mathcal{R}} \alpha_{t,j} v_j$（其中 $\|u\|_2 = 0.2$）。
1. 若朴素 Window Attention 突然驱逐了这 4 个 Sink token，试推导并计算驱逐后注意力输出 $o_t^{\text{evict}}$ 相对于原输出 $o_t^{\text{orig}}$ 的**绝对误差** $\|o_t^{\text{evict}} - o_t^{\text{orig}}\|_2$ 与**相对放大倍数**；
2. 若希望使用 GPT-OSS 风格的每头单标量可学习偏置 $s_0$（Softmax-off-by-one）来精确替代这 4 个 Sink token（使驱逐全部 4 个原始起始 token 后输出与 $o_t^{\text{orig}}$ 零误差相等），$s_0$ 需要满足什么数学关系？

**参考解析**：
1. **误差与放大倍数计算**：
   - 原始输出：$o_t^{\text{orig}} = \mathbf{0} + u = u$，范数 $\|o_t^{\text{orig}}\|_2 = 0.2$。
   - 驱逐 4 个 Sink 后，Softmax 分母由 $Z$ 变为 $Z' = (1 - p_S) Z = 0.15 Z$。所有非 Sink 权重同比放大 $\frac{1}{1 - p_S} = \frac{1}{0.15} = \frac{20}{3} \approx \mathbf{6.67\times}$。
   - 因此驱逐后输出变为：
     $$o_t^{\text{evict}} = \frac{1}{1 - p_S} u = 6.67\, u$$
   - 相对放大倍数为 **$6.67\times$**；绝对误差向量范数为：
     $$\|o_t^{\text{evict}} - o_t^{\text{orig}}\|_2 = \left(\frac{1}{1 - p_S} - 1\right)\|u\|_2 = \frac{p_S}{1 - p_S}\|u\|_2 = \frac{0.85}{0.15} \times 0.2 \approx \mathbf{1.133}$$
   - 这相当于凭空向残差流注入了原信号 $5.67$ 倍的同向噪声放大分量；经过 32 层级联传播后，logits 分布彻底崩溃。

2. **等效标量偏置 $s_0$ 的精确条件**：
   要使 Softmax-off-by-one 的分母与保留 4 个 Sink 时的分母完全一致，需满足：
   $$\exp(s_0) = \sum_{j=0}^{3} \exp(s_{t,j}) \implies s_0 = \mathrm{LogSumExp}\!\left(s_{t,0}, s_{t,1}, s_{t,2}, s_{t,3}\right)$$
   当模型从头使用可学习标量 $s_0$ 预训练时，所有查询向量 $q_t$ 会学会将“无匹配背景内积”控制在显著低于常数 $s_0$ 的水平（$q_t^\top k_j / \sqrt{d} \ll s_0$），而当存在真正相关的强语义键时使其点积高于 $s_0$，从而完全摆脱对真实输入 token 位置 $0\dots 3$ 的依赖。
{% enddetails %}

{% details 思考题 2：RoPE 缓存位置移位在 100K 长度下的相位分析与增量旋转核函数开销 %}
**题目**：
某 Llama-2-7B 模型（$L_{\text{train}} = 4096, d_{\text{head}} = 128, H_{\text{kv}} = 32, L_{\text{layer}} = 32$）使用 StreamingLLM 配置 $S = 4, W = 1020$（总缓存 $L = 1024$）进行连续流式生成。当生成到第 $T = 100{,}000$ 个 token 时：
1. 对比“保留原始全局位置”与“缓存内位置重映射”两种方案中，当前 Query 到第一个 Sink Key 的最大相对距离 $\Delta p_{\max}$，并计算最低频维度（$m = d/2 - 1 = 63, \theta_{63} = 10000^{-126/128} \approx 1.155 \times 10^{-4}$）的旋转相位角；
2. 若采用**实现路径 B（驱逐 1 个 token 时对保留的 $W - 1 = 1019$ 个窗口 Key 执行原地增量旋转 $R_{\Theta, -1}$）**，请计算单步解码执行该旋转所需的总 FLOPs 与 HBM 读写流量，并判断是否会成为性能瓶颈（以 H100 FP16 989 TFLOPS、3.35 TB/s 衡量）。

**参考解析**：
1. **最大相对距离与最低频相位角对比**：
   - **保留原始全局位置**：$\Delta p_{\max}^{\text{orig}} = 100{,}000 - 0 = 100{,}000$（超出预训练窗口 $24.4\times$）。最低频维度相位角为 $\phi_{63}^{\text{orig}} = 100{,}000 \times 1.155 \times 10^{-4} \approx \mathbf{11.55\text{ rad}}$（旋转了近两整圈，完全处于训练未见过的相位区域，而训练期最大仅为 $4096 \times 1.155 \times 10^{-4} \approx 0.473\text{ rad}$）。
   - **缓存内位置重映射**：$\Delta p_{\max}^{\text{cache}} = (S + W - 1) - 0 = 1023$。最低频维度相位角为 $\phi_{63}^{\text{cache}} = 1023 \times 1.155 \times 10^{-4} \approx \mathbf{0.118\text{ rad}} < 0.473\text{ rad}$，严格处于预训练安全分布内，且即使 $T = 4{,}000{,}000$ 依然恒定为 $0.118\text{ rad}$！

2. **路径 B 原地增量旋转的算力与显存带宽开销**：
   - 每个二维平面执行一次 $2\times 2$ 旋转需 4 次乘法 + 2 次加减法 = **6 FLOPs**；每对 Key 向量有 $d_{\text{head}}/2 = 64$ 个平面，即每头每个 token 需 $64 \times 6 = 384\text{ FLOPs}$。
   - 全模型 32 层、32 个 KV 头、1019 个窗口 token（$\mathrm{BS}=1$）的总旋转计算量：
     $$\text{FLOPs}_{\text{shift}} = 32 \times 32 \times 1019 \times 384 \approx 4.01 \times 10^8\text{ FLOPs} = \mathbf{0.40\text{ GFLOPs}}$$
     在 H100 上算力耗时仅约 $0.4\text{ }\mu\text{s}$，完全可忽略。
   - 真正的代价在 **HBM 读写流量**（若未融合进注意力核函数，需要读出并写回 1019 个 FP16 Key）：
     $$\text{Bytes}_{\text{shift}} = 2\,(\text{read+write}) \times 32 \times 32 \times 1019 \times 128 \times 2\text{ B} \approx \mathbf{534\text{ MB}}$$
     在 3.35 TB/s 带宽下独立运行需额外耗时 $\approx 0.16\text{ ms}$（相比 Llama-2-7B FP16 权重读取耗时 $14\text{ GB} / 3.35\text{ TB/s} \approx 4.18\text{ ms}$ 约占 $3.8\%$）。
   - **生产级优化结论**：如果在 FlashDecoding 读取 Key 进入 SRAM/寄存器时直接融合动态旋转（或采用逻辑环形索引 + 仅在读取时旋转 4 个 Sink Key），可将该 $534\text{ MB}$ 额外 HBM 写回流量彻底降为 **0 字节**！
{% enddetails %}

{% details 思考题 3：H100 推理容量规划——MHA vs GQA 与 DuoAttention 的最大并发 Batch Size 测算 %}
**题目**：
在单张 **NVIDIA H100 80 GB** 上部署 FP16 模型（预留 **12 GB** 显存给 PyTorch/CUDA Context、中间激活与碎片），目标上下文长度为 $N = 64\text{K}$（$65{,}536$ tokens），Streaming 窗口设为 $S + W = 1024$。
分别计算以下两种模型在 **Full Attention**、**DuoAttention（$r = 25\%$）** 与 **StreamingLLM** 下的**最大可承载并发批大小 $\mathrm{BS}_{\max}$**：
- 模型 A：**Llama-2-7B**（FP16 权重 14 GB，MHA：$\beta_{\text{kv}} = 0.5\text{ MB/token}$）；
- 模型 B：**Llama-3-8B**（FP16 权重 16 GB，GQA：$\beta_{\text{kv}} = 0.125\text{ MB/token}$）。

**参考解析**：
首先计算可用于 KV Cache 的净显存预算 $M_{\text{avail}} = 80 - 12 - W_{\text{model}}$：
- 模型 A（Llama-2-7B）：$M_{\text{avail}}^{(A)} = 80 - 12 - 14 = \mathbf{54\text{ GB}}$；
- 模型 B（Llama-3-8B）：$M_{\text{avail}}^{(B)} = 80 - 12 - 16 = \mathbf{52\text{ GB}}$。

再计算单样本（$\mathrm{BS}=1$）在 $N = 64\text{K}$ 下的等效缓存长度 $N_{\text{eff}}$：
- **Full Attention**：$N_{\text{eff}} = 65{,}536$；
- **DuoAttention（$r=0.25$）**：$N_{\text{eff}} = 0.25 \times 65{,}536 + 0.75 \times 1024 = 16{,}384 + 768 = \mathbf{17{,}152}$（压缩比 $3.82\times$）；
- **StreamingLLM**：$N_{\text{eff}} = \mathbf{1024}$（压缩比 $64\times$）。

据此逐项计算单样本 KV 显存 $M_1 = N_{\text{eff}} \cdot \beta_{\text{kv}}$ 及 $\mathrm{BS}_{\max} = \lfloor M_{\text{avail}} / M_1 \rfloor$：

| 模型与配置 | Full Attention ($N_{\text{eff}}=64\text{K}$) | DuoAttention ($r=25\%$, $N_{\text{eff}}=17.15\text{K}$) | StreamingLLM ($N_{\text{eff}}=1\text{K}$) |
| :--- | :---: | :---: | :---: |
| **Llama-2-7B（MHA）** 单样本 KV | $64\text{K} \times 0.5\text{ MB} = \mathbf{32.0\text{ GB}}$ | $17.15\text{K} \times 0.5\text{ MB} = \mathbf{8.38\text{ GB}}$ | $1\text{K} \times 0.5\text{ MB} = \mathbf{0.50\text{ GB}}$ |
| **Llama-2-7B（MHA）** $\mathrm{BS}_{\max}$ | $\lfloor 54 / 32.0 \rfloor = \mathbf{1}$ | $\lfloor 54 / 8.38 \rfloor = \mathbf{6}$ （**$6\times$ 并发**） | $\lfloor 54 / 0.50 \rfloor = \mathbf{108}$ |
| **Llama-3-8B（GQA）** 单样本 KV | $64\text{K} \times 0.125\text{ MB} = \mathbf{8.0\text{ GB}}$ | $17.15\text{K} \times 0.125\text{ MB} = \mathbf{2.09\text{ GB}}$ | $1\text{K} \times 0.125\text{ MB} = \mathbf{0.125\text{ GB}}$ |
| **Llama-3-8B（GQA）** $\mathrm{BS}_{\max}$ | $\lfloor 52 / 8.0 \rfloor = \mathbf{6}$ | $\lfloor 52 / 2.09 \rfloor = \mathbf{24}$ （**$4\times$ 并发**） | $\lfloor 52 / 0.125 \rfloor = \mathbf{416}$ |

**架构协同结论**：GQA（$4\times$ 静态头压缩）与 DuoAttention（$\sim 3.8\times$ 动态头功能稀疏化）**完全正交且乘性叠加**——二者结合使 64K 长上下文单样本 KV 占用从 Llama-2-7B Full Attention 的 **32.0 GB** 一路压缩至 Llama-3-8B DuoAttention 的 **2.09 GB**（总计 **$15.3\times$ 显存压缩**），单卡并发吞吐能力实现了质的飞跃。
{% enddetails %}
