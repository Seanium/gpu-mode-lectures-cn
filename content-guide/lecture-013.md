本精学指南从分布式系统架构、数值线性代数与 GPU 硬件执行流水线三个维度，对 **GPU MODE Lecture 13: Ring Attention** 进行深度拆解。我们不仅严格补全幻灯片中省略的三个核心数学证明——**零通信开销的临界序列长度推导**、**基于 Sigmoid 的数值无溢出 LogSumExp 块合并证明**、以及**因果掩码负载失衡与 Striped / Zig-Zag 均衡证明**，还将完整刻画 4-GPU 双缓冲计算-通信重叠流水线与单卡 Flash-Decoding 的统一抽象。

---

## 一、系统定位与学习地图：为什么 FlashAttention 还不够？

在现代大模型分布式并行体系（4D Parallelism：数据并行 DP、张量并行 TP、流水线并行 PP、上下文并行 CP）中，**Ring Attention 是上下文并行（Context Parallelism, CP）的核心算法**。它解决的是单卡 FlashAttention 无法独自突破的**线性显存墙（Linear HBM Capacity Wall）**。

回顾注意力机制的三代显存与算力演进：

| 层级 | 核心机制 | 激活显存复杂度（单卡） | 核心瓶颈与适用范围 |
| :--- | :--- | :---: | :--- |
| **Vanilla Attention** | 显式物化 $S = QK^T$ 与 $P = \mathrm{softmax}(S)$ 至 HBM | $O(N^2)$ | $N = 16\text{K}$ 时单层分数矩阵即耗尽 HBM |
| **FlashAttention (v1/v2/v3)** | 片上 SRAM 分块 + Online Softmax，反向重计算 | $O(N)$ | 单卡显存受限于 $Q, K, V, O, \mathrm{d}O, \text{LSE}$ 与 FFN 激活，$N \ge 10^5\text{–}10^6$ 触发 OOM |
| **Ring Attention (CP)** | 沿序列维跨 $P$ 张 GPU 切分 + 环形 P2P 异步传递 KV + LSE 跨卡合并 | $O(N / P)$ | 上下文长度随 GPU 数量 $P$ 线性扩展至百万乃至上亿 token |

### 1.1 为什么二次方 FLOPS 在大隐藏维度下“来得更晚”？

单层标准 Transformer（含 $Q, K, V, O$ 线性投影与 $4h$ 扩展的 FFN）的总前向 FLOPS 为：

$$\mathrm{FLOPS}(s, h) = \underbrace{24 s h^2}_{\text{投影 } 8sh^2 + \text{FFN } 16sh^2} + \underbrace{4 s^2 h}_{\text{注意力 } QK^T(2s^2h) + PV(2s^2h)}$$

将每 token 计算量写成关于基准序列长度 $s_1$ 的比值：

$$\frac{\mathrm{FLOPS}(s_2) / s_2}{\mathrm{FLOPS}(s_1) / s_1} = \frac{24h^2 + 4 s_2 h}{24h^2 + 4 s_1 h} = \frac{6h + s_2}{6h + s_1}$$

这一闭式表达式清晰揭示了 Lecture 13（Slide 9 与 `FLOPS_scaling_attention_sequence_length.ods`）的本质：

- 当 $s \ll 6h$ 时，分母与分子均由线性项 $6h$ 主导，扩长序列对每 token 算力开销影响极小；
- 只有当序列长度越过交叉点 **$s = 6h$**（对于 Llama-65B 的 $h=8192$，交叉点为 $s = 49{,}152$；对于 GPT-3 175B 的 $h=12288$，交叉点高达 $s = 73{,}728$），$O(s^2)$ 注意力算力才真正超过 FFN 与线性投影；
- **系统工程启示**：正是因为 $O(s^2)$ 计算量在长序列下呈二次方膨胀，而跨卡传递 KV 的通信量仅呈 $O(s)$ 线性增长，才创造了**用计算时间完全覆盖（hide）环形通信时间**的物理可能！

---

## 二、核心推导一：零通信开销（Zero-Overhead）的临界序列长度

Ring Attention 最具吸引力的系统特性在于：当每张 GPU 负责的序列块长度 $c = N / P$ 超过某个硬件临界阈值 $c_{\min}$ 时，**跨设备 P2P 通信延迟可以被完全隐藏在本地 FlashAttention 计算时间之后，实现近乎 100% 的弱扩展效率**。下面给出严格推导。

### 2.1 单步本地计算量 vs 单步 KV 通信量

设总序列长度为 $N$，环形组内有 $P$ 张 GPU，每张 GPU 持有的局部序列块长度为 $c = N / P$。设模型隐藏维度（全部注意力头拼接后）为 $d = H_q \cdot d_h$，元素字节数为 $b_{\text{elem}}$（FP16/BF16 下 $b_{\text{elem}} = 2\text{ bytes}$）。

在 Ring Attention 的任意一个通信-计算重叠步骤（Ring Step）中，每张 GPU 并行执行两项任务：

1. **计算任务（Compute Stream）**：使用本地固定查询块 $Q_i \in \mathbb{R}^{c \times d}$ 与当前驻留的 $(K_j, V_j) \in \mathbb{R}^{c \times d}$ 计算局部精确注意力：
   - 分数矩阵乘 $S_{ij} = Q_i K_j^T$：每头执行 $(c \times d_h) \times (d_h \times c)$ GEMM，共 $2 H_q c^2 d_h = 2 c^2 d$ FLOPs；
   - 值矩阵乘 $O_{ij} = P_{ij} V_j$：每头执行 $(c \times c) \times (c \times d_h)$ GEMM，共 $2 H_q c^2 d_h = 2 c^2 d$ FLOPs；
   - **单步总前向计算量**（非因果全块）：
     $$\mathrm{FLOPs}_{\text{step}} = 4 c^2 d = 4 \left(\frac{N}{P}\right)^2 d$$
   - 若 GPU 的实际有效注意力计算吞吐为 $F_{\text{GPU}}$（单位：FLOP/s），则单步计算时间为：
     $$T_{\text{comp}} = \frac{4 c^2 d}{F_{\text{GPU}}}$$

2. **通信任务（NCCL P2P Stream）**：每张 GPU 同时向环上的下一跳发送当前的 $(K_j, V_j)$，并从上一跳接收下一轮所需的 $(K_{j-1}, V_{j-1})$：
   - 单向发送 $(K_j, V_j)$ 的字节数为 $2 c d \cdot b_{\text{elem}}$；
   - 同时单向接收 $(K_{j-1}, V_{j-1})$ 的字节数也为 $2 c d \cdot b_{\text{elem}}$；
   - **全双工双向总通信字节数**为：
     $$\mathrm{Bytes}_{\text{bi}} = 4 c d \cdot b_{\text{elem}} = 4 \left(\frac{N}{P}\right) d \cdot b_{\text{elem}}$$
   - 设互连链路的双向聚合带宽为 $B_{\text{bi}}$（单向带宽 $B_{\text{uni}} = B_{\text{bi}} / 2$，例如 H100 NVLink 4.0 标称 $900\text{ GB/s}$ 双向 = $450\text{ GB/s}$ TX + $450\text{ GB/s}$ RX），则单步通信时间为：
     $$T_{\text{comm}} = \frac{2 c d \cdot b_{\text{elem}}}{B_{\text{uni}}} = \frac{4 c d \cdot b_{\text{elem}}}{B_{\text{bi}}}$$

### 2.2 零开销通信隐藏条件（算术强度平衡点）

要使通信完全隐藏在计算背后，必须满足 $T_{\text{comp}} \ge T_{\text{comm}}$：

$$\frac{4 c^2 d}{F_{\text{GPU}}} \ge \frac{4 c d \cdot b_{\text{elem}}}{B_{\text{bi}}}$$

两边消去公因子 $4 c d$，立即得到**与隐藏维度 $d$ 无关**的普适临界块长公式：

$$c_{\min} = \frac{N}{P} \ge \frac{F_{\text{GPU}} \cdot b_{\text{elem}}}{B_{\text{bi}}} = \frac{F_{\text{GPU}} \cdot b_{\text{elem}}}{2 B_{\text{uni}}}$$

若考虑以下两项现实架构因素，该公式进一步泛化为：

1. **因果掩码（Causal Masking）**：有效计算量减半为 $\mathrm{FLOPs}_{\text{step}}^{\text{causal}} = 2 c^2 d$（假设已通过 Striped/Zig-Zag 实现完美负载均衡），因此 $c_{\min}$ **翻倍**（$\times 2$）；
2. **分组查询注意力（GQA, Grouped-Query Attention）**：设查询头数与键值头数之比为 $g = H_q / H_{kv}$（例如 Llama-3 70B 中 $H_q = 64, H_{kv} = 8 \implies g = 8$），则传输的 KV 字节数缩小为原来的 $1/g$，而计算量不变，因此 $c_{\min}$ **缩小为原来的 $1/g$**！

综合后的**通用临界每卡序列长度公式**为：

$$c_{\min} = \frac{N}{P} \ge \frac{\alpha_{\text{mask}}}{g} \cdot \frac{F_{\text{GPU}} \cdot b_{\text{elem}}}{B_{\text{bi}}}$$

其中非因果 $\alpha_{\text{mask}} = 1$，因果 $\alpha_{\text{mask}} = 2$。

### 2.3 NVIDIA H100 SXM5 实测硬件参数代入（NVLink vs InfiniBand）

取 **NVIDIA H100 SXM5** 在 BF16（$b_{\text{elem}} = 2\text{ bytes}$）下的两个算力基准：
- **理论 Tensor Core 峰值**：$F_{\text{peak}} = 989\text{ TFLOP/s} = 9.89 \times 10^{14}\text{ FLOP/s}$；
- **FlashAttention-2 实际持续有效算力**：$F_{\text{eff}} \approx 650\text{ TFLOP/s}$（实测约 65% MFU）。

对比节点内 **NVLink 4.0**（双向 $B_{\text{bi}} = 900\text{ GB/s}$，单向 $450\text{ GB/s}$）与跨节点 **InfiniBand NDR 400 Gb/s**（单卡配 1 张 400 Gb/s NIC，单向 $B_{\text{uni}} = 50\text{ GB/s}$，全双工双向 $B_{\text{bi}} = 100\text{ GB/s}$；若按保守半双工/单向 $50\text{ GB/s}$ 计入 $B_{\text{interconnect}}$ 则需再乘 $2$）：

| 互连拓扑与带宽参数 | 配置（掩码 / GQA） | 按峰值 989 TFLOP/s 计 $c_{\min}$ | 按 FA-2 实测 650 TFLOP/s 计 $c_{\min}$ | 8-GPU 最小总序列长 $N_{\min}$ |
| :--- | :--- | :---: | :---: | :---: |
| **节点内 NVLink 4.0** ($B_{\text{bi}} = 900\text{ GB/s}$) | Non-Causal, MHA ($g=1$) | $2{,}198\text{ tokens/GPU}$ | $1{,}444\text{ tokens/GPU}$ | $\sim 12\text{K–}18\text{K}$ |
| **节点内 NVLink 4.0** ($B_{\text{bi}} = 900\text{ GB/s}$) | Causal, MHA ($g=1$) | $4{,}396\text{ tokens/GPU}$ | $2{,}889\text{ tokens/GPU}$ | $\sim 24\text{K–}36\text{K}$ |
| **节点内 NVLink 4.0** ($B_{\text{bi}} = 900\text{ GB/s}$) | Causal, GQA ($g=8$) | $550\text{ tokens/GPU}$ | $361\text{ tokens/GPU}$ | $\sim 3\text{K–}4.5\text{K}$ |
| **跨节点 IB NDR** ($B_{\text{bi}} = 100\text{ GB/s}, B_{\text{uni}} = 50\text{ GB/s}$) | Non-Causal, MHA ($g=1$) | $19{,}780\text{ tokens/GPU}$ | $13{,}000\text{ tokens/GPU}$ | $\sim 104\text{K–}158\text{K}$ |
| **跨节点 IB NDR** ($B_{\text{bi}} = 100\text{ GB/s}, B_{\text{uni}} = 50\text{ GB/s}$) | Causal, MHA ($g=1$) | $39{,}560\text{ tokens/GPU}$ | $26{,}000\text{ tokens/GPU}$ | $\sim 208\text{K–}316\text{K}$ |
| **跨节点 IB NDR** ($B_{\text{bi}} = 100\text{ GB/s}, B_{\text{uni}} = 50\text{ GB/s}$) | Causal, GQA ($g=8$) | $4{,}945\text{ tokens/GPU}$ | $3{,}250\text{ tokens/GPU}$ | $\sim 26\text{K–}40\text{K}$ |

<div class="callout" markdown="1">
**系统架构核心洞察：反向传播比前向传播更容易隐藏通信，且 GQA 是跨节点 Ring Attention 的加速器**

1. **反向传播优势**：注意力反向传播包含 5 次块级矩阵乘（重算 $S=QK^T$，以及 $\mathrm{d}V = P^T \mathrm{d}O$、$\mathrm{d}P = \mathrm{d}O V^T$、$\mathrm{d}Q = \mathrm{d}S K$、$\mathrm{d}K = \mathrm{d}S^T Q$），计算量为前向的 **$2.5\times$**（$10 c^2 d$ FLOPs），而环形传递的数据为 $(K, V, \mathrm{d}K, \mathrm{d}V)$，通信量仅为前向的 **$2\times$**。因此反向传播的算通比反而比前向高 $25\%$，只要前向能完全隐藏通信，反向必然也能完全隐藏。
2. **带宽单位防坑**：NVIDIA 规格表通常标注**双向总带宽**（如 H100 NVLink 900 GB/s），而 InfiniBand 网卡常按**单向线速**讨论（400 Gb/s = 50 GB/s）。在 Ring P2P 场景下，每张卡同时发出 $(K, V)$ 且接收 $(K, V)$，全双工链路天然跑满双向带宽——因此只要公式分子写 $4 c d \cdot b_{\text{elem}}$，分母就必须严格对应双向带宽 $B_{\text{bi}}$；若分子写单向载荷 $2 c d \cdot b_{\text{elem}}$，分母则对应单向带宽 $B_{\text{uni}}$。
3. **GQA 红利**：在 Llama-3 架构（$g = 8$）下，跨节点 InfiniBand 的零开销门槛从近 $40\text{K}$ tokens/GPU 骤降至不足 $5\text{K}$ tokens/GPU，使得 64 卡跨节点训练 512K–1M 上下文几乎零通信损耗。
</div>

### 2.4 4-GPU 环形双缓冲计算-通信重叠流水线（ASCII 硬件时序图）

为防止 NCCL 发送/接收覆盖正在被 FlashAttention 核函数读取的 KV 显存，工程实现必须采用**双缓冲（Double Buffering）**与**双 CUDA Stream**（Compute Stream + P2P Comm Stream）：

```text
4-GPU Ring Topology:  GPU 0 ---> GPU 1 ---> GPU 2 ---> GPU 3 ---> (wrap to GPU 0)
Each GPU holds fixed Q_r and two KV buffers: Buf_A (curr), Buf_B (next).

Time  | Step 0 (t=0)            | Step 1 (t=1)            | Step 2 (t=2)            | Step 3 (t=3)
------+-------------------------+-------------------------+-------------------------+------------------------
GPU 0 |                         |                         |                         |
Comp  | [FA(Q0, K0, V0)] + LSE  | [FA(Q0, K3, V3)] + LSE  | [FA(Q0, K2, V2)] + LSE  | [FA(Q0, K1, V1)] + LSE
Comm  | TX(K0,V0)->G1           | TX(K3,V3)->G1           | TX(K2,V2)->G1           | (idle: last step)
      | RX(K3,V3)<-G3 -> Buf_B  | RX(K2,V2)<-G3 -> Buf_A  | RX(K1,V1)<-G3 -> Buf_B  |
------+-------------------------+-------------------------+-------------------------+------------------------
GPU 1 |                         |                         |                         |
Comp  | [FA(Q1, K1, V1)] + LSE  | [FA(Q1, K0, V0)] + LSE  | [FA(Q1, K3, V3)] + LSE  | [FA(Q1, K2, V2)] + LSE
Comm  | TX(K1,V1)->G2           | TX(K0,V0)->G2           | TX(K3,V3)->G2           | (idle: last step)
      | RX(K0,V0)<-G0 -> Buf_B  | RX(K3,V3)<-G0 -> Buf_A  | RX(K2,V2)<-G0 -> Buf_B  |
------+-------------------------+-------------------------+-------------------------+------------------------
GPU 2 |                         |                         |                         |
Comp  | [FA(Q2, K2, V2)] + LSE  | [FA(Q2, K1, V1)] + LSE  | [FA(Q2, K0, V0)] + LSE  | [FA(Q2, K3, V3)] + LSE
Comm  | TX(K2,V2)->G3           | TX(K1,V1)->G3           | TX(K0,V0)->G3           | (idle: last step)
      | RX(K1,V1)<-G1 -> Buf_B  | RX(K0,V0)<-G1 -> Buf_A  | RX(K3,V3)<-G1 -> Buf_B  |
------+-------------------------+-------------------------+-------------------------+------------------------
GPU 3 |                         |                         |                         |
Comp  | [FA(Q3, K3, V3)] + LSE  | [FA(Q3, K2, V2)] + LSE  | [FA(Q3, K1, V1)] + LSE  | [FA(Q3, K0, V0)] + LSE
Comm  | TX(K3,V3)->G0           | TX(K2,V2)->G0           | TX(K1,V1)->G0           | (idle: last step)
      | RX(K2,V2)<-G2 -> Buf_B  | RX(K1,V1)<-G2 -> Buf_A  | RX(K0,V0)<-G2 -> Buf_B  |
------+-------------------------+-------------------------+-------------------------+------------------------
Sync  |   <-- comm.wait() -->   |   <-- comm.wait() -->   |   <-- comm.wait() -->   |   Output O_r ready!
      |   swap(Buf_A, Buf_B)    |   swap(Buf_A, Buf_B)    |   swap(Buf_A, Buf_B)    |
```

注意图中关键的同步原语细节：在发起下一轮 `isend/irecv` 前，必须通过 `torch.distributed.batch_isend_irecv` 将所有 P2P 操作打包提交，避免死锁（若所有卡同步调用阻塞式 `send` 再 `recv` 会瞬间陷入环形死锁！）；同时 `comm.wait()` 仅在当前步 FlashAttention 计算**之后**调用，确保 $T_{\text{step}} = \max(T_{\text{comp}}, T_{\text{comm}})$。

---

## 三、核心推导二：分块 LogSumExp 合并的严格数学证明与 Sigmoid 防溢出形式

### 3.1 从全局精确注意力到分块 LSE 加权和

考虑某一行查询向量 $q \in \mathbb{R}^{1 \times d_h}$ 与被划分为 $P$ 个互不相交块的键/值矩阵 $\{ (K_j, V_j) \}_{j=1}^{P}$。令块 $j$ 的注意力 logits 向量为 $s^{(j)} = q K_j^T / \sqrt{d_h} \in \mathbb{R}^{1 \times c}$。

定义块 $j$ 的**局部指数和**与**局部 Log-Sum-Exp**：

$$Z_j = \sum_{k=1}^{c} e^{s^{(j)}_k}, \qquad \mathrm{LSE}_j = \log Z_j = m_j + \log \sum_{k=1}^{c} e^{s^{(j)}_k - m_j}, \quad m_j = \max_k s^{(j)}_k$$

局部 FlashAttention 核函数在块 $j$ 上精确返回归一化输出 $O_j$ 与标量 $\mathrm{LSE}_j$：

$$O_j = \frac{1}{Z_j} \sum_{k=1}^{c} e^{s^{(j)}_k} V_{j,k} \implies \sum_{k=1}^{c} e^{s^{(j)}_k} V_{j,k} = Z_j O_j = e^{\mathrm{LSE}_j} O_j$$

因此，跨全序列 $P$ 个块的全局精确注意力输出 $O$ 可严格写为：

$$O = \frac{\sum_{j=1}^{P} \sum_{k=1}^{c} e^{s^{(j)}_k} V_{j,k}}{\sum_{m=1}^{P} \sum_{k=1}^{c} e^{s^{(m)}_k}} = \frac{\sum_{j=1}^{P} e^{\mathrm{LSE}_j} O_j}{\sum_{m=1}^{P} e^{\mathrm{LSE}_m}} = \sum_{j=1}^{P} e^{\mathrm{LSE}_j - \mathrm{LSE}_{\text{total}}} O_j$$

其中全局对数配分函数为 $\mathrm{LSE}_{\text{total}} = \log \sum_{m=1}^{P} e^{\mathrm{LSE}_m}$。这一恒等式同时证明了两个核心性质：
1. **置换不变性（结合律 + 交换律）**：任意次序合并这 $P$ 个分块，数学结果完全一致（这是 Ring Attention 可以按任意环形步进、Flash-Decoding 可以任意切分 Split-K 的理论基石）；
2. **仅需 $O(1)$ 标量状态**：每行只需维护一个累加向量 $O_{\text{acc}} \in \mathbb{R}^{d_h}$ 与一个标量 $\mathrm{LSE}_{\text{acc}} \in \mathbb{R}$，无需保存任何中间分数矩阵。

### 3.2 增量两块合并：为何原始 `exp(block_lse - lse)` 存在潜在溢出陷阱？

在 Lecture 13 的 Notebook 结尾，`zhuzilin/ring-flash-attention` 早期版本使用了如下增量更新（记已有累加状态为 $(O_1, L_1)$，新到达块为 $(O_2, L_2)$）：

```python
new_lse = lse + torch.log(1 + torch.exp(block_lse - lse))
out = torch.exp(lse - new_lse) * out + torch.exp(block_lse - new_lse) * block_out
```

我们来检验它的**数值边界条件**：

- 当 $L_2 \le L_1$ 时，$L_2 - L_1 \le 0 \implies e^{L_2 - L_1} \in (0, 1]$，完全安全；
- **致命边界情况**：当 $L_2 \gg L_1$ 时（例如块 1 的所有键都被掩码或注意力分数极小，导致 $L_1 = -100$，而块 2 正常 $L_2 = +10$，则差值 $\Delta = L_2 - L_1 = 110 > 88.72$）：
  - FP32 中 $\exp(110) = \text{inf}$；
  - 于是 `new_lse` $= -100 + \log(1 + \text{inf}) = \text{inf}$；
  - 紧接着计算 `torch.exp(block_lse - new_lse)` 虽为 $0$，或若 $L_1$ 初始化不当 / 出现 $\text{inf} - \text{inf}$ 则直接炸出 **`NaN`**！在 FP16 下该溢出阈值更低至 $\Delta > \ln(65504) \approx 11.09$！

### 3.3 工业级无溢出 Sigmoid 合并形式（现代 `ring-flash-attn` 标准实现）

为了在**任意有限实数** $L_1, L_2 \in (-\infty, +\infty)$ 下彻底杜绝 `exp` 上溢与 `NaN`，将合并权重改写为逻辑斯蒂 Sigmoid 函数 $\sigma(x) = \frac{1}{1 + e^{-x}}$：

$$w_1 = \frac{e^{L_1}}{e^{L_1} + e^{L_2}} = \frac{1}{1 + e^{-(L_1 - L_2)}} = \sigma(L_1 - L_2)$$

$$w_2 = \frac{e^{L_2}}{e^{L_1} + e^{L_2}} = \frac{1}{1 + e^{-(L_2 - L_1)}} = \sigma(L_2 - L_1) = 1 - w_1$$

代入输出合并公式，可进一步消除一次乘法，化简为**线性插值（Lerp）形式**：

$$O_{\text{new}} = w_1 O_1 + w_2 O_2 = (1 - w_2) O_1 + w_2 O_2 = O_1 - \sigma(L_2 - L_1)\cdot(O_1 - O_2)$$

同时，新的 $\mathrm{LSE}_{\text{new}}$ 满足：

$$\frac{e^{L_1}}{e^{\mathrm{LSE}_{\text{new}}}} = \sigma(L_1 - L_2) \implies \mathrm{LSE}_{\text{new}} = L_1 - \log\bigl(\sigma(L_1 - L_2)\bigr) = L_1 - \mathrm{logsigmoid}(L_1 - L_2)$$

等价地，写成对称的 $\max$ 保护形式为：

$$\mathrm{LSE}_{\text{new}} = \max(L_1, L_2) + \log\left(1 + e^{-|L_1 - L_2|}\right)$$

为什么 Sigmoid / LogSigmoid 形式在 FP32/BF16/FP16 下**绝对安全**？
- PyTorch 底层 `torch.sigmoid(x)` 与 `F.logsigmoid(x)` 会自动按 $x$ 的符号分支计算：
  - 当 $x \ge 0$ 时计算 $\frac{1}{1 + e^{-x}}$（指数输入 $-x \le 0$，绝不溢出）；
  - 当 $x < 0$ 时计算 $\frac{e^x}{1 + e^x}$ 或 $x - \log(1 + e^x)$（指数输入 $x < 0$，绝不溢出）；
- 当 $L_2 - L_1 = +110$ 时：$\sigma(110) = 1.0$，$O_{\text{new}} = O_1 - 1.0 \cdot (O_1 - O_2) = O_2$，且 $\mathrm{LSE}_{\text{new}} = L_1 - \mathrm{logsigmoid}(-110) = L_1 - (-110) = L_2$，**丝毫不产生 `inf` 或 `NaN`**！

```python
import torch
import torch.nn.functional as F

@torch.jit.script
def update_out_and_lse_safe(
    out: torch.Tensor,         # FP32 accumulator [B, S_q, H, D]
    lse: torch.Tensor,         # FP32 accumulator [B, S_q, H, 1]
    block_out: torch.Tensor,   # BF16/FP16 local FlashAttn output
    block_lse: torch.Tensor,   # FP32 local LSE [B, H, S_q]
) -> tuple[torch.Tensor, torch.Tensor]:
    block_out = block_out.to(torch.float32)
    block_lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)

    # Sigmoid-based numerically unconditional stable update:
    # out = out - sigmoid(block_lse - lse) * (out - block_out)
    out = out - F.sigmoid(block_lse - lse) * (out - block_out)
    lse = lse - F.logsigmoid(lse - block_lse)
    return out, lse
```

<div class="callout" markdown="1">
**数值精度纪律（FP16 vs BF16 vs FP32 累加器陷阱）**

在 `update_out_and_lse_safe` 中，**绝对不可省去 `block_out.to(torch.float32)` 与 FP32 累加器 `out`/`lse`**：
- **BF16 陷阱**：BF16 虽与 FP32 拥有相同的 8-bit 指数范围（不易溢出），但仅保留 **7-bit 尾数**（机器精度 $\epsilon \approx 2^{-7} \approx 7.8 \times 10^{-3}$）。在 $P = 16\text{–}64$ 步环形迭代中，反复执行 `out - w * (out - block_out)` 会导致严重的尾数舍入漂移（relative error 可放大至 $10^{-2}$ 级别）；
- **FP16 陷阱**：FP16 最大正规数仅为 $65504$，不仅无法存放跨大范围的 `lse` 差值，中间差值 `out - block_out` 也容易在梯度缩放或异常激活通道处上溢；
- **正确实践**：FlashAttention 内部 Tensor Core 累加与输出 LSE 本身就是 FP32，Ring Attention 外层仅需额外维持一份 FP32 的 `out` 缓冲（单卡仅占 $2\times$ 输出激活显存），待全部 $P$ 轮合并完毕后再一次性 `.to(q.dtype)` 转回 BF16/FP16。
</div>

---

## 四、核心推导三：因果掩码负载失衡证明与 Striped / Zig-Zag 均衡算法

### 4.1 朴素连续切分（Naive Contiguous Sharding）的负载失衡证明

考虑总长为 $N$ 的自回归序列，均匀连续切分到 $P$ 张 GPU 上，每块大小 $c = N / P$。Rank $r \in \{0, 1, \dots, P-1\}$ 持有查询块 $Q_r$（全局位置 $[rc, (r+1)c)$）及初始键值块 $(K_r, V_r)$。

对于任意查询位置 $i \in [rc, (r+1)c)$ 与键位置 $j \in [sc, (s+1)c)$，因果掩码要求 $j \le i$：

- 若 $s < r$：对块内所有 $(i, j)$ 恒有 $j < i$，**完整计算块**，有效计算单元数 $c^2$；
- 若 $s = r$：对角线块，仅下三角有效，有效计算单元数 $\frac{1}{2} c^2$；
- 若 $s > r$：对块内所有 $(i, j)$ 恒有 $j > i$，**完全掩码跳过**，计算单元数 $0$。

因此，Rank $r$ 在整轮 Ring Attention 中的有效计算总量精确为：

$$W_{\text{naive}}(r) = \left(r + \frac{1}{2}\right) c^2$$

由此直接推导出朴素切分的三大定量瓶颈：

1. **极值负载比**：最忙设备（Rank $P-1$）与最闲设备（Rank $0$）的计算量之比为：
   $$\frac{W_{\text{naive}}(P - 1)}{W_{\text{naive}}(0)} = \frac{(P - 1/2) c^2}{(1/2) c^2} = 2P - 1$$
   按活跃计算轮次计，Rank $0$ 仅在 $1$ 轮中工作，而 Rank $P-1$ 在全部 $P$ 轮中满载，活跃步数相差 **$P\times$**；
2. **同步环形步调瓶颈**：由于每步必须等待环上最慢节点完成并同步切换 KV 缓冲：
   - Step $0$（对角线步）：所有 Rank 计算 $\frac{1}{2}c^2$，步耗时 $\propto 0.5 c^2$；
   - Step $t \in \{1, \dots, P-1\}$：至少存在 $P - t \ge 1$ 个 Rank 需要计算完整块 $c^2$，步耗时 $\propto 1.0 c^2$；
   - 端到端总耗时 $T_{\text{naive}} \propto \left(P - \frac{1}{2}\right) c^2$；
3. **全局算力利用率**：所有 $P$ 张 GPU 的总有效因果工作量为 $\sum_{r=0}^{P-1} (r + \frac{1}{2})c^2 = \frac{1}{2} P^2 c^2$，理想均摊耗时为 $T_{\text{ideal}} \propto \frac{1}{2} P c^2$。故全局平均硬件利用率为：
   $$\eta_{\text{naive}} = \frac{T_{\text{ideal}}}{T_{\text{naive}}} = \frac{\frac{1}{2} P c^2}{\left(P - \frac{1}{2}\right) c^2} = \frac{P}{2P - 1} \xrightarrow{P \to \infty} 50\%$$

当 $P = 4$ 时利用率仅为 $4/7 \approx 57.1\%$；当 $P = 8$ 时降至 $8/15 \approx 53.3\%$；当 $P \to \infty$ 时近乎**白白浪费 50% 的昂贵 GPU 算力**！

### 4.2 解法一：Striped Attention 的精确索引推导（为什么丢弃首 Query 和尾 Key？）

**Striped Attention**（Brandon et al., 2023，Lecture 13 Slides 26–27）采用步长为 $P$ 的交错（取模）分配策略：

- Rank $r$ 的本地第 $a$ 个查询 token（$a \in \{0, \dots, c-1\}$）对应全局索引 $i = a P + r$；
- Rank $s$ 的本地第 $b$ 个键 token（$b \in \{0, \dots, c-1\}$）对应全局索引 $j = b P + s$。

将两者代入因果掩码条件 $j \le i$：

$$b P + s \le a P + r \iff (b - a) P \le r - s$$

由于 $r, s \in \{0, \dots, P-1\}$，差值满足 $-(P-1) \le r - s \le P - 1$，因此上述不等式严格等价于两种简单情形：

1. **情形 A（$s \le r$，即 $r - s \in [0, P-1]$）**：
   $$(b - a) P \le r - s < P \iff b \le a$$
   这正是本地索引 $(a, b)$ 上的**标准下三角因果掩码**！直接调用 `FlashAttn(Q_r, K_s, V_s, causal=True)` 即可，有效计算量 $\frac{c(c+1)}{2}$。
2. **情形 B（$s > r$，即 $r - s \in [-(P-1), -1]$）**：
   $$(b - a) P \le r - s < 0 \iff b \le a - 1$$
   这要求**严格下三角掩码**（主对角线 $a = b$ 必须被掩码掉！）：
   - 当 $a = 0$ 时没有任何 $b \ge 0$ 满足 $b \le -1$，故第 0 个查询 $Q_r[0]$ 在本块无有效键；
   - 当 $b = c - 1$ 时没有任何 $a \le c - 1$ 满足 $c - 1 \le a - 1$，故最后一个键 $K_s[c-1]$ 不会被任何查询关注；
   - 令偏移后的局部索引 $a' = a - 1 \in [0, c-2]$，则条件 $b \le a - 1$ 恰好化为 **$b \le a'$**！
   - **完美解释 Slide 27 的核函数复用技巧**：只需切片丢弃第一个 Query 与最后一个 Key/Value，直接调用标准因果 FlashAttention 核函数 `FlashAttn(Q_r[1:], K_s[:-1], V_s[:-1], causal=True)`，有效计算量 $\frac{c(c-1)}{2}$！

此时，Rank $r$ 的总有效计算单元数为：

$$W_{\text{striped}}(r) = (r + 1) \cdot \frac{c(c+1)}{2} + (P - 1 - r) \cdot \frac{c(c-1)}{2} = \frac{1}{2} P c^2 + \left(r - \frac{P - 1}{2}\right) c$$

最大偏差项仅为 $O(c)$，相对于主项 $\frac{1}{2} P c^2$ 的相对不平衡度为 $O(1/c) \approx 0.02\%$（当 $c = 4096$），几乎达到 100% 均衡！

### 4.3 解法二：Zig-Zag Ring Attention 的精确 100% 均衡证明

在 `zhuzilin/ring-flash-attention` 工程实践中，比 Striped Attention 更常用的是 **Zig-Zag Ring Attention**（对称折返分片）。其核心思想极其优雅：

1. 将长度为 $N$ 的序列切分为 **$2P$ 个连续子块** $C_0, C_1, \dots, C_{2P-1}$，每个子块长度为 $m = \frac{N}{2P} = \frac{c}{2}$；
2. 采用**首尾对称配对（Zig-Zag）**，将子块 $C_r$ 与镜像子块 $C_{2P - 1 - r}$ 分配给 Rank $r$：
   $$\text{Rank } r \text{ 持有：} \quad Q_r = \big[\, Q^{(r)},\; Q^{(2P-1-r)} \,\big], \qquad (K_r, V_r) = \big[\, (K^{(r)}, V^{(r)}),\; (K^{(2P-1-r)}, V^{(2P-1-r)}) \,\big]$$

我们来**严格证明每张 GPU、每一个 Ring Step 都达到精确 100% 负载均衡**：

- **总工作量证明**：子块 $k \in \{0, \dots, 2P-1\}$ 所需的有效因果计算单元数为 $(k + \frac{1}{2}) m^2$。Rank $r$ 同时负责子块 $r$ 与子块 $2P - 1 - r$，其总工作量为：
  $$W_{\text{zigzag}}(r) = \left[ \left(r + \frac{1}{2}\right) + \left(2P - 1 - r + \frac{1}{2}\right) \right] m^2 = 2P \cdot \left(\frac{N}{2P}\right)^2 = \frac{N^2}{2P} = W_{\text{ideal}}$$
  与 Rank 编号 $r$ **完全无关**，误差严格为 $0$！

- **逐轮同步负载均衡证明**：考虑任意非自身交互步（Rank $r$ 收到 Rank $s$ 的 KV，$r \ne s$），观察 $Q_r$ 的两半 $(r, 2P-1-r)$ 与 $K_s$ 的两半 $(s, 2P-1-s)$ 的大小关系：
  - **若 $s < r$**（从而 $2P - 1 - s > 2P - 1 - r$）：
    - $Q^{(r)}$ 可看 $K^{(s)}$（因 $s < r$），不能看 $K^{(2P-1-s)}$（因 $r < 2P-1-s$）；
    - $Q^{(2P-1-r)}$ 可看 $K^{(s)}$（因 $s < 2P-1-r$），不能看 $K^{(2P-1-s)}$（因 $2P-1-r < 2P-1-s$）；
    - **结论**：本轮仅需计算 **`FlashAttn(Q_r, K_s[:m], V_s[:m], causal=False)`**（完整 $Q_r$ 对前半块 $K_s$），工作量精确等于 $(2m) \times m = 2 m^2 = \frac{1}{2} c^2$！
  - **若 $s > r$**（从而 $2P - 1 - s < 2P - 1 - r$）：
    - $Q^{(r)}$ 对 $K_s$ 的两半均被完全掩码跳过；
    - $Q^{(2P-1-r)}$ 对 $K_s$ 的两半均完全有效（因 $s < 2P-1-r$ 且 $2P-1-s < 2P-1-r$）；
    - **结论**：本轮仅需计算 **`FlashAttn(Q_r[m:], K_s, V_s, causal=False)`**（后半块 $Q_r$ 对完整 $K_s$），工作量精确等于 $m \times (2m) = 2 m^2 = \frac{1}{2} c^2$！
  - **若 $s = r$**（Step 0 本地块）：直接调用 `FlashAttn(Q_r, K_r, V_r, causal=True)`，工作量精确等于 $\frac{1}{2}(2m)^2 = 2m^2 = \frac{1}{2} c^2$！

**每一张 GPU 在每一个 Ring Step 的计算量都严格等于 $\frac{1}{2} c^2$，零气泡、零空闲、零不平衡！**

### 4.4 4-GPU 因果负载均衡对比图（ASCII 调度矩阵）

对比 4-GPU 下 Naive Contiguous（Slide 25 的 `A..P` 网格）与 Zig-Zag 8-Chunk 对称分片在每一轮的计算负载（用 `▓` 表示有效计算，`·` 表示被因果掩码跳过）：

```text
=== (A) Naive Contiguous Sharding (P=4, 4x4 Grid A..P) ===
       K0   K1   K2   K3         Per-Rank Active Work:
  Q0 [ ◺A | ·B | ·C | ·D ]  -->  Rank 0: 0.5 blocks (IDLE in Rounds 2, 3, 4!)
  Q1 [ ▓E | ◺F | ·G | ·H ]  -->  Rank 1: 1.5 blocks (IDLE in Rounds 3, 4!)
  Q2 [ ▓I | ▓J | ◺K | ·L ]  -->  Rank 2: 2.5 blocks (IDLE in Round 4!)
  Q3 [ ▓M | ▓N | ▓O | ◺P ]  -->  Rank 3: 3.5 blocks (BOTTLENECK every round!)
  Wall-clock = 0.5 + 1.0 + 1.0 + 1.0 = 3.5 blocks (Utilization = 2.0 / 3.5 = 57.1%)

=== (B) Zig-Zag Ring Attention (P=4, 2P=8 Sub-chunks C0..C7) ===
  Rank 0 owns [C0, C7]   Rank 1 owns [C1, C6]
  Rank 2 owns [C2, C5]   Rank 3 owns [C3, C4]

  Step | Rank 0 [C0,C7]       | Rank 1 [C1,C6]       | Rank 2 [C2,C5]       | Rank 3 [C3,C4]
  -----+----------------------+----------------------+----------------------+---------------------
   t=0 | self causal (0.5 blk)| self causal (0.5 blk)| self causal (0.5 blk)| self causal (0.5 blk)
   t=1 | Q[C7] x KV[C3,C4]    | Q[C1,C6] x KV[C0]    | Q[C2,C5] x KV[C1]    | Q[C3,C4] x KV[C2]
       |  (0.5 blk, full)     |  (0.5 blk, full)     |  (0.5 blk, full)     |  (0.5 blk, full)
   t=2 | Q[C7] x KV[C2,C5]    | Q[C6] x KV[C3,C4]    | Q[C2,C5] x KV[C0]    | Q[C3,C4] x KV[C1]
       |  (0.5 blk, full)     |  (0.5 blk, full)     |  (0.5 blk, full)     |  (0.5 blk, full)
   t=3 | Q[C7] x KV[C1,C6]    | Q[C6] x KV[C2,C5]    | Q[C5] x KV[C3,C4]    | Q[C3,C4] x KV[C0]
       |  (0.5 blk, full)     |  (0.5 blk, full)     |  (0.5 blk, full)     |  (0.5 blk, full)
  -----+----------------------+----------------------+----------------------+---------------------
  Wall-clock = 0.5 + 0.5 + 0.5 + 0.5 = 2.0 blocks (Utilization = 2.0 / 2.0 = 100.0%!)
```

### 4.5 三种 Ring Attention 变体工程对比

| 维度 | Naive Ring Attention | Striped Attention | Zig-Zag Ring Attention |
| :--- | :---: | :---: | :---: |
| **因果负载平衡度** | 极差（最慢/最快 $= 2P-1$，利用率 $\to 50\%$） | 近乎完美（偏差 $O(1/c)$） | **精确 100%（零偏差）** |
| **非对角轮次核函数模式** | 稠密全块或完全跳过 | 每轮均为因果半块（`causal=True`，有边界切片 `Q[1:], K[:-1]`） | **稠密全块（`causal=False`）**，Tensor Core 调度更规整、无对角掩码分支开销 |
| **Token 内存局部性与 RoPE 兼容性** | 连续段，最友好 | Token 步长 $P$ 交错，需额外重排与非连续位置索引 | 仅 2 个连续子段，重排开销极低，对 RoPE / 变长打包（varlen）极友好 |
| **单轮通信字节数** | $2cd \cdot b_{\text{elem}}$ | $2cd \cdot b_{\text{elem}}$ | $2cd \cdot b_{\text{elem}}$（完全一致） |

<div class="callout" markdown="1">
**为什么工业界（如 Llama-3 405B 128K 训练与 Megatron-Core CP）普遍首选 Zig-Zag 而非 Striped？**

除了精确 100% 均衡与仅需 2 段连续切片外，**核函数执行效率**是决定性因素：在 Striped Attention 中，所有 $P$ 轮都必须开启 `causal=True`（存在对角线 Tile 内部半满计算和索引边界判断，且 `Q[1:], K[:-1]` 会破坏 128-byte 对齐影响 TMA / `cp.async` 向量化加载）；而 Zig-Zag 在全部 $P - 1$ 个非自身轮次中都是**规整的 `causal=False` 稠密矩阵乘**，且起始地址天然满足 128-byte 对齐，因此在 H100 上能获得显著更高的 FlashAttention 持续 TFLOP/s。
</div>

---

## 五、统一视角：从 Ring Attention 到 Flash-Decoding

Lecture 13 的最后两页（Slides 28–29）将视角从多卡训练（Ring Attention）切换至单卡长上下文推理（Flash-Decoding），二者在数学本质上是**完全同构的 KV 维规约算法**，只是并行硬件层级与瓶颈不同：

| 对比维度 | Ring Attention（多卡训练 / Prefill） | Flash-Decoding（单卡 Decode） |
| :--- | :--- | :--- |
| **核心瓶颈** | HBM **显存容量墙**（单卡放不下百万 token 激活） | **SM 并行度不足**（$S_q = 1$、小 Batch 下仅启动极少 Thread Blocks，HBM 带宽利用率极低） |
| **并行切分轴** | 沿 $Q$ 与 $K, V$ 序列维跨 **多张 GPU** 切分 | 沿 $K, V$ 序列维（Split-K）跨 **单卡多个 SM / Thread Blocks** 切分 |
| **状态传输介质** | NVLink / InfiniBand（P2P 环形通信） | 片外 HBM（Split-K 中间局部输出 `partial_O` 与 `partial_LSE` 缓冲） |
| **最终合并算子** | 每步调用 `update_out_and_lse`（Sigmoid / LSE 归约） | Stage 2 轻量级 Reduction Kernel（完全相同的 LSE 加权归约） |

无论是在 64 张 H100 上训练 1M 上下文，还是在 1 张 H100 的 132 个 SM 上解码 128K KV Cache，支撑分布式与并行精确注意力的底层不变式永远只有那条核心公式：

$$O = \sum_{j} e^{\mathrm{LSE}_j - \mathrm{LSE}_{\text{total}}} O_j$$

---

## 六、深度推导与自测思考题

{% details 自测题 1：H100 跨节点 InfiniBand 与 GQA 下的零通信开销临界长度精确测算 %}
**题目**：某集群使用 32 张 NVIDIA H100 SXM5（分布在 4 个节点，每节点 8 卡），节点内采用 NVLink 4.0（双向 900 GB/s），节点间每张 GPU 配备 1 张 400 Gb/s InfiniBand NDR 网卡（全双工单向 50 GB/s，双向 100 GB/s）。现训练一个类 Llama-3 70B 模型（BF16，$H_q = 64, H_{kv} = 8, d_h = 128$），采用 **Zig-Zag 因果 Ring Attention**，假设本地 FlashAttention-2 核函数的持续有效算力为 $F_{\text{eff}} = 640\text{ TFLOP/s}$。

1. 若不考虑分层拓扑，直接将 32 张 GPU 连成逻辑大环（瓶颈受限于跨节点 InfiniBand 链路），求实现**零通信开销**所需的最小每卡序列块长 $c_{\min}$ 及最小总上下文长度 $N_{\min} = 32 c_{\min}$；
2. 若模型改为 MHA（$H_{kv} = 64, g = 1$），$N_{\min}$ 将变为多少？说明 GQA 对超长上下文跨节点扩展的架构意义。

**参考解答**：

1. **Zig-Zag 因果 GQA 情形**：
   - GQA 压缩比 $g = H_q / H_{kv} = 64 / 8 = 8$；
   - 因果掩码下 Zig-Zag 每步平均有效前向计算量（恰好等于每步实际计算量）：
     $$\mathrm{FLOPs}_{\text{step}} = 2 c^2 d, \qquad d = H_q d_h = 8192$$
     计算耗时：
     $$T_{\text{comp}} = \frac{2 c^2 d}{F_{\text{eff}}}$$
   - 单步环形通信发送与接收 $(K_j, V_j)$，其维度为 $d_{kv} = H_{kv} d_h = d / g$，BF16 下 $b_{\text{elem}} = 2$ bytes：
     - 单向发送字节数 $= 2 c (d / g) \cdot b_{\text{elem}}$；
     - 跨节点瓶颈由单向链路带宽 $B_{\text{uni}} = 50\text{ GB/s}$（等价于全双工双向 $B_{\text{bi}} = 100\text{ GB/s}$）决定：
       $$T_{\text{comm}} = \frac{2 c (d / g) \cdot b_{\text{elem}}}{B_{\text{uni}}} = \frac{4 c (d / g) \cdot b_{\text{elem}}}{B_{\text{bi}}}$$
   - 令 $T_{\text{comp}} \ge T_{\text{comm}}$：
     $$\frac{2 c^2 d}{F_{\text{eff}}} \ge \frac{2 c (d / g) \cdot b_{\text{elem}}}{B_{\text{uni}}} \implies c_{\min} = \frac{F_{\text{eff}} \cdot b_{\text{elem}}}{g \cdot B_{\text{uni}}}$$
   - 代入数值：
     $$c_{\min} = \frac{640 \times 10^{12} \times 2}{8 \times 50 \times 10^9} = \frac{1.28 \times 10^{15}}{4 \times 10^{11}} = 3{,}200\text{ tokens/GPU}$$
   - 32 卡集群最小总上下文长度：
     $$N_{\min} = 32 \times 3{,}200 = 102{,}400 \approx 100\text{K tokens}$$
   也就是说，只要上下文长度达到 128K，即便直接跑跨节点 InfiniBand 逻辑大环，也能实现近乎 100% 通信隐藏！

2. **MHA（$g = 1$）情形**：
   - $c_{\min}^{\text{MHA}} = 8 \times 3{,}200 = 25{,}600\text{ tokens/GPU}$；
   - $N_{\min}^{\text{MHA}} = 32 \times 25{,}600 = 819{,}200 \approx 800\text{K tokens}$。
   - **架构意义**：在 MHA 下，128K 上下文在 32 卡上跑 Ring Attention 会严重受限于 InfiniBand 带宽（通信时间是计算时间的 $6.4\times$）；而 GQA 不仅缩减了推理期的 KV Cache 显存，还将训练期 Context Parallelism 的跨节点通信量直接降低了 $g = 8\times$，使跨节点长上下文训练成为可能。
{% enddetails %}

{% details 自测题 2：证明 `out - sigmoid(L2 - L1) * (out - block_out)` 与朴素指数加权的代数等价性，并分析 `L1 = -inf` 边界行为 %}
**题目**：
1. 严格证明以下更新式：
   $$O_{\text{new}} = O_1 - \sigma(L_2 - L_1)(O_1 - O_2), \qquad L_{\text{new}} = L_1 - \mathrm{logsigmoid}(L_1 - L_2)$$
   与精确块合并公式 $O_{\text{new}} = \frac{e^{L_1} O_1 + e^{L_2} O_2}{e^{L_1} + e^{L_2}}$ 及 $L_{\text{new}} = \log(e^{L_1} + e^{L_2})$ 恒等。
2. 在实际工程中，若第一步收到的是一个**完全被因果掩码遮蔽的块**（或初始状态设为 $O_1 = 0, L_1 = -\infty$），上述 Sigmoid 写法会出现什么数值行为？工程上应如何处理首块初始化？

**参考解答**：

1. **代数等价证明**：
   - 由 $\sigma(x) = \frac{1}{1 + e^{-x}}$，分子分母同乘 $e^{L_2}$ 得：
     $$\sigma(L_2 - L_1) = \frac{1}{1 + e^{L_1 - L_2}} = \frac{e^{L_2}}{e^{L_1} + e^{L_2}}$$
   - 因此：
     $$O_1 - \sigma(L_2 - L_1)(O_1 - O_2) = \bigl(1 - \sigma(L_2 - L_1)\bigr) O_1 + \sigma(L_2 - L_1) O_2 = \frac{e^{L_1}}{e^{L_1} + e^{L_2}} O_1 + \frac{e^{L_2}}{e^{L_1} + e^{L_2}} O_2$$
   - 对 $L_{\text{new}}$：
     $$L_1 - \mathrm{logsigmoid}(L_1 - L_2) = L_1 - \log\left(\frac{e^{L_1}}{e^{L_1} + e^{L_2}}\right) = L_1 - \bigl(L_1 - \log(e^{L_1} + e^{L_2})\bigr) = \log(e^{L_1} + e^{L_2})$$
   证毕。

2. **`L1 = -inf` 边界陷阱分析**：
   - 若将 $L_1$ 初始化为 $-\infty$，且块 2 正常（$L_2$ 为有限值），则 $L_1 - L_2 = -\infty$，于是 $\mathrm{logsigmoid}(-\infty) = -\infty$，计算 $L_{\text{new}} = L_1 - \mathrm{logsigmoid}(L_1 - L_2)$ 时会出现 **`(-inf) - (-inf) = NaN`**！
   - 若两个块都是 $-\infty$，则 $L_2 - L_1 = \text{NaN}$，同样污染全部状态。
   - **工程标准处理（见 `zhuzilin/ring-flash-attention`）**：
     1. 不使用 `L1 = -inf` 初始化，而是将 `out = None, lse = None`，在**第一个有效块**到达时直接赋值 `out = block_out.to(torch.float32)` 与 `lse = block_lse.transpose(-2, -1).unsqueeze(-1)`；
     2. 对于因果掩码中完全为空的块（在 Naive Ring Attention 中出现），在调度层直接 `continue` 跳过核函数调用与 LSE 合并；
     3. 若某行在局部块内全被自定义掩码遮蔽导致 `block_lse == -inf`，需额外通过 `torch.where(torch.isinf(block_lse), ...)` 或 `torch.logaddexp(lse, block_lse)` 防护。
{% enddetails %}

{% details 自测题 3：手工推演 $P=4, N=16$ 下 Striped Attention 的 `host_id < round` 因果掩码边界 %}
**题目**：设 $P = 4$ 台 GPU，总序列长度 $N = 16$（每张 GPU 持有 $c = 4$ 个 token）。采用 Striped Attention 重排后，各 GPU 持有的全局 token 索引为：
- Rank 0: `[0, 4, 8, 12]`
- Rank 1: `[1, 5, 9, 13]`
- Rank 2: `[2, 6, 10, 14]`
- Rank 3: `[3, 7, 11, 15]`

请写出 Rank 1（$Q_1$ 对应全局索引 `[1, 5, 9, 13]`）与 Rank 2（$K_2$ 对应全局索引 `[2, 6, 10, 14]`）之间的 $4 \times 4$ 精确因果掩码矩阵（有效位置标 `1`，掩码位置标 `0`），并验证为什么丢弃 $Q_1$ 的第一个元素与 $K_2$ 的最后一个元素后，子矩阵恰好变为标准 $3 \times 3$ 因果下三角矩阵。

**参考解答**：

对比 $Q_1 = [1, 5, 9, 13]$（行索引 $i$）与 $K_2 = [2, 6, 10, 14]$（列索引 $j$），逐元素检查 $j \le i$：

```text
             K_2 (Rank 2):
             j=2   j=6   j=10  j=14
Q_1 i=1   [   0     0     0     0  ]  <-- 全部被掩码！第 0 行 Q_1[0] 无任何有效键
    i=5   [   1     0     0     0  ]
    i=9   [   1     1     0     0  ]
    i=13  [   1     1     1     0  ]
                                ^
                                +-- 全部被掩码！第 3 列 K_2[3] 不被任何查询关注
```

观察去掉第 0 行（`Q_1[1:] = [5, 9, 13]`）和最后一列（`K_2[:-1] = [2, 6, 10]`）后的 $3 \times 3$ 子矩阵：

```text
             K_2[:-1]:
             j=2   j=6   j=10
Q_1[1:]:
    i=5   [   1     0     0  ]
    i=9   [   1     1     0  ]
    i=13  [   1     1     1  ]
```

它**精确地是一个标准的 $3 \times 3$ 因果下三角矩阵**！

- 因此在实现中，无需编写“严格下三角（主对角线为 0）”的特殊 FlashAttention 核函数，只需执行：
  1. `block_out_sub, block_lse_sub = flash_attn_func(Q_1[1:], K_2[:-1], V_2[:-1], causal=True)`；
  2. 将 `block_out_sub` 与 `block_lse_sub` 仅合并到 `out[1:]` 与 `lse[1:]` 上，保持 `out[0], lse[0]` 不变即可！
- 同时可以看到，在 Rank 1 自己与 Rank 0（$s = 0 < r = 1$）交互时，$Q_1 = [1, 5, 9, 13]$ 对 $K_0 = [0, 4, 8, 12]$ 的主对角线满足 $0 \le 1, 4 \le 5, 8 \le 9, 12 \le 13$，直接是完整的 $4 \times 4$ 标准因果下三角矩阵（$10$ 个有效元素），而对 $K_2$ 则是 $6$ 个有效元素（差值恰为 $c = 4$），完美印证了前文推导的 $O(c)$ 微小偏差公式。
{% enddetails %}
