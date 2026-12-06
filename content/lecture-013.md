本讲由 **Andreas Köpf** 于 2024 年 4 月 6 日在 **CUDA-MODE Lecture 13** 主讲，主题为 **Ring Attention（跨设备序列并行注意力机制）**。课程从超长上下文多模态大模型面临的显存墙出发，定量剖析了序列长度扩展下的 FLOPS 缩放规律，逐步推导了支撑 FlashAttention 与 Ring Attention 的核心数学工具——数值稳定的分块 **Log-Sum-Exp（LSE）在线合并算法**，进而完整讲解了 **Ring Attention 环形通信计算重叠架构**、自回归因果掩码下的负载失衡问题与 **Striped Attention** 重排方案，并延伸至长上下文解码优化 **Flash-Decoding**。文末完整收录了本讲配套实验 Notebook `howto_log_sum_exp.ipynb` 的全部代码、运行输出与工程注释，以及课程附带的 `FLOPS_scaling_attention_sequence_length.ods` 完整测算数据。

---

## 一、课程概览与超长上下文动机（Slides 1–7）

### 1.1 课程提纲（Slides 1–2）

本讲标题为 **Ring Attention: Sequence Parallel Attention Across Devices**，整体内容由五个递进模块构成：

1. **动机（Motivation）**：长上下文 Transformer 与多模态世界模型应用；
2. **基础回顾（Recap）**：标准注意力（Vanilla Attention）、在线 Softmax（Online Softmax）与 Log-Sum-Exp；
3. **Ring Attention**：跨多设备的序列并行与环形 KV 通信-计算重叠；
4. **Striped Attention**：解决因果掩码（Causal Masking）导致的环形负载失衡；
5. **Flash-Decoding**：解决长上下文逐 token 推理阶段 GPU 利用率不足的问题。

### 1.2 长上下文 LLM 与多模态世界模型时代（Slides 3–5）

近年来大语言模型的上下文窗口长度呈指数级跃升（参考 Google Blog 统计），代表性模型包括：

- **GROK-1**：8K 上下文；
- **DBRX**：32K 级别上下文；
- **MPT**：65K 上下文（采用 ALiBi 位置编码）；
- **Yarn-Mistral-128k**：128K 上下文；
- **LWM-1M（Large World Model）**：支持高达 100 万（1M）token 的上下文长度（项目主页：`largeworldmodel.github.io`）。

超长上下文能力使单一模型能够直接处理整本图书、超长技术文档、完整网页内容、长周期对话历史、大型代码仓库、高分辨率图像、长段音频乃至完整视频流，推动人工智能向**多模态世界模型（Multi-modal World Models）**演进：

- **LLaVA**：面向 `image-text` 的视觉-语言理解；
- **LWM（Large World Model）**：面向 **Any-to-Any 自回归预测**，在同一序列框架下统一支持 `text`、`image`、`video`、`video-text`、`text-video`、`image-text` 与 `text-image` 等任意模态组合。

### 1.3 核心挑战：显存墙（Slide 6）

当上下文扩展至数百万甚至上亿 token 时，单卡显存容量成为不可逾越的物理瓶颈。正如 Hao Liu 等人在《Ring Attention》（2023）中所指出：

> “在 batch size 为 1 的情况下，即便是隐藏维度仅为 1024 的小型模型，处理 1 亿（100 million）个 token 也需要超过 **1000 GB** 显存。”

即使引入 FlashAttention 将注意力激活显存复杂度从 $O(s^2)$ 降至与序列长度呈线性关系 $O(s)$，前向与反向传播期间仍然必须**物化（materialize）**并驻留以下张量：

- 输入张量 $Q, K, V$；
- 注意力输出张量 $O$；
- 用于反向传播重计算的每行统计量 $\text{LSE}$（Log-Sum-Exp）；
- 反向传播梯度 $\mathrm{d}O$（`dout`）。

对比当时及规划中的顶级数据中心 GPU 单卡 HBM 显存容量：

| GPU 型号 | 单卡 HBM 显存容量 | 备注 |
| :--- | :---: | :--- |
| **NVIDIA H200** | 141 GB | HBM3e |
| **AMD MI300X** | 192 GB | HBM3 |
| **NVIDIA GB200 (Blackwell)** | 288 GB | 2024 年末上市（单颗 B200 / 双芯片配置参考） |

可见单张 GPU 的显存上限远不足以容纳百万至亿级 token 的完整序列状态，必须将序列维度本身切分到多张 GPU 上并行存储与计算。

### 1.4 长上下文注意力的三类技术路线（Slide 7）

针对长上下文注意力计算，工程界与学术界主要沿三条技术路线演进：

- **路线 A：近似注意力（Approximation）**：例如稀疏注意力（Sparse Attention）、低秩近似（Low-Rank / LoRA 类方法），通过牺牲部分全局精确交互换取复杂度降低；
- **路线 B：检索增强（RAG / Vector-DBs）**：借助向量数据库、近似最近邻搜索（ANN Search）与局部敏感哈希（LSH）在外部检索相关片段；
- **路线 C：精确暴力分块计算（Brute-force Compute: Tiling, Blockwise）**：保持数学上 **100% 精确注意力**，通过片上分块（FlashAttention）与跨设备序列分块（Ring Attention）突破显存限制并逼近硬件算力极限。本讲聚焦于路线 C。

---

## 二、标准注意力与 FLOPS 缩放规律（Slides 8–10）

### 2.1 标准注意力的二次显存瓶颈（Slide 8）

标准缩放点积注意力定义为：

$$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(QK^T\right) V$$

（工程实现中通常包含缩放因子 $1/\sqrt{d_k}$）。在朴素实现中，中间注意力分数矩阵 $S = QK^T \in \mathbb{R}^{s \times s}$ 与归一化后的概率矩阵 $P = \mathrm{softmax}(S) \in \mathbb{R}^{s \times s}$ 均需完整写回 HBM，导致**显存复杂度与序列长度 $s$ 成二次方关系 $O(s^2)$**。

### 2.2 FLOPS 随序列长度的缩放分析（Slide 9 与附表测算）

许多人直觉认为 $O(s^2)$ 的注意力计算会在较短序列时立即压垮总算力，但 Hao Liu 等人在《Ring Attention》Appendix D 中给出了一个反直觉的结论：**随着模型隐藏维度 $h$ 增大，序列长度增加所带来的单 token 计算代价比例反而下降**。

单层 Transformer 的总计算量可近似表示为：

$$\mathrm{FLOPS}(s, h) = 24 s h^2 + 4 s^2 h$$

其中 $s$ 为序列长度（`seqlen`），$h$ 为模型隐藏层维度（`hidden-dim`）：

- **第一项 $24 s h^2$**：来自线性投影（$Q, K, V, O$ 投影共 $8 s h^2$）与前馈网络 FFN（若中间维度为 $4h$ 则为 $16 s h^2$），随 $s$ 呈**线性增长**；
- **第二项 $4 s^2 h$**：来自注意力矩阵乘（$QK^T$ 与 $PV$ 各 $2 s^2 h$），随 $s$ 呈**二次方增长**。

两者相等的临界交叉点位于：

$$4 s^2 h = 24 s h^2 \implies s = 6h$$

给定固定 $h$，渐近复杂度终究是 $O(s^2)$——**序列长度的二次项最终一定会追上你，但临界点比多数人想象的来得更晚**。

以下为本讲配套表格 `FLOPS_scaling_attention_sequence_length.ods` 中给出的完整数值测算结果（以 $h = 8096$、基准序列长度 $s_1 = 4096$ 为参照，逐步放大至 $s_2 = 1{,}048{,}576$）：

| 缩放倍数 | 序列长度 $s_2$ | 线性项 $24 s_2 h^2$ | 注意力二次项 $4 s_2^2 h$ | 总计算量 $\mathrm{FLOPS}(s_2)$ | 总 FLOPS 倍数 $\frac{\mathrm{FLOPS}(s_2)}{\mathrm{FLOPS}(s_1)}$ | 单 Token FLOPS 倍数 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $1\times$（基准） | $4{,}096$ | $6.44 \times 10^{12}$ | $5.43 \times 10^{11}$ | $6.99 \times 10^{12}$ | $1.00\times$ | $1.00\times$ |
| $2\times$ | $8{,}192$ | $1.29 \times 10^{13}$ | $2.17 \times 10^{12}$ | $1.51 \times 10^{13}$ | $2.16\times$ | $1.08\times$ |
| $4\times$ | $16{,}384$ | $2.58 \times 10^{13}$ | $8.69 \times 10^{12}$ | $3.45 \times 10^{13}$ | $4.93\times$ | $1.23\times$ |
| $8\times$ | $32{,}768$ | $5.15 \times 10^{13}$ | $3.48 \times 10^{13}$ | $8.63 \times 10^{13}$ | $12.35\times$ | $1.54\times$ |
| $16\times$ | $65{,}536$ | $1.03 \times 10^{14}$ | $1.39 \times 10^{14}$ | $2.42 \times 10^{14}$ | $34.66\times$ | $2.17\times$ |
| $32\times$ | $131{,}072$ | $2.06 \times 10^{14}$ | $5.56 \times 10^{14}$ | $7.63 \times 10^{14}$ | $109.14\times$ | $3.41\times$ |
| $64\times$ | $262{,}144$ | $4.12 \times 10^{14}$ | $2.23 \times 10^{15}$ | $2.64 \times 10^{15}$ | $377.55\times$ | $5.90\times$ |
| $128\times$ | $524{,}288$ | $8.25 \times 10^{14}$ | $8.90 \times 10^{15}$ | $9.73 \times 10^{15}$ | $1392.14\times$ | $10.88\times$ |
| $256\times$ | $1{,}048{,}576$ | $1.65 \times 10^{15}$ | $3.56 \times 10^{16}$ | $3.73 \times 10^{16}$ | $5332.45\times$ | $20.83\times$ |

附表中同时列出了不同规模模型的隐藏维度 $h$ 参考值（对应交叉点 $s = 6h$）：

| 模型 | 隐藏维度 $h$ | 注意力与 FFN 计算量交叉点 $s = 6h$ |
| :--- | :---: | :---: |
| **Llama 7B** | $4{,}096$ | $24{,}576$ |
| **Llama 13B** | $5{,}140$（注：原表数值；标准为 $5{,}120$） | $\approx 30{,}840$ |
| **Llama 33B** | $7{,}168$ | $43{,}008$ |
| **Llama 65B** | $8{,}192$ | $49{,}152$ |
| **GPT-3 175B** | $12{,}288$ | $73{,}728$ |
| **Fantasy 1T** | $36{,}864$ | $221{,}184$ |

可以看到，对于 $h \approx 8192$ 的 65B 级别模型，序列长度扩展到 32K 时单 token FLOPS 仅增加至 4K 时的 $1.54\times$；直到 64K 附近二次项才刚刚反超线性项；而扩展至 1M token 时，单 token 计算量达到 4K 的 $20.83\times$。

### 2.3 注意力分块计算的症结：Softmax（Slide 10）

矩阵乘法天然易于沿维度切分累加，但 **Softmax** 操作构成了注意力分块的根本障碍：

- Softmax 必须作用在分数矩阵 $S = QK^T$ 的**一整行（full row）**上，每个输出元素都依赖于整行所有元素的指数和分母 $\sum_j e^{S_{ij}}$；
- 为了实现 **FlashAttention**（单卡 SRAM 分块）与 **Ring Attention**（多卡序列分块），必须能够仅依靠**局部块的统计量**在线/分块地计算并精确修正 Softmax 及其后的值投影输出。

---

## 三、逐步推导分块 Log-Sum-Exp 更新机制（Slides 11–18）

幻灯片第 11–18 页与配套 Notebook `howto_log_sum_exp.ipynb` 同步演进，从朴素 Softmax 一步步推导出工业级 `ring-flash-attention` 的分块输出更新公式。

### 3.1 从朴素 Softmax 到分块合并（Slides 11–14）

1. **定义朴素 Softmax 并校验（Slide 11）**：直接计算 $\exp(x) / \sum \exp(x)$，对于标准正态分布的小输入与 `torch.softmax()` 一致。
2. **数值不稳定性暴露（Slide 12）**：当输入向量元素较大（如 `x * 100`）时，FP32 下 $e^x$ 迅速溢出为 `inf`，导致 `inf / inf = nan`。
3. **目标：将 Softmax 切分为多块（Slide 13）**：将向量 $x$ 切分为两块 $x_1, x_2$，各自独立计算局部 Softmax $s_1, s_2$，核心问题是如何仅利用 $s_1, s_2$ 还原全局结果 `target`。
4. **利用 `sum_exp` 撤销局部归一化（Slide 14）**：每个局部输出 $s_k$ 实质上是被各自的局部指数和 $\text{sum\_exp}_k = \sum_{i \in B_k} e^{x_i}$ 除过的结果。只要保存每个块的 `sum_exp`，就能先乘回 $\text{sum\_exp}_k$“撤销”局部归一化，再除以全局总和 $\text{sum\_exp}_1 + \text{sum\_exp}_2$，完成多块无损合并。

### 3.2 数值稳定的 Log-Sum-Exp 合并技巧（Slide 15）

为了同时解决大输入溢出问题与分块合并问题：

1. 利用 Softmax 的**平移不变性**（$\mathrm{softmax}(x + c) = \mathrm{softmax}(x)$），减去块内最大值 $m = \max(x)$ 定义 `stable_softmax2(x)`，返回归一化结果与对数指数和：
   $$\mathrm{LSE}(x) = m + \log\left(\sum_i e^{x_i - m}\right)$$
2. 合并两块时，避免直接求 $e^{\mathrm{LSE}_1}$ 与 $e^{\mathrm{LSE}_2}$ 造成再次溢出，而是运用恒等式：
   $$\frac{a}{a + b} = \frac{1}{1 + b / a}$$
   **核心技巧**：将指数域的除法转化为**对数域的减法**（$e^{\mathrm{LSE}_2} / e^{\mathrm{LSE}_1} = e^{\mathrm{LSE}_2 - \mathrm{LSE}_1}$），大幅提升数值稳定性。

### 3.3 推广至 Ring Attention 的值投影合并（Slides 16–18）

Slide 16 指出了从 Softmax 块合并直接过渡到完整 Attention 块合并的关键代数性质：

- FlashAttention 底层核函数在返回局部注意力输出 `block_out` 的同时，也会返回每行的 **`log-sum-exp`（`block_lse`）**；
- 注意力对值矩阵 $V$ 的加权求和 $O = P V$ 是**线性投影（linear projection）**，因此局部注意力输出 $O_k = \mathrm{softmax}(Q K_k^T) V_k$ 可以用与直接 Softmax 分块输出**完全相同的方式**进行重加权修正与增量累加！
- Slide 16–18 特别引用了开源实现 **`zhuzilin/ring-flash-attention`**（`ring_flash_attn/utils.py#L10-L24`）以及 `@fvsmassa` 制作的块级输出动态更新动画（Slide 17）。`zhuzilin/ring-flash-attention` 内部直接调用 Tri Dao 的 FlashAttention 计算本地块，外部用上述 LSE 更新逻辑完成环形聚合。

---

## 四、Ring Attention：跨设备序列并行架构（Slides 19–22）

### 4.1 序列并行基础（Slides 19–20）

- **Sequence Parallelism（Slide 19）**：将一个 Batch 中的长序列沿着**序列长度维度（sequence dimension）**均匀切分到多张 GPU 设备上，每张设备仅保存和计算序列的一小段。
- **注意力层的序列并行（Slide 20，改编自 LASP）**：将 $Q, K, V$ 三个张量沿序列维度均分到 $P$ 台设备，设备 $i$ 初始持有 $(Q_i, K_i, V_i)$。

### 4.2 Ring Attention 核心思想（Slide 21）

Ring Attention 的架构设计建立在五个核心洞察之上：

1. **分块计算顺序任意（Order-invariant）**：对于同一个查询块 $Q_i$，遍历所有键/值块 $(K_j, V_j)$ 并用 LSE 合并的顺序可以任意排列，结果在数学上完全等价；
2. **沿序列切分 QKV**：将整个序列的 $Q, K, V$ 均匀切分到 $N$ 台主机/GPU 上；
3. **构建概念环形拓扑（Conceptual Ring）**：所有设备逻辑上首尾相连组成一个环，用于点对点（P2P）交换 KV 片段；
4. **单轮全覆盖（One Pass Completes）**：每一步中每台设备将当前持有的 $(K, V)$ 块发送给环上的下一台设备，同时从上一台设备接收新的 $(K, V)$ 块；经过 $N$ 步后，每个节点都已看过全序列的每一份 KV 块，该层注意力计算完成；
5. **长序列下的零通信开销（Zero Overhead）**：由于计算当前 KV 块所需时间随块长呈二次方增长，而传输下一块 KV 的通信量仅呈线性增长，当序列足够长时，**异步 P2P 通信可以完全隐藏在本地 FlashAttention 计算背后**。

### 4.3 Ring Attention 算法流程（Slide 22）

每台设备（Rank $r \in \{0, \dots, N-1\}$）固定持有本地查询块 $Q_r$，并维护累加器 $(O_r, \text{LSE}_r)$。算法执行 $N$ 轮环形迭代：

1. **初始化**：将本地持有的 $(K_{\text{curr}}, V_{\text{curr}}) \leftarrow (K_r, V_r)$；
2. **环形主循环（共 $N$ 步，$t = 0, \dots, N-1$）**：
   - **异步通信启动**（若 $t < N - 1$）：在独立通信流上异步发起非阻塞点对点通信，将当前 $(K_{\text{curr}}, V_{\text{curr}})$ 发送给下一跳设备 $(r + 1) \bmod N$，同时从上一跳设备 $(r - 1) \bmod N$ 接收下一轮所需的 $(K_{\text{next}}, V_{\text{next}})$；
   - **本地块计算**：在计算流上调用本地块级 FlashAttention 核函数计算 `block_out, block_lse = FlashAttn(Q_r, K_curr, V_curr)`；
   - **LSE 状态合并**：利用 `_update_out_and_lse` 将 `(block_out, block_lse)` 融合进全局累加器 `(O_r, LSE_r)`；
   - **通信同步与缓冲区切换**：等待本轮异步通信完成，将 `(K_curr, V_curr)` 切换为刚接收到的 `(K_next, V_next)`。
3. **输出**：循环结束后，每台设备上的 $O_r$ 即为精确的全局注意力输出对应分片。反向传播同样沿环形传递 $(K, V)$ 与梯度 $(\mathrm{d}K, \mathrm{d}V)$，实现全程显存与算力分布式扩展。

---

## 五、因果掩码负载失衡与 Striped Attention（Slides 23–27）

### 5.1 自回归模型的因果掩码回顾（Slide 23）

自回归语言模型（如 GPT、Llama）要求当前位置的输出**只能依赖当前及之前的输入 token**。其注意力分数定义为：

$$S_{ij} = \begin{cases} Q_i \cdot K_j^T, & \text{if } \text{Query\_index } i \ge \text{Key\_index } j \\ -\infty, & \text{if } \text{Query\_index } i < \text{Key\_index } j \end{cases}$$

> 注：Slide 23 文本中曾笔误写作 `i <= j else -inf`，而在 Slide 24 中明确写明了正确的掩码方向：`output is 0 if Query_index < Key_index`（即查询位置在键位置之前时被掩码为 $-\infty$，经 Softmax 后权重为 $0$）。

在 FlashAttention 等现代核函数中：

- **无需在显存中物化 $s \times s$ 的掩码矩阵**，掩码条件在核函数内部实时（on-the-fly）判断；
- 对于完全落入上三角（全为 $-\infty$）的 Key 块，核函数直接**跳过计算（skip completely masked key blocks）**，将有效计算量减半。

### 5.2 Ring Attention 在因果掩码下的严重瓶颈（Slides 24–25）

将因果掩码直接套用到朴素连续切分的 Ring Attention 上时，会产生严重的**设备空转与负载失衡**：

- 当某设备持有的查询块索引整体小于当前接收到的键块索引（$\text{Query\_index} < \text{Key\_index}$）时，整个块的输出为 0，该设备本轮直接空闲；
- 然而环形通信是同步推进的——**环上最慢（负载最重）的设备决定了整轮迭代的步调（slowest ring host determines pace）**。

Slide 25 用一个 4 台设备（将 $Q$ 和 $K$ 均切分为 4 段，形成 $4 \times 4 = 16$ 个块 `A`–`P`）的注意力矩阵直观展示了 4 轮 Ring Attention 中各设备分配到的块：

```text
           K0   K1   K2   K3
      Q0 [  A |  B |  C |  D ]   <-- 仅 A 有效（对角三角），B/C/D 全被掩码跳过
      Q1 [  E |  F |  G |  H ]   <-- E 全计算，F 对角三角，G/H 全被掩码跳过
      Q2 [  I |  J |  K |  L ]   <-- I/J 全计算，K 对角三角，L 全被掩码跳过
      Q3 [  M |  N |  O |  P ]   <-- M/N/O 全计算，P 对角三角（满载！）
```

按 Slide 25 给出的 4 轮环形调度顺序：

| 环形轮次 | Device 0 ($Q_0$) | Device 1 ($Q_1$) | Device 2 ($Q_2$) | Device 3 ($Q_3$) | 活跃设备数 / 瓶颈耗时 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 1** | **A**（三角掩码，0.5 块） | **F**（三角掩码，0.5 块） | **K**（三角掩码，0.5 块） | **P**（三角掩码，0.5 块） | 4/4 均衡（0.5 块） |
| **Round 2** | **D**（全掩码，空闲） | **E**（完整计算，1.0 块） | **J**（完整计算，1.0 块） | **O**（完整计算，1.0 块） | 3/4（1 台空闲，瓶颈 1.0 块） |
| **Round 3** | **C**（全掩码，空闲） | **H**（全掩码，空闲） | **I**（完整计算，1.0 块） | **N**（完整计算，1.0 块） | 2/4（2 台空闲，瓶颈 1.0 块） |
| **Round 4** | **B**（全掩码，空闲） | **G**（全掩码，空闲） | **L**（全掩码，空闲） | **M**（完整计算，1.0 块） | 1/4（3 台空闲，瓶颈 1.0 块） |

可以看到，Device 0 在 4 轮中只干了 $0.5$ 个块的活，而 Device 3 干了 $3.5$ 个块的活；由于每轮必须等待最慢的设备完成，总耗时相当于 $0.5 + 1.0 + 1.0 + 1.0 = 3.5$ 块，而 4 台设备均摊的理想耗时仅为 $2.0$ 块，接近一半的 GPU 算力在等待中白白浪费！

### 5.3 解决方案：Striped Attention（重排 QKV）（Slides 26–27）

Brandon 等人（2023）提出的 **Striped Attention（条纹注意力）** 通过在切分前对序列 token 进行**条纹式重排（strided reordering）**根治了负载失衡问题：

- 不再将连续的 $N/P$ 个 token 分配给同一设备，而是按取模方式交错分配：设备 $r$ 持有全局位置为 $r, r+P, r+2P, \dots$ 的 token 对应的 $Q, K, V$；
- 经过重排后，任意两台设备之间的 $(Q_r, K_s)$ 交互块都不再是“全有效”或“全掩码”，而是**全部变成近乎均匀的下三角稀疏块**，每个设备在每一轮的计算量几乎完全一致（Slide 27）；
- **核函数复用技巧（Slide 27）**：当且仅当 `host_id < round`（即当前处理的 Key 块来源设备的条纹起始偏移大于本设备的条纹起始偏移，导致对角线位置上 $Q$ 的索引严格小于 $K$ 的索引）时，只需**丢弃该块中第一个 Query 与最后一个 Key**（将下三角严格偏移一格），随后即可**直接调用标准的因果 FlashAttention 核函数**进行计算，无需编写任何自定义稀疏核函数！

---

## 六、长上下文推理延伸：Flash-Decoding（Slides 28–29）

### 6.1 FlashAttention 在长上下文解码阶段的瓶颈（Slide 28）

FlashAttention 在训练和预填充（Prefill）阶段表现卓越，但在**逐 token 自回归推理（Decoding）**阶段却是次优的：

- FlashAttention 仅沿 **Batch 维度** 和 **Query 序列块维度** 划分线程块（Thread Blocks）进行并行；
- 在解码阶段，每次仅生成 1 个新 token（$S_q = 1$），且推理批大小（batch size）通常较小，导致启动的线程块数量远小于 GPU 上的 SM（Streaming Multiprocessor）数量，**无法占满整张 GPU 的计算与显存带宽资源**（引用 Stanford CRFM Blog *Flash-Decoding* 动画）。

### 6.2 解决方案：Flash-Decoding（Slide 29）

Dao 等人提出的 **Flash-Decoding** 采用了与 Ring Attention 一脉相承的数学思想，只是并行层级从“多卡”下沉到了“单卡内的多 SM”：

1. **沿 KV 序列长度维度并行切分（Split-K）**：将超长 KV Cache 切分为多个块，分配给 GPU 上空闲的大量 SM 并行计算局部注意力输出 $O_j$ 与局部 $\text{LSE}_j$；
2. **最终归约合并（Reduction）**：启动一个轻量级归约核函数，利用完全相同的 **Log-Sum-Exp 重加权合并公式** 将所有分块的 $(O_j, \text{LSE}_j)$ 合并为最终的精确输出 $O$。

由此在单卡长上下文解码中同样实现了近乎满载的 HBM 带宽利用率。

---

## 七、发展脉络、核心论文与代码资源（Slide 30）

Slide 30 总结了该领域从单卡分块到跨设备百万上下文的核心论文演进与开源实现：

| 时间 | 作者 | 论文标题 |
| :--- | :--- | :--- |
| **2022 年 5 月** | Tri Dao et al. | *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* |
| **2023 年 8 月** | Hao Liu et al. | *Blockwise Parallel Transformer for Large Context Models* |
| **2023 年 11 月** | Hao Liu et al. | *Ring Attention with Blockwise Transformers for Near-Infinite Context* |
| **2023 年 11 月** | Brandon et al. | *Striped Attention: Faster Ring Attention for Causal Transformers* |
| **2024 年 2 月** | Hao Liu et al. | *World Models on Million-Length Video and Language With RingAttention* |

推荐开源代码库：

- `zhuzilin/ring-flash-attention`：基于 Tri Dao FlashAttention 构建的高质量开源 Ring Attention / Zig-Zag Ring Attention / Striped Attention 实现；
- `cuda-mode/ring-attention`：`howto_log_sum_exp.ipynb`（本讲配套实验 Notebook，下文完整呈现）。

---

## 八、完整实验 Notebook：`howto_log_sum_exp.ipynb`

以下完整保留本讲配套 Notebook `upstream/lecture_013/howto_log_sum_exp.ipynb` 的全部代码单元、中文逐段讲解及原始运行输出。

### 8.1 引言与朴素 Softmax 验证

在深度使用 `flash-attention` 时，你一定会接触到其返回的 `lse` 值。`lse` 是 **"log-sum-exp"（对数-求和-指数）** 的缩写，可用于以分块（blockwise）且数值稳定的方式计算 Softmax 乃至完整的 Attention。本 Notebook 旨在从零讲清其工作原理。

首先定义一个朴素的 Softmax 函数：

```python
import torch

def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    return x.exp() / x.exp().sum()
```

并验证其输出是否与官方的 `torch.softmax()` 函数一致：

```python
x = torch.randn(10)  # generate normally distributed random numbers
a = torch.softmax(x, dim=-1) # reference output
b = naive_softmax(x) # our naive version

print("a", a)
print("b", b)
print("allclose", torch.allclose(a, b, atol=1e-6))
```

运行输出：

```text
a tensor([0.0695, 0.0043, 0.0450, 0.0530, 0.0109, 0.0142, 0.0665, 0.6751, 0.0143,
        0.0472])
b tensor([0.0695, 0.0043, 0.0450, 0.0530, 0.0109, 0.0142, 0.0665, 0.6751, 0.0143,
        0.0472])
allclose True
```

### 8.2 暴露数值溢出问题

当输入向量包含较大数值时，朴素 Softmax 会出现严重的数值稳定性问题（FP32 下 $e^{89} \approx 4.5 \times 10^{38}$ 即超出最大值 $3.4 \times 10^{38}$ 上溢为 `inf`，进而产生 `nan`）：

```python
naive_softmax(x * 100)
```

运行输出：

```text
tensor([0., 0., 0., 0., 0., 0., 0., nan, 0., 0.])
```

### 8.3 利用 `sum_exp` 实现分块 Softmax

在修复溢出之前，我们先看如何以**分块方式**计算 Softmax。先生成一个随机向量并将其均匀切分为两个等长块，分别在每个块上单独计算 Softmax：

```python
x = torch.randn(10)

x1,x2 = torch.chunk(x, 2)
s1 = naive_softmax(x1)
s2 = naive_softmax(x2)

print("We have:")
print(f"s1 = {s1}")
print(f"s2 = {s2}")

target = naive_softmax(x)
print("We want:")
print(f"target = {target}")
```

运行输出：

```text
We have:
s1 = tensor([0.7998, 0.0296, 0.1147, 0.0265, 0.0294])
s2 = tensor([0.1985, 0.3296, 0.0460, 0.1054, 0.3205])
We want:
target = tensor([0.4914, 0.0182, 0.0705, 0.0163, 0.0181, 0.0766, 0.1271, 0.0177, 0.0406,
        0.1236])
```

观察 `naive_softmax()` 可以发现，每个局部输出都被各自的 `x.exp().sum()` 除过。我们将该标量称为 **"sum exp"**（注意它与 "log sum exp" 的直接对应关系）。只要保留每个块的 `sum_exp`，我们就能“撤销（undo）”局部归一化，并用全局总和重新归一化，从而精确合并多个 Softmax 块：

```python
sum_exp_x1 = x1.exp().sum()
sum_exp_x2 = x2.exp().sum()
s1_corrected = s1 * sum_exp_x1 / (sum_exp_x1 + sum_exp_x2)
s2_corrected = s2 * sum_exp_x2 / (sum_exp_x1 + sum_exp_x2)

print("After correction with help of sum_exp values:")
s_combined = torch.cat([s1_corrected, s2_corrected])
print("s_combined", s_combined)

print("allclose(s_combined, target):", torch.allclose(s_combined, target))
```

运行输出：

```text
After correction with help of sum_exp values:
s_combined tensor([0.4914, 0.0182, 0.0705, 0.0163, 0.0181, 0.0766, 0.1271, 0.0177, 0.0406,
        0.1236])
allclose(s_combined, target): True
```

进一步地，我们可以让局部 Softmax 函数同时返回输出与 `sum_exp`，从而在循环中对任意数量的分块进行累加与统一修正：

```python
from typing import Tuple, Sequence

def naive_softmax2(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    sum_exp = x.exp().sum()
    return x.exp() / sum_exp, sum_exp


def naive_blockwise_softmax(blocks: Sequence[torch.Tensor]) -> torch.Tensor:
    total_sum_exp = 0
    blocks_out = []
    for block in blocks:
        block_softmax, block_sum_exp = naive_softmax2(block)
        blocks_out.append((block_softmax, block_sum_exp))
        total_sum_exp += block_sum_exp

    out = []
    for block_softmax, block_sum_exp in blocks_out:
        out.append(block_softmax * block_sum_exp / total_sum_exp)

    return torch.cat(out)

x_long = torch.randn(20)
chunks = torch.chunk(x_long, 4)
a = naive_blockwise_softmax(chunks)
b = torch.softmax(x_long, dim=-1)
print("a", a)
print("b", b)
print("allclose:", torch.allclose(a, b))
```

运行输出：

```text
a tensor([0.0608, 0.0217, 0.0446, 0.0180, 0.0289, 0.2553, 0.0101, 0.0150, 0.0699,
        0.0231, 0.0672, 0.0388, 0.0186, 0.0126, 0.0731, 0.0132, 0.0191, 0.0362,
        0.1688, 0.0050])
b tensor([0.0608, 0.0217, 0.0446, 0.0180, 0.0289, 0.2553, 0.0101, 0.0150, 0.0699,
        0.0231, 0.0672, 0.0388, 0.0186, 0.0126, 0.0731, 0.0132, 0.0191, 0.0362,
        0.1688, 0.0050])
allclose: True
```

### 8.4 平移不变性与数值稳定的 `stable_softmax2`

接下来解决 Softmax 的数值稳定性问题。首先观察 Softmax 的**平移不变性（shift/translation invariance）**，即 $f(x + a) = f(x)$：

```python
x = torch.randn(8)
print(naive_softmax(x))
print(naive_softmax(x+5))
print(naive_softmax(x-3))
```

运行输出（三行完全一致）：

```text
tensor([0.0107, 0.0226, 0.0729, 0.0937, 0.0722, 0.2008, 0.1214, 0.4057])
tensor([0.0107, 0.0226, 0.0729, 0.0937, 0.0722, 0.2008, 0.1214, 0.4057])
tensor([0.0107, 0.0226, 0.0729, 0.0937, 0.0722, 0.2008, 0.1214, 0.4057])
```

利用该性质，只需在求指数前减去输入向量的最大值 $m = \max(x)$，使得所有指数项的幂次 $\le 0$，即可彻底杜绝上溢：

```python
def stable_softmax(x):
    m = x.max()
    return (x-m).exp() / (x-m).exp().sum()
```

测试其在超大输入下的表现（与官方 `torch.softmax` 逐元素一致）：

```python
large_input = torch.randn(10) * 100

print("naive: ", naive_softmax(large_input))
print("stable: ", stable_softmax(large_input))
print("torch: ", torch.softmax(large_input, dim=-1))
```

运行输出：

```text
naive:  tensor([0., nan, 0., 0., 0., 0., 0., 0., 0., 0.])
stable:  tensor([4.6243e-44, 1.0000e+00, 0.0000e+00, 0.0000e+00, 0.0000e+00, 0.0000e+00,
        0.0000e+00, 0.0000e+00, 0.0000e+00, 0.0000e+00])
torch:  tensor([4.6243e-44, 1.0000e+00, 0.0000e+00, 0.0000e+00, 0.0000e+00, 0.0000e+00,
        0.0000e+00, 0.0000e+00, 0.0000e+00, 0.0000e+00])
```

由此构造同时返回稳定 Softmax 输出与 `lse` 的 `stable_softmax2` 函数（利用 $\log\sum_i e^{x_i} = m + \log\sum_i e^{x_i - m}$）：

```python
def stable_softmax2(x):
    """returns softmax result and log sum exp"""
    m = x.max()
    a = (x - m).exp()
    b = a.sum()
    lse = m + torch.log(b)
    return a / b, lse
```

### 8.5 对数域减法合并与 `ring-flash-attention` 核心更新函数

如果直接对 `lse1` 和 `lse2` 调用 `torch.exp()` 再相除来合并两个分块，当 `lse` 数值较大时依然会触发指数溢出：

```python
x = torch.randn(20)

a = torch.softmax(x, dim=-1)

x1, x2 = x.chunk(2)

b1, lse1 = stable_softmax2(x1)
b2, lse2 = stable_softmax2(x2)

c1 = b1 * torch.exp(lse1) / (torch.exp(lse1) + torch.exp(lse2))
c2 = b2 * torch.exp(lse2) / (torch.exp(lse1) + torch.exp(lse2))

print(a)
print(torch.cat([c1, c2]), torch.allclose(a, torch.cat([c1, c2])))
```

运行输出：

```text
tensor([0.0856, 0.0951, 0.0390, 0.0288, 0.0738, 0.0110, 0.0129, 0.0293, 0.0190,
        0.1449, 0.0112, 0.0428, 0.0573, 0.0605, 0.0056, 0.0085, 0.1530, 0.0500,
        0.0044, 0.0677])
tensor([0.0856, 0.0951, 0.0390, 0.0288, 0.0738, 0.0110, 0.0129, 0.0293, 0.0190,
        0.1449, 0.0112, 0.0428, 0.0573, 0.0605, 0.0056, 0.0085, 0.1530, 0.0500,
        0.0044, 0.0677]) True
```

为此，利用代数变形 $\frac{a}{a + b} = \frac{1}{1 + b/a}$，将指数相除转换为对数域减法 $\frac{e^{\mathrm{lse}_2}}{e^{\mathrm{lse}_1}} = e^{\mathrm{lse}_2 - \mathrm{lse}_1}$：

```python
d1 = b1 / (1 + torch.exp(lse2 - lse1))
d2 = b2 / (1 + torch.exp(lse1 - lse2))
print(a)
print(torch.cat([d1, d2]))
print("allclose: ", torch.allclose(a, torch.cat([d1, d2])))
```

运行输出：

```text
tensor([0.0856, 0.0951, 0.0390, 0.0288, 0.0738, 0.0110, 0.0129, 0.0293, 0.0190,
        0.1449, 0.0112, 0.0428, 0.0573, 0.0605, 0.0056, 0.0085, 0.1530, 0.0500,
        0.0044, 0.0677])
tensor([0.0856, 0.0951, 0.0390, 0.0288, 0.0738, 0.0110, 0.0129, 0.0293, 0.0190,
        0.1449, 0.0112, 0.0428, 0.0573, 0.0605, 0.0056, 0.0085, 0.1530, 0.0500,
        0.0044, 0.0677])
allclose:  True
```

掌握上述原理后，即可直接读懂 `zhuzilin/ring-flash-attention` 实际使用的增量输出与 LSE 更新函数 `_update_out_and_lse`（注意此处先将 `block_out` 从 FP16/BF16 提升至 `torch.float32` 以确保跨块累加精度，再更新 `new_lse` 并用指数差重加权融合新旧输出）：

```python
def _update_out_and_lse(
    out: torch.Tensor,
    lse: torch.Tensor,
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    block_out = block_out.to(torch.float32)
    block_lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)

    new_lse = lse + torch.log(1 + torch.exp(block_lse - lse))
    out = torch.exp(lse - new_lse) * out + torch.exp(block_lse - new_lse) * block_out

    lse = new_lse
    return out, lse
```
