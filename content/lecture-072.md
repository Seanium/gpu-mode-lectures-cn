本讲由 **Guangxuan Xiao（肖光轩，MIT Han Lab）** 在 **GPU MODE Lecture 72（ScaleML 系列）** 主讲，主题为 **StreamingLLM 与高效长上下文大模型建模（Efficient Streaming Language Models with Attention Sinks）**，原始工作由 MIT（Guangxuan Xiao、Song Han）、Meta AI（Yuandong Tian、Mike Lewis）与 CMU（Beidi Chen）合作完成（ICLR 2024）。课程完整剖析了大语言模型在流式部署与超长上下文推理中的核心瓶颈——解码阶段 KV Cache 的显存膨胀与长度外推失效，揭示了朴素滑动窗口注意力（Window Attention）在驱逐初始 token 时发生灾难性崩溃的根因——**注意力汇聚**（Attention Sink）现象，并系统阐述了 **StreamingLLM** 滚动 KV Cache 架构、缓存内相对位置编码重映射（RoPE / ALiBi）、专用可学习 `<sink>` 预训练 token（及其在 OpenAI GPT-OSS 中的工程落地），以及针对“流式推理 $\neq$ 无限上下文”这一本质局限提出的 **DuoAttention**（Retrieval Heads 与 Streaming Heads 分离架构）。

---

## 一、课程背景、工业界演进与流式部署挑战（Slides 1–6）

### 1.1 论文脉络与工业界落地：GPT-OSS 中的 Attention Sinks（Slides 1–2）

本讲核心内容基于论文 *Efficient Streaming Language Models with Attention Sinks*（Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis）。在开篇中，讲者特别展示了 Attention Sink 机制在最新开源前沿大模型中的直接架构级采纳——**OpenAI GPT-OSS**（引自 *GPT-OSS Model Card, OpenAI*）：

- **每头一个可学习注意力汇聚点（One Learnable Attention Sink per Attention Head）**：GPT-OSS 在架构设计上为每一个注意力头显式引入了一个可学习的 attention sink 参数，使模型在当前 query 与历史上下文均无强语义关联时，能够合法地“对所有历史 token 均不分配注意力（pay no attention to any tokens）”。
- **训练收敛与量化收益**：在预训练阶段引入专用 attention sink 不仅消除了对序列起始真实 token 的隐式劫持，还能显著**稳定模型训练收敛过程**，同时抑制早期 token 激活值与键向量中出现的极端离群值（outliers），从而**使模型更易于低比特量化（easier to quantize）**。

### 1.2 流式应用场景与两大核心瓶颈（Slides 3–6）

在生产环境中，大语言模型面临大量**流式长周期交互**（Streaming Applications）需求，例如多轮持续对话系统、常驻型代码/终端智能体（Agent）、实时日志与文档流解析以及长会话助手（Slide 3–4；社区代表性复现库如 `https://github.com/tomaarsen/attention_sinks`）。此类场景要求模型在几乎无界（potentially infinite）的 token 流上保持低延迟与稳定的生成质量，但直接部署现有主流 LLM 会立即遭遇两大系统与算法瓶颈（Slides 4–6）：

1. **解码阶段的巨额显存消耗（Extensive Memory Consumption during Decoding）**：自回归解码需在 GPU 显存中持续缓存所有历史 token 的 Key/Value 状态（KV Cache），显存占用随序列长度线性增长，迅速耗尽单卡 HBM 容量并将解码彻底锁死在显存带宽瓶颈。
2. **无法泛化至超过预训练窗口的更长序列（Inability to Generalize to Longer Text Sequences）**：主流 LLM 均在有限长度上下文（如 Llama-2 的 4K token）上预训练；一旦输入序列超过预训练窗口，位置编码外推失真叠加注意力分布熵增，导致困惑度（Perplexity, PPL）瞬间飙升、输出退化为乱码。

---

## 二、长上下文推理的核心瓶颈：KV Cache 显存膨胀定量测算（Slides 7–10）

### 2.1 GPT 风格自回归解码与 KV Cache 机制（Slides 7–9）

在 GPT 风格的仅解码器（Decoder-only）Transformer 推理中，生成第 $t$ 个 token 时，注意力模块仅需计算当前查询向量 $q_t$ 与历史所有位置键、值向量 $(K_{1:t}, V_{1:t})$ 的交互：

$$\mathrm{Attention}(q_t, K_{1:t}, V_{1:t}) = \mathrm{Softmax}\!\left(\frac{q_t K_{1:t}^\top}{\sqrt{d_k}}\right) V_{1:t}$$

为避免每生成一个新 token 都重新计算历史 $t-1$ 个 token 的 $K, V$ 投影矩阵，推理引擎将所有历史层的 $K$ 与 $V$ 张量常驻保存在显存中，即 **KV Cache**（Slides 7–9 图示分别引自 AWS Neuron 文档 `transformers-neuronx/generative-llm-inference-with-neuron.html` 与 João Lages 博客 `medium.com/@joaolages/kv-caching-explained-276520203249`）。在解码阶段，每次前向传播只需处理当前 1 个 query token，但必须从 HBM 中读取全部历史 KV Cache。

### 2.2 Llama-2-7B 的 KV Cache 显存公式与实测对比（Slide 10）

以采用标准多头注意力（MHA）的 **Llama-2-7B**（32 层、32 个 KV 头、每头维度 $d_{\text{head}} = 128$、FP16 半精度占 2 bytes）为例，其 KV Cache 总显存占用为：

$$\text{KV Cache Size} = \underbrace{\mathrm{BS}}_{\text{batch size}} \times \underbrace{32}_{\text{layers}} \times \underbrace{32}_{\text{kv-heads}} \times \underbrace{128}_{d_{\text{head}}} \times \underbrace{N}_{\text{length}} \times \underbrace{2}_{K \& V} \times \underbrace{2\text{ bytes}}_{\text{FP16}} = 0.5\text{ MB} \times \mathrm{BS} \times N$$

当批大小 $\mathrm{BS} = 4$ 时，KV Cache 显存随序列长度 $N$ 的增长如下表所示（Llama-2-7B FP16 模型权重本身约为 **14 GB**）：

| 序列长度 $N$ | 单样本 KV Cache（$\mathrm{BS}=1$） | $\mathrm{BS}=4$ 时 KV Cache 总显存 | 相对于 FP16 模型权重（~14 GB） |
| :---: | :---: | :---: | :---: |
| **1K**（1,024） | 0.5 GB | **2 GB** | $0.14\times$ |
| **2K**（2,048） | 1.0 GB | **4 GB** | $0.29\times$ |
| **4K**（4,096） | 2.0 GB | **8 GB** | $0.57\times$ |
| **8K**（8,192） | 4.0 GB | **16 GB** | **$1.14\times$（已超过模型权重）** |
| **16K**（16,384） | 8.0 GB | **32 GB** | $2.29\times$ |
| **32K**（32,768） | 16.0 GB | **64 GB** | **$4.57\times$（接近单张 A100/H100 80GB 显存上限）** |

在 $N = 32\text{K}, \mathrm{BS} = 4$ 条件下，精确计算为：

$$4 \times 32 \times 32 \times 128 \times 32768 \times 2 \times 2\text{ bytes} = 64\text{ GB}$$

可见在长上下文并发推理中，**KV Cache 显存占用极快地超越模型参数本身**，成为限制最大上下文长度与服务吞吐量的绝对瓶颈。

---

## 三、朴素滑动窗口注意力的失效与其他基线方法的困境（Slides 11–12）

### 3.1 窗口注意力（Window Attention）的灾难性崩溃（Slide 11）

面对无界增长的 KV Cache，最直接的工程思路是**窗口注意力（Window Attention）**：仅在缓存中保留最近 $L$ 个 token 的 Key-Value 状态，并将更早的 $T - L$ 个历史 token 逐一驱逐（evict）。

- **时间与显存优势**：总计算复杂度降至 $O(TL)$，显存占用恒定为 $O(L)$。
- **致命缺陷**：一旦输入文本长度超过缓存容量 $L$——**精确地说，就在最开始的初始 token 被驱逐出缓存的那一刻**——模型语言建模能力立刻彻底崩溃，困惑度从正常的 $\sim 5.4$ 飙升至 **`PPL: 5158`**。

### 3.2 三种常规长序列注意力基线对比（Slide 12）

Slide 12 系统对比了 StreamingLLM 之前处理长文本流的三类基线方法（设总序列长度为 $T$，滑动窗口大小为 $L$）：

| 方法 | 缓存与计算策略 | 计算复杂度 | 长文本困惑度（PPL） | 核心缺陷 |
| :--- | :--- | :---: | :---: | :--- |
| **Dense Attention（稠密全注意力）** | 缓存全部 $T$ 个历史 token，不做驱逐 | $O(T^2)$ | **5641** | 显存与算力随 $T$ 失控增长；一旦超过预训练窗口长度，位置编码外推失效导致性能崩溃 |
| **Window Attention（朴素窗口注意力）** | 仅缓存最近 $L$ 个 token，直接驱逐最早的 $T - L$ 个 token | $O(TL)$ | **5158** | 初始 token 一旦被驱逐，模型立即崩溃 |
| **Sliding Window w/ Re-computation（带重计算的滑动窗口）** | 截断更早历史，但**每来一个新 token，都从头重新计算最近 $L$ 个 token 的完整 KV Cache** | $O(TL^2)$ | **5.43** | 困惑度稳定可用（因每次重算都将当前窗口起点置于位置 0），但每步解码均需 $O(L^2)$ 重计算，延迟极高、完全无法用于实时推理 |

这组对比揭示了一个关键线索：为什么“带重计算的滑动窗口”能保持 `PPL = 5.43`，而“复用缓存的窗口注意力”却在相同窗口大小下崩溃到 `PPL = 5158`？二者在信息内容上几乎一致，唯一的核心差异在于**初始位置 token 的 KV 状态是否被保留或重构**。

---

## 四、“注意力汇聚（Attention Sink）”现象的发现与根因剖析（Slides 13–14）

### 4.1 现象观察：初始 Token 的异常高注意力权重（Slide 13）

通过可视化 Llama-2 等自回归 Transformer 各个层与各个注意力头的注意力分数矩阵（Attention Map），作者发现了一个极为普遍且反直觉的现象（Slide 13）：

- **第 0–1 层（最底层）**：注意力主要呈现典型的局部对角线结构（局部上下文依赖）。
- **第 2 层及所有更深层**：无论当前生成到序列中的哪一个位置，绝大多数注意力头都会将**极高比例的注意力权重持续集中在序列最开头的 1–4 个初始 token 上**，即便这些初始 token 在语义上毫无重要性（如起始符 `<s>`、标点、冠词或无关前文）。
- **定义**：作者将这种**无论与当前查询语义是否相关，都成比例地吸纳大量注意力权重的 token** 命名为 **注意力汇聚点（Attention Sink）**。

而朴素 Window Attention 在序列长度超过 $L$ 时，最先驱逐出 KV Cache 的恰好就是位于序列起点的 Attention Sink token，从而瞬间破坏了深层所有注意力头的数值平衡。

### 4.2 根因机制与“位置 vs 语义”控制变量实验（Slide 14）

Attention Sink 的产生并非偶然，而是由自回归 Transformer 的两个底层数学与架构机制共同决定的：

1. **SoftMax 归一化约束（Normalization Constraint）**：标准注意力使用 SoftMax 计算权重：
   $$\mathrm{SoftMax}(x)_i = \frac{e^{x_i}}{\sum_{j=1}^{t} e^{x_j}}, \quad \sum_{j=1}^{t} \alpha_{t,j} = 1$$
   该约束强制要求当前 token 对所有可见上下文 token 的注意力权重之和**必须严格等于 1**。当某个注意力头在当前步骤不需要从上下文中聚合任何强语义特征（即逻辑上需要执行“空操作 / no-op”）时，多余的注意力概率质量无处可去，必须被“倾倒（dump）”到某些固定 token 上。
2. **自回归因果掩码下的绝对可见性优势（Autoregressive Visibility Advantage）**：在因果语言模型（Autoregressive LM）的训练过程中，序列最开头的初始 token 是**唯一对后续所有位置 token 均保持可见**的位置（位置 0 对 $100\%$ 的后续 token 可见，而位置 $j$ 仅对 $(T-j)/T$ 的后续 token 可见）。因此，梯度下降在亿级训练样本上自发收敛出一个全局共识：将初始 token 训练为所有注意力头共享的“注意力垃圾桶 / 零输出汇聚点”。

为验证初始 token 的关键作用究竟源于其**绝对位置（Position）**还是**文本语义（Semantics）**，作者设计了简洁的消融实验（Slide 14）：

- **控制变量实验**：在输入文本的最前面人为拼接四个完全没有语义的换行符 token（`"\n"`, `"\n"`, `"\n"`, `"\n"`），并在滚动解码时始终保留这四个换行符的 KV 状态。
- **实验结果**：模型在长文本上的困惑度被完全恢复，与保留真实句首 token 效果一致！
- **核心结论**：Attention Sink 的形成机制**完全取决于位置（Position）而非语义（Semantics）**。

---

## 五、StreamingLLM：基于 Attention Sink 的无限流式推理架构（Slides 15–16）

### 5.1 滚动 KV Cache 架构设计（Slide 15）

**StreamingLLM** 的设计目标是：**使原本在有限窗口长度上预训练的 LLM，无需任何微调或重训练（training-free），即可在恒定显存与 $O(TL)$ 复杂度下稳定处理无限长度文本流**。

其核心数据结构极其简洁——将固定容量的 KV Cache 划分为两个逻辑区间：

$$\text{StreamingLLM KV Cache} = \underbrace{\big[\,\text{Attention Sinks}\ (S\text{ tokens})\,\big]}_{\text{常驻初始位置 } 0 \dots S-1} \;\oplus\; \underbrace{\big[\,\text{Rolling Sliding Window}\ (W\text{ tokens})\,\big]}_{\text{最近 } W \text{ 个 token 的滚动窗口}}$$

总缓存大小固定为 $L = S + W$（通常取 $S = 4$）。当有新 token 到来且缓存已满时，**保留前 $S$ 个 Attention Sink 的 KV 状态永不驱逐，仅从滑动窗口最左端驱逐最旧的中间 token**。以缓存大小 $L = 8$（$S = 4$ 个 Sink + $W = 4$ 个窗口 token）为例（Slide 15）：

- **生成 Token 7**：缓存内容为 `[0, 1, 2, 3]`（Sinks） + `[4, 5, 6, 7]`（Recent Window）；
- **生成 Token 8**：驱逐 Token `4`，缓存更新为 `[0, 1, 2, 3]` + `[5, 6, 7, 8]`；
- **生成 Token 9**：驱逐 Token `4, 5`，缓存更新为 `[0, 1, 2, 3]` + `[6, 7, 8, 9]`。

在相同长文本评测中，StreamingLLM 以 $O(TL)$ 复杂度实现了 **`PPL: 5.40`**，不仅彻底消除了 Window Attention（`5158`）与 Dense Attention（`5641`）的崩溃，甚至略优于代价高昂的带重计算滑动窗口基线（`5.43`）。

### 5.2 缓存内相对位置编码重分配（Positional Encoding Assignment，Slide 16）

仅仅保留 Sink token 的 KV 还不够。如果继续使用 token 在**原始文本中的绝对位置索引**来计算位置编码，当生成到第 9 个 token（乃至第 $100{,}000$ 个 token）时，Sink token（位置 0–3）与新生成 token（位置 9 或 $100{,}000$）之间会出现巨大的位置空洞，最终突破预训练窗口导致 RoPE / ALiBi 位置编码外推失效。

StreamingLLM 的第二条核心设计原则是（Slide 16）：

> **使用 token 在 KV Cache 中的当前槽位索引（Cache Positions），而非其在原始文本中的绝对位置（Original Text Positions），来赋予位置编码。**

以上述生成 Token 9 时的缓存状态为例：

| 缓存槽位分类 | Attention Sinks（4 个） | 已驱逐历史（不在缓存中） | Rolling KV Cache 滑动窗口（4 个） |
| :--- | :---: | :---: | :---: |
| **原始文本位置（Original）** | `0, 1, 2, 3` | ~~`4, 5`~~ | `6, 7, 8, 9` |
| **分配的缓存位置（Assigned）** | **`0, 1, 2, 3`** | — | **`4, 5, 6, 7`** |

工程实现要点：
- **RoPE 模型（Llama-2、Falcon、Pythia 等）**：在 KV Cache 中保存**未施加 RoPE 旋转之前的原始 Key（pre-RoPE Keys）**，在每步注意力计算时按当前缓存位置 `[0, 1, ..., L-1]` 动态施加旋转编码；或者在驱逐 $\Delta$ 个 token 时，利用旋转矩阵的群同态性质对保留的窗口 Key 执行一次 $-\Delta$ 偏移的增量旋转（Sink 的位置固定为 `0..3` 无需旋转）。
- **ALiBi 模型（MPT 等）**：直接基于缓存槽位索引计算线性距离偏置 $-m \cdot (c_q - c_k)$，无需修改 Key 张量本身。

下面给出与官方代码库 `mit-han-lab/streaming-llm` 一致的核心滚动 KV Cache 驱逐与切片逻辑（Python / PyTorch 参考实现）：

```python
import torch

def slice2d(x: torch.Tensor, start: int, end: int) -> torch.Tensor:
    return x[:, :, start:end, ...]

class StartRecentKVCache:
    """StreamingLLM 滚动 KV Cache 管理器（[Start Sinks] + [Recent Window]）"""
    def __init__(self, start_size: int = 4, recent_size: int = 512, k_seq_dim: int = 2, v_seq_dim: int = 2):
        self.start_size = start_size
        self.recent_size = recent_size
        self.cache_size = start_size + recent_size
        self.k_seq_dim = k_seq_dim
        self.v_seq_dim = v_seq_dim

    def __call__(self, past_key_values):
        if past_key_values is None:
            return None
        seq_len = past_key_values[0][0].size(self.k_seq_dim)
        if seq_len <= self.cache_size:
            return past_key_values
        # 仅保留前 start_size 个 Attention Sink 与末尾 recent_size 个最新 token
        return [
            [
                torch.cat(
                    [
                        slice2d(k, 0, self.start_size),
                        slice2d(k, seq_len - self.recent_size, seq_len),
                    ],
                    dim=self.k_seq_dim,
                ),
                torch.cat(
                    [
                        slice2d(v, 0, self.start_size),
                        slice2d(v, seq_len - self.recent_size, seq_len),
                    ],
                    dim=self.v_seq_dim,
                ),
            ]
            for k, v in past_key_values
        ]
```

> **工程细节说明**：在上述 `StartRecentKVCache` 配合 RoPE 位置移位使用时，HuggingFace Llama 实现需将 `apply_rotary_pos_emb` 拆分——Query 使用当前缓存末尾位置 `c_q = seq_len - 1` 旋转，而 Key 在写入缓存前保持未旋转状态（或于驱逐时对 `recent` 段 Key 施加 $R_{\Theta, -\Delta}$ 旋转），确保任意时刻缓存内所有 Key 的有效位置严格连续分布在 `[0, 1, ..., cache_size - 1]`。

---

## 六、实验评测：400 万 Token 流式稳定性、加速比与消融研究（Slides 17–20）

### 6.1 流式语言建模性能对比（Slide 17）

在长文本流式语言建模基准上，对四种方法进行系统横向评测：

- **Dense Attention**：在输入长度不超过预训练窗口（如 4K）时表现正常，但一旦超过预训练窗口长度，困惑度急剧发散崩溃。
- **Window Attention**：在输入长度超过缓存大小 $L$（即初始 token 被驱逐的瞬间），困惑度立即垂直飙升至数千量级。
- **Sliding Window w/ Re-computation**：困惑度全程保持平稳低值，作为质量参考上界（oracle baseline）。
- **StreamingLLM**：困惑度曲线全程平稳，与代价高昂的“带重计算滑动窗口”高度重合，无任何性能退化。

### 6.2 400 万+ Token 超长流式语言建模（Slide 18）

作者进一步在极具挑战性的 **400 万（4M）token** 超长文本流上测试了涵盖不同位置编码与架构家族的四大开源模型：

| 模型家族 | 位置编码机制 | 预训练窗口长度 | StreamingLLM 4M Token 评测表现 |
| :--- | :---: | :---: | :--- |
| **Llama-2**（7B / 13B / 70B） | RoPE | 4K | 在 4M token 全程保持低且平稳的困惑度，零崩溃 |
| **MPT**（7B / 30B） | ALiBi | 2K / 8K | 无需重训练，缓存内 ALiBi 位置分配即可稳定运行至 4M token |
| **Falcon**（7B / 40B） | RoPE（MQA/GQA） | 2K | 跨百万级 token 持续稳定生成 |
| **Pythia**（2.8B / 6.9B / 12B） | RoPE（Parallel Attn） | 2K | 在 4M token 上保持稳定流式建模能力 |

这证明了 Attention Sink 与缓存内位置重分配机制具有**跨架构、跨位置编码（RoPE 与 ALiBi 均适用）的普适性**。

### 6.3 解码延迟与吞吐效率：高达 $22.2\times$ 加速（Slide 19）

以唯一能维持正常困惑度的基线方法——**带重计算的滑动窗口**（Sliding Window w/ Re-computation）为参照：
- 该基线由于每个解码步都必须对窗口内 $L$ 个 token 重新执行二次复杂度的前向传播（$O(L^2)$ 每步，总计 $O(TL^2)$），延迟随窗口大小 $L$ 急剧恶化。
- **StreamingLLM** 复用滚动 KV Cache，每步仅执行单 token $O(L)$ 解码注意力，在长窗口配置下实现了相对于重计算基线最高达 **$22.2\times$ 的端到端解码加速比**，使 LLM 在实时流式交互系统中的低延迟部署成为现实。

### 6.4 消融实验：需要多少个 Attention Sink？（Slide 20）

Slide 20 探究了需要保留的初始 Attention Sink 数量 $S \in \{0, 1, 2, 4, 8\}$ 对模型困惑度的恢复效果：
- $S = 0$（退化为朴素 Window Attention）：模型彻底崩溃；
- $S = 1$：仅保留 1 个初始 token 即可大幅拉回困惑度，但与理想基线仍有微小差距（因现成预训练模型往往将剩余注意力分散在开头的多个 token 上）；
- **$S = 4$**：跨模型家族的消融曲线一致表明，**保留 4 个初始 Attention Sink 通常已完全足够**，困惑度完全收敛至最优水平，继续增加 Sink 数量几乎不再带来额外增益。

---

## 七、专用可学习 Sink 预训练与跨架构普适性（Slides 21–22）

### 7.1 带专用 `<sink>` Token 的从头预训练（Slide 21）

针对消融实验中的问题——*“为什么现成预训练 LLM 需要 4 个 attention sinks？我们能否在预训练阶段就让模型只需要 1 个 attention sink？”*——作者给出了肯定回答：

- **方法**：在预训练阶段，为每一个训练样本序列的最前端插入一个**额外的可学习专用占位 token（Dedicated Learnable `<sink>` Token）**。由于该 token 出现在 $100\%$ 训练样本的起始位置且不携带样本语义，模型在优化过程中会自动将所有冗余注意力质量精确汇聚到这唯一一个 token 上。
- **效果**：使用专用 `<sink>` token 预训练得到的模型，在流式推理部署时**仅需保留这 1 个 sink token**（而非普通预训练模型所需的 4 个），即可完全维持流式困惑度稳定，同时如 Slide 2 所述（GPT-OSS），单头专用 Sink 还能显著改善训练收敛与低比特量化友好度。

### 7.2 编码器架构中的 Attention Sinks：ViT 与 BERT（Slide 22）

Attention Sink 并非因果解码器 LLM 所独有，而是所有基于 SoftMax 的 Transformer 架构的共性现象（Slide 22）：

- **ViT（Vision Transformer）——《Vision Transformers Need Registers》**：在视觉 Transformer 中，注意力汇聚现象表现为模型自发劫持图像中**低语义信息的背景像素 patch**（background pixels）作为全局信息暂存区与冗余注意力倾倒点，导致特征图出现高范数伪影（artifacts）；通过在输入序列中显式添加无位置语义的 **Register Tokens**，可以彻底消除背景伪影并提升下游密集预测性能。
- **BERT（双向编码器语言模型）**：在 BERT 中，由于每个输入样本末尾都固定存在分隔符 **`[SEP]`** token，绝大多数深层注意力头会将大量无关注意力集中倾倒在句尾的 `[SEP]` token 上（与因果模型选择句首 token 的对称机制一致，都是选择全局必现的固定位置锚点）。

---

## 八、StreamingLLM 的本质边界与演进方向：DuoAttention（Slide 23–24）

### 8.1 本质局限：持续对话 $\neq$ 无限上下文（Slide 23）

在 Slide 23 中，讲者坦诚且精准地界定了 StreamingLLM 的能力边界：

> **Non-stop chatting $\neq$ Infinite context（不间断持续对话 $\neq$ 真正的无限上下文记忆）。**
> 一旦历史 token 被驱逐出滚动 KV Cache，模型将**彻底无法再对其执行注意力检索**。

因此，StreamingLLM 擅长**局部依赖主导的无限流式生成**（如长周期闲聊、实时流式摘要、局部上下文续写），但在需要精确回忆数万乃至数百万 token 之前细节的任务——例如**大海捞针（Needle-in-a-Haystack / Passkey Retrieval）**、超长代码库跨文件精确引用、长文档多跳问答——中，单纯丢弃中间 KV 会导致长程记忆丢失。

### 8.2 架构破局：DuoAttention（Retrieval Heads vs. Streaming Heads）

针对 Slide 23 提出的核心问题——*“How to solve this issue?”*——Guangxuan Xiao 及其 MIT Han Lab 团队进一步提出了 **DuoAttention**（ICLR 2025），在保留 StreamingLLM 极致推理效率的同时，恢复了真正的长上下文全局精确检索能力：

1. **核心机制发现（注意力头的高度功能分化）**：在经过长上下文训练的大模型中，并非所有注意力头都承担长程检索任务。绝大多数注意力头实际上只需关注初始 Attention Sink 与局部近期窗口，只有一小部分关键注意力头负责跨超长距离提取精确信息：
   - **检索头（Retrieval Heads）**：比例通常仅占总头数的 **$25\%\text{–}50\%$**（在部分模型如 Llama-3 上甚至低至 $25\%$），必须保留**完整历史 KV Cache**（Full KV）以支撑长程依赖与大海捞针检索。
   - **流式头（Streaming Heads）**：占其余 **$50\%\text{–}75\%$** 的大多数头，仅需采用 **StreamingLLM 的恒定大小 KV Cache（`[Attention Sinks] + [Recent Window]`）**，即可无损维持模型输出分布。
2. **基于优化的自动化头识别算法（Optimization-based Head Identification）**：
   - 相比启发式扫描注意力分数，DuoAttention 为每个层 $l$ 的每个 KV 头 $h$ 引入一个可微门控标量 $\alpha_{l,h} \in [0, 1]$，在推理计算中线性插值全注意力输出与流式注意力输出：
     $$\mathrm{Attn}_{l,h}^{\text{duo}} = \alpha_{l,h} \cdot \mathrm{FullAttn}_{l,h} + (1 - \alpha_{l,h}) \cdot \mathrm{StreamingAttn}_{l,h}$$
   - **冻结全部模型权重**，仅在合成的**长上下文密钥检索**（Synthetic Passkey Retrieval）数据上优化门控参数 $\alpha_{l,h}$，目标函数由“与原始 Full Attention 隐藏状态的 $L_2$ 蒸馏损失”和“促使尽可能多头变为 Streaming Head 的 $L_1$ 稀疏正则项”组成：
     $$\mathcal{L}(\boldsymbol{\alpha}) = \mathcal{L}_{\text{distill}}(\boldsymbol{\alpha}) + \lambda \sum_{l,h} |\alpha_{l,h}|$$
   - 训练仅需极少算力（单节点短时间即可完成），最终按阈值将 $\alpha_{l,h}$ 二值化，高分头划为 Retrieval Heads，低分头划为 Streaming Heads。
3. **系统级收益（显存、解码带宽与预填充）**：
   - **KV Cache 显存与解码带宽锐减**：对于占比 $75\%$ 的 Streaming Heads，其 KV 显存占用恒定为 $O(1)$；随着序列长度增长，总体 KV Cache 显存占用与解码阶段的 HBM 读取流量直接缩减至接近 Retrieval Head 比例 $r$（例如 $r \approx 25\%$ 时实现约 **$3\text{–}4\times$ 的显存压缩与解码加速**，结合 8-bit 权重与 4-bit KV 量化甚至可在单张 A100 80GB 上无损推理高达 **3.3M token** 的超长上下文）。
   - **分块预填充（Chunked Prefill）**：Streaming Heads 在预填充阶段无需保留全部中间块 KV，大幅降低了超长 Prompt 预填充期的峰值激活与 KV 显存占用。
   - **精度几乎无损**：在 RULER、LongBench 与 Needle-in-a-Haystack 等长程检索基准上，DuoAttention 的表现几乎与 Full Attention 持平，彻底打通了“高吞吐低显存”与“长程精确记忆”的工程权衡。

### 8.3 课程官方资源汇总（Slide 24）

- **原始论文**：[Efficient Streaming Language Models with Attention Sinks (arXiv:2309.17453)](https://arxiv.org/abs/2309.17453)
- **开源代码仓库**：`https://github.com/mit-han-lab/streaming-llm`（以及后续 DuoAttention 仓库 `https://github.com/mit-han-lab/duo-attention`）
- **实时流式演示视频**：`https://youtu.be/UgDcZ3rvRPg`
- **MIT Han Lab 官方技术博客**：`https://hanlab.mit.edu/blog/streamingllm`
