本讲由 **Guangxuan Xiao**（肖光轩，MIT Han Lab）主讲，围绕论文 *Efficient Streaming Language Models with Attention Sinks*（MIT、Meta AI 与 CMU 合作完成）展开，系统剖析大语言模型在流式部署中的 KV Cache 显存膨胀与长度外推崩溃问题，揭示窗口注意力失效背后的**注意力汇聚**（Attention Sink）机理，介绍无需额外训练即可支持 400 万 token 流式推理的 **StreamingLLM** 架构与缓存内位置重映射方案，并探讨专用汇聚 token 预训练（含 OpenAI GPT-OSS 落地实现）、编码器模型（ViT / BERT）中的同类现象以及 StreamingLLM 的上下文边界。

---

## 一、引言与流式部署挑战

### Slide 01 · 标题页：基于注意力汇聚的高效流式语言模型

![Slide 01：Efficient Streaming Language Models with Attention Sinks](/assets/slides/lecture-072/slide-01.jpg)

- **报告标题**：*Efficient Streaming Language Models with Attention Sinks*（基于注意力汇聚的高效流式语言模型）
- **作者**：Guangxuan Xiao¹、Yuandong Tian²、Beidi Chen³、Song Han¹、Mike Lewis²
- **所属机构**：
  - ¹ Massachusetts Institute of Technology（麻省理工学院，MIT；左上角附 MIT 徽标）
  - ² Meta AI
  - ³ Carnegie Mellon University（卡内基梅隆大学，CMU）

### Slide 02 · GPT-OSS 中的注意力汇聚机制

![Slide 02：GPT-OSS 中的注意力汇聚机制](/assets/slides/lecture-072/slide-02.jpg)

本页开篇展示了 Attention Sink 机制在 OpenAI 开源模型 **GPT-OSS** 中的直接架构级落地（出处标注：*GPT-OSS Model Card, OpenAI*）：

- **每头一个可学习汇聚点**：GPT-OSS 为每个注意力头新增了一个可学习的注意力汇聚参数（learnable attention sink），使模型在需要时能够“对任何 token 都不分配注意力”（pay no attention to any tokens）。
- **收敛与量化收益**：专用的注意力汇聚点可以稳定模型训练收敛，并让模型更易于量化。

**左侧上方代码（GPT-OSS `sdpa` 核心实现）**：

```python
def sdpa(Q, K, V, S, sm_scale, sliding_window=0):
    # sliding_window == 0 means no sliding window
    n_tokens, n_heads, q_mult, d_head = Q.shape
    assert K.shape == (n_tokens, n_heads, d_head)
    assert V.shape == (n_tokens, n_heads, d_head)
    K = K[:, :, None, :].expand(-1, -1, q_mult, -1)
    V = V[:, :, None, :].expand(-1, -1, q_mult, -1)
    S = S.reshape(n_heads, q_mult, 1, 1).expand(-1, -1, n_tokens, -1)
    mask = torch.triu(Q.new_full((n_tokens, n_tokens), -float("inf")), diagonal=1)
    if sliding_window > 0:
        mask += torch.tril(
            mask.new_full((n_tokens, n_tokens), -float("inf")), diagonal=-sliding_window
        )
    QK = torch.einsum("qhmd,khmd->hmqk", Q, K)
    QK *= sm_scale
    QK += mask[None, None, :, :]
    QK = torch.cat([QK, S], dim=-1)
    W = torch.softmax(QK, dim=-1)
    W = W[..., :-1]
    attn = torch.einsum("hmqk,khmd->qhmd", W, V)
    return attn.reshape(n_tokens, -1)
```

代码逻辑清晰呈现了“虚拟零值汇聚点”的极简工程写法：将每个查询头对应的标量参数 `S` 广播拼接到 `QK` logits 矩阵的最后一维，参与 `torch.softmax(QK, dim=-1)` 分母归一化后再通过 `W = W[..., :-1]` 丢弃末尾一列，使其等价于存在一个值向量恒为零的汇聚节点，从而解除其余有效 token 权重之和必须等于 1 的刚性约束。

**左侧下方引用（GPT-OSS Model Card 原文完整译文）**：

> **注意力机制**：沿用 GPT-3 的设计，注意力模块在带宽为 128 个 token 的带状窗口模式（banded window）与全稠密模式（fully dense）之间交替排布 [10][11]。每一层包含 64 个维度为 64 的查询头，并采用含 8 个键值头的分组查询注意力（Grouped Query Attention, GQA [12][13]）。模型使用旋转位置编码（RoPE [14]），并借助 YaRN [15] 将稠密层的上下文长度扩展至 131,072 个 token。每个注意力头在 softmax 分母中都配有一个可学习的偏置项，类似于 off-by-one attention 与 **attention sinks** [16][17]（原文高亮），使注意力机制能够对任意 token 都不分配注意力。

**右侧图示与公式**：

- 矩阵示意图展示带状窗口 logits 矩阵 $[q k^\top + m;\; s]$：绿色对角带为局部窗口内的有效注意力分数，最右侧橙红色列 $s$ 标注为 `s: sink`；经 `softmax` 变换后得到注意力概率矩阵 $A$，右侧淡橙色虚线列（汇聚点吸收的概率质量）不参与后续与 $V$ 的加权求和。
- 底部公式：

$$\mathrm{attention\_probs} = \mathrm{softmax}\!\left([\mathrm{sink}, a_1, a_2, \dots, a_t]\right)$$

### Slide 03 · 研究动机：典型流式应用场景

![Slide 03：研究动机与典型流式应用场景](/assets/slides/lecture-072/slide-03.jpg)

本页以四组典型现实场景说明大语言模型流式部署的迫切需求（标题：*Motivation: Use cases*）：

1. **对话式 AI 助手（左上，OpenAI ChatGPT）**：用户与聊天机器人进行长时间连续问答与任务协作。
2. **多轮角色扮演聊天（右上，Character.ai 界面截图）**：图中展示角色 Hermione（赫敏）与用户的持续多轮对话（赫敏自称是霍格沃茨赫奇帕奇五年级学生，用户质疑其原著中应属格兰芬多，角色随即展开大段连续回应），此类交互动辄延续成百上千轮。
3. **常驻智能语音设备（左下，Amazon Alexa）**：图中配文气泡为 `"Alexa, open Showcase Cinemas."`（“Alexa，打开 Showcase Cinemas”），代表全天候在线、持续接收并响应指令的智能终端。
4. **全天候人机伴随交互（右下，列车车厢内人与机器人对话插图）**：面向长期不间断交互的具身智能与个人 AI 伴侣，要求底层语言模型具备近乎无界的流式运行能力。

### Slide 04 · 在流式应用中部署大语言模型的挑战

![Slide 04：流式应用中部署 LLM 的挑战](/assets/slides/lecture-072/slide-04.jpg)

**左侧要点与配图**：

- 在多轮对话等需要长时间持续交互的流式应用场景中，部署大语言模型的需求十分迫切（配 OpenAI ChatGPT 与 Amazon Alexa 图示）。

**右侧要点**：

- **核心挑战**：
  - **解码阶段显存消耗巨大**（Extensive memory consumption during the decoding stage）。
  - **主流大语言模型无法泛化至更长的文本序列**（Inability of popular LLMs to generalize to longer text sequences）。

**右下角双纵轴实测曲线解读**（标题：*Log perplexity & VRAM usage of Llama 2 7B as a function of input lengths*；出处：`https://github.com/tomaarsen/attention_sinks`）：

- **坐标轴**：横轴为输入序列长度（Input Sequence Length，0 至 10,000 token）；左纵轴为对数困惑度（Perplexity (log)，越低越好，范围约 1.7–4.0）；右纵轴为 CUDA 显存占用（CUDA VRAM Usage (GB)，越低越好，范围约 12.8–15.8 GB）。
- **三类实现对比**：
  - **`transformers`（橙色）**：标准全上下文推理。显存占用（橙色虚线）随输入长度单调线性飙升，从约 12.8 GB 涨至超 15.8 GB；困惑度（橙色实线）在 4,096 预训练长度内维持在约 1.8，但跨过 4,096 后急速冲高至图表上限之外。
  - **`windowed`（绿色）**：朴素滑动窗口。显存（绿色虚线）在窗口填满后锁定在约 13.1 GB；但困惑度（绿色实线）在输入刚超过缓存大小（约 1,000 token）时立刻垂直发散。
  - **`attention_sinks`（蓝色）**：启用注意力汇聚。显存（蓝色虚线）在窗口填满后恒定于约 13.1 GB，且困惑度（蓝色实线）在 0 至 10,000 token 全程平稳保持在约 1.8。

### Slide 05 · 实机对比演示：关闭与开启 StreamingLLM

![Slide 05：流式部署终端实测演示对比](/assets/slides/lecture-072/slide-05.jpg)

本页标题同为 *Challenges of Deploying LLMs in Streaming Applications*，展示了一组左右分屏的实机终端对比演示（均为 `lmsys/vicuna-13b-v1.3` 模型加载过程）：

- **左屏（`w/o StreamingLLM`，红色标题）**：在 0 号 GPU 上运行未启用流式优化的脚本：

```bash
CUDA_VISIBLE_DEVICES=0 python examples/run_streaming_llama.py
```

- **右屏（`w/ StreamingLLM`，绿色标题）**：在 1 号 GPU 上运行开启 `--enable_streaming` 参数的脚本：

```bash
CUDA_VISIBLE_DEVICES=1 python examples/run_streaming_llama.py --enable_streaming
```

两侧终端日志均显示 `Loading model from lmsys/vicuna-13b-v1.3 ...` 及 `Loading checkpoint shards: 67% | 2/3`（耗时约 4.9 s/it），用于在完全相同的模型与多轮对话流下直观呈现关闭与开启 StreamingLLM 的运行差异。

### Slide 06 · 无 StreamingLLM 时的两类失效：性能崩溃与显存溢出

![Slide 06：未启用 StreamingLLM 时的两类典型故障](/assets/slides/lecture-072/slide-06.jpg)

承接上一页的实机演示，本页给出未启用 StreamingLLM（`w/o StreamingLLM`）在长对话流中遭遇的两类直接故障截图：

- **左图：模型性能崩溃（Model Performance Breaks）**
  - 当累积序列超过模型预训练上下文长度后，助手输出彻底退化为成片重复的 `=`、`"` 与 `0` 字符串（如 `""""000000000000000000"0"0"0"0000"0"0"0""...`、`0-t0 0""`、`000000-t-t-t-t"`）。
  - 即便用户继续输入正常的编程与逻辑请求，模型也完全丧失语言能力：
    - 用户请求用递归编写 C++ 斐波那契数列程序 → 助手回复 `00000000000000000000"000000000000000000`。
    - 用户定义前三项为 `0, -1, -1`、每项为前三项之和的数列并要求求第 $n$ 项 → 助手回复 `0-a-a-a-eah000000000000`。
    - 用户继续请求编写点击按钮随机展示 4 条笑话的 HTML 页面时，模型依旧持续崩溃。
- **右图：显存溢出（Out of Memory）**
  - 随着历史 KV Cache 持续无界增长，前向传播最终在 `transformers/models/llama/modeling_llama.py` 第 337 行拼接历史 Key 张量处触发致命错误：

```python
key_states = torch.cat([past_key_value[0], key_states], dim=2)
```

  - PyTorch 抛出 `torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 90.00 MiB (GPU 0; 47.54 GiB total capacity; 44.53 GiB already allocated; 81.06 MiB free; 46.47 GiB reserved in total by PyTorch)`，在 48 GB 显存 GPU 上进程被迫中断。

---

## 二、长上下文瓶颈：KV Cache 膨胀与基线方法困境

### Slide 07 · 长上下文问题：自回归解码中的 KV Cache

![Slide 07：长上下文瓶颈与自回归解码中的 KV Cache](/assets/slides/lecture-072/slide-07.jpg)

**主标题**：The Problem of Long Context: Large KV Cache（长上下文的瓶颈：庞大的 KV Cache）
**副标题**：长上下文下 KV Cache 可能会非常庞大（The KV cache could be large with long context）

- 在 GPT 风格的 Transformer 解码过程中，我们需要存储**所有历史 token** 的 **Key** 与 **Value** 向量，以便执行注意力计算，这就是 **KV Cache**。
- 每次解码**只需要当前**这一个 query token。

**图解说明**（图片来源：`https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/appnotes/transformers-neuronx/generative-llm-inference-with-neuron.html`）：

- 图中展示长度为 3 的输入序列 `<input_seq>`：`"I"`、`"love"`、`"Trainium"`，各位置对应嵌入向量 `x[0]`、`x[1]`、`x[2]`，以及投影得到的 `Query`（`q[0..2]`）、`Key`（`k[0..2]`）与 `Value`（`v[0..2]`），单个特征维度记作 `<n_embd>`。
- 灰色斜线阴影框圈出了处理当前 token `"Trainium"` 时的活跃张量：历史位置 `"I"` 与 `"love"` 仅需从缓存中读取 `k[0], v[0]` 和 `k[1], v[1]`，当前位置计算 `x[2] -> q[2], k[2], v[2]`，进而求得注意力分数 `q[2] * k[0] = 0.3`、`q[2] * k[1] = 0.1`、`q[2] * k[2] = 0.6`。
- 底部注意力权重与输出公式：

$$a_{ij} = \frac{\exp\!\left(q_i^\top k_j / \sqrt{d}\right)}{\sum_{t=1}^{i} \exp\!\left(q_i^\top k_t / \sqrt{d}\right)}, \quad o_i = \sum_{j=1}^{i} a_{ij} v_j$$

### Slide 08 · 注意力矩阵运算示意：无缓存模式

![Slide 08：无缓存模式的注意力矩阵运算（Step 1）](/assets/slides/lecture-072/slide-08.jpg)

本页沿用长上下文 KV Cache 标题与核心说明（GPT 风格解码需保存所有历史 token 的 Key 和 Value，单步解码仅需当前 query token），通过矩阵乘法视角对比**无缓存模式（Without cache）**（图片来源：`https://medium.com/@joaolages/kv-caching-explained-276520203249`）：

- **Step 1 运算维度**：
  - $Q$（`Query Token 1`，形状 `(1, emb_size)`）$\times\; K^\top$（`Key Token 1`，形状 `(emb_size, 1)`）$=\; QK^\top$（标量 $Q_1 K_1$，形状 `(1, 1)`）；
  - 再与 $V$（`Value Token 1`，形状 `(1, emb_size)`）相乘，得到 `Attention` 输出（`Token 1`，形状 `(1, emb_size)`）。
- 该页对应原始演示中“无缓存逐步解码”动画的起始帧：若不保留 KV Cache，后续每生成第 $t$ 个 token 时，矩阵 $Q$、$K^\top$、$V$ 的序列维都会扩张至 $t$，系统不得不重复计算此前所有 token 的投影与注意力分数。

### Slide 09 · 注意力矩阵运算示意：启用 KV Cache 模式

![Slide 09：启用 KV Cache 模式的注意力矩阵运算](/assets/slides/lecture-072/slide-09.jpg)

本页展示对应的**启用缓存模式**（With cache）矩阵视图（图片来源：`https://medium.com/@joaolages/kv-caching-explained-276520203249`）：

- 顶部文字重申核心机制：在 GPT 风格解码中缓存所有历史 token 的 Key 和 Value，每步仅需当前 query token 参与计算。
- 矩阵运算从 Step 1 的 `Query Token 1`（`(1, emb_size)`）、`Key Token 1`（`(emb_size, 1)`）、`Value Token 1`（`(1, emb_size)`）起步，并在图底明确标注两类颜色图例：
  - 灰色方块：`Values that will be masked`（因果掩码下将被屏蔽的未来位置元素）；
  - 紫色方块：`Values that will be taken from cache`（后续解码步中直接从 KV Cache 读取复用的历史 Key 与 Value）。
- 借助 KV Cache，解码第 $t$ 步仅需单行 Query `(1, emb_size)` 与缓存拼接后的历史 $K^\top, V$ 相乘，以空间换时间消除了历史重算，但也将显存开销与序列长度强绑定。

### Slide 10 · Llama-2-7B 的 KV Cache 显存定量测算

![Slide 10：Llama-2-7B 的 KV Cache 显存定量测算](/assets/slides/lecture-072/slide-10.jpg)

**副标题**：长上下文下 KV Cache 可能会非常庞大

- 我们可以精确计算存储 KV Cache 所需的显存大小。
- 以 **Llama-2-7B**（标准多头注意力 MHA，32 层、32 个 KV 头、每头维度 128、FP16 占 2 字节）为例：

$$\underbrace{BS}_{\text{batchsize}} \times \underbrace{32}_{\text{layers}} \times \underbrace{32}_{\text{kv-heads}} \times \underbrace{128}_{n_{\text{embd}}} \times \underbrace{N}_{\text{length}} \times \underbrace{2}_{K \& V} \times \underbrace{2\text{ bytes}}_{\text{FP16}} = 0.5\text{ MB} \times BS \times N$$

- 当批大小 $BS = 4$ 时，在不同序列长度下的 KV Cache 容量变化如下：
  - **很快就会超过模型权重本身**（Quickly larger than model weights）。

**折线图数据还原**（横轴：序列长度 `1K` 至 `32K`；纵轴：KV Cache 显存，单位 GB，刻度 `2, 18, 34, 50, 66`；蓝线 `MHA` vs. 红虚线 `Model Size` 约 14 GB）：

| 序列长度 $N$ | `1K` | `2K` | `4K` | `8K` | `16K` | `32K` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **KV Cache 显存（$BS=4$，MHA）** | `2 GB` | `4 GB` | `8 GB` | `16 GB` | `32 GB` | **`64 GB`** |

图表右上角明确写出 32K 处的核算公式：`4 * 32 * 32 * 128 * 32K * 2 * 2 = 64 GB`。在 $N = 8\text{K}$ 时 KV Cache（16 GB）即已超越 Llama-2-7B 自身约 14 GB 的 FP16 权重，到 32K 时高达 64 GB（模型权重的 4.5 倍以上）。

### Slide 11 · 窗口注意力的局限性

![Slide 11：窗口注意力的局限性](/assets/slides/lecture-072/slide-11.jpg)

- **直观思路**：**窗口注意力**（Window Attention）——仅在缓存中保留最近一段时间的 Key-Value 状态。
- **致命缺陷**：当输入文本长度超过缓存大小、初始 token 被驱逐出缓存的那一刻，模型即发生崩溃。

**左侧示意图（Window Attention）**：

- 8×8 注意力掩码矩阵仅保留主对角线左侧固定宽度的蓝色带状区域（右下角红色为当前 token）。
- 底部序列条标明左侧灰色虚线部分为 `T-L evicted tokens`（被驱逐的 $T-L$ 个历史 token），右侧蓝色与红色部分为 `L cached tokens`（当前缓存的 $L$ 个 token）。
- 量化指标：计算复杂度 $O(TL)$（绿色 ✓），但困惑度高达 **`PPL: 5158`**（红色），下方注记：`Breaks when initial tokens are evicted.`（初始 token 被驱逐时即崩溃）。

**右侧曲线图（Llama-2-7B，`log PPL` 随 `Input Length` 0K–20K 变化）**：

- 图例包含四条曲线：`Dense Attention`（蓝）、`Window Attention`（橙）、`Sliding Window w/ Re-computation`（绿）、`StreamingLLM`（红）。
- 两条垂直虚线分别标出 `KV Cache Size`（紫色，约 2K）与 `Pre-training Length`（红色，4K）。
- 黑色粗箭头直指橙色 `Window Attention` 曲线在跨越 `KV Cache Size` 瞬间从 $\log\text{PPL} \approx 1.7$ 暴涨至 $>8$ 的拐点，标注 **`Initial tokens are evicted!`**（初始 token 被驱逐了！）。与此同时，蓝色 `Dense Attention` 在跨越 4K 预训练长度后飙升至 8–12；红色 `StreamingLLM` 与绿色 `Sliding Window w/ Re-computation` 重合，全程平稳贴近 1.7。

### Slide 12 · 其他长文本处理方法的困境对比

![Slide 12：其他长文本处理方法的困境对比](/assets/slides/lecture-072/slide-12.jpg)

本页并列对比了三种常规长文本处理方案的注意力模式、复杂度、困惑度与核心短板（标题：*Difficulties of Other Methods*）：

| 方法 | 注意力与缓存示意图要点 | 计算复杂度 | 困惑度（PPL） | 核心困境（原文评语） |
| :--- | :--- | :---: | :---: | :--- |
| **Dense Attention**（稠密全注意力） | 完整下三角蓝色矩阵；当前红色 token（`Current Token`）对全部 `T cached tokens` 计算注意力 | $O(T^2)$ ✗ | `5641` ✗ | 在长文本上效率与性能双双表现糟糕（Has poor efficiency and performance on long text.） |
| **Window Attention**（窗口注意力） | 固定宽度对角带状矩阵；丢弃 `T-L evicted tokens`，仅留 `L cached tokens` | $O(TL)$ ✓ | `5158` ✗ | 初始 token 被驱逐时即发生崩溃（Breaks when initial tokens are evicted.） |
| **Sliding Window w/ Re-computation**（带重计算的滑动窗口） | 更早历史全部截断（`previous tokens are truncated`），每步仅对最近 `L re-computed tokens` 重构局部下三角注意力 | $O(TL^2)$ ✗ | `5.43` ✓ | 每来一个新 token 都必须重新计算整个窗口的缓存（Has to re-compute cache for each incoming token.） |

这组对照直接抛出了核心科学问题：为什么“窗口注意力”和“带重计算的滑动窗口”看到的近期文本窗口完全相同，前者却在 `PPL: 5158` 彻底崩溃，而后者维持在 `PPL: 5.43`？

---

## 三、注意力汇聚现象与根因剖析

### Slide 13 · 注意力汇聚现象的实验观测

![Slide 13：注意力汇聚现象的实验观测](/assets/slides/lecture-072/slide-13.jpg)

- **实验观察（Observation）**：序列开头的初始 token 拥有极高的注意力分数，即使它们在语义上并不重要。
- **注意力汇聚点（Attention Sink）**：无论与当前查询的语义相关性如何，都会不成比例地吸纳大量注意力的 token。

**图 2 可视化与原文图注完整译文**：

- 热力图展示了 Llama-2-7B 中 `Layer 0 Head 0`、`Layer 1 Head 0`、`Layer 2 Head 0` 以及 `Layer 9 / 16 / 23 / 31 Head 0` 的注意力分布。
- **图 2（Figure 2）**：Llama-2-7B 在 256 个长度均为 16 的句子上的**平均注意力 logits**（average attention logits）可视化。关键观察包括：(1) 最底两层（第 0 层与第 1 层）的注意力图呈现“局部（local）”模式，近期 token 获得更高的注意力（亮红对角线）；(2) 在最底两层之上（从第 2 层直到第 31 层），模型在所有层和所有注意力头上都会高度集中地关注初始 token（最左列呈现一条贯穿始终的深红竖带）。

**底部 SoftMax 公式与红框标注**：

$$\mathrm{SoftMax}(x)_i = \frac{e^{x_i}}{\boxed{e^{x_1}} + \sum_{j=2}^{N} e^{x_j}}, \quad x_1 \gg x_j,\; j \in 2, \dots, N$$

红框特别圈出分母中的 $e^{x_1}$ 并以红字标注：`What window attention evicts`（窗口注意力所驱逐的正是这一项）。当 $x_1$ 远大于其余 $x_j$ 时，$e^{x_1}$ 主导了整个 SoftMax 分母；窗口注意力将其驱逐后，分母骤降导致剩余所有 token 的注意力权重被剧烈放大扭曲，直接引发模型输出崩溃。

### Slide 14 · 剖析成因：注意力汇聚为何存在

![Slide 14：剖析成因——注意力汇聚为何存在](/assets/slides/lecture-072/slide-14.jpg)

**副标题**：注意力汇聚背后的机理（The Rationale Behind Attention Sinks）

**左侧：两大底层成因**

1. **SoftMax 运算在催生注意力汇聚中的作用**：注意力分数对所有上下文 token 的总和必须严格等于 1。
   $$\mathrm{SoftMax}(x)_i = \frac{e^{x_i}}{e^{x_1} + \sum_{j=2}^{N} e^{x_j}}, \quad x_1 \gg x_j,\; j \in 2, \dots, N$$
   当某个注意力头在当前步无需从上下文提取显著信息时，多余的概率质量无处安放，只能集中倾倒到特定汇聚点上。
2. **初始 token 成为汇聚点的天然优势**：根植于自回归语言建模特性，初始 token 对后续所有 token 始终保持可见。
   - 下方示意图以句子 `S = Where are we going` 为例：前文 `Where are we` 标为 `Previous words (Context)`（前序上下文词），`going` 标为 `Word being predicted`（当前待预测词），联合概率分解为：
     $$P(S) = P(\text{Where}) \times P(\text{are} \mid \text{Where}) \times P(\text{we} \mid \text{Where are}) \times P(\text{going} \mid \text{Where are we})$$
   - 位于句首的 `Where` 几乎出现在后续每一步的条件上下文中，因此在训练过程中自然演化为全局共享的注意力汇聚锚点。

**右侧：位置 vs. 语义的控制变量实验**

- **核心问题**：初始 token 的重要性究竟源于其**位置**（position）还是其**语义**（semantics）？
  - 实验发现，在输入文本最前面人为拼接四个换行符 `"\n"`，同样可以恢复困惑度。
  - **结论**：决定性因素是**位置**！

**右下角 Llama-2-13B 实测对照表**：

| Llama-2-13B 缓存配置 | $\mathrm{PPL}\ (\downarrow)$ |
| :--- | :---: |
| `0 + 1024 (Window)` | `5158.07` |
| `4 + 1020` | `5.40` |
| `4"\n" + 1020` | `5.60` |

即使初始 4 个位置填充的是毫无语义信息的换行符 `"\n"`，困惑度依然从崩溃的 `5158.07` 恢复至 `5.60`，几乎追平保留真实前 4 个文本 token 的 `5.40`。

---

## 四、StreamingLLM：基于注意力汇聚的无限流式推理

### Slide 15 · StreamingLLM：利用注意力汇聚实现无限文本流推理

![Slide 15：StreamingLLM——利用注意力汇聚处理无限文本流](/assets/slides/lecture-072/slide-15.jpg)

- **目标（Objective）**：使在有限注意力窗口上训练得到的大语言模型，无需额外训练（without additional training），即可处理无限长度的文本。
- **核心思想（Key Idea）**：**保留注意力汇聚 token 的 KV 状态**（原文深红加粗强调），并与滑动窗口的 KV 缓存相结合，以稳定模型行为。

**左侧方法示意图（StreamingLLM (ours)）**：

- 8×8 注意力掩码矩阵在保留蓝色近期对角滑动窗口的同时，始终在最左端固定保留黄色列（`Attention Sink`），当前红色 token 同时关注汇聚区与近期窗口。
- 底部序列条示出缓存结构为“黄色 Attention Sink + 中间被丢弃的 `evicted tokens` + 右端 `L cached tokens`”。
- 量化指标：计算复杂度 $O(TL)$（绿色 ✓），困惑度 **`PPL: 5.40`**（绿色 ✓），注记：`Can perform efficient and stable language modeling on long texts.`（能够在长文本上执行高效且稳定的语言建模）。

**右侧三步滚动 KV Cache 演进示意**（4 个黄色 Attention Sinks + 4 个滚动窗口槽位）：

- **生成 Token 7（Generating Token 7）**：缓存完整保存 `[0, 1, 2, 3]`（Attention Sinks）与 `[4, 5, 6, 7]`（Rolling KV Cache），当前 token `7` 关注全部 8 个位置。
- **生成 Token 8（Generating Token 8）**：驱逐中间最旧的 token `4`（灰色虚线框），缓存滚动更新为 `[0, 1, 2, 3]` + `[5, 6, 7, 8]`。
- **生成 Token 9（Generating Token 9）**：继续驱逐 `4, 5`（`Evicted Tokens`），缓存保持恒定大小，包含 `[0, 1, 2, 3]`（`Attention Sinks`）与 `[6, 7, 8, 9]`（`Rolling KV Cache`），当前红色 token `9` 仅向缓存中保留的 8 个位置连出注意力弧线。

### Slide 16 · 位置编码重分配策略

![Slide 16：缓存内位置编码重分配](/assets/slides/lecture-072/slide-16.jpg)

- **核心规则**：**使用 token 在缓存中的位置（*in the cache*），而非其在原始文本中的位置（*in the original text*）** 来分配位置编码。

**双行位置映射示意图解读**（以生成 Token 9 为例）：

| 行标签 | Attention Sinks（黄色） | Evicted Tokens（灰色虚线） | Rolling KV Cache（蓝色 + 红色当前 token） |
| :--- | :---: | :---: | :---: |
| **生成 Token 9（原始文本位置）** | `0, 1, 2, 3` | ~~`4, 5`~~ | `6, 7, 8, 9` |
| **分配位置（Assigned Positions）** | **`0, 1, 2, 3`** | —（已驱逐不占位） | **`4, 5, 6, 7`** |

通过按缓存内连续槽位索引 `[0, 1, ..., L-1]` 计算相对位置（无论是 RoPE 旋转编码还是 ALiBi 线性偏置），缓存内任意两个 token 的相对距离始终严格落于预训练窗口内，彻底消除原始文本序号无限增长导致的位置编码外推崩坏。

---

## 五、流式性能、效率评测与消融研究

### Slide 17 · 流式语言建模性能对比

![Slide 17：跨模型家族的流式语言建模性能对比](/assets/slides/lecture-072/slide-17.jpg)

- **评测设置**：对比稠密注意力（Dense Attention）、窗口注意力（Window Attention）、带重计算的滑动窗口（Sliding Window w/ Re-computation）以及 StreamingLLM。

**四模型横向曲线解读**（横轴 `Input Length` 0K–20K，纵轴 `log PPL`；蓝线 Dense、橙线 Window、绿线 Re-computation、红线 StreamingLLM；紫虚线标出 `KV Cache Size`，红虚线标出 `Pre-training Length`）：

- **Llama-2-7B**：Window Attention 在跨越缓存容量（约 2K）后 $\log\text{PPL}$ 暴涨至 8–9；Dense Attention 在跨越 4K 预训练长度后飙升至 9–12；StreamingLLM 与重计算基线全程重合、稳定于约 1.7。
- **Pythia-12B**：Window Attention 超过缓存大小后抬升至 2.5–3.2；Dense Attention 超过 2K 预训练长度后攀升至 6–8，且在约 11K 处因显存不足中断；StreamingLLM 与重计算基线全程平稳维持在约 2.0。
- **Falcon-7B**：Dense Attention 超过 2K 后持续攀升至 >7；Window Attention 超过缓存后偏高至 2.5–3.0；StreamingLLM 与重计算基线平稳贴合于约 2.0。
- **MPT-7B**：Dense Attention 与 Window Attention 均出现剧烈失控波动（$\log\text{PPL}$ 冲高至 5–13）；StreamingLLM 与重计算基线保持平滑稳定的约 2.0。

**页面核心结论**：

- 稠密注意力在输入超出预训练注意力窗口大小后失效。
- 窗口注意力在输入超出缓存大小（初始 token 被驱逐）后失效。
- StreamingLLM 表现出高度稳定的建模性能，其困惑度紧贴“带重计算的滑动窗口”基线。

### Slide 18 · 超长文本流式建模：扩展至 400 万 Token

![Slide 18：400 万 Token 超长文本流式语言建模](/assets/slides/lecture-072/slide-18.jpg)

**副标题**：超长文本语言建模（Super Long Language Modeling）

- 借助 StreamingLLM，包括 **Llama-2**、**MPT**、**Falcon** 与 **Pythia** 在内的主流开源模型家族，均可在长达 **400 万（4M）个 token** 的超长序列上保持有效建模。

**四组模型家族 0M–4M 曲线解读**（横轴 `Input Length` 0M 至 4M，纵轴 `log PPL` 从 0.5 起步）：

- **Llama-2 (StreamingLLM)**：测试 `Llama-2-7B`（蓝）、`Llama-2-13B`（橙）、`Llama-2-70B`（绿）；三条曲线在 400 万 token 全程零发散，且严格遵循参数规模越大困惑度越低的规律（70B 稳定在 $\log\text{PPL} \approx 1.3\text{–}1.5$）。
- **Pythia (StreamingLLM)**：测试 `Pythia-2.8B`（蓝）、`Pythia-6.9B`（橙）、`Pythia-12B`（绿）；三档规模全程平稳。
- **Falcon (StreamingLLM)**：测试 `Falcon-7B`（蓝）与 `Falcon-40B`（橙）；40B 持续低于 7B，跨 4M token 稳定运行。
- **MPT (StreamingLLM)**：测试 `MPT-7B`（蓝）与 `MPT-30B`（橙，采用 ALiBi 位置编码）；30B 持续优于 7B，验证了方法对不同位置编码机制的普适性。

### Slide 19 · 推理效率：最高 22.2 倍加速与显存开销

![Slide 19：推理延迟与显存效率评测](/assets/slides/lecture-072/slide-19.jpg)

- **对比基线（Comparison baseline）**：带重计算的滑动窗口方法（Sliding Window with Re-computation）；由于需要在每个解码步对整个窗口执行二次复杂度的注意力计算，其算力消耗极为沉重。
- **加速收益**：StreamingLLM 相比该基线实现最高 **22.2 倍** 的解码加速比（up to 22.2x speedup），使大语言模型在实时流式应用中的低延迟部署成为可行方案。

**柱状图精确数值对照**（灰色柱：`Sliding Window with Re-computation`；暗红色柱：`StreamingLLM`；横轴为缓存大小 `256, 512, 1024, 2048, 4096`）：

**Llama-2-7B**：

| 缓存大小 | 重计算延迟 (ms) | StreamingLLM 延迟 (ms) | 延迟加速比 | 重计算显存 (GB) | StreamingLLM 显存 (GB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `256` | `63` | `31` | $2.0\times$ | `13` | `13` |
| `512` | `103` | `31` | $3.3\times$ | `13` | `13` |
| `1024` | `223` | `35` | $6.4\times$ | `14` | `14` |
| `2048` | `523` | `45` | $11.6\times$ | `16` | `16` |
| `4096` | `1411` | `65` | $21.7\times$ | `21` | `19` |

**Llama-2-13B**：

| 缓存大小 | 重计算延迟 (ms) | StreamingLLM 延迟 (ms) | 延迟加速比 | 重计算显存 (GB) | StreamingLLM 显存 (GB) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `256` | `99` | `48` | $2.1\times$ | `25` | `25` |
| `512` | `169` | `52` | $3.3\times$ | `25` | `26` |
| `1024` | `361` | `60` | $6.0\times$ | `26` | `27` |
| `2048` | `860` | `75` | $11.5\times$ | `29` | `29` |
| `4096` | `2355` | `106` | **$22.2\times$** | `36` | `34` |

在缓存窗口为 4096 时，StreamingLLM 不仅将 Llama-2-13B 的单 token 延迟从 `2355 ms` 压缩至 `106 ms`（实现 22.2 倍加速），还因免除了整窗重算的临时激活显存，将峰值显存由 `36 GB` 降至 `34 GB`（Llama-2-7B 由 `21 GB` 降至 `19 GB`）。

### Slide 20 · 消融实验：需要多少个注意力汇聚点

![Slide 20：消融实验——注意力汇聚点数量选择](/assets/slides/lecture-072/slide-20.jpg)

- 探究恢复模型困惑度需要保留多少个注意力汇聚点。
- **实验结论**：通常保留 **4 个注意力汇聚点** 即已足够（4 attention sinks are generally enough）。

**消融实验完整数据表**（缓存配置格式为 `Sink 数量 + 近期窗口大小`；原图以红框高亮第 4 列）：

| 模型 / 缓存配置（总容量 2048） | `0+2048` | `1+2047` | `2+2046` | **`4+2044`** | `8+2040` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Falcon-7B** | `17.90` | `12.12` | `12.12` | **`12.12`** | `12.12` |
| **MPT-7B** | `460.29` | `14.99` | `15.00` | **`14.99`** | `14.98` |
| **Pythia-12B** | `21.62` | `11.95` | `12.09` | **`12.09`** | `12.02` |

| 模型 / 缓存配置（总容量 4096） | `0+4096` | `1+4095` | `2+4094` | **`4+4092`** | `8+4088` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Llama-2-7B** | `3359.95` | `11.88` | `10.51` | **`9.59`** | `9.54` |

数据表明，Falcon-7B、MPT-7B 与 Pythia-12B 在引入 1 个汇聚点后即已基本恢复困惑度；Llama-2-7B 则在 1 个（`11.88`）和 2 个（`10.51`）时仍有改善空间，至 4 个汇聚点（`9.59`）时趋于收敛，增至 8 个（`9.54`）增益微乎其微。因此 `S = 4` 是跨模型通用的稳健选择。

---

## 六、专用汇聚 Token 预训练、跨架构共性与能力边界

### Slide 21 · 使用专用注意力汇聚 Token 进行预训练

![Slide 21：使用专用注意力汇聚 Token 进行预训练](/assets/slides/lecture-072/slide-21.jpg)

- **问题思路（Idea）**：**为什么需要 4 个注意力汇聚点？** 我们能否预训练出一个只需要单个注意力汇聚点的大语言模型？**可以（Yes!）**
- **方法（Method）**：在所有训练样本的最开头引入一个额外的可学习 token（extra learnable token），充当专用的注意力汇聚点。
- **结果（Result）**：经此预训练的模型在流式场景中**仅需这 1 个汇聚 token** 即可保持完整性能，而普通预训练模型（vanilla models）则需要保留多个初始 token。

**左下图（Figure 6）**：

- 图注译文：图 6——带与不带汇聚 token 模型的预训练损失曲线（Training Loss 从 2.8 下降至约 2.51，横轴 0 至 140k Steps，蓝线为 `Vanilla`，橙线为 `+ Sink Token`）。两个模型呈现出几乎一致的收敛趋势，证明加入专用汇聚 token 不损害预训练效果。

**右上表（7 项下游零样本基准评测，原图红框标注 `+Sink Token`）**：

| 方法 | ARC-c | ARC-e | HS | LBD | OBQA | PIQA | WG |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla | `18.6` | `45.2` | `29.4` | `39.6` | `16.0` | `62.2` | `50.1` |
| **`+Sink Token`** | **`19.6`** | **`45.6`** | **`29.8`** | **`39.9`** | **`16.6`** | **`62.6`** | **`50.8`** |

在全部 7 项基准上，`+Sink Token` 的得分均小幅领先于 `Vanilla`。

**右下表（流式困惑度对比：Vanilla vs. Zero Sink vs. Learnable Sink）**：

| 缓存配置 | `0+1024` | `1+1023` | `2+1022` | `4+1020` |
| :--- | :---: | :---: | :---: | :---: |
| **Vanilla** | `27.87` | `18.49` | `18.05` | `18.05` |
| **Zero Sink** | `29214` | `19.90` | `18.27` | `18.01` |
| **Learnable Sink** | `1235` | **`18.01`** | `18.01` | `18.02` |

原图红框直观对比了 `Vanilla`（需保留 2–4 个初始 token 才从 `18.49` 降至 `18.05`）与 `Learnable Sink`（仅凭 `1+1023` 单个汇聚点即直接达到最优 `18.01`）；同时也反向印证了专用汇聚点的强吸纳效应——若在 `0+1024` 中丢弃该汇聚点，`Zero Sink` 与 `Learnable Sink` 的困惑度会瞬间飙升至 `29214` 与 `1235`。

### Slide 22 · 其他 Transformer 中的注意力汇聚：ViT 与 BERT

![Slide 22：其他 Transformer 架构中的注意力汇聚——ViT 与 BERT](/assets/slides/lecture-072/slide-22.jpg)

**副标题**：编码器模型——ViT 与 BERT（Encoder Models: ViT and BERT）

Attention Sink 并非因果解码器 LLM 独有，而是广泛存在于各类基于 SoftMax 的 Transformer 编码器中：

- **左图（ViT，页脚引用 *Vision Transformers Need Registers*）**：
  - 展示三幅输入图像（花蕊上的昆虫、山间缆车、枝头翠鸟）在 **DeiT-III**、**CLIP** 与 **DINOv2** 视觉 Transformer 中的特征/注意力分布图，可见在天空、虚化背景等无显著物体的区域出现了稀疏而耀眼的高激活异常点。
  - 原文注记：**ViT 中，注意力汇聚出现在低语义的背景像素中**（ViT: attention sinks emerge in low semantic background pixels.）。
- **右图（BERT）**：
  - 展示 BERT `Layer 3 Head 0` 至 `Layer 11 Head 0` 共 9 张注意力热力图（输入句分词序列为 `[CLS] streaming ##ll ##m can work on infinite length texts without com ##promising efficiency and performance [SEP]`）。几乎所有深层注意力头的最右侧列均出现醒目的深红色垂直条带。
  - 原文注记：**BERT 中，注意力汇聚是位于所有句子末尾的 `[SEP]` token**（BERT: attention sinks are [SEP] tokens at the end of all sentences）。

### Slide 23 · StreamingLLM 能否带来无限上下文

![Slide 23：StreamingLLM 能否提供无限上下文](/assets/slides/lecture-072/slide-23.jpg)

**标题**：StreamingLLM 能否为我们带来无限**上下文**？（Can StreamingLLM give us infinite *context*?）

- **核心界定**：**不间断聊天 $\neq$ 无限上下文**（Non-stop chatting $\neq$ Infinite context）。
- **根本限制**：**一旦 token 被驱逐出缓存，模型就无法再对其施加注意力**（Tokens that are evicted from cache cannot be attended.）。

**左侧任务示例（长距离键值行检索）**：

```text
Input Content:
Below is a record of lines I want you to remember.
The REGISTER_CONTENT in line 0 is <8806>
[omitting 9 lines...]
The REGISTER_CONTENT in line 10 is <24879>
[omitting 8 lines...]
The REGISTER_CONTENT in line 20 is <45603>
Query: The REGISTER_CONTENT in line 0 is
The REGISTER_CONTENT in line 21 is <29189>
[omitting 8 lines...]
The REGISTER_CONTENT in line 30 is <1668>
Query: The REGISTER_CONTENT in line 10 is
The REGISTER_CONTENT in line 31 is <42569>
[omitting 8 lines...]
The REGISTER_CONTENT in line 40 is <34579>
Query: The REGISTER_CONTENT in line 20 is
[omitting remaining 5467 lines...]

Desired Output:
["<8806>", "<24879>", "<45603>", ...]
```

图中回指箭头标出每条 `Query` 都需要精确检索早先特定行中记录的 `<REGISTER_CONTENT>` 数值。

**右侧实测准确率表（Llama-2-7B-32K-Instruct）**：

| 行距离（Line Distances） | Token 距离（Token Distances） | `4+2044` | `4+4092` | `4+8188` | `4+16380` |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `20` | `460` | `85.80` | `84.60` | `81.15` | `77.65` |
| `40` | `920` | `80.35` | `83.80` | `81.25` | `77.50` |
| `60` | `1380` | `79.15` | `82.80` | `81.50` | `78.50` |
| `80` | `1840` | `75.30` | `77.15` | `76.40` | `73.80` |
| **`100`** | **`2300`** | **`0.00`** | `61.60` | `50.10` | `40.50` |
| `150` | `3450` | `0.00` | `68.20` | `58.30` | `38.45` |
| `200` | `4600` | `0.00` | `0.00` | `62.75` | `46.90` |
| `400` | `9200` | `0.00` | `0.00` | `0.00` | `45.70` |
| `600` | `13800` | `0.00` | `0.00` | `0.00` | `28.50` |
| `800` | `18400` | `0.00` | `0.00` | `0.00` | `0.00` |
| `1000` | `23000` | `0.00` | `0.00` | `0.00` | `0.00` |

图中红框与指示箭头精准标出了截断效应：在 `4+2044` 缓存配置下，当检索目标的 Token 距离从 `1840` 增大至 `2300`（超过窗口容量 `2044`，标注 `exceed`）时，准确率由 `75.30` 直接跌落归零（标注 `drop to zero`）。`4+4092`、`4+8188`、`4+16380` 各自在红线下方（距离超过缓存容量后）呈现完全一致的归零边界。

- **页面底部开放问题**：**如何解决这一问题？**（How to solve this issue?）——这也直接引出了讲者团队面向真正长上下文精确检索的后续研究方向（如区分检索头与流式头的 DuoAttention 架构）。

### Slide 24 · 总结与开源资源

![Slide 24：致谢与开源资源](/assets/slides/lecture-072/slide-24.jpg)

**标题**：感谢聆听！（Thanks for Listening!）

- 我们提出了 **StreamingLLM**，使大语言模型的流式部署成为可能。
- **论文（Paper）**：https://arxiv.org/abs/2309.17453
- **代码（Code）**：https://github.com/mit-han-lab/streaming-llm
- **演示视频（Demo）**：https://youtu.be/UgDcZ3rvRPg
- **技术博客（Blog）**：https://hanlab.mit.edu/blog/streamingllm
- 右下角附 Slide 05 中的 `w/o StreamingLLM` 与 `w/ StreamingLLM` 实机终端对比演示缩略图。
