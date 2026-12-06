本精学指南面向 AI 基础设施工程师与系统研究者，从 **MoE 分布式训练拓扑、隐空间几何对齐数学、GPU 显存与算力定量建模、多租户推理服务（Expert Parallelism & 动态热插拔）** 四个硬核维度深度拆解 **GPU MODE Lecture 71: FlexOlmo**。相比仅覆盖讲义原貌的完整版，本指南将幻灯片中一笔带过的路由协调机制、参数/显存缩放公式、负载均衡梯度与推理系统内核展开为可直接落地的系统工程剖析。

---

## 1. 全栈定位与学习地图：为什么 MoE 是数据治理的系统解

在传统的 LLM 系统栈中，**混合专家模型（MoE）**与**数据合规治理（Data Licensing / Opt-out / Privacy）**分属两个互不相交的领域：前者是 GPU 算力效率工具，后者是法律与离线数据清洗流程。FlexOlmo 的本质突破在于用**计算图与参数存储的物理隔离**取代了昂贵的全局重训：

- **训练瓶颈**：中心化训练要求每一步在 GPU 集群内部通过 Data Parallel / Tensor Parallel / Expert Parallel 同步来自所有数据源的梯度；一旦某份数据因隐私或数据驻留法规不能离开本地机房，或者在模型上线 6 个月后授权过期，中心化系统就必须重新耗费 $O(N_{\text{active}} \cdot D_{\text{total}})$ 算力从零重训。
- **架构解耦思路**：如果将所有数据方必须共享的**上下文聚合算子（Embedding、`RMSNorm`、`MHA`）**以及基础语言能力（`FFN_pub`）锁定在冻结的公开锚点模型上，而将各数据所有方的增量知识严格封存在独立的 **FFN 专家权重矩阵** 与 **单列路由器向量** 中，那么“跨机构协作训练”就退化为**零跨集群通信的异步并行作业**，“数据合规退出”就退化为**零浮点运算的张量切片删除**。

---

## 2. 三代 MoE 训练范式深度对比

为了看清 FlexOlmo 在 MoE 演进谱系中的精确位置，下表从通信拓扑、数据驻留、退训成本与表示空间一致性等底层系统维度，系统对比了 **标准端到端 MoE**、**事后 MoE 合并 / Sparse Upcycling** 与 **FlexOlmo 异步独立专家训练**：

| 对比维度 | 标准端到端 MoE<br>（Mixtral 8×7B / DeepSeek-V3） | Upcycled / 事后合并 MoE<br>（Sparse Upcycling / BTX） | **FlexOlmo 异步独立专家 MoE**<br>（本讲核心） |
| --- | --- | --- | --- |
| **训练数据访问模式** | 100% 中心化混合采样 | 专家独立预训练，**合并后仍需中心化访问全部数据**微调路由与主干 | **零跨方原始数据共享**；仅分发公开锚点模型，各数据方本地孤岛训练 |
| **跨数据方通信拓扑** | 高频 NVLink/IB **All-to-All** + **AllReduce** 同步梯度 | 合并后阶段需全局同步通信 | **零跨方通信**（Embarrassingly Parallel，完全异步，可跨月分批接入） |
| **共享主干（MHA / Norm）状态** | 全程联合更新，随全部语料演进 | 各副本各自更新后强行权重平均（存在表示空间漂移） | **在所有私有训练阶段严格冻结**，保证残差流流形严格不变 |
| **单方本地训练显存开销** | 需承载完整 $N$-专家网络与全量优化器状态 | 需更新全参数稠密模型（MHA + FFN 优化器状态） | **仅更新单专家 $\text{FFN}_i$ + 单列 $r_i$**（冻结参数无需梯度与 Adam 状态） |
| **Router 构造方式** | $W_r \in \mathbb{R}^{h \times N}$ 端到端联合反向传播 | 随机初始化 $W_r$ 后在混合数据上重训 | 固定公共锚点列 $r_{\text{pub}}$，各方独立对齐领域列 $r_i$，拼装时直接**按列拼接** |
| **新增/撤回数据源（Opt-out）成本** | 必须全量重训：$O(6 P_{\text{active}} D_{\text{total}})$ | 必须重新合并并在剩余全量数据上重训 Router 与 MHA | **$O(1)$ 零重训**：直接增删 $(\text{FFN}_i, r_i)$，数学意义上 100% 精确移除 |
| **跨方梯度泄露风险** | 高（任意语料梯度污染全部共享层与全部专家） | 高（平均 MHA 及联合微调阶段写入全模型） | **零泄露**（数据方 $i$ 的梯度永远不会触碰主干或任何 $j \neq i$ 的专家） |

<div class="callout" markdown="1">
<strong>核心系统洞见：冻结主干是“零通信拼装”的必要代数条件</strong><br />
在 BTX（Branch-Train-MiX）等传统 MoE 合并方案中，各数据方在本地独立更新了 `MHA` 与 `RMSNorm`，导致不同检查点在第 $l$ 层输出的隐状态分布 $p_i(x^{(l)})$ 发生旋转与缩放偏移；即使把它们的 `MHA` 权重取平均，得到的平均主干输出 $x_{\text{avg}}^{(l)}$ 对任何一个专家 $\text{FFN}_i$ 来说都是分布外输入（OOD）。FlexOlmo 通过**强行冻结公开锚点的全部 `Embed / Norm / MHA / FFN_pub`**，以略微牺牲主干自适应弹性（约 10% 上限差距）为代价，换取了跨任意数量独立机房的**严格隐空间不变性**。
</div>

---

## 3. FlexOlmo 端到端系统流与异步拼装拓扑图解

下面的硬件/张量级架构图完整刻画了 FlexOlmo 从 **阶段 1（公开锚点预训练）→ 阶段 2（多机房异步 2-专家训练）→ 阶段 3（零训练列拼接拼装）→ 阶段 4（零成本精确退出）** 的全链路数据流与参数冻结边界：

```text
═══════════════════════════════════════════════════════════════════════════════════════
  Stage 1: Public Anchor Pre-training (公开集群 · 1T Tokens Common Crawl)
═══════════════════════════════════════════════════════════════════════════════════════
  [Public Cluster] ──▶ Dense 7B Backbone M_pub (L=32, h=4096, 32 Heads)
                       ├── Frozen Backbone: Embed, [Norm1, MHA, Norm2]_{l=1..32}, LM_Head
                       ├── Anchor Expert:   [FFN_pub]_{l=1..32}
                       └── Anchor Vector:   [r_pub ∈ R^h]_{l=1..32}  (公共路由坐标系基准)
                                  │
        ┌─────────────────────────┼─────────────────────────┐  (仅下发公开只读权重，
        ▼                         ▼                         ▼   原始私有数据永不离域)
═══════════════════════════════════════════════════════════════════════════════════════
  Stage 2: Asynchronous Siloed 2-Expert Training (各数据方本地集群 · 50B Tokens/方)
═══════════════════════════════════════════════════════════════════════════════════════
  ┌─ Owner 1 (News 私有集群) ──┐  ┌─ Owner 2 (Math 私有集群) ──┐  ┌─ Owner 3 (Code 私有集群) ──┐
  │ Input x^(l) (Frozen MHA)   │  │ Input x^(l) (Frozen MHA)   │  │ Input x^(l) (Frozen MHA)   │
  │         │                  │  │         │                  │  │         │                  │
  │  Router [r_pub* | r_1]     │  │  Router [r_pub* | r_2]     │  │  Router [r_pub* | r_3]     │
  │      ┌──┴───┐              │  │      ┌──┴───┐              │  │      ┌──┴───┐              │
  │  [FFN_pub*][FFN_1] (Train) │  │  [FFN_pub*][FFN_2] (Train) │  │  [FFN_pub*][FFN_3] (Train) │
  │  (* = Frozen, 无梯度写入)   │  │  (* = Frozen, 无梯度写入)   │  │  (* = Frozen, 无梯度写入)   │
  └─────────────┬──────────────┘  └─────────────┬──────────────┘  └─────────────┬──────────────┘
                │ 仅上传 (FFN_1, r_1)            │ 仅上传 (FFN_2, r_2)            │ 仅上传 (FFN_3, r_3)
                └───────────────────────────────┼───────────────────────────────┘
                                                ▼
═══════════════════════════════════════════════════════════════════════════════════════
  Stage 3: Plug-and-Play MoE Assembly (零重训 · 直接权重堆叠与路由列拼接)
═══════════════════════════════════════════════════════════════════════════════════════
  x^(l) ∈ R^(1×h) ──▶ Router Matrix W_r = [ r_pub | r_1 | r_2 | r_3 | ... ] ∈ R^(h×K)
                             │
                             ▼  Top-k (k=2) Softmax Gating: g = Softmax(TopK(x^(l) W_r))
                ┌────────────┼────────────┬────────────┐
                ▼            ▼            ▼            ▼
            [FFN_pub]     [FFN_1]      [FFN_2]      [FFN_3]   (各层并排挂载，激活 k=2 个)
                └────────────┴─────┬──────┴────────────┘
                                   ▼  y^(l) = Σ_{i ∈ TopK} g_i(x^(l)) · FFN_i(x^(l))

═══════════════════════════════════════════════════════════════════════════════════════
  Stage 4: Instant Exact Opt-out (例: News 方要求退出 · O(1) 零重训精确切除)
═══════════════════════════════════════════════════════════════════════════════════════
  Delete Column r_1 & Weights FFN_1 ──▶ W_r' = [ r_pub | r_2 | r_3 ], Experts' = [FFN_pub, FFN_2, FFN_3]
  ✓ 剩余全部权重比特级从未受 D_1 梯度影响    ✓ 0 FLOPs 退训开销    ✓ 其余领域性能几乎零波动
```

对照原报告 Slide 41 与 Slide 44–46 的视觉结构，可以直观看到“2-专家协同训练 + 路由列向量分解”正是打通整个流水线的关键铰链：

![FlexOlmo 核心架构示意（Slide 41）：以固定 $r_{\text{pub}}$ 为公共基准训练各领域路由列向量，拼装时零训练拼接为 $h \times N$ 矩阵](/assets/images/l071_s41_nonparametric_router.png)

---

## 4. 路由器对齐与协同训练的数学原理深度推导

为什么不能直接把多个独立训练的稠密模型线性平均（Model Soup），也不能把各自自由训练的 2-专家路由器直接拼在一起？我们从线性代数与优化几何的角度一步步推导。

### 4.1 为何朴素参数平均（Model Soup）与未对齐路由会塌缩

#### 1. 稠密权重平均的破坏性干涉（Parameter Interference）

设公开模型参数为 $\theta_{\text{pub}}$，数据方 $i$ 在私有域 $D_i$ 上独立全参数微调得到的任务向量（Task Vector）为 $\Delta \theta_i = \theta_i - \theta_{\text{pub}}$。Model Soup 的合并结果为：

$$\theta_{\text{soup}} = \theta_{\text{pub}} + \frac{1}{N} \sum_{i=1}^{N} \Delta \theta_i$$

当 $D_1, \dots, D_N$ 高度异构（例如数学符号推理 vs. 代码语法 vs. 新闻报道）时，不同任务向量在隐藏神经元的激活方向上存在显著的负相关或大幅度缩放稀释：
- **稀释效应（Dilution）**：若仅有 Math 专家在第 $m$ 个神经元上编码了关键数学推理权重 $\Delta w_{\text{math}, m}$，其余 7 个专家在该分量上近似为 0，则直接平均会将其幅值直接衰减为原来的 $\frac{1}{8}$，这精准解释了 Slide 54 中 Model Soup 在 **Math2 上从 50.6 暴跌至 17.4** 的实验现象！
- **非线性流形偏移**：神经网络损失曲面在远离 $\theta_{\text{pub}}$ 后不再满足线性模式连通性（Linear Mode Connectivity），不同域微调后的 `MHA` 注意力头分工已经发生不可逆漂移。

#### 2. 未协调路由器的尺度与偏置失配（Uncalibrated Router Collapse）

假设各数据方 $i$ 在本地 2-专家训练时**允许同时自由优化** $r_{\text{pub}}^{(i)}$ 和 $r_i$，没有任何共享坐标系约束。那么对于任意标量缩放 $\alpha_i > 0$ 和任意平移向量 $c_i \in \mathbb{R}^h$（使得 $x^\top c_i$ 近似常量）：

$$\text{Softmax}\big(x^\top [r_{\text{pub}}^{(i)}, \; r_i]\big)$$

仅依赖于差值向量 $x^\top (r_i - r_{\text{pub}}^{(i)})$！这意味着不同数据方学到的路由向量对 $(r_{\text{pub}}^{(i)}, r_i)$ 之间存在**任意未知的缩放系数 $\alpha_i$ 与基准偏移 $b_i$**。一旦在合并时把不同所有方各自自由优化出的 $r_1, r_2, \dots, r_{N-1}$ 强行拼成矩阵 $W_r = [r_{\text{pub}}, r_1, \dots, r_{N-1}]$，范数偏大（$\|r_j\|_2$ 更大）或均值偏置更高的某一个专家就会在全词表上系统性地碾压其他专家的 Logit 分数，导致严重的**路由劫持（Router Hijacking / Expert Collapse）**。

### 4.2 FlexOlmo 的几何解法：冻结主干 + 公共锚点 $r_{\text{pub}}$ + 领域原型路由

FlexOlmo 通过三重数学约束彻底消除了上述自由度失配：

#### 第一重约束：残差流输入流形不变性（Frozen Backbone）

在第 $l$ 层 Transformer 块中，所有数据方冻结相同的嵌入层、层归一化与多头自注意力权重，因此对于同一段输入序列，进入第 $l$ 层路由器的隐状态 $x^{(l)} \in \mathbb{R}^h$ 在**本地 2-专家训练阶段**与**拼装后 $N$-专家推理阶段**处于完全一致的向量空间（误差仅来自浅层专家输出累加到残差流的高阶微扰，且由于 $\text{FFN}_{\text{pub}}$ 在浅层仍主导通用特征，微扰受控）。

#### 第二重约束：领域嵌入初始化与无参数路由器原型（Domain-Informed Prototype）

将第 $l$ 层路由器矩阵 $W_r^{(l)} \in \mathbb{R}^{h \times N}$ 视为 $N$ 个专家的领域原型向量集合 $[r_{\text{pub}}^{(l)}, r_1^{(l)}, \dots, r_{N-1}^{(l)}]$。对于领域 $i$ 的本地语料 $D_i$，利用冻结主干前向计算其第 $l$ 层隐状态分布的质心（或经 L2 归一化校准的领域嵌入向量）：

$$\mu_i^{(l)} = \mathbb{E}_{x \sim D_i}\!\left[\frac{x^{(l)}}{\|x^{(l)}\|_2}\right], \qquad r_i^{(l, 0)} = \gamma \cdot \frac{\mu_i^{(l)}}{\|\mu_i^{(l)}\|_2}$$

其中公共锚点原型 $r_{\text{pub}}^{(l)}$ 在公开语料 $D_{\text{pub}}$ 上预先计算并**全局锁定**（对所有数据所有方保持比特级一致）。

#### 第三重约束：本地 2-专家协同训练与负载均衡校准

在数据方 $i$ 的本地 2-专家训练中，第 $l$ 层前向路由计算为：

$$z^{(l)} = x^{(l)} \big[\, r_{\text{pub}}^{(l)} \;\big|\; r_i^{(l)} \,\big] = \big[\, x^{(l)\top} r_{\text{pub}}^{(l)}, \;\; x^{(l)\top} r_i^{(l)} \,\big] \in \mathbb{R}^{1 \times 2}$$

$$g^{(l)} = \text{Softmax}\!\left(z^{(l)}\right), \qquad y^{(l)} = g_0^{(l)} \, \text{FFN}_{\text{pub}}^{(l)}\!\big(x^{(l)}\big) + g_1^{(l)} \, \text{FFN}_i^{(l)}\!\big(x^{(l)}\big)$$

关键在于：**$r_{\text{pub}}^{(l)}$ 与 $\text{FFN}_{\text{pub}}^{(l)}$ 在所有数据方的本地训练中均保持冻结**，因此：

1. **统一的 Logit 标尺**：对任意输入 Token $x^{(l)}$，决策边界完全由相对得分 $\Delta z_i(x^{(l)}) = x^{(l)\top} r_i^{(l)} - x^{(l)\top} r_{\text{pub}}^{(l)}$ 决定。当 Token 属于通用语言分布时，梯度与负载约束促使 $x^{(l)\top} r_i^{(l)} \le x^{(l)\top} r_{\text{pub}}^{(l)}$；只有当 Token 属于私有域 $D_i$ 且 $\text{FFN}_i$ 能显著降低交叉熵损失时，才会产生 $x^{(l)\top} r_i^{(l)} > x^{(l)\top} r_{\text{pub}}^{(l)}$。
2. **自然的多专家排序可比性**：当 $N$ 个专家拼装到一起进行 Top-$k$（例如 $k=2$）路由时，比较任意两个陌生专家 $i$ 与 $j$ 的得分等价于比较它们各自相对于**同一个全局基准 $x^{(l)\top} r_{\text{pub}}^{(l)}$ 的相对优势**：
   $$x^{(l)\top} r_i^{(l)} - x^{(l)\top} r_j^{(l)} = \underbrace{\big(x^{(l)\top} r_i^{(l)} - x^{(l)\top} r_{\text{pub}}^{(l)}\big)}_{\text{专家 } i \text{ 相对公开锚点的边际增益}} - \underbrace{\big(x^{(l)\top} r_j^{(l)} - x^{(l)\top} r_{\text{pub}}^{(l)}\big)}_{\text{专家 } j \text{ 相对公开锚点的边际增益}}$$
   这就从数学上解释了为何**从未见过彼此语料的 Math 专家与 Code 专家在直接列拼接后能够准确路由**，且在 Math2 上几乎零损耗地复现单域 Math 专家的 50.7 分！

#### 2-专家本地训练中的辅助负载均衡损失（Auxiliary Load-Balancing Loss）

为避免本地 2-专家训练退化为“100% 全部走 $\text{FFN}_i$”（这会让 $\text{FFN}_i$ 像稠密微调一样失去与 $\text{FFN}_{\text{pub}}$ 的协同能力）或“100% 全部走 $\text{FFN}_{\text{pub}}$”（导致 $\text{FFN}_i$ 梯度饥饿），每个本地训练步对 batch 内 $T$ 个 Token 引入标准 Switch/OLMoE 风格的辅助负载均衡损失：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{LM}} + \alpha_{\text{bal}} \cdot 2 \sum_{e \in \{\text{pub}, i\}} f_e \cdot P_e$$

其中 $f_e = \frac{1}{T}\sum_{t=1}^T \mathbb{I}[\arg\max z_t = e]$ 为实际路由到专家 $e$ 的 Token 比例，$P_e = \frac{1}{T}\sum_{t=1}^T g_{t, e}$ 为路由器分配给专家 $e$ 的平均概率质量。当两者均匀分担（$f_{\text{pub}} = f_i = 0.5$）时，该项达到理论最小值 $\alpha_{\text{bal}} \cdot 2 \cdot (0.25 + 0.25) = \alpha_{\text{bal}}$，从而迫使 $\text{FFN}_i$ 与 $\text{FFN}_{\text{pub}}$ 形成稳定的分工协同。

---

## 5. GPU 显存、带宽、算力与退训成本的精确量化建模

下面基于 Slide 51 给出的 **7B 基础模型规格**（$L = 32$ 层，$h = 4096$，32 个注意力头 $d_{\text{head}}=128$，采用现代 OLMo/Llama 标准 SwiGLU FFN 中间维度 $d_{\text{ff}} = 11008$，词表 $V \approx 50,304$），定量拆解动态挂载 $K$ 个专家时的 **HBM 显存占用、单 Token 推理算力/带宽、本地训练显存优势以及 Opt-out 退训节省成本**。

### 5.1 精确参数与 BF16 显存拆解公式

逐模块计算参数量：

1. **共享冻结主干（Shared Frozen Backbone）**：
   - 32 层标准 MHA（$W_Q, W_K, W_V, W_O \in \mathbb{R}^{h \times h}$）：
     $$P_{\text{MHA}} = L \cdot 4 h^2 = 32 \times 4 \times 4096^2 = 2,147,483,648 \approx 2.15\text{B}$$
   - 词嵌入 + 输出头（Untied `Embed` + `LM_Head`）与 65 层 `RMSNorm`：
     $$P_{\text{emb+norm}} \approx 2 V h + (2L+1)h \approx 2 \times 50304 \times 4096 \approx 0.41\text{B}$$
   - **共享主干合计**：$P_{\text{shared}} \approx 2.56\text{B}$（BF16 权重占用 $\approx 5.12\text{ GB}$）。

2. **单个领域专家（Per-Expert FFN + Router Column）**：
   - 32 层 SwiGLU FFN（包含 `W_gate`, `W_up`, `W_down` 三个 $h \times d_{\text{ff}}$ 矩阵）：
     $$P_{\text{FFN}} = L \cdot 3 h d_{\text{ff}} = 32 \times 3 \times 4096 \times 11008 = 4,328,521,728 \approx 4.33\text{B}$$
   - 对应的 32 层路由列向量 $r_i \in \mathbb{R}^{4096}$：
     $$P_{\text{router}} = L \cdot h = 32 \times 4096 = 131,072 \approx 0.13\text{M} \quad (\text{不足 FFN 的 } 0.003\%)$$
   - **单专家合计**：每动态挂载 1 个专家，总参数增加 **$\Delta P = 4.33\text{B}$**，BF16 显存增加 **$\Delta M_{\text{BF16}} = 8.66\text{ GB}$**（INT4/FP4 量化下仅增加 $\approx 2.16\text{ GB}$）。

3. **动态挂载 $K$ 个专家（Top-$k$ 激活）的系统缩放表**：

| 挂载专家数 $K$ | 典型部署形态 | 总参数量 $P_{\text{total}}(K)$ | BF16 权重 HBM | Top-2 激活参数 $P_{\text{active}}$ | Decode 单 Token 算力 ($\approx 2 P_{\text{active}}$) | Decode 最低访存 (Batch=1, BF16) |
| :---: | --- | :---: | :---: | :---: | :---: | :---: |
| **$K = 1$** | Flex-Public（纯公开基线） | $6.89\text{B}$ | $13.78\text{ GB}$ | $6.89\text{B}$ (Top-1) | $13.8\text{ GFLOPs}$ | $13.78\text{ GB}$ |
| **$K = 2$** | 单数据方本地训练 / 双域部署 | $11.22\text{B}$ | $22.44\text{ GB}$ | $11.22\text{B}$ | $22.4\text{ GFLOPs}$ | $22.44\text{ GB}$ |
| **$K = 4$** | Flex-Public + Code + Math + News | $19.88\text{B}$ | $39.76\text{ GB}$ | $11.22\text{B}$ | **$22.4\text{ GFLOPs}$** | **$22.44\text{ GB}$** |
| **$K = 8$** | **完整 8-专家 FlexOlmo** | **$37.20\text{B}$** | **$74.40\text{ GB}$** | **$11.22\text{B}$** | **$22.4\text{ GFLOPs}$** | **$22.44\text{ GB}$** |
| **$K = 16$** | 大规模 16-机构联盟模型 | $71.84\text{B}$ | $143.68\text{ GB}$ | $11.22\text{B}$ | **$22.4\text{ GFLOPs}$** | **$22.44\text{ GB}$** |

> **关键硬件推论**：
> 1. **推理算力与单请求解码带宽恒定**：只要保持 Top-$k=2$ 路由，无论模型从 $K=2$ 扩展到 $K=8$ 还是 $K=16$，单个 Token 的 Decode FLOPs 恒定为 $22.4\text{ GFLOPs}$，在 H100 SXM（$3.35\text{ TB/s}$ HBM3 带宽）上 Batch=1 的权重访存下界恒定为 $22.44\text{ GB} / 3.35\text{ TB/s} \approx 6.7\text{ ms/token}$（$\approx 149\text{ tok/s}$），完全不随专家总数 $K$ 线性恶化！
> 2. **大 Batch 下的访存分化**：当推理并发 Batch Size $B$ 增大使得所有 $K$ 个专家在一个 Decode Step 内都被至少一个请求命中时，HBM 权重读取量会趋近于 $M_{\text{BF16}}(K) = 5.12 + 8.66 K\text{ GB}$；因此当 $K \ge 8$ 时，需借助 **Expert Parallelism（EP）** 将不同专家分布到多卡以聚合多卡 HBM 容量与带宽。

### 5.2 本地数据方训练显存红利与 Opt-out 经济账

#### 1. 本地数据方的极低训练门槛（为什么中小机构也能参与训练？）

在 Stage 2 的本地 2-专家训练中，虽然模型前向包含 $11.22\text{B}$ 参数，但**可训练参数仅有单专家 $\text{FFN}_i + r_i$（$4.33\text{B}$）**，其余 $6.89\text{B}$ 全部冻结！在混合精度 AdamW（BF16 权重 + FP32 主权重/动量/方差 + BF16 梯度）下：

- **可训练部分（$4.33\text{B}$）**：每参数 $18\text{ Bytes}$（BF16 权重 2B + BF16 梯度 2B + FP32 master 4B + FP32 $m$ 4B + FP32 $v$ 4B + 通信缓冲区 2B）$\implies 4.33 \times 18 \approx 77.9\text{ GB}$；
- **冻结部分（$6.89\text{B}$）**：仅需 BF16 只读权重 $2\text{ Bytes/param} \implies 6.89 \times 2 \approx 13.8\text{ GB}$（无需优化器状态与参数梯度！）；
- **静态总显存仅 $\approx 91.7\text{ GB}$**——使用 ZeRO-2 / FSDP 切分到 **1 台 8×H100 节点** 即可轻松以超高吞吐完成 50B Token 的本地训练（$6 \times 11.22\text{B} \times 50\text{B}$ 中冻结层省去权重梯度 `dW` 计算，有效 FLOPs 约 $4.8 \times 11.22 \times 10^9 \times 5 \times 10^{10} \approx 2.7 \times 10^{21}\text{ FLOPs}$，在 8×H100 @ 45% MFU 下仅需 **~21 小时**！）。

#### 2. Opt-out 退训成本的量级对比

假设 News 数据提供方在模型发布后要求撤回授权：

- **传统全量中心化 MoE 重训**：需在剩余 1T 公开 + 300B 私有语料（共 $1.3\text{T}$ Tokens）上重新训练：
  $$\text{FLOPs}_{\text{retrain}} \approx 6 \times P_{\text{active}} \times D_{\text{remain}} = 6 \times 11.22 \times 10^9 \times 1.3 \times 10^{12} \approx 8.75 \times 10^{22}\text{ FLOPs}$$
  在 H100 BF16 有效算力 $396\text{ TFLOP/s}$（40% MFU）下需 **61,380 H100 GPU-小时**；按每卡每小时 3 美元估算，单次退训直接烧掉 **约 18.4 万美元** 与数周等待时间。
- **FlexOlmo 精确退出**：直接从权重字典删除 `FFN_news` 与 `W_r[:, idx_news]`，计算成本 **$0\text{ FLOPs}$**，停机时间 **$< 1\text{ ms}$**，费用 **$0\text{ 美元}$**，且如 Slide 57 实测所示，NewsG 精确回落 9.2 分而 Code（17.2→17.2）、MC9（70.8→70.2）与 Math2（48.5→50.2）几乎零损伤！

![Slide 57：News 专家 Opt-out 实测对照——零重训精确摘除新闻知识且不损伤其余领域](/assets/images/l071_s57_optout_results.png)

---

## 6. 多租户推理服务、Expert Parallelism 与动态专家热插拔工程

FlexOlmo 的模块化结构不仅革新了训练，还在现代 LLM 推理引擎（如 vLLM、SGLang、TensorRT-LLM）中解锁了前所未有的**单引擎多租户合规服务能力**。

### 6.1 请求级路由掩码（Per-Request License Masking）

假设一个企业级模型服务托管了全部 8 个 FlexOlmo 专家，但不同客户拥有的商业数据授权不同：
- **租户 A（开源免费用户）**：仅允许访问 `[Public, Code, Math]`；
- **租户 B（订阅新闻机构客户）**：允许访问 `[Public, News, Papers]`；
- **租户 C（企业私有部署）**：允许访问 `[Public, Code, Enterprise_Private]`。

由于所有租户共享 **100% 相同的 Embedding、RMSNorm、MHA 权重与 KV Cache 空间**，推理引擎可以在**同一个 Continuous Batching 批次**中混排不同租户的请求！唯一需要在 Router Kernel 中增加的逻辑，是对每个 Token 施加该请求对应的二进制授权掩码 $m_{\text{req}} \in \{0, 1\}^K$：

```python
# 伪代码：多租户 Continuous Batching 下的授权感知 Top-k 路由算子
# hidden_states: [T, h], W_r: [h, K], license_mask: [T, K] (bool, True=授权可见)
logits = hidden_states @ W_r                           # [T, K], FP32 累加保证排序稳定
masked_logits = logits.masked_fill(~license_mask, -float("inf"))
topk_vals, topk_idx = torch.topk(masked_logits, k=2, dim=-1)
topk_weights = torch.softmax(topk_vals, dim=-1)        # 仅在合法授权专家间重新归一化
# 随后送入 Grouped GEMM / Triton Fused MoE Kernel 按 topk_idx 分桶计算
```

<div class="callout" markdown="1">
<strong>工程收益：零 KV Cache 碎片化与零 MHA 重复计算</strong><br />
若采用传统“为每个客户组合单独部署一个模型副本”的策略，8 个领域专家的子集组合数高达 $2^7 = 128$ 种，彻底击穿集群显存与调度效率。而在 FlexOlmo + 请求级路由掩码架构下，所有租户在同一个推理实例中共享 `MHA` 批处理矩阵乘、PagedAttention 物理显存池以及 Prefix Caching（如 SGLang RadixAttention），仅在 MoE 层的 `Grouped GEMM` 阶段按 `topk_idx` 自动分桶路由至各自被授权的专家，实现近乎零额外开销的动态合规隔离。
</div>

### 6.2 Expert Parallelism（EP）与冷热专家 PCIe/NVLink 动态热插拔

当联盟规模继续扩大（对应 Slide 64 的开放问题：将 $K$ 从 8 扩展到 64 甚至 256 个领域/机构专家），单节点 8×H100（640 GB HBM）也无法常驻全部专家（例如 $K=128$ 个 4.33B BF16 专家需 $1.11\text{ TB}$ HBM）。此时可结合两种底层 GPU 系统机制：

1. **多卡 Expert Parallelism（EP）**：
   - 将高频热点专家（如 `Public`、`Code`、`Math`）常驻在跨卡 EP 组的高速 HBM3 中，通过 NVLink / NVSwitch 执行 `All-to-All` Token 分发与 `Grouped GEMM`（如 CUTLASS Grouped GEMM / MegaBlocks / DeepGEMM）。
   - 注意：**公开锚点专家 `FFN_pub` 在所有请求中命中率最高**，工程上应作为 **Replicated Shared Expert（每张 GPU 本地复制一份）**，避免跨卡 `All-to-All` 热点拥塞（类似 DeepSeek-V3 对共享专家的物理放置策略）。
2. **冷门专有专家的 Host-RAM 钉住内存热插拔（Pinned-Memory Expert Offloading）**：
   - 对低频访问的长尾私有专家（例如特定律所或小语种出版商专家），其 32 层 BF16 权重（$8.66\text{ GB}$，每层仅 $270.5\text{ MB}$）可常驻主机侧 Pinned DDR5 RAM（或 Grace Hopper 的 NVLink-C2C 一致性内存）。
   - 经由 **PCIe Gen5 ×16（单向有效带宽 ~50 GB/s）**，逐层流式预取单层专家权重（$270.5\text{ MB}$）仅需 **$5.4\text{ ms}$**；在 **GH200 NVLink-C2C（~450 GB/s）** 上更是低至 **$0.6\text{ ms}$**，完全可以借助 CUDA Async Stream（`cudaMemcpyAsync`）与前一层 Attention 计算完美流水线重叠！

<div class="callout" markdown="1">
<strong>系统排障陷阱：MoE 路由负载均衡在多租户场景下的新变化</strong><br />
在传统端到端 MoE 中，负载均衡假设所有请求都能平等路由到全部 $K$ 个专家；但在 FlexOlmo 的多租户生产环境中，若 90% 的流量属于免费租户（仅开启 `Public + Code`），而 10% 属于付费全量租户，静态均匀划分 EP 必然导致承载 `Public` 和 `Code` 的 GPU 算力过载、承载长尾专家的 GPU 长期空转。生产部署必须结合**动态专家副本复制（Dynamic Expert Replication）**与基于实时流量的 EP 重映射策略。
</div>

---

## 7. 深度推导与工程自测思考题

下面 3 道系统级工作例题覆盖 **路由几何稳定性、GPU 显存与带宽精确核算、以及大规模专家扩展的系统瓶颈诊断**，建议先独立演算再展开对照完整解答。

{% details 深度推导 1：若本地 2-专家训练不冻结 r_pub，直接拼接多方路由矩阵为何必然发生路由塌缩？ %}
**题目**：
假设数据方 1（Math）与数据方 2（Code）在各自本地 2-专家训练中，冻结了 `MHA` 与 `FFN_pub`，但**忘记冻结公共路由向量 $r_{\text{pub}}$**，而是允许本地 2-列路由器 $[r_{\text{pub}}^{(i)}, r_i]$ 自由通过梯度下降更新。训练收敛后，发现：
- 在 Math 数据分布上，所有隐状态满足 $x^\top r_{\text{pub}}^{(1)} \approx 2.0$，数学 Token 满足 $x^\top r_1 \approx 4.0$，通用 Token 满足 $x^\top r_1 \approx 0.5$；
- 在 Code 数据分布上，由于学习率或权重衰减差异，所有隐状态满足 $x^\top r_{\text{pub}}^{(2)} \approx -3.0$，代码 Token 满足 $x^\top r_2 \approx -1.0$，通用 Token 满足 $x^\top r_2 \approx -4.5$。

请推导：
1. 在各自的本地 2-专家验证集上，两个数据方的路由准确率是否都很好？
2. 若中心组装方直接取全局 $r_{\text{pub}} = r_{\text{pub}}^{(1)}$（或均值）并拼接成 3-专家路由矩阵 $W_r = [r_{\text{pub}}, r_1, r_2]$，在 Top-1 推理时遇到**纯代码 Token** 会路由给谁？
3. FlexOlmo 如何从代数上根治该问题？

---

**完整解答**：

1. **本地 2-专家验证表现完全正常**：
   - 对 Math 方（比较 $x^\top r_{\text{pub}}^{(1)}$ 与 $x^\top r_1$）：数学 Token 差值 $\Delta_1 = 4.0 - 2.0 = +2.0 > 0$（选 Math 专家），通用 Token 差值 $0.5 - 2.0 = -1.5 < 0$（选 Public 专家）。
   - 对 Code 方（比较 $x^\top r_{\text{pub}}^{(2)}$ 与 $x^\top r_2$）：代码 Token 差值 $\Delta_2 = (-1.0) - (-3.0) = +2.0 > 0$（选 Code 专家），通用 Token 差值 $(-4.5) - (-3.0) = -1.5 < 0$（选 Public 专家）。
   - 两方在本地完全对称且精确！

2. **直接列拼接后的灾难性路由劫持**：
   - 当输入一个**纯代码 Token** $x_{\text{code}}$ 到 3-专家路由矩阵 $W_r = [r_{\text{pub}}^{(1)}, r_1, r_2]$ 时，三个专家的绝对 Logit 分别为：
     - Public 专家：$x_{\text{code}}^\top r_{\text{pub}}^{(1)} \approx +2.0$（假设通用平移主导）；
     - Math 专家：$x_{\text{code}}^\top r_1 \approx +0.5$（虽非数学，但绝对基线高）；
     - Code 专家：$x_{\text{code}}^\top r_2 \approx -1.0$（虽相对 $r_{\text{pub}}^{(2)}$ 高了 $+2.0$，但绝对值仍是负的！）。
   - Top-1 路由结果会错误地将所有代码 Token 全部送给 **Public**（甚至 Top-2 送给 Public + Math），**Code 专家的命中率骤降至接近 0%**！根本原因在于 Softmax 的平移不变性 $\text{Softmax}(z + c\mathbf{1}) = \text{Softmax}(z)$ 使得未冻结 $r_{\text{pub}}$ 的各方产生了不可通约的偏移常数 $c_i$ 与缩放因子 $\alpha_i$。

3. **FlexOlmo 的根治机制**：
   - 将全局统一的 $r_{\text{pub}}$ 作为**不可变的公共零点与标尺**分发并冻结在所有本地训练节点中，同时结合领域原型向量初始化与范数控制。此时 $x^\top r_{\text{pub}}^{(1)} \equiv x^\top r_{\text{pub}}^{(2)} \equiv x^\top r_{\text{pub}}$，对任意输入均有：
     $$x^\top r_i - x^\top r_j = \big(x^\top r_i - x^\top r_{\text{pub}}\big) - \big(x^\top r_j - x^\top r_{\text{pub}}\big)$$
   - 两个从未见过彼此数据的专家由此在同一个全局标尺下严格可比。
{% enddetails %}

{% details 深度推导 2：单节点 8×H100 部署 16-专家 FlexOlmo 的显存、通信与解码延迟核算 %}
**题目**：
某机构使用 FlexOlmo 拼装了一个包含 **$K = 16$ 个专家**（1 个公开锚点 + 15 个行业私有专家）的模型，单专家参数与 Slide 51 相同（$L=32, h=4096, d_{\text{ff}}=11008$，共享主干 $P_{\text{shared}}=2.56\text{B}$，单专家 $P_{\text{FFN}}=4.33\text{B}$），部署在 **1 台 8×H100 80GB SXM 节点**（每卡 HBM 80 GB、HBM 带宽 $3.35\text{ TB/s}$、卡间 NVLink 双向总带宽 $900\text{ GB/s}$）上，采用 BF16 权重精度、Top-2 路由与 **Expert Parallelism（EP = 8）**，且为了消除热点将 `FFN_pub` 在每张卡各复制 1 份（其余 15 个私有专家尽量均匀分配到 8 张卡上）。

请计算：
1. 最繁忙的那张 GPU 上需要常驻多少 GB 的模型权重（含共享主干 + 复制的 `FFN_pub` + 分配的私有专家）？留给 KV Cache 与激活值的可用 HBM 空间是多少？
2. 在 Decode 阶段，假设全球并发批大小 $B = 64$，每个 Token 需激活 1 个远程私有专家，通过 NVLink `All-to-All` 发送和回收隐状态张量（BF16，$h=4096$）。单层单步的 `All-to-All` 通信数据量是多少？通信耗时大约占单层计算/访存时间的多大比例？

---

**完整解答**：

1. **单卡 HBM 权重占用与 KV Cache 空间**：
   - 每张卡复制的共享主干（`Embed/MHA/Norm/Head`）：$2.56\text{B} \times 2\text{ B} = 5.12\text{ GB}$；
   - 每张卡复制的公开锚点专家 `FFN_pub`：$4.33\text{B} \times 2\text{ B} = 8.66\text{ GB}$；
   - 剩余 15 个私有专家分摊到 8 张卡：$\lceil 15 / 8 \rceil = 2$ 个专家/卡（7 张卡各放 2 个，1 张卡放 1 个），最满的卡额外占用 $2 \times 8.66 = 17.32\text{ GB}$；
   - **单卡最高权重总占用**：
     $$M_{\text{weight, max}} = 5.12 + 8.66 + 17.32 = \mathbf{31.10\text{ GB}}$$
   - 预留约 $4\text{ GB}$ CUDA Context 与中间激活缓冲区后，每张 H100 仍剩余 **$80 - 31.10 - 4 = 44.90\text{ GB}$** 的充裕空间用于 PagedAttention KV Cache！相比将全部 16 个专家复制在单卡（需 $143.68\text{ GB}$，直接 OOM），EP=8 实现了极为优雅的显存扩展。

2. **单层 NVLink `All-to-All` 通信开销分析**：
   - 当 $B = 64$ 时，每次 Decode 步每个 Token 的隐藏状态大小为 $4096 \times 2\text{ B} = 8\text{ KiB}$；
   - 若每个 Token 平均有 1 路路由需要跨卡发送到远程 GPU（Dispatch）再传回（Combine），双向总数据量上限为：
     $$V_{\text{comm}} \le 2 \times 64 \times 8\text{ KiB} = 1024\text{ KiB} = \mathbf{1.0\text{ MiB / 层}}$$
   - 在 H100 NVLink（有效单向跨卡聚合带宽按保守值 $300\text{ GB/s}$、加上约 $5\text{ }\mu\text{s}$ 集合通信启动延迟）下，单层 `All-to-All` 耗时仅约：
     $$t_{\text{comm}} \approx 2 \times 5\text{ }\mu\text{s} + \frac{1.0\text{ MiB}}{300\text{ GB/s}} \approx 10\text{ }\mu\text{s} + 3.3\text{ }\mu\text{s} \approx \mathbf{13.3\text{ }\mu\text{s}}$$
   - 对比单层 FFN 权重访存时间：每张卡读取 `FFN_pub` + 2 个本地私有专家共 $3 \times 135.27\text{M} \times 2\text{ B} = 811.6\text{ MB}$，在 $3.35\text{ TB/s}$ 带宽下耗时约 **$242\text{ }\mu\text{s}$**。
   - **结论**：NVLink `All-to-All` 通信仅占单层 FFN 访存时间的 **~5.5%**，且可与 `FFN_pub` 本地计算并行重叠，说明在节点内 NVLink 拓扑下，FlexOlmo 扩展至 16 专家几乎没有通信墙瓶颈。
{% enddetails %}

{% details 深度推导 3：扩展到 K = 256 个细粒度机构专家时（Slide 63–64 开放问题），会产生哪些系统与算法瓶颈？如何破解？ %}
**题目**：
Slide 63–64 提出了两个极具挑战的开放问题：**结合细粒度 MoE（Fine-grained MoE）实现细粒度数据增删**，以及**将专家/数据集数量 $K$ 大规模扩展**。假设我们将 $K$ 从 8 扩展到 **$K = 256$** 个机构专家，分析其在**路由器判别力、GPU 计算效率（Arithmetic Intensity）与内存架构**三方面遇到的新瓶颈，并给出对应的系统级破解思路。

---

**完整解答**：

1. **算法瓶颈——无参数路由器的高维拥挤与 Top-$k$ 噪声**：
   - 当 $K=8$ 且领域高度正交（Math / Code / News / Reddit）时，8 个原型向量在 $h=4096$ 维空间中夹角大、分离度高；但当 $K=256$（例如 256 家不同新闻社或 256 个细分科学子领域）时，相邻领域的原型向量余弦相似度显著升高，微小噪声就会导致 Top-2 路由抖动并选错专家。
   - **破解思路**：引入**分层路由（Hierarchical / Two-Stage Routing）**——先按大类领域路由（Coarse Router），再在子领域集群内执行细粒度原型路由；同时在 Router 投影前对输入与原型做温度缩放余弦归一化（Cosine Routing with Temperature $\tau$），消除长尾领域样本量不均引起的向量范数偏差。

2. **算力利用率瓶颈——Grouped GEMM 碎片化与算术强度暴跌**：
   - 在推理 Batch Size $B = 256$、Top-2 路由下，每个专家平均只分到 $\frac{256 \times 2}{256} = 2$ 个 Token！
   - 对单个 SwiGLU 专家矩阵（$4096 \times 11008$）执行 Batch=2 的 GEMM，算术强度 $\text{AI} \approx 2\text{ FLOPs/Byte}$，远低于 H100 BF16 Tensor Core 的 Roofline 拐点（$\approx 295\text{ FLOPs/Byte}$），GPU 彻底跌入严重 Memory-Bound 区间，且 256 路小分桶会引发严重的 SM Wave Quantization 浪费。
   - **破解思路**：结合 Slide 63 的**细粒度专家切分（Fine-grained Experts）**（缩小单个专家的 $d_{\text{ff}}$ 例如降至 $1024$ 或 $2048$，使 256 个细粒度专家总权重体积大幅压缩），同时在 Serving 层推行 **Domain-Aware Request Batching（领域亲和合批）**——调度器优先将具有相同租户授权掩码或相似 Prompt 域特征的请求合并至同一个迭代步，将命中同一专家的 Token 数从 2 提升至 32–64+，显著拉高 Grouped GEMM 的 Tensor Core 利用率。

3. **显存容量瓶颈——超 TB 级专家池的分级存储**：
   - 若保持每专家 $4.33\text{B}$ 参数，256 个专家在 BF16 下高达 **$2.22\text{ TB}$**，远超单台 8×H100 节点 HBM 容量（$640\text{ GB}$）。
   - **破解思路**：
     - 架构侧采用 **细粒度小专家 + LoRA-MoE / 窄 FFN 混合专家**（例如每数据方仅需 $0.5\text{B}$ 细粒度 FFN 权重，256 专家仅占 $256\text{ GB}$ BF16 或 $64\text{ GB}$ FP4）；
     - 系统侧构建 **HBM3（高频热点专家）+ Host Pinned RAM / NVLink-C2C（中频专家）+ NVMe/GPUDirect Storage（冷门合规专家）** 三级专家缓存池，利用请求级授权掩码提前在 Prefill 开始前发起异步预取，掩盖冷专家加载延迟。
{% enddetails %}
