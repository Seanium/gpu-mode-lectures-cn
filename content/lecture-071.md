本讲为 **GPU MODE × ScaleML 系列特邀报告（Lecture 71）**，由 UC Berkeley / Allen Institute for AI（Ai2）研究者 **Sewon Min** 主讲，系统呈现其与 Weijia Shi、Akshita Bhagia、Kevin Farhat 及 Ai2 团队合作的代表性工作 **FlexOlmo: Open Language Models for Flexible Data Use**（对应上游讲义 [`upstream/lecture_071/ScaleML_FlexOlmo.pdf`](https://github.com/gpu-mode/lectures/blob/main/lecture_071/ScaleML_FlexOlmo.pdf)，共 67 页幻灯片）。

传统混合专家模型（Mixture-of-Experts, MoE）几乎完全以**训练与推理算力效率**为设计目标；本讲则提出了一种全新的系统范式：**利用 MoE 的参数稀疏与模块化结构，实现跨多方数据孤岛的分布式异步训练与灵活数据治理**。在 FlexOlmo 架构中，不同数据所有方无需向中心集群传输或共享原始语料，即可基于冻结的公开锚点骨干网络独立训练各自的领域前馈专家（FFN Expert），再通过**无参数/领域对齐路由器（Nonparametric Router）**将所有专家免重训拼装为统一的稀疏 MoE 大模型，并在数据授权到期或所有方要求退出（Opt-out）时实现零训练成本的精确参数摘除。

---

## 1. 报告导览与核心议题（Slides 1–8）

报告开篇明确指出本讲在现代 MoE 系统研究中的独特切入点：

- **标准 MoE（Standard MoEs）**：核心价值在于解耦模型总参数量与单 Token 激活计算量，主要服务于**训练吞吐与推理延迟效率**。
- **FlexOlmo 的新视角**：将 MoE 从单纯的计算效率结构扩展为**面向多方分布式数据集（Distributed Datasets Owned by Different Parties）的模块化训练与数据授权基础设施**。

整场报告围绕以下四个递进问题展开（Slides 5–8）：

1. **为什么这很重要？（Why is it important?）**——现实世界的数据授权、驻留与退出约束为何打破了传统中心化预训练假设。
2. **有哪些备选方案？（What are other alternative approaches?）**——模型合并（Model Merging）与传统 MoE 合并（MoE Merging / BTX）的架构原理与根本局限。
3. **如何用 MoE 解决无联合数据访问的难题？（How do we address the challenges using MoE?）**——FlexOlmo 的两大核心技术创新：**协同感知独立训练（Learning to Coordinate）**与**无参数路由器（Nonparametric Router）**。
4. **实验结果如何？（What results do we get?）**——在 8 领域（公开 + 模拟专有 + 真实专有）7B 规模模型上的基准评测与精确退出（Opt-out）消融实验。

---

## 2. 问题动机：标准语言模型训练假设 vs. 现实数据约束（Slides 9–13）

### 2.1 标准中心化训练的二元假设（Slide 9）

传统的开源或闭源大语言模型预训练隐含两个极强的系统前提：

1. **训练期的全局中心化数据访问（Centralized access to all data during training）**：所有训练语料必须被汇总、清洗并存储到同一个中心训练集群的高速并行文件系统中，在梯度下降的每一步由数据加载器统一混合采样。
2. **数据可用性的非黑即白二元化（Binary data access: available or unavailable）**：一份数据集要么被完全纳入训练集并永久固化在全部权重中，要么完全排除在训练之外。

### 2.2 现实数据生态的连续谱与治理约束（Slides 10–13）

在真实科研与产业环境中，绝大多数高价值数据（如新闻出版物、教科书、医学病历、金融文档、企业代码库、社区论坛）并不处于“完全公开”或“完全不可用”的极端，而是分布在连续谱的中间地带：

- **模型开发者无法直接接触原始数据（No direct access to the data）**：数据所有方愿意让数据提升模型能力，但基于商业机密、版权或隐私法规（如 GDPR、HIPAA）不能向外部模型开发者开放明文语料。
- **严格的数据驻留与不可迁移性（Strict data residency & non-transferability）**：数据必须存储在特定的物理地域或本地私有集群中，禁止跨境或跨机构传输。
- **动态生命周期约束（Other Restrictions）**：
  - **异步到达**：不同高质量数据集在不同时间点才获得授权，无法在初次预训练启动前全部集齐；
  - **授权有效期（Expiration dates）**：数据许可具有明确截止日期，到期后模型必须停止使用该数据带来的知识；
  - **随时退出权（Opt-out）**：数据所有方随时可能撤回授权，要求从已发布模型中彻底移除其数据贡献。

![Slide 13：现实世界中的数据可用性连续谱——打破中心化与二元可用假设](/assets/images/l071_s13_data_spectrum.png)

> **为何全量重训与近似遗忘（Unlearning）均不可行**：
> - **全量重训（Full Retraining）**：每次有新数据方加入或旧数据方撤回授权，都需要重新耗费 $O(N_{\text{param}} \cdot D_{\text{tokens}})$ 的算力（对万亿级 Token 预训练而言高达数万 GPU 小时），在经济与工程上完全不可扩展。
> - **事后机器遗忘（Post-hoc Unlearning）**：在稠密模型中，所有语料的梯度已经非线性纠缠地写入每一层的 MHA 与 FFN 参数；基于梯度上升或局部微调的近似遗忘既无法在数学上证明原始数据影响已被清零（易受权重恢复或提取攻击），又容易损伤无关领域的能力。

---

## 3. FlexOlmo 架构全景：模块化分布式训练（Slides 14–19）

为解决上述矛盾，FlexOlmo 提出了一种**模块化、分布式、零数据共享（Modular, Distributed Training）**的开源大语言模型构建范式：

1. **公开锚点预训练**：首先在完全公开的语料（如 Common Crawl）上预训练一个基础稠密模型（Public Anchor Model）。
2. **多方本地异步专家训练**：将公开模型分发给各个独立的数据所有方（如新闻机构、教育/教科书出版商、社区平台等）。每一方仅在**本地自有集群**上使用自己的私有数据独立训练对应的专家模块，全程不向任何外部节点传输原始数据，数据方之间也完全隔离、互不可见。
3. **事后拼装为统一 MoE 模型（Combined Model）**：各数据所有方仅交付训练完成的领域专家权重（及轻量路由向量），中心组装方无需触碰任何私有数据即可将其拼装为一个多专家稀疏 MoE 模型。

![Slide 19：FlexOlmo 模块化分布式训练全景——数据贡献与原始数据共享解耦，并支持免重训动态增删](/assets/images/l071_s19_flexolmo_overview.png)

这一范式赋予开放语言模型两大核心工程特性（Slides 18–19）：

- **无需数据共享即可实现数据贡献（Enables data contribution without data sharing）**：数据始终停留在所有方受控边界内，仅输出隔离的参数模块。
- **无需二次训练即可轻松增删数据（Supports easy data addition/removal with no further training）**：新增数据方只需挂载新专家模块；任何数据方要求退出（Opt-out）时，只需物理删除其专家权重即可瞬间完成 100% 精确移除。

---

## 4. 既有备选方案剖析：模型合并 vs. 传统 MoE 合并（Slides 20–35）

在深入 FlexOlmo 的核心机制之前，报告系统对比了两类直观的既有技术路线，并精准定位了它们在“无联合数据访问”约束下的失效机理。

### 4.1 方案一：模型合并（Option 1: Model Merging，Slides 20–24）

从公开预训练模型出发，各数据所有方各自在其私有数据集上进行全参数继续预训练（Continual Pre-training），得到 $N$ 个结构相同的稠密模型检查点（每个检查点均独立更新了全部 `Norm`、`MHA` 与 `FFN` 权重）。随后存在两种经典的合并策略：

1. **Model Soup（权重空间平均）**：对 $N$ 个独立训练的稠密模型参数直接做线性加权平均：
   $$\theta_{\text{soup}} = \sum_{i=0}^{N-1} \alpha_i \theta_i, \qquad \sum_{i=0}^{N-1} \alpha_i = 1$$
   合并后仍为单个稠密模型，推理计算开销不变。
2. **Ensembling（推理期集成）**：保留全部 $N$ 个完整模型，在推理时并行前向传播并在词表概率分布或 Logits 层面融合输出。这虽避免了权重冲突，但将推理计算量与显存带宽需求放大了 $N$ 倍，在生产部署中成本高昂。

![Slide 24：方案一（Model Merging）示意图——Model Soup 与 Ensembling 在不相交数据集上面临严峻挑战](/assets/images/l071_s24_model_merging.png)

**核心局限（Slide 24）**：模型合并虽然是提升同分布微调模型性能的常规手段，但**合并在不相交、分布差异显著的数据集（Disjoint Datasets，如代码、数学、新闻、社交文本）上训练的模型极其困难**。各稠密模型在不同领域梯度驱动下产生的特征空间偏移与神经元功能分化，会导致参数直接平均时出现严重的性能塌缩与破坏性干涉。

### 4.2 方案二：MoE 合并与标准 MoE 结构回顾（Option 2: MoE Merging，Slides 25–35）

为避免将不同领域的 FFN 知识强行压缩进同一组稠密权重中，第二条路线是将其合并为一个**混合专家模型（MoE）**。

#### 标准 MoE 架构回顾（Slides 26–30）

在标准 $L$ 层 Decoder-only Transformer 中，每一层包含 `Norm → MHA → Norm → FFN`（残差连接在示意图中省略）。MoE 将单层中的单个 `FFN` 替换为 $N$ 个并行的前馈网络专家 $E_1, E_2, \dots, E_N$ 以及一个**路由器（Router）**：

- 设单 Token 经过注意力子层与归一化后的隐藏状态输入为 $x \in \mathbb{R}^{1 \times h}$（其中 $h$ 为隐藏维度）。
- 路由器本质上是一个形状为 $h \times N$ 的线性投影矩阵 $W_r \in \mathbb{R}^{h \times N}$。前向计算一次向量-矩阵乘法，输出每个专家的路由得分（Logits）：
  $$z = x W_r \in \mathbb{R}^{1 \times N}$$
- 随后按 Top-$k$ 路由策略选取分数最高的 $k$ 个专家并经 Softmax 归一化得到门控权重 $g_i(x)$，该层 MoE 输出为：
  $$y = \sum_{i \in \text{Top-}k(z)} g_i(x) \, E_i(x)$$

![Slide 30：标准 MoE 层结构与 Router 矩阵乘法维度示意（$1 \times h$ 乘以 $h \times N$ 得 $1 \times N$ 路由分数）](/assets/images/l071_s30_moe_router.png)

#### 既有 MoE 合并（如 Branch-Train-MiX / BTX）的致命瓶颈（Slides 31–35）

现有 MoE 合并方法（如 BTX）的做法是：

1. 将各独立领域稠密模型的非 FFN 参数（`Norm`、`MHA`）通过权重平均合并为共享主干；
2. 将各模型的 `FFN` 权重原样并排堆叠为 MoE 层的 $N$ 个专家 $E_1, \dots, E_N$；
3. 在专家层下方插入一个随机初始化的 `Router`。

从网络拓扑上看，合并后的模型与标准 MoE 完全一致（Slide 33）。然而，**这类方法在合并后必须访问全部领域数据集进行联合继续训练（Requires training on all datasets after merging，Slide 34）**，原因在于：

1. 随机初始化的 Router 必须同时见到所有领域的语料才能学会正确分发 Token；
2. 独立训练的各个模型其 `MHA` 与 `Norm` 已经发生漂移，直接平均后的主干表示空间与各专家 `FFN` 的输入分布不再对齐，必须依靠全量联合训练重新校准。

![Slide 35：方案二（MoE Merging）的核心瓶颈与本讲的中心研究问题](/assets/images/l071_s35_moe_merging_problem.png)

由此引出 FlexOlmo 整篇工作的核心研究问题（Slide 35）：

> **Research Q: How do we leverage MoE but remove the needs for joint data access?**
> （如何既充分利用 MoE 的模块化与高容量优势，又彻底消除合并后对联合数据访问的需求？）

---

## 5. FlexOlmo 核心技术方案（Slides 36–46）

要实现“无联合数据访问、免事后重训的 MoE 拼装”，必须同时解决两个耦合难题：**（1）专家表示空间与协作行为的对齐**；**（2）全局 $N$ 专家路由矩阵的无联合训练构造**。FlexOlmo 分别提出了两项结构化方案。

### 5.1 方案一：协同感知独立训练（Solution 1: Learning to Coordinate，Slides 36–39）

传统方案之所以在拼装后失效，是因为每个数据所有方是在**单专家稠密模式**下微调全部参数：一方面，不同所有方把 `Norm` 和 `MHA` 往不同方向拉偏；另一方面，每个私有 FFN 被迫独立承担全部通用语言建模任务，从未学过“与公开专家分工协作”。

FlexOlmo 的 **MoE-aware Independent Training（MoE 感知独立训练）** 彻底重构了数据所有方的本地训练方式（Slides 36–38）：

1. **共享并完全冻结公开骨干与公开专家**：以在公开语料（Common Crawl）上预训练好的稠密锚点模型 $M_{\text{pub}}$ 为起点，将所有层的 `Norm`、`MHA` 以及公开前馈网络 `FFN_pub` **全部冻结（Frozen）**。
2. **本地构建 2-专家 MoE（2-Expert MoE）**：数据所有方 $i$ 在本地私有数据集 $D_i$ 上，将每一层扩展为一个仅包含 **2 个专家** 的稀疏 MoE 层：
   - **专家 0**：冻结的公开锚点专家 $\text{FFN}_{\text{pub}}$；
   - **专家 1**：可训练的领域专用专家 $\text{FFN}_i$（仅在本地私有数据 $D_i$ 上更新）；
   - **2-路路由器**：在每一层引入路由机制协调 $\text{FFN}_{\text{pub}}$ 与 $\text{FFN}_i$ 之间的 Token 分配与输出加权。

这一设计带来两项关键的系统级不变量：

- **隐藏状态空间严格一致（Invariant Residual Stream）**：由于所有数据所有方共享完全相同且被冻结的 `Norm`、`MHA` 与嵌入层，无论后续拼装哪一组专家，输入到每一层 MoE 路由器的隐状态流形完全对齐，彻底消除了“平均 MHA 导致表示错位”的问题。
- **学会分工协同（Learning to Coordinate）**：在本地训练中，$\text{FFN}_i$ 始终与冻结的 $\text{FFN}_{\text{pub}}$ 并存；梯度会自动驱动 $\text{FFN}_i$ 专注于处理私有领域 $D_i$ 的增量知识与专用模式，而将通用语法与常识保留给 $\text{FFN}_{\text{pub}}$。

然而，仅有 Solution 1 仍遗留最后一个缺口（Slide 39）：当我们将所有方训练好的 $N$ 个专家 $\text{FFN}_{\text{pub}}, \text{FFN}_1, \dots, \text{FFN}_{N-1}$ 拼装到一个统一的 $N$-专家 MoE 层时，**形状为 $h \times N$ 的全局路由器矩阵 $W_r$ 该如何获得？** 各数据所有方本地只训练了 2 列路由参数，从未见过其他数据方的语料。

### 5.2 方案二：无参数 / 领域对齐路由器（Solution 2: Nonparametric Router，Slides 40–41）

FlexOlmo 提出了一个简洁而极具几何洞察力的解法（Slides 40–41）：

1. **路由矩阵的列向量分解**：将形状为 $h \times N$ 的路由器矩阵 $W_r$ 显式视为 **$N$ 个独立的 $h$ 维列向量**的拼接：
   $$W_r = \big[\, r_{\text{pub}} \;\big|\; r_1 \;\big|\; r_2 \;\big|\; \dots \;\big|\; r_{N-1} \,\big] \in \mathbb{R}^{h \times N}, \qquad r_i \in \mathbb{R}^h$$
   对于每个输入隐藏状态 $x \in \mathbb{R}^h$，路由得分的第 $i$ 个分量即内积 $z_i = x^\top r_i$，本质上是当前 Token 表示与第 $i$ 个专家领域原型向量 $r_i$ 的相似度度量。
2. **锚定共享参考向量 $r_{\text{pub}}$ 与独立路由向量构造**：
   - 基于公开语料与冻结主干，预先计算/锚定公开专家对应的路由器列向量 $r_{\text{pub}} \in \mathbb{R}^h$（可采用基于公开数据隐藏表示的领域嵌入原型 / 无参数初始化并在专家训练期间固定为公共坐标基准）。
   - 在数据所有方 $i$ 进行本地 2-专家 MoE 训练时，其 2-列路由器固定左侧为全局统一的 $r_{\text{pub}}$，右侧为该领域专属路由向量 $r_i$（用私有数据 $D_i$ 的领域嵌入向量初始化并在固定 $r_{\text{pub}}$ 的约束下配合负载均衡损失进行协同校准）：
     $$W_r^{(i)} = \big[\, r_{\text{pub}} \;\big|\; r_i \,\big] \in \mathbb{R}^{h \times 2}$$
   - 因为所有数据所有方都以**同一个冻结的 $r_{\text{pub}}$** 和**同一个冻结的隐藏表示空间 $x$** 作为共同参考系，不同数据所有方各自产生的路由向量 $r_1, r_2, \dots, r_{N-1}$ 在尺度和方向上天然对齐到同一套坐标系下！
3. **零联合训练的直接拼接（Concatenation Assembly）**：合并阶段无需任何额外数据或梯度更新，直接将各方的专家权重与路由列向量按列拼接，即得完整的 $N$-专家 MoE 层：
   $$\text{Experts} = \big[\text{FFN}_{\text{pub}}, \text{FFN}_1, \dots, \text{FFN}_{N-1}\big], \qquad W_r = \big[r_{\text{pub}}, r_1, \dots, r_{N-1}\big]$$

![Slide 41：方案二（Nonparametric Router）示意——将 $h \times N$ 路由矩阵分解为以 $r_{\text{pub}}$ 为公共基准的独立列向量 $r_1, r_2, r_3$，拼装时直接拼接](/assets/images/l071_s41_nonparametric_router.png)

### 5.3 路由协调、负载均衡与隐私移除保证（Slides 42–46）

将 Solution 1 与 Solution 2 结合，FlexOlmo 的完整生命周期（构造 → 拼装 → 退出）如 Slides 42–46 所示：

1. **阶段 1（Public Pre-training，Slide 42）**：在公开数据上预训练稠密模型 $M_{\text{pub}}$（包含 `Norm`、`MHA`、`FFN_pub`）。
2. **阶段 2（Independent 2-Expert Training，Slide 43）**：将 $M_{\text{pub}}$ 与锚点路由向量 $r_{\text{pub}}$ 分发给各数据所有方。所有方 $i \in \{1, \dots, N-1\}$ 在本地隔离环境中冻结公共主干与 $\text{FFN}_{\text{pub}}$，基于私有数据 $D_i$ 独立训练 $(\text{FFN}_i, r_i)$。训练过程中引入 MoE 路由负载均衡辅助损失（Load Balancing Loss）与 Top-$k$ 路由机制，防止路由器塌缩至单一专家。
3. **阶段 3（Zero-Training Assembly，Slide 44）**：任意选取需要启用的专家子集（例如构建 Flex-Public、Flex-Code、Flex-Math、Flex-Private 或全量 8-专家模型），将对应的 $\text{FFN}_i$ 与路由列向量 $r_i$ 直接挂载至共享主干，推理时按 Top-$k$（如 $k=2$）动态路由。

![Slide 44：FlexOlmo 完整拼装流程——多方独立 2-专家训练直接组装为统一 $N$-专家 MoE 模型](/assets/images/l071_s44_flexolmo_assembly.png)

4. **阶段 4（Free & Exact Opt-Out，Slides 45–46）**：当某数据所有方（例如新闻数据提供方）提出“我希望退出（I want to opt out）”时，系统只需从部署权重中**直接移除 $\text{FFN}_1$ 与路由列向量 $r_1$**，保留其余专家 $[\text{FFN}_{\text{pub}}, \text{FFN}_2, \text{FFN}_3]$ 及对应路由列 $[r_{\text{pub}}, r_2, r_3]$。

![Slide 46：FlexOlmo 零成本精确退出（Opt-out）——直接摘除退出方的 FFN 与路由列向量，无需任何重训](/assets/images/l071_s46_flexolmo_optout.png)

> **隐私保护与抗提取攻击的结构性保证（Privacy & Extraction Resistance）**：
> 由于共享主干（嵌入层、`Norm`、`MHA`、`FFN_pub`、$r_{\text{pub}}$）以及其他数据方的专家参数在训练全过程中**从未接收过来自数据方 $i$ 的任何梯度更新**，数据方 $i$ 的全部信息被严格物理隔离在 $(\text{FFN}_i, r_i)$ 之内：
> - **退出后的零残留（Exact Unlearning）**：删除 $(\text{FFN}_i, r_i)$ 后，剩余模型与“从未在 $D_i$ 上训练过”在比特级完全等价，针对 $D_i$ 的成员推理攻击（MIA）或逐字记忆提取（Verbatim Extraction）成功率将严格回落至纯公开基线水平。
> - **跨租户数据隔离**：在服务部署阶段，可通过按请求屏蔽路由掩码控制哪些专家对特定用户可见，阻止未授权用户触发敏感私有专家。

---

## 6. 实验配置与评测基准（Slides 47–57）

### 6.1 数据集划分：公开 + 模拟专有 + 真实专有（Slides 47–50）

为贴近真实世界多方数据孤岛场景，FlexOlmo 构建了包含 **1 个公开基础域 + 7 个孤岛专用域（共 8 个专家）** 的大规模实验体系：

| 类别 | 领域（Domain） | 角色定位与说明 |
| --- | --- | --- |
| **公开基础数据（Public Data）** | **Common Crawl** | 预训练公共锚点模型 $M_{\text{pub}}$ 与公共专家 $\text{FFN}_{\text{pub}}$ |
| **模拟专有数据（Simulated Proprietary Data）** | **Math**（数学）、**Code**（代码）、**Creative writings**（创意写作）、**Papers**（学术论文） | 模拟现实中高度专业化的垂直领域语料，验证跨专业领域能力融合 |
| **真实专有数据（Actual Proprietary Data）** | **News**（新闻，如 NYT 类语料）、**Reddit**（社交论坛）、**Educational Text**（教科书/教育文本） | 现实中目前无法公开获取的受限/专有数据类别，验证真实授权与退出场景 |

![Slide 50：FlexOlmo 实验数据体系（1/2）——Common Crawl 公开语料 + 4 个模拟专有域 + 3 个真实专有域](/assets/images/l071_s50_exp_domains.png)

### 6.2 模型规格与训练超参数（Slide 51）

报告给出了 7B 基础规模下的完整训练配方（Slide 51）：

| 配置项 | 参数值 | 说明 |
| --- | --- | --- |
| 基础模型参数量 | **7B parameters** | 公开锚点稠密模型规模（拼装后为 8×7B 级稀疏 MoE） |
| 隐藏维度（Hidden dimension, $h$） | **4096** | Transformer 残差流维度 |
| 注意力头数（Attention heads） | **32** | 单头维度 $d_{\text{head}} = 128$ |
| 全局批大小（Batch size） | **1024** | 单步总 Token 数 $1024 \times 4096 \approx 4.19\text{M}$ |
| 序列长度（Sequence length） | **4096** | 标准长上下文预训练窗口 |
| 峰值学习率（Peak learning rate） | **$9 \times 10^{-4}$** | 配合 2000 步线性预热（LR warmup 2000 steps） |
| 学习率调度（LR schedule） | **Cosine decay** | 按 5T Token 规划余弦衰减，在 **1T** 处截断后退火（注：原 Slide 51 文本印为 `truncated at 1B`，结合右侧主干预训练量实指 `1T`） |
| 共享公开数据预训练量 | **1T tokens** | 在 Common Crawl 上训练公开锚点模型 $M_{\text{pub}}$ |
| 单孤岛数据继续预训练量 | **50B tokens / 专家** | 各数据所有方在本地私有域上独立异步训练各自专家 |

### 6.3 主基准测试结果（Slides 52–56）

评测覆盖跨通用推理、专业知识、数学、代码与多领域理解在内的 **30+ 项下游任务套件**，幻灯片以代表性核心指标 **MMLU Pro**、**AGI Eval**、**Math2** 以及综合平均分 **Avg** 逐层展示了五组模型的性能对比（Slides 52–56）：

1. **Public Model（公开模型基线，Slide 52）**：仅在 1T Common Crawl 上训练，在通用任务上有基础表现，但在专业推理（尤其是 Math2）上显著偏弱。
2. **Specialized Experts（单领域继续预训练专家，Slide 53）**：在各自私有域（Textbook / Math / Code）上继续预训练 50B Token 后，**域内任务大幅提升，但域外任务严重退化（Continual training helps in-domain tasks but hurts out-of-domain）**——例如 Math 专家使 Math2 飙升至 ~50.6，但 MMLU Pro 跌落；Code 专家则导致 MMLU Pro 与 AGI Eval 出现剧烈的灾难性遗忘。
3. **Prior Model Merging Methods（既有模型合并基线，Slide 54）**：包括 **Model Soup**（权重平均）、**BTM（Branch-Train-Merge）** 与 **BTX（Branch-Train-MiX，无联合数据微调）**。模型合并能够缓解域外遗忘并带来整体提升（其中 BTM 表现最具竞争力），但**在强专业化推理任务（如 Math2）上发生明显的能力稀释**，远低于专用 Math 专家。
4. **FlexOlmo（本文方法，Slide 55）**：在**零数据共享、零合并后重训**的条件下，不仅在 MMLU Pro、AGI Eval 上全面超越所有合并基线，还在 Math2 上**完整保留甚至略超专用 Math 专家的峰值性能**，综合平均分相对公开基线模型取得了 **41% 的相对性能提升（41% relative gain over previous public model）**！
5. **Unrestricted MoE（全量无限制联合训练 MoE 上界，Slide 56）**：假设打破一切数据隐私与驻留壁垒、将全部 8 份数据集中在一个集群联合训练 MoE 的理论上限。对比显示，**FlexOlmo 保留了完全无限制中心化联合训练高达 90% 的收益（retains 90% of the benefits of fully unrestricted training）**！

![Slide 56：FlexOlmo 主基准评测柱状图（Public Model、单域专家、Model Soup/BTM/BTX、FlexOlmo 与 Unrestricted MoE 全面对比）](/assets/images/l071_s56_main_results.png)

下表整理了 Slide 56 柱状图中各类模型在核心基准上的对照表现（数值读取自 Slide 56 纵轴刻度 $[5, 55]$，结合 Slide 55–56 结论汇总）：

| 模型类别 | 具体方法 | MMLU Pro | AGI Eval | Math2 | 综合均分 (Avg) | 关键特性与局限 |
| --- | --- | :---: | :---: | :---: | :---: | --- |
| **公开基线** | Public Model (1T CC) | ~27.1 | ~39.0 | ~8.0 | ~37.0 | 仅用公开数据，缺乏专有/垂域能力 |
| **单域专用专家** | Textbook Expert | ~26.8 | ~39.6 | ~13.0 | ~37.3 | 域内微升，通用略有波动 |
| **单域专用专家** | Math Expert | ~24.0 | ~40.6 | ~50.6 | ~42.5 | Math2 暴涨，但 MMLU Pro 明显下降 |
| **单域专用专家** | Code Expert | ~14.6 | ~29.0 | ~6.0 | ~27.5 | 严重域外灾难性遗忘 |
| **既有合并基线** | Model Soup | ~28.4 | ~41.4 | ~17.4 | ~39.6 | 权重平均稀释了数学等强专长能力 |
| **既有合并基线** | BTM (Branch-Train-Merge) | ~29.0 | ~43.6 | ~21.1 | ~43.3 | 既有基线中最强，但仍损失大量 Math2 收益 |
| **既有合并基线** | BTX (无联合微调) | ~28.5 | ~43.2 | ~16.8 | ~40.1 | 未经全量数据重新校准路由，性能受限 |
| **本文方法** | **FlexOlmo (Ours)** | **~30.8** | **~45.8** | **~50.7** | **~47.8** | **零数据共享、免重训拼装；相对 Public 提升 +41%，保留 90% 无限制训练收益** |
| **中心化上界** | Unrestricted MoE (Oracle) | ~32.6 | ~48.2 | ~53.5 | ~51.6 | 需打破隐私壁垒集中访问全部数据，不支持免费退出 |

### 6.4 精确退出实验（Opt-out Experiments，Slide 57）

为了验证 FlexOlmo 在真实数据合规退出场景下的表现，实验从完整的 **8-专家 FlexOlmo 模型** 中直接移除在新闻数据上训练的 **News Expert**（即物理删除其 FFN 参数与路由列向量，**零微调、零重训**），并在新闻域评测（NewsG）及三个非新闻基准（MC9、Code、Math2）上测量性能变化：

![Slide 57：Opt-out 实验结果——从 8-专家模型中直接移除 News 专家对各基准任务的精确影响](/assets/images/l071_s57_optout_results.png)

| 评测基准 | 任务类别 | Full 8-Expert Model (%) | Opt-out News Expert (%) | 变化量 ($\Delta$) | 工程结论 |
| --- | --- | :---: | :---: | :---: | --- |
| **NewsG** | 新闻专有域评测 | **80.7** | **71.5** | **-9.2** | 证实 News 专家确实承载了新闻专有知识，移除后立即精确回落 |
| **MC9** | 9 项通用多选基准 | **70.8** | **70.2** | **-0.6** | 通用语言理解几乎不受影响 |
| **Code** | 代码生成与理解 | **17.2** | **17.2** | **0.0** | 完全零退化 |
| **Math2** | 数学推理基准 | **48.5** | **50.2** | **+1.7** | 零退化（甚至因路由竞争减少而略有上升） |

> **核心结论（Slide 57）**：移除单个退出方的专家对其他所有领域专家的影响微乎其微（*Opting out has minimal impact to other experts*），真正实现了兼顾法律合规与系统可用性的“零成本、可验证精确退出”。

---

## 7. 全讲总结与开放研究问题（Slides 58–67）

### 7.1 核心结论总结（Slides 58–61）

- **范式跃迁**：标准 MoE 主要服务于训练与推理效率；FlexOlmo 证明 **MoE 架构能够赋能跨多方分布式孤岛数据集的协同训练**——不同专家由各自数据所有方独立训练，再无缝拼装为统一大模型。
- **两大核心支柱**：**MoE 感知独立训练（MoE-aware Independent Training / Learning to Coordinate）** + **无参数/领域对齐路由器（Nonparametric Router）**。
- **四项核心收益**：
  1. 显著超越仅依赖公开数据的模型（相对提升 **+41%**）；
  2. 逼近打破隐私壁垒的全量中心化联合训练上界（保留约 **90%** 收益）；
  3. 显著提升训练效率（各专家仅需 50B Token 异步独立训练，避免跨集群同步与重复全量重训）；
  4. 为数据所有方提供零训练成本、数学意义上精确的**免费退出（Free Opting-out）**机制。

### 7.2 面向未来的四大开放问题（Open Problems，Slides 62–66）

报告最后指出了 FlexOlmo 开辟的四条极具价值的前沿系统与算法研究方向：

1. **结合细粒度 MoE 实现细粒度数据增删（Fine-grained MoE for fine-grained data addition）**：能否利用类似 DeepSeekMoE / OLMoE 的细粒度多专家结构，将模块粒度从“大领域（如整个新闻或代码域）”细化到更小的数据提供方甚至子数据集级别？
2. **专家与数据集数量的规模扩展（Scaling # of experts / datasets）**：当独立接入的数据所有方数量 $N$ 从 $8$ 扩展到 $64$、$256$ 乃至上千个时，路由器的判别精度、Top-$k$ 竞争以及推理显存占用将面临何种缩放瓶颈？
3. **面向终身/持续学习（Continual Learning）**：能否将这种“冻结公共主干 + 按需挂载独立专家”的架构与训练协议推广到持续学习场景，使模型随时间不断吸收新知识而彻底免于灾难性遗忘？
4. **更优的无参数路由器训练方法（How to better train a nonparametric router?）**：如何进一步优化无参数/原型路由器的嵌入表示、温度校准与域间区分度，以抹平与全量无限制联合训练之间剩余的 ~10% 性能差距？
