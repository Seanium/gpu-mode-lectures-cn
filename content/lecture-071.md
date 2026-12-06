本讲为 **GPU MODE × ScaleML** 系列报告（Lecture 71），由 UC Berkeley / BAIR / Allen Institute for AI（Ai2）研究者 **Sewon Min** 主讲，围绕其与 Weijia Shi、Akshita Bhagia、Kevin Farhat 及 Ai2 团队合作的工作 **FlexOlmo: Open Language Models for Flexible Data Use**，系统阐述如何利用混合专家模型（Mixture-of-Experts, MoE）的模块化稀疏架构，在无需共享原始语料的前提下实现跨多方数据孤岛的分布式独立训练、免重训拼装，以及面向合规需求的零成本精确退出（Opt-out）。

---

## 一、报告主题与大纲导览（Slides 01–08）

### Slide 01 · 标题页：FlexOlmo——面向灵活数据使用的开放语言模型

![Slide 01：FlexOlmo 报告封面与作者团队](/assets/slides/lecture-071/slide-01.jpg)

**FlexOlmo：面向灵活数据使用的开放语言模型**（FlexOlmo: Open Language Models for Flexible Data Use）

- **主讲人**：Sewon Min（个人主页：[sewonmin.com](https://sewonmin.com)）
- **所属机构**：加州大学伯克利分校（University of California, Berkeley）、伯克利人工智能实验室（BAIR）与艾伦人工智能研究所（Ai2）
- **合作团队**（Presenting work with）：Weijia Shi、Akshita Bhagia、Kevin Farhat 及 Ai2 的其他合作者（幻灯片右侧附三位主要合作者照片）。

---

### Slide 02 · 本讲内容（起始页）

![Slide 02：本讲内容起始页](/assets/slides/lecture-071/slide-02.jpg)

**本讲涵盖的内容**（What This Talk Covers）

本页为报告导览动画的起始标题页，引出后续关于混合专家模型（MoE）新范式的核心论点与提纲。

---

### Slide 03 · 本讲内容：标准 MoE 的核心定位

![Slide 03：标准 MoE 的核心定位](/assets/slides/lecture-071/slide-03.jpg)

**本讲涵盖的内容**（What This Talk Covers）

- **标准 MoE**：主要用于提升训练与推理效率（Standard MoEs: mainly for training & inference efficiency）。

传统稀疏混合专家模型通过为每个 token 仅激活一小部分专家参数，实现总参数容量与单步浮点计算量（FLOPs）的解耦，其核心工程目标几乎完全聚焦于算力吞吐与推理延迟。

---

### Slide 04 · 本讲内容：用 MoE 赋能多方分布式数据训练

![Slide 04：用 MoE 赋能多方分布式数据集训练](/assets/slides/lecture-071/slide-04.jpg)

**本讲涵盖的内容**（What This Talk Covers）

- 标准 MoE：主要用于提升训练与推理效率。
- 在本场报告中，我们将展示如何利用 MoE 来支持**在不同参与方各自拥有的分布式数据集上进行训练**（In this talk, we'll show you we can use MoE to enable **training on distributed datasets owned by different parties**）。

本步点明全篇的核心视角转换：将 MoE 从单纯的计算效率结构，重构为跨数据所有权边界的模块化协同训练基础设施。

---

### Slide 05 · 本讲内容：核心问题一——为何重要

![Slide 05：导览要点一——为何重要](/assets/slides/lecture-071/slide-05.jpg)

**本讲涵盖的内容**（What This Talk Covers）

- 标准 MoE：主要用于提升训练与推理效率。
- 在本场报告中，我们将展示如何利用 MoE 来支持**在不同参与方各自拥有的分布式数据集上进行训练**。
  - **为什么这很重要？**（Why is important?）

---

### Slide 06 · 本讲内容：核心问题二——备选方案

![Slide 06：导览要点二——其他备选方案](/assets/slides/lecture-071/slide-06.jpg)

**本讲涵盖的内容**（What This Talk Covers）

- 标准 MoE：主要用于提升训练与推理效率。
- 在本场报告中，我们将展示如何利用 MoE 来支持**在不同参与方各自拥有的分布式数据集上进行训练**。
  - 为什么这很重要？
  - **有哪些其他备选方案？**（What are other alternative approaches?）

---

### Slide 07 · 本讲内容：核心问题三——如何用 MoE 解决挑战

![Slide 07：导览要点三——如何借助 MoE 应对挑战](/assets/slides/lecture-071/slide-07.jpg)

**本讲涵盖的内容**（What This Talk Covers）

- 标准 MoE：主要用于提升训练与推理效率。
- 在本场报告中，我们将展示如何利用 MoE 来支持**在不同参与方各自拥有的分布式数据集上进行训练**。
  - 为什么这很重要？
  - 有哪些其他备选方案？
  - **我们如何借助 MoE 应对这些挑战？**（How do we address the challenges using MoE?）

---

### Slide 08 · 本讲内容：核心问题四——实验结果

![Slide 08：导览要点四——实验结果完整大纲](/assets/slides/lecture-071/slide-08.jpg)

**本讲涵盖的内容**（What This Talk Covers）

- 标准 MoE：主要用于提升训练与推理效率。
- 在本场报告中，我们将展示如何利用 MoE 来支持**在不同参与方各自拥有的分布式数据集上进行训练**。
  - 为什么这很重要？
  - 有哪些其他备选方案？
  - 我们如何借助 MoE 应对这些挑战？
  - **我们取得了怎样的实验结果？**（What results do we get?）

至此，报告的完整四段式逻辑主线全部展开：现实动机 → 既有路线瓶颈 → FlexOlmo 架构解法 → 大规模实证评估与退出验证。

---

## 二、问题动机：标准训练假设与现实数据约束（Slides 09–13）

### Slide 09 · 标准语言模型训练的两大隐含假设

![Slide 09：标准语言模型训练的两大假设](/assets/slides/lecture-071/slide-09.jpg)

**标准语言模型训练**（Standard LM Training）

页面上方并列展示了传统预训练范式的两项基础假设（灰底卡片）：

1. **训练期间对全部数据的中心化访问**（Centralized access to all data during training）：所有语料必须汇集到同一中心集群并在训练过程中统一读取采样。
2. **数据访问权是二元化的：要么完全可用，要么完全不可用**（Data access is binary: available or unavailable）：一份数据集只能整体纳入训练集并永久融合进模型权重，或者彻底排除在外。

---

### Slide 10 · 现实情况：打破“中心化”与“二元可用”假设

![Slide 10：现实中的数据可用性连续谱](/assets/slides/lecture-071/slide-10.jpg)

**现实情况**（In Reality）

- 对上一页的两项标准假设分别打上红色质疑与否定标记：
  - 左侧灰框标注红色问号 `?`：**训练期间对全部数据的中心化访问**（Centralized access to all data during training）——现实中往往难以成立。
  - 右侧灰框打上红色叉号 `×`：**数据访问权是二元化的：可用或不可用**（Data access is binary: available or unavailable）——在现实世界中并不成立。
- **图示说明**：页面中央出现一条从蓝色渐变到淡黄色的水平连续谱，左端标注 **可用**（Available），右端标注 **不可用**（Unavailable），表明真实世界的数据权限分布在这两个极端之间的广阔中间地带。

---

### Slide 11 · 现实约束一：模型开发者无法直接访问原始数据

![Slide 11：现实约束一——模型开发者无法直接访问数据](/assets/slides/lecture-071/slide-11.jpg)

**现实情况**（In Reality）

- 顶部保留对中心化访问的 `?` 与对二元可用假设的 `×`。
- 在“可用（Available）— 不可用（Unavailable）”连续谱偏右侧（更靠近“不可用”一侧）新增箭头与黄色高亮注释框：
  - **模型开发者无法直接访问原始数据**（Model developers cannot have direct access to the data）。

典型场景包括受版权、商业机密或医疗/金融隐私法规约束的数据集：数据所有方可能愿意贡献数据所蕴含的知识以增强模型，但禁止将明文语料直接暴露给外部模型研发者。

---

### Slide 12 · 现实约束二：数据驻留于特定位置且不可迁移

![Slide 12：现实约束二——数据必须驻留特定位置且不可迁移](/assets/slides/lecture-071/slide-12.jpg)

**现实情况**（In Reality）

- 顶部保留对中心化访问的 `?` 与对二元可用假设的 `×`。
- 在连续谱偏左侧新增第二个黄色高亮注释框，与右侧约束并列呈现：
  - **数据必须存储在非常特定的位置且不可迁移**（Data should be stored in a very specific location and can't be transferred）——对应数据主权、本地化合规与私有基础设施驻留要求。
  - **模型开发者无法直接访问原始数据**（Model developers cannot have direct access to the data）。

---

### Slide 13 · 现实约束三：时序可用性、有效期与随时退出要求

![Slide 13：现实约束三——动态生命周期与退出要求](/assets/slides/lecture-071/slide-13.jpg)

**现实情况**（In Reality）

- 顶部保留两项被打破的传统假设：
  - `?` 训练期间对全部数据的中心化访问（Centralized access to all data during training）
  - `×` 数据访问权是二元化的：可用或不可用（Data access is binary: available or unavailable）
- 连续谱下方展示两项空间与访问权限约束：
  - 偏左节点：**数据必须存储在非常特定的位置且不可迁移**（Data should be stored in a very specific location and can't be transferred）。
  - 偏右节点：**模型开发者无法直接访问原始数据**（Model developers cannot have direct access to the data）。
- 页面底部新增时间与治理维度的动态约束：
  - **其他限制条件**（Other Restrictions）：**数据可能在不同时间点才变为可用，可能带有授权过期时间，或者数据所有方可能随时要求退出**（Data may become available at different times, may have expiration dates or owner might require opt-out.）。

---

## 三、FlexOlmo 全景：模块化分布式训练（Slides 14–19）

### Slide 14 · FlexOlmo 起点：基于公开语料的基础模型

![Slide 14：FlexOlmo 起点——Common Crawl 公开语料基础模型](/assets/slides/lecture-071/slide-14.jpg)

**FlexOlmo：模块化、分布式训练**（FlexOlmo: Modular, Distributed Training）

- **图示说明**：动画第 1 步仅在画面左侧展示 **Common Crawl** 标识及其下方标注 **公开数据**（Public data），右侧紧邻一个蓝色基础语言模型图标（包含多个堆叠的浅蓝色子模块，代表在完全公开语料上预训练得到的共享稠密基础模型）。

---

### Slide 15 · 多方本地隔离训练：分发至各数据所有方

![Slide 15：将公开模型分发至各独立数据所有方本地训练](/assets/slides/lecture-071/slide-15.jpg)

**FlexOlmo：模块化、分布式训练**（FlexOlmo: Modular, Distributed Training）

- **图示说明**：动画第 2 步从左侧的 **Common Crawl 公开数据**（Public data）基础模型引出三条黑色实线箭头，分别指向三个彼此隔离的灰色虚线边界框（代表各数据所有方的本地受控计算环境）：
  1. 上方虚线框：**《纽约时报》类新闻媒体图标**（News）与对应的**绿色模型模块**；
  2. 中间虚线框：**科学/教科书图标**（Educational Text）与对应的**黄色模型模块**；
  3. 下方虚线框：**Reddit 社区图标**（Reddit）与对应的**橙色模型模块**。

每个数据所有方仅在各自虚线边界内使用自有私有数据进行本地训练，彼此之间以及与基础模型开发者之间均不交换原始语料。

---

### Slide 16 · 拼装为统一的多专家组合模型

![Slide 16：将各方独立训练的模块拼装为组合模型](/assets/slides/lecture-071/slide-16.jpg)

**FlexOlmo：模块化、分布式训练**（FlexOlmo: Modular, Distributed Training）

- **图示说明**：动画第 3 步从三个独立数据方的灰色虚线隔离框各自引出一条箭头，汇聚到画面最右侧的 **组合模型**（Combined model）。
- 右侧的组合模型图标由蓝（公开）、绿（新闻）、黄（教育文本）、橙（Reddit）四色并行专家块与贯穿各层的共享主干条带构成，直观示意各独立训练的领域专家被模块化组装为单一稀疏 MoE 大模型。

---

### Slide 17 · 模块化分布式训练全景停留页

![Slide 17：FlexOlmo 模块化分布式训练流程全景](/assets/slides/lecture-071/slide-17.jpg)

**FlexOlmo：模块化、分布式训练**（FlexOlmo: Modular, Distributed Training）

- **图示说明**：本页保留与 Slide 16 相同的完整三段式架构流向——**Common Crawl 公开数据**（Public data）蓝色基础模型 $\rightarrow$ 三个独立隔离的数据所有方（新闻绿、教科书黄、Reddit 橙）$\rightarrow$ 右侧四色并行 **组合模型**（Combined model），作为讲者口头阐述整套分布式工作流时的视觉停留帧，随后将引出底部两项核心优势总结。

---

### Slide 18 · 核心特性一：无需数据共享即可实现数据贡献

![Slide 18：FlexOlmo 核心特性一——无需数据共享实现数据贡献](/assets/slides/lecture-071/slide-18.jpg)

**FlexOlmo：模块化、分布式训练**（FlexOlmo: Modular, Distributed Training）

- 上方架构图整体上移，完整保留“公开基础模型 $\rightarrow$ 多方隔离训练 $\rightarrow$ 组合模型”流程。
- 左下方新增第一张灰色总结卡片：
  - **无需数据共享即可实现数据贡献**（Enables **data contribution without data sharing**）。

数据所有方只交付训练得到的专家参数模块，原始训练文本全程停留在自有隔离环境中。

---

### Slide 19 · 核心特性二：免二次训练实现灵活的数据增删

![Slide 19：FlexOlmo 核心特性二——免额外训练实现数据增删](/assets/slides/lecture-071/slide-19.jpg)

**FlexOlmo：模块化、分布式训练**（FlexOlmo: Modular, Distributed Training）

- 上方保留完整架构流向（Common Crawl 公开数据 $\rightarrow$ 新闻/教科书/Reddit 隔离训练 $\rightarrow$ Combined model 组合模型）。
- 下方并列呈现 FlexOlmo 的两项核心价值主张：
  1. **无需数据共享即可实现数据贡献**（Enables **data contribution without data sharing**）。
  2. **支持轻松的数据添加/移除，且无需任何额外训练**（Supports **easy data addition/removal** with no further training）。

---

## 四、备选方案剖析：模型合并与传统 MoE 合并（Slides 20–35）

### Slide 20 · 方案一：模型合并（过渡标题页）

![Slide 20：方案一——模型合并标题页](/assets/slides/lecture-071/slide-20.jpg)

**方案一：模型合并**（Option 1: Model merging）

本页为第一类备选技术路线（传统稠密模型合并）的章节起始页，用于剖析在多方隔离训练设定下常规模型合并方法的结构与局限。

---

### Slide 21 · 方案一流程：各数据方独立训练稠密模型

![Slide 21：模型合并流程——各数据方全参数继续预训练](/assets/slides/lecture-071/slide-21.jpg)

**方案一：模型合并**（Option 1: Model merging）

- **图示说明**：将标准 Transformer 层的内部模块具象化，自下而上依次为 `Norm` $\rightarrow$ `MHA`（多头注意力）$\rightarrow$ `Norm` $\rightarrow$ `FFN`（前馈网络）：
  - 左侧：在 **Common Crawl** 上预训练的蓝色稠密模型（`Norm`、`MHA`、`Norm`、`FFN` 均为蓝色）。
  - 中间：将其分发给三个隔离的数据所有方（新闻、教科书、Reddit），各方在私有数据上对模型**所有参数进行继续预训练**，分别得到全绿色、全黄色和全橙色的三个完整稠密模型检查点（意味着每个数据方的 `Norm`、`MHA` 和 `FFN` 均已发生独立漂移）。
  - 右侧：三条箭头向外汇聚，准备执行模型合并。

---

### Slide 22 · 模型合并方式一：Model Soup（参数平均）

![Slide 22：模型合并方式一——Model Soup 权重空间平均](/assets/slides/lecture-071/slide-22.jpg)

**方案一：模型合并**（Option 1: Model merging）

- **图示说明**：在 Slide 21 汇聚箭头右侧，展示第一种合并方式——**Model Soup**（模型汤 / 权重空间参数平均）。
- 合并产物的每一层模块（`Norm`、`MHA`、`Norm`、`FFN`）均以橙绿渐变色填充，表示将各独立训练模型的对应层权重直接做线性加权平均：
  $$\theta_{\text{soup}} = \sum_{i} \alpha_i \theta_i, \qquad \sum_{i} \alpha_i = 1$$
  合并后仍保持单个稠密模型的参数规模与推理开销。

---

### Slide 23 · 模型合并方式二：Ensembling（多模型集成）

![Slide 23：模型合并方式二——Ensembling 多模型集成](/assets/slides/lecture-071/slide-23.jpg)

**方案一：模型合并**（Option 1: Model merging）

- **图示说明**：在 **Model soup** 右侧新增第二种合并方式——**Ensembling**（集成推理）。
- 图标显示蓝、绿、黄、橙四个完整的稠密模型（各自保留独立的 `Norm`、`MHA`、`Norm`、`FFN`）并排运行：同一输入从底部同时分叉送入全部 4 个模型，并在顶部汇聚输出概率或 Logits。
- 与 Model Soup 不同，集成推理避免了权重直接平均带来的冲突，但会将推理时的计算量与显存占用按模型数量线性放大。

---

### Slide 24 · 模型合并的适用边界与不相交数据集难题

![Slide 24：模型合并的优势与在不相交数据集上的局限](/assets/slides/lecture-071/slide-24.jpg)

**方案一：模型合并**（Option 1: Model merging）

- 上方完整保留“Common Crawl 基础模型 $\rightarrow$ 多方独立全参数训练 $\rightarrow$ Model soup / Ensembling”流程图。
- 下方给出两条核心评估结论：
  - **提升模型性能的标准实践**（Standard practice for boosting model performance）。
  - **然而，合并在不相交数据集上训练的模型要困难得多**（However, merging models trained on disjoint datasets is harder）。

当各数据方的语料分布彼此不相交（如新闻、学术教科书、社交论坛、代码、数学）时，独立全参数微调会导致表征空间与神经元功能显著分化，直接参数平均极易产生破坏性干扰。

---

### Slide 25 · 方案二：MoE 合并（过渡标题页）

![Slide 25：方案二——MoE 合并标题页](/assets/slides/lecture-071/slide-25.jpg)

**方案二：MoE 合并**（Option 2: MoE merging）

本页引出第二类备选路线：将独立训练的领域模型拼装为混合专家（MoE）结构，以下先从 MoE 层的数学与结构基础讲起。

---

### Slide 26 · MoE 架构回顾：标准稠密 Transformer 层

![Slide 26：标准稠密 Transformer 层结构](/assets/slides/lecture-071/slide-26.jpg)

**方案二：MoE 合并——什么是 MoE？**（Option 2: MoE merging — What is MoE?）

- **图示说明**：展示标准的 $L$ 层（标注 `×L`）稠密 Transformer 模块：
  - 输入 $x$ 自下而上依次经过蓝色块 `Norm` $\rightarrow$ `MHA` $\rightarrow$ `Norm`，再进入橙色块 `FFN`（前馈网络），最终输出 $y$。
- **底部脚注**：`*残差连接未在图中绘出`（`*Residual connection not depicted`）。

---

### Slide 27 · MoE 架构回顾：用路由器与多专家替换单 FFN

![Slide 27：稠密 Transformer 层与稀疏 MoE 层结构对比](/assets/slides/lecture-071/slide-27.jpg)

**方案二：MoE 合并——什么是 MoE？**（Option 2: MoE merging — What is MoE?）

- **图示说明**：左右并排对比标准稠密层（左）与 MoE 层（右），两者均堆叠 `×L` 层，输入为 $x$、输出为 $y$：
  - 左侧：蓝色共享子层 `Norm` $\rightarrow$ `MHA` $\rightarrow$ `Norm` $\rightarrow$ 单个橙色 `FFN`。
  - 右侧：下方 `Norm` $\rightarrow$ `MHA` $\rightarrow$ `Norm` 保持不变，上方单个 `FFN` 被橙色框包裹的 **MoE 模块** 替代，包含一个 **路由器**（Router）和 $N$ 个并行前馈专家 $E_1, E_2, E_3, \dots, E_N$。
- **底部脚注**：`*残差连接未在图中绘出`（`*Residual connection not depicted`）。

---

### Slide 28 · MoE 架构回顾：聚焦稀疏 MoE 模块

![Slide 28：聚焦右侧稀疏 MoE 架构](/assets/slides/lecture-071/slide-28.jpg)

**方案二：MoE 合并——什么是 MoE？**（Option 2: MoE merging — What is MoE?）

- **图示说明**：本页为切换动画步骤——左侧标准稠密 Transformer 框淡出（原版幻灯片左上残留单个 `y` 字符），画面聚焦到右侧的 `×L` 层 MoE 架构（输入 $x$ $\rightarrow$ `Norm` $\rightarrow$ `MHA` $\rightarrow$ `Norm` $\rightarrow$ `Router` $\rightarrow$ 并行专家 $E_1, E_2, E_3, \dots, E_N$ $\rightarrow$ 输出 $y$）。
- **底部脚注**：`*残差连接未在图中绘出`（`*Residual connection not depicted`）。

---

### Slide 29 · MoE 架构回顾：聚焦路由器组件（布局平移）

![Slide 29：MoE 结构左移以展开路由器细节](/assets/slides/lecture-071/slide-29.jpg)

**方案二：MoE 合并——什么是 MoE？**（Option 2: MoE merging — What is MoE?）

- **图示说明**：右侧的 `×L` 层 MoE 架构图整体平滑移动至画面左侧，为右侧即将展开的 **Router**（路由器）线性投影矩阵维度示意腾出空间（保留 `Norm` $\rightarrow$ `MHA` $\rightarrow$ `Norm` $\rightarrow$ `Router` $\rightarrow$ $E_1, E_2, E_3, \dots, E_N$ 及输入 $x$、输出 $y$）。
- **底部脚注**：`*残差连接未在图中绘出`（`*Residual connection not depicted`）。

---

### Slide 30 · MoE 架构回顾：路由器矩阵乘法与维度解析

![Slide 30：MoE 路由器矩阵乘法维度示意图](/assets/slides/lecture-071/slide-30.jpg)

**方案二：MoE 合并——什么是 MoE？**（Option 2: MoE merging — What is MoE?）

- **图示说明**：左侧 `×L` 层 MoE 架构中的 **Router** 模块以黑色粗边框高亮，右侧弹出放大标注框展示路由器的底层线性运算：
  $$\underbrace{\text{Input}}_{1 \times h} \times \underbrace{\text{Router Matrix}}_{h \times N} = \underbrace{\text{Output}}_{1 \times N}$$
  - **输入**（Input）：单个 token 的隐藏状态向量，形状为 $1 \times h$（蓝色细条，其中 $h$ 为模型隐藏维度）。
  - **路由器矩阵**（Router Matrix）：线性投影权重矩阵，形状为 $h \times N$（橙色方块，其中 $N$ 为专家总数）。
  - **输出**（Output）：对应 $N$ 个专家的路由得分（Logits）向量，形状为 $1 \times N$（蓝色细条），随后据此执行 Top-$k$ 选择与加权聚合。

---

### Slide 31 · MoE 合并流程：各数据方独立训练稠密检查点

![Slide 31：MoE 合并前——各数据方独立训练稠密模型](/assets/slides/lecture-071/slide-31.jpg)

**方案二：MoE 合并**（Option 2: MoE merging）

- **图示说明**：回到分布式数据所有方场景，展示既有 MoE 合并方法（如 Branch-Train-MiX / BTX）的起始阶段：
  - 左侧为 **Common Crawl** 公开基础稠密模型（全蓝色 `Norm`、`MHA`、`Norm`、`FFN`）。
  - 中间为三个隔离数据方（新闻、教科书、Reddit）各自继续全参数训练得到的绿、黄、橙三个完整稠密模型检查点。
  - 右侧三条汇聚箭头指向即将进行的 MoE 合并步骤。

---

### Slide 32 · MoE 合并结构：并排拼接 FFN 并插入路由器

![Slide 32：传统 MoE 合并——平均主干并排堆叠 FFN 与路由器](/assets/slides/lecture-071/slide-32.jpg)

**方案二：MoE 合并**（Option 2: MoE merging）

- **图示说明**：在三条汇聚箭头右侧给出合并后的 MoE 结构：
  - **非 FFN 层**（`Norm`、`MHA`、`Norm`）：以橙绿渐变色填充，表示通过参数平均将各独立训练模型的注意力与归一化权重合并为单一共享主干。
  - **FFN 专家层**：不再做权重平均，而是将蓝、绿、黄、橙四个模型的 `FFN` 模块直接并排拼接为 4 个独立专家。
  - **路由器**（Router）：在平均主干与并行 `FFN` 专家之间插入一个橙色 `Router` 模块（合并之初尚未经过联合训练）。

---

### Slide 33 · MoE 合并优势：网络拓扑与标准 MoE 完全一致

![Slide 33：MoE 合并特点一——架构与标准 MoE 完全一致](/assets/slides/lecture-071/slide-33.jpg)

**方案二：MoE 合并**（Option 2: MoE merging）

- 上方保留 Slide 32 的完整 MoE 合并架构图。
- 右下方列出第一条要点：
  - **在架构层面，与标准 MoE 完全一致**（Architecture-wise, identical to MoE）。

这意味着合并产物可以直接复用现有标准 MoE 的推理引擎、稀疏路由算子与分布式部署栈，无需定制底层内核。

---

### Slide 34 · MoE 合并瓶颈：合并后仍需访问全部数据集联合训练

![Slide 34：MoE 合并核心瓶颈——合并后仍需联合训练](/assets/slides/lecture-071/slide-34.jpg)

**方案二：MoE 合并**（Option 2: MoE merging）

- 右下方新增第二条品红色高亮关键缺点：
  - 在架构层面，与标准 MoE 完全一致（Architecture-wise, identical to MoE）。
  - **合并后仍需要在全部数据集上进行联合训练**（Requires training on all datasets after merging）。

由于合并后的路由器需要学习跨领域分发，且被权重平均后的 `Norm`/`MHA` 主干与独立漂移后的各专家 `FFN` 之间存在表征错位，传统 MoE 合并方法必须再次集中访问全部数据集进行联合微调，这直接违背了“不可共享原始数据”的前提。

---

### Slide 35 · 核心研究问题：如何借力 MoE 且免除联合数据访问

![Slide 35：核心研究问题——利用 MoE 并移除联合数据访问需求](/assets/slides/lecture-071/slide-35.jpg)

**方案二：MoE 合并**（Option 2: MoE merging）

- 画面主体保留 MoE 合并示意图与右侧两条特性说明（Architecture-wise, identical to MoE；Requires training on all datasets after merging）。
- 底部中央弹出醒目的黄色高亮问题框，正式提出整项工作的核心研究问题：
  - **研究问题**（Research Q）：**我们如何既能充分利用 MoE 的优势，又能彻底消除对联合数据访问的需求？**（How do we leverage MoE but remove the needs for joint data access?）

---

## 五、FlexOlmo 核心架构与算法设计（Slides 36–46）

### Slide 36 · 方案一（协同学习）：将公开模型分发至数据所有方

![Slide 36：方案一（协同学习）第一步——分发公开锚点模型](/assets/slides/lecture-071/slide-36.jpg)

**方案一：学会协同**（Solution 1: Learning to Coordinate）

- **图示说明**：动画第 1 步展示了单个数据所有方（图中以新闻媒体图标为例）的本地起点：
  - 左侧是在公开数据上预训练完成的蓝色稠密模型（`Norm`、`MHA`、`Norm`、`FFN`）。
  - 箭头指向右侧的灰色虚线隔离环境，内部是该公开模型的 `×L` 层副本（全部模块保持蓝色），接下来将在本地对其进行 MoE 感知改造。

---

### Slide 37 · 方案一（协同学习）：本地构建 2-专家 MoE 独立训练

![Slide 37：方案一（协同学习）第二步——本地构建 2-专家 MoE](/assets/slides/lecture-071/slide-37.jpg)

**方案一：学会协同**（Solution 1: Learning to Coordinate）

- **图示说明**：在数据所有方的虚线隔离框内部，每一层（`×L`）被改造为一个 **2-专家 MoE**（2-Expert MoE）结构：
  - **冻结公开参数**（蓝色）：公开基础模型的 `Norm`、`MHA`、`Norm` 主干以及原始公开 `FFN` 专家保持蓝色并被冻结。
  - **新增可训练领域专家**（绿色）：在公开 `FFN` 旁并排挂载一个新的绿色 `FFN`，专门在当前数据方的私有语料上训练。
  - **本地 2-路路由器**（橙色 `Router`）：置于 `Norm` 与双 `FFN` 之间，用于在冻结的公开专家与可训练的私有专家之间协调分工。

通过在本地训练阶段就让私有专家与公开专家并存协作，一方面保证所有数据方共享完全一致的冻结主干表征空间，另一方面让私有 `FFN` 专注于学习增量领域知识而非破坏通用语言能力。

---

### Slide 38 · 方案一（协同学习）：冻结共享主干并拼装多领域专家

![Slide 38：方案一（协同学习）第三步——多方独立训练后拼装为统一 MoE](/assets/slides/lecture-071/slide-38.jpg)

**方案一：学会协同**（Solution 1: Learning to Coordinate）

- **图示说明**：将上述 2-专家本地训练并行扩展到所有数据方（上方教科书隔离框、中间展开的新闻 2-专家隔离框、下方 Reddit 隔离框），三条箭头汇聚至右侧拼装后的 `×L` 层统一 MoE 模型：
  - **底层共享主干**（`Norm`、`MHA`、`Norm`）：与传统 MoE 合并的渐变色主干截然不同，此处全部保持纯正的**公开蓝色**——因为所有数据方均未改动主干参数，拼装时无需权重平均，表征空间天然严格对齐。
  - **顶层并行专家**：直接将蓝（公开）、绿（新闻）、黄（教科书）、橙（Reddit）四个 `FFN` 并排拼装。
  - **中间路由器**（橙色 `Router`）：仍以单一橙色块表示，引出下一个核心难题——如何无需联合数据就拼装出全局路由矩阵。

---

### Slide 39 · 方案一遗留缺口：全局 $h \times N$ 路由矩阵的构造难题

![Slide 39：方案一遗留问题——全局 h×N 路由矩阵如何获得](/assets/slides/lecture-071/slide-39.jpg)

**方案一：学会协同**（Solution 1: Learning to Coordinate）

- **图示说明**：在 Slide 38 的拼装 MoE 模型上方，浮现出一个橙色矩阵方块，标注维度为 $h \times N$（高度 $h$ 为隐藏维度，宽度 $N$ 为总专家数）。
- 这一视觉提示精准定位了仅靠 Solution 1 尚未解决的最后一块拼图：各数据方在本地各自只训练了 2-专家路由器，彼此从未见过对方的数据，合并时如何构造整个 $h \times N$ 全局路由器矩阵而无需联合重训？

---

### Slide 40 · 方案二（无参数路由器）：将路由矩阵分解为 $N$ 个列向量

![Slide 40：方案二（无参数路由器）——将 h×N 矩阵分解为 N 个独立列向量](/assets/slides/lecture-071/slide-40.jpg)

**方案二：无参数路由器**（Solution 2: Nonparametric Router）

- **图示说明**：标题切换为 **Solution 2: Nonparametric Router**。画面的右上方新增核心分解示意：
  $$\underbrace{\text{Router Matrix}}_{h \times N} \;\longrightarrow\; \underbrace{N\text{ 个 } h\text{ 维列向量}}_{N\text{ vectors}}$$
  橙色的 $h \times N$ 整体矩阵通过向右箭头拆解为 $N$ 个并排的彩色细长列向量（蓝、绿、黄、$\dots$、橙，标注 `N vectors`），每列对应一个独立专家的路由表征向量。

从数学上看，隐藏状态 $x \in \mathbb{R}^{1 \times h}$ 乘以路由矩阵 $W_r \in \mathbb{R}^{h \times N}$ 等价于分别与 $N$ 个列向量做内积；因此每个专家对应的路由列向量可以解耦构造并按列直接拼接。

---

### Slide 41 · 方案二（无参数路由器）：以 $r_{\text{pub}}$ 为锚点拼接各领域路由向量

![Slide 41：无参数路由器——锚定 r_pub 并按列拼接 r_1、r_2、r_3](/assets/slides/lecture-071/slide-41.jpg)

**方案二：无参数路由器**（Solution 2: Nonparametric Router）

- **图示说明**：用粉红色高亮框重点标注中间本地训练与右侧拼装模型中的路由器结构替换：
  - **本地 2-专家训练阶段**（新闻数据方）：原本的通用橙色 `Router` 块被替换为由两个列向量拼接而成的路由矩阵 $[r_{\text{pub}}, r_1]$（蓝色块 $r_{\text{pub}}$ 对应公开专家，绿色块 $r_1$ 对应新闻专家）。所有数据方共用同一个锚定的公开路由向量 $r_{\text{pub}}$ 作为统一参考基准（并结合对应领域的无参数数据嵌入原型构造各自路由向量 $r_i$）。
  - **免重训拼装阶段**（右侧 `×L` 层模型）：直接将所有独立得到的路由列向量与对应专家按列拼接：
    $$W_r = \big[\, r_{\text{pub}} \;\big|\; r_1 \;\big|\; r_2 \;\big|\; r_3 \,\big] \in \mathbb{R}^{h \times 4}$$
    分别对应上方并排的蓝、绿、黄、橙四个 `FFN` 专家，全程不需要任何联合数据访问或事后微调。

---

### Slide 42 · FlexOlmo 全流程总结（一）：公开数据预训练基础模型

![Slide 42：FlexOlmo 总结第一步——公开数据预训练基础模型](/assets/slides/lecture-071/slide-42.jpg)

**FlexOlmo：流程总结**（FlexOlmo: Summary）

- **图示说明**：全流程回顾第 1 步——左侧展示在公开数据上预训练得到的 `×L` 层蓝色稠密基础模型（由下至上为 `Norm`、`MHA`、`Norm`、`FFN`），作为整个分布式系统的共享锚点。

---

### Slide 43 · FlexOlmo 全流程总结（二）：多方并行本地 2-专家训练

![Slide 43：FlexOlmo 总结第二步——多方并行独立训练 2-专家模型](/assets/slides/lecture-071/slide-43.jpg)

**FlexOlmo：流程总结**（FlexOlmo: Summary）

- **图示说明**：全流程回顾第 2 步——公开基础模型被分发到三个彼此隔离的数据所有方虚线框中，各方并行且异步地训练自己的 `×L` 层 2-专家模型：
  - **教科书数据方**（上）：冻结蓝色主干 + 蓝色公开 `FFN` + 可训练黄色 `FFN`，路由列向量为 $[r_{\text{pub}}, r_2]$。
  - **新闻数据方**（中）：冻结蓝色主干 + 蓝色公开 `FFN` + 可训练绿色 `FFN`，路由列向量为 $[r_{\text{pub}}, r_1]$。
  - **Reddit 数据方**（下）：冻结蓝色主干 + 蓝色公开 `FFN` + 可训练橙色 `FFN`，路由列向量为 $[r_{\text{pub}}, r_3]$。

---

### Slide 44 · FlexOlmo 全流程总结（三）：免重训拼装为统一 MoE 模型

![Slide 44：FlexOlmo 总结第三步——直接拼装为四专家 MoE 模型](/assets/slides/lecture-071/slide-44.jpg)

**FlexOlmo：流程总结**（FlexOlmo: Summary）

- **图示说明**：全流程回顾第 3 步——三个隔离训练节点通过箭头汇聚至右侧的最终 `×L` 层统一 FlexOlmo 模型：
  - 保留未做任何改动的蓝色公开共享主干（`Norm`、`MHA`、`Norm`）；
  - 按列拼接四个路由向量 $[r_{\text{pub}}, r_1, r_2, r_3]$；
  - 并排挂载蓝（公开）、绿（新闻）、黄（教科书）、橙（Reddit）四个 `FFN` 专家。

整个拼装过程纯属权重拼接操作，零额外训练开销，零跨方数据交换。

---

### Slide 45 · FlexOlmo 退出流程（一）：数据所有方提出退出请求

![Slide 45：FlexOlmo 退出演示——新闻数据所有方提出退出请求](/assets/slides/lecture-071/slide-45.jpg)

**FlexOlmo：流程总结**（FlexOlmo: Summary）

- **图示说明**：在 Slide 44 完整拼装的 4-专家系统基础上，中间的**新闻数据所有方**（《纽约时报》图标）上方弹出蓝色对话气泡：
  - **“我希望退出”**（I want to opt out）。
- 此时右侧已部署的组合模型仍包含全部四个专家及路由列向量 $[r_{\text{pub}}, r_1, r_2, r_3]$，即将演示 FlexOlmo 如何响应退出请求。

---

### Slide 46 · FlexOlmo 退出流程（二）：直接摘除退出方专家与路由向量

![Slide 46：FlexOlmo 精确退出——直接移除退出方的 FFN 与路由向量 r_1](/assets/slides/lecture-071/slide-46.jpg)

**FlexOlmo：流程总结**（FlexOlmo: Summary）

- **图示说明**：响应 **“我希望退出”**（I want to opt out）请求后的即时状态变化：
  - 中间的新闻数据方隔离框及其指向右侧组合模型的连线整体变灰并移除。
  - 右侧部署中的 `×L` 层 FlexOlmo 模型无需任何重训或微调，直接从权重中物理摘除绿色的 `FFN` 专家及其路由列向量 $r_1$，剩余模型无缝缩减为 **3-专家 MoE**（蓝、黄、橙三个 `FFN` 配合路由列向量 $[r_{\text{pub}}, r_2, r_3]$ 与冻结蓝色主干）。

由于新闻数据在训练全过程中从未向共享主干或其他数据方的专家传递过任何梯度，移除后的模型在数学与比特层面严格等价于从未接触过该退出方数据。

---

## 六、实验设置与评测结果（Slides 47–57）

### Slide 47 · 实验设置（1/2）：公开基础语料 Common Crawl

![Slide 47：实验设置（1/2）——公开基础数据 Common Crawl](/assets/slides/lecture-071/slide-47.jpg)

**实验设置（1/2）**（Experimental setup (1/2)）

- **图示说明**：实验数据体系动画第 1 步，在左侧展示唯一的共享公开预训练语料来源——**Common Crawl**（标注 **公开数据**，Public data），用于预训练公开锚点模型与共享公开专家。

---

### Slide 48 · 实验设置（1/2）：七大独立垂直领域语料全景

![Slide 48：实验设置（1/2）——7 个独立领域专有语料全景](/assets/slides/lecture-071/slide-48.jpg)

**实验设置（1/2）**（Experimental setup (1/2)）

- **图示说明**：在左侧 **Common Crawl 公开数据**（Public data）右侧，分两行展示参与分布式专家训练的 **7 个独立垂直领域数据集**（连同公开专家共构成 8-专家模型）：
  - **第一行（4 个领域）**：
    1. **Math**（数学，配四则运算计算器图标）
    2. **Code**（代码，配 GitHub 图标）
    3. **Creative writings**（创意写作，配纸笔写作图标）
    4. **Papers**（学术论文，配学术论文文稿图标）
  - **第二行（3 个领域）**：
    5. **News**（新闻，配《纽约时报》风格图标）
    6. **Reddit**（社交论坛，配 Reddit 图标）
    7. **Educational Text**（教育/教科书文本，配科学书本图标）

---

### Slide 49 · 实验设置（1/2）：三类真实专有数据标注

![Slide 49：实验设置（1/2）——标注三类真实专有数据](/assets/slides/lecture-071/slide-49.jpg)

**实验设置（1/2）**（Experimental setup (1/2)）

- **图示说明**：用品红色虚线方框圈出第二行的三个数据集——**News**（新闻）、**Reddit**（社交论坛）、**Educational Text**（教育文本），并在右侧以品红色箭头标注：
  - `← 真实专有数据（截至目前无法公开获取）`（Actual proprietary data — Can't publicly acquire as of now）。

这三类数据直接对应现实中存在严格版权、授权壁垒或无法公开发布的高价值语料孤岛。

---

### Slide 50 · 实验设置（1/2）：四类模拟专有数据标注

![Slide 50：实验设置（1/2）——标注四类模拟专有数据](/assets/slides/lecture-071/slide-50.jpg)

**实验设置（1/2）**（Experimental setup (1/2)）

- **图示说明**：品红色虚线方框切换至第一行的四个数据集——**Math**（数学）、**Code**（代码）、**Creative writings**（创意写作）、**Papers**（学术论文），右侧标注：
  - `← 模拟专有数据（贴近现实的领域）`（Simulated proprietary data — Realistic domains）。

完整的 8 域数据划分汇总如下：

| 数据角色 | 包含领域 | 说明 |
| :--- | :--- | :--- |
| **公开数据**（Public data） | Common Crawl | 预训练公共锚点主干与公开专家 |
| **模拟专有数据**（Simulated proprietary data） | Math、Code、Creative writings、Papers | 贴近现实场景的专业化垂直领域 |
| **真实专有数据**（Actual proprietary data） | News、Reddit、Educational Text | 当前无法公开获取的真实受限专有数据 |

---

### Slide 51 · 实验设置（2/2）：7B 模型架构、超参数与两阶段训练配方

![Slide 51：实验设置（2/2）——7B 参数架构与两阶段训练配方](/assets/slides/lecture-071/slide-51.jpg)

**实验设置（2/2）**（Experimental setup (2/2)）

页面由中央竖线分为左右两栏，分别列出模型架构超参数与两阶段训练 token 预算：

**左栏：基础模型规格与训练超参数**

- **参数规模**：**7B parameters**（70 亿参数基础规模）
- **隐藏维度**（Hidden dimension）：`4096`
- **注意力头数**（Attention heads）：`32`
- **批大小**（Batch size）：`1024`
- **序列长度**（Sequence length）：`4096`
- **峰值学习率**（Peak learning rate）：`9e-4`（$9 \times 10^{-4}$）
- **学习率预热**（LR warmup）：`2000` 步（2000 steps）
- **学习率调度**（Learning rate schedule）：按 `5T` tokens 规划余弦衰减（Cosine decay until 5T tokens），在 `1B`（原文如此；结合右栏共享数据预训练量实对应 1T 截断点）处截断，随后进行退火（then annealed）。

**右栏：两阶段训练流程**

- **第一阶段**：在共享公开数据上预训练 **1T tokens**（Pre-training on shared data for **1T tokens**）
  $$\downarrow$$
- **第二阶段**：在每个孤岛私有数据集上各自继续预训练 **50B tokens**（Continual pre-training on each siloed data for **50B tokens**）

---

### Slide 52 · 主基准评测（一）：Public Model 公开模型基线

![Slide 52：主基准测试第一步——公开模型基线表现](/assets/slides/lecture-071/slide-52.jpg)

**主基准评测：公开模型基线**（Public model）

- **图表结构说明**：
  - 纵轴刻度范围为 `5` 至 `55`（步长 `10`），代表任务评测得分。
  - 横轴包含 4 组评测指标：**MMLU Pro**、**AGI Eval**、**Math2** 以及综合平均分 **Avg**。
  - 当前图例仅显示 **Public model**（浅蓝色柱状条），即仅在 1T Common Crawl 公开数据上预训练的基础模型。
- **基线读数**：
  - **MMLU Pro**：约 `27.1`
  - **AGI Eval**：约 `39.0`
  - **Math2**：约 `8.0`（缺乏专业数学语料，得分显著偏低）
  - **Avg**：约 `37.0`

---

### Slide 53 · 主基准评测（二）：单领域专用专家的域内提升与域外退化

![Slide 53：主基准测试第二步——单领域专用专家对比](/assets/slides/lecture-071/slide-53.jpg)

**主基准评测：专用专家模型**（Specialized experts）

- **新增图例**（绿色方框组 **Specialized experts**）：在公开模型右侧依次新增 3 个单领域继续预训练模型——**Textbook expert**（浅黄绿）、**Math expert**（亮草绿）和 **Code expert**（深绿）。
- **关键数据表现**（与蓝色 Public model 对比）：
  - **Textbook expert**：MMLU Pro 约 `26.8`，AGI Eval 约 `39.6`，Math2 约 `13.0`，Avg 约 `37.3`。
  - **Math expert**：**Math2** 飙升至约 `50.6`（较公开基线暴涨超 40 分），AGI Eval 升至约 `40.6`，Avg 升至约 `42.5`，但 **MMLU Pro** 跌至约 `24.0`。
  - **Code expert**：在通用与数学基准上均出现剧烈的灾难性遗忘——MMLU Pro 跌至约 `14.6`，AGI Eval 跌至约 `29.0`，Math2 跌至约 `6.0`，Avg 降至约 `27.5`。
- **底部黄色总结横幅**：
  - **继续训练有助于域内任务，但会损害域外任务**（Continual training helps in-domain tasks but hurts out-of-domain）。

---

### Slide 54 · 主基准评测（三）：既有模型合并方法（Model Soup / BTM / BTX）对比

![Slide 54：主基准测试第三步——既有模型合并方法对比](/assets/slides/lecture-071/slide-54.jpg)

**主基准评测：既有模型合并方法**（Prior model merging methods）

- **新增图例**（橙色方框组 **Prior model merging methods**）：新增三种既有合并基线——**Model soup**（棕黄色）、**BTM**（Branch-Train-Merge，亮橙色）、**BTX**（Branch-Train-MiX，淡黄色）。
- **关键数据表现**：
  - **Model soup**：MMLU Pro 约 `28.4`，AGI Eval 约 `41.4`，Math2 约 `17.4`，Avg 约 `39.6`。
  - **BTM**：MMLU Pro 约 `29.0`，AGI Eval 约 `43.6`，Math2 约 `21.1`，Avg 约 `43.3`——在三种既有合并基线中表现最强。
  - **BTX**：MMLU Pro 约 `28.5`，AGI Eval 约 `43.2`，Math2 约 `16.8`，Avg 约 `40.1`（缺少全量联合训练校准，优势受限）。
  - 尽管三种方法均在 MMLU Pro 与 AGI Eval 上超越公开模型并缓解了域外遗忘，但在专业推理任务 **Math2** 上得分仅 `16.8–21.1`，较单领域 Math expert（约 `50.6`）损失惨重。
- **底部黄色总结横幅**：
  - **模型合并带来提升，其中 BTM 最具竞争力**（Model merging helps, with BTM being most competitive）。

---

### Slide 55 · 主基准评测（四）：FlexOlmo 相对公开模型提升 41%

![Slide 55：主基准测试第四步——FlexOLMo 超越所有合并基线](/assets/slides/lecture-071/slide-55.jpg)

**主基准评测：FlexOLMo（本文方法）**（FlexOLMo (Ours)）

- **新增图例**：在图表第二行新增珊瑚红色柱状条 **FlexOLMo (Ours)**。
- **关键数据表现**：
  - **MMLU Pro**：约 `30.8`（显著领先 Public model 与所有合并基线）
  - **AGI Eval**：约 `45.8`（全面超越 Model soup / BTM / BTX）
  - **Math2**：约 `50.7`（在无联合训练的前提下，**完整保留甚至略微超越了单领域 Math expert 约 `50.6` 的峰值表现**，彻底克服了既有合并方法的专长稀释问题）
  - **Avg**：约 `47.8`
- **底部黄色总结横幅**：
  - **FlexOLMo 相比先前的公开模型实现了 41% 的相对增益**（FlexOLMo achieves 41% relative gain over prev public model）。

---

### Slide 56 · 主基准评测（五）：FlexOlmo 保留无限制联合训练 90% 的收益

![Slide 56：主基准测试第五步——FlexOLMo 对比无限制联合训练 MoE 上界](/assets/slides/lecture-071/slide-56.jpg)

**主基准评测：对比无限制联合训练上界**（Unrestricted MoE）

- **新增图例**：在 FlexOLMo 右侧新增淡紫色柱状条 **Unrestricted MoE**（允许打破数据壁垒、在全部数据集上中心化联合训练的 MoE 理论上限）。
- **全组核心基准对比总表**（纵轴刻度 `5–55` 精确读数）：

| 类别 | 方法 | MMLU Pro | AGI Eval | Math2 | Avg |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 公开基线 | Public model | ~27.1 | ~39.0 | ~8.0 | ~37.0 |
| 单域专家 | Textbook expert | ~26.8 | ~39.6 | ~13.0 | ~37.3 |
| 单域专家 | Math expert | ~24.0 | ~40.6 | ~50.6 | ~42.5 |
| 单域专家 | Code expert | ~14.6 | ~29.0 | ~6.0 | ~27.5 |
| 既有合并 | Model soup | ~28.4 | ~41.4 | ~17.4 | ~39.6 |
| 既有合并 | BTM | ~29.0 | ~43.6 | ~21.1 | ~43.3 |
| 既有合并 | BTX | ~28.5 | ~43.2 | ~16.8 | ~40.1 |
| **本文方法** | **FlexOLMo (Ours)** | **~30.8** | **~45.8** | **~50.7** | **~47.8** |
| 无限制上界 | Unrestricted MoE | ~32.6 | ~48.2 | ~53.5 | ~51.6 |

- **底部黄色总结横幅**：
  - **FlexOLMo 保留了完全无限制联合训练 90% 的收益**（FlexOLMo retains 90% of the benefits of fully unrestricted training）。

---

### Slide 57 · 精确退出实验：移除新闻专家对各基准的量化影响

![Slide 57：Opt-out 实验——移除新闻专家前后各任务得分对比](/assets/slides/lecture-071/slide-57.jpg)

**退出实验**（Opt-out Experiments）

- **图表说明**：对比完整的 **8-专家模型**（Full 8-expert model，深蓝紫色柱）与**直接退出（移除）新闻专家后的模型**（Opt out News expert，青蓝色柱）在 4 项评测基准上的性能百分比（纵轴 `Performance (%)`）：

| 评测基准 | 领域说明 | 完整 8-专家模型 (%) | 移除新闻专家 (%) | 变化量 ($\Delta$) |
| :--- | :--- | :---: | :---: | :---: |
| **NewsG** | 新闻专有域评测 | **80.7** | **71.5** | **-9.2** |
| **MC9** | 9 项通用多选基准 | **70.8** | **70.2** | **-0.6** |
| **Code** | 代码基准 | **17.2** | **17.2** | **0.0** |
| **Math2** | 数学推理基准 | **48.5** | **50.2** | **+1.7** |

- **图注**：**退出在新闻数据上训练的专家时的实验结果**（Results when opting out an expert trained on news data）。
- **底部黄色总结横幅**：
  - **退出操作对其他专家的影响微乎其微**（Opt-ing out has minimal impact to other experts）。

NewsG 下降 `9.2` 个百分点证实新闻专家确实独立承载了新闻专有知识；而 MC9 仅微降 `0.6`、Code 完全不变、Math2 甚至因路由竞争减少而上升 `1.7`，验证了零成本物理移除的高保真解耦特性。

---

## 七、总结、开放问题与致谢（Slides 58–67）

### Slide 58 · 全讲总结（起始页）

![Slide 58：全讲总结起始页](/assets/slides/lecture-071/slide-58.jpg)

**总结**（Summary）

本页为总结部分的起始标题页，随后逐项回顾核心思想、架构方案与实验成果。

---

### Slide 59 · 全讲总结：标准 MoE 的传统定位

![Slide 59：总结要点一——标准 MoE 的传统用途](/assets/slides/lecture-071/slide-59.jpg)

**总结**（Summary）

- **标准 MoE**：主要用于提升训练与推理效率（Standard MoEs: mainly for training & inference efficiency）。

---

### Slide 60 · 全讲总结：FlexOlmo 的分布式训练架构与核心方法

![Slide 60：总结要点二——FlexOlmo 分布式训练与两大核心方法](/assets/slides/lecture-071/slide-60.jpg)

**总结**（Summary）

- 标准 MoE：主要用于提升训练与推理效率（Standard MoEs: mainly for training & inference efficiency）。
- **我们的工作**：MoE 使在分布式数据集上进行训练成为可能（Our work: MoE enables training on distributed datasets）
  - **不同专家由各自的数据所有方独立训练**（Different experts trained independently by data owners）
  - **将各专家合并为单个统一模型**（Experts merged into a single model）
  - **如何实现？MoE 感知独立训练 + 无参数路由器**（How? MoE-aware independent training + nonparameteric router）

---

### Slide 61 · 全讲总结：四项核心实验与工程成果

![Slide 61：总结完整页——架构方案与四项核心成果](/assets/slides/lecture-071/slide-61.jpg)

**总结**（Summary）

- 标准 MoE：主要用于提升训练与推理效率（Standard MoEs: mainly for training & inference efficiency）。
- **我们的工作**：MoE 使在分布式数据集上进行训练成为可能（Our work: MoE enables training on distributed datasets）
  - 不同专家由各自的数据所有方独立训练（Different experts trained independently by data owners）
  - 将各专家合并为单个统一模型（Experts merged into a single model）
  - 如何实现？MoE 感知独立训练 + 无参数路由器（How? MoE-aware independent training + nonparameteric router）
- **核心成果**（Results）：
  - **显著超越仅在公开数据上训练的模型**（Outperforms training on public data only）
  - **逼近在全部数据集上联合训练的性能上限**（Approaches joint training on all datasets）
  - **显著提升训练效率**（Significantly improves training efficiency）
  - **为数据所有方提供零成本的自由退出机制**（Provides free opting-out for data owners）

---

### Slide 62 · 开放问题（起始页）

![Slide 62：开放问题起始页](/assets/slides/lecture-071/slide-62.jpg)

**开放问题**（Open Problems）

本页开启面向未来研究方向的讨论，接下来将逐条展示四项尚未完全解决的开放挑战。

---

### Slide 63 · 开放问题一：结合细粒度 MoE 实现细粒度数据增删

![Slide 63：开放问题一——细粒度 MoE 与细粒度数据添加](/assets/slides/lecture-071/slide-63.jpg)

**开放问题**（Open Problems）

- **我们能否利用细粒度 MoE 来支持细粒度的数据添加？**（Can we make use of fine-grained MoE to enable fine-grained data addition?）

例如将专家粒度从当前的大领域（整个新闻、代码或数学域）进一步拆分至更小的子数据集或单个中小规模数据贡献方级别。

---

### Slide 64 · 开放问题二：专家与数据集数量的规模扩展

![Slide 64：开放问题二——扩展专家与数据集数量](/assets/slides/lecture-071/slide-64.jpg)

**开放问题**（Open Problems）

- 我们能否利用细粒度 MoE 来支持细粒度的数据添加？（Can we make use of fine-grained MoE to enable fine-grained data addition?）
- **如何扩展专家（即数据集）的数量？**（Scaling # of experts (datasets)?）

当独立接入的数据所有方从当前的 8 个扩展至数十、数百甚至上千个时，路由判别精度、显存占用与专家负载均衡机制需要进一步系统性探索。

---

### Slide 65 · 开放问题三：将该架构与训练范式拓展至持续学习

![Slide 65：开放问题三——面向持续学习的架构扩展](/assets/slides/lecture-071/slide-65.jpg)

**开放问题**（Open Problems）

- 我们能否利用细粒度 MoE 来支持细粒度的数据添加？（Can we make use of fine-grained MoE to enable fine-grained data addition?）
- 如何扩展专家（即数据集）的数量？（Scaling # of experts (datasets)?）
- **我们能否利用这一架构与训练方法来实现持续学习？**（Can we leverage this architecture & training to allow continual learning?）

借助冻结公开主干与动态挂载新专家的隔离特性，使语言模型能够在时间轴上持续吸收新知识而不遗忘历史能力。

---

### Slide 66 · 开放问题四：如何更优地训练无参数路由器

![Slide 66：开放问题四——如何更优地训练无参数路由器](/assets/slides/lecture-071/slide-66.jpg)

**开放问题**（Open Problems）

- 我们能否利用细粒度 MoE 来支持细粒度的数据添加？（Can we make use of fine-grained MoE to enable fine-grained data addition?）
- 如何扩展专家（即数据集）的数量？（Scaling # of experts (datasets)?）
- 我们能否利用这一架构与训练方法来实现持续学习？（Can we leverage this architecture & training to allow continual learning?）
- **如何更好地训练无参数路由器？**（How to better train a nonparametric router?）

进一步缩小无参数路由拼接与无限制联合训练之间剩余约 10% 的性能差距。

---

### Slide 67 · 致谢、个人主页与反馈链接

![Slide 67：致谢与联系方式](/assets/slides/lecture-071/slide-67.jpg)

**感谢聆听！**（Thank you for listening!）

- **个人主页**（带紫色房屋图标）：[sewonmin.com](https://sewonmin.com)
- **联系邮箱**（带紫色信封图标）：`sewonm@berkeley.edu`
- **演讲反馈**：欢迎前往 [tinyurl.com/sewonm-talk](https://tinyurl.com/sewonm-talk) 留下反馈（Please leave feedback at tinyurl.com/sewonm-talk）。
