主讲人：Arun Demeure（2024 年 11 月 23 日，GPU MODE）。本讲系统介绍 NVIDIA GPU 底层机器码 **SASS**（Streaming ASSembly）与现代 **SM**（Streaming Multiprocessor）微架构，涵盖底层优化的工程权衡与集群能效、编译管线与工具生态、GPU ISA 演进谱系、PTX 与 SASS 映射、SIMT 独立线程调度、128-bit 定长指令编码、Sub-Core 执行管线与 Uniform 标量数据通路、指令吞吐瓶颈、Little's Law 停顿分析，以及基于 `gelu_forward` 与 L2 侧感知内存拷贝的高级调优案例。

---

## 一、课程动机：为什么要研究 SASS 与 GPU 微架构

### Slide 01 · 封面：SASS 与 GPU 微架构导论

![Slide 01：SASS 与 GPU 微架构导论](/assets/slides/lecture-037/slide-01.jpg)

- **主标题**：SASS 与 GPU 微架构导论（Introduction to SASS & GPU Microarchitecture）
- **副标题**：（亦称：当烦人的监管机构不批准你建造“戴森球”为 GPU 集群供电时的高级优化指南）
- **主讲人与日期**：Arun Demeure，2024 年 11 月 23 日

---

### Slide 02 · 盲人摸象与 GPU：开源汇编器现状与学习意义

![Slide 02：盲人摸象与 GPU](/assets/slides/lecture-037/slide-02.jpg)

- **标题**：盲人摸象与 GPU（The Blind Men & The GPU）
- **核心问题与论述**：
  - 一款芯片究竟需要多成功，才会有人为它开发一款开源汇编器？
  - 事实证明，营收似乎必须**严格低于** 1000 亿美元才行！历史上绝大多数 GPU 都有开源汇编器，唯独 H100 SASS 至今没有。
  - **既然无法直接修改 GPU 汇编，研究它的意义何在？**
  - **既然无法直接修改自己的 DNA，理解它的意义又何在？**
- **图示说明**：右侧插图描绘了三名蒙住双眼的工程师手持工具分别探查一块 NVIDIA GPU 的不同局部，借“盲人摸象”典故隐喻：若缺乏对底层 SASS 与硬件微架构的全局认知，性能调优只能停留在片面猜测。

---

### Slide 03 · 优秀编译器击败普通程序员

![Slide 03：优秀编译器击败普通程序员](/assets/slides/lecture-037/slide-03.jpg)

- **标题**：优秀的编译器能击败普通程序员……（Great compilers beat average programmers…）
- **图表说明（性能 vs. 投入时间）**：
  - 横轴为**投入时间**（Time invested），纵轴为**性能**（Performance），图中对比了三种编程抽象层级的收益曲线：
    - **Triton（黄色曲线）**：极少的时间投入即可迅速获得较高性能，但在中后期较早进入平台期。
    - **CUDA（蓝色曲线）**：前期起步慢于 Triton，随投入时间增加稳步攀升，并在较高投入后反超 Triton。
    - **SASS（绿色曲线）**：在绝大多数时间投入区间内性能极低（工程门槛与开发成本极高），只有在投入极其庞大的时间后才陡然拉升，于最右端略微超过 CUDA。
- **引用来源**：Philippe Tillet（OpenAI），*Block-based GPU Programming with Triton*，视频链接：[https://www.youtube.com/watch?v=v_q2JTIqE20](https://www.youtube.com/watch?v=v_q2JTIqE20)

---

### Slide 04 · 但顶尖程序员能够驯服编译器

![Slide 04：但顶尖程序员能够驯服编译器](/assets/slides/lecture-037/slide-04.jpg)

- **标题**：优秀的编译器能击败普通程序员……但顶尖的程序员能让编译器听命于己（… but great programmers bend compilers to their will.）
- **图表说明（在 Slide 03 曲线基础上新增两条分叉）**：
  - 从蓝色 **CUDA** 曲线分叉出两条截然不同的路径：
    - **亮绿色上行曲线（针对 SASS 与 GPU 硬件优化的 CUDA + PTX）**：借助对底层硬件和 SASS 的理解，以远低于手写汇编的时间投入迅速超越 Triton，并逼近甚至达到手写 SASS 的性能上限。
    - **红色下行曲线（不理解 SASS 与 GPU 硬件的 CUDA）**：性能增长很快趋于平缓，最终甚至无法达到 Triton 的水平。
- **核心结论**：
  - 你不需要直接手写汇编！
  - 你“只需要”写出能够生成高效 SASS 的 CUDA（或 PTX / CUTLASS / MLIR / Triton）代码。

---

### Slide 05 · 迭代时间优先于单纯性能

![Slide 05：迭代时间优先于单纯性能](/assets/slides/lecture-037/slide-05.jpg)

- **标题**：迭代时间 > 性能（Iteration Time > Performance）
- **副标题**：
  - 在科研中，性能实际上只是影响研究员迭代时间的众多因素之一。
  - 在生产中，性能实际上也只是影响终端用户迭代时间的众多因素之一。
- **核心要点**：
  - **`modded-nanogpt` 对比 `llm.c`**：
    - 如果在 `llm.c` 中实验这些新想法，耗时本会更长。
    - 底层优化方面大概率仍有提升空间！
    - 颇具讽刺意味的是，`torch.compile` 的编译耗时甚至超过了训练运行本身（?!）。
    - 待办事项：在 H100/H200 上对 `modded-nanogpt` 做性能剖析（profiling）:)
  - **吞吐量之所以重要，正是因为它影响延迟！**
    - 对于耗时约 2 个月的预训练任务，提升约 10% 性能即可节省约 1 周的迭代时间。
    - 你当然总是可以多等一会儿让训练跑完（虽然你不会这么选，但理论上可以）。
    - PyTorch、Triton 等框架开发效率极高，也因此很可能会继续占据主导地位。
  - **部分底层优化实现简单且维护成本低，你只是需要知道它们是可行的。**
    - 但依然必须先优化算法与大 $O$ 复杂度（例如 FlashAttention！）。
    - 这对编译器工程师尤为关键（能让所有人的工作更轻松——除了试图击败 PyTorch 的我之外）。
    - 理解硬件同样有助于你读懂 Nsight Compute 对 Triton/PyTorch 算子的剖析结果。
  - **超大规模训练任务与超大规模云厂商（hyperscaler）推理，是否存在极致优化的潜力？**
    - 对如今的超大规模云厂商而言，$O(N)$ 已经不再是正确的衡量指标……
- **右图说明（Scaling up the NanoGPT (124M) speedrun）**：
  - 横轴为训练 token 数（`Training tokens`，从 `0.0` 到 `1.0e10`），纵轴为 FineWeb 验证集损失（`FineWeb val loss`，从 `2.8` 到 `4.2`）。
  - 对比了 124M 与 1.5B 两种参数规模下的三条曲线：`llm.c baseline`、`+Speedrun tweaks`、`+Speedrun tweaks & Muon`。结果显示，算法与优化器改进（如 Muon 与 speedrun 调优技巧）在两种规模下均显著加速了验证损失下降，印证了快速实验迭代的巨大价值。

---

### Slide 06 · 按核反应堆度量的能效优化：$O(\text{NR})$

![Slide 06：按核反应堆度量的能效优化](/assets/slides/lecture-037/slide-06.jpg)

- **标题**：$O(\text{NR})$ —— 按核反应堆度量的优化（Optimisation per Nuclear Reactor）
- **能耗账本与换算**：
  - 假设每座小型模块化核反应堆（SMR）输出功率约为 50 MW：
    - Kairos 每座反应堆约 75 MW（Google 计划在 2035 年前采购 6 至 7 座）。
    - Oklo Aurora 为 15 MW 至 50 MW。
  - **10 万卡 H100 集群** = 仅 GPU 功耗即达 70 MW（例如 xAI Colossus 第一期）：
    - 功耗降低 1% = 0.7 MW $\approx$ **1.4% 座核反应堆**。
  - **10 万颗 GB200**：单台 NVL72 机柜功耗为 132 kW $\rightarrow$ 仅计算部分就高达 183 MW！
    - 同等功耗下性能提升 +1% $\approx$ **2% 座核反应堆**。
  - 等等，NVIDIA 到底要卖出多少块 GPU 来着？！（“CEO 算数”风格！）
    - 目前每季度营收约 375 亿美元，假设 Blackwell 整个生命周期营收超过 2000 亿美元。
    - 每台 NVL72 约 300 万美元 $\rightarrow$ 6.7 万台以上 NVL72 / 相当于 500 万颗以上 GB200。
  - **全球总功耗超过 10 吉瓦（保守估计?!）**
  - **核心公式**：
    $$1\%\ \text{Perf/W} = 2\ \text{座小型核反应堆（Small Nuclear Reactors）}$$
- **右图与底部注记**：配图将核电站冷却塔与成排 NVIDIA GPU 机柜并置，底部注记写道：“高级优化确实维护成本高昂，但核反应堆的维护成本同样如此。”

---

### Slide 07 · 更重要的是……这很有趣！

![Slide 07：更重要的是这很有趣](/assets/slides/lecture-037/slide-07.jpg)

- **标题**：但更重要的是……这很有趣！（But more importantly… it’s fun!）
- **副标题**：而且能帮你建立底层直觉，希望借此让你在性能剖析器（profiler）里花费**更少**的时间。
- **正文要点**：
  - 高级优化可能带来强烈的多巴胺刺激以及成瘾风险。
    - 常见症状包括：
      - 过早优化（Premature optimisation）
      - 彻底丧失时间观念
      - **成为一名 GPU 忍者（GPU Ninja）**
  - 但也可能导致非自愿的“多巴胺戒断”……
    - 写出高性能代码最快的方法，往往是从一份已经极快的代码开始改 :(
    - 许多优化尝试会失败，或者耗时远超预期，这都很正常！（希望如此）
  - 本次分享无法面面俱到，但希望能足以带你入门！
    - Tensor Core 以及 TMA / DSMEM 等内容各自都是完全独立的庞大专题。
    - 附录与幻灯片中收录了多篇演讲与论文参考资料。
    - 但归根结底，真正学会这些知识的唯一方式就是亲自上手实践！
- **右图说明**：右侧配图为一名头部是芯片封装、身披电路铠甲的赛博朋克“GPU 忍者”形象。

---

## 二、SASS 编译链路、工具生态与 ISA 演进

### Slide 08 · 生成 SASS：逐层拆解黑盒

![Slide 08：生成 SASS 编译链路](/assets/slides/lecture-037/slide-08.jpg)

- **标题**：生成 SASS（Generating SASS）
- **副标题**：一次拆解一个黑盒（One black box at a time）
- **编译与代码生成架构图解析**：
  - 顶层入口为 **PyTorch**，向下分出三条主路径：
    1. **左侧（Triton 路径）**：`PyTorch` $\rightarrow$ `Triton` $\rightarrow$ `MLIR`（`NVVM/NVGPU/etc.`，为 LLVM 输出 NVPTX）$\rightarrow$ `PTX`；同时 `Triton` 另有一条虚线箭头指向 `PTX`。
    2. **中间（CUDA C++ 路径）**：`PyTorch` $\rightarrow$ `CUDA C++`（绿色圆柱：NVIDIA 官方规范，支持“内联 PTX”），经由两个前端之一生成 `PTX`：
       - `NVCC`（黄色方框：NVIDIA 官方 `CUDA -> PTX` 编译器）
       - `clang`（基于 LLVM 的 `CUDA -> PTX` 编译器）
    3. **右侧（专有数学库路径）**：`PyTorch` $\rightarrow$ `cuBLAS/cuDNN/etc.`（黄色方框：NVIDIA 专有库，标注“极不可能是手写 SASS*”），以实线指向 `PTX`，并附带一条虚线直指底层的 `SASS`。
  - 中间枢纽为 **`PTX`**（绿色圆柱：NVIDIA 中间表示，面向 GPU 但具备前向兼容性）。
  - 底层由三个分支汇入最终机器码 **`SASS`**（绿色圆柱：NVIDIA GPU 汇编，每一代架构都会变化）：
    - 中间主力：`PTX` $\rightarrow$ `ptxas`（黄色方框：NVIDIA `PTX -> SASS` 优化型“后端编译器”）$\rightarrow$ `SASS`。
    - 左侧：`NVK`（开源 Vulkan 驱动，仅限消费级 GPU）$\rightarrow$ `SASS`。
    - 右侧：`Open Source Assemblers`（开源汇编器，覆盖除 H100 以外几乎所有 GPU，注：“但 CuAssembler 或许可以扩展支持？”）$\rightarrow$ `SASS`。

---

### Slide 09 · 汇编器与相关工具清单

![Slide 09：汇编器与相关工具清单](/assets/slides/lecture-037/slide-09.jpg)

- **标题**：汇编器与相关工具清单（List of assemblers & related tools）
- **副标题**：你大概永远不会真正用到它们中的任何一个，但它们的存在本身就很酷！
- **开源汇编器**：
  - **CuAssembler**：目前最新的一代开源汇编器，支持从 Pascal 到 Ampere 的全部架构；理论上极为灵活，但由于 Hopper 引入了 `desc[...]` 等新特性且项目已不再活跃维护，无法在 Hopper/H100 上开箱即用。
  - **maxas（Scott Gray 开发）**：引用最广泛、最完整的开源汇编器（支持 Maxwell / Pascal）。由 Scott Gray 用 Perl 编写，旨在击败 NVIDIA 自家的 SGEMM 内核（其 *SGEMM 优化全流程指南* 包含大量宝贵知识，但需注意并非全部适用于 Volta 及以后架构）。他后来在加入 OpenAI 之前还推出了高效的 Winograd 卷积内核。其手写内核似乎仅在部分矩阵尺寸上更优，而非全面胜出，这也凸显了直接手写 SASS 的极高难度。
  - **cudasm / decuda（面向 G80）**：史上首个 SASS 汇编器（同时也是在 NVIDIA 官方发布 `cuobjdump` 之前的首个反汇编器！）。
  - **GitHub 上的其他汇编器**：`TuringAs`、`KeplerAs`、`AsFermi` 等……
- **其他并非汇编器但非常有意思的工具**：
  - **nv_isa_solver**：一款深入剖析并文档化 H100 / Ada 指令编码的解析器（后文将进一步讨论！）。
  - **DocumentSASS**：巧妙的“中间人（man in the middle）”工具，通过拦截 `nvdisasm` 内部字符串提取指令延迟等信息。
  - **NVBit**：NVIDIA 官方工具，能够拦截 SASS 并允许用 PTX/CUDA 代码进行替换插桩（但不能替换为自定义 SASS！）——非常适用于深度调试，例如捕获完整内存访问轨迹（据悉 NVIDIA 在 Nsight Compute 中对内存 Bank 冲突的剖析正是基于类似原理，而非单纯依赖硬件计数器！）。

---

### Slide 10 · 谁才是真正的 SASS？CISC、RISC 与 SIMT 演进谱系

![Slide 10：GPU ISA 完整演进谱系](/assets/slides/lecture-037/slide-10.jpg)

- **标题**：谁才是真正的 SASS，请起立？（Will the real SASS please stand up?）
- **副标题**：一段关于 ~~爱~~ **CISC** 与 **RISC** ~~背叛~~ 的故事（以及一路上结交的 ~~朋友~~ **各种 SIMT 变体**）
- **架构演进谱系图完整转录**：

#### NVIDIA 三大演进支线

| 架构世代 | 计算能力与代表芯片 | 图中标注核心特性 |
| :--- | :--- | :--- |
| **Tesla**（绿色，第一支线起点） | SM1.0（G80，2006） | 32-wide SIMT 标量 CISC；革命性架构；首次引入 Shared Memory |
| $\downarrow$ **Tesla+** | SM1.3（GT200，2008） | 聚焦 HPC，包括 FP64 / RNE（最近偶数舍入）等 |
| **Fermi**（绿色，第二支线起点） | SM2.0（GF100，2010） | 全新 ISA（整体偏 RISC）；聚焦 HPC |
| $\downarrow$ **Kepler** | SM3.0（GK100，2012） | 基于软件的静态调度*；ISA 编码大改；能效比“没那么差了” |
| $\downarrow$ **Maxwell** | SM5.0（GM107，2014） | 寄存器缓存（`.reuse`）；惊人的能效表现 |
| $\downarrow$ **Pascal**（灰色） | SM6.0（GP100，2016） | 增量演进（FP16 等） |
| **Volta**（绿色，第三支线起点） | SM7.0（V100，2017） | 全新 ISA（整体偏 RISC）与微架构；全新 Volta SIMT 控制流设计；聚焦 AI 与 HPC：引入 Tensor Core 等 |
| $\downarrow$ **Turing** | SM7.5（TU102，2018） | Uniform 寄存器与标量数据通路；聚焦图形：光线追踪等 |
| $\downarrow$ **Ampere** | SM8.0（GA100，2020） | 异步加载、规约指令等；分离式 L2（Split L2）与更快的 Tensor Core（对软件近乎透明） |
| $\swarrow$ **Ada**（灰色） | SM8.9（AD102，2022） | 增量演进（FP8 等） |
| $\searrow$ **Hopper**（黄色） | SM9.0（H100，2022） | TMA、WGMMA、DSMEM 等；自 Volta 以来最大的范式转变；通过 `LDC` 加载常量 $\Rightarrow$ 100% RISC ISA？但如今 RISC 还是 CISC 已经是我们最不需要担心的问题了！ |

#### AMD 两大演进支线

| 架构世代 | 图中标注核心特性 |
| :--- | :--- |
| **AMD R600（2007）**（红色） | 近似 SIMT，但采用带 ALU 子句（ALU Clauses）的 VLIW 架构 |
| $\downarrow$ **AMD RV770 / RV870 等** | 巨大的增量效率提升 |
| **AMD GCN（2012）**（红色） | 近似 SIMT、近似 RISC、64-wide 标量架构；独特的“标量管线（Scalar Pipeline）”指令；在控制流与 uniform 处理上迥异（!）；使用 `S_BRANCH`、`G_FORK` 保障前向进度（forward progress）（?） |
| $\swarrow$ **AMD CDNA（2020+）** | 聚焦 HPC 与 AI；新增矩阵指令等；保持 64-wide 并保留 `G_FORK` |
| $\searrow$ **AMD RDNA（2019+）**（黄色） | 聚焦图形；重大的 ISA 与微架构变革；改为 32-wide 但移除了 `G_FORK` |
| $\downarrow$ **AMD UDNA（未来）** | 由 CDNA 与 RDNA 重新汇合，统一 AI / HPC / 消费级微架构 |

---

### Slide 11 · 聚焦主线：Volta 至 Hopper 的现代 SASS 谱系

![Slide 11：Volta 至 Hopper 主线演进](/assets/slides/lecture-037/slide-11.jpg)

- **标题**：谁才是真正的 SASS，请起立？（Will the real SASS please stand up?）
- **副标题**：如果你足够“幸运”，你只需要关心 Hopper（以及未来的 Blackwell）。
- **精简演进图解析**：从 Slide 10 中仅抽出当前 AI 计算最核心的现代主线：
  - **Volta SM7.0（V100，2017）**：全新 ISA 与 SM 架构；全新 SIMT 控制流风格；Tensor Core 及更多特性。
  - $\downarrow$ **Turing SM7.5（TU102，2018）**：引入 Uniform 寄存器与数据通路。
  - $\downarrow$ **Ampere SM8.0（GA100，2020）**：引入异步加载（Asynchronous Loads）与硬件规约（Reductions）。
  - $\swarrow$ **Ada SM8.9（AD102，2022）**：增量升级（FP8 等）。
  - $\searrow$ **Hopper SM9.0（H100，2022）**：TMA、WGMMA、DSMEM 等；常量统一经由 `LDC` 加载（不再支持指令内联常量操作数）。

---

## 三、PTX 与 SASS 实战对照、SIMT 调度与剖析工具

### Slide 12 · 查看 PTX 与 SASS：Godbolt / Nsight Compute / cuobjdump

![Slide 12：查看 PTX 与 SASS 工具](/assets/slides/lecture-037/slide-12.jpg)

- **标题**：查看 PTX 与 SASS（Looking at PTX & SASS）
- **副标题**：Godbolt / Nsight Compute / `cuobjdump`
- **本节演示大纲**：
  - **现场演示（Live Demo）**
  - 针对一个简单的 ReLU 内核，对比并讲解其在 H100 与 V100 上的 PTX 与 SASS。
  - 浏览相关工具的用户界面，以及 NVIDIA 官方二进制工具（CUDA Binary Utilities）参考文档页面。

---

### Slide 13 · 简单场景下 PTX 近似等价于 SASS

![Slide 13：简单场景下 PTX 近似等价于 SASS](/assets/slides/lecture-037/slide-13.jpg)

- **标题**：在简单场景下 $\text{PTX} \approx \text{SASS}$（PTX ~= SASS for trivial cases）
- **副标题**：内联 PTX（有时候）是你的好朋友（Inline PTX is (sometimes) your friend）
- **本节演示大纲**：
  - **现场演示**：整数加法（Integer addition）。
  - **现场演示**：A100 硬件规约指令（A100 reduction instructions）。

---

### Slide 14 · 但 PTX 不等于 SASS

![Slide 14：但 PTX 不等于 SASS](/assets/slides/lecture-037/slide-14.jpg)

- **标题**：但 $\text{PTX} \neq \text{SASS}$（But PTX != SASS）
- **副标题**：如果不去检查，低效的 SASS 可能会在不知不觉中给你当头一棒！
- **演示案例与底层原因**：
  - **现场演示**：多个整数的连加（Integer addition of multiple numbers）。
  - **案例分析**：H100 上的 INT4 矩阵乘法（H100 INT4 Matrix Multiplication）。
  - **为什么 PTX 与 SASS 差异显著**：
    - 前向兼容（Forward compatibility）极其困难！
    - 后端编译器内藏大量并不直观的底层优化（以及硬件 Bug 的软件绕过方案？）。
    - 如果 GPU 必须一直兼容旧的底层汇编指令集，其硬件效率会**大幅**下降！（说的就是你，x86）

---

### Slide 15 · 控制远距离编译器优化以简化性能分析

![Slide 15：控制远距离编译器优化](/assets/slides/lecture-037/slide-15.jpg)

- **标题**：控制远距离编译器优化（Controlling Long-Distance Optimisation）
- **副标题**：以实现更简洁（且真正有用）的性能分析
- **本节演示大纲**：
  - **使用 Godbolt 进行现场演示**
  - 关键控制手段：`nanosleep`、`noinline`、`launch_bounds` 等（用于隔离局部代码段、抑制编译器跨区域重排或激进内联，并约束寄存器上限与占用率，从而精准观察目标 SASS 生成情况）。

---

### Slide 16 · GPU 的核心：SIMT 与 Volta 独立线程调度

![Slide 16：SIMT 与 Volta 独立线程调度](/assets/slides/lecture-037/slide-16.jpg)

- **标题**：GPU 的核心：SIMT（The core of the GPU: SIMT）
- **副标题**：Volta 的独立线程调度（Independent Thread Scheduling）——以及为什么你大概率不必在意它？
- **正文要点**：
  - **现场演示**：
    - `SETP` 与谓词执行（Predication）
    - `BSSY`、`BRA`、`BSYNC`（分支同步点压栈、跳转与汇聚同步）
    - `BREAK`、`BMOV`、`B2R`（跳出同步屏障、屏障寄存器搬移与读回通用寄存器）
  - 如需更多深入背景资料，请参考 Olivier Giroux 的 GTC 演讲：*“Synchronisation is bad, but if you must… (S9329)”*。
- **底部双图解析**：
  - **左图（Pre-Volta vs. Volta Warp 调度状态对比）**：
    - **Pre-Volta**：整个 32 线程 Warp 共享唯一一个程序计数器与调用栈（`Program Counter (PC) and Stack (S)`）。
    - **Volta**：引入硬件**汇聚优化器**（`Convergence Optimizer`），同时为 32 线程 Warp 中的**每一个线程**独立维护各自的 `PC, S`（实现独立线程调度）。
  - **右图（分支分叉与交错执行示例）**：
    ```cpp
    if (threadIdx.x < 4) {
        A;
        B;
    } else {
        X;
        Y;
    }
    Z;
    __syncwarp();
    ```
    时间轴示意图展示了线程组在 `diverge` 处分叉后，按 `A;` $\rightarrow$ `X;` $\rightarrow$ `B;` $\rightarrow$ `Y;` $\rightarrow$ 两组各自执行 `Z;` 的交错顺序推进，最后在 `__syncwarp()`（`sync`）处重新汇聚。
- **讲者特别警示（右下角注释）**：
  - 第二张图具有潜在误导性，因为它**并非典型情况**。（在常规执行中，单个线程的 `A` 和 `B` 通常会连续执行，除非两者之间发生了特殊事件，例如原子操作或同步原语等。）

---

### Slide 17 · 使用 Nsight Compute 剖析：SASS 并非全部真相

![Slide 17：使用 Nsight Compute 剖析](/assets/slides/lecture-037/slide-17.jpg)

- **标题**：使用 Nsight Compute 进行性能剖析（Profiling with Nsight Compute）
- **副标题**：单看 SASS 并不能看到全部真相！（SASS doesn’t show everything!）
- **本节演示大纲**：
  - **现场演示（Live Demo）**
  - **示例 1**：连续寄存器的向量读写 $\Rightarrow$ 借助寄存器活跃度与读写分析工具（liveness/rw tool，例如 Nsight Compute Source 视图中的寄存器活跃度矩阵）。
  - **示例 2**：长延迟指令的依赖会被合并（merged）$\Rightarrow$ 停顿（stalls）仅出现在部分读取指令上。

---

### Slide 18 · Volta 与 Hopper 的 128-bit 定长 ISA 编码

![Slide 18：Volta 与 Hopper 128-bit 定长 ISA 编码](/assets/slides/lecture-037/slide-18.jpg)

- **标题**：Volta 与 Hopper ISA 编码（Volta & Hopper ISA Encoding）
- **副标题**：128-bit 定长编码（出奇地简单，且代码密度很低！）
- **核心要点**：
  - **128-bit 定长编码**（与 CPU 乃至其他厂商的 GPU 相比，代码密度非常低，但部分代价由极其激进的指令预取所抵消）。
  - Volta ISA 最早由著名论文 *“Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking”*（通过微基准测试剖析 NVIDIA Volta GPU 架构）系统分析。
  - 下方引用的论文 *“Optimizing Batched Winograd Convolution on GPUs”*（PPoPP '20，Da Yan、Wei Wang、Xiaowen Chu）中给出了一张非常直观的 Volta / Turing ISA 编码可视化图。
  - Kuter Dinel 开发的优秀工具 **`nv_isa_solver`** 是首份全面详尽记录 H100 ISA（含各类边界情况）的公开文档：[https://github.com/kuterd/nv_isa_solver](https://github.com/kuterd/nv_isa_solver)
- **上图解析（PPoPP '20 Figure 6：Volta 与 Turing 128-bit 指令位域布局，白色区域未用并补 0）**：

| 位域范围（Bit Range） | 字段名称 | 位宽 | 作用说明 |
| :--- | :--- | :--- | :--- |
| `127..96` | `Immediate / Constant / Source register 1 (rs1)` | 32 bit | 立即数、常量地址或源寄存器 1 |
| `95..88` | `Source register 0 (rs0)` | 8 bit | 源寄存器 0 索引 |
| `87..80` | `Destination register (rd)` | 8 bit | 目标寄存器索引 |
| `79..76` | `Pred mask` | 4 bit | 谓词寄存器与取反掩码 |
| `75..64` | `Opcode` | 12 bit | 操作码 |
| `61..58` | `Reuse` | 4 bit | 操作数寄存器缓存复用标志（`.reuse`） |
| `57..52` | `Barrier mask` | 6 bit | 依赖屏障等待掩码（等待对应计分板屏障就绪） |
| `51..49` | `Read barrier` | 3 bit | 分配的读屏障编号 |
| `48..46` | `Write barrier` | 3 bit | 分配的写屏障编号 |
| `45` | `Y` | 1 bit | Yield 标志位（提示调度器让出当前 Warp） |
| `44..41` | `Stalls` | 4 bit | 静态停顿计数（0–15 周期） |
| `26..0` | `Flags / Source register 2 (rs2)` | 27 bit | 指令修饰标志位与源寄存器 2 |

- **下图解析（`nv_isa_solver` 对 `FFMA` 指令的解码视图）**：
  - 示例模板：`FFMA R, R, c[INT_IMM][INT_IMM], R`，槽位注释 `WRITE R (1 slots)  READ R (1 slots)  READ R (1 slots)`。
  - 提炼指令：`@P0 FFMA R0, R0, c[0x0][0x0], R0;`（键名 `FFMA_R_R_c[][]_R`）。
  - 逐位映射表完整标注了 `predicate`、`operand 0` 至 `operand 4`、修饰符组（`Modifier Group 1`：`00` 默认、`01 .RM`、`10 .RP`、`11 .RZ`）以及调度控制域 `stalls`、`r-bar`、`w-bar`、`b-mask`、`reuse`。

---

## 四、深入 SM 微架构、管线与指令吞吐

### Slide 19 · 不要轻信关于 GPU 的一切二手资料

![Slide 19：不要轻信关于 GPU 的一切资料](/assets/slides/lecture-037/slide-19.jpg)

- **标题**：不要轻信你读到的所有 GPU 资料（Don’t trust everything you read about GPUs）
- **副标题**：（不过 NVIDIA 官方开发者论坛质量相当不错）
- **正文要点**：
  - 关于 NVIDIA GPU 有大量非常优秀的官方及非官方演讲、论文和论坛帖子（**详见附录**）。
  - 但是……在存在如此多复杂变量的情况下，任何第三方都不可能把所有硬件细节全部还原正确。
  - 即便是内部硬件规范也只是**尽力**做到完全准确，世上从来没有既全面又完美无瑕的文档 :(
- **左侧自注与下方 GPC 存储层次图解析**：
  - 讲者自注：“我自己试着画的 GPC 存储层次图：（同样也是错的！例如 H100 的 TPC 是按行和列排布的）（你大概根本不需要关心这些细节）（3 KiB 的 `L0 I$` 美就美在它对你写代码毫无关系！）”
  - 图中并列对比了讲者绘制的 **V100 GPC（左）** 与 **H100 GPC（右）** 结构：
    - 顶部为 **L2 缓存接口**（仅使用物理地址，128 B 缓存行，32 B Sector）$\rightarrow$ **MMU**（虚拟地址到物理地址映射，每次 MMU 缺失预取 16 个 2 MB 大页，总覆盖约 8192 MB = $256 \times 32\ \text{MB}$）$\rightarrow$ **128 KB 指令与常量 L1.5 缓存**（256 B 缓存行及激进预取）。
    - 下方为串联的 `TPC 0`、`TPC 1 to X-1`、`TPC X`（图中附注：每个 GPC 包含多“列”TPC，即 $C$ 列 $\times$ $X$ 个 TPC，位于列更深处的 SM/TPC 访问全局 L2 的延迟高出 20+ 周期）。
    - 每个 TPC 内含 2 个 SM（各自含 4 个 Sub-Core 0–3）：左图 V100 为每 SM 128 KB L1、每 TPC 12 KB 指令 L1、每 Sub-Core 3 KiB `L0 I$` 与 2 KiB `Constant L0`；右图 H100 为每 SM 256 KB L1、每 TPC 32 KB 指令 L1、每 Sub-Core 3 KiB `L0 I$`。

---

### Slide 20 · 尝试深挖硬件：Hopper H100 全芯片架构

![Slide 20：Hopper H100 全芯片架构](/assets/slides/lecture-037/slide-20.jpg)

- **标题**：让我们尝试往深处挖一挖……（Let’s try to dig deep…）
- **出处链接**：[http://hc34.hotchips.org/assets/program/conference/day1/GPU%20HPC/HC2022.NVIDIA.Choquette.vfinal01.pdf](http://hc34.hotchips.org/assets/program/conference/day1/GPU%20HPC/HC2022.NVIDIA.Choquette.vfinal01.pdf)
- **讲者评注**：遗憾的是，随着时间推移，NVIDIA 在 Hot Chips 上的报告越来越偏向系统级架构，而我们需要继续深入到 SM 内部……
- **附图内容（HOPPER H100 TENSOR CORE GPU，800 亿晶体管，TSMC 4N 工艺）**：
  - 芯片俯视框图清晰展示了上下两排 GPC/SM 阵列与中央被横向拆分为左右两半的蓝色 L2 缓存，四周标注了四大核心特性：
    - **右上**：第 2 代多实例 GPU（MIG）、机密计算（Confidential Computing）、PCIe Gen5。
    - **右中**：全新存储子系统、全球首款 HBM3 DRAM、更大容量的 50 MB L2 缓存。
    - **左下**：132 个 SM 且每时钟周期性能翻倍（2x Performance per Clock）、第 4 代 Tensor Core、线程块簇（Thread Block Clusters）。
    - **右下**：第 4 代 NVLink（总带宽 900 GB/s）、新增 SHARP 支持、NVLink Network。

---

### Slide 21 · 继续深入：Hopper SM 内部结构

![Slide 21：Hopper SM 内部结构](/assets/slides/lecture-037/slide-21.jpg)

- **标题**：再深入一点……（Deeper…）
- **附图解析（NVIDIA Hopper SM 架构框图）**：
  - **顶层共享**：`L1 Instruction Cache`（L1 指令缓存）。
  - **4 个对称的 SM 子分区（SMSP / Sub-Core）**，每个子分区独立包含：
    - `L0 Instruction Cache`（L0 指令缓存）
    - `Warp Scheduler (32 thread/clk)`（Warp 调度器）
    - `Dispatch Unit (32 thread/clk)`（指令分派单元）
    - `Register File (16,384 x 32-bit)`（寄存器文件，每子分区 64 KB，整个 SM 合计 256 KB）
    - 算术与矩阵执行单元：16 个 `INT32` 单元、32 个 `FP32` 单元（两列各 16 个）、16 个 `FP64` 单元、1 个第 4 代 `Tensor Core`（整个 SM 共 4 个 Tensor Core）
    - 访存与特殊函数单元：8 个 `LD/ST`（加载/存储）单元、1 个 `SFU`（特殊函数单元，对应 `MUFU`）
  - **底层共享资源**：
    - `Tensor Memory Accelerator`（TMA，张量内存加速器）
    - `256 KB L1 Data Cache / Shared Memory`（256 KB 统一 L1 数据缓存 / 共享内存）
    - 4 个 `Tex`（纹理单元）

---

### Slide 22 · 好了，也许没必要挖那么深（PrefixRL 电路设计）

![Slide 22：PrefixRL 强化学习算术电路设计](/assets/slides/lecture-037/slide-22.jpg)

- **标题**：好了，也许没必要挖那么深！（Okay, maybe not that deep!）
- **出处链接**：[https://developer.nvidia.com/blog/designing-arithmetic-circuits-with-deep-reinforcement-learning/](https://developer.nvidia.com/blog/designing-arithmetic-circuits-with-deep-reinforcement-learning/)
- **引用博客正文翻译**：
  - “如果让 AI 学习设计这些电路会怎样？在 *PrefixRL: Optimization of Parallel Prefix Circuits using Deep Reinforcement Learning*（利用深度强化学习优化并行前缀电路）一文中，我们证明 AI 不仅能从零学会设计这些电路，而且 AI 设计的电路比最先进的电子设计自动化（EDA）工具设计的电路更小、更快。最新的 NVIDIA Hopper GPU 架构中包含了近 13,000 个由 AI 设计的电路实例。”
- **图示说明**：
  - **左图（Figure 1）**：对比 PrefixRL AI（左）与顶尖 EDA 工具（右）设计的 64 位加法器电路版图——在速度相同且功能完全等价的前提下，PrefixRL 设计的电路面积缩小高达 25%。
  - **右图**：展示了前缀网络拓扑结构以及 AI 设计电路在 Hopper 芯片上的物理分布。

---

### Slide 23 · Volta Hot Chips 报告：Sub-Core 微架构

![Slide 23：Volta Sub-Core 微架构](/assets/slides/lecture-037/slide-23.jpg)

- **标题**：Volta Hot Chips 报告（Volta Hot Chips Presentation）
- **出处链接**：[https://old.hotchips.org/wp-content/uploads/hc_archives/hc29/HC29.21-Monday-Pub/HC29.21.10-GPU-Gaming-Pub/HC29.21.132-Volta-Choquette-NVIDIA-Final3.pdf](https://old.hotchips.org/wp-content/uploads/hc_archives/hc29/HC29.21-Monday-Pub/HC29.21.10-GPU-Gaming-Pub/HC29.21.132-Volta-Choquette-NVIDIA-Final3.pdf)
- **讲者勘误备注**：（我认为 `MUFU` 实际上是通过独立的 MIO 指令队列访问的，且至少在后续架构设计中 `L1 I$` 是按 TPC 共享而非按 SM 共享的，但这张图已经足够接近真相！）
- **附图解析（Volta `SUB-CORE` 详细微架构）**：
  - **前端与调度**：外部 `L1 I$` 供入子核内的 `L0 I$`；顶部包含分支单元 `BRU`（1 Branch/clk）、`L0 I$` 与常量缓存 `Constant $`，共同服务于 `Warp Scheduler`（每周期发射 1 条 Warp 指令）。
  - **三条分派路径**：
    1. **Tensor Core**：每周期执行 2 个 $4 \times 4 \times 4$ 张量运算，直接与寄存器文件交互。
    2. **Math Dispatch Unit（1 Warp Inst/clk）**：将算术指令分派给 4 条数学管线——`FP64`（8 DFMA/clk）、`INT`（16/clk）、`FP32`（16 FFMA/clk）、`MUFU`（4/clk）——可同时让 2 条以上数据通路保持忙碌。
    3. **MIO Queue（Load/Store/TEX）**：将访存/纹理指令暂存，交由 `MIO Scheduler`（每 2 周期发射 1 条 Warp 指令）延后调度，通过 `MIO Datapath`（64 B/clk）与寄存器文件交换数据。
  - **寄存器文件（Register File）**：$512 \times 32\text{-threads} \times 32\text{-bits}$（即 64 KB）。
  - **右侧原片要点**：
    - Warp 调度器：每周期 1 条 Warp 指令；配套 `L0 I$` 与分支单元。
    - 数学分派单元：保持 2 条及以上数据通路忙碌。
    - MIO 指令队列：暂存指令以供后续调度。
    - 两个 $4 \times 4 \times 4$ Tensor Core。

---

### Slide 24 · Turing Hot Chips 报告：并发执行与 Sub-Core 管线演进

![Slide 24：Turing 并发执行与 Sub-Core 微架构](/assets/slides/lecture-037/slide-24.jpg)

- **标题**：Turing Hot Chips 报告（Turing Hot Chips Presentation）
- **出处链接**：[https://old.hotchips.org/hc31/HC31_2.12_NVIDIA_final.pdf](https://old.hotchips.org/hc31/HC31_2.12_NVIDIA_final.pdf)
- **讲者关键勘误与进阶提示**：
  - 准确但容易产生误导的一点：`IMAD`（32 位整数**乘**加）实际位于“FP”管线，而 FP32 的 `min/max` 却位于“INT”管线。
  - $\Longrightarrow$ 在地址计算密集型内核中，硬件可以将 `IADD` / `CMP` 等指令与 32 位 `IMAD` 并发发射。此外，在 H100 / GA102 中新增了一条“FMALite”管线，后文再展开……
- **左图解析（CONCURRENT EXECUTION，并发执行统计）**：
  - 柱状图统计了 7 款游戏（Battlefield 1、Far Cry 5、GTA V、RoTR、SoW、The Division、Witcher）及几何平均（GeoMean）下的 $(\text{INT} + \text{FP Instructions}) / \text{FP Instructions}$ 比值。
  - 底部亮绿色柱体代表 `FP PIPE`（基准 1.0），顶部深绿色柱体代表可并发的 `INT PIPE`。
  - 图注：“每 100 条 FP 管线指令，平均伴随 36 条 INT 管线指令（即 `iadd`、`select`、`fp min/max`、`compare` 等）。”
- **右图解析（Turing `Sub-Core` 微架构变化）**：
  - 相比 Volta，顶部新增了 **`URF`（2 kB，Uniform Register File）** 与 **`UDP`（1 Instr/2 clk，Uniform Datapath）**；分支单元变为 `BRU (1 branch/4 clk)`。
  - 左侧新增独立 `FP16 (32/clk)` 管线与 `Tensor Core (FP16/INT8/INT4 Tensor/4-8clk)`。
  - 中间 `Math Dispatch Unit (1 warp instr/clk)` 驱动 `FP32 (16/clk)`、`INT (16/clk)`、`MUFU (4/clk)`。
  - 右侧 `MIO Scheduler` 速率标注为 `1 warp instr/4 clk`，`Register File` 仍为 $512 \times 32\text{b} \times 32\text{ threads} = 64\text{ kB}$，`MIO Datapath` 为 `64 B/clk`。

---

### Slide 25 · Turing Uniform 寄存器与标量数据通路

![Slide 25：Turing Uniform 寄存器与标量数据通路](/assets/slides/lecture-037/slide-25.jpg)

- **标题**：Turing Uniform 寄存器（Turing Uniform Registers）
- **讲者顶部注记**：
  - 注意 `FSETP` 指令中的 `cx[UR20][0x64]`：在 Hopper 之前，NVIDIA 允许在算术指令中直接访问常量内存（例如内核参数）。
  - 如果该访问在缓存中未命中（cache miss），一条看似普通的“算术”指令可能需要等待 1000+ 个周期才能从 DRAM 返回！这种设计非常 CISC 化。
  - 到了 Hopper 架构，统一改用专门的 `LDC` 指令将常量内存加载到寄存器中。
- **嵌入原片内容（UNIFORM DATAPATH & REGISTER FILE）**：
  - **设计目标**：在保留独立线程调度（Independent Thread Scheduling）模型的前提下，消除多线程之间的冗余计算与冗余数据。
  - **当检测到 Warp 内一致（warp-uniform）数据时自动提升**：
    - 编译器 + 硬件协同辅助
    - 交由独立的数据通路（UDP）执行
    - 可视为“逆向向量化（Reverse vectorization）”
  - **实测收益案例**：在 *Forza MS7* 中配合 URF/UDP 启用 DX12 无绑定常量（bindless constants），实现了 **+12.7%** 的性能提升。
  - **左下角 SASS 代码片段**：
    ```sass
    UIADD3           UR13, UR9, 0x300001, URZ
    ULDC.64          UR20, [UR6 + 0x18], !UP7
    UIADD3           UR6, UR8, UR10, URZ
    UIADD3           UR8, UR9, 0x300002, URZ
    FSETP.NEU.FTZ.AND P1, PT, R15, cx[UR20][0x64], PT
    ULOP3.LUT        UR12, UR13, 0xffffff, URZ, 0xc0, !UP7
    ```
  - **右侧架构对比图**：
    - **TRADITIONAL SIMD/VECTOR（传统 SIMD/向量机）**：标量线程（`S`）控制并向右驱动 `SIMD/Vector lanes`（`V`），通过控制流生成向量执行掩码（Vector execution mask）。
    - **TURING SIMT**：由具备独立控制流的 SIMT 线程（可含灰色分叉线程）出发，反向将各线程一致的标量操作与数据向左提升至 `Uniform op/data` 通路执行。

---

### Slide 26 · Barrier：CUDA 中语义最过载的词汇？

![Slide 26：CUDA 中语义最过载的 Barrier](/assets/slides/lecture-037/slide-26.jpg)

- **标题**：Barrier：CUDA 中语义最过载的词？（Barrier: the most overloaded word in CUDA?）
- **副标题**：也许我们干脆改建一堵墙（wall）算了
- **正文要点**：
  - 长延迟指令的数据依赖是通过**读屏障与写屏障**（read and write "barriers"）管理的（未公开文档化、不会显示在常规 SASS 助记符中，且与下面其他“barrier”毫无关系！——对应上方再次展示的 Figure 6 指令编码中的 `Barrier mask`、`Read barrier`、`Write barrier` 位域）。
  - `__syncthreads()` 使用的是 `BAR`（Barrier Synchronisation）指令（在某些报告和其他 API 中也被统称为“一种 barrier”）。
  - TMA、异步拷贝（Asynchronous Copy）以及 Hopper Tensor Core 全都各自拥有一套互不相同的“barrier”与同步体系 :(
  - 诸如此类，不一而足……
- **下方表格完整转录（Table 6：异步拷贝支持的源/目标内存空间组合及完成机制；空白单元格表示不支持该组合）**：

| 目标内存空间（Destination） | 源内存空间（Source） | 异步拷贝（Asynchronous copy） | 批量异步拷贝（Bulk-asynchronous copy / TMA） |
| :--- | :--- | :--- | :--- |
| `Global` | `Global` | — | — |
| `Global` | `Shared::cta` | — | `Bulk async-group` |
| `Shared::cta` | `Global` | `Async-group`, `mbarrier` | `Mbarrier` |
| `Shared::cluster` | `Global` | — | `Mbarrier (multicast)` |
| `Shared::cta` | `Shared::cluster` | — | `Mbarrier` |
| `Shared::cta` | `Shared::cta` | — | — |

---

### Slide 27 · 指令吞吐率：每周期每 SMSP 仅发射 1 条指令的关键瓶颈

![Slide 27：原生算术指令吞吐率表](/assets/slides/lecture-037/slide-27.jpg)

- **标题**：指令吞吐率（Instruction Throughput）
- **副标题**：
  - NVIDIA 在这里透露的细节比平时多，但是……这些吞吐率彼此之间究竟怎么叠加？
  - **核心瓶颈**：每个 SMSP 每时钟周期只能发射 1 条指令（整个 SM 每周期共 4 条）！
- **表格完整转录（CUDA C++ Programming Guide 5.4.1 Arithmetic Instructions —— Table 4：各计算能力下每 SM 每时钟周期原生算术指令结果数）**：

| 原生算术指令类别 | 5.0, 5.2 | 5.3 | 6.0 | 6.1 | 6.2 | 7.x | 8.0 | 8.6 | 8.9 | 9.0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 16 位浮点加、乘、乘加（FP16 add, multiply, multiply-add） | N/A | 256 | 128 | 2 | 256 | 128 | $256^3$ | $256^3$ | 128 | 256 |
| 32 位浮点加、乘、乘加（FP32 add, multiply, multiply-add） | 128 | 128 | 64 | 128 | 128 | 64 | 64 | 128 | 128 | 128 |
| 64 位浮点加、乘、乘加（FP64 add, multiply, multiply-add） | 4 | 4 | 32 | 4 | 4 | $32^5$ | 32 | 2 | 2 | 64 |
| 32 位浮点倒数、倒数平方根、以 2 为底对数（`__log2f`）、以 2 为底指数（`exp2f`）、正弦（`__sinf`）、余弦（`__cosf`） | 32 | 32 | 16 | 32 | 32 | 16 | 16 | 16 | 16 | 16 |

- **底部出处与评注**：CUDA C++ 编程指南“5.4.1 Arithmetic Instructions”（在一片抽象编程模型文档的海洋中，难得透出一缕硬件微架构的曙光！），链接：[https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#arithmetic-instructions](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#arithmetic-instructions)

---

## 五、Warp 调度、Little's Law 与端到端高级优化案例

### Slide 28 · Warp 调度与依赖：理解 Nsight Compute 停顿与状态

![Slide 28：Warp 调度与依赖分析](/assets/slides/lecture-037/slide-28.jpg)

- **标题**：Warp 调度与依赖（Warp Scheduling & Dependencies）
- **副标题**：理解 Nsight Compute 中的 Warp 停顿原因与运行状态（Understanding Warp Stalls & States in Nsight Compute）
- **本节演示大纲**：
  - **现场演示（Live Demo）**
    - “这些指标到底都什么意思？！”（Nsight Compute 界面逐项解读）
    - NVIDIA 官方性能工具文档导览
    - *“2xFP16 or Die Trying”*：编译器工程师最痛恨的这一个小技巧（*如果时间允许的话*）

---

### Slide 29 · 为什么会停顿？Little's Law 与在途工作量

![Slide 29：Little's Law 与指令级并行示例](/assets/slides/lecture-037/slide-29.jpg)

- **标题**：为什么我们会发生停顿？Little's Law（Why do we stall? Little’s Law）
- **副标题**：要隐藏约 200 周期（L2）到约 1000 周期（远端 HBM）的访问延迟，需要海量“在途（in flight）”工作量！（ILP + TLP）
- **左图解析（以自动扶梯类比 Little's Law）**：
  - 扶梯参数：每 2 秒到达一级台阶（**带宽 Bandwidth** = $0.5\ \text{人/秒}$）；扶梯共 20 级台阶高（**延迟 Latency** = $40\ \text{秒}$）。
  - 如果扶梯上只有 1 个人在途（one person in flight）？实得吞吐带宽仅为 $1 / 40 = 0.025\ \text{人/秒}$。
  - 要打满带宽：需要每一级台阶到达时都有人站上去，也就是**需要 20 个人同时在途**。
  - **核心关系（Little's Law）**：
    $$\text{所需在途人数（并发度）} = \text{Bandwidth} \times \text{Latency}$$
- **右图解析（通过循环展开提升 ILP 与在途字节数）**：
  ```cpp
  __global__
  void kernel(const float * __restrict__ a,
              const float * __restrict__ b,
              float * __restrict__ c)
  {
      int tid = blockIdx.x * blockDim.x + threadIdx.x;
      int stride = blockDim.x * gridDim.x;

      #pragma unroll 2
      for (int i = 0; i < 2; i++) {
          const int idx = tid + i * stride;
          c[idx] += a[idx] * b[idx];
      }
  }
  ```
  展开并重排后的伪指令序列与对应在途访存量如下：
  - `load a[i1]`、`load b[i1]`、`load c[i1]`、`load a[i2]`、`load b[i2]` $\longrightarrow$ **20 bytes in-flight**（5 个 `float` 同时在途）
  - `fma c[i1], a[i1], b[i1]`、`store c[i1]`、`load c[i2]` $\longrightarrow$ **8 bytes in-flight**
  - `fma c[i2], a[i2], b[i2]`、`store c[i2]` $\longrightarrow$ **4 bytes in-flight**
- **底部推论（Arun's Corollary）**：
  - **Arun 推论**：作为中心极限定理（Central Limit Theorem）的一个间接推论，所有线程总会在某些时刻凑巧同时执行到内核中“最糟糕的那一段”…… :(

---

### Slide 30 · 高级优化实战：GELU、Perf/W 与 L2 侧感知内存拷贝

![Slide 30：高级优化实战 GELU 与 Perf/W](/assets/slides/lecture-037/slide-30.jpg)

- **标题**：高级优化：GELU 与 Perf/W（ADVANCED OPTIMISATION: GELU & Perf/W）
- **副标题**：我们（大概率）已经落后于原定进度了，所以我现在会默认大家具备更多前置背景知识……
- **实战议程**：
  - **逐元素操作（Element-wise operations）按理说只该受限于 DRAM 带宽……对吧？**
    1. `gelu_forward` 微基准测试与 `x128` / `Vec4` 向量化访存。
    2. 在 Nsight Compute 中剖析 `llm.c`（包含 SASS 级剖析）。
    3. `MUFU.TANH` 硬件指令与使用内联 PTX 的必要性。
    4. FMA 指令重排，以及编译器无法自动完成的优化。
    5. 为什么我们的 DRAM 带宽利用率依然低于 100%？！——一段关于 HBM、读操作与写操作的故事……
  - **全力以赴（Going all in）**：“L2 侧感知内存拷贝（L2 Side Aware Memcpy）”（以及面向 GELU / 逐元素算子的应用）。

---

### Slide 31 · 总结：软硬件协同优化永无止境

![Slide 31：总结与展望 Blackwell](/assets/slides/lecture-037/slide-31.jpg)

- **标题**：总结（Conclusion）
- **核心结语**：
  - 软硬件协同优化永无止境……直到硬件本身终结！（HW/SW co-optimisation never ends… until the HW does!）
  - 期待探索下一代 Blackwell 架构 :)（Looking forward to exploring Blackwell :)）
- **右图说明**：一名手提油灯的探索者踏上石阶，走近一座嵌有发光 GPU 芯片的神秘神殿大门，象征面向新一代架构的持续底层探索。

---

### Slide 32 · 附录

![Slide 32：附录分节页](/assets/slides/lecture-037/slide-32.jpg)

- **标题**：附录（Appendix）

---

### Slide 33 · GPU 微架构参考论文与演讲资料

![Slide 33：GPU 微架构参考论文与演讲资料](/assets/slides/lecture-037/slide-33.jpg)

- **标题**：GPU 微架构论文与演讲资料（GPU uArch Papers & Presentations）
- **副标题**：计划未来继续在这个页面补充更多参考链接 :)
- **资料汇总仓库链接**：[https://github.com/ademeure/ademeure.github.io/blob/master/NVIDIA-Microarchitecture-Sources.md](https://github.com/ademeure/ademeure.github.io/blob/master/NVIDIA-Microarchitecture-Sources.md)
