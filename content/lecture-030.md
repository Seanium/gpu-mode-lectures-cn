本讲为 GPU MODE Lecture 30（2024 年 10 月 6 日），由 TorchAO 核心贡献者 **Thien Tran**（`gau-nernst`）主讲，主题为 **量化训练（Quantized Training / Low-bit Training）**。内容逐页对应讲义 26 页幻灯片与配套实战 Notebook，系统展开低比特优化器、低比特仅权重训练与随机舍入、低比特混合精度矩阵乘、前反向三组 GEMM 的转置轴对齐问题，以及 BitNet 1.58-bit、Jetfire 等前沿低比特训练方案。

---

## 一、从后训练量化到分布式训练全景（Slides 01–05）

### Slide 01 · 封面：量化训练（或低比特训练）

![Slide 01：量化训练封面](/assets/slides/lecture-030/slide-01.jpg)

- **标题**：量化训练（Quantized training）
- **副标题**：或称低比特训练（or low-bit training）
- **主讲人与日期**：Thien Tran — 2024/10/06
- **主讲人社交账号**（左下角）：Discord `gau.nernst` / GitHub `gau-nernst`

---

### Slide 02 · 回顾：后训练量化（PTQ）

![Slide 02：回顾后训练量化 PTQ](/assets/slides/lecture-030/slide-02.jpg)

- **标题**：回顾 — 后训练量化（Recap – Post-training quantization, PTQ）
- **图示说明**：页面展示单一模块 **前向传播 / 推理**（Forward / Inference），列出推理阶段常见的三类 PTQ 量化范式：
  - **仅权重量化**（Weight-only）：仅将模型静态权重压缩至低比特（如 INT8 / INT4 / NF4）以减少显存占用与带宽压力，计算时反量化至高精度执行矩阵乘。
  - **动态激活–权重量化**（Dynamic act – weight quant）：权重预先量化，激活张量在推理运行时在线统计缩放因子并动态量化，直接送入低比特计算单元。
  - **静态激活–权重量化**（Static act – weight quant）：借助校准数据预先离线确定激活与权重的缩放因子，免去运行时的动态统计开销。

---

### Slide 03 · 训练全链路：前向、反向与优化器步

![Slide 03：训练全链路三个阶段](/assets/slides/lecture-030/slide-03.jpg)

- **标题**：训练（Training）
- **图示说明**：在 Slide 02 的推理模块之后，串联出完整的训练三阶段流水线：
  1. **前向传播 / 推理**（Forward / Inference，蓝色模块）：下方保留 PTQ 的三类量化方式（Weight-only、Dynamic act – weight quant、Static act – weight quant）作为参照。
  2. **反向传播**（Backward，橙色模块）：依据损失函数沿计算图反向计算激活梯度与权重梯度。
  3. **优化器更新步**（Optimizer step，绿色模块）：结合梯度与优化器状态更新模型参数。

相比仅涉及前向计算的推理，量化训练必须同时考虑反向梯度传播的数值稳定性以及优化器状态更新的精度需求。

---

### Slide 04 · 分布式训练：集合通信与显存占用时序

![Slide 04：分布式训练通信与显存时序图](/assets/slides/lecture-030/slide-04.jpg)

- **标题**：分布式训练（Training (distributed)）
- **图示说明**：在三阶段流水线上方加入 **分布式集合通信**（Distributed collectives），下方绘制整个训练步内的显存占用（HBM Footprint）随时间演化的堆叠剖面图：
  - **集合通信位置**：
    - 注入 **前向传播**（Forward / Inference）的分布式集合通信（浅蓝框，例如 FSDP 的 All-Gather 权重汇聚或张量并行通信）。
    - 注入 **反向传播**（Backward）的分布式集合通信（浅橙框，例如 Reduce-Scatter 或 All-Reduce 梯度同步）。
  - **显存占用层次**（自下而上）：
    1. **优化器状态**（Optimizer state，浅蓝矩形）：全程常驻显存，在常规 Adam 训练中占据最大比例。
    2. **模型参数**（Model parameters，浅橙矩形）：全程常驻显存。
    3. **激活值**（Activations，浅绿三角形）：在前向传播期间随网络深度线性累积，在前向结束时达到峰值，并在反向传播消费梯度后逐步释放。
    4. **梯度**（Gradients，浅紫三角形）：在反向传播期间随逐层反传产生，在优化器步执行完毕后逐步释放。

---

### Slide 05 · 分布式量化训练的两大核心目标

![Slide 05：分布式量化训练的核心目标](/assets/slides/lecture-030/slide-05.jpg)

- **标题**：分布式训练（Training (distributed)）
- **图示说明**：在 Slide 04 的分布式计算流水线与显存时序图之上叠加白色浮窗，点明引入低比特量化训练的两大直接目标（Goal）：
  - **节省显存**（Save memory）：压缩常驻的优化器状态与模型参数，以及前反向瞬态激活与梯度，同时缩减集合通信传输量。
  - **加速训练**（Faster — make GPUs go brrr 🔥）：通过降低显存带宽瓶颈并调用高吞吐低比特 Tensor Core，榨干 GPU 算力。

---

## 二、低比特优化器（Slides 06–11）

### Slide 06 · 章节导引：低比特优化器

![Slide 06：低比特优化器章节页](/assets/slides/lecture-030/slide-06.jpg)

- **章节标题**：低比特优化器（Low-bit optimizers）
- 本章聚焦显存占比最大的优化器状态压缩，分析其显存收益、片上算子融合约束与 TorchAO 实现架构。

---

### Slide 07 · 代表论文与 8B 模型优化器状态显存对比

![Slide 07：低比特优化器代表论文与 8B 模型显存对比](/assets/slides/lecture-030/slide-07.jpg)

- **标题**：低比特优化器（Low-bit optimizers）
- **左侧代表论文截图与链接**：
  1. **8-bit 优化器**：Tim Dettmers, Mike Lewis, Sam Shleifer, Luke Zettlemoyer, *8-BIT OPTIMIZERS VIA BLOCK-WISE QUANTIZATION*（Facebook AI Research / University of Washington）
     - 论文链接：[`https://arxiv.org/abs/2110.02861`](https://arxiv.org/abs/2110.02861)
  2. **4-bit 优化器**：Bingrui Li, Jianfei Chen, Jun Zhu, *Memory Efficient Optimizers with 4-bit States*（清华大学计算机系 / 人工智能研究院 / BNRist / THBI Lab / 清华–博世机器学习联合中心）
     - 论文链接：[`https://arxiv.org/abs/2309.01507`](https://arxiv.org/abs/2309.01507)
- **右侧表格：以 8B（80 亿参数）模型为例（E.g. 8B model）**
  - Adam 为每个参数维护一阶矩与二阶矩共 2 份状态，不同精度下的优化器状态显存计算如下：

| 优化器类型 | 8B 模型优化器状态显存计算 | 显存占用 |
| :--- | :--- | :---: |
| FP32 Adam | $8 \times 2 \times 4 = 64\text{ GB}$ | 64 GB |
| BF16 Adam | $8 \times 2 \times 2 = 32\text{ GB}$ | 32 GB |
| 8-bit Adam | $8 \times 2 \times 1 = 16\text{ GB}$ | 16 GB |
| 4-bit Adam | $8 \times 2 \times 0.5 = 8\text{ GB}$ | 8 GB |

---

### Slide 08 · 标准优化器的数据流

![Slide 08：标准优化器数据流图](/assets/slides/lecture-030/slide-08.jpg)

- **标题**：标准优化器（Standard optimizers）
- **图示说明**：左侧为三类输入/输出张量，右侧灰色大方框为 **优化器逻辑**（Optimizer logic）：
  - **参数**（Parameter，蓝色框）：双向箭头——读入优化器逻辑，更新后写回。
  - **梯度**（Gradient，橙色框）：单向箭头——只读输入至优化器逻辑。
  - **优化器状态**（Optimizer state，深绿色框）：双向箭头——读入旧状态，更新后写回新状态。

---

### Slide 09 · 低比特优化器：反量化（DQ）与量化（Q）

![Slide 09：低比特优化器加入 DQ 与 Q 环节](/assets/slides/lecture-030/slide-09.jpg)

- **标题**：低比特优化器（Low-bit optimizers）
- **图示说明**：在 Slide 08 基础上，将左下角张量替换为 **量化后的优化器状态**（Optimizer state (quantized)），并在其与优化器逻辑之间插入两个浅绿色转换节点：
  - **读入路径**：量化优化器状态 $\to$ `DQ` $\to$ 优化器逻辑（在高精度下完成矩估计与参数更新）。
  - **写回路径**：优化器逻辑 $\to$ `Q` $\to$ 量化优化器状态（重新压缩为低比特保存）。
- **左下角图例**：
  - `DQ: dequantize`（反量化）
  - `Q: quantize`（量化）

---

### Slide 10 · 硬件存储层次划分：Global Memory 与 Shared Memory

![Slide 10：Global Memory 与 Shared Memory 层次划分](/assets/slides/lecture-030/slide-10.jpg)

- **标题**：低比特优化器（Low-bit optimizers）
- **图示说明**：在 Slide 09 的数据流图上叠加 GPU 两级存储边界：
  - **全局显存**（GLOBAL MEMORY，左侧浅橙背景区）：存放常驻张量，包括 **参数**（Parameter）、**梯度**（Gradient）和 **量化后的优化器状态**（Optimizer state (quantized)）。
  - **共享内存 / 片上存储**（SHARED MEMORY，右侧浅蓝背景区）：完整包裹 `DQ`（反量化）、**优化器逻辑**（Optimizer logic）与 `Q`（量化）。
- **左下角图例**：
  - `DQ: dequantize`（反量化）
  - `Q: quantize`（量化）

将 `DQ` 与 `Q` 置于片上存储区域意味着反量化后的 FP32 中间态仅停留在片上 SRAM/寄存器中，绝不回写全局显存。

---

### Slide 11 · 算子融合约束与 TorchAO 实现参考

![Slide 11：低比特优化器融合约束与 TorchAO 实现](/assets/slides/lecture-030/slide-11.jpg)

- **标题**：低比特优化器（Low-bit optimizers）
- **左侧图示**：与 Slide 10 相同的 Global Memory 与 Shared Memory 融合数据流图（含左下角图例 `DQ: dequantize`、`Q: quantize`）。
- **右侧核心要点**：
  - **绝不能在全局显存中物化反量化后的张量 $\to$ 必须融合 DQ 与 Q**（Must not materialized dequantized tensors in global memory -> fuse DQ and Q）：若将反量化结果先写回 HBM 再启动优化器核函数，不仅会瞬间抵消显存节省收益，还会成倍放大 HBM 访存带宽开销。
  - **融合量化 $\to$ 必须采用较小的量化分组大小 / 分块大小**（Fused quantization -> must use small quantization group-size / block-size）：在线重映射缩放因子需要在片上就地完成归约统计，小分块（block-wise / group-wise）允许单个线程块独立完成加载、反量化、更新、块内归约量化与写回，无需跨 SM 全局同步。
- **实现代码（Implementation）**：
  - [`https://github.com/pytorch/ao/blob/main/torchao/prototype/low_bit_optim/adam.py`](https://github.com/pytorch/ao/blob/main/torchao/prototype/low_bit_optim/adam.py)
  - [`https://github.com/pytorch/ao/blob/main/torchao/prototype/low_bit_optim/subclass_8bit.py`](https://github.com/pytorch/ao/blob/main/torchao/prototype/low_bit_optim/subclass_8bit.py)
    - 通过 PyTorch Tensor Subclass 拦截底层算子 `aten.lerp.Scalar` 与 `aten.copy_.default`，配合 `torch.compile()` 自动融合 `DQ`、优化器逻辑与 `Q`。
- **迷你演示（Mini Demo）**：对应后文第六章 6.1 节配套 Notebook 的低比特 SGD 状态实验。

---

## 三、低比特仅权重训练与随机舍入（Slides 12–17）

### Slide 12 · 章节导引：低比特仅权重训练

![Slide 12：低比特仅权重训练章节页](/assets/slides/lecture-030/slide-12.jpg)

- **章节标题**：低比特仅权重训练（Low-bit weight-only training）
- **核心问题**：我们能否在不保留高精度权重副本的前提下直接训练量化权重？（Can we train quantized weights without high precision copy?）

---

### Slide 13 · 低比特权重训练范式回顾

![Slide 13：低比特训练范式回顾与 QLoRA 结构图](/assets/slides/lecture-030/slide-13.jpg)

- **标题**：低比特训练回顾（Training with low-bit recap）
- **左侧两类方案**：
  - **FP16/BF16 混合精度训练**（FP16/BF16 mixed-precision training）：
    - 动态将权重转换为 FP16/BF16 以利用 Tensor Cores。
    - <u>保留 FP32 权重用于权重更新</u>（Keep FP32 weights for weight update，幻灯片以着重下划线标出）。
  - **全 FP16/BF16 训练**（Full FP16/BF16 training）：
    - 仅保留 FP16/BF16 权重，取消 FP32 主权重副本。
    - $\to$ 可能会引发数值问题（见下一页）。
- **右侧方案与架构图 — QLoRA**：
  - 将基础权重（base weight）量化为 **NF4**，而 LoRA 适配器权重保持高精度（FP32 或 BF16）。
  - 量化后的基础权重不参与训练（冻结）。
  - **图示说明**：输入 $x$（维度 $d$）分两路送入并行分支，并在顶部通过 $+$ 汇合输出 $h$：
    - 左分支为蓝色矩形 **预训练权重**（Pretrained Weights）$W \in \mathbb{R}^{d \times d}$，左侧粗箭头标注为 **NF4 数据类型**（NF4 Data type）。
    - 右分支为两个串联的橙色梯形低秩适配器：下层矩阵 $A = \mathcal{N}(0, \sigma^2)$ 将维度由 $d$ 映射至低秩 $r$，上层矩阵 $B = 0$ 将维度由 $r$ 映射回 $d$，右侧箭头分别标注为 **BF16**。
- **底部脚注**：QLoRA 论文 [`https://arxiv.org/abs/2305.14314`](https://arxiv.org/abs/2305.14314)

---

### Slide 14 · 权重更新下溢（Weight-Update Underflow）

![Slide 14：权重更新下溢公式与 INT8 示例](/assets/slides/lecture-030/slide-14.jpg)

- **标题**：权重更新下溢（Weight-update underflow）
- **核心公式**（幻灯片以红色大括号标出右端更新项“权重更新可能发生下溢 / Weight update might underflow”）：

$$p_{t+1} = p_t - \underbrace{lr \cdot \mathrm{Optim}(p_t, g_t, m_t, t)}_{\text{权重更新可能发生下溢}}$$

- **数值示例**（右下角）：例如使用 INT8（e.g. using INT8）时：

$$1 + 0.1 = 1$$

- **左下角符号图例**：
  - $p$：参数（parameter）
  - $g$：梯度（gradient）
  - $m$：优化器状态（optimizer state）
  - $t$：训练步数（step）
  - $lr$：学习率（learning rate）

当低精度权重取消 FP32 主副本后，单步微小的更新量 $lr \cdot \mathrm{Optim}(\cdot)$ 远小于当前权重的最小可表示步长（ULP），常规截断或就近舍入会将更新量彻底吞噬，导致参数长期停滞。

---

### Slide 15 · 随机舍入（Stochastic Rounding）原理与无偏性

![Slide 15：随机舍入定义、性质与数轴示意图](/assets/slides/lecture-030/slide-15.jpg)

- **标题**：随机舍入（Stochastic rounding）
- **定义（Definition）**：实数 $x$ 以概率 $p = x - \lfloor x \rfloor$ 向上舍入（否则以概率 $1 - p$ 向下舍入至 $\lfloor x \rfloor$），从而满足严格无偏期望：

$$p = x - \lfloor x \rfloor \implies \mathbb{E}[\mathrm{SR}(x)] = x$$

- **两大核心优势**：
  1. 避免权重更新下溢（Avoid weight-update underflow）。
  2. 大量微小累加沿正确轨迹演进（Many small additions follow the correct trajectory）。
- **右侧数轴图示说明**：
  - 图题：**更有可能舍入到距离更近的数**（More likely to round to the nearer number）。
  - 数轴上标出相邻两个离散表示点 $\lfloor x \rfloor$ 与 $\lfloor x \rfloor + 1$，中间以垂直虚线标出中点；蓝点 $x$ 位于中点右侧（更靠近 $\lfloor x \rfloor + 1$），上方红色双向箭头标示 $x$ 距左右端点的距离——距离 $\lfloor x \rfloor$ 越远（即 $p = x - \lfloor x \rfloor$ 越大），向上舍入至 $\lfloor x \rfloor + 1$ 的概率越高。
- **迷你演示（Mini demo）**：
  - 面向 INT8 的随机舍入（SR for INT8，见第六章 6.2 节）。
  - 面向 BF16 的随机舍入（SR for BF16，见第六章 6.3 节）。

---

### Slide 16 · TorchAO INT8 仅权重训练实现与工程评估

![Slide 16：INT8 仅权重训练实现链接与工程反思](/assets/slides/lecture-030/slide-16.jpg)

- **标题**：实现与结果（Implementation & Results）
- **实验 PR 与测试范围**：
  - [`https://github.com/pytorch/ao/pull/644`](https://github.com/pytorch/ao/pull/644)
    - 大语言模型微调（LLM fine-tuning）
    - 大语言模型预训练（LLM pre-training）
- **核心源码**：
  - [`https://github.com/pytorch/ao/blob/main/torchao/prototype/quantized_training/int8.py`](https://github.com/pytorch/ao/blob/main/torchao/prototype/quantized_training/int8.py)
    - 自定义自动求导函数（Custom Autograd function）
    - 随机舍入逻辑（SR logic）
- **一些思考（Some thoughts）**：
  - 目前仍不够有吸引力：显存压缩幅度尚不理想（可能归因于按行缩放 row-wise scaling 带来的额外开销）＋ 量化开销导致训练速度变慢 ＋ 模型精度略有下降。
  - 对于微调场景而言，QLoRA 更简单实用（For fine-tuning, QLoRA is simpler）。

---

### Slide 17 · BF16 结合随机舍入训练与实测曲线

![Slide 17：BF16 结合随机舍入训练与三组实测曲线](/assets/slides/lecture-030/slide-17.jpg)

- **标题**：结合随机舍入的 BF16 训练（BF16 training w/ stochastic rounding）
- **参考论文**：[`https://arxiv.org/abs/2010.06192`](https://arxiv.org/abs/2010.06192)（*Revisiting BFloat16 Training*）
- **开源实现（Implementations）**：
  - Karpathy `llm.c` CUDA 实现：[`https://github.com/karpathy/llm.c/blob/7ecd8906afe6ed7a2b2cdb731c042f26d525b820/llmc/adamw.cuh#L19-L46`](https://github.com/karpathy/llm.c/blob/7ecd8906afe6ed7a2b2cdb731c042f26d525b820/llmc/adamw.cuh#L19-L46)
  - Thien Tran `quantized-training` 实现：[`https://github.com/gau-nernst/quantized-training/blob/c42a7842ff6a9fe97bea54d00489e597600ae683/other_optim/bf16_sr.py#L108-L122`](https://github.com/gau-nernst/quantized-training/blob/c42a7842ff6a9fe97bea54d00489e597600ae683/other_optim/bf16_sr.py#L108-L122)
- **底部三幅实验曲线图详解**（实验配置为 `Llama3.2-1B_pretrained_frozen-emb_bitnet_bs12x2048`，横轴为训练步数 Step，范围 0 至 250k；对比棕色曲线 BF16 + 随机舍入 与绿色曲线 常规 BF16 舍入）：
  1. **左图 `hellaswag_acc`**（纵轴 0.30–0.38）：启用随机舍入的棕色曲线持续攀升，在约 190k 步达到约 0.354；常规 BF16 绿色曲线在 150k 步之后即停滞在约 0.338–0.340。
  2. **中图 `loss`**（纵轴 2.7–3.4）：棕色曲线持续下降至约 2.76–2.80；绿色曲线收敛停滞在更高的约 2.83–2.90 区间。
  3. **右图 `grad_norm`**（纵轴 0–0.4+）：棕色曲线的梯度范数从 0.4 以上平滑衰减至约 0.11；绿色曲线的梯度范数在整个 50k–250k 步区间长期悬停在约 0.29–0.30 无法下降——直观暴露了常规 BF16 训练中权重更新下溢导致参数更新失效的问题。

---

## 四、低比特混合精度训练与缩放矩阵乘（Slides 18–23）

### Slide 18 · 章节导引：低比特混合精度训练

![Slide 18：低比特混合精度训练章节页](/assets/slides/lecture-030/slide-18.jpg)

- **章节标题**：低比特混合精度训练（Low-bit mixed-precision training）
- 本章从省显存转向训练提速，深入剖析现代 GPU 低比特 Tensor Core 算力倍增红利、缩放矩阵乘设计，以及前反向三组 GEMM 的缩放轴对齐约束。

---

### Slide 19 · 四代 NVIDIA GPU 低比特矩阵乘算力对比

![Slide 19：四代 GPU 低比特矩阵乘峰值吞吐对比表](/assets/slides/lecture-030/slide-19.jpg)

- **标题**：借助低比特矩阵乘加速训练（Faster training w/ low-bit matmul）
- **四代 GPU 稠密峰值吞吐对比表**（括号内为相对同卡 BF16 的算力倍率）：

| 精度与单位 | 4090 | A100 | H100 | GB200 |
| :--- | :---: | :---: | :---: | :---: |
| BF16 TFLOPS | 165.2 | 312 | 989.4 | 5,000 |
| INT8 TOPS | 660.6 (x4) | 624 (x2) | 1,978.9 (x2) | 10,000 (x2) |
| FP8 TFLOPS | 330.3 (x2) | - | 1,978.9 (x2) | 10,000 (x2) |
| INT4 TOPS | 1,321.2 (x8) | 1,248 (x4) | - | - |
| FP4 FLOPS（实指 TFLOPS） | - | - | - | 20,000 (x4) |

- **底部官方架构白皮书出处**：
  - Ada Lovelace（RTX 4090）：[`https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf`](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf)
  - Ampere（A100）：[`https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf`](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf)
  - Hopper（H100）：[`https://resources.nvidia.com/en-us-tensor-core`](https://resources.nvidia.com/en-us-tensor-core)
  - Blackwell（GB200）：[`https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-architecture-technical-brief`](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-architecture-technical-brief)

> 架构注记：消费级 RTX 4090 上 INT8 相对 BF16 达 4 倍，源于 Ada 消费卡对 FP32 累加的 BF16/FP8 Tensor Core 做了半速限流，而 INT8 保持全速；数据中心卡（A100/H100/GB200）上 8-bit 相对 BF16 稳定为 2 倍，4-bit 稳定为 4 倍。

---

### Slide 20 · 缩放低比特矩阵乘（Scaled Low-bit Matmul）

![Slide 20：缩放低比特矩阵乘原理与粒度图示](/assets/slides/lecture-030/slide-20.jpg)

- **标题**：缩放低比特矩阵乘（Scaled low-bit matmul）
- **左上 — 问题（Problem）**：动态范围缩窄 $\to$ 上溢/下溢（Reduced range -> overflow/underflow）

| 数据类型（dtype） | 最小非零绝对值（absmin） | 最大绝对值（absmax） |
| :--- | :---: | :---: |
| INT8 | $1$ | $127 / 128$ |
| FP8 E4M3FN | $2^{-9}$ | $448$ |

- **左下 — 解法（Solution）**：缩放矩阵乘（Scaled matmul）

$$(m, k) \times (k, n) = (m, n)$$

  - **最简便的方式**（无需修改矩阵乘内循环 / Easiest way, w/o modification to matmul inner loop）：
    - 将输入矩阵缩放到合适的数值范围（Scale inputs to appropriate range）。
    - 将输出结果反缩放回正确数值（Scale back outputs to correct values）。
- **右侧两组矩阵与缩放因子示意图**：
  1. **右上 — 张量级缩放（Tensor-wise scaling / FP8 training）**：蓝色 $4 \times 4$ 左矩阵左侧配有 **1 个标量缩放方块**，绿色 $4 \times 4$ 右矩阵上方配有 **1 个标量缩放方块**，二者在低比特内循环乘加后，将橙色 $4 \times 4$ 输出矩阵整体乘回两个标量的积。
  2. **右下 — 按行缩放与按列缩放（Row-wise scaling & Column-wise scaling / INT8 PTQ）**：蓝色 $4 \times 4$ 左矩阵每行沿横轴（$k$ 维，蓝色右向箭头）归约得到 1 个缩放因子，在左侧形成长度为 $m$ 的竖直缩放向量；绿色 $4 \times 4$ 右矩阵每列沿纵轴（$k$ 维，绿色下向箭头）归约得到 1 个缩放因子，在上方形成长度为 $n$ 的水平缩放向量；最终在输出写回（Epilogue）阶段按外积逐元素还原：

$$(AB)_{i,j} = s_{A,i} \cdot s_{B,j} \sum_{t=1}^{k} \hat{A}_{i,t} \hat{B}_{t,j}$$

---

### Slide 21 · 低比特混合精度训练的缩放策略对比

![Slide 21：低比特混合精度训练各精度缩放策略表](/assets/slides/lecture-030/slide-21.jpg)

- **标题**：低比特混合精度训练（Low-bit mixed-precision training；原文拼写为 `traning`）
- **核心机制**：
  - 权重以高精度存储（通常为 FP32）（Weight is in high precision, typically FP32）。
  - 对于矩阵乘 $A @ B$，在前向传播与反向传播中均将 $A$ 和 $B$ 动态量化至低精度（For matmul A @ B, dynamically quantize both A and B to low precision, both in forward and backward passes）。
- **不同矩阵乘数据类型的缩放策略对比表**：

| 矩阵乘数据类型（Matmul dtype） | 缩放策略（Scaling strategy） |
| :--- | :--- |
| FP16 | 前向传播不缩放；反向传播使用损失缩放（Loss scaling） |
| BF16 | 无需缩放（No scaling） |
| FP8 | 对 $A$ 和 $B$ 均采用张量级缩放（Tensor-wise scaling for A and B） |
| INT8 | 对 $A$ 采用按行缩放，对 $B$ 采用按列缩放（Row-wise scaling for A and column-wise scaling for B） |

---

### Slide 22 · Triton 与 TorchAO 实现及实验结果

![Slide 22：Triton 缩放 INT8 矩阵乘与 TorchAO 实现链接](/assets/slides/lecture-030/slide-22.jpg)

- **标题**：实现与结果（Implementation & Results）
- **Triton 实现的缩放 INT8 矩阵乘（Scaled INT8 matmul in Triton）**：
  - [`https://github.com/pytorch/ao/blob/9e2a2536d56626e59618a8932e2d1e160f7f76ca/torchao/prototype/quantized_training/int8_mm.py#L54-L125`](https://github.com/pytorch/ao/blob/9e2a2536d56626e59618a8932e2d1e160f7f76ca/torchao/prototype/quantized_training/int8_mm.py#L54-L125)
- **自定义自动求导函数（Custom Autograd function）**：
  - [`https://github.com/pytorch/ao/blob/9e2a2536d56626e59618a8932e2d1e160f7f76ca/torchao/prototype/quantized_training/int8_mixed_precision.py#L179-L219`](https://github.com/pytorch/ao/blob/9e2a2536d56626e59618a8932e2d1e160f7f76ca/torchao/prototype/quantized_training/int8_mixed_precision.py#L179-L219)
- **实验结果（Results）**：
  - [`https://github.com/pytorch/ao/pull/748`](https://github.com/pytorch/ao/pull/748)

---

### Slide 23 · INT8 仅权重量化与 INT8 矩阵乘的转置轴失配

![Slide 23：前反向三组矩阵乘转置轴失配分析](/assets/slides/lecture-030/slide-23.jpg)

- **标题**：能否同时结合 INT8 仅权重量化与 INT8 矩阵乘？（INT8 weight-only + INT8 matmul?）
- **核心矛盾**：
  - 前向传播中的 **按行缩放**（Row-wise scaling in forward pass）
  - $\rightarrow$ 在反向传播中会变成 **按列缩放**（Become column-wise scaling in backward pass）
- **三条关键分析结论**：
  - **张量级缩放不存在此问题**（Tensor-wise scaling won’t have this issue）：单个全局标量在矩阵转置前后保持不变。
  - **也可以先反量化再沿另一轴重新量化，但会引入额外开销**（Also possible to dequant and re-quant in the other axis, but will incur extra overhead）。
  - **QLoRA + FP8/INT8 矩阵乘**：无论如何都必须在矩阵乘之前反量化基础权重，因此顺带按目标轴重映射的额外代价相对可控（QLoRA + FP8/INT8 matmul: need to dequant weight before matmul anyway）。
- **前向与反向三组矩阵乘公式及形状变换**：

$$\begin{aligned}
\text{前向（Forward）：} \quad & Y = X \cdot W^T, & (m, n) &= (m, k) \times (k, n) \\
\text{反向（Backward）：} \quad & G_X = G_Y \cdot W, & (m, k) &= (m, n) \times (n, k) \\
& G_W = G_Y^T \cdot X, & (n, k) &= (n, m) \times (m, k)
\end{aligned}$$

- **左下角符号说明**：
  - $Y$：输出（output）
  - $X$：输入（input）
  - $W$：权重（weight）
  - $G_X$：损失对 $X$ 的梯度（gradient wrt x）
- **底部推导来源（Derivation）**：[`https://web.eecs.umich.edu/~justincj/teaching/eecs442/notes/linear-backprop.html`](https://web.eecs.umich.edu/~justincj/teaching/eecs442/notes/linear-backprop.html)

> 轴向失配原理解析：前向计算 $Y = X \cdot W^T$ 时，权重 $W_{(n,k)}$ 按行缩放（每行 1 个缩放因子，共 $n$ 个），转置为 $W^T_{(k,n)}$ 后恰好等价于沿 $k$ 轴归约的按列缩放，可直接提出内循环；但反向计算 $G_X = G_Y \cdot W$ 时，$W_{(n,k)}$ 不再转置，原本长度为 $n$ 的缩放向量落在了归约内维 $n$ 上，无法在 Epilogue 阶段统一乘回，必须反量化后沿 $k$ 轴重排缩放因子。同理，计算 $G_W = G_Y^T \cdot X$ 时，输入激活 $X$ 也会遇到相同的转置轴失配。

---

## 五、前沿低比特训练方法与总结展望（Slides 24–26）

### Slide 24 · BitNet 1.58-bit 量化训练与 FSDP 优化

![Slide 24：BitNet 1.58-bit 量化方案与训练加速](/assets/slides/lecture-030/slide-24.jpg)

- **标题**：BitNet 1.58-bit
- **论文链接**：[`https://arxiv.org/abs/2402.17764`](https://arxiv.org/abs/2402.17764)（*The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*）
- **量化方案**：
  - **权重**（Weight）：采用张量级绝对均值缩放（tensor-wise abs-mean scaling）映射为三值集合 $\{-1, 0, 1\}$（每参数信息熵 $\log_2 3 \approx 1.58\text{ bit}$）。
  - **激活**（Activation）：采用逐 Token（按行）绝对最大值缩放（per-token / row-wise abs-max scaling）映射至 INT8。
- **训练方式与硬件加速**：
  - 原论文采用量化感知训练（Originally trained with Quantization-Aware Training, QAT）。
  - $\rightarrow$ **我们可以直接使用 INT8 Tensor Cores 加速计算！（并在 FSDP 中采用 2-bit All-Gather 通信权重）**（We can use INT8 Tensor Cores! and 2-bit all-gather for FSDP）
  - 参考实现 PR：[`https://github.com/pytorch/ao/pull/930`](https://github.com/pytorch/ao/pull/930)
  - 补充注记：反向传播同样可以进行量化（we can quantize backward pass too...）。

---

### Slide 25 · 其他代表性低比特训练研究工作

![Slide 25：其他代表性低比特训练研究工作](/assets/slides/lecture-030/slide-25.jpg)

- **标题**：其他值得关注的研究工作（Other interesting research works）
- **三篇代表论文与核心结论**：
  1. **《Pareto-Optimal Quantized ResNet Is Mostly 4-bit》**：
     - 在相同参数量下，INT8 ResNet 表现优于 BF16 ResNet（INT8 ResNet outperforms BF16 ResNet at the same params count）。
     - 在给定模型存储体积（MB/GB）约束下，INT4 ResNet 综合表现最优（INT4 ResNet is the best for a given model size in MB/GB）。
  2. **《Binarized Neural Machine Translation》**：
     - 启发了 BitNet 架构的提出（Inspired BitNet）。
  3. **《Jetfire: Efficient and Accurate Transformer Pretraining with INT8 Data Flow and Per-Block Quantization》**：
     - 采用分块（Tile-wise / Per-Block）量化，且矩阵乘直接输出量化结果（Tile-wise quantization, with quantized matmul outputs）。
     - 配套实现 INT8 LayerNorm 与 INT8 GELU（INT8 LayerNorm and INT8 GELU），打通端到端 INT8 数据流。

---

### Slide 26 · 总结与开放探索方向

![Slide 26：总结与未来探索方向](/assets/slides/lecture-030/slide-26.jpg)

- **标题**：结语（Concluding remarks）
- **核心实践结论**：
  - **如果想要更快的训练速度 $\to$ 使用 INT8/FP8 Tensor Cores**（If you want faster training -> use INT8/FP8 tensor cores）：
    - `torch.compile()` 与 Triton 使低比特算子的集成变得非常简洁（torch.compile() and Triton make things very simple to integrate）。
  - **随机舍入有助于高比特 $\to$ 低比特的类型转换**（Stochastic rounding can help with high-bit -> low-bit casting）：
    - 值得思考的应用延伸：低比特 All-Reduce 梯度同步？（Low-bit all-reduce?）
- **待探索的方向（Ideas to explore）**：
  - **INT4 Tensor Cores** 👀（需要借助 CUTLASS 实现 / requires cutlass）。
  - **让矩阵乘直接输出低比特激活** $\to$ 衔接低比特 RMSNorm / GELU / SiLU（Output low-bit activations from matmul -> low-bit RMSNorm / GELU / SiLU），减少算子间的显存带宽往返与反量化开销。

---

## 六、配套实战 Notebook 完整走读

本节完整保留本讲配套 Colab Notebook（`[GPU_MODE]_Quantized_training.ipynb`）的全部 8 个代码单元，对应 Slide 11 与 Slide 15 的 Mini Demo，并给出数值行为与底层位运算解析。

### 6.1 低比特 SGD 优化器状态实验（对应 Slide 11 Mini Demo）

Notebook 首先引用 PyTorch 官方 [`torch.optim.SGD`](https://pytorch.org/docs/stable/generated/torch.optim.SGD.html) 文档中的带动量 SGD 更新算法：

$$\begin{aligned}
b_t &= \mu \cdot b_{t-1} + g_t \\
\theta_t &= \theta_{t-1} - \gamma \cdot b_t
\end{aligned}$$

其中 $b_t$ 为动量缓冲张量（`momentum_buffer`），$\mu = 0.9$ 为动量系数，$\gamma = 10^{-4}$ 为学习率。

#### 代码单元 1：标准 FP32 SGD 基线

```python
import torch
from torch import Tensor

def sgd(p: Tensor, grad: Tensor, momentum_buffer: Tensor, lr: float, momentum: float):
    new_momentum_buffer = momentum_buffer * momentum + grad
    new_p = p - lr * new_momentum_buffer

    momentum_buffer.copy_(new_momentum_buffer)
    p.copy_(new_p)

lr = 1e-4
momentum = 0.9

torch.manual_seed(2024)
p = torch.randn(4, 4)
momentum_buffer = torch.randn(4, 4)

for _ in range(5):
    grad = torch.randn(4, 4)
    sgd(p, grad, momentum_buffer, lr, momentum)
p
```

执行输出：

```text
tensor([[-1.2276, -0.0069,  1.5427, -0.4662],
        [ 0.2781, -0.2610,  0.6238, -1.1576],
        [ 0.1165, -1.8872,  2.1816, -0.1922],
        [ 0.5355, -0.8906, -0.3107,  0.7731]])
```

#### 代码单元 2：BF16 优化器状态 SGD

以 BF16 存储 `momentum_buffer`，计算时显式升格（upcast）至 FP32，写回时通过 `.copy_()` 隐式降格（downcast）为 BF16：

```python
def sgd_bf16(p: Tensor, grad: Tensor, momentum_buffer: Tensor, lr: float, momentum: float):
    # upcast to FP32 for accurate calculations
    new_momentum_buffer = momentum_buffer.float() * momentum + grad
    new_p = p - lr * new_momentum_buffer

    momentum_buffer.copy_(new_momentum_buffer)  # implicit downcast to BF16
    p.copy_(new_p)

torch.manual_seed(2024)
p = torch.randn(4, 4)
grad = torch.randn(4, 4)
momentum_buffer = torch.randn(4, 4).bfloat16()

for _ in range(5):
    grad = torch.randn(4, 4)
    sgd_bf16(p, grad, momentum_buffer, lr, momentum)
p
```

执行输出：

```text
tensor([[-1.2275, -0.0075,  1.5428, -0.4662],
        [ 0.2787, -0.2601,  0.6238, -1.1572],
        [ 0.1170, -1.8873,  2.1821, -0.1927],
        [ 0.5361, -0.8902, -0.3104,  0.7732]])
```

> 细节注记：代码单元 2、3、4 在 `for` 循环前均多调用了一次 `grad = torch.randn(4, 4)`，因此三者共享完全一致的伪随机数流（便于直接横向对比 BF16、未缩放 FP8 与缩放 FP8 的数值偏差），而 `momentum_buffer` 初值与单元 1 略有偏移。

#### 代码单元 3：未缩放 FP8（E4M3FN）优化器状态 SGD

直接以 `torch.float8_e4m3fn` 存储动量缓冲：

```python
def sgd_fp8(p: Tensor, grad: Tensor, momentum_buffer: Tensor, lr: float, momentum: float):
    # upcast to FP32 for accurate calculations
    new_momentum_buffer = momentum_buffer.float() * momentum + grad
    new_p = p - lr * new_momentum_buffer

    momentum_buffer.copy_(new_momentum_buffer)  # implicit downcast to FP8
    p.copy_(new_p)

torch.manual_seed(2024)
p = torch.randn(4, 4)
grad = torch.randn(4, 4)
momentum_buffer = torch.randn(4, 4).to(torch.float8_e4m3fn)

for _ in range(5):
    grad = torch.randn(4, 4)
    sgd_fp8(p, grad, momentum_buffer, lr, momentum)
p
```

执行输出：

```text
tensor([[-1.2275, -0.0075,  1.5427, -0.4662],
        [ 0.2787, -0.2601,  0.6238, -1.1572],
        [ 0.1170, -1.8873,  2.1821, -0.1927],
        [ 0.5361, -0.8902, -0.3104,  0.7732]])
```

#### 代码单元 4：张量级缩放（Tensor-wise Scaling）FP8 优化器状态 SGD

由于 `float8_e4m3fn` 的有效范围仅在 $2^{-9} \sim 448$，实际训练中动量或 Adam 二阶矩极易超出此范围。通过 `quantize_fp8` 维护张量级缩放因子 `scale = x.abs().max() / torch.finfo(DTYPE).max`（并用 `.clip(1e-12)` 避免全零除零），读取时先乘回缩放因子反量化至 FP32，更新后再重新量化写回：

```python
DTYPE = torch.float8_e4m3fn

def quantize_fp8(x: Tensor):
    scale = x.abs().max() / torch.finfo(DTYPE).max
    quantized_x = (x / scale.clip(1e-12)).to(DTYPE)
    return quantized_x, scale

def sgd_scaled_fp8(
    p: Tensor,
    grad: Tensor,
    momentum_buffer: Tensor,
    momentum_buffer_scale: Tensor,
    lr: float,
    momentum: float,
):
    # upcast to FP32 for accurate calculations
    new_momentum_buffer = momentum_buffer.float() * momentum_buffer_scale * momentum + grad
    new_p = p - lr * new_momentum_buffer

    new_momentum_buffer_quantized, new_momentum_buffer_scale = quantize_fp8(new_momentum_buffer)
    momentum_buffer.copy_(new_momentum_buffer_quantized)
    momentum_buffer_scale.copy_(new_momentum_buffer_scale)
    p.copy_(new_p)

torch.manual_seed(2024)
p = torch.randn(4, 4)
grad = torch.randn(4, 4)
momentum_buffer = torch.randn(4, 4)
momentum_buffer, momentum_buffer_scale = quantize_fp8(momentum_buffer)

for _ in range(5):
    grad = torch.randn(4, 4)
    sgd_scaled_fp8(p, grad, momentum_buffer, momentum_buffer_scale, lr, momentum)
p
```

执行输出：

```text
tensor([[-1.2275, -0.0075,  1.5427, -0.4661],
        [ 0.2787, -0.2602,  0.6238, -1.1573],
        [ 0.1170, -1.8873,  2.1821, -0.1927],
        [ 0.5361, -0.8902, -0.3104,  0.7731]])
```

在标准正态分布 $O(1)$ 幅值下，Scaled FP8 与 BF16 状态 5 步后的参数偏差在 $10^{-4}$ 以内；而在真实大模型训练里，Adam 二阶矩 $v_t$ 往往处于 $10^{-10} \sim 10^{-4}$ 区间，此时若缺少分块缩放（Block-wise Scaling），未缩放 FP8 会直接下溢归零。

---

### 6.2 INT8 随机舍入实验（对应 Slide 15 Mini Demo）

对低比特数据叠加微小增量时，确定性截断或就近舍入会使数值原地停滞。

#### 代码单元 5：INT8 确定性更新下溢复现

对初值为 `10` 的 INT8 标量连续 100 次累加 `0.2`：

```python
import torch

# INT8 + small fraction

x = torch.tensor(10, dtype=torch.int8)
N = 100
for _ in range(N):
    x.copy_(x + 0.2)

print(f"Expected output: {10 + 0.2 * N}")
print(f"Actual output: {x}")
```

执行输出：

```text
Expected output: 30.0
Actual output: 10
```

#### 代码单元 6：INT8 随机舍入实现

按照随机舍入定义，$x$ 以概率 $x - \lfloor x \rfloor$ 向上舍入至 $\lfloor x \rfloor + 1$，否则向下舍入至 $\lfloor x \rfloor$（注：原 Notebook Markdown 说明此处笔误写作 $\lfloor x \rfloor + 1$，其代码正确实现了 `x.floor()`）：

```python
def sr(x: torch.Tensor):
    rand = torch.rand(x.shape, device=x.device)  # get a random number [0,1)
    return torch.where(rand < x - x.floor(), x.floor() + 1, x.floor())

x = torch.tensor(10, dtype=torch.int8)
N = 100
for _ in range(N):
    x.copy_(sr(x.float() + 0.2))

print(f"Expected output: {10 + 0.2 * N}")
print(f"Actual output: {x}")
```

执行输出：

```text
Expected output: 30.0
Actual output: 32
```

100 次试验的期望增量为 $100 \times 0.2 = 20$（总期望 $30.0$），二项分布标准差为 $\sqrt{100 \times 0.2 \times 0.8} = 4.0$，实测输出 `32` 落在 1 倍标准差范围内，成功消除停滞下溢。

---

### 6.3 BF16 位级随机舍入实验（对应 Slide 15 Mini Demo）

BF16 与 FP32 拥有完全相同的 1 位符号位和 8 位指数位，**BF16 本质上就是 FP32 直接截断最低 16 位尾数**：

```text
FP32 (32 bits): [ S (1) | Exponent (8) | Mantissa high (7) | Mantissa low (16) ]
                |<─────────────── BF16 (16 bits) ─────────>|<── 截断的 16 位 ──>|
                |<─────────────── 0xFFFF0000 ─────────────>|<──── 0x0000FFFF ──>|
```

因此，将 FP32 转为 BF16 并执行随机舍入时，只需按位视图转换为 `int32`，对低 16 位尾数执行纯整数位运算即可完成。

#### 代码单元 7：BF16 常规就近舍入（RNE）在 `256.0` 处卡死

```python
x = torch.tensor(200, dtype=torch.bfloat16)
N = 100
for _ in range(N):
    x.copy_(x + 1)

print(f"Expected output: {200 + N}")
print(f"Actual output: {x}")
```

执行输出：

```text
Expected output: 300
Actual output: 256.0
```

**原因剖析**：在 $[128, 256)$ 内，BF16 指数为 $2^7$，相邻可表示间距 $\mathrm{ULP} = 2^{7-7} = 1$，因此 $200 \to 256$ 逐步递增无误差；跨过 $256 = 2^8$ 后，间距扩大为 $\mathrm{ULP} = 2^{8-7} = 2$（下一个可表示数是 $258$）。此时 $256 + 1 = 257$ 恰好位于 $256$（偶尾数）与 $258$（奇尾数）的正中点，IEEE-754 **向偶数舍入**（Round-to-Nearest-Even, RNE）每步都将其拉回 $256.0$，造成永久锁死。

#### 代码单元 8：基于 `int32` 位操作的 BF16 随机舍入

```python
def bf16_sr(x: torch.Tensor):  # x is FP32
    x_i32 = x.view(torch.int32)  # cast to INT32 to do bit manipulation
    x_floor = x_i32 & 0xFFFF0000  # truncate the least significant 16 bits

    # this will generate 31 random bits. we only need 16
    rand = torch.empty(x.shape, dtype=torch.int32).random_()
    rand = rand & 0xFFFF

    out = torch.where(rand < (x_i32 & 0xFFFF), x_floor + 0x10000, x_floor)
    return out.view(torch.float32).bfloat16()

x = torch.tensor(200, dtype=torch.bfloat16)
N = 100
for _ in range(N):
    x.copy_(bf16_sr(x.float() + 1))

print(f"Expected output: {200 + N}")
print(f"Actual output: {x}")
```

执行输出：

```text
Expected output: 300
Actual output: 300.0
```

当 `x = 256.0` 加 `1.0` 时，FP32 表示的 `257.0` 其低 16 位尾数恰好为 `0x8000`（即 $2^{15}/2^{16} = 0.5$）。`rand < 0x8000` 以严格 $50\%$ 的概率将尾数进位 `+ 0x10000`（跃迁至 `258.0`），以 $50\%$ 概率维持 `256.0`，最终无偏演化至 `300.0`。

---

### 6.4 工程扩展参照：Triton 缩放 INT8 GEMM 与自定义 Autograd 钩子（对应 Slides 22–23）

将 Slide 22 给出的 TorchAO 原型实现（`int8_mm.py` 与 `int8_mixed_precision.py`）与 Slide 23 的前反向三组 GEMM 转置轴约束浓缩为可直接阅读的工程骨架如下：

```python
import torch
import triton
import triton.language as tl

@triton.jit
def int8_scaled_mm_kernel(
    A_ptr, B_ptr, C_ptr,
    scale_A_ptr, scale_B_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    # 1. 内循环：纯 INT8 Tensor Core 点积 + INT32 累加，不引入任何缩放因子
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k in range(0, K, BLOCK_K):
        a = tl.load(A_ptr + offs_m[:, None] * stride_am + (k + offs_k[None, :]) * stride_ak,
                    mask=(offs_m[:, None] < M) & (k + offs_k[None, :] < K), other=0)
        b = tl.load(B_ptr + (k + offs_k[:, None]) * stride_bk + offs_n[None, :] * stride_bn,
                    mask=(k + offs_k[:, None] < K) & (offs_n[None, :] < N), other=0)
        acc += tl.dot(a, b, out_dtype=tl.int32)

    # 2. Epilogue：写回前按 (Row-wise scale_A * Col-wise scale_B) 外积还原至高精度
    s_a = tl.load(scale_A_ptr + offs_m, mask=offs_m < M, other=1.0)
    s_b = tl.load(scale_B_ptr + offs_n, mask=offs_n < N, other=1.0)
    out = acc.to(tl.float32) * (s_a[:, None] * s_b[None, :])
    tl.store(C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
             out.to(C_ptr.dtype.element_ty),
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def dynamic_quantize_rowwise_int8(x: torch.Tensor):
    """沿最后一维（每行）动态量化为 INT8，返回 (x_q, scale_row)"""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
    x_q = (x / scale).round().clamp(-127, 127).to(torch.int8)
    return x_q, scale.squeeze(-1)


class Int8MixedPrecisionLinearFn(torch.autograd.Function):
    """对应 Slides 22–23：前反向三组 GEMM 均动态按行/按列量化，规避转置轴失配"""
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor):
        ctx.save_for_backward(x, w)
        # Forward: Y = X @ W^T -> X 按行量化 (m,k)，W 按行量化等价于 W^T 按列量化 (k,n)
        x_q, s_x = dynamic_quantize_rowwise_int8(x)
        w_q, s_w = dynamic_quantize_rowwise_int8(w)
        return scaled_int8_mm(x_q, w_q.t(), s_x, s_w)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        x, w = ctx.saved_tensors
        # 1) G_X = G_Y @ W -> G_Y 按行量化 (m,n)，W 需沿 n 轴（即 W^T 的行）重新按列量化
        gy_q, s_gy = dynamic_quantize_rowwise_int8(grad_y)
        wt_q, s_wt = dynamic_quantize_rowwise_int8(w.t().contiguous())
        grad_x = scaled_int8_mm(gy_q, wt_q.t(), s_gy, s_wt)

        # 2) G_W = G_Y^T @ X -> G_Y^T 按行量化 (n,m)，X 需沿 m 轴（即 X^T 的行）重新按列量化
        gyt_q, s_gyt = dynamic_quantize_rowwise_int8(grad_y.t().contiguous())
        xt_q, s_xt = dynamic_quantize_rowwise_int8(x.t().contiguous())
        grad_w = scaled_int8_mm(gyt_q, xt_q.t(), s_gyt, s_xt)
        return grad_x, grad_w
```

该实现清晰折射出低比特混合精度训练的核心权衡：主 GEMM 享受 $2\times \sim 4\times$ 的低比特 Tensor Core 峰值算力，但前反向三次动态 `amax` 归约、量化转型以及 `.t().contiguous()` 显式转置均会带来额外 HBM 访存开销；这也是 Slide 25–26 所指向的 Tile-wise 分块量化（如 Jetfire）与矩阵乘直接输出低比特激活成为后续演进主线的根本原因。
