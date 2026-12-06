本讲（GPU MODE Lecture 30，2024 年 10 月 6 日）由 TorchAO 核心贡献者 **Thien Tran**（`gau-nernst`）主讲，系统梳理 **低比特量化训练**（Quantized Training / Low-bit Training）的完整技术版图。内容完整涵盖讲义 `[GPU-MODE] Quantized training (20241006).pdf`（全 26 页幻灯片）与配套实战笔记本 `[GPU_MODE]_Quantized_training.ipynb`（全 8 个可运行代码单元及执行输出），并结合 TorchAO 与 Triton 工程实践，完整展开低比特优化器、低比特仅权重训练与随机舍入、INT8/FP8 低比特混合精度矩阵乘、前反向三组 GEMM 转置轴对齐、以及 BitNet / Jetfire 等前沿架构。

---

## 一、从后训练量化（PTQ）到分布式量化训练全景（Slides 1–5）

### 1.1 后训练量化（PTQ）回顾（Slide 2）

在推理（Forward / Inference）场景下，后训练量化（Post-Training Quantization, PTQ）通常按量化对象与缩放因子确定时机分为三类范式：

- **仅权重量化（Weight-only quantization）**：仅压缩静态权重（如 INT4 / NF4 / INT8）以降低 HBM 显存容量与访存带宽压力，计算前反量化至 FP16/BF16。
- **动态激活-权重量化（Dynamic activation–weight quantization）**：权重离线量化，激活在推理时逐批次/逐 Token 在线统计缩放因子并量化，直接送入低比特 Tensor Core。
- **静态激活-权重量化（Static activation–weight quantization）**：通过校准集预先确定激活与权重的缩放因子，省去运行时动态统计开销。

### 1.2 训练全链路与分布式显存/通信剖析（Slides 3–5）

相比仅包含前向传播的推理过程，神经网络训练（尤其是大模型分布式训练）是一个由**前向传播（Forward）$\to$ 反向传播（Backward）$\to$ 优化器更新（Optimizer step）**构成的闭环，并在前向与反向阶段穿插着大量**分布式集合通信（Distributed Collectives，如 FSDP 的 All-Gather、Reduce-Scatter 以及 DDP/TP 的 All-Reduce）**：

```text
                [Distributed Collectives]      [Distributed Collectives]
                (如 FSDP All-Gather)           (如 Reduce-Scatter / All-Reduce)
                           │                              │
                           ▼                              ▼
             ┌───────────────────────┐      ┌───────────────────────┐      ┌───────────────────────┐
计算流水线： │   Forward / Inference │ ───▶ │       Backward        │ ───▶ │    Optimizer step     │
             └───────────────────────┘      └───────────────────────┘      └───────────────────────┘

显存占用时序（HBM Footprint Profile）：
                             /\
                           /    \   Gradients（反向阶段累积，优化器步后释放）
                         /        \___
                       / Activations  \___________
                     /  (前向递增，反向逐步释放)    \
             ┌─────────────────────────────────────────────────────────────────────────────────────┐
             │                        Model parameters（常驻显存）                                  │
             ├─────────────────────────────────────────────────────────────────────────────────────┤
             │                        Optimizer state（常驻显存，通常占比最大）                      │
             └─────────────────────────────────────────────────────────────────────────────────────┘
```

讲义明确指出，在完整训练栈中引入低比特量化的核心目标有两个（Slide 5）：

1. **节省显存（Save memory）**：压缩常驻的优化器状态、模型权重，以及前反向瞬时占用的激活与梯度，同时降低跨节点集合通信字节数。
2. **加速训练（Faster — make GPUs go brrr）**：利用现代 GPU 上吞吐远高于 FP16/BF16 的 INT8 / FP8 / INT4 / FP4 Tensor Core 加速核心矩阵乘法，并减少 HBM 访存带宽瓶颈。

---

## 二、低比特优化器（Low-bit Optimizers, Slides 6–11）

### 2.1 优化器状态显存开销与代表工作（Slide 7）

对于 Adam / AdamW 等自适应优化器，每个可训练参数都需要额外维护 **一阶矩**（动量 $m_t$）与 **二阶矩**（未中心化方差 $v_t$）两份状态张量。讲义引用了两篇里程碑论文：

- **8-bit Adam**：Tim Dettmers, Mike Lewis, Sam Shleifer, Luke Zettlemoyer, *8-bit Optimizers via Block-wise Quantization*（Facebook AI Research / University of Washington, [`arXiv:2110.02861`](https://arxiv.org/abs/2110.02861)）。
- **4-bit Adam**：Bingrui Li, Jianfei Chen, Jun Zhu, *Memory Efficient Optimizers with 4-bit States*（Tsinghua University, [`arXiv:2309.01507`](https://arxiv.org/abs/2309.01507)）。

以一个 **8B（80 亿）参数模型**为例，Adam 优化器两份状态张量的显存占用对比如下：

| 优化器精度 | 每参数状态字节数（2 份状态） | 8B 模型优化器状态显存占用 | 相对 FP32 显存压缩比 |
| :--- | :---: | :---: | :---: |
| **FP32 Adam** | $2 \times 4 = 8\text{ B}$ | $8 \times 2 \times 4 = \mathbf{64\text{ GB}}$ | $1\times$ |
| **BF16 Adam** | $2 \times 2 = 4\text{ B}$ | $8 \times 2 \times 2 = \mathbf{32\text{ GB}}$ | $2\times$ |
| **8-bit Adam** | $2 \times 1 = 2\text{ B}$ | $8 \times 2 \times 1 = \mathbf{16\text{ GB}}$ | $4\times$ |
| **4-bit Adam** | $2 \times 0.5 = 1\text{ B}$ | $8 \times 2 \times 0.5 = \mathbf{8\text{ GB}}$ | $8\times$ |

### 2.2 片上算子融合架构：Global Memory vs Shared Memory（Slides 8–11）

在**标准优化器**（Slide 8）中，参数（Parameter）、梯度（Gradient）与优化器状态（Optimizer state）均从全局显存（Global Memory / HBM）读入优化器计算逻辑，再将更新后的参数与状态写回 HBM。

而在**低比特优化器**（Slides 9–11）中，优化器状态以低比特压缩格式常驻 HBM，更新前后必须经过**反量化（DQ: dequantize）**与**量化（Q: quantize）**。为避免显存膨胀与额外带宽浪费，必须遵循严格的 GPU 存储层次融合约束：

```text
      GLOBAL MEMORY (HBM)                         SHARED MEMORY / REGISTERS (On-chip SRAM)
 ┌──────────────────────────┐             ┌──────────────────────────────────────────────────────┐
 │   Parameter (读/写)       │ ──────────▶ │                                                      │
 │                          │ ◀────────── │                                                      │
 ├──────────────────────────┤             │                Optimizer Logic (FP32)                │
 │   Gradient (只读)         │ ──────────▶ │   (e.g. AdamW 一阶/二阶矩更新与参数更新)               │
 ├──────────────────────────┤             │                                                      │
 │   Optimizer state        │ ──▶ [ DQ ] ▶│                                                      │
 │   (quantized, 8b / 4b)   │ ◀── [  Q ] ◀│                                                      │
 └──────────────────────────┘             └──────────────────────────────────────────────────────┘
```

Slide 11 总结了两条核心硬件实现准则：

1. **绝不可在全局显存（Global Memory）中物化（materialize）反量化后的高精度张量** $\to$ 必须在同一个 GPU 核函数内将 `DQ`（反量化）、优化器数学逻辑与 `Q`（重新量化）完全融合，使 FP32 中间态仅存活于片上寄存器或 Shared Memory 中。
2. **融合量化必须使用较小的量化分组/分块尺寸（small quantization group-size / block-size）**：由于 `Q` 需要在片上就地计算缩放因子（如块内 `absmax` 归约），若采用整个张量的 Tensor-wise scaling，就需要跨所有 SM 的全局同步与两次 HBM 扫描，破坏算子融合；采用小粒度分块（例如 256 或 2048 个元素为一块）后，单个 Thread Block（CTA）即可在片上独立完成归约、量化与写回。

**TorchAO 实现参考（Slide 11）**：

- 优化器主入口：[`torchao/prototype/low_bit_optim/adam.py`](https://github.com/pytorch/ao/blob/main/torchao/prototype/low_bit_optim/adam.py)
- 8-bit 状态张量子类：[`torchao/prototype/low_bit_optim/subclass_8bit.py`](https://github.com/pytorch/ao/blob/main/torchao/prototype/low_bit_optim/subclass_8bit.py)，利用 PyTorch Tensor Subclass 机制拦截底层算子（如 `aten.lerp.Scalar`、`aten.copy_.default`），使 `torch.compile()` 能够自动将 `DQ`、优化器计算与 `Q` 融合为单个 Triton Kernel。

---

## 三、低比特仅权重训练与随机舍入（Low-bit Weight-Only Training & Stochastic Rounding, Slides 12–17）

### 3.1 问题提出与既有低比特训练范式回顾（Slides 12–13）

核心问题：**我们能否在不保留高精度主权重副本（master weights）的情况下，直接训练低比特量化权重？**

Slide 13 回顾了三种常见的低比特权重训练方案：

| 训练范式 | 权重存储与更新方式 | 局限性与特点 |
| :--- | :--- | :--- |
| **FP16/BF16 混合精度训练（Mixed-Precision Training）** | 动态将权重转换为 FP16/BF16 以利用 Tensor Core 计算；**在优化器中保留一份 FP32 主权重执行权重更新** | 精度无损，但 FP32 主权重带来额外显存占用（每参数 4 字节） |
| **QLoRA（[`arXiv:2305.14314`](https://arxiv.org/abs/2305.14314)）** | 将预训练基础权重 $W \in \mathbb{R}^{d \times d}$ 量化为 **NF4** 并冻结不训练；仅在旁路训练高精度（FP32 或 BF16）低秩矩阵 $A = \mathcal{N}(0, \sigma^2) \in \mathbb{R}^{r \times d}$ 与 $B = 0 \in \mathbb{R}^{d \times r}$，前向输出 $h = W x + B A x$ | 极省显存、微调高效，但基础权重不可更新，属于参数高效微调（PEFT）而非全参数训练 |
| **纯 FP16/BF16 训练（Full FP16/BF16 Training）** | 仅保留 FP16/BF16 权重，取消 FP32 主权重副本 | 直接更新低精度权重时会遭遇 **权重更新下溢**（Weight-update underflow）问题 |

### 3.2 权重更新下溢（Weight-Update Underflow, Slide 14）

在迭代优化器更新步中，参数按如下规则演化：

$$p_{t+1} = p_t - \underbrace{\mathrm{lr} \cdot \mathrm{Optim}(p_t, g_t, m_t, t)}_{\text{权重更新项可能发生下溢}}$$

其中 $p$ 为模型参数，$g$ 为梯度，$m$ 为优化器状态，$t$ 为迭代步数，$\mathrm{lr}$ 为学习率。在深度神经网络训练中，单步更新量 $\Delta p = -\mathrm{lr} \cdot \mathrm{Optim}(\cdot)$ 通常比权重本身 $p_t$ 小 $3 \sim 5$ 个数量级。当权重直接以低比特格式存储并采用常规的 **就近舍入**（Round-to-Nearest）或截断时，微小更新量会完全落入当前表示网格的半步长以内而被吞噬。例如在 INT8 整数网格上：

$$1 + 0.1 = 1$$

即便连续累加 100 次 $+0.1$，权重依然停滞在 $1$，训练完全停摆。

### 3.3 随机舍入（Stochastic Rounding, SR, Slide 15）

为打破确定性舍入导致的微小更新截断，引入**随机舍入（Stochastic Rounding, SR）**。

**定义**：对于实数 $x \in [\lfloor x \rfloor, \lfloor x \rfloor + 1]$，以概率 $p = x - \lfloor x \rfloor$ 向上舍入至 $\lfloor x \rfloor + 1$，以概率 $1 - p = 1 - (x - \lfloor x \rfloor)$ 向下舍入至 $\lfloor x \rfloor$：

$$\mathrm{SR}(x) = \begin{cases} \lfloor x \rfloor + 1, & \text{with probability } p = x - \lfloor x \rfloor \\ \lfloor x \rfloor, & \text{with probability } 1 - p = 1 - (x - \lfloor x \rfloor) \end{cases}$$

由此可得随机舍入的严格**无偏期望性质**：

$$\mathbb{E}[\mathrm{SR}(x)] = (\lfloor x \rfloor + 1)(x - \lfloor x \rfloor) + \lfloor x \rfloor (1 - x + \lfloor x \rfloor) = x$$

几何直观（Slide 15 数轴示意）：点 $x$ 离哪一个离散网格点越近，就以越高的概率舍入到该网格点；但只要 $x > \lfloor x \rfloor$，就总存在非零概率向上跃迁一格：

```text
               p = x - floor(x)             1 - p = floor(x) + 1 - x
       ◀───────────────────────────────▶◀─────────────────────────▶
  ─────┼─────────────┆─────────────────●──────────────────────────┼─────
   floor(x)         中点               x                      floor(x)+1
                     （x 更靠近 floor(x)+1，故向上舍入概率更大）
```

随机舍入带来两大关键收益：

1. **彻底避免权重更新下溢**：即使单步更新量远小于最低有效位（ULP），也能以正比于更新量的概率触发进位。
2. **保证多步微小累加沿正确轨迹演化**：在大数定律下，连续 $N$ 次微小更新的期望总增量与高精度累加完全一致。

### 3.4 TorchAO INT8 仅权重训练实现与客观评估（Slide 16）

- 参考 PR 与代码：[`pytorch/ao#644`](https://github.com/pytorch/ao/pull/644)（覆盖 LLM 微调与预训练）、[`torchao/prototype/quantized_training/int8.py`](https://github.com/pytorch/ao/blob/main/torchao/prototype/quantized_training/int8.py)（包含自定义 `autograd.Function` 与随机舍入逻辑）。
- **作者的客观工程反思（Some thoughts）**：
  - 当前 INT8 仅权重训练的性价比仍不够理想：**显存缩减幅度未达预期**（部分原因在于按行缩放 row-wise scaling 与中间激活缓存开销）、**量化/反量化额外开销导致训练变慢**、且**模型精度略低于基线**。
  - 对于模型微调（fine-tuning）场景，**QLoRA 方案更简洁实用**。

### 3.5 BF16 训练结合随机舍入（BF16 Training w/ Stochastic Rounding, Slide 17）

相较 INT8 仅权重训练，**纯 BF16 权重训练 + 随机舍入**（省去 FP32 主权重，直接以 BF16 保存权重并在优化器写回时对 FP32 更新结果做 BF16 随机舍入）具备极高的工程实用价值：

- 经典文献：*Revisiting BFloat16 Training*（[`arXiv:2010.06192`](https://arxiv.org/abs/2010.06192)）。
- 开源实现参考：
  - Andrej Karpathy `llm.c` CUDA 内核：[`lmc/adamw.cuh#L19-L46`](https://github.com/karpathy/llm.c/blob/7ecd8906afe6ed7a2b2cdb731c042f26d525b820/llmc/adamw.cuh#L19-L46)
  - Thien Tran `quantized-training`：[`other_optim/bf16_sr.py#L108-L122`](https://github.com/gau-nernst/quantized-training/blob/c42a7842ff6a9fe97bea54d00489e597600ae683/other_optim/bf16_sr.py#L108-L122)
- **Llama 3.2-1B BitNet 实测曲线分析（Slide 17 底部三幅图表）**：在 `Llama3.2-1B_pretrained_frozen-emb_bitnet_bs12x2048` 持续 250k 步训练对比中，启用 BF16 随机舍入（棕色曲线）与常规 BF16 舍入（绿色曲线）呈现显著差异：
  - **`hellaswag_acc`**：BF16+SR 稳定攀升至约 $0.355$（约 190k 步），而常规 BF16 在约 150k 步后即停滞在 $\sim 0.338$ 附近不再提升。
  - **`loss`**：BF16+SR 持续下降至 $\sim 2.75\text{–}2.80$，常规 BF16 滞留在 $\sim 2.85\text{–}2.90$。
  - **`grad_norm`**：BF16+SR 的梯度范数从 $0.40$ 平滑衰减至 $\sim 0.11$；而常规 BF16 的梯度范数长期悬停在 $\sim 0.30$ 无法下降——这正是**权重更新下溢**的典型病征（权重被就近舍入锁死，导致损失曲面上的残差梯度始终无法通过参数移动得到消解）。

---

## 四、低比特混合精度训练与缩放矩阵乘（Low-bit Mixed-Precision Training, Slides 18–23）

### 4.1 硬件算力动因：四代 NVIDIA GPU Tensor Core 峰值吞吐对比（Slide 19）

要真正加速训练，必须将核心计算（线性层 GEMM）卸载至低比特 Tensor Core。Slide 19 汇总了 RTX 4090（Ada Lovelace）、A100（Ampere）、H100（Hopper）与 GB200（Blackwell）四代架构的稠密（Dense）峰值算力（括号内为相对同卡 BF16 的倍率）：

| 精度与算力单位 | RTX 4090 | A100 | H100 | GB200 |
| :--- | :---: | :---: | :---: | :---: |
| **BF16 TFLOPS** | $165.2$ ($1\times$) | $312$ ($1\times$) | $989.4$ ($1\times$) | $5{,}000$ ($1\times$) |
| **INT8 TOPS** | $660.6$ ($\mathbf{4\times}$) | $624$ ($\mathbf{2\times}$) | $1{,}978.9$ ($\mathbf{2\times}$) | $10{,}000$ ($\mathbf{2\times}$) |
| **FP8 TFLOPS** | $330.3$ ($\mathbf{2\times}$) | — | $1{,}978.9$ ($\mathbf{2\times}$) | $10{,}000$ ($\mathbf{2\times}$) |
| **INT4 TOPS** | $1{,}321.2$ ($\mathbf{8\times}$) | $1{,}248$ ($\mathbf{4\times}$) | — | — |
| **FP4 TFLOPS** | — | — | — | $20{,}000$ ($\mathbf{4\times}$) |

> 注：RTX 4090 上 INT8 相对 BF16 高达 $4\times$，是因为消费级 Ada 架构对 BF16/FP8（FP32 累加）Tensor Core 做了半速限流，而 INT8（INT32 累加）保留了满血吞吐。官方架构白皮书出处见 [Ada Whitepaper](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf)、[Ampere Whitepaper](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf)、[Hopper Tensor Core](https://resources.nvidia.com/en-us-tensor-core)、[Blackwell Technical Brief](https://resources.nvidia.com/en-us-blackwell-architecture/blackwell-architecture-technical-brief)。

### 4.2 缩放低比特矩阵乘（Scaled Low-bit Matmul, Slide 20）

**核心痛点**：低比特数据类型的数值动态范围大幅缩窄，直接转型极易引发**上溢（overflow）或下溢（underflow）**：

| 数据类型（dtype） | 最小非零绝对值（`absmin`） | 最大绝对值（`absmax`） |
| :--- | :---: | :---: |
| **INT8** | $1$ | $127 / 128$ |
| **FP8 E4M3FN** | $2^{-9}$（最小次正规数） | $448$ |

**解法——缩放矩阵乘（Scaled Matmul）**：对于矩阵乘法 $(m, k) \times (k, n) = (m, n)$，**在不改动矩阵乘核心内循环（K 维归约循环）的前提下**，最简洁的硬件实现分为两步：

1. **输入预缩放**：将输入矩阵 $A, B$ 分别除以各自的缩放因子，映射到低比特有效动态范围内；
2. **输出后缩放（Epilogue 反缩放）**：在低比特 Tensor Core 完成高精度（FP32/INT32）累加后，将输出矩阵乘回对应缩放因子还原数值。

Slide 20 展示了两种无需修改内循环的经典缩放粒度：

- **张量级缩放（Tensor-wise scaling，FP8 训练常用）**：矩阵 $A$ 共用 1 个标量缩放因子 $s_A$，矩阵 $B$ 共用 1 个标量缩放因子 $s_B$，输出统一乘以 $s_A \cdot s_B$。
- **按行与按列缩放（Row-wise scaling & Column-wise scaling，INT8 PTQ 与 INT8 混合精度训练常用）**：左矩阵 $A_{(m,k)}$ 沿每一行（沿 $k$ 轴统计）分配 1 个缩放因子构成长度为 $m$ 的列向量 $s_A \in \mathbb{R}^{m \times 1}$；右矩阵 $B_{(k,n)}$ 沿每一列（沿 $k$ 轴统计）分配 1 个缩放因子构成长度为 $n$ 的行向量 $s_B \in \mathbb{R}^{1 \times n}$。输出在 Epilogue 中按外积 $(s_A \cdot s_B)$ 逐元素还原：
  $$(A B)_{i,j} = s_{A, i} \cdot s_{B, j} \sum_{t=1}^{k} \hat{A}_{i,t} \hat{B}_{t,j}$$

### 4.3 低比特混合精度训练总览（Slides 21–22）

在 **低比特混合精度训练**（Low-bit Mixed-Precision Training）中，模型权重仍以高精度（通常为 FP32）维护；对于前向与反向传播中的每一次矩阵乘 $A @ B$，均动态将 $A$ 与 $B$ 量化至低精度执行 Tensor Core GEMM。不同精度的缩放策略对比如下（Slide 21）：

| 矩阵乘精度（Matmul dtype） | 缩放策略（Scaling strategy） |
| :--- | :--- |
| **FP16** | 前向传播不缩放；反向传播使用全局损失缩放（Loss scaling） |
| **BF16** | 无需缩放（与 FP32 拥有相同的 8-bit 指数动态范围） |
| **FP8** | 对 $A$ 与 $B$ 均采用张量级缩放（Tensor-wise scaling，亦可演进至 Delayed Scaling 或行级/块级动态缩放） |
| **INT8** | 对左矩阵 $A$ 采用按行缩放（Row-wise scaling），对右矩阵 $B$ 采用按列缩放（Column-wise scaling） |

**TorchAO 工程实现与实测结果（Slide 22）**：

- Triton 缩放 INT8 矩阵乘内核：[`torchao/prototype/quantized_training/int8_mm.py#L54-L125`](https://github.com/pytorch/ao/blob/9e2a2536d56626e59618a8932e2d1e160f7f76ca/torchao/prototype/quantized_training/int8_mm.py#L54-L125)
- 自定义混合精度 Autograd 函数：[`torchao/prototype/quantized_training/int8_mixed_precision.py#L179-L219`](https://github.com/pytorch/ao/blob/9e2a2536d56626e59618a8932e2d1e160f7f76ca/torchao/prototype/quantized_training/int8_mixed_precision.py#L179-L219)
- 吞吐与收敛实验报告：[`pytorch/ao#748`](https://github.com/pytorch/ao/pull/748)

### 4.4 核心难题：INT8 仅权重量化 + INT8 矩阵乘的转置轴失配（Slide 23）

能否将“低比特仅权重存储（省显存）”与“INT8 缩放矩阵乘（提算力）”直接叠加？Slide 23 揭示了一个深刻的线性代数与硬件布局冲突。

考虑标准线性层（$X$ 为输入激活，$W$ 为权重，$Y$ 为输出，$G_Y, G_X, G_W$ 分别为损失对 $Y, X, W$ 的梯度；推导参考 [Justin Johnson EECS 442 Notes](https://web.eecs.umich.edu/~justincj/teaching/eecs442/notes/linear-backprop.html)），前向与反向共包含 **3 次 GEMM**：

$$\begin{aligned}
\text{Forward:} \quad & Y = X \cdot W^T, & (m, n) &= (m, k) \times (k, n) \\
\text{Backward (输入梯度):} \quad & G_X = G_Y \cdot W, & (m, k) &= (m, n) \times (n, k) \\
\text{Backward (权重梯度):} \quad & G_W = G_Y^T \cdot X, & (n, k) &= (n, m) \times (m, k)
\end{aligned}$$

**轴向失配分析**：

- 在前向传播 $Y = X \cdot W^T$ 中，权重 $W$ 形状为 $(n, k)$，转置后的 $W^T$ 形状为 $(k, n)$。若权重以 **Row-wise scaling** 存储（即 $W$ 的每一行共享 1 个缩放因子，共 $n$ 个），则转置为 $W^T$ 后恰好等价于 **Column-wise scaling**（沿归约维 $k$ 共享同一个缩放因子），完美契合 $X \cdot W^T$ 的 Epilogue 缩放！
- 然而，在反向传播 $G_X = G_Y \cdot W$ 中，$W_{(n, k)}$ 不再转置，其行维度 $n$ 变成了新的**归约内维**！此时 $W$ 原本的按行缩放因子（长度为 $n$）分布在了归约轴 $n$ 上，**无法提到内循环求和号之外**；同理，前向按行量化的输入激活 $X_{(m, k)}$ 在计算 $G_W = G_Y^T \cdot X$ 时，其行维 $m$ 也变成了归约内维！

Slide 23 给出了三条关键工程推论：

1. **张量级缩放（Tensor-wise scaling，如 FP8）不存在该转置轴失配问题**（单个标量在转置前后完全不变）。
2. 对于按行/按列缩放，可以在反向前先**反量化再沿另一轴重新量化**，但会引入显著的额外 HBM 访存与计算开销。
3. **QLoRA + FP8/INT8 matmul** 是个特例：QLoRA 在矩阵乘之前本来就必须先将 NF4 基础权重反量化，因此在反量化后顺带沿目标轴量化（或融合至 Kernel）的边际开销相对可控。

---

## 五、前沿低比特训练方法与开放研究方向（Slides 24–26）

### 5.1 BitNet b1.58（Slide 24）

论文：*The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits*（[`arXiv:2402.17764`](https://arxiv.org/abs/2402.17764)）。

- **权重量化**：采用张量级绝对均值（tensor-wise abs-mean）缩放，将权重映射到三值集合 $\{-1, 0, +1\}$（每个权重信息熵约 $\log_2 3 \approx 1.58$ bit）。
- **激活量化**：采用逐 Token（row-wise / per-token）绝对最大值（abs-max）缩放至 INT8。
- **训练加速与通信优化**：原论文采用量化感知训练（QAT，以高精度模拟量化），但实际上可直接利用 **INT8 Tensor Cores** 执行三值权重与 INT8 激活的矩阵乘，并在 FSDP 分布式训练中仅通过 **2-bit All-Gather** 同步权重（参考实现：[`pytorch/ao#930`](https://github.com/pytorch/ao/pull/930)），且反向传播同样可以进一步低比特量化。

### 5.2 其他代表性前沿工作（Slide 25）

1. ***Pareto-Optimal Quantized ResNet Is Mostly 4-bit***：
   - 在**相同参数量**条件下，INT8 量化训练的 ResNet 精度甚至优于 BF16 ResNet；
   - 在 **相同模型存储体积**（MB/GB）约束下，INT4 量化 ResNet 达到帕累托最优。
2. ***Binarized Neural Machine Translation***：
   - 早期面向机器翻译的二值化训练探索，直接启发了后续的 BitNet 系列架构。
3. ***Jetfire: Efficient and Accurate Transformer Pretraining with INT8 Data Flow and Per-Block Quantization***：
   - 提出 **Tile-wise / Per-Block 块级量化**（缓解 INT8 异常值与转置失配），矩阵乘直接输出低比特量化结果（quantized matmul outputs），并配套实现 **INT8 LayerNorm** 与 **INT8 GELU**，打通端到端 INT8 数据流。

### 5.3 总结与未来探索方向（Slide 26）

- **训练提速首选路径**：利用 **INT8 / FP8 Tensor Cores**；借助 `torch.compile()` 与 **Triton** 可以极低成本将其集成进 PyTorch 训练栈（例如 SwitchBack、TorchAO `Float8Linear` 等自定义 Autograd 钩子）。
- **随机舍入的广泛应用**：在任何高精度 $\to$ 低精度的转型边界都能发挥稳定作用，包括未来值得探索的**低比特 All-Reduce** 梯度同步通信。
- **开放探索方向（Ideas to explore）**：
  - **INT4 Tensor Cores 训练**（需要基于 CUTLASS 编写定制内核）；
  - **矩阵乘直接输出低比特激活**，无缝衔接低比特融合非线性算子（**low-bit RMSNorm / GELU / SiLU / SwiGLU**），消除前反向中大量的 HBM 往返与反量化瓶颈。

---

## 六、配套实战 Notebook 完整走读（`[GPU_MODE]_Quantized_training.ipynb`）

以下完整保留本讲配套 Colab Notebook 的全部 8 个可运行代码单元及其执行输出，并结合硬件数值机制进行逐段解析。

### 6.1 低比特 SGD 优化器状态实验（Cells 0–7）

Notebook 顶部引用了 PyTorch 官方 [`torch.optim.SGD`](https://pytorch.org/docs/stable/generated/torch.optim.SGD.html) 的带动量更新算法：

$$\begin{aligned}
b_t &= \mu \cdot b_{t-1} + g_t \\
\theta_t &= \theta_{t-1} - \gamma \cdot b_t
\end{aligned}$$

其中 $b_t$ 为动量缓冲（`momentum_buffer`），$\mu$ 为动量系数（`momentum = 0.9`），$\gamma$ 为学习率（`lr = 1e-4`）。

#### 实验 1：标准 FP32 SGD 基线（Cell 1）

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

#### 实验 2：BF16 优化器状态 SGD（Cell 3）

将 `momentum_buffer` 存储为 BF16，计算时显式升格（upcast）至 FP32 以保持更新精度，写回时通过 `.copy_()` 隐式降格（downcast）回 BF16：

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

> 细节注记：实验 2/3/4 在进入 `for` 循环前额外执行了一次 `grad = torch.randn(4, 4)`，因此它们的 PRNG 序列相互完全一致（便于横向对比 BF16 / 未缩放 FP8 / 缩放 FP8 三者之间的数值偏差），而与实验 1 的 `momentum_buffer` 初值略有偏移。

#### 实验 3：未缩放 FP8（E4M3FN）优化器状态 SGD（Cell 5）

直接以 `torch.float8_e4m3fn` 存储动量状态，不做动态缩放：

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

#### 实验 4：带张量级缩放（Tensor-wise Scaling）的 FP8 优化器状态 SGD（Cell 7）

当动量幅值跨度变大或极小时，未缩放的 `float8_e4m3fn`（范围仅 $2^{-9} \sim 448$）极易溢出或下溢。引入 `quantize_fp8` 动态计算张量级缩放因子 `scale = x.abs().max() / torch.finfo(DTYPE).max` 并用 `.clip(1e-12)` 防止全零张量除零，更新时先乘回 `momentum_buffer_scale` 反量化至 FP32，计算完毕后再重新量化写回：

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

在标准正态分布 $O(1)$ 幅值下，Scaled FP8 与 BF16 状态的 5 步更新误差在 $10^{-4}$ 量级以内；而在真实大模型训练中，Adam 二阶矩 $v_t$ 往往在 $10^{-10} \sim 10^{-4}$ 之间，此时若不采用带缩放的块级量化（Block-wise Scaling），未缩放 FP8 E4M3 会直接下溢归零。

---

### 6.2 INT8 随机舍入实验（Cells 8–12）

#### 实验 5：INT8 确定性更新下溢（Cell 10）

对初值为 `10` 的 INT8 标量连续 100 次加上小数 `0.2`，每次写回 INT8 都会发生截断下溢：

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

#### 实验 6：INT8 随机舍入修复（Cell 12）

$x$ 以概率 $(x - \lfloor x \rfloor)$ 向上舍入至 $\lfloor x \rfloor + 1$，否则向下舍入至 $\lfloor x \rfloor$（原 Notebook 文本此处笔误写为 $\lfloor x \rfloor + 1$，代码中正确实现了 `x.floor()`）：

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

期望增量为 $100 \times 0.2 = 20$（最终期望 $30.0$），二项分布标准差 $\sqrt{100 \times 0.2 \times 0.8} = 4.0$，实测结果 `32` 精准落在期望附近，彻底消除了停滞下溢。

---

### 6.3 BF16 位级随机舍入实验（Cells 13–15）

**硬件比特布局原理**：BF16（1 位符号 + 8 位指数 + 7 位尾数）在二进制表示上等价于 **FP32（1 位符号 + 8 位指数 + 23 位尾数）直接截断最低 16 位尾数**：

```text
FP32 (32 bits): [ S (1) | Exponent (8) | Mantissa high (7) | Mantissa low (16) ]
                |<─────────────── BF16 (16 bits) ─────────>|<── 截断的 16 位 ──>|
                |<─────────────── 0xFFFF0000 ─────────────>|<──── 0x0000FFFF ──>|
```

因此，从 FP32 向 BF16 执行随机舍入无需浮点取整操作，可以直接将 FP32 张量按位视图转换为 `int32`，对低 16 位尾数执行纯整数位运算！

#### 实验 7：BF16 常规就近舍入（RNE）的 `256.0` 锁定陷阱（Cell 14）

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

**硬件级原因**：在区间 $[128, 256)$ 内，BF16 指数为 $2^7$，相邻可表示数的间距 $\mathrm{ULP} = 2^{7-7} = 1$，因此 $200 \to 201 \to \cdots \to 256$ 每步都能精确递增；一旦到达 $256 = 2^8$，指数进位导致间距倍增至 $\mathrm{ULP} = 2^{8-7} = 2$（下一个可表示数为 $258$）。此时 $256 + 1 = 257$ 恰好位于 $256$（偶尾数）与 $258$（奇尾数）的正中点，IEEE-754 **向偶数舍入**（Round-to-Nearest-Even, RNE）每一步都将其拉回 $256.0$，造成永久卡死！

#### 实验 8：基于 `int32` 位操作的 BF16 随机舍入（Cell 15）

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

当 `x = 256.0` 加上 `1.0` 时，FP32 数值 `257.0` 的低 16 位尾数恰好为 `0x8000`（即 $2^{15} / 2^{16} = 0.5$），于是 `rand < 0x8000` 以严格 $50\%$ 的概率将尾数加 `0x10000`（进位至 `258.0`），以 $50\%$ 概率保持 `256.0`，最终在 100 步后无偏收敛到 `300.0`。

---

## 七、工程扩展参照：TorchAO / Triton 缩放 INT8 矩阵乘与自定义反向钩子（对应 Slides 22–23）

为了把讲义 Slide 22 指向的 TorchAO 原型代码（`int8_mm.py` 与 `int8_mixed_precision.py`）与前反向 3-GEMM 理论落地为可运行的工程直觉，下方给出其核心架构骨架（Triton 缩放 INT8 GEMM + PyTorch 自定义 `autograd.Function` 动态三矩阵乘钩子）：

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

    # 2. Epilogue：在写回前按 (Row-wise scale_A * Col-wise scale_B) 外积还原至 FP32/BF16
    s_a = tl.load(scale_A_ptr + offs_m, mask=offs_m < M, other=1.0)
    s_b = tl.load(scale_B_ptr + offs_n, mask=offs_n < N, other=1.0)
    out = acc.to(tl.float32) * (s_a[:, None] * s_b[None, :])
    tl.store(C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
             out.to(C_ptr.dtype.element_ty),
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))


def dynamic_quantize_rowwise_int8(x: torch.Tensor):
    """沿最后一维（即每行）动态量化为 INT8，返回 (x_q, scale_row)"""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / 127.0
    x_q = (x / scale).round().clamp(-127, 127).to(torch.int8)
    return x_q, scale.squeeze(-1)


class Int8MixedPrecisionLinearFn(torch.autograd.Function):
    """对应 Slide 22-23：前向与反向均动态按行/按列量化，解决转置轴失配"""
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
        # 1) G_X = G_Y @ W -> G_Y 按行量化 (m,n)，W 需沿 n 轴（即 W^T 的行）重新按列量化！
        gy_q, s_gy = dynamic_quantize_rowwise_int8(grad_y)
        wt_q, s_wt = dynamic_quantize_rowwise_int8(w.t().contiguous())
        grad_x = scaled_int8_mm(gy_q, wt_q.t(), s_gy, s_wt)

        # 2) G_W = G_Y^T @ X -> G_Y^T 按行量化 (n,m)，X 需沿 m 轴（即 X^T 的行）重新按列量化！
        gyt_q, s_gyt = dynamic_quantize_rowwise_int8(grad_y.t().contiguous())
        xt_q, s_xt = dynamic_quantize_rowwise_int8(x.t().contiguous())
        grad_w = scaled_int8_mm(gyt_q, xt_q.t(), s_gyt, s_xt)
        return grad_x, grad_w
```

上述骨架清晰呈现了量化训练的核心工程代价：**尽管主 GEMM 享受了 $2\times \sim 4\times$ 的 Tensor Core 峰值算力，但每次前反向的动态 `amax` 统计、量化转型与显式转置（`.t().contiguous()`）都会引入额外的 HBM 访存开销**。如何通过 Delayed Scaling、Block-wise 量化（如 Jetfire / DeepSeek-V3）以及算子融合最小化这部分开销，将在精学版中从数学与硬件架构层面展开彻底解剖。
