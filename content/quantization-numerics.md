---
title: 稀疏、低比特算子、量化训练与 AI 数值学（L11/30/38/42/84）
---

本模块整合 GPU MODE 课程中围绕**低精度计算、结构化稀疏与计算机数值学**的五场核心讲座，涵盖从顶层 PyTorch 生态到 Tensor Core 指令级优化的完整技术栈：

- **Lecture 11（Jesse Cai）**：PyTorch 中的 GPU 稀疏计算与 Ampere+ 2:4 半结构化稀疏（推理与训练流水线）。
- **Lecture 30（Thien Tran / gau-nernst）**：量化训练（低比特优化器、随机舍入、FP8/INT8 混合精度训练与 BitNet 1.58-bit）。
- **Lecture 38（torchao 低比特核函数团队）**：1–8 bit 通用低比特核函数架构、高效位解包（Bitpacking / Valpacking）与 GPU W4A16 寄存器级反量化。
- **Lecture 42（Erik Schultheis）**：Turing 架构（`sm_75`）INT8 Tensor Core 矩阵乘法六阶段优化实战。
- **Lecture 84（Paulius Micikevicius）**：AI 数值学基础、IEEE-754 浮点编码、OCP MXFP/NVFP4 微缩放格式与硬件浮点精度陷阱。

---

## Lecture 11：GPU 稀疏计算与 2:4 半结构化稀疏（Jesse Cai）

> **主讲人**：Jesse Cai（Meta / PyTorch Core 架构优化团队）｜**上游源文件**：`upstream/lecture_011/sparsity.pptx`<d-footnote>Jesse Cai, <em>GPU Sparsity</em> (2024-03-21), PyTorch Core / torchao 稀疏计算专题。参见上游 <code>upstream/lecture_011/sparsity.pptx</code>。</d-footnote>

### 11.1 稀疏化的双重目标与格式频谱

神经网络剪枝（Pruning）的历史可追溯至 1989 年 LeCun、Denker 与 Solla（及 Hinton 团队相关工作）提出的 *Optimal Brain Damage*。稀疏化工程始终围绕两个相互制衡的维度展开：

1. **精度（Accuracy）**：将模型中冗余参数置零，同时尽可能维持下游任务指标。
2. **性能（Performance）**：在硬件执行中**真正跳过乘零运算**。若仍沿用稠密矩阵乘法（Dense GEMM）去计算 $0 \times 1231231$，硬件耗时与计算非零乘法完全相同。

要跳过零值计算，必须借助**稀疏存储格式 + 专用稀疏核函数**，将非零数值（Data）与位置索引（Structure/Metadata）分离存储。例如 COO（Coordinate）格式存储稀疏矩阵的 `(row, col)` 坐标与值，但在 GPU 上，由于 SM 与 Warp 围绕规则分块（Tile/Block）高度并行，不同稀疏粒度的硬件效率差异悬殊：

| 稀疏形态 | 典型稀疏度 | 精度恢复难度 | GPU 硬件加速特征 |
| :--- | :--- | :--- | :--- |
| **非结构化稀疏（Unstructured, COO/CSR）** | $>99\%$ 才可超越稠密 | 极易（灵活性最高） | 难以按 Warp/Tile 并行，访存不规则、控制流发散 |
| **结构化剪枝（Structured, 删整行/通道）** | 任意 | 困难（精度损失大） | 直接复用稠密 GEMM 核函数，无索引开销 |
| **2:4 半结构化稀疏（Semi-Structured, M:N）** | 固定 $50\%$ | 较易（单次剪枝 + 重训练） | Ampere+ Sparse Tensor Core 硬件原生支持，理论 $2\times$ 算力，实测平均约 $1.6\times$ |
| **块稀疏（Block Sparsity）** | $80\%\text{–}90\%$ | 中等（需 Superblock / DRESS 算法） | 大分块下加速显著（$90\%$ 稀疏度最高可达 $\sim 3.4\times$） |

### 11.2 Ampere+ Sparse Tensor Core 与 2:4 压缩格式

**2:4 半结构化稀疏**（又称精细结构化稀疏或 M:N 稀疏）要求沿矩阵内积规约维（$K$ 维）每连续 4 个元素中**恰好有 2 个零值**（可按 Strip 或 Tile 模式施加约束）。NVIDIA 自 Ampere（`sm_80`）架构起在 Tensor Core 内部引入硬件多路选择器（MUX），能够直接根据压缩元数据从稠密操作数 $B$ 中挑选对应的 2 个元素参与乘累加（SpMMA），从而将矩阵乘理论吞吐量翻倍（$2\times$）。

其压缩存储布局由两部分组成：
- **压缩数值张量（Compressed Values）**：仅存储非零元素，体量为原矩阵的 $50\%$（形状从 $M \times K$ 压缩为 $M \times \frac{K}{2}$）。
- **压缩元数据（Metadata）**：每个非零元素在长度为 4 的窗口中共有 4 个可能位置，需要 $2\text{ bit}$ 编码索引。对于 FP16（16-bit）权重，每 4 个元素原本占 $64\text{ bit}$，压缩后 2 个非零元占 $32\text{ bit}$，对应 2 个位置索引占 $4\text{ bit}$，总存储占比为：

$$\frac{32 + 4}{64} = \frac{36}{64} = \frac{9}{16} = 56.25\%$$

在底层后端方面，PyTorch 同时集成了 **cuSPARSELt** 与 **CUTLASS** 两种 2:4 稀疏后端。下图展示了 cuSPARSELt 执行 2:4 剪枝、压缩与重复矩阵乘法的标准 API 流水线：

![cuSPARSELt 2:4 剪枝、压缩与稀疏矩阵乘 API 流水线：左操作数 A 经剪枝与压缩后送入 Sparse Tensor Core 与稠密矩阵 B 计算 D = A * B](/assets/images/lecture_011/cusparselt_workflow.png)

### 11.3 PyTorch API、转置融合与推理/块稀疏基准

在 PyTorch 推理侧，只需按 2:4 模式将权重置零，随后调用 `to_sparse_semi_structured` 即可转换为压缩张量子类，并与 `torch.compile` 协同工作。需要注意的是，Sparse Tensor Core 硬件指令要求**第一个操作数（左矩阵）必须为稀疏矩阵**。线性层前向计算 $Y = X W^T$ 中，权重 $W$ 位于右侧，因此 PyTorch 利用双转置恒等式将计算重写为：

$$X W^T = \left((X W^T)^T\right)^T = \left(W X^T\right)^T$$

借助 `torch.compile`（TorchInductor），外围转置操作可以与相邻算子融合，避免额外的全局内存读写开销。

#### 2:4 稀疏精度与端到端基准

采用 NVIDIA 提出的标准“先按幅值 2:4 剪枝，再以原超参重训练”配方，典型视觉与 NLP 模型在 FP16 下几乎无损：

| 模型 | 数据集 | 评估指标 | Dense FP16 | 2:4 Sparse FP16 |
| :--- | :--- | :--- | :--- | :--- |
| ResNet-50 | ImageNet | Top-1 | 76.1 | 76.2 |
| ResNeXt-101_32x8d | ImageNet | Top-1 | 79.3 | 79.3 |
| Xception | ImageNet | Top-1 | 79.2 | 79.2 |
| SSD-RN50 | COCO2017 | bbAP | 24.8 | 24.8 |
| MaskRCNN-RN50 | COCO2017 | bbAP | 37.9 | 37.9 |
| FairSeq Transformer | WMT'14 EN-DE | BLEU | 28.2 | 28.5 |
| BERT-Large | SQuAD v1.1 | F1 | 91.9 | 91.9 |

在 **SAM ViT-H** 图像编码器（`batch_size = 32`）的端到端优化对比中，2:4 稀疏化配合 `torch.compile` + SDPA 将吞吐从原生 FP16 的 `13.52 img/s` 提升至 `23.03 img/s`，显存从 `56.5 GB` 降至 `28.0 GB`；但若仅做零样本幅值剪枝（未经重训练），COCO 2017 val 精度会从 `0.5842` 跌至 `0.5331`，直观凸显了剪枝后精度恢复配方的重要性：

![SAM ViT-H 图像编码器（bs=32）在 FP16、torch.compile、SDPA、INT8 量化与 2:4 稀疏下的吞吐、峰值显存与 COCO 2017 验证精度对比](/assets/images/lecture_011/sam_vith_benchmark.png)

对于**块稀疏（Block Sparsity）**，在 ViT-L 的 MLP 层（`batch_size = 256`）微基准测试表明，块尺寸必须足够大（$\ge 32$）才能填满 Tensor Core 分块并超越稠密基线：

| 层与稀疏度 | `blocksize = 8` | `blocksize = 16` | `blocksize = 32` | `blocksize = 64` |
| :--- | :--- | :--- | :--- | :--- |
| MLP 1（$90\%$ 稀疏） | $0.007\times$ | $0.509\times$ | $1.439\times$ | $2.202\times$ |
| MLP 1（$80\%$ 稀疏） | $0.003\times$ | $0.262\times$ | $0.666\times$ | $1.776\times$ |
| MLP 2（$90\%$ 稀疏） | $0.008\times$ | $0.429\times$ | $1.073\times$ | $1.631\times$ |
| MLP 2（$80\%$ 稀疏） | $0.004\times$ | $0.280\times$ | $0.795\times$ | $1.251\times$ |

配合 Superblock 算法，块稀疏在 ImageNet ViT-L 上取得了 $1.44\times$ 端到端加速（Top-1 精度 $78 \to 76$）。

### 11.4 2:4 稀疏训练：运行时双路压缩与自定义 Autograd

将 2:4 稀疏推向**训练阶段**的核心判据是不等式：

$$T(\text{sparsify}) + T(\text{sparse\_mm}) < T(\text{dense\_mm})$$

与推理阶段相比，2:4 稀疏训练在系统约束上存在本质区别：

![2:4 稀疏推理（离线压缩一次、仅需 W）与 2:4 稀疏训练（运行时通过 xops.sparsify24 同时生成前向 W 与反向转置 W_t 的压缩格式）对比](/assets/images/lecture_011/sparse24_infer_vs_train.png)

- **推理（Inference）**：同时获得算力与显存加速；剪枝压缩在离线阶段完成；仅需保存压缩权重 $W$；输出可返回非连续 View 并交由 `torch.compile` 融合后续转置。
- **训练（Training）**：主要获取算力收益，显存反而略有增加（约 $9/8$ 倍，因需保留原权重或双方向压缩态）；稀疏化必须在运行时动态执行；前向需要 $X_{\text{compressed}}$，反向权重梯度计算需要转置压缩态 $X^T_{\text{compressed}}$；分布式集合通信（All-Reduce）前需要连续输出缓冲区（需在 cuSPARSELt 内部融合转置）。

xFormers 在 DINO（ImageNet-1k）上对激活施加 2:4 稀疏训练，取得了 **10%–20% 端到端训练加速**（精度仅下降 1.1 个百分点：81.6 → 80.5；在较温和配置下约 0.5% 差距）。其核心 PyTorch `autograd.Function` 实现如下（源自讲座源码截图）：

```python
class _Sparsify24Func(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, algo: str, gradient: str, backend: str):
        if gradient not in [GRADIENT_SP24, GRADIENT_DENSE]:
            raise ValueError(f"Invalid gradient type: '{gradient}'.")
        if not isinstance(x, Sparse24Tensor):
            # 运行时一次计算同时产出前向压缩态 (packed, meta) 与反向转置压缩态 (packed_t, meta_t)
            (packed, meta, packed_t, meta_t, threads_masks) = SparsifyBothWays.OPERATOR(
                x, algorithm=algo, backend=backend
            )
            cls = (
                Sparse24TensorCutlass
                if backend == BACKEND_CUTLASS
                else Sparse24TensorCuSparseLt
            )
            out = cls(
                x.shape, packed=packed, meta=meta,
                packed_t=packed_t, meta_t=meta_t,
                threads_masks=threads_masks, requires_grad=False,
            )
        else:
            out = x
        ctx.threads_masks = out.threads_masks
        ctx.meta, ctx.meta_t = out.meta, out.meta_t
        ctx.dtype, ctx.gradient = out.dtype, gradient
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if isinstance(grad_out, Sparse24Tensor):
            return grad_out, None, None, None
        if ctx.gradient == GRADIENT_SP24:
            # 复用前向保存的掩码将上游梯度同步稀疏化
            packed, packed_t = SparsifyApply.OPERATOR(grad_out, ctx.threads_masks)
            grad_in = Sparse24TensorCutlass(
                grad_out.shape, packed, ctx.meta, packed_t, ctx.meta_t,
                ctx.threads_masks, requires_grad=grad_out.requires_grad,
            )
        elif ctx.gradient == GRADIENT_DENSE:
            grad_in = SparsifyApplyDenseOutput.OPERATOR(grad_out, ctx.threads_masks)
        return grad_in, None, None, None
```

讲座最后总结了多项开放工程课题：TorchDynamo 在对返回张量子类的自定义 `autograd.Function` 做图捕获时如何处理稠密梯度回传；前向与转置压缩张量非零元素相同但排布 Swizzle 不同，能否复用同一份显存；融合通道置换（SHFL-BW）与 2:4 稀疏以放宽剪枝约束提升精度；以及将反量化与转置进一步融合进 CUTLASS 稀疏核函数中。

---

## Lecture 30：低比特与量化训练（Thien Tran / gau-nernst）

> **主讲人**：Thien Tran（`@gau-nernst`）｜**上游源文件**：`upstream/lecture_030/[GPU-MODE] Quantized training (20241006).pdf` 与 `[GPU_MODE]_Quantized_training.ipynb`<d-footnote>Thien Tran, <em>Quantized Training (or Low-Bit Training)</em> (2024-10-06), 涵盖 <code>torchao</code> 低比特优化器、随机舍入与 INT8/FP8 混合精度训练。参见上游 <code>upstream/lecture_030/</code>。</d-footnote>

### 30.1 为什么量化训练远难于量化推理？

训练后量化（PTQ）只需处理前向推理（Weight-only、Dynamic 激活-权重或 Static 激活-权重）。而**分布式训练**数据流还包含**反向传播（Backward）**、**优化器更新（Optimizer Step）**以及节点间的**集合通信（All-Gather / All-Reduce）**，涉及激活、梯度、模型参数与优化器状态四类张量。量化训练的核心挑战包括：

1. **激活离群值（Activation Outliers）与梯度动态范围**：反向传播的激活梯度分布跨越数十个数量级，极易在低位宽格式下发生上溢（Overflow）或下溢（Underflow）。
2. **主权重更新下溢（Weight-Update Underflow）**：学习率通常在 $10^{-4}\text{–}10^{-5}$ 量级，当低比特权重吸收微小更新量时，直接舍入会被完全截断吞没。
3. **转置轴缩放冲突**：同一权重矩阵在前向与反向中分别以 $W^T$ 和 $W$ 参与乘累加，导致行级缩放（Row-wise）与列级缩放（Col-wise）出现轴向失配。

### 30.2 低比特优化器（Low-bit Optimizers）

对于一个 8B 参数量的大语言模型，Adam 优化器需要维护一阶矩与二阶矩两个状态张量，其显存占用随位宽线性下降：

| 优化器状态精度 | 8B 模型 Adam 状态显存公式 | 总占用 |
| :--- | :--- | :--- |
| FP32 Adam | $8\times 10^9 \times 2 \times 4\text{ B}$ | **64 GB** |
| BF16 Adam | $8\times 10^9 \times 2 \times 2\text{ B}$ | **32 GB** |
| 8-bit Adam | $8\times 10^9 \times 2 \times 1\text{ B}$ | **16 GB** |
| 4-bit Adam | $8\times 10^9 \times 2 \times 0.5\text{ B}$ | **8 GB** |

低比特优化器的核心系统约束在于**绝不可在 Global Memory 中物化反量化后的高精状态张量**——否则内存带宽与峰值显存均会崩塌。正确的实现方式是将**反量化（DQ）→ 优化器更新逻辑 → 量化（Q）**全部融合在单次核函数的 Shared Memory / 寄存器内完成；同时由于融合核函数仅持有局部线程块数据，量化必须采用**小分组/分块尺寸（Small Block-Size）**。

在 `torchao`（`prototype/low_bit_optim`）中，通过 PyTorch 张量子类拦截 `aten.lerp.Scalar` 与 `aten.copy_.default` 即可对标准优化器无侵入透明接入。配套 Notebook 演示了从 FP32 SGD 逐步演化至**带张量级缩放的 FP8（`float8_e4m3fn`）优化器状态**：

```python
import torch
from torch import Tensor

DTYPE = torch.float8_e4m3fn

def quantize_fp8(x: Tensor):
    scale = x.abs().max() / torch.finfo(DTYPE).max
    quantized_x = (x / scale.clip(1e-12)).to(DTYPE)
    return quantized_x, scale

def sgd_scaled_fp8(
    p: Tensor, grad: Tensor,
    momentum_buffer: Tensor, momentum_buffer_scale: Tensor,
    lr: float, momentum: float,
):
    # 在 FP32 中反量化并完成动量更新
    new_momentum_buffer = momentum_buffer.float() * momentum_buffer_scale * momentum + grad
    new_p = p - lr * new_momentum_buffer

    # 重新量化并写回低比特优化器状态
    new_q, new_scale = quantize_fp8(new_momentum_buffer)
    momentum_buffer.copy_(new_q)
    momentum_buffer_scale.copy_(new_scale)
    p.copy_(new_p)
```

### 30.3 权重更新下溢与随机舍入（Stochastic Rounding）

标准 FP16/BF16 混合精度训练仍需保留一份 **FP32 主权重（Master Weight）** 用于优化器更新；QLoRA 则冻结 NF4 基座权重，仅以高精训练 LoRA 旁路。若试图彻底移除 FP32 主权重、直接更新低比特参数 $p_{t+1} = p_t - \text{lr} \cdot \text{Optim}(p_t, g_t, m_t, t)$，就会遭遇**权重更新下溢**：

- **INT8 示例**：`x = 10`，连续 100 次执行 `x.copy_(x + 0.2)`，期望结果 `30.0`，实际因每次 `10.2` 均截断回 `10`，最终停滞在 `10`。
- **BF16 示例**：`x = 200.0`，连续 100 次执行 `x.copy_(x + 1.0)`，期望结果 `300.0`，实际当 `x` 达到 `256.0`（$2^8$）时，BF16（7 位尾数）的相邻可表示间隔 $\text{ULP}(256) = 2^{8-7} = 2.0$，加 `1.0` 按最近偶数舍入（RNE）归回 `256.0`，最终停滞在 `256.0`。

**随机舍入（Stochastic Rounding, SR）** 通过概率取整打破这一瓶颈：实数 $x$ 以概率 $p = x - \lfloor x \rfloor$ 向上取整至 $\lfloor x \rfloor + 1$，以概率 $1-p$ 向下取整至 $\lfloor x \rfloor$，满足严格无偏期望：

$$\mathbb{E}[\text{SR}(x)] = (x - \lfloor x \rfloor)(\lfloor x \rfloor + 1) + (1 - x + \lfloor x \rfloor)\lfloor x \rfloor = x$$

在多步小梯度累加下，参数期望沿正确轨迹前进。对于 **FP32 → BF16**，因 BF16 直接截取 FP32 的高 16 位，无需昂贵的浮点运算，直接对底层 `int32` 位模式操作即可实现极速随机舍入（源自 Notebook 与 `llm.c`）：

```python
def bf16_sr(x: torch.Tensor):  # 输入 x 为 FP32
    x_i32 = x.view(torch.int32)
    x_floor = x_i32 & 0xFFFF0000          # 截断低 16 位
    rand = torch.empty(x.shape, dtype=torch.int32, device=x.device).random_()
    rand = rand & 0xFFFF                  # 仅取低 16 位均匀随机整数
    # 若随机数小于被截断的低 16 位，则向第 16 位进位 (+0x10000)
    out = torch.where(rand < (x_i32 & 0xFFFF), x_floor + 0x10000, x_floor)
    return out.view(torch.float32).bfloat16()
```

实测对 `x = torch.tensor(200, dtype=torch.bfloat16)` 执行 100 次 `bf16_sr(x.float() + 1)`，结果从停滞的 `256.0` 恢复至精确的 `300.0`（INT8 仅靠权重随机舍入在行级缩放下目前仍存在显存缩减不理想与量化开销问题，微调场景 QLoRA 更简洁；但 BF16 + SR 无主权重训练已在工程中证实有效）。

### 30.4 低比特混合精度矩阵乘与硬件算力倍率

为了真正让训练提速（"make GPUs go brrr"），必须调用低比特 Tensor Core 执行 $A @ B$。各代 NVIDIA GPU 的稠密峰值算力倍率（相对于 BF16）如下：

| 精度格式 | RTX 4090 (Ada) | A100 (Ampere) | H100 (Hopper) | GB200 (Blackwell) |
| :--- | :--- | :--- | :--- | :--- |
| **BF16 TFLOPS** | 165.2 ($1\times$) | 312 ($1\times$) | 989.4 ($1\times$) | 5,000 ($1\times$) |
| **INT8 TOPS** | 660.6 ($4\times$) | 624 ($2\times$) | 1,978.9 ($2\times$) | 10,000 ($2\times$) |
| **FP8 TFLOPS** | 330.3 ($2\times$) | — | 1,978.9 ($2\times$) | 10,000 ($2\times$) |
| **INT4 TOPS** | 1,321.2 ($8\times$) | 1,248 ($4\times$) | — | — |
| **FP4 TFLOPS** | — | — | — | 20,000 ($4\times$) |

由于 INT8 绝对值范围仅为 $[1, 127]$、FP8 E4M3FN 仅为 $[2^{-9}, 448]$，必须采用**缩放矩阵乘（Scaled Matmul）**：在不改动 GEMM 内层循环的前提下，先将输入缩放至低比特范围，在 Epilogue 阶段乘回缩放因子：

| 矩阵乘精度 | 典型缩放策略 | 说明 |
| :--- | :--- | :--- |
| **FP16** | 前向不缩放；反向全局 Loss Scaling | 防止小梯度下溢 |
| **BF16** | 无需缩放 | 指数位宽与 FP32 一致 |
| **FP8** | A 与 B 均采用 Tensor-wise（或 Block-wise）缩放；前向常选 E4M3，反向梯度配 E5M2 | 延迟缩放（Delayed Scaling）复用历史 `amax` 避免同步开销，动态缩放（Dynamic Scaling）实时统计精度更稳 |
| **INT8** | A 采用 Row-wise 缩放，B 采用 Column-wise 缩放 | Triton / CUTLASS 在 Epilogue 乘以 $s_A \otimes s_B^T$ |

#### 前向与反向的缩放轴向矛盾

考虑线性层的前向与反向矩阵乘法：

$$\text{Forward: } Y = X W^T \quad (m,n)=(m,k)\times(k,n)$$

$$\text{Backward: } G_X = G_Y W \quad (m,k)=(m,n)\times(n,k), \qquad G_W = G_Y^T X \quad (n,k)=(n,m)\times(m,k)$$

若试图同时做 **INT8 权重量化存储 + INT8 矩阵乘加速**：前向对 $W$（或 $W^T$ 的列）施加的 Row-wise 缩放，在反向计算 $G_X = G_Y W$ 时沿 $n$ 维（归约轴！）变成了 Column-wise 缩放，导致每个内积累加项乘以不同的缩放因子，无法在 Epilogue 统一还原！解决方案包括：采用 Tensor-wise 缩放（无轴向冲突）、Block-wise / Tile-wise 缩放（如 **Jetfire**），或在反向前反量化后沿另一轴重新量化（引入额外开销）。

### 30.5 BitNet 1.58-bit、STE 与前沿低比特数据流

在极低比特训练中，量化操作 $\text{round}(\cdot)$ 梯度几乎处处为零，通常借助**直通估计器（Straight-Through Estimator, STE）**在反向传播中将量化节点近似为恒等映射（$\frac{\partial Q(x)}{\partial x} \approx 1$）。讲座特别介绍了 **BitNet b1.58**（Ma et al., 2024）：
- **权重**：按张量级平均绝对值（abs-mean）缩放量化为三值 $\{-1, 0, +1\}$（每个参数信息量 $\log_2 3 \approx 1.58\text{ bit}$）。
- **激活**：按 Token 级（Row-wise）绝对最大值量化为 INT8。
- **系统收益**：可直接调用 **INT8 Tensor Core** 计算（且 FSDP 参数集合通信 `all-gather` 仅需传输 2-bit 权重）。

此外，**Jetfire** 进一步探索了分块（Tile-wise）INT8 量化与全程 INT8 数据流（包含 INT8 LayerNorm 与 INT8 GELU），避免了矩阵乘之间反复高精度回写。

---

## Lecture 38：低比特核函数设计与极致位解包（torchao / W4A16）

> **主题**：torchao 1–8 bit 通用低比特核函数架构（ARM CPU / ExecuTorch）与 GPU W4A16/Marlin 寄存器级解包｜**上游源文件**：`upstream/lecture_038/lowbit_kernels.pdf`<d-footnote>PyTorch / torchao Team, <em>Lowbit Kernels</em> (Lecture 38), 涵盖 <code>torchao</code> 1–8 bit 通用低比特算子、位打包格式与 ExecuTorch/torchchat 实测数据。参见上游 <code>upstream/lecture_038/lowbit_kernels.pdf</code>。</d-footnote>

### 38.1 仿射量化与量化域整数点积展开

在低比特仅权重量化（Weight-Only）与动态激活-低比特权重（`A8Wx`）线性算子中，一组 FP32 权重 $w_1,\dots,w_n$ 采用**仿射量化（Affine Quantization）**表示为 $x$-bit 整数 $q_1,\dots,q_n$、FP32 缩放因子 $s$ 以及可选的 $x$-bit 零点 $z$：

$$w_i = s \cdot (q_i - z) \quad \text{（非对称）}, \qquad w_i = s \cdot q_i \quad \text{（对称，无零点）}$$

例如一组 4 个 FP32 权重 $[-6.6, -2.2, 1.1, -1.1]$，取 $s = 1.1, z = 2$，即可精确编码为整数 $[-4, 0, 3, 1]$。

若激活 $v^a$ 采用动态 8-bit 量化（缩放 $s^a$、零点 $z^a$），权重 $v^w$ 沿内积维 $k$ 划分为 $G$ 个量化组（每组 $g$ 具有缩放 $s_g^w$、零点 $z_g^w$，组内元素数记为 $n_g$），则 FP32 点积可在整数域完全展开：

$$v^a \cdot v^w = \sum_{g=1}^{G} s^a s_g^w \left[ \left(\sum_{i:g(i)=g} q_i^a q_i^w\right) - z_g^w \left(\sum_{i:g(i)=g} q_i^a\right) - z^a \left(\sum_{i:g(i)=g} q_i^w\right) + n_g z^a z_g^w \right]$$

核心工程洞察在于：第一项 $\sum q_i^a q_i^w$ 通过高效整数 SIMD/Tensor Core 点积指令计算；第三项 $\sum q_i^w$ 仅依赖权重，可在离线权重打包阶段**预计算**；第二项 $\sum q_i^a$ 在动态量化激活时顺带归约得到，从而彻底免除了内循环中的浮点乘加。

### 38.2 双层解耦算子架构与 PyTorch / ExecuTorch 代码共享

`torchao` 为 1–8 bit 线性层与 Embedding 算子设计了清晰的两级架构，覆盖 PyTorch Eager、`torch.compile`、AOTI 与 ExecuTorch 全端部署：

1. **Top-level（多线程算子层）**：负责将 $M\times K$ 与 $K\times N$ 矩阵划分为外层块 `mc × K` 与 `K × nc`，并跨线程分发；对底层微核完全无感知，允许第三方硬件厂商（如 Arm KleidiAI）通过 `ukernel config` 结构体注册自定义函数指针（准备激活、准备权重、执行微核）实现无缝替换。
2. **Bottom-level（单线程向量化通用微核层）**：将内层块划分为 `mr × nr` 微块，针对 1–8 bit 权重采用模块化设计——**可插拔位解包例程（如 `int3 → int8 unpack`）+ 可插拔 `int8` GEMV 矩阵乘微核**（目前包含 24 种 ARM GEMV 变体，按 Tile 尺寸及是否含权重零点划分）。

由于 PyTorch 与 ExecuTorch 不共享张量类、算子注册机制及并行运行时，`torchao` 通过三项工程规范实现 100% 核函数代码复用：
- 所有底层核函数仅接受**裸指针（Raw Pointers）**而非 `at::Tensor`；
- 将顶层线性算子实现于公共 C++ 头文件中，分别被 PyTorch 和 ExecuTorch 的注册文件包含；
- 抽象统一并行原语 `torchao::parallel_1d`，根据编译期宏展开为 `at::parallel_for`（PyTorch）或 ExecuTorch 线程池。

### 38.3 极致位打包（Bitpacking）与 Valpacking 数据布局

对于非 2 的幂次位宽（如 3-bit），打包格式直接决定解包指令数与 LLM 解码延迟。将 **8 个 3-bit 权重打包进 3 个字节（24 bit）** 时，存在两种典型排布：

- **Format 1（朴素跨字节顺序紧密排布）**：多个 3-bit 值跨越字节边界，解包 8 个元素需执行 **13 次 SHIFT + 15 次 AND + 8 次 OR**（共 36 条位运算指令）。
- **Format 2（对齐切分排布）**：每个字节优先完整存放 2 个 3-bit 值（占 6 bit），余下 2 bit 集中存放第 7、8 个值的高/低位切片，大幅减少跨字节拼接。解包仅需 **7 次 SHIFT + 10 次 AND + 2 次 OR**（共 19 条指令）。

实测表明，Format 2 使解包速度提升 **1.60×**，带动端到端 LLM Decode 速度直接提升 **1.23×**！

此外，微核在内存中不采用传统的行主序或列主序，而是采用 **Valpacking** 布局：以同时计算 2 列权重、每次步进 4 个激活为例，直接将这两列对应的连续 8 个权重（4 行 × 2 列）在内存中紧密相邻存放，使单次向量化加载即可同时喂给 2 个点积通道，彻底消除跨步访存。

在 Apple M1 Mac Pro（8 性能核 + 2 能效核，32 GB RAM，6 线程，`torchchat`）上运行 **Llama 3.1 8B Decode** 的实测结果如下：

| 权重位宽 $x$ | `torch.compile` (tok/s) | `ExecuTorch` (tok/s) | ExecuTorch PTE 模型体积 (GiB) |
| :---: | :---: | :---: | :---: |
| **1-bit** | 24.18 | 17.86 | 1.46 |
| **2-bit** | **27.02** | 19.65 | 2.46 |
| **3-bit** | 21.01 | **22.25** | 3.46 |
| **4-bit** | 19.51 | 19.47 | 4.47 |
| **5-bit** | 14.78 | 16.34 | 5.47 |
| **6-bit** | 12.80 | 13.61 | 6.47 |
| **7-bit** | 8.16 | 11.73 | 7.48 |

### 38.4 GPU 端低比特算子（W4A16 / Marlin / Machete）核心技巧

将上述“低比特存储 + 寄存器实时解包”思想映射到 GPU 大模型解码（Batch Size 较小、严重受限于 HBM 带宽的 **Memory-Bandwidth Bound** 阶段），衍生出 **W4A16**（4-bit 权重 + FP16 激活）与 **W4A8**（4-bit 权重 + FP8 激活）高性能核函数（代表实现：Marlin、Machete）：

1. **绕过 `I2F` 指令瓶颈的 Magic Bias 快速反量化**：在 NVIDIA GPU 上，将 4-bit 整数直接逐个转为 FP16 若依赖标量 `I2F`（Integer-to-Float）指令，会在解包阶段耗尽非 Tensor Core 的 ALU 吞吐。高性能 GPU 核函数将 8 个 INT4 打包在单个 `uint32_t` 中，结合：
   - **`prmt.b32`**：单周期在寄存器内完成字节重排；
   - **`lop3.b32`**：单条指令完成任意三输入布尔查找表（如同时完成位掩码 `& 0x000F000F` 与按位或 `| 0x64006400`）；
   - **IEEE-754 Magic Bias 技巧**：向 FP16 尾数低 4 位直接拼接指数偏置 `0x6400`（对应 FP16 数值 $1024.0 = 2^{10}$，该区间相邻 FP16 间距恰好为 $1.0$！），再用单条 `sub.f16x2` 减去 `1024.0`（或合并零点偏移 `1024 + z`），无需任何 `I2F` 指令即可在极少周期内批量将 2 个 INT4 转换为 `half2`！
2. **反量化与 Tensor Core MMA 异步流水线融合（Marlin / Machete）**：权重离线按 Tensor Core Fragment 布局预重排（类似 Valpacking）；运行时通过 `cp.async`（Ampere）或 TMA（Hopper）异步双缓冲加载 4-bit 压缩权重与分组缩放因子至 Shared Memory，在寄存器内将反量化 `lop3` + `fma.f16x2` 与 `mma.sync` / `wgmma` 指令交错调度，并借助 Split-K 全局归约保证小 Batch 下打满所有 SM。

---

## Lecture 42：Turing 架构 INT8 Tensor Core 矩阵乘法实战（Erik Schultheis）

> **主讲人**：Erik Schultheis（Aalto University, Helsinki）｜**上游源文件**：`upstream/lecture_042/int8_mm_turing.pdf`<d-footnote>Erik Schultheis, <em>8-Bit Integer Matmul on Turing GPUs (Part I): Using Tensorcores without Inline Assembly</em> (2025-02-08), Aalto University PPC 课程实践。参见上游 <code>upstream/lecture_042/int8_mm_turing.pdf</code>。</d-footnote>

### 42.1 教学动机、硬件目标与矩阵乘测试方法学

为何选择 **INT8 × INT8 → INT32** 作为 Tensor Core 教学载体？
1. **硬件覆盖面广**：从 CPU AVX512-VNNI、CUDA 非 Tensor Core 的 `dp4a` 四元素点积指令，到 Turing (`sm_75`) 及更新架构的整数 Tensor Core（IMMA）。
2. **完全确定性与可测试性**：整数加法严格满足结合律，无论如何改变分块与规约顺序，结果均比特级一致，彻底免除浮点容差校准困扰。

实验平台为 **Quadro RTX 4000（Turing TU104，`sm_75`）**，INT8 Tensor Core 理论极限（Speed-of-Light, SOL）约为 **114 TOPS**。测试规模为规则大尺寸方阵 $m=n=k=15040$（均为 16 的倍数）。由于 Turing 无 `cp.async`、无异步 WGMMA、无 2:4 稀疏硬件，可聚焦于最纯粹的 Tensor Core 访存与布局优化。

在**核函数正确性验证**方面，讲座强调“仅测随机矩阵远远不够”：
- **开发者诊断用例**：小矩阵（定位边界）、**大矩阵 × 单位矩阵 $I$**（一眼识别行列错位/转置错误）、**常数分块矩阵**（通过错误的空间几何图案反推索引 Bug）。
- **低开销计算校验**：除了比对 cuBLAS，可使用 **Freivalds 随机算法**——随机生成向量 $x$，仅用 $O(n^2)$ 的矩阵向量乘验证 $Cx \stackrel{?}{=} A(Bx)$，即可在比 $O(n^3)$ 慢速参考实现快数个数量级的前提下高概率捕获错误。

### 42.2 底层 PTX 指令与 CUDA WMMA 接口

在 Turing（`sm_75`）底层 PTX 层面，INT8 Tensor Core 对应 `mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32` 指令（单条指令由整个 Warp 协作计算 $8\times 8\times 16$ 的 INT8 乘累加至 INT32），并配有 `ldmatrix.sync.aligned` 指令以 8×8 矩阵块形式从 Shared Memory 高效载入寄存器。

本讲展示了**不写一行内联 PTX 汇编**，仅凭 CUDA C++ `nvcuda::wmma` 接口（底层由编译器映射至上述 `imma` 指令）即可实现近 $8\times$ 加速的完整工程演进。

### 42.3 六阶段渐进优化实录与 Nsight Compute 诊断

#### 阶段 1：朴素 Row-Major WMMA（1482.5 ms）

每个 Warp 负责计算 $16\times 16$ 的输出 Fragment（每线程持有 8 个 `int32_t` 累加器）：

```cpp
// 16 x 16 输出 Fragment / Warp => 8 个 int32 累加器 / Thread
using result_t     = wmma::fragment<wmma::accumulator, 16, 16, 16, int32_t>;
using x_fragment_t = wmma::fragment<wmma::matrix_a,    16, 16, 16, int8_t, wmma::row_major>;
using y_fragment_t = wmma::fragment<wmma::matrix_b,    16, 16, 16, int8_t, wmma::row_major>;

result_t v;
wmma::fill_fragment(v, 0);
for (int l = 0; l < k; l += 16) {
    x_fragment_t x; y_fragment_t y;
    wmma::load_matrix_sync(x, A + i * 16 * k + l, k);
    wmma::load_matrix_sync(y, B + j * 16 + l * n, n);  // 沿 k 维跨步访存！
    wmma::mma_sync(v, x, y, v);
}
wmma::store_matrix_sync(C + j * 16 + i * n * 16, v, n, wmma::mem_row_major);
```

- **实测性能**：仅约 4 TOPS（不足 114 TOPS SOL 的 4%）。
- **瓶颈诊断**：矩阵 $B$ 按行主序存储，`load_matrix_sync` 沿 $k$ 维读取步长为 $n$，产生严重的**非合并全局内存访问（Uncoalesced Reads）**，迅速塞满 Load/Store 请求队列，导致 Nsight Compute 中出现大规模 `LG-Throttle` 停顿。

#### 阶段 2：预处理转置 $B^T$（preproc 6.2 ms + gemm 922.2 ms）

由于矩阵转置复杂度仅为 $O(n^2)$，相对 $O(n^3)$ 的 GEMM 几乎可忽略不计，预先启动一个转置核函数生成 $B^T$，并将 `y_fragment_t` 改为 `wmma::col_major`：

```cpp
using y_fragment_t = wmma::fragment<wmma::matrix_b, 16, 16, 16, int8_t, wmma::col_major>;
// ...
wmma::load_matrix_sync(y, B_T + j * 16 * k + l, k);
```

- **性能跃升**：GEMM 耗时从 1482.5 ms 降至 922.2 ms（预处理仅 6.2 ms），全局内存传输量大幅缩减。
- **Profiling 误区澄清**：Nsight Compute 显示每条选中指令的 `LG-Throttle` 周期占比并未显著下降——原因在于修复合并访存后**总指令数（Selected cycles 分母）骤降**，因此相对比例仍高，但绝对耗时已大幅下降。

#### 阶段 3：Warp 级 $3\times 3$ 寄存器分块复用（513.2 ms）

令每个 Warp 同时计算 $3\times 3$ 个输出 Fragment，每轮迭代加载 3 块 $A$ + 3 块 $B$（共 6 个输入 Fragment）即可完成 9 次 `mma_sync`，将计算访存比（Arithmetic Density）从 $1/2$ 提升至 $3/2$：

```cpp
result_t v[3][3];
// 初始化所有 v[jj][ii] 为 0
for (int l = 0; l < k; l += 16) {
    y_fragment_t y_fragments[3];
    for (int jj = 0; jj < 3; ++jj)
        wmma::load_matrix_sync(y_fragments[jj], B_T + (j + jj) * 16 * k + l, k);
    for (int ii = 0; ii < 3; ++ii) {
        x_fragment_t x;
        wmma::load_matrix_sync(x, A + (i + ii) * 16 * k + l, k);
        for (int jj = 0; jj < 3; ++jj)
            wmma::mma_sync(v[jj][ii], x, y_fragments[jj], v[jj][ii]);
    }
}
```

- **收益与权衡**：全局内存访问锐减，Throttle 停顿显著下降，耗时减至 513.2 ms；但每线程需持有 $9 \times 8 = 72$ 个累加寄存器外加操作数寄存器，**寄存器压力成为 Occupancy 上限**，限制了进一步扩大寄存器分块。

#### 阶段 4：Shared Memory 跨 Warp 数据复用（331.9 ms）

为突破单 Warp 寄存器上限，在 Thread Block 内配置 **9 个 Warp（呈 $3\times 3$ Warp Tile 排布）**，整个 Block 覆盖 $3 \times 3 \times 16 = 144$ 维输出方阵。各 Warp 协同通过 `int4`（128-bit）向量化加载将 $A, B$ 分块搬运至 `__shared__` 内存，同步后所有 Warp 复用共享数据：

```cpp
int lane_id = threadIdx.x % 32;
int warp_id = threadIdx.x / 32;
__shared__ int8_t xx[9][16 * 16];
// 主循环内使用 int4 向量化将全局内存搬入共享内存
const int8_t *x_ptr = A + l + (ib + warp_id) * 16 * k;
int s = (32 * lane_id) % 16;
for (int t = (32 * lane_id) / 16; t < 16; t += (32 * 32) / 16) {
    int4 val = *reinterpret_cast<const int4 *>(x_ptr + t * k + s);
    *reinterpret_cast<int4 *>(&xx[warp_id][t * 16 + s]) = val;
}
__syncthreads();
// 后续 load_matrix_sync 从共享内存读取，leading dimension = 16
```

- **新瓶颈暴露**：耗时降至 331.9 ms（相对朴素版已达 $4.5\times$ 加速），Throttle 停顿几乎消失；但为了隐藏 `__syncthreads()` 栅栏延迟而要求至少 2 个并发 Block 时，触发了 **Register Spilling（寄存器溢出至 Local Memory）**；且每次从 Shared Memory 调用 `load_matrix_sync` 都在反复执行数据重排（Shuffling），共享内存带宽与指令发射成为新瓶颈。

#### 阶段 5：消除内循环重排（`mma_load_direct` / `mma_store_direct`，193.8 ms）

CUDA 文档声明 `wmma::fragment` 的内部元素-寄存器映射未公开且可能随架构变化——但**在同一次程序运行期间该映射必然恒定**！因此可在加载阶段仅通过 `load_matrix_sync` 重排一次，将已重排好的 `frag.x` 原样以 `int2`（64-bit）向量化直接存入共享内存，内循环直接线性向量化读回：

```cpp
template <class Fragment>
__device__ void mma_store_direct(const Fragment &frag, Fragment *target) {
    int lane_id = threadIdx.x % 32;
    reinterpret_cast<int2 *>(target)[lane_id] = *reinterpret_cast<const int2 *>(frag.x);
    __syncwarp();
}

template <class Fragment>
__device__ Fragment mma_load_direct(const Fragment *source) {
    int lane_id = threadIdx.x % 32;
    Fragment frag;
    *reinterpret_cast<int2 *>(frag.x) = reinterpret_cast<const int2 *>(source)[lane_id];
    __syncwarp();
    return frag;
}
```

内循环指令彻底化简为线性向量化加载，消除了 Register Spilling 与 Short Scoreboard 停顿；但由于在 GEMM 内部直接对全局内存调用 `load_matrix_sync`，导致 Long Scoreboard 停顿增加。

#### 阶段 6：将 Pre-Swizzle 上提至 $O(n^2)$ 预处理核函数（preproc 11.2 ms + gemm 178.3 ms）

与转置同理，将 `load_matrix_sync` + `mma_store_direct` 彻底剥离出主 GEMM，放入独立的 $O(n^2)$ 预重排核函数：

```cpp
__global__ void swizzle_kernel_a(x_fragment_t *a, const int8_t *a_raw, int m, int k) {
    int warp_id = threadIdx.x / 32;
    int i = 2 * blockIdx.x + warp_id % 2;
    int j = 2 * blockIdx.y + warp_id / 2;
    if (i * 16 >= m || j * 16 >= k) return;
    x_fragment_t x;
    wmma::load_matrix_sync(x, a_raw + (j + i * k) * 16, k);
    mma_store_direct(x, a + (j + i * k / 16) * 32);
}
```

主 GEMM 核函数随即恢复从全局内存到共享内存的纯线性 `mma_load_direct` / `mma_store_direct` 向量化传输，消除不规则访存，Tensor Core 利用率跃升至 **~40% SOL**。

#### 全流程基准性能汇总（$n = 15040$，Quadro RTX 4000）

| 优化阶段 | 1. Row-Major | 2. Col-Major ($B^T$) | 3. $3\times 3$ 寄存器复用 | 4. SMEM 复用 | 5. SMEM Direct Shuffle | 6. Pre-Swizzle 核函数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **预处理耗时 (ms)** | — | 6.2 | 6.3 | 6.1 | 5.1 | 11.2 |
| **GEMM 耗时 (ms)** | 1482.5 | 922.2 | 513.2 | 331.9 | 193.8 | **178.3** |
| **总计加速比** | $1.00\times$ | $1.60\times$ | $2.85\times$ | $4.39\times$ | $7.45\times$ | **$7.82\times$** |

在后续工程优化中，结合**双缓冲（Double Buffering）**、**更大 Block 尺寸**、**Shared Memory Bank Conflict Swizzling**、**全向量化**与**Epilogue 偏置/重量化融合**（在写回全局内存前直接于寄存器中将 INT32 累加结果乘以缩放因子、加 Bias 并截断为 INT8/FP16），可进一步逼近 cuBLAS 的 Speed-of-Light 性能。

---

## Lecture 84：AI 数值学：浮点解剖、微缩放格式与硬件精度陷阱（Paulius Micikevicius）

> **主讲人**：Paulius Micikevicius（NVIDIA 混合精度与 FP8/FP4 架构核心设计者之一）｜**上游源文件**：`upstream/lecture_084/numerics-and-ai.pdf`<d-footnote>Paulius Micikevicius, <em>Numerics and AI</em> (2025-11-15), 涵盖 IEEE-754 编码、FP16/BF16/FP8/MXFP/NVFP4 演进与浮点硬件陷阱。参见上游 <code>upstream/lecture_084/numerics-and-ai.pdf</code>。</d-footnote>

### 84.1 计算机数值学本质、精度 vs 准确度与整数编码

实数轴具有无限动态范围与无限密度，而计算机仅有有限显存与有限硅片面积，因此任何数值格式本质上都是**用 $N$ 比特编排约 $2^N$ 个实数轴采样点**。首先必须严格区分两个常被混用的术语：

- **精度（Precision）**：采样点之间的间距（越密则精度越高）。
- **准确度（Accuracy）**：采样值与真实数学值之间的接近程度。例如近似 $\pi \approx 3.1415926\dots$ 时，`3.141543` 比 `3.14` 既更精确也更准确；但 `3.143738` 比 `3.14` **更精确（位数更多）却更不准确**。

在二进制表示的两大阵营中：
- **整数与定点数（Integer / Fixed-Point）**：在实数轴上等间距均匀采样。定点数（如 4-bit `SI.FF`：1 位符号 + 1 位整数 + 2 位小数，步长 0.25）在数学上完全等价于带固定缩放因子的符号-幅值整数。
  - **无符号整数的隐藏寄存器陷阱**：C/C++ 标准规定无符号整数溢出必须模回绕（如 8-bit `255 + 1 → 0`），而有符号整数溢出属于未定义行为（允许编译器做激进的强度削减与地址偏移合并）。讲座给出了一个真实 GPU 核函数案例：**每线程处理 128 元素的 LayerNorm 核函数，使用无符号循环索引消耗 168 个寄存器，改为有符号后仅需 143 个寄存器！**
  - **符号-幅值 vs 补码**：符号-幅值对称但存在 $\pm 0$（可用于 Lamport 风格信号传递）；补码仅有一个 0，但范围不对称（INT8 为 $[-128, 127]$）。
  - **整数校准的脆弱性**：引用 Wu et al. (arXiv:2004.09602) 实证，最优校准策略高度依赖模型架构——`99.99%+` 分位数对 BERT-Large 最佳却对 EfficientNet-b0 灾难性失效，而 Entropy / `99.9%` 分位数恰恰相反。

### 84.2 IEEE-754 浮点解剖与格式演进

浮点数 `ExMy` 由 **1 位符号位 $S$**、**$E$ 位偏置指数 $e$**（偏置 $\text{bias} = 2^{E-1}-1$）和 **$M$ 位尾数 $m$** 组成：

- **指数决定动态范围**：指定覆盖哪些相邻 2 的幂次区间（Binade）。
- **尾数决定局部精度**：在**每一对相邻 2 的幂次之间均匀放置 $2^M$ 个采样点**（例如 FP16 E5M10 在 $[0.25, 0.5)$ 间有 1024 个点，在 $[128, 256)$ 间同样有 1024 个点）。
- **特殊保留位模式**：
  - **零值（$\pm 0$）**：指数全 0、尾数全 0。
  - **次正规数（Subnormals）**：指数全 0、尾数非 0。此时无隐含前导 1，指数固定为最小正规去偏指数（如 FP16 为 $-14$），向下额外延伸 $M$ 个 2 的幂次（FP16 最小可达 $2^{-14}\times 2^{-10} = 2^{-24}$），但每低一个幂次就损失 1 位有效尾数精度（渐进下溢）。
  - **无穷大（$\pm\infty$）**：指数全 1、尾数全 0（2 种编码）。
  - **NaN**：指数全 1、尾数非 0（IEEE 标准下占 $2^{M+1}-2$ 种编码）。

#### AI 核心数值格式全景对比

| 格式 | 比特排布 $(S, E, M)$ | 指数偏置 | 最大正规数 | 最小正次正规数 | 特殊值策略与核心应用 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FP32** | 1 / 8 / 23 | 127 | $3.40\times 10^{38}$ | $1.40\times 10^{-45}$ | 标准 IEEE-754；主权重、Softmax、梯度归约 |
| **TF32** | 1 / 8 / 10 | 127 | $3.40\times 10^{38}$ | — | Ampere+ Tensor Core 19-bit 计算格式 |
| **BF16** | 1 / 8 / 7 | 127 | $3.39\times 10^{38}$ | $9.18\times 10^{-41}$ | 同 FP32 动态范围，训练免 Loss Scaling；长序列 Softmax 偶需高精 |
| **FP16** | 1 / 5 / 10 | 15 | $65,504$ | $5.96\times 10^{-8}$ | 高精度尾数；训练需 Loss Scaling 防梯度下溢与 Update Skipping |
| **FP8 E5M2** | 1 / 5 / 2 | 15 | $57,344$ | $1.53\times 10^{-5}$ | 遵循 IEEE 含 $\pm\infty$/NaN，~32 binades；粗粒度 FP8 训练梯度 |
| **FP8 E4M3** | 1 / 4 / 3 | 7 | **$448$** | $1.95\times 10^{-3}$ | **无 $\infty$、仅 1 个 NaN（`S.1111.111`）**，释放指数 8 下 7 个采样点（~18 binades） |
| **FP4 E2M1** | 1 / 2 / 1 | 1 | **$6.0$** | $0.5$ | **无 $\infty$、无 NaN**，非负幅值 $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$，依赖块缩放因子 |

**历史演进逻辑**：
- **FP16 混合精度训练（2017–2018）**：统计 CNN 全训练周期梯度直方图发现，大量梯度落于 FP16 最小正规数下方，而 FP16 较大正指数区间几乎闲置。通过**损失缩放（Loss Scaling）**利用链式法则将全部梯度右移至 FP16 有效区间，优化器更新前再反缩放，并保留 FP32 主权重防止 Update Skipping。
- **BF16 普及**：与 FP32 一致的 8 位指数彻底消除了 Loss Scaling 工程负担。
- **FP8 时代**：E4M3 舍弃无穷大与冗余 NaN 换取额外一个 Binade（最大值从 IEEE 规则的 240 跃升至 448）；但 18–32 个 Binade 仍不足以靠单一张量缩放覆盖全部网络，推动缩放粒度不断细化。

### 84.3 细粒度块缩放革命：OCP MXFP 与 NVIDIA NVFP4

讲座通过对 **DeepSeek-R1-Distill-Llama-8B**（`Layer1.up_proj`）真实权重的对数直方图分析证明：随着 1D 分块尺寸 $B$ 缩小，绝大多数子块的动态范围显著左移收缩；大离群值仅集中在极少数块内，缩小块尺寸能够大幅减小离群值的**“爆炸半径（Blast Radius）”**，避免将同块内大量正常权重冲刷（Flush）为零。

然而在 Hopper 之前，极小分块缩放会破坏 Tensor Core GEMM 的内层归约流水线。自 **NVIDIA Blackwell** 与 **AMD MI300** 起，硬件原生支持 **OCP Microscaling（MX）块格式**，实现了零 GEMM 降速的细粒度缩放：

- **OCP MXFP8 / MXFP4**：每 **32 个元素**共享 1 个 **E8M0**（纯 2 的幂次指数，无尾数）块缩放因子。在 MXFP8 训练中，由于 32 元素块动态范围足够窄，**包括激活梯度在内的全部张量均可统一使用更高精度的 E4M3**，不再需要 E5M2（arXiv:2506.08027），可量化更多敏感层！
- **NVIDIA NVFP4**：进一步将块尺寸缩小至 **16 个元素**，并将块缩放因子升级为带 3 位尾数的 **FP8 E4M3**（同时配合张量级 FP32 二级缩放，arXiv:2509.25149）。

#### 为什么 E4M3 缩放因子显著优于 E8M0？（讲座核心算例）

FP4（E2M1）的正幅值采样点为 $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$。假设某数据块的最大绝对值 `amax = 3.6`：
- **采用 E8M0（纯 2 的幂次）缩放因子**：若选 `scale = 2`，则 $2 \times 3.6 = 7.2 > 6$ 发生上溢；被迫只能选 `scale = 1`，使 3.6 舍入到 4——**完全浪费了最大采样点 6（占全部非零幅值的 $\sim 15\%$）**，反量化还原值为 $4 / 1.0 = 4.0$（误差 $+0.4$）。
- **采用 E4M3 缩放因子**：可选精细缩放 `scale = 1.625`，则 $1.625 \times 3.6 = 5.85$ 舍入至采样点 6——充分利用全部动态范围，反量化还原值为 $6 / 1.625 = 3.6923$（误差仅 $+0.0923$，降低超过 $4\times$）！

除硬件微缩放外，算法侧还通过 **AWQ、SmoothQuant、SVDQuant、随机 Hadamard 变换（RHT）** 及码本查表（Codebooks，如 16 项查找表配 4-bit 索引，可追溯至 2015 年 Song Han 等人的 *Deep Compression*）主动压缩张量动态范围。

### 84.4 浮点硬件陷阱与 LLM 数值稳定性调试

#### 陷阱一：浮点非结合律（Non-Associativity）与大数吞小数（Swamping）

由于每次浮点运算后必须舍入到有限尾数，$(A+B)+C$ 未必等于 $A+(B+C)$。不同硬件点积指令树宽、编译器优化、原子加（Atomics）或动态任务队列都会改变累加次序。以 **FP8 E5M2**（仅 2 位尾数）计算 $32 + 3.5 + 4$ 为例：

- **左结合 $(32 + 3.5) + 4$**：
  1. 对齐指数：$32 + 3.5 = 1.00_2\times 2^5 + 0.000111_2\times 2^5 = 1.000111_2\times 2^5 \xrightarrow{\text{舍入至2位尾数}} 1.00_2\times 2^5 = 32$（发生 Swamping，3.5 被完全吞没）。
  2. 再加 4：$32 + 4 = 1.00_2\times 2^5 + 0.001_2\times 2^5 = 1.001_2\times 2^5 \xrightarrow{\text{RNE偶数舍入}} 1.00_2\times 2^5 = \mathbf{32}$。
- **右结合 $32 + (3.5 + 4)$**：
  1. 先加小数：$3.5 + 4 = 0.111_2\times 2^2 + 1.00_2\times 2^2 = 1.111_2\times 2^2 \xrightarrow{\text{舍入}} 1.00_2\times 2^3 = 8$。
  2. 再加 32：$32 + 8 = 1.00_2\times 2^5 + 0.01_2\times 2^5 = 1.01_2\times 2^5 = \mathbf{40}$。

相同三个数的加法在 E5M2 中竟产生 **32 与 40（高达 25% 偏差）** 两个截然不同的结果！

#### 陷阱二：FMA 指令导致的 Kahan 反例

IEEE-754 融合乘加 `FMA(a, b, c) = a * b + c` 要求中间乘积 `a * b` 保持无限精度、仅在最后执行一次舍入。通常 FMA 比分立的 `FMUL + FADD` 更精确，但可能导致反直觉现象（Kahan 经典反例）：即使严格满足 $x = y$，表达式 $x \cdot x - y \cdot y$ 在编译器将其翻译为：

```cpp
float temp = y * y;        // 发生一次舍入
float res  = fma(x, x, -temp); // x*x 未舍入，减去已舍入的 temp -> 可能非零！
```

时结果可能**不等于 0**（甚至为负，进而在 `sqrt(x*x - y*y)` 中触发 `NaN`）！编译器通常提供开关（如 NVCC `--fmad=false`）以在需要严格对称性时禁用自动 FMA 收缩。

#### 陷阱三：Tensor Core 内部累加器位宽截断（Hopper FP8 WGMMA Quirk）

除输入操作数精度外，**Tensor Core 内部累加器的真实有效尾数位宽**是现代 LLM 大规模训练中极易被忽视的隐性隐患：
- 尽管 PTX 标称 Hopper（`sm_90`）FP8 `wgmma` 指令输出为 FP32 累加器，但硬件微架构为了节省硅片面积与功耗，其内部多输入浮点加法器在对 4/8 个乘积项做一次指数对齐求和时，**尾数对齐移位器仅保留约 13–14 位有效位（即所谓 22-bit 内部累加器 / 14-bit 截断精度）**，远低于标准 FP32 的 24-bit（含隐含位）有效尾数！
- 当 GEMM 规约维度 $K$ 极大（如 $K = 4096$ 或 $8192$）且连续执行数十次 `wgmma` 时，截断误差会持续累积导致梯度偏差甚至 Loss 尖刺。
- **工程对策**（如 DeepSeek-V3 FP8 训练核函数所采用）：每隔较短的内积步长（如每 $K_{\text{step}} = 128$，即 4 条 `wgmma` 后），主动将 Tensor Core 累加寄存器提升（Promote）并累加到由 CUDA Core（FFMA）维护的标准 24-bit 尾数 FP32 寄存器中，以极小的指令开销换取完整的 FP32 累加精度。

#### 实用 LLM 训练数值稳定性排查清单

1. **检查 `amax` 饱和与梯度直方图**：监控每层 FP8/FP16 张量的上溢饱和率与下溢归零率；优先缩小缩放块粒度（Per-Tensor → Per-Row / Per-Block 1×128 / 128×128 / MXFP32 / NVFP16）。
2. **隔离累加器与归约路径**：Softmax、RMSNorm/LayerNorm、残差连接及跨卡 All-Reduce 保持 FP32 累加；长 $K$ 维 FP8 WGMMA 启用分段 FP32 Promotion。
3. **验证权重更新下溢**：无 FP32 Master Weight 的 BF16/低比特训练务必启用无偏随机舍入（Stochastic Rounding）。
4. **排查隐式 FMA 与非确定性归约**：定位偶发 `NaN` 时可尝试 `--fmad=false` 与确定性算法开关（`torch.use_deterministic_algorithms(True)`）对比二分。
