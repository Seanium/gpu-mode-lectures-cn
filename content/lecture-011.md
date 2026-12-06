本讲由 PyTorch 核心架构优化工程师 **Jesse Cai**（GitHub `@jcaip`，Meta PyTorch Core 团队）主讲，录制于 2024 年 3 月 21 日，系统梳理了 GPU 稀疏计算（GPU Sparsity）从基础剪枝理论、稀疏模式设计、NVIDIA Ampere/Hopper 2:4 半结构化稀疏硬件加速、PyTorch 高层 API 与 `torch.compile` 集成，到块稀疏（Block Sparsity）、2:4 稀疏训练（Sparse Training）及前沿融合核函数挑战的完整脉络。以下完整整理并翻译全部 27 页幻灯片（`sparsity.pptx`）中的正文、图表、基准数据、工作流架构与源码片段。

---

## 1. 讲者背景与稀疏化的核心定义（Slides 1–4）

### 1.1 讲者简介（Slides 1–2）

- **主题**：GPU Sparsity（GPU 稀疏计算），2024 年 3 月 21 日
- **讲者**：Jesse Cai（Meta PyTorch Core 团队，常驻纽约，毕业于 UCLA）
- **核心方向**：架构优化（Architecture Optimization）、量化（Quantization）与稀疏性（Sparsity），聚焦生成式 AI 模型（LLM 与 ViT）
- **联系方式**：`jessecai@meta.com` · GitHub `@jcaip`

### 1.2 什么是稀疏化 / 剪枝？（Slide 3）

稀疏化（Sparsity）与剪枝（Pruning）的核心动机可以概括为一句话：**如果少量参数就能完成同样的拟合任务，为什么要浪费算力在大量冗余参数上？** 这一问题拆分为两个紧密耦合的技术维度：

1. **精度维度（Accuracy）**：将模型中的部分参数置零（zero out parameters），同时尽量不损或可恢复原始模型精度。
2. **性能维度（Performance）**：如何让“乘以零”在真实硬件上真正变快。

模型剪枝的历史可追溯至 1989 年的奠基性工作 **Optimal Brain Damage**（Yann LeCun, John Denker, Sara Solla，NeurIPS 1989；课件中注为 Hinton 89）。Slide 3 给出了经典的剪枝与部署流水线：

```text
+--------------------+     +------------------------------+     +-------------------------+
|  User Neural       | --> | Train the network until      | --> | Remove a subset of      |
|  Network           |     | reasonable solution obtained |     | the parameters (Prune)  |
+--------------------+     +------------------------------+     +-------------------------+
                                                                             |
                                                                             v
+----------------------------------------+     +------------------+     +-------------------------+
| Run pruned network using optimized     | <-- | Pruned Neural    | <-- | Retrain the model to    |
| sparse kernels for accelerated infer.  |     | Network          |     | recover lost accuracy   |
+----------------------------------------+     +------------------+     +-------------------------+
```

### 1.3 性能直觉：为什么“乘以零”并不自动变快？（Slide 4）

从数学上看，计算 $0 \times 1231231$ 比计算 $123123123 \times 123123$ 快得多——**但前提是你真正跳过了这次乘法**。如果硬件仍旧按照标准的竖式乘法逐位计算 $0 \times 1231231$，它消耗的时钟周期与计算 $2 \times 1231231$ 几乎完全相同。

因此，在深度学习模型中利用稀疏性加速的关键在于两步配合：首先在权重（或激活）矩阵中引入大量零值，其次通过专门的稀疏存储格式与稀疏计算核函数，在底层执行阶段真正跳过所有与零相关的乘加运算（MAC）。

---

## 2. 稀疏模式权衡：灵活性 vs GPU 并行效率（Slides 5–8）

### 2.1 常见的四种稀疏模式对比（Slide 5）

往权重矩阵里填零的方式决定了**模型表达灵活性（影响精度）**与**内存/计算结构规整度（影响硬件性能）**之间的根本权衡。Slide 5 展示了在 $50\%$ 稀疏度下四种典型稀疏模式的掩码可视化（原图 Table 4.4）：

| 稀疏模式（Sparsity Pattern） | 掩码形态示例（$4 \times 8$ 矩阵，$50\%$ 稀疏度，`1` 为非零，`0` 为零） | 精度灵活性 | GPU 硬件加速难度 |
| :--- | :--- | :--- | :--- |
| **非结构化稀疏**<br>（Unstructured Sparsity） | `1 0 1 1 0 1 0 1`<br>`0 0 1 1 1 1 1 0`<br>`1 0 0 0 1 0 1 0`<br>`0 1 1 0 0 0 0 1` | 最高（任意元素独立置零） | 极难（零值随机分布，破坏分块与合并访存） |
| **2:4 半结构化稀疏**<br>（2:4 Semi-Structured） | `[0 1 1 0] [1 0 1 0]`<br>`[0 0 1 1] [1 1 0 0]`<br>`[1 0 0 1] [0 1 0 1]`<br>`[0 1 0 1] [1 0 1 0]` | 较高（每连续 4 个元素任选 2 个为 0） | 硬件原生支持（Ampere/Hopper Sparse Tensor Core） |
| **块稀疏**<br>（$4\times 4$ Block-wise） | `[0 0 0 0] [1 1 1 1]`<br>`[0 0 0 0] [1 1 1 1]`<br>`[0 0 0 0] [1 1 1 1]`<br>`[0 0 0 0] [1 1 1 1]` | 中等（整块置零，需更强恢复算法） | 较高（块尺寸够大时可跳过整块 Tile 计算） |
| **结构化稀疏**<br>（Row-wise Structured） | `1 1 1 1 1 1 1 1`<br>`0 0 0 0 0 0 0 0`<br>`1 1 1 1 1 1 1 1`<br>`0 0 0 0 0 0 0 0` | 最低（整行/整列/整通道裁剪） | 极易（直接缩减矩阵尺寸，复用稠密核函数） |

### 2.2 传统稀疏表示与 COO 格式的局限（Slide 6）

要在张量乘法中跳过零元素，必须采用**稀疏表示（Sparse Representations）+ 稀疏核函数（Sparse Kernels）**，将数据数值（data）与拓扑结构（structure/indices）解耦存储。以最基础的 **COO（Coordinate Format）** 表示为例：

$$
\begin{bmatrix}
1 & 2 & 3 \\
0 & 0 & 0 \\
0 & 0 & 0
\end{bmatrix}
\quad \longrightarrow \quad
\begin{aligned}
\text{index} &: \langle (0,0),\; (0,1),\; (0,2) \rangle \\
\text{data} &: \langle 1,\; 2,\; 3 \rangle
\end{aligned}
$$

虽然 PyTorch 原生在 `torch.sparse` 中支持 COO/CSR/CSC/BSR 等传统稀疏格式，但对于深度学习中常见的矩阵乘法而言，传统非结构化稀疏矩阵乘（SpMM）**通常只有在极高稀疏度（$> 99\%$）时才能快于稠密矩阵乘**。这是因为索引解码开销、不规则显存访问以及无法利用 Tensor Core 的宽向量指令彻底吞噬了减少 FLOPs 带来的收益。

### 2.3 为什么 GPU 难以并行化非结构化稀疏？（Slide 7）

- **非结构化稀疏（Unstructured Sparsity）**：对精度十分友好，但在 GPU 上几乎无法提速。GPU 的执行模型（SIMT Warp 与 Tensor Core）天然面向规整的二维数据块（Tiles/Blocks）运作；随机散布的零元素意味着无法构造规则的稠密 Tile，导致线程束负载严重不均、合并访存失效。
- **结构化剪枝（Structured Pruning）**：如果我们直接移除整行、整列或整个注意力头/通道，剩余权重依然构成一个尺寸更小的稠密矩阵，可以**零门槛直接复用高度优化的稠密 GEMM 内核**。然而其代价是剪枝粒度过粗，对模型精度的破坏极大，往往难以通过微调完全恢复。

### 2.4 GPU 友好的两条实用稀疏路线（Slide 8）

为了在“GPU 硬件并行度”与“模型精度保留”之间取得工程上的最佳平衡，现代 GPU 稀疏化聚焦于两条核心路径：

1. **半结构化 2:4 稀疏（Semi-Structured 2:4 Sparsity）**：
   - 固定 $50\%$ 稀疏度，由 NVIDIA Ampere 及后续架构的 Sparse Tensor Core 原生硬件加速，理论最高加速比 $2\times$。
   - 粒度足够细，精度相对容易恢复。
2. **块稀疏（Block Sparsity）**：
   - 基于固定尺寸的二维块（如 $32\times 32$、$64\times 64$），在 $90\%$ 稀疏度下可实现约 $3.4\times$ 的内核加速。
   - 需要更先进的训练/剪枝算法来恢复精度，例如 **Superblock**（`pytorch-labs/superblock`）与 **DRESS**（`arXiv:2207.00670`）。

---

## 3. 2:4 半结构化稀疏：格式、后端与端到端实测（Slides 9–12）

### 3.1 2:4 半结构化稀疏格式与压缩原理（Slide 9）

**2:4 稀疏**也称作 $M:N$ 稀疏或细粒度结构化稀疏（Fine-grained Structured Sparsity），其核心约束是：**沿着指定维度，每连续 4 个元素中至少有 2 个为 0**。该约束既可施加在条带（Strip，即 $1\times 4$ 行向量切片）上，也可施加在块（Tile）上。

Slide 9 展示了 NVIDIA 2:4 稀疏压缩存储格式：将形状为 $R \times C$ 的 2:4 稀疏权重矩阵 $W$ 压缩为两部分存储：

```text
原始 2:4 稀疏矩阵 W (R x C)                 压缩后存储表示 (Compressed W)
+--+--+--+--+--+--+--+--+                  +--+--+--+--+   +--+--+--+--+
|v0| 0|v1| 0| 0|v2|v3| 0|  (每 4 元含 2 非零)  |v0|v1|v2|v3|   |00|10|01|10|  <- 2-bit 位置索引
| 0|v4| 0|v5| 0| 0|v6|v7|       =====>     |v4|v5|v6|v7| + |01|11|10|11|     (每非零元占 2 bit)
|v8|v9| 0| 0| 0| 0|va|vb|                  |v8|v9|va|vb|   |00|01|10|11|
+--+--+--+--+--+--+--+--+                  +--+--+--+--+   +--+--+--+--+
<--------- C ----------->                  <--- C/2 --->   <--- C/2 --->
                                           非零数值载荷       2-bit 索引元数据
                                           (R x C/2)        (R x C/2 x 2 bits)
```

关键特性总结（Slide 9）：

- **加速潜力**：理论最高 $2\times$ 计算加速；实际工程中平均加速约 $1.6\times$，具体收益高度依赖矩阵的 $(M, N, K)$ 形状。
- **精度恢复配方**：经典方案简单直接——**一次剪枝后重训练（Prune once then retrain）**即可在多数视觉与语言任务中基本无损恢复精度。
- **底层内核后端**：PyTorch 同时对接 **`cuSPARSELt`**（NVIDIA 官方闭源高性能稀疏库）与 **`CUTLASS`**（NVIDIA 开源 C++ 模板库）两大后端。

### 3.2 `cuSPARSELt` 执行管线剖析（Slide 10）

Slide 10 给出了 NVIDIA `cuSPARSELt` 执行 2:4 稀疏矩阵乘 $D = A \cdot B$ 的完整 C API 生命周期，明确划分了“离线剪枝压缩”与“在线反复推理”两阶段：

```text
[离线准备阶段]
1. 描述符初始化：
   - cusparseLtStructuredDescriptorInit()  --> 描述左矩阵 A (dense -> 2:4 structured)
   - cusparseLtDenseDescriptorInit()       --> 描述右矩阵 B (dense) 与输出矩阵 D (dense)
2. 矩阵乘与计划构建：
   - cusparseLtMatmulDescriptorInit()      --> 绑定 A, B, D 构成 cusparseLtMatmulDescriptor_t
   - cusparseLtMatmulAlgSelectionInit()    --> 初始化算法选择器 cusparseLtMatmulAlgSelection_t
   - cusparseLtMatmulPlanInit()            --> 结合描述符与算法选择生成 cusparseLtMatmulPlan_t
3. 权重离线剪枝与压缩：
   - A (dense) --[cusparseLtSpMMAPrune()]--> A (pruned, 满足 2:4 模式)
               --[cusparseLtSpMMACompress()]--> A (compressed, 紧缩数据 + 2-bit 元数据)

[在线推理循环阶段]
4. 执行稀疏矩阵乘（B/C 输入可随批次动态变化，A_compressed 复用）：
   - cusparseLtMatmul(plan, A_compressed, B, D)  ==>  在 Sparse Tensor Core 上执行 D = A * B
```

### 3.3 端到端实测结果（Slide 11）

Slide 11 展示了两组极具代表性的实测数据：一组是 PyTorch 团队在 **SAM（Segment Anything Model）`vit_h` 图像编码器**上的推理基准对比，另一组是 NVIDIA 官方关于“一次剪枝 + 重训练”精度恢复能力的跨架构汇总表。

#### 表 1：SAM `vit_h` 图像编码器（`batch_size = 32`）推理性能与精度对比

| 优化配置（Model） | `bs=32` 耗时 (s) | 吞吐量 (img/sec) | 峰值显存 (GB) | COCO 2017 Val 精度（E2E） |
| :--- | :---: | :---: | :---: | :---: |
| `fp16`（基线） | 2.37 | 13.52 | 56.5 | 0.5842 |
| `compiled`（`torch.compile`） | 1.64 | 19.55 | 47.3 | 0.5842 |
| `SDPA`（Flash/高效注意力） | 1.58 | 20.24 | 29.2 | 0.5842 |
| `int8 weight only quant` | 1.58 | 20.26 | 28.6 | 0.5837 |
| `int8 dynamic (weight + activation) quant` | 1.40 | 22.79 | 29.2 | 0.5846 |
| **`2:4 sparsity (magnitude)`** | **1.39** | **23.03** | **28.0** | **0.5331** |

从表中可以清晰看到两个关键现象：
1. **性能与显存优势显著**：在叠加 `torch.compile` 与 `SDPA` 后，2:4 稀疏（`cuSPARSELt` 后端）进一步将吞吐推高至 **23.03 img/s**（相对 `fp16` 基线提升 $1.70\times$，相对 `compiled+SDPA` 进一步提速约 $1.14\times$），且峰值显存降至全场最低的 **28.0 GB**。
2. **纯幅度剪枝的精度瓶颈**：未经微调的简单幅度剪枝（magnitude pruning）导致 COCO 2017 端到端验证精度从 `0.5842` 下跌至 `0.5331`。这也直接印证了为何高精度剪枝与恢复方法至关重要。

#### 表 2：采用 2:4“一次剪枝 + 重训练”配方的多模型精度恢复结果（NVIDIA Table 2）

| 网络架构（Network） | 数据集（Data Set） | 评价指标（Metric） | Dense FP16 | Sparse FP16 (2:4) |
| :--- | :--- | :---: | :---: | :---: |
| ResNet-50 | ImageNet | Top-1 | 76.1 | 76.2 |
| ResNeXt-101_32x8d | ImageNet | Top-1 | 79.3 | 79.3 |
| Xception | ImageNet | Top-1 | 79.2 | 79.2 |
| SSD-RN50 | COCO2017 | bbAP | 24.8 | 24.8 |
| MaskRCNN-RN50 | COCO2017 | bbAP | 37.9 | 37.9 |
| FairSeq Transformer | EN-DE WMT'14 | BLEU | 28.2 | 28.5 |
| BERT-Large | SQuAD v1.1 | F1 | 91.9 | 91.9 |

在传统 CV 与中小规模 Transformer 上，重训练即可几乎零损恢复 2:4 稀疏精度；而在十亿至百亿参数级的现代 LLM 上，全量重训练成本过高，社区因此发展出 **SparseGPT**（基于二阶海森矩阵逆逐层重建误差补偿）与 **Wanda**（按权重绝对值与校准输入激活 $L_2$ 范数乘积 $|W_{ij}| \cdot \|X_j\|_2$ 进行单次剪枝）等后训练稀疏化算法，并可与轻量级微调（LoRA / 少量 Token 续训）结合以收窄精度差距。

### 3.4 PyTorch 极简稀疏 API 与 `torch.compile` 融合转置（Slide 12）

PyTorch 将 2:4 稀疏封装为极简的两步流程：**先将零值放到合法的 2:4 位置，再调用 `to_sparse_semi_structured`** 将其包装为 `SparseSemiStructuredTensor` 子类。Slide 12 给出了完整的可运行脚本（原 Gist：`https://gist.github.com/jcaip/44376cd69d3a05cbe16610b4379d9b70`）：

```python
import torch
from torch.sparse import to_sparse_semi_structured, SparseSemiStructuredTensor

# Sparsity helper functions
def apply_fake_sparsity(model):
    """
    This function simulates 2:4 sparsity on all linear layers in a model.
    It uses the torch.ao.pruning flow.
    """
    # torch.ao.pruning flow
    from torch.ao.pruning import WeightNormSparsifier
    sparse_config = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            sparse_config.append({"tensor_fqn": f"{name}.weight"})

    sparsifier = WeightNormSparsifier(sparsity_level=1.0,
                                      sparse_block_shape=(1,4),
                                      zeros_per_block=2)
    sparsifier.prepare(model, sparse_config)
    sparsifier.step()

    sparsifier.step()
    sparsifier.squash_mask()


def apply_sparse(model):
    apply_fake_sparsity(model)
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            mod.weight = torch.nn.Parameter(to_sparse_semi_structured(mod.weight))
```

Slide 12 同时指出了一个至关重要的底层系统细节——**与 `torch.compile` 协同消除转置开销**：

- NVIDIA Sparse Tensor Core 硬件指令规定：**仅支持左操作数（第一个矩阵）为 2:4 稀疏矩阵，右操作数必须为稠密矩阵**。
- 在 PyTorch 的 `nn.Linear` 前向计算中，标准形式为 $Y = X W^\top$，其中稀疏权重 $W^\top$ 位于右侧。
- 为了满足“左矩阵稀疏”的硬件约束，PyTorch 利用矩阵转置恒等式将计算改写为：
  $$X W^\top = \left((X W^\top)^\top\right)^\top = \left(W X^\top\right)^\top$$
- 这样就可以把压缩后的 $W$ 作为左操作数送入 `cuSPARSELt` 或 `CUTLASS`，但会引入对输入激活 $X$ 与输出结果的转置操作。**配合 `torch.compile`（TorchInductor）可以将这些外围转置融合进上下游算子或直接消除内存拷贝**，避免转置拖垮稀疏加速收益。

---

## 4. 块稀疏（Block Sparsity）与当前演进方向（Slides 13–14）

### 4.1 块稀疏微基准与端到端收益（Slide 13）

针对块稀疏路线，PyTorch 团队使用 **Superblock**（`https://github.com/pytorch-labs/superblock`）算法来恢复高稀疏度下的模型精度。Slide 13 给出了在 **ViT-L 两个 MLP 线性层（`Batch size = 256`）** 上不同块大小（`blocksize`）与稀疏度（`sparsity_level`）相对稠密 GEMM 的加速比微基准测试表：

#### ViT-L MLP 层块稀疏微基准加速比（`Batch size = 256`）

| 线性层与稀疏度 | `blocksize = 8` | `blocksize = 16` | `blocksize = 32` | `blocksize = 64` |
| :--- | :---: | :---: | :---: | :---: |
| **MLP 1** · `sparsity_level = 0.9` | 0.007× | 0.509× | **1.439×** | **2.202×** |
| **MLP 1** · `sparsity_level = 0.8` | 0.003× | 0.262× | 0.666× | **1.776×** |
| **MLP 2** · `sparsity_level = 0.9` | 0.008× | 0.429× | **1.073×** | **1.631×** |
| **MLP 2** · `sparsity_level = 0.8` | 0.004× | 0.280× | 0.795× | **1.251×** |

从实测表可得出极强的硬件规律：
- 当 `blocksize = 8` 或 `16` 时，块尺寸远小于 GPU GEMM 内核的 Threadblock Tile 尺寸，无法充分填充 Tensor Core 流水线，反而比稠密计算慢数倍乃至上百倍（`0.003×`）。
- 只有当 **`blocksize >= 32` 且稀疏度达 `0.9`**（或 **`blocksize = 64` 且稀疏度 `0.8–0.9`**）时，块稀疏才实现显著正向加速（最高达 **2.202×**）。
- **端到端结果（ImageNet ViT-L）**：实现 **1.44×** 端到端推理加速，Top-1 精度仅轻微下降（`78% -> 76%`）。

### 4.2 当前推进中的核心工作（Slide 14）

Slide 14 列出了 PyTorch 团队在稀疏方向上的三大在研重点：

1. **与量化正交组合（Composing with Quantization）**：同时攻克“2:4 稀疏 + 低比特量化”在底层内核性能（Performance）与模型精度（Accuracy）两方面的难题。
2. **2:4 稀疏训练（2:4 Sparse Training）**：将 2:4 加速从推理前推至训练阶段。
3. **剪枝算法实验生态（`torchao`）**：在 `pytorch-labs/ao`（现 `pytorch/ao`）仓库中系统化验证剪枝与精度恢复配方。讲者特别强调：**“我们在这里急需社区帮助！精度恢复与剪枝算法是目前最大的卡点（current sticking point）。”**

---

## 5. 2:4 稀疏训练：架构、前反向实现与开放挑战（Slides 15–23）

### 5.1 2:4 稀疏训练的核心判据与早期实验（Slides 15–16）

**2:4 稀疏能否用于模型训练？答案是可以。** 其加速成立的充要条件极为直白：

$$\text{Time}(\text{Sparsify}) + \text{Time}(\text{sparse\_mm}) < \text{Time}(\text{dense\_mm})$$

与推理不同，训练的前向与反向传播必须同时用到矩阵及其转置（$W$ 与 $W^\top$，或对激活稀疏时的 $X$ 与 $X^\top$）。xFormers 团队在 **DINO** 自监督视觉模型上开展了 2:4 稀疏训练实验（通过对**激活值 Activations** 施加 2:4 稀疏），取得了 **10%–20% 的端到端训练加速**，在 ImageNet-1k 上的精度差距约为 `0.5%` 级别（课件原文标注：`0.5% acc gap (81.6 -> 80.5)`）。

### 5.2 ViT-Base (ImageNet) MLP + GeLU 初步实验结果（Slide 17）

Slide 17 对比了在 ViT-Base 的 MLP 模块中，分别在激活函数（GeLU）**之前（`sp24_preact`）**和**之后（`sp24_postact`）**施加 2:4 激活稀疏的三种 `forward` 实现代码及训练曲线：

```python
# 1. Baseline (稠密基线)
def forward(self, x: Tensor) -> Tensor:
    x = self.fc1(x)
    x = self.act(x)
    x = self.drop(x)
    x = self.fc2(x)
    x = self.drop(x)
    return x

# 2. sp24_preact (GeLU 激活前施加 2:4 稀疏)
def forward(self, x: Tensor) -> Tensor:
    x = self.fc1(x)

    x = self.sparsify_24(x)

    x = self.act(x)
    x = self.drop(x)
    x = self.fc2(x)
    x = self.drop(x)
    return x

# 3. sp24_postact (GeLU + Dropout 后施加 2:4 稀疏)
def forward(self, x: Tensor) -> Tensor:
    x = self.fc1(x)
    x = self.act(x)
    x = self.drop(x)

    x = self.sparsify_24(x.abs())

    x = self.fc2(x)
    x = self.drop(x)
    return x
```

在 ImageNet 上训练至 30,000 Iteration 的 **Acc@5 曲线**观测如下：
- **`baseline`（蓝线）**：从 10.5k 步约 `54%` 稳步攀升至 30k 步约 **`83.8%`**。
- **`sp24_preact`（橙线）**：全过程紧贴基线，在 26.5k 步达到约 **`81.9%`**，略优于 `sp24_postact`。
- **`sp24_postact`（绿线）**：与基线差距始终控制在 `0.7%–0.8%` 以内，30k 步达到约 **`83.0%`**。

### 5.3 推理 vs 训练：完整数据流图与本质差异（Slides 18–19）

Slide 18 用端到端数据流图清晰对比了 2:4 稀疏在**推理**与**训练**中截然不同的执行路径：

```text
========================= [场景一：2:4 稀疏推理 (Inference)] =========================

[离线阶段 Offline]                                 [运行时阶段 Runtime (Inference)]
Weight (fp16)     torch.ao.pruning   Pruned Weight    cslt_compress     Compressed Sparse Weight
[1, 2, 3, 4]  --->  (幅值/算法剪枝) ---> [0, 0, 3, 4]  --->  (离线压缩) ---> [[3, 4, 7, 8, mask metadata]]
[5, 6, 7, 8]                         [0, 0, 7, 8]                                  |
                                                                                   v
                                                   Activation (fp16) ---------> [cslt_mm] ---> Output (fp16)


========================= [场景二：2:4 稀疏训练 (Training)] ==========================

                                      +------------------ Runtime (forward) ------------------+
Weight (fp16)                         |  xops.sparsify24   Compressed Sparse Weight           |
[1, 2, 3, 4]  =======================>|  (在线双路稀疏压缩) -> [[3, 4, 7, 8, mask metadata]] ----+--> [cslt_mm] --> Output (fp16)
[5, 6, 7, 8]                          |         |                      X (fp16) --------------+
     ^                                +---------|--------------------------|------------------+
     |                                          |                          | (保存用于反向)
     | Gradient update                          v                          |
     |                                +---------|------ Runtime (backward) |------------------+
     |                                |  Compressed Sparse Transpose       |                  |
     |                                |  [[3, 7, 4, 8, transpose metadata]]|                  |
     |                                |             |                      |                  |
     |                                |             v                      |                  |
     |                                |  dL/dW <-- [cslt_mm] <-------------+-- dL/dOutput     |
     |                                |                                    v      (fp16)      |
     +--------------------------------|-- dL/dX <-- [dense_mm] <-----------+------------------+
                                      +-------------------------------------------------------+
```

Slide 19 总结了**训练与推理的四大结构性差异**：

| 对比维度 | 2:4 稀疏训练（Training） | 2:4 稀疏推理（Inference） |
| :--- | :--- | :--- |
| **核心收益与显存开销** | 仅获得**计算（Compute）加速**，存在轻微**显存惩罚（$9/8\times$）** | 同时获得**计算 + 显存/带宽双重加速** |
| **稀疏化时机** | 必须在**运行时（Runtime）**动态完成 | 可在**离线（Offline）**一次性完成 |
| **矩阵存储份数** | 必须同时保存**原矩阵 $W$ 与转置矩阵 $W^\top$** 的压缩态 | 仅需保存**单份 $W$** 即可 |
| **输出布局与转置处理** | 必须产出**连续（contiguous）输出**，以对接分布式集合通信（AllReduce 等） | 可返回非连续 View，交由 **`torch.compile`** 自动消除后续转置 |

### 5.4 2:4 稀疏训练核心组件与完整源码（Slides 20–22）

Slide 20 将 2:4 稀疏训练拆解为四个关键系统组件：

1. **快速在线稀疏化算子（Fast Sparsification Ops）**：单次融合核函数高效计算 `X_compressed`（供前向使用）与 `X_t_compressed`（供反向使用）。
2. **自定义 `torch.autograd.Function`**：
   - **前向（Forward）**：将输入压缩为稀疏张量子类 `X_compressed`，计算 $\text{output} = X W^\top$。
   - **反向（Backward）**：计算输入梯度 $\text{input.grad} = \text{output.grad} \cdot W$ 以及权重梯度 $W.\text{grad} = \text{output.grad}^\top \cdot \text{input}$（复用 `X_t_compressed`；注：原幻灯片将两式合并简写为 `input.grad = output.grad @ W.grad = output.grad.T @ input`）。
3. **`cuSPARSELt` 稀疏矩阵乘后端**。
4. **面向分布式集合通信的转置融合（Transposition Fusion）**。

Slide 21 与 Slide 22 完整展示了 xFormers 中 `_Sparsify24Func` 的 `forward` 与 `backward` 实现源码：

```python
class _Sparsify24Func(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, algo: str, gradient: str, backend: str):  # type: ignore[override]
        if gradient not in [GRADIENT_SP24, GRADIENT_DENSE]:
            raise ValueError(
                f"Invalid gradient type: '{gradient}'. "
                f"Expected '{GRADIENT_SP24}' or '{GRADIENT_DENSE}'"
            )
        if not isinstance(x, Sparse24Tensor):
            (packed, meta, packed_t, meta_t, threads_masks) = SparsifyBothWays.OPERATOR(
                x, algorithm=algo, backend=backend
            )
            cls = (
                Sparse24TensorCutlass
                if backend == BACKEND_CUTLASS
                else Sparse24TensorCuSparseLt
            )
            out = cls(
                x.shape,
                packed=packed,
                meta=meta,
                packed_t=packed_t,
                meta_t=meta_t,
                threads_masks=threads_masks,
                requires_grad=False,
            )
        else:
            if x.threads_masks is None:
                raise ValueError("!!")
            out = x
        ctx.threads_masks = out.threads_masks
        ctx.meta = out.meta
        ctx.meta_t = out.meta_t
        ctx.dtype = out.dtype
        ctx.gradient = gradient
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        if isinstance(grad_out, Sparse24Tensor):
            return grad_out, None, None, None
        assert not isinstance(grad_out, Sparse24Tensor)
        assert grad_out.dtype == ctx.dtype
        if ctx.gradient == GRADIENT_SP24:
            packed, packed_t = SparsifyApply.OPERATOR(grad_out, ctx.threads_masks)
            grad_in: torch.Tensor = Sparse24TensorCutlass(
                grad_out.shape,
                packed,
                ctx.meta,
                packed_t,
                ctx.meta_t,
                ctx.threads_masks,
                requires_grad=grad_out.requires_grad,
            )
        elif ctx.gradient == GRADIENT_DENSE:
            assert ctx.threads_masks.is_contiguous()
            grad_in = SparsifyApplyDenseOutput.OPERATOR(grad_out, ctx.threads_masks)
        else:
            assert False, f"Unsupported gradient type: {ctx.gradient}"
        return (
            grad_in,
            None,
            None,
            None,
        )
```

源码设计要点解析：
- `SparsifyBothWays.OPERATOR` 一次性输出正向压缩数据与元数据 `(packed, meta)`、转置压缩数据与元数据 `(packed_t, meta_t)` 以及供反向传播复用的逐线程掩码 `threads_masks`。
- `backward` 支持两种梯度模式：`GRADIENT_SP24` 沿用前向保存的 `threads_masks` 直接将上游梯度压缩为 `Sparse24TensorCutlass` 以进一步加速反向 GEMM；`GRADIENT_DENSE` 则通过 `SparsifyApplyDenseOutput.OPERATOR` 按前向掩码将对应置零位置的梯度归零，返回稠密梯度张量。

### 5.5 稀疏训练的三大开放问题（Slide 23）

1. **自定义 `autograd.Function` 与 `torch.compile` 的兼容性冲突**：TorchDynamo 在进行图推测（speculating）时，因为 `forward` 返回了一个张量子类（`Sparse24Tensor`），便假定反向传播流入 `backward` 的 `grad_out` 也属于同一张量子类（这正是 Slide 22 高亮行 `if isinstance(grad_out, Sparse24Tensor):` 试图绕过的边界问题）。
2. **双路压缩张量的显存复用**：能否让 `A_compressed` 与 `A_t_compressed` 共享同一份非零元素存储空间？表面看两者包含的非零元素集合完全一致，但在底层硬件布局中二者经过了不同的 **Swizzle 重排**，因此无法直接零拷贝共享。
3. **基于 `torch.compile` 重写快速稀疏化例程**：Quansight 的 Alek（Aleksandar Samardžić）已基于 `torch.compile` 为 CUTLASS 编写了高效的稀疏化例程，未来探索能否将同类方法扩展至 `cuSPARSELt` 格式。

---

## 6. 未来方向与 GPU MODE 社区挑战清单（Slides 24–27）

### 6.1 稀疏模式的组合与演进（Slides 24–25）

1. **块稀疏 + 2:4 稀疏嵌套叠加（Block Sparsity + 2:4 Sparsity）**：存在两种层次化组合方式——要么让每个非零块内部继续施加 2:4 稀疏，要么以块为粒度按 2:4 规律排布（Block-level 2:4）。
2. **置乱块稀疏（SHFL-BW）**：将通道/行置乱（Shuffle）融入稀疏模式以获取更高的精度灵活性，并借助 `torch.compile` 融合 Shuffle 操作，将额外开销压至极低。Slide 25 展示了 SHFL-BW（Figure 3）从非结构化逼近到 Tensor Core 稠密分块的四步在线变换机制：

```text
灵活性 (Flexibility) <=========================================> 计算效率 (Computation Efficiency)

(a) Unstructured     (b) Shfl-BW (行模式聚类前)     (c) Vector-wise (同行模式聚组)    (d) Block-wise (列拼接成块)
[■ . . . ■ .]        1:[■ . ■ . . .]  --+          1:[■ . ■ . . .]  \                [■ ■] . . . .  \
[. ■ . . ■ .]        2:[. ■ . ■ . .]  --+-+        4:[■ . ■ . . .]  / v 行成组       [■ ■] . . . .  /
[. . ■ . . ■]   ≈    3:[■ . ■ . . ■]  --+-+--+  => 2:[. ■ . ■ . .]              =>   [■ ■] . . . .   --> Tensor Core
[■ . ■ . . .]        4:[■ . ■ . . .]  --+ |  |     5:[. ■ . ■ . .]                   [■ ■] . . . .       高效稠密计算
[. . . ■ . ■]        5:[. ■ . ■ . .]  ----+  |     3:[■ . ■ . . ■]                   [■ ■][■ p] . .
[■ . ■ . . ■]        6:[■ . ■ . . ■]  -------+     6:[■ . ■ . . ■]                   [■ ■][■ p] . .
                                                                                         (p=pad)
                     |-- Step 1: 聚合相同模式的行 -->|-- Step 2: 拼接非零列成稠密 Tile -->|
```

3. **2:4 稀疏 Dropout（2:4 Sparse Dropout）**：探索将传统随机 Dropout 替换为符合 2:4 硬件模式的稀疏失活机制（讲者顺带调侃了一句："Do people still use dropout anymore?"）。

### 6.2 面向 CUDA / GPU MODE 社区的底层核函数攻坚清单（Slide 26）

Slide 26 为 GPU 核函数开发者列出了八项极具工程价值的具体优化方向：

- **缩小 CUTLASS 与 `cuSPARSELt` 的性能差距**（特别致谢 Aleksandar Samardžić 在该方向的杰出工作）
- **将转置直接融合进稀疏矩阵乘核函数**（Fuse transposition into matmul），彻底消除外围转置访存
- **将反量化融合进 CUTLASS 稀疏内核**（Fuse dequant into CUTLASS kernel），打通“低比特量化 + 2:4 稀疏”的联合加速
- **稀疏内核的参数自动调优**（Autotuning parameters for sparse kernels，覆盖不同矩阵形状的 Tile/Split-K 策略）
- **编写更大粒度的融合核函数**（Writing larger fused kernels，如融合偏置、激活与稀疏化）
- **探索更灵活的硬件友好稀疏模式**（More flexible sparsity patterns）
- **按稀疏格式加载并现场处理的内核**（Load-as-sparse kernels）
- **推动在 Triton 中引入 2:4 稀疏原生支持**（Add to Triton?）

### 6.3 总结（Slide 27）

- **长期愿景**：GPU 稀疏计算仍处于早期阶段，但正在构建能够将可部署模型容量推向 **$2\times$ 甚至更高规模**的底层基础设施。
- **精度是当前核心瓶颈**：硬件与内核需要向算法研究者开放更灵活的稀疏模式，以降低精度恢复门槛。
- **性能已获工程验证**：实测已充分证明 GPU 稀疏化可行且能带来显著端到端提速；后续可通过叠加不同维度的稀疏/量化技术并攻克边角矩阵形状进一步榨干硬件潜能。
- **核心洞察**：在现代 AI 系统中，**模型精度（Accuracy）与系统性能（Performance）正变得前所未有地紧密交织（intertwined）**——算法剪枝模式的设计必须与 GPU 硬件执行单元协同演进。
