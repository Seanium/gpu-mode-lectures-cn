本精学指南从 **GPU 微架构、Roofline 访存-计算模型、压缩编码数学推导**与 **PyTorch/CUTLASS/cuSPARSELt 系统集成**四个维度，彻底拆解 Lecture 11（GPU Sparsity）的底层原理。通过阅读本页，你将精准回答三个系统工程核心问题：为什么非结构化稀疏在 GPU 上几乎无法提速？NVIDIA Sparse Tensor Core 如何用极小硅片面积换取 $2\times$ 峰值算力？以及为什么 2:4 稀疏在 LLM Prefill 阶段收益可观、却在单请求 Decode 阶段需要与 INT4/FP8 低比特量化联用？

---

## 1. 系统定位与稀疏加速的底层矛盾

在现代大模型与视觉 Transformer 的推理与训练栈中，**算子性能优化**围绕 Roofline 模型的两条天花板展开：**峰值算力（TFLOPS）**与 **HBM 显存带宽（TB/s）**。低比特量化（L30 / L33 / L84）通过压缩每个标量的位宽 $b$ 同时压低搬运字节数并切换至高吞吐低精度 MMA 指令；而**稀疏化（Sparsity）**则是与之正交的另一压缩维度——通过裁减矩阵中无效的乘加项（MAC），同时削减有效 FLOPs 与权重字节数。

然而在 GPU 的 SIMT/Tensor Core 微架构上，**“零值比例高”绝不自动等价于“执行时间短”**。核心矛盾源自 GPU 执行单元的物理约束：

| 稀疏粒度 | 零值约束 | 硬件执行效率制约机制 | 适用后端与实测特性 |
| :--- | :--- | :--- | :--- |
| **非结构化（Unstructured）** | 任意元素置零 | 破坏 Warp 级 128B 合并访存（Coalescing）；索引解包产生高开销；无法送入固定形状的 Tensor Core MMA 指令 | 仅在稀疏度 $>99\%$ 的传统科学计算 SpMM 中优于稠密 |
| **2:4 半结构化（Semi-Structured）** | 每连续 4 个元素含 2 个零 | 满足定长 2-bit 索引打包，硬件通过 4-to-2 MUX 零气泡筛选右操作数，直接复用稠密 FMA 阵列 | Ampere/Hopper 原生 `mma.sp` / `wgmma.sp`；理论 $2\times$ 算力，实测均速 $\approx 1.6\times$ |
| **块稀疏（Block-wise）** | $B_M \times B_K$ 整块置零 | 仅当块尺寸 $B \ge$ Tensor Core / Threadblock Tile 尺寸（通常 $\ge 32$ 或 $64$）时可整块跳过计算与加载 | ViT-L 上 `blocksize=8` 慢至 `0.003×`，`blocksize=64` 在 $90\%$ 稀疏度下达 `2.20×` |
| **结构化（Row/Channel-wise）** | 整行/整列/整头移除 | 直接缩减矩阵维度 $(M,N,K)$，零开销复用 cuBLAS 稠密核函数 | 硬件效率 $100\%$，但破坏模型表征能力最严重 |

<div class="callout" markdown="1">
<strong>核心微架构原则：GPU 稀疏的本质是“用结构换调度确定性”</strong>

Tensor Core 的每一条矩阵乘指令（如 `mma.sync` 或 `wgmma`）在硬件层面都是严格锁步的固定维度脉动/点积阵列，不支持运行时针对单个零元素的分支跳转。**2:4 半结构化稀疏**之所以成为工业界分水岭，是因为它将每个 4 元组内的非零数量严格钉死为常数 2——**硬件无需做动态负载均衡或变长索引查表，所有线程束在每个时钟周期执行完全一致的指令流**。
</div>

---

## 2. 数学推导：2:4 压缩存储、元数据开销与量化叠加分析

### 2.1 2:4 元数据编码与精确显存/带宽压缩比

设原始稠密权重矩阵为 $W \in \mathbb{R}^{R \times C}$，单个元素位宽为 $b\text{ bits}$（如 FP16 时 $b=16$，INT8/FP8 时 $b=8$）。在沿列维度（即内积归约维 $K$）施加 2:4 半结构化稀疏后，每连续 $4$ 个元素构成一个压缩组：

1. **原始稠密组大小**：$4b\text{ bits}$。
2. **压缩后非零载荷（Values Payload）**：严格保留 $2$ 个非零元素，占用 $2b\text{ bits}$，占原始稠密大小的固定比例为：
   $$\frac{2b}{4b} = 50\%$$
3. **2-bit 位置索引元数据（Metadata）**：每个保留的非零元素需要记录它在原 4 元组中的位置索引 $p \in \{0, 1, 2, 3\}$，因此每个非零元素消耗 $\log_2 4 = 2\text{ bits}$，每组共产生 $2 \times 2 = 4\text{ bits}$ 元数据（注：虽然 $\binom{4}{2}=6$ 种合法位置组合信息熵仅需 $\lceil\log_2 6\rceil = 3\text{ bits}$，但硬件采用定长 $4\text{ bits}$ 对齐编码，以换取无移位除法、单周期硬件译码）。

将载荷与元数据相加，**每组总存储占用为 $(2b + 4)\text{ bits}$**。相对于原始稠密张量 $4b\text{ bits}$，**总显存占用比**与**理论显存/带宽压缩比**分别为：

$$\text{Footprint Ratio}(b) = \frac{2b + 4}{4b} = \frac{1}{2} + \frac{1}{b}, \qquad \text{Compression Ratio}(b) = \frac{4b}{2b + 4} = \frac{2b}{b + 2}$$

值得特别注意元数据占比的**两种统计口径**（阅读芯片白皮书与论文时极易混淆）：
- **相对原始稠密体积**：$\frac{4}{4b} = \frac{1}{b}$；
- **相对压缩后非零载荷体积**：$\frac{4}{2b} = \frac{2}{b}$（即压缩后每 $2b\text{ bits}$ 数据需要额外附加 $4\text{ bits}$ 元数据）。

将深度学习常用精度代入公式，得到完整的精确对照表：

| 数据格式 | 位宽 $b$ (bits) | 非零载荷占原体积 | 元数据占原体积（占压缩载荷） | 总显存占用比 | 带宽/容量压缩比 | 相对稠密 FP16 综合压缩比 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 / TF32** | 32 | $50.0\%$ | $3.125\%$ ($6.25\%$) | $53.125\%$ ($17/32$) | **$1.882\times$** | $0.941\times$ |
| **FP16 / BF16** | 16 | $50.0\%$ | $6.25\%$ ($12.5\%$) | **$56.25\%$** ($9/16$) | **$1.778\times$** | **$1.778\times$** |
| **INT8 / FP8** | 8 | $50.0\%$ | $12.5\%$ ($25.0\%$) | **$62.50\%$** ($5/8$) | **$1.600\times$** | **$3.200\times$** |
| **INT4 / FP4** | 4 | $50.0\%$ | $25.0\%$ ($50.0\%$) | **$75.00\%$** ($3/4$) | **$1.333\times$** | **$5.333\times$** |

从上表可得出一条关键的缩放定律：**随着标量位宽 $b$ 降低，2-bit 定长元数据的相对开销 $\frac{1}{b}$ 线性上升**。在 FP16 下，元数据仅为压缩载荷的 $12.5\%$（占原稠密矩阵的 $6.25\%$），总显存降至 $56.25\%$（$1.78\times$ 带宽节省）；在 INT8/FP8 下，元数据占原稠密矩阵的 $12.5\%$，总显存为 $62.5\%$（$1.60\times$ 带宽节省）；若进一步与 4-bit 量化（INT4/FP4）叠加，元数据本身已占压缩载荷的 $50\%$（2:4 仅在 INT4 基础上额外带来 $1.33\times$ 压缩），但相对原始 FP16 权重的综合存储压缩比仍高达 **$5.33\times$**！

请通过下方的交互位宽解剖器切换不同 AI 浮点精度格式（FP32 / BF16 / FP16 / FP8 / FP4），结合上面的公式 $\text{Footprint Ratio}(b) = \frac{1}{2} + \frac{1}{b}$ 直观比对“符号/指数/尾数位宽”与“每非零元固定 2-bit 稀疏索引”的相对比例：

<div data-widget="gm-quant-bits"></div>

### 2.2 为什么 2:4 稀疏训练反而有 $9/8\times$ 显存惩罚？（Slide 19 推导）

Slide 19 指出：2:4 稀疏在推理阶段节省显存，但在训练阶段存在**轻微的显存惩罚（$9/8\times$）**。其精确来源就在上述 $9/16$ 公式中：

- 在标准线性层训练的前向与反向传播中，前向计算 $Y = X W^\top$ 需要沿 $K$ 维做 2:4 压缩的矩阵 $A_{\text{compressed}}$，而反向计算权重梯度或激活梯度需要沿转置维做 2:4 压缩的矩阵 $A^\top_{\text{compressed}}$。
- 对于 FP16/BF16 张量，单份压缩表示（含非零载荷与 2-bit 元数据）占原稠密张量的 $\frac{9}{16}$。
- 当训练期必须在显存中同时保留正向与转置两份压缩表示（由于底层硬件 Layout Swizzle 不同，目前难以共享物理内存）时，总显存占用恰好为：
  $$\frac{9}{16} + \frac{9}{16} = \frac{18}{16} = \frac{9}{8} = 1.125\times$$
- 这不仅解释了 Slide 19 的 $9/8$ 系数，也直接阐明了 Slide 23 中为何“能否让 `A_compressed` 与 `A_t_compressed` 复用非零元素显存”被列为稀疏训练的核心开放问题。

---

## 3. 硬件微架构解剖：Sparse Tensor Core 4-to-2 MUX 数据通路

为什么 2:4 稀疏在显存带宽上只节省 $1.60\times\text{–}1.78\times$，却能让 Tensor Core 的峰值数学吞吐（TFLOPS）**精确翻倍至 $2.0\times$**？答案藏在 NVIDIA Ampere（SM80）与 Hopper（SM90）引入的 **Sparse Tensor Core 硬件数据通路**中。

以 FP16 矩阵乘累加为例，Ampere 上的稠密 PTX 指令为 `mma.sync.aligned.m16n8k16`（一次计算 $16\times 8\times 16$），而 2:4 稀疏 PTX 指令为 **`mma.sp.sync.aligned.m16n8k32`**——在相同的寄存器输出规模与相同的指令发射延迟下，**单条指令沿归约维 $K$ 处理的等效元素数从 $16$ 翻倍至 $32$**（Hopper 的异步 Warp Group 稀疏指令 `wgmma.mma_async.sp` 同理，将 FP16 的 $K$ 维从 $16$ 扩展至 $32$，FP8/INT8 的 $K$ 维从 $32$ 扩展至 $64$）。

下图展示了 Sparse Tensor Core 内部每组 4 个 $K$ 维元素的硬件执行通路（**4-to-2 硬件多路复用器 MUX Datapath**）：

```text
  左操作数 A (压缩后, 长度 K/2)      2-bit 元数据 E (每组 4 bits)         右操作数 B (稠密激活, 长度 K)
  +-----------+-----------+         +-----------+-----------+         +-----+-----+-----+-----+
  |  a_nz0    |  a_nz1    |         | idx0 (2b) | idx1 (2b) |         | b_0 | b_1 | b_2 | b_3 |
  | (e.g. a0) | (e.g. a2) |         |  (0b00)   |  (0b10)   |         +--+--+--+--+--+--+--+--+
  +-----+-----+-----+-----+         +-----+-----+-----+-----+            |     |     |     |
        |           |                     |           |                  v     v     v     v
        |           |                     |           |             +---------------------------+
        |           |                     +-----------+-----------> |   4-to-2 硬件多路复用器     |
        |           |                        选择控制线              |   (Hardware 4:2 MUX)      |
        |           |                                               +---------+-------+---------+
        |           |                                                         |       |
        |           |                                                选中 b_0 |       | 选中 b_2
        v           v                                                         v       v
  +-----------------------+                                         +-----------------------+
  |   A 非零操作数总线      |                                         |   B 筛选后操作数总线    |
  |    [a_nz0, a_nz1]     |                                         |   [b_{idx0}, b_{idx1}]|
  +-----------+-----------+                                         +-----------+-----------+
              |                                                                 |
              +-------------------------------+---------------------------------+
                                              v
                    +---------------------------------------------------+
                    |    标准 Tensor Core FMA 阵列 (物理面积不变!)         |
                    |    acc += a_nz0 * b_{idx0} + a_nz1 * b_{idx1}     |
                    |    (单周期物理执行 2 次 MAC = 等效跳过 2 个零的 4 MAC)|
                    +---------------------------------------------------+
```

从微架构图可以直接推导出三个极具工程价值的结论：

1. **为什么硬件成本极低却换来 $2.0\times$ 算力？**
   FMA 乘加阵列占 Tensor Core 绝大部分晶体管面积与功耗。Sparse Tensor Core **没有增加任何额外的 FMA 单元**，只是在操作数 $B$ 进入 FMA 之前插入了极轻量的 4-to-2 硬件多路复用器（MUX）及元数据寄存器读取端口。物理上每个周期执行与稠密模式相同次数的有效 FMA，但因为跳过了 $50\%$ 的零乘加，**等效稠密计算吞吐精确翻倍**（例如 A100 FP16 从 $312 \to 624\text{ TFLOPS}$，H100 SXM FP16 从 $989 \to 1979\text{ TFLOPS}$）。
2. **为什么强制要求“左矩阵 $A$ 稀疏、右矩阵 $B$ 稠密”？**
   硬件 MUX 只布设在操作数 $B$ 的输入通路上，元数据寄存器端口只绑定操作数 $A$。如果在两侧都布设 MUX 会使硅片布线与寄存器带宽成本倍增。这就是 Slide 12 中 PyTorch 必须将线性层 $Y = X W^\top$ 重写为
   $$Y = \left(W X^\top\right)^\top$$
   的根本硅片原因——只有把压缩权重 $W$ 放到左操作数位置，才能触发 `mma.sp` / `wgmma.sp`！
3. **为什么实际加速均值是 $1.6\times$ 而非 $2.0\times$？**
   即使处于纯计算受限区，指令发射还需额外读取元数据矩阵 $E$（消耗寄存器文件端口与 Shared Memory 带宽），且 `cuSPARSELt` / `CUTLASS` 对矩阵维度的分块对齐（Padding）、K 维 Split-K 归约及外围转置均会产生额外周期。因此在大尺寸规整 GEMM 上通常稳定达到 **$1.5\times\text{–}1.8\times$**（均值约 $1.6\times$）。

---

## 4. Roofline 性能模型：Prefill vs Decode 的分化与量化协同

理解 2:4 稀疏落地成败的最关键工具是 **Roofline 模型**。考虑线性层 $Y = X W^\top$，其中激活 $X \in \mathbb{R}^{M \times K}$（$M = \text{batch} \times \text{seq\_len}$），权重 $W \in \mathbb{R}^{N \times K}$，输出 $Y \in \mathbb{R}^{M \times N}$。

### 4.1 稠密 vs 2:4 稀疏的算术强度（Arithmetic Intensity）与瓶颈切换

以 FP16（每元素 $2\text{ B}$）为例，该层的等效稠密浮点运算量为 $2MNK\text{ FLOPs}$。忽略极小偏置项，HBM 总访存字节数为：

- **稠密 FP16**：
  $$B_{\text{dense}} = 2(MK + NK + MN)\text{ Bytes}$$
- **2:4 稀疏 FP16**（权重占 $9/16$，激活与输出仍为稠密）：
  $$B_{\text{sp24}} = 2MK + \frac{9}{8} NK + 2MN\text{ Bytes}$$

记硬件稠密峰值算力为 $P_{\text{dense}}$、稀疏峰值算力为 $P_{\text{sp24}} = 2 P_{\text{dense}}$、HBM 显存带宽为 $\text{BW}$，则两种模式的 Roofline 拐点（Ridge Point，即从 Memory-Bound 切换为 Compute-Bound 所需的最低算术强度）分别为：

$$I_{\text{ridge, dense}} = \frac{P_{\text{dense}}}{\text{BW}}, \qquad I_{\text{ridge, sp24}} = \frac{2 P_{\text{dense}}}{\text{BW}} = 2\, I_{\text{ridge, dense}}$$

以 **NVIDIA H100 SXM**（$P_{\text{dense}} = 989\text{ TFLOPS}$，$P_{\text{sp24}} = 1979\text{ TFLOPS}$，$\text{BW} = 3.35\text{ TB/s}$）为例：
- 稠密 FP16 拐点约为 $I_{\text{ridge, dense}} \approx 295\text{ FLOP/Byte}$；
- **2:4 稀疏 FP16 的等效拐点翻倍至 $I_{\text{ridge, sp24}} \approx 590\text{ FLOP/Byte}$**！

这一翻倍效应直接导致了 **Prefill（大 Batch）** 与 **Decode（小 Batch）** 两个场景截然不同的加速表现：

| 推理/训练场景 | 典型 Token 数 $M$ | 主导瓶颈 | 2:4 稀疏 FP16 理论加速上限 | 工程实测表现与原因 |
| :--- | :---: | :--- | :---: | :--- |
| **LLM Prefill / ViT 推理 / 预训练** | $M \ge 512$（甚至数千） | **Compute-Bound**（算力受限） | **$2.00\times$** | **实测 $1.5\times\text{–}1.8\times$**；Tensor Core 满载，双倍 `mma.sp` 吞吐直接转化为端到端提速（如 Slide 11 的 SAM `vit_h` `bs=32`） |
| **中等 Batch 服务** | $M \approx 64\text{–}256$ | **过渡区（Hybrid）** | $1.78\times\text{–}2.00\times$ | **实测 $1.3\times\text{–}1.6\times$**；由于稀疏拐点翻倍，稠密下原本接近算力受限的形状在稀疏下退回访存受限 |
| **LLM 单请求 / 极小 Batch Decode** | $M = 1\text{–}8$（GEMV 主导） | **Memory-Bound**（HBM 权重带宽受限） | $\le \mathbf{1.78\times}$（受限于 $16/9$ 权重压缩比） | **收益微弱甚至负加速**；Tensor Core 空转，且 `cuSPARSELt`/`CUTLASS` 分块要求最小 $M$ 对齐（如 $M$ 对齐到 8/16/64），极小 $M$ 时填充计算与解码元数据抵消了 $1.78\times$ 带宽节省 |

<div class="callout" markdown="1">
<strong>破局之道：为什么必须将“2:4 稀疏”与“低比特量化（INT4 / FP8）”联合使用？</strong>

在单请求 Decode 阶段（Memory-Bound），单纯使用 FP16 2:4 稀疏最多只能把权重访存压到 $56.25\%$（$1.78\times$），远不如单纯使用 W4A16 量化压到 $25\%$（$4.0\times$）来得直接。但如果将二者正交叠加：
- **2:4 + INT4（如 Marlin 2:4 / W4A16-2:4）**：显存带宽占用压至稠密 FP16 的 **$18.75\%$（$5.33\times$ 理论带宽压缩）**，在 Decode 阶段突破纯 W4 的 $4\times$ 上限；同时在 Prefill/大 Batch 阶段通过融合反量化喂给 FP16 Sparse Tensor Core，吃满双倍算力（对应 Slide 26 的 “Fuse dequant into CUTLASS kernel”）。
- **2:4 + FP8（Hopper `wgmma.sp` FP8）**：兼享 FP8 的 $2\times$ 算力与 2:4 稀疏的 $2\times$ 算力，H100 理论峰值飙升至 **$3958\text{ TFLOPS}$**（稠密 FP16 的 $4\times$），且权重字节数降至稠密 FP16 的 $31.25\%$（$3.2\times$ 压缩），实现 Prefill 与 Decode 双阶段收益最大化。
</div>

---

## 5. 块稀疏的硬件悬崖与精度恢复技术谱系

### 5.1 为什么 Slide 13 的块稀疏在 `blocksize=8` 时慢至 `0.003×`？

Slide 13 的 ViT-L 微基准表（`bs=256`）提供了一个极其经典的 GPU 性能反直觉案例：当 `sparsity_level = 0.9`（裁掉了 $90\%$ 的参数）时，`blocksize=8` 居然只有稠密速度的 **`0.007×`**（慢了 140 多倍），而 `blocksize=64` 则飙升至 **`2.202×`**。

其微架构根源在于 **Block Size 与 Tensor Core Threadblock Tile 的匹配关系**：
1. 现代 GPU 高性能 GEMM 内核（CUTLASS / cuBLAS）的每个 Threadblock 通常负责计算 $64\times 64$、$128\times 128$ 或 $128\times 256$ 的输出 Tile，每次从 HBM 异步搬运（`cp.async` / TMA）大块数据进入 Shared Memory 以摊销延迟并实现高数据复用。
2. 当 `blocksize = 8` 时，单块仅有 $8\times 8$ 个元素（FP16 仅 $128\text{ B}$），连一条 `mma.m16n8k16` 指令的最小粒度都填不满；内核被迫为海量微小块维护 BSR 行列索引、频繁触发非合并加载，并且几乎丧失 Shared Memory 级的数据复用，导致算术强度坍塌。
3. 当 `blocksize = 32` 特别是 `64` 时，单个非零块正好对齐到一个 Warp/Threadblock 的完整计算 Tile，内核可以直接通过块索引表**整块跳过零 Tile**，而在非零块内部以接近稠密 cuBLAS 的满效率调用 Tensor Core，因此在 $90\%$ 稀疏度下轻松跑出 $1.63\times\text{–}2.20\times$ 真实加速。

### 5.2 精度恢复算法工程选型谱系

Slide 14 与 Slide 27 反复强调：**“精度恢复是目前稀疏落地的最大瓶颈。”** 下表汇总了课件中提及及工业界主流的五类稀疏精度恢复方案：

| 方案名称 | 适用稀疏模式 | 是否需要重训练 | 核心算法机制 | 典型适用模型与代价 |
| :--- | :--- | :---: | :--- | :--- |
| **幅度剪枝（Magnitude）** | 2:4 / 任意 | 否 | 每 4 个元素直接保留绝对值最大的 2 个 | 零成本但精度跌落大（如 Slide 11 SAM `0.5842 -> 0.5331`） |
| **Prune-Once-Retrain** | 2:4 | 是（完整或部分微调） | 一次性按幅值固定 2:4 掩码，保持零位冻结并重训练恢复权重 | ResNet / BERT / FairSeq 等中小模型几乎零损（Slide 11 表 2） |
| **SparseGPT** | 2:4 / 非结构化 | 否（仅需少量校准样本） | 逐层计算输入协方差海森逆矩阵 $H^{-1} = (2X^\top X + \lambda I)^{-1}$，剪去权重的误差实时补偿至同层剩余非零权重 | 7B–70B+ LLM 单卡数小时完成；2:4 下困惑度退化远小于幅值剪枝 |
| **Wanda** | 2:4 / 非结构化 | 否（极速单次前向校准） | 引入输入激活范数加权评分 $S_{ij} = |W_{ij}| \cdot \|X_j\|_2$，在每组 4 个元素中保留得分最高的 2 个 | 无需矩阵求逆，分钟级完成百亿 LLM 剪枝，适合与少量 LoRA/续训衔接 |
| **Superblock / DRESS / SHFL-BW** | 块稀疏 / 置乱块稀疏 | 是 / 渐进训练 | 通过动态掩码演化（DRESS）或在线行/列置乱聚组（SHFL-BW）在块级规整性与精度间折中 | ViT-L 块稀疏（Slide 13：`1.44×` 提速，`78% -> 76%` Top-1） |

---

## 6. PyTorch 工程落地与 2:4 稀疏训练系统深潜

### 6.1 `SparseSemiStructuredTensor` 分派机制与 `torch.compile` 最佳实践

调用 `torch.sparse.to_sparse_semi_structured(weight)` 时，PyTorch 底层执行了以下操作：
1. **合法性校验与压缩**：校验张量维度（`cuSPARSELt` 与 `CUTLASS` 对 FP16/BF16/INT8 的 $M, N, K$ 均有 32/64 对齐要求），调用底层压缩核函数将 $(N, K)$ 权重压成 $(N, K/2)$ 非零数据与打包好的 2-bit 元数据张量。
2. **`__torch_dispatch__` 拦截**：`SparseSemiStructuredTensor` 是一个 Python Tensor Subclass。当执行 `F.linear(x, W_sparse, bias)` 时，PyTorch 的分派器拦截底层的 `aten.addmm` / `aten.mm` 调用，自动重写为 $(W_{\text{sparse}} X^\top)^\top$ 并路由至 `cuSPARSELt`（默认，通常更快）或 `CUTLASS`（可通过 `SparseSemiStructuredTensor._FORCE_CUTLASS = True` 强制切换）。
3. **为何强烈建议配合 `torch.compile`？**
   - 在 Eager 模式下，$(W X^\top)^\top$ 引入的输入/输出转置如果遇到后续算子（如 LayerNorm、GeLU、Residual Add）要求连续内存，会触发独立的显存重排（`.contiguous()` 拷贝核函数），吃掉 $10\%\text{–}20\%$ 的加速收益。
   - 启用 `torch.compile(model)` 后，TorchInductor 会将 `X.T` 融合进上游算子的写回索引，或将稀疏矩阵乘输出的非连续 View 直接融合进下游逐元素算子（Pointwise Fusion）的访存步长中，从而**零额外访存消除转置开销**。

### 6.2 2:4 稀疏训练的三大底层陷阱（Slides 18–23 源码拆解）

将 2:4 稀疏推进到训练阶段远比推理复杂，核心挑战在于前向、反向与编译器的三重耦合：

1. **融合双路稀疏化算子（`SparsifyBothWays`）**：
   如果前向先做一次稀疏化算出 `(packed, meta)`，反向再重新扫描输入张量做一次转置稀疏化算出 `(packed_t, meta_t)`，两次额外的全局显存读写就会打破 $\text{Time}(\text{Sparsify}) + \text{Time}(\text{sparse\_mm}) < \text{Time}(\text{dense\_mm})$ 的不等式。因此 xFormers 编写了融合 CUDA 核函数 `SparsifyBothWays`，在 Shared Memory 分块中**一次读取稠密激活 $X$，同步完成行向与列向的 2:4 筛选、压缩与 Swizzle 布局重排**，一次性写出 `(packed, meta, packed_t, meta_t, threads_masks)`。
2. **激活稀疏位置选择（`preact` vs `postact`）**：
   在 Slide 17 的 ViT-Base GeLU MLP 实验中，GeLU 在负半轴具有近似截断特性但非严格零值（不同于 ReLU）。在 `fc1` 之后、`GeLU` 之前施加 2:4 稀疏（`sp24_preact`）与在 `GeLU + Dropout` 之后施加 2:4 稀疏（`sp24_postact`）相比，前者直接约束了线性输出的高斯分布结构，后者则需注意保留幅值较大的正向主激活（Slide 17 代码中使用 `x.abs()` 参与排序或掩码选择时务必注意不要误丢符号——工程实现中应当用 `|x|` 决定掩码，同时保留原带符号值 `x`！）。
3. **TorchDynamo 子类推测冲突（Slide 22–23）**：
   在 `_Sparsify24Func.forward` 返回 `Sparse24Tensor`（Tensor Subclass）时，TorchDynamo 追踪计算图会推测反向传播传入 `backward` 的 `grad_out` 同样具有该子类类型，但实际运行时上游标准稠密算子（如 CrossEntropy / LayerNorm 反向）传回的往往是普通稠密 `torch.Tensor`。因此 Slide 22 源码开头不得不加入显式类型守卫 `if isinstance(grad_out, Sparse24Tensor): return grad_out, None, None, None` 并在 `GRADIENT_SP24` 与 `GRADIENT_DENSE` 两条路径中手动复用 `ctx.threads_masks`。

<div class="callout" markdown="1">
<strong>PyTorch 2:4 稀疏部署 Checklist（避免“越稀疏越慢”）</strong>

1. **检查硬件架构**：必须为 NVIDIA Ampere（SM80/86，如 A100/RTX 3090）或 Hopper/Ada/Blackwell（SM89/90/100，如 H100/RTX 4090/B200）；Volta/Turing（V100/T4）没有 Sparse Tensor Core，无法加速。
2. **检查矩阵维度与 Batch 规模**：确认线性层的 $M, N, K$ 均较大（Compute-Bound）且满足后端对齐倍数（通常推荐为 64 的倍数）；对于极小 Batch Decode，优先组合 **2:4 + INT4/FP8** 而非裸 FP16 2:4。
3. **开启 `torch.compile` 并做 Warmup**：必须打开编译以融合 $XW^\top = (WX^\top)^\top$ 产生的转置，并对 `cuSPARSELt` 的算法自动调优（Algorithm Search / Plan Init）完成预热后再计时。
4. **验证精度恢复配方**：切勿将未校准的简单幅值剪枝直接上线；中小模型采用 Prune-Once-Retrain，大模型采用 SparseGPT / Wanda + 少量微调恢复精度。
</div>

---

## 7. 深度推导与工程自测思考题

{% details 思考题 1：精确推导 2:4 稀疏在多精度下的带宽压缩比，并严格证明稀疏训练 $9/8\times$ 显存开销的来源 %}
**题目**：
1. 推导当张量元素位宽为 $b \in \{32, 16, 8, 4\}\text{ bits}$ 时，2:4 半结构化稀疏的总显存占用比与相对原始稠密矩阵的带宽节省倍数。
2. 为什么 4 选 2 组合只有 $\binom{4}{2} = 6$ 种，但 NVIDIA 硬件宁愿花 $4\text{ bits}$ 而不是 $3\text{ bits}$ 存储每组元数据？
3. 解释 Slide 19 中“2:4 稀疏训练带来 $9/8\times$ 显存惩罚”的数学推导过程，并说明如果改为 FP8 稀疏训练，该显存惩罚系数会变成多少？

**完整解答**：

1. **多精度存储占比与压缩比推导**：
   每 4 个元素为一组，原稠密占用 $4b\text{ bits}$。2:4 压缩后保留 2 个非零值（$2b\text{ bits}$）以及 2 个 2-bit 索引（$4\text{ bits}$），因此：
   $$\text{Footprint}(b) = \frac{2b + 4}{4b} = \frac{1}{2} + \frac{1}{b}, \qquad \text{Saving}(b) = \frac{2b}{b + 2}$$
   - $b=32$（FP32/TF32）：$\text{Footprint} = \frac{68}{128} = 53.125\%$，节省 $1.882\times$；
   - $b=16$（FP16/BF16）：$\text{Footprint} = \frac{36}{64} = 56.25\% = \frac{9}{16}$，节省 $\frac{16}{9} \approx 1.778\times$；
   - $b=8$（INT8/FP8）：$\text{Footprint} = \frac{20}{32} = 62.50\% = \frac{5}{8}$，节省 $\frac{8}{5} = 1.600\times$；
   - $b=4$（INT4/FP4）：$\text{Footprint} = \frac{12}{16} = 75.00\% = \frac{3}{4}$，节省 $\frac{4}{3} \approx 1.333\times$。

2. **为何用 4-bit 而非 3-bit 元数据**：
   - **字节/字对齐**：4 bits 恰好是半字节（Nibble），8 组元数据打包正好构成 1 个标准 32-bit 寄存器字（`uint32_t`），访存与寄存器切片均为 2 的幂次移位；若用 3 bits 会导致跨字节/跨 32-bit 寄存器边界撕裂，需要复杂位提取指令。
   - **硬件 MUX 直连译码**：将 4 bits 直接拆成高 2-bit（`idx1`）与低 2-bit（`idx0`），可直接接入两个独立的 4-to-1 MUX 选择信号端，零组合逻辑译码延迟；若用 3-bit 查表编码（0..5），则需要额外 LUT 译码电路增加关键路径延迟。

3. **稀疏训练显存惩罚系数**：
   - 在 FP16/BF16 稀疏训练中，为了同时支撑前向与反向稀疏 GEMM，需要同时缓存正向压缩表示 $A_{\text{comp}}$（占原张量 $\frac{9}{16}$）与转置压缩表示 $A^\top_{\text{comp}}$（由于 Swizzle 布局不同无法共享，另占 $\frac{9}{16}$），合计：
     $$\frac{9}{16} + \frac{9}{16} = \frac{18}{16} = \frac{9}{8} = 1.125\times$$
   - 若切换到 **FP8（$b=8$）** 进行 2:4 稀疏训练，单份压缩表示占原 FP8 稠密张量的 $\frac{5}{8}$，同时保存正向与转置两份时，相对稠密 FP8 的显存占用系数为：
     $$\frac{5}{8} + \frac{5}{8} = \frac{10}{8} = \frac{5}{4} = 1.25\times$$
   （虽然相对稠密 FP8 膨胀了 $25\%$，但相对稠密 FP16 仍仅有 $1.25 \times 0.5 = 0.625\times$ 的显存占用！）
{% enddetails %}

{% details 思考题 2：H100 SXM Roofline 实战计算——为何 Prefill 加速近 2× 而单请求 Decode 必须叠加量化？ %}
**题目**：
考虑 **LLaMA-3-8B** 的单个 MLP 升维投影层（$K = 4096,\; N = 14336$），部署在 **NVIDIA H100 SXM** 上（FP16 稠密峰值 $989\text{ TFLOPS}$，FP16 2:4 稀疏峰值 $1979\text{ TFLOPS}$，HBM3 带宽 $3.35\text{ TB/s}$）。忽略 kernel launch 与 padding 开销，基于理想 Roofline 模型分别计算以下两个场景的算术强度、计算时间、访存时间与理论最大加速比：
1. **单请求 Decode**：$M = 1$（FP16 稠密 vs FP16 2:4 稀疏 vs W4A16+2:4 稀疏）
2. **长上下文 Prefill**：$M = 2048$（FP16 稠密 vs FP16 2:4 稀疏）

**完整解答**：

该层的等效稠密浮点计算量为：
$$F = 2MNK = 2 \cdot M \cdot 14336 \cdot 4096 \approx 1.1744 \times 10^8 \cdot M\text{ FLOPs}$$

权重元素总数 $NK = 14336 \times 4096 = 58{,}720{,}256 \approx 58.72\text{ M}$ 个参数：
- 稠密 FP16 权重体积：$2NK \approx 117.44\text{ MB}$；
- 2:4 稀疏 FP16 权重体积：$\frac{9}{16} \times 117.44\text{ MB} \approx 66.06\text{ MB}$；
- 2:4 稀疏 + INT4（W4A16-2:4）权重体积：$\frac{3}{16} \times 117.44\text{ MB} \approx 22.02\text{ MB}$（含 2-bit 元数据，忽略极小 group scale）。

---

**场景 1：单请求 Decode（$M = 1$）**
- 等效 FLOPs：$F \approx 0.1174\text{ GFLOPs}$；激活与输出总访存仅 $2(K+N) \approx 36.9\text{ KB}$（可忽略）。
- **FP16 稠密**：
  - $T_{\text{compute}} = \frac{0.1174 \times 10^9}{989 \times 10^{12}} \approx 0.12\;\mu\text{s}$
  - $T_{\text{mem}} = \frac{117.44 \times 10^6}{3.35 \times 10^{12}} \approx \mathbf{35.06\;\mu\text{s}}$（严重 Memory-Bound，$\text{AI} \approx 1.0\text{ FLOP/B} \ll 295$）
- **FP16 2:4 稀疏**：
  - $T_{\text{compute}} \approx 0.06\;\mu\text{s}$（完全被访存掩盖）
  - $T_{\text{mem}} = \frac{66.06 \times 10^6}{3.35 \times 10^{12}} \approx \mathbf{19.72\;\mu\text{s}}$
  - **理想 Roofline 上限**：$35.06 / 19.72 = \mathbf{1.78\times}$。但在真实 GPU 上，`cuSPARSELt` 为 $M=1$ 补零对齐到 tile $M=8/16$ 并加载元数据后，实际加速常退化到 $1.1\times\text{–}1.3\times$ 甚至低于 $1.0\times$。
- **W4A16 + 2:4 稀疏**（融合反量化内核）：
  - $T_{\text{mem}} = \frac{22.02 \times 10^6}{3.35 \times 10^{12}} \approx \mathbf{6.57\;\mu\text{s}}$
  - **理想 Roofline 上限**：$35.06 / 6.57 = \mathbf{5.33\times}$（显著超越纯 W4A16 的 $4.0\times$ 天花板）。

---

**场景 2：长上下文 Prefill（$M = 2048$）**
- 等效 FLOPs：$F \approx 240.52\text{ GFLOPs}$。
- 激活 + 输出访存：$2M(K+N) = 4096 \times 18432 \approx 75.50\text{ MB}$。
- **FP16 稠密**：
  - 总访存：$117.44 + 75.50 = 192.94\text{ MB}$，$\text{AI}_{\text{dense}} = \frac{240.52\text{ G}}{192.94\text{ M}} \approx 1247\text{ FLOP/B} \gg 295$（纯 Compute-Bound）
  - $T_{\text{mem}} \approx 57.6\;\mu\text{s}$，$T_{\text{compute}} = \frac{240.52 \times 10^9}{989 \times 10^{12}} \approx \mathbf{243.2\;\mu\text{s}}$
- **FP16 2:4 稀疏**：
  - 总访存：$66.06 + 75.50 = 141.56\text{ MB}$，$\text{AI}_{\text{sp24}} \approx 1699\text{ FLOP/B} \gg 590$（依然纯 Compute-Bound！）
  - $T_{\text{mem}} \approx 42.3\;\mu\text{s}$，$T_{\text{compute}} = \frac{240.52 \times 10^9}{1979 \times 10^{12}} \approx \mathbf{121.5\;\mu\text{s}}$
  - **理想 Roofline 上限**：$243.2 / 121.5 = \mathbf{2.00\times}$（扣除元数据加载与调度后实测稳定在 $1.6\times\text{–}1.8\times$）。
{% enddetails %}

{% details 思考题 3：PyTorch `to_sparse_semi_structured` 与 2:4 稀疏训练的三大工程排障 %}
**题目**：
1. 某工程师对模型调用了 `apply_sparse(model)`（见 Slide 12）并在 Eager 模式下跑 Benchmark，发现单层 `nn.Linear` 在小形状下反而不如稠密快。从硬件左操作数约束出发，解释可能的原因并给出修复手段。
2. 为什么在调用 `to_sparse_semi_structured(W)` 前，如果直接对未剪枝的稠密张量调用会报错或得到错误数值？`WeightNormSparsifier` 中的 `sparsity_level=1.0, sparse_block_shape=(1,4), zeros_per_block=2` 三个参数分别代表什么含义？
3. 在 Slide 21–22 的 `_Sparsify24Func` 源码中，`forward` 已经保存了 `ctx.meta` 和 `ctx.meta_t`，为什么还要额外保存 `ctx.threads_masks` 传给 `backward`？

**完整解答**：

1. **Eager 模式下小形状变慢的原因与修复**：
   - 由于 Sparse Tensor Core 硬件只允许左操作数稀疏，`F.linear(x, W_sparse)` 必须通过恒等式 $X W^\top = (W X^\top)^\top$ 执行：先对激活 $X$ 转置、执行稀疏 GEMM，再对输出做转置。
   - 在 Eager 模式下，如果 `X` 或输出经过的下一个算子要求连续内存，PyTorch 会额外启动显存转置拷贝核函数；同时如果 `cuSPARSELt` 未经过算法搜索缓存或矩阵维度 $M, N, K$ 过小（无法填满 SM 与稀疏 Tile），就会导致负加速。
   - **修复手段**：(a) 用 `torch.compile(model)` 包裹前向计算，让 TorchInductor 将转置融合消除；(b) 确保在足够大的 Batch/Sequence 尺寸下做多轮 Warmup 后再使用 `torch.cuda.Event` 精准计时；(c) 对比 `cuSPARSELt` 与 `CUTLASS` 两种后端在目标形状上的实测表现。

2. **预剪枝必要性与 `WeightNormSparsifier` 参数语义**：
   - `to_sparse_semi_structured` 是**压缩格式转换函数而非剪枝算法**（在校验或压缩时假定每连续 4 个元素中已有至少 2 个严格为 0；若直接传入无零稠密张量，压缩会直接丢弃未置零的权重或触发格式校验异常）。
   - 参数解析：
     - `sparse_block_shape=(1, 4)`：将权重按 $1\times 4$ 的水平条带（沿列维即 $K$ 维连续 4 个元素）划分为微块；
     - `zeros_per_block=2`：每个 $1\times 4$ 微块内部置零 2 个绝对值最小的元素；
     - `sparsity_level=1.0`：表示模型中 **$100\%$ 的 $1\times 4$ 微块**都必须应用该 2:4 稀疏规则（注意：这对应整张张量 $50\%$ 的元素为零，而非 $100\%$ 为零！这是初学者最常误解的参数）。

3. **为什么需要额外保存 `ctx.threads_masks`**：
   - `ctx.meta` 与 `ctx.meta_t` 是为 `cuSPARSELt` / `CUTLASS` Tensor Core 专门做过硬件 **Swizzle 交织重排**的 2-bit 元数据，用于直接喂给 `mma.sp` 指令；它们并不直观对应逐线程的逻辑元素位置。
   - 在 `backward` 中，无论是 `GRADIENT_SP24`（将上游稠密梯度 `grad_out` 按前向完全相同的 2:4 位置重新打包为 `packed, packed_t`）还是 `GRADIENT_DENSE`（将上游梯度中前向被置零的位置清零，即 Straight-Through / Masked 反向传播），都需要由每个 CUDA 线程快速定位“当前处理的元素在前向是否存活”。直接保存按线程局部顺序组织好的紧凑位掩码 `ctx.threads_masks`，就能让 `SparsifyApply` / `SparsifyApplyDenseOutput` 内核在单次遍历中无 Swizzle 反解开销地完成梯度掩码过滤与打包。
{% enddetails %}
