本精学指南从**硬件微架构、矩阵数值分析与 Roofline 性能建模**三个维度，深度解剖 GPU MODE Lecture 30（Thien Tran / `gau-nernst`）的核心命题：**低比特量化训练（Quantized Training）**。你将系统掌握为何量化训练比量化推理难一个量级、前反向 3-GEMM 的转置轴缩放失配如何破坏 Tensor Core 累加管线、FP8 E4M3/E5M2 与延迟缩放（Delayed Scaling）/ 块级缩放（DeepSeek-V3 / Jetfire）的架构取舍、随机舍入的位级无偏数学，以及真实 GPU 上端到端加速比的定量账本。

---

## 一、学习地图：量化训练与量化推理的本质鸿沟

在推理（PTQ）阶段，网络仅执行单向的前向计算，权重是静态常数，激活分布可以通过校准集预先统计。而在训练阶段，计算图进入**前向 $\to$ 反向 $\to$ 优化器更新 $\to$ 分布式同步**的动态反馈闭环，引入了四重推理阶段不存在的系统级瓶颈：

| 对比维度 | 量化推理（PTQ / Inference） | 量化训练（Quantized Training） |
| :--- | :--- | :--- |
| **线性层 GEMM 次数与形态** | 每层仅 **1 次前向 GEMM**（$Y = X W^T$），权重静态固定 | 每层需 **3 次 GEMM**（前向 $Y$、输入梯度 $dX$、权重梯度 $dW$），同一张量 $X, W, dY$ 在不同 GEMM 中扮演转置/非转置双重角色 |
| **数值分布动态跨度** | 激活与权重分布相对平稳，可离线平滑（SmoothQuant / AWQ） | 反向梯度 $dY$ 跨越 $10^{-10} \sim 10^{4}$ 多个数量级，且随训练步数剧烈漂移；SwiGLU 等门控非线性层易产生剧烈通道级异常值（Outliers） |
| **微小累加与数值停滞** | 无参数更新过程 | 优化器步 $\Delta p = -\mathrm{lr} \cdot \mathrm{Optim}(\cdot)$ 比参数小 $10^3\text{–}10^5$ 倍，常规就近舍入（RNE）必然导致**权重更新下溢（Underflow）** |
| **显存与通信主要占比** | 权重与 KV Cache 占主导 | 常驻显存由 **Optimizer State（如 FP32 Adam 占 8 B/param）+ Master Weights（4 B/param）** 主导；分布式训练存在双向 All-Gather / Reduce-Scatter 通信 |

理解量化训练的正确架构视角是将全栈拆分为**三条正交的优化轴**：
1. **状态压缩轴（省显存、降 HBM 带宽）**：低比特优化器（8-bit / 4-bit Adam）与纯 BF16 权重 + 随机舍入（省去 FP32 主权重）。
2. **算力加速轴（冲 Tensor Core 峰值）**：INT8 / FP8 混合精度前反向 3-GEMM（利用 Hopper/Ada/Blackwell 上 $2\times \sim 4\times$ 的 Tensor Core 峰值吞吐）。
3. **数据流贯通轴（消除中间往返）**：低比特激活输出直连低比特 RMSNorm / GELU / SiLU（Jetfire）与低比特集合通信（BitNet 2-bit All-Gather / 低比特 All-Reduce）。

---

## 二、数值格式硬件解剖：FP8 E4M3 vs FP8 E5M2 vs BF16 vs INT8

低比特训练的第一道物理约束来自硬件数据类型的 **动态范围**（指数位宽）与 **相对精度**（尾数位宽）之间的零和博弈。请先通过下方交互式比特剖析组件对比 6 种主流 AI 浮点格式的位域布局与机器精度 $\epsilon$：

<div data-widget="gm-quant-bits"></div>

### 2.1 FP8 混合格式配方：为什么前向用 E4M3，反向梯度用 E5M2？

NVIDIA Hopper（H100）及后续架构在硬件 Tensor Core 中同时支持两种 8-bit 浮点标准（遵循 OFP8 规范）：

| 格式 | 位布局（S / E / M） | 指数偏置（Bias） | 最大正规数 | 最小正规数 / 最小次正规数 | 机器精度 $\epsilon = 2^{-M}$ | 典型训练角色 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **FP8 E4M3FN** | `1 / 4 / 3` | $7$ | $448$ | $2^{-6} \approx 1.56\times 10^{-2}$ / $2^{-9} \approx 1.95\times 10^{-3}$ | $0.125$（$12.5\%$） | 前向激活 $X$、权重 $W$ |
| **FP8 E5M2** | `1 / 5 / 2` | $15$ | $57{,}344$ | $2^{-14} \approx 6.10\times 10^{-5}$ / $2^{-16} \approx 1.53\times 10^{-5}$ | $0.25$（$25\%$） | 反向输出梯度 $dY$ |
| **INT8** | 补码整数 | — | $127$ | 最小步长 $1$ | 均匀步长（小值相对误差极大） | Row/Col-wise 或 Per-Block 训练 |
| **BF16** | `1 / 8 / 7` | $127$ | $3.39\times 10^{38}$ | $1.18\times 10^{-38}$ / $9.18\times 10^{-41}$ | $7.81\times 10^{-3}$ | 无需缩放的稳健训练基线 |

**关键硬件与数值分析**：

1. **为什么前向激活与权重首选 E4M3FN？**
   - 前向权重与经 LayerNorm/RMSNorm 归一化后的激活张量，其数值分布相对集中（大部分元素落在 $[-10, 10]$ 附近），动态范围需求较小，但对 **量化分辨率**（尾数精度）敏感。
   - E4M3FN（`FN` 表示 Finite + No-Inf，将原本用于 $\pm\infty$ 的指数全 1 编码复用为有效数值，使最大值从 $240$ 提升至 $448$）拥有 $3$ 位尾数，相对步长是 E5M2 的一半，量化信噪比（SQNR）高出约 $6\text{ dB}$。
2. **为什么反向梯度 $dY$ 在标准张量级 FP8 配方中必须使用 E5M2？**
   - 反向传播中，随着梯度经过多层残差与注意力回传，不同层、不同 Token 位置的梯度幅值极度不均匀：少量关键 Token 梯度可达 $10^{2}\text{–}10^{4}$，而大量长尾梯度低至 $10^{-10}\text{–}10^{-6}$。
   - 若直接用 E4M3FN（无缩放有效跨越仅 $448 / 2^{-9} \approx 2.3 \times 10^5$，约 $5.3$ 个数量级）进行张量级缩放，一旦某个大梯度占满 $448$，所有小于其 $10^{-5}$ 倍的长尾梯度将直接下溢归零，引发梯度消失。
   - E5M2 具备与 FP16 完全一致的 $5$ 位指数，单张量可无缩放覆盖 $57344 / 2^{-16} \approx 3.76 \times 10^9$（接近 $10$ 个数量级），叠加张量级缩放因子后，可稳定承载跨度高达 $10^{-10} \sim 10^{4}$ 的梯度谱！
3. **INT8 均匀网格 vs FP8 对数网格的异常值敏感度**：
   - INT8 在 $[-127, 127]$ 上是等距均匀网格：若某行/某张量中出现一个幅度为 $100\times$ 均值的异常值（例如 LLM 中 SwiGLU 门控输出 `SiLU(x W_gate) * (x W_up)` 在双线性相乘后极易产生平方级尖峰 Outlier），缩放因子被迫放大 $100\times$，导致其余 $99\%$ 正常元素全部被压缩到 $\{-1, 0, 1\}$ 三个整数格点上，精度瞬间崩塌。
   - 因此，**INT8 训练绝不能用 Tensor-wise scaling**，至少必须使用 **Row-wise / Column-wise** 或 **Per-Block** 缩放；而 FP8 借助浮点对数刻度，在小数值区间自动加密格点，对异常值具有天然的相对精度保护。

<div class="callout" markdown="1">
<strong>工程铁律 1 · 格式与分布对齐原则</strong><br>
选择低比特数据格式的核心判据是<strong>张量峰均比（Crest Factor）与动态跨度</strong>：前向 $X, W$ 重尾数精度（选 FP8 E4M3 或细粒度 INT8），反向 $dY$ 重指数跨度（张量级选 FP8 E5M2，细粒度块级可统一用 E4M3）。遇到 SwiGLU 门控层等强异常值算子时，必须配合细粒度（行级/块级）缩放或在线平滑（Smooth-SwiGLU）隔离尖峰污染。
</div>

---

## 三、反向传播 3-GEMM 与缩放轴对齐：硬件内循环的数学约束

理解量化训练最核心的硬件瓶颈，必须把标准线性层 $Y = X W^T$ 的前反向全部三组 GEMM 展开到 **内存布局与累加归约轴**（Reduction Axis）层面。

### 3.1 线性层三组 GEMM 的矩阵形状与归约轴推导

设输入激活 $X \in \mathbb{R}^{M \times K}$（$M = B \cdot S$ 为总 Token 数，$K = d_{\text{in}}$），权重矩阵 $W \in \mathbb{R}^{N \times K}$（$N = d_{\text{out}}$），输出激活 $Y \in \mathbb{R}^{M \times N}$，反向传入梯度 $G_Y = \frac{\partial \mathcal{L}}{\partial Y} \in \mathbb{R}^{M \times N}$。三组矩阵乘法的形状与内维归约轴如下：

$$\begin{aligned}
\text{(1) Forward:} \quad & Y_{(M, N)} = X_{(M, K)} \cdot W^T_{(K, N)} && \text{归约维 } = K \\
\text{(2) Backward (dX):} \quad & G_{X(M, K)} = G_{Y(M, N)} \cdot W_{(N, K)} && \text{归约维 } = N \\
\text{(3) Backward (dW):} \quad & G_{W(N, K)} = G^T_{Y(N, M)} \cdot X_{(M, K)} && \text{归约维 } = M
\end{aligned}$$

### 3.2 为什么 Epilogue 缩放要求“左矩阵按行、右矩阵按列”？

考察任意一次矩阵乘 $C_{(P, Q)} = A_{(P, R)} \cdot B_{(R, Q)}$（其中 $R$ 为归约内维）。Tensor Core 的微架构流水线（如 Ampere `mma.sync` 或 Hopper `wgmma.mma_async`）在执行低比特矩阵乘时，要求整个内维 $R$ 的循环完全在低比特操作数上全速执行，直接累加到片上 FP32/INT32 累加寄存器中，仅在所有 $R$ 维迭代结束后的 **Epilogue（尾声阶段）** 做一次缩放写回。

设低比特近似为 $A_{i,r} \approx s_A \cdot \hat{A}_{i,r}$、$B_{r,j} \approx s_B \cdot \hat{B}_{r,j}$：

- **情况 A（合法且零内循环开销）**：$A$ 沿归约轴 $R$ 共享同一缩放因子（即 **Row-wise scaling**，$s_A \in \mathbb{R}^{P}$ 仅依赖行号 $i$），$B$ 沿归约轴 $R$ 共享同一缩放因子（即 **Column-wise scaling**，$s_B \in \mathbb{R}^{Q}$ 仅依赖列号 $j$）。此时缩放因子与求和变量 $r$ 无关，可直接提出求和号：
  $$C_{i,j} = \sum_{r=1}^{R} \big(s_{A,i}\hat{A}_{i,r}\big)\big(s_{B,j}\hat{B}_{r,j}\big) = \underbrace{\big(s_{A,i}\cdot s_{B,j}\big)}_{\text{Epilogue 标量外积}} \cdot \underbrace{\sum_{r=1}^{R} \hat{A}_{i,r}\hat{B}_{r,j}}_{\text{纯低比特 Tensor Core K-loop}}$$
  内循环吞吐完全维持 $100\%$ Tensor Core 峰值！
- **情况 B（非法 / 破坏内循环）**：若 $A$ 按列缩放（$s_{A,r}$ 依赖归约索引 $r$）或 $B$ 按行缩放（$s_{B,r}$ 依赖归约索引 $r$），则：
  $$C_{i,j} = \sum_{r=1}^{R} s_{A,r} s_{B,r} \cdot \hat{A}_{i,r}\hat{B}_{r,j}$$
  缩放因子被锁死在求和号内部，无法留到 Epilogue 处理！若强行在硬件中执行，必须退化为每一步逐元素反量化，彻底丧失低比特 Tensor Core 优势（或改用后文所述的 Per-Block 分块周期性 FP32 提升累加）。

### 3.3 Forward / Backward 3-GEMM 量化数据流与缩放轴冲突全景图

下方的硬件级数据流图清晰展示了 $X, W, G_Y$ 三个核心张量在三组 GEMM 中**为什么前向与反向的缩放轴必然发生正交冲突**：

```text
====================================================================================================
                  LINEAR LAYER 3-GEMM QUANTIZED DATAFLOW & SCALE-AXIS ALIGNMENT
====================================================================================================

[1] FORWARD:  Y(M, N)  =  X(M, K)  @  W^T(K, N)      [归约内维 = K]
    ┌──────────────────────┐        ┌──────────────────────┐
    │      X  (M x K)      │        │     W^T  (K x N)     │
    │ ──> 行内沿 K 归约     │   @    │  │ 列内沿 K 归约     │  ===>  Epilogue: out[i,j] *= sX[i] * sW[j]
    │ [sX: (M, 1) Rowwise] │        │  ▼ [sW: (1, N) Col]  │        (注意: W^T 按列缩放 == W 按行缩放!)
    └──────────────────────┘        └──────────────────────┘
              │                                │
              │ 反向复用于 dW                   │ 反向复用于 dX (不再转置!)
              ▼                                ▼

[2] BACKWARD dX:  Gx(M, K)  =  Gy(M, N)  @  W(N, K)  [归约内维 = N]
    ┌──────────────────────┐        ┌──────────────────────┐
    │     Gy  (M x N)      │        │      W  (N x K)      │
    │ ──> 行内沿 N 归约     │   @    │  ✗ 前向缓存的 sW(N,1)│  ===>  [轴向失配!]
    │ [sGy: (M,1) Rowwise] │        │    落在归约轴 N 上!   │        必须沿 N 轴重新按列量化 W (得到 sW_col: 1xK)
    └──────────────────────┘        └──────────────────────┘        或采用 Tensor-wise / Block-wise (128x128)!

[3] BACKWARD dW:  Gw(N, K)  =  Gy^T(N, M)  @  X(M, K) [归约内维 = M]
    ┌──────────────────────┐        ┌──────────────────────┐
    │    Gy^T  (N x M)     │        │      X  (M x K)      │
    │ ✗ dX缓存的 sGy(M,1)  │   @    │  ✗ 前向缓存的 sX(M,1)│  ===>  [双向轴向失配!]
    │   转置后落在归约轴 M! │        │    落在归约轴 M 上!   │        必须沿 M 轴分别重新量化 Gy^T 与 X (加显式转置)
    └──────────────────────┘        └──────────────────────┘        (SwitchBack 妥协: dW 用 FP16/BF16, 仅前向与 dX 用 INT8!)
====================================================================================================
```

这张图直接解释了业界三大著名架构的工程取舍：
- **Slide 23 的核心困境**：如果权重只保存一份按行量化的 INT8 张量（INT8 weight-only），前向 $X W^T$ 完美匹配，但反向 $G_Y W$ 时它的缩放轴落在了归约维 $N$ 上，无法直接送入无内循环改动的 INT8 GEMM！
- **SwitchBack（Wortsman et al.）的务实妥协**：前向 $Y = X W^T$ 与反向 $G_X = G_Y W$ 使用行/列级 INT8 GEMM，而将双向都存在转置失配且对精度更敏感的权重梯度 $G_W = G_Y^T X$ 保留在 BF16/FP16 执行（理论最高省去 $2/3$ 矩阵乘的计算成本）。
- **TorchAO `int8_mixed_precision.py` 的全动态策略**：保留 FP32 主权重，在每次 GEMM 前都针对当前需要的归约轴在线转置并重新按行/按列动态量化（避免精度损失，但付出额外的量化+转置访存代价）。

---

## 四、缩放策略全景演进：Delayed vs Dynamic Rowwise vs Blockwise（DeepSeek-V3 / Jetfire）

为了在 **数值精度**（抗异常值、抗转置失配）与 **硬件访存效率**（最小化 HBM 扫描与转置）之间找到最优平衡点，量化训练的缩放范式经历了三代演进：

### 4.1 第一代：张量级延迟缩放（Delayed Scaling — NVIDIA TransformerEngine）

在朴素的实时动态缩放（Just-in-Time / Current Scaling）中，量化一个 FP32/BF16 张量需要**两次遍历 HBM**：
1. Pass 1：全局扫描整个张量计算 `amax = max(|T|)`；
2. Pass 2：再次从 HBM 读取整个张量，执行 `T_fp8 = cast(T * scale)` 并写回 HBM。

**Delayed Scaling 的硬件巧思**：利用训练相邻迭代步之间激活/权重/梯度尺度变化缓慢的平滑假设，维护一个长度为 $H$（如 $H = 16 \sim 1024$）的历史窗口 `amax_history`：
- **第 $t$ 步的缩放因子**直接由历史记录提前算好：$s_t = \frac{\mathrm{FP8\_MAX}}{\max(\mathrm{amax\_history}[t-H : t-1]) \cdot 2^{\text{margin}}}$；
- **单次 HBM 融合 Pass**：在将当前张量转型为 FP8 的同一个 Kernel 中，每个线程块一边执行 `T_fp8 = cast(T * s_t)`，一边在片上寄存器中顺带归约当前步的 `amax_t` 并原子更新（`atomicMax`）到全局历史缓冲区供第 $t+1$ 步使用！
- **同时融合转置**：TransformerEngine 在同一个 Kernel 里可以顺带写出一份 FP8 转置副本 `T_fp8_T`，免去后续独立转置开销。

**局限**：Delayed Scaling 对突发性尖峰（如 Loss Spike 或 SwiGLU 门控激活突变）反应滞后 1 步，可能导致当前步出现严重截断饱和（Clipping）；且张量级单标量缩放对大模型的通道异常值容忍度有限。

### 4.2 第二代：实时动态按行/按列缩放（Dynamic Rowwise / Axiswise — TorchAO Float8Linear / INT8 Mixed Precision）

以 **TorchAO `Float8Linear`**（rowwise recipe）与本讲 Slide 22 的 **Triton INT8 混合精度训练** 为代表：
- 放弃历史延迟估计，直接在当前步按行（每 Token 维度 $K$）或按列在线计算精确的 `amax`。
- **硬件实现优势**：由于按行规约（每行 $K = 4096$ 或 $8192$ 个元素）完全可以容纳在单个 Warp 或 CTA 的 Shared Memory/寄存器中，通过 `torch.compile()` 生成的融合 Triton Kernel 可以**单次 HBM 读取**就地完成行内 `amax` 规约 + 缩放 + 量化写回，甚至能直接与前置的 `RMSNorm` / `LayerNorm` / `SwiGLU` 融合，彻底消灭一次 HBM 往返！
- **代价**：针对 $dW = G_Y^T X$ 等需要沿非连续轴（$M$ 维）量化的情形，仍需专门的列归约与转置内核。

### 4.3 第三代：细粒度块级/瓦片级缩放（Per-Block / Tile-wise Scaling — Jetfire & DeepSeek-V3）

为了同时解决 **异常值污染**、**转置轴失配** 以及 **FP8/INT8 长 K 维累加精度退化**，2024 年底兴起的 **Jetfire（INT8 $B \times B$ 分块，Slide 25）** 与 **DeepSeek-V3（FP8 细粒度分块）** 给出了终极硬件方案：

- **DeepSeek-V3 FP8 配方**：
  - 激活张量采用 **$1 \times 128$ 分组缩放（Per-Token-Group，每 128 个通道独立一个 FP32 缩放因子）**；
  - 权重张量采用 **$128 \times 128$ 二维块级缩放（Per-Block）**。
- **为什么 $128 \times 128$ 彻底终结了转置轴失配？**
  - 一个 $128 \times 128$ 的正方形分块，无论在 $Y = X W^T$ 还是在反向 $dX = G_Y W$ 中转置，**转置后依然是同一个 $128 \times 128$ 块**，每个块共享同一个标量缩放因子，无需反量化重新按另一轴量化！
- **内循环微架构改造（WGMMA + CUDA Core FP32 周期提升）**：
  - 归约维 $K$ 被切分为步长 $K_B = 128$ 的段。在 Hopper H800/H100 上，每执行完 $N_C = 4$ 次 WGMMA（覆盖 $K_B = 128$ 的低比特累加）后，将 Tensor Core 内部低精度尾数累加器（注：Hopper FP8 WGMMA 硬件内部累加器有效尾数仅约 14 bit！）的结果立即移交至 **CUDA Core FP32 寄存器**，乘以当前块的缩放因子乘积 $(s_{A, \text{blk}} \cdot s_{B, \text{blk}})$ 并累加至真正的高精度 FP32 累加器中。
  - 这不仅把异常值影响严格锁死在 128 个元素内，还顺带修复了 Hopper FP8 Tensor Core 内部累加截断误差，使前向与反向竟然可以**统一使用高精度 FP8 E4M3** 而无需退化到 E5M2！

| 缩放范式 | 缩放粒度 | 额外 HBM Pass | 转置轴兼容性 | 异常值（SwiGLU）抗性 | 是否需改动 GEMM 内循环 | 代表框架/论文 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Delayed Tensor-wise** | 整个张量 1 个标量 | 0（历史 `amax` 融合） | 完美（标量转置不变） | 弱（易受尖峰滞后饱和） | 否（Epilogue 标量乘） | NVIDIA TransformerEngine |
| **Dynamic Row/Col-wise** | 行 $M$ / 列 $N$ 向量 | 低（可与前置算子融合） | 差（反向需重转置重定量化） | 强（隔离行/列异常值） | 否（Epilogue 向量外积） | TorchAO `Float8Linear` / SwitchBack / Lecture 30 INT8 |
| **Per-Block / Tile-wise** | $1\times 128$ / $128\times 128$ / $B\times B$ | 极低（片上块归约） | 极佳（方阵块转置不变） | 极强（128 元素局部隔离） | **是**（每 $K_B$ 步 FP32 提升） | DeepSeek-V3 FP8 / Jetfire INT8 |

---

## 五、随机舍入（SR）与低比特优化器算子融合深度解剖

### 5.1 从 IEEE-754 位级彻底剖析 BF16 的 `256.0` 锁定陷阱

在配套 Notebook 实验 7 中，`x = torch.tensor(200, dtype=torch.bfloat16)` 连续 100 次加 `1`，理论应得 `300`，实际却永久卡死在 `256.0`。让我们从 IEEE-754 浮点二进制定义给出严格推导：

BF16 具有 $1$ 位符号位、$8$ 位指数位（偏置 $127$）和 $7$ 位显式尾数位，其正规数表示为：

$$v = (-1)^S \cdot 2^{E - 127} \cdot \left(1 + \sum_{k=1}^{7} b_k 2^{-k}\right)$$

在当前指数阶 $2^e$（其中 $e = E - 127$）上，相邻两个可表示数的最小间隔（Unit in the Last Place, $\mathrm{ULP}$）为：

$$\mathrm{ULP}(2^e) = 2^{e - 7}$$

- 当 $x \in [128, 256)$ 时，$e = 7$，故 $\mathrm{ULP} = 2^{7-7} = 1$。因此 $200, 201, \dots, 255, 256$ 全都是精确可表示的 BF16 网格点。
- 一旦 $x$ 跨入 $256 = 2^8$，$e$ 跳变至 $8$，间距骤增至 $\mathrm{ULP} = 2^{8-7} = 2$！此时区间 $[256, 260]$ 内仅存在 $256$（尾数最低位 `LSB = 0`，偶数）与 $258$（`LSB = 1`，奇数）两个点。
- 下一步计算 $256 + 1 = 257$，它恰好位于 $256$ 与 $258$ 的正中点（距离两端均为 $0.5\text{ ULP}$）。IEEE-754 默认的 **向偶数舍入（Round-to-Nearest-Even, RNE）** 强制选择 `LSB = 0` 的偶数网格点——即 **永远舍入回 `256.0`**！

推广到任意大模型训练权重更新：设某权重 $|w| \approx 1.0$（BF16 下 $e = 0, \mathrm{ULP} = 2^{-7} \approx 7.81 \times 10^{-3}$，半步长 $0.5\text{ ULP} \approx 3.9 \times 10^{-3}$）。在 LLM 训练后期，学习率 $\mathrm{lr} \approx 10^{-5} \sim 10^{-4}$，Adam 更新步长 $|\Delta w| \approx \mathrm{lr} \approx 10^{-4} \ll 3.9 \times 10^{-3}$。若无 FP32 主权重且使用 RNE，**$100\%$ 的参数更新被彻底吞噬**，直接复现讲义 Slide 17 中 `grad_norm` 停滞在 $0.30$ 的灾难现象！

### 5.2 位级无分支 BF16 随机舍入与负数陷阱

Notebook 实验 8 使用了 `torch.where` 实现 BF16 随机舍入：

```python
x_i32 = x.view(torch.int32)
x_floor = x_i32 & 0xFFFF0000
rand = torch.empty(x.shape, dtype=torch.int32).random_() & 0xFFFF
out = torch.where(rand < (x_i32 & 0xFFFF), x_floor + 0x10000, x_floor)
```

在生产级 CUDA / Triton 内核（如 Karpathy `llm.c` 的 `adamw.cuh`）中，可以将条件分支彻底消除为一条**纯整数加法 + 按位与**的无分支指令：

$$\text{out\_i32} = \big(\text{x\_i32} + (\text{rand} \ \& \ \text{0xFFFF})\big) \ \& \ \text{0xFFFF0000}$$

**数学等价性证明**：
设 `x_i32` 的低 16 位无符号整数为 $L = \text{x\_i32} \ \& \ \text{0xFFFF} \in [0, 2^{16}-1]$，随机数 $R \in [0, 2^{16}-1]$ 均匀分布。考虑无符号加法 $L + R$ 向第 16 位（即 `0x10000` 位，BF16 的最低有效尾数位）产生进位的条件：

$$L + R \ge 2^{16} \iff R \ge 2^{16} - L$$

在 $[0, 2^{16}-1]$ 中满足 $R \ge 2^{16} - L$ 的整数恰好有 $L$ 个，因此产生进位的精确概率为：

$$P(\text{carry} = 1) = \frac{L}{2^{16}}$$

这与原始浮点值超出截断值的小数占比 $\frac{x - x_{\text{trunc}}}{\mathrm{ULP}}$ 完全相等！不仅如此，当高 7 位尾数全部为 1（`0x7F`）且发生进位时，整数加法 `x_i32 + 0x10000` 会**自动向指数位进 1 并把尾数清零**，无缝完成浮点阶码跨越（例如从 $1.9999\dots$ 进位到 $2.0$）！

> **硬件工程注意（符号-幅值编码）**：IEEE-754 浮点采用**符号-幅值（Sign-Magnitude）**而非二进制补码表示负数。对于负数 $x < 0$，`x_i32` 的高 1 位是符号位 `1`，低 31 位是绝对值 $|x|$ 的递增编码；因此 `x_i32 + R` 对负数执行的是**沿远离零（Away from Zero）方向的绝对值进位**——即 $|x|$ 以概率 $L/2^{16}$ 向上进位至 $|x_{\text{trunc}}| + \mathrm{ULP}$，乘上负号后等价于以概率 $L/2^{16}$ 向下舍入至 $x_{\text{trunc}} - \mathrm{ULP}$，期望依然严格满足 $\mathbb{E}[\mathrm{SR}(x)] = x$！唯一需防护的边界是 $x$ 为 `Inf` 或 `NaN` 时，低 16 位加随机数不能误改 NaN 载荷，需在极端安全内核中做 `isfinite` 掩码保护。

### 5.3 低比特优化器的片上算子融合带宽账本

结合 Slides 8–11，分析 8B 模型执行一次 AdamW 更新步的 HBM 访存字节数（设参数为 BF16 权重 + FP32 主权重，或直接对比优化器状态部分）：

- **标准 FP32 AdamW（仅统计状态 $m, v$ 的读+写）**：
  每参数需读 FP32 $m$ ($4\text{ B}$)、FP32 $v$ ($4\text{ B}$)，写回 FP32 $m$ ($4\text{ B}$)、FP32 $v$ ($4\text{ B}$)，合计 **$16\text{ B/param}$**。对 8B 模型即 $128\text{ GB}$ HBM 流量。
- **未融合的 8-bit AdamW（反面教材，在 HBM 中物化 FP32 反量化张量）**：
  Kernel 1 (`DQ`): 读 8-bit $m,v$ ($2\text{ B}$) + 写 FP32 $m,v$ ($8\text{ B}$) = $10\text{ B}$；
  Kernel 2 (`Adam`): 读 FP32 $m,v$ ($8\text{ B}$) + 写 FP32 $m,v$ ($8\text{ B}$) = $16\text{ B}$；
  Kernel 3 (`Q`): 读 FP32 $m,v$ ($8\text{ B}$) + 写 8-bit $m,v$ ($2\text{ B}$) = $10\text{ B}$；
  总流量飙升至 **$36\text{ B/param}$**（比标准 FP32 还慢 $2.25\times$，且峰值显存丝毫未减！）。
- **片上融合 8-bit Block-wise AdamW（Block size = 256，Slide 11 正解）**：
  单个 Thread Block 直接将 256 个 8-bit 状态与 1 个 FP32 block scale 读入寄存器/SRAM，反量化、更新、块内规约计算新 scale、重新量化后直接写回 8-bit 状态与新 scale。总状态 HBM 流量降至：
  $$2 \times \left(1 + \frac{4}{256}\right) \times 2 \approx \mathbf{4.06\text{ B/param}}$$
  相比 FP32 AdamW 的 $16\text{ B/param}$，**同时实现近 $4\times$ 显存节省与近 $4\times$ 优化器更新带宽提速**！

<div class="callout" markdown="1">
<strong>工程铁律 2 · 算子融合决定低比特优化器的成败</strong><br>
优化器更新是极度 <strong>Memory-bound</strong>（算术强度 $\text{AI} < 1\text{ FLOP/Byte}$）的逐元素操作。任何未将 <code>DQ → Update → Q</code> 融合在片上 SRAM/寄存器中的低比特实现，都会因为 HBM 往返流量暴增而同时输掉显存和速度；而块级量化（Block Size $256 \sim 2048$）正是打破全局同步依赖、实现单 Pass 片上融合的充要条件。
</div>

---

## 六、端到端加速比定量 Roofline 账本：为何 $2\times$ 峰值算力 $\neq 2\times$ 训练提速？

从 Slide 19 的硬件规格表可知，在 H100 SXM5 上，FP8 / INT8 Tensor Core 峰值为 **$1978.9\text{ TFLOPS}$**，正好是 BF16（**$989.4\text{ TFLOPS}$**）的 **$2.0\times$**，HBM3 带宽为 **$3.35\text{ TB/s}$**。但在真实训练中，为何小矩阵开启量化甚至比 BF16 更慢，大矩阵也通常只有 $1.3\times \sim 1.6\times$ 的线性层加速？我们建立定量时间模型逐项核算。

### 6.1 单个线性层前反向 3-GEMM 的时间拆解

考虑单次前反向线性层（形状 $M, K, N$，总浮点计算量 $3 \times 2 M N K = 6 M N K\text{ FLOPs}$）：

1. **BF16 基线时间（假设在大矩阵下接近 Compute-bound，有效算力利用率 $\eta_{\text{bf16}} \approx 0.75$）**：
   $$T_{\text{BF16}} \approx \frac{6 M N K}{\eta_{\text{bf16}} \cdot P_{\text{BF16}}}$$
2. **低比特量化线性层时间（以动态量化 + 显式转置为例）**：
   $$T_{\text{Quant}} = \underbrace{\frac{6 M N K}{\eta_{\text{q}} \cdot P_{\text{FP8/INT8}}}}_{T_{\text{TC-compute}}} + \underbrace{T_{\text{quant+amax}} + T_{\text{transpose}}}_{T_{\text{overhead (Memory-bound)}}} + T_{\text{launch}}$$

精确核算非融合动态量化中 **Memory-bound 开销的 HBM 读写字节数**（设输入 $X, W, G_Y$ 均为 BF16，每元素 2 B；量化后为 1 B）：
- **前向**：量化 $X_{(M,K)}$（读 2B + 写 1B = $3MK$）、量化 $W_{(N,K)}$（$3NK$）；
- **反向 $dX$**：量化 $G_{Y(M,N)}$（$3MN$）、转置并按新轴量化 $W_{(N,K)}$（$3NK$）；
- **反向 $dW$**：转置并量化 $G_{Y(M,N)}$（$3MN$）、转置并量化 $X_{(M,K)}$（$3MK$）。

总额外访存字节数约为：

$$B_{\text{overhead}} \approx 6(MK + NK + MN)\text{ Bytes}$$

> 注：若未将 `amax` 与量化融合（2-pass JIT），则每个张量多读一次 2 B，总额外字节数进一步膨胀至 $10(MK + NK + MN)\text{ Bytes}$！而采用 Delayed Scaling（并融合写出转置副本）或与前置 LayerNorm/SwiGLU 融合时，可将其压缩至约 $2\text{–}3(MK + NK + MN)\text{ Bytes}$。

### 6.2 定量对比：小矩阵 vs 大矩阵的盈亏平衡点（H100 SXM5）

取 H100 实测有效参数：BF16 有效算力 $750\text{ TFLOPS}$，FP8 有效算力 $1400\text{ TFLOPS}$（受限于指令发射/缩放/累加流水线，FP8 GEMM 自身实际约为 BF16 的 $1.85\times$），有效 HBM 带宽 $2.6\text{ TB/s}$。令 $M = N = K = D$，对比不同矩阵尺度 $D$：

- 计算时间：$T_{\text{BF16}} = \frac{6 D^3}{750 \times 10^{12}}$，$T_{\text{FP8-TC}} = \frac{6 D^3}{1400 \times 10^{12}}$
- 额外量化+转置时间（1-pass 融合动态量化）：$T_{\text{ovh}} = \frac{18 D^2}{2.6 \times 10^{12}}$

代入具体矩阵边长 $D$ 核算：

| 矩阵尺寸 $D$（$M=N=K$） | BF16 3-GEMM 时间 | FP8 纯计算时间 | 动态量化+转置开销 $T_{\text{ovh}}$ | FP8 总时间 | **线性层实际加速比** | 瓶颈诊断 |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **$512$** | $1.07\ \mu\text{s}$* | $0.58\ \mu\text{s}$* | $1.81\ \mu\text{s}$ (+ Kernel Launch) | $> 2.4\ \mu\text{s}$ | **$0.45\times$（倒退！）** | 严重受限于量化访存与发射开销 |
| **$1024$** | $8.59\ \mu\text{s}$ | $4.60\ \mu\text{s}$ | $7.26\ \mu\text{s}$ | $11.86\ \mu\text{s}$ | **$0.72\times$（仍慢于 BF16！）** | $T_{\text{ovh}}$ 吞噬全部算力红利 |
| **$2048$** | $68.7\ \mu\text{s}$ | $36.8\ \mu\text{s}$ | $29.0\ \mu\text{s}$ | $65.8\ \mu\text{s}$ | **$1.04\times$（盈亏临界）** | 刚好打平，开始进入收益区 |
| **$4096$** | $549.8\ \mu\text{s}$ | $294.5\ \mu\text{s}$ | $116.1\ \mu\text{s}$ | $410.6\ \mu\text{s}$ | **$1.34\times$** | 算术强度主导，收益显著 |
| **$8192$** | $4398\ \mu\text{s}$ | $2356\ \mu\text{s}$ | $464.5\ \mu\text{s}$ | $2821\ \mu\text{s}$ | **$1.56\times$** | 逼近 FP8 硬件有效极限 |

> *注：$D=512$ 时 BF16 与 FP8 自身均受限于访存和延迟，真实耗时由 HBM 与 Launch 决定，此处为 Roofline 计算下界。

**盈亏平衡矩阵边长解析式**：令 $T_{\text{FP8-TC}} + T_{\text{ovh}} < T_{\text{BF16}}$，解得：

$$D > \frac{18 / \mathrm{BW}_{\text{eff}}}{6 \left(\frac{1}{P_{\text{BF16,eff}}} - \frac{1}{P_{\text{FP8,eff}}}\right)} \approx \frac{6.92 \times 10^{-12}}{6 \times (1.333 - 0.714) \times 10^{-15}} \approx \mathbf{1864}$$

这就是为什么在 TorchAO `Float8Linear` 官方基准测试中，只有当模型隐藏维与 Batch Token 数足够大（如 Llama 3 8B/70B，$M, K, N \ge 4096$）时，FP8 混合精度训练才展现出清晰的吞吐优势；再叠加 Amdahl 定律——Transformer 训练中非 GEMM 算子（FlashAttention、RMSNorm、RoPE、CrossEntropy、梯度同步通信）仍占据约 $35\% \sim 45\%$ 的端到端耗时，因此 **线性层 $1.4\times \sim 1.6\times$ 的提速最终转化为端到端模型 $1.2\times \sim 1.4\times$ 的真实训练吞吐增益**。

---

## 七、深度推导与自测思考题

{% details 思考题 1：3-GEMM 转置轴与缩放融合的严格验证 %}
**题目**：设线性层前向为 $Y = X W^T$，其中输入 $X \in \mathbb{R}^{4096 \times 8192}$、权重 $W \in \mathbb{R}^{8192 \times 8192}$。假设为了节省显存，我们在前向将 $X$ 按行（沿 $8192$ 维）量化为 INT8（缩放向量 $s_X \in \mathbb{R}^{4096}$），并将权重 $W$ 按行（沿 $8192$ 维）量化为 INT8（缩放向量 $s_W \in \mathbb{R}^{8192}$）。

1. 分别写出前向 $Y = X W^T$、反向 $G_X = G_Y W$、反向 $G_W = G_Y^T X$ 的逐元素缩放求和公式，严格判断哪些 GEMM 可以**直接复用已有 INT8 张量**而不修改 Tensor Core 内循环，哪些不能。
2. 若改为 DeepSeek-V3 风格的二维块级量化（$W$ 按 $128 \times 128$ 分块缩放），如何同时解决 $Y$ 与 $G_X$ 的转置轴失配？请写出其分块内循环的求和公式。

---

**完整解答**：

**1. 逐项验证三组 GEMM**：
记 $X_{i,k} = s_{X,i}\hat{X}_{i,k}$，$W_{j,k} = s_{W,j}\hat{W}_{j,k}$（其中 $i \in [0, 4096)$，$j \in [0, 8192)$，$k \in [0, 8192)$）。

- **前向 $Y = X W^T$**：
  $$Y_{i,j} = \sum_{k=0}^{8191} X_{i,k} W_{j,k} = \sum_{k=0}^{8191} (s_{X,i}\hat{X}_{i,k})(s_{W,j}\hat{W}_{j,k}) = (s_{X,i} s_{W,j}) \sum_{k=0}^{8191} \hat{X}_{i,k} \hat{W}_{j,k}$$
  $s_{X,i}$ 与 $s_{W,j}$ 均不依赖归约索引 $k$，**可直接提出求和号并在 Epilogue 中相乘，合法！**

- **反向 $G_X = G_Y W$**（设 $G_Y$ 动态按行量化为 $G_{Y, i,j} = s_{G_Y, i}\hat{G}_{Y, i,j}$）：
  $$G_{X, i,k} = \sum_{j=0}^{8191} G_{Y, i,j} W_{j,k} = s_{G_Y, i} \sum_{j=0}^{8191} \mathbf{s_{W,j}} \cdot \hat{G}_{Y, i,j} \hat{W}_{j,k}$$
  权重缩放因子 $s_{W,j}$ 依赖于归约索引 $j$，**无法提出求和号！** 不能直接复用按行量化的 $W$，必须沿列（轴 $j$）重新量化 $W$ 得到 $s'_{W,k}$。

- **反向 $G_W = G_Y^T X$**（设 $G_Y^T$ 动态按行量化为 $G_{Y, i,j} = s'_{G_Y, j}\hat{G}'_{Y, j,i}$）：
  $$G_{W, j,k} = \sum_{i=0}^{4095} G_{Y, i,j} X_{i,k} = s'_{G_Y, j} \sum_{i=0}^{4095} \mathbf{s_{X,i}} \cdot \hat{G}'_{Y, j,i} \hat{X}_{i,k}$$
  激活缩放因子 $s_{X,i}$ 依赖于归约索引 $i$，**无法提出求和号！** 必须沿 $i$ 轴对 $X$ 重新按列量化（且 $G_Y$ 也不能复用 $G_X$ 步骤里的按行量化结果，需沿 $i$ 轴重新量化 $G_Y^T$）。

**2. $128 \times 128$ 二维块级量化如何终结轴失配**：
将权重 $W$ 划分为 $64 \times 64$ 个大小为 $128 \times 128$ 的块，块 $(b_j, b_k)$ 共享标量缩放因子 $S_{W}[b_j, b_k]$，其中 $b_j = \lfloor j / 128 \rfloor, b_k = \lfloor k / 128 \rfloor$。同时将 $G_Y$ 按 $1 \times 128$ 分组量化，缩放因子为 $S_{G_Y}[i, b_j]$。

在反向 $G_X = G_Y W$ 中，将归约维 $j \in [0, 8192)$ 拆为 $64$ 个长度为 $128$ 的块内循环：

$$G_{X, i,k} = \sum_{b_j = 0}^{63} \Big(S_{G_Y}[i, b_j] \cdot S_{W}[b_j, b_k]\Big) \underbrace{\sum_{r=0}^{127} \hat{G}_{Y, i, 128 b_j + r} \cdot \hat{W}_{128 b_j + r, k}}_{\text{单个 128-K Tile 的低比特 Tensor Core 累加}}$$

可见：在前向与反向中，**同一份块级量化权重 $\hat{W}$ 与块级缩放矩阵 $S_W$ 可完全零重新量化直接复用**，只需在内循环每完成 $K_B = 128$ 的 MMA Tile 后，于 CUDA Core 寄存器层将 Tile 累加值乘以标量 $S_{G_Y}[i, b_j] \cdot S_W[b_j, b_k]$ 并累加到 FP32 主累加器即可！
{% enddetails %}

{% details 思考题 2：BF16 随机舍入的期望收敛速度、方差与负数位运算验证 %}
**题目**：在纯 BF16 权重训练（无 FP32 主权重）中，设某权重当前值 $w_0 = 1.0$，后续每步梯度恒为 $g = 1.0$，学习率 $\eta = 10^{-4}$（不考虑动量，纯 SGD：$w_{t+1} = \mathrm{SR}_{\text{BF16}}(w_t - \eta g)$）。

1. 若使用常规 RNE 舍入，经过 $1000$ 步后权重是多少？
2. 若使用 BF16 随机舍入，计算第 1 步发生实际权重跳变的概率 $p$、期望需要多少步才能跳变到下一个可表示 BF16 网格点，以及 $1000$ 步后的权重期望值与标准差。
3. 验证无分支公式 `out = (x_i32 + (rand & 0xFFFF)) & 0xFFFF0000` 在 $x = -1.00390625$（精确等于 $-(1 + 2^{-8})$）时的二进制位变化，确认它是否依然满足 $\mathbb{E}[\mathrm{SR}(x)] = x$。

---

**完整解答**：

**1. 常规 RNE 结果**：
当 $w_0 = 1.0 = 2^0$ 时，向下跨入区间 $[0.5, 1.0)$ 的指数为 $e = -1$，故向下相邻网格间距为：
$$\mathrm{ULP}_- = 2^{-1 - 7} = 2^{-8} = 0.00390625$$
下一个更小的 BF16 数值是 $1 - 2^{-8} = 0.99609375$，中点为 $1 - 2^{-9} \approx 0.998047$。
单步更新后 $w_0 - \eta g = 1.0 - 0.0001 = 0.9999 > 0.998047$，远未越过中点。常规 RNE 每一步都将其舍入回 $1.0$，因此 **1000 步后权重依然死锁在 `1.0`**！

**2. BF16 随机舍入分析**：
在 $w_0 = 1.0$ 处，单步偏移量 $\delta = 10^{-4}$ 落在区间 $[1 - 2^{-8}, 1]$ 内，向下跳变到 $1 - 2^{-8}$ 的概率为：
$$p = \frac{\delta}{\mathrm{ULP}_-} = \frac{10^{-4}}{2^{-8}} = 10^{-4} \times 256 = \mathbf{0.0256} \quad (2.56\%)$$
- 首次发生权重跳变服从几何分布，期望步数为 $1 / p = 1 / 0.0256 \approx \mathbf{39.06}$ 步。
- 在 $T = 1000$ 步内（由于总位移 $1000 \times 10^{-4} = 0.1$ 全部位于 $[0.5, 1.0)$ 内，每步间距恒为 $\mathrm{ULP}_- = 2^{-8}$），每步独立以概率 $p = 0.0256$ 减少 $2^{-8}$：
  - 期望值：$\mathbb{E}[w_{1000}] = 1.0 - 1000 \times p \times 2^{-8} = 1.0 - 1000 \times 10^{-4} = \mathbf{0.9000}$（严格无偏！）。
  - 方差与标准差：$\mathrm{Var}(w_{1000}) = 1000 \cdot p(1-p) \cdot (2^{-8})^2 = 1000 \times 0.0256 \times 0.9744 \times 2^{-16} \approx 3.806 \times 10^{-4}$，故标准差 $\sigma \approx \mathbf{0.0195}$。

**3. 负数位运算验证**：
$x = -(1 + 2^{-8})$ 的 FP32 二进制编码：
- 符号位 $S = 1$；指数 $E = 127 = \text{0x7F}$；尾数 $2^{-8}$ 恰好是低 16 位的最高位（第 15 位，即 `0x8000`）。
- 完整 32 位十六进制表示：`x_i32 = 0xBF808000`（高 16 位 `0xBF80` 对应 BF16 的 `-1.0`，低 16 位 `0x8000` 对应 $0.5 \times \mathrm{ULP}$）。
- 加上均匀分布的 16 位无符号随机整数 $R \in [0, \text{0xFFFF}]$ 并截断低 16 位：
  - 当 $R \in [0, \text{0x7FFF}]$（概率 $0.5$）：无进位，高 16 位保持 `0xBF80` $\to$ BF16 值 **`-1.0`**；
  - 当 $R \in [\text{0x8000}, \text{0xFFFF}]$（概率 $0.5$）：产生进位，高 16 位变为 `0xBF81` $\to$ BF16 值 **`-(1 + 2^{-7}) = -1.0078125`**。
- 计算期望：
  $$\mathbb{E}[\mathrm{SR}(x)] = 0.5 \times (-1.0) + 0.5 \times (-1.0078125) = -1.00390625 = x$$
  严格无偏！这也印证了 IEEE-754 符号-幅值编码让同一个无分支位运算对正负数同时成立。
{% enddetails %}

{% details 思考题 3：H100 FP8 动态量化 vs Delayed Scaling 的 Roofline 拐点计算 %}
**题目**：在 H100 SXM5（有效 BF16 算力 $750\text{ TFLOPS}$，有效 FP8 算力 $1400\text{ TFLOPS}$，有效 HBM 带宽 $2.6\text{ TB/s}$）上运行方阵线性层（$M = N = K = D$）的前反向 3-GEMM。比较两种 FP8 方案：
- **方案 A（非融合 2-pass JIT 动态量化 + 显式转置）**：额外 HBM 流量为 $10(MK + NK + MN) = 30 D^2\text{ B}$；
- **方案 B（融合 Delayed Scaling，与前置算子融合量化并顺带写出转置副本）**：额外 HBM 流量压缩至 $3(MK + NK + MN) = 9 D^2\text{ B}$。

分别计算方案 A 与方案 B 的**盈亏平衡边长 $D^*$**，以及在 $D = 1024$ 和 $D = 8192$ 时各自的线性层加速比。

---

**完整解答**：

设前反向 3-GEMM 总计算量为 $6 D^3\text{ FLOPs}$，BF16 与 FP8 纯计算时间差（即 Tensor Core 节省出的时间预算）为：

$$\Delta T_{\text{compute}} = 6 D^3 \left(\frac{1}{750 \times 10^{12}} - \frac{1}{1400 \times 10^{12}}\right) = 6 D^3 \times 6.1905 \times 10^{-16} = 3.7143 \times 10^{-15} D^3\text{ s}$$

**1. 盈亏平衡边长 $D^*$（令 $T_{\text{ovh}} = \Delta T_{\text{compute}}$）**：
- **方案 A**：$T_{\text{ovh,A}} = \frac{30 D^2}{2.6 \times 10^{12}} = 1.1538 \times 10^{-11} D^2\text{ s}$。
  $$D_A^* = \frac{1.1538 \times 10^{-11}}{3.7143 \times 10^{-15}} \approx \mathbf{3106}$$
  也就是说，未融合的 2-pass 动态量化在矩阵小于 $3106 \times 3106$ 时**必然比 BF16 更慢**！
- **方案 B**：$T_{\text{ovh,B}} = \frac{9 D^2}{2.6 \times 10^{12}} = 3.4615 \times 10^{-12} D^2\text{ s}$。
  $$D_B^* = \frac{3.4615 \times 10^{-12}}{3.7143 \times 10^{-15}} \approx \mathbf{932}$$
  融合优化将盈亏平衡门槛从 $3106$ 大幅压低至 $932$（矩阵计算量门槛降低 $(3106/932)^3 \approx 37\times$）！

**2. 具体尺寸下的实测加速比核算**：
- **当 $D = 1024$**：
  - $T_{\text{BF16}} = 8.59\ \mu\text{s}$，$T_{\text{FP8-TC}} = 4.60\ \mu\text{s}$。
  - 方案 A：$T_{\text{ovh,A}} = 12.10\ \mu\text{s}$，总耗时 $16.70\ \mu\text{s}$，加速比 = **$0.51\times$（速度腰斩！）**。
  - 方案 B：$T_{\text{ovh,B}} = 3.63\ \mu\text{s}$，总耗时 $8.23\ \mu\text{s}$，加速比 = **$1.04\times$（刚刚开始盈利）**。
- **当 $D = 8192$**：
  - $T_{\text{BF16}} = 4398\ \mu\text{s}$，$T_{\text{FP8-TC}} = 2356\ \mu\text{s}$。
  - 方案 A：$T_{\text{ovh,A}} = 774\ \mu\text{s}$，总耗时 $3130\ \mu\text{s}$，加速比 = **$1.41\times$**。
  - 方案 B：$T_{\text{ovh,B}} = 232\ \mu\text{s}$，总耗时 $2588\ \mu\text{s}$，加速比 = **$1.70\times$**（已逼近有效 Tensor Core $1.87\times$ 的理论天花板）。

**系统级启示**：在大规模量化训练工程中，**写快 GEMM 只是前半场，通过融合量化/转置将额外 HBM 系数从 $30 D^2$ 压低到 $9 D^2$ 以内，才是决定真实训练加速比从 $1.3\times$ 迈向 $1.7\times$ 的后半场胜负手**。
{% enddetails %}
