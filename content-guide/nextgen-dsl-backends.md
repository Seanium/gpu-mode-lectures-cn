---
title: 下一代 GPU DSL 与跨平台后端（L25/31/33/74/75/79）
---

本精学指南将 Part 8 的六场前沿讲座（**L25 AMD ROCm CK、L31 Apple Metal、L33 BitBLAS/Ladder、L74 PaTH/PaTH-FoX、L75 GPU 硬件基础与 ThunderKittens、L79 Mirage 超优化器**）重组为一条自底向上的工程推导路径：从三大异构 GPU 硬件的统一物理模型出发，逐步推导坐标变换、布局传播、$16 \times 16$ Tile 流水线、紧致 WY 分块注意力以及 $\mu$Graph 有限域超优化的数学与微架构本质。

---

## <span class="step-badge">Step 1</span> 硬件优先的统一视图：跨平台 GPU 架构映射与波次量化

在接触任何 DSL 或后端之前，必须先建立硬件优先（Hardware-First）的物理模型。无论编写 CUDA、HIP/CK 还是 Apple Metal，底层硅片都在执行同一套 **SIMT + 片上暂存器 + 矩阵加速单元** 范式，区别仅在于微架构参数与术语。

### 三大主流 GPU 平台核心硬件映射总表

| 架构维度 | NVIDIA CUDA（Hopper H100） | AMD ROCm（CDNA3 MI300X） | Apple Silicon（Metal / M 系列） |
| :--- | :--- | :--- | :--- |
| **物理计算核心** | SM（Streaming Multiprocessor，132 个） | CU / WGP（Compute Unit，304 个） | GPU Core（10–40+ 核） |
| **软件线程块** | Thread Block（CTA） | Workgroup | Threadgroup |
| **锁步 SIMT 执行单元** | **Warp（32 线程）**，每 SM 4 个 Warp Scheduler | **Wavefront（64 线程）**，每 CU 4 个 SIMD 单元 | **SIMD-group（32 线程）** |
| **片上共享内存** | Shared Memory（SMEM，最高 228 KB/SM，32 Banks） | **LDS**（Local Data Share，64 KB/CU，32/64 Banks） | **Threadgroup Memory**（通常 32 KB） |
| **寄存器体系** | 统一 32-bit Register File（64K 寄存器/SM） | 显式分离 **VGPR / SGPR / AGPR** | Thread 私有寄存器 |
| **矩阵加速核心** | **Tensor Core**（`mma` / `wgmma`，989 TFLOPS BF16） | **Matrix Core**（**MFMA**，如 `16×16×16` BF16、`32×32×64` FP6） | **`simdgroup_matrix`**（SIMD-group 协同 $8 \times 8$ 矩阵乘） |
| **全局访存 / 主机共享** | HBM3 + **TMA** 异步张量拷贝；PCIe/NVLink 跨设备 | HBM3 + 异步 DMA；XGMI（64 GB/s 点对点） | **UMA 统一内存架构**（`MTLResourceStorageModeShared` 零拷贝） |
| **跨核心集群协作** | Thread Block Cluster（GPC 级 **DSMEM**） | XCD 级 L2 Cache 共享 | 仅限 Threadgroup 内共享 |

<div markdown="1" class="formula-card">
<p class="box-label">微架构推导 · 解开 William Brandon 的两个 H100 CUDA 谜题（L75 Part A）</p>

设目标 GPU 拥有 $N_{\text{SM}} = 132$ 个 SM，每个 SM 内含 $W_{\text{sched}} = 4$ 个 Warp Scheduler，每条 Warp 宽 $L_{\text{warp}} = 32$ 线程。

**1. 饱和线程下界（为何 `<<<128, 1024>>>` 与 `<<<128, 256>>>` 速度接近？）**

每个周期，单个 SM 最多通过 4 个调度器并发发射 4 条隐式 SIMD 指令，因此打满单 SM 发射槽位所需的最小活跃线程数为：

$$
T_{\text{min, SM}} = W_{\text{sched}} \times L_{\text{warp}} = 4 \times 32 = 128\text{ threads}
$$

全卡保底并行度为 $T_{\text{min, GPU}} = 132 \times 128 = 16{,}896$ 线程。当每 Block 配置 256 线程（每调度器 2 条 Warp）或 1024 线程（每调度器 8 条 Warp）时，两者均已跨过 128 线程门槛；若核函数本身具备足够的指令级并行（ILP）或延迟已被 2 条 Warp 掩盖，则 4 倍线程数不会带来额外吞吐收益。

**2. 波次量化效应（为何 `<<<133, 1024>>>` 比 `<<<128, 1024>>>` 慢近 2 倍？）**

若每个 SM 同时仅能驻留 $B_{\text{SM}} = 1$ 个大资源 Block（如占满 1024 线程或大量 SMEM），则发射 $G$ 个 Block 所需的串行执行波次数（Waves）为：

$$
N_{\text{waves}}(G) = \left\lceil \frac{G}{N_{\text{SM}} \cdot B_{\text{SM}}} \right\rceil
$$

代入 $N_{\text{SM}} = 132, B_{\text{SM}} = 1$：
- $G = 128 \implies N_{\text{waves}}(128) = \lceil 128 / 132 \rceil = 1$（单波并发完成）；
- $G = 133 \implies N_{\text{waves}}(133) = \lceil 133 / 132 \rceil = 2$（第 2 波仅 1 个 SM 工作、131 个 SM 空转，总耗时接近翻倍！）。

</div>

---

## <span class="step-badge">Step 2</span> 跨厂商后端工程：AMD CK 坐标代数与 Apple Metal 寄存器复用

不同硬件的共性在于都要解决**索引映射复杂度、片上 Bank Conflict 与全局访存带宽瓶颈**。Lecture 25（AMD CK）与 Lecture 31（Apple Metal）从两个维度展示了如何构造高吞吐底层核函数。

<div class="compare-grid">
<div markdown="1" class="guide-card accent-red">
<div class="guide-card-title">AMD ROCm CK：三层坐标空间与 Im2Col 零物化（L25）</div>

CK 通过复合坐标变换 $Y \leftarrow X \leftarrow W$ 将不规则高维算法无拷贝地折叠为 2D GEMM：

- **隐式 GEMM 卷积**：利用 `make_pad_transform`、`make_merge_transform` 将 4D 输入 $(N, H, W, C)$ 逻辑重索引为 $(M, K)$，无需在 HBM 中分配 Im2Col 中间矩阵。
- **LDS 无 Bank 冲突**：通过 `make_xor_transform()` 对共享内存行/列坐标按位异或重排，使同一 Wavefront 的 64 个线程在读写 LDS 时分散到不同物理 Bank。
- **正交定制架构**：`Kernel = Problem + Pipeline + Policy + Epilogue`。业务算法写在 `Pipeline`（调用 `load_tile` / `store_tile` / `warp_gemm`），硬件调优隔离在 `Policy` 中，实现 ROCm Flash-Attention 的 Inter-WGP 与 Intra-WGP 双层并行。

</div>
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">Apple Metal：UMA 零拷贝与 GEMM 向量化演进（L31）</div>

Apple Silicon 凭借 `MTLResourceStorageModeShared` 彻底消除了 Host↔Device 显存拷贝，但 GPU 核心依然受限于内存带宽与指令发射效率。在 `gemm_perf_studies.mm`（$M=32, N=4128, K=4096$）中，三版核函数展示了清晰的 Roofline 爬坡：

1. **Naive 标量版**：每线程算 1 个输出，循环 $K$ 次标量 `float` 乘加，循环控制开销高、访存事务窄。
2. **`vec4_gemm`（`float4`）**：128-bit 向量加载 + 硬件 `dot(float4, float4)`，迭代次数骤降 4×。
3. **`mat4_gemm`（`float4x4`）**：每线程沿 $N$ 维一次算 4 个输出，8×8 Threadgroup，单次加载的 `A_ptr[k]` 在寄存器中被 4 行 `B` 复用 4 次。

</div>
</div>

<div markdown="1" class="formula-card">
<p class="box-label">定量推导 · Apple Metal `mat4_gemm` 如何压缩矩阵 $A$ 的访存流量</p>

对于 $C_{M \times N} = A_{M \times K} B_{K \times N}$（FP32，每元素 4 Bytes）：
- **在 `vec4_gemm` 中**：每个输出元素 $(m, n)$ 独立读取 $A$ 的整行（$4K$ Bytes）与 $B$ 的整列（$4K$ Bytes），忽略缓存命中时的理论全局读流量为：
  $$
  \text{Bytes}_{\text{vec4}} = M N \cdot (4K + 4K) = 8 M N K \text{ Bytes}
  $$
  单线程算术强度仅为 $\text{AI}_{\text{vec4}} = \frac{2K}{8K} = 0.25\text{ FLOP/Byte}$。
- **在 `mat4_gemm` 中**：每个线程计算 $1 \times 4$ 输出块（即 $4$ 个输出元素），内层每次读取 1 个 `float4` 的 $A$（16 Bytes）和 4 个 `float4` 的 $B$（64 Bytes），执行 `transpose(b_mat) * A_ptr[k]` 完成 $4 \times 8 = 32$ FLOPs：
  $$
  \text{Bytes}_{\text{mat4}} = M \frac{N}{4} \cdot (4K + 16K) = 5 M N K \text{ Bytes}, \qquad \text{AI}_{\text{mat4}} = \frac{32}{16 + 64} = 0.40\text{ FLOP/Byte}
  $$
仅将 $N$ 维寄存器分块因子从 1 提至 4，就将 $A$ 的寄存器级读取次数削减 **4×**，理论总流量下降 **37.5%**、算术强度提升 **1.6×**；进一步结合 MLX `gemv.metal` 的 SIMD-group（32 线程）沿 $K$ 维合并读取与 `simd_sum` 规约，可充分榨干 Apple Silicon UMA 内存带宽。

</div>

---

## <span class="step-badge">Step 3</span> BitBLAS / Ladder：混合精度反量化与自底向上布局传播

当模型权重压缩至 INT4、INT2 甚至 BitNet 1.58-bit 时，硬件缺乏原生 `FP16 × INT4` 计算单元，而传统编译器（TVM TensorIR / AMOS）又无法同时满足三级存储布局约束，导致性能停留在 cuBLAS 的 60%–80%。Lecture 33 给出了系统化的编译期解法。

<div markdown="1" class="intuition-box">
<p class="box-label">核心架构洞察 · 为什么“自底向上推导”直接消灭了 $O(N!)$ 布局搜索空间？</p>

在 GPU 上，**最内层计算指令（Tensor Core MMA）的寄存器 Fragment 排布是硬件写死的刚性约束**。若像传统编译器那样盲目搜索外层 GMEM/SMEM 布局，再碰运气去匹配内层指令，组合空间高达 $O(N!)$。Ladder/BitBLAS 反其道而行之：将 `tDevice` 硬件规格作为已知边界，从 **Depth 0** 倒推回 **Depth 3**：

1. **Depth 0（Compute）**：锁定 `2x mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` $\implies$ 唯一确定每条线程的寄存器元素归属；
2. **Depth 1（SMEM → REG）**：匹配 `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` $\implies$ 唯一确定无 Bank Conflict 的 SMEM Swizzle 排布；
3. **Depth 2（SMEM Store）**：匹配 `st.shared.v4.u32`（128-bit 对齐写）$\implies$ 确定写回映射；
4. **Depth 3（GMEM Load）**：匹配 `ld.global.v4.u32`（128-bit 合并读）$\implies$ 确定全局内存预重排格式。

对静态权重，该预重排在**编译期常量折叠（Constant Folding）**完成，运行期零额外开销！

</div>

### 三种跨算子布局传播代数与向量化反量化

当 MMA 之前存在转置、反量化或分组缩放等外围算子时，BitBLAS 定义了三类传播规则：

1. **线性变换（如 Transpose）**：直接对推导出的坐标映射函数置换输入变量 $i \leftrightarrow j$：
   $$
   L(i, j) = \bigl(\lfloor i/8 \rfloor \cdot 8 + \lfloor j/8 \rfloor \cdot 4 + \lfloor (i \bmod 8)/2 \rfloor,\; (i \bmod 2)\cdot 8 + (j \bmod 8)\bigr) \;\xrightarrow{\text{Transpose}}\; L(j, i)
   $$
2. **压缩变换（如 INT4 → FP16 Dequant）**：因 1 个 32-bit 寄存器打包 8 个 INT4，沿最内层维度按打包率压缩坐标并反向传播至权重矩阵 `qweight`。
3. **非单射变换（如 Group-wise Scaling）**：多个权重共享同一 Scale，映射不可逆。BitBLAS 利用**布局自动微分（Layout Auto-Differentiation）**对冲突分支插入逆映射 $f^{-1}$（满足 $B[j, k] = B(f(j, k))$），再经 **CSE（公共子表达式消除）**合并公共视图，挽回约 10% 性能损失。

在执行层，传统逐元素反量化（`32-bit -> 8x INT32 -> 8x FP16`）会产生海量 CUDA Core 指令，成为 A100 上 `W4A16` 解码的新瓶颈。BitBLAS 采用**块级权重交织（Chunk-Level Weight Interleave）**，在离线打包阶段即按位段交错排布低比特权重，运行期仅需少量位掩码与半精度向量算术指令（`LOP3` + `HADD2`/`HFMA2`）即可将 1/2/4-bit 或 FP8 权重批量转换为 FP16，在 A100 80G 上实现 W4A16 相对 vLLM **2.3×**、BitNet W1A8 相对 FP16 最高 **8.8×** 的端到端加速。

---

## <span class="step-badge">Step 4</span> ThunderKittens：16×16 Tile 抽象、LCSF 流水线与硬件偏好架构

Lecture 75 Part B 揭示了一个发人深省的现实：FlashAttention 迁移到 H100 时 TFLOPS 曾暴跌 **47%** 并耗费两年才追平。要理解 ThunderKittens（< 1 MB 极简 C++ 库）为何能在约 100 行代码内逼近硬件极限，必须先看清现代 GPU 的算力极化。

<div markdown="1" class="formula-card">
<p class="box-label">微架构推导 · H100 算力失衡的阿姆达尔惩罚（Amdahl Penalty）</p>

在 NVIDIA H100 上，三类执行单元的峰值算力极度悬殊：
- BF16 **Tensor Core**：$P_{\text{TC}} = 989\text{ TFLOPS}$
- FP32 **CUDA Core（FMA）**：$P_{\text{FMA}} = 60\text{ TFLOPS}$（慢 **16.5×**）
- **SFU**（`exp` 等超越函数）：$P_{\text{SFU}} = 7.5\text{ TFLOPS}$（慢 **131.9×**）

假设一个注意力核函数中，**95%** 的计算量落在 Tensor Core（$Q K^\top$ 与 $P V$），仅 **4%** 落在 CUDA Core、**1%** 落在 SFU（`exp`），若三者无法异步重叠执行，端到端有效算力为：

$$
P_{\text{eff}} = \frac{1}{\frac{0.95}{989} + \frac{0.04}{60} + \frac{0.01}{7.5}} \approx \frac{1}{0.00096 + 0.00067 + 0.00133} \approx 338\text{ TFLOPS}
$$

**仅仅 1% 的未隐藏 `exp` 操作就吃掉了超过 45% 的总耗时，将全卡利用率瞬间打掉三分之二！** 这就是 Simran Arora 提出黄金法则的数学依据：*GPU 只有在 Tensor Core 运转时才是 100% 满载，一切非矩阵操作与数据搬运都必须通过分块与异步流水线彻底藏匿在 MMA 延迟之下。*

</div>

### ThunderKittens 的三层极简设计与硬件友好模型启示

<div class="compare-grid">
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">1. $16 \times 16$ Tile 原语与急切寄存器布局</div>

TK 将最基本数据单位固定为 $16 \times 16$ 的寄存器分块 `rt` 与共享内存分块 `st`：
- **契合硬件最小矩阵原子**：直接对应 NVIDIA MMA/WGMMA 与 AMD MFMA `16×16×16`。
- **急切寄存器布局（Eager Register Layouts）**：数据从 SMEM 进入寄存器时即严格按 Tensor Core 期望的线程归属存放，消除额外洗牌。
- **类 PyTorch Tile ISA**：所有算子采用无副作用三地址形式 `func(dest, src1, src2)`（如 `mma_AB`、`mma_ABt`、`row_max`、`exp`），未覆盖功能可无缝内联原生 CUDA/HIP。

</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">2. LCSF 模板、MegaKernels 与 Based 启示</div>

- **LCSF（Load-Compute-Store-Finish）模板**：将 Hopper/Blackwell 极其容易写错的 TMA 异步加载、多级环形缓冲与 Producer-Consumer Warp Specialization 固化为通用模板，开发者只需填写真正的数学算子逻辑。
- **MegaKernels**：将整层甚至整网融合为单持久化核函数，消除 Block/Kernel 启动与销毁气泡。
- **硬件协同设计（Based vs Mamba）**：理论复杂度更低、无矩阵乘的 Parallel Scan 会让 Tensor Core 彻底闲置；**Based** 虽然显存占用为 Mamba 的 **8×**，但因分块线性注意力可完全映射到 Tensor Core GEMM，在 Hopper 上实测硬件利用率高达 Mamba 的 **5×**！

</div>
</div>

---

## <span class="step-badge">Step 5</span> PaTH / PaTH-FoX：从 $TC^0 \to NC^1$ 到紧致 WY 分块 Tensor Core 核

Lecture 74 展示了算法表达力与 GPU 硬件效率完美结合的典范：先从电路复杂度诊断 RoPE 的根本缺陷，再用 Householder 反射突破瓶颈，最后借数值线性代数中的**紧致 WY 表示**将其转化为 FlashAttention 风格的高效 GEMM 核函数。

<div markdown="1" class="formula-card">
<p class="box-label">数学推导 · 为什么 RoPE 困在 $TC^0$，而 PaTH 达到 $NC^1$-完全？</p>

1. **RoPE 的可交换性瓶颈**：RoPE 对位置 $i, j$ 施加与输入内容无关的块对角旋转，其转移矩阵满足交换律：
   $$
   R(\theta_m) R(\theta_n) = R(\theta_m + \theta_n) = R(\theta_n) R(\theta_m)
   $$
   因此 RoPE Transformer 仅需常数深度阈值电路即可模拟（属于 $TC^0$），无法表达依赖顺序的非交换群操作——例如 $S_5$ 置换群中 $\text{swap}(A, B) \circ \text{swap}(B, C) \neq \text{swap}(B, C) \circ \text{swap}(A, B)$。

2. **Householder 反射构造非交换状态转移**：对任意单位向量 $\hat{w}_t \in \mathbb{R}^d$ 与标量门控 $\beta_t \in (0, 2)$，定义广义 Householder 矩阵：
   $$
   H_t = I - \beta_t \hat{w}_t \hat{w}_t^\top
   $$
   特别地，取 $\beta_t = 2$ 与 $v = e_a - e_b$ 时，$H = I - 2\frac{vv^\top}{v^\top v}$ 精确实现基向量交换 $H e_a = e_b,\; H e_b = e_a$。令每步由 Token 动态预测 $(\hat{w}_t, \beta_t)$，连乘 $\prod_{m=j+1}^i H_m$ 即可复现任意长度的 $S_5$ 置换序列，使 PaTH 注意力在 $AC^0$ 归约下达到 **$NC^1$-完全**！

3. **紧致 WY 表示（Compact WY Representation）实现 Tensor Core 分块并行**：

   对长度 $B$ 的连续块内 $B$ 个 Householder 矩阵 $H_1, \dots, H_B$，按数学归纳法可将其连乘压缩为低秩更新形式（将 $\sqrt{\beta_t}$ 吸收到行向量 $W \in \mathbb{R}^{B \times d}$ 中）：

   $$
   \prod_{s=1}^{B} (I - w_s w_s^\top) = I - W^\top T^{-1} W
   $$

   其中上/下三角修正矩阵 $T$ 满足递推 $T = I + \text{strictLower}(W W^\top)$。由此，任意跨块 Query-Key 得分 $\text{score}(i, j) \propto k_j^\top \bigl(\prod_{s=j+1}^i H_s\bigr) q_i$ 被彻底拆解为三次全矩阵乘（GEMM）操作：
   - **块内 Key 变换**：$\overrightarrow{K}_{[j]} = K_{[j]} - \bigl(T_{[j]}^{-1}\,\text{strictLower}(K_{[j]} W_{[j]}^\top)\bigr)^\top W_{[j]}$
   - **块间转移矩阵**：$P_{[m]} = I - W_{[m]}^\top T_{[m]}^{-1} W_{[m]}$
   - **块内 Query 变换**：$\overleftarrow{Q}_{[i]} = Q_{[i]} - \text{lower}(Q_{[i]} W_{[i]}^\top)\, T_{[i]}^{-1} W_{[i]}$

   块尺寸 $B$（如 64）足够小，使得求 $B \times B$ 单位下三角矩阵逆 $T_{[j]}^{-1}$ 的代价微不足道，其余计算 100% 落在高算术强度的 Tensor Core 矩阵乘上，直接融入 FlashAttention 在线 Softmax 流水线！

4. **推理期零额外缓存的原地更新**：Decode 步 $t$ 到达时，只需对已缓存的历史 Key 执行秩-1 原地更新：
   $$
   k_i^{(t)} \leftarrow k_i^{(t-1)} - \beta_t (w_t^\top k_i^{(t-1)})\, w_t, \quad \forall i < t
   $$
   更新完毕后直接调用标准 FlashDecoding / PagedAttention 核函数，兼具理论表达力与生产部署兼容性。叠加遗忘门 $f_s$ 形成 **PaTH-FoX** 后，760M 模型在 PhoneBook 8K 上从 RoPE 的 0.0 飙升至 **66.6**，FFLM OOD-Sparse 错误率从 40.3% 降至 **0.0001%**。

</div>

---

## <span class="step-badge">Step 6</span> Mirage 多层级超优化器：$\mu$Graph、逻辑剪枝与 Schwartz-Zippel 验证

当算子融合跨越 HBM、SMEM、Register 甚至 Hopper GPC 级分布式共享内存（DSMEM）时，人工维护变换规则已触及天花板。Lecture 79（Mirage，OSDI 2025）用**穷举生成 + 抽象表达式剪枝 + 有限域概率验证**走出了一条全自动发现超越人类专家核函数的新路。

<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">$\mu$Graph 三层表示与职责分离</div>

- **Kernel Graph（HBM / GPC 级）**：节点为完整核函数或 Hopper GPC 集合通信原语（`AllReduce` / `Broadcast` / `AllGather`）。
- **Thread Block Graph（SM / SMEM 级）**：用 `Input Iterator` / `Output Accum` 刻画块级循环分块与 SMEM 复用。
- **Thread Graph（Warp / Register 级）**：刻画寄存器内的逐元素与归约微指令。
- **搜索与优化解耦**：Generator 只枚举影响计算图结构的变换，将 **Layout Swizzling、SMEM 内存池规划与指令调度**全权留给后端 $\mu$Graph Optimizer，大幅缩小搜索维度。

</div>

<div markdown="1" class="formula-card">
<p class="box-label">数学推导 · 抽象表达式逻辑剪枝 与 Schwartz-Zippel 有限域验证定理</p>

**1. 抽象表达式剪枝（将 11 算子搜索从 332.2 分钟压缩至 ~3 分钟）**

对张量运算剥离索引维度、保留代数结构，例如 $c_{ij} = \sum_{k=1}^{64} a_{ik} b_{kj} \implies \sum^{64} ab$。考虑融合 `RMSNorm + MatMul`（输入 $X$、缩放向量 $S$、权重 $W$），目标输出的抽象表达式为：

$$
E_{\text{std}} = \sum \frac{x s}{\sqrt{\sum x^2}}\, w
$$

在自底向上枚举候选 $\mu$Graph 时，利用一阶逻辑等价公理与子表达式公理检验每个新建中间节点：
- 候选 $E_1 = \sum x w$：尽管分母 $\sqrt{\sum x^2}$ 尚未除以，但它是独立于求和哑指标的标量因子，满足 $\frac{1}{\sqrt{\sum x^2}} \sum x w$ 的结合/分配公理，故 $\text{subexpr}(E_1, E_{\text{std}}) = \text{True}$ $\implies$ **保留分支**（这也正是 Mirage 自动发现“先算 MatMul 再延后除以 Norm 分母”融合核的关键！）；
- 候选 $E_2 = (\sum x w) s$：在真实公式中 $s$ 位于求和号内部与 $x_i$ 逐元素相乘，无法提出求和号之外，故 $\text{subexpr}(E_2, E_{\text{std}}) = \text{False}$ $\implies$ **立即剪枝**。

**2. 有限域随机指纹测试（Schwartz-Zippel Lemma 概率保证）**

为何不在 FP16/FP32 上直接比较数值？因为浮点加法不满足结合律，合法的代数重排也会带来微小误差，难以设置无误判阈值。Mirage 将待验证图 $G_1$ 与参考图 $G_2$ 映射到素数阶有限域 $\mathbb{F}_q$ 上（加法与乘法严格满足交换、结合与分配律），将两图之差视作多元多项式 $P(\mathbf{x}) = G_1(\mathbf{x}) - G_2(\mathbf{x})$（总次数受算子深度与中间张量规模 $T$ 限制，记为 $d$）：

- **若 $G_1 \equiv G_2$**：$P(\mathbf{x}) \equiv 0$ 恒为零多项式，任意输入必有 $O_1 = O_2$（**零假阴性**，Theorem 1）。
- **若 $G_1 \not\equiv G_2$**：$P(\mathbf{x})$ 为非零 $d$ 次多项式。由 **Schwartz-Zippel 引理**，在 $\mathbb{F}_q$ 上独立均匀随机抽取输入向量 $\mathbf{r}$ 时，恰好命中零点（即漏检错误）的概率满足：
  $$
  \Pr_{\mathbf{r} \in \mathbb{F}_q^n}\!\bigl[G_1(\mathbf{r}) = G_2(\mathbf{r})\bigr] = \Pr\!\bigl[P(\mathbf{r}) = 0\bigr] \le \frac{d}{q}
  $$
  单次测试成功识破不等价图的概率至少为 $p_{\text{detect}} \ge 1 - \frac{d}{q}$；若独立重复 $k$ 轮随机指纹测试，假阳性概率以指数级衰减：
  $$
  \Pr[\text{全部 } k \text{ 轮漏检}] \le \left(\frac{d}{q}\right)^k
  $$
  当选取大素数域（例如 $q > 2^{31}$）且 $k$ 取数轮时，误放不等价核函数的概率低于硬件宇宙射线翻转概率，同时单次验证只需微秒级 GPU 并行计算。

</div>

<div markdown="1" class="takeaway">
<p class="box-label">核心突破 · 从人工发明到机器自发发现硬件定制算法</p>

Mirage 在 A100 上自发重现了人工顶会系统 **FlashDecoding++** 的两阶段注意力核结构；更令人震撼的是，在赋予 Hopper **GPC 级 `AllReduce`（Thread Block Cluster DSMEM 跨 SM 归约）** 原语后，Mirage 自动发现了全新的**单 Kernel 注意力 $\mu$Graph**，将 GQA/Attention 性能推至现有最强手工实现（FlashAttention / cuDNN / TensorRT / Triton）的 **2.2×**（全套基准覆盖 nTrans 2.7×、QKNorm 2.3×、RMSNorm 2.2×、LoRA 1.4×，最高 **3.3×**），而用户只需书写数行 Python 程序规范。

</div>

---

## <span class="step-badge">Step 7</span> 自测思考题

{% details 思考题 1：在 H100（132 SM）与 MI300X（304 CU，64 线程 Wavefront）上，若每个 Block/Workgroup 仅配置 64 个线程，硬件调度器利用率会如何？ %}
**解答**：
- **在 H100 上**：64 线程 = 2 条 Warp（每条 32 线程）。单个 SM 有 **4 个 Warp Scheduler**，若该 SM 仅驻留 1 个这样的 Block，则每周期最多只有 2 个调度器处于活跃状态，另外 2 个调度器彻底空转（调度器槽位利用率上限仅 50%），除非在同一 SM 上并发驻留至少 2 个 Block（共 4 条 Warp）才能填满 4 个调度器。
- **在 MI300X（CDNA3）上**：每条 Wavefront 宽 **64 线程**，因此 64 线程仅等于 **1 条 Wavefront**！而单个 CU 内部同样有 4 个 SIMD 单元，单 Block 仅 1 条 Wavefront 会导致 3/4 的 SIMD 发射槽位空闲，且完全无法通过 Wavefront 切换隐藏 LDS/HBM 访存延迟。因此 AMD ROCm 核函数通常需要每 Workgroup 至少 256 线程（4 条 Wavefront）以维持基本吞吐。
{% enddetails %}

{% details 思考题 2：在 Lecture 31 的 Apple Metal `mat4_gemm` 中，若将每线程寄存器分块进一步扩展为 $4 \times 4$（每线程算 4 行 $A$ × 4 列 $B$ 共 16 个输出元素），理论上全局访存流量与寄存器占用会如何变化？ %}
**解答**：
- **访存流量**：每线程加载 4 个 `float4` 的 $A$（64 Bytes）与 4 个 `float4` 的 $B$（64 Bytes），共 128 Bytes，即可计算 $4 \times 4 \times 4 = 64$ 次乘加（128 FLOPs）。单线程算术强度从 `mat4_gemm` 的 $0.40\text{ FLOP/Byte}$ 飙升至 **$1.0\text{ FLOP/Byte}$**（再提升 2.5×），$A$ 和 $B$ 在寄存器层各自实现 4× 复用！
- **代价与约束**：输出累加器从 `float4`（4 个寄存器）增长为 `float4x4`（16 个寄存器），外加 $A, B$ 暂存需要约 24–32 个寄存器；同时在 $M=32$ 这种瘦矩阵场景下，若每线程沿 $M$ 维吃掉 4 行，总网格 $M$ 维仅剩 $32/4 = 8$ 个线程，需谨慎配置 Threadgroup 维度（如 $N$ 维拉宽）以免并行度不足导致 GPU 核心吃不满。
{% enddetails %}

{% details 思考题 3：BitBLAS 为何把静态权重的布局重排放在编译期，而对 Group-wise Scaling 必须引入 Layout Auto-Differentiation？ %}
**解答**：
- **静态权重编译期折叠**：推理期模型权重固定不变，自底向上推导出的 MMA + `ldmatrix` + 128-bit 合并读布局以及 Chunk-Level Weight Interleave 位交织格式，完全可以在加载模型或编译期离线完成一次重排，运行期直接零开销读取。
- **Group-wise Scaling 的非单射冲突**：分组量化中，每组（如 128 个）INT4 权重共享 1 个 FP16 Scale，从权重坐标到 Scale 坐标的映射是多对一（非单射、不可逆）的，且同一张量若同时流向多个期望不同布局的消费算子会产生布局冲突。通过 **Layout Auto-Differentiation** 记录显式逆映射 $f^{-1}$ 并做 CSE 公共子表达式消除，编译器得以在冲突边界最小化重排代价并保持数学等价。
{% enddetails %}

{% details 思考题 4：PaTH Attention 在训练/Prefill 期使用紧致 WY 分块表示，而在 Decode 推理期改用“原地 Key 更新”，为什么不能反过来在训练期也用原地更新？ %}
**解答**：
- **训练/Prefill 期**：序列长度为 $N$（数千至数万），若按时间步 $t = 1, \dots, N$ 逐步执行原地更新 $k_i^{(t)} \leftarrow (I - \beta_t w_t w_t^\top) k_i^{(t-1)}$，不仅存在 $O(N)$ 步严格串行数据依赖无法并行，而且每步更新前 $t-1$ 个历史 Key 会产生 $O(N^2 d)$ 次访存密集的向量读写，彻底失去 Tensor Core 矩阵乘吞吐。**紧致 WY 分块表示**将块内连续 $B$ 个 Householder 乘积打包为 $I - W^\top T^{-1} W$，把串行更新变为块级 GEMM，完美适配 FlashAttention 流水线。
- **Decode 推理期**：每次只生成 **1 个新 Token**（本身就是串行自回归），历史 KV Cache 本就需要每步读取一次来计算注意力得分；顺手对缓存中的 $k_i$ 执行一次秩-1 原地更新，访存量与标准注意力同阶，却免去了维护历史 $W$ 与块间转移矩阵 $P_{[m]}$ 的所有开销。
{% enddetails %}

{% details 思考题 5：在 Mirage 的验证阶段，若候选 $\mu$Graph 包含 `exp` 或 `sqrt` 等非多项式算子，为什么仍能使用有限域随机测试进行等价性检验？ %}
**解答**：
直接对有理/多项式算子（`Add`、`Mul`、`MatMul`、`Sum`）适用标准有限域算术与 Schwartz-Zippel 引理；对于 `exp`、`div`、`sqrt` 等超越/非线性算子，Mirage 在有限域验证器中将其抽象为**确定性无解释函数 / 有限域伪随机查找表（或形式变量代换）**，使其仅保留已知的代数恒等式（如 $\exp(a + b) = \exp(a)\exp(b)$ 可通过有限域上的指数同态 $g^{x} \bmod q$ 精确保持，其中 $g$ 为生成元！）。这样既保持了真等价变换（如 Softmax 分子分母合并、Online Softmax 重缩放）在 $\mathbb{F}_q$ 上 100% 精确相等，又能以压倒性高概率识破一切非法改写。
{% enddetails %}
