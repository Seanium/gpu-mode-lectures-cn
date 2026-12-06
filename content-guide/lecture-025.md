在异构 AI 基础设施工程中，仅理解 NVIDIA CUDA 与 CUTLASS/CuTe 并不足以构建真正跨架构的高性能算子栈。**AMD ROCm Composable Kernel（CK）** 及其新一代 **CK-Tile** 是 AMD Instinct（CDNA2/CDNA3，如 MI250X/MI300X）上的核心算子底座，同时支撑着 PyTorch TorchInductor、Meta xFormers、FlashAttention-2 ROCm 后端以及 vLLM/SGLang 等大模型系统。本精学指南从硬件微架构出发，系统对比 **AMD CDNA3 (MI300X) 与 NVIDIA Hopper (H100)**，深度拆解 CK 的 **张量坐标变换 DAG 代数**、**`Xor` 变换消除 LDS Bank 冲突的数学证明**，以及 **CK-Tile 在 ROCm FlashAttention 中的寄存器驻留与流水线工程**。

---

## 1. 系统定位与学习地图：CK 解决的核心工程瓶颈

现代 AI 计算面临一个经典的“组合爆炸”困境：假设底层有 $H$ 代 GPU 架构（CDNA1/2/3、RDNA3/4），中层有 $D$ 种数据精度与布局（FP16/BF16/FP8/INT8、NHWC/NCHW/Swizzled），顶层有 $O$ 种融合算子组合（GEMM+Bias+GELU、Implicit Conv+ResAdd、FlashAttention+CausalMask+ALiBi）。若为每一种 $(H, D, O)$ 手写汇编或裸 HIP 内核，维护成本将呈 $O(H \cdot D \cdot O)$ 爆炸。

Composable Kernel 通过**三层正交解耦**将复杂度降至 $O(H + D + O)$：

1. **硬件算子解耦（Tile Level Operators）**：将硬件强相关的矩阵指令（MFMA）、向量访存（`buffer_load_dwordx4`）、片上归约（DPP / `ds_swizzle`）封装在最底层的 Tile 原语中；
2. **布局与算法解耦（Coordinate Transformation DAG）**：用编译期可组合的坐标变换图将 2D/3D 卷积、Padding、Dilation、Transposed 布局与 LDS Swizzle 统一归约为标准 2D 坐标空间，**零运行时拷贝**；
3. **算法与调度解耦（Pipeline vs. Policy）**：`Pipeline` 用数学直觉描述 Tile 级数据流（如 FlashAttention 的 Online Softmax），而 `Policy` 注入具体硬件微架构的线程分布、双缓冲与指令调度策略。

---

## 2. 跨厂商深度架构对比：AMD CDNA3 (MI300X) vs. NVIDIA Hopper (H100)

要真正读懂 CK 的设计取舍（例如为何强调 Wave64、为何高度依赖寄存器驻留而非超大共享内存、为何需要显式 `Xor` 变换），必须先精确对比 **AMD CDNA3（MI300X）** 与 **NVIDIA Hopper（H100 SXM5）** 的硅片级微架构差异。

### 2.1 核心微架构与算力/访存规格对照

| 架构维度 | AMD CDNA3（Instinct MI300X） | NVIDIA Hopper（H100 SXM5） | 对核函数与模板库设计的直接影响 |
| :--- | :--- | :--- | :--- |
| **物理芯片拓扑** | 8 个 XCD（计算芯粒）+ 4 个 IOD（I/O 芯粒），共 **304 个 CU**（每 XCD 38 CU） | 单片 Monolithic Die，共 **132 个 SM** | MI300X 具有跨 XCD 的 NUMA 局部性（每 XCD 共享 4 MB L2），需要 XCD-aware 的 Workgroup 调度（Chiplet Swizzling）提升 L2 命中率 |
| **SIMT 执行粒度** | **Wavefront = 64 线程**（CDNA 固定 Wave64；RDNA 支持 Wave32/64） | **Warp = 32 线程** | 相同 Block 线程数下（如 256 线程），CDNA3 只有 **4 个 Wave64**，Hopper 有 **8 个 Warp32**；Wave 内归约与 MFMA 映射维度必须按 64 Lane 设计 |
| **片上共享内存** | **LDS = 64 KB / CU**，32 Banks × 4 Bytes（每周期 128 B 带宽） | **Shared Memory 最高 228 KB / SM**（与 L1 共用 256 KB），32 Banks × 4 Bytes | MI300X 单 CU 的 LDS 容量远小于 H100 的 228 KB，因此 CK 更倾向于减少 LDS 驻留（如 FlashAttention 将 $Q, P, O$ 全部驻留寄存器，仅 $K^T, V$ 经过 LDS） |
| **寄存器文件体系** | **512 KB / CU**（每 SIMD 128 KB），支持 **VGPR + AGPR 统一动态分配**（每线程最多 256 VGPR + 256 AGPR，受总配额约束）+ 独立 **SGPR**（标量寄存器） | **256 KB / SM**（每线程最多 255 个 32-bit 通用寄存器），无独立硬件累加寄存器堆，Uniform Register 相对隐式 | CDNA3 单 CU 寄存器总容量高达 H100 的 **2 倍**，且专用 **AGPR** 直接承载 MFMA 累加输出，支持极大的寄存器级 Tile（Thread Coarsening）与常驻 $Q/O$ |
| **矩阵计算引擎** | **Matrix Core（MFMA / XDLOPS）**：单 Wave64 同步执行，如 `v_mfma_f32_16x16x16_bf16`、`v_mfma_f32_32x32x8_bf16`；操作数均来自寄存器（VGPR/AGPR） | **4th-Gen Tensor Core（WGMMA）**：128 线程 Warp-Group 异步执行，可直接从 **Shared Memory** 读取操作数（`RS`/`SS` 模式） | Hopper 依靠 **TMA + WGMMA(SS)** 与 Warp Specialization 隐藏延迟；CDNA3 的 MFMA 必须先将数据从 LDS 显式加载进 VGPR，故高度依赖 **全局→LDS→VGPR 软件流水线与双缓冲** |
| **全局访存引擎** | `buffer_load`（支持硬件 OOB 越界零填充检查与 `lds=1` 直接搬入 LDS，减少 VGPR 中转） | **TMA**（硬件多维张量异步拷贝引擎 + `mbarrier`） | `buffer_load` 的硬件越界置零（OOB Check）与 CK 的 `Pad` 变换天然契合，无需在核函数内写分支判断 |
| **片外显存与末级缓存** | **192 GB HBM3 @ 5.3 TB/s** + **256 MB Infinity Cache (LLC)** | **80 GB HBM3 @ 3.35 TB/s** + **50 MB L2 Cache** | MI300X 拥有更高 HBM 带宽与超大 LLC，BF16 峰值稠密算力约 **1307 TFLOPS**（H100 SXM5 约 **989 TFLOPS**），其计算/访存拐点（Ridge Point）为 $1307 / 5.3 \approx \mathbf{246.6\text{ FLOP/B}}$ |
| **软件布局抽象范式** | **CK Tensor Descriptor**：基于有向无环图（DAG）的上层→下层坐标变换函数复合 | **NVIDIA CuTe Layout Algebra**：基于层次化 `(Shape, Stride)` 元组的代数运算（Composition / Complement / Logical Divide / Swizzle） | 两者目标完全一致（零开销编译期索引映射），但表达哲学不同：CuTe 强调偏函数整数代数，CK 强调显式多级坐标变换图与增量步进 |

### 2.2 AMD CDNA3 Compute Unit（CU）与 MFMA/AGPR 微架构图解

结合课件 Slide 3 的 MI300 框图与 CDNA3 硬件手册，单个 Compute Unit 内部的数据通路如下所示：

```text
+=================================================================================+
|                     AMD CDNA3 Compute Unit (CU, 1 of 304)                       |
|                                                                                 |
|  +-----------------------+    +---------------------------------------------+   |
|  | Scalar Unit (SALU)    |    |  Instruction Buffer & Wavefront Scheduler   |   |
|  | + SGPR File           |    |  (Manages up to 32 Wave64 across 4 SIMDs)   |   |
|  +-----------+-----------+    +----------------------+----------------------+   |
|              | uniform addr / loop ctr               | issue 1 inst/cycle/SIMD  |
|              v                                       v                          |
|  +-------------------+  +-------------------+  +-------------------+  +-------+ |
|  | SIMD 0 (16-wide)  |  | SIMD 1 (16-wide)  |  | SIMD 2 (16-wide)  |  | SIMD3 | |
|  | [VALU]  [MFMA]    |  | [VALU]  [MFMA]    |  | [VALU]  [MFMA]    |  |  ...  | |
|  | [VGPR]  [AGPR]    |  | [VGPR]  [AGPR]    |  | [VGPR]  [AGPR]    |  |       | |
|  |   (128 KB reg)    |  |   (128 KB reg)    |  |   (128 KB reg)    |  |       | |
|  +---------+---------+  +---------+---------+  +---------+---------+  +---+---+ |
|            |                      |                      |                |     |
|            +----------------------+----------------------+----------------+     |
|                                   |  Crossbar & DPP Array (Cross-Lane)          |
|            +----------------------+----------------------+                      |
|            v                                             v                      |
|  +-------------------------------+        +---------------------------------+   |
|  | Local Data Share (LDS, 64 KB) |        | L1 Vector Cache (32 KB RW)      |   |
|  | 32 Banks x 4 Bytes/bank       |        | <---> Global Wave Sync          |   |
|  | (128 B/cycle, conflict-free)  |        | <---> XCD L2 (4MB) -> LLC -> HBM|   |
|  +-------------------------------+        +---------------------------------+   |
+=================================================================================+
```

<div class="callout" markdown="1">
**核心硬件洞察：为什么 AGPR 与 Wave64 决定了 CK 的指令调度风格？**
在 CDNA3 上，一条 `v_mfma_f32_16x16x16_bf16` 指令由单个 **Wave64** 执行，计算 $16 \times 16 \times 16$ 的 BF16 矩阵乘累加（共 $2 \times 16^3 = 8192$ FLOPs），消耗 16 个时钟周期（每 SIMD 4 个周期吞吐一次发射等价或 16 周期延迟，配合 4 个 SIMD 单元每 CU 每周期可完成 $4 \times (8192 / 16) = 2048$ BF16 FLOPs/cycle，与 MI300X 在 ~2.1 GHz 下的 1.3 PFLOPS 匹配）。
其输入 $A$（$16 \times 16$ BF16，共 256 个元素）均分给 64 个 Lane，每个 Lane 仅需提供 $4$ 个 BF16（即 **2 个 32-bit VGPR**）；输出累加器 $D$（$16 \times 16$ FP32，共 256 个元素）均分给 64 个 Lane，每个 Lane 持有 **4 个 32-bit AGPR**。由于累加器独占 AGPR，VGPR 得以腾出空间用于缓冲下一轮从 Global/LDS 预取的 $A, B$ 分块——这是 CDNA 架构实现高算术密度 GEMM 流水线的核心优势。
</div>

---

## 3. 数学深度拆解：CK 张量坐标变换 DAG 与 CuTe 布局代数

Slide 8–9 展示了 CK 最具原创性的基石抽象：**张量坐标变换原语（Tensor Coordinate Transformation Primitives）**。下面从数学上完整剖析其机制。

### 3.1 形式化定义：从变换空间 $W$ 到原始内存空间 $Y$

CK 将一个逻辑张量视图（Tensor Descriptor / Tensor View）定义为一个由若干基础变换构成的**有向无环图（DAG）**。设：
- 底层物理存储为一维线性地址空间 $Y = \mathbb{Z}_{\ge 0}$；
- 原始张量坐标空间为 $X = \prod_{k=0}^{d_X-1} [0, L_k)$，由底层步长映射 $g: X \to Y$ 给出物理偏移：
  $$y = g(\vec{x}) = \sum_{k=0}^{d_X-1} x_k \cdot s_k$$
- 上层逻辑坐标空间为 $W = \prod_{j=0}^{d_W-1} [0, M_j)$，通过 $T$ 级坐标变换复合得到 $\vec{x} = f(\vec{w}) = (f_1 \circ f_2 \circ \dots \circ f_T)(\vec{w})$。

CK 中每一个基础变换 $\tau$ 都严格定义以下三项编译期操作：
1. **上层到下层映射（`CalculateLowerIndex`）**：给定上层坐标 $\vec{u}$，计算下层坐标 $\vec{l} = \tau(\vec{u})$；
2. **越界/有效性传播（`IsValidUpperIndexMappedToValidLowerIndex`）**：追踪坐标是否落入 `Pad` 产生的填充区；
3. **增量步进更新（`UpdateLowerIndex`）**：这是 CK 保证零运行时整数除法/取模的关键！

<div class="callout" markdown="1">
**工程深水区：为何 CK 能在内层循环中彻底避免整数除法（`div`/`mod`）？**
在 `Merge` 变换中，从单一合并坐标 $u$ 映射到多维坐标 $(l_0, l_1, l_2)$ 的完整求值需要昂贵的整数除法与取模（如 $l_2 = u \bmod L_2$，$l_1 = \lfloor u / L_2 \rfloor \bmod L_1$）。在 GPU 标量/向量 ALU 上，32 位整数除法需要数十条指令与极高延迟。
CK 的 `TensorCoordinate` 对象在寄存器中**同时缓存了 DAG 所有中间节点的当前坐标值**。当内层循环按固定步长 $\Delta \vec{w}$ 移动窗口（`move_tensor_coordinate`）时，CK 仅执行**进位加法（Carry-Propagation Addition）**：例如沿最内层维步进 $+1$ 时，只需 $l_2 \leftarrow l_2 + 1$，仅在 $l_2 \ge L_2$ 时进位至 $l_1$ 并重置 $l_2$。从而在热循环中将 `div/mod` 彻底替换为单周期整数加法与比较！
</div>

### 3.2 Implicit GEMM 2D 卷积 DAG 的完整数学推导

考虑 Slide 9 中的 4D `NHWC` 输入特征图 $A \in \mathbb{R}^{N \times H_i \times W_i \times C}$，卷积核空间尺寸为 $(Y, X)$，步长为 $(s_h, s_w)$，空洞率为 $(d_h, d_w)$，上下左右零填充为 $(p_{h,L}, p_{h,R}, p_{w,L}, p_{w,R})$。输出空间尺寸满足：

$$H_o = \left\lfloor \frac{H_i + p_{h,L} + p_{h,R} - d_h (Y - 1) - 1}{s_h} \right\rfloor + 1, \quad W_o = \left\lfloor \frac{W_i + p_{w,L} + p_{w,R} - d_w (X - 1) - 1}{s_w} \right\rfloor + 1$$

标准 2D 卷积输出 $O[n, h_o, w_o, k]$ 定义为：

$$O[n, h_o, w_o, k] = \sum_{y=0}^{Y-1} \sum_{x=0}^{X-1} \sum_{c=0}^{C-1} A_{\text{pad}}\big[n,\; y \cdot d_h + h_o \cdot s_h,\; x \cdot d_w + w_o \cdot s_w,\; c\big] \cdot B[k, y, x, c]$$

只要将三维输出索引合并为矩阵行索引 $m \in [0, M)$（$M = N H_o W_o$），将三维归约索引合并为矩阵列索引 $k_{\text{gemm}} \in [0, K)$（$K = Y X C$），上述卷积就严格等价于 2D 矩阵乘 $O_{M \times K_{\text{out}}} = A^{\text{im2col}}_{M \times K} \cdot B^T_{K \times K_{\text{out}}}$。

CK 通过如下四层变换 DAG 在编译期建立 $(m_{\text{GEMM}}, k_{\text{GEMM}}) \mapsto (\text{address}, \text{is\_valid})$ 的精确函数，**完全不分配也不拷贝 $A^{\text{im2col}}$ 矩阵**：

```text
  Upper Space W:          m_GEMM in [0, N*Ho*Wo)               k_GEMM in [0, Y*X*C)
                                    |                                    |
                          [6] Merge(N, Ho, Wo)                 [5] Merge(Y, X, C)
                     m = n*(Ho*Wo) + ho*Wo + wo             k = y*(X*C) + x*C + c
                        /           |           \             /         |         \
                       v            v            v           v          v          v
  6D Space:           (n)         (ho)          (wo)        (y)        (x)        (c)
                       |            |             |          |          |          |
                       |            +-------------+----------+          |          |
                       |                          |                     |          |
                       |         [3] Embed(dh,sh) |    [4] Embed(dw,sw) |          |
                       |        hip = y*dh + ho*sh|   wip = x*dw + wo*sw|          |
                       |                          v                     v          |
  4D Padded Space:    (n)                       (hip)                 (wip)       (c)
                       |                          |                     |          |
                       |               [1] Pad(Hi,pL,pR)     [2] Pad(Wi,pL,pR)     |
                       |               hi = hip - p_hL       wi = wip - p_wL       |
                       |              valid &= 0<=hi<Hi     valid &= 0<=wi<Wi      |
                       |                          v                     v          |
  Naive Space X:      (n)                        (hi)                  (wi)       (c)
                       \                          |                     |         /
                        +-------------------------+---------------------+--------+
                                                  |
                                      [0] Packed NHWC Embed
                            addr = ((n*Hi + hi)*Wi + wi)*C + c
                                                  |
                                                  v
  Raw Memory Y:                        p_a_img[addr] (if valid else 0)
```

对比 **CK Coordinate Transform** 与 **NVIDIA CuTe Layout Algebra**：
- **CuTe** 用纯整数模线性函数 $L: \mathbb{Z}_S \to \mathbb{Z}$ 表达布局（`(Shape, Stride)` 嵌套元组），擅长通过代数算子（`composition`、`complement`、`logical_divide`）组合规则的分块与线程映射；对于非双射的 `Pad` 与滑动窗口 `Embed`（不同 $(y, h_o)$ 可能映射到同一个 $h_i$），CuTe 需要额外构造带 Predicated Copy 的 Tensor 或自定义 Basis Stride；
- **CK** 直接在抽象层引入非双射变换节点（`Pad` 携带有效位、`Embed` 允许线性叠加产生多对一映射），因此能将带任意 Padding、Stride、Dilation 的 2D/3D 卷积、反向数据梯度（Backward Data）与反向权重梯度（Backward Weight）全部纳入同一套 `transform_tensor_view` 统一框架。

---

### 3.3 数学证明：`make_xor_transform()` 如何消除 AMD LDS 32-Bank 冲突（等价于 CuTe Swizzle）

在 AMD CDNA3 上，每个 CU 的 64 KB LDS 被组织为 **32 个独立的 4-Byte（32-bit）存储体（Banks）**：

$$\operatorname{bank}(\text{byte\_addr}) = \left\lfloor \frac{\text{byte\_addr}}{4} \right\rfloor \bmod 32$$

一个 Wavefront 64 的共享内存访问指令（如 `ds_read_b128` 或 `ds_write_b128`）按每 16 个连续线程（Quarter-Wave）或 32 个线程为事务相位发射。若同一相位内的多个线程访问不同的 32-bit 字却落入同一个 Bank，硬件将串行化重放，导致带宽暴跌（最坏 32-way 冲突，延迟放大 32 倍）。

#### 问题场景：无 Swizzle 的行主序 Tile 转置/列向加载

假设我们在 LDS 中存储一个 $32 \times 64$ 的 BF16（2 字节）矩阵块，每行占 $64 \times 2 = 128\text{ Bytes} = 32\text{ Banks}$。这意味着第 $r$ 行第 $c$ 列的 128-bit 向量（8 个 BF16 = 16 Bytes = 4 个连续 Banks，令列向量索引 $v = c / 8 \in \{0, 1, \dots, 7\}$）起始 Bank 编号为：

$$\operatorname{bank}_{\text{naive}}(r, v) = \left(32 \cdot r + 4 \cdot v\right) \bmod 32 = (4 v) \bmod 32$$

注意 $32 \cdot r \equiv 0 \pmod{32}$！因此，**同一列向量 $v$ 的所有 32 行全部落在相同的 4 个 Banks 上**。当矩阵乘或转置需要 8 个不同行 $r \in \{0..7\}$ 的线程同时用 `ds_read_b128` 读取同一列 $v$ 时，所有 8 个线程竞争同一组 Banks $[4v, 4v+3]$，爆发严重的 **8-way Bank 冲突**！

#### CK 的解决方案：`make_xor_transform()`

CK 对行索引 $r$ 与列向量索引 $v \in \{0..7\}$ 施加 **Xor 坐标变换**：

$$(r', v') = \tau_{\text{xor}}(r, v) = \big(r,\; v \oplus (r \bmod 8)\big)$$

变换后该 128-bit 向量在 LDS 中的起始 Bank 编号变为：

$$\operatorname{bank}_{\text{xor}}(r, v) = 4 \cdot \big(v \oplus (r \bmod 8)\big) \bmod 32$$

让我们同时检验**行向写入（Global → LDS）**与**列向读取（LDS → VGPR）**的无冲突性：

1. **同一行 $r$ 内遍历全部 8 个向量块 $v \in \{0..7\}$（行向合并写）**：由于异或运算在 $\mathbb{F}_2^3$ 上构成双射，对固定的 $r \bmod 8$，当 $v$ 遍历 $\{0..7\}$ 时，$v \oplus (r \bmod 8)$ 恰好是 $\{0..7\}$ 的一个置换，因此 8 个向量严格覆盖全部 $8 \times 4 = 32$ 个 Banks，**0 Bank 冲突**。
2. **同一列 $v$ 内遍历 8 个连续行 $r \in \{8q + 0, \dots, 8q + 7\}$（列向/转置读）**：对固定的 $v$，当 $r \bmod 8$ 遍历 $\{0..7\}$ 时，$v \oplus (r \bmod 8)$ 同样精确构成 $\{0..7\}$ 的双射置换！8 个线程请求的 8 组 4-Bank 区间互不相交，铺满全部 32 个 Banks，**0 Bank 冲突**！

```text
Naive Row-Major LDS Bank Map (v = 0..7, each cell = 4 consecutive banks):
  Row r=0:  [B00-03] [B04-07] [B08-11] [B12-15] [B16-19] [B20-23] [B24-27] [B28-31]
  Row r=1:  [B00-03] [B04-07] [B08-11] ...  <-- Col v=0 ALL hit B00-03 (8-way Conflict!)
  Row r=2:  [B00-03] [B04-07] [B08-11] ...

After CK make_xor_transform (v' = v XOR (r % 8)):
  Row r=0:  [B00-03] [B04-07] [B08-11] [B12-15] [B16-19] [B20-23] [B24-27] [B28-31]
  Row r=1:  [B04-07] [B00-03] [B12-15] [B08-11] [B20-23] [B16-19] [B28-31] [B24-27]
  Row r=2:  [B08-11] [B12-15] [B00-03] [B04-07] [B24-27] [B28-31] [B16-19] [B20-23]
  Row r=3:  [B12-15] [B08-11] [B04-07] [B00-03] [B28-31] [B24-27] [B20-23] [B16-19]
  ...       ^--- Col v=0 visits B00-03, B04-07, B08-11, B12-15, ..., B28-31 (0-way Conflict!)
```

这一变换在位代数上与 **NVIDIA CuTe 的 `Swizzle<B=3, M=3, S=3>`**（对线性元素地址低 $M=3$ 位保留 8 元素向量化，将高位 $B=3$ 位右移 $S=3$ 位异或到中间 $B=3$ 位）**完全同构**！只是 CK 将其自然表示为 DAG 中的一个二维 `Xor` 坐标变换节点，使其可无缝与 `Pad`/`Merge`/`Unmerge` 组合。

---

## 4. CK-Tile 分布式张量与 ROCm FlashAttention 数值/硬件剖析

### 4.1 `static_distributed_tensor` 的底层机制：`TileDistribution` 编码

在 Slide 11–12 中，CK-Tile 允许开发者写出极其简洁的 `sweep_tile_span` 与 `block_tile_reduce` 代码。其背后依靠 **`TileDistribution`** 将一个逻辑 2D Tile（$X$-space，例如 $B_r \times B_c$）映射到硬件的并行执行空间（$P$-space，即 `(WaveId, LaneId)`）与线程私有寄存器空间（$Y$-space，即每线程的向量迭代索引）：

- **Partition Dimensions ($P$)**：对应硬件线程层级（如 `WaveId`、`LaneId`），决定“哪个线程负责哪部分数据”；
- **Yield / Thread-Local Dimensions ($Y$)**：对应单个线程寄存器数组中的局部坐标，决定“本线程内部循环（`sweep_tile_span`）遍历哪些元素”；
- **Replication Dimensions ($R$)**：表达广播与冗余持有（例如 FlashAttention 中行最大值向量 `m` 沿列维度 $B_c$ 跨多个 Lane 复制持有，使得 `s[i_j_idx] - m[i_idx]` 无需跨线程通信即可在寄存器内直接完成）。

当调用 `block_tile_reduce(s, Sequence<1>{}, f_max, ...)` 时，CK-Tile 在编译期检查第 `1` 维（列维）的 `TileDistribution`：
1. 首先对属于 $Y$-space 的线程私有维度执行无通信寄存器规约；
2. 再对属于 $P$-space 的 Lane 维度调用 AMD **DPP（Data Parallel Primitives）** 指令（如 `v_max_f32_dpp` 带 `row_shl`/`row_bcast`）在单个 Wave64 内完成低延迟蝶形归约；
3. 仅当归约维度跨越多个 Wavefront 时，`block_tile_reduce_sync` 才借助少量 LDS 完成跨 Wave 归约并广播回各线程。

### 4.2 FlashAttention 在线 Softmax 数值推导与 Slide 12 公式勘误

在 Slide 12 的分块循环中，我们分块计算 $S_i^{(j)} = Q_i K_j^T \in \mathbb{R}^{B_r \times B_c}$。为确保精度且不物化完整的 $N \times N$ 注意力矩阵，FlashAttention-2 维护**未归一化输出累加器** $\tilde{O}_i^{(j)}$（直到内循环结束才统一除以最终分母 $\ell_i^{(T_c)}$）：

设前 $j-1$ 块的局部行最大值为 $m_i^{(j-1)}$，未归一化指数和为 $\ell_i^{(j-1)} = \sum_{t=1}^{j-1} \operatorname{rowsum}\big(\exp(S_i^{(t)} - m_i^{(j-1)})\big)$，未归一化输出为：

$$\tilde{O}_i^{(j-1)} = \sum_{t=1}^{j-1} \exp\big(S_i^{(t)} - m_i^{(j-1)}\big) V_t$$

当第 $j$ 块到达并产生新的全局行最大值 $m_i^{(j)} = \max\big(m_i^{(j-1)}, \operatorname{rowmax}(S_i^{(j)})\big)$ 时，因 $m_i^{(j)} \ge m_i^{(j-1)}$，我们需要将旧的基准从 $m_i^{(j-1)}$ 平移到 $m_i^{(j)}$，每一行必须乘以一个**小于等于 1 的衰减重缩放因子** $\alpha_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \in (0, 1]$：

$$\ell_i^{(j)} = \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) \ell_i^{(j-1)} + \operatorname{rowsum}\!\left(\exp(S_i^{(j)} - m_i^{(j)})\right)$$

$$\tilde{O}_i^{(j)} = \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) \tilde{O}_i^{(j-1)} + \tilde{P}_i^{(j)} V_j$$

循环全部 $T_c$ 块结束后，仅执行一次最终归一化：

$$O_i = \operatorname{diag}\!\left(\ell_i^{(T_c)}\right)^{-1} \tilde{O}_i^{(T_c)}$$

<div class="callout" markdown="1">
**关键数值细节提醒（修正 Slide 12 印刷笔误）**：
原幻灯片 Slide 12 左下角公式将未归一化更新印刷成了 $O_i^{(j)} = \operatorname{diag}(e^{m_i^{(j-1)} - m_i^{(j)}})^{-1} O_i^{(j-1)} + \tilde{P}_i^{(j)} V_j$。注意到因为 $m_i^{(j)} \ge m_i^{(j-1)}$，有 $m_i^{(j-1)} - m_i^{(j)} \le 0$，若再取逆 $(\cdot)^{-1}$ 会变成 $e^{+(m_i^{(j)} - m_i^{(j-1)})} \ge 1$，导致旧累加器指数级爆炸！正确的写法应为 **无逆号的** $\operatorname{diag}(e^{m_i^{(j-1)} - m_i^{(j)}})$，或等价地写为 FlashAttention-2 论文原式 $\operatorname{diag}(e^{m_i^{(j)} - m_i^{(j-1)}})^{-1}$。此外，在 AMD CDNA 上通常将 $\exp(x)$ 改写为硬件单周期指令 `v_exp_f32`（即 $2^{x \cdot \log_2 e}$），将 $\log_2 e$ 提前融合进 $Q$ 的缩放系数 $1/\sqrt{d}$ 中，省去每元素一次乘法指令。
</div>

### 4.3 ROCm FlashAttention 的寄存器驻留优势与设计权衡

回顾 Slide 19 的颜色映射：
- **$Q_i$（黄）**：仅在 WGP 启动时从 HBM 加载一次，**全程驻留 VGPR**（绕过 LDS 占用）；
- **$P_i^{(j)}$（黄）**：$S = Q_i K_j^T$ 的 MFMA 输出直接落入 AGPR，经类型转换与 Online Softmax 原地转为 BF16/FP16 驻留在 VGPR，直接作为第二个 MFMA（$P_i^{(j)} V_j$）的左操作数，**零 LDS 往返**；
- **$O_i$（黄 → 橙）**：全程在 AGPR 中累加，内循环结束后一次性写回 HBM；
- **$K_j^T, V_j$（绿 → 蓝 → 黄）**：通过 64 KB LDS 进行分块缓冲与 `Xor` Swizzle 重排，利用 CDNA3 大寄存器堆弥补单 CU LDS 仅 64 KB 的容量约束。

---

## 5. 深度推导与工程自测题

{% details 练习 1：手工追踪 Implicit GEMM 卷积的 CK 坐标变换 DAG（含 Dilation、Stride 与 Padding） %}

**题目**：
给定一个 `NHWC` 输入特征图 $A$，形状 $(N, H_i, W_i, C) = (2, 5, 5, 16)$。卷积超参数为：核尺寸 $(Y, X) = (3, 3)$，空洞率 $(d_h, d_w) = (2, 2)$，步长 $(s_h, s_w) = (2, 2)$，零填充 $(p_{h,L}, p_{h,R}, p_{w,L}, p_{w,R}) = (1, 1, 1, 1)$。
1. 计算输出空间尺寸 $(H_o, W_o)$ 及 Implicit GEMM 矩阵维度 $(M, K)$；
2. 追踪上层坐标 $(m_{\text{GEMM}}, k_{\text{GEMM}}) = (5, 67)$ 穿过 Slide 9 的变换 DAG，求出对应的 $(n, h_o, w_o, y, x, c)$、$(h_{\text{ip}}, w_{\text{ip}})$、$(h_i, w_i)$、有效性标志 `is_valid` 以及物理一维偏移 `addr`；
3. 改用 $(m_{\text{GEMM}}, k_{\text{GEMM}}) = (4, 3)$，验证 `Pad` 变换如何触发越界置零。

**解析与推导**：

**第 1 步：计算 $(H_o, W_o)$ 与 $(M, K)$**
代入卷积输出公式：
$$H_o = \left\lfloor \frac{5 + 1 + 1 - 2(3 - 1) - 1}{2} \right\rfloor + 1 = \left\lfloor \frac{2}{2} \right\rfloor + 1 = 2$$
同理 $W_o = 2$。因此：
$$M = N \cdot H_o \cdot W_o = 2 \times 2 \times 2 = 8, \qquad K = Y \cdot X \cdot C = 3 \times 3 \times 16 = 144$$

**第 2 步：追踪 $(m_{\text{GEMM}}, k_{\text{GEMM}}) = (5, 67)$**
- **通过 `[6] Merge(N=2, Ho=2, Wo=2)`**：
  - $w_o = 5 \bmod 2 = 1$
  - $h_o = \lfloor 5 / 2 \rfloor \bmod 2 = 2 \bmod 2 = 0$
  - $n = \lfloor 5 / 4 \rfloor = 1$
  - 验证：$1 \times 4 + 0 \times 2 + 1 = 5$。
- **通过 `[5] Merge(Y=3, X=3, C=16)`**：
  - $c = 67 \bmod 16 = 3$
  - $x = \lfloor 67 / 16 \rfloor \bmod 3 = 4 \bmod 3 = 1$
  - $y = \lfloor 67 / 48 \rfloor = 1$
  - 验证：$1 \times 48 + 1 \times 16 + 3 = 67$。
- **通过 `[3] Embed(dh=2, sh=2)` 与 `[4] Embed(dw=2, sw=2)`**：
  - $h_{\text{ip}} = y \cdot d_h + h_o \cdot s_h = 1 \times 2 + 0 \times 2 = 2$
  - $w_{\text{ip}} = x \cdot d_w + w_o \cdot s_w = 1 \times 2 + 1 \times 2 = 4$
- **通过 `[1] Pad(Hi=5, pL=1, pR=1)` 与 `[2] Pad(Wi=5, pL=1, pR=1)`**：
  - $h_i = h_{\text{ip}} - p_{h,L} = 2 - 1 = 1 \in [0, 5) \implies \text{valid}_h = \text{true}$
  - $w_i = w_{\text{ip}} - p_{w,L} = 4 - 1 = 3 \in [0, 5) \implies \text{valid}_w = \text{true}$
  - 综合有效性：`is_valid = true`。
- **通过 `[0] Embed`（Packed NHWC 地址函数）**：
  $$\text{addr} = ((n \cdot H_i + h_i) \cdot W_i + w_i) \cdot C + c = ((1 \times 5 + 1) \times 5 + 3) \times 16 + 3 = 33 \times 16 + 3 = 531$$

**第 3 步：追踪 $(m_{\text{GEMM}}, k_{\text{GEMM}}) = (4, 3)$**
- $m = 4 \implies (n, h_o, w_o) = (1, 0, 0)$；
- $k = 3 \implies (y, x, c) = (0, 0, 3)$；
- `Embed`：$h_{\text{ip}} = 0 \times 2 + 0 \times 2 = 0$，$w_{\text{ip}} = 0$；
- `Pad`：$h_i = 0 - 1 = -1 \notin [0, 5)$，$w_i = -1 \notin [0, 5)$，触发 `is_valid = false`。在 AMDGPU 上，CK 通过将越界地址重定向或置位 `buffer_load` 越界偏移，由硬件直接返回 `0.0`，全程无显式 `if` 分支发散与零额外显存拷贝。

{% enddetails %}

{% details 练习 2：验证 32-Bank AMD LDS 上 `make_xor_transform` 对 128-bit 向量加载的 Bank 冲突消除 %}

**题目**：
在 AMD CDNA3 的 32-Bank LDS 中存放一块 $16 \times 64$ 的 FP16 张量（行主序，每元素 2 Bytes）。一个 Wave64 中的前 16 个线程（Lane `0..15`）使用 `ds_read_b128`（每次读取 16 Bytes = 8 个 FP16 = 4 个连续 Banks），要求读取逻辑上同一列向量位置 $v = 3$（即每行第 $24..31$ 列元素），分别对应行 $r = 0, 1, \dots, 15$。
1. 若采用朴素行主序存储，这 16 个线程在同一事务中会发生多少路（$k$-way）Bank 冲突？（注：CDNA3 的 `ds_read_b128` 按每 8 个线程 = 32 Banks 的宽度划分为满带宽相位，或者以 16 线程总请求除以单周期 32 Banks 评估理想周期数与实际周期数）；
2. 若使用 `make_xor_transform`：$v' = v \oplus (r \bmod 8)$，请列出 Lane `0..7` 各自访问的起始物理 Bank 编号，证明这 8 个线程构成一个**完全无冲突的 32-Bank 满带宽周期**，并计算相比朴素布局的 LDS 带宽加速比。

**解析与推导**：

**第 1 步：朴素布局的 Bank 冲突分析**
每行长度 $64 \times 2 = 128\text{ Bytes} = 32\text{ Banks}$。
第 $r$ 行、向量块 $v = 3$ 的字节偏移为：
$$\text{byte\_addr}_{\text{naive}}(r, 3) = 128 r + 3 \times 16 = 128 r + 48$$
其对应的 4 个连续 Bank 编号为：
$$\text{banks}_{\text{naive}}(r, 3) = \left(\frac{128 r + 48}{4} + \{0, 1, 2, 3\}\right) \bmod 32 = \{12, 13, 14, 15\}$$
结果与行号 $r$ **完全无关**！
- 单周期 LDS 总带宽为 32 Banks × 4 Bytes = 128 Bytes，恰好容纳 $8$ 条无冲突的 128-bit 读请求（$8 \times 16 = 128\text{ Bytes}$）；
- 理想情况下，16 个线程读 $16 \times 16 = 256\text{ Bytes}$ 仅需 **2 个 LDS 周期**；
- 但在朴素布局下，所有 16 个线程全部挤在相同的 4 个 Banks（`B12–B15`）上，每个周期只能服务 1 个线程，共需 **16 个 LDS 周期**（每 8 线程相位发生 8-way 冲突，整体 **8 倍延迟惩罚**，带宽利用率跌至 $1/8 = 12.5\%$）。

**第 2 步：`make_xor_transform` 后的 Bank 分布证明**
施加 $v' = 3 \oplus (r \bmod 8)$（二进制 `3 = 011_2`），对 Lane `0..7`（$r = 0..7$）：

| Lane ($r$) | $r \bmod 8$（二进制） | $v' = 3 \oplus (r \bmod 8)$ | 访问的 4 个物理 Banks（$4v' \dots 4v'+3$） |
| :--- | :--- | :--- | :--- |
| `0` | `000` | `011` = 3 | `B12, B13, B14, B15` |
| `1` | `001` | `010` = 2 | `B08, B09, B10, B11` |
| `2` | `010` | `001` = 1 | `B04, B05, B06, B07` |
| `3` | `011` | `000` = 0 | `B00, B01, B02, B03` |
| `4` | `100` | `111` = 7 | `B28, B29, B30, B31` |
| `5` | `101` | `110` = 6 | `B24, B25, B26, B27` |
| `6` | `110` | `101` = 5 | `B20, B21, B22, B23` |
| `7` | `111` | `100` = 4 | `B16, B17, B18, B19` |

8 个线程的请求精确无重叠地铺满全部 32 个 Banks（`B00`–`B31`），**0-way Bank 冲突**！Lane `8..15` 同理在第二个周期铺满全部 32 个 Banks。因此 16 个线程的 `ds_read_b128` 仅需 **2 个周期**即可完成，相比朴素布局获得 **8× LDS 吞吐加速**，达到 100% 片上共享内存理论带宽。

{% enddetails %}

{% details 练习 3：MI300X CDNA3 上 ROCm FlashAttention 前向核函数的寄存器配额、LDS 容量与 Roofline 分析 %}

**题目**：
在 AMD Instinct MI300X（单 CU 拥有 64 KB LDS、512 KB VGPR+AGPR 统一寄存器堆；整卡 BF16 稠密峰值算力 $1307\text{ TFLOPS}$，HBM3 峰值带宽 $5.3\text{ TB/s}$）上运行 ROCm CK-Tile FlashAttention 前向核函数。设单头维度 $d = 128$，输入精度 BF16（2 Bytes），累加精度 FP32（4 Bytes），每个 Workgroup（驻留单个 CU）包含 **4 个 Wave64**（共 $256$ 线程），分块尺寸为 $B_r = 128, B_c = 64$，采用 Slide 19 的驻留方案（$Q, P, O$ 驻留寄存器，$K^T, V$ 经 LDS 缓冲）。请计算：
1. 每个线程需要为常驻的 $Q_i$（BF16）、局部 $S_i^{(j)}$（FP32）和常驻累加器 $O_i$（FP32）各消耗多少个 32-bit 寄存器（VGPR/AGPR）？是否在 CDNA3 单 CU 寄存器配额之内？
2. 若在 LDS 中为 $K_j^T$ 与 $V_j$ 复用同一缓冲区（单缓冲，大小 $B_c \times d$ BF16）或采用双缓冲，LDS 占用量各是多少？为何 MI300X 上 $B_c$ 往往比 H100 更敏感？
3. 当序列长度 $N = 8192$ 时，估算单块循环的算术强度（Arithmetic Intensity, FLOP/Byte），并与 MI300X 的硬件 Roofline 拐点比较，判断该核函数是 Compute-Bound 还是 Memory-Bound。

**解析与推导**：

**第 1 步：每线程寄存器（VGPR + AGPR）消耗核算**
Workgroup 总线程数 $T = 4 \times 64 = 256$ 线程。CDNA3 单 CU 拥有 $512\text{ KB} = 131{,}072$ 个 32-bit 寄存器。当单 CU 驻留 1 个 Workgroup（4 Wave64）时，每个线程平均可用高达 $131{,}072 / 256 = \mathbf{512}$ 个 32-bit 寄存器（恰好对应硬件上限 256 VGPR + 256 AGPR！）。

实际张量寄存器占用如下：
- **常驻 $Q_i \in \text{BF16}^{128 \times 128}$**：总字节数 $128 \times 128 \times 2 = 32{,}768\text{ B}$。均分给 256 线程，每线程占用 $32{,}768 / 256 = 128\text{ B} = \mathbf{32\text{ VGPR}}$；
- **常驻累加器 $O_i \in \text{FP32}^{128 \times 128}$**：总字节数 $128 \times 128 \times 4 = 65{,}536\text{ B}$。均分给 256 线程，每线程占用 $65{,}536 / 256 = 256\text{ B} = \mathbf{64\text{ AGPR}}$；
- **局部打分块 $S_i^{(j)} \in \text{FP32}^{128 \times 64}$**：总字节数 $128 \times 64 \times 4 = 32{,}768\text{ B}$。均分给 256 线程，每线程占用 $32{,}768 / 256 = 128\text{ B} = \mathbf{32\text{ AGPR/VGPR}}$（转为 BF16 的 $\tilde{P}_i^{(j)}$ 后仅占 16 VGPR）；
- **合计核心张量寄存器**：约 $32\text{ VGPR} + (64 + 32)\text{ AGPR} = \mathbf{128}$ 个 32-bit 寄存器/线程，加上加载 $K/V$ 的暂存 VGPR 与控制流开销后总计约 160–200 寄存器/线程，**远低于 CDNA3 的 512 寄存器/线程极限**，甚至允许单 CU 驻留 **2 个 Workgroups（8 Wave64）** 以进一步隐藏内存延迟！

**第 2 步：LDS 容量核算与架构瓶颈对比**
单块 $K_j^T$ 或 $V_j$ 的尺寸为 $B_c \times d = 64 \times 128$ BF16：
$$\text{Size}(K_j^T) = 64 \times 128 \times 2\text{ B} = 16\text{ KB}$$
- 若 $K_j^T$ 与 $V_j$ 在时间上复用同一 LDS 缓冲区，单缓冲仅占 **16 KB**；
- 若同时在 LDS 中存放 $K_j^T$ 与 $V_j$（实现 `GEMM0` 与 `GEMM1` 数据搬运重叠），占用 **32 KB**（正好占 64 KB LDS 的 50%，仍允许 2 个 Workgroup 驻留同一 CU）；
- 若将 $B_c$ 翻倍至 $128$ 并同时缓存 $K, V$，LDS 将飙升至 $64\text{ KB}$（占满单 CU 全部 LDS，导致每 CU 只能驻留 1 个 Workgroup 且无法做双缓冲）。这就是为何在 MI300X 上，CK-Tile 将 $Q, P, O$ 彻底保留在寄存器中、且对 $B_c$ 的选择比拥有 228 KB Shared Memory 的 H100 更为敏感。

**第 3 步：Roofline 算术强度分析（$N = 8192$）**
对一个负责 $B_r = 128$ 行输出的 Workgroup，其遍历全部 $T_c = N / B_c = 8192 / 64 = 128$ 块 $K_j, V_j$：
- **总矩阵乘计算量（GEMM0 $QK^T$ + GEMM1 $PV$）**：
  $$\text{FLOPs} = 2 \times (B_r \cdot N \cdot d) + 2 \times (B_r \cdot N \cdot d) = 4 \cdot B_r \cdot N \cdot d = 4 \times 128 \times 8192 \times 128 \approx 5.369 \times 10^8\text{ FLOPs}$$
- **总 HBM3 读写字节数**（读一次 $Q_i$、写一次 $O_i$、流式读取全部 $K, V$，均按 BF16 计）：
  $$\text{Bytes} = 2 \cdot (B_r \cdot d) \times 2 + 2 \cdot (N \cdot d) \times 2 = 4 d (B_r + N) = 4 \times 128 \times (128 + 8192) \approx 4.260 \times 10^6\text{ B}$$
- **算术强度（AI）**：
  $$\text{AI} = \frac{4 B_r N d}{4 d (B_r + N)} = \frac{B_r N}{B_r + N} = \frac{128 \times 8192}{8320} \approx \mathbf{126.0\text{ FLOP/B}}$$
- **对比 MI300X 硬件拐点**：
  MI300X BF16 稠密 Roofline 拐点为 $1307\text{ TFLOPS} / 5.3\text{ TB/s} \approx \mathbf{246.6\text{ FLOP/B}}$。当不计 L2/Infinity Cache 跨 WGP 复用 $K, V$ 时，单 WGP 视角的 $\text{AI} = 126.0 < 246.6$，看似偏 Memory-Bound；但由于多个并发 WGP（处理不同 $Q_i$ 行块）共享同一批 $K, V$，MI300X 庞大的 **256 MB Infinity Cache**（完整 $K+V$ 对单头仅 $2 \times 8192 \times 128 \times 2 = 4\text{ MB}$）能够以极高命中率缓存 $K, V$，将有效 HBM3 流量再削减数倍至十余倍，从而把 ROCm FlashAttention 牢固推入 **MFMA Compute-Bound** 区间！

{% enddetails %}
