本讲由 PyTorch / TorchAO 团队的 **Scott Roy** 主讲，系统剖析面向 **ARM CPU**（覆盖移动端 Snapdragon SoC、Apple Silicon 笔记本与云端 Graviton 处理器）的 **1–8 bit 低比特量化核函数（Low-Bit Kernels）** 设计与工程实现。课程围绕 TorchAO 统一微核框架展开，从仿射量化与整数域点积展开出发，深入解析多线程顶层算子与单线程向量化微核的解耦机制、1–8 bit 通用位打包（Bitpacking）与值打包（Valpacking）内存布局优化、PyTorch 与 ExecuTorch 之间的跨运行时代码复用架构，以及在 Apple M1 Pro 上运行 Llama 3.1 8B 模型的全位宽 Decode 吞吐实测数据。

---

## 1. 导论：端侧 ARM CPU 低比特算子全景

在大语言模型（LLM）向手机、笔记本和边缘终端部署的过程中，ARM 架构 CPU（如 Apple Silicon、Qualcomm Snapdragon 及服务器级 ARM Graviton）是最普遍的计算载体。端侧推理面临两大核心硬件约束：**片外内存容量受限**（移动设备通常仅有 8–16 GB RAM，且需与操作系统及应用共享）与 **内存带宽受限**（Decode 阶段单步自回归生成本质上是访存受限的矩阵-向量乘法 GEMV）。将模型权重压缩至 1–8 bit 并直接在量化域执行计算，是突破端侧内存容量与带宽瓶颈的根本手段。

基于此背景，PyTorch / TorchAO 团队针对 ARM CPU 开发了一套完整的 **1–8 bit 低比特量化算子族**：

- **低比特线性算子（Linear Operators）**：采用 **8-bit 动态量化激活（Dynamic 8-bit Quantized Activations）+ 1–8 bit 低比特量化权重**（如 `Int8DynamicActivationInt4Weight` / `DA8W4` / `A8W4` 及其泛化至 1–8 bit 的 `DA8Wx` 组合；同时也支撑 `Int4WeightOnly` 等低比特权重存储范式）。
- **低比特嵌入算子（Embedding Operators）**：采用 **1–8 bit 低比特量化权重**，显著压缩大词表模型（如 Llama 3 128K 词表）的 Embedding 表内存占用。

这套算子在工程设计上全面打通了 PyTorch 生态的所有执行表面（Surfaces）：

- **PyTorch Eager 模式**：即插即用的动态图执行与调试；
- **`torch.compile`**：通过 TorchInductor 图编译与算子融合降低 Python 调度开销；
- **AOTI（AOTInductor）**：提前编译为无 Python 依赖的本地共享库；
- **ExecuTorch**：面向移动端与嵌入式设备的超轻量级端侧推理运行时。

目前上述低比特算子均已集成并在 **`torchchat`** 与 **`ExecuTorch`** 中开箱可用。

---

## 2. 仿射量化与量化域点积推导

### 2.1 分组仿射量化（Groupwise Affine Quantization）

在仿射量化中，我们将一组（Group）FP32 浮点数权重 $w_1, \dots, w_n$ 压缩表示为：
- $x$-bit 量化整数 $q_1, \dots, q_n$（$x \in \{1, 2, \dots, 8\}$）；
- 一个 FP32 缩放因子（Scale）$s$；
- 一个可选的 $x$-bit 整数零点（Zero-point）$z$。

反量化还原公式分为两种模式：

- **非对称量化（带零点，with zero）**：

$$w_i = s \cdot (q_i - z)$$

- **对称量化（无零点，without zero）**：

$$w_i = s \cdot q_i$$

**原课件数值示例（Slide 3）**：将 4 个 FP32 权重组成的向量 $[-6.6,\; -2.2,\; 1.1,\; -1.1]^T$ 量化为缩放因子 $s = 1.1$、零点 $z = 2$ 及低比特整数向量 $[-4,\; 0,\; 3,\; 1]^T$：

$$\begin{bmatrix} -6.6 \\ -2.2 \\ 1.1 \\ -1.1 \end{bmatrix} = 1.1 \times \left( \begin{bmatrix} -4 \\ 0 \\ 3 \\ 1 \end{bmatrix} - 2 \right)$$

逐项验证可得：
- $1.1 \times (-4 - 2) = -6.6$
- $1.1 \times (0 - 2) = -2.2$
- $1.1 \times (3 - 2) = 1.1$
- $1.1 \times (1 - 2) = -1.1$

**核心动机**：低比特算子直接在量化域（Quantized Domain）内存储和搬运权重，仅在寄存器计算边界进行轻量解包与整数运算，从而大幅削减内存占用与 DRAM 流量。

### 2.2 量化域点积的代数展开（Quantized Dot Product）

FP32 域中激活向量 $v^a \in \mathbb{R}^k$ 与权重向量 $v^w \in \mathbb{R}^k$ 之间的内积，可以完全等价地转化为整数域（`intx` / `int8`）上的整数点积与零点修正项组合。

设激活向量按整行（per-token / per-row）动态量化为 8-bit 整数 $q_i^a$，共享缩放因子 $s^a$ 与零点 $z^a$，即 $v_i^a = s^a (q_i^a - z^a)$；权重向量沿内积维 $k$ 划分为 $G$ 个分组（映射函数 $g(i) \in \{1, \dots, G\}$ 指示第 $i$ 个元素所属的组），第 $g$ 组共享权重缩放因子 $s_g^w$ 与权重零点 $z_g^w$，即 $v_i^w = s_g^w (q_i^w - z_g^w)$。则点积展开为（Slide 4 完整推导）：

$$v^a \cdot v^w = \sum_{i=1}^{k} v_i^a v_i^w$$

$$= \sum_{g=1}^{G} \sum_{i : g(i) = g} v_i^a v_i^w$$

$$= \sum_{g=1}^{G} s^a s_g^w \sum_{i : g(i) = g} \left[ q_i^a q_i^w - q_i^a z_g^w - z^a q_i^w + z^a z_g^w \right]$$

$$= \sum_{g=1}^{G} s^a s_g^w \left[ \left( \sum_{i : g(i) = g} q_i^a q_i^w \right) - z_g^w \left( \sum_{i : g(i) = g} q_i^a \right) - z^a \left( \sum_{i : g(i) = g} q_i^w \right) + g_{\text{size}}\, z^a z_g^w \right]$$

> **记号说明**：原课件 Slide 4 最后一项写作 $+ G z^a z_g^w$，此处为避免与外层求和上限（分组数量 $G$）混淆，写作 $g_{\text{size}} = |\{i : g(i) = g\}| = k / G$（即每个量化分组包含的元素个数，常见取值为 32、64、128 或 256）。

这一展开在微核硬件实现中具有决定性意义：

1. **核心整数点积项** $\sum_{i:g(i)=g} q_i^a q_i^w$：完全在整数域执行，可直接映射到 ARM NEON 的 `SDOT` / `UDOT` 或 `I8MM` `SMMLA` 硬件指令，并在 INT32 累加器中安全累加，无需在最内层循环做浮点反量化乘法；
2. **激活分组和项** $\sum_{i:g(i)=g} q_i^a$：仅依赖激活，在动态量化激活阶段（`prepare_activation_data`）即可顺带统计并复用至所有 $N$ 个输出通道；
3. **权重分组和项** $\sum_{i:g(i)=g} q_i^w$ 与 **常数偏置项** $g_{\text{size}} z^a z_g^w$：$\sum q_i^w$ 仅依赖静态权重，可在离线权重打包阶段（`prepare_weight_data`）预计算完毕；若采用对称权重（$z_g^w = 0$），则第二项与第四项直接归零，进一步削减外层修正开销。

---

## 3. 分层算子设计与 `ukernel_config` 接口

为了在保持顶层框架统一的同时充分释放不同 ARM 芯片与第三方硬件库的极限性能，TorchAO 采用了**两级解耦的算子架构**（Slide 5）：

- **顶层（Top-level）：多线程线性算子**
  - 负责将全局矩阵乘法 $(M \times K) \times (K \times N) \to (M \times N)$ 划分为宏观分块（Macro-tiles）：激活按 $m_c \times K$ 切分，权重按 $K \times n_c$ 切分，每个线程独立负责一块 $m_c \times n_c$ 输出子矩阵的计算。
  - 顶层算子对底层单线程微核的具体 ISA 实现完全无感知（agnostic），从而允许**第三方硬件厂商（如 ARM KleidiAI 等）无缝替换自己的底层微核**。
- **底层（Bottom-level）：单线程向量化微核**
  - 在单个线程分配到的 $(m_c \times K) \times (K \times n_c)$ 块内，进一步按寄存器容量划分为微条带（Micro-panels）：$m_r \times K$ 与 $K \times n_r$，每次迭代在向量寄存器内完整累加一个 $m_r \times n_r$ 的输出微块（Micro-tile），兼顾 L1/L2 缓存局部性与寄存器数据复用。

```text
Top-level (多线程算子 · L2 缓存与多核任务切分)
  Activations [M x K]          Weights [K x N]              Output [M x N]
  +-------------------+        +---+---+---+---+            +---+---+---+---+
  |                   |        |   |   | K |   |            |   |   |   |   |
  +-------------------+        |   |   | x |   |            +---+---+---+---+
  |     mc x K        |   X    |   |   |nc |   |     =      |   |   |mcx|   |
  +-------------------+        |   |   |   |   |            |   |   |nc |   |
  |                   |        |   |   |   |   |            +---+---+---+---+
  +-------------------+        +---+---+---+---+                      |
                                                                      v
Bottom-level (单线程向量化微核 · L1 缓存与 NEON 寄存器分块)
  Activations [mc x K]         Weights [K x nc]             Output [mc x nc]
  +-------------------+        +---+---+---+---+            +---+---+---+---+
  |     mr x K        |   X    |   |K x|   |   |     =      |   |mrx|   |   |
  +-------------------+        |   |nr |   |   |            |   |nr |   |   |
  |                   |        +---+---+---+---+            +---+---+---+---+
  +-------------------+
```

### `ukernel_config` 接口契约

顶层算子与底层微核之间的唯一边界由结构体 `ukernel_config` 定义，它显式暴露了三类核心函数指针（以及对应的分块参数如 $m_r, n_r$、对齐要求等）：

```cpp
// TorchAO 低比特线性算子 ukernel_config 核心接口抽象示意
struct ukernel_config {
  // 1. 准备激活数据：动态量化 FP32/BF16 -> INT8，按微核布局打包并预计算激活分组和
  prepare_activation_data_fn prepare_activation_data;

  // 2. 准备权重数据：离线/加载期执行位打包（Bitpacking）、值打包（Valpacking）
  //    并预计算权重分组和 sum(q_w) 与折叠参数
  prepare_weight_data_fn prepare_weight_data;

  // 3. 执行单线程向量化计算微核：消费打包后的激活与权重，输出 mr x nr 结果块
  kernel_fn kernel;

  // 微核分块尺寸与对齐元信息
  int mr;
  int nr;
  int kr;
};
```

通过这一抽象，无论是自研通用低比特微核，还是外部高度汇编优化的厂商库（如 ARM KleidiAI），只需实现上述三个函数指针并注册对应的 `ukernel_config`，即可直接获得多线程调度、PyTorch Eager / `torch.compile` / AOTI 与 ExecuTorch 全链路支持。

---

## 4. 通用 1–8 bit ARM GEMV 微核架构

作为该算子框架的首个落地范例，团队为 ARM CPU 实现了一套**通用 1–8 bit GEMV 微核**（Slide 6），专门针对 LLM 自回归解码（Decode，$M = 1$）场景，支持任意 1 至 8 bit 的权重量化位宽。

该通用架构的关键设计原则是**将“位解包（Bit-unpacking）”与“整数矩阵乘（INT8 Matmul）”正交解耦**：

```text
                      +-----------------------------------------------+
                      |  可插拔替换不同的矩阵乘微核                     |
                      | （目前已实现 24 个 ARM GEMV 微核变体：          |
                      |   按 tile 尺寸 mr/nr、是否含权重零点等维度特化） |
                      +-----------------------+-----------------------+
                                              | (Swap in)
                                              v
  [ int8 activations ] -------------------> +-------------------+
                                            | int8 matmul kernel| ---> [ FP32 output ]
  [ int3 weights ] -> +------------------+  | (NEON SDOT / UDOT |
                      | int3 -> int8     |->|  / I8MM 等)       |
                      | unpack (寄存器内) |  +-------------------+
                      +------------------+
                               ^
                               | (Swap in)
                      +--------+--------------------------------------+
                      |  可插拔替换不同的位打包/解包例程                |
                      | （目前已实现覆盖 1-8 bit 的 ARM NEON 向量化例程）|
                      +-----------------------------------------------+
```

这一正交组合（Cartesian Product）避免了“位宽 $\times$ 微核配置”的代码爆炸问题：

1. **位解包层（Bitpacking / Unpacking Routines）**：团队已实现全部 **1–8 bit** 的 ARM NEON 向量化位打包与寄存器内解包例程。低比特权重（例如 `int3` 或 `int4`）以紧凑字节流从 DRAM 加载到向量寄存器后，在寄存器内直接被解包还原为 `int8` 向量，**绝不将解包后的 `int8` 权重写回主存**。
2. **整数点积计算层（INT8 Matmul Kernels）**：目前已实现 **24 个 ARM GEMV 微核变体**，按以下维度组合特化：
   - 微核分块尺寸（Tile Size，如不同的 $n_r$ 列数以适配不同寄存器压力与通道维度）；
   - 是否包含权重零点（With weight zeros vs Without weight zeros，无零点时跳过激活分组和的乘减修正）；
   - 底层 ARM SIMD 指令集特性（如 ARMv8.2 `SDOT` / `UDOT` 点积扩展，及面向更高吞吐的 `I8MM` / `SMMLA`）。

---

## 5. 位打包（Bitpacking）设计：3-bit 案例与 1.60× 解包加速

对于 2-bit、4-bit 或 8-bit 等 2 的幂次位宽，每个字节恰好容纳整数个权重（4 个 2-bit 或 2 个 4-bit），只需简单的掩码（`AND`）与移位（`SHIFT`）即可完成无分支向量化解包。但对于 **3-bit、5-bit、6-bit、7-bit** 等非 2 次幂位宽，数据会跨越字节边界，**位打包格式的设计直接决定了 SIMD 解包所需的位运算指令数与流水线吞吐**。

Slide 7 以 **将 8 个 3-bit 权重（$v_0, v_1, v_2, v_3, v_4, v_5, v_6, v_7$，共 24 bit）打包进 3 个字节** 为例，对比了两种完全不同的位布局方案：

### Format 1 vs Format 2 逐比特布局对比

记 8 个 3-bit 值为 $v_0, v_1, v_2, v_3, v_4, v_5, v_6, v_7$（每个值有 3 个比特）。

**Format 1（按 1-bit + 2-bit 平面拆分）**：
将所有 8 个值统一拆为 1-bit 部分（集中塞入 Byte 0）和 2-bit 部分（每字节放 4 个值的 2-bit，占 Byte 1 和 Byte 2）：

```text
Format 1 (3 Bytes = 24 bits)
Bit位置:   7    6    5    4    3    2    1    0
Byte 0 : [ v0 | v1 | v2 | v3 | v4 | v5 | v6 | v7 ]  <-- 8个值各出 1 bit
Byte 1 : [   v0   |   v1   |   v2   |   v3   ]      <-- v0..v3 各出 2 bit
Byte 2 : [   v4   |   v5   |   v6   |   v7   ]      <-- v4..v7 各出 2 bit
```

由于**全部 8 个值**都被拆散在两个不同的字节中，解包时每一个值都必须经过移位、掩码提取两段碎片后再执行 `OR` 拼接，导致高达 **8 次 `OR`、15 次 `AND` 和 13 次 `SHIFT`**。

**Format 2（尽可能保留完整 3-bit 值，仅拆分余数项）**：
利用“每个 8-bit 字节可以完整容纳 2 个 3-bit 值（占 6 bit）并剩余 2 bit 空隙”的算术特性，将 $v_0, v_1, v_2, v_3, v_4, v_5$ **完整连续地**放入 3 个字节的低 6 位，仅将最后 2 个值 $v_6, v_7$ 拆散并填充到 3 个字节剩余的高 2 位空隙中：

```text
Format 2 (3 Bytes = 24 bits)
Bit位置:   7    6    5    4    3    2    1    0
Byte 0 : [ v6[2:1] |    v0[2:0]    |    v1[2:0]    ]  <-- v0, v1 完整连续; v6 高2位
Byte 1 : [ v7[2:1] |    v2[2:0]    |    v3[2:0]    ]  <-- v2, v3 完整连续; v7 高2位
Byte 2 : [v6[0]|v7[0]|   v4[2:0]   |    v5[2:0]    ]  <-- v4, v5 完整连续; v6, v7 低1位
```

在 Format 2 中，前 6 个值（$v_0 \dots v_5$）**完全不跨字节边界**，解包它们只需简单的掩码与右移，零 `OR` 拼接；只有 $v_6$ 和 $v_7$ 需要各执行 1 次 `OR` 合并。

### 指令数与实测性能对比（Slide 7 原始数据）

| 指标 | Format 1（全拆分） | Format 2（局部完整 + 碎片填缝） | 降幅 / 加速比 |
| --- | ---: | ---: | ---: |
| `SHIFT` 指令数 | 13 | **7** | -46.2% |
| `AND` 指令数 | 15 | **10** | -33.3% |
| `OR` 指令数 | 8 | **2** | **-75.0%** |
| 总位运算指令数 | 36 | **19** | **-47.2%** |
| 解包微基准速度 | 1.00× | **1.60×** | **+60% 解包提速** |
| 端到端 LLM Decode 吞吐 | 1.00× | **1.23×** | **+23% 端到端提速** |

这一实验结果有力地说明：即便在普遍被认为是“纯访存受限”的 LLM Decode 阶段，当权重量化至 3-bit 以下、访存字节数大幅压缩后，低效的位解包指令流仍会严重挤占 CPU 发射槽并拖慢端到端解码速度；通过贴合 SIMD 字节对齐的打包设计，即可带来 **1.23× 的端到端真实收益**。

---

## 6. 值打包（Valpacking）：面向 SIMD 消费顺序的内存重排

除了单个权重在比特级如何打包（Bitpacking），权重矩阵在内存中的宏观元素排列顺序——即 **值打包（Valpacking）**——同样决定了缓存利用率与向量加载效率（Slide 11）。

传统的行主序（Row-major）或列主序（Column-major）存储与 ARM NEON 点积微核的访存模式并不匹配：若权重按行主序存储，同时计算 $n_r$ 列输出时每次沿 $K$ 维前进一步都会产生大跨步（Stride = $N$）访存，破坏空间局部性；若按纯列主序存储，同时读取 $n_r$ 列又会分散在 $n_r$ 条不连续的缓存行流中。

Slide 11 给出了 **Valpacking** 的核心工作机制（以每次处理 2 列权重 $n_r = 2$、每组点积长度为 4 个元素匹配 ARM `SDOT` 通道宽度为例）：

```text
Activations (1 x 8)              Weights (8 x 4，逻辑视图)               Out (1 x 4)
+---+---+---+---+---+---+---+---+   Col0  Col1  Col2  Col3             +----+----+----+----+
| B | B | B | B | O | O | O | O |   +-----+-----+-----+-----+          | c0 | c1 | c2 | c3 |
+---+---+---+---+---+---+---+---+   |  B  |  B  |     |     |  k=0     +----+----+----+----+
  k=0..3 (蓝)     k=4..7 (橙)       |  B  |  B  |     |     |  k=1       ^    ^
                                    |  B  |  B  |     |     |  k=2       |    |
                                    |  B  |  B  |     |     |  k=3     由蓝色点积 + 橙色点积
                                    +-----+-----+-----+-----+          共同累加得到 Col0, Col1
                                    |  O  |  O  |     |     |  k=4
                                    |  O  |  O  |     |     |  k=5
                                    |  O  |  O  |     |     |  k=6
                                    |  O  |  O  |     |     |  k=7
                                    +-----+-----+-----+-----+

物理内存连续布局（既非行主序，也非列主序）：
[ 8 个蓝色权重 (Col0[0..3], Col1[0..3]) 连续存放 ] -> [ 8 个橙色权重 (Col0[4..7], Col1[4..7]) 连续存放 ] -> [ 下一对列 Col2, Col3 ... ]
```

针对每 2 列权重，微核内循环按以下 4 步顺序执行：

1. **加载 4 个蓝色激活与 8 个蓝色权重**（8 个蓝色权重在物理内存中完全连续存放，单次顺序向量加载即可读入，且 4 个蓝色激活被复用于这 2 列的计算）；
2. **计算 2 个蓝色点积**（分别贡献给 `Col0` 和 `Col1` 的累加器）；
3. **加载 4 个橙色激活与 8 个橙色权重**（紧邻蓝色权重之后的连续内存块，完美触发 CPU 硬件顺序预取器）；
4. **计算 2 个橙色点积**（继续累加至 `Col0` 和 `Col1` 的同一对输出累加器中）。

Valpacking 在模型初始化/权重准备阶段（`prepare_weight_data`）离线完成，使得推理热路径中的权重读取完全退化为**单流、零跨步、高预取命中率的顺序流式访存**，同时让每份从缓存载入的激活数据在寄存器内复用于 $n_r$ 个输出通道。

---

## 7. 性能基准：Apple M1 Pro 上的 Llama 3.1 8B 端侧 Decode

Slide 8 给出了在真实消费级 ARM 平台上的全位宽端到端 LLM 推理性能实测数据：

- **测试模型**：Llama 3.1 8B（自回归 Decode 阶段）
- **测试工具**：`torchchat`
- **硬件配置**：Apple M1 Mac Pro（8 个性能核 P-cores + 2 个能效核 E-cores，32 GB 统一内存）
- **线程配置**：**6 线程**（主动避开 2 个低速能效核并保留系统冗余，防止异构核负载不均造成的屏障拖尾）

### 1-bit 至 7-bit 完整实测数据表（Slide 8）

| 权重位宽 $x$ (bits) | `torch.compile` Decode 速度 (tokens/sec) | `ExecuTorch` Decode 速度 (tokens/sec) | ExecuTorch `.pte` 模型体积 (GiB) | 推算有效权重读取带宽 (`torch.compile`, GiB/s) |
| ---: | ---: | ---: | ---: | ---: |
| **1** | 24.18 | 17.86 | 1.46 | 35.3 |
| **2** | **27.02** | 19.65 | 2.46 | 66.5 |
| **3** | 21.01 | **22.25** | 3.46 | 72.7 |
| **4** | 19.51 | 19.47 | 4.47 | **87.2** |
| **5** | 14.78 | 16.34 | 5.47 | 80.8 |
| **6** | 12.80 | 13.61 | 6.47 | 82.8 |
| **7** | 8.16 | 11.73 | 7.48 | 61.0 |

### 关键实验现象解析

1. **模型体积随位宽线性缩放**：权重位宽每增加 1 bit，Llama 3.1 8B 的 ExecuTorch `.pte` 文件体积精确增加约 **1.00 GiB**（从 1.46 GiB 线性增至 7.48 GiB；约 0.46 GiB 为非量化或较高精度保留层、量化元数据及运行时结构开销）。
2. **3-bit 至 7-bit 的带宽主导规律**：在 3–6 bit 区间内，系统呈现典型的访存带宽受限特征，4-bit 下 `torch.compile`（19.51 tok/s）与 `ExecuTorch`（19.47 tok/s）吞吐几乎完全一致，6 个 CPU 线程实现了约 **87.2 GiB/s（约 93.6 GB/s）** 的端到端有效权重吞吐。
3. **极低位宽（1-bit / 2-bit）的拐点现象**：
   - 在 `torch.compile` 中，**2-bit（27.02 tok/s）反超 1-bit（24.18 tok/s）**；
   - 在 `ExecuTorch` 中，**3-bit（22.25 tok/s）反超 2-bit（19.65 tok/s）与 1-bit（17.86 tok/s）**。
   - 原因在于当权重带宽压力降至极低水平后，非量化算子开销（注意力 KV Cache 访存、RoPE、RMSNorm、动态激活量化）、位解包指令吞吐及运行时框架调度延迟取代权重 DRAM 带宽成为新的主导瓶颈。
4. **ExecuTorch 与 `torch.compile` 的互补表现**：在 3–7 bit 区间，轻量级 C++ 运行时 `ExecuTorch` 的解码速度普遍持平甚至优于 `torch.compile`（例如 7-bit 下 11.73 vs 8.16 tok/s），验证了底层共享微核在纯端侧部署中的高效率。

---

## 8. 跨 PyTorch 与 ExecuTorch 的代码共享工程架构

在实际工程落地中，团队希望在 **PyTorch（桌面/服务端）** 与 **ExecuTorch（移动端/嵌入式）** 之间复用同一套低比特核心代码，避免双份维护带来的性能漂移与 Bug。然而，两大框架在基础设施层面存在三项根本差异（Slide 9）：

1. **算子注册机制不同**（`TORCH_LIBRARY` vs ExecuTorch 静态/便携算子注册）；
2. **张量数据结构不同**（`at::Tensor` vs `executorch::aten::Tensor`）；
3. **多线程并行运行时不同**（ATen OpenMP / pthread 线程池 vs ExecuTorch 轻量线程池）。

团队采用了一套极其简洁的三层解耦方案彻底解决该问题：

- **裸指针微核（Raw-pointer Kernels）**：所有底层位解包与矩阵计算微核全部使用 C/C++ **原始裸指针**（`const uint8_t*`, `const int8_t*`, `float*` 等）和纯标量尺寸参数实现，完全不引入任何 PyTorch 或 ExecuTorch 张量头文件。
- **纯头文件共享顶层算子（Header-only Linear Operator）**：将包含 `ukernel_config` 调度与多核分块的顶层线性算子逻辑写入共享头文件，再由各自独立的 PyTorch 算子注册代码与 ExecuTorch 算子注册代码分别 `#include` 并完成张量元信息提取与裸指针透传。
- **编译期多态并行原语（`torchao::parallel_1d`）**：为屏蔽多线程运行时差异，引入了统一的 1D 并行抽象 `torchao::parallel_1d`，依据**编译期标志（Compile-time flags）**零开销静态编译为：
  - PyTorch 构建目标下的 `at::parallel_for`；
  - ExecuTorch 构建目标下的 **ExecuTorch Threadpool** 调度调用。

```cpp
// 概念示意：编译期切换多线程后端的 torchao::parallel_1d
namespace torchao {
template <typename Func>
inline void parallel_1d(int64_t begin, int64_t end, const Func& f) {
#if defined(TORCHAO_USE_ATEN_PARALLEL)
  at::parallel_for(begin, end, /*grain_size=*/1, f);
#elif defined(TORCHAO_USE_EXECUTORCH_THREADPOOL)
  executorch_threadpool_parallel_1d(begin, end, f);
#else
  f(begin, end); // 单线程回退
#endif
}
} // namespace torchao
```

---

## 9. 后续演进方向与生态路线图

在课程最后（Slide 10），Scott Roy 勾勒了 TorchAO 低比特算子库的五大演进方向：

1. **扩展至更多 CPU ISA 与端侧加速器**：将当前 ARM CPU 架构拓展至 **x86 CPU**（利用 AVX2 / AVX-512 VNNI 等指令）以及 **Apple Metal** GPU 加速器。
2. **ARM CPU 通用低比特 GEMM 内核**：直接复用现有通用 GEMV 内核的 1–8 bit 向量化位打包例程，构建面向大 $M$ 维度（LLM Prefill 阶段、多并发 Batch 推理）的通用低比特 **GEMM** 微核（结合 ARM `I8MM` `SMMLA` 与未来 `SVE` / `SME` 矩阵扩展指令）。
3. **基于查找表（LUT）的量化方案内核**：支持非均匀量化与码本（Codebook）量化方案（如 NF4、向量量化等），利用 ARM NEON `vqtbl1q_s8` 等寄存器查表指令实现无分支高速反量化。
4. **集成第三方高性能微核库（如 ARM KleidiAI）**：借助既有的 `ukernel_config` 抽象边界，将 ARM 官方深度调优的 **KleidiAI** 微核库无缝接入 TorchAO 算子框架，实现社区通用内核与硬件原厂极致内核的协同。
5. **更智能的运行时 `ukernel_config` 自动调度**：在运行时根据目标设备的 **CPU ISA 能力探测**（如是否支持 `DotProd`、`I8MM`、`SME`）、**权重打包格式** 以及 **输入激活张量形状**（如 $M=1$ 选 GEMV，$M>1$ 选 GEMM 对应最优 $m_r \times n_r$），自动选择延迟最低的微核配置。
