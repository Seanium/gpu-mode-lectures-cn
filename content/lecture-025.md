本讲由 AMD Composable Kernel 团队代表 **Haocong Wang** 主讲（课件致谢 **Chao Liu**，演讲日期：2024 年 7 月 20 日），系统阐述了 AMD ROCm 生态的核心高性能算子模板库 **Composable Kernel（CK）** 及其新一代 **CK-Tile** 编程范式。课程从现代 AI GPU（以 AMD Instinct MI300 系列 CDNA3 架构为例）的硬件复杂性出发，依次剖析了 CK 的四层模板架构、**张量坐标变换原语（Coordinate Transformation Primitives）**、**Tile 级编程模型（Tile Programming）**、**Pipeline/Policy 分离式核函数定制机制**，以及 **ROCm Flash-Attention** 的片上存储映射与生产生态落地。

> **原始课程资源（来自 `upstream/lecture_025/README.md`）**
> - **主讲人**：Haocong Wang（AMD Composable Kernel Team，Courtesy: Chao Liu） · **日期**：2024 年 7 月 20 日
> - **演讲视频**：[YouTube — GPU MODE Lecture 25: Speaking Composable Kernel](https://youtu.be/-732zELVbpU?si=0VQpIBJM2Ml8Cf6c)
> - **开源仓库**：[ROCm/composable_kernel](https://github.com/ROCm/composable_kernel)
> - **原始幻灯片**：`AMD_ROCm_Speaking_Composable_Kernel_July_20_2024.pdf`（共 24 页）
> - **课堂演示源码**：[flash_attention_fwd_impl.hpp (`ck_tile_toy/example/91_tile_program`)](https://github.com/ROCm/composable_kernel/blob/ck_tile_toy/example/91_tile_program/flash_attention_fwd_impl.hpp)

---

## 1. 课程议程与背景：为何榨干 GPU 算力如此困难（Slides 1–4）

演讲围绕四个核心议题展开（Slide 2）：
1. **高 GPU 利用率的工程挑战（High GPU utilization is Challenging）**；
2. **Composable Kernel（CK）核心设计哲学与抽象体系**；
3. **基于 Pipeline 与 Policy 的核函数定制机制（Kernel customization）**；
4. **ROCm Flash-Attention 架构解析与生态影响（Impact）**。

### 1.1 AMD MI300 系列处理器微架构总览（Slide 3）

幻灯片第 3 页给出了 **AMD Instinct MI300 Series Processor** 的完整硬件系统框图，直观揭示了在现代 CDNA 架构 GPU 上编写高利用率算子所需面对的底层硬件层次：

```text
+-----------------------+       MMIO ACCESS
|       Host CPU        |------------------------+
| Host Application      |                        |
| Compute Driver        |                        v
+-----------+-----------+    +------------------------------------------------------------------------+
            |                |                        MI300 Series Processor                          |
            v                |                                                                        |
+-----------------------+    |  +----+  +-----------+  +---------------+     +---------------------+  |
|     System Memory     |<-->|  |    |  |           |->|Command        |---->| Ultra-Threaded      |  |
| - Commands            |    |  |    |  |           |  |Processors     |     | Dispatch Processor  |  |
| - Instructions/Consts |    |  |    |  |  L2 RW    |  +---------------+     +----------+----------+  |
| - Inputs & Outputs    |    |  |DMAs|  |  Cache    |        ^                          |             |
+-----------------------+    |  |    |  |           |        |        +-----------------+----------+  |
                             |  | &  |  +-----+-----+        |        |                 |          |  |
+-----------------------+    |  |Mem |        |              |        v                 v          v  |
|    Device Memory *    |<-->|  |Ctrl|  +-----+-----+  +-----+-------------------------------------+  |
| - Commands            |    |  |    |  |  L1 RW    |  | +---------------------------------------+ |  |
| - Instructions/Consts |    |  |    |  |  Cache    |  | | Compute Unit (CU)                     | |  |
| - Inputs & Outputs    |    |  |    |  |           |  | | [LDS] [vGPR/vALU]x4 [sGPR/sALU] [PC]  | |  |
| - Return Buffers      |    |  |    |  +-----+-----+  | +---------------------------------------+ |  |
| - Private Data        |    |  |    |        |        | | Compute Unit (CU)  ...   [DPP Array]  | |  |
+-----------------------+    |  |    |  +-----+-----+  | | [LDS] [vGPR/vALU]x4 [sGPR/sALU] [PC]  | |  |
                             |  |    |  |Global Wave|  | +---------------------------------------+ |  |
                             |  |    |  |   Sync    |  | +------------------+  +-----------------+ |  |
                             |  |    |  +-----------+  | |  Constant Cache  |  |Instruction Cache| |  |
                             |  +----+                 | +------------------+  +-----------------+ |  |
                             +------------------------------------------------------------------------+
```

从微架构视角拆解，AMD CDNA（计算数据中心架构，如 MI250/MI300）与 RDNA（图形/计算架构）的核心执行资源包括：
- **计算单元（Compute Unit, CU）与工作组处理器（Workgroup Processor, WGP）**：每个 CU 内含 4 个独立 SIMD 执行单元，调度宽度为 **Wavefront 64**（CDNA 系列固定为 64 线程一个 Wavefront；RDNA 系列支持 Wave32/Wave64）。在 RDNA 及部分统一文档语境中也以 **WGP** 组织成对 CU 并共享片上资源。
- **多类型寄存器文件**：
  - **VGPR（Vector General Purpose Registers）**：每个线程独享的 32-bit 向量寄存器，供给 VALU（向量算术逻辑单元）与矩阵指令；
  - **AGPR（Accumulator General Purpose Registers）**：CDNA 架构专设的累加器寄存器文件，直接为矩阵核心累加器提供高带宽存储，缓解 VGPR 压力；
  - **SGPR（Scalar General Purpose Registers）**：整个 Wavefront 共享的标量寄存器，供给 SALU（标量 ALU）处理循环变量、基址指针与统一控制流。
- **异构计算单元**：除了常规 **VALU**（Vector ALU）与 **SALU**（Scalar ALU）外，还包含用于 Wavefront 内跨 Lane 数据交换的 **DPP（Data Parallel Primitives）阵列**，以及承担低精度矩阵乘累加（GEMM）核心算力的 **Matrix Cores（MFMA / XDLOPS 指令引擎）**。
- **多级存储层次**：片外高带宽显存（Global Memory / HBM）→ 芯片级 **L2 RW Cache** → CU 级 **L1 RW Cache** → 软件显式管理的片上共享内存 **LDS（Local Data Share）** → 寄存器文件（VGPR / AGPR / SGPR），辅以只读 **Constant Cache** 与 **Instruction Cache**，以及 **Global Wave Sync** 与 **Ultra-Threaded Dispatch Processor**。

### 1.2 将自定义 AI 负载映射到 GPU 的三大核心挑战（Slide 4）

将不断演进的自定义 AI 算子高效映射到上述硬件，面临三方面根本性挑战：

1. **GPU 编程模型的高度复杂性（Complexity of GPU programming model）**：
   - 复杂的存储层次：Global Memory、Shared Memory（LDS）、Register File（VGPR/AGPR/SGPR）及多级缓存（L1/L2/Infinity Cache）；
   - 多样化的计算单元：VALU、DPP、Matrix Cores（MFMA）各有严苛的指令吞吐、数据排布与延迟隐藏约束；
   - 硬件架构快速迭代：每一代芯片（CDNA1 → CDNA2 → CDNA3 / RDNA3）的指令、带宽比与片上容量都在变化，普通开发者极难持续手工调优并榨干硬件峰值性能。
2. **高度可定制化的机器学习算法（Highly customizable algorithms）**：
   - CNN 等算子涉及高维张量、非规则图像尺寸与复杂的多维索引映射（步长、空洞、填充、分组）；
   - 融合算子（Fused Kernels），典型如 **Flash-Attention**，需要在单个核函数内部无缝串联多个矩阵乘、归约（`rowmax`/`rowsum`）、逐元素变换与在线数值重缩放；
   - 机器学习算法快速演进，催生了大量非标准定制算子需求。
3. **开发者生产力瓶颈（Developer productivity）**：
   - 开发者迫切需要一套既支持快速原型迭代与自定义扩展，又能在 GPU 上交付厂商级（Vendor-optimized）极限性能的编程基础设施。

---

## 2. Composable Kernel（CK）架构与设计哲学（Slides 5–7）

### 2.1 四层倒金字塔软件架构（Slide 5）

Composable Kernel 通过严格分层的 C++ 模板体系，在**硬件可移植性（Hardware Portability）**、**算子可扩展性（Operator Extendability）**与**极限性能挖掘（Extract More Performance）**之间建立清晰的职责边界：

| 层级（自顶向下） | 模块名称 | 硬件依赖性 | 核心能力与定位 | 面向用户角色 |
| :--- | :--- | :--- | :--- | :--- |
| **Layer 1（顶层）** | **Client APIs** | Hardware Independent | 提供预编译高性能核函数的 C++ API 及（规划中的）Python API | ML 系统专家（ML System Experts） |
| **Layer 2** | **Instantiated Kernels and Invokers** | Hardware Independent | 实例化任意逐点激活/归约函数、任意数据类型（FP16/BF16/FP8/INT8/FP32）、任意张量内存布局 | ML 系统专家 & ML 内核专家 |
| **Layer 3** | **Templated Kernels and Invokers** | Mostly Hardware Independent | 融合与非融合 ML 核函数模板（`Conv`/`GEMM`/`Reduction`、`Attention`、`GEMM/Conv + GEMM/Conv` 等） | ML 系统专家 & ML 内核专家 |
| **Layer 4（底层）** | **Templated Tile Operators** | Hardware Dependent | 最基础的 Tile 级模板算子原语（Tile 级 `GEMM` / `Reduction` / `Data Transfer`），直接对接底层硬件指令（MFMA、向量访存、LDS） | ML 内核专家（ML Kernel Experts） |

越往底层走，代码越贴近特定 AMDGPU 微架构以榨取更高性能；越往顶层走，接口越具硬件无关性与算子组合灵活性。

### 2.2 核心设计哲学（Slide 6）

CK 的设计遵循三大核心原则（**3P 范式：Performance, Productivity & Portability**）：
- **系统化与自完备（Systematic & Self-sufficient）**：构建统一的编程范式，支持所有张量算子、表达所有底层优化技术，并对全部硬件细节进行系统抽象；
- **可组合与可复用（Composable & Reusable coding components）**：将算子拆解为正交的基础构件，通过编译期组合消除重复造轮子；
- **用户生产力与厂商级性能兼得**：通过优化的分层 C++ 模板 API，让上层开发者直接复用 AMD 工程师深度调优的高性能底层代码。

### 2.3 CK 的两大核心抽象与算子自底向上组合树（Slide 7）

Slide 7 展示了 CK 如何仅凭**三大底层 Tile 算子**叠加**张量坐标变换原语**，自底向上构造出整个深度学习算子宇宙：

```text
+------------------------------------------------------------------------------+
|                            Fused Kernels (融合核函数)                         |
|  GEMM/Conv + Pointwise | GEMM/Conv + Reduction | GEMM/Conv + GEMM/Conv | FMHA|
+------------------------------------------------------------------------------+
               ^                       ^                        ^
+--------------+---------+ +-----------+----------+ +-----------+--------------+
| N-d Tensor Contraction | | Pooling,             | | Im2Col/Col2Im, Permute,  |
| Convolution            | | Normalization,Softmax| | Depth2Space, Swizzle,Bcast|
+--------------+---------+ +-----------+----------+ +-----------+--------------+
               ^                       ^                        ^
+--------------+---------+ +-----------+----------+ +-----------+--------------+
|          GEMM          | |      Reduction       | |    Tensor Copy/Atomic    |
+--------------+---------+ +-----------+----------+ +-----------+--------------+
               \                       |                       /
                \                      |                      /
+------------------------------------------------------------------------------+
|              Tensor Coordinate Transformation Primitives (坐标变换原语)        |
+------------------------------------------------------------------------------+
               ^                       ^                        ^
   +-----------+-------+   +-----------+-------+    +-----------+-------+
   | Tile Level "GEMM" |   |Tile Level "Reduce"|    |Tile Level"Transfer"|
   |     Operator      |   |     Operator      |    |     Operator      |
   +-------------------+   +-------------------+    +-------------------+
```

整个体系建立在两大正交支柱之上：
1. **Coordinate Transformation Primitives（坐标变换原语）**：在编译期完成多维逻辑索引到物理偏移的映射，从根本上**降低算法复杂度**（例如将高维卷积、带填充/空洞的图像视图、Swizzle 布局统一归约为标准 2D GEMM 与连续搬运）。
2. **Tile Programming（Tile 级编程）**：在块/分片粒度上暴露符合数学直觉的张量数据结构与算子接口，提供**直观且高生产力的编程体验**。

---

## 3. 张量坐标变换原语（Coordinate Transformation Primitives）（Slides 8–9）

### 3.1 三层坐标空间抽象与 CK API 映射（Slide 8）

CK 将任意张量在硬件存储器中的访问过程解耦为三个严格分离的坐标空间与两级映射函数：

1. **变换后坐标空间 $W$（Transformed Coordinate Space $W$）**：算法逻辑视角下的多维坐标 $\vec{w} = (w_0, w_1, \dots)$（例如 Implicit GEMM 中的 $(m_{\text{GEMM}}, k_{\text{GEMM}})$）。通过一系列可组合的**坐标变换函数** $\vec{x} = f(\vec{w})$ 映射到原始坐标空间。
   - **对应 CK API**：
     - `make_pad_transform()`：在指定维度左右添加零填充/越界保护；
     - `make_merge_transform()`：将多个维度展平合并为单一逻辑维度（用于将多维张量降维为矩阵的行/列）；
     - `make_unmerge_transform()`：将单一维度拆分为多个子维度（`Merge` 的逆向结构，常用于分块与线程映射）；
     - `make_embed_transform()`：按给定步长与空洞系数将多个维度线性嵌入到同一物理维度（如滑动窗口 $h_i = y \cdot d_h + h_o \cdot s_h$）；
     - `make_xor_transform()`：对坐标执行按位异或重排（Swizzle），用于消除 Shared Memory（LDS）的 Bank 冲突；
     - `make_passthrough_transform()`：恒等直通映射，保持维度不变；
     - `make_freeze_transform()`：将某维度固定为常量坐标（切片降维）。
2. **原始坐标空间 $X$（Naive Coordinate Space $X$）**：张量在内存中自然排布的多维坐标 $\vec{x} = (x_0, x_1, x_2, \dots)$（例如 NHWC 图像张量）。通过线性步长**地址函数** $y = g(\vec{x})$ 映射到一维物理存储地址。
   - **对应 CK API**：`make_naive_tensor_view<>()`，并显式绑定内存地址空间标签：
     - `AddressSpaceEnum::Global`（HBM 全局显存）；
     - `AddressSpaceEnum::Lds`（片上 Local Data Share）；
     - `AddressSpaceEnum::Vgpr`（线程向量寄存器文件）。
3. **原始内存地址空间 $Y$（Raw Memory Coordinate Space $Y$）**：物理一维线性偏移 $y$ 及其承载的数据元素（例如地址 `123..127` 存放 `1.0, 2.5, 1.3, 6.2, 2.1`，`234..236` 存放 `0.7, 1.3, 3.5`）。
   - **对应 CK API**：指定访存写回语义：
     - `InMemoryDataOperationEnum::Set`（直接覆写）；
     - `InMemoryDataOperationEnum::AtomicAdd`（原子累加，用于反向传播或 Split-K 归约）。

### 3.2 实战案例：基于坐标变换的 Implicit GEMM 2D 卷积（Slide 9）

传统卷积常通过显式 `Im2Col` 在显存中展开一份巨大的冗余输入矩阵，消耗大量带宽与显存容量。利用 CK 的坐标变换原语，开发者只需构建一张**有向无环变换图（Transformation DAG）**，即可将 4D 图像张量 `(N, Hi, Wi, C)` 在零数据拷贝下直接“视作”一个 2D 矩阵 `(m_GEMM, k_GEMM)` 喂给通用 GEMM 内核。

#### Im2Col 变换有向图（Slide 9 左侧）

图中包含 13 个坐标节点（编号 `0` 至 `12`）与 7 个坐标变换算子（编号 `[0]` 至 `[6]`），坐标求值自顶向下（从逻辑 GEMM 坐标逐层映射到底层物理偏移）：

```text
               (11) k_GEMM                      (12) m_GEMM
              /     |     \                    /     |     \
             +----[5] Merge----+          +---[6] Merge---+
            /       |          \         /       |         \
           /      (7) y       (9) x    (1) n   (8) ho     (10) wo
          |         \         /          |       /         /
          |          \       /           |      /         /
          |        [3] Embed <-----------+-----+         /
          |           |                  |   [4] Embed <-+
          |        (5) hip               |      |
          |           |                  |   (6) wip
          |        [1] Pad               |      |
          |           |                  |   [2] Pad
          |        (3) hi                |      |
          v           |                  |   (4) wi
        (2) c         |                  |      |
           \          |                 /      /
            +---------+--[0] Embed-----+------+
                            |
                       (0) address
```

各变换节点含义如下：
- **`[0] Embed`（底层 Naive View）**：将 `(1) n, (2) c, (3) hi, (4) wi` 按 packed NHWC 步长映射到一维线性 `(0) address`；
- **`[1] Pad` 与 `[2] Pad`**：将填充后空间维度 `(5) hip`、`(6) wip` 分别映射到原始图像维度 `(3) hi`、`(4) wi`，越界坐标在访存时自动置零；
- **`[3] Embed` 与 `[4] Embed`**：根据卷积空洞率（Dilation）与步长（Stride），将卷积核空间坐标与输出空间坐标 `(7) y, (8) ho` 嵌入到 `(5) hip`，将 `(9) x, (10) wo` 嵌入到 `(6) wip`：
  $$h_{\text{ip}} = y \cdot \text{ConvDilationH} + h_o \cdot \text{ConvStrideH}, \quad w_{\text{ip}} = x \cdot \text{ConvDilationW} + w_o \cdot \text{ConvStrideW}$$
- **`[5] Merge` 与 `[6] Merge`**：将 `(n, ho, wo)` 合并为矩阵行维度 `m_GEMM`（长度 $N \cdot H_o \cdot W_o$），将 `(y, x, c)` 合并为矩阵归约维度 `k_GEMM`（长度 $Y \cdot X \cdot C$）。

#### 完整 C++ 实现代码（Slide 9 右侧逐行还原）

仅用 28 行声明式 C++ 模板代码即可完整表达上述 Im2Col 隐式卷积张量视图（第 17–18 行末尾原图边缘截断的标识符按上下文补全为 `ConvStrideH` / `ConvStrideW`）：

```cpp
const auto a_n_hi_wi_c = make_naive_tensor_view_packed<AddressSpaceEnum::Global>(
    p_a_img, make_tuple(N, Hi, Wi, C), Number<32>{});

const auto a_n_hip_wip_c = transform_tensor_view(
    a_n_hi_wi_c,
    make_tuple(make_pass_through_transform(N),
               make_pad_transform(Hi, InLeftPadH, InRightPadH),
               make_pad_transform(Wi, InLeftPadW, InRightPadW),
               make_pass_through_transform(C)),
    make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}),
    make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}));

const auto a_n_y_ho_x_wo_c = transform_tensor_view(
    a_n_hip_wip_c,
    make_tuple(
        make_pass_through_transform(N),
        make_embed_transform(make_tuple(Y, Ho), make_tuple(ConvDilationH, ConvStrideH)),
        make_embed_transform(make_tuple(X, Wo), make_tuple(ConvDilationW, ConvStrideW)),
        make_pass_through_transform(C)),
    make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}),
    make_tuple(Sequence<0>{}, Sequence<1, 2>{}, Sequence<3, 4>{}, Sequence<5>{}));

const auto src_gemmm_gemmk =
    transform_tensor_view(a_n_y_ho_x_wo_c,
                          make_tuple(make_merge_transform(make_tuple(N, Ho, Wo)),
                                     make_merge_transform(make_tuple(Y, X, C))),
                          make_tuple(Sequence<0, 2, 4>{}, Sequence<1, 3, 5>{}),
                          make_tuple(Sequence<0>{}, Sequence<1>{}));
```

关键接口细节说明：
- `Number<32>{}`（第 2 行）声明了向量化访存或末尾维度的静态对齐属性提示；
- `transform_tensor_view(base_view, transforms, lower_dim_ids, upper_dim_ids)` 的后两个参数使用编译期整数序列 `Sequence<...>{}` 精确指定每个变换对应的下层维度索引与上层维度索引（例如第 27 行 `Sequence<0, 2, 4>{}` 对应 `(N, Ho, Wo)` 合并至上层第 `0` 维 `m_GEMM`，`Sequence<1, 3, 5>{}` 对应 `(Y, X, C)` 合并至上层第 `1` 维 `k_GEMM`）。

---

## 4. 新一代 Tile 编程范式（CK-Tile Programming）（Slides 10–12）

传统底层模板库（包括早期 CK Gridwise/Blockwise 代码）往往将线程索引计算、寄存器切片和硬件指令细节暴露在核函数主逻辑中。新一代 **CK-Tile（Tile Programming）** 旨在彻底解耦数学表达与底层执行映射。

### 4.1 设计目标、核心决策与解决方案（Slide 10）

- **目标（Goal）**：**不妥协的生产力与性能（Non-compromised Productivity and Performance）**
  - 非 GPU 专家也能够写出功能正确的核函数；
  - GPU 专家依然可以下探进行极致微架构超优化（Hyper-optimization）；
  - 核函数主逻辑代码实现**架构无关（Architecture-Independent）**。
- **设计决策（Design decision）**：
  - 仅暴露 **Tile 级接口**（涵盖张量算子与张量操作数两方面）以隐藏 GPU 线程级复杂性；
  - 接口反映**数学概念上的数据布局（conceptual data layout for math）**，而非底层物理实现布局；
  - 保留表达所有底层硬件优化（双缓冲、Swizzle、MFMA 寄存器排布等）的完整能力。
- **核心方案（Solution）**：
  1. **Distributed Tensor（分布式张量）**：Tile 级视图数据结构，将分散在所有线程私有寄存器中的元素抽象为一个统一的逻辑 Tile，屏蔽私有地址空间的物理碎片化；
  2. **可复用的 Tile 级算子与 API 集合**：如 `load_tile()`、`store_tile()`、`warp_gemm()`、`block_tile_reduce()`、`tile_elementwise_in/inout()`、`sweep_tile_span()`；
  3. **Policy（策略注入机制）**：将硬件相关的分布编码、流水线调度与优化策略通过模板参数注入，而不污染算法代码。

### 4.2 Tile 数据流与存储层次映射（Slide 11）

Slide 11 展示了在 GPU 的 `Grid → Block → Threads / Shared Memory (LDS, SRAM) / Per-Thread Register` 与 `Global Memory (DRAM)` 层次结构上，CK-Tile 如何仅用两个核心数据结构描述完整数据通路：

- **`tile_window`**（窗口句柄，位于 Global Memory 或 Shared Memory/LDS）：指向全局显存或共享内存中某一块待访问的逻辑子张量区域；
- **`static_distributed_tensor`**（静态分布式张量，驻留于块内所有线程的寄存器中）：每个线程只持有该逻辑 Tile 中分配给自己的寄存器子集，但编程模型将其呈现为完整的 Tile 对象。

标准 GEMM/融合算子的数据流由一系列对称的 Tile 原语串联而成：

```text
Global Memory (DRAM)                     Shared Memory (LDS)
  [tile_window]                            [tile_window]
        |                                    ^       |
        | load_tile()           store_tile() |       | load_tile()
        v                                    |       v
 [static_distributed_tensor] ----------------+  [static_distributed_tensor]
     (In all threads' registers)                        |         ^
                                                        | warp_gemm()
                                                        v         |
Global Memory (DRAM)                     Shared Memory  [static_distributed_tensor]
  [tile_window]                            [tile_window]       |
        ^                                    ^       |         | store_tile()
        | store_tile()           load_tile() |       +---------+
        |                                    |
 [static_distributed_tensor] <---------------+
```

整个过程中，程序员无需手写任何 `threadIdx.x` 偏移计算或 Bank 冲突人工补齐逻辑——具体的线程到元素映射关系（`TileDistribution`）全部封装在 `static_distributed_tensor` 的编译期类型与 `Policy` 中。

### 4.3 实战示例：基于 CK-Tile 的 FlashAttention 前向传播（Slide 12）

Slide 12 将 FlashAttention 的标准分块 Online Softmax 数学公式与 CK-Tile 实际 C++ 源码进行了逐行对照，直观印证了 Tile 级编程的表达力。

#### 数学分块循环（Slide 12 左侧）

给定查询 $Q \in \mathbb{R}^{N \times d}$、键 $K^T \in \mathbb{R}^{d \times N}$、值 $V \in \mathbb{R}^{N \times d}$，在片上 SRAM（LDS）与寄存器上对 $K_j, V_j$ 分块循环执行（$1 \le j \le T_c$）：

1. 从 HBM 加载块 $K_j, V_j$ 至片上 SRAM；
2. 片上计算局部注意力打分矩阵：
   $$S_i^{(j)} = Q_i K_j^T \in \mathbb{R}^{B_r \times B_c}$$
3. 片上更新在线行最大值（Online Rowmax）：
   $$m_i^{(j)} = \max\left(m_i^{(j-1)}, \operatorname{rowmax}(S_i^{(j)})\right) \in \mathbb{R}^{B_r}$$
4. 计算数值稳定的局部未归一化权重：
   $$\tilde{P}_i^{(j)} = \exp\left(S_i^{(j)} - m_i^{(j)}\right) \in \mathbb{R}^{B_r \times B_c}$$
5. 更新在线指数和分母（Online Rowsum）：
   $$\ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \ell_i^{(j-1)} + \operatorname{rowsum}(\tilde{P}_i^{(j)}) \in \mathbb{R}^{B_r}$$
6. 片上重缩放并累加输出块 $O_i^{(j)}$（注：原幻灯片排版写为 $\operatorname{diag}(e^{m_i^{(j-1)} - m_i^{(j)}})^{-1} O_i^{(j-1)} + \tilde{P}_i^{(j)} V_j$；在数学上对旧累加器进行衰减重缩放的因子为 $\operatorname{diag}(e^{m_i^{(j-1)} - m_i^{(j)}})$，即 $\operatorname{diag}(e^{m_i^{(j)} - m_i^{(j-1)}})^{-1}$，详见精学版数值推导）。

#### CK-Tile 对应 C++ 核函数片段（Slide 12 右侧完整源码）

```cpp
// Sacc{j} = Q * K{j}
const auto s_acc =
    gemm0_pipeline(q_dram_window, k_dram_window, K0 / kK0PerBlock, smem_ptr);

// S{j}
const auto s =
    tile_elementwise_in(type_convert<SMPLComputeDataType, SaccDataType>, s_acc);

// m_local = rowmax(S{j})
auto m_local = block_tile_reduce<SMPLComputeDataType>(
    s, Sequence<1>{}, f_max, NumericLimits<SMPLComputeDataType>::Lowest());

block_tile_reduce_sync(m_local, f_max);

// m{j-1}
const auto m_old = m;

// m{j}
tile_elementwise_inout(
    [](auto& e0, auto e1, auto e2) { e0 = max(e1, e2); }, m, m_old, m_local);

// Pcompute{j}
auto p_compute =
    make_static_distributed_tensor<SMPLComputeDataType>(s.GetTileDistribution());

constexpr auto p_spans = decltype(p_compute)::GetDistributedSpans();

sweep_tile_span(p_spans[I0], [&](auto idx0) {
    constexpr auto i_idx = make_tuple(idx0);

    sweep_tile_span(p_spans[I1], [&](auto idx1) {
        constexpr auto i_j_idx = make_tuple(idx0, idx1);

        p_compute(i_j_idx) = math::exp(s[i_j_idx] - m[i_idx]);
    });
});

// rowsum(Pcompute{j})
auto rowsum_p = block_tile_reduce<SMPLComputeDataType>(
    p_compute, Sequence<1>{}, f_sum, SMPLComputeDataType{0});

block_tile_reduce_sync(rowsum_p, f_sum);
```

逐段解析代码与硬件行为的对应关系：
1. **`gemm0_pipeline(...)`**：直接调用可插拔的 GEMM 流水线计算 $S_{\text{acc}} = Q_i K_j^T$，返回结果 `s_acc` 是一个驻留在寄存器（AGPR/VGPR）中的 `static_distributed_tensor`；
2. **`tile_elementwise_in(...)`**：将累加器类型（如 `fp32`）转换为 Softmax 计算精度 `SMPLComputeDataType`；
3. **`block_tile_reduce(..., Sequence<1>{}, f_max, ...)` + `block_tile_reduce_sync(...)`**：沿第 `1` 维（即 $B_c$ 列方向）先做线程私有寄存器规约，再通过跨 Wavefront/LDS 同步归约得到完整的行最大值向量 `m_local`；
4. **`tile_elementwise_inout(...)`**：用 C++ Lambda 更新在线最大值 $m_i^{(j)} = \max(m_i^{(j-1)}, m_{\text{local}})$；
5. **`sweep_tile_span(...)`**：利用 `p_compute` 的编译期分布式跨度 `GetDistributedSpans()`，按逻辑二维索引 `(idx0, idx1)` 静态展开遍历本线程持有的全部寄存器元素，以一行直白公式 `math::exp(s[i_j_idx] - m[i_idx])` 完成广播减法与指数运算；
6. **`block_tile_reduce(..., f_sum, 0)` + `block_tile_reduce_sync`** 沿列维归约求出 $\operatorname{rowsum}(\tilde{P}_i^{(j)})$。

---

## 5. 核函数定制化架构：Pipeline 与 Policy 解耦（Slides 13–17）

为了同时支持“开箱即用的厂商优化算子”和“用户高度自定义的融合算子与新硬件优化”，CK 将一个完整的 GPU 核函数拆解为五个正交模块（Slide 13）：

```text
                                 +--------+
                                 | Kernel |
                                 +---+----+
                          +----------+----------+
                          v                     v
                    +----------+           +----------+
                    | Pipeline |           | Epilogue |
                    +----+-----+           +----------+
            +------------+-----------------------+
            v            |                       v
       +---------+       |                  +--------+
       | Problem |       |                  | Policy |
       +---------+       |                  +---+----+
                +--------+--------+      +------+------------------+
                v                 v      v                         v
      +-----------------+ +--------------+ +----------------+ +-----------------+
      | Vendor Optimized| |User Custom-  | | Vendor-defined | | User-customized |
      | Tile Pipeline   | |ized Tile     | | Tile Pipeline  | | Tile Pipeline   |
      |                 | |Pipeline      | | Optimization   | | Optimization    |
      +--------+--------+ +------+-------+ +-------+--------+ +--------+--------+
               |                 |                 |                   |
               +--------+--------+                 +---------+---------+
                        v                                    v
             +---------------------+              +---------------------+
             |  Tile Programming   |              |     Coordinate      |
             |        API          |              |   Transformation    |
             |                     |              |     Primitives      |
             +---------------------+              +---------------------+
```

### 5.1 核心组件职责定义（Slide 14）

- **Problem**：描述数学问题的维度、数据类型、张量形状、Block/Tile 分块尺寸（BlockShape）等静态/动态规格；
- **Pipeline（流水线）**：
  - 负责组合数据搬运（Global ↔ LDS ↔ Register）与计算组件（GEMM / Reduction / Elementwise）；
  - 基于 **Tile Programming API** 实现，向用户提供直观、高生产力的编程接口；
  - 可选用 **Vendor Optimized Tile Pipeline**（厂商优化版）或 **User Customized Tile Pipeline**（用户自定义版）。
- **Policy（优化策略）**：
  - 承载应用于特定 Pipeline 的底层微架构优化（例如线程-数据分布映射、向量化访存宽度、LDS Swizzle 模式、双缓冲与指令调度）；
  - 定义数据搬运与计算组件的具体实现配置；
  - 基于 **Coordinate Transformation Primitives** 隐藏复杂索引算术与硬件排布细节；
  - 同样区分 **Vendor-defined** 与 **User-customized** 两种策略。
- **Epilogue（尾声算子）**：处理主循环完成后的写回逻辑，如 Bias Add、激活函数、残差相加、类型转换或量化输出。

### 5.2 三级用户定制路径（Slides 15–17）

幻灯片第 15–17 页通过红/绿/黄三色路径清晰划定了不同层级开发者的切入点：

1. **厂商优化内核路径（Vendor Optimized Kernel，Slide 15）**：直接组合 `Problem` + `Vendor Optimized Tile Pipeline` + `Vendor-defined Policy` + `Epilogue`，零底层改动即可获得针对 Instinct GPU 深度调优的性能。
2. **自定义新核函数路径（If you want to implement a new kernel，Slides 16–17 浅绿区）**：用户编写自定义的 `Kernel`、`Pipeline`、`Epilogue` 及对应 `Policy`，调用底层统一的 `Tile Programming API` 表达全新融合算法（例如新型 Attention 变体或自定义算子融合）。
3. **为既有核函数添加新优化（If you want to implement a new optimization to existing kernel，Slide 17 深绿区）**：无需重写外层 `Kernel`/`Problem`/`Epilogue`，只需替换或继承 `User Customized Tile Pipeline` 与 `User-customized Tile Pipeline Optimization`（如自定义 LDS 布局或新型流水线预取策略）。
4. **底层基础设施保障（Slide 17 黄色底座）**：最底层的 **Tile Programming API** 与 **Coordinate Transformation Primitives** 由 AMDGPU 专家团队持续维护（*"AMDGPU expert maintain help you programming without tear"*），确保上层代码在不同架构演进下保持正确性与高性能。

---

## 6. ROCm Flash-Attention 片上执行架构（Slides 18–19）

Slide 19 结合 Dao 等人（2022）的经典 **FlashAttention Algorithm 1** 与 AMD GPU 的存储层次，展示了 ROCm CK Flash-Attention 在硬件上的并行划分与数据驻留策略。

### 6.1 FlashAttention 算法回顾（Slide 19 左侧）

给定 HBM 中的矩阵 $Q, K, V \in \mathbb{R}^{N \times d}$ 及片上 SRAM 容量 $M$：
1. 设定分块大小 $B_c = \lceil \frac{M}{4d} \rceil$，$B_r = \min(\lceil \frac{M}{4d} \rceil, d)$；
2. 初始化 $O = (0)_{N \times d}$，$\ell = (0)_N$，$m = (-\infty)_N$；
3. 将 $Q, O$ 按行切分为 $T_r = \lceil \frac{N}{B_r} \rceil$ 块（大小 $B_r \times d$），将 $K, V$ 切分为 $T_c = \lceil \frac{N}{B_c} \rceil$ 块（大小 $B_c \times d$）；
4. 通过分块嵌套循环避免在 HBM 中物化 $N \times N$ 的注意力矩阵 $S$ 与 $P$，仅在片上计算局部块并维护 $(m_i, \ell_i, O_i)$ 的在线统计量，大幅削减 HBM 读写流量。

### 6.2 ROCm Flash-Attention 的硬件并行与存储驻留映射（Slide 19 右侧）

为了适配 AMD GPU 的大量寄存器（VGPR/AGPR）与 LDS 结构，ROCm Flash-Attention 采用类似 FlashAttention-2 的**外层按 $Q$ 行切分、内层遍历 $K/V$ 列块**的调度结构：

| 张量对象 | 硬件并行层次 | 存储层次迁移路径（对应 Slide 19 颜色图例） | 工程动机 |
| :--- | :--- | :--- | :--- |
| **$Q$（Query 分块）** | **Inter-WGP Parallelism**（按行块分配给不同 WGP/Workgroup 并行计算） | HBM（绿：Load from HBM）→ **Register（黄：全程驻留寄存器）** | 每个 WGP 负责固定的 $B_r \times d$ 行块，一次读入后常驻寄存器，避免在 $K/V$ 内循环中反复读写 |
| **$K^T$（Key 转置分块）** | **Intra-WGP Loop**（同一 WGP 内顺序遍历 $T_c$ 个块） | HBM（绿）→ **Shared Memory / LDS（蓝）** → **Register（黄）** | 块内多个 Wavefront 共享同一块 $K^T$，经由 LDS 缓冲并配合双缓冲/预取喂给 MFMA 单元 |
| **$P = \operatorname{softmax}(S)$** | **Intra-WGP Loop** | **全程驻留 Register（黄）**（无需写回 LDS 或 HBM） | $S = Q_i K_j^T$ 直接输出在累加寄存器中，就地完成 Online Softmax 转换，直接作为第二个 GEMM（$P V$）的左操作数 |
| **$V$（Value 分块）** | **Intra-WGP Loop** | HBM（绿）→ **Shared Memory / LDS（蓝）** → **Register（黄）** | 经 LDS 重排后匹配第二次 MFMA（$P_i^{(j)} V_j$）的寄存器输入布局 |
| **$O$（Output 分块）** | **Inter-WGP Parallelism** | 在寄存器中跨 $K/V$ 块在线累加，仅在循环结束后一次性 **Store to HBM（橙）** | 将 HBM 写回次数降至每输出块仅 1 次，完全消除中间读写冲突与原子操作 |

---

## 7. 开源生态影响与工业界落地（Slides 20–21）

Slide 20 展示了 Composable Kernel 及 CK-Tile 在主流 AI 框架与云端推理/训练生态中的广泛集成：

1. **PyTorch TorchInductor 原生后端**：在 `pytorch/torch/_inductor/config.py` 中，**`CK`** 与 `ATen`、`Triton`、`CUTLASS`、`CPP` 并列成为 GEMM Autotune 候选后端（`CK: Composable Kernel templates and kernels (AMD Instinct GPUs only)`）。
2. **FlashAttention-2 官方 ROCm 支持**：通过 PR #1010（*Support AMD ROCm on FlashAttention 2*），将 `ROCm:ck_tile` 分支直接合入 `Dao-AILab:main`，使 FlashAttention-2 在 AMD Instinct GPU 上实现原生高性能支持。
3. **Meta xFormers**：提供基于 CK 的前向与反向多头注意力算子 `xformers.ops.fmha.ck.FwOp` 与 `xformers.ops.fmha.ck.BwOp`。
4. **大规模 LLM 训练与推理**：
   - **MosaicML**（2023 年 6 月）：在 PyTorch 2.0 与 ROCm 5.4 上实现基于 AMD MI250 GPU 的零代码修改高性能 LLM 训练；
   - **AMD Instinct MI300X 推理基准**（Ian Ferreira 博客）：依托 CK/ROCm 算子栈在 MI300X 上达成业界领先的大模型推理吞吐表现；
   - **AMD 官方技术博客**（Liu Chao，2022 年 10 月）：展示如何仅用数行代码利用 CK 构建高效融合算子。
5. **跨平台推理引擎**：
   - **Microsoft DirectML**（2023 年 5 月）：AMD 联合微软优化 Stable Diffusion 推理性能；
   - **ONNX Runtime**（Tianlei Wu）：在 Azure 与 ONNX Runtime 中加速 Stable Diffusion 推理。

### 官方参考文献与文档链接（Slide 21）

1. Dao, Tri, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness."* arXiv:2205.14135, June 23, 2022.
2. **Composable Kernel GitHub 仓库**：`https://github.com/ROCm/composable_kernel`
3. **Composable Kernel 官方文档**：`https://rocm.docs.amd.com/projects/composable_kernel/en/latest/`
4. **AMDGPU 架构编程手册**：`https://gpuopen.com/amd-gpu-architecture-programming-documentation/`
