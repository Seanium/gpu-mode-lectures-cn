> **课程元数据与原始资源**
> - **主题**：Speaking Composable Kernel
> - **主讲人**：Haocong Wang（代表 AMD Composable Kernel 团队；课件致谢：Chao Liu）
> - **日期**：2024 年 7 月 20 日
> - **演讲视频**：[YouTube — GPU MODE Lecture 25](https://youtu.be/-732zELVbpU?si=0VQpIBJM2Ml8Cf6c)
> - **开源仓库**：[ROCm/composable_kernel](https://github.com/ROCm/composable_kernel)
> - **原始幻灯片**：`AMD_ROCm_Speaking_Composable_Kernel_July_20_2024.pdf`（共 24 页）
> - **课堂演示代码**：[flash_attention_fwd_impl.hpp](https://github.com/ROCm/composable_kernel/blob/ck_tile_toy/example/91_tile_program/flash_attention_fwd_impl.hpp)

---

## 课程导览与议程

### Slide 01 · 封面：Speaking Composable Kernel

![Slide 01：封面 Speaking Composable Kernel](/assets/slides/lecture-025/slide-01.jpg)

- **标题**：Speaking Composable Kernel（Composable Kernel 专题分享）
- **主讲人**：Haocong Wang（代表 AMD Composable Kernel 团队，Representing the Composable Kernel Team @AMD）
- **课件致谢**（Courtesy）：Chao Liu
- **日期**：2024 年 7 月 20 日（July 20th, 2024）
- **版面信息**：左侧为 AMD 箭头徽标，右下角标注品牌标语 `AMD together we advance_`。

### Slide 02 · 议程

![Slide 02：议程](/assets/slides/lecture-025/slide-02.jpg)

本页标注为 `[Public]`（公开），右侧展示 **AMD ROCm** 徽标，全讲共分五个部分：

1. **高 GPU 利用率面临的挑战**（High GPU utilization is Challenging）
2. **Composable Kernel**
3. **核函数定制**（Kernel customization）
4. **ROCm Flash-Attention**
5. **问答环节**（Q&A）

---

## 高 GPU 利用率面临的挑战

### Slide 03 · 章节过渡与 AMD MI300 系列处理器微架构框图

![Slide 03：高 GPU 利用率面临的挑战与 MI300 架构框图](/assets/slides/lecture-025/slide-03.jpg)

- **章节标题**：AMD | **High GPU utilization is Challenging**（高 GPU 利用率极具挑战性）
- **微架构系统框图解析**（MI300 Series Processor）：
  - **主机侧**（Host CPU）：运行主机应用程序（Host Application）与计算驱动（Compute Driver）。主机 CPU 一方面通过双向总线读写系统内存，另一方面通过 **MMIO ACCESS**（内存映射 I/O 访问）直接控制 MI300 处理器。
  - **系统内存**（System Memory）：存放命令（Commands）、指令与常量（Instructions and Constants）、输入与输出数据（Inputs and Outputs），通过双向数据通路连接至处理器内部的 DMA 与内存控制器。
  - **设备显存**（Device Memory \*）：存放命令（Commands）、指令与常量（Instructions and Constants）、输入与输出数据（Inputs and Outputs）、返回缓冲区（Return Buffers）以及线程私有数据（Private Data），同样经由双向通路连接至 DMA 与内存控制器。
  - **MI300 系列处理器内部通路**：
    - **DMAs / Memory Controller**（DMA 引擎与内存控制器）：统一管理片外系统内存与设备显存的数据搬运。
    - **Command Processors**（命令处理器）→ **Ultra-Threaded Dispatch Processor**（超线程派发处理器）：解析命令队列并将工作组/线程波前（Wavefront）派发至后端计算单元。
    - **片上缓存与全局同步**：数据通路依次经过 **L2 RW Cache**（二级读写缓存）、**L1 RW Cache**（一级读写缓存）与 **Global Wave Sync**（全局 Wavefront 同步单元）；同时 L2 缓存分路向计算阵列提供 **Constant Cache**（常量缓存）与 **Instruction Cache**（指令缓存）。
    - **计算单元阵列**（Compute Unit, CU）：图中以 4 个 CU 为例，成对之间由虚线标出 **DPP Array**（数据并行原语阵列，用于跨 Lane 数据交换）。每个 CU 内部包含：
      - **Local Data Share**（LDS，软件管理的片上共享内存）；
      - 4 组 **vGPR / vALU**（向量通用寄存器与向量算术逻辑单元）；
      - 1 组 **sGPR / sALU**（标量通用寄存器与标量算术逻辑单元）；
      - **Program Counter**（程序计数器），对接常量缓存与指令缓存。

### Slide 04 · 面向高 GPU 利用率映射自定义 AI 工作负载

![Slide 04：将自定义 AI 负载映射到 GPU 的三大挑战](/assets/slides/lecture-025/slide-04.jpg)

**标题**：Mapping custom AI workloads for high GPU utilization（将自定义 AI 工作负载映射到 GPU 以实现高利用率）

- **GPU 编程模型的复杂性**（Complexity of GPU programming model）
  - 复杂的存储层次：全局显存（global memory）、共享内存（shared memory）、寄存器文件（register file）、多级缓存（multiple-level cache）等……
  - 多种类型的计算单元：向量算术逻辑单元（VALU）、数据并行原语（DPP）、矩阵核心（matrix cores）等……
  - 硬件的快速迭代让普通用户更难应对上述复杂性，从而难以充分榨干 GPU 性能。
- **高度可定制化的算法**（Highly customizable algorithms）
  - CNN（卷积神经网络）：高维张量、不规则图像尺寸、复杂的索引映射（sophisticated mapping）。
  - 融合核函数（Fused kernel）：例如 Flash-Attention，在单个核函数内整合多种计算操作。
  - 机器学习的快速发展带来了定制化需求的激增。
- **开发者生产力**（Developer productivity）
  - 开发者需要一种既适合快速开发、又能在 GPU 上交付高性能的工具。

---

## Composable Kernel 架构与核心抽象

### Slide 05 · 章节过渡与 Composable Kernel 四层倒金字塔架构

![Slide 05：Composable Kernel 四层软件架构](/assets/slides/lecture-025/slide-05.jpg)

- **章节标题**：AMD | **Composable Kernel**
- **架构图总体维度**：
  - 顶部两大目标横栏：**Hardware Portability**（硬件可移植性）与 **Operator Extendability**（算子可扩展性）。
  - 左侧向下纵轴箭头：**Extract More Performance**（越往底层越能挖掘更高硬件性能），对应三档硬件依赖性标注：硬件无关（Hardware Independent）、基本硬件无关（Mostly Hardware Independent）、硬件相关（Hardware Dependent）。
  - 右侧两道纵向条带标识目标开发者：**Programmable for ML System Experts**（面向 ML 系统专家可编程，覆盖第 1–3 层）与 **Programmable for ML Kernel Experts**（面向 ML 内核专家可编程，覆盖第 2–4 层）。

| 倒金字塔层级（自顶向下） | 硬件依赖性 | 对应功能与算子内容（原图右侧说明） | 面向角色 |
| :--- | :--- | :--- | :--- |
| **Client APIs**（客户端 API） | Hardware Independent（硬件无关） | 预编译核函数的 C++ API（C++ APIs for precompile kernels）；规划中的 Python API（(Planned) Python APIs） | ML 系统专家 |
| **Instantiated Kernels and Invokers**（实例化核函数与调用器） | Hardware Independent（硬件无关） | 实例化（Instantiate）：任意逐点激活/归约函数（Arbitrary point-wise activation/reduction functions）、任意数据类型（Arbitrary datatypes）、任意张量内存布局（Arbitrary tensor memory layouts） | ML 系统专家、ML 内核专家 |
| **Templated Kernels and Invokers**（模板化核函数与调用器） | Mostly Hardware Independent（基本硬件无关） | 融合与非融合 ML 核函数模板（Templates for Fused and Non-fused ML Kernels）：`Conv/GEMM/reduction`、`Attention`、`GEMM/Conv+GEMM/Conv` 等 | ML 系统专家、ML 内核专家 |
| **Templated Tile Operators**（模板化 Tile 算子） | Hardware Dependent（硬件相关） | 基础模板化 Tile 算子（Fundamental Templated Tile Operators）：`GEMM/reduction/data transfer`（矩阵乘、归约、数据搬运） | ML 内核专家 |

### Slide 06 · 设计哲学

![Slide 06：设计哲学](/assets/slides/lecture-025/slide-06.jpg)

**标题**：Design Philosophies（设计哲学）

- **核心定位：面向性能、生产力与可移植性的编程范式**（At the core: a programming paradigm for Performance, Productivity & Portability）
  - 系统化且自完备（Systematic & Self-sufficient）：支持所有张量算子（Support all tensor operators），表达所有优化技术（Express all optimization techniques），抽象全部硬件细节（abstract all hardware；注：原幻灯片拼作 `hardwave`）。
  - 可组合且可复用的编码组件（Composable & Reusable coding component）。
- **用户生产力**（User productivity）
  - 经过优化的分层 API 调用（Optimized hierarchical API calls）。
  - 基于 C++ 模板实现（C++ templated）。
- **厂商优化的高性能代码**（Vendor optimized high performance code）。

### Slide 07 · CK 中的关键抽象

![Slide 07：CK 的关键抽象与算子层次图](/assets/slides/lecture-025/slide-07.jpg)

**标题**：Key Abstractions in CK（CK 中的关键抽象）

图中以自底向上的五层投影架构展示了 CK 如何仅凭三类底层 Tile 算子与坐标变换原语，层层组合出全谱系深度学习算子：

1. **最底层——Tile 级三大基础原语**：
   - 浅蓝：**Tile Level "GEMM" Operator**（Tile 级 “GEMM” 算子）
   - 红色：**Tile Level "Reduction" Operator**（Tile 级 “归约” 算子）
   - 深蓝：**Tile Level "Transfer" Operator**（Tile 级 “搬运” 算子）
2. **第二层——坐标变换底座**（黄色）：
   - **Tensor Coordinate Transformation Primitives**（张量坐标变换原语），连接底层 Tile 原语与上层各类高维张量算子。
3. **第三层——标准张量算子**：
   - 浅蓝：**GEMM**（通用矩阵乘）
   - 红色：**Reduction**（归约）
   - 蓝紫：**Tensor Copy/Atomic**（张量拷贝/原子操作）
4. **第四层——高阶张量算子**：
   - 绿色：**N-d Tensor Contraction, Convolution**（$N$ 维张量缩并、卷积）
   - 橙色：**Pooling, Normalization, Softmax**（池化、归一化、Softmax）
   - 灰绿：**Im2Col / Col2Im, Depth2Space / Space2Depth, Permute, Swizzle, Broadcast**（图像到列/列到图像变换、深度与空间重排、维度置换、数据交错、广播）
5. **顶层——融合核函数**（金黄色，Fused Kernel）：
   - `GEMM/Conv + Pointwise`（矩阵乘/卷积 + 逐点操作）
   - `GEMM/Conv + Reduction`（矩阵乘/卷积 + 归约）
   - `GEMM/Conv + GEMM/Conv`（背靠背矩阵乘/卷积融合）
   - `Fused Multi-head Attention`（融合多头注意力）

**底部两大核心支柱总结**：
- **Coordinate Transformation Primitives**（坐标变换原语）—— 降低算法复杂度（Reduce algorithm complexity）。
- **Tile Programming**（Tile 级编程）—— 提供直观且高生产力的编程接口（Intuitive & Productive programming interface）。

---

## 坐标变换原语

### Slide 08 · 三层坐标空间抽象与 CK API 映射

![Slide 08：坐标变换原语的抽象与 CK API](/assets/slides/lecture-025/slide-08.jpg)

**标题**：Coordinate Transformation Primitives（坐标变换原语）

本页以竖线分为左右两栏——**Abstraction**（抽象模型）与 **CK API**（对应接口），自上而下构建三层坐标空间映射：

| 层级 | 左侧抽象模型（Abstraction） | 右侧对应接口（CK API） |
| :--- | :--- | :--- |
| **变换后坐标空间 $W$**（Transformed Coordinate Space W） | 二维逻辑坐标系 $(w_0, w_1)$ 中的坐标点 $\vec{w}$，经由**变换函数**（Transformation function）$\vec{x} = f(\vec{w})$ 映射至原始坐标空间 $X$。 | `make_pad_transform()`、`make_merge_transform()`、`make_xor_transform()`、`make_passthrough_transform()`、`make_freeze_transform()`、`…` |
| **原始坐标空间 $X$**（Naive Coordinate Space X） | 三维自然张量坐标系 $(x_0, x_1, x_2)$ 中的坐标点 $\vec{x}$，经由**地址函数**（Address function）$y = g(\vec{x})$ 映射至一维物理内存偏移 $y$。 | `make_naive_tensor_view<>()`，并指定地址空间：`AddressSpaceEnum::Global`、`AddressSpaceEnum::Lds`、`AddressSpaceEnum::Vgpr…` |
| **原始内存坐标空间 $Y$**（Raw Memory Coordinate Space Y） | 线性物理地址与实际存储数据的对应表：`Address y` 序列 `123, 124, 125, 126, 127, ……, 234, 235, 236` 分别对应 `Data` 值 `1.0, 2.5, 1.3, 6.2, 2.1, ……, 0.7, 1.3, 3.5`。 | 内存写回语义枚举：`InMemoryDataOperationEnum::Set`（直接覆写）、`InMemoryDataOperationEnum::AtomicAdd`（原子累加） |

### Slide 09 · Implicit GEMM 卷积的坐标变换实例

![Slide 09：Implicit GEMM 卷积的坐标变换图与实现代码](/assets/slides/lecture-025/slide-09.jpg)

**标题**：Coordinate Transformation Primitives — Implicit GEMM Convolution example（坐标变换原语：隐式 GEMM 卷积示例）

#### 左侧图示：隐式 GEMM 卷积的 Im2Col 变换图（Im2Col Transformation Graph for Implicit GEMM Convolution）

该有向图由 13 个坐标维度节点（圆圈编号 `0` 至 `12`）与 7 个红色方框标注的变换算子（`[0]` 至 `[6]`）组成，从顶层矩阵逻辑坐标逐级映射到底层线性内存地址：

- **算子 `[0] Embed`**（底层原始视图）：将 `(1) n`、`(2) c`、`(3) hi`、`(4) wi` 四个维度映射到 `(0) address`；
- **算子 `[1] Pad` 与 `[2] Pad`**：分别将输入空间高度 `(3) hi` 与宽度 `(4) wi` 扩展为填充后的 `(5) hip` 与 `(6) wip`；
- **算子 `[3] Embed` 与 `[4] Embed`**：按卷积空洞率与步长，将卷积核空间坐标 `(7) y`、`(9) x` 与输出空间坐标 `(8) ho`、`(10) wo` 分别嵌入到填充空间坐标 `(5) hip` 与 `(6) wip`：
  $$h_{\text{ip}} = y \cdot \text{ConvDilationH} + h_o \cdot \text{ConvStrideH}, \qquad w_{\text{ip}} = x \cdot \text{ConvDilationW} + w_o \cdot \text{ConvStrideW}$$
- **算子 `[5] Merge`**：将 `(7) y`、`(9) x`、`(2) c` 合并为 GEMM 归约维度 `(11)` $k_{\text{GEMM}}$；
- **算子 `[6] Merge`**：将 `(1) n`、`(8) ho`、`(10) wo` 合并为 GEMM 行维度 `(12)` $m_{\text{GEMM}}$。

#### 右侧代码：基于坐标变换原语的简洁 Im2Col 实现（Concise Im2Col implementation code with Coordinate Transformation Primitives）

以下逐行还原图中 28 行 C++ 实现（注：原图第 17–18 行右缘截断至 `ConvStride`，下文中已按上下文完整补全为 `ConvStrideH` 与 `ConvStrideW`）：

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

每一步 `transform_tensor_view` 通过编译期整数序列 `Sequence<...>{}` 显式绑定下层维度与上层维度的拓扑连接，在不拷贝显存的前提下将 4D 图像张量 `(N, Hi, Wi, C)` 声明式地变换为 2D 矩阵视图 `(m_GEMM, k_GEMM)`。

---

## Tile 级编程

### Slide 10 · Tile 编程的目标、设计决策与解决方案

![Slide 10：Tile 编程的设计目标、决策与方案](/assets/slides/lecture-025/slide-10.jpg)

**标题**：Tile Programming（Tile 级编程）

- **目标：不妥协的生产力与性能**（Goal: Non-compromised Productivity and Performance）
  - 非 GPU 专家能够写出功能正确的核函数（Non-GPU experts can write functional kernels）。
  - GPU 专家可以对核函数进行极致超优化（GPU experts can hyper-optimize kernels）。
  - 代码保持架构无关（Architectural Independant code；注：原文如此）。
- **设计决策**（Design decision）
  - 仅提供 Tile 级接口（同时涵盖张量算子与张量操作数），以隐藏 GPU 底层复杂性（Only tile level interface (both tensor operator and operand) to hide GPU complexity）。
  - 接口反映面向数学的概念数据布局，而非物理实现布局（Interface reflects conceptual data layout for math (not implementation)）。
  - 具备表达全部优化技术的能力（Able to express all optimization）。
- **解决方案**（Solution）
  - **分布式张量**（Distributed Tensor）—— Tile 级视图数据结构，屏蔽线程私有内存空间的碎片化差异（Tile level view data structure - regardless of private memory space）。
  - 抽象出一套可复用的 Tile 级算子与 API（Generalize a set of reusable tile level operators and APIs）。
  - **策略**（Policy）—— 用于注入底层优化（To inject optimization）。

### Slide 11 · Tile 编程的存储层次映射与数据流

![Slide 11：Tile 编程的硬件存储层次与数据流](/assets/slides/lecture-025/slide-11.jpg)

**标题**：Tile Programming（Tile 级编程）

#### 左侧图示：GPU 硬件执行与存储层次

- 最外层为 **Grid**（网格），包含多个并行执行的 **Block**（线程块）。
- 每个 **Block** 内部包含 **Threads**（线程组），向上双向访问 **Per-Thread Register**（每线程私有寄存器），向左双向访问 **Shared Memory, LDS, SRAM**（片上共享内存 / 局部数据共享 / SRAM）。
- 各 Block 的 Threads 向右双向访问片外 **Global Memory, DRAM**（全局显存 / DRAM）。

#### 右侧图示与右下角图例：Tile 级数据结构与数据通路

图例定义了两种核心对象：
- 浅蓝色矩形：`static_distributed_tensor`（原图拼作 `statitc_distributed_tensor`），表示分布式驻留在所有线程寄存器中的静态张量（图中上方标注 **In all thread's register**）；
- 粉红色矩形：`tile_window`，表示指向 Global Memory 或 Shared Memory 中某块子区域的 Tile 窗口句柄。

图中虚线箭头描绘了标准计算核函数的 6 步 Tile 级数据流：
1. `load_tile()`：从 **Global Memory, DRAM** 的输入 `tile_window` 读取数据到寄存器中的 `static_distributed_tensor`；
2. `store_tile()`：将寄存器中的 `static_distributed_tensor` 写入上方 **Shared Memory** 的 `tile_window`；
3. `load_tile()`：从上方 **Shared Memory** 的 `tile_window` 加载到寄存器中的 `static_distributed_tensor`；
4. `warp_gemm()`：在寄存器中的多个 `static_distributed_tensor` 之间执行 Wavefront/Warp 级矩阵乘计算（双向箭头表示操作数与累加器交互）；
5. `store_tile()`：将计算结果从寄存器 `static_distributed_tensor` 写回下方 **Shared Memory** 的 `tile_window`；
6. `load_tile()` → `store_tile()`：从下方 **Shared Memory** 的 `tile_window` 读入寄存器 `static_distributed_tensor`，再最终写回 **Global Memory, DRAM** 的输出 `tile_window`。

### Slide 12 · Tile 编程实例：Flash Attention 前向传播

![Slide 12：Tile 编程的 Flash Attention 前向传播示例](/assets/slides/lecture-025/slide-12.jpg)

**标题**：Tile Programming — Flash Attention forward pass example（Tile 编程：Flash Attention 前向传播示例）

#### 左上分块示意图

- 顶部矩阵 $\mathbf{K}^T: d \times N$ 沿红色 **Outer Loop**（外层循环）逐块切片，通过 **Copy Block to SRAM** 拷贝至片上 SRAM（橙色块）。
- 左侧矩阵 $\mathbf{Q}: N \times d$ 沿蓝色 **Inner Loop**（内层循环）切片，通过 **Copy** 拷贝分块。
- 右侧矩阵 $\mathbf{V}: N \times d$ 标注红色 **Outer Loop** 与内侧蓝色 **Inner Loop**，通过 **Copy** 拷贝分块。
- 中央虚线区域表示逻辑上的 $\mathbf{Q}\mathbf{K}^T: N \times N$ 矩阵（上方标注 **Outer Loop**），仅在片上执行分块计算（**Compute Block on SRAM**），完成后 **Output to HBM** 写回底部的输出矩阵 $\operatorname{sm}(\mathbf{Q}\mathbf{K}^T)\mathbf{V}: N \times d$（下方标注蓝色 **Inner Loop**）。

#### 左下伪代码与数学公式

$$\begin{aligned}
&\textbf{for } 1 \le j \le T_c \textbf{ do} \\
&\quad \text{从 HBM 加载 } \mathbf{K}_j, \mathbf{V}_j \text{ 到片上 SRAM。} \\
&\quad \text{片上计算 } \mathbf{S}_i^{(j)} = \mathbf{Q}_i \mathbf{K}_j^T \in \mathbb{R}^{B_r \times B_c} \\
&\quad \text{片上计算 } m_i^{(j)} = \max\left(m_i^{(j-1)}, \operatorname{rowmax}\left(\mathbf{S}_i^{(j)}\right)\right) \in \mathbb{R}^{B_r} \\
&\quad \phantom{\text{片上计算 }} \tilde{\mathbf{P}}_i^{(j)} = \exp\left(\mathbf{S}_i^{(j)} - m_i^{(j)}\right) \in \mathbb{R}^{B_r \times B_c} \\
&\quad \phantom{\text{片上计算 }} \ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \ell_i^{(j-1)} + \operatorname{rowsum}\left(\tilde{\mathbf{P}}_i^{(j)}\right) \in \mathbb{R}^{B_r} \\
&\quad \text{片上计算 } \mathbf{O}_i^{(j)} = \operatorname{diag}\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right)^{-1} \mathbf{O}_i^{(j-1)} + \tilde{\mathbf{P}}_i^{(j)} \mathbf{V}_j \\
&\textbf{end for}
\end{aligned}$$

> **公式勘误注记**：原幻灯片末行印作 $\operatorname{diag}(e^{m_i^{(j-1)} - m_i^{(j)}})^{-1}$；按 Online Softmax 的数学推导，对旧累加器 $\mathbf{O}_i^{(j-1)}$ 进行衰减重缩放的系数应为 $\operatorname{diag}(e^{m_i^{(j-1)} - m_i^{(j)}})$，即 $\operatorname{diag}(e^{m_i^{(j)} - m_i^{(j-1)}})^{-1}$。

#### 右侧 CK-Tile C++ 源码（与左侧公式的四条大括号连线一一对应）

```cpp
// 对应公式 1：S_i^{(j)} = Q_i K_j^T
// Sacc{j} = Q * K{j}
const auto s_acc =
    gemm0_pipeline(q_dram_window, k_dram_window, K0 / kK0PerBlock, smem_ptr);

// S{j}
const auto s =
    tile_elementwise_in(type_convert<SMPLComputeDataType, SaccDataType>, s_acc);

// 对应公式 2：m_i^{(j)} = max(m_i^{(j-1)}, rowmax(S_i^{(j)}))
// m_local = rowmax(S{j})
auto m_local = block_tile_reduce<SMPLComputeDataType>(
    s, Sequence<1>{}, f_max, NumericLimits<SMPLComputeDataType>::Lowest());

block_tile_reduce_sync(m_local, f_max);

// m{j-1}
const auto m_old = m;

// m{j}
tile_elementwise_inout(
    [](auto& e0, auto e1, auto e2) { e0 = max(e1, e2); }, m, m_old, m_local);

// 对应公式 3：\tilde{P}_i^{(j)} = exp(S_i^{(j)} - m_i^{(j)})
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

// 对应公式 4：rowsum(\tilde{P}_i^{(j)})
// rowsum(Pcompute{j})
auto rowsum_p = block_tile_reduce<SMPLComputeDataType>(
    p_compute, Sequence<1>{}, f_sum, SMPLComputeDataType{0});

block_tile_reduce_sync(rowsum_p, f_sum);
```

四条连线直接表明：Tile 级原语（`gemm0_pipeline`、`tile_elementwise_in`、`block_tile_reduce`、`block_tile_reduce_sync`、`tile_elementwise_inout`、`sweep_tile_span`）能够将数学公式逐段直译为无显式线程索引的 C++ 模板代码。

---

## 核函数定制

### Slide 13 · 章节过渡与核函数模块化架构总览

![Slide 13：核函数定制的模块化架构总览](/assets/slides/lecture-025/slide-13.jpg)

- **章节标题**：AMD | **Kernel customization**（核函数定制）
- **核函数组件依赖树解析**：
  - 顶层 **Kernel**（核函数）由两大子模块构成：**Pipeline**（流水线）与 **Epilogue**（尾声操作）。
  - **Pipeline** 关联问题规格 **Problem** 与优化策略 **Policy**，并在实现层提供两条可选路径：**Vendor Optimized Tile Pipeline**（厂商优化的 Tile 流水线）与 **User Customized Tile Pipeline**（用户自定义的 Tile 流水线）；二者统一构建于 **Tile Programming API**（Tile 编程接口）之上。
  - **Policy** 在优化层同样提供两条可选路径：**Vendor-defined Tile Pipeline Optimization**（厂商定义的 Tile 流水线优化）与 **User-customized Tile Pipeline Optimization**（用户自定义的 Tile 流水线优化）；二者统一构建于 **Coordinate Transformation Primitives**（坐标变换原语）之上。

### Slide 14 · Pipeline 与 Policy 的职责划分

![Slide 14：Pipeline 与 Policy 职责详解](/assets/slides/lecture-025/slide-14.jpg)

**标题**：Kernel customization（核函数定制）

左侧分别拆解展示了 **Pipeline**（下分 Vendor Optimized Tile Pipeline 与 User Customized Tile Pipeline）与 **Policy**（下分 Vendor-defined Tile Pipeline Optimization 与 User-customized Tile Pipeline Optimization）的双分支结构；右侧给出两者的精确职责定义：

- **Pipeline**（流水线）
  - 组合数据搬运组件与计算组件（Compose data movement and computation component）。
  - 通过 Tile Programming API 提供直观且高生产力的编程接口（Tile Programming API to provide Intuitive & Productive programming interface）。
- **Policy**（策略）
  - 应用于特定流水线的优化方案（Optimization applied to specific pipeline）。
  - 定义数据搬运组件与计算组件的具体实现方式（Define data movement and computation component）。
  - 通过 Coordinate Transformation Primitives 隐藏底层复杂性（Coordinate Transformation Primitives to hide complexity）。

### Slide 15 · 厂商优化核函数路径

![Slide 15：厂商优化核函数路径](/assets/slides/lecture-025/slide-15.jpg)

**标题**：Vendor optimized kernel（厂商优化核函数）

本页以红色实线标出厂商开箱即用路径，黑色虚线框标出未启用的用户自定义分支：

- **激活链路**（红色实线）：**Kernel** → **Pipeline** + **Epilogue**；Pipeline 接入 **Problem** 与 **Policy**；
  - 流水线分支选择 **Vendor Optimized Tile Pipeline** → **Tile Programming API**；
  - 策略分支选择 **Vendor-defined Tile Pipeline Optimization** → **Coordinate Transformation Primitives**。
- **未启用分支**（黑色虚线）：**User Customized Tile Pipeline** 与 **User-customized Tile Pipeline Optimization** 均处于旁路状态。

该模式适用于直接调用 AMD 厂商深度调优的标准核函数。

### Slide 16 · 用户定制核函数路径

![Slide 16：用户定制核函数路径](/assets/slides/lecture-025/slide-16.jpg)

**标题**：User customized kernel（用户定制核函数）

本页以绿色实线标出用户定制替换路径，黑色虚线框标出被替换的厂商分支，底部两块黑色实线框为共享底层基础设施：

- **用户定制链路**（绿色实线）：**Kernel** → **Pipeline** + **Epilogue**；Pipeline 接入 **Problem** 与 **Policy**；
  - 流水线分支切换为 **User Customized Tile Pipeline**，并对接底层的 **Tile Programming API**；
  - 策略分支切换为 **User-customized Tile Pipeline Optimization**，并对接底层的 **Coordinate Transformation Primitives**。
- **被替换分支**（黑色虚线）：**Vendor Optimized Tile Pipeline** 与 **Vendor-defined Tile Pipeline Optimization**。

### Slide 17 · 用户定制的三个层次与专家维护底座

![Slide 17：用户定制的三个层次划分](/assets/slides/lecture-025/slide-17.jpg)

**标题**：User customized kernel（用户定制核函数）

左侧用浅绿、深绿、金黄三种背景色块将定制架构划分为三个层次，右侧用同色箭头逐一说明各层的适用场景：

1. **浅绿色区域**（涵盖 `Kernel`、`Pipeline`、`Epilogue`、`Policy` 以及下属的 `User Customized Tile Pipeline` 与 `User-customized Tile Pipeline Optimization`）：
   - **如果你想实现一个全新的核函数**（If you want implement a new kernel）。
2. **深绿色区域**（聚焦于 `User Customized Tile Pipeline` 与 `User-customized Tile Pipeline Optimization`）：
   - **如果你想为已有核函数实现一项新的优化**（If you want implement a new optimization to existing kernel）。
3. **金黄色区域**（底层 `Tile Programming API` 与 `Coordinate Transformation Primitives`）：
   - **由 AMDGPU 专家持续维护，助你无痛编写高性能程序**（AMDGPU expert maintain help you programming without tear）。

---

## ROCm Flash-Attention 与生态影响

### Slide 18 · 章节过渡：ROCm Flash-Attention

![Slide 18：章节过渡 ROCm Flash-Attention](/assets/slides/lecture-025/slide-18.jpg)

- **章节标题**：**ROCm Flash-Attention**（右侧配 **AMD** 徽标），引出基于 Composable Kernel 的 ROCm Flash-Attention 片上执行架构与开源生态影响。

### Slide 19 · ROCm Flash-Attention 算法与片上存储映射

![Slide 19：ROCm Flash-Attention 算法与硬件映射](/assets/slides/lecture-025/slide-19.jpg)

**标题**：ROCm Flash-Attention

#### 左上：Algorithm 1 FlashAttention 完整算法（Dao et al., 2022）

- **输入要求**（Require）：HBM 中的矩阵 $\mathbf{Q}, \mathbf{K}, \mathbf{V} \in \mathbb{R}^{N \times d}$，片上 SRAM 容量为 $M$。
- **第 1 行**：设置分块大小 $B_c = \left\lceil \frac{M}{4d} \right\rceil$，$B_r = \min\left(\left\lceil \frac{M}{4d} \right\rceil, d\right)$。
- **第 2 行**：在 HBM 中初始化 $\mathbf{O} = (0)_{N \times d} \in \mathbb{R}^{N \times d}$，$\ell = (0)_N \in \mathbb{R}^N$，$m = (-\infty)_N \in \mathbb{R}^N$。
- **第 3 行**：将 $\mathbf{Q}$ 切分为 $T_r = \left\lceil \frac{N}{B_r} \right\rceil$ 个大小为 $B_r \times d$ 的块 $\mathbf{Q}_1, \dots, \mathbf{Q}_{T_r}$；将 $\mathbf{K}, \mathbf{V}$ 分别切分为 $T_c = \left\lceil \frac{N}{B_c} \right\rceil$ 个大小为 $B_c \times d$ 的块 $\mathbf{K}_1, \dots, \mathbf{K}_{T_c}$ 与 $\mathbf{V}_1, \dots, \mathbf{V}_{T_c}$。
- **第 4 行**：将 $\mathbf{O}$ 切分为 $T_r$ 个 $B_r \times d$ 的块 $\mathbf{O}_1, \dots, \mathbf{O}_{T_r}$，将 $\ell$ 切分为 $T_r$ 个大小为 $B_r$ 的块 $\ell_1, \dots, \ell_{T_r}$，将 $m$ 切分为 $T_r$ 个大小为 $B_r$ 的块 $m_1, \dots, m_{T_r}$。
- **第 5–11 行**（绿色高亮区域）：
  - `for` $1 \le j \le T_c$ `do`
    - 从 HBM 加载 $\mathbf{K}_j, \mathbf{V}_j$ 至片上 SRAM。
    - `for` $1 \le i \le T_r$ `do`
      - 从 HBM 加载 $\mathbf{Q}_i, \mathbf{O}_i, \ell_i, m_i$ 至片上 SRAM。
      - 片上计算 $\mathbf{S}_{ij} = \mathbf{Q}_i \mathbf{K}_j^T \in \mathbb{R}^{B_r \times B_c}$。
      - 片上计算 $\tilde{m}_{ij} = \operatorname{rowmax}(\mathbf{S}_{ij}) \in \mathbb{R}^{B_r}$，逐元素计算 $\tilde{\mathbf{P}}_{ij} = \exp(\mathbf{S}_{ij} - \tilde{m}_{ij}) \in \mathbb{R}^{B_r \times B_c}$，并计算 $\tilde{\ell}_{ij} = \operatorname{rowsum}(\tilde{\mathbf{P}}_{ij}) \in \mathbb{R}^{B_r}$。
      - 片上计算 $m_i^{\text{new}} = \max(m_i, \tilde{m}_{ij}) \in \mathbb{R}^{B_r}$ 与 $\ell_i^{\text{new}} = e^{m_i - m_i^{\text{new}}} \ell_i + e^{\tilde{m}_{ij} - m_i^{\text{new}}} \tilde{\ell}_{ij} \in \mathbb{R}^{B_r}$。
- **第 12–13 行**（浅红色高亮区域，标示传统外层遍历 $K/V$ 时每轮内循环需反复将结果写回 HBM 的瓶颈）：
  - 将 $\mathbf{O}_i \leftarrow \operatorname{diag}(\ell_i^{\text{new}})^{-1}\left(\operatorname{diag}(\ell_i) e^{m_i - m_i^{\text{new}}} \mathbf{O}_i + e^{\tilde{m}_{ij} - m_i^{\text{new}}} \tilde{\mathbf{P}}_{ij} \mathbf{V}_j\right)$ 写回 HBM。
  - 将 $\ell_i \leftarrow \ell_i^{\text{new}}$，$m_i \leftarrow m_i^{\text{new}}$ 写回 HBM。
- **第 14–16 行**：`end for`；`end for`；`Return` $\mathbf{O}$。

#### 左下图例与右侧 ROCm 硬件执行映射

四色图例对应数据所处的物理存储层级：
- **橙色**：Store to HBM（写回 HBM）
- **绿色**：Load from HBM（从 HBM 加载）
- **浅蓝色**：In Shared memory data（驻留于共享内存 / LDS 的数据）
- **浅黄色**：In Register data（驻留于寄存器的数据）

右侧数据流图展示了 ROCm Flash-Attention 的两级并行与存储驻留策略：

| 矩阵张量 | 并行维度 | 存储层次路径（对应图例颜色） | 关键设计要点 |
| :--- | :--- | :--- | :--- |
| $\mathbf{Q}$ | **Inter-WGP Parallelism**（WGP 间按行块并行） | HBM（绿）→ Register（黄） | 每个 WGP 负责固定的 $\mathbf{Q}$ 行块，读入后全程驻留寄存器 |
| $\mathbf{K}^T$ | **Intra-WGP Loop**（WGP 内沿列块横向循环） | HBM（绿）→ Shared Memory（蓝）→ Register（黄） | 经共享内存缓冲复用后送入寄存器参与矩阵乘 |
| $\mathbf{P} = \operatorname{softmax}(\mathbf{S})$ | **Intra-WGP Loop**（WGP 内横向推进） | 全程驻留 Register（黄） | 在寄存器中就地完成 Softmax，不落盘至共享内存或 HBM |
| $\mathbf{V}$ | **Intra-WGP Loop**（WGP 内沿行块纵向循环） | HBM（绿）→ Shared Memory（蓝）→ Register（黄） | 经共享内存加载进寄存器，与 $\mathbf{P}$ 相乘累加 |
| $\mathbf{O}$ | **Inter-WGP Parallelism**（与 $\mathbf{Q}$ 行块一一对应） | 寄存器在线累加 → 循环结束后一次性 **Store to HBM**（橙） | 消除原始 Algorithm 1 第 12–13 行的反复 HBM 写回开销 |

### Slide 20 · 生态影响力

![Slide 20：Composable Kernel 的生态影响力](/assets/slides/lecture-025/slide-20.jpg)

**标题**：Impact（生态影响）

本页汇集了 8 项来自开源框架、代码仓库与官方技术博客的落地案例截图：

1. **PyTorch TorchInductor 原生后端**（右上，`pytorch/torch/_inductor/config.py`，第 254–260 行，高亮第 259 行）：
   ```python
   # Specify candidate backends for gemm autotune.
   # Possible choices are combinations of: ATen, Triton, CUTLASS, CK, CPP.
   # ATen: default Pytorch ATen kernels.
   # Triton: Triton templates defined in torch inductor (AMD and NVidia GPUs).
   # CUTLASS: Cutlass templates and kernels (NVidia GPUs only).
   # CK: Composable Kernel templates and kernels (AMD Instinct GPUs only).
   # CPP: CPP templates and kernels for CPU.
   ```
   在 TorchInductor 的 GEMM 自动调优候选后端中，`CK`（仅限 AMD Instinct GPU 的 Composable Kernel 模板与核函数）与 `ATen`、`Triton`、`CUTLASS`、`CPP` 并列。
2. **FlashAttention-2 官方 ROCm 集成 PR**（右中上）：
   - `Support AMD ROCm on FlashAttention 2 #1010`（状态：Open；作者 `rocking5566` 请求将 `ROCm:ck_tile` 分支的 34 个提交合并至 `Dao-AILab:main`）。
3. **AMD Community AI 技术博客**（左上，2022 年 10 月 26 日，作者 Liu Chao，阅读量 14K）：
   - *AMD Composable Kernel library: efficient fused kernels for AI apps with just a few lines of code*（AMD Composable Kernel 库：仅用数行代码为 AI 应用构建高效融合核函数）。
4. **Meta xFormers 官方 API 文档**（左中）：
   - `CLASS xformers.ops.fmha.ck.FwOp [SOURCE]` —— 基于 Composable Kernel 的 xFormers 多头注意力前向核函数；
   - `CLASS xformers.ops.fmha.ck.BwOp [SOURCE]` —— 基于 Composable Kernel 的 xFormers 多头注意力反向核函数。
5. **AMD GPUOpen 官方公告**（右中，2023 年 5 月 23 日）：
   - *AMD support for Microsoft® DirectML optimization of Stable Diffusion*（AMD 支持微软 DirectML 对 Stable Diffusion 的推理优化）。
6. **MosaicML 生态博客**（左下，2023 年 6 月 30 日，作者 Abhi Venigalla）：
   - *Training LLMs with AMD MI250 GPUs and MosaicML*（基于 AMD MI250 GPU 与 MosaicML 训练大语言模型）；正文宣布借助 PyTorch 2.0 与 ROCm 5.4，可在 AMD MI250 加速器上零代码修改、开箱即用地实现高性能 LLM 训练。
7. **AMD Instinct 官方博客**（下中，作者 Ian Ferreira，阅读量 30.5K）：
   - *Competitive performance claims and industry leading Inference performance on AMD Instinct MI300X*（AMD Instinct MI300X 上极具竞争力的性能声明与业界领先的推理性能）。
8. **Microsoft Azure / ONNX Runtime 博客**（右下，作者 Tianlei Wu，发布于 Microsoft Azure）：
   - *Accelerating Stable Diffusion Inference with ONNX Runtime*（使用 ONNX Runtime 加速 Stable Diffusion 推理）。

### Slide 21 · 参考文献与官方资源

![Slide 21：参考文献与官方资源链接](/assets/slides/lecture-025/slide-21.jpg)

**标题**：Reference（参考资料）

1. **FlashAttention 原始论文**：Dao, Tri, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. *“FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.”* arXiv, June 23, 2022. [https://doi.org/10.48550/arXiv.2205.14135](https://doi.org/10.48550/arXiv.2205.14135)
2. **获取 Composable Kernel 源码**（To get access of Composable Kernel）：[https://github.com/ROCm/composable_kernel](https://github.com/ROCm/composable_kernel)
3. **Composable Kernel 官方文档**（For Composable Kernel document）：[https://rocm.docs.amd.com/projects/composable_kernel/en/latest/](https://rocm.docs.amd.com/projects/composable_kernel/en/latest/)
4. **AMDGPU 架构文档**（AMDGPU architecture document）：[https://gpuopen.com/amd-gpu-architecture-programming-documentation/](https://gpuopen.com/amd-gpu-architecture-programming-documentation/)

---

## 问答、版权声明与封底

### Slide 22 · 问答环节

![Slide 22：问答环节 Q&A](/assets/slides/lecture-025/slide-22.jpg)

- 左上角展示 **AMD** 徽标，页面正中为 **Q&A**，进入现场问答与讨论环节。

### Slide 23 · 版权与免责声明

![Slide 23：版权与免责声明](/assets/slides/lecture-025/slide-23.jpg)

**标题**：COPYRIGHT AND DISCLAIMER（版权与免责声明）

- **版权归属**：©2024 Advanced Micro Devices, Inc. 保留所有权利（All rights reserved）。
- **商标声明**：AMD、AMD 箭头徽标、`[按 AMD 商标声明与归属指南以字母顺序列出材料中使用的所有其他 AMD 商标]`（注：原幻灯片保留了红色模板占位提示文本 `[insert all other AMD trademarks used in the material IN ALPHABETICAL ORDER here per AMD's Guidelines on Using Trademark Notice and Attribution]`）及其组合均为 Advanced Micro Devices, Inc. 的商标。本出版物中出现的其他产品名称仅用于识别目的，可能为各自公司的商标。
- **信息准确性与变更声明**：本文件所呈现的信息仅供参考，可能包含技术上的不准确、遗漏及排版错误。本文所含信息随时可能发生变化，并可能因多种原因而不再准确，包括但不限于产品与路线图变更、元器件与主板版本变更、不同制造商之间的新型号及/或产品差异、软件变更、BIOS 刷写、固件升级或类似情形。任何计算机系统均存在无法被完全预防或消除的安全漏洞风险。AMD 不承担更新或以其他方式更正、修订本信息的义务；但 AMD 保留随时修订本信息并更改本文件内容的权利，且无义务向任何人通知此类修订或变更。
- **无担保与责任限制**：本信息按“现状”（"AS IS"）提供。AMD 对本文件的内容不作任何陈述或保证，亦不对本信息中可能出现的任何不准确、错误或遗漏承担任何责任。AMD 明确否认任何关于非侵权、适销性或特定用途适用性的默示保证。在任何情况下，AMD 均不对任何人因信赖或使用本文件所含信息而产生的任何直接、间接、特殊或其他后果性损害承担任何责任，即使 AMD 已被明确告知可能发生此类损害。

### Slide 24 · 封底

![Slide 24：封底 AMD 徽标](/assets/slides/lecture-025/slide-24.jpg)

- 纯白底色居中展示 **AMD** 品牌徽标，全讲结束。
