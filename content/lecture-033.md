本讲由微软亚洲研究院（MSRA）**Lei Wang** 于 2024 年 10 月 26 日在 GPU MODE 社区主讲，完整拆解混合精度低比特深度学习编译系统 **Ladder**（OSDI 2024）与运行时混合精度内核库 **BitBLAS** 的核心抽象、自动张量化、硬件对齐布局推导与传播、向量化快速反量化、动态形状内核调优以及 NVIDIA / AMD 跨平台性能评估，并结合社区落地反馈介绍向 **TileLang** 的演进路线。配套开源代码与教程见 [microsoft/BitBLAS](https://github.com/microsoft/BitBLAS)。

---

## 1. 封面与课程大纲

### Slide 01 · 封面：BitBLAS 与高效低精度深度学习计算

![Slide 01：BitBLAS 与高效低精度深度学习计算](/assets/slides/lecture-033/slide-01.jpg)

- **社区平台**：GPU MODE Community
- **演讲主题**：**BitBLAS：赋能高效低精度深度学习计算**（*BitBLAS: Enabling Efficient Low-Precision Deep Learning Computing*）
- **主讲人**：Lei Wang（`/leɪ wɑːŋ/`）
- **联系邮箱**：`leiwang1999@outlook.com`
- **演讲日期**：2024 年 10 月 26 日

---

### Slide 02 · 课程大纲

![Slide 02：课程大纲](/assets/slides/lecture-033/slide-02.jpg)

本讲内容按四个递进模块组织（前三个蓝色模块为系统原理与实验分析，第四个紫色模块为配套交互式代码实战）：

1. **背景：混合精度计算**（*Background: Mixed-Precision Computing*）
2. **介绍：BitBLAS 与 Ladder 的系统设计**（*Introduction: Design of BitBLAS/Ladder*）
3. **实验评估：NVIDIA 与 AMD 平台上的端到端及单算子性能**（*Experiments (End2End/OP): NVIDIA/AMD*）
4. **Jupyter 实战教程：BitBLAS、Ladder 与 Tile Language**（*Tutorials in Jupyter: BitBLAS\Ladder\Tile Language*）

---

## 2. 背景：混合精度低比特计算的趋势、挑战与核心洞察

### Slide 03 · 更大规模、更少比特：模型演进与低比特量化范式

![Slide 03：更大规模与更低位宽趋势](/assets/slides/lecture-033/slide-03.jpg)

#### 1. 模型规模扩张与数值位宽持续下探

从传统前馈神经网络、文生图模型 **Stable Diffusion** 到大语言模型 **LLaMA-65B**、**LLaMA-2-70B**、**LLaMA-3-400B**，模型参数规模持续攀升，推动数值表示沿以下路径不断压缩：

$$\text{FP32} \longrightarrow \text{FP16} \longrightarrow \text{FP8} \longrightarrow \text{MXFP} \longrightarrow \text{INT4} \longrightarrow \text{FP4} \longrightarrow \text{INT1} \longrightarrow \cdots$$

右上角的 Hugging Face 平台快照直观反映了开源社区低比特模型的爆发式增长：在 2024 年 6 月 28 日（Snapshot @June 28th）至 7 月 4 日（Snapshot @July 4th）的短短一周内，4-bit 量化模型总数从 **5,017** 个跃升至 **5,244** 个（单周新增超过 **200** 个 4-bit 模型，示例条目为 `unsloth/llama-3-8b-Instruct-bnb-4bit`，下载量 444k）。

#### 2. 传统量化与大模型量化范式的转变

左下角对比了两种截然不同的量化动机与计算形态：

- **传统量化**（Conventional Quantization）：$\text{DNN} \xrightarrow{\text{quant}} \text{高效硬件指令}$（例如 `INT8 × INT8` Tensor Core），核心诉求是借助同构低精度计算指令提升算力吞吐。
- **LLM 时代量化**：$\text{LLM} \xrightarrow{\text{quant}} \text{高效显存利用}$（例如 `FP16 × INT4`、`FP16 × INT2` 等权重量化混合精度），核心诉求转向缓解巨大的权重显存占用与访存带宽瓶颈。以 FP16 精度部署 **LLaMA-2-7B** 为例，仅承载模型权重就至少需要 **14 GB** 显存。

| 模型（Model） | FP16 权重文件体积（Checkpoint） |
| :--- | :--- |
| LLaMA-7B | 13 GB |
| LLaMA-13B | 37 GB |
| LLaMA-30B | 76 GB |
| LLaMA-65B | 122 GB |

#### 3. 前沿研究不断推进极低比特边界

右下角标红指出：**近期研究已将低比特量化的边界推向极致**（*Recent research has pushed the boundaries of low-bit!*）。

- **帕累托精度曲线解读**：纵轴为 `HumanEval Pass@1`（0–70%），横轴为模型总比特数 `Total Model Bits`（$10^{10}$ 至 $10^{11}$ 比特），对比了 16-bit 基线以及 OmniQuant、LLM-QAT 与 **BitDistiller**（Ours）在 3-bit 和 2-bit 下的表现。在同等总比特预算下，3-bit BitDistiller 曲线显著领先同比特基线并在 $10^{11}$ 比特处逼近 70%，2-bit BitDistiller 亦大幅超越 2-bit OmniQuant 与 LLM-QAT（提升至约 46%）。
- **代表性量化算法位宽谱系**（带 `*` 标注微软亚洲研究院 MSRA 研究工作）：
  - **8-bit**：SmoothQuant
  - **4-bit**：AutoGPTQ
  - **3-bit / 2-bit**：BitDistiller*
  - **1.58-bit**：BitNet-1.58bits*
  - **1-bit**：BitNet*、OneBit

---

### Slide 04 · 低精度计算的硬件演进与三大核心挑战

![Slide 04：硬件演进与三大核心挑战](/assets/slides/lecture-033/slide-04.jpg)

#### 1. LLM 量化矩阵乘的组合爆炸图景（左上）

在大模型核心算子（`Quant MatMul`、`Quant Flash Atten` 等）中，**激活数据类型**（`FP32`、`FP16`、`INT8`、`...`）、**权重数据类型**（`FP16`、`FP8` 多种格式、`INT4`、`NF4`、`...`）与**硬件后端**（`Ampere`、`Volta`、`RDNA`、`CDNA`、`...`）之间存在全连接笛卡尔积关系，构成庞大的潜在组合空间（*Potential Combinations of Quant MatMul in LLM*）。

#### 2. 低精度计算的硬件演进（左下）

NVIDIA GPU 在十年间实现了从 **M60 上 FP32** 到 **B200 上 FP4** 约 **1000×** 的峰值算力飞跃（*1000X Speedup in 10 years: From FP32@M60 to FP4@B200*）：

| 年份 | 架构（NVIDIA GPU） | 新增低精度硬件计算指令 | 峰值算力锚点 |
| :---: | :--- | :--- | :--- |
| 2014 | Maxwell | `FP32 FMA` | FP32: 9 TFLOPS |
| 2016 | Pascal | `+FP16 HFMA2`、`+INT8 DP4A` | — |
| 2017 | Volta | `+FP16 HMMA` | — |
| 2020 | Ampere | `+TF32 HMMA`、`+BF16 HMMA`、`+INT8/4/2 IMMA`、`+INT1 BMMA` | — |
| 2022 | Hopper | `+FP8 QMMA` | — |
| 2024 | Blackwell | `+FP6 MMA`、`+FP4 MMA` | FP32: 80 TFLOPS / FP4: 9000 TFLOPS |

#### 3. 三大核心工程挑战（右上）

1. **软件层缺乏对新型数值精度的支持**（*Unsupported numerical precision in software*）：NF4、AF4、MXFP 等新型自定义数据类型层出不穷，现有软件栈难以原生表达。
2. **硬件层缺乏对应混合精度计算指令**（*Unsupported compute inst. in hardware*）：绝大多数 GPU 硬件并不具备原生的 `FP16 × INT4` 计算单元。
3. **组合爆炸且极难优化**（*Combination explosion and hard to optimize*）：尽管芯片厂商与开源开发者已投入大量精力，手工覆盖并极致调优所有精度与硬件组合依然代价高昂。

#### 4. 现有厂商库与机器学习编译器的支持现状（右下）

下表汇总了主流厂商库（cuBLAS、rocBLAS）与机器学习编译器（AMOS、TensorIR、Roller）在 V100、A100 和 MI250 上对不同精度组合的硬件峰值算力利用率（`X` 表示不支持）：

| 库 / 编译器（Data Type / GPU） | $W_{\text{FP16}}A_{\text{FP16}}$ (V100) | $W_{\text{FP16}}A_{\text{FP16}}$ (A100) | $W_{\text{FP16}}A_{\text{FP16}}$ (MI250) | $W_{\text{INT8}}A_{\text{INT8}}$ (V100) | $W_{\text{INT8}}A_{\text{INT8}}$ (A100) | $W_{\text{INT8}}A_{\text{INT8}}$ (MI250) | $W_{\text{FP8}}A_{\text{FP8}}$ (V100/A100/MI250) | $W_{\text{NF4}}A_{\text{FP16}}$ (V100/A100/MI250) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **cuBLAS** | 78% | 87% | X | X | 68% | X | X | X |
| **rocBLAS** | X | X | 46% | X | X | 75% | X | X |
| **AMOS** | 64% | 38% | X | X | 45% | X | X | X |
| **TensorIR** | 67% | 56% | 22% | X | X | X | X | X |
| **Roller** | 50% | 70% | 29% | X | X | X | X | X |

---

### Slide 05 · 核心洞察：内存系统与计算指令的双重兼容性

![Slide 05：内存系统与计算指令的双重兼容性洞察](/assets/slides/lecture-033/slide-05.jpg)

#### 1. 两个关键硬件观察（左栏）

- **关键观察一：内存系统具有兼容性**（*Key Observation 1: The memory system has compatibility.* — 回答 **How?**）
  - 内存系统只需将任意自定义数据类型打包为**定宽不透明数据块**（Opaque Fixed-Width Data Block）即可完成存储。
  - 如图示，一个 **8-bit 存储块**（`8bit storage`）可以通过类型重解释（`reinterpret`）被无缝映射为 `2×int4`、`2×nf4` 或 `1×int8` 等任意自定义位宽类型（*Can be reinterpreted into arbitrary datatypes*）。
- **关键观察二：计算指令具有兼容性**（*Key Observation 2: The compute inst. has compatibility.* — 回答 **Which?**）
  - 绝大多数自定义低比特数据类型都可以**无损转换**为现有硬件计算单元原生支持的更宽标准数据类型进行运算。
  - 如图示，虽然硬件不支持直接执行 `FP16 × INT4`（图中乘法节点右侧标有红叉），但 `INT4` 与 `FP16` / `FP32` 均**无损兼容**（*Losslessly compatible with FP16/FP32*）：既可将 `INT4` 无损升维为 `FP16` 执行 `FP16 × FP16`，也可将两侧同时升维为 `FP32` 执行 `FP32 × FP32`。

#### 2. 混合精度 GEMM 执行流对比（右栏）

以混合精度矩阵乘为例：

$$C[M,N]@\text{FP16} = A[M,K]@\text{FP16} \times B[N,K]@\text{FP8}, \quad M=2,\; N=2,\; K=4$$

- **上方朴素执行流的问题**：
  - 数据从 `L2: 8-byte` 加载到 `L1: 8-byte` 时两侧访存正常（绿色笑脸）；
  - 当 `L0: ldm.m2n2.f16` 从 L1 读取数据进入计算核心 `Core: mma.m2n2k2.f16` 时，暴露出两大冲突：
    1. **数据布局不匹配**（Data layout mismatch）：矩阵 $A$ 在 L1 中按行存储，每条 8-byte 缓存行存放 4 个 FP16 元素（`A00 A01 A02 A03` 与 `A10 A11 A12 A13`）。加载 `2×2` 子块 `(A00, A01; A10, A11)` 时跨越两行且每行仅用一半，导致加载带宽利用率骤降至 **50%**（红色哭脸）；
    2. **数据类型不匹配**（Data type mismatch）：`ldm.m2n2.f16` 无法直接加载 FP8（*Not Support for FP8*），且 `mma.m2n2k2.f16` 不支持 `FP16 × FP8` 运算（*Not Support for FP16 X FP8*）。
- **下方利用兼容性的优化执行流**（*Leverage Compatibility*）：
  - **矩阵 $A$ 路径**：在从 L2 加载至 L1 的过程中融合**布局变换**（*Transform layout in Load*），将 `A00, A01, A10, A11` 连续排布在同一条 8-byte 缓存行内（`A02, A03, A12, A13` 排布在下一行），消除跨行浪费；
  - **矩阵 $B$ 路径**：在加载过程中同时融合**布局变换与数据类型转换**（*Transform layout and data type in Load*），将 FP8 转为 FP16 并按 `(B00, B01, B10, B11)` 与 `(B02, B03, B12, B13)` 紧凑重排；
  - 最终 L2 $\rightarrow$ L1、L1 $\rightarrow$ L0 与 Core MMA 全链路均实现满带宽无冲突执行（全流程绿色笑脸）。

---

### Slide 06 · 借助机器学习编译解耦数据类型与硬件计算

![Slide 06：通过机器学习编译分离数据类型与硬件计算](/assets/slides/lecture-033/slide-06.jpg)

#### 1. 传统机器学习编译器（左栏：Conventional MLC）

传统机器学习编译器（以 TVM、TensorIR、MLIR 为代表）的核心设计哲学是**计算与调度分离**（*Separate Compute from Schedule*），其四阶段流水线如下：

1. **类 Python 领域特定语言**（A Python Like DSL）：高层描述张量计算逻辑；
2. **中间表示**（Intermediate representation）：下沉为 `TensorIR`、`MLIR` 等结构化 IR；
3. **程序变换**（Transformation）：施加循环展开（`Loop unroll`）、向量化（`vectorize`）等调度原语；
4. **多硬件后端**（Backend）：针对不同目标硬件生成底层源码或可执行文件。

#### 2. 扩展至混合精度低比特编译的愿景与现实瓶颈（右栏）

类比传统 MLC，面对激活类型（`FP32`/`FP16`/`INT8`/`...`）× 权重类型（`FP16`/`FP8`/`INT4`/`NF4`/`...`）× 硬件后端（`Ampere`/`Volta`/`RDNA`/`CDNA`/`...`）的组合爆炸：

- **核心设计目标**：我们需要一套**通用类型表示**（*We need a universe Type Representation to hide the conversion and do efficient codegen.*），在编译器内部隐藏底层类型转换细节并自动生成高性能代码。
- **现实痛点**：然而，**即便在硬件原生支持的指令精度下，现有机器学习编译系统的生成性能依然不尽如人意**（*However, the performance of current machine learning compilation tasks is still unsatisfactory, even under hardware-supported instructions.*）。

---

## 3. 设计：Ladder 与 BitBLAS 的编译抽象与核心优化

### Slide 07 · 现有编译系统的瓶颈：数据布局感知的缺失

![Slide 07：现有编译系统未能充分利用计算单元性能的根因](/assets/slides/lecture-033/slide-07.jpg)

#### 1. RTX 3090 Tensor Core 矩阵乘性能差距（左上）

柱状图展示了 RTX 3090 Tensor Core 上不同矩阵乘形状（`M1`–`M5`）相对于 `cuBLAS`（1.0 虚线基线）的加速比：

- **CUTLASS**：达到 cuBLAS 的 **1.00×–1.08×**；
- **AMOS** 与 **TensorIR**：仅能达到 cuBLAS 性能的 **60%–80%**（在 M2 形状上 AMOS 甚至低于 50%）。

#### 2. 决定 GEMM 性能的两大核心因素（左下）

1. **高效分块**（`1) Efficient Tiling`）——控制计算访存比、缓存占用大小与寄存器占用大小：**现有 MLC 原语能够处理**（✓）。
2. **充分利用访存带宽**（`2) Utilize Bandwidth`）——构建更优的内存访问模式（*Better Memory Access pattern*）：**现有 MLC 原语无法处理**（✗）。

#### 3. 多级存储访问冲突与 Swizzling 规则难题（右侧）

**简单的线性访存模式难以同时满足各级存储体系的严苛需求**（*Simple memory accesses struggle to meet the demands of various storage levels simultaneously.*）：

- **GMEM（全局显存）**：期望合并访存（*expect coalesced access*）；
- **SMEM（共享内存）**：期望无 Bank 冲突（*expect free bank conflict*）；
- **REG（寄存器）**：期望元素排布严格对齐硬件指令布局（*align with instruction*）。

右上图展示了 `ldmatrix` 指令的线程访存映射：图 **(a)** 为每个线程从共享内存读取的 8 个 FP16 连续元素（线程 `T0–T15`、`T16–T31` 按行分布），图 **(b)** 为执行 `ldmatrix` 后各线程寄存器最终收到的 8 个元素排布。

右下图引用 **NVIDIA GTC 2020** 公布的 *8-Bit Tensor Cores Shared Memory Swizzling 规则*，展示了从 `GLOBAL MEM`（每线程加载 128-bit）经异或交错重排写入 `SHARED MEM`（每线程存储 128-bit）的复杂映射代码：

```cpp
int lane = threadIdx.x % 32;
int c = lane % 8;
int s = lane / 8;

int smem_row = (c & 1) | ((c >> 1) & 2);
int bank = ((c << 1) & 4) | s ^ smem_row;
int smem_offset = smem_row * ldm_smem + bank;
```

此类规则极难手工推导（*It's hard to get the rule*），学术界也曾为此提出专门工作如 **Swizzle Inventor**（ASPLOS 2021）与 **Graphene**（ASPLOS 2023）。

#### 4. 底部核心洞见

> **洞见**：编译器抽象必须能够感知并直接操纵张量的数据布局！（*Insight: The Abstract needs to be aware of and manipulate the data layout of tensors!*）

---

### Slide 08 · 以张量为中心的系统抽象：tType、tTile 与四大调度原语

![Slide 08：以张量为中心的系统抽象与四大调度原语](/assets/slides/lecture-033/slide-08.jpg)

#### 1. 核心数据结构定义（左上）

Ladder 定义了三项以张量为中心的底层数据结构：

```cpp
class tType {
    TileShape shape;
    size_t nElemBits;
    struct metaData;
    map<tType, prim_func> ctypes;
};

class tTile {
    TileShape shape;
    tType type;
    struct metadata;
};

struct IndexMap {
    Array initial_indices;
    Array final_indices;
};
```

其中 `tType` 通过 `nElemBits` 与 `ctypes` 映射表统一描述任意位宽的数据类型及其向标准类型的转换原语函数；`tTile` 绑定形状、类型与元数据；`IndexMap` 显式刻画布局变换前后的坐标索引映射。

#### 2. 四大 `tTile` 调度原语（右上：Four tTile Schedule Primitives）

| 调度原语签名 | 图示与语义说明 |
| :--- | :--- |
| `tTile slice(tTile, index, shape, output_shape);` | 从完整张量块中按偏移 `index` 与尺寸 `shape` 切分子块并重塑为 `output_shape` |
| `tTile Convert(tTile, scope, c_func);` | 在指定存储层级 `scope` 调用转换函数 `c_func` 完成数据类型转换（图示 `INT4Bit -> FLOAT16`） |
| `tTile Pad(tTile, pad_shape, pad_value);` | 对张量边界执行填充，使非对齐维度满足硬件指令要求 |
| `tTile TransformLayout(tTile, scope, index_map);` | 在指定存储层级 `scope` 按 `index_map` 对张量元素重排布局 |

#### 3. 混合精度计算表达式示例（中左）

使用 `tTile` 声明一个 $M=32, N=32, K=63$ 的 `FP16 × NF4` 混合精度矩阵乘（FP32 累加、最终输出 FP16）：

```python
C = compute(
    (M, N),
    lambda i, j: (sum A[i, k]@FP16 * B[j, k]@NF4)@FP32)@FP32@FP16
)
# where M=32, N=32, K=63
```

#### 4. 基于 `tTile` 原语的 NVIDIA GPU 调度执行计划（下方）

左下总结该抽象的价值：**通用类型系统**（A General Type System）与 **面向 tTile 的调度原语**（Schedule Primitives For tTile）相结合，使机器学习编译器能够跨不同算子与多级存储层统一调度张量。

右下展示了上述表达式在 NVIDIA GPU 四级存储金字塔（**L2 `[32]@1B`** $\rightarrow$ **L1 `[32]@4B`** $\rightarrow$ **L0 `[16,2]@16B`** $\rightarrow$ **Core `[16,16]@FP16`**）上的完整执行计划，右侧同步给出了权重张量块从 `NF4` 经填充转换为 `FP16`、布局重排后再经 `mma` 累加为 `FP32` 输出块 $C$ 的流转视图：

```cpp
for L1_iter in L2_tTile.split(L1_tTile):
    // Load A and B from L2 to L1
    L1_A = TransformLoad_L1A(L1_iter.L2_A);
    L1_B = TransformLoad_L1B(L1_iter.L2_B);
    for L0_iter in L1_tTile.split(L0_tTile):
        // Load A and B from L1 to L0 with ldmatrix
        L0_A = TransformLoad_L0A(L0_iter.L1_A);
        L0_B = TransformLoad_L0B(L0_iter.L1_B);
        // Compute with mma instruction
        L0_C = Compute(L0_A, L0_B);
    // Store C to L2
    TransformStore_L0C(L0_C, L2_C);

tTile Compute(tTile_A, tTile_B):
    ret = mma.f16.f32(tTile_A, tTile_B);
    return ret;

tTile TransformLoad_L0B(tTile):
    // slice with ldmatrix, m8n8x4
    ret = slice(tTile, 0, [4, 64], [16, 16]);
    return ret;

tTile TransformLoad_L1B(tTile):
    t0 = slice(tTile, 0, [16, 63], [16, 63]);
    t1 = pad(t0, [0, 0, 0, 1]);
    t2 = convert(t1, FP16);
    ret = transform_layout(t2, map_func);
    return ret;
```

---

### Slide 09 · tTile-Graph 与扩展后的三大编译设计空间

![Slide 09：tTile-Graph 抽象与三大新设计空间](/assets/slides/lecture-033/slide-09.jpg)

本页展示了面向 LLaMA 端到端优化的 **`tTile-Graph`** 抽象，它实现了跨算子乃至跨不同内存层级的更细粒度联合控制。

#### 1. 从 DNN 计算图下沉至 `tTile-Graph`

- **上层 DNN 计算图**（DNN Graph From LLAMA）：`Operators -> Element-wise Mul -> MatMul -> Operators`。
- **下沉后的 `tTile-Graph`**（Lowered tTile-Graph，橙色箭头代表 `tTile` 数据流）：
  - `Element-wise Mul` 对应 **`tTile-Operator A`**（映射到 `HFMA2` 指令）：数据经 `GMEM -> Reg -> HFMA2 -> Reg -> [Deduced Layout] -> GMEM` 流转；
  - `MatMul` 对应 **`tTile-Operator B`**（映射到 `MMA.M16N8K16` 指令）：左操作数经 `GMEM -> SMEM -> Reg -> MMA`（同时将 `SMEM` / `GMEM` 推导出的目标布局通过蓝色 `propagate` 箭头反向传播给 `tTile-Operator A` 的输出），右操作数 `Constant Weight` 经 `GMEM -> SMEM -> [dequant] -> Reg -> MMA`，计算结果写入输出 `Reg`。

#### 2. 显著拓宽的三大调度设计空间

这些抽象大幅扩展了深度神经网络计算的调度空间（*These abstractions enlarge the scheduling space for DNN computation!*）：

1. **设计空间 1**（Design Space 1）：每个 `tTile` 应采用何种数据布局？（*What's the data layout for each tTile?*）
2. **设计空间 2**（Design Space 2）：应当选用哪条硬件计算指令？（*Which Instructions should we use?*）
3. **设计空间 3**（Design Space 3）：数据类型转换（反量化 `dequant`）应当在哪个阶段发生？（*When should type convert happens?*）

右下角附论文二维码：**OSDI 2024' Ladder**（*More detail, download*）。

---

### Slide 10 · 计算到硬件指令的自动归一化与张量化

![Slide 10：计算自动归一化与硬件指令匹配](/assets/slides/lecture-033/slide-10.jpg)

#### 1. 比特最近邻指令匹配（上方：Bit-nearest instruction matching）

根据指令的计算模式与硬件吞吐能力，自动匹配最合适的目标转换指令与数据类型（*Matches the instruction type to be converted based on the instruction computation pattern and throughput*）。如左上图所示，`INT4` 可按计算模式分别转换并映射到 `FMA`（`FP32`）、`HFMA2`（`FP16`）或 `HMMA`（`FP16`）。

右上表列出了 RTX 3090 硬件指令数据库中的典型算力与计算语义：

| 设备（Device） | 指令（Inst） | 数据类型（Data Type） | 峰值吞吐（TFLOPS/OPS） | 计算表达式（Expression） |
| :--- | :--- | :--- | :---: | :--- |
| RTX 3090 | `DFMA` | `FLOAT64` | 8.9 TFLOPS | `D[0] = A[0] * B[0] + C[0]` |
| RTX 3090 | `FMA` | `FLOAT32` | 35.6 TFLOPS | `D[0] = A[0] * B[0] + C[0]` |
| RTX 3090 | `IMAD` | `INT32` | 17.8 TOPS | `D[0] = A[0] * B[0] + C[0]` |
| RTX 3090 | `HFMA2` | `FLOAT16` | 35.6 TFLOPS | `D[0:2] = A[0:2] * B[0:2] + C[0:2]` |
| RTX 3090 | `DP4A` | `INT8` | 71.2 TOPS | `D[0] = dot(A[0:4], B[0:4]) + C[0]` |
| RTX 3090 | `HMMA.m16n8k16.f16` | `FLOAT16` | 142 TFLOPS | `D[0:16, 0:16] = dot(A[0:4], B[0:4]) + C[0]` |
| RTX 3090 | `IMMA.m16n8k32.s8` | `INT8` | 284 TOPS | `D[0:16, 0:16] = dot(A[0:4], B[0:4]) + C[0]` |

#### 2. 基于迭代器的表达式自动归一化（中部：Iterator-based auto expr normalization）

该机制用于自动探索任意自定义算子（如卷积 `conv`、模板计算 `stencil`）能否被张量化为目标硬件矩阵乘指令（配套实战教程：**Tutorial: Auto Tensorize**）。以将 `conv2d` 归一化为 Tensor Core 指令为例：

- **(a) 原始 `conv2d` 表达式**：
  ```python
  for {n, k, p, q} in domain{128, 64, 112, 112}:
      for {c, r, s} in domain{3, 7, 7}:
          out[n, k, p, q] += input[n, c, p + r, q + s] * weight[k, c, r, s]
  ```
- **(b) 目标 Tensor Core 指令表达式**：
  ```python
  for {i, j, k} in domain{16, 16, 8}:
      out[i, j] += input[i, k] * weight[k, j]
  ```
- **(c) 按迭代器访问模式分类与融合**（Classified by iterators）：
  - 仅出现在输出与输入中的空间轴 `{n, p, q}` $\xrightarrow{\text{Fuse}}$ **`iter.I`**
  - 仅出现在输出与权重中的输出通道轴 `{k}` $\xrightarrow{\text{Fuse}}$ **`iter.J`**
  - 仅出现在输入与权重中的归约轴 `{c, r, s}` $\xrightarrow{\text{Fuse}}$ **`iter.K`**
- **(d) 自动归一化后的 `conv2d` 程序**：
  ```python
  for {n, p, q, r, s, c} in domain{128, 112, 112, 7, 7, 3}:
      input1[n * 12544 + p * 112 + q, r * 21 + s * 3 + c] = input[v0, v1 * 2 + v3, v2 * 2 + v4, v5]

  for {k, r, s, c} in domain{64, 7, 7, 3}:
      weight1[k, r * 21 + s * 3 + c] = weight[k, r, s, c]

  for {i, j, k} in domain{1605632, 64, 147}:
      out[i, j] += input1[i, k] * weight1[k, j]
  ```

#### 3. 典型卷积层自动张量化映射表（底部）

| 层（Layer） | $n$ | $k$ | $p$ | $q$ | $c$ | $r$ | $s$ | stride | Input 布局 | Weight 布局 | 目标指令（Target Instructions） | 自动张量化映射（Auto Tensorize Mapping） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| C0 | 128 | 64 | 224 | 224 | 3 | 7 | 7 | 2 | NHWC | HWIO | `mfma.m16n8k16` | `[n*12544+h*112+w, f, r*21+s*3+c] -> [I, J, K]` |
| C1 | 128 | 64 | 56 | 56 | 64 | 3 | 3 | 1 | NHWC | OHWI | `mfma.m16n8k16.trans` | `[n*3136+h*56+w, f, r*192+s*64+c] -> [I, J, K]` |
| C2 | 128 | 64 | 56 | 56 | 64 | 1 | 1 | 1 | NHWC | HWIO | `mfma.m16n8k16` | `[n*3364+h*58+w, f, c] -> [I, J, K]` |
| C3 | 128 | 64 | 56 | 56 | 64 | 1 | 1 | 1 | NHWC | OHWI | `mfma.m16n8k16.trans` | `[n*3364+h*58+w, f, c] -> [I, J, K]` |
| C4 | 128 | 128 | 28 | 28 | 128 | 3 | 3 | 1 | NHWC | OHWI | `mfma.m16n8k16.trans` | `[n*784+h*28+w, f, r*384+s*128+c] -> [I, J, K]` |
| C5 | 128 | 256 | 14 | 14 | 128 | 3 | 3 | 2 | NHWC | HWIO | `mfma.m16n8k16` | `[n*49+h*7+w, f, r*384+s*128+c] -> [I, J, K]` |
| C6 | 128 | 256 | 14 | 14 | 128 | 1 | 1 | 2 | NHWC | OHWI | `mfma.m16n8k16.trans` | `[n*64+h*8+w, f, c] -> [I, J, K]` |

---

### Slide 11 · 硬件对齐的数据布局推导：tDevice 硬件抽象

![Slide 11：tDevice 硬件抽象与最优数据布局推导](/assets/slides/lecture-033/slide-11.jpg)

#### 1. 暴力搜索的不可行性与 `tDevice` 抽象（左栏）

- **组合爆炸瓶颈**：张量元素的重排布局搜索空间极为庞大，潜在排列组合量级高达 $O(N!)$，完全不可能穷举遍历（*The search space is vast, with possible combinations in the order of O(N!)! It's impossible to traverse all of them.*）。
- **`tDevice` 硬件抽象**（绿框）：
  - 显式定义不同存储层级（GMEM / SMEM / REG）各自偏好的访存模式；
  - 显式定义 Warp 级硬件指令（如 `ldmatrix`、`mma`）的线程-数据访问模式。

#### 2. 硬件对齐的最优布局解析推导（右栏：Hardware-Aligned Optimal Layout Deduction）

- **上排对比**：
  - **常规基于分块的访存**（Tile based program memory access）：逻辑 2D 矩阵上的 `MMA Tile` 与 `Warp Tile` 在物理内存中呈跨步二维跳跃分布；
  - **推导出的完美访存模式**（Deduced Perfect Access Pattern）：将 `MMA Tile` 与 `Warp Tile` 在物理内存中展平为完全连续的线性条带，消除跨步访问与 Bank 冲突。
- **下排 `ldmatrix` 放大视图**：
  - 图 **(a)** 展示 `ldmatrix` 指令下每个线程（`T0–T15`、`T16–T31`）从 8×16 共享内存读取的 8 个 FP16 元素；
  - 图 **(b)** 展示经**硬件对齐最优布局推导**后，各线程寄存器接收的 8 个元素与共享内存物理排布（`T0, T1 / T2, T3 / ... / T30, T31`）实现严格的一一线性对齐，彻底消除共享内存 Bank 冲突与多余地址计算。

---

### Slide 12 · 自底向上的硬件指令选择与布局解析推导实例

![Slide 12：硬件对齐布局推导的代码实例与优劣权衡](/assets/slides/lecture-033/slide-12.jpg)

#### 1. 使用 DSL（TIR）定义原始计算（左上）

```python
@tvm.script.ir_module
class MyModule:
    @T.prim_func
    def main(a: T.handle, b: T.handle, c: T.handle):
        T.func_attr({"global_symbol": "main", "tir.noalias": True})
        A = T.match_buffer(a, [M, K], dtype="float16")
        B = T.match_buffer(b, [N, K], dtype="float16")
        C = T.match_buffer(c, [M, N], dtype="float16")

        for i, j, k in T.grid(M, N, K):
            with T.block("B"):
                vi, vj, vk = T.axis.remap("SSR", [i, j, k])
                with T.init():
                    C[vi, vj] = T.float16(0)
                C[vi, vj] = C[vi, vj] + \
                    A[vi, vk].astype("float16") * B[vj, vk].astype("float16")
```

#### 2. 指定目标硬件与自底向上指令选择（左下）

指定目标硬件 `"rtx-3090"` 后，编译器自底向上（从计算指令逐层回溯至全局内存加载指令）确定四级硬件指令链：

| 深度（Depth） | 类型（Type） | 选定硬件指令（Instructions） |
| :---: | :--- | :--- |
| 0 | Compute | `2xmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` |
| 1 | Shared Load | `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` |
| 2 | Shared Store | `st.shared.v4.u32` |
| 3 | Global Load | `ld.global.v4.u32` |

#### 3. 推导结果：输入重排算子 + 完美布局计算算子（右栏）

通过 `Deduce` 自动推导，原始矩阵乘被分解为两部分：

- **访存密集型输入重排算子**（*The memory-intensive operator for re-layout the input*，分别为左右输入矩阵生成硬件对齐布局）：
  ```python
  B[vi // 16, vj // 16, vi % 16, vj % 16] = \
      A[vi // 8 * 8 + vi % 4 * 2 + vj % 16 // 8,
        vj // 16 * 16 + vi % 8 // 4 * 8 + vj % 8]
  ```
- **具备完美布局访存的计算密集型算子**（*Compute-Intensive Op with Perfect Layout Access*）：
  ```python
  @I.ir_module
  class Module:
      @T.prim_func
      def main(A: T.Buffer(), B: T.Buffer(), C: T.Buffer()):
          __fetch2shared()
          for ax0, ax1, ax2, ax3 in T.grid(1024, 1024, 16, 16):
              with T.block("A_shared_warp"):
                  v0, v1, v2, v3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                  A_shared_warp[v0, v1, v2 * 2 + v3 // 8, v3 % 8] = A_shared[v0, v1, v2, v3]
          for ax0, ax1, ax2, ax3 in T.grid(1024, 1024, 16, 16):
              with T.block("B_shared_warp"):
                  v0, v1, v2, v3 = T.axis.remap("SSSS", [ax0, ax1, ax2, ax3])
                  B_shared_warp[v0, v1, v2 * 2 + v3 // 8, v3 % 8] = B_shared[v0, v1, v2, v3]
          for ii, jj, kk, i, j, k in T.grid(1024, 1024, 1024, 16, 16, 16):
              with T.block("B"):
                  vii, vjj, vkk, vi, vj, vk = T.axis.remap("SSRSSR", [ii, jj, kk, i, j, k])
                  with T.init():
                      C_warp[vii, vjj, vi % 8 * 4 + vj % 8 // 2, vj // 8 * 4 + vi // 8 * 2 + vj % 2] = T.float16(0)
                  C_warp[vii, vjj, vi % 8 * 4 + vj % 8 // 2, vj // 8 * 4 + vi // 8 * 2 + vj % 2] += \
                      A_shared_warp[vii, vkk, vi * 2 + vk // 8, vk % 8] * \
                      B_shared_warp[vjj, vkk, vj * 2 + vk // 8, vk % 8]
          for ax0, ax1 in T.grid(16384, 16384):
              with T.block("C_warp"):
                  v0, v1 = T.axis.remap("SS", [ax0, ax1])
                  C[v0, v1] = C_warp[v0 // 16, v1 // 16, ...]
  ```

#### 4. 优势与局限（右下：Advantages and Limitations）

- **优势**（Advantages）：彻底消除张量调度中的数据布局搜索空间，仅需解析推导即可直接得出最优布局。
- **局限**（Limitations）：需要对输入数据进行前置布局转换，若作为独立算子运行，会引入额外的运行时转换开销。

---

### Slide 13 · 基于 Tile-Graph 消除布局转换开销

![Slide 13：基于 Tile-Graph 消除布局转换开销](/assets/slides/lecture-033/slide-13.jpg)

#### 1. Welder（OSDI'23）的 Tile-Graph 融合机制（上方）

引用 **OSDI'23：Welder——基于 Tile-Graph 的高性能算子融合**（*High Performance Operator Fusion with Tile-Graph*），展示了两类典型的层级互联模式（红色虚线表示原本回写并重读 `Global memory` 的冗余路径，蓝色双向箭头表示融合后的片上直连路径）：

- **左上**：计算密集型算子（`mma.sync.m16n8k16.row.col.f16.f16`）与访存密集型算子（`HFMA2`）通过 **L0 寄存器**（`register`）直接相连；
- **右上**：两个计算密集型算子（`mma` 与 `mma`）通过 **L1 共享内存**（`smem`）直接相连。

#### 2. 基于 Tile-Graph 的延迟隐藏方法（下方：Latency Hiding Method Based on Tile-Graph）

左下架构图以 `HFMA2` 衔接混合精度 `mma.sync.m16n8k16.row.col.f16.f16` 为例（左上角图例区分黑色箭头 `half` 与绿色箭头 `int4`），右侧文字系统总结了两项核心零开销策略：

1. **静态权重常量折叠**（*Constant Folding for Static Weights*）：在编译期直接按目标 `block tile` 与 `warp layout` 预先排布静态权重（图中右侧灰色 `constant folding` 回路），在运行时完全隐藏布局转换延迟；加载至寄存器前再执行 `decode` 反量化。
2. **算子间数据布局前向传播**（*Forward Propagation of Data Layout Between Operators*）：将后继 `mma` 算子推导出的 `warp layout` 与 `block tile` 反向传播（图中 `propagate` 箭头）至前驱 `HFMA2` 算子，使前驱算子在执行写回时直接按后继算子期望的 `deduced layout` 组织并写回数据，从而彻底消除两个算子之间额外的布局转换操作。
3. **讨论**（*Discussion*）：评估引入布局变换融合（Layout Transformation Fusion）对整体算子融合与访存性能的综合影响。

---

### Slide 14 · 为何需要跨算子块的数据布局传播

![Slide 14：为何需要引入跨算子块的布局传播](/assets/slides/lecture-033/slide-14.jpg)

#### 1. 三大核心挑战（左栏：Challenges）

1. **硬件指令维度与算子计算维度不对齐**（*The dimensions of the instructions and computations do not align.*）。
2. **核心 MMA 指令外围存在多种辅助计算**（*There are several peripheral computations outside the core MMA instructions.*），如 `Copy A/B`、`im2col`、`dequant` 等。
3. **非线性变换引入复杂的索引映射关系**（*Complex mapping relationships introduced by nonlinear transformations (dequant, group-scale).*）。

#### 2. 带布局传播的计算流示例（右栏：Example of a Compute Flow With Layout Propagation）

- **左路（激活 $A$）**：`A -> Copy A (SMEM) -> Deduced Layout (from Ladder) -> MMA`。蓝色 `propagate` 箭头将 Ladder 推导出的布局越过 `Copy A` 传播至输入 $A$。
- **右路（权重 $B$）**：`B (weight) -> im2col -> dequant -> Copy B -> Deduced Layout -> MMA`。由于 `im2col` 和 `dequant` 同样会改变张量的数据布局（*Im2col and dequant will transform the layout as well*），蓝色 `propagate` 箭头必须逐级逆向穿透 `Copy B`、`dequant` 与 `im2col`，最终传播到原始权重 $B$。

#### 3. 底部核心结论

> 推导出的布局必须能够跨越不同的计算块进行传播！（*The deduced layout should be able to propagate across different compute blocks!*）

---

### Slide 15 · 布局传播方法论（一）：线性变换与压缩变换

![Slide 15：布局传播方法论——线性变换与压缩变换](/assets/slides/lecture-033/slide-15.jpg)

本页介绍三种布局传播模式中的前两种可传播情形：

#### 1. 情形 1：线性变换（Case 1: Linear Transformation — 以 Transpose 为例）

左图展示 8×8 矩阵按行着色经转置变为按列着色的线性坐标置换。传播规则直接对索引映射中的维度变量进行相应置换（图中以笑脸表示可无损传播）：

- **传播前布局**：
  ```python
  lambda i, j: (i // 8 * 8 + j // 8 * 4 + i % 8 // 2, i % 2 * 8 + j % 8)
  ```
- **经 Transpose 传播后布局**：
  ```python
  lambda i, j: (j // 8 * 8 + i // 8 * 4 + j % 8 // 2, j % 2 * 8 + i % 8)
  ```

#### 2. 情形 2：压缩变换（Case 2: Compressed Transformation — 以 Dequantize 为例）

右图展示反量化算子中，4 个展开后的 `FLOAT16` 元素（`weight`）与 4 个紧凑存储的 `INT4` 槽位（`qweight`）呈一一对应的位压缩关系。沿压缩维度按位宽打包因子（如 8 个 4-bit 打包进 32-bit 存储单元）折算索引即可成功传播（图中笑脸标识）：

- **传播前布局（`weight`, FLOAT16）**：
  ```python
  lambda i, j: (i // 8 * 8 + j // 8 * 4 + i % 8 // 2, i % 2 * 8 + j % 8)
  ```
- **经 Dequantize 传播后布局（`qweight`, INT4 压缩态）**：
  ```python
  lambda i, j: (i // 8 * 8 + j * 4 + i % 8 // 2, i % 2)
  ```

---

### Slide 16 · 布局传播方法论（二）：非单射变换与三大传播规则

![Slide 16：布局传播方法论——非单射变换与三大规则总结](/assets/slides/lecture-033/slide-16.jpg)

#### 情形 3：非单射变换（Case 3: non-injective Transformation — 以分组反量化为例）

- **图示解析**：在分组缩放反量化（`Group wise scaling`）中，多个量化权重元素（底部 4 个绿色 `INT4` `Quant weight`）按多对一关系共享少数缩放因子（顶部 2 个蓝色 `F16` 缩放系数，每 2 个权重指向同 1 个 `F16`）。
- **传播受阻**：当面对如下推导布局时，由于映射不是单射（Non-injective），多个目标坐标对应同一个源缩放因子，**无法直接传播布局**（图中以红色哭脸与黄色箭头 `Cannot Propagate` 标示）：
  ```python
  lambda i, j: (i // 8 * 8 + j // 8 * 4 + i % 8 // 2, i % 2 * 8 + j % 8)
  ```
- **右侧总结**：**BitBLAS 基于上述三种模式实现了完整的自动布局传播规则**（*BitBLAS implements auto-layout propagation rules based on three patterns.*）。

---

### Slide 17 · 布局冲突消解：布局自动微分与公共子表达式消除

![Slide 17：通过布局自动微分与 CSE 消解布局冲突](/assets/slides/lecture-033/slide-17.jpg)

#### 1. 关联缓冲区之间的布局冲突（左栏：Layout Conflict with correlative Buffers）

在激活 `A -> Copy A (SMEM) -> MMA`、权重 `B` 与缩放因子 `Scale` 经 `dequant -> Copy B -> MMA` 的计算流中：

- 权重张量 $B$ 接收了传播后的布局：$B[j, k] = B(f(j, k))$；
- 缩放因子张量 $S$（`Scale`）由于属于非单射变换（`Non-injective!`），无法直接接受布局变换 $f$。
- **解法**：对布局映射函数 $f$ 求取其逆变换 $f'$（底部蓝条注明：**$F'$ 代表布局的逆变换**，*F' represents inverse transformation of Layout.*），在 `dequant` 读取缩放因子时以 $S[f'(j, k)] = S[j, k]$ 访问，精确对齐每个反量化权重的原始逻辑坐标。

#### 2. 利用 CSE 消解多消费者分支冲突（右上：Resolve Conflict With CSE）

以典型的残差连接子图 `Add -> Conv -> Add` 为例：

- **冲突状态**：上游 `Add` 同时向两条路径输出——进入 `Conv` 的分支期望 `tTile A`，经跳跃连接直达下游 `Add` 的分支期望 `tTile B`，产生布局冲突（`Conflict`）。
- **CSE 消解**：借助公共子表达式消除（CSE），统一令上游 `Add` 按 `tTile A` 输出（满足重计算算子 `Conv` 的最优布局），仅在残差旁路上叠加差分复合变换 `tTile A' + tTile B`（先逆变换回原逻辑坐标，再变换至 `tTile B`）。
- **性能收益**：该优化带来额外 **10%** 的性能提升，使端到端性能达到与 **TensorRT 相当的水平**（*Comparable perf with TensorRT*）。

#### 3. 布局自动微分机制（右下：Layout Auto Differentiation）

编译器通过反转索引表达式的有向无环计算图，自动构造布局映射的逆函数：

- **前向索引映射图**（一维索引拆分为二维坐标）：输入 `i0` 分别经 `// 16` 与 `% 16` 分支，对应：
  ```python
  lambda i: (i // 16, i % 16)
  ```
- **反向自动微分逆映射图**（二维坐标还原为一维索引）：将 `// 16` 逆转为 `* 16`、将取模分支合并相加，自动推导出精确逆映射：
  ```python
  lambda i, j: i * 16 + j
  ```

---

### Slide 18 · 面向延迟的优化搜索策略

![Slide 18：面向延迟的优化搜索策略](/assets/slides/lecture-033/slide-18.jpg)

#### 1. 显存占用效率与延迟效率的新权衡

顶部指出：上述 `tTile-Graph` 抽象拓宽了 DNN 计算的调度空间，并开启了**显存占用效率与延迟效率之间的全新权衡**（*The abstraction enlarges the scheduling space for DNN computation and opens a new trade-off between memory footprint efficiency and latency efficiency.*）。

#### 2. 不同存储层级执行反量化的对比（图示标注）

在 LLaMA `Element-wise Mul (HFMA2) -> MatMul (MMA.M16N8K16)` 的静态权重（`Constant Weight`）数据流路径上，反量化可落在三级不同存储层：

| 反量化落点层级 | 原片标注与开销特征 |
| :--- | :--- |
| **寄存器级（REG）** | *Dequantize in REG: much compute overhead and significant memory access saving.* —— 计算开销较大，但显著节省访存流量（GMEM 与 SMEM 均传输压缩低比特） |
| **共享内存级（SMEM）** | *Dequantize in SMEM: less compute overhead and save memory access.* —— 计算开销更低，同时节省全局显存访存带宽 |
| **全局显存级（GMEM）** | *Dequantize in GMEM: minimal compute overhead, but significant memory access.* —— 反量化计算开销最小，但导致极高的全局显存访存开销 |

#### 3. 搜索策略（底部）

当系统存储容量充足时，编译器会额外搜索在各个存储阶段执行类型转换的延迟开销，并最终选取**端到端延迟最短**的配置（*When the storage of the system is sufficient, additional searches are made for the latency overhead of performing type conversions at each stage and the configuration with the shortest latency is selected*）。

---

### Slide 19 · Ladder 与 BitBLAS 系统架构总览

![Slide 19：Ladder 与 BitBLAS 系统总览](/assets/slides/lecture-033/slide-19.jpg)

本页左右对照展示了端到端编译系统 **Ladder** 与运行时算子库 **BitBLAS** 的定位与完整技术栈：

#### 1. Ladder：端到端编译优化系统（左栏：System for end2end optimizations）

- **模型前端**：接入 `PyTorch` / `ONNX` 计算图；
- **中间数据流图**：构建基于 `tType & tTile` 的 `DFG of tTile-Operator`；
- **调度变换层**：构建于 **Welder（OSDI'23）** 与 **Roller（OSDI'22）** 之上，执行算子融合与分块调度变换（`Transformations`）；
- **底层代码生成层**：构建于 **TVM** 之上，执行 `PTX/ISA Opt.` 级底层指令优化；
- **多硬件后端**：生成 `CUDA`（NVIDIA GPU）、`HIP`（AMD GPU）及更多现代加速器代码（`Modern Accelerators ......`）；
- **实践注记**：已成功应用于 **1.58-bit 模型**（*Has been used for 1.58bits Model*）。

#### 2. BitBLAS：运行时内核库（右栏：Runtime Kernel Library）

- **极简接口示例**（Example Usage）：
  ```python
  matmul_config = bitblas.MatmulConfig(
      A_dtype="float16",
      W_dtype="int4",
      accum_dtype="float16",
      out_dtype="float16", ...
  )
  Matmul = bitblas.matmul(matmul_config)
  ```
- **内核编译流水线**：`Operator` $\longrightarrow$ **自动张量化**（Auto Tensorization）+ **布局传播**（Layout Propagation）+ **硬件感知调优**（Hardware aware Tuning）$\longrightarrow$ `CUDA Source` $\longrightarrow$ `Executable`。
- **生态集成与生产落地**：
  - 已集成至 **vLLM**、**AutoGPTQ**、**EfficientQAT** 与 **HQQ**！
  - 已交付微软 **Ads 广告团队用于 BitNet 模型线上部署**！（*Shipped to Ads team for BitNet deployment!*）

---

### Slide 20 · 基于权重交错与分块交错的向量化快速反量化

![Slide 20：基于权重交错与分块交错的向量化快速反量化](/assets/slides/lecture-033/slide-20.jpg)

#### 1. 传统反量化的性能瓶颈（左上：Conventional Dequantization）

- **数据流**：`32bit = 8×int4b` $\xrightarrow{\text{Logic Inst. 位逻辑指令}}$ `8×int32b 或 8×int8b` $\xrightarrow{\text{Type Convert Instructions 类型转换指令}}$ `8×float16`（右侧同步画出单元素 `int4b -> int32 -> float16` 展开路径）。
- **核心痛点**：引入的额外指令计算量会演变为性能瓶颈，**尤其是在更低位宽且标量计算核心较弱的硬件设备上（例如 A100 上的 CUDA Core）**。

#### 2. IEEE 754 FP16 魔数位级转换原理（左下）

引用论文 *Who Says Elephants Can't Run: Bringing Large Scale MoE Models into Cloud Scale Production*，利用 IEEE 754 FP16 浮点数编码公式：

$$(-1)^{\text{sign}} \times 2^{\text{exponent} - 15} \times \left(1 + \frac{\text{fraction}}{1024}\right)$$

当固定符号位与指数域构造出 **魔数（MAGIC Number）** $1024$（即 $\text{sign}=0,\; \text{exponent}=25$，对应 16-bit 十六进制 `0x6400`）时，尾数域直接呈现线性偏移关系：

$$1024 \times \left(1 + \frac{\text{fraction}}{1024}\right) = 1024 + \text{fraction}$$

**以整数 `3` 转换为 `3.0f16` 为例**：

1. 通过按位或加上魔数 `1024`：`0x6400 | 0x0003`，其对应浮点数值恰为 $1024 \times (1 + 3/1024) = 1024 + 3$；
2. 减去 `1024` 即得精确的 `float 3.0`：$(1024 + 3) - 1024 = 3.0$。

#### 3. 向量化反量化与逐元素交错的局限（右上：Vectorized Dequantization，附 `Tutorial: Fast Dequantize`）

- **指令流水**：将 32-bit 中打包的 8 个 `4b` 权重离线按交错次序重排：`[e0, e1, e2, e3, e4, e5, e6, e7]` $\rightarrow$ `[e0, e2, e4, e6, e1, e3, e5, e7]`。运行时提取一对 `0x00 | 4b` 槽位，用单条 **`LOP3`** 指令拼装魔数形成 `[Magic Num | 8bit, Magic Num | 8bit]`，再用单条 **`SUB2`** 指令并行减法直接产出两个 `FLOAT16`。
- **低位宽扩展局限**：当扩展到更低位宽（如 2-bit、1-bit）时，逐元素交错难以直接延续（*While it's hard to be extended into fewer bits*），因为移位掩码后会出现大量无效填充槽位（图示 `[e0, e4, e8, e12, N/A, N/A, N/A, N/A, e1, e5, e9, e13, ...]`）。

#### 4. BitBLAS 扩展：分块级交错（右下：BitBLAS: Chunk Level Interleave）

- **离线常量折叠期**（Constant Fold）：将权重按 Chunk 分块进行块级交错重排（`[CHUNK0, CHUNK2, CHUNK1, CHUNK3]` $\leftrightarrow$ `[CHUNK0, CHUNK1, CHUNK2, CHUNK3]`）；
- **内核执行期**（Within Kernel）：直接按块级掩码提取 `[CHUNK0, N/A, CHUNK2, N/A]` 并送入 `Fast dequantize` 向量管线。
- **全位宽覆盖**：该扩展使 BitBLAS 能够统一支持从 **1-bit / 2-bit 到 8-bit / 16-bit** 的极低比特快速反量化，并额外提供 **`FP8 -> FP16`** 快速反量化支持。

---

### Slide 21 · A100 GPU 上的快速解码反量化性能对比

![Slide 21：A100 GPU 上的快速解码反量化性能对比](/assets/slides/lecture-033/slide-21.jpg)

本页柱状图以 **`cuBLAS-W_FP16 A_FP16`**（1.0× 虚线）为基线，在 NVIDIA A100 上对比了 `bitblas_W_FP16 A_FP16`（粉色）、`BitBLAS-Naive`（未启用向量化快速反量化，橄榄绿）与 `BitBLAS-Fast`（启用向量化快速反量化，米白色）在四个矩阵形状 `M0–M3` 上的归一化加速比（*Normalize Speedup VS. cuBLAS-W_FP16 A_FP16*）：

| 原片子图精度标注 | 对比方案 | M0 | M1 | M2 | M3 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`W_FP16 A_INT4`** | `bitblas_W_FP16 A_FP16` | ~1.2× | ~1.9× | ~1.2× | ~1.3× |
| | `BitBLAS-Naive` | ~3.0× | ~1.7× | ~2.7× | ~2.7× |
| | **`BitBLAS-Fast`** | **~4.3×** | **~2.4×** | **~4.2×** | **~4.0×** |
| **`W_FP16 A_INT2`** | `bitblas_W_FP16 A_FP16` | ~1.2× | ~1.9× | ~1.2× | ~1.3× |
| | `BitBLAS-Naive` | ~3.0× | ~1.9× | ~2.7× | ~2.7× |
| | **`BitBLAS-Fast`** | **~5.1×** | **~2.4×** | **~4.2×** | **~4.0×** |
| **`W_INT8 A_INT2`** | `bitblas_W_FP16 A_FP16` | ~1.2× | ~1.9× | ~1.2× | ~1.3× |
| | `BitBLAS-Naive` | ~6.2× | ~2.8× | ~4.6× | ~4.8× |
| | **`BitBLAS-Fast`** | **~8.0×** | **~3.4×** | **~7.7×** | **~6.9×** |

> **注**：原幻灯片子图标题沿用了将低比特权重与高精度激活下标对调的记法（实际对应 4-bit / 2-bit 权重量化搭配 FP16 / INT8 激活的解码 GEMV 负载）。从结果可见，启用向量化交错反量化（`BitBLAS-Fast`）后，在全部 12 组测试上均显著超越 `BitBLAS-Naive`，最高达到 **8.0×** 加速。

---

### Slide 22 · 面向动态维度 M 的快速高效动态内核调优

![Slide 22：快速高效的动态内核调优流水线](/assets/slides/lecture-033/slide-22.jpg)

#### 1. 通用内核库的形状适配难题与 LLM 负载特征（上方）

- **构建通用内核库极具挑战**（*Building a universal library is challenging.*）：不同的矩阵形状与硬件架构偏好迥异的内核分块配置（右上列表展示 `Kernel_256x256x32`、`Kernel_16x64x32`、`Kernel_32x128x32` 等候选内核；例如运行时输入 `M=26, N=1024, K=1024` 会自动匹配至 `Kernel_32x128x32` 并存入 **Kernel Database**）。
- **关键负载特征**：在 LLM 计算负载中，**仅有一个维度 $M$（批大小 × 序列长度）是动态变化的**，$N$ 和 $K$ 均由模型权重维度静态决定（*Only one dimension is dynamic within LLM Compute Workload.*）。

#### 2. 四阶段动态调优与代码生成流水线（下方）

1. **带动态范围的算子描述**（OP Description With Dynamic Range）：在配置中传入一组离散锚点 `M`：
   ```python
   matmul_config = bitblas.MatmulConfig(
       M=[1, 16, 32, 64, 128, 256, 512],
       K=3200,
       N=8640,
       A_dtype="float16",
       W_dtype="int4",
       accum_dtype="float16",
       out_dtype="float16",
       ...
   )
   Matmul = bitblas.matmul(matmul_config)
   ```
2. **并行调度生成**（Parallel Schedule Generation）：为每个锚点维度（`Specify M=1`、`M=16`、`M=32`、`M=64`、`...`）并行拉起独立的 `Roller Worker 0, 1, 2, 3, ...` 生成高质量候选调度方案；
3. **串行候选评测**（Serial Hint Evaluation）：由 `Evaluator 0, 1, ..., 8, ...` 按序在目标 GPU 上实测各候选内核性能，筛出最优配置并持久化至 **Kernel Database**；
4. **生成动态分发函数**（Generate Dispatch Function）：自动生成基于运行时 `m` 的 C/CUDA 分发包装函数，配套两份教程：**Tutorial: Fast Codegen** 与 **Tutorial: Dynamic Codegen**。

---

### Slide 23 · 自动生成的 CUDA 动态形状分发函数代码

![Slide 23：BitBLAS 自动生成的 CUDA 动态分发函数源码](/assets/slides/lecture-033/slide-23.jpg)

本页完整展示了 BitBLAS 针对固定权重维度 $N=3200, K=2160$ 的 `INT8 × INT2` 矩阵乘自动生成的 CUDA 动态分发入口源码。该函数依据运行时动态传入的行数 `m`，在 8 个预调优内核分桶（`m <= 1` 至 `m > 512`）之间零开销切换最优 Grid / Block 发射维度与专用核函数：

```cpp
extern "C" void call(int8_t* __restrict__ A, int8_t* __restrict__ B, float* __restrict__ D, int m, cudaStream_t stream=cudaStreamDefault) {
  if (m == 0) return;
  if (m <= 1) {
    matmul_n3200k2160_i8xi2_simt_opt_m_1<<<dim3(80, 1, m), dim3(3, 40, 1), 0, stream>>>(A, B, D, m);
  }
  else if (m <= 16) {
    matmul_n3200k2160_i8xi2_simt_opt_m_16<<<dim3(64, (m + 15) / 16, 1), dim3(2, 4, 1), 0, stream>>>(A, B, D, m);
  }
  else if (m <= 32) {
    matmul_n3200k2160_i8xi2_simt_opt_m_32<<<dim3(32, (m + 7) / 8, 1), dim3(4, 2, 1), 0, stream>>>(A, B, D, m);
  }
  else if (m <= 64) {
    matmul_n3200k2160_i8xi2_simt_opt_m_64<<<dim3(32, (m + 15) / 16, 1), dim3(4, 4, 1), 0, stream>>>(A, B, D, m);
  }
  else if (m <= 128) {
    matmul_n3200k2160_i8xi2_simt_opt_m_128<<<dim3(25, (m + 31) / 32, 1), dim3(8, 4, 1), 0, stream>>>(A, B, D, m);
  }
  else if (m <= 256) {
    matmul_n3200k2160_i8xi2_simt_opt_m_256<<<dim3(50, (m + 63) / 64, 1), dim3(8, 4, 1), 0, stream>>>(A, B, D, m);
  }
  else if (m <= 512) {
    matmul_n3200k2160_i8xi2_simt_opt_m_512<<<dim3(25, (m + 127) / 128, 1), dim3(16, 8, 1), 0, stream>>>(A, B, D, m);
  }
  else {
    matmul_n3200k2160_i8xi2_simt_opt_m_1024<<<dim3(25, (m + 127) / 128, 1), dim3(16, 8, 1), 0, stream>>>(A, B, D, m);
  }
}
```

---

## 4. 实验评估：NVIDIA 与 AMD 平台端到端及算子级性能

### Slide 24 · Ladder 在 A100 80G 上的端到端推理性能

![Slide 24：Ladder 在 A100 80G 上的端到端模型推理性能](/assets/slides/lecture-033/slide-24.jpg)

#### 1. 评测矩阵与基线覆盖

在 **NVIDIA A100 80G** 上以 **Welder**（1.0× 虚线）为归一化基准，覆盖 6 类主流深度神经网络架构：

- **上排大语言模型**：**(a) LLAMA** 与 **(b) BLOOM**，均测试 `BS1 SEQ1`、`BS32 SEQ1`、`BS1 SEQ4096` 三种负载。对比 `PyTorch-Inductor`、`ONNXRuntime`、`TensorRT`、`vLLM`、`vLLM-W_INT4 A_FP16`，以及 `Ladder` 在 `FP16`、`W_INT4 A_FP16`、`W_NF4 A_FP16`、`W_FP8 A_FP8`、`W_MXFP8 A_MXFP8`、`W_INT1 A_INT8` 上的端到端加速比。
- **下排视觉与语音模型**：**(c) ResNet**、**(d) ShuffleNet**、**(e) Conformer**、**(f) ViT**，均测试 `BS1` 与 `BS128`。对比 `PyTorch-Inductor`、`ONNXRuntime`、`TensorRT`、`AMOS`、`TensorIR` 及多精度 `Ladder`（含 `W_FP8 A_FP8`、`W_MXFP8 A_MXFP8`、`W_INT1 A_INT4`、`W_INT4 A_INT8`、`W_INT4 A_INT4`）。图中红字明确标出：**Conformer** 上 `AMOS Not Support` 且 `TIR Not Support`；**ViT** 上 `AMOS Not Support`，而 Ladder 在全部 6 个架构上均完整支持且表现领先。

#### 2. 底部核心量化结论

- **$W_{\text{FP16}}A_{\text{FP16}}$**：相比 Welder 与 TensorRT 平均取得约 **1.1× / 1.1×** 加速；
- **$W_{\text{INT4}}A_{\text{FP16}}$（GPTQ）**：相比 `vLLM-W_INT4 A_FP16` 平均取得约 **2.3×** 加速；
- **$W_{\text{INT1}}A_{\text{INT8}}$（BitNet）**：在 `BLOOM-176B-BS1SEQ1` 上相比 `Ladder-W_FP16 A_FP16` 取得最高 **8.8×** 加速。

---

### Slide 25 · BitBLAS 单算子性能：GEMV 与跨平台 GEMM 基准

![Slide 25：BitBLAS 单算子性能——A100 GEMV 与 MI250/A100/RTX 3090 GEMM](/assets/slides/lecture-033/slide-25.jpg)

本页通过三张基准测试图全面评估 BitBLAS/Ladder 在 LLM 典型矩阵形状上的单算子表现：

#### 1. 上图：A100 权重量化 GEMV 性能（Speedup of GEMV on A100, Weight Quantize）

以 `cuBLAS-W_FP16 A_FP16`（1.0× 虚线）为基准，在 LLM 典型解码形状 `V0–V5` 上对比各主流推理内核：

| 内核实现方案 | 相对 cuBLAS FP16 加速比区间（V0–V5） | 关键观察 |
| :--- | :---: | :--- |
| `FasterTransformer-W_INT4 A_FP16` | ~2.0×–3.3× | 明显落后于新一代 4-bit 专用内核 |
| `vLLM-W_INT4 A_FP16` | ~1.8×–2.5× | 未充分优化反量化与访存布局 |
| `TensorRTLLM-W_INT4 A_FP16` | ~3.4×–4.4× | NVIDIA 深度手写优化基线 |
| `Marlin-W_INT4 A_FP16` | ~3.8×–4.3× | 社区标杆手工调优 4-bit 核 |
| **`Ladder-W_INT4 A_FP16`** | **~4.0×–4.3×** | 自动编译生成即可全面追平甚至在 V0/V5 等形状略超 Marlin 与 TensorRT-LLM |
| `Ladder-W_FP4 A_FP16` | ~2.2×–2.6× | 原生支持非整数 4-bit 浮点权重自动反量化 |
| **`Ladder-W_INT1 A_INT8`** | **~9.8×–13.8×** | 1-bit 权重极致带宽压缩叠加 INT8 激活计算，取得最高近 14× 加速 |

#### 2. 左下图：AMD MI250 上 FP16 GEMM 性能（Speedup of GEMM on MI250）

纵轴为相对硬件峰值 FLOPS 的利用率（`Performance vs Hardware Peak FLOPS`，`M0–M5`）：

- **`TensorIR`**：仅 **~20%–31%**；
- **`rocBLAS`**：在 M0/M3 达 ~60%–62%，但在 M1/M2/M4/M5 上跌至 **~32%–39%**；
- **`Ladder`**：在全部 6 个形状上稳定达到 **~73%–76%** 硬件峰值，全面且显著超越 AMD 官方库 rocBLAS。

#### 3. 右下图：NVIDIA A100 与 RTX 3090 上 FP16 GEMM 性能（Speedup of GEMM on A100 and RTX 3090）

纵轴为相对 `cuBLAS`（1.0× 虚线）的加速比（`M0–M5`）：

- **RTX 3090**：`Ladder-RTX3090` 达到 **~1.00×–1.15×**，紧贴 `CUTLASS-RTX3090`（~1.10×–1.18×），大幅领先 `AMOS-RTX3090`（~0.42×–0.75×）与 `TensorIR-RTX3090`（~0.70×–0.89×）；
- **A100**：`Ladder-A100` 稳定达到 **~0.98×–1.01×**（与 `cuBLAS` 持平，`CUTLASS-A100` 约 1.05×–1.15×），远超 `AMOS-A100`（~0.39×–0.76×）与 `TensorIR-A100`（~0.58×–0.76×）。

---

### Slide 26 · 系统性能缩放规律：Decode 与 Prefill 阶段对比

![Slide 26：Decode 与 Prefill 阶段的系统性能缩放规律](/assets/slides/lecture-033/slide-26.jpg)

本页以 `Ladder-W_FP16 A_FP16`（1.0× 虚线）为基准，在 11 种低比特混合精度组合（$W_{\text{INT8/4/2/1}}A_{\text{FP16}}$、$W_{\text{INT8/4/2/1}}A_{\text{INT8}}$、$W_{\text{INT4/2/1}}A_{\text{INT4}}$）上分别测量**端到端模型加速比**（上排）与 **M0–M3 单算子内核加速比**（下排），揭示 LLM 推理两阶段截然不同的硬件缩放行为：

#### 1. `(a) BS1 SEQ1` —— Decode 阶段：访存密集型（Memory Intensive）

- **收益来源**：量化内核直接受益于显存带宽占用的大幅缩减（*Quantized kernels can benefit from reduced memory bandwidth usage.*）。
- **缩放规律**：随着权重位宽从 INT8 $\rightarrow$ INT4 $\rightarrow$ INT2 $\rightarrow$ INT1 递减，即便激活维持 FP16，性能也呈近线性攀升；若进一步结合 INT8 / INT4 激活，加速比继续跃升。
- **底部结论**：受限于显存带宽（*bounded by memory bw.*），端到端最高取得 **6.4×** 加速，单内核最高取得 **10.1×** 加速。

#### 2. `(b) BS1 SEQ4096` —— Prefill 阶段：计算密集型（Compute Intensive）

- **收益来源**：量化内核需要借助更高吞吐的底层低精度硬件指令来获益（*Quantized kernels can benefit from more efficient hardware instructions.*）。
- **缩放规律**：当激活保持 FP16（`W_INT8/4/2/1 A_FP16`）时，由于最终仍落回 FP16 Tensor Core 计算，端到端与单核加速比均维持在约 **1.0×**；唯有将激活同步量化至 `INT8`（约 1.2×–1.4× 端到端）乃至 `INT4`（触发更高吞吐 IMMA 指令），算力瓶颈才被有效打开。
- **底部结论**：受限于 Tensor Core 算力（*bounded by tensor core*），端到端最高取得 **2.4×** 加速，单内核最高取得 **3.7×** 加速。

---

## 5. 总结、社区挑战与 TileLang 演进

### Slide 27 · 工作总结、社区反馈挑战与 TileLang 演进方向

![Slide 27：核心工作总结、社区挑战与 TileLang 演进](/assets/slides/lecture-033/slide-27.jpg)

#### 1. 核心贡献总结（左栏：Summary）

1. 提出通用张量抽象与调度原语，使机器学习编译器能够探索张量级调度（*We proposed universe Tensor Abstractions and Schedule Primitives to enable ml compiler explore tensor scheduling*）；
2. 提出硬件对齐的内存布局传播策略，实现内存布局自动推导并消除重排开销（*We proposed a hardware-aligned Memory Layout Propagation Strategy to auto inference Memory Layout and eliminate the overhead.*）；
3. 提出比特最近邻且指令对齐的自动张量化策略（*We proposed a bit-nearest and instruction aligned tensorization strategy.*）；
4. 引入面向延迟的搜索策略（*We introduce a Latency-oriented Search Policy*）；
5. 设计并构建了 **Ladder** 与 **BitBLAS** 系统（*We designed Ladder and BitBLAS.*）。

#### 2. 来自社区的三大现实挑战与演进路线（右栏：Challenges From The Community）

尽管 BitBLAS 已成功集成至 **vLLM**、**AutoGPTQ** 与 **HQQ**，社区实际部署反馈出三项关键痛点：

1. **内核编译耗时过长**：即便配备 Kernel Database，内核编译耗时依然偏高（*Kernel Compilation takes too much time even though with Kernel Database.*）；运行时内核库（Runtime Kernel Library）的在线编译等待可能带来不佳的用户体验（*Runtime Kernel Library may lead to uncomfortable user experience.*）。
2. **基于调度的实现难以扩展**：基于调度原语的底层实现使外部开发者很难扩展 BitBLAS（*Schedule Based Implementations make it hard for developers to extend BitBLAS.*）。
3. **难以描述前沿复杂算子**：基于调度的范式难以表达 **Stream-K**、**FlashAttention** 等复杂算子（*Schedule Based Implementation is hard to describe complex ops(like stream-k, flash Atten)*）。

**下一步演进方向**：团队正在利用 **TileLang** 来系统性解决挑战 2 与挑战 3——因为 Triton 难以精细表达与反量化（`dequant`）相关的底层位级与寄存器操作（*We're leveraging TileLang to handle issue 2 and 3 as triton is hard to describe dequant related items.*）。右下角附 **Tutorials** 实战教程二维码。

---

### Slide 28 · 致谢、开源仓库与论文获取

![Slide 28：致谢与开源资源链接](/assets/slides/lecture-033/slide-28.jpg)

- **致谢**：Thanks for watching（Microsoft · Oct 26, 2024）
- **更多信息、复现与交流**（*More info, reproduce, reach*，附右侧上方二维码）：[https://github.com/microsoft/BitBLAS](https://github.com/microsoft/BitBLAS)
- **论文详情与下载**（*More detail, download*，附右侧下方二维码）：**OSDI 2024' Ladder**
