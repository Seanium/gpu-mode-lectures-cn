本讲由微软亚洲研究院（MSRA）**Lei Wang** 于 2024 年 10 月 26 日在 GPU MODE 社区主讲，系统阐述了混合精度低比特深度学习计算系统 **Ladder（OSDI 2024）** 与运行时内核库 **BitBLAS** 的核心架构、编译优化算法、硬件基准测试结果以及向 **TileLang** 演进的实践路径。原始资料包含 28 页完整幻灯片（`GPUMODE_TALK_20241026.pdf`）与官方 [BitBLAS Jupyter Tutorials](https://github.com/microsoft/BitBLAS/tree/main/tutorials)。

---

## 1. 课程大纲与核心定位（Slides 1–2）

本讲围绕以下四个核心模块展开：

1. **背景：混合精度与低比特计算（Background: Mixed-Precision Computing）**——大模型规模增长与低比特量化趋势、软件/硬件/组合爆炸三大核心挑战以及内存与计算指令兼容性洞察。
2. **设计：BitBLAS 与 Ladder 编译架构（Design of BitBLAS/Ladder）**——以张量为中心的 `tType` / `tTile` 抽象、面向硬件指令的自动归一化与张量化、硬件对齐的数据布局推导与传播（含冲突消解与布局自动微分）、面向延迟的搜索策略、基于 `LOP3` 与分块交错（Chunk-Level Interleave）的向量化快速反量化，以及动态维度 $M$ 的并行内核调优与分发机制。
3. **实验评估（Experiments: End2End / Operator on NVIDIA & AMD）**——在 NVIDIA A100、RTX 3090 与 AMD MI250 上的端到端模型性能、单算子 GEMV/GEMM 对比（涵盖 cuBLAS、CUTLASS、TensorRT-LLM、Marlin、vLLM、FasterTransformer、rocBLAS、AMOS、TensorIR）以及 Decode 与 Prefill 阶段的系统缩放特性。
4. **Jupyter 实战教程与演进（Tutorials: BitBLAS / Ladder / Tile Language）**——Auto Tensorize、Fast Dequantize、Fast/Dynamic Codegen 实战接口，以及社区反馈推动的向 **TileLang** 演进方向。

---

## 2. 背景：混合精度低比特计算的趋势与挑战（Slides 3–6）

### 2.1 更大模型规模与更低位宽（Slide 3）

深度学习模型参数规模持续攀升（Stable Diffusion、LLaMA-65B、LLaMA-2-70B、LLaMA-3-400B），推动数值表示沿以下路径持续下探：

$$\text{FP32} \longrightarrow \text{FP16} \longrightarrow \text{FP8} \longrightarrow \text{MXFP} \longrightarrow \text{INT4} \longrightarrow \text{FP4} \longrightarrow \text{INT1} \longrightarrow \cdots$$

仅从模型权重静态显存占用看，FP16 精度已对单卡部署构成严峻瓶颈（LLaMA-2-7B 在 FP16 下至少需要 14 GB 显存承载权重）：

| 模型（FP16 Checkpoint） | 权重文件体积 |
| :--- | :--- |
| LLaMA-7B | 13 GB |
| LLaMA-13B | 37 GB |
| LLaMA-30B | 76 GB |
| LLaMA-65B | 122 GB |

开源社区的低比特模型爆发速度极快：Hugging Face 快照显示，4-bit 量化模型数量在 2024 年 6 月 28 日至 7 月 4 日仅一周内便从 5,017 个增长至 5,244 个（单周新增超过 200 个，例如 `unsloth/llama-3-8b-Instruct-bnb-4bit`）。

同时，量化范式已发生根本性转移：

- **传统 DNN 量化**：目标是使用高效低精度硬件指令（例如 `INT8 × INT8` Tensor Core）提升计算吞吐。
- **LLM 时代量化**：核心目标转向**高效显存与带宽利用**，采用异构混合精度（Weight-Only / Low-Bit Weight + High-Precision Activation），例如 `FP16 × INT4`、`FP16 × INT2` 等。
- **前沿低比特算法演进**（带 `*` 为 MSRA 研究工作）：
  - **8-bit**：SmoothQuant；
  - **4-bit**：AutoGPTQ；
  - **3-bit / 2-bit**：BitDistiller*（在 HumanEval Pass@1 与总模型比特数 $10^{10}\text{–}10^{11}$ 帕累托曲线上，2-bit/3-bit BitDistiller 显著领先 OmniQuant 与 LLM-QAT，逼近 16-bit 基线）；
  - **1.58-bit**：BitNet-1.58bits*（三值权重 $\{-1, 0, +1\}$）；
  - **1-bit**：BitNet*、OneBit。

### 2.2 硬件低精度演进与三大工程挑战（Slide 4）

近十年 GPU 硬件的低精度算力演进实现了从 M60 的 FP32 到 B200 的 FP4 约 **1000× 峰值算力跃升**：

| 年份 | NVIDIA 架构 | 新增低精度计算指令 | 峰值算力锚点 |
| :--- | :--- | :--- | :--- |
| 2014 | Maxwell | `FP32 FMA` | FP32: 9 TFLOPS |
| 2016 | Pascal | `+FP16 HFMA2`, `+INT8 DP4A` | — |
| 2017 | Volta | `+FP16 HMMA` | — |
| 2020 | Ampere | `+TF32 HMMA`, `+BF16 HMMA`, `+INT8/4/2 IMMA`, `+INT1 BMMA` | — |
| 2022 | Hopper | `+FP8 QMMA` | — |
| 2024 | Blackwell | `+FP6 MMA`, `+FP4 MMA` | FP32: 80 TFLOPS / FP4: 9000 TFLOPS |

然而，将新型混合精度量化算子（Quant MatMul、Quant FlashAttention 等）高效部署到多代 GPU 上面临**三大挑战**：

1. **软件层缺乏对新型数值精度的原生支持**：NF4、AF4、MXFP、1.58-bit 等自定义格式层出不穷，现有编译器类型系统无法原生表达。
2. **硬件层缺乏异构混合精度计算指令**：绝大多数 GPU 硬件并不存在原生的 `FP16 × INT4` 或 `FP16 × NF4` 矩阵乘指令单元。
3. **组合爆炸与极端优化难度**：激活类型（`FP32`/`FP16`/`INT8`/...）× 权重类型（`FP16`/`FP8`/`INT4`/`NF4`/...）× 硬件后端（`Ampere`/`Volta`/`RDNA`/`CDNA`/...）构成庞大的笛卡尔积，手工维护内核库成本极高。

下表统计了主流厂商库与机器学习编译器（MLC）在不同精度组合和 GPU 平台上的硬件峰值利用率与支持覆盖情况（`X` 表示不支持）：

| 库 / 编译器 | $W_{\text{FP16}}A_{\text{FP16}}$ (V100) | $W_{\text{FP16}}A_{\text{FP16}}$ (A100) | $W_{\text{FP16}}A_{\text{FP16}}$ (MI250) | $W_{\text{INT8}}A_{\text{INT8}}$ (V100) | $W_{\text{INT8}}A_{\text{INT8}}$ (A100) | $W_{\text{INT8}}A_{\text{INT8}}$ (MI250) | $W_{\text{FP8}}A_{\text{FP8}}$ (V100/A100/MI250) | $W_{\text{NF4}}A_{\text{FP16}}$ (V100/A100/MI250) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **cuBLAS** | 78% | 87% | X | X | 68% | X | X | X |
| **rocBLAS** | X | X | 46% | X | X | 75% | X | X |
| **AMOS** | 64% | 38% | X | X | 45% | X | X | X |
| **TensorIR** | 67% | 56% | 22% | X | X | X | X | X |
| **Roller** | 50% | 70% | 29% | X | X | X | X | X |

### 2.3 两个核心硬件洞察与兼容性利用（Slide 5）

Ladder/BitBLAS 的设计建立在两个关键观察之上：

- **洞察一：内存系统具有兼容性（Memory System Compatibility）**——内存子系统（HBM/L2/SMEM）本质上只操作定宽不透明数据块（Opaque Fixed-Width Data Block）。任意自定义位宽的数据类型都可以按位打包进定宽存储块（例如 8-bit 存储块可以被 `reinterpret` 为 `2×int4`、`2×nf4` 或 `1×int8`）。
- **洞察二：计算指令具有兼容性（Compute Instruction Compatibility）**——绝大多数自定义低比特格式都可以**无损转换**为现有硬件计算单元原生支持的更宽标准格式进行运算（例如 `INT4` 可无损升维至 `FP16` 或 `FP32` 后进入 `HMMA`/`FMA` 计算单元）。

以混合精度矩阵乘 $C[M,N]@\text{FP16} = A[M,K]@\text{FP16} \times B[N,K]@\text{FP8}$（设 $M=2, N=2, K=4$）为例：

- **朴素执行流的问题**：数据从 L2（8-byte）搬运至 L1（8-byte）再经 L0（`ldm.m2n2.f16`）送入核心 `mma.m2n2k2.f16` 时，存在双重不匹配：
  1. **数据布局不匹配（Data Layout Mismatch）**：$A$ 在 L1 中按行排布，`ldm.m2n2.f16` 读取子块 `(A00, A01; A10, A11)` 时跨越两行，导致加载带宽利用率降至 **50%**；
  2. **数据类型不匹配（Data Type Mismatch）**：`ldm.m2n2.f16` 不支持直接加载 FP8，且 `mma.m2n2k2.f16` 不支持 `FP16 × FP8` 运算。
- **利用兼容性的执行流**：
  - 在搬运 $A$ 时融合**布局变换（Transform Layout in Load）**，使 L1 中连续存放 `A00, A01, A10, A11`；
  - 在搬运 $B$ 时同时融合**布局变换与类型转换（Transform Layout and Data Type in Load）**，将 FP8 转为 FP16 并按 MMA 需求重排；
  - 最终两侧均以满带宽无缝对接 L0 `ldm.m2n2.f16` 与 Core `mma.m2n2k2.f16`。

### 2.4 用机器学习编译解耦“数据类型”与“硬件计算”（Slide 6）

传统机器学习编译器（如 TVM TensorIR、MLIR）通过“Python-like DSL $\rightarrow$ 中间表示（IR）$\rightarrow$ 循环变换（Unroll、Vectorize）$\rightarrow$ 多硬件后端代码生成”实现了**计算与调度分离（Separate Compute from Schedule）**。

类比这一思想，面对激活类型 × 权重类型 × 硬件后端的组合爆炸，我们需要一套**通用类型表示（Universal Type Representation）**来隐藏类型转换并自动化高效代码生成。然而，Slide 6 同时指出一个严峻现实：**即便在硬件原生支持的精度下，现有 MLC 系统生成的算子性能依然远未令人满意。**

---

## 3. Ladder 与 BitBLAS 核心编译架构设计（Slides 7–23）

### 3.1 现有 MLC 性能瓶颈：缺失数据布局感知抽象（Slide 7）

在 RTX 3090 Tensor Core 矩阵乘评测（形状 M1–M5）中，CUTLASS 性能可达 cuBLAS 的 1.0–1.08×，而 **AMOS 与 TensorIR 仅能达到 cuBLAS 的 60%–80%**。影响 GEMM 性能的两大因素中：

1. **高效分块（Efficient Tiling）**——控制计算访存比、缓存占用与寄存器占用：现有 MLC 调度原语**能够处理**。
2. **带宽充分利用（Utilize Bandwidth / Better Memory Access Pattern）**——现有 MLC 调度原语**无法处理**。

根本原因在于 GPU 不同存储层级对访问模式提出彼此冲突的要求：

- **GMEM（全局显存）**：要求线程束合并访问（Coalesced Access）；
- **SMEM（共享内存）**：要求消除 Bank 冲突（Bank-Conflict-Free），同时满足 `ldmatrix` 每线程读取 8 个 FP16 元素的矩阵访存模式；
- **REG（寄存器）**：要求元素排布严格对齐 Tensor Core `mma` 指令的线程片段布局（Fragment Layout）。

以 NVIDIA GTC 2020 公布的 *8-Bit Tensor Cores Shared Memory Swizzling 规则*为例，手工构造无冲突映射极为晦涩（后续亦有 Swizzle Inventor [ASPLOS 2021]、Graphene [ASPLOS 2023] 等专门工作）：

```cpp
int lane = threadIdx.x % 32;
int c = lane % 8;
int s = lane / 8;

int smem_row = (c & 1) | ((c >> 1) & 2);
int bank = ((c << 1) & 4) | s ^ smem_row;
int smem_offset = smem_row * ldm_smem + bank;
```

**核心洞见**：编译器抽象层必须原生感知并直接操纵张量的**数据布局（Data Layout）**。

### 3.2 以张量为中心的系统抽象：`tType`、`tTile` 与四大调度原语（Slide 8）

Ladder 提出了一套以张量为中心的通用类型与分块抽象，核心包含三个数据结构：

```cpp
class tType {
    TileShape shape;
    size_t nElemBits;
    struct metaData;
    map<tType, prim_func> ctypes;  // 定义向目标标准类型的转换原语函数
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

围绕 `tTile` 定义了**四个基础调度原语（Four `tTile` Schedule Primitives）**：

| 原语签名 | 语义功能 |
| :--- | :--- |
| `tTile slice(tTile, index, shape, output_shape);` | 从父 `tTile` 中切分子块（对应不同内存层级的分块加载） |
| `tTile Pad(tTile, pad_shape, pad_value);` | 对非对齐维度进行边界填充（例如将 $K=63$ 填充至 64 以对齐 MMA 指令） |
| `tTile Convert(tTile, scope, c_func);` | 在指定内存层级（`scope`）执行类型转换（如 `INT4Bit -> FLOAT16`） |
| `tTile TransformLayout(tTile, scope, index_map);` | 在指定内存层级按 `IndexMap` 执行张量布局变换 |

借助上述抽象，混合精度矩阵乘（如 $M=32, N=32, K=63$ 的 `FP16 × NF4` 计算，FP32 累加、FP16 输出）可声明为：

```python
C = compute(
    (M, N),
    lambda i, j: (sum(A[i, k]@FP16 * B[j, k]@NF4)@FP32)@FP32@FP16
)
# where M=32, N=32, K=63
```

在 NVIDIA GPU 上，编译器据此生成跨越四级存储金字塔（**L2 `[32]@1B` $\rightarrow$ L1 `[32]@4B` $\rightarrow$ L0 `[16,2]@16B` $\rightarrow$ Core `[16,16]@FP16`**）的完整调度执行计划：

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

### 3.3 `tTile-Graph` 与扩展后的三大设计空间（Slide 9）

面向端到端模型优化（如 LLaMA 中的 `Element-wise Mul -> MatMul` 子图），Ladder 将算子计算图下沉为 **`tTile-Graph`**，把每个算子细化至 `GMEM -> SMEM -> Reg -> Hardware Inst (HFMA2 / MMA.M16N8K16)` 的张量流图，从而开启三个全新的联合优化设计空间：

1. **设计空间 1（布局选择）**：每个 `tTile` 在各存储层级应当采用何种数据布局？
2. **设计空间 2（指令选择）**：每个计算节点应当映射到哪条底层硬件指令？
3. **设计空间 3（转换时机）**：低比特到高精度的类型转换（`dequant`）应当在哪个存储层级发生？

### 3.4 自动归一化与硬件指令匹配（Slide 10）

为解决设计空间 2，Ladder 引入两项核心机制：

#### （1）比特最近邻指令匹配（Bit-Nearest Instruction Matching）

根据计算模式与指令吞吐，将低精度输入匹配至最接近且高吞吐的目标硬件指令（例如 `INT4` 可转换为 `FP32 FMA`、`FP16 HFMA2` 或 `FP16 HMMA`）。以 RTX 3090 硬件指令库为例：

| 设备 | 硬件指令 | 数据类型 | 峰值吞吐 | 计算表达式 |
| :--- | :--- | :--- | :--- | :--- |
| RTX 3090 | `DFMA` | `FLOAT64` | 8.9 TFLOPS | `D[0] = A[0] * B[0] + C[0]` |
| RTX 3090 | `FMA` | `FLOAT32` | 35.6 TFLOPS | `D[0] = A[0] * B[0] + C[0]` |
| RTX 3090 | `IMAD` | `INT32` | 17.8 TOPS | `D[0] = A[0] * B[0] + C[0]` |
| RTX 3090 | `HFMA2` | `FLOAT16` | 35.6 TFLOPS | `D[0:2] = A[0:2] * B[0:2] + C[0:2]` |
| RTX 3090 | `DP4A` | `INT8` | 71.2 TOPS | `D[0] = dot(A[0:4], B[0:4]) + C[0]` |
| RTX 3090 | `HMMA.m16n8k16.f16` | `FLOAT16` | 142 TFLOPS | `D[0:16, 0:16] = dot(A[0:4], B[0:4]) + C[0]` |
| RTX 3090 | `IMMA.m16n8k32.s8` | `INT8` | 284 TOPS | `D[0:16, 0:16] = dot(A[0:4], B[0:4]) + C[0]` |

#### （2）基于迭代器的表达式自动归一化（Iterator-Based Auto Expr Normalization）

为使任意自定义算子（如 `conv2d`、stencil）自动探索能否映射到目标 Tensor Core / MFMA 指令，编译器分析所有循环迭代器的读写依赖并将其归类融合为三组矩阵乘标准轴：

- 仅出现在输出与左操作数（Input）中的轴 $(n, p, q)$ $\rightarrow$ 融合为 **`iter.I`**；
- 仅出现在输出与右操作数（Weight）中的轴 $(k)$ $\rightarrow$ 映射为 **`iter.J`**；
- 仅出现在左右操作数中的归约轴 $(c, r, s)$ $\rightarrow$ 融合为 **`iter.K`**。

原始 `conv2d` 表达式：

```python
for {n, k, p, q} in domain{128, 64, 112, 112}:
    for {c, r, s} in domain{3, 7, 7}:
        out[n, k, p, q] += input[n, c, p + r, q + s] * weight[k, c, r, s]
```

自动归一化为标准张量化程序：

```python
for {n, p, q, r, s, c} in domain{128, 112, 112, 7, 7, 3}:
    input1[n * 12544 + p * 112 + q, r * 21 + s * 3 + c] = input[v0, v1 * 2 + v3, v2 * 2 + v4, v5]

for {k, r, s, c} in domain{64, 7, 7, 3}:
    weight1[k, r * 21 + s * 3 + c] = weight[k, r, s, c]

for {i, j, k} in domain{1605632, 64, 147}:
    out[i, j] += input1[i, k] * weight1[k, j]
```

下表展示了 Slide 10 中 ResNet 各卷积层在 AMD MFMA 后端上的自动张量化映射表（`C0`–`C6`）：

| 层 | $n$ | $k$ | $p$ | $q$ | $c$ | $r$ | $s$ | stride | Input 布局 | Weight 布局 | 目标指令 | Auto Tensorize 映射 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| C0 | 128 | 64 | 224 | 224 | 3 | 7 | 7 | 2 | NHWC | HWIO | `mfma.m16n8k16` | `[n*12544+h*112+w, f, r*21+s*3+c] -> [I, J, K]` |
| C1 | 128 | 64 | 56 | 56 | 64 | 3 | 3 | 1 | NHWC | OHWI | `mfma.m16n8k16.trans` | `[n*3136+h*56+w, f, r*192+s*64+c] -> [I, J, K]` |
| C2 | 128 | 64 | 56 | 56 | 64 | 1 | 1 | 1 | NHWC | HWIO | `mfma.m16n8k16` | `[n*3364+h*58+w, f, c] -> [I, J, K]` |
| C3 | 128 | 64 | 56 | 56 | 64 | 1 | 1 | 1 | NHWC | OHWI | `mfma.m16n8k16.trans` | `[n*3364+h*58+w, f, c] -> [I, J, K]` |
| C4 | 128 | 128 | 28 | 28 | 128 | 3 | 3 | 1 | NHWC | OHWI | `mfma.m16n8k16.trans` | `[n*784+h*28+w, f, r*384+s*128+c] -> [I, J, K]` |
| C5 | 128 | 256 | 14 | 14 | 128 | 3 | 3 | 2 | NHWC | HWIO | `mfma.m16n8k16` | `[n*49+h*7+w, f, r*384+s*128+c] -> [I, J, K]` |
| C6 | 128 | 256 | 14 | 14 | 128 | 1 | 1 | 2 | NHWC | OHWI | `mfma.m16n8k16.trans` | `[n*64+h*8+w, f, c] -> [I, J, K]` |

### 3.5 硬件对齐的布局推导与传播（Slides 11–17）

#### （1）用解析推导取代 $O(N!)$ 布局搜索（Slides 11–12）

任意张量元素的排列组合空间高达 $O(N!)$，暴力搜索完全不可行。Ladder 引入硬件抽象 **`tDevice`**：

- 显式声明各存储层级（GMEM/SMEM/REG）偏好的访存模式；
- 显式声明 Warp 级硬件指令（如 `ldmatrix` 每线程从共享内存读取 8 个 FP16 元素并落入寄存器的对应位置）的线程-数据映射规则。

通过**自底向上的硬件指令选择（Bottom-Up Hardware Instruction Selection）**，直接**解析推导出（Deduce）**完美对齐硬件访问模式的内存布局。以 RTX 3090 上的 FP16 矩阵乘 TVM TIR 程序为例：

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

指定目标硬件 `"rtx-3090"` 后，自底向上选定四级指令链：

| 深度（Depth） | 层级类型 | 选定硬件指令 |
| :---: | :--- | :--- |
| 0 | Compute | `2xmma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` |
| 1 | Shared Load | `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` |
| 2 | Shared Store | `st.shared.v4.u32` |
| 3 | Global Load | `ld.global.v4.u32` |

布局推导引擎将原计算自动拆分为两部分：

1. **输入重排的访存密集型算子（Re-layout Op）**：
   ```python
   B[vi // 16, vj // 16, vi % 16, vj % 16] = \
       A[vi // 8 * 8 + vi % 4 * 2 + vj % 16 // 8,
         vj // 16 * 16 + vi % 8 // 4 * 8 + vj % 8]
   ```
2. **具备完美访存布局的计算密集型算子（TIR Module）**：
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

**优劣势权衡**：解析推导彻底消除了布局搜索空间，但若直接执行，前置数据布局重排算子会引入额外的运行时转换开销。

#### （2）基于 Tile-Graph 隐藏重排延迟（Slide 13）

借鉴 **Welder（OSDI 2023）** 的 Tile-Graph 算子融合思想（计算密集型与访存密集型算子通过**寄存器 L0** 互联，计算密集型算子之间通过**共享内存 L1** 互联），Ladder 提出两种零开销延迟隐藏策略：

1. **静态权重常量折叠（Constant Folding for Static Weights）**：推理期间模型权重是静态常量，直接将推导出的最优重排布局在编译/加载期离线重排完成，运行时重排开销降为零。
2. **算子间布局前向/反向传播（Layout Propagation Between Operators）**：将后续 `mma` 算子推导出的目标布局传播至前驱算子（例如 `HFMA2` 逐元素乘），令前驱算子写回数据时直接按目标布局落盘，从而消除两个算子之间的独立布局转换核函数。

#### （3）跨算子块布局传播的三种模式（Slides 14–16）

在实际计算流中，核心 `MMA` 周围常包裹着 `im2col`、`dequant`、`group-scale`、`Copy A/B` 等外围计算块，且存在指令维度不对齐与非线性映射关系。BitBLAS 将布局传播归纳为**三种模式**：

- **模式 1：线性变换（Linear Transformation）**——以转置（Transpose）为例，直接交换索引映射中的变量：
  ```python
  # 传播前（MMA 推导布局）
  lambda i, j: (i // 8 * 8 + j // 8 * 4 + i % 8 // 2, i % 2 * 8 + j % 8)
  # 经 Transpose 传播后
  lambda i, j: (j // 8 * 8 + i // 8 * 4 + j % 8 // 2, j % 2 * 8 + i % 8)
  ```
- **模式 2：压缩变换（Compressed Transformation）**——以反量化（`qweight [INT4]` $\rightarrow$ `weight [FLOAT16]`）为例，多个低比特权重压缩存储在同一个定宽单元中（沿压缩轴按位宽比折叠）：
  ```python
  # 传播前（weight: FLOAT16 布局）
  lambda i, j: (i // 8 * 8 + j // 8 * 4 + i % 8 // 2, i % 2 * 8 + j % 8)
  # 传播至 qweight（INT4 打包存储，每 8 个 4-bit 打包为 1 个 32-bit 单元）
  lambda i, j: (i // 8 * 8 + j * 4 + i % 8 // 2, i % 2)
  ```
- **模式 3：非单射变换（Non-Injective Transformation）**——以分组缩放反量化（Group-Wise Scaling，多个 `INT4` 权重共享同一个 `FP16` 缩放因子 `scale`）为例，呈现多对一映射，**无法直接传播布局**。

#### （4）冲突消解：布局自动微分与公共子表达式消除（Slide 17）

当出现两类典型布局冲突时，Ladder 采用解析逆变换与图优化消解：

1. **关联缓冲区布局冲突（Layout Conflict with Correlative Buffers）**：当权重 $B$ 接收传播布局 $B[j,k] = B(f(j,k))$，而分组缩放张量 $S$ 因非单射无法接收 $f$ 时，编译器对索引映射 $f$ 执行**布局自动微分（Layout Auto Differentiation）**自动求取其逆映射 $f'$（例如将前向拆维 `lambda i: (i // 16, i % 16)` 沿计算图自动反转为 `lambda i, j: i * 16 + j`），从而在访问缩放因子时用 $S[f'(j,k)] = S[j,k]$ 精准对齐反量化索引。
2. **多消费者分支布局冲突（如残差连接 `Add -> Conv -> Add`）**：当同一个上游 `Add` 输出既要作为 `Conv` 的输入（需求布局 `tTile A`），又要经残差边直连下游 `Add`（需求布局 `tTile B`）时，利用 **CSE（公共子表达式消除）** 统一上游输出为 `tTile A`，仅在残差边上施加复合差分变换 `tTile A' + tTile B`。该优化带来约 **10% 额外性能提升**，使端到端性能达到与 TensorRT 相当的水平。

### 3.6 面向延迟的优化搜索策略（Slide 18）

扩大后的设计空间揭示了**显存占用效率与执行延迟效率之间的权衡**，核心体现在设计空间 3——**在哪个存储层级执行反量化（Dequantize）**：

| 反量化执行层级 | 计算开销 | 访存带宽节省 | 适用场景特征 |
| :--- | :--- | :--- | :--- |
| **REG（寄存器级）** | 较高（每次复用需在线程寄存器中解包） | **最大化节省**（GMEM 与 SMEM 均存压缩低比特） | 严格访存受限、SMEM 容量吃紧的场景 |
| **SMEM（共享内存级）** | 中等（每搬运一次 Tile 解包一次，供多次 MMA 复用） | 显著节省 GMEM 带宽 | 中等复用比、寄存器压力大的场景 |
| **GMEM（全局显存级）** | 极低（提前展开） | 访存开销极大 | 仅适用于高算术强度且显存充裕的极端场景 |

**搜索策略**：当系统存储资源充足时，编译调度器额外搜索在不同存储层级执行类型转换的端到端延迟开销，并自动选择**总延迟最短**的配置。

### 3.7 Ladder 与 BitBLAS 系统总览（Slide 19）

两者构成互补的两层软件栈：

- **Ladder（端到端编译优化系统）**：前端接入 PyTorch / ONNX $\rightarrow$ 构建基于 `tType & tTile` 的 `tTile-Operator` 数据流图（DFG）$\rightarrow$ 基于 **Welder（OSDI'23）** 与 **Roller（OSDI'22）** 执行图级与算子级调度变换 $\rightarrow$ 基于 **TVM** 完成 PTX/ISA 级底层代码生成 $\rightarrow$ 输出 CUDA（NVIDIA GPU）、HIP（AMD GPU）等现代加速器可执行代码。已实际用于 1.58-bit 模型推理。
- **BitBLAS（运行时混合精度内核库）**：将 Ladder 的核心能力（Auto Tensorization、Layout Propagation、Hardware-Aware Tuning）封装为开箱即用的 Python/CUDA 算子库，通过极简配置即可自动生成并编译目标内核：

```python
matmul_config = bitblas.MatmulConfig(
    A_dtype="float16",
    W_dtype="int4",
    accum_dtype="float16",
    out_dtype="float16",
    ...
)
Matmul = bitblas.matmul(matmul_config)
```

生产落地生态：BitBLAS 已集成至 **vLLM、AutoGPTQ、EfficientQAT、HQQ**，并已部署到微软 **Ads 团队用于 BitNet 1.58-bit 线上服务**。

### 3.8 基于 `LOP3` 与分块交错的向量化快速反量化（Slides 20–21）

#### （1）传统标量反量化的瓶颈

常规反量化路径为：`32-bit (= 8×int4b)` $\xrightarrow{\text{位逻辑指令}}$ `8×int32b / 8×int8b` $\xrightarrow{\text{类型转换指令 I2F}}$ `8×float16`。该路径引入大量标量位操作与整浮转换指令；在低比特且标量 CUDA Core 算力相对较弱的硬件（例如 NVIDIA A100）上，反量化计算会迅速成为内核瓶颈。

#### （2）IEEE 754 FP16 魔数技巧与 `LOP3` + `SUB2` 向量化反量化

借鉴 *Who Says Elephants Can't Run: Bringing Large Scale MoE Models into Cloud Scale Production* 的位级转换原理，IEEE 754 FP16 的数值定义为：

$$(-1)^{\text{sign}} \times 2^{\text{exponent} - 15} \times \left(1 + \frac{\text{fraction}}{1024}\right)$$

当固定 $\text{sign}=0$、$\text{exponent}=25$（即偏置指数 $2^{25-15}=2^{10}=1024$，对应 FP16 十六进制魔数 `0x6400`）时，尾数域的任意整数值 $\text{fraction} \in [0, 1023]$ 满足线性关系：

$$1024 \times \left(1 + \frac{\text{fraction}}{1024}\right) = 1024 + \text{fraction}$$

例如将整数 `3` 转换为 `3.0f16`：

1. 将魔数 `0x6400` 与 `0x0003` 按位或（`0x6400 | 0x0003`），直接构造出表示 $1024 + 3 = 1027.0$ 的 FP16 位串；
2. 减去 `1024.0` 即得精确的 FP16 浮点数 `3.0`：$(1024 + 3) - 1024 = 3.0$。

结合 **权重交错（Weight Interleave）**，可在 32-bit 寄存器上并行转换一对 FP16（`half2`）：

- 离线将 8 个 4-bit 权重 `[e0, e1, e2, e3, e4, e5, e6, e7]` 重排交错为 `[e0, e2, e4, e6, e1, e3, e5, e7]`；
- 运行时用单条 **`LOP3`** 三元逻辑指令将两个 4-bit 槽位与魔数 `0x64006400` 一次性掩码拼装为两个 FP16 位串（`[Magic|4b, Magic|4b]`）；
- 再用单条 **`SUB2`（`hsub2`）** 指令并行减去 `(1024.0, 1024.0)`，直接产出 `2×FLOAT16`。

#### （3）BitBLAS 扩展：分块级交错（Chunk-Level Interleave）

传统逐元素交错难以直接推广到更低位宽（如 2-bit、1-bit），因为高密打包下直接掩码会产生大量无效空位（`e0, e4, e8, e12, N/A, N/A, N/A, N/A, e1, e5, e9, e13, ...`）。BitBLAS 提出**分块级交错（Chunk-Level Interleave）**：

- **离线常量折叠期（Constant Fold）**：以 Chunk 为粒度调整权重块序（例如 `[CHUNK0, CHUNK2, CHUNK1, CHUNK3]` $\leftrightarrow$ `[CHUNK0, CHUNK1, CHUNK2, CHUNK3]`）；
- **内核运行期（Within Kernel）**：单次向量掩码提取 `[CHUNK0, N/A, CHUNK2, N/A]` 后直接送入向量化快速反量化管线。

该机制将快速反量化统一推广至 **1-bit / 2-bit 到 8-bit / 16-bit 全位宽谱系**，并同样支持 **`FP8 -> FP16`** 快速反量化。

#### （4）A100 快速解码性能收益（Slide 21）

在 A100 GPU 上以 `cuBLAS-W_FP16 A_FP16`（1.0×）为基准，对比 `bitblas_W_FP16 A_FP16`、`BitBLAS-Naive`（未启用快速反量化）与 `BitBLAS-Fast`（启用向量化交错反量化）在四个 LLM 解码形状 `M0–M3` 上的归一化加速比（注：原幻灯片子图标题写作 `W_FP16 A_INT4`、`W_FP16 A_INT2`、`W_INT8 A_INT2`，实际对应 4-bit/2-bit 权重搭配 FP16/INT8 激活的解码 GEMV）：

| 精度配置（原片标注） | 形状 M0 (Naive / Fast) | 形状 M1 (Naive / Fast) | 形状 M2 (Naive / Fast) | 形状 M3 (Naive / Fast) |
| :--- | :---: | :---: | :---: | :---: |
| FP16×INT4 (`W_FP16 A_INT4`) | ~3.0× / **~4.3×** | ~1.7× / **~2.4×** | ~2.7× / **~4.2×** | ~2.7× / **~4.0×** |
| FP16×INT2 (`W_FP16 A_INT2`) | ~3.0× / **~5.1×** | ~1.9× / **~2.4×** | ~2.7× / **~4.2×** | ~2.7× / **~4.0×** |
| INT8×INT2 (`W_INT8 A_INT2`) | ~6.2× / **~8.0×** | ~2.8× / **~3.4×** | ~4.6× / **~7.7×** | ~4.8× / **~6.9×** |

可见在低比特（尤其是 2-bit 与 INT8 激活组合）场景下，仅消除反量化计算瓶颈即可将算子吞吐额外提升 **1.3×–1.7×**。

### 3.9 面向动态维度 $M$ 的快速内核调优与分发（Slides 22–23）

构建通用高性能内核库面临不同矩阵形状偏好不同分块配置（如 `Kernel_256x256x32`、`Kernel_16x64x32`、`Kernel_32x128x32`）的难题。但 LLM 推理负载具有一个关键结构特征：**仅有一个维度 $M$（即 `batch_size × seq_len`）是动态变化的，$N$ 与 $K$ 由模型权重形状静态固定。**

BitBLAS 据此设计了**动态范围配置 + 并行调度生成 + 串行硬件评测 + 自动分发代码生成**流水线：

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

1. **并行调度生成（Parallel Schedule Generation）**：针对每个锚点维度（`M=1, 16, 32, 64, ...`）并行启动多个 Roller Worker 生成候选配置；
2. **串行真实硬件评估（Serial Hint Evaluation）**：按序在目标 GPU 上执行计时评测，将最优配置写入 **Kernel Database**（例如运行时 $M=26, N=1024, K=1024$ 命中 `Kernel_32x128x32`）；
3. **自动生成 C/CUDA 动态分发函数（Generate Dispatch Function）**——Slide 23 展示的真实生成代码（`N=3200, K=2160, INT8×INT2`）：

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

## 4. 实验评估：NVIDIA 与 AMD 端到端及算子级基准（Slides 24–26）

### 4.1 端到端模型推理性能（A100 80G，Slide 24）

实验在 NVIDIA A100 80G 上覆盖六大典型架构：**LLaMA**、**BLOOM**（分别测试 `BS1 SEQ1`、`BS32 SEQ1`、`BS1 SEQ4096`）、**ResNet**、**ShuffleNet**、**Conformer**、**ViT**（分别测试 `BS1`、`BS128`），对比框架包括 Welder（1.0× 基线）、PyTorch-Inductor、ONNXRuntime、TensorRT、vLLM、vLLM-$W_{\text{INT4}}A_{\text{FP16}}$、AMOS、TensorIR 以及多精度配置的 Ladder（$W_{\text{FP16}}A_{\text{FP16}}$、$W_{\text{INT4}}A_{\text{FP16}}$、$W_{\text{NF4}}A_{\text{FP16}}$、$W_{\text{FP8}}A_{\text{FP8}}$、$W_{\text{MXFP8}}A_{\text{MXFP8}}$、$W_{\text{INT1}}A_{\text{INT8}}$、$W_{\text{INT4}}A_{\text{INT8}}$、$W_{\text{INT4}}A_{\text{INT4}}$、$W_{\text{INT1}}A_{\text{INT4}}$）。

核心结论汇总：

| 精度与对比场景 | 端到端性能结果 |
| :--- | :--- |
| **$W_{\text{FP16}}A_{\text{FP16}}$** | 相比 Welder 与 TensorRT 平均取得 **~1.1× / 1.1×** 加速 |
| **$W_{\text{INT4}}A_{\text{FP16}}$（GPTQ）** | 相比 `vLLM-W_INT4 A_FP16` 平均取得 **~2.3×** 加速 |
| **$W_{\text{INT1}}A_{\text{INT8}}$（BitNet）** | 在 `BLOOM-176B-BS1SEQ1` 上相比 `Ladder-W_FP16 A_FP16` 取得最高 **8.8×** 加速 |
| **算子兼容性覆盖** | AMOS 与 TensorIR 均无法支持 Conformer，AMOS 无法支持 ViT；Ladder 在全部 6 类架构与多样混合精度上均实现无缝编译与显著加速 |

### 4.2 单算子性能：GEMV 与 GEMM 跨平台对比（Slide 25）

#### （1）A100 权重量化 GEMV 性能（LLM 典型形状 `V0–V5`，基准为 `cuBLAS-W_FP16 A_FP16`）

| 实现方案 | 加速比范围（V0–V5 相对 cuBLAS FP16） | 工程特征分析 |
| :--- | :---: | :--- |
| `FasterTransformer-W_INT4 A_FP16` | ~2.0×–3.3× | 传统手写 CUDA 核，低批次带宽与反量化优化受限 |
| `vLLM-W_INT4 A_FP16` | ~1.8×–2.5× | 早期未融合交错布局的 GPTQ 核 |
| `TensorRT-LLM-W_INT4 A_FP16` | ~3.4×–4.4× | NVIDIA 深度手调内核 |
| `Marlin-W_INT4 A_FP16` | ~3.8×–4.3× | 业内著名的手工汇编级最优 4-bit 内核 |
| **`Ladder-W_INT4 A_FP16`** | **~4.0×–4.3×** | **全自动编译生成，全面追平甚至在 V0 等形状上超越 Marlin 与 TensorRT-LLM** |
| `Ladder-W_FP4 A_FP16` | ~2.2×–2.6× | 非线性浮点 4-bit 格式自动反量化 |
| **`Ladder-W_INT1 A_INT8`** | **~9.8×–13.8×** | 极致 1-bit 权重压缩叠加 INT8 计算路径 |

#### （2）AMD MI250 FP16 GEMM 性能（相对硬件峰值 FLOPS，形状 `M0–M5`）

| 实现方案 | 硬件峰值利用率（M0–M5） | 表现说明 |
| :--- | :---: | :--- |
| `TensorIR` | ~20%–31% | 缺乏 MFMA 布局推导，利用率低 |
| `rocBLAS` | ~32%–62% | 在非规整 LLM 形状（M1/M2/M4/M5）上跌落明显 |
| **`Ladder`** | **~73%–76%** | **在所有形状上稳定达到 73%–76% 硬件峰值，全面领先 rocBLAS** |

#### （3）NVIDIA A100 与 RTX 3090 FP16 GEMM 性能（相对 `cuBLAS`，形状 `M0–M5`）

- **RTX 3090**：`Ladder-RTX3090` 达到 cuBLAS 的 **1.03×–1.15×**，与 `CUTLASS-RTX3090`（~1.08×–1.18×）持平，显著超越 `TensorIR`（~0.68×–0.88×）与 `AMOS`（~0.54×–0.73×）。
- **A100**：`Ladder-A100` 稳定达到 cuBLAS 的 **~1.00×–1.02×**，与 `CUTLASS-A100`（~1.06×–1.15×）处于同一量级，远超 `AMOS-A100`（~0.38×–0.75×）与 `TensorIR`（~0.58×–0.75×）。

### 4.3 系统缩放规律：Decode 与 Prefill 的差异化收益（Slide 26）

在 10 种混合精度组合（$W_{\text{INT8/4/2/1}}A_{\text{FP16}}$、$W_{\text{INT8/4/2/1}}A_{\text{INT8}}$、$W_{\text{INT4/2/1}}A_{\text{INT4}}$）上对比 `Ladder-W_FP16 A_FP16`，揭示了 LLM 两阶段截然不同的硬件缩放机制：

| 推理阶段 | 典型负载 | 核心硬件瓶颈 | 量化收益来源 | 端到端最高加速 | 单核最高加速 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Decode（解码）** | `BS1 SEQ1` | 显存带宽受限（Memory-Intensive） | 更低权重位宽直接缩减 HBM 读取字节数 | **6.4×** | **10.1×** |
| **Prefill（预填充）** | `BS1 SEQ4096` | 计算吞吐受限（Compute-Intensive） | 仅量化权重（$W_{\text{low}}A_{\text{FP16}}$）加速比约 1.0×；需同步量化激活以触发更高吞吐硬件指令（如 INT8/INT4 Tensor Core） | **2.4×** | **3.7×** |

---

## 5. Jupyter 教程体系、总结与向 TileLang 的演进（Slides 2, 10, 20, 22, 27–28）

### 5.1 官方 Jupyter Tutorials 模块导览

配套开源仓库 [microsoft/BitBLAS/tutorials](https://github.com/microsoft/BitBLAS/tree/main/tutorials) 与幻灯片中标注的实战教程相互对应，构成从原理验证到工程部署的完整路径：

1. **Auto Tensorize（Slide 10）**：演示如何在 TVM TensorIR 上利用迭代器分类与比特最近邻匹配，将自定义卷积与矩阵乘表达式自动张量化至 NVIDIA HMMA / IMMA 或 AMD MFMA 指令。
2. **Fast Dequantize（Slide 20）**：演示 `INT4 -> FP16`、`INT2 -> FP16`、`FP8 -> FP16` 的 `LOP3` 魔数反量化指令序列与分块交错（Chunk-Level Interleave）权重预处理函数（`transform_weight`）。
3. **Fast Codegen & Dynamic Codegen（Slide 22）**：演示如何配置 `bitblas.MatmulConfig(M=[1, 16, 32, 64, 128, 256, 512], ...)`，通过并行 Roller 调优构建 Kernel Database，并导出含动态 $M$ 分发逻辑的共享库。
4. **TileLang 迁移教程（Slide 27）**：展示如何以显式分块语言（Tile Language）编写混合精度反量化 GEMM、Stream-K 及 FlashAttention 内核。

### 5.2 核心贡献总结（Slide 27 左）

1. 提出通用张量抽象（`tType`、`tTile`）与四大调度原语，赋予机器学习编译器端到端张量级调度能力；
2. 提出硬件对齐的内存布局传播策略，实现布局自动解析推导并借助常量折叠与算子传播消除转换开销；
3. 提出比特最近邻且指令对齐的自动张量化策略；
4. 引入面向延迟的搜索策略，在多级存储体系中自动权衡反量化落点；
5. 设计并开源了 **Ladder** 编译系统与 **BitBLAS** 混合精度算子库。

### 5.3 来自社区的三大现实挑战与 TileLang 演进（Slide 27 右 & Slide 28）

尽管 BitBLAS 已深度集成进 vLLM、AutoGPTQ 与 HQQ，真实生产环境暴露出三项棘手挑战：

1. **编译耗时过长**：即便配备 Kernel Database，首次为新模型形状动态编译内核仍然耗时较长，运行时编译库（Runtime Kernel Library）容易影响终端用户体验。
2. **基于调度的实现难以扩展（Schedule-Based Extensibility）**：TVM Schedule 范式对外部开发者门槛高，难以快速扩展新的混合精度算子变体。
3. **难以表达复杂前沿算子**：基于传统 Schedule 原语很难自然描述 **Stream-K**、**FlashAttention** 等包含复杂异步流水线与非规则归约逻辑的算子。

**演进方向**：团队正在推进 **TileLang（Tile Language）** 来系统性解决第 2 与第 3 个问题——相较于 Triton 难以精细表达低比特位操作与寄存器级反量化逻辑，TileLang 在保留高层次 Tile 编程易用性的同时，暴露出对 Shared Memory、寄存器布局、异步拷贝与位级反量化原语的精细控制力。

- 开源仓库：[https://github.com/microsoft/BitBLAS](https://github.com/microsoft/BitBLAS)
- 论文出处：*Ladder: Enabling Efficient Low-Precision Deep Learning Computing through Hardware-aware Tensor Transformation*（OSDI 2024）
