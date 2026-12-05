---
title: 下一代 GPU DSL 与跨平台后端（L25/31/33/74/75/79）
---

本模块汇集了 GPU MODE 课程中面向**异构硬件后端、低比特编译、新型注意力核函数、极简 Tile DSL 与自动化超优化器**的六场核心前沿讲座（Lecture 25、31、33、74、75、79）。纵观这六讲，可以清晰看到现代 GPU 算子工程的三条主线：其一是跨越 NVIDIA CUDA、AMD ROCm（CDNA3/MI300X）与 Apple Silicon（Metal UMA）的底层硬件抽象；其二是以 **Tile 编程**与**布局代数/传播**为核心的新一代编程范式（ROCm Composable Kernel、BitBLAS/Ladder、ThunderKittens），用以弥合 PyTorch/Triton 的易用性与手写汇编的峰值性能之间的鸿沟；其三是算法—硬件协同设计与自动化探索（PaTH/PaTH-FoX 的紧致 WY 分块注意力核，以及 Mirage 基于 $\mu$Graph 与有限域验证的多层级超优化器）。

---

## Lecture 25：AMD ROCm Composable Kernel（CK）—— 可组合核函数与 Tile 编程

**主讲人**：Haocong Wang（AMD Composable Kernel 团队，致谢 Chao Liu，2024 年 7 月 20 日）<d-footnote>上游资料：`upstream/lecture_025/AMD_ROCm_Speaking_Composable_Kernel_July_20_2024.pdf`，代码库：[ROCm/composable_kernel](https://github.com/ROCm/composable_kernel)，ROCm Flash-Attention 示例：`example/91_tile_program/flash_attention_fwd_impl.hpp`。</d-footnote>

### 25.1 高 GPU 利用率的挑战与 AMD CDNA 微架构背景

将自定义 AI 负载映射到现代 GPU 上以达到高利用率面临三重结构性难题：

1. **复杂的 GPU 编程模型与快速迭代的硬件**：开发者必须同时驾驭多层存储体系（Global Memory、片上共享内存 LDS、寄存器文件 VGPR/SGPR/AGPR、多级缓存）以及多种异构计算单元——在 AMD CDNA（如 MI250X / MI300X）架构上，计算单元（Compute Unit, CU / Workgroup Processor, WGP）内部包含向量算术逻辑单元（VALU）、数据并行原语（DPP, Data Parallel Primitives）以及矩阵核心（Matrix Cores / MFMA, Matrix Fused Multiply-Add）。每条波前（Wavefront）在 CDNA 架构上包含 **64 个线程**（NVIDIA Warp 为 32 线程），共享每 CU 64 KB 的**局部数据共享存储（LDS, Local Data Share）**。
2. **高度定制化的算法形态**：卷积神经网络（CNN）中的高维张量与不规则图像尺寸需要极其复杂的坐标映射；融合核函数（如 FlashAttention）则需要在片上连续串联多个矩阵乘、归约与逐元素算子。
3. **开发效率与极致性能的矛盾**：机器学习算法演进迅速，开发者迫切需要一种既能快速迭代、又不牺牲厂商级峰值性能的编程工具。

### 25.2 Composable Kernel（CK）的设计哲学与两大核心抽象

CK 是一个以 C++ 模板构建的高性能核函数库与编程范式，核心目标为**性能（Performance）、生产力（Productivity）与可移植性（Portability）**，强调系统化、自完备、可组合与可复用的组件设计。其底层支柱由两大抽象构成：

#### 1. 坐标变换原语（Coordinate Transformation Primitives）

为降低不规则张量与复杂数据排布带来的算法复杂度，CK 将张量访问解耦为三层坐标空间映射：

$$
\text{Transformed Coordinate Space } W \longrightarrow \text{Naive Coordinate Space } X \longrightarrow \text{Raw Memory Coordinate Space } Y
$$

- **基础张量视图与地址空间**：通过 `make_naive_tensor_view<>()` 绑定原始指针与逻辑步长，支持显式标注内存层级与写入语义：
  - 地址空间枚举：`AddressSpaceEnum::Global`、`AddressSpaceEnum::Lds`、`AddressSpaceEnum::Vgpr` 等。
  - 内存数据操作枚举：`InMemoryDataOperationEnum::Set`、`InMemoryDataOperationEnum::AtomicAdd`。
- **可组合坐标变换算子**：
  - `make_pad_transform()`：边界补零（Padding）逻辑抽象，避免核函数内部充斥越界分支。
  - `make_merge_transform()`：将多维坐标线性折叠为单一维度（如合并 Batch 与空间维度）。
  - `make_xor_transform()`：对地址位执行异或重排（XOR Swizzling），用于消除 LDS 共享内存 Bank Conflict。
  - `make_passthrough_transform()` / `make_freeze_transform()`：透传或冻结特定维度坐标。
- **典型应用 —— 隐式 GEMM 卷积（Implicit GEMM Convolution / Im2Col 变换图）**：传统卷积若显式执行 Im2Col，会产生巨大的中间矩阵并耗尽 HBM 带宽与容量。利用 CK 的坐标变换原语，可直接将输入张量 $(N, H_i, W_i, C)$ 与滤波器 $(K, Y, X, C)$ 通过有向无环变换图（Im2Col Transformation Graph）动态映射为等价的 2D GEMM 视图 $(M, K_{\text{gemm}}) \times (K_{\text{gemm}}, N_{\text{gemm}})$，底层直接复用高度优化的 `mGEMM` 流水线，实现零中间张量物化。

#### 2. Tile 编程（Tile Programming / `ck_tile`）

CK 新一代 `ck_tile` 接口的设计目标是**无妥协的生产力与性能**——非 GPU 专家能写出正确的功能性核函数，GPU 专家则能注入极致底层优化，且核心算法代码保持架构无关：

- **设计决策**：
  - 仅暴露 **Tile 级接口**（涵盖张量算子与操作数），隐藏单线程索引与硬件细节；
  - 接口布局反映数学上的概念数据排布，而非底层物理寄存器分配；
  - 保留表达所有底层优化（双缓冲、异步拷贝、Bank 无冲突 Swizzling、指令交错）的能力。
- **核心组件**：
  - **分布式张量（Distributed Tensor）**：Tile 级视图数据结构，自动管理 Tile 内各元素在每个线程私有寄存器（VGPR）间的分布映射。
  - **可复用 Tile 级算子**：例如 `load_tile()`、`store_tile()`（在 Global Memory、Shared Memory/LDS 与寄存器间搬运分块）以及 `warp_gemm()`（调用底层 MFMA 矩阵指令完成 Wavefront 级分块矩阵乘）。
  - **策略（Policy）**：用于将具体硬件优化策略注入到 Tile 流水线中。

### 25.3 核函数定制化架构与 ROCm Flash-Attention

CK 将完整核函数解构为四个正交模块：**Kernel = Problem + Pipeline + Policy + Epilogue**：

| 组件 | 职责 | 定制方式 |
| :--- | :--- | :--- |
| **Problem** | 描述数学问题规格（数据类型、Tile 尺寸、内存布局） | 参数化配置 |
| **Pipeline** | 通过 Tile Programming API 编排数据搬运（`load_tile`/`store_tile`）与计算（`warp_gemm`）流程 | 可复用厂商优化 Tile Pipeline，或编写用户自定义 Tile Pipeline |
| **Policy** | 针对特定 Pipeline 定义底层数据访问模式、坐标变换原语与微架构调优策略 | 可使用厂商预定义 Policy，或注入用户自定义 Policy 调优现有核函数 |
| **Epilogue** | 定义主循环结束后的融合后处理（如 Bias、激活函数、写回格式转换） | 组合式算子融合 |

这种分层带来两种无缝扩展路径：若要为**现有核函数**加入新优化，只需替换 Policy；若要实现**全新核函数**（如定制注意力变体），则基于 Tile Primitives 编写新的 Pipeline，同时复用 AMD 专家维护的底层变换原语与 MFMA 封装。

在 **ROCm Flash-Attention 前向实现**（`flash_attention_fwd_impl.hpp`）中，CK 将并行度划分为两层：
- **Inter-WGP 并行**：沿 Batch、注意力头（Head）与 Query 分块维度分配至不同 WGP/CU 并行执行；
- **Intra-WGP 循环**：每个 WGP 将当前 $Q$ 分块驻留片上，循环从 HBM 加载 $K^T$ 与 $V$ 分块至 LDS（Shared Memory），经 `load_tile()` 载入分布式寄存器张量，调用 `warp_gemm()` 依次计算 $S = QK^T$、在线 Softmax 归一化缩放与 $O = PV$ 累加，全程避免将 $O(N^2)$ 注意力矩阵写回 HBM。

---

## Lecture 31：Apple Metal 核函数入门与 GEMM 渐进优化

**主讲人**：malfet（PyTorch MPS 后端核心维护者）<d-footnote>上游资料：`upstream/lecture_031/Beginner's guide to Metal kernels.pdf` 及完整基准源码 `upstream/lecture_031/gemm_perf_studies.mm`。</d-footnote>

### 31.1 动机、GPGPU 演进史与 Apple Silicon 统一内存

现代 Apple Silicon 笔记本上 CPU 算力约为 110 GFLOP/s，而集成 GPU 算力可达 **7 TFLOP/s**（数十倍差距）。由于 Apple GPU 不支持 CUDA，PyTorch 自 1.12 起引入了 **MPS（Metal Performance Shaders）** 后端以释放 Apple GPU 算力；当内置算子缺失或性能不足时，开发者可直接编写自定义 Metal 核函数并无缝互操作。

GPGPU 简史清晰交代了 Metal 的历史位置：
- **1992**：OpenGL 1.0 发布，仅支持固定渲染管线；
- **2004**：OpenGL 1.4/2.0 引入可编程着色器（GLSL），同期 Ian Buck 博士论文展示利用片元着色器进行通用科学计算；
- **2007**：NVIDIA 发布 CUDA；
- **2009**：Apple 主导发起跨平台 OpenCL；
- **2014–2015**：Apple 推出 **Metal**，取代 OpenGL 与 OpenCL，统一覆盖 macOS、iOS 与 visionOS。

Apple Silicon 的关键硬件特征是**统一内存架构（Unified Memory Architecture, UMA）**：CPU 与 GPU 共享同一块物理内存，通过 `MTLResourceStorageModeShared` 创建的 `MTLBuffer` 可实现真正的**零拷贝（Zero-Copy）**跨处理器共享，无需像独立显卡那样经由 PCIe 进行 Host-to-Device 拷贝。

### 31.2 Metal 核心术语、执行模型与 PyTorch ATen 集成

Metal 编程模型与 CUDA 高度同构，主要概念对应关系如下：

- **Metal Shader（MSL）**：运行在 GPU 上的计算着色器代码，基于 C++14/17 扩展，提供显式地址空间修饰符（`device` 全局读写内存、`constant` 只读常量内存、`threadgroup` 片上共享内存、`thread` 线程私有寄存器）和属性绑定语法（`[[buffer(i)]]`、`[[thread_position_in_grid]]`）。
- **Command Queue → Command Buffer → Compute Command Encoder → Compute Pipeline State（PSO）**：宿主端（Objective-C/Swift/metal-cpp）将编译好的核函数封装为 PSO，在 Command Encoder 上绑定缓冲区与标量常量，下发线程网格后提交执行。
- **Threadgroup 与 SIMD-group**：线程被组织为 **Threadgroup**（等价于 CUDA Block），内部进一步划分为 **32 线程的 SIMD-group**（等价于 CUDA Warp）。Apple GPU 在硬件层面提供 `simdgroup_matrix` 原语，允许整个 SIMD-group 协同执行 $8 \times 8$ 硬件矩阵乘累加。
- **MPS 与 MPSGraph**：MPS 是 Apple 官方优化的算子库（等价于 cuBLAS/cuDNN）；MPSGraph 则是图级编译器，负责将多个着色器自动融合（PyTorch MPS 默认执行路径）。

下面是讲座中展示的 MSL 核函数（`triu_indices`）与宿主端编码、以及 PyTorch ATen（`CrossKernel.mm`）通过 `MetalShaderLibrary` 进行 JIT 编译和调度的完整模式：

```metal
// Metal Shading Language (MSL) 示例：triu_indices
template <typename scalar_t>
kernel void triu_indices(device scalar_t * tensor [[buffer(0)]],
                         constant int64_t& rectangle_size [[buffer(1)]],
                         constant int64_t& triu_size [[buffer(5)]],
                         uint linear_index [[thread_position_in_grid]]) {
  int64_t r, c;
  if (linear_index < rectangle_size) {
    // 坐标位于上方矩形区域内
    r = linear_index / col;
    c = linear_index % col;
  }
}
```

```objc
// PyTorch ATen MPS 后端调度示例（CrossKernel.mm）
dispatch_sync_with_rethrow(mpsStream->queue(), ^() {
  @autoreleasepool {
    id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
    auto crossPSO = lib.getPipelineStateForFunc(
        "cross_" + scalarToMetalTypeString(out));
    [computeEncoder setComputePipelineState:crossPSO];
    mtl_setBuffer(computeEncoder, input, 0);
    mtl_setBuffer(computeEncoder, other, 1);
    mtl_setBuffer(computeEncoder, out, 2);
    [computeEncoder setBuffer:kernelDataOffsets offset:0 atIndex:3];
    [computeEncoder setBytes:&out_dim_stride length:sizeof(int64_t) atIndex:4];
    [computeEncoder setBytes:&input_dim_stride length:sizeof(int64_t) atIndex:5];
    [computeEncoder setBytes:&other_dim_stride length:sizeof(int64_t) atIndex:6];
    mtl_dispatch1DJob(computeEncoder, crossPSO, numThreads);
  }
});
```

### 31.3 性能分析（Profiling）与调试方法

- **Xcode GPU Capture**：Mac 上最强的 Metal 分析工具是 Xcode。在运行时设置环境变量 `MTL_CAPTURE_ENABLED=1`，并在代码中调用 `MTLCaptureManager` 将执行轨迹捕获为 `.gputrace` 文件，即可在 Xcode 中逐指令检查寄存器占用、SIMD 利用率与内存带宽瓶颈。
- **命令行基准测试**：Metal 缺乏类似 `ncu` 的纯命令行硬件计数器工具，CLI 下通常通过在循环末尾显式调用 `torch.mps.synchronize()` 测量 CPU 墙钟时间（如使用 `torch.utils.benchmark.Timer.blocked_autorange()`）：

```python
def bench_unary(m, n, unary_func, dtype=torch.float32, device="cpu"):
    if device == "mps":
        sync_cmd = "torch.mps.synchronize()"
    elif device == "cuda":
        sync_cmd = "torch.cuda.synchronize()"
    else:
        sync_cmd = ""
    t = Timer(
        stmt=f"f(x);{sync_cmd}",
        setup=f"x=torch.rand(({m}, {n}), dtype={dtype}, device='{device}')",
        globals={'f': unary_func},
        language="python", timer=default_timer
    )
    return t.blocked_autorange()
```

- **命令行 API 校验**：通过 Apple Metal Validation 层（`man MetalValidation`）检测越界绑定与非法状态设置。

### 31.4 实战案例：`gemm_perf_studies.mm` 四阶段矩阵乘优化

讲座以 `upstream/lecture_031/gemm_perf_studies.mm`（计算 $M=32, N=4128, K=4096$ 的行主序 $A$ 与列主序 $B$ 乘积，典型于小批次 LLM 推理 GEMV/瘦矩阵 GEMM 场景）为主线，演示了从朴素实现到向量化、寄存器分块与内存访问协同的演进（期间还穿插了一段对比：向 Llama-2 请求 Metal GEMV 核函数时，模型直接产生了 OpenCL 幻觉代码 `global float *` 与 `get_global_id(0)`）。

#### 阶段 0：Naive 标量实现（每线程计算 1 个输出元素）

```metal
kernel void gemm(constant float *A [[buffer(0)]],
                 constant float *B [[buffer(1)]],
                 device float *outputData [[buffer(2)]],
                 constant uint3 &sizes [[buffer(3)]],
                 uint2 thread_index [[thread_position_in_grid]]) {
  const uint lda = sizes.y;
  const uint ldc = sizes.z;
  const uint m = thread_index.y; // 0..sizes.x-1
  const uint n = thread_index.x; // 0..sizes.z-1
  constant auto *A_ptr = A + m * lda;
  constant auto *B_ptr = B + n * lda;

  float rc = 0.0;
  for (uint k = 0; k < sizes.y; k++) {
    rc += A_ptr[k] * B_ptr[k];
  }
  outputData[m * ldc + n] = rc;
}
```

#### 阶段 1：`float4` SIMD 向量化（`vec4_gemm`）

将指针强制转换为 `constant float4 *`，每次迭代读取 128-bit（4 个 `float`）并调用内置 `dot()`，循环次数减少 4 倍，同时显著降低指令发射开销并加宽访存事务：

```metal
using namespace metal;

kernel void gemm(constant float *A [[buffer(0)]],
                 constant float *B [[buffer(1)]],
                 device float *outputData [[buffer(2)]],
                 constant uint3 &sizes [[buffer(3)]],
                 uint2 thread_index [[thread_position_in_grid]]) {
  const uint lda = sizes.y;
  const uint ldc = sizes.z;
  const uint m = thread_index.y;
  const uint n = thread_index.x;
  constant auto *A_ptr = reinterpret_cast<constant float4 *>(A + m * lda);
  constant auto *B_ptr = reinterpret_cast<constant float4 *>(B + n * lda);

  float rc = 0.0;
  for (uint k = 0; k < sizes.y / 4; k++) {
    rc += dot(A_ptr[k], B_ptr[k]);
  }
  outputData[m * ldc + n] = rc;
}
```

#### 阶段 2：`float4x4` 寄存器分块与 $A$ 复用（`mat4_gemm`）

令每个线程沿 $N$ 维同时负责 **4 个输出元素**（`float4 rc`），并采用 $8 \times 8$ Threadgroup（`MTLSizeMake(8, 8, 1)`）。内层循环每次读入 1 个 `A_ptr[k]`（`float4`）与 4 行 `B` 组成 `float4x4 b_mat`，执行 `rc += transpose(b_mat) * A_ptr[k]`，将 $A$ 的访存摊销到 4 个输出元素上，最后通过 `float4` 向量写回：

```metal
using namespace metal;

kernel void gemm(constant float *A [[buffer(0)]],
                 constant float *B [[buffer(1)]],
                 device float *outputData [[buffer(2)]],
                 constant uint3 &sizes [[buffer(3)]],
                 uint2 thread_index [[thread_position_in_grid]]) {
  const uint lda = sizes.y;
  const uint ldc = sizes.z;
  const uint m = thread_index.y;
  const uint n = thread_index.x; // 0..sizes.z/4-1
  constant auto *A_ptr = reinterpret_cast<constant float4 *>(A + m * lda);
  constant auto *B_ptr = reinterpret_cast<constant float4 *>(B + n * 4 * lda);

  float4 rc = 0.0;
  for (uint k = 0; k < sizes.y / 4; k++) {
    float4x4 b_mat;
    for (int j = 0; j < 4; ++j) {
      b_mat[j] = B_ptr[k + j * lda / 4];
    }
    rc += transpose(b_mat) * A_ptr[k];
  }
  reinterpret_cast<device float4*>(outputData + m * ldc)[n] = rc;
}
```

#### 阶段 3：SIMD-group 协同访存与 `i0` 算子实战

对于带宽受限的 GEMV/瘦 GEMM，进一步优化的关键在于**调度同一 Threadgroup / SIMD-group 内的线程协同连续访存**（参考 MLX 的 `mlx/backend/metal/kernels/gemv.metal`，令 32 个线程沿归约维 $K$ 交错合并读取，再用 `simd_sum` 完成低延迟规约）。讲座末尾还以 PyTorch 2.4 缺失的特殊函数 `torch.special.i0`（零阶修正贝塞尔函数，对应 PR #137849）为例，演示了从零编写自定义 Metal 核函数的完整工作流。

---

## Lecture 33：BitBLAS 与 Ladder —— 低精度混合计算与硬件对齐布局传播

**主讲人**：Lei Wang（Microsoft Research Asia，2024 年 10 月 26 日）<d-footnote>上游资料：`upstream/lecture_033/GPUMODE_TALK_20241026.pdf`，论文：Ladder（OSDI '24），代码库：[microsoft/BitBLAS](https://github.com/microsoft/BitBLAS)。</d-footnote>

### 33.1 混合精度计算的三大挑战与两大核心洞察

大语言模型参数规模急剧膨胀（LLaMA-7B FP16 约 13–14 GB，LLaMA-65B 达 122 GB，LLaMA-3-400B 更高），推动权重与激活向极低比特演进：FP32 → FP16 → FP8 → INT4（AutoGPTQ、SmoothQuant）→ BitDistiller → **BitNet-1.58bit / OneBit（INT1/INT2）**。这在系统层引发了三大挑战：

1. **软件不支持新型数值格式**：如 NF4、AF4、MXFP 等非标准浮点/定点格式不断涌现；
2. **硬件缺乏混合精度原生计算指令**：绝大多数 GPU 没有原生 `FP16 × INT4` 或 `INT8 × INT1` 矩阵计算单元；
3. **精度组合爆炸与极致优化困难**：$(A_{\text{dtype}}, W_{\text{dtype}}, \text{accum}, \text{group\_size})$ 的组合呈指数级增长，手工维护厂商算子库不可持续。

BitBLAS / Ladder 的设计根植于两条基本洞察：
- **洞察 1（内存系统兼容性）**：硬件存储系统对数据类型无感知，仅以固定位宽的位块（Opaque fixed-width data block，如 8-bit 存 `2 × INT4` 或 `1 × INT8`）形式存储并允许任意重解释（Reinterpret）。
- **洞察 2（无损向上兼容计算类型）**：几乎所有定制低比特格式均可无损转换（反量化）为硬件计算单元原生支持的更宽数据类型（如 FP16、INT8、FP32），从而实现**存储数据类型与计算数据类型的解耦**。

### 33.2 为何传统机器学习编译器仅达 cuBLAS 的 60%–80%

现有 ML 编译器（如 TVM TensorIR、AMOS）虽能将计算与调度分离并完成基础分块（Tiling），在 RTX 3090 Tensor Core 上却往往只能达到 cuBLAS 的 60%–80%。核心症结在于**多层级内存布局的协同约束**：

- **Global Memory（GMEM）**：要求宽位宽合并访存（Coalesced Access）；
- **Shared Memory（SMEM）**：要求通过 Swizzling 彻底消除 Bank Conflict；
- **Register File（REG）**：要求每条线程持有的元素精确对齐 Tensor Core 指令的 Fragment 布局。

手工推导 8-bit/4-bit Tensor Core 的 Swizzle 规则极其困难（如 Swizzle Inventor、Graphene），编译器抽象必须显式感知并操纵张量的数据布局。

### 33.3 Ladder / BitBLAS 核心技术架构

#### 1. 张量中心抽象：`tTile` 与 `tTile-Graph`

Ladder（OSDI '24）提出 `tTile` 抽象与四类 `tTile` 调度原语，并进一步扩展为跨算子融合的 **`tTile-Graph`**（承接 OSDI Welder 的 Tile-Graph 思想）：
- 计算密集型算子与访存密集型算子之间通过**寄存器**直接融合；
- 计算密集型算子与计算密集型算子之间通过**共享内存**衔接；
- 将静态权重的布局重排在编译期做**常量折叠（Constant Folding）**，并在动态算子间执行**布局前向传播（Forward Layout Propagation）**，消除运行期额外的重排开销。

#### 2. 自动张量化（Auto-Tensorization）

通过**基于迭代器的自动表达式规范化（Iterator-based Auto Expr Normalization）**，将自定义算子（如 Conv2D、Stencil、低比特 GEMM）规约到标准矩阵乘内积形态，再通过**位宽最近指令匹配（Bit-Nearest Instruction Matching）**按吞吐优先级自动匹配目标硬件指令。下表为讲座中给出的 RTX 3090 指令吞吐映射表：

| 设备 | 指令 | 数据类型 | 峰值吞吐 | 计算表达式 |
| :--- | :--- | :--- | :--- | :--- |
| RTX 3090 | `DFMA` | FLOAT64 | 8.9 TFLOPS | `D[0] = A[0] * B[0] + C[0]` |
| RTX 3090 | `FMA` | FLOAT32 | 35.6 TFLOPS | `D[0] = A[0] * B[0] + C[0]` |
| RTX 3090 | `IMAD` | INT32 | 17.8 TOPS | `D[0] = A[0] * B[0] + C[0]` |
| RTX 3090 | `HFMA2` | FLOAT16 | 35.6 TFLOPS | `D[0:2] = A[0:2] * B[0:2] + C[0:2]` |
| RTX 3090 | `DP4A` | INT8 | 71.2 TOPS | `D[0] = dot(A[0:4], B[0:4]) + C[0]` |
| RTX 3090 | `HMMA.m16n8k16.f16` | FLOAT16 | 142 TFLOPS | `D[0:16, 0:16] = dot(A, B) + C` |
| RTX 3090 | `IMMA.m16n8k32.s8` | INT8 | 284 TOPS | `D[0:16, 0:16] = dot(A, B) + C` |

#### 3. 硬件对齐布局推导与传播（Hardware-Aligned Layout Propagation）

暴力搜索所有可能的张量布局空间高达 $O(N!)$，完全不可行。BitBLAS 引入硬件抽象 `tDevice`，显式声明各存储层级偏好访存模式与 Warp 级指令布局，从最内层计算指令出发进行**自底向上（Bottom-Up）确定性推导**：

| 深度（Depth） | 阶段类型 | 选定硬件指令（以 NVIDIA Ampere FP16 为例） |
| :--- | :--- | :--- |
| Depth 0 | Compute | `2x mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` |
| Depth 1 | Shared Load | `ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16` |
| Depth 2 | Shared Store | `st.shared.v4.u32` |
| Depth 3 | Global Load | `ld.global.v4.u32` |

推导出的最优布局还必须跨越反量化、Im2Col、转置、缩放等外围算子向前传播。BitBLAS 总结了**三种布局传播模式**并引入冲突消解机制：

1. **Case 1：线性变换（Linear Transformation，如 Transpose）**：直接置换坐标映射函数中的索引变量：
   - 原映射：`lambda i, j: (i // 8 * 8 + j // 8 * 4 + i % 8 // 2, i % 2 * 8 + j % 8)`
   - 转置传播：`lambda i, j: (j // 8 * 8 + i // 8 * 4 + j % 8 // 2, j % 2 * 8 + i % 8)`
2. **Case 2：压缩变换（Compressed Transformation，如 INT4 → FP16 反量化）**：沿紧缩维度缩放打包因子，将解包后的 MMA 期望布局反向映射回压缩权重存储布局。
3. **Case 3：非单射变换（Non-Injective Transformation，如 Group-wise Scaling）**：多个权重共享同一缩放因子，映射不可逆、无法直接传播。BitBLAS 通过**布局自动微分（Layout Auto-Differentiation）**引入逆映射 $f^{-1}$（$B[j, k] = B(f(j, k))$）并结合**公共子表达式消除（CSE）**消解多分支布局冲突，带来约 **10% 额外性能提升**，达到与 TensorRT 持平的水准。

#### 4. 面向延迟的搜索、向量化反量化与动态 Kernel Database

- **延迟导向搜索策略（Latency-Oriented Search Policy）**：在片上存储充足时，显式权衡不同存储层级（GMEM vs SMEM vs REG）执行类型转换的存储占用与指令延迟，选出端到端延迟最低的配置。
- **基于块级权重交织的向量化反量化（Chunk-Level Weight Interleave）**：传统反量化将 `32-bit = 8 × INT4` 逐个拆为 `8 × INT32/INT8` 再转为 `8 × FP16`，消耗大量逻辑与类型转换指令，在 A100 等 CUDA Core 相对较弱的设备上反量化指令本身会成为瓶颈。BitBLAS 将权重按 Chunk 级预交织重排，利用位运算掩码与半精度向量加减直接批量解码，无缝扩展至 1/2/4-bit 及 `FP8 -> FP16`。
- **动态形状调优与 Kernel Database**：LLM 推理中通常仅 $M$ 维（Batch/Seq 长度）动态变化，而 $N, K$ 静态固定。BitBLAS 维护按形状索引的 Kernel Database，在 Decode 阶段（小 $M$，访存受限）自动派发细粒度分块（如 `Kernel_16x64x32`），在 Prefill 阶段（大 $M$，计算受限）派发大分块（如 `Kernel_256x256x32`）。

```python
# BitBLAS 运行时核函数调用示例（已集成至 vLLM、AutoGPTQ、EfficientQAT、HQQ）
matmul_config = bitblas.MatmulConfig(
    A_dtype="float16",
    W_dtype="int4",
    accum_dtype="float16",
    out_dtype="float16",
)
matmul = bitblas.Matmul(matmul_config)
```

### 33.4 基准表现与向 TileLang 的演进

在 NVIDIA A100 80GB 端到端测试中，Ladder/BitBLAS 取得了显著加速：
- **WFP16AFP16**：相较 Welder / TensorRT 平均加速 **~1.1×**；
- **WINT4AFP16（GPTQ）**：相较 vLLM-WINT4AFP16 平均加速 **~2.3×**；
- **WINT1AINT8（BitNet，BLOOM-176B BS1 SEQ1）**：相较 Ladder-WFP16AFP16 最高加速 **8.8×**。

主讲人也在末尾坦诚总结了社区反馈的三大局限：（1）即便有 Kernel Database，首次编译耗时仍较长；（2）基于调度原语（Schedule-based）的实现门槛高，难以扩展；（3）调度式 IR 难以优雅表达 Stream-K、FlashAttention 等复杂控制流算子——而 Triton 又难以描述精细的低比特位级反量化。这直接催生了团队后续推出的 **TileLang**。

---

## Lecture 74：现代位置编码与硬件高效核函数 —— RoPE、YaRN 与 PaTH / PaTH-FoX

**主讲人**：Songlin Yang（MIT CSAIL）<d-footnote>上游资料：`upstream/lecture_074/path_talk.pdf`，核心论文：Yang et al. (2025), *PaTH Attention: Position Encoding via Accumulating Householder Transformations* (arXiv:2505.16381)。</d-footnote>

### 74.1 RoPE 数学原理与长度外推演进（PI → NTK → YaRN）

无因果掩码与位置信息的自注意力将输入视为无序集合。早期 Transformer 将正弦绝对位置编码加至词嵌入；**旋转位置编码（RoPE, Su et al. 2023）**则将 $d$ 维通道拆分为 $d/2$ 对二维平面，第 $m$ 对通道配备几何频率 $\theta_m = 10000^{-2m/d}$，构成块对角正交旋转矩阵 $R(\Theta) = \text{diag}(R(\theta_0), \dots, R(\theta_{d/2-1}))$，其中：

$$
R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}, \quad R(\Theta)^m = R(m\Theta), \quad R(\Theta)^{-1} = R(\Theta)^\top = R(-\Theta)
$$

对 Query 和 Key 分别施加 $q_i^{\text{RoPE}} = R_i q_i$ 与 $k_j^{\text{RoPE}} = R_j k_j$ 后，内积天然满足**相对位置不变性**：

$$
A_{ij} \propto (q_i^{\text{RoPE}})^\top k_j^{\text{RoPE}} = q_i^\top R_i^\top R_j k_j = q_i^\top R_{i-j} k_j
$$

其中高频通道（$\theta_m$ 大、旋转快）负责编码局部位置模式（如寻找第 $k$ 个相邻词），低频通道（$\theta_m$ 小、旋转慢）则对点积扰动小，主要承载语义匹配。

然而当测试长度 $L'$ 超过训练长度 $L$（缩放比 $s = L'/L$）时，RoPE 困惑度（PPL）会急剧恶化，催生了四代长度外推技术：

1. **位置插值（PI, Chen et al. 2023）**：直接将所有位置线性压缩为 $i / s$。缺点是高频通道被过度压缩，损害近距离局部语法与 n-gram 精度。
2. **NTK-aware 插值**：依据神经正切核（NTK）理论，保持高频（$m \approx 0$）不变以外推、仅对低频（$m \approx d/2$）按 $L/L'$ 线性插值，并用指数函数 $\alpha(m) = s^{2m/(d-2)}$ 平滑过渡。
3. **NTK-by-parts**：定义通道波长与训练长度之比 $r(d) = L / \lambda_d$（避免低频通道旋转角进入训练未见的 OOD 区间），构造分段斜坡函数 $\gamma(r) \in [0, 1]$（$r < \alpha$ 取 0，$r > \beta$ 取 1，中间线性过渡），得到混合频率：
   $$
   h(\theta_d) = \bigl(1 - \gamma(r(d))\bigr)\frac{\theta_d}{s} + \gamma(r(d))\,\theta_d
   $$
4. **YaRN（Peng et al. 2023）**：在 NTK-by-parts 基础上引入注意力温度缩放 $1/t = 0.1\ln(s) + 1$，计算 $A = \text{softmax}(QK^\top / (t\sqrt{d}))$ 以维持长上下文下的注意力熵不变。

### 74.2 RoPE 的本质表达力瓶颈：$TC^0$ 与 $NC^1$

除长度外推外，RoPE Transformer 存在深刻的**电路复杂度表达力上限**：

- **$TC^0$ 复杂度类**：常数深度、多项式规模、含无界扇入门与阈值门（Threshold Gate）的电路，可完成加法、计数、前缀和等操作。Chen et al. (2024) 证明 **RoPE Transformer 严格受限于 $TC^0$**。
- **$NC^1$ 复杂度类**：$O(\log n)$ 对数深度、有界扇入的电路，刻画并行分治与布尔公式求值。其最小完全问题是 **5 元置换群 $S_5$ 复合（5-element Permutations）**：给定一系列交换操作 $s_1, \dots, s_m$，计算最终排列。
- **RoPE 失败的根源**：状态追踪（如代码变量追踪、实体状态更新与 $S_5$ 交换）本质上是**数据相关且非交换（Non-Commutative）**的——$\text{swap}(A, B) \to \text{swap}(B, C)$ 与反向顺序结果截然不同；而 RoPE 的旋转矩阵既**不依赖 Token 内容**，又因块对角旋转角可加（$\theta_m + \theta_n = \theta_n + \theta_m$）而是**完全可交换**的。

### 74.3 PaTH Attention：基于广义 Householder 反射累积的状态追踪

为了突破 $TC^0$ 并达到 $NC^1$-完全，**PaTH（Position Encoding via Accumulating Householder Transformations）** 将二维旋转替换为高维**广义 Householder 变换**。几何上，沿 $v = e_j - e_i$ 的标准 Householder 反射 $H = I - 2\frac{vv^\top}{v^\top v}$ 恰好交换基向量 $e_i \leftrightarrow e_j$，连续乘积即可复合任意置换！

对每个时间步 $t$，令单位向量 $\hat{w}_t = w_t / \|w_t\|_2$（由当前 Token 数据动态生成），系数 $\beta_t \in (0, 2)$，定义广义 Householder 矩阵：

$$
H_t = I - \beta_t \hat{w}_t \hat{w}_t^\top
$$

其中 $\beta_t = 0$ 为恒等变换，$\beta_t = 1$ 为沿 $\hat{w}_t$ 的正交投影，$\beta_t = 2$ 为镜面反射。将 RoPE 与 PaTH 并列对比：

$$
A_{ij}^{\text{RoPE}} \propto \exp\!\left(k_j^\top \left[\prod_{m=j+1}^{i} R(\Theta)\right] q_i\right)
\qquad\text{vs.}\qquad
A_{ij}^{\text{PaTH}} \propto \exp\!\left(k_j^\top \left[\prod_{m=j+1}^{i} H_m\right] q_i\right)
$$

数据相关且非交换的 $H_m$ 累积使得 PaTH 在 $AC^0$ 归约下是 **$NC^1$-完全**的。

### 74.4 硬件高效 FlashAttention 风格分块算法与原地推理更新

直接按定义计算所有 $(i, j)$ 对的连乘 $\prod_{s=j+1}^{i} H_s$ 具有不可接受的时间与空间复杂度。PaTH 借鉴数值线性代数中的**紧致 WY 表示（Compact WY Representation）**，将区间连乘拆解为块内 Key 变换、块间转移矩阵与块内 Query 变换三部分：

$$
\text{score}(i, j) \propto k_j^\top \left(\prod_{s=j+1}^{\text{end}(B_j)} H_s\right) \cdot \left(\prod_{m=\text{block}(j)+1}^{\text{block}(i)-1} P_{[m]}\right) \cdot \left(\prod_{s=\text{start}(B_i)}^{i} H_s\right) q_i
$$

记块内三角逆矩阵 $T_{[j]}^{-1} = \bigl(I + \text{strictLower}(W_{[j]} W_{[j]}^\top)\bigr)^{-1}$（系数 $\beta_t$ 吸收于行向量缩放中），三项变换全部转化为 Tensor Core 友好的矩阵乘（GEMM）：

- **Key 侧块内变换**：$\overrightarrow{K}_{[j]} = K_{[j]} - \bigl(T_{[j]}^{-1}\,\text{strictLower}(K_{[j]} W_{[j]}^\top)\bigr)^\top W_{[j]}$
- **块间转移矩阵**：$P_{[m]} = I - W_{[m]}^\top T_{[m]}^{-1} W_{[m]}$
- **Query 侧块内变换**：$\overleftarrow{Q}_{[i]} = Q_{[i]} - \text{lower}(Q_{[i]} W_{[i]}^\top)\, T_{[i]}^{-1} W_{[i]}$

这一分解可直接嵌入 FlashAttention 风格的片上分块（Tiling）主循环中，在训练/Prefill 期充分释放 Tensor Core 算力。而在自回归 **Decode 推理期**，PaTH 无需缓存或重算历史 Householder 乘积，只需在每步 $t$ 对 KV Cache 中的历史 Key 执行一次**原地更新（In-Place Key Update）**：

$$
k_i^{(t)} \leftarrow (I - \beta_t w_t w_t^\top)\, k_i^{(t-1)}, \quad \forall i < t \quad (\text{初始 } k_i^{(i)} = k_i)
$$

更新后即退化为标准 Softmax 注意力，天然兼容 FlashDecoding 与 PagedAttention。

### 74.5 PaTH-FoX 融合与关键实验结果

将 PaTH 与引入数据相关遗忘门 $f_s$ 的 **Forgetting Transformer（FoX）** 结合，得到 **PaTH-FoX**：

$$
A_{ij} \propto \left(\prod_{s=j+1}^{i} f_s\right) \exp\!\left(k_j^\top \left(\prod_{s=j+1}^{i} H_s\right) q_i\right)
$$

从 RNN 视角看，四类注意力与状态空间/线性 RNN 形成精确对偶：

| 注意力变体 | 对应 RNN 家族 | 核心能力 |
| :--- | :--- | :--- |
| **NoPE** | Linear Attention + Softmax | 基础检索 |
| **FoX** | Mamba2 + Softmax | 遗忘门衰减过期记忆，提升外推 |
| **PaTH** | DeltaNet + Softmax | Householder 状态追踪（$NC^1$-完全） |
| **PaTH-FoX** | Gated DeltaNet + Softmax | 精确检索 + 状态追踪 + 长上下文遗忘外推 |

关键实验数据验证了理论优势：
- **诊断任务（FFLM 触发器语言建模，1 层 2 头 64 维）**：OOD-Sparse 错误率上，RoPE 为 **40.3%**、FoX 为 **36.3%**，而 **PaTH 仅为 0.0001%**（ID 为 0%）；在 Multiquery Swap-5 与 $A_5$ 群词问题上 PaTH 以常数层数接近 100% 求解，RoPE 与 FoX 均失败。
- **低成本 RoPE → PaTH 蒸馏（Qwen2.5-7B-Instruct，Stage 1 100M Token L2 对齐 + Stage 2 3B Token KL 蒸馏）**：几乎无损保留 MMLU（74.21 → 73.28），并在推理与数学/代码基准上实现反超（GPQA_Diamond 33.33 → **34.34**，TheoremQA 18.12 → **21.88**，GSM-8K 80.29 → **80.67**，MBPP 74.71 → **75.10**）。
- **760M 从零预训练（50B FineWeb-Edu，训练长度 4096）与长上下文基准**：

| 模型 | Wiki PPL ↓ | LAMBADA PPL ↓ | Zero-Shot 均分 ↑ | RULER 16K ↑ | PhoneBook 8K ↑ | LongBench-E 16K ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **RoPE** | 19.01 | 19.77 | 52.7 | 0.0 | 0.0 | 2.0 |
| **FoX** | 18.33 | 18.28 | 53.1 | 4.9 | 17.7 | 11.7 |
| **PaTH** | 18.03 | 16.79 | **54.2** | 18.7 | 0.0 | 14.4 |
| **PaTH-FoX** | **17.35** | **16.23** | **54.2** | **22.6** | **66.6** | **16.1** |

在 PG-19、CodeParrot 与 NarrativeQA 外推至 64K 长度的评测中，PaTH-FoX 全程维持最低困惑度，尤其在强依赖状态追踪的代码领域优势显著。

---

## Lecture 75：硬件优先的 GPU 编程基础与 ThunderKittens

本讲包含两份互补的重量级幻灯片：William Brandon 自底向上的硬件编程模型与 Simran Arora 对 Stanford HazyResearch **ThunderKittens** 框架及硬件友好型模型架构的深度剖析。<d-footnote>上游资料：`upstream/lecture_075/GPU Programming Fundamentals.pdf`（William Brandon，MIT 6.S894 / Anthropic，2025 年 8 月）与 `upstream/lecture_075/ThunderKittens.pdf`（Simran Arora，ScaleML 2025，ICLR 2025 Spotlight）。</d-footnote>

### 75.1 Part A：硬件优先的 GPU 编程基础（William Brandon）

CUDA 的软件抽象（`my_kernel<<<blocks, threads_per_block>>>`）虽然简洁，却隐藏了导致性能剧烈波动的硬件真相。讲座用两个经典的 H100（132 个 SM）反直觉谜题切入：

- **谜题 1**：`my_kernel<<<128, 1024>>>(...)` 与 `my_kernel<<<128, 256>>>(...)` 相比，线程总数相差 4 倍，运行速度却**往往几乎一致**。
- **谜题 2**：`my_kernel<<<128, 1024>>>(...)` 与 `my_kernel<<<133, 1024>>>(...)` 相比，总工作量仅增加不到 4%，运行时间却**可能暴跌至约 2 倍慢**。

从物理硅片结构自底向上推导即可彻底解开这两个谜题：

1. **GPU 物理层级**：一块 GPU 由数量级约为 $\sim 100$ 个的**流式多处理器（SM）**组成（H100 为 132 个 SM）。每个 SM 内部包含 **4 个 Warp Scheduler**（又称 Quadrant / Partition）以及一块供它们高速通信的**片上共享暂存器（Shared Scratchpad Memory / SMEM）**——这正是硬件将调度器打包为 SM 而非彼此孤立的根本原因。
2. **Warp Scheduler 即专精 SIMD 的 CPU 核**：每个 Warp Scheduler 维护程序计数器（PC）与寄存器状态，顺序发射指令流至算术与访存单元。H100 全卡仅有 $132 \times 4 = 528$ 个 Warp Scheduler，之所以能支撑数十万个 CUDA 线程，依赖三大机制：
   - **隐式 SIMD（SIMT）**：与 CPU 显式声明 `fp32x16` 向量指令不同，GPU 程序员编写标量代码 `float z = x + y`，Warp Scheduler 单条指令隐式并行服务连续 **32 个线程**（分支发散在一阶近似下通过掩码 Masking 处理）。
   - **硬件时分复用（Time-Multiplexing）与指令级并行（ILP）**：当某条 Warp 等待长延迟指令或访存时，调度器零开销切换发射另一条就绪 Warp 的指令；若单条 Warp 内存在独立指令流，亦可单 Warp 重叠流水线。
   - **过多 Block 串行分波执行（Wave Serialization）**：当 Block 数超过可并发驻留的 SM 槽位时，超出部分必须排队进入下一波次。
3. **谜题解答**：
   - **保底饱和线程数**：1 个 SM 至少需要 $4 \times 32 = 128$ 个线程（H100 全卡至少 $132 \times 128 = 16,896$ 个线程）即可让所有 Warp Scheduler 每周期都有指令可发。谜题 1 中 256 与 1024 线程/Block 均已超过 128 线程门槛，因此吞吐可相近（更多线程仅用于隐藏更高延迟）。
   - **波次量化（Wave Quantization）**：谜题 2 中 128 个 Block 在 132 个 SM 上仅需 **1 个波次**即可全部并行跑完；而 133 个 Block 溢出 1 个 Block，迫使某 1 个 SM 串行执行第 2 个 Block，其余 131 个 SM 空转等待，总耗时近乎翻倍！（类似地，396 个 Block 恰好在 132 个 SM 上均匀跑满 3 波。）

### 75.2 Part B：ThunderKittens —— 面向现代 Tensor Core 的极简 Tile DSL（Simran Arora）

#### 1. 硬件黄金法则：一切算力皆在 Tensor Core

AI 算力成本高昂，且硬件代际演进极易导致软件性能塌方——例如广泛使用的 FlashAttention 核函数从 A100 迁移到 H100 时，**TFLOPS 暴跌 47%**，社区耗费整整 **2 年**才在 Hopper 上重新逼近峰值性能。

根源在于现代 AI GPU 内部不同执行单元的算力悬殊。以 **NVIDIA H100** 为例：
- **特殊函数单元（SFU，如 `exp`）**：**7.5 TFLOPS**
- **FP32 FMA（CUDA Cores）**：**60 TFLOPS**
- **BF16 Tensor Cores**：**989 TFLOPS**（高达 CUDA Core 的 **16×**、SFU 的 **132×**！）

> **硬件感知 AI 的黄金法则**：当 Tensor Core 满转时 GPU 处于 100% 算力，一旦 Tensor Core 停顿 GPU 几乎处于 0% 算力。核函数优化的核心矛盾就是通过**分块（Tiling）与算子融合（Fusion）**将非 Tensor Core 算子（`cumsum`、`exp`、逐元素运算）与访存延迟彻底隐藏在矩阵乘之后。

#### 2. 为什么需要 ThunderKittens（TK）

现有编程抽象面临两难：PyTorch / `torch.compile` / Triton 简洁易用，却难以控制细粒度异步流水线与非标准硬件指令；Raw CUDA/HIP 与 CUTLASS/CK 性能拉满，但代码体积与心智负担庞大（**CUTLASS 22 MB、Triton 12.6 MB，而 ThunderKittens 仅不到 1 MB**）。TK 将抽象精准锚定在 AI 负载高频复用的极少数高性能模式上，提供三层透明抽象：

1. **数据抽象 —— $16 \times 16$ Tile 原语（`rt` 寄存器 Tile 与 `st` 共享内存 Tile）**：
   - $16 \times 16$ 精确契合现代 NVIDIA（MMA/WGMMA）与 AMD（MFMA `16x16x16`）Tensor Core 的原生硬件粒度。
   - **三层内存布局原则**：
     - **Global Memory**：大粒度对齐合并加载（如 16-byte / Hopper TMA）；
     - **Shared Memory**：自动托管 Swizzled 布局以最小化 Bank Conflict（讲座特别指出在 AMD MI355X 上开发 `32x32x64` FP6 GEMM 时的挑战：全局加载希望 16 字节/4-bank 粒度，LDS 有 64 个 Bank，而每线程的 FP6 矩阵指令需持有 6 个寄存器/6 个 Bank 的数据，三层粒度耦合极为棘手）；
     - **Register Memory（急切寄存器布局, Eager Register Layouts）**：线程在载入数据之初即直接按 Tensor Core 期望的 Fragment 归属关系存放，避免计算前再做昂贵的寄存器重排。
2. **操作抽象 —— 类 NumPy/PyTorch 的无副作用 Tile ISA**：
   - 所有 TK 操作均遵循 `func(dest, src1, src2)` 形式，无隐藏副作用，本质上是 PTX / CDNA ISA 的薄封装（如 `load`、`store`、`tma`、`mma_AB`、`mma_ABt`、`row_max`、`row_sum`、`exp`、`add`、`mul`）。
   - 通过极简模板归约/映射模式实现可扩展性；当某操作或新硬件尚未内置时，开发者可直接内联原生 CUDA/HIP 代码实现**优雅降级（Fail Gracefully）**。
3. **Block / Grid 调度模板 —— LCSF 与 MegaKernels**：
   - 现代 Hopper/Blackwell 核函数高度复用**软件流水线（Software Pipelining）**与**生产者-消费者 Warp 专业化（Producer-Consumer Warp Specialization）**模式。TK 将其模板化为 **Load-Compute-Store-Finish（LCSF）** 调度框架，开发者只需填充少量回调即可在约 100 行可读 C++ 内写出接近峰值性能的 FlashAttention、Linear Attention（Based）与 Mamba 核函数。
   - 在 Grid 与多卡层面，基于 TK 构建的持久化 **MegaKernels** 消除了大模型逐层逐算子的 Kernel Launch/Teardown 开销，并面向超大规模互连演进（NVIDIA GB200 NVL72 机柜内单向 **900 GB/s**、机柜间 **100 GB/s**；AMD XGMI 点对点网格 **64 GB/s**、节点间 **50 GB/s**）。
   - 生态影响：TK 获 ICLR 2025 Spotlight、一年内收获 2.6K+ Stars，在 Cursor、Together AI、Jump Trading 等投入生产，并推动了 TileLang、Triton Linear Layouts、CUTLASS 4.0 Pythonic CuTe DSL、ThunderMittens（Apple）及 ThunderKittens-HIP（AMD）等新一代极简 DSL 浪潮。

#### 3. 硬件偏好怎样的模型架构？（Based vs. Mamba）

讲座最后提出了一个极具穿透力的洞见：**理论复杂度最优 $\neq$ 硬件墙钟时间最优**。许多次二次方替代架构（如依赖无矩阵乘 Parallel Scan 或非结构化访存的 SSM/RNN）无法喂饱 Tensor Core。

在线性注意力 $y_i = \phi(Q_i^\top)\sum_{j=1}^i \phi(K_j) V_j$ 中，利用矩阵结合律先乘 $K, V$ 可将复杂度从标准注意力的 $O(Nd)$ 显存 / $O(N^2 d)$ 计算降至 $O(df)$ 显存 / $O(Ndf)$ 计算。HazyResearch 提出的 **Based** 架构（泰勒特征映射 + 局部滑动窗口）虽然**显存占用高达 Mamba 的 8 倍**，但在 Hopper GPU 上却实现了 **5 倍于 Mamba 的硬件利用率**，因为其分块形式几乎全部映射为密集的 Tensor Core 矩阵乘！这一软硬件协同思路随后深刻影响了 Mamba-2、RWKV-v6、MiniMax、Nemotron-H、Hunyuan-T1 与 Liger Attention。

---

## Lecture 79：Mirage —— 多层级张量程序超优化器

**主讲人**：Mengdi Wu 等（CMU / Mirage 团队，OSDI 2025，2025 年 9 月 13 日）<d-footnote>上游资料：`upstream/lecture_079/Mirage-2025-09-13.pdf`，论文：Wu et al. (OSDI 2025), *Mirage: A Multi-Level Superoptimizer for Tensor Programs*，代码库：[mirage-project/mirage](https://github.com/mirage-project/mirage)。</d-footnote>

### 79.1 动机：跨越三层 GPU 存储的规则重写困境

GPU 存储层级呈现出数量级陡增的带宽阶梯：**Device Memory（~1 TB/s，~10 GB）→ Shared Memory（~10 TB/s，~10 MB）→ Register File（~100 TB/s，~10 MB）**。PyTorch 默认按单个算子启动独立核函数，错失了算子融合、代数变换与片上局部内存复用；而手工编写极致融合核函数（如 FlashAttention + RMSNorm）往往需要约 **7,000 行 CUDA C++** 或 **700 行 Triton Python**。

既往编译器将优化割裂在不同孤岛：TASO/PET 聚焦图级代数变换，TVM/Ansor 聚焦单算子调度变换。传统**基于变换规则（Transformation-based）**的方法（定义 $\mathcal{T}: G_{\text{pattern}} \mapsto G_{\text{opt}}$）在单一层级内行之有效，但一旦跨越 Kernel、Thread Block 与 Thread 多个层级，最优融合变换往往是高度稠密且不规则的，不存在有限通用的重写规则集。

### 79.2 $\mu$Graph：与 GPU 物理层级一一对应的三层图表示

Mirage 提出 **$\mu$Graph（Multi-Level Graph Representation）**，在同一形式化框架下联合表示计算与硬件层级映射：

1. **Kernel Graph（GPU / Device Memory 级）**：节点为预定义核函数、自定义 `GraphDef` 核函数或 Hopper 架构的 **GPC（Thread Block Cluster）级集合通信算子**（`AllReduce`、`Broadcast`、`AllGather`），边代表位于 HBM 的张量。
2. **Thread Block Graph（SM / Shared Memory 级）**：定义单个 `GraphDef` 核函数在一个 Thread Block 内的执行图，包含 SM 级算子（`Matmul`、`Mul`、`Sum`）、`Input Iterator`（描述 Block 网格如何切分并循环读取全局张量，如 `fmap`）、`Output Accum` 及嵌套的线程级 `GraphDef`，边代表驻留于 Shared Memory 的张量。
3. **Thread Graph（Warp/Thread / Register File 级）**：定义线程级微算子（`Add`、`Mul`、`Div`、`Exp`、`Sum`），边代表驻留于寄存器文件中的数据。

### 79.3 三阶段超优化流水线

Mirage 将前端探索、正确性证明与后端代码优化解耦为三大模块：

#### 1. $\mu$Graph Generator 与抽象表达式剪枝（Abstract Expression-Guided Pruning）

Generator 在有界算子规模内，组合 GPU 级、SM 级与 Thread 级原语进行**穷举搜索（Exhaustive Search）**，避免受限于人工预设规则。为解决搜索空间组合爆炸，Mirage 提出**抽象表达式（Abstract Expression）**：

- **核心思想**：剥离繁琐的张量下标细节，仅保留代数结构语义。例如矩阵乘 $C = A \times B$（$c_{ij} = \sum_{k=1}^{64} a_{ik} b_{kj}$）被抽象为 $\sum^{64} ab$。
- **最优无冗余假设**：最优 $\mu$Graph 中不包含多余计算，因此任何合法中间张量的抽象表达式都必须在代数等价意义下，是目标输出抽象表达式的**子表达式（Subexpression）**。
- **一阶逻辑与自动定理证明器剪枝**：Mirage 建立了一组一阶逻辑**等价公理**与**子表达式公理**。以 `RMSNorm + MatMul` 为例，目标抽象表达式为：
  $$
  E_{\text{std}} = \sum \frac{x s}{\sqrt{\sum x^2}}\, w
  $$
  搜索中遇到候选子图 $E_1 = \sum x w$ 时，定理证明器判定 $\text{subexpr}(E_1, E_{\text{std}})$ 成立，**继续展开**；而遇到 $E_2 = (\sum x w) s$ 时，因 $s$ 无法提出求和外，判定 $\text{subexpr}(E_2, E_{\text{std}})$ 不成立，**立即剪枝**。
- **可扩展性飞跃**：对于需要 11 个算子的典型 Thread Block Graph，无抽象表达式剪枝时搜索耗时高达 **332.2 分钟**；引入抽象表达式剪枝后骤降至 **~2.8–3.1 分钟**（提速超 **100 倍**），12 算子规模搜索亦可稳定在 3.1 分钟内完成。

#### 2. 概率等价验证器（Probabilistic Equivalence Verifier）

对于 Generator 产出的候选 $\mu$Graph $G_1$，Mirage 将其与参考程序 $G_2$ 置于**有限域（Finite Field）**上进行随机指纹输入测试（彻底规避浮点舍入误差与非结合律干扰），并由 **Schwartz-Zippel 引理**提供严格理论保证：

- **定理 1（完备性 / 零假阴性）**：若 $G_1$ 与 $G_2$ 数学等价，则在任意随机输入下必有 $O_1 = O_2$。
- **定理 2（可靠性 / 极低假阳性）**：若 $G_1$ 与 $G_2$ 不等价，则单次随机测试发现 $O_1 \neq O_2$ 的概率 $p$ 存在严格下界（与中间张量规模 $T$ 及有限域阶数相关）；通过多轮独立随机测试，错误放行不等价核函数的概率呈指数级趋近于零。

#### 3. $\mu$Graph Optimizer（职责分离）

为进一步压缩 Generator 搜索空间，Generator **仅搜索会改变计算结构或输出映射的变换**（代数变换、核函数实例化、计算组织方式）；而**不改变数学正确性的底层优化**——包括**张量内存布局（Swizzling）、共享内存复用规划与算子发射调度**——全部推迟到已验证 $\mu$Graph 之后的 $\mu$Graph Optimizer 中独立最优求解，并最终生成高性能 CUDA 代码。

### 79.4 H100 基准测试与突破性自动发现

用户只需编写**数行 Python 代码**描述目标张量程序，Mirage 即可自动生成融合核函数。在 NVIDIA H100 上，相较当时最强基线（取 cuDNN/cuBLAS、FlashAttention、PyTorch、TensorRT、Triton、TVM 中最优者），Mirage 取得显著领先（端到端最高提速达 **3.3×**）：

| 测试负载（NVIDIA H100） | 相对最强现有方案加速比 |
| :--- | :---: |
| **nTrans** | **2.7×** |
| **QKNorm** | **2.3×** |
| **RMSNorm（+Linear）** | **2.2×** |
| **GQA（Grouped Query Attention）** | **1.6×**（启用 Hopper GPC 级 AllReduce 可达 **2.2×**） |
| **LoRA** | **1.4×** |

更具里程碑意义的是 Mirage 展现出的**硬件定制化算法自发发现能力**：
- **在 A100 上**：输入标准 `MatMul + Softmax + MatMul` 注意力计算图后，Mirage 自动发现了一种双核函数 $\mu$Graph（第一个 Kernel 将分块局部注意力分子与指数分母并行写出，第二个 Kernel 汇总归一化），其计算结构与人工精心设计的顶会系统 **FlashDecoding++（MLSys '24）** 高度吻合。
- **在 H100 上**：当搜索原语库加入 Hopper 架构新增的 **GPC（Thread Block Cluster）级集合通信原语（`AllReduce`、`Broadcast`、`AllGather`）** 后，Mirage 自动发现了全新的**单 Kernel 注意力 $\mu$Graph**——跨 SM 的 Thread Block 直接经由分布式共享内存（DSMEM）执行 GPC 级 `AllReduce` 归约 Softmax 分子与分母并现场相除，彻底省去二次 Kernel 启动与 HBM 往返，性能超越当时所有手工优化注意力核函数 **2.2×**。
