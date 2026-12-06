本讲为 GPU MODE 第 31 讲 **《Beginner's Guide to Metal Kernels》**，由 PyTorch MPS 后端核心维护者 **Nikita Shulga**（GitHub: `malfet`，Discord: `__malfet__`）主讲。本页完整保留并系统化整理了原始 18 页讲义（`Beginner's guide to Metal kernels.pdf`）、仓库说明（`README.md`）以及全部 211 行可编译运行的 Objective-C++ / Metal 性能基准测试源码（`gemm_perf_studies.mm`），涵盖 GPGPU 演进简史、Metal 编程模型与术语体系、PyTorch ATen MPS 自定义核函数集成、Xcode 与命令行剖析/调试工具链、GemV/GEMM 核函数的逐级向量化与访存优化实测，以及 `torch.special.i0` 的现场实现挑战。

## 一、引言与 GPGPU 演进简史（Slide 1–4）

### 1.1 为什么要在 Apple Silicon 上编写 Metal 核函数（Slide 2）

主讲人以现场用于推流演示的 Mac 笔记本为例，指出了在 Apple 生态下掌握 Metal 核函数编程的现实动机：

- **巨大的 CPU/GPU 算力差距**：这台笔记本的 CPU 算力约为 **110 GFLOPs**，而片上集成 GPU 的峰值算力高达 **7 TFLOPs**（超过 CPU 约 $60\times$）。
- **CUDA 生态缺口**：由于 Apple GPU 不支持 CUDA，传统以 CUDA 为中心的机器学习框架原本无法调用这部分硬件算力。
- **PyTorch MPS 后端的引入与边界**：PyTorch 在 **1.12 版本** 首次发布 **MPS（Metal Performance Shaders）** 后端，向 PyTorch 用户开放更多 Apple Silicon 硬件能力。但 MPS 目前尚未覆盖开发者所需的全部算子；而由于 MPS 与底层 **Metal** 具备良好的互操作性，直接学习并编写自定义 Metal 核函数成为补齐算子缺口与榨干硬件性能的必经之路。
- **极低的跨平台迁移门槛**：所有 GPU 编程语言在核心抽象上高度相似——**只要会写 CUDA，就同样能够上手 Metal**。

### 1.2 GPGPU 发展脉络（Slide 3–4）

| 年份 | 里程碑 | 关键架构与编程模型特征 |
| :--- | :--- | :--- |
| **1992** | **OpenGL 1.0** 发布 | 仅支持固定功能管线（Fixed Pipelines / Static Pipelines），开发者无法自定义渲染或计算阶段代码。 |
| **2004** | **OpenGL 1.4 GLSLang ARB / OpenGL 2.0** | 首次引入**可编程着色器（Programmable Shaders）**。同期研究者（参见 Ian Buck 的博士论文）发现片元着色器（Fragment Shaders）可被复用以执行通用科学计算。 |
| **2007** | **CUDA** 诞生 | NVIDIA 推出面向通用 GPU 计算（GPGPU）的专用编程模型与工具链，摆脱图形管线伪装。 |
| **2009** | **OpenCL** 诞生 | 两年后由 **Apple 主导发起**的跨平台异构计算开放标准发布。 |
| **2014–2015** | **Metal** 发布 | Apple 推出低开销图形与计算统一框架 Metal，逐步取代 OpenGL 与 OpenCL，成为 macOS / iOS / visionOS 等全部 Apple 设备的原生底层标准。 |

## 二、开发前置条件、核心术语与 Metal 编程模型（Slide 5–6）

### 2.1 前置条件与最小宿主-设备代码结构（Slide 5）

要为 Mac、iPhone 或 Apple Vision Pro 编写 Metal Shader，需要满足以下基础条件：

1. **硬件与工具链**：一台安装了开发者工具（Xcode / Command Line Tools）的 macOS 设备；
2. **宿主机语言**：对 **Objective-C** 或 **Swift** 有基本了解（尽管 Apple 官方也提供了纯 C++ 封装接口 `metal-cpp`，但在 PyTorch MPS 源码与官方示例中 Objective-C++ `.mm` 文件仍是最主流的宿主写法）；
3. **着色器语言规范**：熟悉 Apple 官方 *Metal Shading Language Specification*（MSL 规范，语法基于 C++14/17 子集并附加地址空间与线程属性修饰符）。

Slide 5 给出了典型的**宿主机 Objective-C++ 调度代码**（左侧）与**设备端 MSL 核函数代码**（右侧，以 PyTorch `triu_indices` 为例）：

**宿主机端（Objective-C++ 命令编码与提交）：**

```objectivec
id<MTLCommandBuffer> cmdBuffer = [queue commandBufferWithDescriptor:desc];
id<MTLComputeCommandEncoder> encoder = [cmdBuffer computeCommandEncoder];
[encoder setComputePipelineState:cpl];
[encoder setBuffer:rc offset:0 atIndex:0];
[encoder setBytes:&triu_size length:sizeof(uint64_t) atIndex:5];
[encoder dispatchThreads:MTLSizeMake(triu_size, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
[encoder endEncoding];
[cmdBuffer commit];
[cmdBuffer waitUntilCompleted];
```

**设备端（Metal Shading Language 核函数）：**

```cpp
template <typename scalar_t>
kernel void triu_indices(device scalar_t * tensor,
                         constant int64_t& rectangle_size,
                         constant int64_t& triu_size,
                         uint linear_index [[thread_position_in_grid]]) {
  int64_t r, c;
  if (linear_index < rectangle_size) {
    // the coordinate is within the top rectangle
    r = linear_index / col;
    c = linear_index % col;
```

上述代码清晰展现了 Metal 计算调度的核心步骤：从 `MTLCommandQueue` 获取 `MTLCommandBuffer` → 创建 `MTLComputeCommandEncoder` → 绑定编译好的计算管线状态 `MTLComputePipelineState`（`cpl`）→ 通过 `setBuffer:offset:atIndex:` 绑定显存缓冲区、通过 `setBytes:length:atIndex:` 传入小规模常量参数 → 调用 `dispatchThreads:threadsPerThreadgroup:` 启动网格 → `endEncoding` 结束编码 → `commit` 提交至 GPU 执行 → `waitUntilCompleted` 阻塞等待完成。

### 2.2 核心术语表（Slide 6）

- **Metal Shader（Metal 着色器）**：编译并在 GPU 上执行的设备端代码（在通用计算场景下通常特指 `kernel` 修饰的 Compute Shader）。
- **`MTLBuffer`**：GPU 内存缓冲区抽象对象，在 Apple Silicon 统一内存架构下可直接与 CPU 共享物理内存。
- **Command Buffer（命令缓冲区）**：用于录制一系列 GPU 编码命令的容器，概念上近似于 CUDA 中的命令流（Command Stream）。
- **Metal Performance Shaders（MPS）**：Apple 官方提供的面向常见高性能计算与深度学习算子的高度优化着色器库（角色等同于 NVIDIA 的 **cuBLAS / cuDNN**），例如 MPS 中内置的矩阵 **LU 分解（LU factorization）**。
- **Metal Performance Shaders Graph（MPSGraph）**：一种基于计算图的编译器框架，可将多个独立着色器自动融合（Fuse）为一个或多个优化后的内核执行，是 PyTorch MPS 后端访问 GPU 的默认高层接口。

## 三、从 PyTorch（ATen）调用自定义 Metal 内核（Slide 7）

当 MPS 或 MPSGraph 无法直接表达特定算子或性能未达预期时，PyTorch 的 ATen MPS 后端允许直接嵌入并调用手写的 Metal 核函数：

- 通过 `MetalShaderLibrary` 工具类在运行时对 MSL 源码进行 **JIT 编译** 并缓存 `MTLComputePipelineState`；
- 在 ATen C++/Objective-C++ 算子实现（如 `aten/src/ATen/native/mps/operations/CrossKernel.mm`）中，通过 `mpsStream` 队列同步派发计算任务。

Slide 7 展示的完整 ATen 调用范式如下：

```objectivec
dispatch_sync_with_rethrow(mpsStream->queue(), ^() {
  @autoreleasepool {
    id<MTLComputeCommandEncoder> computeEncoder = mpsStream->commandEncoder();
    auto crossPSO = lib.getPipelineStateForFunc("cross_" + scalarToMetalTypeString(out));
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

关键工程要点解析：
1. **`dispatch_sync_with_rethrow(mpsStream->queue(), ^() { ... })`**：将命令编码操作串行化提交到当前 MPS 流的 GCD 队列，避免多线程并发操作同一个 `MTLCommandEncoder`；
2. **`@autoreleasepool`**：管理 Objective-C 临时对象的生命周期，防止高频算子调用导致宿主内存持续累积；
3. **`mtl_setBuffer`**：PyTorch 封装的辅助函数，自动提取 `at::Tensor` 底层对应的 `MTLBuffer` 及其 `storage_offset` 并绑定到指定缓冲区槽位（Index `0, 1, 2`）；
4. **`mtl_dispatch1DJob`**：根据 `crossPSO` 的 `maxTotalThreadsPerThreadgroup` 与 `numThreads` 自动推导合适的 1D Threadgroup 大小并完成派发。

## 四、Metal 核函数的性能剖析（Profiling）与调试（Debugging）（Slide 8–10）

### 4.1 使用 Xcode 与 `.gputrace` 进行图形化性能剖析（Slide 8）

- 在 macOS 平台上，**Xcode** 是剖析与调试 Metal 内核最强大、无可替代的原生工具；
- 运行目标程序前设置环境变量 **`MTL_CAPTURE_ENABLED=1`**（配合代码中的 `MTLCaptureManager`），即可将 GPU 命令流与硬件性能计数器捕获为 **`.gputrace`** 文件；
- 使用 Xcode 打开生成的 `.gputrace` 文档，即可按算子、管线与时间轴检视逐指令耗时和全部硬件计数器。

Slide 8 展示了一张典型的 Xcode Metal Profiler 剖析截图（优化前的基线内核）：

| Xcode Profiler 视图字段 | 基线内核实测观测值（Slide 8 截图） |
| :--- | :--- |
| **Compute Shader 名称** | `int8pack_mm_bfloat`（`Compute Pipeline 0x13790dab0`） |
| **执行时间轴跨度** | `000.000.000 ms` 至 `118.155.375 ms`（指针位于 `023.360.784 ms`） |
| **Occupancy（% Shader Core Resources）** | 较低且呈锯齿状波动下降 |
| **GPU Read Bandwidth** | **`48.2788 GiB/s`** |
| **GPU Write Bandwidth** | **`0.8226 GiB/s`** |
| **GPU Main Memory Limiter** | 处于低位波动，反映内存请求未能充分饱和主存通道 |
| **ALU / F32 Utilization** | 曲线贴近底部，算术单元严重闲置 |

### 4.2 命令行端到端性能计时（Slide 9）

- **简短结论**：无法直接通过命令行获取类似 NVIDIA `ncu` 的底层硬件性能计数器报告；
- **可行替代方案**：通过测量 **CPU 墙钟时间（Wall Clock Time）** 来估算核函数吞吐与延迟，但**必须确保在每次计时迭代末尾显式同步 GPU 流水线**（MPS 使用 `torch.mps.synchronize()`，CUDA 使用 `torch.cuda.synchronize()`），否则测得的仅仅是异步入队（Dispatch）开销而非 GPU 实际执行耗时。

Slide 9 给出的 `benchmark_unary` 基准脚本示例（基于 `torch.utils.benchmark.Timer`）：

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

### 4.3 命令行 Metal Shader 越界调试（Slide 10）

依据 Apple 官方文档 *Validating your app Metal API usage* 以及终端手册 `man MetalValidation`，可以在命令行通过环境变量启用 **Metal Shader Validation**（功能类似 CUDA 的 `compute-sanitizer --tool memcheck`），精准捕获 GPU 核函数中的非法访存越界。

Slide 10 演示了一个完整的终端调试案例：在 `benchmarks/mps_sum_sincos.mm` 中人为将写偏移 `out[index]` 修改为越界写入 `out[index + 1]`：

```diff
diff --git a/benchmarks/mps_sum_sincos.mm b/benchmarks/mps_sum_sincos.mm
index 252f107..e646dad 100644
--- a/benchmarks/mps_sum_sincos.mm
+++ b/benchmarks/mps_sum_sincos.mm
@@ -9,7 +9,7 @@ kernel void sum_sincos(constant T* x,
                           device T* out,
                           uint index [[thread_position_in_grid]])
 {
-  out[index] = static_cast<T>(sin(x[index]) + cos(x[index]));
+  out[index + 1] = static_cast<T>(sin(x[index]) + cos(x[index]));
 }
```

其中核函数模板通过 `[[host_name(...)]]` 显式实例化：

```cpp
template [[host_name("sum_sincos_float")]] kernel void sum_sincos(constant float*, device float*, uint);
```

开启校验环境变量运行脚本后，终端立即输出精确到内核函数名、缓冲区大小、非法偏移字节与 MSL 源码行列号的诊断信息：

```bash
MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 MTL_SHADER_VALIDATION=1 \
  python benchmark_torch_trig.py
```

```text
2024-10-12 10:11:39.065 python[39102:1314087] Metal GPU Validation Enabled
Invalid device store at offset 92432171008, executing kernel function: "sum_sincos_float"
buffer: <unnamed>, length:536870912, resident:Read Write
pipeline: "(null)", UID: "B40D46B1D6AF128BEE8071FBAB2E3F50822CFAD15AB54497A963B2A393A452D7" encoder: "0", dispatch: 0
    * frame #0: sum_sincos<float>() - /program_source:9:20
```

## 五、案例研究 1：加速 GemV / GEMM 核函数（Slide 11–16）

### 5.1 插曲：让 Llama2 编写快速 Metal GemV 内核（Slide 11–12）

在正式优化前，主讲人测试了向 Llama2 提问 `> Write fast matrix vector multiplication metal kernel` 的结果。模型不仅没有输出高性能实现，甚至直接将 **OpenCL** 代码错当作 Metal 输出：

```c
// Matrix vector multiplication kernel (Llama2 错误生成的 OpenCL 示例)
kernel void MatrixVectorMul(
  global float *A, // Input matrix A
  global float *x, // Input vector x
  global float *y, // Output vector y
  int M, int N, int K // Matrix dimensions
) {
  int idx = get_global_id(0); // Get global ID
  // Calculate the result
  float sum = 0.0f;
  for (int i = 0; i < K; i++) {
    sum += A[idx * K + i] * x[i];
  }
  y[idx] = sum;
}
```

由此引出本讲核心工程实践：如何从最朴素的标量实现出发，循序渐进地挖掘 Apple GPU 的向量化与层级访存性能。

### 5.2 第一步优化：经典 SIMD 向量化（`float4` 与 `dot`）（Slide 13）

假设矩阵 $A$ 为行主序（Row-Major，$M \times K$），矩阵 $B$ 为列主序（Column-Major，$N \times K$，即逻辑上计算 $C = A B^\top$）。将标量指针强转为 `constant float4 *`，每次迭代加载 4 个连续 `float` 并调用 MSL 内置的 `dot()` 函数，将循环次数与访存事务数缩减为原来的 $1/4$：

**优化前（标量朴素版）：**

```cpp
constant float *A_ptr = A + m * lda;
constant float *B_ptr = B + n * lda;

float rc = 0.0;
for (uint k = 0; k < sizes.y; k++) {
  const auto a_val = A_ptr[k];
  const auto b_val = B_ptr[k];
  rc += a_val * b_val;
}
outputData[m * ldc + n] = rc;
```

**优化后（`float4` SIMD 版）：**

```cpp
constant float4 *A_ptr = reinterpret_cast<constant float4 *>(A + m * lda);
constant float4 *B_ptr = reinterpret_cast<constant float4 *>(B + n * lda);

float rc = 0.0;
for (uint k = 0; k < sizes.y / 4; k++) {
  const auto a_val = A_ptr[k];
  const auto b_val = B_ptr[k];
  rc += dot(a_val, b_val);
}
outputData[m * ldc + n] = rc;
```

### 5.3 第二步优化：使用 `float4x4` 矩阵-向量 SIMD（Slide 14）

进一步提高单个线程的工作粒度（Thread Coarsening / Register Blocking）：让每个线程同时计算沿着 $N$ 维相邻的 **4 个输出元素**（累加器从 `float rc` 升级为 `float4 rc`）。在每次 $k$ 迭代中，将 $B$ 中相邻 4 列对应的 `float4` 组装为 $4\times 4$ 矩阵 `float4x4 b_mat`，再与单个 `a_vec = A_ptr[k]` 执行一次矩阵-向量乘法 `transpose(b_mat) * a_vec`：

```cpp
float4 rc = 0.0;
for (uint k = 0; k < sizes.y / 4; k++) {
  float4x4 b_mat;
  for (int j = 0; j < 4; ++j) {
    b_mat[j] = B_ptr[k + j * lda / 4];
  }
  const auto a_vec = A_ptr[k];
  rc += transpose(b_mat) * a_vec;
}
```

这一改动使得加载一次 `A_ptr[k]` 可以被 4 列权重复用（将 $A$ 的全局读取流量降至 $1/4$），同时增加了每轮迭代内的独立浮点指令数以隐藏访存延迟。

### 5.4 第三步优化：优化内存访问模式与线程组协同（Slide 15）

向量化之后，进一步突破吞吐瓶颈的关键在于适配 GPU 的硬件线程层级与内存子系统：

- GPU 线程首先按 **Threadgroup（线程组）** 组织；
- 线程组内部进一步划分为 **Simdgroup（SIMD 组，语义类似 CUDA Warp）**；
- 调度**单个 Threadgroup 内的线程并发、连续地访问主存**（例如让同一 Simdgroup 内相邻线程沿 $K$ 维连续加载权重矩阵 $B$，再执行组内归约），可大幅提高内存合并效率与片上缓存命中率；
- 讲义推荐参考 **MLX 框架的 GEMVT 核函数**（`mlx/backend/metal/kernels/gemv.metal`）中关于线程组协同分块与归约的详尽注释。

### 5.5 阶段性优化成果与 Apple M1 Pro 实测数据（Slide 16）

Slide 16 展示了上述逐级优化在 **Apple M1 Pro** 设备上针对维度 `32x4128x4096`（`bfloat` 激活、`int8` 打包权重矩阵乘）的终端实测吞吐与优化后的 Xcode GPU Trace 对比：

**终端实测吞吐（Apple M1 Pro，`dim 32x4128x4096`，`bfloat`）：**

```text
Using device Apple M1 Pro
Perf of naive_int8mm type bfloat dim 32x4128x4096 is 8.9569 GFLOPs
Perf of reduce_vec4_int8mm type bfloat dim 32x4128x4096 is 35.5667 GFLOPs
Perf of reduce_mat4_int8mm type bfloat dim 32x4128x4096 is 147.826 GFLOPs
Perf of reduce_group_int8mm type bfloat dim 32x4128x4096 is 231.306 GFLOPs
```

| 优化阶段 | 核函数变体 | 实测吞吐（GFLOPs） | 相对朴素版加速比 | 核心优化手段 |
| :--- | :--- | :---: | :---: | :--- |
| 基线 | `naive_int8mm` | 8.9569 | $1.00\times$ | 单线程标量逐元素乘加 |
| 第一步 | `reduce_vec4_int8mm` | 35.5667 | $3.97\times$ | `vec4` 向量化加载与点积 |
| 第二步 | `reduce_mat4_int8mm` | 147.826 | $16.50\times$ | `mat4` 寄存器分块与输入复用 |
| 第三步 | `reduce_group_int8mm` | 231.306 | $25.82\times$ | Threadgroup / Simdgroup 协同访存与归约 |

*(注：Slide 16 终端截图底部被裁切的下一行还进一步展示了将线程组协同与 `mat4` 向量化结合后的变体，吞吐继续跃升至约 577 GFLOPs 级别。)*

**Xcode GPU Trace 优化前后对比（Slide 8 vs Slide 16 截图）：**

| Xcode GPU 硬件指标 | 优化前（Slide 8：`0x13790dab0`） | 优化后（Slide 16：`0x126f040c0`） | 变化幅度 |
| :--- | :---: | :---: | :---: |
| **总执行耗时** | `118.155 ms` | **`6.358 ms`** | **提速 $18.58\times$** |
| **GPU Read Bandwidth** | `48.2788 GiB/s` | **`91.0379 GiB/s`** | **$1.89\times$** |
| **GPU Write Bandwidth** | `0.8226 GiB/s` | `0.5271 GiB/s` | 保持极低写开销 |
| **Occupancy & ALU / F32 / F16 Utilization** | 低且剧烈波动 | 显著抬升且在执行窗口内高度平稳 | 硬件资源利用率全面改善 |

## 六、完整基准测试源码：`gemm_perf_studies.mm`

仓库 `upstream/lecture_031/README.md` 链接了讲义 PDF 与配套源码 `gemm_perf_studies.mm`。该单文件 Objective-C++ 程序完整演示了如何在不依赖 PyTorch 的情况下，使用原生 Metal 框架在 macOS 上编译、调度、捕获 `.gputrace` 并对比 `naive_gemm`、`vec4_gemm` 与 `mat4_gemm` 三种 FP32 矩阵乘法核函数的性能。

编译与运行命令：

```bash
clang++ --std=c++17 gemm_perf_studies.mm -framework Metal -framework Foundation -o gemm_perf_studies
./gemm_perf_studies
# 如需导出 Xcode 可打开的 .gputrace 文件：
MTL_CAPTURE_ENABLED=1 ./gemm_perf_studies
```

### 6.1 完整原始源码（211 行，逐行保留）

```objectivec
// Compile me as
// clang++ --std=c++17 gemm_perf_studies.mm -framework Metal -framework
// Foundation Implements matmul of row-first with colum-first matrices using
// naive, vec4 and mat4
#include <Metal/Metal.h>

#include <chrono>
#include <iostream>
#include <stdexcept>

const std::string &naive_gemm = R"METAL(// Naive
// One thread per output element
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
    const auto a_val = A_ptr[k];
    const auto b_val = B_ptr[k];
    rc += a_val * b_val;
  }
  outputData[m * ldc + n] = rc;
}
)METAL";

const std::string &vec4_gemm = R"METAL(// SIMD(vec4)
// One thread per output element
using namespace metal;

kernel void gemm(constant float *A [[buffer(0)]],
                 constant float *B [[buffer(1)]],
                 device float *outputData [[buffer(2)]],
                 constant uint3 &sizes [[buffer(3)]],
                 uint2 thread_index [[thread_position_in_grid]]) {
  const uint lda = sizes.y;
  const uint ldc = sizes.z;
  const uint m = thread_index.y; // 0..sizes.x-1
  const uint n = thread_index.x; // 0..sizes.z-1
  constant auto *A_ptr = reinterpret_cast<constant float4 *>(A + m * lda);
  constant auto *B_ptr = reinterpret_cast<constant float4 *>(B + n * lda);

  float rc = 0.0;
  for (uint k = 0; k < sizes.y / 4; k++) {
    rc += dot(A_ptr[k], B_ptr[k]);
  }
  outputData[m * ldc + n] = rc;
}
)METAL";

const std::string &mat4_gemm = R"METAL(// SIMD(mat4xvec4)
// One thread per group of 4 output elements, 8x8 blocks
using namespace metal;

kernel void gemm(constant float *A [[buffer(0)]],
                 constant float *B [[buffer(1)]],
                 device float *outputData [[buffer(2)]],
                 constant uint3 &sizes [[buffer(3)]],
                 uint2 thread_index [[thread_position_in_grid]]) {
  const uint lda = sizes.y;
  const uint ldc = sizes.z;
  const uint m = thread_index.y; // 0..sizes.x-1
  const uint n = thread_index.x; // 0..sizes.z/4-1
  constant auto *A_ptr = reinterpret_cast<constant float4 *>(A + m * lda);
  constant auto *B_ptr = reinterpret_cast<constant float4 *>(B + n * 4 * lda);

  float4 rc = 0.0;
  for (uint k = 0; k < sizes.y / 4; k++) {
    float4x4 b_mat;
    for(int j = 0; j < 4; ++j) {
      b_mat[j] = B_ptr[k + j * lda /4];
    }
    rc += transpose(b_mat) * A_ptr[k];
  }
  reinterpret_cast<device float4*>(outputData + m * ldc)[n] = rc;
}
)METAL";

template <typename Callable>
float measure_time(unsigned repeat_cnt, Callable c) {
  using namespace std::chrono;
  auto start = high_resolution_clock::now();
  for (unsigned idx = 0; idx < repeat_cnt; idx++) {
    c();
  }
  auto end = high_resolution_clock::now();
  return duration<float>(end - start).count() / repeat_cnt;
}
id<MTLDevice> getMetalDevice() {
  NSArray *devices = [MTLCopyAllDevices() autorelease];
  if (devices.count == 0) {
    throw std::runtime_error("Metal is not supported");
  }
  return devices[0];
}

id<MTLBuffer> allocSharedBuffer(id<MTLDevice> device, unsigned length) {
  id<MTLBuffer> rc = [device newBufferWithLength:length
                                         options:MTLResourceStorageModeShared];
  if (rc == nil) {
    throw std::runtime_error("Can't allocate " + std::to_string(length) +
                             " bytes on GPU");
  }
  return rc;
}

id<MTLLibrary> compileLibraryFromSource(id<MTLDevice> device,
                                        const std::string &source) {
  NSError *error = nil;
  MTLCompileOptions *options = [[MTLCompileOptions new] autorelease];
  [options setLanguageVersion:MTLLanguageVersion3_1];
  id<MTLLibrary> library = [device
      newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()]
                   options:options
                     error:&error];
  if (library == nil) {
    throw std::runtime_error(std::string("Failed to compile: ") +
                             error.description.UTF8String);
  }
  return library;
}

template <unsigned col_div = 1>
void benchmark_gemm(id<MTLDevice> dev, const std::string &shader_source,
                    unsigned M, unsigned N, unsigned K) {
  // Shader name is encoded in the First line of the source skipping comment
  // prefix
  auto shader_name = shader_source.substr(3, shader_source.find('\n') - 3);

  // Load shader code and find gemm function
  auto lib = compileLibraryFromSource(dev, shader_source);
  id<MTLFunction> func = [lib newFunctionWithName:@"gemm"];
  if (func == nil) {
    throw std::runtime_error("Can't get function");
  }
  NSError *error = nil;
  auto cpl = [lib.device newComputePipelineStateWithFunction:func error:&error];
  if (cpl == nil) {
    throw std::runtime_error(
        std::string("Failed to construct pipeline state: ") +
        error.description.UTF8String);
  }

  // Allocate memory for input and output matrices
  constexpr auto elem_size = sizeof(float);
  auto buf_A = allocSharedBuffer(dev, M * K * elem_size);
  auto buf_B = allocSharedBuffer(dev, N * K * elem_size);
  auto buf_C = allocSharedBuffer(dev, M * N * elem_size);
  auto queue = [dev newCommandQueue];
  auto do_compute = ^() {
    @autoreleasepool {
      auto cmdBuffer = [queue commandBuffer];
      auto encoder = [cmdBuffer computeCommandEncoder];
      std::vector<unsigned> sizes = {M, K, N, 0};
      [encoder setComputePipelineState:cpl];
      [encoder setBuffer:buf_A offset:0 atIndex:0];
      [encoder setBuffer:buf_B offset:0 atIndex:1];
      [encoder setBuffer:buf_C offset:0 atIndex:2];
      [encoder setBytes:sizes.data()
                 length:sizeof(uint32_t) * sizes.size()
                atIndex:3];
      MTLSize group_size;
      if constexpr (col_div == 1) {
        const auto maxTpG = [cpl maxTotalThreadsPerThreadgroup];
        group_size =
            MTLSizeMake(std::min(static_cast<decltype(M)>(maxTpG), M), 1, 1);
      } else {
        group_size = MTLSizeMake(8, 8, 1);
      }
      [encoder dispatchThreads:MTLSizeMake(N / col_div, M, 1)
          threadsPerThreadgroup:group_size];
      [encoder endEncoding];
      [cmdBuffer commit];
      [cmdBuffer waitUntilCompleted];
    }
  };

  // Capture execution, if MTL_CAPTURE_ENABLED envvar is defined
  auto captureManager = [MTLCaptureManager sharedCaptureManager];
  auto captureDescriptor = [MTLCaptureDescriptor new];
  auto gpuTraceString = [NSString stringWithFormat:@"%s.gputrace", shader_name.c_str()];
  captureDescriptor.captureObject = queue;
  captureDescriptor.destination = MTLCaptureDestinationGPUTraceDocument;
  captureDescriptor.outputURL = [NSURL fileURLWithPath:gpuTraceString];
  [captureManager startCaptureWithDescriptor:captureDescriptor error:nil];
  do_compute();
  [captureManager stopCapture];

  // Benchmark performance (including dispatch overhead)
  auto gflops = (M * N * K * 1e-9) / measure_time(200, do_compute);
  std::cout << "Perf of " << shader_name << " dim " << M << "x" << N << "x" << K
            << " is " << gflops << " GFLOPs" << std::endl;
}

int main() {
  unsigned M, N, K;
  std::tie(M, N, K) = std::make_tuple(32, 4128, 4096);
  id<MTLDevice> device = getMetalDevice();
  std::cout << "Using device " << device.name.UTF8String << std::endl;
  benchmark_gemm(device, naive_gemm, M, N, K);
  benchmark_gemm(device, vec4_gemm, M, N, K);
  benchmark_gemm<4>(device, mat4_gemm, M, N, K);
}
```

### 6.2 源码关键工程细节解读

1. **输入布局约定**：$A$ 形状为 $M \times K$（行主序，`lda = K = sizes.y`），$B$ 形状为 $N \times K$（可视作 $K \times N$ 的列主序存储），输出 $C$ 形状为 $M \times N$（行主序，`ldc = N = sizes.z`）。
2. **`uint3` 的 16 字节对齐填充**：MSL 中的 `uint3` 占用 **16 字节**（与 `uint4` 相同），因此宿主机传入了 4 个无符号整数 `std::vector<unsigned> sizes = {M, K, N, 0};`（共 16 字节）以确保与核函数形参 `constant uint3 &sizes [[buffer(3)]]` 内存布局严格一致。
3. **Threadgroup 形状配置**：当 `col_div == 1`（`naive_gemm` / `vec4_gemm`）时，线程组维度取 `MTLSizeMake(min(maxTpG, M), 1, 1)`，即沿着网格 `x` 方向（$N$ 维）聚合 32 个线程；当 `col_div == 4`（`mat4_gemm`）时，网格维度缩减为 `(N/4, M, 1)`，线程组设为 `MTLSizeMake(8, 8, 1)`（64 线程 = 2 个 Simdgroup）。
4. **程序化 `.gputrace` 捕获**：第 187–195 行通过 `MTLCaptureManager` 将每个核函数的单次 `do_compute()` 直接录制为 `<shader_name>.gputrace`，运行前仅需设置 `MTL_CAPTURE_ENABLED=1` 即可生成供 Xcode 分析的追踪包。
5. **性能口径说明**：第 198 行 `auto gflops = (M * N * K * 1e-9) / measure_time(200, do_compute);` 统计的是每秒十亿次乘加（GMAC/s）并计入了每次同步提交的 Dispatch 开销；若按传统 GEMM 将一次乘加计为 2 FLOPs（即 $2MNK$），对应 GFLOPs 数值为该打印值的 2 倍。

## 七、互动实践与参考资料（Slide 17–18）

### 7.1 推荐参考资料（Slide 17）

- **PyTorch 本地安装指南**：`https://pytorch.org/get-started/locally/`
- **PyTorch ATen MPS 算子调用示例（`CrossKernel.mm`）**：`https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/mps/operations/CrossKernel.mm`
- **Apple MLX 高性能 Metal GemV 核函数（`gemv.metal`）**：`https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/gemv.metal`
- **本讲性能研究源码仓库（`gemm_perf_studies.mm`）**：`https://github.com/malfet/llm_experiments/blob/main/metal-perf/gemm_perf_studies.mm`
- **Apple 官方文档**：*Metal Shading Language Specification - Apple Developer*
- **社区贡献入口**：PyTorch *MPS missing ops issue*（待补齐的 MPS 算子跟踪清单）
- **交互式练习题集**：*Metal Puzzles*（仿照 GPU Puzzles 设计的 Metal 核函数入门练习）

### 7.2 现场互动环节：在 PyTorch MPS 中实现 `torch.special.i0`（Slide 18）

讲座最后进入互动编码环节，引导听众尝试为 PyTorch MPS 后端从零实现特殊函数 **`torch.special.i0`**（零阶第一类修正贝塞尔函数，Modified Bessel Function of the First Kind of Order 0）。

根据 PyTorch 2.4 官方文档，其数学定义为：

$$\text{out}_i = I_0(\text{input}_i) = \sum_{k=0}^{\infty} \frac{(\text{input}_i^2 / 4)^k}{(k!)^2}$$

- 该算子的完整官方 MPS 实现已合入 PyTorch 主干：**`https://github.com/pytorch/pytorch/pull/137849`**。
- 在实际 GPU 核函数实现中，不能直接截断幂级数暴力累加（当 $|x|$ 较大时 $(x^2/4)^k$ 与 $(k!)^2$ 会迅速发生 FP32 上溢并产生严重舍入误差），工程上需采用分段 Chebyshev 多项式有理逼近（$|x| \le 3.75$ 与 $|x| > 3.75$ 结合渐近因子 $e^{|x|}/\sqrt{|x|}$）以兼顾精度、指令吞吐与无分支向量化。完整的数值分析与 MSL 核函数实现见本讲精学版。
