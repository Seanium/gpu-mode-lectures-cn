本讲为 GPU MODE 第 31 讲《Beginner's guide to Metal kernels》，由 PyTorch MPS 后端核心维护者 Nikita Shulga（GitHub：`malfet`，Discord：`__malfet__`）主讲。全文按原版 18 页幻灯片逐页还原图文与代码内容，并在文末完整收录上游仓库配套的 211 行基准测试源码 `gemm_perf_studies.mm`。

## 一、课程引入与 GPGPU 演进简史（Slide 01–04）

### Slide 01 · 封面：Metal 内核入门指南

![Slide 01：Metal 内核入门指南封面](/assets/slides/lecture-031/slide-01.jpg)

**标题**：Metal 内核入门指南（Beginner's guide to Metal kernels）

- 画面中央将 Apple Metal 徽标嵌入单词 `Metal` 的首字母 `M` 位置。
- 左下角标注主讲人社交账号：
  - GitHub：`malfet`
  - Discord：`__malfet__`

### Slide 02 · 开场白：为什么在 Apple Silicon 上学习 Metal

![Slide 02：开场白与学习动机](/assets/slides/lecture-031/slide-02.jpg)

**标题**：开场白（Preamble）

- 正在推流本组幻灯片的这台笔记本本身就是一台性能相当强劲的机器：
  - CPU 算力为 **110 Gflop**，而 GPU 算力高达 **7 Tflop**（两者相差超过 $60\times$）。
  - 遗憾的是，这颗 GPU 不支持 CUDA，因此现有的主流机器学习框架原本无法直接调用它。
- PyTorch 在 **PyTorch 1.12** 中首次推出了 **MPS** 后端，以便向 PyTorch 用户开放更多硬件特性：
  - 但它并未覆盖开发者可能需要的全部算子。
  - 另一方面，**MPS**（即 Metal Performance Shaders）能够与底层 **Metal** 良好互操作，因此学习编写 Metal 内核不仅实用而且很有趣。
- 各种 GPU 编程语言在核心概念上都很相似：
  - 只要你会写 **CUDA**，就同样能够上手 **Metal**。

### Slide 03 · GPGPU 简史（一）：OpenGL 固定管线时代

![Slide 03：GPGPU 简史与 OpenGL 固定管线](/assets/slides/lecture-031/slide-03.jpg)

**标题**：GPGPU 发展史（History of GPGPU）

- **OpenGL 1.0** 发布于 **1992 年**，但当时只支持**固定功能管线**（fixed pipelines）。

**配图说明**：

- **左图**：复古科幻风格海报，画面上方写着 *"Once Upon a Time, There Were OPENGL"*，下方为线框山脉与透视网格日出场景，用来致敬早期图形 API 时代。
- **右图**：发布会舞台屏幕实拍图，标题为 *"At the beginning, only static pipelines were supported"*（最初只支持静态管线），画面展示了两颗由固定管线渲染的球体——左侧为单色平滑着色的基础球体，右侧为叠加地球贴图的纹理球体。

### Slide 04 · GPGPU 简史（二）：从可编程着色器到 Metal

![Slide 04：从可编程着色器到 CUDA、OpenCL 与 Metal](/assets/slides/lecture-031/slide-04.jpg)

**标题**：GPGPU 发展史（History of GPGPU）

- **OpenGL 1.4 GLSlang ARB / OpenGL 2.0**（2004 年）首次引入了**可编程着色器**（programmable shaders）。
- 大约在同一时期，研究者注意到片元着色器（fragment shaders）同样可以用于科学计算（参见 **Ian Buck 的博士论文**，*Ian Buck's PHD thesis*）。
- 由此，**CUDA** 在 **2007 年**诞生。
- 两年后，由 **Apple 主导起草**的 **OpenCL** 问世（2009 年）。
- 在 **2014/2015 年**，**Metal** 取代了 OpenGL 与 OpenCL，成为 Apple 全系设备的统一图形与计算标准。

## 二、前置条件、核心术语与 PyTorch MPS 调用方式（Slide 05–07）

### Slide 05 · 前置条件与最小宿主-设备代码示例

![Slide 05：Metal 开发前置条件与双栏代码示例](/assets/slides/lecture-031/slide-05.jpg)

**标题**：前置条件（Prerequisites）

- 要编写 Metal 着色器（无论目标平台是 Mac、iPhone 还是 Vision Pro），必须具备一台已安装开发者工具（Xcode / Command Line Tools）的 **macOS** 设备。
- 需要对 **Objective-C / Swift** 有一定了解：
  - 尽管技术上也存在 Metal 的 C++ 接口（`metal-cpp`）。
- 当然，还必须熟悉官方文档 **Metal Shading Language Spec**（Metal 着色语言规范）。

页面下方并排展示了**宿主机端调度代码**（左栏，Objective-C++）与**设备端计算内核代码**（右栏，Metal Shading Language，以 `triu_indices` 为例）：

**左栏：宿主机端（Objective-C++ 命令编码与派发）**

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

**右栏：设备端（Metal Shading Language 核函数片段）**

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

**代码要点**：宿主机从 `MTLCommandQueue` 创建 `MTLCommandBuffer` 与 `MTLComputeCommandEncoder`，绑定计算管线状态 `cpl`、缓冲区 `rc`（索引 `0`）以及标量常量 `triu_size`（索引 `5`），以总线程数 `(triu_size, 1, 1)`、线程组大小 `(32, 1, 1)` 启动核函数，随后结束编码、提交执行并阻塞等待完成；设备端通过 `device` / `constant` 地址空间修饰符接收参数，并以 `[[thread_position_in_grid]]` 获取全局线程索引。

### Slide 06 · Metal 核心术语表

![Slide 06：Metal 与 MPS 核心术语](/assets/slides/lecture-031/slide-06.jpg)

**标题**：核心术语（Terminology）

- **Metal Shader**：运行在 GPU 上的设备端代码（在计算场景下即由 `kernel` 修饰的计算着色器）。
- **`MTLBuffer`**：GPU 内存缓冲区对象，在 Apple Silicon 上可与 CPU 共享。
- **Command Buffer**（命令缓冲区）：概念上大体等同于命令流（command stream）。
- **Metal Performance Shaders**（因此简称 **MPS**）：面向常见高性能计算与深度学习算子的优化着色器集合，角色相当于 **cuBLAS / cuDNN**，例如可参考 **MPS 上的 LU 分解**（*LU factorization on MPS*）。
- **Metal Performance Shaders Graph**（**MPSGraph**）：一种类计算图编译器，可将多个着色器融合（fuse）到一起执行，也是访问 GPU 的默认高层接口。

### Slide 07 · 如何从 PyTorch（ATen）调用 Metal 内核

![Slide 07：从 PyTorch ATen 调用 Metal 内核](/assets/slides/lecture-031/slide-07.jpg)

**标题**：如何从 PyTorch 调用 Metal 内核（How to call Metal kernels from PyTorch）

- 使用 `MetalShaderLibrary` 类对自定义内核进行即时编译（JIT-compile）。
- 在 ATen 中的内核调用方式如下所示（源自 `CrossKernel.mm`）：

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

**调用流程说明**：通过 `dispatch_sync_with_rethrow` 将命令编码安全派发到 `mpsStream->queue()` 串行队列；借助 `@autoreleasepool` 及时释放 Objective-C 临时对象；从 `lib` 获取对应输出数据类型的计算管线状态对象 `crossPSO`；使用 `mtl_setBuffer` 依次绑定 `input`、`other`、`out` 三个张量缓冲区，再手动绑定 `kernelDataOffsets` 与三个步长常量；最后通过 `mtl_dispatch1DJob` 启动一维计算网格。

## 三、Metal 内核性能剖析与调试工具链（Slide 08–10）

### Slide 08 · 如何在 Mac 上剖析与调试 Metal 内核

![Slide 08：使用 Xcode 与 .gputrace 剖析 Metal 内核](/assets/slides/lecture-031/slide-08.jpg)

**标题**：如何剖析/调试 Metal 内核（How to profile/debug Metal Kernels）

**右侧要点**：

- 在 Mac 上，没有比 **Xcode** 更好的工具了 :)
- 设置环境变量 `MTL_CAPTURE_ENABLED` 来启用 GPU 帧/计算捕获。
- 随后直接用 Xcode 打开生成的 `.gputrace` 文件即可分析。

**左侧 Xcode Metal Profiler 截图详解（优化前基线）**：

| Profiler 面板字段 | 截图观测信息 |
| :--- | :--- |
| 时间轴（GPU） | 总跨度 `000.000.000` 至 `118.155.375` ms，刻度标有 `050.000.000`，当前蓝色游标停在 `023.360.784` ms |
| Shaders → Compute Shader | `int8pack_mm_bfloat`（`Compute Pipeline 0x13790dab0`） |
| 计数器筛选栏 | 选中 `All Counters`，其余分类为 `Occupancy`、`Limiter`、`Utilization`、`Memory`、`Other` |
| Occupancy（% Shader Core Resources） | 黄色与绿色曲线整体偏低且呈锯齿状波动下降 |
| Bandwidth（GiB / Second） | 游标悬停浮窗显示：**GPU Read Bandwidth: `48.2788 GiB/s`**，**GPU Write Bandwidth: `0.8226 GiB/s`** |
| GPU Main Memory Limiter（% Peak Memory Read Performance） | 开端短暂冲高后长期处于低位 |
| ALU（% Peak ALU Performance） | 曲线贴近底部，算术单元利用率极低 |
| F32 Utilization（% Peak F32 Performance） | 曲线紧贴底轴，FP32 单元几乎空转 |

### Slide 09 · 如何从命令行剖析 Metal 性能

![Slide 09：通过命令行与 CPU 墙钟时间估算 Metal 内核性能](/assets/slides/lecture-031/slide-09.jpg)

**标题**：如何从命令行剖析 Metal（How to profile Metal from command line）

- 简短回答：**做不到**（无法像 CUDA 那样直接在命令行拉取底层硬件性能计数器）。
- 但你可以通过测量 **CPU 墙钟时间**（CPU wall clock time）来估算内核性能——**务必在末尾同步 GPU 流水线**（sync your pipeline at the end）。
- 参考示例：`benchmark_unary`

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

### Slide 10 · 如何从命令行调试 Metal 越界错误

![Slide 10：通过命令行启用 Metal Shader Validation 调试越界写入](/assets/slides/lecture-031/slide-10.jpg)

**标题**：如何从命令行调试 Metal（How to debug Metal from command line）

**出处**：摘自 Apple 官方文档 *Validating your app Metal API usage* / 终端手册 `man MetalValidation`：

**终端截图完整还原**：

首先，在 `benchmarks/mps_sum_sincos.mm` 中故意引入一个越界写入（将 `out[index]` 改为 `out[index + 1]`）：

```diff
(base) malfet@Nikitas-MacBook-Pro benchmarks % git diff mps_sum_sincos.mm
diff --git a/benchmarks/mps_sum_sincos.mm b/benchmarks/mps_sum_sincos.mm
index 252f107..e646dad 100644
--- a/benchmarks/mps_sum_sincos.mm
+++ b/benchmarks/mps_sum_sincos.mm
@@ -9,7 +9,7 @@ kernel void sum_sincos(constant T* x,
                           device   T* out,
                           uint index [[thread_position_in_grid]])
 {
-  out[index] = static_cast<T>(sin(x[index]) + cos(x[index]));
+  out[index + 1] = static_cast<T>(sin(x[index]) + cos(x[index]));
 }

 template [[host_name("sum_sincos_float")]] kernel void sum_sincos(constant float*, device float*, uint);
```

随后，设置 `MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` 与 `MTL_SHADER_VALIDATION=1` 运行基准脚本，Metal 运行时立刻在标准错误流中精准定位到越界偏移量、缓冲区大小与着色器源码的行列号：

```bash
(base) malfet@Nikitas-MacBook-Pro benchmarks % MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 MTL_SHADER_VALIDATION=1 \
>   python benchmark_torch_trig.py
```

```text
2024-10-12 10:11:39.065 python[39102:1314087] Metal GPU Validation Enabled
Invalid device store at offset 92432171008, executing kernel function: "sum_sincos_float"
buffer: <unnamed>, length:536870912, resident:Read Write
pipeline: "(null)", UID: "B40D46B1D6AF128BEE8071FBAB2E3F50822CFAD15AB54497A963B2A393A452D7" encoder: "0", dispatch: 0
    * frame #0: sum_sincos<float>() - /program_source:9:20
```

## 四、案例研究 1：GemV 内核逐级优化实测（Slide 11–16）

### Slide 11 · 章节分隔：案例研究 1——加速 GemV

![Slide 11：案例研究 1 加速 GemV](/assets/slides/lecture-031/slide-11.jpg)

**标题**：案例研究 1：加速 GemV（Case study 1: Accelerating GemV）

本页为案例研究章节过渡页，正式进入矩阵-向量乘（GemV）及瘦矩阵乘法内核的逐步优化演练。

### Slide 12 · 中场插曲：AI 准备好取代我们了吗（求助 Llama2）

![Slide 12：中场插曲——向 Llama2 求助编写 Metal GemV 内核](/assets/slides/lecture-031/slide-12.jpg)

**标题**：（中场插曲）AI 准备好取代我们了吗？（向 Llama2 求助）
*原文：(Intermission) Is AI ready to replace us? (by seeking Llama2 help)*

**用户输入提示词**：

```text
> Write fast matrix vector multiplication metal kernel
```

**Llama2 回复正文（直译）**：

- 使用 OpenCL 进行矩阵-向量乘法的 GPU 加速（*GPU acceleration of matrix vector multiplication using OpenCL*）
- 这是一个用 OpenCL 编写的 GPU 加速矩阵-向量乘法内核示例，演示了如何使用 OpenCL 实现一个简单的矩阵-向量乘法运算（*This is an example of a GPU-accelerated matrix vector multiplication kernel written in OpenCL. It demonstrates how to implement a simple matrix vector multiplication operation using OpenCL.*）。

**Llama2 生成的代码（误将 OpenCL 当作 Metal 输出）**：

```c
// Matrix vector multiplication kernel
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

**槽点**：提示词明确要求编写高速 **Metal** 内核，但 Llama2 不仅写出了最朴素的标量循环，还直接张冠李戴地输出了 **OpenCL** 代码（使用了 `global` 修饰符和 `get_global_id(0)`）。

### Slide 13 · 优化第一步：经典 SIMD 向量化（`float4`）

![Slide 13：第一步优化——从标量循环升级为 float4 SIMD 向量化](/assets/slides/lecture-031/slide-13.jpg)

**标题**：迈向更高性能的第一步：经典 SIMD（First step towards better perf: classic SIMD）

页面以左右双栏对比展示了从逐元素标量乘加到 `float4` 向量化点积的改造：

**左栏：朴素标量版本**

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

**右栏：`float4` SIMD 向量化版本**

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

**改动解析**：将输入指针重解释为 `constant float4 *`，单次访存读取 4 个连续单精度浮点数，循环次数缩减至 `sizes.y / 4`，并使用 Metal 内置的 `dot(a_val, b_val)` 完成 4 路乘加累加。

### Slide 14 · 优化第二步：使用 `mat4` 矩阵 SIMD（`float4x4`）

![Slide 14：第二步优化——从 float4 升级为 float4x4 矩阵 SIMD](/assets/slides/lecture-031/slide-14.jpg)

**标题**：第二步：使用 `mat4` SIMD（2nd step: using mat4 SIMD）

页面以左右双栏对比展示了从单输出 `float4` 点积升级为每线程同时计算 4 个输出的 `float4x4` 矩阵-向量乘法：

**左栏：第一步的 `float4` SIMD 版本**

```cpp
float rc = 0.0;
for (uint k = 0; k < sizes.y / 4; k++) {
  const auto a_val = A_ptr[k];
  const auto b_val = B_ptr[k];
  rc += dot(a_val, b_val);
}
outputData[m * ldc + n] = rc;
```

**右栏：第二步的 `float4x4` 矩阵 SIMD 版本**

```cpp
float4 rc = 0.0;
for (uint k = 0; k < sizes.y / 4; k++) {
  float4x4 b_mat;
  for(int j = 0; j < 4; ++j) {
    b_mat[j] = B_ptr[k + j * lda /4];
  }
  const auto a_vec = A_ptr[k];
  rc += transpose(b_mat) * a_vec;
}
```

**改动解析**：累加器从标量 `float rc` 扩展为 4 元素向量 `float4 rc`；内层小循环从 $B$ 矩阵连续 4 列加载 4 个 `float4` 组装为 `float4x4 b_mat`，再通过 `transpose(b_mat) * a_vec` 将同一份 `a_vec` 复用于 4 个输出元素的计算，大幅降低 $A$ 的访存带宽开销并提升指令级并行度。

### Slide 15 · 优化第三步：优化访存模式与线程组协同

![Slide 15：第三步优化——利用 Threadgroup 与 Simdgroup 优化访存模式](/assets/slides/lecture-031/slide-15.jpg)

**标题**：第三步：优化内存访问模式（3rd step: optimize memory access pattern）

- GPU 线程按 **threadgroups**（线程组）组织。
- 线程进一步被划分为 **simd groups**（SIMD 组，概念类似于 CUDA 中的 **warps**）。
- 调度来自同一个 threadgroup 的线程**并发访问内存**（concurrent memory access），可以显著提升性能。
- 更多实现细节可参见 **MLX GEMVT 内核**中写得非常清晰的注释说明。

### Slide 16 · 阶段性进展与实测性能对比

![Slide 16：优化后的 Xcode GPU Trace 与 Apple M1 Pro 实测吞吐](/assets/slides/lecture-031/slide-16.jpg)

**标题**：目前为止的进展……（Progress so far…）

本页左侧展示了优化后的 Xcode GPU Trace 截图，右侧展示了在 **Apple M1 Pro** 上的终端基准输出。

**右侧终端实测输出完整还原**：

```text
Using device Apple M1 Pro
Perf of naive_int8mm type bfloat dim 32x4128x4096 is 8.9569 GFLOPs
Perf of reduce_vec4_int8mm type bfloat dim 32x4128x4096 is 35.5667 GFLOPs
Perf of reduce_mat4_int8mm type bfloat dim 32x4128x4096 is 147.826 GFLOPs
Perf of reduce_group_int8mm type bfloat dim 32x4128x4096 is 231.306 GFLOPs
```

*(注：终端截图最底端被裁切的一行仍隐约可见更进一步的组合优化版本，性能继续跃升。)*

| 优化阶段 | 内核名称 | Apple M1 Pro 实测吞吐（GFLOPs） | 相对朴素版加速比 |
| :--- | :--- | :---: | :---: |
| 基线 | `naive_int8mm` | 8.9569 | $1.00\times$ |
| 第一步 | `reduce_vec4_int8mm` | 35.5667 | $3.97\times$ |
| 第二步 | `reduce_mat4_int8mm` | 147.826 | $16.50\times$ |
| 第三步 | `reduce_group_int8mm` | 231.306 | $25.82\times$ |

**左侧 Xcode Metal Profiler 截图对比（对比 Slide 08 优化前）**：

| Profiler 指标 | 优化前（Slide 08：`0x13790dab0`） | 优化后（Slide 16：`0x126f040c0`） | 变化说明 |
| :--- | :---: | :---: | :--- |
| 计算着色器 | `int8pack_mm_bfloat` | `int8pack_mm_bfloat` | 同维度 `32x4128x4096` 任务 |
| 总执行耗时 | `118.155.375` ms | **`006.358.458` ms**（游标位于 `002.400.006` ms） | 耗时缩短约 **$18.58\times$** |
| GPU Read Bandwidth | `48.2788 GiB/s` | **`91.0379 GiB/s`** | 读带宽提升 **$1.89\times$** |
| GPU Write Bandwidth | `0.8226 GiB/s` | `0.5271 GiB/s` | 写带宽保持低位 |
| Occupancy / ALU / F32 / F16 | 曲线偏低、剧烈锯齿波动 | 曲线整体抬升且在执行全程平稳饱满 | 硬件核心与访存通道利用率显著改善 |

## 五、参考链接与互动实现任务（Slide 17–18）

### Slide 17 · 参考链接汇总

![Slide 17：本讲推荐参考链接](/assets/slides/lecture-031/slide-17.jpg)

**标题**：参考链接（Links）

- PyTorch 本地安装指引：<https://pytorch.org/get-started/locally/>
- PyTorch ATen MPS 算子调用示例（`CrossKernel.mm`）：<https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/mps/operations/CrossKernel.mm>
- Apple MLX Metal GemV 内核源码（`gemv.metal`）：<https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/gemv.metal>
- 本讲性能研究源码（`gemm_perf_studies.mm`）：<https://github.com/malfet/llm_experiments/blob/main/metal-perf/gemm_perf_studies.mm>
- **Metal Shading Language Specification - Apple Developer**（Apple 官方 MSL 语言规范）
- **MPS missing ops issue**（PyTorch 仓库中 MPS 缺失算子追踪 Issue）
- **Metal Puzzles**（交互式 Metal 核函数编程练习题集）

### Slide 18 · 现场互动环节：动手实现 `torch.special.i0`

![Slide 18：现场互动环节——实现零阶修正贝塞尔函数 i0](/assets/slides/lecture-031/slide-18.jpg)

**标题**：互动环节：一起来尝试实现 `i0`（Interactive part: let's try to implement i0）

在 **torch.special — PyTorch 2.4 documentation** 中，`torch.special.i0`（零阶第一类修正贝塞尔函数）定义如下：

$$\text{out}_i = I_0(\text{input}_i) = \sum_{k=0}^{\infty} \frac{(\text{input}_i^2 / 4)^k}{(k!)^2}$$

- 官方实现已合入：<https://github.com/pytorch/pytorch/pull/137849>

**工程实现提示**：在 GPU 内核中不能直接截断幂级数暴力求和——当 $|x|$ 增大时，$(x^2/4)^k$ 与 $(k!)^2$ 会迅速触发单精度浮点上溢并引入严重的数值误差；工业实现通常采用分段 Chebyshev 多项式逼近（以 $|x| = 3.75$ 为分界，大参数区结合渐近因子 $e^{|x|} / \sqrt{|x|}$）来同时保证 FP32 精度与无分支吞吐。

## 六、配套基准测试源码：`gemm_perf_studies.mm`

上游仓库 `upstream/lecture_031` 随讲义附带了完整可编译运行的单文件 Objective-C++ 性能基准程序 `gemm_perf_studies.mm`，用于在无 PyTorch 依赖的原生 Metal 环境下对比 `naive_gemm`、`vec4_gemm` 与 `mat4_gemm` 三种 FP32 矩阵乘核函数，并支持通过 `MTL_CAPTURE_ENABLED=1` 导出 `.gputrace`。

**编译与运行命令**：

```bash
clang++ --std=c++17 gemm_perf_studies.mm -framework Metal -framework Foundation -o gemm_perf_studies
./gemm_perf_studies
# 捕获供 Xcode 分析的 .gputrace 文件：
MTL_CAPTURE_ENABLED=1 ./gemm_perf_studies
```

### 完整原始源码（211 行）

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

### 源码关键实现细节

1. **矩阵布局约定**：$A$ 为行主序 $M \times K$（`lda = K = sizes.y`），$B$ 为列主序 $K \times N$（按 $N \times K$ 连续存储），输出 $C$ 为行主序 $M \times N$（`ldc = N = sizes.z`）。
2. **`uint3` 内存对齐**：MSL 中 `uint3` 占 16 字节（与 `uint4` 对齐一致），因此宿主机传入 4 元数组 `{M, K, N, 0}` 以匹配 `constant uint3 &sizes [[buffer(3)]]`。
3. **线程组划分**：`naive_gemm` 与 `vec4_gemm` 使用 `MTLSizeMake(min(maxTpG, M), 1, 1)`，而 `mat4_gemm` 将网格 $x$ 维缩减为 `N / 4` 并采用 `8x8` 二维线程组（64 线程，即 2 个 Simdgroup）。
4. **程序化 `.gputrace` 录制**：通过 `MTLCaptureManager` 与 `MTLCaptureDestinationGPUTraceDocument` 为每个内核自动导出 `<shader_name>.gputrace`。
5. **吞吐统计口径**：第 198 行按 `M * N * K * 1e-9 / time` 计算（计入同步派发开销的 GMAC/s）；若按一次 FMA 计 2 FLOPs（$2MNK$），对应数值为打印值的 2 倍。
