---
title: CUDA 入门、PyTorch 集成与 Profiling（L1–L5）
---

本模块对应 GPU MODE（早期名称 CUDA MODE）开篇的 **Lecture 1 至 Lecture 5**，系统覆盖从 PyTorch 性能剖析与自定义 CUDA 扩展集成、PMPP（*Programming Massively Parallel Processors*）第 1–6 章核心原理、面向 Python 工程师的并行心智模型，到 SM 计算微架构、内存层级、Roofline 模型以及共享内存分块矩阵乘法（Tiled GEMM）的完整工程演进路径。

---

## Lecture 1：PyTorch 性能剖析与自定义 CUDA 核函数集成（Mark Saroufim）

Lecture 1 的核心目标是打破“CUDA 教程地狱”，让 PyTorch 开发者直接掌握两项关键工程能力：**在 PyTorch 中集成自定义 CUDA 核函数**，以及**使用工具链定量剖析（Profile）核函数性能**。<d-footnote>上游源码目录：<code>upstream/lecture_001/</code>（含 <code>pytorch_square.py</code>、<code>pt_profiler.py</code>、<code>load_inline.py</code>、<code>triton_square.py</code>、<code>numba_square.py</code>、<code>square_kernel.ptx</code>、<code>ncu_logs</code>、<code>triton_profile</code>）。</d-footnote>

### 1.1 CUDA 异步执行与精确计时（`torch.cuda.Event`）

在 GPU 上执行算子时，CPU 仅负责向 CUDA Stream 提交任务（Kernel Launch），调用会立即异步返回，因此直接使用 Python 的 `time.time()` 测得的往往只是主机端发射延迟，而非 GPU 实际执行时间。正确测量需要做到两点：**预热（Warmup）**（消除首次 CUDA 上下文初始化、内存分配器冷启动或 JIT 编译开销）以及使用 **CUDA Events** 配合 `torch.cuda.synchronize()`。

在 `pytorch_square.py` 中，对比了三种等价的平方写法：`torch.square(b)`、`b * b` 和 `b ** 2`（输入为 `10000 × 10000` 的 FP32 张量）：

```python
import torch

def time_pytorch_function(func, input):
    # CUDA 是异步执行的，不能直接用 Python time 模块计时
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # 预热，避免将初始化与缓存器分配计入耗时
    for _ in range(5):
        func(input)

    start.record()
    func(input)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)  # 返回毫秒 (ms)

b = torch.randn(10000, 10000).cuda()
time_pytorch_function(torch.square, b)
time_pytorch_function(lambda a: a * a, b)
time_pytorch_function(lambda a: a ** 2, b)
```

### 1.2 PyTorch Profiler 与 Chrome Trace / Perfetto 分析

相较于早期 `torch.autograd.profiler`，现代 PyTorch 推荐使用 `torch.profiler.profile` 同时采集 CPU 与 CUDA 活动，并借助 `schedule` 控制跳过前几步与预热步，再导出为 Chrome Trace JSON（可在 Chrome `chrome://tracing` 或 [Perfetto UI](https://ui.perfetto.dev/) 中查看 CPU-GPU 协同时间线）：

```python
import torch
from torch.profiler import ProfilerActivity

def trace_handler(prof):
    print(prof.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=-1))
    prof.export_chrome_trace("/tmp/test_trace_" + str(prof.step_num) + ".json")

with torch.profiler.profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=2, repeat=1),
    on_trace_ready=trace_handler,
) as p:
    for _ in range(10):
        torch.square(torch.randn(10000, 10000).cuda())
        p.step()
```

通过剖析上述程序，可以观察到三个关键底层事实：

1. **`Memcpy HtoD (Pageable -> Device)`**：`torch.randn(10000, 10000)` 默认在主机端可分页内存（Pageable Memory）创建，调用 `.cuda()` 会触发 Host-to-Device 拷贝；生产代码中应直接指定 `device="cuda"` 或使用锁页内存（Pinned Memory）异步传输。
2. **`aten::square` 的底层派发**：PyTorch 内部将 `aten::square` 转发至 `aten::pow`，并最终启动通用向量化逐元素核函数 `at::native::vectorized_elementwise_kernel<4, ...>`。<d-footnote>原幻灯片第 6 页将模板参数 <code>4</code> 口头注释为 “number of blocks”；在 PyTorch 源码 <code>aten/src/ATen/native/cuda/Loops.cuh</code> 中，该编译期常量实际对应单线程向量化读写的元素宽度（<code>vec_size = 4</code>，即每线程以 128-bit <code>float4</code> 访存）。</d-footnote>
3. **三者实现差异**：`a * a` 走二元乘法核函数，而 `torch.square(a)` 与 `a ** 2` 均走幂运算派发路径；在大型张量下三者均为内存带宽受限（Memory-Bound），耗时接近但底层 kernel 签名不同。

### 1.3 使用 `load_inline` 在 PyTorch 中集成 C++/CUDA 核函数

`torch.utils.cpp_extension.load_inline` 允许直接把 C++/CUDA 源码字符串传入 Python，在后台自动生成 `pybind11` 绑定代码与 `build.ninja`，实时编译为共享库并导入。

首先看最简 C++ 扩展（`hello_load_inline.py`），其后台自动生成的 `PYBIND11_MODULE` 绑定逻辑如下：

```cpp
#include <torch/extension.h>
std::string hello_world() {
  return "Hello World!";
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hello_world", torch::wrap_pybind_function(hello_world), "hello_world");
}
```

进一步集成自定义 2D 矩阵平方 CUDA 核函数（`load_inline.py`）：

```python
import torch
from torch.utils.cpp_extension import load_inline

cuda_source = '''
__global__ void square_matrix_kernel(const float* matrix, float* result, int width, int height) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        int idx = row * width + col;
        result[idx] = matrix[idx] * matrix[idx];
    }
}

torch::Tensor square_matrix(torch::Tensor matrix) {
    const auto height = matrix.size(0);
    const auto width = matrix.size(1);
    auto result = torch::empty_like(matrix);

    dim3 threads_per_block(16, 16);
    dim3 number_of_blocks((width + threads_per_block.x - 1) / threads_per_block.x,
                          (height + threads_per_block.y - 1) / threads_per_block.y);

    square_matrix_kernel<<<number_of_blocks, threads_per_block>>>(
        matrix.data_ptr<float>(), result.data_ptr<float>(), width, height);
    return result;
}
'''

cpp_source = "torch::Tensor square_matrix(torch::Tensor matrix);"

square_matrix_extension = load_inline(
    name='square_matrix_extension',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['square_matrix'],
    with_cuda=True,
    extra_cuda_cflags=["-O2"],
    build_directory='./load_inline_cuda',
)
```

> **工程提示**：若直接对包含首次 JIT 编译的 `load_inline.py` 运行 `ncu python load_inline.py`，可能因驱动/子进程环境触发 `cudaGetDeviceCount()` 报错或捕获不到子进程核函数（需先完成预编译或传入 `--target-processes all`）。

### 1.4 多前端对比：Numba、Triton、`torch.compile` 与 PTX 检视

Lecture 1 同时横向对比了三种高层 GPU 核函数编写路径：

- **Numba CUDA（`numba_square.py`）**：使用 `@cuda.jit` 与 `row, col = cuda.grid(2)`，保留显式的线程级（Thread-Level）控制与 `cuda.to_device` / `copy_to_host` 管理。
- **Triton（`triton_square.py`）**：面向块级（Block-Level / Program-Level）编程，每个 `program_id(0)` 处理矩阵的一行，`BLOCK_SIZE = triton.next_power_of_2(n_cols)` 并按行宽动态调整 `num_warps`（4 / 8 / 16）。通过 `triton.testing.do_bench` 以有效带宽公式

$$
\text{BW (GB/s)} = \frac{2 \times N_{\text{elem}} \times \text{sizeof(dtype)} \times 10^{-9}}{t_{\text{ms}} \times 10^{-3}}
$$

对比 Triton、`torch.square`（eager）与 `torch.compile(torch.square)`。调试 Triton 核函数时，可启用解释器模式 `@triton.jit(interpret=True)`（或设置环境变量 `TRITON_INTERPRET=1`），此时中间变量为 `WrappedTensor`，可通过 `var_name.tensor` 检查数值。
- **偷看 `torch.compile` 生成的核函数**：运行 `TORCH_LOGS="output_code" python compile_square.py`，TorchInductor 会直接打印自动生成的 Triton 源码，是学习高性能核函数写法的“捷径”。

#### 剖析 Triton 编译生成的 PTX（`square_kernel.ptx`）

对 `triton_square.py`（输入列数 781 → `BLOCK_SIZE = 1024`，`num_warps = 4` → 128 线程/Block）编译得到的 LLVM NVPTX（`.version 8.1`, `.target sm_86`, `.maxntid 128, 1, 1`）可以看到：**128 个线程如何分工处理 1024 个元素**——每个线程展开负责 8 个元素，索引间隔为 128（512 字节）：

```ptx
mov.u32  %r25, %tid.x;
and.b32  %r26, %r25, 127;
or.b32   %r28, %r26, 128;   // tid + 128
...
or.b32   %r36, %r26, 896;   // tid + 896
// 生成 8 个全局地址 %rd1 .. %rd8（步长 512 字节）与 8 个越界谓词 %p1 .. %p15
@%p1  ld.global.b32 { %r1 }, [ %rd1 + 0 ];
@!%p1 mov.u32 %r1, %r2;     // 越界填充 other = -inf (0xff800000 = -8388608)
...
// 8 个输入寄存器 %f1..%f8 自乘得到 8 个输出寄存器 %f9..%f16
mul.f32 %f9,  %f1, %f1;
mul.f32 %f10, %f2, %f2;
mul.f32 %f11, %f3, %f3;
mul.f32 %f12, %f4, %f4;
mul.f32 %f13, %f5, %f5;
mul.f32 %f14, %f6, %f6;
mul.f32 %f15, %f7, %f7;
mul.f32 %f16, %f8, %f8;
```

### 1.5 Nsight Compute（`ncu`）实战解读

使用 `ncu --set full -o output $(which python) triton_square.py` 对 `square_kernel_0d1d234`（Grid `(1823,1,1)` × Block `(128,1,1)`）进行底层硬件计数器采样，上游 `ncu_logs`（CC 8.0 / A100）与 `triton_profile`（CC 8.9 / RTX 4090）给出了典型优化诊断：

| 指标（`square_kernel_0d1d234`） | CC 8.0 (`ncu_logs`) | CC 8.9 (`triton_profile`) | 硬件含义与优化线索 |
| :--- | :---: | :---: | :--- |
| Duration | `10.85 µs` | `11.55 µs` | 单次核函数 GPU 执行时长 |
| Memory / DRAM Throughput | `34.72% / 34.28%` | `86.10% / 86.10%` | 典型 **Memory-Bound**；4090 上已逼近带宽墙 |
| Compute (SM) Throughput | `10.24%` | `6.67%` | 算术强度极低，计算单元严重空闲 |
| Registers Per Thread | `18` | `20` | 寄存器开销小，不制约理论占用率 |
| Waves Per SM | `1.05` (1 满波 + 95 残波) | `1.19` (1 满波 + 286 残波) | **Tail Effect（尾波效应）**：残波导致尾部周期 SM 空转 |
| Theoretical vs Achieved Occupancy | `100%` vs `60.71%` | `100%` vs `73.20%` | 残波与访存停顿（Long Scoreboard Stalls）拉低实测占用率 |

> **关键结论**：`ncu` 报告明确指出两个瓶颈——① **Tail Effect（尾波效应）**，Grid 大小 1823 无法整除单波并发 Block 数，可通过填充（Padding）或增大波次缓解；② **Long Scoreboard Stalls**，表示 Warp 正在等待全局内存访存数据返回（L1/L2/DRAM 延迟），需依靠内存合并访问与共享内存复用降低延迟。

---

## Lecture 2：异构并行计算与多维线程网格（Andreas Köpf，PMPP Ch.1–3）

Lecture 2 系统梳理 PMPP 第 1–3 章，涵盖 GPU 并行架构动机、CUDA 异构编程模型、编译流程以及三个完整可执行工程样例：`vector_addition`、`rgb_to_grayscale` 与 `mean_filter`。<d-footnote>上游源码目录：<code>upstream/lecture_002/</code>（含 <code>cuda_mode_lecture2.pptx</code>、<code>vector_addition/</code>、<code>rgb_to_grayscale/</code>、<code>mean_filter/</code>）。</d-footnote>

### 2.1 功耗墙（Power Wall）、Amdahl 定律与 CUDA 模型

2003 年前后单核 CPU 主频受散热与动态功耗限制（Power Wall）停止飙升，芯片设计转向多核与高吞吐加速器。与 CPU 侧重单线程低延迟（大缓存、复杂分支预测与乱序执行）不同，GPU 将绝大部分晶体管面积分配给海量算术逻辑单元，专注于**极大规模线程的吞吐量（Throughput）**。

CUDA（Compute Unified Device Architecture）取代了早期利用 OpenGL/Direct3D 纹理渲染的 GPGPU 技巧，采用 **CPU（Host）+ GPU（Device）异构协同**模式：串行控制逻辑运行在 CPU，数据密集型并行计算卸载至 GPU。系统的理论加速比受 **Amdahl 定律**约束：

$$
\text{Speedup} = \frac{T_{\text{seq}}}{T_{\text{par}}} = \frac{1}{(1 - p) + \frac{p}{S}} < \frac{1}{1 - p}
$$

其中 $p \in [0, 1]$ 为程序可并行部分占比，$S$ 为并行部分的加速倍数。若 $p = 90\%$，即便 GPU 无限快，整体加速比也严格小于 $10\times$；深度学习等大规模数值计算中 $p > 99\%$，从而能够实现 $>100\times$ 的端到端加速。

### 2.2 CUDA 线程层级、函数修饰符与 `nvcc` 编译管线

调用一个 `__global__` 核函数时，GPU 启动一个由大量线程组成的 **Grid（线程网格）**，所有线程执行同一段代码但处理不同数据，即 **SPMD（Single Program, Multiple Data）** 模式：

- **两级线程层级**：`Grid` 由多个 `Thread Block`（线程块）组成，每个 `Thread Block` 包含最多 **1024** 个线程（同 Block 线程驻留在同一个 SM 上，可共享 Shared Memory 并进行屏障同步）。
- **四大内置 `dim3` 坐标变量**：`gridDim`（网格中 Block 维度）、`blockDim`（每 Block 线程维度）、`blockIdx`（当前 Block 坐标）、`threadIdx`（当前线程在 Block 内坐标）。
- **函数执行空间修饰符**：
  - `__global__`：由 Host 调用（或动态并行中由 Device 调用），在 Device 上启动新 Grid，返回类型必须为 `void`。
  - `__device__`：仅能由 Device 端线程调用，运行在 Device 上。
  - `__host__`：仅在 Host 上编译和调用（默认）；与 `__device__` 同时标注时会编译出 CPU 与 GPU 两份实现。
- **`nvcc` 编译流**：`nvcc` 将 CUDA C++ 中的设备代码编译为与硬件代际解耦的虚拟指令集 **PTX（Parallel Thread Execution）**，随后由 `ptxas` 或显卡驱动在加载期 JIT 编译为特定架构的原生机器码 **SASS**（可通过 `cuobjdump --dump-ptx` 与 `cuobjdump --dump-sass` 检视二进制指令）。

### 2.3 案例一：向量加法（`vector_addition.cu`）

向量加法将串行循环 `for (i = 0; i < n; ++i)` 直接替换为线程网格，每个线程负责计算单个输出元素，并必须添加边界判断 `if (i < n)` 以防止最后一个 Block 中多余线程越界读写：

```cpp
__global__ void vecAddKernel(float *A, float *B, float *C, int n) {
  int i = threadIdx.x + blockDim.x * blockIdx.x;
  if (i < n) {
    C[i] = A[i] + B[i];
  }
}

inline unsigned int cdiv(unsigned int a, unsigned int b) {
  return (a + b - 1) / b;
}
```

主机端遵循经典的 5 步内存与生命周期管理（显式分配 → HtoD 拷贝 → 启动核函数与错误检查 → DtoH 回传 → 释放显存），注意 `cudaMalloc` 需要传入二级指针 `(void **)&A_d`：

```cpp
#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    if (abort) exit(code);
  }
}

void vecAdd(float *A, float *B, float *C, int n) {
  float *A_d, *B_d, *C_d;
  size_t size = n * sizeof(float);
  cudaMalloc((void **)&A_d, size);
  cudaMalloc((void **)&B_d, size);
  cudaMalloc((void **)&C_d, size);

  cudaMemcpy(A_d, A, size, cudaMemcpyHostToDevice);
  cudaMemcpy(B_d, B, size, cudaMemcpyHostToDevice);

  const unsigned int numThreads = 256;
  unsigned int numBlocks = cdiv(n, numThreads);
  vecAddKernel<<<numBlocks, numThreads>>>(A_d, B_d, C_d, n);
  gpuErrchk(cudaPeekAtLastError());      // 检查启动配置错误
  gpuErrchk(cudaDeviceSynchronize());    // 捕获核函数异步执行错误

  cudaMemcpy(C, C_d, size, cudaMemcpyDeviceToHost);
  cudaFree(A_d); cudaFree(B_d); cudaFree(C_d);
}
```

> **工程实践**：在真实深度学习工作流中，应尽量让张量长期驻留在 GPU 显存中并连续异步发射多个核函数，避免每步来回拷贝 PCIe。

### 2.4 多维数据线性化与案例二：RGB 转灰度（`rgb_to_grayscale`）

物理内存本质上是扁平的 1D 字节数组。C/C++ 与 PyTorch 默认采用**行主序（Row-Major）**存储（二维坐标 `(row, col)` 的线性偏移为 `row * width + col`），而 Fortran/cuBLAS 常用**列主序（Column-Major）**。

在 `rgb_to_grayscale` 示例中，Python 端将 `Grace_Hopper.jpg` 转换为 HWC（高 × 宽 × 通道交错）布局 `read_image(...).permute(1, 2, 0).cuda()`。核函数使用 2D 线程块 `dim3(16, 16)`，每个像素读入相邻 3 字节 $(R, G, B)$ 并按亮度公式 $L = 0.21R + 0.71G + 0.07B$ 输出单通道灰度值：

![Lecture 2 RGB 转灰度测试图像（Grace_Hopper.jpg，HWC 交错存储布局下由 2D 线程网格逐像素计算亮度加权和）](/assets/images/lecture_002/rgb_to_grayscale/Grace_Hopper.jpg)

```cpp
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>

__global__ void rgb_to_grayscale_kernel(
    unsigned char* output, unsigned char* input, int width, int height) {
    const int channels = 3;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < width && row < height) {
        int outputOffset = row * width + col;
        int inputOffset = (row * width + col) * channels;
        unsigned char r = input[inputOffset + 0];
        unsigned char g = input[inputOffset + 1];
        unsigned char b = input[inputOffset + 2];
        output[outputOffset] = (unsigned char)(0.21f * r + 0.71f * g + 0.07f * b);
    }
}
```

主机端启动核函数时，传入了 PyTorch 当前活跃的 CUDA 流 `torch::cuda::getCurrentCUDAStream()`，并通过 `C10_CUDA_KERNEL_LAUNCH_CHECK()` 检查启动状态，确保自定义核函数正确融入 PyTorch 的异步流调度体系。

### 2.5 案例三：2D 均值模糊滤波（`mean_filter`，2D Stencil）

与逐像素点对点（Pointwise）的灰度转换不同，**均值模糊滤波（Mean Filter / Image Blur）** 属于 **2D Stencil（邻域模板）** 计算：每个线程负责写入 1 个输出像素，但需要读取以该像素为中心、半径为 `radius`（示例 `radius = 8`，即 $17 \times 17 = 289$ 像素窗口）的输入邻域，同时显式统计有效像素数以处理图像边缘边界条件。

此处输入张量保持 PyTorch 原生 **CHW（通道平面分离）** 布局 `read_image(...).contiguous().cuda()`，利用 **3D Thread Block** `dim3(16, 16, channels)`（$16 \times 16 \times 3 = 768 \le 1024$ 线程），通过 `threadIdx.z` 直接并行处理 R/G/B 三个通道：

![Lecture 2 均值模糊滤波测试图像（Grace_Hopper.jpg，CHW 平面布局下采用 3D 线程块 dim3(16,16,3) 对每个通道执行 radius=8 的 17×17 邻域平均）](/assets/images/lecture_002/mean_filter/Grace_Hopper.jpg)

```cpp
__global__ void mean_filter_kernel(
    unsigned char* output, unsigned char* input, int width, int height, int radius) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int channel = threadIdx.z;

    int baseOffset = channel * height * width;
    if (col < width && row < height) {
        int pixVal = 0;
        int pixels = 0;
        for (int blurRow = -radius; blurRow <= radius; blurRow += 1) {
            for (int blurCol = -radius; blurCol <= radius; blurCol += 1) {
                int curRow = row + blurRow;
                int curCol = col + blurCol;
                if (curRow >= 0 && curRow < height && curCol >= 0 && curCol < width) {
                    pixVal += input[baseOffset + curRow * width + curCol];
                    pixels += 1;
                }
            }
        }
        output[baseOffset + row * width + col] = (unsigned char)(pixVal / pixels);
    }
}
```

---

## Lecture 3：面向 Python 程序员的 CUDA 入门（Jeremy Howard）

Lecture 3（`upstream/lecture_003/pmpp.ipynb`）采用 fast.ai 标志性的自顶向下教学法：**先用纯 Python 模拟 CUDA 的线程块执行模型，再 1:1 翻译为 CUDA C++ 代码**，帮助熟悉 PyTorch/Python 的工程师在单 Notebook 内完成从 0 到手写 GPU 灰度化与矩阵乘法的跨越。

### 3.1 从 Python 模拟器到 CUDA 核函数的心智映射

以 `puppy.jpg`（原始分辨率 `[3, 1330, 1920]`，共 $2,553,600$ 像素，CHW 平面存储）为例，先缩放为 `img2`（`[3, 150, 216]`，$32,400$ 像素）以便在纯 Python 中验证逻辑：

![Lecture 3 测试图像 puppy.jpg（原始分辨率 3×1330×1920，用于验证从 Python 逐像素循环、Python Block 模拟器到 1D/2D CUDA 核函数的端到端灰度化加速）](/assets/images/lecture_003/puppy.jpg)

Jeremy Howard 将演进拆解为三步心智映射：

1. **基本 Python 循环 → 无返回值核函数**：CUDA 核函数不能 `return` 结果，只能修改传入的数组指针（`out[i] = ...`）。
2. **引入 Block 与 Thread 两层调度模拟**：用两重循环模拟 Grid 与 Block 映射，引入硬件约束意识——RTX 3090（Ampere GA102）拥有 **82 个 SM**，每 SM 含 **128 个 CUDA Core**（共 $10,496$ 个）、4 个第 3 代 Tensor Core、256 KiB 寄存器文件与 128 KiB L1/Shared Memory；Grid 在 `x` 维最大支持 $2^{31}-1$ 个 Block，`y/z` 维最大 $2^{16}-1$ 个 Block，单 Block 最多 1024 线程（建议取 32 的整数倍）。
3. **1:1 翻译为 CUDA C++**：

```python
# Python 模拟 CUDA Block-Thread 执行
def blk_kernel(f, blocks, threads, *args):
    for i in range(blocks):
        for j in range(threads): f(i, j, threads, *args)

def rgb2grey_bk(blockidx, threadidx, blockdim, x, out, n):
    i = blockidx * blockdim + threadidx
    if i < n: out[i] = 0.2989 * x[i] + 0.5870 * x[i + n] + 0.1140 * x[i + 2 * n]
```

对应的 CUDA 1D 与 2D 核函数（CHW 平面布局，三个通道相距 `n = h * w`）：

```cpp
// 1D 线程网格版本
__global__ void rgb_to_grayscale_kernel(unsigned char* x, unsigned char* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 0.2989 * x[i] + 0.5870 * x[i + n] + 0.1140 * x[i + 2 * n];
}

// 2D 线程网格版本（dim3 tpb(16, 16)）
__global__ void rgb_to_grayscale_2d_kernel(unsigned char* x, unsigned char* out, int w, int h) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c < w && r < h) {
        int i = r * w + c;
        int n = h * w;
        out[i] = 0.2989 * x[i] + 0.5870 * x[i + n] + 0.1140 * x[i + 2 * n];
    }
}
```

### 3.2 Notebook 调试与防错工程模板

在交互式环境中开发 CUDA 核函数，Lecture 3 总结了一套高频复用的调试与检查模板（`cuda_begin`）：

- **`os.environ['CUDA_LAUNCH_BLOCKING'] = '1'`**：强制将所有异步核函数启动变为同步执行。一旦核函数发生非法显存访问（Illegal Memory Access），堆栈错误会精准定位到触发崩溃的 Python 语句，而非延后到后续某个无关 CUDA 调用处报错。
- **`%load_ext wurlitzer`**：在 Jupyter Notebook 中捕获 C/CUDA 底层 `printf` 输出至单元标准输出。
- **输入防御宏与启动检查**：必须同时检查设备类型（`is_cuda()`）与内存连续性（`is_contiguous()`），因为直接取 `.data_ptr<T>()` 会忽略 PyTorch 张量的非连续 Stride：

```cpp
#include <torch/extension.h>
#include <stdio.h>
#include <c10/cuda/CUDAException.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)
inline unsigned int cdiv(unsigned int a, unsigned int b) { return (a + b - 1) / b; }
```

### 3.3 图像灰度化与 MNIST 矩阵乘法实测对比

在 `pmpp.ipynb` 中，接着使用 `SimpleNamespace` 构建了 2D Python 模拟器 `blk_kernel2d` 验证矩阵乘法，并翻译为朴素 2D CUDA 矩阵乘核函数 `matmul_k`（单线程计算输出矩阵的一个元素 `out[r * w + c]`）：

```cpp
__global__ void matmul_k(float* m, float* n, float* out, int h, int w, int k) {
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= h || c >= w) return;
    float o = 0;
    for (int i = 0; i < k; ++i) o += m[r * k + i] * n[i * w + c];
    out[r * w + c] = o;
}
```

Notebook 实测耗时汇总如下（使用 `torch.isclose(..., atol=1e-5).all()` 校验数值一致性）：

| 实验任务 | 数据规模 | 实现方式 | 实测耗时（Notebook 原始输出） |
| :--- | :--- | :--- | :---: |
| `puppy.jpg` RGB→Gray | `3 × 150 × 216`（$3.24\times 10^4$ 像素） | 纯 Python `for` 循环 | `881 ms` |
| `puppy.jpg` RGB→Gray | `3 × 1330 × 1920`（$2.55\times 10^6$ 像素，$79\times$ 面积） | 自定义 CUDA 核 + `.cpu()` 回传 | `547 µs`（等效像素吞吐提升 $>1.2\times 10^5\times$） |
| MNIST Matmul（小批次） | `(5, 784) @ (784, 10)` | 纯 Python 三重循环 | `538 ms` |
| MNIST Matmul（小批次） | `(5, 784) @ (784, 10)` | PyTorch 广播（CPU） | `1.22 ms` |
| MNIST Matmul（全训练集） | `(50000, 784) @ (784, 10)`（$3.92\times 10^8$ MACs） | PyTorch 广播（CPU） | `738 ms` |
| MNIST Matmul（全训练集） | `(50000, 784) @ (784, 10)` | 朴素 2D CUDA `matmul_k` + `.cpu()` | `1.18 ms`（相对 CPU 广播加速 $625\times$） |
| MNIST Matmul（全训练集） | `(50000, 784) @ (784, 10)` | PyTorch cuBLAS `(m1c @ m2c).cpu()` | `474 µs`（仍比朴素 CUDA 快 $2.5\times$） |

---

## Lecture 4：计算架构、调度与内存基础（Thomas Viehmann，PMPP Ch.4–5）

Lecture 4 深入剖析 GPU 硬件执行机制与内存层级，解释“如何让全部 SM 保持满载”以及“为何访存才是绝大多数深度学习核函数的首要瓶颈”。<d-footnote>上游材料：<code>upstream/lecture_004/cuda-mode-2024-02-03.pdf</code> 与 <code>cuda-mode-session-4.ipynb</code>。</d-footnote>

### 4.1 SM 微架构与 Warp 执行模型

以 Ampere 架构 RTX 3090（GA102，82 个 SM，共享统一 L2 Cache）为例，每个 SM 内部结构近似于 4 个并行的子处理块（Processing Blocks / Sub-partitions）：

- **Block 到 SM 的分配**：一个 Thread Block 一旦分配给某个 SM，便在其上执行至结束；程序员无法指定 Block 调度到哪个 SM 或先后顺序（Hopper+ 引入 Thread Block Clusters 例外）。GA102 每个 SM 最多驻留 **1536 个线程**（A100/H100 等数据中心架构为 2048 线程）。
- **Warp（32 线程）与算力配比**：SM 以 32 线程构成的 **Warp** 为最小调度粒度，每周期 4 个子块各可发射 1 个 Warp 的指令。每个子块含 32 个 FP32 单元（其中 16 个兼支持 INT32）与 16K 个 32-bit 寄存器（整个 SM 共 64K 个 32-bit 寄存器 = 256 KiB）。
- **消费级 GPU 的 FP64 陷阱**：GA102 每 SM 仅有 **2 个 FP64 单元**（对比 128 个 FP32，算力比 $1:64$）。若在核函数中写出 `0.2989 * in[i]` 而漏掉 `f` 后缀，C++ 会按 `double`（FP64）执行乘加再强转，触发严重降速！修正为 `0.2989f * in[i] + 0.5870f * in[i+n] + 0.1140f * in[i+2*n]` 后性能立即恢复。
- **片上统一 SRAM（128 KiB / SM）**：Shared Memory 与 L1 Cache 共享同一块 128 KiB 物理存储，其中 Shared Memory 可配置为 `0 / 8 / 16 / 32 / 64 / 100 KiB`，剩余部分（$\ge 28\ \text{KiB}$）用作 L1 Cache。

### 4.2 分支发散（Warp Divergence）的架构演进

当同一个 Warp 内的 32 个线程在 `if/else` 或变长循环上界处走向不同控制流时，即发生 **Warp Divergence**：

- **Pascal 及之前（$\le \text{sm\_6x}$）**：同一 Warp 共享单一程序计数器（PC）并维护执行掩码（Active Mask），先串行执行 `if` 分支（禁用不满足条件线程），再执行 `else` 分支，分支结束后**自动重聚合（Automatic Reconvergence）**。
- **Volta 及之后（$\ge \text{sm\_70}$）**：引入 **独立线程调度（Independent Thread Scheduling）**，每个线程拥有独立 PC，调度器按 PC 分组发射指令。优点是两个分支的全局内存加载可以交错隐藏延迟；代价是**不再保证自动重聚合**，若依赖 Warp 内同步或通信（如 Shuffle），必须显式调用 `__syncwarp()`（`__syncthreads()` 则同步整个 Block）。
- **谓词化避免发散**：类似 `valid ? x[i] : 0.0f` 的简单边界赋值通常被编译器翻译为谓词加载指令（Predicated Load），不会产生真正的控制流分叉。

### 4.3 占用率（Occupancy）与资源平衡

**占用率（Occupancy）** 定义为 SM 上实际驻留的活跃 Warp 数与硬件最大活跃 Warp 数之比。高占用率通过在不同 Warp 之间零开销上下文切换来隐藏指令与访存延迟。驻留 Block 数受四项硬件上限共同制约：

1. **线程/Warp 上限**：例如 RTX 3090 每 SM 上限 1536 线程。选择 256 线程/Block 可驻留 $1536/256 = 6$ 个 Block（100% 占用）；若选 1024 线程/Block，仅能驻留 1 个 Block（$1024/1536 = 66.7\%$），因此通常优选 $\le 512$ 的 2 的幂次作为 Block 大小。
2. **寄存器文件上限**：可通过编译参数 `--ptxas-options=-v` 查看每线程寄存器用量与共享内存用量（例如在 `cuda-mode-session-4.ipynb` 中，`rgb_to_grayscale_kernel` 仅占 14 registers，`my_gelu_kernel` 占 12 registers，`tiled_matmul_kernel` 占 36 registers 与 2048 bytes smem）。可用 `__launch_bounds__` / `C10_LAUNCH_BOUNDS` 提示编译器限制寄存器数，但若强压过度会导致 **Register Spill（寄存器溢出到 Local Memory/L1/DRAM）**，反而急剧降速。
3. **Shared Memory 上限**：例如 `TILE_SIZE = 16` 的分块矩阵乘每 Block 需 $2 \times 16^2 \times 4 = 2\ \text{KiB}$ 共享内存，在 64 KiB 配置下可容纳 32 个 Block，远高于线程数上限（6 个 Block），说明仍有充足共享内存空间扩大 Tile。
4. **单 SM 最大 Block 数上限**：可通过 `torch.cuda.get_device_properties(0)` 或 `cudaGetDeviceProperties` 在运行时查询。

### 4.4 存储层级、Roofline 模型与算子融合实测

Thomas Viehmann 给出了 PyTorch 性能排查的经验法则：只要 `nvidia-smi` 中 GPU 利用率未逼近 100%，优先排查 DataLoader/I/O 数据供给；当张量元素超过数百个时，Python 解释器与 Tensor 元数据开销通常仅占个位数百分比。真正的 GPU 执行由三部分组成：**固定启动开销**、**内存访问**与**算术计算（FLOPs）**。

得益于 Warp 级别的**延迟隐藏（Latency Hiding）**，当一个 Warp 等待 DRAM 数据返回时，SM 立即切换执行其他就绪 Warp，总时间从串行求和变为并行取大值 $T \approx \max(T_{\text{mem}}, T_{\text{comp}})$，由此导出 **Roofline 模型**——以 **算术强度（Arithmetic Intensity, FLOP/Byte）** 为横轴划分 **Memory-Bound（带宽受限）** 与 **Compute-Bound（算力受限）** 两个区域。

#### 实测 1：`rgb_to_grayscale` 的“光速下界”（Speed of Light）

对 $2048 \times 2048$ `uint8` 图像（4M 像素），每像素读 3 字节、写 1 字节（总访存 16 MB），计算 5 次 FP32 算术运算与索引运算。在 RTX 3090（~900 GB/s 带宽，35.6 TFLOP/s FP32）上：
- **理论访存下界**：$16\ \text{MB} / 900\ \text{GB/s} \approx 18\ \mu\text{s}$。
- **理论计算下界**：约 $2\ \mu\text{s}$（远小于访存时间，属极端 Memory-Bound）。
- **空核启动开销**（`my_empty_kernel`）：Profiler 中单次 `my_empty_kernel` 约 `3.0 µs`（`cudaLaunchKernel` CPU 端 `4.2 µs`；`%timeit` 含同步循环约 `15.6 µs`）。
- **实测结果**：加上 `f` 后缀后，`rgb_to_grayscale_out` 实测 **26.8 µs**（Profiler 内核耗时 `26.94 µs`），已达到理论带宽上限的 **~74%**。

#### 实测 2：算子融合（Kernel Fusion）—— Approximate GELU

Eager 模式下的 PyTorch 逐算子执行会反复执行“从 HBM 读入 → 计算一步 → 写回 HBM”的往返过程。将近似 GELU 公式

$$
\text{GELU}(x) \approx 0.5 x \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}(x + 0.044715 x^3)\right)\right)
$$

融合为单个 CUDA 核函数 `my_gelu_kernel`（仅一次读取、一次写回），在 `1024 × 1024` FP32 张量上实测如下：

```cpp
__global__ void my_gelu_kernel(float* out, float* inp, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = inp[i];
    out[i] = 0.5f * x * (1.0f + tanhf(sqrtf(2.0f / 3.141592653589793f) * (x + 0.044715f * (x * x * x))));
}
```

| GELU 实现（`1024 × 1024` FP32，RTX 3090） | 实测耗时 | 相对 Eager 加速比 |
| :--- | :---: | :---: |
| 手写 Eager PyTorch 组合算子（多次 HBM 往返） | `435 µs` | `1.0×` |
| `torch.nn.functional.gelu(x, approximate='tanh')` | `61.6 µs` | `7.1×` |
| 自定义融合 CUDA 核 `my_gelu_kernel`（12 regs） | `55.9 µs` | **`7.8×`** |

这种“读入一次、连续计算、写回一次”的算子融合机制，正是 PyTorch JIT、nvFuser、TorchInductor（Triton）乃至 **FlashAttention** 的核心加速原理。

#### 内存合并访问（Coalescing）与共享内存 Bank 冲突基础

- **内存合并访问（Memory Coalescing）**：全局 DRAM 以 32B/128B 缓存行（Sector / Cache Line）为传输粒度。让相邻 `threadIdx.x` 访问相邻且对齐的全局内存地址（即 `threadIdx.x` 绑定到行主序矩阵的最内层列索引 `c`），可将同一 Warp 的 32 次 4B 访存合并为极少数几次内存事务；反之跨步（Strided）访问会浪费大量有效带宽。
- **Shared Memory Bank Conflict**：片上共享内存被划分为 **32 个独立的 4-byte 宽存储体（Banks）**，地址 `addr` 映射到 `Bank = (addr / 4) % 32`。若同一 Warp 内多个线程同时访问同一 Bank 的**不同**地址，硬件必须将其串行化回放；若访问同一地址则触发硬件广播（Broadcast），无冲突。

### 4.5 共享内存分块矩阵乘法与双 `__syncthreads()` 原理

在 `cuda-mode-session-4.ipynb` 中，对 `1024 × 1024` FP32 矩阵乘法引入了 `TILE_SIZE = 16` 的共享内存分块（Tiling），实测耗时从朴素版的 **`934 µs`** 降至 **`707 µs`**：

```cpp
constexpr int TILE_SIZE = 16;

__global__ void tiled_matmul_kernel(float* out, float* M, float* N, int h, int w, int k) {
  __shared__ float M_tile[TILE_SIZE][TILE_SIZE];
  __shared__ float N_tile[TILE_SIZE][TILE_SIZE];

  int ir = threadIdx.y, ic = threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  int c = blockIdx.x * blockDim.x + threadIdx.x;

  float res = 0.0f;
  for (int K_tileidx = 0; K_tileidx < (k + TILE_SIZE - 1) / TILE_SIZE; K_tileidx++) {
    // threadIdx.x 沿矩阵最内层连续维度移动，保证全局内存合并访问；越界处填 0.0f
    M_tile[ir][ic] = ((r < h) && (K_tileidx * TILE_SIZE + ic < k))
                     ? M[r * k + K_tileidx * TILE_SIZE + ic] : 0.0f;
    N_tile[ir][ic] = (((K_tileidx * TILE_SIZE + ir) < k) && (c < w))
                     ? N[(K_tileidx * TILE_SIZE + ir) * w + c] : 0.0f;
    __syncthreads();  // 屏障 1：确保整个 Block 写完当前 Tile 后再开始计算（防 RAW 冒险）
    for (int idx = 0; idx < TILE_SIZE; idx++) {
       res += M_tile[ir][idx] * N_tile[idx][ic];
    }
    __syncthreads();  // 屏障 2：确保所有线程用完当前 Tile 后再覆写下一轮（防 WAR 冒险）
  }
  if ((r < h) && (c < w)) {
    out[r * w + c] = res;
  }
}
```

> **为什么不能在函数开头写 `if (r >= h || c >= w) return;`？**
> 一方面，越界线程虽然不需要写回 `out[r * w + c]`，但它们仍需协同搬运同 Block 内其他有效线程所需要的 `M_tile` / `N_tile` 数据（或填入 `0.0f`）；另一方面，CUDA 要求同一个 Block 内所有线程必须一致到达 `__syncthreads()`，部分线程提前 `return` 会导致屏障死锁（Deadlock）。

---

## Lecture 5：矩阵乘法深度演进与算术强度分析（PMPP Ch.5–6）

Lecture 5（`upstream/lecture_005/matmul_l5.ipynb`，延续 PMPP Ch.5–6 与 Umer Adil / Jeremy Howard 矩阵乘法专题）从 Python 多线程同步模拟出发，系统对比静态共享内存、动态共享内存、C++ 模板特化与 Numba 实现，并深入推导算术强度与后续**线程粗化（Thread Coarsening）**优化方向。

### 5.1 用 Python `threading.Barrier` 精确模拟 `__syncthreads()`

为了让共享内存分块中的数据同步机制完全透明，`matmul_l5.ipynb` 逐步构建了三层 Python 模拟器：
1. **`blk_kernel2d_shar`**：为每个 Block 分配一块独立的 1D 共享张量 `shared = torch.zeros(2 * tw * tw)`，切分为 `ms` 与 `ns`，按阶段 `ph` 串行先执行填充循环再执行点积循环。
2. **`run_threads`**：将填充阶段 `fill_shared_tk` 与计算阶段 `dotprod_tk` 拆分为线程回调函数，直观体现“两个阶段之间天然存在隐式屏障”。
3. **真实多线程 + `threading.Barrier`**：为每个 Block 启动 `tw * tw` 个 Python `Thread`，用 `syncb = Barrier(tpb.y * tpb.x)` 在代码中精准对应 CUDA 的两次 `__syncthreads()`：

```python
def matmul_tiled_bk(blockIdx, threadIdx, blockDim, shared, syncb, m, n, out, h, w, k, tw):
    tc, tr = threadIdx.x, threadIdx.y
    r = blockIdx.y * blockDim.y + tr
    c = blockIdx.x * blockDim.x + tc

    shar_sz = tw * tw
    ms, ns = shared[:shar_sz], shared[shar_sz:]

    p = 0.
    for ph in range(cdiv(k, tw)):
        ms[tr * tw + tc] = m[tc + ph * tw + r * k] if r < h and (ph * tw + tc) < k else 0.
        ns[tr * tw + tc] = n[(tr + ph * tw) * w + c] if c < w and (ph * tw + tr) < k else 0.
        syncb.wait()  # 对应第一个 __syncthreads()
        for i in range(tw): p += ms[tr * tw + i] * ns[tw * i + tc]
        syncb.wait()  # 对应第二个 __syncthreads()

    if (r < h and c < w): out[r * w + c] = p
```

### 5.2 动态共享内存、静态共享内存、模板特化与 Numba 对比

当共享内存尺寸需要在运行时根据目标 GPU 的 `devProp.sharedMemPerBlock` 与 `maxThreadsPerBlock` 动态决定时，CUDA 提供动态共享内存语法 `extern __shared__ float ms[];`，并在核函数启动尖括号的第三个参数传入字节数 `<<<blocks, tpb, size>>>`（其中 `ns = &ms[tw * tw]`）。

然而，在 `matmul_l5.ipynb` 对 **`(5120, 256) @ (256, 5120)`** FP32 矩阵乘法的实测中，直接将 `tw` 作为运行期参数传入的动态共享内存版反而比朴素版本更慢！原因在于：`tw` 不是编译期常量，导致内层循环 `for (int i = 0; i < tw; ++i)` **无法被编译器循环展开（Loop Unrolling）**，且共享内存二维偏移 `tr * tw + i` 产生额外的运行期整数乘法指令。

**解决之道——C++ 模板参数 + `switch` 分发（`matmul_dyn1`）**：将 `tw` 提升为编译期模板参数 `template<int tw>`，同时在主机端按运行期确定的 `TW` 分发到对应特化实例：

```cpp
template<int tw>
__global__ void matmul_k(float *m, float *n, float *out, int h, int w, int k) {
    int tc = threadIdx.x, tr = threadIdx.y;
    int r = blockIdx.y * blockDim.y + tr, c = blockIdx.x * blockDim.x + tc;
    extern __shared__ float ms[];
    float *ns = &ms[tw * tw];

    float p = 0.0f;
    for (int ph = 0; ph < cdiv(k, tw); ++ph) {
        int idx = ph * tw;
        ms[tr * tw + tc] = r < h && idx + tc < k ? m[tc + idx + r * k] : 0.0f;
        ns[tr * tw + tc] = c < w && idx + tr < k ? n[(tr + idx) * w + c] : 0.0f;
        __syncthreads();
        for (int i = 0; i < tw; ++i) p += ms[tr * tw + i] * ns[tw * i + tc];
        __syncthreads();
    }
    if (r < h && c < w) out[r * w + c] = p;
}

// 主机端按运行期计算的 TW 分发至编译期特化核函数
switch (TW) {
    case 8:  matmul_k<8><<<blocks, tpb, size>>>(...);  break;
    case 16: matmul_k<16><<<blocks, tpb, size>>>(...); break;
    case 32: matmul_k<32><<<blocks, tpb, size>>>(...); break;
}
```

五种实现（统一 `TW = 16`，测试规模 `(5120, 256) @ (256, 5120)` FP32）实测结果对比如下：

| 矩阵乘实现（`matmul_l5.ipynb`） | 共享内存策略 | `tw` 类型 | 实测耗时 | 关键性能成因 |
| :--- | :--- | :--- | :---: | :--- |
| 朴素 CUDA `matmul` | 无（仅 L1/L2 缓存） | — | `6.00 ms` | 全局访存重复率高，依赖硬件 L2 命中 |
| 动态共享内存 `matmul_dyn` | `extern __shared__` | 运行期变量 | `6.64 ms` | 无法循环展开 + 动态步长乘法开销抵消收益 |
| 静态共享内存 `matmul_static` | `__shared__ float[16][16]` | `constexpr` | **`4.34 ms`** | 编译器完全展开 16 次 FMA 循环与常量偏移 |
| 模板动态共享内存 `matmul_dyn1` | `extern __shared__` | `template<int tw>` | **`4.35 ms`** | 兼得运行时自适应 Tile 与编译期展开性能 |
| Numba `@cuda.jit` (`matmul_2d_numba`) | `cuda.shared.array(0, ...)` | 运行期变量 | `16.2 ms` | Numba 生成的边界与动态索引指令开销较高 |

### 5.3 算术强度推导：朴素 GEMM vs 共享内存分块 GEMM

考虑两个 $N \times N$ 的 FP32（4 字节/元素）方阵相乘 $C = A \times B$，总浮点运算量为 $2N^3$ FLOPs（$N^3$ 次乘法 + $N^3$ 次加法）：

1. **算法理论访存下界（理想无限缓存）**：至少读取 $A, B$ 各一次（共 $2N^2 \times 4 = 8N^2$ 字节，若计入写回 $C$ 为 $12N^2$ 字节），对应最高算术强度上限：

$$
\text{AI}_{\text{ideal}} = \frac{2N^3}{2N^2 \cdot 4} = \frac{N}{4}\ \text{FLOP/Byte}
$$

2. **朴素 CUDA GEMM（无共享内存复用）**：每个输出元素遍历长度为 $N$ 的内积，每次 FMA（2 FLOPs）需要从全局内存读取 $A$、$B$ 各 1 个 FP32（8 字节），总全局内存读取达 $2N^3 \times 4 = 8N^3$ 字节，算术强度仅为：

$$
\text{AI}_{\text{naive}} = \frac{2N^3}{8N^3} = 0.25\ \text{FLOP/Byte}
$$

3. **共享内存分块 GEMM（Tile 尺寸 $T \times T$）**：输出矩阵被划分为 $(N/T)^2$ 个 Block。每个 Block 在循环的每 1 个阶段（共 $N/T$ 个阶段）从全局内存仅加载 $A$、$B$ 各一个 $T \times T$ 分块（共 $2T^2 \times 4 = 8T^2$ 字节）至片上共享内存，并在片上执行 $2T^3$ FLOPs（每个加载进共享内存的元素被同 Block 内 $T$ 个线程复用 $T$ 次）。因此全局内存读取总量缩减为原来的 $1/T$（即 $8N^3 / T$ 字节），算术强度提升 $T$ 倍：

$$
\text{AI}_{\text{tiled}} = \frac{2T^3}{2T^2 \cdot 4} = \frac{T}{4}\ \text{FLOP/Byte}
$$

当 $T = 16$ 时，$\text{AI}_{\text{tiled}} = 4\ \text{FLOP/Byte}$；当 $T = 32$ 时，$\text{AI}_{\text{tiled}} = 8\ \text{FLOP/Byte}$。

### 5.4 迈向 PMPP Ch.6：边界处理与线程粗化（Thread Coarsening）

尽管 $T = 16$ 将算术强度提升了 $16\times$，但对比 RTX 3090 的 FP32 Roofline 拐点（Ridge Point $= 35.6\ \text{TFLOP/s} \div 0.936\ \text{TB/s} \approx 38\ \text{FLOP/Byte}$），$4\ \text{FLOP/Byte}$ 仍处于严重的 Memory-Bound 区域；同时，每次内层循环的 `ms[tr][i] * ns[i][tc]` 仍需执行两次共享内存读取（Shared Memory Bandwidth 成为次级瓶颈）。

PMPP 第 6 章进一步引入 **线程粗化（Thread Coarsening）** 打破这一限制：不再让“1 个线程只算 1 个输出元素”，而是让**每个线程在寄存器中同时累加多个输出元素**（例如沿列方向计算 `COARSE_FACTOR` 个相邻输出元素，或计算 $r_m \times r_n$ 的 2D 寄存器子块）：

- **复用全局内存与共享内存加载**：线程将 `M_tile` 的一个元素读入寄存器后，可直接与 `COARSE_FACTOR` 个不同列的 `N_tile` 元素相乘，减少重复的 `M_tile` 加载与冗余块调度；
- **隐藏同步与指令开销**：单 Block 总工作量增大，分摊了 `__syncthreads()` 同步次数与循环控制开销，但需注意平衡寄存器压力以防止发生 Register Spill（详见下一模块 Part 2 性能优化清单）。
