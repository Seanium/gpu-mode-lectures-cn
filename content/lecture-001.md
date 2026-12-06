本讲是 **GPU MODE（原 CUDA MODE）** 系列课程的开篇第 1 讲，由 PyTorch 核心工程师 **Mark Saroufim** 主讲。全讲围绕两条核心主线展开：**将自定义 CUDA 内核无缝集成到 PyTorch 程序中**，以及**使用多层次性能剖析工具（PyTorch Profiler、Nsight Systems、Nsight Compute）建立以实测数据为准的 GPU 优化方法论**。本文完整忠实呈现全部 23 页原版幻灯片内容，并逐行收录官方仓库 [`msaroufim/cudamodelecture1`](https://github.com/msaroufim/cudamodelecture1) 中的核心脚本、编译产物（`main.cpp`、`cuda.cu`、`build.ninja`、`square_kernel.ptx`）以及真实硬件剖析日志（`ncu_logs`、`triton_profile`）。

## 1. 课程组织与第 1 讲目标（Slides 1–3）

### 课程基本信息（Slide 2: Logistics）

- **主讲与组织者（Hosts）**：Andreas Köpf、Thomas Viehmann、Mark Saroufim
- **课程节奏**：每两周 1 讲，围绕一个 CUDA 核心专题展开，形式涵盖教材章节精讲、结对编程（Pair Programming）或工程实战项目
- **目标受众**：已经熟悉 PyTorch、厌倦了碎片化 "CUDA Tutorial Hell" 的开发者与系统工程师
- **核心教材**：*Programming Massively Parallel Processors*（PMPP，第 4 版）
- **社区与录播**：资料发布于 Discord `resource-stream` 频道，所有讨论在 Discord 进行，课程录播归档于 `https://www.youtube.com/@CUDAMODE`

### 第 1 讲核心目标（Slide 3: Goal of Lecture 1）

1. **在 PyTorch 程序中集成一个 CUDA 内核**（覆盖原生 C++/CUDA 扩展 `load_inline`、Numba、Triton 与 `torch.compile`）
2. **学习如何对 GPU 内核进行系统化性能剖析（Profiling）**
3. **代码仓库**：`https://github.com/msaroufim/cudamodelecture1`
4. **核心工程原则（"I believe thing I see"）**：一切性能判断必须以 Profiler 实测证据为依据，而非凭直觉猜测。

---

## 2. 从最简单的算子起步：`torch.square`、`a * a` 与 `a ** 2`（Slides 4–6）

### 2.1 GPU 计时与三种平方写法对比（Slide 4 & `pytorch_square.py`）

为了剥离复杂模型干扰，课程从最基础的逐元素平方算子出发，对比 PyTorch 中三种等价写法：`torch.square(a)`、`a * a` 与 `a ** 2`。由于 CUDA 内核在主机端（Host）是**异步发射（Asynchronous Launch）**的，直接使用 Python `time.time()` 只能测得 CPU 入队耗时，必须使用 `torch.cuda.Event(enable_timing=True)` 配合预热（Warmup）和 `torch.cuda.synchronize()`。

以下为官方脚本 `pytorch_square.py` 的完整逐字源码及技术注释：

```python
import torch

a = torch.tensor([1., 2., 3.])

print(torch.square(a))
print(a ** 2)
print(a * a)

def time_pytorch_function(func, input):
    # CUDA 是异步执行的，因此不能使用 Python 的 time 模块直接计时
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # 预热（Warmup）：消除 CUDA 上下文初始化、缓存分配器冷启动与时钟升频影响
    for _ in range(5):
        func(input)

    start.record()       # 在当前 CUDA Stream 中插入起始时间戳事件
    func(input)          # 异步向 GPU 提交内核
    end.record()         # 在当前 CUDA Stream 中插入结束时间戳事件
    torch.cuda.synchronize()  # 阻塞 CPU，直到 GPU 完成该 Stream 上的所有任务
    return start.elapsed_time(end)  # 返回毫秒（ms）级精确 GPU 执行时长

# 在 CPU 上创建 10000x10000 的 FP32 随机张量（约 400 MB）并拷贝至 GPU
b = torch.randn(10000, 10000).cuda()

def square_2(a):
    return a * a

def square_3(a):
    return a ** 2

time_pytorch_function(torch.square, b)
time_pytorch_function(square_2, b)
time_pytorch_function(square_3, b)

print("=============")
print("Profiling torch.square")
print("=============")

# 使用 PyTorch Profiler 分别剖析三种平方实现
with torch.profiler.profile() as prof:
    torch.square(b)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

print("=============")
print("Profiling a * a")
print("=============")

with torch.profiler.profile() as prof:
    square_2(b)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

print("=============")
print("Profiling a ** 2")
print("=============")

with torch.profiler.profile() as prof:
    square_3(b)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

Slide 4 展示了上述脚本在终端输出的完整 PyTorch Profiler 表格，精准揭示了三种写法在 ATen 分发层与底层 CUDA 执行上的细微差异：

| 测试算子 | 关键算子 / API 调用链 | Self CPU | CPU Total | Self CUDA | CUDA Total | 汇总（Self CPU / Self CUDA） |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`torch.square(b)`** | `aten::square` → `aten::pow` → `aten::result_type` → `aten::to` → `cudaLaunchKernel` → `cudaDeviceSynchronize` | `aten::square`: 20.0 μs<br>`aten::pow`: 72.0 μs<br>`cudaLaunchKernel`: 15.0 μs<br>`cudaDeviceSynchronize`: 3.332 ms (96.66%) | `aten::square`: 115.0 μs<br>`aten::pow`: 95.0 μs | `aten::square`: 17.0 μs<br>`aten::pow`: 3.480 ms (99.26%) | `aten::square`: 3.506 ms<br>`aten::pow`: 3.489 ms | Self CPU: **3.447 ms**<br>Self CUDA: **3.506 ms** |
| **`a * a`** | `aten::mul` → `cudaLaunchKernel` → `cudaDeviceSynchronize` | `aten::mul`: 33.0 μs<br>`cudaLaunchKernel`: 15.0 μs<br>`cudaDeviceSynchronize`: 3.363 ms (98.59%) | `aten::mul`: 48.0 μs | `aten::mul`: 3.455 ms (100.00%) | `aten::mul`: 3.455 ms | Self CPU: **3.411 ms**<br>Self CUDA: **3.455 ms** |
| **`a ** 2`** | `aten::pow` → `aten::result_type` → `aten::to` → `cudaLaunchKernel` → `cudaDeviceSynchronize` | `aten::pow`: 47.0 μs<br>`cudaLaunchKernel`: 10.0 μs<br>`cudaDeviceSynchronize`: 3.378 ms (98.31%) | `aten::pow`: 58.0 μs | `aten::pow`: 3.461 ms (99.74%) | `aten::pow`: 3.470 ms | Self CPU: **3.436 ms**<br>Self CUDA: **3.470 ms** |

**关键观察**：
1. `torch.square(b)` 在 ATen 层并非独立内核，而是转发调用 `aten::pow`，并触发 `aten::result_type` 与 `aten::to` 的标量类型推导路径，CPU 总调度开销为 **115 μs**；
2. `a * a` 直接进入 `aten::mul`，绕过了 `aten::square` / `aten::pow` / `aten::result_type` 链路，CPU 总调度开销降至 **48 μs**，CUDA 耗时也略微领先（**3.455 ms** vs **3.506 ms**）；
3. 三者的 CPU 时间绝大部分（96.66%–98.59%）都消耗在 `with torch.profiler.profile()` 退出时隐式触发的 `cudaDeviceSynchronize` 上，等待 GPU 完成 $10^8$ 个 FP32 元素的读写。

---

### 2.2 PyTorch Profiler 调度器与 Chrome Trace 分析（Slide 5–6 & `pt_profiler.py`）

为了生成可视化时间线（Chrome Trace，可在 `chrome://tracing` 或 Perfetto UI 中打开）并跳过冷启动步骤，官方脚本 `pt_profiler.py` 演示了带 `schedule` 的标准剖析配置：

```python
import torch
from torch.profiler import profile, record_function, ProfilerActivity


# ## 默认剖析写法（无 warmup / skip）
# with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
#     for _ in range(10):
#         a = torch.square(torch.randn(10000, 10000).cuda())

# prof.export_chrome_trace("trace.json")


## 带 warmup 与 skip 的标准剖析调度（参考 https://pytorch.org/docs/stable/profiler.html）

# 自定义 trace_handler：每次一个 active 周期结束时自动打印表格并导出 JSON 轨迹
def trace_handler(prof):
    print(prof.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=-1))
    prof.export_chrome_trace("/tmp/test_trace_" + str(prof.step_num) + ".json")

with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],

    # wait=1, warmup=1, active=2, repeat=1 的含义：
    # 第 1 步（iter=0）跳过（wait）；
    # 第 2 步（iter=1）预热（warmup）；
    # 第 3、4 步（iter=2, 3）正式采集（active）；
    # 随后触发 on_trace_ready 回调并导出轨迹文件
    schedule=torch.profiler.schedule(
        wait=1,
        warmup=1,
        active=2,
        repeat=1),
    on_trace_ready=trace_handler
    # 若需导入 TensorBoard，可替换为：
    # on_trace_ready=torch.profiler.tensorboard_trace_handler('./log')
    ) as p:
        for iter in range(10):
            torch.square(torch.randn(10000, 10000).cuda())
            # 显式通知 Profiler 当前迭代步结束，推进状态机
            p.step()
```

同时，仓库还提供了用于配合 Nsight Systems（`nsys`）运行的最小化脚本 `nsys_square.py`（后半段保留了 PyTorch Profiler 的导出片段作为对照）：

```python
# https://dev-discuss.pytorch.org/t/using-nsight-systems-to-profile-gpu-workload/59/2
import torch
from torch.profiler import profile, record_function, ProfilerActivity
def main():
    for _ in range(100):
        a = torch.square(torch.randn(10000, 10000).cuda())

if __name__ == "__main__":
    main()


with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    model(inputs)

prof.export_chrome_trace("trace.json")
```

#### 从 Chrome Trace 中看到的两个关键硬件真相（Slides 5–6）

1. **Slide 5 — `Memcpy HtoD (Pageable -> Device)` 陷阱**：
   在 `pt_profiler.py` 导出的时间线中，`ProfilerStep#1` 的绝大部分时间并不是 GPU 计算，而是：
   - CPU 线程耗时极长地执行 `aten::randn` → `aten::normal_`（因为 `torch.randn(10000, 10000)` 默认在 **Host CPU 内存**上生成 400 MB 随机数）；
   - 随后 `.cuda()` 触发 `aten::to` → `aten::_to_copy` → `aten::copy_` → `cudaMemcpyAsync`，在 GPU `stream 7` 上呈现为一条显眼的 **`Memcpy HtoD (Pageable -> Device)`**；
   - **Pageable Memory（可分页内存）**：位于主机 RAM 中、允许操作系统自由换出/换入虚拟页的内存区域。GPU DMA 引擎无法直接对可分页内存执行零拷贝传输，驱动必须先将数据拷贝到内部的锁页（Pinned）暂存缓冲区，再经 PCIe 传至显存；
   - 真正执行 `torch.square` 的蓝色 GPU 内核条在整条时间线上仅仅占据末尾极小的一段！工程上应直接写成 `torch.randn(10000, 10000, device='cuda')` 在 GPU 上原地生成随机张量。

2. **Slide 6 — 放大观察 `aten::square` 的底层 CUDA 内核**：
   将 Chrome Trace 放大到 `torch.square` 的发射时刻，可以清晰追踪到跨设备调用关系：
   - CPU 侧依次进入 `aten::square` → `aten::pow` → `cudaLaunchKernel`，随后进入漫长的 `cudaDeviceSynchronize` 等待；
   - 从 `cudaLaunchKernel` 射出一条关联箭头指向 GPU `stream 7` 上的实际核函数：
     `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase&, ...)>`
   - 课件指向 PyTorch 源码参考路径：`https://github.com/pytorch/pytorch/blob/main/caffe2/utils/math/elementwise.cu`。
   - **原课件勘误注记**：Slide 6 文字写到 *"4 is the number of blocks"*。需要特别勘误的是，在 PyTorch ATen 源码（`aten/src/ATen/native/cuda/Loops.cuh`）中，`vectorized_elementwise_kernel<int vec_size, ...>` 的第一个模板参数 `4` 实际上是**向量化宽度 `vec_size = 4`**（即每个线程通过 128-bit 向量化指令一次读写 4 个 `float` 元素，等价于 `float4` 访存），而非线程块数量（Grid Size）。

---

## 3. 使用 `load_inline` 在 PyTorch 中集成自定义 C++ 与 CUDA 扩展（Slides 7–9）

PyTorch 的 `torch.utils.cpp_extension.load_inline` 允许开发者直接把 C++ / CUDA 源码字符串嵌入 Python 脚本中，在运行时自动完成 Pybind11 胶水代码生成、Ninja 构建脚本生成、`g++`/`nvcc` 编译与 `.so` 动态库加载，无需手动编写复杂的 `setup.py` 或 `CMakeLists.txt`。

### 3.1 最小 C++ 扩展示例与自动代码生成（Slides 7–8 & `hello_load_inline.py`）

官方脚本 `hello_load_inline.py` 源码：

```python
import torch
from torch.utils.cpp_extension import load_inline

cpp_source = """
std::string hello_world() {
  return "Hello World!";
}
"""

my_module = load_inline(
    name='my_module',
    cpp_sources=[cpp_source],
    functions=['hello_world'],
    verbose=True,
    build_directory='./tmp'
)

print(my_module.hello_world())
```

指定 `build_directory='./tmp'` 后，我们可以直接查看 `load_inline` 自动生成的底层文件（Slide 8: Codegen）。

自动生成的 `tmp/main.cpp`：

```cpp
#include <torch/extension.h>

std::string hello_world() {
  return "Hello World!";
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("hello_world", torch::wrap_pybind_function(hello_world), "hello_world");
}
```

自动生成的 `tmp/build.ninja`（揭示了 PyTorch C++ 扩展的实际编译参数、头文件搜索路径、ABI 标志 `-D_GLIBCXX_USE_CXX11_ABI=0` 以及链接的共享库 `-lc10 -ltorch_cpu -ltorch -ltorch_python`）：

```ninja
ninja_required_version = 1.3
cxx = c++

cflags = -DTORCH_EXTENSION_NAME=my_module -DTORCH_API_INCLUDE_EXTENSION_H -DPYBIND11_COMPILER_TYPE=\"_gcc\" -DPYBIND11_STDLIB=\"_libstdcpp\" -DPYBIND11_BUILD_ABI=\"_cxxabi1011\" -isystem /opt/conda/envs/cudamode/lib/python3.10/site-packages/torch/include -isystem /opt/conda/envs/cudamode/lib/python3.10/site-packages/torch/include/torch/csrc/api/include -isystem /opt/conda/envs/cudamode/lib/python3.10/site-packages/torch/include/TH -isystem /opt/conda/envs/cudamode/lib/python3.10/site-packages/torch/include/THC -isystem /opt/conda/envs/cudamode/include/python3.10 -D_GLIBCXX_USE_CXX11_ABI=0 -fPIC -std=c++17
post_cflags = 
cuda_dlink_post_cflags = 
ldflags = -shared -L/opt/conda/envs/cudamode/lib/python3.10/site-packages/torch/lib -lc10 -ltorch_cpu -ltorch -ltorch_python

rule compile
  command = $cxx -MMD -MF $out.d $cflags -c $in -o $out $post_cflags
  depfile = $out.d
  deps = gcc

rule link
  command = $cxx $in $ldflags -o $out

build main.o: compile /home/ubuntu/cudamode/cudamodelecture1/tmp/main.cpp
build my_module.so: link main.o

default my_module.so
```

---

### 3.2 在 PyTorch 中运行自定义 CUDA 内核（Slide 9 & `load_inline.py`）

要运行真正的 GPU 内核，只需将 CUDA 核函数（`__global__`）与启动该核函数的 C++ 宿主封装函数（Host Wrapper）放入 `cuda_sources`，同时在 `cpp_sources` 中提供该宿主封装函数的前向声明，以便 `main.cpp` 生成 Pybind11 绑定。

以下为官方脚本 `load_inline.py` 的完整逐字源码（含实测运行输出与文末记录的 `ncu` 交互报错日志）：

```python
# Look at this test for inspiration
# https://github.com/pytorch/pytorch/blob/main/test/test_cpp_extensions_jit.py

import torch
from torch.utils.cpp_extension import load_inline

# 定义 CUDA 内核与 C++ 宿主包装函数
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

# 仅需在 cpp_sources 中声明宿主函数原型，供 Pybind11 绑定使用
cpp_source = "torch::Tensor square_matrix(torch::Tensor matrix);"

# 将 CUDA 内核实时编译并加载为 PyTorch 扩展模块
square_matrix_extension = load_inline(
    name='square_matrix_extension',
    cpp_sources=cpp_source,
    cuda_sources=cuda_source,
    functions=['square_matrix'],
    with_cuda=True,
    extra_cuda_cflags=["-O2"],
    build_directory='./load_inline_cuda',
    # extra_cuda_cflags=['--expt-relaxed-constexpr']
)

a = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device='cuda')
print(square_matrix_extension.square_matrix(a))

# 运行输出：
# (cudamode) ubuntu@ip-172-31-9-217:~/cudamode/cudamodelecture1$ python load_inline.py 
# tensor([[ 1.,  4.,  9.],
#         [16., 25., 36.]], device='cuda:0')


## No great interaction with ncu（脚本末尾记录的 ncu 环境冲突日志）

# (cudamode) ubuntu@ip-172-31-9-217:~/cudamode/cudamodelecture1$ ncu python load_inline.py 
# ==PROF== Connected to process 55916 (/opt/conda/envs/cudamode/bin/python3.10)
# UserWarning: CUDA initialization: Unexpected error from cudaGetDeviceCount()... Error 36: API call is not supported in the installed CUDA driver
# No CUDA runtime is found, using CUDA_HOME='/usr/local/cuda'
# RuntimeError: Unexpected error from cudaGetDeviceCount()... Error 36: API call is not supported in the installed CUDA driver
# ==ERROR== The application returned an error code (1).
# ==WARNING== No kernels were profiled.
# ==WARNING== Profiling kernels launched by child processes requires the --target-processes all option.
```

检查 `./load_inline_cuda/` 目录中的自动生成产物，可以清晰看到 `load_inline` 如何将 C++ 绑定与 NVCC 设备编译分离并在链接阶段合并：

**1. 自动生成的 `load_inline_cuda/main.cpp`（由 `g++` 编译为 `main.o`）**：

```cpp
#include <torch/extension.h>
torch::Tensor square_matrix(torch::Tensor matrix);
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def("square_matrix", torch::wrap_pybind_function(square_matrix), "square_matrix");
}
```

**2. 自动生成的 `load_inline_cuda/cuda.cu`（由 `nvcc` 编译为 `cuda.cuda.o`，自动注入三个必需头文件）**：

```cuda
#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>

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
```

**3. 自动生成的 `load_inline_cuda/build.ninja` 关键编译规则**：

```ninja
nvcc = /usr/local/cuda/bin/nvcc
cuda_cflags = ... -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
  -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ \
  --expt-relaxed-constexpr -gencode=arch=compute_86,code=compute_86 \
  -gencode=arch=compute_86,code=sm_86 --compiler-options '-fPIC' -std=c++17
ldflags = -shared -L/.../torch/lib -lc10 -lc10_cuda -ltorch_cpu -ltorch_cuda -ltorch -ltorch_python -L/usr/local/cuda/lib64 -lcudart

build main.o: compile .../load_inline_cuda/main.cpp
build cuda.cuda.o: cuda_compile .../load_inline_cuda/cuda.cu
build square_matrix_extension.so: link main.o cuda.cuda.o
```

> **仓库补充对照（`main.py` 常见错误示例）**：仓库中还留存了一份实验草稿 `main.py`，试图直接把 `__global__ void square_kernel(...)` 传给 `functions=['square_kernel']` 并从 Python 直接传递 `blocks_per_grid` 与 `threads_per_block`：
>
> ```python
> cuda_kernel = """
> extern "C" __global__
> void square_kernel(const float* __restrict__ input, float* __restrict__ output, int size) {
>     const int index = blockIdx.x * blockDim.x + threadIdx.x;
>     if (index < size) {
>         output[index] = input[index] * input[index];
>     }
> }
> """
>
> import torch
> import torch.utils.cpp_extension
>
> device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
> module = torch.utils.cpp_extension.load_inline(
>     name='square',
>     cpp_sources='',
>     cuda_sources=cuda_kernel,
>     functions=['square_kernel']
> )
>
> def square(input):
>     output = torch.empty_like(input)
>     threads_per_block = 1024
>     blocks_per_grid = (input.numel() + (threads_per_block - 1)) // threads_per_block
>     module.square_kernel(blocks_per_grid, threads_per_block, input, output, input.numel())
>     return output
>
> input_tensor = torch.randn(100, device=device)
> output_tensor = square(input_tensor)
> ```
>
> 该草稿展示了初学者（及早期 LLM 生成代码）的典型误区：**Pybind11 无法直接绑定 `__global__` 设备核函数**（`main.cpp` 中既没有函数声明，也不能用普通 C++ 函数指针语法调用需要 `<<<grid, block>>>` 启动配置的内核，也不能直接把 `torch::Tensor` 映射为 `float*`）。正确做法必须像 `load_inline.py` 那样编写一个接受 `torch::Tensor` 的 C++ 宿主封装函数。

---

## 4. Python GPU 编程方案对比：Numba、Triton 与 `torch.compile`（Slides 10–16）

### 4.1 Numba CUDA 实现（Slide 10 & `numba_square.py`）

如果希望纯用 Python 语法编写 SIMT 线程级 CUDA 内核，Numba 提供了 `@cuda.jit` 装饰器（底层经 LLVM NVPTX 后端编译为 PTX）：

```python
from numba import cuda

# CUDA 内核：直接操作二维线程坐标
@cuda.jit
def square_matrix_kernel(matrix, result):
    # 计算每个线程对应的全局行、列索引
    row, col = cuda.grid(2)

    # 边界保护，防止越界访问
    if row < matrix.shape[0] and col < matrix.shape[1]:
        # 执行平方运算
        result[row, col] = matrix[row, col] ** 2

# 使用示例
import numpy as np

# 创建样本矩阵（Host 端 NumPy 数组）
matrix = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)

# 在设备端分配显存并拷贝输入数据
d_matrix = cuda.to_device(matrix)
d_result = cuda.device_array(matrix.shape, dtype=np.float32)

# 配置线程块与网格维度（16x16 线程块）
threads_per_block = (16, 16)
blocks_per_grid_x = int(np.ceil(matrix.shape[0] / threads_per_block[0]))
blocks_per_grid_y = int(np.ceil(matrix.shape[1] / threads_per_block[1]))
blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)

# 启动内核
square_matrix_kernel[blocks_per_grid, threads_per_block](d_matrix, d_result)

# 将结果拷回主机端
result = d_result.copy_to_host()

# 打印结果
print(matrix)
print(result)
```

> **技术细节注记**：上述 `numba_square.py` 第 26–27 行中 `cuda.grid(2)` 返回的 `(row, col)` 分别对应 `(x, y)` 维度，因此在计算网格维度时 `blocks_per_grid_x` 按 `shape[0]`（行数）、`blocks_per_grid_y` 按 `shape[1]`（列数）配置，与 CUDA C++ 习惯中将 `x` 映射为列、`y` 映射为行的惯例相反——在编写大矩阵内核时需注意内存合并访问方向（让相邻 `threadIdx.x` 访问相邻列元素）。

---

### 4.2 Triton 内核集成与带宽基准测试（Slide 11 & `triton_square.py`）

Triton 采用**块级编程模型（Block-level / Tile-based Programming）**：程序员编写针对整个数据块（Program Instance）的向量化操作，由 Triton 编译器自动负责线程映射、内存合并与片上缓存管理。官方脚本 `triton_square.py` 改编自 Triton 官方 Fused Softmax 教程，完整逐字源码如下：

```python
# Adapted straight from https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
import triton
import triton.language as tl
import torch

# 若 @triton.jit(interpret=True) 不可用，可通过环境变量启用解释器调试模式
# import os
# os.environ["TRITON_INTERPRET"] = "1"

@triton.jit
def square_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    # 矩阵各行相互独立，沿行维度并行启动 Program
    row_idx = tl.program_id(0)
    # stride 表示在内存中前进 1 行所需的指针步长（元素数）
    row_start_ptr = input_ptr + row_idx * input_row_stride
    # BLOCK_SIZE 取大于等于 n_cols 的最小 2 的幂，使单个 Block 处理一整行
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    # 使用掩码将整行加载到片上存储（因 BLOCK_SIZE 可能大于 n_cols）
    row = tl.load(input_ptrs, mask=col_offsets < n_cols, other=-float('inf'))

    square_output = row * row
    
    # 将结果写回全局显存（DRAM）
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, square_output, mask=col_offsets < n_cols)


def square(x):
    n_rows, n_cols = x.shape
    # 取大于等于列数 n_cols 的最小 2 的幂作为 BLOCK_SIZE
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    # 启发式策略：当行宽增大时，提高每个 Block 分配的 Warp 数（num_warps）
    # 后续可通过 @triton.autotune 自动搜索最优配置
    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16
    # 预分配输出张量
    y = torch.empty_like(x)
    # 发射内核：1D Grid，每行对应 1 个 Triton Program 实例
    square_kernel[(n_rows, )](
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_cols,
        num_warps=num_warps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return y


# 正确性验证（使用非 2 的幂的素数/不规则尺寸 1823 x 781 测试掩码逻辑）
torch.manual_seed(0)
x = torch.randn(1823, 781, device='cuda')
y_triton = square(x)
y_torch = torch.square(x)
assert torch.allclose(y_triton, y_torch), (y_triton, y_torch)

@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['N'],  # 横轴参数名
        x_vals=[128 * i for i in range(2, 100)],  # 列数 N 从 256 扫描至 12672
        line_arg='provider',  # 曲线分组参数
        line_vals=[
            'triton',
            'torch-native',
            'torch-compile'
        ],
        line_names=[
            "Triton",
            "Torch (native)",
            "Torch (compiled)"
        ],
        styles=[('blue', '-'), ('green', '-'), ('green', '--')],
        ylabel="GB/s",  # 纵轴：有效显存带宽（GB/s）
        plot_name="square() performance",
        args={'M': 4096},  # 固定行数 M = 4096
    ))
def benchmark(M, N, provider):
    x = torch.randn(M, N, device='cuda', dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'torch-native':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch.square(x), quantiles=quantiles)
    if provider == 'triton':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: square(x), quantiles=quantiles)
    if provider == 'torch-compile':
        ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch.compile(torch.square)(x), quantiles=quantiles)
    # 有效显存带宽 = (读 1 次 + 写 1 次) * 元素数 * 字节数 / 耗时
    gbps = lambda ms: 2 * x.nelement() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gbps(ms), gbps(max_ms), gbps(min_ms)


benchmark.run(show_plots=True, print_data=True, save_path='.')
```

---

### 4.3 A10G 与 RTX 4090 带宽实测曲线及经典 Benchmark Bug（Slides 12–15）

课件连续展示四张实测有效带宽曲线（固定 $M=4096$，列数 $N \in [256, 12672]$，FP32）：

| 幻灯片 | 硬件平台与实验设定 | 实测带宽结果 | 核心工程解读 |
| :--- | :--- | :--- | :--- |
| **Slide 12** | **NVIDIA A10G**（理论峰值带宽 ~600 GB/s）<br>Triton vs Torch (native) | `Torch (native)` 在 $N \ge 4000$ 后稳定在 **~480–485 GB/s**；<br>手写 `Triton` 稳定在 **~475 GB/s**（略低约 1.5%–2%） | 仅需 20 行 Python 编写的 Triton 内核即可逼近 PyTorch 高度手工优化的 CUDA C++ 逐元素内核 |
| **Slide 13** | **NVIDIA A10G**<br>加入 `torch.compile(torch.square)` | `Torch (compiled)` 虚线几乎与手写 `Triton` 重合（**~476 GB/s**） | `torch.compile` 的 TorchInductor 后端正是直接生成 Triton 代码执行 |
| **Slide 14** | **NVIDIA RTX 4090**（GDDR6X 理论峰值 ~1008 GB/s）<br>Triton vs Torch (native) | `Torch (native)` 达到 **~905–912 GB/s**（峰值带宽 90%）；<br>`Triton` 达到 **~895–900 GB/s** | `square` 是典型的**显存带宽受限（Memory-Bound）**算子，两种实现都已接近物理硬件极限 |
| **Slide 15** | **RTX 4090 — "After fixing the block size to 1024"** | `Torch (native)` 仍平直在 ~900 GB/s，而 `Triton` 曲线随 $N$ 线性飙升至 **~8000 GB/s**！ | **经典反面教材（静默正确性 Bug）**：把 `BLOCK_SIZE` 硬编码固定为 `1024` 却没有在内核中增加沿列分块循环，导致当 $N > 1024$ 时，内核**只计算了每行的前 1024 列**（耗时恒定），但带宽公式仍按完整 $M \times N$ 计算，制造出超过 4090 物理带宽极限 8 倍的虚假成绩！ |

---

### 4.4 Triton 解释器调试模式（Slide 16）

早期编写 Triton 内核的最大痛点是无法使用 Python 调试器。Slide 16 指出 Triton 已支持 CPU 解释器模式：
- 启用方式：`@triton.jit(interpret=True)`（在新版本 Triton 中可通过环境变量 `os.environ["TRITON_INTERPRET"] = "1"` 开启）；
- 调试技巧：解释模式下几乎所有内核变量都是 `WrappedTensor` 对象，在 `pdb` / IDE 断点中查看真实张量数值时应检查 **`var_name.tensor`**；
- 示例参考：`https://gist.github.com/msaroufim/f849df30687708782e0269c4b42264b1`。

---

## 5. 深入编译器底层输出：PTX 汇编与 `TORCH_LOGS="output_code"`（Slides 17–18）

### 5.1 解读 Triton 生成的 PTX 汇编（Slide 17 & `square_kernel.ptx`）

对 `x.shape = (1823, 781)` 调用 `square(x)` 时，`BLOCK_SIZE = next_power_of_2(781) = 1024`，`num_warps = 4`（即每线程块 $4 \times 32 = 128$ 个线程）。因此**每个线程需要循环展开处理 $1024 / 128 = 8$ 个元素**。

以下为仓库中 `square_kernel.ptx` 完整的内核指令主体（第 1–149 行，略去文末第 150–358 行的 DWARF `.debug_*` 字节表），并附逐段硬件注释：

```ptx
//
// Generated by LLVM NVPTX Back-End
//

.version 8.1
.target sm_86
.address_size 64

.visible .entry square_kernel_0d1d234(
	.param .u64 square_kernel_0d1d234_param_0,  // output_ptr
	.param .u64 square_kernel_0d1d234_param_1,  // input_ptr
	.param .u32 square_kernel_0d1d234_param_2,  // input_row_stride (= 781)
	.param .u32 square_kernel_0d1d234_param_3,  // output_row_stride (= 781)
	.param .u32 square_kernel_0d1d234_param_4   // n_cols (= 781)
)
.maxntid 128, 1, 1                              // 固定每 Block 128 线程（4 Warps）
{
	.reg .pred 	%p<25>;   // 谓词寄存器（用于 mask=col_offsets < n_cols 掩码）
	.reg .b32 	%r<40>;   // 32 位通用/整数寄存器
	.reg .f32 	%f<17>;   // 16 个 FP32 浮点寄存器（%f1..%f8 输入，%f9..%f16 输出）
	.reg .b64 	%rd<24>;  // 64 位地址指针寄存器

	// 1. 加载内核参数，计算当前线程负责的 8 个列索引（间隔 128）
	ld.param.u64 	%rd17, [square_kernel_0d1d234_param_0];
	ld.param.u64 	%rd18, [square_kernel_0d1d234_param_1];
	mov.u32 	%r25, %tid.x;
	and.b32  	%r26, %r25, 127;            // col_0 = tid.x & 127
	ld.param.u32 	%r27, [square_kernel_0d1d234_param_2];
	or.b32  	%r28, %r26, 128;            // col_1 = col_0 + 128
	ld.param.u32 	%r29, [square_kernel_0d1d234_param_3];
	or.b32  	%r30, %r26, 256;            // col_2 = col_0 + 256
	ld.param.u32 	%r31, [square_kernel_0d1d234_param_4];
	or.b32  	%r32, %r26, 384;            // col_3 = col_0 + 384
	or.b32  	%r33, %r26, 512;            // col_4 = col_0 + 512
	or.b32  	%r34, %r26, 640;            // col_5 = col_0 + 640
	or.b32  	%r35, %r26, 768;            // col_6 = col_0 + 768
	or.b32  	%r36, %r26, 896;            // col_7 = col_0 + 896

	// 2. 计算行起始地址 input_ptr + (ctaid.x * input_row_stride) * 4 及 8 个元素地址（步长 512 字节）
	mov.u32 	%r37, %ctaid.x;
	mul.lo.s32 	%r38, %r37, %r27;
	mul.wide.s32 	%rd19, %r38, 4;
	add.s64 	%rd20, %rd18, %rd19;
	mul.wide.u32 	%rd21, %r26, 4;
	add.s64 	%rd1, %rd20, %rd21;
	add.s64 	%rd2, %rd1, 512;
	add.s64 	%rd3, %rd1, 1024;
	add.s64 	%rd4, %rd1, 1536;
	add.s64 	%rd5, %rd1, 2048;
	add.s64 	%rd6, %rd1, 2560;
	add.s64 	%rd7, %rd1, 3072;
	add.s64 	%rd8, %rd1, 3584;

	// 3. 生成 8 个边界掩码谓词 %p1, %p3, ..., %p15 (col_k < n_cols)
	setp.lt.s32 	%p1, %r26, %r31;
	setp.lt.s32 	%p3, %r28, %r31;
	setp.lt.s32 	%p5, %r30, %r31;
	setp.lt.s32 	%p7, %r32, %r31;
	setp.lt.s32 	%p9, %r33, %r31;
	setp.lt.s32 	%p11, %r34, %r31;
	setp.lt.s32 	%p13, %r35, %r31;
	setp.lt.s32 	%p15, %r36, %r31;
	mov.u32 	%r2, -8388608;              // 0xFF800000 = IEEE 754 FP32 的 -inf（来自 other=-float('inf')）

	// 4. 带谓词保护的 8 次全局内存加载 -> 存入 %f1..%f8
	mov.u32 %r1, 0x0;
	@%p1 ld.global.b32 { %r1 }, [ %rd1 + 0 ];
	@!%p1 mov.u32 %r1, %r2;
	mov.b32 	%f1, %r1;
	// ...（%rd2..%rd7 对应加载到 %f2..%f7，指令模式完全一致）...
	mov.u32 %r15, 0x0;
	@%p15 ld.global.b32 { %r15 }, [ %rd8 + 0 ];
	@!%p15 mov.u32 %r15, %r2;
	mov.b32 	%f8, %r15;

	// 5. Slide 17 核心计算：8 个输入寄存器自乘 -> 存入 8 个输出寄存器 %f9..%f16
	.loc	1 19 26
	mul.f32 	%f9, %f1, %f1;
	mul.f32 	%f10, %f2, %f2;
	mul.f32 	%f11, %f3, %f3;
	mul.f32 	%f12, %f4, %f4;
	mul.f32 	%f13, %f5, %f5;
	mul.f32 	%f14, %f6, %f6;
	mul.f32 	%f15, %f7, %f7;
	mul.f32 	%f16, %f8, %f8;

	// 6. 计算输出行地址并执行带谓词保护的 8 次全局内存写回
	mul.lo.s32 	%r39, %r37, %r29;
	mul.wide.s32 	%rd22, %r39, 4;
	add.s64 	%rd23, %rd17, %rd22;
	add.s64 	%rd9, %rd23, %rd21;
	add.s64 	%rd10, %rd9, 512;
	// ...（%rd11..%rd16 每次递增 512 字节）...
	mov.b32 	%r17, %f9;
	@%p1 st.global.b32 [ %rd9 + 0 ], { %r17 };
	// ...（%f10..%f15 对应写回 %rd10..%rd15）...
	mov.b32 	%r24, %f16;
	@%p15 st.global.b32 [ %rd16 + 0 ], { %r24 };
	ret;
}
```

Slide 17 特别高亮了第 104–112 行的 8 条 `mul.f32` 指令：**8 个输入寄存器自乘（`%f1`–`%f8`），结果写入 8 个输出寄存器（`%f9`–`%f16`）**。

---

### 5.2 "作弊技巧"：用 `torch.compile` 自动生成 Triton 内核（Slide 18）

当你不确定如何高效组织 Triton 网格与索引时，可以通过环境变量直接打印 TorchInductor 为 `torch.compile(torch.square)` 自动生成的 Triton 代码：

```bash
TORCH_LOGS="output_code" python compile_square.py
```

Slide 18 展示了 `torch.compile(torch.square)` 针对形状 `(1823, 781)`（总元素数 `1823 * 781 = 1423763`）自动生成的 Triton 源码：

```python
import triton
import triton.language as tl
from torch._inductor.ir import ReductionHint
from torch._inductor.ir import TileHint
from torch._inductor.triton_heuristics import AutotuneHint, pointwise
from torch._inductor.utils import instance_descriptor
from torch._inductor import triton_helpers

@pointwise(size_hints=[2097152], filename=__file__, meta={'signature': {0: '*fp32', 1: '*fp32', 2: ...}})
@triton.jit
def triton_(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1423763
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tmp0 * tmp0
    tl.store(out_ptr0 + (x0), tmp1, xmask)
```

与手写按行分块的 `triton_square.py` 不同，TorchInductor 自动识别出连续内存布局，直接将二维张量**展平（Flatten）为一维数组**处理，避免了每行尾部由 `781 → 1024` 填充产生的 23.7% 无效掩码槽位。

---

## 6. Nsight Compute（`ncu`）硬件级剖析与 CUDA vs Triton 权衡（Slides 19–23）

### 6.1 `ncu` 命令行与可执行优化建议（Slide 19 & `ncu_logs` / `triton_profile`）

基础采集与完整报告导出命令：

```bash
# 快速终端摘要剖析
ncu python train.py

# 采集全量硬件计数器并保存为 .ncu-rep 文件，供 Nsight Compute GUI 深度分析
ncu --set full -o output $(which python) train.py
```

`ncu` 会自动基于硬件性能计数器触发规则引擎，输出具体的 `OPT`（优化提示）建议。例如在仓库的 `ncu_logs`（采集于 NVIDIA A100，CC 8.0）末尾，`torch.allclose` 触发的归约内核 `reduce_kernel`（Grid `174` × Block `512`）触发了 Slide 19 引用的经典提示：

```text
OPT   This kernel grid is too small to fill the available resources on this device,
      resulting in only 0.4 full waves across all SMs. Look at Launch Statistics for more details.
```

下表汇总了仓库中两份真实 `ncu` 剖析日志（`ncu_logs` 于 A100 CC 8.0，`triton_profile` 与 Slide 20/22 于 RTX 4090 CC 8.9）对 `triton_square.py` 关键核函数的核心实测指标：

| 内核名称与平台 | Grid × Block | Duration | Memory / DRAM SOL | Compute SOL | Regs/Thread | Waves/SM | Theoretical / Achieved Occupancy | 核心 `ncu` 诊断 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `square_kernel_0d1d234`<br>（**RTX 4090, CC 8.9**, `triton_profile`） | `(1823,1,1)` × `(128,1,1)` | **11.55 μs** | **86.10%** / 86.10% | 6.67% | 20 | **1.19** | 100% / **73.20%** | 1 个满波次 + 286 Block 尾波次（Tail Effect 预估加速 50%）；高带宽受限 |
| `square_kernel_0d1d234`<br>（**RTX 4090 GUI**, Slides 20/22） | `(1823,1,1)` × `(128,1,1)` | **12.38 μs** | **89.96%** | 7.08% | 20 | **1.19** | 100% / **72.7%** | Tail Effect (50%)、Achieved Occupancy (19.04%)、Long Scoreboard Stalls (99.4 cycles, 53.3%) |
| `square_kernel_0d1d234`<br>（**A100, CC 8.0**, `ncu_logs`） | `(1823,1,1)` × `(128,1,1)` | **10.85 μs** | 34.72% / 34.28% | 10.24% | 18 | **1.05** | 100% / **60.71%** | 1 个满波次 + 95 Block 尾波次；A100 高带宽（1.5–2 TB/s）下小张量受尾效应与延迟拖累明显 |
| `vectorized_elementwise_kernel<4, pow>`<br>（**A100, CC 8.0**, `ncu_logs`） | `(2781,1,1)` × `(128,1,1)` | **8.80 μs** | 41.88% / 41.88% | 5.87% | 16 | **1.61** | 100% / **64.12%** | 1 个满波次 + 1053 Block 尾波次，整体耗时比手写 Triton 短约 19% |
| `reduce_kernel<512>`<br>（**A100, CC 8.0**, `ncu_logs`） | `(1,174,1)` × `(512,1,1)` | **13.02 μs** | 7.91% / 7.91% | 20.67% | 32 | **0.40** | 100% / **39.18%** | Grid 过小，仅占满 0.4 个波次（Slide 19 重点展示案例） |

---

### 6.2 Nsight Compute GUI 深度解剖：调度停顿与 Source/SASS 关联（Slides 20–23）

#### 1. 三大性能瓶颈（Slides 20 & 22）

在 RTX 4090 上用 Nsight Compute GUI 打开 `output.ncu-rep` 的 **Summary** 与 **Details** 视图，可以看到 `square_kernel_0d1d234` 的微观执行状态：

- **Tail Effect（尾效应，预估上限加速 50.00%）**：`launch__waves_per_multiprocessor = 1.18685`（约 1.19 个波次），包含 1 个满波次和 286 个线程块的残余尾波次；尾波次执行期间全卡仅有约 27.3% 的 SM 处于活跃状态，理论上可占去总运行时间高达 50%。
- **Achieved Occupancy（实测占用率，预估加速 19.04%）**：理论占用率 100.0%（48 Active Warps/SM），实测仅 72.7%，主要由尾效应期间的跨 SM 负载不均与调度开销导致。
- **Issue Slot Utilization & Long Scoreboard Stalls（长计分板停顿，预估加速 19.04%）**：
  - 每个 Warp Scheduler 平均维护 **8.56** 个活跃 Warp（上限 12），但每周期仅有 **0.11** 个就绪（Eligible）Warp，实际每周期发射指令仅 **0.05** 条（平均每 21.7 周期才发射 1 条指令，**95.40%** 的周期处于 No Eligible 状态）；
  - 平均两条已发射指令间隔 **186.27** 个 Warp 周期，其中 **99.4** 个周期（占比 **53.3%**）完全停顿在 **Long Scoreboard Stalls**——即等待 `L1TEX` 全局显存加载指令返回数据。

#### 2. CUDA 与 Triton 的控制边界权衡（Slide 21: Zoom in）

针对上述三项诊断，Slide 21 总结了 Triton 程序员能控制与不能控制的边界：
- **Tail Effect + Achieved Occupancy ~70%**：可以通过**调整张量 Padding 或改变 Grid 划分策略**来优化（**开发者可控**）；
- **Long Scoreboard Stalls**：通常需要优化内存合并（Coalescing）或引入共享内存（Shared Memory），但在 Triton 中这部分由编译器接管（**Controlled by Triton :(**）。

Slide 21 给出了经典的 **CUDA vs Triton 编译器优化控制权对比表**：

| 底层优化维度 | CUDA | Triton |
| :--- | :---: | :---: |
| **内存合并（Memory Coalescing）** | 手动（Manual） | 自动（Automatic） |
| **共享内存管理（Shared Memory Management）** | 手动（Manual） | 自动（Automatic） |
| **SM 内部调度（Scheduling Within SMs）** | 手动（Manual） | 自动（Automatic） |
| **跨 SM 调度（Scheduling Across SMs）** | 手动（Manual） | 手动（Manual） |

#### 3. Source 与 SASS 逐行热点映射（Slide 23）

Slide 23 展示了 Nsight Compute 的 **Source & SASS** 双栏视图，将 `triton_square.py` 每一行 Python 源码精确关联到 GPU 硬件机器指令（SASS）及采样停顿占比：

| `triton_square.py` 源码行 | Live Regs | Warp Stall Sampling 占比 | 执行指令占比 | 关键 SASS 指令与访存异常 |
| :--- | :---: | :---: | :---: | :--- |
| `row = tl.load(input_ptrs, mask=col_offsets < n_cols, other=-float('inf'))` | 14 | **53.25%** | **44.78%** | 连续发射 8 条 32 位全局加载 `@!P0 LDG.E R8..R15, [R4.64+offset]` 与 `SEL R*, R*, 0xff800000`；**L2 Theoretical Sectors Global Excessive = 50.00%** |
| `square_output = row * row` | 13 | 4.23% | 11.94% | 8 条 FP32 乘法指令 `FMUL R7, R12, R12` 等，几乎无停顿 |
| `tl.store(output_ptrs, square_output, mask=col_offsets < n_cols)` | 12 | **36.29%** | 13.43% | 8 条全局写回 `@!P0 STG.E [R2.64+offset], R*`；同样存在 **L2 Theoretical Sectors Global Excessive = 50.00%** |

该视图以硬件级铁证收尾：在 `square_kernel` 中，将近 **90%** 的 Warp 停顿周期（53.25% + 36.29%）全部消耗在 `tl.load` 与 `tl.store` 的显存访存指令上，而真正做平方计算的 `FMUL` 仅占 4.23% 停顿——这为后续讲次学习内存合并、向量化加载、算子融合（Kernel Fusion）与分块计算（Tiling）奠定了最直接的动机。
