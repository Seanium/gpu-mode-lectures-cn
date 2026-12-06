本讲为 **GPU MODE**（原 CUDA MODE）系列课程第 1 讲，由 PyTorch 核心工程师 Mark Saroufim 主讲。全讲聚焦两大工程主线：将自定义 CUDA/Triton 内核集成到 PyTorch 程序中，以及结合 PyTorch Profiler、PTX 反汇编与 Nsight Compute（`ncu`）建立以硬件实测数据为准的性能剖析工作流。

## 1. 课程导论与第 1 讲目标

### Slide 01 · 封面：CUDA MODE 第 1 讲

![Slide 01：CUDA MODE 第 1 讲封面](/assets/slides/lecture-001/slide-01.jpg)

- **课程标题**：CUDA MODE: Lecture 1
- **主讲人**：Mark Saroufim

本讲开启 CUDA MODE 社区硬核共学系列，直接面向已有 PyTorch 工程经验的开发者，跳过冗长的理论铺垫，从零完成“内核集成—基准测试—硬件级剖析”的完整闭环。

---

### Slide 02 · 课程组织与社区资源

![Slide 02：课程组织与社区资源](/assets/slides/lecture-001/slide-02.jpg)

**课程安排（Logistics）**

- **组织与主讲人（Hosts）**：Andreas Köpf、Thomas Viehmann、Mark Saroufim
- **课程频率与形式**：每两周 1 期，围绕一个 CUDA 核心专题展开，形式包括教材章节精讲、结对编程（Pair Programming）环节或实战项目
- **目标受众**：熟悉 PyTorch、厌倦了碎片化“CUDA 教程地狱”（CUDA tutorial hell）的程序员
- **指定教材**：*Programming Massively Parallel Processors*（《大规模并行处理器编程》，简称 PMPP）
- **补充资料**：发布于社区 `resource-stream` 频道
- **交流渠道**：所有课程讨论均在社区 Discord 进行
- **课程录播**：所有场次均录屏并归档于 `https://www.youtube.com/@CUDAMODE`

---

### Slide 03 · 第 1 讲核心目标与实证原则

![Slide 03：第 1 讲核心目标与实证原则](/assets/slides/lecture-001/slide-03.jpg)

**第 1 讲目标（Goal of Lecture 1）**

1. 在 PyTorch 程序中集成一个 CUDA 内核（Integrate a CUDA kernel inside a pytorch program）
2. 学习如何对该内核进行性能剖析（Learn how to profile it）

**配套代码仓库**

- 本讲大部分源码托管于：`https://github.com/msaroufim/cudamodelecture1`

**右侧配图与核心原则**

- 配文：“I believe thing I see”（“我只相信亲眼看到的数据”）
- 画面以一位扛着木棒的原始人 Wojak 表情包自嘲式地强调 GPU 性能工程的第一铁律：不要依赖直觉、传说或二手经验猜测瓶颈，一切判断必须以 Profiler 的实测时间线和硬件性能计数器为依据。

---

## 2. PyTorch 基线测试与 Profiler 时间线剖析

### Slide 04 · 从最简单的平方算子起步

![Slide 04：从最简单的平方算子起步](/assets/slides/lecture-001/slide-04.jpg)

**代码链接**：`https://github.com/msaroufim/cudamodelecture1/blob/main/pytorch_square.py`

**标题**：Start with something simple（从简单的例子开始）

#### 右侧源码逐行还原（`pytorch_square.py` 第 9–39 行）

CUDA 内核从主机端（CPU）发射后在设备端（GPU）异步执行，因此不能直接用 Python 标准库 `time` 模块计时，必须使用 `torch.cuda.Event(enable_timing=True)` 配合预热（Warmup）和 `torch.cuda.synchronize()` 同步等待：

```python
def time_pytorch_function(func, input):
    # CUDA 是异步执行的，因此不能使用 Python 的 time 模块直接计时
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    # 预热（Warmup）
    for _ in range(5):
        func(input)

    start.record()
    func(input)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)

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
```

随后脚本分别使用 `with torch.profiler.profile() as prof:` 对 `torch.square(b)`、`square_2(b)` 与 `square_3(b)` 进行剖析并按 `cuda_time_total` 排序打印统计表。

#### 左侧终端剖析输出完整还原

三种等价平方写法在 $10000 \times 10000$ 的 FP32 张量（约 400 MB）上的实测 PyTorch Profiler 输出如下：

**1. Profiling `torch.square`**

| Name | Self CPU % | Self CPU | CPU total % | CPU total | CPU time avg | Self CUDA | Self CUDA % | CUDA total | CUDA time avg | # of Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `aten::square` | 0.58% | 20.000us | 3.34% | 115.000us | 115.000us | 17.000us | 0.48% | 3.506ms | 3.506ms | 1 |
| `aten::pow` | 2.09% | 72.000us | 2.76% | 95.000us | 95.000us | 3.480ms | 99.26% | 3.489ms | 3.489ms | 1 |
| `aten::result_type` | 0.06% | 2.000us | 0.06% | 2.000us | 2.000us | 5.000us | 0.14% | 5.000us | 5.000us | 1 |
| `aten::to` | 0.00% | 0.000us | 0.00% | 0.000us | 0.000us | 4.000us | 0.11% | 4.000us | 4.000us | 1 |
| `cudaLaunchKernel` | 0.61% | 21.000us | 0.61% | 21.000us | 21.000us | 0.000us | 0.00% | 0.000us | 0.000us | 1 |
| `cudaDeviceSynchronize` | 96.66% | 3.332ms | 96.66% | 3.332ms | 3.332ms | 0.000us | 0.00% | 0.000us | 0.000us | 1 |

- `Self CPU time total: 3.447ms`
- `Self CUDA time total: 3.506ms`

**2. Profiling `a * a`**

| Name | Self CPU % | Self CPU | CPU total % | CPU total | CPU time avg | Self CUDA | Self CUDA % | CUDA total | CUDA time avg | # of Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `aten::mul` | 0.97% | 33.000us | 1.41% | 48.000us | 48.000us | 3.455ms | 100.00% | 3.455ms | 3.455ms | 1 |
| `cudaLaunchKernel` | 0.44% | 15.000us | 0.44% | 15.000us | 15.000us | 0.000us | 0.00% | 0.000us | 0.000us | 1 |
| `cudaDeviceSynchronize` | 98.59% | 3.363ms | 98.59% | 3.363ms | 3.363ms | 0.000us | 0.00% | 0.000us | 0.000us | 1 |

- `Self CPU time total: 3.411ms`
- `Self CUDA time total: 3.455ms`

**3. Profiling `a ** 2`**

| Name | Self CPU % | Self CPU | CPU total % | CPU total | CPU time avg | Self CUDA | Self CUDA % | CUDA total | CUDA time avg | # of Calls |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `aten::pow` | 1.37% | 47.000us | 1.69% | 58.000us | 58.000us | 3.461ms | 99.74% | 3.470ms | 3.470ms | 1 |
| `aten::result_type` | 0.03% | 1.000us | 0.03% | 1.000us | 1.000us | 5.000us | 0.14% | 5.000us | 5.000us | 1 |
| `aten::to` | 0.00% | 0.000us | 0.00% | 0.000us | 0.000us | 4.000us | 0.12% | 4.000us | 4.000us | 1 |
| `cudaLaunchKernel` | 0.29% | 10.000us | 0.29% | 10.000us | 10.000us | 0.000us | 0.00% | 0.000us | 0.000us | 1 |
| `cudaDeviceSynchronize` | 98.31% | 3.378ms | 98.31% | 3.378ms | 3.378ms | 0.000us | 0.00% | 0.000us | 0.000us | 1 |

- `Self CPU time total: 3.436ms`
- `Self CUDA time total: 3.470ms`

**关键工程发现**：

- `torch.square(b)` 并非独立算子，而是转发给 `aten::pow`，并附带 `aten::result_type` 与 `aten::to` 类型推导路径，CPU 总调度耗时达 **115 μs**。
- `a * a` 直接路由到 `aten::mul`，省去幂运算分发与标量类型检查，CPU 总调度耗时降至 **48 μs**，CUDA 耗时也略优（3.455 ms 对比 3.506 ms）。
- 三个算子 96%–99% 的 CPU 时间都消耗在 Profiler 退出上下文时触发的 `cudaDeviceSynchronize` 同步等待上。

---

### Slide 05 · PyTorch Profiler 时间线与 Host-to-Device 拷贝瓶颈

![Slide 05：PyTorch Profiler 时间线与 HtoD 拷贝瓶颈](/assets/slides/lecture-001/slide-05.jpg)

**标题**：PyTorch profiler

**核心说明**

- `Memcpy HtoD (Pageable -> Device)`
  - 主机到设备的内存拷贝（Host to device copy）
  - 可分页内存（Pageable memory）位于主机端，但操作系统可以自由将其在主存（RAM）中换入换出

**代码链接**：`https://github.com/msaroufim/cudamodelecture1/blob/main/pt_profiler.py`

#### Chrome Trace 时间线截图解读

将 `pt_profiler.py` 导出的 JSON 轨迹文件加载至 Chrome Trace（`chrome://tracing` 或 Perfetto）后，图中上下三条轨道揭示了显著的性能陷阱：

1. **CPU 轨道**（`python (pid 39259): CPU` / `thread 39259 (python)`）：在 `ProfilerStep#1` 跨度内，前大半段时间被 `aten::randn` 与其底层的 `aten::normal_` 占据——因为 `torch.randn(10000, 10000).cuda()` 默认先在 CPU 上生成 400 MB 随机数；随后 `.cuda()` 触发调用链 `aten::to` → `aten::_to_copy` → `aten::copy_` → `cudaMemcpyAsync`。紧接着 `ProfilerStep#2` 再次重复 CPU 随机数生成。
2. **GPU 轨道**（`python (pid 0): GPU 0` / `stream 7`）：在 `cudaMemcpyAsync` 下方对应出现一条明显的黄褐色条块 **`Memcpy HtoD (Pageable -> Device)`**；而真正执行 `torch.square` 计算的蓝色内核条块仅在 `ProfilerStep#1` 末尾占据极窄的一小段。
3. **采集跨度轨道**（`Process Spans` / `PyTorch Profiler`）：底部青色长条标记整个 `PyTorch Profiler (0)` 采集周期。

**工程要点**：可分页主机内存无法被 GPU DMA 引擎直接零拷贝读取，驱动必须先将其拷贝至内部锁页（Pinned）缓冲区，再经 PCIe 传输至显存。工程上应直接调用 `torch.randn(10000, 10000, device='cuda')` 在 GPU 上原地生成随机张量；采集轨迹时推荐配合 `torch.profiler.schedule(wait=1, warmup=1, active=2, repeat=1)` 跳过冷启动步并导出 Chrome Trace：

```python
def trace_handler(prof):
    print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=-1))
    prof.export_chrome_trace("/tmp/test_trace_" + str(prof.step_num) + ".json")

with torch.profiler.profile(
    activities=[
        torch.profiler.ProfilerActivity.CPU,
        torch.profiler.ProfilerActivity.CUDA,
    ],
    schedule=torch.profiler.schedule(wait=1, warmup=1, active=2, repeat=1),
    on_trace_ready=trace_handler,
) as p:
    for iter in range(10):
        torch.square(torch.randn(10000, 10000).cuda())
        p.step()
```

---

### Slide 06 · 放大 Chrome Trace：揭开 `aten::square` 底层内核

![Slide 06：放大 Chrome Trace 查看 aten::square 底层内核](/assets/slides/lecture-001/slide-06.jpg)

**标题**：What can we learn?（我们能从时间线中学到什么？）

**幻灯片要点翻译**

- `aten::square` 本质上是对 `aten::pow` 的一次调用（原文：`Aten::square is a call to aten:pow`）
- 底层会启动一个名为 `native_vectorized_elementwise_kernel<4, ..>` 的 CUDA 内核
- 原文标注：“`4` 是线程块数量”（`4 is the number of blocks`）
- PyTorch 源码参考链接：`https://github.com/pytorch/pytorch/blob/main/caffe2/utils/math/elementwise.cu`

#### 局部放大时间线解读

将 Chrome Trace 放大到 `torch.square` 的发射时刻：

- **CPU 侧**：依次进入 `aten::square` → `aten::pow` → `cudaLaunchKernel`（图中因极短仅显示前三个字符 `cud`），随后跨过一段空白进入漫长的紫色长条 `cudaDeviceSynchronize`。
- **跨设备流向箭头**：从 `cudaLaunchKernel` 引出一条细线，精确关联到 GPU 轨道上紧接着开始执行的蓝色内核条：
  `void at::native::vectorized_elementwise_kernel<4, at::native::(anonymous namespace)::pow_tensor_scalar_kernel_impl<float, float>(at::TensorIteratorBase&, ...`

> **技术勘误注记**：原幻灯片将模板参数 `4` 口误写为线程块数量（number of blocks）。在 PyTorch ATen 源码（`aten/src/ATen/native/cuda/Loops.cuh`）中，`vectorized_elementwise_kernel<int vec_size, ...>` 的第一个模板参数 `4` 实际上是 **向量化宽度** `vec_size = 4`——即每个线程借助 128-bit 向量化访存指令单次读写 4 个 FP32 元素（等价于 `float4`），以充分利用显存总线带宽。

---

## 3. 使用 `load_inline` 集成自定义 C++ 与 CUDA 扩展

### Slide 07 · 自定义 C++ 扩展（`load_inline`）

![Slide 07：使用 load_inline 编写自定义 C++ 扩展](/assets/slides/lecture-001/slide-07.jpg)

**标题**：Custom cpp extensions（自定义 C++ 扩展）

**构建产物目录链接**：`https://github.com/msaroufim/cudamodelecture1/tree/main/tmp`

#### 截图源码完整还原（`hello_load_inline.py` 第 1–17 行）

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
    verbose=True
)

print(my_module.hello_world())
```

通过 `torch.utils.cpp_extension.load_inline`，开发者可以直接在 Python 脚本内联 C++ 字符串，无需编写 `setup.py` 或 `CMakeLists.txt`。若额外传入 `build_directory='./tmp'`，即可在 `./tmp` 目录中直接检查自动生成的 C++ 源文件、Ninja 构建脚本与 `.so` 共享库。

---

### Slide 08 · `load_inline` 自动代码生成（Codegen）

![Slide 08：load_inline 自动生成的 C++ 与 Pybind11 胶水代码](/assets/slides/lecture-001/slide-08.jpg)

**标题**：Codegen（代码生成）

`load_inline` 会在构建目录中自动生成如下 `main.cpp` 文件：

```cpp
#include <torch/extension.h>

std::string hello_world() {
  return "Hello World!";
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("hello_world", torch::wrap_pybind_function(hello_world), "hello_world");
}
```

**生成机制解析**

- 自动在文件头部插入 `#include <torch/extension.h>`，引入 PyTorch C++ API、ATen 张量类型与 Pybind11 头文件。
- 自动将用户传入的 `cpp_sources` 拼接到文件中。
- 根据 `functions=['hello_world']` 列表自动生成 `PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)` 宏，并通过 `torch::wrap_pybind_function` 完成 Python/C++ 绑定。
- 随后生成 `build.ninja`，调用系统 C++ 编译器按 PyTorch ABI 参数编译 `main.o` 并链接 `-lc10 -ltorch_cpu -ltorch -ltorch_python` 输出 `my_module.so`。

---

### Slide 09 · 在 PyTorch 中运行自定义 CUDA 内核

![Slide 09：在 PyTorch 中通过 load_inline 运行自定义 CUDA 内核](/assets/slides/lecture-001/slide-09.jpg)

**标题**：How to run a CUDA kernel from pytorch（如何在 PyTorch 中运行 CUDA 内核）

**代码链接**：`https://github.com/msaroufim/cudamodelecture1/blob/main/load_inline.py`

要通过 `load_inline` 运行真正的 GPU 核函数，必须将设备端 `__global__` 核函数与启动该核函数的 C++ 宿主包装函数（Host Wrapper）写入 `cuda_sources`，同时在 `cpp_sources` 中提供该宿主包装函数的前向声明，以便 Pybind11 绑定调用（Pybind11 无法直接绑定 `__global__` 设备核函数，也无法直接用 `<<<grid, block>>>` 语法从 Python 发射）：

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

a = torch.tensor([[1., 2., 3.], [4., 5., 6.]], device='cuda')
print(square_matrix_extension.square_matrix(a))
```

在底层生成目录 `./load_inline_cuda/` 中，`load_inline` 会分别产出 `main.cpp`（由 `g++` 编译为 `main.o`）和自动注入 `#include <torch/types.h>`、`#include <cuda.h>`、`#include <cuda_runtime.h>` 的 `cuda.cu`（由 `nvcc` 编译为 `cuda.cuda.o`），最终链接为 `square_matrix_extension.so`。

---

## 4. Python GPU 编程方案与性能基准：Numba、Triton 与 `torch.compile`

### Slide 10 · 使用 Numba 编写 CUDA 内核

![Slide 10：使用 Numba 编写 CUDA 内核](/assets/slides/lecture-001/slide-10.jpg)

**标题**：numba

**Gist 代码链接**：`https://gist.github.com/msaroufim/6673c9e5c0c3d58740472601eac6d4df`

除原生 CUDA C++ 外，Numba 允许开发者直接以纯 Python 语法编写 SIMT 线程级内核（底层通过 LLVM NVPTX 后端即时编译为 PTX）。上述 Gist 对应的完整示例实现如下：

```python
from numba import cuda
import numpy as np

@cuda.jit
def square_matrix_kernel(matrix, result):
    row, col = cuda.grid(2)
    if row < matrix.shape[0] and col < matrix.shape[1]:
        result[row, col] = matrix[row, col] ** 2

matrix = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
d_matrix = cuda.to_device(matrix)
d_result = cuda.device_array(matrix.shape, dtype=np.float32)

threads_per_block = (16, 16)
blocks_per_grid_x = int(np.ceil(matrix.shape[0] / threads_per_block[0]))
blocks_per_grid_y = int(np.ceil(matrix.shape[1] / threads_per_block[1]))
blocks_per_grid = (blocks_per_grid_x, blocks_per_grid_y)

square_matrix_kernel[blocks_per_grid, threads_per_block](d_matrix, d_result)
result = d_result.copy_to_host()
```

Numba 适合快速原型验证，但仍需手动管理线程坐标与边界保护；在大矩阵访存时需留意 `cuda.grid(2)` 中第一维 `x` 对应连续线程（Warp 内相邻线程），应映射到内存连续的列维度以保证合并访存。

---

### Slide 11 · 集成 Triton 内核

![Slide 11：集成 Triton 内核](/assets/slides/lecture-001/slide-11.jpg)

**标题**：Integrate a triton kernel（集成一个 Triton 内核）

#### 截图源码完整还原（`triton_square.py` 第 27–53 行，附中文注释）

```python
def square(x):
    n_rows, n_cols = x.shape
    # BLOCK_SIZE 取大于等于输入矩阵 x 列数的最小 2 的幂
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    # 另一项实用技巧：通过增大每行分配的 Warp 数量（num_warps）让编译器为每行调度更多线程
    # 在后续教程中，可以通过自动调优（auto-tune）更自然地确定该参数，无需手工编写启发式规则
    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16
    # 预分配输出张量
    y = torch.empty_like(x)
    # 启动内核：1D 启动网格十分直观，输入矩阵的每一行对应一个内核实例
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
```

与该宿主封装函数配套的块级（Block-level）Triton 设备内核定义如下（改编自 Triton 官方 Fused Softmax 教程）：

```python
@triton.jit
def square_kernel(output_ptr, input_ptr, input_row_stride, output_row_stride, n_cols, BLOCK_SIZE: tl.constexpr):
    row_idx = tl.program_id(0)
    row_start_ptr = input_ptr + row_idx * input_row_stride
    col_offsets = tl.arange(0, BLOCK_SIZE)
    input_ptrs = row_start_ptr + col_offsets
    row = tl.load(input_ptrs, mask=col_offsets < n_cols, other=-float('inf'))
    square_output = row * row
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    output_ptrs = output_row_start_ptr + col_offsets
    tl.store(output_ptrs, square_output, mask=col_offsets < n_cols)
```

---

### Slide 12 · NVIDIA A10G 上的 Triton 性能基准

![Slide 12：NVIDIA A10G 上的 Triton 与 PyTorch 原生带宽对比](/assets/slides/lecture-001/slide-12.jpg)

**标题**：Triton kernel on A10G（A10G 上的 Triton 内核）

**Gist 代码链接**：`https://gist.github.com/msaroufim/8649307ecdbb9309ced2d5106073bc0c`

#### 性能曲线图表解读

该图由 `triton.testing.perf_report` 在 **NVIDIA A10G**（理论显存带宽约 600 GB/s）上实测生成：

- **实验设定**：固定行数 $M = 4096$，数据类型为 FP32，横轴 `N` 表示列数（从 256 扫描至 12672，步长 128）；纵轴 `GB/s` 表示有效显存带宽（实线为中位数，浅色阴影带为 20%–80% 分位区间）。有效带宽按一次读取加一次写入计算：

$$\text{Bandwidth (GB/s)} = \frac{2 \times M \times N \times \text{element\_size} \times 10^{-9}}{t_{\text{ms}} \times 10^{-3}}$$

- **曲线对比**：
  - **绿色曲线 `Torch (native)`**：从 $N = 256$ 时的约 390 GB/s 快速爬升，当 $N \ge 4000$ 后稳定在 **480–485 GB/s**。
  - **蓝色曲线 `Triton`**：从约 373 GB/s 同步上升，当 $N \ge 4000$ 后稳定在 **473–476 GB/s**，与 PyTorch 高度手工调优的原生 CUDA 内核差距不到 2%。

仅凭二十余行 Python 编写的 Triton 内核，即可获得逼近原生 CUDA C++ 的显存带宽利用率。

---

### Slide 13 · 对比 `torch.compile` 性能曲线

![Slide 13：A10G 上加入 torch.compile 后的带宽对比](/assets/slides/lecture-001/slide-13.jpg)

**标题**：`torch.compile`

#### 性能曲线图表解读

在同一台 **NVIDIA A10G** 与完全相同的扫描参数（$M = 4096$，$N \in [256, 12672]$）下，图表中新增了第三条曲线：

- **绿色实线 `Torch (native)`**：保持在顶部约 **480–485 GB/s**。
- **蓝色实线 `Triton`**：手写 Triton 内核稳定在约 **473–476 GB/s**。
- **绿色虚线 `Torch (compiled)`**：即 `torch.compile(torch.square)`，其整条曲线与手写 `Triton` 几乎完全重合，在大尺寸区间同样稳定在 **475–477 GB/s**。

**原因**：`torch.compile` 的默认 GPU 后端 TorchInductor 正是将计算图直接编译生成 Triton 内核来执行，因此在单一逐元素算子上表现与手写 Triton 基本一致。

---

### Slide 14 · NVIDIA RTX 4090 上的实测结果

![Slide 14：NVIDIA RTX 4090 上的 Triton 与 PyTorch 原生带宽对比](/assets/slides/lecture-001/slide-14.jpg)

**标题**：Results on 4090（RTX 4090 实测结果）

#### 性能曲线图表解读

将同一基准测试迁移至显存带宽更高的 **NVIDIA RTX 4090**（GDDR6X 理论峰值带宽 1008 GB/s），横轴为列数 `N`（0 至 12672），纵轴为有效带宽 `GB/s`（630 至 920 GB/s）：

- **小规模区间**（$N < 2500$）：两种实现带宽均从约 675–685 GB/s 快速拉升至 ~850 GB/s，期间因网格规模较小、SM 填充波动而出现明显抖动。
- **大规模饱和区间**（$N \ge 4000$）：
  - **绿色曲线 `Torch (native)`**：稳定在 **905–912 GB/s**，达到硬件理论峰值的 **90%** 以上；
  - **蓝色曲线 `Triton`**：稳定在 **895–900 GB/s**，紧贴原生实现。

结果清晰验证了平方算子是典型的**显存带宽受限**（Memory-Bound）算子，算力远未饱和，性能上限由显存吞吐率决定。

---

### Slide 15 · 将 Block Size 固定为 1024 后的异常曲线

![Slide 15：将 Block Size 固定为 1024 导致的虚假带宽曲线](/assets/slides/lecture-001/slide-15.jpg)

**标题**：After fixing the block size to 1024（将块大小固定为 1024 之后）

#### 性能曲线图表解读与经典 Bug 复盘

图中横轴仍为列数 `N`（0 至 12672），但纵轴 `GB/s` 的量程陡然跃升至 **0–8000 GB/s**：

- **绿色曲线 `Torch (native)`**：依然平稳运行在约 **900 GB/s** 的真实物理极限附近。
- **蓝色曲线 `Triton`**：在 $N > 1024$ 之后脱离物理上限，呈近乎笔直的线性斜坡一路飙升，在 $N \approx 12672$ 时达到惊人的 **~7800 GB/s**——接近 RTX 4090 理论峰值带宽的 8 倍。

**根因剖析**：

如果开发者将 `BLOCK_SIZE` 强行硬编码为 `1024`，却没有在 `square_kernel` 内部添加沿列方向的分块循环（Loop over columns），当 $N > 1024$ 时，每个 Program 实例**只读写并计算了每行的前 1024 列**，其余 $N - 1024$ 列根本未被触碰！

由于实际执行耗时 $t_{\text{ms}}$ 在 $N > 1024$ 后保持恒定，而带宽统计公式的分子 $2 \times M \times N \times 4$ 仍随 $N$ 线性增大，最终算出了完全虚假的“超光速带宽”。这一反面教材警示所有 GPU 工程师：**任何 Benchmark 之前都必须先执行严格的数值正确性校验（如 `torch.allclose`），并且要时刻用硬件物理峰值（Roofline 上限）交叉核验测量结果。**

---

### Slide 16 · Triton 解释器调试模式

![Slide 16：Triton 解释器调试模式](/assets/slides/lecture-001/slide-16.jpg)

**标题**：Triton has a debugger now（Triton 现已支持调试器）

**幻灯片要点翻译**

- 启用方式：`triton.jit(interpret=True)`（在较新版本 Triton 中，亦可通过环境变量 `TRITON_INTERPRET=1` 启用 CPU 解释器模式）
- 调试变量查看方式：在解释模式下，内核中几乎所有变量都是 `WrappedTensor` 对象，因此在断点或 `pdb` 中应通过 `var_name.tensor` 检查实际张量内容
- 示例代码链接：`https://gist.github.com/msaroufim/f849df30687708782e0269c4b42264b1`

借助解释器模式，开发者可以直接在 Python 调试器中单步检查 `col_offsets`、掩码布尔值与中间计算结果，显著降低编写 Triton 内核时排查越界与静默数值错误（如 Slide 15 的 Bug）的门槛。

---

## 5. 深入底层代码生成：PTX 汇编与 `TORCH_LOGS="output_code"`

### Slide 17 · 查看 Triton 生成的 PTX 汇编

![Slide 17：查看 Triton 生成的 PTX 汇编指令](/assets/slides/lecture-001/slide-17.jpg)

**标题**：Look at PTX（查看 PTX 汇编）

**左侧要点翻译**

- 完整 PTX 文件链接：`https://github.com/msaroufim/cudamodelecture1/blob/main/square_kernel.ptx`
- 8 个输入寄存器各自执行自乘运算（8 registers with a self multiplication for input）
- 8 个输出寄存器保存乘法结果（8 registers for output）

**右侧 PTX 指令代码还原**

```ptx
.loc 1 19 26
mul.f32 %f9, %f1, %f1;
mul.f32 %f10, %f2, %f2;
mul.f32 %f11, %f3, %f3;
mul.f32 %f12, %f4, %f4;
mul.f32 %f13, %f5, %f5;
mul.f32 %f14, %f6, %f6;
mul.f32 %f15, %f7, %f7;
mul.f32 %f16, %f8, %f8;
```

**硬件映射原理解析**

对正确性测试张量 `x.shape = (1823, 781)` 调用 `square(x)` 时：

- `BLOCK_SIZE = next_power_of_2(781) = 1024`
- `num_warps = 4`，即每个线程块包含 $4 \times 32 = 128$ 个线程（`.maxntid 128, 1, 1`）
- 因此每个线程需要分摊 $1024 / 128 = 8$ 个元素。LLVM NVPTX 后端将这 8 次元素计算完全展开：先通过 8 条带谓词保护的 `ld.global.b32` 加载到 `%f1`–`%f8`，再执行上述 8 条 `mul.f32` 将结果写入 `%f9`–`%f16`，最后由 8 条 `st.global.b32` 写回显存。

---

### Slide 18 · “作弊技巧”：用 `torch.compile` 自动生成 Triton 内核

![Slide 18：利用 TORCH_LOGS 导出 torch.compile 自动生成的 Triton 内核](/assets/slides/lecture-001/slide-18.jpg)

**标题**：Cheat: Generate a triton kernel（“作弊技巧”：自动生成 Triton 内核）

**运行命令与调用**

```bash
TORCH_LOGS="output_code" python compile_square.py
```

脚本核心调用为 `torch.compile(torch.square)`（幻灯片原文末尾多写了一个右括号 `torch.compile(torch.square))`）。

#### 截图生成的 Triton 源码完整还原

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

**工程启示**

当不确定如何编写高效的 Triton 索引与网格划分时，先用 `TORCH_LOGS="output_code"` 观察 TorchInductor 的输出代码是极佳的学习与起手方式。对比 Slide 11 的手写按行内核可见：TorchInductor 识别出 `(1823, 781)` 内存连续后，直接将其**展平为一维数组**（`xnumel = 1823 * 781 = 1423763`），消除了每行从 781 补齐至 1024 带来的约 23.7% 无效掩码槽位。

---

## 6. Nsight Compute（`ncu`）硬件级剖析与优化边界

### Slide 19 · `ncu` 命令行与可执行优化提示

![Slide 19：Nsight Compute 命令行与可执行优化提示](/assets/slides/lecture-001/slide-19.jpg)

**标题**：ncu profiler（Nsight Compute 剖析器）

**常用命令**

```bash
# 快速终端摘要剖析
ncu python train.py

# 采集全量硬件性能计数器并输出 .ncu-rep 报告文件供 GUI 分析
ncu --set full -o output $(which python) train.py
```

**完整剖析日志链接**：`https://github.com/msaroufim/cudamodelecture1/blob/main/ncu_logs`

**可落地的优化提示（Contains actionable hints like）**

```text
OPT   This kernel grid is too small to fill the available resources on this device, resulting in only
      0.4 full waves across all SMs. Look at Launch Statistics for more details.
```

> **译文**：优化提示（OPT）——该内核的网格规模过小，不足以填满当前设备上的可用计算资源，导致在所有流多处理器（SM）上仅产生 0.4 个完整波次（Full Waves）。请查看 Launch Statistics（启动统计）部分获取更多详情。

---

### Slide 20 · Nsight Compute GUI 概览页（Summary View）

![Slide 20：Nsight Compute GUI 概览页与三大优化建议](/assets/slides/lecture-001/slide-20.jpg)

本页展示在 **NVIDIA Nsight Compute GUI** 中打开 `output.ncu-rep` 的 **Summary（概览）** 页面，采样硬件环境为 `0 - NVIDIA GeForce RTX 4090`（SM 频率 `2.08 cycle/nsecond`，计算能力 CC `8.9`，进程 `[10573] python3.10`）。

#### 顶部内核汇总表完整还原

| ID | Estimated Speedup | Function Name | Duration | Runtime Improvement (usec) | Compute Throughput (%) | Memory Throughput (%) | # Registers | Grid Size | Block Size |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | 6.59% | `distribution_elementwise_grid_stride_kernel` | 5.98 μs | 0.39 | 51.90 | 43.49 | 38 | `(768, 1, 1)` | `(256, 1, 1)` |
| `1` | **50.00%** | **`square_kernel_0d1d234`**（当前选中） | **12.38 μs** | **6.19** | **7.08** | **89.96** | **20** | `(1823, 1, 1)` | `(128, 1, 1)` |

当前选中内核 `576 - square_kernel_0d1d234` 总耗时 `12.38 usecond`（`25,830` 周期），显存吞吐率高达 **89.96%**，而计算吞吐率仅 **7.08%**，典型内存带宽受限。

#### 底部规则引擎检出的三大性能优化机会（完整译文）

1. **Tail Effect（尾效应）—— 预估上限加速：50.00%**
   - 一个线程块波次（Wave）定义为目标 GPU 上能够并行执行的最大线程块数量，取决于 SM 数量以及该内核的理论占用率。本次内核启动产生了 **1 个完整波次** 与 **1 个仅包含 286 个线程块的残余波次（Partial Wave）**。在假设所有线程块执行时间均匀的前提下，这个残余波次可能占去总运行时间的 **最高 50.0%**，而其执行期间全卡占用率仅为 **27.3%**。建议尝试以无残余波次的网格配置启动；此外，随着网格总波次数的增加，尾效应的整体影响也会随之减小。
2. **Achieved Occupancy（实测占用率）—— 预估上限加速：19.04%**
   - 理论占用率（**100.0%**）与实测占用率（**72.7%**）之间的落差，可能由内核执行期间的 Warp 调度开销或负载不均衡引起。负载不均衡既可能出现在同一线程块的不同 Warp 之间，也可能出现在同一内核的不同线程块之间。
3. **Long Scoreboard Stalls（长计分板停顿）—— 预估上限加速：19.04%**
   - 平均而言，该内核中每个 Warp 有 **99.4 个周期** 处于等待 `L1TEX`（包括 local、global、surface、texture）操作计分板数据依赖的停顿状态。需要找出产生被等待数据的指令以定位罪魁祸首。为减少等待 `L1TEX` 数据访问的周期数，应验证访存模式是否契合目标架构，尝试通过提升数据局部性（内存合并 Coalescing）或更改缓存配置来提高缓存命中率，并考虑将高频复用的数据移至共享内存（Shared Memory）。该停顿类型约占相邻两条已发射指令之间平均总间隔 **186.3 个周期** 的 **53.3%**。

---

### Slide 21 · 聚焦诊断与 CUDA vs Triton 优化控制边界

![Slide 21：聚焦 Nsight Compute 诊断与 CUDA 对比 Triton 优化控制权](/assets/slides/lecture-001/slide-21.jpg)

**标题**：Zoom in（放大聚焦）

**针对三大瓶颈的优化归属分析**

- **尾效应 + 约 70% 实测占用率**：尝试对输入做填充（Padding）或调整网格划分——**我们开发者可以控制**（`Tail effect + Achieved occupancy 70%: Try padding (We can control)`）
- **长计分板停顿**：优化内存合并（Coalescing）、使用共享内存（Shared Memory）——**由 Triton 编译器接管控制 :(**（`Long scoreboard stalls: coalesce, use shared memory (Controlled by Triton :( )`）

#### 编译器优化控制权对比表（Compiler optimizations in CUDA vs Triton）

| 底层优化维度 | CUDA | TRITON |
| :--- | :---: | :---: |
| 内存合并（Memory Coalescing） | 手动（Manual） | 自动（Automatic） |
| 共享内存管理（Shared Memory Management） | 手动（Manual） | 自动（Automatic） |
| SM 内部调度（Scheduling Within SMs） | 手动（Manual） | 自动（Automatic） |
| 跨 SM 调度（Scheduling Across SMs） | 手动（Manual） | 手动（Manual） |

这张表精准划定了 Triton 的抽象边界：Triton 将单线程块内部的合并访存、共享内存分配与 Warp 调度全部自动化，换取极高的开发效率；开发者仍握有跨 SM 调度（即 Grid 维度设计与 Program-to-Block 映射）的控制权，而一旦遇到需要精细手工编排 SM 内数据流与访存指令的极端瓶颈，则需要回到 CUDA C++。

---

### Slide 22 · Nsight Compute GUI 详情页（Details View）

![Slide 22：Nsight Compute GUI 详情页各项硬件计数器](/assets/slides/lecture-001/slide-22.jpg)

本页展示 `output.ncu-rep` 中 `square_kernel_0d1d234` 的 **Details（详情）** 视图，展开了五个核心硬件计数器分区：

#### 1. Scheduler Statistics（调度器统计）

| 指标 | 实测值 | 指标 | 实测值 |
| :--- | :---: | :--- | :---: |
| Active Warps Per Scheduler [warp] | `8.56` | No Eligible [%] | **`95.40%`** |
| Eligible Warps Per Scheduler [warp] | `0.11` | One or More Eligible [%] | `4.60%` |
| Issued Warp Per Scheduler | `0.05` | — | — |

- **规则警告 `Issue Slot Utilization`（预估局部加速 19.04%）**：每个调度器理论上每周期可发射 1 条指令，但本内核平均每 **21.7 个周期** 才发射 1 条。在每个调度器最多 12 个活跃 Warp 中，本内核平均分配了 8.56 个活跃 Warp，但每周期仅有 0.11 个处于就绪（Eligible）状态，高达 **95.40%** 的周期无指令可发，说明延迟隐藏不足。

#### 2. Warp State Statistics（Warp 状态统计）

| 指标 | 实测值 | 指标 | 实测值 |
| :--- | :---: | :--- | :---: |
| Warp Cycles Per Issued Instruction [cycle] | `186.27` | Avg. Active Threads Per Warp | `32` |
| Warp Cycles Per Executed Instruction [cycle] | `194.84` | Avg. Not Predicated Off Threads Per Warp | `30.66` |

- **规则警告 `Long Scoreboard Stalls`（预估加速 19.04%）**：平均每个 Warp 有 **99.4 个周期** 停顿在等待 `L1TEX` 访存数据返回，占两条已发射指令总间隔（186.3 周期）的 **53.3%**。
- `Avg. Not Predicated Off Threads Per Warp = 30.66`（小于 32）印证了 `n_cols = 781` 补齐到 `BLOCK_SIZE = 1024` 后存在被谓词掩码屏蔽的无效线程槽位。

#### 3. Instruction Statistics（指令统计）

| 指标 | 实测值 | 指标 | 实测值 |
| :--- | :---: | :--- | :---: |
| Executed Instructions [inst] | `488,564` | Avg. Executed Instructions Per Scheduler [inst] | `954.23` |
| Issued Instructions [inst] | `511,042` | Avg. Issued Instructions Per Scheduler [inst] | `998.13` |

- **规则提示 `FP32 Non-Fused Instructions`（预估加速 0.73%）**：执行了 0 条融合指令和 58,336 条非融合 FP32 指令（因平方仅含乘法，不存在可融合为 FMA 的加法操作）。

#### 4. Launch Statistics（启动统计）与高亮尾效应

| 指标 | 实测值 | 指标 | 实测值 |
| :--- | :---: | :--- | :---: |
| Grid Size | `1,823` | Function Cache Configuration | `CachePreferNone` |
| Registers Per Thread [register/thread] | `20` | Static Shared Memory Per Block [byte/block] | `0` |
| Block Size | `128` | Dynamic Shared Memory Per Block [byte/block] | `0` |
| Threads [thread] | `233,344` | Driver Shared Memory Per Block [Kbyte/block] | `1.02` |
| Waves Per SM | **`1.19`** | Shared Memory Configuration Size [Kbyte] | `32.77` |

- 底部蓝色高亮行给出 **Tail Effect（预估加速 50.00%）** 的核心诊断指标：`launch__waves_per_multiprocessor = 1.18685`，优化指导为 *Decrease the number of partial waves (the fractional part of the number of waves)*（减小波次数的小数部分，消除残余尾波次）。

#### 5. Occupancy（占用率）

- `Theoretical Occupancy [%]`: `100`；`Theoretical Active Warps per SM [warp]`: `48`
- `Block Limit Registers [block]`: `21`；`Block Limit Shared Mem [block]`: `32`

---

### Slide 23 · Nsight Compute 源码与 SASS 指令热点关联（Source & SASS View）

![Slide 23：Nsight Compute 源码与 SASS 机器指令逐行热点关联](/assets/slides/lecture-001/slide-23.jpg)

本页展示 Nsight Compute 的 **Source and SASS** 双栏联动视图：左侧为 Python 级 `triton_square.py` 源码及逐行硬件采样统计，右侧为 `square_kernel_0d1d234` 对应的底层 GPU 机器汇编（SASS）与指令级停顿热点。

#### 左侧：`triton_square.py` 逐行硬件采样数据完整还原

| 源码行 | Live Registers | Warp Stall Sampling (All Samples) | Instructions Executed | Address Space | Access Operation | Access Size | L2 Theoretical Sectors Global Excessive |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `def square_kernel(...)` | 1 | 0.91% | 1.49% | — | — | — | — |
| `row_idx = tl.program_id(0)` | 5 | — | 1.49% | — | — | — | — |
| `row_start_ptr = input_ptr + row_idx * input_row_stride` | 8 | 0.15% | 5.97% | — | — | — | — |
| `col_offsets = tl.arange(0, BLOCK_SIZE)` | 10 | 1.96% | 13.43% | — | — | — | — |
| `input_ptrs = row_start_ptr + col_offsets` | 10 | — | 1.49% | — | — | — | — |
| `row = tl.load(input_ptrs, mask=col_offsets < n_cols, other=-float('inf'))` | **14** | **53.25%** | **44.78%** | `Global(Y)` | `Load(8)` | `32(8)` | **`50.00%`** |
| `square_output = row * row`（高亮选中行） | **13** | **4.23%** | **11.94%** | — | — | — | — |
| `output_row_start_ptr = output_ptr + row_idx * output_row_stride` | 14 | 0.04% | 4.48% | — | — | — | — |
| `output_ptrs = output_row_start_ptr + col_offsets` | 13 | 0.15% | 1.49% | — | — | — | — |
| `tl.store(output_ptrs, square_output, mask=col_offsets < n_cols)` | **12** | **36.29%** | **13.43%** | `Global(Y)` | `Store(Y)` | `32(8)` | **`50.00%`** |

#### 右侧：`square_kernel_0d1d234` SASS 关键指令与停顿归因

- **8 条全局显存加载指令**（第 20 行及第 32–38 行）：连续发射 8 条带谓词保护的 32 位加载 `@!P0..@!P6 LDG.E R8..R15, [R4.64+offset]`（偏移量按 `0x200` 即 512 字节递增）。由于 `LDG.E` 本身是非阻塞的，这些发射指令自身仅记录极低采样占比（0.09%–0.63%）。
- **消费者指令集中触发长计分板停顿**（第 43 行与第 47–52 行）：随后的条件选择指令 `SEL R8, R8, 0xff800000, !P0`（其中 `0xff800000` 为 IEEE 754 单精度 `-inf`，对应 `other=-float('inf')`）是第一条读取 `LDG.E` 目标寄存器 `R8` 的消费者指令，因此单独承受了高达 **`29.34%`** 的 Warp Stall Sampling；其余 7 条 `SEL` 指令（第 47–52 行与第 59 行）分别处理 `R9`–`R15`，其中第 49 行 `SEL R10, R10, 0xff800000` 占 `6.99%`、第 48 行占 `3.53%`、第 47 行占 `1.49%`。
- **8 条 FP32 乘法计算指令**（第 44 行、第 53–58 行）：对应 `square_output = row * row` 的 `FMUL` 指令（如 `FMUL R7, R8, R8`、`FMUL R10, R9, R9`、`FMUL R9, R10, R10`、`FMUL R11, R11, R11`、`FMUL R12, R12, R12`、`FMUL R13, R13, R13`），绝大部分几乎零停顿（仅个别指令因寄存器就绪略微等待，整体停顿占比仅 `4.23%`）。
- **8 条全局显存写回指令**（第 45 行、第 60 行起）：`@!P0 STG.E [R2.64+offset], R*` 将结果写回显存，首条 `STG.E` 占 `6.72%` 采样停顿，整行 `tl.store` 合计占 `36.29%` 停顿。

**硬件级实证结论**：在 `square_kernel` 中，合计 **89.54%**（53.25% + 36.29%）的 Warp 停顿全部消耗在全局显存加载与写回上，真正的浮点计算仅占 **4.23%**；同时，由于矩阵列数 `781` 未对齐显存扇区边界且单线程跨步访问带来额外 L2 扇区传输，`tl.load` 与 `tl.store` 均出现了 **`50.00%`** 的 L2 多余扇区开销（`L2 Theoretical Sectors Global Excessive`）。这为后续讲次深入学习内存合并、向量化访存、共享内存分块与算子融合（参见 [第 2 讲](../lecture-002/)）提供了直接的硬件级动机。
