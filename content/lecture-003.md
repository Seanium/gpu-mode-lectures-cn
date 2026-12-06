本讲由 fast.ai 联合创始人 **Jeremy Howard** 主讲，是 GPU MODE（早期 CUDA MODE）课程体系中面向 Python 程序员最经典的 CUDA 编程入门实战课（对应上游仓库 [`upstream/lecture_003/pmpp.ipynb`](https://github.com/gpu-mode/lectures/blob/main/lecture_003/pmpp.ipynb) 与测试图像 [`puppy.jpg`](https://github.com/gpu-mode/lectures/blob/main/lecture_003/puppy.jpg)）。全讲以经典教材 *Programming Massively Parallel Processors*（PMPP）前三章为蓝本，沿着**“纯 Python 循环 → Python 模拟一维核函数 → Python 模拟 Block/Thread 层次核函数 → PyTorch `load_inline` 集成 C++/CUDA 核函数 → 二维网格矩阵乘法（Matmul）与三维/二维图像核函数”**的渐进路线，用同一套测试数据完整演示如何从零写出可运行的 CUDA 内核并与 PyTorch 原生实现进行数值验证和性能对比。

> **实验硬件与运行基准说明**：原始 Notebook 在单卡 **NVIDIA RTX 3090**（Ampere `GA102` 架构、82 个 SM、10,496 个 CUDA Cores、CUDA 12.1、Python 3.11）上运行。下文完整保留了原始 `pmpp.ipynb` 中的全部代码单元（逐字忠实保留）以及每个单元在实测中的张量形状、数值校验与计时输出。

---

## 1. 环境初始化与图像数据加载（Setup）

本节在 Python / Jupyter（或 Colab）环境中导入 `torch`、`torchvision` 与 `torch.utils.cpp_extension.load_inline`，读取 RGB 示例图像 `puppy.jpg`，并定义适用于 `CHW` / `HW` 张量的图像显示辅助函数 `show_img`。

```python
import torch, os, math
import torchvision as tv
import torchvision.transforms.functional as tvf
from torchvision import io
import matplotlib.pyplot as plt
from torch.utils.cpp_extension import load_inline
```

通过 `torchvision.io.read_image` 读取上游测试图片 `puppy.jpg`。PyTorch 视觉模块返回的图像张量采用 **CHW（通道 × 高度 × 宽度）平面布局**，数据类型为无符号 8 位整数 `torch.uint8`（像素值范围 $[0, 255]$）：

```python
img = io.read_image('puppy.jpg')
print(img.shape)
img[:2,:3,:4]
```

运行输出：

```text
torch.Size([3, 1330, 1920])
tensor([[[225, 225, 225, 225],
         [225, 225, 225, 225],
         [225, 225, 225, 225]],

        [[228, 228, 228, 228],
         [228, 228, 228, 228],
         [228, 228, 228, 228]]], dtype=torch.uint8)
```

![Lecture 3 上游测试图像 puppy.jpg（原始分辨率 1330×1920，3 通道 uint8 CHW 张量，共 2,553,600 个像素）](/assets/images/l003_puppy.jpg)

由于 `matplotlib.pyplot.imshow` 期望输入为 `HWC` 格式且位于 CPU 内存中，这里编写了辅助函数 `show_img`，在输入为 3 维张量时执行 `permute(1, 2, 0)` 并在渲染前调用 `.cpu()`：

```python
def show_img(x, figsize=(4,3), **kwargs):
    plt.figure(figsize=figsize)
    plt.axis('off')
    if len(x.shape)==3: x = x.permute(1,2,0)  # CHW -> HWC
    plt.imshow(x.cpu(), **kwargs)
```

为了在后续纯 Python 循环版本中避免等待过长时间，先使用 `tvf.resize` 将图像短边缩放至 150 像素，得到尺寸为 $(3, 150, 216)$、总计 $h \times w = 32,400$ 个像素的小图 `img2`（后续 CUDA 版本将直接处理原始 $1330 \times 1920 = 2,553,600$ 像素的大图）：

```python
img2 = tvf.resize(img, 150, antialias=True)
ch,h,w = img2.shape
ch,h,w,h*w
```

输出为 `(3, 150, 216, 32400)`。随后调用 `show_img(img2)` 可视化缩放后的彩色图像：

```python
show_img(img2)
```

---

## 2. RGB 转灰度图（RGB -> Grey）渐进式实现

图像灰度化遵循标准的 ITU-R BT.601 亮度加权公式：

$$Y_i = 0.2989 \cdot R_i + 0.5870 \cdot G_i + 0.1140 \cdot B_i$$

由于 PyTorch 张量采用 `CHW` 平面（Planar）存储，将形状为 $(3, h, w)$ 的张量展平为一维数组后，设单通道像素总数 $n = h \times w$，则第 $i$ 个像素的三个颜色通道分别位于线性索引 $i$（R 通道）、$i + n$（G 通道）与 $i + 2n$（B 通道）。

### 2.1 基础纯 Python 循环（Basic Python）

最直观的写法是在单个 `for` 循环中逐像素计算灰度值并写入预先分配的 `res` 张量：

```python
def rgb2grey_py(x):
    c,h,w = x.shape
    n = h*w
    x = x.flatten()
    res = torch.empty(n, dtype=x.dtype, device=x.device)
    for i in range(n): res[i] = 0.2989*x[i] + 0.5870*x[i+n] + 0.1140*x[i+2*n]
    return res.view(h,w)
```

在缩放后的小图 `img2`（仅 $32,400$ 像素）上进行计时测试：

```python
%%time
img_g = rgb2grey_py(img2)
```

实测耗时：

```text
CPU times: user 881 ms, sys: 0 ns, total: 881 ms
Wall time: 881 ms
```

显示灰度化结果验证正确性：

```python
show_img(img_g, cmap='gray')
```

仅 3.24 万个像素就需要 **881 ms**（平均每个像素耗时约 $27.2\ \mu\text{s}$），如果直接跑在原始 255 万像素的大图上将耗时近 70 秒。

### 2.2 Python 模拟核函数（Python Kernel）

迈向 GPU 编程的第一步是建立**“核函数（Kernel）只描述单个线程的工作”**的心智模型。我们把外层循环抽离为一个模拟调度器 `run_kernel`，它负责将同一个函数 `f` 调度执行 `times` 次，每次传入唯一的线程编号 `i`：

```python
def run_kernel(f, times, *args):
    for i in range(times): f(i, *args)
```

> **重要约束（Notebook 原文提示）**：`NB: A kernel can not return anything. It can only change contents of things passed to it.`
> 即 CUDA 核函数不能有返回值（签名必须为 `void`），只能通过传入的输出缓冲区指针原地修改（副作用写入）对应索引位置的数据。

将单像素计算逻辑改写为无返回值的核函数 `rgb2grey_k`，再由宿主侧包装函数 `rgb2grey_pyk` 负责分配输出张量并调用 `run_kernel`：

```python
def rgb2grey_k(i, x, out, n):
    out[i] = 0.2989*x[i] + 0.5870*x[i+n] + 0.1140*x[i+2*n]
```

```python
def rgb2grey_pyk(x):
    c,h,w = x.shape
    n = h*w
    x = x.flatten()
    res = torch.empty(n, dtype=x.dtype, device=x.device)
    run_kernel(rgb2grey_k, h*w, x, res, n)
    return res.view(h,w)
```

验证输出图像与纯 Python 版本一致：

```python
img_g = rgb2grey_pyk(img2)
show_img(img_g, cmap='gray')
```

### 2.3 Python 模拟线程块核函数（Python Block Kernel）

在真实 NVIDIA GPU 硬件上，线程并非扁平的一维数组，而是按**网格（Grid）→ 线程块（Thread Block）→ 线程（Thread）**组织以匹配硬件执行单元。Notebook 原文归纳了三个核心硬件概念与 RTX 3090 的具体微架构参数：

1. **流式多处理器（Streaming Multiprocessors, SMs）**：NVIDIA GPU 的基本执行单元，每个 SM 可并发执行大量线程。
2. **线程块（Thread Blocks）**：一组能够通过共享内存（Shared Memory）与同步屏障（Barrier）相互协作的线程。同一个 Block 内的所有线程必然调度到**同一个 SM** 上执行，因此它们能够共享该 SM 的片上资源并彼此同步。
3. **共享内存（Shared Memory）**：位于 GPU 芯片内部、由同一个 Block 内所有线程共享的小容量高速存储空间。其访问速度远高于全局显存（Global Memory），但容量受限，适合线程块内部高效复用数据。

**RTX 3090（Ampere `GA102` 架构）硬件规格速览**：

- 全卡共包含 **82 个 SM**。
- `GA10x` 架构的每个 SM 包含：**128 个 CUDA Cores**、**4 个第三代 Tensor Cores**、**256 KB 寄存器文件（Register File）**，以及 **128 KB 的 L1/Shared Memory 联合片上存储**。
- 在 CUDA 模型中，同一个 Block 内的所有线程都具备并发执行的潜力，但瞬时物理并行度取决于单个 SM 上的 CUDA Core 数量以及每个线程消耗的硬件资源（寄存器、共享内存等）。

计算 RTX 3090 全卡总 CUDA Core 数量：

```python
128*82
```

输出：`10496`。

据此，我们将模拟调度器升级为两层嵌套的 `blk_kernel`，显式传递 `blockidx`、`threadidx` 与 `blockdim`（即 `threads`）：

```python
def blk_kernel(f, blocks, threads, *args):
    for i in range(blocks):
        for j in range(threads): f(i, j, threads, *args)
```

核函数 `rgb2grey_bk` 通过经典的线性映射公式计算全局线程索引 $i = \text{blockIdx} \times \text{blockDim} + \text{threadIdx}$。因为总像素数 $n$ 未必是每块线程数 `threads`（256）的整数倍，向上取整启动的最后一个 Block 中必然存在超出 $n$ 的多余线程，因此**必须加入边界守卫 `if i < n:`**：

```python
def rgb2grey_bk(blockidx, threadidx, blockdim, x, out, n):
    i = blockidx*blockdim + threadidx
    if i<n: out[i] = 0.2989*x[i] + 0.5870*x[i+n] + 0.1140*x[i+2*n]
```

宿主侧按每块 `threads = 256` 个线程计算所需 Block 数 `blocks = int(math.ceil(h*w/threads))` 并调用 `blk_kernel`：

```python
def rgb2grey_pybk(x):
    c,h,w = x.shape
    n = h*w
    x = x.flatten()
    res = torch.empty(n, dtype=x.dtype, device=x.device)
    threads = 256
    blocks = int(math.ceil(h*w/threads))
    blk_kernel(rgb2grey_bk, blocks, threads, x, res, n)
    return res.view(h,w)
```

运行并校验结果：

```python
img_g = rgb2grey_pybk(img2)
show_img(img_g, cmap='gray')
```

### 2.4 CUDA 编译与调试环境配置（CUDA Setup）

在进入真正的 CUDA C++ 内核编写之前，先配置四项关键基础设施：

1. **开启同步内核启动（`CUDA_LAUNCH_BLOCKING=1`）**：默认情况下 CUDA 内核启动是异步的，若内核内部发生非法显存访问，错误往往会延迟到后续某个 PyTorch 同步调用时才抛出，难以定位。在开发调试阶段设置 `CUDA_LAUNCH_BLOCKING='1'` 可强制每次核函数启动后同步等待完成，从而在出错瞬间精准报错。

```python
os.environ['CUDA_LAUNCH_BLOCKING']='1'
```

2. **加载 `wurlitzer` 扩展**：Jupyter Notebook 默认只能捕获 Python 层的 `sys.stdout`，无法显示 C/C++ 与 CUDA 中的 `printf` 输出。加载 `wurlitzer` 后可将底层 C 级文件描述符输出直接重定向回 Notebook 单元：

```python
%load_ext wurlitzer
```

3. **封装 `load_inline` 编译助手 `load_cuda`**：利用 PyTorch 内置的 `torch.utils.cpp_extension.load_inline`，传入 CUDA 源码字符串、C++ 声明字符串和导出函数名列表，在后台自动生成 `build.ninja` 并调用 `nvcc` 与 `g++` 将其编译为可直接 `import` 的 Python 扩展模块。

```python
def load_cuda(cuda_src, cpp_src, funcs, opt=False, verbose=False):
    return load_inline(cuda_sources=[cuda_src], cpp_sources=[cpp_src], functions=funcs,
                       extra_cuda_cflags=["-O2"] if opt else [], verbose=verbose, name="inline_ext")
```

4. **公共 CUDA 头文件、安全检查宏与整数向上取整函数 `cuda_begin`**：

```python
cuda_begin = r'''
#include <torch/extension.h>
#include <stdio.h>
#include <c10/cuda/CUDAException.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

inline unsigned int cdiv(unsigned int a, unsigned int b) { return (a + b - 1) / b;}
'''
```

三个核心宏与工具函数的作用如下：
- `CHECK_CUDA(x)`：确保输入张量位于 GPU 显存中，否则抛出携带变量名 `#x` 的 `TORCH_CHECK` 异常。
- `CHECK_CONTIGUOUS(x)`：确保张量底层内存按行主序紧密连续排列（未经过 `transpose` / `permute` / 非连续切片而成为跨步视图），避免直接取裸指针 `data_ptr<T>()` 读错数据。
- `CHECK_INPUT(x)`：组合执行设备检查与连续性检查。
- `cdiv(a, b)`：无符号整数向上取整除法 $\lceil a / b \rceil = \lfloor (a + b - 1) / b \rfloor$，用于由总元素数与每块线程数计算 Grid 的 Block 数量，避免引入浮点 `ceil` 转换误差。

### 2.5 一维网格 CUDA 灰度化核函数（CUDA kernel）

编写 CUDA 核函数前需牢记网格与线程块的硬件维度上限：

- **Grid 维度上限**：第 0 维（`gridDim.x`）最大支持 $2^{31} - 1$ 个 Blocks；第 1、2 维（`gridDim.y`, `gridDim.z`）最大支持 $2^{16} - 1 = 65,535$ 个 Blocks。
- **Block 维度上限**：单个 Block 最多包含 **1024 个线程**，工程上始终选择 **32（一个 Warp 大小）的整数倍**（如 128、256、512）。

> **从 Python 模拟核到 CUDA C 核的直接映射（对应原 Notebook 截图单元）**：在原始 Notebook 中，Jeremy Howard 展示了将 `rgb2grey_bk` 直接粘贴给 LLM 转为等价 C 代码的对比图——生成的 C 签名默认使用了显式形参 `(int blockidx, int threadidx, int blockdim, float* x, float* out, int n)`。迁移到真正 CUDA 时，只需做三处替换：
> 1. 加上 `__global__` 修饰符，并删除显式 `blockidx`/`threadidx`/`blockdim` 形参，改用 CUDA 内置硬件变量 `blockIdx.x`、`threadIdx.x`、`blockDim.x`；
> 2. 因为 `io.read_image` 读入的图像张量类型为 `torch.uint8`，将指针类型由 `float*` 修正为 `unsigned char*`；
> 3. 编写对应的 C++/ATen 宿主包装函数，完成 `CHECK_INPUT`、分配输出张量 `torch::empty({h, w}, input.options())`、使用 `<<<blocks, threads>>>` 语法启动内核，并紧跟 `C10_CUDA_KERNEL_LAUNCH_CHECK()` 检查启动期错误。

完整的一维 CUDA 灰度化源码如下：

```python
cuda_src = cuda_begin + r'''
__global__ void rgb_to_grayscale_kernel(unsigned char* x, unsigned char* out, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i<n) out[i] = 0.2989*x[i] + 0.5870*x[i+n] + 0.1140*x[i+2*n];
}

torch::Tensor rgb_to_grayscale(torch::Tensor input) {
    CHECK_INPUT(input);
    int h = input.size(1);
    int w = input.size(2);
    printf("h*w: %d*%d\n", h, w);
    auto output = torch::empty({h,w}, input.options());
    int threads = 256;
    rgb_to_grayscale_kernel<<<cdiv(w*h,threads), threads>>>(
        input.data_ptr<unsigned char>(), output.data_ptr<unsigned char>(), w*h);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}'''
```

编写对应的 C++ 函数前向声明 `cpp_src`，调用 `load_cuda` 编译并加载扩展模块：

```python
cpp_src = "torch::Tensor rgb_to_grayscale(torch::Tensor input);"
```

```python
module = load_cuda(cuda_src, cpp_src, ['rgb_to_grayscale'], verbose=True)
```

`verbose=True` 会打印 Ninja 构建目录（例如 `~/.cache/torch_extensions/py311_cu121/inline_ext/build.ninja`）及编译加载过程。随后检查模块导出的公开符号：

```python
[o for o in dir(module) if o[0]!='_']
```

输出：`['rgb_to_grayscale']`。

现在直接将**原始高分辨率彩图** `img`（$3 \times 1330 \times 1920$，共 2,553,600 像素，约为 `img2` 的 **78.8 倍**）整理为内存连续张量并拷贝到 GPU 上：

```python
imgc = img.contiguous().cuda()
```

执行 CUDA 核函数并计时（包含将结果传回 CPU 的 `.cpu()` 同步拷贝）：

```python
%%time
res = module.rgb_to_grayscale(imgc).cpu()
h,w = res.shape
h,w,h*w
```

实测输出：

```text
h*w: 1330*1920
CPU times: user 613 µs, sys: 306 µs, total: 919 µs
Wall time: 547 µs
(1330, 1920, 2553600)
```

> **惊人的加速比**：纯 Python 处理 32,400 像素耗时 **881 ms**；手写 CUDA 核函数处理 **78.8 倍**数据量（2,553,600 像素）连同回传 CPU 仅需 **547 µs（0.547 ms）**，折合单位像素吞吐量提升超过 **126,000 倍**！

可视化高分辨率灰度图结果：

```python
show_img(res, cmap='gray')
```

---

## 3. 矩阵乘法（Matmul）渐进式实现

完成逐元素（Elementwise）图像处理后，下半场转向深度学习最核心的算子——**矩阵乘法（GEMM / Matmul）**，并借此引入 **2D Grid / 2D Block** 线程映射模型。

### 3.1 获取 MNIST 数据集与构造权重矩阵（Get data）

下载经典 MNIST 手写数字数据集（`mnist.pkl.gz`），加载为 PyTorch 浮点张量，并构造一组 $(784, 10)$ 的随机线性层权重矩阵：

```python
import gzip,pickle
from urllib.request import urlretrieve
from pathlib import Path
from torch import tensor
```

```python
MNIST_URL='https://github.com/mnielsen/neural-networks-and-deep-learning/blob/master/data/mnist.pkl.gz?raw=true'
path_data = Path('data')
path_data.mkdir(exist_ok=True)
path_gz = path_data/'mnist.pkl.gz'
if not path_gz.exists(): urlretrieve(MNIST_URL, path_gz)
```

```python
with gzip.open(path_gz, 'rb') as f: ((x_train, y_train), (x_valid, y_valid), _) = pickle.load(f, encoding='latin-1')
x_train,y_train,x_valid,y_valid = map(tensor, (x_train,y_train,x_valid,y_valid))
x_train.shape,x_train.type()
```

输出：`(torch.Size([50000, 784]), 'torch.FloatTensor')`。

将训练样本重塑为 $(50000, 28, 28)$ 并查看第 0 张数字样本：

```python
imgs = x_train.reshape((-1,28,28))
imgs.shape
```

输出：`torch.Size([50000, 28, 28])`。

```python
show_img(imgs[0], cmap='gray_r', figsize=(1,1))
```

固定随机种子，生成尺寸为 $(784, 10)$ 的权重矩阵 `weights`：

```python
torch.manual_seed(1)
weights = torch.randn(784,10)
weights
```

### 3.2 三重循环纯 Python 矩阵乘法（Python matmul）

先取验证集前 5 个样本 `m1 = x_valid[:5]`（形状 $5 \times 784$）与 `m2 = weights`（形状 $784 \times 10$）作为小规模基准，用于验证纯 Python 与 2D 模拟核函数的数值正确性：

```python
m1 = x_valid[:5]
m2 = weights
m1.shape,m2.shape
```

输出：`(torch.Size([5, 784]), torch.Size([784, 10]))`。

```python
ar,ac = m1.shape # n_rows * n_cols
br,bc = m2.shape
(ar,ac),(br,bc)
```

输出：`((5, 784), (784, 10))`。

```python
t1 = torch.zeros(ar, bc)
t1.shape
```

输出：`torch.Size([5, 10])`。

手写最朴素的三重 `for` 循环矩阵乘法 $C_{i,j} = \sum_{k=0}^{ac-1} A_{i,k} B_{k,j}$：

```python
for i in range(ar):         # 5
    for j in range(bc):     # 10
        for k in range(ac): # 784
            t1[i,j] += m1[i,k] * m2[k,j]
```

```python
t1.shape
```

设置 NumPy 与 PyTorch 打印精度并检查计算结果 `t1`：

```python
import numpy as np
np.set_printoptions(precision=2, linewidth=140)
torch.set_printoptions(precision=2, linewidth=140, sci_mode=False)
```

```python
t1
```

输出（保留 2 位小数）：

```text
tensor([[-10.94,  -0.68,  -7.00,  -4.01,  -2.09,  -3.36,   3.91,  -3.44, -11.47,  -2.12],
        [ 14.54,   6.00,   2.89,  -4.08,   6.59, -14.74,  -9.28,   2.16, -15.28,  -2.68],
        [  2.22,  -3.22,  -4.80,  -6.05,  14.17,  -8.98,  -4.79,  -5.44, -20.68,  13.57],
        [ -6.71,   8.90,  -7.46,  -7.90,   2.70,  -4.73, -11.03, -12.98,  -6.44,   3.64],
        [ -2.44,  -6.40,  -2.40,  -9.04,  11.18,  -5.77,  -8.92,  -3.79,  -8.98,   5.28]])
```

将其封装为函数 `matmul(a, b)` 并计时：

```python
def matmul(a,b):
    (ar,ac),(br,bc) = a.shape,b.shape
    c = torch.zeros(ar, bc)
    for i in range(ar):
        for j in range(bc):
            for k in range(ac): c[i,j] += a[i,k] * b[k,j]
    return c
```

```python
%time _=matmul(m1, m2)
```

实测耗时：

```text
CPU times: user 540 ms, sys: 0 ns, total: 540 ms
Wall time: 538 ms
```

计算这次矩阵乘法的乘加次数（MACs）：

```python
ar*bc*ac
```

输出：`39200`（仅 3.92 万次乘加就消耗了 538 ms）。

### 3.3 二维 Python 模拟核函数（2d Python kernel）

输出矩阵 $C \in \mathbb{R}^{h \times w}$ 天然是二维网格，每个线程负责计算输出矩阵中的一个标量元素 `out[r, c]`（即第 `r` 行与第 `c` 列的内积）。我们借助标准库 `types.SimpleNamespace` 模拟 CUDA 的 `dim3` 结构体（提供 `.x` 与 `.y` 属性）：

```python
from types import SimpleNamespace as ns
```

编写四重嵌套的二维块核模拟器 `blk_kernel2d`，遍历 `blocks.y × blocks.x` 个 Block 以及每个 Block 内 `threads.y × threads.x` 个线程：

```python
def blk_kernel2d(f, blocks, threads, *args):
    for i0 in range(blocks.y):
        for i1 in range(blocks.x):
            for j0 in range(threads.y):
                for j1 in range(threads.x): f(ns(x=i1,y=i0), ns(x=j1,y=j0), threads, *args)
```

核函数 `matmul_bk` 按 CUDA 惯例将 **`y` 维映射为行号 `r`**、**`x` 维映射为列号 `c`**，在边界检查 `if (r >= h or c >= w): return` 之后，对长度为 `k` 的归约维执行行主序一维偏移索引计算：
- 矩阵 $M$（形状 $h \times k$）的元素 $(r, i)$ 位于 `m[r*k + i]`；
- 矩阵 $N$（形状 $k \times w$）的元素 $(i, c)$ 位于 `n[i*w + c]`；
- 输出矩阵 $\text{out}$（形状 $h \times w$）的元素 $(r, c)$ 位于 `out[r*w + c]`。

```python
def matmul_bk(blockidx, threadidx, blockdim, m, n, out, h, w, k):
    r = blockidx.y*blockdim.y + threadidx.y
    c = blockidx.x*blockdim.x + threadidx.x
    
    if (r>=h or c>=w): return
    o = 0.
    for i in range(k): o += m[r*k+i] * n[i*w+c]
    out[r*w+c] = o
```

宿主侧设置每块线程维度 `tpb = ns(x=16, y=16)`（共 256 个线程/Block），计算二维 Grid 尺寸 `blocks = ns(x=math.ceil(w/tpb.x), y=math.ceil(h/tpb.y))`，并将输入输出张量展平传入：

```python
def matmul_2d(m, n):
    h,k  = m.shape
    k2,w = n.shape
    assert k==k2, "Size mismatch!"
    output = torch.zeros(h, w, dtype=m.dtype)
    tpb = ns(x=16,y=16)
    blocks = ns(x=math.ceil(w/tpb.x), y=math.ceil(h/tpb.y))
    blk_kernel2d(matmul_bk, blocks, tpb,
                 m.flatten(), n.flatten(), output.flatten(), h, w, k)
    return output
```

校验二维模拟核函数与三重循环参考值 `t1` 完全一致：

```python
res = matmul_2d(m1, m2)
torch.isclose(t1, res).all()
```

输出：`tensor(True)`。

### 3.4 PyTorch 广播加速（Broadcasting）

在过渡到 CUDA 之前，Jeremy 展示了如何利用 PyTorch 广播机制将内层的两重 Python 循环下沉到 C++/ATen 向量化算子中：`a[i, :, None]` 形状为 $(784, 1)$，与形状为 $(784, 10)$ 的 `b` 逐元素相乘后再沿 `dim=0` 求和，一次算完第 `i` 行的全部 10 个输出元素：

```python
def matmul(a,b):
    (ar,ac),(br,bc) = a.shape,b.shape
    c = torch.zeros(ar, bc)
    for i in range(ar): c[i] = (a[i,:,None] * b).sum(dim=0)
    return c
```

先在小矩阵 `(5, 784) × (784, 10)` 上校验精度与耗时：

```python
torch.isclose(t1,matmul(m1, m2)).all()
```

输出：`tensor(True)`。

```python
%time _=matmul(m1, m2)
```

实测耗时：

```text
CPU times: user 0 ns, sys: 1.79 ms, total: 1.79 ms
Wall time: 1.22 ms
```

耗时从纯 Python 的 **538 ms** 骤降至 **1.22 ms**（加速约 **441 倍**）。因此现在可以将输入扩大 **10,000 倍**，直接对完整的 MNIST 训练集 `m1 = x_train`（$50,000 \times 784$）与 `m2`（$784 \times 10$）执行矩阵乘法：

```python
m1 = x_train
tr = matmul(m1, m2)
tr.shape
```

输出：`torch.Size([50000, 10])`。

对全量训练集矩阵乘法的 PyTorch CPU 广播实现计时：

```python
%time _=matmul(m1, m2)
```

实测耗时：

```text
CPU times: user 1.02 s, sys: 0 ns, total: 1.02 s
Wall time: 738 ms
```

计算全量规模的乘加次数：

```python
ar,ac = m1.shape
br,bc = m2.shape
ar*bc*ac
```

输出：`392000000`（3.92 亿次乘加，即 $7.84 \times 10^8$ FLOPs）。

### 3.5 二维网格 CUDA 矩阵乘法核函数（CUDA matmul）

将前面验证无误的 `matmul_bk` 一对一翻译为 CUDA C++ 核函数 `matmul_k`。注意代码结构几乎逐行同构：
- `ns(x=16, y=16)` → `dim3 tpb(16, 16);`
- `blocks = ns(x=math.ceil(w/tpb.x), y=math.ceil(h/tpb.y))` → `dim3 blocks(cdiv(w, tpb.x), cdiv(h, tpb.y));`
- 标量累加器 `float o = 0;` 驻留在每个线程私有的高速寄存器中，完成 `k` 次乘加后一次性写回全局显存 `out[r*w + c] = o;`。

```python
cuda_src = cuda_begin + r'''
__global__ void matmul_k(float* m, float* n, float* out, int h, int w, int k) {
    int r = blockIdx.y*blockDim.y + threadIdx.y;
    int c = blockIdx.x*blockDim.x + threadIdx.x;

    if (r>=h || c>=w) return;
    float o = 0;
    for (int i = 0; i<k; ++i) o += m[r*k+i] * n[i*w+c];
    out[r*w+c] = o;
}

torch::Tensor matmul(torch::Tensor m, torch::Tensor n) {
    CHECK_INPUT(m); CHECK_INPUT(n);
    int h = m.size(0);
    int w = n.size(1);
    int k = m.size(1);
    TORCH_CHECK(k==n.size(0), "Size mismatch!");
    auto output = torch::zeros({h, w}, m.options());

    dim3 tpb(16,16);
    dim3 blocks(cdiv(w, tpb.x), cdiv(h, tpb.y));
    matmul_k<<<blocks, tpb>>>(
        m.data_ptr<float>(), n.data_ptr<float>(), output.data_ptr<float>(), h, w, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
'''
```

声明 C++ 接口并编译加载：

```python
cpp_src = "torch::Tensor matmul(torch::Tensor m, torch::Tensor n);"
```

```python
module = load_cuda(cuda_src, cpp_src, ['matmul'])
```

将全量训练集 `m1`（$50000 \times 784$）与权重 `m2`（$784 \times 10$）拷贝至 GPU 连续内存，校验数值精度并计时：

```python
m1c,m2c = m1.contiguous().cuda(), m2.contiguous().cuda()
```

```python
torch.isclose(tr,module.matmul(m1c, m2c).cpu(), atol=1e-5).all()
```

输出：`tensor(True)`（注：因浮点加法不满足结合律，CPU 广播求和与 GPU 顺序累加之间存在 $10^{-6}$ 量级舍入差异，故设定 `atol=1e-5`）。

```python
%%time
res=module.matmul(m1c, m2c).cpu()
res.shape
```

实测耗时：

```text
CPU times: user 0 ns, sys: 1.62 ms, total: 1.62 ms
Wall time: 1.18 ms
torch.Size([50000, 10])
```

仅用 8 行 CUDA 核函数代码，就把全量 MNIST 矩阵乘法从 CPU 广播的 **738 ms** 缩短到 **1.18 ms**（含回传 CPU 耗时，加速超过 **625 倍**）！

### 3.6 与 PyTorch 原生矩阵乘（cuBLAS）基准对比（Pytorch）

将我们手写的朴素 CUDA 核函数与 PyTorch 内置 `@` 运算符（底层调用高度调优的 NVIDIA cuBLAS SGEMM）对比：

```python
torch.isclose(tr,(m1c@m2c).cpu(), atol=1e-5).all()
```

输出：`tensor(True)`。

```python
%timeit -n 10 _=(m1c@m2c).cpu()
```

实测结果：

```text
474 µs ± 115 µs per loop (mean ± std. dev. of 7 runs, 10 loops each)
```

手写的 8 行朴素 CUDA 内核（1.18 ms）已经达到工业级 cuBLAS 库（0.474 ms）性能的约 **40%**；剩余约 $2.5\times$ 的差距（共享内存分块 Tiling、寄存器粗化、向量化加载与消除冗余全局访存）正是 Lecture 5（CUDA Matmul 进阶）将逐步攻克的主题。

---

## 4. 二维网格版本的 RGB 转灰度图 CUDA 核函数（RGB->Grey CUDA 3d）

Notebook 的最后一部分回到 `rgb_to_grayscale`，演示如何改用与矩阵乘法相同的 **2D Block / 2D Grid（`dim3(16, 16)`）** 来处理二维图像坐标 `(c, r)`，再在核函数内部将二维像素坐标线性化为 `i = r*w + c`（对应三通道平面图像，原节标题写作 `RGB->Grey CUDA 3d`）：

```python
cuda_src = cuda_begin + r'''
__global__ void rgb_to_grayscale_kernel(unsigned char* x, unsigned char* out, int w, int h) {
    int c = blockIdx.x*blockDim.x + threadIdx.x;
    int r = blockIdx.y*blockDim.y + threadIdx.y;

    if (c<w && r<h) {
        int i = r*w + c;
        int n = h*w;
        out[i] = 0.2989*x[i] + 0.5870*x[i+n] + 0.1140*x[i+2*n];
    }
}

torch::Tensor rgb_to_grayscale(torch::Tensor input) {
    CHECK_INPUT(input);
    int h = input.size(1);
    int w = input.size(2);
    torch::Tensor output = torch::empty({h,w}, input.options());
    dim3 tpb(16,16);
    dim3 blocks(cdiv(w, tpb.x), cdiv(h, tpb.y));
    rgb_to_grayscale_kernel<<<blocks, tpb>>>(
        input.data_ptr<unsigned char>(), output.data_ptr<unsigned char>(), w, h);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}'''
```

编译并运行可视化验证：

```python
cpp_src = "torch::Tensor rgb_to_grayscale(torch::Tensor input);"
```

```python
module = load_cuda(cuda_src, cpp_src, ['rgb_to_grayscale'])
```

```python
res = module.rgb_to_grayscale(imgc).cpu()
show_img(res, cmap='gray')
```

---

## 5. 完整性能基准汇总与 Python → Numba → CUDA 生态对照补充

### 5.1 本讲全流程实测性能对比表（RTX 3090）

下表汇总了 `pmpp.ipynb` 全部实测单元的输入规模、工作量与墙钟耗时（Wall Time）：

| 任务 | 实现阶段 | 输入规模 | 总计算量 / 像素数 | 实测 Wall Time | 相对加速比 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RGB → Grey** | 纯 Python 循环 (`rgb2grey_py`) | $3 \times 150 \times 216$ | $32,400$ 像素 | **881 ms** | $1\times$（基线） |
| **RGB → Grey** | 手写 1D CUDA (`load_inline`, 含 `.cpu()`) | $3 \times 1330 \times 1920$ | $2,553,600$ 像素（$78.8\times$） | **547 µs** | **$>126,000\times$**（按单像素吞吐折算） |
| **Matmul（小规模）** | 纯 Python 三重循环 (`matmul`) | $(5, 784) \times (784, 10)$ | $39,200$ MACs | **538 ms** | $1\times$（基线） |
| **Matmul（小规模）** | PyTorch CPU 广播 (`a[i,:,None]*b`) | $(5, 784) \times (784, 10)$ | $39,200$ MACs | **1.22 ms** | **$441\times$** |
| **Matmul（全量 MNIST）** | PyTorch CPU 广播 | $(50000, 784) \times (784, 10)$ | $3.92 \times 10^8$ MACs | **738 ms** | $1\times$（全量基线） |
| **Matmul（全量 MNIST）** | 手写 2D CUDA (`matmul_k`, 含 `.cpu()`) | $(50000, 784) \times (784, 10)$ | $3.92 \times 10^8$ MACs | **1.18 ms** | **$625\times$** |
| **Matmul（全量 MNIST）** | PyTorch 原生 `@`（cuBLAS，含 `.cpu()`） | $(50000, 784) \times (784, 10)$ | $3.92 \times 10^8$ MACs | **474 µs** | **$1,557\times$** |

### 5.2 补充对照：PyTorch 向量化与 Numba `@cuda.jit` 写法

在 GPU MODE 课堂讨论中，除了 Notebook 直接使用的纯 Python、PyTorch 广播与 `load_inline`（CUDA C++）之外，Python 开发者还常使用 **PyTorch 向量化表达式** 或 **Numba `@cuda.jit`** 作为从 Python 过渡到 CUDA 的中间台阶。以下给出对应 `rgb2grey` 的等价参考实现（供横向对比，不改变上方原始 Notebook 源码）：

```python
# 1. PyTorch 向量化（直接走 ATen / CUDA 内核，无需写 C++，但会产生中间浮点张量）
def rgb2grey_torch(x):
    return (0.2989 * x[0] + 0.5870 * x[1] + 0.1140 * x[2]).to(x.dtype)

# 2. Numba @cuda.jit（直接将受限 Python 子集经 LLVM/NVVM 编译为 PTX）
from numba import cuda
import math

@cuda.jit
def rgb2grey_numba_kernel(x, out, n):
    i = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    if i < n:
        out[i] = 0.2989 * x[i] + 0.5870 * x[i + n] + 0.1140 * x[i + 2 * n]

def rgb2grey_numba(x_cuda):
    c, h, w = x_cuda.shape
    n = h * w
    x_flat = x_cuda.contiguous().view(-1)
    out_flat = torch.empty(n, dtype=x_cuda.dtype, device=x_cuda.device)
    threads = 256
    blocks = (n + threads - 1) // threads
    # 通过 __cuda_array_interface__ 零拷贝桥接 PyTorch CUDA 张量与 Numba
    rgb2grey_numba_kernel[blocks, threads](
        cuda.as_cuda_array(x_flat), cuda.as_cuda_array(out_flat), n
    )
    return out_flat.view(h, w)
```

可以看到，Jeremy Howard 设计的 `rgb2grey_bk` → `rgb2grey_numba_kernel` → `rgb_to_grayscale_kernel` 三者在线程索引与边界守卫逻辑上完全同构；而选择 `load_inline` 直接进入 CUDA C++ 的最大优势，是能够无缝复用完整的 C++ 模板、CUDA 硬件内建指令（如 Shared Memory、Warp Shuffle、Tensor Core WMMA/MMA）以及 PyTorch ATen C++ 生态，为后续 Lecture 4–5 的分块与微架构优化打下直接基础。
