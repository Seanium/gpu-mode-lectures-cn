本讲为 GPU MODE（原 CUDA MODE）第 14 讲 **《Triton 实战指南》（A Practitioner's Guide to Triton）**，由独立开源 AI 工程师 **Umer Adil（[@UmerHAdil](https://x.com/UmerHAdil)）** 编写与主讲。全文完整翻译并忠实保留了上游 Jupyter Notebook（`A_Practitioners_Guide_to_Triton.ipynb`）的所有讲解、7 张原始原理图、全部可执行代码单元与典型运行输出，以及配套工具模块 `triton_util.py` 与课后问答 `Qs.md`。

> **原著声明**：By UmerHA（[Twitter/X](https://x.com/UmerHAdil) // [GitHub](https://github.com/UmerHA/)），为 cuda-mode 社区编写。

---

## 一、为什么以及何时使用 Triton（Why & When to Use Triton）

### 1.1 什么是 Triton

简而言之，**Triton** 是一种能够更便捷地编写 GPU 程序的编程语言。开发者只需编写类 Python（Python-ish）代码，Triton 编译器会将其编译为 **PTX**（Parallel Thread Execution）代码——与 CUDA 代码编译后的中间表示相同。

在编译期间，Triton 编译器会运用多种底层优化策略对程序各部分进行自动重排（且严格保持程序语义不变），从而让生成的内核运行得更快。

### 1.2 Triton 对比 CUDA

![CUDA 与 Triton 对比示意图（来源：知乎专栏 672086654）：左侧以专业单反象征全手动精细控制的 CUDA，右侧以高度自动化且易上手的便携设备象征 Triton](/assets/images/l014_1_cuda_v_triton.png)

*图片来源：[知乎专栏：Triton 简介](https://zhuanlan.zhihu.com/p/672086654)*

**CUDA** 是面向专家、提供海量可调旋钮的高阶底层工具：
- 拥有对硬件一切细节的完全控制权，因此可以触及绝对极限性能；
- 要获得体面的性能门槛更高；
- 编写与调试过程繁琐得多；
- 概念更复杂，学习曲线更陡峭。

**Triton** 是面向绝大多数 GPU 开发者的高效工程工具：
- 无法控制所有底层细节（部分优化交由编译器自动接管），因此通常难以达到手工调优 CUDA 的绝对极限；
- 获得良好性能容易得多；
- 编写与调试效率高得多；
- 采用类 Python 语法，更易于学习上手。

### 1.3 Triton 对比 `torch.compile`

`torch.compile` 通过更高效地编排现有算子以及自动生成新的简单内核来加速模型。很多时候，仅靠 `torch.compile` 就足以满足性能需求；如果仍不够快，再投入时间手写自定义 Triton 内核。

> 值得一提的是，`torch.compile` 自动生成的那些新内核本质上**就是 Triton 内核**，因此它们非常适合作为编写自定义内核的起点（具体方法可参见 [Mark Saroufim](https://twitter.com/marksaroufim) 在 [CUDA MODE Lecture 1](https://www.youtube.com/watch?v=LuhJEEJQgUM&t=2200s) 中的演示）。

### 1.4 何时使用 Triton（四步决策路径）

从已有的 AI 模型出发，推荐的逐级优化路径如下：
1. 如果速度不够快，先尝试使用 `torch.compile`；
2. 如果仍不够快，检查是否可以重构 Python/PyTorch 代码，使其对 `torch.compile` 更友好（减少图断裂等）；
3. 如果仍不够快，通过性能剖析定位热点瓶颈，为这些耗时部分编写自定义 **Triton 内核**；
4. 如果依然不够快，针对关键瓶颈编写自定义 **CUDA 内核**。

（在极少数事先就明确必须榨干绝对极限性能的场景下，也可以直接从 CUDA 起步。）

### 1.5 关于早期粗糙之处的说明（A Note on Rough Edges）

由于 Triton 是一个相对年轻的开源项目，实践中仍存在一些边角问题（rough edges）。作者在本文中将所有遇到的反直觉行为或兼容性问题，统一在代码注释中以 `Weirdness: <具体描述>` 的形式标出，并预期这些问题会随着 Triton 迭代逐步完善。

---

## 二、如何编写与调试 Triton 内核（How to Write Triton Kernels）

与 CUDA 不同，只要设置环境变量 `TRITON_INTERPRET = 1`，我们就可以像调试普通 CPU Python 程序一样调试 Triton 内核——此时 Triton 会在 CPU 上运行，但模拟 GPU 的并行执行语义。

**强烈建议的工作流**：先在 CPU 模拟器模式下编写所有内核并验证数值正确性；确认无误后，再关闭模拟器上 GPU 进行性能优化。

下面提供一组实用的调试辅助函数：
- `check_tensors_gpu_ready`：(i) 断言所有张量在内存中连续（contiguous）；(ii) 仅在非模拟模式下，断言所有张量位于 GPU（CUDA）设备上；
- `breakpoint_if`：根据对程序编号（`pid`）设定的条件触发交互式断点；
- `print_if`：根据对 `pid` 设定的条件打印调试信息；
- `cdiv`：整数向上取整除法。

```python
import os
from IPython.core.debugger import set_trace

os.environ['TRITON_INTERPRET'] = '1' # needs to be set *before* triton is imported

def check_tensors_gpu_ready(*tensors):
    for t in tensors:
        assert t.is_contiguous, "A tensor is not contiguous"
        if not os.environ.get('TRITON_INTERPRET') == '1': assert t.is_cuda, "A tensor is not on cuda"

def test_pid_conds(conds, pid_0=[0], pid_1=[0], pid_2=[0]):
    '''Test if condition on pids are fulfilled
    E.g.:
        '=0'  checks that pid_0 == 0
        ',>1' checks that pid_1 > 1
        '>1,=0' checks that pid_0 > 1 and pid_1 == 0
    '''
    pids = pid_0[0], pid_1[0], pid_2[0]
    conds = conds.replace(' ','').split(',')
    for i, (cond, pid) in enumerate(zip(conds, pids)):
        if cond=='': continue
        op, threshold = cond[0], int(cond[1:])
        if op not in ['<','>','>=','<=','=', '!=']: raise ValueError(f"Rules may only use these ops: '<','>','>=','<=','=', '!='. Invalid rule: '{condition}'.")
        op = '==' if op == '=' else op
        if not eval(f'{pid} {op} {threshold}'): return False
    return True

assert test_pid_conds('')
assert test_pid_conds('>0', [1], [1])
assert not test_pid_conds('>0', [0], [1])
assert test_pid_conds('=0,=1', [0], [1], [0])

def breakpoint_if(conds, pid_0=[0], pid_1=[0], pid_2=[0]):
    '''Stop kernel, if any condition of pids is fulfilled'''
    if test_pid_conds(conds, pid_0, pid_1, pid_2): set_trace()

def print_if(txt, conds, pid_0=[0], pid_1=[0], pid_2=[0]):
    '''Print txt, if any condition of pids is fulfilled'''
    if test_pid_conds(conds, pid_0, pid_1, pid_2): print(txt)

def cdiv(a,b): return (a + b - 1) // b
assert cdiv(10,2)==5
assert cdiv(10,3)==4
```

*编者注：上述 notebook 原始单元中第 75 行的 `t.is_contiguous` 漏写了调用括号 `()`（在配套文件 `triton_util.py` 中已修正为 `t.is_contiguous()`）。此外 `os.environ['TRITON_INTERPRET'] = '1'` 必须在 `import triton` **之前**设置才能生效。*

接着导入 PyTorch 与 Triton：

```python
import torch
import triton
import triton.language as tl
```

---

## 三、编程模型：CUDA vs Triton（Programming Model）

在 **CUDA** 中，我们将计算拆分为 **2 个层级**：首先拆分为若干线程块（Block），再将每个 Block 进一步拆分为若干线程（Thread）。同一个 Block 内的所有线程运行在同一个流多处理器（SM）上，共享同一块片上共享内存（Shared Memory），而每个线程只对**标量（Scalar）**执行运算。

在 **Triton** 中，我们仅将计算拆分为 **1 个层级**：即拆分为块（Block），不再显式拆分为单个线程。**Triton 要求开发者在块内直接对向量（或张量块）执行运算**。同时，我们既不需要也无法手动管理 Shared Memory——这部分完全由 Triton 编译器自动调度。

### 3.1 向量加法对比示例

假设要将长度为 8 的向量 `x` 与 `y` 相加，并将结果存入同样长度为 8 的向量 `z`。若块大小（block size）设为 4，则需要 $8 / 4 = 2$ 个块：
- **CUDA** 启动 2 个 Block，每个 Block 包含 4 个 Thread。全部 8 个线程各自计算单个标量位置，例如 `z[0] = x[0] + y[0]`；
- **Triton** 同样启动 2 个 Block，每个 Block 执行一次向量化加法（向量长度等于块大小 4），例如 `z[0:4] = x[0:4] + y[0:4]`（原文写作切片区间 `0:3` 指索引 0 至 3）。

**Triton 内核中的所有操作都是向量化的**：加载数据、算术计算、写回数据以及构建越界保护掩码（Mask）皆如此。

再考虑一个包含边界截断的例子：设 `x` 和 `y` 的长度为 **6**，块大小仍为 **4**，则所需块数为 $\text{cdiv}(6, 4) = 2$。

```python
x = torch.tensor([1,2,3,4,5,6])
y = torch.tensor([0,1,0,1,0,1])

x, y, x+y
```

运行输出：

```text
(tensor([1, 2, 3, 4, 5, 6]),
 tensor([0, 1, 0, 1, 0, 1]),
 tensor([1, 3, 3, 5, 5, 7]))
```

对应的 CUDA 内核（以等价 Python 伪代码呈现）如下：

```python
# x,y = input tensors, z = output tensors, n = size of x, bs = block size
def add_cuda_k(x, y, z, n, bs):
    # locate which part of the overall computation this specific kernel is doing
    block_id = ... # in our example: one of [0,1] 
    thread_id = ... # in our example: one of [0,1,2,3] 

    # identify the location of the data this specific kernel needs
    offs = block_id * bs + thread_id
    
    # guard clause, to make sure we're not going out of bounds
    if offs < n:

        # read data
        x_value = x[offs]
        y_value = y[offs]
        
        # do operation
        z_value = x_value + y_value
        
        # write data
        z[offs] = z_value

    # Important: offs, x_value, y_value, x_value are all scalars!
    # The guard condition kind of is also a scalar, as it check one condition on one value.
```

下表展示了每个 CUDA 线程实例中的变量取值（`offs`、`offs < n`、`x_value`、`y_value`、`z_value` 全为标量，越界线程 `offs = 6, 7` 被 `if` 分支跳过）：

![CUDA 向量加法各线程的变量状态表：共 8 个线程，每行对应一个 (block_id, thread_id) 标量实例，offs=6,7 时条件为 False，读写未执行](/assets/images/l014_2_cuda_variables.png)

再看对应的 Triton 内核（此处为概念示意，具体语法见下文示例 1）：

```python
# Note: this is for illustration, and not quite syntactically correct. See further below for correct triton syntax

def add_triton_k(x, y, z, n, bs):
    # locate which part of the overall computation this specific kernel is doing
    block_id = tl.program_id(0)  # in our example: one of [0,1] 
    
    # identify the location of the data this specific kernel needs
    offs = block_id * bs + tl.arange(0, bs) # <- this is a vector!
    
    # the guard clause becomes a mask, which is a vector of bools
    mask = offs < n # <- this is a vector of bools!
    
    # read data
    x_values = x[offs] # <- a vector is read!
    y_values = y[offs] # <- a vector is read!
    
    # do operation
    z_value = x_value + y_value  # <- vectors are added!
    
    # write data
    z[offs] = z_value  # <- a vector is written!
```

每个 Triton 块实例中的变量均为长度为 `bs = 4` 的向量（`block_id = 1` 的后两个通道掩码为 `False`）：

![Triton 向量加法各 Program 的变量状态表：仅 2 个 Program，每行包含长度为 4 的向量 offs、布尔掩码向量以及向量级加载、计算与写回结果](/assets/images/l014_3_triton_variables.png)

> **术语提示**：在 Triton 术语中，处理单个 Block 的内核执行实例称为一个 **"program"**（例如上述例子运行了 2 个 program）。因此 `block_id` 通常简称为 **`pid`**（program id），二者指代同一概念。

---

## 四、示例 1：张量复制（Example 1: Copying a Tensor）

下面通过具体示例上手编写 Triton 内核。为便于演示与手算验证，先采用极小的块大小。

**目标**：给定形状为 `(n,)` 的一维张量 `x`，将其内容复制到新张量 `z` 中。

首先编写普通的 Python 启动器函数（host wrapper），负责分配输出张量、计算网格大小并启动 Triton 内核：

```python
# # This is a normal python function, which launches the triton kernels
def copy(x, bs, kernel_fn):
    z = torch.zeros_like(x)
    check_tensors_gpu_ready(x, z)
    n = x.numel()
    n_blocks = cdiv(n, bs)
    grid = (n_blocks,)  # how many blocks do we have? can be 1d/2d/3d-tuple or function returning 1d/2d/3d-tuple

    # launch grid!
    # - kernel_fn is the triton kernel, which we write below
    # - grid is the grid we constructed above
    # - x,z,n,bs are paramters that are passed into each kernel function
    kernel_fn[grid](x,z,n,bs)

    return z    
```

### 4.1 第一版内核（含教学用逻辑 Bug）

> **注意**：出于教学演示目的，下面的内核在语法上完全合法，但存在一个逻辑错误——你能一眼看出来吗？

```python
# # This is the triton kernel:

# The triton.jit decorator takes a python function and turns it into a triton kernel, which is run on the GPU.
# Inside this function only a subset of all python ops are allowed.
# E.g., when NOT simulating, we can't print or use breakpoints, as these don't exist on the GPU. 
@triton.jit
# When we pass torch tensors, they are automatically converted into a pointer to their first value
# E.g., above we passed x, but here we receive x_ptr
def copy_k(x_ptr, z_ptr, n, bs: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, bs)  # compute the offsets from the pid 
    mask = offs < n
    x = tl.load(x_ptr + offs, mask) # load a vector of values, think of `x_ptr + offs` as `x_ptr[offs]`
    tl.store(z_ptr + offs, x, mask) # store a vector of values

    print_if(f'pid = {pid} | offs = {offs}, mask = {mask}, x = {x}', '')

    # Question: What is wrong with this kernel?
```

在模拟模式下运行并查看输出：

```python
z = copy(x, bs=2, kernel_fn=copy_k)
```

```text
pid = [0] | offs = [0 1], mask = [ True  True], x = [1 2]
pid = [1] | offs = [0 1], mask = [ True  True], x = [1 2]
pid = [2] | offs = [0 1], mask = [ True  True], x = [1 2]
```

```python
z
```

```text
tensor([1, 2, 0, 0, 0, 0])
```

**诊断**：我们没有根据 `pid` 平移偏移量 `offs`，导致全部 3 个 program 都重复读写 `[0, 1]` 位置。

### 4.2 第二版内核（尝试修正，引入第二个典型索引 Bug）

```python
@triton.jit
def copy_k(x_ptr, z_ptr, n, bs: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * n + tl.arange(0, bs)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask)
    tl.store(z_ptr + offs, x, mask)
    print_if(f'pid = {pid} | offs = {offs}, mask = {mask}, x = {x}', '')
```

```python
z = copy(x, bs=2, kernel_fn=copy_k)
```

```text
pid = [0] | offs = [0 1], mask = [ True  True], x = [1 2]
pid = [1] | offs = [6 7], mask = [False False], x = [1 1]
pid = [2] | offs = [12 13], mask = [False False], x = [1 1]
```

**诊断**：还是不对——偏移步长误写成了 `pid * n`，实际上应该加上 `pid * bs`。

### 4.3 第三版内核（正确实现）

```python
@triton.jit
def copy_k(x_ptr, z_ptr, n, bs: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * bs + tl.arange(0, bs)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask)
    tl.store(z_ptr + offs, x, mask)
    print_if(f'pid = {pid} | offs = {offs}, mask = {mask}, x = {x}', '')
```

```python
z = copy(x, bs=2, kernel_fn=copy_k)
```

```text
pid = [0] | offs = [0 1], mask = [ True  True], x = [1 2]
pid = [1] | offs = [2 3], mask = [ True  True], x = [3 4]
pid = [2] | offs = [4 5], mask = [ True  True], x = [5 6]
```

```python
x, z
```

```text
(tensor([1, 2, 3, 4, 5, 6]), tensor([1, 2, 3, 4, 5, 6]))
```

结果完全一致。正如上述调试过程所示，编写 GPU 内核涉及大量索引计算，极易出错；因此强烈建议先在 CPU 模拟模式下用极小的测试用例完成验证。

---

## 五、示例 2：图像灰度化（Example 2: Greyscaling an Image）

*注：运行本节前请先重启 Jupyter 内核（关闭 `TRITON_INTERPRET`）。*

在本示例中，我们将对一张小狗的 RGB 图像执行灰度转换，借此学习如何处理 **2D 数据**（同样的方法可直接推广到 3D 数据）。本例改编自 Jeremy Howard 的 [Colab](https://colab.research.google.com/drive/180uk6frvMBeT4tywhhYXmz3PJaCIA_uk?usp=sharing) 与 [YouTube 讲座](https://www.youtube.com/watch?v=4sgKnKbR-WE&feature=youtu.be)。

> **旁注**：如果不重启内核，本例中会出现两个反直觉现象：
> 1. 无法导入 `torchvision`（疑似存在循环依赖问题，待进一步排查）；
> 2. 在 CPU 模拟模式下，下方内核会因为“浮点数无法与 `uint` 向量相乘”而报错——但在真实 GPU 上不开启模拟时可以正常运行，因此属于 `TRITON_INTERPRET` 的实现缺陷。

### 5.1 数据准备与图像读取

```python
import os

import matplotlib.pyplot as plt
from urllib.request import urlretrieve
from pathlib import Path

import torch
from torch import tensor
import torchvision as tv
import torchvision.transforms.functional as tvf
from torchvision import io

import triton
import triton.language as tl
```

```python
def cdiv(a,b): return (a + b - 1) // b
```

```python
url = 'https://upload.wikimedia.org/wikipedia/commons/thumb/4/43/Cute_dog.jpg/1600px-Cute_dog.jpg?20140729055059'
```

```python
path_img = Path('puppy.jpg')
if not path_img.exists(): urlretrieve(url, path_img)
```

```python
img = io.read_image('puppy.jpg')
print(img.shape)
img[:2,:3,:4]
```

运行输出：

```text
torch.Size([3, 1066, 1600])
tensor([[[117, 119, 117, 113],
         [119, 129, 129, 113],
         [130, 126, 122, 115]],

        [[ 83,  85,  85,  80],
         [ 85,  97,  97,  82],
         [ 98,  93,  89,  83]]], dtype=torch.uint8)
```

```python
def show_img(x, figsize=(4,3), **kwargs):
    plt.figure(figsize=figsize)
    plt.axis('off')
    if len(x.shape)==3: x = x.permute(1,2,0)  # CHW -> HWC
    plt.imshow(x.cpu(), **kwargs)
```

```python
img = tvf.resize(img, 150, antialias=True)
ch,h,w = img.shape
ch,h,w,h*w
```

运行输出：`(3, 150, 225, 33750)`。

```python
show_img(img)
```

### 5.2 构建 2D 偏移与 2D 掩码

要操作二维数据，我们需要构造 **2D 偏移矩阵** 和 **2D 掩码矩阵**。下图以一个 $h=4, w=7$ 的二维矩阵（行优先扁平存储为 $0\text{–}27$）和 $2 \times 2$ 块大小为例，展示了如何利用广播机制将 1D 偏移组合为 2D 线性地址偏移：

![4×7 矩阵（块大小 2×2）的 2D 线性偏移推导图：offset_0=[2,3] 经 [:, None] 扩展为列向量并乘以宽度 w=7 得到 [14,21]^T，加上扩展为行向量的 offset_1[None, :]=[4,5]，广播求和得到 [[18,19],[25,26]]](/assets/images/l014_4_offset_2d.png)

对应的 Triton 内核代码如下：

```python
@triton.jit
def rgb2grey_k(x_ptr, out_ptr, h, w, bs0: tl.constexpr, bs1: tl.constexpr):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)
    
    offs_0 = pid_0 * bs0 + tl.arange(0,bs0)  # 1d vector
    offs_1 = pid_1 * bs1 + tl.arange(0,bs1)  # 1d vector

    # Weirdness: None-slicing currently doesn't work when simulating on cpu. Use tl.expand_dim instead.
    # offs = w * tl.expand_dims(offs_0, 1) + tl.expand_dims(offs_1, 0)
    offs = w * offs_0[:,None] + offs_1[None, :]  # 2d matrix! - we multiply first offset by width, see image above

    mask_0 = offs_0 < h  # 1d vector
    mask_1 = offs_1 < w  # 1d vector

    # mask = tl.expand_dims(mask_0, 1) & tl.expand_dims(mask_1, 0)
    mask = mask_0[:,None] & mask_1[None,:]  # 2d matrix! - data musn't go out of bounds along either axis, therefore `logical and` of the individual masks
    
    r = tl.load(x_ptr + 0*h*w+offs, mask=mask)
    g = tl.load(x_ptr + 1*h*w+offs, mask=mask)
    b = tl.load(x_ptr + 2*h*w+offs, mask=mask)

    # Weirdness: multiplying float with uint vectors fails when simulating on cpu
    out = 0.2989*r + 0.5870*g + 0.1140*b  # don't worry why it's these 3 numbers we're multiplying with

    tl.store(out_ptr + offs, out, mask=mask)
```

编写启动器并执行灰度化内核：

```python
def rgb2grey(x, bs):
    c,h,w = x.shape
    out = torch.empty((h,w), dtype=x.dtype, device=x.device)

    # grid can be a function returning a 1d/2d/3d-tuple
    # (having a grid function is not more useful than a grid tuple in this case, but will be below when benchmarking & auto-tuning)
    grid = lambda meta: (cdiv(h, meta['bs0']), cdiv(w,  meta['bs1']))
    
    rgb2grey_k[grid](x, out, h, w, bs0=bs[0], bs1=bs[1]) # all kwargs are passed into grid function
    return out.view(h,w)
```

```python
grey_img = rgb2grey(img.to('cuda'), bs=(32, 32)).to('cpu')
```

```python
show_img(grey_img, cmap='gray')
```

---

## 六、示例 3：朴素矩阵乘法（Example 3: Matmul）

*为简洁起见，建议在此重启内核，并将调试工具函数移至独立文件 `triton_util.py` 中导入。*

```python
import os
# os.environ['TRITON_INTERPRET'] = '1'

import torch
import triton
import triton.language as tl

# moved util functions into separate file for better readability
from triton_util import cdiv, breakpoint_if, print_if, check_tensors_gpu_ready
```

接下来我们在 Triton 中实现一个朴素矩阵乘法（Naive Matmul），借此学习：
- 一种通用的三维计算切分方法；
- 在内核内部调用其他 `@triton.jit` 辅助函数；
- 使用 Triton 内置的块级矩阵运算原语（`tl.dot`）。

本示例改编自 [OpenAI 发布 Triton 的官方博客](https://openai.com/research/triton)。

### 6.1 矩阵乘法的三轴切分策略

目标是将 $m \times k$ 矩阵 $A$ 与 $k \times n$ 矩阵 $B$ 相乘，得到 $m \times n$ 矩阵 $C$。我们沿三个轴切分计算：
- **沿 $m$ 轴**：映射至网格维度 0（`tl.program_id(0)`）；
- **沿 $n$ 轴**：映射至网格维度 1（`tl.program_id(1)`）；
- **沿共享的归约轴 $k$**：不拆分为不同的 Block，而是在**同一个 Block 内部**按阶段（phase）循环遍历并累加。

![矩阵乘法三轴划分示意图：左侧展示沿 m 与 n 维度划分为多个 Block（Block 1,1 至 Block 2,2）分别负责输出矩阵 C 的对应子块；右侧展示在同一个 Block 内沿共享 k 维度拆分为 phase 0 与 phase 1 两阶段依次读取并累加](/assets/images/l014_5_matmul_split.png)

### 6.2 封装 1D/2D 偏移与掩码辅助内核函数

由于 1D/2D 偏移和掩码在各类内核中高频出现，将其抽离为工具函数。只要这些函数加上 `@triton.jit` 装饰器，就可以直接在 Triton 内核中被调用并内联：

```python
@triton.jit
def get_1d_offset(size, n_prev_chunks):
    return n_prev_chunks * size + tl.arange(0, size)

@triton.jit
def get_2d_offset(offs_0, offs_1, stride_0, stride_1=1): 
    return tl.expand_dims(offs_0, 1)*stride_0 + tl.expand_dims(offs_1, 0)*stride_1

@triton.jit
def get_1d_mask(offs, max):
    return offs < max

@triton.jit
def get_2d_mask(offs_0, offs_1, max_0, max_1):
    return (tl.expand_dims(offs_0, 1) < max_0) & (tl.expand_dims(offs_1, 0) < max_1)
```

### 6.3 朴素矩阵乘法内核与启动器

```python
@triton.jit
def naive_matmul_k(
    a_ptr, b_ptr, c_ptr,
    m, n, k,
    stride_am, stride_ak, 
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr
):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    # chunks along m/n/k dimensions
    rm = get_1d_offset(size=bm, n_prev_chunks=pid_m)
    rn = get_1d_offset(size=bn, n_prev_chunks=pid_n)
    rk = get_1d_offset(size=bk, n_prev_chunks=0)
    # relevant offsets of a, b
    offs_a = a_ptr + get_2d_offset(rm, rk, stride_am, stride_ak)
    offs_b = b_ptr + get_2d_offset(rk, rn, stride_bk, stride_bn)
    # initialize and iteratively update accumulator
    acc = tl.zeros((bm, bn), dtype=tl.float32)
    for _ in range(0, k, bk):
        # todo umer: don't we need mask when loading a & b?
        a = tl.load(offs_a)
        b = tl.load(offs_b)
        acc += tl.dot(a, b, allow_tf32=False) # matmul in block ; Weirdness: allow_tf32 must be set to False for older GPUs, otherwise won't compile
        # increase offets, so next iteration loads next chunks
        offs_a += bk * stride_ak
        offs_b += bk * stride_bk
    c = c_ptr + get_2d_offset(rm, rn, stride_cm, stride_cn)
    mask = get_2d_mask(rm, rn, m, n)
    tl.store(c, acc, mask=mask)
```

*编者注：注意上述代码中的 `# todo umer: don't we need mask when loading a & b?`——当矩阵维度不是块大小的整数倍时，缺少 `mask` 与 `other=0.0` 会造成越界显存读取，详见文末第十二节（`Qs.md`）与精学版深度解析。*

```python
from functools import partial

def matmul(a, b, matmul_k_fn, bs=16, group_sz=None):
    assert a.shape[1] == b.shape[0], "matrix dims not compatible for matmul"
    check_tensors_gpu_ready(a, b)
    (m, k), (_, n) = a.shape, b.shape
    c = torch.empty((m, n), device=a.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(m, meta['bm']),  triton.cdiv(n, meta['bn']))
    group_sz = {} if group_sz is None else {"group_sz":group_sz} # not used in naive_matmul, but will be in grouped_matmul further below 
    matmul_k_fn[grid](
        a, b, c,
        m, n, k,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        bm=bs, bn=bs, bk=bs, # Weirdness: allow_tf32 must be set to False for older GPUs, otherwise won't compile
        **group_sz
    )
    return c

naive_matmul = partial(matmul, matmul_k_fn=naive_matmul_k)
```

### 6.4 功能验证与单元测试

先用极小的全 1 矩阵测试：

```python
a = torch.ones((3, 4), dtype=torch.float32, device='cuda')
b = torch.ones((4, 5), dtype=torch.float32, device='cuda')
```

```python
naive_matmul(a,b)
```

运行输出：

```text
tensor([[4., 4., 4., 4., 4.],
        [4., 4., 4., 4., 4.],
        [4., 4., 4., 4., 4.]], device='cuda:0', dtype=torch.float16)
```

再与 PyTorch 的 `torch.matmul` 在 $512 \times 512$ 随机 `float16` 矩阵上做数值比对：

```python
torch.manual_seed(0)
a = torch.randn((512, 512), device='cuda', dtype=torch.float16)
b = torch.randn((512, 512), device='cuda', dtype=torch.float16)
triton_output = naive_matmul(a, b)
torch_output = torch.matmul(a, b)
if torch.allclose(triton_output, torch_output, atol=5e-2, rtol=0):
    print("✅ Triton and Torch match")
else:
    print("❌ Triton and Torch differ")
```

运行输出：`✅ Triton and Torch match`。

---

## 七、示例 4：更高速的矩阵乘法——L2 缓存分组重排（Example 4: Faster Matmul）

*注：本节依赖示例 3 中定义的辅助函数与 `matmul` 启动器。*

Triton 编译器会自动优化**块内部（within blocks）**的内存访问顺序，但**不会优化跨块（across blocks）**的调度顺序——因此，跨块调度顺序是程序员手里一个极为关键的性能旋钮。

巧妙地重排块的执行顺序可以大幅提高 **L2 缓存命中率**，从而显著加快内核执行速度。本节内容改编自 [Triton 官方矩阵乘法教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。

### 7.1 为什么分组调度能提高 L2 命中率

要更充分地利用 L2 缓存，我们希望复用刚刚加载、大概率仍驻留在 L2 中的数据。如何做到？核心思路是：**减少一批“连续执行”（即近似同时在 GPU 上并发执行）的内核实例所需要的*不同*数据块总数**。

下图（改编自 Triton 官方文档）直观对比了两种调度策略：
- **朴素行优先顺序（Naive ordering）**：前 9 个连续执行的块位于输出矩阵 $C$ 的第 0 行，共需要读取 **90 个不同的输入块**（9 块来自矩阵 $A$，81 块来自矩阵 $B$）；
- **分组顺序（Grouped ordering，官方文档中称为 "super-grouping"）**：前 9 个连续执行的块组成输出矩阵 $C$ 左上角的一个 $3 \times 3$ 方阵，仅需要读取 **54 个不同的输入块**（27 块来自矩阵 $A$，27 块来自矩阵 $B$）。

![朴素行优先与分组调度（Super-grouping）访存量对比图：计算 9 个输出块 C 时，上方朴素顺序需加载 A 的 9 块与 B 的 81 块共 90 块；下方 3×3 分组顺序仅需加载 A 的 27 块与 B 的 27 块共 54 块](/assets/images/l014_6_matmul_order.png)

### 7.2 如何改变 Triton 的块执行顺序：PID 重映射（Swizzling）

既然 GPU 硬件按默认顺序派发 `pid`，我们如何告诉 Triton 按期望的顺序处理块？答案非常简单：**取出原始 `pid`，通过映射函数将其变换为新的坐标，然后把新坐标当作原始 `pid` 使用即可**。

用一个最小 Python 例子直观说明这一原理：

```python
def process_item(id): print(f"I'm processing item {id}")

for i in range(5): process_item(i)
```

输出：`I'm processing item 0` 至 `4`。现在加入 ID 变换函数：

```python
def change_id(old_id): return 5-old_id

for i in range(5): process_item(change_id(i))
```

输出：`I'm processing item 5` 至 `1`——仅通过变换 ID，就改变了实际处理顺序。

### 7.3 2D Swizzling 映射图示与 `tl.swizzle2d` 验证

那么，面向加速矩阵乘法的 `pid` 变换函数应该长什么样？它应当将左图的默认顺序变换为右图的分组顺序：

![5×4 块网格（对应 5×7 矩阵、块大小 1×2）的 2D Swizzling 映射示意图：左侧为默认行优先编号 0..19，右侧为 group_size=3 时的分组编号，橙色分隔线标出了每组内按列推进的顺序，前 9 个块正好构成左上角 3×3 区域](/assets/images/l014_7_swizzling_exmple.png)

- **左图**：默认顺序（行优先 row-major）。牢记我们在块粒度上操作——不能安排单个元素的顺序，只能安排块的顺序。图中输出矩阵 $C$ 有 $5 \times 7 = 35$ 个元素，但按 $1 \times 2$ 块划分后共有 $\text{cdiv}(5, 1) \times \text{cdiv}(7, 2) = 5 \times 4 = 20$ 个块；
- **右图**：前 9 个被执行的块正好构成我们期望的 $3 \times 3$ 网格！在同一组内先沿列处理 3 个块，再推进到下一列继续处理 3 个块，依此类推（橙色线条标示了推进边界）。这种坐标重排操作称为 **Swizzling**；
- 这里的数字 `3` 可以按需调整，即参数 **`group_size`**。

我们无需从零手写这一映射逻辑，因为 Triton 内置了 **`triton.language.swizzle2d`** 函数。

为了彻底验证 `tl.swizzle2d` 的行为，设定一个小目标：对一个按行优先填入 `0 ... 19` 的 $5 \times 4$ 矩阵应用 `swizzle2d`，检查输出矩阵是否正好呈现右图的分组顺序。

```python
@triton.jit
def swizzle_k(x_ptr, z_ptr, group_sz: tl.constexpr):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    num_pid_m, num_pid_n = tl.num_programs(0), tl.num_programs(1)

    pid_m_, pid_n_ = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, group_sz)  # Weirdness: tl.swizzle2d doesn't work when simulating on CPU
    
    offs_m = get_1d_offset(1, n_prev_chunks=pid_m)
    offs_n = get_1d_offset(1, n_prev_chunks=pid_n)
    
    offs = get_2d_offset(offs_m, offs_n, stride_0=num_pid_n)
    mask = get_2d_mask(offs_m, offs_n, max_0=num_pid_m, max_1=num_pid_n )

    offs_sw_m = get_1d_offset(1, n_prev_chunks=pid_m_)
    offs_sw_n = get_1d_offset(1, n_prev_chunks=pid_n_)
    
    offs_sw = get_2d_offset(offs_sw_m, offs_sw_n, stride_0=num_pid_n)
    mask_sw = get_2d_mask(offs_sw_m, offs_sw_n, max_0=num_pid_m, max_1=num_pid_n)
    
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(z_ptr + offs_sw, x, mask=mask_sw)
```

```python
blocks_m, blocks_n = 5,4

x = torch.arange(blocks_m*blocks_n, device='cuda').view(blocks_m,blocks_n)
x
```

运行输出：

```text
tensor([[ 0,  1,  2,  3],
        [ 4,  5,  6,  7],
        [ 8,  9, 10, 11],
        [12, 13, 14, 15],
        [16, 17, 18, 19]], device='cuda:0')
```

```python
z = -torch.ones_like(x) # empty matrix, with -1 denoting empty
z
```

```python
# swizzle x into z
swizzle_k[(blocks_m,blocks_n)](x,z, group_sz=3);
```

```python
z
```

运行输出（与图示右侧完全吻合）：

```text
tensor([[ 0,  3,  6,  9],
        [ 1,  4,  7, 10],
        [ 2,  5,  8, 11],
        [12, 14, 16, 18],
        [13, 15, 17, 19]], device='cuda:0')
```

### 7.4 分组矩阵乘法内核（`grouped_matmul_k`）与单元测试

将 `tl.swizzle2d` 集成到矩阵乘法内核中，即可得到速度更快的分组矩阵乘法：

```python
@triton.jit
def grouped_matmul_k(
    a_ptr, b_ptr, c_ptr,
    m, n, k,
    stride_am, stride_ak, 
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr, group_sz: tl.constexpr
):
    pid_m, pid_n = tl.program_id(0), tl.program_id(1)
    num_pid_m, num_pid_n = tl.num_programs(0), tl.num_programs(1)
    # determine location of block in grouped ordering - swizzle! 
    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, group_sz)  # Weirdness: tl.swizzle2d doesn't work when simulating on CPU
    # chunks along m/n/k dimensions
    rm = get_1d_offset(size=bm, n_prev_chunks=pid_m)
    rn = get_1d_offset(size=bn, n_prev_chunks=pid_n)
    rk = get_1d_offset(size=bk, n_prev_chunks=0)
    # relevant offsets of a, b
    offs_a = a_ptr + get_2d_offset(rm, rk, stride_am, stride_ak)
    offs_b = b_ptr + get_2d_offset(rk, rn, stride_bk, stride_bn)
    # initialize and iteratively update accumulator
    acc = tl.zeros((bm, bn), dtype=tl.float32)
    for _ in range(0, k, bk):
        # todo umer: don't we need mask when loading a & b?
        a = tl.load(offs_a)
        b = tl.load(offs_b)
        acc += tl.dot(a, b, allow_tf32=False) # block level matrix multiplication ; Weirdness: allow_tf32 must be set to False for older GPUs, otherwise won't compile
        # increase offets, so next iteration loads next chunks
        offs_a += bk * stride_ak
        offs_b += bk * stride_bk
    c = c_ptr + get_2d_offset(rm, rn, stride_cm, stride_cn)
    mask = get_2d_mask(rm, rn, m, n)
    tl.store(c, acc, mask=mask)
```

```python
grouped_matmul = partial(matmul, matmul_k_fn=grouped_matmul_k)
```

```python
a = torch.ones((3, 4), dtype=torch.float32, device='cuda')
b = torch.ones((4, 5), dtype=torch.float32, device='cuda')
```

```python
grouped_matmul(a,b, group_sz=4)
```

运行输出：

```text
tensor([[4., 4., 4., 4., 4.],
        [4., 4., 4., 4., 4.],
        [4., 4., 4., 4., 4.]], device='cuda:0', dtype=torch.float16)
```

与 PyTorch 做 $512 \times 512$ 单元测试：

```python
torch.manual_seed(0)
a = torch.randn((512, 512), device='cuda', dtype=torch.float16)
b = torch.randn((512, 512), device='cuda', dtype=torch.float16)
triton_output = grouped_matmul(a, b, group_sz=32)
torch_output = torch.matmul(a, b)
if torch.allclose(triton_output, torch_output, atol=5e-2, rtol=0):
    print("✅ Triton and Torch match")
else:
    print("❌ Triton and Torch differ")
```

运行输出：`✅ Triton and Torch match`。

---

## 八、性能基准测试（Benchmarking）

Triton 内置了专用的基准测试工具 `triton.testing`。下面展示如何对 `naive`、`grouped` 和 `torch` 三种实现进行自动化对比测速与绘图。

### 8.1 基准测试 1：默认块大小（`bs = 16`）随矩阵规模变化

```python
# adapted from https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['square_matrix_size'],  # Argument names to use as an x-axis for the plot.
        x_vals=[2**i for i in range(5, 12, 1)],  # Different possible values for `x_name`.
        x_log=True,  # x axis is logarithmic.
        line_arg='provider',  # Argument name whose value corresponds to a different line in the plot.
        line_vals=['naive', 'grouped', 'torch'],  # Possible values for `line_arg`.
        line_names=['Naive', 'Grouped', 'Torch'],  # Label name for the lines.
        styles=[('blue', '-'), ('green', '-'), ('orange','-')],  # Line styles.
        ylabel='GB/s',  # Label name for the y-axis.
        plot_name='matmul-performance',  # Name for the plot. Used also as a file name for saving the plot.
        args={},  # Values for function arguments not in `x_names` and `y_name`.
    ))
def benchmark(square_matrix_size, provider):
    sz = square_matrix_size
    a = torch.rand((sz, sz), device='cuda', dtype=torch.float32)
    b = torch.rand((sz, sz), device='cuda', dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'naive':   ms, min_ms, max_ms = triton.testing.do_bench(lambda: naive_matmul(a, b), quantiles=quantiles)
    if provider == 'grouped': ms, min_ms, max_ms = triton.testing.do_bench(lambda: grouped_matmul(a, b, group_sz=8), quantiles=quantiles)
    if provider == 'torch':   ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch.matmul(a,b), quantiles=quantiles)
    gbps = lambda ms: 12 * sz / ms * 1e-6
    return gbps(ms), gbps(max_ms), gbps(min_ms)
```

```python
benchmark.run(print_data=True, show_plots=True)
```

Notebook 实测输出表：

| `square_matrix_size` | Naive | Grouped | Torch |
| ---: | ---: | ---: | ---: |
| 32 | 0.085106 | 0.085106 | 0.053691 |
| 64 | 0.129730 | 0.125000 | 0.107143 |
| 128 | 0.159468 | 0.154341 | 0.170515 |
| 256 | 0.097909 | 0.099071 | 0.125654 |
| 512 | 0.030346 | 0.030361 | 0.111079 |
| 1024 | 0.006971 | 0.007279 | 0.034461 |
| 2048 | 0.001405 | 0.001749 | 0.006355 |

> **作者笔记（Umer）**：*“我原本预期随着矩阵尺寸增大，GB/s 会随之上升，为什么反而下降了？也许是因为 Shared Memory 满了，内核花了越来越多时间在重复加载数据上。”*
>
> *编者注：实际上这里下降的真正原因是 `gbps = lambda ms: 12 * sz / ms * 1e-6` 直接沿用了官方向量加法教程的一维公式（分子仅按 $O(\text{sz})$ 增长），而矩阵乘法耗时的计算复杂度是 $O(\text{sz}^3)$。若按正确的 TFLOPS 公式 $2 \cdot \text{sz}^3 / (\text{ms} \times 10^9)$ 换算，实测有效算力实际随尺寸单调上升，详见精学版剖析。*

### 8.2 基准测试 2：固定矩阵规模（`512 × 512`）扫描不同块大小

```python
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['batch_size'], x_vals=[2**i for i in range(4, 7, 1)], x_log=True,
        line_arg='provider', line_vals=['naive', 'grouped', 'torch'], line_names=['Naive', 'Grouped', 'Torch'],
        styles=[('blue', '-'), ('green', '-'), ('orange','-')],
        ylabel='GB/s', plot_name='matmul-performance', args={}
    ))
def benchmark(batch_size, provider):
    sz = 512
    a = torch.rand((sz, sz), device='cuda', dtype=torch.float32)
    b = torch.rand((sz, sz), device='cuda', dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'naive':   ms, min_ms, max_ms = triton.testing.do_bench(lambda: naive_matmul(a, b, bs=batch_size), quantiles=quantiles)
    if provider == 'grouped': ms, min_ms, max_ms = triton.testing.do_bench(lambda: grouped_matmul(a, b, bs=batch_size, group_sz=8), quantiles=quantiles)
    if provider == 'torch':   ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch.matmul(a,b), quantiles=quantiles)
    gbps = lambda ms: 12 * sz / ms * 1e-6
    return gbps(ms), gbps(max_ms), gbps(min_ms)

benchmark.run(print_data=True, show_plots=True)
```

Notebook 实测输出表（注：参数名虽写作 `batch_size`，实际传入的是块大小 `bs`）：

| `batch_size` (`bs`) | Naive | Grouped | Torch |
| ---: | ---: | ---: | ---: |
| 16 | 0.030404 | 0.030433 | 0.111111 |
| 32 | 0.060683 | 0.061127 | 0.111111 |
| 64 | 0.083660 | 0.084026 | 0.111111 |

### 8.3 基准测试 3：使用更大块大小（`bs = 64`）与 PyTorch 重新对比

更大的块大小明显带来了更高吞吐。将 `bs` 设为 64 后再次测试不同矩阵尺寸：

```python
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['square_matrix_size'], x_vals=[2**i for i in range(5, 12, 1)], x_log=True,
        line_arg='provider', line_vals=['naive', 'grouped', 'torch'], line_names=['Naive', 'Grouped', 'Torch'],
        styles=[('blue', '-'), ('green', '-'), ('orange','-')],
        ylabel='GB/s', plot_name='matmul-performance', args={}
    ))
def benchmark(square_matrix_size, provider):
    sz = square_matrix_size
    a = torch.rand((sz, sz), device='cuda', dtype=torch.float32)
    b = torch.rand((sz, sz), device='cuda', dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'naive':   ms, min_ms, max_ms = triton.testing.do_bench(lambda: naive_matmul(a, b, bs=64), quantiles=quantiles)
    if provider == 'grouped': ms, min_ms, max_ms = triton.testing.do_bench(lambda: grouped_matmul(a, b, group_sz=8, bs=64), quantiles=quantiles)
    if provider == 'torch':   ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch.matmul(a,b), quantiles=quantiles)
    gbps = lambda ms: 12 * sz / ms * 1e-6
    return gbps(ms), gbps(max_ms), gbps(min_ms)

benchmark.run(print_data=True, show_plots=True)
```

Notebook 实测输出表：

| `square_matrix_size` | Naive (`bs=64`) | Grouped (`bs=64`) | Torch |
| ---: | ---: | ---: | ---: |
| 32 | 0.039867 | 0.038710 | 0.053215 |
| 64 | 0.077922 | 0.071006 | 0.106667 |
| 128 | 0.109091 | 0.107143 | 0.169912 |
| 256 | 0.137733 | 0.136364 | 0.126150 |
| 512 | 0.084731 | 0.083916 | 0.111047 |
| 1024 | 0.021879 | 0.025362 | 0.034691 |
| 2048 | 0.005257 | 0.005919 | 0.007440 |

在大矩阵尺寸下，这一改动显著缩小了与 PyTorch（cuBLAS）的差距（且 `Grouped` 在 `1024`/`2048` 处明显领先 `Naive`），但整体上 PyTorch 仍然更快。

> **性能剖析提示**：如需做底层硬件指标剖析，可使用 NVIDIA Nsight Compute 对 Python 脚本中的 Triton 内核采样：
> ```bash
> ncu --target-processes all your_python_file.py
> ```

---

## 九、自动调优（Auto-Tuning）

*本节改编自 [Triton 官方矩阵乘法教程](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)。*

元参数（如块大小 `bm`, `bn`, `bk`, `group_sz`）以及编译选项（如 `num_warps`, `num_stages`）的选择对内核速度影响巨大。Triton 允许传入一组候选配置列表，在运行时逐一测速，并自动缓存编译最快的那一组配置——这就是 **`@triton.autotune` 自动调优机制**。

当问题规模发生变化（例如由 `key=['m', 'n', 'k']` 指定的矩阵维度改变）时，Triton 会自动针对新规模重新触发一次调优。

### 9.1 自动调优分组矩阵乘法内核与启动器

```python
@triton.autotune(
    # Choices of configs to auto-tune over
    configs=[
        triton.Config({'bm': 128, 'bn': 256, 'bk': 64, 'group_sz': 8}, num_stages=3, num_warps=8),
        triton.Config({'bm': 64, 'bn': 256, 'bk': 32, 'group_sz': 8}, num_stages=4, num_warps=4),
        triton.Config({'bm': 128, 'bn': 128, 'bk': 32, 'group_sz': 8}, num_stages=4, num_warps=4),
        triton.Config({'bm': 128, 'bn': 64, 'bk': 32, 'group_sz': 8}, num_stages=4, num_warps=4),
        triton.Config({'bm': 64, 'bn': 128, 'bk': 32, 'group_sz': 8}, num_stages=4, num_warps=4),
        triton.Config({'bm': 128, 'bn': 32, 'bk': 32, 'group_sz': 8}, num_stages=4, num_warps=4),
        triton.Config({'bm': 64, 'bn': 32, 'bk': 32, 'group_sz': 8}, num_stages=5, num_warps=2),
        triton.Config({'bm': 32, 'bn': 64, 'bk': 32, 'group_sz': 8}, num_stages=5, num_warps=2),
    ],
    # Definition of problem size. If it changes, a new auto-tune is run for the new problem size.
    key=['m', 'n', 'k'],
)
@triton.jit
def grouped_autotuned_matmul_k(
    a_ptr, b_ptr, c_ptr,
    m, n, k,
    stride_am, stride_ak, 
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr, group_sz: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    num_pid_m = tl.num_programs(0)
    num_pid_n = tl.num_programs(1)
    # determine location of block in grouped ordering
    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, group_sz)  # Weirdness: tl.swizzle2d doesn't work when simulating on CPU
    # chunks along m/n/k dimensions
    rm = get_1d_offset(size=bm, n_prev_chunks=pid_m)
    rn = get_1d_offset(size=bn, n_prev_chunks=pid_n)
    rk = get_1d_offset(size=bk, n_prev_chunks=0)
    # relevant offsets of a, b
    offs_a = a_ptr + get_2d_offset(rm, rk, stride_am, stride_ak)
    offs_b = b_ptr + get_2d_offset(rk, rn, stride_bk, stride_bn)
    # initialize and iteratively update accumulator
    acc = tl.zeros((bm, bn), dtype=tl.float32)
    for _ in range(0, k, bk):
        # todo umer: don't we need mask when loading a & b?
        a = tl.load(offs_a)
        b = tl.load(offs_b)
        acc += tl.dot(a, b, allow_tf32=False) # block level matrix multiplication ; Weirdness: allow_tf32 must be set to False for older GPUs, otherwise won't compile
        # increase offets, so next iteration loads next chunks
        offs_a += bk * stride_ak
        offs_b += bk * stride_bk
    c = c_ptr + get_2d_offset(rm, rn, stride_cm, stride_cn)
    mask = get_2d_mask(rm, rn, m, n)
    tl.store(c, acc, mask=mask)
```

```python
def grouped_autotuned_matmul(a, b):
    matmul_k_fn = grouped_autotuned_matmul_k
    
    assert a.shape[1] == b.shape[0], "matrix dims not compatible for matmul"
    check_tensors_gpu_ready(a, b)
    (m, k), (_, n) = a.shape, b.shape
    c = torch.empty((m, n), device=a.device, dtype=torch.float16)
    grid = lambda meta: (triton.cdiv(m, meta['bm']),  triton.cdiv(n, meta['bn']))
    matmul_k_fn[grid](
        a, b, c,
        m, n, k,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        # bm=bs, bn=bs, bk=bs, <- will be autotuned
        # **group_sz <- will be autotuned
    )
    return c
```

### 9.2 小矩阵测试与偶发错误现象

```python
a,b = torch.ones(3,4, device='cuda'), torch.ones(4,5, device='cuda')
```

```python
a@b
```

```text
tensor([[4., 4., 4., 4., 4.],
        [4., 4., 4., 4., 4.],
        [4., 4., 4., 4., 4.]], device='cuda:0')
```

> **作者备注**：*“注意：下面这一行代码有时会返回错误结果，而且我没能稳定复现。如果你能定位原因，请通过 Twitter（@UmerHAdil）告诉我！”*
>
> *编者注：这一“间歇性错误”正是因为 `tl.load(offs_a)` 与 `tl.load(offs_b)` 缺少越界 `mask` 和 `other=0.0`，当 `bm`/`bn`/`bk` 远大于 `(3,4)` 和 `(4,5)` 时读入相邻显存块中的脏数据并参与矩阵乘累加所致（详见精学版与文末 `Qs.md`）。*

```python
grouped_autotuned_matmul(a,b)
```

```text
tensor([[4., 4., 4., 4., 4.],
        [4., 4., 4., 4., 4.],
        [4., 4., 4., 4., 4.]], device='cuda:0', dtype=torch.float16)
```

关于如何设计候选调优配置空间的启发式经验与技巧，推荐观看 Mark Saroufim 的讲座 [《CUDA Performance Checklist》](https://www.youtube.com/watch?v=SGhfUhlowB4)（即本课程 Lecture 8），其中绝大多数原则同样适用于 Triton。

### 9.3 基准测试 4：加入自动调优内核的完整对比

再次运行基准测试（由于每个矩阵尺寸都会触发一次自动调优，共需调优 $12 - 5 = 7$ 次，耗时较长）：

```python
@triton.testing.perf_report(
    triton.testing.Benchmark(
        x_names=['square_matrix_size'], x_vals=[2**i for i in range(5, 12, 1)], x_log=True,
        line_arg='provider', line_vals=['naive', 'grouped', 'grouped-autotuned', 'torch'], line_names=['Naive', 'Grouped', 'Grouped & Auto-Tuned','Torch'],
        styles=[('blue', '-'), ('green', '-'), ('green', '--'), ('orange','-')],
        ylabel='GB/s', plot_name='matmul-performance', args={}
    ))
def benchmark(square_matrix_size, provider):
    sz = square_matrix_size
    a = torch.rand((sz, sz), device='cuda', dtype=torch.float32)
    b = torch.rand((sz, sz), device='cuda', dtype=torch.float32)
    quantiles = [0.5, 0.2, 0.8]
    if provider == 'naive':   ms, min_ms, max_ms = triton.testing.do_bench(lambda: naive_matmul(a, b, bs=64), quantiles=quantiles)
    if provider == 'grouped': ms, min_ms, max_ms = triton.testing.do_bench(lambda: grouped_matmul(a, b, group_sz=8, bs=64), quantiles=quantiles)
    if provider == 'grouped-autotuned': ms, min_ms, max_ms = triton.testing.do_bench(lambda: grouped_autotuned_matmul(a, b), quantiles=quantiles)
    if provider == 'torch':   ms, min_ms, max_ms = triton.testing.do_bench(lambda: torch.matmul(a,b), quantiles=quantiles)
    gbps = lambda ms: 12 * sz / ms * 1e-6
    return gbps(ms), gbps(max_ms), gbps(min_ms)

benchmark.run(print_data=True, show_plots=True)
```

Notebook 实测输出表：

| `square_matrix_size` | Naive | Grouped | Grouped & Auto-Tuned | Torch |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.040067 | 0.037500 | 0.062176 | 0.054795 |
| 64 | 0.077170 | 0.074303 | 0.091954 | 0.104803 |
| 128 | 0.110218 | 0.107143 | 0.117936 | 0.169912 |
| 256 | 0.139738 | 0.136364 | 0.137339 | 0.126482 |
| 512 | 0.083953 | 0.082937 | 0.066864 | 0.110983 |
| 1024 | 0.023112 | 0.025932 | 0.020007 | 0.033520 |
| 2048 | 0.005235 | 0.005912 | 0.004629 | 0.007076 |

---

## 十、进阶学习资源与作者简介

恭喜你读完了整份实践教程！强烈建议动手亲自编写几个 Triton 内核，例如完成由 [Sasha Rush](https://twitter.com/srush_nlp)、Tejas Ramesh 与 [Keren Zhou](https://twitter.com/ZhouKeren) 制作的 [Triton-Puzzles](https://github.com/srush/Triton-Puzzles)。

其他中高级学习资料：
- Triton 官方文档：[https://triton-lang.org/](https://triton-lang.org/)
- LightLLM 仓库中的大量生产级 Triton 内核：[lightllm/common/basemodel/triton_kernel](https://github.com/ModelTC/lightllm/tree/main/lightllm/common/basemodel/triton_kernel)
- Unsloth 仓库中的高效微调 Triton 内核：[unsloth/kernels](https://github.com/unslothai/unsloth/tree/main/unsloth/kernels)
- 对 GPU 编程与性能优化感兴趣的读者可以加入 [CUDA MODE Discord](https://discord.gg/cudamode)，本教程即作为其 [YouTube 系列课程](https://www.youtube.com/@CUDAMODE) 的一部分编写。

**关于作者**：Umer 来自德国，目前作为独立机器学习工程师从事开源 AI 工作（支持页面：[ko-fi.com/umerha](https://ko-fi.com/umerha)）。除本指南外，他还曾为 HuggingFace `diffusers`、LangChain 与 `gpt-engineer` 贡献代码，并接受 Triton / CUDA 方向的技术咨询（联系 Twitter：[@UmerHAdil](https://x.com/UmerHAdil)）。

---

## 十一、配套源码：`triton_util.py`

以下是上游仓库 `upstream/lecture_014/triton_util.py` 的完整源码（注意第 39 行已修复为 `t.is_contiguous()`，第 47 行上游源码函数名拼写为 `get_1d_offest`）：

```python
import os
import triton
import triton.language as tl

def test_pid_conds(conds, pid_0=[0], pid_1=[0], pid_2=[0]):
    '''Test if condition on pids are fulfilled
    E.g.:
        '=0'  checks that pid_0 == 0
        ',>1' checks that pid_1 > 1
        '>1,=0' checks that pid_0 > 1 and pid_1 == 0
    '''
    pids = pid_0[0], pid_1[0], pid_2[0]
    conds = conds.replace(' ','').split(',')
    for i, (cond, pid) in enumerate(zip(conds, pids)):
        if cond=='': continue
        op, threshold = cond[0], int(cond[1:])
        if op not in ['<','>','>=','<=','=', '!=']: raise ValueError(f"Rules may only use these ops: '<','>','>=','<=','=', '!='. Invalid rule: '{cond}'.")
        op = '==' if op == '=' else op
        if not eval(f'{pid} {op} {threshold}'): return False
    return True

assert test_pid_conds('')
assert test_pid_conds('>0', [1], [1])
assert not test_pid_conds('>0', [0], [1])
assert test_pid_conds('=0,=1', [0], [1], [0])

def breakpoint_if(conds, pid_0=[0], pid_1=[0], pid_2=[0]):
    '''Stop kernel, if any condition of pids is fulfilled'''
    from IPython.core.debugger import set_trace
    
    if test_pid_conds(conds, pid_0, pid_1, pid_2): set_trace()

def print_if(txt, conds, pid_0=[0], pid_1=[0], pid_2=[0]):
    '''Print txt, if any condition of pids is fulfilled'''
    if test_pid_conds(conds, pid_0, pid_1, pid_2): print(txt)

def check_tensors_gpu_ready(*tensors):
    for t in tensors:
        assert t.is_contiguous(), "A tensor is not contiguous"
        if not os.environ.get('TRITON_INTERPRET') == '1': assert t.is_cuda, "A tensor is not on cuda"

def cdiv(a,b): return (a + b - 1) // b
assert cdiv(10,2)==5
assert cdiv(10,3)==4

@triton.jit
def get_1d_offest(size, n_prev_chunks): return n_prev_chunks * size + tl.arange(0, size)

@triton.jit
def get_2d_offset(offs_0, offs_1, stride_0, stride_1=1):  return tl.expand_dims(offs_0, 1)*stride_0 + tl.expand_dims(offs_1, 0)*stride_1

@triton.jit
def get_1d_mask(offs, max): return offs < max

@triton.jit
def get_2d_mask(offs_0, offs_1, max_0, max_1): return (tl.expand_dims(offs_0, 1) < max_0) & (tl.expand_dims(offs_1, 0) < max_1)
```

---

## 十二、课后问答补充（`Qs.md`）

作者在上游仓库的 `Qs.md` 中汇总了观众针对本讲最常提出的延伸问题，并公开整理了解答：

> *“我时不时会收到关于本讲的问题，因此我将解答公开并列在这里，方便大家共同学习：”*
>
> - **[Triton 中的内存安全（Memory Safety in Triton）](https://gist.github.com/UmerHA/eb1c623fd71a49b0965079926750faaf)**

这一问题直接对应本讲 `naive_matmul_k`、`grouped_matmul_k` 和 `grouped_autotuned_matmul_k` 中的 `# todo umer: don't we need mask when loading a & b?`：在 GPU 全局内存访问中，即便输出矩阵写回 `tl.store` 加了 `mask`，如果输入加载 `tl.load` 未加边界掩码与 `other=0.0`，当矩阵尺寸不是块大小的整数倍时，内核既可能触发非法内存访问（Illegal Memory Access / CUDA Device-side Error），也可能读入相邻显存页中的残留非零/NaN 数据并经由 `tl.dot` 污染合法输出元素。关于该问题的完整硬件机理与修复方案，请参阅精学版第三节与思考题 3。
