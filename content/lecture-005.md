本讲是 GPU MODE 课程的第 5 讲，由 Jeremy Howard 主讲，对应原始仓库中的完整实战 Notebook [`upstream/lecture_005/matmul_l5.ipynb`](https://github.com/gpu-mode/lectures/blob/main/lecture_005/matmul_l5.ipynb) 及其辅助模块 `upstream/utils.py`。本讲承接 Lecture 3 的 Python-to-CUDA 渐进式编程方法与 Lecture 4 的 GPU 计算/内存层级原理，围绕 **二维矩阵乘法（GEMM）的 Shared Memory 分块（Tiling）实现与优化** 展开：从纯 Python 嵌套循环模拟、Python 多线程 `Barrier` 同步仿真，一步步过渡到 CUDA 动态共享内存、静态共享内存、Numba CUDA 与 C++ 模板特化动态共享内存内核，并通过实测基准剖析编译器优化、内存边界零填充（Zero-Padding）与 PyTorch CUDA 调试工作流。

---

## 1. 环境初始化、辅助工具与测试张量（Setup）

Notebook 首先导入标准科学计算与 PyTorch 依赖，并构造一个轻量的 Python `dim3` 命名元组，用于在纯 Python 仿真环境中精确复现 CUDA 内置变量 `dim3(x, y, z)` 的三维坐标语义（默认 `y=1, z=1`）：

```python
import os,math,sys,torch,re,numpy as np
from types import SimpleNamespace as ns
from collections import namedtuple
```

```python
dim3 = namedtuple('dim3', ['x','y','z'], defaults=(1,1))
```

```python
d = dim3(2,3)
d
```

执行输出：

```text
dim3(x=2, y=3, z=1)
```

```python
d.x,d.y
```

执行输出：

```text
(2, 3)
```

随后配置 NumPy 与 PyTorch 的张量打印精度和行宽，并将上级目录加入 `sys.path`，以便导入仓库根目录的 `utils.py`：

```python
np.set_printoptions(precision=2, linewidth=140)
torch.set_printoptions(precision=2, linewidth=140, sci_mode=False)
```

```python
sys.path.insert(0, '..')
```

```python
from utils import show_img,load_cuda,cuda_begin,cdiv
```

```python
%load_ext wurlitzer
```

```python
# os.environ['CUDA_LAUNCH_BLOCKING']='1'
torch.manual_seed(42);
```

> **工程工具说明（`utils.py`、`wurlitzer` 与 `CUDA_LAUNCH_BLOCKING`）**：
> - `%load_ext wurlitzer`：在 Jupyter Notebook 中捕获 C/C++/CUDA 扩展层通过 `printf`、`fprintf(stderr, ...)` 发出的底层标准输出与错误流，否则内核中的 `printf` 或 `gpuAssert` 输出会丢失在终端后台。
> - `os.environ['CUDA_LAUNCH_BLOCKING']='1'`：强制 CUDA Kernel 启动变为同步阻塞执行。调试阶段开启后，若内核发生非法访存（Illegal Memory Access）或断言失败，PyTorch 报错堆栈会精确定位到触发错误的核函数，而非延迟到后续某次异步同步调用才暴露。
> - `upstream/utils.py` 提供的核心基础设施如下（供完整复现本讲所有内联 CUDA 编译单元）：

```python
# upstream/utils.py 核心摘录
cuda_begin = r'''
#include <torch/extension.h>
#include <stdio.h>
#include <c10/cuda/CUDAException.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)
#define CUDA_ERR(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess) 
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}
__host__ __device__ inline unsigned int cdiv(unsigned int a, unsigned int b) { return (a+b-1)/b;}
'''

def load_cuda(cuda_src, cpp_src, funcs, opt=True, verbose=False, name=None):
    "Simple wrapper for torch.utils.cpp_extension.load_inline"
    if name is None: name = funcs[0]
    flags = "-O3 -Xptxas -O3 -Xcompiler -O3" if opt else "-O0 -Xptxas -O0 -Xcompiler -O0"
    return load_inline(cuda_sources=[cuda_src], cpp_sources=[cpp_src], functions=funcs,
                       extra_cuda_cflags=[flags], verbose=verbose, name=name)

def cdiv(a,b):
    "Int ceiling division of `a` over `b`"
    return (a+b-1)//b
```

接着构造基准测试矩阵与边界切片测试矩阵：

```python
m1 = torch.rand(5120, 256)
m1s = m1[:4]
m2 = torch.rand(256,5120)
m2s = m2[:,:4]
```

这里两组测试矩阵各有明确分工：
- **性能基准矩阵**：`m1` 形状为 $(5120, 256)$，`m2` 形状为 $(256, 5120)$，输出矩阵形状为 $(5120, 5120)$（数据类型 `float32`），单次矩阵乘法总浮点运算量为 $2 \times 5120 \times 5120 \times 256 = 13{,}421{,}772{,}800 \approx 13.42\text{ GFLOP}$。
- **正确性与边界测试切片**：`m1s` 形状为 $(4, 256)$，`m2s` 形状为 $(256, 4)$。行数 `4` 与列数 `4` **均不能被分块宽度 `tw=16` 或 `tw=8` 整除**，因此既能在纯 Python 模拟器中快速运行，又能直接暴露越界访存或共享内存边界填充错误。

---

## 2. 回顾：二维线程网格与 Naive CUDA 矩阵乘法（Reminder）

### 2.1 二维 Python 仿真核函数（2d Python kernel）

在进入共享内存之前，先回顾 Lecture 3 建立的二维 Grid/Block 线程映射模型。`blk_kernel2d` 用四重循环在 CPU 上逐块、逐线程模拟二维网格调度：外两层遍历 `(blockIdx.y, blockIdx.x)`，内两层遍历 `(threadIdx.y, threadIdx.x)`。

```python
def blk_kernel2d(f, blocks, threads, *args):
    for i0 in range(blocks.y):
        for i1 in range(blocks.x):
            for j0 in range(threads.y):
                for j1 in range(threads.x): f(dim3(i1,i0), dim3(j1,j0), threads, *args)
```

单个线程执行的矩阵乘法逻辑 `matmul_bk` 按全局坐标 $(r, c)$ 计算输出元素 `out[r*w + c]`：

```python
def matmul_bk(blockIdx, threadIdx, blockDim, m, n, out, h, w, k):
    r = blockIdx.y*blockDim.y + threadIdx.y
    c = blockIdx.x*blockDim.x + threadIdx.x
    
    if (r>=h or c>=w): return
    o = 0.
    for i in range(k): o += m[r*k+i] * n[i*w+c]
    out[r*w+c] = o
```

启动器 `matmul_2d` 按二维块尺寸 `tpb = dim3(16, 16)` 计算网格维度 `blocks = dim3(cdiv(w, tpb.x), cdiv(h, tpb.y))`（注意 `x` 轴对应列宽 `w`，`y` 轴对应行高 `h`），并将二维张量展平为一维数组传入，以对齐 C/CUDA 的行主序（Row-Major）线性指针偏移计算：

```python
def matmul_2d(m, n):
    h,k  = m.shape
    k2,w = n.shape
    assert k==k2, "Size mismatch!"
    output = torch.zeros(h, w, dtype=m.dtype)
    tpb = dim3(16,16)
    blocks = dim3(cdiv(w,tpb.x), cdiv(h,tpb.y))
    blk_kernel2d(matmul_bk, blocks, tpb,
                 m.flatten(), n.flatten(), output.flatten(), h, w, k)
    return output
```

使用边界切片 `(4, 256) @ (256, 4)` 与 PyTorch 矩阵乘法 `@` 做数值校验：

```python
torch.isclose(matmul_2d(m1s, m2s), m1s@m2s).all()
```

执行输出：

```text
tensor(True)
```

### 2.2 朴素二维 CUDA 矩阵乘法（Naive CUDA）

将上述 Python 逻辑几乎逐行翻译为 CUDA C++ 内核 `matmul_k` 与 PyTorch C++ 绑定函数 `matmul`。每个线程独立遍历内积维 `i = 0 .. k-1`，直接从全局内存（Global Memory）读取 `m[r*k + i]` 和 `n[i*w + c]` 并累加到局部寄存器变量 `o`：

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

为了避免手写重复的 C++ 前向声明（供 `load_inline` 生成 pybind11 绑定），使用正则辅助函数 `get_sig` 自动从 `cuda_src` 中提取导出函数签名：

```python
fname = 'matmul'
```

```python
def get_sig(fname, src):
    res = re.findall(rf'^(.+\s+{fname}\(.*?\))\s*{{?\s*$', src, re.MULTILINE)
    return res[0]+';' if res else None
```

```python
cpp_src = get_sig(fname, cuda_src)
cpp_src
```

执行输出：

```text
'torch::Tensor matmul(torch::Tensor m, torch::Tensor n);'
```

通过 `load_cuda` 即时编译（JIT）并加载 CUDA 扩展，将数据搬运到 GPU 且保证内存连续（`contiguous().cuda()`），随后检验输出形状与数值精度：

```python
module = load_cuda(cuda_src, cpp_src, [fname])
```

```python
m1c,m2c = m1.contiguous().cuda(),m2.contiguous().cuda()
```

```python
module.matmul(m1c,m2c).shape
```

执行输出：

```text
torch.Size([5120, 5120])
```

```python
torch.isclose(module.matmul(m1c,m2c), m1c@m2c).all()
```

执行输出：

```text
tensor(True, device='cuda:0')
```

使用 `%%timeit -n 10` 计时，并务必在每次调用后显式执行 `torch.cuda.synchronize()`，避免仅测到 CPU 端的异步 Kernel Launch 时间而非真实 GPU 执行耗时：

```python
%%timeit -n 10
module.matmul(m1c,m2c)
torch.cuda.synchronize()
```

执行输出：

```text
6 ms ± 196 µs per loop (mean ± std. dev. of 7 runs, 10 loops each)
```

> **原作者实测说明**：当把内核启动调用本身注释掉（仅保留张量分配与 PyTorch C++ 绑定调用）时，测得耗时约为 **50 µs（0.05 ms）**，这就是该测试机上的固定调用开销（Kernel Launch + `torch::zeros` 分配开销）。相比之下，6 ms 的耗时绝大部分来自内核自身的全局内存访存与计算。

---

## 3. 共享内存分块矩阵乘法：从 Python 逐步推导到同步模型（Shared mem）

在朴素矩阵乘法中，每个线程为计算 1 个输出元素都需要从全局内存读取 $2k$ 个浮点数；一个 $T \times T$ 的线程块为了算出 $T^2$ 个输出元素，重复读取了 $M$ 的同一批行和 $N$ 的同一批列。将 $M$ 与 $N$ 沿内积维 $k$ 切分为宽度为 `tw` 的分块（Tile），由线程块内的所有线程协作将当前阶段（Phase `ph`）对应的 $T \times T$ 子块加载到片上 **Shared Memory（共享内存）**，再从共享内存完成局部乘加，可将全局内存读取量降低为原来的 $1/T$。

本节沿用 Jeremy Howard 的渐进式推导路径，先在 Python 中分三步建立完全等价的共享内存与屏障同步语义，再无缝映射至 CUDA。

### 3.1 第一步：用共享缓冲区的切片模拟两块 Shared Memory（Python）

CUDA 的动态共享内存（`extern __shared__ float shared[]`）只提供一整块连续的原始字节缓冲，需要手动通过指针偏移将其切分为 `ms` 和 `ns`。先用 PyTorch 张量切片验证“视图共享底层存储”的行为：

```python
a = torch.zeros(5)
b,c = a[:3],a[3:]
```

```python
b[1] = 2
c[0] = 6
a
```

执行输出：

```text
tensor([0., 2., 0., 6., 0.])
```

接着编写块级共享内存执行器 `blk_kernel2d_shar`：每启动一个 Block `(i1, i0)`，就为其分配一块长度为 `sh_sz` 的零初始化缓冲区 `shared`，该缓冲区在块内所有线程之间共享，块退出后释放：

```python
def blk_kernel2d_shar(f, blocks, threads, sh_sz, *args, **kwargs):
    for i0 in range(blocks.y):
        for i1 in range(blocks.x):
            shared = torch.zeros(sh_sz)
            f(dim3(i1,i0), threads, shared, *args, **kwargs)
```

在第一版 Python 分块核函数 `matmul_tiled_bk` 中，外层按阶段 `ph` 遍历 `range(cdiv(k, tw))`；每个阶段显式拆成两个串行的双重线程循环：
1. **填充共享内存阶段（`fill shared`）**：所有线程 `(tr, tc)` 各自将 `m` 和 `n` 的一个元素搬入 `ms[tr*tw + tc]` 与 `ns[tr*tw + tc]`；若坐标越界（`r >= h`、`c >= w` 或 `idx + tc >= k`、`idx + tr >= k`），则**必须写入 `0.`**（零填充），保证后续内积累加中越界位置不会贡献无效脏数据。
2. **共享内存点积阶段（`do dotprods from shared`）**：等待全块加载完毕后，每个线程 `(tr, tc)` 沿分块内积维 `i = 0 .. tw-1` 累加 `ms[tr*tw + i] * ns[tw*i + tc]` 到输出张量。

```python
def matmul_tiled_bk(blockIdx, blockDim, shared, m, n, out, h, w, k, tw):
    shar_sz = tw*tw
    ms,ns = shared[:shar_sz],shared[shar_sz:]

    for ph in range(cdiv(k,tw)):
        idx = ph*tw
        # fill shared
        for tr in range(blockDim.y):
            for tc in range(blockDim.x):
                r,c = blockIdx.y*blockDim.y + tr, blockIdx.x*blockDim.x + tc
                ms[tr*tw+tc] = m[ tc+idx + r*k] if r<h and idx+tc<k else 0.
                ns[tr*tw+tc] = n[(tr+idx)*w +c] if c<w and idx+tr<k else 0.

        # do dotprods from shared
        for tr in range(blockDim.y):
            for tc in range(blockDim.x):
                r,c = blockIdx.y*blockDim.y + tr, blockIdx.x*blockDim.x + tc
                for i in range(tw):
                    if r*w+c<len(out): out[r*w+c] += ms[tr*tw+i] * ns[tw*i+tc]
```

> **代码细节审视**：注意第 206 行 `if r*w+c<len(out):` 仅用于当 `h=4, w=4` 时防止线性索引越界；更严格的条件应为 `if r<h and c<w:`（否则在 `c >= w` 但 `r < h-1` 的一般非整除矩形矩阵下，`r*w + c` 仍小于 `h*w` 而误写到下一行！）。在后续第 3.3 节多线程版和所有 CUDA 内核中，作者已修正为精确的二维边界守卫 `if (r < h && c < w)`。

启动函数与验证（注意传入共享内存元素总量为 `tw*tw*2`）：

```python
def matmul_2d(m, n, tw=16):
    h,k  = m.shape
    k2,w = n.shape
    assert k==k2, "Size mismatch!"
    output = torch.zeros(h, w, dtype=m.dtype)
    tpb = dim3(tw,tw)
    blocks = dim3(cdiv(w,tpb.x), cdiv(h,tpb.y))
    blk_kernel2d_shar(matmul_tiled_bk, blocks, tpb, tw*tw*2,
                      m.flatten(), n.flatten(), output.flatten(),
                      h, w, k, tw=tw)
    return output
```

```python
m1s.shape, m2.shape
```

执行输出：

```text
(torch.Size([4, 256]), torch.Size([256, 5120]))
```

```python
torch.isclose(matmul_2d(m1s, m2s, tw=16), m1s@m2s).all()
```

执行输出：

```text
tensor(True)
```

### 3.2 第二步：抽象单线程内核与 `run_threads`（Python run_threads）

将“遍历块内所有线程”的双重循环抽象为 `run_threads`，把每个阶段里的“数据加载”与“点积计算”分别封装成单线程函数 `fill_shared_tk` 和 `dotprod_tk`。这种拆分直观揭示了一个核心事实：**在每个 `ph` 阶段内，全块线程必须在 `fill_shared_tk` 全部完成后才能进入 `dotprod_tk`，且在所有线程完成 `dotprod_tk` 后才能进入下一轮 `ph+1` 的 `fill_shared_tk`**。

```python
def run_threads(f, blockDim, *args, **kwargs):
    for i0 in range(blockDim.y):
        for i1 in range(blockDim.x): f(i0, i1, *args, **kwargs)
```

```python
def matmul_tiled_bk(blockIdx, blockDim, shared, m, n, out, h, w, k, tw):
    shar_sz = tw*tw
    ms,ns = shared[:shar_sz],shared[shar_sz:]

    def get_rc(tr, tc): return blockIdx.y*blockDim.y + tr, blockIdx.x*blockDim.x + tc

    def fill_shared_tk(tr, tc, ph):
        r,c = get_rc(tr, tc)
        ms[tr*tw+tc] = m[ tc + ph*tw + r*k] if r<h and (ph*tw+tc)<k else 0.
        ns[tr*tw+tc] = n[(tr + ph*tw)*w +c] if c<w and (ph*tw+tr)<k else 0.

    def dotprod_tk(tr, tc):
        r,c = get_rc(tr, tc)
        for i in range(tw):
            if r*w+c<len(out): out[r*w+c] += ms[tr*tw+i] * ns[tw*i+tc]

    for ph in range(int(math.ceil(k/tw))):
        run_threads(fill_shared_tk, blockDim, ph)
        run_threads(dotprod_tk, blockDim)
```

```python
def matmul_2d(m, n, tw=16):
    h,k  = m.shape
    k2,w = n.shape
    assert k==k2, "Size mismatch!"
    output = torch.zeros(h, w, dtype=m.dtype)
    tpb = dim3(tw,tw)
    blocks = dim3(cdiv(w,tpb.x), cdiv(h,tpb.y))
    blk_kernel2d_shar(matmul_tiled_bk, blocks, tpb, tw*tw*2,
                      m.flatten(), n.flatten(), output.flatten(),
                      h, w, k, tw=tw)
    return output
```

```python
m1s.shape, m2s.shape
```

执行输出：

```text
(torch.Size([4, 256]), torch.Size([256, 4]))
```

```python
torch.isclose(matmul_2d(m1s, m2s, tw=16), m1s@m2s).all()
```

执行输出：

```text
tensor(True)
```

### 3.3 第三步：用 Python 真实多线程与 `Barrier` 模拟 `__syncthreads()`（Python threads）

在 GPU 硬件中，并不存在一个“块主控循环”分别两次拉起所有线程——相反，块内所有线程**同时并发执行同一个核函数**，并依靠 **块级屏障同步原语 `__syncthreads()`** 将执行时间线切割成有序阶段。为了在 Python 中 1:1 复现 CUDA 线程并发模型，引入标准库 `threading.Barrier` 与 `Thread`：

```python
import threading
from threading import Barrier, Thread
from concurrent.futures import ThreadPoolExecutor
```

先用 3 个并发线程演示 `Barrier(3)` 的屏障行为：所有线程必须全部完成第一阶段打印并抵达第一个 `sb.wait()`，才会被统一放行进入第二阶段；同理在第二个 `sb.wait()` 之后才进入第三阶段：

```python
def g(x, sb):
    print(x)
    sb.wait()
    print(-x)
    sb.wait()
    print(x*10)
```

```python
num = 3
sb = Barrier(num)
with ThreadPoolExecutor(num) as ex: list(ex.map(lambda i: g(i,sb), range(1,num+1)))
```

执行输出（各阶段内部线程到达顺序非确定，但阶段之间严格有序）：

```text
1
2
3
-3
-1
-2
30
20
10
```

现在升级 `blk_kernel2d_shar`：为每个 Block 创建一块共享张量 `shar` 和一个容量为 `tpb.y * tpb.x` 的屏障 `syncb`，真正派生 `tpb.y * tpb.x` 个 OS 线程并发运行核函数 `f`，最后等待全部 `join()`：

```python
def blk_kernel2d_shar(f, blocks, tpb, sh_sz, *args, **kwargs):
    for i0 in range(blocks.y):
        for i1 in range(blocks.x):
            shar = torch.zeros(sh_sz)
            syncb = Barrier(tpb.y*tpb.x)
            threads = [Thread(target=f, args=(dim3(i1,i0), dim3(p,o), tpb, shar, syncb, *args), kwargs=kwargs)
                       for o in range(tpb.y) for p in range(tpb.x)]
            for tr in threads: tr.start()
            for tr in threads: tr.join()
```

此时 `matmul_tiled_bk` 的代码结构已经与最终的 CUDA C++ 内核**逐行同构**：
- 将局部累加器 `p = 0.` 保存在线程私有变量（对应 GPU 寄存器），避免每轮 `ph` 反复读写全局内存 `out`；
- 循环内必须放置 **两次** `syncb.wait()`：
  1. **第一次 `syncb.wait()`**：确保所有线程均已完成 `ms` 与 `ns` 的写入后，才允许任何线程读取共享内存做点积（消除 **RAW 写后读数据竞争**）；
  2. **第二次 `syncb.wait()`**：确保所有线程均已完成当前 `ph` 的点积读取后，才允许快线程进入下一轮 `ph + 1` 覆盖写入 `ms` 与 `ns`（消除 **WAR 读后写数据竞争**）；
- 越界线程（`r >= h` 或 `c >= w`）**绝不能提前 `return`**，因为它们必须参与每一轮 `syncb.wait()` 否则会导致整个线程块永久死锁（Deadlock）；它们只需在加载阶段按条件填入 `0.`，并在循环结束后通过 `if (r<h and c<w): out[r*w + c] = p` 阻止越界写回。

```python
def matmul_tiled_bk(blockIdx, threadIdx, blockDim, shared, syncb, m, n, out, h, w, k, tw):
    tc,tr = threadIdx.x,threadIdx.y
    r = blockIdx.y*blockDim.y + tr
    c = blockIdx.x*blockDim.x + tc

    shar_sz = tw*tw
    ms,ns = shared[:shar_sz],shared[shar_sz:]

    p = 0.
    for ph in range(cdiv(k,tw)):
        ms[tr*tw+tc] = m[ tc + ph*tw + r*k] if r<h and (ph*tw+tc)<k else 0.
        ns[tr*tw+tc] = n[(tr + ph*tw)*w +c] if c<w and (ph*tw+tr)<k else 0.
        syncb.wait()
        for i in range(tw): p += ms[tr*tw+i] * ns[tw*i+tc]
        syncb.wait()

    if (r<h and c<w): out[r*w + c] = p
```

```python
def matmul_2d(m, n, tw=16):
    h,k  = m.shape
    k2,w = n.shape
    assert k==k2, "Size mismatch!"
    output = torch.zeros(h, w, dtype=m.dtype)
    tpb = dim3(tw,tw)
    blocks = dim3(cdiv(w,tpb.x), cdiv(h,tpb.y))
    blk_kernel2d_shar(matmul_tiled_bk, blocks, tpb, tw*tw*2,
                      m.flatten(), n.flatten(), output.flatten(),
                      h, w, k, tw=tw)
    return output
```

为了避免在 CPU 上为单个块创建 256 个 Python 线程太慢，这里用 `tw=8`（每块 64 个线程）在边界切片 `(4, 256) @ (256, 4)` 上验证完全并发执行下的正确性：

```python
torch.isclose(matmul_2d(m1s, m2s, tw=8), m1s@m2s).all()
```

执行输出：

```text
tensor(True)
```

---

## 4. CUDA 动态共享内存实现（CUDA dynamic shared）

由于第 3.3 节的 Python 多线程核函数已经与 CUDA 语义完全一致，Jeremy Howard 在本节演示了直接向 ChatGPT 4 下达精确指令，将该 Python 函数自动翻译为 CUDA C++ 代码。原始提示词如下：

> Convert the following python code to CUDA C, keeping formatting and variable names the same where possible. You can remove `blockIdx, threadIdx, blockDim, shared` from the argument list, since they're already provided by CUDA. Change `syncb.wait()` to `__syncthreads`. Use `extern __shared__ float shared[]` to create the `shared` array. Use the C ternary operator to replace the Python equivalent where appropriate. If the Python code uses any non-standard functions, you can assume the same functions are also available to the translated C code with the same name and signature.
>
> （中文释义：将上述 Python 代码转换为 CUDA C，尽可能保留相同的格式与变量名。移除参数列表中的 `blockIdx, threadIdx, blockDim, shared`，因为 CUDA 内置提供了它们。将 `syncb.wait()` 替换为 `__syncthreads`。使用 `extern __shared__ float shared[]` 创建共享数组。在合适位置用 C 三元运算符替换 Python 条件表达式。若 Python 代码使用了非标准函数，可假设 C 代码中存在同名同签名的函数。）

原作者指出，生成的代码**第一次编译运行即通过校验**，随后仅做了极少量命名清理（例如直接将动态共享内存数组命名为 `ms`，并用 `float *ns = &ms[tw*tw];` 指向后半段）。

```python
cuda_src = cuda_begin + r'''
__global__ void matmul_k(float *m, float *n, float *out, int h, int w, int k, int tw) {
    int tc=threadIdx.x, tr=threadIdx.y;
    int r=blockIdx.y*blockDim.y+tr, c=blockIdx.x*blockDim.x+tc;

    extern __shared__ float ms[];
    float *ns = &ms[tw*tw];

    float p = 0.0f;
    for (int ph = 0; ph < cdiv(k,tw); ++ph) {
        int idx = ph*tw;
        ms[tr*tw + tc] = r<h && idx+tc<k ? m[ tc+idx + r*k ] : 0.0f;
        ns[tr*tw + tc] = c<w && idx+tr<k ? n[(tr+idx)*w + c] : 0.0f;
        __syncthreads();
        for (int i=0; i<tw; ++i) p += ms[tr*tw + i] * ns[tw*i + tc];
        __syncthreads();
    }
    if (r<h && c<w) out[r*w + c] = p;
}
'''
```

在主机端启动函数 `matmul_dyn` 中，需要通过三重尖括号的**第三个执行配置参数** `matmul_k<<<blocks, tpb, size>>>(...)` 传入动态共享内存字节数 `size = TW * TW * 2 * sizeof(float)`。代码中还保留了一段注释，展示了如何通过 `cudaGetDeviceProperties(&devProp, 0)` 在运行时查询当前 GPU 的 `maxThreadsPerBlock` 与 `sharedMemPerBlock` 以自适应计算 `TW`：

```python
cuda_src += r'''
torch::Tensor matmul_dyn(torch::Tensor m, torch::Tensor n) {
    CHECK_INPUT(m); CHECK_INPUT(n);
    int h=m.size(0), w=n.size(1), k=m.size(1);
    TORCH_CHECK(k==n.size(0), "Size mismatch!");
    auto output = torch::zeros({h, w}, m.options());

    /*
    // Commented out section demonstrating basic idea of dynamic size calculation
    cudaDeviceProp devProp;
    CUDA_ERR(cudaGetDeviceProperties(&devProp, 0));
    int maxThreads = devProp.maxThreadsPerBlock;
    size_t requiredSize = static_cast<size_t>(maxThreads) * 2 * sizeof(float);
    size_t size = min(devProp.sharedMemPerBlock, requiredSize);
    int TW = std::sqrt(maxThreads);
    */

    // We just set size fixed for now
    int TW = 16;
    size_t size = TW*TW * 2 * sizeof(float);
    dim3 tpb(TW,TW);
    dim3 blocks(cdiv(w, tpb.x), cdiv(h, tpb.y));
    matmul_k<<<blocks,tpb,size>>>(
        m.data_ptr<float>(), n.data_ptr<float>(), output.data_ptr<float>(), h, w, k, TW);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
'''
```

编译、校验正确性并测试性能：

```python
fname = 'matmul_dyn'
```

```python
cpp_src = get_sig(fname, cuda_src)
```

```python
module = load_cuda(cuda_src, cpp_src, [fname], opt=True)
```

```python
torch.isclose(module.matmul_dyn(m1c,m2c), m1c@m2c).all()
```

执行输出：

```text
tensor(True, device='cuda:0')
```

```python
%%timeit -n 10
module.matmul_dyn(m1c,m2c)
torch.cuda.synchronize()
```

执行输出：

```text
6.64 ms ± 319 µs per loop (mean ± std. dev. of 7 runs, 10 loops each)
```

**反直觉的实测结果**：使用了 Shared Memory 分块的 `matmul_dyn` 耗时 **6.64 ms**，竟然比不使用 Shared Memory 的 Naive 版本（**6.00 ms**）还要慢约 10%！原因在于 `tw` 是作为运行时函数参数传入的，编译器在生成 SASS 机器码时无法确定内层循环 `for (int i=0; i<tw; ++i)` 的迭代次数与 `tr*tw`、`tw*i` 的步长，导致**无法自动展开（Unroll）内层乘加循环**，同时每次迭代都需要额外的整数乘法地址计算和循环分支控制指令；而 Naive 版本在 L1/L2 Cache 命中以及更简单的寻址逻辑下反而占了便宜。下面我们立刻通过编译期常量验证这一判断。

---

## 5. CUDA 静态共享内存实现（CUDA static shared）

将分块大小改为编译期常量 `constexpr int tw = 16;`，并在核函数内声明静态二维共享内存数组 `__shared__ float ms[tw][tw], ns[tw][tw];`。此时不仅代码下标从一维手动展平（`ms[tr*tw + i]`）变为直观的二维语法（`ms[tr][i]`），更重要的是 `nvcc` 在编译期完全知晓 `tw == 16`：

```python
cuda_src = cuda_begin + r'''
constexpr int tw = 16;

__global__ void matmul_ks(float *m, float *n, float *out, int h, int w, int k) {
    __shared__ float ms[tw][tw], ns[tw][tw];
    int tc=threadIdx.x, tr=threadIdx.y;
    int r=blockIdx.y*blockDim.y+tr, c=blockIdx.x*blockDim.x+tc;

    float p=0.0f;
    for (int ph=0; ph < cdiv(k,tw); ++ph) {
        int idx = ph*tw;
        ms[tr][tc] = r<h && idx+tc<k ? m[ tc+idx + r*k ] : 0.0f;
        ns[tr][tc] = c<w && idx+tr<k ? n[(tr+idx)*w + c] : 0.0f;
        __syncthreads();
        for (int i=0; i<tw; ++i) p += ms[tr][i] * ns[i][tc];
        __syncthreads();
    }
    if (r<h && c<w) out[r*w + c] = p;
}

torch::Tensor matmul_static(torch::Tensor m, torch::Tensor n) {
    CHECK_INPUT(m); CHECK_INPUT(n);
    int h=m.size(0), w=n.size(1), k=m.size(1);
    TORCH_CHECK(k==n.size(0), "Size mismatch!");
    auto output = torch::zeros({h, w}, m.options());
    dim3 tpb(tw,tw);
    dim3 blocks(cdiv(w, tpb.x), cdiv(h, tpb.y));
    matmul_ks<<<blocks,tpb>>>(m.data_ptr<float>(), n.data_ptr<float>(), output.data_ptr<float>(), h, w, k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
'''
```

编译、校验并测速：

```python
fname = 'matmul_static'
cpp_src = get_sig(fname, cuda_src)
module = load_cuda(cuda_src, cpp_src, [fname])
torch.isclose(module.matmul_static(m1c,m2c), m1c@m2c).all()
```

执行输出：

```text
tensor(True, device='cuda:0')
```

```python
%%timeit -n 10
module.matmul_static(m1c,m2c)
torch.cuda.synchronize()
```

执行输出：

```text
4.34 ms ± 11.5 µs per loop (mean ± std. dev. of 7 runs, 10 loops each)
```

仅将 `tw` 变为编译期常量，耗时立刻从 **6.64 ms 骤降至 4.34 ms**（相对动态共享内存提速 **34.6%**，相对 Naive 版本提速 **27.7%**），且标准差从 `319 µs` 收敛至极稳定的 `11.5 µs`。其核心原因在于：`tw = 16` 为 2 的幂且在编译期已知，`nvcc` 将内层 16 次乘加循环完全展开，并将 `tr * 16`、`i * 16` 折叠为移位/立即数偏移，大幅降低了整数指令与分支开销。

---

## 6. Numba CUDA 实现（Numba）

为了横向对比纯 Python 生态中的 CUDA JIT 编译器，Notebook 接着用 `numba.cuda` 实现了同构的动态共享内存分块矩阵乘法。Numba 通过 `as_cuda_array`（遵循 `__cuda_array_interface__` 协议）零拷贝包装 PyTorch CUDA 张量，通过 `cuda.shared.array(0, dtype=np.float32)` 声明动态共享内存，并在核函数启动语法 `matmul_k_numba[blocks, tpb, 0, dyn_shared_mem_size](...)` 中将第 3 个参数设为默认流 `0`，第 4 个参数设为动态共享内存字节数 `2 * tw * tw * 4`：

```python
from numba import cuda
from numba.cuda import as_cuda_array as ca
```

```python
@cuda.jit
def matmul_k_numba(m, n, out, tw):
    cbi,cbd,tid = cuda.blockIdx,cuda.blockDim,cuda.threadIdx
    tc,tr = tid.x,tid.y
    r,c = cbi.y * cbd.y + tr, cbi.x * cbd.x + tc
    h,k  = m.shape
    k2,w = n.shape

    shar = cuda.shared.array(0, dtype=np.float32)
    ms,ns = shar[:tw*tw],shar[tw*tw:2*tw*tw]

    p = np.float32(0.0)
    for ph in range(math.ceil(k/tw)):
        idx = ph*tw
        ms[tr*tw+tc] = m[r, tc+idx] if r<h and idx+tc<k else 0.
        ns[tr*tw+tc] = n[tr+idx, c] if c<w and idx+tr<k else 0.
        cuda.syncthreads()
        for i in range(tw): p += ms[tr*tw+i] * ns[i*tw+tc]
        cuda.syncthreads()
    if r < h and c < w: out[r, c] = p
```

```python
def matmul_2d_numba(m, n, tw=16):
    h,k  = m.shape
    k2,w = n.shape
    assert k==k2, "Size mismatch!"
    out = torch.zeros(h, w, dtype=m.dtype, device=m.device)
    dyn_shared_mem_size = 2 * tw * tw * 4
    tpb = tw,tw
    blocks = cdiv(w,tpb[0]), cdiv(h,tpb[1])
    matmul_k_numba[blocks, tpb, 0, dyn_shared_mem_size](ca(m), ca(n), ca(out), tw) 
    return out
```

```python
torch.isclose(matmul_2d_numba(m1c,m2c), m1c@m2c).all()
```

执行输出：

```text
tensor(True, device='cuda:0')
```

```python
%%timeit -n 10
matmul_2d_numba(m1c,m2c)
torch.cuda.synchronize()
```

执行输出：

```text
16.2 ms ± 68.1 µs per loop (mean ± std. dev. of 7 runs, 10 loops each)
```

Numba 版本耗时 **16.2 ms**（约为静态 CUDA C++ 版本的 3.7 倍），一方面源于 `tw` 为运行期变量无法循环展开，另一方面来自 Numba 生成的额外多维数组 stride 寻址、Python 侧 `ca(...)` 封装与启动开销，以及较保守的 LLVM NVPTX 后端优化。

---

## 7. 进阶：基于 C++ 模板特化的高性能动态共享内存内核（Extra: Optimised Dynamic CUDA with Template）

如何同时获得 **“运行时按 GPU 硬件属性选择分块大小 `TW`”的灵活性** 与 **“编译期常量 `tw` 带来的循环展开与地址常量折叠”的高性能**？工程上的标准范式是 **C++ 非类型模板参数（Non-Type Template Parameter） + 运行时 `switch` 分发**（PyTorch ATen、CUTLASS 与 FlashAttention 均广泛采用此模式）：

- 内核定义为 `template<int tw> __global__ void matmul_k(...)`，保留 `extern __shared__ float ms[];` 的动态共享内存声明；
- 主机端在运行时决定 `TW` 后，通过 `switch(TW)` 将控制流分发到预先实例化的 `matmul_k<8>`、`matmul_k<16>` 或 `matmul_k<32>`，配合 C++14 泛型 Lambda `auto f = [&](auto kf) { ... };` 消除重复的核函数调用模板代码。

```python
cuda_src = cuda_begin + r'''
template<int tw>
__global__ void matmul_k(float *m, float *n, float *out, int h, int w, int k) {
    int tc=threadIdx.x, tr=threadIdx.y;
    int r=blockIdx.y*blockDim.y+tr, c=blockIdx.x*blockDim.x+tc;
    extern __shared__ float ms[];
    float *ns = &ms[tw*tw];

    float p = 0.0f;
    for (int ph = 0; ph < cdiv(k,tw); ++ph) {
        int idx = ph*tw;
        ms[tr*tw + tc] = r<h && idx+tc<k ? m[ tc+idx + r*k ] : 0.0f;
        ns[tr*tw + tc] = c<w && idx+tr<k ? n[(tr+idx)*w + c] : 0.0f;
        __syncthreads();
        for (int i=0; i<tw; ++i) p += ms[tr*tw + i] * ns[tw*i + tc];
        __syncthreads();
    }
    if (r<h && c<w) out[r*w + c] = p;
}
'''
```

```python
cuda_src += r'''
torch::Tensor matmul_dyn1(torch::Tensor m, torch::Tensor n) {
    CHECK_INPUT(m); CHECK_INPUT(n);
    int h=m.size(0), w=n.size(1), k=m.size(1);
    TORCH_CHECK(k==n.size(0), "Size mismatch!");
    auto output = torch::zeros({h, w}, m.options());
    int TW = 16; // TODO: Calculate this dynamically
    size_t size = TW*TW*2 * sizeof(float) + 1;
    dim3 tpb(TW,TW);
    dim3 blocks(cdiv(w, tpb.x), cdiv(h, tpb.y));

    auto f = [&](auto kf) { kf<<<blocks, tpb, size>>>(
        m.data_ptr<float>(), n.data_ptr<float>(), output.data_ptr<float>(), h, w, k);
    };
    switch(TW) {
        case 8: f(matmul_k<8>); break;
        case 16: f(matmul_k<16>); break;
        case 32: f(matmul_k<32>); break;
        default: break;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
'''
```

> **源码细节注记**：`matmul_dyn1` 中第 576 行写作 `size_t size = TW*TW*2 * sizeof(float) + 1;`（末尾多加了 1 字节），这是原始 Notebook 中的实验遗留写法；在硬件分配时 CUDA 会将动态共享内存按架构粒度（通常 128 B 或 256 B）向上对齐，因此不影响正确性与运行速度，但在生产代码中建议写为严格的 `TW * TW * 2 * sizeof(float)`，并在 `default:` 分支加入 `TORCH_CHECK(false, "Unsupported TW")` 防止静默跳过核函数启动。

使用 `%%time` 记录包含三个模板实例化（`tw = 8, 16, 32`）的编译耗时，随后进行精度验证与基准测试：

```python
%%time
fname = 'matmul_dyn1'
cpp_src = get_sig(fname, cuda_src)
module = load_cuda(cuda_src, cpp_src, [fname], opt=True)
func = getattr(module, fname)
```

执行输出：

```text
CPU times: user 93.2 ms, sys: 37.3 ms, total: 130 ms
Wall time: 43.7 s
```

```python
torch.isclose(func(m1c,m2c), m1c@m2c).all()
```

执行输出：

```text
tensor(True, device='cuda:0')
```

```python
%%timeit -n 10
func(m1c,m2c)
torch.cuda.synchronize()
```

执行输出：

```text
4.35 ms ± 13.6 µs per loop (mean ± std. dev. of 7 runs, 10 loops each)
```

模板化的动态共享内存版本取得了 **4.35 ms** 的耗时，与静态共享内存版本（**4.34 ms**）在误差范围内完全一致，成功消除了动态 `tw` 参数带来的 35% 性能回退；其代价是编译阶段 `nvcc` 必须为 `tw = 8, 16, 32` 分别生成并优化三份 PTX/SASS 机器码（实测编译 Wall time 为 **43.7 s**）。

---

## 8. 性能汇总与 PyTorch CUDA 调试工作流

### 8.1 全讲各版本矩阵乘法基准对比

测试工作负载：`m1c (5120, 256) @ m2c (256, 5120)`，`float32`，总计算量 $\approx 13.42\text{ GFLOP}$，每次测量均包含 `torch.cuda.synchronize()`。

| 实现版本 | 核心机制与分块配置 | 实测耗时（mean ± std） | 等效 FP32 算力（推算） | 关键技术结论 |
| :--- | :--- | :---: | :---: | :--- |
| 仅调用开销（无 Kernel） | `torch::zeros` + C++ 绑定开销 | `~0.05 ms`（50 µs） | — | 启动开销极小，远低于内核执行时间 |
| `module.matmul`（Naive 2D） | `tpb=(16,16)`，纯 Global Memory | `6.00 ms ± 196 µs` | `~2.24 TFLOPS` | 每次乘加均读 GMEM，高度依赖 L1/L2 Cache |
| `module.matmul_dyn` | 动态 SMEM，运行期参数 `int tw=16` | `6.64 ms ± 319 µs` | `~2.02 TFLOPS` | `tw` 非编译期常量导致无法循环展开，反比 Naive 慢 |
| `module.matmul_static` | 静态 SMEM，`constexpr int tw=16` | `4.34 ms ± 11.5 µs` | `~3.09 TFLOPS` | 编译器完全展开内层循环并折叠地址偏移 |
| `matmul_2d_numba` | Numba `@cuda.jit` 动态 SMEM，`tw=16` | `16.2 ms ± 68.1 µs` | `~0.83 TFLOPS` | 运行期维度、数组边界/步长寻址与 JIT 启动开销高 |
| `module.matmul_dyn1` | 模板 `template<int tw>` + 动态 SMEM | `4.35 ms ± 13.6 µs` | `~3.09 TFLOPS` | 兼顾运行期分块选择与静态编译级性能（编译需 43.7 s） |
| `torch.matmul`（cuBLAS 参考） | 2D 寄存器分块 + `float4` + 异步流水/Tensor Core | 通常 `< 0.5 ms`（视架构） | `30–300+ TFLOPS` | 相较本讲单元素/线程 SMEM 分块仍有 10× 以上优化空间 |

### 8.2 PyTorch CUDA 内核调试与验证标准流程

编写手写分块 CUDA 内核时，最常见的故障集中在**越界访存**、**共享内存竞争条件（Race Condition）**与**屏障死锁（`__syncthreads()` Deadlock）**。结合本讲 Notebook 的实践与 NVIDIA 工具链，建议按以下四级递进流程排查：

1. **纯 Python / 多线程 `Barrier` 逻辑先行验证**：如第 3 节所示，先在小尺寸且**非 `tw` 整数倍**的切片张量（如 `4×256 @ 256×4`，`tw=8/16`）上跑通 Python 仿真与 `torch.isclose(..., m1s @ m2s).all()`，提前消灭索引公式错误与屏障遗漏。
2. **PyTorch 同步报错与输出捕获**：
   - 启用 `os.environ['CUDA_LAUNCH_BLOCKING'] = '1'` 将异步错误立即定位于出错内核；
   - 在每个 `<<<...>>>` 后紧跟 `C10_CUDA_KERNEL_LAUNCH_CHECK();` 捕获非法网格/共享内存配置或同步启动错误；
   - 在 Jupyter 中加载 `%load_ext wurlitzer` 查看设备端 `printf` 调试日志。
3. **`compute-sanitizer` 运行时内存与同步体检**：对独立 Python 脚本运行 NVIDIA 官方动态检测器，精准定位越界、共享内存竞争和屏障发散：
   - 越界与非法访存检查：`compute-sanitizer --tool memcheck python test_matmul.py`
   - 共享内存 RAW/WAR 竞争检查（可立即抓出漏写第二个 `__syncthreads()`）：`compute-sanitizer --tool racecheck python test_matmul.py`
   - 线程块屏障死锁/非法同步检查（可抓出提前 `return` 导致的分歧屏障）：`compute-sanitizer --tool synccheck python test_matmul.py`
4. **`cuda-gdb` 单步寄存器与共享内存检查**：编译时在 `load_cuda(..., opt=False)` 中开启 `-G -O0`（设备调试符号，关闭优化），使用 `cuda-gdb --args python test_matmul.py` 在指定 `blockIdx` / `threadIdx` 上设置条件断点，逐条核对 `ms[tr][tc]`、`ns[tr][tc]` 与累加器 `p` 的数值变化。
