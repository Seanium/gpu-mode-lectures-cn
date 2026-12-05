---
title: Triton 实战、MLIR 编译器与融合算子（L14/18/29/104）
---

本模块纵向打通现代 GPU 编译器与融合核函数工程的四层技术栈：从 **Lecture 14** 的 Triton 块级编程范式、2D 寻址掩码与 L2 Cache Swizzling 出发；到 **Lecture 18** 在真实推荐模型（DLRM）与 LoRA-on-MLP 上结合 PyTorch Profiler、`torch.compile`（TorchDynamo + TorchInductor）与手写 Triton/CUDA 融合核函数的端到端调优；深入 **Lecture 29** 的 Triton MLIR 多层编译流水线（Python AST → TTIR → TTGIR → LLVM IR → PTX → CUBIN/SASS）；最终抵达 **Lecture 104** 的下一代底层方言 **Gluon**，剖析基于 $\mathbb{F}_2$ 线性布局（Linear Layouts）、显式共享内存/张量内存（TMEM）、TMA 多播、2-CTA `tcgen05.mma` 与 Warp Specialization 的 Blackwell 极限性能（Speed-of-Light, SOL）编程范式。

---

## Lecture 14: Triton 实战指南（A Practitioner's Guide to Triton）

> 主讲人：Umer Adil (`@UmerHAdil`) · 原始材料：`upstream/lecture_014/A_Practitioners_Guide_to_Triton.ipynb`

### 14.1 为什么以及何时使用 Triton

Triton 是一门面向 GPU 的 Python 风格领域特定语言（DSL），通过内置优化编译器直接编译为与 CUDA 相同的目标机器指令（PTX / CUBIN）。编译过程中，Triton 编译器会自动重排和调度块内访存、共享内存管理与指令流水线，在不改变程序语义的前提下最大化硬件吞吐。

![CUDA 与 Triton 在控制粒度、开发效率与性能上限上的定位对比](/assets/images/lecture_014/images/1_cuda_v_triton.png)

| 维度 | CUDA C++ | Triton |
| :--- | :--- | :--- |
| **控制粒度** | 线程级（Thread-level）+ 显式 Shared Memory、寄存器与同步控制 | 块级（Block-level / Program-level），块内向量化与共享内存由编译器托管 |
| **性能上限** | 可逼近硬件绝对极限（100% SOL） | 对绝大多数算子极易达到 80%+ SOL，但难以绕过编译器微调极端调度 |
| **开发与调试成本** | 编写繁琐、越界与同步 Bug 调试困难 | Python 语法、支持 `TRITON_INTERPRET=1` CPU 级断点单步调试 |

在工程实践中，性能优化遵循清晰的四级递进路径：
1. 从标准 PyTorch Eager 模型起步；若性能不足，首先尝试 `torch.compile`。
2. 若仍未达标，重构 Python 代码消除图断（Graph Breaks），使其更利于 `torch.compile`（其底层自动生成的正是 Triton 核函数，可作为定制起点）。
3. 针对 Profiler 定位出的热点算子，编写自定义 **Triton** 核函数。
4. 仅当需要突破编译器抽象上限、压榨最后几个百分点的硬件极限时，才下沉到 **CUDA C++**（或 Lecture 104 介绍的 **Gluon**）。

### 14.2 块级编程模型（Block-Level Paradigm）与调试工具

CUDA 将计算拆分为**两层**：先拆分为线程块（Block / CTA），每个块再拆分为独立执行标量运算的线程（Thread），同一 Block 内的线程运行在同一个 SM 上并共享 Shared Memory。而 Triton 仅将计算拆分为**一层**：即程序实例（Program，对应 GPU 的一个 Block），块内所有操作（加载、算术、存储、掩码）均以**向量/张量（Tile）**为单位表达。

考虑长度为 $n=6$ 的向量加法 `z = x + y`，设定块大小 `bs = 4`，因此需要启动 $\lceil 6/4 \rceil = 2$ 个块：

- **CUDA 标量线程模型**：启动 2 个 Block × 4 个 Thread，每个线程通过 `offs = block_id * bs + thread_id` 计算单个标量位置，用标量条件 `if (offs < n)` 保护越界读写。

![CUDA 模型中每个 Block 内各线程的标量变量（block_id、thread_id、offs、x/y/z 值）分布](/assets/images/lecture_014/images/2_cuda_variables.png)

- **Triton 向量块模型**：启动 2 个 Program（`pid = tl.program_id(0)` 取值 `0` 或 `1`），每个 Program 用 `offs = pid * bs + tl.arange(0, bs)` 构造长度 4 的向量偏移，用布尔向量 `mask = offs < n` 控制向量化的 `tl.load` 与 `tl.store`。

![Triton 模型中每个 Program 的向量化变量（pid、offs 向量、mask 布尔向量、加载/计算/写回向量）分布](/assets/images/lecture_014/images/3_triton_variables.png)

#### CPU 模拟调试（`TRITON_INTERPRET=1`）

必须在 `import triton` **之前**设置环境变量 `os.environ['TRITON_INTERPRET'] = '1'`，Triton 就会在 CPU 上模拟 GPU 的多 Program 执行，从而允许使用 `pdb`/`set_trace()` 与条件打印。Umer 提供的标准调试辅助函数如下<d-footnote>详见 `upstream/lecture_014/triton_util.py` 与 `A_Practitioners_Guide_to_Triton.ipynb`。</d-footnote>：

```python
import os
from IPython.core.debugger import set_trace

os.environ['TRITON_INTERPRET'] = '1'  # 必须在 import triton 之前设置

def check_tensors_gpu_ready(*tensors):
    for t in tensors:
        assert t.is_contiguous(), "A tensor is not contiguous"
        if not os.environ.get('TRITON_INTERPRET') == '1':
            assert t.is_cuda, "A tensor is not on cuda"

def test_pid_conds(conds, pid_0=[0], pid_1=[0], pid_2=[0]):
    '''支持 '=0', ',>1', '>1,=0' 等多维 pid 条件过滤'''
    pids = pid_0[0], pid_1[0], pid_2[0]
    conds = conds.replace(' ', '').split(',')
    for cond, pid in zip(conds, pids):
        if cond == '':
            continue
        op, threshold = cond[0], int(cond[1:])
        op = '==' if op == '=' else op
        if not eval(f'{pid} {op} {threshold}'):
            return False
    return True

def breakpoint_if(conds, pid_0=[0], pid_1=[0], pid_2=[0]):
    if test_pid_conds(conds, pid_0, pid_1, pid_2):
        set_trace()

def print_if(txt, conds, pid_0=[0], pid_1=[0], pid_2=[0]):
    if test_pid_conds(conds, pid_0, pid_1, pid_2):
        print(txt)

def cdiv(a, b):
    return (a + b - 1) // b
```

### 14.3 一维张量拷贝与索引纠错实战

传入 `@triton.jit` 核函数的 PyTorch Tensor 会被自动转换为指向首元素的设备指针（如 `x_ptr`），而编译期常量形状参数必须标注为 `tl.constexpr`。通过一个最小张量拷贝核函数，讲义展示了最常见的两种一维偏移错误：
1. 忘记加上 `pid` 偏移（`offs = tl.arange(0, bs)`）：所有 Program 重复读写 `[0, 1]`。
2. 错将步长乘以总长度 `n`（`offs = pid * n + tl.arange(0, bs)`）：除 `pid=0` 外其余全部越界被 `mask` 屏蔽。
3. 正确写法：`offs = pid * bs + tl.arange(0, bs)`。

```python
@triton.jit
def copy_k(x_ptr, z_ptr, n, bs: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * bs + tl.arange(0, bs)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(z_ptr + offs, x, mask=mask)
    print_if(f'pid = {pid} | offs = {offs}, mask = {mask}, x = {x}', '')

def copy(x, bs, kernel_fn):
    z = torch.zeros_like(x)
    check_tensors_gpu_ready(x, z)
    n = x.numel()
    grid = (cdiv(n, bs),)
    kernel_fn[grid](x, z, n, bs)
    return z
```

### 14.4 二维寻址、掩码与图像灰度化（`rgb2grey_k`）

处理二维张量（如 $4 \times 7$ 矩阵、块大小 $2 \times 2$）时，分别沿第 0 维和第 1 维生成 1D 偏移向量 `offs_0` 与 `offs_1`，通过广播外积相加得到 2D 内存偏移矩阵，并对两个 1D 越界掩码取逻辑与（`&`）形成 2D 掩码矩阵：

![4×7 矩阵在 2×2 分块下的二维偏移与二维掩码构造示意](/assets/images/lecture_014/images/4_offset_2d.png)

对于 `(C, H, W)` 平面存储的 RGB 图像，三个颜色通道分别位于基址 `+ 0*h*w`、`+ 1*h*w` 和 `+ 2*h*w`：

```python
@triton.jit
def rgb2grey_k(x_ptr, out_ptr, h, w, bs0: tl.constexpr, bs1: tl.constexpr):
    pid_0 = tl.program_id(0)
    pid_1 = tl.program_id(1)

    offs_0 = pid_0 * bs0 + tl.arange(0, bs0)  # [bs0]
    offs_1 = pid_1 * bs1 + tl.arange(0, bs1)  # [bs1]

    # 注：早期版本 CPU 模拟模式不支持 [:, None]，需改用 tl.expand_dims
    offs = w * offs_0[:, None] + offs_1[None, :]  # [bs0, bs1]

    mask_0 = offs_0 < h
    mask_1 = offs_1 < w
    mask = mask_0[:, None] & mask_1[None, :]      # 任一轴越界即屏蔽

    r = tl.load(x_ptr + 0 * h * w + offs, mask=mask)
    g = tl.load(x_ptr + 1 * h * w + offs, mask=mask)
    b = tl.load(x_ptr + 2 * h * w + offs, mask=mask)

    out = 0.2989 * r + 0.5870 * g + 0.1140 * b
    tl.store(out_ptr + offs, out, mask=mask)

def rgb2grey(x, bs):
    c, h, w = x.shape
    out = torch.empty((h, w), dtype=x.dtype, device=x.device)
    grid = lambda meta: (cdiv(h, meta['bs0']), cdiv(w, meta['bs1']))
    rgb2grey_k[grid](x, out, h, w, bs0=bs[0], bs1=bs[1])
    return out.view(h, w)
```

> **工程踩坑记录（Weirdness）**：在 `TRITON_INTERPRET=1` 模拟器中，部分版本存在两个已知限制：(1) `[:, None]` 切片需替换为 `tl.expand_dims(x, axis)`；(2) `float` 标量与 `uint8` 向量相乘在模拟器下会报错但在 GPU 实际编译执行时正常；(3) `tl.swizzle2d` 不支持 CPU 模拟。

#### 块级融合范式延伸：Fused Softmax

虽然 Lecture 14 的核心实战聚焦拷贝、2D 图像处理与矩阵乘，但在 Triton 块级模型下，**融合 Softmax（Fused Softmax）**是展示片上 SRAM 复用的经典范例：将每个 Program 映射到输入矩阵的一整行（`BLOCK_SIZE = triton.next_power_of_2(n_cols)`），仅从 HBM 执行一次 `tl.load`（越界位置填 `other=-float('inf')`），在寄存器/SRAM 中完成 `row_minus_max = row - tl.max(row, axis=0)`、`numerator = tl.exp(row_minus_max)`、`denominator = tl.sum(numerator, axis=0)` 与除法，最后一次 `tl.store` 写回，将原本 PyTorch Eager 中 3 次全局内存读写压缩为 1 读 1 写，理论带宽开销降低 $3\times$。

### 14.5 朴素分块矩阵乘法（Naive Matmul）

计算 $C = A \cdot B$，其中 $A \in \mathbb{R}^{M \times K}, B \in \mathbb{R}^{K \times N}, C \in \mathbb{R}^{M \times N}$。计算沿三个轴切分：
- **$M$ 轴**：由 Program 网格第 0 维 `pid_m = tl.program_id(0)` 切分，每块高 `bm`；
- **$N$ 轴**：由 Program 网格第 1 维 `pid_n = tl.program_id(1)` 切分，每块宽 `bn`；
- **公共归约轴 $K$**：不切分到网格维度，而在同一个 Program 内通过步长为 `bk` 的循环累加。

![矩阵乘法沿 M、N 维度的 Program 网格划分以及沿 K 维度的块内循环累加示意](/assets/images/lecture_014/images/5_matmul_split.png)

Triton 允许将可复用的索引/掩码辅助函数用 `@triton.jit` 修饰并在核函数内直接内联调用：

```python
@triton.jit
def get_1d_offset(size, n_prev_chunks):
    return n_prev_chunks * size + tl.arange(0, size)

@triton.jit
def get_2d_offset(offs_0, offs_1, stride_0, stride_1=1):
    return tl.expand_dims(offs_0, 1) * stride_0 + tl.expand_dims(offs_1, 0) * stride_1

@triton.jit
def get_1d_mask(offs, max_val):
    return offs < max_val

@triton.jit
def get_2d_mask(offs_0, offs_1, max_0, max_1):
    return (tl.expand_dims(offs_0, 1) < max_0) & (tl.expand_dims(offs_1, 0) < max_1)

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
    rm = get_1d_offset(size=bm, n_prev_chunks=pid_m)
    rn = get_1d_offset(size=bn, n_prev_chunks=pid_n)
    rk = get_1d_offset(size=bk, n_prev_chunks=0)

    offs_a = a_ptr + get_2d_offset(rm, rk, stride_am, stride_ak)
    offs_b = b_ptr + get_2d_offset(rk, rn, stride_bk, stride_bn)

    acc = tl.zeros((bm, bn), dtype=tl.float32)
    for _ in range(0, k, bk):
        # 生产环境中当 M/N/K 非块大小整数倍时，需加 mask 与 other=0.0 防止越界读入垃圾值
        a = tl.load(offs_a)
        b = tl.load(offs_b)
        acc += tl.dot(a, b, allow_tf32=False)  # 旧架构 GPU 需显式关闭 tf32
        offs_a += bk * stride_ak
        offs_b += bk * stride_bk

    c = c_ptr + get_2d_offset(rm, rn, stride_cm, stride_cn)
    mask = get_2d_mask(rm, rn, m, n)
    tl.store(c, acc, mask=mask)
```

> **内存安全提醒**：Lecture 14 课后 `Qs.md` 专门指出，若 $M, N, K$ 不能被 `bm, bn, bk` 整除，且 `tl.load(offs_a)` / `tl.load(offs_b)` 未加 `mask` 与 `other=0.0`，则可能读取越界地址或将未初始化内存引入累加器，这正是笔记本末尾 `3x4 @ 4x5` 偶尔返回错误结果的根本原因。

### 14.6 进阶优化：L2 Cache Swizzling（`GROUP_SIZE_M`）与 Auto-Tuning

Triton 编译器会自动优化**单个 Block 内部**的访存合并与共享内存布局，但**跨 Block 的调度顺序**必须由程序员掌控。当输出矩阵 $C$ 包含 $9 \times 9$ 个 Tile 时，若按默认行主序（Row-Major）并发发射前 9 个 Program：
- 它们位于输出矩阵第 0 行，仅复用 $A$ 的 1 条行带（9 个 Tile），却要读取 $B$ 的全部 9 条列带（81 个 Tile），共计 **90 次**不重复的块读取。
- 若采用 **分组重排（Super-Grouping / Swizzling，`GROUP_SIZE_M = 3`）**，前 9 个 Program 构成一个 $3 \times 3$ 方形子网格，只需读取 $A$ 的 3 条行带（27 个 Tile）与 $B$ 的 3 条列带（27 个 Tile），总计仅需 **54 次**不重复块读取，显著提升 L2 Cache 命中率。

![朴素行主序调度（90 块读取）与 3×3 分组调度（54 块读取）的 L2 缓存数据复用对比](/assets/images/lecture_014/images/6_matmul_order.png)

实现原理是对 Program ID 做**重映射（Swizzling）**：在每个包含 `group_sz` 行的水平条带内，沿列方向先遍历完 `group_sz` 个行块，再前进到下一列。下图展示了 $5 \times 4$ 个块（对应 $5 \times 7$ 元素矩阵）在 `group_sz = 3` 下的序号重排结果：

![行主序（左）与 group_size=3 分组 Swizzling（右）的块执行序号映射示例](/assets/images/lecture_014/images/7_swizzling_exmple.png)

Triton 提供内置原语 `tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, group_sz)`（等价于显式展开的一维 `pid` 分组公式）。结合 `@triton.autotune`，我们可以对块尺寸（`bm, bn, bk`）、分组大小（`group_sz`）、软件流水级数（`num_stages`）及每块 Warp 数（`num_warps`）自动寻优，并通过 `key=['m', 'n', 'k']` 按输入矩阵尺寸缓存最优配置：

```python
@triton.autotune(
    configs=[
        triton.Config({'bm': 128, 'bn': 256, 'bk': 64, 'group_sz': 8}, num_stages=3, num_warps=8),
        triton.Config({'bm': 64,  'bn': 256, 'bk': 32, 'group_sz': 8}, num_stages=4, num_warps=4),
        triton.Config({'bm': 128, 'bn': 128, 'bk': 32, 'group_sz': 8}, num_stages=4, num_warps=4),
        triton.Config({'bm': 128, 'bn': 64,  'bk': 32, 'group_sz': 8}, num_stages=4, num_warps=4),
        triton.Config({'bm': 64,  'bn': 128, 'bk': 32, 'group_sz': 8}, num_stages=4, num_warps=4),
        triton.Config({'bm': 128, 'bn': 32,  'bk': 32, 'group_sz': 8}, num_stages=4, num_warps=4),
        triton.Config({'bm': 64,  'bn': 32,  'bk': 32, 'group_sz': 8}, num_stages=5, num_warps=2),
        triton.Config({'bm': 32,  'bn': 64,  'bk': 32, 'group_sz': 8}, num_stages=5, num_warps=2),
    ],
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
    pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, group_sz)

    rm = get_1d_offset(size=bm, n_prev_chunks=pid_m)
    rn = get_1d_offset(size=bn, n_prev_chunks=pid_n)
    rk = get_1d_offset(size=bk, n_prev_chunks=0)

    offs_a = a_ptr + get_2d_offset(rm, rk, stride_am, stride_ak)
    offs_b = b_ptr + get_2d_offset(rk, rn, stride_bk, stride_bn)

    acc = tl.zeros((bm, bn), dtype=tl.float32)
    for _ in range(0, k, bk):
        a = tl.load(offs_a)
        b = tl.load(offs_b)
        acc += tl.dot(a, b, allow_tf32=False)
        offs_a += bk * stride_ak
        offs_b += bk * stride_bk

    c = c_ptr + get_2d_offset(rm, rn, stride_cm, stride_cn)
    mask = get_2d_mask(rm, rn, m, n)
    tl.store(c, acc, mask=mask)
```

性能评估使用 `@triton.testing.perf_report` 搭配 `triton.testing.do_bench(..., quantiles=[0.5, 0.2, 0.8])`，并可结合 Nsight Compute 命令 `ncu --target-processes all your_python_file.py` 深入诊断 SM 利用率、L2 命中率与寄存器/共享内存占用瓶颈。

---

## Lecture 18: PyTorch 融合核函数实战（Fused Kernels: DLRM 与 LoRA）

> 主讲人：Kapil Sharma (Software Engineer @ Meta) · 原始材料：`upstream/lecture_018/FusedKernels.ipynb`、`model.py`、`lora_on_simple_mlp.py`、`kernels/`

本讲跳出纯 LLM 语境，以工业级推荐系统模型 **DLRM（Deep Learning Recommendation Model）** 和 **LoRA-on-MLP** 为实战载体，完整演示「Profiling 定位瓶颈 → 算法与数据流修复 → `torch.compile` 自动生成融合 Triton 核 → 逆向解读并手写定制 Triton/CUDA 融合核」的工程闭环。

### 18.1 DLRM 架构、计算图与系统瓶颈

DLRM 在 Criteo 点击率预测数据集（13 个稠密整数特征 + 26 个匿名稀疏类别特征）上由四个核心模块组成：
1. **DenseArch（底部 MLP）**：处理 13 维稠密特征，输出维度 $D$（如 `13-512-256-64-16`）。
2. **SparseArch（稀疏嵌入层）**：26 个类别特征各自查表 `nn.Embedding`，输出 $S$ 个平均维度为 $E$ 的嵌入向量。
3. **DenseSparseInteractionLayer（特征交互层）**：将稠密输出与稀疏嵌入拼接后，通过 `torch.bmm(concat, concat.transpose(1, 2))` 计算两两内积交互，交互输出规模呈二次方增长 $O((D \cdot S \cdot E)^2)$（实现中拼接后维度为 $C_{\text{cat}} = D + \sum_i E_i$，外积展平后为 $C_{\text{cat}}^2$）。
4. **PredictionLayer（顶部 MLP + Sigmoid）**：将展平后的交互特征映射为点击概率（如 `512-256-1` + `Sigmoid`）。

![DLRM 整体架构图：底部 Dense MLP、并行 Sparse Embedding 表、特征点积交互层与顶部预测 MLP](/assets/images/lecture_018/data/dlrm_model.png)

通过 `torch.onnx.export` 导出并在 Netron 中可视化，可以直观看到大量零散的稀疏查表、拼接、矩阵乘与逐点激活节点——这些碎片化算子正是核函数融合（Kernel Fusion）的理想目标：

![DLRM 模型计算图（Netron 可视化）：展示稠密分支、26 路稀疏分支、交互层与预测层的算子拓扑](/assets/images/lecture_018/data/model_graph.png)

### 18.2 Eager 模式 Profiling、`CUDA_LAUNCH_BLOCKING` 陷阱与哈希优化

在初始 Baseline 训练中，使用 PyTorch Profiler + TensorBoard（`tensorboard --logdir tb_logs`）和 `chrome://tracing` 剖析 Trace，会发现一个极具迷惑性的现象：**`Tensor.item()`（底层算子 `aten::_local_scalar_dense`）占据了绝大部分表面耗时**。

其根本原因在于 **CUDA Kernel 发射是异步的**：CPU 迅速将前向/反向所有算子排入 CUDA Stream 队列，直到遇到 `loss.item()` 等需要把结果拷贝回 Host CPU 的同步点时，CPU 才被迫阻塞等待前面所有未完成的 GPU Kernel 执行完毕，导致 Profiler 把整段 GPU 等待时间错误归因到 `.item()` 上。

使用 `CUDA_LAUNCH_BLOCKING=1` 可以强制每次 Kernel 启动后同步，从而**在调试阶段暴露出真实耗时算子**（但切忌在生产环境开启，因为它会彻底破坏 CPU-GPU 流水线重叠并放大发射延迟）。定位后发现，真正的性能黑洞是 `SparseArch.index_hash` 的朴素实现：

1. **初始版本（灾难性瓶颈）**：`self.mapping` 存为 Python 列表，每次 `forward` 在循环内临时构造 `torch.tensor(tokenizer_values).reshape(1, -1).cuda()`，触发高频 Host-to-Device 内存拷贝与张量重排。
2. **一阶改进**：在 `__init__` 中一次性将 `self.mapping` 放置到 GPU 上，并在 `forward` 中用零拷贝的 `.view(1, -1)` 替代 `.reshape()`。
3. **二阶改进（Modulus Hash）**：用向量化的取模哈希 `(tensor + 1) % self.cardinality_tensor` 替代逐特征 `==` 广播比较与 `argmax` 查找，大幅压缩 `SparseArch` 的 Kernel 数量与延迟。

![朴素取模哈希实现下的 PyTorch Profiler Trace：算子分散且存在较多同步与调度空隙](/assets/images/lecture_018/perf_screenshots/naive_modulus_hash.png)

![向量化优化后的 Modulus Hash Profiler Trace：单次向量化取模覆盖全部稀疏特征，大幅缩短稀疏前处理耗时](/assets/images/lecture_018/perf_screenshots/optimized_modulus_hash.png)

### 18.3 `torch.compile` 实战：从 Eager 到自动生成 Triton 融合核

对 DLRM 启用 `torch.compile(dlrm, backend="inductor", fullgraph=True)`，并配合诊断环境变量：

```bash
TORCH_COMPILE_DEBUG_DIR=./logs \
TORCH_LOGS=recompiles,+dynamo,inductor,guards,graph_breaks \
python model.py

# 导出 Inductor 生成的完整 Triton 源码与调度代码
TORCH_LOGS=output_code CUDA_LAUNCH_BLOCKING=1 \
python model_train.py --config ./model_hyperparameters_main.json --use_torch_compile
```

将模型扩展至标准 Kaggle 规模（`--arch-mlp-bot="13-512-256-64-16"`，`--arch-mlp-top="512-256-1"`）后，对比 Eager 模式与 `torch.compile` 模式的 Trace：
- **Eager 模式**：随着底部与顶部 MLP 变宽，瓶颈从稀疏层转移至 `PredictionLayer`（Top MLP + Sigmoid），且大量逐点算子（bias add、ReLU、concat、sigmoid、squeeze）各自独立读写 HBM。
- **`torch.compile` 模式**：TorchDynamo 捕获完整计算图，TorchInductor 将碎片算子自动融合为 `fused_relu`、`fused_cat`、`fused_embedding`、`fused_sigmoid_squeeze` 等 Triton 核函数，并使用 `reinterpret_tensor` 实现零拷贝视图重解释，同时实现 **GPU 利用率上升** 与 **显存峰值下降**（中间激活无需落盘到 HBM）。

![完整规模 DLRM 在 Eager 模式下的 PyTorch Profiler Trace：PredictionLayer 与碎片化逐点算子成为主要瓶颈](/assets/images/lecture_018/perf_screenshots/full_model_eager_view.png)

![完整规模 DLRM 经 torch.compile 编译后的 PyTorch Profiler Trace：算子融合显著压缩 Kernel 数量并提升 GPU 紧凑度](/assets/images/lecture_018/perf_screenshots/full_model_torch_compiled.png)

放大 CUDA Stream 时间轴，可以清晰看到 TorchInductor 调度执行的自定义 Triton 融合核函数：

![torch.compile 在 CUDA Stream 上调度执行自动生成的自定义 Triton 融合核函数 Trace 视图](/assets/images/lecture_018/perf_screenshots/torch_compile_triton_kernels.png)

#### 解读并改写 Inductor 生成的 `pointwise_add_relu` 融合核

Kapil 指出：**`torch.compile` 是学习编写 Triton 核函数的最佳导师**。观察 Inductor 为 `ReLU(X @ W + bias)` 后半段生成的 `pointwise_add_relu_fusion_512` 核函数，可以看到几个关键优化细节：
- `in_out_ptr0` 就地复用输出缓冲区（In-place update），省去一次额外显存分配；
- 对 1D 偏置向量 `in_ptr0` 使用 `x0 = xindex % 512` 实现隐式广播，并显式附加 `eviction_policy='evict_last'`，提示 L2 Cache 尽量保留高频复用的偏置向量而不被大张量流式读写冲刷；
- 可直接将其翻译为对等的 CUDA C++ 核函数并通过 `torch.utils.cpp_extension.load_inline` 编译集成。

```python
@triton.jit
def pointwise_add_relu_fusion_512(in_out_ptr0, in_ptr0, XBLOCK: tl.constexpr):
    xnumel = 65536  # 128 x 512
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = xindex % 512  # 沿输出通道维度广播 1D bias
    tmp0 = tl.load(in_out_ptr0 + x2, xmask)
    tmp1 = tl.load(in_ptr0 + x0, xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.maximum(0, tmp2)
    tl.store(in_out_ptr0 + x2, tmp3, xmask)
```

### 18.4 案例研究：LoRA-on-MLP 融合核与跨块融合边界

**LoRA（Low-Rank Adaptation）** 将预训练线性层的权重更新重参数化为低秩分解 $\Delta W = \alpha A B$（其中 $A \in \mathbb{R}^{d_{\text{in}} \times r}, B \in \mathbb{R}^{r \times d_{\text{out}}}, r \ll \min(d_{\text{in}}, d_{\text{out}})$），冻结原始权重 $W$，前向计算为 $y = \sigma(x W^T + b + \alpha (x A B))$。

![LoRA 低秩自适应重参数化结构示意图：冻结主干权重 W，并行训练低秩矩阵 A 与 B 并相加融合](/assets/images/lecture_018/data/lora.png)

对两层 `LinearWithLoRA` MLP（第一层接 ReLU，第二层接 Sigmoid）运行 `TORCH_LOGS=output_code python lora_on_simple_mlp.py` 后，查看 `torch_compile_generated_triton.py`：
- 三个矩阵乘法（主干 `X @ W1.T`、低秩 `X @ A1`、`xa1 @ B1`）仍交由高度优化的 cuBLAS (`extern_kernels.mm`) 执行；
- 紧随其后的 `bias 加法 + alpha 缩放 + LoRA 分支相加 + 激活函数（ReLU / Sigmoid）` 被融合为单个逐点 Triton 核 `triton_poi_fused_add_mul_relu_0` 和 `triton_poi_fused_add_mul_sigmoid_1`。

基于 Inductor 输出，我们可以将其重构为更通用、支持编译期分支裁剪（`activation: tl.constexpr`）的 Triton 融合核（`kernels/triton_fused_add_mul_activation.py`）：

```python
@triton.jit
def fused_add_mul_activation_kernel(
    x_ptr, bias_ptr, in_ptr,
    num_weights: tl.constexpr,
    xnumel: tl.constexpr,
    multiplier: tl.constexpr,
    activation: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    xoffset = tl.program_id(0) * BLOCK_SIZE
    index = xoffset + tl.arange(0, BLOCK_SIZE)[:]
    mask = index < xnumel
    bias_index = index % num_weights
    tmp0 = tl.load(x_ptr + index, mask)
    tmp1 = tl.load(bias_ptr + bias_index, mask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr + index, mask)
    # 亦可使用 tl.math.fma(multiplier, tmp3, tmp0) + tmp1 映射单条 FMA 指令
    activ_input = multiplier * tmp3 + tmp0 + tmp1
    if activation == "sigmoid":
        ma_result = tl.sigmoid(activ_input)
    elif activation == "relu":
        ma_result = tl.maximum(0, activ_input)
    tl.store(x_ptr + index, ma_result, mask)
```

对应的 CUDA C++ 实现（`kernels/src/fused_kernels_lora_on_mlp.cu`）则以线程粒度逐元素完成同样逻辑：

```cpp
__global__ void fused_add_mul_relu_kernel(
    float *dense_in_out_ptr, const float *scalar_ptr, const float *dense_ptr,
    const int num_weights, const int xnumel, const double multiplier
) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < xnumel) {
        int scalar_index = index % num_weights;
        float tmp0 = dense_in_out_ptr[index];
        float tmp1 = scalar_ptr[scalar_index];
        float tmp3 = dense_ptr[index];
        dense_in_out_ptr[index] = max(0.0f, static_cast<float>(multiplier) * tmp3 + tmp0 + tmp1);
    }
}
```

#### 核心反例：为什么不能把整个两层 MLP 简单融合成单个分块 Kernel？

一个自然的想法是把 `Linear1 + ReLU + Linear2 + Sigmoid` 全部塞进单个 Triton Kernel：每个块算完第一层的局部块 `step4 = ReLU(tl.dot(block_bn, block_nw1) + b1)` 后，直接紧接着与 `W2` 的局部块做 `tl.dot(step4, block_w1w2)`。

![错误的全 MLP 单核融合示意：相邻两层矩阵乘之间存在跨 Block 的全局归约依赖，不能直接局部串联](/assets/images/lecture_018/data/fused_lora_on_mlp.png)

**这在数学上是错误的**：第二层矩阵乘 $Z = H W_2$ 的每一个输出元素需要**第一层输出 $H$ 的完整行**（全部 $W_1$ 输出通道）；但单块算出的 `step4` 只是该行沿通道维度的一个切片（而且在完成整条 $K$ 轴归约前尚未得到正确的 ReLU 输入，非线性激活 $\text{ReLU}(\sum_k A_k B_k) \neq \sum_k \text{ReLU}(A_k B_k)$）。此外，CUDA/Triton 中没有跨所有 CTA 的廉价全局同步原语。

因此，**合法的局部融合（Partial MLP Fusion）** 必须以完整的矩阵乘归约边界为界：将 `GEMM1 + Bias1 + ReLU`（epilogue 融合）作为第一个核，或当中间隐藏维度足够小且整行可完全驻留在一个 CTA 的寄存器/SRAM 内时，才可将第二层计算融进同一 CTA。

![合法的局部 MLP 融合边界示意：保持矩阵乘完备归约语义，将逐点偏置与激活融合进 GEMM Epilogue](/assets/images/lecture_018/data/fused_partial_mlp.png)

---

## Lecture 29: Triton 编译器内部原理与 MLIR（Triton Internals）

> 主讲人：Kapil Sharma (Software Engineer @ Meta) · 原始材料：`upstream/lecture_029/presentation.md`、`vector_add.py`

### 29.1 对比参照：CUDA NVCC 编译工具链

理解 Triton 编译器的最佳参照是标准 NVIDIA `nvcc` 编译管线：`nvcc` 首先将 `.cu` 源文件分离为 **Host C/C++ 代码**（交给 `g++`/`clang` 编译）和 **Device GPU 代码**。设备代码经过两阶段编译：
1. C++ 预处理器与 **`cicc`** 将 CUDA C++ 前端优化并编译为架构无关的虚拟汇编 **PTX（Parallel Thread Execution）**；
2. **`ptxas`** 将 PTX 针对具体 SM 架构（如 `sm_89`、`sm_90`）执行寄存器分配与指令调度，生成原生机器码 **SASS** 并打包为 ELF 格式的 **CUBIN / fatbinary**。

![NVCC 编译工具链内部结构：Host/Device 分离、cicc 生成 PTX、ptxas 生成 SASS/CUBIN 并链接为可执行文件](/assets/images/lecture_029/assets/nvcc_structure.png)

### 29.2 Triton 多阶段编译架构与多硬件后端

Triton 于 2022 年用 **MLIR（Multi-Level Intermediate Representation，LLVM 生态）** 彻底重写了编译器后端。其完整编译管线将 Python DSL 逐级降级（Lowering）到目标硬件可执行代码：

$$\text{Python AST} \longrightarrow \text{TTIR (Triton IR)} \longrightarrow \text{TTGIR (Triton GPU IR)} \longrightarrow \text{LLVM IR} \longrightarrow \text{PTX / AMDGCN} \longrightarrow \text{CUBIN / HSACO}$$

![Triton 从 Python DSL 经由 TTIR、TTGIR、LLVM IR 最终编译到 PTX 与 CUBIN 的逐级降级流水线](/assets/images/lecture_029/assets/triton-python-to-ptx.png)

在 PyTorch 生态中，`torch.compile` 构成了更上层的协作链路：`PyTorch 模型 → TorchDynamo (FX Graph) → TorchInductor (生成 Triton Python 源码) → Triton MLIR 编译器 → 目标 GPU 机器码`：

![PyTorch 编译器栈与 Triton 编译器的端到端衔接全景（PyTorch Conference 架构图）](/assets/images/lecture_029/assets/triton-compiler-pytorch-conf.png)

得益于 MLIR 将硬件无关的块级语义（TTIR）与硬件相关的并发布局（TTGIR）清晰解耦，Triton 原生支持多厂商后端（NVIDIA CUDA/PTX、AMD ROCm/HIP、Intel XPU/SPIR-V 以及 CPU 后端），各硬件驱动通过独立插件提供 CUBIN/二进制加载与启动器绑定：

![Triton 基于 MLIR 方言解耦的多硬件后端架构（NVIDIA、AMD、Intel 等）](/assets/images/lecture_029/assets/backends.png)

### 29.3 编译产物转储、缓存机制与运行时加载

既可以使用 CLI 工具离线编译导出 `.c`/`.h` 启动封装和全部中间 IR，也可以在 Python JIT 运行后直接通过 `compiled_kernel.asm` 字典提取：

```bash
# 离线 AOT 编译并转储产物到 TRITON_CACHE_DIR (~/.triton/cache)
python3 triton/python/triton/tools/compile.py \
  --kernel-name add_kernel \
  --signature "*fp32,*fp32,*fp32,i32,64" \
  --grid=1024,1024,1024 \
  vector_add.py

# 转储每一个 MLIR Pass 前后的完整 IR 变换轨迹
MLIR_ENABLE_DUMP=1 python vector_add.py
```

```python
compiled_kernel = add_kernel[grid](x, y, output, size, BLOCK_SIZE=1024)
print(compiled_kernel.asm.keys())
# dict_keys(['llir', 'ttgir', 'ttir', 'ptx', 'cubin'])

from triton.tools.disasm import get_sass
print(get_sass(compiled_kernel.asm["cubin"]))
```

**JIT 运行时加载机制**：
1. 编译器按源码、参数签名与硬件目标计算哈希，通过 `CacheManager` 将 `.ttir`、`.ttgir`、`.llir`、`.ptx`、`.cubin` 落盘到 `TRITON_CACHE_DIR`。
2. 硬件驱动模块调用 `triton.runtime.build` / `compile_module_from_src` 动态编译导出两个 C 扩展共享库：`cuda_utils.so` 与 `__triton_launcher.so`。
3. 运行时驱动通过 CUDA Driver API（`cuModuleLoadData` / `cuLaunchKernel`）将 ELF 格式的 `.cubin` 内联加载至 GPU。对磁盘 `.cubin` 文件可使用 `readelf -a`、`cuobjdump add_kernel.cubin -sass -ptx` 或 `nvdisasm -gi add_kernel.cubin` 反汇编检查。

### 29.4 MLIR 方言、Pass 管线与 `add_kernel` IR 逐行解剖

MLIR 允许编译器定义多组**方言（Dialects）**与声明式 **TableGen（`.td`）** 模板来自动生成 Pass 脚手架。Triton 的优化管线按层级分为四类 Pass：

| Pass 层级 | 代表性 Pass | 核心变换与硬件意义 |
| :--- | :--- | :--- |
| **MLIR 通用 Pass** | `SCCP`、`SymbolDCE`、`Inliner`、`Canonicalizer`、`CSE`、`LICM` | 稀疏条件常量传播、死代码消除、公共子表达式消除（如 `d = b+c` 复用 `a = b+c`）、循环不变量外提 |
| **TTIR（Triton Dialect）** | `TritonCombineOps`、`TritonReorderBroadcast`、`TritonRewriteTensorPointer`、`TritonLoopUnroll` | 将 `dot(a,b,0)+c` 合并为 `dot(a,b,c)`；合并嵌套 `addptr`；将 `broadcast`/`splat` 移至逐点算子之后减少计算量；消解 `tt.make_tensor_ptr`/`tt.advance` |
| **TTGIR（TritonGPU Dialect）** | `Coalescing`、`OptimizeThreadLocality`、`AccelerateMatmul`、`RemoveLayoutConversions`、`OptimizeDotOperands`、`Pipeline` | 插入布局属性（`#blocked`、`#mma`、`#shared`）；合并全局访存；将 `tt.dot` 映射至 Tensor Core MMA；消除冗余布局转换；按 `num_stages` 生成异步软件流水线 |
| **TritonNvidiaGPU Dialect** | `PlanCTA`、`TMA Lowering`、`WGMMA` | 针对 Hopper/Blackwell 进行 CTA Cluster 规划、TMA 异步张量加载降级与 Warp Group 矩阵乘指令生成 |

以下是 `vector_add` 核函数（`BLOCK_SIZE=1024`, `sm_89`）在 TTGIR 阶段的完整 IR 片段：

```mlir
#blocked = #triton_gpu.blocked<{
  sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]
}>
module attributes {
  "triton_gpu.num-ctas" = 1 : i32,
  "triton_gpu.num-warps" = 4 : i32,
  triton_gpu.target = "cuda:89",
  "triton_gpu.threads-per-warp" = 32 : i32
} {
  tt.func public @add_kernel(
    %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32},
    %arg3: i32 {tt.divisibility = 16 : i32}
  ) {
    %c1024_i32 = arith.constant 1024 : i32
    %0 = tt.get_program_id x : i32
    %1 = arith.muli %0, %c1024_i32 : i32
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
    %3 = tt.splat %1 : i32 -> tensor<1024xi32, #blocked>
    %4 = arith.addi %3, %2 : tensor<1024xi32, #blocked>
    %5 = tt.splat %arg3 : i32 -> tensor<1024xi32, #blocked>
    %6 = arith.cmpi slt, %4, %5 : tensor<1024xi32, #blocked>
    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %8 = tt.addptr %7, %4 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %9 = tt.load %8, %6 : tensor<1024x!tt.ptr<f32>, #blocked>
    %10 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %11 = tt.addptr %10, %4 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    %12 = tt.load %11, %6 : tensor<1024x!tt.ptr<f32>, #blocked>
    %13 = arith.addf %9, %12 : tensor<1024xf32, #blocked>
    %14 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
    %15 = tt.addptr %14, %4 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
    tt.store %15, %13, %6 : tensor<1024x!tt.ptr<f32>, #blocked>
    tt.return
  }
}
```

可以看到三个关键设计特征：
- **`tt.divisibility = 16`**：指针与长度均按 16 字节对齐，允许编译器生成 128-bit 向量化访存指令（`LDG.E.128` / `STG.E.128`），与 `#blocked` 中的 `sizePerThread = [4]`（4 个 `fp32` = 16 字节）完美呼应。
- **标量到张量的显式广播（`tt.splat`）**：基指针 `%arg0` 与块起始偏移 `%1` 通过 `tt.splat` 广播为带 `#blocked` 布局的 1024 维张量，再与 `tt.make_range` 相加。
- **硬件并发配置**：4 个 Warp × 32 线程 × 每线程 4 元素 = 512 元素/轮，因此 1024 元素的 Block 由每线程循环处理 2 轮向量化读写完成。

![MLIR 中 add_kernel 的静态单赋值（SSA）数据流与带布局属性的张量操作可视化图](/assets/images/lecture_029/assets/mlir_visualized.png)

### 29.5 深入一个 GPU Pass：`TritonGPUAccelerateMatmul`

在 `make_ttgir` Python 编排中，`passes.ttgpuir.add_accelerate_matmul(pm)` 负责将通用阻塞布局（Blocked Layout）下的 `tt.dot` 转换为硬件 Tensor Core 兼容的 MMA 布局。其定义分为两部分：
1. **TableGen 描述（`Passes.td`）**：声明 Pass 名称、作用在 `mlir::ModuleOp` 上及所依赖方言（`TritonGPUDialect`、`TritonNvidiaGPUDialect`、`TritonDialect`），由 `mlir-tblgen` 自动生成 C++ 基类 `TritonGPUAccelerateMatmulBase`。
2. **C++ 重写逻辑**：查询目标 SM 的 Compute Capability，通过 `mlir::RewritePatternSet` 注册 `BlockedToMMA` 模式，调用 `applyPatternsAndFoldGreedily` 贪心应用重写，最后调用 `decomposeMixedModeDotOp` 拆解硬件不原生支持的混合精度 `dot` 操作：

```cpp
class TritonGPUAccelerateMatmulPass
    : public impl::TritonGPUAccelerateMatmulBase<TritonGPUAccelerateMatmulPass> {
public:
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();
    auto computeCapability = getNVIDIAComputeCapability(m);

    mlir::RewritePatternSet patterns(context);
    patterns.add<BlockedToMMA>(context, computeCapability);
    if (applyPatternsAndFoldGreedily(m, std::move(patterns)).failed()) {
      signalPassFailure();
    }
    decomposeMixedModeDotOp(m, computeCapability);
  }
};
```

---

## Lecture 104: Gluon — 带底层控制的分块 GPU 编程语言

> 主讲人：Peter Bell, Mario Lezcano, Keren Zhou (OpenAI) · 原始材料：`upstream/lecture_104/gluon.pdf`

### 104.1 动机：为什么 Blackwell 时代需要 Gluon？

在 **Ampere（SM80）** 架构上，GEMM 核函数通常采用**非 Warp 特化（Non-Warp-Specialized）** 的对称执行方式：CTA 内的所有 Warp（Warp 0–3）并行执行完全相同的 `load A → load B → sync → mma → epilogue` 流程，这与 Triton 的块级抽象高度契合。

然而在 **Hopper（SM90）** 与 **Blackwell（SM100）** 架构上，为了压榨硬件极限（Speed-of-Light, SOL），必须采用 **Warp Specialization（Warp 特化）**：不同 Warp 分工承担截然不同的角色——例如 Warp 4 专门负责发起 TMA 异步加载（Producer），Warp 5 专门向 Tensor Core 发射异步 `tcgen05.mma`（MMA Consumer），Warp 0–3 专门负责从 Tensor Memory 读出结果并执行 Epilogue 写回。

这种异步异构流水线与 Triton 隐式统一的块级抽象产生根本错位：即使开启 `warp_specialize=True`，编译器启发式调度仍可能错过最优指令排布。因此 OpenAI 推出了与 Triton 同源、位于更低抽象层的 Python DSL —— **Gluon**。

### 104.2 Gluon 语言设计与抽象边界

Gluon 的核心目标是在保留 Python/Triton 开发效率与部分编译器安全保障的前提下，向核函数专家开放显式硬件控制（代价是**放弃跨架构自动可移植性**且编写难度更高）：

| 特性维度 | Triton | Gluon | CuTe DSL |
| :--- | :--- | :--- | :--- |
| **核心抽象** | 抽象分块（Abstract Tiles） | 带显式布局的分块（Tiles w/ Layouts） | PTX + Layout 工具集 |
| **编程层级** | Block 级 | Warp Partition 级（显式 Warp 特化） | Thread 级 |
| **典型性能** | ~80% SOL 或更高 | **100% SOL** | **100% SOL** |
| **多厂商支持** | 支持（NVIDIA / AMD 等） | 支持 | 否（NVIDIA 专用） |
| **跨代可移植性** | 是 | 否（绑定具体硬件特性） | 否 |
| **布局数学体系** | 对用户隐藏 | **Linear Layouts（$\mathbb{F}_2$ 线性代数）** | CuTe Layouts（层级整数步长） |

#### 五大核心语言原语

1. **显式张量布局（Tensor Layouts）**：每个张量在寄存器中的线程分布由 `layout` 显式指定（如 `BlockedLayout`、`SliceLayout`、`DistributedLinearLayout`，亦可局部使用 `AutoLayout` / `CoalescedLayout` 延迟决定），程序员可精确控制何时触发 `gl.convert_layout` 或重计算：
```python
@gluon.jit
def inplace_abs(x_ptr, BLOCK: gl.constexpr, layout: gl.constexpr):
    idxs = gl.arange(0, BLOCK, layout=layout)
    x = gl.load(x_ptr + idxs)
    gl.store(x_ptr + idxs, gl.abs(x))
```
2. **Fork-Join 模型的 Warp Specialization（`gl.warp_specialize`）**：将 CTA 划分为一个默认分区（Default Partition）和若干 Worker 分区，每个分区独立运行自己的子核函数，并在结束后汇合（Continuation）。
3. **编译期静态共享内存分配器（`gl.allocate_shared_memory`）**：支持显式 `SwizzledSharedLayout` 及用于多级软件流水线的动态槽位索引 `.index(stage)`：
```python
smem = gl.allocate_shared_memory([3, BLOCK], layout=SwizzledSharedLayout(...))
smem.index(0).store(x)
y = smem.index(0).load(layout)
```
4. **一等硬件原语（Hardware Intrinsics）**：直接暴露 `mbarrier`、`tma.async_load`、Tensor Core MMA（`tcgen05_mma`）等异步硬件指令：
```python
from triton.experimental.gluon.language.nvidia.blackwell import mbarrier, tma

@gluon.jit
def load_with_tma(desc, coords, layout):
    bar = mbarrier.allocate_mbarrier()
    smem = gl.allocate_shared_memory(...)
    mbarrier.init(bar, count=1)
    mbarrier.expect(bar, desc.nbytes_per_cta)
    tma.async_load(desc, coords, bar, smem)
    mbarrier.wait(bar, phase=0)
    return smem.load(layout)
```
5. **不可变聚合抽象（`@gluon.aggregate`）**：将数据与方法封装为不可变结构体（如管理循环缓冲区阶段翻转的 `BarrierCounter`），配合 `@gluon.must_use_result` 防止忘记接收更新后的状态：
```python
@gluon.aggregate
class BarrierCounter:
    index: gl.tensor
    phase: gl.tensor
    num_barriers: gl.constexpr

    @gluon.must_use_result
    @gluon.jit
    def increment(self):
        next_index = self.index + 1
        rollover = next_index == self.num_barriers
        index = gl.where(rollover, 0, next_index)
        phase = gl.where(rollover, self.phase ^ 1, self.phase)
        return BarrierCounter(index, phase, self.num_barriers)
```

#### Gluon 编译器依然自动承担的重活

Gluon 并非裸写 PTX，编译器仍为开发者自动完成四项繁琐且易错的底层任务：
- **复杂操作降级与展开**：自动将 `gl.load`（带掩码与填充）、`gl.convert_layout`、`gl.sum` 降级为最优指令序列，并把单个大 Tile 的 `tma.async_load` 或 `tcgen05_mma` 展开为多条硬件指令；
- **静态共享内存复用**：对互斥分支中的 `smem1` 与 `smem2` 自动进行生命周期分析，总占用仅为 $\max(\text{smem1.nbytes}, \text{smem2.nbytes})$；
- **隐式同步屏障插入**：在 `smem.store(x)` 后紧接不同布局的 `smem.load(y_layout)` 时自动插入 `bar.sync`；
- **异步代理围栏插入（Async-Proxy Fence）**：在常规线程写入 `smem.store(result)` 与异步 TMA 写回 `tma.async_store(...)` 之间自动插入异步代理内存屏障。

### 104.3 线性布局（Linear Layouts）深度剖析

过去 Triton 维护了大量彼此孤立的布局类（`BlockedLayout`、`SliceLayout`、各代 `mma.sync` 布局、AMD WMMA 布局、`NVMMASharedLayout`、`SwizzledSharedLayout`、`TensorMemoryLayout`），导致布局转换代码 bug 频发。

OpenAI 在论文 *Linear Layouts: Robust Code Generation of Efficient Tensor Computation Using $\mathbb{F}_2$*<d-footnote>参见 [arXiv:2505.23819](https://arxiv.org/pdf/2505.23819)，也是 Gluon 与新版 Triton 后端的统一数学底座。</d-footnote> 中提出：**任何硬件数据布局本质上都是二元有限域 $\mathbb{F}_2 = \{0, 1\}$ 上的线性映射**（其中加法为按位异或 $\oplus$ / XOR，乘法为按位与 $\&$ / AND）。

具体而言，一个 `DistributedLinearLayout` 用基向量列表定义了从硬件坐标比特位（寄存器号 `reg`、Warp 内线程号 `lane`、CTA 内 Warp 号 `warp`）到逻辑张量坐标的二进制矩阵映射：

- **16×16 阻塞布局等价表示**：
  `BlockedLayout(size_per_thread=[2, 2], threads_per_warp=[4, 8], warps_per_cta=[2, 1], order=[1, 0])` 完全等价于：
  ```python
  ttgl.DistributedLinearLayout(
      reg_bases=[[0, 1], [1, 0]],
      lane_bases=[[0, 2], [0, 4], [0, 8], [2, 0], [4, 0]],
      warp_bases=[[8, 0]],
      shape=[16, 16]
  )
  ```
- **Tensor Core `mma.sync` 布局表示**：
  `NVMMADistributedLayout(version=[2, 0], warps_per_cta=[4, 1], instr_shape=[16, 8])` 等价于：
  ```python
  ttgl.DistributedLinearLayout(
      reg_bases=[[0, 1], [8, 0], [0, 8]],
      lane_bases=[[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]],
      warp_bases=[[16, 0], [32, 0]],
      shape=[64, 16]
  )
  ```
- **归约与广播（`SliceLayout`）**：对上述 16×16 布局沿 `dim=1` 求和 `y = gl.sum(x, dim=1)`，只需将每个基向量的第 1 维投影丢弃，得到 `reg_bases=[[1]]`、`lane_bases=[[0], [0], [0], [2], [4]]`、`warp_bases=[[8]]`——基向量中的 `[0]` 天然刻画了数据在对应 `lane` 比特位上的广播（冗余副本）语义！

**Linear Layouts 带来的三大编译器红利**：
1. **统一与完备**：将「把寄存器中布局 A 的数据搬到共享内存布局 B 应如何计算索引」直接化归为 $\mathbb{F}_2$ 上的线性代数求逆与矩阵复合（$L_B^{-1} \circ L_A$）。
2. **通用指令选择**：无需为每种布局组合硬编码特例，直接从基矩阵代数结构判定是否可降级为 `stmatrix`、`stmatrix.trans` 或向量化 `st.shared`。
3. **自动推导最优 Swizzling 与 Warp Shuffle**：对任意一对线性布局，自动求解最大化向量化且最小化 Bank Conflict 的共享内存 XOR Swizzling（甚至自动处理转置与不规则模式）；若可在寄存器内经由 Warp Shuffle 完成转换，编译器能**自动推导出与 FlashAttention-3 手工调优完全等价的 Shuffle 序列**。

### 104.4 案例研究：Blackwell SOL 矩阵乘法（B200）

Blackwell（SM100）引入了专用的片上 **Tensor Memory（TMEM）** 用于暂存第五代 Tensor Core 指令 `tcgen05.mma` 的累加器。在 Gluon 中构建逼近硬件极限的 Blackwell GEMM，需协同运用四项架构级优化：

1. **TMEM 数据通路**：
   `Global Memory` $\xrightarrow{\text{TMA}}$ `Shared Memory` $\xrightarrow{\text{tcgen05.mma}}$ `Tensor Memory (C Tile)` $\xrightarrow{\text{tcgen05.ld}}$ `Registers` $\xrightarrow{\text{st.shared}}$ `Shared Memory` $\xrightarrow{\text{TMA store}}$ `Global Memory`。
2. **2-CTA 协同 MMA（`two_ctas=True`）**：
   在 2-CTA 模式下，CTA0 与 CTA1 各自只加载一半的 $B$ Tile（$B_0, B_1$），通过 Cluster 内共享访问对方的 $B$ Tile，共同完成更大尺寸的单条 `tcgen05.mma`，将 $B$ 矩阵的共享内存占用减半。在 Gluon 中只需在 `mbarrier.allocate_mbarrier(..., two_ctas=True)`、`TensorMemoryLayout(..., two_ctas=True)` 以及操作数 `cga_layout` 中配置一致（若布局不匹配将在编译期直接报错拦截）。
3. **TMA 多播（TMA Multicast）与 CGA 线性布局**：
   相比 Ampere 上不同 CTA 重复从 L2/HBM 拉取相同的 $B$ Tile，Hopper/Blackwell 允许单个 CTA 发起一次 `tma.async_load(..., multicast=True)` 将同一块数据多播写入 Cluster 内多个 CTA 的共享内存，大幅削减 L2 带宽流量。在 Gluon 中通过 CGA Layout 精确声明 4-CTA Cluster 切分方式：
   - `lhs`: `[(1, 0), (2, 0)]`（4 个 CTA 沿 $M$ 维均匀切分 $A$）；
   - `rhs`: `[(0, 1), (0, 0)]`（CTA0/1 沿 $N$ 维切分实现 2-CTA，第二个基 `(0, 0)` 表示数据多播复制到 CTA2/3）；
   - `res`: `[(1, 0), (2, 0)]`。
4. **Cluster Launch Control（CLC）动态任务调度**：
   传统静态持久化核函数（Persistent Kernel，启动 `#CTAs = #SMs`）在负载不均时无法将空转 SM 的剩余 Tile 迁移给忙碌 SM。Blackwell 的 CLC 硬件机制允许在 Gluon 中专门开辟一个 **CLC Warp Group**，通过 `mbarrier` 协调各 Warp Group（TMA Load、tcgen05 MMA、Epilogue），动态取消未启动的后续 Work Tile 并预取（Prefetch）新 Tile ID 喂给当前驻留 CTA，实现流水线级动态负载均衡。

#### B200 实测性能（对比 cuBLAS）

在无需穷举 Autotuning、双方均开启 2-CTA 模式的条件下，Gluon 在 B200 上的实测吞吐与 NVIDIA 官方 `cuBLAS`（`nvjet_sm100`）全面持平甚至反超：

| 矩阵尺寸 $[M, N, K]$ | Gluon 吞吐 (TFLOPS) | Gluon 耗时 (ms) | PyTorch / cuBLAS 吞吐 (TFLOPS) | cuBLAS 耗时 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| $[4096, 8192, 4096]$ | **1643.246** | 16.728 | 1627.883 | 16.886 |
| $[4096, 4096, 4096]$ | **1548.387** | 8.876 | 1540.391 | 8.922 |
| $[4096, 8192, 2048]$ | 1655.533 | 8.302 | **1665.878** | 8.250 |

### 104.5 开发者工具链：Proton、四大 Sanitizer 与布局可视化器

由于 Gluon 编译器仅做极少的隐式调度变换，细粒度性能分析与正确性验证得以高度精确：

1. **Proton Profiler**：专为 Triton/Gluon 设计的低开销迭代分析器，提供三套后端 API：
   - **粗粒度 Profiling**：`proton.start` / `activate` / `deactivate` / `finalize`（自动剔除 Cache 清空核函数的干扰）；
   - **细粒度插桩（Instrumentation）**：`proton.start(backend="instrumentation")`，支持设备端核函数内部区域注解（可精确测量每个 Warp Partition 的等待与执行周期）；若触发 `OutOfResources: shared memory`（如需要 295 KiB 超出 232 KiB 硬件上限），可在 `mode.Default` 中调小 `buffer_size`、调整 `buffer_type` 或 `sampling_strategy`；
   - **PC Sampling**：`proton.start(backend="cupti", mode="pcsampling")`。
2. **四大编译期/运行期 Sanitizer**（通过 `triton.knobs.compilation.instrumentation_mode` 开启）：
   - **`consan`（Concurrency Sanitizer）**：捕获单个 Gluon Program 内的异步竞争条件（如未等待 `mbarrier` 就读取 TMA 数据，或 MMA 仍在读取时覆盖输入缓冲区）；
   - **`iisan`（Invalid Instruction Sanitizer）**：自动为 TMA 加载/存储插入内存对齐检查；
   - **`fpsan`（Floating Point Sanitizer）**：将浮点算术替换为满足结合律 $(a+b)+c \equiv a+(b+c)$ 的特殊整数运算，用于严格验证改变累加顺序的算子优化，摆脱对 `assert_close` 误差容限的脆弱依赖；
   - **`gsan`（Global Memory Sanitizer）**：运行时检测跨 CTA / 跨核函数（含 NVLink 通信）的全局内存竞争（需通过 `gsan.create_mem_pool()` 分配张量）。
3. **Linear Layout Visualizer**：由 Thaihoa Nguyen (`@sardine`) 开发的交互式网页工具（`linear-layout-viz`），支持加载预设硬件布局（如 MMA）、对布局执行 `Compose`/`Invert`/`Reshape`/`Split`/`Join` 代数运算，并逐比特切片检查每个寄存器/线程/Warp 持有的张量元素位置。
