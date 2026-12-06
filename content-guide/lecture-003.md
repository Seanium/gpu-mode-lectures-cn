本精学指南围绕 **GPU MODE Lecture 3（Jeremy Howard · Getting Started With CUDA）** 的教学阶梯展开底层系统与编译器剖析。Lecture 3 表面上只实现了两个极简算子（`rgb2grey` 图像灰度化与朴素 `matmul` 矩阵乘法），但其真正的工程价值在于**打通“Python 高级抽象 → SIMT 线程执行模型 → `nvcc`/ATen 编译链路 → 硬件显存带宽与微架构约束”的完整因果链**。理解这一讲的每一层开销与每一个隐蔽陷阱，是从“调用 PyTorch API”跃迁到“独立编写、调试并剖析生产级 CUDA 核函数”的分水岭。

---

## 1. 系统定位与教学阶梯的底层开销解构

在现代深度学习软件栈中，同一条算术表达式 `0.2989*r + 0.5870*g + 0.1140*b` 在不同执行层级上的耗时可以相差 **5 个数量级以上**（本讲实测从折合 ~70 秒降至 547 µs）。要真正理解这些数字从何而来，必须把 Jeremy Howard 的渐进路线拆解为四个截然不同的编译与运行时层级：

### 1.1 四级执行链路开销对比

| 执行层级 | 代表实现（Lecture 3 及对照） | 编译与分发路径 | 每元素核心瓶颈 | 实测量级（MNIST / Puppy） |
| :--- | :--- | :--- | :--- | :--- |
| **L1 · CPython 字节码解释器 + 标量 ATen 分发** | `rgb2grey_py`, 纯 Python `matmul` | Python 字节码 (`LOAD_FAST`/`BINARY_SUBSCR`) → `PyObject` 装箱 → `c10::Dispatcher` 逐标量查表 | 每一次 `m1[i, k]` 都要构造临时 0 维 `at::Tensor` 并维护引用计数，**单次标量乘加耗时约 $13.7\ \mu\text{s}$** | $3.92 \times 10^4$ MACs → **538 ms**；$3.24 \times 10^4$ 像素 → **881 ms** |
| **L2 · PyTorch 向量化 / ATen 算子库** | `(a[i,:,None]*b).sum(0)`, `m1c @ m2c` | 单次 Python → C++ 边界穿越，内部调用 CPU AVX2/OpenMP 或 GPU cuBLAS SGEMM | Python 分发开销被摊销到整行或整块矩阵；但多步链式向量化操作（如 `0.2989*x[0] + ...`）会分配多个中间张量并多次往返 HBM | 全量 $3.92 \times 10^8$ MACs：CPU 广播 **738 ms**；GPU cuBLAS **474 µs** |
| **L3 · Numba `@cuda.jit`（Python 子集 JIT）** | `@cuda.jit` 核函数 + `cuda.as_cuda_array` | Python AST → Numba IR → LLVM IR → **NVVM** → PTX → CUDA Driver JIT 编译为 SASS | 无需安装 C++ 编译器与 `ninja`，通过 `__cuda_array_interface__` 零拷贝对接 PyTorch；但受限于 Python 子集，难以直接使用 C++ 模板、WMMA/CuTe 与完整 ATen C++ 生态，且每次启动存在额外 Python 包装开销 | 与朴素 CUDA 核函数接近（核内执行同为 PTX/SASS，但宿主启动延迟略高） |
| **L4 · PyTorch `load_inline`（原生 CUDA C++）** | `load_cuda` + `__global__` + `torch::Tensor` | `nvcc`（前端 EDG → PTX → `ptxas` 生成目标架构 SASS `cubin`）+ `g++` 编译 `pybind11` 绑定 → `ninja` 链接为 `.so` | 首次编译耗时数秒（随后缓存在 `~/.cache/torch_extensions/`）；运行期直接以 C++ 零抽象开销获取裸指针 `data_ptr<T>()` 并发射硬件 SASS 指令，可完全掌控 Shared Memory、Warp Shuffle 与 Tensor Core | 255 万像素灰度化 **547 µs**（含 `.cpu()`）；全量 Matmul **1.18 ms**（含 `.cpu()`） |

<div class="callout" markdown="1">
**量化理解 L1 的灾难性开销**：在 `matmul(m1, m2)` 基准中，$5 \times 10 \times 784 = 39,200$ 次浮点乘加耗时 $538\ \text{ms}$。这意味着在现代主频 $>3\ \text{GHz}$ 的 CPU 上，平均**每次标量乘加消耗了约 $13.7\ \mu\text{s} \approx 41,000$ 个 CPU 时钟周期**！真正执行一次 `MULSS + ADDSS` 硬件指令仅需 4 个周期，其余 **99.99%** 的时间全部耗费在 CPython 解释循环、`torch.Tensor.__getitem__` 的 Python/C++ 边界跨越、ATen Dispatcher 分发以及临时小对象的堆内存分配与垃圾回收上。
</div>

### 1.2 从 Python 到 GPU 硅片 SASS 的四条编译执行管线（ASCII 图解）

```text
[路径 A: 纯 Python 循环]
  for i in range(n): out[i] = ...
       │ (每次迭代经历 CPython 解释循环 + PyObject 装箱 + ATen 0D-Tensor 分发)
       ▼
  CPU 标量指令 (99.99% 解释与分发开销, 有效算力 < 0.001%)

[路径 B: PyTorch ATen / cuBLAS 算子]
  m1c @ m2c  ──(单次 pybind11 穿越)──► ATen C++ Dispatcher ──► cuBLAS 预编译 SASS
                                                               (极致分块 + Tensor Core)

[路径 C: Numba @cuda.jit]
  Python 子集函数 ──► Numba Bytecode/IR ──► LLVM IR ──► libNVVM (PTX)
                                                            │
  PyTorch CUDA Tensor ──(__cuda_array_interface__)──► CUDA Driver JIT ──► GPU SASS

[路径 D: PyTorch load_inline (Lecture 3 主线)]
  cuda_src (.cu) ──► nvcc ──┬─► Host C++ (<<<>>> 展开为 cudaLaunchKernel) ─┐
                            └─► Device 代码 ─► PTX ─► ptxas ─► cubin(SASS) ─┤
                                                                            ├──► ninja 链接为 .so
  cpp_src (.cpp) ──► g++ + pybind11 自动生成 Python 绑定包装器 ─────────────┘
                                                                            │
  module.fn(tensor) ──► CHECK_INPUT ──► data_ptr<T>() ──► CUDA Stream ──► SM Warp 调度器执行 SASS
```

---

## 2. 解剖 Python 模拟核函数：为什么它是极佳的 SIMT 抽象？

Jeremy Howard 没有一上来就抛给读者 `nvcc` 报错，而是先用纯 Python 写了三个递进的模拟器：`run_kernel` → `blk_kernel` → `blk_kernel2d`。从系统架构视角看，这三个仅有 2–5 行代码的模拟器精准暴露了 GPU **SIMT（Single Instruction, Multiple Threads）** 执行模型的三条核心硬件不变量：

### 2.1 无返回值与不相交内存写（Thread Independence & Order Invariance）

在 `rgb2grey_k(i, x, out, n)` 中，原 Notebook 特别标注：`A kernel can not return anything. It can only change contents of things passed to it.`

从硬件层面看，GPU 上可能同时驻留数万乃至数十万个线程，硬件调度器（GigaThread Engine）按 **Block** 为粒度将线程块动态派发到空闲的 **SM** 上。不同 Block 的执行先后顺序**完全不确定**——Block 9974 可能比 Block 0 更早执行完毕。因此：
- 核函数不能依赖循环间状态（Loop-Carried Dependency）；
- 每个线程只能根据自己的唯一坐标（1D 的 `i` 或 2D 的 `(r, c)`）计算出一个**彼此完全不相交（Disjoint）**的输出内存地址 `out[i]` 或 `out[r*w + c]` 执行原地写入，从而在无需任何锁或原子操作的情况下天然保证零数据竞争（Data-Race Free）。

### 2.2 向上取整网格启动与边界守卫不变量（Boundary-Guard Invariant）

在 `blk_kernel` 和 CUDA 启动配置中，Grid 里的总线程数总是 Block 大小的整数倍：

$$N_{\text{launched}} = \left\lceil \frac{N}{B} \right\rceil \cdot B \ge N$$

当 $N$ 不能被 $B$ 整除时，末尾必然多出 $N_{\text{tail}} = N_{\text{launched}} - N \in [1, B - 1]$ 个**悬垂/尾部线程（Overhang / Tail Threads）**。

- **1D 边界守卫**：`if (i < n) { ... }`
- **2D 边界守卫**：`if (r >= h || c >= w) return;`（或 `if (c < w && r < h) { ... }`）

如果没有这行守卫会发生什么？尾部线程会向紧邻 `output` 缓冲区末尾之后的全局显存地址发起非法写入（Out-of-Bounds Global Store）：
1. 如果越界地址落在未映射的 GPU 虚拟内存页上，MMU 会触发硬件页错误，抛出致命的 **`cudaErrorIllegalAddress`**（且该错误会污染整个 CUDA Context，导致后续所有操作失效）；
2. **更隐蔽且危险的情况**：PyTorch 使用 **CUDA Caching Allocator** 预先向驱动申请大块显存池再切分给各个 Tensor。尾部越界写入极可能恰好落入同一个显存池中**相邻的另一个 PyTorch Tensor 内存区域**！此时 GPU MMU 不会报错，程序表面“正常运行”，却悄无声息地破坏了其他张量的权重或梯度数据。

### 2.3 `cdiv(a, b)` 的整数推导与溢出陷阱

`cuda_begin` 定义了 CUDA 工程中最常用的辅助函数：

```cpp
inline unsigned int cdiv(unsigned int a, unsigned int b) { return (a + b - 1) / b; }
```

对任意正整数 $a \ge 1, b \ge 1$，令 $a = qb + r$（其中 $q \ge 0,\ 0 \le r \le b - 1$）：
- 若 $r = 0$（整除）：$\left\lfloor \frac{qb + b - 1}{b} \right\rfloor = q + \left\lfloor \frac{b-1}{b} \right\rfloor = q = \lceil a/b \rceil$；
- 若 $1 \le r \le b - 1$（非整除）：$b \le r + b - 1 \le 2b - 2 < 2b$，故 $\left\lfloor \frac{qb + r + b - 1}{b} \right\rfloor = q + 1 = \lceil a/b \rceil$；
- 若 $a = 0$：$(0 + b - 1)/b = 0$，依然成立。

**隐藏的溢出边界**：当 $a$ 接近 `UINT_MAX`（$2^{32} - 1 \approx 4.29 \times 10^9$）时，`a + b - 1` 会发生 32 位无符号整数回绕（Wrap-around），导致算出极小的 Grid 尺寸而漏算几乎全部元素。生产级大张量（例如超过 40 亿元素的 LLM 激活张量）应升级为 `size_t` / `int64_t` 或采用无溢出写法：

```cpp
__host__ __device__ inline size_t cdiv_safe(size_t a, size_t b) {
    return (a == 0) ? 0 : 1 + (a - 1) / b;
}
```

### 2.4 SM 硬件资源与 Block 尺寸选择（RTX 3090 vs H100 交互实验）

Lecture 3 中，Jeremy 给出了 RTX 3090（Ampere `GA102`）单 SM 的核心资源参数：128 CUDA Cores、256 KB 寄存器文件（65,536 个 32-bit 寄存器）、128 KB L1/SMEM、最大 1024 线程/Block，并在代码中分别选用了 `threads = 256`（1D，8 Warps/Block）与 `dim3(16, 16)`（2D，同样是 256 线程 = 8 Warps/Block）。为什么 256 线程通常是极佳的默认起点？
- 在 `GA102`（最大驻留 1,536 线程/SM = 48 Warps/SM）上，每块 256 线程可同时驻留 $1536 / 256 = 6$ 个 Blocks，正好打满 100% 线程占用率（48/48 Warps）；
- 在 `A100`/`H100`（最大驻留 2,048 线程/SM = 64 Warps/SM）上，每块 256 线程可同时驻留 $2048 / 256 = 8$ 个 Blocks，同样完美整除 2,048 且不受最大 Block 数限制（32 Blocks/SM）。

拖动下方交互式 **H100 SM 占用率计算器**，观察每 Block 线程数、每线程寄存器消耗（例如从 FP32 退化为 FP64 导致寄存器翻倍）以及共享内存配置如何共同决定 SM 活跃 Warp 数与瓶颈来源：

<div class="interactive-widget widget-box" data-widget="gm-occupancy"></div>

---

## 3. `rgb2grey` 深度硬件剖析：4× 带宽差异、内存合并与隐式 FP64 陷阱

![Lecture 3 测试图像 puppy.jpg：原始维度 (3, 1330, 1920) uint8 CHW 平面布局，共 2,553,600 像素](/assets/images/l003_puppy.jpg)

### 3.1 `unsigned char*` vs `float*`：为何显存带宽需求相差整整 $4\times$？

回顾 Lecture 3 中 Cell 32 的插曲：将 Python 模拟核转为 C 代码时，自动生成的指针类型是 `float*`，而 Jeremy 手动将其修正为了 `unsigned char*`。这不仅是匹配 `io.read_image` 输出类型（`torch.uint8`）的正确性要求，更是决定**内存受限算子（Memory-Bound Kernel）**吞吐上限的 $4\times$ 性能分水岭！

设图像尺寸为 $H = 1330, W = 1920$，单通道像素数 $N = H \times W = 2,553,600$。每个像素读取 3 个通道（R、G、B），写出 1 个灰度值（Y），共访存 $4N$ 个标量元素：

$$\text{Traffic}_{\text{uint8}} = (3 + 1) \times N \times 1\ \text{Byte} = 4 \times 2,553,600\ \text{B} \approx 10.21\ \text{MB}$$

$$\text{Traffic}_{\text{fp32}} = (3 + 1) \times N \times 4\ \text{Bytes} = 16 \times 2,553,600\ \text{B} \approx 40.86\ \text{MB}$$

在 RTX 3090（GDDR6X 峰值显存带宽 $\text{BW}_{\text{peak}} = 936\ \text{GB/s}$）上，纯显存搬运的理论下界耗时分别为：

$$t_{\text{uint8}}^{\text{ideal}} = \frac{10.21\ \text{MB}}{936\ \text{GB/s}} \approx 10.9\ \mu\text{s}, \qquad t_{\text{fp32}}^{\text{ideal}} = \frac{40.86\ \text{MB}}{936\ \text{GB/s}} \approx 43.6\ \mu\text{s}$$

两者全局显存吞吐量需求严格相差 **$4\times$**。同时这也揭示了一个关键事实：Notebook 实测 `res = module.rgb_to_grayscale(imgc).cpu()` 的 **547 µs** 中，真正 GPU 核函数运行仅占约 $15\text{–}30\ \mu\text{s}$，其余 **$>90\%$ 的时间**消耗在：
1. 将 $2.55\ \text{MB}$ 结果通过 PCIe Gen4 $\times 16$（有效单向带宽约 $12\text{–}25\ \text{GB/s}$，且小包存在驱动固定延迟）从 GPU 拷回 CPU（`.cpu()`）；
2. Host 侧 `printf("h*w: %d*%d\n", h, w);` 与 `wurlitzer` 管道刷新；
3. `CUDA_LAUNCH_BLOCKING=1` 强制同步带来的额外驱动开销。

### 3.2 CHW 平面布局 vs HWC 交错布局的 Warp 内存合并（Coalescing）

观察 `rgb_to_grayscale_kernel` 中的三次读取：
`x[i]`、`x[i + n]`、`x[i + 2*n]`。

在 NVIDIA GPU 上，同一个 Warp（32 个连续线程 `threadIdx.x = 0..31`）同时发起全局加载指令 `LDG.E.U8` 时，内存事务以 **32-Byte Sector** 为最小粒度和 L2/DRAM 交互：

```text
CHW 平面布局 (PyTorch 默认):
  R 平面: [R0 R1 R2 ... R31]  ──► 连续 32 Bytes ──► 1 个 32-Byte Sector (100% 合并利用率!)
  G 平面: [G0 G1 G2 ... G31]  ──► 连续 32 Bytes ──► 1 个 32-Byte Sector (100% 合并利用率!)
  B 平面: [B0 B1 B2 ... B31]  ──► 连续 32 Bytes ──► 1 个 32-Byte Sector (100% 合并利用率!)
  总计: 每个 Warp 仅需 3 次 Sector 传输 (96 Bytes), 无一字节浪费!

对比 HWC 交错布局 (x[3*i], x[3*i+1], x[3*i+2]):
  单次访问 x[3*i] (stride = 3B): 32 个线程跨度 94 Bytes ──► 触及 3~4 个 32-Byte Sector!
  (若 R/G/B 连续发起且 L1 命中，虽可在 L1 Cache 中复用同一批 Sector，
   但步长非 2 的幂会打乱向量化对齐，无法直接用 uint32/uint4 对齐加载单通道)
```

这就是为什么 PyTorch 默认采用 `CHW`（而非 OpenCV/PIL 的 `HWC`）在 1D 和 2D 灰度化核函数中都能天然获得完美的 **100% Warp Coalescing**。注意在 2D 版本中：
- `c = blockIdx.x * blockDim.x + threadIdx.x` 对应连续变化的列号（内层最紧凑维）；
- `r = blockIdx.y * blockDim.y + threadIdx.y` 对应行号；
- `i = r * w + c`。
由于一个 `dim3(16, 16)` Block 中，Warp 0 包含 `(threadIdx.y=0, threadIdx.x=0..15)` 和 `(threadIdx.y=1, threadIdx.x=0..15)` 两行各 16 个像素，每半个 Warp 仍访问连续的 16 字节，内存合并依然高效（当 `w` 为 16 或 32 的倍数时对齐更佳）。

### 3.3 隐蔽的微架构陷阱：C++ 浮点字面量触发的隐式 FP64（`double`）升级！

仔细审视 Lecture 3 中的这行核心代码：

```cpp
out[i] = 0.2989*x[i] + 0.5870*x[i+n] + 0.1140*x[i+2*n];
```

在 C/C++ 和 CUDA C++ 语言标准中，**不带 `f` 后缀的浮点字面量（`0.2989`, `0.5870`, `0.1140`）默认类型为 64 位双精度 `double`**！根据 C++ 常规算术转换（Usual Arithmetic Conversions），`unsigned char` 乘以 `double` 会被隐式提升为 `double`，导致编译器 `ptxas` 生成昂贵的 **FP64 乘加指令（`DMUL`/`DFMA`）** 而非 FP32 指令（`FMUL`/`FFMA`）！

<div class="callout" markdown="1">
**RTX 3090 上的 FP64 Roofline 反转计算**：
消费级 Ampere GPU（RTX 3090 / `GA102`）刻意将 FP64 单元削减为 FP32 吞吐的 **$1/64$**：
- RTX 3090 FP32 峰值算力 $\approx 35.6\ \text{TFLOPS}$ $\implies$ FP32 临界算术强度 $I_{\text{ridge}}^{\text{FP32}} = \frac{35.6\ \text{TFLOPS}}{0.936\ \text{TB/s}} \approx 38.0\ \text{FLOPs/Byte}$；
- RTX 3090 FP64 峰值算力 $\approx 0.556\ \text{TFLOPS}$ $\implies$ **FP64 临界算术强度仅为** $I_{\text{ridge}}^{\text{FP64}} = \frac{0.556\ \text{TFLOPS}}{0.936\ \text{TB/s}} \approx \mathbf{0.59\ \text{FLOPs/Byte}}$！

而 `uint8` 版 `rgb2grey` 每像素执行 5 次浮点运算（3 乘 + 2 加）、读写 4 Bytes，其算术强度为：

$$I_{\text{rgb2grey}}^{\text{uint8}} = \frac{5\ \text{FLOPs}}{4\ \text{Bytes}} = 1.25\ \text{FLOPs/Byte} > 0.59\ \text{FLOPs/Byte}$$

这意味着**仅仅因为漏写了三个字母 `f`，原本纯粹受限于显存带宽的 `rgb2grey` 在 RTX 3090 上竟被活生生拖进了 FP64 Compute-Bound 区域**，同时还消耗了双倍的 32-bit 寄存器配对（每个 `double` 占 2 个寄存器）！

**正确修复**：始终显式添加 `f` 后缀，或编译时检查 `-Wdouble-promotion`：
```cpp
out[i] = static_cast<unsigned char>(0.2989f * x[i] + 0.5870f * x[i + n] + 0.1140f * x[i + 2 * n]);
```
修正后核函数回落至 FP32 路径（$1.25 \ll 38.0$），彻底解除计算瓶颈。
</div>

---

## 4. 朴素 CUDA 矩阵乘法（`matmul_k`）微架构诊断：为什么还差 cuBLAS $2.5\times$？

回顾 Lecture 3 的 `matmul_k` 核函数（计算 $M \in \mathbb{R}^{h \times k}$ 与 $N \in \mathbb{R}^{k \times w}$ 的乘积，MNIST 全量尺寸为 $h = 50000, k = 784, w = 10$）：

```cpp
__global__ void matmul_k(float* m, float* n, float* out, int h, int w, int k) {
    int r = blockIdx.y*blockDim.y + threadIdx.y;
    int c = blockIdx.x*blockDim.x + threadIdx.x;

    if (r>=h || c>=w) return;
    float o = 0;
    for (int i = 0; i<k; ++i) o += m[r*k+i] * n[i*w+c];
    out[r*w+c] = o;
}
```

尽管这段代码已经比 CPU 广播快了 **625 倍**，但从 GPU 微架构审视，它同时暴露出三个极具代表性的低效根源（也直接引出了 Lecture 4–5 的优化主线）：

### 4.1 坐标映射与内存合并方向（为什么 `c` 必须绑定 `x`、`r` 绑定 `y`？）

在行主序存储中，同一 Warp 内的相邻线程具有相同的 `threadIdx.y`、连续递增的 `threadIdx.x`：
- **读取 `n[i*w + c]`**：随着 `c`（即 `threadIdx.x`）连续加 1，访问地址步长为 1 个 `float`（4 Bytes），**满足连续合并访问**；
- **读取 `m[r*k + i]`**：同一行内所有线程的 `r` 和 `i` 完全相同，读取同一个内存地址，硬件缓存子系统会直接触发 **统一广播（Uniform Broadcast）**，仅消耗一次缓存行读取；
- **反例警告**：如果开发者不小心把 `r` 和 `c` 写反（`r = blockIdx.x*blockDim.x + threadIdx.x; c = blockIdx.y*blockDim.y + threadIdx.y;`），则 `m[r*k + i]` 变成跨步长 $k = 784$（3,136 Bytes）的非合并访存，`out[r*w + c]` 也变成跨步长 $w$ 的非合并写，有效显存带宽瞬间暴跌至原来的 $1/8 \sim 1/16$！

### 4.2 极低算术强度与 L2 Cache 的“意外救援”

不考虑缓存复用时，内层循环每迭代 1 次执行 2 次浮点运算（1 次 FMA），需要从全局内存读取 2 个 `float`（8 Bytes），理论算术强度极低：

$$I_{\text{naive\_matmul}} = \frac{2\ \text{FLOPs}}{8\ \text{Bytes}} = 0.25\ \text{FLOPs/Byte}$$

对照 RTX 3090 的 FP32 Roofline（$I_{\text{ridge}} = 38.0\ \text{FLOPs/Byte}$），$0.25$ 连硬件算力拐点的 **1%** 都不到！那为什么它的实测速度（1.18 ms）还能达到 cuBLAS（474 µs）的 40%？

**原因在于权重矩阵 $N$ 的极端体量与 L1/L2 缓存命中**：
- $N$ 的总大小仅为 $784 \times 10 \times 4\ \text{B} = \mathbf{31.36\ \text{KB}}$，完全常驻在每个 SM 的 128 KB L1 Cache 和全卡 6 MB L2 Cache 中，几乎不消耗 GDDR6X 带宽；
- $M$ 的总大小为 $50000 \times 784 \times 4\ \text{B} = \mathbf{156.8\ \text{MB}}$。而在朴素实现中，计算第 $r$ 行的 10 个输出元素 $(r, 0) \dots (r, 9)$ 的 10 个线程恰好位于**同一个 Warp 内**（因为 `tpb.x = 16 >= 10`），它们同步读取同一个 `m[r*k + i]`，因此 $M$ 在同一行内的 10 次复用也靠 L1 Broadcast 免费完成了！
- 换言之，只有当 $w$ 变得很大（如 $w = 4096$，跨越多达 256 个 Block）时，不同 Block 无法共享 L1，必须通过 **Shared Memory Tiling（Lecture 5）** 才能避免把 $M$ 从 HBM 重复读取上百次。

### 4.3 隐藏的 Warp 浪费：瘦高矩阵上的 37.5% 空转线程

在 `matmul_k` 中，输出矩阵形状为 $50000 \times 10$（典型的瘦高矩阵），而 Block 维度硬编码为 `dim3 tpb(16, 16)`：
- `blocks.x = cdiv(10, 16) = 1`，每个 Block 的 16 列中，只有列号 $c \in [0, 9]$ 有效，列号 $c \in [10, 15]$ 全部触发 `if (r >= h || c >= w) return;` 提前退出；
- 由于 NVIDIA GPU 以 **32 线程为最小调度粒度（Warp）**，每 2 行 $\times$ 16 列组成一个 Warp，这意味着**全卡每一个 Warp 中都有整整 $2 \times 6 = 12$ 条 Lane 永久处于 Masked-off 闲置状态**——瞬时计算吞吐上限直接损失了 $12 / 32 = \mathbf{37.5\%}$！

---

## 5. `load_inline` 生产级排错指南：ABI、连续性、Dtype 与异步陷阱

在使用 PyTorch `load_inline` 编写自定义 CUDA 扩展时，初学者遇到的大多数崩溃与静默数值错误并不来自核函数算法本身，而是源自 **PyTorch 张量元信息与 C++/CUDA 裸指针契约的失配**。

| 缺陷类别 | 典型错误写法 | 底层故障机理 | 工程级防御方案 |
| :--- | :--- | :--- | :--- |
| **1. 非连续视图（Non-Contiguous）** | 传入 `x.T`、`x.permute(1,2,0)` 或 `x[:, ::2]` 且漏写 `CHECK_CONTIGUOUS` | PyTorch 仅修改 `sizes` 和 `strides` 元数据而不搬运底层存储；`data_ptr<T>()` 返回原始连续缓冲区首地址，核函数按行主序索引会**静默读错数据** | 入口强制 `CHECK_CONTIGUOUS(x)`（或在宿主 C++ 中显式 `x = x.contiguous()`） |
| **2. 数据类型失配（Dtype Mismatch）** | `CHECK_INPUT` 只检查了设备与连续性，未校验 `scalar_type()` | 若传入 `float32` 图像给 `data_ptr<unsigned char>()`，PyTorch 会在运行期抛出 `c10::Error`；若有人绕过模板改用 `static_cast<T*>(x.data_ptr())`，则会把每 4 字节浮点数当成 4 个字节像素解析，导致**静默越界与数据损坏** | 新增宏 `#define CHECK_DTYPE(x, dt) TORCH_CHECK(x.scalar_type() == dt, #x " dtype mismatch")` |
| **3. 异步启动与错位报错** | 未设置 `CUDA_LAUNCH_BLOCKING=1` 且漏写 `C10_CUDA_KERNEL_LAUNCH_CHECK()` | `<<<>>>` 只是把启动命令推入 CPU→GPU 异步队列（CUDA Stream）后立即返回。配置错误（如 `threads > 1024`）不会自动抛异常；执行期越界错误会延迟到几十行后的下一次同步才暴露 | 核启动后**无条件紧跟 `C10_CUDA_KERNEL_LAUNCH_CHECK()`**；调试期开 `CUDA_LAUNCH_BLOCKING=1` 或用 `compute-sanitizer` 精确定位 |
| **4. 异步计时幻觉与 D2H 污染** | 直接 `%time module.matmul(a, b)`（不同步）或把 `.cpu()` 算进核时间 | 不同步只测到几微秒的 CPU 启动入队延迟；加 `.cpu()` 则混入了 PCIe D2H 拷贝耗时，掩盖真实核函数性能 | 用 `torch.cuda.Event(enable_timing=True)` 的 `record()` + `torch.cuda.synchronize()` + `elapsed_time()` 精确隔离纯 GPU 核耗时 |
| **5. `load_inline` 模块名冲突与 ABI 签名错配** | 同一进程中反复用相同 `name="inline_ext"` 编译不同内核；或 `cpp_src` 与 `cuda_src` 签名不一致 | 相同模块名会导致 Python `sys.modules` / Ninja 构建目录缓存冲突；`cpp_src` 与 `cuda_src` 参数类型（如 `const torch::Tensor&` vs `torch::Tensor`）稍有差异就会在链接阶段触发 C++ Name Mangling `undefined symbol` 错误 | 为每个内核分配唯一 `name`（如 `name=funcs[0]`，参见 `utils.py`）；用正则 `get_sig()` 自动提取签名保证 100% 一致 |
| **6. 编译器优化级别缺失** | `load_cuda` 默认 `opt=False`（无 `-O2`/`-O3`） | 未开启优化时，局部循环变量可能无法提升至寄存器甚至关闭指令重排，导致性能严重失真 | 基准测试前务必开启 `opt=True`（完整优化链 `-O3 -Xptxas -O3 -Xcompiler -O3`，参见仓库 `utils.py`） |

<div class="callout" markdown="1">
**关于 `C10_CUDA_KERNEL_LAUNCH_CHECK()` 的底层语义**：
它展开为 `C10_CUDA_CHECK(cudaGetLastError())`，作用是立刻检查刚刚这次核函数启动是否触发了**同步启动期错误**（例如 Block 线程数超过 1024、请求 Shared Memory 超过 SM 上限、Grid 维度越界等）。需要注意的是，在异步模式下（未设 `CUDA_LAUNCH_BLOCKING=1`），它**捕获不到核函数内部尚未执行到的显存越界错误**；只有配合 `CUDA_LAUNCH_BLOCKING=1` 或在调试阶段显式调用 `cudaDeviceSynchronize()` / `compute-sanitizer --tool memcheck`，才能将异步运行期错误立即定位到出错的核函数。
</div>

---

## 6. 深度推导与工程自测题（Worked Exercises）

尝试先独立推导以下三道紧扣 Lecture 3 源码的微架构与排错习题，再展开核对完整解答。

{% details 思考题 1：计算 Lecture 3 中 2D 灰度核与朴素 Matmul 核的精确尾部线程浪费率（Overhang & Warp Efficiency） %}

**题目**：
1. 在第 4 节的 2D 灰度核 `rgb_to_grayscale_kernel` 中，输入图像尺寸为 $h = 1330, w = 1920$，启动配置为 `dim3 tpb(16, 16)`。计算总共启动了多少个 Block、多少个线程，以及有多少个线程被 `if (c < w && r < h)` 屏蔽？
2. 在第 3.5 节的 `matmul_k` 中，输入矩阵为 $M \in \mathbb{R}^{50000 \times 784}, N \in \mathbb{R}^{784 \times 10}$，同样采用 `dim3 tpb(16, 16)`。计算活跃线程占比，并给出只需改动 **1 行代码**即可将 Warp 利用率从 $62.5\%$ 提升至接近 $100\%$（针对 $w=10$ 的瘦高矩阵）或至少大幅降低浪费的改进思路。

---

**参考解答**：

1. **2D 灰度核（$h = 1330, w = 1920$，`tpb = (16, 16)`）**：
   - 列方向 Block 数：$\text{blocks.x} = \lceil 1920 / 16 \rceil = 120$（整除，无列悬垂）；
   - 行方向 Block 数：$\text{blocks.y} = \lceil 1330 / 16 \rceil = 84$，覆盖 $84 \times 16 = 1344$ 行，多出 $14$ 行悬垂；
   - 总启动 Block 数：$120 \times 84 = 10,080$ 个 Blocks；
   - 总启动线程数：$10,080 \times 256 = 2,580,480$ 个线程；
   - 有效像素数：$1330 \times 1920 = 2,553,600$；
   - 被守卫屏蔽的尾部线程数：$2,580,480 - 2,553,600 = 26,880$（仅占总启动线程的 $1.04\%$，影响极微）。

2. **朴素 `matmul_k`（$h = 50000, w = 10$，`tpb = (16, 16)`）**：
   - $\text{blocks.x} = \lceil 10 / 16 \rceil = 1$，$\text{blocks.y} = \lceil 50000 / 16 \rceil = 3125$（恰好整除）；
   - 总启动线程数：$3125 \times 1 \times 256 = 800,000$；有效输出元素数：$50000 \times 10 = 500,000$；
   - 活跃线程占比仅为 $500,000 / 800,000 = \mathbf{62.5\%}$，高达 **$37.5\%$（300,000 个线程）完全空转**！
   - **最小改动优化**：
     - 若保持 2D Block，针对 $w = 10$ 可将 `tpb` 改为窄而高的 `dim3 tpb(10, 25)`（250 线程，约 8 Warps，浪费仅 6 线程）或工程更通用的 **1D 扁平化映射**（每个线程通过 `idx = blockIdx.x * blockDim.x + threadIdx.x; r = idx / w; c = idx % w;` 计算输出，启动 `threads = 256`，有效线程占比跃升至 $500000 / (1954 \times 256) = \mathbf{99.95\%}$，Warp 内部几乎 100% 满载！注：除法/取模发生在 `k=784` 循环外部，开销完全可忽略）。

{% enddetails %}

{% details 思考题 2：Roofline 与端到端时间拆解 — 为什么 `rgb2grey` 的实测 547 µs 比理论带宽极限慢了 50 倍？ %}

**题目**：
在 RTX 3090（GDDR6X 显存带宽 $936\ \text{GB/s}$，FP32 峰值 $35.6\ \text{TFLOPS}$，FP64 峰值 $0.556\ \text{TFLOPS}$，PCIe Gen4 $\times 16$ 单向有效带宽按 $20\ \text{GB/s}$ 估算）上运行 Lecture 3 的 `rgb_to_grayscale`（$1330 \times 1920$ `uint8` 图像）：
1. 分别计算**带隐式 `double` 升级（原代码）**与**加 `f` 后缀改用 FP32** 两种情况下，该核函数的理论最短 GPU 执行时间（由 Roofline 模型决定）。
2. 估算 `res = module.rgb_to_grayscale(imgc).cpu()` 中 `.cpu()` 拷贝单独消耗的 PCIe 传输时间，并解释为什么笔记本实测墙钟时间为 **547 µs**。
3. 给出使用 `torch.cuda.Event` 精准测量纯核函数耗时的标准 PyTorch 代码。

---

**参考解答**：

1. **Roofline 理论 GPU 核函数执行下界**：
   - 总像素数 $N = 1330 \times 1920 = 2,553,600$；
   - 总访存字节数 $B = 4N \approx 10.214\ \text{MB}$，纯带宽下界：
     $$t_{\text{mem}} = \frac{10.214 \times 10^6\ \text{B}}{936 \times 10^9\ \text{B/s}} \approx 10.9\ \mu\text{s}$$
   - 总浮点运算量 $F = 5N \approx 12.768 \times 10^6\ \text{FLOPs}$：
     - **原代码（隐式 FP64）**：计算下界 $t_{\text{fp64}} = \frac{12.768 \times 10^6}{0.556 \times 10^{12}} \approx \mathbf{23.0\ \mu\text{s}} > 10.9\ \mu\text{s}$，此时核函数实际上是 **FP64 计算受限**，理论下界为 $\max(10.9, 23.0) = 23.0\ \mu\text{s}$！
     - **加 `f` 后缀（FP32）**：计算下界 $t_{\text{fp32}} = \frac{12.768 \times 10^6}{35.6 \times 10^{12}} \approx 0.36\ \mu\text{s} \ll 10.9\ \mu\text{s}$，回归纯粹的 **显存带宽受限**，理论下界减半至 $\mathbf{10.9\ \mu\text{s}}$！

2. **547 µs 墙钟时间拆解**：
   - 输出灰度图大小为 $2.554\ \text{MB}$。在未锁页（Pageable）主机内存上执行 `.cpu()` 时，PyTorch 首先在 CPU 分配非固定内存，CUDA 驱动需经内部 Pinned Staging Buffer 二次中转，实测有效带宽通常仅 $8\text{–}15\ \text{GB/s}$，单次拷贝耗时约 **$170\text{–}320\ \mu\text{s}$**；
   - 加上 Host 侧 `printf` + `wurlitzer` 重定向、同步启动阻塞开销（`CUDA_LAUNCH_BLOCKING=1`）以及首轮冷启动（未 Warmup），轻松将总墙钟时间推高至 **547 µs**。因此用 `%%time ... .cpu()` 衡量轻算子时，超过 90% 的时间并非 GPU 计算。

3. **标准纯 GPU 核函数精准计时代码**：
```python
# 1. Warmup（消除首次启动、驱动初始化与缓存冷启动干扰）
for _ in range(10):
    _ = module.rgb_to_grayscale(imgc)
torch.cuda.synchronize()

# 2. 使用 CUDA Event 仅测量 GPU Stream 内部核执行时间
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)
iters = 100

start.record()
for _ in range(iters):
    out = module.rgb_to_grayscale(imgc)
end.record()
torch.cuda.synchronize()

print(f"Pure GPU kernel time: {start.elapsed_time(end) * 1000 / iters:.2f} us")
```

{% enddetails %}

{% details 思考题 3：代码排错实战 — 找出下面这段 `load_inline` CUDA 扩展中的 4 个隐蔽 Bug %}

**题目**：一位工程师仿照 Lecture 3 编写了一个带 ReLU 融合的向量缩放加法核函数 `scaled_add_relu(a, b, alpha)`，但上线后频发崩溃、数值错乱与虚高加速比。请找出以下源码中的 **4 个关键 Bug** 并给出完整修正版本：

```python
cuda_src = r'''
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

__global__ void scaled_add_relu_k(float* a, float* b, float* out, float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = alpha * a[i] + b[i];
    out[i] = v > 0.0 ? v : 0.0;
}

torch::Tensor scaled_add_relu(torch::Tensor a, torch::Tensor b, float alpha) {
    TORCH_CHECK(a.device().is_cuda() && b.device().is_cuda(), "Must be CUDA");
    int n = a.numel();
    auto out = torch::empty_like(a);
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    scaled_add_relu_k<<<blocks, threads>>>(
        static_cast<float*>(a.data_ptr()),
        static_cast<float*>(b.data_ptr()),
        static_cast<float*>(out.data_ptr()),
        alpha, n);
    return out;
}
'''
# 调用方式：
# x = torch.randn(1000, 1000, device='cuda', dtype=torch.float16).T
# y = torch.randn(1000, 1000, device='cuda', dtype=torch.float16)
# %timeit mod.scaled_add_relu(x, y, 0.5)
```

---

**参考解答（4 处致命 Bug 逐一拆解）**：

1. **Bug 1（缺少边界守卫，越界读写显存）**：`scaled_add_relu_k` 没有 `if (i < n)` 判断！当 $n = 1,000,000$ 时，$\lceil 1000000 / 256 \rceil \times 256 = 1,000,192$，多出的 **192 个尾部线程**会越界读取 `a`/`b` 并越界写入 `out` 之后的显存，触发 `cudaErrorIllegalAddress` 或静默破坏 PyTorch 显存池中的相邻张量。
2. **Bug 2（绕过类型检查的 `static_cast<float*>(data_ptr())` 叠加 `float16` 输入）**：调用方传入的是 `torch.float16`（每元素 2 Bytes），宿主代码没有检查 `scalar_type() == torch::kFloat32`，还使用无类型检查的 `static_cast<float*>(a.data_ptr())` 强转，导致内核按 4 Bytes/元素解析半精度比特位，并且读取长度翻倍，必然产生彻底错乱的数值与严重越界！（同时核内 `0.0` 也触发了隐式 `double` 转换，应写 `0.0f`。）
3. **Bug 3（缺少连续性检查与形状校验）**：调用方传入了转置视图 `x = ... .T`（非连续张量），宿主既未调用 `CHECK_CONTIGUOUS`（或 `.contiguous()`），也未检查 `a.sizes() == b.sizes()`，导致裸指针按转置前的物理顺序读取，与 `y` 错位相加。
4. **Bug 4（缺失启动错误检查 + 异步计时假象）**：核函数启动后漏掉 `C10_CUDA_KERNEL_LAUNCH_CHECK()`，无法第一时间捕获启动配置错误；外部使用 `%timeit mod.scaled_add_relu(x, y, 0.5)` 未加 `torch.cuda.synchronize()`，实际只测出了 CPU 异步提交内核到 CUDA Stream 的排队延迟，而非真实 GPU 计算耗时。

**修复后的工程级代码**：
```cpp
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_FLOAT32(x) TORCH_CHECK(x.scalar_type() == torch::kFloat32, #x " must be float32")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x); CHECK_FLOAT32(x)

__global__ void scaled_add_relu_k(const float* a, const float* b, float* out, float alpha, int64_t n) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = alpha * a[i] + b[i];
        out[i] = v > 0.0f ? v : 0.0f;
    }
}

torch::Tensor scaled_add_relu(torch::Tensor a, torch::Tensor b, float alpha) {
    CHECK_INPUT(a);
    CHECK_INPUT(b);
    TORCH_CHECK(a.sizes() == b.sizes(), "Input shapes must match");
    int64_t n = a.numel();
    auto out = torch::empty_like(a);
    if (n == 0) return out;
    const int threads = 256;
    const int blocks = static_cast<int>((n + threads - 1) / threads);
    scaled_add_relu_k<<<blocks, threads>>>(
        a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), alpha, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
```

{% enddetails %}
