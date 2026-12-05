---
title: CUDA 入门、PyTorch 集成与 Profiling（L1–L5）
---

本精学导读将 GPU MODE **Lecture 1 至 Lecture 5** 重组为一条由浅入深的 GPU 系统工程路径：先掌握测量与集成工具链，再建立线程网格与物理显存地址的精确映射，继而深入 SM 硬件调度、Roofline 带宽/算力上限与共享内存分块矩阵乘法的核心数学推导。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">L1 · 测量先于优化</div>
    <p>CUDA Event 异步计时、PyTorch Profiler、<code>load_inline</code> 集成、Triton PTX 与 <code>ncu</code> 尾波诊断。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">L2–L3 · 线程网格到物理地址</div>
    <p>从 Python Block 模拟器到 CUDA C++，掌握 1D/2D/3D 坐标映射、HWC/CHW 布局与 Stencil 边界处理。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">L4 · SM 调度与 Roofline 模型</div>
    <p>Warp 独立调度、FP64 单元陷阱、占用率四重约束、算子融合（7.8× GELU）与光速下界。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">L5 · 分块 GEMM 与算术强度</div>
    <p>双 <code>__syncthreads()</code> 冒险分析、<code>template&lt;int tw&gt;</code> 展开优化、$T/4$ 算术强度推导与线程粗化。</p>
  </div>
</div>

---

## <span class="step-badge">Step 1</span> 先测量再动手：PyTorch Profiling、PTX 与 `ncu` 诊断（L1）

写 GPU 核函数的第一条铁律是：**永远不要在没有硬件计数器与时间线证据的情况下盲猜瓶颈**。CPU 调用 PyTorch GPU 算子时，主机端仅将指令压入 CUDA Stream 队列即立刻返回，因此必须用 GPU 端时间戳 `torch.cuda.Event(enable_timing=True)` 配合预热（Warmup）和 `torch.cuda.synchronize()` 测算真实耗时。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>PyTorch Profiler（系统级视角）</h4>
    <p>使用 <code>torch.profiler.profile</code> + <code>schedule(wait=1, warmup=1, active=2)</code> 导出 Chrome Trace JSON（在 Perfetto 中查看）：</p>
    <ul>
      <li>暴露隐性 PCIe 拷贝：<code>Memcpy HtoD (Pageable -> Device)</code>；</li>
      <li>揭示算子底层派发：<code>aten::square</code> 内部转发 <code>aten::pow</code> 并启动 <code>vectorized_elementwise_kernel&lt;4, ...&gt;</code>；</li>
      <li>量化 CPU 侧 <code>cudaLaunchKernel</code> 发射延迟与 GPU 空洞（Gap）。</li>
    </ul>
  </div>
  <div markdown="1" class="compare-card">
    <h4>Nsight Compute <code>ncu</code>（单核微架构视角）</h4>
    <p>运行 <code>ncu --set full -o out $(which python) script.py</code> 采集 SM 与显存硬件计数器：</p>
    <ul>
      <li><strong>Speed of Light</strong>：RTX 4090 上 <code>square_kernel</code> 达到 <code>86.10%</code> DRAM 吞吐但仅 <code>6.67%</code> Compute 吞吐，确认为纯 <strong>Memory-Bound</strong>；</li>
      <li><strong>Tail Effect（尾波效应）</strong>：1823 个 Block 形成 1 个满波 + 286 个残波（Waves/SM = <code>1.19</code>），将实测占用率从理论 <code>100%</code> 压低至 <code>73.20%</code>；</li>
      <li><strong>Long Scoreboard Stalls</strong>：Warp 停顿等待全局 DRAM 返回数据。</li>
    </ul>
  </div>
</div>

### 快速集成路线：`load_inline` vs Triton vs `torch.compile`

在 PyTorch 中快速验证自定义核函数有三条高频路径：

1. **手写 CUDA C++（`torch.utils.cpp_extension.load_inline`）**：传入 `cuda_sources` 与 `cpp_sources` 函数声明，PyTorch 自动生成 `PYBIND11_MODULE` 与 Ninja 构建文件，直接导出为 Python 可调用函数。
2. **块级编程（Triton `@triton.jit`）**：一个 Program 处理一整行（`BLOCK_SIZE = triton.next_power_of_2(n_cols)`），调试时开启 `TRITON_INTERPRET=1`（或 `@triton.jit(interpret=True)`），用 `var.tensor` 检查 `WrappedTensor` 中间值。
3. **逆向学习编译器（`TORCH_LOGS="output_code"`）**：对 `torch.compile(torch.square)` 开启日志，直接查看 TorchInductor 生成的高效 Triton 核函数与索引策略。

<div markdown="1" class="intuition-box">
  <p class="box-label">PTX 底层透视 · Triton 如何将 1024 元素映射到 128 个线程？</p>
  <p>检视 L1 上游 <code>square_kernel.ptx</code>（<code>.target sm_86</code>, <code>.maxntid 128, 1, 1</code>）：虽然源码只写了向量化的 <code>row * row</code>，LLVM NVPTX 后端为每个线程分配了 8 个步长为 128 元素（512 字节）的地址寄存器 <code>%rd1..%rd8</code>、8 个边界谓词 <code>%p1..%p15</code>（越界由 <code>@!%p mov.u32</code> 填 <code>-inf</code>），最后连续发射 8 条 <code>mul.f32 %f9..%f16</code>。这种静态展开让单线程在等待第一条 <code>ld.global</code> 返回前即可并发发射其余 7 条访存指令，大幅提升指令级并行度（ILP）。</p>
</div>

---

## <span class="step-badge">Step 2</span> 2D/3D 线程坐标到一维显存地址的严格推导（L2 & L3）

GPU 遵循 **SPMD（Single Program, Multiple Data）** 执行模型：所有线程运行同一份 `__global__` 核函数代码，仅依靠内置坐标变量 `gridDim`、`blockDim`、`blockIdx`、`threadIdx` 区分各自负责的数据切片。受 **Amdahl 定律** $\text{Speedup} = \frac{1}{(1-p) + p/S} < \frac{1}{1-p}$ 约束，必须把数据并行占比 $p$ 推近 100%，并在物理显存中确保相邻线程访问连续地址。

### 推导：多维张量线性化与内存合并（Coalescing）的坐标绑定

任何多维张量在 GPU DRAM 中都是一维连续字节数组。设图像高为 $H$、宽为 $W$、通道数为 $C$，我们为 2D/3D 线程块推导线性地址偏移，并分析同一个 **Warp（32 个连续 `threadIdx.x` 线程）** 发出的物理地址模式：

<div markdown="1" class="formula-card">
  <p class="box-label">核心推导 · 线程索引映射到物理显存偏移与 Warp 合并访问</p>
  <p>给定 2D 网格配置 <code>dim3 tpb(16, 16)</code> 与 <code>dim3 blocks(cdiv(W, 16), cdiv(H, 16))</code>（其中 <code>cdiv(a, b) = (a + b - 1) / b</code>）：</p>

$$
\text{col} = \text{blockIdx.x} \cdot \text{blockDim.x} + \text{threadIdx.x}, \qquad \text{row} = \text{blockIdx.y} \cdot \text{blockDim.y} + \text{threadIdx.y}
$$

  <p>在 CUDA 硬件中，一个 Thread Block 内的线程按 <strong><code>threadIdx.x</code> 变化最快</strong>的顺序划分为 32 线程的 Warp（线性线程号 $t_{\text{lin}} = \text{threadIdx.x} + \text{blockDim.x}\cdot \text{threadIdx.y} + \text{blockDim.x}\cdot\text{blockDim.y}\cdot\text{threadIdx.z}$）。因此：</p>
  <ol>
    <li><strong>行主序 2D 矩阵 / 单通道输出</strong>：物理偏移 $\text{idx} = \text{row} \cdot W + \text{col}$。相邻 <code>threadIdx.x</code>（$\Delta \text{col} = 1$）恰好产生步长 $\Delta \text{idx} = 1$ 的连续地址。对于 FP32（4 字节），一个 Warp 访问 $32 \times 4 = 128\ \text{B}$，若首地址对齐则完美合并为 <strong>1 次 128B 缓存行（4 个 32B Sector）事务</strong>。</li>
    <li><strong>若错误互换 <code>row</code> 与 <code>col</code></strong>（令 <code>row</code> 绑定 <code>threadIdx.x</code>）：相邻线程地址步长变为 $\Delta \text{idx} = W$（跨步访问），最坏情况下 32 个线程落入 32 个不同 32B Sector，有效带宽直接暴跌至原来的 $4/32 = 12.5\%$！</li>
    <li><strong>HWC 交错布局（L2 <code>rgb_to_grayscale</code>）</strong>：偏移为 $(\text{row}\cdot W + \text{col})\cdot 3 + c$，同一线程读 <code>r, g, b</code> 连续 3 字节，但相邻线程读取同通道的步长为 3 字节。</li>
    <li><strong>CHW 平面布局（L2 <code>mean_filter</code> & L3 <code>puppy.jpg</code>）</strong>：偏移为 $c\cdot(H\cdot W) + \text{row}\cdot W + \text{col}$。同一通道平面内相邻线程读 <code>r</code>（或 <code>g</code>、<code>b</code>）的步长严格为 <strong>1 字节</strong>，天然实现 100% 合并访问！</li>
  </ol>
</div>

### 三个经典核函数的访问模式演进

![L2 样例一：Grace_Hopper.jpg 用于 HWC 交错存储的逐像素 RGB→Grayscale 核函数（每线程读 3B 写 1B，点对点独立并行）](/assets/images/lecture_002/rgb_to_grayscale/Grace_Hopper.jpg)

![L2 样例二：Grace_Hopper.jpg 用于 CHW 平面存储的 2D Stencil 均值模糊核函数（3D Block dim3(16,16,3)，每线程遍历 17×17 邻域并做动态边界计数）](/assets/images/lecture_002/mean_filter/Grace_Hopper.jpg)

![L3 样例三：puppy.jpg（原始分辨率 3×1330×1920）演示从纯 Python 881 ms 到 CUDA 547 µs（79× 像素面积下仍快 1600× 以上）的并行跨越](/assets/images/lecture_003/puppy.jpg)

- **Lecture 2 `vector_addition`（1D Pointwise）**：`i = blockIdx.x * blockDim.x + threadIdx.x`，通过 `if (i < n)` 防止末尾 Block 越界；`nvcc` 先编译为虚拟指令集 **PTX**，再由驱动/`ptxas` 编译为硬件原生 **SASS**（可用 `cuobjdump --dump-sass` 验证）。
- **Lecture 2 `mean_filter`（2D Stencil + 3D Block）**：使用 `dim3(16, 16, channels)`（$16\times 16\times 3 = 768 \le 1024$），`threadIdx.z` 直接充当通道索引 `channel`，每个输出像素独立累加 $(2r+1)^2$ 窗口内有效邻居，暴露出一个新瓶颈：**相邻像素的 $17\times 17$ 窗口高度重叠，直接读全局内存导致每个输入像素被重复读取上百次**——这正是后续共享内存分块（Tiling）的直接动机。
- **Lecture 3 Python → CUDA 调试心法**：先用两重循环 `blk_kernel(f, blocks, threads, ...)` 或 `blk_kernel2d` 在纯 Python 中验证索引逻辑，再 1:1 译为 CUDA C++；调试期必开 `os.environ['CUDA_LAUNCH_BLOCKING'] = '1'` 将异步错误变为同步栈追踪，并始终用 `CHECK_CUDA(x); CHECK_CONTIGUOUS(x);` 校验张量物理连续性，防止 `.data_ptr<T>()` 踩中非连续 Stride 陷阱。

{% details 思考题：为什么 <code>rgb_to_grayscale_kernel</code> 在 RTX 3090 上把 <code>0.2989f</code> 错写成 <code>0.2989</code> 会导致核函数显著变慢？ %}
在 C/C++ 标准中，不带 `f` 后缀的浮点字面量 `0.2989` 默认为 `double`（FP64）。当它与 `unsigned char` 相乘时，编译器会将像素值提升为 FP64，执行双精度乘加后再截断回 `unsigned char`。

在消费级与工作站级 Ampere GPU（如 RTX 3090 / GA102）上，每个 SM 拥有 **128 个 FP32 单元**，但仅有 **2 个 FP64 单元**（吞吐比低至 $1:64$）。这不仅使算术指令排队阻塞，还会增加寄存器占用。加上 `f` 后缀（`0.2989f`）后全部计算留在 FP32 流水线，2048×2048 图像实测即可达到 `26.8 µs`（约 74% 理论显存带宽上限）。
{% enddetails %}

---

## <span class="step-badge">Step 3</span> SM 调度、占用率与 Roofline 光速模型（L4）

写完正确的 CUDA 核函数后，如何判断它距离硬件物理极限还有多远？Lecture 4 给出了完整的硬件分析框架：**SM 资源约束（Occupancy）+ 分支发散（Warp Divergence）+ Roofline 模型**。

### SM 微架构与 Warp 分支发散的代际差异

以 RTX 3090（GA102，82 SM）为例，每个 SM 由 4 个子处理块（Processing Blocks）组成，每周期最多发射 4 个 Warp（共 128 线程），共享 **64K 个 32-bit 寄存器（256 KiB）** 与 **128 KiB 统一片上 SRAM（L1 Cache + Shared Memory，SMEM 可配 0/8/16/32/64/100 KiB）**，单 SM 最多驻留 **1536 线程（48 Warps）**（数据中心 A100/H100 为 2048 线程 / 64 Warps）。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>Pascal 及之前（$\le \text{sm\_6x}$）</h4>
    <p>同一 Warp 内 32 线程共享 <strong>1 个程序计数器（PC）</strong> 与 Active Mask。遇到 <code>if/else</code> 分叉时串行执行两路，分支结束后硬件保证<strong>自动重聚合</strong>。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>Volta 及之后（$\ge \text{sm\_70}$）</h4>
    <p>引入<strong>独立线程调度（Independent Thread Scheduling）</strong>，每线程独立维护 PC，可交错执行两路访存隐藏延迟，但<strong>不再保证自动重聚合</strong>，Warp 内协作必须显式调用 <code>__syncwarp()</code>。</p>
  </div>
</div>

### 占用率（Occupancy）四重硬约束推导与交互实验

SM 依赖在大量活跃 Warp 之间零周期切换来隐藏指令延迟（约 4 周期）与 DRAM 访存延迟（数百周期）。单个 SM 可同时驻留的活跃 Block 数量 $B_{\text{active}}$ 由以下四项硬件配额的最小值决定：

<div markdown="1" class="formula-card">
  <p class="box-label">公式推导 · SM 活跃 Block 上限与理论占用率</p>

$$
B_{\text{active}} = \min\!\left( B_{\max}^{\text{SM}},\ \left\lfloor \frac{T_{\max}^{\text{SM}}}{T_{\text{block}}} \right\rfloor,\ \left\lfloor \frac{R_{\max}^{\text{SM}}}{32 \cdot \lceil T_{\text{block}}/32 \rceil \cdot r_{\text{thread}}} \right\rfloor,\ \left\lfloor \frac{S_{\max}^{\text{SM}}}{S_{\text{block}}} \right\rfloor \right)
$$

$$
\text{Occupancy} = \frac{B_{\text{active}} \cdot \lceil T_{\text{block}} / 32 \rceil}{W_{\max}^{\text{SM}}}
$$

  <p><strong>实例校验（RTX 3090，<code>tiled_matmul_kernel</code>，<code>TILE_SIZE = 16</code>）</strong>：<code>--ptxas-options=-v</code> 报告 <code>36 registers</code>、<code>2048 bytes smem</code>，$T_{\text{block}} = 256$（8 Warps）：</p>
  <ul>
    <li>线程上限：$\lfloor 1536 / 256 \rfloor = 6$ blocks（若错误选 $T_{\text{block}} = 1024$，则 $\lfloor 1536 / 1024 \rfloor = 1$ block，占用率跌至 $66.7\%$！）；</li>
    <li>寄存器上限：$\lfloor 65536 / (256 \times 36) \rfloor = 7$ blocks（实际硬件按分配粒度对齐）；</li>
    <li>共享内存上限（64 KiB 配置）：$\lfloor 65536 / 2048 \rfloor = 32$ blocks。</li>
  </ul>
  <p>最终瓶颈在线程上限（6 blocks = 48 Warps = 100% 理论占用率），共享内存尚有巨大余量可用于扩大分块尺寸。</p>
</div>

拖动下方交互计算器（以 H100 SM 参数 $W_{\max}=64,\ R_{\max}=65536,\ S_{\max}=228\ \text{KiB}$ 为例），直观观察 Block 大小、每线程寄存器数与 Shared Memory 如何共同触发资源悬崖（Occupancy Cliff）：

<div class="interactive-widget" data-widget="gm-occupancy"></div>

### Roofline 模型与算子融合定量分析

当活跃 Warp 足以掩盖访存延迟时，计算与访存重叠执行，核函数总耗时由两者的较大值主导：

$$
T_{\text{kernel}} \approx \max(T_{\text{mem}}, T_{\text{comp}}) = \max\!\left(\frac{\text{Bytes}}{\text{BW}_{\text{peak}}},\ \frac{\text{FLOPs}}{\text{Perf}_{\text{peak}}}\right)
$$

定义**算术强度（Arithmetic Intensity）** $\text{AI} = \frac{\text{FLOPs}}{\text{Bytes}}$ 与硬件**拐点（Ridge Point）** $\text{AI}^* = \frac{\text{Perf}_{\text{peak}}}{\text{BW}_{\text{peak}}}$：
- 当 $\text{AI} < \text{AI}^*$ 时，核函数受显存带宽限制（**Memory-Bound**），优化核心是**减少 HBM 读写总量**（算子融合、Shared Memory Tiling、低精度）；
- 当 $\text{AI} > \text{AI}^*$ 时，核函数受计算单元限制（**Compute-Bound**），优化核心是**提升指令吞吐与使用 Tensor Core**。

以 RTX 3090（FP32 峰值 $35.6\ \text{TFLOP/s}$，有效显存带宽 $\approx 900\text{–}936\ \text{GB/s}$）为例，其 FP32 拐点高达 $\text{AI}^* \approx 38\ \text{FLOP/Byte}$：

1. **`rgb_to_grayscale`（$2048\times 2048$ `uint8`）**：每像素读 3B + 写 1B = 4B，算术约 5 FLOPs，$\text{AI} \approx 1.25 \ll 38$。访存光速下界 $16\ \text{MB} / 900\ \text{GB/s} \approx 18\ \mu\text{s}$，算力仅需 $\approx 2\ \mu\text{s}$。实测 `26.8 µs`（其中空核启动开销在 Profiler 中约 `3.0 µs`），已逼近物理极限的 74%。
2. **融合 GELU（$1024\times 1024$ FP32）**：Eager PyTorch 将 `x**3`、乘常数、加 `x`、乘 $\sqrt{2/\pi}$、`tanh`、加 1、乘 `0.5*x` 拆成 7+ 个独立核函数，每次读写 4 MB 导致 HBM 往返十余次，耗时 **`435 µs`**；手写单个融合 CUDA 核 `my_gelu_kernel`（仅 12 registers）将全部中间结果保存在寄存器中，HBM 仅读 4 MB + 写 4 MB，耗时直降至 **`55.9 µs`（7.8× 加速）**，甚至快于原生 `F.gelu`（`61.6 µs`）。

---

## <span class="step-badge">Step 4</span> 共享内存分块 GEMM 的算术强度推导与工程细节（L4 & L5）

矩阵乘法 $C_{M\times N} = A_{M\times K} B_{K\times N}$ 是深度学习算力的核心，也是理解从 Memory-Bound 跃迁向 Compute-Bound 的最佳教科书案例。为便于解析，取方阵 $M = N = K$，数据类型为 FP32（每元素 4 字节）。

<div markdown="1" class="formula-card">
  <p class="box-label">核心数学推导 · 理想 GEMM vs 朴素 GEMM vs 共享内存分块 GEMM 算术强度</p>
  <p><strong>总浮点运算量</strong>：每个输出元素 $C_{r,c} = \sum_{k=0}^{N-1} A_{r,k} B_{k,c}$ 需要 $N$ 次乘法与 $N$ 次加法（$2N$ FLOPs），共 $N^2$ 个输出元素，总计算量恒为 $2N^3$ FLOPs。</p>

  <p><strong>1. 算法理论访存下界（理想无限容量缓存）</strong>：矩阵 $A$ 与 $B$ 至少各从全局内存读取一次，共 $2N^2 \times 4 = 8N^2$ 字节（若计入写回 $C$ 为 $12N^2$ 字节）：</p>

$$
\text{AI}_{\text{ideal}} = \frac{2N^3}{2N^2 \cdot 4} = \frac{N}{4}\ \text{FLOP/Byte}
$$

  <p>当 $N = 1024$ 时理论上限达 $256\ \text{FLOP/Byte} \gg 38$，说明大矩阵乘法本质上是 <strong>Compute-Bound</strong> 问题。</p>

  <p><strong>2. 朴素 CUDA GEMM（无共享内存复用）</strong>：每个线程独立遍历 $k = 0 \dots N-1$，每次 FMA（2 FLOPs）从全局内存读取 1 个 $A$ 元素与 1 个 $B$ 元素（共 $2 \times 4 = 8$ 字节）。不计 L1/L2 偶然命中，总全局内存读取量高达 $2N^3 \times 4 = 8N^3$ 字节：</p>

$$
\text{AI}_{\text{naive}} = \frac{2N^3}{2N^3 \cdot 4} = 0.25\ \text{FLOP/Byte}
$$

  <p>对比硬件拐点 $38\ \text{FLOP/Byte}$，朴素核函数 99% 以上的时间都在等待显存带宽！</p>

  <p><strong>3. 共享内存分块 GEMM（Tile 尺寸 $T \times T$）</strong>：将 $C$ 划分为 $(N/T)^2$ 个 $T \times T$ 输出块，每个 Block 由 $T \times T$ 个线程协作，沿 $K$ 维循环 $N/T$ 个 Phase：</p>
  <ul>
    <li><strong>每 Phase 全局内存读取</strong>：加载 1 个 $A$ Tile（$T^2$ 元素）+ 1 个 $B$ Tile（$T^2$ 元素）到 Shared Memory，共 $2T^2 \times 4 = 8T^2$ 字节；</li>
    <li><strong>每 Phase 片上计算</strong>：Block 内 $T^2$ 个线程各自完成长度为 $T$ 的乘加内积，共 $T^2 \times 2T = 2T^3$ FLOPs；</li>
    <li><strong>全局内存总流量</strong>：$(N/T)^2 \times (N/T) \times 8T^2 = \frac{8N^3}{T}$ 字节，严格缩减为朴素版的 $1/T$！</li>
  </ul>

$$
\text{AI}_{\text{tiled}} = \frac{2T^3}{2T^2 \cdot 4} = \frac{T}{4}\ \text{FLOP/Byte}
$$

  <p>当 $T = 16$ 时，$\text{AI}_{\text{tiled}} = 4\ \text{FLOP/Byte}$（访存缩减 $16\times$）；当 $T = 32$ 时，$\text{AI}_{\text{tiled}} = 8\ \text{FLOP/Byte}$（访存缩减 $32\times$）。</p>
</div>

### 共享内存分块核函数的三大工程雷区（L4 & L5）

1. **为什么循环内必须有两次 `__syncthreads()`？**
   Lecture 5 使用 Python 多线程 `threading.Barrier(tpb.y * tpb.x)` 精确模拟了双屏障机制：
   - **第一道屏障（加载之后、计算之前）**：防止 **RAW（Read-After-Write）冒险**——确保 Block 内所有线程都已将当前 Phase 的 `ms`、`ns` 写入共享内存，避免跑得快的线程读到未初始化或上一轮的脏数据。
   - **第二道屏障（计算之后、下轮加载之前）**：防止 **WAR（Write-After-Read）冒险**——确保跑得最慢的线程也已经用完当前 Phase 的 `ms`、`ns`，避免跑得快的线程抢先进入下一轮 `ph + 1` 并覆写共享内存！

2. **任意矩阵尺寸的边界处理与死锁陷阱**：
   当 $H, W, K$ 不是 `tw` 的整数倍时，**绝不能**在核函数开头写 `if (r >= h || c >= w) return;`！因为部分线程提前退出后，剩余线程会永久卡死在 `__syncthreads()` 上，且越界输出对应的线程往往还要负责搬运有效区域所需的 `ms` 或 `ns` 元素。正确做法是让所有线程参与循环，加载阶段使用三元谓词越界补零（`r < h && idx + tc < k ? m[...] : 0.0f`），仅在循环结束写回结果时判断 `if (r < h && c < w) out[r * w + c] = p;`。

3. **动态共享内存的性能陷阱与 `template<int tw>` 破局**：
   在 L5 对 `(5120, 256) @ (256, 5120)` FP32 矩阵乘法的实测中，出现了极具启发性的反直觉现象：

| 版本（`TW = 16`） | 耗时 | 为何出现此性能差异？ |
| :--- | :---: | :--- |
| 朴素 CUDA `matmul` | `6.00 ms` | 无共享内存，依赖 L2 缓存局部性 |
| 动态共享内存 `matmul_dyn`（运行期参数 `int tw`） | `6.64 ms` | **`tw` 非编译期常量 → 编译器无法展开内层循环，且动态地址乘法拖慢流水线** |
| 静态共享内存 `matmul_static`（`constexpr int tw = 16`） | **`4.34 ms`** | 编译器完全展开 16 次 FMA，共享内存偏移退化为立即数 |
| 模板动态共享内存 `template<int tw>` + `switch(TW)` | **`4.35 ms`** | **兼得运行时动态分配共享内存与编译期完全循环展开** |
| Numba `@cuda.jit` 动态共享内存 | `16.2 ms` | 运行期动态步长与边界检查指令开销大 |

### 为什么 $T=16$ 依然不够快？引出线程粗化（Thread Coarsening）

观察上面的算术强度推导：即便将 Tile 提升到 $T = 32$（每 Block 达硬件上限 $32 \times 32 = 1024$ 线程），$\text{AI}_{\text{tiled}} = 8\ \text{FLOP/Byte}$ 仍然远低于 RTX 3090 的 FP32 拐点 $38\ \text{FLOP/Byte}$；并且内层每做 1 次 FMA（2 FLOPs）需要从 Shared Memory 读取 2 个浮点数（8 字节），共享内存自身带宽也成为瓶颈。

PMPP 第 6 章给出的下一步破局方案是**线程粗化（Thread Coarsening / Register Tiling）**：让单个线程不再只算 1 个输出元素，而是在寄存器中维护一个 $r_m \times r_n$ 的微输出子块（例如 $8\times 8$）：
- 每次从 Shared Memory 读入 $r_m$ 个 $A$ 元素与 $r_n$ 个 $B$ 元素到寄存器，在寄存器内直接完成 $r_m \times r_n$ 次外积累加（$2 r_m r_n$ FLOPs），将 **Shared Memory 访存需求再降低 $\frac{r_m r_n}{r_m + r_n}$ 倍**；
- 同时扩大单个 Block 覆盖的全局输出 Tile 尺寸（如 $128 \times 128$），将全局内存算术强度一举推过硬件拐点！

<div markdown="1" class="takeaway">
  <strong>Part 1 核心工程心法总结</strong>
  <ul>
    <li><strong>工具先行</strong>：永远用 CUDA Event + Warmup 测时，用 PyTorch Profiler 看系统时间线与 HtoD 拷贝，用 <code>ncu</code> 看 Speed of Light、Tail Effect 与 Scoreboard Stall，用 <code>--ptxas-options=-v</code> 监控寄存器与共享内存。</li>
    <li><strong>地址连续即带宽</strong>：让 <code>threadIdx.x</code> 始终沿最内层连续内存维度移动，保证 Warp 合并访存；消费级 GPU 切忌遗漏 <code>f</code> 后缀误触 FP64。</li>
    <li><strong>数据复用破带宽墙</strong>：逐元素算子靠<strong>算子融合</strong>（GELU 7.8×），矩阵/卷积算子靠<strong>共享内存分块</strong>将全局访存降低 $T$ 倍（$\text{AI} = T/4$），再配合 <code>template&lt;int tw&gt;</code> 循环展开与<strong>线程粗化</strong>逼近算力峰值。</li>
  </ul>
</div>

---

## 自测思考题

{% details 思考题 1：若在 RTX 3090（每 SM 上限 1536 线程、65536 个 32-bit 寄存器）上编写一个核函数，选择 <code>blockDim = 256</code> 且 <code>ptxas</code> 报告每线程使用 64 个寄存器，此时理论占用率是多少？限制因素是什么？ %}
先分别计算各项约束下的单 SM 最大 Block 数：
1. **线程上限**：$\lfloor 1536 / 256 \rfloor = 6$ blocks；
2. **寄存器上限**：每 Block 需 $256 \times 64 = 16384$ 个寄存器，单 SM 共 65536 个寄存器，因此最多容纳 $\lfloor 65536 / 16384 \rfloor = 4$ blocks；
3. **实际驻留 Block 数**：$\min(6, 4) = 4$ blocks，对应活跃线程数 $4 \times 256 = 1024$（32 Warps）。

因此理论占用率为 $1024 / 1536 = 66.7\%$，首要限制因素为 **寄存器文件（Register File）**。若希望提升至 100% 占用率，需将每线程寄存器用量控制在 $\lfloor 65536 / 1536 \rfloor = 42$（按分配粒度通常 $\le 40$）以内，同时注意用 `ncu` 检查是否引发 Register Spill。
{% enddetails %}

{% details 思考题 2：在共享内存分块 GEMM 中，如果把第二道 <code>__syncthreads()</code> 删掉，程序在什么情况下会算出错误结果？为什么用小矩阵测试时偶尔看起来“是对的”？ %}
删掉第二道 `__syncthreads()` 会引入 **WAR（Write-After-Read）数据竞争**：当某个 Warp 完成当前阶段 `ph` 的乘加循环后，它会立即跳回外层 `for` 循环的下一阶段 `ph + 1`，将新的全局内存数据覆写进 `M_tile` / `N_tile`；如果同 Block 内的其他 Warp 尚未完成阶段 `ph` 的点积读取，它们就会读到被新阶段覆写后的错误数值。

当 `TILE_SIZE = 4`（一个 Block 只有 16 线程，属于同一个 Warp）时，同 Warp 内所有线程在单周期内同步推进，因而偶然掩盖了缺少屏障的 Bug；但只要 `TILE_SIZE >= 8`（64 线程 = 2 Warps 及以上），不同 Warp 的调度进度相互独立，必然出现非确定性的数值错误。
{% enddetails %}

{% details 思考题 3：结合 L1 的 <code>ncu</code> 日志，为什么 Grid Size 为 1823、Block Size 为 128 的 <code>square_kernel</code> 在理论占用率 100% 的情况下，实测 Achieved Occupancy 只有 60.7%–73.2%？ %}
核心原因是 **Tail Effect（尾波效应）**。假设目标 GPU 在 100% 理论占用率下，全部 SM 每一“满波（Full Wave）”可同时并发执行 $B_{\text{wave}}$ 个 Thread Block（例如在 `triton_profile` 的 RTX 4090 上 $B_{\text{wave}} = 128\ \text{SMs} \times 12\ \text{blocks/SM} = 1536$，或按日志对应 1537）。

当总 Grid Size 为 `1823` 时，前 1537 个 Block 填满全部 SM 执行第 1 个满波，但最后剩余的 `286` 个 Block 只能占据不到 1/5 的 SM 执行第 2 个残波（`Waves Per SM = 1.19`）。在这段残波执行期间，其余 80% 的 SM 处于完全空转状态，从而把整个核函数时间加权平均后的实测占用率从 100% 拉低到 `73.20%`。通过增大批次/问题规模（增加总波次数）或对维度进行对齐填充，可有效摊薄尾波占比。
{% enddetails %}
