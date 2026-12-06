本讲由 NVIDIA 工程师 **Vicki Wang** 主讲（2025 年 12 月 6 日，对应上游讲稿 [`upstream/lecture_086/cute_dsl_introduce.pdf`](https://github.com/gpu-mode/lectures/blob/main/lecture_086/cute_dsl_introduce.pdf)，共 39 页），系统介绍了 NVIDIA 在 **CUTLASS 4.x** 中推出的 Python 原生低级张量编程前端 **CuTeDSL（`nvidia-cutlass-dsl` / `cutlass.cute`）**。

整场讲座以 GPU MODE / NVIDIA Blackwell NVFP4 内核竞赛实战场景为主线，完整演示了如何完全在 Python 中编写逼近硬件光速（Speed-of-Light, SOL）的 GPU 内核：从最小 `Hello World` 出发，依次推进至 **NVFP4 Block-Scaled GEMV**（`@cute.jit`、`@cute.kernel`、`local_tile`、`TensorSSA`、AST 控制流与软件流水线）、**Blackwell (`SM100` / `tcgen05`) Block-Scaled GEMM**（TMA 异步加载、SMEM→TMEM 的 S2T 拷贝、`tcgen05.MmaMXF4NVF4Op` 张量核心指令、TMEM→Register 的 T2R 拷贝、`@cute.struct`/`SmemAllocator` 与 Warp-Specialized 异步流水线）、**Dual GEMM（SwiGLU Epilogue 融合）**、**Grouped GEMM（设备端动态更新 TMA 描述符）**，最后覆盖 **JIT 预编译缓存、调试打印、IR/PTX/CUBIN 导出、Nsight Compute 源码-SASS 关联与内联 PTX 逃生舱**。

---

## 1. 为什么选择 CUTLASS 与 CuTeDSL？（Slides 2–4）

### 1.1 追求硬件光速（SOL）性能的抽象光谱（Slide 2）

为什么在已经存在高层编译型内核生成器（如 Triton）的今天，依然需要 CUTLASS 与 CuTeDSL？讲稿从三类 GPU 编程抽象层次给出定位：

```text
抽象层次 / 自动化程度                                     底层硬件控制力 / Day-0 新特性覆盖
┌─────────────────────────┐   ┌─────────────────────────┐   ┌─────────────────────────┐
│         TRITON          │   │         CUTLASS         │   │           PTX           │
│  高层编译器自动代码生成   │   │  结构化、可组合的底层原语 │   │   手工编写虚拟汇编指令   │
│  （隐藏大部分硬件细节）   │   │  （生产力与控制力平衡）  │   │  （极高控制力/极高开发成本）│
└─────────────────────────┘   └─────────────────────────┘   └─────────────────────────┘
  常见算子性能优秀，但难以表达    Day-0 完整暴露最新硬件特性    完全手动管理寄存器/同步/布局
  前沿算法创新与细粒度硬件特性    跨代 GPU 架构模块化可扩展     工程维护成本极高
```

核心工程动因如下：

- **基于编译器的高层生成器（High-level Generators）非常流行**：它们隐藏并自动化了大量内存布局、同步与调度细节，在常见算子场景下可以获得优秀性能；但存在两大局限：
  1. **算法创新需要更底层的抽象（Lower-level Abstractions）**：例如块缩放微精度格式（MXFP4 / NVFP4）、定制 Warp Specialization 拓扑或非常规融合 Epilogue；
  2. **前沿硬件特性需要细粒度控制**：例如 Hopper/Blackwell 上的 **PDL（[Programmatic Dependent Launch and Synchronization](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#programmatic-dependent-launch-and-synchronization)）**、TMEM 显式生命周期管理与设备端 TMA 描述符更新。
- **使用 CUTLASS 的核心优势**：
  - **Day-0 即可用且具备完整控制权（Available on day 0 with full control）**：新架构发布首日即可直接调用新硬件指令；
  - **全场景高性能的表达性抽象（Expressive abstractions for performance in all cases）**；
  - **跨 GPU 架构代际稳健的模块化与可扩展设计（Modular and extensible design robust throughout GPU generations）**。

### 1.2 CUTLASS 软件栈与 Python 化定位（Slide 3）

CUTLASS 开源托管于 [`https://github.com/NVIDIA/cutlass`](https://github.com/NVIDIA/cutlass)，提供面向不同规模与控制粒度的多层入口。在 **GTC'25（[Session S74639](https://www.nvidia.com/en-us/on-demand/session/gtc25-s74639/)）** 推出的 **CuTeDSL** 首批开放了最底层的 **CuTe** 与 **CuTe Atoms** 两层，将成熟的底层张量编程模型与 Tensor Core 完全控制权直接带入 Python 生态，支持 AI 研究人员与系统工程师进行快速原型验证与秒级迭代（相较传统 C++ 模板元编程动辄数分钟的 `nvcc` 编译时间）。

```text
  ▲  更多预调优配方（More pre-tuned recipes）
  │
  │  ┌─────────────────────────────────────────────────────────────────────────┐
  │  │                 Device Layer (Gemm Universal, Conv, etc.)               │
  │  └─────────────────────────────────────────────────────────────────────────┘
  │  ┌─────────────────────────────────────────────────────────────────────────┐
  │  │                           CUTLASS Kernel Layer                          │
  │  │  [SM90 GEMM TMA WS Ping-pong]  [SM90 GEMM TMA WS Cooperative]           │
  │  │  [SM100 GEMM TMA WS]           [SM100 GEMM TMA A from TMEM]   ...       │
  │  └─────────────────────────────────────────────────────────────────────────┘
  │  ┌─────────────────────────────────────────────────────────────────────────┐
  │  │                             Collective Layer                            │
  │  │  [Collective MMA SM90 TMA SS]  [Collective MMA SM100 TMA]               │
  │  │  [Collective MMA SM100 ATMEM]  [Collective Epilogue TMA]      ...       │
  │  └─────────────────────────────────────────────────────────────────────────┘
  │  ╔═════════════════════════════════════════════════════════════════════════╗
  │  ║                   CuTe: Tiled Copy & Tiled MMA                          ║ ◄── CuTeDSL
  │  ╠═════════════════════════════════════════════════════════════════════════╣     首批开放层
  │  ║                              CuTe Atoms                                 ║     （直接暴露
  │  ║  [TMEM load]  [TMEM store]  [TMA]  [MMA SM90]  [MMA SM100]    ...       ║      底层原语）
  │  ╚═════════════════════════════════════════════════════════════════════════╝
  ▼  更精细的硬件控制力（More Control）
```

### 1.3 快速上手：安装与 `Hello World`（Slide 4）

CuTeDSL 通过标准 Python Wheel 分发，无需配置庞大的 C++ CMake 工程，三步即可在 GPU 上编译并运行内核：

1. 安装依赖包：

```bash
pip install nvidia-cutlass-dsl
```

2. 编写 `hello_world.py`：

```python
import cutlass
import cutlass.cute as cute

@cute.kernel
def kernel():
    tidx, _, _ = cutlass.nvvm.thread_idx()
    if tidx == 0:
        cute.print_("Hello world")

@cute.jit
def host():
    kernel().launch(
        grid=(1, 1, 1), block=(32, 1, 1)
    )

host()
```

3. 直接执行：

```bash
python3 hello_world.py
```

---

## 2. 用 Python 编写 NVFP4 Block-Scaled GEMV（Slides 5–10）

本节以带块缩放因子（Block Scaling Factors）的批处理矩阵-向量乘（Batched GEMV，即 $N = 1$ 的特例：$A$ 形状 $(M, K, L)$、$B$ 形状 $(N=1, K, L)$、输出 $C$ 形状 $(M, N=1, L)$，附带 `sfa` 与 `sfb` 缩放因子张量）为例，展示原生实现（从全局内存加载到寄存器、反量化为 FP32 执行 FMA 并写回全局内存）中 CuTeDSL 的核心语法与编译语义。

### 2.1 `@cute.jit` 主机端入口（Slide 5）

`@cute.jit` 是主机端（Host-side）的 JIT 编译入口，负责根据原始指针和问题维度构造 CuTe 张量视图、计算 Grid 启动维度、配置内核参数，或被其他 DSL 函数调用：

```python
@cute.jit
def my_kernel(
    a_ptr: cute.Pointer,
    b_ptr: cute.Pointer,
    sfa_ptr: cute.Pointer,
    sfb_ptr: cute.Pointer,
    c_ptr: cute.Pointer,
    problem_size: tuple,
):
    # Unpack the problem size.
    m, _, k, l = problem_size

    # Create the A Tensor with (M, K, L) : (K, 1, M * K) layout.
    a_tensor = cute.make_tensor(
        a_ptr, cute.make_layout((m, cute.assume(k, 32), l), stride=(cute.assume(k, 32), 1, cute.assume(m * k, 32)))
    )
    # Create the scale A Tensor with (((32, 4), REST_M), ((SF_K, 4), REST_K), (1, REST_L)) shape.
    # Details see https://docs.nvidia.com/cuda/cublas/index.html?highlight=fp4#d-block-scaling-factors-layout
    sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(a_tensor.shape, sf_vec_size)
    # ... manage other parameters

    # Compute grid shape, let each block handle 128 output elements
    grid = (cute.ceil_div(c_tensor.shape[0], 128), 1, c_tensor.shape[2])

    # Launch the CUDA kernel
    kernel(a_tensor, b_tensor, sfa_tensor, sfb_tensor, c_tensor).launch(
        grid=grid,
        block=[threads_per_cta, 1, 1],
        cluster=(1, 1, 1),
    )
    return
```

> **关键细节说明**：`cute.assume(k, 32)` 向编译器注入静态整除性假设（$k$ 是 32 的整数倍），这是后续生成 128-bit 宽向量访存指令与无对齐分支代码的关键信息；`blockscaled_utils.tile_atom_to_shape_SF` 则依据 cuBLAS FP4 块缩放因子规范构造 `(((32, 4), REST_M), ((SF_K, 4), REST_K), (1, REST_L))` 分层布局。

### 2.2 `@cute.kernel` 设备端内核与调用兼容性规则（Slide 6）

`@cute.kernel` 定义实际在 GPU 上执行的核函数，语义等价于 CUDA C++ 中的 `__global__ void kernel(...)`：

```python
@cute.kernel
def kernel(
    mA_mkl: cute.Tensor,
    mB_nkl: cute.Tensor,
    mSFA_mkl: cute.Tensor,
    mSFB_nkl: cute.Tensor,
    mC_mnl: cute.Tensor,
):
    # Get CUDA block and thread indices
    bidx, bidy, bidz = cute.arch.block_idx()
    tidx, _, _ = cute.arch.thread_idx()

    # Do other computation ...
```

普通 Python 函数、`@cute.jit` 函数与 `@cute.kernel` 函数之间的相互调用严格遵循下表所示的 **Caller-Callee Compatibility** 规则：

| 调用方（Caller） | 被调方（Callee） | 是否允许 | 编译 / 运行时行为（Compilation / Runtime） |
| :--- | :--- | :---: | :--- |
| Python function | `@jit` | 允许 | 通过 DSL 运行时（DSL runtime）触发编译与调用 |
| Python function | `@kernel` | 禁止 | N/A（抛出错误；必须经由 `@jit` 启动内核） |
| `@jit` | `@jit` | 允许 | 编译期调用并内联（Compile-time call, inlined） |
| `@jit` | Python function | 允许 | 编译期调用、内联，仅用于追踪（Compile-time call, inlined, tracing-only） |
| `@jit` | `@kernel` | 允许 | 通过 GPU 驱动或运行时动态启动（Dynamic call via GPU driver or runtime） |
| `@kernel` | `@jit` | 允许 | 编译期调用并内联（Compile-time call, inlined） |
| `@kernel` | Python function | 允许 | 编译期调用、内联，仅用于追踪（Compile-time call, inlined, tracing-only） |
| `@kernel` | `@kernel` | 禁止 | N/A（抛出错误；不支持在核函数内直接调另一核函数） |

### 2.3 CuTe 基础布局切分与索引（Slide 7）

在执行 `cute.copy` 与 `cute.gemm` 之前，必须先对全局张量缓冲区执行层级切分（Partition），随后通过 `slice` 或 Python 下标 `[]` 按 Block、Warp 或 Thread 粒度索引子视图：

```python
# Partition matrix A into local tiles (shape: [block_M, block_K, rest_M, rest_K, rest_L])
gA_mkl = cute.local_tile(
    mA_mkl, cute.slice_(mma_tiler_mnk, (None, 0, None)), (None, None, None)
)
# Each block handles a tile of matrix A
# Each thread handles one row inside the tile
tAgA = gA_mkl[tidx, None, bidx, None, bidz]
```

上述切分的双重视角几何对应关系如下：

```text
  [1] 按 Batch 的 Block 切分视角 (gA_mkl)        [2] 单个 Block 内的 Thread 切分视角 (tAgA)
  ┌──────────────┬──────────────┐   ┌───┐        ┌──────────────┐   ┌───┐
  │   block_K    │              │   │   │        │ tidx=0 ─────►│   │ 0 │
  ├──────────────┤              │   │ b │        ├──────────────┤   ├───┤
  │  (bidx, 0)   │              │   │ l │        │ tidx=1 ─────►│   │ 1 │
  │   block_M    │    rest_K    │   │ o │        ├──────────────┤   ├───┤
  ├──────────────┼──────────────┤   │ c │        │ tidx=2 ─────►│   │ 2 │
  │              │              │   │ k │        ├──────────────┤   ├───┤
  │   rest_M     │              │   │ _ │        │ ...          │   │...│
  │              │              │   │ N │        └──────────────┘   └───┘
  └──────────────┴──────────────┘   └───┘        每个线程处理当前 Tile 内的一整行 K 元素
       矩阵 A (M × K, Batch L)      向量 B
```

### 2.4 `Tensor` 与 `TensorSSA` 寄存器向量建模（Slide 8）

CuTeDSL 明确区分了内存视图类型的 **`Tensor`**（参考 [`tensor.ipynb`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/tensor.ipynb)）与线程私有值语义类型的 **`TensorSSA`**（参考 [`tensorssa.ipynb`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/tensorssa.ipynb)）：

- **`Tensor`**：由一个迭代器（指针/基址）和一个布局（Layout）复合而成（$\text{Tensor} = \text{Iterator} \circ \text{Layout}$），描述内存或寄存器缓冲区的寻址映射；
- **`TensorSSA`**：面向 CuTe `Tensor` 的线程本地数据模型，采用**值语义（Value Semantics）且不可变（Immutable）**：
  - 基于硬件向量寄存器，完整支持嵌套 CuTe Shape；
  - 通过 `.load()` 将张量元素加载为向量值，通过 `.store()` 将向量数据写回目标张量；
  - 支持运算符重载（如 `+`、`*`、`.to(...)`）以表达向量化逐元素运算。

以下为简化后的 NVFP4 GEMV 核心计算循环（展示 `Tensor` 与 `TensorSSA` 的关键 API）：

```python
res = cute.zeros_like(tCgC, cutlass.Float32)
# Get the number of k tiles of the reduction loop
k_tile_cnt = gA_mkl.layout[3].shape
for k_tile in range(k_tile_cnt):
    # Slice data on k_dimension
    tAgA = gA_mkl[tidx, None, bidx, k_tile, bidz]
    tBgB = gB_nkl[0, None, bidy, k_tile, bidz]

    # Take tAgA/tBgB layouts and create Rmem Tensor
    # tArA.layout: (64): (1)
    # tBrB.layout: (64): (1)
    tArA = cute.make_rmem_tensor_like(tAgA, cutlass.Float32)
    tBrB = cute.make_rmem_tensor_like(tBgB, cutlass.Float32)

    # Load NVFP4 into register (TensorSSA)
    a_val_nvfp4 = tAgA.load()  # vector<64xf4E2M1FN>
    b_val_nvfp4 = tBgB.load()  # vector<64xf4E2M1FN>

    # Convert float32 for computation (FFMA)
    a_val = a_val_nvfp4.to(cutlass.Float32)  # vector<64xf32>
    b_val = b_val_nvfp4.to(cutlass.Float32)  # vector<64xf32>

    # Store the converted values to Rmem CuTe tensors
    tArA.store(a_val)
    tBrB.store(b_val)

    # Iterate over SF vector tiles and compute the scale & matmul accumulation
    for i in cutlass.range_constexpr(mma_tiler_mnk[2]):
        res += tArA[i] * tBrB[i]
```

### 2.5 Python AST 控制流重写：静态求值 vs 动态 SCF IR（Slide 9）

在控制流处理上（详见官方文档 [`dsl_control_flow.rst`](https://github.com/NVIDIA/cutlass/blob/main/media/docs/pythonDSL/cute_dsl_general/dsl_control_flow.rst)），CuTeDSL 会遍历 Python 的抽象语法树（AST），并将遇到的控制流结构转换为结构化中间表示（MLIR SCF IR）。用户可以直接编写标准 Python 循环与分支，编译器将根据控制流类型决定**在编译期通过 Python 直接求值展开**，还是**生成动态 MLIR SCF 控制流节点**。

此外，`cutlass.range` 支持高级循环展开（`unroll` / `unroll_full`）与软件流水线（`prefetch_stages`）控制（详见 [`blackwell/tutorial_gemm/fp16_gemm_0.py`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/blackwell/tutorial_gemm/fp16_gemm_0.py)）。完整处理矩阵如下：

| 控制流写法（Control Flow） | AST 重写（AST Rewrite） | Python 编译期求值（Python Evaluation） | 生成 MLIR SCF 节点（Scf Node Generation） |
| :--- | :---: | :---: | :---: |
| `if cutlass.const_expr()` | 否 | 是 | 否 |
| `if pred` | 是 | 否 | 是 |
| `while cutlass.const_expr()` | 否 | 是 | 否 |
| `while pred` | 是 | 否 | 是 |
| `for i in cutlass.range_constexpr()` | 否 | 是 | 否 |
| `for i in range()` | 是 | 否 | 是 |
| `for i in cutlass.range()` | 是 | 否 | 是 |

### 2.6 软件流水线（Software Pipeline）自动展开（Slide 10）

借助 `cutlass.range(k_tile_cnt, prefetch_stages=self.num_ab_stage - 2)`，开发者只需编写简洁的单层主循环，编译器即可自动重写生成完整的**前置预取（Prefetch Prologue）+ 异步非阻塞探测（`try_wait` / `try_acquire`）+ 稳态主循环（Mainloop）**代码：

**开发者编写的高层流水线代码（左栏）**：

```python
# ((atom_v, rest_v), RestK)
tBgB = tBgB[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]

if warp_idx == 0:
    # //////////////////////////////////////////////////////////////////////////
    # MAINLOOP
    # //////////////////////////////////////////////////////////////////////////
    for k_tile in cutlass.range(
        k_tile_cnt, prefetch_stages=self.num_ab_stage - 2
    ):
        # wait for AB buffer empty
        producer_handle = ab_producer.acquire_and_advance()

        # TMA load A/B
        cute.copy(...)
        cute.copy(...)

        if is_leader_cta:
            # Wait for AB buffer full
            consumer_handle = ab_consumer.wait_and_advance()

            # tCtAcc += tCrA * tCrB
            num_kblks = cute.size(tCrA, mode=[2])
            for kblk_idx in cutlass.range(num_kblks, unroll_full=True):
                kblk_crd = (None, None, kblk_idx, consumer_handle.index)

                cute.gemm(...)
                # Enable accumulate on tCtAcc after first kblock
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # Async arrive AB buffer empty
            consumer_handle.release()

    # Async arrive accumulator buffer full
    if is_leader_cta:
        acc_pipeline.producer_commit(acc_producer_state)
```

**编译器等价展开的显式软件流水线实现（右栏）**：

```python
tBgB = tBgB[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]

# Pipelining TMA load A/B and MMA mainloop
prefetch_k_tile_cnt = cutlass.min(self.num_ab_stage - 2, k_tile_cnt)
if warp_idx == 0:
    # Prefetch TMA load A/B
    for k_tile_idx in cutlass.range(prefetch_k_tile_cnt, unroll=1):
        # Conditionally wait for AB buffer empty
        producer_handle = ab_producer.acquire_and_advance()

        # TMA load A/B
        cute.copy(...)
        cute.copy(...)

    peek_ab_full_status = cutlass.Boolean(False)
    if is_leader_cta:
        peek_ab_full_status = ab_consumer.try_wait()

    # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt + k_tile + 1
    peek_ab_empty_status = ab_producer.try_acquire()

    # MMA mainloop
    for k_tile_idx in cutlass.range(k_tile_cnt):
        # Conditionally wait for AB buffer empty
        if k_tile_idx < k_tile_cnt - prefetch_k_tile_cnt:
            producer_handle = ab_producer.acquire_and_advance(
                peek_ab_empty_status
            )

            # TMA load A/B
            cute.copy(...)
            cute.copy(...)

        if is_leader_cta:
            # Conditionally wait for AB buffer full
            consumer_handle = ab_consumer.wait_and_advance(peek_ab_full_status)

            # tCtAcc += tCrA * tCrB
            num_kblks = cute.size(tCrA, mode=[2])
            for kblk_idx in cutlass.range(num_kblks, unroll_full=True):
                kblk_crd = (None, None, kblk_idx, consumer_handle.index)

                cute.gemm(...)
                # Enable accumulate on tCtAcc after first kblock
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

            # Async arrive AB buffer empty
            consumer_handle.release()

        # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt + k_tile + 1
        peek_ab_empty_status = ab_producer.try_acquire()

        # Peek (try_wait) AB buffer full for k_tile = k_tile + 1
        peek_ab_full_status = ab_consumer.try_wait()

    # Async arrive accumulator buffer full
    if is_leader_cta:
        acc_pipeline.producer_commit(acc_producer_state)
```

---

## 3. 用 Python 编写 Blackwell（`SM100` / `tcgen05`）Block-Scaled GEMM（Slides 11–27）

本节完整剖析如何在 CuTeDSL 中驾驭 NVIDIA Blackwell（`SM100`）架构的高级硬件特性，实现带缩放因子（`sfa`, `sfb`）的 NVFP4/MXFP4 矩阵乘法（$C = (A \cdot \text{SFA}) \times (B \cdot \text{SFB})$）。

### 3.1 五阶段数据通路总览（Slide 11）

Blackwell 块缩放 GEMM 的端到端数据搬运与计算管线分为五个阶段：

1. **TMA Load（GMEM → SMEM）**：使用硬件 Tensor Memory Accelerator（TMA）将 $A$、$B$、$\text{scaleA}$、$\text{scaleB}$ 四个张量从全局内存异步加载至共享内存（Shared Memory）；
2. **S2T Load（SMEM → TMEM）**：使用 `tcgen05` 专用拷贝指令将 $\text{scaleA}$、$\text{scaleB}$ 从共享内存搬运至 Blackwell 新增的片上张量内存（Tensor Memory, TMEM）；
3. **Tensor Core 计算（`tcgen05` MMA）**：从 SMEM 读取 $A, B$、从 TMEM 读取缩放因子并直接向 TMEM 中的累加器张量执行矩阵乘加；
4. **T2R Load（TMEM → Register）**：使用 SIMT 线程级加载指令将累加结果从 TMEM 读入寄存器文件；
5. **Global Store（Register → GMEM）**：完成 Epilogue 变换后将结果从寄存器写回全局内存张量 $C$。

### 3.2 高级特性一：TMA Load（Slides 12–14）

TMA 加载遵循经典的 **“主机端构造 Atom 与坐标张量 → 设备端分区准备视图 → 主循环内发起异步 `cute.copy`”** 三步曲：

```python
# ==============================================================================
# Step 1 [Host @cute.jit]: 构造 TMA Atom 与 TMA 坐标张量
# ==============================================================================
# Setup TMA for A
tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
    cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
    a_tensor,        # a_tensor.layout: (M, K, L) : (K, 1, M * K)
    a_smem_layout,   # a_smem_layout: S<3,4,3> o 0 o ((128,64),1,4):((256,1),0,64)
    mma_tiler_mnk,   # (128, 128, 256)
    tiled_mma,       # mma_op: MmaMXF4NVF4Op(sf_dtype, (128, 128, 64),
                     #         CtaGroup.ONE, OperandSource.SMEM)
)

# ==============================================================================
# Step 2 [Device @cute.kernel]: 对 GMEM 与 SMEM 缓冲区进行分区以适配 TMA 指令
# ==============================================================================
# Partition global tensor via mma_tiler shape (128, 128, 256)
# (bM, bK, RestM, RestK, RestL)
gA_mkl = cute.local_tile(
    mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
)
# Partition global tensor via MMA op shape (128, 128, 64)
# (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
tCgA = thr_mma.partition_A(gA_mkl)

# Partition global/shared tensor to fit TMA load
# tAsA: ((atom_v, rest_v), STAGE)
# tAgA: ((atom_v, rest_v), RestM, RestK, RestL)
tAsA, tAgA = cpasync.tma_partition(
    tma_atom_a,
    0,                         # Used for CGA config
    cute.make_layout(1),       # Used for CGA config
    cute.group_modes(sA, 0, 3),   # sA.shape: ((128,64), 1, 4, 1) -> (MMA, MMA_M, MMA_K, STAGE)
    cute.group_modes(tCgA, 0, 3), # tCgA.shape: ((128,64), 1, 4, 1, 1, 1) -> (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
)

# ==============================================================================
# Step 3 [Device @cute.kernel]: 在 k_tile 循环中触发 TMA 异步加载
# ==============================================================================
# Execute k_tile loop
for k_tile in range(k_tile_cnt):
    # TMA Load A Tensor
    cute.copy(
        tma_atom_a,
        tAgA[(None, k_tile)],
        tAsA[(None, ab_empty.index)],
        tma_bar_ptr=ab_empty.barrier,  # TMA barrier pointer
    )
```

### 3.3 高级特性二：S2T Copy（Shared Memory → Tensor Memory，Slides 15–17）

对于缩放因子张量 `SFA` / `SFB`，Blackwell `tcgen05` 要求在发起块缩放 MMA 之前将其从 SMEM 搬入 TMEM，同样遵循“构造 Tiled Copy → 分区源/目标张量 → 循环调用 `cute.copy`”的三步范式：

```python
# ==============================================================================
# Step 1: 构造带有合适配置的 Tiled S2T Copy
# ==============================================================================
# Partition for S2T copy of SFA/SFB
# Make S2T CopyAtom
copy_atom_s2t = cute.make_copy_atom(
    tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE),
    sf_dtype,
)
tiled_copy_s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA)
thr_copy_s2t_sfa = tiled_copy_s2t_sfa.get_slice(0)

# ==============================================================================
# Step 2: 分区共享内存（Source）与张量内存（Destination）
# ==============================================================================
# ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
tCsSFA_s2t = thr_copy_s2t_sfa.partition_S(sSFA)
# ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K)
tCtSFA_s2t = thr_copy_s2t_sfa.partition_D(tCtSFA)

# ==============================================================================
# Step 3: 在主循环中针对每个 k_tile 阶段执行 S2T 拷贝
# ==============================================================================
for k_tile in cutlass.range(k_tile_cnt):
    # ... copy data from global to shared memory

    # Copy SFA/SFB to tmem
    s2t_stage_coord = (None, None, None, None, ab_full.index)
    tCsSFA_s2t_staged = tCsSFA_s2t[s2t_stage_coord]
    cute.copy(
        tiled_copy_s2t_sfa,
        tCsSFA_s2t_staged,
        tCtSFA_s2t,
    )
```

### 3.4 高级特性三：Blackwell Tensor Core（`tcgen05` MMA，Slides 18–20）

构造面向 NVFP4/MXFP4 块缩放矩阵乘的 `tcgen05.MmaMXF4NVF4Op`，通过 `make_fragment_A/B/C` 绑定 SMEM 源操作数与 TMEM 累加器，并在全展开的 `kblock_idx` 内循环中更新缩放因子迭代器后发起 `cute.gemm`：

```python
# ==============================================================================
# Step 1: 构造匹配目标 Tensor Core 配置的 Tiled MMA
# ==============================================================================
# Pick the right tensor core operation
mma_op = tcgen05.MmaMXF4NVF4Op(
    sf_dtype,
    (128, 128, 64),  # (MMA, MMA_M, MMA_K)
    tcgen05.CtaGroup.ONE,
    tcgen05.OperandSource.SMEM,
)
tiled_mma = cute.make_tiled_mma(mma_op)

# ==============================================================================
# Step 2: 构造 Tensor Core 的 A、B、Acc 操作数（A/B 来自 SMEM，Acc 驻留 TMEM）
# ==============================================================================
# (MMA, MMA_M, MMA_K, STAGE)
tCrA = tiled_mma.make_fragment_A(sA)
# (MMA, MMA_N, MMA_K, STAGE)
tCrB = tiled_mma.make_fragment_B(sB)
# (MMA, MMA_M, MMA_N)
tCtAcc = tiled_mma.make_fragment_C(mma_tiler_mnk[:2])

# ==============================================================================
# Step 3: 遍历每个 kBlock，更新缩放因子迭代器并执行矩阵乘累加
# ==============================================================================
# For each k block, set the scale factor tensors iterator in tiled_mma
# and perform the blockscaled GEMM tensor-core operation.
num_kblocks = cute.size(tCrA, mode=[2])
for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
    tiled_mma.set(
        tcgen05.Field.SFA,
        gCtSFA[kblock_idx].iterator,
    )
    tiled_mma.set(
        tcgen05.Field.SFB,
        gCtSFB[kblock_idx].iterator,
    )
    cute.gemm(
        tiled_mma,
        tCtAcc,
        tCrA[kblock_idx],
        tCrB[kblock_idx],
        tCtAcc,
    )
```

### 3.5 高级特性四：T2R Copy（Tensor Memory → Register，Slides 21–24）

由于 TMEM 到寄存器的加载（T2R）是 **SIMT 线程级指令**（与单线程发射的 TMA/UMMA/S2T 不同），因此必须按线程编号 `tidx` 执行 `get_slice(tidx)` 切片，随后分区 TMEM 与全局输出张量、按目标切片形状分配寄存器缓冲区并调用 `cute.copy`：

```python
# ==============================================================================
# Step 1: 构造 Tiled T2R Copy（tcgen05.Ld32x32bOp）
# ==============================================================================
# Epilogue: Partition for epilogue
op = tcgen05.Ld32x32bOp(tcgen05.Repetition.x128, tcgen05.Pack.NONE)
copy_atom_t2r = cute.make_copy_atom(op, cutlass.Float32)
tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tCtAcc)

# ==============================================================================
# Step 2: 按线程视角切片（因 T2R 属于 SIMT 指令）
# ==============================================================================
thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)

# ==============================================================================
# Step 3: 分区 TMEM 累加器与全局张量 C，并据此构造寄存器缓冲区
# ==============================================================================
# (T2R_M, T2R_N, EPI_M, EPI_N)
tTR_tAcc = thr_copy_t2r.partition_S(tCtAcc)
# (T2R_M, T2R_N, EPI_M, EPI_N, RestM, RestN, RestL)
tTR_gC = thr_copy_t2r.partition_D(tCgC)

# (T2R_M, T2R_N, EPI_M, EPI_N)
tTR_rAcc = cute.make_rmem_tensor(
    tTR_gC[None, None, None, None, 0, 0, 0].shape, cutlass.Float32
)

# ==============================================================================
# Step 4: 执行 T2R 拷贝，将累加器加载到寄存器
# ==============================================================================
# Copy accumulator to register
cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
```

### 3.6 CuTe 编程模型标准 API 序列与命名规范（Slide 25）

纵观上述 TMA、S2T、MMA 与 T2R 流程，CuTe 高度统一的编程模式可归纳为两条核心 API 流水线（参见官方文档 [`0x_gemm_tutorial.md#copy-partitioning`](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/0x_gemm_tutorial.md#copy-partitioning)）：

- **Copy 典型 API 序列**：
  1. `local_tile`（对全局张量执行分块）；
  2. `partition_S`、`partition_D` 或 `tma_partition`；
  3. `cute.copy`。
- **MMA 典型 API 序列**：
  1. `make_fragment_A`；
  2. `make_fragment_B`；
  3. `make_fragment_C`；
  4. `cute.gemm`。

**变量命名规范（Variable Naming Convention）：`tXaY`**

- **`tX`**：表示施加在张量上的分区模式（Partitioning Pattern，如 `tC`、`tA`、`tTR`）；
- **`a`**：表示张量所在的存储空间或语义类别：
  - `r`：寄存器（Register / Rmem）
  - `g`：全局内存（Gmem）
  - `s`：共享内存（Smem）
  - `c`：坐标张量（Coordinate）
  - `p`：谓词张量（Predicate）
  - `t`：张量内存（Tmem）
- **`Y`**：原始逻辑张量名称（如 `A`、`B`、`C`、`Acc`、`SFA`）。

示例：

```python
# Define thread layouts (static)
tC = make_layout((16, 16), stride=(16, 1))
# Partition gC (M, N) by the tile of tC
tCgC = cute.local_partition(gC, tC, tidx, (1, 1))
```

### 3.7 `@cute.struct` 与 `SmemAllocator`（Slide 26）

为在 Python 中实现与 C/C++ `struct` 同等精度的共享内存排布与对齐控制，CuTeDSL 提供了 `@cute.struct` 装饰器与 `utils.SmemAllocator`：

- **`@cute.struct` 装饰器**：
  - 将 Python 类转换为内存映射结构体，精确掌控字段布局、字节对齐（Alignment）与偏移量（Offset）；
  - 支持标量、`cute.struct.MemRange` 数组或嵌套结构体作为成员；
  - 允许自定义数据对齐（如 128 字节对齐以满足 TMA / Swizzle 硬件约束），对性能至关重要。
- **`SmemAllocator`**：
  - 统一管理共享内存上的原始字节、数值类型以及静态布局张量（含 Swizzle 参数）分配。

代码与对应的自然对齐内存布局如下：

```python
@cute.struct
class SharedStorage:
    ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
    acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
    tmem_holding_buf: cutlass.Int32

smem = utils.SmemAllocator()
storage = smem.allocate(SharedStorage)
# (MMA, MMA_M, MMA_K, STAGE)
sA = smem.allocate_tensor(
    element_type=ab_dtype,
    layout=a_smem_layout_staged.outer,
    byte_alignment=128,
    swizzle=a_smem_layout_staged.inner,
)
```

| 相对偏移量（Offset） | `SharedStorage` 字段名 | 自然对齐字节数（Alignment） | 字段说明 |
| :--- | :--- | :---: | :--- |
| `0` | `ab_mbar_ptr` | `8` | TMA ↔ UMMA 阶段 `mbarrier` 数组（每阶段 Empty/Full 各 8B） |
| `+ 8 * 2 * num_ab_stage` | `acc_mbar_ptr` | `8` | UMMA ↔ Epilogue 阶段 `mbarrier` 数组（每阶段 16B） |
| `+ 8 * 2 * num_acc_stage` | `tmem_holding_buf` | `4` | 保存已分配 TMEM 基地址的 32 位共享内存槽位 |

### 3.8 异步流水线与 Warp Specialization（Slide 27）

异步流水线（参考官方 Notebook [`async_pipeline.ipynb`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/async_pipeline.ipynb)）允许生产者（Producer）与消费者（Consumer）在不同 Warp 上高度并发执行，以隐藏访存与计算延迟。Blackwell GEMM 中典型包含两级异步流水线：

1. **`PipelineTmaUmma`**：衔接 **TMA Load（Producer）** 与 **Tensor Core UMMA（Consumer）**；
2. **`PipelineUmmaAsync`**：衔接 **Tensor Core UMMA（Producer）** 与 **Epilogue T2R/Store（Consumer）**。

**流水线与参与者（Producer / Consumer）初始化**：

```python
# Initialize mainloop ab_pipeline, acc_pipeline and their states
ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
ab_pipeline_consumer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread, 1)
ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
    barrier_storage=storage.ab_mbar_ptr.data_ptr(),
    num_stages=self.num_ab_stage,
    producer_group=ab_pipeline_producer_group,
    consumer_group=ab_pipeline_consumer_group,
    tx_count=self.num_tma_load_bytes,
).make_participants()

acc_producer, acc_consumer = pipeline.PipelineUmmaAsync.create(
    barrier_storage=storage.acc_mbar_ptr.data_ptr(),
    num_stages=self.num_acc_stage,
    producer_group=ab_pipeline_producer_group,
    consumer_group=pipeline.CooperativeGroup(
        pipeline.Agent.Thread,
        self.threads_per_cta,
    ),
).make_participants()
```

**流水线一：TMA 与 Tensor Core 之间的并发协作（`PipelineTmaUmma`）**：

```python
# --- Producer 侧（TMA Load）---
if warp_idx == 0:
    # Execute k_tile loop
    for k_tile in range(k_tile_cnt):
        # Wait for AB buffer empty
        ab_empty = ab_producer.acquire_and_advance()

        # TMA Load A/B/SFA/SFB
        cute.copy(...)
        cute.copy(...)
        cute.copy(...)
        cute.copy(...)

# --- Consumer 侧（Tensor Core UMMA）---
# Wait for AB buffer full
ab_full = ab_consumer.wait_and_advance()
# tCtAcc += tCrA * tCrSFA * tCrB * tCrSFB
num_kblocks = cute.size(tCrA, mode=[2])
for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
    kblock_coord = (...)
    # Set SFA/SFB tensor to tiled_mma
    sf_kblock_coord = (None, None, kblock_idx)
    tiled_mma.set(...)
    tiled_mma.set(...)

    cute.gemm(...)
    # Enable accumulate on tCtAcc after first kblock
    tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
# Async arrive AB buffer empty
ab_full.release()
```

**流水线二：Tensor Core 与 Epilogue 之间的并发协作（`PipelineUmmaAsync`）**：

```python
# --- Producer 侧（Mainloop UMMA 写入 TMEM 累加器）---
# Wait for accumulator buffer empty
acc_empty = acc_producer.acquire_and_advance()
# Set ACCUMULATE field to False for the first k_tile iteration
tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
# Execute k_tile loop
for k_tile in range(k_tile_cnt):
    # Wait for AB buffer empty
    ab_empty = ab_producer.acquire_and_advance()
    # TMA Load A/B/SFA/SFB
    cute.copy(...)
    # ...
    # Wait for AB buffer full
    ab_full = ab_consumer.wait_and_advance()

    # tCtAcc += tCrA * tCrSFA * tCrB * tCrSFB
    num_kblocks = cute.size(tCrA, mode=[2])
    for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
        # ...
        cute.gemm(...)
        # Enable accumulate on tCtAcc after first kblock
        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

    # Async arrive AB buffer empty
    ab_full.release()
acc_empty.commit()

# --- Consumer 侧（Epilogue 消费 TMEM 累加器并写回全局内存）---
# Wait for accumulator buffer full
acc_full = acc_consumer.wait_and_advance()

# Copy accumulator to register
cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
acc_vec = epilogue_op(tTR_rAcc.load().to(c_dtype))
tTR_rC.store(acc_vec)
# Store C to global memory
cute.copy(simt_atom, tTR_rC, tTR_gC)

acc_full.release()
```

---

## 4. Dual GEMM 与 Epilogue 融合：`Constexpr` 与 `TensorSSA`（Slides 28–29）

在现代 LLM 的 SwiGLU 前馈层（FFN）中，Dual GEMM 需要共享输入矩阵 $A$（及 `sfa`），分别与两组权重 $B_1$（`sfb1`）和 $B_2$（`sfb2`）相乘得到两个累加器 $\text{Acc}_1$、$\text{Acc}_2$，随后在寄存器内融合执行：

$$C = \text{SiLU}(\text{Acc}_1) \odot \text{Acc}_2 = \left(\text{Acc}_1 \cdot \frac{1}{1 + e^{-\text{Acc}_1}}\right) \odot \text{Acc}_2$$

### 4.1 静态参数 vs 动态参数（Slide 28）

依据 CuTeDSL 的 JIT 参数生成机制（详见 [`dsl_jit_arg_generation.rst`](https://github.com/NVIDIA/cutlass/blob/main/media/docs/pythonDSL/cute_dsl_general/dsl_jit_arg_generation.rst)）：

- **静态参数（Static Arguments）**：在编译期即已知的值，**不会被包含在生成的 JIT 核函数二进制签名中**，可通过类型注解 `cutlass.Constexpr` 显式声明（支持直接传入 Python `lambda` 函数作为 Epilogue 融合算子）；
- **动态参数（Dynamic Arguments）**：仅在运行时才确定的值（默认行为），会作为内核实参传递至设备端。

### 4.2 基于 `TensorSSA` 的向量化 SwiGLU Epilogue 融合（Slide 29）

将两个 TMEM 累加器 `tTR_tAcc1`、`tTR_tAcc2` 通过 T2R 分别拷贝至寄存器张量 `tTR_rAcc1`、`tTR_rAcc2` 后，调用 `.load()` 获得不可变的 `TensorSSA` 向量值，借助 `Constexpr` 传入的 `epilogue_op` 与重载的 `*` 运算符直接生成寄存器内联融合指令，彻底消除中间结果的全局内存读写：

```python
# GPU device kernel
@cute.kernel
def kernel(
    self,
    tiled_mma: cute.TiledMma,
    tma_atom_a: cute.CopyAtom,
    # ...
    epilogue_op: cutlass.Constexpr = lambda x: x
    * (1.0 / (1.0 + cute.math.exp(-x, fastmath=True))),
):
    # (T2R_M, T2R_N, EPI_M, EPI_N)
    tTR_rAcc1 = cute.make_rmem_tensor(
        tTR_gC[None, None, None, None, 0, 0, 0].shape, cutlass.Float32
    )
    # (T2R_M, T2R_N, EPI_M, EPI_N)
    tTR_rAcc2 = cute.make_rmem_tensor(
        tTR_gC[None, None, None, None, 0, 0, 0].shape, cutlass.Float32
    )

    # Copy accumulator from Tmem to Rmem
    cute.copy(tiled_copy_t2r, tTR_tAcc1, tTR_rAcc1)
    cute.copy(tiled_copy_t2r, tTR_tAcc2, tTR_rAcc2)

    # Silu activation on acc1 and multiply with acc2
    acc_vec1 = epilogue_op(tTR_rAcc1.load())
    acc_vec2 = tTR_rAcc2.load()
    acc_vec = acc_vec1 * acc_vec2
```

---

## 5. Grouped GEMM：设备端动态更新 TMA 描述符（Slides 30–33）

在 MoE（Mixture of Experts）等 **Grouped GEMM** 场景下，不同分组的矩阵具有各自独立的维度 $(M_g, N_g, K_g)$ 与全局内存首地址。每个 CTA 在设备端动态确定自己当前要计算的分组后，必须在发起 `cute.copy` 之前**在 GPU 设备端即时修改 TMA TensorMap 描述符**。

CuTeDSL 提供了 `utils.TensorMapManager` 工具类来统一管理 TensorMap 的初始化、修改与内存栅栏同步，完整流程分为四步：

### Step 1：为每个 CTA 获取专属的 GMEM TensorMap 指针（Slide 30）

```python
tensormap_manager = utils.TensorMapManager(
    utils.TensorMapUpdateMode.SMEM,
    128,
)
tensormap_a_gmem_ptr = tensormap_manager.get_tensormap_ptr(
    tensormaps[(bidz, 0, None)].iterator
)
tensormap_b_gmem_ptr = tensormap_manager.get_tensormap_ptr(
    tensormaps[(bidz, 1, None)].iterator
)
tensormap_sfa_gmem_ptr = tensormap_manager.get_tensormap_ptr(
    tensormaps[(bidz, 2, None)].iterator
)
tensormap_sfb_gmem_ptr = tensormap_manager.get_tensormap_ptr(
    tensormaps[(bidz, 3, None)].iterator
)
```

### Step 2：在共享内存中初始化模板 TensorMap 描述符（Slide 31）

由 `warp_idx == 0` 将主机端预置（带有占位 `globalAddress`、`globalDim`、`globalStrides`）的模板 TensorMap 从常量内存拷贝到共享内存缓冲区：

```python
if warp_idx == 0:
    tensormap_manager.init_tensormap_from_atom(
        tma_atom_a, tensormap_a_smem_ptr, 0
    )
    tensormap_manager.init_tensormap_from_atom(
        tma_atom_b, tensormap_b_smem_ptr, 0
    )
    tensormap_manager.init_tensormap_from_atom(
        tma_atom_sfa, tensormap_sfa_smem_ptr, 0
    )
    tensormap_manager.init_tensormap_from_atom(
        tma_atom_sfb, tensormap_sfb_smem_ptr, 0
    )
```

### Step 3：写入真实张量元数据并回写至全局 TensorMap 空间（Slide 32）

用当前分组实际的全局内存地址与矩阵尺寸更新 TensorMap 中的 `globalAddress`、`globalDim` 和 `globalStrides`，并将更新后的 128 字节描述符写回该 CTA 专属的全局 TensorMap 槽位：

```python
tensormap_manager.update_tensormap(
    (
        real_tensor_a,
        real_tensor_b,
        real_tensor_sfa,
        real_tensor_sfb,
    ),
    (tma_atom_a, tma_atom_b, tma_atom_sfa, tma_atom_sfb),
    (
        tensormap_a_gmem_ptr,
        tensormap_b_gmem_ptr,
        tensormap_sfa_gmem_ptr,
        tensormap_sfb_gmem_ptr,
    ),
    0,  # tma warp id
    (
        tensormap_a_smem_ptr,
        tensormap_b_smem_ptr,
        tensormap_sfa_smem_ptr,
        tensormap_sfb_smem_ptr,
    ),
)
```

### Step 4：插入 TensorMap 更新栅栏以确保 GMEM 可见性（Slide 33）

在发起实际 TMA 拷贝前，必须执行 `fence_tensormap_update`，确保通用存储通路对全局 TensorMap 的修改对 TMA 硬件代理（Proxy）全局可见：

```python
# Let warp 0 initialize tensormap
if warp_idx == 0:
    tensormap_manager.fence_tensormap_update(tensormap_a_gmem_ptr)
    tensormap_manager.fence_tensormap_update(tensormap_b_gmem_ptr)
    tensormap_manager.fence_tensormap_update(tensormap_sfa_gmem_ptr)
    tensormap_manager.fence_tensormap_update(tensormap_sfb_gmem_ptr)
```

---

## 6. 内核预编译、缓存与零重复编译调度（Slide 34）

在实际生产与竞赛评测（需要多次调用内核测量纯 GPU 执行时间）中，必须避免每次调用重复触发 JIT 追踪与编译（详见 [`dsl_jit_caching.rst`](https://github.com/NVIDIA/cutlass/blob/main/media/docs/pythonDSL/cute_dsl_general/dsl_jit_caching.rst)）。标准工程范式是利用 `cute.compile` 与全局缓存字典 `_compiled_kernel_cache`：

1. **按分组数/静态规格构造缓存键（Cache Key）**；
2. **首次编译时使用 `nullptr`（地址 `0`）占位指针调用 `cute.compile(...)`**，生成可复用的 CUBIN 可调用对象并存入缓存；
3. **每次推理/测时仅提取真实 PyTorch 张量的 `.data_ptr()` 封装为 CuTe 指针，直接调用缓存好的 `compiled_func(...)`**。

```python
# ==============================================================================
# 左侧：使用 nullptr 占位编译并按 group 数量缓存 CUBIN
# ==============================================================================
# Global cache for compiled kernels (keyed by group size)
_compiled_kernel_cache = {}

# This function is used to compile the kernel once and cache it and then allow users to
# run the kernel multiple times to get more accurate timing results.
def compile_kernel(problem_sizes):
    global _compiled_kernel_cache

    # Convert problem_sizes list to a hashable tuple/string for use as dictionary key
    cache_key = f"{len(problem_sizes)}"

    # Check if we already have a compiled kernel for these problem sizes
    if cache_key in _compiled_kernel_cache:
        return _compiled_kernel_cache[cache_key]

    # Use nullptr (0) to compile
    cute_ptr_of_tensor_of_problem_sizes = make_ptr(
        cutlass.Int32, 0, cute.AddressSpace.gmem, assumed_align=16,
    )
    # Create fake tensors and pointers to compile the kernel
    compiled_func = cute.compile(
        my_kernel,
        cute_ptr_of_tensor_of_problem_sizes,
        cute_ptr_of_tensor_of_abc_ptrs,
        cute_ptr_of_tensor_of_sfasfb_ptrs,
        cute_ptr_of_tensor_of_tensormap,
        total_num_clusters,
        problem_sizes,
        num_groups,
    )
    # Store compiled kernel in cache with problem_sizes as key
    _compiled_kernel_cache[cache_key] = compiled_func
    return compiled_func


# ==============================================================================
# 右侧：运行时命中缓存并传入真实数据指针执行内核
# ==============================================================================
def custom_kernel(data: input_t) -> output_t:
    abc_tensors, _, sfasfb_reordered_tensors, problem_sizes = data

    compiled_func = compile_kernel(problem_sizes)

    # Extract raw data pointers from all input tensors for each group
    # These will be passed to the GPU kernel to access the actual tensor data
    abc_ptrs = []
    sfasfb_ptrs = []
    for i, ((a, b, c), (sfa_reordered, sfb_reordered), (m, n, k, l)) in enumerate(
        zip(abc_tensors, sfasfb_reordered_tensors, problem_sizes)
    ):
        # Store pointers to A, B, and C matrices for this group
        abc_ptrs.append((a.data_ptr(), b.data_ptr(), c.data_ptr()))
        # Store pointers to scale factor tensors for this group
        sfasfb_ptrs.append((sfa_reordered.data_ptr(), sfb_reordered.data_ptr()))

    # ... codes to prepare arguments of the kernel

    # Create CuTe pointers to the metadata tensors that will be passed to the kernel
    # Pass the real data when running the kernel
    cute_ptr_of_tensor_of_abc_ptrs = make_ptr(
        cutlass.Int64,
        tensor_of_abc_ptrs.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=16,
    )
    # ... codes to prepare arguments of the kernel

    # Launch the JIT-compiled GPU kernel with all prepared data
    # The kernel will perform block-scaled group GEMM: C = A * SFA * B * SFB for all groups
    compiled_func(
        cute_ptr_of_tensor_of_problem_sizes,  # Pointer to problem sizes array
        cute_ptr_of_tensor_of_abc_ptrs,       # Pointer to ABC tensor pointers array
        cute_ptr_of_tensor_of_sfasfb_ptrs,    # Pointer to scale factor pointers array
        cute_ptr_of_tensor_of_tensormap,      # Pointer to tensormap buffer
        total_num_clusters,                   # Total number of CTAs to launch
        problem_sizes,                        # Problem sizes list (for host-side processing)
        num_groups,                           # Number of groups in this batch
    )
```

---

## 7. 调试、性能分析与内联 PTX 逃生舱（Slides 35–37）

### 7.1 三种打印工具对比：`print` / `cute.printf` / `cute.print_tensor`（Slide 35）

CuTeDSL 提供了编译期与运行期分层调试手段（参考 [`print.ipynb`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/print.ipynb)）：

- **Python 原生 `print`**：仅在**编译追踪期（Compile-time）**执行，只能显示静态已知的张量类型、对齐属性与静态维度（动态维度显示为 `?` 或 `?{div=32}`）；
- **`cute.printf`**：生成设备端 `printf` 调用，在**运行时（Runtime）**同时打印静态与动态数值（含真实物理地址与运行时维度）；
- **`cute.print_tensor`**：在设备端完整转储张量元素内容（支持 `verbose=True` 逐索引输出），目前支持 `Float16`、`Float32`、`Float64` 数据类型。

调试代码片段：

```python
# (bM, bN, RestM, RestN, RestL)
gC_mnl = cute.local_tile(
    mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
)
print(f"mC_mnl: {mC_mnl}")
print(f"gC_mnl: {gC_mnl}")
if tidx == 0:
    cute.printf("mC_mnl: {}", mC_mnl)
    cute.printf("gC_mnl: {}", gC_mnl)
    cute.print_tensor(mC_mnl)
    cute.print_tensor(gC_mnl[None, 0, 0, 0, 0])
    cute.print_tensor(gC_mnl[None, 0, 0, 0, 0], verbose=True)
```

对应的实际终端输出（前两行为编译期 `print`，后续为运行期 `cute.printf` 与 `cute.print_tensor`）：

```text
mC_mnl: tensor<ptr<f16, gmem, align<16>> o (?{div=32},?,?):(?,1,?)>
gC_mnl: tensor<ptr<f16, gmem, align<16>> o (128,128,?,?,?):(?,1,?{div=128},128,?)>
mC_mnl: raw_ptr(0x0000738313008000: f16, gmem, align<16>) o (128,128,1):(128,1,16384)
gC_mnl: raw_ptr(0x0000738313008000: f16, gmem, align<16>) o (128,128,1,1,1):(128,1,16384,128,16384)
tensor(raw_ptr(0x0000738313008000: f16, gmem, align<16>) o (128,128,1):(128,1,16384), data=
  [[[-0.017166, -0.003027,  0.513672, ..., -1.078125,  0.255615,  0.859375, ],
    [ 0.047668, -0.700684,  0.719238, ..., -1.219727,  0.462402,  1.126953, ],
    [-1.769531,  0.977051,  0.722656, ..., -1.695312,  0.187012, -0.850586, ],
    ...
    [ 0.396484,  0.466309, -0.545898, ..., -1.271484,  0.546875, -0.288818, ],
    [-0.044281, -1.361328, -0.631836, ..., -0.820801,  1.089844,  0.040985, ],
    [-0.324707, -1.977539,  1.054688, ...,  0.364746,  0.242188, -1.424805, ]]])
tensor(raw_ptr(0x0000738313008000: f16, gmem, align<16>) o (128):(128), data=
  [-0.017166, ],
  [ 0.047668, ],
  [-1.769531, ],
  ...
  [ 0.396484, ],
  [-0.044281, ],
  [-0.324707, ])
tensor(raw_ptr(0x0000738313008000: f16, gmem, align<16>) o (128):(128), data= (
    (0)=-0.017166
    (1)= 0.047668
    (2)=-1.769531
    (3)= 0.019379
    (4)=-0.750488
    (5)=-0.035400
    (6)=-1.210938
    (7)= 1.065430
    (8)=-0.353271
    (9)= 0.181519
   (10)= 0.140259
   (11)=-0.308838
   (12)=-1.227539
   (13)= 0.475342
   (14)= 0.270996
   (15)=-0.618652
   (16)=-0.033936
   (17)=-0.113770
   (18)=-0.421387
   (19)=-0.118774
   (20)= 2.476562
```

### 7.2 编译器中间产物导出与 Nsight Compute 源码-SASS 关联（Slide 36）

调试与深度调优阶段（详见 [`debugging.rst`](https://github.com/NVIDIA/cutlass/blob/main/media/docs/pythonDSL/cute_dsl_general/debugging.rst)），可通过环境变量落盘编译管线各阶段产物：

```bash
export CUTE_DSL_KEEP_IR=1     # 保留生成的 CuTe MLIR IR
export CUTE_DSL_KEEP_PTX=1    # 将生成的 PTX 保留在 *.ptx 文件中
export CUTE_DSL_KEEP_CUBIN=1  # 将生成的 CUBIN 保留在 *.cubin 文件中
```

同时，在编译选项中启用 `cute.GenerateLineInfo(True)`，即可在 **NVIDIA Nsight Compute** 中实现 **Python 源码行 ↔ Blackwell SASS 汇编指令** 的逐行精确映射：

```python
# Compile gemm kernel with lineinfo enabled
compiled_gemm = cute.compile[cute.GenerateLineInfo(True)](
    gemm,
    a_ptr,
    b_ptr,
    sfa_ptr,
    sfb_ptr,
    c_ptr,
    (m, n, k, l),
    current_stream,
)
```

> **Nsight Compute 实测剖析（Slide 36，NVIDIA B200 1.80 GHz）**：在 `Sm100BlockScaledDenseGemmKernel`（耗时 `22.72 us`，`40,819 cycles`）的 Source & SASS 对比视图中，Python 中第 595–623 行的 `cute.copy(...)`（TMA / S2T）与 `ab_consumer.wait_and_advance()` 精确对应到底层 Blackwell SASS 指令：`SYNCS.ARRIVE.TRANS64`、`UTMALDG.3D` / `UTMALDG.4D`（TMA 加载）、`SYNCS.PHASECHK.TRANS64.TRYWAIT`（`mbarrier` 轮询等待）以及 `UTCCP.T.S.4x32dp128bit tmem[UR31+0x80], gdesc[UR74]`（S2T 拷贝至 TMEM）。

### 7.3 在 Python 中嵌入内联 PTX（Inline PTX，Slide 37）

当某个最新或特种硬件指令尚未在 `nvidia-cutlass-dsl` Wheel 中提供高层封装时，开发者可以直接调用 MLIR LLVM 方言的 `llvm.inline_asm` 嵌入原生 PTX 指令以解除阻塞。以下示例取自官方 [`ampere/hstu_attention.py#L674`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/ampere/hstu_attention.py#L674)，利用硬件快速双曲正切近似指令 `tanh.approx.f32` 实现高性能 SiLU 激活（基于恒等式 $\text{SiLU}(x) = \frac{x}{2}(1 + \tanh(x/2)) = \frac{x}{2}\tanh(\frac{x}{2}) + \frac{x}{2}$）：

```python
# //////////////////////////////////////////////////////////////////////////////
# silu activation
# //////////////////////////////////////////////////////////////////////////////
if self._enable_fast_sigmoid:
    t1 = acc_S.load()
    t2 = t1 * 0.5
    acc_S.store(t2)
    for i in cutlass.range_constexpr(cute.size(acc_S.shape[0])):
        for j in cutlass.range_constexpr(cute.size(acc_S.shape[1])):
            for k in cutlass.range_constexpr(cute.size(acc_S.shape[2])):
                ret = llvm.inline_asm(
                    cutlass.Float32.mlir_type,
                    [acc_S[i, j, k].ir_value()],
                    "tanh.approx.f32 $0, $1;",
                    "=f,f",
                    has_side_effects=False,
                    is_align_stack=False,
                    asm_dialect=llvm.AsmDialect.AD_ATT,
                )
                acc_S[i, j, k] = ret
    t3 = acc_S.load()
    t4 = t2 * t3 + t2
    acc_S.store(t4)
```

---

## 8. 官方学习资源汇总（Slide 38）

- **CuTe at GPU Mode 讲座录像**：[YouTube — Cris Cecka 讲解 CuTe](https://www.youtube.com/watch?v=vzUhbDO_0qk)
- **CuTeDSL 官方文档**：[`NVIDIA/cutlass/media/docs/pythonDSL`](https://github.com/NVIDIA/cutlass/tree/main/media/docs/pythonDSL)
- **CuTeDSL 官方示例代码库（含 Ampere/Hopper/Blackwell 教程与 Notebook）**：[`NVIDIA/cutlass/examples/python/CuTeDSL`](https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL)
- **讲稿引用的核心专题文档与 Notebook**：
  - `Tensor` 与 `TensorSSA`：[`tensor.ipynb`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/tensor.ipynb) · [`tensorssa.ipynb`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/tensorssa.ipynb)
  - 控制流与流水线：[`dsl_control_flow.rst`](https://github.com/NVIDIA/cutlass/blob/main/media/docs/pythonDSL/cute_dsl_general/dsl_control_flow.rst) · [`async_pipeline.ipynb`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/async_pipeline.ipynb) · [`fp16_gemm_0.py`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/blackwell/tutorial_gemm/fp16_gemm_0.py)
  - 静态/动态参数与编译缓存：[`dsl_jit_arg_generation.rst`](https://github.com/NVIDIA/cutlass/blob/main/media/docs/pythonDSL/cute_dsl_general/dsl_jit_arg_generation.rst) · [`dsl_jit_caching.rst`](https://github.com/NVIDIA/cutlass/blob/main/media/docs/pythonDSL/cute_dsl_general/dsl_jit_caching.rst)
  - 调试与打印：[`print.ipynb`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/print.ipynb) · [`debugging.rst`](https://github.com/NVIDIA/cutlass/blob/main/media/docs/pythonDSL/cute_dsl_general/debugging.rst)
