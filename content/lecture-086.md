本讲由 NVIDIA 工程师 **Vicki Wang** 于 2025 年 12 月 6 日主讲（对应上游讲稿 [`upstream/lecture_086/cute_dsl_introduce.pdf`](https://github.com/gpu-mode/lectures/blob/main/lecture_086/cute_dsl_introduce.pdf)），系统介绍 CUTLASS 4.x 中的 Python 原生低级张量编程前端 **CuTeDSL**（`nvidia-cutlass-dsl` / `cutlass.cute`）。内容依次覆盖 CUTLASS 架构定位、NVFP4 块缩放 GEMV 核心编程原语、Blackwell（`SM100` / `tcgen05`）块缩放 GEMM 的 TMA/S2T/MMA/T2R 硬件特性与异步流水线、Dual GEMM SwiGLU Epilogue 融合、Grouped GEMM 设备端动态 TMA 描述符更新，以及预编译缓存、调试分析与内联 PTX 扩展。

---

## 一、引言与 CUTLASS Python 生态定位（Slides 01–04）

### Slide 01 · 封面：CuTe DSL 简介

![Slide 01：CuTe DSL 简介](/assets/slides/lecture-086/slide-01.jpg)

- **标题**：CuTe DSL 简介（CuTe DSL Introduce）
- **主讲人与日期**：Vicki Wang，2025-12-06（NVIDIA）

---

### Slide 02 · 为什么选择 CUTLASS：以底层抽象实现硬件光速性能

![Slide 02：为什么选择 CUTLASS](/assets/slides/lecture-086/slide-02.jpg)

**副标题**：以底层创新能力实现硬件光速性能（Enabling innovation for SOL performance）

- **基于编译器的高层内核生成器非常流行**（High-level generators leveraging compilers are popular）：
  - 隐藏并自动化了大量底层实现细节（Hide and automate a lot of details）。
  - 在常见算子场景下可以获得优异性能，但是……（Get excellent performance on common use cases, but…）
  - **算法创新需要更底层的抽象**（Algorithmic innovations require lower-level *abstractions*）。
  - **前沿硬件特性需要细粒度控制**（Advanced features like [PDL](https://docs.nvidia.com/cuda/cuda-c-programming-guide/#programmatic-dependent-launch-and-synchronization) require fine grain control；PDL 即 Programmatic Dependent Launch，可编程依赖启动与同步）。
- **选择 CUTLASS 的核心优势**（With CUTLASS）：
  - **发布首日即具备完整控制权**（Available on day 0 with full control!）。
  - **富有表达力的抽象**，在各类计算场景下均可释放极致性能（Expressive abstractions for performance in all cases）。
  - **模块化且可扩展的架构设计**，在多代 GPU 架构演进中保持稳健（Modular and extensible design robust throughout GPU generations）。

**右侧插图解析（三类 GPU 编程抽象类比）**：

插图将三种不同抽象层次的 GPU 编程工具形象地类比为三种通往目标性能高度的垂直通道：

- **TRITON（左侧，电梯）**：全自动封闭轿厢，省心易用、常见路径直达高层，但无法走出既定轨道进行细粒度干预。
- **CUTLASS（中间，自动扶梯）**：兼具自动化推进力与人工自主控制权——既可以借力默认抽象快速前进，也可以在需要时亲自加速攀登、精细掌控每一步。
- **PTX（右侧，陡峭的螺旋楼梯，顶栏挂有警示牌）**：直接操作虚拟汇编指令，具备极限自由度，但开发门槛与维护成本极高，几乎没有退路。

---

### Slide 03 · Python 中的 CUTLASS 软件栈与 CuTeDSL 定位

![Slide 03：CUTLASS 软件栈与 CuTeDSL 定位](/assets/slides/lecture-086/slide-03.jpg)

**右侧要点**：

- **CUTLASS**：面向全范围、全规模场景的一套兼具开发效率与极致性能的实用抽象（A set of useful abstractions for productivity and performance at all scopes and scales）。
  - 开源仓库：[https://github.com/NVIDIA/cutlass](https://github.com/NVIDIA/cutlass)
  - 依据实际需求提供多层级接入入口（Multiple entry points depending on your needs）。
- **CuTe DSL**：
  - 首个发布版本开放了**成熟的底层张量编程模型**，让开发者以完全控制权直接访问 Tensor Core（This first release makes available a *mature* low-level tensor programming model, giving access to tensor cores with full control.）。
  - 赋能 AI 研究人员与系统工程师进行快速原型设计与迭代（Empower AI researchers and engineers to facilitate rapid prototyping）。
  - 发布于 [GTC'25](https://www.nvidia.com/en-us/on-demand/session/gtc25-s74639/)。

**左侧架构分层图解析（自顶向下从“更多预调优配方”过渡到“更强硬件控制力”）**：

图中绿色双向箭头标示了架构光谱：**向上**代表更多预调优配方（More pre-tuned recipes），**向下**代表更精细的控制权（More Control）；最底部两层被红色圆角框标出为 **CuTeDSL** 首批开放范围：

1. **Device Layer（设备层，蓝色）**：`Gemm Universal`、`Conv` 等完整设备级算子接口。
2. **CUTLASS Kernel Layer（内核层，浅绿）**：包含 `SM90 GEMM TMA Warp Specialized Ping-pong`、`SM90 GEMM TMA Warp Specialized Cooperative`、`SM100 GEMM TMA Warp Specialized`、`SM100 GEMM TMA A from TMEM` 等整核模板。
3. **Collective Layer（协作层，深绿）**：包含 `Collective MMA SM90 TMA SS`、`Collective MMA SM100 TMA`、`Collective MMA SM100 ATMEM`、`Collective Epilogue TMA` 等主循环与尾声协作组件。
4. **CuTe 层（金色，CuTeDSL 开放层）**：`Tiled Copy & Tiled MMA`（分块拷贝与分块矩阵乘加抽象）。
5. **CuTe Atoms 层（灰色，CuTeDSL 开放层）**：直接映射底层硬件指令的原子操作，包括 `TMEM load`、`TMEM store`、`TMA`、`MMA SM90`、`MMA SM100` 等。

---

### Slide 04 · 快速上手：安装与最小 Hello World 内核

![Slide 04：快速上手与 Hello World](/assets/slides/lecture-086/slide-04.jpg)

**副标题**：如何开始使用？（How will you get started?）

本页通过两个绿色向右箭头展示了从安装到在 GPU 上运行的极简三步流程：

1. **安装 Python 包**：

```bash
pip install nvidia-cutlass-dsl
```

2. **编写 `hello_world.py`**：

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
        grid=(1, 1, 1), block=(32, 1, 1))

host()
```

（注：原图代码第 12 行末尾多写了一个右括号 `block=(32, 1, 1)))`，实际编写时应保持括号匹配。）

3. **运行脚本**：

```bash
python3 hello_world.py
```

---

## 二、用 Python 编写 GEMV：CuTeDSL 核心编程模型（Slides 05–10）

### Slide 05 · 主机端入口 `@cute.jit` 与张量布局构造

![Slide 05：GEMV 主机端 @cute.jit 入口](/assets/slides/lecture-086/slide-05.jpg)

**副标题**：`@cute.jit` / `@cute.kernel`

**右上要点**：

- **`cute.jit` 是主机端入口点**（`cute.jit` is the entry point from host side）：
  - 为 GPU 核函数准备张量视图、布局与网格参数（Prepare parameters for the kernel）。
  - 也可被其他 DSL 函数直接调用（Called by other DSL function）。

**左侧主机端代码**：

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

    # Create the A Tensor with (M, K, L) : (K, 1, L) layout.
    a_tensor = cute.make_tensor(
        a_ptr, cute.make_layout((m, cute.assume(k, 32), l), stride=(cute.assume(k, 32), 1, cute.assume(m * k, 32)),)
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

（注：代码注释中 `(M, K, L) : (K, 1, L)` 为原页笔误，实际代码中第 3 维步长是 `m * k`，即布局为 $(M, K, L) : (K, 1, M \cdot K)$；`cute.assume(k, 32)` 向编译器提供 $k$ 为 32 整数倍的静态对齐信息。）

**右下示意图与底部说明**：

- 示意图展示了批处理 GEMV（$N = 1$）的几何结构：左侧为多批次（$L_0, L_1$）的 $M \times K$ 绿色矩阵 $A$，上方为宽度 $N=1$ 的黄色向量 $B$，右侧为对应的蓝色输出向量 $C$。
- **底部文字（原生实现策略）**：原生实现直接将数据从全局内存缓冲区加载至寄存器，执行融合乘加（FMA），再将结果写回全局内存（Native Implementation: Load data from global buffer to register, do FMA and store results to global memory）。

---

### Slide 06 · 设备端核函数 `@cute.kernel` 与调用兼容性规则

![Slide 06：@cute.kernel 与调用兼容性表](/assets/slides/lecture-086/slide-06.jpg)

**副标题**：`@cute.jit` / `@cute.kernel`

**右上要点**：

- **`cute.kernel` 即 GPU 设备端核函数**（`cute.kernel` is the GPU kernel）。
  - 语义等价于 CUDA C++ 中的 `__global__ void kernel(...)`（Equal to `__global__ void kernel(...)`）。

**左侧核函数骨架代码**：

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

**右下表格：调用方与被调方兼容性（Caller-Callee Compatibility）**

| 调用方（Caller） | 被调方（Callee） | 是否允许（Allowed） | 编译与运行时行为（Compilation/Runtime） |
| :--- | :--- | :---: | :--- |
| Python function | `@jit` | 允许 | 经由 DSL 运行时编译并执行（DSL runtime） |
| Python function | `@kernel` | 禁止 | 不适用，直接报错（N/A, error raised） |
| `@jit` | `@jit` | 允许 | 编译期调用并内联（Compile-time call, inlined） |
| `@jit` | Python function | 允许 | 编译期调用、内联，仅用于追踪（Compile-time call, inlined, tracing-only） |
| `@jit` | `@kernel` | 允许 | 通过 GPU 驱动或运行时动态启动（Dynamic call via GPU driver or runtime） |
| `@kernel` | `@jit` | 允许 | 编译期调用并内联（Compile-time call, inlined） |
| `@kernel` | Python function | 允许 | 编译期调用、内联，仅用于追踪（Compile-time call, inlined, tracing-only） |
| `@kernel` | `@kernel` | 禁止 | 不适用，直接报错（N/A, error raised） |

---

### Slide 07 · CuTe 基础布局切分与多维索引

![Slide 07：CuTe 基础布局与切分视角](/assets/slides/lecture-086/slide-07.jpg)

**副标题**：CuTe 基础布局（CuTe Basic Layout）

**右上要点**：

- 在执行 `cute.copy` 和 `cute.gemm` 之前，先对缓冲区执行分区切分（Do partition to split buffer before doing `cute.copy` and `cute.gemm`）。
- 使用 `slice` 或 `[]` 下标运算符，分别为每个线程块（Block）、线程束（Warp）或单个线程（Thread）索引对应的子缓冲区（Using slice or `[]` to index the buffer for each block, warp, or threads）。

**左上切分代码**：

```python
# Partition matrix A into local tiles (shape: [block_M, block_K, rest_M, rest_K, rest_L])
gA_mkl = cute.local_tile(
    mA_mkl, cute.slice_(mma_tiler_mnk, (None, 0, None)), (None, None, None)
)
# Each block handles a tile of matrix A
# Each thread handles one row inside the tile
tAgA = gA_mkl[tidx, None, bidx, None, bidz]
```

**下方双视角示意图解析**：

- **左图——按批次划分的 Block 分区与切片视角**（Block view of partition and slice per Batch）：矩阵 $A$ 被切分为形状为 `(block_M, block_K)` 的网格块，沿行和列方向分别延伸 `rest_M` 和 `rest_K` 个块；左上角亮绿色块对应当前线程块 `bidx` 处理的 $A$ 子块，配合顶部宽度为 `block_N` 的黄色向量块 $B$，共同计算右侧深蓝色的输出子段。
- **右图——单 Block 内的 Thread 分区与切片视角**（Thread view of partition and slice per Block）：在当前线程块负责的 `(block_M, block_K)` 绿块内部，按行进一步切分给各个线程 `tidx=0, 1, 2, ...`，每个线程独占一整行 $K$ 维数据并对应写出右侧输出向量的单个标量槽位；向量 $B$ 的对应切片则被该 Block 内所有线程（`tidx=0,1,2...`）共享读取。

---

### Slide 08 · `Tensor` 与 `TensorSSA` 寄存器向量建模

![Slide 08：Tensor 与 TensorSSA 寄存器向量建模](/assets/slides/lecture-086/slide-08.jpg)

**副标题**：`Tensor` 与 `TensorSSA`（Tensor and Tensor SSA）

**右上要点**：

- **[`Tensor`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/tensor.ipynb)**：由一个迭代器（Iterator）与一个布局（Layout）复合而成（Tensor is the composition of an iterator and a layout）。
- **[`TensorSSA`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/tensorssa.ipynb)**：面向 CuTe `Tensor` 的线程本地数据模型，具备**值语义**（value semantics）且**不可变**（immutable）：
  - 基于向量寄存器建模，支持嵌套 CuTe 形状（Vector based with nested CuTe shape support）。
  - 支持将张量元素按向量加载（`.load()`），以及将向量数据写回张量（`.store()`）（Load tensor elements as vector / store vector data into tensor）。
  - 通过运算符重载支持向量化运算（Operator overloading for vectorized operations）。

**左侧核心计算代码**（绿色高亮框标出寄存器张量创建、NVFP4 向量加载、FP32 类型转换与存回 Rmem 的关键段落）：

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

    # Iterate over SF vector tiles and compute the scale&matmul accumulation
    for i in cutlass.range_constexpr(mma_tiler_mnk[2]):
        res += tArA[i] * tBrB[i]
```

**底部脚注与右下配图**：

- **脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。
- **右下配图**：复用 Slide 07 的 Block 切分视角与 Thread 切分视角示意图，直观对应循环体中 `tAgA` / `tBgB` 按 `k_tile` 切片的数据区域。

---

### Slide 09 · Python 到 Python 代码生成：控制流 AST 重写与 SCF IR

![Slide 09：Python 控制流 AST 重写与 SCF IR](/assets/slides/lecture-086/slide-09.jpg)

**副标题**：Python 到 Python 代码生成：`for`/`if`/`while`（Python to Python code generation: for/if/while）

**右上要点**：

- **[控制流（Control flow）](https://github.com/NVIDIA/cutlass/blob/main/media/docs/pythonDSL/cute_dsl_general/dsl_control_flow.rst)**：
  - CuTe DSL 遍历 Python 的抽象语法树（AST），将遇到的每个控制流结构转换为结构化中间表示（IR）。这使得开发者可以直接书写标准的 Python 循环和分支，由编译器自动判定：若属于原生 Python 静态控制流则在编译期直接求值展开，若属于动态控制流则生成对应的结构化 IR（CuTe DSL navigates through Python's AST and transforms each control-flow construct it encounters into a structured intermediate representation (IR). This allows users to write standard Python loops and branches, while the compiler determines whether to evaluate it at compile time if it's a native Python control flow, or to generate intermediate representation (IR) if the control flow is dynamic.）。
  - **`cutlass.range`**（原页拼作 `cutlass.rang`）：支持高级循环展开与软件流水线控制（supports advanced unrolling and pipelining control）。
  - **[软件流水线示例（Software Pipeline example）](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/blackwell/tutorial_gemm/fp16_gemm_0.py)**。

**左侧代码高亮说明**：

左侧展示了与 Slide 08 相同的 GEMV 循环代码，但绿色高亮框精准移至两处控制流语句，形成鲜明对照：
1. 外层动态循环 `for k_tile in range(k_tile_cnt):` —— 由 AST 重写为 MLIR SCF 动态循环；
2. 内层静态循环 `for i in cutlass.range_constexpr(mma_tiler_mnk[2]):` —— 在 Python 编译期完全展开，不生成动态循环节点。

**右下表格：控制流处理规则（Control Flow Process）**

| 控制流写法（Control Flow） | AST 重写（AST Rewrite） | Python 编译期求值（Python Evaluation） | 生成 SCF 节点（Scf Node Generation） |
| :--- | :---: | :---: | :---: |
| `if cutlass.const_expr()` | 否 | 是 | 否 |
| `if pred` | 是 | 否 | 是 |
| `while cutlass.const_expr()` | 否 | 是 | 否 |
| `while pred` | 是 | 否 | 是 |
| `for i in cutlass.range_constexpr()` | 否 | 是 | 否 |
| `for i in range()` | 是 | 否 | 是 |
| `for i in cutlass.range()` | 是 | 否 | 是 |

---

### Slide 10 · 软件流水线：`cutlass.range` 自动展开与手动实现对照

![Slide 10：软件流水线自动展开对照](/assets/slides/lecture-086/slide-10.jpg)

**副标题**：软件流水线（Software Pipeline）

本页通过左右分栏对比，直观展示在 `cutlass.range` 中指定 `prefetch_stages=self.num_ab_stage - 2` 时，编译器如何自动把简洁的单层循环重写为包含**预取序言**（Prefetch Prologue）与**非阻塞探测**（`try_acquire` / `try_wait`）的完整软件流水线。

**左栏：使用 `prefetch_stages` 的简洁写法（绿色高亮 `cutlass.range` 声明行）**：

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

**右栏：等价的显式手动软件流水线（绿色高亮两个关键区域：序言预取循环与主循环条件发射判断）**：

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

## 三、用 Python 编写 Blackwell（SM100）Block-Scaled GEMM（Slides 11–27）

### Slide 11 · 使用高级 GPU 特性：Blackwell Tensor Core 五阶段数据通路

![Slide 11：Blackwell 块缩放 GEMM 五阶段数据通路](/assets/slides/lecture-086/slide-11.jpg)

**副标题**：使用高级 GPU 特性——Tensor Core（Use advance GPU feature: Tensor core）

**左侧五阶段流程**：

1. **TMA Load（GMEM → SMEM）**：使用 TMA 加载指令将 `A`、`B`、`scaleA`、`scaleB` 张量从全局内存加载到共享内存（Using TMA Load to load A, B, scaleA, scaleB tensors from global memory to shared memory）。
2. **S2T Load（SMEM → TMEM）**：使用 S2T 加载指令将 `scaleA`、`scaleB` 张量从共享内存加载到张量内存（Using S2T Load to load scaleA, scaleB tensors from shared memory to tensor memory）。
3. **Tensor Core 矩阵计算**：使用 Tensor Core 指令完成块缩放矩阵乘加运算（Using tensor core instruction to do math computation）。
4. **T2R Load（TMEM → Register）**：使用 T2R 加载指令将累加结果从张量内存加载至寄存器（Using T2R Load to load accumulation result from tensor memory to register）。
5. **写回全局内存（Register → GMEM）**：将最终结果从寄存器存储至全局内存中的 `C` 张量（Store results from register to global C tensor）。

**右侧矩阵分块示意图解析**：

示意图描绘了块缩放矩阵乘法 $C = (A \cdot \text{sfa}) \times (B \cdot \text{sfb})$ 的分块对应关系：

- 左侧绿色矩阵 `A` 沿 `M`、`K` 维按 `(block_M, block_K)` 分块，其左侧紧邻对应的缩放因子张量 `sfa`（当前计算的行带高亮为亮绿色）。
- 上方黄色矩阵 `B` 沿 `K`、`N` 维按 `(block_K, block_N)` 分块，其上方紧邻对应的缩放因子张量 `sfb`（当前计算的列带高亮为亮黄色）。
- 右下蓝色矩阵 `C` 的左上深蓝色块即当前 CTA 沿 `K` 维累加得到的 `(block_M, block_N)` 输出块。

---

### Slide 12 · TMA 加载（一）：主机端构造 TMA Atom 与坐标张量

![Slide 12：TMA 加载步骤 1——主机端配置](/assets/slides/lecture-086/slide-12.jpg)

**副标题**：使用高级 GPU 特性——TMA 加载（Use advance GPU feature: TMA load）

本页及随后两页（Slides 12–14）以同一份 TMA 完整代码为背景，通过逐段移动绿色高亮框与右侧标注，分三步拆解 TMA 加载流程。

**本页高亮步骤（中部标注）**：

- **Host 端代码**：在 `@cute.jit` 中配置 TMA Atom 与 TMA 坐标张量（Host codes to setup TMA atom and TMA coord tensor (in `@cute.jit`)）。

**本页绿色高亮代码段（Host 端，虚线之上）**：

```python
# Setup TMA for A
tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
    cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE),
    a_tensor,        # a_tensor.layout: (M, K, L): (K, 1, M * K)
    a_smem_layout,   # a_smem_layout: S<3,4,3> o 0 o ((128,64),1,4):((256,1),0,64)
    mma_tiler_mnk,   # (128, 128, 256)
    tiled_mma,       # mma_op: MmaMXF4NVF4Op(sf_dtype, (128, 128, 64),
                     #         CtaGroup.ONE, OperandSource.SMEM)
)
```

**页面其余信息**：

- 虚线下方预览了设备端的分区与 `k_tile` 循环代码（将在 Slide 13 与 Slide 14 逐段高亮展开）。
- **右侧配图**：与 Slide 11 相同的 `A`/`sfa`、`B`/`sfb`、`C` 块缩放 GEMM 分块图。
- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 13 · TMA 加载（二）：设备端对 GMEM 与 SMEM 缓冲区执行分区

![Slide 13：TMA 加载步骤 2——设备端缓冲区分区](/assets/slides/lecture-086/slide-13.jpg)

**副标题**：使用高级 GPU 特性——TMA 加载（Use advance GPU feature: TMA load）

**本页高亮步骤（中部新增标注）**：

- 上方保留步骤 1 标注：Host 端代码在 `@cute.jit` 中配置 TMA Atom 与 TMA 坐标张量。
- **新增核心标注（本页焦点）**：GPU 端代码——对全局内存（Gmem）与共享内存（Smem）缓冲区执行分区，为 TMA 加载指令准备输入张量（GPU codes: Partition Gmem and Smem buffer to prepare inputs for TMA load instruction）。

**本页绿色高亮代码段（Device 端缓冲区准备）**：

```python
# Partition global tensor via mma_tiler shape(128, 128, 256)
# (bM, bK, RestM, RestK, RestL)
gA_mkl = cute.local_tile(
    mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
)
# Partition global tensor via MMA op shape(128, 128, 64)
# (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
tCgA = thr_mma.partition_A(gA_mkl)
# Partition global/shared tensor to fit TMA load
# ((atom_v, rest_v), STAGE)
# ((atom_v, rest_v), RestM, RestK, RestL)
tAsA, tAgA = cpasync.tma_partition(
    tma_atom_a,
    0,                            # Used for CGA config
    cute.make_layout(1),          # Used for CGA config
    cute.group_modes(sA, 0, 3),   # sA.shape: ((128,64),1,4,1)
                                  #           (MMA, MMA_M, MMA_K, STAGE)
    cute.group_modes(tCgA, 0, 3), # tCgA.shape: ((128,64),1,4,1,1,1)
                                  #             (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
)
```

**关键维度变换说明**：先由 `local_tile` 按 CTA 瓦片 `(128, 128, 256)` 切分全局矩阵 $A$，再由 `thr_mma.partition_A` 按单条 MMA 指令形状 `(128, 128, 64)` 细分，最后用 `cute.group_modes(..., 0, 3)` 将前三维 `(MMA, MMA_M, MMA_K)` 合并后传入 `cpasync.tma_partition`，生成适配 TMA 硬件加载的一对视图 `tAsA`（SMEM 目标）与 `tAgA`（GMEM 源）。

- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 14 · TMA 加载（三）：在 `k_tile` 主循环中发射异步 TMA 拷贝

![Slide 14：TMA 加载步骤 3——循环调用 TMA 指令](/assets/slides/lecture-086/slide-14.jpg)

**副标题**：使用高级 GPU 特性——TMA 加载（Use advance GPU feature: TMA load）

**本页高亮步骤（中部新增第三段标注）**：

- 保留前两步标注：Host 端配置 TMA Atom 与坐标张量；GPU 端对 Gmem 与 Smem 执行分区。
- **新增核心标注（本页焦点）**：GPU 端代码——针对每个 `k_tile` 迭代调用 TMA 加载指令（GPU codes: Call TMA load instruction For each `k_tile`）。

**本页绿色高亮代码段（Device 端主循环发射）**：

```python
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

每次迭代按 `k_tile` 切片全局坐标张量 `tAgA`，按环形缓冲区槽位 `ab_empty.index` 切片共享内存目标 `tAsA`，并传入异步事务屏障指针 `tma_bar_ptr=ab_empty.barrier`，由 TMA 引擎在完成传输后自动到达该 `mbarrier`。

- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 15 · S2T 拷贝（一）：构造 Tiled S2T CopyAtom

![Slide 15：S2T 拷贝步骤 1——构造 Tiled S2T Copy](/assets/slides/lecture-086/slide-15.jpg)

**副标题**：使用高级 GPU 特性——S2T 拷贝（Use advance GPU feature: S2T copy）

Slides 15–17 展示如何将缩放因子张量 `SFA` / `SFB` 从共享内存（SMEM）搬运到 Blackwell 专用的张量内存（TMEM）。

**本页高亮步骤（中部标注）**：

- 使用合适的硬件配置构造 Tiled S2T Copy（Construct the Tiled S2T copy with proper configure）。

**本页绿色高亮代码段**：

```python
#
# Partition for S2T copy of SFA/SFB
#
# Make S2T CopyAtom
copy_atom_s2t = cute.make_copy_atom(
    tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE),
    sf_dtype,
)
tiled_copy_s2t_sfa = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSFA)
thr_copy_s2t_sfa = tiled_copy_s2t_sfa.get_slice(0)
```

此处选用 Blackwell 专用指令 `tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE)` 构造拷贝原子，并通过 `tcgen05.make_s2t_copy` 将其与 TMEM 目标张量 `tCtSFA` 绑定；因 S2T 拷贝由单个代表线程发射，故调用 `.get_slice(0)` 获取切片视图。

- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 16 · S2T 拷贝（二）：分区共享内存与张量内存

![Slide 16：S2T 拷贝步骤 2——分区 SMEM 与 TMEM](/assets/slides/lecture-086/slide-16.jpg)

**副标题**：使用高级 GPU 特性——S2T 拷贝（Use advance GPU feature: S2T copy）

**本页高亮步骤（中部新增标注）**：

- 上方保留步骤 1 标注：使用合适配置构造 Tiled S2T Copy。
- **新增核心标注（本页焦点）**：为 S2T 拷贝分区共享内存与张量内存（Partition the shared memory and tensor memory for S2T copy）。

**本页绿色高亮代码段**：

```python
# ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
tCsSFA_s2t = thr_copy_s2t_sfa.partition_S(sSFA)
# ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K)
tCtSFA_s2t = thr_copy_s2t_sfa.partition_D(tCtSFA)
```

通过 `partition_S` 与 `partition_D` 分别对带流水线阶段维度（`STAGE`）的共享内存源张量 `sSFA` 和片上张量内存目标张量 `tCtSFA` 完成分区对齐。

- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 17 · S2T 拷贝（三）：按阶段将缩放因子拷贝至 TMEM

![Slide 17：S2T 拷贝步骤 3——循环调用 S2T 拷贝](/assets/slides/lecture-086/slide-17.jpg)

**副标题**：使用高级 GPU 特性——S2T 拷贝（Use advance GPU feature: S2T copy）

**本页高亮步骤（中部新增第三段标注）**：

- 保留前两步标注：构造 Tiled S2T Copy；分区共享内存与张量内存。
- **新增核心标注（本页焦点）**：针对每个 `kBlock`（阶段）调用 S2T 拷贝（Call S2T copy for each `kBlock`）。

**本页绿色高亮代码段**：

```python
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

待当前流水线槽位 `ab_full.index` 的 TMA 加载完成后，按阶段坐标 `s2t_stage_coord` 切出共享内存中的 `SFA` 子视图，并调用统一的 `cute.copy` 原语写入 TMEM。

- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 18 · Blackwell Tensor Core（一）：构造 Tiled MMA 指令配置

![Slide 18：Tensor Core 步骤 1——构造 Tiled MMA](/assets/slides/lecture-086/slide-18.jpg)

**副标题**：使用高级 GPU 特性——Tensor Core（Use advance GPU feature: Tensor core）

Slides 18–20 拆解 Blackwell 块缩放张量核心指令 `tcgen05.MmaMXF4NVF4Op` 的完整使用流程。

**本页高亮步骤（中部标注）**：

- 使用正确的 Tensor Core 配置构造 Tiled MMA（Construct the Tiled MMA with right TensorCore configure）。

**本页绿色高亮代码段**：

```python
# Pick the right tensor core operation
mma_op = tcgen05.MmaMXF4NVF4Op(
    sf_dtype,
    (128, 128, 64),  # (MMA, MMA_M, MMA_K)
    tcgen05.CtaGroup.ONE,
    tcgen05.OperandSource.SMEM,
)
tiled_mma = cute.make_tiled_mma(mma_op)
```

该配置显式指定缩放因子数据类型 `sf_dtype`、单条 MMA 指令的 $(M, N, K) = (128, 128, 64)$ 形状、单 CTA 协作组 `CtaGroup.ONE`，以及 $A$/$B$ 操作数直接来自共享内存（`OperandSource.SMEM`）。

- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 19 · Blackwell Tensor Core（二）：构造 A/B 与 TMEM 累加器操作数

![Slide 19：Tensor Core 步骤 2——构造 A/B/Acc 操作数](/assets/slides/lecture-086/slide-19.jpg)

**副标题**：使用高级 GPU 特性——Tensor Core（Use advance GPU feature: Tensor core）

**本页高亮步骤（中部新增标注）**：

- 上方保留步骤 1 标注：使用正确的 Tensor Core 配置构造 Tiled MMA。
- **新增核心标注（本页焦点）**：为 Tensor Core 构造 A、B、C 操作数，其中 A 和 B 来自共享内存（Smem），累加器 Acc 来自张量内存（TMEM）（Construct A, B, C operands for the TensorCore, A and B come from Smem and Acc comes from TMEM）。

**本页绿色高亮代码段**：

```python
# (MMA, MMA_M, MMA_K, STAGE)
tCrA = tiled_mma.make_fragment_A(sA)
# (MMA, MMA_N, MMA_K, STAGE)
tCrB = tiled_mma.make_fragment_B(sB)
# (MMA, MMA_M, MMA_N)
tCtAcc = tiled_mma.make_fragment_C(mma_tiler_mnk[:2])
```

在 Blackwell `tcgen05` 架构下，`make_fragment_A(sA)` 与 `make_fragment_B(sB)` 封装指向共享内存矩阵块的描述符视图，而 `make_fragment_C` 则生成对应 TMEM 累加器布局的张量句柄 `tCtAcc`。

- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 20 · Blackwell Tensor Core（三）：遍历 `kBlock` 更新缩放因子并执行累加

![Slide 20：Tensor Core 步骤 3——循环执行块缩放 MMA](/assets/slides/lecture-086/slide-20.jpg)

**副标题**：使用高级 GPU 特性——Tensor Core（Use advance GPU feature: Tensor core）

**本页高亮步骤（中部新增第三段标注）**：

- 保留前两步标注：构造 Tiled MMA；构造来自 Smem 的 A/B 与来自 TMEM 的 Acc 操作数。
- **新增核心标注（本页焦点）**：对 `kBlock` 中的每次 Tensor Core 运算，更新缩放因子迭代器并执行矩阵乘累加（For each TensorCore in the `kBlock`, update scaling factor iterators and do the accumulation）。

**本页绿色高亮代码段**：

```python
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

内层循环通过 `unroll_full=True` 在编译期全展开，每次迭代先通过 `tiled_mma.set` 更新当前 `kblock_idx` 对应的 `SFA`/`SFB` 缩放因子 TMEM 迭代器，随后调用 `cute.gemm` 原地累加至 `tCtAcc`。

- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 21 · T2R 拷贝（一）：构造 Epilogue 阶段的 Tiled T2R 拷贝

![Slide 21：T2R 拷贝步骤 1——构造 Tiled T2R Copy](/assets/slides/lecture-086/slide-21.jpg)

**副标题**：使用高级 GPU 特性——T2R 拷贝（Use advance GPU feature: T2R copy；原页主标题拼作 `Writing GEMM in Pyhton`）

Slides 21–24 逐步展示 Epilogue 阶段如何将 TMEM 中的 FP32 累加器读入各线程寄存器（Tensor Memory to Register, T2R）。

**本页高亮步骤（中部标注）**：

- 使用合适的配置构造 Tiled T2R Copy（Construct the Tiled T2R copy with proper configure）。

**本页绿色高亮代码段**：

```python
#
# Epilogue
# Partition for epilogue
#
op = tcgen05.Ld32x32bOp(tcgen05.Repetition.x128, tcgen05.Pack.NONE)
copy_atom_t2r = cute.make_copy_atom(op, cutlass.Float32)
tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tCtAcc)
```

选用 `tcgen05.Ld32x32bOp`（重复次数 `Repetition.x128`、无压缩打包 `Pack.NONE`）构造 `Float32` 拷贝原子，再结合 TMEM 累加器张量 `tCtAcc` 构造 `tiled_copy_t2r`。

- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 22 · T2R 拷贝（二）：按线程视角切片（SIMT 指令）

![Slide 22：T2R 拷贝步骤 2——按线程视角切片](/assets/slides/lecture-086/slide-22.jpg)

**副标题**：使用高级 GPU 特性——T2R 拷贝（Use advance GPU feature: T2R copy）

**本页高亮步骤（中部新增标注）**：

- 上方保留步骤 1 标注：构造 Tiled T2R Copy。
- **新增核心标注（本页焦点）**：由于 T2R 属于 SIMT 线程级指令，因此必须按线程视角进行切片（Slice via thread view as T2R is SIMT instruction）。

**本页绿色高亮代码段**：

```python
thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
```

与单线程发射的 S2T 拷贝使用 `.get_slice(0)` 不同，T2R 需要每个参与 Epilogue 的线程各自加载属于自己的寄存器分量，因而必须传入当前线程编号 `tidx`。

- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 23 · T2R 拷贝（三）：分区 TMEM 与全局张量并分配寄存器缓冲

![Slide 23：T2R 拷贝步骤 3——分区张量与分配寄存器](/assets/slides/lecture-086/slide-23.jpg)

**副标题**：使用高级 GPU 特性——T2R 拷贝（Use advance GPU feature: T2R copy）

**本页高亮步骤（中部新增第三段标注）**：

- 保留前两步标注：构造 Tiled T2R Copy；因 T2R 是 SIMT 指令按线程视角切片。
- **新增核心标注（本页焦点）**：对张量内存和全局张量执行分区，并基于全局张量的分区形状创建寄存器张量以供 T2R 拷贝使用（Partition the tensor memory and global tensor and make register tensor based on global tensor shape for T2R copy）。

**本页绿色高亮代码段**：

```python
# (T2R_M, T2R_N, EPI_M, EPI_M)
tTR_tAcc = thr_copy_t2r.partition_S(tCtAcc)
# (T2R_M, T2R_N, EPI_M, EPI_N, RestM, RestN, RestL)
tTR_gC = thr_copy_t2r.partition_D(tCgC)

# (T2R_M, T2R_N, EPI_M, EPI_N)
tTR_rAcc = cute.make_rmem_tensor(
    tTR_gC[None, None, None, None, 0, 0, 0].shape, cutlass.Float32
)
```

（注：原页第一行注释中末尾 `EPI_M` 为笔误，实际第 4 维与后续 `tTR_rAcc` 注释一致，为 `EPI_N`。）

- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 24 · T2R 拷贝（四）：调用 T2R 拷贝将累加器加载到寄存器

![Slide 24：T2R 拷贝步骤 4——执行 T2R 拷贝](/assets/slides/lecture-086/slide-24.jpg)

**副标题**：使用高级 GPU 特性——T2R 拷贝（Use advance GPU feature: T2R copy）

**本页高亮步骤（中部新增第四段标注）**：

- 保留前三步标注：构造 Tiled T2R Copy；按线程视角切片；分区 TMEM/GMEM 并构造寄存器张量。
- **新增核心标注（本页焦点）**：调用 T2R 拷贝指令（Call the T2R copy）。

**本页绿色高亮代码段**：

```python
# Copy accumulator to register
cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)
```

完成此步后，每个线程即可在本地寄存器 `tTR_rAcc` 上执行类型转换、激活函数融合或直接写回全局内存 `tTR_gC`。

- **底部脚注**：代码已做简化，以突出核心 API 与概念（The code is simplified to show key APIs and concepts）。

---

### Slide 25 · CuTe 编程模型总结：标准 API 序列与 `tXaY` 命名规范

![Slide 25：CuTe 编程模型 API 序列与命名规范](/assets/slides/lecture-086/slide-25.jpg)

**副标题**：CuTe 编程模型（Cute Programming Model）

**左侧要点：执行 Copy 与 GEMM 的典型代码 API 序列**（Typical code sequence (APIs) used to do copy and gemm）

- **Copy 流程**：
  1. `local_tile`（对全局张量执行分块，tiling global tensor）
  2. `partition_S`、`partition_D` **或** `tma_partition`
  3. `cute.copy`
- **MMA 流程**：
  1. `make_fragment_A`
  2. `make_fragment_B`
  3. `make_fragment_C`
  4. `cute.gemm`

**右侧要点：变量命名规范**（Variable Naming Convention，参考 [`0x_gemm_tutorial.md#copy-partitioning`](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/cute/0x_gemm_tutorial.md#copy-partitioning)）

- **`tXaY`**：表示将分区模式 `tX` 施加到张量 `aY` 上（Partitioning pattern `tX` applied to tensor `aY`）。
  - 其中字母 **`a`** 表示张量所属的存储空间或语义类型：
    - `r`：寄存器（register）
    - `g`：全局内存（Gmem）
    - `s`：共享内存（Smem）
    - `c`：坐标张量（coordinate）
    - `p`：谓词张量（predicate）
    - `t`：张量内存（Tmem）
- **代码示例（For example）**：

```python
# Define thread layouts (static)
tC = make_layout((16, 16), stride=(16, 1));
# Partition gC (M,N) by the tile of tC
tCgC = cute.local_partition(gC, tC, tidx, (1, 1));
```

---

### Slide 26 · `@cute.struct` 内存映射结构体与 `SmemAllocator` 共享内存分配

![Slide 26：@cute.struct 与 SmemAllocator](/assets/slides/lecture-086/slide-26.jpg)

**副标题**：`@cute.struct` —— 类 C 结构体的自定义数据类型（`@cute.struct` - Customized C struct like data types）

**上方要点**：

- **`cute.struct` 装饰器**（`cute.struct` decorator）：
  - 将 Python 类转换为内存映射结构体，精确控制内存布局、对齐方式与字节偏移（Transform a Python class into a memory-mapped structure with precise control over memory layout, alignment and offsets）。
  - 支持标量（scalar）、`MemRange` 数组或嵌套结构体（nested struct）作为数据成员（Support scalar, MemRange or nested struct as data members）。
  - 允许自定义数据对齐，这对释放硬件极致性能至关重要（Allow customized data alignment which is essential for better performance）。
- **`SmemAllocator`**：
  - 统一管理共享内存上原始字节、数值类型以及静态布局张量的分配（Manage shared memory allocation of raw bytes, numeric types, and tensors with static layout）。

**左下代码**（绿色高亮框标出 `@cute.struct` 定义的 `SharedStorage`）：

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

**右下内存布局示意图还原（按数据类型自然对齐，Natural alignment per dtype）**：

| 偏移量（offset） | `SharedStorage` 成员 | 对齐字节（alignment） | 说明 |
| :--- | :--- | :---: | :--- |
| `0` | `ab_mbar_ptr` | `8` | `Int64` 屏障数组，每阶段 2 个（Empty/Full），共占 `8 * 2 * num_ab_stage` 字节 |
| `+ 8 * 2 * num_ab_stage` | `acc_mbar_ptr` | `8` | `Int64` 累加器屏障数组，共占 `8 * 2 * num_acc_stage` 字节 |
| `+ 8 * 2 * num_acc_stage` | `tmem_holding_buf` | `4` | `Int32` 标量，存放已分配的 TMEM 基址句柄 |

---

### Slide 27 · 异步流水线与 Warp Specialization（`PipelineTmaUmma` / `PipelineUmmaAsync`）

![Slide 27：异步流水线与 Warp Specialization](/assets/slides/lecture-086/slide-27.jpg)

**副标题**：[流水线](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/async_pipeline.ipynb) —— 线程束特化（Pipeline – warp specialization）

**左下核心结语**：异步流水线允许生产者与消费者并发执行，以获取最佳性能（Async pipeline allow producer and consumer work concurrently for best performance）。

**左侧代码：初始化主循环 `ab_pipeline`、`acc_pipeline` 及其参与者状态**：

```python
#
# Initialize mainloop ab_pipeline, acc_pipeline and their states
#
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

**右上代码块：TMA 与 Tensor Core 之间（Between TMA and Tensor Core：`PipelineTmaUmma`）**

左为生产者（TMA 异步加载，高亮 `ab_empty`），右为消费者（Tensor Core UMMA 消费并释放，高亮 `ab_full`）：

```python
# --- 生产者：TMA Load ---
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

# --- 消费者：Tensor Core UMMA ---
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

**右下代码块：Tensor Core 与 Epilogue 之间（Between Tensor Core and Epilogue：`PipelineUmmaAsync`）**

左为生产者（Tensor Core 累加完成后提交 `acc_empty.commit()`，高亮 `acc_empty`），右为消费者（Epilogue 等待累加器就绪 `acc_full`，执行 T2R 拷贝、Epilogue 变换、写回全局内存并释放 `acc_full.release()`）：

```python
# --- 生产者：Tensor Core 写入累加器 ---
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

# --- 消费者：Epilogue 读取并写回 ---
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

## 四、Dual GEMM 与 Epilogue 融合（Slides 28–29）

### Slide 28 · 静态参数 vs 动态参数：使用 `cutlass.Constexpr` 定义 SwiGLU 融合

![Slide 28：Dual GEMM 静态参数与 Constexpr](/assets/slides/lecture-086/slide-28.jpg)

**副标题**：静态参数 vs 动态参数（Static argument vs. Dynamic argument，参见[官方文档](https://github.com/NVIDIA/cutlass/blob/main/media/docs/pythonDSL/cute_dsl_general/dsl_jit_arg_generation.rst)）

**左上要点**：

- **静态参数（Static arguments）**：保存编译期即已知的值，不会被包含在生成的 JIT 核函数签名中（Static arguments hold values that are known at compile time. It is not included in the generated JIT function signature.）。
- **动态参数（Dynamic arguments）**：保存仅在运行时才确定的值，此为默认行为（Dynamic arguments hold values that are only known at runtime (default behavior)）。
- 可使用 **`cutlass.Constexpr`** 显式指定一个静态参数（`cutlass.Constexpr` can be used to specify a static argument.）。

**左下代码与中部标注**（绿色高亮框标出 `epilogue_op: cutlass.Constexpr` 参数定义，中部标注：**使用 `Constexpr` 在 Epilogue 中定义 SwiGLU 融合** / `Constexpr to define swiglu fusion in epilogue`）：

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

**右侧 Dual GEMM 数据流示意图解析**：

输入矩阵 `A`（连同缩放因子 `sfa`）同时与两组权重 `B1`（及 `sfb1`）和 `B2`（及 `sfb2`）执行块缩放矩阵乘法，得到两个紫色中间累加结果矩阵（$\text{Acc}_1$、$\text{Acc}_2$）；左侧分支经由 `swiglu`（实际对应代码中的 SiLU 门控激活）变换后，与右侧分支在圆圈 `*` 节点执行逐元素相乘，直接生成最终蓝色输出矩阵 `C`：

$$C = \text{SiLU}(\text{Acc}_1) \odot \text{Acc}_2 = \left(\text{Acc}_1 \cdot \frac{1}{1 + e^{-\text{Acc}_1}}\right) \odot \text{Acc}_2$$

---

### Slide 29 · 基于 `TensorSSA` 的寄存器内 SwiGLU 激活与逐元素乘法

![Slide 29：Dual GEMM 的 TensorSSA 融合计算](/assets/slides/lecture-086/slide-29.jpg)

**副标题**：`Tensor` 与 `TensorSSA`（Tensor and TensorSSA，参见[官方文档](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/tensorssa.ipynb)）

**左上要点**：

- **`TensorSSA`**：面向 CuTe `Tensor` 的线程本地数据模型，采用值语义且不可变（`TensorSSA` thread local data modeling for CuTe Tensor in value semantics and immutable）：
  - 基于向量建模，支持嵌套 CuTe 形状（Vector based with nested CuTe shape support）。
  - 将张量元素按向量加载 / 将向量数据写回张量（Load tensor elements as vector / store vector data into tensor）。
  - 通过运算符重载实现向量化操作（Operator overloading for vectorized operations）。

**本页绿色高亮代码与中部双标注**：

代码整体承接 Slide 28，上方保留标注 `Constexpr to define swiglu fusion in epilogue`，绿色高亮框移至最底部 4 行向量化融合代码，对应中部新增标注：**将数据加载到寄存器，对 `Acc1` 执行 SwiGLU（SiLU），随后对 `Acc1` 与 `Acc2` 执行逐元素乘法**（Load data to register, do swiglu on Acc1 and then do elementwise multiply for Acc1 and Acc2）：

```python
    # Silu activation on acc1 and multiply with acc2
    acc_vec1 = epilogue_op(tTR_rAcc1.load())
    acc_vec2 = tTR_rAcc2.load()
    acc_vec = acc_vec1 * acc_vec2
```

- **右侧配图**：与 Slide 28 相同的 Dual GEMM 共享 `A`/`sfa`、双分支 `B1`/`B2` 融合输出 `C` 的结构图。

---

## 五、Grouped GEMM：设备端动态更新 TMA 描述符（Slides 30–33）

### Slide 30 · 动态 TMA 更新（步骤 1）：获取各 CTA 专属 GMEM TensorMap 指针

![Slide 30：Grouped GEMM 动态更新 TMA——Step 1](/assets/slides/lecture-086/slide-30.jpg)

**副标题**：运行时动态更新 TMA（Update TMA on the fly）

**左上要点**：

- 每个 CTA 需在设备端动态判断当前要计算哪一个分组（Group），因此在调用 `cute.copy` 之前必须从设备端即时更新 TMA 描述符（CTA will figure which group to compute on device and thus need to update TMA desc from device before doing `cute.copy`）。
- **`TensorMapManager`**：提供一组用于管理 TensorMap 操作的工具函数，涵盖初始化与更新流程（provides a set of utils to manage TensorMap operations, including initialization and updates）。
- **步骤 1（Step1）**：
  - 每个 CTA 获取专属于自身的 `A`/`B`/`SFA`/`SFB` 张量的全局内存 TensorMap 指针（Each CTA gets its own Gmem tensormap pointers for A/B/SFA/SFB tensors）。

**左下代码**：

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

**右侧 Grouped GEMM 示意图解析**：

示意图叠加展示了两个不同尺寸分组的矩阵乘法：分组 1 维度为 $(M_1, N_1, K_1)$（浅色前景矩阵块），分组 2 维度为 $(M_2, N_2, K_2)$（深色背景矩阵块）。因为各分组的矩阵形状与内存首址互不相同，无法在主机端仅凭静态单一描述符完成全部拷贝，必须按 CTA 动态刷新 TensorMap。

---

### Slide 31 · 动态 TMA 更新（步骤 2）：从常量内存向共享内存初始化模板描述符

![Slide 31：Grouped GEMM 动态更新 TMA——Step 2](/assets/slides/lecture-086/slide-31.jpg)

**副标题**：运行时动态更新 TMA（Update TMA on the fly）

**左上要点**：

- 承接背景说明：CTA 在设备端确定目标分组，需借助 `TensorMapManager` 在调用 `cute.copy` 前完成 TMA 描述符更新。
- **步骤 2（Step2）**：
  - 在共享内存中构造 TMA 描述符（Construct tma desc in shared memory）。
  - 将带有占位 `globalAddress`、`globalDim`、`globalStrides` 的模板 TensorMap 从常量内存拷贝至共享内存（Copying tensormap (with fake `globalAddress`, `globalDim`, `globalStrides`) from const memory to Smem）。

**左下代码**：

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

- **右侧配图**：与 Slide 30 相同的多尺寸分组矩阵乘法（$(M_1, N_1, K_1)$ 与 $(M_2, N_2, K_2)$）示意图。

---

### Slide 32 · 动态 TMA 更新（步骤 3）：写入真实张量元数据并回写至 GMEM

![Slide 32：Grouped GEMM 动态更新 TMA——Step 3](/assets/slides/lecture-086/slide-32.jpg)

**副标题**：运行时动态更新 TMA（Update TMA on the fly）

**左上要点**：

- 承接背景说明：CTA 在设备端确定目标分组，使用 `TensorMapManager` 更新描述符。
- **步骤 3（Step3）**：
  - 用真实的全局内存首地址与当前分组问题尺寸，更新各 TensorMap 的 `globalAddress`、`globalDim` 和 `globalStrides`（Update tensormaps' `globalAddress`, `globalDim`, `globalStrides` with real global memory addresses and problem sizes.）。
  - 将更新完成的 TMA 描述符存储回全局 TensorMap 空间（Store tma desc to global tensormap space）。

**左下代码**：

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

- **右侧配图**：与 Slide 30 相同的多尺寸分组矩阵乘法示意图。

---

### Slide 33 · 动态 TMA 更新（步骤 4）：插入内存栅栏确保 TMA 描述符全局可见

![Slide 33：Grouped GEMM 动态更新 TMA——Step 4](/assets/slides/lecture-086/slide-33.jpg)

**副标题**：运行时动态更新 TMA（Update TMA on the fly）

**左上要点**：

- 承接背景说明：CTA 在设备端确定目标分组，使用 `TensorMapManager` 完成 TMA 描述符更新闭环。
- **步骤 4（Step4）**：
  - 确保更新后的 TMA 描述符已完整落盘至全局内存并对 TMA 硬件代理可见（Ensure TMA desc are stored in Gmem）。

**左下代码**：

```python
# Let warp 0 initialize tensormap
if warp_idx == 0:
    tensormap_manager.fence_tensormap_update(tensormap_a_gmem_ptr)
    tensormap_manager.fence_tensormap_update(tensormap_b_gmem_ptr)
    tensormap_manager.fence_tensormap_update(tensormap_sfa_gmem_ptr)
    tensormap_manager.fence_tensormap_update(tensormap_sfb_gmem_ptr)
```

完成此步栅栏同步后，即可安全使用更新后的全局 TensorMap 发起后续的 `cute.copy` TMA 异步加载。

- **右侧配图**：与 Slide 30 相同的多尺寸分组矩阵乘法示意图。

---

## 六、编译缓存、调试分析、内联 PTX 与参考资源（Slides 34–39）

### Slide 34 · 编译与运行：基于 `nullptr` 预编译与分组维度缓存 CUBIN

![Slide 34：内核编译与 CUBIN 缓存策略](/assets/slides/lecture-086/slide-34.jpg)

**副标题**：[缓存（Cache）](https://github.com/NVIDIA/cutlass/blob/main/media/docs/pythonDSL/cute_dsl_general/dsl_jit_caching.rst)

本页以左右双栏代码配合四个红色标注与彩色箭头，完整演示如何避免重复 JIT 编译开销：

1. **按分组数量缓存核函数**（绿色双向弯箭头，红字标注：`Cache the kernel based on group sizes`）：以 `cache_key = f"{len(problem_sizes)}"` 作为字典键，在 `_compiled_kernel_cache` 中查询与回填编译产物。
2. **运行时先检查缓存是否已包含对应 CUBIN**（黄色直箭头，红字标注：`Check if the cache contain the cubin`）：`custom_kernel` 入口首先调用 `compile_kernel(problem_sizes)`。
3. **编译阶段使用 `nullptr` 占位指针**（左侧黄色高亮 `0`，红字标注：`Use nullptr to compile`）：构造地址为 `0` 的虚拟 `make_ptr` 传入 `cute.compile(...)`，仅需类型、地址空间和对齐假设即可完成编译。
4. **实际运行核函数时传入真实数据指针**（右侧黄色高亮 `tensor_of_abc_ptrs.data_ptr()`，红字标注：`Pass the real data when run the kernel`）：将真实输入张量的 `.data_ptr()` 封装为 CuTe 指针后直接调用缓存的 `compiled_func(...)`。

**左栏：预编译与缓存函数 `compile_kernel`**：

```python
# Global cache for compiled kernels (keyed by group size)
_compiled_kernel_cache = {}
# This function is used to compile the kernel once and cache it and then allow users to
# run the kernel multiple times to get more accurate timing results.
def compile_kernel(problem_sizes):
    global _compiled_kernel_cache

    # Convert problem_sizes list to a hashable tuple for use as dictionary key
    cache_key = f"{len(problem_sizes)}"

    # Check if we already have a compiled kernel for these problem sizes
    if cache_key in _compiled_kernel_cache:
        return _compiled_kernel_cache[cache_key]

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
        num_groups
    )
    # Store compiled kernel in cache with problem_sizes as key
    _compiled_kernel_cache[cache_key] = compiled_func
    return compiled_func
```

**右栏：运行时入口 `custom_kernel`**：

```python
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
    # These allow the GPU kernel to read problem sizes and tensor pointers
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

### Slide 35 · Python 调试打印：`print`、`cute.printf` 与 `cute.print_tensor`

![Slide 35：调试打印工具对比](/assets/slides/lecture-086/slide-35.jpg)

**副标题**：[`cute.print` / `cute.print_tensor`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/notebooks/print.ipynb)

**左上要点**：

- **`print`**：只能在编译期显示静态已知值（Can only show static values at compile time）。
- **`cute.printf`**：可在运行时同时显示静态值与动态值（Can display both static and dynamic values at runtime）。
- **`cute.print_tensor`**：完整转储张量的实际元素内容（Dump contents of the tensor）：
  - 仅支持 `Float16` / `Float32` / `Float64` 数据类型（Only support Float16/Float32/Float64 data type）。

**左下示例代码**：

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

**右侧终端输出解析**：

- 前两行（原图绿色高亮）为编译期 `print` 输出：动态维度与步长均以 `?` 或带整除属性 `?{div=32}` / `?{div=128}` 表示，尚无具体指针地址。
- 第 3–4 行（原图黄色高亮）为运行期 `cute.printf` 输出：显示真实设备物理地址 `0x0000738313008000` 及具体运行维度 `(128,128,1):(128,1,16384)`。
- 后续三段分别为 `cute.print_tensor(mC_mnl)` 的三维矩阵摘要、单列切片 `gC_mnl[None, 0, 0, 0, 0]` 的紧凑输出，以及 `verbose=True` 模式下带索引 `(0)=...` 到 `(20)=...` 的逐元素输出：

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

---

### Slide 36 · 调试与性能剖析：IR/PTX/CUBIN 导出与 Nsight Compute 源码-SASS 关联

![Slide 36：编译产物导出与 Nsight Compute 关联](/assets/slides/lecture-086/slide-36.jpg)

**副标题**：[调试（Debugging）](https://github.com/NVIDIA/cutlass/blob/main/media/docs/pythonDSL/cute_dsl_general/debugging.rst)

**左侧要点**：

- **常用调试环境变量**（Some useful flag）：
  - `export CUTE_DSL_KEEP_IR=1`：保留生成的 CuTe IR（Keep generated CuTe IR）。
  - `export CUTE_DSL_KEEP_PTX=1`：将生成的 PTX 保留至 `*.ptx` 文件（Keep ptx in a `*.ptx` file）。
  - `export CUTE_DSL_KEEP_CUBIN=1`：将生成的 CUBIN 保留至 `*.cubin` 文件（Keep cubin in a `*.cubin` file）。
- 启用 `lineinfo` 以在 **Nsight Compute** 中执行源码与 SASS 汇编指令关联分析（Enable lineinfo to do source/sass correlation in nsight-compute）。

**右上代码（绿色高亮编译选项 `cute.compile[cute.GenerateLineInfo(True)]`）**：

```python
# Compile gemm kernel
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

**右下 Nsight Compute 截图解析**：

截图展示了在 **NVIDIA B200（1.80 GHz）** 上剖析 `Sm100BlockScaledDenseGemmKernel`（执行耗时 `22.72 us`，`40,819 cycles`）的 **Source and SASS** 并排关联视图：
- 左窗格为 Python 源文件（约第 595–630 行），包含 TMA `cute.copy`、`ab_consumer.wait_and_advance()`、S2T `cute.copy` 以及 `kblock_idx` MMA 循环。
- 右窗格为逐行高亮对应的 Blackwell SASS 指令流，可直接定位到 `UTMALDG.3D`/`UTMALDG.4D`（TMA 加载）、`SYNCS.PHASECHK.TRANS64.TRYWAIT`（`mbarrier` 等待检查）以及多条 `UTCCP.T.S.4x32dp128bit tmem[UR31+...], gdesc[...]`（S2T 拷贝到 TMEM）指令。

---

### Slide 37 · 扩展新硬件特性：通过 `llvm.inline_asm` 在 Python 中内联 PTX

![Slide 37：在 Python 中内联 PTX](/assets/slides/lecture-086/slide-37.jpg)

**副标题**：内联 PTX（Inline ptx）

**左侧要点**：

- 当发布的 Wheel 尚缺乏某些新特性或指令封装支持时，开发者可以直接内联 PTX 来解除阻塞（For cases that lack feature supports in wheel, users can inline ptx to unblock themselves）。

**右侧代码示例（源自 [`hstu_attention`](https://github.com/NVIDIA/cutlass/blob/main/examples/python/CuTeDSL/ampere/hstu_attention.py#L674)）**：

该示例利用快速双曲正切近似指令 `tanh.approx.f32` 与恒等式 $\text{SiLU}(x) = \frac{x}{2}\tanh\!\left(\frac{x}{2}\right) + \frac{x}{2}$ 实现高速 SiLU 激活：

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

### Slide 38 · 其他官方学习资源

![Slide 38：其他学习资源](/assets/slides/lecture-086/slide-38.jpg)

**本页链接清单（Other Resources）**：

- **[CuTe at GPU Mode](https://www.youtube.com/watch?v=vzUhbDO_0qk)**：GPU Mode 社区 CuTe 专题讲座录像。
- **[CuTeDSL documentations](https://github.com/NVIDIA/cutlass/tree/main/media/docs/pythonDSL)**：CUTLASS 官方 Python DSL 文档目录。
- **[CuTeDSL examples](https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL)**：官方 CuTeDSL 示例代码库（含 Ampere/Hopper/Blackwell 教程与 Notebook）。

---

### Slide 39 · 致谢

![Slide 39：致谢](/assets/slides/lecture-086/slide-39.jpg)

**页面内容**：THANK YOU !（感谢聆听！）
