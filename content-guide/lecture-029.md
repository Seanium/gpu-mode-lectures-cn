如果说写出正确的 Triton 内核是“会用 GPU”，那么理解 Triton 编译器内部管线则是“掌控 GPU 代码生成”。当一个 Triton 内核出现非预期的寄存器溢出（Register Spilling）、共享内存 Bank 冲突、未能触发 Tensor Core MMA 指令，或者在 `torch.compile` 中生成了低效的访存事务时，仅在 Python 层面盲调 `BLOCK_SIZE` 与 `num_warps` 往往事倍功半。本精学指南围绕 GPU MODE Lecture 29，系统拆解 **Triton 五阶段 MLIR 编译管线**、布局编码数学推导、软件流水线与共享内存 Swizzling、以及面向生产排障的 CLI IR 转储与反汇编工作流。

---

## 一、全局视角：为什么 Triton 需要一套多级 MLIR 编译器？

在传统 CUDA（NVCC）编程模型中，开发者以 **单线程（SIMT Thread）** 视角编写代码：需要显式处理线程索引、手动协调共享内存分块、手工编写 `cp.async` 多级流水线以及精准控制 Tensor Core 的 Fragment 寄存器分布。NVCC 的核心职责是将这类已经高度显式化的 C++ 设备代码经 `cicc` 优化为 PTX，再由 `ptxas` 汇编为 SASS：

![NVCC 编译管线对照：CUDA C++ 前端分离出宿主与设备代码后，CICC 直接将显式线程级逻辑优化为 PTX，PTXAS 负责目标 SM 的物理寄存器分配与 SASS 编码](/assets/images/l029_nvcc_structure.png)

Triton 选择了截然不同的抽象层级：**面向张量分块（Block/Tile-level）的 SPMD 编程模型**。开发者只描述单个 Program（对应一个 CTA / Thread Block）如何处理一块完整的二维或一维张量（如 `tensor<128x128xf16>`），而不接触单个线程的 `threadIdx.x`、共享内存地址排布或 Warp 内寄存器分配。

这种高层抽象把海量底层硬件决策全部压给了编译器：

1. **线程与寄存器映射**：一个 `1024` 元素的块张量如何分配到 4 个 Warp（128 个线程）？每个线程持有几个连续元素才能合并为 128-bit 全局内存事务？
2. **共享内存与 Bank 冲突消除**：GEMM 的 `A`、`B` Tile 在 Shared Memory 中如何排布，才能在 `ldmatrix` / `wgmma` 读取时不触发 32-way Bank 冲突？
3. **硬件指令选择**：何时将 `tt.dot` 映射到 Ampere `mma.sync` 或 Hopper `wgmma.mma_async`，何时在多级流水线（`num_stages`）中插入异步拷贝与同步屏障？
4. **跨厂商后端解耦**：如何让同一份 Python 内核既能生成 NVIDIA PTX/SASS，又能面向 AMD ROCm（AMDGPU/HSA）、Intel GPU（SPIR-V/SYCL）及 CPU/AI 加速器？

![Triton 多方言后端架构：以硬件无关的 Triton IR 为枢纽，向下对接 TritonGPU（NVIDIA PTX / AMD HSA / Intel SYCL）、Vector（CPU）与 LinAlg（通用加速器）](/assets/images/l029_backends.png)

**MLIR（Multi-Level IR）** 正是解决上述问题的核心架构：它允许编译器逐层剥离抽象——每一级方言（Dialect）只负责一类硬件信息的引入与优化，避免一次性从 Python 直接生成 PTX 导致的复杂度爆炸。

---

## 二、Triton 五阶段编译管线全景图

从 Python `@triton.jit` 函数被首次调用（JIT）或传入 `triton/tools/compile.py`（AOT）开始，Triton 内部严格依次执行五个降级阶段：

```text
+----------------------------------------------------------------------------------+
|  Python Source (@triton.jit)  [Block-level SPMD DSL + tl.constexpr 静态特化参数]  |
+----------------------------------------------------------------------------------+
                                         |
        [Stage 1] Python AST Visitor (triton/compiler/code_generator.py)
                  + MLIR Common Passes (Inliner, Canonicalizer, CSE, LICM, SCCP)
                  + Triton Passes (CombineOps, ReorderBroadcast, RewriteTensorPtr)
                                         v
+----------------------------------------------------------------------------------+
|  TTIR (.ttir)   [Triton Dialect: tt.*]                                           |
|  · 硬件无关的块级 SSA IR（无 Warp/Thread/SMEM/Layout 概念）                       |
|  · 张量类型仅有形状与元素类型：tensor<1024xf32>                                    |
+----------------------------------------------------------------------------------+
                                         |
        [Stage 2] make_ttgir (TTIR -> TTGIR)
                  + Coalescing / Plan CTA / OptimizeThreadLocality
                  + AccelerateMatmul (BlockedToMMA) / RemoveLayoutConversions
                  + OptimizeDotOperands / Pipeline (num_stages) / AllocateSharedMem
                                         v
+----------------------------------------------------------------------------------+
|  TTGIR (.ttgir) [TritonGPU Dialect: ttg.* / ttnvg.*]                             |
|  · 引入物理并行拓扑：num-ctas, num-warps, threads-per-warp, target="cuda:XX"      |
|  · 为每个张量绑定硬件布局编码：#blocked / #shared / #nvidia_mma / #dot_op          |
|  · 插入显式 Shared Memory 缓冲、cp.async/TMA 流水线与同步屏障                      |
+----------------------------------------------------------------------------------+
                                         |
        [Stage 3] make_llir (TTGIR -> LLVM IR)
                  + ConvertTritonGPUToLLVM (逐算子按 Layout 降级为单线程 SIMT 指令)
                  + 插入 LLVM NVVM/AMDGPU intrinsics 与内联 PTX 汇编
                                         v
+----------------------------------------------------------------------------------+
|  LLVM IR (.llir) [LLVM Dialect -> llvm::Module]                                  |
|  · 块级张量彻底消失，展开为每线程（Per-Lane）标量/短向量寄存器操作                 |
|  · 显式出现 @llvm.nvvm.read.ptx.sreg.tid.x / bar0 / cp.async / mma.sync           |
+----------------------------------------------------------------------------------+
                                         |
        [Stage 4] make_ptx (LLVM NVPTX Backend)
                  + 指令选择、虚拟寄存器分配、谓词化访存 (@%p ld.global)
                                         v
+----------------------------------------------------------------------------------+
|  PTX (.ptx)     [NVIDIA 虚拟汇编 ISA]                                            |
|  · 无限虚拟寄存器 (%r, %rd, %f, %p)，包含 .reqntid/.maxntid 与 .target sm_XX      |
+----------------------------------------------------------------------------------+
                                         |
        [Stage 5] make_cubin (ptxas) + C Launcher Stub (__triton_launcher.so / .c)
                  + 物理寄存器分配、指令重排、控制码编码、ELF 打包
                                         v
+----------------------------------------------------------------------------------+
|  CUBIN (.cubin) [ELF64 GPU SASS 机器码] + CUDA Driver API 启动器                  |
|  · cuModuleLoadData() -> cuModuleGetFunction() -> cuLaunchKernel()               |
+----------------------------------------------------------------------------------+
```

![Python DSL 经 AST Visitor、Triton-IR、LLVM-IR 最终降级为 PTX 的逐层代码映射示意](/assets/images/l029_triton-python-to-ptx.png)

下面我们沿着这条管线，逐阶段剖析其内部实现与数学/硬件推导。

---

## 三、逐阶段深度剖析（Stage 1 → Stage 5）

### Stage 1：Python AST 访问器 → TTIR（硬件无关块级 IR）

许多初学者误以为 Triton 是像 Numba 那样解析 Python 字节码（Bytecode），或者像 PyTorch Tracing 那样通过执行一次前向传播来捕获计算图。**实际上，Triton 直接解析 Python 源码的抽象语法树（AST）**：

1. **源码解析与特化**：当调用 `add_kernel[grid](x, y, output, size, BLOCK_SIZE=1024)` 时，运行时依据 **参数类型签名 + 对齐属性（16 字节可整除性 `tt.divisibility`） + `tl.constexpr` 常量值** 计算编译缓存键（Hash Key）。若未命中 `TRITON_CACHE_DIR`，则调用 `inspect.getsource()` 获取源码并构建 Python `ast.AST`。
2. **AST 遍历构建 SSA（`triton/compiler/code_generator.py`）**：`CodeGenerator(ast.NodeVisitor)` 递归遍历 `ast.For`、`ast.If`、`ast.BinOp`、`ast.Call` 等节点：
   - 对 Python 中的变量重赋值（如 `acc = acc + tl.dot(a, b)`），内部维护符号表并在控制流汇合点自动生成 MLIR SCF（`scf.for` / `scf.if`）的循环携带变量（`iter_args`），直接构造严格的 **SSA（Static Single Assignment）** 形式。
   - 凡是依赖 `tl.constexpr` 的分支（例如 `if ACTIVATION == "leaky_relu":`），在 AST 遍历期即完成静态求值与死分支裁剪，不会进入 IR。
3. **标量与张量的显式类型对齐**：在 Python 中 `block_start + tl.arange(0, BLOCK_SIZE)` 写法自然，但在 TTIR 中标量 `i32` 必须先经 `tt.splat` 广播为 `tensor<1024xi32>`，才能与 `tt.make_range` 输出送入 `arith.addi`。指针算术同理，先 `tt.splat` 基指针，再用 `tt.addptr` 完成逐元素指针偏移。

![add_kernel 的 MLIR SSA 数据流图：每行 Python 源码与 SSA 节点（%0 至 %15）及数据依赖边的精确对应关系](/assets/images/l029_mlir_visualized.png)

4. **TTIR 层优化 Pass**：生成初始 TTIR 后，依次运行 MLIR 通用 Pass（`Inliner`、`Canonicalizer`、`CSE`、`LICM`、`SCCP`、`SymbolDCE`）与 Triton 专属 Pass：
   - **`TritonCombineOps`**：将 `dot(a, b, 0) + c` 折叠为带累加器的 `dot(a, b, c)`（省去一次独立张量加法及寄存器生命周期）；将嵌套 `addptr(addptr(ptr, idx0), idx1)` 合并为单次 `addptr(ptr, idx0 + idx1)`。
   - **`TritonReorderBroadcast`**：把 `broadcast` / `splat` 推迟到逐元素算子之后——例如对标量 `a`、`b` 计算 `splat(a) + splat(b)` 需要 1024 维张量加法，重排为 `splat(a + b)` 后仅需 1 次标量加法！
   - **`TritonRewriteTensorPointer`**：将 `tl.make_block_ptr` / `tl.advance` 降级为标准的基址、步长与边界掩码算术。

---

### Stage 2：`make_ttgir` → TTGIR（布局编码、访存合并与软件流水线）

**Stage 2 是整个 Triton 编译器最具含金量、最直接决定 GPU 硬件吞吐的核心阶段。** 在这一步，编译器为 TTIR 中的每一个张量类型附加 **分布式布局编码（Layout Encoding）**，将抽象的“块操作”映射为具体的“SM 硬件资源调度方案”。

#### 2.1 三大核心布局编码（Layout Encodings）的数学结构

| 布局编码 | MLIR 语法示例 | 物理存储位置 | 核心硬件职责 |
| :--- | :--- | :--- | :--- |
| **Blocked Layout** | `#triton_gpu.blocked<{sizePerThread=[4], threadsPerWarp=[32], warpsPerCTA=[4], order=[0]}>` | 线程私有寄存器文件（RF） | 控制全局内存访问合并（Coalescing）与逐元素并行度 |
| **Shared Layout** | `#triton_gpu.shared<{vec=8, perPhase=1, maxPhase=8, order=[1, 0]}>` | 片上共享内存（SMEM） | 管理跨线程数据共享与 XOR Swizzling 消除 32-Bank 冲突 |
| **MMA / DotOp Layout** | `#triton_gpu.nvidia_mma<{versionMajor=2, warpsPerCTA=[4,1], instrShape=[16,8]}>` | Tensor Core 寄存器 Fragment | 精确匹配 `mma.sync` / `wgmma` 硬件指令的矩阵分片映射 |

##### （1）`#triton_gpu.blocked` 的精确元素-线程映射推导

以 Lecture 29 的 `add_kernel`（`BLOCK_SIZE = 1024`，`f32`）为例，其布局为：

```mlir
#blocked = #triton_gpu.blocked<{
  sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]
}>
```

该布局定义了一个 **覆盖瓦片（CTA Tile）** 的容量：

$$\text{TileSize} = \text{sizePerThread} \times \text{threadsPerWarp} \times \text{warpsPerCTA} = 4 \times 32 \times 4 = 512 \text{ elements}$$

因为张量总长度为 $N = 1024$，超过单次覆盖瓦片大小 $512$，所以编译器沿着维度 0 重复覆盖：

$$\text{Repetition} = \frac{1024}{512} = 2$$

因此，对于 Warp 编号 $w \in \{0,1,2,3\}$、Lane 编号 $\ell \in \{0,\dots,31\}$、重复轮次 $r \in \{0,1\}$、以及线程内连续向量下标 $s \in \{0,1,2,3\}$，该线程持有的张量逻辑下标为：

$$\text{idx}(r, w, \ell, s) = r \cdot 512 + (w \cdot 32 + \ell) \cdot 4 + s$$

**为什么 Coalescing Pass 选择 `sizePerThread = [4]`？**
因为输入指针标注了 `{tt.divisibility = 16 : i32}`（16 字节对齐），且单个 `f32` 占 4 字节，每个线程连续读写 4 个 `f32` 恰好对应一条 **128-bit 向量化访存指令 `ld.global.v4.b32`**。一个 Warp 内 32 个线程同时执行该指令时，单条指令覆盖 $32 \times 16 = 512$ 字节的连续地址，恰好对齐为 **4 个完整的 128-byte L1/L2 Cache Line（16 个 32-byte Sector）**，访存合并效率达到理论极限 $100\%$！

##### （2）`#triton_gpu.shared` 的 XOR Swizzling 消除 Bank 冲突推导

GPU 共享内存按 4 字节宽划分为 32 个独立存储体（Bank），线性偏移 $a$（以 4 字节 Word 计）落入 $\text{bank} = a \bmod 32$。若矩阵 Tile 以普通行主序存入 SMEM，当 `ldmatrix` 按列读取不同行的同一列时，32 个线程会全部撞击同一个 Bank，引发 32-way Bank Conflict（带宽骤降 $32\times$）。

Triton 在 TTGIR 中为共享内存张量自动附加 Swizzle 参数 `(vec, perPhase, maxPhase)`，将逻辑二维坐标 $(\text{row}, \text{col})$（以 `vec` 个元素组成的向量块为单位）映射为无冲突物理列号：

$$\text{phase} = \left\lfloor \frac{\text{row}}{\text{perPhase}} \right\rfloor \bmod \text{maxPhase}, \qquad \text{col}_{\text{phys}} = \text{col}_{\text{logic}} \oplus \text{phase}$$

以 FP16（2 字节）矩阵为例，当 `vec = 8`（16 字节 = 4 个 Bank 宽）、`perPhase = 1`、`maxPhase = 8` 时，连续 8 行的同一逻辑列经过按位异或（XOR）后被精确打散至 8 组互不重叠的 4-Bank 区间（覆盖全部 $8 \times 4 = 32$ 个 Bank），从而实现 **零 Bank 冲突** 的行列双向高速读写。

##### （3）`TritonGPUAccelerateMatmul` 与布局转换消除

在 `make_ttgir` 中，Pass 的执行顺序蕴含极强的工程逻辑：

```python
nvidia.passes.ttnvgpuir.add_plan_cta(pm, cluster_info)       # 1. 多 CTA Cluster 切分规划
passes.ttgpuir.add_remove_layout_conversions(pm)             # 2. 清理初始冗余转换
passes.ttgpuir.add_optimize_thread_locality(pm)              # 3. 提升归约/广播线程局部性
passes.ttgpuir.add_accelerate_matmul(pm)                     # 4. BlockedToMMA -> Tensor Core 布局
passes.ttgpuir.add_remove_layout_conversions(pm)             # 5. 将 MMA 布局向前后逐元素算子传播，消除多余 convert_layout
passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80) # 6. 优化进入 dot 的操作数路径 (SMEM -> ldmatrix -> RF)
passes.common.add_cse(pm)                                    # 7. 公共子表达式消除
if capability // 10 >= 8:
    passes.ttgpuir.add_combine_tensor_select_and_if(pm)      # 8. 合并条件掩码与控制流
    passes.ttgpuir.add_pipeline(pm, opt.num_stages)          # 9. 多级异步拷贝软件流水线
```

请特别关注第 4 步和第 5 步的配合：`add_accelerate_matmul` 会把 `tt.dot` 替换成 MMA 布局，并在其输入/输出边界插入 `triton_gpu.convert_layout`；紧接着第二次调用 `add_remove_layout_conversions`，试图把 MMA 输出布局向后传播到融合的激活函数（如 BiasAdd + GeLU）或写回逻辑中，避免为了做一次逐元素加法而将整个累加器经由共享内存重排一遍！

#### 2.2 软件流水线（Software Pipelining, `num_stages`）

在 Ampere（`sm_80`+）及 Hopper（`sm_90`+）架构上，`add_pipeline(pm, opt.num_stages)` 会自动改写 `scf.for` 累加循环（如 GEMM 的 $K$ 维度循环），引入深度为 $S = \texttt{num\_stages}$ 的环形共享内存多缓冲区（Multi-buffering）：

- **Prologue（预热阶段）**：在进入主循环前，先异步发射 $S - 1$ 个分块的全局内存到共享内存拷贝（`cp.async` 或 TMA），不等待其完成。
- **Kernel Body（稳态流水阶段）**：每轮迭代等待最早发射的第 $k$ 块就绪（`cp.async.wait_group S-2` + `bar.sync`），执行 Tensor Core 计算的同时，后台异步预取第 $k + S - 1$ 块，将约 400+ 时钟周期的 HBM 延迟隐藏在 Tensor Core 矩阵计算之中。
- **SMEM 占用约束**：对于块大小为 $(B_M, B_N, B_K)$、元素字节数为 $b$ 的 GEMM，多级流水线消耗的共享内存容量近似为：

$$\text{SMEM}_{\text{pipe}} \approx S \cdot (B_M B_K + B_K B_N) \cdot b$$

若 `num_stages` 过大导致 $\text{SMEM}_{\text{pipe}}$ 超过单 SM 物理共享内存上限（如 A100 为 164 KiB、H100 为 228 KiB），则会导致编译失败或活跃 Block 数（Occupancy）跌至 1。

#### 2.3 CTA 调度与 L2 Cache Swizzling 交互实验

除了编译器在单 CTA 内部优化 Coalescing 与 SMEM，跨 CTA 的调度顺序（即 Program ID `pid` 到输出 Tile 坐标的映射）直接决定了全局 L2 Cache 的命中率。在 Triton GEMM 中，通过 `GROUP_SIZE_M` 将相邻启动的 Program 分组为紧凑的矩形超块（Super-grouping），可大幅降低同时期从 HBM 加载的 $A$、$B$ 块总数。点击下方交互组件切换 `GROUP_SIZE_M`，观察前 4 个并发启动的 CTA（`pid=0..3`）的访存局部性变化：

<div data-widget="gm-triton-swizzle"></div>

<div class="callout" markdown="1">
**工程要点 · 编译器自动优化 vs. 开发者显式控制的分界线**

在 Triton 中，**CTA 内部**的线程布局（`#blocked`）、访存合并（`ld.global.v4`）、SMEM Swizzling、Tensor Core 指令映射（`mma.sync`/`wgmma`）和异步拷贝流水线（`num_stages`）均由 TTGIR Pass **全自动推导**；而 **CTA 之间**的 Grid 拓扑与 L2 Cache Swizzling（`GROUP_SIZE_M`）则属于程序算法语义，必须由开发者在 Python DSL 层通过 `tl.program_id` 显式编写。
</div>

---

### Stage 3：`make_llir` → LLVM IR（块级张量降级为 Per-Lane SIMT）

经过 TTGIR 优化后，每个张量的每个元素都已经唯一确定了其所属的 Warp、Lane 与寄存器索引（或 Shared Memory 字节偏移）。`make_llir` 负责执行 **TritonGPU → LLVM Dialect → LLVM IR** 的降级：

1. **张量消失，标量与短向量浮现**：`tensor<1024xf32, #blocked>` 在 LLVM IR 中不再作为张量存在，而是变成单个线程内的一组标量/向量 SSA 值（例如上例中每线程持有 2 组 × 4 个 `float`，共 8 个 SSA 寄存器值）。
2. **内联硬件指令与 NVVM Intrinsics**：
   - `tt.get_program_id x` → `call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x()`
   - 线程内定位 → `call i32 @llvm.nvvm.read.ptx.sreg.tid.x()` 配合位掩码（`and %tid, 31` 获取 Lane ID）
   - 掩码全局加载 `tt.load` → 生成内联 PTX 汇编块（`call {i32, i32, i32, i32} asm sideeffect "@$5 ld.global.v4.b32 {$0,$1,$2,$3}, [$4];", ...`），跳过常规分支避免 Warp 分歧（Divergence）。
   - 归约（`tl.sum` / `tl.max`）→ 降级为 Warp 内蝴蝶洗牌指令 `shfl.sync.bfly.b32` 加上跨 Warp 的 Shared Memory 归约与 `call void @llvm.nvvm.barrier0()`。

---

### Stage 4 & Stage 5：`make_ptx` → PTX、`make_cubin` → SASS 与 Driver API 启动器

#### 4.1 LLVM NVPTX 后端与 `ptxas` 汇编

- **Stage 4（`make_ptx`）**：调用 LLVM 的 NVPTX 后端将 `.llir` 编译为 `.ptx`。此时可以看到清晰的虚拟寄存器声明（`.reg .pred %p<7>; .reg .b32 %r<14>; .reg .f32 %f<7>; .reg .b64 %rd<11>;`）、启动线程数约束（`.reqntid 32, 1, 1` 或 `.maxntid 128, 1, 1`），以及全部带谓词保护的访存指令。
- **Stage 5（`make_cubin`）**：调用 NVIDIA 工具链中的 `ptxas`（指定 `--gpu-name=sm_XX`）将 PTX 汇编为二进制 ELF 格式的 **CUBIN（SASS 机器码）**。`ptxas` 承担着最底层的微架构决胜任务：
  - 将无限虚拟寄存器映射到硬件有限的物理寄存器（每线程最多 255 个 32-bit 寄存器）；若寄存器需求超限，将在此阶段产生 **Register Spilling（溢出至 Local Memory / L1 / HBM）**。
  - 执行微架构级指令调度、记分牌（Scoreboard）依赖屏障设置与指令控制码（Stall / Yield）编码。

#### 4.2 运行时加载：JIT vs. AOT（Driver API 启动器剖析）

无论采用 JIT 还是 AOT，Triton 都刻意绕过了高层的 CUDA Runtime API（`libcudart`），而是直接基于底层 **CUDA Driver API（`libcuda.so`）** 执行三步加载启动：

| 对比维度 | JIT 运行模式（`add_kernel[grid](...)`） | AOT 编译模式（`triton/tools/compile.py`） |
| :--- | :--- | :--- |
| **产物形态** | `TRITON_CACHE_DIR` 下的 `.cubin` + 动态编译的 `__triton_launcher.so` & `cuda_utils.so` | 独立 C 源码 `add_kernel.<hash>.c`（内嵌 `unsigned char CUBIN_NAME[]`）与 `.h` |
| **模块加载** | 首次调用时由 `driver.c` 执行 `cuModuleLoadData(&mod, cubin)` 与 `cuModuleGetFunction` | 首次调用时由 `load_add_kernel_*()` 执行 `cuModuleLoadData` 与 `cuModuleGetFunction` |
| **高共享内存配置** | 运行时自动查询 `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` | 生成的 C 代码内嵌判断：当 `shared > 49152` 时调用 `cuFuncSetCacheConfig` 与 `cuFuncSetAttribute` |
| **核函数发射** | Python 传入参数给 `__triton_launcher.so`（C 扩展解包），调用 `cuLaunchKernel` | C/C++ 生产服务直接调用 `add_kernel_*(stream, x, y, out, n)` → `cuLaunchKernel`，**完全零 Python 依赖** |

<div class="callout" markdown="1">
**生产排障提醒 · 如何区分 Triton 编译器问题与 `ptxas` 问题？**

性能回退分析必须分清责任边界：
1. 若 **TTGIR** 中出现了多余的 `ttg.convert_layout`、未能将 `tt.dot` 降级为 `#nvidia_mma`、或 `sizePerThread` 退化为 `[1]`（未能 128-bit 向量化）→ 这是 **Triton MLIR 前端/TTGIR 阶段问题**（通常源于缺少 `tl.multiple_of` / `tl.max_contiguous` 提示或掩码/切片写法破坏了可整除性推导）。
2. 若 **TTGIR 与 PTX** 均已完美向量化且流水线正确，但实测带宽减半或出现大量 `LDL`/`STL` 指令 → 这是 **`ptxas` 物理寄存器分配溢出（Register Spilling）问题**，可通过 `cuobjdump -sass` 或 `ptxas -v` 查验寄存器数与 Spill 字节数，再调整 `num_warps` / `BLOCK_SIZE` / `num_stages` 缓解寄存器压力。
</div>

---

## 四、实用 CLI 调试与 IR 诊断工作流

在日常内核调优与编译器开发（如编写自定义 Pass）中，掌握以下命令行开关与工具组合可以精确透视每一层的编译结果：

### 4.1 核心环境变量速查表

| 环境变量 / 命令 | 作用范围 | 典型工程用途 |
| :--- | :--- | :--- |
| `TRITON_PRINT_AUTOTUNING=1` | `@triton.autotune` 运行期 | 打印每次 Autotune 评测的候选配置耗时与最终胜出的最优 `(BLOCK_SIZE, num_warps, num_stages)` |
| `MLIR_ENABLE_DUMP=1` | TTIR → TTGIR → LLVM 全部 MLIR Pass | 在每一个 MLIR Pass 执行后打印完整 IR 快照，精准定位哪个 Pass 引入或消除了某个算子/布局转换 |
| `MLIR_ENABLE_DUMP=<pass_name>` | 特定 Pass 过滤 | 仅转储指定 Pass（如 `tritongpu-accelerate-matmul`）前后的 IR，避免日志刷屏 |
| `TRITON_KERNEL_DUMP=1` | 全阶段产物转储 | 自动将编译出的 `.ttir`、`.ttgir`、`.llir`、`.ptx`、`.cubin` 导出至指定目录（常配 `TRITON_DUMP_DIR=./dump`） |
| `TRITON_CACHE_DIR=/tmp/triton_cache` | 缓存隔离 | 避免命中旧编译缓存导致 `MLIR_ENABLE_DUMP` 无输出（**调试时务必清空缓存目录**） |
| `TRITON_INTERPRET=1` | CPU 解释执行模式 | 绕过 GPU 编译，在 CPU 上逐行模拟执行 Triton 内核，支持原生 `pdb`/`print` 调试越界与数值逻辑 |

### 4.2 端到端诊断命令组合实战

```shell
# 1. 清空临时缓存并逐 Pass 转储 MLIR 变换日志至文件，同时开启 Autotune 日志
rm -rf /tmp/triton_dbg && mkdir -p /tmp/triton_dbg
TRITON_CACHE_DIR=/tmp/triton_dbg \
TRITON_PRINT_AUTOTUNING=1 \
TRITON_KERNEL_DUMP=1 \
TRITON_DUMP_DIR=/tmp/triton_dump \
MLIR_ENABLE_DUMP=1 \
python3 vector_add.py 2> /tmp/mlir_passes.log

# 2. 在日志中快速检索所有 Pass 名称与布局转换变化
grep "IR Dump After" /tmp/mlir_passes.log

# 3. 检验 ELF 格式 CUBIN 的节表、常量段与寄存器占用元数据
readelf -a /tmp/triton_dump/*/add_kernel.cubin

# 4. 反汇编 SASS 与 PTX，排查是否出现局部内存溢出指令 (LDL/STL) 或标量退化
cuobjdump /tmp/triton_dump/*/add_kernel.cubin -sass -ptx | grep -E "LDG|STG|LDL|STL|HMMA|FADD"

# 5. 带源码行号映射的高级 SASS 剖析
nvdisasm -gi /tmp/triton_dump/*/add_kernel.cubin
```

在 Python 脚本内，也可以像 `vector_add.py` 那样直接以编程方式提取各阶段产物并反汇编：

```python
from triton.tools.disasm import get_sass

compiled = add_kernel[grid](x, y, output, size, BLOCK_SIZE=1024)
print("Available stages:", list(compiled.asm.keys()))  # ['ttir', 'ttgir', 'llir', 'ptx', 'cubin']
print(compiled.asm["ttgir"])                           # 检视最终布局编码与流水线
print(get_sass(compiled.asm["cubin"]))                 # 打印最终 GPU SASS 汇编
```

---

## 五、深度推导与工程自测题

{% details 自测题 1：对比 BLOCK_SIZE=1024 (num_warps=4) 与 AOT BLOCK_SIZE=64 (num_warps=1) 的线程映射、寄存器数与内存事务数 %}

**题目**：
在 Lecture 29 中，课件展示的 TTGIR 使用 `BLOCK_SIZE = 1024, num_warps = 4`，而 AOT 生成文件 `add_kernel.9969bdda_0123.c` 使用 `BLOCK_SIZE = 64, num_warps = 1`（目标 `sm_75`）。假设输入均为 16 字节对齐的 `fp32` 向量，请分别推导：
1. 两种配置下每个 CTA 的物理线程数以及每个线程处理的 `fp32` 元素总数；
2. 为什么在 `BLOCK_SIZE = 1024, num_warps = 4` 下布局选择 `sizePerThread = [4]`，而在 `add_kernel.9969bdda_0123.c` 内嵌 PTX 中每线程发射两条 `ld.global.b32`（间隔 128 字节）？

**完整推导解答**：

1. **线程数与单线程负载计算**：
   - **配置 A（`BLOCK_SIZE = 1024, num_warps = 4`）**：
     - CTA 线程数：$T_A = 4 \times 32 = 128$ 线程。
     - 单线程元素数：$E_A = \frac{1024}{128} = 8$ 个 `fp32`。
     - 结合 `#blocked<{sizePerThread=[4], threadsPerWarp=[32], warpsPerCTA=[4]}>`：单轮覆盖 $4 \times 32 \times 4 = 512$ 元素，共 $\frac{1024}{512} = 2$ 轮，每线程执行 2 次 `ld.global.v4.b32`（每次读取 4 个连续 `fp32`，共 16 字节）。
   - **配置 B（`BLOCK_SIZE = 64, num_warps = 1`）**：
     - CTA 线程数：$T_B = 1 \times 32 = 32$ 线程（对应 `.reqntid 32, 1, 1`）。
     - 单线程元素数：$E_B = \frac{64}{32} = 2$ 个 `fp32`。

2. **访存指令差异的硬件原因**：
   - 在配置 A 中，每线程拥有 8 个元素，且 Coalescing 分析识别到 `tt.divisibility = 16`（16 字节对齐），因此优先将 `sizePerThread` 设为最大值 $4$（$4 \times 4\text{B} = 16\text{B} = 128\text{-bit}$），一条向量加载指令即可搬运 4 个元素，指令发射数降低 $4\times$。
   - 在配置 B 中，AOT 命令 `--signature "*fp32,*fp32,*fp32,i32,64"` 未加 `:16` 对齐后缀（在 Triton AOT 中须显式写 `*fp32:16` 才声明 16 字节可整除性），因此编译器无法安全假设基指针按 8 字节或 16 字节对齐，只能保守退化为 `sizePerThread = [1]`（单次 32-bit 标量加载 `ld.global.b32`）。于是 32 个线程第一轮读取偏移 `[0..31]`，第二轮整体步进 32 个元素（$32 \times 4\text{B} = 128\text{B}$）读取偏移 `[32..63]`——这与我们在 `add_kernel.9969bdda_0123.c` 内嵌 PTX 中解码看到的 `or.b32 %r13, %r12, 32` 与 `add.s64 %rd2, %rd1, 128` 完全一致！

{% enddetails %}

{% details 自测题 2：计算 FP16 GEMM 在多级流水线 (num_stages) 下的 SMEM 容量上限与 XOR Swizzle Bank 映射 %}

**题目**：
考虑在 NVIDIA A100（每 SM 最大可配置共享内存为 $164\text{ KiB}$）上运行一个 FP16（$2\text{ B}$）GEMM 内核，分块配置为 $B_M = 128, B_N = 256, B_K = 64$。
1. 请计算当 `num_stages` 分别取 $3$ 和 $4$ 时，单 CTA 的软件流水线共享内存需求（以 KiB 计），并判断两种配置在 A100 上的可行性与单 SM 最大活跃 CTA 数；
2. 已知 `A` 矩阵 Tile 在 SMEM 中采用 `#triton_gpu.shared<{vec = 8, perPhase = 1, maxPhase = 8, order = [1, 0]}>`，求逻辑坐标 `(row=3, col_vec=5)` 与 `(row=5, col_vec=5)` 映射后的物理向量列号及起始 Bank 编号（每 Bank 4 字节，共 32 Banks），验证它们是否无 Bank 冲突。

**完整推导解答**：

1. **流水线 SMEM 占用与可行性计算**：
   - 单阶段（1 stage）需要同时缓存 `A` 块（$B_M \times B_K$）和 `B` 块（$B_K \times B_N$）：
     $$\text{SMEM}_{1} = (128 \times 64 + 64 \times 256) \times 2\text{ B} = (8192 + 16384) \times 2\text{ B} = 49152\text{ B} = 48\text{ KiB}$$
   - 当 `num_stages = 3` 时：
     $$\text{SMEM}_{3} = 3 \times 48\text{ KiB} = 144\text{ KiB} \le 164\text{ KiB}$$
     **可行**，由于超过默认 48 KiB，驱动会调用 `cuFuncSetAttribute(..., CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ...)` 启用 Opt-in 共享内存；因 $\lfloor 164 / 144 \rfloor = 1$，单 SM 最大常驻 **1 个 CTA**。
   - 当 `num_stages = 4` 时：
     $$\text{SMEM}_{4} = 4 \times 48\text{ KiB} = 192\text{ KiB} > 164\text{ KiB}$$
     **不可行**，超出 A100 单 SM 物理共享内存极限，在 `cuLaunchKernel` 启动时会直接返回 `CUDA_ERROR_INVALID_VALUE`（或被 Triton 编译器拒绝）。若想使用 4 级流水线，必须将 $B_K$ 降至 32（每阶段 24 KiB，4 阶段 96 KiB）或将 $B_N$ 降至 128。

2. **XOR Swizzle 物理 Bank 映射验证**：
   - 每个向量块 `vec = 8` 个 FP16 元素占用 $8 \times 2\text{ B} = 16\text{ B} = 4$ 个 32-bit Bank。
   - 行宽为 $B_K = 64$ 元素 $= 8$ 个向量块 $= 32$ 个 Bank（恰好一整行占满 32 个 Bank，故不加 Swizzle 时不同行的同一 `col_vec` 必定落入完全相同的起始 Bank！）。
   - 应用 Swizzle 公式 $\text{phase} = \lfloor \text{row} / 1 \rfloor \bmod 8$，$\text{col}_{\text{phys}} = \text{col}_{\text{vec}} \oplus \text{phase}$：
     - 对于 `(row=3, col_vec=5)`：$\text{phase} = 3$，$\text{col}_{\text{phys}} = 5 \oplus 3 = (101)_2 \oplus (011)_2 = (110)_2 = 6$，起始 Bank $= (6 \times 4) \bmod 32 = \mathbf{24}$（占用 Bank 24..27）。
     - 对于 `(row=5, col_vec=5)`：$\text{phase} = 5$，$\text{col}_{\text{phys}} = 5 \oplus 5 = 0$，起始 Bank $= (0 \times 4) \bmod 32 = \mathbf{0}$（占用 Bank 0..3）。
   - 两个不同行的相同逻辑列被精确分散到互不相交的 Bank 区间（24..27 vs. 0..3），同理 `row=0..7` 的同一列会遍历 `col_phys = 0..7` 全部 8 个 4-Bank 区间，实现 **0 Bank Conflict**。

{% enddetails %}

{% details 自测题 3：设计并接入一个自定义 Triton MLIR 算术优化 Pass（TableGen + C++ + PassManager 完整步骤） %}

**题目**：
假设你发现模型经过 `torch.compile` 生成的 Triton TTIR 中频繁出现冗余算术模式 `arith.muli %x, %c1` 或等价的 `tt.addptr %ptr, %c0`（偏移为全 0 张量的指针加法），希望仿照 Lecture 29 的 `TritonGPUAccelerateMatmulPass` 在 Triton 编译器中新增一个自定义 TTIR 优化 Pass `TritonEliminateZeroAddPtr`。请写出完整的三步工程实现方案及验证命令。

**完整工程方案**：

**第一步：在 `include/triton/Dialect/Triton/Transforms/Passes.td` 中声明 TableGen 定义**
```tablegen
def TritonEliminateZeroAddPtr : Pass<"triton-elim-zero-addptr", "mlir::ModuleOp"> {
  let summary = "Eliminate tt.addptr with constant zero offset";
  let description = [{
    Replaces `tt.addptr(%ptr, 0)` with `%ptr` to simplify pointer arithmetic
    before downstream layout and LLVM lowering.
  }];
  let dependentDialects = ["mlir::triton::TritonDialect"];
}
```

**第二步：在 `lib/Dialect/Triton/Transforms/EliminateZeroAddPtr.cpp` 中实现 `OpRewritePattern` 与 Pass 类**
```cpp
struct ZeroAddPtrPattern : public mlir::OpRewritePattern<mlir::triton::AddPtrOp> {
  using OpRewritePattern::OpRewritePattern;

  mlir::LogicalResult matchAndRewrite(mlir::triton::AddPtrOp op,
                                      mlir::PatternRewriter &rewriter) const override {
    mlir::DenseElementsAttr denseAttr;
    mlir::IntegerAttr intAttr;
    // 检查偏移量是否为标量 0 或全 0 密集常量张量
    bool isZero = false;
    if (mlir::matchPattern(op.getOffset(), mlir::m_Constant(&intAttr))) {
      isZero = (intAttr.getValue().isZero());
    } else if (mlir::matchPattern(op.getOffset(), mlir::m_Constant(&denseAttr))) {
      isZero = denseAttr.isSplat() && denseAttr.getSplatValue<mlir::APInt>().isZero();
    }
    if (!isZero)
      return mlir::failure();

    rewriter.replaceOp(op, op.getPtr());
    return mlir::success();
  }
};

class TritonEliminateZeroAddPtrPass
    : public impl::TritonEliminateZeroAddPtrBase<TritonEliminateZeroAddPtrPass> {
public:
  void runOnOperation() override {
    mlir::MLIRContext *context = &getContext();
    mlir::ModuleOp m = getOperation();
    mlir::RewritePatternSet patterns(context);
    patterns.add<ZeroAddPtrPattern>(context);
    if (mlir::applyPatternsAndFoldGreedily(m, std::move(patterns)).failed())
      signalPassFailure();
  }
};
```

**第三步：绑定 Python 入口、挂入 `make_ttir` 管线并用 CLI 验证**
1. 在 `python/src/passes.cc` 中通过 `ADD_PASS_WRAPPER_0("add_elim_zero_addptr", createTritonEliminateZeroAddPtrPass)` 暴露给 Python。
2. 在后端编译器（如 `third_party/nvidia/backend/compiler.py` 的 `make_ttir` 函数）中调用 `passes.ttir.add_elim_zero_addptr(pm)`。
3. 重新编译 Triton C++ 扩展后，清空缓存并使用 Pass 过滤转储进行前后对比验证：
```shell
rm -rf /tmp/triton_test_cache
TRITON_CACHE_DIR=/tmp/triton_test_cache \
MLIR_ENABLE_DUMP=triton-elim-zero-addptr \
python3 test_zero_addptr.py 2>&1 | less
```
观察输出中 `IR Dump Before TritonEliminateZeroAddPtr` 与 `IR Dump After TritonEliminateZeroAddPtr` 的差异，确认冗余的 `tt.addptr` 节点已被干净消除且输出数值与基线逐比特一致。

{% enddetails %}
