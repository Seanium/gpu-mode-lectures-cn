---
title: GPU 微架构（SASS）、CuTe 布局代数与 DSL（L37/57/86/103/114/125）
---

本模块汇集 GPU MODE 课程中关于**底层微架构、张量布局代数、Python 高性能核函数 DSL 与机器检查形式化验证**的六场核心讲座：从硬件实际执行的 128 位 SASS 指令与 SM 子分区微架构（L37），到 CUTLASS 3.x/4.0 的统一张量抽象 CuTe（L57）及其严格的范畴论与代数基础（L103），再到消除 C++ 模板编译瓶颈的 Python CuTe DSL（L86）与参考实现 PyCuTe 的 $\mathbb{F}_2$ Swizzle 理论（L114），最终延伸至用 Lean 4 对 PTX 弱内存模型与核函数正确性进行机器证明的前沿实践（L125）。

---

## Lecture 37：SASS 与 GPU 微架构（Arun Demeure）

> **讲者**：Arun Demeure（2024-11-23）<d-footnote>上游讲义：`upstream/lecture_037/sass_and_gpu_uarch.pdf`。</d-footnote>  
> **核心主题**：PTX 与 SASS 的本质差异、128 位定长 ISA 编码与控制码（Control Codes）、SM 子分区（SMSP）发射与流水线、寄存器 Bank 冲突与 `.reuse` 缓存、Little's Law 延迟隐藏与 GELU 极致优化。

### 1. 为什么在无法直接手写 H100 汇编时仍要研究 SASS？

优秀的编译器能够战胜普通程序员，但顶尖的核函数工程师需要**通过理解 SASS 去驯服编译器（bend compilers to their will）**——即编写能够诱导 `ptxas` 生成高效 SASS 的 CUDA / PTX / CUTLASS / Triton 代码。

- **迭代时间与算力能耗（`O(NR)` 视角）**：在十万卡级集群（如 100K H100 仅 GPU 功耗约 70 MW；100K GB200 NVL72 仅计算约 183 MW）中，全球 AI 算力已突破 10 GW 量级，**1% 的每瓦性能（Perf/W）提升相当于节省约 2 座小型模块化核反应堆（SMR，~50 MW）**。算法复杂度（如 FlashAttention）始终优先，但在热点算子与编译器后端上，微架构级优化能直接缩短长达数月的预训练周期。
- **社区汇编器与逆向工具生态**：
  - `cudasm` / `decuda`（G80）：首个 SASS 汇编器与反汇编器（早于 NVIDIA 发布 `cuobjdump`）。
  - `maxas`（Scott Gray，Maxwell/Pascal）：曾用 Perl 手写 SASS SGEMM 击败 cuBLAS，并引入高效 Winograd 卷积核；但也证明了手写 SASS 难以泛化到所有尺寸且无法直接迁移至 Volta+。
  - `CuAssembler`（Pascal–Ampere）：高度灵活，但因 Hopper 引入描述符（`desc[...]`）等新特性，未对 H100 开箱即用。
  - `nv_isa_solver`（Kuter Dinel）：首份系统化解析 H100/Ada 128 位指令编码与边界情况的开源工具。
  - `DocumentSASS`：拦截 `nvdisasm` 内部字符串以获取指令延迟等元信息。
  - **NVBit**（NVIDIA 官方二进制插桩框架）：拦截 SASS 并允许插入 PTX/CUDA 回调（不可注入自定义 SASS），用于获取完整内存访问轨迹（Nsight Compute 的 Shared Memory Bank Conflict 统计即采用类似插桩机制而非纯硬件计数器）。

### 2. PTX 与 SASS：`cuobjdump`、`nvdisasm` 与编译器行为

使用 `cuobjdump --dump-sass <binary>`、`nvdisasm <cubin>`、Godbolt（Compiler Explorer）或 Nsight Compute 的 Source 视图可以对照查看 CUDA → PTX → SASS 的映射：

| 维度 | PTX（Parallel Thread Execution） | SASS（Shader Assembly） |
|---|---|---|
| 定位 | NVIDIA 公开文档化的虚拟 ISA，面向前向兼容 | 特定架构（如 `sm_80`、`sm_90`、`sm_100`）的真实机器码 |
| 寄存器 | 无限虚拟寄存器（`%r1`, `%rd3`, `%f4`） | 有限物理寄存器（`R0`–`R254`, `RZ`, `UR0`–`UR62`, `P0`–`P6`） |
| 依赖与调度 | 无硬件调度编码 | 显式 128 位编码携带 stall 周期、yield、读写 barrier 与 `.reuse` 位 |
| 等价性 | 简单算子（如标量 ReLU、单次整数加法）近乎 `PTX ≈ SASS` | 复杂代码常出现 `PTX ≠ SASS`（如多操作数整数加法重排、H100 INT4 矩阵乘拆解、硬件 Bug 规避） |

在微基准测试（microbenchmark）中，为避免 `ptxas` 跨指令边界做长距离死代码消除或指令重排，常结合 `__noinline__`、`__launch_bounds__`、内联 PTX 或 `nanosleep` 隔离待测代码段。

### 3. SIMT 与 Volta 独立线程调度（Independent Thread Scheduling）

自 Volta（`sm_70`）起，每个线程拥有独立的程序计数器（PC）与调用栈，不再隐式保证同一 Warp 内分歧分支必须立即锁步汇聚：

- **谓词执行（Predication）**：短分支由 `SETP` 设置谓词寄存器 `P0`–`P6`，后续指令前加 `@P0` 或 `@!P0` 条件执行，消除跳转开销。
- **显式汇聚与同步指令**：复杂控制流在 SASS 中编译为 `BSSY`（设置汇聚屏障）、`BRA`（分支跳转）、`BSYNC`（等待分支线程汇聚），以及用于跳出循环与屏障状态保存的 `BREAK`、`BMOV`、`B2R` 指令（参见 Olivier Giroux GTC S9329）。
- **常见误解**：尽管硬件支持独立线程调度，同一线程内的相邻指令 A 与 B 若中间不含同步/原子操作，仍通常会连续执行，不会无故交替切换。

### 4. 128 位定长 ISA 编码与控制码（Control Codes）

自 Volta / Turing 延续至 Hopper，每条 SASS 指令均为 **128 位定长编码**（相比 CPU 或其他 GPU 代码密度较低，硬件通过激进的指令预取与 L0/L1 I-Cache 弥补）：

- **低 64 位**：操作码（Opcode）、谓词（Predicate）、目标寄存器 `rd`、源寄存器 `rs0` 及源操作数 `rs1`（寄存器/立即数/常量内存）。
- **高 64 位**：源操作数 `rs2`/修饰符，以及至关重要的 **控制码（Control Codes / Scheduling Metadata）**——由 `ptxas` 在编译期静态写入每条指令中：
  - **Stall Count（4 bits，0–15 周期）**：告诉 Warp Scheduler 发射本指令后至少等待多少个时钟周期才考虑发射该 Warp 的下一条指令（处理固定延迟算术流水线）。
  - **Yield Flag（1 bit）**：提示调度器是否应切换到其他就绪 Warp。
  - **Write Barrier（3 bits，指向 6 个硬件记分板 `SB0`–`SB5` 之一）**：当本指令为变长延迟指令（如 `LDG`、`LDS`、`MUFU`、Tensor Core MMA）时，将目标寄存器写入绑定到一个写屏障槽位。
  - **Read Barrier（3 bits）**：绑定源寄存器读取完成事件（防止后续指令提前覆盖尚未从寄存器文件读出的源操作数，即 WAR 冒险）。
  - **Wait Barrier Mask（6 bits，对应 `WAIT` / `SB` 掩码）**：发射本指令前，硬件必须阻塞等待掩码中置位的所有记分板计数器归零。
  - **Register Reuse Flags（`.reuse`）**：标记源操作数是否缓存到操作数收集器（Operand Collector）的 **Reuse Cache** 中，供紧随其后的指令直接复用，从而绕过寄存器文件读端口并避免 **Register Bank Conflict（寄存器体冲突）**。

> **CUDA 中被过度重载的术语 "Barrier"**：Lecture 37 特别强调区分四类完全不同的机制——(1) SASS 控制码中管理长延迟依赖的读写记分板屏障（`SB0`–`SB5`，`nvdisasm` 默认不直接打印，需解析控制码）；(2) `__syncthreads()` 对应的 CTA 级同步指令 `BAR`；(3) `cp.async` 的 `async-group` 屏障；(4) Hopper/Blackwell TMA 与 WGMMA 使用的共享内存 `mbarrier`（支持 CTA 内与 Cluster 多播完成追踪）。

### 5. SM 子分区微架构、发射吞吐与统一数据通路

一个现代 NVIDIA SM 内部划分为 **4 个完全对称的子分区（SMSP / Sub-Core）**：

- **核心发射瓶颈**：每个 SMSP 配备 **1 个 Warp Scheduler**，每时钟周期最多发射 **1 条 Warp 指令**（整个 SM 峰值 **4 条 Warp 指令/周期**）。单个 SMSP 的 Math Dispatch Unit 可同时喂饱 2 条以上执行数据通路（通过不同周期交错发射到不同管线，或由独立 MIO 队列解耦）。
- **双发射/并发管线真相（FP Pipe vs INT Pipe）**：
  - Turing/Ampere/Hopper 将算术单元分为 FP 管线与 INT 管线，但指令归属常反直觉：**32 位整数乘加 `IMAD` 实际位于 FP 管线，而 FP32 最小/最大值 `FMNMX` 位于 INT 管线**。因此地址计算密集的核函数可以将 `IADD3`/`ICMP` 与 `IMAD` 并发执行。H100 / GA102 还引入了额外的 `FMALite` 管线以提升 FP32 吞吐。
  - **MIO 指令队列（Memory Input/Output Queue）**：LD/ST 单元、Shared Memory、特殊函数单元 `MUFU`（如 `rcp`, `rsqrt`, `exp2`, `tanh`）共享独立的 MIO 指令队列与 MIO 调度器（约每 2–4 周期消费 1 条 Warp 指令，数据通路 64 B/clk）。若短时间内向 MIO 队列塞入过多 `LDS`/`MUFU` 指令，将引发 Nsight Compute 中的 `Stall MIO Throttle`。
- **Uniform Datapath & Uniform Register File（URF/UDP）**：自 Turing 起引入标量统一寄存器（`UR0`–`UR62`）与独立数据通路（`UIADD3`, `ULDC`, `ULOP3`），将整个 Warp 共享的标量地址、循环变量与常量偏移提取出来（"Reverse Vectorization"），大幅节省普通向量寄存器压力并释放主数据通路。
- **常量内存访问演进（CISC → RISC）**：Hopper 之前的架构允许算术指令直接读取常量内存操作数（如 `FSETP ... cx[UR20][0x64]`）；一旦常量缓存未命中，一条看似普通的算术指令可能阻塞超过 1000 周期等待 DRAM。Hopper 改为显式 `LDC` 指令先加载到寄存器，使管线延迟更加规整。

### 6. 延迟隐藏（Little's Law）与 GELU 极致优化案例

依据 **Little's Law（利特尔法则）**，要打满内存子系统带宽，片上同时在途（in-flight）的字节数必须满足：

$$\text{In-Flight Bytes} \ge \text{Bandwidth} \times \text{Latency}$$

GPU 访问 L2 缓存延迟约 200 周期，访问远端 HBM 延迟可达 ~1000 周期；隐藏该延迟必须依靠 **TLP（线程级并行，高活跃 Warp 数）+ ILP（指令级并行，每线程多路独立访存/向量化）** 的联合作用。Lecture 37 还提出 **Arun 推论**：受同步点与统计涨落影响，所有活跃 Warp 经常在相近时刻同时撞上核函数的同一瓶颈段（如集中访存或集中算术），导致局部资源瞬时过载。

以 `llm.c` 中的 **GELU 前向核函数** 为例，逐级微架构优化路径如下：
1. **128-bit 向量化访存（`x128` / `Vec4`）**：用 `LDG.E.128` / `STG.E.128` 减少指令发射次数与 MIO 队列压力，提升每指令在途字节数。
2. **内联 PTX 调用硬件 `MUFU.TANH`**：`tanh.approx.f32` 直接映射到特殊函数单元，替代多指令指数展开，大幅削减算术周期与寄存器占用。
3. **FMA 指令重排（打破编译器保守约束）**：手动拆分依赖链以增加 ILP，同时消除浮点结合律限制导致的编译器无法重排问题。
4. **为什么仍低于 100% DRAM 带宽？（HBM 读写切换与 L2 Side-Aware Memcpy）**：HBM 物理通道在读/写方向切换时存在总线周转开销，且现代 GPU（如 H100）的 L2 分裂为两个分区（cross-bar 两侧）。通过 **L2 Side-Aware** 的块调度与读写分离，能进一步逼近硬件 HBM 理论极限。

---

## Lecture 57：CuTe（CUDA Tensors）入门（Cris Cecka）

> **讲者**：Cris Cecka（Principal Research Scientist, NVIDIA）<d-footnote>上游讲义：`upstream/lecture_057/CuTe - Copy for GPUMode.pdf`。</d-footnote>  
> **核心主题**：CUTLASS 3.x/4.0 的统一张量抽象 `Layout<Shape, Stride>`、层级嵌套坐标、通用算法 `copy`/`gemm`、组合即分区（Partitioning = Composition + Slicing）、`MMA_Atom` / `TiledMMA` / `ThrMMA` 与 Shared Memory Swizzle。

### 1. 为什么需要 CuTe？从 CUTLASS 2.x 到 3.x/4.0

CuTe 诞生于 FFT、低秩张量收缩（GETT）与 cuTensor 合作实践。在 CUTLASS 2.x 中，每一种内存排布与 Tensor Core 操作数映射都必须手写独立的命名仿函数类（如 `RowMajor`、`ColumnMajorInterleaved`、`VoltaTensorOpMultiplicandCongruous`、`RowMajorVoltaTensorOpMultiplicandCrosswise` 等数十种硬编码类型）：

- 线程到数据的映射隐含在迭代器代码里，难以复用和组合；
- 面对 Hopper（`sm_90`）TMA、WGMMA 以及 Blackwell（`sm_100`）TMEM，手写迭代器彻底不可维护。

CuTe 用**单一核心词汇类型 `Layout<Shape, Stride>`** 加一套**封闭的布局代数（Layout Algebra）**替代了所有传统迭代器，统一表达数据内存布局与线程分区布局。

### 2. 规范循环哲学与 `Layout = (Shape, Stride)`

任意带有仿射索引的嵌套循环都可以规范化为基指针 + 形状 + 步长。例如：

```cpp
// 原始嵌套循环
for (int j = 3; j < 43; j += 2) {
  for (int i = 4; i <= 20; i += 5) {
    A[10*i - j + 1] = 0;
  }
}

// 规范化形式：Base-ptr = A + 38, Shape = (4, 20), Stride = (50, -2)
for (int j = 0; j < 20; ++j) {
  for (int i = 0; i < 4; ++i) {
    (A + 4*10 - 3 + 1)[5*10*i - 2*j] = 0;
  }
}
```

由此，CuTe 定义 **Layout** 为从逻辑坐标到一维存储偏移的映射函数：

$$\text{idx} = \langle \text{coord},\; \text{stride} \rangle = \sum_k \text{coord}_k \cdot \text{stride}_k$$

- **静态与动态混合整数**：维度与步长可以是运行时 `int`，也可以是编译期常量 `cute::Int<N>{}`（或简写 `_N` / `N_c`）。静态维度使循环在编译期完全展开、坐标内积常量折叠为零运行时开销。
- **默认约定**：`LayoutLeft{}` 为广义列主序（CuTe 默认），`LayoutRight{}` 为广义行主序。

```cpp
auto n_rows = Int<22>{};
int  n_cols = 19;
int  d_rows = 47;
auto d_cols = Int<2>{};

Layout layout = make_layout(make_shape(n_rows, n_cols),
                            make_stride(d_rows, d_cols));
Tensor matrix = make_tensor(storage.data(), layout);
// print(matrix) => ptr[32b](0x...) o (_22,19):(47,_2)
static_assert(rank(matrix) == 2);
static_assert(size<0>(matrix) == 22);
static_assert(stride<1>(matrix) == 2);
```

### 3. 层级嵌套 Layout（Hierarchical Shapes & Strides）与多视图坐标

平铺步长（flat stride）无法表达所有合法的张量折叠。考虑 3D 张量 `Shape=(2,2,2), Stride=(4,1,2)`（内存序为 `a b e f c d g h`）：
- 若折叠为 $2 \times 4$ 矩阵，列维度正好连续，可表示为 `Shape=(2,4), Stride=(4,1)`（或层级形式 `(2,(2,2)):(4,(1,2))`）；
- 若折叠为 $4 \times 2$ 矩阵，行方向包含两个不同步长（先跳 4，再跳 2），平铺步长 `(?, 1)` 无法表示，但**层级嵌套布局** `Shape=((2,2),2), Stride=((4,2),1)` 完美捕获该映射！

更一般地，`Shape` 定义了 **1D 逻辑坐标 $\leftrightarrow$ nD 逻辑坐标 $\leftrightarrow$ 层级 hD 自然坐标** 之间的双射（按广义列主序 / 反字典序），而 `Stride` 定义了从自然坐标到物理偏移的内积。例如 `Shape=(8,(2,2)), Stride=(2,(1,16))` 中：
- `A(17) == A(1, 2) == A(1, (0, 1)) == 1*2 + 0*1 + 1*16 = 18`；
- 切片可沿任意层级子边界进行：`A(3, _) = [6,7,22,23]`，`A(5, (_, 1)) = [26,27]`。

借助 `blocked_product`，甚至可用 3 行代码递归构造 8×8 **Morton Z-order（Z 阶曲线）** 层级布局：

```cpp
Layout morton1 = make_layout(Shape<_2,_2>{}, Stride<_1,_2>{});
Layout morton2 = blocked_product(morton1, morton1);
Layout morton3 = blocked_product(morton1, morton2);
// Shape:  ((2,(2,2)), (2,(2,2)))
// Stride: ((1,(4,16)), (2,(8,32)))
```

在张量收缩（GETT）中，将所有张量模态按是否出现在 $C, A, B$ 中分为四组多模态（`m`-modes 行模态、`n`-modes 列模态、`k`-modes 归约模态、`p`-modes 批模态），任意高维张量收缩都可直接折叠为标准的 Batched-GEMM，无需任何数据重排拷贝。

### 4. `Tensor = (Engine, Layout)` 与通用算法 `copy` / `gemm`

`Tensor<Engine, Layout>` 是一个**非拥有（non-owning）视图**，将底层存储引擎（`T*`、`gmem_ptr<T>`、`smem_ptr<T>`、`counting_iterator`、`transform_iterator` 等）与 `Layout` 复合。因为算法只依赖逻辑坐标接口：

- **通用 `copy` 本质上是 1 阶（Rank-1）算法**：无论张量是几维，只需遍历 1D 逻辑坐标 `dst(i) = src(i)`。静态形状下循环完全展开、索引偏移在编译期算清。同一份 `copy` 代码自动统一了 1D/ND 拷贝、Gather（`(2,2,2):(42,1,128) -> 8:1`）、Scatter、Broadcast（`8:0 -> 8:1`）和 Transpose（`(8,3):(1,8) -> (8,3):(3,1)`）。
- **通用 `gemm` 本质上是 3 阶（Rank-3）算法**：对逻辑 `(M,K)`、`(N,K)`、`(M,N)` 视图做三重循环，同一接口无缝覆盖 NT/TN/NN/TT GEMM、BLIS GEMM、高维 GETT（`((M1,M2),K)`）以及隐式卷积（`(K,(C,T,R,S))`）。

### 5. 核心洞察：分区 = 组合 + 切片（Partitioning = Composition + Slicing）

若张量 `input` 将逻辑坐标映射到物理数据，而线程-值布局 `thr_val` 将 `(thread_idx, value_idx)` 映射到逻辑坐标，则将两者进行**函数复合（Composition）**后按当前 `tid` 切片，即可得到每个线程专属的数据子张量：

```cpp
// 例：thr_val = ((2,2), (2,3)) : ((2,12), (1,4))  将 (Thr, Val) -> 4x6 数据的 1D 坐标
Tensor input     = make_tensor(...);
Tensor tv_input  = composition(input, thr_val); // (Thr, Val) -> 物理元素
Tensor thr_input = tv_input(tid, _);            // 当前线程 tid 的全部寄存器/内存元素
```

### 6. `MMA_Atom`、`TiledMMA`、`ThrMMA` 与 Shared Memory Swizzle

CuTe 将硬件矩阵乘指令抽象为四层结构：

1. **`MMA_Op`**：封装原始内联 PTX 指令（如 `dp4a.s32.s32`、`mma.sync`、`wgmma.mma_async`）。
2. **`MMA_Traits`**：声明数据类型、`Shape_MNK`、`ThrID` 布局，以及 `(Thr, Val) -> (M,K)/(N,K)/(M,N)` 的 `ALayout`、`BLayout`、`CLayout`：
   - `SM61_DP4A`：单线程 `1×1×4` packed int8 FMA。
   - `SM70_8x8x4_F32F16F16F32_NT`：Volta 8 线程组 `8×8×4` FP16 MMA。
   - `SM80_8x8x4_F64F64F64F64_TN`：Ampere Warp 级（32 线程）FP64 MMA，`CLayout = ((4,8),2):((16,1),8)`。
   - `SM80_16x8x8_F32F16F16F32_TN`：Ampere/Turing Warp 级 FP16 MMA。
   - `SM90_64x16x16_F32F16F16_SS`：Hopper Warpgroup 级（128 线程）WGMMA，`A`/`B` 操作数通过 `GMMA::smem_desc` 直接来自 Shared Memory，`CLayout = ((4,8,4),(2,2,2)):((128,1,16),(64,8,512))`。
3. **`MMA_Atom` & `TiledMMA`**：`MMA_Atom` 提供带类型检查的调用接口；`make_tiled_mma(Atom{}, Layout<Shape<_2,_2>>{}, Tile<...>{})` 将单个原子沿 Warp/线程维度与值维度平铺扩展为 CTA 级矩阵乘，并可选重排（Permute）输出瓦片。
4. **`ThrMMA`**：调用 `tiled_mma.get_slice(threadIdx.x)` 获取单线程分区视图，用统一套路完成整个 GEMM 内核：

```cpp
ThrMMA thr_mma = tiled_mma.get_slice(threadIdx.x);
Tensor tCsA = thr_mma.partition_A(sA);        // (MMA_A, M', K')
Tensor tCsB = thr_mma.partition_B(sB);        // (MMA_B, N', K')
Tensor tCgC = thr_mma.partition_C(gC);        // (MMA_C, M', N')
Tensor tCrA = thr_mma.make_fragment_A(tCsA);  // 寄存器碎片
Tensor tCrB = thr_mma.make_fragment_B(tCsB);
Tensor tCrC = thr_mma.make_fragment_C(tCgC);

copy(tCsA, tCrA);
copy(tCsB, tCrB);
clear(tCrC);
for (int m = 0; m < size<1>(tCrC); ++m)
  for (int n = 0; n < size<2>(tCrC); ++n)
    for (int k = 0; k < size<2>(tCrA); ++k)
      mma.call(tCrA(_, m, k), tCrB(_, n, k), tCrC(_, m, n));
copy(tCrC, tCgC);
```

对于消除 Shared Memory 32-Bank 冲突的 **Swizzle Atom**，CuTe 通过将 `Swizzle<B, M, S>` 与基础布局复合，再平铺到整个瓦片尺寸即可声明式构造，彻底取代数百行手写位运算索引：

```cpp
auto swizzle_atom = composition(
    Swizzle<3, 3, 3>{},
    Layout<Shape <Shape <_2, _4, _2>, Shape <_8, _2>>,
           Stride<Stride<_8, _64, _32>, Stride<_1, _16>>>{});
auto swizzle_layout = tile_to_shape(swizzle_atom, Shape<_128, _64>{});
```

---

## Lecture 103：CuTe 布局代数与范畴论基础（Colfax Research）

> **讲者**：Jack Carlisle, Jay Shah, Reuben Stern, Paul VanKoughnett（Colfax Research，2026-04-18）<d-footnote>上游讲义：`upstream/lecture_103/layout_algebra.pdf`；配套论文：*Categorical Foundations for CuTe Layouts*（arXiv:2601.05972）与 Cris Cecka *CuTe Layout Representation and Algebra*（arXiv:2603.02298）。</d-footnote>  
> **核心主题**：嵌套元组与反字典序同构、布局函数 $\Phi_L$、合并（Coalesce）/补集（Complement）/复合（Composition）/逻辑除（Logical Divide）/逻辑积（Logical Product）的严格定义、可处理布局（Tractable Layouts）、`Tuple` / `Nest` 范畴与通用复合算法。

### 1. 嵌套元组、精化与反字典序同构（Colexicographical Isomorphism）

设嵌套元组 $S = (4, (5, 5), (2, (3, 3)))$：
- **模态（Modes）**：顶层子项 $4,\, (5,5),\, (2,(3,3))$，数量称为 **秩（Rank）** $\text{rank}(S) = 3$。
- **条目（Entries）**：展平后的整数 $4, 5, 5, 2, 3, 3$，数量称为 **长度（Length）** $\text{len}(S) = 6$。
- **规模（Size）**：所有条目的乘积 $\text{size}(S) = 1800$。
- **精化（Refinement，$S \preceq S'$）**：若 $S$ 可由 $S'$ 将若干条目替换为同乘积的嵌套元组得到，则称 $S$ 精化 $S'$（所有同规模嵌套元组构成一个偏序集 Poset）。

定义坐标盒 $[0, S) = \{X \mid \text{prof}(X) = \text{prof}(S) \text{ 且 } 0 \le x_i < s_i\}$。对于规模为 $N$ 的嵌套元组 $S$（展平为 $(s_1,\dots,s_m)$），**反字典序同构（Colexicographic Isomorphism）** 建立 $[0, S) \cong [0, N)$ 的双射：

$$\text{colex}(x_1, \dots, x_m) = \sum_{i=1}^{m} \left(\prod_{j < i} s_j\right) x_i$$

$$\text{colex}^{-1}(x) = \left( \left\lfloor \frac{x}{s_1 \cdots s_{i-1}} \right\rfloor \bmod s_i \right)_{i=1}^{m}$$

由此，布局 $L = S : D$ 的 **坐标函数** 为 $X \mapsto D \cdot X$，而将其定义域统一为整数区间 $[0, \text{size}(L))$ 的 **布局函数（Layout Function）** 定义为复合映射：

$$\Phi_L = (D \cdot) \circ \text{colex}^{-1} : [0, \text{size}(L)) \longrightarrow \mathbb{Z}$$

例如对 $L = (5,3):(3,1)$，求 $\Phi_L(11)$：先经 $\text{colex}^{-1}(11) = (11 \bmod 5,\, \lfloor 11/5 \rfloor \bmod 3) = (1, 2)$，再做内积 $(3,1) \cdot (1,2) = 5$。正因为 $\Phi_L$ 的输入与输出均为整数，布局之间才具备定义函数复合的语义基础。

### 2. 六大核心布局代数运算

| 运算 | 记号 / API | 数学定义与性质 | 典型例示 |
|---|---|---|---|
| **拼接** | $(L, L')$ / `concatenation` | $(S, S') : (D, D')$ | $((2,2):(2,1),\, (3,5):(1,3)) = ((2,2),(3,5)):((2,1),(1,3))$ |
| **合并** | $\text{coal}(L)$ / `coalesce` | 展平后，凡满足 $s_i d_i = d_{i+1}$ 的相邻模态合并为 $(s_i s_{i+1}) : d_i$，不改变 $\Phi_L$ | $\text{coal}((2,3,2,3):(12,6,1,2)) = (2,3,6):(12,6,1)$ |
| **补集** | $\text{comp}(L, N)$ / `complement` | 满足 $(L, L')$ 紧致（双射到 $[0, N)$）且 $\text{size}(L)\cdot\text{size}(L') = N$ 的布局 $L'$ | $L=(3,7):(2,30), N=210 \Rightarrow L'=(2,5):(1,6)$ |
| **复合** | $B \circ A$ / `composition` | $B \circ A$ 的形状精化 $A$ 的形状，且 $\Phi_{B \circ A} = \Phi_B \circ \Phi_A$ | $(12,4):(4,1) \circ (4,6):(6,1) = ((2,2),6):((24,1),4)$ |
| **逻辑除** | $A \oslash B$ / `logical_divide` | $A \oslash B = (A \circ B,\; A \circ B^c)$，其中 $B^c = \text{comp}(B, \text{size}(A))$；第 0 模态为瓦片内，第 1 模态为瓦片间 | $(6,8):(1,6) \oslash (2,4):(1,6) = ((2,4),(3,2)):((1,6),(2,24))$ |
| **逻辑积** | $A \otimes B$ / `logical_product` | $A \otimes B = (A,\; A^c \circ B)$，其中 $A^c = \text{comp}(A, \text{size}(A)\cdot\text{cosize}(B))$；按 $B$ 复制平铺 $A$ | $(3,3):(3,1) \otimes (2,2):(1,4) = ((3,3),(2,2)):((3,1),(9,36))$ |

在此基础上，CuTe 进一步派生出面向核函数工程的常用变体：
- **Blocked Product（块状积）与 Raked Product（交错积）**：对 $A \otimes B$ 的对应维度重排组合。Blocked Product 将同一瓦片元素紧邻放置（如每线程持有一块连续子矩阵），Raked Product 将不同瓦片的相同位置交错排布（如 Warp 内线程跨步交错读取以实现 Global Memory 合并访存）。
- **右逆与左逆（`right_inverse` / `left_inverse`）**：右逆 $L^{-1}_R$ 满足 $L \circ L^{-1}_R = \text{Id}$（将物理/目标偏移反映射到逻辑坐标，是 TV-Layout 推导与向量化重排的核心）；左逆 $L^{-1}_L$ 满足 $L^{-1}_L \circ L = \text{Id}$。

### 3. 可处理布局（Tractable Layouts）与 `Tuple` / `Nest` 范畴

并非所有布局都满足任意复合封闭性（例如 $L = (4,6):(1,5)$ 步长之间不存在整除链，或 $2\times 2$ 矩阵的 `0 1 / 3 2` 需 XOR Swizzle）。Colfax Research 界定了 **可处理布局（Tractable Layouts）**：凡可由标准列主序布局经以下四种操作得到的布局均为可处理布局：
1. 模态置换（Permuting modes，涵盖所有紧致布局）；
2. 删除模态（Removing modes，涵盖带填充的 Strided 布局，如 `(8,8):(1,16)`）；
3. 插入步长为 0 的模态（Inserting stride-0 modes，涵盖 Broadcast 布局，如 `(128,128):(1,0)`）；
4. 重新加括号（Reparenthesizing，涵盖嵌套层级布局）。

**范畴论建模**：构建范畴 **`Tuple`**（平铺）与 **`Nest`**（嵌套，对象写作带轮廓 $P$ 的嵌套元组 $S = (s_1,\dots,s_m)_P$）：
- 态射 $f : (s_1,\dots,s_m)_P \to (t_1,\dots,t_n)_Q$ 由映射 $\alpha : \{*, 1, \dots, m\} \to \{*, 1, \dots, n\}$ 给出，满足 $\alpha(*)=*$、非 $*$ 处单射，且 $\alpha(i)=j \implies s_i = t_j$（源自彩色 Operad 的算子范畴）。
- 每个 `Nest`-态射 $f$ 唯一编码一个布局 $L_f = S : D$，其中 $d_i = \prod_{k < \alpha(i)} t_k$（当 $\alpha(i) \neq *$），$d_i = 0$（当 $\alpha(i) = *$）。
- **对应定理（Correspondence Theorem）**：非退化可处理布局与标准型非退化 `Nest`-态射存在**一一对应**（紧致布局 $\leftrightarrow$ 置换；Strided 布局 $\leftrightarrow$ 插入；Broadcast 布局 $\leftrightarrow$ 投影）。
- **实现函子（Realization Functor）**：存在函子 $\text{Nest} \to \text{Set}$，将对象 $S \mapsto [0, \text{size}(S))$、态射 $f \mapsto \Phi_{L_f}$。因此只要态射可复合，立即保证 $L_{g \circ f} = L_g \circ L_f$；且 `coalesce`、`complement`、`concatenation`、`logical_divide`、`logical_product` 在范畴中均有纯粹的图论/组合对应。

### 4. 基于互精化的通用复合算法

给定任意可处理布局 $A$ 与 $B$，计算 $B \circ A$ 的严格算法步骤为：
1. 取 $A$ 与 $\text{coal}(B)$ 的标准 `Nest`-态射表示 $f : S \to T$ 和 $g : U \to V$；
2. 计算 $T$ 与 $U$ 的 **互精化（Mutual Refinement）** $(T', U')$（将公共维度按最小公倍数/公因子拆分对齐）；
3. 沿 $T' \to T$ **拉回（Pull back）** $f$ 得 $f' : S' \to T' \to U'$；
4. 沿 $U' \to U$ **前推（Push forward）** $g$ 得 $g' : U' \to V'$；
5. 直接拼接态射复合 $g' \circ f' : S' \to V'$，读出其编码布局 $C = L_{g' \circ f'} = B \circ A$。

例如对 $A=(6,6):(6,1)$ 与 $B=(12,3,6):(1,72,12)$：由于 $T=(6,6)$ 与 $U=(12,3,6)$ 的首部 $6\times 6=36$ 与 $12\times 3=36$ 需对齐，互精化为 $(6,2,3,6)$，拉回 $f$ 拆分第一个模态 $6 \to (2,3)$，最终一步复合得出 $B \circ A = ((2,3),6):((6,72),1)$。

---

## Lecture 86：CuTe DSL 入门——Python 中的 CUTLASS 4.0（Vicki Wang）

> **讲者**：Vicki Wang（NVIDIA，2025-12-06）<d-footnote>上游讲义：`upstream/lecture_086/cute_dsl_introduce.pdf`。</d-footnote>  
> **核心主题**：CUTLASS 4.0 Python 前端（`nvidia-cutlass-dsl`）、MLIR 编译提速 >100×、`@cute.jit` / `@cute.kernel`、`TensorSSA`、Blackwell（`sm_100` / `tcgen05`）块缩放 NVFP4 GEMM 全流程（TMA / S2T / MMA / T2R / Warp Specialization）、`@cute.struct`、`TensorMapManager` 动态更新与内联 PTX。

### 1. 为什么推出 CuTe DSL？告别 C++ 模板编译噩梦

尽管 C++ CUTLASS 3.x 能达到硬件光速性能（SOL），但重度 C++ 模板带来了严重的工程摩擦：编译期元编程心智负担极高、报错信息冗长、单次编译耗时极长（阻碍大规模 JIT 与自动调优）、且必须编写繁琐的 Python/PyTorch 绑定并强依赖 `nvcc`。

**CUTLASS 4.0 CuTe DSL**（`pip install nvidia-cutlass-dsl`）将 CuTe 的底层张量编程模型与 Tensor Core/TMA/TMEM 完整控制力直接带入 Python，经由 **CuTeIR / MLIR** 后端直接降级为 PTX/CUBIN：
- **性能无损**：在 $8\text{K} \times 8\text{K} \times 8\text{K}$ GEMM 上达到与 C++ CUTLASS 一致的峰值性能；
- **编译提速 >100×**：摆脱 C++ 模板实例化爆炸，支持秒级迭代与大规模 JIT 缓存；
- **Day-0 硬件特性支持**：第一时间开放 Blackwell（`sm_100`）`tcgen05`、Tensor Memory（TMEM）、NVFP4/MXFP4 块缩放矩阵乘与 PDL（Programmatic Dependent Launch）。

### 2. `@cute.jit`、`@cute.kernel` 与 AST 控制流降级

```python
import cutlass
import cutlass.cute as cute

@cute.kernel
def kernel():
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        cute.print_("Hello world")

@cute.jit
def host():
    kernel().launch(grid=(1, 1, 1), block=(32, 1, 1))

host()
```

- **调用关系矩阵**：普通 Python 函数可调用 `@cute.jit`（触发 DSL 运行时），不可直接调用 `@cute.kernel`；`@cute.jit` 调用 `@cute.kernel` 触发 GPU 核函数启动；`@cute.jit` 或 `@cute.kernel` 内部调用另一个 `@cute.jit` 或普通 Python 函数均在编译期追踪并内联；`@cute.kernel` 内不可嵌套启动另一个 `@cute.kernel`。
- **AST 控制流重写**：CuTe DSL 遍历 Python AST，区分编译期静态求值与运行时 MLIR SCF（Structured Control Flow）节点生成：
  - 静态求值：`if cutlass.constexpr(...)`、`while cutlass.constexpr(...)`、`for i in cutlass.range_constexpr(...)`；
  - 动态 IR 生成：`if pred`、`while pred`、`for i in range(...)` 以及支持高级展开与软件流水线控制的 `for i in cutlass.range(n, unroll_full=True)`。
- **静态参数与动态参数**：默认参数按动态运行时参数编译进 JIT 签名；标注 `cutlass.Constexpr` 的参数（如 Dual GEMM 中传入 SwiGLU 激活函数 `epilogue_op: cutlass.Constexpr = lambda x: x * (1.0 / (1.0 + cute.math.exp(-x, fastmath=True)))`）则在编译期静态特化并零开销融合。

### 3. `Tensor` vs `TensorSSA` 与变量命名规范

- **`cute.Tensor`**：迭代器与布局的复合视图（可指向 GMEM、SMEM、RMEM 或 TMEM）。
- **`TensorSSA`**：面向线程局部寄存器数据的**不可变值语义向量类型**，支持嵌套 CuTe 形状、向量化加载/存储与运算符重载。例如加载 NVFP4 寄存器向量并转为 FP32 计算：
  ```python
  a_val_nvfp4 = tAgA.load()                  # vector<64xf4E2M1FN>
  a_val = a_val_nvfp4.to(cutlass.Float32)    # vector<64xf32>
  tArA.store(a_val)
  ```
- **标准 CuTe 命名约定 `tXaY`**：表示用分区模式 `tX` 对存储空间 `a` 中的张量 `Y` 做分区，其中 `a` 取值：`r`（Register）、`g`（GMEM）、`s`（SMEM）、`c`（Coordinate）、`p`（Predicate）、`t`（TMEM）。例如 `tCgA` 表示按 `tC`（MMA 分区）切分全局内存张量 `gA`。

### 4. Blackwell（`sm_100`）块缩放 NVFP4 GEMM 完整流水线

Lecture 86 完整剖析了 Blackwell 架构上五段式块缩放 GEMM 的 CuTe DSL 实现：

1. **TMA Load（GMEM $\to$ SMEM）**：在 `@cute.jit` 主机侧用 `cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), a_tensor, a_smem_layout, mma_tiler_mnk, tiled_mma)` 构建 TMA 原子与坐标张量；设备侧经 `local_tile` $\to$ `thr_mma.partition_A` $\to$ `cpasync.tma_partition` 分区，在 `k_tile` 循环中调用 `cute.copy(tma_atom_a, tAgA[(None, k_tile)], tAsA[(None, ab_empty.index)], tma_bar_ptr=ab_empty.barrier)`。
2. **S2T Copy（SMEM $\to$ TMEM）**：将块缩放因子 `scaleA`/`scaleB` 从共享内存异步搬运到 Blackwell 专用的 **Tensor Memory（TMEM）**。
3. **Tensor Core 异步矩阵乘（UMMA）**：构造 `tcgen05.MmaMXF4NVF4Op(sf_dtype, (128,128,64), CtaGroup.ONE, OperandSource.SMEM)`，用 `make_fragment_A/B/C` 创建 SMEM/TMEM 操作数描述符，在 `kblock` 展开循环中通过 `tiled_mma.set(tcgen05.Field.SFA/SFB, ...)` 更新缩放因子迭代器并执行 `cute.gemm(tiled_mma, tCtAcc, tCrA[k], tCrB[k], tCtAcc)`（首轮设 `ACCUMULATE=False`，后续设 `True`）。
4. **T2R Copy（TMEM $\to$ RMEM）与写回 GMEM**：T2R 为 SIMT 线程级指令，先按线程切片分区 TMEM 与寄存器碎片，调用 `cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)`，在寄存器内用 `TensorSSA` 执行 Epilogue 融合（如 Dual GEMM 的 SwiGLU），再通过 `cute.copy(simt_atom, tTR_rC, tTR_gC)` 写回全局内存。
5. **`@cute.struct`、`SmemAllocator` 与 Warp-Specialized 异步流水线**：
   - 使用 `@cute.struct` 定义精确字节偏移与对齐的共享内存结构体（存放 `ab_mbar_ptr`、`acc_mbar_ptr`、`tmem_holding_buf`），配合 `SmemAllocator().allocate_tensor(..., byte_alignment=128, swizzle=...)` 分配带 Swizzle 的张量。
   - 使用 `pipeline.PipelineTmaUmma` 衔接 TMA 生产者与 UMMA 消费者，使用 `pipeline.PipelineUmmaAsync` 衔接 UMMA 与 Epilogue 消费者（`acquire_and_advance()` / `wait_and_advance()` / `release()` / `commit()`），实现全异步并发重叠。

### 5. Grouped GEMM 动态 TMA、编译缓存、调试与内联 PTX

- **Grouped GEMM 运行时更新 TMA 描述符（`TensorMapManager` 四步法）**：由于各 CTA 在设备端动态决定处理哪一组矩阵，需：(1) 每 CTA 获取自身 GMEM tensormap 指针；(2) 将带占位符的 tensormap 从常量内存拷入 SMEM；(3) 用真实 `globalAddress`、`globalDim`、`globalStrides` 原地更新并写回全局 tensormap 空间；(4) 发起内存栅栏确保更新对 TMA 引擎可见。
- **编译缓存**：以静态超参（如 group sizes）为键缓存编译好的 CUBIN，编译阶段可传 `nullptr` 占位，执行时再传入真实张量指针。
- **调试与内联 PTX**：`print` 仅打印编译期静态值，`cute.printf` 打印运行时动态值，`cute.print_tensor` 支持 FP16/FP32/FP64 张量转储；环境变量 `CUTE_DSL_KEEP_IR=1`、`CUTE_DSL_KEEP_PTX=1`、`CUTE_DSL_KEEP_CUBIN=1` 与 `lineinfo` 支持在 Nsight Compute 中做 Python 源码到 SASS 的逐行关联。当 wheel 尚未暴露特定硬件指令时，可通过 `llvm.inline_asm` 嵌入 PTX（如 HSTU Attention 中调用 `tanh.approx.f32 $0, $1;` 实现快速 Sigmoid）。

---

## Lecture 114：PyCuTe——算法级布局分析、抽象步长与 $\mathbb{F}_2$ Swizzle（Cris Cecka）

> **讲者**：Cris Cecka（NVIDIA，2026-09-04）<d-footnote>上游讲义：`upstream/lecture_114/GPUMODE_114_PyCuTe.pdf`；仓库：`https://github.com/NVlabs/CuTe`；论文：arXiv:2603.02298。</d-footnote>  
> **核心主题**：纯 Python 参考实现 PyCuTe、Agent 时代的元编程与编译器分工、COPY 四阶段代数推导、隐式卷积（`im2col` 视图）、坐标步长与符号步长、PISL/PDSL 与 $\mathbb{F}_2$ 步长统一 Swizzle 理论。

### 1. PyCuTe 定位与 Agent 时代的软件栈演进

`NVlabs/CuTe`（PyCuTe）是 CuTe 布局代数的纯 Python 参考实现，专注于 COPY/GEMM 布局分析、SMEM 布局求解器与瓦片级元编程。因为 CuTeDSL 是追踪式编译器（Tracing Compiler），PyCuTe 可**零修改直接接入 CuTeDSL** 作为编译期元编程工具（不产生多余 IR，动态 `Int32` 保持符号化并降级为乘法，静态 `Constexpr` 直接常量折叠）；而对于 AST 编译器 `cuda.lang`，则需显式标注追踪期与编译期边界。

Lecture 114 提出面向 AI Agent 时代的分工哲学（**"Compiler knobs and hints are NOT a Programming Model"**）：
- **AI Agents**：负责底层优化搜索与代码生成；
- **元程序（Metaprograms，如 PyCuTe）**：提供局部、透明、可静态验证的结构化抽象与算法范式；
- **编译器（Compilers）**：放弃脆弱的手工启发式旋钮，演进为向 Agent 与人类提供确定性正确性验证、全局分析与反馈闭环的验证平台（Harness）。

### 2. COPY 深度剖析：用布局代数自动推导最优拷贝置换

任意拷贝 `dst_ptr[L_D(i)] = src_ptr[L_S(i)]` 在施加任意双射置换 $P : \mathbb{Z} \to \mathbb{Z}$ 后语义完全等价：

$$\text{dst\_ptr}[(L_D \circ P)(j)] = \text{src\_ptr}[(L_S \circ P)(j)]$$

理想情况是找到置换 $P$ 使 $L_S \circ P = \text{Id}$ 或 $L_D \circ P = \text{Id}$（即 $P = L_S^{-1}$ 或 $P = L_D^{-1}$），将任意多维张量拷贝化归为连续向量化 `array_copy`。PyCuTe 展示了一套**四阶段保正确性代数流水线**（每阶段对 `Src` 和 `Dst` 施加同一置换并建立一条不变量）：

1. **Stage 1：最大公共定义域（Greatest Common Domain, GCD）**：对如 `(5,7)` 与 `(7,5)` 这样互质形状无法直接共享非平凡瓦片，先求两布局共同兼容的最大子形状，将两边同除以 GCD 分裂为 `(Compat, Incompat)`。
2. **Stage 2：零空间消除与 WAW 检测（Nullspace Elimination）**：`nullspace(L)` 是所有映射到偏移 0 的坐标子布局（stride-0 广播维）。将兼容模态除以 `dst` 的零空间：
   - 若 `DstNull = 5:0` 且 `SrcNull = 5:0`，表示同一源值重复写入同一目标位置，安全消除冗余写；
   - 若 `DstNull = 5:0` 但 `SrcNull = 5:X`（$X \neq 0$），则静态捕获 **Write-After-Write（WAW）数据竞争**并拒绝该非法拷贝！
3. **Stage 3：向量化（Vectorization）**：以 `right_inverse(L)` 作用于两边，将连续元素提取至最内层，寻找源与目标共同满足 `N:1` 连续步长的最大向量宽度 $V$（对齐到硬件指令宽度，如 128-bit）。
4. **Stage 4：分发与并行化（Dispatch）**：经 Stage 3 后张量形如 `(V:1, Rest)`，Mode-0 对应单条向量指令，Mode-1 对应相互独立的指令调度维度——可直接切分给多线程，自动生成 `cooperative_copy`。

### 3. `EinFold`、`EinSum` 与隐式卷积（Implicit GEMM）

PyCuTe 提供 `EinFold`（广义转置，支持模态置换、分组、解组、复制与删除）与 `EinSum`。对于卷积（CONV），显式物化 `im2col` 矩阵会消耗巨量显存与带宽；在 CuTe 中，**`im2col` 本质上只是一个 Layout 变换**（支持空洞卷积 dilation 步进模板、遍历步幅 traversal stride，以及通过越界访问器 `Pred(N,H,W,C)` 处理 padding）：

$$\text{Ptr} \circ [\text{Offset} \leftarrow (N,H,W,C)] \circ \text{Pred}(N,H,W,C) \circ [(n,h,w,c) \leftarrow (M,K)]$$

因此 **Implicit GEMM 只是视图的变换，而非算法的改变**——原本为 GEMM 设计的全部平铺、置换与切片代数均直接适用。

### 4. 抽象步长（Abstracted Strides）：坐标步长与符号步长

只要一个步长标量类型 `StrideScalar` 支持与整数相乘（`*`）及同类型相加（`+`），整个 CuTe 代数即可无缝泛化：
- **符号步长（`sympy.Expr`）**：动态维度自动保留符号表达式，如 `L = Layout((4,8), (1, m))` $\Rightarrow$ `L(2,3) = 3*m + 2`。
- **坐标步长（Coordinate Strides，如 `1@0`, `2@1`）**：输出多维坐标而非标量整数，从而让 **Shape 本身被统一为一种特殊的 Coordinate Layout**（`idx2crd` 即坐标布局求值）。这补全了 Tiler 与 TVLayout 的代数闭环（例如 `TVLayout = ((4,8),2):((2@1,1@0),1@1)` 直接映射到二维坐标），并天然服务于边界谓词（对 `identity_tensor` 做同构分区）以及直接消费多维坐标的 TMA 指令。

### 5. Swizzle 完整演进：PISL、PDSL 与 $\mathbb{F}_2$ 步长

| 阶段 | 数学形式 | 机制与优缺点 |
|---|---|---|
| **PISL**（位置无关 Swizzle） | $\text{Pointer} \circ (\text{Swizzle}\langle B,M,S\rangle \circ \text{Offset} \circ \text{Layout})$ | 在偏移上做异或混合，保留左侧平铺/切片，但一般求逆与右复合需特殊处理 |
| **PDSL**（位置相关 Swizzle） | $(\text{Swizzle}\langle B,M,S\rangle \circ \text{Pointer}) \circ \text{Layout}$ | 贴合 Hopper TMA/WGMMA 对物理地址本身做 Swizzle 的硬件行为；要求指针足够对齐才与 PISL 等价 |
| **$\mathbb{F}_2$ 步长（最新统一理论）** | 直接在普通 `Layout` 中采用 $\mathbb{F}_2$ 步长（加法为按位异或 $\oplus$） | **无需 `Swizzle<B,M,S>` 与 `ComposedLayout` 特例！** 整个映射等价于 $\mathbb{F}_2$ 上的矩阵乘（即文献中的 BCP / BMMC），2 的幂尺寸下与 Triton **Linear Layouts** 同构；`coalesce` 自动成立，求逆即 $\mathbb{F}_2$ 矩阵求逆！ |

在表达力（Scope）与代数封闭性（Closure）的光谱上，布局集合逐层扩张：平铺步长 $\subset$ 层级整数步长 $\subset$ 坐标步长 / 层级 $\mathbb{F}_2$ 步长（Linear Layouts）$\subset$ 通用 `ComposedLayout`（可表达任意函数，但一般放弃补集与求逆，保留左除平铺、置换与切片）。

---

## Lecture 125：在 Lean 4 中形式化 PTX（Tensor Company）

> **讲者**：Tensor Company<d-footnote>上游讲义：`upstream/lecture_125/Formalizing_PTX_in_Lean.pdf`；相关论文：`arxiv.org/abs/2611.04447`，工程博客：`sf-tensor.com/engineering/formalizing-ptx`。</d-footnote>  
> **核心主题**：面向 AI Agent 核函数生成的机器检查证明、为何选择 PTX、结构化子集验证器在 Megakernel/MoE 上的失效、PTX 弱内存模型公理化、Oracle 语义、异步指令（TMA/WGMMA/Shuffle）建模、Lean 4 实战结果与未定义行为（UB）/ No-Thin-Air 开放难题。

### 1. 动机：当 AI Agent 编写核函数，谁来保证正确性？

传统单元测试只能覆盖有限个输入与极少数线程调度顺序；而基于 **Lean 4** 的形式化证明可以覆盖**所有满足前置条件的输入与所有硬件允许的并发调度**。其可信计算基（Trusted Computing Base, TCB）极小：
- **必须信任**：数学规范（Specification）、PTX 语义模型 + 打印器、Lean 4 核心类型检查器；
- **无需信任**：由人类或 LLM 生成的庞大证明脚本——只要通过 Lean 内核验证，正确性即获数学保证。

**为何选择 PTX 作为验证层级？** CUDA C++、Triton、CuTe DSL 均先编译到 PTX，再由 `ptxas` 生成 SASS。PTX 是 NVIDIA 完整公开文档化的**最低层级**——形式化这一层，即可统一覆盖其上所有核函数编程语言。

### 2. GPU 验证十年演进与"结构化子集"的局限

- **2012 年代（无竞争验证）**：`GPUVerify`、`Faial` 在 CUDA/OpenCL 源码级证明数据竞争自由（Race-freedom）。
- **2025–2026（结构化等价验证）**：`Volta`、`Sentryward` 在 PTX 级采用"限制为结构化核函数 $\to$ 证明无竞争 $\to$ 符号执行单一调度"的范式（无竞争意味着所有调度输出一致）。
- **结构化子集在现代核函数中崩溃的场景**：
  - **Megakernels（持久巨核）**：全局任务队列通过 `atom.add` 动态弹栈分配工作项，哪个 CTA 执行哪项任务在运行时决定；
  - **Acquire-Release 标志位自旋**：线程等待另一线程释放标志位；
  - **MoE（混合专家模型）**：路由结果决定动态循环边界；
  - **异步操作与弱内存**：`cp.async`、TMA、`mbarrier`、通用原子操作与跨代理内存栅栏。

因此 Lecture 125 提出核心路线：**不要限制核函数形态，而是完整形式化底层机器（Formalize the machine）**。

### 3. 公理化 PTX 弱内存模型（Axiomatic Weak Memory Model）

朴素的小步交错语义（Nondeterministic Small-Step Semantics）无法正确建模 PTX，因为：(1) 写操作因缓存层次未必立即可见；(2) `ptxas` 可在单线程内重排无依赖访存。经典 **Store Buffering** 反例展示了 PTX 的弱内存本质：

```ptx
// 初始 [x] = 0, [y] = 0
// Thread 0              // Thread 1
st.relaxed [x], 1;       st.relaxed [y], 1;
ld.relaxed %r0, [y];     ld.relaxed %r1, [x];
// 任意顺序交错都不可能得到 (%r0, %r1) = (0, 0)，但 PTX 弱内存模型允许 (0, 0)！
```

PTX 内存模型通过候选执行图上的事件关系与公理判定一次执行是否合法：
- **核心二元关系**：
  - `po`（Program Order）：同一线程内的程序顺序；
  - `co`（Coherence Order）：对同一地址所有写操作的全序（覆写顺序）；
  - `sw`（Synchronizes-With）：由 `bar.sync`、Acquire-Release 等建立的跨线程同步边，与 `po` 复合生成**因果序（Causality）**；
  - `rf`（Reads-From）：某读事件读取了哪次写事件的值；
  - `fr`（From-Reads）：读事件看到了比某写事件更旧的值（$R \xrightarrow{\text{fr}} W' \iff \exists W,\, W \xrightarrow{\text{rf}} R \land W \xrightarrow{\text{co}} W'$）。
- **六大公理**：
  1. **Coherence（一致性）**：同一地址的写序保持一致；
  2. **SC-per-location**：单个地址单独观察符合顺序一致性；
  3. **Causality（因果性）**：不能读到比已因果可见写更旧的值（借此反证 `st [x],1; bar.sync; ld r,[x]` 必得 `r = 1`）；
  4. **Atomicity（原子性）**：RMW（Read-Modify-Write）中间不可插入其他写；
  5. **Fence-SC**：强栅栏 `fence.sc` 全局全序；
  6. **No-Thin-Air（无凭空产生）**：值必须有真实来源，依赖与读边不得构成循环。
- **内存代理（Proxies）与异步扩展**：每个内存事件携带代理标签（`generic`、`async`、`tensormap`），跨代理因果可见必须经过 **Proxy Fence**；`cp.async` 与 TMA 的源读/目标写不在发起线程的 `po` 中，需通过完成等待接入因果链；`wgmma.mma_async` 仅在满足 ISA 同步前提时输出 $A\cdot B + C$，否则输出任意无约束 Oracle 值；Warp Shuffle 通过匹配同 Warp 伙伴通道的输入与 Oracle 输出建模。

### 4. Oracle 语义与过近似可靠性（Soundness by Over-Approximation）

由于弱内存模型是"事后（after-the-fact）"对完整事件图做公理校验，但动态加载值又决定控制流与后续发射的事件，存在鸡生蛋循环。该工作沿用 Batty et al.（POPL 2011）的 **Oracle 语义**：
1. 为每个线程配备一个预言机 $o(k)$（对每次 `ld` / 原子操作返回一个猜测值），使单线程退化为完全确定性的顺序解释器，状态为 `(pc, registers, k)`；
2. 收集所有线程发射的事件后，检查是否存在满足全部内存模型公理且每个猜测值都等于对应 `rf` 写入值的关系 `(rf, co, sw)`——满足则保留为合法执行，否则丢弃；
3. 在核函数全部线程结束后追加一个合成观察者读事件 $R_{\text{obs}}$（所有线程终点 `sw` 到 kernel end 再到 $R_{\text{obs}}$）以严格定义最终内存状态；
4. 证明核心定理：对所有满足前置条件的启动配置与所有一致、完整的执行，最终内存严格等于数学规范。若模型比真实 PTX 稍微宽松（**过近似**），在更宽模型下成立的正确性证明对真实硬件必然可靠。

### 5. Lean 4 实战验证成果与开放挑战

团队已在 Lean 4 中对多类生产级 PTX 核函数完成了端到端正确性证明（含多核流水线，如 MoE 的 `routing → experts → combine` 将上一核函数观察输出接为下一核函数初始内存）：

| 已验证 PTX 核函数 | Lean 4 证明代码量 | 覆盖特性 |
|---|---|---|
| **Hopper Matmul（TMA + WGMMA）** | 16,973 行 | 异步 TMA、Proxy Fence、WGMMA、Warp 协同 |
| **Mixture of Experts（3 核流水线）** | 多核联合证明 | 路由动态循环边界、跨核状态衔接 |
| **Ampere Tiled Matmul** | 生产级分块矩阵乘 | 共享内存分块、屏障同步 |
| **FlashAttention** | 2,045 行 | 在线 Softmax 数值流与块级归约 |
| **Scalar Matmul** | 1,923 行 | 基础二维网格访存与累加 |
| **Elementwise** | 1,077 行 | 标量/向量逐元素核函数 |
| **Megakernel** | 876 行 | 动态原子任务队列与非结构化调度 |

**两大仍开放的理论难题**：
1. **No-Thin-Air 与 `ptxas` 语义优化的冲突**：在 PTX 中若线程 0 计算 `ld %r1, [x]; mul %r2, %r1, 0; st [y], %r2`，纸面上存在语法数据依赖环，但 `ptxas` 会识别 `%r2` 恒为 0 并将 `st [y], 0` 提前，从而打破循环。
2. **未定义行为（UB，如非对齐 `ld.global.u32`）与编译器重排**：若线程 0 为 `r1 = load x; if r1 == 1: UB; store y, 1`，而线程 1 为 `r2 = load y; store x, r2`，在 `.relaxed.gpu` 下 `ptxas` 可把无依赖的 `store y, 1` 提到 `if` 之前，使原本看似不可达的 UB 突然触发！这导致传统基于"执行前缀（Prefix）"的 UB 排除推理在 PTX 层失效。
3. **展望（Hope: SASS）**：由于 GPU 实际执行 SASS 时不进行推测执行且按序发射（重排已由 `ptxas` 完成），语法依赖成为真实硬件依赖，前缀推理重新成立——未来的 UB 自由证明很可能需要下沉到 SASS 层，并向 AMD、TPU、Trainium 等加速器扩展。
