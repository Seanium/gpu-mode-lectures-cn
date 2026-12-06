GPU 性能工程的本质，是在给定晶体管功耗与片外 HBM 带宽约束下，通过**数据布局变换、片上存储分级复用（Register File / Shared Memory / TMEM）、异步流水线调度与低比特数值表示**，将算子从内存带宽墙（Memory-Bound）推向张量核心算力屋顶（Compute-Bound）。本精学版总览将 GPU MODE 全部 **36 讲独立双版本页面**按六大技术领域与垂直硬件栈重组，帮助你快速建立系统化知识图谱并定位目标讲次。

<div data-widget="gm-lecture-index"></div>

## GPU MODE 36 讲垂直软硬件全栈架构图

以下架构图展示全部 36 讲如何自底向上贯穿从 PTX/SASS 指令级微架构到多卡分布式推理与模块化 MoE 的完整计算栈：

```text
+------------------------------------------------------------------------------+
| L5 · 分布式训练、MoE 架构与高吞吐推理系统                                      |
|   L17 NCCL 集合通信  |  L78 Iris 多卡对称内存  |  L13 Ring Attention          |
|   L35 SGLang 推理引擎 |  L72 StreamingLLM     |  L71 FlexOlmo 模块化 MoE     |
+------------------------------------------------------------------------------+
| L4 · 编译器、算子融合、超大核与现代 Tile DSL                                   |
|   L14 Triton 实战  |  L18 TorchInductor 融合  |  L29 Triton MLIR 编译栈      |
|   L75 ThunderKittens  |  L79 Mirage (MPK) 超大核  |  L104 Gluon 底层方言     |
+------------------------------------------------------------------------------+
| L3 · 关键算子算法与片上分块流水线（Attention / GEMM / Reduction）              |
|   L05 分块 Matmul  |  L09 并行归约与非确定性                                  |
|   L12 手写 FlashAttention  |  L36 FlashAttention-3 (TMA+WGMMA)  |  L74 PaTH  |
+------------------------------------------------------------------------------+
| L2 · 数值格式、低比特量化、硬件稀疏与跨平台后端                                 |
|   L84 AI 数值学  |  L11 2:4 稀疏  |  L30 量化训练  |  L33 BitBLAS 异构位宽    |
|   L42 Turing INT8  |  L38 ARM CPU 低比特  |  L25 AMD CK  |  L31 Apple Metal  |
+------------------------------------------------------------------------------+
| L1 · 执行模型、性能剖析与 CuTe 张量布局代数                                    |
|   L01 Profiler/PyTorch  |  L02 PMPP Ch.1-3  |  L03 Python→CUDA  |  L04 SM/存储|
|   L08 性能优化清单  |  L57 CuTe 核心  |  L86 CuTeDSL  |  L103 范畴论 | L114 PyCuTe|
+------------------------------------------------------------------------------+
| L0 · 机器码微架构与形式化验证底座                                              |
|   L37 SASS 汇编与微架构控制码（Stall/Yield/Bank）  |  L125 Lean 4 形式化 PTX  |
+------------------------------------------------------------------------------+
```

<div class="callout" markdown="1">
**贯穿全课程的第一性原理：Roofline 与存储层级收敛**
从 `L04`/`L08` 的基础合并访存与共享内存 Tiling，到 `L12`/`L36` 将 Attention 的 $O(N^2)$ HBM 读写压缩为片上 SRAM Online Softmax，再到 `L79` Mirage 将整张 LLM 融合进单个持久化 Mega Kernel 以消除核间 Global Memory 落盘——所有前沿优化本质上都在做同一件事：**提高算术强度（Arithmetic Intensity, $\text{FLOPs}/\text{Byte}$），并用硬件异步原语（`cp.async`、TMA、Warp Specialization、计算通信重叠）彻底掩盖访存与通信延迟。**
</div>

---

## 六大专题全景导图与逐讲索引

### 01 · CUDA 基础与性能调优（7 讲）

**核心解决的问题**：建立 SIMT 执行模型、SM 资源受限占用率（Occupancy）、Global Memory 合并访存（Coalescing）、Shared Memory Bank 冲突与并行归约非确定性的量化分析方法。

| 讲次与直达链接 | 主讲人 | 关键硬件原语与工程瓶颈 |
| :--- | :--- | :--- |
| [L01 Profiling 与 PyTorch CUDA 集成](lecture-001/) | Mark Saroufim | `load_inline`、PyTorch Profiler、`ncu`/`nsys` 瓶颈定位、CUDA/Triton/Numba PTX 对比 |
| [L02 PMPP 第 1–3 章核心回顾](lecture-002/) | Andreas Koepf | Host/Device 异构内存、Grid/Block/Thread 坐标映射、2D 图像灰度与均值滤波 |
| [L03 从 Python 入门 CUDA 编程](lecture-003/) | Jeremy Howard | Python → Numba → C++ → CUDA 渐进演进、手写基础矩阵乘法与边界保护 |
| [L04 GPU 计算与内存架构导论](lecture-004/) | Thomas Viehmann | SM 调度与 Warp 零开销切换、寄存器/SMEM 资源预算、算术强度与 Roofline 模型 |
| [L05 Python 程序员的 CUDA 进阶（Matmul）](lecture-005/) | Jeremy Howard | Naive GEMM → Shared Memory Tiling → Bank 冲突分析与访存带宽提升 |
| [L08 CUDA 性能优化清单](lecture-008/) | Mark Saroufim | Coalescing、Tiling、Thread Coarsening、Warp Divergence、Occupancy 与 Privatization |
| [L09 GPU 并行归约与数值非确定性](lecture-009/) | Mark Saroufim | 树形归约、控制分歧消除、分段/多流归约及浮点加法不可结合性导致的非确定性 |

### 02 · 注意力与长序列核函数（5 讲）

**核心解决的问题**：打破标准 Self-Attention 的 $O(N^2)$ 显存占用与 HBM 访存瓶颈，将长上下文计算扩展至 Hopper 异步硬件流水线、多卡环形通信与线性/状态转移新架构。

| 讲次与直达链接 | 主讲人 | 关键硬件原语与工程瓶颈 |
| :--- | :--- | :--- |
| [L12 FlashAttention 原理与手写 CUDA](lecture-012/) | Thomas Viehmann | Online Softmax 递推推导、SRAM 分块前向源码、寄存器溢出（Register Spilling）诊断 |
| [L13 Ring Attention 超长序列分布式注意力](lecture-013/) | Andreas Koepf | 环形 KV 块异步传递、数值稳定 LogSumExp 跨块合并、序列长度与通信隐藏临界点 |
| [L36 CUTLASS 与 FlashAttention-3](lecture-036/) | Jay Shah | Hopper TMA 异步张量搬运、WGMMA 流水线、Warp Specialization、Ping-Pong 调度与 FP8 |
| [L72 StreamingLLM 与高效长上下文](lecture-072/) | Guangxuan Xiao | Attention Sink 机理、固定显存滚动 KV Cache、DuoAttention 与无限流式解码 |
| [L74 位置编码与 PaTH Attention](lecture-074/) | Songlin Yang | RoPE 表达局限、数据相关 Householder 状态转移、块并行分块算法与硬件友好实现 |

### 03 · Triton、融合算子与现代 DSL（6 讲）

**核心解决的问题**：在手写 CUDA/SASS 的极限性能与 Python 开发效率之间寻找帕累托前沿，理解从块级抽象到 MLIR 编译器 Pass、再到显式硬件控制方言（Gluon）与整图超大核（MPK）的演进路径。

| 讲次与直达链接 | 主讲人 | 关键硬件原语与工程瓶颈 |
| :--- | :--- | :--- |
| [L14 Practitioner's Guide to Triton](lecture-014/) | Umer Adil | 块级 SPMD 心智模型、2D 指针算术、L2 Cache Swizzling 提升复用与本地仿真调试 |
| [L18 融合算子与 `torch.compile`](lecture-018/) | Kapil Sharma | DLRM Index Hash 与 LoRA-MLP 算子融合、TorchInductor 生成代码与 Profiler 实测 |
| [L29 Triton 编译器内部原理](lecture-029/) | Kapil Sharma | Python AST → TTIR → TTGIR → LLVM IR → PTX/CUBIN 全链路 Pass 与分布式布局推导 |
| [L75 GPU 基础与 ThunderKittens](lecture-075/) | William Brandon & Simran Arora | 现代 GPU 吞吐利用率瓶颈、16×16 Tile-based CUDA C++ DSL（TK）抽象设计 |
| [L79 Mirage (MPK) 编译 LLM 为超大核](lecture-079/) | Mengdi Wu & Xinhao Cheng | 持久化单核执行图、消除核间启动/全局访存屏障、多级张量代数超优化 |
| [L104 Gluon 底层 Tile 编程方言](lecture-104/) | Peter Bell, Mario Lezcano & Keren Zhou | Triton 生态下的显式 Layout、TMA、WGMMA/`tcgen05`、TMEM 与 Warp Specialization |

### 04 · 稀疏、量化与数值学（6 讲）

**核心解决的问题**：通过降低每个权重与激活值的位宽（FP8 / INT8 / INT4 / MXFP4）及利用 2:4 硬件稀疏，成倍放大有效内存带宽与 Tensor Core 算力，同时控制舍入误差与梯度下溢风险。

| 讲次与直达链接 | 主讲人 | 关键硬件原语与工程瓶颈 |
| :--- | :--- | :--- |
| [L11 稀疏性与 2:4 硬件加速](lecture-011/) | Jesse Cai | 2:4 半结构化稀疏元数据压缩、Sparse Tensor Core 2× 吞吐与 PyTorch 集成 |
| [L30 低比特量化训练](lecture-030/) | Thien Tran | INT8/FP8 前向与反向量化 GEMM、动态缩放因子设计及训练收敛稳定性实战 |
| [L33 BitBLAS / Ladder 混合精度](lecture-033/) | Wang Lei | $W_A A_B$ 异构位宽 GEMM、`LOP3` 无分支位运算反量化、权重离线重排与跨平台生成 |
| [L38 ARM CPU 低比特量化内核](lecture-038/) | Scott Roy | ARM NEON / `SDOT` / `I8MM` 向量指令、4-bit 权重打包布局与 L1/L2 缓存分块 |
| [L42 Turing 8-Bit 整数矩阵乘法](lecture-042/) | Erik Schultheis | 纯 C++/CUDA 驱动 Turing Tensor Core（WMMA vs `dp4a`）、吞吐剖析与确定性验证 |
| [L84 AI 数值学（Numerics and AI）](lecture-084/) | Paulius Micikevicius | FP32/TF32/BF16/FP16/FP8（E4M3/E5M2）/MXFP4 指数尾数权衡、累加器精度与微块缩放 |

### 05 · SASS、CuTe 布局代数与形式化（6 讲）

**核心解决的问题**：打通 GPU 高性能内核最深层的三根支柱——SASS 机器码调度与寄存器 Bank、CuTe 坐标到物理偏移的统一布局代数、以及利用定理证明器对 PTX 语义进行严格形式化验证。

| 讲次与直达链接 | 主讲人 | 关键硬件原语与工程瓶颈 |
| :--- | :--- | :--- |
| [L37 SASS 汇编与 GPU 微架构](lecture-037/) | Arun Demeure | SASS 指令编码、控制码（Stall Count / Yield / Wait Barrier）、寄存器 Bank 冲突与双发射 |
| [L57 CuTe 核心概念与张量抽象](lecture-057/) | Cris Cecka | 层次化 Shape/Stride、`Layout` 函数映射、`local_tile`/`local_partition` 与 `TiledCopy`/`TiledMMA` |
| [L86 CuTeDSL 入门与竞赛实战](lecture-086/) | Vicki Wang | Python 编写 CUTLASS/CuTe 内核、TV-Layout 设计、TMA 异步搬运与 Blackwell 架构优化 |
| [L103 CuTe 布局代数与范畴论](lecture-103/) | Jack Carlisle & Jay Shah | Coalesce、Complement、Composition、Logical Product/Divide 的严格代数性质与范畴论语义 |
| [L114 PyCuTe 深度解析](lecture-114/) | Cris Cecka | Python 原生 CuTe 代数语义、动态/静态混合坐标推导、布局可视化与零开销元编程 |
| [L125 Lean 4 形式化验证 PTX](lecture-125/) | Ben & Tom Koska | 在 Lean 4 中形式化建模 PTX 指令、位向量与弱内存模型，机器证明 GPU 内核等价性 |

### 06 · 分布式通信、推理与跨平台（6 讲）

**核心解决的问题**：突破单卡显存与算力边界，构建多卡高带宽集合通信、单核计算通信融合、低延迟 LLM 推理调度引擎，并将高性能内核方法论迁移至 AMD CDNA 与 Apple Silicon 架构。

| 讲次与直达链接 | 主讲人 | 关键硬件原语与工程瓶颈 |
| :--- | :--- | :--- |
| [L17 GPU 集合通信与 NCCL](lecture-017/) | Dan Johnson | Ring/Tree AllReduce 带宽延迟建模、NVLink/PCIe 拓扑感知、PyTorch DDP 桶化重叠 |
| [L25 AMD ROCm Composable Kernel](lecture-025/) | Haocong Wang | AMD CDNA/MI300 MFMA 矩阵核心、CK 多维张量坐标描述符与通用融合算子框架 |
| [L31 Apple Metal 内核编程指南](lecture-031/) | Nikita Shulga | Apple Silicon 统一内存（UMA）、Threadgroup/Simdgroup 矩阵原语与 Metal GEMM 调优 |
| [L35 SGLang 性能优化实践](lecture-035/) | Yineng Zhang | RadixAttention KV 前缀树复用、零开销 CPU 异步调度、CUDA Graphs 与压缩 FSM 结构化输出 |
| [L71 FlexOlmo 灵活数据 MoE](lecture-071/) | Sewon Min | 数据隔离下的独立专家训练、免重训专家动态拼装/卸载、路由协调与合规推理 |
| [L78 Iris 多卡 Triton 对称内存](lecture-078/) | Muhammad Awad, Muhammad Osama & Brandon Potter | 对称堆（Symmetric Heap）与单边访存、单核内融合 GEMM + AllReduce 消除通信尾延迟 |

---

<div class="callout" markdown="1">
**按工程角色推荐的 4 条核心学习路径**
1. **GPU 内核与性能调优工程师**：`L01` → `L04` → `L05` → `L08` → `L09` → `L12` → `L37` → `L57` → `L36`
2. **AI 编译器与现代 DSL 开发者**：`L14` → `L18` → `L29` → `L75` → `L86` → `L104` → `L79` → `L103`
3. **大模型推理、量化与系统工程师**：`L84` → `L11` → `L30` → `L33` → `L72` → `L35` → `L17` → `L78`
4. **异构硬件与底层理论研究者**：`L25`（AMD） / `L31`（Metal） / `L38`（ARM） / `L42`（Turing） → `L103` → `L114` → `L125`
</div>

{% details 按目标硬件架构快速定位对应讲次（Hopper / Blackwell / Ampere / 跨平台） %}

| 目标硬件平台 / 架构特性 | 核心对应讲次 | 重点硬件机制 |
| :--- | :--- | :--- |
| **NVIDIA Hopper (H100/H200)** | [L36](lecture-036/) · [L57](lecture-057/) · [L75](lecture-075/) · [L104](lecture-104/) | TMA 异步张量拷贝、WGMMA 异步战团矩阵乘、Warp Specialization、FP8 块缩放 |
| **NVIDIA Blackwell (B200/GB200)** | [L84](lecture-084/) · [L86](lecture-086/) · [L104](lecture-104/) | `tcgen05`、Tensor Memory (TMEM)、MXFP4/FP8 微块缩放格式、CuTeDSL / Gluon |
| **NVIDIA Turing / Ampere (T4/A100)** | [L04](lecture-004/) · [L08](lecture-008/) · [L11](lecture-011/) · [L12](lecture-012/) · [L37](lecture-037/) · [L42](lecture-042/) | 2:4 Sparse Tensor Core、WMMA/`dp4a` INT8、Shared Memory 分块、SASS Stall/Bank 调优 |
| **多 GPU 集群（NVLink / InfiniBand）** | [L13](lecture-013/) · [L17](lecture-017/) · [L35](lecture-035/) · [L78](lecture-078/) | NCCL Ring/Tree AllReduce、Ring Attention、对称内存单核计算通信融合 |
| **非 NVIDIA 平台（AMD / Apple / ARM）** | [L25](lecture-025/) · [L31](lecture-031/) · [L33](lecture-033/) · [L38](lecture-038/) | AMD CDNA MFMA（CK）、Apple Silicon Simdgroup（Metal）、ARM NEON/SDOT/I8MM |

{% enddetails %}
