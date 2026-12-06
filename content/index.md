**GPU MODE** 是由全球一线 GPU 内核工程师、编译器作者与系统研究者共同发起的开源技术社区与系列公开课，聚焦从底层 GPU 微架构、CUDA/PTX/SASS、CuTe 布局代数、Triton 与现代 Tile DSL，到 FlashAttention、低比特量化、集合通信与大模型推理系统的全栈实践。

本站基于上游官方仓库 [gpu-mode/lectures](https://github.com/gpu-mode/lectures) 构建，完整覆盖仓库内包含原始课件、源码与 Notebook 的全部 **36 讲**，每一讲均提供独立成页的**完整讲义版**与**交互精学版**（共 74 页）；同时在文末附录完整保留上游 `README.md` 中的其余 **25 讲**外部幻灯片与公开课索引，确保零信息丢失。

- **社区交流**：[GPU MODE Discord 频道](https://discord.gg/gpumode)
- **视频归档**：[GPU MODE YouTube 频道](https://www.youtube.com/@GPUMODE)
- **核心配套教材**：*Programming Massively Parallel Processors: A Hands-on Approach*（简称 PMPP，[Amazon 链接](https://a.co/d/2S2fVzt)）
- **上游代码与课件仓库**：[github.com/gpu-mode/lectures](https://github.com/gpu-mode/lectures)

---

## 01 · CUDA 基础与性能调优（7 讲）

本专题以 PMPP 教材与 PyTorch 扩展开发为起点，建立 GPU 异构执行模型、访存层级、矩阵乘分块、性能剖析（Profiler / `ncu` / `nsys`）与并行归约的系统化工程能力。

| 讲次 | 独立讲义页 | 主讲人 | 课件内容与上游配套链接 |
| :--- | :--- | :--- | :--- |
| L01 | [Lecture 1: Profiling 与在 PyTorch 中集成 CUDA 内核](lecture-001/) | [Mark Saroufim](https://twitter.com/marksaroufim) | `load_inline`、PyTorch Profiler、`ncu`/`nsys`、Triton/Numba 与 PTX 对比（上游目录 `lecture_001`） |
| L02 | [Lecture 2: PMPP 第 1–3 章核心回顾](lecture-002/) | [Andreas Koepf](https://twitter.com/neurosp1ke) | 异构计算、网格/块/线程索引、向量加法、灰度图与均值滤波内核（`lecture_002/cuda_mode_lecture2.pptx` · [Google Slides](https://docs.google.com/presentation/d/1deqvEHdqEC4LHUpStO6z3TT77Dt84fNAvTIAxBJgDck/edit#slide=id.g2b1444253e5_1_75)） |
| L03 | [Lecture 3: 从 Python 入门 CUDA 编程](lecture-003/) | [Jeremy Howard](https://twitter.com/jeremyphoward) | 从零构建矩阵乘法与图像核，Python/Numba/C++/CUDA 渐进式实现（`lecture_003` · [Colab 版本](https://colab.research.google.com/drive/180uk6frvMBeT4tywhhYXmz3PJaCIA_uk?usp=sharing)） |
| L04 | [Lecture 4: GPU 计算与内存架构导论](lecture-004/) | [Thomas Viehmann](https://lernapparat.de/) | PMPP Ch.4–5、SM 调度、Warp 执行、Global/Shared Memory 与 Roofline 分析（上游目录 `lecture_004`） |
| L05 | [Lecture 5: Python 程序员的 CUDA 进阶实战（Matmul）](lecture-005/) | [Jeremy Howard](https://twitter.com/jeremyphoward) | 从 Naive GEMM 到 Shared Memory 分块、Bank 冲突规避与内核调优（上游目录 `lecture_005`） |
| L08 | [Lecture 8: CUDA 性能优化清单（Performance Checklist）](lecture-008/) | [Mark Saroufim](https://github.com/msaroufim) | Coalescing、Tiling、Thread Coarsening、Occupancy、Warp Divergence 与 Privatization（`lecture_008` · [Google Slides](https://docs.google.com/presentation/d/1cvVpf3ChFFiY4Kf25S4e4sPY6Y5uRUO-X-A4nJ7IhFE/edit?usp=sharing)） |
| L09 | [Lecture 9: GPU 并行归约（Reductions）与数值非确定性](lecture-009/) | [Mark Saroufim](https://github.com/msaroufim) | 树形归约、分支分歧消除、分段/多流归约、浮点精度敏感性与非确定性（`lecture_009` · [Google Slides](https://docs.google.com/presentation/d/1s8lRU8xuDn-R05p1aSP6P7T5kk9VYnDOCyN5bWKeg3U/edit?usp=drive_link)） |

---

## 02 · 注意力与长序列核函数（5 讲）

本专题围绕 Transformer 的核心算子瓶颈，从手写 FlashAttention CUDA 源码推进至 Ring Attention 分布式长上下文、Hopper 架构 FlashAttention-3、StreamingLLM 滚动 KV Cache 及 PaTH Attention。

| 讲次 | 独立讲义页 | 主讲人 | 课件内容与上游配套链接 |
| :--- | :--- | :--- | :--- |
| L12 | [Lecture 12: FlashAttention 原理与手写 CUDA 实现](lecture-012/) | [Thomas Viehmann](https://lernapparat.de/) | Online Softmax 分块推导、完整 CUDA 实现源码与寄存器溢出（Spilling）诊断（上游目录 `lecture_012`） |
| L13 | [Lecture 13: Ring Attention 与超长序列分布式注意力](lecture-013/) | [Andreas Koepf](https://twitter.com/neurosp1ke) | 环形 KV 通信隐藏、数值稳定 LogSumExp 合并与超长序列 FLOPS 缩放（`lecture_013/ring_attention.pptx`） |
| L36 | [Lecture 36: CUTLASS 与 FlashAttention-3（Hopper 架构）](lecture-036/) | [Jay Shah](https://research.colfax-intl.com/blog/) | Hopper TMA 异步搬运、WGMMA 流水线、Warp Specialization、Ping-Pong 调度与 FP8 块量化（上游目录 `lecture_036`） |
| L72 | [Lecture 72: StreamingLLM 与高效长上下文大模型建模](lecture-072/) | [Guangxuan Xiao](https://guangxuanx.com) | *[ScaleML Series]* Attention Sink 机制、滚动 KV Cache、DuoAttention 与无限流式推理（上游目录 `lecture_072`） |
| L74 | [Lecture 74: 位置编码演进与 PaTH Attention](lecture-074/) | [Songlin Yang](https://sustcsonglin.github.io) | *[ScaleML Series]* RoPE 局限、状态转移视角、Householder 反射变换、PaTH 块并行算法（上游目录 `lecture_074`） |

---

## 03 · Triton、融合算子与现代 DSL（6 讲）

本专题深入块级（Tile-based）GPU 编程范式与编译器栈：从 Triton 工程实战、TorchInductor 融合算子与 MLIR 编译内部机制，延伸至 ThunderKittens、Mirage 超大核（Mega Kernel）与具备显式硬件控制力的 Gluon。

| 讲次 | 独立讲义页 | 主讲人 | 课件内容与上游配套链接 |
| :--- | :--- | :--- | :--- |
| L14 | [Lecture 14: A Practitioner's Guide to Triton](lecture-014/) | [Umer Adil](https://twitter.com/UmerHAdil) | 2024-04-13 · CUDA 与 Triton 编程心智、2D Offset、L2 Cache Swizzling、调试器与 Matmul/Softmax（`lecture_014/A_Practitioners_Guide_to_Triton.ipynb`） |
| L18 | [Lecture 18: 融合算子（Fused Kernels）与 torch.compile 实战](lecture-018/) | [Kapil Sharma](https://www.kapilsharma.dev/) | DLRM Index Hash 优化、LoRA on MLP 融合、TorchInductor Triton 代码生成与 Profiler 对比（上游目录 `lecture_018`） |
| L29 | [Lecture 29: Triton Internals — 从 Python AST 到 MLIR 与 PTX](lecture-029/) | [Kapil Sharma](https://www.kapilsharma.dev/) | Python AST → TTIR → TTGIR → LLVM IR → PTX/CUBIN 全链路编译 Pass、布局推导与后端架构（上游目录 `lecture_029`） |
| L75 | [Lecture 75: GPU 编程基石与 ThunderKittens](lecture-075/) | William Brandon & [Simran Arora](https://arorasimran.com) | *[ScaleML Series]* 现代 GPU 吞吐瓶颈与 Tile-based CUDA C++ DSL（[Slides 1](https://docs.google.com/presentation/d/1ypi4IjEF36PUZGOJSaFxjNzk7BpO61TicdTBBf77oqc/) · 上游目录 `lecture_075`） |
| L79 | [Lecture 79: Mirage (MPK) — 将整张 LLM 编译为 Mega Kernel](lecture-079/) | Mengdi Wu, Xinhao Cheng | 持久化单核执行图、消除核间启动与访存屏障、多级张量代数超优化（上游目录 `lecture_079`） |
| L104 | [Lecture 104: Gluon — 具备底层硬件控制力的 Tile GPU 编程](lecture-104/) | Peter Bell, Mario Lezcano, Keren Zhou | 显式布局控制、TMA、WGMMA/`tcgen05`、TMEM 与 Warp Specialization（上游目录 `lecture_104`） |

---

## 04 · 稀疏、量化与数值学（6 讲）

本专题覆盖低比特数据格式、硬件稀疏与数值精度分析，包括 2:4 半结构化稀疏、INT8/FP8 量化训练、BitBLAS 异构位宽 GEMM、ARM CPU 低比特内核、Turing INT8 Tensor Core 编程与 AI 数值学体系。

| 讲次 | 独立讲义页 | 主讲人 | 课件内容与上游配套链接 |
| :--- | :--- | :--- | :--- |
| L11 | [Lecture 11: 深度学习中的稀疏性（Sparsity）与 2:4 硬件加速](lecture-011/) | [Jesse Cai](https://github.com/jcaip) | 2:4 半结构化稀疏 Tensor Core 编码、PyTorch `SemiStructuredSparseTensor` 与端到端压缩加速（`lecture_011/sparsity.pptx`） |
| L30 | [Lecture 30: 低比特量化训练（Quantized Training）](lecture-030/) | [Thien Tran](https://github.com/gau-nernst) | INT8/FP8 前反向量化矩阵乘、动态缩放因子、梯度数值稳定性与 PyTorch Notebook（上游目录 `lecture_030`） |
| L33 | [Lecture 33: BitBLAS / Ladder — 高效混合精度低比特深度学习计算](lecture-033/) | [Wang Lei](https://github.com/LeiWang1999) | $W_A A_B$ 异构位宽 GEMM、`LOP3` 快速反量化、布局变换与 NVIDIA/AMD 代码生成（上游目录 `lecture_033`） |
| L38 | [Lecture 38: ARM CPU 低比特量化核函数设计](lecture-038/) | [Scott Roy](https://github.com/metascroy) | ARM NEON / SDOT / I8MM 指令集、KleidiAI / TorchAO 4-bit 权重量化打包与缓存分块（上游目录 `lecture_038`） |
| L42 | [Lecture 42/43: Turing GPU 上的 8-Bit 整数矩阵乘法](lecture-042/) | Erik Schultheis | 不写内联汇编驱动 Tensor Core（WMMA vs `dp4a`）、确定性测试与指令吞吐剖析（注：上游 README 编号为 Lecture 43，课件位于 `lecture_042`） |
| L84 | [Lecture 84: AI 数值学（Numerics and AI）](lecture-084/) | Paulius Micikevicius | FP32/TF32/BF16/FP16/FP8（E4M3/E5M2）/MXFP4 编码、舍入误差、累加精度与缩放法则（上游目录 `lecture_084`） |

---

## 05 · SASS、CuTe 布局代数与形式化（6 讲）

本专题下探至 GPU 机器码微架构、张量布局的严格数学代数以及定理证明器验证：覆盖 SASS 指令调度、CuTe 核心抽象、CuTeDSL、Layout 代数与范畴论证明、PyCuTe 及基于 Lean 4 的 PTX 形式化语义。

| 讲次 | 独立讲义页 | 主讲人 | 课件内容与上游配套链接 |
| :--- | :--- | :--- | :--- |
| L37 | [Lecture 37: SASS 汇编与 GPU 微架构入门](lecture-037/) | [Arun Demeure](https://github.com/ademeure) | 指令编码、控制码（Stall/Yield/Barrier）、寄存器 Bank 冲突、双发射与 SASS 诊断（上游目录 `lecture_037`） |
| L57 | [Lecture 57: CuTe — Layout、Tensor、Copy/MMA Atoms 体系](lecture-057/) | Cris Cecka | 层次化 Shape/Stride、Tensor 分区（`local_tile`/`local_partition`）与 `TiledCopy`/`TiledMMA`（上游目录 `lecture_057`） |
| L86 | [Lecture 86: Introduction to CuTeDSL（Python 编写高性能 CUTLASS 内核）](lecture-086/) | Vicki Wang | CuTeDSL 编译流程、Layout/TV-Layout 编写、Async Copy/TMA 与 Blackwell 竞赛内核实践（上游目录 `lecture_086`） |
| L103 | [Lecture 103: CuTe Layout 代数基础与范畴论解释](lecture-103/) | Jack Carlisle & Jay Shah | Coalesce、Complement、Composition、Logical Product/Divide 的严格数学证明与范畴论解释（上游目录 `lecture_103`） |
| L114 | [Lecture 114: PyCuTe — Python 中的 CuTe 代数与原语](lecture-114/) | Cris Cecka | PyCuTe 语义模型、布局可视化推导、零开销元编程与动态/静态混合表达（上游目录 `lecture_114` · [NVlabs/CuTe](https://github.com/NVlabs/CuTe)） |
| L125 | [Lecture 125: Formalizing PTX in Lean — GPU 汇编的形式化验证](lecture-125/) | Ben & Tom Koska | 在 Lean 4 中建模 PTX 语义、位向量与内存模型，证明内核等价性与正确性（上游目录 `lecture_125`） |

---

## 06 · 分布式通信、推理与跨平台（6 讲）

本专题面向多卡集群与异构加速生态，涵盖 NCCL 集合通信、AMD ROCm Composable Kernel、Apple Metal 统一内存内核、SGLang 推理引擎、FlexOlmo 模块化 MoE 与 Iris 多 GPU 原生 Triton 编程。

| 讲次 | 独立讲义页 | 主讲人 | 课件内容与上游配套链接 |
| :--- | :--- | :--- | :--- |
| L17 | [Lecture 17: GPU 集合通信与 NCCL 底层原理](lecture-017/) | [Dan Johnson](https://physbam.stanford.edu/~dansj/) | Ring/Tree AllReduce 带宽延迟模型、NVLink/PCIe 拓扑、PyTorch DDP 桶化重叠与源码（上游目录 `lecture_017`） |
| L25 | [Lecture 25: AMD ROCm Composable Kernel (CK) 架构解析](lecture-025/) | Haocong Wang | CDNA/MI300 MFMA 矩阵核心、CK 张量坐标变换（Tensor Descriptor）与融合算子设计（`lecture_025/AMD_ROCm_Speaking_Composable_Kernel_July_20_2024.pdf`） |
| L31 | [Lecture 31: Beginner's Guide to Apple Metal Kernels](lecture-031/) | Nikita Shulga | Apple Silicon 统一内存、Threadgroup/Simdgroup 矩阵原语与 Metal GEMM 调优源码（上游目录 `lecture_031`） |
| L35 | [Lecture 35: SGLang 高性能 LLM 推理系统优化实践](lecture-035/) | [Yineng Zhang](https://linkedin.com/in/zhyncs) | RadixAttention 前缀复用、零开销 CPU 调度器、CUDA Graphs、压缩 FSM 与多卡优化（上游目录 `lecture_035` · [外部 PDF](https://github.com/zhyncs/lectures/blob/main/lecture_035/SGLang-Performance-Optimization-YinengZhang.pdf)） |
| L71 | [Lecture 71: FlexOlmo — 面向灵活数据授权的开放混合专家模型](lecture-071/) | [Sewon Min](https://www.sewonmin.com) | *[ScaleML Series]* 独立专家训练、免重训专家拼装与移除、路由协调与数据合规缩放（上游目录 `lecture_071`） |
| L78 | [Lecture 78: Iris — 用 Triton 实现原生多 GPU 对称内存编程](lecture-078/) | Muhammad Awad, Muhammad Osama & Brandon Potter | 单核计算通信融合、对称内存堆与细粒度多卡 GEMM + AllReduce（上游目录 `lecture_078`） |

---

## 附录：GPU MODE 其余公开讲座与外部资料索引（25 讲）

以下讲次在上游仓库 `gpu-mode/lectures` 中无本地课件目录，仅包含视频报告或指向 Google Slides / Dropbox / GitHub / arXiv 的外部资料。本站完整保留所有讲次标题、主讲人与官方链接，便于按需直达：

| 讲次 | 主题（原题与中文释义） | 主讲人 | 外部幻灯片 / 代码 / 论文链接 |
| :--- | :--- | :--- | :--- |
| Lecture 6 | Optimizing PyTorch Optimizers（PyTorch 优化器内核优化） | [Jane Xu](https://github.com/janeyx99) | [Google Slides](https://docs.google.com/presentation/d/13WLCuxXzwu5JRZo0tAfW0hbKHQMvFw4O/edit#slide=id.p1) |
| Lecture 7 | Advanced Quantization（进阶量化：CUDA vs Triton） | [Charles Hernandez](https://github.com/HDCharles) | [Slides PDF (Dropbox)](https://www.dropbox.com/scl/fi/hzfx1l267m8gwyhcjvfk4/Quantization-Cuda-vs-Triton.pdf?rlkey=s4j64ivi2kpp2l0uq8xjdwbab&dl=0) |
| Lecture 10 | Build a Prod Ready CUDA Library（构建生产级 CUDA 库） | [Oscar Amoros Huguet](https://github.com/morousg) | [Slides (Google Drive)](https://drive.google.com/drive/folders/158V8BzGj-IkdXXDAdHPNwUzDLNmr971_?usp=drive_link) |
| Lecture 15 | CUTLASS（NVIDIA CUTLASS 模板库导论） | [Eric Auld](https://github.com/ericauld) | [YouTube 频道录像](https://www.youtube.com/@GPUMODE) |
| Lecture 16 | On Hands Profiling（实战性能剖析） | [Taylor Robbie](https://www.linkedin.com/in/taylor-robie/) | [YouTube 频道录像](https://www.youtube.com/@GPUMODE) |
| Bonus Lecture | CUDA C++ `llm.cpp`（CUDA C++ 大模型引擎实战） | Jake Hemstad & Georgii Evtushenko | [Slides (Google Drive)](https://drive.google.com/drive/folders/1T-t0d_u0Xu8w_-1E5kAwmXNfF72x-HTA) |
| Lecture 19 | Data Processing on GPUs（GPU 数据处理管线） | [Devavret Makkar](https://github.com/devavret) | [YouTube 频道录像](https://www.youtube.com/@GPUMODE) |
| Lecture 20 | Scan Algorithm（并行前缀和 Scan 算法上篇） | [Izzat El Haj](https://ielhajj.github.io/) | [Google Slides](https://docs.google.com/presentation/d/1MEMsE5LKi6ush_60hlYu3-cz4DUCFzSL/edit?usp=sharing&ouid=106222972308395582904&rtpof=true&sd=true) |
| Lecture 21 | Scan Algorithm Part 2（并行前缀和 Scan 算法下篇） | [Izzat El Haj](https://ielhajj.github.io/) | [Google Slides](https://docs.google.com/presentation/d/1MEMsE5LKi6ush_60hlYu3-cz4DUCFzSL/edit?usp=sharing&ouid=106222972308395582904&rtpof=true&sd=true) |
| Lecture 22 | Hacker's Guide to Speculative Decoding in vLLM（vLLM 投机采样指南） | [Cade Daniel](https://x.com/cdnamz) | [Google Slides](https://docs.google.com/presentation/d/1p1xE-EbSAnXpTSiSI0gmy_wdwxN5XaULO3AnCWWoRe4/edit#slide=id.p) |
| Lecture 23 | Tensor Cores（张量核心硬件与指令体系） | Vijay Thakkar & Pradeep Ramani | [Slides (Google Drive)](https://drive.google.com/file/d/18sthk6IUOKbdtFphpm_jZNXoJenbWR8m/view) |
| Lecture 24 | Scan at the Speed of Light（逼近带宽极限的 Scan 算法） | Jake Hemstad & Georgii Evtushenko | [YouTube 频道录像](https://www.youtube.com/@GPUMODE) |
| Lecture 26 | SYCL MODE (Intel GPU)（Intel GPU 与 SYCL 编程） | Patric Zhao | [Google Slides](https://docs.google.com/presentation/d/1SW4XKomAJhhJSH5-jpZI9Qlwp7TEunbV/edit?usp=sharing&ouid=106222972308395582904&rtpof=true&sd=true) |
| Lecture 27 | `gpu.cpp`（基于 WebGPU 的轻量级 C++ GPU 计算库） | [Austin Huang](https://x.com/austinvhuang) | [在线幻灯片](https://gpucpp-presentation.answer.ai/) |
| Lecture 28 | Liger Kernel（LLM 训练高效 Triton 内核库） | [Byron Hsu](https://x.com/hsu_byron) | [Google Slides](https://docs.google.com/presentation/d/1CGTV-uKw9crrBo13q1jAzAFCFzlpZFjeL4bnK67pTd8/edit?usp=sharing) · 另附 5 个 Colab 实战 Notebook（见下方列表） |
| Lecture 32 | Unsloth - LLM Systems Engineering（Unsloth 微调系统工程） | [Daniel Han](https://x.com/danielhanchen) | [Google Slides](https://docs.google.com/presentation/d/1BvgbDwvOY6Uy6jMuNXrmrz_6Km_CBW0f2espqeQaWfc/edit?usp=sharing) |
| Lecture 34 | Low Bit Triton Kernels（低比特 Triton 核函数） | [Hicham Badri](https://github.com/mobicham) | [Google Slides](https://docs.google.com/presentation/d/1R9B6RLOlAblyVVFPk9FtAq6MXR1ufj1NaT0bjjib7Vc/edit) |
| Lecture 39 | TorchTitan（PyTorch 原生大规模分布式训练框架） | Mark Saroufim & Tianyu Liu | [YouTube 频道录像](https://www.youtube.com/@GPUMODE) |
| Lecture 40 | FlashInfer（高性能 LLM 推理注意力内核库） | [Zihao Ye](https://homes.cs.washington.edu/~zhye/) | [YouTube 频道录像](https://www.youtube.com/@GPUMODE) |
| Lecture 41 | CUDA Docs for Humans（面向工程师的 CUDA 文档导读） | [Charles Frye](https://x.com/charles_irl/status/1867306225706447023) | [Google Slides](https://docs.google.com/presentation/d/15lTG6aqf72Hyk5_lqH7iSrc8aP1ElEYxCxch-tD37PE/edit#slide=id.g326210b960f_0_42) |
| Lecture 42 | Mosaic GPU（JAX 底层 Hopper/GPU 内核 DSL） | [Adam Paszke](https://x.com/apaszke) | [YouTube 频道录像](https://www.youtube.com/@GPUMODE) |
| Lecture 67 | NCCL & NVSHMEM（集合通信与单边对称内存） | Jeff Hammond | [Slides (Google Drive)](https://drive.google.com/file/d/1T8uHhFIeVa_g1oYb_O4d2Ltb8YQly1zK/view?usp=sharing) · [ParRes/Kernels Code](https://github.com/ParRes/Kernels/tree/main/Cxx11) |
| Lecture 69 | Quartet 4 bit Training（原生 4-bit 量化训练） | Roberto Castro & Andrei Panferov | [Paper (arXiv:2505.14669)](https://arxiv.org/abs/2505.14669) · [Quartet](https://github.com/IST-DASLab/Quartet) · [qutlass](https://github.com/isT-DASLab/qutlass) |
| Lecture 70 | Fault Tolerant Communication Collectives（容错集合通信） | mike64_t | [Google Slides](https://docs.google.com/presentation/d/1MKB51lhNOsV-Y_hscSaJk7wZskzxft2pFJQZKyvcMyo/edit?usp=sharing) |
| Lecture 106 | HF Kernels（Hugging Face 动态内核加载生态） | Hugging Face 团队 | [Google Slides](https://docs.google.com/presentation/d/1RibAIrOJv0BcAx2QjNYHDZCrMfGYifTggtKT6uwv7CY/edit) |

### 附：Lecture 28（Liger Kernel）官方 5 份 Hands-on Colab Notebooks

1. [RMSNorm: Verifying Correctness and Performance（RMSNorm 正确性与性能验证）](https://colab.research.google.com/drive/1CQYhul7MVG5F0gmqTBbx1O1HgolPgF0M?usp=sharing)
2. [FusedLinearCrossEntropy: Verifying Memory Reduction（融合线性交叉熵显存削减验证）](https://colab.research.google.com/drive/1Z2QtvaIiLm5MWOs7X6ZPS1MN3hcIJFbj?usp=sharing)
3. [Convergence Comparison: Triton Kernel Patched vs. Original Model Layer-by-Layer（逐层收敛精度对比）](https://colab.research.google.com/drive/1e52FH0BcE739GZaVp-3_Dv7mc4jF1aif?usp=sharing)
4. [Contiguity is the hidden killer（张量连续性对带宽的隐形杀伤）](https://colab.research.google.com/drive/1llnAdo0hc9FpxYRRnjih0l066NCp7Ylu?usp=sharing)
5. [Address int32 overflow（大张量索引下的 `int32` 溢出定位与修复）](https://colab.research.google.com/drive/1WgaU_cmaxVzx8PcdKB5P9yHB6_WyGd4T?usp=sharing)
