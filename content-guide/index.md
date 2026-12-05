---
title: GPU MODE 交互精学路线图与课程全索引
---

欢迎来到 **GPU MODE 交互精学版**。本版本将上游 `gpu-mode/lectures` 仓库中的 **36 个专题代码/幻灯片目录**与 **61 场官方大纲讲座（L1–L125）**，围绕 GPU 硬件微架构（SM、Warp、Register File、Shared Memory Banks、L1/L2/HBM、Tensor Core 与 NVLink）重构为可交互、可推导的系统化学习路径。

<div class="interactive-widget widget-box" data-widget="gm-lecture-index"></div>

---

## 四大技术主线全景（Learning Tracks）

整套课程体系沿着现代 AI 系统的四条核心硬件与软件主线展开。你可以按自身工程背景选择切入点，也可以从 Part 1 顺次通读至 Part 8：

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">主线一 · CUDA 基础与性能调优</div>

    聚焦 SIMT 线程映射、`load_inline` 编译链、PTX/Profiling 工作流，以及内存合并、Shared Memory 分块、线程粗化、SM 占用率与 Warp 并行归约。

    直达：[Part 1 (L1–L5)](cuda-basics-profiling/) · [Part 2 (L8–L9)](cuda-perf-reductions/)
  </div>

  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">主线二 · Attention 极限与 Triton 编译器</div>

    打通 Online Softmax、手写 FlashAttention 与寄存器溢出诊断、Hopper TMA/WGMMA（FA3）、Triton L2 Swizzling、MLIR Lowering 流水线与 Gluon 显式控制。

    直达：[Part 3 (L12/13/36/72)](attention-kernels/) · [Part 4 (L14/18/29/104)](triton-compiler-fused/)
  </div>

  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">主线三 · 低比特量化、SASS 与 CuTe 代数</div>

    深入 2:4 结构化稀疏、FP8/INT8 量化训练、Turing Tensor Core、AI 浮点数值学、SASS 机器码调度与 Stall 分析、CuTe Layout Algebra 与 Lean PTX 形式化。

    直达：[Part 5 (L11/30/38/42/84)](quantization-numerics/) · [Part 6 (L37/57/86/103/114/125)](uarch-cute-dsl/)
  </div>

  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">主线四 · 分布式系统与前沿 DSL 后端</div>

    覆盖 NCCL/DDP 集合通信、SGLang 推理极限调优、Iris 多卡 Triton 融合、ThunderKittens、Mirage Mega-Kernel 超优化器，以及 AMD ROCm CK 与 Apple Metal。

    直达：[Part 7 (L17/35/71/78)](distributed-serving/) · [Part 8 (L25/31/33/74/75/79)](nextgen-dsl-backends/)
  </div>
</div>

---

## 三条推荐学习路径（Recommended Paths）

不同背景的工程师不必线性刷完全部 125 讲，可按目标角色选择以下三条高密度学习路线：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4><span class="step-badge">Path A</span> Zero-to-Kernel（从零手写 CUDA）</h4>

    适合 PyTorch 算法或后端工程师，从零建立 GPU 硬件直觉并能独立 Profiling 与调优手写算子。

    1. [Part 1](cuda-basics-profiling/)：打通 `load_inline`、`nsys`/`ncu` 与 Grid/Block 索引
    2. [Part 2](cuda-perf-reductions/)：掌握 Coalescing、Tiling、Occupancy 与归约
    3. [Part 3 · L12](attention-kernels/)：完整手写 FlashAttention 并定位寄存器溢出
    4. [Part 5 · L42/L84](quantization-numerics/)：理解 Tensor Core 数据流与浮点精度边界
  </div>

  <div markdown="1" class="compare-card">
    <h4><span class="step-badge">Path B</span> Compiler & Attention（编译器与大模型算子）</h4>

    适合 AI 编译器、算子库与大模型训练/推理框架研发人员，聚焦高吞吐融合算子与系统协同。

    1. [Part 4](triton-compiler-fused/)：Triton L2 Swizzling、MLIR 流水线、`torch.compile` 与 Gluon
    2. [Part 3](attention-kernels/)：FA1 → Ring Attention → Hopper FA3 → StreamingLLM
    3. [Part 7](distributed-serving/)：NCCL 通信重叠、SGLang 调度与 Iris 多卡编程
    4. [Part 8 · L75/L79](nextgen-dsl-backends/)：ThunderKittens 与 Mirage Mega-Kernel
  </div>

  <div markdown="1" class="compare-card">
    <h4><span class="step-badge">Path C</span> Low-level Microarchitecture（底层微架构）</h4>

    适合追求硬件 Roofline 90%+ 利用率的核函数专家，直击 SASS、CuTe 代数与异构指令集。

    1. [Part 2](cuda-perf-reductions/)：量化分析带宽、延迟隐藏与 Bank Conflict
    2. [Part 6](uarch-cute-dsl/)：SASS 微架构 Stall → CuTe Layout Algebra → PyCuTe → Lean PTX
    3. [Part 5](quantization-numerics/)：2:4 稀疏、FP8/INT8 量化与数值稳定性证明
    4. [Part 8 · L25/L31/L33](nextgen-dsl-backends/)：横向对比 AMD CK、Apple Metal 与 BitBLAS
  </div>
</div>

---

## 核心硬件规格速查与 Roofline 推导（A100 vs H100 vs B200）

几乎所有 GPU MODE 讲座的优化决策（分块尺寸、共享内存容量、寄存器上限、是否融合算子、为何采用 FP8/FP4）都可以直接追溯到目标架构的 **SM 资源上限** 与 **算力/带宽比**。下表汇总三代主流数据中心 GPU（SXM 形态）的关键硬件参数：

| 硬件参数 | NVIDIA A100 SXM4（80GB） | NVIDIA H100 SXM5（80GB） | NVIDIA B200 SXM（180GB） |
| :--- | :--- | :--- | :--- |
| **微架构 / 计算能力** | Ampere（`sm_80`） | Hopper（`sm_90` / `sm_90a`） | Blackwell（`sm_100` / `sm_100a`） |
| **SM 数量** | 108 SMs | 132 SMs | 148 SMs（双 Die NV-HBI 互连封装） |
| **显存容量与带宽（HBM）** | 80 GB HBM2e · **2.04 TB/s** | 80 GB HBM3 · **3.35 TB/s** | 180 GB HBM3e · **8.0 TB/s** |
| **L2 Cache 容量** | 40 MB | 50 MB | 126 MB（双 Die 统一 L2） |
| **BF16 / FP16 Dense Tensor Core 峰值** | 312 TFLOPS | 989 TFLOPS | 2,250 TFLOPS（2.25 PFLOPS） |
| **FP8 Dense Tensor Core 峰值** | 不支持（原生） | 1,979 TFLOPS | 4,500 TFLOPS（4.5 PFLOPS） |
| **FP4 Dense Tensor Core 峰值** | 不支持 | 不支持 | 9,000 TFLOPS（9.0 PFLOPS） |
| **单 SM 最大共享内存（SMEM）** | 164 KiB（可配 L1/SMEM 共 192 KiB） | 228 KiB（共 256 KiB） | 228 KiB SMEM + **256 KiB TMEM**（Tensor Memory） |
| **单 SM 32-bit 寄存器文件** | 65,536 个（256 KiB） | 65,536 个（256 KiB） | 65,536 个（256 KiB） |
| **单线程最大寄存器数** | 255 regs | 255 regs | 255 regs |
| **单 SM 最大驻留线程 / Warp / Block** | 2,048 线程 / 64 Warps / 32 Blocks | 2,048 线程 / 64 Warps / 32 Blocks | 2,048 线程 / 64 Warps / 32 Blocks |
| **关键新硬件原语** | `cp.async`、2:4 稀疏、TF32 | **TMA**、**WGMMA**、Thread Block Cluster、DPX、FP8 | **TCGen05（UMMA）**、**TMEM**、FP4/MXFP8、Decompression Engine |

<div markdown="1" class="formula-card">
<p class="box-label">Roofline 临界算术强度（Ridge Point）推导</p>

一个算子究竟受限于 **显存带宽（Memory-Bound）** 还是 **计算吞吐（Compute-Bound）**，取决于其**算术强度（Arithmetic Intensity）** $I = \frac{\text{总浮点运算量 (FLOPs)}}{\text{HBM 读写总字节数 (Bytes)}}$ 与硬件**临界点（Ridge Point）** $I_{\text{ridge}}$ 的相对大小：

$$I_{\text{ridge}} = \frac{\text{Peak Compute (FLOP/s)}}{\text{HBM Bandwidth (Byte/s)}}$$

代入上表 BF16 Dense Tensor Core 峰值算力与 HBM 带宽，可精确算出三代硬件的平衡门槛：

$$I_{\text{ridge}}^{\text{A100, BF16}} = \frac{312 \times 10^{12}}{2.04 \times 10^{12}} \approx 153\ \text{FLOPs/Byte}$$

$$I_{\text{ridge}}^{\text{H100, BF16}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\ \text{FLOPs/Byte}, \qquad I_{\text{ridge}}^{\text{H100, FP8}} \approx 591\ \text{FLOPs/Byte}$$

$$I_{\text{ridge}}^{\text{B200, BF16}} = \frac{2250 \times 10^{12}}{8.0 \times 10^{12}} \approx 281\ \text{FLOPs/Byte}, \qquad I_{\text{ridge}}^{\text{B200, FP8}} \approx 563\ \text{FLOPs/Byte}, \qquad I_{\text{ridge}}^{\text{B200, FP4}} \approx 1125\ \text{FLOPs/Byte}$$

当某算子的实际 $I < I_{\text{ridge}}$ 时，Tensor Core 必然处于空等数据状态，此时性能上限由 $I \times \text{BW}_{\text{HBM}}$ 决定；只有通过 **Tiling 提升片上数据复用**、**算子融合消除中间结果回写 HBM** 或 **低比特量化压缩访存字节** 令 $I \ge I_{\text{ridge}}$，才能真正逼近计算峰值。
</div>

<div markdown="1" class="intuition-box">
<p class="box-label">硬件演进如何串起 GPU MODE 全部 125 讲</p>

观察上表的两个不变量与两个剧变：
1. **不变量**：从 A100 到 B200，单 SM 的寄存器文件始终锁定在 **65,536 个 32-bit 寄存器**、最大并发线程数始终锁定在 **64 Warps（2,048 线程）**。这意味着一旦单个线程消耗超过 64 个寄存器，SM 最多只能驻留 $65536 / (64 \times 32) = 32$ 个 Warp（占用率降至 50%），而这正是 Part 2（Occupancy）、Part 3（L12 FlashAttention 寄存器溢出）与 Part 6（SASS 寄存器压力）反复对抗的核心物理约束。
2. **剧变**：Tensor Core 算力从 312 TFLOPS（A100 BF16）暴涨至 9,000 TFLOPS（B200 FP4），增长近 **29 倍**，而 HBM 带宽仅从 2.04 TB/s 增长至 8.0 TB/s（约 **3.9 倍**）。这迫使现代 GPU 编程从“写对单算子（L1–L9）”迅速演化到 **FlashAttention 在线融合（L12/L36）**、**Triton/Gluon 自动与显式分块（L14/L18/L104）**、**CuTe 异步搬运与无冲突布局代数（L57/L103）**，乃至 **Iris/Mirage 跨算子与跨卡融合（L78/L79）**。
</div>

---

## 实验基础设施心智模型：`upstream/utils.py`

在开始 Part 1 的动手实验前，理解仓库根目录共享工具 `utils.py` 的四个关键原语能省去大量环境排查时间：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>1. <code>cuda_begin</code> + <code>cdiv</code></h4>
    提供 <code>CHECK_CUDA</code> / <code>CHECK_CONTIGUOUS</code> / <code>CHECK_INPUT</code> 断言宏与 <code>CUDA_ERR</code> 同步错误捕获，以及主机/设备通用的向上取整除法 <code>cdiv(a, b) = (a + b - 1) / b</code>，用于安全计算 <code>dim3</code> 网格维度。
  </div>
  <div markdown="1" class="compare-card">
    <h4>2. <code>load_cuda(..., opt=True)</code></h4>
    封装 <code>torch.utils.cpp_extension.load_inline</code>。当 <code>opt=True</code> 时注入 <code>-O3 -Xptxas -O3 -Xcompiler -O3</code>，同时打开 NVCC、PTXAS 寄存器分配器与宿主机 C++ 优化；设为 <code>False</code> 可退回全 <code>-O0</code> 便于观测原始 PTX/SASS 行为。
  </div>
  <div markdown="1" class="compare-card">
    <h4>3. <code>get_sig(fname, src)</code></h4>
    使用正则自动从 CUDA 源码中提取导出函数签名并追加分号，直接作为 <code>cpp_sources</code> 传给 <code>load_inline</code>，避免手写 C++ 前向声明与 CUDA 定义失步。
  </div>
  <div markdown="1" class="compare-card">
    <h4>4. <code>print_cuda_info()</code> & <code>show_img()</code></h4>
    实时对照 PyTorch Caching Allocator 的 <code>memory_allocated</code>（活跃张量）与 <code>memory_reserved</code>（缓存池保留）以及 <code>nvidia-smi</code> 硬件视图；<code>show_img</code> 负责将 CHW 张量转 HWC 可视化。
  </div>
</div>

---

## 完整课程大纲速查索引（全 61 讲 · L1–L125）

以下按四大技术主线折叠收录 `upstream/README.md` 中的**全部 61 个讲座条目**（覆盖所有 36 个本地仓库目录及 25 个外链/YouTube 讲座）。展开任意分组即可直接检索讲者、原始资料与对应模块链接：

{% details 展开主线一：CUDA 基础、Profiling、性能清单、归约与扫描（共 16 讲） %}

| 讲次 | 主题 | 讲者 | 资料来源 | 对应章节 |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | Profiling and Integrating CUDA kernels in PyTorch | Mark Saroufim | `lecture_001/` | [Part 1](cuda-basics-profiling/) |
| **L2** | Recap Ch. 1–3 from the PMPP book | Andreas Koepf | `lecture_002/` | [Part 1](cuda-basics-profiling/) |
| **L3** | Getting Started With CUDA | Jeremy Howard | `lecture_003/` · [Colab ↗](https://colab.research.google.com/drive/180uk6frvMBeT4tywhhYXmz3PJaCIA_uk?usp=sharing) | [Part 1](cuda-basics-profiling/) |
| **L4** | Intro to Compute and Memory Architecture | Thomas Viehmann | `lecture_004/` | [Part 1](cuda-basics-profiling/) |
| **L5** | Going Further with CUDA for Python Programmers | Jeremy Howard | `lecture_005/` | [Part 1](cuda-basics-profiling/) |
| **L6** | Optimizing PyTorch Optimizers | Jane Xu | [Slides ↗](https://docs.google.com/presentation/d/13WLCuxXzwu5JRZo0tAfW0hbKHQMvFw4O/edit#slide=id.p1) | 外链讲座 |
| **L8** | CUDA Performance Checklist | Mark Saroufim | `lecture_008/` · [Slides ↗](https://docs.google.com/presentation/d/1cvVpf3ChFFiY4Kf25S4e4sPY6Y5uRUO-X-A4nJ7IhFE/edit?usp=sharing) | [Part 2](cuda-perf-reductions/) |
| **L9** | Reductions | Mark Saroufim | `lecture_009/` · [Slides ↗](https://docs.google.com/presentation/d/1s8lRU8xuDn-R05p1aSP6P7T5kk9VYnDOCyN5bWKeg3U/edit?usp=drive_link) | [Part 2](cuda-perf-reductions/) |
| **L10** | Build a Prod Ready CUDA Library | Oscar Amoros Huguet | [Slides ↗](https://drive.google.com/drive/folders/158V8BzGj-IkdXXDAdHPNwUzDLNmr971_?usp=drive_link) | 外链讲座 |
| **L16** | On Hands Profiling | Taylor Robbie | YouTube | 视频讲座 |
| **Bonus** | CUDA C++ `llm.cpp` | Jake Hemstad & Georgii Evtushenko | [Slides ↗](https://drive.google.com/drive/folders/1T-t0d_u0Xu8w_-1E5kAwmXNfF72x-HTA) | 外链加餐 |
| **L19** | Data Processing on GPUs | Devavret Makkar | YouTube | 视频讲座 |
| **L20** | Scan Algorithm | Izzat El Haj | [Slides ↗](https://docs.google.com/presentation/d/1MEMsE5LKi6ush_60hlYu3-cz4DUCFzSL/edit?usp=sharing&ouid=106222972308395582904&rtpof=true&sd=true) | 外链讲座 |
| **L21** | Scan Algorithm Part 2 | Izzat El Haj | [Slides ↗](https://docs.google.com/presentation/d/1MEMsE5LKi6ush_60hlYu3-cz4DUCFzSL/edit?usp=sharing&ouid=106222972308395582904&rtpof=true&sd=true) | 外链讲座 |
| **L24** | Scan at the Speed of Light | Jake Hemstad & Georgii Evtushenko | YouTube | 视频讲座 |
| **L41** | CUDA Docs for Humans | Charles Frye | [Slides ↗](https://docs.google.com/presentation/d/15lTG6aqf72Hyk5_lqH7iSrc8aP1ElEYxCxch-tD37PE/edit#slide=id.g326210b960f_0_42) | 外链讲座 |

{% enddetails %}

{% details 展开主线二：Attention 核函数、Triton 编译器、融合算子与 Gluon（共 12 讲） %}

| 讲次 | 主题 | 讲者 | 资料来源 | 对应章节 |
| :--- | :--- | :--- | :--- | :--- |
| **L12** | Flash Attention | Thomas Viehmann | `lecture_012/` | [Part 3](attention-kernels/) |
| **L13** | Ring Attention | Andreas Koepf | `lecture_013/` | [Part 3](attention-kernels/) |
| **L14** | Practitioner's Guide to Triton（2024-04-13） | Umer Adil | `lecture_014/` | [Part 4](triton-compiler-fused/) |
| **L18** | Fused Kernels | Kapil Sharma | `lecture_018/` | [Part 4](triton-compiler-fused/) |
| **L28** | Liger Kernel（含 RMSNorm / FusedLinearCE / Contiguity / int32 溢出等 5 个 Colab） | Byron Hsu | [Slides ↗](https://docs.google.com/presentation/d/1CGTV-uKw9crrBo13q1jAzAFCFzlpZFjeL4bnK67pTd8/edit?usp=sharing) | 外链讲座 |
| **L29** | Triton Internals | Kapil Sharma | `lecture_029/` | [Part 4](triton-compiler-fused/) |
| **L32** | Unsloth - LLM Systems Engineering | Daniel Han | [Slides ↗](https://docs.google.com/presentation/d/1BvgbDwvOY6Uy6jMuNXrmrz_6Km_CBW0f2espqeQaWfc/edit?usp=sharing) | 外链讲座 |
| **L36** | CUTLASS and Flash Attention 3 | Jay Shah | `lecture_036/` | [Part 3](attention-kernels/) |
| **L40** | FlashInfer | Zihao Ye | YouTube | 视频讲座 |
| **L42** | Mosaic GPU | Adam Paszke | YouTube | 视频讲座 |
| **L72** | [ScaleML] Efficient & Effective Long-Context Modeling（StreamingLLM） | Guangxuan Xiao | `lecture_072/` | [Part 3](attention-kernels/) |
| **L104** | Gluon: Tile-Based GPU Programming with Low-Level Control | Peter Bell, Mario Lezcano, Keren Zhou | `lecture_104/` | [Part 4](triton-compiler-fused/) |

{% enddetails %}

{% details 展开主线三：量化、稀疏、AI 数值学、SASS 微架构、CuTe 与形式化（共 16 讲） %}

| 讲次 | 主题 | 讲者 | 资料来源 | 对应章节 |
| :--- | :--- | :--- | :--- | :--- |
| **L7** | Advanced Quantization（CUDA vs Triton） | Charles Hernandez | [Slides PDF ↗](https://www.dropbox.com/scl/fi/hzfx1l267m8gwyhcjvfk4/Quantization-Cuda-vs-Triton.pdf?rlkey=s4j64ivi2kpp2l0uq8xjdwbab&dl=0) | 外链讲座 |
| **L11** | Sparsity | Jesse Cai | `lecture_011/` | [Part 5](quantization-numerics/) |
| **L15** | CUTLASS | Eric Auld | YouTube | 视频讲座 |
| **L23** | Tensor Cores | Vijay Thakkar & Pradeep Ramani | [Slides ↗](https://drive.google.com/file/d/18sthk6IUOKbdtFphpm_jZNXoJenbWR8m/view) | 外链讲座 |
| **L30** | Quantized Training | Thien Tran | `lecture_030/` | [Part 5](quantization-numerics/) |
| **L34** | Low Bit Triton Kernels | Hicham Badri | [Slides ↗](https://docs.google.com/presentation/d/1R9B6RLOlAblyVVFPk9FtAq6MXR1ufj1NaT0bjjib7Vc/edit) | 外链讲座 |
| **L37** | Introduction to SASS & GPU Microarchitecture | Arun Demeure | `lecture_037/` | [Part 6](uarch-cute-dsl/) |
| **L38** | Lowbit Kernels for ARM CPU | Scott Roy | `lecture_038/` | [Part 5](quantization-numerics/) |
| **L43** | 8-Bit Integer Matmul on Turing GPUs（上游 README 链接至 `lecture_042/`） | Erik Schultheis | `lecture_042/` | [Part 5](quantization-numerics/) |
| **L57** | CuTE | Cris Cecka | `lecture_057/` | [Part 6](uarch-cute-dsl/) |
| **L69** | Quartet: 4-bit Training | Roberto Castro & Andrei Panferov | [arXiv:2505.14669 ↗](https://arxiv.org/abs/2505.14669) · [Quartet ↗](https://github.com/IST-DASLab/Quartet) | 外链讲座 |
| **L84** | Numerics and AI | Paulius Micikevicius | `lecture_084/` | [Part 5](quantization-numerics/) |
| **L86** | Introduction to CuTeDSL (for NVIDIA competition) | Vicki Wang | `lecture_086/` | [Part 6](uarch-cute-dsl/) |
| **L103** | Fundamentals of CuTe Layout Algebra and Category-theoretic Interpretation | Jack Carlisle & Jay Shah | `lecture_103/` | [Part 6](uarch-cute-dsl/) |
| **L114** | PyCuTe | Cris Cecka | `lecture_114/` · [NVlabs/CuTe ↗](https://github.com/NVlabs/CuTe) | [Part 6](uarch-cute-dsl/) |
| **L125** | Formalizing PTX in Lean | Ben & Tom Koska | `lecture_125/` | [Part 6](uarch-cute-dsl/) |

{% enddetails %}

{% details 展开主线四：分布式通信、推理系统优化、前沿 DSL 与跨平台后端（共 17 讲） %}

| 讲次 | 主题 | 讲者 | 资料来源 | 对应章节 |
| :--- | :--- | :--- | :--- | :--- |
| **L17** | GPU Collective Communication (NCCL) | Dan Johnson | `lecture_017/` | [Part 7](distributed-serving/) |
| **L22** | Hacker's Guide to Speculative Decoding in vLLM | Cade Daniel | [Slides ↗](https://docs.google.com/presentation/d/1p1xE-EbSAnXpTSiSI0gmy_wdwxN5XaULO3AnCWWoRe4/edit#slide=id.p) | 外链讲座 |
| **L25** | Speaking Composable Kernel（AMD ROCm） | Haocong Wang | `lecture_025/` | [Part 8](nextgen-dsl-backends/) |
| **L26** | SYCL MODE (Intel GPU) | Patric Zhao | [Slides ↗](https://docs.google.com/presentation/d/1SW4XKomAJhhJSH5-jpZI9Qlwp7TEunbV/edit?usp=sharing&ouid=106222972308395582904&rtpof=true&sd=true) | 外链讲座 |
| **L27** | `gpu.cpp` | Austin Huang | [Web Slides ↗](https://gpucpp-presentation.answer.ai/) | 外链讲座 |
| **L31** | Beginners Guide to Metal Kernels（Apple Silicon） | Nikita Shulga | `lecture_031/` | [Part 8](nextgen-dsl-backends/) |
| **L33** | BitBLAS | Wang Lei | `lecture_033/` | [Part 8](nextgen-dsl-backends/) |
| **L35** | SGLang Performance Optimization | Yineng Zhang | `lecture_035/` | [Part 7](distributed-serving/) |
| **L39** | TorchTitan | Mark Saroufim & Tianyu Liu | YouTube | 视频讲座 |
| **L67** | NCCL & NVSHMEM | Jeff Hammond | [Slides ↗](https://drive.google.com/file/d/1T8uHhFIeVa_g1oYb_O4d2Ltb8YQly1zK/view?usp=sharing) · [Code ↗](https://github.com/ParRes/Kernels/tree/main/Cxx11) | 外链讲座 |
| **L70** | Fault Tolerant Communication Collectives | mike64_t | [Slides ↗](https://docs.google.com/presentation/d/1MKB51lhNOsV-Y_hscSaJk7wZskzxft2pFJQZKyvcMyo/edit?usp=sharing) | 外链讲座 |
| **L71** | [ScaleML] FlexOlmo: Open Language Models for Flexible Data Use | Sewon Min | `lecture_071/` | [Part 7](distributed-serving/) |
| **L74** | [ScaleML] Positional Encodings and PaTH Attention | Songlin Yang | `lecture_074/` | [Part 8](nextgen-dsl-backends/) |
| **L75** | [ScaleML] GPU Programming Fundamentals + ThunderKittens | William Brandon & Simran Arora | `lecture_075/` · [Slides 1 ↗](https://docs.google.com/presentation/d/1ypi4IjEF36PUZGOJSaFxjNzk7BpO61TicdTBBf77oqc/) | [Part 8](nextgen-dsl-backends/) |
| **L78** | Iris: Multi-GPU Programming in Triton | Muhammad Awad, Muhammad Osama & Brandon Potter | `lecture_078/` | [Part 7](distributed-serving/) |
| **L79** | Mirage (MPK): Compiling LLMs into Mega Kernels | Mengdi Wu, Xinhao Cheng | `lecture_079/` | [Part 8](nextgen-dsl-backends/) |
| **L106** | HF Kernels | Hugging Face 团队 | [Slides ↗](https://docs.google.com/presentation/d/1RibAIrOJv0BcAx2QjNYHDZCrMfGYifTggtKT6uwv7CY/edit) | 外链讲座 |

{% enddetails %}

---

## 入门前热身自测（Self-Check）

{% details 思考题 1：为什么在 H100 SXM5 上，大批量 Prefill 的 BF16 矩阵乘往往 Compute-Bound，而 Batch Size = 1 的 Decode 阶段几乎必然 Memory-Bound？ %}

对于形状为 $(M, K) \times (K, N) \to (M, N)$ 的 BF16 GEMM（每元素 2 字节），总浮点运算量约为 $2MNK$，若不计中间写回误差，理想最小 HBM 读写字节数为 $2(MK + KN + MN)$：

$$I_{\text{GEMM}} = \frac{2MNK}{2(MK + KN + MN)} = \frac{MNK}{MK + KN + MN}$$

- **Decode 阶段（$M = 1$，例如 $K = N = 8192$）**：权重矩阵远大于单 token 激活，此时 $I_{\text{GEMM}} \approx \frac{KN}{KN} = 1\ \text{FLOP/Byte}$，远低于 H100 的临界点 $I_{\text{ridge}}^{\text{H100, BF16}} \approx 295\ \text{FLOPs/Byte}$。因此算子完全受限于 HBM 带宽，有效算力仅约 $1 \times 3.35 = 3.35\ \text{TFLOPS}$（不到峰值的 $0.35\%$）。此时只有增大有效 batch（如 Continuous Batching / Speculative Decoding）或将权重压缩到 INT4/FP4（减少读字节）才能显著提速。
- **大批量 Prefill 阶段（如 $M = 2048, K = N = 8192$）**：$I_{\text{GEMM}} = \frac{2048 \times 8192 \times 8192}{2048\cdot 8192 + 8192^2 + 2048\cdot 8192} \approx 1365\ \text{FLOPs/Byte} \gg 295$，算子进入 Compute-Bound 区域，优化重点转为提升 Tensor Core 流水线利用率（TMA/WGMMA 双缓冲与 L2 Swizzling）。

{% enddetails %}

{% details 思考题 2：在 `utils.py` 的 `load_cuda(..., opt=False)` 模式下关闭 `-Xptxas -O3`，除了指令数增加之外，还会对 SM 占用率（Occupancy）产生什么连锁影响？ %}

关闭 `-Xptxas -O3` 后，PTXAS 会停用活跃变量分析（Liveness Analysis）与寄存器复用优化，导致每个线程分配到的 32-bit 寄存器数大幅膨胀，甚至触发 **Local Memory 寄存器溢出（Register Spilling）**。由于单 SM 的寄存器文件总量严格固定为 65,536 个，单线程寄存器数翻倍会直接将 SM 可驻留的活跃 Block/Warp 数量腰斩，从而大幅拉低 Occupancy 并削弱 Warp 调度器隐藏全局内存访问延迟的能力；若发生溢出，更会把本应在片上 1 周期访问的寄存器读写退化为经由 L1/L2/HBM 的访存事务。详见 [Part 2](cuda-perf-reductions/) 与 [Part 3（L12 寄存器溢出剖析）](attention-kernels/)。

{% enddetails %}

<div class="takeaway">
<strong>开始系统学习</strong>：点击上方交互路线图中的任意卡片，或直接进入 <a href="cuda-basics-profiling/">Part 1：CUDA 入门、PyTorch 集成与 Profiling（L1–L5） →</a>，从第一行 <code>load_inline</code> CUDA 核函数出发。
</div>
