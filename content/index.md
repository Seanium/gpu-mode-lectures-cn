---
title: GPU MODE 开源课程体系总览与完整目录
---

**GPU MODE**（早期称 CUDA MODE）是由 PyTorch 核心团队成员与全球 GPU 系统工程师共同发起的开源 GPU 编程与底层优化技术社区<d-footnote>官方社区入口：<a href="https://discord.gg/gpumode" target="_blank" rel="noopener">GPU MODE Discord</a> · <a href="https://www.youtube.com/@GPUMODE" target="_blank" rel="noopener">YouTube 频道 @GPUMODE</a> · <a href="https://github.com/gpu-mode/lectures" target="_blank" rel="noopener">上游代码与讲义仓库 gpu-mode/lectures</a>。</d-footnote>。社区最初围绕经典教材 *Programming Massively Parallel Processors: A Hands-on Approach*（简称 PMPP）逐章研读并动手编写 CUDA 核函数，随后逐步演进为覆盖 **CUDA/PTX/SASS 微架构、Triton/MLIR/Gluon 编译器、FlashAttention、CuTe 布局代数、低比特量化与 AI 数值学、NCCL/Iris 分布式通信、SGLang 推理系统，以及 AMD ROCm / Apple Metal / ThunderKittens / Mirage** 等全栈 GPU 工程前沿的公开讲座系列。

本站基于上游仓库 `gpu-mode/lectures` 构建**中文双版本技术教材**：

- **完整讲义版（当前版本）**：逐讲忠实整理仓库中全部 **36 个专题代码与幻灯片目录（`lecture_001` – `lecture_125`）** 及共享工具模块 `utils.py`，保留核心 CUDA / Triton / Python / PTX / SASS / CuTe 源码、实验基准数据、关键公式与原始架构图。
- **交互精学版（[点击切换](./guide/)）**：面向系统进阶的渐进式导学版本，提供微架构数学推导、A100/H100/B200 硬件规格与 Roofline 对照、交互式浏览器实验（SM 占用率计算器、Triton L2 Swizzling 可视化、CuTe Layout 映射器、浮点位宽解剖器）以及自测思考题。

---

## 八大核心技术模块架构（Part 1 – Part 8）

为便于按知识体系而非零散时间线系统学习，本站将上游仓库中的 **36 个专题目录** 重构为四大主题、八大核心模块（Part 1 至 Part 8）。点击下表中的模块链接即可直达对应章节：

| 模块 | 章节链接 | 覆盖仓库目录（共 36 个） | 核心技术栈与硬件主线 |
| :--- | :--- | :--- | :--- |
| **Part 1** | [CUDA 入门、PyTorch 集成与 Profiling](cuda-basics-profiling/) | `lecture_001`, `lecture_002`, `lecture_003`, `lecture_004`, `lecture_005` | PyTorch Profiler、`nsys`/`ncu`、`load_inline`、PTX、PMPP Ch.1–3、SM 计算与显存架构、CUDA 矩阵乘 |
| **Part 2** | [CUDA 性能优化清单与归约算子](cuda-perf-reductions/) | `lecture_008`, `lecture_009` | 内存合并（Coalescing）、共享内存分块（Tiling）、线程粗化（Coarsening）、占用率（Occupancy）、控制发散、私有化、并行归约与浮点非确定性 |
| **Part 3** | [注意力核函数：FA1/FA3、Ring Attention 与 StreamingLLM](attention-kernels/) | `lecture_012`, `lecture_013`, `lecture_036`, `lecture_072` | 手写 CUDA FlashAttention、寄存器溢出（Register Spilling）、数值稳定 LogSumExp、Ring Attention、Hopper TMA/WGMMA 与 FlashAttention-3、StreamingLLM 与 Attention Sink |
| **Part 4** | [Triton 实战、MLIR 编译器与融合算子](triton-compiler-fused/) | `lecture_014`, `lecture_018`, `lecture_029`, `lecture_104` | Triton 编程模型、2D Offset 与 L2 Cache Swizzling、`torch.compile` 融合 LoRA/DLRM、Triton MLIR 编译器内部流水线（TTIR → TTGIR → LLVM IR → PTX）、Gluon 底层显式 Tile 编程 |
| **Part 5** | [稀疏、低比特算子、量化训练与 AI 数值学](quantization-numerics/) | `lecture_011`, `lecture_030`, `lecture_038`, `lecture_042`, `lecture_084` | 2:4 结构化稀疏、FP8/INT8 量化训练与 Scale 设计、ARM CPU 低比特核函数、Turing INT8 Tensor Core GEMM、AI 浮点格式（FP32/TF32/BF16/FP16/FP8/FP4）与数值稳定性 |
| **Part 6** | [GPU 微架构（SASS）、CuTe 布局代数与 DSL](uarch-cute-dsl/) | `lecture_037`, `lecture_057`, `lecture_086`, `lecture_103`, `lecture_114`, `lecture_125` | NVIDIA SASS 指令级微架构与 Stall 分析、CuTe Layout/Tensor 抽象、CuTe Layout Algebra 与范畴论视角、CuTe DSL / PyCuTe 实践、基于 Lean 的 PTX 形式化验证 |
| **Part 7** | [多卡通信（NCCL/Iris）与推理/系统优化](distributed-serving/) | `lecture_017`, `lecture_035`, `lecture_071`, `lecture_078` | PyTorch DDP 与 NCCL 集合通信（AllReduce/Ring/Tree）、SGLang RadixAttention 与推理极限优化、FlexOlmo 稀疏专家系统、Iris（基于 Triton 的多卡细粒度通信计算重叠） |
| **Part 8** | [下一代 GPU DSL 与跨平台后端](nextgen-dsl-backends/) | `lecture_025`, `lecture_031`, `lecture_033`, `lecture_074`, `lecture_075`, `lecture_079` | AMD ROCm Composable Kernel（CK）、Apple Metal 核函数与 GEMM 调优、BitBLAS 混合精度代码生成、PaTH Attention、GPU 编程基础与 ThunderKittens、Mirage（MPK）大模型 Mega-Kernel 超优化器 |

### 各模块内容导览

1. **[Part 1 · CUDA 入门、PyTorch 集成与 Profiling（L1–L5）](cuda-basics-profiling/)**：建立从 Python 视角切入 GPU 硬件的完整工作流。涵盖 PyTorch 内置 Profiler、`nsys`/`ncu` 性能剖析、`torch.utils.cpp_extension.load_inline` 编译 CUDA C++ 扩展、PTX 汇编解读、PMPP 前三章线程层次模型（Grid/Block/Thread）、计算与存储层次（SM/Warp/L1/L2/HBM），以及从朴素实现到分块优化的矩阵乘。
2. **[Part 2 · CUDA 性能优化清单与归约算子（L8–L9）](cuda-perf-reductions/)**：系统梳理 CUDA 核函数调优的“性能检查清单”（Memory Coalescing、Shared Memory Tiling、Thread Coarsening、Occupancy、Control Divergence、Privatization），并以并行归约（Reduction）作为贯穿案例，对比全局内存归约、共享内存归约、消除分支发散、粗化与多流并发，同时用实验揭示 GPU 并行求和的精度敏感性与非确定性根源。
3. **[Part 3 · 注意力核函数：FA1/FA3、Ring Attention 与 StreamingLLM（L12/L13/L36/L72）](attention-kernels/)**：聚焦 Transformer 时代最关键的内存受限算子。从手动推导 Online Softmax / LogSumExp 与手写 FlashAttention CUDA 核函数（含寄存器溢出灾难对比）出发，推进到分布式长序列 Ring Attention、面向 Hopper 架构的 FlashAttention-3（WGMMA + TMA 异步拷贝 + Warp Specialization + FP8 块量化），以及长上下文推理的 StreamingLLM 机制。
4. **[Part 4 · Triton 实战、MLIR 编译器与融合算子（L14/L18/L29/L104）](triton-compiler-fused/)**：打通“写 Triton 核函数 → 理解 `torch.compile` 融合 → 深入 Triton 编译器后端 → 掌握新一代显式控制语言 Gluon”的完整编译器视角。覆盖 Triton 2D 指针算术与 L2 Cache Swizzling、DLRM 与 LoRA 场景下的融合核收益、TTIR/TTGIR/LLVM/PTX 逐层 Lowering，以及 Gluon 如何暴露 Shared Memory 布局与异步 Tensor Core 控制权。
5. **[Part 5 · 稀疏、低比特算子、量化训练与 AI 数值学（L11/L30/L38/L42/L84）](quantization-numerics/)**：围绕“在低比特表示下榨干硬件吞吐且不破坏收敛性”展开。涵盖 2:4 半结构化稀疏硬件加速、量化训练（Quantized Training）中的前反向缩放因子与异常值处理、ARM CPU 低比特内积核函数、无需内联汇编在 Turing Tensor Core 上编写 INT8 矩阵乘（上游目录 `lecture_042`），以及 Paulius Micikevicius 对 AI 浮点数值学的权威剖析。
6. **[Part 6 · GPU 微架构（SASS）、CuTe 布局代数与 DSL（L37/L57/L86/L103/L114/L125）](uarch-cute-dsl/)**：深入硅片执行细节与现代张量布局抽象。包含 SASS 机器码、指令发射、记分牌（Scoreboard）与 Stall 原因分析；从入门到范畴论视角系统阐述 CuTe Layout Algebra（Shape/Stride、Composition、Complement、Logical Division/Product 与 Swizzle）；介绍 CuTe DSL 与 PyCuTe 的工程接口；并展示使用 Lean 定理证明器形式化验证 PTX 语义的前沿工作。
7. **[Part 7 · 多卡通信（NCCL/Iris）与推理/系统优化（L17/L35/L71/L78）](distributed-serving/)**：从单卡走向多卡集群与在线服务系统。涵盖 NCCL 集合通信原语与 PyTorch DDP 通信重叠机制、SGLang 在大语言模型推理中的系统级优化（RadixAttention、零开销 CPU 调度、CUDA Graph、FP8/投机解码与 DP Attention）、FlexOlmo 面向灵活数据隐私的开源 MoE 架构，以及 Iris 如何在 Triton 内部直接编程实现跨 GPU 细粒度 RDMA/NVLink 访存与计算融合。
8. **[Part 8 · 下一代 GPU DSL 与跨平台后端（L25/L31/L33/L74/L75/L79）](nextgen-dsl-backends/)**：横跨 NVIDIA 生态之外的异构硬件与下一代内核抽象。包含 AMD ROCm Composable Kernel（CK）模板库设计、Apple Silicon Metal 核函数编写与 GEMM 性能剖析、BitBLAS 任意低比特混合精度代码生成、PaTH Attention 位置编码与高效实现、ThunderKittens 以 Warp/Tile 为中心的极简 CUDA C++ 原语，以及 Mirage（MPK）将整个 LLM 编译为单个 Persistent Mega-Kernel 的超优化技术。

---

## 上游共享工具模块：`utils.py` 源码精解

在仓库根目录的 `upstream/utils.py` 中，GPU MODE 为前几讲的 Jupyter Notebook 实验（特别是 Lecture 1、3、5 的内联 CUDA 开发）提供了一套轻量级的 PyTorch/CUDA 辅助工具，核心目标是**消除每次写 CUDA 实验时的样板代码（Boilerplate）并统一编译优化标志与错误检查**。

### 完整源码（`upstream/utils.py`）

```python
import torch
import matplotlib.pyplot as plt
from torch.utils.cpp_extension import load_inline
import re
import subprocess

def show_img(x, figsize=(4,3), **kwargs):
    "Display HW or CHW format image `x`"
    plt.figure(figsize=figsize)
    plt.axis('off')
    if len(x.shape)==3: x = x.permute(1,2,0)  # CHW -> HWC
    plt.imshow(x.cpu(), **kwargs)

cuda_begin = r'''
#include <torch/extension.h>
#include <stdio.h>
#include <c10/cuda/CUDAException.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)
#define CUDA_ERR(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess) 
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}
__host__ __device__ inline unsigned int cdiv(unsigned int a, unsigned int b) { return (a+b-1)/b;}
'''

def load_cuda(cuda_src, cpp_src, funcs, opt=True, verbose=False, name=None):
    "Simple wrapper for torch.utils.cpp_extension.load_inline"
    if name is None: name = funcs[0]
    flags = "-O3 -Xptxas -O3 -Xcompiler -O3" if opt else "-O0 -Xptxas -O0 -Xcompiler -O0"
    return load_inline(cuda_sources=[cuda_src], cpp_sources=[cpp_src], functions=funcs,
                       extra_cuda_cflags=[flags], verbose=verbose, name=name)

def cdiv(a,b):
    "Int ceiling division of `a` over `b`"
    return (a+b-1)//b

def get_sig(fname, src):
    res = re.findall(rf'^(.+\s+{fname}\(.*?\))\s*{{?\s*$', src, re.MULTILINE)
    return res[0]+';' if res else None
    
def print_cuda_info():
    print("=== PyTorch CUDA Info ===")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    print(f"Number of GPUs: {torch.cuda.device_count()}")
    
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"    Current device: {torch.cuda.current_device()}")
        print(f"    Memory allocated: {torch.cuda.memory_allocated(i)/1e6:.2f} MB")
        print(f"    Memory cached   : {torch.cuda.memory_reserved(i)/1e6:.2f} MB")
    
    print("\n=== nvidia-smi Info (if available) ===")
    try:
        subprocess.run(["nvidia-smi"], check=True)
    except Exception as e:
        print(f"nvidia-smi not available: {e}")
```

### 关键工程细节剖析

1. **安全边界检查宏（`cuda_begin`）**：
   - `CHECK_CUDA(x)` 与 `CHECK_CONTIGUOUS(x)` 封装了 PyTorch 的 `TORCH_CHECK`，确保传入 CUDA 核函数的 `torch::Tensor` 既位于 GPU 显存，又满足行主序连续存储（Contiguous）。若忽略连续性检查而直接读取 `x.data_ptr<float>()`，在遇到 `transpose()` 或切片产生的非连续张量时会发生静默越界或计算错位。
   - `CUDA_ERR(ans)` 配合 `gpuAssert` 将任意 CUDA Runtime API 返回的 `cudaError_t` 立即打印出错文件名与行号；由于核函数启动本身是异步的，实践中通常在 `kernel<<<grid, block>>>(...)` 之后调用 `C10_CUDA_KERNEL_LAUNCH_CHECK()` 或 `CUDA_ERR(cudaGetLastError())`。
   - `__host__ __device__ inline unsigned int cdiv(unsigned int a, unsigned int b)` 实现无分支整数向上取整除法 $\lceil a / b \rceil = \lfloor (a + b - 1) / b \rfloor$，用于计算 1D/2D Grid 尺寸（如 `dim3 blocks(cdiv(w, 16), cdiv(h, 16))`）。Python 侧亦提供同名 `cdiv(a, b)`。
2. **三段式编译优化开关（`load_cuda`）**：
   - `load_inline` 底层调用 `nvcc` 将 CUDA 源码即时编译（JIT）为 Python 可直接调用的 C++ 扩展模块（`.so`）。
   - `opt=True` 传入 `"-O3 -Xptxas -O3 -Xcompiler -O3"`，分别控制三层编译器：**NVCC 高层优化**、**PTXAS（PTX 到 SASS 机器码汇编器与寄存器分配器）**，以及 **宿主机 C++ 编译器（GCC/Clang）**。当需要对比编译器指令重排、循环展开效果，或调试寄存器溢出与 PTX 指令映射时，可将 `opt=False` 一键切换为全 `-O0`。
3. **自动函数签名提取（`get_sig`）**：
   - `torch.utils.cpp_extension.load_inline` 要求在 `cpp_sources` 中提供导出函数的 C++ 前向声明（以便 pybind11 生成绑定）。`get_sig(fname, src)` 用多行正则自动从 `cuda_src` 中抓取 `torch::Tensor my_kernel(...)` 的定义行并补全分号 `;`，避免手写重复声明导致参数类型不一致。
4. **运行时显存与设备环境诊断（`print_cuda_info` & `show_img`）**：
   - `print_cuda_info()` 同时区分了 PyTorch 显存分配器的两个关键指标：`memory_allocated`（当前活跃张量实际占用的字节数）与 `memory_reserved`（PyTorch Caching Allocator 向 CUDA 驱动申请并保留在缓存池中的总显存），并在最后调用 `nvidia-smi` 对照硬件驱动侧的全局显存占用。
   - `show_img()` 自动将 PyTorch 默认的 `CHW` 图像张量转置为 `matplotlib` 所需的 `HWC` 并搬回 CPU 显示，服务于 Lecture 2、3、5 的图像处理核函数可视化验证。

---

## GPU MODE 完整课程大纲索引（Lecture 1 – Lecture 125）

下表完整收录 `upstream/README.md` 列出的**全部 61 个课程条目**（覆盖 Lecture 1 至 Lecture 125 及 1 节 Bonus Lecture）。其中带有仓库本地代码或幻灯片的 36 个目录均已在本站八大模块中完成深度中文整理，其余以 YouTube 视频或外链幻灯片/Colab 形式发布的讲座亦保留原始讲者与资源链接，便于一站式检索。

| 讲次 | 课程主题 | 讲者（Speaker） | 上游资料与外链 | 本站对应模块 |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | Profiling and Integrating CUDA kernels in PyTorch | Mark Saroufim | 仓库 `lecture_001/`（Notebook、Slides、PTX、ncu/nsys） | [Part 1 · CUDA 入门与 Profiling](cuda-basics-profiling/) |
| **L2** | Recap Ch. 1–3 from the PMPP book | Andreas Koepf | 仓库 `lecture_002/`（`cuda_mode_lecture2.pptx` + 3 个 CUDA 源码示例） | [Part 1 · CUDA 入门与 Profiling](cuda-basics-profiling/) |
| **L3** | Getting Started With CUDA | Jeremy Howard | 仓库 `lecture_003/`（`pmpp.ipynb` + [Colab](https://colab.research.google.com/drive/180uk6frvMBeT4tywhhYXmz3PJaCIA_uk?usp=sharing)） | [Part 1 · CUDA 入门与 Profiling](cuda-basics-profiling/) |
| **L4** | Intro to Compute and Memory Architecture | Thomas Viehmann | 仓库 `lecture_004/`（Slides PDF + Notebook） | [Part 1 · CUDA 入门与 Profiling](cuda-basics-profiling/) |
| **L5** | Going Further with CUDA for Python Programmers | Jeremy Howard | 仓库 `lecture_005/`（`matmul_l5.ipynb`） | [Part 1 · CUDA 入门与 Profiling](cuda-basics-profiling/) |
| **L6** | Optimizing PyTorch Optimizers | Jane Xu | [Google Slides ↗](https://docs.google.com/presentation/d/13WLCuxXzwu5JRZo0tAfW0hbKHQMvFw4O/edit#slide=id.p1) · YouTube | 外链讲座（建议结合 Part 2 / Part 4 融合优化阅读） |
| **L7** | Advanced Quantization | Charles Hernandez | [Slides PDF ↗](https://www.dropbox.com/scl/fi/hzfx1l267m8gwyhcjvfk4/Quantization-Cuda-vs-Triton.pdf?rlkey=s4j64ivi2kpp2l0uq8xjdwbab&dl=0)（CUDA vs Triton） | 外链讲座（相关专题见 [Part 5](quantization-numerics/)） |
| **L8** | CUDA Performance Checklist | Mark Saroufim | 仓库 `lecture_008/`（6 项清单 `.cu` 源码）+ [Slides ↗](https://docs.google.com/presentation/d/1cvVpf3ChFFiY4Kf25S4e4sPY6Y5uRUO-X-A4nJ7IhFE/edit?usp=sharing) | [Part 2 · 性能优化清单与归约](cuda-perf-reductions/) |
| **L9** | Reductions | Mark Saroufim | 仓库 `lecture_009/`（归约 `.cu` + 精度/非确定性 `.py`）+ [Slides ↗](https://docs.google.com/presentation/d/1s8lRU8xuDn-R05p1aSP6P7T5kk9VYnDOCyN5bWKeg3U/edit?usp=drive_link) | [Part 2 · 性能优化清单与归约](cuda-perf-reductions/) |
| **L10** | Build a Prod Ready CUDA Library | Oscar Amoros Huguet | [Slides ↗](https://drive.google.com/drive/folders/158V8BzGj-IkdXXDAdHPNwUzDLNmr971_?usp=drive_link) · YouTube | 外链讲座（生产级 CUDA 库工程实践） |
| **L11** | Sparsity | Jesse Cai | 仓库 `lecture_011/`（`sparsity.pptx`） | [Part 5 · 量化、稀疏与数值学](quantization-numerics/) |
| **L12** | Flash Attention | Thomas Viehmann | 仓库 `lecture_012/`（`flash_attention.cu`、寄存器溢出对比与 Notebook） | [Part 3 · 注意力核函数](attention-kernels/) |
| **L13** | Ring Attention | Andreas Koepf | 仓库 `lecture_013/`（`ring_attention.pptx`、`howto_log_sum_exp.ipynb`） | [Part 3 · 注意力核函数](attention-kernels/) |
| **L14** | Practitioner's Guide to Triton（2024-04-13） | Umer Adil | 仓库 `lecture_014/`（`A_Practitioners_Guide_to_Triton.ipynb`、`Qs.md`） | [Part 4 · Triton、编译器与融合核](triton-compiler-fused/) |
| **L15** | CUTLASS | Eric Auld | [YouTube 频道 ↗](https://www.youtube.com/@GPUMODE) | 视频讲座（CUTLASS/CuTe 深入见 [Part 3](attention-kernels/) / [Part 6](uarch-cute-dsl/)） |
| **L16** | On Hands Profiling | Taylor Robbie | [YouTube 频道 ↗](https://www.youtube.com/@GPUMODE) | 视频讲座（Profiling 基础见 [Part 1](cuda-basics-profiling/)） |
| **Bonus** | CUDA C++ `llm.cpp` | Jake Hemstad & Georgii Evtushenko | [Slides ↗](https://drive.google.com/drive/folders/1T-t0d_u0Xu8w_-1E5kAwmXNfF72x-HTA) · YouTube | 外链加餐讲座（现代 CUDA C++ / CCCL 工程） |
| **L17** | GPU Collective Communication (NCCL) | Dan Johnson | 仓库 `lecture_017/`（`slides.pdf`、`ddp_simple.py`、`ddp_example.py`） | [Part 7 · 多卡通信与推理优化](distributed-serving/) |
| **L18** | Fused Kernels | Kapil Sharma | 仓库 `lecture_018/`（`FusedKernels.ipynb`、DLRM/LoRA 与 `torch.compile` 生成码） | [Part 4 · Triton、编译器与融合核](triton-compiler-fused/) |
| **L19** | Data Processing on GPUs | Devavret Makkar | [YouTube 频道 ↗](https://www.youtube.com/@GPUMODE) | 视频讲座（RAPIDS / GPU 数据处理） |
| **L20** | Scan Algorithm | Izzat El Haj | [Slides ↗](https://docs.google.com/presentation/d/1MEMsE5LKi6ush_60hlYu3-cz4DUCFzSL/edit?usp=sharing&ouid=106222972308395582904&rtpof=true&sd=true) | 外链讲座（并行前缀和 Kogge-Stone / Brent-Kung） |
| **L21** | Scan Algorithm Part 2 | Izzat El Haj | [Slides ↗](https://docs.google.com/presentation/d/1MEMsE5LKi6ush_60hlYu3-cz4DUCFzSL/edit?usp=sharing&ouid=106222972308395582904&rtpof=true&sd=true) | 外链讲座（单遍 Decoupled Look-back Scan） |
| **L22** | Hacker's Guide to Speculative Decoding in vLLM | Cade Daniel | [Slides ↗](https://docs.google.com/presentation/d/1p1xE-EbSAnXpTSiSI0gmy_wdwxN5XaULO3AnCWWoRe4/edit#slide=id.p) | 外链讲座（投机解码与推理系统见 [Part 7](distributed-serving/)） |
| **L23** | Tensor Cores | Vijay Thakkar & Pradeep Ramani | [Slides ↗](https://drive.google.com/file/d/18sthk6IUOKbdtFphpm_jZNXoJenbWR8m/view) | 外链讲座（Tensor Core 架构延伸见 [Part 3](attention-kernels/) / [Part 6](uarch-cute-dsl/)） |
| **L24** | Scan at the Speed of Light | Jake Hemstad & Georgii Evtushenko | [YouTube 频道 ↗](https://www.youtube.com/@GPUMODE) | 视频讲座（CUB / CCCL 极限带宽 Scan） |
| **L25** | Speaking Composable Kernel | Haocong Wang | 仓库 `lecture_025/`（AMD ROCm CK PDF） | [Part 8 · 前沿框架与跨平台后端](nextgen-dsl-backends/) |
| **L26** | SYCL MODE (Intel GPU) | Patric Zhao | [Slides ↗](https://docs.google.com/presentation/d/1SW4XKomAJhhJSH5-jpZI9Qlwp7TEunbV/edit?usp=sharing&ouid=106222972308395582904&rtpof=true&sd=true) | 外链讲座（Intel GPU / SYCL 编程） |
| **L27** | `gpu.cpp` | Austin Huang | [Web Slides ↗](https://gpucpp-presentation.answer.ai/) | 外链讲座（WebGPU 跨平台轻量 C++ 推理库） |
| **L28** | Liger Kernel | Byron Hsu | [Slides ↗](https://docs.google.com/presentation/d/1CGTV-uKw9crrBo13q1jAzAFCFzlpZFjeL4bnK67pTd8/edit?usp=sharing) + 5 个 Colab Notebooks（见下方详注） | 外链讲座（Triton 融合训练核专题见 [Part 4](triton-compiler-fused/)） |
| **L29** | Triton Internals | Kapil Sharma | 仓库 `lecture_029/`（`presentation.pdf`、`vector_add.py`、生成代码） | [Part 4 · Triton、编译器与融合核](triton-compiler-fused/) |
| **L30** | Quantized Training | Thien Tran | 仓库 `lecture_030/`（Slides PDF + 量化训练 Notebook） | [Part 5 · 量化、稀疏与数值学](quantization-numerics/) |
| **L31** | Beginners Guide to Metal Kernels | Nikita Shulga | 仓库 `lecture_031/`（Metal Slides PDF + `gemm_perf_studies.mm`） | [Part 8 · 前沿框架与跨平台后端](nextgen-dsl-backends/) |
| **L32** | Unsloth - LLM Systems Engineering | Daniel Han | [Slides ↗](https://docs.google.com/presentation/d/1BvgbDwvOY6Uy6jMuNXrmrz_6Km_CBW0f2espqeQaWfc/edit?usp=sharing) | 外链讲座（LLM 微调 Triton 手写反向与显存优化） |
| **L33** | BitBLAS | Wang Lei | 仓库 `lecture_033/`（`GPUMODE_TALK_20241026.pdf`） | [Part 8 · 前沿框架与跨平台后端](nextgen-dsl-backends/) |
| **L34** | Low Bit Triton Kernels | Hicham Badri | [Slides ↗](https://docs.google.com/presentation/d/1R9B6RLOlAblyVVFPk9FtAq6MXR1ufj1NaT0bjjib7Vc/edit) | 外链讲座（HQQ / Triton 低比特量化反量化核） |
| **L35** | SGLang Performance Optimization | Yineng Zhang | 仓库 `lecture_035/`（`SGLang-Performance-Optimization-YinengZhang.pdf`） | [Part 7 · 多卡通信与推理优化](distributed-serving/) |
| **L36** | CUTLASS and Flash Attention 3 | Jay Shah | 仓库 `lecture_036/`（`flash_attn_3_gpu_mode_talk.pdf`） | [Part 3 · 注意力核函数](attention-kernels/) |
| **L37** | Introduction to SASS & GPU Microarchitecture | Arun Demeure | 仓库 `lecture_037/`（`sass_and_gpu_uarch.pdf`） | [Part 6 · SASS、CuTe 与形式化](uarch-cute-dsl/) |
| **L38** | Lowbit Kernels for ARM CPU | Scott Roy | 仓库 `lecture_038/`（`lowbit_kernels.pdf`） | [Part 5 · 量化、稀疏与数值学](quantization-numerics/) |
| **L39** | TorchTitan | Mark Saroufim & Tianyu Liu | [YouTube 频道 ↗](https://www.youtube.com/@GPUMODE) | 视频讲座（PyTorch 原生大规模 3D 并行训练框架） |
| **L40** | FlashInfer | Zihao Ye | [YouTube 频道 ↗](https://www.youtube.com/@GPUMODE) | 视频讲座（面向 LLM 服务的高性能注意力引擎） |
| **L41** | CUDA Docs for Humans | Charles Frye | [Slides ↗](https://docs.google.com/presentation/d/15lTG6aqf72Hyk5_lqH7iSrc8aP1ElEYxCxch-tD37PE/edit#slide=id.g326210b960f_0_42) | 外链讲座（GPU Glossary 与 CUDA 文档结构化解读） |
| **L42** | Mosaic GPU | Adam Paszke | [YouTube 频道 ↗](https://www.youtube.com/@GPUMODE) | 视频讲座（JAX / Pallas 底层 Hopper GPU 编译器） |
| **L43** | 8-Bit Integer Matmul on Turing GPUs（注：README 标题留空，链接至 `lecture_042/`） | Erik Schultheis | 仓库 `lecture_042/`（`int8_mm_turing.pdf`） | [Part 5 · 量化、稀疏与数值学](quantization-numerics/) |
| **L57** | CuTE | Cris Cecka | 仓库 `lecture_057/`（`CuTe - Copy for GPUMode.pdf`） | [Part 6 · SASS、CuTe 与形式化](uarch-cute-dsl/) |
| **L67** | NCCL & NVSHMEM | Jeff Hammond | [Slides ↗](https://drive.google.com/file/d/1T8uHhFIeVa_g1oYb_O4d2Ltb8YQly1zK/view?usp=sharing) · [ParRes/Kernels ↗](https://github.com/ParRes/Kernels/tree/main/Cxx11) | 外链讲座（集合通信与单边通信延伸见 [Part 7](distributed-serving/)） |
| **L69** | Quartet: 4-bit Training | Roberto Castro & Andrei Panferov | [Paper arXiv:2505.14669 ↗](https://arxiv.org/abs/2505.14669) · [Quartet ↗](https://github.com/IST-DASLab/Quartet) · [qutlass ↗](https://github.com/IST-DASLab/qutlass) | 外链讲座（FP4/4-bit 量化训练，延伸见 [Part 5](quantization-numerics/)） |
| **L70** | Fault Tolerant Communication Collectives | mike64_t | [Slides ↗](https://docs.google.com/presentation/d/1MKB51lhNOsV-Y_hscSaJk7wZskzxft2pFJQZKyvcMyo/edit?usp=sharing) | 外链讲座（大规模集群容错集合通信） |
| **L71** | [ScaleML Series] FlexOlmo: Open Language Models for Flexible Data Use | Sewon Min | 仓库 `lecture_071/`（`ScaleML_FlexOlmo.pdf`） | [Part 7 · 多卡通信与推理优化](distributed-serving/) |
| **L72** | [ScaleML Series] Efficient & Effective Long-Context Modeling for LLMs（StreamingLLM） | Guangxuan Xiao | 仓库 `lecture_072/`（`StreamingLLM.pdf`） | [Part 3 · 注意力核函数](attention-kernels/) |
| **L74** | [ScaleML Series] Positional Encodings and PaTH Attention | Songlin Yang | 仓库 `lecture_074/`（`path_talk.pdf`） | [Part 8 · 前沿框架与跨平台后端](nextgen-dsl-backends/) |
| **L75** | [ScaleML Series] GPU Programming Fundamentals + ThunderKittens | William Brandon & Simran Arora | 仓库 `lecture_075/`（`ThunderKittens.pdf`、`GPU Programming Fundamentals.pdf`）+ [Slides 1 ↗](https://docs.google.com/presentation/d/1ypi4IjEF36PUZGOJSaFxjNzk7BpO61TicdTBBf77oqc/) | [Part 8 · 前沿框架与跨平台后端](nextgen-dsl-backends/) |
| **L78** | Iris: Multi-GPU Programming in Triton | Muhammad Awad, Muhammad Osama & Brandon Potter | 仓库 `lecture_078/`（Iris Multi-GPU Slides PDF） | [Part 7 · 多卡通信与推理优化](distributed-serving/) |
| **L79** | Mirage (MPK): Compiling LLMs into Mega Kernels | Mengdi Wu, Xinhao Cheng | 仓库 `lecture_079/`（`Mirage-2025-09-13.pdf`） | [Part 8 · 前沿框架与跨平台后端](nextgen-dsl-backends/) |
| **L84** | Numerics and AI | Paulius Micikevicius | 仓库 `lecture_084/`（`numerics-and-ai.pdf`） | [Part 5 · 量化、稀疏与数值学](quantization-numerics/) |
| **L86** | Introduction to CuTeDSL (for NVIDIA competition) | Vicki Wang | 仓库 `lecture_086/`（`cute_dsl_introduce.pdf`） | [Part 6 · SASS、CuTe 与形式化](uarch-cute-dsl/) |
| **L103** | Fundamentals of CuTe Layout Algebra and Category-theoretic Interpretation | Jack Carlisle & Jay Shah | 仓库 `lecture_103/`（`layout_algebra.pdf`） | [Part 6 · SASS、CuTe 与形式化](uarch-cute-dsl/) |
| **L104** | Gluon: Tile-Based GPU Programming with Low-Level Control | Peter Bell, Mario Lezcano, Keren Zhou | 仓库 `lecture_104/`（`gluon.pdf`） | [Part 4 · Triton、编译器与融合核](triton-compiler-fused/) |
| **L106** | HF Kernels | Hugging Face 团队 | [Slides ↗](https://docs.google.com/presentation/d/1RibAIrOJv0BcAx2QjNYHDZCrMfGYifTggtKT6uwv7CY/edit) | 外链讲座（Hugging Face 跨平台预编译核函数分发体系） |
| **L114** | PyCuTe | Cris Cecka | 仓库 `lecture_114/`（`GPUMODE_114_PyCuTe.pdf`）· [NVlabs/CuTe ↗](https://github.com/NVlabs/CuTe) | [Part 6 · SASS、CuTe 与形式化](uarch-cute-dsl/) |
| **L125** | Formalizing PTX in Lean | Ben & Tom Koska | 仓库 `lecture_125/`（`Formalizing_PTX_in_Lean.pdf`） | [Part 6 · SASS、CuTe 与形式化](uarch-cute-dsl/) |

### 上游 README 补充说明

1. **Lecture 28（Liger Kernel）配套的 5 个 Hands-on Colab Notebooks**：
   - [1. RMSNorm: Verifying Correctness and Performance ↗](https://colab.research.google.com/drive/1CQYhul7MVG5F0gmqTBbx1O1HgolPgF0M?usp=sharing)
   - [2. FusedLinearCrossEntropy: Verifying Memory Reduction ↗](https://colab.research.google.com/drive/1Z2QtvaIiLm5MWOs7X6ZPS1MN3hcIJFbj?usp=sharing)
   - [3. Convergence Comparison: Triton Kernel Patched vs. Original Model Layer-by-Layer ↗](https://colab.research.google.com/drive/1e52FH0BcE739GZaVp-3_Dv7mc4jF1aif?usp=sharing)
   - [4. Contiguity is the hidden killer ↗](https://colab.research.google.com/drive/1llnAdo0hc9FpxYRRnjih0l066NCp7Ylu?usp=sharing)
   - [5. Address int32 overflow ↗](https://colab.research.google.com/drive/1WgaU_cmaxVzx8PcdKB5P9yHB6_WyGd4T?usp=sharing)
2. **上游目录编号勘误（Lecture 42 与 Lecture 43）**：在 `upstream/README.md` 中，Lecture 42 标注为 Adam Paszke 的 *Mosaic GPU*（无本地幻灯片），而 Lecture 43（Erik Schultheis）标题留空并将 Slides 链接指向了目录 `lecture_042/`。该目录下的实际文件为 `int8_mm_turing.pdf`（*8-Bit Integer Matmul on Turing GPUs (Part I): Using Tensorcores without Inline Assembly*）。本站已将该讲完整收录于 [Part 5 · 量化、稀疏与数值学](quantization-numerics/)。
3. **关于未在 README 列出的中间讲次**：GPU MODE 社区在 YouTube 持续更新每周直播讲座，但并非每场讲座都向 `gpu-mode/lectures` 仓库提交了 PR，因此上游编号在 L43 之后呈稀疏跳跃（如 L57、L67、L69–L75、L78–L79、L84、L86、L103–L106、L114、L125）。完整视频归档可直接检索 [@GPUMODE YouTube 频道](https://www.youtube.com/@GPUMODE)。

<div class="next-section">准备开始动手写第一个 CUDA 核函数？直接进入 <a href="cuda-basics-profiling/">Part 1：CUDA 入门、PyTorch 集成与 Profiling（L1–L5） →</a></div>
