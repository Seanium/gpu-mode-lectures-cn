本讲为 GPU MODE 第 29 讲 **《Triton Internals — 从 Python AST 到 MLIR 与 PTX》**（主讲人：Kapil Sharma，Meta 推荐与排序基础设施软件工程师）。讲座系统拆解了 Triton 编译器的底层机制：先以 NVIDIA 官方 NVCC 工具链为参照，梳理宿主/设备代码分离与 `cicc` / `ptxas` 两阶段编译；随后以经典的向量加法内核 `add_kernel` 为贯穿案例，完整剖析 Triton 如何将 Python DSL 经由 **MLIR（TTIR → TTGIR）**、**LLVM IR**、**PTX** 编译为 **CUBIN/SASS** 及 C/CUDA Driver API 启动器，并深入讲解 Common Passes、Triton Passes、Triton GPU Passes（含 `TritonGPUAccelerateMatmul` 的 TableGen 定义与 C++ 实现源码），最后附上随堂代码 `vector_add.py` 与 AOT 编译产物 `add_kernel.9969bdda_0123.h/.c` 的逐行解析。

---

## 一、讲者简介、讲座定位与议程（Slides 1–4）

### 1.1 讲者信息与背景

- **主讲人**：Kapil Sharma（Software Engineer @ Meta），专注于推荐系统与排序（RecSys / Ranking）底层基础设施研发。
- **社区与开源主页**：
  - Discord：`@sk4301`
  - LinkedIn：[https://www.linkedin.com/in/sharma-k/](https://www.linkedin.com/in/sharma-k/)
  - Twitter：`@kapil_sh_`
  - GitHub：[https://github.com/kapilsh](https://github.com/kapilsh)

### 1.2 本讲定位与前置脉络

- **承接 GPU MODE 前序 Triton 系列讲座**：此前社区已系统介绍过 Triton 101（入门实战）、Fusing Kernels（融合算子，见 Lecture 18）以及 Liger Kernels 等应用实践。
- **为什么研究者青睐 Triton**：Triton 以面向数据块（Tile/Block）的 Python 编程抽象极大降低了高性能 GPU 内核的开发门槛，当前正处于从 **研究（Research）大规模走向生产（Production）** 的加速阶段。
- **Triton 究竟是什么**：在简洁的 Python DSL 表面之下，Triton 实际上是一套高度复杂的 **编译器与代码生成基础设施（compiler/codegen machinery）**。在现代 PyTorch 技术栈中，端到端执行链路表现为：

$$\text{PyTorch} \longrightarrow \texttt{torch.compile} \longrightarrow \text{Triton Kernels} \longrightarrow \text{Target Hardware (GPU / Accelerator)}$$

- **配套深度文字博客（作者系列文章）**：
  - [Deep Dive into Triton Internals — Part 1](https://www.kapilsharma.dev/posts/deep-dive-into-triton-internals/)
  - [Deep Dive into Triton Internals — Part 2](https://www.kapilsharma.dev/posts/deep-dive-into-triton-internals-2/)
  - [Deep Dive into Triton Internals — Part 3](https://www.kapilsharma.dev/posts/deep-dive-into-triton-internals-3/)

### 1.3 完整议程（Agenda）

![Slide 4：Triton 编译器内部剖析讲座议程配图](/assets/images/l029_Tritoncompiler.jpeg)

1. **CUDA Compilation（CUDA 编译流程）**：NVCC 工具链、宿主与设备代码分离及设备端两阶段编译。
2. **Triton Compilation（Triton 编译架构）**：多阶段 IR 降级管线与多硬件后端支持。
3. **Example（实战案例 `add_kernel`）**：AOT 离线编译产物、磁盘缓存目录与 ELF/PTX/SASS 逆向分析工具。
4. **JIT Compilation（即时编译与运行时加载）**：`compiled_kernel.asm` 检视、缓存管理器与动态库加载流程。
5. **Triton and MLIR（Triton 与 MLIR 架构）**：方言（Dialect）、TableGen 与常见优化 Pass 体系。
6. **IR Walkthrough（逐行 IR 解读）**：`add_kernel` 的完整 TTGIR 文本与 SSA 数据流可视化图。
7. **Example MLIR Pass（MLIR Pass 源码实例）**：`TritonGPUAccelerateMatmul` 的 TableGen 定义与 C++ 贪心模式重写实现。
8. **Live Coding（现场编码，视时间允许）**：在 Triton 编译器中新增自定义 Compiler Pass。

---

## 二、CUDA 编译工具链：NVCC 剖析（Slides 5–8）

为了理解 Triton 编译器在底层究竟替代和重构了哪些环节，讲座首先回顾了标准 CUDA 程序经由 **NVCC（NVIDIA CUDA Compiler）** 编译为可执行文件的完整过程。

### 2.1 宿主与设备代码分离（Host vs. Device Code Splitting）

![NVCC 总体编译分流架构：.cu 源文件在 NVCC 中拆分为 Host Code Processing 与 Device Code Processing，最终通过 .cudafe1.stub.c 与 .fatbin.c 汇合并由链接器生成可执行文件](/assets/images/l029_image_0.png)

- NVCC 会将 `.cu` 源文件中的 **宿主代码（Host code，即运行在 CPU 上的 C/C++ 代码）** 与 **设备代码（Device code，即运行在 GPU 上的 CUDA Kernels）** 分离处理。
- 宿主代码交由标准外部 C/C++ 编译器（如 `g++` 或 `clang`）编译为目标文件（`.o` / `.obj`）。
- 设备代码被编译为 **PTX**（虚拟指令集）与 **CUBIN**（特定微架构的 GPU 机器码），打包为 fatbinary 后嵌入宿主目标文件。
- 总体而言，NVCC 负责驱动 `.cu` 文件面向 GPU 执行的编译与封装，而纯 `.cpp` 宿主代码直接交由标准 C++ 编译器处理。

![Slide 6：NVCC 宿主代码处理细节——.cu 经 C++ 预处理器生成 .cpp4.ii，再由 cudafe++ 生成 .cudafe1.cpp 并包含由设备端产物汇聚而来的 .cudafe1.stub.c 和 .fatbin.c，最终由 C++ 编译器编译为 .o/.obj](/assets/images/l029_image_1.png)

### 2.2 NVCC 内部结构（GTC 官方架构图）

![Slide 7：GTC 官方 NVCC 结构图——输入 a.cu 经由 CUDA C++ Front End 分离出 Host C++ Code 与设备端 C code；设备端进入基于 LLVM 的高级优化器兼 PTX 生成器 CICC 输出 PTX Assembly，再经由 PTXAS 汇编为 GPU Machine Code，最终与 Host C++ Code 一同交由 Host Compiler 产出 CUDA Executable](/assets/images/l029_nvcc_structure.png)

该架构图明确了 NVCC 的三个核心概念：

- **NVCC**：CUDA 编译驱动器（CUDA compiler driver）。
- **CICC**：基于 LLVM 的高级优化器与 PTX 代码生成器（LLVM-based high level optimizer and PTX generator）。
- **PTX**：并行线程执行虚拟指令集（Parallel Thread Execution, Virtual Instruction Set），屏蔽不同世代物理 GPU 微架构差异。

### 2.3 设备代码两阶段处理（Device Code Processing）

![Slide 8：NVCC 设备代码处理细节——.cu 经 C++ 预处理器输出 .cpp1.ii，随后进入 cicc 生成 .ptx，再传入 ptxas 生成 .cubin；fatbinary 将 .ptx 与 .cubin 打包为 .fatbin.c，并通过 .cudafe1.stub.c 注入宿主端编译管线](/assets/images/l029_image_2.png)

NVCC 处理设备代码分为两个关键阶段：

1. **第一阶段（前端预处理与 LLVM 优化）**：通过 C++ 预处理器生成 `.cpp1.ii` 中间形式，送入 `cicc` 程序执行高级 IR 优化并生成 **PTX** 虚拟汇编。
2. **第二阶段（目标微架构汇编）**：将 PTX 传入汇编器 `ptxas`，针对具体 SM 计算能力（Compute Capability）完成物理寄存器分配、指令调度与编码，产出实际 GPU 硬件机器码 **SASS**（封装在 `.cubin` 中）。
3. **在线对照工具**：主讲人提供了 [Godbolt CUDA 编译示例](https://godbolt.org/z/GcYKT7cfo) 用于直接观察源码到 PTX/SASS 的映射。

在涉及跨 `.cu` 文件的分离编译（Separate Compilation）时，NVCC 还会进一步调用设备链接器 `nvlink` 完成设备侧符号链接，全貌如下图所示：

![补充架构图：包含多虚拟/物理架构重复编译以及 nvlink 设备端链接（a_dlink.cubin / a_dlink.fatbin.c / a_dlink.reg.c / link.stub）的完整 NVCC 编译与链接管线](/assets/images/l029_cuda_compile.jpg)

---

## 三、Triton 编译架构总览（Slides 9–10）

与 NVCC 从 C++ 前端进入 `cicc` 不同，Triton 直接从 Python DSL 出发，构建了面向张量分块（Block-level）的多级编译管线。

![Slide 9：Triton 从 Python DSL 到 PTX 的多阶段降级示例——Python @jit 函数经 AST Visitor 生成 Triton-IR，再由 Triton Compiler 降至 LLVM-IR，最终通过 libLLVM 生成目标 PTX 代码](/assets/images/l029_triton-python-to-ptx.png)

### 3.1 Triton 编译核心特征

- Triton 编译器接收 Python DSL 编写的核函数，经过多级 IR 转换与优化，最终编译生成 **CUBIN / fatbinary**。
- 生成的可执行 CUBIN 会被 **内联加载（loaded inline）** 到运行时的 CUDA 核函数上下文中。
- **CUBIN 的二进制本质**：CUBIN 是一个标准的 [ELF 格式文件](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#what-is-a-cuda-binary)（Executable and Linkable Format），内部包含可供 GPU 直接执行的 CUDA SASS 机器码、常量段、共享内存描述、符号表及调试信息。

### 3.2 多硬件后端架构（PyTorch Conference 架构图）

![Slide 10：PyTorch Conference 展示的 Triton 编译器多后端架构（来源：youtube.com/watch?v=AtbnRIzpwho）——Triton Language 经 Triton IR 向下分叉：NVIDIA 路径为 Triton GPU IR → LLVM → PTX → SASS；AMD 路径为 Triton GPU IR* → LLVM → AMD GPU ISA；Intel/CPU 路径为 Triton GPU IR* → SPIRV → Intel GPU ISA / X86；通用加速器路径经 Linalg 降级至 Accelerators](/assets/images/l029_triton-compiler-pytorch-conf.png)

依托 MLIR 的多方言分层抽象，Triton 前端生成的硬件无关 **Triton IR** 可对接多类异构计算后端：

![Triton 多方言后端拓扑图：顶层 Triton IR 可分别降级至 TritonGPU（经 LLVM 生成面向 Intel 的 SYCL、面向 NVIDIA 的 PTX、面向 AMD 的 HSA）、Vector（面向 CPU）、LinAlg（面向 CPU 与专用加速器）以及其他定制加速器方言](/assets/images/l029_backends.png)

---

## 四、核心示例：`add_kernel` 与 AOT / JIT 编译产物（Slides 11–15）

### 4.1 向量加法核函数定义与离线（AOT）编译命令

讲座采用经典的向量加法内核 `add_kernel` 演示如何显式触发编译并导出全部中间产物：

```python
@triton.jit
def add_kernel(x_ptr,
               y_ptr,
               output_ptr,
               n_elements,
               BLOCK_SIZE: tl.constexpr,
               ):
    pid = tl.program_id(axis=0)  # We use a 1D launch grid so axis is 0.
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    tl.store(output_ptr + offsets, output, mask=mask)
```

从源码克隆并安装 Triton 后，可使用自带的 AOT 编译脚本 `triton/tools/compile.py` 将核函数编译为独立的 C/H 启动文件，并同时将各阶段 IR 写入 `TRITON_CACHE_DIR=~/.triton/cache`：

```shell
$ # clone triton repo and install from source
$ # Dumps generated code to TRITON_CACHE_DIR=~/.triton/cache
$ python3 ../../triton/python/triton/tools/compile.py \
  --kernel-name add_kernel \
  --signature "*fp32,*fp32,*fp32,i32,64" \
  --grid=1024,1024,1024 \
  vector_add.py
```

其中 `--signature "*fp32,*fp32,*fp32,i32,64"` 指定了 5 个参数的编译期签名：三个指向 `fp32` 的设备指针、一个 `i32` 标量 `n_elements`，以及编译期常量 `BLOCK_SIZE = 64`。

### 4.2 磁盘输出产物与缓存目录结构

执行上述 AOT 命令后，当前目录会生成包含内嵌 CUBIN 字节数组与 CUDA Driver API 启动逻辑的 `.c` / `.h` 文件；同时在 `~/.triton/cache/<hash>/` 目录下保留完整的 5 阶段编译产物与元数据 JSON：

```shell
$ ll | grep add_kernel
-rw-rw-r--  1 ksharma ksharma  36K Aug  1 22:55 add_kernel.9969bdda_0123.c
-rw-rw-r--  1 ksharma ksharma  501 Aug  1 22:55 add_kernel.9969bdda_0123.h

$ ll ~/.triton/cache/z8LaDnJEt9PBQ6kqB-fckHL71-x-aUysRw-hpmbeuJc
total 36K
-rw-rw-r-- 1 ksharma ksharma 5.5K Sep 11 07:27 add_kernel.cubin
-rw-rw-r-- 1 ksharma ksharma  686 Sep 11 07:27 add_kernel.json
-rw-rw-r-- 1 ksharma ksharma 4.1K Sep 11 07:27 add_kernel.llir
-rw-rw-r-- 1 ksharma ksharma 3.0K Sep 11 07:27 add_kernel.ptx
-rw-rw-r-- 1 ksharma ksharma 3.5K Sep 11 07:27 add_kernel.ttgir
-rw-rw-r-- 1 ksharma ksharma 3.1K Sep 11 07:27 add_kernel.ttir
-rw-rw-r-- 1 ksharma ksharma  679 Sep 11 07:27 __grp__add_kernel.json
```

主讲人同时在 GitHub Gist 中公开了全部产物样例：

- AOT C/H 启动器：[add_kernel.9969bdda_0123.c](https://gist.github.com/kapilsh/23599d68a4e3e8af7ae46ccc670ed444)、[add_kernel.9969bdda_0123.h](https://gist.github.com/kapilsh/16d1218c0629242bb7e9b613609129dd)（详见本文第八节完整源码解析）
- 全链路 IR 产物：[Triton IR (.ttir)](https://gist.github.com/kapilsh/e8f09e8ed4f2f3bcfe13dd4bd099e270#file-add_kernel-ttir) · [Triton GPU IR (.ttgir)](https://gist.github.com/kapilsh/e8f09e8ed4f2f3bcfe13dd4bd099e270#file-add_kernel-ttgir) · [LLVM IR (.llir)](https://gist.github.com/kapilsh/e8f09e8ed4f2f3bcfe13dd4bd099e270#file-add_kernel-llir) · [PTX (.ptx)](https://gist.github.com/kapilsh/e8f09e8ed4f2f3bcfe13dd4bd099e270#file-add_kernel-ptx) · [CUBIN (.cubin)](https://gist.github.com/kapilsh/e8f09e8ed4f2f3bcfe13dd4bd099e270#file-add_kernel-cubin)

### 4.3 CUBIN 二进制分析工具链

由于 `.cubin` 本质为 ELF 文件，开发者可以使用标准 Linux 与 NVIDIA 二进制工具对其进行深度检查：

- **查看 ELF 节表、符号与段信息**：`readelf -a add_kernel.cubin`
- **反汇编 SASS 并导出内嵌 PTX**：`cuobjdump add_kernel.cubin -sass -ptx`（参见 [cuobjdump 官方文档](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#command-line-options)）
- **带源码行号信息的深度 SASS 反汇编**：`nvdisasm -gi add_kernel.cubin`（参见 [nvdisasm 官方文档](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#nvdisasm)）
- 关于 Python 绑定的更多底层实现细节，可参考讲者博客 [Part 2](https://www.kapilsharma.dev/posts/deep-dive-into-triton-internals-2/)。

### 4.4 JIT 编译内核与运行时加载机制

在日常 Python JIT 调用场景中，开发者无需手动翻找磁盘缓存目录，直接从核函数调用返回的 `CompiledKernel` 对象的 `.asm` 字典即可提取所有阶段产物：

```python
size = 1024
x = torch.rand(size, device='cuda')
y = torch.rand(size, device='cuda')
grid = lambda meta: (triton.cdiv(size, meta['BLOCK_SIZE']),)

output = torch.empty_like(x)
compiled_kernel = add_kernel[grid](x, y, output, size, BLOCK_SIZE=1024)

# to get all the codegen keys
print(compiled_kernel.asm.keys())
# dict_keys(['llir', 'ttgir', 'ttir', 'ptx', 'cubin'])
```

JIT 编译与启动的内在运行链路如下：

1. **多层代码生成流水线**：

$$\text{Python DSL} \longrightarrow \text{IR (TTIR / TTGIR / LLIR)} \longrightarrow \text{PTX} \longrightarrow \text{CUBIN / fatbinary} \longrightarrow \texttt{launcher.so}$$

2. **磁盘缓存管理**：通过 [Cache Manager](https://github.com/triton-lang/triton/blob/4348109b0a8e1aac748aa9b1bbbcd858e9488940/python/triton/runtime/cache.py#L50-L71) 按内核哈希将编译结果持久化到 `TRITON_CACHE_DIR`，运行时以 fatbinary（cubin）形式内联加载。
3. **硬件驱动封装**：每种目标硬件均配有对应后端驱动，以原生 C 扩展模块的形式向 Python 暴露接口；NVIDIA 后端通过 CUDA Driver API 将 cubin 载入设备上下文（见 [`third_party/nvidia/backend/driver.c`](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.c#L389-L406)）。
4. **动态编译并导出的共享库**：
   - [`cuda_utils.so`](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.py#L72-L86)：封装设备查询、模块加载等底层 CUDA Driver 工具函数。
   - [`__triton_launcher.so`](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.py#L413-L426)：针对特定内核签名动态生成并编译的 C 扩展启动器，避免 Python 层逐参数打包开销。
5. **关键构建源码指针**：
   - [`compile_module_from_src`](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.py#L48-L64)
   - [`triton.runtime.build`](https://github.com/triton-lang/triton/blob/main/python/triton/runtime/build.py#L21-L80)

---

## 五、Triton 与 MLIR 基础设施及 Pass 体系（Slides 16–23）

![Slide 16：过渡页配图 "ONE DOES NOT SIMPLY HAND WRITE IR"——引出为何现代编译器必须依托 MLIR 与自动化 Pass 基础设施构建 IR 变换](/assets/images/l029_94y3lu.jpg)

### 5.1 为什么 Triton 深度拥抱 MLIR

- **2022 年架构重构**：Triton 在 [PR #1004](https://github.com/triton-lang/triton/pull/1004) 中彻底从零重写了编译器后端，全面迁移至 **MLIR（Multi-Level Intermediate Representation）**。
- **MLIR 的定位**：MLIR 是 LLVM 生态下的现代优化编译器基础设施，既包含可扩展的 [IR 规范](https://mlir.llvm.org/docs/Passes/)，也提供了一整套用于模式匹配与图变换的工具库。
- **方言（Dialects）机制**：方言是扩展和融入 MLIR 生态的核心手段，允许编译器在 MLIR 框架之上定义特定领域的自定义 DSL/IR（如 Triton 的 `tt` 方言与 `ttg` 方言）。
- **行业先驱与学习资料**：TensorFlow 是首个大规模采用 MLIR 的主流机器学习框架（推荐参考视频：[MLIR applied to ML Frameworks](https://www.youtube.com/watch?v=R5LLIj8EMxw)）。
- **TableGen 声明式代码生成**：Triton 的全部 MLIR 方言、算子与 Pass 均借助 LLVM TableGen 生成繁琐的 C++ 样板代码（推荐阅读：[MLIR — Using TableGen for Passes](https://www.jeremykun.com/2023/08/10/mlir-using-tablegen-for-passes/)）。
- **调试利器 `MLIR_ENABLE_DUMP=1`**：设置环境变量后，Triton 会在每一个 MLIR Pass 执行完毕后将当前完整的 IR 转储到标准错误输出，便于逐 Pass 追踪优化效果：

```shell
MLIR_ENABLE_DUMP=1 python vector_add.py
```

### 5.2 MLIR 工作机制最小示例（CSE 与 DCE）

在 C++ 中构建并运行一个 MLIR Pass 管线只需创建 `ModuleOp` 和 `PassManager`，向管线中按序注册 Pass 并调用 `pm.run(module)`：

```cpp
mlir::ModuleOp module = mlir::ModuleOp::create(mlir::UnknownLoc::get());
mlir::PassManager pm(module);

// Add some passes
pm.addPass(mlir::createCSEPass());
pm.addPass(mlir::createDeadCodeEliminationPass());

pm.run(module);
```

以等价的 Python 逻辑为例，**公共子表达式消除（CSE）** 与 **死代码消除（DCE）** 会执行如下变换：

```python
# 优化前
def foo(b, c):
  a = b + c
  d = b + c # 冗余计算 -> 经 CSE 替换为 a
  e = 2 * a # 结果未被使用 -> 经 DCE 消除
  return d
```

经优化后简化为：

```python
# 优化后
def foo(b, c):
  a = b + c
  d = a
  return d
```

### 5.3 MLIR 通用优化（Common Passes）

Triton 直接复用了 MLIR 内置的多项经典编译器优化 Pass（参见 [MLIR Common Passes Doxygen](https://mlir.llvm.org/doxygen/namespacemlir.html)），并通过 pybind11 暴露给 Python 侧的编译管线编排代码：

```cpp
void init_triton_passes_common(py::module &&m) {
  using namespace mlir;
  ADD_PASS_WRAPPER_0("add_sccp", createSCCPPass);
  ADD_PASS_WRAPPER_0("add_symbol_dce", createSymbolDCEPass);
  ADD_PASS_WRAPPER_0("add_inliner", createInlinerPass);
  ADD_PASS_WRAPPER_0("add_canonicalizer", createCanonicalizerPass);
  ADD_PASS_WRAPPER_0("add_cse", createCSEPass);
  ADD_PASS_WRAPPER_0("add_licm", createLoopInvariantCodeMotionPass);
}
```

这些 Pass 涵盖稀疏条件常量传播（SCCP）、符号级死代码消除（SymbolDCE）、函数内联（Inliner）、规范化（Canonicalizer）、公共子表达式消除（CSE）以及循环不变量外提（LICM）。

### 5.4 Triton 方言专属优化（Triton Passes / TTIR 层）

在硬件无关的 TTIR（Triton Dialect）阶段，编译器会运行一系列面向张量块语义的专属 Pass（参考 TableGen 定义：[Triton Passes.td](https://github.com/triton-lang/triton/blob/576426bccfb9a2c90f2abaa405995738d4a79403/include/triton/Dialect/Triton/Transforms/Passes.td#L27)）：

- **`TritonCombineOps`（算子合并）**：
  - 累加器融合：`dot(a, b, 0) + c => dot(a, b, c)`
  - 指针偏移折叠：`addptr(addptr(ptr, idx0), idx1) => addptr(ptr, AddI(idx0, idx1))`
- **`TritonReorderBroadcast`（广播与 Splat 重排）**：将 `broadcast` / `splat` 后移至逐元素算子之后，减少张量级冗余计算量：
  - `elementwise(broadcast(a)) => broadcast(elementwise(a))`
  - `elementwise(splat(a), splat(b), ...) => splat(elementwise(a, b, ...))`
- **`TritonRewriteTensorPointer`（张量指针重写）**：将高层块指针抽象降级为显式基址与偏移量计算；经过此 Pass 后，`tt.make_tensor_ptr` 与 `tt.advance` 算子将完全消失。
- **`TritonLoopUnroll`（循环展开）**：依据 `tt.loop_unroll_factor` 属性对 SCF（Structured Control Flow）结构化循环执行静态展开。

### 5.5 Triton GPU 方言优化管线（Triton GPU Passes / TTGIR 层）

从 TTIR 降级到硬件感知的 **TTGIR（TritonGPU Dialect）** 时，NVIDIA 后端在 `make_ttgir` 中组装了面向特定计算能力（`capability`）的 GPU 专属 Pass 序列：

```python
def make_ttgir(mod, metadata, opt, capability):
    ...truncated...
    # TTIR -> TTGIR
    pm = ir.pass_manager(mod.context)
    pm.enable_debug()
    ...truncated...
    nvidia.passes.ttnvgpuir.add_plan_cta(pm, cluster_info)
    passes.ttgpuir.add_remove_layout_conversions(pm)
    passes.ttgpuir.add_optimize_thread_locality(pm)
    passes.ttgpuir.add_accelerate_matmul(pm)
    passes.ttgpuir.add_remove_layout_conversions(pm)
    passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
    passes.common.add_cse(pm)
    if capability // 10 >= 8:
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)
        passes.ttgpuir.add_pipeline(pm, opt.num_stages)
    ...truncated...
    pm.run(mod)
    return mod
```

参考 TableGen 定义：[Triton GPU Passes.td](https://github.com/triton-lang/triton/blob/main/include/triton/Dialect/TritonGPU/Transforms/Passes.td)、[Triton NVIDIA Passes.td](https://github.com/triton-lang/triton/blob/main/include/triton/Dialect/TritonNvidiaGPU/Transforms/Passes.td)。

Triton GPU 阶段涵盖的核心硬件优化 Pass 包括：

- **访存合并（Coalescing）**：推导最优 `sizePerThread` 与维度顺序，确保同 Warp 线程发出连续且向量化的全局内存事务。
- **FP32 矩阵乘优化（F32 dot product optimization）**：针对单精度矩阵乘选择 TF32 或分解精度指令路径。
- **CTA 规划（CTA planning）**：在多 CTA Cluster 架构（如 Hopper sm_90）上规划 CTA 间张量切分与多播布局。
- **线程局部性优化（Thread locality）**：减少跨线程/跨 Warp 的非必要数据搬移。
- **矩阵乘硬件加速（Matrix multiplication acceleration）**：将 `tt.dot` 的输入/输出布局转换为匹配 Tensor Core（MMA / WGMMA）的硬件布局。
- **点积操作数优化（Optimization of dot operands）**：优化进入 Tensor Core 前的操作数加载路径与共享内存/寄存器布局（如 `capability >= 80` 时利用 Ampere/Hopper 特性）。
- **数据去重（Data de-duplication）**：消除冗余的布局转换与公共表达式（结合 `remove_layout_conversions` 与 `cse`）。
- **指令重排与软件流水线（Instructions reordering / Pipelining）**：在 `capability // 10 >= 8` 架构上结合 `opt.num_stages` 插入异步拷贝流水线以隐藏全局访存延迟。
- **TMA 降级（TMA lowering）**：在 Hopper 及更新架构上将块级张量加载降级为 Tensor Memory Accelerator 硬件指令。

---

## 六、逐行 IR 剖析：`add_kernel` 的 TTGIR 与数据流图（Slides 24–29）

以下为 `BLOCK_SIZE=1024`、`num_warps=4`、目标架构 `cuda:89`（Ada Lovelace，如 RTX 4090 / L40）时 `add_kernel` 生成的完整 TTGIR（原始 [Gist 链接](https://gist.github.com/kapilsh/cee55b221d7f91dc64fbac46f018163c)）：

```mlir
#blocked = #triton_gpu.blocked<{
  sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]
}>
#loc = loc("/home/ksharma/dev/git/triton/python/tutorials/01-vector-add.py":28:0)
module attributes {
  "triton_gpu.num-ctas" = 1 : i32,
  "triton_gpu.num-warps" = 4 : i32,
  triton_gpu.target = "cuda:89",
  "triton_gpu.threads-per-warp" = 32 : i32} {
      tt.func public @add_kernel(
        %arg0: !tt.ptr<f32> {tt.divisibility = 16 : i32} ...,
        %arg1: !tt.ptr<f32> {tt.divisibility = 16 : i32} ...,
        %arg2: !tt.ptr<f32> {tt.divisibility = 16 : i32} ...,
        %arg3: i32 {tt.divisibility = 16 : i32} ...) attributes {noinline = false} {
    %c1024_i32 = arith.constant 1024 : i32 loc(#loc1)
    %0 = tt.get_program_id x : i32 loc(#loc2)
    %1 = arith.muli %0, %c1024_i32 : i32 loc(#loc3)
    %2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked> loc(#loc4)
    %3 = tt.splat %1 : i32 -> tensor<1024xi32, #blocked> loc(#loc5)
    %4 = arith.addi %3, %2 : tensor<1024xi32, #blocked> loc(#loc5)
    %5 = tt.splat %arg3 : i32 -> tensor<1024xi32, #blocked> loc(#loc6)
    %6 = arith.cmpi slt, %4, %5 : tensor<1024xi32, #blocked> loc(#loc6)
    %7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc7)
    %8 = tt.addptr %7, %4 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked> loc(#loc7)
    %9 = tt.load %8, %6 : tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc8)
    %10 = tt.splat %arg1 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc9)
    %11 = tt.addptr %10, %4 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked> loc(#loc9)
    %12 = tt.load %11, %6 : tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc10)
    %13 = arith.addf %9, %12 : tensor<1024xf32, #blocked> loc(#loc11)
    %14 = tt.splat %arg2 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc12)
    %15 = tt.addptr %14, %4 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked> loc(#loc12)
    tt.store %15, %13, %6 : tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc13)
    tt.return loc(#loc14)
  } loc(#loc)
} loc(#loc)
```

按照讲座的四个逻辑分段拆解该 TTGIR：

### 6.1 模块级硬件属性（Module Attributes）

```mlir
module attributes {
  "triton_gpu.num-ctas" = 1 : i32,
  "triton_gpu.num-warps" = 4 : i32,
  triton_gpu.target = "cuda:89",
  "triton_gpu.threads-per-warp" = 32 : i32
}
```

顶部属性指定了物理执行拓扑：单个 CTA（Cluster 大小为 1）、每个 CTA 启动 4 个 Warp、每 Warp 包含 32 个线程（即每线程块 $4 \times 32 = 128$ 个线程），目标架构为 `sm_89`。同时，每个函数参数上标注了 `{tt.divisibility = 16 : i32}`，告诉后端基地址和长度均按 16 元素/字节对齐，从而允许安全生成 128-bit 向量化访存指令（`sizePerThread = [4]` 对应每次连续读写 4 个 `f32`，即 16 字节）。

### 6.2 程序 ID 与索引区间构造（Program ID & Range Creation）

```mlir
%c1024_i32 = arith.constant 1024 : i32
%0 = tt.get_program_id x : i32
%1 = arith.muli %0, %c1024_i32 : i32
%2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
```

对应 Python 中的 `pid = tl.program_id(axis=0)`、`block_start = pid * BLOCK_SIZE` 与 `tl.arange(0, BLOCK_SIZE)`。编译期常量 `BLOCK_SIZE=1024` 已被固化为 `arith.constant 1024` 以及张量类型 `tensor<1024xi32, #blocked>` 的静态形状。

### 6.3 标量广播与算术运算（Splat & Add Ops）

```mlir
%3 = tt.splat %1 : i32 -> tensor<1024xi32, #blocked>
%4 = arith.addi %3, %2 : tensor<1024xi32, #blocked>
...
%13 = arith.addf %9, %12 : tensor<1024xf32, #blocked> loc(#loc11)
```

在强类型的 MLIR IR 中，标量 `block_start`（`%1`）不能直接与张量 `%2` 相加，因此前端显式插入 `tt.splat` 将标量扩展为同形状、同 `#blocked` 布局的 1024 维张量，再调用 `arith.addi` 计算偏移量 `offsets`（`%4`）；同理，向量加法 `x + y` 映射为 `arith.addf`。

### 6.4 指针算术、掩码加载与写回（Load & Store Ops）

```mlir
%7 = tt.splat %arg0 : !tt.ptr<f32> -> tensor<1024x!tt.ptr<f32>, #blocked>
%8 = tt.addptr %7, %4 : tensor<1024x!tt.ptr<f32>, #blocked>, tensor<1024xi32, #blocked>
%9 = tt.load %8, %6 : tensor<1024x!tt.ptr<f32>, #blocked>
...
%12 = tt.load %11, %6 : tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc10)
...
tt.store %15, %13, %6 : tensor<1024x!tt.ptr<f32>, #blocked> loc(#loc13)
tt.return
```

基址指针 `%arg0`、`%arg1`、`%arg2` 分别经 `tt.splat` 扩展为指针张量，再由 `tt.addptr` 加上偏移张量 `%4`，最终携带布尔掩码 `%6`（来自 `arith.cmpi slt`）执行 `tt.load` 与 `tt.store`，并以 `tt.return` 结束核函数。

### 6.5 MLIR SSA 数据流可视化

![Slide 29：add_kernel 的 MLIR SSA 数据流图可视化——每个外框标注对应的 Python 源码语句，内部灰色节点展示精确的 MLIR SSA 指令（%c1024_i32、%0 至 %15、tt.store、tt.return）及其操作数依赖边](/assets/images/l029_mlir_visualized.png)

---

## 七、GPU MLIR Pass 源码实例：`TritonGPUAccelerateMatmul` 与现场编码（Slides 30–34）

### 7.1 TableGen 声明式 Pass 定义

在 Triton 源码中，新增一个 MLIR Pass 首先在 `.td` 文件中通过 TableGen 声明名称、作用范围（`mlir::ModuleOp`）、摘要、详细描述以及所依赖的方言（[GitHub 代码检索链接](https://github.com/search?q=repo%3Atriton-lang%2Ftriton%20TritonGPUAccelerateMatmul&type=code)）：

```tablegen
def TritonGPUAccelerateMatmul : Pass<"tritongpu-accelerate-matmul", "mlir::ModuleOp"> {
  let summary = "accelerate matmul";

  let description = [{
    Optimize the input/output layout of `dot` instruction to make them compatible hardware accelerators
    (e.g., Nvidia tensor cores)
  }];

  let dependentDialects = ["mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::nvidia_gpu::TritonNvidiaGPUDialect",
                           "mlir::triton::TritonDialect"];
}
```

构建系统会自动调用 `mlir-tblgen`，据此生成可供 C++ 开发者继承的基类 `impl::TritonGPUAccelerateMatmulBase`。

### 7.2 C++ Pass 实现类解析

Pass 开发者继承生成的基类，重写 `runOnOperation()` 核心入口函数：

```cpp
class TritonGPUAccelerateMatmulPass
    : public impl::TritonGPUAccelerateMatmulBase<
          TritonGPUAccelerateMatmulPass> {
public:
  using impl::TritonGPUAccelerateMatmulBase<
      TritonGPUAccelerateMatmulPass>::TritonGPUAccelerateMatmulBase;

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    ModuleOp m = getOperation();

    auto computeCapability = getNVIDIAComputeCapability(m);

    // https://mlir.llvm.org/doxygen/classmlir_1_1RewritePatternSet.html
    mlir::RewritePatternSet patterns(context);
    patterns.add<BlockedToMMA>(context, computeCapability);
    // https://mlir.llvm.org/doxygen/namespacemlir.html#a98d1a56c5c6dd1c979fb0b0b9abf705f
    if (applyPatternsAndFoldGreedily(m, std::move(patterns)).failed()) {
      // https://mlir.llvm.org/doxygen/classmlir_1_1Pass.html#acbe6c01eab0d182f9dde665ea9708d01
      signalPassFailure();
    }
    // Now that we have picked the mma type, decompose dot that are not natively
    // supported.
    decomposeMixedModeDotOp(m, computeCapability);
  }
};
```

其核心执行步骤清晰展示了 MLIR 模式重写引擎的典型范式：

1. **提取目标硬件能力**：调用 `getNVIDIAComputeCapability(m)` 读取模块属性中的计算能力（如 `80`、`89`、`90`）。
2. **注册模式重写集合**：构造 `mlir::RewritePatternSet`，向其中添加 `BlockedToMMA` 重写模式，将 `tt.dot` 的输入与输出布局由通用 `#blocked` 转换为适配硬件 Tensor Core 的 MMA 布局（`#nvidia_mma` / `#dot_op`）。
3. **贪心迭代应用与常量折叠**：调用 `applyPatternsAndFoldGreedily(m, std::move(patterns))` 对模块内所有匹配算子执行贪心重写；若收敛失败则调用 `signalPassFailure()` 报错退出。
4. **混合精度分解**：在选定 MMA 指令类型后，调用 `decomposeMixedModeDotOp(m, computeCapability)` 将硬件无法原生直接支持的混合精度 `dot`（例如 `FP8 × FP16` 或 `INT4 × FP16`）分解为显式类型转换与原生 MMA 算子。

### 7.3 现场编码与参考资料（Slides 32–34）

![Slide 32：Live Coding 环节插图——在讲座现场演示调试 Triton IR 与新增自定义 MLIR Pass 的端到端流程](/assets/images/l029_livecoding.jpeg)

讲座最后汇总了主讲人深入研究 Triton 内部机制所参考的全部核心文献与源码资料：

- **Triton Source Code**：直接阅读上游源码（讲者核心方法论）
- [Original Triton Paper（Tillet, Kung, Cox, MAPL 2019）](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)
- [Triton Official Dialect Docs](https://triton-lang.org/main/dialects/dialects.html)
- [MLIR Official Documentation](https://mlir.llvm.org/docs/)
- [Technical Overview of Triton（Keren Zhou, BSC Slides）](https://www.jokeren.tech/slides/Triton_bsc.pdf)
- [Lei Mao's Technical Blog](https://leimao.github.io/)
- [OpenJDK Babylon Project — Triton Article](https://openjdk.org/projects/babylon/articles/triton)
- [Towards Agile Development of Efficient Deep Learning Operators（Keren Zhou, Intel Slides）](https://www.jokeren.tech/slides/triton_intel.pdf)
- [The Process of a CUDA Program Compilation Using the NVCC Toolchain](https://hpcgpu.mini.pw.edu.pl/cuda-compilation-toolchain/)
- [MLIR — Using TableGen for Passes（Jeremy Kun）](https://www.jeremykun.com/2023/08/10/mlir-using-tablegen-for-passes/)

---

## 八、随堂源码与 AOT 生成文件完整解析

本讲上游仓库 `upstream/lecture_029/` 附带了三份完整代码文件：驱动脚本 `vector_add.py` 以及经由 `triton/tools/compile.py` 生成的 AOT 启动头文件 `add_kernel.9969bdda_0123.h` 与源文件 `add_kernel.9969bdda_0123.c`。

### 8.1 `vector_add.py`（完整逐字源码）

该脚本不仅演示了如何通过 `compiled_kernel.asm` 读取 TTIR 与反汇编 CUBIN 为 SASS（`get_sass`），还集成了 `ipdb` 交互式断点以及 `torch.profiler.profile` 采集 CPU/CUDA 执行轨迹导出至 TensorBoard：

```python
import time
import torch

import triton
import triton.language as tl
from triton.tools.disasm import get_sass
from torch.profiler import profile


@triton.jit
def add_kernel(
    x_ptr,  # *Pointer* to first input vector.
    y_ptr,  # *Pointer* to second input vector.
    output_ptr,  # *Pointer* to output vector.
    n_elements,  # Size of the vector.
    BLOCK_SIZE: tl.constexpr,  # Number of elements each program should process.
    # NOTE: `constexpr` so it can be used as a shape value.
):
    # There are multiple 'programs' processing different data. We identify which program
    # we are here:
    pid = tl.program_id(axis=0)  # We use a 1D launch grid so axis is 0.
    # This program will process inputs that are offset from the initial data.
    # For instance, if you had a vector of length 256 and block_size of 64, the programs
    # would each access the elements [0:64, 64:128, 128:192, 192:256].
    # Note that offsets is a list of pointers:
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    # Create a mask to guard memory operations against out-of-bounds accesses.
    mask = offsets < n_elements
    # Load x and y from DRAM, masking out any extra elements in case the input is not a
    # multiple of the block size.
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    output = x + y
    # Write x + y back to DRAM.
    tl.store(output_ptr + offsets, output, mask=mask)


if __name__ == "__main__":
    size = 1024
    x = torch.rand(size, device="cuda")
    y = torch.rand(size, device="cuda")
    grid = lambda meta: (triton.cdiv(size, meta["BLOCK_SIZE"]),)

    output = torch.empty_like(x)
    compiled_kernel = add_kernel[grid](x, y, output, size, BLOCK_SIZE=1024)
    print(compiled_kernel.asm.keys())
    print(compiled_kernel.asm["ttir"])
    import ipdb; ipdb.set_trace()
    print(get_sass(compiled_kernel.asm["cubin"]))

    prof = torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
        schedule=torch.profiler.schedule(wait=1, warmup=1, active=3, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler("./runs"),
        with_stack=True,
    )
    prof.start()

    for i in range(10):
        add_kernel[grid](x, y, output, size, BLOCK_SIZE=1024)
        prof.step()

    prof.stop()
```

### 8.2 `add_kernel.9969bdda_0123.h`（完整逐字源码）

AOT 工具生成的 C 头文件声明了模块的加载、卸载与核函数启动接口；第 13 行的 `// tt-linker:` 注释供 Triton 链接工具解析参数签名与编译配置（`BLOCK_SIZE=64`、`num_warps=1`、`num_stages=3`）：

```c
#ifndef TT_KERNEL_INCLUDES
#define TT_KERNEL_INCLUDES

#include <cuda.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>

#endif

void unload_add_kernel_9969bdda_0123(void);
void load_add_kernel_9969bdda_0123(void);
// tt-linker: add_kernel_9969bdda_0123:CUdeviceptr x_ptr, CUdeviceptr y_ptr, CUdeviceptr output_ptr, int32_t n_elements:64_warps1xstages3
CUresult add_kernel_9969bdda_0123(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr y_ptr, CUdeviceptr output_ptr, int32_t n_elements);
```

### 8.3 `add_kernel.9969bdda_0123.c`（关键源码与内嵌 CUBIN 结构解析）

该 C 源文件完整展示了 Triton 如何脱离 Python 运行时，直接通过 **CUDA Driver API**（`<cuda.h>`，而非 CUDA Runtime API `<cuda_runtime.h>`）加载内嵌 ELF 格式的 CUBIN 并启动 GPU 内核。下面保留完整 C 逻辑框架（第 31 行 `CUBIN_NAME[10960]` 十六进制字节流仅节选头部魔数与关键结构，完整 10,960 字节见上游文件 `upstream/lecture_029/add_kernel.9969bdda_0123.c`）：

```c
/* clang-format off */
#include <stdio.h>
#include <stdint.h>
#include <inttypes.h>
#include <string.h>
#include <cuda.h>


// helpers to check for cuda errors
#define CUDA_CHECK(ans) {\
    gpuAssert((ans), __FILE__, __LINE__);\
  }\

static inline void gpuAssert(CUresult code, const char *file, int line) {
  if (code != CUDA_SUCCESS) {
    const char *prefix = "Triton Error [CUDA]: ";
    const char *str;
    cuGetErrorString(code, &str);
    char err[1024] = {0};
    strcat(err, prefix);
    strcat(err, str);
    printf("%s\\n", err);
    exit(code);
  }
}

// globals
#define CUBIN_NAME add_kernel_9969bdda_0123_cubin
CUmodule add_kernel_9969bdda_0123_mod = NULL;
CUfunction add_kernel_9969bdda_0123_func = NULL;
// 10,960 字节的完整 ELF64 CUBIN 二进制镜像（前 4 字节 0x7f, 0x45, 0x4c, 0x46 即 "\x7fELF"）
unsigned char CUBIN_NAME[10960] = {
    0x7f, 0x45, 0x4c, 0x46, 0x02, 0x01, 0x01, 0x33, /* ... 共 10960 字节 ELF64 CUBIN ... */
};


void unload_add_kernel_9969bdda_0123(void) {
    CUDA_CHECK(cuModuleUnload(add_kernel_9969bdda_0123_mod));
}

// TODO: some code duplication with `runtime/backend/cuda.c`
void load_add_kernel_9969bdda_0123() {
    int dev = 0;
    void *bin = (void *)&CUBIN_NAME;
    int shared = 0;
    CUDA_CHECK(cuModuleLoadData(&add_kernel_9969bdda_0123_mod, bin));
    CUDA_CHECK(cuModuleGetFunction(&add_kernel_9969bdda_0123_func, add_kernel_9969bdda_0123_mod, "add_kernel"));
    // set dynamic shared memory if necessary
    int shared_optin;
    CUDA_CHECK(cuDeviceGetAttribute(&shared_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev));
    if (shared > 49152 && shared_optin > 49152) {
      CUDA_CHECK(cuFuncSetCacheConfig(add_kernel_9969bdda_0123_func, CU_FUNC_CACHE_PREFER_SHARED));
      CUDA_CHECK(cuFuncSetAttribute(add_kernel_9969bdda_0123_func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_optin))
    }
}

/*
['BLOCK_SIZE=64', 'num_warps=1', 'num_stages=3']
*/
CUresult add_kernel_9969bdda_0123(CUstream stream, CUdeviceptr x_ptr, CUdeviceptr y_ptr, CUdeviceptr output_ptr, int32_t n_elements) {
    if (add_kernel_9969bdda_0123_func == NULL)
       load_add_kernel_9969bdda_0123();
    unsigned int gX = 1024;
    unsigned int gY = 1024;
    unsigned int gZ = 1024;
    void *args[4] = { &x_ptr, &y_ptr, &output_ptr, &n_elements };
    // TODO: shared memory
    if(gX * gY * gZ > 0)
      return cuLaunchKernel(add_kernel_9969bdda_0123_func, gX, gY, gZ, 1 * 32, 1, 1, 0, stream, args, NULL);
}
```

**对 `add_kernel.9969bdda_0123.c` 的四项关键底层观测**：

1. **内嵌 ELF64 结构**：数组 `CUBIN_NAME[10960]` 开头为标准 ELF 魔数 `0x7f 'E' 'L' 'F'`，内部节表直接包含 `.text.add_kernel`（SASS 机器码）、`.nv.info.add_kernel`、`.nv.shared.add_kernel`、`.nv.constant0.add_kernel`、`.nv_debug_line_sass` 与 `.nv_debug_ptx_txt`。
2. **内嵌 PTX 语义还原**：解码该 CUBIN 的 `.nv_debug_ptx_txt` 节可见，本次 AOT 编译面向 `.version 8.4` / `.target sm_75`，声明 `.reqntid 32, 1, 1`（1 个 Warp = 32 线程）；由于 `BLOCK_SIZE = 64`，每个线程负责计算两个相距 32 元素（128 字节）的偏移位置（`or.b32 %r13, %r12, 32` 与 `add.s64 %rd2, %rd1, 128`），通过谓词寄存器 `%p1` / `%p2` 保护的 `@%p1 ld.global.b32`、两条 `add.f32` 以及 `@%p1 st.global.b32` 完成向量加法。
3. **动态共享内存 Opt-in 机制**：`load_add_kernel_9969bdda_0123()` 在加载模块与提取函数句柄后，会检查所需动态共享内存是否超过默认 48 KiB（`49152` 字节）阈值；若超过且设备支持更大容量，则调用 `cuFuncSetCacheConfig(..., CU_FUNC_CACHE_PREFER_SHARED)` 与 `cuFuncSetAttribute(..., CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_optin)` 解锁更大共享内存配额。
4. **Driver API 零运行时开销启动**：启动函数懒加载 `CUfunction` 后，将 4 个参数指针封装入 `void *args[4]`，直接通过 `cuLaunchKernel(..., gX, gY, gZ, 1 * 32, 1, 1, 0, stream, args, NULL)` 将核函数提交至目标 `CUstream`，整个启动过程不依赖 Python 解释器或 `libcudart`。
