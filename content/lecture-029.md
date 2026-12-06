本讲为 GPU MODE 第 29 讲 **Triton Internals（Triton 编译器内部机制）**，由 Meta 推荐与排序基础设施工程师 Kapil Sharma 主讲。课程以 NVIDIA 官方 NVCC 工具链为对照基线，以向量加法内核 `add_kernel` 为贯穿案例，逐层拆解 Triton 如何将 Python DSL 经由 MLIR（TTIR 与 TTGIR）、LLVM IR、PTX 降级为 ELF 格式的 CUBIN / SASS 二进制以及 CUDA Driver API 启动器，并深入剖析通用优化、Triton 方言优化、GPU 专属优化 Pass（含 `TritonGPUAccelerateMatmul` 的 TableGen 声明与 C++ 重写实现）以及随堂 AOT / JIT 源码产物。

---

## 一、课程背景与议程（Slides 01–04）

### Slide 01 · Triton 内部机制：封面

![Slide 01：Triton Internals 封面](/assets/slides/lecture-029/slide-01.jpg)

**Triton 内部机制（Triton Internals）**

- **副标题**：Triton 编译器在底层究竟如何工作（How Triton compiler works under the hood!）
- **主讲人**：Kapil Sharma，Meta 软件工程师（Software Engineer @ Meta）
- **视觉元素说明**：左侧为 Triton 官方六边形青色徽标，主体由立体等距立方体与字母 T 交错构成，象征面向块（Tile / Block）的多维张量编程抽象。

### Slide 02 · 关于讲者

![Slide 02：关于讲者 Kapil Sharma](/assets/slides/lecture-029/slide-02.jpg)

**关于我（About Me）**

- 从事推荐系统与排序方向的基础设施研发（Work on RecSys/Ranking focussed Infra）
- **Discord**：`@sk4301`
- **LinkedIn**：[https://www.linkedin.com/in/sharma-k/](https://www.linkedin.com/in/sharma-k/)
- **Twitter**：`@kapil_sh_`
- **GitHub**：[https://github.com/kapilsh](https://github.com/kapilsh)

### Slide 03 · 讲座定位与技术脉络

![Slide 03：关于本场讲座](/assets/slides/lecture-029/slide-03.jpg)

**关于本场讲座（About this talk）**

- **承接 GPU MODE 前序 Triton 系列课程**：此前社区已经举办过 Triton 101（见 [Lecture 14](../lecture-014/)）、融合内核 Fusing Kernels（见 [Lecture 18](../lecture-018/)）以及 Liger Kernels 等应用向讲座。
- **研究者青睐 Triton**：基于块级 Python 编程模型显著降低了高性能 GPU 算子的编写与迭代成本。
- **落地趋势**：从研究原型快速迈向大规模生产部署（Research $\longrightarrow$ Production，呈持续上升趋势）。
- **Triton 究竟是什么**：简洁的 Python 语法之下，实际上是一套高度复杂的 **编译器与代码生成基础设施**（Complex compiler/codegen machinery underneath）。
- **端到端编译执行链路**：

$$\text{PyTorch} \longrightarrow \texttt{torch.compile} \longrightarrow \text{Triton Kernels} \longrightarrow \text{Target Hardware}$$

- **配套深度博客系列**：[Part 1](https://www.kapilsharma.dev/posts/deep-dive-into-triton-internals/)、[Part 2](https://www.kapilsharma.dev/posts/deep-dive-into-triton-internals-2/)、[Part 3](https://www.kapilsharma.dev/posts/deep-dive-into-triton-internals-3/)。

### Slide 04 · 讲座议程

![Slide 04：讲座议程](/assets/slides/lecture-029/slide-04.jpg)

**议程（Agenda）**

1. **CUDA 编译流程**（Cuda Compilation）
2. **Triton 编译架构**（Triton Compilation）
3. **实战示例**（Example）
4. **JIT 即时编译**（Jit Compilation）
5. **Triton 与 MLIR**（Triton and MLIR）
6. **IR 逐行导览**（IR Walkthrough）
7. **MLIR Pass 源码实例**（Example MLIR Pass）
8. **如时间允许：新增一个自定义编译器 Pass**（If Time Permits: Add a new compiler pass）

本页左侧配图以科幻风格控制室与“Triton Compiler”中央算力核心隐喻复杂的多级编译与代码生成引擎，原图如下：

![Slide 04 原图配图：Triton 编译器控制室概念插画](/assets/images/l029_Tritoncompiler.jpeg)

---

## 二、CUDA 编译工具链：NVCC 剖析（Slides 05–08）

### Slide 05 · 章节过渡：CUDA 编译

![Slide 05：CUDA Compilation 章节标题页](/assets/slides/lecture-029/slide-05.jpg)

**CUDA 编译（CUDA Compilation）**

为明确 Triton 编译器在底层复用了哪些 NVIDIA 基础设施、又替代了哪些编译前端与中端环节，本节首先梳理标准 CUDA 程序经由 NVCC 工具链编译为可执行文件的总体分流模型：`.cu` 源文件同时包含宿主侧 C/C++ 代码与设备侧 GPU 内核，NVCC 将其拆分为 **宿主代码处理**（Host Code Processing）与 **设备代码处理**（Device Code Processing）两条并行管线；设备端产出的 `.fatbin.c` 通过 `.cudafe1.stub.c` 注入宿主编译管线，产出目标文件 `.o` / `.obj`，最终由链接器生成可执行文件。

![NVCC 总体编译分流图：.cu 经 NVCC 拆分为 Host Code Processing 与 Device Code Processing，借助 .cudafe1.stub.c 与 .fatbin.c 汇合后经链接器产出 executable](/assets/images/l029_image_0.png)

### Slide 06 · NVCC 工具链与宿主/设备代码分离

![Slide 06：NVCC toolchain 架构与说明](/assets/slides/lecture-029/slide-06.jpg)

**NVCC 工具链（NVCC toolchain）**

- NVCC 将 **宿主代码**（Host code，即运行在 CPU 上的 C/C++ 代码）与 **设备代码**（Device code，即运行在 GPU 上的 CUDA 内核）分离处理。
- 宿主代码交由标准 C/C++ 编译器进行编译。
- 设备代码被编译为 **PTX / cubin**。
- 宿主编译阶段调用外部 C++ 编译器（如 `g++` 或 `clang`）。
- NVCC 负责编译面向 GPU 执行的 `.cu` 文件，并将宿主侧 `.cpp` 代码交由标准 C++ 编译器处理。

**左侧架构图流程解析**：输入 `.cu` 文件进入 `NVCC` 后分为左右两支——左侧宿主分支依次经由 `C++ Preprocessor` 生成 `.cpp4.ii`，经前端分离工具 `cudafe++` 输出 `.cudafe1.cpp`；该文件通过虚线菱形箭头（`#include` 关系）引入由右侧 `Device Code Processing` 产物 `.fatbin.c` 关联生成的 `.cudafe1.stub.c`；随后 `C++ Compiler` 将其编译为 `.o` / `.obj`，最终送入 `linkers` 链接为 `executable`。高清原图如下：

![Slide 06 高清原图：NVCC 宿主代码处理细节流程图](/assets/images/l029_image_1.png)

### Slide 07 · NVCC 内部结构（GTC 官方架构图）

![Slide 07：GTC 官方 NVCC 内部结构图](/assets/slides/lecture-029/slide-07.jpg)

**NVCC 内部结构（Structure of NVCC，来源：GPU Technology Conference）**

- **NVCC**：CUDA 编译器驱动器（CUDA compiler）。
- **CICC**：基于 LLVM 的高级优化器与 PTX 生成器（LLVM based high level optimizer and PTX generator）。
- **PTX**：虚拟指令集架构（Virtual Instruction Set，Parallel Thread Execution），向上屏蔽具体世代的物理 GPU 微架构差异。

**右侧数据流图解析**：输入源文件 `a.cu` 进入绿色 NVCC 主框内的 **CUDA C++ Front End** 后分裂为两条路径：
1. **设备路径**：提取设备端 `C code` 送入 `CICC` 执行基于 LLVM 的中端优化并产出 `PTX Assembly`，再由汇编器 `PTXAS` 针对具体目标架构生成 `GPU Machine Code`。
2. **宿主路径**：分离出的 `Host C++ Code` 绕过设备编译器，与上述 `GPU Machine Code` 一同输入蓝色的 `Host Compiler`，最终产出完整的 `CUDA Executable`。

![Slide 07 高清原图：GTC 官方 NVCC 内部结构图](/assets/images/l029_nvcc_structure.png)

### Slide 08 · 设备代码两阶段处理

![Slide 08：Device Code Processing 流程与要点](/assets/slides/lecture-029/slide-08.jpg)

**设备代码处理（Device Code Processing）**

- NVCC 编译器分 **两个关键阶段** 处理设备代码。
- **第一阶段**：利用 C++ 预处理器与 `cicc` 程序生成中间表示形式。
- `cicc` 程序负责高级优化并生成 **PTX** 虚拟汇编。
- **第二阶段**：将 PTX 代码送入 `ptxas`，由其汇编生成目标 GPU 硬件原生机器码 **SASS**。
- 在线编译对照：[Godbolt Example](https://godbolt.org/z/GcYKT7cfo)（可直接观察 CUDA C++ 源码到 PTX 与 SASS 的逐行映射）。

**左侧流程图解析**：在右侧绿色高亮的设备代码处理区域内，`.cu` 先经 `C++ Preprocessor` 输出 `.cpp1.ii`，再送入 `cicc` 生成 `.ptx`（同时产生用于宿主端内核注册的 `.cudafe1.stub.c`）；`.ptx` 送入 `ptxas` 汇编为 `.cubin`；随后 `fatbinary` 工具将 `.ptx`（保留以支持向前兼容的驱动 JIT）与 `.cubin` 一并打包生成 `.fatbin.c`，并由 `.cudafe1.stub.c` 引入左侧 `Host Code Processing` 管线生成 `.o` / `.obj`，最后由 `linkers` 输出 `executable`。高清原图如下：

![Slide 08 高清原图：NVCC 设备代码两阶段处理细节图](/assets/images/l029_image_2.png)

当工程涉及多 `.cu` 文件分离编译（Separate Compilation）或多虚拟/真实计算能力组合时，NVCC 会对每个 `.cu` 文件重复绿色虚线框流程、对每个虚拟架构重复绿色实线框流程、对每种虚拟/物理架构组合重复 `ptxas` 与设备链接器 `nvlink`（灰色阴影区），生成 `a_dlink.cubin`、`a_dlink.fatbin.c`、`a_dlink.reg.c` 与 `link.stub`，经 `C++ Compiler` 编译为 `a_dlink.o` / `a_dlink.obj` 后再交由 `Host Linker` 产出最终可执行文件：

![补充架构图：包含多架构重复编译与 nvlink 设备端链接的完整 NVCC 工具链管线](/assets/images/l029_cuda_compile.jpg)

---

## 三、Triton 编译架构与多后端设计（Slides 09–10）

### Slide 09 · Triton 编译管线与 CUBIN 封装

![Slide 09：Triton Compilation 编译管线与 CUBIN 封装](/assets/slides/lecture-029/slide-09.jpg)

**Triton 编译（Triton Compilation）**

- Triton 编译器接收 DSL 代码，经由多个编译阶段逐级降级，最终编译生成 **CUBIN / fatbinary**。
- 生成的可执行 CUBIN 会被 **内联加载**（loaded inline）到运行时的 CUDA 核函数上下文中。
  - CUBIN 本质上是标准的 [ELF 格式文件](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#what-is-a-cuda-binary)（Executable and Linkable Format），内部包含可供 GPU 直接执行的 CUDA 可执行机器码。

**左侧四阶段降级示例图解析**（从上至下依次为 `Python` $\longrightarrow$ 经 `AST Visitor` 降至 `Triton-IR` $\longrightarrow$ 经 `Triton Compiler` 降至 `LLVM-IR` $\longrightarrow$ 经 `libLLVM` 生成 `PTX`）：
1. **Python DSL 阶段**：`@jit def add(X, Y, Z, N)`，通过 `pid = program_id(0)` 与 `idx = pid * 512 + arange(512)` 描述块级索引。
2. **Triton-IR / 中间 IR 阶段**：函数签名带对齐注解 `def void add(i32* X .aligned(16), i32* Y .aligned(16), ...)`，内部展开为 `get_program_id[0]`、`mul`、`make_range[0 : 512]`、`splat`、`add`、`icmp_slt`、`getelementptr`、`broadcast` 等块级 SSA 指令。
3. **PTX 阶段**：生成标准 CUDA 入口 `.visible .entry add(.param .u64 add_param_0, ...)`、声明线程块规模 `.maxntid 128, 1, 1` 及虚拟寄存器 `.reg .pred %p<4>`、`.reg .b32 %r<18>`、`.reg .b64 %rd<8>`，并通过 `ld.param.u64`、`mov.u32 %r13, %tid.x` 等指令读取参数与线程号。

![Slide 09 高清原图：Triton 从 Python DSL 经 AST Visitor、Triton-IR、LLVM-IR 至 PTX 的编译降级示例](/assets/images/l029_triton-python-to-ptx.png)

### Slide 10 · Triton 多硬件后端编译器架构

![Slide 10：PyTorch Conference 展示的 Triton 编译器多后端架构](/assets/slides/lecture-029/slide-10.jpg)

**编译器架构（Compiler architecture，PyTorch Conference）**

- **页脚出处**：Source: [https://www.youtube.com/watch?v=AtbnRIzpwho](https://www.youtube.com/watch?v=AtbnRIzpwho)

**架构图分层解析**：顶层统一的 **Triton language** 前端首先被降级为硬件无关的 **Triton IR**，随后依据目标硬件分叉为多条后端路径：
- **NVIDIA GPU 主路径**：`Triton IR` $\longrightarrow$ `Triton GPU IR` $\longrightarrow$ `LLVM` $\longrightarrow$ `PTX` $\longrightarrow$ `SASS`。
- **AMD GPU 路径**（左侧虚线框内右支）：`Triton IR` $\longrightarrow$ `Triton GPU IR*` $\longrightarrow$ `LLVM` $\longrightarrow$ `AMD GPU isa`。
- **Intel GPU / x86 CPU 路径**（左侧虚线框内左支）：`Triton IR` $\longrightarrow$ `Triton GPU IR*` $\longrightarrow$ `SPIRV` $\longrightarrow$ 分别对接 `X86` 与 `Intel GPU isa`。
- **通用加速器路径**（右侧虚线框内，以虚线连接）：`Triton IR` $\longrightarrow$ `Linalg` $\longrightarrow$ `Accelerators`。

![Slide 10 高清原图：PyTorch Conference 展示的 Triton 编译器多后端架构图](/assets/images/l029_triton-compiler-pytorch-conf.png)

从 MLIR 方言拓扑视角看，顶层 `Triton` 方言可以灵活对接四类低层方言，实现一套内核代码面向异构硬件的统一编译扩展：
- `TritonGPU` $\longrightarrow$ `LLVM` $\longrightarrow$ `SYCL`（Intel）/ `PTX`（NVIDIA）/ `HSA`（AMD）
- `Vector` $\longrightarrow$ `CPUs`
- `LinAlg` $\longrightarrow$ `CPUs` 与 `Accelerators`
- `?`（自定义专用方言）$\longrightarrow$ `Accelerators`

![补充架构图：Triton 多方言异构后端拓扑图](/assets/images/l029_backends.png)

---

## 四、实战案例：`add_kernel` 的 AOT 与 JIT 编译（Slides 11–15）

### Slide 11 · 示例内核 `add_kernel` 与离线编译命令

![Slide 11：Example: add_kernel 内核源码与 AOT 编译命令](/assets/slides/lecture-029/slide-11.jpg)

**示例：`add_kernel`（Example: add_kernel）**

内核代码采用经典的 1D 向量加法，使用 `@triton.jit` 装饰，以 `tl.constexpr` 声明编译期分块大小 `BLOCK_SIZE`：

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

从源码克隆并安装 Triton 后，调用内置的离线（AOT）编译脚本 `triton/tools/compile.py` 显式编译该内核，同时将各阶段中间产物转储至缓存目录 `TRITON_CACHE_DIR=~/.triton/cache`：

```shell
$ # clone triton repo and install from source
$ # Dumps generated code to TRITON_CACHE_DIR=~/.triton/cache
$ python3 ../../triton/python/triton/tools/compile.py \
  --kernel-name add_kernel \
  --signature "*fp32,*fp32,*fp32,i32,64" \
  --grid=1024,1024,1024 \
  vector_add.py
```

命令参数说明：
- `--kernel-name add_kernel`：指定待编译的内核函数名。
- `--signature "*fp32,*fp32,*fp32,i32,64"`：依次绑定 5 个实参的编译期类型与常量值——三个 `fp32` 设备指针、一个 `i32` 标量 `n_elements` 以及编译期常量 `BLOCK_SIZE = 64`。
- `--grid=1024,1024,1024`：固定启动网格维度 $(1024, 1024, 1024)$。

### Slide 12 · AOT 输出文件与磁盘缓存目录

![Slide 12：Example : add_kernel 磁盘输出文件与缓存目录列表](/assets/slides/lecture-029/slide-12.jpg)

**示例：`add_kernel` 产物目录（Example : add_kernel）**

执行离线编译命令后，工作目录与 `~/.triton/cache/` 哈希子目录的文件清单如下：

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

- 该命令会在当前目录转储一对 `.c` 与 `.h` 文件，包含完整的 CUDA 核函数加载与启动代码。
- 讲者公开的生成文件 Gist：
  - [add_kernel.9969bdda_0123.c](https://gist.github.com/kapilsh/23599d68a4e3e8af7ae46ccc670ed444)
  - [add_kernel.9969bdda_0123.h](https://gist.github.com/kapilsh/16d1218c0629242bb7e9b613609129dd)
- 缓存目录下则保存了从高层 IR 到硬件二进制的全套产物（`.ttir`、`.ttgir`、`.llir`、`.ptx`、`.cubin`）以及编译元数据 JSON 文件。

### Slide 13 · 编译产物与 CUBIN 二进制分析工具

![Slide 13：Example: add_kernel (Artifacts) 产物清单与分析工具](/assets/slides/lecture-029/slide-13.jpg)

**示例：`add_kernel` 编译产物（Example: add_kernel (Artifacts)）**

全链路 5 级编译产物（均附原始 Gist 链接）：
- [Triton IR](https://gist.github.com/kapilsh/e8f09e8ed4f2f3bcfe13dd4bd099e270#file-add_kernel-ttir)（`.ttir`）
- [Triton GPU IR](https://gist.github.com/kapilsh/e8f09e8ed4f2f3bcfe13dd4bd099e270#file-add_kernel-ttgir)（`.ttgir`）
- [LLVM IR](https://gist.github.com/kapilsh/e8f09e8ed4f2f3bcfe13dd4bd099e270#file-add_kernel-llir)（`.llir`）
- [PTX](https://gist.github.com/kapilsh/e8f09e8ed4f2f3bcfe13dd4bd099e270#file-add_kernel-ptx)（`.ptx`）
- [CUBIN](https://gist.github.com/kapilsh/e8f09e8ed4f2f3bcfe13dd4bd099e270#file-add_kernel-cubin)（`.cubin`）

常用二进制检视与反汇编工具（Some tools）：
- 由于文件采用 ELF 格式，可直接用 `readelf -a add_kernel.cubin` 检查 ELF 头、节表与符号信息。
- `cuobjdump add_kernel.cubin -sass -ptx`（参考 [cuobjdump 官方文档](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#command-line-options)）：同时导出 SASS 反汇编与内嵌 PTX。
- `nvdisasm -gi add_kernel.cubin`（参考 [nvdisasm 官方文档](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#nvdisasm)）：执行带调试行号映射的深度 SASS 反汇编。
- 关于 Python 绑定的更多实现细节，可参阅讲者系列博客的 [Part 2](https://www.kapilsharma.dev/posts/deep-dive-into-triton-internals-2/)。

### Slide 14 · JIT 编译产物内存提取

![Slide 14：Example: add_kernel (JIT Compiled) 直接提取编译产物](/assets/slides/lecture-029/slide-14.jpg)

**示例：`add_kernel` 即时编译（Example: add_kernel (JIT Compiled)）**

- 转储到磁盘缓存目录的所有中间产物，也可以在 Python 运行时直接从内核调用返回的 `CompiledKernel` 对象中读取：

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

### Slide 15 · JIT 内核运行时加载与共享库构建

![Slide 15：JIT Compiled Kernel 多层代码生成与运行时加载架构](/assets/slides/lecture-029/slide-15.jpg)

**JIT 编译内核（JIT Compiled Kernel）**

- **多层代码生成流水线**（Several layers of code generation）：

$$\text{Python DSL} \longrightarrow \text{IR} \longrightarrow \text{PTX} \longrightarrow \text{CUBIN / fatbinary} \longrightarrow \texttt{launcher.so}$$

- **磁盘缓存与内联加载**：通过 [cache manager](https://github.com/triton-lang/triton/blob/4348109b0a8e1aac748aa9b1bbbcd858e9488940/python/triton/runtime/cache.py#L50-L71) 将编译产物持久化到磁盘目录 `TRITON_CACHE_DIR`，运行时以 fatbinary（cubin）形式内联加载。
- **硬件后端驱动封装**：各类目标硬件均配有独立驱动层，将底层原生代码封装为 Python 扩展模块供运行时调用。
- **CUDA 驱动加载**：后端驱动负责将 cubin 载入 CUDA Driver 上下文，详见 [Reference Code](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.c#L389-L406)。
- **导出的动态共享库**：[cuda_utils.so](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.py#L72-L86)（封装设备查询、模块加载等通用 CUDA Driver 工具函数）与 [__triton_launcher.so](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.py#L413-L426)（针对具体内核签名动态生成的低开销 C 扩展启动器）。
- **关键构建代码指针**（Code pointers）：
  - [compile_module_from_src](https://github.com/triton-lang/triton/blob/main/third_party/nvidia/backend/driver.py#L48-L64)
  - [triton.runtime.build](https://github.com/triton-lang/triton/blob/main/python/triton/runtime/build.py#L21-L80)

---

## 五、Triton 与 MLIR 基础设施及 Pass 体系（Slides 16–23）

### Slide 16 · 过渡页：为何不能手写 IR

![Slide 16：过渡页配图 ONE DOES NOT SIMPLY HAND WRITE IR](/assets/slides/lecture-029/slide-16.jpg)

**过渡页：ONE DOES NOT SIMPLY HAND WRITE IR**

本页以经典梗图（“没有人能随随便便手写 IR”）作为章节转场，自然引出下一节的核心议题：直接手工维护复杂的张量与 GPU 中间表示几乎不可行，现代编译器必须依托 **MLIR** 这类标准化多级 IR 基础设施、方言机制与自动化 Pass 管线来完成系统性的 IR 构造与优化。原图如下：

![Slide 16 原图配图：ONE DOES NOT SIMPLY HAND WRITE IR](/assets/images/l029_94y3lu.jpg)

### Slide 17 · Triton 深度拥抱 MLIR

![Slide 17：Triton 与 MLIR 的结合背景与核心概念](/assets/slides/lecture-029/slide-17.jpg)

**Triton $\heartsuit$ MLIR**

- **2022 年架构重写**：Triton 于 2022 年完成了 [从零彻底重写编译器后端](https://github.com/triton-lang/triton/pull/1004) 的迁移工作，全面转向 MLIR。
- **MLIR 定位**：MLIR 是面向现代优化编译器的灵活基础设施，属于 LLVM 生态系统的重要组成部分。
- **核心构成**：包含标准化的 [中间表示规范](https://mlir.llvm.org/docs/Passes/)（Intermediate Representation specifications）以及一整套用于 IR 变换和优化的工具库。
- **方言机制（Dialects）**：通过方言在 MLIR 框架之上构建特定领域的自定义 DSL / IR。
  - 方言是接入并扩展 MLIR 生态的标准机制。
- **工业界先行实践**：TensorFlow 是首个大规模采用 MLIR 的主流机器学习框架。
  - 推荐学习资料：[MLIR 应用于机器学习框架（视频）](https://www.youtube.com/watch?v=R5LLIj8EMxw)——虽然以 TensorFlow 为背景，但底层理念对理解 Triton 依然极具参考价值。
- **TableGen 声明式代码生成**：Triton 的全部 MLIR 方言均使用 `table-gen`（专门用于生成 MLIR 繁琐样板代码的 DSL 与代码生成工具）。
  - 推荐学习资料：[TableGen 指南](https://www.jeremykun.com/2023/08/10/mlir-using-tablegen-for-passes/)。
- **逐 Pass 转储 IR 调试开关**：使用环境变量 `MLIR_ENABLE_DUMP=1` 即可在 Triton 执行完每一个 Pass 后打印当前的完整 IR：
  - 示例命令：`MLIR_ENABLE_DUMP=1 python vector_add.py`

### Slide 18 · MLIR 最小示例：构建 PassManager

![Slide 18：MLIR Hello World Example 代码示例](/assets/slides/lecture-029/slide-18.jpg)

**MLIR Hello World 示例（MLIR Hello World Example）**

在 C++ 中创建 MLIR 模块、组装 Pass 管线并运行优化的最小骨架代码如下：

```cpp
mlir::ModuleOp module = mlir::ModuleOp::create(mlir::UnknownLoc::get());
mlir::PassManager pm(module);

// Add some passes
pm.addPass(mlir::createCSEPass());
pm.addPass(mlir::createDeadCodeEliminationPass());

pm.run(module);
```

该示例先构造一个空模块 `ModuleOp` 并绑定 `PassManager`，随后向管线依次注册 **公共子表达式消除**（`createCSEPass`）与 **死代码消除**（`createDeadCodeEliminationPass`），最后调用 `pm.run(module)` 触发整个优化管线的执行。

### Slide 19 · MLIR 优化示例：CSE 与 DCE

![Slide 19：MLIR Example 演示 CSE 与 DCE 优化前后对照](/assets/slides/lecture-029/slide-19.jpg)

**MLIR 优化示例（MLIR Example）**

用等价的 Python 代码直观演示 Slide 18 中注册的 CSE 与 DCE 两个 Pass 的变换效果。

优化前：

```python
def foo(b, c):
  a = b + c
  d = b + c # replace with a (CSE)
  e = 2 * a # noop (Dead code elimination)
  return d
```

经编译器工具链（图中以工具图标示意）执行优化后：

```python
def foo(b, c):
  a = b + c
  d = a
  return d
```

- **公共子表达式消除（CSE）**：识别出 `d = b + c` 与此前已计算的 `a = b + c` 完全等价，直接将 `d` 替换为复用 `a`。
- **死代码消除（DCE）**：识别出局部变量 `e = 2 * a` 的结果从未被后续语句或返回值使用，将其作为无效计算彻底删除。

### Slide 20 · MLIR 通用优化 Pass（Common Passes）

![Slide 20：Common Passes 说明与 pybind11 注册源码](/assets/slides/lecture-029/slide-20.jpg)

**通用 Pass（Common Passes）**

- MLIR 内置了多项通用编译器优化 Pass，Triton 直接对其加以复用。
- 涵盖诸如公共子表达式消除（CSE）、死代码消除（DCE）等经典优化。
- 参考文档：[MLIR Common Passes](https://mlir.llvm.org/doxygen/namespacemlir.html)。

Triton 通过 `init_triton_passes_common` 将这些内置 MLIR Pass 封装为 Python 可调用接口：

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

六个注册接口分别对应：稀疏条件常量传播（SCCP）、符号级死代码消除（SymbolDCE）、函数内联（Inliner）、IR 规范化（Canonicalizer）、公共子表达式消除（CSE）以及循环不变量代码外提（LICM）。

### Slide 21 · Triton 方言专属优化 Pass（Triton Passes）

![Slide 21：Triton Passes 列表与等价重写规则](/assets/slides/lecture-029/slide-21.jpg)

**Triton 专属 Pass（Triton Passes）**

在硬件无关的 TTIR 层，Triton 定义了一组针对张量块与指针算术的方言优化：

- **TritonCombineOps**（算子合并）：
  - 累加器融合：`dot(a, b, 0) + c => dot(a, b, c)`
  - 指针偏移合并：`addptr(addptr(ptr, idx0), idx1) => addptr(ptr, AddI(idx0, idx1))`
- **TritonReorderBroadcast**（广播重排）：将 `broadcast` / `splat` 操作后移至逐元素（element-wise）运算之后，从而在更小维度或标量上完成计算后再广播：
  - `elementwise(broadcast(a)) => broadcast(elementwise(a))`
  - `elementwise(splat(a), splat(b), ...) => splat(elementwise(a, b, ...))`
- **TritonRewriteTensorPointer**（张量指针重写）：经过该 Pass 后，高层块指针算子 `tt.make_tensor_ptr` 与 `tt.advance` 将完全消失（降级为底层显式基址指针与偏移量运算）。
- **TritonLoopUnroll**（循环展开）：根据 `tt.loop_unroll_factor` 属性对 SCF（Structured Control Flow，结构化控制流）循环执行展开。
- TableGen 参考定义：[Triton Passes](https://github.com/triton-lang/triton/blob/576426bccfb9a2c90f2abaa405995738d4a79403/include/triton/Dialect/Triton/Transforms/Passes.td#L27)。

### Slide 22 · Triton GPU Pass 管线编排（`make_ttgir`）

![Slide 22：Triton GPU Passes 在 make_ttgir 中的管线编排源码](/assets/slides/lecture-029/slide-22.jpg)

**Triton GPU Pass 管线（Triton GPU Passes）**

在将 TTIR 降级为硬件感知的 TTGIR 时，Python 侧编译驱动函数 `make_ttgir` 按特定顺序装配 GPU 优化 Pass（下方代码保留幻灯片所示节选结构）：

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

- TableGen 参考定义：[Triton GPU Passes](https://github.com/triton-lang/triton/blob/main/include/triton/Dialect/TritonGPU/Transforms/Passes.td)、[Triton NVIDIA Passes](https://github.com/triton-lang/triton/blob/main/include/triton/Dialect/TritonNvidiaGPU/Transforms/Passes.td)。
- 管线逻辑要点：先执行 CTA 规划、冗余布局转换消除与线程局部性优化；随后通过 `add_accelerate_matmul` 将 `dot` 映射至 Tensor Core 硬件布局，并再次清理新增的冗余布局转换；接着优化点积操作数加载路径并做 CSE 去重；针对 Ampere 及以上架构（`capability // 10 >= 8`），进一步合并张量选择与分支并按 `opt.num_stages` 构建多级软件流水线。

### Slide 23 · Triton GPU 核心硬件优化 Pass 汇总

![Slide 23：Triton GPU Passes 常见硬件专属优化汇总](/assets/slides/lecture-029/slide-23.jpg)

**Triton GPU 专属优化汇总（Triton GPU Passes）**

- Triton 编译器会对前序阶段生成的 IR 施加一系列面向 GPU 硬件架构的专属优化 Pass。
- 其中最具代表性的优化 Pass 包括：
  - **访存合并**（Coalescing）：调整线程与张量元素的映射布局以合并全局内存事务。
  - **FP32 点积优化**（F32 dot product optimization）：为单精度矩阵乘选择 TF32 或高精度拆解路径。
  - **CTA 规划**（CTA planning）：在多 CTA Cluster 硬件（如 Hopper）上规划跨 CTA 张量切分与多播。
  - **线程局部性**（Thread locality）：减少跨线程/跨 Warp 的不必要数据交换。
  - **矩阵乘法加速**（Matrix multiplication acceleration）：将矩阵乘算子布局转换为匹配 Tensor Core（MMA / WGMMA）的硬件格式。
  - **点积操作数优化**（Optimization of dot operands）：优化进入 Tensor Core 前的操作数存储与读取布局。
  - **数据去重**（Data de-duplication）：消除冗余数据拷贝与布局转换。
  - **指令重排**（Instructions reordering）：重排访存与计算指令以隐藏流水线延迟。
  - **TMA 降级**（TMA lowering）等：在 Hopper 及更新架构上将块加载降级为 Tensor Memory Accelerator 硬件指令。

---

## 六、逐行 IR 剖析：`add_kernel` 的 TTGIR 与数据流图（Slides 24–29）

### Slide 24 · IR 逐行导览：`add_kernel` 完整 TTGIR

![Slide 24：IR Walkthrough: add_kernel 完整 TTGIR 代码清单](/assets/slides/lecture-029/slide-24.jpg)

**IR 逐行导览：`add_kernel`（[完整 Gist](https://gist.github.com/kapilsh/cee55b221d7f91dc64fbac46f018163c)）**

以下为 `BLOCK_SIZE = 1024`、`num_warps = 4`、目标设备 `cuda:89`（Ada Lovelace 架构）时 `add_kernel` 编译产出的 TTGIR（Triton GPU IR）主体：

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
...
```

顶部 `#blocked` 编码属性定义了数据在 GPU 线程间的物理分布：每个线程连续持有 4 个元素（`sizePerThread = [4]`，即单次 128-bit 向量化访存），每 Warp 包含 32 线程，每 CTA 包含 4 个 Warp，单次并行覆盖 $4 \times 32 \times 4 = 512$ 个元素，处理 1024 长度张量块需每个线程迭代 2 轮；函数参数上的 `{tt.divisibility = 16 : i32}` 保证基地址与长度满足 16 对齐条件，是启用 128-bit 向量化加载/存储的前提。

### Slide 25 · 模块级硬件属性（Module Attributes）

![Slide 25：Module Attributes 模块级 GPU 硬件属性](/assets/slides/lecture-029/slide-25.jpg)

**模块属性（Module Attributes）**

```mlir
module attributes {
  "triton_gpu.num-ctas" = 1 : i32,
  "triton_gpu.num-warps" = 4 : i32,
  triton_gpu.target = "cuda:89",
  "triton_gpu.threads-per-warp" = 32 : i32
}
```

- `"triton_gpu.num-ctas" = 1`：单 CTA 执行（不启用多 CTA Cluster）。
- `"triton_gpu.num-warps" = 4`：每个线程块分配 4 个 Warp。
- `triton_gpu.target = "cuda:89"`：目标 GPU 计算能力为 `sm_89`（Ada Lovelace，如 RTX 4090 / L40）。
- `"triton_gpu.threads-per-warp" = 32`：NVIDIA 硬件 Warp 宽度为 32 线程，因此每线程块共 $4 \times 32 = 128$ 个线程。

### Slide 26 · 程序 ID 获取与索引区间构造

![Slide 26：Program ID and Range Creation 指令片段](/assets/slides/lecture-029/slide-26.jpg)

**程序 ID 与索引区间构造（Program ID and Range Creation）**

```mlir
%c1024_i32 = arith.constant 1024 : i32
%0 = tt.get_program_id x : i32
%1 = arith.muli %0, %c1024_i32 : i32
%2 = tt.make_range {end = 1024 : i32, start = 0 : i32} : tensor<1024xi32, #blocked>
```

逐行对应 Python 源码语义：
- `%c1024_i32`：将编译期常量 `BLOCK_SIZE = 1024` 固化为 32 位整数常量。
- `%0 = tt.get_program_id x`：对应 `pid = tl.program_id(axis=0)`，映射到 X 轴网格块号。
- `%1 = arith.muli %0, %c1024_i32`：对应 `block_start = pid * BLOCK_SIZE`。
- `%2 = tt.make_range`：对应 `tl.arange(0, BLOCK_SIZE)`，生成携带 `#blocked` 分布属性的静态形状张量 `tensor<1024xi32, #blocked>`。

### Slide 27 · 标量广播与算术指令（Splat 与 Add）

![Slide 27：Ops (Splat and add operations) 指令片段](/assets/slides/lecture-029/slide-27.jpg)

**算子：标量广播与加法运算（Ops (Splat and add operations)）**

```mlir
%3 = tt.splat %1 : i32 -> tensor<1024xi32, #blocked>
%4 = arith.addi %3, %2 : tensor<1024xi32, #blocked>
...
%13 = arith.addf %9, %12 : tensor<1024xf32, #blocked> loc(#loc11)
```

- 在强类型的 MLIR IR 中，标量 `i32` 无法直接与 `tensor<1024xi32, #blocked>` 相加，因此先通过 `tt.splat` 将标量 `%1`（`block_start`）扩展为同形状、同 `#blocked` 布局的张量 `%3`。
- `arith.addi %3, %2` 执行张量级整数加法，得到块内偏移量张量 `%4`（对应 `offsets = block_start + tl.arange(0, BLOCK_SIZE)`）。
- `arith.addf %9, %12` 执行张量级单精度浮点加法，得到输出结果张量 `%13`（对应 `output = x + y`）。

### Slide 28 · 内存加载与存储指令（Load 与 Store）

![Slide 28：Load and store operations 指令片段](/assets/slides/lecture-029/slide-28.jpg)

**加载与存储操作（Load and store operations）**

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

- `%7 = tt.splat %arg0`：将基址指针 `x_ptr` 广播为 1024 维指针张量。
- `%8 = tt.addptr %7, %4`：按偏移张量 `%4` 计算逐元素目标地址（对应 `x_ptr + offsets`）。
- `%9 = tt.load %8, %6` 与 `%12 = tt.load %11, %6`：携带边界掩码张量 `%6`（来自前文 `arith.cmpi slt`）从全局内存安全加载 `x` 与 `y`。
- `tt.store %15, %13, %6`：携带掩码 `%6` 将加法结果 `%13` 写回输出地址张量 `%15`（对应 `tl.store(output_ptr + offsets, output, mask=mask)`）。
- `tt.return`：核函数返回。

### Slide 29 · `add_kernel` 的 MLIR SSA 数据流可视化

![Slide 29：add_kernel 的 MLIR SSA 数据流可视化图](/assets/slides/lecture-029/slide-29.jpg)

**`add_kernel` MLIR SSA 数据流图解析**

整张图外层嵌套 `Module` 与 `add_kernel` 两个作用域框，内部按 Python 源代码行划分为 7 个逻辑分组框，每个灰底节点为精确的 MLIR SSA 指令，有向边表示操作数的数据依赖流向：

1. **右上 `pid = tl.program_id(axis=0)` 与 `block_start = pid * BLOCK_SIZE`**：`%0 = tt.get_program_id x : i32` 与 `%c1024_i32 = arith.constant 1024 : i32` 汇入 `%1 = arith.muli %0, %c1024_i32 : i32`。
2. **中右 `offsets = block_start + tl.arange(0, BLOCK_SIZE)`**：`%1` 经 `%3 = tt.splat %1` 广播，与 `%2 = tt.make_range {end = 1024 : i32, start = 0 : i32}` 一同输入 `%4 = arith.addi %3, %2`。
3. **中央 `mask = offsets < n_elements`**：`%5 = tt.splat %arg3` 与 `%4` 一同输入 `%6 = arith.cmpi slt, %4, %5`，生成布尔掩码。
4. **左中两框 `x = tl.load(x_ptr + offsets, mask=mask)` 与 `y = tl.load(y_ptr + offsets, mask=mask)`**：分别经 `tt.splat`（`%7`、`%10`）$\longrightarrow$ `tt.addptr`（`%8`、`%11`）$\longrightarrow$ `tt.load`（`%9`、`%12`），同时消费偏移张量 `%4` 与掩码 `%6`。
5. **中下 `output = x + y`**：`%9` 与 `%12` 汇入 `%13 = arith.addf %9, %12 : tensor<1024xf32>`。
6. **左下 `tl.store(output_ptr + offsets, output, mask=mask)`**：`%14 = tt.splat %arg2` $\longrightarrow$ `%15 = tt.addptr %14, %4` $\longrightarrow$ `tt.store %15, %13, %6` $\longrightarrow$ `tt.return`。

高清大图便于逐节点核对 SSA 编号与类型签名：

![Slide 29 高清原图：add_kernel 的完整 MLIR SSA 数据流可视化图](/assets/images/l029_mlir_visualized.png)

---

## 七、GPU MLIR Pass 实例、现场编码与参考资料（Slides 30–34）

### Slide 30 · GPU MLIR Pass 实例：`TritonGPUAccelerateMatmul` 的 TableGen 定义

![Slide 30：Example GPU MLIR Pass TritonGPUAccelerateMatmul 的 TableGen 定义](/assets/slides/lecture-029/slide-30.jpg)

**GPU MLIR Pass 实例：[TritonGPUAccelerateMatmul](https://github.com/search?q=repo%3Atriton-lang%2Ftriton%20TritonGPUAccelerateMatmul&type=code)**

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

- **底部注释**：由 TableGen 自动生成可供编译器 Pass 开发者继承实现的 C++ 基类（Codegens the base class that compiler pass writer can implement）。
- **字段说明**：
  - `Pass<"tritongpu-accelerate-matmul", "mlir::ModuleOp">`：声明命令行标志名与作用的顶层操作类型（`ModuleOp`）。
  - `summary` / `description`：简要说明该 Pass 的职责——优化 `dot` 指令的输入与输出张量布局，使其兼容硬件矩阵加速单元（如 NVIDIA Tensor Cores）。
  - `dependentDialects`：声明该 Pass 运行过程中可能引入或改写的三个依赖方言（`TritonGPUDialect`、`TritonNvidiaGPUDialect`、`TritonDialect`），确保 MLIR 上下文提前加载它们。

### Slide 31 · `TritonGPUAccelerateMatmulPass` 的 C++ 实现源码

![Slide 31：TritonGPUAccelerateMatmulPass 的 C++ 实现代码](/assets/slides/lecture-029/slide-31.jpg)

**`TritonGPUAccelerateMatmulPass` C++ 核心实现**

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

逐段解析 `runOnOperation()` 的执行逻辑：
1. **获取上下文与目标计算能力**：通过 `getContext()` 和 `getOperation()` 拿到当前 `MLIRContext` 与 `ModuleOp`，再调用 `getNVIDIAComputeCapability(m)` 读取模块属性中记录的 GPU 计算能力。
2. **注册重写模式**：创建 [mlir::RewritePatternSet](https://mlir.llvm.org/doxygen/classmlir_1_1RewritePatternSet.html) 并添加 `BlockedToMMA` 模式，负责将 `tt.dot` 的输入/输出布局由通用 `#blocked` 改写为适配当前硬件 Tensor Core 的 MMA 布局。
3. **贪心模式匹配与折叠**：调用 [applyPatternsAndFoldGreedily](https://mlir.llvm.org/doxygen/namespacemlir.html#a98d1a56c5c6dd1c979fb0b0b9abf705f) 迭代应用重写规则；若未能收敛，则调用 [signalPassFailure](https://mlir.llvm.org/doxygen/classmlir_1_1Pass.html#acbe6c01eab0d182f9dde665ea9708d01) 标记 Pass 失败。
4. **分解非原生混合精度点积**：选定 MMA 指令类型后，调用 `decomposeMixedModeDotOp(m, computeCapability)` 将目标硬件无法原生直接支持的混合精度 `dot` 算子拆解为显式类型转换与原生 MMA 指令序列。

### Slide 32 · 现场编码：调试与扩展编译器 Pass

![Slide 32：Live Coding 环节过渡页](/assets/slides/lecture-029/slide-32.jpg)

**现场编码（Live Coding）**

进入现场实战演示环节：运行随堂脚本 `vector_add.py`，借助 `MLIR_ENABLE_DUMP=1`、`ipdb` 交互调试以及 `compiled_kernel.asm` / `get_sass` 实时观察 Triton IR 到 SASS 的完整降级过程，并演示在 Triton 编译器源码树中新增与注册自定义 MLIR Pass 的工程步骤。本页左侧配图如下：

![Slide 32 原图配图：Live Coding 场景插画](/assets/images/l029_livecoding.jpeg)

### Slide 33 · 参考资料与文献索引

![Slide 33：Sources 参考资料列表](/assets/slides/lecture-029/slide-33.jpg)

**参考资料（Sources）**

- **Triton 源码**：阅读了大量上游源码（Triton Source Code: I read a lot of code）
- [Triton 原始论文](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)（Original Triton Paper — Tillet, Kung, Cox, MAPL 2019）
- [Triton 官方文档](https://triton-lang.org/main/dialects/dialects.html)（Triton Docs — 方言规范）
- [MLIR 官方文档](https://mlir.llvm.org/docs/)（MLIR Docs）
- [Triton 技术综述](https://www.jokeren.tech/slides/Triton_bsc.pdf)（Technical Overview of Triton — Keren Zhou, BSC Slides）
- [Lei Mao 的技术博客](https://leimao.github.io/)（Lei Mao's blog）
- [OpenJDK Babylon 项目 Triton 专题](https://openjdk.org/projects/babylon/articles/triton)（Babylon Project）
- [面向高效深度学习算子的敏捷开发](https://www.jokeren.tech/slides/triton_intel.pdf)（Towards Agile Development of Efficient Deep Learning Operators — Keren Zhou, Intel Slides）
- [使用 NVCC 工具链编译 CUDA 程序的完整过程](https://hpcgpu.mini.pw.edu.pl/cuda-compilation-toolchain/)（The process of a CUDA program compilation using the NVCC toolchain）
- [MLIR — 使用 TableGen 编写 Pass](https://www.jeremykun.com/2023/08/10/mlir-using-tablegen-for-passes/)（MLIR — Using Tablegen for Passes，Jeremy Kun）

### Slide 34 · 问答环节（Questions!）

![Slide 34：Questions! 问答环节结束页](/assets/slides/lecture-029/slide-34.jpg)

**问答环节（Questions!）**

本讲幻灯片正文到此结束，进入现场观众提问与讨论环节。下文第八节附上游仓库随堂完整代码 `vector_add.py` 及 AOT 生成的 C/H 文件深度解析，便于本地复现。

---

## 八、随堂源码与 AOT 生成文件完整解析

本讲上游目录 `upstream/lecture_029/` 附带三份完整工程文件：驱动与调试脚本 `vector_add.py`，以及通过 `triton/tools/compile.py` 离线生成的 C 头文件 `add_kernel.9969bdda_0123.h` 与源文件 `add_kernel.9969bdda_0123.c`。

### 8.1 `vector_add.py` 完整逐字源码

该脚本在调用 `add_kernel` 后，展示了三种核心底层分析手段：通过 `compiled_kernel.asm` 读取 TTIR 文本、借助 `ipdb.set_trace()` 挂起检查内存态编译对象并调用 `get_sass` 反汇编 CUBIN 为 SASS，以及利用 `torch.profiler.profile` 采集 CPU / CUDA 轨迹导出至 TensorBoard：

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

### 8.2 `add_kernel.9969bdda_0123.h` 完整逐字源码

离线编译生成的 C 头文件暴露模块加载、卸载与核函数启动接口；第 13 行的 `// tt-linker:` 元数据注释供 Triton AOT 链接器读取参数签名与编译配置（`BLOCK_SIZE = 64`、`num_warps = 1`、`num_stages = 3`）：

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

### 8.3 `add_kernel.9969bdda_0123.c` CUDA Driver API 启动器与内嵌 CUBIN 解析

该源文件完整揭示了 Triton 脱离 Python 运行时后的底层执行路径：直接基于 **CUDA Driver API**（`<cuda.h>`，而非 CUDA Runtime API `<cuda_runtime.h>`）加载内嵌 ELF64 CUBIN 并提交核函数。下方保留全部 66 行 C 控制逻辑，第 31 行的 10,960 字节十六进制二进制镜像数组仅展示 ELF 魔数头部（完整二进制字节数组位于上游文件 `upstream/lecture_029/add_kernel.9969bdda_0123.c`）：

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
    0x7f, 0x45, 0x4c, 0x46, 0x02, 0x01, 0x01, 0x33, /* 完整 10,960 字节 ELF64 二进制负载见上游源码第 31 行 */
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

**对生成代码的四项核心底层观测**：

1. **内嵌 ELF64 结构**：数组 `CUBIN_NAME[10960]` 以标准 ELF 魔数 `0x7f 'E' 'L' 'F'` 起始，节表直接封装 `.text.add_kernel`（SASS 机器码）、`.nv.info.add_kernel`、`.nv.shared.add_kernel`、`.nv.constant0.add_kernel`、`.nv_debug_line_sass` 与 `.nv_debug_ptx_txt`。
2. **内嵌 PTX 语义还原**：解码 `.nv_debug_ptx_txt` 节可见，本次 AOT 编译面向 `.version 8.4` / `.target sm_75`，声明 `.reqntid 32, 1, 1`（1 个 Warp = 32 线程）；由于 `BLOCK_SIZE = 64`，每个线程需计算两个相距 32 元素（128 字节）的地址偏移（`or.b32 %r13, %r12, 32` 与 `add.s64 %rd2, %rd1, 128`），通过谓词寄存器 `%p1` / `%p2` 保护的两路 `@%p1 ld.global.b32`、两条 `add.f32` 以及两路 `@%p1 st.global.b32` 完成全部 64 元素的向量加法。
3. **动态共享内存 Opt-in 配置**：`load_add_kernel_9969bdda_0123()` 在通过 `cuModuleLoadData` 与 `cuModuleGetFunction` 获取 `CUfunction` 句柄后，会检测核函数所需动态共享内存是否超过默认 48 KiB（49152 字节）；若超过且硬件允许，则调用 `cuFuncSetCacheConfig(..., CU_FUNC_CACHE_PREFER_SHARED)` 与 `cuFuncSetAttribute(..., CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, shared_optin)` 解锁更大共享内存配额。
4. **零 Python 依赖的 Driver API 启动**：启动入口在懒加载内核句柄后，将四个实参地址封装为 `void *args[4]`，直接调用 `cuLaunchKernel(..., gX, gY, gZ, 1 * 32, 1, 1, 0, stream, args, NULL)` 提交至目标 `CUstream`，整个执行路径完全脱离 Python 解释器与 `libcudart`。
