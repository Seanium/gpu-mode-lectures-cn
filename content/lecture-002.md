本讲由 Andreas Koepf 主讲，系统回顾经典教材 *Programming Massively Parallel Processors*（简称 **PMPP**）第 1 至第 3 章的核心内容，涵盖并行计算兴起的硬件动因、异构数据并行编程模型（Host/Device、显存管理、核函数启动与编译链）、多维网格与多维内存布局映射，并配套三个完整的官方实战项目：`vector_addition`（原生 CUDA C 向量加法）、`rgb_to_grayscale`（基于 PyTorch `load_inline` 的交错 RGB 转灰度图核函数）与 `mean_filter`（3D 多通道平面均值滤波核函数）。

---

## 课程议程与学习目标（Slides 1–2）

本讲对应 **CUDA-MODE Lecture 2**（原课件 `cuda_mode_lecture2.pptx`，共 33 页），严格围绕 PMPP 前三章展开：

1. **第 1 章：导论（Introduction）**——现代算力需求、CPU 功耗墙、CUDA 异构编程的崛起、阿姆达尔定律（Amdahl's Law）及并行编程的核心挑战。
2. **第 2 章：异构数据并行计算（Heterogeneous Data Parallel Computing）**——Host 与 Device 分工、CUDA C 扩展语法、`cudaMalloc`/`cudaMemcpy`/`cudaFree`、错误处理、1D 线程索引、函数限定符与 `nvcc` 编译链。
3. **第 3 章：多维网格与多维数据（Multidimensional Grids and Data）**——2D/3D Grid 与 Block 组织、行主序/列主序/Stride 内存线性化、图像均值滤波（含边界条件处理）与基础矩阵乘法核函数。

---

## 第一部分：并行计算导论（PMPP 第 1 章，Slides 3–8）

### 1.1 算力动机与 CPU 功耗墙（Slides 3–4）

现代高性能计算与人工智能对浮点吞吐量（FLOPS）的需求呈指数级增长（课件调侃为 *"GPU go brrr, more FLOPS please"*），其核心驱动力包括：

- **科学仿真与世界模型**：游戏物理引擎、气象预报、蛋白质折叠与机器人控制。
- **大模型规模定律（Scaling Laws）**：更大规模的模型展现出更强的推理与泛化能力，成为通向通用人工智能（AGI）的关键路径，服务于气候治理、医学研究等高价值领域；GPU 已成为现代深度学习不可或缺的底层算力支柱。

从处理器演进史来看，经典软件长期建立在**串行程序（Sequential Programs）**假设之上，依赖单核 CPU 主频提升来获得免费的性能红利。然而，大约自 **2003 年**起，CPU 频率提升趋势因**能耗与散热瓶颈**被迫放缓：

- **功耗墙（The Power Wall）**：根据 M. Horowitz、F. Labonte、O. Shacham、K. Olukotun、L. Hammond、C. Batten（1970–2010）以及 K. Rupp（2010–2017）的微处理器历史统计数据，芯片集成的晶体管数量（单位：千个）仍沿对数尺度从 $10^0$ 持续增长至 $10^8$，但单核时钟频率（MHz）却在数 GHz 处趋于平缓——继续拉高主频将导致芯片热密度过高而无法实现工程上可行的冷却散热。
- **转向多核时代**：硬件厂商由此转向多核（Multi-core）CPU 架构，软件开发者也被迫面对多线程编程带来的新复杂度，例如**死锁（Deadlocks）**与**数据竞争（Data Races）**。

### 1.2 CUDA 的崛起与异构协作（Slide 5）

- **并行计算核心范式**：CUDA 专为现代并行软件设计，GPU 的峰值浮点算力（Peak FLOPS）远高于多核 CPU。其核心原则是将计算任务细粒度地切分并分配给大量并发线程。
- **吞吐量优先的设计哲学**：GPU 聚焦于**海量线程的整体执行吞吐量（Execution Throughput）**。若程序仅启动少量线程，在 GPU 上反而表现极差。
- **CPU + GPU 异构协同**：在完整应用中，串行逻辑与控制流密集部分留在 CPU 执行，而数值计算密集且高度数据并行的部分卸载到 GPU 加速。
- **CUDA 与 GPGPU 演进**：**CUDA** 全称为 **Compute Unified Device Architecture**（统一计算设备架构）。在 CUDA 诞生之前的早期 **GPGPU**（通用 GPU 计算）时代，开发者只能借助图形学 API（如 OpenGL 或 Direct3D）将数值数组伪装成纹理并编写着色器来“曲线救国”。如今，得益于 GPU 硬件的大规模普及与成熟的 CUDA 编程模型，GPU 并行开发已成为主流工程能力。

### 1.3 阿姆达尔定律（Amdahl's Law，Slide 6）

并行加速比（Speedup）定义为原始慢系统耗时与加速后快系统耗时之比：

$$\text{speedup} = \frac{\text{slow\_sys\_time}}{\text{fast\_sys\_time}}$$

程序最终可达到的理论加速比上限，严格受限于其中**可并行化部分的占比 $p$**：

$$\text{speedup} < \frac{1}{1 - p}$$

- **实例**：如果一个程序中可并行部分 $p = 90\%$，即便将这 90% 的计算加速到耗时趋近于零，剩下 $10\%$ 的串行部分仍然决定整体加速比严格小于 $10\times$。
- **现实意义**：幸运的是，对于绝大多数真实科学与深度学习负载（尤其是大规模数据集上的张量运算），可并行占比 $p > 99\%$，因此在 GPU 上获得超过 $100\times$ 的端到端加速在工程上是完全可实现的。

### 1.4 并行编程的挑战与《PMPP》核心目标（Slides 7–8）

课件引用了一句经典工程警句：*"If you do not care about performance, parallel programming is very easy"*（如果你不在乎性能，并行编程非常简单）。在追求高性能的实践中，并行开发面临四大核心挑战：

1. **算法重构难度高**：设计高效并行算法通常远难于串行算法。例如，将带有数据依赖的递推计算（如前缀和 Prefix Sum / Scan）并行化，往往需要反直觉的算法思想。
2. **访存瓶颈主导（Memory-Bound）**：大量核函数的实际运行速度并非受限于算力，而是受限于显存延迟与显存带宽吞吐。
3. **输入数据敏感性**：并行程序的性能表现可能随输入数据的形状、分布与稀疏特性发生剧烈波动。
4. **同步开销**：并非所有应用都是“天然易并行（Embarrassingly Parallel）”的；线程间的同步（Synchronization）必然引入等待开销。

基于此，《PMPP》教材确立了三大教学目标：

1. **并行编程与计算思维（Parallel Programming & Computational Thinking）**：学会将问题分解为可并行的数据与计算模式。
2. **正确性与可靠性（Correct & Reliable）**：同时掌握功能正确性调试与性能瓶颈调试（Debugging Function & Performance）。
3. **可扩展性（Scalability）**：通过规范化与局部化内存访问（Regularize and Localize Memory Access），使算法能够随硬件规模平滑扩展。

《PMPP》以 GPU 作为具象学习载体，通过动手编写 CUDA 实例建立通用的并行编程底层思维——这些核心方法论同样可迁移至其他异构 AI 加速器。

---

## 第二部分：异构数据并行计算（PMPP 第 2 章，Slides 9–23）

### 2.1 异构数据并行与 RGB 转灰度图示例（Slides 9–10）

- **异构计算（Heterogeneous）**：指 CPU 与 GPU 协同工作。
- **数据并行（Data Parallelism）**：将大规模数据处理任务拆分为大量彼此独立、可并发执行的子计算。

本章引入两个典型数据并行案例：**向量加法（Vector Addition）**与 **RGB 图像转灰度图（RGB to Grayscale）**。在灰度转换中，每个输出像素的亮度值（Luminance，$L$）仅依赖对应位置的单个输入像素的红、绿、蓝三通道值，彼此完全独立，只需执行一次简单加权求和：

$$L = 0.21 \cdot r + 0.72 \cdot g + 0.07 \cdot b$$

> 注：Slide 9 给出的 Rec.709 亮度权重为 `0.21 / 0.72 / 0.07`（三者之和为 `1.00`）；而在 PMPP 原书及本讲 `grayscale_kernel.cu` 源码中沿用了 `0.21f * r + 0.71f * g + 0.07f * b`。

Slide 10 展示了 **PMPP Figure 2.2**（图像灰度转换中的数据并行性）：输入数组 `I[0], I[1], ..., I[N-1]` 中的每一个元素包含 `(r, g, b)` 三个分量，各自经过独立的加权计算单元一一映射到输出数组 `O[0], O[1], ..., O[N-1]`，像素之间不存在任何跨像素读写依赖。

### 2.2 CUDA C 编程模型与核心术语（Slide 11）

- **语法极简扩展**：CUDA C 在标准 ANSI C 的基础上仅引入少量关键字与执行配置语法。
- **标准术语**：CPU 称为**主机（Host）**，GPU 称为**设备（Device）**。
- **混合源码文件**：同一份 CUDA C 源码（`.cu`）可同时包含 Host 代码与 Device 代码。
- **核函数（Kernels）与线程网格（Grid of Threads）**：在设备上被批量并发执行的函数称为 **Kernel**；每启动一次 Kernel，就会在 GPU 上拉起一个由大量线程组成的 **Grid**。
- **并发重叠执行**：CPU（Host）代码与 GPU（Device）核函数可异步并发执行（Overlapped）。
- **大规模线程策略**：在 GPU 编程中不要畏惧启动海量线程——为每一个输出张量元素分配一个独立线程（One thread per output element）是最自然且高效的入门策略。

### 2.3 向量加法工作流（Slides 12–13）

向量加法体现了 GPU 编程最基础的转换思想：**将串行循环（Loop）替换为并发线程网格（Threads）**。因为向量 $C[i] = A[i] + B[i]$ 的每一位加法完全独立，天然适合数据并行。

Slide 13 给出了“单线程对应单向量元素”的映射示意：输入向量 $x$ 与输入向量 $y$ 的第 $i$ 个分量由第 $i$ 个线程读取并相加，写入输出向量 $z$ 的第 $i$ 个位置。

一个朴素（Naive）的端到端 GPU 向量加法包含五个标准步骤（Slide 12）：

1. 在设备端分配向量所需的显存空间（`cudaMalloc`）；
2. 将输入向量从主机内存拷贝至设备显存（Host → Device，`cudaMemcpy`）；
3. 启动核函数在 GPU 上执行逐元素加法；
4. 将计算结果从设备显存拷贝回主机内存（Device → Host，`cudaMemcpy`）；
5. 释放设备端显存（`cudaFree`）。

**工程实践提示**：在实际深度学习与高性能计算系统中，我们通常会**尽可能长时间地将数据常驻在 GPU 显存中**，从而连续异步调度多个核函数（Asynchronously schedule many kernel launches），避免反复跨越 PCIe 总线做低效的 Host ↔ Device 拷贝。

### 2.4 CUDA 显存分配、拷贝与错误处理（Slides 14–16）

NVIDIA GPU 拥有独立于 CPU 内存的板载 DRAM，在 CUDA 内存模型中称为**设备全局显存（Device Global Memory）**（其余片上存储层级如 Shared Memory、Constant Memory 等将在 PMPP 第 5 章展开）。

#### 1. 显存分配与释放：`cudaMalloc` & `cudaFree`（Slide 14）

```c
float *A_d;
size_t size = n * sizeof(float);  // 以字节为单位的总大小
cudaMalloc((void**)&A_d, size);   // 注意：第一个参数是指向指针的指针 (void**)
...
cudaFree(A_d);
```

- `cudaMalloc` 之所以接收 `(void**)&A_d`（指针的地址），是因为函数返回值已被用于返回错误状态码 `cudaError_t`，分配好的设备地址必须通过输出参数写回指针变量 `A_d`。

#### 2. 主机与设备间数据传输：`cudaMemcpy`（Slide 15）

```c
// 将输入向量从主机内存拷贝到设备显存 (host -> device)
cudaMemcpy(A_d, A_h, size, cudaMemcpyHostToDevice);
cudaMemcpy(B_d, B_h, size, cudaMemcpyHostToDevice);
...
// 将计算结果从设备显存拷回主机内存 (device -> host)
cudaMemcpy(C_h, C_d, size, cudaMemcpyDeviceToHost);
```

参数顺序遵循标准 C `memcpy(dst, src, count)` 约定，第四个参数显式指明拷贝方向（`cudaMemcpyHostToDevice` 或 `cudaMemcpyDeviceToHost`）。

#### 3. CUDA 错误检查（Slide 16）

- 所有 CUDA Runtime API 调用均返回 `cudaError_t` 类型的状态码。
- 只要返回值不等于 `cudaSuccess`，就意味着发生了错误（如显存不足、非法参数、核函数启动配置超限等）。
- 工程上**必须始终检查 CUDA API 返回状态**，例如通过封装 `gpuErrchk` 宏或 PyTorch 中的 `C10_CUDA_KERNEL_LAUNCH_CHECK()` 宏在出错第一时间打印 `cudaGetErrorString(code)`、文件名与行号。

### 2.5 核函数、SPMD、线程坐标与限定符（Slides 17–20）

#### 1. 核函数与线程层次（Slide 17）

- 调用核函数 `fn<<<...>>>(...)` 会启动一个线程网格（Grid）。
- 网格中的所有线程执行**完全相同的代码指令流**，处理不同的数据切片，这种并行执行模型称为 **SPMD（Single Program, Multiple Data，单程序多数据）**。
- 线程采用两级层次结构组织：**网格（Grid）由若干线程块（Thread Blocks）组成，每个线程块由若干线程（Threads）组成**。
- 硬件架构规定：单个线程块最多包含 **1024 个线程**。

#### 2. 核函数内置坐标变量（Slides 18–19）

在核函数内部，硬件为每个线程自动提供内置坐标与维度变量：

- `blockIdx`：当前线程所在线程块在 Grid 中的索引；
- `threadIdx`：当前线程在所属 Block 内的局部索引；
- `blockDim`：每个线程块包含的线程数。

课件用电话号码体系类比这组两级坐标：`blockIdx` 相当于“区号（Area Code）”，`threadIdx` 相当于“本地号码（Local Phone Number）”，二者组合即可在全 Grid 范围内唯一标识任意一个线程，从而让执行相同代码的不同线程确定各自负责的数据下标。对于 1D 向量加法，线程全局索引公式为：

```c
int i = blockIdx.x * blockDim.x + threadIdx.x;
```

Slide 19 展示了 **PMPP Figure 2.9**（网格内所有线程执行相同核函数代码）：`Block 0`（线程 `0..255`）、`Block 1`（线程 `0..255`）直至 `Block N-1`（线程 `0..255`），所有线程并行执行相同的两行语句 `i = blockIdx.x * blockDim.x + threadIdx.x; C[i] = A[i] + B[i];`，但凭借不同的 `blockIdx.x` 与 `threadIdx.x` 精确访问互不重叠的数组元素。

#### 3. 函数声明限定符（Slide 20，PMPP Figure 2.11）

CUDA C 提供三个函数声明限定符，决定函数的调用方、执行位置与执行实体：

| 限定符（Qualifier Keyword） | 可调用位置（Callable From） | 执行位置（Executed On） | 执行主体（Executed By） |
| :--- | :--- | :--- | :--- |
| `__host__`（默认） | Host | Host | 调用方主机线程（Caller host thread） |
| `__global__` | Host（或支持动态并行的 Device） | Device | 新启动的设备线程网格（New grid of device threads） |
| `__device__` | Device | Device | 调用方设备线程（Caller device thread） |

- 用 `__global__` 声明的函数即 CUDA **核函数（Kernel）**，调用它会启动一个新的设备线程网格（且返回类型必须为 `void`）。
- 用 `__device__` 声明的辅助函数只能由 GPU 线程内部调用。
- 若在函数声明前**同时标注 `__host__ __device__`**，编译器将同时生成 CPU 版本与 GPU 版本的机器码，便于复用通用数学或工具函数。

### 2.6 向量加法核函数、启动配置与 `nvcc` 编译链（Slides 21–23）

#### 1. 带边界检查的向量加法核函数（Slide 21）

由于向量长度 `n` 未必能被线程块大小 `blockDim.x` 整除，最后一个线程块中必然存在索引 `i >= n` 的多余线程。因此核函数内部**必须进行边界检查（Bounds Check）**，防止越界读写未分配的设备显存：

```c
// compute vector sum C = A + B
// each thread performs one pair-wise addition
__global__
void vecAddKernel(float* A, float* B, float* C, int n) {
  int i = threadIdx.x + blockDim.x * blockIdx.x;
  if (i < n) {  // check bounds
    C[i] = A[i] + B[i];
  }
}
```

#### 2. 核函数启动配置语法（Slide 22）

启动核函数时，通过尖括号 `<<<numBlocks, numThreads>>>` 指定执行配置（后续课程还会引入第 3 个参数动态共享内存字节数与第 4 个参数 `cudaStream_t`）：

```c
dim3 numThreads(256);
dim3 numBlocks((n + numThreads.x - 1) / numThreads.x);
vecAddKernel<<<numBlocks, numThreads>>>(A_d, B_d, C_d, n);
```

> 注：Slide 22 原片中简写为 `dim3 numBlocks((n + numThreads - 1) / numThreads);`，在实际 C++ 编译中 `dim3` 结构体不能直接参与标量整除运算，需访问 `.x` 分量或使用整型 `unsigned int` 配合向上取整辅助函数 `cdiv(n, numThreads)`（见下文 `vector_addition.cu` 完整实现）。

#### 3. CUDA 编译工具链：`nvcc` → PTX → SASS（Slide 23）

- **`nvcc`（NVIDIA CUDA Compiler）**：负责分离 Host 与 Device 代码，将 CUDA 核函数编译为 **PTX**（Parallel Thread Execution）。
- **PTX**：一种面向 NVIDIA GPU 的低级虚拟指令集与虚拟机（VM）中间表示，屏蔽了不同代际 GPU 的部分微架构差异以保证前向兼容性。
- **SASS**：图形/计算驱动程序（或编译期 `ptxas` 汇编器）最终将 PTX 翻译为针对具体 GPU 硬件架构的可执行原生二进制机器码 **SASS**。

---

## 第三部分：多维网格与多维数据映射（PMPP 第 3 章，Slides 24–33）

### 3.1 多维 Grid/Block 层次与内置变量（Slides 24–27）

处理图像、矩阵和张量等高维数据时，CUDA 允许将两级层次结构（Grid 与 Block）直接配置为 **1D、2D 或 3D 坐标空间**：

- **共享内存作用域**：同一个线程块（Block）内的所有线程可以共同访问该块的**片上共享内存（Shared Memory）**，单块线程总数上限仍为 **1024**（即 `blockDim.x * blockDim.y * blockDim.z <= 1024`）。
- **Slide 25（PMPP Figure 3.1 多维网格组织示例）**：Host 端先后向 Device 发射 `Kernel 1`（对应 `Grid 1`，包含 $2 \times 2$ 个线程块 `Block(0,0)`、`Block(0,1)`、`Block(1,0)`、`Block(1,1)`）与 `Kernel 2`（对应 `Grid 2`）。放大查看 `Block(1,1)` 可见其内部组织为一个三维线程块（$2 \times 2 \times 4 = 16$ 个线程，按教材记法标示为 `Thread(0,0,0)` 至 `Thread(0,1,3)` 及后层 `Thread(1,0,0)` 至 `Thread(1,0,3)`）。
- **动态网格尺寸与调度独立性（Slide 26）**：
  - 每次核函数启动都可根据当前输入张量的形状动态计算不同的 Grid 尺寸，典型启动规模涵盖数千乃至数百万个线程。
  - 遵循“单线程负责单输出元素”（例如一像素一线程、一张量元素一线程）的直观映射。
  - **调度顺序任意**：硬件可以按任意顺序调度不同线程块执行，程序不可依赖块间执行次序。
  - **低维简化**：不需要三维时，将未使用的维度设为 `1`（例如 1D 用于序列、2D 用于图像）：

```c
dim3 grid(32, 1, 1);
dim3 block(128, 1, 1);
kernelFunction<<<grid, block>>>(...);
// 总线程数: 128 * 32 = 4096
```

- **核函数内置变量汇总（Slide 27）**：

| 内置变量 | 类型 | 说明 |
| :--- | :--- | :--- |
| `blockIdx` | `uint3` | 当前线程块的 3D 坐标（`.x`, `.y`, `.z`） |
| `threadIdx` | `uint3` | 当前线程在块内的 3D 坐标（`.x`, `.y`, `.z`） |
| `blockDim` | `dim3` | 每个线程块各维度的线程数量（网格内所有线程取值相同） |
| `gridDim` | `dim3` | 整个网格各维度的线程块数量（网格内所有线程取值相同） |

### 3.2 多维数组在内存中的线性布局（Slide 28）

尽管算法逻辑上存在 2D、3D 乃至 $N$ 维数组，但物理 DRAM 在底层始终是一段**平坦的 1D 字节序列**。将 2D 矩阵线性化（Linearize）到 1D 内存主要有两种经典方式，而 PyTorch Tensor 与 NumPy `ndarray` 则统一通过**步长（Strides）**来描述任意维度的物理排布：

1. **行主序（Row-Major，C/C++/CUDA/PyTorch 默认）**：同一行的元素在物理内存中连续存放。例如 $3 \times 3$ 矩阵：
   $$\begin{bmatrix} A & B & C \\ D & E & F \\ G & H & I \end{bmatrix} \xrightarrow{\text{Row-Major 线性化}} [A, B, C, D, E, F, G, H, I]$$
   对于高 $H$、宽 $W$ 的二维数组（如 Slide 28 所示 $4 \times 4$ 矩阵，逻辑坐标 `(0,0)..(0,3)`, `(1,0)..(1,3)`, `(2,0)..(2,3)`, `(3,0)..(3,3)` 按行依次首尾拼接），逻辑坐标 `(row, col)` 对应的 1D 偏移地址为：
   $$\text{offset}_{\text{row-major}} = \text{row} \times W + \text{col}$$
2. **列主序（Column-Major，Fortran/MATLAB/cuBLAS 默认）**：同一列的元素在物理内存中连续存放。若以列优先填入相同物理序列 `[A, B, C, D, E, F, G, H, I]`，则其逻辑视图对应：
   $$\begin{bmatrix} A & D & G \\ B & E & H \\ C & F & I \end{bmatrix}$$
   逻辑坐标 `(row, col)` 对应的 1D 偏移地址为 $\text{offset}_{\text{col-major}} = \text{col} \times H + \text{row}$。

### 3.3 图像均值滤波与边界条件处理（Slides 29–31）

Slide 29 引入 **PMPP 3.3 节（p. 60）图像模糊示例（Image Blur / Mean Filter）**，对应 **PMPP Figure 3.6**（原花束图像与模糊后图像对比）：

- **多读单写模式**：每个线程仍只负责计算并写入 **1 个输出像素**，但需要读取该像素周围 $(2r + 1) \times (2r + 1)$ 方形邻域内的多个输入像素并求均值。
- **通道扩展**：教材示例先以单通道灰度图讲解，但可无缝扩展至多通道 RGB 图像（利用 `threadIdx.z` 索引通道）。
- **行主序寻址与有效计数**：输入/输出指针均按行主序寻址；同时维护计数器 `pixels` 精确记录落入图像有效范围内的邻域像素个数，避免边缘像素因除以固定常数 $(2r+1)^2$ 而产生黑边变暗失真。
- **双重边界保护**：外层检查线程坐标是否在图像内（`col < width && row < height`），内层检查每个邻域采样点 `(curRow, curCol)` 是否越出图像四条边。

Slide 30 展示了 **PMPP Figure 3.9（图像边缘像素的边界条件处理）**，以半径 `radius = 1`（$3 \times 3$ 滤波窗）为例标出 5 种典型的边界情形：

| 标号 | 中心像素位置 | 落入图像内部的有效像素数 | 越界被跳过的采样点数 |
| :--- | :--- | :--- | :--- |
| 情形 1 | 左上角顶点 | 4（$2 \times 2$） | 5 |
| 情形 2 | 左边界内部 | 6（$3 \times 2$） | 3 |
| 情形 3 | 上边界内部 | 6（$2 \times 3$） | 3 |
| 情形 4 | 右边界内部 | 6（$3 \times 2$） | 3 |
| 情形 5 | 右下角顶点 | 4（$2 \times 2$） | 5 |

Slide 31 直接展示了多通道均值滤波核函数 `mean_filter_kernel` 的完整源码（与官方项目 `mean_filter/mean_filter_kernel.cu` 完全一致，见下文第四部分全量代码）。

### 3.4 矩阵乘法朴素核函数（Slides 32–33）

矩阵乘法（Matrix Multiplication）是科学计算、工程仿真与深度学习的核心基础算子，本质是计算左矩阵 $M$ 的行向量与右矩阵 $N$ 的列向量的内积：

$$P[\text{row}, \text{col}] = \sum_{k=0}^{\text{Width}-1} M[\text{row}, k] \cdot N[k, \text{col}]$$

- **线程映射策略**：同样采用“单线程负责输出矩阵 $P$ 中的一个元素”，下面以方阵（`rows == cols == Width`）为例。
- **Slide 32（PMPP Figure 3.11 完整核函数代码）**：

```c
__global__ void MatrixMulKernel(float* M, float* N,
                                float* P, int Width) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if ((row < Width) && (col < Width)) {
        float Pvalue = 0;
        for (int k = 0; k < Width; ++k) {
            Pvalue += M[row * Width + k] * N[k * Width + col];
        }
        P[row * Width + col] = Pvalue;
    }
}
```

- **Slide 33（PMPP Figure 3.10 输出矩阵分块映射示意图）**：展示通过多个维度为 `BLOCK_WIDTH × BLOCK_WIDTH` 的线程块平铺覆盖输出矩阵 $P$（维度 `WIDTH × WIDTH`）。块内坐标为 `(row, col)` 的单个线程沿行扫描 $M$ 的整条第 `row` 行、沿列扫描 $N$ 的整条第 `col` 列，累加乘积后写回 `P[row * Width + col]`。

---

## 第四部分：官方实战代码库全量源码（`lecture_002/`）

根据 `upstream/lecture_002/README.md`，运行以下三个示例需提前安装 **PyTorch（2.1.2 或更高版本）** 与 **CUDA Toolkit（含 `nvcc` 编译器）**：

- `vector_addition`：经典独立 CUDA C 示例，在目录内执行 `make` 即可编译生成可执行文件。
- `rgb_to_grayscale`：通过 PyTorch 的 `torch.utils.cpp_extension.load_inline` 即时编译自定义 CUDA 核函数，读取输入图像并输出灰度图 `output.png`（在目录内运行 `python rgb_to_grayscale.py`）。
- `mean_filter`：同样基于 `load_inline` 编译 3D 多通道均值滤波核函数，对每个 RGB 通道独立计算方形邻域均值并保存至 `output.png`（在目录内运行 `python mean_filter.py`）。

### 4.1 示例一：原生 CUDA C 向量加法（`vector_addition/`）

#### 文件路径：`upstream/lecture_002/vector_addition/Makefile`

```makefile
NVCC        = /usr/local/cuda/bin/nvcc
NVCC_FLAGS  = -O3 -I/usr/local/cuda/include
LD_FLAGS    = -lcudart -L/usr/local/cuda/lib64
EXE	        = vector_addition
OBJ	        = vector_addition.o

default: $(EXE)

vector_addition.o: vector_addition.cu
	$(NVCC) -c -o $@ vector_addition.cu $(NVCC_FLAGS)

$(EXE): $(OBJ)
	$(NVCC) $(OBJ) -o $(EXE) $(LD_FLAGS)

clean:
	rm -rf *.o $(EXE)
```

#### 文件路径：`upstream/lecture_002/vector_addition/vector_addition.cu`

```cuda
#include <cuda.h>
#include <stdio.h>

// compute vector sum C = A + B
// each thread peforms one pair-wise addition
__global__ void vecAddKernel(float *A, float *B, float *C, int n) {
  int i = threadIdx.x + blockDim.x * blockIdx.x;
  if (i < n) {
    C[i] = A[i] + B[i];
  }
}

// https://stackoverflow.com/questions/14038589/what-is-the-canonical-way-to-check-for-errors-using-the-cuda-runtime-api
#define gpuErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    if (abort) {
      exit(code);
    }
  }
}

inline unsigned int cdiv(unsigned int a, unsigned int b) {
  return (a + b - 1) / b;
}

void vecAdd(float *A, float *B, float *C, int n) {
  float *A_d, *B_d, *C_d;
  size_t size = n * sizeof(float);

  cudaMalloc((void **)&A_d, size);
  cudaMalloc((void **)&B_d, size);
  cudaMalloc((void **)&C_d, size);

  cudaMemcpy(A_d, A, size, cudaMemcpyHostToDevice);
  cudaMemcpy(B_d, B, size, cudaMemcpyHostToDevice);

  const unsigned int numThreads = 256;
  unsigned int numBlocks = cdiv(n, numThreads);

  vecAddKernel<<<numBlocks, numThreads>>>(A_d, B_d, C_d, n);
  gpuErrchk(cudaPeekAtLastError());
  gpuErrchk(cudaDeviceSynchronize());

  cudaMemcpy(C, C_d, size, cudaMemcpyDeviceToHost);

  cudaFree(A_d);
  cudaFree(B_d);
  cudaFree(C_d);
}

int main() {
  const int n = 1000;
  float A[n];
  float B[n];
  float C[n];

  // generate some dummy vectors to add
  for (int i = 0; i < n; i += 1) {
    A[i] = float(i);
    B[i] = A[i] / 1000.0f;
  }

  vecAdd(A, B, C, n);

  // print result
  for (int i = 0; i < n; i += 1) {
    if (i > 0) {
      printf(", ");
      if (i % 10 == 0) {
        printf("\n");
      }
    }
    printf("%8.3f", C[i]);
  }
  printf("\n");
  return 0;
}
```

### 4.2 示例二：PyTorch `load_inline` RGB 转灰度图（`rgb_to_grayscale/`）

本示例使用 Grace Hopper 肖像作为测试输入图像，经由 `permute(1, 2, 0)` 转换为 `(H, W, 3)` 交错 RGB 布局后送入 2D CUDA 核函数：

![Grace Hopper 官方测试原图（rgb_to_grayscale 示例输入图像，经 permute(1, 2, 0) 转为 HWC 交错三通道 RGB 张量后由 2D 网格逐像素加权求和转为单通道灰度图）](/assets/images/l002_rgb_to_grayscale_Grace_Hopper.jpg)

#### 文件路径：`upstream/lecture_002/rgb_to_grayscale/rgb_to_grayscale.py`

```python
from pathlib import Path
import torch
from torchvision.io import read_image, write_png
from torch.utils.cpp_extension import load_inline


def compile_extension():
    cuda_source = Path("grayscale_kernel.cu").read_text()
    cpp_source = "torch::Tensor rgb_to_grayscale(torch::Tensor image);"

    # Load the CUDA kernel as a PyTorch extension
    rgb_to_grayscale_extension = load_inline(
        name="rgb_to_grayscale_extension",
        cpp_sources=cpp_source,
        cuda_sources=cuda_source,
        functions=["rgb_to_grayscale"],
        with_cuda=True,
        extra_cuda_cflags=["-O2"],
        # build_directory='./cuda_build',
    )
    return rgb_to_grayscale_extension


def main():
    """
    Use torch cpp inline extension function to compile the kernel in grayscale_kernel.cu.
    Read input image, convert it to grayscale via custom cuda kernel and write it out as png.
    """
    ext = compile_extension()

    x = read_image("Grace_Hopper.jpg").permute(1, 2, 0).cuda()
    print("mean:", x.float().mean())
    print("Input image:", x.shape, x.dtype)

    assert x.dtype == torch.uint8

    y = ext.rgb_to_grayscale(x)

    print("Output image:", y.shape, y.dtype)
    print("mean", y.float().mean())
    write_png(y.permute(2, 0, 1).cpu(), "output.png")


if __name__ == "__main__":
    main()
```

#### 文件路径：`upstream/lecture_002/rgb_to_grayscale/grayscale_kernel.cu`

```cuda
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>


__global__
void rgb_to_grayscale_kernel(unsigned char* output, unsigned char* input, int width, int height) {
    const int channels = 3;

    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < width && row < height) {
        int outputOffset = row * width + col;
        int inputOffset = (row * width + col) * channels;

        unsigned char r = input[inputOffset + 0];   // red
        unsigned char g = input[inputOffset + 1];   // green
        unsigned char b = input[inputOffset + 2];   // blue

        output[outputOffset] = (unsigned char)(0.21f * r + 0.71f * g + 0.07f * b);
    }
}


// helper function for ceiling unsigned integer division
inline unsigned int cdiv(unsigned int a, unsigned int b) {
  return (a + b - 1) / b;
}


torch::Tensor rgb_to_grayscale(torch::Tensor image) {
    assert(image.device().type() == torch::kCUDA);
    assert(image.dtype() == torch::kByte);

    const auto height = image.size(0);
    const auto width = image.size(1);

    auto result = torch::empty({height, width, 1}, torch::TensorOptions().dtype(torch::kByte).device(image.device()));

    dim3 threads_per_block(16, 16);     // using 256 threads per block
    dim3 number_of_blocks(cdiv(width, threads_per_block.x),
                          cdiv(height, threads_per_block.y));

    rgb_to_grayscale_kernel<<<number_of_blocks, threads_per_block, 0, torch::cuda::getCurrentCUDAStream()>>>(
        result.data_ptr<unsigned char>(),
        image.data_ptr<unsigned char>(),
        width,
        height
    );

    // check CUDA error status (calls cudaGetLastError())
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return result;
}
```

### 4.3 示例三：PyTorch `load_inline` 3D 多通道均值滤波（`mean_filter/`）

与 `rgb_to_grayscale` 不同，`mean_filter` 直接保留 `torchvision.io.read_image` 返回的 `(C, H, W)` 平面（Planar）三通道连续布局，并利用 `dim3 threads_per_block(16, 16, channels)` 将三个颜色通道直接映射到线程块的 $z$ 维（`radius = 8` 对应 $17 \times 17$ 方形均值窗口）：

![Grace Hopper 官方测试原图（mean_filter 示例输入图像，保持 CHW 平面三通道连续布局，通过 3D 线程块在 radius=8 的 17×17 邻域内分通道计算均值模糊）](/assets/images/l002_mean_filter_Grace_Hopper.jpg)

#### 文件路径：`upstream/lecture_002/mean_filter/mean_filter.py`

```python
from pathlib import Path
import torch
from torchvision.io import read_image, write_png
from torch.utils.cpp_extension import load_inline


def compile_extension():
    cuda_source = Path("mean_filter_kernel.cu").read_text()
    cpp_source = "torch::Tensor mean_filter(torch::Tensor image, int radius);"

    # Load the CUDA kernel as a PyTorch extension
    rgb_to_grayscale_extension = load_inline(
        name="mean_filter_extension",
        cpp_sources=cpp_source,
        cuda_sources=cuda_source,
        functions=["mean_filter"],
        with_cuda=True,
        extra_cuda_cflags=["-O2"],
        # build_directory='./cuda_build',
    )
    return rgb_to_grayscale_extension


def main():
    """
    Use torch cpp inline extension function to compile the kernel in mean_filter_kernel.cu.
    Read input image, convert apply mean filter custom cuda kernel and write result out into output.png.
    """
    ext = compile_extension()

    x = read_image("Grace_Hopper.jpg").contiguous().cuda()
    assert x.dtype == torch.uint8
    print("Input image:", x.shape, x.dtype)

    y = ext.mean_filter(x, 8)

    print("Output image:", y.shape, y.dtype)
    write_png(y.cpu(), "output.png")


if __name__ == "__main__":
    main()
```

#### 文件路径：`upstream/lecture_002/mean_filter/mean_filter_kernel.cu`

```cuda
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>


__global__
void mean_filter_kernel(unsigned char* output, unsigned char* input, int width, int height, int radius) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int channel = threadIdx.z;

    int baseOffset = channel * height * width;
    if (col < width && row < height) {

        int pixVal = 0;
        int pixels = 0;

        for (int blurRow=-radius; blurRow <= radius; blurRow += 1) {
            for (int blurCol=-radius; blurCol <= radius; blurCol += 1) {
                int curRow = row + blurRow;
                int curCol = col + blurCol;
                if (curRow >= 0 && curRow < height && curCol >=0 && curCol < width) {
                    pixVal += input[baseOffset + curRow * width + curCol];
                    pixels += 1;
                }
            }
        }

        output[baseOffset + row * width + col] = (unsigned char)(pixVal / pixels);
    }
}


// helper function for ceiling unsigned integer division
inline unsigned int cdiv(unsigned int a, unsigned int b) {
  return (a + b - 1) / b;
}


torch::Tensor mean_filter(torch::Tensor image, int radius) {
    assert(image.device().type() == torch::kCUDA);
    assert(image.dtype() == torch::kByte);
    assert(radius > 0);

    const auto channels = image.size(0);
    const auto height = image.size(1);
    const auto width = image.size(2);

    auto result = torch::empty_like(image);

    dim3 threads_per_block(16, 16, channels);
    dim3 number_of_blocks(
        cdiv(width, threads_per_block.x),
        cdiv(height, threads_per_block.y)
    );

    mean_filter_kernel<<<number_of_blocks, threads_per_block, 0, torch::cuda::getCurrentCUDAStream()>>>(
        result.data_ptr<unsigned char>(),
        image.data_ptr<unsigned char>(),
        width,
        height,
        radius
    );

    // check CUDA error status (calls cudaGetLastError())
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return result;
}
```
