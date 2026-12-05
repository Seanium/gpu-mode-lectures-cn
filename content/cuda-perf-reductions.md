---
title: CUDA 性能优化清单与归约算子（L8–L9）
---

本模块对应 GPU MODE 课程 **Lecture 8（CUDA Performance Checklist）** 与 **Lecture 9（Reductions）**，主讲人为 Mark Saroufim，核心理论框架源自 *Programming Massively Parallel Processors (PMPP)* 第 5–6、9–10 章与 NVIDIA 经典优化指南<d-footnote>上游代码仓库：`upstream/lecture_008/` 与 `upstream/lecture_009/`。Lecture 8 侧重以 Nsight Compute (`ncu`) 驱动的系统化 CUDA 性能排障清单；Lecture 9 将这套清单完整应用于并行归约（Parallel Reduction）算子的迭代优化，并深入剖析 GPU 浮点非结合性与非确定性问题。</d-footnote>。

这两讲构成了 GPU 算子优化的方法论基石：Lecture 8 建立了面向 SM、Warp、Cache Sector、Shared Memory Bank 与原子操作的**系统性诊断清单**；Lecture 9 则以深度学习中最基础的聚合原语——**归约（Reduction）**——为载体，完整演示如何将一个存在严重分支发散与非合并访存的朴素核函数，逐步演进为共享内存分块、线程粗化、Warp Shuffle 寄存器规约及多流多卡流水线实现，并揭示并行化背后不可忽视的 IEEE 754 数值陷阱。

---

## Lecture 8: CUDA 性能优化清单（Performance Checklist）

在 Lecture 8 中，Mark Saroufim 给出了一个极简但高效的 Profiling 工作流（见 `upstream/lecture_008/README.md`）：

```bash
nvcc -o benchmark file.cu
ncu benchmark
```

优化 GPU 核函数的第一原则是**基于硬件计数器（Nsight Compute, `ncu`）定位瓶颈**，区分当前核函数受限于**访存带宽（Memory-bound）**、**计算吞吐（Compute-bound）**还是**延迟与调度（Latency-bound）**。下面按 `upstream/lecture_008/` 中的 7 项核心机制逐一拆解完整的 CUDA 性能检查清单。

### 8.1 内存合并（Memory Coalescing）

GPU 全局内存（HBM/GDDR）并非按单字节响应单个线程的访存请求，而是由 **Warp（32 个线程）** 统一发出内存事务，硬件内存控制器以 **32 字节扇区（Sector）** 为最小传输粒度（L1/L2 Cache Line 为 128 字节，由 4 个 32 字节 Sector 组成）。

- **合并访问（Coalesced Access）**：当一个 Warp 内连续的 32 个线程访问连续的 32 个 `float`（共 $32 \times 4 = 128\text{ B}$）且地址对齐时，硬件将其合并为 **1 条 128B 缓存行（4 个 32B Sector）** 事务，有效带宽利用率达到 100%。
- **跨步访问（Strided / Non-Coalesced Access）**：若线程按步长 $s > 1$ 访问数组，同一 Warp 的请求会分散到多个不同的 32B 扇区中。尽管只使用其中部分元素，硬件仍须搬运整个 32B 扇区，造成严重的**总线带宽浪费（Over-fetching）**。

#### 上游源码对比：`coalesce.cu`

`upstream/lecture_008/coalesce.cu` 直接对比了步长为 2 的非合并拷贝与步长为 1 的合并拷贝（数组长度 $n = 2^{24}$）：

```cuda
// upstream/lecture_008/coalesce.cu
__global__ void copyDataNonCoalesced(float *in, float *out, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        out[index] = in[(index * 2) % n];
    }
}

__global__ void copyDataCoalesced(float *in, float *out, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        out[index] = in[index];
    }
}
```

在 `copyDataNonCoalesced` 中，同一 Warp 的 32 个线程读取 `in[0], in[2], in[4], ..., in[62]`，跨越了 256 字节（8 个 32B Sector），其中 50% 的搬运字节被丢弃，有效读取带宽直接减半。

#### 结构体数组（AoS）vs 数组结构体（SoA）与 `float4` 向量化访存

在实际工程中，导致非合并访存的两大常见来源与优化手段如下：

| 模式 / 优化技术 | 内存排布与指令特征 | 对 32B Sector 与指令发射的影响 |
| :--- | :--- | :--- |
| **AoS（Array of Structures）** | `struct Particle { float x, y, z, w; }; Particle p[N];` 仅读取 `p[tid].x` 时步长为 16B（4 floats） | 单 Warp 跨越 512B（16 个 Sector），75% 传输带宽被 `y, z, w` 浪费 |
| **SoA（Structure of Arrays）** | `struct Particles { float *x, *y, *z, *w; };` 仅读取 `x[tid]` 时步长为 4B | 单 Warp 仅需 4 个 Sector（128B），100% 有效载荷 |
| **向量化加载（`float4` / `LDG.E.128`）** | `reinterpret_cast<float4*>(in)[idx]`，单线程一次加载 128 bit（16B） | 将指令发射数降为 $1/4$，减少地址计算与 LSU 指令槽压力，更容易打满 HBM 带宽 |

使用 `float4` 向量化访问时必须确保**起始指针按 16 字节对齐**且处理尾部不足 4 个元素的边界情况：

```cuda
__global__ void copyFloat4(const float* __restrict__ in, float* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int vec_n = n / 4;
    const float4* in4 = reinterpret_cast<const float4*>(in);
    float4* out4 = reinterpret_cast<float4*>(out);
    if (idx < vec_n) {
        out4[idx] = in4[idx]; // 编译为单条 LDG.E.128 / STG.E.128
    }
    // 尾部标量处理
    int tail = vec_n * 4 + idx;
    if (tail < n) {
        out[tail] = in[tail];
    }
}
```

---

### 8.2 共享内存分块（Shared Memory Tiling）与 Bank 冲突

全局内存（HBM）延迟高达数百个时钟周期，而片上**共享内存（Shared Memory, SMEM）** 位于 SM 内部，带宽极高且延迟仅约 20–30 个时钟周期。当数据存在**时间/空间复用**（如矩阵乘法、卷积、滑窗算子）时，必须通过 **Tiling（分块）** 将数据块从全局内存一次性加载到 SMEM，并在片上多次复用。

#### 上游源码对比：`tiling.cu`

`upstream/lecture_008/tiling.cu` 对比了朴素 GEMM 与 `TILE_WIDTH = 16` 的共享内存分块 GEMM：

```cuda
// upstream/lecture_008/tiling.cu
__global__ void matrixMulSimple(float* A, float* B, float* C, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < width && row < width) {
        float value = 0;
        for (int k = 0; k < width; ++k) {
            value += A[row * width + k] * B[k * width + col];
        }
        C[row * width + col] = value;
    }
}

#define TILE_WIDTH 16

__global__ void matrixMulTiled(float* A, float* B, float* C, int width) {
    __shared__ float As[TILE_WIDTH][TILE_WIDTH];
    __shared__ float Bs[TILE_WIDTH][TILE_WIDTH];

    int bx = blockIdx.x, by = blockIdx.y;
    int tx = threadIdx.x, ty = threadIdx.y;
    int Row = by * blockDim.y + ty;
    int Col = bx * blockDim.x + tx;

    float value = 0;
    for (int m = 0; m < width / TILE_WIDTH; ++m) {
        As[ty][tx] = A[Row * width + (m * TILE_WIDTH + tx)];
        Bs[ty][tx] = B[(m * TILE_WIDTH + ty) * width + Col];
        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k) {
            value += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (Row < width && Col < width) {
        C[Row * width + Col] = value;
    }
}
```

注意循环内的两次 `__syncthreads()` 缺一不可：
1. 第一次同步确保当前 Tile 的 `As` 与 `Bs` 已全部写入 SMEM，防止后续点积读到未就绪数据（RAW 竞争）；
2. 第二次同步确保所有线程已完成当前 Tile 的乘累加计算，防止跑得快的 Warp 在下一轮迭代中覆盖仍在读取的 `As`/`Bs`（WAR 竞争）。

通过分块，每个输入元素从全局内存读取一次后在 SMEM 中被复用 `TILE_WIDTH` 次，全局内存流量下降为原来的 $1 / \text{TILE\_WIDTH}$。

#### 共享内存 Bank 冲突（Bank Conflicts）与 Padding 技巧

NVIDIA GPU 的共享内存被划分为 **32 个独立的存储体（Banks）**，相邻的 **4 字节（32-bit 字）** 按循环方式映射到连续的 Bank：

$$\text{Bank ID} = \left\lfloor \frac{\text{Byte Address}}{4} \right\rfloor \bmod 32$$

- **无冲突（Conflict-Free）**：同一 Warp 的 32 个线程分别访问 32 个不同的 Bank，硬件可在 **1 个共享内存周期**内并行完成全部读写。
- **广播（Broadcast）**：同一 Warp 的多个线程同时读取**同一个 32-bit 地址**时，硬件自动执行广播，不产生 Bank 冲突。
- **N-way Bank Conflict**：若同一 Warp 中有 $N$ 个线程访问**同一 Bank 内的不同地址**，共享内存访问将被串行化为 $N$ 个事务，有效 SMEM 带宽降至 $1/N$。最典型的病态场景是对 `__shared__ float tile[32][32]` 按列访问（`tile[tx][col]`），相邻线程地址步长为 32 个 `float`，全部落入同一个 Bank，引发 **32-way Bank Conflict**。
- **Padding 消除冲突**：只需将共享内存第二维增加 1 个元素：
  ```cuda
  __shared__ float tile[32][33]; // 每行步长变为 33 floats
  ```
  此时按列访问时，线程 `tx` 访问的 Bank 为 $(tx \times 33 + \text{col}) \bmod 32 = (tx + \text{col}) \bmod 32$，32 个线程恰好分散到 32 个不同 Bank，彻底消除冲突。对于更高维或 Tensor Core MMA 访存，现代核函数还会采用 **XOR Swizzling** 避免额外内存开销。

---

### 8.3 线程粗化（Thread Coarsening）

GPU 编程直觉往往是“一个线程处理一个输出元素”，但在许多场景下，过度细粒度的并行会带来冗余开销：重复的索引计算、多余的边界数据加载、过多的同步屏障以及过高的跨 Block 原子操作竞争。**线程粗化（Thread Coarsening）** 指让单个线程按粗化因子 $C$（Coarsening Factor）串行处理多个输出元素。

#### 上游源码对比：`coarsening.cu`

`upstream/lecture_008/coarsening.cu` 演示了粗化因子为 2 的向量加法对比，并使用 `cudaEvent_t` 进行精确计时：

```cuda
// upstream/lecture_008/coarsening.cu
#define N 1024
#define THREADS_PER_BLOCK 256

// Original vector addition kernel without coarsening
__global__ void VecAdd(float* A, float* B, float* C)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        C[i] = A[i] + B[i];
}

// Vector addition kernel with thread coarsening (coarsening factor = 2)
__global__ void VecAddCoarsened(float* A, float* B, float* C)
{
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i < N)
        C[i] = A[i] + B[i];
    if (i + 1 < N)
        C[i + 1] = A[i + 1] + B[i + 1];
}
```

**重要工程细节（合并访存与粗化步长）**：在 `VecAddCoarsened` 中，相邻线程访问 `i = 2*tid` 与 `i + 1 = 2*tid + 1`，实际第一条加载指令中 Warp 内相邻线程步长为 2（访问 `A[0], A[2], A[4], ...`），若未触发 `float2` 向量化合并，会在单条指令上破坏严格合并性。在生产核函数（如 Lecture 9 的 `reduce_coarsening.cu`）中，通常采用 **Grid-Stride 或 Block-Stride 步长**（`index = base + tile * blockDim.x`），确保每一轮迭代内 Warp 访存严格保持步长 1 合并。

**线程粗化的双重权衡**：
- **收益**：提升指令级并行（ILP）、复用共享加载的数据（例如 GEMM 中一个线程计算 $8 \times 8$ 的输出微块，复用寄存器中的 `A`/`B` 片段）、减少启动的 Block 数量和跨 Block 规约竞争。
- **风险**：过度粗化会增加每线程寄存器消耗（可能导致寄存器溢出到 Local Memory），同时当总 Block 数小于 GPU 的 SM 数量时，会造成 SM 闲置与尾部波次效应（Wave Quantization）。

---

### 8.4 占用率（Occupancy）与 SM 资源约束

**占用率（Occupancy）** 定义为单个 SM 上**活跃 Warp 数量（Active Warps）**与该架构 SM 支持的**最大常驻 Warp 数量（Max Warps per SM）**之比：

$$\text{Occupancy} = \frac{\text{Active Warps per SM}}{\text{Max Warps per SM}}$$

一个 SM 上能够同时常驻多少个 Thread Block，受限于四个硬件资源的最小值：
1. **最大线程/Warp 数限制**（如 NVIDIA H100 SM：2048 线程 / 64 Warps）；
2. **最大常驻 Block 数限制**（H100 SM：32 Blocks；A100 SM：32 Blocks；Ada/Turing：16–24 Blocks）；
3. **寄存器文件（Register File）容量限制**（SM 共有 65,536 个 32-bit 寄存器，按 Warp 粒度分配，且单线程上限为 255 个寄存器）；
4. **共享内存（Shared Memory）容量限制**（H100 SM 最大可配置为 228 KiB，A100 为 164 KiB）。

#### 上游源码：`occupancy.cu`

`upstream/lecture_008/occupancy.cu` 展示了如何通过调整 `blockSize` 以及调用 CUDA Runtime API `cudaOccupancyMaxPotentialBlockSize` 自动查询能最大化理论占用率的启动配置：

```cuda
// upstream/lecture_008/occupancy.cu
int blockSize = 1024;
int numBlocks = (n + blockSize - 1) / blockSize;

// Optimize grid dimensions based on device properties
int minGridSize = 40;
// cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, copyDataCoalesced, 0, 0);

std::cout << "Recommended block size: " << blockSize
          << ", Minimum grid size: " << minGridSize << std::endl;

numBlocks = (n + blockSize - 1) / blockSize;
copyDataCoalesced<<<numBlocks, blockSize>>>(in, out, n);
```

在 `coalesce.cu` 的注释中也可以看到对应实验线索：`int blockSize = 128; // int blockSize = 1024; // change this when talking about occupancy`。当 `blockSize` 过小（例如 32）时，可能先触达“每 SM 最大 Block 数（32）”上限，导致活跃线程数仅 $32 \times 32 = 1024$，占用率封顶 50%；而当 `blockSize = 1024` 且每个 Block 使用超过一半 SMEM 或寄存器时，单个 SM 只能放下 1 个 Block，也会出现悬崖式占用率下降（Occupancy Cliff）。

**关键认知：高占用率 $\neq$ 高性能**。Vasily Volkov 的经典研究 *Better Performance at Lower Occupancy* 指出：只要 SM 上有足够多的在途内存请求与独立指令（通过 ILP 和寄存器分块），在 25%–50% 占用率下即可完全打满 HBM 带宽与算力；反之，强行用 `--maxrregcount` 压低寄存器数量以换取 100% 占用率，往往会引发 **Register Spilling（寄存器溢出到 Local Memory）**，反而导致性能暴跌。

---

### 8.5 控制分支发散（Control Divergence）

GPU 采用 **SIMT（Single Instruction, Multiple Threads）** 执行模型：Warp 调度器向 Warp 内的 32 个线程广播同一条指令，并通过一个 32-bit 的 **执行掩码（Active Execution Mask）** 控制哪些线程实际提交结果。

- 当同一 Warp 内所有 32 个线程走向 `if-else` 的**同一分支**时，无任何性能损失。
- 当同一 Warp 内部分线程走 `if`、另一部分走 `else` 时，发生 **Warp Divergence（分支发散）**：Warp 调度器必须串行执行两条路径（执行 `if` 时屏蔽 `else` 线程，再切换掩码执行 `else` 路径），吞吐率降为 $1/2$（多路分支则降至 $1/k$）。自 Volta 架构引入独立线程调度（ITS, Independent Thread Scheduling）后，硬件为每线程维护独立 PC 与调用栈，但同 Warp 内的指令发射依然是串行化的，必须显式同步或等待重聚（Reconvergence）。

#### 上游源码对比：`divergence.cu`

`upstream/lecture_008/divergence.cu` 构造了最典型的奇偶发散场景（每条 Warp 中偶数线程走 `if`，奇数线程走 `else`），并给出无分支（Branchless）改写方案：

```cuda
// upstream/lecture_008/divergence.cu
__global__ void processArrayWithDivergence(int *data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        if (data[idx] % 2 == 0) {
            data[idx] = data[idx] * 2;
        } else {
            data[idx] = data[idx] + 1;
        }
    }
}

__global__ void processArrayWithoutDivergence(int *data, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int isEven = !(data[idx] % 2);
        data[idx] = isEven * (data[idx] * 2) + (!isEven) * (data[idx] + 1);
    }
}
```

对于短小的 `if-else` 体，现代 `nvcc` / `ptxas` 编译器常会自动将分支转换为 **Warp 级谓词执行（Predication / `SELP` 指令）**，此时两段代码的 SASS 可能接近甚至一致；但当分支体较长、包含内存访问或复杂控制流时，编译器会生成真正的分支指令（`BRA`），此时必须通过**重排数据/线程映射**（让同 Warp 线程处理相同条件，如 Lecture 9 中的顺序寻址归约）来消除发散。

---

### 8.6 访存延迟隐藏与 Little's Law

CPU 依靠大容量片上缓存与乱序执行（OoO）降低单线程访存延迟；GPU 则将硅片面积倾注于算术单元与庞大的寄存器文件，依靠**零开销 Warp 切换（Zero-Overhead Context Switching）**与**大量在途访存请求**来**隐藏延迟（Latency Hiding）**。

根据排队论中的 **Little's Law（利特尔法则）**，为持续打满内存总线带宽，GPU 硬件管线中必须维持的**在途字节数（Bytes in Flight）**为：

$$\text{Bytes}_{\text{in-flight}} = \text{Bandwidth} \times \text{Latency}$$

以 NVIDIA H100 SXM（HBM3 带宽 $3.35\text{ TB/s}$，132 个 SM，时钟约 $1.83\text{ GHz}$，HBM 访问延迟约 $400\text{–}600$ 周期即 $\approx 250\text{–}330\text{ ns}$）为例：
- 全卡需要维持约 $3.35 \times 10^{12} \times 300 \times 10^{-9} \approx 1.0\text{ MB}$ 的在途数据；
- 分摊到 132 个 SM，每个 SM 需要维持约 **7.6 KiB** 的在途访存请求；
- 若每个 Warp 每次仅发出一条 128B（32 线程 × 4B `float`）的合并加载，单个 SM 至少需要 **60 个独立在途请求**——这既可以通过 **TLP（高 Occupancy，保持多个活跃 Warp）** 实现，也可以通过 **ILP（指令级并行，单线程发出 `float4` 或展开多条独立 `LDG` 指令）** 实现。

---

### 8.7 私有化（Privatization）

当大量线程并发对**同一组全局内存地址**执行读-改-写（如 `atomicAdd` 直方图统计）或反复读取重叠区域时，全局内存控制器与 L2 缓存分区会出现严重的**原子操作串行化竞争（Atomic Contention）**。**私有化（Privatization）** 的核心思想是为每个 Block（在 SMEM 中）或每个线程（在寄存器中）维护局部私有副本，待局部聚合完成后，再将结果一次性合并回全局内存。

`upstream/lecture_008/` 提供了三个层次的私有化示例：

#### 1. 直方图原子操作私有化：`upstream/lecture_008/privatization`

```cuda
// upstream/lecture_008/privatization
__global__ void histogram_update_naive(int *data, int *hist, int data_size, int hist_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < data_size) {
        int data_value = data[idx];
        if (data_value < hist_size) {
            atomicAdd(&hist[data_value], 1); // 全局内存高频原子竞争点
        }
    }
}

__global__ void histogram_update_privatized(int *data, int *hist, int data_size, int hist_size) {
    extern __shared__ int private_hist[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int thread_id = threadIdx.x;

    // 1. 初始化 Block 私有的共享内存直方图
    for (int i = thread_id; i < hist_size; i += blockDim.x) {
        private_hist[i] = 0;
    }
    __syncthreads();

    // 2. 在共享内存内执行高速局部原子更新
    if (idx < data_size) {
        int data_value = data[idx];
        if (data_value < hist_size) {
            atomicAdd(&private_hist[data_value], 1);
        }
    }
    __syncthreads();

    // 3. 将局部直方图一次性归约回全局内存
    for (int i = thread_id; i < hist_size; i += blockDim.x) {
        atomicAdd(&hist[i], private_hist[i]);
    }
}
```

私有化将全卡 $N$ 次全局 `atomicAdd` 缩减为 $\text{GridDim} \times \text{hist\_size}$ 次，并把高频冲突转移到低延迟的片上共享内存原子单元中处理。

#### 2. 寄存器私有化：`privatization.cu`

`upstream/lecture_008/privatization.cu` 展示了将全局内存读取显式暂存到线程私有寄存器变量（`float a_private = a[index]; float b_private = b[index];`）的写法。对于简单向量加法，编译器本身就会先加载到寄存器；但在多次复用同一元素或复杂循环中，将高频访问的数组元素缓存到寄存器（Register Caching）可避免编译器因指针别名（Pointer Aliasing）而反复重读全局内存（工程上还应配合 `const float* __restrict__` 提示编译器消除别名假设）。

#### 3. 1D 滑动窗口共享内存私有化：`privatization2.cu`

`upstream/lecture_008/privatization2.cu` 对比了直接全局访存与共享内存缓存的 1D 滑动窗口求和（`windowSize = 5`）：

```cuda
// upstream/lecture_008/privatization2.cu
__global__ void windowSumDirect(const float *input, float *output, int n, int windowSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int halfWindow = windowSize / 2;
    if (idx < n) {
        float sum = 0.0f;
        for (int i = -halfWindow; i <= halfWindow; ++i) {
            int accessIdx = idx + i;
            if (accessIdx >= 0 && accessIdx < n) {
                sum += input[accessIdx];
            }
        }
        output[idx] = sum;
    }
}

__global__ void windowSumPrivatized(const float *input, float *output, int n, int windowSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int halfWindow = windowSize / 2;
    __shared__ float sharedData[1024]; // Assuming blockDim.x <= 1024

    if (idx < n) {
        sharedData[threadIdx.x] = input[idx];
        __syncthreads();

        float sum = 0.0f;
        for (int i = -halfWindow; i <= halfWindow; ++i) {
            int accessIdx = threadIdx.x + i;
            if (accessIdx >= 0 && accessIdx < blockDim.x && (idx + i) < n && (idx + i) >= 0) {
                sum += sharedData[accessIdx];
            }
        }
        output[idx] = sum;
    }
}
```

> **工程纠错提示**：仔细审视 `windowSumPrivatized` 的边界逻辑可发现两个经典陷阱（这也是写 Stencil/卷积核函数时的高频 Bug）：
> 1. **缺少 Halo（光环）元素**：当 `threadIdx.x < halfWindow` 或 `threadIdx.x >= blockDim.x - halfWindow` 时，条件 `accessIdx >= 0 && accessIdx < blockDim.x` 会跳过相邻 Block 的边界元素，导致 Block 交界处输出与 `windowSumDirect` 不一致。正确做法是将 `sharedData` 扩充为 `blockDim.x + 2 * halfWindow` 并加载左右 Halo，或对越出 Block 范围的边界点回退读取 `input[idx + i]`（依赖 L1/L2 Cache）。
> 2. **条件分支内的 `__syncthreads()`**：`__syncthreads()` 放在 `if (idx < n)` 内部，当最后一个 Block 的有效元素数小于 `blockDim.x` 时，部分线程跳过 `__syncthreads()` 会导致未定义行为或死锁。应将 `__syncthreads()` 移至 `if` 之外。

---

## Lecture 9: 并行归约（Reductions）与数值非确定性

归约（Reduction）是将长度为 $N$ 的数组通过满足**结合律（Associativity）**的二元运算符 $\oplus$ 及对应的**单位元（Identity Element）**折叠为单个标量的基本算子（如 `sum`、`prod`、`max`、`min`、`argmax`、Softmax 分母、LayerNorm 均值/方差、Cross-Entropy Loss 等）。

### 9.1 归约的数学抽象：`torch_reductions.py`

`upstream/lecture_009/torch_reductions.py` 展示了归约算子的统一抽象形式：

```python
# upstream/lecture_009/torch_reductions.py
def reduce(data, identity, op):
    result = identity
    for element in data:
        result = op(result, element)
    return result

data = [1, 2, 3, 4, 5]
print(reduce(data, 0, lambda a, b: a + b))   # Summation -> 15
print(reduce(data, 1, lambda a, b: a * b))   # Product   -> 120
print(reduce(data, float('-inf'), max))      # Maximum   -> 5
print(reduce(data, float('inf'), min))       # Minimum   -> 1
```

在 GPU 上并行执行归约，本质是将 $O(N)$ 步串行依赖改写为深度 $O(\log_2 N)$ 的**归约树（Reduction Tree）**。归约是典型的 **Memory-Bound（访存受限）** 算子：每个 `float` 元素仅执行约 1 次浮点加法（算术强度仅 $\approx 0.25\text{ FLOP/Byte}$），因此核函数性能的黄金标尺是**有效 HBM 带宽利用率（Achieved Memory Bandwidth / Peak Bandwidth）**。

---

### 9.2 并行归约树的七步演进

下面沿着 `upstream/lecture_009/` 的全部 CUDA 实现并补全现代 Warp Shuffle 归约，系统梳理归约算子的 7 个演进阶段。

#### 阶段 1：交错寻址朴素归约（`simple_reduce.cu`）

```cuda
// upstream/lecture_009/simple_reduce.cu
__global__ void SimpleSumReductionKernel(float* input, float* output) {
    unsigned int i = 2 * threadIdx.x;
    for (unsigned int stride = 1; stride <= blockDim.x; stride *= 2) {
        if (threadIdx.x % stride == 0) {
            input[i] += input[i + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *output = input[0];
    }
}
// Launch: SimpleSumReductionKernel<<<1, size / 2>>>(d_input, d_output); (size = 2048)
```

**性能缺陷诊断**：
1. **严重分支发散**：第一轮所有线程都工作；第二轮仅偶数线程（`tid % 2 == 0`）工作；第三轮仅 4 的倍数线程工作……活跃线程均匀散布在**全部 32 个 Warp** 中，几乎每条 Warp 长期处于半休眠发散状态，硬件执行资源利用率极低。
2. **取模运算开销**：`threadIdx.x % stride` 引入昂贵的整数除法/取模指令。
3. **全局内存反复原地读写且非合并**：`i = 2 * threadIdx.x` 步长为 2，且每轮迭代均直接读写全局内存。

#### 阶段 2：顺序寻址消除分支发散（`control_divergence_reduce.cu`）

将迭代顺序翻转：从最大步长 `stride = blockDim.x` 递减至 `1`，并让活跃线程集中在索引前缀 `threadIdx.x < stride`：

```cuda
// upstream/lecture_009/control_divergence_reduce.cu
__global__ void FixDivergenceKernel(float* input, float* output) {
    unsigned int i = threadIdx.x; // 活跃线程紧密相邻
    for (unsigned int stride = blockDim.x; stride >= 1; stride /= 2) {
        if (threadIdx.x < stride) {
            input[i] += input[i + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        *output = input[0];
    }
}
```

**优化收益**：
- **消除绝大部分 Warp 分支发散**：以 1024 线程（32 Warps）为例，当 `stride = 512` 时，Warp 0–15 全部激活，Warp 16–31 全部退出（整 Warp 跳过，零发散）；直到最后 5 轮（`stride = 16, 8, 4, 2, 1`）才仅在 Warp 0 内发生发散。
- **合并访存**：活跃线程连续访问 `input[0..stride-1]` 与 `input[stride..2*stride-1]`，全部满足 128B 缓存行合并。

#### 阶段 3：共享内存归约 + 加载时首次相加（`shared_reduce.cu`）

将中间规约步骤搬入片上共享内存，同时在从全局内存加载到 SMEM 时直接执行第一次加法（First-Add-During-Load），避免一半线程在第一轮就闲置且不污染原输入数组 `input`：

```cuda
// upstream/lecture_009/shared_reduce.cu
#define BLOCK_DIM 1024

// This is the code from the book but I couldn't get this to run faster even with occupancy calculator
// L1 throughput is dramatically increased though
__global__ void SharedMemoryReduction(float* input, float* output) {
    __shared__ float input_s[BLOCK_DIM];
    unsigned int t = threadIdx.x;
    input_s[t] = input[t] + input[t + BLOCK_DIM];
    for (unsigned int stride = blockDim.x / 2; stride >= 1; stride /= 2) {
        __syncthreads();
        if (threadIdx.x < stride) {
            input_s[t] += input_s[t + stride];
        }
    }
    if (threadIdx.x == 0) {
        *output = input_s[0];
    }
}
```

> **解读 Mark Saroufim 在源码中的实战注释**：在仅启动 1 个 Block（`size = 2048`，数据量仅 8 KiB）的微基准测试中，整个 `input` 数组完全驻留在现代 GPU 的 **L1 Data Cache（容量 128–256 KiB）** 中，因此 `FixDivergenceKernel` 的全局读写实际上全命中 L1，表现与 SMEM 接近甚至受限于启动开销而看不出加速；但当输入规模扩大到数十 MB、超越 L1/L2 容量且多 Block 并发运行时，使用 SMEM 与 First-Add-During-Load 能避免多次昂贵的全局内存写回与缓存一致性流量，同时显著提升 L1/SMEM 吞吐。

#### 阶段 4：多 Block 分段归约（`segment_reduce.cu`）

单 Block 最多仅支持 1024 个线程，处理任意大数组（如 `size = 100000`）必须将输入切分为多个 Segment，由多个 Block 并行完成段内归约，再跨 Block 聚合：

```cuda
// upstream/lecture_009/segment_reduce.cu
#define BLOCK_DIM 1024

__global__ void SharedMemoryReduction(float* input, float* output, int n) {
    __shared__ float input_s[BLOCK_DIM];
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int t = threadIdx.x;

    // 1. 加载到共享内存，越界位置填充加法单位元 0.0f
    if (idx < n) {
        input_s[t] = input[idx];
    } else {
        input_s[t] = 0.0f;
    }
    __syncthreads();

    // 2. Block 内共享内存树状归约
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride && idx + stride < n) {
            input_s[t] += input_s[t + stride];
        }
        __syncthreads();
    }

    // 3. 跨 Block 原子聚合
    if (t == 0) {
        atomicAdd(output, input_s[0]);
    }
}
```

跨 Block 聚合有两种工程策略：
- **单 Pass + `atomicAdd`**：如上代码，只需一次核函数启动（适合 Block 数不太庞大时），但因各 Block 完成顺序不固定，会引入**浮点求和的非确定性**。
- **两阶段归约（Two-Pass Reduction）**：第一阶段每个 Block 将 `input_s[0]` 写入中间数组 `partial_sums[blockIdx.x]`（无原子操作、确定性顺序）；第二阶段再启动单个 Block（或递归）对 `partial_sums` 归约。

#### 阶段 5：线程粗化归约（`reduce_coarsening.cu`）

在 `segment_reduce.cu` 中，每个线程只读 1 个元素就进入 SMEM 同步。通过引入 `COARSE_FACTOR`，先让每个线程在寄存器 `sum` 中串行累加多个元素（网格步长/块内步长），可大幅减少活跃 Block 数量、降低 `__syncthreads()` 总次数并成倍削减 `atomicAdd` 竞争：

```cuda
// upstream/lecture_009/reduce_coarsening.cu
#define BLOCK_DIM 1024
#define COARSE_FACTOR 2

__global__ void CoarsenedReduction(float* input, float* output, int size) {
    __shared__ float input_s[BLOCK_DIM];

    unsigned int i = blockIdx.x * blockDim.x * COARSE_FACTOR + threadIdx.x;
    unsigned int t = threadIdx.x;
    float sum = 0.0f;

    // 1. 线程级粗化：寄存器内合并访存累加
    for (unsigned int tile = 0; tile < COARSE_FACTOR; ++tile) {
        unsigned int index = i + tile * blockDim.x;
        if (index < size) {
            sum += input[index];
        }
    }

    input_s[t] = sum;
    __syncthreads();

    // 2. Block 级共享内存归约
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) {
            input_s[t] += input_s[t + stride];
        }
        __syncthreads();
    }

    // 3. 跨 Block 归约
    if (t == 0) {
        atomicAdd(output, input_s[0]);
    }
}
```

注意此处 `index = i + tile * blockDim.x` 在每一轮 `tile` 内，相邻线程 `t` 和 `t + 1` 访问的地址相邻，完美保持了 **100% 合并访存**；此外，由于所有超出 `size` 的线程初始 `sum = 0.0f`，后续共享内存归约不再需要 `idx + stride < n` 判断。

#### 阶段 6：最后 1 个 Warp 展开与 `__shfl_down_sync` 寄存器归约

当树状归约进入最后 32 个元素（`stride <= 16`）时，所有活跃线程都位于同一个 Warp（Warp 0）内。
- **传统优化（Unrolling the Last Warp）**：在 Volta 之前，早期 CUDA 教程会展开最后 6 步并去掉 `__syncthreads()`（配合 `volatile __shared__`）；但自 Volta 引入独立线程调度（ITS）后，**无同步的裸共享内存假设已不安全**，必须使用 `__syncwarp()` 或直接使用 Warp Shuffle 指令。
- **现代标准（Warp-Level Shuffle Reduction）**：利用 `__shfl_down_sync(0xffffffff, val, offset)` 直接在 Warp 内线程的**寄存器之间**交换数据，完全绕过共享内存，零 Bank 冲突、零 `__syncthreads()` 开销，且在最后 5 步后仅需将每个 Warp（最多 32 个 Warp）的结果写入极小的 `__shared__ float warpSums[32]`，由 Warp 0 再做一次 Warp Shuffle 即可完成整个 Block 的归约：

```cuda
__device__ __forceinline__ float warpReduceSum(float val) {
    unsigned int mask = 0xffffffff;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(mask, val, offset);
    }
    return val;
}

__global__ void BlockShuffleReduction(const float* __restrict__ input, float* __restrict__ output, int n) {
    // 1. Grid-stride 线程粗化（寄存器累加）
    float sum = 0.0f;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += blockDim.x * gridDim.x) {
        sum += input[idx];
    }

    // 2. 第一级：Warp 内寄存器 Shuffle 归约
    sum = warpReduceSum(sum);

    // 3. 每个 Warp 的 lane 0 将局部和写入共享内存（最多 32 个 float = 128B）
    __shared__ float warpSums[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) {
        warpSums[wid] = sum;
    }
    __syncthreads();

    // 4. 第二级：仅由 Warp 0 对各 Warp 结果再做一次 Shuffle 归约
    int numWarps = (blockDim.x + 31) >> 5;
    sum = (threadIdx.x < numWarps) ? warpSums[lane] : 0.0f;
    if (wid == 0) {
        sum = warpReduceSum(sum);
        if (lane == 0) {
            atomicAdd(output, sum);
        }
    }
}
```

将此模式与 `float4` 向量化加载结合，即可在 A100/H100 上轻松达到 **85%–95% 峰值 HBM 带宽**，这也是 PyTorch/CUB `BlockReduce` 与 FlashAttention 内部归约的标准底层范式。

#### 阶段 7：多流/多卡归约与 `torch.compile` 代码生成

1. **多流与多设备异步流水线（`multistream-reduce.cu`）**：
   `upstream/lecture_009/multistream-reduce.cu` 演示了如何借助 `cudaSetDevice(i)`、`cudaStreamCreate(&streams[i])`、页锁定主机内存（Pinned Memory：`cudaMallocHost`）以及 `cudaMemcpyAsync` 在多个 GPU 上并行调度 H2D 传输、执行 `CoarsenedReduction` 核函数、D2H 传回结果，最后在 Host 端汇总：
   ```cuda
   // upstream/lecture_009/multistream-reduce.cu (核心调度片段)
   for (int i = 0; i < NUM_DEVICES; ++i) {
       cudaSetDevice(i);
       cudaMemcpyAsync(d_input[i], h_input, bytes, cudaMemcpyHostToDevice, streams[i]);
   }
   int numBlocks = (size + BLOCK_DIM * COARSE_FACTOR - 1) / (BLOCK_DIM * COARSE_FACTOR);
   for (int i = 0; i < NUM_DEVICES; ++i) {
       cudaSetDevice(i);
       CoarsenedReduction<<<numBlocks, BLOCK_DIM, 0, streams[i]>>>(d_input[i], d_output[i], size);
   }
   for (int i = 0; i < NUM_DEVICES; ++i) {
       cudaMallocHost(&d_output_host[i], sizeof(float));
       cudaSetDevice(i);
       cudaMemcpyAsync(d_output_host[i], d_output[i], sizeof(float), cudaMemcpyDeviceToHost, streams[i]);
   }
   ```
   > **工程注释**：上游教学代码将完整的 `h_input` 拷贝给了每张卡（最终 `final_sum` 为单卡和的 `NUM_DEVICES` 倍）；实际多卡数据并行归约应按设备切分数据分片 `chunk = size / NUM_DEVICES`，各自异步拷入 `h_input + i * chunk` 并归约，若存在 NVLink 则可直接用 NCCL `AllReduce` 替代 Host 聚合。

2. **查看 PyTorch 编译器生成的归约代码（`reduce_compile.py`）**：
   ```python
   # TORCH_LOGS="output_code" python reduce_compile.py
   import torch

   @torch.compile
   def f(a):
       c = torch.sum(a)
       return c

   f(torch.randn(10).cuda())
   ```
   通过设置环境变量 `TORCH_LOGS="output_code"`，TorchInductor 会打印其为 `torch.sum` 生成的 Triton 归约核函数源码（包含 `tl.sum`、规约维度 `RBLOCK` 分块及自动选择的持久化/分段归约策略），便于工程师直接对照手写 CUDA 与编译器生成的最优配置。

---

### 9.3 浮点非结合性、精度吞噬与 GPU 非确定性

在数学实数域 $\mathbb{R}$ 中，加法满足结合律 $(a + b) + c = a + (b + c)$，因此任意形状的归约树都等价。但在 **IEEE 754 有限精度浮点数** 中，每一次加法都会产生舍入误差，**浮点加法不满足结合律**。

#### 1. 低精度大数吃小数（Swamping）：`accuracy.py`

```python
# upstream/lecture_009/accuracy.py
import torch
large_value = torch.tensor([1000.0], dtype=torch.float32)
small_value = torch.tensor([1e-3], dtype=torch.float32)

result_float32 = large_value + small_value
result_float16 = large_value.to(torch.float16) + small_value.to(torch.float16)

print(result_float32.item(), result_float16.to(torch.float32).item())
# 输出: 1000.0009765625 1000.0
```

在 `float16`（1 位符号、5 位指数、10 位尾数）中，数值 $1000.0$ 落在区间 $[2^9, 2^{10}) = [512, 1024)$ 内，相邻两个可表示浮点数的间距（ULP, Unit in the Last Place）为 $2^{9 - 10} = 0.5$。任何小于 $0.25$ 的增量（如 $10^{-3}$）在加到 $1000.0$ 上时都会被彻底舍入吞噬！这正是为什么在大模型训练中，**FP16/BF16 张量的归约（如 `sum`、`mean`、LayerNorm、Softmax 与梯度累积）内部必须使用 FP32 累加器**。

#### 2. 浮点非结合性与求和顺序敏感性：`nondeterminism.py` / `sensitivity.py`

```python
# upstream/lecture_009/nondeterminism.py (同 sensitivity.py)
numbers = [1e-20] * 10 + [1e20, -1e20]

sum_left_to_right_adjusted = sum(numbers)
sum_right_to_left_adjusted = sum(reversed(numbers))

print(sum_left_to_right_adjusted, sum_right_to_left_adjusted)
# 输出: 0.0 9.999999999999997e-20
```

- **从左到右**：先累加上 10 个 $10^{-20}$ 得到 $10^{-19}$，接着加上 $10^{20}$ 时被完全吞噬为 $10^{20}$，再减去 $10^{20}$ 得到 **`0.0`**。
- **从右到左**：先计算 $-10^{20} + 10^{20} = 0.0$，再累加 10 个 $10^{-20}$，精确保留 **`9.999999999999997e-20`**。

#### 3. GPU 并行归约的非确定性根源与工程对策

为什么同一个 PyTorch GPU 算子连续运行两次可能出现末位比特差异（Non-determinism）？根本原因是 **浮点非结合性 $\times$ 动态线程块调度**：
- 当核函数使用跨 Block 的 `atomicAdd`（如 `segment_reduce.cu` 或 PyTorch 中部分反向传播如 `index_add_`、卷积/归约核函数）时，各个 SM 上 Block 的完成先后顺序受硬件调度、DRAM 刷新与温度功耗波动影响；
- 每次运行的加法结合树顺序不同，舍入误差路径不同，最终产生比特级差异（在强化学习或长周期 LLM 训练中，微小误差经非线性层放大甚至可能导致 loss 曲线分叉）。

**三大工程缓解方案**：

| 方案 | 核心机制 | 误差阶 / 确定性 | 性能代价 |
| :--- | :--- | :--- | :--- |
| **FP32 累加 + 树状/成对归约（Pairwise Summation）** | 低精度输入加载后强转 FP32，在二叉树结构中将量级相近的局部和逐层合并 | 最坏相对误差从串行的 $O(N\epsilon)$ 降至 $O(\epsilon \log_2 N)$；固定树拓扑可确定 | 几乎零额外代价（GPU 归约天然是树状） |
| **Kahan 补偿求和（Kahan Summation）** | 维护一个低位舍入误差补偿变量 `c`，将每次丢失的低位尾数带入下一次加法 | 误差界降至 $O(\epsilon + N\epsilon^2)$，几乎与序列长度 $N$ 无关 | 每次累加需 4 次浮点运算而非 1 次（对内存受限算子可被访存延迟掩盖） |
| **PyTorch 确定性模式** | `torch.use_deterministic_algorithms(True)` + 环境变量 `CUBLAS_WORKSPACE_CONFIG=:4096:8` | 强制采用固定归约顺序（如两阶段归约，禁用乱序 `atomicAdd`），保证逐比特可复现 | 部分算子（如 `scatter_add`、大维度归约）性能下降 10%–50% |

**Kahan 补偿求和核心逻辑（可嵌入线程粗化循环的寄存器累加阶段）**：

```cuda
float sum = 0.0f;
float c = 0.0f; // 误差补偿寄存器
for (int idx = tid; idx < n; idx += stride) {
    float y = input[idx] - c; // 将上一轮丢失的低位误差补回
    float t = sum + y;        // 高位累加（低位会被舍入丢失）
    c = (t - sum) - y;        // 精确还原刚才丢失的舍入误差（取负号）
    sum = t;
}
```
*(注意：使用 Kahan 求和时切勿开启 `--use_fast_math` 或允许编译器对 `(t - sum) - y` 进行代数化简，否则编译器会将其优化为 `0`！在 CUDA 中应使用 `__fadd_rn` / `__fsub_rn` 内建指令防止重排。)*

---

## 本模块核心要点总结

1. **Checklist 驱动调优**：面对一个 CUDA 核函数，按优先级检查 **合并访存（32B Sector）→ 共享内存分块与 Bank 冲突 → 线程粗化与寄存器复用 → 分支发散 → 占用率与 Little's Law 延迟隐藏 → 原子操作私有化**。
2. **归约演进规律**：从 `SimpleSumReductionKernel` 到 `BlockShuffleReduction`，每一步都精准命中清单中的一项硬件瓶颈——顺序寻址消发散、共享内存与 First-Add 减流量、粗化降同步与竞争、Warp Shuffle 彻底绕开 SMEM。
3. **数值正确性是并行化的底线**：GPU 归约永远要警惕 FP16/BF16 累加吞噬与 `atomicAdd` 引发的非确定性，优先使用 FP32 树状累加或两阶段确定性归约。
