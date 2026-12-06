本讲由 Mark Saroufim 主讲，主题为 **CUDA Performance Checklist（CUDA 性能优化清单）**，对应上游仓库目录 `gpu-mode/lectures/lecture_008`。本讲将经典教材 *Programming Massively Parallel Processors (PMPP)* 中的底层硬件优化原则提炼为一份可直接用于日常内核排障的 **6 项核心检查清单**，并针对每一项检查点提供了极简、可独立编译且可直接交由 NVIDIA Nsight Compute（`ncu`）剖析的对照基准代码（`.cu`），使开发者能够通过真实的硬件性能计数器直观观测“优化前 / 优化后”的行为差异。

全讲涵盖的 6 大 CUDA 性能优化支柱依次为：
1. **全局内存合并访问（Memory Coalescing）**——`coalesce.cu`
2. **共享内存分块（Shared Memory Tiling）**——`tiling.cu`
3. **线程粗化（Thread Coarsening）**——`coarsening.cu`
4. **SM 占用率与启动配置（Occupancy）**——`occupancy.cu`
5. **控制流分歧与 Warp 分裂（Control / Warp Divergence）**——`divergence.cu`
6. **私有化（Privatization）**——`privatization.cu`、`privatization2.cu` 与 `privatization`（直方图原子归约）

---

## 1. 实验工作流与 `ncu` 性能剖析命令（`README.md`）

上游目录 `lecture_008/README.md` 给出了本讲所有微基准（microbenchmarks）的统一编译与 Nsight Compute 性能采集流程：

~~~markdown
# CUDA Performance Gotchas

```
nvcc -o benchmark file.cu
ncu benchmark
```
~~~

在实际终端复现时，推荐遵循以下标准剖析命令（均基于 `nvcc` 与 `ncu`）：

```bash
# 1. 编译单个基准文件（可显式指定目标计算能力，如 H100 为 sm_90，A100 为 sm_80）
nvcc -O3 -arch=sm_80 -o benchmark coalesce.cu

# 2. 使用 Nsight Compute 运行基础速度表（Speed of Light, SOL）与内存/计算指标采集
ncu ./benchmark

# 3. 采集完整指标集并保存为 .ncu-rep 报告文件，供 Nsight Compute GUI 深入查看
ncu --set full -o profile_coalesce ./benchmark

# 4. 针对特定内核按名称过滤剖析
ncu --kernel-name regex:"copyData.*" ./benchmark
```

> **剖析实践说明**：
> - `coalesce.cu` 与 `occupancy.cu` 使用了 `cudaMallocManaged`（统一内存 Unified Memory）。在首次执行内核时，如果数据仍驻留在主机内存（Host DRAM），GPU 端会触发按需页迁移（Page Fault / HtoD Migration），从而显著干扰单次运行的内存吞吐测算。工程测量中建议通过 `cudaMemPrefetchAsync` 预取到设备端，或在剖析前执行一次预热（Warmup）内核（如 `coarsening.cu` 第 56–61 行所示）。
> - 运行 `ncu` 时若遇到权限报错 `ERR_NVGPUCTRPERM`，需在具备 `CAP_SYS_ADMIN` 权限的环境中运行，或按 NVIDIA 文档开启非特权 GPU 性能计数器访问。

---

## 2. 清单项 1：全局内存合并访问（Memory Coalescing）

### 2.1 核心原理

在 NVIDIA GPU 上，线程以 32 个线程为一组的 **Warp（线程束）** 作为最小调度与访存发射单元。当一个 Warp 内的 32 个线程同时执行一条全局内存加载指令（如 `LDG.E` 加载 `float`）时，LSU（Load/Store Unit）硬件会将这 32 个线程发出的内存地址合并（Coalesce）为尽可能少的 32 字节内存扇区（Sector）事务（对应 128 字节缓存行中的 4 个 32B Sector）：

- **合并访问（Coalesced）**：线程 `threadIdx.x` 访问连续地址 `in[index]`。32 个 `float`（共 $32 \times 4 = 128\text{ B}$）若首地址对齐到 128B（或 32B），仅需触发 **4 个 32B Sector 事务**，有效带宽利用率可达 100%。
- **非合并访问（Non-Coalesced）**：在 `copyDataNonCoalesced` 中，线程访问步长为 2 的地址 `in[(index * 2) % n]`。32 个线程跨度达到 $64 \times 4 = 256\text{ B}$，至少需要触发 **8 个 32B Sector 事务**；由于每个 32B 扇区中仅有一半（4 个 `float`）被该 Warp 实际使用，另一半字节白白占用 HBM/L2 带宽，导致全局加载吞吐效率直接减半。

### 2.2 完整官方源码：`coalesce.cu`

以下是 `upstream/lecture_008/coalesce.cu` 的完整源码（共 51 行），构造了 $N = 2^{24}$（16,777,216 个 `float`，约 64 MiB）的数据拷贝基准，直接对比步长为 2 的非合并读取与连续合并读取：

```cpp
#include <iostream>
#include <cuda_runtime.h>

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

void initializeArray(float *arr, int n) {
    for(int i = 0; i < n; ++i) {
        arr[i] = static_cast<float>(i);
    }
}

int main() {
    const int n = 1 << 24; // Increase n to have a larger workload
    float *in, *out;

    cudaMallocManaged(&in, n * sizeof(float));
    cudaMallocManaged(&out, n * sizeof(float));

    initializeArray(in, n);

    int blockSize = 128; // Define block size
    // int blockSize = 1024; // change this when talking about occupancy
    int numBlocks = (n + blockSize - 1) / blockSize; // Ensure there are enough blocks to cover all elements

    // Launch non-coalesced kernel
    copyDataNonCoalesced<<<numBlocks, blockSize>>>(in, out, n);
    cudaDeviceSynchronize();

    initializeArray(out, n); // Reset output array

    // Launch coalesced kernel
    copyDataCoalesced<<<numBlocks, blockSize>>>(in, out, n);
    cudaDeviceSynchronize();

    cudaFree(in);
    cudaFree(out);

    return 0;
}
```

### 2.3 代码要点解析

1. **写入合并 vs 读取非合并**：在 `copyDataNonCoalesced` 中，写入 `out[index]` 保持合并，而读取 `in[(index * 2) % n]` 存在步长为 2 的间隔（并且在 $index \ge n/2$ 时发生回绕），因此在 `ncu` 报告的 **Memory Workload Analysis** 面板中，会看到全局加载的每请求平均扇区数（Sectors per Request）从 `4` 翻倍至 `8`（L1/TEX 全局加载有效字节利用率降至 50%）。
2. **第 34 行注释的衔接作用**：源码中特意保留了 `// int blockSize = 1024; // change this when talking about occupancy`，这是 Mark 在课堂上现场修改 `blockSize`、演示 **Memory Coalescing** 与 **Occupancy** 联动时的演示切入点。

---

## 3. 清单项 2：共享内存分块（Shared Memory Tiling）

### 3.1 核心原理

对于矩阵乘法 $C = A \times B$（维度均为 $\text{width} \times \text{width}$）：
- 在朴素实现 `matrixMulSimple` 中，每个线程负责计算输出矩阵中的一个元素 $C[\text{row}, \text{col}]$，需要沿 $k \in [0, \text{width})$ 循环读取 `A` 的一整行和 `B` 的一整列。整个矩阵乘法总共需要执行 $2 \cdot \text{width}^3$ 次全局内存读取，数据在片上毫无复用，算术强度（Arithmetic Intensity）被锁死在 $0.25\text{ FLOP/Byte}$（FP32），完全受限于 HBM 带宽。
- 在分块实现 `matrixMulTiled` 中，每个线程块（尺寸 `TILE_WIDTH × TILE_WIDTH = 16 × 16`）协作将当前迭代步所需的 $A$ 子块和 $B$ 子块从全局内存加载到片上 **Shared Memory（`As`、`Bs`）** 中。随后块内所有线程从低延迟、高带宽的共享内存中反复读取这些元素，完成局部乘积累加。
- 每个加载进共享内存的元素被块内 `TILE_WIDTH` 个线程共同复用，从而将全局内存访问总量精确降低为原来的 $\frac{1}{\text{TILE\_WIDTH}}$（本例中减少 **16 倍**）。

### 3.2 完整官方源码：`tiling.cu`

以下是 `upstream/lecture_008/tiling.cu` 的完整源码（共 39 行），包含朴素矩阵乘与共享内存分块矩阵乘两个设备内核：

```cpp
__global__ void matrixMulSimple(float* A, float* B, float* C, int width) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if(col < width && row < width) {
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
    for (int m = 0; m < width/TILE_WIDTH; ++m) {
        As[ty][tx] = A[Row*width + (m*TILE_WIDTH + tx)];
        Bs[ty][tx] = B[(m*TILE_WIDTH + ty)*width + Col];
        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k) {
            value += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if(Row < width && Col < width) {
        C[Row*width + Col] = value;
    }
}
```

### 3.3 代码要点解析

1. **两次 `__syncthreads()` 的必要性**：
   - 第 28 行的第一次屏障（Read-After-Write 同步）：保证块内所有线程都将本轮分块的数据写入 `As` 和 `Bs` 后，才进入内层 `for (int k = 0; k < TILE_WIDTH; ++k)` 计算循环，防止读取到未初始化的共享内存。
   - 第 33 行的第二次屏障（Write-After-Read 同步）：保证块内所有线程都已完成本轮共享内存数据的消费，防止跑得快的 Warp 提前进入下一轮 `m+1` 并覆写 `As`/`Bs`。
2. **加载时的合并性**：`As[ty][tx] = A[Row*width + (m*TILE_WIDTH + tx)]` 与 `Bs[ty][tx] = B[(m*TILE_WIDTH + ty)*width + Col]` 中，随 `tx` 变化的最内层步长均为 1，确保加载两个子块时全局内存访问完全合并。
3. **教学简化的边界条件**：该片段假设 `width` 为 `TILE_WIDTH` 的整数倍（未向上取整 `(width + TILE_WIDTH - 1) / TILE_WIDTH`，也未在加载 `As`/`Bs` 时做越界补零判断）；在生产级 GEMM 中需要添加越界置 `0.0f` 的保护逻辑。

---

## 4. 清单项 3：线程粗化（Thread Coarsening）

### 4.1 核心原理

**线程粗化（Thread Coarsening）** 指的是减少启动的线程（或线程块）总数，让**每个线程承担多个输出元素的计算工作**（粗化因子 Coarsening Factor $c \ge 2$）。

为什么减少并行线程数反而可能提升性能？核心原因在于并行化本身带有固定开销：
- 线程块调度、索引计算（Prologue）与同步屏障（`__syncthreads()`）的固定开销；
- 在分块矩阵乘、卷积、直方图等算子中，不同线程块之间存在重复加载的 Halo 区域或共享输入 Tile；通过粗化让单个线程/线程块沿一个维度连续处理多个输出，可以将同一份已加载到 Shared Memory 或寄存器中的数据复用 $c$ 次，显著降低冗余访存与同步频率。

当然，线程粗化也伴随显著权衡：如果粗化过度，会导致活跃线程块数量不足以填满 GPU 上的所有 SM（硬件资源闲置），或者单线程寄存器占用激增进而拉低 Occupancy 甚至触发寄存器溢出（Register Spilling）。

### 4.2 完整官方源码：`coarsening.cu`

以下是 `upstream/lecture_008/coarsening.cu` 的完整源码（共 100 行），以向量加法（粗化因子为 2）演示了单线程处理单元素与单线程处理双元素的启动配置、预热与 `cudaEvent_t` 精确计时框架：

```cpp
#include <stdio.h>

#define N 1024
#define THREADS_PER_BLOCK 256 // This is just an example block size

// Original vector addition kernel without coarsening
__global__ void VecAdd(float* A, float* B, float* C)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N)
        C[i] = A[i] + B[i];
}

// Vector addition kernel with thread coarsening
// Assuming a coarsening factor of 2
__global__ void VecAddCoarsened(float* A, float* B, float* C)
{
    int i = (blockIdx.x * blockDim.x + threadIdx.x) * 2; // Coarsening factor applied here
    if (i < N)
        C[i] = A[i] + B[i];
    if (i + 1 < N) // Handle the additional element due to coarsening
        C[i + 1] = A[i + 1] + B[i + 1];
}

void random_init(float* data, int size) {
    for (int i = 0; i < size; ++i)
        data[i] = rand() / (float)RAND_MAX;
}

int main()
{
    float *a, *b, *c;
    float *d_a, *d_b, *d_c; // device copies of a, b, c
    int size = N * sizeof(float);

    // Allocate space for device copies of a, b, c
    cudaMalloc((void **)&d_a, size);
    cudaMalloc((void **)&d_b, size);
    cudaMalloc((void **)&d_c, size);

    // Allocate space for host copies of a, b, c and setup input values
    a = (float *)malloc(size); random_init(a, N);
    b = (float *)malloc(size); random_init(b, N);
    c = (float *)malloc(size);

    cudaEvent_t start, stop, startCoarsened, stopCoarsened;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventCreate(&startCoarsened);
    cudaEventCreate(&stopCoarsened);

    // Copy inputs to device
    cudaMemcpy(d_a, a, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, size, cudaMemcpyHostToDevice);

    // warmup
    VecAdd<<<(N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK>>>(d_a, d_b, d_c);
    cudaDeviceSynchronize();

    VecAddCoarsened<<<(N + 2*THREADS_PER_BLOCK - 1) / (2*THREADS_PER_BLOCK), THREADS_PER_BLOCK>>>(d_a, d_b, d_c);
    cudaDeviceSynchronize();

    // Start timer for VecAdd kernel
    cudaEventRecord(start);
    VecAdd<<<(N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK, THREADS_PER_BLOCK>>>(d_a, d_b, d_c);
    cudaEventRecord(stop);

    // Wait for VecAdd kernel to finish
    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("VecAdd execution time: %f ms\n", milliseconds);

    // Start timer for VecAddCoarsened kernel
    cudaEventRecord(startCoarsened);
    VecAddCoarsened<<<(N + 2*THREADS_PER_BLOCK - 1) / (2*THREADS_PER_BLOCK), THREADS_PER_BLOCK>>>(d_a, d_b, d_c);
    cudaEventRecord(stopCoarsened);

    // Wait for VecAddCoarsened kernel to finish
    cudaEventSynchronize(stopCoarsened);

    float millisecondsCoarsened = 0;
    cudaEventElapsedTime(&millisecondsCoarsened, startCoarsened, stopCoarsened);
    printf("VecAddCoarsened execution time: %f ms\n", millisecondsCoarsened);

    // Copy result back to host
    cudaMemcpy(c, d_c, size, cudaMemcpyDeviceToHost);

    // Clean up
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(a); free(b); free(c);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaEventDestroy(startCoarsened);
    cudaEventDestroy(stopCoarsened);

    return 0;
}
```

### 4.3 代码要点解析与工程细节提醒

1. **网格尺寸减半**：未粗化版本启动 $\lceil N / 256 \rceil = 4$ 个 Block；粗化因子为 2 后，每个 Block 处理 $2 \times 256 = 512$ 个元素，仅启动 $\lceil N / 512 \rceil = 2$ 个 Block。
2. **规范的 GPU 计时模板**：本文件展示了标准的 `cudaEvent_t` 计时规范——先执行 Warmup 并 `cudaDeviceSynchronize()`，再用 `cudaEventRecord(start)` / `cudaEventRecord(stop)` / `cudaEventSynchronize(stop)` / `cudaEventElapsedTime()` 测算纯 GPU 端执行时间。
3. **实战中的两个重要陷阱**：
   - 在 `VecAddCoarsened` 中，`i = tid * 2` 使同一条加载指令 `A[i]` 在 Warp 内产生步长为 2 的访存（破坏合并性），除非编译器自动向量化为 `LDG.E.64`（`float2`），否则实测应改用 **Warp-Strided / Grid-Strided 粗化**（如先处理 `tid`，再处理 `tid + blockDim.x` 或 `tid + gridDim.x * blockDim.x`），或显式使用 `float2`/`float4` 向量化访存。
   - 本示例 `#define N 1024` 规模很小（仅 4 KiB），主要用于演示语法；实际做性能对比时应将 `N` 放大至 $2^{24}$ 以上，并在存在跨元素数据复用（如 Tiled GEMM、1D Stencil、Histogram）的内核上才能观察到线程粗化的真实收益。

---

## 5. 清单项 4：SM 占用率与启动配置（Occupancy）

### 5.1 核心原理

**占用率（Occupancy）** 定义为单个 SM 上当前驻留的**活跃 Warp 数量**与该 SM 硬件支持的**最大 Warp 数量**之比：

$$\text{Occupancy} = \frac{\text{Active Warps per SM}}{\text{Max Warps per SM}}$$

GPU 通过在多个活跃 Warp 之间执行零开销硬件上下文切换来隐藏内存访问延迟（HBM 访问延迟约数百时钟周期）和指令流水线延迟。决定每个 SM 能够同时驻留多少个线程块（进而决定活跃 Warp 数）的硬件约束共有 4 项：
1. **单 SM 最大线程数 / Warp 数上限**（如 A100/H100 为 2048 线程 = 64 Warps）；
2. **单 SM 最大常驻 Block 数上限**（如 A100 为 32 Blocks，H100 为 32 Blocks，Turing 为 16 Blocks）；
3. **单 SM 寄存器文件总量**（65,536 个 32 位寄存器）；
4. **单 SM 共享内存容量**（按架构从 48 KiB 到 228 KiB 不等）。

CUDA Runtime 提供了 **`cudaOccupancyMaxPotentialBlockSize`** API，能够在运行时根据目标内核编译后的寄存器需求、静态/动态共享内存大小和当前设备属性，自动反推出能够最大化理论占用率的推荐 `blockSize` 与 `minGridSize`。

### 5.2 完整官方源码：`occupancy.cu`

以下是 `upstream/lecture_008/occupancy.cu` 的完整源码（共 47 行），演示了调整 `blockSize = 1024` 以及调用 CUDA 占用率启发式 API `cudaOccupancyMaxPotentialBlockSize` 的方式：

```cpp
#include <iostream>
#include <cuda_runtime.h>

__global__ void copyDataCoalesced(float *in, float *out, int n) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < n) {
        out[index] = in[index];
    }
}

void initializeArray(float *arr, int n) {
    for(int i = 0; i < n; ++i) {
        arr[i] = static_cast<float>(i);
    }
}

int main() {
    const int n = 1 << 24; // Adjust the data size for workload
    float *in, *out;

    cudaMallocManaged(&in, n * sizeof(float));
    cudaMallocManaged(&out, n * sizeof(float));

    initializeArray(in, n);

    int blockSize = 1024; // Optimal block size for many devices
    int numBlocks = (n + blockSize - 1) / blockSize; // Calculate the number of blocks

    // Optimize grid dimensions based on device properties
    int minGridSize = 40;
    // cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, copyDataCoalesced, 0, 0);

    // Print suggested block size and minimum grid size
    std::cout << "Recommended block size: " << blockSize
              << ", Minimum grid size: " << minGridSize << std::endl;

    numBlocks = (n + blockSize - 1) / blockSize;

    // Launch coalesced kernel
    copyDataCoalesced<<<numBlocks, blockSize>>>(in, out, n);
    cudaDeviceSynchronize();

    cudaFree(in);
    cudaFree(out);

    return 0;
}
```

### 5.3 代码要点解析

1. **取消注释第 31 行即可启用自动推算**：`cudaOccupancyMaxPotentialBlockSize(&minGridSize, &blockSize, copyDataCoalesced, 0, 0)` 的后两个参数分别为每 Block 动态共享内存字节数（`dynamicSMemSize`）和可选的块大小上限（`blockSizeLimit`，传 `0` 表示不限制）。
2. **`blockSize = 1024` 并非放之四海而皆准**：虽然对 `copyDataCoalesced` 这样寄存器极少（< 16 寄存器/线程）、无共享内存的访存密集型内核而言，1024 线程/Block 可以让 2 个 Block 填满 2048 线程/SM；但若内核每线程消耗 64 个寄存器，1024 线程就需要 $1024 \times 64 = 65{,}536$ 寄存器（刚好占满整个 SM），此时每 SM 只能驻留 1 个 Block（占用率降至 50%），若再多 1 个寄存器甚至会直接启动失败或被迫触发寄存器溢出。因此实际调优往往优先考察 `128`、`256`、`512` 等颗粒度更细的 Block 尺寸。

---

## 6. 清单项 5：控制流分歧与 Warp 分裂（Control / Warp Divergence）

### 6.1 核心原理

GPU 采用 **SIMT（Single Instruction, Multiple Threads）** 执行模型：同一个 Warp 内的 32 个线程在同一个时钟周期共享指令发射与译码前端。当 Warp 内部不同线程在条件分支（`if / else`）上走向不同路径时，就会发生 **Warp Divergence（控制流分歧）**：
- 硬件必须通过 **Active Mask（活动掩码）** 将分歧的两条路径**串行执行**：首先仅激活满足 `if` 条件的线程执行 `then` 分支（其余线程被掩码屏蔽、处于空转状态），随后翻转掩码激活满足 `else` 条件的线程执行 `else` 分支，最终在汇聚点重新合并执行。
- 极端情况下（例如每个 Warp 内既有偶数索引又有奇数索引），分支体内的吞吐效率可能下降高达 50%（多分支 `switch` 甚至更低）。

消除分歧的常见手段包括：
1. **将分支重组到 Warp 边界之上**（让同一个 Warp 内的 32 个线程走向同一路径）；
2. **无分支算术化 / 谓词化（Branchless Arithmetic / Predication）**：用位运算、布尔乘加（`cond * valA + (!cond) * valB`）或三元选择替代分支跳转。

### 6.2 完整官方源码：`divergence.cu`

以下是 `upstream/lecture_008/divergence.cu` 的完整源码（共 66 行），通过 `data[i] = i` 构造相邻线程奇偶交替的输入数组，对比显式 `if/else` 分支版本与无分支算术版本：

```cpp
#include <stdio.h>
#include <cuda_runtime.h>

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

void benchmarkKernel(void (*kernel)(int *, int), int *data, int N, const char *kernelName) {
    int *devData;
    cudaMalloc(&devData, N * sizeof(int));
    cudaMemcpy(devData, data, N * sizeof(int), cudaMemcpyHostToDevice);

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    cudaEventRecord(start);
    kernel<<<blocksPerGrid, threadsPerBlock>>>(devData, N);
    cudaEventRecord(stop);

    cudaEventSynchronize(stop);

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);

    printf("%s took %f milliseconds\n", kernelName, milliseconds);

    cudaMemcpy(data, devData, N * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(devData);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}

int main() {
    const int N = 1 << 20; // Example size
    int *data = (int *)malloc(N * sizeof(int));

    // Initialize data
    for(int i = 0; i < N; i++) {
        data[i] = i;
    }

    benchmarkKernel(processArrayWithDivergence, data, N, "processArrayWithDivergence");
    benchmarkKernel(processArrayWithoutDivergence, data, N, "processArrayWithoutDivergence");

    free(data);
    return 0;
}
```

### 6.3 代码要点解析

1. **函数指针驱动的基准测试封装**：`benchmarkKernel` 接收内核函数指针 `void (*kernel)(int *, int)`，分别对两个版本分配显存、计时并拷贝回结果。需注意在 `main()` 中，第一次调用 `benchmarkKernel` 会把修改后的 `data` 拷回主机数组，因此第二次内核实际处理的是第一次修改后的数据（不影响奇偶性/内存大小，但严格基准对比中建议每次重置输入数组并在首次调用前增加 Warmup，避免首次 CUDA 上下文初始化耗时计入第一个内核）。
2. **编译器自动谓词化（Predication）现象**：在 `-O3` 编译下，由于 `if/else` 体内只有 1 条极短的算术指令，现代 `ptxas` 往往会自动将其编译为谓词指令（`@P0` / `SEL`）而不生成真实跳转指令 `BRA`。只有在分支体内包含较长指令序列、循环或访存操作时，才会发生显著的 SIMT 控制流串行化惩罚。

---

## 7. 清单项 6：私有化（Privatization）

上游目录 `lecture_008` 为 **私有化（Privatization）** 提供了 3 个循序渐进的源码文件：
1. `privatization.cu`：线程私有寄存器变量（概念演示）；
2. `privatization2.cu`：将一维滑动窗口数据私有化/暂存至片上共享内存（空间局部性复用）；
3. `privatization`（无扩展名 CUDA 源码文件）：**经典并行直方图私有化（Histogram Privatization）**——将高竞争的全局内存 `atomicAdd` 收敛至各 Block 独立的 Shared Memory 私有直方图副本，最后做一次块级汇总提交，这是 PMPP 第 9 章最核心的私有化实战范式。

### 7.1 寄存器私有化概念演示：`privatization.cu`

以下是 `upstream/lecture_008/privatization.cu` 的完整源码（共 76 行）：

```cpp
#include <stdio.h>
#include <cuda_runtime.h>

// CUDA kernel for vector addition without privatization
__global__ void vectorAdd(const float *a, const float *b, float *result, int n) {
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < n) {
        result[index] = a[index] + b[index];
    }
}

// CUDA kernel for vector addition with privatization
__global__ void vectorAddPrivatized(const float *a, const float *b, float *result, int n) {
    int index = threadIdx.x + blockIdx.x * blockDim.x;
    if (index < n) {
        float a_private = a[index]; // Load into private memory
        float b_private = b[index]; // Load into private memory
        result[index] = a_private + b_private;
    }
}

// Function to initialize the vectors with dummy data
void initData(float *data, int size) {
    for (int i = 0; i < size; ++i) {
        data[i] = i;
    }
}

int main() {
    int n = 1<<20; // Size of the vectors
    float *a, *b, *result, *d_a, *d_b, *d_result;

    // Allocate memory on the host
    a = (float*)malloc(n * sizeof(float));
    b = (float*)malloc(n * sizeof(float));
    result = (float*)malloc(n * sizeof(float));

    // Initialize vectors
    initData(a, n);
    initData(b, n);

    // Allocate memory on the device
    cudaMalloc(&d_a, n * sizeof(float));
    cudaMalloc(&d_b, n * sizeof(float));
    cudaMalloc(&d_result, n * sizeof(float));

    // Copy vectors from host to device
    cudaMemcpy(d_a, a, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b, n * sizeof(float), cudaMemcpyHostToDevice);

    // Define number of blocks and threads
    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

    // Launch the vector addition kernel without privatization
    vectorAdd<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_result, n);

    // Copy result back to host
    cudaMemcpy(result, d_result, n * sizeof(float), cudaMemcpyDeviceToHost);

    // Launch the vector addition kernel with privatization
    vectorAddPrivatized<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_result, n);

    // Copy result back to host
    cudaMemcpy(result, d_result, n * sizeof(float), cudaMemcpyDeviceToHost);

    // Cleanup
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_result);
    free(a);
    free(b);
    free(result);

    return 0;
}
```

> **说明**：在 `vectorAddPrivatized` 中，`a_private` 与 `b_private` 仅各被使用一次，编译器对 `vectorAdd` 本身就会生成完全等价的 `LDG -> FADD -> STG` 寄存器加载指令。只有当同一个全局/共享内存元素在循环中被反复读写（如累加器 `sum` 保存在寄存器中，循环结束后再写回全局内存）时，寄存器私有化才会产生实质性的访存削减效果。

### 7.2 共享内存窗口缓存演示：`privatization2.cu`

以下是 `upstream/lecture_008/privatization2.cu` 的完整源码（共 86 行），对比直接从全局内存读取 1D 滑动窗口（`windowSize = 5`）与先协作加载到 `__shared__ float sharedData[1024]` 后再求和的实现：

```cpp
#include <stdio.h>
#include <cuda_runtime.h>

// Kernel without privatization: Direct global memory access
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

// Kernel with privatization: Preload window elements into registers
__global__ void windowSumPrivatized(const float *input, float *output, int n, int windowSize) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int halfWindow = windowSize / 2;
    __shared__ float sharedData[1024]; // Assuming blockDim.x <= 1024

    // Load input into shared memory (for demonstration, assuming window fits into shared memory)
    if (idx < n) {
        sharedData[threadIdx.x] = input[idx];
        __syncthreads(); // Ensure all loads are complete

        float sum = 0.0f;
        for (int i = -halfWindow; i <= halfWindow; ++i) {
            int accessIdx = threadIdx.x + i;
            // Check bounds within shared memory
            if (accessIdx >= 0 && accessIdx < blockDim.x && (idx + i) < n && (idx + i) >= 0) {
                sum += sharedData[accessIdx];
            }
        }
        output[idx] = sum;
    }
}

void initializeArray(float *arr, int n) {
    for (int i = 0; i < n; i++) {
        arr[i] = 1.0f; // Simple initialization for demonstration
    }
}

int main() {
    int n = 1<<20; // Example array size
    int windowSize = 5; // Example window size
    float *input, *output;
    float *d_input, *d_output;

    input = (float*)malloc(n * sizeof(float));
    output = (float*)malloc(n * sizeof(float));

    // Initialize input array
    initializeArray(input, n);

    // Allocate device memory
    cudaMalloc(&d_input, n * sizeof(float));
    cudaMalloc(&d_output, n * sizeof(float));

    // Copy data to device
    cudaMemcpy(d_input, input, n * sizeof(float), cudaMemcpyHostToDevice);

    // Setup execution parameters
    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;

    // Execute kernels
    windowSumDirect<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_output, n, windowSize);
    cudaMemcpy(output, d_output, n * sizeof(float), cudaMemcpyDeviceToHost); // Copy result back for verification

    windowSumPrivatized<<<blocksPerGrid, threadsPerBlock>>>(d_input, d_output, n, windowSize);
    cudaMemcpy(output, d_output, n * sizeof(float), cudaMemcpyDeviceToHost); // Copy result back for verification

    // Cleanup
    cudaFree(d_input);
    cudaFree(d_output);
    free(input);
    free(output);

    return 0;
}
```

> **代码工程审校提示**：
> 1. **Halo（光环边界）缺失**：在 `windowSumPrivatized` 中，`sharedData` 仅加载了当前 Block 自身的 `blockDim.x` 个元素，第 35 行的边界判断 `accessIdx >= 0 && accessIdx < blockDim.x` 截断了块边界处（`threadIdx.x < halfWindow` 或 `threadIdx.x >= blockDim.x - halfWindow`）原本应跨块读取的邻近元素，导致块边界结果与 `windowSumDirect` 不一致。生产级 1D Stencil 需为 `sharedData` 额外分配 `2 * halfWindow` 个 Halo 槽位并加载两侧边界元素。
> 2. **`__syncthreads()` 不应置于条件分支 `if (idx < n)` 内部**：若 `n` 不是 `blockDim.x` 的整数倍，最后一个 Block 中越界线程会跳过第 29 行的 `__syncthreads()`，导致未越界线程永久死锁（Deadlock）。正确写法是将 `__syncthreads()` 移至 `if (idx < n)` 之外。

### 7.3 经典直方图原子归约私有化：`privatization`

以下是 `upstream/lecture_008/privatization`（无扩展名文件，共 37 行）的完整源码，它展示了并行计算中最经典的 **Privatization（输出副本私有化）** 模式：

```cpp
__global__ void histogram_update_naive(int *data, int *hist, int data_size, int hist_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < data_size) {
        int data_value = data[idx];
        if (data_value < hist_size) {
            atomicAdd(&hist[data_value], 1); // Potential contention point
        }
    }
}


__global__ void histogram_update_privatized(int *data, int *hist, int data_size, int hist_size) {
    extern __shared__ int private_hist[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int thread_id = threadIdx.x;

    // Initialize private histogram in shared memory
    for (int i = thread_id; i < hist_size; i += blockDim.x) {
        private_hist[i] = 0;
    }
    __syncthreads(); // Ensure all threads have initialized their private histograms

    // Update private histogram
    if (idx < data_size) {
        int data_value = data[idx];
        if (data_value < hist_size) {
            atomicAdd(&private_hist[data_value], 1);
        }
    }
    __syncthreads(); // Ensure all threads have finished updating the private histogram

    // Reduce private histograms into global histogram
    for (int i = thread_id; i < hist_size; i += blockDim.x) {
        atomicAdd(&hist[i], private_hist[i]);
    }
}
```

### 7.4 直方图私有化三阶段执行流解析

1. **动态共享内存声明**：第 13 行使用 `extern __shared__ int private_hist[];`，因此调用该内核时必须在执行配置的第 3 个参数显式传入共享内存字节数：`histogram_update_privatized<<<blocks, threads, hist_size * sizeof(int)>>>(...)`。
2. **阶段一（块内清零与同步）**：通过块内跨步循环 `for (int i = thread_id; i < hist_size; i += blockDim.x)` 将每个 Block 专属的 `private_hist` 全部置零，再执行 `__syncthreads()` 确保初始化完成。即使 `hist_size > blockDim.x` 也能正确覆盖所有桶（Bin）。
3. **阶段二（片上局部原子累加）**：所有线程对自己负责的数据执行 `atomicAdd(&private_hist[data_value], 1)`。此时原子操作发生在 SM 内部的 Shared Memory 上，吞吐高、延迟低，且不同 SM 上的线程块完全互不干扰。
4. **阶段三（块级合并提交至全局直方图）**：在第二次 `__syncthreads()` 之后，每个 Block 仅需向全局显存中的 `hist[]` 提交 `hist_size` 次 `atomicAdd`（生产实践中可再加一层 `if (private_hist[i] > 0)` 过滤零值桶），将全局原子竞争从 $O(\text{data\_size})$ 急剧坍缩为 $O(\text{numBlocks} \times \text{hist\_size})$。

---

## 8. 全讲文件索引与优化清单总览

下表汇总了 `upstream/lecture_008/` 中的全部 9 个文件及其对应的优化主题、核函数对与排查重点：

| 源码文件 | 优化清单项 | 对照核函数（优化前 vs 优化后） | 核心硬件优化目标 |
| --- | --- | --- | --- |
| `README.md` | 编译与剖析入口 | `nvcc -o benchmark file.cu` / `ncu benchmark` | 建立基于硬件计数器的量化调优闭环 |
| `coalesce.cu` | 1. 内存合并访问 | `copyDataNonCoalesced` vs `copyDataCoalesced` | 消除跨步访存导致的 32B Sector 带宽浪费 |
| `tiling.cu` | 2. 共享内存分块 | `matrixMulSimple` vs `matrixMulTiled` | 提升数据片上复用率，将 GEMM 全局流量缩减 `TILE_WIDTH` 倍 |
| `coarsening.cu` | 3. 线程粗化 | `VecAdd` vs `VecAddCoarsened` | 单线程处理多元素，分摊块调度、同步与冗余加载开销 |
| `occupancy.cu` | 4. SM 占用率 | 手动 `blockSize` vs `cudaOccupancyMaxPotentialBlockSize` | 平衡 Block 尺寸与 SM 资源上限以隐藏访存/指令延迟 |
| `divergence.cu` | 5. 控制流分歧 | `processArrayWithDivergence` vs `processArrayWithoutDivergence` | 避免 SIMT Warp 内分支串行化，保持 32 通道并行活跃 |
| `privatization.cu` | 6a. 寄存器私有化 | `vectorAdd` vs `vectorAddPrivatized` | 演示将数据显式加载至线程私有寄存器进行复用 |
| `privatization2.cu` | 6b. SMEM 窗口缓存 | `windowSumDirect` vs `windowSumPrivatized` | 将滑动窗口输入暂存至共享内存以减少全局重复读取 |
| `privatization` | 6c. 直方图私有化 | `histogram_update_naive` vs `histogram_update_privatized` | 用每块独立的 SMEM 直方图副本消除全局 L2 原子竞争 |
