本讲为 GPU MODE 系列第 9 讲（主讲人：**Mark Saroufim**），围绕《Programming Massively Parallel Processors (PMPP)》第 10 章“并行归约（Reduction）”展开，系统呈现了从数学抽象、浮点数值精度与非确定性陷阱，到六阶段 CUDA 并行归约核函数演进（从朴素全局内存归约、消除分支分歧、引入共享内存、扩展至任意长度多块分段归约、线程粗化，再到多流/多设备异步流水线），最终衔接至 `torch.compile` / TorchInductor 自动生成的现代 Triton 归约内核。本页完整保留上游仓库 `upstream/lecture_009/` 的全部 **6 个 CUDA 源文件与 5 个 Python 脚本**，并附逐行工程解析。

---

## 1. 归约（Reduction）的代数抽象与通用模式

在深度学习与科学计算中，求和（`sum`）、求积（`prod`）、最大值（`max`）、最小值（`min`）、`Softmax` 的分母累加、`LayerNorm`/`RMSNorm` 的均值方差统计以及分布式 `AllReduce`，本质上都属于同一种计算原语——**归约（Reduction）**：将一个包含 $N$ 个元素的集合通过二元运算符 $\oplus$ 折叠为单个标量输出。

要将一个串行 $O(N)$ 循环改写为深度为 $O(\log_2 N)$ 的并行树形归约，二元运算与初始值必须满足特定的代数结构：

1. **单位元（Identity Element, $e$）**：对任意 $x$ 满足 $x \oplus e = e \oplus x = x$。在 GPU 并行归约中，当输入长度 $N$ 不是线程块大小（`BLOCK_DIM`）的整数倍时，越界线程必须填充单位元（例如求和填 `0.0f`，求最大值填 `-INFINITY`），否则会污染最终结果。
2. **结合律（Associativity）**：$(a \oplus b) \oplus c = a \oplus (b \oplus c)$。树形归约改变了加括号的顺序，严格来说只有满足结合律的运算才能保证并行重排后结果完全不变。
3. **交换律（Commutativity）**：$a \oplus b = b \oplus a$。当多个线程块通过 `atomicAdd` 按不可预测的调度顺序向同一全局地址累加时，需要交换律来保证顺序无关性（然而 IEEE 754 浮点数在有限精度下**不满足结合律**，这正是第 2 节讨论的核心问题）。

### 1.1 通用归约原语示例（`torch_reductions.py`）

上游脚本 `upstream/lecture_009/torch_reductions.py` 用 20 行纯 Python 清晰定义了通用高阶函数 `reduce(data, identity, op)`，并展示了求和、求积、最大值、最小值四种标准归约及其对应的单位元：

```python
def reduce(data, identity, op):
    result = identity
    for element in data:
        result = op(result, element)
    return result

# Example usage:

# Summation
data = [1, 2, 3, 4, 5]
print(reduce(data, 0, lambda a, b: a + b))  # Output: 15

# Product
print(reduce(data, 1, lambda a, b: a * b))  # Output: 120

# Maximum
print(reduce(data, float('-inf'), max))  # Output: 5

# Minimum
print(reduce(data, float('inf'), min))  # Output: 1
```

| 归约算子 | 二元运算 $\oplus$ | 数学/数值单位元 `identity` | CUDA 越界填充值（FP32） |
| :--- | :--- | :--- | :--- |
| 求和（Sum） | `a + b` | `0` | `0.0f` |
| 求积（Prod） | `a * b` | `1` | `1.0f` |
| 最大值（Max） | `max(a, b)` | $-\infty$（`float('-inf')`） | `-INFINITY` 或 `-FLT_MAX` |
| 最小值（Min） | `min(a, b)` | $+\infty$（`float('inf')`） | `+INFINITY` 或 `+FLT_MAX` |

---

## 2. 浮点精度、结合律失效与 GPU 非确定性

在进入 CUDA 核函数实现之前，本讲首先通过三个精简的 Python 实验揭示了并行归约在深度学习系统中最容易被忽视的底层现象：**低精度吞噬（Swamping）**、**运算顺序敏感性（Order Sensitivity）**与**并行归约的非确定性（Non-Determinism）**。

### 2.1 FP32 与 FP16 的大数吃小数现象（`accuracy.py`）

上游脚本 `upstream/lecture_009/accuracy.py` 对比了 `1000.0 + 1e-3` 在 `torch.float32` 与 `torch.float16` 下的计算结果：

```python
import torch
large_value = torch.tensor([1000.0], dtype=torch.float32)  # Using float32 for initial value

# Define a smaller value that is significant for float32 but not for float16
small_value = torch.tensor([1e-3], dtype=torch.float32)  # Small value in float32

# Add small value to large value in float32
result_float32 = large_value + small_value

# Convert large value to float16 and add the small value (also converted to float16)
result_float16 = large_value.to(torch.float16) + small_value.to(torch.float16)

# Convert results back to float32 for accurate comparison
result_float32 = result_float32.item()
result_float16_converted = result_float16.to(torch.float32).item()

# Print results
# 1000.0009765625 1000.0
print(result_float32, result_float16_converted)
```

**IEEE 754 硬件位级解释**：

- 数值 $1000.0$ 落在二进制区间 $[2^9, 2^{10}) = [512, 1024)$ 内，即二进制指数 $e = 9$。
- **FP16（1 位符号 + 5 位指数 + 10 位尾数）**：在 $1000.0$ 处，相邻两个可表示浮点数的最小间隔（Unit in the Last Place, ULP）为：
  $$\text{ULP}_{\text{FP16}}(1000.0) = 2^{e - 10} = 2^{9 - 10} = 0.5$$
  在默认的就近偶数舍入（Round-to-Nearest-Even）模式下，任何严格小于 $\frac{1}{2}\text{ULP} = 0.25$ 的增量在对齐指数右移后都会被彻底截断。因此 `1000.0 + 0.001` 在 FP16 中严格等于 `1000.0`——在长达数百万元素的归约中，一旦累加器增长到较大数量级，后续较小的梯度或激活值将完全丢失。
- **FP32（1 位符号 + 8 位指数 + 23 位尾数）**：在 $1000.0$ 处，$\text{ULP}_{\text{FP32}}(1000.0) = 2^{9 - 23} = 2^{-14} \approx 6.1035 \times 10^{-5}$。$10^{-3} / 2^{-14} = 16.384$，舍入为 $16$ 个 ULP，即 $16 \times 2^{-14} = 2^{-10} = 0.0009765625$，最终输出 `1000.0009765625`。

这正是现代深度学习框架（PyTorch、cuBLAS、Triton）在执行 FP16/BF16/FP8 张量归约时，**必须在内部提升至 FP32 累加器**（Accumulate in FP32）的根本原因。

### 2.2 浮点非结合律与并行执行非确定性（`nondeterminism.py` & `sensitivity.py`）

即便在双精度 FP64（Python 内置 `float`）下，浮点加法也**不满足结合律**，即 $(a + b) + c \neq a + (b + c)$。上游仓库中的 `nondeterminism.py` 与 `sensitivity.py` 通过同一组极端量级数组展示了顺序改变如何导致截然不同的结果：

`upstream/lecture_009/nondeterminism.py`：

```python
# We'll use several small numbers that, when added together first, could show a difference
numbers = [1e-20] * 10 + [1e20, -1e20]  # 10 small numbers followed by a large positive and negative number

# Sum the list from left to right
sum_left_to_right_adjusted = sum(numbers)

# Sum the list from right to left
sum_right_to_left_adjusted = sum(reversed(numbers))

# 0.0 9.999999999999997e-20
print(sum_left_to_right_adjusted, sum_right_to_left_adjusted)
```

`upstream/lecture_009/sensitivity.py`（与 `nondeterminism.py` 构成同一组数值敏感性演示脚本）：

```python
# We'll use several small numbers that, when added together first, could show a difference
numbers = [1e-20] * 10 + [1e20, -1e20]  # 10 small numbers followed by a large positive and negative number

# Sum the list from left to right
sum_left_to_right_adjusted = sum(numbers)

# Sum the list from right to left
sum_right_to_left_adjusted = sum(reversed(numbers))

print(sum_left_to_right_adjusted, sum_right_to_left_adjusted)

```

**逐步执行轨迹分析**：

1. **从左到右求和（`sum(numbers)`）**：
   - 前 10 个 $10^{-20}$ 累加得到约 $10^{-19}$。
   - 接着加上 $10^{20}$：在 IEEE 754 FP64（52 位尾数）中，$10^{20} \in [2^{66}, 2^{67})$，$\text{ULP}_{\text{FP64}}(10^{20}) = 2^{66 - 52} = 2^{14} = 16384$。$10^{-19}$ 与 $10^{20}$ 相差 $39$ 个数量级，在对齐尾数时所有有效位全部移出，$10^{-19} + 10^{20} = 10^{20}$。
   - 最后加上 $-10^{20}$，完全抵消得到 **`0.0`**。
2. **从右到左求和（`sum(reversed(numbers))`）**：
   - 先计算 $-10^{20} + 10^{20} = 0.0$，大数优先抵消。
   - 随后将 10 个 $10^{-20}$ 依次加到 `0.0` 上，完整保留了小数部分的贡献，输出 **`9.999999999999997e-20`**。

**与 GPU 归约的直接关联**：在单块树形归约中，虽然树拓扑是固定的，但一旦扩展到多块归约并使用 `atomicAdd(output, input_s[0])`（如后文第 3.4 节 `segment_reduce.cu`），硬件线程块调度器（GigaThread Engine）每次运行将各 Block 分配到 SM 并到达全局 `atomicAdd` 的先后顺序都可能不同。由于浮点加法不满足结合律，即使输入数据完全相同，两次调用同一个 CUDA 归约内核也可能产生按位（bit-wise）不同的结果。

---

## 3. CUDA 并行归约内核的六阶段渐进演化

本讲核心内容是 6 个循序渐进的 CUDA C++ 归约内核文件，系统展示了如何逐项消除 GPU 硬件瓶颈：

| 演化阶段 | 上游源文件 | 核心优化技术 | 解决的硬件瓶颈 | 适用规模 |
| :--- | :--- | :--- | :--- | :--- |
| 阶段 1 | `simple_reduce.cu` | 交错寻址树形归约（Interleaved） | 建立 $O(\log_2 N)$ 并行树形框架 | 单 Block（$N = 2048$） |
| 阶段 2 | `control_divergence_reduce.cu` | 收敛式顺序寻址（Sequential） | 消除 Warp 控制分歧 + 实现全局内存合并访问 | 单 Block（$N = 2048$） |
| 阶段 3 | `shared_reduce.cu` | 共享内存 + 加载即首次归约 | 将 $\log_2 N$ 轮中间读写迁入片上 SMEM，大幅提升 L1 吞吐 | 单 Block（$N = 2048$） |
| 阶段 4 | `segment_reduce.cu` | 多块分段归约 + `atomicAdd` | 突破单块 1024 线程限制，支持任意非 2 次幂长度 $N$ | 任意长度（示例 $N = 100000$） |
| 阶段 5 | `reduce_coarsening.cu` | 线程粗化（Thread Coarsening） | 每线程在寄存器中串行累加多块瓦片，降低块数、同步与原子争用 | 任意长度（示例 $N = 10000$） |
| 阶段 6 | `multistream-reduce.cu` | 多设备与 CUDA Streams 异步流水线 | 扩展至多 GPU 并利用异步拷贝/执行隐藏 H2D/D2H 延迟 | 多卡/多流（示例 `NUM_DEVICES = 2`） |

---

### 3.1 阶段一：朴素交错寻址归约（`simple_reduce.cu`）

第一个核函数直接将二分归约树映射到单个线程块（`1` 个 Block、`1024` 个线程处理 `2048` 个元素）。每个线程 $t$ 负责索引 $i = 2t$，步长 `stride` 从 `1` 倍增至 `blockDim.x`，仅当 `threadIdx.x % stride == 0` 时执行累加。

`upstream/lecture_009/simple_reduce.cu` 完整源码：

```cpp
#include <iostream>
#include <cuda.h>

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

int main() {
    // Size of the input data
    const int size = 2048;
    const int bytes = size * sizeof(float);

    // Allocate memory for input and output on host
    float* h_input = new float[size];
    float* h_output = new float;

    // Initialize input data on host
    for (int i = 0; i < size; i++) {
        h_input[i] = 1.0f; // Example: Initialize all elements to 1
    }

    // Allocate memory for input and output on device
    float* d_input;
    float* d_output;
    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, sizeof(float));

    // Copy data from host to device
    cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);

    // Launch the kernel
    SimpleSumReductionKernel<<<1, size / 2>>>(d_input, d_output);

    // Copy result back to host
    cudaMemcpy(h_output, d_output, sizeof(float), cudaMemcpyDeviceToHost);

    // Print the result
    std::cout << "Sum is " << *h_output << std::endl;

    // Cleanup
    delete[] h_input;
    delete h_output;
    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
```

**代码与硬件剖析**：

- **启动配置**：`size = 2048`，每个线程在第一轮（`stride = 1`）将 `input[2*t]` 与 `input[2*t + 1]` 相加，因此只需 `size / 2 = 1024` 个线程（刚好达到 CUDA 单 Block 最大线程数上限 1024）。
- **同步屏障**：每轮结束后必须调用 `__syncthreads()`，确保上一轮写回 `input[i]` 的部分和在下一轮被其他线程读取前已全部完成，避免数据竞争（Data Race）。
- **三大性能缺陷**：
  1. **严重的控制分歧（Control / Warp Divergence）**：当 `stride = 2` 时，每个 32 线程 Warp 内偶数线程执行加法、奇数线程空转；到 `stride = 32` 及以后，**全部 32 个 Warp 中每个 Warp 仅剩 1 个活跃线程**，SIMT 算力利用率跌至 $1/32 = 3.125\%$，却没有一个 Warp 能提前退出分支。
  2. **非合并全局内存访问（Uncoalesced Global Memory Access）**：线程 `0, 1, 2, ...` 访问 `input[0], input[2], input[4], ...`，步长为 2 个 `float`（8 字节），并且随着 `stride` 翻倍，活跃线程访问地址间距呈指数级扩大，极大浪费 128B 缓存行带宽。
  3. **原地反复读写全局内存与昂贵的取模运算**：所有 $\log_2(2048) = 11$ 轮中间状态都直接读写全局内存（且破坏了原始输入数组）；此外运行时变量取模 `%` 指令开销远高于位运算或比较指令。

---

### 3.2 阶段二：收敛式顺序寻址消除分支分歧（`control_divergence_reduce.cu`）

为了消除分支分歧并恢复内存合并访问，第二版内核彻底翻转了步长演化方向：`stride` 从 `blockDim.x` 开始逐轮折半至 `1`，线程起始索引改为连续的 `i = threadIdx.x`，活跃条件改为 `threadIdx.x < stride`。

`upstream/lecture_009/control_divergence_reduce.cu` 完整源码：

```cpp
#include <iostream>
#include <cuda.h>

__global__ void FixDivergenceKernel(float* input, float* output) {
    unsigned int i = threadIdx.x; //threads start next to each other
    for (unsigned int stride = blockDim.x; stride >= 1; stride /= 2) { // furthest element is blockDim away
        if (threadIdx.x < stride) { // 
            input[i] += input[i + stride]; // each thread adds a distant element to its assigned position
        }
        __syncthreads();

    }
    if (threadIdx.x == 0) {
    *output = input[0];
    }
}

int main() {
    // Size of the input data
    const int size = 2048;
    const int bytes = size * sizeof(float);

    // Allocate memory for input and output on host
    float* h_input = new float[size];
    float* h_output = new float;

    // Initialize input data on host
    for (int i = 0; i < size; i++) {
        h_input[i] = 1.0f; // Example: Initialize all elements to 1
    }

    // Allocate memory for input and output on device
    float* d_input;
    float* d_output;
    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, sizeof(float));

    // Copy data from host to device
    cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);

    // Launch the kernel
    FixDivergenceKernel<<<1, size / 2>>>(d_input, d_output);

    // Copy result back to host
    cudaMemcpy(h_output, d_output, sizeof(float), cudaMemcpyDeviceToHost);

    // Print the result
    std::cout << "Sum is " << *h_output << std::endl;

    // Cleanup
    delete[] h_input;
    delete h_output;
    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
```

**核心改进解析**：

- **整 Warp 退场机制**：对于 `blockDim.x = 1024`（32 个 Warp）：
  - `stride = 1024`：全部 32 个 Warp 的所有 32 条 Lane 均满足 `threadIdx.x < 1024`，零分歧。
  - `stride = 512`：Warp 0–15 全部执行加法，Warp 16–31 全部跳过分支直接抵达 `__syncthreads()`，**零 Warp 内分歧**。
  - `stride = 256, 128, 64, 32`：活跃 Warp 数量依次减半为 8、4、2、1，全过程均无 Warp 内控制分歧。
  - 仅在最后 5 轮（`stride = 16, 8, 4, 2, 1`）中，仅存的 Warp 0 内部才会发生分支分歧。
- **100% 合并全局内存访问**：在任意一轮中，同一 Warp 内的相邻线程 $t, t+1, \dots, t+31$ 分别读取 `input[t .. t+31]` 和 `input[t+stride .. t+stride+31]`，两段地址各自完全连续对齐，单次内存事务即可喂饱整个 Warp。
- **遗留瓶颈**：每一轮中间结果依然写回并重读全局内存指针 `input`，不仅修改了调用方的输入缓冲区，而且未充分利用 SM 片上低延迟共享内存。

---

### 3.3 阶段三：共享内存与加载即首次归约（`shared_reduce.cu`）

第三版内核遵循 PMPP 第 10 章的经典设计：在片上声明 `__shared__ float input_s[BLOCK_DIM]`，将第一轮归约直接合并到从全局内存加载到共享内存的语句中（First-Add-During-Load），随后全部树形迭代都在片上 Shared Memory 中完成，不再修改原始 `input` 数组。

`upstream/lecture_009/shared_reduce.cu` 完整源码：

```cpp
#include <iostream>
#include <cuda.h>

#define BLOCK_DIM 1024

// This is the code from the book but I couldn't get this to run faster even with occupancy calculator
// L1 throughput is dramatically increased though
__global__ void SharedMemoryReduction(float* input, float* output) {
    __shared__ float input_s[BLOCK_DIM];
    unsigned int t = threadIdx.x;
    input_s[t] = input[t] + input[t  + BLOCK_DIM];
    for (unsigned int stride = blockDim.x/2; stride >= 1; stride /=2) {
        __syncthreads();
        if (threadIdx.x < stride) {
            input_s[t] += input_s[t + stride];
        }
    }

    if (threadIdx.x == 0) {
        *output = input_s[0];
    }
}


int main() {
    // Size of the input data
    const int size = 2048;
    const int bytes = size * sizeof(float);

    // Allocate memory for input and output on host
    float* h_input = new float[size];
    float* h_output = new float;

    // Initialize input data on host
    for (int i = 0; i < size; i++) {
        h_input[i] = 1.0f; // Example: Initialize all elements to 1
    }

    // Allocate memory for input and output on device
    float* d_input;
    float* d_output;
    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, sizeof(float));

    // Copy data from host to device
    cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);

    // Launch the kernel
    SharedMemoryReduction<<<1, size / 2>>>(d_input, d_output);

    // Copy result back to host
    cudaMemcpy(h_output, d_output, sizeof(float), cudaMemcpyDeviceToHost);

    // Print the result
    std::cout << "Sum is " << *h_output << std::endl;

    // Cleanup
    delete[] h_input;
    delete h_output;
    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
```

**代码细节与讲师实测剖析**：

- **加载即首次归约**：`input_s[t] = input[t] + input[t + BLOCK_DIM];` 一次性将 `2048` 个全局元素归约为 `1024` 个共享内存元素（4 KB），使循环起始步长直接减半为 `blockDim.x / 2 = 512`，同时保持全局内存不发生写操作（只读 `input`）。
- **无 Shared Memory Bank 冲突**：由于沿用了收敛式顺序寻址（`input_s[t]` 与 `input_s[t + stride]`），当 `stride >= 32` 时，同一个 Warp 内的 32 个线程访问连续的 32 个 4 字节 Bank，实现 **0 Bank Conflict**；当 `stride < 32` 时，仅前 `stride` 个线程活跃，依然映射到互不冲突的 Bank。
- **为什么 Mark 在注释中提到“未能跑得更快，但 L1 吞吐大幅上升”？**
  1. **问题规模过小（`size = 2048`，仅 8 KB）**：对于现代 GPU（L1/SMEM 统一缓存每 SM 128–256 KB，L2 缓存 40–96 MB），8 KB 数据在阶段二中其实完全驻留在 L1/L2 Cache 中，并未触发真实的 HBM 反复读写；
  2. **单块执行受限于核函数启动开销（Kernel Launch Overhead）**：仅启动 1 个 Block 时，几微秒的启动与主机同步延迟掩盖了 SM 内部几十纳秒的指令差异；
  3. **同步位置细节**：注意本代码中 `__syncthreads()` 位于循环体顶部，确保上一轮写共享内存完成；最后一轮 `stride = 1` 执行完毕后未再同步，但由于紧接着的 `if (threadIdx.x == 0) *output = input_s[0];` 仅由刚刚写入 `input_s[0]` 的线程 0 自己读取，因此程序语义依然正确。

---

### 3.4 阶段四：任意长度多块分段归约与原子累加（`segment_reduce.cu`）

前三版内核均局限于单个线程块（最多处理 2048 个元素）。实际深度学习张量动辄包含数百万到数十亿元素，必须将输入切分为多个段（Segments），分配给多个线程块并行执行块内共享内存归约，再通过全局内存 `atomicAdd` 合并各块的部分和（Partial Sum）。

`upstream/lecture_009/segment_reduce.cu` 完整源码：

```cpp
#include <iostream>
#include <cuda.h>

#define BLOCK_DIM 1024

__global__ void SharedMemoryReduction(float* input, float* output, int n) {
    __shared__ float input_s[BLOCK_DIM]; 
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x; // global index
    unsigned int t = threadIdx.x; // index within a block

    // Load elements into shared memory
    if (idx < n) {
        input_s[t] = input[idx];
    } else {
        input_s[t] = 0.0f;
    }
    __syncthreads();

    // Reduction in shared memory
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride && idx + stride < n) {
            input_s[t] += input_s[t + stride];
        }
        __syncthreads();
    }

    // Reduction across blocks in global memory
    // needs to be atomic to avoid contention
    if (t == 0) {
        atomicAdd(output, input_s[0]);
    }
}



int main() {
    // Size of the input data
    const int size = 100000;
    const int bytes = size * sizeof(float);

    // Allocate memory for input and output on host
    float* h_input = new float[size];
    float* h_output = new float;

    // Initialize input data on host
    for (int i = 0; i < size; i++) {
        h_input[i] = 1.0f; // Example: Initialize all elements to 1
    }

    // Allocate memory for input and output on device
    float* d_input;
    float* d_output;

    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, sizeof(float));

    // Copy data from host to device
    float zero = 0.0f;
    cudaMemcpy(d_output, &zero, sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);

    // Launch the kernel
    int numBlocks = (size + BLOCK_DIM - 1) / BLOCK_DIM;
    SharedMemoryReduction<<<numBlocks, BLOCK_DIM>>>(d_input, d_output, size);

    // Copy result back to host
    cudaMemcpy(h_output, d_output, sizeof(float), cudaMemcpyDeviceToHost);

    // Print the result
    std::cout << "Sum is " << *h_output << std::endl;

    // Cleanup
    delete[] h_input;
    delete h_output;
    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
```

**关键工程要点**：

1. **向上取整的网格尺寸与零填充（Zero Padding）**：针对非 2 次幂长度 `size = 100000`，`numBlocks = (100000 + 1024 - 1) / 1024 = 98`。最后一个 Block 中 `idx >= n` 的越界线程向 `input_s[t]` 写入加法单位元 `0.0f`，保证块内二分树归约安全无越界。
2. **输出缓冲区的零初始化**：由于核函数采用 `atomicAdd(output, input_s[0])` 累加而非覆盖写入，主函数在启动核函数前必须通过 `cudaMemcpy(d_output, &zero, ...)`（或 `cudaMemset`）将 `d_output` 清零，否则会混入显存残留垃圾值。
3. **私有化（Privatization）降低原子争用**：如果让全部 100,000 个线程直接调用 `atomicAdd`，全局单点争用会彻底串行化整张 GPU。通过先在共享内存完成 1024 路归约，仅由每个块的 `t == 0` 线程执行一次 `atomicAdd`，原子操作次数直接缩减为 `98` 次（降低 $1024\times$）。
4. **遗留的线程利用率缺陷**：与阶段三相比，本版每个线程加载仅 1 个元素后就立刻进入 `stride = 512` 的循环——这意味着加载完成后的第一轮归约中，**高半区 512 个线程什么算术也没做就直接闲置**。下一阶段的“线程粗化”正是为了解决这一浪费。

---

### 3.5 阶段五：线程粗化（`reduce_coarsening.cu`）

线程粗化（Thread Coarsening）让每个线程块处理 `COARSE_FACTOR` 倍的数据瓦片：每个线程先在一个串行循环中将多个元素累加到**私有寄存器 `float sum`** 中，然后再写入共享内存执行块内树形归约。

`upstream/lecture_009/reduce_coarsening.cu` 完整源码：

```cpp
#include <iostream>
#include <cuda.h>

#define BLOCK_DIM 1024
#define COARSE_FACTOR 2

__global__ void CoarsenedReduction(float* input, float* output, int size) {
    __shared__ float input_s[BLOCK_DIM];

    unsigned int i = blockIdx.x * blockDim.x * COARSE_FACTOR + threadIdx.x;
    unsigned int t = threadIdx.x;
    float sum = 0.0f;

    // Reduce within a thread
    for (unsigned int tile = 0; tile < COARSE_FACTOR; ++tile) {
        unsigned int index = i + tile * blockDim.x;
        if (index < size) {
            sum += input[index];
        }
    }

    input_s[t] = sum;
    __syncthreads();
    
    //Reduce within a block
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) {
            input_s[t] += input_s[t + stride];
        }
        __syncthreads();
    }

    //Reduce over blocks
    if (t == 0) {
        atomicAdd(output, input_s[0]);
    }
}

int main() {
    const int size = 10000;
    const int bytes = size * sizeof(float);

    // Allocate memory for input and output on host
    float* h_input = new float[size];
    float* h_output = new float;

    // Initialize input data on host
    for (int i = 0; i < size; i++) {
        h_input[i] = 1.0f;  // Example: Initialize all elements to 1
    }

    // Allocate memory for input and output on device
    float* d_input;
    float* d_output;
    cudaMalloc(&d_input, bytes);
    cudaMalloc(&d_output, sizeof(float));

    // Copy data from host to device
    cudaMemcpy(d_input, h_input, bytes, cudaMemcpyHostToDevice);
    cudaMemset(d_output, 0, sizeof(float));  // Initialize output to 0

    // Launch the kernel with coarsening
    // Adjust the launch configuration if necessary
    int numBlocks = (size + BLOCK_DIM * COARSE_FACTOR - 1) / (BLOCK_DIM * COARSE_FACTOR);
    CoarsenedReduction<<<numBlocks, BLOCK_DIM>>>(d_input, d_output, size);

    // Copy result back to host
    cudaMemcpy(h_output, d_output, sizeof(float), cudaMemcpyDeviceToHost);

    // Print the result
    std::cout << "Sum is " << *h_output << std::endl;

    // Cleanup
    delete[] h_input;
    delete h_output;
    cudaFree(d_input);
    cudaFree(d_output);

    return 0;
}
```

**三层硬件层次归约架构**：

本核函数清晰地体现了 GPU 归约的**三级分层归约范式**：

1. **线程级寄存器归约（Thread-Level Register Reduction）**：每个线程以 `blockDim.x` 为步长跨瓦片读取（`index = i + tile * blockDim.x`）。之所以按 `blockDim.x` 步长跳跃而非让单个线程连续读取 `COARSE_FACTOR` 个相邻元素，是为了保证在同一 `tile` 迭代下，**同一 Warp 内的 32 个相邻线程访问的是完全连续的全局内存地址**，维持 100% 内存合并度。累加全部在寄存器 `sum` 中完成，零共享内存访问、零同步开销。
2. **块级共享内存归约（Block-Level Shared Memory Reduction）**：所有线程将私有 `sum` 写入 `input_s[t]`（越界元素天然贡献 `0.0f`，因此树形循环中只需判断 `t < stride`），执行 $\log_2(\text{BLOCK\_DIM})$ 轮无分歧、无 Bank 冲突的树形归约。
3. **网格级原子归约（Grid-Level Atomic Reduction）**：块数减少为原来的 $1 / \text{COARSE\_FACTOR}$，全局 `atomicAdd` 争用次数同步按比例下降。同时主函数改用更惯用的 `cudaMemset(d_output, 0, sizeof(float))` 完成清零。

---

### 3.6 阶段六：多设备与多流流水线归约（`multistream-reduce.cu`）

最后一版 CUDA 代码展示了如何利用 CUDA Streams（`cudaStream_t`）、多 GPU 设备切换（`cudaSetDevice`）、页锁定主机内存（`cudaMallocHost`）与异步传输（`cudaMemcpyAsync`），将上述 `CoarsenedReduction` 核函数编排为跨设备/多流并行流水线。

`upstream/lecture_009/multistream-reduce.cu` 完整源码：

```cpp
#include <iostream>
#include <cuda.h>

#define BLOCK_DIM 1024
#define COARSE_FACTOR 2
#define NUM_DEVICES 2

__global__ void CoarsenedReduction(float* input, float* output, int size) {
    __shared__ float input_s[BLOCK_DIM];

    unsigned int i = blockIdx.x * blockDim.x * COARSE_FACTOR + threadIdx.x;
    unsigned int t = threadIdx.x;
    float sum = 0.0f;

    // Reduce within a thread
    for (unsigned int tile = 0; tile < COARSE_FACTOR; ++tile) {
        unsigned int index = i + tile * blockDim.x;
        if (index < size) {
            sum += input[index];
        }
    }

    input_s[t] = sum;
    __syncthreads();

    // Reduce within a block
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (t < stride) {
            input_s[t] += input_s[t + stride];
        }
        __syncthreads();
    }

    // Reduce over blocks
    if (t == 0) {
        atomicAdd(output, input_s[0]);
    }
}

int main() {
    const int size = 10000;
    const int bytes = size * sizeof(float);

    // Allocate memory for input and output on host
    float* h_input = new float[size];
    float* h_output = new float;

    // Initialize input data on host
    for (int i = 0; i < size; i++) {
        h_input[i] = 1.0f;  // Example: Initialize all elements to 1
    }

    // Create CUDA streams for pipelining
    cudaStream_t streams[NUM_DEVICES];
    for (int i = 0; i < NUM_DEVICES; ++i) {
        cudaSetDevice(i);
        cudaStreamCreate(&streams[i]);
    }

    // Allocate memory for input and output on each device
    float* d_input[NUM_DEVICES];
    float* d_output[NUM_DEVICES];
    for (int i = 0; i < NUM_DEVICES; ++i) {
        cudaSetDevice(i);
        cudaMalloc(&d_input[i], bytes);
        cudaMalloc(&d_output[i], sizeof(float));
        cudaMemset(d_output[i], 0, sizeof(float));  // Initialize output to 0
    }

    // Copy data from host to each device
    for (int i = 0; i < NUM_DEVICES; ++i) {
        cudaSetDevice(i);
        cudaMemcpyAsync(d_input[i], h_input, bytes, cudaMemcpyHostToDevice, streams[i]);
    }

    // Launch the kernel with coarsening on each device
    int numBlocks = (size + BLOCK_DIM * COARSE_FACTOR - 1) / (BLOCK_DIM * COARSE_FACTOR);
    for (int i = 0; i < NUM_DEVICES; ++i) {
        cudaSetDevice(i);
        CoarsenedReduction<<<numBlocks, BLOCK_DIM, 0, streams[i]>>>(d_input[i], d_output[i], size);
    }

    // Copy results back to host from each device
    float* d_output_host[NUM_DEVICES];
    for (int i = 0; i < NUM_DEVICES; ++i) {
        cudaMallocHost(&d_output_host[i], sizeof(float));
        cudaSetDevice(i);
        cudaMemcpyAsync(d_output_host[i], d_output[i], sizeof(float), cudaMemcpyDeviceToHost, streams[i]);
    }

    // Wait for all streams to complete
    for (int i = 0; i < NUM_DEVICES; ++i) {
        cudaSetDevice(i);
        cudaStreamSynchronize(streams[i]);
    }

    // Sum the results from each device on the host
    float final_sum = 0.0f;
    for (int i = 0; i < NUM_DEVICES; ++i) {
        final_sum += *d_output_host[i];
    }

    // Print the result
    std::cout << "Sum is " << final_sum << std::endl;

    // Cleanup
    delete[] h_input;
    delete h_output;
    for (int i = 0; i < NUM_DEVICES; ++i) {
        cudaSetDevice(i);
        cudaFree(d_input[i]);
        cudaFree(d_output[i]);
        cudaFreeHost(d_output_host[i]);
        cudaStreamDestroy(streams[i]);
    }

    return 0;
}
```

**上游示例代码的三个关键生产级工程陷阱标注**：

本文件忠实保留了上游演示代码，在实际生产系统中移植该模式时必须修正以下三处细节：

1. **输入数据未切分导致结果翻倍**：第 71–74 行将完整的 `h_input`（全部 `size = 10000` 个元素）分别拷贝到了 2 张 GPU 上，每张卡各自算出 `10000`，最后主机相加输出 `20000` 而非 `10000`。正确的多卡分片应当按 `chunk = size / NUM_DEVICES` 切片，第 `i` 张卡仅拷贝 `h_input + i * chunk` 并传入对应 `chunk` 长度。
2. **可分页主机内存阻塞真正异步拷贝**：第 86 行输出缓冲区使用了页锁定内存（Pinned Memory）`cudaMallocHost`，因此 D2H 的 `cudaMemcpyAsync` 可由 DMA 引擎真正异步执行；但第 45 行的输入 `h_input` 仍由普通 `new float[size]`（可分页内存，Pageable Memory）分配。根据 CUDA Runtime 规范，源/目的为可分页内存时，`cudaMemcpyAsync` 会退化为在主机端同步等待暂存拷贝完成，无法实现跨流重叠。生产中应将 `h_input` 同样替换为 `cudaMallocHost`。
3. **默认流隐式同步与冗余分配**：第 67 行使用同步版 `cudaMemset`（作用于默认流 `stream 0`），应替换为 `cudaMemsetAsync(d_output[i], 0, sizeof(float), streams[i])` 以避免与非默认流产生隐式串行化；此外第 46 行的 `h_output` 分配后未被使用，可直接移除。

---

## 4. 现代编译器视角：使用 `torch.compile` 检视 Triton 归约代码生成

手写 6 阶段 CUDA 归约核函数有助于吃透硬件底层，但在 PyTorch 2.x 生态中，日常业务中的归约与融合算子（如 `sum`、`mean`、`LayerNorm`、`Softmax`）通常由编译器自动生成。上游脚本 `upstream/lecture_009/reduce_compile.py` 演示了如何仅用一行环境变量 `TORCH_LOGS="output_code"` 导出 TorchInductor 生成的底层 Triton 归约内核源码：

```python
# TORCH_LOGS="output_code" python reduce_compile.py
import torch 

@torch.compile
def f(a):
    c = torch.sum(a)
    return c

f(torch.randn(10).cuda())
```

运行 `TORCH_LOGS="output_code" python reduce_compile.py` 后，TorchInductor 会根据归约维度长度自动选择两类代码生成策略：

- **持久化单趟归约（Persistent Reduction，`triton_per_fused_sum_0`）**：当归约维度较短（如本例中的 `10` 个元素，向上对齐到 2 次幂 `RBLOCK = 16`）时，Inductor 生成无需循环的单块持久化核函数：直接通过带掩码的 `tl.load(in_ptr0 + rindex, rmask, other=0.0)` 加载并自动零填充，再调用 `tl.sum(tmp0, 0)`。
- **循环分块归约（Looped Reduction，`triton_red_fused_sum_0`）**：当归约维度超过单次寄存器/共享内存容量（如数百万元素）时，Inductor 自动应用类似 `reduce_coarsening.cu` 的循环累加策略，在寄存器中分块累加 `RBLOCK` 后再执行树形归约，并在必要时自动拆分为多块两阶段归约（Split-Reduction）。
- **底层 PTX 降级**：Triton 编译器会自动将 `tl.sum` 降级为 Warp 级洗牌指令（`shfl.sync.bfly.b32` / Hopper 架构的 `redux.sync.add`）结合极少量的 Shared Memory 跨 Warp 归约，彻底省去了手工管理 `__syncthreads()` 和尾部分支的繁琐工作。

---

## 5. 本讲全部源码文件清单与核心要点总结

| 类别 | 上游文件 | 核心主题 | 关键技术与结论 |
| :--- | :--- | :--- | :--- |
| 概念抽象 | `torch_reductions.py` | 通用归约原语 | `reduce(data, identity, op)` 与加/乘/最大/最小单位元 |
| 数值精度 | `accuracy.py` | FP16 吞噬效应 | `1000.0 + 1e-3` 在 FP16 中退化为 `1000.0`（$\text{ULP} = 0.5$） |
| 数值稳定性 | `nondeterminism.py` | 浮点非结合律与非确定性 | 正序 `0.0` vs 逆序 `9.999999999999997e-20`，揭示 `atomicAdd` 顺序风险 |
| 数值稳定性 | `sensitivity.py` | 求和顺序敏感性实验 | 同组数据演示极端量级抵消对运算顺序的高度敏感性 |
| CUDA 阶段 1 | `simple_reduce.cu` | 交错寻址树形归约 | $O(\log_2 N)$ 并行框架，但存在严重 Warp 分歧与非合并访存 |
| CUDA 阶段 2 | `control_divergence_reduce.cu` | 收敛式顺序寻址 | `stride /= 2` + `t < stride`，消除分歧（`stride >= 32`）并实现合并访存 |
| CUDA 阶段 3 | `shared_reduce.cu` | 共享内存 + 首次加载归约 | 4 KB SMEM 无 Bank 冲突归约，解析小规模下 L1 吞吐与墙钟时间的背离 |
| CUDA 阶段 4 | `segment_reduce.cu` | 多块分段归约 | 零填充支持任意长度 $N$，块内 SMEM 私有化 + 块间 `atomicAdd` |
| CUDA 阶段 5 | `reduce_coarsening.cu` | 线程粗化 | 寄存器跨瓦片合并加载累加，减少 Block 数、屏障与原子操作 |
| CUDA 阶段 6 | `multistream-reduce.cu` | 多设备多流异步归约 | `cudaStream_t` + `cudaMemcpyAsync` + `cudaMallocHost` 流水线及 3 处生产陷阱 |
| 编译器工具 | `reduce_compile.py` | `torch.compile` 归约生成 | `TORCH_LOGS="output_code"` 检视 TorchInductor 自动生成的 Triton 归约代码 |
