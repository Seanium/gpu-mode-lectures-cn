并行归约（Parallel Reduction）是 GPU 系统中最基础也最具代表性的**内存带宽受限型（Memory-Bound）算子**：它不仅直接对应 `torch.sum`、`max`、`min`、`prod`，更是 `Softmax`、`LayerNorm`、`RMSNorm`、`CrossEntropyLoss`、梯度范数裁剪（Gradient Norm Clipping）以及多卡 `AllReduce` 的核心微内核。本精学指南在完全覆盖第 9 讲全部 CUDA 内核与数值脚本的基础上，补充完整的 **Roofline 算术强度定量证明、交错寻址与顺序寻址的 Warp 活跃通道与 SMEM Bank 冲突硬件图解、Warp Shuffle / `float4` 向量化现代生产内核，以及浮点误差上界（串行 vs 树形 vs Kahan）与 GPU 确定性归约工程体系**。

---

## 1. 系统定位与定量 Roofline 分析：为什么归约 100% 受限于 HBM 带宽？

在优化任何 GPU 核函数之前，第一步必须通过 Roofline 模型确立性能天花板。对于长度为 $N$ 的一维张量求和归约 $y = \sum_{i=0}^{N-1} x_i$：

1. **总浮点运算量（FLOPs）**：将 $N$ 个元素归约为 1 个标量，无论采用串行循环还是二分树形结构，所需的加法次数恒为：
   $$W = N - 1 \approx N\text{ FLOPs}$$
2. **最小全局内存流量（Bytes）**：必须至少从 HBM 读取全部 $N$ 个输入元素，并写回 1 个最终标量结果。设元素字节宽度为 $B_T = \text{sizeof}(T)$：
   $$Q_{\min} = (N + 1) \cdot B_T \approx N \cdot B_T\text{ Bytes}$$
3. **算术强度（Arithmetic Intensity, $I$）**：
   $$I = \frac{W}{Q_{\min}} = \frac{N - 1}{(N + 1) B_T} \approx \frac{1}{B_T}\text{ FLOP/B}$$

代入常见深度学习数据精度：

| 数据精度 | 单元素字节数 $B_T$ | 归约算术强度 $I$ | A100 SXM 脊点（FP32: 9.56 FLOP/B） | H100 SXM 脊点（FP32: 20.0 FLOP/B） | 瓶颈属性 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **FP64** | 8 B | $0.125\text{ FLOP/B}$ | 远低于脊点（$1.3\%$） | 远低于脊点（$0.6\%$） | 极端 HBM 带宽受限 |
| **FP32** | 4 B | **$0.25\text{ FLOP/B}$** | 远低于脊点（$2.6\%$） | 远低于脊点（$1.25\%$） | **100% HBM 带宽受限** |
| **FP16 / BF16** | 2 B | $0.50\text{ FLOP/B}$ | 远低于脊点 | 远低于脊点 | 100% HBM 带宽受限 |
| **FP8** | 1 B | $1.00\text{ FLOP/B}$ | 远低于脊点 | 远低于脊点 | 100% HBM 带宽受限 |

在 NVIDIA H100 SXM（FP32 峰值 67 TFLOPS、HBM3 峰值带宽 $3350\text{ GB/s}$）上，FP32 归约的理论最高算力吞吐仅为：

$$P_{\text{attainable}} = \text{BW}_{\text{peak}} \times I_{\text{FP32}} = 3350\text{ GB/s} \times 0.25\text{ FLOP/B} = 837.5\text{ GFLOPS}$$

这仅仅相当于 GPU FP32 峰值算力的 $1.25\%$！因此，**衡量归约内核优劣的唯一核心指标不是 FLOPS，而是有效显存带宽（Achieved Bandwidth）及其占峰值 HBM 带宽的百分比**：

$$\text{BW}_{\text{achieved}} = \frac{(N + 1) \cdot \text{sizeof}(T)}{t_{\text{kernel}}}, \qquad \eta_{\text{BW}} = \frac{\text{BW}_{\text{achieved}}}{\text{BW}_{\text{HBM,peak}}} \times 100\%$$

<div class="callout" markdown="1">
**核心硬件工程直觉**：因为归约的算术强度仅为 $0.25\text{ FLOP/B}$（FP32），任何额外增加全局内存读写次数的设计（例如 `simple_reduce.cu` 在全局内存中反复原地读写 $\log_2 N$ 轮）都会将有效带宽按倍数腰斩；反之，所有优化手段（合并访存、共享内存复用、加载即归约、线程粗化、`float4` 向量化、Warp Shuffle）的最终目标只有一个——**让每个输入字节只穿越 HBM 总线一次，并保持足够多的在途内存请求（In-Flight Memory Requests）以彻底打满 HBM 控制器流水线**。
</div>

---

## 2. 六阶段演进天梯：从朴素全局归约到现代 Warp Shuffle 与多流流水线

下表将第 9 讲的 6 个 CUDA 阶段与现代生产级 Warp Shuffle 归约统一纳入同一演进坐标系，对比每一代内核在分支分歧、全局访存、SMEM Bank 冲突、同步屏障与 HBM 带宽利用率上的本质跃迁：

| 演化阶段 | 对应实现 / 源码 | 活跃线程与寻址模式 | Warp 控制分歧 | 全局内存事务特征 | SMEM Bank 冲突 | 块内同步次数（`BLOCK=1024`） | 典型 HBM 带宽效率 $\eta_{\text{BW}}$（大 $N$） |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: |
| **1. 交错寻址** | `simple_reduce.cu` | `i = 2*t; if (t % s == 0)`（或 `t % (2s) == 0`） | **极严重**：全部 32 个 Warp 从第 2 轮起持续分歧至最后 | **非合并**且 $\log_2 N$ 轮反复写回全局内存 | 若直接搬入 SMEM 并压缩索引会触发 **2/4/.../32 路 Bank 冲突** | 11 次 `__syncthreads` | $< 5\%$ |
| **2. 顺序寻址** | `control_divergence_reduce.cu` | `i = t; stride = blockDim.x; stride /= 2; if (t < stride)` | **显著消除**：`stride >= 32` 时整 Warp 退场，仅最后 5 轮在 Warp 0 内分歧 | **100% 合并**，但仍需 $\log_2 N$ 轮全局内存读写 | **0 Bank 冲突**（连续线程映射到连续 Bank） | 11 次 `__syncthreads` | $10\% - 20\%$ |
| **3. 共享内存 + 首次加载归约** | `shared_reduce.cu` / `segment_reduce.cu` | `input_s[t] = input[i] + input[i + BLOCK_DIM]` | 仅 Warp 0 最后 5 轮分歧 | **单次合并读取** + 块级单次 `atomicAdd` | **0 Bank 冲突** | 10 次 `__syncthreads` | $35\% - 55\%$ |
| **4. 线程粗化 + Grid-Stride** | `reduce_coarsening.cu` + `float4` 向量化 | 每线程在寄存器中按 `gridDim.x * blockDim.x` 步长累加多块瓦片 | 仅尾部块内归约存在少量分歧 | **128-bit `LDG.E.128` 向量化合并读**，块数与原子争用大幅缩减 | **0 Bank 冲突** | 每块 10 次（总块数下降 $C\times$） | $70\% - 85\%$ |
| **5. Warp Shuffle / `redux.sync`** | 现代生产核（CUB / PyTorch ATen / Triton） | 块内先用 `__shfl_down_sync` 寄存器直连归约，SMEM 仅存 32 个 Warp 和 | 最后 5 轮**无需共享内存与 `__syncthreads()`** | 128-bit 向量化满带宽流式读取 | **0 Bank 冲突**（SMEM 用量从 4 KB 降至 **128 B**） | **仅 1 次 `__syncthreads()`** | **$85\% - 93\%$** |
| **6. 多流 / 多卡重叠** | `multistream-reduce.cu`（修正分片与页锁定内存） | `cudaMallocHost` + 分片 `cudaMemcpyAsync` + 多流/多设备并行 | 同上 | 隐藏 PCIe H2D/D2H 延迟，聚合多卡 HBM 总带宽 | 同上 | 同上 | 逼近 $K \times \eta_{\text{BW}}$ 或 PCIe 线速 |

---

## 3. 硬件级图解：交错寻址 vs 顺序寻址（活跃通道与 SMEM Bank 冲突）

为什么仅仅把 `for (s = 1; s <= blockDim.x; s *= 2)` 改写为 `for (s = blockDim.x; s >= 1; s /= 2)`，就能同时消灭 **Warp 控制分歧** 与 **Shared Memory Bank 冲突**？以下用硬件通道视角完整展开。

### 3.1 两种寻址树的 Warp 活跃通道（Active Lanes）对比

为便于清晰展示，考虑 8 线程（假设微型硬件 Warp 宽度为 4，共 Warp 0 = `{t0..t3}`、Warp 1 = `{t4..t7}`）归约 16 个元素；在真实 NVIDIA GPU 上将宽度等比放大至 32 线程/Warp 即可完全同构：

```text
================================================================================
方案 A：交错寻址（Interleaved Addressing, simple_reduce.cu）
索引：i = 2 * t；条件：t % stride == 0；步长：stride = 1 -> 2 -> 4 -> 8
================================================================================
         |------- Warp 0 (t0..t3) -------|------- Warp 1 (t4..t7) -------|
Thread   |  t0     t1     t2     t3      |  t4     t5     t6     t7      | 活跃 Warp 数
---------+-------------------------------+-------------------------------+-------------
stride=1 | [0+1]  [2+3]  [4+5]  [6+7]    | [8+9] [10+11][12+13][14+15]   | 2/2 (无分歧, 但步长=2非合并)
stride=2 | [0+2]   --    [4+6]   --      | [8+10]  --   [12+14]  --      | 2/2 (两 Warp 均 50% 分歧!)
stride=4 | [0+4]   --     --     --      | [8+12]  --     --     --      | 2/2 (两 Warp 均 75% 分歧!)
stride=8 | [0+8]   --     --     --      |  --     --     --     --      | 1/2 (Warp 0 仍 75% 分歧!)

================================================================================
方案 B：收敛式顺序寻址（Sequential Addressing, control_divergence_reduce.cu）
索引：i = t；条件：t < stride；步长：stride = 8 -> 4 -> 2 -> 1
================================================================================
         |------- Warp 0 (t0..t3) -------|------- Warp 1 (t4..t7) -------|
Thread   |  t0     t1     t2     t3      |  t4     t5     t6     t7      | 活跃 Warp 数
---------+-------------------------------+-------------------------------+-------------
stride=8 | [0+8]  [1+9]  [2+10] [3+11]   | [4+12] [5+13] [6+14] [7+15]   | 2/2 (0 分歧, 100% 合并读)
stride=4 | [0+4]  [1+5]  [2+6]  [3+7]    |  --     --     --     --      | 1/2 (Warp 1 整组跳过, 0 分歧!)
stride=2 | [0+2]  [1+3]   --     --      |  --     --     --     --      | 1/2 (仅 Warp 0 开始分歧)
stride=1 | [0+1]   --     --     --      |  --     --     --     --      | 1/2 (仅 Warp 0 分歧)
```

### 3.2 为什么交错寻址在 Shared Memory 中会触发严重 Bank 冲突，而顺序寻址是 0 冲突？

NVIDIA GPU 的 Shared Memory 划分为 **32 个独立的 4 字节宽 Bank**。对于 `float input_s[]` 数组，元素 `input_s[k]` 所在的 Bank 编号为：

$$\text{Bank}(k) = k \bmod 32$$

在同一个时钟周期内，如果同一 Warp 的不同线程访问**同一个 Bank 中的不同地址**，硬件必须将这些请求串行化为 $M$ 次事务（即 $M$-way Bank Conflict）。

1. **交错寻址（若为了消除分支分歧，按 Mark Harris 经典第 2 版写法将活跃线程映射为 `int idx = 2 * stride * t;` 写入 SMEM）**：
   - 当 `stride = 1` 时，线程 $t \in [0, 31]$ 访问 `input_s[2t]`。其 Bank 编号为 $(2t) \bmod 32$：
     - 线程 `t = 0` 访问 `input_s[0]`（**Bank 0**），线程 `t = 16` 访问 `input_s[32]`（**Bank 0**）！
     - 线程 `t = 1` 访问 `input_s[2]`（**Bank 2**），线程 `t = 17` 访问 `input_s[34]`（**Bank 2**）！
     - 奇数 Bank 全部闲置，偶数 Bank 全部发生 **2-way Bank Conflict**。
   - 当 `stride = 2` 时，线程 $t$ 访问 `input_s[4t]`，$\gcd(4, 32) = 4 \implies$ **4-way Bank Conflict**！
   - 当 `stride = 16` 时，线程 $t$ 访问 `input_s[32t]`，全部 32 个线程同时撞击 **Bank 0** $\implies$ 灾难性的 **32-way Bank Conflict**（Shared Memory 带宽跌至 $1/32$）！

```text
[Bank 映射对比：Warp 0 (t0..t31) 读取 Shared Memory]

交错寻址 idx = 2*s*t (以 s=1 为例):
  t0  -> input_s[0]  (Bank  0)  <--┐ 2-way Conflict!
  t16 -> input_s[32] (Bank  0)  <--┘
  t1  -> input_s[2]  (Bank  2)  <--┐ 2-way Conflict!
  t17 -> input_s[34] (Bank  2)  <--┘
  ... (所有奇数 Bank 1,3,5,...,31 全部空转！)

顺序寻址 input_s[t] += input_s[t + stride] (任意 stride):
  读操作 1: t0..t31 -> input_s[0..31]                -> Bank 0..31 (一对一满射, 0 Conflict!)
  读操作 2: t0..t31 -> input_s[stride .. stride+31]  -> Bank (stride+t) mod 32 (循环移位满射, 0 Conflict!)
  写操作  : t0..t31 -> input_s[0..31]                -> Bank 0..31 (一对一满射, 0 Conflict!)
```

由于 $f(t) = (t + \text{stride}) \bmod 32$ 对任意整数 `stride` 都是 $\{0, 1, \dots, 31\}$ 上的**双射（Bijection）**，顺序寻址在所有轮次中都严格保证 **0-way Shared Memory Bank Conflict**。

---

## 4. 跨越最后 5 轮瓶颈：现代生产级 Warp Shuffle + `float4` 归约内核

第 9 讲的 `reduce_coarsening.cu` 已经引入了寄存器级粗化，但在块内归约阶段仍然存在两处开销：
1. 即使在仅剩单个 Warp（`stride <= 16`）的最后 5 轮中，仍然在读写 Shared Memory 并执行了 5 次多余的 `__syncthreads()`；
2. 每次全局内存加载仅读取 1 个 32-bit `float`（`LDG.E`），未利用 128-bit 向量化加载指令（`LDG.E.128` via `float4`）减少指令发射压力。

现代 NVIDIA GPU（Kepler 及以后架构）提供了 **Warp Shuffle 指令** `__shfl_down_sync(mask, val, delta)`，允许同一个 Warp 内的 32 个线程**直接通过 SM 内部互连网络交换寄存器数据，完全绕过 Shared Memory 且无需 `__syncthreads()`**。在 Hopper（SM90）及以上架构中，硬件甚至新增了单周期 Warp 级规约指令 `redux.sync.add.s32`（整数）以进一步压缩延迟。

下面给出从 `reduce_coarsening.cu` 升级到 **~90% HBM 带宽利用率**的现代生产级 CUDA 归约内核：

```cpp
#include <cuda_runtime.h>

// 1. Warp 级寄存器直连归约：零 SMEM 访问、零 __syncthreads()
__device__ __forceinline__ float warpReduceSum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

// 2. 块级归约：每个 Warp 内部先 Shuffle，SMEM 仅需 32 个 float (128 Bytes)
__device__ __forceinline__ float blockReduceSum(float val) {
    static __shared__ float warp_sums[32];  // 最多 1024 / 32 = 32 个 Warp
    int lane = threadIdx.x & 31;            // threadIdx.x % 32
    int wid  = threadIdx.x >> 5;            // threadIdx.x / 32

    val = warpReduceSum(val);               // 第一级：32 个 Warp 各自内部寄存器归约
    if (lane == 0) {
        warp_sums[wid] = val;               // 仅每个 Warp 的 lane 0 写入 SMEM
    }
    __syncthreads();                        // 整块归约全过程唯一一次屏障！

    // 第二级：仅由 Warp 0 读取各 Warp 的部分和并再次执行 Warp Shuffle
    int num_warps = (blockDim.x + 31) >> 5;
    val = (threadIdx.x < num_warps) ? warp_sums[lane] : 0.0f;
    if (wid == 0) {
        val = warpReduceSum(val);
    }
    return val;
}

// 3. Grid-Stride 线程粗化 + float4 128-bit 向量化归约核函数
__global__ void VectorizedWarpReduceKernel(const float* __restrict__ input,
                                           float* __restrict__ output,
                                           int n) {
    float sum = 0.0f;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;

    // 向量化主循环：每条指令读取 4 个 float (16 Bytes, LDG.E.128)
    int n_vec = n >> 2;  // n / 4
    const float4* vec_in = reinterpret_cast<const float4*>(input);
    for (int i = tid; i < n_vec; i += stride) {
        float4 v = vec_in[i];
        sum += (v.x + v.y) + (v.z + v.w);
    }

    // 处理非 4 对齐的尾部标量元素
    int tail_start = n_vec << 2;
    for (int i = tail_start + tid; i < n; i += stride) {
        sum += input[i];
    }

    sum = blockReduceSum(sum);

    if (threadIdx.x == 0) {
        atomicAdd(output, sum);
    }
}
```

<div class="callout" markdown="1">
**为什么 Grid-Stride Loop 优于固定 `COARSE_FACTOR`？**
在 `reduce_coarsening.cu` 中，如果把 `COARSE_FACTOR` 静态写死为 `64`，当处理小张量时 `numBlocks` 可能骤降至低于 GPU 的 SM 数量（如 H100 有 132 个 SM），造成严重 SM 欠饱和。而 **Grid-Stride Loop** 将“启动块数”与“数据规模”彻底解耦：启动配置固定为 `numBlocks = min(max_needed, num_SMs * 4)`（例如在 H100 上启动 528 个 Block），既保证了所有 SM 满载隐藏 HBM 延迟，又将全局 `atomicAdd` 次数严格锁死在常量级（528 次），无论 $N$ 是 $10^6$ 还是 $10^9$！
</div>

---

## 5. 数值学深度剖析：浮点非结合律、误差上界与 GPU 确定性

第 9 讲专门花费三个脚本（`accuracy.py`、`nondeterminism.py`、`sensitivity.py`）强调数值问题，这在生产级大模型训练中至关重要：一次看似微不足道的浮点舍入差异，经过百层 Transformer 残差累加和数万步 AdamW 迭代后，可能引发训练发散或复现失败。

### 5.1 串行累加 vs 树形归约 vs Kahan 补偿求和的严格误差上界推导

设 IEEE 754 浮点格式的**单位舍入误差（Unit Roundoff）**为 $u = \frac{1}{2}\epsilon_{\text{mach}}$（即 FP16 为 $u = 2^{-11} \approx 4.88 \times 10^{-4}$，BF16 为 $u = 2^{-8} \approx 3.91 \times 10^{-3}$，FP32 为 $u = 2^{-24} \approx 5.96 \times 10^{-8}$，FP64 为 $u = 2^{-53} \approx 1.11 \times 10^{-16}$）。在无溢出/下溢的标准浮点模型下，单次加法满足：

$$\text{fl}(a + b) = (a + b)(1 + \delta), \qquad |\delta| \le u$$

根据 Nicholas Higham（*Accuracy and Stability of Numerical Algorithms*）的经典前向误差分析，三种求和算法的绝对误差上界 $|\hat{S}_N - S_N|$ 存在数量级差异：

1. **串行从左到右累加（Naive Sequential Sum）**：
   元素 $x_1, x_2$ 经历了 $N - 1$ 次连乘舍入因子 $(1 + \delta_k)$，其余 $x_k$ 经历 $N - k + 1$ 次。一阶展开得最坏情况误差上界：
   $$|\hat{S}_{\text{seq}} - S_N| \le \gamma_{N-1} \sum_{i=1}^{N} |x_i| \approx (N - 1) u \sum_{i=1}^{N} |x_i| = O(N \cdot \epsilon_{\text{mach}})$$
   其中 $\gamma_k = \frac{ku}{1 - ku}$。在零均值随机舍入假设下，均方根（RMS）误差按 $O(\sqrt{N}\cdot \epsilon_{\text{mach}})$ 增长。当 $N = 10^7$ 且使用 FP16（$u \approx 5 \times 10^{-4}$）时，串行累加的相对误差可达 $100\%$ 以上（彻底崩溃）。

2. **两两配对树形归约（Pairwise / Binary-Tree Reduction — GPU 天然结构！）**：
   在深度为 $h = \lceil \log_2 N \rceil$ 的平衡二叉树中，**每一个输入元素 $x_i$ 从叶子节点走到根节点最多只参与 $h = \lceil \log_2 N \rceil$ 次浮点加法**！因此每个元素累积的舍入因子连乘长度仅为 $\lceil \log_2 N \rceil$，而非 $N - 1$：
   $$|\hat{S}_{\text{tree}} - S_N| \le \gamma_{\lceil \log_2 N \rceil} \sum_{i=1}^{N} |x_i| \approx \lceil \log_2 N \rceil \cdot u \sum_{i=1}^{N} |x_i| = O(\log_2 N \cdot \epsilon_{\text{mach}})$$
   随机舍入下的 RMS 误差仅为 $O(\sqrt{\log_2 N} \cdot \epsilon_{\text{mach}})$。以 $N = 2^{20} \approx 10^6$ 为例，最坏误差系数从 $10^6$ 骤降为 **$20$**——这正是 GPU 并行归约相比 CPU 朴素 `for` 循环的一个意外红利：**树形归约不仅更快，而且数值精度天然高出数个数量级**！

3. **Kahan 补偿求和（Kahan Compensated Summation）**：
   通过维护一个低位截断误差补偿变量 `c` 来捕获每次大数加小数时丢失的尾数低位：
   ```cpp
   float sum = 0.0f;
   float c = 0.0f;  // 运行时丢失的低位补偿值
   for (int i = 0; i < n; ++i) {
       float y = input[i] - c;    // 将上次丢失的低位补偿回当前元素
       float t = sum + y;         // 大数 + 小数，y 的低位被截断
       c = (t - sum) - y;         // 精确还原出本次被截断的负误差
       sum = t;
   }
   ```
   其严格最坏误差上界为：
   $$|\hat{S}_{\text{Kahan}} - S_N| \le \big(2u + O(N u^2)\big) \sum_{i=1}^{N} |x_i|$$
   只要 $N u \ll 1$（例如在 FP32 中 $N \ll 1.6 \times 10^7$），误差上界基本恒定为 $2u \approx O(\epsilon_{\text{mach}})$，**与归约长度 $N$ 无关**！

| 累加策略 | 最坏情况误差上界 | 预期 RMS 误差 | 每元素算术指令 | 适用场景与工程权衡 |
| :--- | :---: | :---: | :---: | :--- |
| FP16 串行累加 | $O(N \cdot 2^{-11})$ | $O(\sqrt{N} \cdot 2^{-11})$ | 1 FLOP | **禁止用于深度学习归约**（极易发生 `accuracy.py` 吞噬与溢出） |
| FP32 串行累加 | $O(N \cdot 2^{-24})$ | $O(\sqrt{N} \cdot 2^{-24})$ | 1 FLOP | CPU 基准实现；大 $N$ 时精度不如 GPU 树形归约 |
| **FP32 树形归约（GPU 标准）** | **$O(\log_2 N \cdot 2^{-24})$** | **$O(\sqrt{\log_2 N} \cdot 2^{-24})$** | **1 FLOP** | **PyTorch / cuBLAS / Triton 主力方案**：精度高、零额外指令、满带宽 |
| FP32 Kahan 补偿求和 | $O(2^{-23} + N \cdot 2^{-48})$ | $O(2^{-24})$ | 4 FLOPs（串行依赖链） | 极端病态条件数科学计算；**严禁开启 `--use_fast_math`**（编译器会把 `(t - sum) - y` 代数化简为 `0` 导致算法失效） |
| FP64 累加 | $O(\log_2 N \cdot 2^{-53})$ | $O(\sqrt{\log_2 N} \cdot 2^{-53})$ | 1 FP64 FLOP | 高精度验证；消费级 GPU 上 FP64 吞吐极低，但对带宽受限归约仍可隐藏部分算力延迟 |

### 5.2 为什么 `atomicAdd` 会导致非确定性？如何实现严格确定性归约？

在 `segment_reduce.cu` 与 `reduce_coarsening.cu` 中，每个线程块完成块内归约后执行：

```cpp
if (t == 0) {
    atomicAdd(output, input_s[0]);
}
```

尽管每个 Block 内部的二分树拓扑完全固定（因此单个 Block 产出的局部和 $B_0, B_1, \dots, B_{M-1}$ 是确定性的），但 **GigaThread Engine 将 Block 派发到各 SM 的时序以及内存控制器处理各 Block `atomicAdd` 请求的仲裁顺序在每次运行时都可能发生微小漂移**。

- 第 1 次运行实际计算的顺序可能是：$(((B_0 + B_3) + B_1) + B_2)$；
- 第 2 次运行实际计算的顺序可能是：$(((B_2 + B_0) + B_3) + B_1)$。

结合 `nondeterminism.py` 的结论——浮点加法不满足结合律——这两种归约顺序在最低有效位（甚至在存在大数正负抵消时在高位）上会产生**按位不相等（Non-Bit-Identical）的结果**。

**工业级确定性归约解决方案**：

1. **两趟固定顺序归约（Deterministic Two-Pass Reduction）**：
   - **Pass 1**：启动 $M$ 个 Block，第 `b` 个 Block 将其局部和写入**固定下标** `partial[blockIdx.x] = block_sum;`（完全不使用 `atomicAdd`！）。
   - **Pass 2**：启动 **1 个 Block**，按固定下标顺序归约长度为 $M$ 的 `partial[0 .. M-1]`。
   - 由于两趟的所有加法括号树拓扑在每次运行时 100% 静态固定，结果严格按位可复现，且额外代价仅为一小段 $4M$ 字节的 L2 驻留写入与一次微秒级单块核函数启动。
2. **PyTorch 中的确定性控制接口**：
   ```python
   import torch
   torch.use_deterministic_algorithms(True)
   ```
   开启该开关后，PyTorch ATen 后端与 CUB 库（`cub::DeviceReduce::Sum`）会自动避开依赖 `atomicAdd` 非确定顺序的内核路径，转而调度基于固定归约树拓扑的确定性实现（对于某些尚未提供确定性 CUDA 核的算子，则会直接抛出 `RuntimeError` 提醒开发者）。

<div class="callout" markdown="1">
**工程权衡提示**：切勿误以为开启 `torch.use_deterministic_algorithms(True)` 就一定意味着“准确度更高”。确定性保证的是**同硬件同输入下两次运行按位一致**，而数值准确度由**累加精度（FP32/FP64）与树形深度（$O(\log_2 N)$）**决定。同时，跨不同 GPU 架构或不同 CUDA/cuBLAS 版本间，即便开启确定性标志，由于分块尺寸（`BLOCK_DIM`）或张量核指令差异，归约括号拓扑仍可能改变，因此跨设备回归测试应使用相对/绝对容差（`torch.allclose(rtol, atol)`）而非严格按位相等。
</div>

---

## 6. 深度推导与自测实战题

{% details 练习 1：定量审计交错寻址 vs 顺序寻址的 Warp 分歧率与 SMEM Bank 冲突次数 %}

**题目**：设线程块大小 `BLOCK_DIM = 1024`（32 个 Warp），对长度为 2048 的 `float` 数组执行单块归约。

1. 在 `simple_reduce.cu` 的交错寻址方案（`if (threadIdx.x % stride == 0)`，`stride = 1, 2, 4, ..., 1024`）中，共有多少轮迭代存在 Warp 内控制分歧？在 `stride = 32` 这一轮，活跃 Warp 数和单 Warp 通道利用率（Active Lane Efficiency）分别是多少？
2. 在 `control_divergence_reduce.cu` 的顺序寻址方案（`if (threadIdx.x < stride)`，`stride = 1024, 512, ..., 1`）中，共有多少轮存在 Warp 内控制分歧？在 `stride = 32` 这一轮，活跃 Warp 数和单 Warp 通道利用率分别是多少？
3. 若将交错寻址改为共享内存压缩索引版本 `int idx = 2 * stride * threadIdx.x; input_s[idx] += input_s[idx + stride];`，计算在 `stride = 1, 2, 4, 8, 16` 时读 `input_s[idx]` 分别触发多少路（$M$-way）Shared Memory Bank 冲突？

---

**完整解答**：

1. **交错寻址（`simple_reduce.cu`）**：
   - 迭代共 11 轮：`stride = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024`。
   - 仅第 1 轮（`stride = 1`）满足所有线程 `threadIdx.x % 1 == 0`，无分歧；从 `stride = 2` 到 `stride = 1024` 的**全部 10 轮**均存在 Warp 内分歧！
   - 当 `stride = 32` 时，满足 `threadIdx.x % 32 == 0` 的线程为 `0, 32, 64, ..., 992`——恰好每个 Warp 的 Lane 0 活跃、Lane 1..31 全部空转。因此：
     - **活跃 Warp 数 = 32 个**（无一 Warp 提前退场）；
     - **单 Warp 通道利用率 = $1/32 = 3.125\%$**。
   - （注意：从 `stride = 64` 起部分 Warp 彻底静默，例如 `stride = 64` 时有 16 个 Warp 各自 1/32 活跃，但依然保持严重分歧。）

2. **顺序寻址（`control_divergence_reduce.cu`）**：
   - `stride = 1024, 512, 256, 128, 64, 32` 共 6 轮均为 32 的整数倍，活跃线程区间 $[0, \text{stride})$ 精确对齐整 Warp 边界，因此**这 6 轮的 Warp 内控制分歧均为 0**！
   - 仅在最后 **5 轮**（`stride = 16, 8, 4, 2, 1`）中，仅存的 Warp 0 内部出现分歧。
   - 当 `stride = 32` 时，活跃线程为 `0..31`，全部集中在 Warp 0：
     - **活跃 Warp 数 = 1 个**（其余 31 个 Warp 跳过分支，零算术指令发射）；
     - **Warp 0 通道利用率 = $32/32 = 100\%$**！

3. **共享内存交错索引的 Bank 冲突路数**：
   - 同一 Warp 内相邻线程 $t$ 的元素偏移步长为 $\Delta = 2 \cdot \text{stride}$。
   - 32-bank 架构下，等步长访问 `input_s[k_0 + t * Δ]` 的冲突路数公式为：
     $$M = \gcd(\Delta, 32) = \gcd(2 \cdot \text{stride}, 32)$$
   - 代入各轮步长：
     - `stride = 1` ($\Delta = 2$)：$\gcd(2, 32) = 2 \implies$ **2-way Bank Conflict**；
     - `stride = 2` ($\Delta = 4$)：$\gcd(4, 32) = 4 \implies$ **4-way Bank Conflict**；
     - `stride = 4` ($\Delta = 8$)：$\gcd(8, 32) = 8 \implies$ **8-way Bank Conflict**；
     - `stride = 8` ($\Delta = 16$)：$\gcd(16, 32) = 16 \implies$ **16-way Bank Conflict**；
     - `stride = 16` ($\Delta = 32$)：$\gcd(32, 32) = 32 \implies$ **32-way Bank Conflict**（所有 32 个线程同时访问 Bank 0）。
   - 反观顺序寻址，步长恒为 $\Delta = 1$，$\gcd(1, 32) = 1$，全程严格 **0 Bank Conflict**。

{% enddetails %}

{% details 练习 2：H100 SXM 上的归约 Roofline 带宽利用率实测计算与 `float4` 收益分析 %}

**题目**：在 NVIDIA H100 SXM（HBM3 峰值带宽 $3350\text{ GB/s}$，SM 数量 $132$）上对长度为 $N = 2^{28}$（$268{,}435{,}456$ 个 FP32 元素，约 $1.074\text{ GB}$）的数组求和。

1. 计算该归约任务的理论最短执行时间 $t_{\min}$（假设 100% 打满峰值 HBM 带宽）。
2. 若分别测得 `segment_reduce.cu` 耗时 $0.78\text{ ms}$，而改进后的 `VectorizedWarpReduceKernel`（Grid-Stride + `float4` + Warp Shuffle）耗时 $0.36\text{ ms}$，分别求两者的有效带宽 $\text{BW}_{\text{achieved}}$ 与带宽效率 $\eta_{\text{BW}}$。
3. 为什么在 $N = 2^{28}$ 时 `segment_reduce.cu` 的 `atomicAdd` 开销不可忽略，而 Grid-Stride 版本彻底消除了该瓶颈？

---

**完整解答**：

1. **理论最短执行时间**：
   - 总读写字节数：$Q_{\min} = (2^{28} + 1) \times 4\text{ B} \approx 1{,}073{,}741{,}828\text{ B} \approx 1.07374\text{ GB}$（按 SI $10^9\text{ B/GB}$ 与厂商带宽口径一致）。
   - 理论时间下界：
     $$t_{\min} = \frac{1.07374\text{ GB}}{3350\text{ GB/s}} \approx 0.3205\text{ ms}\;(320.5\;\mu\text{s})$$

2. **两版内核的有效带宽与效率**：
   - `segment_reduce.cu`（$t = 0.78\text{ ms}$）：
     $$\text{BW}_1 = \frac{1.07374\text{ GB}}{0.78 \times 10^{-3}\text{ s}} \approx 1376.6\text{ GB/s}, \qquad \eta_1 = \frac{1376.6}{3350} \approx 41.1\%$$
   - `VectorizedWarpReduceKernel`（$t = 0.36\text{ ms}$）：
     $$\text{BW}_2 = \frac{1.07374\text{ GB}}{0.36 \times 10^{-3}\text{ s}} \approx 2982.6\text{ GB/s}, \qquad \eta_2 = \frac{2982.6}{3350} \approx 89.0\%$$
   - 性能提升 $2.17\times$，达到真实硬件 HBM 控制器可触及的上限区间（约 $85\% - 92\%$，剩余 $\sim 10\%$ 来自 DRAM 刷新、ECC 与核函数启动/收尾尾部效应）。

3. **`atomicAdd` 争用与指令发射差距**：
   - 在 `segment_reduce.cu` 中，`numBlocks = 2^{28} / 1024 = 262{,}144` 个 Block！这不仅导致超过 26 万次针对**同一全局地址 `output`** 的 `atomicAdd` 在 L2 缓存同一分区上排起长队，而且每个 Block 只加载 1 个 `float` 后就有 512 个线程立刻闲置，并执行了 10 次 `__syncthreads()`。
   - 在 Grid-Stride + `float4` 版本中，仅启动 `132 * 4 = 528` 个 Block（每块 256 或 512 线程），全局 `atomicAdd` 次数从 **262,144 次暴降至 528 次**（缩减近 $500\times$）；同时每条 `LDG.E.128` 加载 16 字节，将访存指令发射数压缩为原来的 $1/4$，轻松打满 HBM3 带宽。

{% enddetails %}

{% details 练习 3：修复 `multistream-reduce.cu` 的三大生产缺陷并改造为两趟确定性归约 %}

**题目**：回顾上游文件 `upstream/lecture_009/multistream-reduce.cu` 中的三个缺陷（全量重复拷贝导致结果翻倍、可分页内存阻塞异步 DMA、默认流同步 `cudaMemset`），并结合第 5.2 节的确定性原理，写出：
1. 修复后的单机多卡分片异步流水线主机端调度核心逻辑（正确输出 `10000`）；
2. 单卡无 `atomicAdd` 的两趟按位确定性归约调用框架。

---

**完整解答**：

**1. 修复后的多卡分片异步流水线主机代码片段**：

```cpp
// 使用页锁定内存（Pinned Memory）以解锁真正的 H2D / D2H 异步 DMA 引擎重叠
float* h_input = nullptr;
cudaMallocHost(&h_input, bytes);
for (int i = 0; i < size; ++i) h_input[i] = 1.0f;

// 均匀切分各 GPU 负责的数据区间 [offset, offset + chunk_size)
int base_chunk = size / NUM_DEVICES;
int remainder  = size % NUM_DEVICES;

float* d_input[NUM_DEVICES];
float* d_output[NUM_DEVICES];
float* h_partial[NUM_DEVICES];
cudaStream_t streams[NUM_DEVICES];

for (int i = 0; i < NUM_DEVICES; ++i) {
    int chunk_size = base_chunk + (i < remainder ? 1 : 0);
    int offset     = i * base_chunk + (i < remainder ? i : remainder);
    size_t chunk_bytes = static_cast<size_t>(chunk_size) * sizeof(float);

    cudaSetDevice(i);
    cudaStreamCreate(&streams[i]);
    cudaMalloc(&d_input[i], chunk_bytes);
    cudaMalloc(&d_output[i], sizeof(float));
    cudaMallocHost(&h_partial[i], sizeof(float));

    // 全程在非默认流 streams[i] 中异步入队，避免默认流隐式同步
    cudaMemsetAsync(d_output[i], 0, sizeof(float), streams[i]);
    cudaMemcpyAsync(d_input[i], h_input + offset, chunk_bytes,
                    cudaMemcpyHostToDevice, streams[i]);

    int numBlocks = (chunk_size + BLOCK_DIM * COARSE_FACTOR - 1) / (BLOCK_DIM * COARSE_FACTOR);
    CoarsenedReduction<<<numBlocks, BLOCK_DIM, 0, streams[i]>>>(
        d_input[i], d_output[i], chunk_size);

    cudaMemcpyAsync(h_partial[i], d_output[i], sizeof(float),
                    cudaMemcpyDeviceToHost, streams[i]);
}

float final_sum = 0.0f;
for (int i = 0; i < NUM_DEVICES; ++i) {
    cudaSetDevice(i);
    cudaStreamSynchronize(streams[i]);
    final_sum += *h_partial[i];  // 严格按设备编号 0, 1, ..., NUM_DEVICES-1 确定性聚合
}
// 此时 final_sum == 10000.0f，且两张卡的 H2D/Compute/D2H 真正并行重叠
```

**2. 单卡两趟按位确定性归约（消除 `atomicAdd` 非确定性）**：

```cpp
// 将核函数末尾的 atomicAdd(output, sum) 替换为按块下标确定性写入：
// if (threadIdx.x == 0) { block_partials[blockIdx.x] = sum; }

// Pass 1: 启动 numBlocks 个块，将每个块的局部和写入 d_partials[0 .. numBlocks-1]
DeterministicReducePass<<<numBlocks, BLOCK_DIM>>>(d_input, d_partials, n);

// Pass 2: 仅启动 1 个块，按固定索引顺序将 d_partials[0 .. numBlocks-1] 归约为单个标量 d_output[0]
DeterministicReducePass<<<1, BLOCK_DIM>>>(d_partials, d_output, numBlocks);
```

该两趟架构中，无论 SM 调度各 Block 完成 Pass 1 的先后次序如何变化，`d_partials[b]` 永远严格对应第 `b` 个分块的确定性结果，随后 Pass 2 按固定的树形拓扑聚合 `d_partials[0 .. numBlocks-1]`，从而保证跨次运行 100% 按位一致。

{% enddetails %}
