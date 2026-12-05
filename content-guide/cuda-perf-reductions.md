---
title: CUDA 性能优化清单与归约算子（L8–L9）· 交互精学版
---

本精学指南覆盖 GPU MODE **Lecture 8（CUDA Performance Checklist）** 与 **Lecture 9（Parallel Reductions & Numerical Non-determinism）**。我们将把散落的 CUDA 调优技巧收敛为一套**可量化推导的硬件第一性原理**——从 32 字节 Cache Sector 与 Shared Memory Bank 模运算，到 Little's Law 与 H100 SM 资源不等式，再到 Brent 定理指导下的七步并行归约演进与 IEEE 754 误差界分析。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">内存子系统优化</div>
    <p>32B Sector 合并访存、AoS→SoA、`float4` 向量化加载，以及共享内存 Tiling 与 `+1` Padding 消除 32-way Bank Conflict。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">延迟隐藏与 SM 占用率</div>
    <p>用 Little's Law 精确计算 H100 单 SM 在途字节需求，结合交互计算器定位线程/寄存器/SMEM 四重资源瓶颈。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">并行归约七步演进</div>
    <p>以 Brent 定理为理论标尺，逐步消除分支发散、全局写回与原子竞争，最终收敛到 Grid-Stride + <code>__shfl_down_sync</code>。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">浮点非结合性与确定性</div>
    <p>推导 FP16/FP32 ULP 与舍入误差界，解释 GPU <code>atomicAdd</code> 非确定性根源，掌握 Kahan 补偿求和与两阶段确定性归约。</p>
  </div>
</div>

---

## 一、Lecture 8：系统化 CUDA 性能诊断清单

在打开 Nsight Compute（`nvcc -o benchmark file.cu && ncu benchmark`）后，所有针对 CUDA 核函数的微架构调优都围绕两个核心物理事实展开：**（1）最小化片外 HBM 搬运并打满有效扇区带宽；（2）在 SM 内部维持足够多的在途指令与 Warp 以隐藏数百周期的访存延迟。**

### <span class="step-badge">Step 1</span> 内存合并（Memory Coalescing）与 32B Sector 事务推导

GPU 并非按单个线程向 DRAM 发起 4 字节请求，而是由 **Warp（32 线程）** 在 LSU（Load/Store Unit）处合并地址后，按 **32 字节扇区（Sector）** 粒度向 L1/L2/HBM 发出请求。

<div markdown="1" class="formula-card">
<p class="box-label">微架构推导 · 跨步访存的有效带宽效率</p>

设一个 Warp（32 线程）读取 32-bit `float`（4B）数组，线程 $t \in [0, 31]$ 访问地址 $\text{base} + 4 \cdot s \cdot t$（步长为 $s$，假设 `base` 128B 对齐）。每个 32B Sector 容纳 $32 / 4 = 8$ 个连续 `float`：

1. **步长 $s = 1$（合并访问，`coalesce.cu` 中 `copyDataCoalesced`）**：32 个线程落入 $4$ 个连续 32B Sector（正好 1 条 128B Cache Line），搬运 $4 \times 32 = 128\text{ B}$，有效载荷 $128\text{ B}$，**有效带宽效率 $= 100\%$**。
2. **步长 $s = 2$（`coalesce.cu` 中 `copyDataNonCoalesced`：`in[(index * 2) % n]`）**：每个 Sector 中仅有 4 个偶数位置被使用，32 线程跨越 $8$ 个 Sector（$256\text{ B}$），**有效带宽效率 $= 128 / 256 = 50\%$**。
3. **步长 $s = 4$（典型 AoS：`struct { float x, y, z, w; }` 仅读 `.x`）**：每个 Sector 仅取 2 个元素，跨越 $16$ 个 Sector（$512\text{ B}$），**有效带宽效率 $= 25\%$**。
4. **步长 $s \ge 8$（如大跨步列读取）**：每个线程独占 1 个 32B Sector，共发起 $32$ 个 Sector（$1024\text{ B}$），**有效带宽效率暴跌至 $128 / 1024 = 12.5\%$**。

通用有效带宽效率公式（$s$ 为 2 的幂且 $s \le 8$）：

$$\eta_{\text{coalesce}}(s) = \frac{128\text{ B}}{\min(32,\, 4s) \times 32\text{ B}} = \frac{1}{\min(8,\, s)}$$

</div>

<div class="compare-grid">
  <div markdown="1" class="compare-card">
  <h4>数据布局重构：AoS → SoA</h4>
  将 `struct Node { float x, y, z, w; } arr[N]` 改为 `struct Nodes { float *x, *y, *z, *w; }`。当核函数仅遍历 `x` 字段时，步长从 $s = 4$ 降为 $s = 1$，L2/HBM Sector 请求数直接缩减为 $1/4$。
  </div>
  <div markdown="1" class="compare-card">
  <h4>指令级合并：`float4` 向量化加载</h4>
  使用 `reinterpret_cast<const float4*>(in)[idx]` 触发单条 `LDG.E.128` 指令。单 Warp 一次搬运 $32 \times 16 = 512\text{ B}$（4 条 Cache Line），将访存指令发射数与地址计算指令数降至 $1/4$，显著缓解指令发射带宽（Issue Slot）瓶颈。
  </div>
</div>

---

### <span class="step-badge">Step 2</span> 共享内存分块（Tiling）与 Bank 冲突模运算

在 `upstream/lecture_008/tiling.cu` 中，`matrixMulSimple` 计算 $N \times N$ 矩阵乘时，每个输出元素独立读取一行 $A$ 和一列 $B$，总计全局内存读取 $2N^3$ 个 `float`（$8N^3\text{ B}$），而总计算量为 $2N^3\text{ FLOPs}$，算术强度仅 $0.25\text{ FLOP/B}$，被牢牢锁死在 Roofline 内存墙之下。

引入 `TILE_WIDTH` $= B$（`tiling.cu` 中 $B = 16$）的共享内存分块后：每个 $B \times B$ 输出块共需循环 $N/B$ 个阶段，每阶段仅从全局内存加载 $2B^2$ 个 `float` 供块内 $B^2$ 个线程复用 $B$ 次：

$$\text{Global Reads}_{\text{tiled}} = \left(\frac{N}{B}\right)^2 \cdot \frac{N}{B} \cdot 2B^2 = \frac{2N^3}{B}$$

全局内存访问流量严格下降 $B$ 倍，算术强度同步跃升 $B$ 倍至 $\frac{B}{4}\text{ FLOP/B}$。

<div markdown="1" class="formula-card">
<p class="box-label">数学推导 · 共享内存 32-Bank 冲突度数与 `+1` Padding 证明</p>

NVIDIA GPU 共享内存由 **32 个 4 字节宽度的存储体（Banks）** 交错组成。对于 `float` 数组（每元素 4B），索引 $k$ 对应的 Bank 编号为：

$$\text{Bank}(k) = k \bmod 32$$

假设同一 Warp 的 32 个线程 $t \in \{0, 1, \dots, 31\}$ 以元素步长 $s$ 访问不同地址 $k(t) = k_0 + t \cdot s$。两个线程 $t_1, t_2$ 发生 Bank 冲突的充要条件是：

$$(k_0 + t_1 s) \equiv (k_0 + t_2 s) \pmod{32} \iff (t_1 - t_2) s \equiv 0 \pmod{32}$$

由基础数论结论，模 32 同余方程的解集大小（即落入同一个 Bank 的冲突线程数，**N-way Bank Conflict 度数**）精确等于最大公约数：

$$N_{\text{conflict}}(s) = \gcd(s,\, 32)$$

- 当按列访问 `__shared__ float tile[32][32]` 时，列方向步长 $s = 32$，故 $N_{\text{conflict}}(32) = \gcd(32, 32) = \mathbf{32}$，触发最严重的 **32-way Bank Conflict**，共享内存访存被串行化为 32 个周期！
- 使用 **Padding 技巧** 声明 `__shared__ float tile[32][33]` 后，列步长变为 $s = 33$，因为 $\gcd(33, 32) = \mathbf{1}$，映射 $t \mapsto (k_0 + 33t) \bmod 32$ 构成 $\{0, \dots, 31\}$ 的双射——32 个线程恰好命中 32 个互不相同的 Bank，**零 Bank 冲突**！

</div>

---

### <span class="step-badge">Step 3</span> Little's Law 访存延迟隐藏推导

为什么 GPU 不像 CPU 那样堆砌数十 MB 的大容量 L1/L2 Cache，而是选择极高的线程并发度？答案由排队论中的 **Little's Law** 决定。

<div markdown="1" class="formula-card">
<p class="box-label">定量推导 · NVIDIA H100 SXM 满载带宽所需在途数据量</p>

Little's Law 指出，稳态流水线中的在途数据量等于吞吐率（带宽）与单次往返延迟的乘积：

$$\text{Bytes}_{\text{in-flight}} = \text{Bandwidth} \times \text{Latency}$$

代入 **NVIDIA H100 SXM5** 硬件参数（HBM3 峰值带宽 $BW = 3.35\text{ TB/s}$，SM 数量 $N_{\text{SM}} = 132$，Boost 频率 $f \approx 1.83\text{ GHz}$，HBM 往返延迟 $L \approx 550\text{ cycles} \approx 300\text{ ns}$）：

1. **全卡所需在途字节数**：
   $$\text{Bytes}_{\text{GPU}} = 3.35 \times 10^{12}\text{ B/s} \times 300 \times 10^{-9}\text{ s} \approx 1.005 \times 10^6\text{ B} \approx 981\text{ KiB}$$

2. **分摊到单个 SM 的在途字节数**：
   $$\text{Bytes}_{\text{SM}} = \frac{1.005 \times 10^6\text{ B}}{132} \approx 7{,}614\text{ B} \approx 7.44\text{ KiB}$$

3. **换算为每 SM 所需的活跃 Warp 数（TLP vs ILP）**：
   - 若每个活跃 Warp 在阻塞前仅发出 **1 条 `LDG.E.32`（128B/Warp）**：单个 SM 至少需要 $\lceil 7614 / 128 \rceil = \mathbf{60\text{ Warps}}$（接近 64 Warps 上限，即需要 **93.8% Occupancy** 才能打满带宽！）。
   - 若通过**线程粗化 + `float4` 向量化加载**，让每个 Warp 同时保持 **4 条 `LDG.E.128` 在途**（单 Warp 在途 $4 \times 512 = 2048\text{ B}$）：单个 SM 仅需 $\lceil 7614 / 2048 \rceil = \mathbf{4\text{ Warps}}$（仅需 **6.25% Occupancy**！）即可饱和 HBM3 总线。

</div>

<div markdown="1" class="intuition-box">
<p class="box-label">硬件机制结论 · 为什么 50% Occupancy 常常打败 100% Occupancy</p>

从 Little's Law 可以一眼看清 **TLP（线程级并行，高 Occupancy）** 与 **ILP（指令级并行，线程粗化 + 向量化）** 的严格互补关系：访存延迟隐藏取决于两者的**乘积**（`Active_Warps × In_Flight_Bytes_Per_Warp`）。当单线程使用更多寄存器展开循环、并发发射多条 `float4` 加载时，即使 Occupancy 降到 37.5%–50%，总在途字节数依然远超 $7.6\text{ KiB/SM}$，且避免了因强行压缩寄存器导致的 **Register Spilling（寄存器溢出到本地内存）**。

</div>

---

### <span class="step-badge">Step 4</span> H100 SM 占用率资源不等式与交互实验室

单个 SM 上能同时常驻的活跃 Thread Block 数量 $B_{\text{active}}$ 由四个硬件上限共同钳制。设每 Block 线程数为 $T$（对应 Warp 数 $W_{\text{block}} = \lceil T / 32 \rceil$），每线程寄存器用量为 $R$，每 Block 静态+动态共享内存为 $S$：

<div markdown="1" class="formula-card">
<p class="box-label">H100 SM 资源约束不等式（Compute Capability 9.0）</p>

$$B_{\text{active}} = \min\!\left(\left\lfloor \frac{2048}{T} \right\rfloor,\; 32,\; \left\lfloor \frac{65536}{R \cdot T} \right\rfloor,\; \left\lfloor \frac{228\text{ KiB}}{S} \right\rfloor\right)$$

最终理论占用率为活跃 Warp 数与硬件上限 64 Warps 之比：

$$\text{Occupancy} = \frac{B_{\text{active}} \cdot \lceil T / 32 \rceil}{64}$$

*(注：实际硬件按 Warp 粒度、每 256 个寄存器向上对齐分配寄存器，且单线程最大 $R \le 255$；当 $S = 0$ 时共享内存不构成限制，仅看前三项。在 `upstream/lecture_008/occupancy.cu` 中可通过 `cudaOccupancyMaxPotentialBlockSize` 自动求解最大化该值的 $T$。)*

</div>

拖动下方交互计算器的滑块，亲手触发**占用率悬崖（Occupancy Cliff）**——例如将每线程寄存器从 32 调高到 40，或将每 Block 共享内存从 72 KiB 调高到 80 KiB，观察活跃 Block 数与瓶颈因子的跳变：

<div class="interactive-widget widget-box" data-widget="gm-occupancy"></div>

---

### <span class="step-badge">Step 5</span> 分支发散、线程粗化与原子操作私有化

除访存与占用率外，Lecture 8 清单还覆盖三类高频微架构陷阱：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
  <h4>分支发散（`divergence.cu`）</h4>
  SIMT Warp 通过 32-bit Active Mask 执行指令。当同 Warp 内奇偶线程走不同分支（`data[idx] % 2 == 0`），两条分支串行发射。对于简单算术分支，改写为无分支算术或依赖编译器生成 **谓词指令（`SELP`）** 可消除分支跳转；对于复杂控制流，必须按 Warp 粒度重排任务映射。
  </div>
  <div markdown="1" class="compare-card">
  <h4>线程粗化（`coarsening.cu`）</h4>
  让单线程处理 $C$ 个元素（如 `VecAddCoarsened`）。**注意合并陷阱**：`i = tid * 2` 会令单条加载步长为 2，工程上必须改用 `float2`/`float4` 或 **Block-Stride**（`base + tile * blockDim.x`），确保每轮访存严格合并。
  </div>
  <div markdown="1" class="compare-card">
  <h4>私有化（`privatization` / `privatization2.cu`）</h4>
  直方图统计将全局 `atomicAdd(&hist[v], 1)` 迁入 `extern __shared__ int private_hist[]`，全卡全局原子写从 $N$ 次锐减为 $G \cdot H$ 次。写 1D 滑动窗口共享内存私有化（`privatization2.cu`）时，切记加载左右 **Halo 边界元素** 并将 `__syncthreads()` 移出 `if (idx < n)` 之外防止死锁。
  </div>
</div>

---

## 二、Lecture 9：并行归约的复杂度推导与七步演进

归约算子（`torch_reductions.py`）将满足结合律的二元运算 $\oplus$ 与单位元 $e$ 应用于长度为 $N$ 的输入向量。如何设计一个**既具有对数级延迟、又具有线性工作量且打满 HBM 带宽**的 GPU 归约核函数？我们先用并行算法理论给出严格标尺。

### <span class="step-badge">Step 1</span> 工作量、深度与 Brent 定理（为什么必须线程粗化）

<div markdown="1" class="formula-card">
<p class="box-label">复杂度推导 · Work-Efficiency 与 Brent's Theorem</p>

考虑对 $N = 2^k$ 个元素执行二叉树并行归约：

1. **总工作量（Work, $W(N)$）**：第 $d$ 层（$d = 0, 1, \dots, k-1$）执行 $N / 2^{d+1}$ 次加法，总运算量为等比数列求和：
   $$W(N) = \sum_{d=0}^{\log_2 N - 1} \frac{N}{2^{d+1}} = N \left(1 - \frac{1}{N}\right) = N - 1 = \Theta(N)$$
   可见树状归约是 **工作高效（Work-Efficient）** 的——与串行循环一样恰好做 $N - 1$ 次加法。

2. **并行深度 / 跨度（Depth / Span, $D(N)$）**：树高即关键路径步数：
   $$D(N) = \log_2 N = \Theta(\log N)$$

3. **Brent 定理（Brent's Theorem）与处理器成本最优性**：在 $P$ 个并行处理单元上，总执行时间满足：
   $$T_P \le \frac{W(N)}{P} + D(N) = \frac{N - 1}{P} + \log_2 N$$
   - **若按朴素做法分配 $P = N/2$ 个线程**（如 `simple_reduce.cu`）：每步活跃线程数指数衰减（一半线程第一轮就闲置，第二轮 75% 闲置……），硬件总成本（处理器 $\times$ 时间）为 $P \cdot T_P = \Theta(N \log N) \gg W(N)$，不是成本最优（Cost-Optimal）的！
   - **应用线程粗化（Thread Coarsening）**：设每个线程先串行规约 $C = \Theta(\log N)$ 个元素，仅启动 $P = \Theta(N / \log N)$ 个并行线程，此时：
     $$T_P = \Theta\!\left(\frac{N}{N / \log N} + \log N\right) = \Theta(\log N), \qquad P \cdot T_P = \Theta(N)$$
   **在保持最优对数时间的同时，将硬件资源占用降至最优线性成本！** 这就是 `reduce_coarsening.cu` 与 Grid-Stride 归约在理论上的必然性。

</div>

---

### <span class="step-badge">Step 2</span> 七步演进全景对照表（覆盖 `upstream/lecture_009/` 全源码）

| 演进版本 | 对应上游文件 | 核心改动 | 解决的硬件瓶颈 | 残留瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **V1 交错寻址** | `simple_reduce.cu` | `i = 2*tid; if (tid % stride == 0)` | 建立树状归约基线 | 严重 Warp 发散、取模开销、全局跨步读写 |
| **V2 顺序寻址** | `control_divergence_reduce.cu` | `stride` 从 `blockDim.x` 递减，`if (tid < stride)` | 消除 `stride >= 32` 全部 Warp 发散；读访存完全合并 | 仍反复读写全局内存；仅支持单 Block |
| **V3 共享内存 + 首次加载相加** | `shared_reduce.cu` | `input_s[t] = input[t] + input[t + BLOCK_DIM]` | 树规约搬入 SMEM，消除全局写回，首轮无闲置线程 | 仅支持单 Block（`size = 2048` 落在 L1 内） |
| **V4 多 Block 分段归约** | `segment_reduce.cu` | 越界补 `0.0f`，Block 间用 `atomicAdd` 汇总 | 支持任意长度 $N$ 的大张量 | 仅 1 元素/线程；Block 数过多时 `atomicAdd` 竞争 |
| **V5 线程粗化归约** | `reduce_coarsening.cu` | 单线程循环累加 `COARSE_FACTOR` 个 Block-Stride 元素 | 满足 Brent 定理；大幅减少 Block 数与 `__syncthreads()` | 最后 32 元素仍走 SMEM 且做多余屏障同步 |
| **V6 Warp Shuffle 归约** | `BlockShuffleReduction` | `__shfl_down_sync(0xffffffff, val, offset)` 寄存器规约 | 零 SMEM Bank 冲突、零冗余屏障，可达 ~90% 峰值带宽 | `atomicAdd` 跨 Block 仍有非确定性风险 |
| **V7 多流多卡 / 编译器生成** | `multistream-reduce.cu` & `reduce_compile.py` | `cudaStream_t` + `cudaMallocHost` 异步流水；`TORCH_LOGS="output_code"` | 跨设备扩展、隐藏 PCIe 拷贝延迟或自动生成 Triton 核 | 需手工切分多卡数据分片避免重复拷贝 |

#### 现代生产级归约模板（Grid-Stride + `float4` 思路 + Warp Shuffle）

下面的实现融合了 Lecture 8 的合并访存、线程粗化、无发散调度与 Lecture 9 的两级寄存器 Shuffle 归约，仅需 128 字节共享内存（32 个 `float`），完全不构成 SMEM 占用率瓶颈：

```cuda
__device__ __forceinline__ float warpReduceSum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void optimalReduceSum(const float* __restrict__ in, float* __restrict__ out, int n) {
    // 1. Grid-Stride 线程粗化（寄存器累加，每轮 Warp 访存 100% 合并）
    float sum = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        sum += in[i];
    }

    // 2. Warp 内寄存器直连归约（无 SMEM、无同步屏障）
    sum = warpReduceSum(sum);

    // 3. 每个 Warp 仅 1 个 lane 写入共享内存（最多 32 个 float = 128B）
    __shared__ float warpSums[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) warpSums[wid] = sum;
    __syncthreads();

    // 4. Warp 0 完成块内最终归约
    int numWarps = (blockDim.x + 31) >> 5;
    sum = (threadIdx.x < numWarps) ? warpSums[lane] : 0.0f;
    if (wid == 0) {
        sum = warpReduceSum(sum);
        if (lane == 0) atomicAdd(out, sum); // 若需确定性则写入 partial[blockIdx.x] 做 Two-Pass
    }
}
```

---

## 三、IEEE 754 浮点误差分析与确定性归约

Lecture 9 的三个 Python 实验（`accuracy.py`、`nondeterminism.py`、`sensitivity.py`）用不到 20 行代码揭示了深度学习基础设施中最隐蔽的 Bug 来源。

### <span class="step-badge">Step 1</span> ULP 推导：为什么 `1000.0 + 1e-3 == 1000.0`（FP16）

<div markdown="1" class="formula-card">
<p class="box-label">数值推导 · IEEE 754 ULP 与舍入吞噬阈值</p>

对于具有 $p$ 位有效精度（显式尾数位 $m$ + 1 位隐含前导 1，即 $p = m + 1$）的标准正规浮点数 $x$，相邻两个可表示浮点数的间距（Unit in the Last Place）为：

$$\text{ulp}(x) = 2^{\lfloor \log_2 |x| \rfloor - (p - 1)} = 2^{\lfloor \log_2 |x| \rfloor - m}$$

在默认舍入到最近偶数（Round-to-Nearest-Even）模式下，当 $|y| < \frac{1}{2}\text{ulp}(x)$ 时，浮点加法 $\text{fl}(x + y) = x$，增量 $y$ 被完全吞噬！代入 `accuracy.py` 中的 $x = 1000.0$（$\lfloor \log_2 1000 \rfloor = 9$）：

- **FP16（$m = 10$）**：$\text{ulp}_{\text{FP16}}(1000.0) = 2^{9 - 10} = \mathbf{0.5}$，吞噬阈值为 $0.25$。因此 `1000.0 + 1e-3` 精确舍入回 **`1000.0`**！
- **FP32（$m = 23$）**：$\text{ulp}_{\text{FP32}}(1000.0) = 2^{9 - 23} = 2^{-14} \approx 6.10 \times 10^{-5}$，因此能准确保留 $10^{-3}$ 得到 **`1000.0009765625`**（$1000 + 16 \times 2^{-14}$）。

</div>

### <span class="step-badge">Step 2</span> 三种求和算法的误差界对比

设机器单位舍入误差 $u = \frac{1}{2}\epsilon_{\text{mach}} = 2^{-(m+1)}$（FP32 为 $u \approx 5.96 \times 10^{-8}$），对 $N$ 个数 $x_1, \dots, x_N$ 求和的最坏前向误差界如下：

| 求和算法 | 误差上界（忽略高阶小量） | 硬件特性与适用场景 |
| :--- | :--- | :--- |
| **朴素串行累加** | $|\hat{S} - S| \le (N - 1) u \sum |x_i| = O(N u)$ | 累加和越来越大，后续小项持续被大数吞噬 |
| **二叉树 / 成对归约（Pairwise）** | $|\hat{S} - S| \le (\log_2 N) u \sum |x_i| = O(u \log_2 N)$ | GPU 并行归约树的天然副产品：精度比串行高 $N / \log_2 N$ 倍！ |
| **Kahan 补偿求和** | $|\hat{S} - S| \le \left(2u + O(N u^2)\right) \sum |x_i|$ | 当 $N u \ll 1$ 时误差几乎与 $N$ 无关（等价于近双精度累加） |

### <span class="step-badge">Step 3</span> 驯服 GPU 非确定性

由于 `nondeterminism.py` 证明了 $(a + b) + c \neq a + (b + c)$，凡是依赖多 SM 抢占顺序的 `atomicAdd` 归约在默认状态下必然是非确定性的。工程上获取逐比特可复现性（Bitwise Reproducibility）的方法包括：

1. **算法层（Two-Pass Deterministic Reduction）**：第一轮每个 Block 将块内树状归约结果写入确定索引 `partial[blockIdx.x]`（绝不使用 `atomicAdd`）；第二轮用固定拓扑的单 Block 对 `partial[0..gridDim.x-1]` 归约。只要 `gridDim.x` 和 `blockDim.x` 固定，加法结合树完全唯一。
2. **框架层（PyTorch 确定性开关）**：
   ```python
   import os, torch
   os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
   torch.use_deterministic_algorithms(True)
   ```
   开启后 PyTorch 会自动将非确定性的原子归约路由至确定性两阶段核函数，或在无确定性实现时主动抛出 `RuntimeError` 提醒开发者。

---

## 四、自测思考题（硬件定量分析）

{% details 思考题 1：计算共享内存 2D 分块的不同 Padding 宽度与 Bank 冲突度数 %}
**题目**：某 CUDA 核函数在共享内存中声明 `__shared__ float buf[32][W]`，一个 Warp 的 32 个线程按列同时读取 `buf[lane][col]`（`lane = 0..31`）。请分别计算当 $W = 32, 33, 34, 36$ 时的 Bank 冲突度数（N-way Bank Conflict）及每次列读取所需的共享内存周期数。

**解析**：
由 Bank 冲突公式 $N_{\text{conflict}}(W) = \gcd(W, 32)$：
- $W = 32$：$\gcd(32, 32) = \mathbf{32}$ → 32-way Bank Conflict（需 32 周期）。
- $W = 33$：$\gcd(33, 32) = \mathbf{1}$ → **无冲突**（仅 1 周期）。
- $W = 34$：$\gcd(34, 32) = \mathbf{2}$ → 2-way Bank Conflict（需 2 周期）。
- $W = 36$：$\gcd(36, 32) = \mathbf{4}$ → 4-way Bank Conflict（需 4 周期）。

结论：只要 $W$ 为奇数，就能与 $32 = 2^5$ 互质，从而完全消除按列访问的 Bank 冲突；选 $W = 33$ 空间浪费最小（仅增加 $1/32 \approx 3.1\%$）。
{% enddetails %}

{% details 思考题 2：H100 SM 占用率悬崖（Occupancy Cliff）精确求解 %}
**题目**：在 NVIDIA H100 SM 上运行一个核函数，启动配置为每 Block `T = 512` 线程（16 Warps），每 Block 使用 `S = 64 KiB` 共享内存。
1. 当每线程寄存器数 $R = 32$ 时，单个 SM 能常驻多少个 Block？占用率是多少？
2. 若在代码中增加几个局部变量导致 $R$ 上升到 $48$，活跃 Block 数与占用率会如何变化？受限于哪一项资源？

**解析**：
代入 H100 SM 资源不等式 $B_{\text{active}} = \min(\lfloor 2048/T \rfloor, 32, \lfloor 65536/(R \cdot T) \rfloor, \lfloor 228/S \rfloor)$：
1. 当 $R = 32$ 时：
   - 线程上限：$\lfloor 2048 / 512 \rfloor = 4$
   - Block 上限：$32$
   - 寄存器上限：$\lfloor 65536 / (32 \times 512) \rfloor = \lfloor 65536 / 16384 \rfloor = 4$
   - SMEM 上限：$\lfloor 228 / 64 \rfloor = 3$
   因此 $B_{\text{active}} = \min(4, 32, 4, 3) = \mathbf{3\text{ blocks}}$，活跃 Warp $= 3 \times 16 = 48$，占用率 $= 48 / 64 = \mathbf{75\%}$（受限于共享内存）。
2. 当 $R = 48$ 时：
   - 寄存器上限骤降为 $\lfloor 65536 / (48 \times 512) \rfloor = \lfloor 65536 / 24576 \rfloor = \mathbf{2}$！
   - $B_{\text{active}} = \min(4, 32, 2, 3) = \mathbf{2\text{ blocks}}$，活跃 Warp $= 2 \times 16 = 32$，占用率直接从 75% 跌至 **50%**，瓶颈切换为**寄存器文件**。（你可以用上方交互计算器验证该数值！）
{% enddetails %}

{% details 思考题 3：为什么 `shared_reduce.cu` 在 `size = 2048` 时可能跑不赢 `control_divergence_reduce.cu`？ %}
**题目**：在 `upstream/lecture_009/shared_reduce.cu` 注释中，Mark Saroufim 提到书上的共享内存版本在他的测试中并没有跑得更快（尽管 L1 吞吐飙升）。请从硬件缓存层级与微基准开销角度解释原因。

**解析**：
1. **工作集完全驻留 L1 Cache**：`size = 2048` 的 `float` 数组仅占 $8\text{ KiB}$，远小于现代 SM 统一的 L1/SMEM 硬件容量（128–256 KiB）。在 `control_divergence_reduce.cu` 中，输入在第一轮加载后便全程命中 L1 Cache，与显式写入 SMEM 具有相近的片上访问延迟。
2. **仅启动 1 个 Block，内核启动开销主导**：全卡仅有 1 个 SM 上的 1 个 Block 在工作，总执行时间仅数微秒，核函数 Launch Overhead 与 L1 预热时间掩盖了片上访存差异。
3. **如何正确复现收益**：将数组扩大至 $N \ge 2^{24}$（64 MB，超过 L2 Cache 容量）并启动数千个 Block（如 `segment_reduce.cu` + `reduce_coarsening.cu`），此时全局内存版本会产生大量跨 L2/HBM 的读写脏行流量，而共享内存 + Warp Shuffle 版本仅从 HBM 读取输入 1 次，带宽优势立竿见影。
{% enddetails %}

{% details 思考题 4：`privatization2.cu` 中的两个并发与正确性 Bug %}
**题目**：回看 `upstream/lecture_008/privatization2.cu` 的 `windowSumPrivatized` 核函数，若输入长度 `n = 1000`、`blockDim.x = 256`、`windowSize = 5`（`halfWindow = 2`），请指出它会引发的（1）数值错误与（2）潜在死锁风险，并给出修复思路。

**解析**：
1. **Block 边界数值错误（缺少 Halo）**：例如 `idx = 256`（Block 1 的 `threadIdx.x = 0`）本应累加 `input[254..258]`，但在代码中 `accessIdx = threadIdx.x + i` 对 `i = -2, -1` 均小于 0，被 `accessIdx >= 0` 过滤掉，导致丢掉了来自 Block 0 的两个邻居元素。修复方式：分配 `__shared__ float sharedData[BLOCK_DIM + 2 * HALF_WINDOW]`，由块首尾线程额外协同加载左右各 `halfWindow` 个 Halo 元素。
2. **`__syncthreads()` 死锁风险**：`__syncthreads()` 被写在 `if (idx < n)` 分支内。当 `n = 1000` 时，第 4 个 Block（`blockIdx.x = 3`）覆盖全局索引 `768..1023`，其中 `threadIdx.x = 232..255` 不满足 `idx < 1000` 而跳过 `__syncthreads()`，前 232 个线程将在屏障处永久等待（Deadlock）。修复方式：先在 `if (idx < n)` 中加载数据，将 `__syncthreads()` 放在 `if` 之外让全 Block 线程无条件到达，然后再进 `if (idx < n)` 计算并写回结果。
{% enddetails %}

{% details 思考题 5：BF16 与 FP16 在大张量归约中的精度吞噬临界点 %}
**题目**：某神经网络输出全为 `1.0` 的一维张量，分别以 **BF16（$m = 7$）** 和 **FP16（$m = 10$）** 进行顺序累加（不转 FP32）。当累加元素个数达到多少时，求和结果将彻底“卡死”不再增长？

**解析**：
当当前累加和 $S$ 满足 $\frac{1}{2}\text{ulp}(S) > 1.0$（或等于 $1.0$ 且向偶数舍入时卡在偶数上）时，再加 `1.0` 会被舍入回 $S$：
- **精确整数可表示上限**为 $2^{m + 1}$：当 $S = 2^{m + 1}$ 时，$\text{ulp}(S) = 2^{(m+1) - m} = 2.0$，此时 $S + 1.0$ 恰好位于两个相邻可表示偶数 $S$ 与 $S + 2$ 的正中，Round-to-Nearest-Even 会将其舍入回偶数 $S$，从此永久停滞！
- **BF16（$m = 7$）**：$2^{7+1} = \mathbf{256}$！仅累加 256 个 `1.0` 后，结果永远停在 `256.0`！
- **FP16（$m = 10$）**：$2^{10+1} = \mathbf{2048}$！累加 2048 个 `1.0` 后，结果永远停在 `2048.0`！
- **FP32（$m = 23$）**：可精确累加至 $2^{24} = 16{,}777{,}216$（约 1677 万）。

这定量解释了为什么任何 BF16/FP16 算子（归约、Softmax、LayerNorm、GEMM Tensor Core）都必须强制使用 **FP32 累加器**。
{% enddetails %}
