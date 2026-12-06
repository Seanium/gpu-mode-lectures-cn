本精学指南面向具备一定 CUDA 或 GPU 编程基础的 AI 系统工程师，深入剖析 **Apple Silicon 硬件微架构、统一内存架构（UMA）、Metal 执行与内存层级、以及从朴素标量到 `simdgroup_matrix` 硬件矩阵原语的 GEMM/GemV 优化全链路**。通过建立精确的 **CUDA ↔ Metal 语义映射**、定量 **Roofline 性能诊断** 与 **Xcode Metal Debugger 剖析方法论**，帮助你在脱离 CUDA 生态的 Apple 平台上同样写出逼近硬件极限的高性能算子。

## 一、系统栈定位与学习路线图

在现代 AI 推理与端侧训练体系中，Apple Silicon（M1/M2/M3/M4 系列）凭借**超大容量高带宽统一内存（最高 192 GB–512 GB、带宽 400–800 GB/s）**与极低待机功耗，已成为本地运行大语言模型（PyTorch MPS、Apple MLX、llama.cpp）的核心非 CUDA 平台。然而，当高层框架（如 `MPSGraph`）缺少算子或生成了未融合的低效内存访问路径时，算力利用率往往不足硬件峰值的 1%（如本讲基线 `naive_int8mm` 在 M1 Pro 上仅 8.96 GFLOPs）。

掌握 Metal 核函数工程需要打通四个层面的底层认知：
1. **语义对齐**：将 CUDA 的 Grid/CTA/Warp/Shared Memory 心智模型精确映射到 Metal 的 Grid/Threadgroup/Simdgroup/`threadgroup` 地址空间，并识别二者在非均匀派发、常量广播缓存与命令提交上的关键差异；
2. **硬件建模**：理解 Apple Silicon **UMA 零拷贝物理链路**与 **TBDR（Tile-Based Deferred Rendering）** 图形架构基因如何决定片上 SRAM 容量与带宽天花板；
3. **内核演进**：定量推导 `gemm_perf_studies.mm` 从 `naive` → `vec4` → `mat4` → `threadgroup/simdgroup` 协同归约 → 硬件 `simdgroup_float8x8` / `simdgroup_half8x8` 的算术强度与指令吞吐跃迁；
4. **观测闭环**：利用 Xcode Metal Debugger（`.gputrace`）、Instruments Metal System Trace 与 `MTL_SHADER_VALIDATION` 建立可复现的性能与正确性调试闭环。

## 二、CUDA ↔ Apple Metal 完整术语与架构映射表

Metal 与 CUDA 同属 SIMT/SIMD 并行计算抽象，但因 Metal 源自统一图形与计算管线，其地址空间修饰符、派发语义与同步原语存在细微而关键的硬件语义差异：

| 抽象维度 | NVIDIA CUDA | Apple Metal (MSL / ObjC++) | 底层硬件与语义差异要点 |
| :--- | :--- | :--- | :--- |
| **执行网格** | `Grid` (`<<<gridDim, blockDim>>>`) | `Grid` (`dispatchThreads:` / `dispatchThreadgroups:`) | `dispatchThreads:` 原生支持**非均匀线程组（Non-Uniform Threadgroups）**，边缘组自动裁剪，常可省去手动越界分支。 |
| **线程块** | `Thread Block` / `CTA` | `Threadgroup` | 调度到单个 Apple GPU Core 上共享片上 `threadgroup` 内存，最大线程数通常为 1024（受限于寄存器与线程组内存）。 |
| **锁步执行单元** | `Warp`（32 threads） | `Simdgroup`（Apple Silicon 固定 32 threads） | 同为 32 通道 SIMT 锁步执行单元；MSL 中通过 `[[thread_index_in_simdgroup]]`（0–31）与 `[[simdgroup_index_in_threadgroup]]` 获取编号。 |
| **单线程** | `Thread` | `Thread` | 对应单个标量/向量执行通道，全局坐标由 `[[thread_position_in_grid]]`（`uint` / `uint2` / `uint3`）注入。 |
| **全局内存** | Global Memory（`T*`） | `device` 地址空间（`device T*`） | 指向统一内存池中的可读/可写 `MTLBuffer`；可由 CPU 与 GPU 零拷贝共享。 |
| **只读常量内存** | `__constant__` / `__ldg` | `constant` 地址空间（`constant T*`） | 针对 Simdgroup 内均匀或只读数据启用专用常量/预取缓存路径；注意 `gemm_perf_studies.mm` 将只读输入 `A`、`B` 声明为 `constant` 而非 `device`。 |
| **片上共享内存** | `__shared__`（48–228 KB/SM） | `threadgroup` 地址空间（**32 KB / Threadgroup**） | 源自 TBDR 片上 Tile Memory，高带宽低延迟；动态分配可通过 `[encoder setThreadgroupMemoryLength:atIndex:]` 指定。 |
| **私有寄存器/栈** | Registers / Local Memory | `thread` 地址空间（默认局部变量） | 驻留于每核物理寄存器堆；超额使用会溢出（Spill）到统一内存，引发带宽雪崩。 |
| **块内同步屏障** | `__syncthreads()` | `threadgroup_barrier(mem_flags::mem_threadgroup)` | 显式区分内存可见性域：`mem_threadgroup`（片上共享内存）、`mem_device`（全局内存）、`mem_none`（纯执行同步）。 |
| **Warp 级同步/洗牌** | `__syncwarp()` / `__shfl_xor_sync()` | `simdgroup_barrier(...)` / `simd_shuffle_xor()` / `simd_sum()` | Metal 内置硬件级 `simd_sum(val)`、`simd_max(val)`、`simd_broadcast(val, lane)`，无需手写 5 轮蝶形洗牌。 |
| **硬件矩阵乘原语** | `WMMA` / `mma.sync` / `WGMMA`（Tensor Core） | `simdgroup_matrix`（`simdgroup_float8x8` / `simdgroup_half8x8` + `simdgroup_multiply_accumulate`） | 整个 Simdgroup（32 线程）协同执行 $8\times 8\times 8$ 矩阵乘累加，硬件原生支持 FP32、FP16 与 BF16（M3+）。 |
| **命令流与同步** | `cudaStream_t` + `cudaStreamSynchronize` | `MTLCommandQueue` + `MTLCommandBuffer` + `waitUntilCompleted` | 命令需先编码进 `MTLCommandBuffer`（通过 `MTLComputeCommandEncoder`），调用 `[cmdBuffer commit]` 后才提交至 GPU。 |
| **宿主-设备传输** | `cudaMemcpy`（PCIe H2D/D2H） | `MTLResourceStorageModeShared` 零拷贝共享 | Apple Silicon 无需 PCIe 拷贝；CPU 通过 `[buf contents]` 直接读写与 GPU 相同的物理页。 |
| **编译工具链** | `nvcc` / `NVRTC` | `metal` CLI（`.metallib`）或 `newLibraryWithSource:` JIT | `gemm_perf_studies.mm` 通过 `MTLLanguageVersion3_1` 运行时将 MSL 字符串编译为 `MTLLibrary` 与 `MTLComputePipelineState`。 |
| **剖析与内存校验** | Nsight Compute (`ncu`) / `compute-sanitizer` | Xcode Metal Debugger (`.gputrace`) / Instruments / `MTL_SHADER_VALIDATION=1` | CLI 无法直接抓取完整硬件计数器，深度微架构分析依赖 Xcode 打开 `.gputrace`。 |

<div class="callout" markdown="1">
<strong>工程陷阱预警：<code>dispatchThreads</code> vs <code>dispatchThreadgroups</code> 与 <code>constant</code> 空间限制</strong><br/>
1. <strong>非均匀线程组语义</strong>：<code>[encoder dispatchThreads:gridSize threadsPerThreadgroup:groupSize]</code> 按<strong>总线程数</strong>指定网格，若 <code>gridSize</code> 不能被 <code>groupSize</code> 整除，Apple GPU 硬件自动屏蔽边界线程组的多余 lane；而 <code>dispatchThreadgroups:threadsPerThreadgroup:</code> 则与 CUDA <code>&lt;&lt;&lt;grid, block&gt;&gt;&gt;</code> 语义一致，按<strong>线程组个数</strong>指定网格，此时核函数内<strong>必须</strong>显式检查边界。<br/>
2. <strong><code>constant</code> 地址空间的适用边界</strong>：当数据量巨大且访问高度发散时，部分老代 GPU 上 <code>constant</code> 空间可能受限于常量缓存预取容量或地址偏移范围；若矩阵缓冲区超过数 GB（如大型 LLM 权重），应优先使用 <code>const device T*</code>，既保留只读语义又避免常量空间寻址限制。
</div>

## 三、Apple Silicon 统一内存架构（UMA）与 TBDR GPU 硬件深潜

### 3.1 统一内存架构（UMA）：彻底消除 PCIe 传输墙

在传统离散 GPU（如 x86 CPU + PCIe NVIDIA GPU）系统中，主机 DRAM 与设备 HBM/GDDR 物理隔离，任何跨设备数据交互都必须穿越窄带宽 PCIe 总线（PCIe Gen4 x16 单向理论峰值仅 **32 GB/s**，Gen5 x16 仅 **64 GB/s**），且模型权重与中间激活必须在两端各占一份内存拷贝。

Apple Silicon 采用片上系统级 **统一内存架构（Unified Memory Architecture, UMA）**：CPU 性能核/能效核、GPU 着色器核心集群（Shader Cores）、神经网络引擎（ANE）与系统级缓存（SLC, System Level Cache）通过宽位宽片上互连网络（NoC）直接挂载到同一组高带宽 **LPDDR5 / LPDDR5X** 物理内存控制器上：

- **零拷贝物理共享**：当以 `MTLResourceStorageModeShared` 分配 `MTLBuffer`（如 `gemm_perf_studies.mm` 第 106 行）时，CPU 虚拟地址与 GPU 虚拟地址通过硬件页表映射至**完全相同的物理内存页**，实现真正的 Zero-Copy，无需 `cudaMemcpy`（`H2D`/`D2H`）；
- **显存容量与带宽跃迁**：由于 GPU 可直接访问系统绝大部分统一内存（默认上限约 75%，可通过 `sysctl iogpu.wired_limit_mb` 调高），大内存 Mac Studio 可直接将百亿至千亿参数量化模型常驻单机内存并以 400–800 GB/s 带宽流式推理。

下表汇总 Apple Silicon M1–M4 各档位芯片与 Metal 算子调优直接相关的核心硬件参数（Roofline 上界基准）：

| 芯片型号 | GPU 核心数 | 统一内存带宽（GB/s） | FP32 峰值算力（TFLOPs） | FP32 Roofline 拐点（FLOPs/Byte） | 关键 GPU 微架构特性 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **M1 Pro**（本讲实测） | 14–16 | **200** | 4.5–5.2 | **~26** | 第一代 Apple GPU Compute、`simdgroup_matrix` FP32/FP16 |
| **M1 Max** | 24–32 | **400** | 7.8–10.4 | **~26** | 双倍内存控制器（512-bit LPDDR5） |
| **M1 Ultra** | 48–64 | **800** | 15.6–21.0 | **~26** | UltraFusion 2.5 TB/s 双 Die 互连 |
| **M2 Max / Ultra** | 30–38 / 60–76 | **400 / 800** | 10.7–13.6 / 21.4–27.2 | **~34** | 增大每核寄存器与 L1/SLC 容量、更高频率 |
| **M3 Max** | 30–40 | **300–400** | 11.1–14.2 | **~36** | **Dynamic Caching** 动态片上内存分配、原生硬件 BF16 |
| **M4 Max** | 32–40 | **410–546** | ~14.7–18.4 | **~34** | 第二代 Dynamic Caching、LPDDR5X 546 GB/s、更强矩阵吞吐 |

### 3.2 TBDR 图形架构基因对通用计算（Compute）的深刻影响

Apple GPU 的微架构源自面向移动端高能效渲染的 **TBDR（Tile-Based Deferred Rendering，基于分块的延迟渲染）** 体系。在图形管线中，TBDR 将屏幕切分为小块（Tile），在片上高速 **Tile Memory** 内完成全部片元着色与深度混合，最后一次性写回主存以极大幅度降低 DRAM 带宽功耗。当这套硬件执行通用计算（Metal Compute Shader）时，呈现出三项决定性能的关键架构特征：

1. **片上 Tile Memory 映射为 `threadgroup` 内存**：每个活跃 Threadgroup 可独占最高 **32 KB** 高带宽片上 SRAM。将权重或激活矩阵按 Tile 搬入 `threadgroup` 内存复用，等价于直接复用 TBDR 硬件的片上高速数据通路；
2. **高度并行的 32-Lane Simdgroup 与独立矩阵执行单元**：每个 GPU Core 内部包含多个可并发驻留的 Simdgroup 上下文（通过零周期硬件上下文切换隐藏主存延迟），同时配备标量/向量 FP32/FP16 ALU 与专用的 **Simdgroup 8×8 矩阵乘累加单元**；
3. **M3/M4 的 Dynamic Caching 革命**：在 M1/M2（以及传统 NVIDIA/AMD GPU）上，片上本地存储按最坏情况静态切分为寄存器堆、Threadgroup 内存与栈缓冲——一旦单个核函数的寄存器用量略微跨过阈值，活跃 Simdgroup 数量（Occupancy）就会断崖式减半；而 M3/M4 的 **Dynamic Caching** 硬件会在指令执行期间实时、细粒度地按需回收与重分配片上 SRAM，极大缓解了大寄存器分块（Register Blocking）内核的 Occupancy 悬崖。

### 3.3 Apple Silicon UMA + Simdgroup 8×8 Tiled GEMM 硬件数据流全景

```text
+===================================================================================+
|                  Apple Silicon SoC (Unified Memory Architecture)                  |
|                                                                                   |
|  +----------------------+        +---------------------------------------------+  |
|  |   CPU (P / E Cores)  |        |        LPDDR5 / LPDDR5X Unified Pool        |  |
|  |  [buf contents] R/W  |<======>|  200 GB/s (Pro) | 400-546 (Max) | 800 (Ult) |  |
|  +----------------------+        |  MTLResourceStorageModeShared (Zero-Copy)   |  |
|             ^                    +----------------------+----------------------+  |
|             | Zero-Copy Page Table                      |                         |
|             v                                           v                         |
|  +-----------------------------------------------------------------------------+  |
|  |              System Level Cache (SLC, 24 MB - 96 MB Shared)                 |  |
|  +--------------------------------------+--------------------------------------+  |
|                                         | Coalesced 128-bit / Cache-Line Reads    |
|  +======================================v======================================+  |
|  |                     Apple GPU Shader Core (x16 ~ x80)                       |  |
|  |                                                                             |  |
|  |  +-----------------------------+     +-----------------------------------+  |  |
|  |  | L1 Data / Constant Cache    |---->|  threadgroup Memory (32 KB SRAM)  |  |  |
|  |  | (Broadcast for `constant`)  |     |  A_tile [BM x BK]  B_tile [BK x BN]| |  |
|  |  +-----------------------------+     +-----------------+-----------------+  |  |
|  |                                                        | simdgroup_load()   |  |
|  |  +-----------------------------------------------------v-----------------+  |  |
|  |  |  Simdgroup (32 Threads / Lanes, Lockstep Execution)                   |  |  |
|  |  |  +--------------------+   +--------------------+   +---------------+  |  |  |
|  |  |  | simdgroup_float8x8 |   | simdgroup_float8x8 |   |  Accumulator  |  |  |  |
|  |  |  |   A_frag (8 x 8)   | x |   B_frag (8 x 8)   | + | C_frag (8 x 8)|  |  |  |
|  |  |  +--------------------+   +--------------------+   +-------+-------+  |  |  |
|  |  |             simdgroup_multiply_accumulate (1024 FLOPs / op)           |  |  |
|  |  +------------------------------------------------------------+----------+  |  |
|  +===============================================================|=============+  |
|                                               simdgroup_store()  v                |
|                                        device float *C (Output MTLBuffer)         |
+===================================================================================+
```

## 四、`gemm_perf_studies.mm` 定量 Roofline 分析与 `simdgroup_matrix` 吞吐推导

### 4.1 问题规模与 Roofline 瓶颈诊断（`M=32, N=4128, K=4096`）

在 `gemm_perf_studies.mm`（以及 Slide 16 的 M1 Pro 实测）中，主讲人选取了一个极具代表性的 LLM 推理短批处理（Small-Batch Prefill / Speculative Decoding）维度：$M = 32,\ N = 4128,\ K = 4096$。我们先用 Roofline 模型算出它的物理性能天花板：

1. **标准计算量（FLOPs）与 MACs**：
   $$\text{MACs} = M \cdot N \cdot K = 32 \times 4128 \times 4096 = 541{,}065{,}216 \approx 0.541\text{ GMACs}$$
   $$\text{FLOPs} = 2 \cdot M \cdot N \cdot K \approx 1.082\text{ GFLOPs}$$
   *(注：`gemm_perf_studies.mm` 第 198 行以 `M * N * K * 1e-9` 计算吞吐，即按 MAC 口径报告；若按 $2MNK$ 口径换算则全部数值乘以 2。)*

2. **理论最小访存量（假设理想缓存复用的 FP32 情形）**：
   - 读取 $A$（$32 \times 4096 \times 4\text{ B}$）$= 524{,}288\text{ B} = 0.5\text{ MiB}$；
   - 读取 $B$（$4128 \times 4096 \times 4\text{ B}$）$= 67{,}633{,}152\text{ B} \approx 64.5\text{ MiB}$；
   - 写出 $C$（$32 \times 4128 \times 4\text{ B}$）$= 528{,}384\text{ B} \approx 0.504\text{ MiB}$；
   - 理论最小总流量 $Q_{\min} \approx 68.69\text{ MB}$。

3. **理想算术强度（Arithmetic Intensity）与 M1 Pro 拐点对比**：
   $$\text{AI}_{\text{ideal}}^{\text{FP32}} = \frac{2MNK}{Q_{\min}} = \frac{1.082 \times 10^9}{6.869 \times 10^7} \approx 15.75\text{ FLOPs/Byte}$$
   对 M1 Pro（200 GB/s、5.2 TFLOPs FP32，拐点 $\text{AI}^* = 5200 / 200 = 26\text{ FLOPs/Byte}$）而言：
   $$\text{AI}_{\text{ideal}}^{\text{FP32}} = 15.75 < \text{AI}^* = 26$$
   因此 FP32 下的 $32 \times 4128 \times 4096$ 是**严格的内存带宽受限（Memory-Bound）**问题！其理论绝对极限耗时为：
   $$T_{\min}^{\text{FP32}} = \frac{68.69\text{ MB}}{200\text{ GB/s}} \approx 0.343\text{ ms} \implies \text{峰值吞吐} \approx 3.15\text{ TFLOPs}\ (\approx 1.57\text{ TMAC/s})$$
   而当权重量化为 INT8（$B$ 仅占 $4128 \times 4096 \times 1\text{ B} \approx 16.9\text{ MB}$）且激活为 BF16（$A$ 占 $0.26\text{ MB}$）时，最小总流量骤降至 $\approx 17.4\text{ MB}$，理想算术强度翻 4 倍至 $\text{AI}_{\text{ideal}}^{\text{W8A16}} \approx 62.2\text{ FLOPs/Byte}$，开始从带宽受限跨向计算与反量化吞吐受限区间！

### 4.2 四阶段逐级优化的微架构原理解析

为何基线 `naive_int8mm` 在 M1 Pro 上只跑出了 **8.96 GFLOPs**，不到硬件能力的 1%？逐级拆解每一处瓶颈：

1. **阶段 0 → 阶段 1（`naive` → `vec4`：8.96 → 35.57 GFLOPs，$3.97\times$）**
   - **标量瓶颈**：`naive_gemm` 循环 $K=4096$ 次，每次发射两条 32-bit 标量访存与一条标量 FMA。在内存访问宽度为 128-bit（16 字节）的 Apple GPU 管线上，单线程发射 4 字节标量请求导致指令发射带宽与 LSU（Load/Store Unit）事务槽位严重浪费。
   - **`float4` + `dot()` 收益**：将指针强转为 `constant float4 *` 后，编译器生成单条 **128-bit 向量加载指令**，循环步数骤减 $4\times$，循环控制与地址算术开销缩减为原来的 $1/4$，因此实测加速比精确贴近 $4\times$（$3.97\times$）。

2. **阶段 1 → 阶段 2（`vec4` → `mat4`：35.57 → 147.83 GFLOPs，再提速 $4.16\times$）**
   - **线程粗化与 $A$ 矩阵寄存器复用**：在 `vec4_gemm` 中，每个线程独立计算单个输出 $C_{m,n}$，导致同一行 $A_{m,:}$ 被 $N=4128$ 个线程重复读取 4128 次；同时单个线程循环体内仅有一个串行累加器 `rc`，数据依赖链限制了指令级并行（ILP）。
   - **`float4x4` 寄存器分块**：`mat4_gemm` 将线程网格沿 $N$ 维缩小 $4\times$，单线程加载 1 个 `float4` 的 `A_ptr[k]` 与 4 个 `float4` 组成的 `float4x4 b_mat`，执行 `rc += transpose(b_mat) * A_ptr[k]`：
     - $A$ 的全局读取流量降至 $1/4$；
     - 4 个独立输出通道 `rc.x / y / z / w` 提供 4 路无依赖 FMA 流水线，隐藏了 4 周期的 FMA 延迟与 L1/常量缓存加载延迟；
     - 线程组从 `(32, 1, 1)` 调整为 `(8, 8, 1)`（64 线程 = 2 个 Simdgroup），沿 $M$ 维共享的 $B$ 列在 8 个不同 $m$ 行之间实现了 L1 缓存级重用，显著降低了 $B$ 的片外重复读取放大倍数！

3. **阶段 2 → 阶段 3（`mat4` → `reduce_group`：147.83 → 231.31 GFLOPs，Xcode 读带宽 48.28 → 91.04 GiB/s）**
   - **非合并访存隐患**：在 `naive` / `vec4` / `mat4` 中，同一 Simdgroup 内相邻线程 `n` 与 `n+1` 分别读取 `B + n * K` 与 `B + (n+1) * K`，相邻通道的地址跨度高达 **`K * 4 = 16,384` 字节**！每次向量加载都落入 32 条互不相邻的缓存行，导致 **Cache Line 利用率崩溃**与严重的 TLB/主存行冲突。
   - **沿 $K$ 维协作合并访存 + Simdgroup 归约（MLX `gemv.metal` 模式）**：改为让同一个 Simdgroup（32 线程）共同负责同一个输出元素（或 4 个输出元素），令线程 `lane_id`（0..31）沿着连续的 $K$ 维度读取相邻的 `float4`（步长仅 16 字节，32 个线程一次合并加载连续的 512 字节 = 4 条 128B 缓存行，**100% 合并访存**），循环结束后调用单条硬件原语 **`simd_sum(acc)`** 完成组内规约并由 `lane_id == 0` 写回。Slide 16 左侧 Xcode Profiler 印证了这一收益：GPU 读带宽从 **48.28 GiB/s** 翻倍至 **91.04 GiB/s**，总耗时从 **118.16 ms** 断崖式下降至 **6.36 ms**（$18.6\times$）。

### 4.3 迈向 TFLOPs 级巅峰：硬件 `simdgroup_matrix`（8×8 矩阵单元）吞吐数学

当 $M \ge 32$ 且需要逼近 Apple Silicon 5–18 TFLOPs 峰值算力时，必须启用自 Apple7（M1）起内置的硬件矩阵乘原语 **`<metal_simdgroup_matrix>`**（对标 NVIDIA Tensor Core 的 `WMMA`）。

#### 核心硬件算力与 Tile 容量推导

- **基本原子尺寸**：`simdgroup_float8x8`（FP32）或 `simdgroup_half8x8`（FP16），固定为 $8 \times 8$ 子矩阵（共 64 个元素），自动分布存储在单个 Simdgroup 的 32 个线程的私有寄存器中（每线程仅持有 $64 / 32 = 2$ 个元素，布局对程序员透明）。
- **单指令吞吐**：一条 `simdgroup_multiply_accumulate(acc, a, b, acc)` 完成完整的 $8 \times 8 \times 8$ 矩阵乘累加：
  $$\text{FLOPs per op} = 2 \times 8 \times 8 \times 8 = 1024\text{ FLOPs / Simdgroup} = 32\text{ FLOPs / Lane}$$
- **Threadgroup 双层分块内存预算（32 KB 约束）**：
  设计一个标准 Threadgroup Tile 尺寸为 $B_M = 64,\ B_N = 64,\ B_K = 32$，配置 4 个 Simdgroup（共 128 线程），每个 Simdgroup 负责一个 $32 \times 32$ 输出子块（内部使用 $4 \times 4 = 16$ 个 `simdgroup_float8x8` 累加器，每线程仅占用 $16 \times 2 = 32$ 个 FP32 累加寄存器）：
  - **FP32 片上 `threadgroup` 内存需求（单缓冲）**：
    $$\text{Mem}_{\text{TG}}^{\text{FP32}} = (B_M \cdot B_K + B_K \cdot B_N) \times 4\text{ B} = (64 \times 32 + 32 \times 64) \times 4 = 16{,}384\text{ B} = 16\text{ KB} \le 32\text{ KB}$$
    *(注：若在行尾增加 4 元素 Padding 消除共享内存 Bank 冲突，占用 $(64 \times 36 + 32 \times 68) \times 4 \approx 17.9\text{ KB}$，仍远低于 32 KB 上限，且允许同一 GPU Core 并发驻留 2 个 Threadgroup！)*
  - **FP16 片上 `threadgroup` 内存需求（双缓冲）**：
    $$\text{Mem}_{\text{TG}}^{\text{FP16, DB}} = 2 \times (64 \times 32 + 32 \times 64) \times 2\text{ B} = 16\text{ KB} \le 32\text{ KB}$$
  - **分块后的片外算术强度**：
    $$\text{AI}_{\text{tile}}^{\text{FP32}} = \frac{2 \cdot 64 \cdot 64 \cdot 32}{(64 \cdot 32 + 32 \cdot 64) \cdot 4} = 16\text{ FLOPs/Byte}, \qquad \text{AI}_{\text{tile}}^{\text{FP16}} = 32\text{ FLOPs/Byte}$$
    若将 $B_M = 64, B_N = 64$ 进一步扩大或配合 SLC 命中重用，FP16 算术强度轻松跨过 M1/M2/M3/M4 的 Roofline 拐点，进入 **Compute-Bound** 满载区！

#### 精炼可编译 MSL `simdgroup_float8x8` 分块 GEMM 核心实现

```cpp
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// C[M, N] = A[M, K] * B[K, N] (均为行主序, 假设 M, N, K 为 32 的倍数)
// 每个 Threadgroup 计算 32x32 的 C 块，由 4 个 Simdgroup (128 线程) 各算 16x16
constant constexpr uint BM = 32;
constant constexpr uint BN = 32;
constant constexpr uint BK = 32;

kernel void gemm_simdgroup_fp32(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint3& dims  [[buffer(3)]], // x=M, y=K, z=N
    uint2 tgid            [[threadgroup_position_in_grid]],
    uint tid              [[thread_index_in_threadgroup]],
    uint sgid             [[simdgroup_index_in_threadgroup]]) {

  const uint M = dims.x, K = dims.y, N = dims.z;

  // 片上 threadgroup SRAM: 2 * (32 * 32) * 4B = 8 KB (远小于 32 KB 上限)
  threadgroup float As[BM * BK];
  threadgroup float Bs[BK * BN];

  // 4 个 Simdgroup 排布为 2x2，每个负责 16x16 (即 2x2 个 8x8 矩阵块)
  const uint sg_row = (sgid / 2) * 16;
  const uint sg_col = (sgid % 2) * 16;

  simdgroup_float8x8 acc[2][2];
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 2; ++j)
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

  const uint base_m = tgid.y * BM;
  const uint base_n = tgid.x * BN;

  for (uint k0 = 0; k0 < K; k0 += BK) {
    // 1. 128 线程协作以 float4 合并搬运 As[32x32] 与 Bs[32x32]
    //    每线程搬运 2 个 float4 (8 个 float)，总计 128 * 8 = 1024 个 float
    for (uint step = 0; step < 2; ++step) {
      uint vec_idx = tid + step * 128; // 0..255 (对应 1024/4 个 float4)
      uint r = vec_idx / (BK / 4);
      uint c = (vec_idx % (BK / 4)) * 4;
      *reinterpret_cast<threadgroup float4*>(&As[r * BK + c]) =
          *reinterpret_cast<device const float4*>(&A[(base_m + r) * K + (k0 + c)]);
      *reinterpret_cast<threadgroup float4*>(&Bs[r * BN + c]) =
          *reinterpret_cast<device const float4*>(&B[(k0 + r) * N + (base_n + c)]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. 沿 BK=32 以步长 8 执行 4 轮硬件 8x8x8 矩阵乘累加
    for (uint kk = 0; kk < BK; kk += 8) {
      simdgroup_float8x8 a_frag[2], b_frag[2];
      for (uint i = 0; i < 2; ++i)
        simdgroup_load(a_frag[i], &As[(sg_row + i * 8) * BK + kk], BK);
      for (uint j = 0; j < 2; ++j)
        simdgroup_load(b_frag[j], &Bs[kk * BN + (sg_col + j * 8)], BN);

      for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j)
          simdgroup_multiply_accumulate(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 3. 将 2x2 个 8x8 结果块直接写回全局内存 C
  for (uint i = 0; i < 2; ++i)
    for (uint j = 0; j < 2; ++j)
      simdgroup_store(acc[i][j],
                      &C[(base_m + sg_row + i * 8) * N + (base_n + sg_col + j * 8)],
                      N);
}
```

## 五、Xcode Metal Debugger、Instruments 与 CLI 剖析排障工程手册

在 Apple Silicon 上调优 Metal 核函数时，切忌“盲改代码、只看端到端秒表”。以下三层工具构成了完整的生产级诊断闭环：

### 5.1 Xcode Metal Debugger（`.gputrace` 硬件计数器诊断）

按照 `gemm_perf_studies.mm` 第 187–195 行嵌入 `MTLCaptureManager` 并运行 `MTL_CAPTURE_ENABLED=1 ./gemm_perf_studies` 生成 `.gputrace` 后，在 Xcode 中打开并点击 **Replay → Show Performance / Counters**，重点按以下决策树判读五大硬件计数器：

| Xcode 硬件计数器 | 异常现象 | 底层硬件根因 | 针对性优化动作 |
| :--- | :--- | :--- | :--- |
| **`Occupancy` (% Shader Core Resources)** | 长期低于 30%–40% | 单线程寄存器用量过高或 `threadgroup` 静态分配接近 32 KB 导致活跃 Simdgroup 槽位锐减 | 减少局部变量生命周期、降低每线程累加器数量、或启用 M3/M4 硬件 |
| **`GPU Read/Write Bandwidth`** | 远低于芯片峰值（如 M1 Pro 上仅 48 GiB/s vs 200 GB/s） | 非合并大步长访存（Cache Line 利用率低）或请求发射不足无法掩盖主存延迟 | 沿连续内存维重组 Simdgroup 访存、升级 128-bit `float4`/`half8` 向量加载 |
| **`GPU Main Memory Limiter`** | 显著高于 ALU Limiter（如 >70%） | 内核处于 Memory-Bound 状态 | 引入 `threadgroup` 共享内存分块复用、寄存器分块（`mat4`）或量化权重（INT8/INT4） |
| **`ALU` / `F32` / `F16 Utilization`** | 接近 80%–95% 且 Memory Limiter 低 | 已成功到达 Compute-Bound 区间 | 改用 `simdgroup_matrix` 硬件矩阵单元、用 `half`/`bfloat` 替代 `float`、用多项式替代高延迟超越函数 |
| **Shader Source Line-Level Cost** | 某行整数除法 `/`、取模 `%` 或 `sin/cos` 占比极高 | Apple GPU 整数除法与部分超越函数需多条软件展开指令 | 将 2 的幂次除法改为位移 `>>`、预计算倒数乘法、展开定长循环 `#pragma unroll` |

### 5.2 Instruments — Metal System Trace（CPU-GPU 调度气泡分析）

Xcode `.gputrace` 擅长单核微架构分析，但若 PyTorch 模型中存在大量极小算子，瓶颈往往不在单个 GPU 核内部，而在 **CPU Command Encoding 延迟与同步气泡**：
- 启动 Xcode 内置的 **Instruments → Metal System Trace** 模板录制进程；
- 在时间轴中同时展开 **Metal Application（CPU 编码线程）**、**Command Buffers** 与 **GPU Hardware Execution** 三条轨道；
- 若 GPU 轨道存在明显空白间隙且 CPU 线程忙于编码，说明存在 **CPU-Bound Dispatch 瓶颈**（例如每次迭代都同步 `waitUntilCompleted` 或未将相邻逐元素算子融合进同一个核函数/Command Buffer）。

### 5.3 命令行安全网：`MTL_SHADER_VALIDATION` 与准确计时规范

1. **越界与非法内存访问定位（Slide 10 实战）**：
   ```bash
   MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1 python my_mps_test.py
   ```
   Metal 运行时会在编译器层面向每个 `device` / `threadgroup` 访存指令插入边界校验插桩，一旦触发越界立即输出非法字节偏移、缓冲区总字节数以及精准到行号的 MSL 栈帧（如 `sum_sincos<float>() - /program_source:9:20`）。注意该模式有显著运行开销，仅用于调试与 CI 单元测试，切勿在基准测试时开启。
2. **命令行墙钟计时规范（Slide 9 实战）**：
   - 在 PyTorch MPS 中必须在计时窗口结束前调用 `torch.mps.synchronize()`；
   - 在原生 Objective-C++ 基准测试中，应将**预热（Warmup）**与计时分离，且尽量将多次核函数派发编码进同一个或多个连续提交的 Command Buffer 后在循环外统一 `waitUntilCompleted`，以便将纯 GPU 执行时间与单次 CPU Commit/Sync 延迟（通常约 30–80 μs）解耦。

<div class="callout" markdown="1">
<strong>PyTorch MPS 与原生 Metal 开发的 4 个高频工程坑</strong><br/>
1. <strong>忘记 <code>@autoreleasepool</code></strong>：Objective-C++ 基准循环（如 <code>measure_time(200, do_compute)</code>）中每次创建的 <code>MTLCommandBuffer</code> 与 <code>MTLComputeCommandEncoder</code> 都是自动释放对象；缺少 <code>@autoreleasepool</code> 会导致循环期间对象无法回收，触发内存飙升甚至 OOM。<br/>
2. <strong><code>uint3</code> / <code>float3</code> 的 16 字节对齐陷阱</strong>：MSL 中 <code>uint3</code> 的 <code>sizeof</code> 和 <code>alignof</code> 均为 <strong>16 字节</strong>（不是 12 字节！）。若宿主机传 3 个 <code>uint32_t</code>（12 字节），<code>MTL_SHADER_VALIDATION</code> 会直接报常量缓冲区长度越界。<code>gemm_perf_studies.mm</code> 特意构造 4 元素向量 <code>{M, K, N, 0}</code> 正是为了满足 16 字节对齐。<br/>
3. <strong><code>bfloat</code> 支持的语言版本门槛</strong>：原生 <code>bfloat</code> / <code>bfloat4</code> 类型需要 <code>MTLLanguageVersion3_1</code>（macOS 14 Sonoma + Xcode 15 及以上）以及 Apple9（M3）或兼容软件模拟路径；在较旧环境需显式通过 <code>uint16_t</code> 移位转换 <code>float</code>。<br/>
4. <strong>MACs 与 FLOPs 统计口径混淆</strong>：阅读 <code>gemm_perf_studies.mm</code> 或社区基准时务必核对分子是 <code>M*N*K</code>（MACs）还是 <code>2*M*N*K</code>（标准 GEMM FLOPs），否则与理论峰值 TFLOPs 对比会产生 $2\times$ 误判。
</div>

## 六、深度推导与自测实战

{% details 自测实战 1：从 Xcode 实测数据反推缓存放大系数与真实硬件极限 %}
**题目**：在 Slide 16 的 Apple M1 Pro（统一内存理论峰值带宽 $200\text{ GB/s} \approx 186.26\text{ GiB/s}$）Xcode 剖析截图中，优化后的 `int8pack_mm_bfloat` 在维度 $M = 32,\ N = 4128,\ K = 4096$ 下运行总耗时为 **$6.358\text{ ms}$**，实测平均 **GPU Read Bandwidth = $91.0379\text{ GiB/s}$**，**GPU Write Bandwidth = $0.5271\text{ GiB/s}$**。请定量计算：
1. 该次 Dispatch 实际从统一内存读取的总数据量是多少 MiB？
2. 对比该 `int8` 权重 + `bf16` 激活矩阵乘的理论最小读取量，当前的**缓存流量放大系数（Memory Traffic Amplification Factor）**大约是多少？
3. 结合该数值，指出进一步将耗时压进 $1\text{ ms}$ 以内的核心瓶颈是什么？

**分步解答**：
1. **实际读取总流量计算**：
   $$Q_{\text{actual, read}} = 91.0379\text{ GiB/s} \times 6.358 \times 10^{-3}\text{ s} \approx 0.5788\text{ GiB} \approx 592.7\text{ MiB}$$
   写出总流量：
   $$Q_{\text{actual, write}} = 0.5271\text{ GiB/s} \times 6.358 \times 10^{-3}\text{ s} \approx 3.43\text{ MiB}$$
   *(注：若该 `.gputrace` 单次捕获窗口内包含多轮循环或多个子阶段 Dispatch，则应除以捕获窗口内的矩阵乘调用次数；以单次矩阵乘的带宽效率结构来分析同样成立。)*

2. **单次矩阵乘的理论最小读取量**：
   - 激活矩阵 $A$（BF16，$32 \times 4096 \times 2\text{ B}$）$= 262{,}144\text{ B} = 0.25\text{ MiB}$；
   - 打包权重 $B$（INT8，$4128 \times 4096 \times 1\text{ B}$）$= 16{,}908{,}288\text{ B} \approx 16.125\text{ MiB}$；
   - 量化缩放因子（例如按行或按 group=32 存储 BF16/FP32 scales）$< 1\text{ MiB}$；
   - 理论最小读流量 $Q_{\min} \approx 16.4\text{ MiB}$（单次），单次写流量 $C$（BF16，$32 \times 4128 \times 2\text{ B}$）$\approx 0.252\text{ MiB}$。

   对比实际写入量 $3.43\text{ MiB} \div 0.252\text{ MiB} \approx 13.6$（或在捕获窗口内包含约 13–14 个相邻层/批次调用），单次有效读流量约为 $592.7 / 13.6 \approx 43.6\text{ MiB}$，对应的**主存读放大系数约为 $43.6 / 16.4 \approx 2.66\times$**；而单次读带宽 $91.04\text{ GiB/s}$ 仅占 M1 Pro 理论峰值 $186.26\text{ GiB/s}$ 的 **$48.9\%$**。

3. **进一步优化方向**：
   - **消除权重重复加载（将放大系数从 $\sim 2.66\times$ 压至 $1.0\times$）**：在 $M=32$ 维度上对权重 $B$ 做共享分块——将反量化后的权重子块驻留在 `threadgroup` 内存或寄存器中，一次性与全部 32 行激活 $A$ 相乘（直接映射为 4 个 $8\times 8$ `simdgroup_matrix` 高度），确保 16.1 MiB 的 INT8 权重整个内核仅从主存读取一次；
   - **推高主存通道饱和度（从 91 GiB/s 向 160–175 GiB/s 逼近）**：采用 128-bit 对齐的 `uint4` 一次性读取 16 个 INT8 权重，配合双缓冲与更高活跃 Simdgroup 数量隐藏 LPDDR5 访问延迟。若按 160 GiB/s、放大系数 $1.0\times$ 估算，单次矩阵乘极限耗时可达 $16.4\text{ MiB} / 160\text{ GiB/s} \approx 0.10\text{ ms}$！
{% enddetails %}

{% details 自测实战 2：将 `gemm_perf_studies.mm` 改写为支持任意维度且采用 Simdgroup 归约的高效 GemV 内核 %}
**题目**：`gemm_perf_studies.mm` 中的 `vec4_gemm` 与 `mat4_gemm` 存在两个明显局限：（1）假设 $K$ 和 $N$ 严格被 4 整除；（2）相邻线程沿 $N$ 维分布，导致读取列主序矩阵 $B$ 时步长高达 `K * sizeof(float)` 字节，发生严重非合并访存。请设计一个基于 **Simdgroup（32 线程）沿 $K$ 维协作合并访存 + `simd_sum()` 归约**的 MSL 核函数，支持任意 $K$ 值（含非 4 整除尾部），并分析其内存合并度与派发配置。

**设计与推导**：
1. **线程映射策略**：
   - 每个 **Simdgroup（32 线程）** 负责计算一个输出元素 $C_{m, n}$（或者让单个 Threadgroup 包含 4 个 Simdgroup = 128 线程，同时计算 4 个相邻输出列）；
   - 令 `lane = [[thread_index_in_simdgroup]]`（$0 \dots 31$），则同一时刻 32 个线程访问 `B_row[k + lane]`（向量化后访问 `B_row_vec4[k4 + lane]`），地址跨度从 `4 * K` 字节骤降为 **连续的 16 字节步长（单次合并加载 512 字节 = 4 条完整缓存行，合并效率 100%）**；
   - 向量化主循环覆盖 `k4_end = K / 4`，剩余 `K % 4` 个标量尾部仅由 `lane < (K % 4)` 的前几个线程顺手累加，完全避免主循环内的分支发散！

2. **完整 MSL 实现**：
```cpp
#include <metal_stdlib>
using namespace metal;

// A: [M, K] 行主序; B: [N, K] 行主序 (即 KxN 列主序); C: [M, N] 行主序
// 派发配置:
//   threadsPerThreadgroup = MTLSizeMake(32, 4, 1)  // x=32 (1 Simdgroup沿K), y=4 (每组处理4个N)
//   threadgroupsPerGrid   = MTLSizeMake((N + 3) / 4, M, 1)
kernel void gemm_simd_reduce_safe(
    device const float* A [[buffer(0)]],
    device const float* B [[buffer(1)]],
    device float* C       [[buffer(2)]],
    constant uint3& dims  [[buffer(3)]], // x=M, y=K, z=N
    uint2 tgid            [[threadgroup_position_in_grid]],
    uint2 tid_in_tg       [[thread_position_in_threadgroup]],
    uint lane             [[thread_index_in_simdgroup]]) {

  const uint M = dims.x, K = dims.y, N = dims.z;
  const uint m = tgid.y;
  const uint n = tgid.x * 4 + tid_in_tg.y;
  if (m >= M || n >= N) return;

  device const float* a_row = A + m * K;
  device const float* b_row = B + n * K;

  const uint k_vec = K / 4;
  device const float4* a_vec = reinterpret_cast<device const float4*>(a_row);
  device const float4* b_vec = reinterpret_cast<device const float4*>(b_row);

  float acc = 0.0f;
  // 32 个 lane 沿 K 维连续步进，每次合并读取 32 * 16B = 512B
  for (uint k = lane; k < k_vec; k += 32) {
    acc += dot(a_vec[k], b_vec[k]);
  }

  // 处理 K % 4 的非对齐尾部元素（最多 3 个标量）
  const uint tail_start = k_vec * 4;
  if (tail_start + lane < K) {
    acc += a_row[tail_start + lane] * b_row[tail_start + lane];
  }

  // 硬件级 Simdgroup 内部全归约（无需 threadgroup 共享内存与显式 barrier）
  acc = simd_sum(acc);

  if (lane == 0) {
    C[m * N + n] = acc;
  }
}
```
*(注：当 `a_row` 或 `b_row` 起始地址因 $K$ 非 4 整除而不满足 16 字节对齐时，不能直接 `reinterpret_cast<float4*>`，需改用 4 次标量加载或逐行对齐，或者直接将循环写为 `for (uint k = lane; k < K; k += 32)`——即使在标量合并访问下，32 个 lane 也能完美合并为单条 128B 缓存行读取！)*
{% enddetails %}

{% details 自测实战 3：完成 Slide 18 挑战——在 PyTorch MPS 上实现数值稳定的 `torch.special.i0` Metal 核函数 %}
**题目**：Slide 18 给出了零阶第一类修正贝塞尔函数 `torch.special.i0` 的级数定义：
$$I_0(x) = \sum_{k=0}^{\infty} \frac{(x^2 / 4)^k}{(k!)^2}$$
请回答：
1. 为什么不能直接在 Metal FP32 核函数中按定义循环计算 $(x^2/4)^k / (k!)^2$ 直到收敛？
2. 参考 Cephes 数学库与 PyTorch PR #137849 的工程实现，如何通过分段多项式逼近在无分支、低延迟条件下达到 FP32 全精度（$< 1\text{–}2\text{ ULP}$）？请写出完整的模板化 Metal 核函数。

**数值分析与 MSL 实现**：
1. **直接级数展开的数值失效**：
   - **分子分母急速上溢**：当 $x = 20$ 时，第 $k = 20$ 项分子为 $(100)^{20} = 10^{40}$，分母 $(20!)^2 \approx 5.9 \times 10^{36}$，两者双双超过 FP32 最大正规数 $3.4 \times 10^{38}$ 产生 `Inf / Inf = NaN`！
   - **迭代慢收敛与发散**：即使改用递推关系 $t_k = t_{k-1} \cdot \frac{x^2}{4k^2}$ 避免分子分母独立溢出，当 $x = 50$ 时需要超过 $k > 60$ 次迭代才能收敛，导致严重的 GPU 线程分歧（Warp/Simdgroup Divergence，一个大 $x$ 拖慢整个 Simdgroup 的 32 条通道）。

2. **Cephes / PyTorch 分段 Chebyshev 多项式逼近原理**：
   利用偶函数性质 $I_0(-x) = I_0(x)$，令 $a = |x|$，将定义域切分为两段：
   - **小自变量区间（$a \le 3.75$）**：令 $t = (a / 3.75)^2 \in [0, 1]$，直接用 6 次 Horner 多项式精确逼近：
     $$I_0(x) \approx P_6(t) = 1.0 + t\left(3.5156229 + t\left(3.0899424 + t\left(1.2067492 + t\left(0.2659732 + t\left(0.0360768 + 0.0045813\,t\right)\right)\right)\right)\right)$$
   - **大自变量区间（$a > 3.75$）**：利用渐近展开特性 $I_0(a) \sim \frac{e^a}{\sqrt{2\pi a}} \left(1 + O(1/a)\right)$，令 $u = 3.75 / a \in (0, 1)$，用 8 次 Horner 多项式逼近 $e^{-a}\sqrt{a}\,I_0(a)$：
     $$I_0(x) \approx \frac{e^{a}}{\sqrt{a}} Q_8(u)$$
     注意当 $a$ 接近 FP32 溢出边界（$a > 88.72$）时直接计算 `exp(a)` 会先溢出为 `Inf` 再除以 $\sqrt{a}$ 导致过早饱和；生产实现（如 PyTorch `i0`）会用 `float h = exp(0.5f * a); res = (h * (poly / sqrt(a))) * h;` 将指数拆半，确保在 $a \in [88.72, 91.9]$ 的边界区间依然精确不溢出！

3. **完整模板化 MSL 核函数（支持 `float` / `half` / `bfloat` 实例化）**：
```cpp
#include <metal_stdlib>
using namespace metal;

inline float i0_fp32(float x) {
  const float ax = fabs(x);
  if (ax <= 3.75f) {
    const float y = (ax / 3.75f);
    const float t = y * y;
    // Horner 法则：单指令 FMA 链，零除零与溢出风险
    return 1.0f + t * (3.5156229f
                + t * (3.0899424f
                + t * (1.2067492f
                + t * (0.2659732f
                + t * (0.0360768f
                + t *  0.0045813f)))));
  } else {
    const float u = 3.75f / ax;
    const float poly = 0.39894228f
               + u * ( 0.01328592f
               + u * ( 0.00225319f
               + u * (-0.00157565f
               + u * ( 0.00916281f
               + u * (-0.02057706f
               + u * ( 0.02635537f
               + u * (-0.01647633f
               + u *   0.00392377f)))))));
    // 拆分 exp(ax) = exp(0.5*ax) * exp(0.5*ax) 避免 ax in [88.72, 91.9] 提前溢出
    const float half_exp = exp(0.5f * ax);
    return (half_exp * (poly * rsqrt(ax))) * half_exp;
  }
}

template <typename T>
kernel void i0_kernel(device const T* input [[buffer(0)]],
                      device T* output      [[buffer(1)]],
                      uint idx              [[thread_position_in_grid]]) {
  output[idx] = static_cast<T>(i0_fp32(static_cast<float>(input[idx])));
}

template [[host_name("i0_float")]]  kernel void i0_kernel<float>(device const float*, device float*, uint);
template [[host_name("i0_half")]]   kernel void i0_kernel<half>(device const half*, device half*, uint);
template [[host_name("i0_bfloat")]] kernel void i0_kernel<bfloat>(device const bfloat*, device bfloat*, uint);
```
该实现完全采用 FMA Horner 多项式与单指令 `rsqrt(ax)`，无循环、无发散，只需通过 `MetalShaderLibrary` 注册进 PyTorch ATen MPS（沿用 Slide 7 的 `mtl_setBuffer` + `mtl_dispatch1DJob` 模板）即可跑满 Apple GPU 的逐元素内存带宽。
{% enddetails %}
