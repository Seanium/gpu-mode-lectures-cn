本精学指南从**微架构吞吐定量推导、整数数值边界证明、Roofline 内存墙解析与编译器代码生成（`ptxas` / SASS）**四个维度，彻底拆解 GPU MODE Lecture 42/43（Erik Schultheis）：为什么在 Turing（`sm_75`）上仅凭纯 CUDA C++ 与 `nvcuda::wmma` 就能将 INT8 GEMM 加速 $8.3\times$ 以上；`IDP4A`（`dp4a`）与 `IMMA` Tensor Core 之间 $8\times$ 的算力鸿沟来自何处；以及纯 C++ WMMA 相对手写内联 PTX `mma.sync + ldmatrix` 的能力边界究竟画在哪里。

---

## 1. 系统定位与学习地图：Turing INT8 GEMM 在 GPU 算子栈中的坐标

在现代 AI 基础设施的 GEMM 优化演进谱系中，不同硬件世代与编程抽象层构成了一条清晰的阶梯：

| 抽象层级 | 代表原语 / API | 目标架构 | 控制粒度 | 典型可达利用率（相对 cuBLASLt） | 核心工程代价 |
|---|---|---|---|---|---|
| 标量 CUDA Core | `int32 += int8 * int8` (`IMAD`) | 全世代 | 单线程标量 | $< 1\%$ | 无向量化，指令与吞吐极低 |
| 整数 SIMD 路径 | `__dp4a()` (`IDP.4A`) | Pascal (`sm_61`)+ | 单线程 4-way 点积 | $\sim 10\%\text{–}15\%$（受限于 CUDA Core 算力） | 无法调用 Tensor Core 矩阵阵列 |
| **高层 C++ Tensor Core（本讲主线）** | **`nvcuda::wmma` + 布局预重排** | **Turing (`sm_75`)+** | **Warp 级 `16×16×16` 不透明 Fragment** | **Part I $\sim 40\%$；Part II $\sim 70\%\text{–}85\%$** | **零内联汇编，受限于 Fragment 不透明性** |
| 底层 PTX Tensor Core | `mma.sync` + `ldmatrix` + XOR Swizzle | Turing (`sm_75`)+ | Warp 级已知寄存器布局 `m8n8k16`/`m16n8k16` | $\sim 90\%\text{–}98\%$ | 需编写内联 PTX，手工管理寄存器/共享内存布局 |
| 现代异步管线 | `cp.async` / TMA + `wgmma` + Warp Specialization | Ampere (`sm_80`) / Hopper (`sm_90`) | Warp Group（128 线程）异步流水线 | $\sim 95\%\text{–}100\%$ | 架构特性高度耦合，状态机复杂 |

选择 **Turing（Quadro RTX 4000 / TU104，`sm_75`）** 作为教学沙箱具有极高的系统工程洞察力：它恰好是**第一代原生支持 INT8 Tensor Core（`IMMA`）**的架构，同时尚未引入 `cp.async`、TMA、Cluster 或 2:4 稀疏等高阶特性。把硬件变量收敛到最小集合后，所有性能波动都会干净地暴露在 **Coalescing（合并访存）、Register Tiling、Shared Memory Bank Conflict、Occupancy/Spilling 与指令降级（Lowering）** 这五条最底层的通用定律上。

---

## 2. INT8 确定性与 INT32 累加器防溢出数学证明

使用交互式低比特数值探索器对比 FP32、BF16、FP16、FP8 与整型量化格式在位宽、动态范围和量化步长上的根本差异：

<div data-widget="gm-quant-bits"></div>

### 2.1 为什么 INT8 GEMM 具有严格确定性，而浮点 GEMM 没有？

在浮点矩阵乘法中，每次乘加都会引入 IEEE 754 舍入操作 $\mathrm{fl}(\cdot)$，导致加法**不满足结合律**：

$$\mathrm{fl}\big(\mathrm{fl}(a + b) + c\big) \neq \mathrm{fl}\big(a + \mathrm{fl}(b + c)\big)$$

因此，改变分块维度 $K_{\text{tile}}$、启用 Split-K 并行归约、甚至改变 Tensor Core 内部 4-way 树状累加顺序，都会产生肉眼可见的 ULP 偏差。工程测试时不得不设定经验性的 `atol`/`rtol` 容差，极易掩盖低频边界 Bug。

相比之下，INT8 $\times$ INT8 $\to$ INT32 矩阵乘法在**未发生 32-bit 有符号溢出**的区间内，其加法在整数环 $\mathbb{Z}$ 上是**精确且严格满足结合律与交换律**的：

$$\sum_{l=1}^{K} a_{il} b_{lj} \equiv \sum_{b=1}^{K/K_{\text{tile}}} \left( \sum_{l \in \text{tile } b} a_{il} b_{lj} \right)$$

无论如何重构循环分块、Warp 划分或双缓冲调度，正确核函数的输出必须与参考解**按位完全一致（Bit-exact）**。

### 2.2 精确防溢出界限推导：$K < 131{,}072$

考虑有符号 8-bit 整数 `int8_t` 与有符号 32-bit 累加器 `int32_t`：

- `int8_t` 的取值范围为 $[-2^7,\; 2^7 - 1] = [-128,\; +127]$。
- 两个 `int8_t` 相乘的极值：
  - 最大正乘积：$(-128) \times (-128) = +16{,}384 = 2^{14}$；
  - 最小负乘积：$(-128) \times (+127) = -16{,}256$。
- `int32_t` 的表示范围为 $[-2^{31},\; 2^{31} - 1] = [-2{,}147{,}483{,}648,\; +2{,}147{,}483{,}647]$。

为了保证对**任意最坏情况输入矩阵**（例如 $A, B$ 全填 $-128$）在内积归约维度 $K$ 上绝不发生上溢，必须满足：

$$K \cdot (-128)^2 \le 2^{31} - 1 \iff K \cdot 2^{14} \le 2^{31} - 1$$

解得精确上界：

$$K \le \left\lfloor \frac{2^{31} - 1}{2^{14}} \right\rfloor = 2^{17} - 1 = 131{,}071 \quad \Longleftrightarrow \quad K < 131{,}072$$

不同量化截断约定下的精确防溢出界汇总如下：

| 输入与累加数据类型 | 单项乘积最大绝对值 | 累加器正上限 | 严格无溢出最大 $K$ |
|---|---|---|---|
| 有符号 `int8_t × int8_t → int32_t`（全范围 $[-128, 127]$） | $128^2 = 16{,}384$ | $2^{31} - 1$ | **$131{,}071$**（$K < 131{,}072$） |
| 对称量化 `int8_t × int8_t → int32_t`（截断至 $[-127, 127]$） | $127^2 = 16{,}129$ | $2^{31} - 1$ | **$133{,}144$** |
| 无符号 `uint8_t × uint8_t → uint32_t`（$[0, 255]$） | $255^2 = 65{,}025$ | $2^{32} - 1$ | **$66{,}050$** |
| 混合 `uint8_t × int8_t → int32_t`（如 AVX512-VNNI） | $255 \times 128 = 32{,}640$ | $2^{31} - 1$ | **$65{,}792$** |

在本讲的基准测试规模 $n = K = 15{,}040$ 下，$K$ 仅为上限 $131{,}071$ 的 $11.5\%$，因此即便是极端对抗性测试矩阵也绝不会溢出。同时注意在硬件层面，PTX/SASS `IMMA` 指令默认对 `s32` 采用模 $2^{32}$ 回绕累加（除非显式指定 `.satfinite` 饱和模式）；只要真值严格落在 $[-2^{31}, 2^{31}-1]$ 内，中间项也不会触发不可逆截断。

<div class="callout" markdown="1">
<strong>工程验证建议（Freivalds + 结构化矩阵组合拳）</strong>：针对 $n = 15040$ 级别的大矩阵，开发调试期不要每次都跑慢速 CPU 参考实现。推荐三层回归套件：① <strong>$32\times 32$ 单位阵与常量分块矩阵</strong>（秒级暴露索引/步长/转置错误的空间图案）；② <strong>Freivalds 随机投影检验</strong>（生成 $t = 10$ 个随机 $\{0, 1\}$ 向量 $x$，用 $O(n^2)$ 校验 $Cx = A(Bx)$，漏检率 $\le 2^{-10} < 10^{-3}$，整数精确判等零误报）；③ <strong>最终发布前与 `cublasLtMatmul` 做一次全量按位比对</strong>。
</div>

---

## 3. Turing 微架构深度剖析：`IDP4A`（`dp4a`）vs `IMMA` Tensor Core 的 $8\times$ 算力跃迁

为什么必须使用 Tensor Core，而不是在 CUDA Core 上用 `__dp4a` 写一个极致优化的 INT8 GEMM？下面我们直接从 **Turing TU104 SM 微架构**的每周期硬件吞吐算起。

### 3.1 Turing SM（`sm_75`）执行单元拓扑

一个 Turing SM 内部划分为 **4 个对称的子分区（SMSP, SM Sub-Partition）**，每个 SMSP 拥有独立的 Warp 调度器（Warp Scheduler）、指令分发单元（Dispatch Unit）与 16,384 个 32-bit 寄存器（全 SM 共 65,536 个 32-bit 寄存器）。每个 SM 的核心算术单元配置为：

- **64 个 FP32 Core**（每 SMSP 16 个）
- **64 个 INT32 Core**（每 SMSP 16 个，可与 FP32 并发双发射）
- **8 个 Turing Tensor Core**（每 SMSP 2 个，每个支持 FP16 / INT8 / INT4 / INT1 矩阵乘加）

```text
+================================================================================+
|                   NVIDIA Turing SM (sm_75, e.g. TU104)                         |
|           4 Sub-Partitions (SMSP)  |  65,536 x 32-bit Registers                |
+================================================================================+
|  [SMSP 0]  Warp Scheduler -> Register File (16K x 32-bit)                      |
|     |-- 16x FP32 Cores  : 16 FFMA/clk     =  32 FP32 FLOPs/clk                 |
|     |-- 16x INT32/IDP   :  8 IDP4A/clk*   =  32 MACs =  64 INT8 Ops/clk        |
|     |   (1 Warp IDP4A = 32 thds x 4 MACs  = 256 Ops/instr, issues in 4 clks)   |
|     |--  2x Tensor Cores: 256 INT8 MAC/clk= 512 INT8 Ops/clk                   |
|         (1 Warp IMMA.8816 = 8x8x16x2      = 2048 Ops/instr, issues in 4 clks!) |
+--------------------------------------------------------------------------------+
|  [SMSP 1]  (identical)   |  [SMSP 2]  (identical)   |  [SMSP 3]  (identical)   |
+================================================================================+
|   SM Aggregate Peak (4 SMSPs combined):                                        |
|   * FP32 FMA     :  64 MACs/clk  =   128 FLOPs/SM/clk  (1x baseline)           |
|   * INT8 IDP4A   : 128 MACs/clk* =   256 Ops/SM/clk    (2x FP32; 4x if 64/clk) |
|   * FP16 HMMA TC : 512 MACs/clk  = 1,024 FLOPs/SM/clk  (8x FP32)               |
|   * INT8 IMMA TC :1024 MACs/clk  = 2,048 Ops/SM/clk    (16x FP32 = 8x IDP4A!)  |
+================================================================================+
|   Unified L1 Data Cache / Shared Memory: 96 KB (32 KB or 64 KB Shared Mem)     |
+================================================================================+
  *注：单条 Warp 级指令层面，IMMA.8816 (2048 Ops/instr) 相对 IDP.4A (256 Ops/instr)
   亦具备严格的 8x 指令算术密度放大倍率。
```

### 3.2 逐项周期吞吐对比与 Quadro RTX 4000 的 114 TOPS 验算

1. **标量 INT32 路径（`IMAD`）**：
   - 64 条 INT32 MAC / SM / cycle = **128 Ops / SM / cycle**。
2. **`dp4a` 路径（SASS `IDP.4A`）**：
   - 每条 `dp4a` 指令在单个线程内执行 4 路 INT8 点积累加：$d = c + \sum_{r=0}^{3} a_r b_r$，即 **4 INT8 MACs = 8 INT8 Ops / 线程 / 指令**。
   - 对整个 32 线程的 Warp，发射一条 `IDP.4A` 指令产生 $32 \times 8 = \mathbf{256\text{ INT8 Ops / Warp 指令}}$。
   - 在 Turing `sm_75` 的 `IDP` 管线上（按 32 线程/SM/cycle，即每 SMSP 每 4 周期消化 1 条 Warp `IDP.4A`），整颗 SM 的吞吐为 $32 \times 4\text{ MACs} = 128\text{ MACs/SM/cycle} = \mathbf{256\text{ INT8 Ops/SM/cycle}}$（即便按 64 个 INT32 核的理论满宽上限计，也仅为 512 Ops/SM/cycle）。
3. **Turing Tensor Core INT8 路径（`wmma::mma_sync` $\to$ 4× `IMMA.8816`）**：
   - 单个 Turing Tensor Core 每周期可执行 **128 次 INT8 FMA = 256 INT8 Ops/cycle**（恰好是 FP16 64 FMA/cycle 的 $2\times$）。
   - 每 SM 拥有 8 个 Tensor Core $\implies$ **$8 \times 128 = 1024\text{ INT8 MACs/SM/cycle} = \mathbf{2048\text{ INT8 Ops/SM/cycle}}$**！
   - 相对 `IDP4A` 的 256 Ops/SM/cycle（以及指令密度 2048 Ops vs 256 Ops），Tensor Core 带来了整整 **$8\times$ 的算力与指令发射密度跃迁**！不仅算得快，而且每完成 2048 次运算只需发射 1 条 Warp 指令（读 3 个源寄存器操作数），极大缓解了寄存器文件读端口带宽（RF Read Bandwidth）与指令取指/译码瓶颈。
4. **反推 Quadro RTX 4000（TU104）的 Speed of Light**：
   - Quadro RTX 4000 配备 **36 个 SM**，Boost 频率约 **1.545 GHz**：
     $$\text{Peak INT8 TOPS} = 36\text{ SMs} \times 2048\text{ Ops/SM/cycle} \times 1.545 \times 10^9\text{ Hz} \approx \mathbf{113.91\text{ TOPS}} \approx \mathbf{114\text{ TOPS}}$$
   - 与讲义 Slide 28 给出的 **"Speed of Light is $\approx 114\text{ TOPS}$"** 严丝合缝！

---

## 4. 六步演进的 Roofline 与硬件剖析复盘

Quadro RTX 4000 配备 256-bit 位宽、13 Gbps 速率的 GDDR6 显存，理论显存带宽 $B_{\text{peak}} = 416\text{ GB/s}$。由此直接得出 INT8 Tensor Core 的 **Roofline 拐点（Ridge Point）**：

$$I_{\text{ridge}} = \frac{114 \times 10^{12}\text{ Ops/s}}{416 \times 10^9\text{ B/s}} \approx \mathbf{274\text{ Ops/Byte}}$$

而对于任意使用正方形输出瓦片 $T \times T$、单元素占 $1\text{ Byte}$ 的 INT8 GEMM，在不计 L2 跨块复用的理想流式访存模型下，其全局内存算术强度（Arithmetic Intensity）拥有一个极其简洁的闭式解：

$$I_{\text{INT8}}(T) = \frac{2 T^2 K}{(T K + K T) \cdot 1\text{ Byte}} = \mathbf{T\;\text{Ops/Byte}}$$

把讲义中的 6 个核函数版本逐一代入这个 Roofline 公式，每一步耗时跳变的底层物理原因立刻一目了然：

| 优化阶段 | 瓦片规模 $T$ | 理论全局 AI（Ops/B） | 内存墙理论上限（TOPS） | 实测 GEMM 耗时 | 实测算力（TOPS） | 主导瓶颈（Nsight Compute 诊断） |
|---|---|---|---|---|---|---|
| 1. `row-major`（朴素） | $16 \times 16$ | $\ll 16$（严重跨步浪费） | $< 6.66$ | 1482.5 ms | 4.59 | 非合并读导致 Sector 利用率极低，LSU 满队引发 **LG-Throttle** |
| 2. `col-major`（预转置 $B^T$） | $16 \times 16$ | $16$ | $6.66$（L2 略有加成） | 922.2 ms | 7.38 | 访存已合并，但无复用，贴着内存墙运行；单位 Selected 周期 Stall 仍高 |
| 3. `registers`（$3\times 3$ 寄存器分块） | $48 \times 48$ | $48$ | $19.97$ | 513.2 ms | 13.26 | 流量减为 $1/3$，LG-Throttle 骤降；72+ 累加器导致**低占有率** |
| 4. `smem`（9-Warp 共享内存） | $144 \times 144$ | $144$ | $59.90$（+L2 复用） | 331.9 ms | 20.50 | 2 Block/SM 引发**寄存器溢出** + 内层 `load_matrix_sync` 读 SMEM 过慢 |
| 5. `shuffle 1`（加载时洗牌） | $144 \times 144$ | $144$ | $59.90$ | 193.8 ms | 35.11 | 溢出消失、SMEM `LDS.64` 零冲突；但全局 `load_matrix_sync` 引发 **Long Scoreboard** |
| 6. `shuffle 2`（$O(n^2)$ 预洗牌） | $144 \times 144$ | $144$（+L2 复用） | $59.90+$ | **178.3 ms** | **38.16** | 全局/共享全链路 `LDG.64/STS.64/LDS.64` 线性化，达 **~40% SOL**；待双缓冲与大 Tile |

<div class="callout" markdown="1">
<strong>读懂 Nsight Compute Warp Stall 的铁律</strong>：讲义 Slide 36–38 揭示了初学者最常踩的 Profiling 误区——<code>Stall LG-Throttle</code> 等指标是按 <strong>cycles per Selected instruction</strong> 归一化的。当你把非合并访存修成合并访存后，总耗时从 1482 ms 降到 922 ms，分子（总停顿周期）和分母（发射指令数）同时缩小，导致归一化后的 Stall 柱状图看起来「毫无改善」。诊断优化是否生效，必须同时观察 <strong>总执行周期（Duration）、全局内存 Sector 传输字节数、指令总数（Inst Executed）</strong> 三项绝对指标，再结合归一化 Stall 占比寻找下一瓶颈。
</div>

---

## 5. 共享内存布局与零 Bank 冲突：`mma_load_direct`（`int2`）图解

为什么在 `smem` 版本中，明明已经把数据搬进了高带宽共享内存，速度却卡在 331.9 ms？核心原因在于 `wmma::load_matrix_sync(frag, &xx[idx][0], 16)` 面对原始的 $16 \times 16$ `int8_t` 行主序瓦片时存在双重劣化：

1. **Bank 冲突与窄位宽加载**：$16 \times 16$ `int8_t` 每行恰好 16 字节（占 4 个 4-byte Bank），因此第 $r$ 行与第 $r + 8$ 行精确落在**相同的 4 个 Bank** 上；`load_matrix_sync` 将元素分发给 32 个 lane 时，极易触发多路 Bank 冲突与额外的地址重排指令（`IMAD` / `PRMT`）。
2. **高寄存器压力触发 Spilling**：内层 $3 \times 3$ 循环内频繁展开 `load_matrix_sync` 生成大量临时地址寄存器，当要求每 SM 驻留 2 个 288 线程块（共 576 线程，每线程上限 $\approx 112$ 寄存器）以掩盖 `__syncthreads()` 延迟时，编译器被迫将部分变量溢出到 Local Memory（走 L1/L2 路径，重新推高 LG-Throttle）。

而 Erik Schultheis 的 **`mma_store_direct` / `mma_load_direct`** 巧妙利用「同一程序运行期内 WMMA 内部布局不变」的事实，彻底重构了共享内存中的瓦片布局：

```text
[方案 A: 原始 16x16 int8_t 共享内存布局 (ldd = 16 bytes)]
Byte Offset   0..3   4..7   8..11  12..15  |  16..19  20..23  24..27  28..31 ...
Shared Bank   B0     B1     B2     B3      |  B4      B5      B6      B7     ...
Row 0  (16B) [a0,0..a0,15 -> B0..B3  ]     | Row 1  [a1,0..a1,15 -> B4..B7  ]
Row 8  (16B) [a8,0..a8,15 -> B0..B3!!] <-- 同一 Bank! 跨行同时读取触发 Bank Conflict
--> 内层调用 load_matrix_sync: 生成复杂地址计算 + 窄 LDS + 寄存器溢出

================================================================================

[方案 B: Shuffle 1/2 线性 Fragment 布局 (32 lanes x int2 = 256 bytes / Fragment)]
             +--- Cycle 1: Half-Warp 0 (Lanes 0..15, 16 x 8B = 128B) ---+
Lane ID:     |  L0     L1     L2     ...    L14    L15                  |
Data (int2): | [8B]   [8B]   [8B]    ...   [8B]   [8B]                  |
Banks:       | B0,B1  B2,B3  B4,B5   ...  B28,29 B30,31  ==> 32/32 Banks, 0 冲突!
             +--- Cycle 2: Half-Warp 1 (Lanes 16..31, 16 x 8B = 128B) --+
Lane ID:     |  L16    L17    L18    ...    L30    L31                  |
Data (int2): | [8B]   [8B]   [8B]    ...   [8B]   [8B]                  |
Banks:       | B0,B1  B2,B3  B4,B5   ...  B28,29 B30,31  ==> 32/32 Banks, 0 冲突!
--> 内层调用 mma_load_direct: 单条 LDS.64 (每线程 1 条指令), 0 Bank Conflict, 0 Spilling!
```

在 `shuffle 2` 中，通过 `swizzle_kernel_a` / `swizzle_kernel_b` 将 $O(n^2)$ 的首次 `load_matrix_sync` 洗牌搬到主核函数之外后，主循环里的全局加载也退化为 `mma_load_direct`（32 个 lane 连续读取 256 字节 = 两个完全对齐的 128 字节 L1 Cache Line = 8 个满载的 32 字节 L2 Sector），**L1/L2 合并效率直接拉满至 100%**！

---

## 6. 为什么纯 C++ `nvcuda::wmma` 会遇到天花板？对比 `mma.sync` + `ldmatrix`

本讲标题极具启发性：*Using Tensorcores without Inline Assembly*。一个自然而关键的工程问题是：**如果不写内联 PTX 汇编，纯 C++ WMMA 究竟能追到 cuBLASLt 的百分之多少？剩下的差距卡在哪些硬件壁垒上？**

### 6.1 纯 C++ WMMA 的实际天花板：~70%–85% cuBLASLt

在 Part I（尚无双缓冲、块尺寸仅 $144 \times 144$、访存仅 64-bit `int2`）中，纯 C++ WMMA 已达到 ~40% SOL。叠加 Part II 的四项纯 C++ 手段后：
1. **Shared Memory + Register 双缓冲（Double Buffering）**：用两套 `xx[2][...]` / `yy[2][...]` 与两套寄存器 Fragment 掩盖全局加载的 Long Scoreboard 延迟；
2. **更大块分块（如 $128 \times 256 \times 64$ 或 $256 \times 128 \times 64$）+ L2 Block Swizzling**：将全局算术强度推过 $I_{\text{ridge}} \approx 274\text{ Ops/Byte}$；
3. **128-bit `int4` 满宽向量化**：沿 $K$ 维度每次合并加载 2 个连续 Fragment（每 lane 16 字节 `LDG.128` / `STS.128` / `LDS.128`）；
4. **手工交错加载与 MMA 指令序列**（配合 `#pragma unroll`）。

无需一行内联汇编，纯 CUDA C++ WMMA 即可稳定达到 **cuBLASLt 实测吞吐的 70%–85%**。

### 6.2 最后 15%–30% 的硬墙：为何工业库（CUTLASS / cuBLASLt）转向 `mma.sync` + `ldmatrix`

| 维度 | `nvcuda::wmma`（纯 C++） | PTX `mma.sync` + `ldmatrix`（CUTLASS / cuBLASLt） | 性能与功能影响 |
|---|---|---|---|
| **Fragment 寄存器布局** | **不透明（Unspecified）**，标准禁止直接按行列索引 `frag.x` | **PTX ISA 严格文档化**，精确规定每个 lane 持有哪几个 `(row, col)` 元素 | WMMA 无法做寄存器级自定义变换 |
| **Epilogue 融合能力** | **无法在寄存器中融合** Per-Channel 反量化缩放、Bias 加法、ReLU/GeLU 等；必须先 `store_matrix_sync` 写回 Shared Memory 中转（Staging），再读回计算 | 直接在寄存器中按已知 `(row, col)` 映射完成 `fp32_out = scale_m[r] * scale_n[c] * int32_acc + bias[c]`，单次合并写回全局内存 | WMMA 融合算子额外消耗 SMEM 容量、带宽与 `__syncthreads()` |
| **共享内存加载指令** | 依赖编译器将 `load_matrix_sync` 降级，常产生次优 `LDS`；借助 `mma_load_direct` 规避后仍需 $O(n^2)$ 离线预洗牌（对动态激活矩阵 $A$ 仍有额外写回/重读显存开销） | 原生调用 Turing 新增的 **`ldmatrix`（SASS `LDSM`）** 硬件指令 + **XOR Swizzled Shared Memory**，无需任何离线预洗牌即可零冲突一步加载并硬件转置到位 | `LDSM` 直接省去 $O(n^2)$ 预处理核函数与额外显存占用 |
| **矩阵原子粒度** | INT8 仅暴露 `16×16×16`（及 `32×8×16`、`8×32×16`），单 Fragment 占 8 个累加器，做 $3\times 3$ 需 72 寄存器 | 暴露更细粒度的 **`m8n8k16`（`IMMA.8816`）** 原语（单条仅 2 个 `int32` 累加器/线程），允许更灵活的非对称 Warp Tile（如 $64 \times 64$ 精确控寄存器） | 更优的寄存器分配与双缓冲空间，避免 Spilling |
| **流水线与记分牌控制** | 依赖 `ptxas` 启发式重排，难以精确控制 `LDG`/`LDS`/`IMMA` 发射节拍 | 配合细粒度 `mma.sync` 与 `ldmatrix` 原子交错调度，最大化隐藏 `LDS` 到 `IMMA` 的 Short Scoreboard 延迟 | 榨干最后 15%–20% Tensor Core 发射槽位 |

<div class="callout" markdown="1">
<strong>何时用纯 C++ WMMA，何时上 PTX `mma.sync` / CuTe？</strong>
<ul>
  <li><strong>教学、快速原型、固定权重静态预重排场景</strong>：纯 C++ WMMA + <code>mma_load_direct</code> 是极佳的工程甜点（Sweet Spot）——代码量不到 150 行，可读性极高，且离线预洗牌权重 $W$ 在推理阶段只需做一次（摊销为零），就能拿到 70%+ 极致性能。</li>
  <li><strong>生产级大模型推理/训练（动态激活 + 复杂 Epilogue 融合 + 变长/非对齐矩阵）</strong>：由于激活矩阵 $A$ 在层间实时变化，无法承受额外全局读写预洗牌，且必须融合反量化/残差/激活函数，此时应采用 <strong>CUTLASS / CuTe（底层封装 `mma.sync` + `ldmatrix` + XOR Swizzle）</strong>。</li>
</ul>
</div>

---

## 7. 深度推导与硬件自测题

{% details 自测题 1：Roofline 拐点与最小无 L2 依赖 Block Tile 推导 %}
**题目**：在 Quadro RTX 4000（TU104，36 SMs，1.545 GHz Boost，GDDR6 带宽 $416\text{ GB/s}$）上执行 INT8 GEMM（$A \in \mathbb{I}_8^{M \times K},\; B \in \mathbb{I}_8^{K \times N} \to C \in \mathbb{I}_{32}^{M \times N}$）。
1. 若每个 Thread Block 计算非正方形的输出瓦片 $B_M \times B_N$（忽略输出 $C$ 写回开销，仅计沿 $K$ 维加载 $A, B$），推导其全局内存算术强度 $I(B_M, B_N)$（单位：Ops/Byte）。
2. 当限制共享内存单次缓存瓦片容量 $S = (B_M + B_N) \cdot B_K \le 16{,}384\text{ Bytes}$（为双缓冲留出空间，且 $B_K = 32$）时，怎样选择 $(B_M, B_N)$ 使算术强度最大化？此时是否已经跨过 RTX 4000 的 Roofline 拐点 $I_{\text{ridge}} \approx 274\text{ Ops/Byte}$？

**解析**：
1. 整个 Block 沿 $K$ 维完成计算需执行 $2 B_M B_N K$ 次 INT8 运算，从全局内存读取 $(B_M K + B_N K) \times 1\text{ Byte}$ 数据，故算术强度为：
   $$I(B_M, B_N) = \frac{2 B_M B_N K}{(B_M + B_N) K} = \frac{2 B_M B_N}{B_M + B_N}\;\text{Ops/Byte}$$
   即 $B_M$ 与 $B_N$ 的**调和平均数**！
2. 给定单缓冲约束 $(B_M + B_N) \cdot 32 \le 16{,}384 \implies B_M + B_N \le 512$。由均值不等式，在和定值 $B_M + B_N = 512$ 下，积 $B_M B_N$ 在正方形 **$B_M = B_N = 256$** 时取最大值：
   $$I_{\max} = \frac{2 \times 256 \times 256}{256 + 256} = \mathbf{256\;\text{Ops/Byte}}$$
   对比 Roofline 拐点 $I_{\text{ridge}} = 114{,}000 / 416 \approx 274\text{ Ops/Byte}$，即使将单缓冲拉到 $256 \times 256 \times 32$（双缓冲合计 32 KB，正好契合 Turing 64 KB Shared Memory 下 2 Block/SM 的容量预算！），单靠 Block 内共享内存复用仅达 256 Ops/Byte，距 274 Ops/Byte 仍差最后 7%——这正是为什么工业级 GEMM 还要配合 **L2 Cache CTA Swizzling**（让同一时间波次内相邻的 Thread Block 共享相同的 $A$ 行块或 $B$ 列块，利用 TU104 的 4 MB L2 缓存将有效 DRAM 流量再降 $2\times\text{–}3\times$），从而彻底跨越计算受限区！
{% enddetails %}

{% details 自测题 2：Shared Memory Bank 冲突精确证明 —— `mma_load_direct` vs 原始 16×16 布局 %}
**题目**：NVIDIA Turing 的共享内存由 32 个宽 4 字节的 Bank 组成，字节地址 `addr` 对应的 Bank 编号为 $\text{bank}(\text{addr}) = \lfloor \text{addr} / 4 \rfloor \bmod 32$。
1. 证明 `mma_load_direct` 中 `reinterpret_cast<int2 *>(source)[lane_id]`（要求 `source` 至少 8 字节对齐）在执行 `LDS.64` 时严格满足 **0 Bank Conflict**。
2. 假设不采用 `mma_load_direct`，而是在共享内存中存放原始 $16 \times 16$ `int8_t` 矩阵（行步长 `ldd = 16` 字节），如果 Warp 内前 16 个线程（`lane_id = 0..15`）同时按列读取第 0 列到第 3 列的 4 字节打包数据（即线程 $t$ 读取第 $t$ 行的前 4 个字节 `row = t, byte_offset = 16 * t`），请计算会产生几路 Bank 冲突？如何通过最简单的 Padding 消除该冲突？

**解析**：
1. 设基地址 `source` 落在 Bank $b_0$（8 字节对齐意味着 $b_0$ 为偶数）。Turing 硬件对 64-bit 共享内存事务（`LDS.64`）按半 Warp（Half-Warp）分两拍服务：
   - **第 1 拍（`lane_id` $t \in \{0, 1, \dots, 15\}$）**：线程 $t$ 访问字节偏移 $8t \dots 8t+7$，占用两个连续 Bank：
     $$b_1(t) = (b_0 + 2t) \bmod 32, \qquad b_2(t) = (b_0 + 2t + 1) \bmod 32$$
     由于 $t$ 取遍 $0 \dots 15$，$2t$ 取遍 $0, 2, 4, \dots, 30$，$2t+1$ 取遍 $1, 3, 5, \dots, 31$。32 个请求精确双射到全部 32 个不同 Bank，冲突路数 = **0**。
   - **第 2 拍（`lane_id` $t \in \{16, 17, \dots, 31\}$）**：令 $t' = t - 16 \in \{0 \dots 15\}$，同理精确双射到全部 32 个 Bank，冲突路数 = **0**。
2. 当 `ldd = 16` 字节且线程 $t \in \{0..15\}$ 读取地址 $16t$（宽 4 字节）时，Bank 编号为：
   $$\text{bank}(t) = \left\lfloor \frac{16t}{4} \right\rfloor \bmod 32 = (4t) \bmod 32$$
   当 $t$ 与 $t + 8$ 相差 8 时，$4(t + 8) \equiv 4t \pmod{32}$！因此线程对 $(0, 8), (1, 9), \dots, (7, 15)$ 两两碰撞在同一个 Bank 上，产生 **2-way Bank 冲突**（如果 32 个线程按同样跨步读 32 行，则是 **4-way Bank 冲突**）。
   - **Padding 消除方案**：将行步长增加 4 字节（或 16 字节以保持 `wmma` 16 字节对齐要求！注意 `wmma::load_matrix_sync` 对 `int8_t` 要求 `ldm` 必须是 **16 的倍数**，所以不能简单 +4，而需改为 `ldd = 32` 字节时反而会变成 4-way 冲突——实际对 16 字节对齐的 `int8_t` 行，只有当 `ldd = 16 + 16 = 32` 时 $\gcd(8, 32) = 8$ 冲突更严重，唯有 **`ldd = 16 + 4 = 20`（不满足 WMMA 对齐）** 或 **对每行加 16 字节但对 256-bit 宽 Tile 采用 `ldd = 128 + 16 = 144` 字节**（此时 $144 / 4 = 36 \equiv 4 \pmod{32}$，仍有 4 路冲突；若 `ldd = 128 + 16` 不行，需用 **XOR Swizzle** 而非纯 Padding！）。这从数学上再次印证了为何 Erik Schultheis 的 `mma_load_direct` 线性布局方案对 WMMA 而言如此巧妙——**它既满足 16 字节/8 字节对齐，又彻底绕开了 Padding 失效的陷阱！**
{% enddetails %}

{% details 自测题 3：寄存器预算、Spilling 根因与 Part II 双缓冲 `int4` 升级计算 %}
**题目**：Turing SM 共有 65,536 个 32-bit 寄存器，寄存器分配以 Warp 为粒度（每 Warp 32 线程，按每线程 8 个寄存器步进对齐）。
1. 在本讲 `smem` 核函数中，每个 Thread Block 有 9 个 Warp（288 线程），每个 Warp 计算 $3 \times 3$ 个 `16×16×16` `int32_t` 输出 Fragment。
   - 仅累加器 `v[3][3]`、3 个 `y_fragments[3]` 与 1 个 `x` 就需要多少个 32-bit 寄存器/线程？
   - 若通过 `__launch_bounds__(288, 2)` 强制每 SM 驻留 2 个并发 Block（共 18 个 Warp = 576 线程），单线程可用寄存器硬上限是多少？解释为什么 `smem` 版本出现 Spilling，而 `shuffle 1` 移除内层 `load_matrix_sync` 后 Spilling 消失。
2. 在 Part II 中，如果我们将 $K$ 维度单步分块从 $16$ 扩大到 $32$，并把全局加载从 `int2`（64-bit）升级为 `int4`（128-bit），每个线程一次 `LDG.128` 恰好载入相邻 2 个 $K$ 步的 Fragment 数据。此时 `xx` 与 `yy` 启用双缓冲（Double Buffering）共需多少 KB 共享内存？能否在 Turing（每 SM 最大 64 KB Shared Memory）上维持 2 个并发 Block？

**解析**：
1. **寄存器精算**：
   - 累加器 `v[3][3]`：每个 `16×16` `int32_t` Fragment 含 $256 / 32 = 8$ 个 `int32_t` 寄存器/线程 $\implies 9 \times 8 = \mathbf{72\text{ regs}}$。
   - 输入 Fragment：`y_fragments[3]`（$3 \times 2 = 6\text{ regs}$）+ `x`（$2\text{ regs}$）= **8 regs**。
   - 核心矩阵状态合计已达 **$72 + 8 = 80\text{ regs/thread}$**。
   - 2 个并发 Block（576 线程）的单线程硬件上限：
     $$\left\lfloor \frac{65{,}536}{576} \right\rfloor = 113.7 \xrightarrow{\text{按 8 寄存器对齐}} \mathbf{112\text{ regs/thread}}$$
     （实际 `ptxas` 考虑 256-register/Warp 分配粒度下常收紧至 104 或 96 regs/thread）。
   - 留给循环计数器、指针基址、步长乘法与临时变量的余量仅剩约 **16–32 个寄存器**！在 `smem` 版本中，内层循环展开的 `load_matrix_sync` 会生成大量并发存活的偏移地址与字节重排临时寄存器，轻松冲破 112 上限触发 Spilling；而在 `shuffle 1` 中，内层 `mma_load_direct` 只需 1 个基址 + `lane_id`，活跃临时变量锐减至 $< 16$ 个，总寄存器数回落到 $\sim 96\text{–}104$，Spilling 随即彻底消失！
2. **Part II 双缓冲共享内存精算**：
   - 单块 $A$ 瓦片（9 个 $16\times 16$ Fragment $\times$ 2 步 $K$ = 18 个 Fragment）：$18 \times 256\text{ B} = 4{,}608\text{ B}$。
   - 单块 $B$ 瓦片（同上）：$4{,}608\text{ B}$。
   - 单缓冲合计：$9{,}216\text{ B} = 9\text{ KB}$；
   - **双缓冲合计**：$2 \times 9\text{ KB} = \mathbf{18\text{ KB / Block}}$。
   - 在 Turing SM 配置 64 KB Shared Memory（32 KB L1）模式下，2 个并发 Block 仅消耗 **$36\text{ KB} \le 64\text{ KB}$**，完全可以稳定维持 2 个并发 Block，甚至还有 28 KB 富余空间可将块规模进一步扩大（例如扩至 $K_{\text{tile}} = 64$ 对应 36 KB/Block 单块满载，或扩至 $128 \times 256 \times 32$ 对应 $2 \times (128+256)\times 32 = 24\text{ KB/Block}$，2 Block 共 48 KB $\le 64$ KB）！
{% enddetails %}
