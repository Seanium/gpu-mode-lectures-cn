本精学指南围绕 **GPU MODE Lecture 5（Jeremy Howard）** 的矩阵乘法分块实战展开，将 Notebook 中从 Naive GEMM 到 Shared Memory Tiled GEMM、静态/动态共享内存与 C++ 模板特化的每一步演进，彻底拆解到 **Warp 访存合并（Coalescing）、Shared Memory Bank 映射、寄存器压力、编译器循环展开、线程块屏障死锁（Deadlock）** 以及 **距离 cuBLAS 的量化差距** 等微架构底层细节。

---

## 1. 课程定位与学习地图

在 GPU MODE 的 CUDA 基础专题中，第 3、4、5、8 讲构成一条严密的“算法 $\to$ 硬件 $\to$ 优化”闭环：

| 讲次 | 核心主题 | 解决的系统瓶颈 |
| :--- | :--- | :--- |
| Lecture 3 | Python-to-CUDA 渐进式建模 | 建立 Grid / Block / Thread 坐标映射与 `load_inline` 编译调试闭环 |
| Lecture 4 | GPU 计算与内存微架构（PMPP Ch.4–5） | 理解 SM、Warp 调度、Global/Shared Memory 带宽层级与 Roofline 模型 |
| **Lecture 5（本讲）** | **Shared Memory 分块 GEMM 实战** | **突破 Global Memory 带宽瓶颈，掌握分块、零填充、双屏障与模板特化** |
| Lecture 8 | CUDA 性能优化完整清单 | 进一步解决 SMEM 带宽瓶颈（Thread Coarsening）、Bank 冲突与高阶调优 |

<div class="callout" markdown="1">
**本讲的核心工程洞察**
在现代 GPU 上，写对一个使用 Shared Memory 的矩阵乘法内核只是起点：**仅仅加上 Shared Memory 甚至可能比 Naive 版本更慢**（如本讲实测 `matmul_dyn` 6.64 ms 慢于 Naive 6.00 ms）。决定实测吞吐的，是 **内存层级复用率（Tiling Factor）、访存合并度（Axis Mapping）、编译器可见的常量信息（Loop Unrolling）** 以及 **同步屏障的精确放置** 四个因素的共同作用。
</div>

---

## 2. 算术强度与全局内存流量推导：为什么需要 Tiling？

设矩阵乘法为 $C = M \times N$，其中 $M \in \mathbb{R}^{H \times K}$，$N \in \mathbb{R}^{K \times W}$，$C \in \mathbb{R}^{H \times W}$，元素类型均为 `float32`（4 字节）。

### 2.1 Naive GEMM 与 Tiled GEMM 的理论访存比

1. **总浮点运算量（FLOPs）**：每个输出元素 $C_{r,c}$ 需要 $K$ 次乘法与 $K$ 次加法（即 $K$ 条 `FFMA` 指令），总计算量为：
   $$
   \text{FLOPs} = 2 \cdot H \cdot W \cdot K
   $$
   代入本讲基准维度 $H = 5120, W = 5120, K = 256$：
   $$
   \text{FLOPs} = 2 \times 5120 \times 5120 \times 256 = 13{,}421{,}772{,}800 \approx 13.42\text{ GFLOP}
   $$
2. **Naive 核函数的最坏全局内存（GMEM）读取量**：若忽略 L1/L2 Cache 命中，每个线程计算 1 个输出元素需独立从 GMEM 读取 $K$ 个 `M` 元素和 $K$ 个 `N` 元素，总字节数为：
   $$
   \text{Bytes}_{\text{naive}} = 2 \cdot H \cdot W \cdot K \cdot 4\text{ B} = 8 H W K\text{ B}
   $$
   对应的理论算术强度（Arithmetic Intensity, AI）为常数，**与矩阵维度无关**：
   $$
   \text{AI}_{\text{naive}} = \frac{2 H W K}{8 H W K} = 0.25\text{ FLOP/B}
   $$
   对于 $5120 \times 256 \times 5120$，无缓存情况下需传输高达 **$53.69\text{ GB}$** 的 GMEM 数据；在 1 TB/s 显存带宽下仅数据搬运就需 $53.7\text{ ms}$。实际上 Naive 核函数只跑了 `6.00 ms`，说明 **GPU 硬件 L1/L2 Cache 自动吸收了接近 90% 的重复读流量**，但 L1/L2 的非确定性替换与低控制粒度仍远不如软件显式管理的片上 Shared Memory。
3. **Shared Memory 分块（块宽 $T = \text{tw}$）的 GMEM 读取量**：将输出矩阵划分为 $\lceil H/T \rceil \times \lceil W/T \rceil$ 个 $T \times T$ 输出块。每个线程块包含 $T^2$ 个线程，沿 $K$ 维执行 $\lceil K/T \rceil$ 个 Phase；每个 Phase 仅从 GMEM 加载 1 个 $T \times T$ 的 $M$ 子块和 1 个 $T \times T$ 的 $N$ 子块（共 $2 T^2$ 个 `float`），却在片上完成了 $2 T^3$ 次浮点运算：
   $$
   \text{Bytes}_{\text{tiled}} = \frac{H}{T} \cdot \frac{W}{T} \cdot \frac{K}{T} \cdot (2 T^2 \cdot 4\text{ B}) = \frac{8 H W K}{T}\text{ B}
   $$
   对应的 GMEM 算术强度直接放大了 $T$ 倍：
   $$
   \text{AI}_{\text{tiled}} = \frac{2 T^3}{2 T^2 \cdot 4\text{ B}} = \frac{T}{4}\text{ FLOP/B}
   $$
   当 $T = 16$ 时，GMEM 理论读取量下降 **16 倍**（从 $53.69\text{ GB}$ 降至 **$3.36\text{ GB}$**），$\text{AI}_{\text{tiled}} = 4.0\text{ FLOP/B}$；当 $T = 32$ 时，$\text{AI}_{\text{tiled}} = 8.0\text{ FLOP/B}$。

| 指标（$H=W=5120, K=256$, FP32） | Naive (`matmul_k`) | Tiled $T=16$ (`matmul_static`) | Tiled $T=32$（理论） |
| :--- | :---: | :---: | :---: |
| 总计算量 | `13.42 GFLOP` | `13.42 GFLOP` | `13.42 GFLOP` |
| 理论 GMEM 读取量（不计 L1/L2） | `53.69 GB` | `3.36 GB`（降低 16×） | `1.68 GB`（降低 32×） |
| GMEM 算术强度（FLOP/B） | `0.25` | `4.00` | `8.00` |
| 实测耗时 / 等效算力 | `6.00 ms` / `2.24 TFLOPS` | `4.34 ms` / `3.09 TFLOPS` | 受限于 Block 线程上限与调度 |

---

## 3. Shared Memory 占用、寄存器压力与编译器展开机制

### 3.1 精确 Shared Memory 容量与占用率（Occupancy）核算

在 `matmul_k` / `matmul_ks` 中，每个线程块需要同时驻留 `ms` 与 `ns` 两块 $T \times T$ 的 `float32` 数组，精确的共享内存占用为：
$$
\text{SMEM}_{\text{block}} = 2 \cdot T^2 \cdot \text{sizeof}(\text{float}) = 8 T^2\text{ Bytes}
$$

| 分块宽度 $T$ | 每 Block 线程数 $T^2$ | 每 Block Warp 数 | 每 Block SMEM 容量 | 典型 SM（48 KiB SMEM / 2048 线程）并发 Block 上限 |
| :---: | :---: | :---: | :---: | :--- |
| $T = 8$ | `64` | `2` | `512 B`（0.5 KiB） | 受限于 SM 最大 Block 数（16 或 32），总活跃 Warp 偏低 |
| **$T = 16$** | **`256`** | **`8`** | **`2,048 B`（2 KiB）** | 线程上限允许 `8` Blocks（2048 线程，100% 占用率），SMEM 仅占 `16 KiB` |
| $T = 32$ | `1024` | `32` | `8,192 B`（8 KiB） | 线程上限允许 `2` Blocks（2048 线程，100% 占用率），SMEM 占 `16 KiB`；但单块过大降低尾块（Tail Effect）与 SM 调度弹性 |

> 注意：`T = 16` 时每块仅耗 `2 KiB` Shared Memory，远未触及现代 SM 的共享内存上限（48 KiB–228 KiB），因此本讲分块内核的 SM 占用率**不会受 Shared Memory 容量限制**。

使用下方的交互式 SM 占用率计算器，可以实测将 `每 Block 线程数` 设为 `256`（$T=16$）或 `1024`（$T=32$），对比不同寄存器用量（例如 `32` vs `64` vs `128`）对 SM 活跃 Warp 数和限制因素的影响：

<div data-widget="gm-occupancy"></div>

### 3.2 为什么 `matmul_dyn`（6.64 ms）比 Naive（6.00 ms）更慢，而 `matmul_static`（4.34 ms）快了 35%？

这是 Lecture 5 最具启发性的实测现象。对比三段完全等价的算法代码，唯一区别在于 `tw` 是否为编译期常量：

- **`matmul_dyn`（运行期参数 `int tw`）**：
  1. **内层循环无法展开**：`for (int i=0; i<tw; ++i) p += ms[tr*tw + i] * ns[tw*i + tc];` 的迭代上界 `tw` 在编译期未知，`nvcc`/`ptxas` 无法完全展开循环，必须为每次乘加发射循环计数器自增（`IADD3`）、条件比较（`ISETP`）与分支跳转（`BRA`）指令。
  2. **地址计算无法常量折叠**：`ms[tr*tw + i]` 与 `ns[tw*i + tc]` 中的 `tw*i` 必须在循环体内逐拍执行整数乘法（`IMAD`），无法折算成立即数偏移（Immediate Offset）。
  3. **指令级并行（ILP）受限**：未展开的循环使 `LDS`（共享内存加载）与 `FFMA`（浮点乘加）紧密耦合，无法交错预取下一拍的 `ms`/`ns` 操作数以掩盖约 20–30 周期的 Shared Memory 访问延迟。
- **`matmul_static`（`constexpr int tw = 16`）与 `matmul_dyn1`（`template<int tw>`）**：
  1. `nvcc` 见到编译期常量 `16`，将 16 次点积循环**完全展开（Full Unrolling）**，零分支开销。
  2. `tr * 16` 变为左移 4 位（`SHL`），`ns[i][tc]` 的 16 个偏移 `0, 64, 128, ..., 960` 字节直接编码进 `LDS [R_base + imm]` 的指令立即数字段中，**省去全部地址算术指令**。
  3. 编译器可以在相邻几拍之间重排 `LDS` 与 `FFMA`，形成轻量软件流水线（Software Pipelining），在每个线程仅需约 **24–36 个 32-bit 寄存器**（远低于导致 100% 占用率下降的 32–64 寄存器阈值，具体视架构 SM 寄存器总量 65,536 与活跃线程数而定）的前提下，将耗时从 `6.64 ms` 直接压到 `4.34 ms` / `4.35 ms`。

### 3.3 本讲共享内存访问是否存在 Bank Conflict？

GPU 的 Shared Memory 划分为 **32 个 4-byte 宽的 Bank**，地址（以 `float` 计）为 `addr` 的元素落在 $\text{bank} = \text{addr} \bmod 32$。考察本讲 `tw = 16`（`blockDim = (16, 16)`）时单个 Warp（32 个线程）的访存模式：

在二维块 `(blockDim.x=16, blockDim.y=16)` 中，Warp 内 32 个线程的线程号为：
$$
\text{tid} = \text{tr} \cdot 16 + \text{tc} \implies
\begin{cases}
\text{Lane } 0..15: & \text{tr} = 2k, \quad \text{tc} = 0..15 \\
\text{Lane } 16..31: & \text{tr} = 2k+1, \quad \text{tc} = 0..15
\end{cases}
$$

逐条检查内核中的 4 次 SMEM 访问（以 $k=0$，即第一个 Warp 的 `tr=0` 和 `tr=1` 为例）：

1. **写入 `ms[tr][tc]` 与 `ns[tr][tc]`**：
   - Lane `0..15` 访问偏移 `0..15` $\to$ Bank `0..15`；
   - Lane `16..31` 访问偏移 `16..31` $\to$ Bank `16..31`；
   - 32 个线程严格一对一命中 32 个不同 Bank，**0 Bank Conflict**。
2. **读取 `ms[tr][i]`（固定 `i`）**：
   - Lane `0..15` 全部读取**完全相同的地址** `ms[0][i]`（落在 Bank `i`）；
   - Lane `16..31` 全部读取**完全相同的地址** `ms[1][i]`（落在 Bank `16 + i`）；
   - 同一地址被多条 Lane 读取触发硬件 **多播/广播（Multicast / Broadcast）**，且两组广播落在互不冲突的两个 Bank（`i` 与 `16 + i`），**0 Bank Conflict**！
3. **读取 `ns[i][tc]`（固定 `i`）**：
   - Lane `0..15` 读取 `ns[i][0..15]`，地址为 `16*i + 0..15`；
   - Lane `16..31` 也读取**完全相同的 16 个地址** `ns[i][0..15]`！
   - 即 Lane $j$ 与 Lane $j+16$ 读取同一个 4-byte 字，触发 2-way 广播而非冲突，16 个地址分布在 16 个连续 Bank 中，**0 Bank Conflict**！

> **补充验证（当 `tw = 32` 时）**：
> 若将分块扩大到 `tw = 32`，则单个 Warp 内所有 32 条 Lane 的 `tr` 完全相同、`tc = 0..31`：
> - 读 `ms[tr][i]`：全 Warp 32 条 Lane 读同一地址 $\to$ 32-way 广播，**0 Bank Conflict**；
> - 读 `ns[i][tc]`：32 条 Lane 读 `32*i + 0..31` $\to$ 映射至 Bank `0..31`，**0 Bank Conflict**。
> 真正会引发 **32-way Bank Conflict** 的写法，是把内积维度放在行索引且按列步长为 32 访问（例如将 `ms` 转置存储为 `ms[tc][tr]` 后读取 `ms[i][tr]` 却由 `tc` 映射行），此时 32 条 Lane 落在同一 Bank 的 32 个不同地址，吞吐暴跌 32 倍。

---

## 4. 内存合并（Memory Coalescing）与坐标轴映射解剖

GPU 显存控制器以 **32-byte Sector（扇区）** 为最小传输事务单位（一条 128-byte L1 Cache Line 包含 4 个 32-byte Sector）。当一个 Warp（32 个线程）同时执行全局内存加载指令（`LDG.E`）时，硬件会将这 32 个线程发出的地址合并成尽可能少的 Sector 事务。

### 4.1 正确映射：`threadIdx.x` 对应列（最内层连续维度）

在 Lecture 5 的全部正确内核中，坐标定义为：

```cpp
int tc = threadIdx.x, tr = threadIdx.y;
int r  = blockIdx.y * blockDim.y + tr;
int c  = blockIdx.x * blockDim.x + tc;
```

考察同一 Warp（`tw = 16`，含 `tr = 2k` 的 16 个线程与 `tr = 2k+1` 的 16 个线程）在加载全局内存时的地址分布：

1. **加载 `M`：`m[r * k + (ph * tw + tc)]`**
   - Lane `0..15`（固定 `r = r0`）访问连续的 16 个 `float`（64 字节 = 2 个连续 32-byte Sector）；
   - Lane `16..31`（固定 `r = r0 + 1`）访问下一行连续的 16 个 `float`（64 字节 = 2 个连续 32-byte Sector）；
   - 全 Warp 读取 128 字节有效数据，共发起 **4 个 Sector 事务**，**有效载荷利用率 100%**（完全合并）。
2. **加载 `N`：`n[(ph * tw + tr) * w + c]`**
   - 因为 `c = blockIdx.x * tw + tc`，Lane `0..15`（固定行 `ph*tw + 2k`）访问连续的 16 个 `float`（2 个 Sector）；
   - Lane `16..31`（固定行 `ph*tw + 2k + 1`）访问下一行连续的 16 个 `float`（2 个 Sector）；
   - 全 Warp 同样只发起 **4 个 Sector 事务**，**有效载荷利用率 100%**（完全合并）。
3. **写回 `out`：`out[r * w + c]`**：沿 `tc` 连续，同样 **100% 合并写回**。

### 4.2 常见陷阱：如果把 `r` 和 `c` 的 `x`/`y` 轴对调会怎样？

假设误将行映射到 `x`、列映射到 `y`（即 `r = blockIdx.x * blockDim.x + threadIdx.x`, `c = blockIdx.y * blockDim.y + threadIdx.y`，同时仍用 `ms[tr*tw + tc] = m[r*k + idx + tc]`）：

- 同一 Warp 内，相邻线程（`threadIdx.x` 递增 1）导致 `r` 递增 1；
- 读取 `m[r * k + ...]` 时，相邻线程的全局地址相差 **`k * 4` 字节**（在 $K=256$ 时步长高达 `1024 B`，远大于 32 B Sector 宽度）！
- 读取 `out[r * w + c]` 时，相邻线程地址相差 **`w * 4` 字节**（在 $W=5120$ 时步长高达 `20,480 B`）！
- **硬件后果**：Lane `0..15` 的 16 个线程每个人都命中一个完全不同的 32-byte Sector（每次只取走 4 字节，浪费 28 字节）；整个 Warp 读取 128 字节有效数据却被迫触发高达 **32 个 Sector 事务（1024 字节总线流量）**，有效显存带宽利用率暴跌至 **$128 / 1024 = 12.5\%$（8 倍带宽浪费）**！

| 坐标映射策略 | `m` 读取步长（相邻 Lane） | `n` 读取步长（相邻 Lane） | `out` 写回步长 | 单 Warp 所需 32B Sector 数 | 有效带宽利用率 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`r ← y, c ← x`（本讲正确写法）** | `1 float`（4 B） | `1 float`（4 B） | `1 float`（4 B） | `4`（理论最优） | **100%** |
| `r ← x, c ← y`（轴映射反转） | `K floats`（1024 B） | `0` 或 `W floats` | `W floats`（20 KB） | 最高 `32`（`m`/`out`） | **12.5%** |

---

## 5. 非整除边界处理、零填充与 `__syncthreads()` 死锁剖析

在 Naive 核函数 `matmul_k` 中，我们在入口处直接写了一行早退守卫：

```cpp
if (r >= h || c >= w) return;
```

但在分块共享内存核函数 `matmul_ks` 中，**绝对禁止在进入 `for (ph ...)` 循环之前写 `if (r >= h || c >= w) return;`！** 原因有两个独立的致命故障机制：

### 5.1 故障一：线程块屏障死锁（Thread-Block Deadlock）

`__syncthreads()` 编译为 PTX 指令 `bar.sync 0`。硬件要求：**一个线程块内所有未退出的线程（或严格按照 CUDA 规范，块内所有线程）必须走到同一个静态 `__syncthreads()` 指令点**。

以本讲边界测试切片 `m1s (4, 256) @ m2s (256, 4)`、`tw = 16` 为例：
- 仅启动 1 个 Block（256 个线程，`tr ∈ [0,15], tc ∈ [0,15]`）；
- 满足 `r < 4 && c < 4` 的仅有 16 个线程（落在 Warp 0 的前 4 条与后若干条通道，其余 Warp 2..7 全部越界）；
- 如果越界线程在循环外直接 `return`，在某些驱动/硬件架构（尤其是 Volta 之前或当同一 Warp 内存在分歧/多 Warp 部分退出）上，其余存活线程抵达 `bar.sync 0` 后将**永远等待已退出的线程到达屏障**，引发 GPU 内核挂死（Hang）直至触发看门狗超时重置！

### 5.2 故障二：协作加载缺失与共享内存脏数据（NaN / 垃圾值污染）

即使退一步假设没有死锁，考虑一个更一般的矩形边界块：例如 `h = 20, w = 20, k = 32, tw = 16`。对于输出块 `(blockIdx.y=1, blockIdx.x=0)`：
- `r ∈ [16, 31]`，其中 `r = 16..19` 有效，`r = 20..31` 越界（`r >= h`）；
- `c ∈ [0, 15]`，全部有效（`c < w`）；
- **关键观察**：线程 `(tr=10, tc=3)` 虽然对应的输出元素 `(r=26, c=3)` 越界，但它在加载 `ns[10][3]` 时访问的是 `n[(ph*16 + 10)*w + 3]` —— 只要 `ph*16 + 10 < k` 且 `c < w`，这个 `ns[10][3]` **是有效线程 `(r=16..19, c=3)` 计算点积所必需的合法矩阵元素**！如果线程 `(tr=10, tc=3)` 提前 `return`，`ns[10][3]` 将保持未初始化的随机脏数据，直接污染有效输出！
- 反过来，当 `k` 不是 `tw` 的整数倍（例如 `k = 20, tw = 16`，进入 `ph = 1` 时 `idx = 16`），`tc = 4..15` 满足 `idx + tc >= k` 越界，必须显式写入 `0.0f`，确保后续 `for (int i=0; i<tw; ++i)` 乘加中 `0.0f * x == 0.0f` 不引入误差。

### 5.3 硬件执行对比图：死锁反模式 vs 安全零填充双屏障模式

```text
================================================================================
[反模式 / FATAL] 入口提前 return（在非整除边界块上触发死锁 + 脏数据）
================================================================================
Thread(tr=0, tc=0)  [r=0<4, c=0<4] : load ms,ns ──▶ __syncthreads() ──▶ [永久阻塞 HANG!]
Thread(tr=10,tc=3)  [r=10>=4]      : if (r>=h) return;  (X 跳过 load ns[10][3] & 跳过屏障!)
                                     └─ 结果: 1) bar.sync 永远等不到全部线程 -> Deadlock
                                              2) ns[10][3] 未被加载 -> 有效线程读到脏数据

================================================================================
[安全模式 / Lecture 5 标准写法] 全员参与 + 条件零填充 + 双屏障 + 末尾写回守卫
================================================================================
以 m1s(4, 256) @ m2s(256, 4), tw=16 为例，Block(0,0) 的 Shared Memory 布局 (16x16):

   ms[16][16] (加载 M 子块)                 ns[16][16] (加载 N 子块)
   tc: 0  1  2  3  4 ... 15                 tc: 0  1  2  3  4 ... 15
tr=0 [ M  M  M  M  M ...  M ] (r=0 < 4)   tr=0 [ N  N  N  N  0 ...  0 ] (c<4 有效, c>=4 填 0.0f)
tr=1 [ M  M  M  M  M ...  M ] (r=1 < 4)   tr=1 [ N  N  N  N  0 ...  0 ]
tr=2 [ M  M  M  M  M ...  M ] (r=2 < 4)   tr=2 [ N  N  N  N  0 ...  0 ]
tr=3 [ M  M  M  M  M ...  M ] (r=3 < 4)   tr=3 [ N  N  N  N  0 ...  0 ]
tr=4 [ 0  0  0  0  0 ...  0 ] (r>=4 填0)  tr=4 [ N  N  N  N  0 ...  0 ] <-- 越界行线程仍加载合法 N!
 ... [ 0  0  0  0  0 ...  0 ]              ... [ N  N  N  N  0 ...  0 ]
tr=15[ 0  0  0  0  0 ...  0 ]             tr=15[ N  N  N  N  0 ...  0 ]

单 Phase (ph) 内所有 256 个线程的严格同步时间线:
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ 阶段 A (Cooperative Load): 全块 256 线程执行三元条件加载，越界位填 0.0f │
  │   ms[tr][tc] = (r < h && idx+tc < k) ? m[r*k + idx+tc] : 0.0f;          │
  │   ns[tr][tc] = (c < w && idx+tr < k) ? n[(idx+tr)*w + c] : 0.0f;        │
  ├═══════════════════  Barrier #1: __syncthreads()  ═══════════════════════┤
  │   ▲ 消除 RAW (Read-After-Write) 竞争：确保全块写完 ms/ns 才允许读取     │
  │ 阶段 B (FMA Dot Product): 全块 256 线程独立在寄存器 p 累加 16 次乘加    │
  │   for (int i = 0; i < tw; ++i) p += ms[tr][i] * ns[i][tc];              │
  ├═══════════════════  Barrier #2: __syncthreads()  ═══════════════════════┤
  │   ▲ 消除 WAR (Write-After-Read) 竞争：防止快 Warp 进入 ph+1 覆盖 ms/ns  │
  └─────────────────────────────────────────────────────────────────────────┘
循环全部 Phase 结束后，才执行输出写回守卫：
  if (r < h && c < w) out[r*w + c] = p;   // 仅 [0..3, 0..3] 的 16 个线程写回 GMEM
```

<div class="callout" markdown="1">
**为什么第二个 `__syncthreads()` 同样不可省略？**
若删除内层点积之后的第二个 `__syncthreads()`，SM 上调度较快的 Warp 0 可能已经算完 `ph = 0` 的 16 次乘加、抢先进入 `ph = 1` 并用新 tile 覆盖 `ms`/`ns`；而此时尚未被调度的慢速 Warp 7 才刚开始读取 `ph = 0` 的 `ms`/`ns`，导致计算结果出现**非确定性的静默数值损坏**（每次运行错误位置都不同）。这种 WAR 竞争可用 `compute-sanitizer --tool racecheck` 100% 捕获。
</div>

---

## 6. 量化解析：Lecture 5 分块内核与 cuBLAS（`torch.matmul`）的 10×–30× 性能鸿沟

Lecture 5 的最优内核（`matmul_static` / `matmul_dyn1`）在 `(5120, 256) @ (256, 5120)` 上耗时 **`4.34 ms`**，对应有效算力约 **`3.09 TFLOPS`**。而在同级别现代 GPU 上（例如 RTX 3090 / RTX 4090 / A100 / H100），调用 `torch.matmul`（底层 cuBLAS）通常只需 **`0.15–0.45 ms`**（`30–90+ TFLOPS` FP32/TF32，或使用 FP16/BF16 Tensor Core 达数百 TFLOPS），仍存在 **10×–30× 的真实性能鸿沟**。

为什么把 GMEM 流量减少 16 倍之后，吞吐依然只有峰值的零头？通过逐指令解剖内层循环，可以精准定位 **5 层尚未优化的硬件瓶颈**：

### 6.1 瓶颈 1：缺少二维寄存器分块（2D Register Tiling / Thread Coarsening）—— 被 SMEM 带宽卡死！

观察 `matmul_static` 最核心的内层循环：

```cpp
for (int i = 0; i < 16; ++i)
    p += ms[tr][i] * ns[i][tc];
```

每执行 **1 条 `FFMA`（2 FLOPs）**，线程必须发射 **2 条 `LDS`（Shared Memory Load）指令**，读取 `8 Bytes` 的共享内存数据！
$$
\text{SMEM 算术强度} = \frac{2\text{ FLOPs}}{2 \times 4\text{ B}} = 0.25\text{ FLOP/B}, \qquad \frac{\text{FFMA 指令数}}{\text{LDS 指令数}} = \frac{1}{2}
$$
虽然 Shared Memory 带宽比 HBM 高一个数量级，但 SM 内部每个时钟周期的 `LDS` 发射吞吐（典型 32 个 Bank × 4 B = 128 B/cycle/SM）仍然远低于 FP32 CUDA Core 的 FMA 吞吐（典型 64–128 FP32 Core/SM，每周期 128–256 FLOPs）。在 `1 FFMA : 2 LDS` 的指令配比下，**计算单元有一大半时间都在等待 Shared Memory Load（LSU 队列拥堵 / Long Scoreboard Stall）**！

**cuBLAS 的解法（2D Thread Coarsening）**：让单个线程不再只算 $1 \times 1$ 个输出，而是维护一个 $T_M \times T_N$（例如 $8 \times 8 = 64$ 个寄存器）的微矩阵累加器。每步内积从 SMEM 读取 $T_M$ 个 `A` 元素和 $T_N$ 个 `B` 元素到寄存器（$T_M + T_N = 16$ 次读），然后做外积（Outer Product）执行 $T_M \times T_N = 64$ 次 `FFMA`：
$$
\text{新 SMEM 算术强度} = \frac{2 T_M T_N}{4(T_M + T_N)}\text{ FLOP/B} \xrightarrow{T_M=T_N=8} 2.0\text{ FLOP/B}\text{（提升 8×！）}
$$
同时 `FFMA : LDS` 比例从 `0.5 : 1` 跃升至 **`4 : 1`**，彻底解除共享内存带宽瓶颈。

### 6.2 瓶颈 2：缺少 `float4`（128-bit）向量化访存

Lecture 5 每个线程每次只搬运 1 个 `float`（32-bit `LDG.E` 与 `STS`）。利用 `reinterpret_cast<float4*>` 进行 128-bit 对齐向量化加载（编译为单条 `LDG.E.128` 与 `LDS.128`），可将访存指令发射总数削减 **4 倍**，显著降低 Warp Scheduler 的指令发射压力并提升 LSU 管线利用率。

### 6.3 瓶颈 3：串行加载与计算——缺少异步拷贝（`cp.async` / TMA）与多级双缓冲流水线

在 `matmul_static` 的每个 `ph` 中，硬件严格按以下串行路径执行：
1. GMEM $\to$ 寄存器（`LDG`，暴露 300–500 周期显存延迟）
2. 寄存器 $\to$ SMEM（`STS`）
3. `__syncthreads()`（全块停顿）
4. SMEM $\to$ 寄存器 $\to$ FMA 计算
5. `__syncthreads()`（全块再次停顿）

在 Ampere（`cp.async`）与 Hopper（TMA）架构上，cuBLAS / CUTLASS 使用 **2–4 级环形 Shared Memory 缓冲区（Multi-Stage Software Pipelining）**：在计算第 `ph` 块的同时，硬件 DMA / 异步拷贝引擎在后台直接将第 `ph+1`、`ph+2` 块从 GMEM 搬入下一级 SMEM，**完全绕过寄存器中转并隐藏绝大部分 GMEM 延迟**。

### 6.4 瓶颈 4：仅使用标量 CUDA Cores，未启用 Tensor Cores

Lecture 5 的 `p += ms[tr][i] * ns[i][tc]` 只会编译为标量 SIMT 指令 `FFMA`，单核每周期仅执行 1 次乘加。而现代 GPU 的核心矩阵算力集中在 **Tensor Cores**（通过 PTX `mma.sync` 或 Hopper `wgmma` 调用）：单条 Warp/Warpgroup 矩阵指令即可完成 $16 \times 8 \times 8$（TF32）乃至 $64 \times 256 \times 16$（FP16/BF16/FP8）的矩阵乘加，峰值算力高出标量 FP32 CUDA Cores **8×–16×**。

### 6.5 瓶颈 5：L2 Cache Block Swizzling（针对 $M=N=5120, K=256$ 的大输出面形状）

本讲测试矩阵的 $M=5120, N=5120$ 极大而 $K=256$ 较小，共产生 $320 \times 320 = 102{,}400$ 个 $16\times 16$ 的 Thread Blocks。默认按行主序调度 `blockIdx.x` 会导致同时驻留在 SM 上的一批 Block 横跨整行，各自读取完全不同的 `N` 列，**L2 Cache 复用率低**；cuBLAS 与 Triton（见 Lecture 14）通过 **Block Swizzling** 将并发调度的 Block 聚合成紧凑的二维超块（Super-Tile），让多个 SM 共享刚进入 L2 的 `M` 行块与 `N` 列块，进一步削减 HBM 流量。

| 优化层级 | 对应技术 | 消除的核心硬件瓶颈 | 相对 Lecture 5 的预期增益 |
| :--- | :--- | :--- | :---: |
| Level 0（L05 起点） | Naive 2D CUDA（`6.00 ms`） | 基线 | `0.72×` |
| **Level 1（L05 终点）** | **Static / Templated SMEM Tiling（`4.34 ms`）** | **GMEM 流量降 16× + 循环展开** | **`1.0×`（基准）** |
| Level 2 | 2D Register Tiling（$8\times 8$ / 线程）+ `float4` | 解除 SMEM `LDS` 带宽与指令发射瓶颈 | `3× – 5×` |
| Level 3 | `cp.async` / TMA + Multi-Stage Double Buffering | 隐藏 300–500 周期 GMEM 延迟与减少屏障空转 | `1.3× – 1.8×` |
| Level 4 | Tensor Cores（TF32 / BF16 / FP16 `mma`/`wgmma`）+ Swizzling | 释放 8×–16× 矩阵专用算力 + 提升 L2 命中率 | `4× – 10×` |

<div class="callout" markdown="1">
**用 `ncu`（Nsight Compute）定量验证 Lecture 5 瓶颈的推荐命令**
在真实 GPU 上对 `matmul_static` 运行：
`ncu --metrics smsp__sass_inst_executed_op_shared_ld.sum,smsp__sass_inst_executed_op_ffma_pred_on.sum,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,sm__warps_active.avg.pct_of_peak_sustained_active python bench_l5.py`
你会直接观测到：`shared_ld` 指令数几乎是 `ffma` 指令数的 **2 倍**，而全局内存加载扇区数与理论最优值高度吻合——这从硬件计数器上铁证了“下一步优化必须做 2D 寄存器分块以压低 `LDS / FFMA` 比值”。
</div>

---

## 7. 深度推导与自测思考题

{% details 练习 1：Shared Memory 容量、Occupancy 与分块尺寸 `TW = 16` vs `TW = 32` 核算 %}
**题目**：假设在某款 NVIDIA GPU（例如 Ampere A100 / RTX 3090 级别）上，单个 SM 的硬件规格为：
- 最大活跃线程数：`1536`（Ampere GA102）或 `2048`（Ampere GA100 / Hopper H100）；本文按 `2048` 线程（64 Warps）与最大 `32` Blocks/SM 计算；
- 32-bit 寄存器文件总量：`65,536` 个寄存器/SM；
- 可用 Shared Memory：`48 KiB`/SM（默认静态配置）；
- 假设 `matmul_dyn1<16>` 编译后每线程消耗 `32` 个寄存器，`matmul_dyn1<32>` 因内层 32 次循环完全展开导致每线程消耗 `48` 个寄存器。

请分别计算 `TW = 16` 与 `TW = 32` 时的：
1. 每 Block 的线程数、Shared Memory 字节数与寄存器总数；
2. SM 最大并发 Block 数、理论 Occupancy（活跃 Warp 数 / 64）以及真正的硬件限制因素；
3. 若进一步将 `matmul_dyn1<32>` 升级为双缓冲（Double Buffering，同时驻留两套 `ms`/`ns`），Shared Memory 是否会成为瓶颈？

**分步解答**：

1. **资源核算**：
   - **`TW = 16`**：
     - 线程数：$16 \times 16 = 256$（8 Warps）；
     - Shared Memory：$2 \times 16^2 \times 4\text{ B} = 2{,}048\text{ B} = 2\text{ KiB}$；
     - 寄存器数：$256 \times 32 = 8{,}192$ regs/Block。
   - **`TW = 32`**：
     - 线程数：$32 \times 32 = 1{,}024$（32 Warps）；
     - Shared Memory：$2 \times 32^2 \times 4\text{ B} = 8{,}192\text{ B} = 8\text{ KiB}$；
     - 寄存器数：$1{,}024 \times 48 = 49{,}152$ regs/Block。

2. **并发 Block 数与 Occupancy 瓶颈诊断**：
   - **`TW = 16`**：
     - 线程上限：$\lfloor 2048 / 256 \rfloor = 8$ Blocks；
     - 寄存器上限：$\lfloor 65536 / 8192 \rfloor = 8$ Blocks；
     - SMEM 上限：$\lfloor 48\text{ KiB} / 2\text{ KiB} \rfloor = 24$ Blocks；
     - Block 数上限：$32$ Blocks；
     - 最终并发 Block 数 = $\min(8, 8, 24, 32) = \mathbf{8\text{ Blocks}}$，活跃 Warp 数 = $8 \times 8 = 64$，**理论 Occupancy = 100%**。
   - **`TW = 32`**：
     - 线程上限：$\lfloor 2048 / 1024 \rfloor = 2$ Blocks；
     - 寄存器上限：$\lfloor 65536 / 49152 \rfloor = \mathbf{1\text{ Block}}$！（因为 2 个 Block 需要 $98,304 > 65,536$ 个寄存器）；
     - SMEM 上限：$\lfloor 48\text{ KiB} / 8\text{ KiB} \rfloor = 6$ Blocks；
     - 最终并发 Block 数 = $\min(2, 1, 6, 32) = \mathbf{1\text{ Block}}$，活跃 Warp 数 = $32$，**理论 Occupancy 骤降至 50%**，限制因素为 **寄存器文件（Register File）**！
   - **工程结论**：即使 `TW = 32` 理论上将 GMEM 流量再砍半，但如果循环完全展开把每线程寄存器推高到超过 `32` 个，一个 SM 只能塞下 1 个 1024 线程的 Block，当该 Block 撞上 `__syncthreads()` 等待慢 Warp 时，SM 上**没有任何其他 Block 可以切换执行以掩盖同步与显存延迟**，性能反而可能劣于 `TW = 16`（8 个并发 Block 可在屏障处无缝交错执行）。

3. **双缓冲 SMEM 检查**：
   - `TW = 32` 双缓冲需 $2 \times 8\text{ KiB} = 16\text{ KiB}$/Block；在 `48 KiB` 默认 SMEM 下允许 $\lfloor 48 / 16 \rfloor = 3$ Blocks，依然**大于**线程上限（2 Blocks）与寄存器上限（1 Block），因此 SMEM 仍不是瓶颈。
{% enddetails %}

{% details 练习 2：轴映射反转的 Sector 浪费计算与缺失第二屏障的竞争诊断 %}
**题目**：某工程师在改写 Lecture 5 的 `matmul_ks`（$H = W = 5120, K = 256, \text{tw} = 16$）时，犯了以下两个独立错误，请分别给出定量硬件分析与诊断工具：
1. **错误 A**：把坐标行与列写反为 `int r = blockIdx.x*blockDim.x + threadIdx.x; int c = blockIdx.y*blockDim.y + threadIdx.y;`，但保留 `ms[tr][tc]` 的访存公式 `m[r*k + idx + tc]`（注意此时 `tc = threadIdx.x` 同时驱动 `r` 和列偏移 `tc`！）——或者保留标准语义 `m[r*k + idx + threadIdx.y]`。请分析当 `r` 由 `threadIdx.x` 驱动时，读取 `m[r*k + idx + threadIdx.y]` 在单个 Warp 中触发多少个 32-byte Sector 事务，以及有效带宽利用率是多少？
2. **错误 B**：认为“反正每轮 `ph` 开头大家都要写 `ms` 和 `ns`，结尾的第二个 `__syncthreads()` 多余”，将其删除。该内核在小矩阵 `(4, 256) @ (256, 4)` 上偶尔输出正确，但在 `(5120, 256) @ (256, 5120)` 上随机失败。请解释为何小矩阵反而容易“侥幸通过”，以及如何用命令行工具 100% 稳定复现该 Bug。

**分步解答**：

1. **错误 A（非合并访存 Sector 精确计算）**：
   - 当 `blockDim = (16, 16)` 且 `r` 由 `threadIdx.x`（范围 `0..15`）驱动、`threadIdx.y` 固定为 `ty0`（Lane `0..15`）和 `ty0 + 1`（Lane `16..31`）时：
   - 对 Lane `0..15`，线程 $j$ 访问的 `m` 地址为：
     $$
     \text{addr}(j) = \text{base}_m + \big((r_0 + j) \cdot 256 + \text{idx} + \text{ty}_0\big) \times 4\text{ B} = \text{addr}(0) + 1024 \cdot j\text{ B}
     $$
   - 相邻两条 Lane 的地址间距为 `1024 B`，远超单个 32-byte Sector 的覆盖范围；因此 Lane `0..15` 必然落在 **16 个互不相交的 Sector** 中。
   - 对 Lane `16..31`，`ty` 增加 1，地址偏移 `+4 B`，与 Lane `0..15` 中对应线程 `j` 的地址仅差 4 字节！只要 `idx + ty0` 未跨越 32-byte 边界（即 `(idx + ty0) % 8 != 7`），Lane `j + 16` 会与 Lane `j` **合并进同一个 32-byte Sector**！
   - 因此，整个 32 线程的 Warp 共需发起 **16 个 Sector 事务**（跨边界时为 32 个），搬运 $16 \times 32 = 512\text{ B}$（或 $1024\text{ B}$）显存流量，而有效数据仅为 $32 \times 4 = 128\text{ B}$：
     $$
     \text{有效带宽利用率} = \frac{128\text{ B}}{512\text{ B}} = 25\%\quad (\text{跨边界时为 } 12.5\%)
     $$
   - 相比正确映射（4 个 Sector，100% 利用率），**全局内存读事务放大了 4×–8×**。

2. **错误 B（缺失 WAR 屏障为何在小矩阵上易侥幸通过）**：
   - 在 `(4, 256) @ (256, 4)`、`tw = 16` 上，虽然 Block 内有 8 个 Warp，但只有 Warp 0（部分线程）和 Warp 1 的极少线程在最后真正写回 `out[0..3, 0..3]`！
   - 更关键的是，**同一个 Warp 内部的 32 条 Lane 在 SIMT 锁步/近似锁步下同步推进**；由于所有真正写回有效输出 `(r < 4, c < 4)` 的线程全部落在 **同一个 Warp（Warp 0，对应 `tr = 0..1`）和 Warp 1（`tr = 2..3`）**，且总共只有 1 个 Block 在独占整张 GPU 的多个 SM 调度槽位，Warp 0 与 Warp 1 的执行进度极度接近，很少出现 Warp 0 抢跑整整一轮循环覆盖掉 Warp 1 尚未读完数据的情况。
   - 而在 `(5120, 256) @ (256, 5120)` 上，每个 SM 同时驻留 8 个 Block（64 个 Warp），剧烈的延迟隐藏与 Warp 切换会高频拉大同一 Block 内 8 个 Warp 的执行进度差，必然触发 Warp 间 WAR 覆盖竞争。
   - **100% 确定性捕获命令**：
     ```bash
     compute-sanitizer --tool racecheck python test_matmul_buggy.py
     ```
     `racecheck` 会在指令级追踪共享内存的每一次读写与屏障区间，即使最终数值“碰巧算对”，也会立即报告 `Hazard (Shared Memory WAR)` 并精确指向写入 `ms`/`ns` 与读取 `ms`/`ns` 的源码行号。
{% enddetails %}

{% details 练习 3：突破 Lecture 5 瓶颈——设计 $4 \times 4$ 2D Register Tiling 的资源与指令配比推导 %}
**题目**：为了打破 Lecture 5 的 `1 FFMA : 2 LDS` 共享内存带宽瓶颈，现保持每个线程块负责计算一个更大的输出子块 $B_M \times B_N = 64 \times 64$，沿 $K$ 维分块步长 $B_K = 16$，并保持每 Block 线程数为 `256`（即 `16 × 16` 线程网格），让**每个线程负责计算 $T_M \times T_N = 4 \times 4 = 16$ 个输出元素**。请计算：
1. 每个 Phase 加载到 Shared Memory 的 `ms`（$64 \times 16$）和 `ns`（$16 \times 64$）总字节数；
2. 每个线程在加载阶段需要负责搬运多少个 `float` 元素（以及如何用 `float4` 向量化为 1 条 `LDG.E.128` 指令）；
3. 新的 **GMEM 算术强度**、**SMEM 算术强度** 和 **`FFMA : LDS` 指令比** 相比 Lecture 5（`tw = 16`）分别提升了多少倍？
4. 每线程至少需要多少个寄存器存放累加器与子块缓存，这是否会降低 SM 占用率？

**分步解答**：

1. **Shared Memory 容量核算**：
   - `ms` 形状为 $64 \times 16 = 1{,}024$ floats（`4 KiB`）；
   - `ns` 形状为 $16 \times 64 = 1{,}024$ floats（`4 KiB`）；
   - 每 Block 总 SMEM = **`8 KiB`**（相比 L05 的 `2 KiB` 仅增加 4 倍，在 48 KiB SM 上仍允许 6 个 Block，远未成为瓶颈）。

2. **协作加载与 `float4` 向量化**：
   - `ms` 共 `1,024` floats，由 `256` 个线程均分 $\implies$ 每线程搬运 **$1024 / 256 = 4$ 个 `float`**，恰好等于 **1 个 `float4`**（单条 `LDG.E.128` 指令，只需将 256 个线程重新索引为 `64 行 × 4 列(float4)` 即可 100% 合并读取！）；
   - `ns` 共 `1,024` floats，同理每线程仅需 **1 条 `LDG.E.128` 指令**（将 256 个线程重新索引为 `16 行 × 16 列(float4)`，完美合并读取！）。

3. **算术强度与指令配比飞跃**：
   - 单 Phase 计算量：$2 \times B_M \times B_N \times B_K = 2 \times 64 \times 64 \times 16 = 131{,}072\text{ FLOPs}$；
   - 单 Phase GMEM 读取量：$8{,}192\text{ B}$；
   - **新 GMEM 算术强度**：
     $$
     \text{AI}_{\text{GMEM}} = \frac{131{,}072}{8{,}192} = \mathbf{16.0\text{ FLOP/B}}\quad (\text{比 L05 的 } 4.0\text{ 提升 } \mathbf{4\times})
     $$
   - 在内层 `for (int i = 0; i < 16; ++i)` 中，每线程从 SMEM 读入 `regA[4]`（4 个 `float`）和 `regB[4]`（4 个 `float`），共 `8` 个 `float`（若使用 `LDS.128` 则仅需 **2 条 `LDS.128` 指令**，若用标量 `LDS` 则为 8 条），随后执行 $4 \times 4 = \mathbf{16}$ 条 `FFMA`（32 FLOPs）：
   - **新 SMEM 算术强度**：
     $$
     \text{AI}_{\text{SMEM}} = \frac{32\text{ FLOPs}}{8 \times 4\text{ B}} = \mathbf{1.0\text{ FLOP/B}}\quad (\text{比 L05 的 } 0.25\text{ 提升 } \mathbf{4\times})
     $$
   - **新 `FFMA : LDS` 指令比**：
     - 标量 `LDS`：$16 : 8 = \mathbf{2 : 1}$（比 L05 的 `0.5 : 1` 提升 **4×**）；
     - 向量化 `LDS.128`：$16 : 2 = \mathbf{8 : 1}$（比 L05 提升 **16×**！）。

4. **寄存器压力与 Occupancy 评估**：
   - 核心工作集：`16` 个累加器寄存器（`acc[4][4]`）+ `8` 个操作数寄存器（`regA[4], regB[4]`）+ 约 `16–24` 个地址/循环/指针寄存器 $\approx \mathbf{40\text{–}48\text{ regs/thread}}$；
   - 每 Block 寄存器量 $\approx 256 \times 48 = 12{,}288$ regs；
   - 在 65,536 寄存器的 SM 上，寄存器允许 $\lfloor 65536 / 12288 \rfloor = \mathbf{5\text{ Blocks}}$（$5 \times 8 = 40$ 个活跃 Warp，**62.5% Occupancy**）；
   - **核心权衡**：虽然理论 Occupancy 从 100% 降至 62.5%，但 40 个活跃 Warp 已足以隐藏延迟，而 `FFMA : LDS` 指令比飙升 4×–16× 带来了数倍的实际端到端加速——这正是 cuBLAS / CUTLASS 中 **“牺牲部分理论 Occupancy 换取高寄存器复用与 ILP”** 的经典设计原则。
{% enddetails %}
