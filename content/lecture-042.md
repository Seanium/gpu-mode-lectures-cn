本讲对应 GPU MODE **Lecture 42/43**，由芬兰阿尔托大学（Aalto University）的 **Erik Schultheis**（GPU MODE Discord `@ngc92`）主讲，基于讲义 *8-Bit Integer Matmul on Turing GPUs (Part I) — or: Using Tensorcores without Inline Assembly*（2025 年 2 月 8 日）。本讲以**教学与系统工程剖析**为核心目标，演示如何在**不编写一行内联 PTX/SASS 汇编**的前提下，仅使用标准 CUDA C++ 与 `nvcuda::wmma` 接口驱动 NVIDIA Turing（`sm_75`，Quadro RTX 4000 / TU104）的 Tensor Core 执行 8-bit 整数矩阵乘法（INT8 GEMM）。通过 Nsight Compute 瓶颈诊断，课程完整走过「朴素 WMMA $\to$ $B$ 矩阵转置合并访存 $\to$ $3\times 3$ 寄存器分块 $\to$ $9$-Warp 共享内存分块 $\to$ 不透明 Fragment 运行期重排（Shuffle 1）$\to$ $O(n^2)$ 离线预重排（Shuffle 2）」六步优化路径，将 $n = 15040$ 方阵乘法耗时从 **1482.5 ms** 压降至 **178.3 ms**（主核函数加速 **$8.31\times$**，达到约 **40%** Tensor Core 理论利用率），并系统梳理了编译生成代码（`ptxas` / SASS）、Epilogue 写回与 Part II 高阶优化路线。

---

## 1. 前置背景：为什么选择 Turing 上的 INT8 矩阵乘法？

### 1.1 教学目标与跨硬件意义

本讲的核心定位是**教学（Educational）**。选择 8-bit 整数矩阵乘法（$A \in \mathbb{I}_8^{m \times k},\; B \in \mathbb{I}_8^{k \times n} \to C \in \mathbb{I}_{32}^{m \times n}$）作为高性能并行计算教学案例，主要基于两大系统工程优势：

1. **横跨各类现代硬件架构的共性挑战**：
   - **x86 AVX**：缺乏直接对应 8-bit 整数乘加（FMA）的指令，需要借助多指令展开与位宽提升。
   - **x86 AVX512-VNNI**：提供有符号 $\times$ 无符号的点积累加指令（如 `VPDPBUSD`），专门服务于低比特深度学习推理。
   - **CUDA 非 Tensor Core 路径**：提供 `dp4a`（4-way 8-bit dot-product accumulate）指令，在标量/整数 ALU 流水线上单条指令完成 4 组 INT8 乘加并累加到 INT32。
   - **NVIDIA Tensor Core（Turing `sm_75` 及更新架构）**：原生硬件支持 INT8 输入、INT32 累加的 Warp 级矩阵乘累加（IMMA / WMMA）。

2. **极佳的可测试性与严格确定性（Testability and Determinism）**：
   - **运算结果与计算顺序无关**：在未发生 32-bit 整数溢出的范围内，整数加法严格满足结合律与交换律，无论分块大小、Warp 归约顺序还是指令重排如何变化，计算结果都**按位完全一致**。
   - **无需校准浮点容差（Tolerance）**：彻底省去 FP16/FP32 核函数测试中令人头疼的 `atol`/`rtol` 误差阈值设定与数值漂移排查，正确性验证退化为严格的逐元素相等比对。

### 1.2 课程目标、非目标与实验平台

本讲明确划定了优化边界，刻意控制硬件复杂度以聚焦核心原理：

- **核心目标（Goals）**：
  - 演示直接在纯 CUDA C++ 中调用 Tensor Core（`nvcuda::wmma`），不引入手写内联 PTX/SASS。
  - 针对「规整（nice）」矩阵进行优化：大尺寸方阵，且维度能被较大的 $2$ 的幂次（至少 $16$）整除（基准测试采用 $n = 15040$）。
  - 面向 **Quadro RTX 4000（Turing TU104 架构，`sm_75`）** 进行性能调优——该卡配备 36 个 SM、288 个 Tensor Core，INT8 理论峰值算力（Speed of Light）约为 **114 TOPS**。
- **非目标（Non-goals）**：
  - 不使用 Ampere（`sm_80`）引入的异步全局到共享内存拷贝（`cp.async`）。
  - 不使用 Hopper（`sm_90`）引入的异步 Warp Group MMA（`wgmma`）与 TMA。
  - 不涉及 2:4 结构化稀疏（Sparsity）。
  - **原因**：Turing 的硬件特性集更精简 $\implies$ 编程模型与性能诊断的复杂度显著降低，最适合打通 Tensor Core 优化的底层心智模型。

> **在线动手实践平台**：阿尔托大学公开课 *Aalto 2025 Open*（Programming Parallel Computers）在 `ppc-exercises.cs.aalto.fi` 提供了本讲配套的在线评测习题，读者可直接提交并测试自己的 CUDA INT8 GEMM 实现。

---

## 2. 如何科学测试自定义矩阵乘法核函数

编写自定义 GEMM 核函数时，如何快速定位越界、步长（stride）错误或布局错乱，与性能优化同等重要。本讲从**编码调试者视角**与**计算验证视角**给出了系统方法论：

### 2.1 编码调试者视角（Coder's Perspective）

仅用「生成两个随机矩阵相乘并比对结果」是不够的——一旦出错，满屏随机误差数值几乎不提供任何定位线索。为了从测试用例中榨取最大诊断信息，应当构建分层的测试矩阵：

1. **小尺寸矩阵（Small matrices）**：例如 $16 \times 16$ 或 $32 \times 32$，便于直接打印整个输出矩阵并人工逐元素核对。
2. **特殊矩阵（Special matrices）**：例如**大矩阵 $\times$ 单位矩阵（$A \times I = A$）**，可以直接检验输出矩阵中每个元素是否被搬运到了正确的坐标位置、是否存在转置或 Tile 错位。
3. **结构化矩阵（Structured matrices）**：构造**按分块（Tile）填充常系数的矩阵**（例如每个 $16 \times 16$ 子块内赋以唯一标识常数），一旦某个 Tile 索引算错，输出误差的数值会直接暴露出「错读了哪一块」。
4. **关注错误的空间模式（Pattern）**：在调试并行核函数时，**正确元素与错误元素在二维平面上的空间分布图案**（例如仅奇数行错、仅每个 $16 \times 16$ 块的下半部分错、或每隔 $32$ 列错），往往比具体的误差数值本身更有诊断价值。

### 2.2 计算验证视角（Computational Perspective）

当矩阵规模达到 $n = 15040$ 时，如何高效获得参考答案？

- **朴素参考实现过慢**：用易于验证的慢速 $O(n^3)$ 算法（如 CPU 三重循环或朴素 GPU 核函数）计算参考结果，耗时比优化后的 Tensor Core GEMM 慢**多个数量级**。
- **Freivalds 随机检验算法（Freivalds' Algorithm）**：利用线性代数恒等式
  $$C = AB \implies Cx = A(Bx)$$
  随机选取向量 $x \in \mathbb{Z}^n$，先计算 $y = Bx$，再计算 $Ay$ 与 $Cx$ 并比对二者是否相等。该验证仅需**三次矩阵-向量乘法**，时间复杂度从 $O(n^3)$ 降至 **$O(n^2)$**，即可在极高概率下捕获任意矩阵乘错误（重复 $t$ 次独立随机检验，漏检概率不超过 $2^{-t}$）。
- **与可信高性能库比对**：直接调用 **cuBLAS / cuBLASLt** 的 INT8 GEMM（`cublasGemmEx` / `cublasLtMatmul`）作为黄金标准（Golden Reference）进行逐元素比对。

---

## 3. 矩阵乘法的视角转换与朴素 WMMA 实现

### 3.1 矩阵乘法的两种经典视角与固定分块分解

给定输入矩阵 $A \in \mathbb{I}_8^{m \times k}$ 与 $B \in \mathbb{I}_8^{k \times n}$，计算输出矩阵 $C \in \mathbb{I}_{32}^{m \times n}$：

- **自底向上视角（Bottom-up）**：将结果矩阵的单个元素表示为行向量与列向量的内积：
  $$c_{ij} = \sum_{l=1}^{k} a_{il} b_{lj}$$
  直接导出朴素的 $O(mnk)$ 算法（对方阵为 $O(n^3)$，单元素/单行归约复杂度为 $O(k)$ / $O(nk)$）。
- **自顶向下视角（Top-down）**：将大矩阵乘法递归分解为更小的子矩阵乘加：
  $$C = \begin{pmatrix} A_{11}B_{11} + A_{12}B_{21} & A_{11}B_{12} + A_{12}B_{22} \\ A_{21}B_{11} + A_{22}B_{21} & A_{21}B_{12} + A_{22}B_{22} \end{pmatrix}$$
  更优的递归分解（如 Strassen 算法）可将渐近复杂度降至 $O(n^{\log_2 7}) \approx O(n^{2.807})$。

**面向 Tensor Core 的固定尺寸分块（Fragment）视角**：与其分解为固定数量的子矩阵，不如将矩阵按硬件原语尺寸切分为**固定大小的瓦片（Tiles / Fragments）**。此后均假设 $n, m, k \bmod 16 = 0$，令 $m' = m/16,\; n' = n/16,\; k' = k/16$，将 $A$ 划分为 $16 \times 16$ 的子块矩阵：

$$A = \begin{pmatrix} A_{1:16;\; 1:16} & A_{1:16;\; 17:32} & \cdots & A_{1:16;\; k-15:k} \\ \vdots & \vdots & \ddots & \vdots \\ A_{m-15:m;\; 1:16} & A_{m-15:m;\; 17:32} & \cdots & A_{m-15:m;\; k-15:k} \end{pmatrix} =: \begin{pmatrix} A_{11} & A_{12} & \cdots & A_{1k'} \\ \vdots & \vdots & \ddots & \vdots \\ A_{m'1} & A_{m'2} & \cdots & A_{m'k'} \end{pmatrix}$$

对 $B$ 与 $C$ 做同样划分后，每个 $16 \times 16$ 的输出子块 $C_{ij}$ 可以直接写为子块级内积：

$$C_{ij} = \sum_{l=1}^{k'} \underbrace{A_{il} B_{lj}}_{\text{Tensor Core}}$$

其中每一个 $16 \times 16 \times 16$ 的小矩阵乘累加 $A_{il} B_{lj}$ 均由硬件 **Tensor Core** 通过 Warp 级指令原子化完成。

### 3.2 从标量朴素核函数到 CUDA WMMA 朴素核函数

CUDA 提供了 `nvcuda::wmma` 命名空间作为 Tensor Core 的高层 C++ 接口。将其与标量朴素实现逐行对照，可以看到结构上完全一一对应——差异仅在于**执行粒度从单线程（1 个输出元素）提升到整个 Warp（32 线程协作计算 $16 \times 16 = 256$ 个输出元素，即每线程持有 $256 / 32 = 8$ 个 `int32_t` 累加寄存器）**：

**标量朴素实现（每线程 1 个 `int32_t` 累加器）**：

```cpp
// (i, j) 遍历输出矩阵的单个元素
// 每个线程维护 1 个结果累加器
using result_t = int32_t;
using x_fragment_t = int8_t;
using y_fragment_t = int8_t;

result_t v;
v = 0;
for (int l = 0; l < k; l += 1) {
    x_fragment_t x;
    y_fragment_t y;
    x = A[i * k + l];
    y = B[j + l * n];
    v += x * y;
}
C[j + i * n] = v;
```

**WMMA 朴素实现（每 Warp 1 个 $16 \times 16$ Fragment，每线程 8 个 `int32_t` 累加器）**：

```cpp
// (i, j) 遍历输出矩阵的 16x16 Fragment 坐标
// 每个 Warp 计算 16 x 16 = 256 个结果 => 每线程 8 个累加器
using result_t     = fragment<accumulator, 16, 16, 16, int32_t>;
using x_fragment_t = fragment<matrix_a,    16, 16, 16, int8_t, row_major>;
using y_fragment_t = fragment<matrix_b,    16, 16, 16, int8_t, row_major>;

result_t v;
fill_fragment(v, 0);
for (int l = 0; l < k; l += 16) {
    x_fragment_t x;
    y_fragment_t y;
    load_matrix_sync(x, A + i * 16 * k + l, k);
    load_matrix_sync(y, B + j * 16 + l * n, n);
    mma_sync(v, x, y, v);
}
store_matrix_sync(C + j * 16 + i * n * 16, v, m, mem_col_major);
```

> **代码工程注记**：上述代码忠实还原自讲义 Slide 25。在调用 `store_matrix_sync(ptr, frag, ldm, layout)` 时，实际工程中若希望 `C` 与标量版本保持一致的行主序存储，应传入 `ldm = n` 且 `layout = mem_row_major`（讲义中基准为方阵 $m = n$，且测试 harness 对输出布局约定做了对应匹配）。

### 3.3 朴素 WMMA 的实测性能与瓶颈初诊

在 Quadro RTX 4000（TU104）上以 $n = 15040$ 测试该朴素 WMMA 核函数（总运算量 $2 n^3 = 2 \times 15040^3 \approx 6.804 \times 10^{12}$ ops）：

- **实测耗时**：**1482.537 ms**，折合有效吞吐约 **4.59 TOPS**（讲义调侃："4000 billion operations per second sounds like a lot..."）。
- **理论极限（Speed of Light, SOL）**：Quadro RTX 4000 的 INT8 Tensor Core 峰值为 **$\approx 114\text{ TOPS}$**。
- **利用率**：朴素 WMMA 仅发挥了硬件理论算力的 **$\approx 4\%$**！

遵循 Stephen Jones（GTC'22）强调的 CUDA 性能优化铁律——**不要盲猜，直接打开 Nsight Compute 看硬件剖析数据**——讲义通过 Profiler 迅速锁定了第一大杀手：**Tensor Core 加载指令中的非合并全局内存访问**。

---

## 4. 诊断与消除非合并访存：转置 $B$ 矩阵（$B \to B^T$）

### 4.1 为什么 `row_major` 的 `B` 会引发严重的 LG-Throttle 停顿？

在朴素 WMMA 代码中：

```cpp
using y_fragment_t = fragment<matrix_b, 16, 16, 16, int8_t, row_major>;
// ...
load_matrix_sync(y, B + j * 16 + l * n, n);
```

- `load_matrix_sync` 负责从全局内存抓取一个 $16 \times 16$ 的 `int8_t` 子块，并按架构内部映射规则分发到 Warp 内 32 个线程的寄存器中。
- 当 $B$ 为**行主序（`row_major`）**时，沿着内层归约维度 $k$ 加载 16 行数据，相邻两行在全局内存中的地址跨越了高达 $n = 15040$ 字节的步长（strided access）；且每行仅需读取 **16 字节**（16 个 `int8_t`），远小于 GPU L2 缓存的 32 字节 Sector 粒度与 L1 的 128 字节 Cache Line 粒度。
- **后果链条**：
  $$\text{非合并跨步读（Uncoalesced Access）} \implies \text{全局/局部访存队列（LSU Queue）被占满} \implies \text{Warp 尝试发射新加载指令时发生 \textbf{LG-Throttle 停顿}}$$

### 4.2 用 $O(n^2)$ 预处理转置 $B$ 换取 `col_major` 连续访存

只需将 `y_fragment_t` 的内存布局声明为 `col_major`（即输入预先转置好的 $B^T$，使其沿 $k$ 维度内存连续）：

```cpp
// (i, j) 遍历输出矩阵的 16x16 Fragment 坐标
// 每个 Warp 计算 16 x 16 = 256 个结果 => 每线程 8 个累加器
using result_t     = fragment<accumulator, 16, 16, 16, int32_t>;
using x_fragment_t = fragment<matrix_a,    16, 16, 16, int8_t, row_major>;
using y_fragment_t = fragment<matrix_b,    16, 16, 16, int8_t, col_major>;

result_t v;
fill_fragment(v, 0);
for (int l = 0; l < k; l += 16) {
    x_fragment_t x;
    y_fragment_t y;
    load_matrix_sync(x, A + i * 16 * k + l, k);
    load_matrix_sync(y, B + j * 16 * k + l, k);
    mma_sync(v, x, y, v);
}
store_matrix_sync(C + j * 16 + i * n * 16, v, m, mem_col_major);
```

如何获取转置矩阵 $B^T$？只需在 GEMM 之前单独启动一个转置核函数。由于转置是 **$O(n^2)$** 操作，而矩阵乘法是 **$O(n^3)$** 操作，在大矩阵下预处理开销几乎可以忽略：

| 阶段（$n = 15040$） | `row-major`（朴素） | `col-major`（预转置 $B^T$） |
|---|---|---|
| `preproc`（转置预处理） | — | **6.198 ms** |
| `gemm`（主核函数） | 1482.537 ms | **922.197 ms** |
| 有效算力（GEMM） | ~4.59 TOPS | **~7.38 TOPS（$1.61\times$ 加速）** |

### 4.3 剖析器陷阱：为什么 LG-Throttle 停顿比例没有下降？

从 Nsight Compute 的内存视图可以看到，修复访存模式后，实际从全局内存传输的数据总量大幅下降。然而查看 Warp Stall 统计时会出现一个反直觉现象：**LG-Throttle 停顿指标似乎并没有改善？**

讲义精准点破了 Nsight Compute 指标的定义陷阱：

> **Stalls are cycles spent in state per Selected cycle.**
> 停顿指标衡量的是「**平均每发射一条指令（每个 Selected 周期）所伴随的停顿周期数**」。修复非合并访存后，完成同样计算所需的访存事务与指令总数大幅减少，导致分母（Selected cycles）也同步变小；在依然严重受限于全局内存带宽（Memory-bound）的状态下，每条剩余访存指令分摊到的 LG-Throttle 相对周期数仍可能维持高位，即便绝对运行时间已经从 1482.5 ms 锐减至 922.2 ms。

要真正突破内存墙，必须启用标准 CUDA 核函数优化工具箱。

---

## 5. 第一步优化：多级存储层级的数据复用（Memory Reuse）

讲义引用了 FlashAttention（Dao et al., 2022）与 NVIDIA CUDA 编程模型中的经典存储层级金字塔，指出 GPU 内部带宽与容量存在剧烈剪刀差：
- **主存（CPU DRAM）**：带宽最低（~12.8 GB/s），容量最大（$> 1\text{ TB}$）；
- **显存（GPU HBM / GDDR）**：例如 A100 HBM 1.5 TB/s（40 GB），Quadro RTX 4000 GDDR6 416 GB/s（8 GB）；
- **片上 SRAM（Shared Memory / L1）**：带宽高出约一个数量级（如 A100 19 TB/s，20 MB 总量）；
- **寄存器文件（Register File）**：速度最快、延迟最低、带宽最高。

优化的第一原则就是：**从最快的存储层级（寄存器）开始复用数据，再逐级向下利用共享内存。**

### 5.1 寄存器级复用：每 Warp 计算 $3 \times 3$ Fragment 瓦片

与其让每个 Warp 仅计算 $1 \times 1$ 个输出 Fragment（每线程 8 个 `int32_t` 累加器），不如让每个 Warp 一次性维护 **$3 \times 3 = 9$ 个输出 Fragment**（对应 $48 \times 48$ 输出子块，每线程 72 个 `int32_t` 累加器）：

- 在内层循环的每一步（`l += 16`）：
  - 加载 3 个 $B$ Fragment 到寄存器数组 `y_fragments[3]`；
  - 依次加载 3 个 $A$ Fragment 到单个寄存器变量 `x`，每次将 `x` 与全部 3 个 `y_fragments[jj]` 执行外积乘加。
- **算术密度（Arithmetic Density，定义为 MMA 次数 / 加载 Fragment 次数）**：
  - 朴素核函数：加载 2 个 Fragment（1 个 $A$ + 1 个 $B$）执行 1 次 `mma_sync` $\implies \text{密度} = 1/2 = 0.5$。
  - $3 \times 3$ 寄存器分块：加载 $3 + 3 = 6$ 个 Fragment 执行 $3 \times 3 = 9$ 次 `mma_sync` $\implies \text{密度} = 9/6 = 3/2 = 1.5$。
  - **效果**：全局内存读取量直接降低为原来的 **$1/3$**！其底层思想与优化标量 GEMM 的寄存器外积分块完全一致。

```cpp
result_t v[3][3];
// ... 将 v[0..2][0..2] 全部初始化为 0（fill_fragment）
for (int l = 0; l < k; l += 16) {
    y_fragment_t y_fragments[3];
    for (int jj = 0; jj < 3; ++jj)
        load_matrix_sync(y_fragments[jj], B + (j + jj) * 16 * k + l, k);
    for (int ii = 0; ii < 3; ++ii) {
        x_fragment_t x;
        load_matrix_sync(x, A + (i + ii) * 16 * k + l, k);
        for (int jj = 0; jj < 3; ++jj) {
            mma_sync(v[jj][ii], x, y_fragments[jj], v[jj][ii]);
        }
    }
}
```

**剖析器反馈与寄存器压力权衡**：
- 全局内存传输量骤降，LG-Throttle 停顿终于显著下降，主核函数耗时从 **922.2 ms** 进一步腰斩至 **513.2 ms**（~13.26 TOPS）。
- **代价（Drawback）**：**寄存器压力（Register Pressure）限制了占有率（Occupancy）**。仅 `v[3][3]` 就消耗了每线程 $9 \times 8 = 72$ 个 32-bit 寄存器，加上 `y_fragments[3]`、`x` 与循环地址变量，每 SM 可驻留的活跃 Warp 数被迫降低。
- **为何依然大幅提速**：虽然更低的占有率削弱了硬件通过 Warp 切换自动隐藏访存延迟的能力，但因为访存总量减少了 $3\times$，「需要隐藏的延迟本身」也大幅缩水，整体依然净赚！
- **瓶颈上限**：继续扩大单 Warp 寄存器分块（如 $4 \times 4$ 需要 128 个累加寄存器）会触发严重寄存器溢出（Spilling），此时必须引入尚未启用的下一级片上存储——**共享内存（`__shared__` Memory）**。

### 5.2 共享内存级复用：9-Warp 线程块分块（$144 \times 144$ 输出瓦片）

通过 `__shared__` 内存作为软件可控的高速缓存，可以让同一个 Thread Block 内的多个 Warp **跨 Warp 共享**从全局内存加载的 $A$ 和 $B$ 子块。

讲义为简洁起见采用对称的 **$3 \times 3$ Warp 网格配置**：
- 每个 Thread Block 包含 **$9$ 个 Warp**（共 $9 \times 32 = 288$ 个线程），逻辑排列为 $3 \times 3$ 个 Warp 瓦片（坐标 `is, js` $\in \{0, 1, 2\}$）。
- 每个 Warp 依然计算 $3 \times 3$ 个 $16 \times 16$ Fragment（$48 \times 48$ 元素），因此整个线程块负责的输出瓦片尺寸为：
  $$(3 \times 3 \times 16) \times (3 \times 3 \times 16) = 144 \times 144\text{ 个输出元素}$$
- 沿 $k$ 维度每次推进 16 列，整个线程块只需加载 9 个 $A$ Fragment 和 9 个 $B$ Fragment 到共享内存 `xx[3*3][16*16]` 和 `yy[3*3][16*16]`，恰好**每个 Warp 协作负责加载 1 个 $A$ Fragment 与 1 个 $B$ Fragment**！这样每个加载的 Fragment 会被同一行/列的 3 个 Warp 共享，全局内存流量在寄存器复用基础上**再降 $3\times$**（累计相对朴素版本降低 $9\times$）。

**使用 128-bit 向量化指令（`int4`）将数据加载到共享内存**：

```cpp
// prologue
int lane_id = threadIdx.x % 32;
int warp_id = threadIdx.x / 32;
__shared__ int8_t xx[3 * 3][16 * 16];
// ... 在主循环内部
for (int ks = 0; ks < k; ks += K) {
    __syncthreads();
    const int8_t *x_ptr = A + l + (ib + warp_id) * 16 * k;
    int s = (32 * lane_id) % 16;
    for (int t = (32 * lane_id) / 16; t < 16; t += (32 * 32) / 16) {
        int4 l = *reinterpret_cast<const int4 *>(x_ptr + t * k + s);
        *reinterpret_cast<int4 *>(&xx[warp_id][t * 16 + s]) = l;
    }
    // ... 同理加载 yy[warp_id]
```

> **代码工程注记**：上述代码忠实还原自 Slide 51。由于单个 `int4` 宽 **16 字节**，而 $16 \times 16$ 的 `int8_t` Fragment 恰好每行就是 16 字节（共 16 行 = 256 字节），实际按 16 字节步长（`sizeof(int4) = 16`）组织向量化加载时，一个 Warp 的前 16 个 lane（`lane_id = 0..15`）各发射一次 `LDG.128`（`int4`）即可一拍搬完整个 $16 \times 16$ Fragment（或者 32 个 lane 各搬运一个 8 字节 `int2`）；Slide 51 中的循环框架展示了通用的跨步分块搬运模板（当 `K` 大于 16 或元素位宽变化时同样适用）。

**同步后从共享内存加载 Fragment 并计算**（此时矩阵步长 `ldd` 变为常数 `16`）：

```cpp
__syncthreads();
y_fragment_t y_fragments[3];
for (int jj = 0; jj < 3; ++jj) {
    load_matrix_sync(y_fragments[jj], &yy[jj + 3 * js][0], 16);
}
for (int ii = 0; ii < 3; ++ii) {
    x_fragment_t x;
    load_matrix_sync(x, &xx[ii + 3 * is][0], 16);
    for (int jj = 0; jj < 3; ++jj) {
        mma_sync(v[jj][ii], x, y_fragments[jj], v[jj][ii]);
    }
}
```

### 5.3 阶段性战果与新瓶颈浮现

引入共享内存分块后：
- 全局内存传输量再度大幅下降，LG-Throttle 停顿**几乎被完全消除**。
- **并发与溢出的微妙博弈（Slide 54）**：为了隐藏 `__syncthreads()` 块内同步栅栏的等待停顿，需要要求每个 SM 至少驻留 **2 个并发 Thread Block**（例如借助 `__launch_bounds__`）。在 Turing SM 65,536 个 32-bit 寄存器的总预算下，2 个 288 线程的块共 576 线程，每线程可用寄存器上限被压缩至 $\approx 112$（按分配粒度常低至 96），从而引发了**寄存器溢出（Register Spilling）**到局部内存（Local Memory）。
- 即便存在一定溢出，仅凭以上「教科书级」标准优化，主核函数已实现 **$4.47\times$ 加速**：

| 阶段（$n = 15040$） | `row-major` | `col-major` | `register reuse` | `shared memory` |
|---|---|---|---|---|
| `preproc` | — | 6.2 ms | 6.3 ms | 6.1 ms |
| `gemm` | 1482.5 ms | 922.2 ms | 513.2 ms | **331.9 ms** |
| GEMM 实测算力 | ~4.59 TOPS | ~7.38 TOPS | ~13.26 TOPS | **~20.50 TOPS** |

然而此时打开 Nsight Compute 审视新瓶颈，却得出了一个令人意外的结论（Slide 58）：**「共享内存其实并没有那么快（Shared memory is not actually all that fast）！」**——瓶颈已从全局内存转移到了**内层循环中 `load_matrix_sync` 从共享内存读取数据的开销**。

---

## 6. 第二步优化：数据布局与不透明 WMMA Fragment 预重排

这是本讲最具创造性的核心技巧：**如何在不依赖内联 PTX/SASS（不使用 `ldmatrix` + `mma.sync`）的前提下，绕开 `wmma::load_matrix_sync` 在内层循环中产生的海量地址计算与数据重排（Shuffling）开销？**

### 6.1 洞察：利用不透明 Fragment 布局的「运行期不变性」

在共享内存版本的内层循环中，每一次调用 `load_matrix_sync` 从共享内存读取 $16 \times 16$ 子块，编译器生成的代码都需要执行复杂的地址映射与跨通道数据洗牌，将行/列主序矩阵元素分散装入 Warp 内 32 个线程的私有寄存器中。

NVIDIA 官方 CUDA 文档对此有一句著名免责声明：
> *"The mapping of matrix elements into fragment internal storage is unspecified and subject to change in future architectures."*
> （矩阵元素映射到 Fragment 内部存储的布局是未指定的，且可能在未来架构中改变。）

对此，Erik Schultheis 给出了一个极其务实的系统级洞察（Slide 62）：
> **「一个完全合理的假设是：这种内部布局至少不会在同一次程序运行期间（during the runtime of the program）发生改变 :)」**

因此，我们完全不需要知道也不需要硬编码某款 GPU 上 `frag.x` 内部究竟对应哪行哪列——只需**用 `load_matrix_sync` 完成一次数据重排，随后直接按线程寄存器原始二进制布局对 Fragment 进行序列化存储与反序列化读取！**

### 6.2 直接透传不透明布局：`mma_store_direct` 与 `mma_load_direct`

对于 Turing 上的 `fragment<matrix_a/b, 16, 16, 16, int8_t, ...>`，整个 Warp 持有一个 $16 \times 16 = 256$ 字节的矩阵子块，平均每个线程的 `frag.x` 恰好占用 $256 / 32 = 8$ 字节，即一个 **`int2`**！

因此，将整个 Warp 的寄存器 Fragment 按 `lane_id` 线性写入连续的 256 字节内存区（或从中读回），只需每线程一条 64-bit 向量化指令（`STS.64` / `LDS.64` 或 `STG.64` / `LDG.64`），**完全零 Bank 冲突（Shared Memory）且 100% 合并访存（Global Memory）**：

```cpp
template <class Fragment>
__device__ void mma_store_direct(const Fragment &frag, Fragment *target) {
    int lane_id = threadIdx.x % 32;
    reinterpret_cast<int2 *>(target)[lane_id] =
        *reinterpret_cast<const int2 *>(frag.x);
    __syncwarp();
}

template <class Fragment>
__device__ Fragment mma_load_direct(const Fragment *source) {
    int lane_id = threadIdx.x % 32;
    Fragment frag;
    *reinterpret_cast<int2 *>(frag.x) =
        reinterpret_cast<const int2 *>(source)[lane_id];
    __syncwarp();
    return frag;
}
```

### 6.3 Shuffle 1：在全局 $\to$ 共享搬运时完成洗牌，内层循环直接向量化读取

将洗牌步骤上移到「全局内存 $\to$ 共享内存」阶段（每个 Fragment 仅执行 1 次），而在复用率高达 $3\times$（跨 Warp）$\times 3\times$（Warp 内）的内层计算循环中彻底移除 `load_matrix_sync`，替换为 `mma_load_direct`：

**更新后的加载阶段（Global $\to$ Register via `load_matrix_sync` $\to$ Shared via `mma_store_direct`）**：

```cpp
__syncthreads();
x_fragment_t x;
load_matrix_sync(x, A + l + (ib + warp_id) * 16 * k, k);
mma_store_direct(x, &xx[warp_id][0]);

y_fragment_t y;
wmma::load_matrix_sync(y, B + l + (jb + warp_id) * k * 16, k);
mma_store_direct(y, &yy[warp_id][0]);
__syncthreads();
```

**更新后的计算循环（内层彻底化为纯向量化 `LDS.64` + `IMMA`）**：

```cpp
y_fragment_t y_fragments[3];
for (int jj = 0; jj < 3; ++jj) {
    y_fragments[jj] = mma_load_direct(&yy[jj + 3 * js][0]);
}
for (int ii = 0; ii < 3; ++ii) {
    x_fragment_t x = mma_load_direct(&xx[ii + 3 * is][0]);
    for (int jj = 0; jj < 3; ++jj) {
        mma_sync(v[jj][ii], x, y_fragments[jj], v[jj][ii]);
    }
}
```

**Shuffle 1 的剖析器表现与权衡（Slides 66–69）**：
- **显著收益**：
  - **寄存器溢出彻底消失（No more register spills）**！移除内层循环中的 `load_matrix_sync` 后，活跃地址临时变量锐减，不再触碰寄存器上限。
  - **Short Scoreboard 停顿降低**（共享内存读取变成了干净利落的 `LDS.64`，无 Bank 冲突与多余指令）。
  - **LG-Throttle 停顿大幅下降**（寄存器溢出导致的 Local Memory 访问被消除）。
  - 主核函数耗时从 **331.9 ms** 暴降至 **193.8 ms**（~35.11 TOPS）。
- **新出现的退化**：
  - **全局内存访问量反而增加了，且 Long Scoreboard 停顿大幅上升**（讲义 Slide 69 指出在局部对比下净增益受限，原因在于 `load_matrix_sync` 从全局内存抓取时，无法像先前手写的 `int4` 连续加载那样达到最优的 Sector 利用率与向量化合并度）。

### 6.4 Shuffle 2：将布局洗牌彻底提至 $O(n^2)$ 预处理核函数

既然「转置 $B$」可以作为 $O(n^2)$ 预处理从 $O(n^3)$ 主循环中剥离，那么**将 $A$ 和 $B$ 的整个矩阵预先洗牌（Pre-swizzle）为 WMMA 内部 Fragment 线性布局**同样是 $O(n^2)$ 操作！

**离线预洗牌核函数 `swizzle_kernel_a`（$B$ 矩阵同理）**：

```cpp
__global__ void swizzle_kernel_a(x_fragment_t *a,
                                 const int8_t *a_raw, int m, int k) {
    int warp_id = threadIdx.x / 32;
    int i = 2 * blockIdx.x + warp_id % 2;
    int j = 2 * blockIdx.y + warp_id / 2;
    if (i * 16 >= m || j * 16 >= k)
        return;
    x_fragment_t x;
    load_matrix_sync(x, a_raw + (j + i * k) * 16, k);
    mma_store_direct(x, a + (j + i * k / 16) * 32);
}
```

> **指针步长注记**：代码中 `a + (j + i * k / 16) * 32` 乘以 `32` 是因为每个线程的 `x_fragment_t` 实例大小为 8 字节（`int2`），一个 Warp（32 线程）的完整 $16 \times 16$ Fragment 占据连续的 $32 \times 8 = 256$ 字节，正好对应 32 个 `x_fragment_t` 槽位。

**主 GEMM 核函数回归全链路线性向量化加载（Global $\to$ Reg $\to$ Shared $\to$ Reg）**：

```cpp
__syncthreads();
x_fragment_t x = mma_load_direct(A + (l / 16 + (ib + warp_id) * k / 16) * 32);
mma_store_direct(x, &xx[warp_id][0]);
y_fragment_t y = mma_load_direct(B + (l / 16 + (jb + warp_id) * k / 16) * 32);
mma_store_direct(y, &yy[warp_id][0]);
__syncthreads();
```

内层计算循环保持完全不变！至此，主核函数中**不再出现哪怕一次 `wmma::load_matrix_sync`**：
- 全局内存读取变为完全合并的线性 `LDG.64`（`mma_load_direct`），全局访存总量恢复到先前的最优低值；
- 共享内存写入与读取变为零 Bank 冲突的 `STS.64` / `LDS.64`；
- 线性地址计算大幅减少了执行的整数地址指令总数，Warp Stalls 进一步收敛。

---

## 7. 全流程基准测试、编译器代码生成与 Speed-of-Light 评估

### 7.1 六版本端到端性能对比（Quadro RTX 4000，$n = 15040$）

讲义 Slide 78 给出了完整的实测演进数据表（$n = 15040$ 方阵，总计算量 $2 \times 15040^3 \approx 6.804\text{ TOps}$）：

| 性能指标（$n = 15040$） | `row-major` | `col-major` | `registers` | `smem` | `shuffle 1` | `shuffle 2` |
|---|---|---|---|---|---|---|
| `preproc`（预处理耗时） | — | 6.2 ms | 6.3 ms | 6.1 ms | 5.1 ms | 11.2 ms |
| `gemm`（主核函数耗时） | 1482.5 ms | 922.2 ms | 513.2 ms | 331.9 ms | 193.8 ms | **178.3 ms** |
| 端到端总耗时（`preproc + gemm`） | 1482.5 ms | 928.4 ms | 519.5 ms | 338.0 ms | 198.9 ms | **189.5 ms** |
| GEMM 实测算力（TOPS） | ~4.59 | ~7.38 | ~13.26 | ~20.50 | ~35.11 | **~38.16** |
| 相对朴素版本加速比（GEMM） | $1.00\times$ | $1.61\times$ | $2.89\times$ | $4.47\times$ | $7.65\times$ | **$8.31\times$** |

- **预处理权衡验证**：从 `shuffle 1` 到 `shuffle 2`，预处理耗时翻倍（从 5.1 ms 增至 11.2 ms，增加 +6.1 ms，因为同时预洗牌 $A$ 与 $B$），但主 GEMM 耗时下降了 15.5 ms（193.8 ms $\to$ 178.3 ms），端到端净胜 **9.4 ms**，且矩阵越大，$O(n^2)$ 相对 $O(n^3)$ 的占比越小。
- **对比 Speed-of-Light**：仅凭 Part I 的纯 C++ WMMA 代码（尚未启用双缓冲与更大分块），Tensor Core 利用率已达到约 **40% SOL**（对比 cuBLASLt 的近极限表现，Part I 在零内联汇编条件下完成了从 ~4% 到 ~40% 的十倍级跨越）。

### 7.2 编译器代码生成（`ptxas` / SASS）与 Epilogue 写回视角

虽然源码完全停留在标准 CUDA C++，理解 `nvcc` / `ptxas` 在 Turing（`sm_75`）上的代码生成行为是诊断上述每一步变化的关键：

1. **WMMA 到 SASS 的降级（Lowering）**：
   - `wmma::mma_sync`（`16×16×16` `s8×s8→s32`）在 `sm_75` 上被 `ptxas` 展开为 4 条硬件原语 **`IMMA.8816.S32.S8.S8.SATF` / `IMMA.8816.S32.S8.S8`** 指令（每条完成 $8 \times 8 \times 16$ 矩阵乘累加，4 条拼出 $16 \times 16 \times 16$）。
   - `mma_load_direct` / `mma_store_direct` 中的 `int2` 指针读写被直接编译为单条 **`LDG.E.64` / `STS.64` / `LDS.64`**，而原始 `wmma::load_matrix_sync` 则生成多条窄位宽访存加复杂的地址计算与字节重排指令（`IMAD`/`PRMT`/`LOP3`），不仅增加指令发射压力，还抬高寄存器存活数量导致 Spilling。
2. **Epilogue 写回限制**：
   - 由于 `wmma::fragment<accumulator, 16, 16, 16, int32_t>` 的内部寄存器布局同样不透明，纯 WMMA 核函数在主循环结束后必须通过 `wmma::store_matrix_sync` 写回（对于 $3 \times 3$ 寄存器分块，按 `(ii, jj)` 依次将 9 个累加器 Fragment 写回全局内存或先经由共享内存暂存再合并写回）。若需要融合反量化缩放（Dequantization）或激活函数，纯 WMMA 通常需要经过共享内存中转（Epilogue Staging）。

---

## 8. 展望（Part II 进阶优化路线）与实践资源

Part I 在保持代码极度清晰、零内联汇编的前提下，已将 Tensor Core 利用率推升至 ~40%。讲义最后列出了 **Part II** 将进一步冲击 cuBLASLt 性能上限的四大核心优化方向（Slide 80）：

1. **双缓冲（Double Buffering / 软件流水线）**：在共享内存与寄存器层面建立双缓冲区，使当前瓦片的 `IMMA` 计算与下一瓦片的全局内存加载（`LDG`）重叠执行，彻底掩盖 Long Scoreboard 延迟。
2. **更大的线程块分块尺寸（Large Block Sizes）**：扩大块级输出瓦片与沿 $K$ 维度的分块步长（如 $K_{\text{tile}} = 32$ 或 $64$），进一步提升算术强度并成倍减少 `__syncthreads()` 同步频率。
3. **全宽向量化（Full Vectorization）**：将单次 64-bit（`int2`）加载合并升级为 GPU 最宽的 128-bit（`int4`）向量化加载/存储（例如每个线程连续搬运 2 个相邻 Fragment 或多步 $K$ 数据），减半访存指令数。
4. **精细的指令排序（Careful Instruction Sequencing）**：手工交错排列 `LDS`（共享内存加载）与 `IMMA`（Tensor Core 乘加）指令，避免寄存器记分牌（Scoreboard）阻塞，持续喂饱 Tensor Core 与 LSU 两条硬件流水线。

> **课程实验与交流**：完整实践题目位于 [Aalto 2025 Open (`ppc-exercises.cs.aalto.fi`)](https://ppc-exercises.cs.aalto.fi)；如对本讲代码或评测环境有任何疑问、建议或 Bug 反馈，可在 GPU MODE Discord 联系作者 **`@ngc92`**。
