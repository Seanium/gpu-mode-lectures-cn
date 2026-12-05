---
title: 注意力核函数：FA1/FA3、Ring Attention 与 StreamingLLM（L12/L13/L36/L72）
---

本模块系统整理 GPU MODE 课程中关于**现代注意力算子（Attention Kernels）与长序列推理**的四场核心讲座：从 **Lecture 12** 使用 PyTorch/Numba/CUDA 从零手写 FlashAttention 并深度剖析寄存器溢出（Register Spilling），到 **Lecture 13** 的 Log-Sum-Exp（LSE）分块归约数学与多卡序列并行（Ring Attention / Striped Attention / Flash-Decoding），再到 **Lecture 36** 在 NVIDIA Hopper（H100）上利用 WGMMA、TMA、Warp Specialization、Ping-Pong 调度与 FP8 非相干处理打造 FlashAttention-3，最后到 **Lecture 72** 揭示 Attention Sinks 机制与 StreamingLLM 无限流式推理架构。

---

## Lecture 12：从零手写 FlashAttention（PyTorch → Numba → CUDA）与寄存器溢出剖析

> **主讲人**：Daniel Haziza（对应上游 `lecture_012/`：`flash_attention.ipynb`、`flash_attention.cu`、`flash_attention_spilling_from_registers.cu`、`main.cu`、`torch_extension_template.cu`）

### 12.1 标准注意力的 $O(N^2)$ HBM 瓶颈与 FlashAttention 核心思想

给定查询矩阵 $Q \in \mathbb{R}^{N_{\text{out}} \times d}$、键矩阵 $K \in \mathbb{R}^{N_{\text{inp}} \times d}$ 和值矩阵 $V \in \mathbb{R}^{N_{\text{inp}} \times d}$（预训练自注意力中通常 $N_{\text{out}} = N_{\text{inp}} = N$，头维度 $d \in \{64, 128, 256\}$），缩放点积注意力（Scaled Dot-Product Attention）定义为：

$$
S = \frac{1}{\sqrt{d}} Q K^T \in \mathbb{R}^{N \times N}, \qquad P = \text{Softmax}(S) \in \mathbb{R}^{N \times N}, \qquad O = P V \in \mathbb{R}^{N \times d}
$$

在标准（朴素）PyTorch 实现中，计算被拆分为三个独立算子：
1. GEMM 写出 $S \in \mathbb{R}^{N \times N}$ 到全局显存（HBM）；
2. Softmax 从 HBM 读回 $S$、写回 $P \in \mathbb{R}^{N \times N}$ 到 HBM；
3. 第二个 GEMM 从 HBM 读回 $P$ 与 $V$，写出 $O$。

当序列长度 $N$ 增大时，中间矩阵 $S$ 与 $P$ 的体积以 $O(N^2)$ 增长，导致算子被 **HBM 读写带宽（Memory Bandwidth）** 死死锁住，Tensor Core 长期空转。

**FlashAttention 的 IO 感知（IO-Aware）设计**通过两项技术彻底消除 $N \times N$ 中间矩阵的 HBM 物化：
1. **分块（Tiling）+ 核函数融合（Kernel Fusion）+ 在线 Softmax（Online Softmax）**：将 $Q$ 划分为 $T_r = \lceil N / B_r \rceil$ 个大小为 $B_r \times d$ 的块，将 $K, V$ 划分为 $T_c = \lceil N / B_c \rceil$ 个大小为 $B_c \times d$ 的块，在片上高速 SRAM（Shared Memory + Registers）中逐块完成 $S_i^{(j)} = Q_i K_j^T / \sqrt{d}$、在线 Softmax 统计量更新与 $O_i$ 累加，全程不将 $S$ 与 $P$ 写回 HBM。
2. **反向重计算（Recomputation）**：前向仅额外保存长度为 $N$ 的标量向量 `logsumexp` $L_i = m_i^{(T_c)} + \log(\ell_i^{(T_c)})$，反向传播时在片上重算 $S_i^{(j)}$ 与 $P_i^{(j)}$，将显存复杂度从 $O(N^2)$ 降至 $O(N)$。

![FlashAttention-2 前向算法（Algorithm 1）：外层循环遍历 Q 块（由不同 Thread Block 并行），内层循环流式加载 K/V 块并在片上完成 Online Softmax 缩放与输出累加](/assets/images/lecture_012/flash_attention_fwd.png)

> **工程勘误提示**：原论文 Algorithm 1 图片第 10 行公式写作 $\text{diag}(e^{m_i^{(j-1)} - m_i^{(j)}})^{-1} O_i^{(j-1)}$，其中上标 $^{-1}$ 是论文排版笔误（实际应为 $\text{diag}(e^{m_i^{(j-1)} - m_i^{(j)}}) O_i^{(j-1)}$，因为 $m_i^{(j)} \ge m_i^{(j-1)}$，缩放因子 $e^{m_i^{(j-1)} - m_i^{(j)}} \le 1$ 用来将旧累加值重新对齐到新的行最大值基准）。上游所有参考代码（PyTorch、Numba、CUDA）均采用正确的 `exp(last_m - m) * O_i`。

### 12.2 FlashAttention-1 到 FlashAttention-2 的循环顺序反转

FlashAttention-2 相比 FlashAttention-1 的关键算法改进在于**反转内外循环顺序**与**延迟归一化**：

| 维度 | FlashAttention-1（外层 $K_j, V_j$，内层 $Q_i, O_i$） | FlashAttention-2（外层 $Q_i$，内层 $K_j, V_j$） |
|---|---|---|
| 并行映射 | 难以沿 $Q$ 序列维度无冲突并行，若切分需跨 Block 原子写 $O_i$ | 每个 Thread Block 独立负责一个 $Q_i$ 块（`grid = (T_r,)`），彻底消除 $O_i$ 的原子写与 HBM 反复读写 |
| $O_i$ 的 HBM 访问 | 内层每遍历一次 $i$ 都要将 $O_i$ 从 HBM 读入再写回 | $O_i$ 常驻片上寄存器，仅在 $j$ 循环结束后写回 HBM **一次** |
| 非矩阵乘（Non-Matmul）缩放开销 | 每轮迭代对 $O_i$ 同时乘以 $\ell_i^{(j-1)}$ 并除以 $\ell_i^{(j)}$ | 内层迭代仅维护未归一化分子 $O_i^{(j)} \leftarrow e^{m_i^{(j-1)}-m_i^{(j)}} O_i^{(j-1)} + \tilde{P}_i^{(j)} V_j$，最后一步统一除以 $\ell_i^{(T_c)}$ |

### 12.3 三阶段渐进式实现：Torch → Numba → CUDA

#### 阶段一：纯 PyTorch 分块算法验证

上游 `flash_attention.ipynb` 首先用纯 PyTorch 显式双层循环实现 FlashAttention-2 前向算法（$B_r = 16, B_c = 16$），并与 `torch.nn.functional.scaled_dot_product_attention` 和 `torch.logsumexp(S, dim=-1)` 比对绝对误差（要求 `< 5e-5`）：

```python
def flash_attention_torch(Q, K, V, O, L, N_inp, N_out, d) -> None:
    B_c = 16
    B_r = 16
    T_c = (N_inp + B_c - 1) // B_c
    T_r = (N_out + B_r - 1) // B_r

    scaling = 1 / math.sqrt(d)

    # Q, O, L 按 T_r 切分；K, V 按 T_c 切分
    for i in range(T_r):
        Q_i = Q[i * B_r : (i + 1) * B_r]
        O_i = torch.zeros(B_r, d)
        L_i = torch.zeros(B_r, 1)
        m_i = torch.full((B_r, 1), -math.inf)
        last_m_i = m_i
        for j in range(T_c):
            K_j = K[j * B_c : (j + 1) * B_c]
            V_j = V[j * B_c : (j + 1) * B_c]
            S_i = scaling * (Q_i @ K_j.T)
            m_i = torch.maximum(m_i, S_i.max(dim=-1, keepdim=True).values)
            P_i = torch.exp(S_i - m_i)
            L_i = torch.exp(last_m_i - m_i) * L_i + P_i.sum(dim=-1, keepdim=True)
            O_i = torch.exp(last_m_i - m_i) * O_i + P_i @ V_j
            last_m_i = m_i
        O_i = (1.0 / L_i) * O_i
        L_i = m_i + torch.log(L_i)
        O[i * B_r : (i + 1) * B_r] = O_i
        L[i * B_r : (i + 1) * B_r] = L_i
```

#### 阶段二：Numba CUDA —— 从全共享内存到寄存器私有化

在向 GPU 移植时，首先要核算共享内存（SMEM）与寄存器文件（Register File）容量。对于 $d = 128, B_r = 16, B_c = 16$（FP32，4 字节）：
- 输入与分数缓冲：`Q_i` ($16 \times 128 \times 4$) + `K_j` ($16 \times 128 \times 4$) + `V_j` ($16 \times 128 \times 4$) + `S` ($16 \times 16 \times 4$) $= 25,600\text{ B} \approx 25\text{ KB}$；
- 累加器与统计量：`l_i` ($16 \times 4$) + `m_i` ($16 \times 4$) + `O_i` ($16 \times 128 \times 4$) $= 8,320\text{ B} \approx 8\text{ KB}$。

第一版 `flash_attention_numba_all_smem` 将全部数组放入 SMEM（总计约 33 KB，且 `grid = (1,)` 单 Block 串行执行所有 $T_r$ 迭代），虽然正确但存在两个严重瓶颈：单 Block 无法打满所有 SM，且对 `O_i` 的高频读写全部落在 SMEM 而非寄存器中。

若直接把完整的 `O_i[B_r][d]` 声明为每线程私有数组，当线程块尺寸 `tpb = (32, 16)`（512 线程）时，所需寄存器空间高达：

$$
8320\text{ B} \times 512 \approx 4.26\text{ MB} \gg 256\text{ KB/SM（寄存器文件物理上限）}
$$

这将触发灾难性的寄存器溢出。**正确优化策略是按线程分工切分私有累加器**：每个线程只负责 `B_r // blockDim.y` 行和 `d // blockDim.x` 列！例如当 `tpb = (32, 16)` 时，每线程仅需维护 `l_i[1]`（4 B）、`m_i[1]`（4 B）、`O_i[1][4]`（16 B），总计 **24 B/线程**，整个 Block 仅占 $24 \times 512 = 12\text{ KB} \ll 256\text{ KB}$，完全驻留硬件寄存器！同时将外层 $i \in [0, T_r)$ 并行映射到 `grid = (T_r,)`，每个 Block 处理一个 $Q_i$ 块。

#### 阶段三：原生 CUDA 实现（`flash_attention.cu`）逐行拆解

上游 `upstream/lecture_012/flash_attention.cu` 设定编译期常量 `d = 128, B_r = 8, B_c = 32, block_dim_x = 128, block_dim_y = 8`（每 Block 共 1024 线程，每线程负责 `d_over_bdx = 1` 列与 `B_r_over_bdy = 1` 行）：

```cuda
constexpr int d = 128;
constexpr int B_r = 8;
constexpr int B_c = 32;
constexpr int block_dim_x = 128;
constexpr int block_dim_y = 8;
constexpr int d_over_bdx = d / block_dim_x;
constexpr int B_r_over_bdy = B_r / block_dim_y;

extern "C" __global__ void flash_attention_k(
    float *out, float *out_l,
    float *Q, float *K, float *V,
    float scaling, int n, int T_r, int T_c
) {
    int tid_x = threadIdx.x, tid_y = threadIdx.y;
    int bdy = blockDim.y, bdx = blockDim.x, bix = blockIdx.x;

    // 共享内存缓冲：Q_i(4KB) + K_j(16KB) + V_j(16KB) + S(1KB) = 37 KB
    __shared__ float Q_i[B_r][d];
    __shared__ float K_j[B_c][d];
    __shared__ float V_j[B_c][d];
    __shared__ float S[B_r][B_c];

    // 每线程寄存器私有累加器（静态编译期尺寸，可被编译器完全标量替换至寄存器）
    float l_i[B_r_over_bdy];
    float m_i[B_r_over_bdy];
    float O_i[B_r_over_bdy][d_over_bdx];

    for (int i = bix; i < bix + 1; i++) {
        // 1. 协作加载 Q_i 到 SMEM（沿 tid_x 访问连续列，实现 HBM 内存合并）
        for (int ii = tid_y; ii < B_r; ii += bdy)
            for (int dd = tid_x; dd < d; dd += bdx)
                Q_i[ii][dd] = Q[(ii + i * B_r) * d + dd];

        // 2. 初始化寄存器累加器
        for (int ii = 0; ii < B_r_over_bdy; ii++) {
            for (int dd = 0; dd < d_over_bdx; dd++) O_i[ii][dd] = 0.f;
            l_i[ii] = 0.f;
            m_i[ii] = 1e-30f; // 注：生产代码应初始化为 -INFINITY / -1e30f，避免全负分数时最大值错误
        }

        // 3. 内层流式遍历 K_j, V_j 块
        for (int j = 0; j < T_c; j++) {
            for (int jj = tid_y; jj < B_c; jj += bdy) {
                for (int dd = tid_x; dd < d; dd += bdx) {
                    K_j[jj][dd] = K[(jj + j * B_c) * d + dd];
                    V_j[jj][dd] = V[(jj + j * B_c) * d + dd];
                }
            }
            __syncthreads();

            // 计算分数块 S = scaling * (Q_i @ K_j^T)
            for (int ii = tid_x; ii < B_r; ii += bdx) {
                for (int jj = tid_y; jj < B_c; jj += bdy) {
                    float S_ij = 0.0f;
                    for (int dd = 0; dd < d; dd++)
                        S_ij += Q_i[ii][dd] * K_j[jj][dd];
                    S[ii][jj] = scaling * S_ij;
                }
            }
            __syncthreads();

            // Online Softmax 更新与 O_i += P_ij * V_j 累加
            for (int ii = 0; ii < B_r_over_bdy; ii++) {
                float m = m_i[ii], last_m = m;
                for (int jj = 0; jj < B_c; jj++)
                    if (m < S[ii * bdy + tid_y][jj]) m = S[ii * bdy + tid_y][jj];
                m_i[ii] = m;
                float l = expf(last_m - m) * l_i[ii];

                for (int dd = 0; dd < d_over_bdx; dd++)
                    O_i[ii][dd] *= expf(last_m - m);

                for (int jj = 0; jj < B_c; jj++) {
                    float P_ij = expf(S[ii * bdy + tid_y][jj] - m);
                    l += P_ij;
                    for (int dd = 0; dd < d_over_bdx; dd++)
                        O_i[ii][dd] += P_ij * V_j[jj][dd * bdx + tid_x];
                }
                l_i[ii] = l;
            }
        }

        // 4. 最终归一化并写回 HBM（O 与 logsumexp L）
        for (int ii = 0; ii < B_r_over_bdy; ii++) {
            for (int dd = 0; dd < d_over_bdx; dd++)
                out[(ii * bdy + tid_y + i * B_r) * d + dd * bdx + tid_x] = O_i[ii][dd] / l_i[ii];
            out_l[ii * bdy + tid_y + i * B_r] = m_i[ii] + logf(l_i[ii]);
        }
        __syncthreads();
    }
}
```

> **代码细节审视**：
> 1. 在 `j` 循环末尾进入下一轮加载新的 `K_j, V_j` 前，严格来说需要一个 `__syncthreads()` 防止快线程提前覆写慢线程仍在读取的 `V_j`（在当前配置 `B_r=8, bdy=8` 与小张量测试中恰好被隐藏，生产 kernel 必须补齐）；
> 2. 第 53 行上游代码写为 `m_i[ii] = 1e-30f;`（漏写了负号，而 `flash_attention_spilling_from_registers.cu` 正确写为 `-1e30f`），在随机正态输入中因为每行总存在正分数所以单测通过，但若某行注意力分数全为负数（如 Causal Mask 或大负偏置），必须初始化为 `-INFINITY`（`-1e30f`）。

### 12.4 寄存器溢出（Register Spilling）的 PTX 与 Nsight Compute 诊断

上游专门构造了对照实验 `flash_attention_spilling_from_registers.cu`（`B_r=16, B_c=16, block=(16,16)`），故意在每线程中声明完整数组：

```cuda
// !!! These will spill !!!
float l_i[B_r];       // 64 B
float m_i[B_r];       // 64 B
float O_i[B_r][d];    // 8192 B  --> 合计 8320 B / 线程
```

不仅数组尺寸远超单线程最多 255 个 32-bit 寄存器（1020 B）的硬件硬上限，且运行时索引（`ii = tid_y; ii += blockDim.y`）也阻止了编译器将其提升至寄存器。通过如下工具链可精确定位溢出：

```bash
# 1. 编译期直接查看寄存器占用与 Local Memory 溢出统计
nvcc -O3 --ptxas-options=-v flash_attention_spilling_from_registers.cu -c
# 关注输出中的：Used N registers, M bytes lmem, K bytes spill stores, P bytes spill loads

# 2. 导出 PTX 检查 .local 段分配
nvcc -ptx flash_attention.cu -o flash_attention.ptx
nvcc -ptx flash_attention_spilling_from_registers.cu -o flash_attention_spilling_from_registers.ptx

# 3. 使用 Nsight Compute 实测对比
nvcc -O3 -o test_attention main.cu flash_attention.cu flash_attention_spilling_from_registers.cu
ncu ./test_attention
```

在溢出版本的 PTX 中可以看到清晰的局部内存栈分配：

```ptx
.local .align 16 .b8 __local_depot0[8320];
```

`8320` 字节分毫不差地对应 `16*4 + 16*4 + 16*128*4`。Local Memory 在物理上位于 **HBM**（经由 L1/L2 Cache 缓存），每次原本 1 周期的寄存器读写都会退化为数十至数百周期的缓存/显存事务。上游 Nsight Compute 实测对比结果如下：

| 指标（Nsight Compute） | 溢出版本（`flash_attention_spilling_from_registers_k`） | 非溢出版本（`flash_attention_k`） | 性能差异 |
|---|---|---|---|
| **Duration（执行耗时）** | **13.02 ms** | **2.10 ms** | 溢出版本慢约 **6×** |
| **Compute (SM) Throughput** | **0.26%** | **1.20%** | 非溢出版本算力利用率高 **~5×** |
| **L2 Cache Throughput** | **1.71%** | **0.56%** | 溢出版本高频击穿 L1 访问 L2（Local Memory 流量激增） |

**工程控制寄存器压力的三大手段**：
1. **缩小每线程私有 Tile 并静态编译期索引**：如本讲将 `O_i[B_r][d]` 切分为 `O_i[B_r_over_bdy][d_over_bdx]` 并配合 `#pragma unroll` 使所有下标在编译期变为常量。
2. **使用 `__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)`**：向 `ptxas` 显式声明启动几何与目标常驻 Block 数，限制每线程寄存器上限（例如 $65536 / (\text{maxThreads} \times \text{minBlocks})$），在占用率（Occupancy）与溢出之间做出可控权衡。注意：若强行用过紧的 `__launch_bounds__` 或 `-maxrregcount` 压低寄存器配额而未减少活跃变量，反而会人为诱发 Register Spilling！
3. **检查 `ptxas --verbose` 与 `ncu` 的 `l1tex__t_sectors_pipe_lsu_mem_local_op_ld/st` 指标**：确保关键内层循环的 `spill stores` 与 `spill loads` 为 0 字节。

### 12.5 CUDA-Python（NVRTC）与 Lightning Thunder 生态集成

Lecture 12 后半部分展示了将自定义 CUDA 核函数无缝接入 Python 与 PyTorch 生态的两种现代方式：
1. **CUDA-Python + NVRTC 运行时编译**：无需离线的 `nvcc` 与 PyTorch C++ 扩展构建，直接调用 `nvrtc.nvrtcCreateProgram` / `nvrtcCompileProgram` 生成 PTX，再经由 `cuda.cuModuleLoadData`、`cuModuleGetFunction` 与 `cuLaunchKernel` 在当前 PyTorch CUDA Stream（`torch.cuda.current_stream().stream_id`）上零拷贝启动内核。
2. **Lightning Thunder 自定义 Executor**：通过 `thunder.extend.OperatorExecutor` 注册自定义算子（`my_attn`）及其 Meta 形状推导函数，再以 `attn_ex.register_implementation(thunder.torch.scaled_dot_product_attention, checker=..., execution_transform=...)` 拦截标准的 `F.scaled_dot_product_attention` 调用，使上层模型代码零修改即可路由至手写 FlashAttention 核函数。

---

## Lecture 13：Log-Sum-Exp（LSE）分块归约、Ring Attention、Striped Attention 与 Flash-Decoding

> **主讲人**：Andreas Köpf（2024 年 4 月 6 日，对应上游 `lecture_013/`：`howto_log_sum_exp.ipynb`、`ring_attention.pptx`、`FLOPS_scaling_attention_sequence_length.ods`）

### 13.1 超长上下文的显存墙与 FLOPs 缩放定律

即便采用 FlashAttention 将激活显存复杂度从 $O(N^2)$ 降至 $O(N)$，在百万级乃至亿级 Token 的长序列训练中，前向仍必须物化输入 $Q, K, V$、输出 $O$、LSE 向量以及反向梯度 $dO$。如 Ring Attention 论文指出：即使 `batch_size = 1`、隐藏维度仅 $h = 1024$，处理 **1 亿（100M）Token** 仍需要超过 **1000 GB** 显存，远超单卡 HBM 容量（NVIDIA H200 141 GB、AMD MI300X 192 GB、NVIDIA GB200 288 GB）。

另一方面，计算量随序列长度 $s$ 的增长并非像直觉那样立刻爆炸。单层 Transformer 的 FLOPs（含前向与反向估算系数，见 Ring Attention Appendix D 与上游 `FLOPS_scaling_attention_sequence_length.ods`）满足：

$$
\text{FLOPs}(s, h) = \underbrace{24 s h^2}_{\text{线性投影与 MLP（线性于 } s\text{）}} + \underbrace{4 s^2 h}_{\text{自注意力（平方于 } s\text{）}}
$$

注意力项超过投影/MLP 项的临界点位于 $4 s^2 h = 24 s h^2 \implies s = 6h$。以 Llama-65B 规模（$h = 8096$，临界点 $s \approx 48.6\text{K}$）为例，对比基线 $s_1 = 4096$ 的每 Token 计算量倍率：

| 序列长度 $s_2$ | 相对 $4\text{K}$ 倍率 | 线性项 $24 s_2 h^2$ | 注意力项 $4 s_2^2 h$ | 总 FLOPs 倍率 | **每 Token FLOPs 倍率** |
|---|---|---|---|---|---|
| 8,192 (8K) | $2\times$ | $1.29 \times 10^{13}$ | $2.17 \times 10^{12}$ | $2.16\times$ | **1.08×** |
| 16,384 (16K) | $4\times$ | $2.58 \times 10^{13}$ | $8.69 \times 10^{12}$ | $4.93\times$ | **1.23×** |
| 32,768 (32K) | $8\times$ | $5.15 \times 10^{13}$ | $3.48 \times 10^{13}$ | $12.35\times$ | **1.54×** |
| 65,536 (64K) | $16\times$ | $1.03 \times 10^{14}$ | $1.39 \times 10^{14}$ | $34.66\times$ | **2.17×** |
| 131,072 (128K) | $32\times$ | $2.06 \times 10^{14}$ | $5.56 \times 10^{14}$ | $109.14\times$ | **3.41×** |
| 1,048,576 (1M) | $256\times$ | $1.65 \times 10^{15}$ | $3.56 \times 10^{16}$ | $5332.45\times$ | **20.83×** |

可见模型越大（$h$ 越大，如 GPT-3 175B 的 $h=12288$、假设 1T 模型的 $h=36864$），$O(s^2)$ 项占据主导的序列长度阈值越靠后——**真正的当务之急是将序列并行分布到多张 GPU 上打破单卡显存墙**。

### 13.2 `howto_log_sum_exp.ipynb`：从朴素分块到数值稳定的 LSE 合并

多卡并行计算注意力的核心难点在于 Softmax 的分母依赖整行所有 Key 的指数和。上游 `howto_log_sum_exp.ipynb` 分四步推导了精确且数值稳定的分块合并机制：

#### 步骤 1：用 `sum_exp` 撤销局部归一化（但数值不稳定）

若将向量 $x$ 切分为两块 $x_1, x_2$，分别计算局部 Softmax $s_1, s_2$ 及局部指数和 $Z_1 = \sum e^{x_1}, Z_2 = \sum e^{x_2}$，则全局 Softmax 可通过乘回局部分母、除以全局分母精确还原：

```python
sum_exp_x1 = x1.exp().sum()
sum_exp_x2 = x2.exp().sum()
s1_corrected = s1 * sum_exp_x1 / (sum_exp_x1 + sum_exp_x2)
s2_corrected = s2 * sum_exp_x2 / (sum_exp_x1 + sum_exp_x2)
```

但直接计算 `x.exp()` 在输入幅度较大时（如 `x * 100`）会立刻上溢为 `inf` 并产生 `nan`。

#### 步骤 2：利用平移不变性构造稳定 Softmax 与 `lse`

由于 $\text{Softmax}(x + c) = \text{Softmax}(x)$，减去块内最大值 $m = \max(x)$ 即可保证所有指数参数 $\le 0$，彻底杜绝上溢。同时返回对数指数和 $\text{lse} = \log\sum_k e^{x_k} = m + \log\sum_k e^{x_k - m}$：

```python
def stable_softmax2(x):
    """返回数值稳定的 softmax 结果及 log-sum-exp (lse)"""
    m = x.max()
    a = (x - m).exp()
    b = a.sum()
    lse = m + torch.log(b)
    return a / b, lse
```

#### 步骤 3：在对数域完成分块权重合并（避免 `exp(lse)` 上溢）

若直接计算 $\frac{e^{\text{lse}_1}}{e^{\text{lse}_1} + e^{\text{lse}_2}}$ 仍可能因 `lse` 很大而上溢。利用代数恒等式 $\frac{a}{a+b} = \frac{1}{1 + b/a}$ 与 $\frac{e^a}{e^b} = e^{a-b}$，将除法转化为对数域减法：

```python
d1 = b1 / (1 + torch.exp(lse2 - lse1))
d2 = b2 / (1 + torch.exp(lse1 - lse2))
```

#### 步骤 4：Ring FlashAttention 的在线输出更新（`_update_out_and_lse`）

因为注意力值投影 $O = P V$ 对注意力权重 $P$ 是**线性操作**，FlashAttention 对单个 KV 块返回的局部输出 `block_out` 与局部 `block_lse` 可以用完全相同的 LSE 规则增量合并，无需保存任何中间矩阵。下面是 `zhuzilin/ring-flash-attention` 中的核心合并函数（摘自 `howto_log_sum_exp.ipynb`）：

```python
def _update_out_and_lse(
    out: torch.Tensor,
    lse: torch.Tensor,
    block_out: torch.Tensor,
    block_lse: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    block_out = block_out.to(torch.float32)
    block_lse = block_lse.transpose(-2, -1).unsqueeze(dim=-1)

    new_lse = lse + torch.log(1 + torch.exp(block_lse - lse))
    out = torch.exp(lse - new_lse) * out + torch.exp(block_lse - new_lse) * block_out

    lse = new_lse
    return out, lse
```

> **数值稳定性进阶注记**：当 `block_lse - lse` 很大（例如 $> 88$ in FP32）时，`torch.exp(block_lse - lse)` 仍可能上溢。生产级实现会采用 `new_lse = torch.logaddexp(lse, block_lse)`（内部等价于 $\max(a,b) + \log(1 + e^{-|a-b|})$）或利用 `out = out - F.sigmoid(block_lse - lse) * (out - block_out)`，保证差值项在任意极端尺度下都严格数值稳定。

### 13.3 Ring Attention：跨设备的环形序列并行

**Ring Attention**（Hao Liu et al., 2023）利用分块注意力计算顺序可任意交换的性质，在 $N$ 张 GPU 上实现近乎无限长度的序列并行：
1. **切分**：将输入序列沿序列维均分为 $N$ 段，GPU $r$ 仅常驻存储本地查询块 $Q_r$ 以及初始 $(K_r, V_r)$。
2. **环形传递与计算通信重叠**：$N$ 张卡组成逻辑环（Ring）。在每一轮中，GPU $r$ 调用本地 FlashAttention 计算 $(Q_r, K_{\text{cur}}, V_{\text{cur}})$ 并通过 `_update_out_and_lse` 累积全局 `(out, lse)`；**与此同时**，通过异步点对点通信（P2P `isend`/`irecv`）将当前 $(K_{\text{cur}}, V_{\text{cur}})$ 发给下一跳 GPU $(r+1)\bmod N$，并接收来自上一跳的下一块 $(K_{\text{next}}, V_{\text{next}})$。
3. **零通信开销条件**：完成 $N$ 轮后每张卡都看过了全序列 KV。由于单块计算量为 $O(c^2 d)$（其中 $c = s/N$ 为每卡块长），而单块通信量为 $O(c d)$，只要计算耗时 $\ge$ 通信耗时（即 $c \ge \text{FLOPS}/\text{BW}_{\text{interconnect}}$），通信延迟就被计算完全隐藏！

### 13.4 因果掩码负载失衡与 Striped Attention

自回归语言模型普遍使用**因果掩码（Causal Mask）**：仅当 $q \ge k$ 时计算注意力分数，否则置 $-\infty$（FlashAttention 会跳过完全被掩码的 KV 块）。但在标准 Ring Attention 中，按连续段落切分序列会导致严重的**跨设备负载不均**：
- 在 4 卡场景下，GPU 0 持有的早期 Query 只需要计算第 1 轮对角线上的半个块，后续 3 轮的 Key 索引全部大于它的 Query 索引，导致 GPU 0 长期空转；而 GPU 3 必须在全部 4 轮都进行满负荷计算，整个环的步调被最慢的 GPU 拖死。

**Striped Attention**（Brandon et al., 2023）通过**条纹重排（Strided/Striped Reordering）**优雅解决此问题：
- 不再给 GPU $r$ 分配连续片段 $[r\cdot c, (r+1)\cdot c)$，而是以步长 $N$ 交错分配 Token 索引 $\{r, r+N, r+2N, \dots\}$；
- 重排后，每张卡在每一轮面对的都是几乎完全对称的因果下三角矩阵，所有 GPU 计算量高度均衡；
- 实现极其简洁：仅需在 `host_id < round` 的轮次中丢弃该块的第一个 Query 和最后一个 Key，即可直接复用标准的因果 FlashAttention 核函数！

### 13.5 Flash-Decoding：面向长上下文自回归解码的 Split-KV

在自回归推理（Decoding）阶段，每次只生成 1 个新 Token（$N_q = 1$），而上下文 KV Cache 长度 $N_{kv}$ 可达 32K–128K。传统 FlashAttention 仅沿 `(batch_size, num_heads, Q_blocks)` 并行；当 `batch_size` 较小且 `Q_blocks = 1` 时，启动的 Thread Block 数量远小于 GPU 的 SM 总数（如 H100 有 132 个 SM），硬件严重欠饱和。

**Flash-Decoding**（Dao et al., 2023）引入了第四个并行维度——**Split-KV**：
1. 将长 KV 序列切分为 $S$ 个分片，分配给 $S$ 个独立的 Thread Block 并行执行 FlashAttention，各自输出局部结果 $(O_k, \text{LSE}_k)$；
2. 启动一个极轻量的归约核函数（Reduction Kernel），使用与 Ring Attention **完全相同的 LSE 合并公式**将 $S$ 份局部输出精确归约为最终输出 $O$。

---

## Lecture 36：CUTLASS 与 FlashAttention-3（Hopper H100 软硬件协同设计）

> **主讲人**：Jay Shah（Colfax Research，对应上游 `lecture_036/flash_attn_3_gpu_mode_talk.pdf`）

### 36.1 为什么 FlashAttention-2 在 H100 上只达到 35–40% 利用率？

FlashAttention-2 针对 Ampere（A100）微架构设计，依赖同步的 `mma.sync` 矩阵乘指令与基于线程的 `cp.async` 搬运。在 NVIDIA Hopper（H100 SXM5）上直接运行 FA2，算力利用率仅停留在 **35–40%**，主要受限于三大硬件代差：
1. **指令代差**：在 H100 上，旧的 `mma.sync` 最高只能达到 Tensor Core 峰值吞吐的 **2/3**，必须使用 Hopper 原生的异步 **WGMMA**（`wgmma.mma_async`，由一个 **Warpgroup** = 4 个连续 Warp = 128 线程协同执行）。
2. **数据搬运与寄存器开销**：缺乏 **TMA（Tensor Memory Accelerator）** 异步张量块拷贝，线程不得不消耗大量寄存器和标量周期用于地址计算与边界检查。
3. **同步串行执行**：GEMM（Tensor Core）与 Softmax 指数计算（SFU 特殊函数单元 `MUFU.EX2`）串行排队，且数据搬运与计算重叠不足。

FlashAttention-3（Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao）围绕 **异步性（Asynchrony）** 与 **低精度（FP8）** 重构了整套算法，在 H100 上实现了 **1.6–3× 加速**（BF16 高达 **850 TFLOPS**，FP8 高达 **1.3 PFLOPS**）。

### 36.2 量化瓶颈：为什么必须重叠 GEMM 与 Softmax？

Slide 13 给出了极具启发性的 H100 单块周期核算（设定头维度 $d = 128$，分块大小 $B_r \times B_c = 128 \times 192$）：

- **FP16 WGMMA 耗时**（每次迭代包含 `gemm0`: $Q K^T$ 与 `gemm1`: $P V$ 两次矩阵乘）：
  $$
  \text{FLOPs} = 2 \times (2 \times 128 \times 192 \times 128) = 12.6\text{ MFLOPs}
  $$
  H100 单 SM 的 FP16 Tensor Core 吞吐为 $4096\text{ FLOPs/cycle}$，故耗时为：
  $$
  T_{\text{WGMMA, FP16}} = \frac{12.6 \times 10^6}{4096} = 3072\text{ cycles}
  $$
- **Softmax `MUFU.EX2` 耗时**（计算 $128 \times 192$ 个指数）：
  $$
  \text{Ops} = 128 \times 192 = 24.6\text{k ops}
  $$
  H100 单 SM 的 SFU（`MUFU.EX2`）吞吐仅为 $16\text{ ops/cycle}$，故耗时为：
  $$
  T_{\text{EX2}} = \frac{24576}{16} = 1536\text{ cycles}
  $$

**惊人结论**：
- 在 **FP16** 下，仅 `MUFU.EX2` 一项就占去了 WGMMA **50%** 的周期！
- 在 **FP8** 下，WGMMA 吞吐翻倍（$8192\text{ FLOPs/cycle}$），耗时缩短至 **1536 cycles**——与 `MUFU.EX2` 完全持平！如果不将 `MUFU.EX2` 与 WGMMA 并行重叠，Tensor Core 有一半时间都在等待 SFU！

### 36.3 Hopper 三级异步重叠架构

FlashAttention-3 借助异步 WGMMA、异步 TMA 与硬件事务屏障（Transaction Barrier / `mbarrier`），构造了三层递进的重叠调度：

1. **Warp Specialization（Warp 特化）+ 寄存器动态重分配**：
   - 将 CTA 内的 Warpgroup 划分为 **Producer Warpgroup**（仅负责发起 TMA 从 GMEM→SMEM 异步加载 $K_j, V_j$，以及 FP8 模式下的片上 $V$ 转置）和 **Consumer Warpgroups**（通常为 2 个 Warpgroup，专职执行 WGMMA 与 Softmax）。
   - 利用 Hopper 硬件指令（`setmaxnreg.dec` / `setmaxnreg.inc`）实现**跨 Warpgroup 寄存器重分配**：Producer 仅需极少寄存器（如 40 个/线程），将释放出的寄存器池划拨给 Consumer（最高可达 232 个/线程），既避免溢出又保持高吞吐。
2. **Inter-Warpgroup Ping-Pong 调度（跨 Warpgroup 乒乓重叠）**：
   - 仅靠硬件 Warp 调度器自然交错虽有一定效果（约 **580 TFLOPS**），但容易发生两个 Consumer Warpgroup 同时抢占 Tensor Core 或同时挤占 SFU 的资源碰撞。
   - FA3 使用显式命名屏障（`bar.sync`）强制错峰：当 Consumer WG0 正在执行 Softmax（占用 SFU）时，Consumer WG1 正在执行 WGMMA（占用 Tensor Core）；下一阶段两者角色互换。仅此一项即将性能从 **580 TFLOPS 推升至 640 TFLOPS**。
3. **Intra-Warpgroup 2-Stage GEMM–Softmax 流水线（Warpgroup 内流水重叠）**：
   - 在单个 Warpgroup 内部进一步打破串行依赖：将第 $j$ 轮的 Softmax 与第 $j+1$ 轮的异步 `gemm0`（$QK^T$）或第 $j$ 轮的 `gemm1`（$PV$）交错发射，构造两级流水线。
   - 性能从 **640 TFLOPS 进一步提升至 670 TFLOPS**（代价是同时保活两份中间态，寄存器压力上升）。

### 36.4 FP8 低精度：布局一致性、片上转置与非相干处理

在 H100 上启用 FP8 可使 Tensor Core 算力翻倍（实测可达 **1.3 PFLOPS**），但必须攻克两项硬件与数值难题：

1. **FP8 WGMMA 的 $k$-major 布局约束与 Producer 片上转置**：
   - FP8 WGMMA 要求共享内存操作数沿归约维度（inner dimension，$k$-major）内存连续。
   - 标准注意力张量采用 `BSHD` 排布，沿头维度 $d$ 连续：这对 `gemm0`（$Q K^T$，归约维为 $d$）天然满足，但对 `gemm1`（$P V$，归约维为序列维 $N$）不满足——而且 **TMA 硬件无法在拷贝时改变连续维度（无法转置）**。
   - **FA3 解法**：在 Producer Warpgroup 内完成 $V$ 的**片上就地转置（In-kernel Transpose）**，结合 `LDSM`/`STSM`（矩阵加载/存储指令）、自定义 Swizzle 布局与字节置换指令（`PRMT`），将 $V$ 转为 $k$-major 再送入 Consumer。
2. **FP32 累加器到 FP8 Operand A 的寄存器重排**：
   - `gemm0` 产出的分数累加器采用 FP32 寄存器布局，与 `gemm1` 所需的 FP8 Operand A 寄存器布局不一致。
   - **FA3 巧思**：在 Producer 转置 $V$ 时顺带写出经过特定**行置换（Row Permutation）**的 $V$，使得 Consumer 端将分数累加器转换为 FP8 Operand A 时彻底省去昂贵的跨线程 Warp Shuffle 指令，仅需线程内局部字节置换（Byte Permute）！
3. **FP8 量化误差抑制：分块量化 + 非相干处理（Incoherent Processing）**：
   - FP8 E4M3 仅有 3 bit 尾数且最大正规数为 448，注意力中常见的通道离群值（Outliers）会导致严重量化精度损失。
   - FA3 结合了**分块量化（Block Quantization，按 Tile 独立缩放）**与**非相干处理（Hadamard 变换）**：在量化前对 $Q$ 与 $K$ 右乘同一正交随机 Walsh-Hadamard 矩阵 $M$（满足 $M M^T = I$）：
     $$
     Q' = Q M, \qquad K' = K M \implies Q' (K')^T = Q M M^T K^T = Q K^T
     $$
     该正交变换完全不改变精确点积结果，却将局部离群值能量均匀扩散至所有维度，大幅降低 FP8 量化均方根误差（RMSE 降低约 2.6×）。

### 36.5 持久化核函数、推理优化与 CUTLASS 3.x 代码架构

- **Persistent Kernels（持久化核函数）**：将物理 CTA 数量与逻辑工作块解耦。例如对于 `Seqlen = 4096, Heads = 8, Batch = 4, BlockM = 128`，共有 $32 \times 8 \times 4 = 1024$ 个逻辑 Tile；传统做法启动 1024 个 CTA（1 对 1 映射），而持久化核函数在 H100 SXM5 上**固定启动 132 个 CTA（等于 SM 数量）**，每个 CTA 循环领取逻辑 Tile。这带来两大收益：
  1. 允许将当前 Tile 的 **Epilogue（写回阶段）** 与下一个 Tile 的 **Prologue TMA Loads（预取阶段）** 重叠；
  2. 结合动态 Tile 调度器，在 Causal Mask 场景下大幅改善跨 SM 负载均衡。
- **推理 Decoding 专项优化**：复用 FA2 的 **Split-KV（Flash-Decoding）** 打满 SM；并针对 GQA/MQA 引入 **GQA Packing**——将共享同一组 KV Head 的多个 Query Head 打包进同一个 Query Tile，提高计算强度并填满 WGMMA 的最小矩阵高度。
- **基于 CUTLASS 3.x 的三类模块化抽象**（Slide 27）：
  1. `CollectiveMainloop`：封装 Producer TMA 加载、事务屏障与 Consumer WGMMA/Softmax 主循环；
  2. `CollectiveEpilogue`：封装最终归一化与输出/LSE 写回；
  3. `TileScheduler`：管理持久化核函数的逻辑工作块循环与动态分配；
  每个类通过统一的 `to_underlying_arguments` 接口生成设备端内核参数。

---

## Lecture 72：StreamingLLM 与 Attention Sinks 机制

> **主讲人**：Guangxuan Xiao（MIT / Song Han Lab，合作者：Yuandong Tian、Beidi Chen、Song Han、Mike Lewis；对应上游 `lecture_072/StreamingLLM.pdf`）

### 72.1 流式部署的显存爆炸与外推失效

在多轮对话、长日志监控、持续交互等流式场景中，自回归大语言模型（LLM）部署面临两大核心障碍：
1. **KV Cache 显存迅速超过模型权重**：以 **Llama-2-7B**（32 层、32 个 KV Head、头维度 128、FP16 = 2 字节，K 与 V 各一份）为例，Slide 10 给出精确显存公式：
   $$
   \text{KV Cache Size} = \text{BS} \times 32 \times 32 \times 128 \times N \times 2 \times 2\text{ B} = 0.5\text{ MB} \times \text{BS} \times N
   $$
   当 `BS = 4`、序列长度 $N = 32\text{K}$ 时，KV Cache 高达 $4 \times 32 \times 32 \times 128 \times 32768 \times 2 \times 2 = \mathbf{64\text{ GB}}$，远超 7B 模型本身约 14 GB 的 FP16 权重！
2. **有限训练窗口导致的长度外推崩溃**：Dense Attention 超出预训练上下文窗口后困惑度（PPL）直接崩盘（Slide 12 实测 PPL = **5641**，且复杂度 $O(T^2)$）。

面对 KV Cache 增长，最直观的工程方案是**滑动窗口注意力（Window Attention / Rolling KV Cache）**——仅缓存最近 $L$ 个 Token，复杂度 $O(TL)$。但实验发现：一旦文本长度超过缓存容量 $L$、**最开始的几个初始 Token 被逐出（Evicted）缓存**，模型困惑度立刻飙升至 **5158**（完全输出乱码）。另一种方案是**带重计算的滑动窗口（Sliding Window w/ Re-computation）**，每生成一个新 Token 都把窗口内 $L$ 个 Token 重新前向计算一遍 KV Cache，虽然能维持 PPL = **5.43**，但时间复杂度高达 $O(TL^2)$，完全无法用于实时解码。

### 72.2 Attention Sink 现象及其根源

可视化各层注意力矩阵揭示了惊人现象：无论初始 Token 在语义上是否重要，它们几乎在所有层和所有注意力头上都吸收了极高比例的注意力权重——作者将其命名为 **Attention Sink（注意力汇聚点）**。

**为何会产生 Attention Sink？**
1. **Softmax 归一化约束（Sum-to-1）**：对任意查询 $q_t$，所有可见历史位置的注意力权重必须满足 $\sum_{j \le t} \alpha_{t,j} = 1$。当某个注意力头在当前步骤不需要关注任何特定语义词元时，多余的注意力概率质量无处安放，必须倾倒到某个“默认垃圾桶”位置。
2. **自回归因果掩码的全局可见性**：在预训练的因果掩码结构下，序列最开头的初始 Token 是**唯一对后续所有 Token 都可见**的位置。梯度下降自然而然地将初始 Token 的表征塑造成全局共享的 Attention Sink。

**因果验证（位置 vs 语义）**：将序列开头替换为 4 个毫无语义的换行符 `"\n\n\n\n"` 作为初始 Token，困惑度同样完全恢复！这证明 Attention Sink 的核心成因是**绝对位置（Position）而非语义内容（Semantics）**。类似的 Sink 现象也普遍存在于编码器架构中：ViT 的 Attention Sink 出现在低语义的背景像素块中（*Vision Transformers Need Registers*），而 BERT 的 Attention Sink 则是句尾的 `[SEP]` 标记。

### 72.3 StreamingLLM：固定 Sink + 滚动窗口 + 缓存内位置重编码

**StreamingLLM**（ICLR 2024）在不做任何微调的前提下，仅通过改造 KV Cache 管理机制即可让有限窗口预训练模型稳定处理无限流式文本：

1. **混合 KV Cache 布局**：将缓存划分为两部分——头部永久保留 $s$ 个 **Attention Sink Token**（消融实验表明，对 Llama-2、MPT、Falcon、Pythia 等主流模型，**$s = 4$ 个 Sink Token** 即足以完全恢复困惑度），尾部连接容量为 $L - s$ 的**滚动窗口（Rolling KV Cache）**，淘汰中间过期的 Token。
2. **位置编码重分配（Positional Encoding Assignment）**：这是实现中极易踩坑的关键一步！**必须使用 Token 在 KV Cache 内的逻辑位置 $[0, 1, 2, \dots, L-1]$，而非它们在原始超长文本中的绝对位置！**
   - 例如当生成 Token 9 且 Token 4、5 已被淘汰时，缓存中保留的原始 Token 为 `[0, 1, 2, 3 | 6, 7, 8, 9]`，在计算 RoPE 旋转位置编码时，赋予它们的相对/缓存位置必须是连续的 `[0, 1, 2, 3, 4, 5, 6, 7]`。因此工程上应缓存 **RoPE 旋转之前的 Key**，在读取或滚动更新时按缓存内连续索引动态施加 RoPE，避免模型见到超出预训练范围的超大相对距离。

| 方法 | 计算复杂度 | 显存占用 | 困惑度（PPL，Slide 12/15） | 特性总结 |
|---|---|---|---|---|
| Dense Attention | $O(T^2)$ | $O(T)$ | **5641**（超窗口崩溃） | 效率差且无法外推 |
| Window Attention（无 Sink） | $O(TL)$ | $O(L)$ | **5158**（淘汰初始 Token 即崩） | 缺少 Attention Sink 导致 Softmax 分布畸变 |
| Sliding Window w/ Re-computation | $O(TL^2)$ | $O(L)$ | **5.43** | 每步重算整个窗口 KV，延迟极高 |
| **StreamingLLM（4 Sinks + 滚动窗口）** | **$O(TL)$** | **$O(L)$** | **5.40** | 稳定扩展至 **400 万 Token**，相比重算基线加速 **22.2×** |

### 72.4 预训练专用 Sink Token 与 GPT-OSS 演进

- **单 Sink 预训练**：在预训练阶段为每条样本开头人为引入 **1 个额外的可学习专用 Sink Token**，模型在流式推理时就只需保留 **1 个 Sink**（而非原版模型的 4 个），且性能保持一致。
- **OpenAI GPT-OSS 的工业落地**（Slide 2）：GPT-OSS 进一步在**每个注意力头（per attention head）**引入了一个可学习的 Attention Sink 参数，让任意注意力头在需要时可以优雅地“不关注任何输入 Token”。这不仅免去了占用有效序列位置的麻烦，还带来了两大训练与推理红利：**稳定模型收敛**，以及抑制极端激活值使模型**更容易量化**。
- **边界与局限（Slide 23）**：作者明确指出 **“Non-stop chatting $\neq$ Infinite context”**——StreamingLLM 保证了无限时长交互的数值稳定与常数显存开销，但被淘汰出滚动窗口的历史 Token 已无法被直接关注；真正的无限长程记忆检索仍需结合外部记忆库、KV 压缩或分层检索机制。
