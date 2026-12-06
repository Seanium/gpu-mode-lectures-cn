在 Transformer 推理与训练栈中，标准缩放点积注意力（Scaled Dot-Product Attention）是最典型的**显存带宽受限（Memory-Bound）**算子：尽管矩阵乘法 $\mathbf{Q}\mathbf{K}^T$ 和 $\mathbf{P}\mathbf{V}$ 的计算量随序列长度 $N$ 呈 $O(N^2 d)$ 增长，但传统分步实现必须将 $N \times N$ 的中间矩阵 $\mathbf{S}$ 与 $\mathbf{P}$ 反复物化（materialize）到片外 HBM，造成 $\Theta(N^2)$ 级别的 HBM 访存流量与显存峰值占用。本精学指南从 **Safe Online Softmax 严格归纳推导**、**HBM I/O 复杂度定理与量化核算**、**`flash_attention.cu` 与寄存器溢出版本的逐行硬件尸检**，以及 **FlashAttention-1 与 FlashAttention-2 循环序及 Warp 分工演进**四个维度，彻底打通手写 FlashAttention 核函数的底层系统逻辑。

---

## 1. 系统定位与瓶颈诊断：标准注意力的 Roofline 陷阱

标准单头注意力执行三步操作：

$$\mathbf{S} = \frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d}} \in \mathbb{R}^{N \times N}, \qquad \mathbf{P} = \operatorname{softmax}_{\text{row}}(\mathbf{S}) \in \mathbb{R}^{N \times N}, \qquad \mathbf{O} = \mathbf{P}\mathbf{V} \in \mathbb{R}^{N \times d}$$

在未融合（unfused）的算子链中，每一步都在片外 HBM 与片上 SM 之间产生完整往返：
1. GEMM 核函数从 HBM 读取 $\mathbf{Q}, \mathbf{K}$，计算 $\mathbf{S}$ 并**写回 HBM**（$N^2$ 元素）；
2. Softmax 核函数从 HBM **读取 $\mathbf{S}$**（计算行最大值、指数与行和，若未融合甚至需 2～3 遍读写），将 $\mathbf{P}$ **写回 HBM**（$N^2$ 元素）；
3. 第二次 GEMM 核函数从 HBM **读取 $\mathbf{P}$ 与 $\mathbf{V}$**，计算 $\mathbf{O}$ 并写回 HBM。

从硬件 Roofline 视角看，现代 GPU（如 NVIDIA A100 / H100）的片上 SRAM（Shared Memory / L1）带宽高达 **19～33 TB/s**，而片外 HBM 带宽仅为 **0.6～3.35 TB/s**（相差 $10\times$～$30\times$）；同时 FP16/BF16 Tensor Core 的计算吞吐高达 **312～989 TFLOP/s**，要求算子具备 $>150\text{--}300\text{ FLOPs/Byte}$ 的算术强度（Arithmetic Intensity）才能进入 Compute-Bound 区域。标准 Softmax 阶段的算术强度不足 $1\text{ FLOP/Byte}$，导致 SM 计算单元绝大部分周期都在等待 HBM 数据返回。

FlashAttention 的核心突破在于**IO-Aware Tiling（访存感知分块）+ 算子融合（Kernel Fusion）**：将 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 切分为适合片上 SRAM 的小块，在**单次核函数发射**中于片上完成 $\mathbf{Q}_i\mathbf{K}_j^T \to \text{Online Softmax} \to \tilde{\mathbf{P}}_i\mathbf{V}_j$ 流水线，彻底消灭 $\mathbf{S}, \mathbf{P} \in \mathbb{R}^{N \times N}$ 向 HBM 的物化读写。

![FlashAttention-2 前向算法（Algorithm 1）：外层循环遍历 Query 块、内层循环流式加载 KV 块的片上融合计算](/assets/images/l012_flash_attention_fwd.png)

<div class="callout" markdown="1">
**论文图示勘误提示（Algorithm 1 第 10 行）**

仔细查看上图 `flash_attention_fwd.png`（截取自 FlashAttention-2 论文原稿）第 10 行，其印刷体写作 $\mathbf{O}_i^{(j)} = \operatorname{diag}(e^{m_i^{(j-1)} - m_i^{(j)}})^{-1}\mathbf{O}_i^{(j-1)} + \tilde{\mathbf{P}}_i^{(j)}\mathbf{V}_j$。此处的上标 `^{-1}` 是原论文 LaTeX 的经典笔误：因为单调不减性保证了 $m_i^{(j)} \ge m_i^{(j-1)}$，旧累积量必须乘以衰减因子 $e^{m_i^{(j-1)} - m_i^{(j)}} \le 1$（等价于 $\operatorname{diag}(e^{m_i^{(j)} - m_i^{(j-1)}})^{-1}$），而非其倒数！在本讲所有的 PyTorch、Numba 与 CUDA 代码中（如 `O_i[ii][dd] *= expf(last_m - m)`），均实现了数学上正确的衰减乘法。
</div>

---

## 2. 严密数学推导：Safe Online Softmax 与 HBM I/O 复杂度证明

### 2.1 Safe Online Softmax 的三元组递推推导

Softmax 的分母 $\sum_{k=1}^N e^{s_k}$ 存在跨全序列 $N$ 的全局归约依赖，似乎阻碍了按列块 $j = 1, \dots, T_c$ 的分块计算。**Safe Online Softmax** 通过维护一个三元组状态 $(m_i^{(j)}, \ell_i^{(j)}, \tilde{\mathbf{O}}_i^{(j)})$，在单遍流式扫描 $K_j, V_j$ 时动态修正先前的缩放基准。

考察 Query 块 $\mathbf{Q}_i$ 中的任意一行得分向量，将其沿 Key 维度按块划分为 $\mathbf{s} = [\mathbf{s}^{(1)}, \mathbf{s}^{(2)}, \dots, \mathbf{s}^{(T_c)}]$，其中每块 $\mathbf{s}^{(j)} \in \mathbb{R}^{1 \times B_c}$，对应的 Value 块为 $\mathbf{V}_j \in \mathbb{R}^{B_c \times d}$。

**归纳定义**：在处理完前 $j$ 个 KV 块（即拼接前缀 $\mathbf{s}^{(1:j)} = [\mathbf{s}^{(1)}, \dots, \mathbf{s}^{(j)}]$）后，我们希望片上寄存器精确保存以下三个量：
1. **前缀最大值**：$m^{(j)} = \max\big(\mathbf{s}^{(1:j)}\big)$；
2. **以 $m^{(j)}$ 为基准的归一化分母**：$\ell^{(j)} = \sum_{r=1}^{j} \sum_{t=1}^{B_c} \exp\!\big(s^{(r)}_t - m^{(j)}\big)$；
3. **以 $m^{(j)}$ 为基准的未归一化输出分子**：$\tilde{\mathbf{o}}^{(j)} = \sum_{r=1}^{j} \exp\!\big(\mathbf{s}^{(r)} - m^{(j)}\big)\,\mathbf{V}_r \in \mathbb{R}^{1 \times d}$。

**初始条件（$j = 0$）**：$m^{(0)} = -\infty$，$\ell^{(0)} = 0$，$\tilde{\mathbf{o}}^{(0)} = \mathbf{0}_{1 \times d}$。

**归纳递推（从 $j-1$ 到 $j$）**：当新块 $\mathbf{s}^{(j)} = \mathbf{q}_i \mathbf{K}_j^T / \sqrt{d}$ 计算完成后：
1. 更新行最大值：
   $$m^{(j)} = \max\!\big(m^{(j-1)},\; \max_{1 \le t \le B_c} s^{(j)}_t\big)$$
2. 计算当前块的局部未归一化概率：
   $$\tilde{\mathbf{p}}^{(j)} = \exp\!\big(\mathbf{s}^{(j)} - m^{(j)}\big) \in \mathbb{R}^{1 \times B_c}$$
3. 利用指数律 $\exp(s - m^{(j)}) = \exp(m^{(j-1)} - m^{(j)}) \cdot \exp(s - m^{(j-1)})$，将前 $j-1$ 块的旧分母重缩放至新基准 $m^{(j)}$ 并加上当前块贡献：
   $$\begin{aligned}
   \ell^{(j)} &= \sum_{r=1}^{j-1} \sum_{t=1}^{B_c} \exp\!\big(s^{(r)}_t - m^{(j)}\big) + \sum_{t=1}^{B_c} \exp\!\big(s^{(j)}_t - m^{(j)}\big) \\
   &= e^{m^{(j-1)} - m^{(j)}} \underbrace{\sum_{r=1}^{j-1} \sum_{t=1}^{B_c} \exp\!\big(s^{(r)}_t - m^{(j-1)}\big)}_{\ell^{(j-1)}} + \operatorname{rowsum}\!\big(\tilde{\mathbf{p}}^{(j)}\big) \\
   &= e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} + \operatorname{rowsum}\!\big(\tilde{\mathbf{p}}^{(j)}\big)
   \end{aligned}$$
4. 对未归一化输出分子 $\tilde{\mathbf{o}}^{(j)}$ 应用完全相同的重缩放因子：
   $$\begin{aligned}
   \tilde{\mathbf{o}}^{(j)} &= \sum_{r=1}^{j-1} \exp\!\big(\mathbf{s}^{(r)} - m^{(j)}\big)\mathbf{V}_r + \tilde{\mathbf{p}}^{(j)}\mathbf{V}_j \\
   &= e^{m^{(j-1)} - m^{(j)}} \tilde{\mathbf{o}}^{(j-1)} + \tilde{\mathbf{p}}^{(j)}\mathbf{V}_j
   \end{aligned}$$
5. **尾声归一化（$j = T_c$ 结束时）**：由于所有前缀都已统一至全局最大值 $m^{(T_c)} = \max(\mathbf{s})$，只需执行**一次**标量除法即可还原精确注意力输出，并同步计算反向传播重计算所需的 $O(N)$ 标量统计量 $L_i$：
   $$\mathbf{o}_i = \frac{\tilde{\mathbf{o}}^{(T_c)}}{\ell^{(T_c)}} = \frac{\sum_{r=1}^{T_c} \exp(\mathbf{s}^{(r)} - m^{(T_c)})\mathbf{V}_r}{\sum_{r=1}^{T_c} \sum_t \exp(s^{(r)}_t - m^{(T_c)})} = \operatorname{softmax}(\mathbf{s})\,\mathbf{V}$$
   $$L_i = m^{(T_c)} + \log\!\big(\ell^{(T_c)}\big) = m^{(T_c)} + \log\!\left(\sum_{k=1}^{N} e^{s_k - m^{(T_c)}}\right) = \log\!\sum_{k=1}^{N} e^{s_k}$$

因为 $m^{(j-1)} - m^{(j)} \le 0$，缩放因子 $e^{m^{(j-1)} - m^{(j)}} \in (0, 1]$ 绝对不会发生浮点上溢（Overflow），同时 $\mathbf{s}^{(j)} - m^{(j)} \le 0$ 保证了 $\exp(\cdot) \in (0, 1]$ 的数值稳定性。前向仅需将大小为 $N$ 的向量 $L$ 写入 HBM，反向传播时只需利用 $L_i$ 与重算的 $\mathbf{S}_i^{(j)}$ 即可按 $\mathbf{P}_i^{(j)} = \exp(\mathbf{S}_i^{(j)} - L_i)$ 精确重建注意力权重，从而将训练激活显存从 $O(N^2)$ 压缩至 $O(N)$。

### 2.2 HBM I/O 复杂度定理与具体数值核算

**定理（FlashAttention HBM I/O 复杂度）**：设 GPU 片上 SRAM 容量为 $M$ 字节，元素字节宽度为 $b$（FP16 为 $2\text{ B}$，FP32 为 $4\text{ B}$）。标准注意力需要 $\Theta(Nd + N^2)$ 次 HBM 访问，而 FlashAttention 仅需 $\Theta\!\left(\frac{N^2 d^2}{M}\right)$ 次 HBM 访问。

**严格推导**：
1. **片上分块约束**：片上 SRAM 需要同时容纳常数 $c$ 个特征块（FlashAttention-1 将 $\mathbf{Q}_i, \mathbf{K}_j, \mathbf{V}_j, \mathbf{O}_i$ 均置于 SRAM，$c=4$；FlashAttention-2 将 $\mathbf{O}_i$ 保留在寄存器中，SRAM 仅存放 $\mathbf{Q}_i, \mathbf{K}_j, \mathbf{V}_j$，甚至流水线复用使 $c \approx 2\text{--}3$），每个块占 $B \cdot d \cdot b$ 字节。取 $B_r = B_c = \Theta\!\left(\frac{M}{c \cdot d \cdot b}\right)$，保证总片上空间 $\le M$。
2. **精确 HBM 流量统计（FlashAttention-2 外层 $Q$ / 内层 $KV$ 序）**：
   - 外层循环共 $T_r = \lceil N / B_r \rceil$ 个 $\mathbf{Q}_i$ 块：$\mathbf{Q}$ 整体只从 HBM 读取 **1 次**（$N d b$ 字节），$\mathbf{O}$ 只写回 HBM **1 次**（$N d b$ 字节），$L$ 写回 **1 次**（$N b$ 字节）；
   - 每个 $\mathbf{Q}_i$ 块的内层循环流式读取全部 $\mathbf{K}, \mathbf{V}$（各 $N d b$ 字节），共执行 $T_r$ 遍，故 KV 总读取流量为：
     $$\text{HBM}_{\text{KV}} = T_r \cdot 2 N d b = \left\lceil \frac{N}{B_r} \right\rceil \cdot 2 N d b = \Theta\!\left(\frac{N}{M / (d b)} \cdot N d b\right) = \Theta\!\left(\frac{N^2 d^2 b^2}{M}\right)$$
   - 总 HBM 访存字节数：
     $$\text{HBM}_{\text{Flash}} = 2 N d b + N b + 2 T_r N d b = \Theta\!\left(\frac{N^2 d^2}{M}\right)$$
3. **带入真实参数量化对比（$N = 4096,\; d = 128,\; M = 100\text{ KiB} = 102{,}400\text{ B}$）**：

| 指标（单头，$N=4096, d=128$） | 标准注意力（FP16 最优融合 Softmax） | 标准注意力（FP32 Softmax / 常见未融合） | FlashAttention-1 估算（$c=4, B_r=100$） | FlashAttention-2 估算（$O_i$ 驻留寄存器，$B_r=128$） |
|---|---|---|---|---|
| 单个 $Q/K/V/O$ 矩阵体积（FP16） | $1.0\text{ MiB}$ | $1.0\text{ MiB}$（$S,P$ 为 FP32 各 $64\text{ MiB}$） | $1.0\text{ MiB}$ | $1.0\text{ MiB}$ |
| 中间矩阵 $S, P$ 体积 | 各 $32.0\text{ MiB}$ | 各 $64.0\text{ MiB}$ | **$0\text{ B}$（不落 HBM）** | **$0\text{ B}$（不落 HBM）** |
| 外层分块数 $T_r = \lceil N / B_r \rceil$ | — | — | $41$ | $32$ |
| **总 HBM 读写流量** | $4 \times 32 + 4 = \mathbf{132\text{ MiB}}$ | $\ge 4 \times 64 + 4 = \mathbf{260\text{ MiB}}$ | $2 + 41 \times 2 \approx \mathbf{84\text{ MiB}}$ | $2 + 32 \times 2 = \mathbf{66\text{ MiB}}$ |
| **相对标准注意力流量缩减** | $1.0\times$ 基准 | $2.0\times$ 更差 | **$1.6\times$～$3.1\times$ 减少** | **$2.0\times$～$4.0\times$ 减少** |
| **反向所需激活显存占用** | $32\text{ MiB}$（保存 $P$） | $64\text{ MiB}$（保存 FP32 $P$） | **$16\text{ KiB}$（仅保存 FP32 $L$）** | **$16\text{ KiB}$（减少 $2048\times$）** |

更进一步，观察系数 $\frac{d^2}{M}$ 的缩放效应：当头维度减半至 $d = 64$（保持 $M = 100\text{ KiB}$）时，$B_r$ 翻倍至 $256$，$T_r = 16$，FlashAttention-2 的 HBM 流量骤降至 $1 + 16 \times 1 = \mathbf{17\text{ MiB}}$（相比标准注意力的 $130\text{ MiB}$ 减少 **$7.6\times$**）；而在 H100（每 SM 共享内存 $M = 228\text{ KiB}$）上，即使 $d = 128$ 也能将 $B_r$ 扩大并使流量相比标准注意力再降 **$3.6\times$～$7\times$**。

---

## 3. 硬件尸检：`flash_attention.cu` vs 寄存器溢出版本逐行剖析

本讲最具工程价值的部分，是通过对比 `flash_attention.cu` 与 `flash_attention_spilling_from_registers.cu`，完整揭示 GPU 编译器（`nvcc`/`ptxas`）如何决定一个线程局部数组究竟是驻留在零延迟的**硬件寄存器文件（Register File）**，还是被降级溢出到**片外局部内存（`.local` Memory）**。

### 3.1 SRAM Tiling 与 `.local` 寄存器溢出陷阱架构图

```text
====================================================================================
                    GPU 存储层级数据流：正常寄存器分块 vs .local 溢出陷阱
====================================================================================

  [ 片外 HBM (Global / Local Memory) : ~0.6 - 3.35 TB/s, 延迟 ~300-600 cycles ]
       │                                                       ▲
       │ 1. 流式加载 Q_i, K_j, V_j                             │ 灾难：L2 未命中时
       ▼                                                       │       直达 HBM！
  [ L2 Cache : 所有 SM 共享, ~几 TB/s, 延迟 ~150-200 cycles ] ◄─┤
       │                                                       │
       ▼                                                       │
  ┌────────────────────────── 单个 SM 片上资源 ─────────────────┴──────────────────┐
  │                                                                               │
  │  [ Shared Memory (SRAM) : ~19-33 TB/s, ~25-30 cycles ]                        │
  │    ├── Q_i[B_r][d]    (flash_attention.cu:  8 x 128 x 4B =  4 KiB)            │
  │    ├── K_j[B_c][d]    (flash_attention.cu: 32 x 128 x 4B = 16 KiB)            │
  │    ├── V_j[B_c][d]    (flash_attention.cu: 32 x 128 x 4B = 16 KiB)            │
  │    └── S[B_r][B_c]    (flash_attention.cu:  8 x  32 x 4B =  1 KiB)            │
  │        合计 SMEM = 37 KiB / Block                                             │
  │           │                                                                   │
  │           ▼  (快速路径：flash_attention.cu)                                   │
  │  [ Register File (RF) : 256 KiB / SM, 255 regs/thread 硬上限, 1 cycle ]       │
  │    ├── float l_i[1];      (constexpr 边界 + 静态展开 -> 标量寄存器 %f)        │
  │    ├── float m_i[1];      (constexpr 边界 + 静态展开 -> 标量寄存器 %f)        │
  │    └── float O_i[1][1];   (共 12 B/thread, 0 bytes spill stores/loads!)       │
  │                                                                               │
  │           ✖  (溢出路径：flash_attention_spilling_from_registers.cu)           │
  │  [ Thread-Local 数组声明：l_i[16], m_i[16], O_i[16][128] = 8,320 B/thread ]   │
  │    ├── 原因 A：8,320 B = 2,080 floats >> 255 regs/thread 硬上限 (>8x 超标)    │
  │    └── 原因 B：动态下标 ii=tid_y; dd=tid_x (NVIDIA SASS 无间接寄存器寻址!)    │
  │           │                                                                   │
  │           ▼  ptxas 强制生成 .local .align 16 .b8 __local_depot0[8320]         │
  │  [ 每次读写 O_i[ii][dd] 编译为 STL / LDL 指令 ] ──► L1 Cache ──► L2 ──► HBM!  │
  └───────────────────────────────────────────────────────────────────────────────┘
```

### 3.2 为什么线程私有数组会触发 `.local` 溢出？两大底层硬件铁律

对照 `flash_attention_spilling_from_registers.cu`（第 32–34 行及 41–95 行）与 `flash_attention.cu`（第 1–7 行、35–37 行及 77–102 行），可以清晰看到导致溢出的**双重独立诱因**：

| 对比维度 | `flash_attention_spilling_from_registers.cu` | `flash_attention.cu` |
|---|---|---|
| 线程块与分块配置 | `B_r=16, B_c=16, d=128`, `tpb=(16,16)`（256 线程） | `B_r=8, B_c=32, d=128`, `tpb=(128,8)`（1024 线程） |
| 局部数组声明 | `float l_i[16]; m_i[16]; O_i[16][128];` | `float l_i[1]; m_i[1]; O_i[1][1];` |
| 单线程局部数组字节数 | **$8{,}320\text{ B}$（2,080 个 FP32）** | **$12\text{ B}$（3 个 FP32）**（若 `tpb=(32,16)` 则为 $24\text{ B}$） |
| 循环索引方式 | `for (int ii = tid_y; ii < B_r; ii += blockDim.y)`（**运行期动态下标**） | `for (int ii = 0; ii < B_r_over_bdy; ii++)`（**编译期常量下标**） |
| 网格并行度 | `if (bix == 0)` 仅 1 个 Block 串行扫全图 | `for (int i = bix; i < bix + 1; i++)` 跨 `T_r` 个 Block 并行 |
| 数学函数精度 | `exp()` / `log()`（触发 **FP64 双精度**转换与计算！） | `expf()` / `logf()`（原生 **FP32 单精度** SFU 指令） |
| PTX `.local` 分配 | `.local .align 16 .b8 __local_depot0[8320];` | **无 `.local` 分配（0 字节溢出）** |
| `ncu` 耗时 / L2 吞吐 | **13.02 ms** / **1.71%**（SM 吞吐仅 0.26%） | **2.10 ms** / **0.56%**（SM 吞吐 1.20%，快 $6.2\times$） |
| A10G 实测（`512×1024`） | **141 ms**（单 SM 串行 + 溢出 + FP64 叠加） | **432 μs**（快 **$326.4\times$**） |

深入剖析触发 `.local` 内存的两条不可违背的 GPU 微架构铁律：

1. **铁律一：硬件寄存器容量物理硬上限**
   - 单个 CUDA 线程的硬件寄存器上限固定为 **255 个 32-bit 寄存器**（即 $255 \times 4 = 1{,}020\text{ B}$）；
   - 单个 SM 的 Register File 总容量固定为 **65,536 个 32-bit 寄存器**（即 $256\text{ KiB}$）。
   - `flash_attention_spilling_from_registers.cu` 为每个线程声明了 $2{,}080$ 个 `float`（$8{,}320\text{ B}$），单线程即超出硬件上限 $8\times$ 以上；整个 256 线程块合计需求 $256 \times 8{,}320\text{ B} \approx 2.13\text{ MiB}$（在 `32×16=512` 线程下高达 $4.26\text{ MiB}$），远超 SM 仅有的 $256\text{ KiB}$ 寄存器池。
2. **铁律二：NVIDIA SASS 指令集不支持寄存器间接寻址（Dynamic Indexing）**
   - 在 CPU 或内存空间中，可以通过基址寄存器加偏移量访问 `arr[i]`；但 GPU 的寄存器编号是**硬编码在指令操作码位域中的立即数**（例如 `FFMA R4, R2, R3, R4`），硬件上**不存在 `R[R0]` 这样的动态寄存器索引电路**。
   - 因此，**即便你把数组缩小到仅 8 个 `float`（完全装得进 255 个寄存器）**，只要循环下标依赖运行期变量（如 `tid_x`、`tid_y`、`blockDim.x` 或未完全展开的循环计数器），`ptxas` 就无法在编译期确定每次访问对应哪个物理寄存器 `R_k`，只能被迫将该数组放入 `.local` 局部内存并生成 `STL`（Store Local）与 `LDL`（Load Local）指令！
   - **根治方法**：将每线程分块大小定义为 `constexpr` 编译期常量（如 `constexpr int d_over_bdx = d / block_dim_x;`），使循环上下界均为编译期常量，并配合 `#pragma unroll` 显式完全展开循环（例如 `dd = 0, 1, 2, 3` 展开为 `O_i[0][0], O_i[0][1], O_i[0][2], O_i[0][3]` 四个静态寄存器访问）。

### 3.3 交互式 SM 占用率（Occupancy）与寄存器溢出悬崖实验

使用下方的 H100 SM 占用率交互计算器，亲手验证寄存器数量与共享内存如何共同决定 SM 活跃 Block 数与寄存器悬崖：

<div data-widget="gm-occupancy"></div>

**推荐动手实验路径**：
1. **模拟 `flash_attention.cu` 配置**：将「每 Block 线程数」拉至 `1024`、「每 Block 共享内存」调至 `40 KiB`（对应 `flash_attention.cu` 实际占用的 $37\text{ KiB}$）：
   - 当「每线程寄存器数」$\le 32$ 时，SM 可同时驻留 **2 个 Block**（`64/64 Warps`，**100% 占用率**）；
   - 一旦寄存器从 `32` 跨过阈值升至 `40`～`64`，SM 可驻留 Block 数立刻腰斩至 **1 个 Block**（占用率跌至 **50%**，限制因素变为寄存器文件）；
   - 如果寄存器需求突破 `64`（因为 $65536 / 1024 = 64$），单个 1024 线程块在硬件上甚至**无法以无溢出方式启动**——`ptxas` 必须强行将超过 64 个寄存器的变量溢出至 `.local` 内存（或触发 `cudaErrorLaunchOutOfResources`）！
2. **对比 `256` 线程/Block 的弹性空间**：将「每 Block 线程数」调至 `256`、共享内存 `48 KiB`，观察寄存器数从 `32` $\to$ `64` $\to$ `128` $\to$ `255` 时活跃 Block 从 `4`（受 SMEM 限制）$\to$ `4` $\to$ `2` $\to$ `1` 的阶梯式跌落曲线。

<div class="callout" markdown="1">
**工程实战诊断清单与本讲源码中的 4 个隐藏陷阱**

在编写自定义 CUDA 核函数时，务必用 `nvcc -O3 -Xptxas -v -arch=sm_86 flash_attention.cu` 检查编译日志中的 `Used X registers, Y bytes lmem, Z bytes spill stores, W bytes spill loads`——任何非零的 `spill stores/loads` 都是性能红灯。

此外，对本讲上游教学源码进行工业级代码审计时，可发现 4 处值得生产化改造的细节：

1. **行最大值初始值符号笔误**：`flash_attention.cu` 第 53 行写作 `m_i[ii] = 1e-30f;`（正数 $10^{-30}$），而 `spilling` 版与 PyTorch 版为 `-1e30f` / `-INFINITY`。若某行所有得分均为负值，正初始值会导致 $m_i$ 卡在 $10^{-30}$ 并引入误差；
2. **内层 `j` 循环末尾缺少 `__syncthreads()`**：`flash_attention.cu` 第 103 行结束一轮 `j` 后直接进入下一轮第 60–61 行覆写共享内存 `K_j, V_j`。若部分 Warp 已进入 `j+1` 覆写 `V_j`，而慢速 Warp 仍在第 98 行读取第 `j` 轮的 `V_j`，会产生 **WAR（写后读）数据竞争**；
3. **$QK^T$ 阶段的严重线程闲置**：`flash_attention.cu` 启动 `128 × 8 = 1024` 线程，但在第 66 行计算 `S = Q_i @ K_j.T` 时令 `ii = tid_x; ii < B_r`（`B_r = 8`），导致 `tid_x >= 8` 的 **93.75% 线程（960 / 1024）完全空转**；
4. **隐式 FP64 双精度降速**：`flash_attention_spilling_from_registers.cu` 第 81、84、88、102 行误用了 C 标准库双精度函数 `exp()` 与 `log()` 而非单精度 `expf()` / `logf()`，在 A10G（FP64 吞吐仅为 FP32 的 1/64）上进一步放大了计算瓶颈。
</div>

---

## 4. 架构演进对比：FlashAttention-1 vs FlashAttention-2 与性能差距溯源

### 4.1 外层 KV / 内层 Q（FA-1）vs 外层 Q / 内层 KV（FA-2）

本讲实现的 Algorithm 1 源自 **FlashAttention-2**（外层遍历 $Q_i$、内层遍历 $K_j, V_j$）。将其与最初的 **FlashAttention-1**（外层遍历 $K_j, V_j$、内层遍历 $Q_i$）对比，可以彻底理解为什么循环顺序的翻转带来了高达 $2\times$ 的实测加速：

| 架构设计维度 | FlashAttention-1（外层 $K_j, V_j$ / 内层 $Q_i$） | FlashAttention-2（外层 $Q_i$ / 内层 $K_j, V_j$） |
|---|---|---|
| **外层与内层循环** | 外层 $1 \le j \le T_c$（加载 $K_j, V_j$），内层 $1 \le i \le T_r$（流式读写 $Q_i, O_i$） | 外层 $1 \le i \le T_r$（驻留 $Q_i, O_i$），内层 $1 \le j \le T_c$（只读流式加载 $K_j, V_j$） |
| **$\mathbf{O}_i$ 的 HBM 写回次数** | 每个 KV 块都要从 HBM 读出再写回 $\mathbf{O}_i, m_i, \ell_i$（累计写 $T_c$ 遍，额外产生大量 HBM 写流量） | **全过程驻留寄存器**，仅在所有 $T_c$ 个 KV 块结束后**写回 HBM 1 次** |
| **序列长度维度并行化** | 难以跨 $j$ 并行（不同 KV 块竞争更新同一 $\mathbf{O}_i$，需原子操作或规约） | **天然跨 $T_r$ 个 Query 块无锁并行**（`grid = (T_r, H, B)`），长序列小 Batch 也能打满全卡 SM |
| **非矩阵乘（Non-Matmul）FLOPs** | 每轮内循环均对 $\mathbf{O}_i$ 乘除 $\ell_i^{(j-1)} / \ell_i^{(j)}$，标量除法与重缩放开销高 | **延迟归一化（Delayed Rescaling）**：内循环只乘 $e^{m_{\text{old}} - m_{\text{new}}}$，尾声仅除一次 $\ell_i^{(T_c)}$ |
| **块内 Warp 分工策略** | **Split-K**：4 个 Warp 切分 $K_j, V_j$ 列，各自算出部分 $\mathbf{O}_i$ 后必须经由 **Shared Memory 同步归约** | **Split-Q**：4 个 Warp 切分 $Q_i$ 的不同行，各自共享只读 $K_j, V_j$，**零 Warp 间通信**直接累加私有 $\mathbf{O}_i$ |

### 4.2 实测曲线解读：为何小矩阵快于 SDPA、大矩阵落后于 SDPA？

回顾第 6 节在 NVIDIA A10G 上的实测数据（$d = 128$）：
- 在 **`(32, 32)`** 极小矩阵下：PyTorch SDPA 耗时 `110 μs`，手写 `flash_attention.cu`（PyTorch 扩展）仅 `40.1 μs`，而 **`cuda-python` 直接发射仅 `28.3 μs`**（比 SDPA 快近 **$3.9\times$**）。这是因为在计算量极小（仅 $32 \times 32 \times 128 \times 4 \approx 5.2 \times 10^5$ FLOPs，A10G 理论算力不到 $0.02\text{ }\mu\text{s}$）时，总耗时几乎 **100% 由 CPU 侧框架调度、ATen Dispatcher 分发与输出张量分配开销主导**。`cuda-python` 预先打包好参数指针 `args.data_ptr()` 并直接调用驱动 API `cuLaunchKernel`，把 Host Launch Overhead 压缩到了极限。
- 在 **`(512, 1024)`** 中大矩阵下：PyTorch SDPA 几乎保持恒定在 **`115 μs`**，而手写 `flash_attention.cu` 攀升至 **`432 μs`**（慢 $3.75\times$）。原因有三：
  1. **未启用 Tensor Core**：教学核函数用标量 FP32 `FMA` 逐元素计算矩阵乘（A10G FP32 CUDA Core 峰值约 31.2 TFLOP/s，而 FP16/TF32 Tensor Core 高达 62.5～125 TFLOP/s）；
  2. **SM 线程利用率与访存模式受限**：前述 `S = Q_i @ K_j.T` 阶段 93.75% 线程空转，且缺乏共享内存 Swizzling（消除 Bank Conflict）与 `cp.async` 异步双缓冲流水线；
  3. **Tile 尺寸偏小**：`B_r = 8, B_c = 32` 导致 $T_r = 64$ 遍重复读取 $K, V$，算术强度远低于生产级 FlashAttention-2 的 $B_r = 128, B_c = 64\text{--}128$。

---

## 5. 编译器集成剖析：`cuda-python` 与 `Thunder` 的职责边界

在课程最后两节中，Thomas Viehmann 展示了将底层手写核函数推向生产框架的两块拼图：

1. **`cuda-python`（NVRTC + Driver API）**：
   - 传统 PyTorch C++ Extension（`load_inline`）需要调用宿主机 `g++`/`nvcc` 构建共享库，编译耗时长且每次调用经过 pybind11 与 ATen 胶水层；
   - `nvrtcCreateProgram` + `nvrtcCompileProgram` 在内存进程内直接把 CUDA C++ 字符串编译成 PTX，再通过 `cuModuleLoadData` 加载至 GPU，最后利用 `cuLaunchKernel` 按原始指针数组发射，将小矩阵端到端延迟从 `40.1 μs` 降至 `28.3 μs`。
2. **`Thunder` 自定义 `OperatorExecutor` 机制**：
   - 将一个算子拆解为四个正交接口：`meta`（推导输出 `TensorProxy` 形状与设备，供符号追踪阶段使用）、`fn`（真正执行的核函数封装）、`checker`（模式匹配守卫条件）与 `execution_transform`（将标准 `thunder.torch.scaled_dot_product_attention` 改写为自定义算子调用）。
   - **代码审计小插曲**：留意原笔记本 `my_attn_checker` 中的两处条件判断——`if attn_mask is not None or dropout_p == 0.0 or is_causal: return False`（本意应为 `dropout_p != 0.0`）以及 `if len(query.shape) > 2:`（而测试张量 `Q` 为 2D 形状 `[32, 128]`）。正是这两处守卫条件返回了 `False`，使得最后打印出的 `thunder.last_traces(jfn)[-1]` 自动优雅地回退到了 PyTorch 原生 `scaled_dot_product_attention` 分解图——这也恰好直观演示了编译器中 `checker` 的安全回退保障机制。

---

## 6. 深度推导与工程自测思考题

{% details 思考题 1：请严格证明 FlashAttention-2 延迟归一化（Delayed Rescaling）的正确性，并说明为何算法 1 第 10 行原论文伪代码中的指数逆符号会导致错误 %}

**解析与证明**：

设在第 $j-1$ 步结束后，已维护好前缀最大值 $m^{(j-1)} = \max(\mathbf{s}^{(1:j-1)})$、分母 $\ell^{(j-1)} = \sum_{r=1}^{j-1} \operatorname{rowsum}(\exp(\mathbf{s}^{(r)} - m^{(j-1)}))$ 以及未归一化分子：

$$\tilde{\mathbf{o}}^{(j-1)} = \sum_{r=1}^{j-1} \exp\!\big(\mathbf{s}^{(r)} - m^{(j-1)}\big)\mathbf{V}_r$$

当第 $j$ 块 $\mathbf{s}^{(j)}$ 到达后，令 $m^{(j)} = \max(m^{(j-1)}, \max(\mathbf{s}^{(j)}))$，则必有 $\Delta m = m^{(j-1)} - m^{(j)} \le 0$，于是缩放系数 $\alpha = e^{\Delta m} = e^{m^{(j-1)} - m^{(j)}} \in (0, 1]$。

将 $\tilde{\mathbf{o}}^{(j-1)}$ 乘以 $\alpha$：

$$\alpha \tilde{\mathbf{o}}^{(j-1)} = e^{m^{(j-1)} - m^{(j)}} \sum_{r=1}^{j-1} e^{\mathbf{s}^{(r)} - m^{(j-1)}} \mathbf{V}_r = \sum_{r=1}^{j-1} e^{\mathbf{s}^{(r)} - m^{(j)}} \mathbf{V}_r$$

加上新块贡献 $\tilde{\mathbf{p}}^{(j)}\mathbf{V}_j = e^{\mathbf{s}^{(j)} - m^{(j)}}\mathbf{V}_j$，即得：

$$\tilde{\mathbf{o}}^{(j)} = \alpha \tilde{\mathbf{o}}^{(j-1)} + \tilde{\mathbf{p}}^{(j)}\mathbf{V}_j = \sum_{r=1}^{j} e^{\mathbf{s}^{(r)} - m^{(j)}} \mathbf{V}_r$$

同理，$\ell^{(j)} = \alpha \ell^{(j-1)} + \operatorname{rowsum}(\tilde{\mathbf{p}}^{(j)}) = \sum_{r=1}^{j} \operatorname{rowsum}(e^{\mathbf{s}^{(r)} - m^{(j)}})$。

**为何原论文伪代码第 10 行的 $\operatorname{diag}(e^{m_i^{(j-1)} - m_i^{(j)}})^{-1}$ 是错误笔误？**
若取逆，则缩放系数变为 $\big(e^{m_i^{(j-1)} - m_i^{(j)}}\big)^{-1} = e^{m_i^{(j)} - m_i^{(j-1)}} \ge 1$，这会使旧分子的指数变成 $s^{(r)} + m^{(j)} - 2 m^{(j-1)}$，不仅与分母基准 $m^{(j)}$ 完全错位，而且当新块出现极大值时还会发生指数爆炸（Overflow）。正确写法应为 $\operatorname{diag}(e^{m_i^{(j-1)} - m_i^{(j)}})$ 或 $\operatorname{diag}(e^{m_i^{(j)} - m_i^{(j-1)}})^{-1}$。

{% enddetails %}

{% details 思考题 2：如果把线程私有数组缩小到仅 16 个 float（64 B，远小于 255 寄存器上限），但仍用运行期变量 `tid_x` 索引 `arr[tid_x % 16]`，它会被放进寄存器还是 `.local` 内存？如何验证与修复？ %}

**解析**：

**它依然会被编译器强制放入 `.local` 内存！**

1. **微架构根因**：NVIDIA GPU 的寄存器文件（Register File）不支持运行期间接寻址。在底层 SASS 指令编码中，源操作数和目的操作数的寄存器编号（`R0`～`R254`）是编译期写死在指令二进制位中的静态字段。当数组下标 `tid_x % 16` 直到运行期才知道取值时，`ptxas` 无法发射一条固定的 `MOV Rd, Rk` 指令，只能将其分配在线程私有的局部内存段（`.local .align 4 .b8 __local_depot0[64]`），通过 `STL`/`LDL` 指令经由 L1/L2/HBM 访问。
2. **验证方法**：
   - 使用 `nvcc -O3 -Xptxas -v` 编译，观察输出中是否出现非零 `lmem` 与 `spill stores / spill loads`；
   - 或使用 `nvcc -ptx` 查看是否生成了 `.local` 声明及 `ld.local.f32` / `st.local.f32` 指令。
3. **修复方案**：
   - 将每个线程实际负责的切片重新组织为**编译期常量长度的小数组**，并确保所有访问循环的边界均为 `constexpr` 常量，且在循环前加上 `#pragma unroll`；
   - 若确实需要在 32 个线程之间动态交换索引位置，应使用 Warp Shuffle 指令（`__shfl_sync`）直接在寄存器之间跨域传输，或改用 Shared Memory 并配合 Bank Conflict Padding，绝不使用动态下标访问线程局部数组。

{% enddetails %}

{% details 思考题 3：核算 `flash_attention.cu` 的共享内存占用与在 H100/A10G 上的理论最高 SM 占用率，并指出将其改造为高吞吐生产核函数的三大核心改动 %}

**解析**：

**1. 共享内存占用核算（`flash_attention.cu` 中 `d=128, B_r=8, B_c=32`，FP32 = 4 B）**：
- `Q_i[8][128]`：$8 \times 128 \times 4 = 4{,}096\text{ B} = 4\text{ KiB}$；
- `K_j[32][128]`：$32 \times 128 \times 4 = 16{,}384\text{ B} = 16\text{ KiB}$；
- `V_j[32][128]`：$32 \times 128 \times 4 = 16{,}384\text{ B} = 16\text{ KiB}$；
- `S[8][32]`：$8 \times 32 \times 4 = 1{,}024\text{ B} = 1\text{ KiB}$；
- **单 Block 共享内存合计**：$4 + 16 + 16 + 1 = \mathbf{37\text{ KiB}}$。

**2. 理论 SM 占用率分析（`block_dim_x = 128, block_dim_y = 8`，即 1,024 线程/Block = 32 Warps/Block）**：
- **在 NVIDIA A10G（Ampere GA102，每 SM 上限 48 Warps = 1,536 线程、100 KiB SMEM、65,536 寄存器）上**：
  由于单 Block 需要 1,024 线程，而 $1536 / 1024 = 1.5$ 向下取整仅能容纳 **1 个 Block / SM**！因此理论最高占用率被线程块尺寸直接锁死在 $32 / 48 = \mathbf{66.7\%}$（即使寄存器与 SMEM 绰绰有余）。
- **在 NVIDIA H100（Hopper GH100，每 SM 上限 64 Warps = 2,048 线程、228 KiB SMEM、65,536 寄存器）上**：
  线程数与 SMEM 允许 2 个 Block（$2 \times 37 = 74\text{ KiB} \le 228\text{ KiB}$），但每个线程最多只能使用 $65536 / 2048 = \mathbf{32}$ 个寄存器才能达到 2 Blocks（100% 占用率）；一旦单线程寄存器超过 32 个，活跃 Block 立刻降至 1 个（占用率跌至 **50%**）。

**3. 迈向生产级高吞吐核函数的三大核心改动**：
1. **消除同步竞争与线程闲置**：在内层 `j` 循环末尾补齐 `__syncthreads()` 防止 `V_j` 被下一轮覆盖；重写 `Q_i @ K_j.T` 线程映射并改用 **Split-Q Warp Tiling**（例如 4～8 个 Warp，每 Warp 负责 $Q_i$ 的连续若干行），消除 93.75% 线程空转；
2. **接入 Tensor Core（WMMA / `mma.sync` / Hopper WGMMA）与增大 Tile 尺寸**：将 `Q_i K_j^T` 与 `P_i V_j` 转为 FP16/BF16 Tensor Core 矩阵指令，同时将分块扩大至 $B_r = 64\text{--}128, B_c = 64\text{--}128$，大幅降低外层重复读取 $K, V$ 的次数 $T_r$；
3. **异步搬运与双缓冲流水线（`cp.async` / TMA）**：利用异步全局内存拷贝将第 $j+1$ 块的 $K_{j+1}, V_{j+1}$ 加载与第 $j$ 块的 Tensor Core 计算及 Softmax 重叠，隐藏片外 HBM 延迟，并对共享内存施加 Swizzle 排布消除 Bank Conflict。

{% enddetails %}
