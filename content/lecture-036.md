本讲为 **GPU MODE** 系列课程第 36 讲，由 Colfax Research 研究员 **Jay Shah** 主讲，主题为 **CUTLASS 与 FlashAttention-3**。课程首先回顾标准注意力机制的显存读写瓶颈与 FlashAttention-2 在 NVIDIA H100 上利用率受限的根源，随后系统拆解 FlashAttention-3 面向 Hopper 架构的三大核心技术——新硬件指令（`WGMMA` 与 `TMA`）、多层次异步流水重叠（Warp Specialization、Ping-Pong 调度与 Warpgroup 内两级流水）以及低精度 FP8 布局一致性优化，最后给出持久化内核、长上下文解码推理优化、H100 全量基准测试数据，以及基于 CUTLASS 3.x 的三类模块化内核代码架构。

## 1. 课程封面与内容大纲

### Slide 01 · 封面：CUTLASS 与 FlashAttention-3

![Slide 01：CUTLASS 与 FlashAttention-3 封面](/assets/slides/lecture-036/slide-01.jpg)

- **主标题**：CUTLASS 与 FlashAttention-3（CUTLASS and FlashAttention-3）
- **主讲人**：Jay Shah，Colfax Research
- **机构主页**：`https://research.colfax-intl.com/`

本页为讲座封面，确立主讲主题：结合 NVIDIA CUTLASS 模板库剖析 FlashAttention-3 的 Hopper 硬件算法设计与工程落地。

---

### Slide 02 · 讲座大纲

![Slide 02：讲座大纲](/assets/slides/lecture-036/slide-02.jpg)

**讲座大纲（Outline of talk）**

1. **注意力机制与 FlashAttention 回顾**（Recap of attention and Flash Attention）。
2. **FlashAttention-3 算法高层概览**（High-level overview of the FlashAttention-3 algorithm）。
3. **将算法转化为基于 CUTLASS 构建的可运行代码**（Translating the algorithm into working code built on CUTLASS）。

---

## 2. 注意力机制与 FlashAttention-2 回顾

### Slide 03 · 背景：注意力机制与二次方复杂度

![Slide 03：背景：注意力机制与二次方复杂度](/assets/slides/lecture-036/slide-03.jpg)

**标题**：背景：注意力机制（Background: Attention Mechanism）

#### 核心公式与数据流图解

幻灯片上方以矩阵块图示完整展示了标准自注意力的前向计算管线：

1. **查询矩阵 $Q$**（尺寸 $M \times d$，绿色细长矩阵）与 **键矩阵 $K$**（尺寸 $N \times d$，绿色细长矩阵）相乘，得到 **相似度分数矩阵（Similarity Score）** $S = Q K^T$（尺寸 $M \times N$，蓝色大方阵）。
2. 对 $S$ 按行执行归一化，得到 **注意力概率矩阵（Attention prob = row-wise normalized similarity score）** $A = \operatorname{Softmax}(S)$（尺寸 $M \times N$，蓝色大方阵）。
3. 将 $A$ 与 **值矩阵 $V$**（尺寸 $N \times d$，绿色细长矩阵）相乘，得到最终 **输出矩阵（Output）** $O$（尺寸 $M \times d$，绿色细长矩阵）。

行级 Softmax 定义与完整注意力表达式如下：

$$
\operatorname{Softmax}\bigl([s_1, \dots, s_N]\bigr) = \left[\frac{e^{s_1}}{\sum_i e^{s_i}}, \;\dots,\; \frac{e^{s_N}}{\sum_i e^{s_i}}\right]
$$

$$
O = \operatorname{Softmax}(Q K^T) V
$$

#### 典型维度规模与核心结论

- 假设 $M = N$（预训练场景，pre-training）。
- **典型序列长度 $N$**：$1\text{K} \text{--} 16\text{K}$。
- **注意力头维度 $d$**：$64 \text{--} 256$。
- **底部高亮结论**：注意力机制在序列长度 $N$ 上呈 **二次方扩展**（Attention scales quadratically in sequence length $N$），这由中间 $M \times N$ 矩阵 $S$ 与 $A$ 的尺寸直接决定。

---

### Slide 04 · 朴素（标准）注意力算法

![Slide 04：朴素（标准）注意力算法](/assets/slides/lecture-036/slide-04.jpg)

**标题**：朴素（标准）注意力算法（Naïve (Standard) Attention Algorithm）

幻灯片完整展示了标准注意力的 10 步逐行算法伪代码（**Algorithm 1: Standard Attention**）：

```text
Algorithm 1 Standard Attention
 1: Load Q and K by blocks from HBM.
 2: Compute S = (1 / sqrt(d)) Q K^T (GEMM-I).
 3: Write S to HBM.
 4: Read S from HBM.
 5: Compute S = S - rowmax(S).
 6: Compute P = softmax(S).
 7: Write P to HBM.
 8: Load P and V by blocks from HBM.
 9: Compute O = P V (GEMM-II).
10: Write O to HBM.
```

#### 逐行中文对照

1. 按分块从 HBM 加载 $Q$ 和 $K$。
2. 计算 $S = (1/\sqrt{d})\, Q K^T$（第一次矩阵乘 **GEMM-I**）。
3. 将 $S$ 写回 HBM。
4. 从 HBM 重新读取 $S$。
5. 计算数值稳定偏移 $S = S - \operatorname{rowmax}(S)$。
6. 计算 $P = \operatorname{softmax}(S)$。
7. 将 $P$ 写回 HBM。
8. 按分块从 HBM 加载 $P$ 和 $V$。
9. 计算 $O = P V$（第二次矩阵乘 **GEMM-II**）。
10. 将输出 $O$ 写回 HBM。

该流程由于将两次 GEMM 与 Softmax 拆分为独立核函数执行，导致大小为 $O(N^2)$ 的中间矩阵 $S$ 和 $P$ 必须反复往返 HBM。

---

### Slide 05 · 朴素注意力的瓶颈在于显存读写

![Slide 05：朴素注意力的瓶颈在于显存读写](/assets/slides/lecture-036/slide-05.jpg)

**标题**：朴素注意力受限于显存读写（Naïve Attention is Bottlenecked by Memory Reads/Writes）

#### 图示标注解析

本页复用第 3 页的矩阵计算流图（$Q \,(M \times d) \times K \,(N \times d) \to S = QK^T \,(M \times N) \to A = \operatorname{Softmax}(S) \,(M \times N) \times V \,(N \times d) = O \,(M \times d)$），并用两个 **红色方框** 醒目圈出了位于中间的两个 $M \times N$ 大矩阵标签：

- 红框 1：$S = Q K^T \,(M \times N)$（相似度分数，Similarity Score）
- 红框 2：$A = \operatorname{Softmax}(S) \,(M \times N)$（注意力概率 = 按行归一化的相似度分数，Attention prob = row-wise normalized similarity score）

#### 底部核心论断

- **最大的开销在于搬运比特！**（The biggest cost is in moving the bits!）
- 标准实现需要从慢速 GPU 显存中反复执行读写操作（Standard implementation requires repeated R/W from slow GPU memory）。

---

### Slide 06 · 背景：GPU 计算模型与存储层级

![Slide 06：背景：GPU 计算模型与存储层级](/assets/slides/lecture-036/slide-06.jpg)

**标题**：背景：GPU 计算模型与存储层级（Background: GPU Compute Model & Memory Hierarchy）

#### 中央架构图与右侧金字塔图解析

幻灯片左侧以三步编号说明标准 GPU 核函数的数据流向，中央展示 GPU 内部 **流式多处理器（Streaming Multiprocessors, SMs）** 与 **HBM** 之间的连接结构：

1. **输入最初驻留在 HBM（GPU 显存）中**（1. Inputs start out in HBM (GPU memory)）。
2. **数据被搬运到计算单元（Compute）和片上 SRAM 中参与计算**（2. Data moved to compute units & SRAM for computation）——双向箭头标注为 **慢速数据传输（Slow Data Transfer）**。
3. **计算输出被写回 HBM**（3. Output written back to HBM）。

右侧的存储层级金字塔（以 A100 为例）直观对比了两级存储的巨大非对称性：

| 存储层级 | 带宽 | 容量 | 架构特征 |
| :--- | :---: | :---: | :--- |
| **GPU SRAM（片上高速静态内存）** | **19 TB/s** | **20 MB** | 位于 SM 内部，带宽极高但容量狭小 |
| **GPU HBM（片外高带宽显存）** | **1.5 TB/s** | **40 GB** | 容量巨大但带宽低逾一个数量级 |

#### 参考来源与底部核心问题

- **引用博客（Blogpost）**：Horace He, *Making Deep Learning Go Brrrr From First Principles*.
- **底部核心提问与答案**：
  - 我们能否利用这种存储非对称性来获得加速？（Can we exploit the memory asymmetry to get speed up?）
  - **通过 IO 感知（IO-awareness）实现——显式核算面向不同存储层级的读写开销**（With IO-awareness (accounting for R/W to different levels of memory)）。

---

### Slide 07 · 如何减少 HBM 读写：分块与重计算

![Slide 07：如何减少 HBM 读写：分块与重计算](/assets/slides/lecture-036/slide-07.jpg)

**标题**：如何减少 HBM 读写：分块与重计算（How to Reduce HBM Reads/Writes: Tiling and Recomputation）

幻灯片采用左右双栏对照形式，分别列出实现 IO 感知注意力所面临的两大核心挑战及对应解决思路：

| 维度 | 面临的挑战（Challenges） | 解决方法（Approaches） |
| :--- | :--- | :--- |
| **（1）前向计算与归一化** | 不将分数矩阵物化（materialize）到 HBM，并在无法访问整行完整输入的情况下完成 Softmax 归一化。 | **结合分块与在线 Softmax 的核函数融合**（Kernel fusion with tiling and online softmax）：针对给定的 $Q$ 分块，逐块加载 $K, V$，并在片上直接累加对应输出块 $O$ 的数值。 |
| **（2）反向传播梯度计算** | 在没有保存前向传播产出的巨型注意力矩阵的前提下完成反向传播。 | **重计算**（Recomputation）：前向传播不存储注意力矩阵，在反向传播阶段按块重新计算该矩阵。 |

---

### Slide 08 · FlashAttention-2 算法

![Slide 08：FlashAttention-2 算法](/assets/slides/lecture-036/slide-08.jpg)

**标题**：FlashAttention-2 算法（FlashAttention-2 Algorithm）

幻灯片完整呈现了 **Algorithm 2: FlashAttention-2 (FMHA)** 的前向伪代码：

```text
Algorithm 2 FlashAttention-2 (FMHA)
 1: for i in range(tiles of Q) do
 2:     Load bM x d tile Q_i from HBM to SMEM.
 3:     Initialize bM x d accumulator O_i = (0).
 4:     Initialize bM x 2 rowmax m_i = (-inf) and bM x 1 rowsum Sigma_i = (0).
 5:     for j in range(tiles of K) do
 6:         Load bN x d tile K_j from HBM to SMEM.
 7:         Compute S_{ij} = (1 / sqrt(d)) (Q_i K_j^T) (SS-GEMM-I).
 8:         Update rowmax m_i = (m_i^{new}, m_i^{old}), tracking rowmax at steps j and j - 1.
 9:         Compute P_tilde_{ij} = exp(S_{ij} - m_i^{new}).
10:         Update rowsum Sigma_i = exp(m_i^{old} - m_i^{new}) Sigma_i + rowsum(P_tilde_{ij}).
11:         Load bN x d tile V_j from HBM to SMEM.
12:         Compute O_i = exp(m_i^{old} - m_i^{new}) O_i + P_tilde_{ij} V_j (RS-GEMM-II).
13:     end for
14:     Compute O_i = (1 / Sigma_i) O_i.
15:     Write O_i to HBM.
16: end for
```

#### 算法细节逐行中文说明

1. 外层循环遍历 $Q$ 的各个分块 $i$：
2. 将尺寸为 $b_M \times d$ 的分块 $Q_i$ 从 HBM 加载到共享内存（SMEM）。
3. 初始化尺寸为 $b_M \times d$ 的输出累加器 $O_i = (0)$。
4. 初始化尺寸为 $b_M \times 2$ 的行最大值状态 $m_i = (-\infty)$ 与尺寸为 $b_M \times 1$ 的行指数和 $\Sigma_i = (0)$。
5. 内层循环遍历 $K$ 的各个分块 $j$：
6. 将尺寸为 $b_N \times d$ 的分块 $K_j$ 从 HBM 加载到 SMEM。
7. 计算 $S_{ij} = (1/\sqrt{d})(Q_i K_j^T)$，标注为 **SS-GEMM-I**（两操作数均来自 SMEM）。
8. 更新行最大值对 $m_i = (m_i^{\text{new}}, m_i^{\text{old}})$，同时追踪第 $j$ 步与第 $j-1$ 步的行最大值。
9. 计算未归一化注意力权重 $\tilde{P}_{ij} = \exp(S_{ij} - m_i^{\text{new}})$。
10. 增量更新行指数和 $\Sigma_i = \exp(m_i^{\text{old}} - m_i^{\text{new}})\,\Sigma_i + \operatorname{rowsum}(\tilde{P}_{ij})$。
11. 将尺寸为 $b_N \times d$ 的分块 $V_j$ 从 HBM 加载到 SMEM。
12. 对历史累加值重缩放并累加新贡献：$O_i = \exp(m_i^{\text{old}} - m_i^{\text{new}})\,O_i + \tilde{P}_{ij} V_j$，标注为 **RS-GEMM-II**（左操作数 $\tilde{P}_{ij}$ 来自寄存器，右操作数 $V_j$ 来自 SMEM）。
13. 结束内层循环。
14. 在所有 $K, V$ 块处理完毕后，执行一次最终归一化 $O_i = (1 / \Sigma_i)\,O_i$。
15. 将最终分块 $O_i$ 写回 HBM。
16. 结束外层循环。

---

### Slide 09 · 挑战：在现代硬件 H100 上优化 FlashAttention

![Slide 09：挑战：在现代硬件 H100 上优化 FlashAttention](/assets/slides/lecture-036/slide-09.jpg)

**标题**：挑战：面向现代硬件 H100 优化 FlashAttention（Challenge: Optimizing FlashAttention for Modern Hardware - H100）

#### 图表数据完整转录

柱状图标题为 **Attention forward speed (H100 80GB SXM5)**，横轴为 **序列长度（Sequence length）**，纵轴为 **前向计算速度（Speed, TFLOPs/s）**，对比 PyTorch（蓝）、FlashAttention（橙）与 FlashAttention-2（紫）三者的实测吞吐：

| 序列长度 | PyTorch (TFLOPs/s) | FlashAttention (TFLOPs/s) | FlashAttention-2 (TFLOPs/s) |
| :---: | :---: | :---: | :---: |
| **512** | 74 | 117 | 322 |
| **1k** | 100 | 119 | 353 |
| **2k** | 119 | 118 | 366 |
| **4k** | 133 | 118 | 361 |
| **8k** | 139 | 117 | 366 |
| **16k** | OOM | 118 | 358 |

#### 底部核心诊断

- **FlashAttention-2 仅能达到 H100 约 35%–40% 的算力利用率（未使用 WGMMA，也未使用 TMA）**（FA2 only gets to 35-40% utilization (no WGMMA, no TMA)）。

尽管 FA2 在 H100 上远快于 PyTorch 标准实现（在 16k 处即触发 OOM 显存溢出）和初代 FlashAttention（停滞在 ~118 TFLOPs/s），但面对 H100 989 TFLOPS 的 BF16/FP16 理论峰值，358–366 TFLOPs/s 仍浪费了超过 60% 的硬件算力。

---

## 3. FlashAttention-3 核心架构与异步调度

### Slide 10 · FlashAttention-3：面向 H100 GPU 优化 FlashAttention

![Slide 10：FlashAttention-3：面向 H100 GPU 优化 FlashAttention](/assets/slides/lecture-036/slide-10.jpg)

**标题**：FlashAttention-3：面向 H100 GPU 优化 FlashAttention（FlashAttention-3: Optimizing FlashAttention for H100 GPU）

**论文作者**：Jay Shah\*、Ganesh Bikshandi\*、Ying Zhang、Vijay Thakkar、Pradeep Ramani、Tri Dao

#### 三大核心技术支柱

1. **H100 新硬件指令（New instructions on H100）**：
   - **WGMMA**：吞吐量更高的矩阵乘加（MMA）原语，支持异步执行，由一个 **Warpgroup**（等于 4 个连续的 Warp，共 128 个线程）协同执行。
   - **TMA**：更高速的全局显存与共享内存双向加载引擎（`gmem <-> smem`），异步执行，并大幅节省寄存器。
2. **异步性（Asynchrony）**：
   - 构建于异步 `wgmma`、TMA 以及事务屏障（transaction barrier）之上。
   - **Warpgroup 间重叠（Inter-warpgroup overlapping）**：Warp 特化（warp-specialization）与乒乓调度（pingpong）。
   - **Warpgroup 内重叠（Intra-warpgroup overlapping）**：Softmax 与异步矩阵乘（async matmul）重叠执行。
3. **低精度（Low-precision）—— FP8**：布局一致性（layout conformance）与核内 $V$ 转置（in-kernel V transpose）。

#### 底部总结成果

- **最终效果（Upshot）**：实现 **1.6–3 倍加速**（1.6-3x speedup）。

---

### Slide 11 · 新硬件指令：WGMMA 与 TMA

![Slide 11：新硬件指令：WGMMA 与 TMA](/assets/slides/lecture-036/slide-11.jpg)

**标题**：新指令：WGMMA 与 TMA（New Instructions: WGMMA & TMA）

#### 左侧图示：WGMMA 与 Tensor Core 吞吐对比

- 左侧并排对比 **A100 FP16** 与 **H100 FP16** 的 Tensor Core 矩阵计算阵列，H100 下方绿框醒目标注 **3X THROUGHPUT（3 倍吞吐）**。
- **配文**：**必须使用 `wgmma`，传统 `mma.sync` 最高仅能达到峰值吞吐的 $2/3$**（wgmma necessary, mma.sync can only reach 2/3 peak throughput）。

#### 右侧图示：TMA 二维张量硬件搬运引擎

- 图示展示内存中的二维张量（**2D Tensor in Mem**，绿色大矩形）及其尾部填充区域（**padding**，黄色区域），由如下硬件描述符参数定义：
  - `base addr`（基地址）
  - `Tensor width`（张量有效宽度）与 `Tensor stride`（包含 padding 的行跨距）
  - `Tensor height`（张量高度）
  - 内部洋红色矩形标注为 **待拷贝区域（Region to copy）**，尺寸为 `block width` × `block height`。
- **配文**：**TMA：加速 `gmem -> smem` 传输，同时节省寄存器**（TMA: accelerate gmem -> smem, saves registers）。地址计算、边界越界处理与多维步长由 TMA 专用硬件卸载完成，不再消耗线程寄存器与 ALU 周期。

#### 底部整合架构说明

- **WGMMA 与 TMA 共同集成进生产者-消费者 Warp 特化流水线设计中**（WGMMA and TMA integrate into a producer-consumer warp-specialized pipelined design）。
- **利用 Warpgroup 级寄存器重分配，将更大比例的寄存器配额分配给消费者 Warpgroup**（Use warpgroup-wide register reallocation to give consumers greater share of registers）。

---

### Slide 12 · FlashAttention-3 算法：CTA 视角

![Slide 12：FlashAttention-3 算法：CTA 视角](/assets/slides/lecture-036/slide-12.jpg)

**左侧标题**：FlashAttention-3 算法：CTA 视角（FlashAttention-3 Algorithm: CTA View）

**算法标题**：**Algorithm 1 FlashAttention-3 forward pass without intra-consumer overlapping – CTA view**（不含消费者内部重叠的 FlashAttention-3 前向算法——CTA 视角）

**输入要求（Require）**：HBM 中的矩阵 $Q_i \in \mathbb{R}^{B_r \times d}$ 以及 $K, V \in \mathbb{R}^{N \times d}$，键分块大小为 $B_c$，分块总数 $T_c = \lceil N / B_c \rceil$。

```text
Algorithm 1 FlashAttention-3 forward pass without intra-consumer overlapping - CTA view
 1: Initialize pipeline object to manage barrier synchronization with s-stage circular SMEM buffer.
 2: if in producer warpgroup then
 3:     Deallocate predetermined number of registers.
 4:     Issue load Q_i from HBM to shared memory.
 5:     Upon completion, commit to notify consumer of the load of Q_i.
 6:     for 0 <= j < T_c do
 7:         Wait for the (j % s)th stage of the buffer to be consumed.
 8:         Issue loads of K_j, V_j from HBM to shared memory at the (j % s)th stage of the buffer.
 9:         Upon completion, commit to notify consumers of the loads of K_j, V_j.
10:     end for
11: else
12:     Reallocate predetermined number of registers as function of number of consumer warps.
13:     On-chip, initialize O_i = (0) in R^{B_r x d} and l_i, m_i = (0), (-inf) in R^{B_r}.
14:     Wait for Q_i to be loaded in shared memory.
15:     for 0 <= j < T_c do
16:         Wait for K_j to be loaded in shared memory.
17:         Compute S_i^{(j)} = Q_i K_j^T (SS-GEMM). Commit and wait.
18:         Store m_i^{old} = m_i and compute m_i = max(m_i^{old}, rowmax(S_i^{(j)})).
19:         Compute P_tilde_i^{(j)} = exp(S_i^{(j)} - m_i)
                    and l_i = exp(m_i^{old} - m_i) l_i + rowsum(P_tilde_i^{(j)}).
20:         Wait for V_j to be loaded in shared memory.
21:         Compute O_i = diag(exp(m_i^{old} - m_i)) O_i + P_tilde_i^{(j)} V_j (RS-GEMM). Commit and wait.
22:         Release the (j % s)th stage of the buffer for the producer.
23:     end for
24:     Compute O_i = diag(l_i)^{-1} O_i and L_i = m_i + log(l_i).
25:     Write O_i and L_i to HBM as the i-th block of O and L.
26: end if
```

#### 逐段中文对照解析

- **第 1 行（管线初始化）**：初始化管线对象（pipeline object），利用 $s$ 级环形共享内存缓冲区（$s$-stage circular SMEM buffer）管理生产者与消费者之间的屏障同步。
- **第 2–10 行（生产者 Warpgroup 分支）**：
  - 第 3 行：释放预定数量的寄存器配额（对应 `setmaxnreg.dec`）。
  - 第 4–5 行：发射将 $Q_i$ 从 HBM 加载到 SMEM 的 TMA 请求；加载完成后提交事务以通知消费者 $Q_i$ 已就绪。
  - 第 6–10 行：循环遍历 $0 \le j < T_c$：等待环形缓冲区第 $(j \bmod s)$ 级槽位被消费者消耗完毕；随后向该槽位发射 $K_j, V_j$ 的 TMA 异步加载请求；完成后提交通知消费者。
- **第 11–26 行（消费者 Warpgroup 分支）**：
  - 第 12 行：依据消费者 Warp 数量重新分配预定数量的寄存器配额（对应 `setmaxnreg.inc`）。
  - 第 13–14 行：在片上寄存器初始化 $O_i = (0) \in \mathbb{R}^{B_r \times d}$ 及 $l_i = (0), m_i = (-\infty) \in \mathbb{R}^{B_r}$；等待 $Q_i$ 加载至 SMEM。
  - 第 15–23 行：循环遍历 $0 \le j < T_c$：
    - 等待 $K_j$ 就绪，计算 $S_i^{(j)} = Q_i K_j^T$（SS-GEMM），提交并等待完成；
    - 保存 $m_i^{\text{old}} = m_i$，更新 $m_i = \max(m_i^{\text{old}}, \operatorname{rowmax}(S_i^{(j)}))$；
    - 计算 $\tilde{P}_i^{(j)} = \exp(S_i^{(j)} - m_i)$ 以及 $l_i = \exp(m_i^{\text{old}} - m_i)\,l_i + \operatorname{rowsum}(\tilde{P}_i^{(j)})$；
    - 等待 $V_j$ 就绪，计算 $O_i = \operatorname{diag}(\exp(m_i^{\text{old}} - m_i))\,O_i + \tilde{P}_i^{(j)} V_j$（RS-GEMM），提交并等待完成；
    - 释放环形缓冲区第 $(j \bmod s)$ 级槽位归还给生产者复用。
  - 第 24–25 行：执行最终归一化 $O_i = \operatorname{diag}(l_i)^{-1} O_i$ 并计算 LogSumExp $L_i = m_i + \log(l_i)$，将 $O_i$ 与 $L_i$ 作为第 $i$ 块写回 HBM。

---

### Slide 13 · 异步性：为何需要重叠 GEMM 与 Softmax

![Slide 13：异步性：为何需要重叠 GEMM 与 Softmax](/assets/slides/lecture-036/slide-13.jpg)

**标题**：异步性：重叠 GEMM 与 Softmax（Asynchrony: Overlapping GEMM and Softmax）

**核心问题**：为什么要做计算重叠？（Why overlapping?）

#### 定量周期算例

- **配置示例（Example）**：头维度 `headdim` $= 128$，分块大小（block size）$= 128 \times 192$。
- **FP16 WGMMA（含 GEMM0 与 GEMM1 两次矩阵乘）**：
  $$
  2 \times 2 \times 128 \times 192 \times 128 = 12.6\text{ MFLOPS}
  $$
  按单 SM 吞吐 $4096\text{ FLOPS/cycle}$ 计算，耗时为 **3072 cycles**。
- **MUFU.EX2（特殊函数单元执行的以 2 为底指数指令）**：
  $$
  128 \times 192 = 24.6\text{k OPS}
  $$
  按单 SM 吞吐 $16\text{ OPS/cycle}$ 计算，耗时为 **1536 cycles**。

#### 底部关键结论

- **仅 `MUFU.EX2` 一项指令就占用了 WGMMA 周期数的 50%！**（MUFU.EX2 takes 50% the cycles of WGMMA!）
- **在 FP8 精度下情况更为严峻：WGMMA 与 EX2 各自耗时均为 1536 个周期**（FP8 is even worse: WGMMA and EX2 both take 1536 cycles）。
- **优化目标**：当 Tensor Core 忙于执行 WGMMA 时，让特殊函数单元（SFU）同时并行执行 EX2（We want to be doing EX2 while tensor cores are busy with WGMMA）。

---

### Slide 14 · Warpgroup 间的 GEMM 与 Softmax 重叠（Ping-Pong 调度）

![Slide 14：Warpgroup 间的 GEMM 与 Softmax 重叠（Ping-Pong 调度）](/assets/slides/lecture-036/slide-14.jpg)

**标题**：Warpgroup 间的 GEMM 与 Softmax 重叠（Inter-warpgroup Overlapping of GEMM and Softmax）

- **简单方案**：直接交给硬件 Warp 调度器自动交错发射！（Easy solution: leave it to the warp schedulers!）
- **现状评估**：这种方法效果尚可，但我们还可以做得更好（This works reasonably well, but we can do better）。

#### Ping-Pong 调度时序图解析

幻灯片中央以时间轴（`time`）和 5 条竖直虚线（代表显式 `bar.sync` 同步屏障）展示了两个消费者 Warpgroup（`Warpgroup 1` 与 `Warpgroup 2`）跨三个迭代（粉、黄、绿三色区分）的精确错相执行过程：

```text
Time ────────────────────────────────────────────────────────────────────────────────────────────►
WG1: [GEMM0(0)][Softmax(0)] | [GEMM1(0)][GEMM0(1)] | [Softmax(1)]         | [GEMM1(1)][GEMM0(2)] | [Softmax(2)]         | ...
WG2:           [GEMM0(0)  ] | [Softmax(0)]         | [GEMM1(0)][GEMM0(1)] | [Softmax(1)]         | [GEMM1(1)][GEMM0(2)] | [Softmax(2)] ...
                            ▲                      ▲                      ▲                      ▲                      ▲
                         bar.sync               bar.sync               bar.sync               bar.sync               bar.sync
```

- 在每个由 `bar.sync` 划定的稳态时间片内，两个 Warpgroup 严格互补：
  - 当 **Warpgroup 1** 独占 Tensor Core 连续执行上一轮的 `GEMM1` 与下一轮的 `GEMM0` 时，**Warpgroup 2** 恰好独占 SFU 执行 `Softmax`；
  - 跨越下一个 `bar.sync` 屏障后，双方角色瞬间对调——**Warpgroup 2** 接管 Tensor Core 执行 `GEMM1 + GEMM0`，而 **Warpgroup 1** 切换至 SFU 执行 `Softmax`。
- 这种显式同步错相避免了自由调度导致的 Tensor Core 与 SFU 竞争冲突，大幅压缩管线气泡。

#### 实测收益

- **使用同步屏障（基于 `bar.sync`）的乒乓调度（Pingpong scheduling）**：吞吐从 **580 TFLOPS 提升至 640 TFLOPS**（580 TFLOPS -> 640 TFLOPS）。

---

### Slide 15 · Warpgroup 内的 GEMM 与 Softmax 重叠（两级流水）

![Slide 15：Warpgroup 内的 GEMM 与 Softmax 重叠（两级流水）](/assets/slides/lecture-036/slide-15.jpg)

**标题**：Warpgroup 内的 GEMM 与 Softmax 重叠（Intra-warpgroup Overlapping of GEMM and Softmax）

#### 两级软件流水时序图解析

幻灯片中央展示单个消费者 Warpgroup 内部三条并发轨道——`WGMMA0`（$Q K^T$）、`Softmax` 与 `WGMMA1`（$P V$）——沿时间轴的 2-stage 软件流水重叠排布（不同颜色表示迭代编号 $0, 1, 2, \dots, N-1$）：

```text
Time ───────────────────────────────────────────────────────────────────────────►
WGMMA0:  [ 0 ]        | [ 1 ]        | [ 2 ]        | ... | [N-1]
Softmax:       [ 0 ]  |       [ 1 ]  |       [ 2 ]  | ... |       [N-1]
WGMMA1:               |       [ 0 ]  |       [ 1 ]  | ... |       [N-2] | [N-1]
```

- 启动阶段（迭代 0）：先执行 `WGMMA0(0)`，随后执行 `Softmax(0)`。
- 稳态阶段（迭代 $j = 1, 2, \dots, N-1$）：
  - 先异步发射 `WGMMA0(j)`；
  - 随即在同一时间窗内并行推进 **当前轮的 `Softmax(j)`**（在 SFU 上执行）与 **上一轮的 `WGMMA1(j-1)`**（在 Tensor Core 上异步执行）。
- 收尾阶段：补齐最后一轮的 `WGMMA1(N-1)`。

#### 性能收益与工程权衡

- **两级流水线（2-stage pipelining）**：吞吐从 **640 TFLOPS 进一步提升至 670 TFLOPS，但会带来更高的寄存器压力**（640 TFLOPS -> 670 TFLOPS (but higher register pressure)），因为需要同时暂存当前块与下一块的分数/概率状态。
- **底部勘误注释（Note）**：本页图示为讲座后修正版本（Corrected image from talk）。

---

### Slide 16 · FlashAttention-3 算法：消费者视角

![Slide 16：FlashAttention-3 算法：消费者视角](/assets/slides/lecture-036/slide-16.jpg)

**左侧标题**：FlashAttention-3 算法：消费者视角（FlashAttention-3 Algorithm: Consumer View）

**算法标题**：**Algorithm 2 FlashAttention-3 consumer warpgroup forward pass**（FlashAttention-3 消费者 Warpgroup 前向传播算法）

**输入要求（Require）**：HBM 中的矩阵 $Q_i \in \mathbb{R}^{B_r \times d}$ 以及 $K, V \in \mathbb{R}^{N \times d}$，键分块大小为 $B_c$，分块总数 $T_c = \lceil N / B_c \rceil$。

```text
Algorithm 2 FlashAttention-3 consumer warpgroup forward pass
 1: Reallocate predetermined number of registers as function of number of consumer warps.
 2: On-chip, initialize O_i = (0) in R^{B_r x d} and l_i, m_i = (0), (-inf) in R^{B_r}.
 3: Wait for Q_i and K_0 to be loaded in shared memory.
 4: Compute S_cur = Q_i K_0^T using WGMMA. Commit and wait.
 5: Release the 0th stage of the buffer for K.
 6: Compute m_i, P_tilde_cur and l_i based on S_cur, and rescale O_i.
 7: for 1 <= j < T_c - 1 do
 8:     Wait for K_j to be loaded in shared memory.
 9:     Compute S_next = Q_i K_j^T using WGMMA. Commit but do not wait.
10:     Wait for V_{j-1} to be loaded in shared memory.
11:     Compute O_i = O_i + P_tilde_cur V_{j-1} using WGMMA. Commit but do not wait.
12:     Wait for the WGMMA Q_i K_j^T.
13:     Compute m_i, P_tilde_next and l_i based on S_next.
14:     Wait for the WGMMA P_tilde_cur V_{j-1} and then rescale O_i.
15:     Release the (j % s)th, resp. ((j - 1) % s)th stage of the buffer for K, resp. V.
16:     Copy S_next to S_cur.
17: end for
18: Wait for V_{T_c - 1} to be loaded in shared memory.
19: Compute O_i = O_i + P_tilde_last V_{T_c - 1} using WGMMA. Commit and wait.
20: Rescale O_i based on m_i. Compute L_i based on m_i and l_i.
21: Epilogue: Write O_i and L_i to HBM as the i-th block of O and L.
```

#### 逐行中文对照与流水线要点

- **第 1–6 行（Prologue 预填充阶段）**：
  1. 根据消费者 Warp 数量重新分配预定数量的寄存器。
  2. 在片上初始化 $O_i = (0) \in \mathbb{R}^{B_r \times d}$ 及 $l_i = (0), m_i = (-\infty) \in \mathbb{R}^{B_r}$。
  3. 等待 $Q_i$ 与第 0 块 $K_0$ 加载进 SMEM。
  4. 调用 WGMMA 计算 $S_{\text{cur}} = Q_i K_0^T$，提交并等待完成。
  5. 释放 $K$ 缓冲区的第 0 级槽位。
  6. 基于 $S_{\text{cur}}$ 计算 $m_i$、$\tilde{P}_{\text{cur}}$ 与 $l_i$，并对 $O_i$ 执行重缩放。
- **第 7–17 行（主循环两级重叠阶段，$1 \le j < T_c - 1$）**：
  - 第 8–9 行：等待 $K_j$ 加载至 SMEM，使用 WGMMA 计算 $S_{\text{next}} = Q_i K_j^T$，**仅提交但不等待（Commit but do not wait）**。
  - 第 10–11 行：等待上一轮的 $V_{j-1}$ 加载至 SMEM，使用 WGMMA 计算 $O_i = O_i + \tilde{P}_{\text{cur}} V_{j-1}$，**同样仅提交但不等待**。
  - 第 12 行：仅等待先前提交的 $Q_i K_j^T$ 完成（保留 $\tilde{P}_{\text{cur}} V_{j-1}$ 在 Tensor Core 后台继续运行）。
  - 第 13 行：立即基于 $S_{\text{next}}$ 计算 $m_i$、$\tilde{P}_{\text{next}}$ 与 $l_i$，此步 Softmax 与后台的 $\tilde{P}_{\text{cur}} V_{j-1}$ **完全重叠**。
  - 第 14 行：等待 $\tilde{P}_{\text{cur}} V_{j-1}$ 的 WGMMA 完成，再对 $O_i$ 执行行最大值偏移重缩放。
  - 第 15 行：分别释放 $K$ 缓冲区的第 $(j \bmod s)$ 级槽位和 $V$ 缓冲区的第 $((j - 1) \bmod s)$ 级槽位。
  - 第 16 行：将 $S_{\text{next}}$（及对应状态）复制到 $S_{\text{cur}}$，进入下一迭代。
- **第 18–21 行（Epilogue 收尾阶段）**：
  - 等待最后一块 $V_{T_c - 1}$ 加载至 SMEM，执行最后一次 WGMMA $O_i = O_i + \tilde{P}_{\text{last}} V_{T_c - 1}$ 并等待完成；基于 $m_i$ 重缩放 $O_i$ 并基于 $m_i, l_i$ 计算 $L_i$；最后执行收尾写回（Epilogue），将 $O_i$ 与 $L_i$ 作为输出张量 $O$ 和 $L$ 的第 $i$ 块写入 HBM。

---

## 4. 低精度 FP8 优化与布局一致性挑战

### Slide 17 · 低精度：FP8 吞吐翻倍与精度权衡

![Slide 17：低精度：FP8 吞吐翻倍与精度权衡](/assets/slides/lecture-036/slide-17.jpg)

**标题**：低精度：FP8（Low-precision: FP8）

#### 图示对比与配文

- 画面并排对比 **A100 FP16** 与 **H100 FP8** 的 Tensor Core 吞吐阵列，H100 FP8 下方绿框标注 **6X THROUGHPUT（相对 A100 FP16 达 6 倍吞吐）**。
- **底部核心说明**：**FP8 将 WGMMA 吞吐翻倍（相对 H100 FP16），但需要权衡数值精度**（FP8 doubles WGMMA throughput, but trade off accuracy）。

---

### Slide 18 · FP8 布局一致性挑战（一）：核内 $V$ 转置

![Slide 18：FP8 布局一致性挑战（一）：核内 V 转置](/assets/slides/lecture-036/slide-18.jpg)

**标题**：FP8 的布局一致性挑战（Layout conformance challenges with FP8）

#### 硬件约束与冲突分析

1. **FP8 WGMMA 约束**：要求位于共享内存（SMEM）中的操作数张量必须在 **内维（收缩维，即 K-major 维度）上内存连续**（FP8 WGMMA: requires operand SMEM tensors to be memory-contiguous in the inner dimension (k-major)）。
2. **标准内存布局惯例**：行业标准要求 $Q, K, V$ 沿头维度（head dimension）内存连续，即 **BSHD** 布局（Batch, Seqlen, Head, HeadDim）。
   - **注意**：TMA 硬件在搬运过程中 **无法改变张量的连续维度**（Note: TMA can't change the contiguous mode）。
3. **两次 GEMM 的差异**：
   - 对于 **`gemm0` ($Q \cdot K^T$)**：收缩维正是头维度 $d$，BSHD 布局天然满足 K-major，直接使用即可。
   - 对于 **`gemm1` ($P \cdot V$)**：收缩维变为序列长度维 $N$，因此 **必须对 $V$ 进行转置**（For gemm1 (P.V), we need to transpose V）。

#### 底部高亮解决方案

- **解决方案（Solution）**：在 **生产者 Warpgroup（producer warpgroup）中执行核内 $V$ 转置**（In-kernel transpose of V in the producer warpgroup）。
- **实现原语**：结合自定义布局（custom layouts）使用矩阵加载/存储指令 **`LDSM` / `STSM`**，并在中间穿插 **字节置换（byte permute）** 指令完成转置写回 SMEM。

---

### Slide 19 · FP8 布局一致性挑战（二）：累加器重排与免 Shuffle 行置换

![Slide 19：FP8 布局一致性挑战（二）：累加器重排与免 Shuffle 行置换](/assets/slides/lecture-036/slide-19.jpg)

**标题**：FP8 的布局一致性挑战（续）（Layout conformance challenges with FP8, ctd.）

- **问题陈述**：我们还需要为 `gemm1` 重新整理分数累加器（scores accumulator）的寄存器布局（We also need to reshape layout of scores accumulator for gemm1）。
- **原因（Why?）**：**FP32 累加器的寄存器布局与 FP8 操作数 A 的寄存器布局不同**（FP32 accumulator layout differs from FP8 operand A layout）。

#### Figure 3 与 Figure 4 寄存器布局精确对照

**Figure 3：FP32 累加器寄存器 WGMMA 布局——第 0 行与第 8 行，线程 0–3，元素 0–7**（FP32 accumulator register WGMMA layout – rows 0 and 8, threads 0-3, entries 0-7）

| 逻辑行 | 列块 0 | 列块 1 | 列块 2 | 列块 3 | 列块 4 | 列块 5 | 列块 6 | 列块 7 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Row 0** | `T0 {d0, d1}` | `T1 {d0, d1}` | `T2 {d0, d1}` | `T3 {d0, d1}` | `T0 {d4, d5}` | `T1 {d4, d5}` | `T2 {d4, d5}` | `T3 {d4, d5}` |
| **Row 8** | `T0 {d2, d3}` | `T1 {d2, d3}` | `T2 {d2, d3}` | `T3 {d2, d3}` | `T0 {d6, d7}` | `T1 {d6, d7}` | `T2 {d6, d7}` | `T3 {d6, d7}` |

（原图色块分组：左侧 4 列块 `d0–d1` 浅蓝、`d2–d3` 中蓝；右侧 4 列块 `d4–d5` 浅黄、`d6–d7` 琥珀黄。）

**Figure 4：FP8 操作数 A 寄存器 WGMMA 布局——第 0 行与第 8 行，线程 0–3，元素 0–7**（FP8 operand A register WGMMA layout – rows 0 and 8, threads 0-3, entries 0-7）

| 逻辑行 | 列块 0 | 列块 1 | 列块 2 | 列块 3 | 列块 4 | 列块 5 | 列块 6 | 列块 7 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Row 0** | `T0 {a0, a1}` | `T0 {a2, a3}` | `T1 {a0, a1}` | `T1 {a2, a3}` | `T2 {a0, a1}` | `T2 {a2, a3}` | `T3 {a0, a1}` | `T3 {a2, a3}` |
| **Row 8** | `T0 {a4, a5}` | `T0 {a6, a7}` | `T1 {a4, a5}` | `T1 {a6, a7}` | `T2 {a4, a5}` | `T2 {a6, a7}` | `T3 {a4, a5}` | `T3 {a6, a7}` |

（原图色块分组：Row 0 交替呈现浅蓝 `a0–a1` 与中蓝 `a2–a3`，Row 8 交替呈现浅黄 `a4–a5` 与琥珀黄 `a6–a7`。）

#### 布局差异与免 Shuffle 技巧说明

对比两图可见：在 Figure 3 中，同一线程（如 `T0`）在第 0 行持有的是间隔分布的 `{d0, d1}`（列块 0）与 `{d4, d5}`（列块 4）；而在 Figure 4 中，`T0` 在第 0 行需要相邻的 4 个元素 `{a0, a1, a2, a3}`（列块 0 与列块 1）。若按原始列序强行对齐，必须使用跨线程的 Warp Shuffle 指令在 `T0–T3` 间交换数据。

- **底部注释（Note）**：**可以借助核内“转置”过程顺带写出 $V$ 的行置换（row permutation），从而完全避免在布局重塑（reshape）阶段使用跨线程 shuffle 指令（但仍需线程本地的字节置换 byte permute）**（Can use in-kernel "transpose" to write out row permutation of V such that we can avoid shuffle instructions for the reshape (but not byte permute)）。

其数学依据是矩阵乘内积满足求和交换律：只要对 $P$ 的列与 $V$ 的行施加相同置换，各线程在原地仅用字节置换将 `{d0, d1, d4, d5}` 与 `{d2, d3, d6, d7}` 重排打包即可零 Shuffle 直接送入 `gemm1`。

---

## 5. 持久化内核、推理优化与 H100 性能基准

### Slide 20 · FlashAttention 中的持久化内核

![Slide 20：FlashAttention 中的持久化内核](/assets/slides/lecture-036/slide-20.jpg)

**标题**：FlashAttention 中的持久化内核（Persistent Kernels in FlashAttention）

#### 核心思想（Idea）

- **将物理 CTA（*physical* CTAs）与逻辑工作块（*logical* work tiles）解耦，仅启动固定数量的 CTA**（Decouple *physical* CTAs from *logical* work tiles, launching fixed number of CTAs）。
- **收益**：由此可以将 **当前工作块的收尾阶段（epilogue）** 与 **下一个工作块的序幕加载（prologue loads）** 重叠执行（Can then overlap epilogue of current work tile with prologue loads of next work tile）。

#### 具体算例（Example）

- 设定参数：`Seqlen = 4096`，`Heads = 8`，`Batch = 4`。固定 `BlockM = 128`，因此沿 $M$ 维分块数 `mblocks = 32`。
- 全内核共有 $32 \times 8 \times 4 = \mathbf{1024}$ 个逻辑工作块需要处理。
- **非持久化内核（Without persistent kernel）**：启动维度为 `dims = (32, 8, 4)` 的 CUDA 网格，共启动 **1024 个 CTA**，物理 CTA 与逻辑工作块呈 **1 对 1 映射**（1-to-1 mapping of CTAs with work tiles）。
- **持久化内核（With persistent kernel，H100 SXM5 GPU）**：仅启动 **132 个 CTA**（恰好等于 H100 SXM5 的 SM 总数 `num SMs`），每个 CTA 循环处理这 1024 个工作块中的一部分。

#### 动态负载均衡优势

- 持久化内核可将逻辑工作块 **动态分配（dynamically allocate）** 给下一个空闲的 CTA。
- 在执行 **因果掩码（causal masking）** 时，各工作块计算量极不均衡（呈下三角分布），动态调度能够显著改善 **负载均衡（load balancing）**。

---

### Slide 21 · BF16 基准测试（head dim = 128）：1.6–2.0 倍加速

![Slide 21：BF16 基准测试（head dim = 128）：1.6–2.0 倍加速](/assets/slides/lecture-036/slide-21.jpg)

**标题**：BF16 基准测试：1.6–2.0 倍加速（BF16 Benchmark: 1.6-2.0x speedup）

**测试平台与配置**：NVIDIA H100 80GB SXM5，前向注意力速度（`Attention forward speed, head dim 128`，单位：`TFLOPs/s`）。左图为 **无因果掩码（Without causal mask）**，右图为 **有因果掩码（With causal mask）**。

#### 左图数据：无因果掩码（Without causal mask，单位：TFLOPs/s）

| 序列长度 | Standard attention | FlashAttention-2 | Triton | cuDNN | FlashAttention-3 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **512** | 74 | 232 | 323 | 520 | 490 |
| **1k** | 100 | 289 | 372 | ~600（图例局部遮挡） | ~609（图例局部遮挡） |
| **2k** | 119 | 324 | 389 | 648 | **673** |
| **4k** | 133 | 346 | 389 | 662 | **709** |
| **8k** | 139 | 358 | 392 | 677 | **740** |
| **16k** | OOM | 364 | 395 | 684 | **749** |

#### 右图数据：有因果掩码（With causal mask，单位：TFLOPs/s）

| 序列长度 | Standard attention | FlashAttention-2 | Triton | cuDNN | FlashAttention-3 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **512** | 26 | 145 | 146 | 335 | 300 |
| **1k** | 31 | 210 | 273 | 445 | 442 |
| **2k** | 34 | 261 | 323 | 524 | **546** |
| **4k** | 35 | 295 | 353 | 579 | **621** |
| **8k** | 35 | 315 | 369 | 611 | **666** |
| **16k** | OOM | 328 | 378 | 627 | **693** |

长序列（2k–16k）下，FlashAttention-3 相比 FlashAttention-2 稳定实现 **1.6–2.0 倍加速**，并在 2k 及以上序列长度全面超越 Triton 与闭源 cuDNN，16k 无因果掩码最高达 **749 TFLOPs/s**。

---

### Slide 22 · BF16 基准测试（head dim = 256）：最高达 850 TFLOPS

![Slide 22：BF16 基准测试（head dim = 256）：最高达 850 TFLOPS](/assets/slides/lecture-036/slide-22.jpg)

**标题**：BF16 基准测试：最高可达 850 TFLOPS（BF16 Benchmark: reach up to 850 TFLOPS）

**测试平台与配置**：NVIDIA H100 80GB SXM5，前向注意力速度（`Attention forward speed, head dim 256`，单位：`TFLOPs/s`）。左图为 **无因果掩码（Without causal mask）**，右图为 **有因果掩码（With causal mask）**。

#### 左图与右图完整数据（单位：TFLOPs/s）

| 序列长度 | FA2（无因果） | cuDNN（无因果） | **FA3（无因果）** | FA2（有因果） | cuDNN（有因果） | **FA3（有因果）** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **512** | 228 | 516 | 507 | 150 | 321 | 304 |
| **1k** | 276 | 625 | **665** | 211 | 449 | **454** |
| **2k** | 305 | 696 | **757** | 250 | 543 | **570** |
| **4k** | 322 | 731 | **807** | 275 | 603 | **653** |
| **8k** | 332 | 750 | **838** | 290 | 636 | **703** |
| **16k** | 337 | 758 | **852** | 299 | 659 | **732** |

头维度增大至 256 后，矩阵乘计算密度进一步提升，FlashAttention-3 在 16k 长度无因果掩码下突破 **852 TFLOPs/s**（约占 H100 BF16 理论峰值的 86%），有因果掩码亦达 **732 TFLOPs/s**。

---

### Slide 23 · FP8 基准测试（head dim = 256）：最高达 1.3 PFLOPS

![Slide 23：FP8 基准测试（head dim = 256）：最高达 1.3 PFLOPS](/assets/slides/lecture-036/slide-23.jpg)

**标题**：FP8 基准测试：最高可达 1.3 PFLOPS（FP8 Benchmark: up to 1.3 PFLOPS）

**测试平台与配置**：NVIDIA H100 80GB SXM5，FP8 前向注意力速度（`Attention forward speed, head dim 256`，单位：`TFLOPs/s`）。左图为 **无因果掩码（Without causal mask）**，右图为 **有因果掩码（With causal mask）**。

#### 左图与右图完整数据（单位：TFLOPs/s）

| 序列长度 | Triton（无因果） | cuDNN（无因果） | **FA3（无因果）** | Triton（有因果） | cuDNN（有因果） | **FA3（有因果）** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **512** | 529 | 686 | **761** | 299 | 304 | **438** |
| **1k** | 664 | 878 | **1014** | 425 | 449 | **649** |
| **2k** | 766 | 1001 | **1172** | 520 | 768 | **834** |
| **4k** | 854 | 1087 | **1258** | 591 | **1015** | 972 |
| **8k** | 897 | 1122 | **1302** | 628 | 1059 | **1070** |
| **16k** | 903 | 1139 | **1322** | 663 | 1099 | **1132** |

无因果掩码场景下，FlashAttention-3 在全部序列长度上均显著领先 Triton 与 cuDNN，在 8k 和 16k 分别达到 **1302 TFLOPs/s** 与 **1322 TFLOPs/s（1.32 PFLOPS）**；有因果掩码场景下在 16k 达到 **1132 TFLOPs/s**。

---

### Slide 24 · MQA 解码推理 BF16 延迟基准（越低越好）

![Slide 24：MQA 解码推理 BF16 延迟基准（越低越好）](/assets/slides/lecture-036/slide-24.jpg)

**标题**：面向 MQA 的 BF16 解码基准测试——越低越好！（BF16 Decode Benchmark for MQA. Lower is better!）

**测试平台与配置**：`BF16 Attention, head dim 128 (H100 80GB PCIe). MQA 16, query sequence length = 4.`（16 组多查询注意力，查询长度 = 4）。横轴为 `(Context length, Batch size)`（保持总上下文 token 数为 $256\text{K}$），纵轴为端到端执行时间 `Time (us)`（微秒）。

#### 完整延迟对比数据

| (上下文长度, 批大小) | FlashAttention-2 ($\mu\text{s}$) | FlashAttention-3 ($\mu\text{s}$) | 加速比 |
| :---: | :---: | :---: | :---: |
| **(1k, 256)** | 658 | **93** | $7.08\times$ |
| **(2k, 128)** | 612 | **98** | $6.24\times$ |
| **(4k, 64)** | 568 | **85** | $6.68\times$ |
| **(8k, 32)** | 561 | **86** | $6.52\times$ |
| **(16k, 16)** | 568 | **88** | $6.45\times$ |
| **(32k, 8)** | 570 | **86** | $6.63\times$ |
| **(64k, 4)** | 572 | **87** | $6.57\times$ |
| **(128k, 2)** | 566 | **88** | $6.43\times$ |

在从 1k 到 128k 的全部上下文配置下，FlashAttention-3 将解码延迟由 561–658 $\mu\text{s}$ 大幅压低至 **85–98 $\mu\text{s}$**，实现超过 **6.2–7.0 倍** 的端到端推理延迟降低。

---

### Slide 25 · 面向解码推理的 FlashAttention-3 优化

![Slide 25：面向解码推理的 FlashAttention-3 优化](/assets/slides/lecture-036/slide-25.jpg)

**标题**：面向解码推理的 FlashAttention-3（FlashAttention-3 for Decoding Inference）

#### 负载特征

- 在解码（decoding）阶段，查询长度（query length）极短（仅几个 token 的量级），而上下文长度（context length）极长（例如 `128k`）。

#### 两项核心优化（Optimizations）

1. **沿 KV 序列长度切分（Split along the KV sequence length）**：通过切分长 KV 序列生成足够多的并行任务块以打满全部 GPU SM。该算法已在 FlashAttention-2 中作为 **Flash-Decoding** 引入，此处直接复用相同算法。
2. **GQA 打包（GQA packing）**：将共享同一组 KV 头的多个查询头（query heads）打包进 **单个查询分块（single query tile）** 中，从而提高 KV 加载复用率并凑齐 Hopper Tensor Core（WGMMA）的高效计算粒度。

---

### Slide 26 · 总结——FlashAttention-3

![Slide 26：总结——FlashAttention-3](/assets/slides/lecture-036/slide-26.jpg)

**标题**：总结——FlashAttention-3（Summary – FlashAttention-3）

- **定位**：面向现代硬件深度优化的 **高速且精准** 的注意力实现（**Fast** and **accurate** attention optimized for modern hardware）。
- **核心算法思想（Key algorithmic ideas）**：**异步性（asynchrony）** 与 **低精度（low-precision）**。
  - 面向推理场景（for inference）：**Split KV（Flash-Decoding）** 与 **GQA packing**。
- **最终收益（Upshot）**：**更快的训练速度**，以及支持 **更长序列的更强模型**（**faster** training, **better** models with **longer** sequences）。
- **开源代码仓库（Code）**：`https://github.com/Dao-AILab/flash-attention`

---

## 6. 基于 CUTLASS 构建 FlashAttention-3

### Slide 27 · 使用 CUTLASS 构建 FlashAttention-3 的顶层内核架构

![Slide 27：使用 CUTLASS 构建 FlashAttention-3 的顶层内核架构](/assets/slides/lecture-036/slide-27.jpg)

**标题**：使用 CUTLASS 构建 FlashAttention-3（Building FlashAttention-3 with CUTLASS）

#### 左侧文字：三类核心模块化结构

整体代码结构由 **三个核心类（three classes）** 组成：

1. **`CollectiveMainloop`**：负责主循环中的数据加载（`load`）与矩阵乘加计算（`mma`）。
2. **`CollectiveEpilogue`**：负责收尾阶段的结果存储写回（`store`）。
3. **`TileScheduler`**：负责管理持久化内核的工作循环调度（work loop for persistent kernel）。

每个类都拥有各自独立的内核参数集，并通过 **`to_underlying_arguments`** 接口将宿主端高层参数转换为设备端内核参数。

#### 右侧代码完整转录与逐行说明

```cpp
CollectiveMainloop collective_mainloop
CollectiveEpilogue collective_epilogue
if producer:
    reg_dealloc(LoadRegisterRequirement)
    work_tile = get_initial_work()
    while(work_tile.is_valid()):
        auto block_coord = work_tile_info.get_block_coord()
        collective_mainloop.load(block_coord)
        work_tile = get_next_work()
else:
    reg_alloc(MmaRegisterRequirement)
    work_tile = get_initial_work()
    while(work_tile.is_valid()):
        auto block_coord = work_tile_info.get_block_coord()
        Tensor tOrO = collective_mainloop.mma(block_coord)
        collective_epilogue.store(tOrO, block_coord)
        work_tile = get_next_work()
```

- **第 1–2 行**：实例化主循环对象 `collective_mainloop` 与收尾写回对象 `collective_epilogue`。
- **第 3–9 行（生产者分支 `if producer`）**：
  - 调用 `reg_dealloc(LoadRegisterRequirement)` 释放多余寄存器；
  - 通过 `TileScheduler` 获取首个逻辑工作块 `work_tile = get_initial_work()`；
  - 在 `while(work_tile.is_valid())` 持久化循环中提取块坐标 `block_coord`，调用 `collective_mainloop.load(block_coord)` 执行异步 TMA 加载（及 FP8 下的 $V$ 核内转置），随后领取下一个工作块 `get_next_work()`。
- **第 10–17 行（消费者分支 `else`）**：
  - 调用 `reg_alloc(MmaRegisterRequirement)` 获取更多寄存器配额；
  - 进入相同的持久化工作块循环：调用 `collective_mainloop.mma(block_coord)` 执行异步 WGMMA 与 Softmax 重叠流水并返回驻留在寄存器中的输出张量分区 `tOrO`（图中字体排印为 `t0r0`，对应 CuTe 命名规范中的寄存器输出分块 `tOrO`）；
  - 调用 `collective_epilogue.store(tOrO, block_coord)` 执行最终缩放并写回 HBM，同时与生产者为下一块发起的加载重叠执行；随后推进至 `get_next_work()`。
