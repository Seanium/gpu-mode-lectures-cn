---
title: 注意力核函数交互精学：FA1/FA3、Ring Attention 与 StreamingLLM
---

本精学版以**硬件瓶颈 → 数学重排 → 微架构流水线**为主线，串联 Lecture 12、13、36、72 四场讲座，带你从单 SM 的 HBM 带宽墙出发，一路推演到多卡 Ring Attention、Hopper 异步 WGMMA/TMA/FP8 流水线，以及百万 Token 流式推理的 Attention Sinks 机制。

<div class="guide-hero-grid">
<div markdown="1" class="guide-card accent-blue">
<div class="guide-card-title">L12 · 单卡 IO 感知与寄存器纪律</div>

从 $O(N^2)$ 到 $O(N^2 d^2 / M)$ 的 HBM 访存推导、Online Softmax 分块递推，以及 8320 B 寄存器溢出导致 6× 减速的 PTX/NCU 诊断。
</div>
<div markdown="1" class="guide-card accent-green">
<div class="guide-card-title">L13 · LSE 代数与跨卡序列并行</div>

用 `logsumexp` 实现任意分块注意力的无损归约，统一解释 Ring Attention、Striped 因果负载均衡与 Flash-Decoding Split-KV。
</div>
<div markdown="1" class="guide-card accent-amber">
<div class="guide-card-title">L36 · Hopper 异步流水线与 FP8</div>

定量拆解 WGMMA（3072/1536 周期）与 SFU `MUFU.EX2`（1536 周期）的冲突，利用 Warp 特化、Ping-Pong 屏障与 Hadamard 变换冲刺 1.3 PFLOPS。
</div>
<div markdown="1" class="guide-card accent-red">
<div class="guide-card-title">L72 · Attention Sinks 与流式缓存</div>

解析 Softmax 归一化约束如何催生初始位置 Sink，通过 4-Sink + 滚动窗口 + RoPE 缓存位置重编码实现 400 万 Token 恒定显存推理。
</div>
</div>

---

## 第一关：为什么标准注意力卡死在 HBM？——IO 复杂度严格推导（L12）

<div markdown="1" class="intuition-box">
<p class="box-label">硬件第一性原理</p>

在现代 GPU（如 A100/H100）上，FP16/BF16 Tensor Core 算力高达 $312\text{–}989\text{ TFLOPS}$，而 HBM 显存带宽仅有 $2\text{–}3.35\text{ TB/s}$，**算术强度拐点（Roofline Ridge Point）**在 $150\text{–}300\text{ FLOPs/Byte}$。标准注意力将 $S = QK^T/\sqrt{d}$ 和 $P = \text{Softmax}(S)$ 反复写回并读出 HBM，使得 Softmax 等逐元素算子的算术强度骤降至不足 $2\text{ FLOPs/Byte}$，Tensor Core 绝大多数时间都在等待 HBM 数据搬运。

</div>

<span class="step-badge">Step 1</span> **推导标准注意力的 HBM 访问量**

假设序列长度为 $N$、头维度为 $d$，忽略常数字节宽（以元素个数计）：
1. 计算 $S = QK^T$：读 $Q, K$（$2Nd$），写 $S$（$N^2$）；
2. 计算 $P = \text{Softmax}(S)$：读 $S$（$N^2$），写 $P$（$N^2$）；
3. 计算 $O = PV$：读 $P, V$（$N^2 + Nd$），写 $O$（$Nd$）。

总 HBM 访问量高达：

$$
\text{HBM}_{\text{standard}} = 4Nd + 4N^2 = \Theta(N^2)
$$

<span class="step-badge">Step 2</span> **推导 FlashAttention 分块后的 HBM 访问量**

设单个 SM 上可用片上 SRAM（Shared Memory + Registers）容量为 $M$（单位：元素数）。为在片上同时容纳 $Q_i \in \mathbb{R}^{B_r \times d}$、$K_j, V_j \in \mathbb{R}^{B_c \times d}$ 和累加器 $O_i \in \mathbb{R}^{B_r \times d}$，需满足：

$$
2 B_r d + 2 B_c d \le M \implies B_r = B_c = \Theta\!\left(\frac{M}{4d}\right)
$$

在 FlashAttention-2 的循环结构（外层遍历 $T_r = \lceil N/B_r \rceil$ 个 $Q_i$ 块，内层遍历 $T_c = \lceil N/B_c \rceil$ 个 $K_j, V_j$ 块）中：
- 每个 $Q_i$ 仅从 HBM 读入 **1 次**，对应 $O_i$ 仅在循环结束后写回 HBM **1 次**：共 $2Nd$；
- 每个外层 Block $i \in \{1, \dots, T_r\}$ 都要完整流式扫过一遍 $K$ 和 $V$（各 $Nd$ 元素）：共 $T_r \cdot 2Nd = \frac{N}{B_r} \cdot 2Nd$。

代入 $B_r = \Theta(M / (4d))$，得到 FlashAttention 的 HBM 访存复杂度：

<div markdown="1" class="formula-card">
<p class="box-label">核心定理 · FlashAttention HBM IO 复杂度</p>

$$
\text{HBM}_{\text{FA}} = 2Nd + \frac{2 N^2 d}{B_r} = \Theta\!\left(\frac{N^2 d^2}{M}\right)
$$

对比标准注意力的 $\Theta(N^2)$，HBM 流量压缩倍率为 $\Theta\!\left(\frac{M}{d^2}\right)$。例如在 A100/H100 上取有效片上容量 $M \approx 100\text{ KB}$（50K 个 FP16 元素）、$d = 64$，理论访存削减可达 $\frac{50000}{64^2} \approx 12\times$；更重要的是**彻底消除了 $O(N^2)$ 的中间激活显存**！

</div>

![FlashAttention-2 前向算法（Algorithm 1）：对照每一步的片上缓冲驻留关系——Q_i 与 O_i 在外层循环常驻，K_j 与 V_j 在内层循环流式覆写，S_i 与 P_i 全程不落 HBM](/assets/images/lecture_012/flash_attention_fwd.png)

---

## 第二关：Online Softmax 与 LSE 归约的完整数学推导（L12 + L13）

为什么 Softmax 可以分块流式计算而不损失任何浮点数学等价性？核心在于**维护运行最大值 $m$ 与未归一化分母 $\ell$**（单卡 FlashAttention），以及将其压缩为单个标量 **Log-Sum-Exp（LSE）**（多卡 Ring Attention 与 Flash-Decoding）。

### 2.1 从 FA1 到 FA2：Online Softmax 递推推导

考虑 Query 的某一行分数向量 $s = [s^{(1)}, s^{(2)}, \dots, s^{(T_c)}] \in \mathbb{R}^{N}$，切分为 $T_c$ 个长度为 $B_c$ 的块，对应的 Value 块为 $V_1, \dots, V_{T_c}$。

<span class="step-badge">Step 1</span> **定义前 $j$ 块的未归一化状态**

记前 $j$ 个块组成的子向量的行最大值、偏移指数和、以及**未归一化**输出累加器分别为：

$$
m^{(j)} = \max_{1 \le t \le j} \text{rowmax}(s^{(t)}), \qquad
\ell^{(j)} = \sum_{t=1}^{j} \sum_{k \in \text{block } t} e^{s_k - m^{(j)}}, \qquad
\tilde{O}^{(j)} = \sum_{t=1}^{j} \sum_{k \in \text{block } t} e^{s_k - m^{(j)}} v_k
$$

<span class="step-badge">Step 2</span> **推导从第 $j-1$ 块到第 $j$ 块的递推缩放因子**

新块 $s^{(j)}$ 到达后，新最大值为 $m^{(j)} = \max\bigl(m^{(j-1)}, \text{rowmax}(s^{(j)})\bigr)$。将旧基准 $m^{(j-1)}$ 转换到新基准 $m^{(j)}$ 只需利用指数乘法律 $e^{s_k - m^{(j)}} = e^{m^{(j-1)} - m^{(j)}} \cdot e^{s_k - m^{(j-1)}}$：

$$
\ell^{(j)} = e^{m^{(j-1)} - m^{(j)}} \ell^{(j-1)} + \sum_{k \in \text{block } j} e^{s_k - m^{(j)}}
$$

$$
\tilde{O}^{(j)} = e^{m^{(j-1)} - m^{(j)}} \tilde{O}^{(j-1)} + \underbrace{\exp\!\bigl(s^{(j)} - m^{(j)}\bigr)}_{\tilde{P}^{(j)}} V_j
$$

因为 $m^{(j)} \ge m^{(j-1)}$，必有 $m^{(j-1)} - m^{(j)} \le 0$，故重缩放系数 $\alpha^{(j)} = e^{m^{(j-1)} - m^{(j)}} \in (0, 1]$，绝不会发生数值上溢！

<span class="step-badge">Step 3</span> **Epilogue 延迟归一化与 FA1 vs FA2 差异**

<div class="compare-grid">
<div markdown="1" class="compare-card">
<h4>FlashAttention-1（每步归一化）</h4>

每一步都维护已归一化输出 $O^{(j)} = \tilde{O}^{(j)} / \ell^{(j)}$，导致内层循环每轮都要先乘 $\ell^{(j-1)}$ 再除以 $\ell^{(j)}$（两次非矩阵乘缩放），且外层遍历 $K, V$ 迫使 $O_i$ 每轮读写 HBM。
</div>
<div markdown="1" class="compare-card">
<h4>FlashAttention-2（延迟归一化 + 外层 Q）</h4>

内层循环始终只维护未归一化分子 $\tilde{O}^{(j)}$，每轮只需乘一次 $e^{m^{(j-1)} - m^{(j)}}$；直到 $j = T_c$ 结束，在 Epilogue 中一次性执行：

$$
O = \frac{\tilde{O}^{(T_c)}}{\ell^{(T_c)}}, \qquad L = m^{(T_c)} + \log\bigl(\ell^{(T_c)}\bigr)
$$

</div>
</div>

### 2.2 Ring Attention & Flash-Decoding：跨块 LSE 精确合并推导

当两个独立的注意力块（位于 Ring Attention 的不同 GPU，或 Flash-Decoding 的不同 Split-KV Thread Block）各自算完局部输出 $(O_1, \text{lse}_1)$ 与 $(O_2, \text{lse}_2)$ 时，每个块的定义满足：

$$
\text{lse}_a = \log \sum_{k \in B_a} e^{s_k} = m_a + \log \ell_a, \qquad O_a = \frac{\sum_{k \in B_a} e^{s_k} v_k}{\sum_{k \in B_a} e^{s_k}} = \frac{\sum_{k \in B_a} e^{s_k} v_k}{e^{\text{lse}_a}}
$$

<div markdown="1" class="formula-card">
<p class="box-label">核心推导 · 跨块 LSE 稳定归约公式（L13 `howto_log_sum_exp`）</p>

将两块合并为一个全局块 $B = B_1 \cup B_2$，全局总分母为 $Z = e^{\text{lse}_1} + e^{\text{lse}_2} = e^{\text{lse}_{\text{new}}}$，于是全局 LSE 满足：

$$
\text{lse}_{\text{new}} = \log\!\bigl(e^{\text{lse}_1} + e^{\text{lse}_2}\bigr) = \text{lse}_1 + \log\!\bigl(1 + e^{\text{lse}_2 - \text{lse}_1}\bigr) = \max(\text{lse}_1, \text{lse}_2) + \log\!\bigl(1 + e^{-|\text{lse}_1 - \text{lse}_2|}\bigr)
$$

因为值投影对注意力权重是线性的，合并后的全局输出为：

$$
O_{\text{new}} = \frac{e^{\text{lse}_1} O_1 + e^{\text{lse}_2} O_2}{e^{\text{lse}_{\text{new}}}} = e^{\text{lse}_1 - \text{lse}_{\text{new}}} O_1 + e^{\text{lse}_2 - \text{lse}_{\text{new}}} O_2
$$

进一步利用 $\frac{e^{\text{lse}_2}}{e^{\text{lse}_1} + e^{\text{lse}_2}} = \frac{1}{1 + e^{\text{lse}_1 - \text{lse}_2}} = \sigma(\text{lse}_2 - \text{lse}_1)$，可化简为单次插值（无 `exp` 上溢风险）：

$$
O_{\text{new}} = O_1 + \sigma(\text{lse}_2 - \text{lse}_1)\cdot (O_2 - O_1)
$$

</div>

由于上述二元归约运算满足**结合律与交换律**，这直接解锁了两大并行范式：
- **Ring Attention / Striped Attention**：$N$ 张卡沿逻辑环以任意顺序交换 $(K_j, V_j)$，将通信时间 $O(cd / \text{BW})$ 隐藏在计算时间 $O(c^2 d / \text{FLOPS})$ 背后；Striped Attention 通过步长 $N$ 交错重排 Token，使每张卡面对对称的因果下三角矩阵，消除早期 GPU 空转。
- **Flash-Decoding**：推理时 $N_q = 1$，将超长 KV 切分为 $S$ 段并行执行 FlashAttention，最后用上述 LSE 公式归约 $S$ 份局部结果。

---

## 第三关：SM 寄存器预算、溢出诊断与交互实验（L12）

在 `flash_attention.cu` 与 `flash_attention_spilling_from_registers.cu` 的对比中，Lecture 12 展示了一个极易在手写 CUDA 内核中踩中的性能黑洞——**寄存器溢出（Register Spilling）**。

<div markdown="1" class="intuition-box">
<p class="box-label">硬件账本 · 为什么 8320 字节毁掉了整个 Kernel？</p>

NVIDIA Ampere/Hopper 架构每个 SM 拥有 **65,536 个 32-bit 寄存器（256 KB）**，且单个线程的硬件硬上限仅为 **255 个寄存器（1020 字节）**。
- **反例（`flash_attention_spilling_from_registers.cu`）**：每线程声明完整 `float O_i[16][128], l_i[16], m_i[16]`，总计 **8320 B/线程**，远超 1020 B 上限，编译器强制在 PTX 中生成 `.local .align 16 .b8 __local_depot0[8320]`，将每次累加退化为经过 L1/L2 的 Local Memory 读写，耗时从 **2.10 ms 恶化到 13.02 ms（~6× 变慢）**，L2 吞吐暴涨 3×！
- **正解（`flash_attention.cu`）**：利用线程粗化分工，每线程只声明自己负责的子块 `O_i[B_r_over_bdy][d_over_bdx]`（仅 24 B/线程，整个 512 线程 Block 仅需 12 KB 寄存器），所有数组下标在编译期静态展开为硬件寄存器标量，实现 **0 bytes spill**！

</div>

使用下方交互计算器，亲手调节 FlashAttention 核函数的 Block 线程数、每线程寄存器数与 SMEM 占用，观察 H100 SM 上活跃 Warp 占用率（Occupancy）与资源限制因素的切换规律（例如尝试把 `flash_attention.cu` 的 `1024 线程 + 40 KiB SMEM + 64 regs` 输入，再对比降低寄存器或切小 Block 的变化）：

<div class="interactive-widget" data-widget="gm-occupancy"></div>

**工程排查寄存器溢出的标准三步清单**：
1. 编译时加 `--ptxas-options=-v`：检查 `spill stores` 与 `spill loads` 是否为 `0 bytes`；
2. 审视所有线程私有数组是否满足**编译期常量尺寸 + 编译期常量下标（循环完全展开）**，避免动态下标迫使编译器退回 Local Memory；
3. 必要时使用 `__launch_bounds__(maxThreadsPerBlock, minBlocksPerMultiprocessor)` 指导寄存器分配，但切忌盲目追求 100% Occupancy 而把寄存器压到触发溢出的警戒线以下。

---

## 第四关：Hopper（H100）软硬件协同——FlashAttention-3 流水线拆解（L36）

### 4.1 周期级算力账本：为什么 SFU 会卡死 Tensor Core？

在 H100 SXM5 单 SM 上，以典型分块 $B_r \times B_c = 128 \times 192$、头维度 $d = 128$ 为例，对比 Tensor Core（WGMMA）与特殊函数单元 SFU（`MUFU.EX2` 计算 $2^x$）的周期消耗：

| 计算精度 | WGMMA（`gemm0` + `gemm1`）总计算量 | H100 单 SM 吞吐 | WGMMA 理论周期 | Softmax `MUFU.EX2` 周期（$24.6\text{k} / 16$） | 串行时的 SFU 开销占比 |
|---|---|---|---|---|---|
| **FP16 / BF16** | $2 \times (2 \times 128 \times 192 \times 128) = 12.6\text{ MFLOPs}$ | $4096\text{ FLOPs/cycle}$ | **3072 cycles** | **1536 cycles** | **50%**（利用率上限骤降至 67%） |
| **FP8 (E4M3)** | $12.6\text{ MFLOPs}$ | $8192\text{ FLOPs/cycle}$ | **1536 cycles** | **1536 cycles** | **100%**（利用率上限腰斩至 50%） |

### 4.2 Producer–Consumer 异步架构与 Ping-Pong 时序演进

为了把 1536 周期的 `MUFU.EX2` 彻底隐藏在 WGMMA 背后，FlashAttention-3 在同一个 CTA 内将 3 个 Warpgroup（384 线程）分工协作，并通过 `setmaxnreg` 将 Producer 的寄存器配额转给 Consumer：

```text
[Producer WG (TMA + FP8 V转置)]  |== TMA Load K0,V0 ==|== TMA Load K1,V1 ==|== TMA Load K2,V2 ==| ...
                                        (mbarrier)           (mbarrier)
---------------------------------------------------------------------------------------------------
方案 A：依赖自然调度（580 TFLOPS）—— WG0 与 WG1 经常同时抢占 Tensor Core 或同时等待 SFU
---------------------------------------------------------------------------------------------------
方案 B：Inter-WG Ping-Pong（bar.sync 强制错峰，640 TFLOPS）
[Consumer WG0 (Tile 0)]  |== WGMMA (TC) ==|== Softmax (SFU) ==|== WGMMA (TC) ==|== Softmax (SFU) ==|
[Consumer WG1 (Tile 1)]  |== Softmax (SFU)==|== WGMMA (TC) ===|== Softmax (SFU)==|== WGMMA (TC) ===|
                          <--- TC 与 SFU 跨 Warpgroup 严格互补错峰，硬件利用率拉满 --->
---------------------------------------------------------------------------------------------------
方案 C：Intra-WG 2-Stage Pipeline（670 TFLOPS，更高寄存器压力）
[单个 Consumer WG 内]    | gemm0(j) | Softmax(j) + async gemm0(j+1) | gemm1(j) + Softmax(j+1) | ...
```

### 4.3 FP8 的硬件布局闭环与非相干处理（Hadamard 变换）

<div class="compare-grid">
<div markdown="1" class="compare-card">
<h4>硬件侧：解决 $k$-major 与累加器错配</h4>

- FP8 WGMMA 强制要求 SMEM 操作数沿归约维连续（$k$-major）；但 `BSHD` 格式的 $V$ 沿 $d$ 连续而非沿 $N$ 连续，且 TMA 无法转置。
- FA3 在 **Producer Warpgroup** 内通过 `LDSM`/`STSM` + Swizzle + 字节置换完成 $V$ 的片上转置，并顺带按特定行置换写出 $V$，使 Consumer 将 FP32 分数累加器转成 FP8 Operand A 时**完全省去跨线程 Warp Shuffle**！
</div>
<div markdown="1" class="compare-card">
<h4>数值侧：分块量化 + Hadamard 非相干处理</h4>

- FP8 E4M3 仅有 3 bit 尾数，注意力特征中的通道离群值会撑大全局缩放系数、抹平正常数值。
- FA3 构造随机正交 Walsh-Hadamard 矩阵 $M$（$M M^T = I$），将 $Q, K$ 旋转为 $Q' = QM, K' = KM$，由于 $Q'(K')^T = Q M M^T K^T = QK^T$ 精确不变，但离群值能量被均匀摊平到全部通道，结合 Tile 级分块量化将 FP8 均方根误差大幅压低（~2.6×）。
</div>
</div>

最后，通过 **Persistent Kernel**（在 H100 上固定启动 132 个 CTA 对应 132 个 SM，重叠上一 Tile 的 Epilogue 与下一 Tile 的 Prologue TMA 预取，并动态调度 Causal Mask 负载）以及解码阶段的 **Split-KV + GQA Packing**，FA3 在 BF16 下达到 **850 TFLOPS**、FP8 下突破 **1.3 PFLOPS**。

---

## 第五关：Attention Sinks 的数学机理与 StreamingLLM（L72）

### 5.1 KV Cache 显存账本与 Rolling Cache 崩溃根源

对 Llama-2-7B（32 层、32 KV Head、$d=128$、FP16），单个序列的 KV Cache 为每 Token $0.5\text{ MB}$；当 $\text{BS}=4, N=32\text{K}$ 时，总 KV Cache 高达 $0.5\text{ MB} \times 4 \times 32768 = \mathbf{64\text{ GB}}$，是模型权重的 4.5 倍。

为何简单的滚动窗口（保留最近 $L$ 个 Token）一旦逐出前 4 个初始 Token 就会使困惑度从 $5.4$ 瞬间暴涨至 **5158**？从 Softmax 公式可直接看出端倪：

$$
\alpha_{t, j} = \frac{e^{s_{t, j}}}{\sum_{k \in \mathcal{C}_t} e^{s_{t, k}}}, \qquad \sum_{j \in \mathcal{C}_t} \alpha_{t, j} = 1
$$

在因果预训练期间，许多注意力头在遇到“当前无需关注上下文”的词元时，学会了将巨大的正 Logit 倾倒在**全局始终可见的初始位置 $k \in \{0, 1, 2, 3\}$**上（形成巨大的分母基准 $Z_{\text{sink}} = \sum_{k=0}^{3} e^{s_{t, k}}$），从而把其余普通 Token 的权重压低到接近 0。一旦滚动窗口将初始 Token 逐出缓存 $\mathcal{C}_t$，分母突然失去主导项 $Z_{\text{sink}}$，剩余普通 Token 的注意力权重被迫重新归一化至和为 1，导致下游 FFN 激活分布发生剧烈偏移、模型彻底崩溃！

### 5.2 StreamingLLM 关键实现：RoPE 缓存位置重分配

保留 4 个 Attention Sink Token 只是成功了一半，另一半同样致命的细节是 **RoPE 位置编码赋值**：

<div markdown="1" class="formula-card">
<p class="box-label">工程关键 · RoPE 必须在“缓存内连续位置”施加</p>

假设当前缓存容量 $L = 8$（前 4 个为 Sink，后 4 个为滚动窗口），正在生成原始序列的第 100,000 个 Token：
- **错误做法**：保留原始位置 `[0, 1, 2, 3, 99996, 99997, 99998, 99999]`。Query 与 Sink 之间的相对距离高达 $99999$，远超预训练 RoPE 窗口（如 4096），点积旋转角完全落入分布外（OOD），模型立刻失真。
- **StreamingLLM 做法**：缓存未施加 RoPE 的 Key（或在线旋转修正），每次注意力计算统一赋予**缓存内连续位置索引 `[0, 1, 2, 3, 4, 5, 6, 7]`**！这样相对距离始终被锁死在 $[0, L-1]$ 以内，不仅使 PPL 稳定维持在 **5.40**（可连续流式生成 **400 万 Token**），相比每步重算窗口的基线更带来 **22.2× 加速**。

</div>

更进一步，在预训练时加入 1 个专用可学习 Sink Token（乃至 **OpenAI GPT-OSS** 为每个注意力头单独配置 1 个可学习 Sink 参数），可以从架构源头满足 Softmax 的“零关注出口”，既减少所需 Sink 数量，又能抑制离群值、提升收敛稳定性与低比特量化友好度。

---

## 本章核心收束与自测思考题

<div markdown="1" class="takeaway">
**四讲脉络一线贯通**：FlashAttention 用 **Tiling + Online Softmax** 把注意力从 HBM 带宽瓶颈解放出来；**LSE 归约代数**把单 SM 内的分块技巧无缝推广到多卡（Ring/Striped Attention）与长 KV 解码（Flash-Decoding）；**FlashAttention-3** 则进一步向微架构深水区推进，用异步 WGMMA/TMA、Ping-Pong 屏障与 FP8 非相干处理填平 Tensor Core 与 SFU 之间的周期鸿沟；而 **StreamingLLM** 提醒我们，除了压榨算子速度，深刻理解 Softmax 归一化带来的 **Attention Sinks** 结构特性，才能在有限显存内实现稳定的超长流式部署。
</div>

{% details 思考题 1：为什么在 `flash_attention.cu` 中把 `m_i` 初始化为 `1e-30f` 是隐藏 Bug？如果全行注意力分数均为负数会发生什么？ %}
**解析**：
在在线 Softmax 更新 `if (m < S[row][jj]) m = S[row][jj]` 中，若某一行（例如施加了较大负偏置或高度负相关的 Query–Key）所有分数都满足 $S_{ij} < 0$（例如都在 $[-5, -1]$ 之间），初始值 `1e-30f > 0` 将始终大于所有真实的 $S_{ij}$，导致整轮循环结束后 `m_i` 仍错误地保持为 `1e-30f`（而非真实最大值 $-1$）。
虽然在纯数学上偏移量 $m$ 取任意有限常数都不会改变比值 $\frac{e^{S_{ij}-m}}{\sum_k e^{S_{ik}-m}}$（因此 $O_i$ 只要未下溢仍近似正确），但一旦所有分数都是极大负数（如 $-100$，或 Causal Mask 导致的 $-\infty$），`exp(S - 1e-30f)` 会全部下溢为 `0.0f`，导致 `l_i = 0.0f` 并产生 `0/0 = NaN`！正确初始化必须为 `-INFINITY`（或 `-FLT_MAX`）。
{% enddetails %}

{% details 思考题 2：在 Ring Attention 4 卡因果掩码训练中，标准连续切分相比 Striped Attention 浪费了多少比例的算力？ %}
**解析**：
在 4 卡（GPU 0, 1, 2, 3）标准连续切分下，整个因果注意力矩阵是一个 $4 \times 4$ 的块下三角结构：
- GPU 0（负责第 0 行块）只需算 **0.5 个满块**（对角线因果块）；
- GPU 1 需算 **1.5 个满块**；
- GPU 2 需算 **2.5 个满块**；
- GPU 3 需算 **3.5 个满块**。

由于环形通信每轮同步推进，总时间由最慢的 GPU 3（3.5 块）决定，而 4 卡总有效工作量仅为 $0.5 + 1.5 + 2.5 + 3.5 = 8$ 块（均摊每卡仅 2 块）。因此标准连续切分的跨卡计算效率仅为 $\frac{2.0}{3.5} \approx \mathbf{57.1\%}$，超过 **42.8%** 的 GPU 算力在等待同步中白白空转！Striped Attention 通过步长 4 交错分配 Token，使每张卡在所有轮次的计算量几乎均等（接近 2.0 块），将并行效率拉回近 100%。
{% enddetails %}

{% details 思考题 3：在 H100 上运行 FlashAttention-3 的 FP8 模式时，为什么仅靠 `setmaxnreg` 扩大 Consumer 寄存器仍不够，还必须在 Producer 里对 $V$ 做片上转置与行置换？ %}
**解析**：
这里涉及 Hopper Tensor Core 的两个硬性指令约束：
1. **SMEM 操作数连续维约束**：FP8 WGMMA 要求共享内存矩阵沿归约维度（$k$-major）内存连续。`gemm1` 计算 $P \cdot V$ 时归约维是序列维 $N$，但标准 `BSHD` 存储的 $V$ 沿头维度 $d$ 连续，且 TMA 硬件仅支持同连续维拷贝，无法完成转置。因此必须由空闲的 Producer Warpgroup 在片上用 `LDSM`/`STSM` + `PRMT` 完成 $V$ 转置，避免占用 Consumer 的计算周期。
2. **寄存器布局错配约束**：`gemm0` 输出的 FP32 累加器寄存器映射与 `gemm1` 所需的 FP8 Operand A 寄存器映射不同。如果直接在 Consumer 里重排，需要大量昂贵的跨线程 Warp Shuffle 指令；FA3 在 Producer 转置 $V$ 时顺便按匹配的**行置换**写出 $V$，利用乘法求和的置换不变性 $\sum_k P_{ik} V_{kj} = \sum_k P_{i, \pi(k)} V_{\pi(k), j}$，让 Consumer 仅靠极低成本的线程内字节置换即可直接喂给 `gemm1`！
{% enddetails %}

{% details 思考题 4：StreamingLLM 能否解决“长文档大海捞针（Needle-in-a-Haystack）”任务？为什么？ %}
**解析**：
**不能**。正如 Lecture 72（Slide 23）明确指出的 **“Non-stop chatting $\neq$ Infinite context”**，StreamingLLM 的 KV Cache 仅保留最开头的 4 个 Attention Sink Token 以及最近的 $L - 4$ 个滚动窗口 Token，中间所有历史 Token 均已被永久逐出缓存。如果“针（Needle）”落在已被逐出的历史区间内，当前 Query 根本无法关注到它。StreamingLLM 解决的是**无限时长流式生成的数值不崩溃与 $O(1)$ 显存占用**，而非无限历史记忆检索；要解决长程检索需结合 KV 重要性驱逐（如 H2O/SnapKV）、分层内存或 RAG 检索增强。
{% enddetails %}
