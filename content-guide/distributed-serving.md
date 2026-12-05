---
title: 多卡通信（NCCL/Iris）与推理/系统优化（交互精学版）
---

本精学指南从**通信代价建模、推理流水线重叠、模块化稀疏扩展、细粒度计算通信融合**四个系统工程维度，逐层推导 GPU MODE 第 17、35、71、78 讲背后的数学公式与微架构机制。

<div class="guide-hero-grid">
  <div markdown="1" class="guide-card accent-blue">
    <div class="guide-card-title">L17 · NCCL 与 DDP 通信建模</div>
    <p>推导 Ring 与 Tree AllReduce 的带宽与延迟模型，拆解 DDP 梯度分桶及 NCCL Simple / LL / LL128 同步协议。</p>
  </div>
  <div markdown="1" class="guide-card accent-green">
    <div class="guide-card-title">L35 · SGLang 全栈推理加速</div>
    <p>解剖 Zero-Overhead CPU-GPU 重叠流水线、Future Tokens、FlashInfer Stream-K 与 TurboMind LDSM 权重打包。</p>
  </div>
  <div markdown="1" class="guide-card accent-amber">
    <div class="guide-card-title">L71 · FlexOlmo 模块化 MoE</div>
    <p>分析数据隔离约束下的冻结基座协同训练、非参数化路由向量拼接与零重训 Opt-out 的系统权衡。</p>
  </div>
  <div markdown="1" class="guide-card accent-red">
    <div class="guide-card-title">L78 · Iris 对称堆与 Tile 融合</div>
    <p>对比批量同步 NCCL 与 GPU 主动 RMA，推导 Tile 级融合关键路径收益及 <code>.wt</code> / <code>release-acquire</code> 缓存一致性。</p>
  </div>
</div>

---

## 模块一：集合通信性能建模——Ring 与 Tree AllReduce 推导（L17）

分布式训练与张量并行推理的扩展效率，直接取决于集合通信（Collective Communication）在**互联带宽**与**固定启动延迟**之间的平衡。

### <span class="step-badge">Step 1</span> 建立 Hockney $\alpha\text{-}\beta$ 通信代价模型

设通信组包含 $P$ 张 GPU，每张卡的输入张量总字节数为 $M$（Bytes），单向点对点物理链路有效带宽为 $B$（Bytes/s，如 NVLink 或 InfiniBand），单次跨卡消息传输与同步的固定启动延迟为 $\alpha$（秒）。则传输一次大小为 $m$ 字节消息的耗时建模为：

$$T_{\text{p2p}}(m) = \alpha + \frac{m}{B}$$

对于任意集合通信，分析其性能都归结为两个核心量：**每张卡收发的总通信字节数**（决定大消息上限）与**串行依赖步数（Hops）**（决定小消息下限）。

### <span class="step-badge">Step 2</span> 推导 Ring AllReduce 的通信量、延迟与 BusBW

Ring AllReduce 将每个 Rank 上大小为 $M$ 的缓冲区切分为 $P$ 个等大 Chunk，每块大小为 $M/P$，沿单向逻辑环（Rank $r \to (r+1)\bmod P$）执行两个完全对称的阶段：

<div markdown="1" class="formula-card">
<p class="box-label">推导 · Ring AllReduce（ReduceScatter + AllGather）</p>

1. **阶段一：ReduceScatter（$P-1$ 步）**
   每一步中，每个 Rank 同时向右侧邻居发送 1 个大小为 $M/P$ 的 Chunk，并接收左侧邻居发来的 1 个 Chunk 与本地对应分片做规约。经历 $P-1$ 步后，每个 Rank 恰好持有 1 个包含全部 $P$ 张卡完整规约结果的 Chunk。
   单阶段耗时：

   $$T_{\text{RS}} = (P-1)\left(\alpha + \frac{M}{P \cdot B}\right)$$

2. **阶段二：AllGather（$P-1$ 步）**
   每个 Rank 将自己拥有的那 1 个已归约完整 Chunk 沿环依次向下游转发覆盖。再经历 $P-1$ 步后，每张卡集齐全部 $P$ 个完整 Chunk。
   单阶段耗时：

   $$T_{\text{AG}} = (P-1)\left(\alpha + \frac{M}{P \cdot B}\right)$$

3. **Ring AllReduce 总耗时**：

   $$T_{\text{ring}}(M, P) = T_{\text{RS}} + T_{\text{AG}} = 2\frac{P-1}{P}\frac{M}{B} + 2(P-1)\alpha$$

4. **Algorithm Bandwidth（`algbw`）与 Bus Bandwidth（`busbw`）换算**：
   `nccl-tests` 将算法带宽定义为 $\text{algbw} = M / T$。由于 Ring AllReduce 每卡实际流经物理链路的字节数是 $2\frac{P-1}{P} M$，因此衡量硬件链路利用率的**总线带宽**为：

   $$\text{busbw} = 2\frac{P-1}{P} \cdot \text{algbw} = 2\frac{P-1}{P} \cdot \frac{M}{T}$$

</div>

从带宽项 $2\frac{P-1}{P}\frac{M}{B}$ 可见：当 $P \to \infty$ 时，系数 $2\frac{P-1}{P} \to 2$，每张卡的传输量趋近于**与卡数 $P$ 无关的理论下界 $2M$**（带宽最优）。但延迟项 $2(P-1)\alpha$ 随卡数 $P$ **线性恶化**——在千卡集群上，$2(P-1)$ 步串行延迟将彻底拖垮中小张量通信。

### <span class="step-badge">Step 3</span> Tree 与 Double Binary Tree AllReduce 及临界消息大小 $M^*$

为了将延迟从 $O(P)$ 压缩至 $O(\log_2 P)$，Tree AllReduce 改为先自底向上执行 **Reduce**，再自顶向下执行 **Broadcast**。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>朴素单二叉树（Single Binary Tree）</h4>
    <p>总树高为 $\log_2 P$。若将整块消息 $M$ 逐层转发（无流水线），每层传输耗时 $\alpha + M/B$，上行 + 下行总计 $2\log_2 P$ 步：</p>
    $$T_{\text{tree}}^{\text{naive}} = 2\frac{M}{B}\log_2 P + 2\alpha \log_2 P$$
    <p>缺陷：半数节点（叶子）在上行时只发不收，且中间节点带宽受限、无法打满双向链路。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>双二叉树（Double Binary Trees，NCCL 2.4+）</h4>
    <p>同时构建两棵互补二叉树，使任意内部节点在树 A 中作内部节点、在树 B 中作叶子，把 $M$ 拆半并行注入两棵树并做块级流水线：</p>
    $$T_{\text{DBT}}(M, P) \approx 2\frac{M}{B} + 2\alpha\log_2 P$$
    <p>结果：在大消息下恢复与 Ring 相当的 $2M/B$ 带宽项，同时保持 $O(\log_2 P)$ 的对数延迟！</p>
  </div>
</div>

<div markdown="1" class="formula-card">
<p class="box-label">临界点推导 · 何时从 Tree 切换至 Ring？</p>

对比未完全流水线化的 Tree 与 Ring（或对比两者在链路利用率系数 $c_{\text{tree}} > 2\frac{P-1}{P}$ 下的差异）：令 $T_{\text{ring}}(M^*, P) = T_{\text{tree}}^{\text{naive}}(M^*, P)$，解出拐点消息大小 $M^*$：

$$2\left(\log_2 P - \frac{P-1}{P}\right)\frac{M^*}{B} = 2\left((P-1) - \log_2 P\right)\alpha$$

$$M^* = \frac{(P-1) - \log_2 P}{\log_2 P - \frac{P-1}{P}} \cdot \alpha B$$

- 当消息体积 $M < M^*$（如小层梯度、Decode 阶段张量并行 AllReduce）时，延迟项主导，**Tree AllReduce** 胜出；
- 当消息体积 $M > M^*$（如大 Bucket DDP 梯度同步）且 $P$ 中等时，带宽项主导，**Ring AllReduce** 凭借更简单的无分叉访存与 $2\frac{P-1}{P}$ 因子更易逼近硬件峰值。

</div>

### <span class="step-badge">Step 4</span> DDP 梯度分桶与 NCCL 三类底层协议微架构

在 PyTorch DDP 中，反向计算流与 NCCL 通信流通过**独立 CUDA Stream** 并发。设模型反向计算耗时 $T_{\text{bwd}}$，梯度总量为 $M_{\text{grad}}$，按 `bucket_cap_mb` 划分为 $K$ 个桶：
- **桶太小（$K$ 过大）**：触发过多 `AllReduce` 启动，落入延迟受限区（$2(P-1)\alpha$ 被放大 $K$ 倍）；
- **桶太大（$K$ 过小）**：最后一个桶必须等待大量浅层梯度全部算完才启动，导致反向末段无法与通信重叠，暴露出尾部气泡。

进入 NCCL 核函数内部后，每条 **Channel（对应一个 GPU CTA/Thread Block）** 执行 `prims.send` / `prims.recvReduceSend` 等原语，并通过三种硬件同步协议控制延迟与带宽的折中：

<div markdown="1" class="intuition-box">
<p class="box-label">微架构解析 · 为什么 LL 只有 50% 带宽而 LL128 能达到 93.75%？</p>

在 GPU 弱内存序下，若发送端先写数据块、再写标志位（**Simple 协议**），硬件必须插入跨卡 `membar.sys` / 刷新写缓冲，确保所有数据行在标志位可见前落盘，引入微秒级同步延迟。

- **LL（Low Latency）**：利用 PCIe/NVLink 上 **8 字节写天然原子（无撕裂）** 的硬件特性，将 **4B 数据 + 4B 标志位** 打包为单个 8B 原子写。接收端只需轮询该 8B 字的高 4B 标志位——一旦匹配，低 4B 数据必然已在同一事务中到达，**零内存屏障**！代价是标志位占去 50% 负载带宽。
- **LL128**：在支持 **128 字节原子缓存行传输** 的 NVLink 互联上，将打包粒度扩大为 **120B 数据 + 8B 标志位**，把协议有效载荷比从 $4/8 = 50\%$ 跃升至 $120/128 = 93.75\%$，兼顾极低延迟与近峰值带宽。

</div>

| 协议 | 原子传输粒度 | 数据 / 标志位占比 | 理论带宽效率 | 延迟等级 |
| :--- | :--- | :--- | :--- | :--- |
| **Simple** | 整块 Buffer（如数十 KiB–MiB） | 独立 Fence + Head/Tail 标志 | ~100% | 较高（大消息最优） |
| **LL** | 8 Bytes | 4B Data + 4B Flag | 50.0% | 极低（小消息、PCIe/IB） |
| **LL128** | 128 Bytes | 120B Data + 8B Flag | 93.75% | 极低（NVLink 中小消息） |

{% details 思考题 1：计算 Ring 与 Tree AllReduce 的临界消息大小，以及 DDP 通信掩盖条件 %}
**题目**：某集群有 $P = 64$ 张 GPU，单向链路有效带宽 $B = 50\text{ GB/s}$，单跳延迟 $\alpha = 5\ \mu\text{s}$。
1. 分别估算 $M = 1\text{ MB}$ 与 $M = 256\text{ MB}$ 时，Ring AllReduce 与朴素单二叉树 AllReduce（$T_{\text{tree}}^{\text{naive}}$）的耗时；
2. 解释为什么在大模型 DDP 中开启 `bucket_cap_mb=25`（且采用独立 CUDA Stream）比“等全部反向结束后做一次整模型 AllReduce”更快？

**解答**：
1. 带宽延迟积 $\alpha B = 5\times 10^{-6}\text{ s} \times 50\times 10^9\text{ B/s} = 2.5\times 10^5\text{ B} \approx 0.25\text{ MB}$，且 $\log_2 64 = 6$，$\frac{P-1}{P} = \frac{63}{64} \approx 0.984$：
   - 当 $M = 1\text{ MB}$：
     - Ring：$2(0.984)\frac{1\text{ MB}}{50\text{ GB/s}} + 2(63)(5\ \mu\text{s}) \approx 39.4\ \mu\text{s} + 630\ \mu\text{s} = 669.4\ \mu\text{s}$（延迟占 94%！）；
     - 朴素 Tree：$2(6)\frac{1\text{ MB}}{50\text{ GB/s}} + 2(6)(5\ \mu\text{s}) = 240\ \mu\text{s} + 60\ \mu\text{s} = 300\ \mu\text{s}$（快 $2.2\times$）。
   - 当 $M = 256\text{ MB}$：
     - Ring：$2(0.984)\frac{256\text{ MB}}{50\text{ GB/s}} + 0.63\text{ ms} \approx 10.08 + 0.63 = 10.71\text{ ms}$；
     - 朴素 Tree：$2(6)\frac{256\text{ MB}}{50\text{ GB/s}} + 0.06\text{ ms} = 61.44 + 0.06 = 61.50\text{ ms}$（Ring 快 $5.7\times$；若用双二叉树则为 $10.24 + 0.06 = 10.30\text{ ms}$）。
2. 若整模型反向结束后才通信，总耗时为完全串行的 $T_{\text{bwd}} + T_{\text{comm}}$；分桶后，前 $K-1$ 个桶的 `AllReduce` 在通信 Stream 上与浅层反向 GEMM 并行执行，只要通信时间不超过剩余反向计算时间，暴露在关键路径上的仅剩最后一个桶的通信耗时 $T_{\text{comm}}(M_{\text{last}})$，整体逼近 $\max(T_{\text{bwd}}, T_{\text{comm}})$。
{% enddetails %}

---

## 模块二：LLM 推理引擎系统优化——CPU-GPU 重叠流水线与量化算子（L35）

现代 LLM 推理（尤其在 Decode 阶段或中小 Batch 服务场景）往往并非被 GPU 算力卡死，而是卡在**主机端 Python 调度延迟、不均衡的注意力负载以及低比特权重的访存对齐开销**上。

### <span class="step-badge">Step 1</span> CPU-GPU 重叠调度流水线拆解与吞吐极限推导

在常规同步推理循环中，CPU 必须调用 `cudaStreamSynchronize` 拉回第 $t$ 步的采样结果 Token ID，才能判断请求是否到达 `EOS` 并组装第 $t+1$ 步的输入与 KV 索引。设单步 CPU 调度与元数据准备耗时为 $T_{\text{cpu}}$，GPU 前向执行耗时为 $T_{\text{gpu}}$：

<div markdown="1" class="formula-card">
<p class="box-label">推导 · 同步调度 vs Zero-Overhead 重叠调度</p>

- **传统同步调度（非重叠）**：CPU 与 GPU 严格串行，单 Decode Step 耗时为：

  $$T_{\text{step}}^{\text{sync}} = T_{\text{cpu}} + T_{\text{gpu}}$$

  当采用 CUDA Graph 将单步 GPU 耗时压低至 $T_{\text{gpu}} \approx 3\text{ ms}$、而 Python 调度耗时同样为 $T_{\text{cpu}} \approx 3\text{ ms}$ 时，GPU 有一半时间处于完全空转（即讲义指出未优化引擎有 **>50% 时间浪费在 CPU 调度**）。

- **SGLang Zero-Overhead 重叠调度（`--enable-overlap`）**：CPU 在发射完第 $t$ 步 CUDA Graph 后不阻塞等待，立即利用 GPU 执行第 $t$ 步的窗口准备并异步入队第 $t+1$ 步：

  $$T_{\text{step}}^{\text{overlap}} = \max(T_{\text{cpu}},\; T_{\text{gpu}})$$

- **稳态理论加速比**：

  $$S = \frac{T_{\text{cpu}} + T_{\text{gpu}}}{\max(T_{\text{cpu}},\; T_{\text{gpu}})} = 1 + \frac{\min(T_{\text{cpu}},\; T_{\text{gpu}})}{\max(T_{\text{cpu}},\; T_{\text{gpu}})} \in [1,\; 2]$$

- **延迟 1 步 EOS 检查的额外算力代价**：若平均单请求输出长度为 $L_{\text{out}}$ Tokens，延迟 1 步结束检查最多导致多解码 1 个被丢弃的 Token，相对计算开销仅为：

  $$\Delta_{\text{cost}} = \frac{1}{L_{\text{out}}}$$

  对于 $L_{\text{out}} = 200$ 的典型生成，额外开销仅 $0.5\%$，却彻底打通了全流水线重叠！

</div>

为了在不破坏代码复用性的前提下解决第 $t+1$ 步启动时第 $t$ 步输出 Token 尚不可见的数据依赖，SGLang 引入了 **Future Tokens** 流水线：

```text
时间轴 ──────────────────────────────────────────────────────────────────────►
[同步模式]
CPU: [Sched t]─────────[Sync & EOS]──[Sched t+1]─────────[Sync & EOS]──
GPU:          [Fwd t]                           [Fwd t+1]
     ▲ GPU 气泡 (~50% 空转)

[SGLang Overlap 模式 (--enable-overlap + Future Tokens)]
CPU: [Sched t][Sched t+1 (写Future占位)]   [检查 t 的EOS][Sched t+2]...
GPU:          [Fwd t -> 写入槽位t][Resolve Future -> Fwd t+1][Resolve -> Fwd t+2]
     ▲ CPU 调度完全隐藏在 GPU 执行窗口内，零气泡连续流转
```

### <span class="step-badge">Step 2</span> 推理全栈四大系统级优化协同机制

除了 CPU 重叠调度，SGLang 在推理栈的其余关键层级还协同解决了前缀重复计算、结构化输出阻塞、长尾序列负载不均与 MoE 显存冗余问题：

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>RadixAttention & Compressed FSM</h4>
    <p><strong>RadixAttention</strong> 用基数树 + LRU 维护跨请求的共享 KV Cache 前缀，将多轮对话与树状搜索的重复 Prefill 降为零；<strong>Compressed FSM</strong>（及 xgrammar/outlines）将确定性语法转移边压缩，一次前向跳过多个固定结构 Token，消除受限解码的逐字采样开销。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>CUDA Graph Capture & Padding</h4>
    <p>针对 Decode 阶段大量微内核的 Launch Bound 问题，按离散 Batch Size 桶预捕获完整 Decode 图；运行时将实际 Batch 向上 <strong>Padding</strong> 至最近捕获桶直接 Replay，把单步主机发射压缩至一次极短的 <code>cudaGraphLaunch</code>，同时为 Overlap CPU 调度腾出充裕空闲周期。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>FlashInfer JIT / FA3 Paged / Stream-K</h4>
    <p>通过类 FlexAttention 的 <strong>JIT 模板</strong>生成变体特化核，将 Hopper <strong>FA3</strong> 扩展至 Paged KV Cache；并引入 <strong>Stream-K 调度器</strong>，按所有请求的实际 Q/KV 长度全局均分工作量到所有 SM，消除 ShareGPT 等长尾分布下的 SM 空闲（Wave Quantization）。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>DP Attention + EP（DeepSeek MLA/MoE）</h4>
    <p>对于低秩压缩 KV 的 MLA 架构，传统 TP 会在各卡重复保存同一份 KV Cache；改用 <strong>DP Attention</strong> 让每卡独立服务不同 Batch 的注意力计算（零 KV 冗余、提升 Batch 吞吐），再经 <code>All-to-All</code> 进入 <strong>Expert Parallelism</strong> 执行高算术强度的 MoE 分组 GEMM。</p>
  </div>
</div>

### <span class="step-badge">Step 3</span> TurboMind 离线权重打包与 Decode 算术强度推导

在自回归 Decode 阶段（Batch Size $B$ 较小），线性层 $Y = X W^\top$（$X \in \mathbb{R}^{B \times K}, W \in \mathbb{R}^{N \times K}$）是典型的**显存带宽受限（Memory-Bound）**算子。

<div markdown="1" class="formula-card">
<p class="box-label">推导 · W4A16 权重量化的算术强度增益与 LDSM 布局对齐</p>

1. **算术强度提升**：忽略极小的输入激活 $X$（$B \ll N$），标准 FP16（2 Bytes/param）与 W4A16（含 `group_size=128` 缩放因子与零点，实际约 $4.25\text{ bits} \approx 0.531\text{ Bytes/param}$）的算术强度对比为：

   $$\text{AI}_{\text{FP16}} \approx \frac{2 B N K}{2 N K} = B \text{ FLOP/B}, \qquad \text{AI}_{\text{W4A16}} \approx \frac{2 B N K}{0.531 N K} \approx 3.76 B \text{ FLOP/B}$$

   在内存受限区，将权重位宽压缩至 4.25 bits 理论上带来近 **$3.76\times$ 的带宽等效加速**——前提是运行时**反量化与寄存器重排开销不能抵消带宽收益**。

2. **TurboMind 离线 `LDSM` 逆向打包坐标映射**：
   标准 FP16 Tensor Core 管线依赖 `ldmatrix`（`LDSM`）将 SMEM 数据按 MMA 片段布局搬入寄存器。TurboMind 在离线阶段将 4-bit 权重扩展为 16-bit、原样跑一遍 `GMEM -> SMEM -> LDSM -> RMEM`，再在寄存器中把 16-bit 反扩展压回 4-bit 并由各 Warp 写回 GMEM。
   对于 `mma.m16n8k16` 操作数 A，一个 $32 \times 32$ 权重块被切分为 $2 \times 2$ 个 $16 \times 16$ 跨步切片，每个切片打包为连续的 $32 \times 8$ 块，打包后的 2D 形状为 $(2,\; 2 \times 32 \times 8) = (2,\; 512)$，坐标映射满足：

   $$(m, n) \longmapsto \left(\left\lfloor \frac{m}{16} \right\rfloor,\; n \times 16\right)$$

   推理时加载打包权重无需任何 SMEM Swizzling、零 Bank Conflict、极大缓解寄存器压力，因此在 A100 / RTX 4090 上实现了“在全部 32 种主流 LLM 形状上绝不慢于 `cublasGemmEx FP16×FP16`”。

</div>

{% details 思考题 2：在 SGLang 重叠调度器中，如果一个请求的实际生成长度恰好为 1 个 Token，延迟 EOS 检查与 Future Tokens 分别如何工作？ %}
**解答**：
1. 在第 $t$ 步启动后，CPU 尚未收到第 $t$ 步的采样结果，于是乐观假设该请求未结束，立即组装第 $t+1$ 步的 Batch：将该请求的第 $t+1$ 步输入 Token 指向第 $t$ 步输出槽位的 **Future Token 虚拟索引**，并异步发射第 $t+1$ 步的 CUDA Graph。
2. 在 GPU 上，第 $t$ 步采样完成后写出 `EOS` 到输出槽位 $t$；紧接着同一 GPU 流上的轻量 `Resolve` 核把 Future 索引替换为槽位 $t$ 的真实值（`EOS`），并执行第 $t+1$ 步前向（多算了这 1 个无效 Token）。
3. 与此同时，CPU 收到第 $t$ 步异步拷贝回主机的 Token ID，检测到 `EOS`，于是在规划第 $t+2$ 步时将该请求移出活跃队列、释放其 KV Cache 槽位（并向用户只返回第 $t$ 步之前的内容，丢弃第 $t+1$ 步的冗余结果）。整个过程无需在第 $t$ 与 $t+1$ 步之间插入任何 CPU-GPU 阻塞同步。
{% enddetails %}

---

## 模块三：数据隔离下的模块化 MoE——FlexOlmo 路由代数与系统权衡（L71）

与 SGLang 聚焦推理延迟不同，FlexOlmo 面向的是**多主体私有数据无法集中汇聚**这一现实系统约束，将 MoE 重新定义为“可插拔的数据贡献单元”。

### <span class="step-badge">Step 1</span> 为什么必须冻结 Public 专家？（协同训练机理）

若各数据方直接独立微调完整稠密模型再做 **Model Soup** 权重平均，由于不同私有领域（如代码、新闻、数学论文）的数据分布互不相交，各模型会落入损失曲面上彼此隔离的局部盆地，线性插值参数会破坏特征对齐；而标准 MoE 合并（**BTX**）虽能保留独立 FFN，却必须在合并后**集中访问全部私有数据**以重新训练路由器。

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>阶段一：公开基座预训练</h4>
    <p>仅用公开数据（1T Tokens）训练共享的 <code>Norm + MHA</code> 主干与公共专家 $E_{\text{pub}}$，建立全局统一的隐空间坐标系。</p>
  </div>
  <div markdown="1" class="compare-card">
    <h4>阶段二：各数据方隔离 2-专家续训</h4>
    <p>每个数据方 $i$ 在本地构造 2-专家 MoE <code>{E_pub (冻结), E_i (可训)}</code>，同时冻结共享 MHA。每个 Token 动态分配权重给 $E_{\text{pub}}$ 和 $E_i$，迫使 $E_i$ 专攻本域增量知识并与冻结的 $E_{\text{pub}}$ 输出空间严格对齐。</p>
  </div>
</div>

### <span class="step-badge">Step 2</span> 非参数化路由器拼接与零重训 Opt-out 数学表达

<div markdown="1" class="formula-card">
<p class="box-label">推导 · 路由矩阵的列向量解耦与动态增删</p>

标准 MoE 路由器通过 $W_R \in \mathbb{R}^{h \times (N+1)}$ 计算每个 Token 隐状态 $x \in \mathbb{R}^h$ 对全部专家的打分。FlexOlmo 将 $W_R$ 分解为彼此独立训练的列向量集合：

$$W_R = \begin{bmatrix} r_{\text{pub}} & r_1 & r_2 & \cdots & r_N \end{bmatrix} \in \mathbb{R}^{h \times (N+1)}$$

- **独立训练期（数据方 $i$）**：仅涉及 2 列子矩阵 $[r_{\text{pub}},\; r_i]$，输出为：

  $$y_{\text{train}}^{(i)} = g_{\text{pub}}(x)\, E_{\text{pub}}(x) + g_i(x)\, E_i(x), \qquad [g_{\text{pub}}, g_i] = \text{softmax}\!\left(x^\top [r_{\text{pub}}, r_i]\right)$$

- **零重训合并期（推理部署）**：直接横向拼接全部独立训练出的路由向量与专家权重，按 Top-$k$ 路由计算：

  $$s = x^\top \begin{bmatrix} r_{\text{pub}} & r_1 & \cdots & r_N \end{bmatrix}, \qquad y = \sum_{j \in \text{Top-}k(s)} \text{softmax}_j(s)\, E_j(x)$$

- **精确 Opt-out（移除数据方 $k$）**：从矩阵 $W_R$ 删除列向量 $r_k$ 并卸载专家 $E_k$ 即可：

  $$W_R^{\setminus k} = \begin{bmatrix} r_{\text{pub}} & r_1 & \cdots & r_{k-1} & r_{k+1} & \cdots & r_N \end{bmatrix}$$

  因为其余专家均锚定在同一冻结基座 $(MHA, E_{\text{pub}})$ 上且彼此未做耦合联合微调，剔除 News 专家后对其余 6 个领域的评测几乎无负迁移影响。

</div>

### <span class="step-badge">Step 3</span> 解耦 MoE 的训练与推理系统权衡

<div markdown="1" class="intuition-box">
<p class="box-label">系统视角 · FlexOlmo 带来了哪些底层硬件收益与代价？</p>

1. **训练通信量降至零**：不同机构无需搭建跨数据中心的高带宽 RDMA 集群同步梯度，每个数据方只需用小规模算力独立完成 50B Tokens 的单专家续训（在 7B 基座上即获得相对纯公开模型 **+41%** 的增益，逼近完全集中联合训练的 **90%**）。
2. **KV Cache 显存不随专家数 $N$ 膨胀**：与多模型集成（Ensembling）导致 KV Cache 和推理 FLOPs 同步扩大 $N$ 倍不同，FlexOlmo 的所有专家**共享同一套冻结的 MHA 权重**，因此推理时的 KV Cache 容量与单个 7B 稠密模型完全一致！
3. **权重显存与 Expert Parallelism（EP）压力**：随着接入数据方 $N$ 增大，静态 FFN 权重总体积按 $O(N)$ 线性增长；单卡放不下时，可无缝映射到标准 MoE 的 **Expert Parallelism** 或结合低频领域专家的 Host DRAM 异步换入（Offloading）。

</div>

{% details 思考题 3：对比 Ensembling（$N$ 个独立 7B 模型）与 FlexOlmo（1 个公开专家 + $N$ 个领域专家，Top-2 路由），分析推理时的 KV Cache、总参数显存与单 Token 活跃 FLOPs 差异 %}
**解答**：
设单个 7B 稠密模型中，MHA 参数占比约 $1/3$，FFN 参数占比约 $2/3$，单模型 KV Cache 占用为 $V_{\text{KV}}$，单模型前向计算量为 $F$：
- **Ensembling（$N+1$ 个独立模型）**：
  - KV Cache：$(N+1) V_{\text{KV}}$（随 $N$ 线性爆炸，严重挤占 Batch Size）；
  - 总参数显存：$(N+1) \cdot 7\text{B}$；
  - 单 Token 活跃 FLOPs：$(N+1) F$（随 $N$ 线性增长）。
- **FlexOlmo（共享冻结 MHA + $N+1$ 个 FFN 专家 + Top-2 路由）**：
  - KV Cache：**恒为 $1 \cdot V_{\text{KV}}$**（完全不随 $N$ 增长）；
  - 总参数显存：$\frac{1}{3}\cdot 7\text{B} + (N+1)\cdot \frac{2}{3}\cdot 7\text{B} \approx (0.67N + 1) \cdot 7\text{B}$（比 Ensembling 省约 $1/3$ 显存，且可按 EP 分布到多卡）；
  - 单 Token 活跃 FLOPs：$\frac{1}{3}F + 2 \cdot \frac{2}{3}F \approx 1.67 F$（**常数级，完全不随 $N$ 增长**）。
{% enddetails %}

---

## 模块四：Tile 级计算通信融合——Iris 对称堆与硬件内存一致性（L78）

即便将 NCCL 的 Ring/Tree 与 LL128 协议优化到极致，传统主机侧发起的集合通信仍受限于**“整核计算完成 → Stream 屏障 → 启动通信核 → HBM 读出再发出”**的批量同步（Bulk-Synchronous）枷锁。**Iris** 用仅约 370 行 Python/Triton 代码把对称内存单边通信（RMA）直接带进了 Triton 计算核内部。

### <span class="step-badge">Step 1</span> PGAS 对称堆地址翻译公式

由于操作系统与 GPU 驱动为每个进程分配的虚拟地址基址不同，各 Rank 的对称堆基址 `heap_bases[r]` 互不相等。但因为所有对称张量都通过 `iris.zeros` / `iris.empty` 等集体接口按相同顺序分配，任意张量元素在所有 Rank 堆内的**相对字节偏移 $\Delta$ 严格一致**：

<div markdown="1" class="formula-card">
<p class="box-label">公式 · Iris 跨卡虚拟指针翻译（<code>__translate</code>）</p>

给定本地 Rank $r_{\text{src}}$ 上的指针 `ptr` 以及目标 Rank $r_{\text{dst}}$，远端物理映射虚拟地址为：

$$\Delta = \text{uint64}(\texttt{ptr}) - \texttt{heap\_bases}[r_{\text{src}}]$$

$$\texttt{ptr}_{\text{remote}} = \text{cast}\!\left(\text{int8*}(\texttt{heap\_bases}[r_{\text{dst}}]) + \Delta,\;\; \texttt{ptr.dtype}\right)$$

在支持 P2P 内存映射的节点内互联（AMD xGMI / NVIDIA NVLink）上，GPU CU/SM 对 `ptr_remote` 执行一条普通的 `tl.load` / `tl.store` 或原子指令，硬件访存单元就会直接通过互联总线路由至远端 GPU 的 HBM，**全程零 CPU 介入、零中间 Staging Buffer**。

</div>

### <span class="step-badge">Step 2</span> 批量屏障（NCCL/RCCL）vs Tile 级融合（Iris）关键路径推导

考虑每张 GPU 执行分块 GEMM（共 $N_{\text{tiles}}$ 个输出 Tile），并将每个输出 Tile 通过 All-Scatter 发往其余 $P-1$ 张卡。设单 Tile 计算耗时为 $t_c$，单 Tile 跨卡传输耗时为 $t_m$，核函数启动与 Stream 同步固定开销为 $T_{\text{sync}}$：

<div markdown="1" class="formula-card">
<p class="box-label">推导 · 关键路径耗时与本地 HBM 读写流量对比</p>

1. **批量同步（Bulk-Synchronous，传统 GEMM + NCCL/RCCL）**：
   必须等待全部 $N_{\text{tiles}}$ 算完并写回本地 HBM，越过核间同步屏障后，通信核再从本地 HBM 读出并发送：

   $$T_{\text{bulk}} = N_{\text{tiles}}\, t_c + T_{\text{sync}} + N_{\text{tiles}}\, t_m$$

   - 每个输出 Tile 的**本地 HBM 访存流量**：1 次 GEMM 写 + 1 次 Comm 读 = **$2 \times \text{TileBytes}$**。

2. **Tile 级重叠流水线（Producer-Consumer / Workgroup-Specialized）**：
   第 1 个 Tile 刚计算完就触发通信，此后计算与通信完全并行：

   $$T_{\text{overlap}} = t_c + (N_{\text{tiles}} - 1)\max(t_c,\; t_m) + t_m$$

   当计算与通信均衡（$t_c \approx t_m$）且 $N_{\text{tiles}} \gg 1$ 时，端到端耗时接近 **$T_{\text{bulk}}$ 的一半**，彻底隐藏次要阶段！

3. **单核顺序直推（Fused Sequential，寄存器直发远端）**：
   Workgroup 在寄存器算完累加器 `c = acc.to(...)` 后，直接用 `iris.store` 从寄存器发往远端 HBM，仅需写 1 次本地 HBM：
   - **消除的本地 HBM 流量**：省去通信核从本地 HBM 重读输出 Tile 的 **$1 \times \text{TileBytes}$**（同时彻底消除 $T_{\text{sync}}$ 与自旋锁开销）！

</div>

### <span class="step-badge">Step 3</span> 硬件内存模型：为什么必须同时指定 `.wt`、`release/acquire` 与 `scope`？

在编写 Iris 跨 Workgroup 或跨卡 Producer-Consumer 核函数时，正确性完全依赖于 GPU 的弱一致性缓存架构（非一致 L1 / 分区 L2）：

<div markdown="1" class="intuition-box">
<p class="box-label">微架构一致性剖析 · 三道防线缺一不可</p>

观察讲义中 Producer-Consumer 的核心同步代码：
```python
# Producer (GEMM Workgroup)
tl.store(c_global + global_offset, c, mask=sub_mask, cache_modifier=".wt")
tl.atomic_cas(locks + tile_id, 0, 1, sem="release", scope="gpu")

# Consumer (Comm Workgroup)
while tl.atomic_cas(locks + tile_id, 1, 0, sem="acquire", scope="gpu") == 0:
    pass
iris.put(c_global + global_offset, c_global + global_offset, ...)
```

1. **为什么数据写入必须带 `cache_modifier=".wt"`（Write-Through，写通）？**
   GPU 上不同 CU/SM 的 **L1 Cache 彼此不维护硬件缓存一致性**。若 Producer 使用默认写回（Write-Back），输出 Tile 可能滞留在 Producer 所在 CU 的私有 L1 缓存中；即使锁标志已置 1，另一个 CU 上的 Consumer 读取同一地址时仍会从 L2/HBM 读到**陈旧脏数据**。`.wt` 强制写穿 L1 直达全局共享可见层级（L2/HBM）。
2. **为什么需要 `sem="release"` 与 `sem="acquire"` 配对？**
   防止编译器与硬件乱序发射内存指令——`release` 保证此前的 `tl.store` 在锁变为 `1` 之前对作用域内线程全局可见；`acquire` 保证 Consumer 在观察到锁为 `1` 之后才发出后续的 `iris.put` / `iris.load` 读取数据。
3. **如何正确选择 `scope`（`cta` / `gpu` / `sys` / `world`）？**
   - 同一张 GPU 内不同 Workgroup 间同步（如本卡 GEMM 组与本卡 Comm 组）：使用 `scope="gpu"`（刷新至本卡 L2 即可，开销低）；
   - 跨不同 GPU 的 Producer 与 Consumer 直接信号同步（如 Lecture 78 Slide 25 示例）：必须升级为 `scope="sys"`，强制穿透跨卡 xGMI/NVLink 一致性域；未来跨节点 RDMA 将由 `scope="world"` 统一抽象。

</div>

### <span class="step-badge">Step 4</span> 四种 GEMM + All-Scatter 模式选型决策矩阵

讲义在 6 种不同矩阵尺寸上的实测表明：**不存在通吃所有形状的唯一最优模式**，最优架构取决于矩阵规模 $(M, N, K)$、CU 占用率以及计算/通信耗时比：

| 模式 | 核函数数量 | HBM 往返次数 | 同步开销 | 最优适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Unfused Bulk-Synchronous** | 2（同 Stream） | 2 次（写+读） | 核间 Stream 同步 | 仅作基线；大矩阵通信占比极小时可接受 |
| **Unfused Producer-Consumer** | 2（双 Stream） | 2 次（`.wt`+读） | Tile 级 `gpu` 锁 | 计算与通信均衡、各自需要不同寄存器/SMEM 配置的独立调优核 |
| **Fused Sequential** | 1 | **1 次（寄存器直发）** | **零锁开销** | **中小矩阵 / 延迟敏感场景**（消除 Launch 延迟与本地 HBM 重读） |
| **Fused Workgroup-Specialized** | 1（按 `pid` 切分） | 2 次（`.wt`+读） | Tile 级 `gpu` 锁 | **中大矩阵、Tile 数充足**，专用 Comm CU 持续压榨互联带宽而不干扰 GEMM CU 流水线 |

<div markdown="1" class="takeaway">
**全章系统工程核心清单**：
1. **看消息规模选集合通信**：小消息/大卡数优先 Tree + LL/LL128 压低 $O(\log_2 P)\alpha$；大消息优先 Ring/DBT + Simple 逼近 $2\frac{P-1}{P}M/B$ 峰值，并用独立 CUDA Stream 分桶掩盖。
2. **端到端推理先消灭 CPU 气泡**：利用 CUDA Graph + Zero-Overhead Overlap + Future Tokens 把 $T_{\text{cpu}} + T_{\text{gpu}}$ 压缩到 $\max(T_{\text{cpu}}, T_{\text{gpu}})$，再用 FlashInfer Stream-K 消除长尾 SM 闲置、用 TurboMind 离线 LDSM 打包消除量化重排开销。
3. **数据隔离靠冻结基座 + 路由器解耦**：FlexOlmo 证明 MoE 不仅服务于 FLOPs 稀疏，还可作为独立训练、零重训拼装、自由 Opt-out 且 KV Cache 不膨胀的模块化系统架构。
4. **突破批量同步天花板**：当主机启动延迟与核间 HBM 往返成为瓶颈时，借助 Iris 对称堆在 Triton 核内直接执行 Tile 级 `store`/`put`/原子同步，根据矩阵形状灵活切换 Sequential 与 Workgroup-Specialized 融合范式。
</div>

{% details 思考题 4：在 Iris 的 Fused Workgroup-Specialized 核函数中，如果开发者疏忽导致以下两个错误，分别会发生什么硬件级后果？(a) 删掉了 `cache_modifier=".wt"`；(b) 把 `scope="gpu"` 误写成了 `scope="cta"` %}
**解答**：
- **(a) 删掉 `cache_modifier=".wt"`**：GEMM Workgroup 算出的输出 Tile `c` 会滞留在其所在 CU/SM 的私有 L1 数据缓存中（Write-Back 策略）。尽管紧随其后的 `atomic_cas(..., sem="release", scope="gpu")` 会把锁变量更新到全局可见的 L2/HBM，但如果硬件未强制将私有 L1 脏行刷出至 L2，运行在**另一个 CU/SM** 上的通信 Workgroup 获取锁后执行 `iris.put` 时，将从 L2/HBM 读出未更新的旧内存内容（静默数值错误 / Silent Data Corruption）。
- **(b) 把 `scope="gpu"` 误写为 `scope="cta"`**：`cta` 作用域仅保证**同一个线程块（Workgroup）内部**线程之间的原子操作可见性与内存排序。在 Workgroup-Specialized 模式中，GEMM 组（`pid < GEMM_SMS`）和 Comm 组（`pid >= GEMM_SMS`）属于完全不同的线程块，分布在不同 CU/SM 上；将锁的 `scope` 降级为 `cta` 后，Comm 组的自旋 `atomic_cas` 可能永远读取不到 GEMM 组更新后的锁值（导致 GPU 死锁/挂起 Hang），或者在数据写回对目标 CU 可见之前就错误放行，引发竞态条件。
{% enddetails %}
