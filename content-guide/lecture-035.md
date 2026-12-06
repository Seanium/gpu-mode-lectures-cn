现代大语言模型在线推理的瓶颈早已不再是单一的 GEMM 或 Attention 核函数，而是跨越 **控制面调度（CPU Scheduler）$\to$ 内存与前缀管理（KV Cache / RadixTree）$\to$ 算子微架构（FlashInfer / TurboMind）$\to$ 多卡并行拓扑（DP Attention / TP / EP）** 的全栈木桶效应。本精学指南从硬件底层与系统工程视角，彻底解剖 SGLang 的六大核心优化引擎，给出可量化的数学公式、微秒级执行时间线与硬核推导实战。

---

## 0. 全局系统栈定位：SGLang 如何逐层击穿 LLM Serving 瓶颈

```text
+-------------------------------------------------------------------------------+
| Layer 4 · 请求与受限生成层: Compressed FSM (Jump-Forward 跳过确定性 JSON Token)  |
+-------------------------------------------------------------------------------+
| Layer 3 · 控制面与 KV 管理层: Zero-Overhead 1-Step-Ahead Scheduler (Future ID)  |
|                            + RadixAttention (Token 级前缀树 + LPM + LRU 驱逐)   |
+-------------------------------------------------------------------------------+
| Layer 2 · 分布式拓扑并行层: DP Attention (消除 MLA 8x KV 冗余) + TP/EP MLP       |
+-------------------------------------------------------------------------------+
| Layer 1 · GPU 核函数执行层: FlashInfer (JIT / Paged FA3 / Stream-K 均衡)        |
|                            + TurboMind (LDSM 离线打包 / 零 Bank 冲突 W4A16)    |
+-------------------------------------------------------------------------------+
```

当模型部署在 H100/B200 级加速器上时，单步 Decode 的 GPU 执行时间（TPOT）已被压缩至 `3–20 ms`。在如此短的时间窗口内，**任何 1–3 ms 的同步阻塞、SM 尾部拖尾、8 倍冗余的 KV 拷贝或共享内存 Bank 冲突，都会直接转化为 20%–70% 的吞吐损失**。以下六大模块逐一拆解每一层的第一性原理与工程解法。

---

## 1. Zero-Overhead CPU 调度器：微秒级时间线与 Future Token 机制

### 1.1 为什么 1–3 ms 的 Python 调度会制造 20%–50%+ 的 GPU 气泡？

在同步阻塞式连续批处理引擎中，每生成一个 Decode Token，CPU 必须在 GPU 计算完成后同步读取采样结果（触发 `cudaStreamSynchronize` + D2H 拷贝），完成停止检查、Radix 树更新、请求排队、显存页分配、注意力索引张量构建，再向 GPU 发射下一批前向计算。

设单步 GPU 计算耗时为 $T_{\text{GPU}}$，单步 CPU 调度与同步耗时为 $T_{\text{CPU}}$，则阻塞式调度与重叠式调度的 GPU 硬件利用率分别为：

$$\eta_{\text{blocking}} = \frac{T_{\text{GPU}}}{T_{\text{GPU}} + T_{\text{CPU}}}, \qquad \eta_{\text{overlap}} = \frac{T_{\text{GPU}}}{\max(T_{\text{GPU}},\; T_{\text{CPU}})}$$

当 $T_{\text{GPU}}$ 很小（例如小模型、FP8/INT4 量化或高 TP 并行度，单步 TPOT 仅为 `3–16 ms`）时，哪怕 $T_{\text{CPU}}$ 只有 `2–3 ms`，阻塞模式也会损失 $15\%–50\%$ 的算力；在课件 Slide 8 的 Llama 1.3B 实测中，vLLM v0.5.4 的 $T_{\text{GPU}} \approx 16\text{ ms}$、$T_{\text{CPU}} \approx 16\text{ ms}$，GPU 利用率直接腰斩至 $\eta_{\text{blocking}} = 50\%$。

### 1.2 Blocking vs 1-Step-Ahead Overlapped 调度时序图

SGLang 的 **Zero-Overhead Batch Scheduler（`--enable-overlap`）** 将控制面提前一步（1-Step Ahead）：**在 GPU 执行第 $t$ 步的 CUDA Graph 时，CPU 立即完成第 $t-1$ 步结果的后处理，并准备好第 $t+1$ 步的 Batch 元数据与 Kernel Launch**：

```text
[1] 同步阻塞调度器 (Blocking Scheduler) — 每步插入 1–3 ms+ CPU 气泡:
时间轴 t -->  0ms       3ms            10ms      13ms           20ms      23ms
CPU:         [Sched B0 ]  (idle/wait)  [Sched B1 ]  (idle/wait) [Sched B2 ]  (idle)
             +--(Launch)-->            +--(Launch)-->           +--(Launch)-->
GPU Stream:  |  (IDLE) |[  Forward B0 ]|  (IDLE) |[  Forward B1]|  (IDLE) |[Forward B2]
             ^^^^^^^^^^   (7ms GPU)    ^^^^^^^^^^   (7ms GPU)   ^^^^^^^^^^
              3ms 气泡!                 3ms 气泡!                3ms 气泡!
             --> 有效 GPU 利用率 = 7 / (7 + 3) = 70.0% (每步白白闲置 30% GPU!)

[2] SGLang 零开销重叠调度器 (1-Step-Ahead Overlap Scheduler) — GPU 零气泡背靠背执行:
时间轴 t -->  0ms       3ms            10ms                17ms                24ms
CPU:         [Sched B0][L][Sched B1   ][L][Post B0][Sched B2][L][Post B1][Sched B3][L]
                        |  (含 Future   |  (等 B0   (含 Future|  (等 B1
                        |   Token 占位) |   D2H)     Token)   |   D2H)
                        v               v                     v
GPU Stream:             [ Forward B0  ][ Forward B1 (GPU就地解析)][ Forward B2 (GPU解析)]
                        |<--- 7ms --->|<------- 7ms ------->|<------- 7ms ------->|
             --> 只要 T_CPU(Post + Sched + Launch) <= T_GPU, GPU 空闲时间为 0 (η -> 100%)!
```

### 1.3 打破步间数据依赖的两大核心机制

要让 CPU 在不知晓第 $t$ 步采样结果的情况下调度第 $t+1$ 步，必须切断两条数据依赖链：

1. **Token ID 值依赖 $\to$ Future Token IDs（负数索引占位机制）**：
   - 第 $t$ 步 `run_batch(B_t)` 仅向 CUDA Stream 异步提交核函数与采样算子，采样出的真实 `next_token_ids` 留在 GPU 显存中的环形缓冲区 `future_token_ids_map`（索引为 $p$）内，**CPU 绝不调用同步拷贝**。
   - `run_batch` 立即向 CPU 返回一个**负数占位 ID**（如 `-p`）作为 Future Token 对象。
   - CPU 调度器在组装第 $t+1$ 步的 `input_ids`、更新序列长度 `seq_lens`、分配下一物理 KV 页索引时，只依赖张量形状与长度 `+1`，直接把负数 `-p` 写入 `B_{t+1}.input_ids`。
   - 当第 $t+1$ 步在同一个 GPU CUDA Stream 上启动时，最前端插入一个微秒级的轻量 GPU Kernel（`resolve_batch_input_ids`）：检测到 `input_ids[i] < 0` 时，直接从 `future_token_ids_map[-input_ids[i]]` 读取刚刚由第 $t$ 步写入显存的真实 Token ID 并原地替换，随后无缝进入 Embedding 查表。由于同属一个 CUDA Stream，硬件流序天然保证第 $t$ 步写先于第 $t+1$ 步读完成！

2. **停止条件控制依赖 $\to$ 延迟停止判定（Delayed Finish Check）**：
   - CPU 乐观假设第 $t$ 步中所有请求均未命中 EOS 或 `max_new_tokens`，将其全部编入第 $t+1$ 步；等第 $t$ 步的真实 Token 通过异步 D2H 传回后，在 `process_batch_result` 中再检查停止条件并通知 Detokenizer 截断流输出。
   - 设某请求最终有效输出长度为 $L_{\text{out}}$，则最坏情况下该请求多执行了 1 步无效解码，其额外算力开销占比严格有上界：
     $$\delta_{\text{extra}} = \frac{1}{L_{\text{out}} + 1}$$
     当平均输出长度 $L_{\text{out}} = 200$ 时，额外开销仅 $0.5\%$，却换来了 $10\%–50\%$ 的全系统吞吐提升。

<div class="callout" markdown="1">
**工程洞察：为什么 SGLang 在单线程 Python（存在 GIL）下也能跑满 CPU-GPU 重叠？**

许多开发者误以为 CPU-GPU 重叠必须依赖多线程或无 GIL 的 Python 3.13。但在 Decode 阶段启用 **CUDA Graphs** 后，CPU 发射整张包含数百个算子的模型前向图只需一次 `cudaGraphLaunch`（耗时仅 **`20–50 μs`**），且 C++ 底层发射调用会瞬间返回至 Python 解释器。此时 GPU 开始长达 **`5–20 ms`** 的异步执行，整个 Python 主线程在这段窗口内完全空闲，正好在同一线程内从容执行上一批结果处理与下一批调度——**零线程切换、零 GIL 竞争、零多进程 IPC 序列化开销**。只有当单步 GPU 极快且需要处理极大规模批次（如千级请求前缀匹配）导致单线程 $T_{\text{CPU}} > T_{\text{GPU}}$ 时，才需要进一步探索无 GIL（Python 3.13）或多进程调度。
</div>

---

## 2. RadixAttention vs Hash-Based Prefix Caching

### 2.1 基数树（Radix Tree）动态分裂 vs 固定块哈希（Block-Hash）

目前主流推理引擎的前缀缓存分为两条技术路线：**vLLM 的固定分块哈希缓存（Automatic Prefix Caching, APC）**与 **SGLang 的动态基数树（RadixAttention）**。

在 RadixAttention 中，每条树边存储任意长度的压缩 Token 序列及其对应的物理 KV 页列表。当新请求与已有边共享部分前缀时，RadixTree 会在**精确的分叉 Token 边界**原地分裂节点，不浪费任何一个已计算 Token：

```text
初始状态（请求 R1 已完成: [Sys_0..99, UserA_0..19]）:
  [Root] --(Sys_0..99, UserA_0..19 | kv_pages: P0..P119, lock_ref=0)--> (Node_1)

新请求 R2 到达: [Sys_0..99, UserB_0..9]
1. 最长前缀匹配命中 Sys_0..99 (共 100 tokens, 在任意边界分裂 Node_1 对应的边):

  [Root] --(Sys_0..99 | P0..P99, lock_ref=1)--> (Node_Sys)
                                                   |
                   +-------------------------------+-------------------------------+
                   | (UserA_0..19 | P100..P119,    | (UserB_0..9 | P120..P129,     |
                   |  lock_ref=0, lru=t1)          |  lock_ref=1, lru=t2)          |
                   v                               v                               |
               (Leaf_A)                        (Leaf_B)  <-- R2 正在运行, 路径加锁!
                   ^
            [可安全 LRU 驱逐的叶节点]
```

| 对比维度 | SGLang RadixAttention（压缩基数树） | Hash-Based Prefix Caching（如 vLLM APC） |
| :--- | :--- | :--- |
| **匹配与切分粒度** | **任意 Token 边界**（逐 token 精确分裂，无对齐浪费） | **固定 Block 边界**（如每 16 tokens 算一次前向链式哈希，不足整块无法命中） |
| **数据结构与查找复杂度** | 边压缩 Radix Tree，$O(L_{\text{match}})$ 沿路径匹配 | 哈希表 `Hash(parent_block_hash, block_tokens) -> block_id` |
| **树状分叉与多轮复用** | 原生支持多轮对话、Few-Shot、ToT/Self-Consistency 分叉树拓扑 | 支持线性前缀链，对复杂树拓扑感知弱 |
| **驱逐策略（Eviction）** | 仅驱逐 `lock_ref == 0` 的**叶节点**（最小堆 LRU），天然保护高频祖先前缀 | 对引用计数为 0 的物理 Block 执行 LRU 驱逐 |
| **缓存感知调度** | **原生集成 LPM（Longest-Prefix-Match）排序**，主动聚簇共享前缀请求 | 默认以 FCFS 为主，需额外引入外部前缀感知路由器 |

### 2.2 引用计数 LRU 叶节点驱逐不变式（Invariant）

RadixAttention 维持一条极其简洁且严密的并发安全不变式：
- **加锁规则**：当某请求命中节点 $v$ 并进入运行队列时，沿 $v \to \text{parent}(v) \to \dots \to \text{Root}$ 路径上所有节点的 `lock_ref` 递增 1；请求结束后整条路径 `lock_ref` 递减 1。
- **驱逐规则**：显存不足需要回收 $K$ 个 KV 槽位时，系统维护一个由所有**叶节点（`len(children) == 0`）**且 **`lock_ref == 0`** 组成的最小堆（按 `last_access_time` 排序）：
  1. 弹出最久未访问的无锁叶节点 $u$，释放其物理 KV 页，并从其父节点 $p$ 的 `children` 中移除 $u$；
  2. 若移除后父节点 $p$ 变为新的叶节点且 `p.lock_ref == 0`，将 $p$ 压入叶节点最小堆；
  3. 重复上述步骤直至回收满 $K$ 个 KV 槽位。
- **工程意义**：由于每次堆操作与叶子删除只涉及树节点而非逐 Token 扫描，在 KV 页粒度下驱逐开销接近 $O(\log N_{\text{nodes}})$（节点数远小于 Token 数，实测接近 $O(1)$ 常数级），且**绝不会在祖先节点仍有活跃或缓存子节点时将其错误驱逐**。

### 2.3 Cache-Aware Scheduling（LPM 调度）消除显存抖动

假设总可用 KV 显存仅够容纳 2 个长 System Prompt（每个占 $60\%$ 显存，即同时最多常驻 1 个），等待队列中交替到达共享 Prompt A 和 Prompt B 的请求：`[A1, B1, A2, B2, A3, B3]`：
- **FCFS 调度**：按 `A1 -> B1 -> A2 -> B2 -> A3 -> B3` 顺序执行，每次切换都将上一个 Prompt 驱逐出显存，**前缀命中率 $H = 0\%$**，Prefill 计算量全额重复。
- **LPM（最长前缀匹配）调度**：每次调度优先选取在当前 RadixTree 中**命中前缀长度最长**的等待请求，自动将执行顺序重排为 `A1 -> A2 -> A3 -> B1 -> B2 -> B3`，除首次冷启动外全部命中，**有效 Prefill FLOPs 降低为原来的 $(1 - H)$**（本例从 6 次降至 2 次，降低 $66.7\%$）。在工程实现中，SGLang 亦结合等待时间老化机制防止冷门前缀请求发生饥饿（Starvation）。

---

## 3. DeepSeek MLA 的 DP Attention + TP/EP MLP 显存与吞吐推导

### 3.1 Multi-head Latent Attention（MLA）为什么在纯 TP 下会浪费 $N_{\text{TP}}\times$ 显存？

在标准 GQA（如 Llama-3 70B，$n_q = 64, n_{\text{kv}} = 8, d_h = 128$）中，KV Cache 有 8 个独立的 KV 头；当使用 $N_{\text{TP}} = 8$ 张 GPU 做张量并行时，每张卡只需存放 $8 / 8 = 1$ 个 KV 头，**无任何显存冗余**。

但在 **DeepSeek-V2 / DeepSeek-V3 / DeepSeek-R1** 的 **MLA（Multi-head Latent Attention）** 架构中，为了极致压缩 KV Cache，每一层每个 Token 仅缓存两段低维向量：
- 压缩后的键值联合潜向量：$c_t^{KV} \in \mathbb{R}^{d_c}$，在 DeepSeek-V3 中 $d_c = 512$；
- 解耦 RoPE 位置编码键向量：$k_t^R \in \mathbb{R}^{d_R}$，在 DeepSeek-V3 中 $d_R = 64$。

因此，每层每个 Token 的总 KV 元素数仅为：

$$d_{\text{MLA}} = d_c + d_R = 512 + 64 = 576$$

通过矩阵吸收（Matrix Absorption），所有查询头 $h \in \{1, \dots, n_q\}$ 在解码阶段**共享同一份唯一的 $(c_t^{KV}, k_t^R)$**——从并行切分的视角看，MLA 等价于 **$n_{\text{kv}} = 1$ 的 MQA**！

设全局并发批次大小为 $B_{\text{total}}$、平均序列长度为 $S$、网络层数为 $L$、每个元素占 $b_{\text{elem}}$ 字节（BF16 为 2 字节，FP8 为 1 字节），节点内 GPU 数量为 $N$（通常 $N = 8$）：

1. **纯张量并行（Pure TP，$N_{\text{TP}} = N$）**：
   由于唯一的压缩 KV 无法沿头维度切分，每张 GPU 必须完整复制全部 $B_{\text{total}}$ 条请求的 KV Cache，因此全节点消耗的 KV 显存总量为：
   $$M_{\text{KV}}^{\text{TP}} = N_{\text{TP}} \cdot \Big(B_{\text{total}} \cdot S \cdot L \cdot (d_c + d_R) \cdot b_{\text{elem}}\Big)$$
   每张 GPU 上占用的 KV 显存等于**全节点唯一 KV 大小**，导致 $N_{\text{TP}} - 1$ 份完全重复的 KV 副本占据了宝贵 HBM！

2. **SGLang 数据并行注意力（DP Attention，$N_{\text{DP}} = N$）**：
   将全局请求均匀划分为 $N_{\text{DP}}$ 个互不相交的子批次，每张 GPU 仅处理 $B_{\text{local}} = B_{\text{total}} / N_{\text{DP}}$ 条请求的 Attention，并仅存储这 $B_{\text{local}}$ 条请求的 KV Cache：
   $$M_{\text{KV}}^{\text{DP-Attn}} = \sum_{r=1}^{N_{\text{DP}}} \left(\frac{B_{\text{total}}}{N_{\text{DP}}} \cdot S \cdot L \cdot (d_c + d_R) \cdot b_{\text{elem}}\right) = B_{\text{total}} \cdot S \cdot L \cdot (d_c + d_R) \cdot b_{\text{elem}}$$

3. **精确显存节省倍数与最大并发批次提升**：
   $$\frac{M_{\text{KV}}^{\text{TP}}}{M_{\text{KV}}^{\text{DP-Attn}}} = N_{\text{TP}} \quad \Longrightarrow \quad B_{\max}^{\text{DP-Attn}} = N_{\text{TP}} \cdot B_{\max}^{\text{TP}}$$
   在 8 卡 H100/H200 节点（$N_{\text{TP}} = 8$）上，**DP Attention 严格消除了 $8\times$ 的 KV 显存冗余**，在同等可用 KV HBM 预算下，最大并发 Batch Size 直接放大 **$8\times$**！

### 3.2 DP Attention + TP/EP MLP 层间通信拓扑图

DP Attention 并非简单的“8 个独立实例”——若 MLP/MoE 也采用纯 DP，则每张卡需要塞下整个 671B 参数的模型权重，单卡 HBM 根本装不下。SGLang 的核心突破在于**在层内动态切换并行域**：

```text
GPU 0 (Batch Shard 0: B/8)       GPU 1 (Batch Shard 1: B/8)  ...  GPU 7 (Batch Shard 7: B/8)
+--------------------------+     +--------------------------+     +--------------------------+
|   DP Attention (MLA)     |     |   DP Attention (MLA)     |     |   DP Attention (MLA)     |
| 仅存本地 B/8 的 KV Cache  |     | 仅存本地 B/8 的 KV Cache  |     | 仅存本地 B/8 的 KV Cache  |
| 无 Attention 内 AllReduce |     | 无 Attention 内 AllReduce |     | 无 Attention 内 AllReduce |
+------------+-------------+     +------------+-------------+     +------------+-------------+
             |                                |                                |
             +================ AllGather (若 MLP 为 TP) 或 ====================+
             |                 All-to-All Dispatch (若 MoE 为 EP)              |
             v                                v                                v
+--------------------------+     +--------------------------+     +--------------------------+
|   TP MLP / EP MoE 专家层  |     |   TP MLP / EP MoE 专家层  |     |   TP MLP / EP MoE 专家层  |
| 权重切分到 8 卡，但处理    |     | 权重切分到 8 卡，但处理    |     | 权重切分到 8 卡，但处理    |
| 全局 B_total (8x 算术强度)|     | 全局 B_total (8x 算术强度)|     | 全局 B_total (8x 算术强度)|
+------------+-------------+     +------------+-------------+     +------------+-------------+
             |                                |                                |
             +=============== ReduceScatter (若 TP) 或 ========================+
             |                All-to-All Combine (若 EP)                       |
             v                                v                                v
       返回各卡本地 Shard               返回各卡本地 Shard               返回各卡本地 Shard
```

由此带来**三重叠加红利**：
1. **显存红利**：消除 $8\times$ MLA KV Cache 复制；
2. **通信红利**：完全省去纯 TP 下 Attention 层的输出投影 `AllReduce`，用通信量减半的 `AllGather + ReduceScatter`（或 MoE 原生需要的 `All-to-All`）替代；
3. **计算密度红利**：因为全局 Batch Size $B_{\text{total}}$ 扩大至原来的 $8\times$，进入 TP MLP 或 EP MoE 时，每个线性层 / 专家的矩阵乘 Batch 维度扩大 $8\times$，算术强度直接提升 $8\times$，使 Tensor Core 摆脱严重的 Memory-Bound 状态！

<div class="callout" markdown="1">
**工程陷阱：DP Attention 下的 Rank 间负载不均衡与 Padding 同步**

由于所有 DP Rank 必须在进入 TP/EP MLP 前执行集体通信（`AllGather` 或 `All-to-All`），如果 GPU 0 本地正在执行 128 个 Decode 请求，而 GPU 1 恰好处于空载或正在执行 1 个长 Chunked Prefill，所有其余 GPU 都必须在集体通信屏障处等待最慢的 Rank。SGLang 通过 **DP Load Balancer（按当前运行 Token 数与前缀亲和度跨 Rank 路由请求）** 与 **Dummy Token Padding（确保空载 Rank 仍能合法参与集体通信与 CUDA Graph 重放）** 协同解决跨 Rank 同步死锁与长尾拖慢问题。
</div>

---

## 4. Compressed FSM：Jump-Forward 压缩状态机结构化解码

### 4.1 逐 Token 掩码的带宽浪费根因

考虑输出严格符合 JSON Schema `{"name": "<string>", "age": <int>}` 的请求。传统受限解码在每个自回归 Decode 步仅通过 Logit Mask 屏蔽非法 Token，但即便某段字符序列（如 `", "age": `，假设分词为 $k = 5$ 个 token）在语法上**完全唯一确定、信息熵为 0**，模型仍被迫执行 $k = 5$ 次完整的 HBM 权重读取与 Decode 前向传播。

设模型总权重字节数为 $W_{\text{bytes}}$，显存有效带宽为 $\text{BW}_{\text{HBM}}$。在 Memory-Bound 的小批次解码下，常规受限解码走完一段长度为 $k$ 的确定性语法串耗时为：

$$T_{\text{standard}}(k) \approx k \cdot \frac{W_{\text{bytes}}}{\text{BW}_{\text{HBM}}}$$

### 4.2 状态链压缩与 Jump-Forward 执行流

SGLang 的 **Compressed FSM** 在状态机编译期将所有满足**出度严格等于 1（单一合法转移边）**的连续状态压缩成一条超级边：

```text
未压缩 FSM（逐 Token 解码，需 5 次完整 Decode Forward）:
  (S1) --'"'--> (S2) --','--> (S3) --' '--> (S4) --'"age"'--> (S5) --': '--> (S6)
   ^                                                                          ^
  name 结束                                                            开始解码数字

压缩后 FSM（Compressed FSM，单条超级边触发 Jump-Forward）:
  (S1) ================= [ Jump-Forward: '", "age": ' (5 tokens) ] =========> (S6)
         |
         +--> 1. 跳过全部 5 步自回归 Decode，直接将确定文本追加到输出流
         +--> 2. 一次性发起 1 次 Prefill/Extend 批处理，并行计算这 5 个 Token 的 KV Cache
         +--> 3. 结合 RadixAttention 复用前置全部 KV，立即在 S6 继续解码 <int>
```

通过将 $k$ 次内存受限的 Decode 步合并为 1 次长度为 $k$ 的 Extend（Prefill）前向计算，该语法段的权重读取次数从 $k$ 次骤降至 **1 次**：

$$T_{\text{jump-forward}}(k) \approx 1 \cdot \frac{W_{\text{bytes}}}{\text{BW}_{\text{HBM}}} \quad \Longrightarrow \quad \text{语法段理论加速比} \approx k\times$$

**工程细节（Tokenization Boundary 对齐）**：由于 BPE 分词器可能会把 `"` 和 `,` 合并为一个 Token，而跳过之后的新增字段也可能与前一个字符合并，SGLang 在 Jump-Forward 时会以**文本字符串**而非孤立 Token 拼接，再对拼接边界做局部重新分词（Re-tokenization），同时依托 **RadixAttention** 复用未受影响的绝大部分前缀 KV，仅对变化的分叉后缀做极短的 Extend，从而既保持严格的分布等价性，又彻底消除跨 Token 边界的语法错误。

---

## 5. FlashInfer Stream-K 调度器与 Paged FA3 核函数解剖

### 5.1 为什么常规 Attention 调度在变长批次下出现 $3.25\times$ 性能鸿沟？

回顾 Slide 21 的惊人实测数据：在 `1×H100` 运行 Llama 3.1 8B 的 **Variable（变长）** 工作负载时，SGLang 的 Triton 后端 ITL 高达 `29.6 ms`，而切换至 FlashInfer v0.2 后骤降至 **`9.1 ms`（$3.25\times$ 加速）**。其根源在于 **SM 负载极度不均（Wave Quantization + Straggler Tail）**：

- 传统 PagedAttention / Triton 核函数按 `(batch_idx, head_idx, q_tile_idx)` 静态网格启动 CTA。
- 在变长批次中，假设 132 个 SM 上同时运行 1 个长度为 16K 的长上下文请求与 31 个长度为 256 的短请求：31 个短请求对应的 CTA 在几十微秒内即完成退出，**随后 131 个 SM 彻底空转**，全部等待那 1 个长上下文 CTA 串行扫完 16K KV Cache！

### 5.2 Stream-K Runtime Scheduler 与 Contraction Kernel 数学证明

FlashInfer v0.2 引入 **Stream-K Attention 调度器**（Slide 20），在核函数启动前由极轻量的 Runtime Scheduler 根据每个请求的 $(L_q, L_{kv})$ 计算总工作量，沿 **KV 维度切分长请求**，并将所有碎片化 Work Tile 通过贪心装箱（Bin Packing）均匀塞入所有 SM 的 `CTA Work Queue`，使每个 CTA 的计算量严格接近平均值 $\bar{W} = \frac{\sum W_i}{N_{\text{CTA}}}$。

由于同一个 Query 输出瓦片 $j$ 的 KV 区间可能被切分到多个不同 CTA（集合 $\mathcal{S}_j$）并行计算，阶段一的 **Attention Kernel** 为每个工作块 $i \in \mathcal{S}_j$ 输出局部归一化结果 $O'_i$ 与局部对数求和指数 $\mathrm{LSE}'_i$：

$$\mathrm{LSE}'_i = \log \sum_{t \in \mathcal{K}_i} e^{s_{j,t}}, \qquad O'_i = \frac{\sum_{t \in \mathcal{K}_i} e^{s_{j,t}} V_t}{\sum_{t \in \mathcal{K}_i} e^{s_{j,t}}} = e^{-\mathrm{LSE}'_i} \sum_{t \in \mathcal{K}_i} e^{s_{j,t}} V_t$$

阶段二的 **Contraction Kernel** 根据调度器生成的 `Reduction Map`（如 Slide 20 中的 `Output 1 <- [1, 2]`、`Output 4 <- [5, 6]`），对每个被切分的输出 $j$ 执行精确且数值稳定的在线归约：

1. 先求全局最大 $\mathrm{LSE}$ 防止指数上溢：$m_j = \max_{i \in \mathcal{S}_j} \mathrm{LSE}'_i$；
2. 计算全局对数归一化因子：
   $$\mathrm{LSE}_j = m_j + \log \sum_{i \in \mathcal{S}_j} \exp\big(\mathrm{LSE}'_i - m_j\big)$$
3. 以精确权重合并各部分输出：
   $$O_j = \sum_{i \in \mathcal{S}_j} \exp\big(\mathrm{LSE}'_i - \mathrm{LSE}_j\big)\, O'_i = \frac{\sum_{i \in \mathcal{S}_j} e^{\mathrm{LSE}'_i} O'_i}{\sum_{i \in \mathcal{S}_j} e^{\mathrm{LSE}'_i}} = \frac{\sum_{i \in \mathcal{S}_j} \sum_{t \in \mathcal{K}_i} e^{s_{j,t}} V_t}{\sum_{i \in \mathcal{S}_j} \sum_{t \in \mathcal{K}_i} e^{s_{j,t}}}$$

该归约在实数域上与未切分的标准 Softmax Attention **严格数学等价**，而 Contraction Kernel 仅读取极小的中间部分输出，开销不到总注意力的 $2\%–5\%$，却将所有 SM 的利用率拉近 $100\%$。

<div class="callout" markdown="1">
**工程洞察：FlashInfer JIT 模板与 Paged FlashAttention-3 的双重价值**

1. **解决 Attention 变体组合爆炸**：现代 LLM 同时存在 GQA/MLA、Alibi/RoPE、Sliding Window、Logits Soft-Cap（Gemma-2）、FP16/BF16/FP8、不同 Head Dim（64/128/256）与 Page Size（1/16/32）的笛卡尔积组合。若全量 AOT 预编译，二进制包将膨胀至数 GB 且编译数小时；FlashInfer 借鉴 FlexAttention 的 **CUDA/CUTLASS JIT 模板**，仅在首次遇到特定注意力规格时即时生成并缓存高度特化的零分支核函数。
2. **打通 Hopper 算力最后一公里**：原版 FlashAttention-3 在 Hopper 上依托 **TMA 异步张量搬运 + WGMMA + Warp Specialization** 将算力推向 700–800+ TFLOPS，但仅支持连续 KV；FlashInfer 补齐 **Paged KV Cache 版 FA3**，让生产环境的连续批处理与 RadixAttention 直接享受 Hopper 原生硬件红利。
</div>

---

## 6. TurboMind 离线 LDSM 权重打包与混合精度 GEMM Roofline 分析

### 6.1 4.25 bits/weight 的精确算账

Slide 28 的基准配置为 **FP16 × INT4 非对称量化（`group_size = 128`）**。非对称量化对每组 $g = 128$ 个 4-bit 权重需要额外存储 1 个 FP16 的缩放因子 `scale`（16 bits）和 1 个 FP16 的零点 `zero_point`（16 bits），因此平均每个权重的等效存储位宽精确为：

$$b_{\text{eff}} = 4 + \frac{16_{\text{scale}} + 16_{\text{zero}}}{128} = 4 + \frac{32}{128} = 4.25\text{ bits/weight}$$

相较于 FP16（16 bits/weight），理想内存带宽受限（Memory-Bound）阶段的理论最大加速比天花板为：

$$S_{\max}^{\text{BW}} = \frac{16}{4.25} \approx 3.765\times$$

回头对照 Slide 28 曲线图中的小批次（`BS = 8`）实测数据：**RTX 2080 达到 `3.73x`、V100 达到 `3.62x`、RTX 4090 达到 `3.47x`**——TurboMind 内核几乎吃满了 $3.765\times$ 的物理带宽极限！

### 6.2 为什么复用 `LDSM` 离线打包能同时消灭 Swizzling 与 Bank 冲突？

在 Ampere/Ada Tensor Core 的 `mma.m16n8k16` 指令中，Warp 内 32 个线程各自持有矩阵片内非连续分布的特定元素（每线程持 8 个元素）。标准 FP16 GEMM 依赖硬件指令 `LDSM`（`ldmatrix.sync.aligned.m8n8.x4`）从 SMEM 自动完成“行列排布 $\to$ MMA 线程寄存器归属”的转置洗牌。

但如果 SMEM 中存放的是 4-bit 量化权重，`LDSM` 按 16-bit 元素粒度切分数据，会一次性把 4 个 INT4 打包成同一个 16-bit 槽位送到错误线程中！

**TurboMind 的硬件同构（Isomorphism）解法**：
1. **离线打包期（模型加载时运行一次）**：先将 INT4 权重零扩展为 INT16，**原封不动调用标准 FP16 GEMM 的 `GMEM -> SMEM -> LDSM -> RMEM` 代码**。此时，每个线程的寄存器里存放的恰好就是它未来执行 `mma` 所需的全部 8 个权重！接着在寄存器内将这 8 个 INT16 压缩回 8 个 INT4（共 32 bits，正好 1 个 `uint32_t` 寄存器），并按线程号 `lane_id = 0..31` 线性连续写回 GMEM。
2. **在线推理期（高频执行）**：对于 `32×32` 矩阵（`2×2` 个 `16×16` 切片），每个 `16×16` 切片已被线性化为 `32 × 8` 连续块，2D 形状变为 `(2, 512)`。线程只需执行最朴素的、无任何地址异或 Swizzling 的 `LDS` 指令读取属于自己的连续 `uint32_t`（天然对应 32 个不同 SMEM Bank，**严格零 Bank 冲突**），随后在寄存器内执行位运算 `LOP3` / `I2F + scale` 原地反量化为 FP16，**直接送入 `mma` 指令**——整个过程无需任何跨线程 Shuffle 或共享内存 Swizzle！

### 6.3 Roofline 拐点 Batch Size $B^*$ 与五款 GPU 曲线差异解读

设 GPU 峰值 FP16 Tensor Core 算力为 $P_{\text{peak}}$（FLOP/s），HBM 有效带宽为 $\text{BW}_{\text{HBM}}$（Byte/s），则硬件算术强度拐点（Ridge Point）为 $I_{\text{ridge}} = P_{\text{peak}} / \text{BW}_{\text{HBM}}$。

对于单次线性层矩阵乘 $Y = X W$（$X \in \mathbb{R}^{B \times K},\; W \in \mathbb{R}^{K \times N}$），当 $K, N \gg B$ 时，总计算量为 $2 B K N$ FLOPs，权重读取字节数为 $K N \cdot (b_{\text{eff}} / 8)$ Bytes，因此算术强度为：

$$I(B) \approx \frac{2 B K N}{K N \cdot (b_{\text{eff}} / 8)} = \frac{16 B}{b_{\text{eff}}}$$

- 当 $I(B) < I_{\text{ridge}}$（Decode 小批次区间）：内核处于 **Memory-Bound**，W4A16 凭 $4.25\text{ bits}$ 压倒性击败 FP16（接近 $3.76\times$）；
- 当 $I(B) \ge I_{\text{ridge}}$（Prefill 大批次区间）：内核转入 **Compute-Bound**，加速比收敛至“TurboMind FP16 MMA 吞吐 / cuBLAS FP16 GEMM 吞吐”。

令 $I(B^*) = I_{\text{ridge}}$，得到 W4A16 开始退出纯带宽红利区的理论拐点 Batch Size：

$$B^* = \frac{b_{\text{eff}}}{16} \cdot \frac{P_{\text{peak}}}{\text{BW}_{\text{HBM}}}$$

<div class="callout" markdown="1">
**深度解释 Slide 28：为什么 A100/RTX 4090 全程 $\ge 1.0\times$，而 H100 在 $B \ge 192$ 掉到 $0.63\times$？**

1. **A100 与 RTX 4090**：两者在 Ampere/Ada 架构上均以 `mma.m16n8k16` 为核心 Tensor Core 指令。TurboMind 离线打包消除了反量化路径上的 Swizzle 与 Bank 冲突，且通过精巧的指令级流水线把寄存器内的 `I2F + scale` 完全隐藏在 `mma` 指令的发射间隙中，因此在 Compute-Bound 区间（`BS = 512..8192`）依然维持与高度优化的 `cublasGemmEx` 持平甚至略高（`1.03x–1.11x`）的吞吐！
2. **H100 的暂态落差**：Hopper H100 的峰值 FP16 算力（989 TFLOPS）必须依赖 **Warp-Group 级别的 `WGMMA` 指令 + `TMA` 异步张量加载引擎**才能打满；而 Slide 28 测试时的 TurboMind 仍运行基于 Ampere `mma` 指令的旧内核（实测上限约 400 TFLOPS），对比已全面启用 TMA+WGMMA 的 H100 `cublasGemmEx`（~630+ TFLOPS），在大批次 Compute-Bound 区间自然滑落至 $400 / 630 \approx 0.63\times$。这正是 Slide 28 明确标注 *“H100: TMA+WGMMA optimizations on the way”* 的硬件根因。
</div>

---

## 7. 硬核系统自测与深度推导实战

{% details 自测题 1：Zero-Overhead Scheduler 的延迟收益、额外 Token 代价与 CPU 调度上限推导 %}

**题目背景**：
某在线服务在 `1×H100` 上部署量化后的 Llama-3 8B，当前批处理下单个 Decode 步的纯 GPU CUDA Graph 执行耗时为 $T_{\text{GPU}} = 6.0\text{ ms}$，同步阻塞版 Python 调度器耗时 $T_{\text{CPU}} = 2.4\text{ ms}$。请求平均生成长度为 $L_{\text{out}} = 150$ tokens。

1. 计算同步阻塞版调度器的单步端到端耗时、GPU 利用率 $\eta_{\text{blocking}}$ 与有效解码吞吐折损。
2. 启用 SGLang `--enable-overlap`（1-Step-Ahead 重叠调度器）后，假设延迟停止检查导致每个请求固定多解码 1 个无用 token，计算端到端单请求生成总耗时的真实加速比。
3. 随着并发 Batch Size 扩大，RadixTree 匹配与元数据构建导致 $T_{\text{CPU}}$ 增长。为了保持 GPU 零气泡（$\eta_{\text{overlap}} = 100\%$），$T_{\text{CPU}}$ 的最大容忍上限是多少？若超过该上限，应优先采取哪些系统手段？

---

**完整推导与参考解答**：

1. **同步阻塞版性能基线**：
   - 单步耗时：$T_{\text{step}}^{\text{block}} = T_{\text{GPU}} + T_{\text{CPU}} = 6.0 + 2.4 = 8.4\text{ ms}$。
   - GPU 硬件利用率：
     $$\eta_{\text{blocking}} = \frac{6.0}{8.4} = 71.43\%$$
   - 有效吞吐折损：$1 - 71.43\% = 28.57\%$ 的 H100 算力白白浪费在等待 CPU 调度气泡上。
   - 生成 $L_{\text{out}} = 150$ 个有效 token 的总解码耗时：
     $$T_{\text{total}}^{\text{block}} = 150 \times 8.4\text{ ms} = 1260.0\text{ ms}$$

2. **重叠调度版（含 1 个额外无用 Token 代价）真实加速比**：
   - 由于 $T_{\text{CPU}} = 2.4\text{ ms} \le T_{\text{GPU}} = 6.0\text{ ms}$，除第 1 步冷启动暴露一次 $T_{\text{CPU}}$ 外，稳态单步耗时为：
     $$T_{\text{step}}^{\text{overlap}} = \max(T_{\text{GPU}},\; T_{\text{CPU}}) = 6.0\text{ ms}$$
   - 计入冷启动的 1 次 CPU 调度与延迟停止检查引入的 1 个额外解码步（共执行 $L_{\text{out}} + 1 = 151$ 步 GPU Forward）：
     $$T_{\text{total}}^{\text{overlap}} = T_{\text{CPU}} + (L_{\text{out}} + 1) \cdot T_{\text{GPU}} = 2.4 + 151 \times 6.0 = 908.4\text{ ms}$$
   - 额外 Token 带来的相对计算开销仅 $\frac{1}{151} = 0.66\%$，端到端真实加速比为：
     $$\text{Speedup} = \frac{1260.0}{908.4} = 1.387\times \quad (\text{吞吐提升 } +38.7\%)$$

3. **$T_{\text{CPU}}$ 容忍上限与超限优化手段**：
   - 保持 GPU 零气泡的充要条件为：
     $$T_{\text{CPU}} = T_{\text{post-process}} + T_{\text{schedule}} + T_{\text{cudaGraphLaunch}} \le T_{\text{GPU}} = 6.0\text{ ms}$$
   - 若因大并发或复杂前缀树操作导致 $T_{\text{CPU}} > 6.0\text{ ms}$，系统将再次退化为 **CPU-Bound**（每步耗时被拉长至 $T_{\text{CPU}}$）。此时应依次采取：（a）将 HTTP/Tokenizer/Detokenizer 彻底剥离到独立 ZMQ 进程；（b）将 RadixTree 匹配与采样元数据组装下沉至 C++/Cython 或向量化 NumPy/PyTorch；（c）采用多进程调度或无 GIL 的 Python 3.13 并行化控制面。

{% enddetails %}

{% details 自测题 2：DeepSeek-V3 在 8×H100 上的 MLA KV Cache 显存账本（TP=8 vs DP Attention=8） %}

**题目背景**：
DeepSeek-V3 的注意力层采用 MLA 架构，核心参数为：总层数 $L = 61$，压缩潜向量维度 $d_c = 512$，解耦 RoPE 键维度 $d_R = 64$，总 KV 维度 $d_{\text{MLA}} = 576$。现将其部署在 `8×H100 (80 GB/卡)` 节点上（权重量化为 FP8，权重与激活/框架开销共占用每卡 `50 GB`，因此**每张 GPU 剩余 `30 GB` 显存可用于 KV Cache**）。假设采用 **BF16（$b_{\text{elem}} = 2\text{ Bytes}$）** 存储 KV Cache，且所有并发请求的平均上下文长度为 $S = 8192$ tokens。

1. 计算单条长度为 $S = 8192$ 的请求在全模型 61 层中的精确 KV Cache 大小（单位：MB）。
2. 在 **纯 TP=8** 部署下，计算整机最大并发 Batch Size $B_{\max}^{\text{TP}}$ 与全节点实际浪费的重复 KV 显存总量（GB）。
3. 切换为 **SGLang DP Attention（DP=8）+ EP/TP MoE** 后，计算整机最大并发 Batch Size $B_{\max}^{\text{DP-Attn}}$。若改用 **FP8 KV Cache（$b_{\text{elem}} = 1\text{ Byte}$）**，整机并发度可进一步达到多少？

---

**完整推导与参考解答**：

1. **单条 $S = 8192$ 请求的 MLA KV Cache 显存大小**：
   $$M_{\text{req}} = S \cdot L \cdot (d_c + d_R) \cdot b_{\text{elem}} = 8192 \times 61 \times 576 \times 2\text{ Bytes}$$
   逐步计算：
   - 每 Token 全模型字节数：$61 \times 576 \times 2 = 70{,}272\text{ Bytes} \approx 68.625\text{ KB/token}$；
   - 单条 8192-token 请求字节数：$8192 \times 70{,}272 = 575{,}668{,}224\text{ Bytes} = \frac{575{,}668{,}224}{1024^2} \approx \mathbf{549.0\text{ MB}}$（约 `0.536 GiB`）。

2. **纯 TP=8 部署的最大并发度与冗余显存**：
   - 由于 MLA 的 $(c_t^{KV}, k_t^R)$ 被全部查询头共享，每张 GPU 必须存储全部 $B_{\text{total}}$ 条请求的完整副本。
   - 单卡可用 KV 空间为 $30\text{ GiB} = 30 \times 1024 = 30{,}720\text{ MiB}$，因此：
     $$B_{\max}^{\text{TP}} = \left\lfloor \frac{30{,}720\text{ MiB}}{549.0\text{ MiB}} \right\rfloor = \mathbf{55\text{ 条请求}}$$
   - 全节点 8 张 GPU 总计消耗了 $8 \times 30\text{ GiB} = 240\text{ GiB}$ 显存，但其中仅 1 份（$30\text{ GiB}$）是唯一有效数据，**整整 $7 \times 30 = \mathbf{210\text{ GiB}}$ HBM 被完全相同的 KV 副本白白浪费！**

3. **DP Attention（DP=8）的并发度跃升**：
   - 每张 GPU 仅负责存储自己分片的 $B_{\text{local}}$ 条请求，因此单卡可容纳 55 条独立请求，8 张 GPU 的整机总并发度为：
     $$B_{\max}^{\text{DP-Attn}} = 8 \times 55 = \mathbf{440\text{ 条请求}} \quad (\text{精确放大 } 8\times!)$$
   - 若进一步启用 **FP8 KV Cache**（$b_{\text{elem}} = 1\text{ Byte}$），单条请求仅需 `274.5 MiB`，单卡可容纳 $\lfloor 30{,}720 / 274.5 \rfloor = 111$ 条请求，整机总并发度高达：
     $$B_{\max}^{\text{DP-Attn, FP8}} = 8 \times 111 = \mathbf{888\text{ 条请求}}$$
   - **吞吐传导效应**：当 Decode 并发度从 `55` 跃升至 `440–888` 后，进入 MoE/MLP 专家层时每个被路由激活的专家平均接收的 Token 数扩大 $8\times–16\times$，使专家 GEMM 从极度低效的 Memory-Bound 跃迁至接近 Compute-Bound 拐点，实现端到端数倍吞吐提升。

{% enddetails %}

{% details 自测题 3：TurboMind W4A16 g128 的 Roofline 拐点 Batch Size 与 FlashInfer Stream-K 归约数值稳定性分析 %}

**题目背景**：
1. 已知 **NVIDIA A100 SXM4 (80GB)** 的 FP16 Tensor Core 峰值算力为 $P_{\text{peak}} = 312\text{ TFLOPS}$，HBM2e 峰值带宽为 $\text{BW}_{\text{HBM}} = 2.0\text{ TB/s}$；**NVIDIA H100 SXM5 (80GB)** 的 FP16 峰值算力为 $989\text{ TFLOPS}$，HBM3 带宽为 $3.35\text{ TB/s}$。针对 TurboMind 的 **W4A16 非对称量化（`group_size = 128`，等效 $b_{\text{eff}} = 4.25\text{ bits}$）**，分别计算 A100 与 H100 的理论 Roofline 拐点 Batch Size $B^*$（假设权重读取占主导），并解释为何 Slide 28 中 A100 在 $B = 128$ 附近加速比迅速收窄向 $1.0\times$ 靠拢。
2. 在 FlashInfer Stream-K 调度中，假设某查询瓦片的 KV 被切分为 2 个工作块，Attention Kernel 返回部分结果：
   - 块 1：$\mathrm{LSE}'_1 = 100.0$，$O'_1 = [2.0,\; 4.0]$；
   - 块 2：$\mathrm{LSE}'_2 = 100.0 + \ln 3 \approx 101.0986$，$O'_2 = [6.0,\; 8.0]$。
   若直接按未经平移的 $\exp(\mathrm{LSE}'_i)$ 在 FP16 下计算会发生什么错误？请使用数值稳定的 `Contraction Kernel` 公式算出精确的最终输出 $O$ 与 $\mathrm{LSE}$。

---

**完整推导与参考解答**：

1. **A100 与 H100 的 W4A16 Roofline 拐点 Batch Size**：
   - 先求两款 GPU 的硬件算术强度拐点（Ridge Point）：
     $$I_{\text{ridge}}^{\text{A100}} = \frac{312 \times 10^{12}}{2.0 \times 10^{12}} = 156\text{ FLOP/Byte}$$
     $$I_{\text{ridge}}^{\text{H100}} = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2\text{ FLOP/Byte}$$
   - 代入 W4A16（$b_{\text{eff}} = 4.25\text{ bits}$）的拐点公式 $B^* = \frac{b_{\text{eff}}}{16} \cdot I_{\text{ridge}}$：
     - **A100**：
       $$B^*_{\text{A100}} = \frac{4.25}{16} \times 156 \approx \mathbf{41.4}$$
       而 FP16×FP16 `cublasGemmEx` 自身的带宽-算力拐点在 $B^*_{\text{FP16}} = 1 \times 156 = 156$！
       这意味着：
       - 在 $B \le 41$ 时，两者均处于 Memory-Bound，TurboMind 享受接近满额的 $3.0\times–3.76\times$ 带宽红利；
       - 在 $41 < B < 156$ 之间，TurboMind 率先撞上 A100 的 Compute-Bound 天花板，而 `cublasGemmEx` 仍处于 Memory-Bound 爬坡期，因此相对加速比从 $3.0\times$ 单调下降（Slide 28 中 A100 在 $B=64$ 降至 $1.90\times$，$B=128$ 降至 $1.41\times$）；
       - 在 $B \ge 156$ 后，两者均进入 Compute-Bound 平台期，相对速度收敛至 $1.0\times$ 附近（Slide 28 实测 A100 为 $1.03\times–1.13\times$）！
     - **H100**：
       $$B^*_{\text{H100}} = \frac{4.25}{16} \times 295.2 \approx \mathbf{78.4}$$
       （但受限于未适配 WGMMA 时 H100 实际仅达 ~400 TFLOPS 算力上限，其有效算力拐点提前至 $\frac{4.25}{16} \times \frac{400}{3.35} \approx 31.7$，这完美解释了为何 Slide 28 中 H100 的蓝线在 $B = 32$ 之后便陡峭下滑并于 $B \approx 192$ 跌破 $1.0\times$。）

2. **Stream-K Contraction Kernel 数值稳定性计算**：
   - **直接计算的错误**：$\exp(100.0) \approx 2.69 \times 10^{43}$，在 **FP16**（最大有限值 $65504$）甚至 **FP32**（最大有限值 $3.4 \times 10^{38}$）下都会直接**上溢为 `+inf`**，导致 `inf / inf = NaN`！
   - **安全平移归约（在 FP32 中执行）**：
     - 取最大值：$m = \max(100.0,\; 100.0 + \ln 3) = 100.0 + \ln 3$；
     - 计算平移后指数权重和：
       $$w_1 = e^{\mathrm{LSE}'_1 - m} = e^{-\ln 3} = \frac{1}{3}, \qquad w_2 = e^{\mathrm{LSE}'_2 - m} = e^{0} = 1$$
     - 全局对数求和指数：
       $$\mathrm{LSE} = m + \ln\left(\frac{1}{3} + 1\right) = 100.0 + \ln 3 + \ln \frac{4}{3} = \mathbf{100.0 + \ln 4 \approx 101.3863}$$
     - 精确归一化权重：
       $$\alpha_1 = e^{\mathrm{LSE}'_1 - \mathrm{LSE}} = e^{-\ln 4} = \frac{1}{4}, \qquad \alpha_2 = e^{\mathrm{LSE}'_2 - \mathrm{LSE}} = e^{\ln 3 - \ln 4} = \frac{3}{4}$$
     - 最终合并输出向量：
       $$O = \frac{1}{4} [2.0,\; 4.0] + \frac{3}{4} [6.0,\; 8.0] = [0.5 + 4.5,\; 1.0 + 6.0] = \mathbf{[5.0,\; 7.0]}$$
   - 全程所有指数项均落在 $(0, 1]$ 区间，彻底杜绝上溢与下溢精度损失。

{% enddetails %}
