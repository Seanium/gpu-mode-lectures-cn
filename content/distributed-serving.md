---
title: 多卡通信（NCCL/Iris）与推理/系统优化（L17/35/71/78）
---

随着模型参数量与上下文长度突破单卡显存和算力上限，GPU 系统工程的核心瓶颈已从单核（Single-Kernel）算子优化延伸至**多卡互联通信、端到端推理调度、数据隔离下的模块化扩展，以及计算与通信的细粒度融合**。本模块综合 GPU MODE 第 17、35、71、78 四讲内容，完整覆盖从底层集合通信库（NCCL）到现代推理框架（SGLang）、模块化混合专家架构（FlexOlmo）以及新一代 Triton 对称内存通信框架（Iris）的系统级核心技术。

---

## Lecture 17: GPU 集合通信、PyTorch DDP 与 NCCL 底层原理

主讲人：Dan Johnson（Stanford / NVIDIA）<d-footnote>参考上游讲义：`upstream/lecture_017/slides.pdf`、`ddp_simple.py` 与 `ddp_example.py`。</d-footnote>

### 17.1 集合通信原语与分布式数据并行（DDP）

**NCCL（NVIDIA Collective Communications Library）** 是专为多 GPU 拓扑优化的点对点（Point-to-Point）与集合通信（Collective Communication）库。在分布式训练与推理中，常见集合通信原语的数据语义如下表所示（设通信组内共有 $P$ 张 GPU，每个 Rank 持有数据块大小为 $M$ 或 $M/P$）：

| 集合通信原语 | 输入分布 | 输出分布 | 典型深度学习场景 |
| :--- | :--- | :--- | :--- |
| **Broadcast** | Root Rank 持有张量 $x$ | 所有 $P$ 个 Rank 均获得 $x$ | 参数初始化广播、状态同步 |
| **Reduce** | 每个 Rank 持有张量 $x_r$ | Root Rank 获得 $\bigoplus_{r=0}^{P-1} x_r$ | 汇总指标、单点收集梯度 |
| **AllReduce** | 每个 Rank 持有张量 $x_r$ | 所有 Rank 均获得 $\bigoplus_{r=0}^{P-1} x_r$ | DDP 梯度同步、TP 前反向归约 |
| **ReduceScatter** | 每个 Rank 持有 $P$ 份分片 | Rank $r$ 仅获得第 $r$ 份分片的全局归约结果 | ZeRO-2/3 / FSDP 梯度分片归约、Ring AllReduce 阶段一 |
| **AllGather** | Rank $r$ 持有分片 $x_r$ | 所有 Rank 获得拼接后的 $[x_0, \dots, x_{P-1}]$ | FSDP 前向参数聚合、Sequence Parallelism、Ring AllReduce 阶段二 |
| **Scatter** | Root Rank 持有 $P$ 份分片 | Rank $r$ 获得对应第 $r$ 份分片 | 数据切分下发 |
| **Gather** | Rank $r$ 持有分片 $x_r$ | Root Rank 收集全部 $[x_0, \dots, x_{P-1}]$ | 汇总输出日志/张量 |
| **All-to-All** | Rank $r$ 持有发往各 Peer 的分片 | 每个 Rank 收到其他所有 Rank 发给自己的分片 | MoE Expert Parallelism（Token 路由分发与回收）、分布式矩阵转置 |

在**分布式数据并行（Distributed Data Parallel, DDP）**中，每张 GPU 持有完整的模型权重副本，并在不同的数据微批次（Micro-batch）上独立执行前向与反向传播。为了保证优化器更新后各 Rank 的参数完全一致，反向传播产生的本地梯度必须通过 `AllReduce` 求平均。

课程通过极简示例 `ddp_simple.py` 演示了这一过程：模型为单参数线性计算 $y = w \cdot 7 \cdot x$（初始 $w = 5.0$）。两卡运行时，Rank 0 输入 $x = 0$，本地梯度 $\partial y / \partial w = 0$；Rank 1 输入 $x = 1$，本地梯度 $\partial y / \partial w = 7$。调用 `y.backward()` 后，DDP 自动触发 NCCL `AllReduce`，两张卡上的 `w.grad` 最终均同步为均值 $3.5$：

```python
# upstream/lecture_017/ddp_simple.py
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.profiler import profile
from torch.nn.parallel import DistributedDataParallel as DDP

class ToyModel(nn.Module):
    def __init__(self):
        super(ToyModel, self).__init__()
        self.w = nn.Parameter(torch.tensor(5.0))

    def forward(self, x):
        return self.w * 7.0 * x

def demo_basic():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    model = ToyModel().to(rank)
    ddp_model = DDP(model, device_ids=[rank])

    with profile() as prof:
        x = torch.tensor(dist.get_rank(), dtype=torch.float)
        y = ddp_model(x)
        print(f"rank {rank}: dy/dw=7*x: {7.0*x.item()}")
        y.backward()
        print(f"rank {rank}: reduced dy/dw: {ddp_model.module.w.grad.item()}")
    if rank == 0:
        prof.export_chrome_trace("trace_ddp_simple.json")
    dist.destroy_process_group()
```

### 17.2 PyTorch DDP 内部机制：Autograd Hook、梯度分桶与 CUDA Stream 重叠

在 `ddp_example.py` 中，模型扩展为三层全连接网络（`SIZE = 4000`，每层权重约 64 MB），并设置 `bucket_cap_mb=25`：

```python
# upstream/lecture_017/ddp_example.py (核心片段)
model = ToyModel().to(rank)
ddp_model = DDP(model, bucket_cap_mb=25, device_ids=[rank])
loss_fn = nn.MSELoss()
optimizer = optim.SGD(ddp_model.parameters(), lr=0.001)

for i in range(10):
    optimizer.zero_grad()
    outputs = ddp_model(torch.randn(1000, SIZE, device=rank))
    labels = torch.randn(1000, SIZE, device=rank)
    loss_fn(outputs, labels).backward()
    optimizer.step()
```

观察 Chrome Trace 可以发现，反向计算核函数与 `ncclKernel_AllReduce` 在时间轴上是**重叠（Overlap）**执行的。PyTorch DDP 底层实现这一机制依赖四大核心组件<d-footnote>参见 PyTorch 官方 DDP 设计文档：`https://pytorch.org/docs/master/notes/ddp.html` 与 Simon Boehm 的博客 `https://siboehm.com/articles/22/data-parallel-training`。</d-footnote>：

1. **Autograd Hooks**：在构造 `DDP(model)` 时，DDP 为所有需要梯度的参数注册反向传播钩子函数。每当某个参数的梯度计算完毕，钩子立即通知 `Reducer`。
2. **梯度分桶（Gradient Bucketing）**：若对每个小参数单独发起 `AllReduce`，将产生严重的通信启动延迟（Latency Bound）。`Reducer` 按反向传播的**近似逆序**将参数梯度连续打包进固定上限的桶（默认 `bucket_cap_mb=25` MB）。当桶内所有参数的梯度均就绪后，`Reducer` 立即对该整块连续缓冲区发起一次异步 `AllReduce`。
3. **独立 CUDA Stream**：CUDA Stream 是按序执行的 GPU 操作队列；不同 Stream 中的核函数可并发调度到空闲 SM 或拷贝引擎。PyTorch 在 `ProcessGroupNCCL.cpp` 中将 NCCL 通信核函数提交到**独立的通信 Stream**，通过 `cudaEventRecord` / `cudaStreamWaitEvent` 与默认计算 Stream 同步依赖。这样，当深层梯度在通信 Stream 执行 `AllReduce` 时，浅层反向 GEMM 仍在计算 Stream 上继续运行。
4. **自定义通信钩子（`register_comm_hook`）**：DDP 暴露了 `ddp_model.register_comm_hook(state, hook)` 接口，允许在 `Reducer` 触发桶归约时拦截默认 `AllReduce`，插入梯度压缩（如 FP16/BF16 降精度通信、PowerSGD 低秩分解）或自定义聚合逻辑，待异步 Future 完成后再将平均梯度写回各 `param.grad`。

### 17.3 NCCL C/C++ API 与 Communicator 初始化模式

PyTorch 底层通过 `ProcessGroupNCCL.cpp` 调用标准 C 接口 `ncclAllReduce`：

```cpp
ncclResult_t ncclAllReduce(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    ncclRedOp_t op,          // 如 ncclSum, ncclProd, ncclMin, ncclMax, ncclAvg
    ncclComm_t comm,
    cudaStream_t stream
);
```

构建通信组对象（`ncclComm_t`）存在两种标准部署范式：

- **一卡一进程（1 GPU per CPU Process，主流集群/MPI/torchrun 模式）**：
  1. Root 进程调用 `ncclGetUniqueId(&id)` 生成全局唯一标识；
  2. 通过外部控制面（如 `MPI_Bcast` 或 PyTorch `TCPStore`）将 `id` 广播给所有进程；
  3. 各进程分别调用 `cudaSetDevice(localRank)` 与 `ncclCommInitRank(&comm, nRanks, id, myRank)` 初始化本地 Communicator；
  4. 各进程在各自的 `cudaStream_t` 上发起 `ncclAllReduce`。
- **单进程控多卡（Multiple GPUs on 1 CPU Process）**：
  1. 单进程内无需广播 `uniqueId`，可直接调用封装函数 `ncclCommInitAll(comms, nDev, devs)` 批量初始化所有卡的 Communicator；
  2. 发起集合通信时必须使用 `ncclGroupStart()` 与 `ncclGroupEnd()` 包裹循环内的多个 `ncclAllReduce` 调用，防止单线程按序提交导致跨卡死锁（Deadlock）。

### 17.4 Ring AllReduce 与 Tree AllReduce 算法模型

NCCL 支持多种底层集合通信算法，其中最核心的是 **Ring AllReduce** 与 **Tree AllReduce**：

1. **Ring AllReduce（`ReduceScatter` + `AllGather`）**：
   - 将每个 Rank 上总大小为 $M$ 的张量划分为 $P$ 个等长分片（Chunk），每片大小为 $M / P$。全部 $P$ 张卡组成单向逻辑环（Rank $r$ 向 $(r+1)\bmod P$ 发送，从 $(r-1)\bmod P$ 接收）。
   - **第一阶段（ReduceScatter，$P-1$ 步）**：第 $s$ 步中，每个 Rank 将自己当前负责的 1 个分片发给下游邻居，同时接收上游发来的分片并与本地对应分片做规约累加。经过 $P-1$ 步后，每个 Rank 恰好持有 1 个包含全部 $P$ 卡求和结果的完整分片。
   - **第二阶段（AllGather，$P-1$ 步）**：每个 Rank 将自己持有的完整规约分片沿单向环依次向下游转发覆盖。经过 $P-1$ 步后，所有 Rank 均集齐全部 $P$ 个完整规约分片。
   - **性能特征**：每个 Rank 总共发送 $2(P-1) \cdot \frac{M}{P}$ 字节，总步数为 $2(P-1)$。当数据量 $M$ 较大时，单卡通信量趋近于与卡数 $P$ 无关的常数 $2M$，达到**带宽最优（Bandwidth-Optimal）**；但在节点数 $P$ 极大或消息很小时，$O(P)$ 的线性跳数延迟会成为瓶颈。

2. **Tree AllReduce（`Reduce` + `Broadcast`）**：
   - 将 $P$ 张卡组织成树状拓扑（如二叉树）。第一阶段数据自底向上逐层规约至根节点（Reduce），第二阶段根节点将最终结果自顶向下广播回全部节点（Broadcast）。
   - **性能特征**：通信跳数降为 $O(\log_2 P)$，大幅降低大规模集群与中小消息的延迟。为克服单二叉树中叶子节点空闲、根节点链路过载的问题，NCCL 引入了**双二叉树（Double Binary Trees）**算法：同时构造两棵互补二叉树，使任意非边界 Rank 在一棵树中作叶子、在另一棵树中作内部节点，将数据切半并行传输，从而同时兼顾 $O(\log_2 P)$ 延迟与满链路带宽利用率。

### 17.5 互联拓扑与 NCCL 底层执行引擎（Channel、Proxy 与三类协议）

集合通信的实际吞吐受物理拓扑层次强约束：

- **节点内（Intra-node / Scale-up）**：优先通过 **NVLink / NVSwitch** 进行高带宽、低延迟的 GPU-to-GPU P2P 直连（如 Hopper 节点单卡双向 NVLink 带宽达 900 GB/s）；无 NVLink 时退化为 PCIe P2P 或经由主存（Host SHM）中转。
- **节点间（Inter-node / Scale-out）**：优先使用支持 **GPUDirect RDMA** 的 **InfiniBand（IB）** 或 **RoCE（RDMA over Converged Ethernet）**，允许网卡直接读写 GPU HBM 而绕过 CPU 与主机内存拷贝；最差情况退化为基于内核协议栈的 IP/TCP 通信。

在微架构执行层面，NCCL 具备三项关键内部机制：

- **Channels（通道）**：NCCL 将单一逻辑通信环/树复制为多条并行的 **Channel**，每条 Channel 对应 GPU 上的一个 CUDA Thread Block（CTA）。多 Channel 并行执行数据搬运与归约，既能打满多条 NVLink/IB 物理链路，又可在大消息传输时形成流水线。
- **Proxy 线程**：跨节点通信时，GPU 无法直接发起原生 IB Verbs/Socket 系统调用，因此 NCCL 在主机端维护异步 **Proxy 线程**。GPU 将就绪数据块写入 FIFO 缓冲并置位标志，CPU Proxy 线程轮询到后通过 RDMA 将数据发出，与 GPU 计算及本地归约形成流水线。
- **集合原语（Prims）与三类同步协议**：NCCL 核函数内部通过统一的设备原语（如 `prims.send`、`prims.recv`、`prims.recvReduceSend`、`prims.recvCopySend`）移动与归约数据，每种原语均实现了三种底层同步协议（Protocols）：

| 协议名称 | 同步与打包机制 | 有效带宽上限 | 延迟特性 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Simple** | 批量拷贝完整数据块，再通过独立内存屏障（Memory Fence）与 Head/Tail 指针标志位同步 | ~100% 链路峰值 | 较高（需等待整块拷贝完成并刷出屏障） | 大消息（带宽受限） |
| **LL（Low Latency）** | 利用硬件 **8 字节原子写**，每 8 字节打包 **4 字节数据 + 4 字节内联标志位（Flag）**，无需独立同步屏障 | ≤50%（标志位占一半带宽） | 极低（数据到达即同步完成） | 极小消息（延迟受限） |
| **LL128（Low Latency 128）** | 利用 NVLink / 缓存一致性链路的 **128 字节原子写**，每 128 字节打包 **120 字节数据 + 8 字节标志位** | ~93.75%（$120/128$） | 接近 LL 的极低延迟 | 中小消息及高带宽 NVLink 互联 |

由于 AllReduce 支持 3 种算法（Ring、Tree、CollNet/NVLS）与 3 种协议（Simple、LL、LL128），运行时共有 **$3 \times 3 = 9$ 种执行路径**；NCCL 内置的代价模型（Tuning Model）会根据消息字节数、GPU 数量和硬件拓扑自动选取最优组合。

---

## Lecture 35: SGLang 推理引擎极致性能优化

主讲人：Yineng Zhang（Baseten / SGLang 核心团队成员）<d-footnote>参考上游讲义：`upstream/lecture_035/SGLang-Performance-Optimization-YinengZhang.pdf`。</d-footnote>

### 35.1 SGLang 架构演进与核心系统特性

**SGLang** 是由 LMSYS Org 孵化（Lianmin Zheng、Ying Sheng、Liangsheng Yin 发起）的高性能 LLM 与 VLM 开源推理框架，包含前端编程语言与后端推理引擎（对标 TensorRT-LLM 与 vLLM）。其核心演进与全栈推理优化体系包括：

- **RadixAttention 前缀缓存（2024.01 首发）**：将多轮对话、Few-shot 提示词、思维树（Tree-of-Thoughts）与 Agent 工作流中的共享 KV Cache 组织为**基数树（Radix Tree）**，配合 LRU 淘汰策略实现跨请求、跨批次的零拷贝前缀自动复用，大幅削减 Prefill 计算量。
- **Compressed FSM 结构化输出加速（2024.02 首发）**：将 JSON Schema/正则表达式编译为有限状态机（FSM），并将确定性的单分支状态边压缩合并，支持**Jump-Forward（前向跳跃）解码**——一次前向直接跳过多个固定语法 Token，避免逐 Token 调用 LLM 采样；后续工程生态进一步结合 **xgrammar / outlines** 实现超低 CPU 开销的词表掩码（Token Masking）。
- **CUDA Graph 捕获与 Padding**：Decode 阶段单步计算耗时极短（亚毫秒级），逐算子发起 CUDA Kernel 的主机启动延迟会成为瓶颈。SGLang 预先针对离散的 Batch Size 阶梯捕获（Capture）Decode 计算图的 CUDA Graph，运行时将当前批大小向上 **Padding** 至最近捕获桶并直接 Replay，几乎消除单步 GPU 启动开销。
- **面向 MLA / MoE 的 DP Attention + Expert Parallelism（EP）**：在 DeepSeek-V2/V3 等采用多头潜在注意力（MLA）与大规模 MoE 的模型上，若沿用传统张量并行（TP），低秩压缩后的 KV Cache 会在所有 TP Rank 间重复存储。采用**数据并行注意力（DP Attention）+ 专家并行（EP）**后，各卡处理不同请求批次的 Attention（零 KV 冗余、高 Batch 吞吐），进入 MoE 层前再通过 `All-to-All` 将 Token 分发到对应专家卡，最大化显存与计算效率。

本讲重点深入剖析了 SGLang 面向 v0.4 版本的三大核心性能优化支柱：**Zero-Overhead CPU 调度器**、**FlashInfer 后端深度优化**以及 **TurboMind 量化 GEMM 优化**。

### 35.2 Zero-Overhead CPU 调度器（CPU-GPU 重叠优化）

在常规的同步推理引擎主循环中，CPU 必须等待当前步 GPU 采样并同步返回新 Token ID，再执行请求结束判断、KV Cache 分配、批次组装、元数据准备与下次 CUDA Graph 启动。研究表明<d-footnote>引用自讲义 Slide 8：`https://mlsys.wuklab.io/posts/scheduling_overhead/`。</d-footnote>，**未经优化的推理引擎有超过 50% 的端到端时间浪费在 CPU 调度开销上**——GPU 在每个 Decode Step 之间出现大量空闲气泡（Bubble）。

SGLang 通过 `--enable-overlap` 引入**零开销重叠调度器（Zero-Overhead CPU Scheduler）**（PR `#1738`、`#1677`、`#1687`），核心思想是：在 GPU 执行第 $t$ 步前向传播的同时，CPU 立即利用 CUDA Graph 启动后的空闲周期提前完成第 $t+1$ 步的调度与元数据构建，并异步发射第 $t+1$ 步的 GPU 任务队列。

实现该架构需要攻克三大核心工程难题：

1. **解除步间数据依赖（延迟结束条件检查）**：
   - *难题*：第 $t+1$ 步调度理论上需要知道第 $t$ 步生成的 Token 是否为 `EOS`（或达到最大长度），而该结果在 GPU 尚未算完前不可知。
   - *解法*：将结束条件检查（Finish Condition Check）**延迟 1 步**。调度器乐观假设所有请求均未结束，立即将其纳入第 $t+1$ 步 Decode Batch；待第 $t$ 步结果异步传回后，若某请求实际已结束，再从第 $t+2$ 步剔除并丢弃多余的 1 个 Token。由于单次生成通常包含数十至数千 Token，多解码 1 个无效 Token 的算力代价几乎可以忽略。
2. **复用重叠与非重叠代码路径（Future Tokens 抽象）**：
   - *难题*：第 $t+1$ 步准备输入张量时，第 $t$ 步的新生成 Token 仍在 GPU 上尚未落盘，如何避免重写两套完全割裂的调度代码？
   - *解法*：引入全新的张量抽象 **“Future Tokens”**。CPU 调度器向第 $t+1$ 步的 `input_ids` 写入指向未来结果槽位的虚拟占位索引（Future Index）；GPU 流在执行第 $t+1$ 步 Embedding 之前，通过一个极轻量的设备端算子将占位索引直接替换为第 $t$ 步刚写出的真实 Token ID。由此，重叠版与非重叠版调度循环共享几乎全部业务逻辑代码。
3. **绕过 Python GIL 瓶颈**：
   - 当前实现仍采用单线程，充分榨干 CUDA Graph 异步发射后的 CPU 空闲窗口；
   - 后续路线图包括尝试无 GIL 的 **Python 3.13（Free-threaded）**、结合高速序列化的多进程架构以及更快的 HTTP Server，预计在 SGLang v0.4 全场景带来 **10%–20%** 的基础吞吐与延迟提升。

### 35.3 FlashInfer 后端深度集成：JIT、FA3 Paged KV 与 Stream-K 调度

SGLang 自 v0.2 起默认集成 **FlashInfer**（由 Zihao Ye 创建）作为核心算子库，覆盖 **Attention、Sampling、Norm 与 Activation** 等关键核函数。针对推理场景的下一代优化（FlashInfer v0.2 预集成）包含三项核心技术：

- **面向注意力变体的 JIT 编译**：受 PyTorch `FlexAttention` 启发，FlashInfer 设计了高度可定制的 CUDA/CUTLASS 模板与即时（JIT）编译器，根据具体模型的注意力变体规约（如滑动窗口、Logit Soft-Capping、不同 Mask 或位置编码）动态生成特化核函数，同时保留 AOT 预编译二进制。
- **支持 Paged KV Cache 的 FlashAttention-3**：原版 Hopper FlashAttention-3（利用 WGMMA、TMA 与 Warp Specialization）仅支持连续内存排布的 KV 张量；FlashInfer 扩展了 FA3 核函数，使其原生支持推理引擎必需的 **Paged KV Cache（分页显存管理）**。
- **Stream-K 注意力调度器**：受 GEMM 领域 Stream-K 思想启发，针对推理场景中不同请求序列长度方差极大的痛点（如长 Prompt 与短 Prompt 混批导致传统按 Request/Head 分配产生严重 SM 负载不均与长尾空转），Stream-K 调度器以全部请求的 Query/Output 和 Key/Value 序列长度作为输入，预先计算出**工作量到 CTA 的均匀映射**以及**局部输出到最终输出的规约索引映射**，最小化 SM 空闲时间。在输入长度分布高度不均的场景（如 ShareGPT）下收益尤为显著。
- **性能实测**：对比 SGLang 原有 Triton Attention 后端，集成 FlashInfer v0.2 后在 ShareGPT 与 Random 基准测试中均显著降低了 **TTFT（首字延迟，Time To First Token）** 与 **ITL（字间延迟，Inter-Token Latency）**。

### 35.4 TurboMind 量化 GEMM 优化：面向 Tensor Core 的离线权重打包

**TurboMind** 是从上海人工智能实验室开源框架 **LMDeploy** 中抽离出的高性能 GEMM 优化引擎，专注于加速低比特权重量化线性层（如 `W4A16` / `FP16 × INT4`）与 MoE 矩阵乘。

**Tensor Core 时代的混合精度对齐难题**：在现代 GPU 上，标准 FP16 GEMM 遵循三级数据流：
1. 全局内存到共享内存：`GMEM -> SMEM`；
2. 共享内存到寄存器：`SMEM -> RMEM`（依赖硬件指令 `ldmatrix` / `LDSM` 高效完成行/列主序到 MMA 片段布局的转换）；
3. 寄存器送入 Tensor Core 执行 `MMA` 指令。

然而，当权重位宽（如 INT4/INT8）与 Tensor Core 期望的输入位宽（FP16）不一致时，直接用 `LDSM` 加载低比特权重会导致寄存器内元素错位（Misaligned），迫使传统实现编写复杂的手工位重排（Bit-twiddling）或共享内存 Swizzling 逻辑，消耗大量寄存器与整数指令周期。

**TurboMind 的核心创新——复用硬件 `LDSM` 流水线的离线权重打包（Weight Packing）**：与其手工推导特定架构的复杂量化布局，不如直接利用标准 GEMM 管线在**模型加载/离线阶段**完成逆向重排：

1. 将 4-bit 权重按位扩展（Bit-extend）为 16-bit 占位形式；
2. 让该 16-bit 权重完整走一遍标准 FP16 GEMM 的 `GMEM -> SMEM -> RMEM (LDSM)` 加载管线，自动落入硬件 `MMA` 指令所要求的精确寄存器分布；
3. 在寄存器内将 16-bit 数据反扩展（Bit-unextend）压回 4-bit（并做轻量局部重排以利于反量化）；
4. 每个 Warp 将打包好的 4-bit 片段直接写回 GMEM 持久化存储。

**实例解析（`mma.m16n8k16` 操作数 A）**：考虑一个 $32 \times 32$ 权重块，可视为 $2 \times 2$ 个 $16 \times 16$ 的跨步（Strided）切片；每个 $16 \times 16$ 切片经过上述流程后被打包成一个连续的 $32 \times 8$ 分块，最终 2D 打包形状变为 $(2, 2 \times 32 \times 8) = (2, 512)$，对应原始逻辑坐标到打包坐标的映射变换为：

$$(m, n) \longmapsto \left(\frac{m}{16},\; n \times 16\right)$$

该设计的工程优势极为突出：
- 存储布局直接对应 Tensor Core 指令的寄存器排布，推理时可**无 Bank Conflict 地朴素加载**；
- **无需 Swizzling**，显著降低寄存器文件压力；
- 通用适配任意 MMA 布局（包括文档未公开的硬件布局）、任意 2 的幂次位宽（2/4/8-bit），且单次打包的 Fragment 数量可配置。

**实测基准（32 种权重形状、覆盖 7B 至 72B 共 8 个主流 LLM，`FP16 × INT4` 非对称量化 `group_size=128` 约 4.25 有效位，对比 `cublasGemmEx FP16×FP16`）**：
- **A100 与 RTX 4090**：在所有测试配置下均不慢于 FP16 基准，中小 Batch 下大幅领先；
- **V100 与 RTX 2080**：在合理 Decode Batch Size 下全面胜出，且在 Prefill 长度下显著快于“先反量化再调 FP16 GEMM”的回退方案；
- **H100**：结合 TMA 与 WGMMA 的 Hopper 特化优化正在持续推进中。

---

## Lecture 71: FlexOlmo——面向数据隔离与灵活编排的模块化 MoE

主讲人：Sewon Min（Ai2 / UC Berkeley，合作者 Weijia Shi、Akshita Bhagia、Kevin Farhat 等）<d-footnote>参考上游讲义：`upstream/lecture_071/ScaleML_FlexOlmo.pdf`。</d-footnote>

### 71.1 中心化训练的现实困境与问题定义

传统混合专家模型（Mixture-of-Experts, MoE）主要以**提升训练与推理计算效率**为目标；而 FlexOlmo 提出了一个全新的系统视角：**利用 MoE 架构在分布式、跨主体的隔离数据集上实现模块化语言模型训练**。

标准大模型训练隐含一个强假设——模型开发者能够集中获取全部数据，数据可用性呈二元状态（完全可用或完全不可用）。但在真实工业与科研场景中：
- 数据所有者无法直接将私有数据交给模型开发者（商业机密、隐私合规、版权限制）；
- 数据必须留存在特定物理机房/地域，禁止跨境或跨机构传输；
- 不同领域的数据在不同时间点逐步可用，甚至带有有效期，且数据所有者可能随时要求**退出（Opt-out）**并撤回其数据贡献。

在 FlexOlmo 之前，业界主要尝试过两类替代方案，但均存在结构性缺陷：

| 方案 | 技术路径 | 主要缺陷 |
| :--- | :--- | :--- |
| **Option 1a: Model Soup（权重合并）** | 各数据方独立微调/续训完整模型，再对参数做线性平均 | 面对分布互不相交（Disjoint）的多领域数据集时，参数空间发散，直接平均会导致严重性能退化 |
| **Option 1b: Ensembling（多模型集成）** | 推理时同时运行所有独立模型并融合输出概率 | 推理显存占用与计算量（FLOPs）随数据方数量 $N$ 线性膨胀，不可扩展 |
| **Option 2: 标准 MoE 合并（如 BTX）** | 将各独立模型的 FFN 提取为 MoE 的多个专家，共享 MHA 并新增 Router | **合并后必须在所有数据集上进行联合再训练（Joint Training）**以学习路由器并对齐专家，违背“数据不可共享”的核心前提 |

因此，核心研究问题归结为：**如何利用 MoE 的稀疏模块化优势，同时彻底消除合并后的联合数据访问需求？**

### 71.2 FlexOlmo 架构设计：协同独立训练与非参数化路由器

FlexOlmo 通过两项互补的架构与训练创新，实现了**“不共享数据即可贡献数据”**以及**“无需任何重训练即可自由增删专家（Opt-out）”**：

1. **方案一：学会协同（Learning to Coordinate / MoE-aware Independent Training）**
   - 首先仅在**公开数据（Public Data）**上预训练一个基础稠密模型（含共享的 Norm、MHA 与公共专家 $E_{\text{pub}}$）。
   - 每个私有数据拥有者获取该公开基座后，在本地隔离环境中构造一个 **2-专家 MoE**（保留**冻结的公开基座与公共专家 $E_{\text{pub}}$**，仅新增 1 个可训练的领域专家 $E_i$ 与局部路由），仅在自己的私有领域数据上进行续训。
   - **核心机理**：冻结公共 MHA 与 $E_{\text{pub}}$ 锚定了统一的隐层表示空间；新专家 $E_i$ 在训练过程中被迫学习“何时由公共专家处理通用语言特征、何时由自身接管私有领域特征”，从而天然具备跨专家协同能力，避免了独立稠密微调带来的表示漂移（Representation Drift）。

2. **方案二：非参数化路由器（Nonparametric Router）**
   - 标准 MoE 的路由器是一个 $h \times N$ 的线性投影矩阵，必须同时见到全部 $N$ 个领域的数据才能联合优化其决策边界。
   - FlexOlmo 将路由器解耦为 **$N$ 个彼此独立的向量** $[r_{\text{pub}}, r_1, r_2, \dots, r_N]$（每个向量维度为 $h$，代表对应专家的领域表征方向）。
   - 各数据方在本地 2-专家训练阶段仅学习自己的路由向量 $r_i$（与共享的 $r_{\text{pub}}$ 配对）。
   - **零训练合并（Merge）**：直接将全部独立训练好的领域专家 FFN $\{E_{\text{pub}}, E_1, \dots, E_N\}$ 并联，并将其路由向量拼接为完整路由矩阵 $[r_{\text{pub}}, r_1, \dots, r_N]$，**无需任何跨数据集联合再训练**即可直接推理！
   - **零成本退出（Opt-out）**：当某数据所有者（例如 News 领域）要求撤回数据贡献时，只需在组合模型中直接移除专家 $E_k$ 及其对应路由列向量 $r_k$，立刻实现精确的数据移除，且无需重新训练。

### 71.3 实验配置、量化结果与系统权衡

**实验超参数与数据设置**：
- **模型规模**：基座 7B 参数，隐藏维度 $h = 4096$，32 个注意力头；Batch Size = 1024，序列长度 4096；峰值学习率 $9 \times 10^{-4}$，Warmup 2000 步，余弦退火调度。
- **训练语料**：首先在共享公开数据上预训练 **1T Tokens**；随后在 7 个模拟真实私有领域的隔离数据集（**Math、Code、Creative Writings、Papers、News、Reddit、Educational Text**）上分别独立续训 **50B Tokens**。

**关键实验结论**：
- **单领域续训的灾难性遗忘**：在单一私有领域上直接续训稠密模型虽能提升域内表现，但会显著损害域外任务性能。
- **对比既有合并方法**：传统的 Model Merging（其中 BTM / Branch-Train-Merge 最具竞争力）有一定提升，但仍明显落后于联合训练。
- **FlexOlmo 性能突破**：FlexOlmo 相比纯公开数据模型取得 **+41% 的相对性能提升**，并保留了**完全无限制集中联合训练 90% 的收益**。
- **Opt-out 鲁棒性验证**：将 News 领域专家从合并后的 FlexOlmo 中直接剔除后，其余所有领域任务的评测分数几乎不受影响。

**解耦 MoE 扩展的训练/推理系统权衡与开放问题**：
- **训练侧优势**：彻底消除跨机构超大集群的同步通信开销（AllReduce / 广域网带宽），各数据方只需单节点/小集群异步完成 50B Token 的单专家续训，训练效率极高。
- **推理侧权衡**：由于所有专家共享冻结的 MHA，**KV Cache 显存开销不随专家数 $N$ 增长**，且每次前向激活的 FLOPs 恒定受限于 Top-$k$ 路由；但总静态权重显存按 $O(N)$ 增长，在大规模服务部署时需依赖 Expert Parallelism（EP）或按需专家换入/换出（Offloading）。
- **开放研究问题**：如何利用细粒度 MoE（Fine-grained MoE）实现更细粒度的增量数据加入？当专家（数据集）数量 $N$ 扩展至数百上千时如何避免路由坍塌与显存爆炸？如何将该架构推广至持续学习（Continual Learning）并进一步提升非参数化路由器的判别精度？

---

## Lecture 78: Iris——在 Triton 中实现原生的多卡融合编程

主讲人：Muhammad Awad、Muhammad Osama & Brandon Potter（AMD Research and Advanced Development, RAD）<d-footnote>参考上游讲义：`upstream/lecture_078/Awad-Osama-Potter - Iris Multi-GPU Programming Made Easier (GPU Mode) (1).pdf` 与开源仓库 `https://github.com/ROCm/iris`。</d-footnote>

### 78.1 传统集合通信（NCCL/RCCL）与 GPU 主动通信（Iris）范式对比

**Iris** 是一个仅用约 **370 行 Python/Triton 代码**实现的开源多卡远程内存访问（Remote Memory Access, RMA）框架，仅依赖 Triton、PyTorch 与 HIP 运行时，将类似 NVSHMEM / ROC_SHMEM 的单边通信（One-Sided Communication）原语作为一等公民引入 Triton 内核编程。

传统的分布式编程模型（NCCL / RCCL）与 Iris 范式在控制路径与执行粒度上存在本质差异：

| 对比维度 | 传统集合通信（NCCL / RCCL） | Iris（GPU 主动细粒度通信） |
| :--- | :--- | :--- |
| **通信控制路径** | **CPU 发起**：主机线程按序提交 `A_KERNEL` → `RCCL/NCCL` → `B_KERNEL`，通过主机-设备 Channel 同步 | **GPU 发起**：CPU 仅发射单个 `FUSED_KERNEL`，由 GPU Workgroup/CTA 在核内直接发起跨卡 `load`/`store`/原子操作 |
| **通信同步粒度** | **批量同步（Bulk-Synchronous）**：必须等待整个 `A_KERNEL` 全部完成并越过 Stream 屏障后，跨卡通信才能启动 | **Tile 级动态重叠**：单个输出 Tile 刚在寄存器或局部显存算完，立刻推送至目标 Peer GPU，不等整张矩阵算完 |
| **中间缓冲区** | 通常需要 Staging Buffer 及显式数据拷贝 | **零中间缓冲**：数据直接从计算核写入远端应用张量的目标地址 |
| **算法适配性** | 适合粗粒度、规则的整张量集合操作 | 天然适合分块算法（Tiled GEMM/Attention）、角色特化（Workgroup Specialization）与动态 MoE 路由 |

### 78.2 对称堆（Symmetric Heap）与虚拟地址翻译机制

Iris 基于**分区全局地址空间（Partitioned Global Address Space, PGAS）**模型在纯 Python 层实现了完整的**对称堆（Symmetric Heap）**。

1. **主机端初始化与分配**：各 Rank 集体调用 `iris_instance = iris.iris(heap_size=1 << 30)` 申请固定大小的连续显存作为本地对称堆，并通过一次 `all_gather` 将所有 Rank 的堆基址（`Heap Base`，如 P0 为 `0xFFFCABC0`、P1 为 `0xFFFC0420`、P2 为 `0xFFFB5140`）汇总至设备数组 `heap_bases`。
2. **PyTorch 风格对称张量分配**：Iris 提供 `iris.full`、`iris.ones`、`iris.zeros`、`iris.zeros_like`、`iris.arange`、`iris.linspace`、`iris.empty`、`iris.randint`、`iris.rand`、`iris.randn` 等集体分配接口（全部采用 `torch.strided` 布局）。由于所有 Rank 按完全一致的顺序执行分配，任意对称张量在各 Rank 虚拟地址空间中相对其本地 `Heap Base` 的**字节偏移（SymHeap Offset，例如 `0x448`）完全相同**。
3. **设备端指针翻译与 RMA 原语**：给定本地指针 `pointer`、本地 Rank `from_rank` 与目标 Rank `to_rank`，只需 9 行 Triton 代码即可将本地虚拟地址翻译为远端 GPU 的物理映射地址（通过 xGMI / NVLink P2P 访问），再直接复用标准 `tl.load` / `tl.store` 发出硬件访存指令：

```python
@triton.jit
def __translate(ptr, from_rank, to_rank, heap_bases):
    from_base = tl.load(heap_bases + from_rank)
    to_base = tl.load(heap_bases + to_rank)
    offset = tl.cast(ptr, tl.uint64) - from_base
    to_base_byte = tl.cast(to_base, tl.pointer_type(tl.int8))
    translated_ptr_byte = to_base_byte + offset
    translated_ptr = tl.cast(translated_ptr_byte, ptr.dtype)
    return translated_ptr

@triton.jit
def load(pointer, to_rank, from_rank, heap_bases, mask=None):
    translated_ptr = __translate(pointer, to_rank, from_rank, heap_bases)
    result = tl.load(translated_ptr, mask=mask)
    return result

@triton.jit
def store(pointer, value, from_rank, to_rank, heap_bases, mask=None):
    translated_ptr = __translate(pointer, from_rank, to_rank, heap_bases)
    tl.store(translated_ptr, value, mask=mask)
```

除了 `iris.load`、`iris.store` 和显式远端搬运 `iris.put` 外，Iris 还封装了全套跨卡原子操作，包括 `atomic_add`、`atomic_cas`、`atomic_xchg`、`atomic_xor`、`atomic_and`、`atomic_or`、`atomic_min`、`atomic_max`，并暴露显式的**内存序（`sem`）**与**同步作用域（`scope`）**参数：
- **内存序 `sem`**：`"relaxed"`、`"acquire"`、`"release"`、`"acq_rel"`（默认 `"acq_rel"`）；
- **同步作用域 `scope`**：`"cta"`（线程块内）、`"gpu"`（单卡全部 CU/SM，默认）、`"sys"`（跨卡系统级，确保跨 xGMI/NVLink 的缓存一致性），以及面向跨节点 RDMA 扩展规划的 `"world"` 作用域。

### 78.3 跨卡 Producer-Consumer 实战代码

讲义用单页代码展示了完整的跨卡生产者-消费者同步范式：Rank 0 作为 Producer 通过 `iris.store` 将数据直写远端显存，随后以 `sem="release", scope="sys"` 的远端原子 CAS 释放信号标志；Peer Rank 作为 Consumer 以 `sem="acquire", scope="sys"` 自旋等待标志就绪后读取数据：

```python
def main():
    dist.init_process_group(backend="nccl")
    iris_instance = iris.iris(heap_size=1 << 30)
    input_tensor = iris.randint(...)
    flags = iris.zeros(...)
    if iris_instance.local_rank() == 0:
        with torch.cuda.stream(producer_stream):
            producer_kernel[grid](input_tensor, flags, ...)
    else:
        with torch.cuda.stream(consumer_stream):
            consumer_kernel[grid](input_tensor, flags, ...)

@triton.jit
def producer_kernel(input_ptr, flag_ptr, ...):
    # 1. 将生产的数据直接写入远端 Rank 的对称堆
    iris.store(input_ptr + offsets, input_data,
               local_rank, to_rank, heap_bases, mask=mask)
    # 2. 跨卡 Release 语义原子置位，保证前述 store 对远端全局可见
    iris.atomic_cas(flag_ptr + pid, 0, 1,
                    local_rank, to_rank, heap_bases,
                    sem="release", scope="sys")

@triton.jit
def consumer_kernel(input_ptr, flag_ptr, ...):
    # 1. Acquire 语义自旋等待 Producer 信号
    result = 0
    while result == 0:
        result = iris.atomic_cas(flag_ptr + pid, 1, 0,
                                 local_rank, local_rank, heap_bases,
                                 sem="acquire", scope="sys")
    # 2. 安全读取已到达本地对称堆的数据
    data = iris.load(input_ptr + offsets, local_rank, local_rank, heap_bases, mask)
```

### 78.4 GEMM + All-Scatter 融合与非融合模式谱系

以 **GEMM + All-Scatter**（每张 GPU 计算 $M \times K$ 与 $K \times (N/P)$ 的局部矩阵乘，并将产出结果分散发送给全部其余 GPU）为例，Iris 系统化地梳理并实现了从非融合到深度融合的完整架构谱系：

1. **Unfused, Bulk-Synchronous（非融合批量同步）**：
   - 在同一条 `main_stream` 上先后启动 `persistent_gemm` 与 `persistent_all_scatter`。必须等全部 GEMM Tile 写回本地 HBM 且核函数退出后，通信核才能启动并读取 HBM 执行 `iris.put`。存在显式核间同步与二次 HBM 读写开销。
2. **Unfused, Producer-Consumer（非融合跨 Stream 生产者-消费者）**：
   - 在独立的 `gemm_stream` 和 `comm_stream` 上并发启动两个 Persistent Kernel，通过单卡共享的 `locks` 数组按 Tile 粒度同步：
   - GEMM 核计算完一个 Tile 后，**必须使用写通缓存修饰符 `cache_modifier=".wt"`** 写回 HBM，确保数据越过本地 L1/L2 缓存直达全局内存，再以 `tl.atomic_cas(locks + tile_id, 0, 1, sem="release", scope="gpu")` 解锁；
   - All-Scatter 核以 `while tl.atomic_cas(locks + tile_id, 1, 0, sem="acquire", scope="gpu") == 0: pass` 自旋等待对应 Tile 就绪后，立刻循环调用 `iris.put` 发往所有远端 Rank。
3. **Fused, Sequential（单核顺序直推）**：
   - 启动单个 `persistent_gemm_all_scatter[(num_cus,)]` 核函数。每个 Workgroup 在寄存器中算完一个输出 Tile `c = acc.to(C.type.element_ty)` 后，**无需先落盘本地 HBM 再读出**，直接在 Epilogue 中循环遍历 `remote_rank`：本卡执行 `tl.store`，远端卡直接调用 `iris.store` 从寄存器直推远端显存！

```python
@triton.jit()
def persistent_gemm_all_scatter(A, B, C, ...):
    pid = tl.program_id(0)
    for tile_id in range(pid, total_tiles, GEMM_SMS):
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)
        for k in range(0, loop_k):
            a = tl.load(A_BASE)
            b = tl.load(B_BASE)
            acc += tl.dot(a, b)
            A_BASE += BLOCK_SIZE_K * stride_ak
            B_BASE += BLOCK_SIZE_K * stride_bk
        c = acc.to(C.type.element_ty)
        # 直接从寄存器推送至本卡与所有远端卡的对称堆
        for remote_rank in range(world_size):
            if remote_rank == cur_rank:
                tl.store(c_global + global_offset, c, mask=sub_mask)
            else:
                iris.store(c_global + global_offset, c,
                           cur_rank, remote_rank, heap_bases, mask=sub_mask)
```

4. **Fused, Workgroup-Specialized（单核 Workgroup 角色特化）**：
   - 启动单个覆盖全卡 CU/SM 的 Persistent Kernel，在核内按 `pid < GEMM_SMS` 将全部 Workgroup 静态划分为 **GEMM 专用组**与 **通信专用组（`COMM_SMS = NUM_SMS - GEMM_SMS`）**；
   - GEMM 组每产出一个 Tile 即以 `cache_modifier=".wt"` 写出并 Release 锁；通信组以 Acquire 锁捕获就绪 Tile 并立即执行 `iris.put`，完全消除第二次核函数启动延迟，同时避免通信指令打断计算 Workgroup 的矩阵核心流水线：

```python
@triton.jit()
def persistent_gemm_all_scatter_ws(A, B, C, locks, GEMM_SMS, NUM_SMS, ...):
    pid = tl.program_id(0)
    if pid < GEMM_SMS:
        for tile_id in range(pid, total_tiles, GEMM_SMS):
            # ... 执行 GEMM 主循环得到 c ...
            tl.store(c_global + global_offset, c, mask=sub_mask, cache_modifier=".wt")
            tl.atomic_cas(locks + tile_id, 0, 1, sem="release", scope="gpu")
    else:
        COMM_SMS = NUM_SMS - GEMM_SMS
        comm_pid = pid - GEMM_SMS
        for tile_id in range(comm_pid, total_tiles, COMM_SMS):
            while tl.atomic_cas(locks + tile_id, 1, 0, sem="acquire", scope="gpu") == 0:
                pass
            for remote_rank in range(world_size):
                if remote_rank != cur_rank:
                    iris.put(c_global + global_offset, c_global + global_offset,
                             cur_rank, remote_rank, heap_bases, mask=sub_mask)
```

此外，讲义还指出 **Wave-Specialized（Warp/Wave 级特化）** 模式目前在纯 Triton 语言中无法直接表达，需要借助更底层的 **Gluon** 方言实现。

**核心工程洞察与生态路线**：在仅 6 种不同矩阵尺寸的基准测试中，上述 4 种模式各有胜负（无单一“银弹”模式）——小矩阵偏重降低 Kernel 启动与同步延迟（Fused Sequential 占优），大矩阵且通信密集时 Workgroup Specialization 或跨 Stream 重叠可更充分利用计算与互联双引擎。Iris 的核心价值在于让开发者能在纯 Python/Triton 中以极低代码成本自由探索与切换所有通信融合范式。目前 Iris 仓库已实现 All-Load/All-Store、FlashDecode、Remote Atomics、4 种 GEMM+All-Scatter、GEMM+One-Shot All-Reduce 与 GEMM+Atomic All-Reduce，并正持续推进 GEMM+Ring All-Reduce、All-Gather+GEMM、GEMM+Reduce-Scatter、MoE、vLLM 集成及基于 RDMA（`world` 作用域）的多机 Scale-out 支持。
