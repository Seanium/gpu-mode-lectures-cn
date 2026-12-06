本讲由 **Dan Johnson**（Stanford PhysBAM / NVIDIA 与 GPU 系统研究者）主讲，系统剖析 **NVIDIA 集合通信库（NCCL, NVIDIA Collective Communications Library）** 的设计目标、核心通信原语、PyTorch 分布式数据并行（DDP）的底层集成路径、C/C++ 通信器编程接口，以及 NCCL 设备端 CUDA 内核中 **Ring AllReduce**、**Tree AllReduce** 与 **Simple / LL / LL128** 三种同步原语协议的底层实现。本页完整整理上游仓库 `lecture_017` 中的全部 32 页讲义幻灯片（`slides.pdf`）与全部可执行源码（`README.md`、`ddp_simple.py`、`ddp_example.py`）。

---

## 一、课程简介与上游资料说明（`README.md`）

上游目录 `lecture_017/README.md` 对本讲主旨概述如下：

- **主讲人**：[Dan Johnson](https://physbam.stanford.edu/~dansj/)
- **讲义摘要**：NVIDIA 集合通信库（NCCL）为多 GPU 之间提供高速数据通信能力，是大规模分布式训练的核心基础设施。本讲围绕三个问题展开：（1）NCCL 是什么；（2）为什么分布式训练必须依赖 NCCL；（3）NCCL 在 CUDA 内核与通信协议层面的底层工作机制。
- **配套源码文件**：`ddp_simple.py`、`ddp_example.py`（注：上游 `README.md` 中日期误记为 `5/4/2012`，实际为 GPU MODE 2024 年 5 月 4 日讲座）。

---

## 二、NCCL 概览与多 GPU 通信原语体系（Slides 1–3）

### 2.1 NCCL 定位与原语分类（Slide 2）

**NCCL（NVIDIA Collective Communications Library）** 专为 NVIDIA GPU 集群提供高吞吐、低延迟的多卡数据通信能力。其通信操作按通信模式划分为两大类（幻灯片中分别以蓝色和绿色区分）：

| 类别 | 原语名称 | 语义说明与数据映射 | NCCL 实现方式 |
| :--- | :--- | :--- | :--- |
| **点对点通信（Point-to-Point）** | **Scatter** | 根节点将长度为 $P \cdot N$ 的缓冲区切片，分别发送不同切片到各 Rank | 基于 `ncclGroupStart` / `ncclSend` / `ncclRecv` / `ncclGroupEnd` 组合实现 |
| **点对点通信（Point-to-Point）** | **Gather** | 各 Rank 将本地数据发送至指定根节点并按 Rank 顺序拼接 | 同上（分组点对点原语） |
| **点对点通信（Point-to-Point）** | **All-to-All** | 每个 Rank 向其他所有 Rank 发送个性化切片并接收来自各 Rank 的对应切片（MoE Token 路由核心原语） | 同上（分组点对点原语） |
| **集合通信（Collective）** | **AllReduce** | 对所有 Rank 的输入张量逐元素归约（如求和 `Sum`），并将完全相同的归约结果写入所有 Rank 的输出缓冲区 | 原生集合通信内核（Ring / Tree / CollNet） |
| **集合通信（Collective）** | **Broadcast** | 将指定 Root Rank 的张量复制到通信组内所有其他 Rank | 原生集合通信内核 |
| **集合通信（Collective）** | **Reduce** | 对所有 Rank 的输入张量逐元素归约，但最终结果仅写入指定的 Root Rank | 原生集合通信内核 |
| **集合通信（Collective）** | **AllGather** | 收集所有 Rank 的本地片段并按 Rank 顺序拼接，最终每个 Rank 都持有完整的聚合结果：`out[Y*count+i] = inY[i]` | 原生集合通信内核 |
| **集合通信（Collective）** | **ReduceScatter** | 对所有 Rank 的完整输入张量逐元素归约，再将归约结果均分为 $P$ 份分散存储，Rank $Y$ 仅保留第 $Y$ 份：`outY[i] = sum(inX[Y*count+i])` | 原生集合通信内核 |

> 幻灯片插图来源（Slide 2）：[NVIDIA NCCL User Guide — Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)，展示 4 卡（rank 0–3）执行 **AllGather** 的数据布局变换：操作前 rank 0 持有 `in0`、rank 1 持有 `in1`、rank 2 持有 `in2`、rank 3 持有 `in3`；操作后 4 张卡均持有按 rank 顺序堆叠的完整张量 `[in0, in1, in2, in3]`，满足 `out[Y*count+i] = inY[i]`。

### 2.2 AllReduce 操作前后状态（Slide 3）

以 3 张 GPU、每张 GPU 持有 3 个数据分块（Chunk）为例，执行求和（`ncclSum`）语义的 **AllReduce** 前后内存状态如下：

| 切片槽位 | 操作前：GPU 0 | 操作前：GPU 1 | 操作前：GPU 2 | 操作后：GPU 0 | 操作后：GPU 1 | 操作后：GPU 2 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Chunk 0 | $A$ | $D$ | $G$ | $A+D+G$ | $A+D+G$ | $A+D+G$ |
| Chunk 1 | $B$ | $E$ | $H$ | $B+E+H$ | $B+E+H$ | $B+E+H$ |
| Chunk 2 | $C$ | $F$ | $I$ | $C+F+I$ | $C+F+I$ | $C+F+I$ |

AllReduce 结束后，所有参与通信的 GPU 均拥有全局逐元素归约后的同一份副本。

---

## 三、为什么需要 NCCL？PyTorch DDP 原理与实战源码（Slides 4–7）

### 3.1 分布式数据并行（DDP）的计算与同步流程（Slides 4–5）

在**分布式数据并行（Distributed Data Parallel, DDP）**训练中，每个 GPU（Rank）持有完全相同的模型权重副本，但处理全局 Batch 中互不重叠的数据分片（例如 GPU 0 接收 $x_0$，GPU 1 接收 $x_1$）：

1. **独立前向传播**：GPU 0 计算 $y_0 = f(x_0; w)$，GPU 1 计算 $y_1 = f(x_1; w)$。
2. **独立反向传播**：各卡分别计算本地梯度 $\nabla_w \mathcal{L}_0$ 与 $\nabla_w \mathcal{L}_1$。
3. **跨卡梯度同步（NCCL AllReduce）**：通过 NCCL AllReduce 对各卡的局部梯度求平均，使所有 GPU 获得完全一致的全局平均梯度 $\bar{g} = \frac{1}{P}\sum_{r=0}^{P-1} g_r$。
4. **独立参数更新**：各卡的优化器基于相同的初始权重与相同的平均梯度执行步进，从而保证下一轮迭代开始时所有 Rank 上的模型参数依然严格同步。

幻灯片（Slide 5）以一个极简线性模型演示上述流程：

$$y = w \cdot 7 \cdot x$$

- $w$ 为可训练参数（初始值 $w = 5.0$），所有 Rank 必须保持一致；
- $x$ 为模型输入，在不同 Rank 上取值不同（Rank 0 取 $x_0 = 0.0$，Rank 1 取 $x_1 = 1.0$）。

在 2 张 GPU 上运行 `ddp_simple.py` 的实际数值流转与控制台输出如下：

- **GPU 0**：$x_0 = 0 \implies y_0 = 5 \times 7 \times 0 = 0$，局部梯度 $\frac{\partial y_0}{\partial w} = 7 x_0 = 0$；
- **GPU 1**：$x_1 = 1 \implies y_1 = 5 \times 7 \times 1 = 35$，局部梯度 $\frac{\partial y_1}{\partial w} = 7 x_1 = 7$；
- **NCCL AllReduce（平均）**：$\frac{\partial y}{\partial w} = \frac{0 + 7}{2} = 3.5$，写回 GPU 0 与 GPU 1 的 `w.grad`。

幻灯片终端实测输出（Slide 5）：

```text
rank 0: y=w*7*x: 0.0=5.0*7*0.0
rank 0: dy/dw=7*x: 0.0
rank 1: y=w*7*x: 35.0=5.0*7*1.0
rank 1: dy/dw=7*x: 7.0
rank 0: reduced dy/dw: 3.5
rank 1: reduced dy/dw: 3.5
```

### 3.2 源码实战 1：`ddp_simple.py`（完整原始代码）

以下为上游仓库 `lecture_017/ddp_simple.py` 的逐行完整源码：

```python
# modified from https://pytorch.org/tutorials/intermediate/ddp_tutorial.html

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
    print(f"Start running basic DDP example on rank {rank}.")

    model = ToyModel().to(rank)
    ddp_model = DDP(model, device_ids=[rank])

    with profile() as prof:
        x = torch.tensor(dist.get_rank(), dtype=torch.float)
        y = ddp_model(x)
        print(f"rank {rank}: y=w*7*x: {y.item()}={ddp_model.module.w.item()}*7*{x.item()}")
        print(f"rank {rank}: dy/dw=7*x: {7.0*x.item()}")
        y.backward()
        print(f"rank {rank}: reduced dy/dw: {ddp_model.module.w.grad.item()}")
    if rank == 0:
        print("exporting trace")
        prof.export_chrome_trace("trace_ddp_simple.json")
    dist.destroy_process_group()


if __name__ == "__main__":
    print("Running")
    demo_basic()

# torchrun --nnodes=1 --nproc_per_node=2 --rdzv_id=100 --rdzv_backend=c10d --rdzv_endpoint=localhost:29400 ddp_simple.py
```

### 3.3 PyTorch 如何在真实训练中调度 NCCL 与 CUDA Stream（Slide 6）

在更贴近实际训练的多层神经网络示例 `ddp_example.py` 中，用户代码并未显式调用任何 `dist.all_reduce`，但在导出的 Chrome Trace（`trace_ddp_example.json`）中可以清晰观察到两条并行执行的 GPU CUDA Stream：

- **`stream 7`（默认计算流）**：依次执行反向传播的矩阵乘法核函数（多个 `sgemm_128x128x...`），随后执行优化器更新（`Op...`）并进入下一个迭代步。
- **`stream 14`（NCCL 专用通信流）**：在 `stream 7` 仍在计算前序网络层的反向 `sgemm` 时，先后异步并发启动了 3 个 `nccl:all_reduce`（底层内核 `ncclKernel_AllReduce...`），与反向计算形成直接的重叠（Overlap）。

幻灯片由此引出关于 **CUDA Stream** 的两个核心问题：

1. **什么是 CUDA Stream？** CUDA Stream 是 GPU 上按提交顺序依次执行操作（Kernel 启动、设备内存拷贝等）的指令队列；同一个 Stream 内的内核严格串行执行，而不同 Stream 之间的操作在硬件资源允许且无显式依赖同步的前提下可以并发执行。
2. **为什么 AllReduce 必须放在独立的 CUDA Stream 上？** 如果将 `ncclKernel_AllReduce` 提交到默认计算流（`stream 7`），它会被强制排在所有已入队的反向计算核之后串行执行，彻底丧失通信与计算重叠的机会；将其分配至独立的 NCCL 通信流（`stream 14`），就能在浅层梯度仍在通过 GEMM 计算的同时，让已经就绪的深层梯度桶立即通过 NVLink/InfiniBand 发起跨卡归约。

> 延伸阅读（Slide 6 推荐）：Simon Boehm，[Data-Parallel Distributed Training of Deep Learning Models](https://siboehm.com/articles/22/data-parallel-training)。

### 3.4 源码实战 2：`ddp_example.py`（完整原始代码）

以下为上游仓库 `lecture_017/ddp_example.py` 的逐行完整源码，构建了 3 层 $4000 \times 4000$ 的 `nn.Linear` 网络，并以 `bucket_cap_mb=25` 配置 DDP 梯度桶容量：

```python
# modified from https://pytorch.org/tutorials/intermediate/ddp_tutorial.html

import torch
import torch.distributed as dist
import torch.nn as nn

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.profiler import profile
import torch.optim as optim

SIZE = 4000


class ToyModel(nn.Module):
    def __init__(self):
        super(ToyModel, self).__init__()
        self.net1 = nn.Linear(SIZE, SIZE)
        self.relu = nn.ReLU()
        self.net2 = nn.Linear(SIZE, SIZE)
        self.net3 = nn.Linear(SIZE, SIZE)

    def forward(self, x):
        return self.net3(self.relu(self.net2(self.relu(self.net1(x)))))


def demo_basic():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    print(f"Start running basic DDP example on rank {rank}.")

    model = ToyModel().to(rank)
    ddp_model = DDP(model, bucket_cap_mb=25, device_ids=[rank])

    loss_fn = nn.MSELoss()
    optimizer = optim.SGD(ddp_model.parameters(), lr=0.001)

    with profile(
        record_shapes=True,
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA,
        ],
    ) as prof:
        for i in range(10):
            optimizer.zero_grad()
            outputs = ddp_model(torch.randn(1000, SIZE, device=rank))
            labels = torch.randn(1000, SIZE, device=rank)
            loss_fn(outputs, labels).backward()
            optimizer.step()
    if rank == 0:
        prof.export_chrome_trace("trace_ddp_example.json")


if __name__ == "__main__":
    demo_basic()

# torchrun --nnodes=1 --nproc_per_node=2 --rdzv_id=100 --rdzv_backend=c10d --rdzv_endpoint=localhost:29400 ddp_example.py
```

### 3.5 PyTorch DDP 底层实现机制（Slide 7）

Slide 7 引用了 PyTorch 官方文档（[DDP Design Notes](https://pytorch.org/docs/master/notes/ddp.html)）对 DDP 内部工作流的权威定义：

> “DDP 在构造阶段向各个参数注册 **autograd hook** 以触发梯度同步……当某一个梯度桶（Bucket）中的所有参数梯度均计算就绪时，**`Reducer`** 会立即针对该桶发起一次**异步 AllReduce**，计算跨所有进程的梯度均值……当所有桶的异步通信完成后，平均后的梯度会被写回各个参数的 `param.grad` 字段。因此，在反向传播结束时，不同 DDP 进程中同一对应参数的 `.grad` 字段严格一致。”

- **多通信后端抽象**：PyTorch `torch.distributed` 支持多种通信后端，包括 **NCCL**（GPU 首选）、**MPI** 以及 **Gloo**（CPU / 通用网络）。
- **C++ 调用链**：DDP 的 `Reducer` 最终调用 `ProcessGroupNCCL.cpp` 中的实现，进而下发底层的 NCCL C API（如 `ncclAllReduce`）。

---

## 四、NCCL C API 与 Communicator 初始化模式（Slides 8–14）

### 4.1 `ncclAllReduce` C API 定义（Slide 8）

```c
ncclResult_t ncclAllReduce(
    const void*    sendbuff,
    void*          recvbuff,
    size_t         count,
    ncclDataType_t datatype,
    ncclRedOp_t    op,
    ncclComm_t     comm,
    cudaStream_t   stream
);
```

- **功能语义**：对每个 Rank 上 `sendbuff` 中长度为 `count`、类型为 `datatype` 的数据数组按规约算子 `op`（如 `ncclSum`、`ncclProd`、`ncclMin`、`ncclMax`、`ncclAvg`）执行全局归约，并将完全相同的结果副本写入每个 Rank 的 `recvbuff`。
- **原地操作（In-place）**：当 `sendbuff == recvbuff` 时，自动执行原地归约。
- **异步提交**：操作被异步提交到指定的 CUDA 流 `stream`，主机线程需通过 `cudaStreamSynchronize` 或 CUDA Event 等待完成。

### 4.2 通信器对象（Communicator Objects）的两种构建模式（Slide 9）

在调用集合通信 API 之前，所有参与通信的 GPU 必须先加入同一个 **NCCL Communicator（`ncclComm_t`）**。根据进程与 GPU 的映射关系，存在两种标准初始化方式：

#### 模式一：每 CPU 进程管理 1 张 GPU（1 GPU per CPU process，PyTorch DDP / `torchrun` 默认范式）

1. Root 进程（通常为 `myRank == 0`）调用 `ncclGetUniqueId(&id)` 生成全局唯一的集群握手 ID；
2. 通过带外通道（例如 MPI 的 `MPI_Bcast`，或 PyTorch `c10d` 的 TCPStore/Rendezvous）将该 `id` 广播给所有进程；
3. 每个进程使用相同的 `id` 与自身唯一的 `myRank` 调用 `ncclCommInitRank` 初始化本地通信器；
4. 各进程各自启动 `ncclAllReduce` 核函数。

幻灯片（Slide 9）给出的 C/C++ 核心片段：

```c
int myRank, nRanks;
MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
MPI_Comm_size(MPI_COMM_WORLD, &nRanks);

ncclUniqueId id;
if (myRank == 0) ncclGetUniqueId(&id);
MPI_Bcast(&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);

ncclComm_t comm;
ncclCommInitRank(&comm, nRanks, id, myRank);
```

#### 模式二：单 CPU 进程管理多张 GPU（Multiple GPUs on 1 CPU process）

1. 单进程内直接生成 `ncclUniqueId`（同一地址空间共享，无需跨进程广播）；
2. 在 `ncclGroupStart()` 与 `ncclGroupEnd()` 之间循环遍历每张设备，依次 `cudaSetDevice` 并调用 `ncclCommInitRank`（必须使用 Group API，否则单线程同步阻塞在第一张卡的握手环节导致死锁）；
3. NCCL 提供便捷封装函数 `ncclCommInitAll`，内部自动完成上述两步；
4. 单进程通过 Group API 统一为所有 GPU 启动 `ncclAllReduce` 核函数。

幻灯片（Slide 9）给出的 `ncclCommInitAll` 等价实现：

```c
ncclResult_t ncclCommInitAll(ncclComm_t* comm, int ndev, const int* devlist) {
    ncclUniqueId Id;
    ncclGetUniqueId(&Id);
    ncclGroupStart();
    for (int i = 0; i < ndev; i++) {
        cudaSetDevice(devlist[i]);
        ncclCommInitRank(comm + i, ndev, Id, i);
    }
    ncclGroupEnd();
}
```

### 4.3 完整示例一：单进程 4-GPU NCCL AllReduce（Slides 10–13）

以下代码完整还原自 Slides 10–13（来源：[NVIDIA NCCL User Guide — Examples](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/examples.html)）：

```c
#include <stdio.h>
#include "cuda_runtime.h"
#include "nccl.h"

#define CUDACHECK(cmd) do {                             \
  cudaError_t err = cmd;                                \
  if (err != cudaSuccess) {                             \
    printf("Failed: Cuda error %s:%d '%s'\n",           \
        __FILE__, __LINE__, cudaGetErrorString(err));   \
    exit(EXIT_FAILURE);                                 \
  }                                                     \
} while(0)

#define NCCLCHECK(cmd) do {                             \
  ncclResult_t res = cmd;                               \
  if (res != ncclSuccess) {                             \
    printf("Failed, NCCL error %s:%d '%s'\n",           \
        __FILE__, __LINE__, ncclGetErrorString(res));   \
    exit(EXIT_FAILURE);                                 \
  }                                                     \
} while(0)

int main(int argc, char* argv[])
{
  ncclComm_t comms[4];

  // managing 4 devices
  int nDev = 4;
  int size = 32 * 1024 * 1024;
  int devs[4] = { 0, 1, 2, 3 };

  // allocating and initializing device buffers
  float** sendbuff = (float**)malloc(nDev * sizeof(float*));
  float** recvbuff = (float**)malloc(nDev * sizeof(float*));
  cudaStream_t* s = (cudaStream_t*)malloc(sizeof(cudaStream_t) * nDev);

  for (int i = 0; i < nDev; ++i) {
    CUDACHECK(cudaSetDevice(i));
    CUDACHECK(cudaMalloc(sendbuff + i, size * sizeof(float)));
    CUDACHECK(cudaMalloc(recvbuff + i, size * sizeof(float)));
    CUDACHECK(cudaMemset(sendbuff[i], 1, size * sizeof(float)));
    CUDACHECK(cudaMemset(recvbuff[i], 0, size * sizeof(float)));
    CUDACHECK(cudaStreamCreate(s + i));
  }

  // initializing NCCL
  NCCLCHECK(ncclCommInitAll(comms, nDev, devs));

  // calling NCCL communication API. Group API is required when using
  // multiple devices per thread
  NCCLCHECK(ncclGroupStart());
  for (int i = 0; i < nDev; ++i)
    NCCLCHECK(ncclAllReduce((const void*)sendbuff[i], (void*)recvbuff[i],
                            size, ncclFloat, ncclSum, comms[i], s[i]));
  NCCLCHECK(ncclGroupEnd());

  // synchronizing on CUDA streams to wait for completion of NCCL operation
  for (int i = 0; i < nDev; ++i) {
    CUDACHECK(cudaSetDevice(i));
    CUDACHECK(cudaStreamSynchronize(s[i]));
  }

  // free device buffers
  for (int i = 0; i < nDev; ++i) {
    CUDACHECK(cudaSetDevice(i));
    CUDACHECK(cudaFree(sendbuff[i]));
    CUDACHECK(cudaFree(recvbuff[i]));
  }

  // finalizing NCCL
  for (int i = 0; i < nDev; ++i)
    ncclCommDestroy(comms[i]);

  printf("Success \n");
  return 0;
}
```

> **主讲人批注（Slide 13）**：“Note: I think they forget to free the memory on the host.”（官方文档示例只释放了设备端 `cudaFree`，遗漏了对主机侧 `malloc` 分配的指针数组 `sendbuff`、`recvbuff` 和 `s` 调用 `free()`，以及 `cudaStreamDestroy`。）

### 4.4 完整示例二：每 CPU 进程 1 张 GPU 的 NCCL AllReduce（Slide 14）

在多进程模式下（单线程仅控制单张 GPU），无需使用 `ncclGroupStart` / `ncclGroupEnd`：

```c
// get NCCL unique ID at rank 0 and broadcast it to all others
if (myRank == 0) ncclGetUniqueId(&id);
MPICHECK(MPI_Bcast((void *)&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));

// picking a GPU based on localRank, allocate device buffers
CUDACHECK(cudaSetDevice(localRank));
CUDACHECK(cudaMalloc(&sendbuff, size * sizeof(float)));
CUDACHECK(cudaMalloc(&recvbuff, size * sizeof(float)));
CUDACHECK(cudaStreamCreate(&s));

// initializing NCCL
NCCLCHECK(ncclCommInitRank(&comm, nRanks, id, myRank));

// communicating using NCCL
NCCLCHECK(ncclAllReduce((const void*)sendbuff, (void*)recvbuff, size,
                        ncclFloat, ncclSum, comm, s));

// completing NCCL operation by synchronizing on the CUDA stream
CUDACHECK(cudaStreamSynchronize(s));
```

---

## 五、Ring AllReduce 算法与 NCCL 设备内核源码逐行剖析（Slides 15–29）

### 5.1 两阶段分解：ReduceScatter + AllGather（Slide 15）

NCCL 中最经典的带宽最优算法 **Ring AllReduce** 将一次完整的 AllReduce 分解为两个连续阶段：

1. **阶段一：Reduce-Scatter（归约散播）**：所有 $P$ 张 GPU 按逻辑单向环连接，每张 GPU 的张量按块划分为 $P$ 个分片。经过 $P-1$ 步环形传递与累加，最终每张 GPU 各自持有其中**一个**分片的完全归约结果：`outY[i] = sum(inX[Y*count+i])`。
2. **阶段二：AllGather（全收集）**：各 GPU 将自己已经完成归约的那 1 个分片沿环继续传递 $P-1$ 步并直接覆盖写入目标槽位，最终所有 $P$ 张 GPU 都拼齐全部 $P$ 个分片的完整归约结果：`out[Y*count+i] = inY[i]`。

### 5.2 NCCL `runRing` 设备端内核初始化与外层循环（Slides 16–17）

Slides 16–17 展示了 NCCL 实际设备端 CUDA 内核函数 `runRing(ncclWorkElem *args)` 的前半部分源码，包括通道划分（`nChannels`）、分块大小（`chunkSize`、`minChunkSize`、`realChunkSize`）、偏移计算器（`calcOffset`）以及第 0 步发送逻辑：

```cpp
template<typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runRing(ncclWorkElem *args) {
  const int tid = threadIdx.x;
  const int nthreads = args->nWarps * WARP_SIZE;
  const int bid = args->bid;
  const int nChannels = args->nChannels;
  ncclRing *ring = &ncclShmem.channel.ring;
  int ringIx = ring->index;
  const ssize_t chunkSize = int(Proto::calcBytePerStep() / sizeof(T) *
      (Proto::Id == NCCL_PROTO_SIMPLE ? ALLREDUCE_CHUNKSTEPS : 1));
  const int nranks = ncclShmem.comm.nRanks;
  const ssize_t loopSize = nChannels * nranks * chunkSize;
  const ssize_t size = args->count;

  int minChunkSize;
  if (Proto::Id == NCCL_PROTO_LL)
    minChunkSize = nthreads * (Proto::calcBytePerGrain() / sizeof(T));
  if (Proto::Id == NCCL_PROTO_LL128) {
    // We should not need the final /2 but it makes performance much, much smoother. Might be a bug somewhere.
    minChunkSize = nthreads * (Proto::calcBytePerGrain() / sizeof(T)) / 2;
  }

  Primitives<T, RedOp, FanSymmetric<1>, 1, Proto, 0> prims
    (tid, nthreads, &ring->prev, &ring->next, args->sendbuff, args->recvbuff, args->redOpArg);

  for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
    ssize_t realChunkSize;
    if (Proto::Id == NCCL_PROTO_SIMPLE) {
      realChunkSize = min(chunkSize, divUp(size - gridOffset, nChannels * nranks));
      realChunkSize = roundUp(realChunkSize, (nthreads - WARP_SIZE) * sizeof(uint64_t) / sizeof(T));
    }
    else {
      realChunkSize = min(chunkSize, divUp(size - gridOffset, nChannels * nranks * minChunkSize) * minChunkSize);
    }
    realChunkSize = int(realChunkSize);

    auto calcOffset = [&]__device__(int chunk) -> ssize_t {
      if (Proto::Id == NCCL_PROTO_SIMPLE)
        return gridOffset + bid * nranks * realChunkSize + chunk * realChunkSize;
      else
        return gridOffset + (chunk * nChannels + bid) * realChunkSize;
    };
    auto modRanks = [&]__device__(int r) -> int {
      return r - (r >= nranks ? nranks : 0);
    };

    ssize_t offset;
    int nelem;
    int chunk;

    // step 0: push data to next GPU
    chunk = modRanks(ringIx + nranks - 1);
    offset = calcOffset(chunk);
    nelem = min(realChunkSize, size - offset);
    prims.send(offset, nelem);
```

关键工程细节说明：
- **多 Channel 并行**：整个张量按 `loopSize = nChannels * nranks * chunkSize` 切分为外层大循环，每个 CUDA Thread Block（`bid`）负责一个独立的 Ring Channel，实现多条并行逻辑环同时打满底层 NVLink / NIC 带宽。
- **协议自适应对齐**：`NCCL_PROTO_SIMPLE` 将 `realChunkSize` 对齐到工作线程（扣除 1 个控制 Warp：`nthreads - WARP_SIZE`）每次 64-bit（`uint64_t`）宽访存粒度的整数倍；`LL` / `LL128` 则按 `minChunkSize`（`calcBytePerGrain`）对齐。
- **环内通信器抽象**：`Primitives<T, RedOp, FanSymmetric<1>, 1, Proto, 0>` 绑定前驱 `&ring->prev` 与后继 `&ring->next`，表示每个节点固定 1 个上游接收端口与 1 个下游发送端口（对称扇入/扇出均为 1）。

### 5.3 Reduce-Scatter 阶段代码与 3-GPU 逐拍演进（Slides 18–25）

接着 `runRing` 执行 Reduce-Scatter 的中间 $k-2$ 步（Slide 20）与最终归约步 $k-1$（Slide 23，这里 $k = \text{nranks}$）：

```cpp
    // k-2 steps: reduce and copy to next GPU
    for (int j = 2; j < nranks; ++j) {
      chunk = modRanks(ringIx + nranks - j);
      offset = calcOffset(chunk);
      nelem = min(realChunkSize, size - offset);
      prims.recvReduceSend(offset, nelem);
    }

    // step k-1: reduce this buffer and data, which will produce the final
    // result that we store in this data and push to the next GPU
    chunk = ringIx + 0;
    offset = calcOffset(chunk);
    nelem = min(realChunkSize, size - offset);
    prims.directRecvReduceCopySend(offset, offset, nelem, /*postOp=*/true);
```

对应 Slides 18–25 中 3 张 GPU（单向环 $\text{GPU 0} \to \text{GPU 1} \to \text{GPU 2} \to \text{GPU 0}$）的逐拍状态演进（注：图示中每张卡初始发送与自身编号相同的槽位，即 GPU 0 发槽位 0、GPU 1 发槽位 1、GPU 2 发槽位 2，与 `runRing` 中 `modRanks(ringIx + nranks - 1)` 仅差循环索引重命名，算法本质完全等价）：

1. **初始状态（Slide 18）**：
   - GPU 0：`[A, B, C]`；GPU 1：`[D, E, F]`；GPU 2：`[G, H, I]`。
2. **Reduce-Scatter 第 1 步发送（Slide 19，对应 Step 0 `prims.send`）**：
   - GPU 0 将 $A$ 发送给 GPU 1；GPU 1 将 $E$ 发送给 GPU 2；GPU 2 将 $I$ 发送给 GPU 0。
3. **第 1 步接收并局部累加后的状态（Slide 21）**：
   - GPU 0：`[A, B, C+I]`；GPU 1：`[A+D, E, F]`；GPU 2：`[G, E+H, I]`。
4. **Reduce-Scatter 第 2 步发送（Slide 22，对应 $k=3$ 时的 `recvReduceSend` / 归约前传）**：
   - GPU 0 将 $C+I$ 发送给 GPU 1；GPU 1 将 $A+D$ 发送给 GPU 2；GPU 2 将 $E+H$ 发送给 GPU 0。
5. **Reduce-Scatter 完成状态（Slide 24，对应 Step $k-1$ `directRecvReduceCopySend(..., postOp=true)` 完成本地写回与后处理操作）**：
   - GPU 0：`[A, B+E+H, C+I]`（持有 **Chunk 1 完整和** $B+E+H$）；
   - GPU 1：`[A+D, E, C+F+I]`（持有 **Chunk 2 完整和** $C+F+I$）；
   - GPU 2：`[A+D+G, E+H, I]`（持有 **Chunk 0 完整和** $A+D+G$）。
   - 若归约操作为均值或带缩放因子的 `PreMulSum`，`postOp=true` 会在此处将最终归约结果写入目标缓冲区前执行一次后处理运算。

### 5.4 AllGather 阶段代码与 3-GPU 逐拍演进（Slides 25–29）

在 Reduce-Scatter 的最后一步 `directRecvReduceCopySend` 已经顺带将各卡刚刚算出的完整分片推送给了环上下游（Slide 25），紧接着执行 AllGather 的其余 $k-2$ 步转发与最后 1 步接收（Slide 26）：

```cpp
    // k-2 steps: copy to next GPU
    for (int j = 1; j < nranks - 1; ++j) {
      chunk = modRanks(ringIx + nranks - j);
      offset = calcOffset(chunk);
      nelem = min(realChunkSize, size - offset);
      prims.directRecvCopySend(offset, nelem);
    }

    // Make final copy from buffer to dest.
    chunk = modRanks(ringIx + 1);
    offset = calcOffset(chunk);
    nelem = min(realChunkSize, size - offset);
    prims.directRecv(offset, nelem);
  }
}
```

对应 Slides 25–29 的 AllGather 逐拍状态流转：

1. **AllGather 第 1 步发送（Slide 25）**：
   - GPU 0 将完整结果 $B+E+H$ 发送给 GPU 1；
   - GPU 1 将完整结果 $C+F+I$ 发送给 GPU 2；
   - GPU 2 将完整结果 $A+D+G$ 发送给 GPU 0。
2. **第 1 步直接覆盖写入后状态（Slide 27）**：
   - GPU 0：`[A+D+G, B+E+H, C+I]`；
   - GPU 1：`[A+D, B+E+H, C+F+I]`；
   - GPU 2：`[A+D+G, E+H, C+F+I]`。
3. **AllGather 第 2 步发送（Slide 28，对应 `directRecvCopySend` 转发与最终 `directRecv` 落盘）**：
   - GPU 0 将 $A+D+G$ 转发给 GPU 1；
   - GPU 1 将 $B+E+H$ 转发给 GPU 2；
   - GPU 2 将 $C+F+I$ 转发给 GPU 0。
4. **最终完成状态（Slide 29）**：
   - GPU 0、GPU 1、GPU 2 全部持有完全一致的最终结果：`[A+D+G, B+E+H, C+F+I]`。
   - **Slide 29 注记**：`Note: ring traversed in one direction.`（整条逻辑环沿单一方向遍历；在实际多通道运行中，NCCL 可同时建立正向与反向双环以充分利用双向全双工链路带宽）。

---

## 六、Tree AllReduce 内核源码、硬件拓扑与通信协议原语（Slides 30–32）

### 6.1 扩展主题与硬件网络拓扑（Slide 30）

Slide 30 梳理了 Ring AllReduce 之外影响分布式通信性能的关键系统维度：

- **其他 AllReduce 算法**：**Tree AllReduce**（显著降低大规模集群下的跳数延迟）。
- **其他集合原语**：Broadcast、Reduce、AllGather、ReduceScatter、All-to-All 等。
- **底层网络与互联拓扑（Network Topology）**：
  - **NVLink / NVSwitch**：机内高速 GPU 间直连与无阻塞全互联交换架构；
  - **InfiniBand / RoCE（RDMA over Converged Ethernet）**：机间高性能无损/低延迟 RDMA 网络（Slide 30 推荐参考资料：[NVIDIA Introduction to InfiniBand for End Users Whitepaper](https://network.nvidia.com/pdf/whitepapers/Intro_to_IB_for_End_Users.pdf)）；
  - **IP（TCP/IP Socket）**：无 RDMA 硬件时的通用回退通道。
- **集合通信底层原语层（Collective Operation Primitives）**：封装硬件拷贝、归约计算与跨卡同步协议的统一设备接口。

### 6.2 Tree AllReduce（Reduce + Broadcast）设备端内核源码（Slide 31）

与 Ring 的“ReduceScatter + AllGather”不同，**Tree AllReduce** 采用 **上行归约（Reduce） + 下行广播（Broadcast）** 两阶段架构。Slide 31 展示了 NCCL 设备端 Tree AllReduce 的完整核心代码（左右两栏分别为 Reduce 阶段与 Broadcast 阶段）：

#### 阶段一：上行 Reduce（从叶节点向根节点汇聚归约）

```cpp
{ // Reduce : max number of recv is 3, max number of send is 1 (binary tree + local)
  Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_TREE_ARITY, 1>, /*Direct=*/0, Proto, 0> prims
    (tid, nthreads, tree->down, &tree->up, args->sendbuff, args->recvbuff, args->redOpArg);
  if (tree->up == -1) {
    for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
      ssize_t offset = gridOffset + bid * int(chunkSize);
      int nelem = min(chunkSize, size - offset);
      prims.recvReduceCopy(offset, offset, nelem, /*postOp=*/true);
    }
  }
  else if (tree->down[0] == -1) {
    for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
      ssize_t offset = gridOffset + bid * int(chunkSize);
      int nelem = min(chunkSize, size - offset);
      prims.send(offset, nelem);
    }
  }
  else {
    for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
      ssize_t offset = gridOffset + bid * int(chunkSize);
      int nelem = min(chunkSize, size - offset);
      prims.recvReduceSend(offset, nelem);
    }
  }
}
```

#### 阶段二：下行 Broadcast（从根节点向所有子节点分发结果）

```cpp
{ // Broadcast : max number of recv is 1, max number of send is 3 (binary tree + local)
  Primitives<T, RedOp, FanAsymmetric<1, NCCL_MAX_TREE_ARITY>, /*Direct=*/1, Proto, 0> prims
    (tid, nthreads, &tree->up, tree->down, args->sendbuff, args->recvbuff, args->redOpArg);
  if (tree->up == -1) {
    for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
      ssize_t offset = gridOffset + bid * int(chunkSize);
      int nelem = min(chunkSize, size - offset);
      prims.directSendFromOutput(offset, nelem);
    }
  }
  else if (tree->down[0] == -1) {
    for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
      ssize_t offset = gridOffset + bid * int(chunkSize);
      int nelem = min(chunkSize, size - offset);
      prims.directRecv(offset, nelem);
    }
  }
  else {
    for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
      ssize_t offset = gridOffset + bid * int(chunkSize);
      int nelem = min(chunkSize, size - offset);
      prims.directRecvCopySend(offset, nelem);
    }
  }
}
```

- **角色分派清晰**：
  - **根节点（`tree->up == -1`）**：Reduce 阶段接收所有子节点数据并与本地输入归约后写入 `recvbuff`（`recvReduceCopy(..., postOp=true)`）；Broadcast 阶段直接从输出缓冲区向子节点发送（`directSendFromOutput`）。
  - **叶节点（`tree->down[0] == -1`）**：Reduce 阶段仅向上发送本地数据（`send`）；Broadcast 阶段仅接收最终结果（`directRecv`）。
  - **中间节点**：Reduce 阶段接收子节点并归约后继续上传（`recvReduceSend`）；Broadcast 阶段接收父节点结果写入本地并同步向下转发（`directRecvCopySend`）。
- **非对称扇入/扇出模板**：`FanAsymmetric<NCCL_MAX_TREE_ARITY, 1>` 与 `FanAsymmetric<1, NCCL_MAX_TREE_ARITY>`（`NCCL_MAX_TREE_ARITY = 3`，支持二叉树及本地节点组合）。
- 幻灯片推荐延伸博客：NVIDIA Developer Blog — *Massively Scale Your Deep Learning Training with NCCL 2.4*（双二叉树 Double Binary Trees 算法详解）。

### 6.3 集合通信原语（Prims）与三种同步协议（Slide 32）

NCCL 将跨 GPU 的数据传输、规约计算与同步握手统一抽象为 **Primitives（`prims`）** 成员函数（如 `prims.send`、`prims.recvReduceSend`、`prims.directRecvCopySend` 等），并在底层以**三种不同的同步协议（Protocols）**实现：

1. **Simple（简单高带宽协议）**：
   - 采用显式内存屏障（Memory Fence）与独立 Head/Tail 标志位同步，传输通道内 100% 承载有效数据载荷，在大数据量传输时可达到最高物理链路带宽，但同步延迟较高。
2. **LL（Low Latency，低延迟协议）**：
   - 利用硬件对 **8 字节存储的原子性**，将每个 8 字节数据包拆分为 **4 字节有效数据 + 4 字节同步标志位（Flag）** 内联打包发送；接收端仅需轮询 Flag 即可确认数据就绪，无需额外的全局内存栅栏往返，显著降低小消息延迟（代价值为带宽利用率上限为 50%）。
3. **LL128（Low Latency 128-Byte，128 字节低延迟高带宽协议）**：
   - 利用 NVLink 等现代互联硬件对 **128 字节缓存行存储的原子有序性**，将每 128 字节数据包划分为 **120 字节有效数据 + 8 字节同步标志位（Flag）**；兼具接近 LL 的超低延迟与高达 $120 / 128 = 93.75\%$ 的线缆有效带宽利用率。

- **算法 × 协议组合空间**：正如 Slide 32 指出，NCCL 中 AllReduce 具备 **3 种算法 × 3 种协议 = 共 9 种执行路径**（在讲义对应的 NCCL 2.x 版本中，3 种核心算法为 Ring、Tree 与 CollNet；现代 Hopper/Blackwell 架构上进一步扩展了 NVSwitch 硬件多播与网内归约算法 NVLS）。NCCL 会在初始化和每次调度时根据消息体积、集群拓扑与带宽延迟代价模型自动择优选取最优的（Algorithm, Protocol）组合。
