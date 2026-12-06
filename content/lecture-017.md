本讲由 [Dan Johnson](https://physbam.stanford.edu/~dansj/) 主讲，围绕 **NVIDIA 集合通信库（NCCL）** 展开，依次拆解多 GPU 通信原语、PyTorch 分布式数据并行（DDP）的底层调用链路、NCCL C API 与通信器初始化模式、设备端 **Ring AllReduce** 内核逐拍推演，以及 **Tree AllReduce** 与 **Simple / LL / LL128** 三种底层同步协议。上游配套源码文件为 `ddp_simple.py` 与 `ddp_example.py`（注：上游 `README.md` 误将日期写作 `5/4/2012`，实际为 2024 年 5 月 4 日讲座）。

---

## 一、课程主题与 NCCL 通信原语概览

### Slide 01 · GPU 集合通信与 NCCL

![Slide 01：GPU 集合通信与 NCCL](/assets/slides/lecture-017/slide-01.jpg)

- **讲题**：GPU 集合通信（NCCL，GPU Collective Communication）
- **主讲人**：Dan Johnson
- **讲义核心问题**（上游 `README.md` 摘要）：NCCL 实现了 GPU 之间的高速数据通信，是分布式训练的关键基础设施。本讲回答三个核心问题：NCCL 是什么、为什么分布式训练需要 NCCL，以及它在底层是如何工作的。

### Slide 02 · NCCL 概览与通信原语分类

![Slide 02：NCCL 概览与通信原语分类](/assets/slides/lecture-017/slide-02.jpg)

本页概括了 NCCL 的定位、所支持的通信原语分类以及 AllGather 操作示意图：

- **全称**：NVIDIA 集合通信库（NVIDIA Collective Communications Library）
- **核心作用**：为多张 GPU 之间提供高速的数据通信通道
- **通信模式分类**：面向 GPU 的**点对点**（Point-to-point，图中蓝色标注）与**集合通信**（Collective，图中绿色标注）操作：
  - **点对点通信原语（蓝色）**：
    - `Scatter`（散播）：将单个根节点的连续缓冲区切片并分别发送到各 Rank；
    - `Gather`（收集）：将各 Rank 的本地数据收集并拼接到指定根节点；
    - `All-to-all`（全对全交换）：每个 Rank 分别向所有其他 Rank 发送独立分片并接收对应分片。
  - **集合通信原语（绿色）**：
    - `AllReduce`（全归约）：对所有 Rank 的输入逐元素归约，并将相同的归约结果写入每个 Rank；
    - `Broadcast`（广播）：将指定根节点的数据复制到通信组内所有 Rank；
    - `Reduce`（归约）：对所有 Rank 的输入逐元素归约，结果仅保留在指定根节点；
    - `AllGather`（全收集）：收集各 Rank 的本地片段并按 Rank 顺序拼接，最终所有 Rank 均持有完整结果；
    - `ReduceScatter`（归约散播）：先跨 Rank 逐元素归约，再将归约结果按份切分并分散写入各 Rank。

**插图解析（AllGather 示意图）**：

- 图中展示 4 张卡（`rank 0` 至 `rank 3`）执行 `AllGather` 前后的数据分布：操作前，`rank 0` 持有蓝色块 `in0`，`rank 1` 持有红色块 `in1`，`rank 2` 持有绿色块 `in2`，`rank 3` 持有黄色块 `in3`；操作后，4 个 Rank 均持有按 Rank 顺序从上到下堆叠的完整输出缓冲区 `out`（依次为蓝、红、绿、黄四块）。
- 图中公式与图注：`out[Y*count+i] = inY[i]`；**AllGather 操作**：每个 Rank 均按 Rank 顺序接收来自所有 Rank 的数据聚合结果。
- **图片来源**：[NVIDIA NCCL User Guide — Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

### Slide 03 · AllReduce 操作前后数据状态

![Slide 03：AllReduce 操作前后数据状态](/assets/slides/lecture-017/slide-03.jpg)

本页以 3 张 GPU（`GPU 0`、`GPU 1`、`GPU 2`）为例，直观对比执行求和语义 `AllReduce` 操作前（`Before`）与操作后（`After`）的设备内存状态。每张 GPU 本地均持有 3 个数据分块（Chunk）：

| 分块槽位 | 操作前 · GPU 0 | 操作前 · GPU 1 | 操作前 · GPU 2 | 操作后 · GPU 0 | 操作后 · GPU 1 | 操作后 · GPU 2 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 槽位 0 | $A$ | $D$ | $G$ | $A+D+G$ | $A+D+G$ | $A+D+G$ |
| 槽位 1 | $B$ | $E$ | $H$ | $B+E+H$ | $B+E+H$ | $B+E+H$ |
| 槽位 2 | $C$ | $F$ | $I$ | $C+F+I$ | $C+F+I$ | $C+F+I$ |

操作完成后，所有参与通信的 GPU 在每个分块槽位上均获得全局逐元素求和的完全一致副本。

---

## 二、为什么需要 NCCL：PyTorch DDP 与底层调用链路

### Slide 04 · 分布式数据并行（DDP）数据流示意

![Slide 04：分布式数据并行数据流示意](/assets/slides/lecture-017/slide-04.jpg)

- **核心问题**：为什么需要 NCCL？
- **示例场景**：分布式数据并行（Distributed Data Parallel, DDP）模型训练示例。

**架构图解析**：

1. **数据切分**：左侧全局输入批次（`Data`）被划分为互不重叠的两份子批次 $x_0$ 与 $x_1$，分别送入 `GPU 0` 和 `GPU 1`。
2. **独立前向与反向计算**：两张 GPU 上各自维护一份相同的模型副本（`Model`）：
   - `GPU 0` 接收 $x_0$，前向计算出输出 $y_0$，反向计算出本地梯度（`Local Gradients`）；
   - `GPU 1` 接收 $x_1$，前向计算出输出 $y_1$，反向计算出本地梯度（`Local Gradients`）。
3. **跨卡梯度同步（NCCL AllReduce）**：图中两条交叉箭头标注 `NCCL AllReduce`，将 `GPU 0` 与 `GPU 1` 的 `Local Gradients` 汇总求平均，在两张卡上同时产出完全一致的全局平均梯度（`Avg. Gradients`）。
4. **同步参数更新**：两张卡各自基于相同的 `Avg. Gradients` 执行优化器步进，得到同步一致的更新后模型（`Updated Model`）。

### Slide 05 · 极简线性模型 DDP 演示（ddp_simple.py）

![Slide 05：极简线性模型 DDP 演示](/assets/slides/lecture-017/slide-05.jpg)

- **核心问题**：为什么需要 NCCL？
- **分布式数据并行（DDP）模型示例**：
  - **极简模型**：$y = w \cdot 7 \cdot x$
    - $w$ 是可训练参数，必须在所有 Rank 之间保持完全一致；
    - $x$ 是模型输入，在不同 Rank 上取值互不相同。
  - **演示代码**：`ddp_simple.py`

**右侧数值流转图解析**：

- 全局输入 `Data` 分为 `0`（送入 `GPU 0`）与 `1`（送入 `GPU 1`），两张卡初始模型均为 $w = 5,\ y = 7wx$：
  - **GPU 0**：输入 $x_0 = 0$，前向输出 $y_0 = 0$，本地梯度 $\frac{\partial y_0}{\partial w} = 0$；
  - **GPU 1**：输入 $x_1 = 1$，前向输出 $y_1 = 35$，本地梯度 $\frac{\partial y_1}{\partial w} = 7$。
- **NCCL AllReduce**：交叉汇总两张卡的本地梯度并取均值，得到 $\frac{\partial y}{\partial w} = \frac{0 + 7}{2} = 3.5$，同时写回两张卡用于产出一致的 `Updated Model`。

**左侧终端实测输出**：

```text
rank 0: y=w*7*x: 0.0=5.0*7*0.0
rank 0: dy/dw=7*x: 0.0
rank 1: y=w*7*x: 35.0=5.0*7*1.0
rank 1: dy/dw=7*x: 7.0
rank 0: reduced dy/dw: 3.5
rank 1: reduced dy/dw: 3.5
```

**上游配套完整源码（`ddp_simple.py`）**：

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

### Slide 06 · PyTorch 如何调度 NCCL 与独立 CUDA Stream

![Slide 06：PyTorch 如何调度 NCCL 与独立 CUDA Stream](/assets/slides/lecture-017/slide-06.jpg)

本页展示真实多层训练脚本的性能追踪视图，并引出 CUDA Stream 的作用：

- **PyTorch 如何使用 NCCL？**
  - 训练示例（`ddp_example.py`）
  - 查看本示例导出的 Profiler Trace
  - 用户脚本中并未显式编写通信调用，但底层代码已经自动触发了 NCCL AllReduce
  - **补充话题：CUDA Stream**
    - 什么是 CUDA Stream？（GPU 上的有序操作队列：同一流内内核严格按入队顺序串行执行，不同流之间在硬件资源允许且无显式同步依赖时可以并发执行。）
    - 为什么 AllReduce 必须运行在专属的独立 Stream 上？（避免被阻塞在默认计算流的末尾，从而让已经就绪的深层梯度桶在独立通信流上立即发起跨卡归约，与浅层的反向 GEMM 计算实现时间重叠。）
  - **延伸阅读博客**：[https://siboehm.com/articles/22/data-parallel-training](https://siboehm.com/articles/22/data-parallel-training)

**底部 Chrome Trace 时序图解析**：

- **`stream 7`（默认计算流）**：时间轴从左到右依次执行数据/分布生成内核（紫色 `Dist...` 与下方青色 `maxw...`），随后连续执行多层前反向矩阵乘核函数（交替出现的绿色 `sgemm_128x12...` / `sgemm_128x128x...` 与洋红色 `sgemm_128x1...` / `sgemm_128x12...`），最后执行优化器更新（蓝色 `Op...`）并进入下一轮迭代的 `Distr...`。
- **`stream 14`（NCCL 独立通信流）**：在 `stream 7` 仍在执行中间层与浅层的 `sgemm` 反向计算时，`stream 14` 异步并发启动了 3 段 `nccl:all_reduce`（底层对应绿色 `ncclKernel_AllRe...` / `ncclKernel_AllReduc...` 内核），清晰呈现了**通信与反向计算重叠**（Overlap）的硬件执行特征，并在优化器步进 `Op...` 开始前全部同步汇合。

**上游配套完整源码（`ddp_example.py`）**：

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

### Slide 07 · PyTorch DDP 底层机制

![Slide 07：PyTorch DDP 底层机制](/assets/slides/lecture-017/slide-07.jpg)

本页直接引用 PyTorch 官方 DDP 设计文档，揭示了 `y.backward()` 隐式触发 NCCL 的内部机制：

- **官方原话完整翻译**：
  > “DDP 在构造阶段注册 autograd hook（自动求导钩子）以触发梯度同步……当某一个梯度桶（bucket）就绪时，Reducer 会针对该桶启动一次异步 AllReduce，计算跨所有进程的梯度均值……当所有操作完成后，平均后的梯度会被写入全部参数的 `param.grad` 字段。因此，在反向传播结束后，不同 DDP 进程中同一对应参数的 `grad` 字段应当完全一致。”
  - 出处：[https://pytorch.org/docs/master/notes/ddp.html](https://pytorch.org/docs/master/notes/ddp.html)
- **多通信后端支持**：底层可切换不同的通信后端，包括 `NCCL`、`MPI` 与 `Gloo`。
- **C++ 调用入口**：NCCL C API 由 `Reducer` 通过 `ProcessGroupNCCL.cpp` 发起调用。

---

## 三、NCCL C API 与 Communicator 编程实践

### Slide 08 · ncclAllReduce 函数签名与语义

![Slide 08：ncclAllReduce 函数签名与语义](/assets/slides/lecture-017/slide-08.jpg)

本页展示了 NCCL 官方文档中 `ncclAllReduce` 的 C 语言接口定义与行为说明：

```c
ncclResult_t ncclAllReduce(
    const void* sendbuff,
    void* recvbuff,
    size_t count,
    ncclDataType_t datatype,
    ncclRedOp_t op,
    ncclComm_t comm,
    cudaStream_t stream
);
```

- **接口语义**：使用归约操作 `op` 对每个 Rank 上 `sendbuff` 中长度为 `count`（元素类型为 `datatype`）的数据数组执行全局归约，并在每个 Rank 的 `recvbuff` 中留下完全一致的归约结果副本；该操作异步提交至 CUDA 流 `stream` 上的通信器 `comm`。
- **原地执行（In-place）**：当 `sendbuff == recvbuff` 时，操作以原地方式执行。

### Slide 09 · Communicator 对象的两种初始化模式

![Slide 09：Communicator 对象的两种初始化模式](/assets/slides/lecture-017/slide-09.jpg)

本页对比了构建 NCCL 通信器对象（`ncclComm_t`）的两种常见部署范式及对应 C 代码片段：

- **模式一：每 CPU 进程管理 1 张 GPU（1 GPU per CPU process）**
  - 由 Root 进程（Rank 0）生成全局唯一的 `uniqueId`；
  - 将该 `id` 广播给所有其他进程（例如借助 MPI）；
  - 所有进程使用相同的 `id` 与各自唯一的 `rank` 初始化本地通信器；
  - 随后每个进程各自启动 `AllReduce` 内核。

  对应右侧上方代码片段：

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

- **模式二：单 CPU 进程管理多张 GPU（Multiple GPUs on 1 CPU process）**
  - 直接生成 `uniqueId`（位于同一进程地址空间内，无需广播）；
  - 通过循环依次初始化每个 Rank 对应的通信器；
  - NCCL 提供封装函数 `ncclCommInitAll`，自动为你完成上述两步；
  - 由单个 CPU 进程统一启动所有 GPU 上的 `AllReduce` 内核。

  对应右侧下方代码片段（`ncclCommInitAll` 的等价实现）：

  ```c
  ncclResult_t ncclCommInitAll(ncclComm_t* comm, int ndev, const int* devlist) {
    ncclUniqueId Id;
    ncclGetUniqueId(&Id);
    ncclGroupStart();
    for (int i=0; i<ndev; i++) {
      cudaSetDevice(devlist[i]);
      ncclCommInitRank(comm+i, ndev, Id, i);
    }
    ncclGroupEnd();
  }
  ```

### Slide 10 · 单进程 AllReduce 示例（一）：头文件与错误检查宏

![Slide 10：单进程 AllReduce 示例之头文件与错误检查宏](/assets/slides/lecture-017/slide-10.jpg)

本页起分 4 页展示单进程控制多张 GPU 执行 `ncclAllReduce` 的完整官方示例。第一部分包含头文件引入以及 CUDA / NCCL 状态码检查宏：

```c
#include <stdio.h>
#include "cuda_runtime.h"
#include "nccl.h"

#define CUDACHECK(cmd) do {                             \
  cudaError_t err = cmd;                                \
  if (err != cudaSuccess) {                             \
    printf("Failed: Cuda error %s:%d '%s'\n",           \
        __FILE__,__LINE__,cudaGetErrorString(err));     \
    exit(EXIT_FAILURE);                                 \
  }                                                     \
} while(0)

#define NCCLCHECK(cmd) do {                             \
  ncclResult_t res = cmd;                               \
  if (res != ncclSuccess) {                             \
    printf("Failed, NCCL error %s:%d '%s'\n",           \
        __FILE__,__LINE__,ncclGetErrorString(res));     \
    exit(EXIT_FAILURE);                                 \
  }                                                     \
} while(0)
```

- **来源**：[https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/examples.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/examples.html)

### Slide 11 · 单进程 AllReduce 示例（二）：多设备缓冲区与流初始化

![Slide 11：单进程 AllReduce 示例之设备缓冲区与流初始化](/assets/slides/lecture-017/slide-11.jpg)

第二部分定义 `main` 函数入口，配置管理的 4 张 GPU（设备号 `0, 1, 2, 3`，单卡元素量 `32 * 1024 * 1024` 个 `float`），并在主机端分配指针数组后循环为每张卡分配设备端发送/接收缓冲区、清零或赋初值以及创建独立 CUDA Stream：

```c
int main(int argc, char* argv[])
{
  ncclComm_t comms[4];

  //managing 4 devices
  int nDev = 4;
  int size = 32*1024*1024;
  int devs[4] = { 0, 1, 2, 3 };

  //allocating and initializing device buffers
  float** sendbuff = (float**)malloc(nDev * sizeof(float*));
  float** recvbuff = (float**)malloc(nDev * sizeof(float*));
  cudaStream_t* s = (cudaStream_t*)malloc(sizeof(cudaStream_t)*nDev);

  for (int i = 0; i < nDev; ++i) {
    CUDACHECK(cudaSetDevice(i));
    CUDACHECK(cudaMalloc(sendbuff + i, size * sizeof(float)));
    CUDACHECK(cudaMalloc(recvbuff + i, size * sizeof(float)));
    CUDACHECK(cudaMemset(sendbuff[i], 1, size * sizeof(float)));
    CUDACHECK(cudaMemset(recvbuff[i], 0, size * sizeof(float)));
    CUDACHECK(cudaStreamCreate(s+i));
  }
```

- **来源**：[https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/examples.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/examples.html)

### Slide 12 · 单进程 AllReduce 示例（三）：NCCL 初始化、分组调用与流同步

![Slide 12：单进程 AllReduce 示例之通信调用与流同步](/assets/slides/lecture-017/slide-12.jpg)

第三部分通过 `ncclCommInitAll` 初始化 4 张卡的通信器，使用 `ncclGroupStart` / `ncclGroupEnd` 分组下发 4 张卡的 `ncclAllReduce`（单线程驱动多设备时必须使用 Group API，避免阻塞死锁），最后遍历所有设备的 CUDA Stream 同步等待通信完成：

```c
  //initializing NCCL
  NCCLCHECK(ncclCommInitAll(comms, nDev, devs));

  //calling NCCL communication API. Group API is required when using
  //multiple devices per thread
  NCCLCHECK(ncclGroupStart());
  for (int i = 0; i < nDev; ++i)
    NCCLCHECK(ncclAllReduce((const void*)sendbuff[i], (void*)recvbuff[i], size, ncclFloat, ncclSum,
        comms[i], s[i]));
  NCCLCHECK(ncclGroupEnd());

  //synchronizing on CUDA streams to wait for completion of NCCL operation
  for (int i = 0; i < nDev; ++i) {
    CUDACHECK(cudaSetDevice(i));
    CUDACHECK(cudaStreamSynchronize(s[i]));
  }
```

- **来源**：[https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/examples.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/examples.html)

### Slide 13 · 单进程 AllReduce 示例（四）：资源释放与主讲人批注

![Slide 13：单进程 AllReduce 示例之资源释放与批注](/assets/slides/lecture-017/slide-13.jpg)

第四部分释放各 GPU 上的显存缓冲区并销毁 NCCL 通信器，打印 `Success` 后退出程序：

```c
  //free device buffers
  for (int i = 0; i < nDev; ++i) {
    CUDACHECK(cudaSetDevice(i));
    CUDACHECK(cudaFree(sendbuff[i]));
    CUDACHECK(cudaFree(recvbuff[i]));
  }

  //finalizing NCCL
  for(int i = 0; i < nDev; ++i)
    ncclCommDestroy(comms[i]);

  printf("Success \n");
  return 0;
}
```

- **主讲人批注（右下角文字）**：`Note: I think they forget to free the memory on the host.`（注：我认为官方文档示例忘记释放主机端通过 `malloc` 分配的内存，即 `sendbuff`、`recvbuff` 和 `s` 指针数组。）
- **来源**：[https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/examples.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/examples.html)

### Slide 14 · 多进程（每 CPU 进程 1 张 GPU）AllReduce 示例

![Slide 14：多进程每卡一进程 AllReduce 示例](/assets/slides/lecture-017/slide-14.jpg)

本页展示更贴近多机多卡分布式训练的“每 CPU 进程管理 1 张 GPU”范式核心代码。由于每个进程/线程仅控制单张 GPU，因此直接调用 `ncclAllReduce` 即可，无需包裹 `ncclGroupStart` / `ncclGroupEnd`：

```c
//get NCCL unique ID at rank 0 and broadcast it to all others
if (myRank == 0) ncclGetUniqueId(&id);
MPICHECK(MPI_Bcast((void *)&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD));

//picking a GPU based on localRank, allocate device buffers
CUDACHECK(cudaSetDevice(localRank));
CUDACHECK(cudaMalloc(&sendbuff, size * sizeof(float)));
CUDACHECK(cudaMalloc(&recvbuff, size * sizeof(float)));
CUDACHECK(cudaStreamCreate(&s));

//initializing NCCL
NCCLCHECK(ncclCommInitRank(&comm, nRanks, id, myRank));

//communicating using NCCL
NCCLCHECK(ncclAllReduce((const void*)sendbuff, (void*)recvbuff, size, ncclFloat, ncclSum,
    comm, s));

//completing NCCL operation by synchronizing on the CUDA stream
CUDACHECK(cudaStreamSynchronize(s));
```

- **来源**：[https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/examples.html](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/examples.html)

---

## 四、Ring AllReduce 算法原理与设备端内核逐拍推演

### Slide 15 · Ring AllReduce 两阶段分解：ReduceScatter 与 AllGather

![Slide 15：Ring AllReduce 两阶段分解](/assets/slides/lecture-017/slide-15.jpg)

本页从通信原语组合的视角拆解 **Ring AllReduce**：一次完整的 `AllReduce` 等价于串联执行 **ReduceScatter** 与 **AllGather** 两个阶段。

1. **上半图 · Reduce-Scatter（归约散播）**：
   - 操作前：`rank 0` 至 `rank 3` 分别持有完整的 4 份分片输入缓冲区 `in0`（蓝）、`in1`（红）、`in2`（绿）、`in3`（黄）。
   - 操作后：所有输入按槽位跨 Rank 逐元素归约，且每个 Rank 仅保留归约结果中的对应 1 份子块（`rank 0` 保留 `out0`，`rank 1` 保留 `out1`，`rank 2` 保留 `out2`，`rank 3` 保留 `out3`）。
   - 图中公式与图注：`outY[i] = sum(inX[Y*count+i])`；**Reduce-Scatter 操作**：输入值跨所有 Rank 归约，每个 Rank 接收最终结果的一个子部分。
2. **下半图 · AllGather（全收集）**：
   - 操作前：`rank 0` 至 `rank 3` 分别持有自己的单份子块 `in0` 至 `in3`（正好承接 Reduce-Scatter 的输出）。
   - 操作后：各 Rank 将自己持有的已完成归约的子块收集并按 Rank 顺序拼装，最终 4 张卡均持有完整的归约结果 `out`。
   - 图中公式与图注：`out[Y*count+i] = inY[i]`；**AllGather 操作**：每个 Rank 按 Rank 顺序接收来自所有 Rank 的数据聚合结果。

### Slide 16 · runRing 内核源码（一）：通道配置、分块粒度与 Primitives 初始化

![Slide 16：runRing 内核初始化源码](/assets/slides/lecture-017/slide-16.jpg)

本页直接展示 NCCL 设备端 CUDA 内核函数 `runRing(ncclWorkElem *args)` 的前半段真实源码：

```cpp
template<typename T, typename RedOp, typename Proto>
__device__ __forceinline__ void runRing(ncclWorkElem *args) {
  const int tid = threadIdx.x;
  const int nthreads = args->nWarps*WARP_SIZE;
  const int bid = args->bid;
  const int nChannels = args->nChannels;
  ncclRing *ring = &ncclShmem.channel.ring;
  int ringIx = ring->index;
  const ssize_t chunkSize = int(Proto::calcBytePerStep()/sizeof(T) * (Proto::Id == NCCL_PROTO_SIMPLE ? ALLREDUCE_CHUNKSTEPS : 1));
  const int nranks = ncclShmem.comm.nRanks;
  const ssize_t loopSize = nChannels*nranks*chunkSize;
  const ssize_t size = args->count;

  int minChunkSize;
  if (Proto::Id == NCCL_PROTO_LL)
    minChunkSize = nthreads*(Proto::calcBytePerGrain()/sizeof(T));
  if (Proto::Id == NCCL_PROTO_LL128) {
    // We should not need the final /2 but it makes performance much, much smoother. Might be a bug somewhere.
    minChunkSize = nthreads*(Proto::calcBytePerGrain()/sizeof(T))/2;
  }

  Primitives<T, RedOp, FanSymmetric<1>, 1, Proto, 0> prims
    (tid, nthreads, &ring->prev, &ring->next, args->sendbuff, args->recvbuff, args->redOpArg);
```

**源码关键点解析**：

- **多通道并行参数**：`bid` 为当前 Thread Block 对应的通道编号，`nChannels` 为并行逻辑环（Channel）总数；`ringIx = ring->index` 表示当前 GPU 在环中的逻辑位置，`nranks` 为通信组总卡数。
- **单轮网格覆盖量**：`loopSize = nChannels * nranks * chunkSize`，表示所有通道协同完成一轮完整 Ring AllReduce 所处理的元素总数。
- **协议分块对齐**：针对低延迟协议 `NCCL_PROTO_LL` 和 `NCCL_PROTO_LL128`，根据线程数与单粒度字节数计算 `minChunkSize`（源码注释中特别提到 `LL128` 末尾的 `/2` 理论上不需要，但能让性能表现平滑得多，暗示底层可能存在某处隐患）。
- **通信原语实例化**：构造对称扇入/扇出为 1 的 `Primitives<T, RedOp, FanSymmetric<1>, 1, Proto, 0>` 对象 `prims`，绑定环上前驱 `&ring->prev`、后继 `&ring->next`、输入输出指针及归约操作附加参数。

### Slide 17 · runRing 内核源码（二）：外层网格循环、偏移计算与 Step 0 发送

![Slide 17：runRing 外层循环与 Step 0 发送源码](/assets/slides/lecture-017/slide-17.jpg)

本页紧接 Slide 16，展示 `runRing` 的外层网格切分循环、实际分块尺寸对齐、`calcOffset` / `modRanks` 辅助闭包以及 **Step 0（首次发送）** 代码：

```cpp
  for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
    ssize_t realChunkSize;
    if (Proto::Id == NCCL_PROTO_SIMPLE) {
      realChunkSize = min(chunkSize, divUp(size-gridOffset, nChannels*nranks));
      realChunkSize = roundUp(realChunkSize, (nthreads-WARP_SIZE)*sizeof(uint64_t)/sizeof(T));
    }
    else
      realChunkSize = min(chunkSize, divUp(size-gridOffset, nChannels*nranks*minChunkSize)*minChunkSize);
    realChunkSize = int(realChunkSize);

    auto calcOffset = [&]__device__(int chunk)->ssize_t {
      if (Proto::Id == NCCL_PROTO_SIMPLE)
        return gridOffset + bid*nranks*realChunkSize + chunk*realChunkSize;
      else
        return gridOffset + (chunk*nChannels + bid)*realChunkSize;
    };
    auto modRanks = [&]__device__(int r)->int {
      return r - (r >= nranks ? nranks : 0);
    };

    ssize_t offset;
    int nelem;
    int chunk;

    // step 0: push data to next GPU
    chunk = modRanks(ringIx + nranks-1);
    offset = calcOffset(chunk);
    nelem = min(realChunkSize, size-offset);
    prims.send(offset, nelem);
```

**源码关键点解析**：

- **动态尾部对齐（`realChunkSize`）**：当剩余数据量 `size - gridOffset` 不足一整轮 `loopSize` 时缩减单块大小；`Simple` 协议下向上对齐至工作线程（扣除 1 个控制 Warp 后）单次 64-bit（`uint64_t`）宽访存粒度的整数倍，`LL` / `LL128` 协议则按 `minChunkSize` 倍数对齐。
- **地址映射（`calcOffset`）与无除法取模（`modRanks`）**：`Simple` 协议按通道连续排布（`bid * nranks + chunk`），`LL`/`LL128` 按分块交错排布（`chunk * nChannels + bid`）；`modRanks` 用一次条件减法替代昂贵的整数取模指令。
- **Step 0**：每张 GPU 选定初始分块 `modRanks(ringIx + nranks - 1)`，调用 `prims.send(offset, nelem)` 将本地该分块推送给环上的下一张 GPU。

### Slide 18 · 3-GPU Ring AllReduce 推演：初始内存布局

![Slide 18：3-GPU Ring AllReduce 初始内存布局](/assets/slides/lecture-017/slide-18.jpg)

本页开始用 3 张 GPU 组成的单向逻辑环（$\text{GPU 0} \to \text{GPU 1} \to \text{GPU 2} \to \text{GPU 0}$）逐拍演示 Ring AllReduce 的执行过程。初始状态下各 GPU 本地数据分块如下：

| 分块槽位 | GPU 0 | GPU 1 | GPU 2 |
| :---: | :---: | :---: | :---: |
| 槽位 0 | $A$ | $D$ | $G$ |
| 槽位 1 | $B$ | $E$ | $H$ |
| 槽位 2 | $C$ | $F$ | $I$ |

（注：图示中每张 GPU 从与自身编号一致的槽位起发，与 `runRing` 源码中从 `ringIx + nranks - 1` 起发仅差循环槽位编号旋转，算法通信与归约逻辑完全等价。）

### Slide 19 · Reduce-Scatter 第 1 步发送（Step 0：prims.send）

![Slide 19：Reduce-Scatter 第 1 步发送](/assets/slides/lecture-017/slide-19.jpg)

本页对应 `runRing` 中 Step 0 的 `prims.send(offset, nelem)`，各 GPU 同时沿单向环将各自 1 个分块发送给下游邻居：

- **GPU 0 → GPU 1**：发送槽位 0 的 $A$（指向 GPU 1 的槽位 0，当前值为 $D$）；
- **GPU 1 → GPU 2**：发送槽位 1 的 $E$（指向 GPU 2 的槽位 1，当前值为 $H$）；
- **GPU 2 → GPU 0**：发送槽位 2 的 $I$（底部环回箭头指向 GPU 0 的槽位 2，当前值为 $C$）。

三条链路在同一通信拍内并发传输，没有链路空闲。

### Slide 20 · runRing 内核源码（三）：中间 k-2 步归约前传

![Slide 20：runRing 中间 k-2 步归约前传源码](/assets/slides/lecture-017/slide-20.jpg)

本页展示 Reduce-Scatter 阶段中紧接 Step 0 之后的中间 $k - 2$ 步循环源码（令 $k = \text{nranks}$）：

```cpp
// k-2 steps: reduce and copy to next GPU
for (int j=2; j<nranks; ++j) {
  chunk = modRanks(ringIx + nranks-j);
  offset = calcOffset(chunk);
  nelem = min(realChunkSize, size-offset);
  prims.recvReduceSend(offset, nelem);
}
```

- **执行语义**：在每一步中，当前 GPU 调用 `prims.recvReduceSend(offset, nelem)`，从上游接收分块数据，与本地 `sendbuff` 对应偏移位置的数据即时归约（例如相加），并直接将部分归约结果发送给下游 GPU，无需先写回本地显存再二次读取。
- 当 $k = 3$ 时，循环变量 `j` 仅执行 `j = 2` 共 1 次迭代。

### Slide 21 · Reduce-Scatter 第 1 步接收与局部归约后状态

![Slide 21：Reduce-Scatter 第 1 步归约后状态](/assets/slides/lecture-017/slide-21.jpg)

承接 Slide 19 的传输，各 GPU 将收到的上游分块与本地对应槽位相加后，三张卡的内存状态更新如下：

| 分块槽位 | GPU 0 | GPU 1 | GPU 2 |
| :---: | :---: | :---: | :---: |
| 槽位 0 | $A$ | $A+D$ | $G$ |
| 槽位 1 | $B$ | $E$ | $E+H$ |
| 槽位 2 | $C+I$ | $F$ | $I$ |

此时每张 GPU 上恰好有 1 个槽位完成了两卡局部归约（`GPU 0` 槽位 2 为 $C+I$、`GPU 1` 槽位 0 为 $A+D$、`GPU 2` 槽位 1 为 $E+H$）。

### Slide 22 · Reduce-Scatter 第 2 步发送（归约前传）

![Slide 22：Reduce-Scatter 第 2 步发送](/assets/slides/lecture-017/slide-22.jpg)

本页演示 Reduce-Scatter 的第 2 步发送：每张 GPU 将上一步刚刚完成局部归约的分块继续沿单向环推送给下游邻居：

- **GPU 0 → GPU 1**：发送槽位 2 的 $C+I$（指向 GPU 1 的槽位 2，当前值为 $F$）；
- **GPU 1 → GPU 2**：发送槽位 0 的 $A+D$（指向 GPU 2 的槽位 0，当前值为 $G$）；
- **GPU 2 → GPU 0**：发送槽位 1 的 $E+H$（底部环回箭头指向 GPU 0 的槽位 1，当前值为 $B$）。

### Slide 23 · runRing 内核源码（四）：第 k-1 步最终归约写回并推送下游

![Slide 23：runRing 第 k-1 步最终归约写回源码](/assets/slides/lecture-017/slide-23.jpg)

本页展示 Reduce-Scatter 阶段的最后一步（第 $k - 1$ 步）设备端源码，该步骤同时无缝衔接到 AllGather 阶段的第 1 次发送：

```cpp
// step k-1: reduce this buffer and data, which will produce the final
// result that we store in this data and push to the next GPU
chunk = ringIx + 0;
offset = calcOffset(chunk);
nelem = min(realChunkSize, size-offset);
prims.directRecvReduceCopySend(offset, offset, nelem, /*postOp=*/true);
```

- **执行语义**：`prims.directRecvReduceCopySend` 在单个融合原语内完成四件事——从上游接收已累加 $k-1$ 份的部分和、与本地第 $k$ 份数据归约生成最终结果（若需要求均值或缩放则执行 `postOp=true` 后处理）、将最终结果写入本地目标缓冲区 `recvbuff`（`Copy`），并立即将这份完整结果推送给下游 GPU（`Send`）。

### Slide 24 · Reduce-Scatter 完成状态

![Slide 24：Reduce-Scatter 完成状态](/assets/slides/lecture-017/slide-24.jpg)

接收并累加 Slide 22 传来的部分归约分块后，Reduce-Scatter 阶段正式结束，三张 GPU 的状态如下：

| 分块槽位 | GPU 0 | GPU 1 | GPU 2 |
| :---: | :---: | :---: | :---: |
| 槽位 0 | $A$ | $A+D$ | **$A+D+G$** |
| 槽位 1 | **$B+E+H$** | $E$ | $E+H$ |
| 槽位 2 | $C+I$ | **$C+F+I$** | $I$ |

此时，每张 GPU 各自恰好持有 **1 个分块的完整全局归约结果**：`GPU 0` 持有槽位 1 的 $B+E+H$，`GPU 1` 持有槽位 2 的 $C+F+I$，`GPU 2` 持有槽位 0 的 $A+D+G$。

### Slide 25 · AllGather 第 1 步发送（推送完整归约分块）

![Slide 25：AllGather 第 1 步发送](/assets/slides/lecture-017/slide-25.jpg)

进入 AllGather 阶段（在 `runRing` 源码中，这一拍发送实际上已融合在 Slide 23 的 `directRecvReduceCopySend` 中完成）。每张 GPU 将自己刚刚算出的完整归约分块沿单向环发送给下一张 GPU（接收方直接覆盖写入，不再做加法）：

- **GPU 0 → GPU 1**：发送槽位 1 的完整和 $B+E+H$（覆盖 GPU 1 槽位 1 原有的 $E$）；
- **GPU 1 → GPU 2**：发送槽位 2 的完整和 $C+F+I$（覆盖 GPU 2 槽位 2 原有的 $I$）；
- **GPU 2 → GPU 0**：发送槽位 0 的完整和 $A+D+G$（顶部环回箭头指向并覆盖 GPU 0 槽位 0 原有的 $A$）。

### Slide 26 · runRing 内核源码（五）：AllGather 转发循环与最终接收落盘

![Slide 26：runRing AllGather 转发与最终接收源码](/assets/slides/lecture-017/slide-26.jpg)

本页展示 `runRing` 内核末尾的 AllGather 阶段代码，包含中间 $k - 2$ 步的接收写入并转发循环，以及最后 1 步纯接收写回：

```cpp
// k-2 steps: copy to next GPU
for (int j=1; j<nranks-1; ++j) {
  chunk = modRanks(ringIx + nranks-j);
  offset = calcOffset(chunk);
  nelem = min(realChunkSize, size-offset);
  prims.directRecvCopySend(offset, nelem);
}

// Make final copy from buffer to dest.
chunk = modRanks(ringIx + 1);
offset = calcOffset(chunk);
nelem = min(realChunkSize, size-offset);
prims.directRecv(offset, nelem);
```

- **中间 $k - 2$ 步（`prims.directRecvCopySend`）**：从上游接收完整归约分块，写入本地目标缓冲区 `recvbuff`，同时继续转发给下游 GPU（当 $k = 3$ 时执行 `j = 1` 共 1 次）。
- **最后 1 步（`prims.directRecv`）**：接收最后 1 份缺失的完整分块并直接写入本地目标位置，无需再向下游转发，本轮 Ring AllReduce 结束。

### Slide 27 · AllGather 第 1 步覆盖写入后状态

![Slide 27：AllGather 第 1 步写入后状态](/assets/slides/lecture-017/slide-27.jpg)

完成 Slide 25 的覆盖写入后，三张 GPU 各自都已集齐 3 个槽位中的 2 份完整归约结果：

| 分块槽位 | GPU 0 | GPU 1 | GPU 2 |
| :---: | :---: | :---: | :---: |
| 槽位 0 | **$A+D+G$** | $A+D$ | **$A+D+G$** |
| 槽位 1 | **$B+E+H$** | **$B+E+H$** | $E+H$ |
| 槽位 2 | $C+I$ | **$C+F+I$** | **$C+F+I$** |

此时仅剩最后 1 份缺失：GPU 0 缺槽位 2、GPU 1 缺槽位 0、GPU 2 缺槽位 1。

### Slide 28 · AllGather 第 2 步发送（环内转发完整结果）

![Slide 28：AllGather 第 2 步发送](/assets/slides/lecture-017/slide-28.jpg)

本页演示 AllGather 的最后 1 步发送（对应 `directRecvCopySend` 的发送端与 `directRecv` 的接收端）：每张 GPU 将上一步刚刚收到的完整归约分块再沿单向环转发 1 跳：

- **GPU 0 → GPU 1**：转发槽位 0 的 $A+D+G$（覆盖 GPU 1 槽位 0 原有的 $A+D$）；
- **GPU 1 → GPU 2**：转发槽位 1 的 $B+E+H$（覆盖 GPU 2 槽位 1 原有的 $E+H$）；
- **GPU 2 → GPU 0**：转发槽位 2 的 $C+F+I$（底部环回箭头指向并覆盖 GPU 0 槽位 2 原有的 $C+I$）。

### Slide 29 · Ring AllReduce 最终完成状态与单向环注记

![Slide 29：Ring AllReduce 最终完成状态](/assets/slides/lecture-017/slide-29.jpg)

经过总共 $2(P-1) = 4$ 个通信步（2 步 Reduce-Scatter + 2 步 AllGather），三张 GPU 均获得了完全一致的全局归约结果：

| 分块槽位 | GPU 0 | GPU 1 | GPU 2 |
| :---: | :---: | :---: | :---: |
| 槽位 0 | $A+D+G$ | $A+D+G$ | $A+D+G$ |
| 槽位 1 | $B+E+H$ | $B+E+H$ | $B+E+H$ |
| 槽位 2 | $C+F+I$ | $C+F+I$ | $C+F+I$ |

- **右下角注记**：`Note: ring traversed in one direction.`（注：整条逻辑环沿单一方向遍历。总计每张 GPU 发送与接收的数据量均为 $2 \cdot \frac{P-1}{P} \cdot N$，其中 $N$ 为张量总大小，在大消息场景下能够逼近单向链路带宽理论极限。）

---

## 五、扩展主题、Tree AllReduce 内核与同步协议原语

### Slide 30 · 其他核心主题：Tree 算法、其他原语、网络拓扑与底层原语

![Slide 30：其他核心主题与网络拓扑](/assets/slides/lecture-017/slide-30.jpg)

本页列出除 Ring AllReduce 之外，深入理解 NCCL 性能与实现的四大延伸方向：

- **其他 AllReduce 算法（Other AllReduce Algorithms）**
  - 树形全归约（`Tree AllReduce`）：将延迟跳数从环形的 $O(P)$ 降至树形的 $O(\log P)$，在大规模集群与中小消息场景下优势显著。
- **其他集合通信原语（Other Collectives）**
  - Broadcast、Reduce、AllGather、ReduceScatter、All-to-all 等的专用内核实现。
- **网络与互联拓扑（Network Topology）**
  - `NVLink`（机内高带宽 GPU 间直连互联）
  - `Infiniband/RoCE`（机间高性能 RDMA 网络）
    - 参考白皮书：[https://network.nvidia.com/pdf/whitepapers/Intro_to_IB_for_End_Users.pdf](https://network.nvidia.com/pdf/whitepapers/Intro_to_IB_for_End_Users.pdf)
  - `IP`（标准以太网 TCP/IP 协议栈回退通道）
- **集合通信底层原语（Collective Operation Primitives）**
  - 封装跨卡数据传输、归约与同步协议的设备端基础函数族。

### Slide 31 · Tree AllReduce（Reduce + Broadcast）设备端内核源码

![Slide 31：Tree AllReduce 设备端内核源码](/assets/slides/lecture-017/slide-31.jpg)

与 Ring AllReduce 采用“ReduceScatter + AllGather”不同，**Tree AllReduce** 将整个过程划分为 **上行 Reduce（归约） + 下行 Broadcast（广播）** 两个阶段。幻灯片左右两栏分别给出了 NCCL 设备端两个阶段的完整核心源码：

**左栏 · 阶段一：上行 Reduce（最多接收 3 路子节点，最多发送 1 路父节点：二叉树 + 本地）**

```cpp
{ // Reduce : max number of recv is 3, max number of send is 1 (binary tree + local)
  Primitives<T, RedOp, FanAsymmetric<NCCL_MAX_TREE_ARITY, 1>, /*Direct=*/0, Proto, 0> prims
    (tid, nthreads, tree->down, &tree->up, args->sendbuff, args->recvbuff, args->redOpArg);
  if (tree->up == -1) {
    for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
      ssize_t offset = gridOffset + bid*int(chunkSize);
      int nelem = min(chunkSize, size-offset);
      prims.recvReduceCopy(offset, offset, nelem, /*postOp=*/true);
    }
  }
  else if (tree->down[0] == -1) {
    for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
      ssize_t offset = gridOffset + bid*int(chunkSize);
      int nelem = min(chunkSize, size-offset);
      prims.send(offset, nelem);
    }
  }
  else {
    for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
      ssize_t offset = gridOffset + bid*int(chunkSize);
      int nelem = min(chunkSize, size-offset);
      prims.recvReduceSend(offset, nelem);
    }
  }
}
```

**右栏 · 阶段二：下行 Broadcast（最多接收 1 路父节点，最多发送 3 路子节点：二叉树 + 本地）**

```cpp
{ // Broadcast : max number of recv is 1, max number of send is 3 (binary tree + local)
  Primitives<T, RedOp, FanAsymmetric<1, NCCL_MAX_TREE_ARITY>, /*Direct=*/1, Proto, 0> prims
    (tid, nthreads, &tree->up, tree->down, args->sendbuff, args->recvbuff, args->redOpArg);
  if (tree->up == -1) {
    for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
      ssize_t offset = gridOffset + bid*int(chunkSize);
      int nelem = min(chunkSize, size-offset);
      prims.directSendFromOutput(offset, nelem);
    }
  }
  else if (tree->down[0] == -1) {
    for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
      ssize_t offset = gridOffset + bid*int(chunkSize);
      int nelem = min(chunkSize, size-offset);
      prims.directRecv(offset, nelem);
    }
  }
  else {
    for (ssize_t gridOffset = 0; gridOffset < size; gridOffset += loopSize) {
      ssize_t offset = gridOffset + bid*int(chunkSize);
      int nelem = min(chunkSize, size-offset);
      prims.directRecvCopySend(offset, nelem);
    }
  }
}
```

**三类树节点角色解析**：

- **根节点（`tree->up == -1`）**：上行 Reduce 阶段调用 `prims.recvReduceCopy(..., /*postOp=*/true)` 汇聚全部子节点与本地数据并写入输出缓冲区；下行 Broadcast 阶段调用 `prims.directSendFromOutput` 直接从输出缓冲区向下广播。
- **叶节点（`tree->down[0] == -1`）**：上行 Reduce 阶段仅调用 `prims.send` 向父节点发送本地数据；下行 Broadcast 阶段仅调用 `prims.directRecv` 接收最终结果。
- **中间节点（`else` 分支）**：上行 Reduce 阶段调用 `prims.recvReduceSend` 接收子节点数据、与本地归约并继续上传；下行 Broadcast 阶段调用 `prims.directRecvCopySend` 接收父节点结果、写回本地并同时向下游子节点转发。
- **右下角参考链接**：*NVIDIA Blog about different algorithms*（NVIDIA 官方博客关于不同集合通信算法——尤其是 NCCL 2.4 双二叉树 Double Binary Trees 算法的专题介绍）。

### Slide 32 · 集合通信原语（Prims）与 Simple / LL / LL128 三种协议

![Slide 32：集合通信原语与三种同步协议](/assets/slides/lecture-017/slide-32.jpg)

本页揭开了前面 `runRing` 与 Tree 内核中 `prims.*` 成员函数背后的底层同步机制：

- **Prims 原语函数**：诸如 `prims.send`、`prims.recvReduceSend` 等函数，是集合通信执行期间数据在 GPU 之间实际收发与归约的核心载体。
- **三种同步“协议”（Protocols）实现**：同一套 `Prims` 接口在底层以三种具备不同同步机制的协议分别实现：
  - **`Simple`**：基于显式内存屏障与独立标志位同步的高带宽协议，传输载荷 100% 为有效数据，大消息下吞吐最高，但同步延迟较高；
  - **`LL`（Low Latency，低延迟协议）**：利用 8 字节存储操作的原子性，将每 8 字节拆分为 **4 字节数据 + 4 字节标志位（Flag）** 内联传输；接收端直接轮询标志位即可判定数据到达，省去显式栅栏同步开销，延迟极低但有效载荷占比为 50%；
  - **`LL128`（Low Latency 128-Byte）**：利用现代互联硬件上 128 字节存储的原子性，将每 128 字节划分为 **120 字节数据 + 8 字节标志位（Flag）**，在保持低延迟的同时将有效带宽利用率提升至 $120 / 128 = 93.75\%$。
- **执行路径组合空间**：`AllReduce` 拥有 **3 种算法** 与 **3 种协议**，共计 **$3 \times 3 = 9$ 种** 可选的底层运行方式（NCCL 会在运行时依据消息规模、集群节点拓扑与硬件互联特征自动择优调度）。
