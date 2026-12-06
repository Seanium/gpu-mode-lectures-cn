本讲由 AMD Research and Advanced Development（RAD）团队的 **Muhammad Awad**、**Muhammad Osama** 与 **Brandon Potter** 主讲，主题为 **Iris: First-Class Multi-GPU Programming Experience in Triton（在 Triton 中提供一等公民级的多 GPU 编程体验）**。课程深入剖析了传统 PyTorch + RCCL/NCCL 多卡编程在主机控制路径、流同步屏障与中间缓冲区上的根本瓶颈，系统介绍了仅用 **370 行核心代码**即可在 Triton 中实现 OpenSHMEM/NVSHMEM 风格远程内存访问（RMA）的开源框架 **Iris**（`github.com/ROCm/iris`）。内容完整覆盖 Iris 的对称堆（Symmetric Heap）与 PGAS 虚拟地址翻译机制、`load`/`store` 跨卡带宽实测、多作用域原子原语、单页多 GPU 生产者-消费者范例、四类 GEMM + All-Scatter 融合/非融合模式（Unfused Bulk-Synchronous、Unfused Producer-Consumer、Fused Sequential、Fused Workgroup-Specialized）的完整 Triton 实现与 8 卡加速比评测，以及面向多节点 RDMA 的 Scale-Out 内存模型规划。

---

## 一、背景动机与范式跃迁：从粗粒度集合通信到 Triton 原生 RMA（Slides 1–4）

### 1.1 Iris 项目定位与核心设计目标（Slides 1–2）

**Iris**（开源地址：`github.com/ROCm/iris`，`import iris`）是一个基于 Triton 构建的开源多 GPU **远程内存访问（Remote Memory Access, RMA；注：跨节点 RDMA 支持正在开发中）** 框架，其核心实现仅包含 **370 行代码**。Iris 在 Triton 生态内部直接提供类似 OpenSHMEM / NVSHMEM / rocSHMEM 的编程接口，核心目标包括：

1. **让多 GPU 编程成为 Triton 的一等公民（First-Class Citizen）**：在完整保留 Triton 原有可编程性与单卡性能的前提下，将跨卡通信直接下沉为设备端原生原语；
2. **提供高度一致的宿主端与设备端抽象**：宿主端（Host-side）遵循 PyTorch 风格的张量分配与构造接口，设备端（Device-side）遵循 Triton 风格的显存读写与原子操作接口。

在运行形态上，CPU 只需在初始化后向多张 GPU（如 GPU1、GPU2、GPU3）一次性启动融合核函数，各 GPU 即可在核函数内部直接通过高速互联（如 AMD Infinity Fabric / xGMI 或 NVIDIA NVLink）交换数据块，无需在通信与计算之间反复返回主机侧协调。

### 1.2 传统多 GPU 范式：Contemporary Approach（Slide 3）

当前主流的 PyTorch + RCCL/NCCL 多 GPU 编程范式采用**主机发起的粗粒度集合通信（Host-Initiated Bulk-Synchronous Collective Communication）**架构。其典型的宿主线程调度与 RCCL 集合通信核结构如下：

```cpp
// MAIN CPU THREAD
torch.cuda.set_device(rank);
A_KERNEL<<<..., stream>>>(buf);
RCCL<<<...>>>(buf);
B_KERNEL<<<..., stream>>>(buf);

// RCCL COMM KERNEL
// Per workgroup
for (step in collective_schedule) {
    post_peer();
    wait_peer();
}
```

这一传统范式具有以下结构性特征与性能瓶颈：

- **CPU 发起通信控制路径（CPU initiates communication control path）**：
  - 主机与设备之间的同步依赖专用的 **GPU-CPU 通道操作（GPU-CPU Channel Operations）**；
  - 整个计算-通信流程被严格划分为**块同步（Bulk-Synchronous）**阶段：必须先完整执行 `A_KERNEL`，经过流同步（Stream Synchronize）后由 CPU 触发 `RCCL` 核执行多步集合调度（`post_peer()` / `wait_peer()`），再经过一次流同步后才能启动依赖通信结果的 `B_KERNEL`。
- **无法提前启动远程通信**：由于 GPU 核函数之间存在显式的流同步边界，即使 `A_KERNEL` 中最早完成的一批输出分块（Tile）已经就绪，远程设备通信也必须等待整个 `A_KERNEL` 全部结束才能开始，导致计算单元与跨卡互联链路在串行阶段交替闲置。

### 1.3 Iris 范式：World of Iris（Slide 4）

在 **Iris** 范式下，多卡计算与通信被统一编排进同一个 GPU 核函数，宿主端只需执行单次核函数启动：

```cpp
// MAIN CPU THREAD
torch.cuda.set_device(rank);
FUSED_KERNEL<<<..., stream>>>(buf);

// IRIS COMM + COMP KERNEL
// Per workgroup
compute();
if (need_to_put_to_peer) {
    store(dst, data, peer);
}
compute();
if (need_to_get_from_peer) {
    data = load(src, peer);
}
```

Iris 范式从根源上重塑了多 GPU 执行模型，带来以下核心优势：

- **GPU 发起通信控制路径（GPU initiates communication control path）**：支持**动态通信阶段（Dynamic communication phases）**，控制流完全驻留在 GPU 工作组内部；
- **消除中间缓冲区（No intermediate buffers）**：数据绕过集合通信库内部的临时 staging buffer，直接写入目标应用的最终张量显存中；
- **数据一经产出立即启动远程通信（Remote device communication may begin as soon as data is produced）**：
  - 天然适配基于分块（Tiled）的矩阵与注意力算法；
  - 天然支持按工作组划分通信/计算角色的**特化分工（Partitioned communication / computation schemes with specialized roles）**。

| 对比维度 | 传统范式（PyTorch + RCCL/NCCL） | Iris 范式（Triton 原生 RMA） |
| :--- | :--- | :--- |
| **通信控制路径发起方** | CPU 主线程（经由 GPU-CPU Channel 同步） | GPU 设备端工作组直接发起 |
| **执行同步模型** | 块同步（Bulk-Synchronous），核间存在流同步屏障 | 动态细粒度同步，支持分块级流水与异步重叠 |
| **中间缓冲区开销** | 需要集合通信库的内部通道/暂存缓冲 | 无中间缓冲，数据直写对端应用显存 |
| **远程传输启动时机** | 必须等待上游完整计算核结束 | 单个输出 Tile 计算完成即可立即发送 |
| **架构适配性** | 固定集合调度表（Ring / Tree 等） | 适配分块算法、生产者-消费者及工作组特化 |

---

## 二、Iris 架构设计支柱与核心 API 体系（Slides 5–14）

### 2.1 四大架构支柱（Slides 5–10）

Iris 的系统架构围绕四个核心维度构建：

1. **专家级极简工程实现（Designed by Experts, Built for Scale）**：
   - 由 GPU 架构与分布式计算专家从零构建；
   - **极简依赖**：仅依赖 **Triton、PyTorch 与 HIP Runtime**，不引入任何额外重型框架或第三方分布式运行时。
2. **清晰贴合直觉的抽象层（Clean Abstractions）**：
   - 完全在 **Python** 中实现完整的**对称堆（Symmetric Heap）**管理；
   - 宿主端提供 **PyTorch 风格**的张量分配与初始化 API；
   - 设备端提供 **Triton 风格**的 `load`、`store` 与 `atomic` 远程访存原语。
3. **计算与通信深度协同（Communication + Computation）**：
   - 内置设备端集合通信示例（Broadcast、Scatter、Reduce 等）；
   - 提供多种锁（Lock）变体以支撑细粒度计算-通信重叠；
   - 通过工作组特化（Workgroup Specialization）实现细粒度 GEMM + 通信重叠。
4. **面向扩展的设计（Scalable by Design）**：
   - 完整支持单机多卡 **Scale-Up**（节点内全互联多 GPU）；
   - 多机 **Scale-Out**（跨节点 RDMA 后端）正在持续开发中。

### 2.2 宿主端：PyTorch 风格对称张量构造 API（Slides 11–13）

Iris 宿主端接口几乎无缝复刻了 PyTorch 的张量工厂方法，所有创建的张量底层均分配在 **Iris 对称堆（Symmetric Heap）** 上，从而天然具备跨 GPU 直接寻址能力。以 `iris.full` 为例，其完整签名与文档说明如下：

```python
def full(
    self,
    size,
    fill_value,
    *,
    out=None,
    dtype=None,
    layout=torch.strided,
    device=None,
    requires_grad=False,
):
    """
    Creates a tensor of size `size` filled with `fill_value`.
    The tensor's dtype is inferred from `fill_value`.
    The tensor is allocated on the Iris symmetric heap.

    Args:
        size (int...): a list, tuple, or torch.Size of integers defining the
            shape of the output tensor.
        fill_value (Scalar): the value to fill the output tensor with.

    Keyword Arguments:
        out (Tensor, optional): the output tensor.
        dtype (torch.dtype, optional): the desired data type of returned tensor.
            Default: if None, uses a global default (see torch.set_default_dtype()).
        layout (torch.layout, optional): the desired layout of returned Tensor.
            Default: torch.strided. Note: Iris tensors always use `torch.strided`
            regardless of this parameter.
        device (torch.device, optional): the desired device of returned tensor.
            Default: if None, uses the current device for the default tensor type.
        requires_grad (bool, optional): If autograd should record operations on the
            returned tensor. Default: False.
    """
```

除 `full(...)` 外，Iris 还提供完整的 PyTorch 风格张量创建接口族：

- `iris.ones(...)`
- `iris.zeros(...)`
- `iris.zero_like(...)`
- `iris.arange(...)`
- `iris.linspace(...)`（原幻灯片写作 `iris.linespace(...)`）
- `iris.empty(...)`
- `iris.randint(...)`
- `iris.rand(...)`
- `iris.randn(...)`

> **工程细节提示**：如 `full` 文档所述，无论用户传入何种 `layout` 参数，Iris 在对称堆上分配的张量始终采用 `torch.strided` 步长内存布局，以保证跨设备偏移计算的确定性。

### 2.3 设备端：Triton 风格 `load` 与 `store` 远程访存原语（Slide 14）

在 Triton 设备核函数（`@triton.jit`）内部，Iris 将跨卡远程读写封装为与 `tl.load` / `tl.store` 高度相似的 `iris.load` 与 `iris.store` 原语：

```python
@triton.jit
def load(pointer, to_rank, from_rank, heap_bases, mask=None):
    """
    Loads a value from the specified memory location and rank.

    Args:
        pointer (int): The source pointer.
        to_rank (int): The current rank.
        from_rank (int): The rank to load data from.
        heap_bases (int): The heap bases.
        mask (Optional[tl.tensor], optional): A boolean tensor
            used to guard memory accesses.

    Returns:
        Any: The loaded value.
    """

@triton.jit
def store(pointer, value, from_rank, to_rank, heap_bases, mask=None):
    """
    Writes data to the specified memory location and rank.

    Args:
        pointer (int): The destination pointer.
        value (Any): The value to be written.
        from_rank (int): The current rank.
        to_rank (int): The rank to store into.
        heap_bases (int): The heap bases.
        mask (Optional[tl.tensor], optional): A boolean tensor
            used to guard memory accesses. Defaults to None.

    Returns:
        None
    """
```

务必注意两个 API 中 `from_rank` 与 `to_rank` 围绕**当前发起请求的 GPU（GPU 0）**的参数顺序与硬件事务方向：

- **`load(pointer, to_rank, from_rank, heap_bases, mask=None)`**：数据流向是从远端 `from_rank`（GPU 1）读取到当前执行的 `to_rank`（GPU 0）。执行时 GPU 0 向 GPU 1 发出远程读请求，再由 GPU 1 将数据返回至 GPU 0 的寄存器。
- **`store(pointer, value, from_rank, to_rank, heap_bases, mask=None)`**：数据流向是从当前执行的 `from_rank`（GPU 0）直接单向写入远端 `to_rank`（GPU 1）的对称堆地址中。

---

## 三、对称堆（Symmetric Heap）与远程地址翻译实测（Slides 15–22）

### 3.1 PGAS 与 Iris 对称堆内存模型（Slide 15）

Iris 的底层内存模型采用经典的**分区全局地址空间（Partitioned Global Address Space, PGAS）**抽象——**对称堆（Symmetric Heap）**。其核心思想是：**任意进程（Rank）都仅需两个偏移量，即可在设备端直接计算出任意对称变量在目标远端进程虚拟地址空间中的真实指针**：

1. 目标进程的对称堆基址在其虚拟地址空间中的偏移（Heap Base）；
2. 该对称变量在对称堆内部的相对字节偏移（SymHeap Offset）。

为保证该不变式成立，对称堆遵循两条系统约束：

- 对称变量的分配例程必须是**集体操作（Collective）**，或者其堆内偏移在各进程间预先已知；
- 初始化阶段必须在所有参与进程间通过 `all_gather` 收集并共享所有进程的堆基址数组（`heap_bases`），并建立跨卡虚拟内存访问映射（P2P / IPC 映射）。

幻灯片以 3 个进程（Process 0、Process 1、Process 2）共同分配对称张量 `TENSOR_X` 为例展示了地址布局：

| 进程 | 虚拟地址空间起始 | 对称堆基址（Heap Base） | `TENSOR_X` 堆内偏移（SymHeap Offset） | `TENSOR_X` 真实虚拟地址 |
| :--- | :---: | :---: | :---: | :---: |
| **Process 0 (`P0`)** | `0x0` | `0xFFFCABC0` | `0x448` | `0xFFFCB008` |
| **Process 1 (`P1`)** | `0x0` | `0xFFFC0420` | `0x448` | `0xFFFC0868` |
| **Process 2 (`P2`)** | `0x0` | `0xFFFB5140` | `0x448` | `0xFFFB5588` |

可以看到，尽管不同进程的操作系统/运行时为各自的对称堆分配了不同的虚拟基址（`0xFFFCABC0`、`0xFFFC0420`、`0xFFFB5140`），但由于对称分配保证了 `TENSOR_X` 在各进程对称堆内的相对偏移严格相同（均为 `0x448`），任意 GPU 只需用本地指针减去本地堆基址，再加上目标 GPU 的堆基址，即可零通信开销地定位远端 `TENSOR_X`。

### 3.2 `load` 与 `__translate` 的 Triton 完整实现（Slides 16–21）

Iris 的远程 `load` 及其核心地址翻译函数 `__translate` 的完整 Triton 代码如下：

```python
@triton.jit
def load(pointer, to_rank, from_rank, heap_bases, mask=None):
    translated_ptr = __translate(pointer, to_rank, from_rank, heap_bases)
    result = tl.load(translated_ptr, mask=mask)
    return result

@triton.jit
def __translate(ptr, from_rank, to_rank, heap_bases):
    from_base = tl.load(heap_bases + from_rank)
    to_base = tl.load(heap_bases + to_rank)
    offset = tl.cast(ptr, tl.uint64) - from_base
    to_base_byte = tl.cast(to_base, tl.pointer_type(tl.int8))
    translated_ptr_byte = to_base_byte + offset
    translated_ptr = tl.cast(translated_ptr_byte, ptr.dtype)
    return translated_ptr
```

以 GPU 0（`P0`，当前 rank，堆基址 `0xFFFCABC0`）从 GPU 1（`P1`，源 rank，堆基址 `0xFFFC0420`）加载偏移为 `0x448` 的张量为例，整个 `__translate` 与访存过程严格分为四个步骤（Slides 18–21）：

1. **加载堆基址（Load heap bases）**：从设备端数组 `heap_bases` 中读取本地基址 `from_base`（`0xFFFCABC0`）与目标端基址 `to_base`（`0xFFFC0420`）；
2. **计算当前 Rank 的堆内字节偏移（Compute offset on current rank）**：将本地指针 `ptr` 转为 `tl.uint64` 后减去 `from_base`，得到字节偏移 `offset = 0x448`；
3. **将偏移量加到目标堆基址（Add offset to destination's heap base）**：先将 `to_base` 强转为字节指针类型 `tl.pointer_type(tl.int8)`，再执行 `to_base_byte + offset`，确保按 1 字节步长精确加上字节偏移，避免受张量元素位宽（如 FP16/FP32）倍乘干扰；
4. **还原指针类型并执行原生 `tl.load`**：将 `translated_ptr_byte` 强转回原始类型 `ptr.dtype`，直接调用 Triton 标准 `tl.load(translated_ptr, mask=mask)`，由硬件经由高速互联直接读取目标 GPU 显存。

### 3.3 8 卡 `load` & `store` 全互联性能实测（Slide 22）

课程展示了在 8-GPU 节点（GPU `00` 至 `07`）上使用 Iris 设备端 `load` 与 `store` 原语进行全对全（8×8）带宽压测的结果。纵轴为源 GPU（Source GPU），横轴为目标 GPU（Destination GPU），数值为**相对于硬件实测可达的 HBM（对角线本地访问）与 xGMI（非对角线跨卡访问）带宽的归一化百分比（Normalized Bandwidth %）**：

#### `iris.load` 8×8 归一化带宽矩阵（%）

| Src \ Dst | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **00** | **93.3** | 98.7 | 99.0 | 97.9 | 97.7 | 99.1 | 97.5 | 96.3 |
| **01** | 99.1 | **96.2** | 98.4 | 99.0 | 98.4 | 97.9 | 97.6 | 96.9 |
| **02** | 98.7 | 98.3 | **99.2** | 98.2 | 96.7 | 96.8 | 96.0 | 96.4 |
| **03** | 98.1 | 98.9 | 99.0 | **96.5** | 97.7 | 97.3 | 95.5 | 96.0 |
| **04** | 98.0 | 98.6 | 96.6 | 97.1 | **99.0** | 99.2 | 98.8 | 98.5 |
| **05** | 98.6 | 97.8 | 97.3 | 97.2 | 99.2 | **99.9** | 98.4 | 98.5 |
| **06** | 97.7 | 97.5 | 95.7 | 95.9 | 98.8 | 99.4 | **95.2** | 98.4 |
| **07** | 96.3 | 97.1 | 96.1 | 96.0 | 99.0 | 99.1 | 98.4 | **97.2** |

#### `iris.store` 8×8 归一化带宽矩阵（%）

| Src \ Dst | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **00** | **99.8** | 98.7 | 98.1 | 96.5 | 97.8 | 98.1 | 96.5 | 95.9 |
| **01** | 98.9 | **99.3** | 97.5 | 98.2 | 97.6 | 97.7 | 96.4 | 96.2 |
| **02** | 98.3 | 97.5 | **99.2** | 98.1 | 95.4 | 96.3 | 94.9 | 95.1 |
| **03** | 97.9 | 98.6 | 98.0 | **99.8** | 96.5 | 96.6 | 95.9 | 95.6 |
| **04** | 97.6 | 97.8 | 96.0 | 97.5 | **98.6** | 98.5 | 98.0 | 98.4 |
| **05** | 97.7 | 97.8 | 96.8 | 96.8 | 98.4 | **99.4** | 98.5 | 98.4 |
| **06** | 96.5 | 96.0 | 95.3 | 95.4 | 97.6 | 97.6 | **99.2** | 97.5 |
| **07** | 95.7 | 96.6 | 95.8 | 95.4 | 98.5 | 98.5 | 98.0 | **99.7** |

实测结果表明，无论是本地 HBM（对角线 93.3%–99.9%）还是跨卡 xGMI 互联（非对角线 `load` 达 95.5%–99.4%，`store` 达 94.9%–98.9%），通过 Triton + Iris 地址翻译直接发射的远程内存访问几乎完整打满了物理硬件带宽上限。

---

## 四、跨卡原子原语与单页多 GPU 生产者-消费者范例（Slides 23–28）

### 4.1 远程原子操作 API 与内存序/作用域定义（Slide 23）

为了在设备端实现细粒度跨卡同步、无锁队列与规约（Reduction），Iris 提供了完整的远程原子操作原语集合：

```python
@triton.jit
def atomic_add(pointer, val, from_rank, to_rank, heap_bases, mask=None, sem=None, scope=None)

@triton.jit
def atomic_cas(pointer, cmp, val, from_rank, to_rank, heap_bases, sem=None, scope=None)

@triton.jit
def atomic_xchg(pointer, val, from_rank, to_rank, heap_bases, mask=None, sem=None, scope=None)

@triton.jit
def atomic_xor(pointer, val, from_rank, to_rank, heap_bases, mask=None, sem=None, scope=None)
```

此外还完整支持：`atomic_and`、`atomic_or`、`atomic_min`、`atomic_max`。

其统一文档契约如下：

```python
"""
Atomically <op> the memory location at pointer.

Args:
    pointer (int): The source pointer.
    from_rank (int): The current rank.
    to_rank (int): The remote rank.
    heap_bases (int): The heap bases.
    mask (Optional[tl.tensor], optional): A boolean tensor
        used to guard memory accesses. Defaults to None.
    sem (str, optional): Specifies the memory semantics for
        the operation. Acceptable values are "acquire",
        "release", "acq_rel" (stands for "ACQUIRE_RELEASE"),
        and "relaxed". Defaults to "acq_rel".
    scope (str, optional): Defines the scope of threads
        that observe the synchronizing effect of the atomic
        operation. Acceptable values are "gpu" (default), "cta"
        (cooperative thread array, thread block), or "sys"
        (stands for "SYSTEM"). Defaults to "gpu".
"""
```

### 4.2 Hello, Iris：单页完整多 GPU 生产者-消费者程序（Slides 24–28）

课程通过一个可完整放进单张幻灯片的双卡生产者-消费者（Producer-Consumer）示例，展示了 Iris 端到端的工作流：

```python
def main():
    dist.init_process_group(backend="nccl")
    # 1. Initialize an Iris Instance (1 GiB symmetric heap)
    iris_instance = iris.iris(heap_size=1 << 30)

    # 2. Allocate and initialize tensors across ranks
    input = iris.randint(...)
    flags = iris.zeros(...)

    # 3. Launch producer-consumer kernels on different ranks (GPUs)
    if iris_instance.local_rank() == 0:
        with torch.cuda.stream(producer_stream):
            producer_kernel[grid](input, flags, ...)
    else:
        with torch.cuda.stream(consumer_stream):
            consumer_kernel[grid](input, flags, ...)


@triton.jit
def producer_kernel(input_ptr, flag_ptr, ...):
    # Logic to produce data:
    # Producer kernel places the data in remote ranks using iris.store()
    iris.store(
        input_ptr + offsets,
        input_data,
        local_rank,
        to_rank,
        heap_bases,
        mask=mask,
    )
    # Signal consumer kernel:
    # Using an atomic compare-and-swap, signal that the data is ready to be consumed
    compare = 0
    value = 1
    iris.atomic_cas(
        flag_ptr + pid,
        compare,
        value,
        local_rank,
        to_rank,
        heap_bases,
        sem="release",
        scope="sys",
    )


@triton.jit
def consumer_kernel(input_ptr, output_ptr, ...):
    # Wait for producer's signal:
    # Using an atomic compare-and-swap, wait for the data to be ready
    result = 0
    while result == 0:
        compare = 1
        value = 0
        result = iris.atomic_cas(
            flag_ptr + pid,
            compare,
            value,
            local_rank,
            local_rank,
            heap_bases,
            sem="acquire",
            scope="sys",
        )
    # Fetch data using iris.load() and consume the produced data:
    data = iris.load(
        input_ptr + offsets,
        local_rank,
        local_rank,
        heap_bases,
        mask,
    )
    # Consume data:
    # ...
```

这一范例浓缩了跨卡无主机协调同步的标准范式：
1. **初始化与对称分配**：在 `torch.distributed` 进程组之上创建 `iris.iris(heap_size=1 << 30)` 实例，并分配共享对称数据张量 `input` 与信号量张量 `flags`；
2. **生产者端推送与释放信号**：Rank 0 先通过 `iris.store()` 将产出数据直接写入远端 `to_rank` 显存，随后调用 `iris.atomic_cas(..., 0, 1, ..., sem="release", scope="sys")` 将对端对应 `pid` 的标志位从 `0` 置为 `1`，保证先前所有跨卡数据写入在系统作用域（`sys`）内对远端可见后，标志位才生效；
3. **消费者端获取信号与消费**：目标 Rank 在本地标志位上使用 `sem="acquire", scope="sys"` 的 `iris.atomic_cas(..., 1, 0, ...)` 自旋等待并原子复位标志位，获取成功后通过 `iris.load()` 读取数据并进入后续计算。

---

## 五、计算-通信融合模式分类学与 GEMM + All-Scatter 深度评测（Slides 29–47）

### 5.1 融合与非融合模式分类学（Taxonomy）与基准任务定义（Slides 29–31）

为了系统性探索多 GPU 计算与通信的重叠空间，Iris 以分布式大语言模型中最核心的复合算子 **GEMM + All-Scatter** 为基准任务：

- **问题定义**：给定左矩阵 $A \in \mathbb{R}^{m \times k}$ 与按列切分到 $P = \text{num\_gpus}$ 张卡上的右矩阵 $B \in \mathbb{R}^{k \times n}$（每张 GPU 持有列分片 $B_r \in \mathbb{R}^{k \times (n/P)}$），各 GPU 各自计算其本地输出列分片 $C_r = A B_r \in \mathbb{R}^{m \times (n/P)}$，随后**每张 GPU 将自己算出的 $n/\text{num\_gpus}$ 列数据 Scatter 到所有其他 GPU 的全局结果矩阵 $C \in \mathbb{R}^{m \times n}$ 对应列槽位中**，最终每张 GPU 都拥有完整的输出矩阵 $C$。

Iris 将所有可能的计算-通信组织方式归纳为两棵清晰的模式树（Taxonomy）：

```text
Patterns
├── Unfused（计算与通信分离为两个独立核函数）
│   ├── Bulk-Synchronous（块同步：同流串行启动）
│   └── Producer-Consumer（生产者-消费者：双流异步启动 + 瓦片锁）
│       └── Work Queue（工作队列动态分发）
└── Fused（计算与通信融合为单个核函数）
    ├── Sequential（顺序融合：每个工作组算完一个 Tile 立即远程写入）
    └── Producer-Consumer（单核内生产者-消费者）
        ├── Workgroup-Specialized（工作组特化：按 pid 静态划分计算/通信 CU）
        ├── Wave-Specialized*（波前/Warp 特化：当前 Triton 语言不支持，需借助 Gluon）
        └── Work Queue（单核内动态工作队列）
```

> **重要注脚**：原幻灯片明确指出，`Wave-Specialized`（同一工作组内不同 Wave/Warp 分别承担 GEMM 与通信）目前**无法仅靠标准 Triton 语言实现，需要依赖 Gluon**。

以下四节依次展示四种已完成并在 6 组真实 LLM 矩阵尺寸（`8192×3584×14336`、`8192×4096×12288`、`8192×4096×14336`、`8192×4608×36864`、`8192×8192×28672`、`8192×8192×30720`）与 `World Size ∈ {1, 2, 4, 8}` 下相对于 `torch+rccl (unfused, bulk-synchronous)` 基准（1.0×）进行实测的模式。

---

### 5.2 模式一：Unfused, Bulk-Synchronous（Slides 32–34）

#### 执行模型（Slide 32）

在同一个流 `main_stream` 上先启动持久 GEMM 核函数，等待整个 GEMM 核完全执行完毕并越过流同步点后，再启动基于 Iris 的持久 All-Scatter 通信核函数。从单卡 `GPU0`（示例含 `CU0`–`CU4`）的视角看：
- 所有 CU 先承受核启动延迟，并行执行 GEMM 分块；若总分块数不能被 CU 数整除，最后一波仅部分 CU（如 `CU0`）执行剩余 GEMM 分块，其余 CU 空转等待；
- 所有 CU 必须到达同步点后，才能集体进入 `COMM` 通信核阶段，同样可能产生通信尾波不均衡。

#### 完整 Triton 实现与启动代码（Slide 33）

```python
@triton.jit()
def persistent_gemm(A, B, C):
    pid = tl.program_id(0)
    for tile_id in range(pid, total_tiles, GEMM_SMS):
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)
        ...
        for k in range(0, loop_k):
            a = tl.load(A_BASE)
            b = tl.load(B_BASE)
            acc += tl.dot(a, b)
            A_BASE += BLOCK_SIZE_K * stride_ak
            B_BASE += BLOCK_SIZE_K * stride_bk
        # Accumulator registers with C results
        c = acc.to(C.type.element_ty)
        tl.store(C + global_offset, c, mask=sub_mask)


@triton.jit()
def persistent_all_scatter(C):
    pid = tl.program_id(0)
    for tile_id in range(pid, total_tiles, COMM_SMS):
        for remote_rank in range(world_size):
            if remote_rank != cur_rank:
                iris.put(
                    C + global_offset,
                    C + global_offset,
                    cur_rank,
                    remote_rank,
                    heap_bases,
                    mask=sub_mask,
                )


# Launch Code
with torch.cuda.stream(main_stream):
    C = persistent_gemm[(gemm_sms,)](A, B, C)
with torch.cuda.stream(main_stream):
    persistent_all_scatter[(comm_sms,)](C)
```

#### 实测加速比表现（Slide 34）

仅通过将 RCCL 替换为轻量级、无中间缓冲的 Iris `persistent_all_scatter`，Unfused Bulk-Synchronous 已在多数中小规模输出与 2/4 卡配置上超越 `torch+rccl`：
- 在 `8192×4608×36864` 上达到 **~1.41×（1 卡）**、**~1.33×（2 卡）**、**~1.57×（4 卡）**、**~1.23×（8 卡）**；
- 在 `8192×3584×14336` 上稳定提升至 **~1.35×（8 卡）**；
- 但在大输出尺寸的 8 卡配置（`8192×8192×28672` 约 **0.92×**、`8192×8192×30720` 约 **0.88×**）下，由于缺乏计算-通信重叠且直接广播通信竞争加剧，略低于高度调优的 RCCL。

---

### 5.3 模式二：Unfused, Producer-Consumer（Slides 35–38）

#### 执行模型（Slide 36）

将 GEMM 核与 All-Scatter 核**异步启动到两条独立的 HIP/CUDA 流（`gemm_stream` 与 `comm_stream`）**上并发驻留 GPU：
- 计算 CU（如 `CU0`–`CU2`）运行 `persistent_gemm`，每完成一个输出 Tile（`Tile0`, `Tile1`, ...）并写透显存后，立即释放对应的瓦片锁 `locks[tile_id]`；
- 通信 CU（如 `CU3`–`CU4`）运行 `persistent_all_scatter`，在对应瓦片锁上自旋等待，一旦某个 Tile 解锁，立即通过 `iris.put` 将该 Tile 散播至全部远端 GPU，与计算 CU 正在推进的下一批 Tile（`Tile3`, `Tile4`, `Tile5`）实现细粒度重叠。

#### 完整 Triton 实现与启动代码（Slide 37）

```python
@triton.jit()
def persistent_gemm(A, B, C, locks):
    pid = tl.program_id(0)
    for tile_id in range(pid, total_tiles, GEMM_SMS):
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)
        ...
        for k in range(0, loop_k):
            a = tl.load(A_BASE)
            b = tl.load(B_BASE)
            acc += tl.dot(a, b)
            A_BASE += BLOCK_SIZE_K * stride_ak
            B_BASE += BLOCK_SIZE_K * stride_bk
        # Accumulator registers with C results
        c = acc.to(C.type.element_ty)
        tl.store(
            C + global_offset,
            c,
            mask=sub_mask,
            cache_modifier=".wt",
        )
        tl.atomic_cas(
            locks + tile_id,
            0,
            1,
            sem="release",
            scope="gpu",
        )


@triton.jit()
def persistent_all_scatter(C, locks):
    pid = tl.program_id(0)
    for tile_id in range(pid, total_tiles, COMM_SMS):
        while (
            tl.atomic_cas(
                locks + tile_id,
                1,
                0,
                sem="acquire",
                scope="gpu",
            )
            == 0
        ):
            pass
        for remote_rank in range(world_size):
            if remote_rank != cur_rank:
                iris.put(
                    C + global_offset,
                    C + global_offset,
                    cur_rank,
                    remote_rank,
                    heap_bases,
                    mask=sub_mask,
                )


# Launch Code
with torch.cuda.stream(gemm_stream):
    C = persistent_gemm[(gemm_sms,)](A, B, C)
with torch.cuda.stream(comm_stream):
    persistent_all_scatter[(comm_sms,)](C)
```

> **关键实现要点**：此处 GEMM 与 All-Scatter 运行在**同一张 GPU** 上，因此 `tl.store` 使用 `cache_modifier=".wt"`（Write-Through 写穿透 L1 缓存）并配合 `scope="gpu"` 的 `release`/`acquire` 原子 CAS 锁，即可确保通信 CU 读取到最新的 Tile 数据。

#### 实测加速比表现（Slide 38）

引入分块级计算-通信重叠后，多卡加速比实现跨越式增长：
- **`8192×3584×14336`**：4 卡跃升至 **~1.83×**，8 卡飙升至惊人的 **~2.48×**（全场最高单点加速比）；
- **`8192×4096×12288`**：2 卡 **~1.41×**、4 卡 **~1.58×**、8 卡 **~1.55×**；
- **`8192×4096×14336`**：2 卡 **~1.48×**、4 卡 **~1.65×**、8 卡 **~1.48×**；
- **`8192×8192×28672` 与 `8192×8192×30720`**：全面扭转 8 卡劣势，跃升至 **~1.19×–1.37×**；
- 唯一短板出现在计算极度密集的 **`8192×4608×36864`**：将部分 CU 划给通信流导致 GEMM 峰值算力受损（2 卡约 **0.92×**、4 卡 **~1.36×**，反而不如占满全部 CU 的 Bulk-Synchronous）。

---

### 5.4 模式三：Fused, Sequential（Slides 39–42）

#### 执行模型（Slide 40）

将 GEMM 与 All-Scatter 彻底融合进**单个核函数**，并让 GPU 上**全部 CU（`num_cus`）**都参与计算与通信：每个工作组完成一个 GEMM Tile 后，无需经过本地 HBM 写回与重读，**直接从累加器寄存器出发**将结果本地写回并立即通过 `iris.store` 散播至所有远端 GPU，随后继续执行下一个 Tile 的 GEMM。

#### 完整 Triton 实现与启动代码（Slide 41）

```python
@triton.jit()
def persistent_gemm_all_scatter(A, B, C):
    pid = tl.program_id(0)
    for tile_id in range(pid, total_tiles, GEMM_SMS):
        acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=acc_dtype)
        ...
        for k in range(0, loop_k):
            a = tl.load(A_BASE)
            b = tl.load(B_BASE)
            acc += tl.dot(a, b)
            A_BASE += BLOCK_SIZE_K * stride_ak
            B_BASE += BLOCK_SIZE_K * stride_bk
        # Accumulator registers with C results
        c = acc.to(C.type.element_ty)
        # Store data to the global result using puts
        for remote_rank in range(world_size):
            if remote_rank == cur_rank:
                # For the current rank, we can use store
                tl.store(c_global + global_offset, c, mask=sub_mask)
            else:
                iris.store(
                    c_global + global_offset,
                    c,
                    cur_rank,
                    remote_rank,
                    heap_bases,
                    mask=sub_mask,
                )


# Launch Code
with torch.cuda.stream(main_stream):
    C = persistent_gemm_all_scatter[(num_cus,)](A, B, C)
```

#### 实测加速比表现（Slide 42）

Fused Sequential 消除了双核启动延迟、消除了瓦片锁开销、免除了通信核从本地 HBM 重读 `C` 的带宽浪费，同时保留了 **100% 的 CU 用于 GEMM 算力**：
- 在大 $K$ 计算密集型尺寸 **`8192×4608×36864`** 上表现一骑绝尘：4 卡达到 **~1.80×**、8 卡达到 **~1.50×**，大幅超越所有其他模式；
- 在其余尺寸上相较 Bulk-Synchronous 也有普遍提升（如 `8192×3584×14336` 8 卡达 **~1.62×**，`8192×4096×12288` 8 卡达 **~1.24×**）；
- 但在通信占比更高的尺寸上，因单个 CU 在执行 `iris.store` 期间无法同步计算下一 Tile，其峰值性能仍略逊于具有显式计算-通信并发的 Producer-Consumer 模式。

---

### 5.5 模式四：Fused, Workgroup-Specialized（Slides 43–46）

#### 执行模型（Slide 44）

结合了单核融合与生产者-消费者重叠的优势：在 `main_stream` 上启动**单个持久核函数**，在核函数内部根据工作组编号 `pid = tl.program_id(0)` 执行**工作组特化（Workgroup Specialization）**：
- `pid < GEMM_SMS` 的工作组专职执行 GEMM 计算，产出 Tile 后通过 `.wt` 写透并释放 `locks + tile_id`；
- `pid >= GEMM_SMS` 的 `COMM_SMS = NUM_SMS - GEMM_SMS` 个工作组专职执行 All-Scatter 通信，在 `locks + tile_id` 上自旋获取后立即向所有远端 Rank 发起 `iris.put`。

这种设计在保留全链路细粒度重叠的同时，消除了跨双流启动两个独立核函数的调度开销与时间错位。

#### 完整 Triton 实现与启动代码（Slide 45）

```python
@triton.jit()
def persistent_gemm_all_scatter(A, B, C):
    pid = tl.program_id(0)
    # Workgroup specialization:
    # Split the kernel into two paths, one that
    # performs the GEMM and another that performs the
    # communication. Uses persistent-kernel.
    if pid < GEMM_SMS:
        for tile_id in range(pid, total_tiles, GEMM_SMS):
            ...
            for k in range(0, loop_k):
                a = tl.load(A_BASE)
                b = tl.load(B_BASE)
                acc += tl.dot(a, b)
                A_BASE += BLOCK_SIZE_K * stride_ak
                B_BASE += BLOCK_SIZE_K * stride_bk
            # Accumulator registers with C results
            c = acc.to(C.type.element_ty)
            tl.store(
                c_global + global_offset,
                c,
                mask=sub_mask,
                cache_modifier=".wt",
            )
            tl.atomic_cas(
                locks + tile_id,
                0,
                1,
                sem="release",
                scope="gpu",
            )
    else:  # pid >= GEMM_SMS
        COMM_SMS = NUM_SMS - GEMM_SMS
        pid = pid - GEMM_SMS
        for tile_id in range(pid, total_tiles, COMM_SMS):
            while (
                tl.atomic_cas(
                    locks + tile_id,
                    1,
                    0,
                    sem="acquire",
                    scope="gpu",
                )
                == 0
            ):
                pass
            for remote_rank in range(world_size):
                if remote_rank != cur_rank:
                    iris.put(
                        c_global + global_offset,
                        c_global + global_offset,
                        cur_rank,
                        remote_rank,
                        heap_bases,
                        mask=sub_mask,
                    )


# Launch Code
with torch.cuda.stream(main_stream):
    C = persistent_gemm_all_scatter[(num_cus,)](
        A, B, C, GEMM_SMS, COMM_SMS
    )
```

#### 实测加速比表现（Slide 46）

Fused Workgroup-Specialized 在大输出尺寸与 2 卡配置中全面称王：
- **`8192×8192×28672`**：2 卡 **~1.47×**、4 卡 **~1.63×**、8 卡 **~1.43×**，全多卡配置第一；
- **`8192×8192×30720`**：2 卡 **~1.47×**、4 卡 **~1.60×**、8 卡 **~1.36×**，全多卡配置第一；
- **`8192×4096×12288`（2 卡）**达 **~1.67×**，**`8192×4096×14336`（2 卡）**达 **~1.60×**，**`8192×3584×14336`（2 卡）**达 **~1.50×**，均夺得 2 卡最优。

---

### 5.6 模式选择结论：“Which pattern should I use? All of them!”（Slide 47）

综合 6 组矩阵尺寸与 4 种 World Size 下的全部五组对照曲线（`torch+rccl` 基准 + 4 种 Iris 模式），课程给出了发人深省的核心工程结论——**没有任何一种单一模式能够通吃所有张量形状与卡数**：

| 矩阵尺寸（GEMM 规模） | 2 卡最优模式（约加速比） | 4 卡最优模式（约加速比） | 8 卡最优模式（约加速比） |
| :--- | :--- | :--- | :--- |
| **`8192×3584×14336`** | Fused WG-Specialized (~1.50×) | Unfused Producer-Consumer (~1.83×) | Unfused Producer-Consumer (**~2.48×**) |
| **`8192×4096×12288`** | Fused WG-Specialized (**~1.67×**) | Unfused Producer-Consumer (~1.58×) | Unfused Producer-Consumer (~1.55×) |
| **`8192×4096×14336`** | Fused WG-Specialized (**~1.60×**) | Unfused Producer-Consumer (**~1.65×**) | Unfused Producer-Consumer (~1.48×) |
| **`8192×4608×36864`** | Unfused Bulk-Sync (~1.33×) | Fused Sequential (**~1.80×**) | Fused Sequential (**~1.50×**) |
| **`8192×8192×28672`** | Fused WG-Specialized (~1.47×) | Fused WG-Specialized (**~1.63×**) | Fused WG-Specialized (~1.43×) |
| **`8192×8192×30720`** | Fused WG-Specialized (~1.47×) | Fused WG-Specialized (**~1.60×**) | Fused WG-Specialized (~1.36×) |

正如演讲者所总结：

> “仅仅在这 6 个尺寸上，答案就已经是‘视情况而定（it depends）’。Iris 主张：**我们应当拥有一种足够简便的方式来描述并快速实验上述任意一种模式，同时底层硬件也应当原生支持所有这些模式。**”

---

## 六、应用生态、Scale-Out 内存模型规划与未来路线图（Slides 48–51）

### 6.1 Iris 示例库与多卡应用生态（Slide 48）

开源仓库 `https://github.com/ROCm/iris/tree/main/examples` 已内置丰富的设备端多 GPU 算子与端到端应用示例：

| 应用 / 复合算子 | 当前状态 |
| :--- | :---: |
| **All-Load, All-Store** | ✓ 已完成（Completed） |
| **FlashDecode** | ✓ 已完成（Completed） |
| **Remote Atomics** | ✓ 已完成（Completed） |
| **GEMM + All-Scatter（4 种融合/非融合变体）** | ✓ 已完成（Completed） |
| **GEMM + One-Shot All-Reduce** | ✓ 已完成（Completed） |
| **GEMM + Atomic All-Reduce** | ✓ 已完成（Completed） |
| **GEMM + Ring-based All-Reduce** | 进行中（In Progress） |
| **All-Gather + GEMM** | 进行中（In Progress） |
| **GEMM + Reduce-Scatter** | 进行中（In Progress） |
| **Mixture of Experts（MoE）** | 进行中（In Progress） |
| **End-to-End Models（vLLM w/ Iris）** | 进行中（In Progress） |

### 6.2 Scale-Out 计划：面向多节点 RDMA 的局部性感知内存模型（Slide 49）

从单机多卡（Scale-Up）迈向多机集群（Scale-Out），Iris 提出沿用成熟清晰的 HIP/CUDA 内存模型，通过引入**局部性感知内存作用域（Locality-Aware Memory Scopes）**来统一覆盖片内、卡内、节点内与跨节点集群通信：

```python
# Synchronization Scopes（同步作用域）
block   # Block scope   （工作组 / CTA 作用域）
gpu     # GPU scope     （单卡设备作用域）
sys     # System scope  （单节点系统作用域，覆盖节点内多 GPU 与 Host）
world   # World scope   （跨节点全局作用域，覆盖 RDMA 集群）

# Memory orders（内存序）
relaxed # Relaxed memory order
acquire # Acquire memory order
release # Release memory order
acq_rel # Consume / Acquire-Release memory order
```

在此统一抽象之上，Iris 的 Scale-Out 路线将提供：
- **底层 RDMA 原语（Low-level RDMA primitives）**；
- **通过清晰示例呈现的优化集合通信实现**；
- **快速原型验证细粒度计算/通信重叠方案的能力**。

### 6.3 后续演进方向与社区共建（Slides 50–51）

Iris 团队规划了两条并行的演进主线：

1. **库开发与产品化（Library Development）**：
   - 深度集成至主流大模型推理框架（如 vLLM）；
   - 持续完善库接口稳定性与产品级质量；
   - 落地多节点 Scale-Out 后端。
2. **应用与工作负载拓展（Applications and Workloads）**：
   - 补齐 `GEMM + Ring-based All-Reduce`、`All-Gather + GEMM`、`GEMM + Reduce-Scatter`、`Mixture of Experts (MoE)` 等核心分布式大模型算子；
   - 扩充跨领域示例、文档与工程用例。

Iris 坚持完全开源路线（`import iris` · `github.com/ROCm/iris`），鼓励 GPU 系统开发者试用、压测与提交 PR 共同塑造 Triton 多 GPU 编程生态。（注：Slide 51 为 AMD 2025 标准商标与技术免责声明。）
