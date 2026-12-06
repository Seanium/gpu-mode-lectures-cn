本讲由 AMD Research and Advanced Development（RAD）团队的 **Muhammad Awad**、**Muhammad Osama** 与 **Brandon Potter** 主讲，主题为 **Iris: First-Class Multi-GPU Programming Experience in Triton**（在 Triton 中构建一等公民级的多 GPU 编程体验）。课程以 AMD 开源项目 **Iris**（`github.com/ROCm/iris`，核心代码仅 370 行）为主线，剖析传统 PyTorch + RCCL/NCCL 主机发起式块同步集合通信的瓶颈，系统阐述 Iris 基于对称堆（Symmetric Heap / PGAS）的虚拟地址翻译机制、设备端远程 `load` / `store` 与多作用域原子操作原语、单页多 GPU 生产者-消费者范例、GEMM + All-Scatter 的四大融合与非融合并行模式（Unfused Bulk-Synchronous、Unfused Producer-Consumer、Fused Sequential、Fused Workgroup-Specialized）的 Triton 代码实现与 1–8 卡实测对比，以及面向多节点 RDMA 的 Scale-Out 内存模型规划。

---

## 一、项目概览与多 GPU 编程范式演进（Slides 01–10）

### Slide 01 · 封面：Iris——Triton 中的一等公民多 GPU 编程体验

![Slide 01：Iris 课程封面与主讲人信息](/assets/slides/lecture-078/slide-01.jpg)

**标题**：`iris`: First-Class Multi-GPU Programming Experience in Triton（Iris：在 Triton 中提供一等公民级的多 GPU 编程体验）

**主讲人与机构**：
- **Muhammad Awad**（`muhaawad@amd.com`）
- **Muhammad Osama**（`muhosama@amd.com`）
- **Brandon Potter**（`bpotter@amd.com`）
- **所属部门**：Research and Advanced Development (RAD), AMD（AMD 研究与先进开发部）

---

### Slide 02 · Iris 简介：370 行代码构建 Triton 原生 RMA 框架

![Slide 02：Iris 项目定位、核心目标与多 GPU 执行模型示意](/assets/slides/lecture-078/slide-02.jpg)

**核心介绍**：
- **Iris** 是一个开源的、基于 Triton 的**远程内存访问**（Remote Memory Access, RMA†）操作框架，核心实现仅用 **370 行代码**编写完成。Iris 在 Triton 内部直接提供类 SHMEM（OpenSHMEM / NVSHMEM / rocSHMEM 风格）的 API，用于多 GPU 编程。
- `[ ]` **让多 GPU 编程成为 Triton 的一等公民**，同时完整保留 Triton 原有的可编程性与执行性能。
- `[ ]` **提供熟悉的 PyTorch 风格与 Triton 风格 API**，分别用于宿主端（host-side）与设备端（device-side）抽象。

**导入与开源仓库**：

```python
import iris
# Github.com/ROCm/iris
```

**脚注**：`† RDMA support is WIP`（注：跨节点 RDMA 支持仍在开发中）。

**右侧时序图解析**：
- 纵轴为时间（`TIME`）自上而下推进，横轴包含一条 `CPU` 生命线与三条 GPU 生命线（`GPU1`、`GPU2`、`GPU3`）。
- CPU 在顶部通过一次短暂的执行（橙色块）向三张 GPU 同步下发核函数，随后进入等待阶段（长黄色条），直至所有 GPU 完成再做最终收尾（底部灰色块）。
- 在 GPU 侧，三张卡各自持续运行紫色长条所示的 Iris 融合核函数，核内直接持有不同颜色的数据分块（蓝、红、绿方块），并通过卡间密集交叉的白色双向通信连线直接完成全互联数据交换，全程无需返回 CPU 中转协调。

---

### Slide 03 · 传统范式：主机发起的块同步集合通信（Contemporary Approach）

![Slide 03：传统 PyTorch + RCCL 块同步多 GPU 执行范式](/assets/slides/lecture-078/slide-03.jpg)

**标题**：Contemporary Approach（当前主流方案）

**左侧代码：主机主线程与 RCCL 集合通信核**

```cpp
// MAIN CPU THREAD（CPU 主线程）
torch.cuda.set_device(rank)
A_KERNEL<<<..., stream>>>(buf);
RCCL<<<...>>>(buf);
B_KERNEL<<<..., stream>>>(buf);

// RCCL COMM KERNEL（RCCL 通信核函数）
// Per workgroup（按工作组执行）
for (step in collective_schedule) {
    post_peer();
    wait_peer();
}
```

**左侧图例**：
- **橙色块**：`CPU Execution`（CPU 执行）
- **绿色块**：`GPU Kernel Execution`（GPU 计算核函数执行）
- **紫色外框块**：`RCCL Kernel Execution`（RCCL 通信核函数执行）
- **蓝色块**：`Stream Synchronize`（流同步等待）
- **黄色条纹块**：`GPU-CPU Channel Operations`（GPU-CPU 通道操作）

**中间时序图解析**：
- CPU 先启动 `A_KERNEL`（三张 GPU 各自执行绿色计算块），并通过蓝色的流同步等待 `A_KERNEL` 全部完成。
- 图中第一条**红色实线**标示了 `A_KERNEL` 之后、进入 `RCCL` 之前的硬同步边界：CPU 必须重新介入，通过 `RCCL` 核启动集合通信；在紫色 `RCCL` 核内部，大量横向黄色条纹代表用于宿主-设备协调的 GPU-CPU Channel 操作，同时各 GPU 间按既定集合调度表（`collective_schedule`）进行 `post_peer()` / `wait_peer()` 交换。
- 图中第二条**红色虚线**标示了 `RCCL` 结束后的又一道同步边界：CPU 再次等待通信彻底结束后，方能启动下游的 `B_KERNEL`（绿色块）并再次流同步。

**右侧特征总结（ATTRIBUTES）**：
- **CPU 发起通信控制路径**（CPU initiates communication control path）：
  - 宿主与设备之间的同步依赖通道（channels）实现（Host-device synchronization achieved with channels）；
  - 通信呈现**块同步阶段**（Bulk-synchronous communication phases）。
- **远程设备通信无法提前启动**：由于 GPU 核函数之间存在显式的流同步屏障，上游算子即使已经产出部分数据块，也必须等待整个计算核执行完毕后才能开始跨卡传输（Remote device communication may not begin early due to stream synchronization between GPU kernels）。

---

### Slide 04 · Iris 范式：GPU 发起的细粒度计算与通信融合（World of Iris）

![Slide 04：Iris 范式下 GPU 自主发起通信与计算融合执行模型](/assets/slides/lecture-078/slide-04.jpg)

**标题**：World of `iris`（Iris 的世界）

**左侧代码：单次启动的融合计算通信核**

```cpp
// MAIN CPU THREAD（CPU 主线程）
torch.cuda.set_device(rank)
FUSED_KERNEL<<<..., stream>>>(buf);

// IRIS COMM + COMP KERNEL（Iris 通信 + 计算融合核）
// Per workgroup（按工作组执行）
compute();
if (need_to_put_to_peer) {
    store(dst, data, peer);
}
compute();
if (need_to_get_from_peer) {
    data = load(src, peer);
}
```

**左侧图例**：
- **橙色块**：`CPU Execution`（CPU 执行）
- **绿色块**：`GPU Kernel Execution`（GPU 核函数执行）
- **蓝色块**：`Stream Synchronize`（流同步等待）

**中间时序图解析**：
- 对比 Slide 03，CPU 仅在起始处执行一次核函数下发（单个橙色块），随后只需等待一次完整的流同步（单个蓝色长条），彻底消除了中间反复的 CPU 介入与通道操作。
- 三张 GPU（`GPU1`、`GPU2`、`GPU3`）各自运行一段连续的绿色融合核函数，在计算推进过程中随时通过跨卡连线直接执行 `store(dst, data, peer)` 写入对端或 `load(src, peer)` 拉取对端数据，形成无缝交织的计算-通信流水。

**右侧特征总结（ATTRIBUTES）**：
- **GPU 发起通信控制路径**（GPU initiates communication control path）：
  - 支持**动态通信阶段**（Dynamic communication phases），通信时机由设备端控制流实时决定。
- **无中间缓冲区**（No intermediate buffers）：
  - 数据直接写入目标应用张量显存（Data written directly to application），避免集合库内部 staging buffer 的拷贝与显存占用。
- **数据一经产出即可立即启动远程设备通信**（Remote device communication may begin **as soon as data** is produced）：
  - 天然适配基于分块的算法（Suitable for tiled algorithms）；
  - 天然适配按职责划分的通信/计算分区特化方案（Suitable for partitioned communication / computation schemes with specialized roles）。

---

### Slide 05 · Iris 核心架构总览：四大设计支柱

![Slide 05：Iris 面向 Triton 的多 GPU 库四大架构支柱总览](/assets/slides/lecture-078/slide-05.jpg)

**标题**：`iris`: Multi-GPU Library for Triton（Iris：面向 Triton 的多 GPU 编程库）

本页以四象限呈现 Iris 的整体设计全景（四象限全部高亮展示）：

1. **由专家打造，为规模而生**（Designed by Experts, Built for Scale）
   - 由 GPU 与分布式计算专家从零编写（Written from scratch by GPU and distributed computing experts）；
   - **极简依赖**：仅依赖 Triton、PyTorch 与 HIP runtime（Minimal dependencies: only Triton, PyTorch, HIP runtime）；
   - 在核心软件栈之外不引入任何外部框架或重型运行时（No external frameworks or heavyweight runtimes beyond core stack）。
2. **清晰的抽象层**（Clean Abstractions）
   - 在 Python 中完整实现**对称堆**（Full Symmetric Heap implementation in Python）；
   - 提供 Pythonic 的 **PyTorch 风格宿主端 API**，用于张量分配与构造（Pythonic PyTorch-like host APIs for tensor allocation and construction）；
   - 提供 Pythonic 的 **Triton 风格设备端 API**，用于加载、存储与原子操作（Pythonic Triton-style device APIs for load, store, and atomic ops）。
3. **通信与计算深度协同**（Communication + Computation）
   - 提供设备端集合通信示例：`broadcast`、`scatter`、`reduce` 等（Examples for device-side collective ops: broadcast, scatter, reduce, etc.）；
   - 提供多种锁变体，用于实现**通信与计算重叠**（Lock variants for communication and computation overlap）；
   - 借助**工作组特化**实现细粒度 **GEMM + 通信重叠**（Fine-grained GEMM + communication overlap via workgroup specialization）。
4. **原生可扩展设计**（Scalable by Design）
   - 完整支持 **Scale-Up**（单节点多 GPU 全互联）（Full scale-up (multi-GPU node) support）；
   - **Scale-Out**（多节点跨机扩展）正在开发中（Scale-out (multi-node) in progress）。

---

### Slide 06 · 架构支柱（一）：专家从零设计、极简依赖、面向扩展

![Slide 06：聚焦第一象限——专家设计、极简依赖与轻量栈](/assets/slides/lecture-078/slide-06.jpg)

本页在四象限布局中**单独高亮左上象限**（其余三个象限置灰），聚焦展开 Iris 的工程底座定位：

- **由专家打造，为规模而生**（Designed by Experts, Built for Scale）：
  - 由深耕 GPU 体系结构与分布式通信的专家从零手写实现，确保代码路径短小透明；
  - **极简依赖**：运行栈仅包含 **Triton**、**PyTorch** 与 **HIP runtime** 三大基础组件；
  - **无重型外部运行时**：不绑定外部通信框架或复杂代理守护进程，显著降低部署、调试与定制门槛。

---

### Slide 07 · 架构支柱（二）：清晰贴合直觉的对称堆与双端抽象

![Slide 07：聚焦第二象限——Python 对称堆与 PyTorch/Triton 风格抽象](/assets/slides/lecture-078/slide-07.jpg)

本页在四象限布局中**单独高亮右上象限**（其余三个象限置灰），聚焦展开 Iris 的编程接口抽象层：

- **清晰的抽象层**（Clean Abstractions）：
  - **纯 Python 实现的完整对称堆**（Full Symmetric Heap implementation in Python）：所有多卡共享显存管理均在 Python 层清晰组织；
  - **宿主端采用 PyTorch 风格 API**：开发者可直接复用熟悉的张量创建与初始化习惯（如 `iris.full`、`iris.zeros` 等）在对称堆上分配张量；
  - **设备端采用 Triton 风格 API**：在 `@triton.jit` 核函数内以近似 `tl.load` / `tl.store` / `tl.atomic_*` 的一致语法完成跨 GPU 访存与原子操作。

---

### Slide 08 · 架构支柱（三）：通信与计算协同及工作组特化

![Slide 08：聚焦第三象限——设备端集合通信、锁变体与工作组特化重叠](/assets/slides/lecture-078/slide-08.jpg)

本页在四象限布局中**单独高亮左下象限**（其余三个象限置灰），聚焦展开 Iris 的计算-通信协同能力：

- **通信与计算深度协同**（Communication + Computation）：
  - **设备端集合原语示例**：涵盖广播（`broadcast`）、散发（`scatter`）、归约（`reduce`）等常见分布式通信模式；
  - **多样化锁机制**（Lock variants）：提供适配不同同步粒度的设备端原子锁实现，支撑生产者-消费者流水线；
  - **工作组特化**（Workgroup specialization）：在单个融合核内为不同工作组分配计算或通信职责，实现分块级细粒度 GEMM 与通信重叠。

---

### Slide 09 · 架构支柱（四）：面向 Scale-Up 与 Scale-Out 的可扩展架构

![Slide 09：聚焦第四象限——单机 Scale-Up 与多机 Scale-Out 扩展路线](/assets/slides/lecture-078/slide-09.jpg)

本页在四象限布局中**单独高亮右下象限**（其余三个象限置灰），聚焦展开 Iris 的硬件拓扑扩展能力：

- **原生可扩展设计**（Scalable by Design）：
  - **完整支持 Scale-Up（单节点多 GPU）**：充分利用节点内高速互联（如 AMD Infinity Fabric / xGMI），通过统一虚拟地址空间映射直接执行跨卡读写与原子操作；
  - **Scale-Out（跨节点多机集群）推进中**：沿着一致的编程抽象与局部性感知内存作用域，向多节点 RDMA 网络平滑延伸。

---

### Slide 10 · Iris 核心架构总览回放：四大支柱全景汇总

![Slide 10：四大设计支柱重新全部高亮汇总](/assets/slides/lecture-078/slide-10.jpg)

本页将四个象限**重新全部高亮**，完成架构总览收束，明确 Iris 的整体价值闭环：以极简依赖的轻量底座为支撑，用对称堆 + PyTorch/Triton 双端抽象屏蔽底层多卡地址映射复杂度，向上释放细粒度计算-通信融合与跨节点扩展潜力。

---

## 二、Iris API 体系、对称堆机制与微基准实测（Slides 11–23）

### Slide 11 · 章节过渡：简洁、直观、熟悉的 Iris API 设计

![Slide 11：章节过渡页——Iris API 接口层概览](/assets/slides/lecture-078/slide-11.jpg)

**过渡标题**：The `iris` API surface — clean, simple, familiar（Iris 的 API 接口面——干净、简洁、熟悉）。

---

### Slide 12 · PyTorch 风格张量创建：`full` 接口详解

![Slide 12：PyTorch 风格张量分配接口 iris.full 的完整签名与文档字符串](/assets/slides/lecture-078/slide-12.jpg)

**标题**：PyTorch-Like Tensor Creation（类 PyTorch 张量创建）

**接口签名与完整文档注释**：

```python
def full(self, size, fill_value, *, out=None, dtype=None,
         layout=torch.strided, device=None, requires_grad=False):
    """
    Creates a tensor of size size filled with fill_value. The tensor's dtype is
    inferred from fill_value.
    The tensor is allocated on the Iris symmetric heap.

    Args:
        size (int...): a list, tuple, or torch.Size of integers defining the shape of
            the output tensor.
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

**中文参数说明**：
- **功能说明**：创建一个形状为 `size`、填充值为 `fill_value` 的张量，张量的数据类型（`dtype`）默认从 `fill_value` 自动推断；与标准 `torch.full` 的唯一关键差异在于，**该张量直接分配在 Iris 对称堆（symmetric heap）上**。
- **位置参数（Args）**：
  - `size (int...)`：定义输出张量形状的整数列表、元组或 `torch.Size`。
  - `fill_value (Scalar)`：用于填充输出张量的标量值。
- **关键字参数（Keyword Arguments）**：
  - `out (Tensor, optional)`：可选的输出张量缓冲区。
  - `dtype (torch.dtype, optional)`：期望返回张量的数据类型；默认 `None` 时沿用全局默认类型（见 `torch.set_default_dtype()`）。
  - `layout (torch.layout, optional)`：期望返回张量的内存布局，默认为 `torch.strided`。注意：无论传入何值，Iris 张量始终采用 `torch.strided` 布局。
  - `device (torch.device, optional)`：期望返回张量所在设备；默认 `None` 时使用默认张量类型的当前设备。
  - `requires_grad (bool, optional)`：是否由 PyTorch Autograd 记录对该返回张量的操作，默认为 `False`。

---

### Slide 13 · PyTorch 风格张量创建：完整构造接口族

![Slide 13：Iris 支持的完整 PyTorch 风格对称堆张量创建函数列表](/assets/slides/lecture-078/slide-13.jpg)

**标题**：PyTorch-Like Tensor Creation（类 PyTorch 张量创建）

本页在保留左侧 `full(...)` 完整定义的同时，在右侧补充展示 Iris 提供的完整张量构造接口族（**And more!**）：

```python
iris.ones(...)
iris.zeros(...)
iris.zero_like(...)

iris.arange(...)
iris.linespace(...)

iris.empty(...)
iris.randint(...)
iris.rand(...)
iris.randn(...)
```

上述工厂函数按用途分为三组：常量初始化（`ones`、`zeros`、`zero_like`）、序列生成（`arange`、`linespace`，注：原幻灯片拼写如此）、未初始化及随机分布张量（`empty`、`randint`、`rand`、`randn`），全部直接分配于 Iris 对称堆上，并返回标准可与 PyTorch / Triton 互操作的张量对象。

---

### Slide 14 · 设备端远程访存原语：`load` 与 `store` API

![Slide 14：设备端 Triton 远程 load 与 store 原语的签名、参数说明与跨卡方向图](/assets/slides/lecture-078/slide-14.jpg)

**标题**：Simple `load` & `store` APIs（简洁的 `load` 与 `store` 接口）

**左侧：`iris.load` 接口定义**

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
```

**右侧：`iris.store` 接口定义**

```python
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

**参数中文对照与底部跨卡通信示意图解析**：
- **`load(...)`（远程读取）**：
  - `pointer`：源张量的本地对称堆指针；`to_rank`：当前发起读取的 rank（例如 `GPU 0`）；`from_rank`：被读取数据的远端 rank（例如 `GPU 1`）；`heap_bases`：全局对称堆基址表指针；`mask`：可选布尔掩码张量，用于越界访存保护。
  - **底部左图**：`GPU 0`（标注 `to_rank`）向 `GPU 1`（标注 `from_rank`）发出 `load()` 请求（向右箭头），数据从 `GPU 1` 返回至 `GPU 0`（向左箭头）。
- **`store(...)`（远程写入）**：
  - `pointer`：目标张量的本地对称堆指针；`value`：待写入数据；`from_rank`：当前发起写入的 rank（例如 `GPU 0`）；`to_rank`：数据写入的目标远端 rank（例如 `GPU 1`）；`heap_bases`：对称堆基址表；`mask`：可选掩码（默认 `None`）。
  - **底部右图**：`GPU 0`（标注 `from_rank`）通过单向 `store()` 箭头将数据直接推送写入 `GPU 1`（标注 `to_rank`）。

---

### Slide 15 · Iris 对称堆（Symmetric Heap）与 PGAS 地址模型

![Slide 15：Iris 对称堆跨三进程虚拟地址空间映射示意](/assets/slides/lecture-078/slide-15.jpg)

**标题**：`iris` Symmetric Heap（Iris 对称堆）

**左侧核心原理要点**：
- **对称堆是一种分区全局地址空间（Partitioned Global Address Space, PGAS）抽象**（Symmetric Heap is a Partitioned Global Address Space (PGAS) abstraction）。
- **核心思想**：只需两个偏移量，即可推算出任意对称变量在远端进程中的准确虚拟地址：
  1. **目标进程的对称堆基址在其自身虚拟地址空间中的偏移**（Offset of target Process' heap base in its virtual address space）；
  2. **该变量在对称堆内部的相对偏移**（Offset of the variable within the symmetric heap）。
- **分配约束**：对称变量的内存分配例程必须是**集合式**（collective）的（即所有进程按相同顺序分配相同大小），或者变量偏移量必须预先已知（Allocation routine for symmetric variables must be collective or offset must be known）。
- **基址交换**：初始化阶段必须在所有进程之间执行 `all_gather`，收集每个进程的对称堆基址表（Must `all_gather` the base heap addresses across all processes）。

**右侧地址空间图示解析**：
图中并列展示三个进程（`Process 0` / `P0`、`Process 1` / `P1`、`Process 2` / `P2`）各自从 `0x0` 起始的独立虚拟地址空间（Virtual Address Space）：
- 各进程的绿色对称堆区域被操作系统/HIP 映射在不同的虚拟基址处：
  - **Process 0（P0）**：`Heap Base = 0xFFFCABC0`
  - **Process 1（P1）**：`Heap Base = 0xFFFC0420`
  - **Process 2（P2）**：`Heap Base = 0xFFFB5140`
- 由于张量 `TENSOR_X`（紫色块）通过集合分配创建，它在三个进程对称堆内部的相对偏移**完全一致**，均为 `SymHeap Offset = 0x448`。因此任意进程只要知道本地 `TENSOR_X` 指针以及全员 `all_gather` 得到的 `heap_bases` 数组，就能用极低开销的整数加减直接算出远端进程中 `TENSOR_X` 的精确地址：

$$\text{ptr}_{\text{remote}} = \text{heap\_bases}[\text{target\_rank}] + (\text{ptr}_{\text{local}} - \text{heap\_bases}[\text{local\_rank}])$$

---

### Slide 16 · `load` API 实现总览：指针翻译与双进程地址空间映射

![Slide 16：iris.load 与底层指针翻译函数 __translate 的完整 Triton 实现](/assets/slides/lecture-078/slide-16.jpg)

**标题**：Implementation of `load` API（`load` API 的底层实现）

**左侧完整 Triton 代码**：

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

**代码与右侧双地址空间图联动解析**：
- 注意 `load` 内部调用 `__translate(pointer, to_rank, from_rank, heap_bases)` 时的参数传递语义：传入的 `pointer` 属于当前发起调用的 rank（在 `load` 签名中为 `to_rank`，即数据流向的接收方 `GPU 0`），因此它作为**地址翻译的源空间**（`__translate` 的 `from_rank`，对应右图左侧 `P0`），其堆基址 `from_base = 0xFFFCABC0`，对称堆偏移 `0x448`；而被读取数据的远端 GPU（在 `load` 签名中为 `from_rank`，即 `GPU 1`）作为**地址翻译的目标空间**（`__translate` 的 `to_rank`，对应右图右侧 `P1`），其堆基址 `to_base = 0xFFFC0420`，加上相同字节偏移 `0x448` 即得指向远端显存的 `translated_ptr`。
- 翻译完成后，由于单机多卡已建立 P2P 虚拟地址映射，`load` 只需执行一条标准 `tl.load(translated_ptr, mask=mask)` 即可直接经由互联总线（xGMI/NVLink）取回远端数据。

---

### Slide 17 · `load` API 逐步剖析（1）：顶层 `load` 封装逻辑

![Slide 17：高亮展示顶层 load 函数体，置灰底层 __translate 细节](/assets/slides/lecture-078/slide-17.jpg)

本页进入 `load` 实现的逐步代码拆解动画（第 1 步），**高亮上方 `load(...)` 函数体，置灰下方 `__translate(...)` 实现**：

- `load` 顶层逻辑仅包含三行：
  1. 调用 `__translate(pointer, to_rank, from_rank, heap_bases)`，将本地指针翻译为指向远端 rank 对称堆的等效指针 `translated_ptr`；
  2. 直接调用 Triton 原生指令 `tl.load(translated_ptr, mask=mask)` 发起跨卡访存；
  3. 返回读取结果 `result`。
- 这种极简封装意味着编译器能够完整保留 Triton 的向量化访存、缓存策略与寄存器调度优化，几乎不引入额外指令开销。

---

### Slide 18 · `load` API 逐步剖析（2）：加载源与目标进程堆基址

![Slide 18：高亮 __translate 中加载 from_base 与 to_base 两行代码并附说明框](/assets/slides/lecture-078/slide-18.jpg)

本页为逐步拆解第 2 步，**高亮 `__translate` 中的前两行并弹出标注框 `Load heap bases`（加载堆基址）**：

```python
from_base = tl.load(heap_bases + from_rank)
to_base = tl.load(heap_bases + to_rank)
```

- 从经由 `all_gather` 共享的 `heap_bases` 基址表中，分别读取源空间（图中 `P0`，`0xFFFCABC0`）的堆基址 `from_base` 与目标空间（图中 `P1`，`0xFFFC0420`）的堆基址 `to_base`。

---

### Slide 19 · `load` API 逐步剖析（3）：计算对称堆内偏移量

![Slide 19：高亮 __translate 中计算对称堆内字节偏移量的一行代码](/assets/slides/lecture-078/slide-19.jpg)

本页为逐步拆解第 3 步，**高亮偏移量计算行并弹出标注框 `Compute offset on current rank`（在当前 rank 上计算偏移量）**：

```python
offset = tl.cast(ptr, tl.uint64) - from_base
```

- 将传入的指针 `ptr` 转换为 64 位无符号整数 `tl.uint64`，减去本地堆基址 `from_base`（`0xFFFCABC0`），精确求出该变量在对称堆内部的字节偏移 `offset`（图中示例为 `0x448`）。

---

### Slide 20 · `load` API 逐步剖析（4）：叠加目标堆基址完成地址翻译

![Slide 20：高亮 __translate 中将偏移量叠加至目标堆基址的代码行](/assets/slides/lecture-078/slide-20.jpg)

本页为逐步拆解第 4 步，**高亮目标字节指针相加行并弹出标注框 `Add offset to destination's heap base`（将偏移量加至目标堆基址）**：

```python
to_base_byte = tl.cast(to_base, tl.pointer_type(tl.int8))
translated_ptr_byte = to_base_byte + offset
translated_ptr = tl.cast(translated_ptr_byte, ptr.dtype)
```

- 先将目标堆基址 `to_base`（`0xFFFC0420`）转为按字节寻址的 `int8*` 指针 `to_base_byte`，确保指针算术严格按字节偏移推进；
- 加上前一步算出的 `offset`（`0x448`）得到 `translated_ptr_byte`；
- 最后还原为与原始 `ptr` 一致的强类型指针 `ptr.dtype`，返回给上层 `tl.load`。

---

### Slide 21 · `load` API 逐步剖析（5）：完整翻译路径与代码回放

![Slide 21：全部代码恢复高亮，完整呈现 load 与 __translate 的端到端逻辑](/assets/slides/lecture-078/slide-21.jpg)

本页将 `load` 与 `__translate` 的**全部代码恢复高亮**，作为指针翻译机制的完整总结：从 `heap_bases` 查表、求偏移、按字节重定位到还原类型指针，全程仅需数条标量/地址算术指令，且 `store` 及后续所有远程原子操作均复用同一套 `__translate` 机制。

---

### Slide 22 · 微基准实测：8 卡 `load` 与 `store` 跨卡带宽热力图

![Slide 22：8 卡平台上 iris.load 与 iris.store 相对于 HBM 与 xGMI 可达带宽的归一化百分比热力图](/assets/slides/lecture-078/slide-22.jpg)

**标题**：Performance: `load` & `store`（`load` 与 `store` 性能实测）

**底部注释**：`Relative to achievable HBM and xGMI bandwidth.`（数值为相对于硬件可达本地 HBM 带宽与跨卡 xGMI 互联带宽的归一化百分比 `Normalized Bandwidth (%)`）。

**图表结构说明**：
- 左右两幅 8×8 热力图分别测试 `load`（左）与 `store`（右）在 8 GPU 节点（`00` 至 `07`）上任意源卡（纵轴 `Source GPU`）到任意目标卡（横轴 `Destination GPU`）的实测带宽效率。
- **主对角线元素**（`Source == Destination`）反映单卡本地 **HBM** 带宽利用率；**非对角线元素**（`Source != Destination`）反映跨卡 **xGMI** 互联带宽利用率。

**完整实测数据表（一）：`load` 归一化带宽（%）**

| Source \ Dest | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **00** | 93.3 | 98.7 | 99.0 | 97.9 | 97.7 | 99.1 | 97.5 | 96.3 |
| **01** | 99.1 | 96.2 | 98.4 | 99.0 | 98.4 | 97.9 | 97.6 | 96.9 |
| **02** | 98.7 | 98.3 | 99.2 | 98.2 | 96.7 | 96.8 | 96.0 | 96.4 |
| **03** | 98.1 | 98.9 | 99.0 | 96.5 | 97.7 | 97.3 | 95.5 | 96.0 |
| **04** | 98.0 | 98.6 | 96.6 | 97.1 | 99.0 | 99.2 | 98.8 | 98.5 |
| **05** | 98.6 | 97.8 | 97.3 | 97.2 | 99.2 | 99.9 | 98.4 | 98.5 |
| **06** | 97.7 | 97.5 | 95.7 | 95.9 | 98.8 | 99.4 | 95.2 | 98.4 |
| **07** | 96.3 | 97.1 | 96.1 | 96.0 | 99.0 | 99.1 | 98.4 | 97.2 |

**完整实测数据表（二）：`store` 归一化带宽（%）**

| Source \ Dest | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **00** | 99.8 | 98.7 | 98.1 | 96.5 | 97.8 | 98.1 | 96.5 | 95.9 |
| **01** | 98.9 | 99.3 | 97.5 | 98.2 | 97.6 | 97.7 | 96.4 | 96.2 |
| **02** | 98.3 | 97.5 | 99.2 | 98.1 | 95.4 | 96.3 | 94.9 | 95.1 |
| **03** | 97.9 | 98.6 | 98.0 | 99.8 | 96.5 | 96.6 | 95.9 | 95.6 |
| **04** | 97.6 | 97.8 | 96.0 | 97.5 | 98.6 | 98.5 | 98.0 | 98.4 |
| **05** | 97.7 | 97.8 | 96.8 | 96.8 | 98.4 | 99.4 | 98.5 | 98.4 |
| **06** | 96.5 | 96.0 | 95.3 | 95.4 | 97.6 | 97.6 | 99.2 | 97.5 |
| **07** | 95.7 | 96.6 | 95.8 | 95.4 | 98.5 | 98.5 | 98.0 | 99.7 |

**实测结论**：无论是本地 HBM 访问还是跨卡 xGMI 远程读写，Iris 的 `load` 与 `store` 全部达到硬件可达峰值的 **93.3%–99.9%**（绝大多数点位位于 96%–99.8% 区间），验证了纯 Triton 指针翻译实现几乎零带宽损耗。

---

### Slide 23 · 远程原子操作原语（Atomic Operations）与内存作用域

![Slide 23：Iris 远程原子操作 API 列表及内存语义与同步作用域说明](/assets/slides/lecture-078/slide-23.jpg)

**标题**：`atomic` Operations（原子操作）

**左侧核心接口签名**：

```python
@triton.jit
def atomic_add(pointer, val, from_rank, to_rank,
               heap_bases, mask=None, sem=None, scope=None)

@triton.jit
def atomic_cas(pointer, cmp, val, from_rank, to_rank,
               heap_bases, sem=None, scope=None)

@triton.jit
def atomic_xchg(pointer, val, from_rank, to_rank,
                heap_bases, mask=None, sem=None, scope=None)

@triton.jit
def atomic_xor(pointer, val, from_rank, to_rank,
               heap_bases, mask=None, sem=None, scope=None)
```

**更多原子原语（And more!）**：`atomic_and`、`atomic_or`、`atomic_min`、`atomic_max`。

**右侧完整文档说明**：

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

**核心参数中文释义**：
- `pointer`、`from_rank`、`to_rank`、`heap_bases`、`mask`：分别指定目标指针、发起方当前 rank、目标远端 rank、对称堆基址表与访存保护掩码（默认 `None`）。
- `sem`（内存语义 / Memory Semantics）：可选 `"acquire"`、`"release"`、`"acq_rel"`（Acquire-Release）与 `"relaxed"`，默认 `"acq_rel"`。
- `scope`（同步可见作用域 / Scope）：定义能观测到本次原子同步效果的线程范围，可选 `"cta"`（Cooperative Thread Array / 线程块级）、`"gpu"`（单卡设备级，默认）与 `"sys"`（系统级，用于跨 GPU 及 GPU-CPU 之间的强同步）。

---

## 三、Hello, Iris：单页多 GPU 生产者-消费者实战（Slides 24–28）

### Slide 24 · 章节过渡：Hello, Iris

![Slide 24：章节过渡页——Hello, iris](/assets/slides/lecture-078/slide-24.jpg)

**过渡标题**：Hello, `iris`——进入首个端到端多 GPU 编程实例。

---

### Slide 25 · 多 GPU 生产者-消费者示例（1）：宿主端初始化与核函数启动

![Slide 25：生产者-消费者示例第 1 步——高亮宿主端 main() 初始化与分卡启动逻辑](/assets/slides/lecture-078/slide-25.jpg)

**标题**：`iris`: Simple Producer-Consumer Example (`import iris`)

本页高亮展示左侧上方的宿主端 `main()` 函数，并通过三个标注框对应拆解其执行步骤：

```python
def main():
    dist.init_process_group(backend="nccl")
    iris_instance = iris.iris(heap_size=1 << 30)
    input = iris.randint(...)
    flags = iris.zeros(...)
    if iris_instance.local_rank() == 0:
        with torch.cuda.stream(producer_stream):
            producer_kernel[grid](input, flags, ...)
    else:
        with torch.cuda.stream(consumer_stream):
            consumer_kernel[grid](input, flags, ...)
```

**三步标注框说明**：
1. **初始化 Iris 实例**（Initialize an Iris Instance）：先通过 `dist.init_process_group(backend="nccl")` 初始化 PyTorch 进程组，再调用 `iris.iris(heap_size=1 << 30)` 分配 1 GiB 对称堆并完成全员基址交换。
2. **跨 rank 分配并初始化张量**（Allocate and initialize tensor across ranks）：利用 `iris.randint(...)` 分配数据张量 `input`，利用 `iris.zeros(...)` 分配同步标志位数组 `flags`（两者均位于对称堆上）。
3. **在不同 rank（GPU）上启动生产者与消费者核函数**（Launch producer-consumer kernels on different ranks (GPUs)）：rank 0 在 `producer_stream` 上启动 `producer_kernel`，其余 rank 在 `consumer_stream` 上启动 `consumer_kernel`。

---

### Slide 26 · 多 GPU 生产者-消费者示例（2）：生产者写入数据与释放信号

![Slide 26：生产者-消费者示例第 2 步——高亮 producer_kernel 的远程写入与原子释放信号](/assets/slides/lecture-078/slide-26.jpg)

本页将焦点移至左下方的 `producer_kernel`，高亮其核心设备端代码并给出两个标注框说明：

```python
@triton.jit
def producer_kernel(input_ptr, flag_ptr, ...):
    # Logic to produce data:
    iris.store(input_ptr + offsets, input_data,
               local_rank, to_rank, heap_bases, mask=mask)

    # Signal consumer kernel:
    compare = 0
    value = 1
    iris.atomic_cas(flag_ptr + pid, compare, value,
                    local_rank, to_rank, heap_bases, sem="release", scope="sys")
```

（注：原幻灯片代码第 4 行 `input_data` 后省略了逗号，且第 5 行首字母写作 `Local_rank`，此处保留语义完整的 Python 代码形态供参考。）

**两步标注框说明**：
1. **远程数据推送**：生产者核函数调用 `iris.store()`，将刚生成的数据分块直接写入目标远端 rank 的对称堆地址（Producer kernel places the data in remote ranks using `iris.store()`）。
2. **跨卡就绪发信**：调用 `iris.atomic_cas(..., compare=0, value=1, sem="release", scope="sys")` 对远端 `flag_ptr + pid` 执行原子比较交换；`sem="release"` 与 `scope="sys"` 确保此前的远程 `store` 数据对远端 GPU 全局可见后，标志位才翻转为 `1`，通知消费者可以安全读取（Using an atomic compare-and-swap, signal that the data is ready to be consumed）。

---

### Slide 27 · 多 GPU 生产者-消费者示例（3）：消费者自旋等待与拉取消费

![Slide 27：生产者-消费者示例第 3 步——高亮 consumer_kernel 的原子自旋等待与数据读取](/assets/slides/lecture-078/slide-27.jpg)

本页将焦点移至右侧的 `consumer_kernel`，高亮其等待与消费代码并给出两个标注框说明：

```python
@triton.jit
def consumer_kernel(input_ptr, output_ptr, ...):
    # Wait for producer's signal:
    result = 0
    while result == 0:
        compare = 1
        value = 0
        result = iris.atomic_cas(flag_ptr + pid, compare, value,
                                 local_rank, local_rank, heap_bases,
                                 sem="acquire", scope="sys")

    # Fetch data:
    data = iris.load(input_ptr + offsets, local_rank,
                     local_rank, heap_bases, mask)

    # Consume data:
    # ..
```

**两步标注框说明**：
1. **原子自旋等待信号**：消费者在 `while result == 0` 循环中反复对本地对称堆中的 `flag_ptr + pid` 执行 `iris.atomic_cas(..., compare=1, value=0, sem="acquire", scope="sys")`，直到生产者将其置为 `1` 并被当前消费者成功重置为 `0` 退出自旋；`sem="acquire"` 与 `scope="sys"` 与生产者的 `release` 形成严格的跨 GPU Happens-Before 同步配对（Using an atomic compare-and-swap, wait for the data ready to be ready）。
2. **读取并消费数据**：通过 `iris.load()` 从本地对称堆取出已就绪的数据块并进入后续计算逻辑（Fetch using `iris.load()` and consume the produced data）。

---

### Slide 28 · 多 GPU 生产者-消费者示例（4）：单页完整代码全景

![Slide 28：全量高亮的单页多 GPU 生产者-消费者完整代码与总结卡片](/assets/slides/lecture-078/slide-28.jpg)

本页撤去所有遮罩框，将 `main()`、`producer_kernel` 与 `consumer_kernel` 三段代码**完整同屏高亮呈现**，并在右下角亮出粉色总结卡片：

- **单页幻灯片即可写完完整的多 GPU 生产者-消费者代码**（Multi-GPU Producer-Consumer code in a single slide）。

这直观体现了 Iris 的设计哲学：开发者无需编写复杂的 C++/HIP 多卡通信胶水代码，在纯 Python + Triton 环境下即可用不到 40 行代码实现具备严格系统级内存序保障的细粒度跨 GPU 流水线。

---

## 四、多模式并行分类与 GEMM + All-Scatter 工程评测（Slides 29–47）

### Slide 29 · 章节过渡：多种并行模式，同一个 Iris

![Slide 29：章节过渡页——Many Patterns, One iris](/assets/slides/lecture-078/slide-29.jpg)

**过渡标题**：Many Patterns, One `iris`（多种计算-通信编排模式，统一于同一个 Iris 框架）。

---

### Slide 30 · Iris 融合与非融合模式分类体系及 GEMM + All-Scatter 问题定义

![Slide 30：Iris 融合与非融合模式分类树及 4 卡 GEMM + All-Scatter 矩阵分片示意](/assets/slides/lecture-078/slide-30.jpg)

**标题**：`iris` Taxonomy of Fused & Unfused Patterns (e.g., All-Scatter)（Iris 融合与非融合模式分类体系——以 All-Scatter 为例）

**左侧分类树（Patterns）**：
- **非融合模式（Unfused）**：计算与通信分别作为独立核函数启动
  - **块同步**（Bulk-Synchronous）
  - **生产者-消费者**（Producer-Consumer）
    - **工作队列**（Work Queue）
- **融合模式（Fused）**：计算与通信合入单个 GPU 核函数内执行
  - **顺序执行**（Sequential）
  - **生产者-消费者**（Producer-Consumer）
    - **工作组特化**（Workgroup-Specialized）
    - **波前特化**（Wave-Specialized*）
    - **工作队列**（Work Queue）

**底部脚注**：`* Not possible without in Triton lang (needs Gluon)`（注：波前特化目前在标准 Triton 语言中无法直接表达，需要借助更底层的 Gluon 方言实现）。

**右侧问题定义示意图（以 4 卡为例的 GEMM + All-Scatter）**：
- 每张 GPU（`GPU_0` 至 `GPU_3`）持有完整的左矩阵 $A \in \mathbb{R}^{m \times k}$，以及右矩阵 $B \in \mathbb{R}^{k \times n}$ 按列切分后的 $1/\text{num\_gpus}$ 分片（图中以黄、绿、蓝、紫四色标示 $B$ 的 4 个列条带）。
- 每张 GPU 本地执行分片 GEMM，算出输出矩阵 $C \in \mathbb{R}^{m \times n}$ 中对应的局部列条带（宽度为 $n / \text{num\_gpus}$）。
- 随后执行 **All-Scatter**：每张 GPU 将自己算出的 $n / \text{num\_gpus}$ 数据列条带散发至所有其他 GPU（Each GPU scatters `n/num_gpus` data to all other GPUs），最终四张 GPU 均持有完整的四色拼接矩阵 $C$。

---

### Slide 31 · 模式一导航：非融合、块同步（Unfused, Bulk-Synchronous）

![Slide 31：分类树高亮 Patterns -> Unfused -> Bulk-Synchronous 分支](/assets/slides/lecture-078/slide-31.jpg)

本页复用 Slide 30 的分类体系与 GEMM + All-Scatter 示意图，**在左侧分类树中单独高亮 `Patterns → Unfused → Bulk-Synchronous` 路径**（其余分支置灰），引出第一种基准实现模式。

---

### Slide 32 · 非融合块同步（原理与执行时序）：分阶段串行调度与波次量化尾效应

![Slide 32：Unfused Bulk-Synchronous 模式的 GPU0 多 CU 执行时间线图](/assets/slides/lecture-078/slide-32.jpg)

**标题**：`iris` Unfused, Bulk-Synchronous（Iris 非融合、块同步模式）

**核心策略**：
- 启动 GEMM 核函数，等待整个核函数执行完毕后，再启动 All-Scatter 通信核函数（Launch GEMM, wait for the kernel to finish, launch All-Scatter）。

**底部 `GPU_0`'s View 时序图与右侧图例解析**：
- 图中展示 `GPU_0` 上 5 个计算单元（`CU_0` 至 `CU_4`）随时间（`Time`）推进的执行状态，右侧图例依次为：黄点底纹 `Kernel Launch Latency`（核函数启动延迟）、深蓝块 `GEMM Kernel`、洋红块 `Communication Kernel`、紫红网纹 `Synchronize`（全局同步屏障）。
- 经过初始的核启动延迟后，`CU_0`–`CU_4` 并行处理第一波 5 个 GEMM 分块；当任务总量（如 6 个分块）无法整除 CU 数时，第二波仅 `CU_0` 在运行第 6 个 GEMM 分块，而 `CU_1`–`CU_4` 全部闲置（波次量化尾效应 / tail effect）。
- 直到整个 GEMM 核经过显式 `Synchronize` 屏障彻底结束后，`CU_0`–`CU_4` 才统一进入洋红色的 `COMM` 通信阶段（同样伴随尾波次闲置），计算与通信之间零重叠。

---

### Slide 33 · 非融合块同步（Triton 代码）：持久化 GEMM 与持久化 All-Scatter

![Slide 33：Unfused Bulk-Synchronous 模式的持久化 GEMM 核、All-Scatter 核与同流启动代码](/assets/slides/lecture-078/slide-33.jpg)

**标题**：`iris` Unfused, Bulk-Synchronous

**左侧：持久化 GEMM 核函数（`persistent_gemm`）**

```python
@triton.jit()
def persistent_gemm(
    A,
    B,
    C,
):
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
```

**右上：持久化 All-Scatter 核函数（`persistent_all_scatter`）**

```python
@triton.jit()
def persistent_all_scatter(
    C,
):
    pid = tl.program_id(0)

    for tile_id in range(pid, total_tiles, COMM_SMS):
        for remote_rank in range(world_size):
            if remote_rank != cur_rank:
                iris.put(C + global_offset, C + global_offset,
                         cur_rank, remote_rank,
                         heap_bases, mask=sub_mask)
```

**右下框选：宿主端启动代码（Launch Code）**

```python
with torch.cuda.stream(main_stream):
    C = persistent_gemm[(gemm_sms,)](
        A, B, C,
    )
with torch.cuda.stream(main_stream):
    persistent_all_scatter[(comm_sms,)](
        C,
    )
```

**代码要点**：两个持久化核函数按顺序提交至同一条 `main_stream`，由流语义保证严格串行；通信核遍历所有 `remote_rank != cur_rank`，调用 `iris.put` 从本地 HBM 重新读取 `C` 的分块并远程写入各对端 GPU。

---

### Slide 34 · 非融合块同步（性能评测）：6 种矩阵规模相对 RCCL 加速比

![Slide 34：Unfused Bulk-Synchronous 模式在 6 种 GEMM 形状与 1/2/4/8 卡上的相对 RCCL 加速比柱状图](/assets/slides/lecture-078/slide-34.jpg)

**标题**：`iris` Unfused, Bulk-Synchronous

**图表配置与图例**：
- 纵轴为相对 `torch+rccl` 基线的加速比（`Speedup vs RCCL`，基线恒为 `1.0`），横轴为参与卡数（`World Size`：`1`、`2`、`4`、`8`）。
- 6 个子图覆盖大模型推理与训练中典型的 6 组 $(M \times N \times K)$ 形状：
  - 上排：`8192×3584×14336`、`8192×4096×12288`、`8192×4096×14336`
  - 下排：`8192×4608×36864`、`8192×8192×28672`、`8192×8192×30720`
- 本页包含 2 组柱条：橙色为 `torch+rccl (unfused, bulk-synchronous)`，深紫色为 `iris (unfused, bulk-synchronous)`。

**实测趋势解读**：
- 即使尚未引入计算-通信重叠，仅靠 Iris 持久化核函数与无中间缓冲的直接 `iris.put`，在多数多卡配置下已明显超越 `torch+rccl`：
  - `8192×3584×14336` 上从 1 卡约 1.1× 稳步攀升至 8 卡约 **1.35×**；
  - `8192×4608×36864` 上在 1/2/4/8 卡分别达到约 **1.40× / 1.33× / 1.57× / 1.23×**；
  - `8192×4096×12288` 与 `8192×4096×14336` 在 2 卡和 4 卡实现约 **1.15×–1.23×** 加速。
- 但在输出宽度较大的 `8192×8192×28672` 与 `8192×8192×30720` 的 **8 卡**场景下，非融合块同步 Iris 略微落于 `1.0` 以下（约 **0.92×** 与 **0.88×**），说明大通信量且无重叠时，单纯串行直推无法隐藏全部跨卡传输开销。

---

### Slide 35 · 模式二导航：非融合、生产者-消费者（Unfused, Producer-Consumer）

![Slide 35：分类树高亮 Patterns -> Unfused -> Producer-Consumer 分支](/assets/slides/lecture-078/slide-35.jpg)

本页在左侧分类树中**单独高亮 `Patterns → Unfused → Producer-Consumer` 路径**（其余分支置灰），引出通过异步双流与分块锁实现计算-通信重叠的第二种模式。

---

### Slide 36 · 非融合生产者-消费者（原理与执行时序）：多流异步启动与分块锁流水

![Slide 36：Unfused Producer-Consumer 模式在 GPU0 上划分计算 CU 与通信 CU 并通过锁同步的时序图](/assets/slides/lecture-078/slide-36.jpg)

**标题**：`iris` Unfused, Producer-Consumer（Iris 非融合、生产者-消费者模式）

**核心策略**：
- 在不同的 HIP 流上异步同时启动 GEMM 核函数与 All-Scatter 核函数（Asynchronously launch GEMM and All-Scatter in separate kernels (on different HIP streams)）。
- **GEMM（生产者）**：每算出一个输出分块（tile），立即解锁对应的锁（GEMM, Produce a tile, unlock a lock）。
- **All-Scatter（消费者）**：在对应的锁上自旋等待，一旦解锁立即将该分块散发至其他 GPU（All-Scatter, Spin on the lock until unlocked and scatter the tile）。

**底部 `GPU_0`'s View 时序图解析**：
- 5 个 CU 被静态划分为两组并发执行：
  - `CU_0`、`CU_1`、`CU_2` 运行蓝色的 `Triton-based GEMM Kernel`，分两波计算 `Tile_0`–`Tile_2` 和 `Tile_3`–`Tile_5`；
  - `CU_3`、`CU_4` 同时在另一条流上运行洋红色的 `Iris-based AllScatter Kernel`，初始处于带黄锁图标的紫红网纹自旋等待状态（等待锁 0、锁 1）。
- 一旦 `CU_0` 算完 `Tile_0`、`CU_1` 算完 `Tile_1`，两条粗黄色箭头立即触发解锁，`CU_3` 与 `CU_4` 随即启动 `Tile_0` 与 `Tile_1` 的跨卡散发，并与 `CU_0`–`CU_2` 上正在进行的第二波 GEMM（`Tile_3`–`Tile_5`）高度时间重叠，随后继续通过短锁等待接力散发 `Tile_2`、`Tile_3` 等分块。

---

### Slide 37 · 非融合生产者-消费者（Triton 代码）：直写缓存与 GPU 级自旋锁同步

![Slide 37：Unfused Producer-Consumer 模式的完整 Triton 代码与双流启动代码](/assets/slides/lecture-078/slide-37.jpg)

**标题**：`iris` Unfused, Producer-Consumer

**左侧：带锁释放的生产者 GEMM 核函数**

```python
@triton.jit()
def persistent_gemm(
    A,
    B,
    C, locks,
):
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

        tl.store(C + global_offset, c, mask=sub_mask,
                 cache_modifier=".wt")
        tl.atomic_cas(locks + tile_id, 0, 1,
                      sem="release", scope="gpu")
```

**右上：带自旋锁获取的消费者 All-Scatter 核函数**

```python
@triton.jit()
def persistent_all_scatter(
    C, locks,
):
    pid = tl.program_id(0)

    for tile_id in range(pid, total_tiles, COMM_SMS):
        while tl.atomic_cas(locks + tile_id, 1, 0,
                            sem="acquire", scope="gpu") == 0:
            pass

        for remote_rank in range(world_size):
            if remote_rank != cur_rank:
                iris.put(C + global_offset, C + global_offset,
                         cur_rank, remote_rank,
                         heap_bases, mask=sub_mask)
```

**右下框选：双流异步启动代码（Launch Code）**

```python
with torch.cuda.stream(gemm_stream):
    C = persistent_gemm[(gemm_sms,)](
        A, B, C,
    )
with torch.cuda.stream(comm_stream):
    persistent_all_scatter[(comm_sms,)](
        C,
    )
```

**关键工程细节**：
- 生产者写回 `C` 时显式指定 `cache_modifier=".wt"`（Write-Through 直写穿透缓存），避免数据滞留在私有 L1 缓存中导致消费者核读取旧值；
- 由于生产者与消费者位于同一张 GPU 内（仅不同流/不同 CU），原子锁只需使用 `scope="gpu"`（配合 `sem="release"` 与 `sem="acquire"`），同步延迟显著低于跨系统作用域。

---

### Slide 38 · 非融合生产者-消费者（性能评测）：双流细粒度重叠的显著加速

![Slide 38：新增亮洋红色 iris (unfused, producer-consumer) 柱条后的 6 子图加速比对比](/assets/slides/lecture-078/slide-38.jpg)

**标题**：`iris` Unfused, Producer-Consumer

本页在 6 个子图中新增第三组柱条——**亮洋红色** `iris (unfused, producer-consumer)`，与前两种模式同图对比：

- **中小 N 形状爆发式提升**：
  - `8192×3584×14336` 在 4 卡跃升至约 **1.82×**，在 8 卡飙升至约 **2.48×**（远超块同步的 1.35×）；
  - `8192×4096×12288` 在 2/4/8 卡达到约 **1.41× / 1.59× / 1.55×**；
  - `8192×4096×14336` 在 2/4/8 卡达到约 **1.48× / 1.66× / 1.48×**。
- **彻底扭转大 N 8 卡回退**：在 `8192×8192×28672` 与 `8192×8192×30720` 的 8 卡场景下，加速比从块同步的 ~0.9× 跃升至约 **1.32×** 与 **1.25×**。
- **瓶颈显现**：在计算极度密集的 `8192×4608×36864`（$K=36864$）上，划拨部分 CU 专职通信削弱了 GEMM 算力，导致 1/2/4/8 卡表现（约 **1.01× / 0.92× / 1.36× / 1.19×**）反而低于全卡做 GEMM 的块同步 Iris。

---

### Slide 39 · 模式三导航：融合、顺序执行（Fused, Sequential）

![Slide 39：分类树高亮 Patterns -> Fused -> Sequential 分支](/assets/slides/lecture-078/slide-39.jpg)

本页在左侧分类树中**单独高亮 `Patterns → Fused → Sequential` 路径**（其余分支置灰），正式进入单核融合（Fused）家族的第一种模式。

---

### Slide 40 · 融合顺序执行（原理与执行时序）：单核计算后立即跨卡分发

![Slide 40：Fused Sequential 模式的单核计算-通信交替执行时序图](/assets/slides/lecture-078/slide-40.jpg)

**标题**：`iris` Fused, Sequential（Iris 融合、顺序执行模式）

**核心策略**：
- 启动**单个融合核函数**，同时包含 GEMM 与 All-Scatter 逻辑（Launch a single kernel with both GEMM and All-Scatter）。
- 每个工作组在完成一个 GEMM 分块计算后，直接将其散发至其他 GPU（GEMM, Produce a tile, and immediately scatter it to other GPUs）。

**底部 `GPU_0`'s View 时序图与图例解析**：
- 左侧标注为 `Iris GEMM + All-Scatter Kernel`，右侧图例用大括号将深蓝 `GEMM Tile` 与浅蓝 `Communication Tile` 归入同一 `Fused GEMM + Comm Kernel`，且全程仅经历一次 `Kernel Launch Latency`，**彻底消除核间 `Synchronize` 屏障**。
- `CU_0`–`CU_4` 全部投入 GEMM 计算，每个 CU 算完自身分块后紧接着执行一段浅蓝色 `COMM` 远程写入；相比块同步模式，既省去了第二次核启动和全局同步，又免去了先落盘 HBM 再重读的显存带宽开销（直接从寄存器发送）。但在单个 CU 内部，`GEMM` 与 `COMM` 仍是顺序串行执行，且 `CU_0` 处理尾分块时仍存在波次量化尾效应。

---

### Slide 41 · 融合顺序执行（Triton 代码）：寄存器直出远程 `iris.store`

![Slide 41：Fused Sequential 模式单核 persistent_gemm_all_scatter 的完整 Triton 代码与单流启动代码](/assets/slides/lecture-078/slide-41.jpg)

**标题**：`iris` Fused, Sequential

**完整单核实现（`persistent_gemm_all_scatter`，原幻灯片以折线箭头连接左右两栏）**：

```python
@triton.jit()
def persistent_gemm_all_scatter(
    A,
    B,
    C,
):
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
```

**右下框选：单次启动代码（Launch Code）**

```python
with torch.cuda.stream(main_stream):
    C = persistent_gemm_all_scatter[(num_cus,)](
        A, B, C,
    )
```

**关键工程差异**：与前两种模式调用 `iris.put`（需从显存读再发往远端）不同，此处累加器结果 `c` 尚驻留在片上寄存器中，本地 rank 直接 `tl.store`，远端 rank 直接调用 `iris.store(c_global + global_offset, c, ...)` 将寄存器内容推向远端显存，节省了一次完整的本地 HBM 读写往返，也无需任何原子锁。

---

### Slide 42 · 融合顺序执行（性能评测）：与非融合模式对比分析

![Slide 42：新增浅紫蓝色 iris (fused, sequential) 柱条后的 6 子图加速比对比](/assets/slides/lecture-078/slide-42.jpg)

**标题**：`iris` Fused, Sequential

本页在 6 个子图中新增第四组柱条——**浅紫蓝色** `iris (fused, sequential)`：

- **大 $K$ 计算密集型场景夺冠**：在 `8192×4608×36864` 上，融合顺序执行充分发挥全卡 CU 算力并省去 HBM 往返读写，在 4 卡达到约 **1.79×**、8 卡达到约 **1.49×**，大幅领先其他所有已出场模式。
- **中小 $K$ 场景定位清晰**：在 `8192×3584×14336`（8 卡约 1.62×）、`8192×4096×12288`（8 卡约 1.25×）、`8192×4096×14336`（8 卡约 1.20×）以及大 $N$ 形状上，它稳定优于非融合块同步，但因缺乏计算-通信并发重叠，在通信占比更高时仍不及非融合生产者-消费者模式。

---

### Slide 43 · 模式四导航：融合、工作组特化（Fused, Workgroup-Specialized）

![Slide 43：分类树高亮 Patterns -> Fused -> Producer-Consumer -> Workgroup-Specialized 分支](/assets/slides/lecture-078/slide-43.jpg)

本页在左侧分类树中**单独高亮 `Patterns → Fused → Producer-Consumer → Workgroup-Specialized` 路径**（其余分支置灰），引出兼具单核启动与异步重叠优势的第四种核心模式。

---

### Slide 44 · 融合工作组特化（原理与执行时序）：单核内按 `pid` 划分计算与通信 CU

![Slide 44：Fused Workgroup-Specialized 模式在单核内划分计算与通信工作组并流水重叠的时序图](/assets/slides/lecture-078/slide-44.jpg)

**标题**：`iris` Fused, Workgroup-Specialized（Iris 融合、工作组特化模式）

**核心策略**：
- 启动**单个融合核函数**，同时包含 GEMM 与 All-Scatter（Launch a single kernel with both GEMM and All-Scatter）。
- 利用工作组编号 `pid` 将一部分工作组导向 GEMM 计算路径，另一部分工作组导向 All-Scatter 通信路径（Use Workgroup ID (`pid`) to direct some workgroups to GEMM and some to All-Scatter）。
- 通信工作组通过**自旋锁**（spinlock）等待数据就绪；GEMM 工作组每完成一个分块便解锁对应锁位（Communication uses a spinlock to wait for the data to be ready, GEMM unlocks the lock when a tile is produced）。

**底部 `GPU_0`'s View 时序图解析**：
- 相比 Slide 36（双流非融合，GEMM 与 All-Scatter 有各自独立的启动延迟块），本模式**所有 5 个 CU 共享同一次统一的 `Kernel Launch Latency`**，消除双流调度偏差与额外启动开销。
- 在同一个融合核内，`CU_0`、`CU_1`、`CU_2` 承担深蓝色 GEMM 分块计算（`Tile_0`–`Tile_5`），`CU_3`、`CU_4` 承担浅蓝色 All-Scatter 通信；`CU_0` 完成 `Tile_0` 后经黄色箭头触发解锁，`CU_3` 立刻开始散发 `Tile_0`，并依次接力等待锁并散发 `Tile_2`、`Tile_4`，`CU_4` 则负责散发 `Tile_1`、`Tile_3`、`Tile_5`，形成紧凑的片内单核流水线。

---

### Slide 45 · 融合工作组特化（Triton 代码）：单核双路径分支与锁同步

![Slide 45：Fused Workgroup-Specialized 模式单核双分支 persistent_gemm_all_scatter 的完整 Triton 代码](/assets/slides/lecture-078/slide-45.jpg)

**标题**：`iris` Fused, Workgroup-Specialized

**完整单核双路径实现（原幻灯片以折线箭头连接左右两栏）**：

```python
@triton.jit()
def persistent_gemm_all_scatter(
    A,
    B,
    C,
):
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

            tl.store(c_global + global_offset, c, mask=sub_mask,
                     cache_modifier=".wt")
            tl.atomic_cas(locks + tile_id, 0, 1, sem="release",
                          scope="gpu")
    else:  # pid >= GEMM_SMS
        COMM_SMS = NUM_SMS - GEMM_SMS
        pid = pid - GEMM_SMS
        for tile_id in range(pid, total_tiles, COMM_SMS):
            while tl.atomic_cas(locks + tile_id, 1, 0,
                                sem="acquire", scope="gpu") == 0:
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
```

**右下框选：单次启动代码（Launch Code）**

```python
with torch.cuda.stream(main_stream):
    C = persistent_gemm_all_scatter[(num_cus,)](
        A, B, C, GEMM_SMS, COMM_SMS
    )
```

**代码要点**：单次以全卡计算单元数 `(num_cus,)` 启动持久化融合核，由 `if pid < GEMM_SMS:` 将工作组硬切分为计算组与通信组（`COMM_SMS = NUM_SMS - GEMM_SMS`），通信组将 `pid` 重映射为 `pid - GEMM_SMS` 后按步长 `COMM_SMS` 轮询各 `tile_id` 的 GPU 级原子锁并执行 `iris.put`。

---

### Slide 46 · 融合工作组特化（性能评测）：四种模式全量对比

![Slide 46：新增深靛紫色 iris (fused, workgroup-specialized) 柱条后的五方案全量性能对比图](/assets/slides/lecture-078/slide-46.jpg)

**标题**：`iris` Fused, Workgroup-Specialized

本页加入第五组柱条——**深靛紫色** `iris (fused, workgroup-specialized)`，呈现全部 5 个方案在 6 种形状 × 4 种卡数下的完整对比：

- **大 $N$ 形状全面登顶**：
  - `8192×8192×28672`：在 2/4/8 卡分别达到约 **1.47× / 1.63× / 1.43×**，全面超越其余全部方案；
  - `8192×8192×30720`：在 2/4/8 卡分别达到约 **1.47× / 1.60× / 1.36×**，同样稳居第一。
- **2 卡多形状领先**：在 `8192×3584×14336`（约 **1.50×**）、`8192×4096×12288`（约 **1.67×**）与 `8192×4096×14336`（约 **1.60×**）的 2 卡配置中均取得最高加速比。
- **跨模式胜负分化显著**：
  - 在中小 $N$ 的 4 卡与 8 卡配置下，**非融合生产者-消费者**（亮洋红）凭借各自独立最优的寄存器/占用率编译配置，仍小幅领先融合工作组特化（如 `8192×3584×14336` 8 卡达 ~2.48× vs ~1.97×）；
  - 在超大 $K$ 的 `8192×4608×36864` 上，**融合顺序执行**（浅紫蓝）依然稳居榜首（4 卡 ~1.79×、8 卡 ~1.49×）。

---

### Slide 47 · 模式选型结论：没有唯一银弹，硬件与框架应当同时支持全部模式

![Slide 47：模式选型核心结论与 6 规模全量对比汇总](/assets/slides/lecture-078/slide-47.jpg)

**标题**：Which pattern should I use?（我究竟该选用哪一种模式？）

**左侧核心论断**：
- **全部都要！**（All of them!）
- 仅仅在这 6 组矩阵尺寸下，最优答案就已经是：**视具体情况而定**（Just with these 6 sizes, the answer is; it depends）。
- **`iris` 的核心主张**：我们应当拥有一种简洁的方式来描述并快速实验上述任意一种并行模式，并且我们的底层硬件也应当对所有这些模式提供良好支持（`iris` argues that we should have an easy way to describe and experiment with any of these patterns, and our hardware should support all of them）。

**右侧配图**：完整回放 Slide 46 的 6 子图五方案加速比柱状图，作为“不存在单一通吃模式”的直接实验证据。

---

## 五、应用生态、Scale-Out 路线图与社区共建（Slides 48–52）

### Slide 48 · Iris 应用生态与算子开发进度矩阵

![Slide 48：Iris 官方示例仓库中已完成与进行中的分布式应用及算子进度表](/assets/slides/lecture-078/slide-48.jpg)

**标题**：`iris` + More Applications!（Iris 赋能更多分布式应用！）

**完整应用进度表**：

| 应用 / 算子（Application） | 当前状态（Status） |
| :--- | :--- |
| All-Load, All-Store | ✓ 已完成（Completed） |
| FlashDecode | ✓ 已完成（Completed） |
| Remote Atomics | ✓ 已完成（Completed） |
| GEMM + All-Scatter (4) | ✓ 已完成（Completed） |
| GEMM + One-Shot All-Reduce | ✓ 已完成（Completed） |
| GEMM + Atomic All-Reduce | ✓ 已完成（Completed） |
| GEMM + Ring-based All-Reduce | ⏳ 进行中（In Progress） |
| All-Gather + GEMM | ⏳ 进行中（In Progress） |
| GEMM + Reduce-Scatter | ⏳ 进行中（In Progress） |
| Mixture of Experts (MoE) | ⏳ 进行中（In Progress） |
| End-to-End Models (vLLM w/ Iris) | ⏳ 进行中（In Progress） |

**示例仓库地址**：`https://github.com/ROCm/iris/tree/main/examples`

（注：表中 `GEMM + All-Scatter (4)` 对应第四章评测的全部 4 种模式实现。）

---

### Slide 49 · Scale-Out 计划：面向多节点 RDMA 的局部性感知内存模型

![Slide 49：Iris 多节点 Scale-Out 路线图与局部性感知内存作用域/内存序设计](/assets/slides/lecture-078/slide-49.jpg)

**标题**：The Scale-Out Plan（跨节点 Scale-Out 计划）

**左侧核心设计要点**：
- 借助熟悉的高层抽象，让多 GPU 编程变得简单直观（Multi-GPU programming made easy with familiar, high-level abstractions）。
- 通过引入**局部性感知内存作用域**（locality-aware memory scopes），扩展已经过充分定义的 HIP/CUDA 内存模型（Extend the well-defined HIP/CUDA memory models using locality-aware memory scopes）。
- **Iris 将提供**：
  - 底层 **RDMA 原语**（Low-level RDMA primitives）；
  - 通过清晰示例代码呈现的**优化集合通信实现**（Optimized collectives through clear examples）。
- Iris 能够支撑**细粒度通信/计算重叠方案的快速原型验证**（Iris enables fast prototyping of fine-grained communication/computation overlap）。

**右侧同步作用域与内存序定义**：

```python
# Synchronization Scopes（同步作用域）
block    # Block scope（线程块 / 工作组级作用域）
gpu      # GPU scope（单卡 GPU 级作用域）
sys      # System scope（单节点系统级作用域）
world    # World scope（跨节点集群全局作用域）

# Memory orders（内存序）
relaxed  # Relaxed memory order（宽松内存序）
acquire  # Acquire memory order（获取内存序）
release  # Release memory order（释放内存序）
acq_rel  # Consume memory order（注：原幻灯片注释写作 Consume memory order，语义为 Acquire-Release）
```

通过将既有 `block` → `gpu` → `sys` 三级层级自然延伸至第四级 `world`，Iris 旨在用同一套内存一致性模型无缝涵盖片内共享内存、卡内全局显存、节点内 xGMI 互联以及跨节点 RDMA 网络。

---

### Slide 50 · Iris 后续演进方向与开源社区倡议

![Slide 50：Iris 库开发与算子生态后续工作路线图及开源号召](/assets/slides/lecture-078/slide-50.jpg)

**标题**：Next Steps for Iris and On-going Work（Iris 后续计划与持续推进工作）

**左上：库开发与产品化（Library Development）**
- 与主流推理框架集成（Integration with inference frameworks）；
- 库功能完善与产品化打磨（Library improvements and productization）；
- 跨节点 Scale-Out 后端实现（Scale-out backend）。

**左下：应用与工作负载拓展（Applications and Workloads）**
- `GEMM + Ring-based All-Reduce`
- `All-Gather + GEMM`
- `GEMM + Reduce-Scatter`
- `Mixture of Experts (MoE)`（混合专家模型）
- 覆盖更多领域的示例、文档与工程用例（More examples, docs, and use cases — across all domains!）

**右侧开源号召与仓库标识**：
- 展示 `import iris`、`Github.com/ROCm/iris` 与紫色带翼的 Iris 项目 Logo。
- **社区寄语**：“我们为开发者打造了 Iris。去使用它、去压测它、去改进它——你的反馈与 PR 将共同塑造它的未来。并且 Iris 将永远保持开源。”（We built Iris for you. Use it, break it, improve it — your feedback and PRs shape its future. And Iris will always remain open source.）

---

### Slide 51 · 免责声明与商标归属（Disclaimer and Attribution）

![Slide 51：AMD 标准技术免责声明与商标归属声明页](/assets/slides/lecture-078/slide-51.jpg)

**标题**：Disclaimer and Attribution（免责声明与归属说明）

**免责声明全文中译**：
- 本文档所含信息仅供参考，如有变更恕不另行通知。尽管在编制本文档时已采取一切审慎措施，其内容仍可能存在技术误差、遗漏或排版错误，AMD 无义务更新或以其他方式更正此信息。Advanced Micro Devices, Inc. 不对本文档内容的准确性或完整性作出任何陈述或保证，亦不对与本文档所述 AMD 硬件、软件或其他产品的操作或使用相关的任何责任承担义务，包括不侵权、适销性或特定用途适用性的默示保证。本文档不授予任何知识产权许可（包括明示、默示或因禁止反言产生的许可）。适用于购买或使用 AMD 产品的条款与限制以双方签署的协议或 AMD 标准销售条款与条件为准（GD-18u）。

**版权与商标声明中译**：
- © 2025 Advanced Micro Devices, Inc. 保留所有权利。AMD、AMD 箭头标识、AMD CDNA、AMD Instinct、AMD ROCm、EPYC、AMD Infinity Cache（原文拼作 Infiinity Cache）、AMD Infinity Fabric 及其组合均为 Advanced Micro Devices 的商标；PCIe® 为 PCI-SIG Corporation 的注册商标。本出版物中使用的其他产品名称仅用于识别目的，可能为其各自所有者的商标。PyTorch、PyTorch 标识及相关标志为 Linux 基金会的商标。TensorFlow、TensorFlow 标识及相关标志为 Google Inc. 的商标。某些 AMD 技术可能需要第三方启用或激活，所支持的功能可能因操作系统而异，请向系统制造商确认具体特性。没有任何技术或产品能够做到绝对安全。

---

### Slide 52 · 封底：AMD 品牌标识

![Slide 52：AMD 官方品牌标识封底页](/assets/slides/lecture-078/slide-52.jpg)

本页为讲座标准封底页，居中展示 **AMD** 白色品牌字标与箭头徽标，标志着本讲（GPU MODE Lecture 78）全部内容结束。
