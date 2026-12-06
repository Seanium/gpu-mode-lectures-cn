本讲由 OpenAI 的 Peter Bell、Mario Lezcano 与 Keren Zhou 主讲，系统介绍构建于 Triton 编译器栈之上的显式底层分块 GPU 编程语言 **Gluon**，涵盖其语言设计动机、基于 $\mathbb{F}_2$ 的线性布局（Linear Layouts）代数框架、Blackwell 架构硬件极限（Speed-of-Light，SOL）矩阵乘法实战，以及 Proton 剖析器、四大编译插桩检测器与线性布局可视化工具链。

## 一、引言与 Gluon 语言设计（Slides 01–16）

### Slide 01 · 封面：Gluon——具备底层控制力的分块 GPU 编程

![Slide 01：Gluon 封面](/assets/slides/lecture-104/slide-01.jpg)

- **主标题**：Gluon
- **副标题**：具备底层控制力的分块 GPU 编程（Tile-Based GPU Programming with Low-Level Control）
- **主讲人**：Peter Bell、Mario Lezcano、Keren Zhou（OpenAI）
- **画面说明**：封面右侧为 Gluon / Triton 生态的六边形立方体徽标。

---

### Slide 02 · 课程议程（Agenda）

![Slide 02：课程议程](/assets/slides/lecture-104/slide-02.jpg)

本讲内容按四个核心部分展开：

- **Gluon 引言**（Introduction to gluon）
  - 设计动机及与 Triton 的对比（Motivation & comparison to Triton）
  - 语言设计（Language design）
- **线性布局深度解析**（Linear Layouts Deep-Dive）
- **实战案例：Blackwell 极致优化矩阵乘法**（Case Study: Optimized Blackwell Matmul）
- **开发者工具链**（Developer tools）
  - 性能剖析器（Profiler）
  - 检测器（Sanitizers）
  - 布局可视化工具（Layout visualizer）

---

### Slide 03 · 回顾 Triton：高阶分块 GPU 编程

![Slide 03：Triton 矩阵乘法示例与特点](/assets/slides/lecture-104/slide-03.jpg)

```python
@triton.jit
def matmul_kernel(A, B, C):
    # Compute C = A @ B
    m, n = compute_idxs(A, B, C)
    acc = tl.zeros(C.block_shape, dtype=tl.float32)
    for k in tl.range(0, A.shape[1], A.block_shape[1],
                      num_stages=4, warp_specialize=True):
        a = A.load([m, k])      # [BLOCK_M, BLOCK_K]
        b = B.load([n, k]).T    # [BLOCK_K, BLOCK_N]
        acc += tl.dot(a, b)     # [BLOCK_M, BLOCK_N]
    C.store([m, n], acc)
```

- **高抽象层级、面向分块（Tile-Based）的 GPU 编程模型**：开发者只需按分块维度描述加载、点积累加与写回逻辑。
- **良好的性能与极高的投入产出比**（Good performance, excellent effort/reward ratio）。
- **编译器代为处理大量底层复杂性**：包括数据布局选择、共享内存管理、多阶段流水线（`num_stages=4`）以及部分自动 Warp 特化（`warp_specialize=True`）。

---

### Slide 04 · 为什么需要一门新语言：Ampere 架构的对称执行模型

![Slide 04：Ampere 架构块级对称执行流](/assets/slides/lecture-104/slide-04.jpg)

- **Ampere 架构特点**
  - 不需要 Warp 特化（Not warp-specialized）。
  - 与线程块级（Block-level）编程模型高度契合。
- **图示说明**：右侧展示了 CTA 内 4 个 Warp（`warp 0`、`warp 1`、`warp 2`、`warp 3`）的对称控制流。所有 Warp 并行执行完全一致的步骤序列：`load a` $\rightarrow$ `load b` $\rightarrow$ 全局同步屏障 `sync` $\rightarrow$ `mma` $\rightarrow$ `loop`（循环回边跳回 `load a`）$\rightarrow$ 循环结束后统一执行 `epilogue`。这种高度对称的 SPMD 块级调度正是标准 Triton 的强项。

---

### Slide 05 · 为什么需要一门新语言：Blackwell 架构与 Warp 特化需求

![Slide 05：Blackwell 架构非对称 Warp 特化执行流](/assets/slides/lecture-104/slide-05.jpg)

- **Blackwell 架构特点**
  - **必须采用 Warp 特化**（Warp-specialization needed）。
  - **与块级编程模型产生结构错配**（Mismatch with block level programming model）。
  - **编译器可能错失最优调度方案**（Compiler may miss the best schedule）。
- **图示说明**：下方与右侧展示了 Blackwell 上典型的异构 Warp 分区调度，6 个 Warp 承担三种不同角色，各自维持独立循环：
  - `warp 0` 至 `warp 3`（Epilogue 分区）：`wait mma` $\rightarrow$ `epilogue` $\rightarrow$ `loop`（循环回边回到 `wait mma`）。
  - `warp 4`（数据加载分区）：`wait mma` $\rightarrow$ `load a` $\rightarrow$ `load b` $\rightarrow$ `loop`（循环回边回到 `wait mma`）。
  - `warp 5`（矩阵计算分区）：`wait load` $\rightarrow$ `mma` $\rightarrow$ `loop`（循环回边回到 `wait load`）。

---

### Slide 06 · 引入 Gluon：设计目标与工程权衡

![Slide 06：引入 Gluon 的目标与权衡](/assets/slides/lecture-104/slide-06.jpg)

- **核心目标**（Goals）
  - **更低层级，但仍保持开发生产力**（Lower level, but still productive）。
  - **熟悉的类 Triton API**（Familiar triton-like API）。
  - **赋能内核专家**（Empower kernel experts），将精细的硬件控制权交还给开发者。
  - **交付硬件理论极限性能**（Deliver SOL performance）。
- **明确权衡**（Trade-offs）
  - **不可跨硬件自动移植**（Not portable）。
  - **编写难度更高**（Harder to write）。

---

### Slide 07 · 张量布局（Tensor Layouts）：基本用法与类型体系

![Slide 07：Gluon 显式张量布局代码示例](/assets/slides/lecture-104/slide-07.jpg)

```python
@gluon.jit
def inplace_abs(x_ptr, BLOCK: gl.constexpr,
                layout: gl.constexpr):
    idxs = gl.arange(0, BLOCK, layout=layout)
    x = gl.load(x_ptr + idxs)
    gl.store(x_ptr + idxs, gl.abs(x))
```

- **定义张量元素在硬件线程之间的分布方式**（Defines how tensor is distributed among hardware threads）。
- **常见布局类型**：`BlockedLayout`、`SliceLayout` 等。
- **延迟决策机制**：`AutoLayout` 与 `CoalescedLayout` 允许开发者在非关键处暂缓指定具体布局，交由编译器推导。
- **统一数学泛化**：所有布局均可泛化为任意的**线性布局**（Linear Layout）。

---

### Slide 08 · 张量布局：面向专家的额外控制力

![Slide 08：显式张量布局带来的额外控制力](/assets/slides/lecture-104/slide-08.jpg)

**额外控制力**（Extra control）：

- **间接控制张量算子的底层 Lowering 方式**（Indirectly control how tensor operations are lowered）。
- **精确掌控何时执行 `gl.convert_layout` 布局转换，或选择重算**（Control when to `gl.convert_layout`, or recompute）。
- **自由探索非常规数据排布**（Experiment with unusual layouts）。

---

### Slide 09 · Warp 特化（Warp Specialization）：Fork-Join 分区模型

![Slide 09：Gluon Fork-Join 风格的 Warp 特化模型](/assets/slides/lecture-104/slide-09.jpg)

- **采用 Fork-Join 执行模型**（Fork-join model）。
- **结构组成**：包含一个默认分区（Default partition）与若干工作分区（Worker partitions）。
- **独立子内核**：每个分区独立运行各自的子内核逻辑（Each partition runs its own sub-kernel）。
- **图示说明**：流程图展示了 `gl.warp_specialize` 的派发与汇合路径——主执行流在 `gl.warp_specialize` 处分叉为并行的 `Default Worker`、`Worker 1` 和 `Worker 2`，待各工作分区执行完毕后统一汇合至 `Continuation` 继续后续执行。

---

### Slide 10 · 共享内存（Shared Memory）：静态分配与软件流水线

![Slide 10：Gluon 显式共享内存分配与索引](/assets/slides/lecture-104/slide-10.jpg)

```python
smem = gl.allocate_shared_memory(
    [3, BLOCK], layout=SwizzledSharedLayout(...))
smem.index(0).store(x)
y = smem.index(0).load(layout)
```

- **编译期静态内存分配器**（Compile-time static allocator）。
- **支撑 Warp 特化代码中的跨分区通信**（Enables communication in warp-specialized code）。
- **动态索引赋能软件流水线**（Dynamic indexing enables software pipelining）：例如上例中 `[3, BLOCK]` 的第一维即为 3 级环形缓冲区，通过 `.index(...)` 切换阶段。

---

### Slide 11 · 硬件原语（Hardware Intrinsics）：显式 TMA 与 mbarrier 编程

![Slide 11：Gluon 硬件原语与 TMA 异步加载示例](/assets/slides/lecture-104/slide-11.jpg)

```python
from [...].nvidia.blackwell import mbarrier, tma

@gluon.jit
def load_with_tma(desc, coord, layout):
    bar = mbarrier.allocate_mbarrier()
    smem = gl.allocate_shared_memory(...)
    mbarrier.init(count=1)
    mbarrier.expect(bar, desc.nbytes_per_cta)
    tma.async_load(desc, coords, bar, smem)
    mbarrier.wait(bar, phase=0)
    return smem.load(layout)
```

- **直接暴露底层硬件原语**：例如 Tensor Cores 与 TMA（Tensor Memory Accelerator）。
- **要求开发者深入理解底层硬件机制**（Requires understanding of the hardware）。
- **支持显式异步编程**（Enables explicit async programming）：通过 `mbarrier.allocate_mbarrier`、`init`、`expect`、`tma.async_load` 与 `mbarrier.wait` 完整掌控异步传输与相位同步。

---

### Slide 12 · 构建抽象（Building Abstractions）：不可变聚合类型 `@gluon.aggregate`

![Slide 12：Gluon 聚合类型 BarrierCounter 示例](/assets/slides/lecture-104/slide-12.jpg)

```python
@gluon.aggregate
class BarrierCounter:
    index: gl.tensor
    phase: gl.tensor
    num_barriers: gl.constexpr

    @gluon.must_use_result
    @gluon.jit
    def increment(self):
        next_index = self.index + 1
        rollover = next_index == self.num_barriers
        index = gl.where(rollover, 0, next_index)
        phase = gl.where(rollover, self.phase ^ 1, self.phase)
        return BarrierCounter(index, phase, self.num_barriers)
```

- **聚合类型（Aggregates）将数据与代码封装在一起**（Aggregates combine data & code）。
- **聚合类型是不可变的**（Aggregates are immutable）：修改状态时须返回新的实例，并可配合 `@gluon.must_use_result` 装饰器在编译期防止调用者遗漏接收新状态（如上例中环形屏障计数器回绕时翻转 `phase ^ 1` 并返回新的 `BarrierCounter`）。

---

### Slide 13 · 编译器的职责（一）：高阶 Lowering 与抽象层级提升

![Slide 13：Gluon 编译器的高阶 Lowering 与指令展开](/assets/slides/lecture-104/slide-13.jpg)

尽管 Gluon 暴露了底层控制权，编译器仍然承担繁重的代码生成工作：

- **高阶 Lowering**（Advanced lowerings）：自动将带掩码访存、布局转换与跨线程归约编译为高效的底层指令序列。

```python
x = gl.load(ptrs, mask=mask, other=other)
y = gl.convert_layout(x, layout)
z = gl.sum(y, axis=-1)
```

- **适度抬升抽象层级**（Raising abstraction level）：单条 Gluon 硬件原语调用可根据分块尺寸自动展开为多条底层硬件指令，避免手动拆分循环。

```python
# May expand to many TMA instructions
a = tma.async_load(desc, [m, k], mbar, smem)
# May expand to many MMA instructions
tcgen05_mma(a, b, acc)
```

---

### Slide 14 · 编译器的职责（二）：静态共享内存分配与复用

![Slide 14：Gluon 编译器的静态共享内存生命周期复用](/assets/slides/lecture-104/slide-14.jpg)

- **静态内存分配**（Static memory allocation）：编译器执行生命周期分析，对互斥分支或生命周期不重叠的共享内存缓冲区自动复用物理地址空间。

```python
# memory usage = max(smem1.nbytes, smem2.nbytes)
if cond:
    smem1 = gl.allocate_shared_memory(...)
else:
    smem2 = gl.allocate_shared_memory(...)
```

上例中由于 `smem1` 与 `smem2` 位于互斥条件分支中，最终共享内存总占用仅为 $\max(\text{smem1.nbytes},\ \text{smem2.nbytes})$，而非两者之和。

---

### Slide 15 · 编译器的职责（三）：自动插入屏障与异步代理栅栏

![Slide 15：Gluon 编译器自动插入 bar.sync 与 async proxy fence](/assets/slides/lecture-104/slide-15.jpg)

- **自动屏障插入**（Barrier insertion）：当共享内存写入后紧接不同布局的读取时，编译器隐式插入线程块同步屏障 `bar.sync`，确保数据可见性。

```python
smem.store(x)
# Implicit bar.sync inserted
y = smem.load(y_layout)
```

- **自动异步代理栅栏插入**（Async-proxy fence insertion）：当通用代理写入共享内存后交由异步代理（如 TMA 引擎）写回全局内存时，编译器自动插入异步代理内存栅栏（`fence.proxy.async`）。

```python
smem.store(result)
# Implicit async proxy fence inserted
tma.async_store(desc, coords, mbar, smem)
```

---

### Slide 16 · 横向对比：Triton、Gluon 与 CuTe DSL

![Slide 16：Triton、Gluon 与 CuTe DSL 多维度对比表](/assets/slides/lecture-104/slide-16.jpg)

| 对比维度 | Triton | Gluon | CuTe DSL |
| :--- | :--- | :--- | :--- |
| **抽象形式**（Abstraction） | 抽象分块（Abstract Tiles） | 带显式布局的分块（Tiles w/ Layouts） | PTX + 布局工具（PTX + Layout Utils） |
| **编程粒度**（Level） | 线程块（Block） | Warp 分区（Warp Partitions） | 单线程（Thread） |
| **性能表现**（Performance） | ~80% SOL 或更高 | SOL（理论极限） | SOL（理论极限） |
| **多厂商支持**（Multi-Vendor） | ✅ | ✅ | ❌ |
| **跨硬件可移植**（Portable） | ✅ | ❌ | ❌ |
| **布局体系**（Layouts） | 隐藏（Hidden） | 线性布局（Linear Layouts） | CuTe Layouts |

---

## 二、线性布局深度解析（Slides 17–31）

### Slide 17 · 章节导引：线性布局（Linear Layouts）

![Slide 17：Linear Layouts 章节封面](/assets/slides/lecture-104/slide-17.jpg)

本节深入剖析 Gluon 与新一代 Triton 编译器背后的统一数学底座——**线性布局**（Linear Layouts）。

---

### Slide 18 · 什么是布局：同一张量在不同硬件排布下的映射对比

![Slide 18：两种不同硬件分布布局的 16x16 矩阵对比图](/assets/slides/lecture-104/slide-18.jpg)

- **图示解析**：本页并排对比了同一个 $16 \times 16$ 逻辑张量（纵轴 `dim0`，横轴 `dim1`）在寄存器中的两种截然不同的硬件分布方式：
  - **左图（行优先分块排布）**：每个线程持有 $2 \times 2$ 局部块，块内寄存器按行优先排布（第一行 `r0, r1`，第二行 `r2, r3`）；单个 Warp 的 32 个线程按 $4 \times 8$ 网格排布（沿 `dim1` 依次为 `t0..t7`，沿 `dim0` 依次为 `t0, t8, t16, t24`），覆盖前 8 行全部 16 列（`w0`）；两个 Warp 沿 `dim0` 堆叠，由 `w1` 覆盖后 8 行。
  - **右图（列优先分块排布）**：每个线程同样持有 $2 \times 2$ 局部块，但块内寄存器按列优先排布（第一列 `r0, r1`，第二列 `r2, r3`）；单个 Warp 的 32 个线程按 $8 \times 4$ 网格排布（沿 `dim0` 依次为 `t0..t7`，沿 `dim1` 依次为 `t0, t8, t16, t24`），覆盖全部 16 行的前 8 列（`w0`）；两个 Warp 沿 `dim1` 排布，由 `w1` 覆盖后 8 列。

---

### Slide 19 · 什么是布局：线性布局之前的专用布局类（`BlockedLayout` 示例）

![Slide 19：BlockedLayout 代码定义与对应的 16x16 分布图](/assets/slides/lecture-104/slide-19.jpg)

- 在引入线性布局之前，编译器维护了多套相互独立的布局类，以分别适配程序中的不同使用场景。
- 例如，Slide 18 左图所示的排布需要用如下 `BlockedLayout` 描述：

```python
ttgl.BlockedLayout(
    size_per_thread=[2, 2],
    threads_per_warp=[4, 8],
    warps_per_cta=[2, 1],
    order=[1, 0])
```

- **图示对应**：右侧 $16 \times 16$ 网格直观展示了上述参数——每线程负责 $[2, 2]$ 元素（`r0..r3`），每 Warp 按 $[4, 8]$ 组织 32 个线程（`t0..t31`），每 CTA 按 $[2, 1]$ 沿 `dim0` 放置两个 Warp（`w0, w1`），且 `order=[1, 0]` 指定沿 `dim1` 方向优先排布（最内层连续维）。

---

### Slide 20 · 什么是布局：寄存器、共享内存与张量内存的碎片化布局家族

![Slide 20：寄存器、共享内存与张量内存的各类专用布局代码](/assets/slides/lecture-104/slide-20.jpg)

在统一之前，不同存储层级与硬件指令各自衍生了大量专用布局表示：

```python
# Register Layouts
BlockedLayout([2, 2], [4, 8], [2, 1], [1, 0])
SliceLayout(dim=1, layout)
// mma.sync register layouts (for A, B, and C, for each dtype)
// amd WMMA layouts

# Shared memory layouts
NVMMASharedLayout(swizzle_byte_width=32, element_bitwidth=16,
                  rank=2, transposed=False, fp4_padded=False)
SwizzledSharedLayout(vec=1, per_phase=1, max_phase=1, order=[0])

# Tensor memory Layouts
TensorMemoryLayout(block=tmem_shape, col_stride=1, two_ctas=two_ctas)
TensorMemoryScalesLayout()
```

随着硬件代际演进（NVIDIA `mma.sync`、WGMMA、TMEM 以及 AMD WMMA），逐对编写专用布局之间的转换与 Lowering 规则变得难以维护且极易引入缺陷。

---

### Slide 21 · 什么是布局：引入数学统一抽象的必要性

![Slide 21：引入数学工具的趣味过渡图](/assets/slides/lecture-104/slide-21.jpg)

- **画面文字**："I'm afraid we need to use MATH"（《飞出个未来》Bender 经典梗图，意为“看来我们不得不动用数学了”）。
- **承上启下**：面对上一页展示的碎片化布局类组合爆炸问题，唯有借助统一的数学抽象才能从根源上化繁为简。

---

### Slide 22 · 什么是布局：从硬件坐标到矩阵坐标的映射函数

![Slide 22：将布局建模为硬件坐标到矩阵坐标的函数 L(r, t, w)](/assets/slides/lecture-104/slide-22.jpg)

- **布局的本质**：布局刻画了数据在硬件上的排布方式（Layouts represent how data is laid out in hardware）。
- **函数化建模**：一种合理的表达方式是将其定义为**从硬件坐标到逻辑矩阵坐标的函数**（A reasonable way to represent this relationship is via a function from hardware to the matrix）。
- 对于右侧的 `BlockedLayout([2, 2], [4, 8], [2, 1], [1, 0])`，输入寄存器编号 $r \in [0, 4)$、线程（Lane）编号 $t \in [0, 32)$ 与 Warp 编号 $w \in [0, 2)$，其对应的矩阵坐标 $(\text{dim0}, \text{dim1})$ 为：

$$L(r, t, w) = \begin{pmatrix} \left\lfloor \dfrac{r}{2} \right\rfloor + 2 \left\lfloor \dfrac{t}{8} \right\rfloor + 8w \\[10pt] r \bmod 2 + 2(t \bmod 8) \end{pmatrix}$$

---

### Slide 23 · 什么是布局：按二进制位拆解硬件坐标映射

![Slide 23：将整数除法与取模拆解为二进制位拼接](/assets/slides/lecture-104/slide-23.jpg)

当各维度尺寸均为 2 的幂时，上一页函数中的整除与取模运算全部退化为**二进制位的提取与拼接**：

$$L(r, t, w) = \begin{pmatrix} \left\lfloor \dfrac{r}{2} \right\rfloor + 2 \left\lfloor \dfrac{t}{8} \right\rfloor + 8w \\[10pt] r \bmod 2 + 2(t \bmod 8) \end{pmatrix}$$

- **寄存器编号 $r$ 的 2 位二进制表示**：高位 `bit 1` 即 $r_1 = \lfloor r / 2 \rfloor$，低位 `bit 0` 即 $r_0 = r \bmod 2$。
- **线程编号 $t$ 的 5 位二进制表示**：高两位 `bit 4, bit 3` 即 $(t_4, t_3)$ 构成 $\lfloor t / 8 \rfloor$，低三位 `bit 2, bit 1, bit 0` 即 $(t_2, t_1, t_0)$ 构成 $t \bmod 8$。
- **Warp 编号 $w$ 的 1 位二进制表示**：即 $w_0$。

因此，整个映射函数可以直接写为二进制位的重排拼接：

$$L(r, t, w) = \begin{pmatrix} w_0\, t_4\, t_3\, r_1 \\ t_2\, t_1\, t_0\, r_0 \end{pmatrix}$$

---

### Slide 24 · 什么是布局：将位映射表示为二元矩阵与 `DistributedLinearLayout`

![Slide 24：二元线性变换矩阵与 DistributedLinearLayout 代码表示](/assets/slides/lecture-104/slide-24.jpg)

将二进制位拼接关系写成矩阵与向量的乘积（将输出按低位到高位排列，上 4 位对应 `dim 1`，下 4 位对应 `dim 0`）：

$$L(r, t, w) = \begin{pmatrix} w_0\, t_4\, t_3\, r_1 \\ t_2\, t_1\, t_0\, r_0 \end{pmatrix}$$

$$L(r, t, w) = \left(\begin{array}{cc|ccccc|c} 1 & 0 & 0 & 0 & 0 & 0 & 0 & 0 \\ 0 & 0 & 1 & 0 & 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 1 & 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 & 1 & 0 & 0 & 0 \\ \hline 0 & 1 & 0 & 0 & 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 & 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 & 0 & 1 \end{array}\right) \left(\begin{array}{c} r_0 \\ r_1 \\ \hline t_0 \\ t_1 \\ t_2 \\ t_3 \\ t_4 \\ \hline w_0 \end{array}\right) = \left(\begin{array}{c} r_0 \\ t_0 \\ t_1 \\ t_2 \\ \hline r_1 \\ t_3 \\ t_4 \\ w_0 \end{array}\right) = \begin{pmatrix} \overbrace{t_2\, t_1\, t_0\, r_0}^{\text{dim 1}} \\[8pt] \overbrace{w_0\, t_4\, t_3\, r_1}^{\text{dim 0}} \end{pmatrix}$$

在 Gluon 中，上述矩阵的每一列恰好对应一个硬件基向量（`reg_bases`、`lane_bases`、`warp_bases`），构成完整的 `DistributedLinearLayout`：

```python
ttgl.DistributedLinearLayout(
    reg_bases =[[0, 1], [1, 0]],
    lane_bases=[[0, 2], [0, 4], [0, 8], [2, 0], [4, 0]],
    warp_bases=[[8, 0]],
    shape=[16, 16])
```

- **基向量逐列对应**：$r_0 \mapsto [0, 1]$、$r_1 \mapsto [1, 0]$；$t_0, t_1, t_2 \mapsto [0, 2], [0, 4], [0, 8]$、$t_3, t_4 \mapsto [2, 0], [4, 0]$；$w_0 \mapsto [8, 0]$。

---

### Slide 25 · 线性布局实例：`mma.sync` 矩阵指令的寄存器片段映射

![Slide 25：NVMMADistributedLayout 与等效 DistributedLinearLayout 及 PTX 片段映射图](/assets/slides/lecture-104/slide-25.jpg)

```python
ttgl.NVMMADistributedLayout(
    version=[2, 0],
    warps_per_cta=[4, 1],
    instr_shape=[16, 8])

ttgl.DistributedLinearLayout(
    reg_bases =[[0, 1], [8, 0], [0, 8]],
    lane_bases=[[0, 2], [0, 4],
                [1, 0], [2, 0], [4, 0]],
    warp_bases=[[16, 0], [32, 0]],
    shape=[64, 16])
```

- **图示解析**：右侧为 NVIDIA PTX 文档中 `mma.sync` 矩阵指令的 `%laneid:{fragments}` 寄存器分布图（尺寸 $16 \times 16$，由左右两个 $16 \times 8$ 指令块拼接而成）。
  - 同一线程的连续寄存器 `a0, a1` 位于同行相邻两列（`reg_bases[0] = [0, 1]`）；`a2, a3` 下移 8 行（`reg_bases[1] = [8, 0]`）；`a4..a7` 右移 8 列（`reg_bases[2] = [0, 8]`）。
  - 线程 `T0..T3` 沿列步进 2（`[0, 2], [0, 4]`），`T0, T4, ..., T28` 沿行逐行步进（`[1, 0], [2, 0], [4, 0]`）。
  - 4 个 Warp 沿行方向堆叠（`warp_bases = [[16, 0], [32, 0]]`），总张量形状为 `[64, 16]`。可见复杂的硬件 MMA 寄存器排布在 `DistributedLinearLayout` 下仅需寥寥数个基向量即可精确刻画。

---

### Slide 26 · 线性布局实例：归约与广播（`SliceLayout` 的线性基表示）

![Slide 26：沿 dim=1 归约后 SliceLayout 对应的线性基向量退化](/assets/slides/lecture-104/slide-26.jpg)

```python
linear = ttgl.DistributedLinearLayout(
    reg_bases =[[0, 1], [1, 0]],
    lane_bases=[[0, 2], [0, 4], [0, 8], [2, 0], [4, 0]],
    warp_bases=[[8, 0]],
    shape=[16, 16])

gl.static_assert(x.layout == linear)
y = gl.sum(x, dim=1)
gl.static_assert(y.layout == SliceLayout(dim=1, linear))

slice = ttgl.DistributedLinearLayout(
    reg_bases =[[1]],
    lane_bases=[[0], [0], [0], [2], [4]],
    warp_bases=[[8]],
    shape=[16])
```

- **原理解析**：对二维张量 `x`（形状 `[16, 16]`，分布如右图所示）沿 `dim=1` 求和归约后，得到的一维张量 `y`（形状 `[16]`）具有 `SliceLayout(dim=1, linear)`。在线性布局表示中，这等价于直接投影掉第 1 维：
  - 原先作用于 `dim=1` 的寄存器基 `[0, 1]` 归约消失，仅剩 `reg_bases=[[1]]`；
  - 原先作用于 `dim=1` 的三个 Lane 基 `[0, 2], [0, 4], [0, 8]` 变为零向量 `[0], [0], [0]`，意味着沿这些线程维度存储的是**同一份归约结果的广播副本**（Broadcasting）。

---

### Slide 27 · 线性布局的严格数学定义：$\mathbb{F}_2$ 上的线性映射

![Slide 27：线性布局在 F2 有限域上的正式定义](/assets/slides/lecture-104/slide-27.jpg)

> **定义（Definition）**：一个**线性布局**（Linear Layout）是二元有限域 $\mathbb{F}_2$ 上的一个线性映射（A Linear Layout is a linear map over $\mathbb{F}_2$）。

- 回顾：$\mathbb{F}_2 = \{0, 1\}$，其中以按位异或（XOR）作为加法运算，以按位与（AND）作为乘法运算。
- 换言之：**线性布局本质上就是一个二元矩阵**，我们用 XOR 替代常规加法、用 AND 替代常规乘法来将其与输入坐标位向量相乘。

---

### Slide 28 · 线性布局与共享内存 Swizzling：XOR 偏移矩阵建模

![Slide 28：共享内存 XOR Swizzling 的线性映射矩阵与 8x8 排布图](/assets/slides/lecture-104/slide-28.jpg)

线性布局不仅能表达寄存器分布，由于 $\mathbb{F}_2$ 上的加法正是异或（XOR），它还天然涵盖共享内存用于消除 Bank 冲突的 **XOR Swizzling**：

$$L(o) = \begin{pmatrix} (o \bmod 8) \oplus \left\lfloor \dfrac{o}{8} \right\rfloor \\[10pt] \left\lfloor \dfrac{o}{8} \right\rfloor \end{pmatrix}$$

（注：原幻灯片中以 `^` 符号表示按位异或 $\oplus$。）将物理偏移 $o$ 展开为 6 位二进制向量 $(o_1, o_2, o_3, o_4, o_5, o_6)^T$（低 3 位为列内偏移、高 3 位为行号），对应的 $\mathbb{F}_2$ 矩阵变换为：

$$L(o) = \left(\begin{array}{cccccc} 1 & 0 & 0 & 1 & 0 & 0 \\ 0 & 1 & 0 & 0 & 1 & 0 \\ 0 & 0 & 1 & 0 & 0 & 1 \\ \hline 0 & 0 & 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 0 & 0 & 1 \end{array}\right) \begin{pmatrix} o_1 \\ o_2 \\ o_3 \\ o_4 \\ o_5 \\ o_6 \end{pmatrix} = \left(\begin{array}{c} o_1 \oplus o_4 \\ o_2 \oplus o_5 \\ o_3 \oplus o_6 \\ \hline o_4 \\ o_5 \\ o_6 \end{array}\right)$$

- **图示解析**：右侧给出了该映射作用在 $8 \times 8$ 分块（横轴为连续维 `K dim (contiguous)`，纵轴为 `M/N dim`）上的物理偏移分布表（编号 0 至 63）。第 0 行保持 `0..7`，第 1 行按行号 1 异或置换为 `9, 8, 11, 10, 13, 12, 15, 14`，直至第 7 行 `63, 62, 61, 60, 59, 58, 57, 56`。表中蓝、绿、黄、红四种底色代表不同的 Bank 组，可见无论按行还是按列访问，Bank 均均匀错开，从而实现无 Bank 冲突的并行读写。

---

### Slide 29 · 线性布局带来的核心价值（一）：完备框架、简洁性与坐标变换

![Slide 29：线性布局的良定义性、简洁性与完备性及偏移变换公式](/assets/slides/lecture-104/slide-29.jpg)

线性布局究竟为我们带来了什么？（What have the Linear Layouts ever done for us?）

- **良定义性**（Well-defined）：为 Gluon 的构建提供了高度统一的数学框架。
  - 这一框架根治了此前 Triton 中绝大多数由布局特判引发的历史 Bug，并直接促成了 Gluon 的诞生。
- **简洁性**（Simplicity）：归根结底只是经典的线性代数（It's just good ol' linear algebra）。
- **完备性**（Completeness）：将棘手的底层硬件映射问题直接转化为线性代数问题。
  - 例如：若数据在寄存器中按布局 $A$ 分布，而我们希望将其存入采用布局 $B$ 的共享内存中，应该为每个寄存器/Lane/Warp 中的元素生成怎样的共享内存偏移索引？只需对两个线性映射求逆并复合即可直接得到精确答案：

$$\text{offset} = B^{-1} A(r, l, w)$$

---

### Slide 30 · 线性布局带来的核心价值（二）：通用 Lowering 与最优布局转换

![Slide 30：通用指令 Lowering 与最优 Swizzle 及 Shuffle 推导](/assets/slides/lecture-104/slide-30.jpg)

- **通用 Lowering**（Generic lowerings）：由于编译器掌握了输入布局的完整代数结构，可以在 Lowering 阶段编写完全通用的优化逻辑。
  - 无论具体的寄存器布局与共享内存布局是什么形态，编译器都能统一判定是否可以选用 `stmatrix`、`stmatrix.trans` 或 `st.shared`，并确定最优向量化宽度。
- **最优布局转换**（Optimal layout conversions）：
  - **最优 Swizzling 推导**：针对任意一对线性布局，自动推导最优 Swizzling 方案，在任意访存指令（`ld.shared`、`ldmatrix` 等）下实现向量化最大化与 Bank 冲突最小化。
    - 能够为矩阵转置及其他非常规访存模式（funky patterns）自动生成最优 Swizzling。
  - **最优 Warp Shuffle 推导**：若一对布局转换能够通过寄存器间 Shuffle 完成，编译器自动推导出最优的 Shuffle 指令序列。
    - 实测能够自动生成与 FlashAttention-3（FA3）手工精调完全一致的 Shuffle 序列。

---

### Slide 31 · 延伸阅读：基于 $\mathbb{F}_2$ 的线性布局论文

![Slide 31：线性布局 arXiv 论文链接](/assets/slides/lecture-104/slide-31.jpg)

如需深入了解线性布局的完整数学理论与编译器算法，请参阅官方论文：

- **论文标题**：*Linear Layouts: Robust Code Generation of Efficient Tensor Computation Using $\mathbb{F}_2$*
- **论文地址**：[https://arxiv.org/pdf/2505.23819](https://arxiv.org/pdf/2505.23819)

---

## 三、实战案例：Blackwell SOL 级矩阵乘法优化（Slides 32–43）

### Slide 32 · 章节导引：Blackwell 极致优化矩阵乘法

![Slide 32：Optimized Blackwell Matmul 章节封面](/assets/slides/lecture-104/slide-32.jpg)

本节以 Blackwell（SM100）架构上的极致优化矩阵乘法（Optimized Blackwell Matmul）为实战案例，演示如何借助 Gluon 将 `tcgen05`、TMEM、2-CTA、TMA Multicast 与 Cluster Launch Control 组合成达到硬件理论极限（SOL）的内核。

---

### Slide 33 · 回顾 GPU 矩阵乘法：并行划分与三级内存流水线

![Slide 33：GPU 分块矩阵乘法三级存储流水线示意图](/assets/slides/lecture-104/slide-33.jpg)

- **计算目标**：$A \times B = C$
- **并行维度**（Parallelism）
  - 每个 CTA 负责从矩阵 $A$ 取行分块、从矩阵 $B$ 取列分块，协同计算输出矩阵 $C$ 的对应子块。
- **传统数据流水线**（Data pipeline）
  - 全局内存（Global memory）$\rightarrow$ 共享内存（Shared memory）$\rightarrow$ 寄存器（Registers）。
- **图示说明**：右侧展示了经典的分块映射——`A Tile (SMEM)` 与 `B Tile (SMEM)` 沿归约维 `K dim` 分步加载进共享内存，输出分块则划分为 4 个子区域，由 `Warp0 (Reg)` 至 `Warp3 (Reg)` 分别在各自寄存器文件中累加。

---

### Slide 34 · 基于 `tcgen05` 的矩阵乘法：引入张量内存（TMEM）的数据流

![Slide 34：tcgen05 与 TMEM 数据通路及布局定义代码](/assets/slides/lecture-104/slide-34.jpg)

- **张量内存**（Tensor memory，TMEM）：Blackwell 新增的专用片上存储空间，用于暂存 `tcgen05.mma` 指令的操作数与累加器（Used to stage the operands and accumulator for `tcgen05.mma`）。
- **完整数据通路**：

```text
Shared Memory  ←  st.shared / cp.async
      ↓
 tcgen05.mma
      ↓
Tensor Memory  →  C tile
      ↓
  Registers    ←  tcgen05.ld
      ↓
Shared Memory  ←  st.shared
      ↓
Global Memory  ←  cp.async
```

- **图示代码**：右侧展示了在 Gluon 中分别为 TMEM 与 SMEM 定义布局的方式：

```python
tmem_layout = TensorMemoryLayout(
    [BLOCK_SIZE_M, BLOCK_SIZE_N],
    col_stride=1,
    cga_layout=CGA_LAYOUT,
    two_ctas=TWO_CTAS,
)
```

```python
smem_layout = gl.NVMMASharedLayout.get_default_for(
    block_shape,
    dtype,
    cga_layout
)
```

---

### Slide 35 · 在 Gluon 中使用 `tcgen05`：完整端到端代码流程

![Slide 35：Gluon 中调用 tcgen05_mma 的完整代码步骤](/assets/slides/lecture-104/slide-35.jpg)

- **操作步骤**：
  1. 以合适的布局与分块大小分配张量内存（Allocate tensor memory with a proper layout and tile size）。
  2. 将输入数据从全局内存拷贝至共享内存（Copy data from global memory to shared memory）。
  3. 调用 `tcgen05_mma` 执行异步矩阵乘累加。
  4. 将结果写回全局内存（Store data to global memory）：依次经过 `tmem to reg` $\rightarrow$ `reg to smem` $\rightarrow$ `smem to gmem`。
- **图示代码**：右侧完整展示了上述步骤对应的 Gluon 代码实现：

```python
tma_bar = mbarrier.allocate_mbarrier(...)
mma_bar = mbarrier.allocate_mbarrier(...)

mbarrier.init(tma_bar, count=1)
mbarrier.init(mma_bar, count=1)

a_smem = gl.allocate_shared_memory(...)
b_smem = gl.allocate_shared_memory(...)
c_smem = gl.allocate_shared_memory(...)
tmem = allocate_tensor_memory(...)

bytes = a_smem.nbytes_per_cta +
        b_smem.nbytes_per_cta
mbarrier.expect(tma_bar, bytes)

tma.async_load(a_smem, ...)
tma.async_load(b_smem, ...)
mbarrier.wait(tma_bar, 0)

tcgen05_mma(a_smem, b_smem, tmem, mma_bar)
mbarrier.wait(mma_bar, 0)

c_smem.store(tmem.load())
tma.async_store(..., c_smem)
```

---

### Slide 36 · 矩阵乘法优化：2-CTA 协同计算模式

![Slide 36：Blackwell 2-CTA 协同共享 B 分块示意图](/assets/slides/lecture-104/slide-36.jpg)

- **工作原理**：处于 **2-CTA 模式**下的 `tcgen05.mma` 允许同一 Cluster 内的 `CTA0` 与 `CTA1` 共享彼此的 $B$ 分块，共同计算各自的输出分块。
- **核心收益**：以单条更大规模的 MMA 指令完成计算，同时显著降低共享内存占用——每个 CTA 只需存放一半的 $B$ 分块（`B0 Tile` 位于 `CTA0`，`B1 Tile` 位于 `CTA1`），无需在两个 CTA 中重复存储完整的 $B$ 分块。
- **图示说明**：右侧展示了 `CTA0` 与 `CTA1` 的跨 CTA 协同关系——`CTA0` 持有 `A0 Tile`、`B0 Tile` 并计算 `C Tile (CTA0)`，同时跨 CTA 访问（Access）`CTA1` 的 `B1 Tile`；`CTA1` 持有 `A1 Tile`、`B1 Tile` 并计算 `C Tile (CTA1)`，同时跨 CTA 访问（Access）`CTA0` 的 `B0 Tile`。

---

### Slide 37 · 在 Gluon 中启用 2-CTA 模式

![Slide 37：Gluon 启用 2-CTA 模式的接口与编译检查](/assets/slides/lecture-104/slide-37.jpg)

- **在相关原语中开启 `two_ctas` 标志**：
  - `mbarrier.allocate_mbarrier(..., two_ctas=True)`
  - `TensorMemoryLayout(..., two_ctas=True)`
- **为加载操作数分块指定正确的 `cga_layout`**：
  - `tcgen05_mma` 会根据输入张量的布局自动识别是否启用 2-CTA 模式。
  - 强静态校验保障：如果布局或标志配置不一致，程序将在编译期直接报错拒绝编译（If you get them wrong your program will not compile）。

---

### Slide 38 · 矩阵乘法优化：TMA 组播（TMA Multicast）

![Slide 38：TMA Multicast 跨 CTA 广播复制 B 分块示意图](/assets/slides/lecture-104/slide-38.jpg)

- **Ampere 架构的痛点**：
  - `CTA0` 与 `CTA1` 必须各自独立地从全局内存加载同一份 `B Tile`，造成重复访存。
- **Hopper / Blackwell 架构的优化**：
  - 仅需由单个 CTA（例如 `CTA0`）发起一次 **TMA 组播**（TMA multicast），硬件便会将该分块同时复制到多个目标 CTA 的共享内存中（如 `CTA0` 与 `CTA1`）。
  - **显著降低 L2 缓存带宽流量**（Reduces L2 traffic）。
- **图示说明**：右侧显示 `Global Memory` 中的 `B Tile` 经由一次 TMA 组播路径同时写入 `CTA0` 和 `CTA1` 各自的共享内存 `B Tile` 槽位，随后分别与 `A0 Tile`、`A1 Tile` 相乘得到 `C Tile (CTA0)` 与 `C Tile (CTA1)`。

---

### Slide 39 · 在 Gluon 中配置 TMA 组播与 CGA 布局

![Slide 39：Gluon 中配置 CGA 布局基向量与 multicast 标志](/assets/slides/lecture-104/slide-39.jpg)

- **指定 CGA 布局**（Specify CGA layout）
  - 本质上是一个描述张量如何在 Cluster 内多个 CTA 之间沿 M / N 维度切分的线性布局（以 4-CTA Cluster 为例）：
  - `lhs: [(1, 0), (2, 0)]`
    - 4 个 CTA 沿 M 维度均匀切分左操作数 $A$。
  - `rhs: [(0, 1), (0, 0)]`
    - `CTA0` 与 `CTA1` 沿 N 维度均匀切分右操作数 $B$（对应 2-CTA 模式，第一组基向量 `(0, 1)`）。
    - 数据在 `CTA2` 与 `CTA3` 上重复广播（对应 TMA 组播，第二组基向量为全零 `(0, 0)`）。
  - `res: [(1, 0), (2, 0)]`
    - 输出矩阵 $C$ 沿 M 维度均匀切分到各 CTA。
- **在相关操作中设置 `multicast=True` 标志**：
  - `tcgen05_mma_barrier_count(..., multicast=True)`
  - `tma.async_load(..., multicast=True)`
  - `tcgen05_mma(..., multicast=True)`

---

### Slide 40 · 矩阵乘法优化：Cluster Launch Control（CLC）动态工作调度

![Slide 40：静态持久化内核负载不均与 CLC 动态抢占调度示意图](/assets/slides/lecture-104/slide-40.jpg)

- **静态持久化内核的局限**（Static persistent kernels）
  - 启动的 CTA 数量等于 SM 数量（`#CTAs = #SMs`）。
  - 实际运行中各 SM 的工作负载可能不均衡（Sometimes workload can be imbalanced）。
  - 早早完成的空闲 SM 无法自动接管剩余任务（Idle SMs cannot be scheduled）。
- **CLC 动态调度机制**（Dynamic scheduling）
  - 允许已在运行的 CTA 直接向硬件调度器请求并接管尚未启动的新工作块（Schedule new workload on existing CTAs）。
- **图示说明**：右侧对比了三个 SM 的执行时间线——`SM0` 上的 `CTA0` 率先完成，而 `SM1`（`CTA9`）和 `SM2`（`CTA10`）耗时较长；借助 CLC 机制，`SM0` 上常驻的 `CTA0` 可以动态取消待调度队列中的 `CTA10`（虚线蓝色框所示）并将其工作直接拉取到 `SM0` 上执行，从而消除尾部负载不均。

---

### Slide 41 · 在 Gluon 中使用 Cluster Launch Control（`ClcTileScheduler`）

![Slide 41：Gluon 中实现 ClcTileScheduler 聚合类的代码](/assets/slides/lecture-104/slide-41.jpg)

- **实现流程**：
  - 初始化一个专门负责 CLC 工作负载调度的 Warp Group（Initialize a warp group for CLC workload scheduling）。
  - 等待其他工作分区（如 `load`、`mma`、`store`）抵达同步屏障（Wait for other warp groups arrive at the barrier）。
  - 向硬件发起请求，取消并接管下一个待调度工作分块（Cancel scheduling of the next work tile）。
  - 通知其余工作分区新的 Tile ID 已就绪（Notify other warp groups that the tile ID is ready）。
- **图示代码**：右侧展示了基于 `@gluon.aggregate` 封装的 `ClcTileScheduler`：

```python
@gluon.aggregate
class ClcTileScheduler:
    @gluon.jit
    def initialize(M, N, BLOCK_M, BLOCK_N):
        ...

    @gluon.jit
    def try_cancel(self) -> None:
        clc.try_cancel(self.clc_result_buf, self.barrier)
        mbarrier.expect(self.barrier, 16)

    @gluon.jit
    def advance(self):
        mbarrier.wait(self.barrier, self.phase)
        clc_res = clc.load_result(self.clc_result_buf)
        has_work = clc_res.is_canceled()
        next_tile_id = clc_res.program_id(0)
        return ClcTileScheduler(...)
```

---

### Slide 42 · SOL 级矩阵乘法完整 Warp Group 流水线架构图

![Slide 42：Blackwell SOL 矩阵乘法四分区 Warp Group 重叠流水线图](/assets/slides/lecture-104/slide-42.jpg)

- **图示解析**：本图展示了通过 `gl.warp_specialize` 编排的 4 类并行 **Warp Groups** 如何在时间轴上深度重叠（`I0`、`I1`、`I2`、`I3` 表示连续迭代的工作分块）：
  1. **TMA Load 分区**（最底层，黄色）：依次发起 `I0`、`I1`、`I2`、`I3` 的异步全局内存加载，每完成一个分块即通过 `mbarrier` 通知下游计算分区。
  2. **tcgen05 MMA 分区**（第二层，灰蓝色）：在 `mbarrier` 放行后依次对 `I0`、`I1`、`I2` 以及下一分块（图中第四格误标为 `I2`，逻辑上对应 `I3`）执行张量核心矩阵乘累加，并在完成后通过屏障唤醒写回分区。
  3. **Epilogue 分区**（第三层，粉色）：对 `I0`、`I1`、`I2`、`I3` 依次执行 TMEM $\rightarrow$ 寄存器 $\rightarrow$ 共享内存 $\rightarrow$ 全局内存的后处理与写回，与后续迭代的 MMA 和 TMA 加载完全重叠。
  4. **CLC 分区**（最顶层，亮蓝色）：在 `ACC_STAGES` 缓冲槽允许的深度内提前预取后续工作分块编号（`prefetch next worktiles`：`I1`、`I2`、`I3`），确保调度延迟被完全隐藏。

---

### Slide 43 · 更多 Gluon 官方教程与代码示例

![Slide 43：Gluon 官方教程与示例文档链接](/assets/slides/lecture-104/slide-43.jpg)

- **官方教程**（Tutorials）：[https://triton-lang.org/main/getting-started/tutorials/gluon/index.html](https://triton-lang.org/main/getting-started/tutorials/gluon/index.html)
- **官方示例**（Examples）：[https://triton-lang.org/main/getting-started/examples/gluon/index.html](https://triton-lang.org/main/getting-started/examples/gluon/index.html)

---

## 四、开发者工具链：性能剖析、检测器与可视化（Slides 44–60）

### Slide 44 · 章节导引：性能剖析器（Profilers）

![Slide 44：Profilers 章节封面](/assets/slides/lecture-104/slide-44.jpg)

本节介绍面向 Triton 与 Gluon 内核的低开销性能剖析工具 **Proton**，涵盖粗粒度吞吐对比与细粒度 Warp 分区时间线追踪。

---

### Slide 45 · Proton 剖析器概览与三大接口

![Slide 45：Proton 性能剖析器核心特性与三大 API](/assets/slides/lecture-104/slide-45.jpg)

- **设计定位**：专为 GPU 内核（特别是 Triton 内核）的灵活、低开销、迭代式性能剖析与优化而设计（Designed for flexible, low-overhead, and iterative profiling and optimization of GPU kernels, especially Triton）。
- **会话管理**：每次调用 `start` 都会返回一个唯一的 `session_id`。
- **三大核心 API**：
  - **Proton 常规剖析 API**（Proton profiler API）：`proton.start` / `proton.finalize`
  - **Proton 编译插桩 API**（Proton instrumentation API）：`proton.start(backend="instrumentation")`
  - **Proton PC 采样 API**（Proton PC sampling API）：`proton.start(backend="cupti", mode="pcsampling")`

---

### Slide 46 · Proton 粗粒度 Profiler API 与基准测试范式

![Slide 46：Proton Profiler API 区域启停控制与 L2 缓存清理代码](/assets/slides/lecture-104/slide-46.jpg)

- **按需选择采集的数据指标**（Choose data to collect）。
- **精确圈定需要剖析的内核执行区间**（Choose regions of kernels to profile）：
  - 利用 `activate` / `deactivate` 动态开关采集，从而将清理 L2 缓存的辅助内核排除在最终剖析报告之外（cache clear kernels are not included in the final profile）。
- **将剖析结果持久化至磁盘**（Save profile to the disk）：调用 `finalize`。
- **图示代码**：右侧展示了标准的基准剖析脚本范式：

```python
def run_profile(shape, a, b, c_torch, run_gluon):
    import triton.profiler as proton

    M, N, K = shape

    proton.start("matmul")
    proton.deactivate()

    def bench_fn(label, reps, fn):
        proton.deactivate()
        for _ in range(5):
            fn() # warmup
            clear_cache(l2_cache)
        try:
            for _ in range(reps):
                proton.deactivate()
                clear_cache(l2_cache)
                proton.activate()
                fn()
        finally:
            proton.deactivate()
```

---

### Slide 47 · 粗粒度性能剖析结果：B200 上 Gluon 与 cuBLAS 吞吐实测对比

![Slide 47：B200 上 Gluon 矩阵乘法与 PyTorch/cuBLAS 实测 TFLOPS 对比](/assets/slides/lecture-104/slide-47.jpg)

- **测试平台与结论**：
  - 在 NVIDIA **B200** GPU 上测得 TFLOPS 吞吐量。
  - **Gluon 性能与 cuBLAS 持平（部分尺寸小幅领先）**，且无需穷举式自动调优（without exhaustive autotuning）。
  - 对比双方均启用了 **2-CTA** 模式（both have 2cta enabled）。
- **Proton 终端实测输出**（左侧红色/紫色数值为 TFLOPS，右侧为耗时）：

```text
[M=4096, N=8192, K=4096]
├─ 1643.246 16.728 gluon
│  └─ nan 16.728 _matmul_kernel
└─ 1627.883 16.886 torch
   └─ nan 16.886 nvjet_sm100_hsh_128x256_64x6_2x1_2cta_v_bz_NNT
[M=4096, N=4096, K=4096]
├─ 1548.387 8.876 gluon
│  └─ nan 8.876 _matmul_kernel
└─ 1540.391 8.922 torch
   └─ nan 8.922 nvjet_sm100_hsh_128x256_64x6_2x2f_2cta_h_bz_NNT
[M=4096, N=8192, K=2048]
├─ 1655.533 8.302 gluon
│  └─ nan 8.302 _matmul_kernel
└─ 1665.878 8.250 torch
   └─ nan 8.250 nvjet_sm100_hsh_128x256_64x6_2x1_2cta_v_bz_NNT
```

| 矩阵尺寸 `[M, N, K]` | Gluon (`_matmul_kernel`) | PyTorch / cuBLAS (`nvjet_sm100...2cta`) |
| :--- | :--- | :--- |
| `[4096, 8192, 4096]` | **1643.246 TFLOPS**（16.728） | 1627.883 TFLOPS（16.886） |
| `[4096, 4096, 4096]` | **1548.387 TFLOPS**（8.876） | 1540.391 TFLOPS（8.922） |
| `[4096, 8192, 2048]` | 1655.533 TFLOPS（8.302） | **1665.878 TFLOPS**（8.250） |

---

### Slide 48 · Proton 细粒度插桩（Instrumentation）API：主机端与设备端作用域标注

![Slide 48：Proton 设备端插桩作用域 enter_scope 与 exit_scope 代码](/assets/slides/lecture-104/slide-48.jpg)

- **主机端配置**（Host side）
  - 选择 `instrumentation` 后端（Choose the `instrumentation` backend）。
  - 通过 `mode` 参数配置剖析选项（Configure profiling options using the `mode` argument）。
  - 在每个内核执行完成后调用 `finalize` 结束剖析（Finalize profiling after each kernel）。
- **设备端标注**（Device side）
  - 使用设备端 API 或上下文管理器标注内核内部的子区域（Annotate regions using APIs or a context manager）。
- **图示代码**：右侧展示了在 `load` 与 `mma` 分区内使用 `pl.enter_scope` 与 `pl.exit_scope` 插入细粒度计时作用域的写法：

```python
def matmul_load_partition(p):
    ...
    pl.enter_scope("load_partition")
    while scheduler.has_work:
        ...
    pl.exit_scope("load_partition")

def matmul_mma_partition(p):
    ...
    pl.enter_scope("mma_partition")
    while scheduler.has_work:
        ...
    pl.exit_scope("mma_partition")
```

---

### Slide 49 · 细粒度性能剖析视图：CTA 与 Warp 分区时间线追踪

![Slide 49：Proton 细粒度追踪视图显示各 SM/CTA 及 Warp 分区执行时间线](/assets/slides/lecture-104/slide-49.jpg)

- **图示解析**：本页展示了 Proton 插桩生成的细粒度时间线（Trace）可视化界面：
  - **上半部分（全局多 SM / CTA 视图）**：并行呈现多个核心上的 CTA 执行条（如 `_matmul_kernel Core0 CTA6`、`Core1 CTA7`、`Core10 CTA16`、`Core100 CTA106` 至 `Core109 CTA115` 等），直观暴露跨 SM 负载是否均衡。
  - **下半部分（红框选中 `_matmul_kernel Core1 CTA7 7503` 的展开视图）**：精确到每个 Warp 的子分区执行区间——
    - `warp 1`、`warp 2`、`warp 3`（青绿色）：运行 `epilogue_partition`，贯穿整个生命周期并最后收尾；
    - `warp 4`（浅蓝色）：运行 `load_partition`，略早于 Epilogue 结束；
    - `warp 5`（橙色）：运行 `mma_partition`，在完成最后一个分块计算后结束；
    - `warp 6`（紫色）：运行 `clc_partition`，与 MMA 分区几乎同步结束。
  - 借助该视图，开发者能够一眼识别流水线气泡以及哪个分区成为关键路径瓶颈。

---

### Slide 50 · 章节导引：编译插桩检测器（Sanitizers）

![Slide 50：Sanitizers 章节封面](/assets/slides/lecture-104/slide-50.jpg)

由于 Gluon 赋予开发者显式管理异步原语、共享内存与多 CTA 同步的权力，手写底层代码极易出现隐蔽的竞态、对齐错误或数值偏差。本节介绍 Gluon / Triton 内置的四款编译插桩检测器（Sanitizers）。

---

### Slide 51 · 并发检测器（`consan`）与非法指令检测器（`iisan`）

![Slide 51：并发检测器 consan 与非法指令检测器 iisan 介绍](/assets/slides/lecture-104/slide-51.jpg)

- **并发检测器**（Concurrency Sanitizer，`consan`）
  - 检测单个 Gluon 程序内部的数据竞争（Detects races within a gluon program），例如：
    - 在尚未等待 `mbarrier` 完成前就读取 TMA 加载的数据（Using TMA load before waiting on the mbarrier）；
    - 在 MMA 仍在读取输入缓冲区时将其覆盖写坏（Overwriting MMA inputs while MMA is using them）。
- **非法指令检测器**（Invalid Instruction Sanitizer，`iisan`）
  - 为 TMA 加载/存储操作自动注入地址对齐合法性检查（Adds alignment checks on TMA load/store operations）。
- **启用方式**：

```python
triton.knobs.compilation.instrumentation_mode = "consan,iisan"
```

---

### Slide 52 · 浮点检测器（`fpsan`）与全局内存检测器（`gsan`）

![Slide 52：浮点检测器 fpsan 与全局内存检测器 gsan 介绍](/assets/slides/lecture-104/slide-52.jpg)

- **浮点检测器**（Floating Point Sanitizer，`fpsan`）
  - 将浮点算术运算替换为特殊的整数运算（Replaces floating point arithmetic with special integer operations）。
  - 保持结合律等严格数学恒等式：在 `fpsan` 模式下严格满足 `(a + b) + c == a + (b + c)`。
  - 工程价值：允许对改变浮点舍入顺序的底层优化进行逐位精确正确性验证，而无需依赖 `assert_close` 这类带容差的模糊比对。
- **全局内存检测器**（Global Memory Sanitizer，`gsan`）
  - 在运行时检测跨 CTA / 跨 Gluon 程序的全局内存数据竞争（Runtime check for race conditions between CTAs/gluon programs）。
  - 支持 NVLink 通信与跨内核同步检查（Supports nvlink comms and cross-kernel synchronization）。
  - **注意事项**：被检测的张量必须通过 `gsan.create_mem_pool()` 分配。
- **启用方式**：

```python
triton.knobs.compilation.instrumentation_mode = "fpsan,gsan"
```

---

### Slide 53 · 章节导引：线性布局可视化工具（Linear Layout Visualizer）

![Slide 53：Linear Layout Visualizer 章节封面](/assets/slides/lecture-104/slide-53.jpg)

本节介绍交互式线性布局可视化工具 **Linear Layout Visualizer**，帮助开发者直观理解、调试并验证复杂的寄存器与共享内存线性布局。

---

### Slide 54 · 线性布局交互式可视化界面演示

![Slide 54：Linear Layout Visualizer 网页交互界面截图](/assets/slides/lecture-104/slide-54.jpg)

- **作者致谢**：由 Thaihoa Nguyen（`@sardine`）开发。
- **界面截图解析**：
  - **顶部标签栏**：内置多套预设布局页签，包括 `Blocked Layout`、`MMA A Layout (m16n8k16)`、`MMA B Layout (m16n8k16)`、`MMA C Layout (m16n8k16)`、`Shared Memory 128B Swizzle` 以及自定义页签 `Layout 1` 与 `Add New Tab`。
  - **中央画布**：以彩色二维网格渲染当前选中的 $16 \times 16$ `Blocked_Layout`（标注 `X: 16`、`Y: 16`），每个单元格直接显示归属的线程 `T`、Warp `W` 与寄存器 `R` 编号，并通过底部工具栏支持 2D/3D 视图切换、缩放与格线控制。
  - **右侧控制面板（Widgets）**：提供 `LAYOUT SPECS`（基向量定义编辑、`Render Layout`、`Show Matrix`、`Copy Init Code`）、`LAYOUT OPERATION`（布局运算表达式）、`INPUT TENSOR NAME`、`VISIBLE TENSORS`、`COLOR MAPPING`、`CELL TEXT`、`PERMUTE/SLICE`、`HOVER INFO` 与 `HEATMAP` 等交互模块。

---

### Slide 55 · 可视化工具的核心用途

![Slide 55：Linear Layout Visualizer 的三大核心应用场景](/assets/slides/lecture-104/slide-55.jpg)

- **学习既有硬件布局**：例如理解各类 MMA 指令的片段映射（Learn existing layouts, e.g., MMA）。
- **调试自定义布局**（Debug custom layouts）：
  - 适配新硬件架构（New hardware）；
  - 验证 Triton 的 `reshape` / `split` / `join` 等张量变形算子（Reshape / split / join triton operators）。
- **调试线性布局代数算子**（Debug linear layout operators）：
  - 直观检验布局的复合（Compose）与求逆（Invert）结果。

---

### Slide 56 · 访问方式：在线站点、源码仓库与使用手册

![Slide 56：Linear Layout Visualizer 在线网址、GitHub 仓库与手册链接](/assets/slides/lecture-104/slide-56.jpg)

- **在线站点**（Website）：[https://deep-learning-profiling-tools.github.io/linear-layout-viz/](https://deep-learning-profiling-tools.github.io/linear-layout-viz/)
- **开源代码**（Code）：[https://github.com/Deep-Learning-Profiling-Tools/linear-layout-viz](https://github.com/Deep-Learning-Profiling-Tools/linear-layout-viz)
- **使用手册**（Manual）：[https://github.com/Deep-Learning-Profiling-Tools/linear-layout-viz/blob/main/MANUAL.md](https://github.com/Deep-Learning-Profiling-Tools/linear-layout-viz/blob/main/MANUAL.md)

---

### Slide 57 · 核心功能模块说明

![Slide 57：Linear Layout Visualizer 的四大核心功能](/assets/slides/lecture-104/slide-57.jpg)

- **选择预设**（Selection）：一键加载常用预设布局（Load preset layouts）。
- **多标签页**（Tabs）：在多个不同布局之间便捷切换对照（Switch between different layouts）。
- **布局算子**（Operators）：在线应用各类线性布局算子并实时查看变换结果（Apply linear layout operators and view results）。
- **切片检视**（Slicing）：逐一查看每个寄存器、线程或 Warp 在张量中的精确分布位置（Check locations of each register/thread/warp）。

---

### Slide 58 · 课程核心总结（Takeaway）

![Slide 58：Gluon 核心要点总结](/assets/slides/lecture-104/slide-58.jpg)

- **Gluon 充分暴露底层硬件能力**（Gluon exposes hardware features）
  - 为架构专属硬件特性提供一等原语（First-class primitives for hardware-specific capabilities）。
  - 提供显式布局控制以支持精细化底层优化（Explicit layout control for fine-grained optimization）。
- **Gluon 通过精心设计降低底层编程心智负担**（Gluon eases programming with its design）
  - 延续熟悉的类 Triton 编程模型与抽象机制（Triton-like programming model and abstractions）。
  - 编译器自动接管静态共享内存分配与常规同步屏障插入（Automatic memory allocation and synchronization barriers）。
- **细粒度性能剖析高度精准**（Fine-grained profiling for Gluon is accurate due to minimal compiler transformations）：由于编译器仅做极少的隐式变换，Proton 插桩测得的分区与阶段耗时高度忠实于源码结构。

---

### Slide 59 · 致谢（Thank you）

![Slide 59：致谢页](/assets/slides/lecture-104/slide-59.jpg)

- **致谢**：Thank you
- **主讲人**：Peter Bell、Mario Lezcano、Keren Zhou（OpenAI）

---

### Slide 60 · 附录：Proton 常见报错与调优方案

![Slide 60：附录页——Proton 常见开销与共享内存溢出问题及解法](/assets/slides/lecture-104/slide-60.jpg)

- **常见问题一**：出现非预期的过高剖析开销（Unexpected high overhead）。
- **常见问题二**：共享内存占用过高导致资源耗尽报错（High shared memory usage）：

```text
triton.runtime.errors.OutOfResources: out of
resource: shared memory, Required: 295144,
Hardware limit: 232448
```

- **解决方案**（Solution）：
  - 在 `mode.Default` 中相应调整 `buffer_type`、`buffer_size` 以及 `sampling_strategy` 参数（例如将剖析缓冲区切换至全局内存或适当缩减单 CTA 缓冲区大小与采样频率）。
