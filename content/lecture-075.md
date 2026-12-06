本讲为 GPU MODE × ScaleML 2025 联合专场（Lecture 75），包含两份深度互补的硬件与内核系统报告：上半场由 **William Brandon** 主讲 *GPU Programming Fundamentals: A Hardware-First Perspective*（共 45 页），自底向上建立从物理硅片（SM、Warp 调度器）到 CUDA 并发执行的硬件心智模型；下半场由 **Simran Arora** 主讲 *Towards Simple Abstractions for Hardware-Efficient AI Kernel Programming*（共 58 页），围绕 H100 张量核心、ThunderKittens Tile 级抽象、异步数据流模板、MegaKernels 以及面向现代硬件协同设计的线性注意力架构 BASED 展开。

---

## 第一部分：讲者背景与 CUDA 编程模型（GPU Programming，Slides 01–07）

### Slide 01 · 标题页：硬件优先视角的 GPU 编程基础

![Slide 01：GPU 编程基础——硬件优先视角](/assets/slides/lecture-075_gpu_programming_/slide-01.jpg)

- **标题**：GPU 编程基础：硬件优先视角（*GPU Programming Fundamentals: A Hardware-First Perspective*）
- **讲者**：William Brandon
- **时间**：2025 年 8 月

---

### Slide 02 · 本场报告的目标受众

![Slide 02：本场报告面向哪些听众](/assets/slides/lecture-075_gpu_programming_/slide-02.jpg)

**这场报告适合谁？（Who is this talk for?）**

- 任何在某个时刻可能会编写 GPU 内核（Kernel）的开发者！
  - （不限编程语言）
  - 画面中展示了 **NVIDIA CUDA** 与 **Triton** 的标志，并附注“等……（etc…）”，说明底层硬件原理通用于各类内核编程语言与前端。
- 尝试**自底向上**（from the bottom up）建立坚实的基础认知。
- 如果你已经具备较丰富的开发经验，也希望这份报告能帮助你换一个视角审视 GPU 编程。

---

### Slide 03 · 讲者简介：从编译器到前沿大模型加速

![Slide 03：讲者经历——NVIDIA、MIT 与 Anthropic](/assets/slides/lecture-075_gpu_programming_/slide-03.jpg)

**我是谁？（Who am I?）**

图示以三个机构标志串联起讲者的职业与研究轨迹：

1. **NVIDIA**：从事深度学习编译器（Deep learning compilers）相关工作；
2. **MIT**：开展大语言模型效率研究（LLM efficiency research），并联合创建了课程 **6.S894**（“加速计算”，*Accelerated Computing*）；
3. **Anthropic**：致力于让 Claude 运行得更快（Making Claude faster）。

---

### Slide 04 · 讲者简介：聚焦 MIT 6.S894 课程

![Slide 04：MIT 6.S894 加速计算课程](/assets/slides/lecture-075_gpu_programming_/slide-04.jpg)

**我是谁？（Who am I?）**

画面进一步聚焦于讲者在 **MIT** 的经历：

- 大语言模型效率研究 + 创建 **6.S894**（“加速计算”，*Accelerated Computing*）课程。

---

### Slide 05 · MIT 6.S894 联合主创与在线课程资料

![Slide 05：课程联合主创与推荐阅读实验链接](/assets/slides/lecture-075_gpu_programming_/slide-05.jpg)

**我是谁？（Who am I?）**

- **课程联合主创（Class co-created with…）**（附两位合作者肖像）：
  - **Jonathan Ragan-Kelley**
  - **Nikita Lazarev**
- **课程内容**：MIT **6.S894**（“加速计算”，*Accelerated Computing*）
- **课程资料已在线公开！（Materials are online!）**（右侧附有课程主页二维码）
- **推荐阅读（Recommended reading）**：
  - Lab 1：`http://bit.ly/4lMkoBz`
  - Lab 2：`http://bit.ly/4mPB2Bu`

---

### Slide 06 · 什么是 CUDA 程序？核函数定义与启动语法

![Slide 06：CUDA 核函数定义与三重尖括号启动语法](/assets/slides/lecture-075_gpu_programming_/slide-06.jpg)

**什么是 CUDA 程序？（What is a CUDA program?）**

标准的 CUDA 核函数通过 `__global__` 修饰符声明，并在调用时通过三重尖括号 `<<<...>>>` 指定执行配置：

```cpp
__global__ void my_kernel(...) {
    ...
}

// 128：线程块数量（Number of "blocks"）
// 1024：每个线程块中的线程数量（Number of "threads per block"）
my_kernel<<<128, 1024>>>(...);
```

- 第一个参数 `128` 指定 **“线程块（blocks）”的数量**；
- 第二个参数 `1024` 指定 **“每块线程（threads per block）”的数量**。

---

### Slide 07 · CUDA 视角下的逻辑程序结构

![Slide 07：CUDA 抽象模型中的 128 个线程块与每块 1024 线程](/assets/slides/lecture-075_gpu_programming_/slide-07.jpg)

**什么是 CUDA 程序？（What is a CUDA program?）**

**按照 CUDA 的抽象视图，你的程序长这样（Your program, according to CUDA）：**

- 图示将 `my_kernel<<<128, 1024>>>(...);` 绘制为一排共 **128 个线程块（128 blocks）**；
- 每个线程块内部由密密麻麻的小方块阵列组成，代表 **1024 个线程（1024 threads）**。

---

## 第二部分：两个反直觉的启动配置谜题（GPU Programming，Slides 08–17）

### Slide 08 · 过渡页：一个谜题

![Slide 08：谜题一引入](/assets/slides/lecture-075_gpu_programming_/slide-08.jpg)

**一个谜题（A Puzzle）**

---

### Slide 09 · 谜题一：基准配置

![Slide 09：谜题一基准配置 128 blocks × 1024 threads](/assets/slides/lecture-075_gpu_programming_/slide-09.jpg)

**一个谜题（A Puzzle）**

先看左侧基准启动配置：

```cpp
my_kernel<<<128, 1024>>>(...);
```

- 包含 **128 个线程块（128 blocks）**，每个线程块内有 **1024 个线程（1024 threads）**。

---

### Slide 10 · 谜题一：1024 线程/块 vs 256 线程/块

![Slide 10：对比 128×1024 与 128×256 两种配置](/assets/slides/lecture-075_gpu_programming_/slide-10.jpg)

**一个谜题（A Puzzle）——这两者相比如何？（How do these compare?）**

画面以红棕色双向箭头对比左右两种启动配置：

- **左侧**：`my_kernel<<<128, 1024>>>(...);` — 128 个线程块，每块 **1024 个线程**；
- **右侧**：`my_kernel<<<128, 256>>>(...);` — 128 个线程块，每块仅 **256 个线程**（标红突出，线程总数降为左侧的四分之一）。

---

### Slide 11 · 谜题一：思考停顿

![Slide 11：谜题一思考对比停顿页](/assets/slides/lecture-075_gpu_programming_/slide-11.jpg)

**一个谜题（A Puzzle）——这两者相比如何？（How do these compare?）**

本页保留左右对比图（`my_kernel<<<128, 1024>>>(...);` 对比 `my_kernel<<<128, 256>>>(...);`），在揭晓结果前引导观众从直觉出发预测性能差异：线程数缩减为 $1/4$，程序是否会慢 4 倍？

---

### Slide 12 · 谜题一揭晓：通常速度几乎相同

![Slide 12：谜题一答案——通常速度几乎相同](/assets/slides/lecture-075_gpu_programming_/slide-12.jpg)

**一个谜题（A Puzzle）——通常，速度几乎相同！（为什么？🤔）（Often, ~same speed! (why? 🤔)）**

顶部箭头变为绿色并揭晓实测现象：

- 对比 `my_kernel<<<128, 1024>>>(...);` 与 `my_kernel<<<128, 256>>>(...);`：
- 尽管每块线程数从 1024 锐减至 256（总线程数变为四分之一），但在很多情况下二者的实际运行速度**几乎完全相同**。究竟为什么？

---

### Slide 13 · 过渡页：另一个谜题

![Slide 13：谜题二引入](/assets/slides/lecture-075_gpu_programming_/slide-13.jpg)

**另一个谜题（Another Puzzle）**

---

### Slide 14 · 谜题二：基准配置

![Slide 14：谜题二基准配置 128 blocks × 1024 threads](/assets/slides/lecture-075_gpu_programming_/slide-14.jpg)

**另一个谜题（Another Puzzle）**

再次以相同的配置作为基准：

```cpp
my_kernel<<<128, 1024>>>(...);
```

- 共 **128 个线程块（128 blocks）**，每块 **1024 个线程（1024 threads）**。

---

### Slide 15 · 谜题二：128 Blocks vs 133 Blocks（仅增加约 4%）

![Slide 15：对比 128 blocks 与 133 blocks](/assets/slides/lecture-075_gpu_programming_/slide-15.jpg)

**另一个谜题（Another Puzzle）——这两者相比如何？（How do these compare?）**

画面对比以下两种配置：

- **左侧**：`my_kernel<<<128, 1024>>>(...);` — **128 个线程块**，每块 1024 个线程；
- **右侧**：`my_kernel<<<133, 1024>>>(...);` — **133 个线程块**（标红突出），每块同样为 1024 个线程；
- 中间红色向右箭头标注：**约 4% 的增幅（~4% increase）**（从 128 增加 5 个线程块至 133，工作量增幅约为 $5/128 \approx 3.9\%$）。

---

### Slide 16 · 谜题二揭晓：有时反而慢约 2 倍

![Slide 16：谜题二答案——有时会慢约 2 倍](/assets/slides/lecture-075_gpu_programming_/slide-16.jpg)

**另一个谜题（Another Puzzle）——有时，速度会慢约 2 倍！（为什么？🤔）（Sometimes, ~2x slower! (why? 🤔)）**

顶部绿色双向箭头给出反直觉的结果：

- 将 `my_kernel<<<128, 1024>>>(...);` 仅增加 5 个线程块变为 `my_kernel<<<133, 1024>>>(...);`（工作量仅增约 4%），
- 实际运行时间**有时却会骤增至约 2 倍**。这又是为什么？

---

### Slide 17 · 反思：CUDA 逻辑模型有用但不完整

![Slide 17：CUDA 逻辑抽象有用但不完整](/assets/slides/lecture-075_gpu_programming_/slide-17.jpg)

**什么是 CUDA 程序？（What is a CUDA program?）**

画面回到 CUDA 的 128 个线程块（每块 1024 线程）逻辑示意图，但右上角盖上了一枚醒目的深红色爆炸标签：

- **有用，但不完整（Useful, but incomplete）**。

仅靠 CUDA 提供的纯软件逻辑抽象（Grid / Block / Thread），根本无法解释上述两个性能谜题。

---

## 第三部分：GPU 物理微架构——SM 与 Warp 调度器（GPU Programming，Slides 18–32）

### Slide 18 · 追问起点：什么是 CUDA 程序？

![Slide 18：追问什么是 CUDA 程序](/assets/slides/lecture-075_gpu_programming_/slide-18.jpg)

**什么是 CUDA 程序？（What is a CUDA program?）**

过渡页，准备将视角从软件定义切换至硬件本质。

---

### Slide 19 · 视角转换：划掉 CUDA 程序，直问什么是 GPU

![Slide 19：划掉什么是 CUDA 程序，改问什么是 GPU](/assets/slides/lecture-075_gpu_programming_/slide-19.jpg)

- ~~什么是 CUDA 程序？（What is a CUDA program?）~~
- **什么是 GPU？（What is a GPU?）**

要真正理解 GPU 编程与性能表现，必须先回答“GPU 硬件本身究竟是什么”。

---

### Slide 20 · GPU 硬件实物：H100 SXM5 模组

![Slide 20：NVIDIA H100 SXM5 GPU 实物板卡](/assets/slides/lecture-075_gpu_programming_/slide-20.jpg)

- ~~什么是 CUDA 程序？~~
- **什么是 GPU？（What is a GPU?）**

画面展示了一张 NVIDIA H100 SXM5 加速卡的实物俯视图：板卡中央是封装后的 GPU 主芯片与紧邻其上下两侧的 HBM 显存堆栈，外围密布供电电感、电容与稳压模块。

---

### Slide 21 · 放大至 GPU 硅片晶圆图（Die Shot）

![Slide 21：放大观察 GPU 硅片晶圆显微图](/assets/slides/lecture-075_gpu_programming_/slide-21.jpg)

- ~~什么是 CUDA 程序？~~
- **什么是 GPU？（What is a GPU?）**

画面放大到封装正中央的硅片（Die）显微渲染图：可以看到整个芯片面积的主体，是由高度规整、重复排列的大量亮色小矩形阵列构成的。

---

### Slide 22 · 局部放大：锁定硅片上的单个小方块

![Slide 22：用放大镜聚焦芯片上的单个小方块](/assets/slides/lecture-075_gpu_programming_/slide-22.jpg)

- ~~什么是 CUDA 程序？~~
- **什么是 GPU？（What is a GPU?）**

画面用青色放大圆圈从整块硅片阵列中圈出并放大了其中**单独一个小方块**。

---

### Slide 23 · 直观定义：GPU 就是一大堆小方块

![Slide 23：GPU 是一大堆小方块](/assets/slides/lecture-075_gpu_programming_/slide-23.jpg)

- ~~什么是 CUDA 程序？~~
- **什么是 GPU？GPU 就是一大堆小方块。（A GPU is a bunch of tiny squares.）**

配图保持硅片及其单个小方块的放大特写，用最朴素的物理图景破除神秘感。

---

### Slide 24 · 术语正名：流式多处理器（SM）

![Slide 24：将小方块正名为流式多处理器 SM](/assets/slides/lecture-075_gpu_programming_/slide-24.jpg)

- ~~什么是 CUDA 程序？~~
- **什么是 GPU？GPU 就是一大堆~~小方块~~“流式多处理器”（streaming multiprocessors）。**

画面用删除线划掉“tiny squares.”，在下方标注正式的硬件架构名称：**流式多处理器（Streaming Multiprocessors，简称 SM）**。

---

### Slide 25 · SM 的数量级：约 100 个

![Slide 25：GPU 中 SM 的数量级约为 100](/assets/slides/lecture-075_gpu_programming_/slide-25.jpg)

- **GPU 由一大堆流式多处理器组成（A GPU is a bunch of streaming multiprocessors.）**
- **有多少个？数量级：约 100 个（How many? Order of magnitude: ~100）**

配图保留硅片与单个 SM 的放大视图，帮助建立对现代 GPU 物理并行宽度的数量级直觉（例如 H100 为 132 个 SM）。

---

### Slide 26 · 深入 SM 内部：1 个 SM = 4 个子单元

![Slide 26：1 个 SM 内部由 4 个相同的子模块构成](/assets/slides/lecture-075_gpu_programming_/slide-26.jpg)

- **GPU 由一大堆流式多处理器组成。**
- **有多少个？数量级：约 100 个。**
- **流式多处理器内部有什么？（What is inside a streaming multiprocessor?）**
- 箭头将左侧的单个 SM 硅片特写指向右侧的 NVIDIA Hopper（H100）SM 架构框图，并标注：**1 SM = 4 个“小部件”（4 thingies）**。
- 右侧框图清晰展示了单个 SM 内部呈 2×2 对称排布的 4 个完全相同的处理分区，顶部共享 L1 指令缓存（L1 Instruction Cache），底部共享张量内存加速器（Tensor Memory Accelerator, TMA）、256 KB L1 数据缓存/共享内存（L1 Data Cache / Shared Memory）以及纹理单元（Tex）。

---

### Slide 27 · SM 内部四大分区的正式名称

![Slide 27：SM 内 4 个子模块的正式术语——象限、分区或 Warp 调度器](/assets/slides/lecture-075_gpu_programming_/slide-27.jpg)

- **GPU 由一大堆流式多处理器组成。**
- **有多少个？数量级：约 100 个。**
- **流式多处理器内部有什么？**
- **1 SM = 4 个“小部件”**——在体系结构文献和工程实践中，它们通常被称为 **“象限”（quadrants）**、**“分区”（partitions）** 或 **“线程束调度器”（warp schedulers）**。

---

### Slide 28 · 放大单个 Warp 调度器的微架构细节

![Slide 28：放大观察 SM 内部 4 个 Warp 调度器之一](/assets/slides/lecture-075_gpu_programming_/slide-28.jpg)

**流式多处理器内部有什么？（What's inside a streaming multiprocessor?）**

**四个 Warp 调度器（Four warp schedulers）**

青色放大圈将 H100 SM 框图中的一个象限完整放大，自上而下包含以下硬件模块：

- **L0 指令缓存（L0 Instruction Cache）**
- **Warp 调度器（Warp Scheduler，32 thread/clk）**
- **指令分派单元（Dispatch Unit，32 thread/clk）**
- **寄存器文件（Register File，16,384 × 32-bit，即 64 KB）**
- **算术执行单元阵列**：16 个 INT32 单元、32 个 FP32 单元（两列各 16 个）、16 个 FP64 单元，以及 1 个第四代张量核心（Tensor Core 4th Generation）
- **访存与特殊函数单元**：8 个加载/存储单元（LD/ST）和 1 个特殊函数单元（SFU）

---

### Slide 29 · 核心类比：Warp 调度器就像一个 CPU 核心

![Slide 29：Warp 调度器类似于 CPU 核心](/assets/slides/lecture-075_gpu_programming_/slide-29.jpg)

- **流式多处理器内部有什么？**
- **四个 Warp 调度器**
- **什么是 Warp 调度器？它就像一个 CPU 核心。（What is a warp scheduler? It's like a CPU core.）**

---

### Slide 30 · 精确限定：专攻 SIMD 指令的 CPU 核心

![Slide 30：Warp 调度器就像一个专门运行 SIMD 指令的 CPU 核心](/assets/slides/lecture-075_gpu_programming_/slide-30.jpg)

- **流式多处理器内部有什么？**
- **四个 Warp 调度器**
- **什么是 Warp 调度器？它就像一个 CPU 核心\*。**
- **注脚**：`(*一个专门用于执行 SIMD 指令的 CPU 核心 / *a CPU core specialized for running SIMD instructions)`

---

### Slide 31 · 为何说 Warp 调度器像 CPU 核心？三大共同属性

![Slide 31：Warp 调度器与 CPU 核心在三个维度上的同构性](/assets/slides/lecture-075_gpu_programming_/slide-31.jpg)

**什么是 Warp 调度器？它就像一个 CPU 核心\*。**

**在什么意义上像？（In what sense?）**

- **按顺序发射指令流**（Issues a stream of instructions in sequence）；
- **保存正在运行程序的执行状态**（Stores execution state for the running program），包括程序计数器（program counter, PC）与寄存器（registers）；
- **配备功能单元**（Has functional units），可执行数学运算、与主存交互等操作。

**注脚**：`(*一个专门用于执行 SIMD 指令的 CPU 核心)`

---

### Slide 32 · 架构对照图：CPU 核心 vs GPU Warp 调度器

![Slide 32：AMD Ryzen 7 7700 CPU 与 NVIDIA RTX A4000 GPU 的结构对比](/assets/slides/lecture-075_gpu_programming_/slide-32.jpg)

**什么是 Warp 调度器？它就像一个 CPU 核心。（What is a warp scheduler? It's like a CPU core.）**

左右并列对比了一颗桌面 CPU 与一颗专业级 GPU 的层级微架构：

- **左侧：CPU（AMD Ryzen 7 7700）**
  - 芯片内部包含 8 个 **Core**；
  - 放大单个 **Core**：包含 **L1 Cache（一级缓存）**、**Register File（寄存器文件）**、**Control（控制逻辑）** 和 **Functional Units（功能单元）**。
- **右侧：GPU（NVIDIA RTX A4000）**
  - 芯片内部排列着 48 个 **SM**（6 行 × 8 列），每个 SM 内有 4 个小格；
  - 放大单个 **SM（Streaming Multiprocessor）**：包含由 4 个调度器共享的 **L1 Cache**，以及 **4 个 Warp Scheduler**；
  - 进一步放大单个 **Warp Scheduler**：同样包含 **Register File（寄存器文件）**、**Control（控制逻辑）** 和 **Functional Units（功能单元）**——与 CPU Core 的内部构件高度同构。

---

## 第四部分：线程映射到硬件与解开谜题（GPU Programming，Slides 33–45）

### Slide 33 · 数量级核对：十万线程如何装进数百调度器？

![Slide 33：131,072 个逻辑线程与 H100 的 528 个 Warp 调度器之间的数量级差距](/assets/slides/lecture-075_gpu_programming_/slide-33.jpg)

**什么是 Warp 调度器？它就像一个 CPU 核心。**

**合理性检验：账面数字能对上吗？（Sanity check: does the math work out?）**

1. **你经常会启动包含数十万个线程的核函数**：
   - 示例：`kernel<<<128, 1024>>>(...);`
   - 总线程数：$128 \times 1024 = 131,072$
2. **但一块 GPU 只有几百个 Warp 调度器**：
   - 示例：**NVIDIA H100 GPU**：$132\text{ SMs} \times 4 = 528$ 个 Warp 调度器

**这到底是怎么回事？（What gives?）**

---

### Slide 34 · 弥合数量级差距的三大机制

![Slide 34：弥合逻辑线程与物理调度器差距的三个答案](/assets/slides/lecture-075_gpu_programming_/slide-34.jpg)

**合理性检验：账面数字能对上吗？——三个答案（Three answers）：**

1. **Warp 调度器执行的是 SIMD 指令**（一次同时驱动 **32 个线程**，Warp scheduler instructions are SIMD, 32 threads at a time）；
2. **Warp 调度器可以在不同线程之间进行时间复用**（Warp scheduler can time multiplex between different threads）；
3. **线程块过多时，硬件会串行依次执行它们**（Too many blocks → run them serially）。

---

### Slide 35 · 机制一：Warp 调度器指令是隐式 SIMD

![Slide 35：CPU 显式 SIMD 与 GPU 隐式 SIMD 的代码及执行对比](/assets/slides/lecture-075_gpu_programming_/slide-35.jpg)

**Warp 调度器的指令是（隐式）SIMD（Warp scheduler instructions are (implicitly) SIMD）**

| 维度 | CPU —— 显式 SIMD（explicit SIMD） | GPU —— 隐式 SIMD（implicit SIMD） |
| :--- | :--- | :--- |
| **代码写法** | 显式声明向量类型并调用向量内建函数 | 像写单线程标量代码一样编写算术运算 |
| **执行效果** | 发射单条指令 → 并行执行 **16 次**标量加法 | 发射单条指令 → 并行执行 **32 次**标量加法（服务于 32 个连续线程） |

**左侧代码（CPU – explicit SIMD）**：

```cpp
fp32x16 x = {...};
fp32x16 y = {...};
fp32x16 z =
    vector_add_fp32x16(x, y);
```

- 发射单条指令 → 并行完成 16 次标量加法（Single instruction issued → 16 scalar additions in parallel）。

**右侧代码（GPU – implicit SIMD）**：

```cpp
float x = ...;
float y = ...;
float z = x + y;
```

- 发射单条指令 → 并行完成 32 次标量加法（服务于 32 个连续线程，Single instruction issued → 32 scalar additions in parallel (serving 32 consecutive threads)）。

---

### Slide 36 · 机制二：Warp 调度器在多组线程间时间复用

![Slide 36：通过在不同线程束间交替发射指令来隐藏指令延迟](/assets/slides/lecture-075_gpu_programming_/slide-36.jpg)

**Warp 调度器可以在不同线程之间进行时间复用（Warp scheduler can time multiplex between different threads）**

- **时间轴图示解析（横轴：Time (cycles)）**：
  - 调度器在第 1 个发射槽向第一组线程（蓝色框：threads 0-31）发射指令；该指令需要经历一段较长的**指令延迟**（Instruction latency，蓝色水平长箭头）才能写回结果；
  - 在等待第一组线程指令完成期间，调度器无需空等，立即在下一个周期向第二组线程（橙色框：原图写作 threads 32-64，即相邻的下一个 32 线程 Warp，threads 32-63）发射指令（橙色水平延迟箭头）；
  - 当第一组线程的前一条指令延迟结束后，调度器再次切换回第一组线程（原图写作 threads 0-32）发射下一条指令，随后再切回第二组线程，如此往复（`…`）。
- **底部红色标注**：**（CPU 核心同样可以做到这一点！ / (CPU cores can do this too!)）**——例如 CPU 的同步多线程（SMT / 超线程）正是类似的时间复用机制。

---

### Slide 37 · 补充机制：单组线程的指令级并行（ILP）重叠

![Slide 37：无数据依赖时单个线程束内部也可流水重叠指令](/assets/slides/lecture-075_gpu_programming_/slide-37.jpg)

**即使没有多线程，也可以重叠执行指令（只要访问/依赖模式合适）（Can also overlap instructions *without* multiple threads (if the pattern is right)）**

- **时间轴图示解析（横轴：Time (cycles)）**：
  - 四个连续的指令发射框全为蓝色，均来自**同一组线程**（原图标注 threads 0-31 / threads 0-32，即同一个 Warp）；
  - 只要连续发射的指令之间不存在数据依赖，调度器无需切换到其他线程，也能让同一线程束的多条指令延迟（两条错开的蓝色水平箭头）在流水线中彼此重叠执行。
- **底部红色标注**：**（CPU 核心同样可以做到这一点！ / (CPU cores can do this too!)）**——对应经典超标量/流水线处理器的指令级并行（Instruction-Level Parallelism, ILP）。

---

### Slide 38 · 算力饱和的最低线程数估算

![Slide 38：让单个 SM 与整张 H100 GPU 保持忙碌所需的最低线程数](/assets/slides/lecture-075_gpu_programming_/slide-38.jpg)

- **至少需要多少个线程才能让 1 个 SM 保持忙碌？（How many threads do you need to keep an SM busy? (at minimum)）**

$$4\text{ warp schedulers} \times 32 = 128\text{ threads}$$

- **至少需要多少个线程才能让整块 GPU 保持忙碌？（例如 H100）（How many threads do you need to keep the GPU busy? (e.g. H100)）**

$$132\text{ SMs} \times 128 = 16,896\text{ threads}$$

- **补充说明**：**（不过，更多的线程往往有助于改善延迟隐藏效果！ / (but more threads often improves latency hiding!)）**

---

### Slide 39 · 重温谜题一：128×1024 对比 128×256

![Slide 39：回顾第一个谜题的两种启动配置](/assets/slides/lecture-075_gpu_programming_/slide-39.jpg)

**第一个谜题（The First Puzzle）——这两者相比如何？（How do these compare?）**

再次审视 `my_kernel<<<128, 1024>>>(...);`（128 blocks × 1024 threads）与 `my_kernel<<<128, 256>>>(...);`（128 blocks × 256 threads），现在我们已经具备了硬件视角来回答它。

---

### Slide 40 · 揭秘谜题一：两者都可能足以打满 128 个 SM

![Slide 40：谜题一解答——两种配置都可能足以让 128 个 SM 饱和](/assets/slides/lecture-075_gpu_programming_/slide-40.jpg)

**第一个谜题（The First Puzzle）——两者（可能）都足以让 128 个 SM 饱和！（Each one (might) have enough to saturate 128 SMs!）**

- 无论每块是 **1024 个线程**（每块 32 个 Warp，每个调度器分到 8 个 Warp）还是 **256 个线程**（每块 8 个 Warp，每个调度器分到 2 个 Warp），都超过了让单个 SM 忙碌所需的最低门槛（128 个线程，即每个调度器 1 个 Warp）；
- 只要 256 个线程/块所提供的并行度与指令级并行（ILP）已经足以隐藏指令与访存延迟，硬件执行单元就已完全饱和——再把线程数增加 4 倍到 1024，物理功能单元并不会变多，因此二者运行速度常常几乎相同。

---

### Slide 41 · 机制三：线程块超出 SM 数量时的串行排波

![Slide 41：396 个线程块映射到 132 个 SM 时每个 SM 串行运行 3 个线程块](/assets/slides/lecture-075_gpu_programming_/slide-41.jpg)

**线程块过多 → 串行执行它们（Too many blocks → run them serially）**

- **示例（Example）**：
  - 总计 **396 个线程块（396 blocks）**，部署在 **132 个 SM（132 SMs）** 上；
  - 箭头指向结果：**每个 SM 运行 3 个线程块（Each SM runs 3 blocks）**（$396 / 132 = 3$ 轮）。

---

### Slide 42 · 重温谜题二：128 Blocks 对比 133 Blocks

![Slide 42：回顾第二个谜题——线程块数量从 128 增至 133](/assets/slides/lecture-075_gpu_programming_/slide-42.jpg)

**第二个谜题（The Second Puzzle）——这两者相比如何？（How do these compare?）**

回顾 `my_kernel<<<128, 1024>>>(...);` 与 `my_kernel<<<133, 1024>>>(...);`（中间红箭头标注 `~4% increase`）。结合“超出 SM 数量的线程块只能串行分波次执行”这一硬件规则，答案已呼之欲出。

---

### Slide 43 · 揭秘谜题二：波次量化导致的尾部效应

![Slide 43：谜题二解答——133 个线程块落在 132 个 SM 上迫使 1 个 SM 运行 2 个线程块](/assets/slides/lecture-075_gpu_programming_/slide-43.jpg)

**第二个谜题（The Second Puzzle）——133 个线程块，132 个 SM → 有 1 个 SM 必须运行 2 个线程块！（133 blocks, 132 SMs → 1 SM has to run 2 blocks!）**

- 箭头文字标注 `< 4% increase`（不足 4% 的增幅）；
- 当每个 SM 因资源限制（如每块 1024 线程或共享内存/寄存器占用）一次只能常驻 1 个线程块时：
  - **128 个线程块**可以在 H100 的 **132 个 SM** 上**单波次**（1 wave）全部并行跑完；
  - **133 个线程块**仅比 132 多出 **1 个**，导致前 132 个线程块占满第一波后，**剩余的 1 个线程块必须开启第二波**，使得某 1 个 SM 必须串行跑完 2 个线程块（同时其余 131 个 SM 全部空转等待）。这就是典型的**波次量化效应（Wave Quantization / 尾部效应）**，导致总耗时直接接近翻倍。

---

### Slide 44 · 延伸话题（Bonus Chatter）

![Slide 44：延伸讨论——控制流分化、SM 存在意义与高级硬件特性](/assets/slides/lecture-075_gpu_programming_/slide-44.jpg)

**延伸讨论（Bonus Chatter）**

- **如果不同线程走向了不同的控制流（分支）怎么办？**（What if different threads have different control flow?）
  - 一阶近似的回答：**掩码执行（masking）**——同一个 Warp 内的线程在遇到分支分化时串行执行各分支路径，并通过谓词掩码屏蔽不满足条件的通道。
- **为什么需要 SM 这一层级？为什么不直接只做一堆 Warp 调度器？**（Why do SMs exist at all? Why not only warp schedulers?）
  - 核心原因：**共享暂存内存（Shared scratchpad memory）**——同一个 SM 内的 4 个 Warp 调度器共享高速片上 SRAM（Shared Memory）与同步屏障，从而支持线程块内部的高效数据复用与协作。
- **那线程块簇（clusters）、张量核心（tensor cores）、TMA 或更奇特的硬件特性呢？**（What about clusters / tensor cores / TMA / weirder features?）
  - 留待 **Q&A** 环节互动探讨！

---

### Slide 45 · Q&A 与在线课程二维码

![Slide 45：Q&A 与 MIT 6.S894 在线课程资料二维码](/assets/slides/lecture-075_gpu_programming_/slide-45.jpg)

- **Q&A!**
- **课程资料已在线公开！（Materials are online!）**（下方附 MIT 6.S894 在线资料二维码）

---

## 第五部分：动机与 AI 硬件基础（ThunderKittens，Slides 01–21）

### Slide 01 · 标题页：面向硬件高效 AI 内核编程的简洁抽象

![Slide 01：面向硬件高效 AI 内核编程的简洁抽象](/assets/slides/lecture-075_thunderkittens/slide-01.jpg)

- **标题**：迈向面向硬件高效 AI 内核编程的简洁抽象（*Towards simple abstractions for hardware-efficient AI kernel programming*）
- **讲者**：Simran Arora（斯坦福大学，右下角附 Stanford 校徽）
- **会议**：ScaleML 2025

---

### Slide 02 · 为何必须关注内核软件效率？

![Slide 02：低效软件意味着数十亿美元算力的浪费](/assets/slides/lecture-075_thunderkittens/slide-02.jpg)

**我们为什么应该关心这件事？（Why should we care?）**

- NVIDIA 2025 年第二季度营收：**超过 470 亿美元**（`>\$47Bn`）；
- AI 内核通常会在价值**数亿美元**（`\$100Ms`）的 GPU 集群上持续运行数月之久（贯穿训练与推理两端）；
- 在上一代硬件上高度优化的硬件高效算法，迁移到下一代硬件后往往出现**彻底的性能退化**（例如从 Ampere 到 Hopper，再从 Hopper 到 Blackwell）。

**红色结语**：**糟糕的软件会白白消耗价值数十亿美元的算力！AI 算力极其昂贵！（Poor software costs billions of dollars worth of compute! AI compute is expensive! 💸💸💸）**

---

### Slide 03 · 现代 AI 进展的配方：超大模型与超大算力

![Slide 03：Bill Dally 展示的模型训练算力需求与 GPU 峰值算力演进曲线](/assets/slides/lecture-075_thunderkittens/slide-03.jpg)

**我们通过一种特定的 AI 配方取得了令人振奋的进展：在海量算力上训练海量规模的模型。（We have made exciting progress in AI through a specific AI recipe: massive models trained on massive compute.）**

画面引用自 **Bill Dally, NVIDIA, 2023** 的两张经典演进趋势图：

- **左图：“海量模型……”（Massive models…）**：
  - 纵轴为对数刻度的训练计算量（`Petaflop/s-Days Training`，从 $10^{-3}$ 到 $10^{4}$），横轴为年份（2012–2020+）；
  - 展示了从 **AlexNet**（约 $10^{-2}$）、**ResNet**（约 $10^{-1}$），到 **BERT**、**GPT-2**、**Megatron-GPT2**、**Turing NLG**、**Megatron-BERT**、**GPT-3**，再到最右上方远超坐标上界的 **GPT-4 估算值（GPT-4 est）** 的指数级跃升。
- **右图：“海量算力……”（Massive compute…）**：
  - 纵轴为 `Int 8 TOPS`（0–4500），横轴为年份（2012–2021+），展示历代 NVIDIA GPU 依托专用矩阵与低精度指令实现的算力飞跃：
    - **K20X**：3.94（FP32 FMA）
    - **M40**：6.84
    - **P100**：21.20（FP16 HDP4）
    - **V100**：125.00（FP16 HMMA）
    - **Q8000**：261.00（INT8 IMMA）
    - **A100**：1248.00（Sparsity 稀疏加速）
    - **H100**：4000.00

---

### Slide 04 · 报告大纲

![Slide 04：全篇报告四大章节目录](/assets/slides/lecture-075_thunderkittens/slide-04.jpg)

**内容概览（Overview）**

1. **AI 硬件导论**（Introduction to AI hardware）
2. **ThunderKittens：面向 AI 内核的 Tile 级编程**（ThunderKittens: Tile-based programming for AI kernels）
3. **硬件偏爱什么样的模型架构？**（What architecture does the hardware prefer?）
4. **未来关键方向**（Key directions）

---

### Slide 05 · 计算机硬件基础模型

![Slide 05：处理器、指令、执行状态与内核的基本概念](/assets/slides/lecture-075_thunderkittens/slide-05.jpg)

**计算机硬件（Computer hardware）**

- **处理器**（processor）通过不同的**线程**（threads，即执行器 executors）来执行**指令**（instructions）；
- 每条指令都会修改计算机的**执行状态**（execution state）；
- **内核**（kernel）是运行在硬件上的基本软件单元：它负责加载数据、执行计算操作，并将结果写回存储。

**右侧处理器（Processor）示意图**：自上而下分为三层——**取指/译码（Fetch / Decode）**、**算术逻辑单元 / 执行单元（ALU / Execution Unit）**，以及包含 `Register 0 (R0)`、`Register 1 (R1)`、`Register 2 (R2)` 的**执行状态（Execution State）**。

---

### Slide 06 · 计算机内存与访存延迟

![Slide 06：处理器与主存之间的访存延迟瓶颈](/assets/slides/lecture-075_thunderkittens/slide-06.jpg)

**计算机内存（Computer memory）**

- 图示在右侧的处理器（Fetch/Decode、ALU、Execution State）与左侧存放**数据**（Data）的**内存**（Memory）之间，用粗双向箭头标出核心瓶颈：**内存访问延迟**（Memory access latency）。

---

### Slide 07 · 存储层次结构与缓存机制

![Slide 07：通过多级存储层次与缓存降低高频复用数据的访存延迟](/assets/slides/lecture-075_thunderkittens/slide-07.jpg)

**计算机内存（Computer memory）**

- 左侧的内存方块演进为金字塔形的**存储层次结构（Memory hierarchy）**，与右侧处理器通过双向箭头连接（标注 **Memory access latency**）；
- **底部核心定义**：**缓存（Caching）= 降低高频复用数据的访问延迟**（Caching = reduce the access latency for frequently reused data）。

---

### Slide 08 · 硬件性能的三大核心指标

![Slide 08：内存带宽、计算带宽与通信带宽三大硬件属性](/assets/slides/lecture-075_thunderkittens/slide-08.jpg)

**硬件性能度量指标（Hardware performance measures）**

- **内存带宽（Memory bandwidth）** = 每秒可在内存与处理器之间搬运的数据项数量；
- **计算带宽（Compute bandwidth）** = 处理器每秒可完成的浮点运算次数；
- **通信带宽（Comms bandwidth）** = 每秒可与其他设备收发的字节数。

**注**：**\*这些是硬件本身的固有属性，而非软件或算法的属性。**（`*Note: these are hardware, not software/algorithm properties.`）

---

### Slide 09 · AI 硬件：GPU 计算层级与 SM 实物映射

![Slide 09：GPU 计算层级嵌套图与 H100 芯片上的 SM 映射](/assets/slides/lecture-075_thunderkittens/slide-09.jpg)

**AI 硬件（AI hardware）——“Kernel” = GPU 程序。**

- **左侧：GPU 计算层级（GPU Compute Hierarchy）嵌套示意图**（以 NVIDIA H100 为例）：
  - 最内层：**线程 / 通道（Thread / Lane）**，每 **32** 个组成一个 Warp；
  - 第二层：**线程束 / 象限（Warp / Quadrant）**，每个 Block 包含 **1–64** 个 Warp；
  - 第三层：**线程块（Block，映射到 SM）**，整张 GPU 拥有 **132** 个 SM；
  - 最外层：**网格（Grid，对应整张 GPU）**。
- **右侧**：H100 板卡照片，橙色箭头指向芯片中央的**流式多处理器**（Streaming multiprocessors）阵列。

---

### Slide 10 · AI 硬件：GPU 存储层级金字塔（H100 参数）

![Slide 10：H100 的四级存储层级容量、带宽金字塔与板卡元件标注](/assets/slides/lecture-075_thunderkittens/slide-10.jpg)

**AI 硬件（AI hardware）**

- **左侧：GPU 存储层级（GPU Memory Hierarchy）金字塔**（H100 典型参数）：
  1. **寄存器（Reg）**：64 KB（单个 Warp 调度器分区 / 每 SM 共 256 KB），聚合带宽 **130 TB/s**；
  2. **共享内存（Shared）**：227 KB（每 SM 可配置最大值），聚合带宽 **33 TB/s**；
  3. **二级缓存（L2 Cache）**：50 MB，带宽 **12 TB/s**；
  4. **高带宽显存（HBM）**：80 GB，带宽 **3 TB/s**。
- **右侧 H100 板卡硬件标注**：
  - 芯片计算阵列：**Streaming multiprocessor**（流式多处理器）与片上 **L2 cache**；
  - 紧邻封装四周的黑块：**HBM** 显存堆栈；
  - 两侧外围供电电路：**Inductors, capacitors, power stages**（电感、电容与供电级）。

---

### Slide 11 · AI 硬件：单个 SM 内的多种执行单元

![Slide 11：单个流式多处理器 SM 内部的异构执行单元框图](/assets/slides/lecture-075_thunderkittens/slide-11.jpg)

**AI 硬件（AI hardware）**

- 左侧箭头从 H100 芯片指向**流式多处理器（Streaming multiprocessor）**；
- 右侧放大 H100 SM 完整微架构图，顶部标题强调：**每个 SM 内部存在多种不同类型的执行单元（There are multiple types of execution units per SM.）**——包括标量 INT32/FP32/FP64 单元、第四代 Tensor Core、LD/ST 单元、SFU 特殊函数单元以及 TMA 引擎。

---

### Slide 12 · 算力高度集中：几乎所有算力都在张量核心

![Slide 12：H100 上 SFU、FMA 与 Tensor Core 的算力悬殊对比](/assets/slides/lecture-075_thunderkittens/slide-12.jpg)

**全部算力都集中在张量核心中（All the compute is in the tensor cores）**

在 **NVIDIA H100** 上，不同执行单元的峰值算力对比极为悬殊（右侧附 SM 执行单元框图）：

- **SFU（特殊函数单元）**：**7.5 TFLOPs**，负责执行 `exp` 等特殊超越函数；
- **FMA（通用标量乘加单元）**：**60 TFLOPs**（原图简写作 `60 FLOPs`，实际量级为 TFLOPs）；
- **Tensor cores（张量核心）**：BF16 精度下高达 **989 TFLOPs**（原图简写作 `989 TLOPs`）。

**核心结论**：**本质上，只有当张量核心在运转时，GPU 才处于 100% 满载状态；一旦张量核心停下来，GPU 的有效利用率几乎等同于 0%。**（*Essentially, the GPU runs at 100% when the tensor cores are running and 0% when they're not.*）

---

### Slide 13 · 硬件感知 AI 的黄金法则：用满张量核心

![Slide 13：2016 至 2022 年历代 GPU 通用算力与张量核心算力的演进分叉](/assets/slides/lecture-075_thunderkittens/slide-13.jpg)

**硬件感知 AI 的黄金法则：充分利用张量核心！（Golden rule of hardware-aware AI: utilize the tensor cores!）**

**折线图：GPU 算力随时间演进（GPU TFLOPs over Time）**

- 横轴为年份（2016–2022），依次标注 **P100**（2016）、**V100**（2018）、**A100**（2020）、**H100**（2022）；纵轴为 TFLOPs（0–1000）；
- **蓝色曲线（General 通用算力）**：六年间增长平缓，始终紧贴横轴附近（H100 仅约 60+ TFLOPs）；
- **红色曲线（Tensor Core 张量核心算力）**：呈陡峭指数级拉升，从 V100（~125）、A100（~312）飙升至 H100（~989 TFLOPs）。

**底部强调**：**在 H100 GPU 上（BF16 精度），张量核心比其他计算单元快 16 倍！（Tensor cores are 16x faster than other compute on H100 GPUs (in BF16)!）**

---

### Slide 14 · 核心挑战：最小化非张量核心操作的延迟

![Slide 14：通过数据分块与算子融合隐藏访存及非张量核心操作延迟](/assets/slides/lecture-075_thunderkittens/slide-14.jpg)

**核心挑战在于最小化非张量核心操作的延迟。（The challenge is minimizing the latencies of non tensor core operations.）**

结合左侧 H100 四级存储层级金字塔，右侧示意了优化完整算子流水线的两大核心手段：

1. **数据分块（Tile data!）**：将存放在低速 HBM / L2 中的大矩阵 `X` 切分为小分块 `X'`，加载进高速片上 Shared Memory 与 Register 中复用；
2. **算子融合（Fuse ops!）**：将连续多个操作融合在同一片上数据块中依次执行，避免中间结果写回 HBM：

```text
Z1 = Cumsum(X')        // 非张量核心操作
Z2 = Matmul(Z1, Y)     // 张量核心操作（Tensor core op!）
Z3 = exp(X')           // 非张量核心操作（Non tensor cores ops）
Z4 = Add(Z2, Z3)       // 非张量核心操作
```

---

### Slide 15 · GPU 并行简化模型（一）：线程、线程束与内存布局

![Slide 15：线程、线程束概念以及逻辑元素到物理线程归属的内存布局映射](/assets/slides/lecture-075_thunderkittens/slide-15.jpg)

**GPU 并行性的简化模型（A simplified model of GPU parallelism.）**

- **Threads（线程）**：GPU 上同时运行着数以万计的线程；
- **Warps（线程束）**：协同同步执行同一条指令的线程分组（每组 32 个线程）。

**下方核心概念图示**：

- 展示多张错综复杂的彩色网格映射图，说明 **内存布局（Memory layouts）** 的本质：**逻辑数据元素如何映射到物理线程的所有权（how logical data elements map to physical thread ownership）**。

---

### Slide 16 · GPU 并行简化模型（二）：线程块与占用率权衡

![Slide 16：线程块概念、占用率权衡以及 SM 内多任务协作示意](/assets/slides/lecture-075_thunderkittens/slide-16.jpg)

**GPU 并行性的简化模型（A simplified model of GPU parallelism.）**

- **Threads（线程）**：GPU 上运行数以万计的线程；
- **Warps（线程束）**：共同执行指令的线程组；
- **Blocks（线程块）**：能够快速共享数据（通过 Shared Memory）的线程束分组。

**左下角：占用率权衡（Occupancy tradeoff）**

- 向上箭头：**并行执行的线程数（Threads executing in parallel）↑**
- 向下箭头：**每个线程可用的硬件资源（Resources available per thread，如寄存器与共享内存）↓**
- 右下角配图以四组小猫形象映射到 SM 的寄存器与张量核心区域，直观体现多个 Warp 共享有限 SM 资源的博弈。

---

### Slide 17 · GPU 并行简化模型（三）：计算工作线程与访存工作线程

![Slide 17：线程块内部特化为计算 Worker 与加载存储 Worker 分别服务不同存储层级](/assets/slides/lecture-075_thunderkittens/slide-17.jpg)

**GPU 并行性的简化模型（A simplified model of GPU parallelism.）**

- 保留 **Threads / Warps / Blocks** 三层定义与右上角 GPU 层级图；
- 下方结合存储层级金字塔与 SM 框图，引出 **Warp 角色特化（Worker specialization）** 思想：
  - **计算工作线程（Compute workers，红框小猫）**：专注于 **Reg ↔ Shared** 之间的数据交互与 Tensor Core / 算术计算；
  - **加载与存储工作线程（Load and store workers，紫框小猫）**：专注于 **HBM / L2 ↔ Shared** 之间的数据异步搬运（驱动 TMA / LD/ST 单元），与计算完全解耦并重叠。

---

### Slide 18 · GPU 并行简化模型（四）：网格与线程块生命周期开销

![Slide 18：网格层级的线程块启动、内核执行与线程块销毁墙钟时间轴](/assets/slides/lecture-075_thunderkittens/slide-18.jpg)

**GPU 并行性的简化模型（A simplified model of GPU parallelism.）**

- **Threads（线程）**：GPU 上运行数以万计的线程；
- **Warps（线程束）**：共同执行指令的线程组；
- **Blocks（线程块）**：能够快速共享数据的线程束组；
- **Grid（网格）**：GPU 一次同时运行大量线程块。

**下方墙钟时间轴（Wall-clock time）**：在 H100 上执行任务不仅包含真正的 **内核执行（Kernel execution）**，前后还伴随着不可忽略的 **线程块启动（Block launch）** 与 **线程块销毁（Block teardown）** 开销。

---

### Slide 19 · GPU 并行简化模型（五）：完整的核函数级启停开销

![Slide 19：包含核函数启动、块启动、执行、块销毁与核函数销毁的完整时间轴](/assets/slides/lecture-075_thunderkittens/slide-19.jpg)

**GPU 并行性的简化模型（A simplified model of GPU parallelism.）**

在上一页的基础上，时间轴进一步补全了更外层的内核级开销，完整流水依次为：

`Kernel launch（内核启动）` → `Block launch（线程块启动）` → `Kernel execution（内核执行）` → `Block teardown（线程块销毁）` → `Kernel teardown（内核销毁）`

每发起一次独立的小核函数调用，都要重复支付上述全部启停延迟与显存往返成本。

---

### Slide 20 · GPU 并行简化模型（六）：真实大模型的碎片化核函数边界

![Slide 20：Llama-1B 单个 Transformer Block 中的密集核函数边界划分](/assets/slides/lecture-075_thunderkittens/slide-20.jpg)

**GPU 并行性的简化模型（A simplified model of GPU parallelism.）**

- **左下图**：一个机器学习模型包含**许多层（A ML model has many layers）**，而每一层内部又包含**许多算子（And many ops per layer）**（例如 `Q, K, V` → `Attention` → `MLP`）；
- **右下图：Llama-1B 单个 Block 的核函数边界示例（Example Kernel Boundaries for a Llama-1B Block）**：
  - 图中每个红色方框代表一次独立的 Kernel 启动与全局内存同步边界：
  - `Input` → `[RMS Norm]` → `[QKV Matmul]` → `[RoPE]` → `[Attention]` → `[O Proj]` → `[残差 +]` → `[RMS Norm]` → `[Up Proj / Gate Proj]` → `[SiLU]` → `[Down Proj]` → `[残差 +]`。
  - 可见单个 Transformer 层就被切分成了十余个独立 Kernel，带来严重的启动开销与 HBM 读写放大。

---

### Slide 21 · GPU 并行简化模型（七）：多 GPU 互联协同

![Slide 21：多 GPU 通过纵向扩展与横向扩展网络协同运行大规模 AI 任务](/assets/slides/lecture-075_thunderkittens/slide-21.jpg)

**GPU 并行性的简化模型（A simplified model of GPU parallelism.）**

补全最顶层层级：

- **Threads（线程）**：GPU 上运行数以万计的线程；
- **Warps（线程束）**：共同执行指令的线程组；
- **Blocks（线程块）**：能够快速共享数据的线程束组；
- **Grid（网格）**：GPU 一次同时运行大量线程块；
- **GPU（多卡集群）**：多台设备协同工作以运行大规模 AI 任务（multiple devices collaborate to run large-scale AI）。

**下方图示**：两套完整的 GPU 层级框图之间通过双向箭头相连，标注为 **纵向扩展与横向扩展网络（Scale up and scale out networks）**。

---

## 第六部分：ThunderKittens——面向 AI 内核的 Tile 级编程抽象（ThunderKittens，Slides 22–45）

### Slide 22 · 章节切换：进入 ThunderKittens

![Slide 22：目录高亮第二部分——ThunderKittens Tile 级编程](/assets/slides/lecture-075_thunderkittens/slide-22.jpg)

**内容概览（Overview）**

1. Introduction to AI hardware
2. **ThunderKittens: Tile-based programming for AI kernels**（本部分重点）
3. What architecture does the hardware prefer?
4. Key directions

---

### Slide 23 · 关键痛点：将算法与架构高效映射到硬件极其困难

![Slide 23：FlashAttention 从 A100 迁移至 H100 算力利用率暴跌 47% 且耗时两年才恢复](/assets/slides/lecture-075_thunderkittens/slide-23.jpg)

**AI 领域的一个核心难题，是将算法与模型架构高效映射到硬件。（A critical problem in AI is mapping algorithms and architectures to hardware.）**

- 广泛使用的 **FlashAttention** GPU 内核从 **A100 迁移到 H100** 后，TFLOPS 硬件利用率**退化了 47%**；
- 从 H100 正式发布到社区获得高性能的 FlashAttention 内核（FlashAttention-3），整整**耗时 2 年**。
- **左侧配图**：FlashAttention 经典分块数据流示意图（*Figure: Dao, Fu et al., FlashAttention, 2022*），展示外循环搬运 $K^T, V$ 块与内循环搬运 $Q$ 块至片上 SRAM 计算并写回 HBM。

**底部红色结论**：**连主流 Transformer 要榨干峰值性能都已经如此艰难，更不用说全新探索的新架构了！（It's been hard to obtain peak-performance for Transformers, let alone new architectures!）**

---

### Slide 24 · 替代 Transformer 的候选新架构层出不穷

![Slide 24：众多替代 Transformer 的次二次复杂度候选架构及 Forbes 报道](/assets/slides/lecture-075_thunderkittens/slide-24.jpg)

**我们能否用更优的替代架构取代 Transformer？（Can we replace Transformers with improved alternatives?）**

- 示意图：`Transformer` → `Alternative`（替代架构）；
- 画面列举了近年来涌现的大批候选序列模型：
  - **S4** [Gu et al.]、**DSS** [Gupta]、**GSS** [Mehta et al.]、**S4D** [Gu et al.]、**Liquid S4** [Hasani et al.]、**H3** [Fu et al.]、**S5** [Smith et al.]、**BIGS** [Wang et al.]、**Hyena** [Poli et al.]、**RWKV** [Peng et al.]、**RetNet** [Sun et al.]、**M2** [Fu et al.]、**Mamba** [Gu et al.]、**Based** [Arora et al.]、**GLA** [Yang et al.]、**GateLoop** [Kastch et al.]、**Hawk/Griffin** [De et al.]、**Transformers are RNNs** [Katharopoulos et al.]，以及更多候选方案！
- **右侧截图**：《福布斯》（*Forbes*）专题报道 *Transformers Revolutionized AI. What Will Replace Them?*（Rob Toews，2023 年 9 月 3 日）。

---

### Slide 25 · 理论效率 ≠ 实际墙钟效率

![Slide 25：Zoology 基准中工作内存大小与实际墙钟耗时的剧烈反差](/assets/slides/lecture-075_thunderkittens/slide-25.jpg)

**理论效率 $\neq$ 墙钟时间效率。（Theoretical efficiency $\neq$ wall-clock efficiency.）**

基于 **Zoology** 基准（序列长度 `Sequence length 4096`，批大小 `batch size 256`，开源地址：`https://github.com/HazyResearch/zoology`），对比 **H3**（红）、**Mamba**（黄）、**Mamba2**（深绿）、**Sliding Window**（浅蓝）和 **Attention**（深蓝）五类模型：

- **左图**：纵轴为**信息召回准确率（Information recall Accuracy，0–1.0）**，横轴为**工作内存大小（Working memory size，bytes，对数刻度 $2^{14}$ 至 $2^{22}$）**。
  - 从理论状态大小来看，**Mamba**（黄色散点）位于左上方帕累托前沿——以极小的工作内存就能实现较高召回率，看起来远胜标准 Attention。
- **右图**：纵轴仍为信息召回准确率，但横轴切换为真实的**墙钟运行时间（Wall clock time，ms，对数刻度 $2^{-1}$ 至 $2^{3}$+）**。
  - 格局彻底逆转：**Mamba**（黄色散点）大幅右移，实际运行耗时反而是最慢的（高达 $4\text{–}10\text{ ms}$ 以上），远慢于高度贴合张量核心的 **Attention**、**Sliding Window** 和 **Mamba2**（约 $0.5\text{–}2\text{ ms}$）。

---

### Slide 26 · 核心研究问题

![Slide 26：研究问题——需要多简洁的编程抽象即可覆盖广泛 AI 负载](/assets/slides/lecture-075_thunderkittens/slide-26.jpg)

**研究问题（Research question）**

> **我们能用多么简洁的一组编程抽象，就能为广泛的 AI 工作负载提供快速且简单的内核实现？**
> （*How concise a set of programming abstractions can we use to support fast, simple kernels for a breadth of AI workloads?*）

---

### Slide 27 · Tile 级内核开发的现实动因：手写汇编与调度指令地狱

![Slide 27：AMD Hipblaslt、AITER FA3、NVIDIA CUTLASS FA3 汇编与 Modular Mojo MI300X GEMM 代码示例](/assets/slides/lecture-075_thunderkittens/slide-27.jpg)

**Tile 级内核开发的动因（Motivating tile-based kernel dev）**

本页展示了跨厂商顶尖高性能内核背后的底层复杂度：

- **左上：AMD Hipblaslt BF16 GEMM** 与 **左中：AMD AITER FA3**：硬件指令发射流水线追踪图，密密麻麻地交错排布着矩阵指令、访存指令与等待槽，需要极度精细的手工排程；
- **左下：Nvidia CUTLASS FA3**：底层 SASS 汇编反编译片段，充斥着寄存器级指令如 `FMUL.FTZ`、`F2FP.F16.F32.PACK_AB`、`IADD3`、`STSM.16.M88.4` 以及 `BAR.SYNC.DEFER_BLOCKING`；
- **右侧：Modular Mojo AMD GEMM on MI300X**：即便使用较新的编程语言，编写双缓冲流水线主循环仍需显式编排繁琐的 Tile 加载、屏障与硬件专属调度提示：

```python
# Stage 3: Main computation loop - Pipelined execution with double buffering
for _ in range(2, K // BK):

    @parameter
    for k_tile_idx in range(1, num_k_tiles):
        load_tiles_from_shared[k_tile_idx]()

    mma[0, swap_a_b=True](a_tiles, b_tiles, c_reg_tile)

    barrier()

    copy_tiles_to_shared()
    load_tiles_from_dram()

    @parameter
    for k_tile_idx in range(1, num_k_tiles):
        mma[k_tile_idx, swap_a_b=True](a_tiles, b_tiles, c_reg_tile)

    barrier()

    load_tiles_from_shared[0]()

    amd_scheduling_hints[
        BM=BM,
        BN=BN,
        BK = Int(BK),
        num_m_mmas=num_m_mmas,
        num_n_mmas=num_n_mmas,
        num_k_tiles=num_k_tiles,
        simd_width=simd_width,
        num_threads = Int(config.num_threads()),
        scheduler_hint = config.scheduler_hint,
    ]()
```

---

### Slide 28 · 内核编程抽象的三大层次与边界追问

![Slide 28：C++ 内联汇编、编译器与内核调度三种编程抽象对比](/assets/slides/lecture-075_thunderkittens/slide-28.jpg)

**内核编程抽象（Kernel programming abstractions）**

画面横向展示三类抽象路径：

1. **C++ 与内联汇编（C++ and inline assembly）**：直接嵌入底层 PTX 汇编控制 Hopper 异步矩阵指令：

```cpp
if constexpr (std::is_same_v<T_D, float> && std::is_same_v<T_AB, bf16>) {
    asm volatile (
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, ...}, "
        "{%32, %33, %34, %35}, " ...
```

2. **编译器（Compilers）**：以 **Triton** 和 **LLVM** 为代表，试图通过编译器自动降低高阶程序到硬件指令；
3. **内核调度模板（Kernel schedules）**：显式围绕共享缓冲区（Shared Buffers，Inputs 0/1/2 与 Output 0/1/2）组织“加载/存储工作线程”与“计算工作线程”的生产者-消费者数据流。

**底部核心追问**：**我们应该在哪里划定编程抽象边界？**（跨基本块（Tile 布局）、跨调度（生产者-消费者）以及跨整个模型（MegaKernels）。哪些设计洞察能够扩展到多芯片异构的未来？ / *Where should we set the programming boundaries? (Across basic blocks (tile layouts), across schedules (producer-consumer), and across entire models (megakernels). What insights scale to our multi-silicon future?)*）

---

### Slide 29 · 硬件感知 AI 的两大核心挑战

![Slide 29：架构选择难题与编程抽象性能-易用性权衡象限图](/assets/slides/lecture-075_thunderkittens/slide-29.jpg)

**硬件感知 AI 的两大挑战（Two challenges of hardware-aware AI.）**

- **左侧：架构选择（Architectural choices）**：
  - **并行扫描（Parallel scans）**：不含矩阵乘（matmul-free），无法利用张量核心，且中间状态实体化开销极高（high materialization costs，顶部附 Mamba 选择性扫描结构图）；
  - **非结构化访存（Unstructured memory accesses）**：稀疏或不规则注意力模式破坏合并访存与规则分块（下方附两种不规则稀疏矩阵模式图）；
  - 以及更多硬件不友好的算子模式（*And more!*）。
- **右侧：编程抽象选择（Programming abstraction choices）**：
  - 二维坐标图：横轴为**简洁性与易用性（Simplicity and Usability）**，纵轴为**性能（Performance）**；
  - **左上角（高性能、极难用）**：`Assembly（汇编）`、`CUDA / HIP C++`、`CUTLASS / CK`；
  - **右下角（高易用、性能受限）**：`PyTorch`（Meta）、`Torch compile`、`Triton`（OpenAI）；
  - **右上角绿色五角星**：**理想目标（Ideal）**——兼具极致性能与极高简洁性。

---

### Slide 30 · ThunderKittens 定位与极简代码库体量

![Slide 30：ThunderKittens 填补性能与易用性右上角空白及三大框架体量对比表](/assets/slides/lecture-075_thunderkittens/slide-30.jpg)

**ThunderKittens：面向 AI 内核的 Tile 级编程（ThunderKittens: tile-based programming for AI kernels）**

- **左侧象限图**：在“性能 vs 简洁易用性”坐标系中，**ThunderKittens**（以披风小猫形象标识）精准落位在右上角方向，同时逼近 Raw CUDA / CUTLASS 的硬件峰值性能与接近 Triton / PyTorch 的易用性。
- **右侧表格：代码库大小对比（Library sizes）**：

| 框架（Framework） | 体量（Size） | 统计日期（Date） |
| :--- | :--- | :--- |
| CUTLASS | 22 MB | 10/22 |
| Triton | 12.6 MB | 10/22 |
| **TK（ThunderKittens）** | **< 1 MB** | 10/22 |

---

### Slide 31 · ThunderKittens 数据抽象：16×16 Tile 映射至硬件存储层级

![Slide 31：ThunderKittens 将寄存器分块与 Swizzled 共享内存分块精准映射至存储金字塔](/assets/slides/lecture-075_thunderkittens/slide-31.jpg)

**ThunderKittens 库（ThunderKittens library）**

对应 GPU 层级中的 **Threads** 与 **Warps** 层次：

- **Threads**：GPU 上运行数以万计的线程；
- **Warps**：共同执行指令的线程组。

**左侧存储金字塔与 TK 原语映射**：

| 硬件存储层级 | 容量与带宽（H100） | ThunderKittens 对应抽象 |
| :--- | :--- | :--- |
| **寄存器（Reg）** | 64 KB，130 TB/s | **张量核心寄存器分块（Tensor core register tiles）**：在 TK 中写为 `rt<M, N>;` |
| **共享内存（Shared）** | 227 KB，33 TB/s | **交错排布的共享内存分块（Swizzled shared tiles）**：在 TK 中写为 `st<M, N>;` |
| **二级缓存（L2 Cache）** | 50 MB，12 TB/s | 硬件透明缓存层 |
| **高带宽显存（HBM）** | 80 GB，3 TB/s | **全局张量（Global Tensors）** |

**核心数据抽象（Tile data abstraction）**：以 **16×16 基本分块（tiles）** 为构建单位，由库自动管理底层内存布局，从而**最小化 Bank 冲突（bank conflicts）并天然贴合张量核心的调用方式**。

---

### Slide 32 · 内存布局设计三原则与 AMD / NVIDIA 寄存器布局对照

![Slide 32：全局内存、共享内存与寄存器三层布局设计原则及 AMD 与 NVIDIA BF16 布局对照](/assets/slides/lecture-075_thunderkittens/slide-32.jpg)

**内存布局原则（Principles of memory layouts）**

三条核心原则通过双向耦合共同决定最终内核吞吐：

1. **全局内存（Global memory）**：希望线程使用**大粒度、合并且对齐的**（large coalesced aligned）全局内存到共享内存加载指令（以最小化指令发射次数，对硬件更友好）；
2. **共享内存（Shared memory）**：当线程从共享内存拉取数据时，要**最小化存储体冲突（bank conflicts）**。全局加载的粒度与寄存器布局共同决定了我们规避 Bank 冲突的能力；
3. **寄存器内存（Register memory）**：希望线程**主动预先存放**张量核心做矩阵乘时所期望该线程持有的元素，即 **“急切寄存器布局”（eager register layouts）**。

**底部双架构布局对比图**（以彩色框标注 `Thread 0`、`Thread 1`、`Thread 16`、`Thread 17` 各自持有的元素位置）：

- **左图**：AMD `16×16×16 BF16` 矩阵 $A$ 的寄存器布局（每个线程连续持有同一行中的一段元素）；
- **右图**：NVIDIA `BF16` 矩阵 $A$ 的寄存器布局（每个线程在矩阵中以跨行跨列的分散小块持有元素）。

---

### Slide 33 · 内存布局实战挑战：AMD MI355X 上的 FP6 GEMM

![Slide 33：AMD MI355X 上 32×32×64 FP6 矩阵指令引发的 6-Bank 寄存器映射与 Bank 冲突挑战](/assets/slides/lecture-075_thunderkittens/slide-33.jpg)

**内存布局挑战（Memory layout challenges）**

**迈向 MI355X 上的 FP6 GEMM（Towards an FP6 GEMM on MI355X）**：

- **全局内存（Global）**：从全局内存加载到共享内存时，希望使用最大粒度的 **16 字节、4 个 Bank（16-byte, 4-bank）** 加载指令；
- **共享内存（Shared）**：共享内存拥有 **64 个 Bank（64 banks）**；
- **寄存器（Register）**：对于 `32×32×64` 形状的 **FP6** 矩阵指令，每个线程必须持有 **6 个寄存器**（即 **6 个 Bank 宽度的数据**）。

**右侧配图说明**：AMD `32×32×64` 形状 FP6 张量核心指令的寄存器与 Bank 映射表（*Figure: Register layout for 32x32x64 shaped FP6 tensor core instructions on AMD. Each register owns 6 banks*）。上下两张表分别展示 `Threads 0-15, 32-47` 与 `Threads 16-31, 48-63` 访问共享内存 Bank 编号（0–63）的分布，其中第 4、5 列（红色阴影）与 Bank `63!`（黄色高亮）直观暴露了 4-Bank 全局加载粒度与 6-Bank 寄存器需求之间因非 2 的幂对齐而产生的 **[Conflict] Bank 冲突**。

---

### Slide 34 · ThunderKittens 函数抽象：类 PyTorch 写法直接操控 Tile

![Slide 34：PyTorch 张量代码与 ThunderKittens Tile 级代码的 19 行逐行对照](/assets/slides/lecture-075_thunderkittens/slide-34.jpg)

**ThunderKittens 库（ThunderKittens library）**

- **函数抽象（Function abstractions）**：在基础 Tile 上提供**模板化的类 NumPy / PyTorch 库函数**（Templated NumPy and PyTorch like library functions applied over the basic tiles）。

**左栏：PyTorch 张量级操作（PyTorch operations over tensors，共 19 行）**

```python
# imports
import torch
import torch.nn.functional as F


# compute Q@K.T
att = torch.matmul(
    q, k.transpose(2, 3))

# compute softmax
att = F.softmax(
    att, dim=-1,
    dtype=torch.float32)

# convert back to bf16
att = att.to(q.dtype)

# mma att@V
attn_output = torch.matmul(att, v)
```

**右栏：ThunderKittens Tile 级操作（TK operations over tiles，同样仅 19 行）**

```cpp
// imports
using namespace kittens;
rt_bf<16, 64> k_reg, v_reg;
// load k from shared memory to register
load(k_reg, k_smem[subtile]);
// compute Q@K.T
zero(att);
mma_ABt(att, q_reg, k_reg, att);
// compute softmax
sub_row(att, att, max_vec);
exp(att, att);
div_row(att, att, norm_vec);
// convert to bf16 for mma_AB
copy(att_mma, att);
// load v from shared memory to register
load(v_reg, v_smem[subtile]);
auto &v_reg_col = swap_layout_inplace(v_reg);
// mma att@V onto o_reg
mma_AB(o_reg, att_mma, v_reg_col, o_reg);
```

---

### Slide 35 · Tile 级操作的设计哲学：近乎 ISA 且优雅降级

![Slide 35：ThunderKittens 无副作用的汇编级原语封装与可扩展模板机制](/assets/slides/lecture-075_thunderkittens/slide-35.jpg)

**基于 Tile 的操作（Tile-based operations）**

**TK 中的函数没有副作用，几乎等同于一套指令集架构（ISA）**：

- 所有函数都是对底层汇编指令（**PTX / CDNA ISA**）的轻量封装；
- 所有 TK 函数均采用统一的三地址签名形式：`func(dest, src1, src2)`。

**TK 的函数集合高度可扩展**：

- 成族的函数（例如 `rowmax`、`rowmin`、`rowsum`）均通过极少数的通用模板模式（例如行归约模板 `row reduction pattern`）实例化实现；
- 如果某个特定函数（或新硬件平台）尚未被 TK 原生支持，开发者可以直接编写内联 **CUDA / HIP** 代码无缝接入——**TK 能够优雅降级（TK fails gracefully）**。

---

### Slide 36 · Block 级数据流内核调度模板

![Slide 36：围绕共享内存环形缓冲区构建加载存储 Worker 与计算 Worker 的数据流模板](/assets/slides/lecture-075_thunderkittens/slide-36.jpg)

**ThunderKittens 库（ThunderKittens library）**

向上扩展到 **Blocks** 层级（由多个可高速共享数据的 Warp 组成）：

- **数据流内核调度（Data flow kernel schedules）**：AI 内核其实只需少数几种经典的数据流模式——例如**软件流水线**（software pipelining）与**工作线程特化**（worker specialization）。直接将它们模板化封装起来，供开发者复用！

**左侧生产者-消费者流水线架构图**：

- **加载与存储工作线程（Load and store workers）**——执行 HBM 到 Shared Memory 的同步/异步搬运，读写中间的 **共享缓冲区（Shared Buffers：Inputs 0/1/2 与 Output 0/1/2）**：

```cpp
// Sync load to buffer slot 0
load(k_smem[0], K_global, idx0);

// Async load to buffer slot 1
tma::load_async(k_smem[1], K_global, idx1, bar);

// Async store from buffer slot 2
tma::store_async(O_global, o_smem, idx1);
```

- **计算工作线程（Compute workers）**——以类 PyTorch 原语操作共享内存与寄存器分块：

```cpp
// In-register tiles
rt_fl<16, kv_height> attn_t;

// Tensor cores, SMEM -> registers
warpgroup::mm_ABt(attn_t, q_smem[workid], k_smem[0]);

// Use non-tensor core units
exp(attn_t, attn_t);
```

---

### Slide 37 · 性能实证：同步代码 vs ThunderKittens LCSF 流水线模板

![Slide 37：同步 Attention 与 LCSF 模板 Attention 吞吐对比柱状图及 GEMM 流水线级数表](/assets/slides/lecture-075_thunderkittens/slide-37.jpg)

**示例：标准同步 GPU 代码 vs ThunderKittens 调度模板（Example: Standard synchronous GPU code versus a TK template.）**

左侧保留生产者-消费者共享缓冲区模板图，右侧给出两组消融实验数据：

**右上柱状图：同步 Attention vs LCSF Attention（Synchronous vs LCSF Attention，纵轴 TFLOPs，横轴 Worker Warpgroups 数量 1–6）**

| Worker Warpgroups 数量 | 同步实现（Synchronous，紫色） | TK LCSF 模板（青色） |
| :---: | :---: | :---: |
| 1 | 123 TFLOPs | **268 TFLOPs** |
| 2 | 216 TFLOPs | **375 TFLOPs** |
| 3 | 255 TFLOPs | **440 TFLOPs**（峰值） |
| 4 | 300 TFLOPs | **341 TFLOPs** |
| 5 | **300 TFLOPs** | 270 TFLOPs |
| 6 | **181 TFLOPs** | 103 TFLOPs |

**右下表 1：流水线缓冲级数影响（Table 1: Pipeline buffer stages）**

在 $M = N = K = 4096$ 的 GEMM 内核中，随 TK 模板中流水线缓冲级数（Stages）增加，TFLOPS 显著跃升：

| 矩阵维度（$M = N = K$） | 流水线级数（Stages） | 实测算力（TFLOPS） |
| :---: | :---: | :---: |
| 4096 | 1 | 260 |
| 4096 | 2 | 484 |
| 4096 | 3 | 683 |
| 4096 | 4 | **760** |

---

### Slide 38 · Grid 级优化（一）：持久化线程块消除启停开销

![Slide 38：通过持久化线程块消除 Block 启动与销毁开销及不同 K 维度下的 GEMM 对比表](/assets/slides/lecture-075_thunderkittens/slide-38.jpg)

**ThunderKittens 库（ThunderKittens library）**

向上扩展到 **Grid** 层级（GPU 同时运行众多线程块）：

- **左下图**：红色斜线直接划掉了墙钟时间轴两端的 `Block launch` 与 `Block teardown`——通过**持久化线程块启动**（Persistent block launch）让常驻 SM 的线程块循环拉取多个工作任务，彻底摊薄反复启停开销。
- **右下表 2：持久化线程块对 TK GEMM 吞吐的影响（Table 2: Persistent block launch TFLOPS）**

对比启用（`TK-Yes`）与关闭（`TK-No`）持久化启动以及 `CuBLAS` 在 $M = N = 4096$、不同 $K$ 维度下的表现：

| 矩阵尺寸（$M = N, K$） | TK-No（TFLOPS） | TK-Yes（TFLOPS） | CuBLAS（TFLOPS） |
| :--- | :---: | :---: | :---: |
| `4096, 64` | 93 | **108** | 69 |
| `4096, 128` | 161 | **184** | 133 |
| `4096, 256` | 271 | **309** | 242 |
| `4096, 512` | 414 | **450** | 407 |
| `4096, 1024` | 565 | 600 | **633** |

---

### Slide 39 · Grid 级优化（二）：线程块调度顺序与 L2 缓存复用

![Slide 39：线程块遍历顺序对 GEMM 与 Attention 的 HBM 带宽消耗及 TFLOPS 的剧烈影响](/assets/slides/lecture-075_thunderkittens/slide-39.jpg)

**ThunderKittens 库（ThunderKittens library）**

在 Grid 层面，合理编排线程块的调度遍历顺序（Block Order）能大幅提升 **L2 缓存复用率（L2 reuse）**，成倍削减 HBM 带宽压力。

**表 3：L2 复用实验（Table 3: L2 reuse）**

| 矩阵乘法（$M = N = K = 16384$） | 线程块顺序（Block Order） | HBM 带宽消耗（GB/s） | 实测算力（TFLOPS） |
| :--- | :---: | :---: | :---: |
| 分组分块调度（8 行一组） | `{8, N, M/8}` | **982** | **805** |
| 朴素行主序调度 | `{N, M}` | 3,070 | 392 |

| 注意力前向（Attention Forward，$D = 128$） | 线程块顺序（Block Order） | HBM 带宽消耗（GB/s） | 实测算力（TFLOPS） |
| :--- | :---: | :---: | :---: |
| 最内层 $N$、中间 $H$、最外层 $B$ | `{N, H, B}` | **213** | **600** |
| 最内层 $B$、中间 $H$、最外层 $N$ | `{B, H, N}` | 2,390 | 494 |

**表注完整说明**：通过改变线程块调度顺序并测量实际消耗的 HBM 带宽（GB/s）与计算效率（TFLOPS）：对于矩阵乘，对比内部按 8 行线程块分组分块的优化内核与朴素行主序调度内核（HBM 流量降低超 3 倍，算力从 392 飙升至 805 TFLOPS）；对于注意力机制，对比 `{N, H, B}`（序列长度 $N$ 在最内层、头数 $H$ 在中间、批大小 $B$ 在最外层）与 `{B, H, N}`（HBM 流量骤降逾 11 倍，算力从 494 提升至 600 TFLOPS）。不同线程块顺序具有极为显著的性能影响。

---

### Slide 40 · 构建于 TK 之上的 MegaKernels：突破单层核函数边界

![Slide 40：基于 ThunderKittens 的 MegaKernels 在 H100 与 B200 上推理吞吐大幅超越 vLLM 与 SGLang](/assets/slides/lecture-075_thunderkittens/slide-40.jpg)

**构建于 TK 之上的超大核（MegaKernels built on top of TK）**

延伸至 **GPU 整卡与多卡协同**层级，将整个 LLM 的多层计算与通信融合成单一常驻超大核（MegaKernel），彻底消除层间核函数启停与全局显存同步开销。

**柱状图：Llama-1B（BF16）Batch-Size 1 解码吞吐量（Decoding Throughput，纵轴 `Fwd/s`）**

| GPU 平台 | vLLM（紫） | SGLang（橙） | **MegaKernel（青）** |
| :--- | :---: | :---: | :---: |
| **H100** | ~480 Fwd/s | ~690 Fwd/s | **~1,010 Fwd/s** |
| **B200** | ~415 Fwd/s | ~970 Fwd/s | **~1,495 Fwd/s** |

**工作作者**：Benjamin Spector\*、Jordan Juravsky\*、Stuart Sul、Owen Dugan、Dylan Lim、**Simran Arora**、Chris Ré。

---

### Slide 41 · 重申核心研究问题

![Slide 41：回顾核心研究问题——寻找最简洁且通用的 AI 内核编程抽象](/assets/slides/lecture-075_thunderkittens/slide-41.jpg)

**研究问题（Research question）**

> **我们能用多么简洁的一组编程抽象，就能为广泛的 AI 工作负载提供快速且简单的内核实现？**
> （*How concise a set of programming abstractions can we use to support fast, simple kernels for a breadth of AI workloads?*）

---

### Slide 42 · ThunderKittens 的三大设计原则总结

![Slide 42：ThunderKittens 兼具高性能与简洁性的三大核心设计洞察](/assets/slides/lecture-075_thunderkittens/slide-42.jpg)

**ThunderKittens：面向 AI 内核的 Tile 级编程（ThunderKittens: tile-based programming for AI kernels）**

左侧重现“性能 vs 简洁易用性”象限图，右侧总结 ThunderKittens 得以兼顾两者的三条根本设计原则：

- **AI 工作负载高度遵循少数固定模式**：因此 TK 只需提供**极少数量的原语**（AI workloads follow a few patterns; TK can use a small number of primitives）；
- **原语对底层硬件保持透明**：开发者能够清晰理解每条调用对应的硬件代价与映射关系（Primitives are transparent to the underlying hardware）；
- **有意识地限制原语集合**：只纳入那些**能够产出高性能的模式**，避免让抽象为低效操作买单（Set of primitives are restricted to the patterns that yield high performance）。

---

### Slide 43 · 跨硬件全栈基准：极少代码行数与显著加速比

![Slide 43：ThunderKittens 在 H100、RTX 4090 与 Apple M2 上 12 项负载的代码行数与加速比全表](/assets/slides/lecture-075_thunderkittens/slide-43.jpg)

**ThunderKittens：简单、快速且可爱的 AI 内核（ThunderKittens: simple, fast, and adorable AI kernels）**

**TK 内核仅需极少代码行数（简洁），同时运行极快（TK kernels use few lines of code (~simple) and are fast.）**

右侧展示已覆盖或适配的五大硬件生态标志：**Apple、NVIDIA、AMD、Intel、Rivos**。

| 工作负载（Workload） | TK 代码行数（LoC） | 参考实现代码行数（Reference LoC） | 加速比范围（Speed up, min–max） |
| :--- | :---: | :--- | :---: |
| **H100 Attention inference** | 217 | 2325（CUTLASS FA3） | 0.87–1.14× |
| **H100 BF16 GEMM** | 84 | 463（CUTLASS） | 0.98–2.05× |
| **H100 FP8 GEMM** | 91 | 闭源（CuBLASLt） | 0.93–1.10× |
| **H100 Convolution** | 131 | 624（CUDA FlashFFTConv） | **4.6–4.7×** |
| **H100 Based linear attention** | 282 | 89（Triton） | **3.7–14.5×** |
| **H100 Hedgehog linear attention** | 316 | 104（Triton） | **4.0–6.5×** |
| **H100 Mamba-2** | 192 | 532（Triton） | **3.0–3.7×** |
| **H100 Rotary** | 101 | 119（Triton） | **1.1–2.3×** |
| **4090 Attention ($D = 64$)** | 93 | 1262（CUTLASS FA2） | 0.96–0.98× |
| **4090 Attention ($D = 128$)** | 93 | 1262（CUTLASS FA2） | 0.89–0.95× |
| **Apple M2 Attention ($D = 64$)** | 47 | 343（Apple MLX） | **1.12–1.15×** |
| **Apple M2 GEMM** | 27 | 412（Apple MLX） | **1.04–1.12×** |

---

### Slide 44 · 开源社区、学术界与工业界影响力

![Slide 44：ThunderKittens 在开源社区、ICLR 学术界以及 Cursor、Jump Trading、Together AI 等工业界的采用情况](/assets/slides/lecture-075_thunderkittens/slide-44.jpg)

**ThunderKittens：简单、快速且可爱的 AI 内核（ThunderKittens: simple, fast, and adorable AI kernels）**

- **开源生态（Open-source）**：
  - 发布 1 年内获得 **2.6K+ GitHub Stars**；
  - 成为 **Meta 与 GPU MODE 内核竞赛**中三大首选 DSL 之一！
- **学术研究（Research）**：
  - 入选 **ICLR 2025 Spotlight**（12,000 篇投稿中位列前 **5.1%**）；
  - 被多所顶尖机构发表的论文采用：**Stanford、NVIDIA、UCSD、UT Austin、UC Berkeley、University of Italy** 等；
  - 具备向新硬件平台的快速可移植性。
- **工业落地（Industry）**：
  - 已被 **Cursor、Cruise、Jump Trading、Together AI** 等公司用于编写自定义生产级内核（底部附 **Cursor、Cruise、Meta、GPU MODE、Jump Trading、Together.ai** 标志）；
  - 过去一年间引领了一股简化硬件文档与推出更简洁 AI DSL 的生态浪潮。

---

### Slide 45 · 生态演进时间线：面向峰值性能的类 Python 抽象浪潮

![Slide 45：从 2024 年 5 月 ThunderKittens 到 TileLang、Triton Linear Layouts、Mojo 与 CUTLASS 4.0 的演进时间线](/assets/slides/lecture-075_thunderkittens/slide-45.jpg)

**面向峰值性能内核的类 Python 抽象（Python-like abstractions for peak-performance kernels）**

画面以横向时间轴串联起 2024–2025 年 Tile 级高性能内核 DSL 的集中爆发：

1. **✨ThunderKittens✨（2024 年 5 月）**
2. **TileLang（2024 年 12 月）**
3. **Triton Linear Layouts（2025 年 1 月）**（下方同步展示 **Mojo** 与 **Max Kernels Library**）
4. **Nvidia Pythonic CuTe DSL / CUTLASS 4.0（2025 年 5 月）**

**底部致谢**：*ThunderKittens 建立在众多杰出前人工作的基础之上：Triton、Halide、CUTLASS、FlashAttention……*（*ThunderKittens builds on the wonderful work of many: Triton, Halide, CUTLASS, Flash Attention…*）

---

## 第七部分：硬件偏好的模型架构——线性注意力与 BASED（ThunderKittens，Slides 46–53）

### Slide 46 · 章节切换：硬件究竟偏爱哪种模型架构？

![Slide 46：目录高亮第三部分——硬件偏爱什么样的模型架构](/assets/slides/lecture-075_thunderkittens/slide-46.jpg)

**内容概览（Overview）**

1. Introduction to AI hardware
2. ThunderKittens: Tile-based programming for AI kernels
3. **What architecture does the hardware prefer?**（本部分重点）
4. Key directions

---

### Slide 47 · 标准注意力机制的数学形式与复杂度

![Slide 47：标准 Softmax 注意力的公式与 O(Nd) 显存、O(N²d) 计算复杂度](/assets/slides/lecture-075_thunderkittens/slide-47.jpg)

**注意力机制（Attention）**

对于查询、键、值矩阵 $Q, K, V \in \mathbb{R}^{N \times d}$：

$$y_i = \sum_{j=1}^{i} \frac{e^{Q_i \cdot K_j}}{\sum_{k=1}^{i} e^{Q_i \cdot K_k}} V_j$$

（注：原幻灯片排版简写为 $y_i = \sum_i \frac{e^{Q_i \cdot K_i}}{\sum_j^i e^{Q_i \cdot K_j}} V_i$，其标准矩阵形式如下：）

$$y = \mathrm{Softmax}(QK^T)V$$

- **内存复杂度（Memory complexity）**：$O(Nd)$（KV Cache 随序列长度 $N$ 线性增长）；
- **计算复杂度（Compute complexity）**：$O(N^2 d)$（随序列长度呈二次方增长）。

---

### Slide 48 · 注意力的真实代价：KV Cache 膨胀导致推理吞吐断崖下跌

![Slide 48：Llama 3.1 8B 与 Llama 3.2 3B 峰值吞吐随 KV Cache 体积增大暴跌超百倍](/assets/slides/lecture-075_thunderkittens/slide-48.jpg)

**注意力非常昂贵（Attention is expensive）**

- 内存复杂度为 $O(Nd)$，计算复杂度为 $O(N^2 d)$。

**右侧双折线图：峰值吞吐量 vs 缓存大小（Peak throughput vs. cache size，纵轴 `Peak throughput (tokens/s)`，横轴对数刻度 `Cache Size (GB)`）**

- **上图：Llama 3.1 8B**
  - 随着 KV Cache 从 `0.07 GB` 增长至 `15.73 GB`，推理吞吐量从超 `10k tokens/s` 断崖式跌落：相对倍率依次为 **113×** → **45×** → **12×** → **4×** → **1×**。
- **下图：Llama 3.2 3B**
  - 随着 KV Cache 从 `0.06 GB` 增长至 `13.76 GB`，推理吞吐量从超 `20k tokens/s` 同样暴跌逾百倍：相对倍率依次为 **121×** → **44×** → **11×** → **3×** → **1×**。

---

### Slide 49 · 线性注意力：用特征映射近似指数核函数

![Slide 49：线性注意力使用特征映射 φ(Q)φ(K^T) 近似 exp(QK^T)](/assets/slides/lecture-075_thunderkittens/slide-49.jpg)

**线性注意力（Linear attention）**

对于 $Q, K, V \in \mathbb{R}^{N \times d}$ 以及特征映射函数 $\phi() : \mathbb{R}^{N \times d} \to \mathbb{R}^{N \times f}$：

$$y_i = \frac{\sum_{j=1}^{i} \phi(Q_i^T)\phi(K_j) V_j}{\sum_{j=1}^{i} \phi(Q_i)^T\phi(K_j)}$$

$$y = \phi(Q)\phi(K^T)V$$

- **核心思想**：使用替代的相似度核函数，使得：

$$\phi(Q)\phi(K^T) \approx \exp(QK^T)$$

---

### Slide 50 · 矩阵乘法结合律带来的复杂度分水岭

![Slide 50：线性注意力中先乘 KV 与先乘 QK 两种结合顺序的显存与计算复杂度对比](/assets/slides/lecture-075_thunderkittens/slide-50.jpg)

**线性注意力（Linear attention）**

对于 $Q, K, V \in \mathbb{R}^{N \times d}$ 和特征映射 $\phi() : \mathbb{R}^{N \times d} \to \mathbb{R}^{N \times f}$，根据矩阵乘法结合律，存在两种计算顺序：

1. **先将键与值相乘（Multiply keys and values first）**：

$$y_i = \phi(Q_i^T)\left(\sum_{j=1}^{i} \phi(K_j)V_j\right)$$

- **内存复杂度**：$O(df)$（与序列长度 $N$ 无关，实现常数级循环状态！）
- **计算复杂度**：$O(Ndf)$（随序列长度线性增长）

2. **先将查询与键相乘**（原幻灯片左侧标签误复写了 `Multiply keys and values first:`，实为先算 $QK$ 再乘 $V$）：

$$y_i = \left(\phi(Q_i^T)\phi(K_{0:i})\right) V_{0:i}$$

- **内存复杂度**：$O(Nd)$
- **计算复杂度**：$O(N^2 d)$

---

### Slide 51 · 核心权衡：如何选择特征映射函数 $\phi()$？

![Slide 51：在模型质量与硬件效率之间平衡特征映射函数 φ() 的选择](/assets/slides/lecture-075_thunderkittens/slide-51.jpg)

**线性注意力（Linear attention）**

对于 $Q, K, V \in \mathbb{R}^{N \times d}$ 与特征映射 $\phi() : \mathbb{R}^{N \times d} \to \mathbb{R}^{N \times f}$：

$$y_i = \phi(Q_i^T)\left(\sum_{j=1}^{i} \phi(K_j)V_j\right), \quad \text{Memory: } O(df), \quad \text{Compute: } O(Ndf)$$

**天平图示与核心问题**：**我们应该如何选择特征映射 $\phi()$，才能在模型质量（quality）与硬件效率（efficiency）之间取得最佳平衡？**（*How should we choose the feature map $\phi()$ to balance quality and efficiency?*）

---

### Slide 52 · 三大高效架构变体的 ThunderKittens vs Triton 性能对比

![Slide 52：Mamba-2、Based 与 Hedgehog 三类线性注意力变体在 ThunderKittens 与 Triton 下的 TFLOPs 实测对比](/assets/slides/lecture-075_thunderkittens/slide-52.jpg)

**目前存在大量线性注意力与高效模型变体。（There are *many* linear attention and efficient model variants.）**

画面并列展示三篇代表作在序列长度 `1024 / 2048 / 4096 / 8192 / 16384` 下的实测吞吐（`Speed (TFLOPs/s)`）：

1. **Dao et al., 2024 — Mamba-2（`B=16, H=32, D=64, D-State=64`）**：
   - **ThunderKittens（青）**：`128 / 134 / 138 / 139 / 140 TFLOPs/s`
   - **Mamba-2 Triton（紫）**：`34 / 44 / 41 / 40 / 40 TFLOPs/s`
2. **Arora et al., 2023 — Based Linear Attention（`B=16, H=16, D=64`）**：
   - **ThunderKittens（青）**：`~180 / 203 / 210 / 214 / 217 TFLOPs/s`
   - **FLA Triton（绿）**：`52 / 52 / 39 / 25 / 15 TFLOPs/s`
   - **PyTorch（红）**：`0.4 / 0.4 / OOM(X) / OOM(X) / OOM(X)`
3. **Zhang et al., 2024 — Hedgehog Linear Attention（`B=16, H=8, D=128`）**：
   - **ThunderKittens（青）**：`68 / 96 / 120 / 133 / 142 TFLOPs/s`
   - **FLA Triton（绿）**：`17 / 19 / 20 / 21 / 22 TFLOPs/s`
   - **PyTorch（红）**：`2.9 / 1.7 / 0.9 / OOM(X) / OOM(X)`

底部重申天平之问：**我们应如何选择特征映射 $\phi()$ 以兼顾质量与效率？**

---

### Slide 53 · BASED：面向 Hopper++ GPU 协同设计的线性注意力

![Slide 53：BASED 在使用 8 倍于 Mamba 内存状态的同时在 Hopper GPU 上取得 5 倍硬件利用率与绝对帕累托领先](/assets/slides/lecture-075_thunderkittens/slide-53.jpg)

**Based：面向 Hopper++ GPU 的高效线性注意力（Based: efficient linear attention *for Hopper++ GPUs*）**

- **Based 可以使用 Mamba 8 倍大小的循环状态内存！**（*Based can use 8x the memory of Mamba!*）
- **同时在 Hopper GPU 上以 5 倍的硬件利用率运行！**（*While running at 5x hardware utilization on Hopper GPUs!*）
- **右侧散点图**（序列长度 `4096`，批大小 `256`，纵轴 `In-context recall (Accuracy)`，横轴 `Wall-clock time (ms)`）：
  - 黑色长弧线箭头指向全图最左上方的橙色散点——**Based**：既实现了超过 `0.92` 的上下文召回准确率，又将实际墙钟耗时压缩到了比 `2^-1 ms`（0.5 ms）还短的极致区间，全面领跑 Attention、Sliding Window、Mamba、Mamba2 与 H3。

---

## 第八部分：关键方向、互联架构与贡献团队（ThunderKittens，Slides 54–58）

### Slide 54 · 章节切换：未来关键方向

![Slide 54：目录高亮第四部分——未来关键方向](/assets/slides/lecture-075_thunderkittens/slide-54.jpg)

**内容概览（Overview）**

1. Introduction to AI hardware
2. ThunderKittens: Tile-based programming for AI kernels
3. What architecture does the hardware prefer?
4. **Key directions**（本部分重点）

---

### Slide 55 · 方向一：用硬件效率视角重审模型演进

![Slide 55：Pile 10B 350M 参数模型上各架构困惑度随时间逼近 Attention 的演进图](/assets/slides/lecture-075_thunderkittens/slide-55.jpg)

**1. 理论效率 vs 硬件效率视角（1. Theoretical vs. hardware efficiency perspective）**

- **折线/散点图**（实验设置：`Pile 10B @ 350M parameters`，使用 **Eleuther AI GPT-NeoX** 训练）：
  - 纵轴为困惑度（**Perplexity**，9–13，越低越好），横轴为发表日期（2020-07 至 2024-01）；
  - 蓝色水平虚线代表标准 **Attention** 基线（Perplexity ≈ 9.45）；
  - 随时间演进，次二次模型不断逼近甚至超越该基线：**S4**（~13.1）→ **H3**（~10.4）→ **Hyena**（~10.1）→ **RWKV**（~9.8）→ **Mamba**（~9.05）→ **Based**（~9.05）。
- **底部红框核心思考**：
  - **Based 已经逼近了标准注意力的困惑度。许多模型都能帮你达到同等质量！……但真正的问题是：硬件更偏爱哪一个模型？**（*Based approaches the perplexity of attention. Many models can get you there! … But which model does the hardware prefer?*）

---

### Slide 56 · BASED 对新一代主流高效大模型的深远影响

![Slide 56：BASED 混合架构思想被 Mamba-v2、RWKV-v6、MiniMax-01、Nemotron-H、Hunyuan-T1 等广泛采纳](/assets/slides/lecture-075_thunderkittens/slide-56.jpg)

**Based 对高效模型生态的影响！（Impact of Based on efficient models!）**

画面以时间轴展示 **BASED**（将局部滑动窗口注意力与低阶泰勒展开线性注意力结合，左侧附下三角滑动窗口+全局线性状态矩阵图）如何深刻影响了此后两年的一系列工业级与开源旗舰模型：

1. **✨BASED✨（2023 年 12 月）**
2. **Mamba-v2（2024 年 6 月）**
3. **RWKV-v6（2024 年 9 月）**
4. **MiniMax / MiniMax-01（2025 年 1 月）**
5. **Nvidia Nemotron-H、Tencent Hunyuan-T1、Liger attention（2025 年 3 月）**

**底部绿色结语**：**许多广受欢迎的主流模型都采纳了来自 BASED 的方法。（Many popular models use approaches from BASED.）**

---

### Slide 57 · 方向二：多卡与机柜级通信及显存墙

![Slide 57：NVIDIA GB200 NVL72 与 AMD XGMI 的纵向扩展与横向扩展互联带宽对比](/assets/slides/lecture-075_thunderkittens/slide-57.jpg)

**通信与内存（Communication and memory）**

左侧展示 NVIDIA GB200 NVL72 整机柜实景图（来源：`https://www.nvidia.com/en-eu/data-center/gb200-nvl72/`），右侧对比两大硬件阵营的机内（Scale-up）与机间（Scale-out）互联带宽差异：

- **NVIDIA**：
  - **NVL72**（72 颗超级芯片，每颗集成 Blackwell GPU 与 Grace CPU）：机柜内单向互联速度高达 **900 GB/s**（`900 GB/s unidirectional speeds`）；
  - 跨机柜 **NVL72 A ↔ NVL72 B**：互联带宽骤降至 **100 GB/s**。
- **AMD**：
  - **XGMI** 纵向扩展（scale up）：**64 GB/s** 点对点全互联网格（point-to-point mesh）；
  - 横向扩展（scale out）：节点间（`node <-> node`）互联速度为 **50 GB/s**。

---

### Slide 58 · 团队致谢与开源代码仓库

![Slide 58：Hazy Research 核心贡献团队成员与 ThunderKittens 系列开源仓库链接](/assets/slides/lecture-075_thunderkittens/slide-58.jpg)

**核心贡献团队（斯坦福 Hazy Research，右下角附 Stanford 校徽）**：

- **Ben Spector**（TK, MegaKernels）
- **Aaryan Singhal**（TK, ThunderMittens）
- **Will Hu**（AMD TK）
- **Sabri Eyuboglu**（Based）
- **Jordan Juravsky**（MegaKernels）
- **Conner Takehana**（ThunderMittens）
- **Dan Fu**（TK）
- **Stuart Sul**（MegaKernels）
- **Dylan Lim**（MegaKernels）
- **Chris Ré**

**欢迎试用与参与贡献！（Try it out and contribute!）**

- ThunderKittens（CUDA / Hopper / Blackwell）：`https://github.com/HazyResearch/ThunderKittens`
- ThunderMittens（Apple Silicon / Metal）：`https://github.com/HazyResearch/ThunderMittens`
- ThunderKittens-HIP（AMD GPU，即将发布）：`https://github.com/HazyResearch/ThunderKittens-HIP`（Coming soon!）
