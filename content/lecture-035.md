本讲为 **GPU MODE** 系列课程第 35 讲《SGLang 性能优化（SGLang Performance Optimization）》，由 Baseten 模型性能团队软件工程师、SGLang 核心成员 Yineng Zhang 主讲。全讲共 31 页课件，围绕 SGLang 的三大底层性能优化主线展开：消除控制面气泡的 CPU 重叠调度优化、面向注意力与采样的 FlashInfer 核函数后端优化（JIT、支持分页 KV 缓存的 FlashAttention-3 与 Stream-K 调度器），以及面向低比特量化与 MoE 线性层的 TurboMind 混合精度 GEMM 优化。

## 1. SGLang 概览、团队与演进里程碑

### Slide 01 · 封面：SGLang 性能优化

![Slide 01：SGLang 性能优化封面](/assets/slides/lecture-035/slide-01.jpg)

- **报告标题**：SGLang Performance Optimization（SGLang 性能优化）
- **主讲人**：Yineng Zhang @ Baseten

---

### Slide 02 · 关于 SGLang

![Slide 02：关于 SGLang](/assets/slides/lecture-035/slide-02.jpg)

**项目简介**

- **GitHub 仓库卡片（`sgl-project/sglang`）**：SGLang 是一个面向大语言模型（LLM）与视觉语言模型（VLM）的高速推理服务框架。页面快照显示项目当时已累计 148 位贡献者、78 个 Issues、83 个 Discussions、6k Stars 与 488 个 Forks。
- SGLang 是由 **LMSYS Org** 孵化的大语言模型推理引擎，系统同时包含**前端**（frontend）与**后端**（backend）两大组件。其后端功能对标 TensorRT-LLM 与 vLLM；在完全开源的 LLM 推理引擎中，SGLang 当时取得了 **SOTA 性能**。
- 与此同时，SGLang 凭借**轻量且高度可定制的架构设计**，已吸引众多大型科技公司与创业公司采用。

---

### Slide 03 · 关于 SGLang 团队

![Slide 03：关于 SGLang 团队](/assets/slides/lecture-035/slide-03.jpg)

- **团队负责人**：SGLang 团队由 **Lianmin Zheng** 与 **Ying Sheng** 领导。
- **核心团队成员（Core Team Members）**：Lianmin Zheng（Creator）、Ying Sheng（Creator）、Liangsheng Yin（Creator）、Yineng Zhang、Byron Hsu、Ke Bao、Chenyang Zhao。
- **社区贡献者（Contributors）**：超过 100 名（页面嵌入的 GitHub 贡献者组件显示共 148 位贡献者）。
- **特别致谢（Special Acknowledgment）**：Zihao Ye（FlashInfer）、Henry Xiao（AMD）、Li Zhang（LMDeploy）、Han Lyu（LMDeploy）、Jerry Zhang（TorchAO）、Mark Saroufim（TorchAO）。

---

### Slide 04 · 讲者介绍

![Slide 04：讲者介绍](/assets/slides/lecture-035/slide-04.jpg)

**Yineng Zhang**

**工作与开源经历（Experience）**

- `2024.09 – 至今`：Baseten 模型性能团队（Model Performance Team）软件工程师，负责 LLM 推理优化（技术博客：`https://www.baseten.co/blog/`）。
- `2024.07 – 至今`：SGLang 核心团队及 LMSYS Org 成员。
- `2021.08 – 2024.07`：美团机器学习引擎组（Machine Learning Engine Group）软件工程师，负责搜索推荐场景的 CTR 预估引擎与 LLM 推理引擎。
- `2020.06 – 2021.08`：百度语音技术部（Baidu Speech）软件工程师。

**联系方式**

- **Email**：`me@zhyncs.com`
- **GitHub**：`https://github.com/zhyncs`
- **LinkedIn**：`https://linkedin.com/in/zhyncs`
- **Twitter / X**：`https://x.com/zhyncs42`

---

### Slide 05 · SGLang 演进里程碑

![Slide 05：SGLang 演进里程碑](/assets/slides/lecture-035/slide-05.jpg)

**SGLang 关键里程碑（SGLang Milestone）**

- **2023 年 8 月 – 12 月**：初始动机——提出“面向 LLM 编程（programming LLM）”范式，论文详见 `https://arxiv.org/abs/2312.07104`。
- **2024 年 1 月**：业内首个支持 LLM 前缀缓存（LLM Prefix Cache / RadixAttention）的推理框架，博客详见 `https://lmsys.org/blog/2024-01-17-sglang/`。
- **2024 年 2 月**：业内首个支持高效 LLM 受限解码（LLM Constrained Decoding / Compressed FSM）的推理框架，博客详见 `https://lmsys.org/blog/2024-02-05-compressed-fsm/`。
- **2024 年 7 月**：演进为功能完备且性能表现突出的 LLM 推理引擎（Llama 3 深度优化），博客详见 `https://lmsys.org/blog/2024-07-25-sglang-llama3/`。
- **2024 年 9 月**：发布 SGLang v0.3，持续推进功能增强与性能优化，博客详见 `https://lmsys.org/blog/2024-09-04-sglang-v0-3/`。
- **即将发布（Coming Soon）**：**SGLang v0.4**，聚焦更高的性能与系统稳定性。

---

### Slide 06 · 性能优化议程

![Slide 06：SGLang 性能优化议程](/assets/slides/lecture-035/slide-06.jpg)

**SGLang 性能优化议程（SGLang Performance Optimization Agenda）**

本讲从控制面调度、注意力及基础算子后端、量化与 MoE 矩阵乘三个层次展开：

1. **CPU 重叠调度优化（CPU Overlap Optimization）**
2. **FlashInfer 优化（FlashInfer Optimization）**
3. **TurboMind GEMM 优化（TurboMind GEMM Optimization）**

---

## 2. CPU 重叠调度优化（CPU Overlap Optimization）

### Slide 07 · 专题引出：CPU 重叠调度优化

![Slide 07：CPU 重叠调度优化专题封面](/assets/slides/lecture-035/slide-07.jpg)

**SGLang 性能优化：CPU 重叠调度优化（CPU Overlap Optimization）**

- 这项改进最大限度降低了 SGLang 既有实现中的 CPU 调度开销，并已在最新版本中提供支持。

---

### Slide 08 · CPU 调度开销隐藏与实测拆解

![Slide 08：CPU 调度开销隐藏与 Llama 1.3B 耗时拆解](/assets/slides/lecture-035/slide-08.jpg)

**CPU 开销隐藏（CPU overhead hiding）**

- **核心结论**：一个未经调度优化的推理引擎，可能将超过 **50%** 的执行时间浪费在 CPU 调度上。
- **数据来源**：`https://mlsys.wuklab.io/posts/scheduling_overhead/`

**左侧柱状图解读：运行 Llama 1.3B 的耗时拆解（Cost breakdown of running Llama 1.3B）**

图表以堆叠柱状图对比了 **vLLM v0.5.4** 与 **SGLang v0.2.13** 的单步时间组成（蓝色为 `GPU Computation`，橙色为 `CPU Overhead`，纵轴范围 `0–40` ms）：

| 推理引擎版本 | GPU 计算耗时（蓝色） | CPU 调度开销（橙色） | 总耗时 | CPU 开销占比 |
| :--- | :---: | :---: | :---: | :---: |
| **vLLM v0.5.4** | $\approx 16\text{ ms}$ | $\approx 16\text{ ms}$ | $\approx 32\text{ ms}$ | $\approx 50\%$ |
| **SGLang v0.2.13** | $\approx 16\text{ ms}$ | $\approx 1\text{ ms}$ | $\approx 17\text{ ms}$ | $\approx 6\%$ |

两款引擎在 GPU 实际计算耗时上几乎一致（约 $16\text{ ms}$），差异几乎全部来自 CPU 调度开销；当模型尺寸较小或步长较短时，CPU 控制面延迟会直接把端到端吞吐砍半。

---

### Slide 09 · CPU 调度开销来源与阻塞式主循环

![Slide 09：CPU 调度开销时间线与阻塞式主循环伪代码](/assets/slides/lecture-035/slide-09.jpg)

**CPU 开销（CPU overhead）**

**顶部时间线示意图**

CPU 与 GPU 按严格串行方式交替运行：CPU 运行 `Scheduler` 期间 GPU 完全空闲等待；GPU 运行 `Model Worker` 期间 CPU 处于阻塞状态，无法提前准备下一批请求，因此在每个迭代步之间都会出现明显的 GPU 气泡（Bubble）：

```text
CPU: [ Scheduler ]              [ Scheduler ]              [ Scheduler ]
GPU:              [Model Worker]             [Model Worker]             [Model Worker]
```

**CPU 调度器的五项职责（Jobs of the CPU scheduler）**

- 接收来自用户的输入消息（Receives input messages from the user）
- 处理来自模型工作进程（Model Worker）的执行结果（Processes results from the model worker）
- 检查请求停止条件（Checks the stop conditions）
- 执行前缀匹配与请求重排（Runs prefix matching and request reorder）
- 为下一个批次分配显存（Allocates memory for the next batch）

**伪代码：每一行均为同步阻塞调用（Pseudo code — every line is blocking）**

```python
while True:
    recv_reqs = recv_requests()
    process_input_requests(recv_reqs)
    batch = get_next_batch_to_run()
    result = run_batch(batch)
    process_batch_result(batch , result)
```

---

### Slide 10 · 重叠调度器执行时间线对比

![Slide 10：阻塞式调度器与重叠调度器时间线对比](/assets/slides/lecture-035/slide-10.jpg)

**重叠调度器（Overlapped scheduler）**

图示上下对比了**阻塞式调度器**（Blocking Scheduler）与**重叠调度器**（Overlapped Scheduler）在连续三个推理步上的 CPU/GPU 排布：

```text
Blocking Scheduler:
CPU: [ Scheduler ]              [ Scheduler ]              [ Scheduler ]
GPU:              [Model Worker]             [Model Worker]             [Model Worker]

Overlapped Scheduler:
CPU: [ Scheduler ]    [ Scheduler ]    [ Scheduler ]
GPU:              [Model Worker][Model Worker][Model Worker]
```

- 在 **Blocking Scheduler** 中，第 $t+1$ 步的 `Scheduler` 必须等待第 $t$ 步的 `Model Worker` 完全结束后才启动，导致 GPU 存在大段空闲间隙。
- 在 **Overlapped Scheduler** 中，除首个启动步骤外，下一轮 CPU 调度工作与当前轮 GPU `Model Worker` 执行并行重叠。只要单步 CPU 调度耗时短于 GPU 计算耗时，GPU 就能背靠背无缝连续执行，将 CPU 控制面开销完全隐藏。

---

### Slide 11 · SGLang 中的双调度循环实现

![Slide 11：SGLang 中普通版与重叠版调度循环代码对比](/assets/slides/lecture-035/slide-11.jpg)

**SGLang 中的实现（Implementation in the SGLang）**

- SGLang 实现了两套调度主循环（对应 GitHub PR `#1738`、`#1677`、`#1687`），两套循环复用了几乎全部其余底层函数。
- 用户可以通过命令行参数 `--enable-overlap` 开启重叠调度版本。

**普通版本（Normal version）**

```python
while True:
    recv_reqs = recv_requests()
    process_input_requests(recv_reqs)
    batch = get_next_batch_to_run()
    result = run_batch(batch)
    process_batch_result(batch , result)
```

**重叠版本（Overlap version）**

```python
last_batch = None
while True:
    recv_reqs = recv_requests()
    process_input_requests(recv_reqs)
    batch = get_next_batch_to_run()
    result = run_batch(batch)
    result_queue.put((batch, result))
    if last_batch is not None:
        tmp_batch, tmp_result = result_queue.get()
        process_batch_result(tmp_batch, tmp_result)
    last_batch = batch.copy()
```

可以看到，重叠版本在发射当前 `batch` 并将 `(batch, result)` 压入 `result_queue` 后，立即取出并处理**上一轮**（`last_batch`）的结果，使当前轮 GPU 执行与上一轮后处理及下一轮调度形成流水线错拍。

---

### Slide 12 · 三大关键实现挑战

![Slide 12：重叠调度器的三大关键实现挑战](/assets/slides/lecture-035/slide-12.jpg)

**关键实现挑战（Key implementation challenges）**

落地重叠调度器必须正面解决三个核心工程问题：

- 如何消除相邻迭代步之间的数据与控制依赖？（How to resolve the dependency?）
- 如何在重叠版本与非重叠版本之间尽可能多地共享代码？（How to share as much code as possible for overlap and non-overlap version?）
- 如何绕过 Python 全局解释器锁（GIL）的限制？（How to workaround Python GIL?）

---

### Slide 13 · 挑战一：延迟停止条件检查以打破步间依赖

![Slide 13：通过延迟停止条件检查打破步间依赖](/assets/slides/lecture-035/slide-13.jpg)

**消除步间依赖（Resolve the dependency）**

- **核心思路：延迟完成条件检查（Idea: delay the finish condition check）**
- 调度器可以直接假设当前请求尚未结束，立即将其编排进下一个解码批次（decoding batch）并下发执行。
- 通过这种方式打破步间依赖的代价仅仅是“在请求实际结束时多解码 1 个无用 token”，而这部分开销微乎其微（negligible）。

---

### Slide 14 · 挑战二：引入 Future Tokens 实现代码复用

![Slide 14：通过 Future Tokens 张量类型复用调度代码](/assets/slides/lecture-035/slide-14.jpg)

**在重叠与非重叠版本间复用代码（Reuse code between overlap and non-overlapped versions）**

- **核心思路：引入一种新的张量类型“Future tokens”（Idea: introduce a new tensor type "Future tokens"）**

**左侧图示说明（箭头指向右侧代码中的 `result = run_batch(batch)`）**

- 模型工作进程（Model Worker）返回一个代表下一批 token ID 的 Future 对象，从而让 `run_batch` 调用变为**非阻塞（non-blocking）**。
- 调度器中的绝大多数操作只需要知道 token 张量的**形状（shape）**，并不需要其真实的数值（real values），因此可以直接对 Future 对象进行操作而无需等待 GPU 计算出具体 token ID。

**右侧对应主循环代码**

```python
last_batch = None
while True:
    recv_reqs = recv_requests()
    process_input_requests(recv_reqs)
    batch = get_next_batch_to_run()
    result = run_batch(batch)
    result_queue.put((batch, result))
    if last_batch is not None:
        tmp_batch, tmp_result = result_queue.get()
        process_batch_result(tmp_batch, tmp_result)
    last_batch = batch.copy()
```

---

### Slide 15 · 挑战三：绕过 Python GIL（进行中）

![Slide 15：绕过 Python GIL 的探索与当前进展](/assets/slides/lecture-035/slide-15.jpg)

**绕过 Python GIL（Workaround Python GIL — Work in progress）**

- **思路 1（Idea 1）**：尝试可以移除 GIL 的 **Python 3.13**（自由线程模式）。
- **思路 2（Idea 2）**：采用**多进程**（multiple processes）架构，但前提是必须将进程间序列化开销压到极低。
- **当前进展（Current progress）**：目前仍保持**单线程**实现，但充分利用 **CUDA Graph 发射（launch）之后的空闲 CPU 周期**来执行下一轮调度逻辑（因为单次 CUDA Graph Launch 耗时极短，CPU 会立即从发射调用中返回，在 GPU 执行图内算子期间完成调度准备）。

---

### Slide 16 · CPU 重叠调度后续规划与 v0.4 预期收益

![Slide 16：CPU 重叠调度下一步工作与 SGLang v0.4 性能预期](/assets/slides/lecture-035/slide-16.jpg)

**下一步计划（Next steps）**

- 尝试无 GIL 的 Python 3.13。
- 实现多进程版本调度器。
- 尝试性能更高的 HTTP 服务器前端。
- **性能预期**：预计在下一个版本 **SGLang v0.4** 中，所有工作负载都将获得约 **10%–20%** 的基础性能提升。
- 覆盖各类场景的详细基准测试结果将随 SGLang v0.4 正式发布一并公开。

---

## 3. FlashInfer 核函数后端优化（FlashInfer Optimization）

### Slide 17 · 专题引出：FlashInfer 优化

![Slide 17：FlashInfer 优化专题封面](/assets/slides/lecture-035/slide-17.jpg)

**SGLang 性能优化：FlashInfer 优化（FlashInfer Optimization）**

- 自 **v0.2** 起，SGLang 已将 **FlashInfer** 集成为默认后端。
- 本节重点介绍 FlashInfer 即将推出的若干核心底层优化。
- SGLang 已提前完成集成适配与性能基准测试，并计划在即将发布的新版本中正式上线。

---

### Slide 18 · 关于 FlashInfer

![Slide 18：关于 FlashInfer 核函数库](/assets/slides/lecture-035/slide-18.jpg)

**项目简介（About FlashInfer）**

- **FlashInfer** 是一个面向大语言模型（LLM）的高性能 GPU 核函数库，提供 FlashAttention、SparseAttention、PageAttention、Sampling 等算子的高效实现。FlashInfer 专注于 LLM 服务与推理场景，并在多种负载下交付 SOTA 性能。
- **GitHub 仓库卡片（`flashinfer-ai/flashinfer`）**：标语为 *FlashInfer: Kernel Library for LLM Serving*；页面快照显示当时拥有 45 位贡献者、39 个 Issues、3 个 Discussions、1k Stars 与 128 个 Forks。
- **SGLang 集成范围**：SGLang 已集成 FlashInfer 的 **Attention**（注意力）、**Sampling**（采样）、**Norm**（归一化）与 **Activation**（激活）四大类核函数。
- **后续分享预告**：FlashInfer 作者 **Zihao Ye** 预计于 2025 年 1 月在 GPU MODE 带来 FlashInfer 专场技术报告。

---

### Slide 19 · JIT 编译器与支持分页 KV 缓存的 FlashAttention-3

![Slide 19：FlashInfer JIT 编译器与 Paged KV 版 FlashAttention-3](/assets/slides/lecture-035/slide-19.jpg)

**JIT 编译器（JIT）**

- 设计灵感源自 PyTorch 的 **FlexAttention**。
- FlashInfer 设计了可定制的 CUDA 核函数模板以及配套的 **JIT（即时编译）编译器**：以注意力变体规格（attention variant specification）作为输入，动态生成经过高度优化的核函数代码（如 CUDA 或 CUTLASS 代码）。
- **主分支在保留 AOT（预先编译）的同时已支持 JIT，尚未正式发布新版本。**

**FlashAttention-3（FlashAttention 3）**

- 在原版 **FlashAttention-3**（`original FlashAttention 3`）优化的基础上，**FlashInfer 新增了对分页 KV 缓存（paged KV cache）的支持**——这是原版实现中所缺失的关键推理特性。
- **该部分实现已经完成，目前尚未公开，预计将在近期合入落地。**

---

### Slide 20 · Stream-K 负载均衡调度器

![Slide 20：FlashInfer Stream-K 调度器架构与原理](/assets/slides/lecture-035/slide-20.jpg)

**Stream-K 调度器（Stream K Scheduler）**

**右侧原理说明**

- 灵感源自 **Stream K** 算法，核心目标是通过将计算负载均匀分布到所有 SM（流式多处理器）上，最大限度减少 SM 的空闲时间。
- 算法以每个请求的 Query/Output 维度和 Key/Value 维度的序列长度信息作为输入，输出两份映射：
  1. 工作块（work）到各线程块（CTA）的调度映射；
  2. 部分输出（partial outputs）到最终输出（final outputs）的归约索引映射。
- **该实现已经完成，预计将在近期合入落地**；在输入长度分布方差更大、负载更加不均衡的场景下，该优化带来的收益越显著。

**左侧架构图详细解析（Runtime Scheduler）**

图中展示了包含 3 个不等长请求（Request 0、Request 1、Request 2）的典型批次调度全流程：

1. **输入（Input）**：每个请求的 Query/KV 长度，以及 Query 瓦片大小（Query tile size）。在纵轴为 $Q/O$、横轴为 $K/V$ 的二维任务网格中：
   - `Request 0` 包含 2 个 Q-Tile（中等偏长 KV）：切分为 `work 0`（第 1 行），以及第 2 行的 `work 1` 和尾部小块 `2`。
   - `Request 1` 包含 2 个 Q-Tile（短 KV）：分别构成 `work 3` 与 `work 4`。
   - `Request 2` 包含 1 个 Q-Tile（超长 KV）：沿 K/V 维度均分为 `work 5` 与 `work 6`。
2. **派发至 CTA 工作队列（Dispatch work tile to CTAs → CTA Work Queue）**：运行时调度器将工作块均衡打包到 5 个 CTA 中，使每个 CTA 的总 KV 计算量几乎相等：
   - `CTA 0`：`work 5`
   - `CTA 1`：`work 6` + `2`
   - `CTA 2`：`work 0`
   - `CTA 3`：`work 1`
   - `CTA 4`：`work 4` + `work 3`
3. **归约映射（Reduction Map）**：记录哪些部分结果需要合并为同一个最终输出：
   - `0 <- [0]`，`1 <- [1, 2]`，`2 <- [3]`，`3 <- [4]`，`4 <- [5, 6]`
4. **两阶段内核执行流水线**：
   - `Attention Kernel` 按 `CTA Work Queue` 并行计算，为每个工作瓦片输出部分结果（Partial output for each work tile，即局部输出与 log-sum-exp 状态 $(O'_i, \text{LSE}'_i)$）；
   - `Contraction Kernel` 依据 `Reduction Map` 将跨工作块切分的同一输出瓦片进行在线 Softmax 归约，产出全部最终输出（Final Outputs，即 $(O_0, \text{LSE}_0)$ 至 $(O_4, \text{LSE}_4)$）。

---

### Slide 21 · 基准测试结果（对比 SGLang Triton）

![Slide 21：FlashInfer v0.2 对比 SGLang Triton 的 TTFT 与 ITL 基准测试](/assets/slides/lecture-035/slide-21.jpg)

**基准测试结果：对比 SGLang Triton（Benchmark Results vs SGLang Triton）**

页面左右两组柱状图分别展示了 **ShareGPT** 与 **Random（图中横轴标为 Variable）** 两种负载下，**SGLang (Triton)**（浅蓝色实心柱）与 **SGLang (FlashInfer v0.2)**（深蓝色斜纹柱）在 **首 Token 延迟（TTFT）** 与 **Token 间延迟（ITL）** 上的实测表现。

**左图：ShareGPT 与 Random（Variable）场景下的 TTFT（Time-To-First-Token，单位 ms，越低越好）**

| 模型与硬件配置 | 工作负载 | SGLang (Triton) | SGLang (FlashInfer v0.2) | 延迟降幅 / 加速比 |
| :--- | :--- | :---: | :---: | :---: |
| **Llama 3.1 8B Instruct (`1×H100`)** | ShareGPT | `49.2 ms` | **`38.8 ms`** | `-21.1%`（$1.27\times$） |
| **Llama 3.1 8B Instruct (`1×H100`)** | Variable | `61.8 ms` | **`53.2 ms`** | `-13.9%`（$1.16\times$） |
| **Llama 3.1 70B Instruct (`4×H100`)** | ShareGPT | `141.2 ms` | **`115.6 ms`** | `-18.1%`（$1.22\times$） |
| **Llama 3.1 70B Instruct (`4×H100`)** | Variable | `165.2 ms` | **`157.8 ms`** | `-4.5%`（$1.05\times$） |

**右图：ShareGPT 与 Random（Variable）场景下的 ITL（Inter-Token Latency，单位 ms，越低越好）**

| 模型与硬件配置 | 工作负载 | SGLang (Triton) | SGLang (FlashInfer v0.2) | 延迟降幅 / 加速比 |
| :--- | :--- | :---: | :---: | :---: |
| **Llama 3.1 8B Instruct (`1×H100`)** | ShareGPT | `21.7 ms` | **`13.5 ms`** | `-37.8%`（$1.61\times$） |
| **Llama 3.1 8B Instruct (`1×H100`)** | Variable | `29.6 ms` | **`9.1 ms`** | **`-69.3%`（$3.25\times$）** |
| **Llama 3.1 70B Instruct (`4×H100`)** | ShareGPT | `48.3 ms` | **`24.0 ms`** | **`-50.3%`（$2.01\times$）** |
| **Llama 3.1 70B Instruct (`4×H100`)** | Variable | `30.7 ms` | **`21.8 ms`** | `-29.0%`（$1.41\times$） |

**底部说明**

- 讲者的工作主要聚焦于将即将发布的 **FlashInfer v0.2** 集成至 SGLang 并开展功能验证与性能基准测试。
- 欢迎加入 FlashInfer Slack 频道 `https://t.ly/tDs7r`，与 FlashInfer 作者 **Zihao Ye** 进行深入技术讨论。

---

## 4. TurboMind GEMM 优化（TurboMind GEMM Optimization）

### Slide 22 · 专题引出：TurboMind GEMM 优化

![Slide 22：TurboMind GEMM 优化专题封面](/assets/slides/lecture-035/slide-22.jpg)

**SGLang 性能优化：TurboMind GEMM 优化（TurboMind GEMM Optimization）**

- SGLang 计划集成 **TurboMind**，以全面提升现有量化（quantization）与混合专家模型（MoE）的计算性能。

---

### Slide 23 · 关于 TurboMind 与 LMDeploy

![Slide 23：关于 TurboMind 与 LMDeploy](/assets/slides/lecture-035/slide-23.jpg)

**项目背景（About TurboMind）**

- **LMDeploy** 是由**上海人工智能实验室**（Shanghai AI Lab）开发的 LLM 压缩、部署与推理服务工具包。
- 其 2023 年 7 月的初始版本基于魔改版 FasterTransformer 构建；在后续迭代中，团队对 Attention 与请求调度进行了彻底重写，大幅提升了推理性能。
- **TurboMind** 原本是 LMDeploy 内部专用的 GEMM 优化组件，现已抽离并独立开源，核心聚焦于加速线性层运算，包括低比特量化（quantization）与 MoE 算子。
- **GitHub 仓库卡片（`InternLM/turbomind`）**：页面快照显示为刚独立开源的新仓库（1 位贡献者、2 个 Used by、17 Stars、1 Fork）。

---

### Slide 24 · Tensor Core 时代的 GEMM 操作数与位宽失配

![Slide 24：Tensor Core 时代的 GEMM 权重数据流水线与位宽失配问题](/assets/slides/lecture-035/slide-24.jpg)

**Tensor Core 时代的 GEMM 操作数（GEMM operands in the tensor core era）**

**顶部流程图：权重操作数的标准数据流水线（Data pipeline for weight operand — Standard "GEMM"）**

```text
[ GMEM FP16 ] --(load)--> [ SMEM ] --(LDSM)--> [ RMEM fragments ] --> [ consumed by MMA ]
```

在标准 Tensor Core GEMM 中，操作数加载经历三个步骤：

1. 将操作数从全局显存加载到共享内存（`GMEM -> SMEM`）。
2. 将矩阵片段（matrix fragments）从共享内存加载到寄存器（`SMEM -> RMEM`）。
3. 将寄存器中的矩阵片段送入 Tensor Core 的 `MMA` 指令进行矩阵乘加计算。

**核心痛点**

- 第 2 步依赖 `LDSM`（`ldmatrix`）等硬件指令，将共享内存中的行主序或列主序（col/row-major）布局高效地转换为 `MMA` 指令所需的寄存器片段布局。
- 然而，当操作数的存储位宽与 Tensor Core 的输入位宽不一致时（例如权重为 **INT4 / INT8** 而 Tensor Core 输入为 **FP16**），直接加载出来的数据会出现**错位（misaligned）**，因为 `LDSM` 硬件指令原本并非为这类跨位宽映射而设计。

---

### Slide 25 · 权重打包策略：复用 LDSM 硬件指令

![Slide 25：基于 LDSM 复用的离线权重打包与混合精度 GEMM 流水线](/assets/slides/lecture-035/slide-25.jpg)

**权重打包（Packing the weights）**

**顶部三行对比流程图（Data pipeline for weight operand）**

图中左侧双向弧线标明 **Standard "GEMM"** 与 **Mixed-precision GEMM** 共享同一套主循环结构（`Same mainloop`），而顶部灰色方框 `Same code` 框住了前两行的 `GMEM -> load -> SMEM -> LDSM -> RMEM fragments` 阶段，直观展示“离线打包直接复用标准 GEMM 数据加载代码”的精妙设计：

```text
1. Standard "GEMM":
                                +---------------------- Same code -----------------------+
                                | [GMEM FP16] --load--> [SMEM] --LDSM--> [RMEM fragments] | --> [consumed by MMA]
                                +--------------------------------------------------------+

2. Weight packing:
                                +---------------------- Same code -----------------------+
   [GMEM INT4] --extend-->      | [GMEM INT16] --load--> [SMEM] --LDSM--> [RMEM fragments] |
                                +--------------------------------------------------------+
                                                                   |--pack--> [INT4 packed (RMEM)] --store--> [INT4 packed (GMEM)]

3. Mixed-precision GEMM:
   [INT4 packed (GMEM)] --load--> [SMEM] --LDS--> [RMEM INT4] --(I2F + scale)--> [RMEM FP16] --> [consumed by MMA]
```

**核心思想与四个步骤**

与其为了迎合特定 Tensor Core 指令而手工设计复杂的量化权重布局，不如直接复用硬件厂商提供的原生指令（如 `LDSM`）：

1. 将 4-bit 权重按位扩展（bit-extend）为 16-bit。
2. 使用与“标准”GEMM 完全相同的数据搬运流水线（`GMEM -> SMEM -> LDSM -> RMEM`）加载权重片段。
3. 在寄存器内将 16-bit 数据反扩展回 4-bit（并附加必要的顺序重排，with additional reordering）。
4. 每个 Warp 将打包好的紧凑片段写回全局显存（GMEM）。

在线执行混合精度 GEMM 时，只需用普通 `LDS` 指令从共享内存读出已对齐布局的 `INT4` 片段到寄存器，就地完成 `I2F`（整数转浮点）与 `scale` 反量化得到 `RMEM FP16`，即可直接送入 `MMA` 指令消费。

---

### Slide 26 · mma.m16n8k16 操作数 A 的打包示例

![Slide 26：mma.m16n8k16 操作数 A 的二维瓦片打包示意图](/assets/slides/lecture-035/slide-26.jpg)

**`mma.m16n8k16` 指令的操作数 A（Operand A of mma.m16n8k16）**

- 以一个 $32 \times 32$ 矩阵为例，它可以被视为 $2 \times 2$ 个大小为 $16 \times 16$ 的跨步切片（strided slices）。
- 每个 $16 \times 16$ 跨步瓦片经过打包后，会重排为一个内存连续的 $32 \times 8$ 瓦片（恰好对应 1 个 Warp 内的 32 个线程，每个线程连续持有 8 个元素）。
- 打包后的二维逻辑形状为：

$$(2,\; 2 \times 32 \times 8) = (2,\; 512)$$

- 将原始矩阵坐标 $(m, n)$ 映射到打包后形状的坐标变换为：

$$(m,\; n) \;\longmapsto\; \left(\frac{m}{16},\; n \times 16\right)$$

**底部几何变换图示**

- 左侧为标注 `(32, 32)` 的 $2 \times 2$ 彩色块网格，左上蓝、右上绿、左下黄、右下粉，每个子块标注 `(16, 16)`；
- 经箭头映射为右侧标注 `(2, 2*32*8)` 的扁平两行连续条带：第 0 行依次排列蓝色与绿色的 `32*8` 连续块，第 1 行依次排列黄色与粉色的 `32*8` 连续块。

---

### Slide 27 · 权重打包方案的核心优势

![Slide 27：TurboMind 权重打包方案的六大优势](/assets/slides/lecture-035/slide-27.jpg)

**方案优势（Advantages）**

- 保存下来的权重布局直接映射到 Tensor Core 指令所需的片段排布。
- 可以直接朴素加载（naively loaded），天然无共享内存 Bank 冲突（without bank-conflicts）。
- 无需 Swizzling 地址变换，显著降低寄存器文件压力（lower pressure on register file）。
- 可适配任意 `MMA` 指令所需的布局——甚至包括文档未明确定义的（undefined）内部布局。
- 可适配任意 2 的幂次位宽（power-of-2 bit-width，如 2-bit、4-bit、8-bit）。
- 单次打包的矩阵片段数量可灵活配置（configurable）。

---

### Slide 28 · FP16×INT4 混合精度 GEMM 跨架构性能对比

![Slide 28：五款 GPU 上 FP16×INT4 对比 FP16×FP16 cublasGemmEx 性能曲线](/assets/slides/lecture-035/slide-28.jpg)

**测试基准与核心结论（左侧文案）**

- **对比设置**：**FP16 × INT4** 非对称量化（`group_size = 128`，计入 scale 与 zero-point 后的实际等效位宽为 **4.25 bits**）对比 **FP16 × FP16 `cublasGemmEx`**；结果取自 8 个 7B 至 72B 大语言模型中共 **32 种真实权重形状的平均值**。
- **A100、RTX 4090**：在所有测试 Batch Size 下均**从未慢于 FP16×FP16**。
- **V100、RTX 2080**：在合理的解码 Batch Size 范围内明显胜出，且在合理的 Prefill 序列长度范围内快于“先反量化再执行 FP16×FP16”的回退方案（dequant+FP16xFP16 fallback）。
- **H100**：面向 Hopper 架构的 **TMA + WGMMA** 专项优化正在开发中（on the way）。

**右侧双纵轴曲线图详细解读**

横轴为 `batch size`（离散刻度：`8, 16, 32, 48, 64, 96, 128, 192, 256, 512, 4096, 8192`）；左纵轴为相对 `cublasGemmEx` 的加速比（实线带圆点，范围 `0.5–3.75`）；右纵轴为绝对算力 `TFLOPS`（半透明浅色曲线，范围 `0–400+`）。五款 GPU 的关键读数汇总如下：

| GPU 型号（曲线颜色） | 小批次 Decode（`BS = 8–16`） | 中等批次（`BS = 64`） | 拐点区间（`BS = 128–256`） | 大批次 Prefill（`BS = 512–8192`） | 右轴峰值算力（TFLOPS） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RTX 4090（绿）** | $3.43\times \to 3.47\times$ | $3.03\times$ | $1.81\times \to 1.18\times$ | $1.11\times \to 1.03\times$ | $\approx 170$ |
| **A100（红）** | $3.04\times \to 3.01\times$ | $1.90\times$ | $1.41\times \to 1.13\times$ | $1.08\times \to 1.03\times$ | $\approx 250$ |
| **V100（橙）** | $3.61\times \to 3.31\times$ | $2.34\times$ | $1.55\times \to 0.94\times$ | $0.86\times \to 0.86\times$ | $\approx 70$ |
| **RTX 2080（紫）** | $3.73\times \to 3.67\times$ | $1.22\times$ | $1.16\times \to 1.11\times$ | $1.00\times \to 0.98\times$ | $\approx 40$ |
| **H100（蓝）** | $2.52\times \to 2.50\times$ | $1.69\times$ | $1.18\times \to 0.84\times$ | $0.71\times \to 0.63\times$ | $\approx 400$ |

曲线规律清晰呈现了带宽受限向计算受限的过渡：在 `BS = 8–64` 的内存带宽受限解码区间，W4A16 凭借近 $4\times$ 权重显存流量压缩获得 $1.7\times–3.7\times$ 加速；进入计算受限的大批次区间后，A100 与 RTX 4090 仍稳守 $\ge 1.03\times$ 优势，而 H100 受限于尚未启用 TMA+WGMMA，大批次相对速度降至 $0.63\times–0.71\times$，这正是后续 Hopper 专项优化的重点。

---

## 5. 社区生态、资源与 Q&A

### Slide 29 · 社区用户与贡献机构

![Slide 29：SGLang 社区用户与贡献机构标志墙](/assets/slides/lecture-035/slide-29.jpg)

**社区用户与贡献机构（Community users and contributors）**

课件以三行 Logo 墙展示了采用或参与共建 SGLang 生态的 13 家机构与团队：

- **第一行**：xAI、AMD、PyTorch、NVIDIA
- **第二行**：Databricks、RunPod、ByteDance（字节跳动）、LinkedIn
- **第三行**：DeepSeek、Hyperbolic、Etched、面壁智能（ModelBest）、Jam & Tea Studios

---

### Slide 30 · 社区资源与 2024 Q4 开发路线图

![Slide 30：SGLang 社区交流频道、文档与 2024 Q4 路线图](/assets/slides/lecture-035/slide-30.jpg)

**补充信息（One More Thing）**

- **SGLang Slack 频道**：`https://t.ly/AqR62`（**欢迎加入频道进行深入技术讨论**）
- **双周开发者会议（Bi-Weekly Development Meeting）**：`https://t.ly/8YKlf`
- **官方文档（Documentation）**：`https://sgl-project.github.io/`（支持 Jupyter Notebook）
- **学习资料（Learning Materials）**：`https://github.com/sgl-project/sgl-learning-materials/`
- **2024 Q4 开发路线图（2024 Q4 Development Roadmap）**：`https://github.com/sgl-project/sglang/issues/1487`
  - 核心亮点：推测解码（Speculative Decoding）、长上下文优化（Long Context Optimization）、Prefill 与 Decoding 分离部署（Disaggregated Prefill and Decoding）等。

---

### Slide 31 · 问答环节（Q&A）

![Slide 31：问答环节（Q&A）](/assets/slides/lecture-035/slide-31.jpg)

- **Q&A**：现场问答与技术交流环节。
