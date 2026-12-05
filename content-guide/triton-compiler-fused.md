---
title: Triton 实战、MLIR 编译器与融合算子（交互精学版）
---

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">Step 1–3 · L14 Triton 块级范式</div>
    <p>从 CUDA 线程标量模型切换至 Triton 块向量模型，推导 2D 步长寻址、越界掩码、Fused Softmax 与 <code>GROUP_SIZE_M</code> L2 缓存重排公式。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">Step 4–5 · L18 融合核实战</div>
    <p>在 DLRM 与 LoRA-on-MLP 上拆解异步 Profiler 陷阱、<code>torch.compile</code> 代码生成、HBM 流量压缩以及跨 GEMM 融合的数学禁区。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">Step 6–7 · L29 MLIR 编译栈</div>
    <p>解剖 Python AST → TTIR → TTGIR → LLVM IR → PTX → CUBIN 全管线，读懂 <code>#blocked</code> 布局与 Tensor Core 降级 Pass。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">Step 8–9 · L104 Gluon 与 Blackwell SOL</div>
    <p>掌握 $\mathbb{F}_2$ 线性布局代数、显式 Warp Specialization、TMEM/2-CTA/TMA 多播与 CLC 动态调度，在 Python 中逼近 cuBLAS 极限。</p>
  </div>
</div>

---

## <span class="step-badge">Step 1</span> 从线程标量到块级向量：Triton 编程模型与 2D 指针算术（L14）

在传统 CUDA C++ 中，程序员必须显式操控**两层并行层级**（Block → Thread），手工管理 Shared Memory 的加载、Bank Conflict 消除与 `__syncthreads()`；每个线程仅操作标量寄存器。而 **Triton** 将编程抽象收敛到**单层（Program / Block）**：你只描述单个 CTA 对一整块张量（Tile）执行的向量化读写与矩阵算术，块内线程映射、合并访存（Memory Coalescing）与共享内存分配交由编译器完成。

![CUDA 与 Triton 在底层控制力、开发复杂度与可达性能上的权衡定位](/assets/images/lecture_014/images/1_cuda_v_triton.png)

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>CUDA 线程级标量视角</h4>
    对于长度 $n=6$、`bs=4` 的向量加法，启动 2 个 Block × 4 个 Thread。每个线程独立计算标量偏移 `offs = block_id * bs + thread_id`，用标量分支 `if (offs < n)` 防越界。
  </div>
  <div markdown="1" class="compare-card">
    <h4>Triton 块级向量视角</h4>
    启动 2 个 Program（`pid = tl.program_id(0)`），每个 Program 构造偏移向量 `offs = pid * bs + tl.arange(0, bs)` 与布尔向量 `mask = offs < n`，一条 `tl.load`/`tl.store` 覆盖整个 Tile。
  </div>
</div>

![CUDA 标量线程变量展开：每个线程维护单一标量 offs 与单元素加载/存储](/assets/images/lecture_014/images/2_cuda_variables.png)

![Triton 向量块变量展开：每个 Program 维护长度为 bs 的偏移向量、布尔掩码向量与数据向量](/assets/images/lecture_014/images/3_triton_variables.png)

<div markdown="1" class="intuition-box">
<p class="box-label">调试心法 · TRITON_INTERPRET=1</p>

写 GPU 核函数最容易出错的环节是**多维索引与边界掩码**（例如 Lecture 14 中演示的 `copy_k` 漏乘 `pid` 或误乘总长 `n`）。在 `import triton` **之前**设置 `os.environ['TRITON_INTERPRET'] = '1'`，可将核函数切到 CPU 模拟器运行，配合 `breakpoint_if('=0,=1', pid_0, pid_1)` 精准断在指定 Program 上核对 `offs` 与 `mask`；确认数值完全正确后再关闭模拟上 GPU 调速（注意部分早期版本模拟器不支持 `[:, None]` 切片与 `tl.swizzle2d`，需改用 `tl.expand_dims` 并在真实 GPU 上测试 swizzle）。

</div>

### 二维指针步长算术推导

在 GPU 线性显存中，一个逻辑形状为 $(M, K)$、步长为 `(stride_m, stride_k)` 的二维矩阵，其任意元素 $(r, c)$ 的物理偏移量为：

$$\text{addr}(r, c) = \text{base\_ptr} + r \cdot \text{stride}_m + c \cdot \text{stride}_k$$

当 Program 负责高为 $B_M$、宽为 $B_K$ 的子块时，设行索引列向量 $\mathbf{r}_m \in \mathbb{Z}^{B_M \times 1}$、列索引行向量 $\mathbf{r}_k \in \mathbb{Z}^{1 \times B_K}$，通过外积广播（Broadcast）一次性构造整个 $B_M \times B_K$ 指针矩阵与掩码矩阵：

<div markdown="1" class="formula-card">
<p class="box-label">核心推导 · 2D 偏移矩阵、掩码矩阵与 K 轴指针步进</p>

$$\mathbf{P}_A^{(t)} = \text{a\_ptr} + \mathbf{r}_m[:, \text{None}] \cdot s_{am} + (\mathbf{r}_k^{(0)} + t \cdot B_K)[\text{None}, :] \cdot s_{ak}$$

$$\mathbf{M}_A^{(t)} = (\mathbf{r}_m[:, \text{None}] < M) \;\land\; (\mathbf{r}_k^{(0)} + t \cdot B_K < K)[\text{None}, :]$$

观察相邻两轮 $K$ 轴循环的指针差分：

$$\mathbf{P}_A^{(t+1)} - \mathbf{P}_A^{(t)} = B_K \cdot s_{ak}, \qquad \mathbf{P}_B^{(t+1)} - \mathbf{P}_B^{(t)} = B_K \cdot s_{bk}$$

这解释了为什么 Matmul 内循环无需重算外积，只需执行常量偏移累加 `offs_a += bk * stride_ak`；同时在 `(C, H, W)` 平面存储的 RGB 图像灰度化（`rgb2grey_k`）中，行步长 $s_0 = W$、列步长 $s_1 = 1$、通道步长 $s_c = H \cdot W$，三通道基址分别偏移 $0, H W, 2 H W$。

</div>

![4×7 矩阵在 2×2 分块下的 2D 偏移构造（行偏移乘宽度 + 列偏移）与双轴逻辑与掩码](/assets/images/lecture_014/images/4_offset_2d.png)

![分块矩阵乘法沿 M/N 轴的 2D Program 网格切分与沿 K 轴的块内循环累加结构](/assets/images/lecture_014/images/5_matmul_split.png)

---

## <span class="step-badge">Step 2</span> 跨块调度优化：L2 Cache Swizzling（`GROUP_SIZE_M`）数学推导与交互实验（L14）

Triton 编译器只看得到**单个 Program 内部**的访存，无法自动重排**不同 Program 在 SM 阵列上的发射顺序**。当多个 SM 在同一时间窗口并发执行一批 Output Tile 时，如果按朴素行主序（Row-Major）调度，L2 Cache 复用率会急剧恶化。

![9×9 输出分块网格下，行主序并发执行前 9 块（需读 90 个不重复输入块）与 3×3 分组调度（仅需 54 块）的 L2 流量对比](/assets/images/lecture_014/images/6_matmul_order.png)

<div markdown="1" class="formula-card">
<p class="box-label">严格推导 · GROUP_SIZE_M 地址重映射与 L2 缓存复用增益</p>

设输出网格有 $M_b = \lceil M / B_M \rceil$ 行块、$N_b = \lceil N / B_N \rceil$ 列块，$K$ 轴共有 $K_b = \lceil K / B_K \rceil$ 段。将一维发射序号 `pid` $\in [0, M_b N_b - 1]$ 按每组 $G = \text{GROUP\_SIZE\_M}$ 行块切分为若干水平超组（Super-Group），每组包含 $N_{\text{grp}} = G \cdot N_b$ 个 Program：

$$\text{group\_id} = \left\lfloor \frac{\text{pid}}{G \cdot N_b} \right\rfloor, \qquad \text{first\_m} = \text{group\_id} \cdot G, \qquad G_{\text{eff}} = \min(M_b - \text{first\_m},\; G)$$

在超组内部采用**列优先（Column-Major）**遍历，得到重排后的二维块坐标：

$$\text{pid}_m = \text{first\_m} + \big((\text{pid} \bmod (G \cdot N_b)) \bmod G_{\text{eff}}\big), \qquad \text{pid}_n = \left\lfloor \frac{\text{pid} \bmod (G \cdot N_b)}{G_{\text{eff}}} \right\rfloor$$

**L2 访存流量对比**：假设 GPU 在一个时间窗口内并发调度 $W$ 个 Output Tile（例如 $W = 9$，$K_b = 9$）：
- **行主序（$G = 1$）**：$W$ 个 Tile 铺在同一行上，覆盖 $1$ 条 $A$ 行带与 $W$ 条 $B$ 列带，需加载的不同输入块总数为：

  $$T_{\text{naive}}(W) = (1 + W) \cdot K_b \xrightarrow{W=9, K_b=9} (1 + 9) \times 9 = 90$$

- **分组重排（分组高度 $G$）**：$W$ 个 Tile 紧凑占据 $G$ 行 $\times \lceil W/G \rceil$ 列的矩形区域，仅需加载 $G$ 条 $A$ 行带与 $\lceil W/G \rceil$ 条 $B$ 列带：

  $$T_{\text{grouped}}(W, G) = \left(G + \left\lceil \frac{W}{G} \right\rceil\right) \cdot K_b \xrightarrow{W=9, G=3, K_b=9} (3 + 3) \times 9 = 54$$

由均值不等式 $G + W/G \ge 2\sqrt{W}$，当 $G \approx \sqrt{W}$ 时跨块不重复读取量达到极小值，L2 缓存流量缩减因子为：

$$\text{Traffic Reduction Ratio} = \frac{G + \lceil W/G \rceil}{1 + W} \approx \frac{2\sqrt{W}}{1 + W}$$

在 $W = 9, G = 3$ 场景下，不重复块加载量从 90 降至 54（减少 **40%**）；当 GPU 并发度更大（如 $W = 64, G = 8$）时，理论 L2 跨块流量降幅可达 $16 / 65 \approx 75.4\%$！

</div>

![5×4 分块网格下默认行主序（左）与 group_size=3 列优先分组 Swizzling（右）的实际序号映射](/assets/images/lecture_014/images/7_swizzling_exmple.png)

点击下方交互实验面板，切换 `GROUP_SIZE_M = 1 / 2 / 4`，直接观察前 4 个并发 Program（`pid=0..3`）在输出网格中的空间排布与所需读取的 $A/B$ 块数变化：

<div class="interactive-widget widget-box" data-widget="gm-triton-swizzle"></div>

### 结合 `@triton.autotune` 与 Fused Softmax 的算术强度视角

在实作中，除了用 `tl.swizzle2d` 完成块重排，还需通过 `@triton.autotune(configs=[...], key=['m', 'n', 'k'])` 联合搜索分块尺寸（`bm, bn, bk`）、软件流水级数（`num_stages`）与每块 Warp 数（`num_warps`）：
- **大块尺寸**（如 `128x256x64`）提高单块算术强度（Arithmetic Intensity，$\text{FLOPs/Byte} = \frac{2 B_M B_N B_K}{(B_M B_K + B_K B_N)\cdot \text{bytes}}$），但受限于 SM 共享内存与寄存器容量；
- **软件流水（`num_stages=3~5`）** 利用异步拷贝隐藏 HBM 访问延迟，但每增加 1 个 Stage 就多占一份共享内存缓冲区。

对于**访存受限（Memory-Bound）**的行级归约算子（如 **Fused Softmax**），Triton 块级模型将整行（长度为 $N$）一次性载入片上寄存器/SRAM：
- **PyTorch Eager Softmax**：分步执行 `max`（读 $N$）、`x - max` + `exp`（读 $N$ 写 $N$）、`sum`（读 $N$）、除法（读 $N$ 写 $N$），总计至少 3–4 次完整 HBM 读写；
- **Triton Fused Softmax**：每 Program 处理一行，单次 `tl.load`（越界填 `other=-inf`）+ 片上 `tl.max`/`tl.exp`/`tl.sum` + 单次 `tl.store`，将全局显存流量压缩至理论下限 $2N \cdot \text{sizeof}(T)$。

{% details 思考题：如果在 naive_matmul_k 的 K 轴循环中省略 tl.load 的 mask 与 other=0.0，在什么情况下会静默产出错误结果？ %}
当 $K$ 不是 `bk` 的整数倍（或者 $M, N$ 不是 `bm, bn` 的整数倍）时，最后一次 $K$ 迭代会读取矩阵边界之外的显存地址。即使没有立刻触发非法地址访问（Illegal Memory Access），读入的越界内存垃圾值（甚至 `NaN`）也会参与 `tl.dot(a, b)` 的乘加并污染有效输出元素。正确做法是传入 `mask = get_2d_mask(rm, rk_cur, m, k)` 与 `other = 0.0`，让越界位置零填充。
{% enddetails %}

---

## <span class="step-badge">Step 3</span> 真实模型 Profiling 与 `torch.compile` 融合工程（L18）

从理论算子转向真实生产模型，Lecture 18 以 Meta 经典的推荐模型 **DLRM**（DenseArch + 26 路 SparseArch Embedding + `torch.bmm` 特征点积交互层 + PredictionLayer Top MLP）为剖析对象。

![DLRM 模型端到端架构：稠密 MLP、稀疏 Embedding 表、点积特征交互层与顶部预测层](/assets/images/lecture_018/data/dlrm_model.png)

![DLRM 算子级计算图（Netron）：呈现大量细碎的稀疏索引、查表、拼接与逐点算子](/assets/images/lecture_018/data/model_graph.png)

### Profiling 第一大陷阱：异步 CUDA 队列与 `Tensor.item()` 假热点

<div markdown="1" class="intuition-box">
<p class="box-label">硬件机制 · 为什么 loss.item() 会“吃掉” 80% 的表面时间？</p>

PyTorch 发射 CUDA Kernel 默认是**完全异步**的：Host CPU 仅将 Kernel 描述符推入 CUDA Stream 队列即立刻返回继续执行下一行 Python 代码。当程序遇到 `loss.item()`（底层调用 `aten::_local_scalar_dense` 执行 Device-to-Host 标量拷贝）时，CPU 必须停下来等待该 Stream 中**所有尚未完成的 GPU Kernel 全部执行完毕**。因此，未加区分的 Host 侧统计会把前面一整串 GPU 计算时间全部算到 `.item()` 头上。

- **定位阶段**：使用 `CUDA_LAUNCH_BLOCKING=1` 强制逐 Kernel 同步，把真实耗时还原给对应算子；
- **测速/上线阶段**：必须关闭 `CUDA_LAUNCH_BLOCKING`，否则 CPU 与 GPU 流水线重叠完全丧失。

</div>

通过上述手段定位后，Lecture 18 对 DLRM 稀疏前处理完成了三级渐进优化：
1. 消除每步前向在 Python 循环中临时创建 `torch.tensor(list).cuda()` 的 H2D 拷贝，改为初始化时预驻留 GPU 并用 `.view(1, -1)` 替代 `.reshape()`；
2. 用单次向量化取模哈希 `(tensor + 1) % self.cardinality_tensor` 取代逐特征 `==` 广播与 `argmax`。

![优化前的朴素取模哈希 Trace：稀疏处理碎片化且存在明显内核启动间隙](/assets/images/lecture_018/perf_screenshots/naive_modulus_hash.png)

![向量化后的 Modulus Hash Trace：单次向量化取模大幅压缩稀疏预处理总延迟](/assets/images/lecture_018/perf_screenshots/optimized_modulus_hash.png)

### `torch.compile` 融合效果与自动生成代码解剖

将 DLRM 扩展至完整 Kaggle 规模（`--arch-mlp-bot="13-512-256-64-16"`，`--arch-mlp-top="512-256-1"`）后，对比 Eager 与 `torch.compile(backend="inductor")`：

![完整规模 DLRM Eager 模式 Profiler Trace：顶部 PredictionLayer 与碎片化逐点算子占主导](/assets/images/lecture_018/perf_screenshots/full_model_eager_view.png)

![完整规模 DLRM 经 torch.compile 编译后的 Profiler Trace：Inductor 自动生成融合核显著缩短端到端步时并降低显存峰值](/assets/images/lecture_018/perf_screenshots/full_model_torch_compiled.png)

![CUDA Stream 放大视图：TorchInductor 调度的自定义 Triton 融合核直接取代了多条零散 Eager 算子](/assets/images/lecture_018/perf_screenshots/torch_compile_triton_kernels.png)

使用 `TORCH_LOGS=output_code` 导出 Inductor 代码，能学到两项极实用的 Triton 工程技巧：
1. **就地覆盖（In-place Mutation）**：将矩阵乘输出 `buf0` 直接作为融合核的 `in_out_ptr0`，省去中间输出张量的显存分配与额外写回；
2. **缓存驱逐提示（`eviction_policy='evict_last'`）**：在加载被所有 Batch 行反复复用的 1D 偏置向量 `bias` 时，标记 `evict_last` 引导硬件 L2 Cache 优先保留偏置而非一次性流过的激活张量。

---

## <span class="step-badge">Step 4</span> LoRA-on-MLP 融合收益计算与跨 GEMM 融合禁区（L18）

在 LoRA 微调场景中，线性层前向变为 $Y = \sigma\big(X W^T + b + \alpha (X A B)\big)$：

![LoRA 低秩自适应分支：冻结原始权重 W，与低秩旁路 α(xAB) 相加后送入激活函数](/assets/images/lecture_018/data/lora.png)

<div markdown="1" class="formula-card">
<p class="box-label">定量分析 · 逐点 Epilogue 融合的 HBM 流量压缩</p>

设矩阵乘已完成并得到主干结果 $T_1 = X W^T \in \mathbb{R}^{B \times D}$ 与低秩旁路结果 $T_2 = (XA)B \in \mathbb{R}^{B \times D}$，偏置 $b \in \mathbb{R}^{D}$（FP32，每元素 4 字节，且 $B \gg 1$ 使 $b$ 流量可忽略）：
- **PyTorch Eager 分步执行**（4 个独立 Kernel：`alpha * T2`、`+ T1`、`+ b`、`activation`）：
  - `mul`：读 $T_2$ + 写 $U_1$（$2BD$ 元素）
  - `add1`：读 $U_1, T_1$ + 写 $U_2$（$3BD$ 元素）
  - `add2`：读 $U_2, b$ + 写 $U_3$（$2BD$ 元素）
  - `act`：读 $U_3$ + 写 $Y$（$2BD$ 元素）
  - **总 HBM 访存量**：$\approx 9BD \times 4 = 36BD\text{ Bytes}$，且产生 4 次 Kernel Launch 开销。
- **Triton/CUDA 单核融合**（`fused_add_mul_activation_kernel`，就地写回 `in_out_ptr0`）：
  - 仅读 $T_1, T_2$（及 L2 常驻的 $b$）各 1 次，寄存器内完成 `fma(alpha, tmp3, tmp0) + tmp1` 与编译期裁剪的 `relu`/`sigmoid`，写回 $T_1$ 1 次；
  - **总 HBM 访存量**：$\approx 3BD \times 4 = 12BD\text{ Bytes}$（精确对应基准脚本中的带宽公式 `12 * (batch_size * weight_size) / ms * 1e-6`），**HBM 流量直接缩减 $3\times$**！

</div>

### 为什么不能把两层 MLP 朴素塞进单个分块 Kernel？

![错误设计：试图在单个分块 Kernel 内把第一层未完备的局部输出直接送入第二层 tl.dot](/assets/images/lecture_018/data/fused_lora_on_mlp.png)

设两层 MLP 为 $H = \text{ReLU}(X W_1 + b_1)$、$Z = \sigma(H W_2 + b_2)$。每个 CTA 只负责第一层输出 $H$ 的一个子块 $H[\text{row\_tile}, \text{col\_tile}_j]$：
1. **非线性阻塞局部累加**：第二层需要 $Z[\text{row\_tile}, c] = \sum_{j} H[\text{row\_tile}, \text{col\_tile}_j] \cdot W_2[\text{col\_tile}_j, c]$，这要求在沿着 $W_1$ 输出维度求和前，先跨所有 CTA 汇总全部 $H[\text{row\_tile}, :]$；
2. **缺少低开销跨 CTA 栅栏**：GPU 无法廉价地同步整个 Grid 的所有 CTA，因此除非单个 CTA 能够完整承载 $H$ 的整行宽度（将隐藏维度全部留在片上寄存器/SMEM 内，如 FlashAttention 把单行 $Q K^T$ 与 Softmax 保持在 CTA 内），否则必须在第一层 GEMM 完备输出处切分 Kernel 边界。

![正确设计：合法的局部融合（Partial MLP Fusion），严格尊重 GEMM 归约边界并在 Epilogue 处融合逐点算子](/assets/images/lecture_018/data/fused_partial_mlp.png)

{% details 思考题：为什么 FlashAttention 可以把两个连续的矩阵乘（QK^T 与 PV）融合进单个 Kernel，而宽隐层 MLP（如 H = 4096）通常不能？ %}
核心差异在于**跨块数据依赖结构与隐藏维度规模**：
1. FlashAttention 中，单个 CTA 固定负责 $Q$ 的若干行（$B_r \times d$），沿着整个序列长度 $N$ 在**同一个 CTA 内部**循环扫描所有 $K, V$ 块，并利用 Online Softmax 增量修正全局归一化因子，无需跨 CTA 通信，且 $d$ 较小（64 或 128），输出累加器 $O \in \mathbb{R}^{B_r \times d}$ 可以完整常驻寄存器。
2. 若想用同样思路融合两层 MLP（$X W_1 \to \text{ReLU} \to \cdot W_2$），则单个 CTA 必须独立算出 $H$ 的所有 $4096$ 个隐藏通道才能继续乘 $W_2$，或者在寄存器中同时保存整个输出行——当 $W_1$ 与 $W_2$ 维度很大时，单 CTA 面临严重的寄存器溢出（Register Spilling）或 $W_1$ 权重重复加载问题，并行度（CTA 数量）也会锐减。
{% enddetails %}

---

## <span class="step-badge">Step 5</span> 透视黑盒：Triton MLIR 多阶段编译器架构（L29）

编写 Triton Python 代码后，底层究竟发生了什么？对照 NVIDIA 标准 `nvcc` 管线（Host C++ 分离 + Device 端 `cicc` 生成 PTX → `ptxas` 生成 SASS/CUBIN），Triton 构建了一条基于 **MLIR** 的多级降级管线：

![NVCC 编译管线参照：分离 Host/Device 代码，设备端经 cicc 生成虚拟指令 PTX，再由 ptxas 编译为硬件原生 SASS](/assets/images/lecture_029/assets/nvcc_structure.png)

![Triton 编译管线全景：Python AST → TTIR → TTGIR → LLVM IR → PTX → CUBIN/SASS](/assets/images/lecture_029/assets/triton-python-to-ptx.png)

在 PyTorch 生态中，这条管线无缝衔接在 `torch.compile`（TorchDynamo + TorchInductor）之下，并通过 MLIR 方言隔离实现了跨硬件厂商的后端扩展：

![PyTorch 编译栈与 Triton 编译器的上下游集成架构](/assets/images/lecture_029/assets/triton-compiler-pytorch-conf.png)

![Triton 基于 MLIR 构建的多硬件后端支持（NVIDIA CUDA/PTX、AMD ROCm、Intel XPU 等）](/assets/images/lecture_029/assets/backends.png)

### 四大核心 IR 层级的职责边界

| IR 阶段 | 核心特征与引入信息 | 典型优化 Pass |
| :--- | :--- | :--- |
| **TTIR（Triton IR）** | 硬件无关的块级张量 SSA IR；不含线程、Warp 或布局概念 | `CSE`、`DCE`、`LICM`、`TritonCombineOps`（合并 `dot+add`、`addptr`）、`TritonReorderBroadcast` |
| **TTGIR（Triton GPU IR）** | 注入**硬件并发布局编码**（`#blocked`、`#mma`、`#dot_op`、`#shared`）与 `num-warps`/`target` | `Coalescing`、`AccelerateMatmul`（`BlockedToMMA`）、`RemoveLayoutConversions`、`OptimizeDotOperands`、`Pipeline`（软件流水） |
| **LLVM IR** | 脱离块级张量抽象，展开为显式单线程 SIMT 标量/向量指令、共享内存偏移与同步内建函数 | LLVM 通用标量优化、指令选择 |
| **PTX → CUBIN/SASS** | 虚拟汇编（PTX）经 `ptxas` 完成物理寄存器分配与调度，打包为 ELF 格式 `.cubin` 并由 `__triton_launcher.so` 加载 | 物理寄存器打包、指令级并行调度、分支预测优化 |

---

## <span class="step-badge">Step 6</span> 解剖 TTGIR `#blocked` 布局与 `AccelerateMatmul` Pass（L29）

在 `vector_add`（`BLOCK_SIZE=1024`, `sm_89`）的 TTGIR 中，编译器为所有 1024 元素张量附加了如下布局属性：

```mlir
#blocked = #triton_gpu.blocked<{
  sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]
}>
```

![add_kernel 在 MLIR 中的 SSA 数据流图与带 #blocked 布局属性的算子变换可视化](/assets/images/lecture_029/assets/mlir_visualized.png)

<div markdown="1" class="formula-card">
<p class="box-label">微架构推导 · 从 #blocked 参数反推出线程访存模式与向量化位宽</p>

给定 `sizePerThread = [4]`、`threadsPerWarp = [32]`、`warpsPerCTA = [4]`：
1. **单轮 CTA 覆盖元素数**：

   $$N_{\text{tile\_iter}} = \text{sizePerThread} \times \text{threadsPerWarp} \times \text{warpsPerCTA} = 4 \times 32 \times 4 = 512$$

2. **寄存器循环次数（Iterations per Thread）**：
   因为张量总长为 $1024$，每个线程需要执行 $1024 / 512 = 2$ 轮独立的向量化加载/加法/存储。
3. **128-bit 合并访存与对齐条件**：
   单线程连续持有 4 个 `f32`（$4 \times 4\text{ B} = 16\text{ B} = 128\text{ bits}$），配合函数签名中编译器推导出的 `{tt.divisibility = 16 : i32}`，后端可直接发射单条 `LDG.E.128` 指令。此时一个 Warp（32 线程）单次发射合并读取 $32 \times 16\text{ B} = 512\text{ B}$（恰好 4 条 128B L1 Cache Line），实现 **100% 合并访存效率**。

</div>

当核函数中出现矩阵乘 `tt.dot` 时，TTGIR 中的 **`TritonGPUAccelerateMatmul`** Pass（通过 TableGen 生成基类，C++ 实现 `BlockedToMMA` 贪心重写模式）会根据 `getNVIDIAComputeCapability(m)` 自动识别硬件 Tensor Core 指令形态，将操作数转换为 `#dot_op` / `#shared` 布局，把输出累加器转换为 `#mma` 布局，随后由 `RemoveLayoutConversions` 尽可能消除多余的共享内存倒腾，再由 `Pipeline` Pass 按 `num_stages` 展开多级异步拷贝流水线。

---

## <span class="step-badge">Step 7</span> 超越块级隐式抽象：Gluon 与 Blackwell Warp Specialization（L104）

在 Ampere（SM80）上，CTA 内全部 4 个 Warp 对称执行 `load A → load B → sync → mma → epilogue`，与 Triton 的统一块模型天然一致。但进入 **Hopper / Blackwell（SM90 / SM100）** 后，追求 100% SOL 的矩阵乘法必须转向 **Warp Specialization（Warp 特化）**：
- **Loader Warp（如 Warp 4）**：专职发起 TMA 异步加载，无需占用大量累加寄存器；
- **MMA Warp（如 Warp 5）**：专职等待 TMA 到达并发射异步 `tcgen05.mma` 写入片上 **Tensor Memory（TMEM）**；
- **Epilogue Warps（如 Warp 0–3）**：专职从 TMEM 读出累加器（`tcgen05.ld`）、经 Shared Memory 执行 TMA Store 写回。

为了在不退回裸写 CUDA C++ / PTX 的前提下暴露上述底层能力，OpenAI 设计了 **Gluon**。

### 抽象边界全景对比：Triton vs Gluon vs CuTe DSL vs CUDA C++

| 维度 | Triton | **Gluon** | CuTe DSL | 原生 CUDA C++ |
| :--- | :--- | :--- | :--- | :--- |
| **编程抽象单位** | 隐式块（Abstract Tile） | **带显式布局的 Tile + Warp Partition** | Thread + Layout Algebra | Thread + 手工指针/SMEM |
| **共享内存与屏障** | 全自动托管 | **静态复用分配 + 自动插 `bar.sync`/async fence** | 手工管理 | 全手工管理 |
| **硬件异步原语** | 隐式降级（依赖启发式） | **一等显式 API（TMA / `mbarrier` / `tcgen05` / CLC）** | 显式 PTX 封装 | 内联 PTX / WMMA / CUTLASS |
| **布局数学模型** | 对用户不可见 | **$\mathbb{F}_2$ Linear Layouts** | 层级整数 CuTe Layouts | 无统一代数模型 |
| **性能上限** | ~80%+ SOL | **100% SOL（持平 cuBLAS）** | 100% SOL | 100% SOL |
| **跨厂商 / 跨代可移植** | 多厂商 ✅ / 跨代 ✅ | 多厂商 ✅ / 跨代 ❌ | NVIDIA 专用 / 跨代 ❌ | NVIDIA 专用 / 跨代 ❌ |

<div markdown="1" class="intuition-box">
<p class="box-label">Gluon 的核心工程哲学 · 显式控制 + 保留高价值自动化</p>

Gluon 并不是“用 Python 写 PTX”：程序员显式掌控**决定性能上限的四大要素**（Tensor Layout、Warp 分工、静态 SMEM 缓冲布局、TMA/MMA/mbarrier 异步流水编排），而把**繁琐且极易出错的机械工作**留给编译器——包括大 Tile 到多条硬件 TMA/MMA 指令的展开、互斥分支共享内存的生命周期复用（$\max(\text{smem}_1, \text{smem}_2)$）、以及跨布局读写自动插入 `bar.sync` 与异步代理围栏（async-proxy fence）。同时通过 `@gluon.aggregate` 与 `@gluon.must_use_result` 构建不可变状态机（如循环屏障计数器 `BarrierCounter`）。

</div>

---

## <span class="step-badge">Step 8</span> Linear Layouts（$\mathbb{F}_2$ 线性代数）与 Blackwell SOL 矩阵乘推导（L104）

Gluon 能够将寄存器布局、Shared Memory Swizzling、Tensor Core `mma.sync` 布局、归约广播以及多 CTA 切分全部纳入同一套编译器框架，基石在于论文 *Linear Layouts: Robust Code Generation of Efficient Tensor Computation Using $\mathbb{F}_2$*（arXiv:2505.23819）。

<div markdown="1" class="formula-card">
<p class="box-label">核心数学推导 · 二元有限域 $\mathbb{F}_2$ 上的布局矩阵乘法</p>

二元有限域 $\mathbb{F}_2 = \{0, 1\}$ 定义加法为按位异或（$\oplus$）、乘法为按位与（$\&$）。一个硬件坐标向量由二进制比特拼接而成：

$$\mathbf{h} = \big[\underbrace{r_0, r_1, \dots}_{\text{reg bits}},\; \underbrace{l_0, l_1, l_2, l_3, l_4}_{\text{lane bits (0..31)}},\; \underbrace{w_0, \dots}_{\text{warp bits}}\big]^T \in \mathbb{F}_2^k$$

以 Lecture 104 的 $16 \times 16$ `DistributedLinearLayout` 为例：
- `reg_bases = [[0, 1], [1, 0]]`（对应 $r_0, r_1$）
- `lane_bases = [[0, 2], [0, 4], [0, 8], [2, 0], [4, 0]]`（对应 $l_0, l_1, l_2, l_3, l_4$）
- `warp_bases = [[8, 0]]`（对应 $w_0$）

每个基向量以 2 的幂次编码逻辑坐标 $(\text{row}, \text{col}) \in [0, 15]^2$，因此任意硬件位置 $(\text{reg}, \text{lane}, \text{warp})$ 所持有元素的二维逻辑坐标由按位异或线性组合直接给出：

$$\text{row} = r_1 \cdot 1 \;\oplus\; l_3 \cdot 2 \;\oplus\; l_4 \cdot 4 \;\oplus\; w_0 \cdot 8$$

$$\text{col} = r_0 \cdot 1 \;\oplus\; l_0 \cdot 2 \;\oplus\; l_1 \cdot 4 \;\oplus\; l_2 \cdot 8$$

1. **验证示例**：取 `warp=1` ($w_0=1$)、`lane=13` ($01101_2 \Rightarrow l_0=1, l_2=1, l_3=1$)、`reg=2` ($10_2 \Rightarrow r_1=1$)，立即算得 $\text{row} = 1 \oplus 2 \oplus 8 = 11$、$\text{col} = 2 \oplus 8 = 10$！
2. **归约与广播（`SliceLayout`）**：沿 `dim=1` 求和 `gl.sum(x, dim=1)` 时，只需直接丢弃 $\text{col}$ 分量，得到 `lane_bases = [[0], [0], [0], [2], [4]]`。前 3 个基变为 `[0]` 意味着无论 $l_0, l_1, l_2$ 取何值，逻辑行号不变——数学上自动精确表达了“每 8 个相邻 Lane 持有完全相同的归约结果副本（Broadcast）”。
3. **布局转换与 XOR Swizzling**：因为共享内存 Bank Swizzle 本身也是对地址低位做按位异或（如 `col ^ row`），它**本身就是 $\mathbb{F}_2$ 上的可逆线性变换矩阵 $L_{\text{smem}}$**！因此从寄存器布局 $L_{\text{reg}}$ 写入共享内存布局 $L_{\text{smem}}$ 所需的映射关系不过是一次 $\mathbb{F}_2$ 矩阵复合 $L_{\text{smem}}^{-1} \circ L_{\text{reg}}$；编译器可由此自动求解零 Bank Conflict 的最优 Swizzle、自动挑选 `stmatrix` / `stmatrix.trans` / `st.shared`，甚至自动推导出与 FlashAttention-3 手工调优等价的 Warp Shuffle 序列。

</div>

### Blackwell（B200）SOL 矩阵乘的四大硬件级协同

将上述线性布局延伸到多 CTA Cluster（CGA Layout），Gluon 在 B200 上实现了无需穷举 Autotune 即与 `cuBLAS` 持平的 GEMM 吞吐（`1643.2 TFLOPS` vs `1627.9 TFLOPS` @ `4096×8192×4096`）：

1. **TMEM（Tensor Memory）流水线**：`tcgen05.mma` 将累加结果直接写入专用片上 TMEM，释放宝贵的常规寄存器文件压力，再由 Epilogue Warp 通过 `tcgen05.ld` 读出写回。
2. **2-CTA 协同 MMA（`two_ctas=True`）**：CTA0 与 CTA1 各自只加载半份 $B$ Tile 并通过 Cluster 共享互访，合作完成两倍宽度的单条 `tcgen05.mma`，将 $B$ 矩阵共享内存需求直接减半。
3. **TMA Multicast 与 CGA 线性布局**：在 4-CTA Cluster 中设置：
   - `lhs` CGA 基：`[(1, 0), (2, 0)]` → 4 个 CTA 沿 $M$ 轴互不重叠地平分 $A$；
   - `rhs` CGA 基：`[(0, 1), (0, 0)]` → 第 0 位沿 $N$ 轴把 $B$ 拆给 CTA0/1（配合 2-CTA），第 1 位为全零 `(0, 0)` 表示通过 **TMA 多播** 将同一份 $B$ 同时广播写入 CTA2/3 的共享内存，成倍降低 L2 带宽压力。
4. **Cluster Launch Control（CLC）动态调度**：引入独立 CLC Warp Group 协调 TMA Load、MMA 与 Epilogue 三个 Warp Group，动态取消未执行的 Work Tile 并在现有 CTA 上预取新 Tile，根治静态 Persistent Kernel 尾波负载不均问题。

### 生产级调试与验证闭环（Proton + 四大 Sanitizer）

<div markdown="1" class="takeaway">
<p class="box-label">工程工具清单 · 如何把复杂异步核函数调对、调快？</p>

- **Proton Profiler**：支持粗粒度 CUPTI、设备端区域级细粒度插桩（`backend="instrumentation"`）与 PC Sampling（`mode="pcsampling"`）；若插桩触发 Shared Memory `OutOfResources`（超过 232 KiB），在 `mode.Default` 调整 `buffer_type`、`buffer_size` 与 `sampling_strategy`。
- **四大 Sanitizer**（通过 `triton.knobs.compilation.instrumentation_mode` 组合开启）：
  - `consan`：捕获单个 Program 内部异步 TMA/`mbarrier`/MMA 数据竞争；
  - `iisan`：校验 TMA 加载/存储地址对齐合法性；
  - `fpsan`：用满足严格结合律 $(a+b)+c \equiv a+(b+c)$ 的整数仿真替换浮点运算，精确验证重排累加顺序的数值等价性；
  - `gsan`：检测跨 CTA / 跨核函数（含 NVLink）全局内存竞态（需配合 `gsan.create_mem_pool()`）。
- **Linear Layout Visualizer**：交互式检查 `Compose`/`Invert`/`Split`/`Join` 变换与每个线程持有的张量元素映射。

</div>

{% details 思考题：为什么 Gluon 的 fpsan（Floating Point Sanitizer）比传统的 torch.testing.assert_close 更适合验证重排累加顺序的优化？ %}
由于 IEEE-754 浮点数不满足加法结合律，改变归约顺序（例如从顺序循环变为分块树形归约、Split-K 或不同 MMA 指令形状）必然引入舍入差异。使用 `assert_close` 时，若容限（`atol`/`rtol`）设得过紧会导致正确优化误报失败；设得过松又可能掩盖真实的索引错位或边界越界 Bug。`fpsan` 将浮点算术替换为满足严格结合律与交换律的特殊整数域运算，只要算子的代数计算图完全等价，任意重排顺序下都能要求**逐比特严格相等（Exact Match）**，一旦出现偏差即可 100% 确认存在逻辑错误。
{% enddetails %}

{% details 思考题：在 4-CTA Cluster 中，若 rhs 的 CGA Layout 为 [(0, 1), (0, 0)]，请说明 CTA0、CTA1、CTA2、CTA3 各自持有 B 矩阵的哪一块以及为何能同时满足 2-CTA 与 TMA Multicast？ %}
4 个 CTA 的编号用 2 个二进制位 $(c_0, c_1)$ 表示：
- CTA0 $(0, 0)$：$0 \cdot (0, 1) \oplus 0 \cdot (0, 0) = (0, 0)$ → 持有 $B$ 的第 0 列块（$B_0$）；
- CTA1 $(1, 0)$：$1 \cdot (0, 1) \oplus 0 \cdot (0, 0) = (0, 1)$ → 持有 $B$ 的第 1 列块（$B_1$）；
- CTA2 $(0, 1)$：$0 \cdot (0, 1) \oplus 1 \cdot (0, 0) = (0, 0)$ → 与 CTA0 相同，持有 $B_0$；
- CTA3 $(1, 1)$：$1 \cdot (0, 1) \oplus 1 \cdot (0, 0) = (0, 1)$ → 与 CTA1 相同，持有 $B_1$。

由此可见：(CTA0, CTA1) 组成一对 2-CTA 共享 $(B_0, B_1)$，(CTA2, CTA3) 组成另一对 2-CTA 共享 $(B_0, B_1)$；同时 $B_0$ 只需一次 TMA 多播即可送达 CTA0 与 CTA2 的 SMEM，$B_1$ 一次 TMA 多播送达 CTA1 与 CTA3，兼得 2-CTA 减半单 CTA 共享内存占用与 TMA Multicast 减半 L2 读流量的双重收益。
{% enddetails %}
