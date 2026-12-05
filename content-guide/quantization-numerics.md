---
title: 稀疏、低比特算子、量化训练与 AI 数值学（交互精学版）
---

本交互精学版围绕 GPU MODE 的五场核心讲座（L11 / L30 / L38 / L42 / L84），用**第一性原理公式推导 + 硬件微架构解剖 + 交互比特实验室**的方式，打通从实数轴比特采样、2:4 Sparse Tensor Core、无偏随机舍入、W4A16 Roofline 拐点到 Turing INT8 矩阵乘六步调优的完整闭环。

<div class="guide-hero-grid">
  <div class="guide-card accent-blue">
    <div class="guide-card-title">1. AI 数值学与微缩放（L84）</div>
    <p>拆解 IEEE-754 位域、ULP 间距与 MXFP/NVFP4 块缩放，定位非结合律、FMA 与 Hopper WGMMA 累加器截断陷阱。</p>
  </div>
  <div class="guide-card accent-green">
    <div class="guide-card-title">2. 2:4 半结构化稀疏（L11）</div>
    <p>量化分析 2:4 硬件多路选择器带来的 2× 算力收益，推导推理 9/16 与训练 9/8 的显存边界。</p>
  </div>
  <div class="guide-card accent-amber">
    <div class="guide-card-title">3. 量化训练与随机舍入（L30）</div>
    <p>证明随机舍入的无偏期望与 BF16 位运算实现，解决低比特优化器显存物化与反向转置轴冲突。</p>
  </div>
  <div class="guide-card accent-red">
    <div class="guide-card-title">4. 低比特解包与 INT8 GEMM（L38/L42）</div>
    <p>推导 W4A16 解码盈亏平衡 Batch Size、Magic Bias 无 I2F 解包，以及 Turing IMMA 六阶段 7.8× 调优。</p>
  </div>
</div>

---

## 一、浮点编码、微缩放与硬件精度陷阱（Lecture 84）

一切低精度优化的根基，在于理解硬件如何用有限的 $N$ 比特去离散采样无限的实数轴。通过下方交互实验室，你可以直观对比 AI 领域六种核心浮点格式的比特分配、动态范围与机器精度。

<div class="interactive-widget widget-box" data-widget="gm-quant-bits"></div>

### <span class="step-badge">Step 1</span> IEEE-754 通用位到数值解码公式推导

<div markdown="1" class="formula-card">
<p class="box-label">核心推导 · ExMy 浮点解码、机器精度与 ULP</p>

设某浮点格式包含 $1$ 位符号位 $s \in \{0,1\}$、$E$ 位无符号偏置指数整数 $e \in [0, 2^E-1]$ 以及 $M$ 位无符号尾数整数 $m \in [0, 2^M-1]$。定义指数偏置（Bias）为：

$$B = 2^{E-1} - 1$$

1. **正规数（Normal Numbers，$1 \le e \le e_{\max}$）**：存在隐含前导比特 $1$，其精确数值为

$$x = (-1)^s \cdot 2^{e - B} \cdot \left(1 + \frac{m}{2^M}\right)$$

在任意相邻 2 的幂次区间（Binade）$[2^k, 2^{k+1})$ 内，尾数 $m$ 均匀分布 $2^M$ 个采样点，相邻两数的绝对间距——即 **ULP（Unit in the Last Place）**——为：

$$\text{ULP}(x) = 2^{\lfloor \log_2 |x| \rfloor - M}$$

特别地，在 $[1, 2)$ 区间内 $k = 0$，相邻采样点间距即为**机器精度（Machine Epsilon）**：

$$\epsilon_{\text{mach}} = 2^{-M}$$

2. **次正规数（Subnormal Numbers，$e = 0, m \neq 0$）**：取消隐含前导 $1$，指数固定为最小正规去偏指数 $1 - B$：

$$x = (-1)^s \cdot 2^{1 - B} \cdot \frac{m}{2^M}$$

次正规数向下额外延伸了 $M$ 个 2 的幂次（最小正数 $x_{\min,\text{sub}} = 2^{1 - B - M}$），但每向低位移动 1 个幂次，有效尾数位就减少 1 位，实现**渐进下溢（Gradual Underflow）**。

3. **特例推算：为何 FP8 E4M3 最大值是 $448$ 而非 $240$？**
   对于 $E=4, M=3$，偏置 $B = 2^3 - 1 = 7$。
   - 若遵循标准 IEEE 规则保留 $e = 15$（全 1）用于 $\pm\infty$ 与 NaN，则最大正规指数为 $e = 14$，最大值为 $2^{14-7}\times(1 + \frac{7}{8}) = 128 \times 1.875 = 240$。
   - **OCP FP8 E4M3FN** 舍弃 $\infty$，仅将 $e = 15, m = 7$（即 `S.1111.111`）保留为 NaN，释放出 $e = 15$ 下的 7 个正规值（$m = 0,\dots,6$），从而将最大值扩展至：

$$x_{\max,\text{E4M3}} = 2^{15 - 7} \cdot \left(1 + \frac{6}{8}\right) = 256 \times 1.75 = 448$$

</div>

下表系统对比了现代 AI 训练与推理全栈格式的关键数值边界：

| 格式 | $(S,E,M)$ | Bias | $\epsilon_{\text{mach}}=2^{-M}$ | 正规动态范围（Binades） | 最大正规数 | 最小正次正规数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32** | (1, 8, 23) | 127 | $1.19\times 10^{-7}$ | 254 | $3.40\times 10^{38}$ | $1.40\times 10^{-45}$ |
| **TF32** | (1, 8, 10) | 127 | $9.77\times 10^{-4}$ | 254 | $3.40\times 10^{38}$ | — |
| **BF16** | (1, 8, 7) | 127 | $7.81\times 10^{-3}$ | 254 | $3.39\times 10^{38}$ | $9.18\times 10^{-41}$ |
| **FP16** | (1, 5, 10) | 15 | $9.77\times 10^{-4}$ | 30 | $65,504$ | $5.96\times 10^{-8}$ |
| **FP8 E5M2** | (1, 5, 2) | 15 | $0.25$ | 30（含次正规 ~32） | $57,344$ | $1.53\times 10^{-5}$ |
| **FP8 E4M3** | (1, 4, 3) | 7 | $0.125$ | 15（含次正规 ~18） | $448$ | $1.95\times 10^{-3}$ |
| **FP4 E2M1** | (1, 2, 1) | 1 | $0.5$ | 3（无 $\infty$/NaN） | $6.0$ | $0.5$ |

### <span class="step-badge">Step 2</span> 细粒度微缩放（MXFP4 vs NVFP4）的误差定量推导

<div markdown="1" class="intuition-box">
<p class="box-label">微架构洞察 · 缩小离群值的“爆炸半径”</p>

DeepSeek-R1-Distill-Llama-8B 真实权重的分块统计表明：大离群值仅出现在极少数通道中。张量级缩放会让单个离群值抬高整张表的缩放因子，导致大量正常权重跌入下溢区被冲刷为 0。将缩放块缩小到 **32 元素（OCP MXFP）** 或 **16 元素（NVIDIA NVFP4）**，即可将离群值的破坏局限在单个极小块内；在 Blackwell / MI300 上，硬件 Tensor Core 原生在乘累加器内部融合块缩放因子，实现零 GEMM 降速，且 MXFP8 训练中连激活梯度也无需退回 E5M2，全程统一采用更高精度的 E4M3。

</div>

<div markdown="1" class="formula-card">
<p class="box-label">定量对比 · E8M0（MXFP4）vs E4M3（NVFP4）缩放因子精度</p>

FP4（E2M1）全部非负采样点为 $\{0, 0.5, 1, 1.5, 2, 3, 4, 6\}$。考虑某权重块的最大绝对值 $\text{amax} = 3.6$，目标是在不溢出最大码值 $6$ 的前提下选择编码缩放因子 $s_{\text{enc}}$：

- **OCP MXFP4（32 元素块 + E8M0 纯 2 的幂次缩放）**：
  缩放因子只能取 $2^k$。若取 $s_{\text{enc}} = 2$，则 $2 \times 3.6 = 7.2 > 6$（溢出）；被迫取 $s_{\text{enc}} = 1$，量化结果 $q = \text{round}_{\text{FP4}}(3.6) = 4$。最大采样点 $6$ 被完全浪费（占 7 个非零码值的 $\sim 15\%$），还原误差为：

  $$|\hat{x} - x| = \left|\frac{4}{1.0} - 3.6\right| = 0.4000 \quad (\text{相对误差 } 11.1\%)$$

- **NVIDIA NVFP4（16 元素块 + E4M3 缩放）**：
  缩放因子拥有 3 位尾数，可取 $s_{\text{enc}} = 1.625$（二进制 $1.101_2$），使 $1.625 \times 3.6 = 5.85$ 精确映射到最大码值 $q = 6$。还原误差骤降至：

  $$|\hat{x} - x| = \left|\frac{6}{1.625} - 3.6\right| = |3.6923 - 3.6| = 0.0923 \quad (\text{相对误差 } 2.56\%)$$

仅凭缩放因子携带 3 位尾数，块边缘值的重构误差即降低 **$4.3\times$**。

</div>

### <span class="step-badge">Step 3</span> 四大硬件浮点与编译器陷阱

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>1. 浮点非结合律与 Swamping</h4>
    在 FP8 E5M2（2 位尾数）中计算 $32 + 3.5 + 4$：左结合 $(32+3.5)+4$ 时 $3.5$ 对齐至 $2^5$ 后被截断吞没（Swamping），得 $32$；右结合 $32+(3.5+4)$ 先得 $8$ 再加 $32$，得 $40$。并行归约顺序不同即可导致结果分叉。
  </div>
  <div markdown="1" class="compare-card">
    <h4>2. FMA 引发的 Kahan 反例</h4>
    IEEE-754 `FMA(x, x, -temp)` 不对 `x*x` 提前舍入。当 $x=y$ 且 `temp = y*y` 发生舍入时，$x^2 - y^2$ 的 FMA 结果可能**非零甚至为负**，在 `sqrt(x*x - y*y)` 中直接爆出 `NaN`。
  </div>
  <div markdown="1" class="compare-card">
    <h4>3. 无符号索引导致寄存器膨胀</h4>
    C/C++ 要求无符号溢出必须模回绕，阻碍编译器合并地址表达式。实测 128 elems/thread 的 LayerNorm 核函数中，无符号循环索引消耗 **168 寄存器**，改为有符号后降至 **143 寄存器**。
  </div>
  <div markdown="1" class="compare-card">
    <h4>4. Hopper FP8 WGMMA 累加器截断</h4>
    Hopper `sm_90` FP8 WGMMA 硬件内部累加器仅保留约 **14-bit 有效尾数精度（22-bit 内部浮点）**，长 $K$ 维连续累加会产生显著漂移。工程上需每 $K=128$ 步将结果 Promotion 至 CUDA Core 标准 FP32 寄存器累加。
  </div>
</div>

{% details 思考题 1：为什么 BF16 在累加到 256 后连续加 1 会彻底停滞？FP8 E4M3 的最小正次正规数是多少？ %}
**解答**：
1. BF16 的尾数位宽 $M = 7$。当数值达到 $x = 256 = 2^8$ 时，所在区间 $[256, 512)$ 的相邻采样间距为 $\text{ULP}(256) = 2^{8 - 7} = 2.0$。执行 `256.0 + 1.0 = 257.0` 时，257.0 恰好位于两个相邻 BF16 采样点 256.0 与 258.0 的正中；按 IEEE-754 默认的**最近偶数舍入（Round-to-Nearest-Even, RNE）**规则，尾数最低位为 0 的 `256.0` 是偶数，因此 `256.0 + 1.0` 永远舍入回 `256.0`。
2. FP8 E4M3 的偏置 $B = 2^{4-1}-1 = 7$，$M = 3$。最小正次正规数对应 $e = 0, m = 1$：

$$x_{\min,\text{sub}} = 2^{1 - 7} \cdot \frac{1}{2^3} = 2^{-6} \cdot 2^{-3} = 2^{-9} \approx 1.953 \times 10^{-3}$$
{% enddetails %}

---

## 二、2:4 半结构化稀疏：硬件架构与推理/训练边界（Lecture 11）

<div markdown="1" class="intuition-box">
<p class="box-label">硬件直觉 · 为什么 GPU 偏爱 2:4 而排斥非结构化稀疏？</p>

GPU 的 SM 通过 Warp（32 线程 SIMT）和 Tensor Core 规则分块（Tile）吞吐数据。非结构化稀疏（如 COO 格式）中每个 Tile 的非零元数量与位置完全随机，导致严重负载均衡失调、非合并访存和分支发散，只有在稀疏度超过 **$99\%$** 时才能跑赢稠密 GEMM。而 **Ampere+ Sparse Tensor Core** 在硬件乘法阵列前内置了固定步长的多路选择器（MUX），强制要求沿规约维 $K$ 每 4 个元素恰好保留 2 个非零元：硬件只需读取压缩后的 $50\%$ 非零元与 2-bit 索引，在单拍内从稠密操作数 $B$ 中选出对应元素完成乘加，从而以极低硬件面积代价换取 **$2\times$ 理论峰值算力**（实测端到端平均约 $1.6\times$）。

</div>

### <span class="step-badge">Step 1</span> 2:4 压缩率、元数据开销与双转置恒等式推导

<div markdown="1" class="formula-card">
<p class="box-label">推导 · 2:4 推理显存占比（9/16）vs 训练双路压缩开销（9/8）</p>

考察一个元素位宽为 $b$ bits（例如 FP16 取 $b = 16$）的权重矩阵 $W \in \mathbb{R}^{M\times K}$：

1. **原始每 4 元素占用**：$4b\text{ bits}$。
2. **2:4 压缩后每 4 元素占用**：仅存 2 个非零元素（$2b\text{ bits}$）；每个非零元在 4 个槽位中的索引需 $\log_2 4 = 2\text{ bits}$，共 $2 \times 2 = 4\text{ bits}$ 元数据。
3. **推理阶段显存压缩比**：

$$\rho_{\text{infer}}(b) = \frac{2b + 4}{4b} = \frac{1}{2} + \frac{1}{b}$$

代入 FP16（$b = 16$）得 $\rho_{\text{infer}}(16) = \frac{1}{2} + \frac{1}{16} = \mathbf{\frac{9}{16} = 56.25\%}$。

4. **训练阶段显存代价**：前向 $Y = XW^T$ 需压缩态 $W_{\text{comp}}$（占 $\frac{9}{16}$），反向权重/激活梯度需沿转置轴独立重排的压缩态 $W^T_{\text{comp}}$（再占 $\frac{9}{16}$），两者合计：

$$\rho_{\text{train}}(16) = \frac{9}{16} + \frac{9}{16} = \mathbf{\frac{9}{8} = 112.5\%}$$

因此 2:4 稀疏训练主要获取的是**算力加速**而非显存压缩，且必须满足系统收益不等式 $T(\text{sparsify}) + T(\text{sparse\_mm}) < T(\text{dense\_mm})$。

5. **右操作数稀疏化变换**：由于 Sparse Tensor Core 硬件限定仅**左操作数**可稀疏，PyTorch 线性层 $Y = XW^T$ 利用恒等式 $XW^T = (WX^T)^T$ 翻转乘法顺序，再由 `torch.compile` 将外围转置融合进后续算子。

</div>

![cuSPARSELt 2:4 稀疏流水线：通过 cusparseLtSpMMAPrune 与 cusparseLtSpMMACompress 离线压缩矩阵 A，再于热循环中反复调用 cusparseLtMatmul](/assets/images/lecture_011/cusparselt_workflow.png)

### <span class="step-badge">Step 2</span> 端到端实测：推理 vs 训练与 Block Sparsity

在 SAM ViT-H 图像编码器（`bs = 32`）上，2:4 稀疏结合 `torch.compile` + SDPA 达成最高吞吐（`23.03 img/s`）与最低显存（`28.0 GB`），但未经重训练的朴素幅值剪枝使 COCO val 精度从 `0.5842` 降至 `0.5331`；而一旦配合标准剪枝后重训练配方，ResNet-50 / BERT-Large / FairSeq 等模型均可无损恢复甚至微升精度。

![SAM ViT-H 图像编码器端到端基准：对比 FP16 基线、torch.compile、SDPA、INT8 量化与 2:4 稀疏的速度、显存与精度权衡](/assets/images/lecture_011/sam_vith_benchmark.png)

下图清晰区分了 2:4 稀疏在推理（离线压缩一次）与训练（前向调用 `xops.sparsify24` 同步产出前向与反向双路压缩态）的执行路径差异：

![2:4 稀疏推理与稀疏训练执行架构对比：训练期需同时产出压缩权重与转置压缩权重供给反向 cslt_mm](/assets/images/lecture_011/sparse24_infer_vs_train.png)

对于更高稀疏度（$80\%\text{–}90\%$）的 **Block Sparsity**，ViT-L MLP 微基准揭示了一条硬性硬件门槛：只有当 `blocksize >= 32` 时，单个非零块才能匹配 Tensor Core Tile 宽度实现正加速（`blocksize = 64`、$90\%$ 稀疏下 MLP 1 达 **$2.202\times$**；而 `blocksize = 8` 时暴跌至 $0.007\times$）。

{% details 思考题 2：如果将 2:4 稀疏应用于 FP8（8-bit）权重，推理阶段的显存占比是多少？相比 FP16 变大了还是变小了？ %}
**解答**：
代入公式 $\rho_{\text{infer}}(b) = \frac{1}{2} + \frac{1}{b}$，令 $b = 8$：

$$\rho_{\text{infer}}(8) = \frac{1}{2} + \frac{1}{8} = \frac{5}{8} = 62.5\%$$

虽然相对占比从 FP16 的 $56.25\%$ 上升到 $62.5\%$（因为每 2 个非零元固定的 4-bit 元数据开销占比翻倍），但**绝对存储字节数**仍由每 4 元素 $36\text{ bit}$（FP16 2:4）进一步压缩至 $20\text{ bit}$（FP8 2:4），相当于等效 $5\text{ bit/参数}$！
{% enddetails %}

---

## 三、量化训练：低比特优化器、随机舍入与缩放轴冲突（Lecture 30）

### <span class="step-badge">Step 1</span> 低比特优化器：为什么必须在 Shared Memory 融合 Q/DQ？

对于 8B 参数模型，Adam 的两个 FP32 动量状态占据 $8\times 10^9 \times 2 \times 4\text{ B} = 64\text{ GB}$，压缩至 8-bit 可直接降至 **16 GB**（4-bit 仅 **8 GB**）。但优化器更新属于极低算术强度的**内存带宽受限算子**：
- 若先启动一个核函数将 8-bit 状态反量化写回 Global Memory（FP32），再启动 Adam 核函数读写，不仅带宽翻倍，峰值显存也会瞬间退回 64 GB。
- 正确设计是在**单个融合核函数的 Shared Memory / 寄存器内**完成 `Load int8 → DQ(FP32) → Adam Update → Q(int8) → Store int8`；为保证块内局部计算缩放因子 `amax` 无需跨 Block 全局归约，必须采用**小 Block-Size 分块量化**。

### <span class="step-badge">Step 2</span> 随机舍入（Stochastic Rounding）的无偏期望与位操作推导

当去掉 FP32 Master Weight 直接更新低比特权重时，极小的学习率更新量（如 INT8 下 `1 + 0.1` 或 BF16 下 `256 + 1`）会被确定性最近舍入全部抹零，导致训练停滞。

<div markdown="1" class="formula-card">
<p class="box-label">证明 · 随机舍入无偏性、方差上界与 FP32→BF16 位运算等价性</p>

1. **无偏性与方差**：设实数 $x$ 位于相邻可表示格点 $a$ 与 $a + \Delta$ 之间，记归一化小数部分 $p = \frac{x - a}{\Delta} \in [0, 1)$。随机舍入定义随机变量：

$$\text{SR}(x) = \begin{cases} a + \Delta & \text{以概率 } p \\ a & \text{以概率 } 1 - p \end{cases}$$

其数学期望严格等于原值 $x$，方差有界：

$$\mathbb{E}[\text{SR}(x)] = p(a + \Delta) + (1 - p)a = a + p\Delta = x$$

$$\text{Var}(\text{SR}(x)) = p(1 - p)\Delta^2 \le \frac{\Delta^2}{4}$$

因此，经过 $N$ 步独立微小更新 $\delta$，期望累积增量严格为 $N\delta$，彻底消除权重更新下溢。

2. **FP32 → BF16 位运算极速随机舍入推导**：
   由于 BF16 精确对应 FP32 32-bit 二进制表示的**高 16 位**，被截断的低 16 位无符号整数 $r_{\text{frac}} = \text{bits}(x) \mathbin{\&} \texttt{0xFFFF} \in [0, 2^{16}-1]$ 恰好线性代表了当前 Binade 内的小数偏移比例 $p = r_{\text{frac}} / 2^{16}$！
   生成 16 位均匀随机整数 $u \in [0, 2^{16}-1]$，则事件 $\{u < r_{\text{frac}}\}$ 发生的概率恰好为：

   $$P(u < r_{\text{frac}}) = \frac{r_{\text{frac}}}{2^{16}} = p$$

   更妙的是，若直接将原始 `int32` 加上随机低 16 位整数 $u$ 再清零低 16 位：

   $$\text{bits}_{\text{out}} = (\text{bits}(x) + u) \mathbin{\&} \texttt{0xFFFF0000}$$

   当且仅当 $r_{\text{frac}} + u \ge 2^{16}$（等价于 $(2^{16}-1 - u) < r_{\text{frac}}$，同样以精确概率 $p$ 发生！）时，低 16 位加法自然向第 16 位产生硬件进位 `+0x10000`——连 `torch.where` 分支都可省去，且跨 Binade 尾数全 1 溢出时会自动正确进位到指数域！

</div>

### <span class="step-badge">Step 3</span> 低比特混合精度训练的缩放轴冲突

<div class="compare-grid">
  <div markdown="1" class="compare-card">
    <h4>前向：$Y = X W^T$</h4>
    若输入 $X_{(m,k)}$ 采用 **Row-wise** 缩放（沿 $m$），权重 $W_{(n,k)}$ 采用 **Row-wise** 缩放（即 $W^T_{(k,n)}$ 的 **Col-wise** 缩放，沿 $n$），则内积沿 $k$ 规约时每项共享相同的 $s_X[i]\cdot s_W[j]$，可完美提至 Epilogue 乘回。
  </div>
  <div markdown="1" class="compare-card">
    <h4>反向：$G_X = G_Y W$</h4>
    此时 $W_{(n,k)}$ 的行维 $n$ 变成了**内积规约轴**！若 $W$ 仍复用前向的 Row-wise 缩放向量 $s_W[n]$，求和 $\sum_n g_{in} (s_W[n] q^w_{nj})$ 中缩放因子随规约变量 $n$ 变化，**无法提出求和外**。必须改用 Tensor-wise、Block-wise（如 Jetfire / MXFP）或重新沿 $k$ 维量化。
  </div>
</div>

在极低比特训练中，利用 **直通估计器（STE）** 绕过不可导的离散取整，配合 **BitNet b1.58**（三值权重 $\{-1,0,1\}$ + Per-Token INT8 激活）既可直接跑在 INT8 Tensor Core 上，又能将 FSDP 的权重 All-Gather 通信量压缩至 2-bit。

{% details 思考题 3：在 FP8 混合精度训练中，Delayed Scaling（延迟缩放）相比 Dynamic Scaling（动态缩放）节省了什么开销，又引入了什么数值风险？ %}
**解答**：
- **节省的开销**：Dynamic Scaling 在每次前向/反向转换张量为 FP8 前，都必须先扫描整个张量做一次全局归约求出当前步的 `amax`，多引入一次全局内存读写（或核函数同步）；Delayed Scaling 直接沿用前若干迭代历史窗口中记录的 `amax` 计算当前步缩放因子，允许直接融合进前驱算子的输出 Epilogue，零额外扫描。
- **引入的风险**：当某一步突然出现激活或梯度尖刺（Spike），真实 `amax` 远超历史缓存值时，Delayed Scaling 会将大量大值截断饱和（Clipping/Overflow），引起短暂精度损失甚至训练发散。细粒度块缩放（如 Per-Block / MXFP）因无需全张量归约，天然可直接在寄存器/SMEM 内低开销实现实时 Dynamic Scaling。
{% enddetails %}

---

## 四、低比特核函数：W4A16 Roofline 推导与极致位解包（Lecture 38）

### <span class="step-badge">Step 1</span> 推导 W4A16 算术强度与 Batch Size 盈亏平衡点

为什么 LLM 自回归解码（Decode）阶段即使不使用 INT4 Tensor Core、仅仅把权重压成 4-bit 并在寄存器内反量化回 FP16 计算（**W4A16**），就能获得接近 $4\times$ 的实测加速？答案藏在 Roofline 模型的算术强度推导中。

<div markdown="1" class="formula-card">
<p class="box-label">核心推导 · W4A16 解码算术强度与计算/带宽拐点 $B^*$</p>

考察 LLM 线性层矩阵乘 $Y = X W$，其中激活 $X \in \mathbb{R}^{B \times K}$（FP16，每元素 $2\text{ B}$），权重 $W \in \mathbb{R}^{K \times N}$（每元素 $b_w\text{ B}$：FP16 取 $b_w = 2$，INT4 取 $b_w = 0.5$，忽略约 $3\%$ 的分组缩放因子元数据），输出 $Y \in \mathbb{R}^{B \times N}$。

1. **总浮点运算量**：

$$\text{FLOPs} = 2 B K N$$

2. **总全局内存搬运量**：

$$\text{Bytes} = b_w K N + 2 B K + 2 B N$$

3. **算术强度（Arithmetic Intensity, FLOP/Byte）**：

$$I(B) = \frac{2 B K N}{b_w K N + 2 B (K + N)} = \frac{2 B}{b_w + \frac{2B}{N} + \frac{2B}{K}}$$

在典型 LLM 隐藏维（$K, N \ge 4096$）且解耦小 Batch（$B \ll K, N$）条件下，权重搬运占绝对主导，上式简化为：

$$I(B) \approx \frac{2 B}{b_w}$$

4. **求解硬件 Roofline 盈亏平衡 Batch Size $B^*$**：
   以 **NVIDIA H100 SXM** 为例，FP16 Tensor Core 峰值算力 $P_{\text{peak}} = 989.4\text{ TFLOPS}$，HBM3 带宽 $\text{BW} = 3.35\text{ TB/s}$，硬件算力/带宽脊点（Ridge Point）为：

   $$I_{\text{ridge}} = \frac{989.4 \times 10^{12}}{3.35 \times 10^{12}} \approx \mathbf{295.3\text{ FLOP/Byte}}$$

   令 $I(B^*) = I_{\text{ridge}}$，解得：

   $$B^* \approx \frac{b_w}{2} \cdot I_{\text{ridge}}$$

   - **FP16 基线（$b_w = 2$）**：$B^*_{\text{FP16}} \approx \mathbf{295}$。当 $B < 295$ 时完全受限于 HBM 带宽。
   - **W4A16（$b_w = 0.5$）**：$B^*_{\text{W4A16}} \approx 0.25 \times 295 \approx \mathbf{74}$。

**工程判据**：
- 当 **$B \le 74$**（绝大多数在线低延迟 Decode 场景）：W4A16 与 FP16 均处于带宽受限区，但 W4A16 将权重 HBM 读取量缩减至 $1/4$，只要寄存器解包能被 MMA/访存隐藏，即可获得近 **$4\times$ 实测加速**。
- 当 **$B > 74$**：W4A16 率先撞上 FP16 Tensor Core 算力天花板，加速比逐步收敛至 $1\times$（接近 $B=295$ 时反量化 ALU 开销甚至可能使其略慢于纯 FP16）；此时必须改用 **W4A8 / W8A8** 以将算力天花板也翻倍！

</div>

### <span class="step-badge">Step 2</span> 量化域点积、Bitpacking 与 GPU Magic Bias 零 `I2F` 解包

<div markdown="1" class="formula-card">
<p class="box-label">位级推导 · 仿射整数点积与 GPU INT4 → FP16 Magic Bias 魔数构造</p>

1. **仿射量化分组点积（Lecture 38）**：设激活 $v_i^a = s^a(q_i^a - z^a)$、第 $g$ 组权重 $v_i^w = s_g^w(q_i^w - z_g^w)$（每组含 $n_g$ 个元素），则：

$$v^a \cdot v^w = \sum_{g=1}^{G} s^a s_g^w \left[ \left(\sum_{i\in g} q_i^a q_i^w\right) - z_g^w \left(\sum_{i\in g} q_i^a\right) - z^a \left(\sum_{i\in g} q_i^w\right) + n_g z^a z_g^w \right]$$

其中 $\sum q_i^w$ 离线预计算，$\sum q_i^a$ 在动态激活量化时顺带算出，内循环保持纯整数算术。

2. **GPU 零 `I2F` 快速解包（Marlin / FasterTransformer Magic Bias 技巧）**：
   在 FP16（E5M10，偏置 $B=15$）中，二进制十六进制数 `0x6400` 对应符号 $s=0$、指数 $e = \texttt{11001}_2 = 25$、尾数 $m = 0$，即：

   $$\text{FP16}(\texttt{0x6400}) = 2^{25 - 15} \cdot 1.0 = 2^{10} = 1024.0$$

   关键性质：在区间 $[1024, 2048)$ 内，FP16 的最小步长恰好为 $\text{ULP}(1024) = 2^{10 - 10} = \mathbf{1.0}$！
   因此，将任意 4-bit 无符号整数 $q \in [0, 15]$ 直接按位或（OR）进 `0x6400` 的最低 4 位，无需调用昂贵的整数转浮点指令 `I2F`，硬件直接将其视作精确的 FP16 浮点数 $1024.0 + q$：

   $$\text{half}(\texttt{0x6400} \mid q) - 1024.0 = (1024.0 + q) - 1024.0 = \text{float16}(q)$$

   在 32-bit 寄存器中，配合单条 `prmt.b32` 字节重排与 `lop3.b32` 三输入位逻辑指令（单周期同时执行 `(reg & 0x000F000F) | 0x64006400`），再用一条 `fma.f16x2` 同时完成减去 `1024.0 + z` 并乘以组缩放因子 $s_g$，即可在极少指令周期内把 2 个 INT4 并行反量化为 `half2` 喂给 Tensor Core！

</div>

而在 ARM CPU 端（Lecture 38 `torchao` / ExecuTorch 通用 1–8 bit 核函数），位打包排布同样决定生死：将 8 个 3-bit 权重打包进 3 字节时，**Format 2**（优先在每字节内完整存放 2 个 3-bit 值，将跨字节切片集中）把指令数从 Format 1 的 **36 条（13 SHIFT + 15 AND + 8 OR）** 压降至 **19 条（7 SHIFT + 10 AND + 2 OR）**，带来 **1.60×** 解包提速与 **1.23×** 端到端 Llama 3.1 8B Decode 提速（M1 Mac Pro 6 线程下 2-bit 达 27.02 tok/s、3-bit ExecuTorch 达 22.25 tok/s，模型仅 3.46 GiB）。同时采用 **Valpacking** 交错连续存储，与 GPU 端 Marlin 的离线 Fragment 预重排异曲同工。

---

## 五、Turing INT8 Tensor Core 六步指令级演进（Lecture 42）

本节浓缩 Erik Schultheis 在 Quadro RTX 4000（Turing TU104，`sm_75`，INT8 SOL $\approx 114\text{ TOPS}$，$n = 15040$）上的完整调优路线。即使不手写内联 PTX（`mma.sync.aligned.m8n8k16` / `ldmatrix`），仅靠分析 Nsight Compute 停顿并重构内存与布局，也能将 WMMA 性能拉升 **$7.82\times$**：

<div markdown="1" class="intuition-box">
<p class="box-label">六步演进全景 · 从 1482.5 ms 到 178.3 ms</p>

- <span class="step-badge">Step 1</span> **Naive Row-Major WMMA（1482.5 ms, <4% SOL）**：矩阵 $B$ 沿 $K$ 维跨步读取导致严重非合并访存，Load/Store 队列打满，引发巨量 `LG-Throttle` 停顿。
- <span class="step-badge">Step 2</span> **预处理转置 $B^T$（6.2 + 922.2 ms, 1.60×）**：以 $O(n^2)$ 预处理换取 $O(n^3)$ 合并读取。*Profiling 陷阱*：每 Selected Cycle 的 `LG-Throttle` 比例未降，是因为总指令数分母大幅缩小。
- <span class="step-badge">Step 3</span> **Warp 级 $3\times 3$ 寄存器复用（513.2 ms, 2.85×）**：每 Warp 加载 6 个输入 Fragment 计算 9 个输出 Fragment，计算访存比从 $\frac{1}{2}$ 暴增 $3\times$ 至 $\frac{3}{2}$；但 $72+$ 累加寄存器压低了 Occupancy。
- <span class="step-badge">Step 4</span> **Shared Memory 跨 Warp 复用（331.9 ms, 4.39×）**：9 warps/block 协同处理 $144\times 144$ 大分块并用 `int4` 向量化写入 SMEM；Throttle 停顿消失，但要求 2 并发 Block 隐藏 `__syncthreads()` 引发了 **Register Spilling**，且每次 `load_matrix_sync` 从 SMEM 反复做寄存器重排。
- <span class="step-badge">Step 5</span> **Direct 向量化跳过内循环重排（193.8 ms, 7.45×）**：利用 Fragment 内部布局在单次运行期恒定的性质，用 `mma_store_direct` / `mma_load_direct`（64-bit `int2` 线性读写）取代内循环 `load_matrix_sync`，彻底根除 Register Spilling 与 Short Scoreboard 停顿。
- <span class="step-badge">Step 6</span> **Pre-Swizzle 上提至 $O(n^2)$ 预处理核函数（11.2 + 178.3 ms, 7.82×, ~40% SOL）**：由独立核函数 `swizzle_kernel_a` 预先完成布局重排，主 GEMM 恢复全局内存纯线性向量化加载，消除 Long Scoreboard 停顿。

</div>

{% details 思考题 4：为什么 Freivalds 算法能用 $O(n^2)$ 复杂度校验 $O(n^3)$ 的 INT8 矩阵乘 $C = AB$？随机向量 $x \in \{0,1\}^n$ 单次校验漏检错误的概率上界是多少？ %}
**解答**：
1. **复杂度**：计算 $v = Bx$ 为 $O(n^2)$，再计算 $u = Av = A(Bx)$ 为 $O(n^2)$，同时计算 $w = Cx$ 为 $O(n^2)$，最后比较 $u \stackrel{?}{=} w$ 为 $O(n)$，总计 $O(n^2)$。
2. **漏检概率证明**：设误差矩阵 $D = C - AB \neq 0$，则必存在非零行 $i$ 与非零元素 $d_{ij} \neq 0$。当 $x \in \{0,1\}^n$ 独立均匀随机选取时，$(Dx)_i = d_{ij} x_j + \sum_{l \neq j} d_{il} x_l = 0$。固定其余所有分量 $x_{l\neq j}$，使该等式成立的 $x_j \in \{0, 1\}$ 最多只有 1 个解，因此单次漏检概率 $P(Dx = 0 \mid D \neq 0) \le \frac{1}{2}$。重复独立测试 $k = 20$ 次，漏检概率即可压低至 $2^{-20} < 10^{-6}$！
{% enddetails %}

---

<div markdown="1" class="takeaway">
**全章硬件工程核心结论（Takeaways）**

1. **数值与硬件协同**：缩减位宽的尽头不是消灭动态范围，而是缩小缩放块粒度（Per-Tensor → MXFP 32 → NVFP4 16）并给缩放因子保留足够尾数精度（E4M3 优于 E8M0）。
2. **警惕隐性累加精度**：无论低比特训练还是推理，Softmax、主权重更新（或启用无偏随机舍入）以及长 $K$ 维 Tensor Core 归约（防 Hopper FP8 WGMMA 14-bit 截断）都必须严格守护累加精度。
3. **稀疏看结构与生命周期**：2:4 半结构化稀疏在推理端兼得 $2\times$ 峰值算力与 $9/16$ 显存压缩；在训练端因需运行时双路压缩（$9/8$ 显存）仅取算力红利，必须满足 $T(\text{sparsify})+T(\text{sparse\_mm}) < T(\text{dense\_mm})$。
4. **低比特算子分水岭**：在 Roofline 拐点 $B^* \approx \frac{b_w}{2} I_{\text{ridge}}$ 以下（LLM Decode），W4A16 靠缩减权重 HBM 流量 + `lop3`/`prmt`/Magic Bias 无 `I2F` 解包获近 $4\times$ 加速；超过 $B^*$ 则需切入 W4A8/W8A8/FP8 Tensor Core。
5. **布局重排外提原则**：无论 CPU Valpacking、GPU Marlin 离线重排还是 Turing INT8 `swizzle_kernel_a`，将 $O(n^2)$ 的非规整布局转换彻底移出 $O(n^3)$ 的主计算热循环，永远是逼近硬件 Speed-of-Light 的最高杠杆。
</div>
