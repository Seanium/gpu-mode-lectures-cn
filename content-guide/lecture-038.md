在端侧设备（智能手机、轻薄本与边缘节点）部署大语言模型时，**ARM CPU 并不是“GPU 的低配替代品”，而是一类具有独特微架构约束的高带宽 SIMD 计算平台**。本精学指南从硬件底层出发，将 Lecture 38（Scott Roy，TorchAO）的低比特 ARM 核函数体系拆解为四条核心主线：**移动 LPDDR5 内存 Roofline 建模**、**ARM NEON `SDOT` / `I8MM` (`SMMLA`) 寄存器级吞吐数学**、**无分支 4-bit / 3-bit 位解包与 Valpacking 内存重排**，以及 **L1/L2 多级分块与 big.LITTLE 多核调度工程实践**。

---

## 1. 系统全局定位与端侧 LLM Decode Roofline 建模

在 GPU 上执行批量推理（Batch Size = 64–256）时，矩阵乘法经常处于 Compute-Bound 区域；但在端侧手机或个人电脑上运行本地对话助手时，并发数几乎恒为 **$B = 1$**。此时 Transformer 的两个阶段在硬件瓶颈上呈现极端分裂：

- **Prefill 阶段（Prompt 处理）**：激活矩阵形状为 $M \times K$（$M = L_{\text{prompt}} \gg 1$），权重在 $M$ 个 token 间复用，属于 **GEMM（计算受限或 L2/L3 缓存受限）**。
- **Decode 阶段（逐 Token 生成）**：激活退化为 $1 \times K$ 向量，每生成一个新 token 都必须将整个模型的权重矩阵完整流式读取一遍，且每个权重字节仅参与 2 次浮点/整数运算（1 次乘法 + 1 次加法）。算术强度（Arithmetic Intensity）被锁死在极低水平：

$$\text{AI}_{\text{GEMV}}(b\text{-bit}) = \frac{2 \cdot K \cdot N}{K \cdot N \cdot \frac{b}{8} + (K + N) \cdot S_{\text{act}}} \approx \frac{16}{b}\;\text{Ops/Byte}$$

对于 FP16 权重（$b = 16$），算术强度仅为 **1 Ops/Byte**；压缩至 INT4（$b = 4$）后提升至 **4 Ops/Byte**；即便压缩至 2-bit（$b = 2$），也只有 **8 Ops/Byte**——远低于现代 ARM 大核数十至上百 Ops/Byte 的机器拐点（Ridge Point）。

### 1.1 移动 LPDDR5 内存带宽上的 Token/s 理论上限

在纯粹的内存带宽受限区间内，Decode 吞吐率（tokens/sec）严格受限于片外 DRAM 有效带宽 $\text{BW}_{\text{eff}}$ 与单步所需搬运的总字节数之比：

$$\text{tok/s} \le \frac{\text{BW}_{\text{eff}}}{S_{\text{weights}} + S_{\text{KV}}}$$

其中，采用分组大小（Group Size）为 $g_s$ 的 $b$-bit 量化模型（参数量 $P$），其权重与量化元数据总字节数为：

$$S_{\text{weights}} = P \cdot \left( \frac{b}{8} + \frac{S_{\text{scale}} + S_{\text{zero}}}{g_s} \right)$$

以 **Llama 3.1 8B**（有效线性层与词表参数约 $8.03 \times 10^9$）采用 **4-bit 量化（$g_s = 128$，每组 2 字节 FP16 scale + 0.5 字节零点，加上未量化的 Norm/偏置与部分高精度层）** 为例，总模型体积 $S_{\text{weights}} \approx 4.47\;\text{GiB} \approx 4.80\;\text{GB}$（与课件 Slide 8 的 ExecuTorch `.pte` 实测值 4.47 GiB 吻合）。忽略短上下文时的 KV Cache，不同 ARM 硬件平台的 Roofline 理论极限对比如下：

| ARM 硬件平台 | 内存架构与理论峰值带宽 $\text{BW}_{\text{peak}}$ | 4-bit 8B 模型理论极限（100% 峰值） | 典型 CPU 实测有效带宽利用率（60%–75% 或受限于单集群总线） | 预期实际 Decode 速度区间 |
| --- | --- | ---: | --- | ---: |
| 主流移动 SoC（LPDDR5-6400 4ch） | ~51.2 GB/s | ~10.7 tok/s | 35–42 GB/s（~70–80%） | **7–9 tok/s** |
| 旗舰移动 SoC（Snapdragon 8 Gen 3/Elite, LPDDR5X） | 77–100 GB/s | 16.0–20.8 tok/s | 55–75 GB/s（~70–75%） | **11–16 tok/s** |
| Apple M1 Pro（10-core，课件 Slide 8 实测平台） | 200 GB/s（统一内存，CPU+GPU 共享） | 41.7 tok/s（全片峰值） | CPU 6 线程实测 ~93.6 GB/s（~47%） | **19.5 tok/s（实测 19.51）** |
| Apple M1/M2/M3 Max（高带宽统一内存） | 400 GB/s（统一内存） | 83.3 tok/s（全片峰值） | CPU 单侧内存通道约 150–220 GB/s；Metal GPU 可达 ~320 GB/s | **CPU ~32–45 tok/s；GPU ~65+ tok/s** |

<div class="callout" markdown="1">
<strong>硬件微架构洞察：为什么 1-bit（24.18 tok/s）反而慢于 2-bit（27.02 tok/s）？</strong>
观察 Slide 8 中 Apple M1 Pro（6 线程）的实测曲线：从 7-bit（7.48 GiB, 8.16 tok/s）降至 3-bit（3.46 GiB, 21.01 tok/s），速度几乎与模型体积成反比，符合典型的 <strong>Memory-Bound Roofline</strong>。但当位宽进一步降至 1-bit（1.46 GiB）时，<code>torch.compile</code> 速度反而从 2-bit 的 27.02 tok/s 跌至 24.18 tok/s，有效权重带宽骤降至 35.3 GiB/s。这是因为在极低位宽下，<strong>权重搬运时间已压缩到与两个固定开销相当</strong>：
1. <strong>位解包与指令发射瓶颈（Compute/Unpack-Bound）</strong>：1-bit 解包需要为每个字节展开 8 个独立的 INT8 通道（扩展比 8×），指令数占比大幅抬升；
2. <strong>阿姆达尔定律下的非量化长尾</strong>：FP16/BF16 的 Attention KV Cache 读写、RoPE、RMSNorm、动态 INT8 激活量化以及框架调度时间不随权重位宽缩小而减少，最终封死了 1-bit 的提速上限。
</div>

---

## 2. 精度格式、分组仿射量化与整数域点积展开

在深入了解 ARM 整数指令之前，先通过下方交互工具直观对比现代 AI 常用的浮点比特分配（Sign / Exponent / Mantissa）与动态范围特性，从而理解为何 **没有原生 FP8/FP4 Tensor Core 的 ARM CPU 必须依靠“INT8 动态激活 + 1–8 bit 仿射整数权重”** 来兼顾精度与硬件吞吐。

<div data-widget="gm-quant-bits"></div>

与 GPU（Hopper/Blackwell）拥有原生 FP8/FP4 硬件矩阵乘单元不同，当前绝大多数部署在手机、笔记本与云端的 ARMv8/ARMv9 CPU 仅配备高吞吐的 **INT8 点积/矩阵扩展指令**（`SDOT`、`UDOT`、`SMMLA`），而缺乏原生 FP4 或低比特浮点算术单元。因此 TorchAO 选择了 **`DA8Wx`（Dynamic Activation 8-bit, Weight $x$-bit）** 方案：

- **激活侧（Online Dynamic Per-Token INT8）**：推理时针对每个 token 的激活向量 $v^a \in \mathbb{R}^K$ 动态计算 $\min / \max$ 得到每行共享的 $s^a, z^a$，将其量化为 8-bit 整数 $q_i^a$。相比静态量化，动态量化几乎无损保留了 LLM 激活中的离群值（Outliers）动态范围。
- **权重侧（Offline Groupwise $x$-bit）**：按每组 $g_s$ 个元素（如 32 或 128）独立存储 FP32/FP16 缩放因子 $s_g^w$ 和可选的 $x$-bit 零点 $z_g^w$，显著降低低比特截断误差。

### 2.1 分组仿射点积的零点折叠推导（Slide 4 完整拆解）

将激活反量化式 $v_i^a = s^a(q_i^a - z^a)$ 与权重反量化式 $v_i^w = s_g^w(q_i^w - z_g^w)$ 代入 FP32 点积，并按权重分组 $g = 1, \dots, G$（每组大小 $g_s = K / G$）重组：

$$v^a \cdot v^w = \sum_{g=1}^{G} s^a s_g^w \sum_{i \in \mathcal{I}_g} \left( q_i^a - z^a \right)\left( q_i^w - z_g^w \right)$$

展开括号内的 4 项乘积，并将组内不依赖索引 $i$ 的标量因子 $z^a, z_g^w$ 全部提出求和号外：

$$v^a \cdot v^w = \sum_{g=1}^{G} s^a s_g^w \left[ \underbrace{\sum_{i \in \mathcal{I}_g} q_i^a q_i^w}_{\text{项 (1): 核心 INT8 点积}} - \underbrace{z_g^w \sum_{i \in \mathcal{I}_g} q_i^a}_{\text{项 (2): 激活组和修正}} - \underbrace{z^a \sum_{i \in \mathcal{I}_g} q_i^w}_{\text{项 (3): 权重组和修正}} + \underbrace{g_s\, z^a z_g^w}_{\text{项 (4): 常数偏置}} \right]$$

观察这 4 项在系统全生命周期中的计算归属与复杂度降阶：

| 展开项 | 代数表达式 | 计算时机与归属函数 | 内循环热路径代价 |
| --- | --- | --- | --- |
| **项 (1)** | $\sum_{i \in \mathcal{I}_g} q_i^a q_i^w$ | 微核热路径（`kernel`） | $O(g_s)$：由 `SDOT` / `SMMLA` 硬件指令高速累加至 INT32 |
| **项 (2)** | $-z_g^w \sum_{i \in \mathcal{I}_g} q_i^a$ | $\sum q_i^a$ 在 `prepare_activation_data` 一次性算出，被 $N$ 列复用 | 每组仅需 **1 次整数乘减**（对称权重 $z_g^w = 0$ 时直接消除） |
| **项 (3)** | $-z^a \sum_{i \in \mathcal{I}_g} q_i^w$ | $\sum q_i^w$ 在 `prepare_weight_data` 离线预计算并随权重存储 | 每组仅需 **1 次整数乘减**（对称激活 $z^a = 0$ 时直接消除） |
| **项 (4)** | $+g_s\, z^a z_g^w$ | 可与项 (3) 合并或每组执行 1 次标量乘加 | 可直接折叠入每组 INT32 累加器初值，零额外循环开销 |

进一步地，在 **对称激活（$z^a = 0$）且对称权重（$z_g^w = 0$）** 的特例下，后三项全部消失，内积退化为最简形式 $\sum_{g=1}^{G} (s^a s_g^w) \sum_{i \in \mathcal{I}_g} q_i^a q_i^w$。这也是为什么 TorchAO 的 24 个 ARM GEMV 微核会专门区分 **`has_weight_zeros = true / false`** 两个编译分支：避免无零点模型白白执行项 (2) 和项 (4) 的加载与乘减指令。

---

## 3. ARM NEON `SDOT` 与 `I8MM` (`SMMLA`) 向量吞吐与寄存器分块

要写出逼近硬件极限的 ARM 低比特核函数，必须精确掌握 ARMv8/ARMv9 SIMD 整数点积与矩阵指令的数据通路和寄存器文件预算。

### 3.1 `SDOT`（ARMv8.2-A DotProd 扩展）：单指令 16 次 INT8 MAC

在没有 `SDOT` 的早期 ARMv8.0 NEON 上，计算 INT8 点积需要先将 `int8` 符号扩展为 `int16`（`vmovl_s8`），做 `int16` 乘加（`vmlal_s8`），再累加到 `int32`（`vpadalq_s16`），指令膨胀严重。ARMv8.2-A 引入的 **`SDOT Vd.4S, Vn.16B, Vm.16B`**（对应 C Intrinsic `vdotq_s32(acc, a, b)`）彻底改变了游戏规则：

- 输入：`Vn` 容纳 **16 个有符号 INT8**（激活），`Vm` 容纳 **16 个有符号 INT8**（解包后的权重），`Vd` 容纳 **4 个有符号 INT32** 累加器。
- 计算：将 128-bit 向量划分为 **4 个 32-bit 通道（Lanes 0..3）**，每个通道内并行完成 4 对 INT8 元素的点积并累加到对应的 INT32 槽位中：

$$\text{Vd}[l] \leftarrow \text{Vd}[l] + \sum_{j=0}^{3} \text{Vn}[4l + j] \cdot \text{Vm}[4l + j], \quad l \in \{0, 1, 2, 3\}$$

```text
ARM NEON SDOT Vd.4S, Vn.16B, Vm.16B (单指令 = 16 MACs = 32 Ops)

Vn (16 x int8):  [ a0  a1  a2  a3 | a4  a5  a6  a7 | a8  a9 a10 a11 | a12 a13 a14 a15 ]
                    x   x   x   x    x   x   x   x    x   x   x   x     x   x   x   x
Vm (16 x int8):  [ w0  w1  w2  w3 | w4  w5  w6  w7 | w8  w9 w10 w11 | w12 w13 w14 w15 ]
                   \_____+_____/    \_____+_____/    \_____+_____/     \______+______/
                         |                |                |                  |
                         v                v                v                  v
Vd (4 x int32):  [   acc[0] +=    |   acc[1] +=    |   acc[2] +=    |    acc[3] +=    ]
                    sum(a0..3*w0..3) sum(a4..7*w4..7) sum(a8..11*...)  sum(a12..15*...)
```

- **单条指令吞吐**：**16 MACs（32 Ops）**。在 Apple M 系列性能核（配备 4 条 128-bit NEON 执行管线）或 ARM Cortex-X3/X4 上，每周期可发射 2–4 条 `SDOT`，单核峰值 INT8 算力高达 **每周期 64–128 Ops**！
- **两种使用姿势**：
  1. **向量-向量点积（GEMV）**：`Vn` 存同一行激活的 16 个连续 $K$ 元素，`Vm` 存同一列权重的 16 个连续 $K$ 元素，沿 $K$ 维不断累加至 `Vd[0..3]`，循环结束时执行一次水平归约 `vaddvq_s32(Vd)` 得到该列的总点积；
  2. **按索引通道复用（Indexed `SDOT Vd.4S, Vn.16B, Vm.4B[idx]`）**：将 `Vm` 的某 1 个 32-bit 槽位（含 4 个激活）广播并与 `Vn` 中 4 个不同输出列的各 4 个权重同时做点积——这正是 Slide 11 **Valpacking** 布局在每步读取 4 个激活同时驱动多列点积的底层硬件映射！

### 3.2 `I8MM` (`SMMLA`, ARMv8.6-A)：单指令 32 次 INT8 MAC 的微矩阵乘

当任务从 Decode（$M = 1$）切换至 Prefill 或小批量推理（$M \ge 2$）时，ARMv8.6-A 引入的 **`I8MM`（Int8 Matrix Multiply）** 扩展指令 **`SMMLA Vd.4S, Vn.16B, Vm.16B`**（对应 C Intrinsic `vmmlaq_s32`）将单指令算力直接翻倍：

- 输入：`Vn` 被硬件解释为 **$2 \times 8$ 的 INT8 矩阵**（2 行激活 $\times$ 8 个 $K$ 维元素），`Vm` 被解释为 **$8 \times 2$ 的 INT8 矩阵**（以列主序/转置布局存储的 2 列权重 $\times$ 8 个 $K$ 维元素）。
- 输出：`Vd` 累加一个 **$2 \times 2$ 的 INT32 矩阵块**（4 个 INT32 元素）：

```text
ARM I8MM SMMLA Vd.4S, Vn.16B, Vm.16B (单指令 = 2x8 x 8x2 = 32 MACs = 64 Ops)

  Vn (2 x 8 int8)                  Vm^T (2 x 8 int8)             Vd (2 x 2 int32)
  +-----------------------+        +-----------------------+     +--------+--------+
  | a[0, 0..7]  (Row 0)   |   X    | w[0..7, 0]  (Col 0)   |  =  | c[0,0] | c[0,1] |
  +-----------------------+        +-----------------------+     +--------+--------+
  | a[1, 0..7]  (Row 1)   |        | w[0..7, 1]  (Col 1)   |     | c[1,0] | c[1,1] |
  +-----------------------+        +-----------------------+     +--------+--------+
```

单条 `SMMLA` 指令用完全相同的 2 个 128-bit 源寄存器输入（共 32 字节），完成 **32 次 MAC（64 Ops）**，相比 `SDOT` 将 **计算/寄存器读取比（Register Reuse）提升 2×**。在此之上，面向数据中心与新一代端侧芯片的 ARM 向量/矩阵演进路线还包括：
- **SVE / SVE2**：支持 128–2048 bit 向量长度无关（VLA）编程（如 AWS Graviton3/4 的 256-bit / 128-bit SVE + `SMMLA`），扩大单指令宽度；
- **SME（Scalable Matrix Extension，如 Apple M4 与 ARMv9.2+）**：引入独立于 NEON 的二维矩阵累加器阵列 `ZA` Tile，支持外积指令 `SMOPA`，单指令执行 $SVL \times SVL$ 级矩阵外积，彻底拉近 CPU 端侧 Prefill 与小尺寸 GPU 的算力差距。

### 3.3 寄存器分块对比：ARM 32×128-bit NEON 寄存器文件 vs GPU Warp Tensor Core

微核分块尺寸 $m_r \times n_r$ 的选择绝非拍脑袋决定，而是由硬件架构的 **架构寄存器总数** 严格约束：

| 维度 | ARMv8/v9 NEON CPU 单核微核 | NVIDIA GPU SM Warp Tensor Core (`mma.sync` / `wgmma`) |
| --- | --- | --- |
| **架构向量寄存器文件** | **32 个 128-bit 寄存器（`v0..v31`，共 512 Bytes）** | 每 SM 65,536 个 32-bit 寄存器（**256 KB**），每线程最多 255 个 32-bit 寄存器 |
| **执行并行模型** | 单线程乱序超标量（OoO）+ 宽 SIMD 向量流水线 | 32 线程锁步 Warp（SIMT）+ 大规模硬件线程切换隐藏访存延迟 |
| **典型 GEMV / GEMM 累加器分块** | GEMV: $m_r = 1, n_r = 4$ 或 $8$；GEMM (`SMMLA`): $m_r = 4, n_r = 8$（占 $16$ 个 `Vd` 寄存器） | 单个 Warp / Warpgroup 计算 $64 \times 64$ 乃至 $64 \times 256$ Tile |
| **寄存器预算核算（以 `SDOT` GEMV $n_r=8$ 为例）** | 8 个累加器 `acc0..7` + 4 个解包权重暂存 + 2 个激活向量 + 2 个掩码/偏置常量 = **16 个向量寄存器**（余 16 个供双缓冲与编译器软件流水） | 需精确控制每线程寄存器数以维持高 Occupancy（避免寄存器溢出至 Local Memory） |
| **核心瓶颈** | 极小寄存器预算下必须避免 **Register Spilling（栈溢出）**，同时塞入位解包临时向量 | Shared Memory Bank 冲突、TMA 异步流水线重叠与 Warp Occupancy 平衡 |

> **关键推导**：在仅有 32 个 NEON 寄存器的条件下，如果将 `SMMLA` GEMM 分块选为 $m_r = 6, n_r = 8$，仅 $2 \times 2$ 累加器就需要 $(6/2) \times (8/2) = 12$ 个寄存器；加上双缓冲解包 4-bit 权重需要 4–8 个临时寄存器、激活加载需要 3 个寄存器、掩码与零点需要 2–3 个寄存器，总需求约 21–26 个寄存器，恰处于安全临界线内。若再盲目增大 $m_r$ 或 $n_r$ 超过 32 个寄存器，编译器将被迫在最内层循环中插入 `STR`/`LDR` 栈溢出指令，导致吞吐断崖式下跌。

---

## 4. 无分支位解包（Bit-Unpacking）与 LUT 查表深入拆解

将低比特权重从内存加载入寄存器后，最致命的错误是用 `for` 循环逐元素做标量移位和条件分支——分支预测失败与标量发射瓶颈会瞬间抹平量化带来的带宽红利。TorchAO 的通用 1–8 bit 解包例程全部采用 **纯 SIMD 无分支位运算（Branchless Bitwise Vectorization）**。

### 4.1 4-bit 紧致打包的无分支 NEON 解包（2 Nibbles / Byte）

假设每个字节存储 2 个 4-bit 无符号偏置权重 $u_i = q_i + 8 \in [0, 15]$（对应对称有符号范围 $q_i \in [-8, 7]$）：低 4 位（Lower Nibble）存偶数位置元素，高 4 位（Upper Nibble）存奇数位置元素（或按 `SDOT` 交错排布的下半段与上半段）。

一次 128-bit 向量加载 `vld1q_u8(w_ptr)` 可直接读入 **16 字节 = 32 个 4-bit 权重**，随后仅需 **3 步无分支向量指令** 即可展开为两个满载的 `int8x16_t` 向量并直接喂给 `vdotq_s32`（`SDOT`）：

```text
内存中连续 16 字节 (含 32 个 4-bit 权重 u0..u31):
packed (uint8x16_t):
Byte:    0         1         2       ...      15
     [u16|u0]  [u17|u1]  [u18|u2]   ...   [u31|u15]
       hi  lo    hi  lo    hi  lo           hi  lo
         |         |         |                |
         +----+----+---------+----------------+
              |                               |
              v                               v
   vandq_u8(packed, 0x0F)            vshrq_n_u8(packed, 4)
   (提取全部 16 个低 4-bit)           (右移 4 位提取全部 16 个高 4-bit)
              |                               |
              v                               v
   lo_u8: [ u0, u1, u2, ..., u15 ]   hi_u8: [ u16, u17, u18, ..., u31 ]
              |                               |
              v                               v
   vsubq_s8(lo_u8, 8)                vsubq_s8(hi_u8, 8)
   (无符号 [0,15] -> 有符号 [-8,7])    (无符号 [0,15] -> 有符号 [-8,7])
              |                               |
              v                               v
   w0_s8: [ q0, q1, ..., q15 ]       w1_s8: [ q16, q17, ..., q31 ]
              |                               |
              +--------> vdotq_s32(acc, a0, w0_s8)
                         vdotq_s32(acc, a1, w1_s8)
```

对应的 ARM NEON C++ 内联代码极致简洁，全程零分支、零跨通道洗牌（假设打包期已按 `lo = 0..15, hi = 16..31` 预先交错排列，即 Valpacking + Bitpacking 协同）：

```cpp
#include <arm_neon.h>

// 解包 16 字节（32 个 4-bit 权重）并与 32 个 INT8 激活完成双路 SDOT 累加
static inline int32x4_t unpack_int4_and_sdot_32(
    int32x4_t acc,
    const uint8_t* w_packed_16b,
    const int8_t* act_32b) {
  const uint8x16_t mask_0f = vdupq_n_u8(0x0F);
  const int8x16_t  bias_8  = vdupq_n_s8(8);

  // 1. 单条 128-bit 向量加载 32 个 4-bit 权重
  uint8x16_t packed = vld1q_u8(w_packed_16b);

  // 2. 无分支位掩码与逻辑右移，拆分为两组 16x uint8
  uint8x16_t lo_u8 = vandq_u8(packed, mask_0f);
  uint8x16_t hi_u8 = vshrq_n_u8(packed, 4);

  // 3. 减去偏置 8 还原有符号 int8 [-8, 7]
  //    注：若使用 UDOT 或将偏置 8 吸收进权重零点 z_g^w，甚至可省去这两条 vsubq_s8！
  int8x16_t w0 = vsubq_s8(vreinterpretq_s8_u8(lo_u8), bias_8);
  int8x16_t w1 = vsubq_s8(vreinterpretq_s8_u8(hi_u8), bias_8);

  // 4. 加载 32 个 INT8 激活并执行两条 SDOT（共 32 MACs = 64 Ops）
  int8x16_t a0 = vld1q_s8(act_32b);
  int8x16_t a1 = vld1q_s8(act_32b + 16);

  acc = vdotq_s32(acc, a0, w0);
  acc = vdotq_s32(acc, a1, w1);
  return acc;
}
```

**极致优化技巧（偏置吸收）**：仔细观察步骤 3 中的 `vsubq_s8(..., 8)`——如果权重本身就带有零点 $z_g^w$，或者将偏置 `8` 合并为统一零点偏移 $z_g'^w = z_g^w + 8$，那么我们可以**直接在打包后的无符号半字节上执行运算，或者将减 8 替换为每组一次的 $-8 \sum_{i \in \mathcal{I}_g} q_i^a$ 修正项**，彻底把最内层循环的 `vsubq_s8` 也砍掉，将 32 个权重的解包成本压低到 **仅 2 条位运算指令**（`AND` + `SHR`）！

### 4.2 非均匀量化（NF4 / Codebook）的无分支 `vqtbl1q_s8` 寄存器查表

针对 Slide 10 提到的**查找表（LUT）量化方案**（例如 QLoRA 的 4-bit NormalFloat NF4 或 k-means 码本量化），4-bit 索引 $u_i \in [0, 15]$ 对应的重构值是非等距分布的，无法通过简单加减还原。

在 ARM NEON 上，16 个 1-byte 码本项恰好完整装入 **1 个 128-bit 寄存器 `int8x16_t lut`**！利用 **`vqtbl1q_s8(lut, idx_u8)`**（底层对应 `TBL Vd.16B, {Vn.16B}, Vm.16B` 指令）：

```cpp
// 无分支 16 路并行寄存器查表：输入 16 个 4-bit 索引 (0..15)，输出 16 个码本 INT8 权重
int8x16_t w0 = vqtbl1q_s8(lut_16_entries, lo_u8);
int8x16_t w1 = vqtbl1q_s8(lut_16_entries, hi_u8);
```

单条 `TBL` 指令在一个向量周期内并行完成 **16 次随机表查**，完全在寄存器堆内执行，**零 L1 Cache 访存、零数据相关分支**，把原本昂贵的 LUT 反量化变成和均匀量化几乎同等轻量的操作。

### 4.3 非 2 次幂位宽打包哲学：为何 3-bit Format 2 提速 1.60×？

回到 Slide 7 的 3-bit 案例（8 个 3-bit 权重装入 3 字节）。对比 Format 1 与 Format 2 可以提炼出一条普适的 **SIMD Bitpacking 设计准则**：

> **准则：最大化不跨字节边界的完整元素数量，将跨字节拼接（`OR`）严格限制在极少数余数元素上。**

在 3-bit 打包中：
- **Format 1** 将 8 个元素全部按 `1-bit + 2-bit` 切碎，导致每个元素都需要至少 1 次 `OR` 拼接（共 8 次 `OR`、15 次 `AND`、13 次 `SHIFT`，合计 **36 条位指令**）。
- **Format 2** 敏锐地利用 $8 = 3 + 3 + 2$ 的字节余数结构：让每个字节的低 6 位存放 2 个完整无损的 3-bit 元素（3 个字节共完整容纳 $v_0 \dots v_5$），仅把 $v_6, v_7$ 拆成 `2-bit + 1-bit` 填进 3 个字节的高 2 位缝隙。结果 `OR` 从 8 降至 **2**，总指令从 36 降至 **19**，解包微基准直接加速 **1.60×**，端到端 Llama 3.1 8B 解码提速 **1.23×**。

---

## 5. Valpacking、多级缓存分块与 big.LITTLE 多线程调度

### 5.1 Valpacking 如何消灭跨步访存

Slide 11 展示的 **Valpacking** 解决了“矩阵逻辑维度”与“SIMD 微核消费顺序”之间的错配。假设权重逻辑形状为 $K \times N$，微核每次沿 $N$ 维同时推进 $n_r$ 列（例如 $n_r = 4$ 或 $8$），沿 $K$ 维以步长 $k_r = 4$（对应 `SDOT` 的 4 元素点积）或 $k_r = 16$ 推进：

```text
传统 Row-major 访存（计算 Col 0..1 沿 K 推进）：
  addr(k=0, col=0..1) ---> 跳跃 N 字节 ---> addr(k=1, col=0..1) ---> 跳跃 N 字节 ...
  [缓存行利用率极低：每读 64B Cache Line 只用 2B，硬件预取器难以追踪多流跨步]

Valpacking 重排后（按 [N / nr, K / kr, nr, kr] 物理连续排列）：
  |<--- nr=2 列的 k=0..3 (8个蓝色权重) --->|<--- nr=2 列的 k=4..7 (8个橙色权重) --->|
  [ c0k0 c0k1 c0k2 c0k3 | c1k0 c1k1 c1k2 c1k3 | c0k4 c0k5 c0k6 c0k7 | c1k4 c1k5 c1k6 c1k7 ]
  ^=======================================================================================^
  纯线性地址递增（Unit-Stride Sequential Stream），L1/L2 硬件预取器 100% 命中！
```

当 Valpacking 与 Bitpacking 结合时，4-bit 打包甚至会进一步按 **向量宽度（16 字节 = 32 个半字节）** 做内交错，保证一次 `vld1q_u8` 读出的 `lo_u8` 和 `hi_u8` 恰好对应连续两个 $K$ 块或连续两列，无需额外 `vuzp` / `vzip` 通道重排指令。

### 5.2 两级缓存分块（$m_c \times n_c$ 与 $m_r \times n_r$）与 big.LITTLE 线程陷阱

结合 Slide 5 的顶层/底层双层划分：
- **L2 Cache 与多线程粒度（$m_c \times n_c$）**：在顶层通过 `torchao::parallel_1d` 按输出通道 $N$（对于 GEMV，$M = 1$，因此沿 $N$ 维切分给各线程）划分 $n_c$ 块。每块大小需保证该线程工作集（激活向量 $K$ 字节 + 当前 $K \times n_c$ 权重流窗口）友好驻留于该核的 **私有 L1/L2 Cache** 中，避免不同核之间发生 Cache Line 伪共享（False Sharing）——因此 $n_c$ 应为 $n_r$ 的整数倍且对应输出字节数满足 64-byte（或 Apple Silicon 128-byte）缓存行对齐。
- **ARM KleidiAI 与 TorchAO 生态协同**：ARM 官方开源的 **KleidiAI** 提供了针对 `DotProd`、`I8MM` 与 `SME` 手工排布流水线的极致汇编微核（如 `kai_matmul_clamp_f32_qai8dxp_qsi4cxp`）。借助 TorchAO 的 `ukernel_config`（3 个函数指针：`prepare_activation_data`、`prepare_weight_data`、`kernel`），KleidiAI 可直接作为底层微核插入，无需改动任何 PyTorch / ExecuTorch 上层图编译或模型代码。

<div class="callout" markdown="1">
<strong>工程实战陷阱：ARM big.LITTLE 异构多核的线程池配置（为何 10 核 M1 Pro 只用 6 线程？）</strong>
在移动端 Snapdragon（例如 1×Cortex-X4 + 5×A720 + 2×A520）或 Apple Silicon（Slide 8 的 8 P-cores + 2 E-cores）上，如果直接按逻辑核总数开启全核线程（如 10 线程）并采用均匀静态切分 <code>parallel_1d</code>，性能往往<strong>不升反降</strong>：
<ul>
<li><strong>Straggler 长尾拖累</strong>：能效核（E-core）的 NEON 吞吐率与频率仅为性能核（P-core）的 1/3～1/2，静态均分任务会导致所有 P-core 算完后在屏障处空等 E-core；</li>
<li><strong>内存控制器饱和点</strong>：在 Decode 访存受限阶段，4–6 个 P-core 的未完成访存队列（LFB / MSHR）就足以打满 CPU 集群通往统一内存控制器的带宽配额，继续增加线程只会引入额外的线程唤醒同步开销与操作系统抢占抖动。</li>
</ul>
因此生产部署中应始终将线程数绑定在 <strong>P-core 数量以内（典型为 4–6 线程）</strong>，并优先绑定至性能核集群（如 Android 上的 CPU Affinity 调度）。
</div>

---

## 6. 深度推导与工程自测题

{% details 自测题 1：NEON `SDOT` vs `I8MM` (`SMMLA`) 的寄存器预算与算术强度推导 %}

**题目**：
在支持 ARMv8.6-A `I8MM`（`SMMLA`）且拥有 32 个 128-bit NEON 寄存器（`v0..v31`）的 CPU 上，设计一个对称量化 `A8W4`（INT8 激活，4-bit 打包权重）的 Prefill GEMM 微核，内循环每步沿 $K$ 维推进 $\Delta K = 8$（匹配 `SMMLA` 的 $2 \times 8 \times 8 \times 2$ 矩阵块）。
1. 若选取微核分块 $m_r = 4, n_r = 8$，需要多少个 128-bit 寄存器存放 INT32 累加器？每步 $\Delta K = 8$ 迭代共执行多少条 `SMMLA` 指令及多少次 MAC？
2. 核算每步 $\Delta K = 8$ 迭代需要加载多少字节的激活与 4-bit 打包权重？计算该微核的寄存器级算术强度（Ops/Byte），并与同等内存访问下的 `SDOT`（GEMV，$m_r = 1, n_r = 8$）进行对比。
3. 如果将分块扩大到 $m_r = 8, n_r = 8$，是否会发生寄存器溢出（Register Spilling）？请给出精确寄存器账本。

**参考解析**：
1. **累加器与指令数**：
   - 每条 `SMMLA` 维护一个 $2 \times 2$ 的 INT32 块（占 1 个 128-bit 寄存器）。
   - 对于 $m_r = 4, n_r = 8$，累加器分块数量为 $(4/2) \times (8/2) = 2 \times 4 = \mathbf{8}$ **个 128-bit 寄存器**。
   - 每步 $\Delta K = 8$ 需要对全部 8 个累加器各执行 1 条 `SMMLA`，共 **8 条 `SMMLA` 指令**。
   - 单条 `SMMLA` 执行 $2 \times 8 \times 2 = 32$ 次 MAC（64 Ops），因此每步执行 $8 \times 32 = \mathbf{256\;\text{MACs} = 512\;\text{Ops}}$。
2. **字节读取量与算术强度**：
   - 激活读取：$m_r \times \Delta K = 4 \times 8 = 32$ 个 INT8 = **32 Bytes**（占 2 个 128-bit 寄存器）。
   - 权重读取（4-bit 打包）：$n_r \times \Delta K = 8 \times 8 = 64$ 个 4-bit = **32 Bytes**（仅需 2 次 128-bit 加载，解包为 4 个 128-bit INT8 权重寄存器，复用给 2 组激活行）。
   - 总访存字节数 = $32 + 32 = 64\;\text{Bytes}$，微核级算术强度为：
     $$\text{AI}_{\text{SMMLA}(4\times 8)} = \frac{512\;\text{Ops}}{64\;\text{Bytes}} = \mathbf{8.0\;\text{Ops/Byte}}$$
   - 对比 `SDOT` GEMV（$m_r = 1, n_r = 8, \Delta K = 16$）：每步计算 $1 \times 16 \times 8 = 128\;\text{MACs} = 256\;\text{Ops}$；需读激活 $16\;\text{B}$ + 4-bit 权重 $64\;\text{B} = 80\;\text{B}$，算术强度仅为 $256 / 80 = \mathbf{3.2\;\text{Ops/Byte}}$（且随着 $N$ 增大，激活摊薄后极限仍为 $4.0\;\text{Ops/Byte}$）。可见 `SMMLA` 通过沿 $M$ 维复用解包后的权重，使算术强度翻倍！
3. **$m_r = 8, n_r = 8$ 寄存器溢出分析**：
   - 累加器需求：$(8/2) \times (8/2) = \mathbf{16}$ **个寄存器**；
   - 激活向量（4 组 $2 \times 8$）：**4 个寄存器**；
   - 4-bit 打包权重加载缓冲（2 个）+ 解包后 INT8 权重（4 个，或流式复用至少 2 个）：**4–6 个寄存器**；
   - 位解包掩码 `0x0F` 与偏置 `8`（或 LUT 寄存器）：**2 个寄存器**；
   - 合计：**26–28 个寄存器** $\le 32$！因此 $m_r = 8, n_r = 8$ 在仔细调度下**恰好不溢出**（但若加入双缓冲预取或非对称零点累加，极易触碰 32 寄存器红线；而 $m_r = 8, n_r = 12$ 仅累加器就要 24 个寄存器，必然严重溢出）。

{% enddetails %}

{% details 自测题 2：分组元数据开销与移动 LPDDR5X Decode 速度天花板精确核算 %}

**题目**：
某端侧部署的 7B 参数模型（假设量化覆盖的线性层与 Embedding 总参数 $P = 7.0 \times 10^9$），采用 4-bit 仿射量化（包含 FP16 Scale 2 字节 + INT4 Zero-point 0.5 字节，共 2.5 字节/组）。
1. 分别计算 `group_size = 32` 和 `group_size = 128` 时的有效平均位宽（bits/param）及模型总权重体积（GB）。
2. 在一台配备 LPDDR5X（理论带宽 76.8 GB/s，实测 CPU 多核有效利用率 72%）的旗舰手机上，当上下文长度为 2048 tokens（假设 KV Cache 为 FP16、32 层、GQA 8 个 KV Head、Head Dim = 128）时，分别计算两种 `group_size` 下的理论最高 Decode 速度（tokens/sec）。

**参考解析**：
1. **有效平均位宽与总权重体积**：
   - 每组元数据开销为 $2.5\;\text{Bytes} = 20\;\text{bits}$。
   - 当 $g_s = 32$ 时：
     $$b_{\text{eff}}(32) = 4 + \frac{20}{32} = \mathbf{4.625\;\text{bits/param}}$$
     $$S_{\text{weights}}(32) = 7.0 \times 10^9 \times \frac{4.625}{8} \approx \mathbf{4.047\;\text{GB}}$$
   - 当 $g_s = 128$ 时：
     $$b_{\text{eff}}(128) = 4 + \frac{20}{128} = \mathbf{4.15625\;\text{bits/param}}$$
     $$S_{\text{weights}}(128) = 7.0 \times 10^9 \times \frac{4.15625}{8} \approx \mathbf{3.637\;\text{GB}}$$
   - 可见将 `group_size` 从 32 放宽到 128，可直接节省约 **10.1%** 的模型内存与每步 DRAM 权重流量。
2. **含 KV Cache 的 Decode Roofline 速度上限**：
   - 有效内存带宽：$\text{BW}_{\text{eff}} = 76.8 \times 0.72 = \mathbf{55.30\;\text{GB/s}}$。
   - 2048 tokens 时的 FP16 KV Cache 体积：
     $$S_{\text{KV}} = 2\;(\text{K和V}) \times 32\;(\text{层}) \times 8\;(\text{KV Head}) \times 128\;(\text{Dim}) \times 2048\;(\text{Seq}) \times 2\;(\text{FP16 Bytes}) = 268{,}435{,}456\;\text{Bytes} \approx \mathbf{0.268\;\text{GB}}$$
   - 两种配置下的单步总流量与 Roofline 吞吐上限：
     - $g_s = 32$：总流量 $4.047 + 0.268 = 4.315\;\text{GB}$ $\implies$ $\text{tok/s}_{\max} = 55.30 / 4.315 \approx \mathbf{12.82\;\text{tok/s}}$；
     - $g_s = 128$：总流量 $3.637 + 0.268 = 3.905\;\text{GB}$ $\implies$ $\text{tok/s}_{\max} = 55.30 / 3.905 \approx \mathbf{14.16\;\text{tok/s}}$。
   - **工程启示**：在长上下文（如 16K–32K）场景下，FP16 KV Cache 会膨胀至 2–4 GB，接近甚至超过 4-bit 权重本身，此时必须同步启用 KV Cache 量化（如 INT8/INT4 KV）才能维持高速端侧生成。

{% enddetails %}

{% details 自测题 3：带权重零点的分组量化内循环 Bug 诊断与零点折叠重构 %}

**题目**：
某工程师为带权重零点 $z_g^w \in [-8, 7]$ 的 `DA8W4` 线性层编写了如下 ARM NEON 内层循环片段，试图直接计算分组点积 $\sum_{i \in \mathcal{I}_g} q_i^a (q_i^w - z_g^w)$：

```cpp
// 有严重缺陷的朴素实现：在内层直接做 int8 减法后再 SDOT
int8x16_t z_vec = vdupq_n_s8(z_w_group); // 假设 z_w_group = 6
for (int i = 0; i < group_size; i += 16) {
  int8x16_t w = unpack_4bit_to_s8(w_ptr + i / 2); // 范围 [-8, 7]
  int8x16_t w_adj = vsubq_s8(w, z_vec);           // <-- 隐患所在！
  int8x16_t a = vld1q_s8(act_ptr + i);
  acc = vdotq_s32(acc, a, w_adj);
}
```

请指出上述代码存在的 **两个致命问题**（1 个正确性 Bug、1 个性能浪费），并给出基于 Slide 4 代数展开的正确高效重构方案。

**参考解析**：
1. **致命正确性 Bug（INT8 静默回绕溢出，Wrap-around Overflow）**：
   - 虽然单个 4-bit 权重 $q_i^w \in [-8, 7]$ 与零点 $z_g^w \in [-8, 7]$ 都在 4-bit 范围内，但两者之差 $q_i^w - z_g^w$ 的真实取值范围是 $[-15, +15]$。
   - 若权重存储为 8-bit 或非对称量化时 $q_i^w$ 与 $z_g^w$ 范围更大（例如 7-bit/8-bit 通用内核中 $q_i^w \in [-128, 127]$），`vsubq_s8(w, z_vec)` 极易超出 `int8_t` 表示范围 $[-128, 127]$ 并发生**静默补码回绕**（例如 `-100 - 50 = -150` 回绕成 `+106`），彻底摧毁推理精度！即便在 4-bit 下，若改用无符号半字节 $u_i \in [0, 15]$ 减大零点也可能在类型强转边界出错。
2. **性能浪费**：
   - 在每 16 个元素的最内层热循环中额外插入了 `vsubq_s8` 指令，白白增加了 $g_s / 16$ 条冗余向量指令和关键路径延迟（加重解包与 `SDOT` 之间的 RAW 数据依赖链）。
3. **正确且零额外内循环开销的重构方案（应用 Slide 4 公式）**：
   - 利用 $\sum_{i \in \mathcal{I}_g} q_i^a (q_i^w - z_g^w) = \left(\sum_{i \in \mathcal{I}_g} q_i^a q_i^w\right) - z_g^w \left(\sum_{i \in \mathcal{I}_g} q_i^a\right)$：
   - **内层循环**只执行纯粹的 `acc = vdotq_s32(acc, a, w)`，完全不做减零点运算，彻底杜绝 INT8 减法溢出；
   - **外层分组收尾**时，在 **INT32 宽精度域** 内从水平归约结果中一次性减去预计算好的激活组和乘以零点：

```cpp
// 正确且高效：内层纯 SDOT，外层 INT32 标量修正（零溢出、零内循环减法）
int32x4_t acc_vec = vdupq_n_s32(0);
for (int i = 0; i < group_size; i += 16) {
  int8x16_t w = unpack_xbit_to_s8(w_ptr); // 纯解包，不减零点
  int8x16_t a = vld1q_s8(act_ptr + i);
  acc_vec = vdotq_s32(acc_vec, a, w);
}
int32_t dot_int32 = vaddvq_s32(acc_vec);
// act_group_sum[g] 在 prepare_activation_data 中一次性算好，所有 N 列共享
// w_group_sum[g]   在 prepare_weight_data 中离线预计算好
int32_t corrected = dot_int32
                  - z_w_group * act_group_sum[g]
                  - z_a * w_group_sum[g]
                  + group_size * z_a * z_w_group;
out_fp32 += (s_a * s_w_group) * static_cast<float>(corrected);
```

{% enddetails %}
