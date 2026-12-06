在现代大语言模型推理栈中，**低比特混合精度矩阵乘（$W_A A_B$ GEMM，如 $W_4 A_{16}$、$W_2 A_{16}$、$W_{1.58} A_8$、$W_{\text{NF4}} A_{16}$）**是决定 Decode 延迟与单卡部署上限的核心算子。本精学指南从 GPU 微架构与编译器底层出发，系统拆解 **BitBLAS / Ladder（OSDI 2024）** 如何通过**Roofline 瓶颈迁移分析**、**寄存器级 `LOP3` + `HFMA2` 零移位/零洗牌快速反量化**以及**硬件对齐的全局布局传播（Holistic Layout Propagation）**，让全自动编译生成的内核同时在 NVIDIA Tensor Core 与 AMD MFMA 上追平乃至超越 Marlin 与 TensorRT-LLM 等手工汇编级内核。

---

## 1. 系统全局定位与核心瓶颈：为什么 Decode 量化常被“反量化 ALU”反杀？

在 LLM 推理中，自回归生成（Decode）阶段的线性投影层执行 $C_{M \times N} = A_{M \times K} \times W_{K \times N}$（通常 $M \in [1, 16]$ 为当前批次 Token 数，而 $N, K \in [4096, 28672]$ 为模型隐藏维度）。

### 1.1 Roofline 算术强度推导与拐点迁移

设激活张量 $A$ 采用 FP16（每元素 2 字节），输出 $C$ 采用 FP16（每元素 2 字节），权重 $W$ 量化为 $b_W$ 比特（每元素 $b_W / 8$ 字节，忽略每组 128 元素的 FP16 Scale 约 $0.125$ bit/weight 的微小开销）。则一次矩阵乘的总浮点运算量与 HBM 最小访存字节数为：

$$\text{FLOPs} = 2 M N K, \qquad \text{Bytes}_{\text{HBM}} = 2 M K + \frac{b_W}{8} N K + 2 M N$$

当 Decode 处于小批量区间 $M \ll \min(N, K)$ 时，权重访存 $\frac{b_W}{8} N K$ 占据绝对主导，算术强度（Arithmetic Intensity, AI）近似简化为：

$$\text{AI}(M, b_W) = \frac{2 M N K}{2 M K + \frac{b_W}{8} N K + 2 M N} \approx \frac{16 M}{b_W}\ \text{FLOPs/Byte}$$

以 **NVIDIA A100 SXM4 80GB** 为硬件锚点（HBM2e 峰值带宽 $B_{\text{HBM}} = 2.0\text{ TB/s}$，FP16 Dense Tensor Core 峰值算力 $P_{\text{TC}} = 312\text{ TFLOPS}$，硬件算力拐点 $\text{AI}_{\text{ridge}} = 312 / 2.0 = 156\text{ FLOPs/Byte}$）：

| 精度组合 | 单权重字节数 | $M=1$ 算术强度 | 达到 Tensor Core 拐点所需最小 $M$ | $M=1$ HBM 理论加速上限 |
| :--- | :---: | :---: | :---: | :---: |
| $W_{16}A_{16}$ (FP16) | 2.0 B | $1.0\text{ FLOP/B}$ | $M \ge 156$ | $1.0\times$ |
| $W_8 A_{16}$ (INT8) | 1.0 B | $2.0\text{ FLOP/B}$ | $M \ge 78$ | $2.0\times$ |
| $W_4 A_{16}$ (INT4) | 0.5 B | $4.0\text{ FLOP/B}$ | $M \ge 39$ | $4.0\times$ |
| $W_2 A_{16}$ (INT2) | 0.25 B | $8.0\text{ FLOP/B}$ | $M \ge 20$ | $8.0\times$ |
| $W_1 A_{16}$ (INT1) | 0.125 B | $16.0\text{ FLOP/B}$ | $M \ge 10$ | $16.0\times$ |

从上表可见，$W_4 A_{16}$ 与 $W_2 A_{16}$ 将达到算力饱和所需的批大小 $M$ 压缩了 $4\times\text{–}8\times$；在 $M=1\text{–}16$ 区间内，HBM 带宽理论允许 $4\times\text{–}8\times$ 的延迟缩减。

### 1.2 隐形悬崖：标量反量化引发的“反量化 ALU 受限”相变

然而，硬件并无原生 `FP16 × INT4` Tensor Core 指令，权重在送入 `HMMA` 之前必须在片上反量化回 FP16。这一步由标量 **CUDA Core（INT32 / FP32 / ALU 流水线）** 执行，其指令吞吐远低于 Tensor Core！

定量核算 A100 的标量指令天花板：A100 拥有 108 个 SM，工作频率约 $1.41\text{ GHz}$，每 SM 每周期最多发射 64 条 INT32/位逻辑指令或 64 条 FP32 指令，即全卡标量指令发射峰值仅约：

$$R_{\text{ALU}} \approx 108 \times 64 \times 1.41\text{ GHz} \approx 9.75\text{ T inst/s}$$

当内核以满载 HBM 带宽（$2.0\text{ TB/s}$）源源不断流式读入低比特权重时，每秒涌入片上的权重元素数 $R_W$ 为：

$$R_W(b_W) = \frac{B_{\text{HBM}}}{b_W / 8} = \frac{16\text{ TB/s}}{b_W}$$

- 对 $W_4 A_{16}$（$b_W = 4$）：$R_W = 4.0\text{ T weights/s}$，全卡平均**每个权重最多只能消耗 $9.75 / 4.0 \approx 2.44$ 条标量 ALU 指令**！
- 对 $W_2 A_{16}$（$b_W = 2$）：$R_W = 8.0\text{ T weights/s}$，全卡平均**每个权重最多只能消耗 $9.75 / 8.0 \approx 1.22$ 条标量 ALU 指令**！

再看**朴素标量反量化**每处理 1 个 INT4 权重的指令账单：右移（`SHR`）+ 掩码（`AND`）+ 符号扩展/偏移（`SUB`/`BFE`）+ 整转浮（`I2F.F16.S32`，且在多数架构上走吞吐更低的转换管线）+ 乘以缩放因子（`HMUL`）$\ge 5\text{–}6$ 条指令/权重！此时，反量化吞吐上限被死死钉在 $9.75 / 5.5 \approx 1.77\text{ T weights/s}$，HBM 有效带宽瞬间跌落至 $0.88\text{ TB/s}$（不足峰值的 45%），**内核从 HBM 带宽受限退化为反量化 ALU 受限**。这正是 Slide 21 中 `BitBLAS-Naive` 相比 `BitBLAS-Fast` 落后 30%–45% 的微架构根源。

<div class="callout" markdown="1">
**核心微架构判据（Dequant-ALU Budget）**
在带宽 $B_{\text{HBM}}$、标量指令发射率 $R_{\text{ALU}}$ 的 GPU 上，若反量化单权重消耗 $I_{\text{deq}}$ 条标量指令，则不拖累 HBM 满带宽流式读取的硬性上限为：
$$I_{\text{deq}} \le \frac{R_{\text{ALU}} \cdot b_W}{8 \cdot B_{\text{HBM}}}$$
对 A100 而言，4-bit 权重的预算仅约 $2.4$ 条指令/权重，2-bit 权重仅约 $1.2$ 条指令/权重。要将 $I_{\text{deq}}$ 压至 $1.1\text{–}1.5$ 条/权重，必须彻底消灭 `I2F` 整转浮指令与跨线程洗牌（Shuffle）。
</div>

---

## 2. 数值位布局与 `LOP3` + `HFMA2` 向量化反量化逐位推导

在深入反量化位操作前，可通过下方交互工具直观检视 FP32、BF16、FP16、FP8（E4M3/E5M2）与 FP4（E2M1）的符号位、指数位与尾数位切分方式，重点观察 **FP16 的 5-bit 指数（偏置 15）与 10-bit 尾数**结构：

<div data-widget="gm-quant-bits"></div>

### 2.1 IEEE 754 FP16 魔数构造的严格证明

标准 IEEE 754 FP16（16-bit）由 1-bit 符号 $S$（bit 15）、5-bit 指数 $E$（bits 14..10，偏置 15）与 10-bit 尾数 $M$（bits 9..0）构成，正规数数值为：

$$V(S, E, M) = (-1)^S \cdot 2^{E - 15} \cdot \left(1 + \frac{M}{2^{10}}\right) = (-1)^S \cdot 2^{E - 15} \cdot \left(1 + \frac{M}{1024}\right)$$

我们的目标是将寄存器中任意 4-bit 无符号整数 $q \in \{0, 1, \dots, 15\}$ 不经任何 `I2F` 转换硬件单元，直接通过位拼接变成精确的 FP16 浮点数。关键在于**选取合适的指数 $E$，令尾数域中 $q$ 所在比特位的步长恰好等于 $1.0$**：

#### 情形 A：$q$ 位于 16-bit 半字的低 4 位（bits `[3:0]`）

此时 $q$ 直接充当尾数低 4 位（$M = q$）。令 $2^{E-15} / 1024 = 1 \implies E - 15 = 10 \implies E = 25 = \texttt{11001}_2$。对应的符号+指数魔数为：

$$\text{MAGIC}_{\text{lo}} = \texttt{0\_11001\_0000000000}_2 = \texttt{0x6400} \quad (\text{FP16 值 } = 1024.0)$$

将 $\texttt{0x6400}$ 与 $q$ 按位或，得到精确 FP16 数值：

$$\text{fp16}(\texttt{0x6400} \mid q) = 2^{25-15} \cdot \left(1 + \frac{q}{1024}\right) = 1024.0 + q$$

#### 情形 B：$q$ 位于 16-bit 半字的次低 4 位（bits `[7:4]`）——彻底省去右移！

当 $q$ 处于 bits `[7:4]` 时，它在 10-bit 尾数域中的整数贡献为 $M = 16 q$。令步长因子满足 $2^{E-15} \cdot \frac{16}{1024} = 1 \implies 2^{E-15} = 64 = 2^6 \implies E = 21 = \texttt{10101}_2$。对应的魔数为：

$$\text{MAGIC}_{\text{hi}} = \texttt{0\_10101\_0000000000}_2 = \texttt{0x5400} \quad (\text{FP16 值 } = 64.0)$$

将 $\texttt{0x5400}$ 与 $(q \ll 4)$ 直接按位或（**无需将 $q$ 右移 4 位**！），即得精确 FP16 数值：

$$\text{fp16}(\texttt{0x5400} \mid (q \ll 4)) = 2^{21-15} \cdot \left(1 + \frac{16 q}{1024}\right) = 64.0 + q$$

### 2.2 离线权重交错（Interleaving）+ `LOP3.b32` 真值表推导

NVIDIA GPU 的 `HFMA2` / `HSUB2` 指令天然在 32-bit 寄存器上并行运算一对 `half2`（低 16 位存偶数元素，高 16 位存奇数元素），而 `mma.sync.aligned.m16n8k16` 指令同样要求每个线程的 32-bit 寄存器按相邻对 `(e0, e1)`、`(e2, e3)`、`(e4, e5)`、`(e6, e7)` 存放权重。

如果 8 个 4-bit 权重在 32-bit 寄存器中按自然顺序 `[e0, e1, e2, e3, e4, e5, e6, e7]` 紧密排列，那么 `e0` 在 bits `[3:0]` 而 `e1` 在 bits `[7:4]`，二者挤在同一个低 16-bit 半字内，无法一步配对成 `half2(e0, e1)`。

**BitBLAS / Ladder 的解法是离线重排交错（Offline Interleaved Packing）**：利用静态权重常量折叠，在加载/编译期把每 8 个 4-bit 权重按以下顺序打包进单个 `uint32_t` 寄存器 `q_pack`（nibble 0 为最低位 bits `[3:0]`，nibble 7 为最高位 bits `[31:28]`）：

```text
32-bit 寄存器 q_pack (高位 31 <---------------------------------> 低位 0)
+-------+-------+-------+-------+-------+-------+-------+-------+
|  e7   |  e5   |  e3   |  e1   |  e6   |  e4   |  e2   |  e0   |
| 31:28 | 27:24 | 23:20 | 19:16 | 15:12 | 11:8  |  7:4  |  3:0  |
+-------+-------+-------+-------+-------+-------+-------+-------+
  nib7    nib6    nib5    nib4    nib3    nib2    nib1    nib0
```

观察这种排列的数学美感：

- `(e0, e1)` 恰好对齐 bits `[3:0]` 与 `[19:16]`（两半字的低 4 位）！
- `(e2, e3)` 恰好对齐 bits `[7:4]` 与 `[23:20]`（两半字的次低 4 位）！
- 将整个 32-bit 寄存器一次性右移 8 位 `q_hi = q_pack >> 8` 后，`(e4, e5)` 落入 `[3:0]` / `[19:16]`，`(e6, e7)` 落入 `[7:4]` / `[23:20]`！

随后借助 NVIDIA Maxwell 及之后架构特有的三元按位查找表指令 **`lop3.b32 d, a, b, c, immLut`**，把“掩码提取”与“拼接魔数”两条指令合并为 **1 条单周期指令**：

$$d = (a \ \& \ b) \mid c$$

如何求 PTX 立即数 `immLut`？在 PTX 规范中，三个输入通道的基础真值表掩码固定为 $T_a = \texttt{0xF0}$、$T_b = \texttt{0xCC}$、$T_c = \texttt{0xAA}$，直接代入逻辑表达式即得：

$$\texttt{immLut} = (T_a \ \& \ T_b) \mid T_c = (\texttt{0xF0} \ \& \ \texttt{0xCC}) \mid \texttt{0xAA} = \texttt{0xC0} \mid \texttt{0xAA} = \texttt{0xEA}$$

### 2.3 融合 Scale 与 Zero-Point 的完整 PTX/CUDA 指令账单

更进一步，实际量化权重（如 GPTQ/AWQ 分组量化）的数学还原公式为 $w = s \cdot (q - z)$。借助 `HFMA2`（`fma.rn.f16x2`），我们可以把减去魔数偏置（`1024.0` 或 `64.0`）、减去零点 $z$、乘以缩放因子 $s$ 三步代数融合为**单条 `HFMA2`**：

$$w = s \cdot (q - z) = s \cdot (1024.0 + q) + \bigl(-s \cdot (1024.0 + z)\bigr)$$

完整 8 个 INT4 权重（1 个 `uint32_t`）解包为 4 个 `half2` 寄存器（可直接喂入 `mma.m16n8k16`）的指令序列如下：

```cpp
// 输入: uint32_t q_pack = [e7, e5, e3, e1, e6, e4, e2, e0]
//       half2 s2 = (s, s)
//       half2 b_lo = (-s*(1024+z), -s*(1024+z))
//       half2 b_hi = (-s*(64+z),   -s*(64+z))
// 输出: uint32_t h[4] 依次存储 half2(e0,e1), half2(e2,e3), half2(e4,e5), half2(e6,e7)

uint32_t q_hi = q_pack >> 8;                                       // [1 条 SHR]

// LOP3 掩码 + 魔数拼接: (a & b) | c  =>  immLut = 0xEA
asm volatile("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h[0]) : "r"(q_pack), "n"(0x000F000F), "n"(0x64006400)); // [2]
asm volatile("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h[1]) : "r"(q_pack), "n"(0x00F000F0), "n"(0x54005400)); // [3]
asm volatile("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h[2]) : "r"(q_hi),   "n"(0x000F000F), "n"(0x64006400)); // [4]
asm volatile("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h[3]) : "r"(q_hi),   "n"(0x00F000F0), "n"(0x54005400)); // [5]

// HFMA2 并行完成: 减去魔数偏置 + 减去 Zero-Point + 乘以 Scale
*reinterpret_cast<half2*>(&h[0]) = __hfma2(*reinterpret_cast<half2*>(&h[0]), s2, b_lo); // [6]
*reinterpret_cast<half2*>(&h[1]) = __hfma2(*reinterpret_cast<half2*>(&h[1]), s2, b_hi); // [7]
*reinterpret_cast<half2*>(&h[2]) = __hfma2(*reinterpret_cast<half2*>(&h[2]), s2, b_lo); // [8]
*reinterpret_cast<half2*>(&h[3]) = __hfma2(*reinterpret_cast<half2*>(&h[3]), s2, b_hi); // [9]
```

**总开销核算**：解包 + 去零点 + 缩放 **8 个权重仅需 9 条指令 = $1.125$ 条指令/权重**！且其中 4 条是吞吐更高的 `HFMA2`（走 FP16 管线），仅 5 条占用 INT32/ALU 管线（**$0.625$ 条 INT32 指令/权重**），彻底远离 A100 的 $2.44$ 条指令/权重悬崖！

### 2.4 推广至 1/2-bit 与 FP8：分块交错（Chunk-Level Interleave）与 `PRMT`

当位宽降至 2-bit（每 32-bit 打包 16 个权重）或 1-bit（每 32-bit 打包 32 个权重）时，如果继续使用上述固定间隔的逐元素交错，由于 16-bit 魔数步长远大于 2-bit 元素宽度，寄存器内会产生大量空洞（`e0, e4, e8, e12, N/A, N/A, ...`）。

BitBLAS 的**分块级交错（Chunk-Level Interleave）**将交错粒度从单元素提升至连续位块（Chunk，如 8-bit 字节块或 16-bit 半字块）：

- **离线常量折叠**：将 32-bit 内的四个 8-bit 块按 `[CHUNK0, CHUNK2, CHUNK1, CHUNK3]` 重排，使需要配对形成 `half2` 的权重分别落入字节 0 与字节 2；
- **运行期解包**：配合 **`prmt.b32`（Byte Permute，单周期字节重排指令）** 快速将任意两字节抽取并零扩展至 `[0x00, byte_hi, 0x00, byte_lo]`，再衔接 `LOP3`（`0x64006400` 魔数或 2-bit 查找掩码）+ `HFMA2`。对于 `FP8 (E4M3) -> FP16`，同样通过 `PRMT` 将两个 8-bit 浮点分散到 32-bit 的高低半字，再用 `LOP3` 完成指数偏置重对齐（E4M3 偏置 7 $\to$ FP16 偏置 15，尾数左移补零）并乘以 $2^8$ 常数缩放（或直接校正指数位）。

---

## 3. 硬件对齐的全局布局传播与跨平台流水线

仅靠单线程寄存器内的 `LOP3` 技巧还不够：如果从 HBM 读入的 32-bit 字在解包后，里面的 8 个权重并不正好属于当前线程在 `mma.m16n8k16` 中所需的那 8 个矩阵坐标，线程之间就必须发起代价高昂的 Warp Shuffle 或写回共享内存二次转置。

**Ladder / BitBLAS 的本质突破，是将“Tensor Core 指令片段布局”与“离线权重量化交错打包”统一在同一套解析布局变换代数之下。**

### 3.1 离线权重重排 $\to$ 寄存器级反量化 $\to$ Tensor Core MMA 全链路架构图

```text
====================== [ 离线编译 / 权重加载期 (Zero Runtime Cost) ] ======================
  原始权重 W_q [N, K] (INT4/INT2/NF4)
        │
        ▼ (1) Bottom-Up tDevice 硬件布局推导: 对齐 mma.m16n8k16 / mfma.m16n8k16 片段坐标
        │     IndexMap f(n, k) = (n//16, k//16, lane_map(n%16, k%16), frag_elem)
        ▼ (2) 跨算子块布局传播: Linear(Transpose) / Compressed(8×INT4 -> 1×u32)
        │     遇到非单射 Group-Scale S[n, k//G] -> 布局自动微分求逆 f' 对齐索引 S[f'(n,k)]
        ▼ (3) Chunk-Level / Nibble Interleave 重排: [e0..e7] -> [e7,e5,e3,e1,e6,e4,e2,e0]
  预重排静态权重 W_packed (常量折叠落盘至 HBM, 满足 128-bit 完美合并访存)
===========================================================================================
                                      │
=============== [ GPU 内核运行期：Software Pipelining 多级异步流水线 ] ===============
  Stage 0 (GMEM -> SMEM, 异步重叠):
    Activation A (FP16) ──[cp.async.cg 128B]──► SMEM_A (XOR-Swizzled, 无 Bank 冲突)
    Weight W_packed     ──[cp.async.cg 128B]──► SMEM_W (压缩态存储, 节省 4x~8x SMEM 容量)
                                      │
  Stage 1 (SMEM -> REG + 零洗牌在位反量化):
    SMEM_A ──[ldmatrix.sync.aligned.m8n8.x4]──► REG_A (4×u32 = 8×FP16 per thread)
    SMEM_W ──[ld.shared.u32 / ldmatrix]───────► REG_Wq (1×u32 = 8×INT4, 精确匹配本线程片段!)
                                                      │
         ┌────────────────────────────────────────────┘
         ▼ (零 __shfl_sync! 仅 1 SHR + 4 LOP3(0xEA) + 4 HFMA2)
    REG_Wq ──► [0x000F000F | 0x64006400] & [0x00F000F0 | 0x54005400] (+ PRMT for INT2/FP8)
         ──► HFMA2(magic_h2, scale2, -scale2*(magic_bias + zp2))
         ──► REG_W_fp16 (4×half2 = 8×FP16, 逐位对齐 MMA Operand B Fragment!)
                                      │
  Stage 2 (Tensor Core / MFMA 矩阵乘累加, 与下一轮 Stage 0/1 并发掩盖延迟):
    REG_A (FP16) × REG_W_fp16 (FP16) ──[mma.sync.aligned.m16n8k16 / v_mfma]──► REG_C (FP32/FP16)
===========================================================================================
```

### 3.2 布局传播三规则与布局自动微分（Layout Auto Differentiation）

在 Ladder 的 IR 中，推导出的目标布局表示为二维或多维索引映射函数 $f: (i, j) \mapsto (i', j')$。当把 $f$ 从 `MMA` 反向穿透外围算子（`Copy`、`Dequant`、`Im2Col`、`Transpose`）时，编译器严格按算子映射的数学性质分流：

| 变换类型 | 典型算子 | 数学映射性质 | 布局传播规则 |
| :--- | :--- | :--- | :--- |
| **Case 1: 线性变换** | `Transpose`、`Reshape` | 双射（Bijective） | 直接做变量置换与线性复合：$f_{\text{in}} = f \circ g$ |
| **Case 2: 压缩变换** | `Dequant`（权重张量侧） | 满射打包（$p$ 个低比特元素压缩入 1 个定宽存储词） | 沿压缩维度以步长 $p$ 折叠商/余项（如 `j // 8 * 4` 折叠为 `j * 4`，余项 `j % 8` 转为词内比特偏移） |
| **Case 3: 非单射变换** | `Group-Wise Scale` / `Zero-Point` | 多对一广播（组内 $G$ 个权重共享 1 个 Scale） | **不可直接传播**；对权重侧布局 $f$ 执行**布局自动微分**求解析逆变换 $f^{-1}$（即 $f'$），使反量化算子按 $S[f'(j, k)]$ 精确对齐读取 |

**为什么布局自动微分必须解析求逆？** 因为传统编译器若在运行期存储查找表或强行重排 Scale，会破坏缓存局部性；而索引映射通常由整除 `//`、取模 `%`、乘加 `* / +` 构成的有向无环图（DAG），Ladder 将其拆维节点 `(i // C, i % C)` 直接反演为合维节点 `i0 * C + i1`，在编译期以 $O(1)$ 复杂度符号化生成 $f'$，且能与多分支残差边上的 **CSE（公共子表达式消除）** 联动，将两次不兼容布局转换合并为单次差分变换（Slide 17 显示在 Conv+Residual 子图上带来 10% 额外提速）。

### 3.3 一套抽象统一调度 NVIDIA Tensor Core 与 AMD MFMA

BitBLAS / Ladder 能在 NVIDIA（V100/RTX 3090/A100/H100）与 AMD（MI250/MI300 CDNA）上同时逼近硬件峰值，核心归功于 **`tDevice` 硬件描述符**将微架构差异完全收敛为声明式规则，而非硬编码调度脚本：

| 微架构维度 | NVIDIA Ampere/Hopper (CUDA) | AMD CDNA2/CDNA3 (MI250/MI300 HIP) | Ladder / BitBLAS 统一抽象 |
| :--- | :--- | :--- | :--- |
| **执行粒度** | Warp（32 线程） | Wavefront（64 线程） | `tDevice` 声明 Warp/Wave 尺寸 |
| **矩阵乘指令** | `mma.sync.aligned.m16n8k16` | `v_mfma_f32_16x16x16_f16` / `mfma.m16n8k16` | 比特最近邻指令库自动匹配 |
| **共享内存加载** | `ldmatrix.sync.aligned.m8n8.x4` | `ds_read_b128`（LDS 宽读） | 自底向上指令链自动推导无 Bank 冲突布局 |
| **跨算子融合** | L0 Register / L1 SMEM | VGPR / LDS（Local Data Share） | Tile-Graph 统一建模 + 延迟导向搜索反量化层级 |

特别是在 AMD MI250 上，传统 `rocBLAS` 依赖有限的预设手写分块库，遇到 LLM 的非方阵或特殊隐藏维度时峰值利用率暴跌至 32%–40%；而 Ladder 通过 `tDevice` 解析推导直接生成完美契合 LDS 与 MFMA 片段的布局，在全部 6 个 LLM 形状上稳定维持 **73%–76% 的硬件峰值 FLOPS**（Slide 25）。

<div class="callout" markdown="1">
**何时在 REG 反量化 vs 何时在 SMEM 反量化？（Slide 18 决策直觉）**
- **Decode ($M = 1\text{–}16$)**：每个加载到 SMEM 的权重 Tile 仅被少量激活行复用（复用次数 $\approx M / 16 \le 1$），在 **REG** 反量化能让 SMEM 保持低比特压缩态，SMEM 占用降低 $4\times\text{–}8\times$，从而提高 SM 活跃 Block 占用率与异步流水线级数。
- **中等批次 / Prefill 过渡区 ($M = 32\text{–}128$)**：同一权重 Tile 会沿 $M$ 维被多个 Warp 或循环迭代反复复用。若每次复用都在 REG 重复反量化，总反量化指令数会随复用次数成倍膨胀；此时将反量化前移至 **GMEM $\to$ SMEM 阶段（Dequant in SMEM）**，解包一次供多次 MMA 复用，反而是总延迟最低的最优解。Ladder 的**延迟导向搜索策略**正是自动在 REG / SMEM / GMEM 三层之间求解总延迟极小值。
</div>

### 3.4 动态维度 $M$ 的工程解法与向 TileLang 的演进

在真实推理引擎（如 vLLM Continuous Batching）中，同一线性层的权重尺寸 $(N, K)$ 恒定，但每一步迭代的活跃 Token 数 $M$ 在 $1 \sim 4096$ 间剧烈跳变：

- $M=1$ 需要极致切分 $K$ 维（Split-K / SIMT 细粒度规约，避免 SM 饥饿，如 Slide 23 中 `m<=1` 启动 `dim3(80, 1, m)` 个 Block）；
- $M=512$ 则需要大尺寸 Tensor Core Tile（如 `128×128×32`）以最大化数据复用。

BitBLAS 通过 `M=[1, 16, 32, 64, 128, 256, 512]` 分桶配置并行生成并评测各档位最优核，编译为单一 C 分发入口函数。但正如 Slide 27 坦诚反思的：随着模型算子向 **Stream-K、FlashAttention、混合精度 MoE** 演进，基于 TVM Schedule 变换树的写法愈发冗长难维护，而 Triton 又缺乏对低比特位解包与显式寄存器布局的控制力——这正是团队打造下一代显式分块编程框架 **TileLang** 的直接动因。

---

## 4. 深度推导与工程自测题

{% details 思考题 1：计算 $W_4 A_{16}$ 与 $W_2 A_{16}$ 在 H100 SXM5 上的“反量化指令预算”，并判断标量反量化是否会成为瓶颈 %}

**题目**：已知 NVIDIA H100 SXM5 具备 HBM3 带宽 $B_{\text{HBM}} = 3.35\text{ TB/s}$，132 个 SM，频率约 $1.83\text{ GHz}$，每 SM 每周期最多发射 64 条 INT32/位逻辑指令（以及 128 条 FP32 指令）。若我们希望 $W_4 A_{16}$ 和 $W_2 A_{16}$ 在 $M=1$ 解码时跑满 100% HBM3 带宽，请计算：
1. 两种精度下每秒流式读入片上的权重吞吐率 $R_W$；
2. 仅统计 INT32/位逻辑管线（如 `SHR`/`AND`/`LOP3`/`PRMT`）时，每个权重允许消耗的最大指令数上限；
3. 对比朴素标量反量化（约 4 条 INT32 位指令/权重）与 BitBLAS `LOP3` 交错反量化（$5/8 = 0.625$ 条 INT32 指令/权重），得出工程结论。

**解答**：

1. **权重流式吞吐率**：
   - $W_4 A_{16}$（$0.5\text{ B/weight}$）：
     $$R_W(4\text{-bit}) = \frac{3.35\text{ TB/s}}{0.5\text{ B}} = 6.70\text{ T weights/s}$$
   - $W_2 A_{16}$（$0.25\text{ B/weight}$）：
     $$R_W(2\text{-bit}) = \frac{3.35\text{ TB/s}}{0.25\text{ B}} = 13.40\text{ T weights/s}$$

2. **H100 全卡 INT32/位逻辑指令发射峰值与单权重预算**：
   $$R_{\text{INT32}} = 132 \times 64 \times 1.83\text{ GHz} \approx 15.46\text{ T inst/s}$$
   - $W_4 A_{16}$ 单权重 INT32 预算：$15.46 / 6.70 \approx \mathbf{2.31\text{ inst/weight}}$；
   - $W_2 A_{16}$ 单权重 INT32 预算：$15.46 / 13.40 \approx \mathbf{1.15\text{ inst/weight}}$。

3. **结论对比**：
   - **朴素标量反量化**消耗 $\sim 4$ 条 INT32 指令/权重，在 $W_4 A_{16}$ 上即超过 $2.31$ 预算（HBM 利用率上限被压至 $2.31/4 \approx 57.8\%$），在 $W_2 A_{16}$ 上更是直接腰斩至 $28.8\%$，导致 $W_2$ 甚至跑不过优化良好的 $W_4$！
   - **BitBLAS `LOP3` 交错反量化**每 8 个 4-bit 权重仅消耗 1 条 `SHR` + 4 条 `LOP3` = **0.625 条 INT32 指令/权重**（另有 0.5 条 `HFMA2` 走独立 FP16 管线），远低于 $2.31$ 与 $1.15$ 阈值，确保内核始终稳居 HBM3 带宽屋顶线上。

{% enddetails %}

{% details 思考题 2：手动验证 `LOP3` + `0x5400` 魔数技巧对有符号 INT4 权重（偏移编码）的逐位还原正确性 %}

**题目**：某 INT4 量化方案将有符号权重 $w_q \in [-8, 7]$ 以无符号偏移形式 $q = w_q + 8 \in [0, 15]$ 存储在 32-bit 交错寄存器的 nibble 1（bits `[7:4]`）和 nibble 5（bits `[23:20]`）中。假设当前两个权重真实整数值分别为 $e_2 = -3$、$e_3 = +5$，缩放因子 $s = 0.25$。请逐步写出：
1. 对应的无符号存储码 $q_2, q_3$ 及其在 `q_pack` 中 bits `[7:4]` 与 `[23:20]` 的十六进制位串；
2. 执行 `lop3.b32 tmp, q_pack, 0x00F000F0, 0x54005400, 0xEA` 后 `tmp` 的 32-bit 十六进制值及对应的 `half2` 浮点值；
3. 为在单条 `HFMA2` 中同时完成去魔数偏置（$64.0$）、去零点（$8.0$）与乘以缩放因子 $s=0.25$，常数项 `b_hi` 应设为何值？验证最终输出是否为 `(-0.75, +1.25)`。

**解答**：

1. **无符号编码与位串定位**：
   - $q_2 = -3 + 8 = 5 = \texttt{0x5}$，放入 bits `[7:4]` 得低半字掩码后值 $\texttt{0x0050}$；
   - $q_3 = +5 + 8 = 13 = \texttt{0xD}$，放入 bits `[23:20]` 得高半字掩码后值 $\texttt{0x00D0}$。
   - 因此 `q_pack & 0x00F000F0 = 0x00D00050`。

2. **`LOP3`（`0xEA` 实现 `(a & b) | c`）输出**：
   $$\texttt{tmp} = \texttt{0x00D00050} \mid \texttt{0x54005400} = \texttt{0x54D05450}$$
   逐半字按 IEEE 754 FP16 解析：
   - 低半字 $\texttt{0x5450} = \texttt{0\_10101\_0001010000}_2$：$S=0, E=21, M=80$。
     $$\text{val}_{\text{lo}} = 2^{21-15} \cdot \left(1 + \frac{80}{1024}\right) = 64 + \frac{64 \times 80}{1024} = 64 + 5 = \mathbf{69.0}$$
   - 高半字 $\texttt{0x54D0} = \texttt{0\_10101\_0011010000}_2$：$S=0, E=21, M=208$。
     $$\text{val}_{\text{hi}} = 2^{21-15} \cdot \left(1 + \frac{208}{1024}\right) = 64 + \frac{64 \times 208}{1024} = 64 + 13 = \mathbf{77.0}$$
   即 `tmp` 直接表示精确的 `half2(69.0, 77.0)`，全程零移位、零 `I2F`！

3. **融合 `HFMA2` 常数与最终验证**：
   偏置补偿项为 $b_{\text{hi}} = -s \cdot (64.0 + z) = -0.25 \times (64.0 + 8.0) = -18.0$。执行 `HFMA2`：
   - 低通道：$69.0 \times 0.25 + (-18.0) = 17.25 - 18.0 = \mathbf{-0.75} = (-3) \times 0.25$；
   - 高通道：$77.0 \times 0.25 + (-18.0) = 19.25 - 18.0 = \mathbf{+1.25} = (+5) \times 0.25$。
   数值零误差精确还原！

{% enddetails %}

{% details 思考题 3：为什么在 Prefill 阶段（BS1 SEQ4096）采用 Weight-Only 量化 $W_4 A_{16}$ 几乎没有加速，而 $W_4 A_4$ 能取得最高 3.7× 单核加速？ %}

**题目**：结合 Slide 26 的实验数据与 Roofline 模型，定量解释为何在 `BS1 SEQ4096` 下 `Ladder-W_INT4 A_FP16` 相对 `Ladder-W_FP16 A_FP16` 加速比接近 $1.0\times$，而切换到 `Ladder-W_INT4 A_INT4` / `W_INT2 A_INT4` 后单核加速跃升至 $3.7\times$、端到端达到 $2.4\times$？

**解答**：

1. **Prefill 阶段的算术强度已远超拐点**：
   在 `BS1 SEQ4096` 下，$M = 4096$，代入典型线性层（$N = K = 4096$）的精确算术强度公式：
   - 对 $W_{16} A_{16}$：
     $$\text{AI} = \frac{2 \times 4096^3}{3 \times 2 \times 4096^2} = \frac{4096}{3} \approx 1365\text{ FLOPs/Byte} \gg \text{AI}_{\text{ridge}}^{\text{A100}} = 156\text{ FLOPs/Byte}$$
   系统早已深度处于 **Tensor Core 算力受限区（Compute-Bound）**，HBM 访存延迟完全被 Tensor Core 计算流水线掩盖。

2. **Weight-Only 量化无法提升 Compute-Bound 屋顶线**：
   对于 $W_4 A_{16}$，权重读入片上后仍需反量化为 **FP16**，并送入与 $W_{16} A_{16}$ 完全相同的 **`HMMA.f16` 指令单元**（A100 峰值 312 TFLOPS）。由于计算吞吐屋顶线未变，且额外引入了少量寄存器级反量化开销，因此 Prefill 速度维持在 $\sim 1.0\times$ 附近（甚至若反量化调度不佳还可能略低于 $1.0\times$）。

3. **同步量化激活以切换更高吞吐硬件指令**：
   当激活也同步量化为 INT8 或 INT4（如 $W_4 A_8$、$W_4 A_4$、$W_2 A_4$）时，Ladder 的**比特最近邻指令匹配**将核心计算指令自动升级为：
   - **INT8 Tensor Core（`IMMA.m16n8k32.s8`）**：A100 峰值 624 TOPS（FP16 的 $2\times$）；
   - **INT4 Tensor Core（`IMMA.m16n8k64.s4`）**：A100 峰值 **1248 TOPS**（FP16 的 **$4\times$**）！
   这就直接把 Compute-Bound 屋顶线抬高了 $4\times$，使单核 GEMM 达到 **$3.7\times$** 实测加速，并带动包含 Attention/LayerNorm 等非矩阵乘算子的整网端到端提速至 **$2.4\times$**。

{% enddetails %}
