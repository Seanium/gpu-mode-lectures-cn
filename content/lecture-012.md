本讲由 PyTorch 核心开发者与 Thunder 联合创始人 **Thomas Viehmann** 主讲，围绕 **FlashAttention-2 前向算法**（Dao, 2023，[arXiv:2307.08691](https://arxiv.org/pdf/2307.08691)）展开完整的端到端工程实现。课程依次使用 **PyTorch、Numba CUDA 与原生 CUDA C++** 三种方式从零实现隐藏维度 $d = 128$ 的分块注意力前向核函数（每个线程块负责外层循环的一次迭代），并在 NVIDIA A10G 上对比 PyTorch 内置 `scaled_dot_product_attention`（SDPA）与自定义核函数的性能，重点通过 PTX 汇编与 Nsight Compute（`ncu`）剖析**寄存器溢出（Register Spilling）**导致的性能断崖，最后演示如何借助 **cuda-python**（NVRTC + Driver API）与 **Thunder** 编译器将自定义 CUDA 核函数无缝接入 PyTorch 生态。

---

## 1. FlashAttention-2 前向算法概述

本讲实现对应 FlashAttention-2 论文中的 **Algorithm 1（FlashAttention-2 forward pass）**，涵盖以下四条技术主线：

1. **三层渐进实现**：依次通过 PyTorch（算法验证）、Numba CUDA（共享内存分块 $\to$ 寄存器分块）与原生 CUDA C++（`flash_attention.cu`）落地前向核函数；
2. **核函数切分设计**：固定特征维度 `d = 128`，令每个 CUDA Thread Block 执行外层 $Q$ 分块循环的一次迭代；
3. **性能基准与寄存器溢出剖析**：在小矩阵上展示自定义核函数与 PyTorch SDPA 的对比，并构造显式触发寄存器溢出的对照核函数（`flash_attention_spilling_from_registers.cu`），通过 PTX 与 Nsight Compute 定位 `.local` 内存溢出开销；
4. **底层运行与编译器集成**：使用 [cuda-python](https://developer.nvidia.com/cuda-python) 在线编译与发射核函数，并通过 [Thunder](https://lightning.ai/docs/thunder/latest/) 将自定义核函数注册为 `torch.nn.functional.scaled_dot_product_attention` 的后端实现。

![FlashAttention-2 前向算法（Algorithm 1）：将 Q 分为 T_r 块、K/V 分为 T_c 块，在片上 SRAM 中完成 Q_i K_j^T 计算与在线 Softmax 累积](/assets/images/l012_flash_attention_fwd.png)

上图所示 **Algorithm 1（FlashAttention-2 Forward Pass）** 的完整步骤如下：

- **输入要求**：位于 HBM 中的矩阵 $\mathbf{Q}, \mathbf{K}, \mathbf{V} \in \mathbb{R}^{N \times d}$，以及分块大小 $B_c, B_r$。
- **步骤 1**：将 $\mathbf{Q}$ 划分为 $T_r = \lceil \frac{N}{B_r} \rceil$ 个大小为 $B_r \times d$ 的块 $\mathbf{Q}_1, \dots, \mathbf{Q}_{T_r}$；将 $\mathbf{K}, \mathbf{V}$ 各自划分为 $T_c = \lceil \frac{N}{B_c} \rceil$ 个大小为 $B_c \times d$ 的块 $\mathbf{K}_1, \dots, \mathbf{K}_{T_c}$ 与 $\mathbf{V}_1, \dots, \mathbf{V}_{T_c}$。
- **步骤 2**：将输出 $\mathbf{O} \in \mathbb{R}^{N \times d}$ 划分为 $T_r$ 个大小为 $B_r \times d$ 的块 $\mathbf{O}_1, \dots, \mathbf{O}_{T_r}$，将 logsumexp 向量 $L$ 划分为 $T_r$ 个大小为 $B_r$ 的块 $L_1, \dots, L_{T_r}$。
- **步骤 3**：外层循环 `for` $1 \le i \le T_r$：
  - **步骤 4**：将 $\mathbf{Q}_i$ 从 HBM 加载到片上 SRAM。
  - **步骤 5**：在片上初始化 $\mathbf{O}_i^{(0)} = (0)_{B_r \times d} \in \mathbb{R}^{B_r \times d}$，$\ell_i^{(0)} = (0)_{B_r} \in \mathbb{R}^{B_r}$，$m_i^{(0)} = (-\infty)_{B_r} \in \mathbb{R}^{B_r}$。
  - **步骤 6**：内层循环 `for` $1 \le j \le T_c$：
    - **步骤 7**：将 $\mathbf{K}_j, \mathbf{V}_j$ 从 HBM 加载到片上 SRAM。
    - **步骤 8**：在片上计算局部注意力得分 $\mathbf{S}_i^{(j)} = \mathbf{Q}_i \mathbf{K}_j^T \in \mathbb{R}^{B_r \times B_c}$（实际实现中乘以缩放因子 $1/\sqrt{d}$）。
    - **步骤 9**：在片上计算更新后的行最大值 $m_i^{(j)} = \max\big(m_i^{(j-1)}, \operatorname{rowmax}(\mathbf{S}_i^{(j)})\big) \in \mathbb{R}^{B_r}$、逐元素指数 $\tilde{\mathbf{P}}_i^{(j)} = \exp\big(\mathbf{S}_i^{(j)} - m_i^{(j)}\big) \in \mathbb{R}^{B_r \times B_c}$，以及缩放累加分母 $\ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \ell_i^{(j-1)} + \operatorname{rowsum}(\tilde{\mathbf{P}}_i^{(j)}) \in \mathbb{R}^{B_r}$。
    - **步骤 10**：在片上更新未归一化输出累积量（注：原论文图示排版将对角缩放因子写作 $\operatorname{diag}(e^{m_i^{(j-1)} - m_i^{(j)}})^{-1}$，实际数学含义与代码实现均为乘以衰减因子 $e^{m_i^{(j-1)} - m_i^{(j)}} \le 1$）：
      $$\mathbf{O}_i^{(j)} = \operatorname{diag}\!\left(e^{m_i^{(j-1)} - m_i^{(j)}}\right) \mathbf{O}_i^{(j-1)} + \tilde{\mathbf{P}}_i^{(j)} \mathbf{V}_j$$
  - **步骤 11**：结束内层 `for` 循环。
  - **步骤 12**：在片上完成最终归一化 $\mathbf{O}_i = \operatorname{diag}(\ell_i^{(T_c)})^{-1} \mathbf{O}_i^{(T_c)}$。
  - **步骤 13**：在片上计算 logsumexp 统计量 $L_i = m_i^{(T_c)} + \log(\ell_i^{(T_c)})$。
  - **步骤 14**：将 $\mathbf{O}_i$ 写回 HBM，作为输出矩阵 $\mathbf{O}$ 的第 $i$ 块。
  - **步骤 15**：将 $L_i$ 写回 HBM，作为向量 $L$ 的第 $i$ 块。
- **步骤 16**：结束外层 `for` 循环。
- **步骤 17**：返回输出矩阵 $\mathbf{O}$ 与 logsumexp 向量 $L$。

---

## 2. 通用测试工具与基准数据构建（`Utils`）

笔记本首先定义了四组测试序列长度组合 `TEST_DIMS`，以及动态拼接 CUDA 扩展模板的 `get_loaded_cuda_module`、数值误差断言函数 `check_close` 和参考答案生成函数 `get_test_tensors`（以 `torch.nn.functional.scaled_dot_product_attention` 与 `torch.logsumexp` 为真值基准）。

```python
import numba
from numba.cuda import as_cuda_array as ca
from pathlib import Path
import math
import torch
import sys

sys.path.insert(0, "..")
from utils import load_cuda, get_sig, print_cuda_info

TEST_DIMS = [
    (32, 32),
    (128, 64),
    (512, 512),
    (1024, 512),
]

def get_loaded_cuda_module(fname, verbose=False):
    cuda_src_path = f"./{fname}.cu"
    torch_src_path = f"./torch_extension_template.cu"
    cuda_src = Path(cuda_src_path).read_text()
    cuda_src += Path(torch_src_path).read_text()
    cuda_src = cuda_src.replace("your_function_name", fname)
    cpp_src = get_sig(fname, cuda_src)
    return load_cuda(cuda_src, cpp_src, [fname], verbose=verbose)


def check_close(O, O_expected, L=None, L_expected=None, atol=5*1e-5):
    O_diff = (O - O_expected).abs().max()
    print("Max absolute difference:")
    if atol:
        assert O_diff < atol, f"O diff too large: {O_diff} > {atol=}"
    print("O: ", O_diff)
    if L is not None:
        L_diff = (L.squeeze() - L_expected).abs().max()
        if atol:
            assert L_diff < atol, f"L diff too large: {L_diff} > {atol=}"
        print("L: ", L_diff)

# Test tensors
def get_test_tensors(N_inp, N_out, d):
    Q = torch.randn(N_out, d).contiguous().to("cuda")
    K = torch.randn(N_inp, d).contiguous().to("cuda")
    V = torch.randn(N_inp, d).contiguous().to("cuda")
    scaling = 1.0 / math.sqrt(d)

    # Get expected O
    O_expected = torch.nn.functional.scaled_dot_product_attention(Q, K, V)
    S = (Q @ K.T) * scaling  # shape: (N_out, N_inp)
    L_expected = torch.logsumexp(S, dim=-1)
    return Q, K, V, scaling, O_expected, L_expected

# Check test tensors
N_inp = 512
N_out = 512
d = 128

Q, K, V, scaling, O_expected, L_expected = get_test_tensors(N_inp, N_out, d)
check_close(O=torch.softmax(Q @ K.T * scaling, dim=-1) @ V, O_expected=O_expected)
```

验证输出显示显式 `softmax(Q @ K.T * scaling) @ V` 与 PyTorch SDPA 的最大绝对误差仅为 `1.3411e-07`。

---

## 3. PyTorch 分块参考实现（`Torch`）

在编写 GPU 核函数之前，先用纯 PyTorch 忠实翻译 Algorithm 1 的双重分块循环（$B_r = 16, B_c = 16$），用于验证 Online Softmax 的递推逻辑与边界处理：

```python
def flash_attention_torch(Q, K, V, O, L, N_inp, N_out, d) -> None:
    B_c = 16
    B_r = 16
    T_c = (N_inp + B_c - 1) // B_c
    T_r = (N_out + B_r - 1) // B_r

    scaling = 1 / math.sqrt(d)

    # Q and O L split into T_r; K, V in T_c blocks
    for i in range(T_r):
        Q_i = Q[i * B_r : (i + 1) * B_r]
        O_i = torch.zeros(B_r, d)
        L_i = torch.zeros(B_r, 1)
        m_i = torch.full((B_r, 1), -math.inf)
        last_m_i = m_i
        for j in range(T_c):
            K_j = K[j * B_c : (j + 1) * B_c]
            V_j = V[j * B_c : (j + 1) * B_c]
            S_i = scaling * (Q_i @ K_j.T)
            m_i = torch.maximum(m_i, S_i.max(dim=-1, keepdim=True).values)
            P_i = torch.exp(S_i - m_i)
            L_i = torch.exp(last_m_i - m_i) * L_i + P_i.sum(dim=-1, keepdim=True)
            O_i = torch.exp(last_m_i - m_i) * O_i + P_i @ V_j
            last_m_i = m_i
        O_i = (1.0 / L_i) * O_i
        L_i = m_i + torch.log(L_i)
        O[i * B_r : (i + 1) * B_r] = O_i
        L[i * B_r : (i + 1) * B_r] = L_i
```

在 CPU 上运行分块参考实现并与 GPU 真值比对：

```python
O_torch_loop = torch.zeros(N_out, d)
L_torch_loop = torch.zeros(N_out, 1)

flash_attention_torch(Q.to("cpu"), K.to("cpu"), V.to("cpu"), O_torch_loop, L_torch_loop, N_inp, N_out, d)

check_close(
    O_torch_loop.to("cuda"), 
    O_expected,
    L_torch_loop.to("cuda"),
    L_expected
)
```

实测误差：`O: 3.2783e-07`，`L: 9.5367e-07`，均远低于 `5e-5` 容差阈值。

---

## 4. Numba CUDA 实现：从全共享内存到寄存器分块

Numba 阶段用于快速验证 GPU 线程协作与分块策略：**线程块内的所有线程在每轮 `i, j` 循环中协作将 `Q_i`、`K_j`、`V_j` 搬入共享内存，随后各自计算并维护所属元素的 `l_i`、`m_i` 与 `O_i`**。

### 4.1 第一版：所有中间数组均置于共享内存（`flash_attention_numba_all_smem`）

第一版核函数仅启动单线程块（`grid = (1,)`，`tpb = (32, 16)`），将 `Q_i, K_j, V_j, S` 以及累积量 `l_i, m_i, O_i` 全部声明为 `numba.cuda.shared.array`：

```python
@numba.cuda.jit
def flash_attention_numba_all_smem(Q, K, V, scaling: numba.float32, L, O, N_out, N_inp):
    B_c = 16
    B_r = 16
    T_c = (N_inp + B_c - 1) // B_c
    T_r = (N_out + B_r - 1) // B_r
    inp_dtype = K.dtype
    tid_x = numba.cuda.threadIdx.x
    tid_y = numba.cuda.threadIdx.y

    Q_i = numba.cuda.shared.array((B_r, d), inp_dtype)
    K_j = numba.cuda.shared.array((B_c, d), inp_dtype)
    V_j = numba.cuda.shared.array((B_c, d), inp_dtype)
    S = numba.cuda.shared.array((B_r, B_c), inp_dtype)
    # These can be in registers but wont fit too large
    l_i = numba.cuda.shared.array((B_r,), inp_dtype)
    m_i = numba.cuda.shared.array((B_r,), inp_dtype)
    O_i = numba.cuda.shared.array((B_r, d), inp_dtype)

                 
    for i in range(T_r):
        for ii in range(tid_y, B_r, numba.cuda.blockDim.y):
            for dd in range(tid_x, d, numba.cuda.blockDim.x):
                Q_i[ii, dd] = Q[ii + i * B_r, dd]
                O_i[ii, dd] = 0
            l_i[ii] = 0
            m_i[ii] = -math.inf
        numba.cuda.syncthreads()

        for j in range(T_c):
            for jj in range(tid_y, B_c, numba.cuda.blockDim.y):
                for dd in range(tid_x, d, numba.cuda.blockDim.x):
                    K_j[jj, dd] = K[jj + j * B_c, dd]
                    V_j[jj, dd] = V[jj + j * B_c, dd]

            # S[ii][jj] = scaling * (Q_i @ K_j.T)
            numba.cuda.syncthreads()
            for ii in range(tid_x, B_r, numba.cuda.blockDim.x):
                for jj in range(tid_y, B_c, numba.cuda.blockDim.y):
                    S_ij = 0
                    for dd in range(d):
                        S_ij += Q_i[ii, dd] * K_j[jj, dd]
                    S_ij = scaling * S_ij
                    S[ii][jj] = S_ij

            numba.cuda.syncthreads()
            for ii in range(tid_y, B_r, numba.cuda.blockDim.y):
                m = m_i[ii]
                last_m = m
                for jj in range(B_c):
                    m = max(m, S[ii][jj])
                m_i[ii] = m
                l = math.exp(last_m - m) * l_i[ii]

                for dd in range(tid_x, d, numba.cuda.blockDim.x):
                    O_i[ii, dd] *= math.exp(last_m - m)
                for jj in range(B_c):
                    P_ij = math.exp(S[ii][jj] - m)
                    l += P_ij
                    for dd in range(tid_x, d, numba.cuda.blockDim.x):
                        O_i[ii, dd] += P_ij * V_j[jj, dd]
                l_i[ii] = l
                
        for ii in range(tid_y, B_r, numba.cuda.blockDim.y):  
            for dd in range(tid_x, d, numba.cuda.blockDim.x):
                O[ii + i * B_r, dd] = O_i[ii, dd] / l_i[ii]
            L[ii + i * B_r] = m_i[ii] + math.log(l_i[ii])
        
        numba.cuda.syncthreads()
```

测试脚本遍历全部四组 `TEST_DIMS`：

```python
block_dim_x = 32
block_dim_y = 16

for N_inp, N_out in TEST_DIMS:

    Q, K, V, scaling, O_expected, L_expected = get_test_tensors(N_inp, N_out, d)
    O_all_smem = torch.zeros(N_out, d, device="cuda").contiguous()
    L_all_smem = torch.zeros(N_out, device="cuda")
    tpb = (block_dim_x, block_dim_y)
    grid = (1,)
    flash_attention_numba_all_smem[grid, tpb](Q, K, V, scaling, L_all_smem, O_all_smem,  N_out, N_inp)
    torch.cuda.synchronize()
    check_close(
        O_all_smem, 
        O_expected,
        L_all_smem,
        L_expected,
    )
```

四组尺寸的 `O` 最大绝对误差均为 `3.87e-07`～`4.77e-07`，`L` 最大绝对误差为 `4.77e-07`～`1.91e-06`（同时 Numba 发出 `Grid size 1 will likely result in GPU under-utilization due to low occupancy` 警告）。

### 4.2 第二版：将 `m_i`、`l_i`、`O_i` 迁入寄存器并跨 Block 并行化

先核算当前线程块内部的存储占用：

- **共享内存中的输入与得分块（FP32，每元素 4 字节）**：
  ```text
  Shar = (B_r * d * 4)   # Q_i  = 16 * 128 * 4 = 8,192 B
       + (B_c * d * 4)   # K_j  = 16 * 128 * 4 = 8,192 B
       + (B_c * d * 4)   # V_j  = 16 * 128 * 4 = 8,192 B
       + (B_r * B_c * 4) # S    = 16 * 16  * 4 = 1,024 B
       = 25,600 B ≈ 25 KB
  ```
- **当前置于共享内存的块级累积量（`m_i, l_i, O_i`）**：
  ```text
  Loc = 4 * (B_r + B_r + (B_r * d)) = 4 * (16 + 16 + 2048) = 8,320 B ≈ 8 KB
  ```
- **共享内存总占用**：约 **33 KB**（单 SM 驻留 1 个 Block 可容纳）。

**核心思路**：将 `m_i`、`l_i`、`O_i` 从共享内存改为**每线程私有（per-thread local）**变量，使其驻留在速度最快的寄存器文件中。

**潜在陷阱**：如果直接把整块大小的数组声明为线程私有局部变量，总容量将达到：

```text
Loc * 32 * 16 = 8,320 B * 512 ≈ 4 MB > 256 KB（单个 SM 的寄存器文件容量上限）
```

这会直接触发灾难性的寄存器溢出（Spilling）。

**分块优化**：在线程块维度 `tpb = (32, 16)` 下，每个线程实际上仅负责：
- `x` 方向的 `d // blockDim.x = 128 // 32 = 4` 列；
- `y` 方向的 `B_r // blockDim.y = 16 // 16 = 1` 行。

因此每个线程私有数组只需极小尺寸：

```python
l_i = numba.cuda.local.array((1,), inp_dtype)   # 4 B
m_i = numba.cuda.local.array((1,), inp_dtype)   # 4 B
O_i = numba.cuda.local.array((4,), inp_dtype)   # 16 B
```

每线程仅占用 **24 B**，整个线程块合计 $24 \times 32 \times 16 = 12\text{ KB} \ll 256\text{ KB}$，从而彻底消除寄存器压力与溢出。下方的 `flash_attention_numba` 同时将外层 `T_r` 循环并行化到 `grid = (T_r,)`，使每个 Block 只负责一个 `Q_i` 块（在后续性能章节中，则会通过 `./flash_attention_spilling_from_registers.cu` 展示把完整数组放入线程局部变量所带来的显著降速）。

```python
# Note that we also parallelised the loops in `T_r`, 
# so that each block processes only one outer loop
# and we run a grid of T_r size

block_dim_x = 64
block_dim_y = 8
B_r = 8
B_c = 64
d_over_dim_x = d // block_dim_x
B_r_over_dim_y = B_r // block_dim_y

@numba.cuda.jit
def flash_attention_numba(Q, K, V, scaling: numba.float32, L, O, N_out, N_inp):
    B_c = 16
    B_r = 8
    T_c = (N_inp + B_c - 1) // B_c
    # T_r = (N_out + B_r - 1) // B_r
    inp_dtype = K.dtype
    tid_x = numba.cuda.threadIdx.x
    tid_y = numba.cuda.threadIdx.y
    dim_y = numba.cuda.blockDim.y
    dim_x = numba.cuda.blockDim.x
    block_id_x = numba.cuda.blockIdx.x
    

    Q_i = numba.cuda.shared.array((B_r, d), inp_dtype)
    K_j = numba.cuda.shared.array((B_c, d), inp_dtype)
    V_j = numba.cuda.shared.array((B_c, d), inp_dtype)
    S = numba.cuda.shared.array((B_r, B_c), inp_dtype)

    l_i = numba.cuda.local.array((B_r_over_dim_y,), inp_dtype)
    m_i = numba.cuda.local.array((B_r_over_dim_y,), inp_dtype)
    O_i = numba.cuda.local.array((B_r_over_dim_y, d_over_dim_x), inp_dtype)

                 
    for i in range(block_id_x, block_id_x+1):
        for ii in range(tid_y, B_r, dim_y):
            for dd in range(tid_x, d, dim_x):
                Q_i[ii, dd] = Q[ii + i * B_r, dd]

        for ii in range(B_r_over_dim_y):
            for dd in range(d_over_dim_x):
                O_i[ii, dd] = 0
            l_i[ii] = 0
            m_i[ii] = -math.inf
        
        numba.cuda.syncthreads()
        for j in range(T_c):
            for jj in range(tid_y, B_c, dim_y):
                for dd in range(tid_x, d, dim_x):
                    K_j[jj, dd] = K[jj + j * B_c, dd]
                    V_j[jj, dd] = V[jj + j * B_c, dd]

            # S[ii][jj] = scaling * (Q_i @ K_j.T)
            numba.cuda.syncthreads()
            for ii in range(tid_x, B_r, dim_x):
                for jj in range(tid_y, B_c, dim_y):
                    S_ij = 0
                    for dd in range(d):
                        S_ij += Q_i[ii, dd] * K_j[jj, dd]
                    S_ij = scaling * S_ij
                    S[ii][jj] = S_ij

            numba.cuda.syncthreads()
            for ii in range(B_r_over_dim_y):
                m = m_i[ii]
                last_m = m
                for jj in range(B_c):
                    m = max(m, S[ii * dim_y + tid_y][jj])
                m_i[ii] = m
                l = numba.float32(math.exp(last_m - m)) * l_i[ii]

                for dd in range(d_over_dim_x):
                    O_i[ii, dd] *= numba.float32(math.exp(last_m - m))
                for jj in range(B_c):
                    P_ij = numba.float32(math.exp(S[ii * dim_y + tid_y][jj] - m))
                    l += P_ij
                    for dd in range(d_over_dim_x):
                        O_i[ii, dd] += P_ij * V_j[jj, dd * dim_x + tid_x]
                l_i[ii] = l
                
        for ii in range(B_r_over_dim_y):  
            for dd in range(d_over_dim_x):
                O[ii * dim_y + tid_y + i * B_r, dd * dim_x + tid_x] = O_i[ii, dd] / l_i[ii]
            L[ii * dim_y + tid_y + i * B_r] = m_i[ii] + numba.float32(math.log(l_i[ii]))
```

运行验证：

```python
for N_inp, N_out in TEST_DIMS:
    Q, K, V, scaling, O_expected, L_expected = get_test_tensors(N_inp, N_out, d)

    O_all_smem = torch.zeros(N_out, d, device="cuda").contiguous()
    L_all_smem = torch.zeros(N_out, device="cuda")
    tpb = (block_dim_x, block_dim_y)
    T_r = (N_out + B_r - 1) // B_r
    grid = (T_r,)
    flash_attention_numba[grid, tpb](Q, K, V, scaling, L_all_smem, O_all_smem,  N_out, N_inp)
    check_close(
        O_all_smem, 
        O_expected,
        L_all_smem,
        L_expected,
    )
```

全部四组尺寸通过数值一致性校验（`O` 最大误差 `3.35e-07`～`5.07e-07`，`L` 最大误差 `2.38e-07`～`1.91e-06`）。

---

## 5. 原生 CUDA C++ 完整源码实现

本节完整保留上游仓库 `upstream/lecture_012/` 中的全部四个 CUDA 源文件：`flash_attention.cu`（无溢出版本）、`flash_attention_spilling_from_registers.cu`（寄存器溢出对照版本）、`torch_extension_template.cu`（PyTorch C++ 扩展胶水模板）与 `main.cu`（用于 Nsight Compute 剖析的独立测试驱动程序）。

### 5.1 无寄存器溢出核函数：`upstream/lecture_012/flash_attention.cu`

该核函数将编译期常量配置为 `d = 128, B_r = 8, B_c = 32, block_dim_x = 128, block_dim_y = 8`，使每个线程私有的 `l_i`、`m_i`、`O_i` 数组维度收缩为 `1`（即 `d_over_bdx = 1`, `B_r_over_bdy = 1`），且每个 Block 仅处理 `i = bix` 对应的单个 $Q_i$ 块：

```cuda
constexpr int d = 128;
constexpr int B_r = 8;
constexpr int B_c = 32;
constexpr int block_dim_x = 128;
constexpr int block_dim_y = 8;
constexpr int d_over_bdx = d / block_dim_x;
constexpr int B_r_over_bdy = B_r / block_dim_y;


extern "C" __global__ void flash_attention_k(
    float *out, 
    float *out_l, 
    float *Q,
    float *K, 
    float *V, 
    float scaling, 
    int n, 
    int T_r, 
    int T_c
) {
    // Thread indices
    int tid_x = threadIdx.x; 
    int tid_y = threadIdx.y; 
    int bdy = blockDim.y; 
    int bdx = blockDim.x; 
    int bix = blockIdx.x; 

    // Shared memory buffers for Q, K, V blocks
    __shared__ float Q_i[B_r][d];
    __shared__ float K_j[B_c][d];
    __shared__ float V_j[B_c][d];
    __shared__ float S[B_r][B_c];

    // Local accumulators per thread for output block
    float l_i[B_r_over_bdy];
    float m_i[B_r_over_bdy];
    float O_i[B_r_over_bdy][d_over_bdx];

    // Loop over only one tile block out of T_r blocks
    for (int i = bix; i < bix + 1; i++) {
        // Load Q_i tile into shared mem
        for (int ii = tid_y; ii < B_r; ii += bdy) {
            for (int dd = tid_x; dd < d; dd += bdx) {
                Q_i[ii][dd] = Q[(ii + i * B_r) * d + dd];
            }
        }
        // Init O_i, l_i, m_i into registers
        for (int ii = 0; ii < B_r_over_bdy; ii ++) {
            for (int dd = 0; dd < d_over_bdx; dd ++) {
                O_i[ii][dd] = 0.f;
            }
            l_i[ii] = 0.f;
            m_i[ii] = 1e-30f;
        }

        for (int j = 0; j < T_c; j++){
            // Load K_j, V_j into shared memory
            for (int jj = tid_y; jj < B_c; jj += bdy) {
                for (int dd = tid_x; dd < d; dd += bdx) {
                    K_j[jj][dd] = K[(jj + j * B_c) * d + dd];
                    V_j[jj][dd] = V[(jj + j * B_c) * d + dd];
                }
            }
            __syncthreads();
            // S[ii][jj] = scaling * Q_i @ K_j.T
            for (int ii = tid_x; ii < B_r; ii += bdx) {
                for (int jj = tid_y; jj < B_c; jj += bdy) {
                    float S_ij = 0.0f;
                    for (int dd = 0; dd < d; dd ++) {
                        S_ij += Q_i[ii][dd] * K_j[jj][dd];
                    }
                    S_ij = scaling * S_ij;
                    S[ii][jj] = S_ij;
                }
            }
            __syncthreads();
            for (int ii = 0; ii < B_r_over_bdy; ii ++) {
                // Get max m_i[ii]
                float m = m_i[ii];
                float last_m = m;
                for (int jj = 0; jj < B_c; jj++) {
                    if (m < S[ii * bdy + tid_y][jj]) {
                        m = S[ii * bdy + tid_y][jj];
                    }
                }
                m_i[ii] = m;
                float l = expf(last_m - m) * l_i[ii];

                // Scale O_i
                for (int dd = 0; dd < d_over_bdx; dd ++) {
                    O_i[ii][dd] *= expf(last_m - m);
                }
                // Compute P_ij, add it to l and add P_ij*V_ij to O_i
                for (int jj = 0; jj < B_c; jj++) {
                    float P_ij = expf(S[ii * bdy + tid_y][jj] - m);
                    l += P_ij;
                    for (int dd = 0; dd < d_over_bdx; dd ++) {
                        O_i[ii][dd] +=  P_ij * V_j[jj][dd * bdx + tid_x];
                    }
                }
                l_i[ii] = l;
            }
        }
        
        // Write outputs to HBM
        for (int ii = 0; ii < B_r_over_bdy; ii ++) {
            for (int dd = 0; dd < d_over_bdx; dd ++) {
                out[(ii * bdy + tid_y + i * B_r) * d + dd * bdx + tid_x] = O_i[ii][dd] / l_i[ii];
            }
            out_l[ii * bdy + tid_y + i * B_r] = m_i[ii] + logf(l_i[ii]);
        }
        __syncthreads();
    }
}
```

### 5.2 寄存器溢出对照核函数：`upstream/lecture_012/flash_attention_spilling_from_registers.cu`

该对照核函数在每个线程内部直接声明完整分块尺寸的局部数组 `l_i[16]`、`m_i[16]`、`O_i[16][128]`（合计 8,320 字节/线程），并通过动态线程索引 `ii = tid_y; ii < B_r; ii += blockDim.y` 与 `dd = tid_x; dd < d; dd += blockDim.x` 访问，同时由 `bix == 0` 的单线程块串行遍历全部 `T_r` 个块：

```cuda
constexpr int B_r = 16;
constexpr int B_c = 16;
constexpr int d = 128;
constexpr int block_dim_x = 16;
constexpr int block_dim_y = 16;


extern "C" __global__ void flash_attention_spilling_from_registers_k(
    float *out, 
    float *out_l, 
    float *Q,
    float *K, 
    float *V, 
    float scaling, 
    int n, 
    int T_r, 
    int T_c
) {
    // Thread indices
    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;
    int bix = blockIdx.x; 

    // Shared memory buffers for Q, K, V blocks
    __shared__ float Q_i[B_r][d];       // 16 x 128
    __shared__ float K_j[B_c][d];       // 16 x 128
    __shared__ float V_j[B_c][d];       // 16 x 128
    __shared__ float S[B_r][B_c];       //16 X 16

    // Local accumulators per thread for output block
    // !!! These will spill !!!
    float l_i[B_r];
    float m_i[B_r];
    float O_i[B_r][d];

    if (bix == 0) {
    // Loop over output tile blocks (T_r)
    for (int i = 0; i < T_r; i++) {
        // Init O_i, l_i, m_i into registers
        // Load Q_i tile into shared mem
        for (int ii = tid_y; ii < B_r; ii += blockDim.y) {
            for (int dd = tid_x; dd < d; dd += blockDim.x) {
                Q_i[ii][dd] = Q[(ii + i * B_r) * d + dd];
                O_i[ii][dd] = 0;
            }
            l_i[ii] = 0.f;
            m_i[ii] = -1e30f;
        }
        __syncthreads();

        for (int j = 0; j < T_c; j++){
            // Load K_j, V_j into shared memory
            for (int jj = tid_y; jj < B_c; jj += blockDim.y) {
                for (int dd = tid_x; dd < d; dd += blockDim.x) {
                    K_j[jj][dd] = K[(jj + j * B_c) * d + dd];
                    V_j[jj][dd] = V[(jj + j * B_c) * d + dd];
                }
            }
            __syncthreads();
            // S[ii][jj] = scaling * Q_i @ K_j.T
            for (int ii = tid_x; ii < B_r; ii += blockDim.x) {
                for (int jj = tid_y; jj < B_c; jj += blockDim.y) {
                    float S_ij = 0.0f;
                    for (int dd = 0; dd < d; dd ++) {
                        S_ij += Q_i[ii][dd] * K_j[jj][dd];
                    }
                    S_ij = scaling * S_ij;
                    S[ii][jj] = S_ij;
                }
            }
            __syncthreads();
            for (int ii = tid_y; ii < B_r; ii += blockDim.y) {
                float m = m_i[ii];
                float last_m = m;
                for (int jj = 0; jj < B_c; jj++) {
                    if (m < S[ii][jj]) {
                        m = S[ii][jj];
                    }
                }
                m_i[ii] = m;
                float l = exp(last_m - m) * l_i[ii];

                for (int dd = tid_x; dd < d; dd += blockDim.x) {
                    O_i[ii][dd] *= exp(last_m - m);
                }

                for (int jj = 0; jj < B_c; jj++) {
                    float P_ij = exp(S[ii][jj] - m);
                    l += P_ij;
                    for (int dd = tid_x; dd < d; dd += blockDim.x) {
                        O_i[ii][dd] +=  P_ij * V_j[jj][dd];
                    }
                }
                l_i[ii] = l;
            }
        }

        for (int ii = tid_y; ii < B_r; ii += blockDim.y) {
            for (int dd = tid_x; dd < d; dd += blockDim.x) {
                out[(ii + i * B_r) * d + dd] = O_i[ii][dd] / l_i[ii];
            }
            out_l[ii + i * B_r] = m_i[ii] + log(l_i[ii]);
        }
        __syncthreads();
    }
}
}
```

### 5.3 PyTorch 扩展封装模板：`upstream/lecture_012/torch_extension_template.cu`

笔记本的 `get_loaded_cuda_module()` 会将上述 `.cu` 核函数文件与下方的模板拼接，并将 `your_function_name` 替换为具体核函数名称，以便通过 PyTorch C++ 扩展（`load_inline`）即时编译调用：

```cuda
__host__ __device__ inline unsigned int cdiv(unsigned int a, unsigned int b) { return (a+b-1)/b; }


std::tuple<torch::Tensor, torch::Tensor> your_function_name(torch::Tensor Q, torch::Tensor K, torch::Tensor V) {
    int n = Q.size(0);
    int n_inp = K.size(0);
    int d = Q.size(1);
    
    assert (d == V.size(1) && "Size mismatch!");
    assert (d == K.size(1) && "Size mismatch!");
    assert (K.size(0) == V.size(0) && "Size mismatch!");
    auto out = torch::zeros({n, d}, Q.options());
    auto out_l = torch::zeros({n,}, Q.options());

    float scaling = 1.0f / sqrt((float)d);

    int T_r = cdiv(n, B_r);
    int T_c = cdiv(n_inp, B_c);

    dim3 blocks(T_r, 1);      
    dim3 tpb(block_dim_x, block_dim_y); 
    your_function_name_k<<<blocks, tpb>>>(
        out.data_ptr<float>(),
        out_l.data_ptr<float>(),
        Q.data_ptr<float>(), 
        K.data_ptr<float>(), 
        V.data_ptr<float>(), 
        scaling,
        n,
        T_r,
        T_c
    );
    return std::make_tuple(out, out_l);
}
```

### 5.4 独立 C++ 剖析驱动程序：`upstream/lecture_012/main.cu`

用于配合 `nvcc` 与 Nsight Compute（`ncu ./test_attention`）对比两个核函数的硬件计数器指标：

```cuda
#include <cstdio>
#include <cmath>
#include <cuda_runtime.h>

#define CUDA_CHECK(err) \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA Error: %s (line %d)\n", cudaGetErrorString(err), __LINE__); \
        exit(EXIT_FAILURE); \
    }

// Declare your kernels (must match your .cu definitions)
extern "C" __global__ void flash_attention_spilling_from_registers_k(
    float *out, 
    float *out_l, 
    float *Q,
    float *K, 
    float *V, 
    float scaling, 
    int n, 
    int T_r, 
    int T_c
);

extern "C" __global__ void flash_attention_k(
    float *out, 
    float *out_l, 
    float *Q,
    float *K, 
    float *V, 
    float scaling, 
    int n, 
    int T_r, 
    int T_c
);

inline unsigned int cdiv(unsigned int a, unsigned int b) { return (a + b - 1) / b; }

int main() {
    // Problem sizes (small enough to test, big enough for profiling)
    int n = 128;       // number of rows in Q
    int n_inp = 128;   // number of rows in K and V
    int d = 64;        // feature dimension

    int B_r = 16;      // block tile rows
    int B_c = 16;      // block tile cols
    int block_dim_x = 32;
    int block_dim_y = 16;

    // Host allocations
    size_t size_Q = n * d * sizeof(float);
    size_t size_K = n_inp * d * sizeof(float);
    size_t size_V = n_inp * d * sizeof(float);
    size_t size_out = n * d * sizeof(float);
    size_t size_out_l = n * sizeof(float);

    float *h_Q = new float[n * d];
    float *h_K = new float[n_inp * d];
    float *h_V = new float[n_inp * d];

    // Initialize with some data
    for (int i = 0; i < n * d; i++) h_Q[i] = static_cast<float>(i % 13) * 0.1f;
    for (int i = 0; i < n_inp * d; i++) {
        h_K[i] = static_cast<float>((i % 7) * 0.2f);
        h_V[i] = static_cast<float>((i % 5) * 0.3f);
    }

    // Device allocations
    float *d_Q, *d_K, *d_V, *d_out, *d_out_l;
    CUDA_CHECK(cudaMalloc(&d_Q, size_Q));
    CUDA_CHECK(cudaMalloc(&d_K, size_K));
    CUDA_CHECK(cudaMalloc(&d_V, size_V));
    CUDA_CHECK(cudaMalloc(&d_out, size_out));
    CUDA_CHECK(cudaMalloc(&d_out_l, size_out_l));

    // Copy data to device
    CUDA_CHECK(cudaMemcpy(d_Q, h_Q, size_Q, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K, size_K, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V, size_V, cudaMemcpyHostToDevice));

    float scaling = 1.0f / sqrtf(static_cast<float>(d));
    int T_r = cdiv(n, B_r);
    int T_c = cdiv(n_inp, B_c);

    dim3 blocks(1, 1);
    dim3 threads(block_dim_x, block_dim_y);

    printf("Launching kernel...\n");

    // Kernel launch
    flash_attention_spilling_from_registers_k<<<blocks, threads>>>(
        d_out, 
        d_out_l,
        d_Q, 
        d_K, 
        d_V, 
        scaling,
        n,
        T_r,
        T_c
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("Kernel finished.\n");

    printf("Launching kernel...\n");

    // Kernel launch
    flash_attention_k<<<blocks, threads>>>(
        d_out, 
        d_out_l,
        d_Q, 
        d_K, 
        d_V, 
        scaling,
        n,
        T_r,
        T_c
    );
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    printf("Kernel finished.\n");

    // Cleanup
    delete[] h_Q;
    delete[] h_K;
    delete[] h_V;
    CUDA_CHECK(cudaFree(d_Q));
    CUDA_CHECK(cudaFree(d_K));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_out_l));

    return 0;
}
```

### 5.5 在 Notebook 中编译与校验 CUDA 核函数

```python
fname = "flash_attention"
module = get_loaded_cuda_module(fname)

for N_inp, N_out in TEST_DIMS:
    Q, K, V, _, O_expected, L_expected = get_test_tensors(N_inp, N_out, d)
    O_move_registers, L_move_registers = getattr(module, fname)(Q, K, V)
    check_close(
        O_move_registers, 
        O_expected,
        L_move_registers,
        L_expected,
    )
```

四组 `TEST_DIMS` 均通过校验（`O` 最大绝对误差 `4.47e-07`～`7.75e-07`，`L` 最大绝对误差 `4.77e-07`～`1.91e-06`）。同样加载并校验寄存器溢出对照版本：

```python
fname_spill_from_registers = "flash_attention_spilling_from_registers"
module_spilling_from_registers = get_loaded_cuda_module(fname_spill_from_registers)
O_cuda_spilling, L_cuda_spilling = getattr(module_spilling_from_registers, fname_spill_from_registers)(Q, K, V)
check_close(O_cuda_spilling, O_expected, L_cuda_spilling, L_expected)
```

校验输出：`O: 6.4075e-07`，`L: 1.9073e-06`。

---

## 6. 性能基准测试与 PTX / Nsight Compute 剖析

笔记本在 **NVIDIA A10G**（PyTorch 2.6.0, CUDA 12.6, cuDNN 91001）上对标准注意力、PyTorch SDPA 各类后端、自定义无溢出核函数与寄存器溢出核函数进行了系统对比。

### 6.1 PyTorch SDPA 不同后端对比（小矩阵 `N_out=32, N_inp=32, d=128`）

```python
# Benchmark first the different backends for scaled_dot_product_attention
# Note not much diference between different backends for a small tensor. 
from torch.nn.attention import sdpa_kernel, SDPBackend
N_out, N_inp = 32, 32
Q, K, V, _, _, _ = get_test_tensors(N_inp=N_inp, N_out=N_out, d=d)
Qhalf, Khalf, Vhalf = Q.to(torch.float16), K.to(torch.float16), V.to(torch.float16)

def run_sdpa_with_backend(Q, K, V, backend):
    with sdpa_kernel(backends=backend):
        torch.nn.functional.scaled_dot_product_attention(
            Q.unsqueeze(0).unsqueeze(0), 
            K.unsqueeze(0).unsqueeze(0), 
            V.unsqueeze(0).unsqueeze(0),
        )
    torch.cuda.synchronize()
print(f"\n\n**********\nDimensions: {N_out=}, {N_inp=}, {d=}")
print("\nExplicit softmax(Q @ K.T * scaling) @ V")
%timeit torch.softmax(Q @ K.T * scaling, dim=-1) @ V; torch.cuda.synchronize()
print("\nBackend: None")
%timeit torch.nn.functional.scaled_dot_product_attention(Q, K, V)
print("\nBackend: EFFICIENT_ATTENTION")
%timeit run_sdpa_with_backend(Q, K, V, backend=SDPBackend.EFFICIENT_ATTENTION)
print("\nBackend: FLASH_ATTENTION (f16)")
%timeit run_sdpa_with_backend(Qhalf, Khalf, Vhalf, backend=SDPBackend.FLASH_ATTENTION)
print("\nBackend: CUDNN_ATTENTION (f16)")
%timeit run_sdpa_with_backend(Qhalf, Khalf, Vhalf, backend=SDPBackend.CUDNN_ATTENTION)
```

NVIDIA A10G 实测结果（$N_{\text{out}} = 32, N_{\text{inp}} = 32, d = 128$）：

| 实现 / SDPA 后端 | 数据类型 | 实测耗时（`%timeit`） |
|---|---|---|
| 显式 `softmax(Q @ K.T * scaling) @ V` | FP32 | `64.9 μs ± 227 ns` |
| `scaled_dot_product_attention`（默认后端） | FP32 | `86.7 μs ± 176 ns` |
| `SDPBackend.EFFICIENT_ATTENTION` | FP32 | `69.1 μs ± 426 ns` |
| `SDPBackend.FLASH_ATTENTION` | FP16 | `70.4 μs ± 438 ns` |
| `SDPBackend.CUDNN_ATTENTION` | FP16 | `102 μs ± 34 μs` |

### 6.2 PyTorch SDPA vs 自定义核函数 vs 寄存器溢出版本

```python
# Check now run against 
for N_inp, N_out in TEST_DIMS:
    Q, K, V, _, _, _ = get_test_tensors(N_inp, N_out, d)
    print(f"\n\n**********\nDimensions: {N_out=}, {N_inp=}, {d=}")
    torch.cuda.synchronize()
    print("\n- Torch scaled_dot_product_attention")
    %timeit torch.nn.functional.scaled_dot_product_attention(Q, K, V); torch.cuda.synchronize()
    print("\n- Custom Flash Attention")
    %timeit getattr(module, fname)(Q, K, V); torch.cuda.synchronize()
    print("\n- Custom Flash Attention: spill from registers")
    %timeit getattr(module_spilling_from_registers, fname_spill_from_registers)(Q, K, V); torch.cuda.synchronize()
```

NVIDIA A10G 实测汇总表（$d = 128$，FP32）：

| 矩阵尺寸 $(N_{\text{out}}, N_{\text{inp}})$ | Torch SDPA | 自定义 `flash_attention` | 自定义 `spilling_from_registers` | 溢出相对无溢出降速倍数 |
|---|---|---|---|---|
| `(32, 32)` | `110 μs ± 397 ns` | **`40.1 μs ± 352 ns`** | `313 μs ± 717 ns` | **7.8× 变慢** |
| `(64, 128)` | `111 μs ± 657 ns` | **`77.2 μs ± 374 ns`** | `2.26 ms ± 1.2 μs` | **29.3× 变慢** |
| `(512, 512)` | **`115 μs ± 507 ns`** | `232 μs ± 739 ns` | `70.7 ms ± 9.33 μs` | **304.7× 变慢** |
| `(512, 1024)` | **`115 μs ± 623 ns`** | `432 μs ± 713 ns` | `141 ms ± 6.16 μs` | **326.4× 变慢** |

关键现象总结：
- 在小张量尺寸（如 `32 × 32` 与 `64 × 128`）上，自定义核函数执行开销甚至低于 PyTorch SDPA（受启动与调度开销主导）；
- 随着矩阵增大（`512 × 512` 及以上），教学版手写核函数因未充分利用 Tensor Core 与片上指令级并行而逐渐落后于高度优化的 PyTorch SDPA；
- 寄存器溢出版本在所有尺寸下都显著慢于无溢出版本和 PyTorch SDPA。

### 6.3 PTX 汇编与 Nsight Compute 寄存器溢出诊断

通过以下命令生成 PTX 汇编并使用 Nsight Compute 采集性能计数器：

```bash
# Get ptx files or use https://godbolt.org/
nvcc -ptx flash_attention.cu -o flash_attention.ptx
nvcc -ptx flash_attention_spilling_from_registers.cu -o flash_attention_spilling_from_registers.ptx

# Get ncu metrics
nvcc -O3 -o test_attention main.cu flash_attention.cu flash_attention_spilling_from_registers.cu
ncu ./test_attention
```

**PTX 对比**：在溢出版本（`flash_attention_spilling_from_registers.cu`）编译产出的 PTX 中，可直接观察到编译器分配了一块 8,320 字节的局部内存（`.local`）：

```ptx
.local .align 16 .b8 	__local_depot0[8320];
```

这里的 `8320` 字节精确对应线程内声明的三个局部数组：

```cuda
float l_i[B_r];       // 16 * 4 = 64 B
float m_i[B_r];       // 16 * 4 = 64 B
float O_i[B_r][d];    // 16 * 128 * 4 = 8192 B
                      // 合计 = 8320 B
```

**Nsight Compute 指标对比**：

| 指标（Metric） | 溢出核函数（`flash_attention_spilling_from_registers_k`） | 无溢出核函数（`flash_attention_k`） | 差异分析 |
|---|---|---|---|
| **Duration（耗时）** | **13.02 ms** | **2.10 ms** | 溢出版本慢约 **6×** |
| **Compute (SM) Throughput** | **0.26%** | **1.20%** | 无溢出版本计算吞吐高约 **5×** |
| **L2 Cache Throughput** | **1.71%** | **0.56%** | 溢出版本触发大量 L2 缓存访问（`.local` 溢出流量） |

---

## 7. 使用 `cuda-python`（NVRTC + Driver API）编译与发射核函数

安装依赖：`conda install conda-forge::cuda-python`。以下完整代码展示如何在纯 Python 中绕过 PyTorch C++ 扩展编译链，直接调用 NVRTC 将 `flash_attention.cu` 编译为 PTX，并通过 CUDA Driver API（`cuModuleLoadData` / `cuLaunchKernel`）打包参数指针并启动核函数：

```python
# Create program
from cuda import cuda, nvrtc

cuda_src_path = f"./flash_attention.cu"
cuda_src = Path(cuda_src_path).read_text()

N_inp = 32
N_out = 32
d = 128
B_r, B_c = 8, 32
T_r = (N_out + B_r -1) // B_r
T_c = (N_inp + B_r -1) // B_c
Q, K, V, scale_factor, O_expected, L_expected = get_test_tensors(N_inp, N_out, d)

err, prog = nvrtc.nvrtcCreateProgram(str.encode(cuda_src), b"flash_attention.cu", 0, [], [])

# Compile program
min, maj = torch.cuda.get_device_capability()
opts = [
    f"--gpu-architecture=compute_{min}{maj}".encode(), 
    "--device-as-default-execution-space".encode(),
    "--std=c++14".encode()]
err, = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)

print(err)

# Get PTX from compilation
err, ptxSize = nvrtc.nvrtcGetPTXSize(prog)
ptx = b" " * ptxSize
err, = nvrtc.nvrtcGetPTX(prog, ptx)
print(err)

err, logSize = nvrtc.nvrtcGetProgramLogSize(prog)
log = b" " * logSize
err, = nvrtc.nvrtcGetProgramLog(prog, log)
print(log.decode())
# print(ptx.decode())

# Load PTX as module data and retrieve function
err, module = cuda.cuModuleLoadData(ptx)
print(err)
err, kernel = cuda.cuModuleGetFunction(module, b"flash_attention_k")
print(err, kernel)

# Allocate tensors
# S3 = torch.zeros(N_out, N_out, device="cuda")
O_cuda_py = torch.zeros(N_out, d, device="cuda")
L_cuda_py = torch.zeros(N_out, device="cuda")

# To quote the official tutorial: (https://nvidia.github.io/cuda-python/overview.html)
# The following code example is not intuitive
# Subject to change in a future release

int_args = torch.tensor([0, T_r, T_c], dtype=torch.int32)
float_args = torch.tensor([scale_factor], dtype=torch.float32)
ptr_args = torch.tensor([i.data_ptr() for i in (O_cuda_py, L_cuda_py, Q, K, V)], dtype=torch.uint64)

args = torch.tensor([
    *(i.data_ptr() for i in ptr_args),
    *(i.data_ptr() for i in float_args),
    *(i.data_ptr() for i in int_args)], dtype=torch.uint64)

args
```

发射核函数并检验数值误差与耗时：

```python
def fn():
    err = cuda.cuLaunchKernel(
        kernel,
        T_r,  # grid x dim
        1,  # grid y dim
        1,  # grid z dim
        128,  # block x dim
        8,  # block y dim
        1,  # block z dim
        0,  # dynamic shared memory
        torch.cuda.current_stream().stream_id,  # stream
        args.data_ptr(),  # kernel arguments
        0,  # extra (ignore)
    )

fn()

(O_cuda_py - O_expected).abs().max()
```

```python
print(f"\n\n**********\nDimensions: {N_out=}, {N_inp=}, {d=}")
torch.cuda.synchronize()
print("\n- Custom Flash Attention: Cuda-python")
%timeit fn(); torch.cuda.synchronize()
```

实测结果：
- 最大绝对误差：`tensor(4.9174e-07, device='cuda:0')`；
- `N_out=32, N_inp=32, d=128` 实测耗时：**`28.3 μs ± 205 ns`**（较通过 PyTorch C++ 扩展调用时的 `40.1 μs` 进一步削减了约 `11.8 μs` 的框架调度与输出张量分配开销）。

---

## 8. 借助 `Thunder` 将自定义核函数接入 PyTorch `SDPA`

[Thunder](https://lightning.ai/docs/thunder/latest/fundamentals/installation.html) 允许以极简方式创建自定义 `OperatorExecutor`，将上述 `cuda-python` 启动的核函数注册为算子，并挂接到 `thunder.torch.scaled_dot_product_attention` 的执行变换（`execution_transform`）中：

```python
import thunder

attn_ex = thunder.extend.OperatorExecutor('attn_ex', version=0.01)
thunder.add_default_executor(attn_ex)

# [attn_ex, attn_ex, sdpa, nvfuser]

def my_attn_impl(query, key, value, scale):
    n_out, d = query.shape

    # S3 = torch.zeros(N_out, N_out, device="cuda")
    O3 = torch.zeros(N_out, d, device="cuda")
    L3 = torch.zeros(N_out, device="cuda")

    B_c = 16
    B_r = 16
    T_c = (N_inp + B_c - 1) // B_c
    T_r = (N_out + B_r - 1) // B_r

    int_args = torch.tensor([N_out, T_r, T_c], dtype=torch.int32)
    float_args = torch.tensor([scale_factor], dtype=torch.float32)
    ptr_args = torch.tensor([i.data_ptr() for i in (O3, L3, key, query, value)], dtype=torch.uint64)

    args = torch.tensor([
        *(i.data_ptr() for i in ptr_args),
        *(i.data_ptr() for i in float_args),
        *(i.data_ptr() for i in int_args)], dtype=torch.uint64
    )

    err, _ = cuda.cuLaunchKernel(
        kernel,
        T_r,  # grid x dim
        1,  # grid y dim
        1,  # grid z dim
        32, # block x dim
        32, # block y dim
        1,  # block z dim
        0,  # dynamic shared memory
        torch.cuda.current_stream().stream_id,  # stream
        args.data_ptr(),  # kernel arguments
        0,  # extra (ignore)
    )
    assert err == cuda.CUresult.CUDA_SUCCESS, err
    return O3, L3
```

定义算子元信息（`meta`）并注册到 `attn_ex`：

```python
## Register our implementation as an operator
def my_attn_meta(query, key, value, scale):
    return thunder.TensorProxy(like=query), thunder.TensorProxy(like=query, shape=(query.shape[:-1],))

my_attn = attn_ex.register_operator('my_attn', meta=my_attn_meta, fn=my_attn_impl)
```

编写适用条件检查器（`checker`）与图改写变换（`execution_transform`），挂载至 `thunder.torch.scaled_dot_product_attention`：

```python
def my_attn_checker(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
    if attn_mask is not None or dropout_p == 0.0 or is_causal:
        return False
    if len(query.shape) > 2:
            return (query.device.device_type == thunder.devices.DeviceType.CUDA and
                key.device == query.device and
                value.device == query.device)
    return False

def my_attn_transform(query, key, value, attn_masks=None, dropout_p=0.0, is_causal=False, scale=None):
    if scale is None:
        scale = query.size(-1) ** -0.5
    out = my_attn(query, key, value, scale)
    return out[0]

attn_ex.register_implementation(thunder.torch.scaled_dot_product_attention, checker=my_attn_checker,
                                  execution_transform=my_attn_transform)
```

使用 `thunder.jit` 编译运行并打印最终执行图 Trace：

```python
def test_fn(query, key, value):
        return torch.nn.functional.scaled_dot_product_attention(query, key, value, is_causal=False)

jfn = thunder.jit(test_fn)

print((jfn(Q, K, V).to("cpu") - test_fn(Q.to("cpu"), K.to("cpu"), V.to("cpu"))).abs().max())
print(thunder.last_traces(jfn)[-1])
```

实测输出最大误差为 `tensor(5.6624e-07)`，打印的执行 Trace（此时由于 `my_attn_checker` 中 `dropout_p == 0.0` 及 `len(query.shape) > 2` 返回 `False`，Thunder 自动回退至 `torch.nn.functional.scaled_dot_product_attention`）如下：

```python
# Constructed by Unwrap the actual return value
import torch
import torch.nn.functional
from thunder.executors.torchex import no_autocast

@torch.no_grad()
@no_autocast
def computation(query, key, value):
  # query: "cuda:0 f32[32, 128]"
  # key: "cuda:0 f32[32, 128]"
  # value: "cuda:0 f32[32, 128]"
  t41 = torch.nn.functional.scaled_dot_product_attention(query, key, value, None, 0.0, False, scale=None)
  return (t41,)
```

---

## 9. 实验硬件与软件环境（`Cuda info`）

```python
print_cuda_info()
```

笔记本完整运行环境快照：
- **PyTorch**：`2.6.0` | **CUDA**：`12.6` | **cuDNN**：`91001`
- **GPU**：`NVIDIA A10G`（23,028 MiB VRAM，Driver `550.163.01`，300 W TDP）
