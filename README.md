# GPU MODE 开源课程体系（中文双版本）

基于 [gpu-mode/lectures](https://github.com/gpu-mode/lectures) 整理并构建的中文双版本学习站点，完整覆盖原仓库全部 36 个讲次代码/讲义目录与 L1–L125 课程索引。

## 在线阅读

- 交互精学版：https://seanium.github.io/gpu-mode-lectures-cn/guide/
- 完整讲义版：https://seanium.github.io/gpu-mode-lectures-cn/

两版本章节路径一一对应，可通过页面顶部切换器随时跳转。

## 版本说明

- **交互精学版（`/guide/`）**：按模块拆解核心概念、展开底层数学与微架构推导（Roofline 算术强度、H100 SM 占用率边界、Online Softmax / LSE 合并、Triton L2 Swizzling、CuTe 布局代数、低比特浮点精度与通信带宽模型），并内置 5 个交互实验组件与课后自测题。
- **完整讲义版（`/`）**：按讲次完整整理各讲幻灯片、Notebook、CUDA / Triton / SASS / CuTe / Metal 源码及原仓库图表，保留 L1–L125 完整目录索引。

## 目录结构

| 模块 | 覆盖讲次 | 核心主题 |
| --- | --- | --- |
| Part 0 | 课程总览 | L1–L125 完整目录索引与 `utils.py` 基准工具 |
| Part 1 | L1–L5 | PyTorch Profiling、`load_inline`、PTX、PMPP 内存模型与分块 Matmul |
| Part 2 | L8–L9 | CUDA 性能优化清单（合并访存、Bank 冲突、占用率、私有化）与并行归约 |
| Part 3 | L12, L13, L36, L72 | 手写 FlashAttention、寄存器溢出、Ring Attention、FA3（Hopper）与 StreamingLLM |
| Part 4 | L14, L18, L29, L104 | Triton 实战、L2 Swizzling、`torch.compile` 融合、MLIR 编译器栈与 Gluon |
| Part 5 | L11, L30, L38, L42, L84 | 2:4 半结构化稀疏、量化训练、低比特核函数、Turing INT8 与 AI 数值学 |
| Part 6 | L37, L57, L86, L103, L114, L125 | SASS 微架构、CuTe 布局代数、CuTe DSL / PyCuTe 与 Lean 4 形式化 PTX |
| Part 7 | L17, L35, L71, L78 | PyTorch DDP / NCCL、SGLang 极致调优、FlexOlmo 与 Iris 多卡融合编程 |
| Part 8 | L25, L31, L33, L74, L75, L79 | AMD ROCm CK、Apple Metal、BitBLAS、PaTH、ThunderKittens 与 Mirage |

## 本地构建

```bash
npm install
node build.mjs
```

生成产物位于 `docs/` 目录。

## 致谢与许可

原课程资料版权归 GPU MODE 社区及各位讲者所有，本仓库仅作中文整理、推导补充与交互可视化呈现，采用 MIT 许可。
