# GPU MODE Lectures（逐讲中文双版本）

基于 [gpu-mode/lectures](https://github.com/gpu-mode/lectures) 构建的中文双版本学习站。仓库内全部 **36 个独立讲次** 均单独成页，各自提供「完整讲义版」与「交互精学版」对照阅读，保留原版 PPT/PDF 课件内容、Notebook、CUDA/Triton/Metal/C++ 源码及原仓库图表。

## 在线阅读

- 交互精学版：https://seanium.github.io/gpu-mode-lectures-cn/guide/
- 完整讲义版：https://seanium.github.io/gpu-mode-lectures-cn/

## 独立讲次目录

### 01 · CUDA 基础与性能调优
- **L01**：Profiling 与在 PyTorch 中集成 CUDA 内核（Mark Saroufim）
- **L02**：PMPP 第 1–3 章核心回顾（Andreas Koepf）
- **L03**：Getting Started With CUDA（Jeremy Howard）
- **L04**：GPU 计算与内存架构导论（Thomas Viehmann）
- **L05**：CUDA Matmul 进阶实战（Jeremy Howard）
- **L08**：CUDA 性能优化清单（Mark Saroufim）
- **L09**：GPU 并行归约与数值非确定性（Mark Saroufim）

### 02 · 注意力与长序列核函数
- **L12**：FlashAttention 原理与手写 CUDA 实现（Thomas Viehmann）
- **L13**：Ring Attention 与超长序列分布式注意力（Andreas Koepf）
- **L36**：CUTLASS 与 FlashAttention-3（Jay Shah）
- **L72**：StreamingLLM 与高效长上下文建模（Guangxuan Xiao）
- **L74**：位置编码演进与 PaTH Attention（Songlin Yang）

### 03 · Triton、融合算子与现代 DSL
- **L14**：A Practitioner's Guide to Triton（Umer Adil）
- **L18**：Fused Kernels 与 `torch.compile` 实战（Kapil Sharma）
- **L29**：Triton Internals 与 MLIR 编译器栈（Kapil Sharma）
- **L75**：GPU Programming Fundamentals + ThunderKittens（William Brandon & Simran Arora）
- **L79**：Mirage (MPK) — 编译 LLM 为 Mega Kernel（Mengdi Wu & Xinhao Cheng）
- **L104**：Gluon — 底层硬件可控的 Tile GPU 编程（Peter Bell, Mario Lezcano & Keren Zhou）

### 04 · 稀疏、量化与数值学
- **L11**：Sparsity 与 2:4 半结构化稀疏加速（Jesse Cai）
- **L30**：Quantized Training 低比特量化训练（Thien Tran）
- **L33**：BitBLAS / Ladder 混合精度低比特计算（Lei Wang）
- **L38**：ARM CPU 低比特量化内核（Scott Roy）
- **L42**：Turing GPU 8-Bit 整数矩阵乘法（Erik Schultheis）
- **L84**：Numerics and AI 数值学（Paulius Micikevicius）

### 05 · SASS、CuTe 布局代数与形式化
- **L37**：SASS 汇编与 GPU 微架构入门（Arun Demeure）
- **L57**：CuTe — Layout、Tensor、Copy 与 MMA Atoms（Cris Cecka）
- **L86**：Introduction to CuTeDSL（Vicki Wang）
- **L103**：CuTe Layout 代数基础与范畴论解释（Jack Carlisle & Jay Shah）
- **L114**：PyCuTe 深度解析（Cris Cecka）
- **L125**：Formalizing PTX in Lean（Ben & Tom Koska）

### 06 · 分布式通信、推理系统与跨平台后端
- **L17**：GPU 集合通信与 NCCL（Dan Johnson）
- **L25**：AMD ROCm Composable Kernel（Haocong Wang）
- **L31**：Apple Metal 内核编程（Nikita Shulga）
- **L35**：SGLang 高性能推理优化（Yineng Zhang）
- **L71**：FlexOlmo 灵活数据 MoE（Sewon Min）
- **L78**：Iris — Triton 多 GPU 对称内存编程（Muhammad Awad, Muhammad Osama & Brandon Potter）

## 本地构建

```bash
npm install
node build.mjs
```
