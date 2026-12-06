import fs from 'node:fs';
import path from 'node:path';
import MarkdownIt from 'markdown-it';
import hljs from 'highlight.js';

const ROOT = process.cwd();
const CONTENT_DIR = path.join(ROOT, 'content');
const GUIDE_DIR = path.join(ROOT, 'content-guide');
const SRC_DIR = path.join(ROOT, 'site-src');
const OUT_DIR = path.join(ROOT, 'docs');

export const CHAPTERS = [
  { file: 'index.md', slug: '', part: 'Overview', short: '课程总览与全部讲次索引', title: 'GPU MODE 开源课程体系（逐讲中文双版本）', subtitle: '完整覆盖 gpu-mode/lectures 全部 36 讲原始课件、代码与 Notebook（74 页双版本）', group: '课程总览', upstreamDir: '' },

  // Group 1: CUDA 基础与性能调优 (7)
  { file: 'lecture-001.md', slug: 'lecture-001', part: 'L01', short: 'L01 Profiling & PyTorch CUDA', title: 'Lecture 1: Profiling 与在 PyTorch 中集成 CUDA 内核', subtitle: 'Mark Saroufim · load_inline、PyTorch Profiler、ncu/nsys、Triton/Numba 与 PTX 对比', group: '01 · CUDA 基础与性能调优', upstreamDir: 'lecture_001' },
  { file: 'lecture-002.md', slug: 'lecture-002', part: 'L02', short: 'L02 PMPP Ch.1–3 精讲', title: 'Lecture 2: PMPP 第 1–3 章核心回顾', subtitle: 'Andreas Koepf · 异构计算、网格/块/线程索引、向量加法、灰度图与均值滤波内核', group: '01 · CUDA 基础与性能调优', upstreamDir: 'lecture_002' },
  { file: 'lecture-003.md', slug: 'lecture-003', part: 'L03', short: 'L03 Getting Started With CUDA', title: 'Lecture 3: 从 Python 入门 CUDA 编程', subtitle: 'Jeremy Howard · 从零构建矩阵乘法与图像核、Python/Numba/C++/CUDA 渐进式实现', group: '01 · CUDA 基础与性能调优', upstreamDir: 'lecture_003' },
  { file: 'lecture-004.md', slug: 'lecture-004', part: 'L04', short: 'L04 计算与内存架构导论', title: 'Lecture 4: GPU 计算与内存架构导论', subtitle: 'Thomas Viehmann · PMPP Ch.4–5、SM 调度、Warp 执行、Global/Shared Memory 与 Roofline', group: '01 · CUDA 基础与性能调优', upstreamDir: 'lecture_004' },
  { file: 'lecture-005.md', slug: 'lecture-005', part: 'L05', short: 'L05 CUDA Matmul 进阶', title: 'Lecture 5: Python 程序员的 CUDA 进阶实战（Matmul）', subtitle: 'Jeremy Howard · 从 Naive GEMM 到 Shared Memory 分块、Bank 冲突与内核调优实战', group: '01 · CUDA 基础与性能调优', upstreamDir: 'lecture_005' },
  { file: 'lecture-008.md', slug: 'lecture-008', part: 'L08', short: 'L08 CUDA 性能优化清单', title: 'Lecture 8: CUDA 性能优化清单（Performance Checklist）', subtitle: 'Mark Saroufim · Coalescing、Tiling、Thread Coarsening、Occupancy、Warp Divergence 与 Privatization', group: '01 · CUDA 基础与性能调优', upstreamDir: 'lecture_008' },
  { file: 'lecture-009.md', slug: 'lecture-009', part: 'L09', short: 'L09 Reductions 归约算子', title: 'Lecture 9: GPU 并行归约（Reductions）与数值非确定性', subtitle: 'Mark Saroufim · 树形归约、分歧消除、多流/分段归约、浮点精度敏感性与非确定性分析', group: '01 · CUDA 基础与性能调优', upstreamDir: 'lecture_009' },

  // Group 2: 注意力与长序列核函数 (5)
  { file: 'lecture-012.md', slug: 'lecture-012', part: 'L12', short: 'L12 FlashAttention 手写实现', title: 'Lecture 12: FlashAttention 原理与手写 CUDA 实现', subtitle: 'Thomas Viehmann · Online Softmax 分块推导、完整 CUDA 源码与寄存器溢出（Spilling）诊断', group: '02 · 注意力与长序列核函数', upstreamDir: 'lecture_012' },
  { file: 'lecture-013.md', slug: 'lecture-013', part: 'L13', short: 'L13 Ring Attention', title: 'Lecture 13: Ring Attention 与超长序列分布式注意力', subtitle: 'Andreas Koepf · 环形 KV 通信隐藏、数值稳定 LogSumExp 合并与序列长度 FLOPS 缩放分析', group: '02 · 注意力与长序列核函数', upstreamDir: 'lecture_013' },
  { file: 'lecture-036.md', slug: 'lecture-036', part: 'L36', short: 'L36 CUTLASS & FlashAttention-3', title: 'Lecture 36: CUTLASS 与 FlashAttention-3（Hopper 架构）', subtitle: 'Jay Shah · Hopper TMA 异步搬运、WGMMA 流水线、Warp Specialization、Ping-Pong 调度与 FP8 块量化', group: '02 · 注意力与长序列核函数', upstreamDir: 'lecture_036' },
  { file: 'lecture-072.md', slug: 'lecture-072', part: 'L72', short: 'L72 StreamingLLM 长上下文', title: 'Lecture 72: StreamingLLM 与高效长上下文大模型建模', subtitle: 'Guangxuan Xiao · Attention Sink 现象机制、滚动 KV Cache、DuoAttention 与无限流式推理', group: '02 · 注意力与长序列核函数', upstreamDir: 'lecture_072' },
  { file: 'lecture-074.md', slug: 'lecture-074', part: 'L74', short: 'L74 位置编码与 PaTH Attention', title: 'Lecture 74: 位置编码演进与 PaTH Attention', subtitle: 'Songlin Yang · RoPE 局限、状态转移视角、Householder 反射变换、PaTH 块并行算法与硬件高效实现', group: '02 · 注意力与长序列核函数', upstreamDir: 'lecture_074' },

  // Group 3: Triton、融合算子与现代 DSL (6)
  { file: 'lecture-014.md', slug: 'lecture-014', part: 'L14', short: 'L14 Triton 实战指南', title: 'Lecture 14: A Practitioner\'s Guide to Triton', subtitle: 'Umer Adil · CUDA vs Triton 编程心智、2D Offset、L2 Cache Swizzling、调试器与 Matmul/Softmax 实战', group: '03 · Triton、融合算子与现代 DSL', upstreamDir: 'lecture_014' },
  { file: 'lecture-018.md', slug: 'lecture-018', part: 'L18', short: 'L18 Fused Kernels 融合算子', title: 'Lecture 18: 融合算子（Fused Kernels）与 torch.compile 实战', subtitle: 'Kapil Sharma · DLRM Index Hash 优化、LoRA on MLP 融合、TorchInductor Triton 代码生成与 Profiler 对比', group: '03 · Triton、融合算子与现代 DSL', upstreamDir: 'lecture_018' },
  { file: 'lecture-029.md', slug: 'lecture-029', part: 'L29', short: 'L29 Triton 编译器内部原理', title: 'Lecture 29: Triton Internals — 从 Python AST 到 MLIR 与 PTX', subtitle: 'Kapil Sharma · TTIR → TTGIR → LLVM IR → PTX/CUBIN 全链路编译 Pass、布局推导与后端架构', group: '03 · Triton、融合算子与现代 DSL', upstreamDir: 'lecture_029' },
  { file: 'lecture-075.md', slug: 'lecture-075', part: 'L75', short: 'L75 GPU 基础与 ThunderKittens', title: 'Lecture 75: GPU 编程基石与 ThunderKittens', subtitle: 'William Brandon & Simran Arora · 现代 GPU 硬件吞吐瓶颈与 Tile-based CUDA C++ DSL（TK）设计哲学', group: '03 · Triton、融合算子与现代 DSL', upstreamDir: 'lecture_075' },
  { file: 'lecture-079.md', slug: 'lecture-079', part: 'L79', short: 'L79 Mirage (MPK) 超大核', title: 'Lecture 79: Mirage (MPK) — 将整张 LLM 编译为 Mega Kernel', subtitle: 'Mengdi Wu & Xinhao Cheng · 持久化单核执行图、消除核间启动/访存屏障与多级张量代数超优化', group: '03 · Triton、融合算子与现代 DSL', upstreamDir: 'lecture_079' },
  { file: 'lecture-104.md', slug: 'lecture-104', part: 'L104', short: 'L104 Gluon 底层方言', title: 'Lecture 104: Gluon — 具备底层硬件控制力的 Tile GPU 编程', subtitle: 'Peter Bell, Mario Lezcano & Keren Zhou · 显式布局、TMA、WGMMA/tcgen05、TMEM 与 Warp Specialization', group: '03 · Triton、融合算子与现代 DSL', upstreamDir: 'lecture_104' },

  // Group 4: 稀疏、量化与数值学 (6)
  { file: 'lecture-011.md', slug: 'lecture-011', part: 'L11', short: 'L11 Sparsity 2:4 稀疏加速', title: 'Lecture 11: 深度学习中的稀疏性（Sparsity）与 2:4 硬件加速', subtitle: 'Jesse Cai · 2:4 半结构化稀疏 Tensor Core 编码、PyTorch SemiStructuredSparseTensor 与端到端压缩收益', group: '04 · 稀疏、量化与数值学', upstreamDir: 'lecture_011' },
  { file: 'lecture-030.md', slug: 'lecture-030', part: 'L30', short: 'L30 Quantized Training 量化训练', title: 'Lecture 30: 低比特量化训练（Quantized Training）', subtitle: 'Thien Tran · INT8/FP8 前反向量化矩阵乘、动态缩放因子、梯度数值稳定性与 PyTorch 实战 Notebook', group: '04 · 稀疏、量化与数值学', upstreamDir: 'lecture_030' },
  { file: 'lecture-033.md', slug: 'lecture-033', part: 'L33', short: 'L33 BitBLAS 混合精度计算', title: 'Lecture 33: BitBLAS / Ladder — 高效混合精度低比特深度学习计算', subtitle: 'Lei Wang · $W_{A}A_{B}$ 异构位宽 GEMM、LOP3 快速反量化、数据布局变换与 NVIDIA/AMD 跨平台代码生成', group: '04 · 稀疏、量化与数值学', upstreamDir: 'lecture_033' },
  { file: 'lecture-038.md', slug: 'lecture-038', part: 'L38', short: 'L38 ARM CPU 低比特内核', title: 'Lecture 38: ARM CPU 低比特量化核函数设计', subtitle: 'Scott Roy · ARM NEON / SDOT / I8MM 指令集、KleidiAI / TorchAO 4-bit 权重量化打包与缓存分块', group: '04 · 稀疏、量化与数值学', upstreamDir: 'lecture_038' },
  { file: 'lecture-042.md', slug: 'lecture-042', part: 'L42', short: 'L42 Turing INT8 矩阵乘', title: 'Lecture 42/43: Turing GPU 上的 8-Bit 整数矩阵乘法', subtitle: 'Erik Schultheis · 不写内联汇编驱动 Tensor Core（WMMA vs dp4a）、确定性测试与指令吞吐深度剖析', group: '04 · 稀疏、量化与数值学', upstreamDir: 'lecture_042' },
  { file: 'lecture-084.md', slug: 'lecture-084', part: 'L84', short: 'L84 Numerics and AI 数值学', title: 'Lecture 84: AI 数值学（Numerics and AI）', subtitle: 'Paulius Micikevicius · FP32/TF32/BF16/FP16/FP8(E4M3/E5M2)/MXFP4 表示、舍入误差、累加精度与缩放法则', group: '04 · 稀疏、量化与数值学', upstreamDir: 'lecture_084' },

  // Group 5: SASS、CuTe 布局代数与形式化 (6)
  { file: 'lecture-037.md', slug: 'lecture-037', part: 'L37', short: 'L37 SASS 与 GPU 微架构', title: 'Lecture 37: SASS 汇编与 GPU 微架构入门', subtitle: 'Arun Demeure · 指令编码、控制码（Stall/Yield/Barrier）、寄存器 Bank 冲突、双发射与 SASS 性能诊断', group: '05 · SASS、CuTe 布局代数与形式化', upstreamDir: 'lecture_037' },
  { file: 'lecture-057.md', slug: 'lecture-057', part: 'L57', short: 'L57 CuTe 核心概念与张量抽象', title: 'Lecture 57: CuTe — Layout、Tensor、Copy/MMA Atoms 体系', subtitle: 'Cris Cecka · 层次化 Shape/Stride、Tensor 分区（local_tile/local_partition）与 TiledCopy/TiledMMA 抽象', group: '05 · SASS、CuTe 布局代数与形式化', upstreamDir: 'lecture_057' },
  { file: 'lecture-086.md', slug: 'lecture-086', part: 'L86', short: 'L86 CuTeDSL 入门与竞赛实战', title: 'Lecture 86: Introduction to CuTeDSL（Python 编写高性能 CUTLASS 内核）', subtitle: 'Vicki Wang · CuTeDSL 编译流程、Layout/TV-Layout 编写、Async Copy/TMA 与 Blackwell 内核优化实践', group: '05 · SASS、CuTe 布局代数与形式化', upstreamDir: 'lecture_086' },
  { file: 'lecture-103.md', slug: 'lecture-103', part: 'L103', short: 'L103 CuTe 布局代数与范畴论', title: 'Lecture 103: CuTe Layout 代数基础与范畴论解释', subtitle: 'Jack Carlisle & Jay Shah · Coalesce、Complement、Composition、Logical Product/Divide 的严格数学证明', group: '05 · SASS、CuTe 布局代数与形式化', upstreamDir: 'lecture_103' },
  { file: 'lecture-114.md', slug: 'lecture-114', part: 'L114', short: 'L114 PyCuTe 深度解析', title: 'Lecture 114: PyCuTe — Python 中的 CuTe 代数与原语', subtitle: 'Cris Cecka · PyCuTe 语义模型、布局可视化与推导、零开销元编程与动态/静态混合表达', group: '05 · SASS、CuTe 布局代数与形式化', upstreamDir: 'lecture_114' },
  { file: 'lecture-125.md', slug: 'lecture-125', part: 'L125', short: 'L125 Lean 形式化验证 PTX', title: 'Lecture 125: Formalizing PTX in Lean — GPU 汇编的形式化验证', subtitle: 'Ben & Tom Koska · 在 Lean 4 中建模 PTX 语义、位向量与内存模型、证明内核等价性与正确性', group: '05 · SASS、CuTe 布局代数与形式化', upstreamDir: 'lecture_125' },

  // Group 6: 分布式通信、推理系统与跨平台后端 (6)
  { file: 'lecture-017.md', slug: 'lecture-017', part: 'L17', short: 'L17 GPU 集合通信 (NCCL)', title: 'Lecture 17: GPU 集合通信与 NCCL 底层原理', subtitle: 'Dan Johnson · Ring/Tree AllReduce 带宽延迟模型、NVLink/PCIe 拓扑、PyTorch DDP 桶化重叠与源码实战', group: '06 · 分布式通信、推理与跨平台', upstreamDir: 'lecture_017' },
  { file: 'lecture-025.md', slug: 'lecture-025', part: 'L25', short: 'L25 AMD ROCm Composable Kernel', title: 'Lecture 25: AMD ROCm Composable Kernel (CK) 架构解析', subtitle: 'Haocong Wang · CDNA/MI300 MFMA 矩阵核心、CK 张量坐标变换（Tensor Descriptor）与融合算子设计', group: '06 · 分布式通信、推理与跨平台', upstreamDir: 'lecture_025' },
  { file: 'lecture-031.md', slug: 'lecture-031', part: 'L31', short: 'L31 Apple Metal 内核编程', title: 'Lecture 31: Beginner\'s Guide to Apple Metal Kernels', subtitle: 'Nikita Shulga · Apple Silicon 统一内存、Threadgroup/Simdgroup 矩阵原语与 Metal GEMM 性能调优源码', group: '06 · 分布式通信、推理与跨平台', upstreamDir: 'lecture_031' },
  { file: 'lecture-035.md', slug: 'lecture-035', part: 'L35', short: 'L35 SGLang 性能优化', title: 'Lecture 35: SGLang 高性能 LLM 推理系统优化实践', subtitle: 'Yineng Zhang · RadixAttention 前缀复用、零开销 CPU 调度器、CUDA Graphs、压缩有限状态机与多卡优化', group: '06 · 分布式通信、推理与跨平台', upstreamDir: 'lecture_035' },
  { file: 'lecture-071.md', slug: 'lecture-071', part: 'L71', short: 'L71 FlexOlmo 灵活数据 MoE', title: 'Lecture 71: FlexOlmo — 面向灵活数据授权的开放混合专家模型', subtitle: 'Sewon Min · 独立专家训练、免重训专家拼装与移除、路由协调机制与数据隐私/合规缩放实验', group: '06 · 分布式通信、推理与跨平台', upstreamDir: 'lecture_071' },
  { file: 'lecture-078.md', slug: 'lecture-078', part: 'L78', short: 'L78 Iris 多卡 Triton 编程', title: 'Lecture 78: Iris — 用 Triton 实现原生多 GPU 对称内存编程', subtitle: 'Muhammad Awad, Muhammad Osama & Brandon Potter · 单核计算通信融合、对称堆与细粒度多卡 GEMM+AllReduce', group: '06 · 分布式通信、推理与跨平台', upstreamDir: 'lecture_078' }
];

const UPSTREAM_URL = 'https://github.com/gpu-mode/lectures';
const REPO_URL = 'https://github.com/Seanium/gpu-mode-lectures-cn';

function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}

function makeMd() {
  return new MarkdownIt({
    html: true,
    linkify: false,
    typographer: false,
    highlight(str, lang) {
      if (lang && hljs.getLanguage(lang)) {
        try { return `<pre><code class="hljs language-${lang}">${hljs.highlight(str, { language: lang, ignoreIllegals: true }).value}</code></pre>`; } catch {}
      }
      return `<pre><code class="hljs">${escapeHtml(str)}</code></pre>`;
    }
  });
}

function stripFrontmatter(mdText) {
  const m = mdText.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/);
  return m ? mdText.slice(m[0].length) : mdText;
}

function normalizeKramdownMath(rawText, forceInline = false) {
  return rawText.replace(/\$\$([\s\S]*?)\$\$/g, (match, inner, offset, full) => {
    const hasBlockEnv = /\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}/.test(inner);
    if (hasBlockEnv || inner.includes('\n')) return `\\[${inner}\\]`;
    if (forceInline) return `\\(${inner}\\)`;
    const lineStart = full.lastIndexOf('\n', offset - 1) + 1;
    let lineEnd = full.indexOf('\n', offset + match.length);
    if (lineEnd === -1) lineEnd = full.length;
    const before = full.slice(lineStart, offset).trim().replace(/^[>\s]+/, '');
    const after = full.slice(offset + match.length, lineEnd).trim();
    return (before === '' && after === '') ? `\\[${inner}\\]` : `\\(${inner}\\)`;
  });
}

function renderMarkdownProtected(rawMd, mdEngine) {
  const store = [];
  const hold = (text) => { const id = store.length; store.push(text); return `@@HOLD_${id}@@`; };
  let s = rawMd;
  s = s.replace(/(^|\n)(```[^\n]*\n[\s\S]*?\n```|~~~[^\n]*\n[\s\S]*?\n~~~)/g, (_, pre, block) => pre + hold(block));
  s = s.replace(/`[^`\n]+`/g, (m) => hold(m));
  s = normalizeKramdownMath(s, false);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => hold(m));
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => hold(m));
  s = s.replace(/\\begin\{(equation\*?|align\*?|gather\*?|multline\*?|eqnarray\*?)\}[\s\S]*?\\end\{\1\}/g, (m) => hold(m));
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => hold(m));
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => hold(m));
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  const mathPlaceholders = new Set();
  for (let i = 0; i < store.length; i++) {
    const v = store[i];
    if (v.startsWith('```') || v.startsWith('~~~') || v.startsWith('`')) s = s.replace(`@@HOLD_${i}@@`, () => v);
    else mathPlaceholders.add(i);
  }
  let html = mdEngine.render(s);
  for (const i of mathPlaceholders) html = html.replaceAll(`@@HOLD_${i}@@`, () => store[i]);
  return html;
}

function renderInlineProtected(rawText, mdEngine) {
  const store = [];
  let s = rawText;
  s = s.replace(/`[^`\n]+`/g, (m) => { const i = store.length; store.push({ t: m, code: true }); return `@@IH_${i}@@`; });
  s = normalizeKramdownMath(s, true);
  s = s.replace(/\\\[[\s\S]*?\\\]/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\$\$[\s\S]*?\$\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\\\([\s\S]*?\\\)/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/(?<!\\)\$(?!\$)(?!\s)(?:\\.|[^$\\\n])+?(?<!\s)(?<!\\)\$/g, (m) => { const i = store.length; store.push({ t: m, code: false }); return `@@IH_${i}@@`; });
  s = s.replace(/\*\*(?!\s)((?:(?!\*\*)[^\n])+?)(?<!\s)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/(?<!\*)\*(?!\s)([^*\n]*[\u4e00-\u9fff“”（）《》「」][^*\n]*?)(?<!\s)\*(?!\*)/g, '<em>$1</em>');
  for (let i = 0; i < store.length; i++) if (store[i].code) s = s.replace(`@@IH_${i}@@`, () => store[i].t);
  let html = mdEngine.renderInline(s);
  for (let i = 0; i < store.length; i++) if (!store[i].code) html = html.replaceAll(`@@IH_${i}@@`, () => store[i].t);
  return html;
}

function slugify(text, used) {
  let base = text.replace(/<[^>]+>/g, '').toLowerCase().replace(/[^\p{L}\p{N}\s-]/gu, '').trim().replace(/\s+/g, '-') || 'sec';
  let id = base, n = 2;
  while (used.has(id)) id = `${base}-${n++}`;
  used.add(id);
  return id;
}

function processChapterContent(rawBody, assetPrefix, mdEngine) {
  const footnotes = [];
  const blockStore = [];
  const stashBlock = (html) => { const id = blockStore.length; blockStore.push(html); return `\n\n<div data-stash="${id}"></div>\n\n`; };
  let text = rawBody;

  // Bracket-safe image replacement
  text = text.replace(/!\[((?:[^\]\\]|\\.|\[[^\]]*\])*)\]\((\/?assets\/[^)]+)\)/g, (_, alt, p) => {
    const clean = p.replace(/^\/+/, '');
    const encoded = clean.split('/').map(seg => encodeURIComponent(decodeURIComponent(seg))).join('/');
    const capHtml = alt ? renderInlineProtected(alt, mdEngine) : '';
    return stashBlock(`<figure class="book-figure"><img src="${assetPrefix}${encoded}" alt="${escapeHtml(alt)}" loading="lazy" />${capHtml ? `<figcaption>${capHtml}</figcaption>` : ''}</figure>`);
  });

  text = text.replace(/<d-footnote>([\s\S]*?)<\/d-footnote>/g, (_, inner) => {
    const idx = footnotes.length + 1;
    const rendered = renderInlineProtected(inner.trim(), mdEngine);
    footnotes.push({ idx, html: rendered });
    return `<button type="button" class="fn-ref" id="fnref-${idx}" data-fn="${idx}">[${idx}]</button><span class="fn-inline" id="fn-inline-${idx}" hidden><strong>[注 ${idx}]</strong> ${rendered}</span>`;
  });

  // Attribute-order-safe markdown="1" block processor
  function replaceBalanced(input) {
    const openRe = /<(p|h[1-6]|div)\b(?=[^>]*\bmarkdown=(?:"1"|'1'|1))([^>]*)>/i;
    let out = input, guard = 0;
    while (guard++ < 500) {
      const m = openRe.exec(out);
      if (!m) break;
      const tag = m[1].toLowerCase();
      const attrs = m[2].replace(/\s*\bmarkdown=(?:"1"|'1'|1)/i, '');
      const startIdx = m.index, contentStart = startIdx + m[0].length;
      const tagTokenRe = new RegExp(`<(\\/?)${tag}\\b[^>]*>`, 'gi');
      tagTokenRe.lastIndex = contentStart;
      let depth = 1, endTagStart = -1, endTagEnd = -1, tm;
      while ((tm = tagTokenRe.exec(out)) !== null) {
        if (tm[1] === '/') { depth--; if (depth === 0) { endTagStart = tm.index; endTagEnd = tm.index + tm[0].length; break; } }
        else if (!tm[0].endsWith('/>')) depth++;
      }
      if (endTagStart === -1) break;
      const rawInner = replaceBalanced(out.slice(contentStart, endTagStart));
      let renderedInner = tag === 'div' ? renderMarkdownProtected(rawInner.trim(), mdEngine) : renderInlineProtected(rawInner.trim(), mdEngine);
      for (let i = 0; i < blockStore.length; i++) renderedInner = renderedInner.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
      out = out.slice(0, startIdx) + stashBlock(`<${tag}${attrs}>${renderedInner}</${tag}>`) + out.slice(endTagEnd);
    }
    return out;
  }
  text = replaceBalanced(text);

  text = text.replace(/\{%\s*details\s+([\s\S]*?)%\}([\s\S]*?)\{%\s*enddetails\s*%\}/g, (_, summary, body) => {
    let innerHtml = renderMarkdownProtected(body.trim(), mdEngine);
    for (let i = 0; i < blockStore.length; i++) innerHtml = innerHtml.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
    const sumHtml = renderInlineProtected(summary.trim(), mdEngine);
    return stashBlock(`<details class="problem-details"><summary>${sumHtml}</summary><div class="details-body">${innerHtml}</div></details>`);
  });

  let html = renderMarkdownProtected(text, mdEngine);
  for (let i = 0; i < blockStore.length; i++) html = html.replace(`<div data-stash="${i}"></div>`, () => blockStore[i]);
  html = html.replace(/<table>([\s\S]*?)<\/table>/g, '<div class="table-wrap"><table>$1</table></div>');

  const toc = [], usedIds = new Set();
  html = html.replace(/<(h[23])>([\s\S]*?)<\/\1>/g, (_, tag, inner) => {
    let customId = null;
    let cleanInner = inner.replace(/\s*\{#([a-zA-Z0-9_-]+)\}\s*$/, (__, id) => { customId = id; return ''; });
    const id = customId || slugify(cleanInner, usedIds);
    usedIds.add(id);
    toc.push({ tag, id, text: cleanInner.replace(/<[^>]+>/g, '').trim() });
    return `<${tag} id="${id}">${cleanInner}</${tag}>`;
  });

  return { html, toc, footnotes };
}

function buildSidebar(currentSlug, editionPrefix) {
  const groups = [], gMap = new Map();
  for (const ch of CHAPTERS) {
    if (!gMap.has(ch.group)) { const arr = []; gMap.set(ch.group, arr); groups.push({ name: ch.group, items: arr }); }
    gMap.get(ch.group).push(ch);
  }
  return groups.map(g => {
    const links = g.items.map(ch => {
      const href = ch.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${ch.slug}/`;
      return `<a class="nav-link${ch.slug === currentSlug ? ' active' : ''}" href="${href}"><span class="nav-part">${ch.part}</span><span>${ch.short}</span></a>`;
    }).join('\n');
    return `<div class="sidebar-group-title">${g.name}</div>\n${links}`;
  }).join('\n');
}

function buildPageHtml(ch, idx, rendered, edition) {
  const isRoot = ch.slug === '';
  const isGuide = edition === 'guide';
  const editionPrefix = isRoot ? './' : '../';
  const assetPrefix = isGuide ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
  const prev = idx > 0 ? CHAPTERS[idx - 1] : null;
  const next = idx < CHAPTERS.length - 1 ? CHAPTERS[idx + 1] : null;
  const fullHref = isGuide ? (isRoot ? '../index.html' : `../../${ch.slug}/`) : (isRoot ? './index.html' : './');
  const guideHref = isGuide ? (isRoot ? './index.html' : './') : (isRoot ? './guide/' : `../guide/${ch.slug}/`);
  const upstreamLink = ch.upstreamDir ? `${UPSTREAM_URL}/tree/main/${ch.upstreamDir}` : UPSTREAM_URL;
  const upstreamLabel = ch.upstreamDir ? `gpu-mode/lectures/${ch.upstreamDir}` : 'gpu-mode/lectures';
  const tocHtml = rendered.toc.length
    ? `<aside class="toc-sidebar" aria-label="本页目录"><div class="toc-title">本页目录</div><ul class="toc-list">${rendered.toc.map(t => `<li class="toc-${t.tag}"><a href="#${t.id}">${escapeHtml(t.text)}</a></li>`).join('')}</ul></aside>`
    : `<aside class="toc-sidebar"></aside>`;
  const footnotesHtml = rendered.footnotes.length
    ? `<section class="endnotes-section" id="footnotes"><h2>本节注释</h2><ol>${rendered.footnotes.map(f => `<li id="fn-${f.idx}">${f.html} <a class="fn-back" href="#fnref-${f.idx}">↩ 返回正文</a></li>`).join('')}</ol></section>`
    : '';
  const prevHref = prev ? (prev.slug === '' ? `${editionPrefix}index.html` : `${editionPrefix}${prev.slug}/`) : '';
  const nextHref = next ? `${editionPrefix}${next.slug}/` : '';

  return `<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>${escapeHtml(ch.title)} · ${isGuide ? '交互精学版' : '完整讲义版'} · GPU MODE</title>
  <meta name="description" content="${escapeHtml(ch.subtitle)}" />
  <link rel="stylesheet" href="${assetPrefix}assets/styles.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/highlight.js@11.10.0/styles/github-dark.min.css" />
  <script>
    window.MathJax = {
      tex: { inlineMath: [['$', '$'], ['\\\\(', '\\\\)']], displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']], processEscapes: true, tags: 'ams' },
      options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
    };
  </script>
  <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
</head>
<body>
  <div class="progress-bar" id="readProgress"></div>
  <header class="site-header">
    <div class="header-left">
      <button type="button" class="menu-btn" id="menuToggle" aria-label="打开章节目录">☰</button>
      <a class="brand" href="${editionPrefix}index.html">GPU MODE Lectures<span>${isGuide ? '交互精学版' : '完整讲义版'}</span></a>
    </div>
    <div class="header-right">
      <nav class="version-switch" aria-label="切换阅读版本">
        <a href="${guideHref}" class="${isGuide ? 'active' : ''}">交互精学版</a>
        <a href="${fullHref}" class="${!isGuide ? 'active' : ''}">完整讲义版</a>
      </nav>
      <a class="icon-btn" href="${upstreamLink}" target="_blank" rel="noopener">原课件 ↗</a>
      <a class="icon-btn" href="${REPO_URL}" target="_blank" rel="noopener" aria-label="GitHub 仓库" title="查看 GitHub 仓库">
        <svg viewBox="0 0 16 16" width="16" height="16" fill="currentColor" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
      </a>
      <button type="button" class="icon-btn" id="themeToggle">☾ 深色</button>
    </div>
  </header>
  <div class="sidebar-backdrop" id="sidebarBackdrop" hidden></div>
  <div class="page-shell">
    <aside class="sidebar" id="sidebarNav" aria-label="全书章节导航">${buildSidebar(ch.slug, editionPrefix)}</aside>
    <main class="article-wrap">
      <header class="chapter-header">
        <div class="chapter-kicker">${ch.part} · ${isGuide ? '交互精学版' : '完整讲义版'}</div>
        <h1 class="chapter-title">${escapeHtml(ch.title)}</h1>
        <p class="chapter-subtitle">${escapeHtml(ch.subtitle)}</p>
        <div class="chapter-meta">
          <span>原资料：<a href="${upstreamLink}" target="_blank" rel="noopener">${upstreamLabel} ↗</a></span>
          <span>·</span>
          <a href="${isGuide ? fullHref : guideHref}">${isGuide ? '切换至完整讲义版 →' : '切换至交互精学版 →'}</a>
        </div>
      </header>
      <article class="prose">${rendered.html}</article>
      ${footnotesHtml}
      <nav class="chapter-pager" aria-label="章节导航">
        ${prev ? `<a class="pager-card prev" href="${prevHref}"><span class="pager-dir">← 上一讲 (${prev.part})</span><span class="pager-title">${prev.short}</span></a>` : '<div></div>'}
        ${next ? `<a class="pager-card next" href="${nextHref}"><span class="pager-dir">下一讲 (${next.part}) →</span><span class="pager-title">${next.short}</span></a>` : '<div></div>'}
      </nav>
    </main>
    ${tocHtml}
  </div>
  <div class="lightbox" id="imgLightbox" hidden><img id="lightboxImg" src="" alt="" /></div>
  <script src="${assetPrefix}assets/app.js"></script>
  <script src="${assetPrefix}assets/widgets.js"></script>
</body>
</html>`;
}

function pruneStaleDirs(dir, validSlugs, preserve = new Set()) {
  if (!fs.existsSync(dir)) return;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    if (!entry.isDirectory()) continue;
    if (preserve.has(entry.name) || validSlugs.has(entry.name)) continue;
    fs.rmSync(path.join(dir, entry.name), { recursive: true, force: true });
  }
}

function buildEdition(edition, srcDir, outRoot, mdEngine) {
  let built = 0;
  for (let i = 0; i < CHAPTERS.length; i++) {
    const ch = CHAPTERS[i];
    const srcPath = path.join(srcDir, ch.file);
    if (!fs.existsSync(srcPath)) continue;
    const body = stripFrontmatter(fs.readFileSync(srcPath, 'utf8'));
    const isRoot = ch.slug === '';
    const assetPrefix = edition === 'guide' ? (isRoot ? '../' : '../../') : (isRoot ? './' : '../');
    const rendered = processChapterContent(body, assetPrefix, mdEngine);
    const outDir = isRoot ? outRoot : path.join(outRoot, ch.slug);
    fs.mkdirSync(outDir, { recursive: true });
    fs.writeFileSync(path.join(outDir, 'index.html'), buildPageHtml(ch, i, rendered, edition));
    built++;
    console.log(`[${edition.toUpperCase().padEnd(5)}] ${ch.part.padEnd(7)} -> ${path.relative(ROOT, path.join(outDir, 'index.html'))}`);
  }
  return built;
}

function main() {
  const mdEngine = makeMd();
  const validSlugs = new Set(CHAPTERS.map(c => c.slug).filter(Boolean));
  pruneStaleDirs(OUT_DIR, validSlugs, new Set(['assets', 'guide']));
  pruneStaleDirs(path.join(OUT_DIR, 'guide'), validSlugs);
  fs.mkdirSync(path.join(OUT_DIR, 'assets'), { recursive: true });
  for (const f of ['styles.css', 'app.js', 'widgets.js']) {
    if (fs.existsSync(path.join(SRC_DIR, f))) fs.copyFileSync(path.join(SRC_DIR, f), path.join(OUT_DIR, 'assets', f));
  }
  fs.writeFileSync(path.join(OUT_DIR, '.nojekyll'), '');
  const nFull = buildEdition('full', CONTENT_DIR, OUT_DIR, mdEngine);
  const nGuide = fs.existsSync(GUIDE_DIR) ? buildEdition('guide', GUIDE_DIR, path.join(OUT_DIR, 'guide'), mdEngine) : 0;
  console.log(`\nBuilt Full: ${nFull}/${CHAPTERS.length} | Guide: ${nGuide}/${CHAPTERS.length}`);
}

main();
