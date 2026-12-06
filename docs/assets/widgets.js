// Interactive GPU Kernel & Microarchitecture Labs for GPU MODE Lectures (CN)
(function () {
  const REGISTRY = {
    'gm-lecture-index'(el) {
      const TRACKS = [
        { k: 'all', t: '全部 36 讲' },
        { k: 'cuda', t: 'CUDA 与性能' },
        { k: 'attn', t: '注意力与长序列' },
        { k: 'dsl', t: 'Triton 与现代 DSL' },
        { k: 'quant', t: '稀疏量化数值学' },
        { k: 'uarch', t: 'SASS / CuTe / 形式化' },
        { k: 'dist', t: '分布式与跨平台' }
      ];
      const MODS = [
        { tr: 'cuda', u: 'lecture-001/', n: 'L01 Profiling & PyTorch CUDA', d: 'load_inline、PyTorch Profiler、ncu/nsys、Triton/Numba 与 PTX' },
        { tr: 'cuda', u: 'lecture-002/', n: 'L02 PMPP Ch.1–3 精讲', d: '异构计算、网格线程映射、灰度图与均值滤波内核' },
        { tr: 'cuda', u: 'lecture-003/', n: 'L03 Getting Started With CUDA', d: 'Python 到 CUDA/Numba 渐进式矩阵乘与图像处理实战' },
        { tr: 'cuda', u: 'lecture-004/', n: 'L04 计算与内存架构导论', d: 'PMPP Ch.4–5、SM 调度、Global/Shared Memory 与 Roofline' },
        { tr: 'cuda', u: 'lecture-005/', n: 'L05 CUDA Matmul 进阶', d: 'Shared Memory 分块矩阵乘、Bank 冲突与调优演进' },
        { tr: 'cuda', u: 'lecture-008/', n: 'L08 CUDA 性能优化清单', d: 'Coalescing、Tiling、Coarsening、Occupancy、Divergence、Privatization' },
        { tr: 'cuda', u: 'lecture-009/', n: 'L09 Reductions 归约算子', d: '树形归约、分支消除、分段/多流归约与浮点非确定性' },
        { tr: 'attn', u: 'lecture-012/', n: 'L12 FlashAttention 手写实现', d: 'Online Softmax 分块推导、完整 CUDA 源码与寄存器溢出剖析' },
        { tr: 'attn', u: 'lecture-013/', n: 'L13 Ring Attention', d: '环形 KV 通信隐藏、稳定 LogSumExp 合并与超长序列缩放' },
        { tr: 'attn', u: 'lecture-036/', n: 'L36 CUTLASS & FlashAttention-3', d: 'Hopper TMA、WGMMA、Warp Specialization、Ping-Pong 与 FP8' },
        { tr: 'attn', u: 'lecture-072/', n: 'L72 StreamingLLM 长上下文', d: 'Attention Sink 机制、滚动 KV Cache 与无限流式推理' },
        { tr: 'attn', u: 'lecture-074/', n: 'L74 位置编码与 PaTH Attention', d: 'RoPE 局限、Householder 状态转移与 PaTH 块并行算法' },
        { tr: 'dsl', u: 'lecture-014/', n: 'L14 Triton 实战指南', d: 'CUDA vs Triton、2D Offset、L2 Cache Swizzling 与调试' },
        { tr: 'dsl', u: 'lecture-018/', n: 'L18 Fused Kernels 融合算子', d: 'DLRM Index Hash、LoRA on MLP 融合与 torch.compile 剖析' },
        { tr: 'dsl', u: 'lecture-029/', n: 'L29 Triton 编译器内部原理', d: 'Python AST → TTIR → TTGIR → LLVM IR → PTX 编译管线' },
        { tr: 'dsl', u: 'lecture-075/', n: 'L75 GPU 基础与 ThunderKittens', d: '现代 GPU 瓶颈与 Tile-based CUDA C++ DSL（TK）设计' },
        { tr: 'dsl', u: 'lecture-079/', n: 'L79 Mirage (MPK) 超大核', d: '整张 LLM 编译为持久化 Mega Kernel 与多级代数超优化' },
        { tr: 'dsl', u: 'lecture-104/', n: 'L104 Gluon 底层方言', d: '显式布局、TMA、WGMMA/tcgen05、TMEM 与 Warp Specialization' },
        { tr: 'quant', u: 'lecture-011/', n: 'L11 Sparsity 2:4 稀疏加速', d: '2:4 半结构化稀疏 Tensor Core 编码与 PyTorch 加速实战' },
        { tr: 'quant', u: 'lecture-030/', n: 'L30 Quantized Training 量化训练', d: 'INT8/FP8 前反向量化矩阵乘、动态缩放与梯度数值稳定性' },
        { tr: 'quant', u: 'lecture-033/', n: 'L33 BitBLAS 混合精度计算', d: '异构位宽 GEMM、LOP3 快速反量化与跨平台代码生成' },
        { tr: 'quant', u: 'lecture-038/', n: 'L38 ARM CPU 低比特内核', d: 'ARM NEON/SDOT/I8MM 指令集、4-bit 打包与缓存分块' },
        { tr: 'quant', u: 'lecture-042/', n: 'L42 Turing INT8 矩阵乘', d: '无内联汇编驱动 Turing Tensor Core（WMMA vs dp4a）' },
        { tr: 'quant', u: 'lecture-084/', n: 'L84 Numerics and AI 数值学', d: 'TF32/BF16/FP16/FP8/MXFP4 表示、舍入误差与累加精度' },
        { tr: 'uarch', u: 'lecture-037/', n: 'L37 SASS 与 GPU 微架构', d: 'SASS 控制码（Stall/Yield/Barrier）、寄存器 Bank 冲突与双发射' },
        { tr: 'uarch', u: 'lecture-057/', n: 'L57 CuTe 核心概念与张量抽象', d: 'Layout/Tensor、local_tile/partition 与 TiledCopy/TiledMMA' },
        { tr: 'uarch', u: 'lecture-086/', n: 'L86 CuTeDSL 入门实战', d: 'Python 编写高性能 CUTLASS/CuTe 内核与 Blackwell 调优' },
        { tr: 'uarch', u: 'lecture-103/', n: 'L103 CuTe 布局代数与范畴论', d: 'Coalesce、Complement、Composition 与 Logical Product 证明' },
        { tr: 'uarch', u: 'lecture-114/', n: 'L114 PyCuTe 深度解析', d: 'PyCuTe 语义模型、布局推导可视化与静态/动态混合元编程' },
        { tr: 'uarch', u: 'lecture-125/', n: 'L125 Lean 形式化验证 PTX', d: '在 Lean 4 中形式化建模 PTX 语义与证明 GPU 内核等价性' },
        { tr: 'dist', u: 'lecture-017/', n: 'L17 GPU 集合通信 (NCCL)', d: 'Ring/Tree AllReduce 带宽延迟模型、NVLink 与 PyTorch DDP' },
        { tr: 'dist', u: 'lecture-025/', n: 'L25 AMD ROCm Composable Kernel', d: 'CDNA/MI300 MFMA、CK 张量坐标变换与融合算子设计' },
        { tr: 'dist', u: 'lecture-031/', n: 'L31 Apple Metal 内核编程', d: 'Apple Silicon 统一内存、Simdgroup 矩阵原语与 Metal GEMM' },
        { tr: 'dist', u: 'lecture-035/', n: 'L35 SGLang 性能优化', d: 'RadixAttention、零开销 CPU 调度器、CUDA Graphs 与 FSM' },
        { tr: 'dist', u: 'lecture-071/', n: 'L71 FlexOlmo 灵活数据 MoE', d: '独立专家训练、免重训专家拼装与数据授权隔离' },
        { tr: 'dist', u: 'lecture-078/', n: 'L78 Iris 多卡 Triton 编程', d: '对称内存堆、单核计算通信融合与多卡 GEMM+AllReduce' }
      ];
      let cur = 'all';
      function render() {
        const list = cur === 'all' ? MODS : MODS.filter(m => m.tr === cur);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互索引 · 按专题筛选全部 36 讲独立双版本页面</div>
            <div class="w-btn-group">${TRACKS.map(t => `<button type="button" class="w-btn ${t.k === cur ? 'active' : ''}" data-k="${t.k}">${t.t}</button>`).join('')}</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:0.6rem;">
            ${list.map(m => `<a href="${m.u}" style="display:block;padding:0.72rem 0.85rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);text-decoration:none;color:var(--text);"><div style="font-weight:700;font-size:0.84rem;color:var(--primary);margin-bottom:0.2rem;">${m.n} →</div><div style="font-size:0.77rem;color:var(--text-muted);line-height:1.5;">${m.d}</div></a>`).join('')}
          </div>
        `;
        el.querySelectorAll('[data-k]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.k; render(); }));
      }
      render();
    },

    'gm-occupancy'(el) {
      el.innerHTML = `
        <div class="w-header">
          <div class="w-title">交互计算器 · H100 SM 占用率（Occupancy）与资源瓶颈诊断</div>
          <span class="w-badge" data-badge></span>
        </div>
        <div class="w-controls">
          <label class="w-field"><span class="w-field-row"><span>每 Block 线程数</span><span class="w-val" data-vt>256</span></span><input type="range" min="32" max="1024" step="32" value="256" data-t /></label>
          <label class="w-field"><span class="w-field-row"><span>每线程寄存器数 (Regs/Thread)</span><span class="w-val" data-vr>64</span></span><input type="range" min="16" max="255" step="8" value="64" data-r /></label>
          <label class="w-field"><span class="w-field-row"><span>每 Block 共享内存 (KiB)</span><span class="w-val" data-vs>48 KiB</span></span><input type="range" min="0" max="228" step="8" value="48" data-s /></label>
        </div>
        <div class="w-kpis" data-kpis></div>
      `;
      const tEl = el.querySelector('[data-t]'), rEl = el.querySelector('[data-r]'), sEl = el.querySelector('[data-s]');
      const vt = el.querySelector('[data-vt]'), vr = el.querySelector('[data-vr]'), vs = el.querySelector('[data-vs]');
      const badge = el.querySelector('[data-badge]'), kpis = el.querySelector('[data-kpis]');
      function draw() {
        const tpb = +tEl.value, regs = +rEl.value, smem = +sEl.value;
        vt.textContent = tpb; vr.textContent = regs; vs.textContent = `${smem} KiB`;
        // H100 SM limits: 64 warps (2048 threads), 32 blocks, 65536 32-bit regs, 228 KiB SMEM
        const warpsPerBlock = Math.ceil(tpb / 32);
        const byThreads = Math.floor(2048 / tpb);
        const byBlocks = 32;
        const byRegs = Math.floor(65536 / (warpsPerBlock * 32 * regs));
        const bySmem = smem === 0 ? 32 : Math.floor(228 / smem);
        const activeBlocks = Math.max(0, Math.min(byThreads, byBlocks, byRegs, bySmem));
        const activeWarps = activeBlocks * warpsPerBlock;
        const occ = (activeWarps / 64) * 100;
        let limiter = '线程上限';
        if (activeBlocks === byRegs && byRegs < byThreads) limiter = '寄存器文件（Register File）';
        else if (activeBlocks === bySmem && bySmem < byThreads) limiter = '共享内存（Shared Memory）';
        badge.style.color = occ >= 50 ? 'var(--success)' : 'var(--warning)';
        badge.style.background = occ >= 50 ? 'var(--success-soft)' : 'var(--warning-soft)';
        badge.textContent = `占用率 ${occ.toFixed(1)}% · 限制因素：${limiter}`;
        kpis.innerHTML = [
          { t: 'SM 活跃 Block 数', v: `${activeBlocks} blocks` },
          { t: 'SM 活跃 Warp 数 / 64', v: `${activeWarps} / 64` },
          { t: '寄存器上限允许 Block', v: `${byRegs}` },
          { t: 'SMEM 上限允许 Block', v: `${bySmem}` }
        ].map(x => `<div class="w-kpi"><div class="w-kpi-label">${x.t}</div><div class="w-kpi-val">${x.v}</div></div>`).join('');
      }
      [tEl, rEl, sEl].forEach(x => x.addEventListener('input', draw)); draw();
    },

    'gm-triton-swizzle'(el) {
      let grp = 4;
      const M = 4, N = 4;
      function render() {
        const order = [];
        for (let pid = 0; pid < M * N; pid++) {
          const numInGroup = grp * N;
          const groupId = Math.floor(pid / numInGroup);
          const firstM = groupId * grp;
          const groupSizeM = Math.min(M - firstM, grp);
          const pidM = firstM + ((pid % numInGroup) % groupSizeM);
          const pidN = Math.floor((pid % numInGroup) / groupSizeM);
          order[pidM * N + pidN] = pid;
        }
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互可视化 · Triton GEMM L2 Cache Swizzling 执行序号（4×4 Output Tiles）</div>
            <div class="w-btn-group">
              <button type="button" class="w-btn ${grp === 1 ? 'active' : ''}" data-g="1">GROUP_SIZE_M = 1 (无 Swizzle)</button>
              <button type="button" class="w-btn ${grp === 2 ? 'active' : ''}" data-g="2">GROUP_SIZE_M = 2</button>
              <button type="button" class="w-btn ${grp === 4 ? 'active' : ''}" data-g="4">GROUP_SIZE_M = 4 (高 L2 复用)</button>
            </div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;margin-bottom:0.65rem;">
            ${order.map((pid, idx) => {
              const r = Math.floor(idx / N), c = idx % N;
              const hi = pid < 4;
              return `<div style="padding:0.55rem;border-radius:7px;text-align:center;font-family:monospace;border:2px solid ${hi ? 'var(--primary)' : 'var(--border)'};background:${hi ? 'var(--primary-soft)' : 'var(--bg)'};"><div style="font-size:0.72rem;color:var(--text-muted);">C[${r},${c}]</div><div style="font-weight:700;color:${hi ? 'var(--primary)' : 'var(--text)'};">pid=${pid}</div></div>`;
            }).join('')}
          </div>
          <div class="w-note">高亮框为前 4 个并发启动的 Program（<code>pid=0..3</code>）：${grp === 1 ? '全在第一行，需从 HBM 读 1 块 A + 4 块 B（共 5 块），L2 复用低！' : `呈紧凑块状排布，仅需读 ${grp} 块 A + ${Math.ceil(4 / grp)} 块 B（共 ${grp + Math.ceil(4 / grp)} 块），显著提升 L2 Cache 命中率！`}</div>
        `;
        el.querySelectorAll('[data-g]').forEach(b => b.addEventListener('click', () => { grp = +b.dataset.g; render(); }));
      }
      render();
    },

    'gm-cute-layout'(el) {
      const LAYOUTS = [
        { id: 'rm', label: '行主序 (4,4):(4,1)', fn: (r, c) => r * 4 + c, desc: '标准 C/PyTorch 行主序：相邻列元素地址步长为 1（Warp 沿列访问完美合并）。' },
        { id: 'cm', label: '列主序 (4,4):(1,4)', fn: (r, c) => r + c * 4, desc: 'Fortran/cuBLAS 列主序：相邻行元素地址步长为 1。' },
        { id: 'sw', label: 'XOR Swizzle (无 Bank 冲突)', fn: (r, c) => r * 4 + (c ^ r), desc: '共享内存 XOR Swizzling：同一列元素映射到不同 Bank，消除转置/WGMMA Bank Conflict！' }
      ];
      let cur = 'rm';
      function render() {
        const L = LAYOUTS.find(x => x.id === cur);
        let cells = '';
        for (let r = 0; r < 4; r++) {
          for (let c = 0; c < 4; c++) {
            const off = L.fn(r, c);
            cells += `<div style="padding:0.5rem;border-radius:7px;border:1px solid var(--border);background:var(--bg);text-align:center;font-family:monospace;"><div style="font-size:0.7rem;color:var(--text-muted);">(${r},${c})</div><div style="font-weight:700;color:var(--primary);">offset ${off}</div></div>`;
          }
        }
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互演示 · CuTe Layout Algebra 逻辑坐标 → 物理地址映射</div>
            <div class="w-btn-group">${LAYOUTS.map(x => `<button type="button" class="w-btn ${x.id === cur ? 'active' : ''}" data-l="${x.id}">${x.label}</button>`).join('')}</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;margin-bottom:0.65rem;">${cells}</div>
          <div class="w-note">${L.desc}</div>
        `;
        el.querySelectorAll('[data-l]').forEach(b => b.addEventListener('click', () => { cur = b.dataset.l; render(); }));
      }
      render();
    },

    'gm-quant-bits'(el) {
      const FMTS = [
        { name: 'FP32', sign: 1, exp: 8, man: 23, max: '3.4×10³⁸', eps: '1.19×10⁻⁷', use: '主权重、梯度累加、Softmax' },
        { name: 'BF16', sign: 1, exp: 8, man: 7,  max: '3.4×10³⁸', eps: '7.81×10⁻³', use: '主流大模型训练（与 FP32 同动态范围）' },
        { name: 'FP16', sign: 1, exp: 5, man: 10, max: '6.55×10⁴', eps: '9.77×10⁻⁴', use: '推理与需 Loss Scaling 的训练' },
        { name: 'FP8 E4M3', sign: 1, exp: 4, man: 3, max: '448', eps: '0.125', use: 'FP8 前向权重与激活（高精度）' },
        { name: 'FP8 E5M2', sign: 1, exp: 5, man: 2, max: '57,344', eps: '0.25', use: 'FP8 反向梯度（大动态范围）' },
        { name: 'FP4 E2M1', sign: 1, exp: 2, man: 1, max: '6.0', eps: '0.5', use: 'Blackwell NVFP4 / MXFP4 极致压缩' }
      ];
      let cur = 3;
      function render() {
        const f = FMTS[cur], tot = f.sign + f.exp + f.man;
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互解剖 · AI 浮点精度格式比特分配与动态范围</div>
            <div class="w-btn-group">${FMTS.map((x, i) => `<button type="button" class="w-btn ${i === cur ? 'active' : ''}" data-i="${i}">${x.name}</button>`).join('')}</div>
          </div>
          <div style="height:26px;border-radius:6px;overflow:hidden;display:flex;border:1px solid var(--border);margin-bottom:0.75rem;font-size:11px;color:#fff;font-weight:700;">
            <div style="width:${(f.sign / tot) * 100}%;background:#dc2626;display:flex;align-items:center;justify-content:center;">S(${f.sign})</div>
            <div style="width:${(f.exp / tot) * 100}%;background:#2563eb;display:flex;align-items:center;justify-content:center;">Exp(${f.exp})</div>
            <div style="width:${(f.man / tot) * 100}%;background:#16a34a;display:flex;align-items:center;justify-content:center;">Man(${f.man})</div>
          </div>
          <div class="w-kpis">
            <div class="w-kpi"><div class="w-kpi-label">总位宽</div><div class="w-kpi-val">${tot} bits (${tot / 8} B)</div></div>
            <div class="w-kpi"><div class="w-kpi-label">最大正规数</div><div class="w-kpi-val">${f.max}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">机器精度 ε</div><div class="w-kpi-val">${f.eps}</div></div>
            <div class="w-kpi"><div class="w-kpi-label">典型场景</div><div class="w-kpi-val" style="font-size:0.8rem;">${f.use}</div></div>
          </div>
        `;
        el.querySelectorAll('[data-i]').forEach(b => b.addEventListener('click', () => { cur = +b.dataset.i; render(); }));
      }
      render();
    }
  };

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-widget]').forEach(el => {
      el.classList.add('interactive-widget');
      const fn = REGISTRY[el.dataset.widget];
      if (fn) try { fn(el); } catch (e) { console.error(e); }
    });
  });
})();
