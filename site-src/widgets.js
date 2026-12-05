// Interactive GPU Kernel & Microarchitecture Labs for GPU MODE Lectures (CN)
(function () {
  const REGISTRY = {
    'gm-lecture-index'(el) {
      const TRACKS = [
        { k: 'all', t: '全部模块' },
        { k: 'cuda', t: 'CUDA & 性能' },
        { k: 'attn', t: 'Attention & Triton' },
        { k: 'quant', t: '量化 & SASS & CuTe' },
        { k: 'dist', t: '分布式 & 前沿 DSL' }
      ];
      const MODS = [
        { tr: 'cuda', u: 'cuda-basics-profiling/', n: 'Part 1 · L1–L5 CUDA 入门与 Profiling', d: 'PyTorch load_inline、PTX、PMPP 内存模型与矩阵乘' },
        { tr: 'cuda', u: 'cuda-perf-reductions/', n: 'Part 2 · L8–L9 性能优化清单与归约', d: 'Coalescing、Tiling、Coarsening、Occupancy、Warp Reduction' },
        { tr: 'attn', u: 'attention-kernels/', n: 'Part 3 · L12/13/36/72 注意力极限优化', d: '手写 FlashAttention、寄存器溢出、FA3 Hopper 与 Ring Attention' },
        { tr: 'attn', u: 'triton-compiler-fused/', n: 'Part 4 · L14/18/29/104 Triton 与编译器', d: 'Triton L2 Swizzling、MLIR 流水线、torch.compile 融合与 Gluon' },
        { tr: 'quant', u: 'quantization-numerics/', n: 'Part 5 · L11/30/38/42/84 量化与数值学', d: '2:4 稀疏、FP8/INT8 量化训练、低比特核函数与数值稳定性' },
        { tr: 'quant', u: 'uarch-cute-dsl/', n: 'Part 6 · L37/57/86/103/114/125 SASS 与 CuTe', d: 'SASS 指令微架构、CuTe 布局代数、PyCuTe 与 Lean 形式化 PTX' },
        { tr: 'dist', u: 'distributed-serving/', n: 'Part 7 · L17/35/71/78 NCCL 与推理优化', d: 'NCCL 集合通信、SGLang 调优、FlexOlmo 与 Iris 多卡编程' },
        { tr: 'dist', u: 'nextgen-dsl-backends/', n: 'Part 8 · L25/31/33/74/75/79 前沿 DSL 与后端', d: 'ThunderKittens、Mirage 超优化器、ROCm CK 与 Apple Metal' }
      ];
      let cur = 'all';
      function render() {
        const list = cur === 'all' ? MODS : MODS.filter(m => m.tr === cur);
        el.innerHTML = `
          <div class="w-header">
            <div class="w-title">交互路线图 · 按技术专题筛选 GPU MODE 核心模块</div>
            <div class="w-btn-group">${TRACKS.map(t => `<button type="button" class="w-btn ${t.k === cur ? 'active' : ''}" data-k="${t.k}">${t.t}</button>`).join('')}</div>
          </div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:0.6rem;">
            ${list.map(m => `<a href="${m.u}" style="display:block;padding:0.75rem 0.85rem;border-radius:8px;border:1px solid var(--border);background:var(--bg);text-decoration:none;color:var(--text);"><div style="font-weight:700;font-size:0.86rem;color:var(--primary);margin-bottom:0.2rem;">${m.n} →</div><div style="font-size:0.78rem;color:var(--text-muted);line-height:1.5;">${m.d}</div></a>`).join('')}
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
