// ============================================================================
// dd_ref_dump.js —— 用 digit-diffusion 自带的 JS 引擎跑一遍 DDIM 采样，把整条
// 轨迹（初始噪声 / 每步的 ε̂、x̂₀、更新后的 x_t）dump 成文本，供
// infer/tools/dd_check.c 逐值比对（验证 C 内核 diffusion.c 的移植正确性）。
//
// 用法：
//   node infer/tools/dd_ref_dump.js \
//        /home/bd4sur/pi_ctx/202612X1/digit-diffusion /tmp/dd_ref.txt [class] [seed] [steps] [q8]
//   第 6 参数给 "q8" 时先把权重量化成**与 app/lib/dd/weights.txt 完全相同的逐通道
//   int8**（ndim>=2 才量化、scale = max|w[c,:]|/127），再跑采样——这样"参考轨迹"
//   与 Scheme 内核的差异只剩浮点累加顺序，才适合做逐值比对（否则差值全是量化误差）。
// ============================================================================
'use strict';
const fs = require('fs');
const path = require('path');

const dir = process.argv[2] || '/home/bd4sur/pi_ctx/202612X1/digit-diffusion';
const out = process.argv[3] || '/tmp/dd_ref.txt';
const cls = Number(process.argv[4] || 3);
const seed = Number(process.argv[5] || 12345);
const steps = Number(process.argv[6] || 16);
const Q8 = (process.argv[7] || '') === 'q8';

const D = require(path.join(dir, 'web', 'engine.js'));
const manifest = JSON.parse(fs.readFileSync(path.join(dir, 'build', 'manifest_v1.json'), 'utf8'));

const eng = new D.Engine(manifest);

// 逐通道 int8 量化（与 tools/export_dd_weights.py 的口径逐条一致）
if (Q8) {
  const Q = 127;
  for (const e of manifest.entries) {
    if (e.shape.length < 2) continue;            // bias / GroupNorm 的 γ,β 不量化
    const t = eng.W.get(e.name);
    const d = t.data;
    const c0 = e.shape[0], inner = d.length / c0;
    for (let c = 0; c < c0; c++) {
      let m = 0;
      for (let i = 0; i < inner; i++) m = Math.max(m, Math.abs(d[c * inner + i]));
      const s = m > 0 ? m / Q : 0;
      for (let i = 0; i < inner; i++) {
        const j = c * inner + i;
        const q = s > 0 ? Math.round(d[j] / s) : 0;
        d[j] = Math.max(-127, Math.min(127, q)) * s;
      }
    }
  }
}
const HW = manifest.arch.H * manifest.arch.W;   // 16×16 版是 256
const rnd = D.gaussianRng(seed >>> 0);
const noise = new Float32Array(HW);
for (let i = 0; i < HW; i++) noise[i] = rnd();

const res = eng.sample({ steps, eta: 0, y: cls, seed, spacing: 'snr', noise });
const frames = res.frames;

const fmt = (a) => Array.prototype.join.call(a, ' ');
const lines = [];
lines.push('DDREF 1');
lines.push(`nsteps ${frames.length}`);
lines.push(`cls ${cls}`);
lines.push(`seed ${seed}`);
lines.push(`wh ${manifest.arch.W} ${manifest.arch.H}`);
lines.push(`noise ${HW} ${fmt(noise)}`);
lines.push(`q8 ${Q8 ? 1 : 0}`);
// 每步更新后的 x_t：JS 引擎不把它暴露在 frame 里（末步的 frame.xt 被换成了 x̂₀），
// 这里按 DDIM（η=0）的公式自行重算一遍——与 engine.js 的更新循环逐行一致。
// 于是「第 i 步的输入 x_t」= 第 i-1 步的 xta（第 0 步 = 初始噪声），与 C 内核的
// 快照语义完全相同，不依赖 frame.xt 的展示性改写。
const AB = eng.alphaBar;
const tsList = frames.map(f => f.t);
const xtas = frames.map((f, i) => {
  const xta = new Float32Array(HW);
  if (i + 1 < frames.length) {
    const aN = AB[tsList[i + 1]], sA = Math.sqrt(aN), cE = Math.sqrt(Math.max(0, 1 - aN));
    for (let k = 0; k < HW; k++) xta[k] = sA * f.x0[k] + cE * f.eps[k];
  } else {
    xta.set(f.x0);
  }
  return xta;
});
for (let i = 0; i < frames.length; i++) {
  const f = frames[i];
  const xtIn = (i === 0) ? noise : xtas[i - 1];
  lines.push(`s ${i + 1} ${f.t} ${f.alphaBar}`);
  lines.push(`xt ${HW} ${fmt(xtIn)}`);
  lines.push(`eps ${HW} ${fmt(f.eps)}`);
  lines.push(`x0 ${HW} ${fmt(f.x0)}`);
  lines.push(`xta ${HW} ${fmt(xtas[i])}`);
}
fs.writeFileSync(out, lines.join('\n') + '\n');
console.log(`ref: ${out}  steps=${frames.length} cls=${cls} seed=${seed} ts=${frames.map(f => f.t).join(',')}`);
