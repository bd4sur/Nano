// dd_quant_test.js —— 量化方案的质量对照（用 digit-diffusion 的 JS 引擎跑同一轨迹）
// 用法： node dd_quant_test.js <demo_dir> <outdir> [bits] [per]
//   bits: 8 | 16 | 0(不量化)      per: chan | tensor
'use strict';
const fs = require('fs');
const path = require('path');
const zlib = require('zlib');
const dir = process.argv[2];
const outdir = process.argv[3] || '/tmp/ddq';
const BITS = Number(process.argv[4] || 8);
const PER = process.argv[5] || 'chan';
const D = require(path.join(dir, 'web', 'engine.js'));
const man = JSON.parse(fs.readFileSync(path.join(dir, 'build', 'manifest_v1.json'), 'utf8'));
const arch = man.arch;
const PH = arch.H, PW = arch.W, HW = PH * PW;

const eng0 = new D.Engine(man);
const q = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function quantize(eng, bits, per) {
  if (!bits) return eng;
  const Q = (1 << (bits - 1)) - 1;
  for (const e of man.entries) {
    const t = eng.W.get(e.name);
    const d = t.data;
    const chan = e.shape.length >= 2 ? e.shape[0] : 1;
    const inner = d.length / chan;
    if (per === 'tensor') {
      let m = 0;
      for (let i = 0; i < d.length; i++) m = Math.max(m, Math.abs(d[i]));
      const s = m / Q;
      for (let i = 0; i < d.length; i++) d[i] = q(Math.round(d[i] / s), -Q - 1, Q) * s;
    } else {
      for (let c = 0; c < chan; c++) {
        let m = 0;
        for (let i = 0; i < inner; i++) m = Math.max(m, Math.abs(d[c * inner + i]));
        if (m === 0) continue;
        const s = m / Q;
        for (let i = 0; i < inner; i++) {
          const j = c * inner + i;
          d[j] = q(Math.round(d[j] / s), -Q - 1, Q) * s;
        }
      }
    }
  }
  return eng;
}

function writePGM(file, x) {
  const b = Buffer.alloc(HW);
  for (let i = 0; i < HW; i++) b[i] = Math.max(0, Math.min(255, Math.round((x[i] * 0.5 + 0.5) * 255)));
  fs.writeFileSync(file, Buffer.concat([Buffer.from(`P5\n${PW} ${PH}\n255\n`), b]));
}
function pngSheet(files, out, S = 4) {
  const hdr = `P5\n${PW} ${PH}\n255\n`.length;
  const tiles = files.map(f => fs.readFileSync(f).slice(hdr));
  const W = PW * S, cols = Math.min(4, files.length), rows = Math.ceil(files.length / cols);
  const rowsData = [];
  for (let ty = 0; ty < rows; ty++) for (let y = 0; y < PH * S; y++) {
    const row = Buffer.alloc(W * cols * 3);
    for (let tx = 0; tx < cols; tx++) {
      const t = tiles[ty * cols + tx];
      if (!t) continue;
      const sy = Math.floor(y / S);
      for (let x = 0; x < PW * S; x++) {
        const v = t[sy * PW + Math.floor(x / S)];
        const o = (tx * W + x) * 3;
        row[o] = v; row[o + 1] = v; row[o + 2] = v;
      }
    }
    rowsData.push(Buffer.concat([Buffer.from([0]), row]));
  }
  const raw = Buffer.concat(rowsData);
  const chunk = (type, data) => {
    const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
    const td = Buffer.concat([Buffer.from(type), data]);
    const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td) >>> 0);
    return Buffer.concat([len, td, crc]);
  };
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(W * cols, 0); ihdr.writeUInt32BE(PH * S * rows, 4);
  ihdr[8] = 8; ihdr[9] = 2;
  fs.writeFileSync(out, Buffer.concat([Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
    chunk('IHDR', ihdr), chunk('IDAT', zlib.deflateSync(raw)), chunk('IEND', Buffer.alloc(0))]));
}
function crc32(buf) {
  let c, crc = 0xffffffff;
  for (let n = 0; n < buf.length; n++) {
    c = (crc ^ buf[n]) & 0xff;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    crc = (crc >>> 8) ^ c;
  }
  return crc ^ 0xffffffff;
}

const engQ = quantize(eng0, BITS, PER);
fs.mkdirSync(outdir, { recursive: true });
const digits = [0, 3, 5, 7, 9];
digits.forEach((cls, idx) => {
  const seed = 1000 + idx;
  const rnd = D.gaussianRng(seed);
  const noise = new Float32Array(HW);
  for (let i = 0; i < HW; i++) noise[i] = rnd();
  const r = engQ.sample({ steps: 16, eta: 0, y: cls, seed, spacing: 'snr', noise });
  const last = r.frames[r.frames.length - 1];
  writePGM(path.join(outdir, `q_${cls}.pgm`), last.x0);
});
pngSheet(digits.map(d => path.join(outdir, `q_${d}.pgm`)), path.join(outdir, `sheet_${BITS}_${PER}.png`));
console.log('wrote', path.join(outdir, `sheet_${BITS}_${PER}.png`));
