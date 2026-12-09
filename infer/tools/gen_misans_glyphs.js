// gen_misans_glyphs.js - MiSans 字模批量生成器（12/16/20/24/28/32/36/48px）
//
// 严格复用 tools/glyph.html 的提取逻辑（墨盒紧凑裁剪 + 每字符 xOffset/yOffset、
// Canvas 黑底白字取 R 通道作为 Alpha、4bpp 量化、RLE 编码、13 字节稀疏索引），
// 只是把浏览器里的手工操作改为自动化：在 headless Chromium 中注入 MiSans 字体，
// 逐字号生成自包含的 C 头文件。字符集默认直接取自 infer/glyph_16.h 的索引表，
// 因此与项目现有字模库完全一致（7540 个码点）。
//
// 用法：
//   # 1) 起一个静态服务，把字体目录暴露给浏览器（字体跨域加载需要同源）
//   cd infer/tools/fonts && python3 -m http.server 8765 --bind 127.0.0.1 &
//   # 2) 生成（输出到 infer/glyph_misans_<size>.h）
//   npm i puppeteer-core        # 仅首次
//   node gen_misans_glyphs.js ../ 12,16,20,24,28,32,36,48
//
// 依赖：node + puppeteer-core + 本机 Chromium（可用 CHROME 环境变量指定路径）。
const puppeteer = require('puppeteer-core');
const fs = require('fs');
const path = require('path');

const CHROME = process.env.CHROME || (process.env.HOME + '/.cache/ms-playwright/chromium-1248/chrome-linux64/chrome');
const FONT_URL = process.env.FONT_URL || 'http://127.0.0.1:8765/MiSans-Regular.ttf';
const OUT_DIR = path.resolve(process.argv[2] || path.join(__dirname, '..'));
const SIZES = (process.argv[3] || '12,16,20,24,28,32,36,48').split(',').map(Number);

// 字符集来源：默认从 infer/glyph_16.h 的 mcu_font_index 索引表提取（码点升序、已去重）
function charsetFromHeader(h) {
  const i = h.indexOf('mcu_font_index[] = {');
  const j = h.indexOf('};', i);
  const bytes = [...h.slice(i, j).matchAll(/0x([0-9a-fA-F]{2})/g)].map(m => parseInt(m[1], 16));
  let out = '';
  for (let k = 0; k + 13 <= bytes.length; k += 13) {
    out += String.fromCodePoint(bytes[k] | (bytes[k + 1] << 8) | (bytes[k + 2] << 16));
  }
  return out;
}

const charsetFile = process.argv[4];
const charset = charsetFile
  ? Array.from(fs.readFileSync(charsetFile, 'utf-8'))
  : Array.from(charsetFromHeader(fs.readFileSync(path.join(__dirname, '..', 'glyph_16.h'), 'utf-8')));
const OUT_PREFIX = process.env.OUT_PREFIX || 'glyph_misans_';
fs.mkdirSync(OUT_DIR, { recursive: true });
console.error(`charset: ${charset.length} codepoints (U+${charset[0].codePointAt(0).toString(16)} .. U+${charset[charset.length - 1].codePointAt(0).toString(16)})`);

(async () => {
  const browser = await puppeteer.launch({
    executablePath: CHROME,
    headless: 'shell',
    args: ['--no-sandbox', '--disable-dev-shm-usage', '--font-render-hinting=none'],
  });
  const page = await browser.newPage();
  await page.goto('http://127.0.0.1:8765/', { waitUntil: 'load' });
  await page.evaluate(async (fontUrl) => {
    const st = document.createElement('style');
    st.textContent = `@font-face{font-family:"MiSans";src:url("${fontUrl}") format("truetype");font-weight:400;font-style:normal;}`;
    document.head.appendChild(st);
    window.__styleReady = true;
  }, FONT_URL);

  for (const size of SIZES) {
    const header = await page.evaluate(async (size, charset) => {
      /* ================= begin: verbatim logic from glyph.html ================= */
      function quantize4(v) { return Math.floor((v + 16) / 17); }
      function rleEncode4bpp(nib) {
        const out = [];
        const n = nib.length;
        let i = 0;
        while (i < n) {
          if (nib[i] === 0) {
            let run = 0;
            while (i < n && nib[i] === 0 && run < 128) { run++; i++; }
            out.push(run - 1);
          } else {
            const lits = [];
            while (i < n && lits.length < 128) {
              if (nib[i] !== 0) { lits.push(nib[i]); i++; }
              else {
                let z = 0;
                while (i + z < n && nib[i + z] === 0 && z < 3) z++;
                if (z >= 1 && z <= 2 && i + z < n && nib[i + z] !== 0 && lits.length + z < 128) {
                  for (let k = 0; k < z; k++) lits.push(0);
                  i += z;
                } else break;
              }
            }
            out.push(0x80 | (lits.length - 1));
            for (let k = 0; k < lits.length; k += 2) {
              out.push((lits[k] << 4) | (k + 1 < lits.length ? lits[k + 1] : 0));
            }
          }
        }
        return out;
      }
      function bytesToCLines(bytes, indent) {
        let s = '';
        for (let i = 0; i < bytes.length; i += 16) {
          s += indent + bytes.slice(i, i + 16).map(b => '0x' + b.toString(16).padStart(2, '0')).join(',');
          s += (i + 16 < bytes.length ? ',' : '') + '\n';
        }
        return s;
      }
      function generateCHeader(result) {
        const mask = [];
        const index = [];
        for (const g of result.glyphs) {
          if (g.w > 255 || g.h > 255) throw new Error(`字符 "${g.char}" 尺寸超过 255`);
          if (g.xOffset < -128 || g.xOffset > 127) throw new Error(`字符 "${g.char}" xOffset 超出 int8 范围`);
          if (g.yOffset < -128 || g.yOffset > 127) throw new Error(`字符 "${g.char}" yOffset 超出 int8 范围`);
          if (g.xAdvance > 255) throw new Error(`字符 "${g.char}" xAdvance 超过 255`);
          const nib = new Array(g.data.length);
          for (let i = 0; i < g.data.length; i++) nib[i] = quantize4(g.data[i]);
          const enc = rleEncode4bpp(nib);
          if (enc.length > 0xFFFF) throw new Error(`字符 "${g.char}" RLE 数据超过 65535 字节`);
          const off = mask.length;
          if (off + enc.length > 0xFFFFFF) throw new Error('字模数据总量超过 24 位寻址范围');
          for (const b of enc) mask.push(b);
          const cp = g.char.codePointAt(0);
          index.push(cp & 0xFF, (cp >> 8) & 0xFF, (cp >> 16) & 0xFF,
                     g.w, g.h, g.xOffset & 0xFF, g.yOffset & 0xFF, g.xAdvance,
                     off & 0xFF, (off >> 8) & 0xFF, (off >> 16) & 0xFF,
                     enc.length & 0xFF, (enc.length >> 8) & 0xFF);
        }
        const n = result.glyphs.length;
        const rawPixels = result.glyphs.reduce((s, g) => s + g.w * g.h, 0);
        const ratio = rawPixels ? (100 * mask.length / rawPixels).toFixed(1) : '0.0';

        return `/* ============================================================================
 * mcu_font.h - 自包含嵌入式字模库（由 glyph.html 自动生成，请勿手动修改）
 *
 *   字体: ${result.fontFamily} ${result.fontSize}px | 字符数: ${n}
 *   行高 lineHeight: ${result.lineHeight} | 基线 baseline: ${result.baseline}（相对行顶）
 *   原始像素: ${rawPixels} -> RLE 压缩后: ${mask.length} 字节（${ratio}%）
 *
 * Alpha 量化：4bpp（16 级），q = (v + 16) / 17（整数除法，无浮点运算）
 *
 * 存储格式（架构无关字节流；多字节字段一律小端、按位移装配，无对齐/端序依赖）：
 *   1) Alpha Mask：RLE token 流
 *        token <  0x80 : 连续 (token + 1) 个 alpha = 0
 *        token >= 0x80 : 取 (token & 0x7F) + 1 个 literal nibble，
 *                        每字节 2 像素（高 nibble 在前，奇数个时末尾补 0）
 *   2) Sparse Index：每字形 13 字节定长记录（码点升序，二分查找）
 *        [0..2] codepoint LE24 | [3] w | [4] h | [5] xOffset(int8)
 *        [6] yOffset(int8) | [7] xAdvance | [8..10] mask 偏移 LE24 | [11..12] 长度 LE16
 *
 * 对外接口（不定义结构体，全部指针传参；alpha 缓冲区由调用者提供，大小 >= w*h）：
 *   第 1 次调用（alpha = NULL）：仅提取元数据 w / h / xOffset / yOffset / xAdvance
 *   第 2 次调用（alpha = 缓冲区）：解码字模，每像素 1 字节（取值 0..15）
 *   返回值：1 = 找到该码点，0 = 未找到
 *
 * 排版公式：drawX = penX + xOffset; drawY = baselineY - yOffset; penX += xAdvance
 * ============================================================================ */
#ifndef MCU_FONT_H
#define MCU_FONT_H

#include <stdint.h>
#include <stddef.h>

#define MCU_FONT_FONT_SIZE   ${result.fontSize}u
#define MCU_FONT_LINE_HEIGHT ${result.lineHeight}u
#define MCU_FONT_BASELINE    ${result.baseline}u
#define MCU_FONT_GLYPH_COUNT ${n}u

/* RLE 压缩的 4bpp Alpha Mask 数据 */
static const uint8_t mcu_font_mask[] = {
${bytesToCLines(mask, '    ')}};

/* 字形稀疏索引（每记录 13 字节，码点升序） */
static const uint8_t mcu_font_index[] = {
${bytesToCLines(index, '    ')}};

#define MCU_FONT_INDEX_REC_SIZE 13u

static uint32_t mcu_font_rd24(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16);
}

static uint16_t mcu_font_rd16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

/* 二分查找字形索引记录，未找到返回 NULL */
static const uint8_t *mcu_font_find(uint32_t codepoint) {
    uint32_t lo = 0u, hi = MCU_FONT_GLYPH_COUNT;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        const uint8_t *rec = mcu_font_index + mid * MCU_FONT_INDEX_REC_SIZE;
        uint32_t c = mcu_font_rd24(rec);
        if (codepoint < c) { hi = mid; }
        else if (codepoint > c) { lo = mid + 1u; }
        else { return rec; }
    }
    return NULL;
}

/* RLE 解码：src/len 为某字形的 mask 段，dst 容量 >= total（= w*h），纯整数运算 */
static void mcu_font_decode(const uint8_t *src, uint16_t len, uint8_t *dst, uint16_t total) {
    uint16_t i = 0u, pos = 0u;
    while ((i < len) && (pos < total)) {
        uint8_t token = src[i++];
        if (token < 0x80u) {
            uint16_t run = (uint16_t)token + 1u;
            while ((run-- > 0u) && (pos < total)) { dst[pos++] = 0u; }
        } else {
            uint16_t count = (uint16_t)(token & 0x7Fu) + 1u;
            uint16_t k;
            for (k = 0u; (k < count) && (pos < total); k++) {
                uint8_t b = src[i + (k >> 1)];
                dst[pos++] = ((k & 1u) != 0u) ? (uint8_t)(b & 0x0Fu) : (uint8_t)(b >> 4);
            }
            i = (uint16_t)(i + ((count + 1u) >> 1));
        }
    }
    while (pos < total) { dst[pos++] = 0u; }
}

/* 对外接口：按 Unicode 码点取字模
 *   alpha     : 调用者提供的缓冲区（>= w*h 字节），传 NULL 则只取元数据
 *   w/h       : 字模位图宽/高
 *   x_offset  : 位图左缘相对笔位的偏移（可为负）
 *   y_offset  : 基线到位图顶部的距离（向上为正；可为负，如 '_' 等整体位于基线下方的字符）
 *   x_advance : 笔位步进宽度
 *   返回值    : 1 = 找到，0 = 未找到
 */
static uint8_t mcu_font_get_glyph(uint32_t codepoint, uint8_t *alpha,
                                  uint8_t *w, uint8_t *h,
                                  int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    const uint8_t *rec = mcu_font_find(codepoint);
    uint8_t gw, gh;
    if (rec == NULL) { return 0u; }
    gw = rec[3]; gh = rec[4];
    if (w != NULL) { *w = gw; }
    if (h != NULL) { *h = gh; }
    if (x_offset != NULL) { *x_offset = (int8_t)rec[5]; }
    if (y_offset != NULL) { *y_offset = (int8_t)rec[6]; }
    if (x_advance != NULL) { *x_advance = rec[7]; }
    if (alpha != NULL) {
        mcu_font_decode(mcu_font_mask + mcu_font_rd24(rec + 8u),
                        mcu_font_rd16(rec + 11u), alpha,
                        (uint16_t)((uint16_t)gw * (uint16_t)gh));
    }
    return 1u;
}

#endif /* MCU_FONT_H */
`;
      }
      /* ================= end verbatim logic ================= */

      const fontSize = size;
      const fontFamily = 'MiSans';
      const fontStr = `${fontSize}px ${fontFamily}`;
      await document.fonts.load(fontStr, '中A');
      await document.fonts.ready;

      const vCtx = document.createElement('canvas').getContext('2d', { willReadFrequently: true });
      vCtx.font = fontStr;

      const uniqueChars = charset; // already deduped + code-point sorted
      let maxAscent = 0, maxDescent = 0;
      const charMetrics = [];
      for (const ch of uniqueChars) {
        const m = vCtx.measureText(ch);
        const asc = Math.ceil(m.actualBoundingBoxAscent ?? fontSize * 0.8);
        const desc = Math.ceil(m.actualBoundingBoxDescent ?? fontSize * 0.2);
        const abL = m.actualBoundingBoxLeft ?? 0;
        const abR = m.actualBoundingBoxRight ?? Math.max(1, m.width);
        const xOffset = Math.floor(-abL);
        const x1 = Math.ceil(abR);
        const w = Math.max(1, x1 - xOffset);
        const h = Math.max(1, asc + desc);
        const xAdvance = Math.max(1, Math.ceil(m.width));
        if (asc > maxAscent) maxAscent = asc;
        if (desc > maxDescent) maxDescent = desc;
        charMetrics.push({ ch, asc, desc, xOffset, w, h, xAdvance });
      }
      const lineHeight = maxAscent + maxDescent;

      const glyphs = [];
      const offCanvas = document.createElement('canvas');
      const offCtx = offCanvas.getContext('2d', { willReadFrequently: true });
      for (const c of charMetrics) {
        offCanvas.width = c.w;
        offCanvas.height = c.h;
        offCtx.fillStyle = '#000000';
        offCtx.fillRect(0, 0, c.w, c.h);
        offCtx.fillStyle = '#FFFFFF';
        offCtx.font = fontStr;
        offCtx.textBaseline = 'alphabetic';
        offCtx.textAlign = 'left';
        offCtx.fillText(c.ch, -c.xOffset, c.asc);
        const imgData = offCtx.getImageData(0, 0, c.w, c.h);
        const data = imgData.data;
        const alphaArr = new Array(c.w * c.h);
        let idx = 0;
        for (let i = 0; i < data.length; i += 4) alphaArr[idx++] = data[i];
        glyphs.push({ char: c.ch, w: c.w, h: c.h, xOffset: c.xOffset, yOffset: c.asc, xAdvance: c.xAdvance, data: alphaArr });
      }
      const result = { fontSize, fontFamily, lineHeight, baseline: maxAscent, glyphs };
      return generateCHeader(result);
    }, size, charset);

    const out = path.join(OUT_DIR, `${OUT_PREFIX}${size}.h`);
    fs.writeFileSync(out, header);
    console.log(`size ${size}: ${(header.length / 1048576).toFixed(2)} MB -> ${out}`);
  }
  await browser.close();
})();
