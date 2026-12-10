#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_tex_fonts.py —— 从 MathJax 的矢量字库（woff）提取 TeX 数学字体数据。

产出 `infer/app/lib/texfonts.dat`：一个纯 ASCII 的数据文件，供
`infer/app/lib/tex_font.scm`（灵机 Scheme 侧的字形光栅化器）**按需**读取。

为什么要有这一步（离线提取而不是运行时解析 woff）：
  · woff 是 zlib 压缩的 sfnt，字形本身是 CFF Type2 charstring —— 在灵机里实现
    inflate + charstring 解释器不现实（也不划算）；
  · 提取成「轮廓 + 度量」的定点整数后，Scheme 侧只需要一个几百行的扫描线
    光栅化器，就能在任意字号下渲染（这正是需求：公式用 TeX 自备字体 + 可变字号）。

为什么是外部数据文件而不是 `.scm` 里的字面量：
  · 实测（见 doc/AGENTS.md 本轮记录）灵机编译期内存占用 ≈ 源码体积 × 40~100，
    400KB 的字面量数据会把 markdown App 的编译期池需求再抬高 20~30MB，超出
    WASM(56MB)/ESP32(16MB) 的预算；数据文件走 (Fs.read_range) 按需读，
    一个字形一行，用到哪个读哪个，堆占用只有「用到的字形」。

数据格式（全部 ASCII；整数用 6bit VLQ + zigzag，字母表见下）
--------------------------------------------------------------------------
  TEXFONTS 1                      魔数 + 版本（十进制文本，一行）
  <idxoff> <idxlen>               索引区字节偏移/长度（十进制文本，一行）
  <空行>
  <索引区：idxlen 字节>            VLQ 流：[count, (fid, cp, len) × count]
                                   记录按 (fid,cp) 升序；各记录的字节偏移 = 索引区结束
                                   处起按 len 顺序累加（与写入顺序一致，不必另存）
  <字形记录区>……                   每条记录 = 前一条之后紧跟的 len 字节 VLQ 流

字形记录 = VLQ 流：[adv, xmin, ymin, xmax, ymax, 之后是轮廓段]
  轮廓段（操作码 + 坐标，坐标按「同轴上一个坐标」做差分）：
    0 = moveTo (x,y)        开始一条新轮廓
    1 = lineTo (x,y)
    2 = curveTo (x1,y1,x2,y2,x,y)   三次贝塞尔（CFF 只有三次）
  坐标单位是字体单位（upem=1000），y 向上为正；轮廓闭合隐含（新轮廓开始 / 记录结束）。
  「同轴上一个坐标」在一条记录内持续累加，moveTo 不重置。

用法：
  python3 tools/gen_tex_fonts.py                 # 默认读 infer/web/jslib/mathjax 的 woff
  python3 tools/gen_tex_fonts.py --out path      # 指定输出文件
"""

import argparse
import os
import struct
import sys

ALPHA = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz+-"
assert len(ALPHA) == 64

# 字体表：(索引, 显示名, woff 文件名主干)
# 索引写进数据文件，Scheme 侧按同一顺序建表（见 tex_font.scm 的 FONTS）。
FONTS = [
    (0,  "main",  "MathJax_Main-Regular"),        # 正体：数字/运算符/大写希腊
    (1,  "it",    "MathJax_Math-Italic"),         # 斜体：拉丁字母/小写希腊（数学变量）
    (2,  "bit",   "MathJax_Math-BoldItalic"),     # 粗斜体（\boldsymbol / \bfit）
    (3,  "bf",    "MathJax_Main-Bold"),           # 粗正体（\mathbf）
    (4,  "ams",   "MathJax_AMS-Regular"),         # AMS 补充符号（⊨ ⊤ ♯ ♮ ℵ …）
    (5,  "cal",   "MathJax_Calligraphic-Regular"),  # \mathcal
    (6,  "scr",   "MathJax_Script-Regular"),      # \mathscr
    (7,  "frak",  "MathJax_Fraktur-Regular"),     # \mathfrak（bold 由伪粗体合成）
    (8,  "sf",    "MathJax_SansSerif-Regular"),   # \mathsf
    (9,  "tt",    "MathJax_Typewriter-Regular"),  # \mathtt
    (10, "s1",    "MathJax_Size1-Regular"),       # 定界符 1~4 级（\left( …）
    (11, "s2",    "MathJax_Size2-Regular"),
    (12, "s3",    "MathJax_Size3-Regular"),
    (13, "s4",    "MathJax_Size4-Regular"),
    (14, "maini", "MathJax_Main-Italic"),         # \mathit（斜体数字/大写希腊）
]


def enc_int(v):
    """zigzag + 6bit VLQ"""
    u = (v << 1) if v >= 0 else ((-v << 1) - 1)
    out = []
    while True:
        b = u & 0x1F
        u >>= 5
        if u:
            out.append(ALPHA[b | 0x20])
        else:
            out.append(ALPHA[b])
            return "".join(out)


def enc_coord(v, last):
    """坐标差分编码，返回 (串, 新 last)"""
    d = v - last
    return enc_int(d), v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=None, help="woff 目录（默认 infer/web/jslib/mathjax/output/chtml/fonts/woff-v2）")
    ap.add_argument("--out", default=None, help="输出文件（默认 infer/app/lib/texfonts.dat）")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    infer = os.path.dirname(here)
    src = args.src or os.path.join(infer, "web/jslib/mathjax/output/chtml/fonts/woff-v2")
    out = args.out or os.path.join(infer, "app/lib/texfonts.dat")

    try:
        from fontTools.ttLib import TTFont
        from fontTools.pens.recordingPen import RecordingPen
    except ImportError:
        sys.exit("需要 fontTools：pip install fonttools")

    # ---- 收集字形记录 ----
    records = []        # (font_idx, cp, byte_string)
    for idx, disp, stem in FONTS:
        path = os.path.join(src, stem + ".woff")
        if not os.path.exists(path):
            sys.exit("缺少字体文件: " + path)
        f = TTFont(path)
        gs = f.getGlyphSet()
        cmap = f.getBestCmap()
        hmtx = f["hmtx"]
        upem = f["head"].unitsPerEm
        assert upem == 1000, (stem, upem)
        n = 0
        for cp in sorted(cmap.keys()):
            if 0xE000 <= cp <= 0xF8FF:      # 私有区：MathJax 的内部件（变体/拼接件），不用
                continue
            gname = cmap[cp]
            pen = RecordingPen()
            try:
                gs[gname].draw(pen)
            except Exception:               # 个别空字形/异常直接跳过
                continue
            segs = []
            for op, pts in pen.value:
                if op == "moveTo":
                    segs.append((0, pts[0]))
                elif op == "lineTo":
                    segs.append((1, pts[0]))
                elif op == "curveTo":
                    segs.append((2, pts[0], pts[1], pts[2]))
                elif op == "qCurveTo":
                    # CFF 里不会有；万一出现，按二次曲线拆成两次三次近似（保守处理）
                    sys.exit("意外的 qCurveTo: %s %s" % (stem, gname))
                elif op in ("closePath", "endPath"):
                    continue
                else:
                    sys.exit("未知 pen 操作: %s" % op)
            if not segs:
                continue
            xs, ys = [], []
            for s in segs:
                for p in s[1:]:
                    xs.append(p[0])
                    ys.append(p[1])
            adv, lsb = hmtx[gname]
            body = [enc_int(int(round(adv))),
                    enc_int(int(round(min(xs)))),
                    enc_int(int(round(min(ys)))),
                    enc_int(int(round(max(xs)))),
                    enc_int(int(round(max(ys))))]
            lastx = lasty = 0
            for s in segs:
                body.append(enc_int(s[0]))
                for p in s[1:]:
                    t, lastx = enc_coord(int(round(p[0])), lastx)
                    body.append(t)
                    t, lasty = enc_coord(int(round(p[1])), lasty)
                    body.append(t)
            records.append((idx, cp, "".join(body)))
            n += 1
        print("[font] %-8s %-30s glyphs=%d" % (disp, stem, n), file=sys.stderr)

    # ---- 写文件：头 + 索引区（VLQ） + 记录区 ----
    names = ["TEXFONTS 1"]
    for idx, disp, stem in FONTS:
        names.append("# %d %s" % (idx, disp))
    idx_txt = enc_int(len(records))
    for idx, cp, s in records:
        idx_txt += enc_int(idx) + enc_int(cp) + enc_int(len(s))
    idx_bytes = idx_txt.encode("ascii")
    idx_off = 0
    while True:
        hdr = [names[0], "%d %d" % (idx_off, len(idx_bytes))] + names[1:] + [""]
        hdr_txt = "\n".join(hdr).encode("ascii") + b"\n"
        if len(hdr_txt) == idx_off:
            break
        idx_off = len(hdr_txt)
    blobs = [s.encode("ascii") for idx, cp, s in records]
    data = hdr_txt + idx_bytes + b"\n" + b"".join(blobs)
    # 32 位宿主（wasm32/ESP32）的浮点只有 19 位有效尾数：字形记录偏移必须 < 2^19，
    # 否则 Scheme 侧按偏移读取会开始取整（详见 app/lib/tex_font.scm 文件头）。
    if len(data) >= 520000:
        sys.exit("[FAIL] 数据文件 %d 字节超过 512KB 上限：32 位平台的浮点偏移会失真" % len(data))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as fp:
        fp.write(data)
    print("[out] %s  glyphs=%d  索引+数据=%d KB" % (out, len(records), len(data) // 1024), file=sys.stderr)


if __name__ == "__main__":
    main()
