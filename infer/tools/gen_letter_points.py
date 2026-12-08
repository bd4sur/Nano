#!/usr/bin/env python3
"""把 TrueType 字母字形采样成"粒子目标点"表，输出灵机（Animac）Scheme 数据区段。

用途：`infer/app/llosglow.scm`（LLOS 星聚）的字形 —— 发光粒子聚成 **Arial 字体的
"LLOS" 四个字母**。运行时没有字体栅格化器（Gfx 也没有像素回读），所以在**离线**
把字形轮廓 flatten、按面密度均匀取点，粘成 Scheme 字面量。

采样算法与 `gen_digit_points.py`（光粒时钟）共用：直接 import 它的 FlattenPen /
resample_polyline / point_in_contours / _num，避免两份实现漂移。

输出：默认**直接内联**进 `infer/app/llosglow.scm` 的 `BEGIN LDATA` / `END LDATA`
标记之间（App 自包含，仓库里没有额外数据文件）；加 `--out 路径` 则写独立片段。
数据内容：
  LG_EM    字号（px，em 方框）
  LG_ADV   四个字母各自的 advance（px，设计尺寸）
  LG_TRK   字距（tracking，px，设计尺寸）
  LG_H     字母高度（px，以字母墨迹上边缘为 0；O/S 的圆弧上冲略微超出 cap height）
  LG_PTS   扁平点表 (x y ...)：x 以"笔位原点"为 0，y 以字母上边缘为 0（屏幕坐标向下）
  LG_BASE  每个字母在 LG_PTS 里的起始下标
  LG_CNT   每个字母的点数
  LG_TOT   全部点数

点的顺序按"绕各自质心的极角"排序：相邻粒子去相邻位置，聚拢时不会互相穿越。

用法：
  python3 infer/tools/gen_letter_points.py                    # Liberation Sans Bold（Arial 度量兼容）
  python3 infer/tools/gen_letter_points.py --font /path/to/Arial.ttf --em 64
  python3 infer/tools/gen_letter_points.py --step 2.4 --preview /tmp/llos.png
"""
import argparse
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_digit_points import (  # noqa: E402  （同目录工具，复用采样算法）
    DEFAULT_FONTS, FlattenPen, _num, point_in_contours,
)

from fontTools.ttLib import TTFont  # noqa: E402

CHARS = "LLOS"
APP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "llosglow.scm")
BEGIN = ";; ==== BEGIN LDATA ===="
END = ";; ==== END LDATA ===="


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--font", default=None)
    ap.add_argument("--chars", default=CHARS)
    ap.add_argument("--em", type=float, default=66.0, help="字号（em，px）；App 内数据区用 66")
    ap.add_argument("--step", type=float, default=2.4,
                    help="面密度采样步长（px）：在字形墨迹内部按等比网格取点，再按 --jitter 抖动")
    ap.add_argument("--jitter", type=float, default=0.35, help="抖动幅度（×step）")
    ap.add_argument("--track", type=float, default=4.0, help="字距（px，设计尺寸）")
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--out", default=None, help="写成独立片段文件（不给则内联进 app/llosglow.scm）")
    ap.add_argument("--splice", default=APP, help="要内联的目标 App")
    ap.add_argument("--preview", default=None)
    ap.add_argument("--icon", default=None,
                    help="另出一张主菜单图标素材（580x580 PNG，写到 icon/origin/<id>.png）")
    args = ap.parse_args()

    font_path = args.font
    if font_path is None:
        for f in DEFAULT_FONTS:
            if os.path.exists(f):
                font_path = f
                break
    if not font_path or not os.path.exists(font_path):
        sys.exit("找不到字体文件，请用 --font 指定")

    font = TTFont(font_path, fontNumber=0)
    gs = font.getGlyphSet()
    upem = font["head"].unitsPerEm
    cmap = font.getBestCmap()
    hmtx = font["hmtx"]
    scale = args.em / upem

    def ymax(ch):
        pen = FlattenPen(gs, tol=0.5)
        gs[cmap[ord(ch)]].draw(pen)
        ys = [p[1] for c in pen.contours for p in c]
        return max(ys) if ys else 0.0

    # 版面基准：cap height 取 'L' 的上边缘（平顶）；O/S 有圆弧上冲，故块高取全部字形的最大 yMax
    cap_h = ymax("L") * scale
    block_h = max(ymax(ch) for ch in args.chars) * scale

    advs = [hmtx[cmap[ord(ch)]][0] * scale for ch in args.chars]

    flat, bases, cnts, sets = [], [], [], []
    for ci, ch in enumerate(args.chars):
        gname = cmap[ord(ch)]
        pen = FlattenPen(gs, tol=0.12)
        gs[gname].draw(pen)
        contours = []
        for c in pen.contours:
            pc = [(x * scale, (cap_h - y * scale)) for (x, y) in c]
            if len(pc) >= 2:
                contours.append(pc)
        xs = [q[0] for c in contours for q in c]
        ys = [q[1] for c in contours for q in c]
        pts = []
        if xs:
            x0, x1 = min(xs), max(xs)
            y0, y1 = min(ys), max(ys)
            rnd = random.Random(args.seed + ci)
            gy = y0 + args.step * 0.5
            while gy < y1:
                gx = x0 + args.step * 0.5
                while gx < x1:
                    jx = (rnd.random() - 0.5) * args.jitter * args.step
                    jy = (rnd.random() - 0.5) * args.jitter * args.step
                    px, py = gx + jx, gy + jy
                    if point_in_contours((px, py), contours):
                        pts.append((px, py))
                    gx += args.step
                gy += args.step
        # 绕各自质心的极角排序（相邻粒子飞向相邻位置）
        cx = sum(q[0] for q in pts) / max(len(pts), 1)
        cy = sum(q[1] for q in pts) / max(len(pts), 1)
        pts.sort(key=lambda q: (math.atan2(q[1] - cy, q[0] - cx),
                                math.hypot(q[0] - cx, q[1] - cy)))
        bases.append(len(flat) // 2)
        cnts.append(len(pts))
        for (px, py) in pts:
            flat.append(round(px * 2) / 2)
            flat.append(round(py * 2) / 2)
        sets.append(pts)
        print(f"  '{ch}': {len(pts):4d} 点  adv={advs[ci]:.2f}  墨迹宽={ (max(q[0] for q in pts) - min(q[0] for q in pts)) if pts else 0 :.1f}")

    def emit_flat(name, vals):
        out, line = [], "  "
        for v in vals:
            tok = f"{_num(v)} "
            if len(line) + len(tok) > 96:
                out.append(line.rstrip())
                line = "  "
            line += tok
        if line.strip():
            out.append(line.rstrip())
        return f"(define {name} '(\n" + "\n".join(out) + "\n))"

    def emit_ints(name, vals):
        return f"(define {name} '(" + " ".join(str(v) for v in vals) + "))"

    lines = []
    lines.append(";; 由 infer/tools/gen_letter_points.py 自动生成，请勿手工编辑。")
    lines.append(f";; 字体：{os.path.basename(font_path)}　em={args.em}px　"
                 f"步长={args.step}px 抖动={args.jitter}×step　字距={args.track}px")
    lines.append(";; 字形：Arial 度量兼容的 Liberation Sans **Bold**（与光粒时钟同一字体族）；")
    lines.append(';; 坐标：x 从笔位原点、y 从字母上边缘（cap height）算起，屏幕坐标向下。')
    lines.append("")
    lines.append(f"(define LG_EM {_num(args.em)})")
    lines.append(f"(define LG_ADV '(" + " ".join(_num(v) for v in advs) + "))")
    lines.append(f"(define LG_TRK {_num(args.track)})")
    lines.append(f"(define LG_H {_num(block_h)})")
    lines.append(f"(define LG_TOT {len(flat) // 2})")
    lines.append("")
    lines.append(emit_ints("LG_BASE", bases))
    lines.append(emit_ints("LG_CNT", cnts))
    lines.append(emit_flat("LG_PTS", flat))
    block = "\n".join(lines) + "\n"

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fp:
            fp.write(block)
        print(f"写出片段 {args.out}")
    else:
        tgt = os.path.abspath(args.splice)
        if not os.path.exists(tgt):
            sys.exit(f"{tgt} 不存在（先创建带 {BEGIN}/{END} 标记的 App 骨架）")
        src = open(tgt).read()
        b0 = src.find(BEGIN)
        b1 = src.find(END)
        if b0 < 0 or b1 < 0 or b1 < b0:
            sys.exit(f"{tgt} 里找不到 BEGIN/END LDATA 区段标记")
        head = src[:b0] + BEGIN + "\n"
        tail = END + src[b1 + len(END):]
        with open(tgt, "w") as fp:
            fp.write(head + block + tail)
        print(f"已内联进 {tgt}（替换 BEGIN/END LDATA 之间的内容）")

    total = len(flat) // 2
    print(f"共 {total} 个点（{len(block) / 1024:.1f} KB 文本），单字最多 {max(cnts)} 点")

    if args.preview:
        _preview(sets, advs, args, block_h)

    if args.icon:
        _icon(sets, advs, args, block_h)


def _icon(sets, advs, args, block_h, size=580):
    """主菜单图标素材（580x580）：暗底 + 银白星尘拼成的字母。

    只负责"画素材"；裁透明边、缩放 36x36、统一圆角都由 tools/normalize_app_icons.py
    （构建期自动调用）完成，所以这里画满整张画布、不做圆角。
    """
    try:
        from PIL import Image, ImageChops, ImageDraw, ImageFilter
    except ImportError:
        print("（未安装 Pillow，跳过图标）")
        return
    total_w = sum(advs) + args.track * (len(advs) - 1)
    sc = (size * 0.80) / total_w
    x0 = (size - total_w * sc) / 2.0
    y0 = (size - block_h * sc) / 2.0
    # 背景：中心稍亮的深蓝黑（画满整张画布，圆角由规范化脚本统一施加）
    bg = Image.new("RGB", (size, size), (3, 4, 9))
    bd = ImageDraw.Draw(bg)
    for i in range(72, 0, -1):
        r = size * 0.62 * i / 72.0
        t = 1.0 - i / 72.0
        c = (int(6 + 20 * t), int(8 + 26 * t), int(14 + 44 * t))
        bd.ellipse([size / 2 - r, size / 2 - r, size / 2 + r, size / 2 + r], fill=c)
    glow = Image.new("RGB", (size, size), (0, 0, 0))
    core = Image.new("RGB", (size, size), (0, 0, 0))
    gd = ImageDraw.Draw(glow)
    cd = ImageDraw.Draw(core)
    rnd = random.Random(7)
    x = x0
    for ch, pts, a in zip(args.chars, sets, advs):
        for (px, py) in pts:
            X, Y = x + px * sc, y0 + py * sc
            k = 0.45 + 0.55 * rnd.random()
            if rnd.random() < 0.06:               # 少量"星光"更亮
                k = 1.0
                L = 9.0 * (0.7 + 0.6 * rnd.random())
                cd.line([X - L, Y, X + L, Y], fill=(255, 255, 255), width=2)
                cd.line([X, Y - L, X, Y + L], fill=(255, 255, 255), width=2)
            rr = 2.6 + 1.2 * rnd.random()
            gd.ellipse([X - rr * 3, Y - rr * 3, X + rr * 3, Y + rr * 3],
                       fill=(int(150 * k), int(168 * k), int(210 * k)))
            cd.ellipse([X - rr, Y - rr, X + rr, Y + rr],
                       fill=(int(250 * k), int(252 * k), 255))
        x += (a + args.track) * sc
    glow = glow.filter(ImageFilter.GaussianBlur(6.0))
    # 叠合：底图 + 辉光（加色，0.85 倍）+ 星点白核（加色，饱和成白）
    img = ImageChops.add(bg, glow.point(lambda v: int(v * 0.85)))
    img = ImageChops.add(img, core)
    out = img.convert("RGBA")
    os.makedirs(os.path.dirname(os.path.abspath(args.icon)), exist_ok=True)
    out.save(args.icon)
    print(f"图标素材：{args.icon}（{size}x{size}，规范化后为 36x36 运行时图标）")


def _preview(sets, advs, args, block_h):
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        print("（未安装 Pillow，跳过预览图）")
        return
    S = 3
    W = int(sum(advs) + args.track * (len(advs) - 1) + 24)
    H = int(block_h + 24)
    img = Image.new("RGB", (W * S, H * S), (4, 6, 12))
    d = ImageDraw.Draw(img)
    x = 8.0
    for ch, pts, a in zip(args.chars, sets, advs):
        for (px, py) in pts:
            d.point((int((x + px) * S), int((8 + py) * S)), fill=(210, 226, 248))
        x += a + args.track
    img.save(args.preview)
    print(f"预览图：{args.preview}")


if __name__ == "__main__":
    main()
