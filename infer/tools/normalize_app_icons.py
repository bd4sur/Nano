#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
normalize_app_icons.py —— 把 icon/origin/ 的高清图标规范化为 36x36 运行时图标

为什么需要
==========
主菜单只认 `icon/<id>.png`，且屏幕上的图标固定 36x36。设计侧给的是 580x580 左右的
高清 PNG（透明底、已有圆角）；直接缩小会因为外接矩形/边距/圆角半径不一致，导致
同一排图标视觉大小参差。本脚本把 origin/ 里的素材统一成一套几何：

  1. 按 alpha 包围盒裁掉透明外边（裁剪）
  2. 居中裁成正方形并缩放到 36x36，缩放时用**预乘 alpha + LANCZOS**，
     避免透明区域的颜色渗到边缘形成黑边（缩放）
  3. 施加统一圆角遮罩：`SIZE=36`、`MARGIN=0.6`、`RADIUS=9.0`、`4x` 超采样
  4. 输出 RGBA PNG，透明底

本脚本是主菜单图标的唯一规范化入口：只处理 `icon/origin/` 里已存在的高清图，
不生成素材、不改图标内容。

构建流程会在生成 manifest 之前自动调用本脚本；也可手动运行：

    cd infer
    python3 tools/normalize_app_icons.py
    python3 tools/normalize_app_icons.py --src /path/to/origin --dst /path/to/icon
    python3 tools/normalize_app_icons.py --list

文件名约定
==========
严格按源文件名输出 `icon/<name>.png`，不做任何别名/改名映射。

依赖 Pillow（只用于离线生成，运行时不需要）。
"""

import argparse
import os
import sys

try:
    from PIL import Image, ImageOps
except ImportError:  # pragma: no cover - 环境缺依赖时给出明确提示
    sys.stderr.write("需要 Pillow：pip install pillow\n")
    sys.exit(2)

# ---------------------------------------------------------------- 几何参数
# 主菜单图标统一几何：36x36 / 圆角 9.0 / 边距 0.6 / 4x 超采样。
SIZE = 36
SS = 4                      # 超采样倍数
RADIUS = 9.0                # 圆角矩形半径
MARGIN = 0.6                # 圆角矩形离画布边缘的留白

OUT_DEFAULT = "/home/bd4sur/linglong/icon"
SRC_DEFAULT = "/home/bd4sur/linglong/icon/origin"

def rrect_cov(x, y, x0, y0, x1, y1, r):
    """点 (x,y) 是否落在圆角矩形内（用于 4x 超采样覆盖率）。"""
    if x < x0 or x > x1 or y < y0 or y > y1:
        return False
    cx = min(max(x, x0 + r), x1 - r)
    cy = min(max(y, y0 + r), y1 - r)
    dx, dy = x - cx, y - cy
    return dx * dx + dy * dy <= r * r


def build_mask():
    """36x36 的圆角覆盖率表，4x 超采样计算边缘 alpha。"""
    mask = []
    for py in range(SIZE):
        row = []
        for px in range(SIZE):
            hits = 0
            for sy in range(SS):
                for sx in range(SS):
                    x = px + (sx + 0.5) / SS
                    y = py + (sy + 0.5) / SS
                    if rrect_cov(x, y, MARGIN, MARGIN, SIZE - MARGIN, SIZE - MARGIN, RADIUS):
                        hits += 1
            row.append(hits / float(SS * SS))
        mask.append(row)
    return mask


def convert(src_path, mask):
    """读入一张高清图，输出 36x36 RGBA（透明底 + 统一圆角）。"""
    im = Image.open(src_path).convert("RGBA")
    if im.size != (SIZE, SIZE):
        # 1) 裁掉透明外边；2) 居中裁正方形；3) 预乘 alpha 后缩放，避免透明边缘发黑
        bbox = im.getchannel("A").getbbox()
        if bbox:
            im = im.crop(bbox)
        pre = im.convert("RGBa")
        im = ImageOps.fit(pre, (SIZE, SIZE), method=Image.Resampling.LANCZOS).convert("RGBA")
    # 4) 施加统一圆角遮罩（只改 alpha）
    px = im.load()
    for y in range(SIZE):
        for x in range(SIZE):
            r, g, b, a = px[x, y]
            px[x, y] = (r, g, b, int(round(a * mask[y][x])))
    return im


def main(argv):
    ap = argparse.ArgumentParser(description="把 origin/ 高清图标规范化为 36x36 运行时图标")
    ap.add_argument("--src", default=SRC_DEFAULT, help="高清素材目录（默认 %(default)s）")
    ap.add_argument("--dst", default=OUT_DEFAULT, help="运行时图标目录（默认 %(default)s）")
    ap.add_argument("--list", action="store_true", help="只列出将要处理的源文件")
    ap.add_argument("--quiet", action="store_true", help="不打印每个输出")
    args = ap.parse_args(argv[1:])

    src_dir = os.path.abspath(args.src)
    dst_dir = os.path.abspath(args.dst)
    if not os.path.isdir(src_dir):
        sys.stderr.write("源目录不存在：%s\n" % src_dir)
        return 2

    src_files = sorted(
        os.path.join(src_dir, n) for n in os.listdir(src_dir)
        if n.lower().endswith(".png") and os.path.isfile(os.path.join(src_dir, n))
    )
    if not src_files:
        sys.stderr.write("源目录里没有 PNG：%s\n" % src_dir)
        return 0
    if args.list:
        for p in src_files:
            print(os.path.splitext(os.path.basename(p))[0])
        return 0

    os.makedirs(dst_dir, exist_ok=True)
    mask = build_mask()
    for src_path in src_files:
        name = os.path.splitext(os.path.basename(src_path))[0]
        im = convert(src_path, mask)
        out_path = os.path.join(dst_dir, name + ".png")
        im.save(out_path, optimize=True)
        if not args.quiet:
            print("已写入 %s（%d 字节）" % (out_path, os.path.getsize(out_path)))

    print("规范化完成：%d 个源文件 -> %d 个输出（%s -> %s）"
          % (len(src_files), len(src_files), src_dir, dst_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
