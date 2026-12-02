#!/usr/bin/env python3
"""把壁纸做成「灵机 App 可直接读的 mip 链颜色表」——液态玻璃（app/glass.scm）用。

为什么需要这张表（详见 infer/app/glass.scm 头部）：
  液态玻璃的着色器每像素要对底图做 **trilinear 采样**
  （bilinear × 两级 mip 线性插值），而且色散的 7 个采样点各自三通道取值。灵机解释器
  不能读帧缓冲、也不能在 C 侧做逐像素滤镜（要求"滤镜算法完全由 Scheme 实现"），
  所以底图像素只能来自文件：离线把壁纸做成 mip 链，随 App 发布
  （infer/app/glass/bg.txt；构建脚本会把整个 app/ 镜像进业务资源目录）。

mip 链（逐级 2×2 盒式平均，与 GPU 生成 mip 的方式一致、且完全确定）：
  L0 320×240、L1 160×120、L2 80×60、L3 40×30、L4 20×15。

编码（UTF-8 文本、解析便宜）：
  · 每个通道一个**字符**，码点 U+0100 + 字节值（0..255），全在 BMP 内、不碰代理区；
  · 逐像素 R,G,B 交错；每行（像素数 × 3）个字符后换行；
  · 各级依次首尾相接。

用法：
  python3 gen_glass_bg.py [src.png] [out.txt]
  默认 src = /home/bd4sur/linglong/wallpaper/wp.png
       out = <infer>/app/glass/bg.txt
"""
import os
import sys

try:
    from PIL import Image
except ImportError:
    sys.exit("需要 Pillow：pip install pillow")

HERE = os.path.dirname(os.path.abspath(__file__))
INFER = os.path.dirname(HERE)
SRC = sys.argv[1] if len(sys.argv) > 1 else "/home/bd4sur/linglong/wallpaper/wp.png"
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(INFER, "app", "glass", "bg.txt")

BASE_W, BASE_H = 320, 240
LEVELS = 5   # L0..L4


def main():
    im = Image.open(SRC).convert("RGB")
    if im.size != (BASE_W, BASE_H):
        im = im.resize((BASE_W, BASE_H), Image.LANCZOS)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    total = 0
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        level = im
        for k in range(LEVELS):
            w, h = level.size
            px = level.load()
            for y in range(h):
                row = []
                for x in range(w):
                    r, g, b = px[x, y]
                    row.append(chr(0x100 + r))
                    row.append(chr(0x100 + g))
                    row.append(chr(0x100 + b))
                f.write("".join(row))
                f.write("\n")
            total += w * h * 3
            # 下一级：严格的 2×2 盒式平均（与 GPU 的 mip 生成同构、完全确定）
            level = level.resize((max(1, w // 2), max(1, h // 2)), Image.BOX)
    print(f"{SRC} → {OUT}（mip 链 {LEVELS} 级，{os.path.getsize(OUT)} 字节，{total} 字符）")


if __name__ == "__main__":
    main()
