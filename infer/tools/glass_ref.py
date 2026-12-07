#!/usr/bin/env python3
"""液态玻璃着色器的 CPU 参考实现（用于与 app/glass_fast.scm 的镜片渲染逐像素比对）。

着色器的权威 Scheme 实现在 app/lib/glass_ref.scm（原 app/glass.scm，2026-12-07 整文件搬迁为库），
本文件与它逐条对应。

本文件是**同一套算法的独立实现**（numpy），逐条对应：

    edge  = length(max(corner,0)) + min(max(corner),0) - radius        （圆：|P−C| − R）
    x     = clamp(-edge / depth, 0, 1)
    pull  = bend * (1 − sqrt((2 − x)·x))
    base  = center + from/zoom − out_·pull
    spread= out_·pull·split                     split = 0.2·dispersion
    wide  = max(0, finest + log2(max(|spread|/3, 1)))        （finest = 0：纹理 1:1）
    7 点采样（a..g）+ 通道加权 → shown
    shown.rgb = min(rgb·gain, a)                （gain = 1）
    saturation = 1（示例页 --lg-filter: saturate(1)）
    tint：--lg-glass = rgb(255 255 255 / 0.03)
    light：light = (1.5, shine, max(1.5, 0.07·直径))（--lg-rim-shine）
    colour = shown * clamp(0.5 − edge, 0, 1)    → 与底图合成

采样用 **trilinear**（bilinear × 两级 mip 线性插值），纹理坐标钳位到边缘（CLAMP_TO_EDGE）。
全部算术用 **float32**（numpy），对应灵机解释器在 32 位宿主上的 am_float_t；底图取自与本
App 相同的 mip 链构造方式：L0 就是底图本身（320×240），逐级 2×2 **盒式平均并四舍五入
到整数**（App 启动时把底图画上屏、用 (Gfx.read_row) 读回，再做同样的整数平均）。

用法：
  python3 glass_ref.py [out.png] [shine] [x] [y] [size] [depth] [bend] [disp] [zoom] [frost]
  默认 out=/tmp/render_ref.png，其余为默认参数（屏幕 320×240、玻璃 104、圆心 120,128）
"""
import math
import sys

import numpy as np
from PIL import Image

HERE = __file__
INFER = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(HERE)))
SRC = "/home/bd4sur/linglong/wallpaper/wp.png"   # 底图（与 App 的 IMG 同一文件）

F = np.float32


# 源码字面量在灵机里也是"值"，同样被截断低 5 位尾数 —— 非整数常量必须先量化。
L06667 = None      # 占位，下面在 q() 定义后初始化


def q(x):
    """灵机（Animac）浮点值的语义：低位 5 bit 被用作类型标签，存进变量/操作数栈的每个
    浮点值都把低 5 位尾数**截断**（见 animac_core.h 的 am_make_value_of_float）。
    32 位宿主是 float（有效尾数 23−5=18 位），64 位宿主是 double（47 位）。
    参考实现按 32 位语义量化，才能与浏览器里的 App 逐位对齐。"""
    a = np.float32(x)
    b = a.view(np.uint32)
    return (b & np.uint32(0xFFFFFFE0)).view(np.float32)


L06667 = q(np.float32(0.6667))
L03333 = q(np.float32(0.3333))
L030 = q(np.float32(0.3))
L070 = q(np.float32(0.7))
L060 = q(np.float32(0.6))
L045 = q(np.float32(0.45))
L07071 = q(np.float32(0.7071))
L005 = q(np.float32(0.5))
L004 = q(np.float32(0.04))


def load_levels(path=SRC):
    """读底图并建 5 级 mip：L0 = 底图（320×240），逐级 2×2 盒式平均、四舍五入到整数
    （与 App 里 (Gfx.read_row) 读回后做的整数平均逐位一致）。"""
    im = Image.open(path).convert('RGB')
    if im.size != (320, 240):
        im = im.resize((320, 240), Image.LANCZOS)
    levels = []
    cur = np.asarray(im).astype(np.float32)
    for k in range(5):
        levels.append(cur)
        h, w, _ = cur.shape
        if w <= 2 or h <= 2:
            break
        block = cur[:h // 2 * 2, :w // 2 * 2].reshape(h // 2, 2, w // 2, 2, 3)
        cur = np.floor(block.mean(axis=(1, 3)) + 0.5).astype(np.float32)
    return levels


def bilinear(level, px, py, sc):
    """在某一级 mip 上做 bilinear 采样；px,py 是屏幕像素坐标（纹理 1:1 铺满屏幕）。"""
    h, w, _ = level.shape
    tx = q(q(px * sc) - L005)
    ty = q(q(py * sc) - L005)
    ix = int(math.floor(float(tx)))
    iy = int(math.floor(float(ty)))
    fx = q(tx - F(ix))
    fy = q(ty - F(iy))
    x0 = min(max(ix, 0), w - 1)
    y0 = min(max(iy, 0), h - 1)
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    v00 = level[y0, x0]
    v10 = level[y0, x1]
    v01 = level[y1, x0]
    v11 = level[y1, x1]
    omx = q(F(1.0) - fx)
    omy = q(F(1.0) - fy)
    # 与 app/lib/glass_ref.scm 的 lvl_sample 逐字对齐：先算 4 个权重，再按
    # v00·w00 + (v10·w10 + (v01·w01 + v11·w11)) 的组合顺序累加
    w00 = q(omx * omy)
    w10 = q(fx * omy)
    w01 = q(omx * fy)
    w11 = q(fx * fy)
    return np.array([
        q(q(v00[0] * w00) + q(q(v10[0] * w10) + q(q(v01[0] * w01) + q(v11[0] * w11)))),
        q(q(v00[1] * w00) + q(q(v10[1] * w10) + q(q(v01[1] * w01) + q(v11[1] * w11)))),
        q(q(v00[2] * w00) + q(q(v10[2] * w10) + q(q(v01[2] * w01) + q(v11[2] * w11)))),
    ], dtype=np.float32)


def seen(levels, px, py, lod):
    l0 = int(math.floor(float(lod)))
    if l0 < 0:
        l0 = 0
    if l0 > len(levels) - 1:
        l0 = len(levels) - 1
    f = q(lod - F(l0))
    l1 = min(l0 + 1, len(levels) - 1)
    a = bilinear(levels[l0], px, py, F(1.0 / (1 << l0)))
    if f <= F(0.0) or l1 == l0:
        return a
    b = bilinear(levels[l1], px, py, F(1.0 / (1 << l1)))
    return q(q(a * q(F(1.0) - f)) + q(b * f))


def render(shine=0.0, cx=120.0, cy=128.0, size=104.0, depth_share=0.55, bend_share=1.7,
           disp=1.4, zoom=1.29):
    levels = load_levels()
    W, H = 320, 240
    # 参数按 App 里 apply_params 的**同一运算顺序**派生（每个中间值都被灵机量化一次）
    SIZE = q(F(size))
    R = q(L005 * SIZE)
    DEPTH = q(min(q(q(F(depth_share)) * R), F(36.0)))
    BEND = q(L005 * q(q(F(bend_share)) * DEPTH))
    SPLIT = q(F(0.2) * q(F(disp)))
    ZOOM = q(F(zoom))
    FROSTV = q(F(0.0))
    SOFT = q(math.log2(float(q(max(F(1.0), q(F(2.5) * FROSTV))))))
    SHINE = q(q(F(shine)))
    LIGHTX = q(F(1.5))
    LIGHTZ = q(max(F(1.5), q(F(0.07) * SIZE)))
    TINT = q(q(F(8.0)) / q(F(255.0)))
    out = np.zeros((H, W, 3), dtype=np.uint8)
    base = levels[0].astype(np.uint8)
    radius2 = (float(R) + 1.0) ** 2
    for y in range(H):
        py = q(F(y) + L005)
        dy = q(py - F(cy))
        for x in range(W):
            px = q(F(x) + L005)
            dx = q(px - F(cx))
            r2 = q(q(dx * dx) + q(dy * dy))
            if float(r2) > radius2:
                out[y, x] = base[y, x]
                continue
            r = q(math.sqrt(float(r2)))
            edge = q(r - R)
            ex = q(min(F(1.0), max(F(0.0), q(q(F(0.0) - edge) / DEPTH))))
            spread2 = q(q(F(2.0) - ex) * ex)
            pull = q(BEND * q(F(1.0) - q(math.sqrt(float(spread2)))))
            if float(r) > 1e-4:
                ox = q(dx / r)
                oy = q(dy / r)
            else:
                ox = F(0.0)
                oy = F(0.0)
            bx = q(F(cx) + q(q(dx / ZOOM) - q(ox * pull)))
            by = q(F(cy) + q(q(dy / ZOOM) - q(oy * pull)))
            sp = q(pull * SPLIT)
            sx = q(ox * sp)                      # spread.x = out_.x * pull * split
            sy = q(oy * sp)
            lodm = q(max(q(abs(float(sp)) / F(3.0)), F(1.0)))
            wide = q(max(float(SOFT), math.log2(float(lodm))))
            if float(q(sp * sp)) < 0.04:
                shown = seen(levels, bx, by, SOFT)
            else:
                a = seen(levels, q(bx + sx), q(by + sy), wide)
                b = seen(levels, q(bx + q(sx * L06667)), q(by + q(sy * L06667)), wide)
                c = seen(levels, q(bx + q(sx * L03333)), q(by + q(sy * L03333)), wide)
                d = seen(levels, bx, by, wide)
                e = seen(levels, q(bx - q(sx * L03333)), q(by - q(sy * L03333)), wide)
                f = seen(levels, q(bx - q(sx * L06667)), q(by - q(sy * L06667)), wide)
                g = seen(levels, q(bx - sx), q(by - sy), wide)
                # 与 app/lib/glass_ref.scm 的通道加权逐字对齐（含括号结合顺序）
                r_sum = q(a[0] + q(q(b[0] * L06667) + q(c[0] * L03333)))
                g_sum = q(q(b[1] * L03333) + q(q(c[1] * L06667) + q(d[1] + q(q(e[1] * L06667) + q(f[1] * L03333)))))
                b_sum = q(q(e[2] * L03333) + q(q(f[2] * L06667) + g[2]))
                shown = np.array([q(L005 * r_sum), q(g_sum / F(3.0)), q(L005 * b_sum)], dtype=np.float32)
            rgb = shown
            if float(SHINE) > 0.0:
                line = q(min(F(1.0), max(F(0.0), q(F(1.0) + q(edge / LIGHTX)))))
                glow = q(min(F(1.0), max(F(0.0), q(F(1.0) + q(edge / LIGHTZ)))))
                key = q(min(F(1.0), max(F(0.0), q(q(q(F(-0.7071)) * ox) + q(q(F(-0.7071)) * oy)))))
                fill = q(min(F(1.0), max(F(0.0), q(q(L07071 * ox) + q(L07071 * oy)))))
                faced = q(L030 + q(L070 * max(float(key), q(L060 * fill))))
                prof = max(q(line * line), q(L045 * q(glow * glow)))
                lit = q(q(SHINE * q(faced * prof)))
                om = q(F(1.0) - lit)
                rgb = np.array([q(q(rgb[0] * om) + q(F(255.0) * lit)),
                                q(q(rgb[1] * om) + q(F(255.0) * lit)),
                                q(q(rgb[2] * om) + q(F(255.0) * lit))], dtype=np.float32)
            if x == 155 and y == 156:
                print('[ref] post_light=', [round(float(v),4) for v in rgb], ' lit*1e8=', int(round(float(lit)*1e8)), ' faced=', round(float(faced),6), ' prof=', round(float(prof),6))
            omt = q(F(1.0) - TINT)
            rgb = np.array([q(q(rgb[0] * omt) + q(F(255.0) * TINT)),
                            q(q(rgb[1] * omt) + q(F(255.0) * TINT)),
                            q(q(rgb[2] * omt) + q(F(255.0) * TINT))], dtype=np.float32)
            if x == 155 and y == 156:
                print('[ref] post_tint=', [round(float(v),4) for v in rgb])
            alpha = q(min(F(1.0), max(F(0.0), q(L005 - edge))))
            oma = q(F(1.0) - alpha)
            bgl = base[y, x].astype(np.float32)
            fin = [q(q(rgb[k] * alpha) + q(bgl[k] * oma)) for k in range(3)]
            out[y, x] = np.clip((np.array([q(v + L005) for v in fin])).astype(np.int32), 0, 255).astype(np.uint8)
    return out


def main():
    args = sys.argv[1:]
    out = args[0] if len(args) > 0 else "/tmp/render_ref.png"
    shine = float(args[1]) if len(args) > 1 else 0.0
    cx = float(args[2]) if len(args) > 2 else 120.0
    cy = float(args[3]) if len(args) > 3 else 128.0
    size = float(args[4]) if len(args) > 4 else 104.0
    depth = float(args[5]) if len(args) > 5 else 0.55
    bend = float(args[6]) if len(args) > 6 else 1.7
    disp = float(args[7]) if len(args) > 7 else 1.4
    zoom = float(args[8]) if len(args) > 8 else 1.29
    img = render(shine, cx, cy, size, depth, bend, disp, zoom)
    Image.fromarray(img).save(out)
    print(f"{out}（shine={shine} 圆心={cx},{cy} 尺寸={size}）")


if __name__ == "__main__":
    main()
