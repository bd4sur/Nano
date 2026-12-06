#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_app_glyph_icons.py —— 给 infer/app/ 里「没有图标」的灵机 App 程序化生成主菜单图标

与两个参考脚本的分工：
  * tools/gen_app_icons.py —— 图标原本有 PNG 原图时，把不透明像素内嵌进脚本，
    再按统一几何（36x36 / 圆角 9.0 / 边距 0.6 / 4x 超采样）逐像素还原；
  * tools/gen_bird_icon.py —— 没有原图时，用矢量图元（圆、三角、圆角矩形…）
    在同样的几何里现画一张，纯标准库写 PNG。

本脚本沿用后者：为 app/ 下 53 个没有 `icon/<id>.png` 的 App 各画一张同风格图标
（高明度/高饱和的主题色竖向渐变圆角方块 + 单一白色字形，配色基准取自旧图标
 album/animac/bird/dict/... 实测的 S 0.7~0.95、V 0.75~1.0），字形全部由 circle /
ellipse / rect / frame / tri / poly / seg / ring / arc / wave / spiral 等图元组合，
4x 超采样抗锯齿，不依赖 PIL。

    cd infer && python3 tools/gen_app_glyph_icons.py                 # 全部 -> 资源目录
    python3 tools/gen_app_glyph_icons.py /tmp/ic aurora doom xray   # 指定目录 + 子集
    python3 tools/gen_app_glyph_icons.py --list

主菜单的取图约定见 ui_main_menu.c 的 menu_pick_icon()：
    ① s_scheme_app_icon_override[] → ② icon/<id>.png（存在即用）→ ③ icon/default.png
因此本脚本默认直接写业务资源目录 icon/（该目录人工维护、不入 Git），生成后主菜单
即可按 App 的 ;@id= 自动取用。已登记覆盖表（musicbox/nanochat/snake）的 App 不再生成。
"""

import math
import os
import struct
import sys
import zlib

# ---------------------------------------------------------------- 几何参数
# 与 tools/gen_app_icons.py / tools/gen_bird_icon.py 完全一致，勿随意改动。
SIZE = 36
SS = 4                      # 超采样倍数
RADIUS = 9.0                # 圆角矩形半径
MARGIN = 0.6                # 圆角矩形离画布边缘的留白

OUT_DEFAULT = "/home/bd4sur/linglong/icon"
FG = (255, 255, 255)


def hsv(h, s, v):
    """HSV(角度, 0..1, 0..1) -> RGB。配色统一走这里，方便按旧图标的高明度/高饱和
    风格调色（旧图标实测多在 S 0.7~0.95、V 0.75~1.0，而非暗色块）。"""
    h = (h % 360.0) / 60.0
    c = v * s
    x = c * (1.0 - abs(h % 2.0 - 1.0))
    m = v - c
    i = int(h) % 6
    r, g, b = ((c, x, 0), (x, c, 0), (0, c, x),
               (0, x, c), (x, 0, c), (c, 0, x))[i]
    return (int(round((r + m) * 255)),
            int(round((g + m) * 255)),
            int(round((b + m) * 255)))


# ---------------------------------------------------------------- 图元
# 每个图元都是 (x, y) -> bool 的闭包，坐标以 36x36 画布为准（y 向下）。
def rect(x0, y0, x1, y1):
    return lambda x, y: x0 <= x <= x1 and y0 <= y <= y1


def rrect(x0, y0, x1, y1, r, rot=0.0):
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0

    def f(x, y):
        dx, dy = x - cx, y - cy
        if rot:
            c, s = math.cos(-rot), math.sin(-rot)
            dx, dy = dx * c - dy * s, dx * s + dy * c
            x, y = cx + dx, cy + dy
        if x < x0 or x > x1 or y < y0 or y > y1:
            return False
        qx = min(max(x, x0 + r), x1 - r)
        qy = min(max(y, y0 + r), y1 - r)
        ex, ey = x - qx, y - qy
        return ex * ex + ey * ey <= r * r

    return f


def circle(cx, cy, r):
    return lambda x, y: (x - cx) ** 2 + (y - cy) ** 2 <= r * r


def ellipse(cx, cy, rx, ry, rot=0.0):
    def f(x, y):
        dx, dy = x - cx, y - cy
        if rot:
            c, s = math.cos(-rot), math.sin(-rot)
            dx, dy = dx * c - dy * s, dx * s + dy * c
        return (dx / rx) ** 2 + (dy / ry) ** 2 <= 1.0

    return f


def tri(p0, p1, p2):
    def f(x, y):
        def cross(ax, ay, bx, by):
            return (bx - ax) * (y - ay) - (by - ay) * (x - ax)

        d1 = cross(p0[0], p0[1], p1[0], p1[1])
        d2 = cross(p1[0], p1[1], p2[0], p2[1])
        d3 = cross(p2[0], p2[1], p0[0], p0[1])
        return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))

    return f


def poly(pts):
    """任意（可凹）多边形，even-odd 射线法。"""
    def f(x, y):
        inside = False
        j = len(pts) - 1
        for i in range(len(pts)):
            xi, yi = pts[i]
            xj, yj = pts[j]
            if (yi > y) != (yj > y):
                if x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                    inside = not inside
            j = i
        return inside

    return f


def seg(x0, y0, x1, y1, w):
    """宽 w 的圆头线段（胶囊）。"""
    dx, dy = x1 - x0, y1 - y0
    ln2 = dx * dx + dy * dy
    hw = w / 2.0

    def f(x, y):
        if ln2 == 0.0:
            return (x - x0) ** 2 + (y - y0) ** 2 <= hw * hw
        t = ((x - x0) * dx + (y - y0) * dy) / ln2
        t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
        ex, ey = x - (x0 + t * dx), y - (y0 + t * dy)
        return ex * ex + ey * ey <= hw * hw

    return f


def ring(cx, cy, r, w):
    hw = w / 2.0
    return lambda x, y: abs(math.hypot(x - cx, y - cy) - r) <= hw


def ellipse_ring(cx, cy, rx, ry, w, rot=0.0):
    """椭圆轮廓（厚度按短半轴折算，视觉上够均匀）。"""
    hw = w / 2.0
    k = min(rx, ry)

    def f(x, y):
        dx, dy = x - cx, y - cy
        if rot:
            c, s = math.cos(-rot), math.sin(-rot)
            dx, dy = dx * c - dy * s, dx * s + dy * c
        t = math.hypot(dx / rx, dy / ry) - 1.0
        return abs(t) * k <= hw

    return f


def arc(cx, cy, r, w, a0, a1):
    """圆弧（角度制，0° = +x，顺时针为正，与画布 y 向下一致）。"""
    hw = w / 2.0
    span = a1 - a0

    def f(x, y):
        dx, dy = x - cx, y - cy
        d = math.hypot(dx, dy)
        if abs(d - r) > hw:
            return False
        if span >= 360.0:
            return True
        a = (math.degrees(math.atan2(dy, dx)) - a0) % 360.0
        return a <= span

    return f


def frame(x0, y0, x1, y1, w, r=0.0):
    """矩形/圆角矩形边框。"""
    outer = rrect(x0, y0, x1, y1, r)
    inner = rrect(x0 + w, y0 + w, x1 - w, y1 - w, max(0.0, r - w))
    return lambda x, y: outer(x, y) and not inner(x, y)


def wave_v(cx, amp, freq, y0, y1, w, phase=0.0):
    """竖直波浪线：x ≈ cx + amp*sin(freq*y + phase)。"""
    hw = w / 2.0

    def f(x, y):
        return y0 <= y <= y1 and abs(x - (cx + amp * math.sin(freq * y + phase))) <= hw

    return f


def wave_h(cy, amp, freq, x0, x1, w, phase=0.0):
    """水平波浪线：y ≈ cy + amp*sin(freq*x + phase)。"""
    hw = w / 2.0

    def f(x, y):
        return x0 <= x <= x1 and abs(y - (cy + amp * math.sin(freq * x + phase))) <= hw

    return f


def cardioid(cx, cy, a, rot=0.0):
    """心形线 r <= a*(1+cosθ)（尖点在 (cx,cy)，向右鼓出），Mandelbrot 主体轮廓。"""
    def f(x, y):
        dx, dy = x - cx, y - cy
        if rot:
            c, s = math.cos(-rot), math.sin(-rot)
            dx, dy = dx * c - dy * s, dx * s + dy * c
        r = math.hypot(dx, dy)
        th = math.atan2(dy, dx)
        return r <= a * (1.0 + math.cos(th))

    return f


# ---------------------------------------------------------------- 组合图元
def glyph(specs):
    """[("+"/"-", shape), ...] -> 字形判定函数（先并后减，减法只在已有字形内生效）。"""
    def inside(x, y):
        v = False
        for op, shape in specs:
            if op == "+":
                if not v and shape(x, y):
                    v = True
            elif v and shape(x, y):
                v = False
        return v

    return inside


def dots(pts, r):
    return [("+", circle(x, y, r)) for x, y in pts]


def helix(cx1, cx2, amp, freq, y0, y1, w, rung_step):
    """DNA 双螺旋：两条反相正弦柱 + 横向碱基对。"""
    out = [("+", wave_v(cx1, amp, freq, y0, y1, w)),
           ("+", wave_v(cx2, amp, freq, y0, y1, w, math.pi))]
    y = y0 + 1.5
    while y <= y1 - 1.0:
        x1 = cx1 + amp * math.sin(freq * y)
        x2 = cx2 + amp * math.sin(freq * y + math.pi)
        out.append(("+", seg(x1, y, x2, y, 1.0)))
        y += rung_step
    return out


def spiral(cx, cy, r0, r1, turns, w, ccw=False, steps=40):
    """阿基米德螺线，用短胶囊逐段拼。"""
    out = []
    n = steps
    prev = None
    for i in range(n + 1):
        t = turns * 2.0 * math.pi * i / n
        r = r0 + (r1 - r0) * i / n
        a = -t if ccw else t
        p = (cx + r * math.cos(a), cy + r * math.sin(a))
        if prev is not None:
            out.append(("+", seg(prev[0], prev[1], p[0], p[1], w)))
        prev = p
    return out


def rays(cx, cy, r0, r1, w, angles):
    return [("+", seg(cx + r0 * math.cos(math.radians(a)),
                      cy + r0 * math.sin(math.radians(a)),
                      cx + r1 * math.cos(math.radians(a)),
                      cy + r1 * math.sin(math.radians(a)), w))
            for a in angles]


# ---------------------------------------------------------------- 各 App 图标
# id -> (渐变顶色, 渐变底色, 字形 specs)
# 配色参照旧图标（album/animac/bird/dict/... 实测 S 0.7~0.95、V 0.75~1.0，亮而不灰）：
# 每个 App 取一个主题色相，顶浅底深做竖向渐变；黄/金一类压到橙琥珀色，保证白色字形可读。
ICONS = {
    "airport": (hsv(204, 0.80, 0.98), hsv(224, 0.92, 0.78), [
        # 机场调度：深色跑道上一条虚线 + 一架朝右上方的飞机
        ("+", seg(4.2, 31.2, 31.6, 24.6, 1.5)),
        ("-", seg(8.4, 30.2, 31.2, 24.0, 1.1)),
        ("+", seg(9.0, 30.0, 12.0, 29.2, 1.1)),
        ("+", tri((29.6, 5.6), (13.4, 13.8), (19.6, 19.6))),
        ("+", seg(16.2, 15.4, 22.6, 21.8, 2.2)),
    ]),

    "angrybirds": (hsv(6, 0.86, 1.0), hsv(354, 0.92, 0.80), [
        # 白色小鸟剪影：圆身 + 挖空的眼睛（各点一颗白瞳）+ 怒眉 + 喙 + 尾羽
        ("+", circle(19, 20, 10)),
        ("-", ellipse(14.5, 16.5, 2.6, 3.0)),
        ("-", ellipse(23.5, 16.5, 2.6, 3.0)),
        ("+", circle(14.5, 17.2, 1.0)),
        ("+", circle(23.5, 17.2, 1.0)),
        ("-", seg(9.5, 10.0, 17.0, 13.0, 1.6)),
        ("-", seg(28.5, 10.0, 21.0, 13.0, 1.6)),
        ("+", tri((24.0, 21.5), (32.5, 24.5), (24.0, 27.5))),
        ("+", tri((10.0, 26.0), (4.6, 22.0), (6.2, 30.0))),
    ]),

    "aurora": (hsv(160, 0.72, 0.96), hsv(196, 0.85, 0.8), [
        ("+", wave_v(10.5, 2.5, 0.50, 6.0, 30.0, 2.6, 0.0)),
        ("+", wave_v(18.0, 2.2, 0.50, 6.0, 30.0, 2.2, 0.9)),
        ("+", wave_v(25.5, 2.6, 0.50, 6.0, 30.0, 2.6, 1.8)),
    ] + dots([(8, 9), (29, 13), (27, 27)], 1.0)),

    "badapple": (hsv(352, 0.92, 1.0), hsv(340, 0.95, 0.82), [
        ("+", circle(14.5, 21.5, 8.0)),
        ("+", circle(21.5, 21.5, 8.0)),
        ("-", circle(18.0, 12.0, 4.2)),
        ("+", seg(18.0, 12.0, 20.2, 5.0, 1.8)),
        ("+", ellipse(23.5, 7.0, 3.8, 1.7, -0.6)),
        ("-", circle(31.5, 17.0, 3.4)),
        ("-", circle(30.0, 23.5, 3.0)),
    ]),

    # 灵机跑分：仪表盘（240° 表盘弧 + 指针 + 轴心 + 三根刻度）——"测速/打分"的通用记号
    "benchmark": (hsv(45, 0.88, 1.0), hsv(16, 0.92, 0.92), [
        ("+", arc(18.0, 20.0, 10.6, 2.4, 150.0, 390.0)),
        ("+", seg(18.0, 20.0, 24.6, 12.4, 1.8)),
        ("+", circle(18.0, 20.0, 2.3)),
        ("+", seg(8.2, 16.6, 9.6, 17.5, 0.9)),
        ("+", seg(18.0, 7.6, 18.0, 9.3, 0.9)),
        ("+", seg(27.8, 16.6, 26.4, 17.5, 0.9)),
    ]),

    "calculator": (hsv(214, 0.85, 1.0), hsv(232, 0.88, 0.82), [
        ("+", frame(6, 4, 30, 32, 2.0, 2.0)),
        ("+", rect(9, 7.5, 27, 13.5)),
        ("-", rect(11, 9.3, 25, 10.3)),
    ] + dots([(11.5, 18.5), (18, 18.5), (24.5, 18.5),
              (11.5, 23.5), (18, 23.5), (24.5, 23.5),
              (11.5, 28.5), (18, 28.5), (24.5, 28.5)], 1.6)),

    "calendar": (hsv(342, 0.85, 1.0), hsv(330, 0.88, 0.84), [
        ("+", frame(5, 7, 31, 32, 2.0, 2.0)),
        ("+", rect(5, 7, 31, 13)),
        ("+", seg(12, 4, 12, 10, 1.8)),
        ("+", seg(24, 4, 24, 10, 1.8)),
    ] + dots([(10, 18), (15, 18), (20, 18), (25, 18),
              (10, 23), (15, 23), (20, 23), (25, 23),
              (10, 28), (15, 28)], 1.3)),

    "callcc": (hsv(202, 0.88, 1.0), hsv(224, 0.9, 0.82), [
        ("+", circle(10.5, 27.5, 2.0)),
        ("+", seg(10.5, 27.5, 10.5, 17.5, 2.2)),
        ("+", circle(10.5, 17.5, 2.2)),
        ("+", seg(10.5, 17.5, 17.0, 10.0, 2.2)),
        ("+", seg(17.0, 10.0, 24.0, 10.0, 2.2)),
        ("+", tri((23.5, 6.5), (30.5, 10.0), (23.5, 13.5))),
        ("+", seg(10.5, 17.5, 17.0, 24.5, 2.2)),
        ("+", seg(17.0, 24.5, 24.0, 24.5, 2.2)),
        ("+", tri((23.5, 21.0), (30.5, 24.5), (23.5, 28.0))),
    ]),

    "chronoglow": (hsv(268, 0.75, 1.0), hsv(300, 0.85, 0.84), [
        ("+", ring(18, 19, 10.0, 2.2)),
        ("+", seg(18, 19, 18, 12.5, 2.0)),
        ("+", seg(18, 19, 23.0, 22.0, 1.8)),
        ("+", circle(18, 19, 1.5)),
    ] + [("+", seg(18 + 12.2 * math.cos(math.radians(a)),
                  19 + 12.2 * math.sin(math.radians(a)),
                  18 + 14.0 * math.cos(math.radians(a)),
                  19 + 14.0 * math.sin(math.radians(a)), 1.3))
         for a in (45, 135, 225, 315)]),

    "cnn": (hsv(22, 0.95, 1.0), hsv(330, 0.8, 0.82), [
        ("+", seg(x1, y1, x2, y2, 0.55))
        for x1 in (10, 18) for y1 in (10, 18, 26)
        for x2 in (x1 + 8,) for y2 in (10, 18, 26)
    ] + dots([(x, y) for x in (10, 18, 26) for y in (10, 18, 26)], 2.3)),

    "danmaku": (hsv(188, 0.72, 1.0), hsv(216, 0.9, 0.78), [
        ("+", tri((18, 23), (9, 32), (27, 32))),
        ("-", tri((18, 27.5), (15, 32), (21, 32))),
        ("+", seg(18, 24.5, 18, 28.0, 1.2)),
    ] + dots([(8.5, 8.5), (18, 5.5), (27.5, 9), (13, 14.5), (23, 14.5)], 1.7)
      + dots([(18, 11), (7, 16), (29, 17)], 0.9)),

    "doom": (hsv(4, 0.95, 1.0), hsv(348, 0.92, 0.78), [
        # 恶魔头：圆颅 + 两只犄角 + 怒目 + 獠牙（DOOM 的招牌意象）
        ("+", circle(18, 19, 9.5)),
        ("+", tri((10.5, 12), (3, 6.5), (15.5, 9))),
        ("+", tri((25.5, 12), (33, 6.5), (20.5, 9))),
        ("-", poly([(11.5, 15), (17, 13.5), (17, 15.5), (11.5, 17.5)])),
        ("-", poly([(24.5, 15), (19, 13.5), (19, 15.5), (24.5, 17.5)])),
        ("-", poly([(12, 24), (24, 24), (23, 27), (21, 25.5),
                    (19, 28), (17, 25.5), (15, 28), (13, 27)])),
        ("+", tri((13, 24), (15, 24), (14, 27.5))),
        ("+", tri((21, 24), (23, 24), (22, 27.5))),
    ]),

    "globe": (hsv(205, 0.9, 1.0), hsv(224, 0.92, 0.78), [
        ("+", ring(18, 18, 10.8, 2.6)),
        ("+", poly([(13, 14), (16.5, 12.5), (18.5, 15.5), (15.5, 19), (12, 18)])),
        ("+", poly([(20, 20), (24, 19), (25.5, 23), (21.5, 26), (19, 23)])),
    ] + [("+", seg(18 + 12.4 * math.cos(math.radians(a)),
                   18 + 12.4 * math.sin(math.radians(a)),
                   18 + 14.2 * math.cos(math.radians(a)),
                   18 + 14.2 * math.sin(math.radians(a)), 1.4))
         for a in (45, 135, 225, 315)]
      + dots([(5.5, 7.5), (30.5, 9.5), (29.5, 30)], 1.0)),

    "emergence": (hsv(122, 0.72, 0.96), hsv(142, 0.85, 0.78), [
        ("+", rrect(7.2 + 5.6 * ix, 7.2 + 5.6 * iy,
                    11.4 + 5.6 * ix, 11.4 + 5.6 * iy, 0.9))
        for ix, iy in ((0, 0), (2, 0), (1, 1), (3, 1),
                       (0, 2), (2, 2), (1, 3), (3, 3))
    ]),

    "ephemeris": (hsv(248, 0.82, 1.0), hsv(268, 0.88, 0.8), [
        ("+", circle(18, 19, 3.4)),
        ("+", ellipse_ring(18, 19, 12, 5.0, 1.3, -0.5)),
        ("+", circle(28, 16.5, 2.0)),
    ] + dots([(6.5, 7), (31, 8.5), (7, 30), (24, 31)], 0.9)),

    "evolution": (hsv(164, 0.78, 0.96), hsv(184, 0.88, 0.78),
                  helix(13.0, 23.0, 3.0, 0.5, 6.0, 30.0, 1.8, 4.0)),

    "fallingsand": (hsv(42, 0.85, 0.98), hsv(28, 0.9, 0.8), [
        ("+", tri((8, 6), (28, 6), (18, 18))),
        ("-", tri((11, 7.8), (25, 7.8), (18, 16.2))),
        ("+", tri((8, 30), (28, 30), (18, 18))),
        ("-", tri((11, 28.2), (25, 28.2), (18, 19.8))),
        ("+", rect(16.5, 16.2, 19.5, 19.8)),
    ] + dots([(16, 24.5), (20, 26.5), (18, 28.5), (21.5, 23.5)], 1.0)
      + dots([(18, 20.5), (16.8, 22.0)], 0.75)),

    "filemgr": (hsv(34, 0.88, 1.0), hsv(22, 0.9, 0.82), [
        ("+", rrect(6, 12, 30, 30, 2.5)),
        ("+", poly([(6, 13), (6, 8), (15, 8), (18, 13)])),
        ("-", rect(10, 17.5, 26, 18.6)),
        ("-", rect(10, 22, 22, 23.1)),
        ("-", rect(10, 26.5, 24, 27.6)),
    ]),

    "flappy": (hsv(196, 0.72, 1.0), hsv(214, 0.88, 0.82), [
        ("+", rect(9, 13, 21, 22)),
        ("+", rect(17, 9, 26, 18)),
        ("+", rect(6, 14, 9, 18)),
        ("+", rect(7, 16, 15, 20)),
        ("+", rect(26, 13, 31, 16.5)),
        ("-", rect(21.5, 11.5, 23.8, 14)),
        ("+", rect(26, 24, 31, 31)),
        ("+", rect(24, 24, 32.5, 26.8)),
    ]),

    "flip": (hsv(184, 0.72, 1.0), hsv(204, 0.88, 0.82), [
        ("+", ellipse(16, 23, 8.0, 5.5, -0.18)),
        ("+", circle(24, 14, 4.6)),
        ("+", tri((27, 12.5), (33, 14.5), (27, 17))),
        ("+", tri((6.5, 18.5), (10.5, 21), (8.0, 26.5))),
        ("-", circle(25.3, 12.8, 1.0)),
    ]),

    "fourierink": (hsv(38, 0.9, 1.0), hsv(15, 0.9, 0.92), [
        # 傅里叶笔迹：大本轮（圆）+ 内切小本轮 + 指向笔尖的半径矢量 + 笔尖扫出的波形
        ("+", ring(13.0, 13.5, 7.2, 1.4)),
        ("+", ring(19.0, 17.5, 3.4, 1.1)),
        ("+", seg(13.0, 13.5, 21.6, 18.6, 1.2)),
        ("+", circle(21.6, 18.6, 1.7)),
        ("+", wave_h(26.6, 1.9, 0.42, 4.5, 31.5, 1.5)),
    ]),

    "forkqueue": (hsv(220, 0.72, 0.96), hsv(240, 0.82, 0.78), [
        ("+", seg(18, 25.5, 18, 17.0, 2.0)),
        ("+", circle(18, 16, 2.0)),
        ("+", seg(18, 16, 10, 9, 2.0)),
        ("+", seg(18, 16, 26, 9, 2.0)),
    ] + dots([(9, 8), (27, 8)], 2.2)
      + [("+", rrect(x, 26, x + 7, 32, 1.2)) for x in (5, 14, 23)]),

    "frcnn": (hsv(316, 0.78, 1.0), hsv(334, 0.88, 0.82), [
        ("+", ring(15, 15, 8, 2.4)),
        ("+", seg(21, 21, 29, 29, 3.0)),
        ("+", frame(10.5, 10.5, 19.5, 19.5, 1.2, 0.8)),
        ("+", rect(13.5, 13.5, 16.5, 16.5)),
    ]),

    "g2048": (hsv(28, 0.9, 1.0), hsv(14, 0.92, 0.82), [
        ("+", rrect(7, 7, 21.5, 13.5, 1.4)),
        ("+", rrect(23, 7, 29.5, 13.5, 1.4)),
        ("+", rrect(7, 15, 13.5, 21.5, 1.4)),
        ("+", rrect(15, 15, 29.5, 21.5, 1.4)),
        ("+", rrect(7, 23, 13.5, 29.5, 1.4)),
        ("+", rrect(15, 23, 21.5, 29.5, 1.4)),
        ("+", rrect(23, 23, 29.5, 29.5, 1.4)),
    ]),

    "goedel": (hsv(274, 0.78, 1.0), hsv(252, 0.88, 0.8),
               spiral(18, 18.5, 1.6, 9.2, 2.0, 2.0) + [("+", circle(18, 18.5, 1.2))]),

    "goldminer": (hsv(44, 0.82, 0.98), hsv(34, 0.88, 0.8), [
        # 十字镐 + 金块（镐头是上方弧形，柄斜向左下）
        ("+", seg(9, 30, 23, 11, 2.6)),
        ("+", arc(23, 10, 8, 2.4, 190, 350)),
        ("+", poly([(25, 26), (29, 24), (32, 27), (30, 31), (26, 30.5)])),
        ("+", poly([(19, 29.5), (21.5, 28), (24, 29.5), (23, 32), (20, 32)])),
    ] + dots([(11, 24), (28, 21)], 0.85)),

    "gomoku": (hsv(46, 0.7, 0.94), hsv(34, 0.78, 0.78), [
        ("+", frame(4, 4, 32, 32, 2.0, 1.5)),
    ] + [("+", seg(v, 6, v, 30, 0.8)) for v in (12, 18, 24)]
      + [("+", seg(6, h, 30, h, 0.8)) for h in (12, 18, 24)]
      + dots([(12, 18), (18, 12), (24, 18), (18, 24)], 2.4)
      + [("+", ring(18, 18, 2.4, 1.1))]),

    "hwr": (hsv(212, 0.85, 1.0), hsv(226, 0.88, 0.82), [
        ("+", frame(5, 4, 31, 32, 1.8, 2.0)),
        ("+", seg(9, 9, 20, 9, 1.2)),
        ("+", seg(9, 13.5, 16, 13.5, 1.2)),
        ("+", seg(9, 29, 22.5, 14, 3.0)),
        ("+", tri((22.5, 14), (27, 9.5), (25, 15.8))),
    ]),

    "hwr2": (hsv(196, 0.85, 1.0), hsv(214, 0.88, 0.8), [
        ("+", frame(5, 5, 31, 31, 1.6, 1.5)),
        ("+", seg(18, 7, 18, 15.5, 1.1)),
        ("+", seg(18, 20.5, 18, 29, 1.1)),
        ("+", seg(7, 18, 15.5, 18, 1.1)),
        ("+", seg(20.5, 18, 29, 18, 1.1)),
        ("+", seg(8.5, 28.5, 19.5, 17.5, 2.8)),
        ("+", tri((19.5, 17.5), (23.5, 13.5), (21, 20))),
    ]),

    "llm": (hsv(150, 0.78, 0.96), hsv(166, 0.88, 0.78), [
        # 鹦鹉：圆头 + 两根冠羽 + 钩喙 + 身体尾羽
        ("+", circle(17, 15, 7.2)),
        ("+", seg(13.5, 9, 8.5, 6.5, 2.2)),
        ("+", seg(18, 8, 14, 3.5, 2.2)),
        ("+", poly([(23, 12), (31, 15), (26.5, 18.5), (23, 17.5)])),
        ("+", tri((26.5, 18.5), (28.5, 21.5), (24.5, 19))),
        ("-", circle(14, 13, 1.5)),
        ("+", ellipse(16, 27, 7, 5)),
        ("+", tri((10, 30), (4.5, 31), (11, 25.5))),
    ]),

    "mandelbrot": (hsv(280, 0.78, 1.0), hsv(300, 0.88, 0.82), [
        ("+", cardioid(15, 18, 6.8)),
        ("+", circle(9.5, 18, 3.5)),
        ("+", circle(5.5, 18, 1.7)),
        ("+", circle(26, 27, 1.3)),
        ("+", ring(26, 27, 2.6, 0.7)),
    ]),

    "markdown": (hsv(216, 0.82, 0.96), hsv(236, 0.88, 0.78), [
        ("+", frame(7, 3, 29, 33, 2.0, 2.0)),
        ("+", seg(11, 8, 20, 8, 1.0)),
        ("+", seg(11, 25, 11, 16, 1.8)),
        ("+", seg(11, 16, 15.5, 22, 1.8)),
        ("+", seg(15.5, 22, 20, 16, 1.8)),
        ("+", seg(20, 16, 20, 25, 1.8)),
        ("+", seg(24.5, 15, 24.5, 23, 1.6)),
        ("+", tri((22, 22), (27, 22), (24.5, 27))),
    ]),

    "mathjax": (hsv(256, 0.78, 1.0), hsv(276, 0.88, 0.82), [
        ("+", seg(25, 8, 11, 8, 2.6)),
        ("+", seg(11, 8, 19, 18, 2.6)),
        ("+", seg(19, 18, 11, 28, 2.6)),
        ("+", seg(11, 28, 26, 28, 2.6)),
    ] + dots([(28.5, 11.5)], 1.3)),

    "maze3d": (hsv(226, 0.72, 0.96), hsv(246, 0.82, 0.78), [
        ("+", frame(4, 7, 32, 31, 2.2, 2.0)),
        ("+", frame(10, 12, 26, 26, 1.4, 1.0)),
        ("+", frame(15, 16, 21, 22, 1.0, 0.8)),
        ("-", rect(17, 6.8, 20, 9.4)),
        ("-", rect(15, 26, 18, 28.4)),
        ("-", rect(21, 16, 23.2, 18.5)),
    ]),

    "mlp": (hsv(190, 0.78, 0.96), hsv(210, 0.88, 0.78), [
        ("+", seg(x1, y1, x2, y2, 0.55))
        for (x1, ys1), (x2, ys2) in (((9, (13, 23)), (18, (8, 18, 28))),
                                      ((18, (8, 18, 28)), (27, (13, 23))))
        for y1 in ys1 for y2 in ys2
    ] + dots([(9, 13), (9, 23), (18, 8), (18, 18), (18, 28), (27, 13), (27, 23)], 2.2)),

    "notepad": (hsv(38, 0.85, 0.98), hsv(24, 0.9, 0.82), [
        ("+", frame(6, 4, 30, 32, 2.0, 2.0)),
        ("+", seg(10, 12, 24, 12, 1.2)),
        ("+", seg(10, 17, 24, 17, 1.2)),
        ("+", seg(10, 22, 20, 22, 1.2)),
        ("+", seg(21, 31, 30.5, 21.5, 3.0)),
        ("+", tri((30.5, 21.5), (34, 17.5), (32.5, 23))),
    ]),

    "pathtracer": (hsv(220, 0.82, 0.96), hsv(248, 0.88, 0.72), [
        ("+", circle(22, 23, 6.5)),
        ("+", seg(5, 5, 17, 18, 1.2)),
        ("+", seg(24, 16.5, 31, 10, 1.2)),
        ("+", seg(23, 16.5, 30, 22, 1.0)),
        ("+", seg(4, 31, 32, 31, 1.2)),
        ("+", circle(5, 5, 1.8)),
    ] + dots([(28, 7), (33, 19)], 0.9)),

    "pinball": (hsv(300, 0.82, 1.0), hsv(276, 0.88, 0.82), [
        ("+", circle(12, 9, 3.0)),
        ("+", seg(11, 27, 23, 23, 3.6)),
        ("+", circle(10.5, 27.5, 2.0)),
        ("+", ring(27, 13, 4.2, 1.8)),
        ("+", ring(30, 25, 3.0, 1.6)),
        ("+", seg(5, 20, 9, 24, 1.6)),
    ]),

    "qrcode": (hsv(174, 0.78, 0.96), hsv(194, 0.88, 0.78), [
        ("+", frame(6, 6, 14, 14, 1.8)),
        ("+", rect(9, 9, 11, 11)),
        ("+", frame(22, 6, 30, 14, 1.8)),
        ("+", rect(25, 9, 27, 11)),
        ("+", frame(6, 22, 14, 30, 1.8)),
        ("+", rect(9, 25, 11, 27)),
    ] + [("+", rect(x, y, x + 2, y + 2)) for x, y in (
        (17, 6), (20, 10.5), (17, 15), (23, 18), (27, 17),
        (17, 22), (20, 27), (24, 24), (27, 28), (16, 28))]),

    "raster3d": (hsv(210, 0.82, 1.0), hsv(230, 0.88, 0.8), [
        ("+", frame(7, 15, 21, 29, 1.6, 1.2)),
        ("+", frame(15, 7, 29, 21, 1.6, 1.2)),
        ("+", seg(7, 15, 15, 7, 1.6)),
        ("+", seg(21, 15, 29, 7, 1.6)),
        ("+", seg(7, 29, 15, 21, 1.6)),
        ("+", seg(21, 29, 29, 21, 1.6)),
    ]),

    "recorder": (hsv(352, 0.82, 1.0), hsv(336, 0.88, 0.82), [
        ("+", rrect(14, 4, 24, 19, 5.0)),
        ("-", rect(16, 8, 22, 8.9)),
        ("-", rect(16, 11, 22, 11.9)),
        ("-", rect(16, 14, 22, 14.9)),
        ("+", arc(19, 19, 7, 1.6, 10, 170)),
        ("+", seg(19, 26, 19, 31, 1.8)),
        ("+", seg(13, 31, 25, 31, 1.8)),
    ]),

    "remotechat": (hsv(206, 0.82, 1.0), hsv(190, 0.88, 0.8), [
        ("+", rrect(4, 6, 22, 17, 3.0)),
        ("+", poly([(8, 16), (7, 22), (13, 17)])),
        ("+", rrect(14, 20, 32, 30, 3.0)),
        ("+", poly([(25, 29), (26, 34), (20, 30)])),
        ("-", circle(9, 11.5, 1.2)),
        ("-", circle(13, 11.5, 1.2)),
        ("-", circle(17, 11.5, 1.2)),
        ("-", circle(19, 25, 1.2)),
        ("-", circle(23, 25, 1.2)),
        ("-", circle(27, 25, 1.2)),
    ]),

    "ripple": (hsv(200, 0.88, 1.0), hsv(220, 0.9, 0.78), [
        ("+", circle(18, 18, 2.4)),
        ("+", ring(18, 18, 6.5, 1.5)),
        ("+", ring(18, 18, 10.5, 1.5)),
        ("+", ring(18, 18, 13.5, 1.3)),
    ]),

    "sdfprog": (hsv(270, 0.82, 1.0), hsv(290, 0.88, 0.82), [
        ("+", circle(13, 15, 7)),
        ("+", rrect(16, 16, 30, 30, 3.0)),
        ("-", circle(18.5, 18.5, 2.2)),
        ("+", ring(13, 15, 9.2, 0.9)),
        ("+", frame(15.4, 15.4, 30.6, 30.6, 0.9, 2.4)),
    ]),

    "sky": (hsv(202, 0.72, 1.0), hsv(188, 0.82, 0.88), [
        ("+", circle(25, 10, 4.2)),
        ("+", poly([(4, 31), (12, 21), (18, 28), (24, 20), (32, 31)])),
    ] + rays(25, 10, 6.0, 8.5, 1.3, (-120, -80, -40, 0, 40))),

    "sky2": (hsv(244, 0.78, 1.0), hsv(264, 0.88, 0.8), [
        ("+", circle(18, 19, 8)),
        ("+", ellipse_ring(18, 19, 14, 4.5, 1.6, -0.3)),
        ("+", arc(18, 19, 10.5, 1.2, 190, 330)),
    ] + dots([(29, 7)], 1.8)),

    "sky3": (hsv(24, 0.88, 1.0), hsv(340, 0.82, 0.86), [
        ("+", circle(25, 10, 4.0)),
        ("+", rrect(4, 18, 22, 24, 3.0)),
        ("+", circle(8, 17, 2.6)),
        ("+", circle(14, 16, 3.2)),
        ("+", circle(19, 18, 2.4)),
        ("+", rrect(14, 28, 30, 32, 2.0)),
        ("+", circle(18, 27, 2.0)),
        ("+", circle(24, 27, 2.4)),
    ]),

    "svm": (hsv(34, 0.88, 0.98), hsv(16, 0.9, 0.82), [
        ("+", seg(6, 17, 31, 8, 1.8)),
        ("+", seg(7.5, 16.2, 29.5, 8.5, 0.8)),
        ("+", seg(5.5, 18.6, 28.5, 10.8, 0.8)),
    ] + dots([(9, 25), (13, 27), (11, 21), (15, 23), (8, 20)], 1.7)
      + dots([(22, 12), (26, 10), (24, 16), (28, 14), (21, 8)], 1.7)),

    "tetris": (hsv(212, 0.88, 1.0), hsv(232, 0.9, 0.82),
               [("+", rrect(x + 0.45, y + 0.45, x + 6.45, y + 6.45, 0.8))
                for x, y in ((9, 6), (16, 6), (23, 6), (16, 13),
                             (9, 20), (16, 20), (23, 20),
                             (9, 27), (16, 27))]),

    "touchgravity": (hsv(262, 0.78, 1.0), hsv(282, 0.88, 0.82), [
        ("+", circle(18, 21, 6)),
        ("+", ellipse_ring(18, 21, 13, 5.5, 1.2, -0.35)),
    ] + dots([(6, 17), (29, 14)], 2.1)),

    "turtle": (hsv(140, 0.72, 0.96), hsv(160, 0.85, 0.76), [
        ("+", ellipse(17, 21, 9, 6.5)),
        ("+", circle(28, 17, 3.4)),
        ("-", circle(29, 16, 0.9)),
        ("+", ellipse(11, 28, 2.2, 1.6)),
        ("+", ellipse(18, 28.5, 2.2, 1.6)),
        ("+", ellipse(24, 28, 2.0, 1.5)),
        ("+", tri((7, 20), (3, 18), (7, 23))),
        ("-", ring(17, 21, 4.0, 1.2)),
        ("-", circle(17, 21, 1.0)),
    ]),

    "vcodec": (hsv(18, 0.92, 1.0), hsv(352, 0.88, 0.84), [
        ("+", frame(5, 7, 31, 29, 2.0, 2.0)),
    ] + [("+", rect(x, 8.3, x + 2, 10.3)) for x in (8, 13, 18, 23, 28)]
      + [("+", rect(x, 25.7, x + 2, 27.7)) for x in (8, 13, 18, 23, 28)]
      + [("+", tri((15, 12), (26, 18), (15, 24)))]),

    "verlet": (hsv(170, 0.78, 0.96), hsv(190, 0.88, 0.78), [
        ("+", circle(9, 7, 1.8)),
        ("+", seg(9, 7, 10, 14, 1.4)),
        ("+", seg(10, 14, 15, 21, 1.4)),
        ("+", seg(15, 21, 22, 26, 1.4)),
    ] + dots([(10, 14), (15, 21), (22, 26)], 2.2)
      + dots([(26, 17), (28, 11)], 0.8)),

    "vortex": (hsv(190, 0.82, 0.98), hsv(212, 0.88, 0.78),
               [("+", seg(x, y, x + 3, y, 1.2)) for x, y in ((3, 9), (3, 19), (3, 25))]
               + spiral(11, 14, 1.5, 6.0, 1.75, 1.8)
               + spiral(25, 24, 1.5, 6.0, 1.75, 1.8, ccw=True)),

    "waterpool": (hsv(204, 0.88, 1.0), hsv(220, 0.9, 0.8), [
        ("+", circle(18, 9.5, 3.3)),
        ("+", tri((18, 2.8), (14.7, 9.5), (21.3, 9.5))),
        ("+", ring(18, 23, 3.5, 1.3)),
        ("+", ring(18, 23, 7.0, 1.3)),
        ("+", ring(18, 23, 10.0, 1.2)),
    ]),

    "waterpool_raster": (hsv(180, 0.82, 0.98), hsv(200, 0.88, 0.8),
                         [("+", wave_h(8, 1.8, 0.7, 4, 32, 1.8)),
                          ("+", wave_h(14, 1.8, 0.7, 4, 32, 1.8, math.pi)),
                          ("+", wave_h(20, 1.8, 0.7, 4, 32, 1.8)),
                          ("+", wave_h(26, 1.8, 0.7, 4, 32, 1.8, math.pi))]
                         + dots([(8, 31), (18, 31), (28, 31)], 1.2)),

    "xray": (hsv(150, 0.72, 0.96), hsv(170, 0.85, 0.76), [
        ("+", frame(4, 5, 32, 25, 2.0, 2.0)),
        ("+", seg(18, 25, 18, 29, 2.0)),
        ("+", seg(12, 31, 24, 31, 1.8)),
        ("+", seg(7, 17, 11, 17, 1.4)),
        ("+", seg(11, 17, 14, 10, 1.4)),
        ("+", seg(14, 10, 18, 22, 1.4)),
        ("+", seg(18, 22, 21, 15, 1.4)),
        ("+", seg(21, 15, 24, 17, 1.4)),
        ("+", seg(24, 17, 29, 17, 1.4)),
    ]),
}


# ---------------------------------------------------------------- 渲染 / 写盘
def rrect_cov(x, y, x0, y0, x1, y1, r):
    """点 (x,y) 是否落在圆角矩形内（与两个参考脚本同一判定）。"""
    if x < x0 or x > x1 or y < y0 or y > y1:
        return False
    cx = min(max(x, x0 + r), x1 - r)
    cy = min(max(y, y0 + r), y1 - r)
    dx, dy = x - cx, y - cy
    return dx * dx + dy * dy <= r * r


def render(name):
    top, bot, specs = ICONS[name]
    inside = glyph(specs)
    inv = 1.0 / (SS * SS)
    out = []
    for py in range(SIZE):
        line = []
        for px in range(SIZE):
            bg_hit = 0
            fg_hit = 0
            for sy in range(SS):
                for sx in range(SS):
                    x = px + (sx + 0.5) / SS
                    y = py + (sy + 0.5) / SS
                    if not rrect_cov(x, y, MARGIN, MARGIN, SIZE - MARGIN, SIZE - MARGIN, RADIUS):
                        continue
                    bg_hit += 1
                    if inside(x, y):
                        fg_hit += 1
            if bg_hit == 0:
                line.append((0, 0, 0, 0))
                continue
            t = py / (SIZE - 1.0)
            base = [int(top[i] + (bot[i] - top[i]) * t) for i in range(3)]
            k = fg_hit / float(bg_hit)
            col = [int(base[i] + (FG[i] - base[i]) * k) for i in range(3)]
            line.append((col[0], col[1], col[2], int(round(255 * bg_hit * inv))))
        out.append(line)
    return out


def chunk(tag, body):
    return (struct.pack(">I", len(body)) + tag + body
            + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF))


def png_bytes(pix):
    raw = b"".join(b"\x00" + b"".join(bytes(p) for p in row) for row in pix)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", SIZE, SIZE, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


def write_icon(name, outdir):
    data = png_bytes(render(name))
    path = os.path.join(outdir, name + ".png")
    with open(path, "wb") as f:
        f.write(data)
    return path, len(data)


def main(argv):
    args = argv[1:]
    if "--help" in args or "-h" in args:
        print(__doc__.strip())
        return 0
    if "--list" in args:
        print("\n".join(sorted(ICONS)))
        return 0
    if args and args[0] in ICONS:
        outdir, names = OUT_DEFAULT, args
    else:
        outdir = args[0] if args else OUT_DEFAULT
        names = args[1:]
    if not names:
        names = sorted(ICONS)
    unknown = [n for n in names if n not in ICONS]
    if unknown:
        sys.stderr.write("未知图标：%s\n可选：%s\n"
                         % (", ".join(unknown), ", ".join(sorted(ICONS))))
        return 2
    os.makedirs(outdir, exist_ok=True)
    for name in names:
        path, n = write_icon(name, outdir)
        print("已写入 %s（%d 字节）" % (path, n))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
