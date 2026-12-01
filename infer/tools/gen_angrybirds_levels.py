#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gen_angrybirds_levels.py —— 愤怒的小鸟关卡几何生成/校验器

坐标约定：y 向下；地面顶 = 206。每块用 **底边**（bottom）指定，脚本换算成中心坐标，
这样"叠在谁上面"一眼能看出来。生成同时做三项校验：

  ① 互不重叠（轴对齐矩形；猪按 18x18 包围盒算）
  ② 每块/每只猪都有支撑（底边贴地，或与下方某块顶边重合且横向搭接 ≥4px）
  ③ 全部落在可玩区 x∈[100,316]、y≥56（HUD 下方）

    cd infer && python3 tools/gen_angrybirds_levels.py
    # → 打印校验报告 + 可直接粘贴进 app/angrybirds.scm 的 LV_BLOCKS/LV_PIGS/LV_BIRDS

改动关卡的正确姿势：改本文件里的 LEVELS，跑一遍，把输出的三张表粘进 App；
有重叠/悬空会直接报错，不会生成。可玩性用 tools/play_angrybirds.py 实测。
"""


GY = 206.0          # 地面顶
WOOD, STONE, GLASS = 0, 1, 5
R_PIG = 9.0

# 每条：(x, bottom, hx, hy, 材质)
LEVELS = []

# ---------------------------------------------------------------- 第 1 关：小屋
# 石柱两根 + 木平台 + 木柱两根 + 石屋顶；三只猪（地面、平台、屋顶）
LEVELS.append(dict(
    name='小屋',
    birds=[0, 0, 1],
    blocks=[
        (204, GY, 7, 22, WOOD),       # 木柱 14x44，顶 162（入门关：一撞就断）
        (262, GY, 7, 22, WOOD),
        (233, 162, 38, 5, WOOD),      # 木平台 76x10，顶 152
        (212, 152, 6, 20, WOOD),      # 木柱 12x40，顶 112
        (254, 152, 6, 20, WOOD),
        (233, 112, 32, 5, STONE),     # 石屋顶 64x10，顶 102
    ],
    pigs=[(233, GY), (233, 152), (233, 102)],
))

# ---------------------------------------------------------------- 第 2 关：双峰
# 三根石柱撑两块木梁，梁上有两颗露头猪、梁下两间地面猪舍（4 猪）
LEVELS.append(dict(
    name='双峰',
    birds=[0, 0, 1, 3],
    blocks=[
        (186, GY, 7, 26, STONE),      # 顶 154
        (233, GY, 9, 26, STONE),
        (280, GY, 7, 26, STONE),
        (209, 154, 21, 5, WOOD),      # 42x10，跨 188..230
        (257, 154, 21, 5, WOOD),      # 跨 236..278
    ],
    pigs=[(208, GY), (258, GY), (209, 144), (257, 144)],
))

# ---------------------------------------------------------------- 第 3 关：玻璃屋
# 下层整面玻璃（一撞就碎）+ 木架 + 石屋顶
LEVELS.append(dict(
    name='玻璃屋',
    birds=[0, 0, 1],
    blocks=[
        (204, GY, 6, 28, GLASS),      # 玻璃柱 12x56，顶 150
        (262, GY, 6, 28, GLASS),
        (233, 150, 35, 4, GLASS),     # 玻璃横梁 70x8，顶 142
        (214, 142, 6, 18, WOOD),      # 木柱 12x36，顶 106
        (252, 142, 6, 18, WOOD),
        (233, 106, 30, 5, STONE),     # 石屋顶 60x10，顶 96
    ],
    pigs=[(233, GY), (233, 142), (233, 96)],
))

# ---------------------------------------------------------------- 第 4 关：双塔玻璃桥
# 两侧石塔 + 跨中玻璃长桥；地面猪舍 ×2 + 桥上一只
LEVELS.append(dict(
    name='玻璃桥',
    birds=[0, 0, 1, 3],
    blocks=[
        (160, GY, 7, 26, WOOD),
        (196, GY, 7, 26, WOOD),
        (178, 154, 25, 5, WOOD),      # 50x10，跨 153..203
        (270, GY, 7, 26, WOOD),
        (306, GY, 7, 26, WOOD),
        (288, 154, 25, 5, WOOD),      # 跨 263..313
        (233, 144, 60, 4, GLASS),     # 120x8 长桥，跨 173..293
    ],
    pigs=[(178, GY), (288, GY), (233, 136)],
))

# ---------------------------------------------------------------- 第 5 关：双子堡
# **两座互不相连的结构**（左石堡 + 右木屋），一发只能拆一座；四只猪
LEVELS.append(dict(
    name='双子堡',
    birds=[0, 0, 1, 3],
    blocks=[
        # 左：石堡
        (152, GY, 7, 20, STONE),      # 14x40，顶 166
        (184, GY, 7, 20, STONE),
        (168, 166, 23, 5, STONE),     # 46x10，顶 156，跨 145..191
        # 右：木屋
        (250, GY, 6, 17, WOOD),       # 12x34，顶 172
        (286, GY, 6, 17, WOOD),
        (268, 172, 25, 5, WOOD),      # 50x10，顶 162，跨 243..293
    ],
    pigs=[(168, GY), (168, 156), (268, GY), (268, 162)],
))

# ---------------------------------------------------------------- 第 6 关：金字塔与哨塔
# 左：三层金字塔；右：独柱哨塔。两座结构，五只猪
LEVELS.append(dict(
    name='金字塔',
    birds=[0, 0, 1, 3],
    blocks=[
        # 左金字塔
        (150, GY, 7, 14, STONE),      # 14x28，顶 178
        (196, GY, 7, 14, STONE),
        (173, 178, 27, 5, WOOD),      # 54x10，顶 168，跨 146..200
        (158, 168, 5, 12, WOOD),      # 10x24，顶 144
        (188, 168, 5, 12, WOOD),
        (173, 144, 22, 5, WOOD),      # 44x10，顶 134，跨 151..195
        # 右哨塔
        (268, GY, 7, 26, STONE),      # 14x52，顶 154
        (268, 154, 26, 5, WOOD),      # 52x10，顶 144，跨 242..294
        (268, 144, 6, 17, WOOD),      # 12x34，顶 110
        (268, 110, 18, 4, STONE),     # 36x8，顶 102
    ],
    pigs=[(173, GY), (173, 168), (173, 134), (250, 144), (268, 102)],
))


# ---------------------------------------------------------------- 第 7 关：城堡
# 石基 + 木楼板 + 石柱 + 木楼板 + 玻璃窗 + 石压顶；五只猪，鸟五只
LEVELS.append(dict(
    name='城堡',
    birds=[0, 1, 0, 3],
    blocks=[
        (172, GY, 8, 22, STONE),      # 16x44，顶 162
        (232, GY, 8, 22, STONE),
        (292, GY, 8, 22, STONE),
        (202, 162, 30, 5, WOOD),      # 60x10，顶 152，跨 172..232
        (262, 162, 30, 5, WOOD),      # 跨 232..292
        (190, 152, 6, 15, STONE),     # 12x30，顶 122
        (224, 152, 6, 15, STONE),
        (242, 152, 6, 15, STONE),
        (276, 152, 6, 15, STONE),
        (207, 122, 24, 5, WOOD),      # 48x10，顶 112，跨 183..231
        (259, 122, 24, 5, WOOD),      # 跨 235..283
        (190, 112, 6, 13, GLASS),     # 12x26，顶 86
        (224, 112, 6, 13, GLASS),
        (242, 112, 6, 13, GLASS),
        (276, 112, 6, 13, GLASS),
        (233, 86, 34, 5, STONE),      # 68x10 压顶，顶 76，跨 199..267
    ],
    pigs=[(202, GY), (262, GY), (207, 152), (259, 152), (233, 76)],
))


# ---------------------------------------------------------------- 第 8 关：高塔
# 三层收窄（石基 → 木架 → 石台 → 玻璃腰 → 木顶），五只猪，鸟五只
LEVELS.append(dict(
    name='高塔',
    birds=[0, 1, 0, 3],
    blocks=[
        (205, GY, 7, 18, STONE),      # 14x36，顶 170
        (261, GY, 7, 18, STONE),
        (233, 170, 38, 5, WOOD),      # 76x10，顶 160，跨 195..271
        (216, 160, 6, 13, WOOD),      # 12x26，顶 134
        (250, 160, 6, 13, WOOD),
        (233, 134, 34, 5, STONE),     # 68x10，顶 124，跨 199..267
        (216, 124, 6, 12, GLASS),     # 12x24，顶 100
        (250, 124, 6, 12, GLASS),
        (233, 100, 30, 5, WOOD),      # 60x10，顶 90，跨 203..263
    ],
    pigs=[(223, GY), (243, GY), (233, 160), (233, 124), (233, 90)],
))


# ------------------------------------------------------------------ 校验
def rects(lv):
    out = []
    for i, (x, bottom, hx, hy, m) in enumerate(lv['blocks']):
        out.append(dict(kind='block', idx=i, x0=x - hx, x1=x + hx,
                        y0=bottom - 2 * hy, y1=bottom, cx=x, cy=bottom - hy))
    for i, (x, bottom) in enumerate(lv['pigs']):
        out.append(dict(kind='pig', idx=i, x0=x - R_PIG, x1=x + R_PIG,
                        y0=bottom - 2 * R_PIG, y1=bottom, cx=x, cy=bottom - R_PIG))
    return out


def check(lv):
    errs = []
    rs = rects(lv)
    # ① 重叠（允许 0.01 的贴合）
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            a, b = rs[i], rs[j]
            ox = min(a['x1'], b['x1']) - max(a['x0'], b['x0'])
            oy = min(a['y1'], b['y1']) - max(a['y0'], b['y0'])
            if ox > 0.01 and oy > 0.01:
                errs.append(f"重叠: {a['kind']}{a['idx']}({a['cx']:.0f},{a['cy']:.0f}) "
                            f"× {b['kind']}{b['idx']}({b['cx']:.0f},{b['cy']:.0f}) "
                            f"重叠 {ox:.1f}x{oy:.1f}")
    # ② 支撑：底边贴地，或底下有块顶边与之重合、横向搭接 ≥ 4px
    for r in rs:
        if abs(r['y1'] - GY) < 0.01:
            continue
        ok = False
        for s in rs:
            if s is r:
                continue
            if abs(s['y0'] - r['y1']) < 0.01:
                ov = min(s['x1'], r['x1']) - max(s['x0'], r['x0'])
                if ov >= 4.0:
                    ok = True
                    break
        if not ok:
            errs.append(f"悬空: {r['kind']}{r['idx']} 中心({r['cx']:.0f},{r['cy']:.0f}) "
                        f"底边 {r['y1']:.0f}")
    # ③ 边界
    for r in rs:
        if r['x0'] < 100 or r['x1'] > 316:
            errs.append(f"越界(x): {r['kind']}{r['idx']} span {r['x0']:.0f}..{r['x1']:.0f}")
        if r['y0'] < 56:
            errs.append(f"越界(y): {r['kind']}{r['idx']} top {r['y0']:.0f}")
    return errs


def scheme_tables():
    blocks = []
    pigs = []
    birds = []
    names = []
    for lv in LEVELS:
        rows = [f"{x:.1f} {bottom - hy:.1f} {hx:.1f} {hy:.1f} {m}.0"
                for (x, bottom, hx, hy, m) in lv['blocks']]
        blocks.append("\n".join("     " + r if i else "    " + r for i, r in enumerate(rows)))
        pigs.append("\n".join("     " + f"{x:.1f} {bottom - R_PIG:.1f} {R_PIG:.1f}"
                               if i else "    " + f"{x:.1f} {bottom - R_PIG:.1f} {R_PIG:.1f}"
                               for i, (x, bottom) in enumerate(lv['pigs'])))
        birds.append("(" + " ".join(str(b) for b in lv['birds']) + ")")
        names.append(lv['name'])
    sp = ['红', '黄', '黑', '炸弹']
    blk = "\n\n".join(
        "    ;; 第 %d 关：%s（块 %d + 猪 %d，鸟 %s）\n    (%s)" % (
            i + 1, names[i], len(LEVELS[i]['blocks']), len(LEVELS[i]['pigs']),
            " ".join(sp[b] for b in LEVELS[i]['birds']), b)
        for i, b in enumerate(blocks))
    pg = "\n\n".join("    ;; 第 %d 关：%s\n    (%s)" % (i + 1, names[i], p)
                      for i, p in enumerate(pigs))
    bd = "\n    ".join(birds)
    return blk, pg, bd


if __name__ == '__main__':
    bad = 0
    for n, lv in enumerate(LEVELS):
        errs = check(lv)
        bodies = len(lv['blocks']) + len(lv['pigs'])
        print(f"L{n+1} {lv['name']}: 块 {len(lv['blocks'])} + 猪 {len(lv['pigs'])} = {bodies} 体，"
              f"鸟 {lv['birds']}" + ("  OK" if not errs else "  ** 有问题 **"))
        for e in errs:
            print("   ", e)
            bad += 1
    print()
    if bad:
        print(f"共 {bad} 处问题，先改设计再生成。")
    else:
        blk, pg, bd = scheme_tables()
        print("(define LV_BLOCKS\n  '(")
        print(blk)
        print("))")
        print()
        print("(define LV_PIGS\n  '(")
        print(pg)
        print("))")
        print()
        print("(define LV_BIRDS\n  '(" + bd + "))")
