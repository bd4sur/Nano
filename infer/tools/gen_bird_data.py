#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_bird_data.py —— 生成「百鸟园」的鸟种参数文件（infer/app/lib/bird.txt，单文件）

为什么用"生成器 + 生成物入库"
==============================
100 种鸟 × (3~6 个音节 × 12 个参数) 是几千个数字，手写既不可能一致也无法复核。
本脚本把它们集中成两张表：

  · EXISTING —— 上一版（C 侧合成器 am_native_Bird.c，2026-11-28）里手写的 12 种鸟，
    **参数逐项照抄**（音高轮廓、包络、颤音、调幅、曲目全部不变），只是换了合成实现；
  · NEW      —— 新增 88 种，只给（中文名 / 拉丁名 / 拟声词 / 鸣声模板 / 基准音高），
    由模板展开成音节与曲目，并带**可复现的抖动**（random.Random(序号)）：同一模板下
    不同鸟种在时长/音高/间隔上各不相同，听起来是两种鸟而不是同一只鸟两次。

生成物入库（运行时只读文件，不需要 Python），与仓库里 gen_* 工具的惯例一致。
所有鸟种合并为一个文本文件（infer/app/lib/bird.txt）：每个 `id` 行开始一条新记录，
解析器按 `id` 行切分记录，注释行（`#` 开头）忽略。

参数格式（每行一条记录；`|` 是分隔符，两边留空格）
====================================================
    id 001
    name 大山雀
    latin Parus major
    mnemonic 叽叽—嘿
    s <dur> <level> <timbre> <hold> <two> <attack> <harmonic> <am> <amDepth> <vibRate> <vibDepth> | <t>:<hz> ...
    g <音节下标...> | <间隔秒...>

含义见 infer/am_native_Music.h 与 app/lib/bird_synth.scm 的说明；简言之：
  dur 时长(s) / level 气流 0~1（决定气压 α 与音色亮度）/ timbre 0 纯音 1 簧音 2 沙哑 /
  hold 1=保持后衰减 / two 1=双声门（本版合成器不使用，保留字段）/
  attack 起振(s) / harmonic 倍频支路增益 / am 调幅(Hz) / amDepth 深度 /
  vibRate 颤音(Hz) / vibDepth 对数深度 / 轮廓 = (时间比例, Hz)

用法
====
    cd infer && python3 tools/gen_bird_data.py            # 写入 app/lib/bird.txt（100 种合并）
    cd infer && python3 tools/gen_bird_data.py --check    # 只打印统计
"""

import math
import os
import random
import sys

OUT_FILE = "app/lib/bird.txt"
OLD_DIR = "app/lib/bird"

# ===========================================================================
# 一、原有 12 种（参数与 C 版逐项一致；由 tools/ 从旧 am_native_Bird.c 提取）
# ===========================================================================

EXISTING = [
    dict(name='大山雀', latin='Parus major', mnemonic='叽叽—嘿', syl=[
        (0.100, 0.550, 1, 0, 1, 0.006, 0.000, 0.000, 0.000, 0.000, 0.000, [(0.0, 4000.0), (0.35, 4750.0), (1.0, 4300.0)]),
        (0.130, 0.600, 1, 0, 1, 0.006, 0.000, 0.000, 0.000, 0.000, 0.000, [(0.0, 3650.0), (0.5, 3350.0), (1.0, 3050.0)]),
        (0.180, 0.500, 1, 0, 0, 0.010, 0.000, 22.000, 0.450, 0.000, 0.000, [(0.0, 4450.0), (0.6, 4200.0), (1.0, 4050.0)]),
    ], songs=[
        ([0, 1], [0.07]),
        ([2, 0, 1], [0.06, 0.05]),
    ]),
    dict(name='乌鸫', latin='Turdus merula', mnemonic='笛—笛—啾', syl=[
        (0.280, 0.450, 0, 1, 1, 0.030, 0.550, 0.000, 0.000, 0.000, 0.000, [(0.0, 1200.0), (0.3, 2100.0), (0.75, 2600.0), (1.0, 1900.0)]),
        (0.220, 0.420, 0, 1, 0, 0.025, 0.500, 0.000, 0.000, 0.000, 0.000, [(0.0, 2400.0), (0.5, 1800.0), (1.0, 1500.0)]),
        (0.120, 0.500, 1, 0, 0, 0.008, 0.100, 0.000, 0.000, 12.000, 0.020, [(0.0, 3000.0), (0.55, 2600.0), (1.0, 2250.0)]),
    ], songs=[
        ([0, 1], [0.16]),
        ([0, 0, 2], [0.2, 0.12]),
    ]),
    dict(name='四声杜鹃', latin='Cuculus micropterus', mnemonic='快快割麦', syl=[
        (0.160, 0.500, 0, 1, 0, 0.020, 0.300, 0.000, 0.000, 0.000, 0.000, [(0.0, 760.0), (0.4, 720.0), (1.0, 690.0)]),
        (0.240, 0.450, 0, 1, 0, 0.020, 0.300, 0.000, 0.000, 0.000, 0.000, [(0.0, 640.0), (0.5, 615.0), (1.0, 590.0)]),
    ], songs=[
        ([0, 0, 1], [0.26, 0.1]),
        ([0, 1], [0.09]),
    ]),
    dict(name='珠颈斑鸠', latin='Spilopelia chinensis', mnemonic='咕—咕—咕', syl=[
        (0.220, 0.400, 0, 1, 0, 0.035, 0.250, 0.000, 0.000, 0.000, 0.000, [(0.0, 490.0), (0.5, 445.0), (1.0, 430.0)]),
        (0.300, 0.420, 0, 1, 0, 0.040, 0.300, 0.000, 0.000, 0.000, 0.000, [(0.0, 425.0), (0.5, 405.0), (1.0, 395.0)]),
    ], songs=[
        ([0, 0, 1], [0.16, 0.14]),
        ([0, 1], [0.22]),
    ]),
    dict(name='麻雀', latin='Passer montanus', mnemonic='啾啾啾', syl=[
        (0.070, 0.600, 2, 0, 1, 0.004, 0.000, 0.000, 0.000, 0.000, 0.000, [(0.0, 3600.0), (0.7, 4100.0), (1.0, 4250.0)]),
        (0.060, 0.550, 2, 0, 0, 0.004, 0.000, 0.000, 0.000, 0.000, 0.000, [(0.0, 4400.0), (0.6, 4000.0), (1.0, 3750.0)]),
        (0.100, 0.500, 1, 0, 0, 0.006, 0.000, 30.000, 0.300, 0.000, 0.000, [(0.0, 3800.0), (1.0, 3550.0)]),
    ], songs=[
        ([0, 1], [0.05]),
        ([0, 0, 1, 2], [0.04, 0.04, 0.06]),
    ]),
    dict(name='家燕', latin='Hirundo rustica', mnemonic='咝—啾啾', syl=[
        (0.260, 0.350, 2, 0, 0, 0.012, 0.000, 26.000, 0.550, 0.000, 0.000, [(0.0, 4800.0), (0.4, 5600.0), (1.0, 4250.0)]),
        (0.080, 0.450, 1, 0, 0, 0.005, 0.000, 0.000, 0.000, 0.000, 0.000, [(0.0, 3000.0), (0.5, 3500.0), (1.0, 3850.0)]),
    ], songs=[
        ([0, 1], [0.08]),
        ([1, 1, 0], [0.07, 0.07]),
    ]),
    dict(name='白头鹎', latin='Pycnonotus sinensis', mnemonic='滴哩—滴哩', syl=[
        (0.110, 0.450, 0, 0, 0, 0.008, 0.350, 0.000, 0.000, 0.000, 0.000, [(0.0, 2600.0), (0.5, 3400.0), (1.0, 2900.0)]),
        (0.090, 0.420, 0, 0, 0, 0.008, 0.300, 0.000, 0.000, 0.000, 0.000, [(0.0, 3200.0), (0.55, 2700.0), (1.0, 2400.0)]),
        (0.160, 0.400, 1, 0, 0, 0.012, 0.150, 0.000, 0.000, 9.000, 0.015, [(0.0, 2800.0), (0.6, 3150.0), (1.0, 2600.0)]),
    ], songs=[
        ([0, 1, 0, 1], [0.07, 0.08, 0.07]),
        ([2, 0, 2], [0.13, 0.13]),
    ]),
    dict(name='喜鹊', latin='Pica pica', mnemonic='咔咔咔', syl=[
        (0.055, 0.750, 2, 0, 0, 0.003, 0.000, 18.000, 0.650, 0.000, 0.000, [(0.0, 1750.0), (1.0, 1500.0)]),
        (0.070, 0.700, 2, 0, 0, 0.003, 0.000, 16.000, 0.600, 0.000, 0.000, [(0.0, 2050.0), (1.0, 1600.0)]),
    ], songs=[
        ([0, 0, 0, 0], [0.045, 0.045, 0.045]),
        ([1, 1, 1], [0.06, 0.06]),
    ]),
    dict(name='黄鹂', latin='Oriolus chinensis', mnemonic='嘀—嘀—嘀', syl=[
        (0.200, 0.400, 0, 1, 1, 0.020, 0.600, 0.000, 0.000, 0.000, 0.000, [(0.0, 2200.0), (0.4, 3000.0), (1.0, 2600.0)]),
        (0.140, 0.380, 0, 1, 0, 0.015, 0.550, 0.000, 0.000, 0.000, 0.000, [(0.0, 3400.0), (0.5, 3050.0), (1.0, 2800.0)]),
        (0.340, 0.360, 0, 1, 0, 0.030, 0.500, 0.000, 0.000, 5.000, 0.010, [(0.0, 2500.0), (0.5, 3200.0), (1.0, 2100.0)]),
    ], songs=[
        ([0, 1], [0.12]),
        ([0, 1, 2], [0.1, 0.1]),
    ]),
    dict(name='画眉', latin='Garrulax canorus', mnemonic='呜—啾哩哩', syl=[
        (0.240, 0.500, 1, 1, 0, 0.020, 0.400, 0.000, 0.000, 8.000, 0.020, [(0.0, 1400.0), (0.5, 2600.0), (1.0, 2200.0)]),
        (0.100, 0.450, 1, 0, 0, 0.008, 0.100, 20.000, 0.300, 0.000, 0.000, [(0.0, 3000.0), (1.0, 2700.0)]),
        (0.200, 0.450, 1, 1, 1, 0.018, 0.200, 0.000, 0.000, 0.000, 0.000, [(0.0, 1800.0), (0.5, 2200.0), (1.0, 2450.0)]),
    ], songs=[
        ([0, 1, 1], [0.12, 0.08]),
        ([2, 2, 2], [0.1, 0.1]),
    ]),
    dict(name='夜莺', latin='Luscinia megarhynchos', mnemonic='啾—噜噜噜', syl=[
        (0.300, 0.400, 1, 1, 0, 0.025, 0.450, 0.000, 0.000, 6.000, 0.020, [(0.0, 1600.0), (0.5, 2800.0), (1.0, 2000.0)]),
        (0.160, 0.500, 2, 0, 0, 0.008, 0.000, 28.000, 0.500, 0.000, 0.000, [(0.0, 3600.0), (1.0, 3200.0)]),
        (0.100, 0.420, 1, 0, 0, 0.006, 0.100, 0.000, 0.000, 0.000, 0.000, [(0.0, 2600.0), (1.0, 3600.0)]),
    ], songs=[
        ([0, 2, 1], [0.1, 0.06]),
        ([1, 1, 1, 1], [0.07, 0.07, 0.07]),
    ]),
    dict(name='戴胜', latin='Upupa epops', mnemonic='扑—扑—扑', syl=[
        (0.180, 0.400, 0, 1, 1, 0.030, 0.200, 0.000, 0.000, 0.000, 0.000, [(0.0, 700.0), (0.35, 600.0), (1.0, 540.0)]),
    ], songs=[
        ([0, 0, 0], [0.22, 0.22]),
        ([0, 0], [0.3]),
    ]),
]

# ===========================================================================
# 二、鸣声模板：给定基准音高 f0 与抖动源 r，展开成 (音节, 曲目)
#
#    每个音节 = (dur, level, timbre, hold, two, attack, harmonic, am, amDepth, vibRate, vibDepth, 轮廓)
#    轮廓 = [(时间比例, Hz), ...]；时间比例从 0 到 1
# ===========================================================================


def _c(f0, *pts):
    """按倍数展开轮廓。"""
    return [(t, round(f0 * m, 1)) for t, m in pts]


def _jit(r, v, amt):
    """乘性抖动（-amt..+amt）。"""
    return v * (1.0 + r.uniform(-amt, amt))


def tpl_two_note(f0, r):
    """山雀式两音哨音（高而短，第二个音更低）。"""
    syl = [
        (_jit(r, .10, .2), .55, 1, 0, 1, .006, 0.0, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, 1.0), (0.35, _jit(r, 1.19, .04)), (1.0, 1.08))),
        (_jit(r, .13, .2), .60, 1, 0, 1, .006, 0.0, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, .91), (0.5, .84), (1.0, _jit(r, .76, .04)))),
    ]
    return syl, [([0, 1], [_jit(r, .07, .3)]), ([0, 0, 1], [_jit(r, .06, .3), _jit(r, .05, .3)])]


def tpl_note_trill(f0, r):
    """两音 + 一段快速调幅的"颤音尾"。"""
    syl, songs = tpl_two_note(f0, r)
    syl.append((_jit(r, .18, .2), .50, 1, 0, 0, .010, 0.0, _jit(r, 22, .2), .45, 0.0, 0.0,
                 _c(f0, (0.0, 1.11), (0.6, 1.05), (1.0, 1.01))))
    songs.append(([2, 0, 1], [_jit(r, .06, .3), _jit(r, .05, .3)]))
    return syl, songs


def tpl_flute(f0, r):
    """圆润笛音（鸫/鹂）：长音、泛音足、音高先升后落。"""
    syl = [
        (_jit(r, .26, .2), .45, 0, 1, 1, .030, .55, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, .60), (0.3, 1.05), (0.75, 1.30), (1.0, .95))),
        (_jit(r, .20, .2), .42, 0, 1, 0, .025, .50, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, 1.20), (0.5, .90), (1.0, .75))),
        (_jit(r, .12, .2), .50, 1, 0, 0, .008, .10, 0.0, 0.0, _jit(r, 12, .2), .02,
         _c(f0, (0.0, 1.50), (0.55, 1.30), (1.0, 1.12))),
    ]
    return syl, [([0, 1], [_jit(r, .16, .3)]), ([0, 0, 2], [_jit(r, .20, .3), _jit(r, .12, .3)])]


def tpl_whistle_up(f0, r):
    """上滑哨音（柳莺/鹡鸰的"滋—"）。"""
    syl = [
        (_jit(r, .17, .2), .45, 0, 0, 0, .010, .35, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, .78), (0.5, 1.10), (1.0, _jit(r, 1.45, .05)))),
        (_jit(r, .09, .2), .40, 1, 0, 0, .006, .10, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, 1.30), (1.0, 1.55))),
    ]
    return syl, [([0], []), ([0, 1], [_jit(r, .10, .3)])]


def tpl_whistle_dn(f0, r):
    """下滑哨音。"""
    syl = [
        (_jit(r, .16, .2), .45, 0, 0, 0, .010, .35, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, _jit(r, 1.35, .05)), (0.55, 1.05), (1.0, .80))),
        (_jit(r, .08, .2), .42, 1, 0, 0, .006, .10, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, .95), (1.0, .72))),
    ]
    return syl, [([0, 1], [_jit(r, .09, .3)]), ([0], [])]


def tpl_cuckoo(f0, r):
    """杜鹃式两声（长、低沉、保持）。"""
    syl = [
        (_jit(r, .16, .15), .50, 0, 1, 0, .020, .30, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, 1.0), (0.4, .95), (1.0, .91))),
        (_jit(r, .24, .15), .45, 0, 1, 0, .020, .30, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, .86), (0.5, .82), (1.0, .78))),
    ]
    return syl, [([0, 1], [_jit(r, .09, .2)]), ([0, 0, 1], [_jit(r, .26, .2), _jit(r, .10, .2)])]


def tpl_dove(f0, r):
    """鸠鸽式三连"咕"（低、柔起振、保持）。"""
    syl = [
        (_jit(r, .22, .2), .40, 0, 1, 0, .035, .25, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, 1.0), (0.5, .91), (1.0, .88))),
        (_jit(r, .30, .2), .42, 0, 1, 0, .040, .30, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, .87), (0.5, .83), (1.0, .80))),
    ]
    return syl, [([0, 0, 1], [_jit(r, .16, .25), _jit(r, .14, .25)]), ([0, 1], [_jit(r, .22, .25)])]


def tpl_rattle(f0, r):
    """喜鹊/鸦式干硬连响（短、沙哑、深调幅）。"""
    syl = [
        (_jit(r, .055, .2), .75, 2, 0, 0, .003, 0.0, _jit(r, 18, .2), .65, 0.0, 0.0,
         _c(f0, (0.0, 1.05), (1.0, .88))),
        (_jit(r, .070, .2), .70, 2, 0, 0, .003, 0.0, _jit(r, 16, .2), .60, 0.0, 0.0,
         _c(f0, (0.0, 1.20), (1.0, .93))),
    ]
    return syl, [([0, 0, 0, 0], [_jit(r, .045, .25)] * 3), ([1, 1, 1], [_jit(r, .06, .25)] * 2)]


def tpl_trill(f0, r):
    """一段快速调幅的"咝咝"（燕/雨燕）。"""
    syl = [
        (_jit(r, .24, .2), .35, 2, 0, 0, .012, 0.0, _jit(r, 26, .15), .55, 0.0, 0.0,
         _c(f0, (0.0, .90), (0.4, 1.05), (1.0, .80))),
        (_jit(r, .08, .2), .45, 1, 0, 0, .005, 0.0, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, .60), (0.5, .70), (1.0, .77))),
    ]
    return syl, [([0, 1], [_jit(r, .08, .3)]), ([1, 1, 0], [_jit(r, .07, .3), _jit(r, .07, .3)])]


def tpl_chatter(f0, r):
    """一串短促、音高来回跳的小句（鹎/噪鹛）。"""
    syl = [
        (_jit(r, .11, .2), .45, 0, 0, 0, .008, .35, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, .92), (0.5, 1.20), (1.0, 1.03))),
        (_jit(r, .09, .2), .42, 0, 0, 0, .008, .30, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, 1.13), (0.55, .95), (1.0, .85))),
        (_jit(r, .16, .2), .40, 1, 0, 0, .012, .15, 0.0, 0.0, _jit(r, 9, .2), .015,
         _c(f0, (0.0, .99), (0.6, 1.11), (1.0, .92))),
    ]
    return syl, [([0, 1, 0, 1], [_jit(r, .07, .25)] * 3), ([2, 0, 2], [_jit(r, .13, .25)] * 2)]


def tpl_warble(f0, r):
    """婉转带颤音的多音（画眉/夜莺）。"""
    syl = [
        (_jit(r, .24, .2), .50, 1, 1, 0, .020, .40, 0.0, 0.0, _jit(r, 8, .2), .02,
         _c(f0, (0.0, .55), (0.5, 1.03), (1.0, .87))),
        (_jit(r, .10, .2), .45, 1, 0, 0, .008, .10, _jit(r, 20, .2), .30, 0.0, 0.0,
         _c(f0, (0.0, 1.19), (1.0, 1.07))),
        (_jit(r, .20, .2), .45, 1, 1, 1, .018, .20, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, .71), (0.5, .87), (1.0, .97))),
    ]
    return syl, [([0, 1, 1], [_jit(r, .12, .25), _jit(r, .08, .25)]),
                 ([2, 2, 2], [_jit(r, .10, .25)] * 2)]


def tpl_hoot(f0, r):
    """低沉软起振的单音（鸮/戴胜）。"""
    syl = [
        (_jit(r, .20, .25), .38, 0, 1, 1, .040, .15, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, 1.05), (0.35, .92), (1.0, .86))),
        (_jit(r, .26, .25), .34, 0, 1, 0, .050, .20, 0.0, 0.0, _jit(r, 5, .3), .010,
         _c(f0, (0.0, .84), (0.5, .80), (1.0, .77))),
    ]
    return syl, [([0, 0], [_jit(r, .30, .3)]), ([0, 1], [_jit(r, .22, .3)])]


def tpl_seep(f0, r):
    """极短促的高音"滋"（柳莺/鹀/鹡鸰）。"""
    syl = [
        (_jit(r, .05, .25), .45, 0, 0, 0, .004, .20, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, .95), (1.0, _jit(r, 1.15, .05)))),
        (_jit(r, .045, .25), .42, 1, 0, 0, .004, .10, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, 1.10), (1.0, .92))),
    ]
    return syl, [([0], []), ([0, 1, 0], [_jit(r, .09, .3)] * 2)]


def tpl_buzz_trill(f0, r):
    """虫鸣式重调幅（䴙䴘/夜鹰）。"""
    syl = [
        (_jit(r, .14, .2), .55, 2, 0, 0, .008, 0.0, _jit(r, 32, .15), .75, 0.0, 0.0,
         _c(f0, (0.0, 1.0), (1.0, .96))),
        (_jit(r, .22, .2), .50, 2, 1, 0, .010, .05, _jit(r, 24, .15), .60, 0.0, 0.0,
         _c(f0, (0.0, .94), (0.5, .90), (1.0, .88))),
    ]
    return syl, [([0, 1], [_jit(r, .05, .3)]), ([0, 0, 1], [_jit(r, .06, .3), _jit(r, .05, .3)])]


def tpl_glide(f0, r):
    """长下滑音 + 颤音（鸥/鹰的哨音）。"""
    syl = [
        (_jit(r, .30, .2), .42, 1, 1, 0, .025, .45, 0.0, 0.0, _jit(r, 6, .2), .020,
         _c(f0, (0.0, 1.25), (0.45, 1.05), (1.0, .70))),
        (_jit(r, .16, .2), .40, 1, 0, 0, .010, .20, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, .95), (1.0, .80))),
    ]
    return syl, [([0], []), ([0, 1], [_jit(r, .12, .3)])]


def tpl_drum(f0, r):
    """啄木鸟式急促敲击（很短、沙哑、密）。"""
    syl = [
        (_jit(r, .030, .2), .70, 2, 0, 0, .002, 0.0, _jit(r, 40, .15), .55, 0.0, 0.0,
         _c(f0, (0.0, 1.05), (1.0, .90))),
    ]
    n = r.choice([4, 5, 6])
    return syl, [([0] * n, [_jit(r, .045, .2)] * (n - 1)), ([0] * 3, [_jit(r, .07, .2)] * 2)]


def tpl_caw(f0, r):
    """粗哑的两声"嘎"（鸦科/鹰）。"""
    syl = [
        (_jit(r, .14, .2), .80, 2, 0, 0, .010, .0, _jit(r, 12, .2), .35, 0.0, 0.0,
         _c(f0, (0.0, 1.10), (0.5, 1.02), (1.0, .92))),
        (_jit(r, .18, .2), .75, 2, 0, 0, .012, .0, _jit(r, 10, .2), .30, 0.0, 0.0,
         _c(f0, (0.0, .95), (0.5, .88), (1.0, .80))),
    ]
    return syl, [([0, 0], [_jit(r, .18, .25)]), ([0, 1], [_jit(r, .14, .25)])]


def tpl_meow(f0, r):
    """上升再下滑的"喵—呜"（鸮/鵟）。"""
    syl = [
        (_jit(r, .28, .2), .45, 1, 1, 0, .030, .35, 0.0, 0.0, _jit(r, 7, .2), .015,
         _c(f0, (0.0, .85), (0.45, 1.30), (1.0, .95))),
        (_jit(r, .34, .2), .40, 1, 1, 0, .030, .30, 0.0, 0.0, _jit(r, 5, .2), .012,
         _c(f0, (0.0, 1.00), (0.6, .82), (1.0, .68))),
    ]
    return syl, [([0, 1], [_jit(r, .12, .3)]), ([0, 0, 1], [_jit(r, .10, .3)] * 2)]


def tpl_chirp_seq(f0, r):
    """一串 4~5 声短促"叽"（雉/鹀/雀）。"""
    syl = [
        (_jit(r, .06, .25), .55, 2, 0, 1, .004, .0, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, .92), (1.0, 1.08))),
        (_jit(r, .07, .25), .50, 2, 0, 0, .004, .0, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, 1.05), (1.0, .88))),
    ]
    n = r.choice([4, 5])
    return syl, [([0, 1] * (n // 2), [_jit(r, .07, .25)] * (n - 1)),
                 ([0] * 3, [_jit(r, .10, .25)] * 2)]


def tpl_whine(f0, r):
    """拖长的颤音哨（鸢/燕鸥）。"""
    syl = [
        (_jit(r, .34, .2), .40, 1, 1, 0, .030, .40, 0.0, 0.0, _jit(r, 14, .2), .030,
         _c(f0, (0.0, .95), (0.5, 1.05), (1.0, .90))),
        (_jit(r, .14, .2), .42, 1, 0, 0, .010, .15, 0.0, 0.0, 0.0, 0.0,
         _c(f0, (0.0, 1.02), (1.0, .85))),
    ]
    return syl, [([0], []), ([0, 1], [_jit(r, .14, .3)])]


TEMPLATES = {
    "two_note": tpl_two_note,
    "note_trill": tpl_note_trill,
    "flute": tpl_flute,
    "whistle_up": tpl_whistle_up,
    "whistle_dn": tpl_whistle_dn,
    "cuckoo": tpl_cuckoo,
    "dove": tpl_dove,
    "rattle": tpl_rattle,
    "trill": tpl_trill,
    "chatter": tpl_chatter,
    "warble": tpl_warble,
    "hoot": tpl_hoot,
    "seep": tpl_seep,
    "buzz_trill": tpl_buzz_trill,
    "glide": tpl_glide,
    "drum": tpl_drum,
    "caw": tpl_caw,
    "meow": tpl_meow,
    "chirp_seq": tpl_chirp_seq,
    "whine": tpl_whine,
}

# ===========================================================================
# 三、新增 88 种（中文名 / 拉丁名 / 拟声词 / 模板 / 基准音高 Hz）
#
#    基准音高取该鸟鸣声的主频档（低鸣的鸮/鸠 400~700、中音鸫/鹎 2000~3000、
#    高音的莺/山雀 4000~6500）。同模板下的抖动让每个鸟种都有各自的音高/节奏。
# ===========================================================================

NEW = [
    # ---- 山雀科 Paridae ----
    ("远东山雀", "Parus minor", "叽叽嘿", "two_note", 4300),
    ("煤山雀", "Periparus ater", "细碎的啼啼", "note_trill", 5200),
    ("黄腹山雀", "Pardaliparus venustulus", "吱吱吱", "chirp_seq", 4600),
    ("沼泽山雀", "Poecile palustris", "茶—茶", "two_note", 3600),
    ("褐头山雀", "Poecile montanus", "吱—吱—", "two_note", 3900),
    # ---- 燕雀科 / 雀科 Fringillidae ----
    ("燕雀", "Fringilla montifringilla", "嘁嘁嘁", "chatter", 3400),
    ("金翅雀", "Chloris sinica", "叮铃铃", "note_trill", 4200),
    ("黄雀", "Spinus spinus", "嘀嘀嘀", "note_trill", 4800),
    ("黑尾蜡嘴雀", "Eophona migratoria", "啾—啾—", "flute", 2200),
    ("锡嘴雀", "Coccothraustes coccothraustes", "嗒嗒", "drum", 2600),
    ("红交嘴雀", "Loxia curvirostra", "咯—咯", "two_note", 3000),
    ("普通朱雀", "Carpodacus erythrinus", "嘀哩—", "warble", 3200),
    ("北朱雀", "Carpodacus roseus", "嘀—嘀", "whistle_up", 3600),
    ("白腰朱顶雀", "Acanthis flammea", "咝咝咝", "trill", 4400),
    # ---- 鹀科 Emberizidae ----
    ("三道眉草鹀", "Emberiza cioides", "嘀嘀嘀—嘀", "chatter", 3800),
    ("黄喉鹀", "Emberiza elegans", "啾—嘀嘀", "note_trill", 4000),
    ("白眉鹀", "Emberiza tristrami", "吱—吱—", "seep", 5200),
    ("灰头鹀", "Emberiza spodocephala", "嘁嘁", "two_note", 4400),
    ("小鹀", "Emberiza pusilla", "吱", "seep", 6000),
    # ---- 柳莺科 Phylloscopidae ----
    ("黄眉柳莺", "Phylloscopus inornatus", "嘀—嘀", "whistle_up", 4800),
    ("黄腰柳莺", "Phylloscopus proregulus", "嘀嘀嘀", "note_trill", 5200),
    ("极北柳莺", "Phylloscopus borealis", "嘀—嘀—", "seep", 4600),
    ("冕柳莺", "Phylloscopus coronatus", "滋—嘀", "chirp_seq", 4200),
    ("褐柳莺", "Phylloscopus fuscatus", "嘁嘁嘁", "chatter", 3800),
    # ---- 苇莺科 Acrocephalidae ----
    ("东方大苇莺", "Acrocephalus orientalis", "嘎—嘎—", "caw", 1800),
    ("黑眉苇莺", "Acrocephalus bistrigiceps", "喀喀", "rattle", 2600),
    ("稻田苇莺", "Acrocephalus agricola", "滋—滋—", "buzz_trill", 3000),
    ("厚嘴苇莺", "Arundinax aedon", "咕噜咕噜", "warble", 1600),
    # ---- 鸫科 Turdidae ----
    ("斑鸫", "Turdus eunomus", "咝—咝", "seep", 5200),
    ("灰背鸫", "Turdus hortulorum", "笛—笛", "flute", 1900),
    ("白腹鸫", "Turdus pallidus", "嘀—嘀—", "flute", 2200),
    ("虎斑地鸫", "Zoothera aurea", "喂—喂—", "whine", 1400),
    ("紫啸鸫", "Myophonus caeruleus", "笛—笛—笛", "whistle_up", 2600),
    ("乌灰鸫", "Turdus cardis", "咝咝", "trill", 2800),
    # ---- 鹟科 / 鸲 Muscicapidae ----
    ("北红尾鸲", "Phoenicurus auroreus", "嘀—嘀嘀", "note_trill", 3200),
    ("红胁蓝尾鸲", "Tarsiger cyanurus", "嘀哩嘀哩", "warble", 2800),
    ("红喉歌鸲", "Luscinia calliope", "嘀哩—", "warble", 2400),
    ("蓝喉歌鸲", "Luscinia svecica", "咔嗒—嘀哩", "note_trill", 3000),
    ("北灰鹟", "Muscicapa dauurica", "细尖的吱", "seep", 6200),
    ("乌鹟", "Muscicapa sibirica", "吱—吱", "seep", 5600),
    ("白眉姬鹟", "Ficedula zanthopygia", "嘀—嘀—嘀", "whistle_dn", 3400),
    ("红喉姬鹟", "Ficedula albicilla", "嘶—嘶", "trill", 4000),
    # ---- 噪鹛科 Leiothrichidae ----
    ("白颊噪鹛", "Pterorhinus sannio", "咕—咕—", "hoot", 1200),
    ("山噪鹛", "Pterorhinus davidi", "唧唧—咕", "chatter", 1600),
    ("黑脸噪鹛", "Pterorhinus perspicillatus", "喀—喀—", "rattle", 1400),
    ("棕头鸦雀", "Sinosuthora webbiana", "啾啾啾", "chirp_seq", 3600),
    ("白喉噪鹛", "Pterorhinus albogularis", "咯咯咯", "rattle", 1100),
    ("红嘴相思鸟", "Leiothrix lutea", "嘀哩—嘀哩", "warble", 2600),
    # ---- 绣眼鸟科 Zosteropidae ----
    ("暗绿绣眼鸟", "Zosterops simplex", "嘀—嘀—", "seep", 5400),
    # ---- 伯劳科 Laniidae ----
    ("棕背伯劳", "Lanius schach", "嘎嘎", "caw", 2000),
    ("红尾伯劳", "Lanius cristatus", "嘶哑叽", "rattle", 2400),
    # ---- 鸦科 Corvidae ----
    ("灰喜鹊", "Cyanopica cyanus", "叽—叽—叽", "caw", 1900),
    ("大嘴乌鸦", "Corvus macrorhynchos", "啊—啊—", "caw", 900),
    ("白颈鸦", "Corvus torquatus", "啊—啊", "caw", 800),
    ("红嘴蓝鹊", "Urocissa erythroryncha", "嘀嘀嘀", "caw", 1500),
    # ---- 椋鸟科 Sturnidae ----
    ("八哥", "Acridotheres cristatellus", "嘀—嘀—", "whistle_up", 2600),
    ("丝光椋鸟", "Spodiopsar sericeus", "滋—滋", "seep", 4600),
    ("灰椋鸟", "Spodiopsar cineraceus", "咯—咯", "rattle", 2800),
    # ---- 百灵科 Alaudidae ----
    ("蒙古百灵", "Melanocorypha mongolica", "嘀哩—嘀哩", "warble", 3000),
    ("云雀", "Alauda arvensis", "啾啾啾", "trill", 4200),
    # ---- 燕科 Hirundinidae ----
    ("金腰燕", "Cecropis daurica", "咝咝—啾", "trill", 4400),
    # ---- 鹡鸰科 Motacillidae ----
    ("白鹡鸰", "Motacilla alba", "滋—滋", "seep", 5600),
    ("树鹨", "Anthus hodgsoni", "咝—咝—", "seep", 6400),
    # ---- 杜鹃科 Cuculidae ----
    ("大杜鹃", "Cuculus canorus", "布谷—布谷", "cuckoo", 700),
    ("中杜鹃", "Cuculus saturatus", "咕咕—咕", "cuckoo", 620),
    ("噪鹃", "Eudynamys scolopaceus", "哦—哦—", "cuckoo", 900),
    # ---- 鸠鸽科 Columbidae ----
    ("山斑鸠", "Streptopelia orientalis", "咕咕—咕—", "dove", 520),
    ("灰斑鸠", "Streptopelia decaocto", "咕—咕咕", "dove", 620),
    # ---- 啄木鸟科 Picidae ----
    ("大斑啄木鸟", "Dendrocopos major", "嗒嗒嗒", "drum", 1600),
    ("灰头绿啄木鸟", "Picus canus", "嘎—嘎—", "caw", 1100),
    ("星头啄木鸟", "Yungipicus canicapillus", "嗒嗒", "drum", 2400),
    # ---- 鸮形目 Strigidae ----
    ("红角鸮", "Otus sunia", "喔—喔—", "hoot", 900),
    ("纵纹腹小鸮", "Athene noctua", "喵—呜", "meow", 800),
    # ---- 夜鹰科 / 翠鸟科 / 雨燕科 ----
    ("普通夜鹰", "Caprimulgus indicus", "嗒嗒嗒", "buzz_trill", 2200),
    ("普通翠鸟", "Alcedo atthis", "嘀—", "seep", 6800),
    ("白腰雨燕", "Apus pacificus", "咝——", "trill", 5200),
    # ---- 雉科 / 秧鸡科 / 䴙䴘科 ----
    ("环颈雉", "Phasianus colchicus", "嘎—嘎", "caw", 1000),
    ("灰胸竹鸡", "Bambusicola thoracicus", "你——好坏", "chirp_seq", 1400),
    ("普通秧鸡", "Rallus indicus", "叽——", "whine", 1600),
    ("小䴙䴘", "Tachybaptus ruficollis", "咝咝咝", "buzz_trill", 2800),
    # ---- 鹭科 Ardeidae ----
    ("苍鹭", "Ardea cinerea", "嘎—", "caw", 500),
    ("池鹭", "Ardeola bacchus", "呱", "caw", 700),
    ("夜鹭", "Nycticorax nycticorax", "呱—", "caw", 600),
    # ---- 鹬科 Scolopacidae ----
    ("白腰草鹬", "Tringa ochropus", "嘀—嘀—嘀", "whistle_up", 3800),
    ("矶鹬", "Actitis hypoleucos", "滋—滋—", "seep", 4800),
    # ---- 鹰科 Accipitridae / 隼科 ----
    ("黑鸢", "Milvus migrans", "咝——", "whine", 2600),
    ("普通鵟", "Buteo japonicus", "喵——", "meow", 1800),
    ("红隼", "Falco tinnunculus", "叽叽叽", "chirp_seq", 3800),
]


# ===========================================================================
# 四、写出文件
# ===========================================================================

def slug(latin):
    out = []
    for ch in latin.lower():
        out.append(ch if (ch.isalnum() or ch == ' ') else '')
    return "-".join("".join(out).split())


def fmt_num(v):
    if isinstance(v, int):
        return str(v)
    return ("%.3f" % v).rstrip('0').rstrip('.') if v != 0 else "0"


def species_lines(idx, rec):
    name = rec["name"]
    latin = rec["latin"]
    mnemonic = rec["mnemonic"]
    lines = []
    lines.append("")
    lines.append("# %03d %s（%s）" % (idx, name, latin))
    lines.append("id %03d" % idx)
    lines.append("name %s" % name)
    lines.append("latin %s" % latin)
    lines.append("mnemonic %s" % mnemonic)
    for syl in rec["syl"]:
        vals = syl[:11]
        contour = syl[11]
        head = "s " + " ".join(fmt_num(v) for v in vals) + " |"
        pts = " ".join("%s:%s" % (fmt_num(t), fmt_num(hz)) for t, hz in contour)
        lines.append(head + " " + pts)
    for idxs, gaps in rec["songs"]:
        if gaps:
            lines.append("g " + " ".join(str(i) for i in idxs) + " | " +
                         " ".join(fmt_num(g) for g in gaps))
        else:
            lines.append("g " + " ".join(str(i) for i in idxs) + " |")
    return lines


def write_all(allsp):
    lines = []
    lines.append("# 百鸟园鸟种参数（由 tools/gen_bird_data.py 生成，共 %d 种）" % len(allsp))
    lines.append("# 每个 id 行开始一个新鸟种；s 行：dur level timbre hold two attack harmonic am amDepth vibRate vibDepth | t:hz ...")
    lines.append("# g 行：音节下标... | 间隔秒...")
    for i, rec in enumerate(allsp, 1):
        lines.extend(species_lines(i, rec))
    with open(OUT_FILE, "w") as f:
        f.write("\n".join(lines) + "\n")
    return OUT_FILE


def main():
    check = "--check" in sys.argv
    # 保留原有顺序在前（用户先看到熟悉的那 12 种），新增 88 种在后面
    allsp = list(EXISTING)
    rng_base = 0
    for i, (name, latin, mnemonic, tpl, f0) in enumerate(NEW):
        r = random.Random(1000 + i)
        if tpl not in TEMPLATES:
            raise SystemExit("未知模板：%s（%s）" % (tpl, name))
        syl, songs = TEMPLATES[tpl](float(f0), r)
        allsp.append(dict(name=name, latin=latin, mnemonic=mnemonic, syl=syl, songs=songs))

    if len(allsp) != 100:
        raise SystemExit("鸟种数应为 100，实际 %d（EXISTING %d + NEW %d）"
                         % (len(allsp), len(EXISTING), len(NEW)))

    # 统计
    lo = 1e9; hi = 0.0; n_syl = 0
    for rec in allsp:
        for syl in rec["syl"]:
            n_syl += 1
            for _, hz in syl[11]:
                lo = min(lo, hz)
                hi = max(hi, hz)
    print("鸟种 %d（原有 %d + 新增 %d），音节 %d 个，音域 %.0f~%.0f Hz"
          % (len(allsp), len(EXISTING), len(NEW), n_syl, lo, hi))

    if check:
        for i, rec in enumerate(allsp[:6], 1):
            print("  %03d %s %s 音节=%d 曲目=%d" % (i, rec["name"], rec["latin"],
                                                  len(rec["syl"]), len(rec["songs"])))
        return 0

    out_dir = os.path.dirname(OUT_FILE)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    path = write_all(allsp)
    # 清理旧的多文件形态（避免残留文件被误读；目录为空时一并删除）
    if os.path.isdir(OLD_DIR):
        for fn in os.listdir(OLD_DIR):
            if fn.endswith(".txt"):
                os.remove(os.path.join(OLD_DIR, fn))
        if not os.listdir(OLD_DIR):
            os.rmdir(OLD_DIR)
    total = os.path.getsize(path)
    print("已写出 %s（%d 种合并），合计 %.1f KB" % (path, len(allsp), total / 1024.0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
