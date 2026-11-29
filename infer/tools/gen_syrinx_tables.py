#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
gen_syrinx_tables.py —— 生成「百鸟园」合成器的**标定表**（供 app/lib/syrinx_tables.scm）

背景
====
参考实现（esp32-perch / Lyrebird）的合成器是一个 Mindlin–Laje 低维鸣管振荡器：

    dx/dt = y
    dy/dt = -αγ² - βγ²x - γ²x³ - γx²y + γ²x² - γxy

三个参数里只有 α（气压）与 β（张力）能直接给，而我们真正想控制的是**基频 f0** 与
**振幅**，二者与 (α,β) 没有解析解 —— 所以参考实现离线测出两张表，运行时查表：
  · 由 (α, f0) 反解 β；
  · 由 (α, β) 查峰峰振幅，用来把响度和音高解耦。

本脚本按**参考实现的同一网格形状**自己测一遍，生成我们自己的表（不搬运参考项目那份
CC BY-NC-SA 数据）：

  · 压力网格：0.00…1.40 步长 0.05 → 29 行（α = 0.05 + 0.4·pressure）
  · f0 网格：192 列，几何级数，首列 906.4768 Hz、公比 1.0150616（= 参考实现的网格形状）
  · β 网格：206 点，三段均匀（0.15…1.00 步 0.01 / 1.00…4.00 步 0.05 / 4.00…16.0 步 0.20）
    —— 这三段是算术序列，运行时用公式算，不需要存表。

**为什么用无量纲时间**（与参考实现的唯一实质差异，必须写清楚）：
参考实现在 C 里用 float32 积分 dx/dt、dy/dt，γ² 达到 5.76e8，各项互相抵消掉三位以上
有效数字。本项目的灵机解释器在 wasm32 上只有约 6 位有效数字（float32 借出 5 个类型
位），直接照搬会积累明显误差。于是把 ODE 无量纲化：令 u = y/γ、τ = γ·t，

    dx/dτ = u
    du/dτ = -α - βx - x³ - x²u + x² - xu

**方程完全相同**（逐项对应，只是换了时间尺度与 y 的刻度），所有量都是 O(1)，
数值上稳定得多；而且 γ 在积分里彻底消失，只在"φ→f0"这一步出现一次。
步长取 dτ = 0.05（参考实现用 γ·dt ≈ 0.05~0.06，同一个量级）。

运行
====
    cd infer && python3 tools/gen_syrinx_tables.py           # 写 app/lib/syrinx_tables.scm
    cd infer && python3 tools/gen_syrinx_tables.py --check   # 只打印自检
"""

import math
import sys
import time

# ---- 与运行时（app/lib/syrinx.scm）必须一致的常量 -------------------------
GAMMA_REF = 24000.0      # 标定用 gamma（参考实现同值）
DTAU = 0.05              # 每子步的无量纲时间步（= γ·dt）
PRESSURE_N = 29          # 压力网格点数（0.00..1.40 step 0.05）
ALPHA0, ALPHA_SLOPE = 0.05, 0.4
F0_N = 192               # f0 网格列数
F0_BASE = 906.4768       # 首列（Hz）
F0_RATIO = 1.0150616     # 公比
BETA_N = 206
PHI_AT_BETA_ONE = 0.17061  # 参考值，仅用于自检
OUT = "app/lib/syrinx_tables.scm"

WARM = 260               # 丢弃的预热子步数（让极限环稳定）
MEAS = 700               # 统计用的子步数


def alpha_of_pressure(p):
    return ALPHA0 + ALPHA_SLOPE * p


def beta_grid():
    """206 点：索引 0..85 = 0.15..1.00（步 0.01）、86..145 = 1.05..4.00（步 0.05）、
    146..205 = 4.20..16.0（步 0.20）。与参考实现的 BETA_SEG1=85 / BETA_SEG2=145 同构。"""
    out = []
    for i in range(86):
        out.append(round(0.15 + 0.01 * i, 6))
    for i in range(60):
        out.append(round(1.0 + 0.05 * (i + 1), 6))
    for i in range(60):
        out.append(round(4.0 + 0.2 * (i + 1), 6))
    assert len(out) == BETA_N, len(out)
    return out


def simulate(alpha, beta):
    """无量纲积分，返回 (phi, peak2peak(u))。phi = f0/γ；不可振荡时 phi=0。"""
    x, u = 1.0e-4, 0.0
    ys = []
    total = WARM + MEAS
    for i in range(total):
        # 半隐式欧拉（与运行时逐字一致）
        x2 = x * x
        du = -alpha - beta * x - x2 * x - x2 * u + x2 - x * u
        x += u * DTAU
        u += du * DTAU
        if not (abs(x) < 1e6 and abs(u) < 1e12):
            return 0.0, 0.0
        if i >= WARM:
            ys.append(u)
    if not ys:
        return 0.0, 0.0
    pp = max(ys) - min(ys)
    cross = []
    for i in range(1, len(ys)):
        if ys[i - 1] <= 0.0 < ys[i]:
            cross.append(i - 1 + ys[i - 1] / (ys[i - 1] - ys[i]))
    if len(cross) < 3:
        return 0.0, pp
    period_steps = (cross[-1] - cross[0]) / (len(cross) - 1)   # 以子步为单位
    tau_period = period_steps * DTAU                          # 无量纲周期
    return 1.0 / tau_period, pp


def main():
    check = "--check" in sys.argv
    betas = beta_grid()
    f0s = [F0_BASE * (F0_RATIO ** i) for i in range(F0_N)]
    t_start = time.time()

    # ---- 1) 在 (压力 × β) 网格上测 φ 与峰峰值 ----
    phi = []   # [pi][bi]
    amp = []
    for pi in range(PRESSURE_N):
        a = alpha_of_pressure(pi * 0.05)
        row_phi, row_amp = [], []
        for b in betas:
            p, m = simulate(a, b)
            row_phi.append(p)
            row_amp.append(m)
        phi.append(row_phi)
        amp.append(row_amp)
        if not check:
            print("  压力 %2d/%d（α=%.2f）%.1fs" % (pi + 1, PRESSURE_N, a, time.time() - t_start),
                  flush=True)

    # 自检 1：α=0.1、β=1 时 φ 应接近参考实现的实测值
    a_chk = alpha_of_pressure(0.125)     # = 0.10
    p_chk = simulate(0.10, 1.0)[0]
    dev = abs(p_chk - PHI_AT_BETA_ONE) / PHI_AT_BETA_ONE
    print("自检：α=0.10,β=1.00 → φ=%.5f（参考实测 %.5f，偏差 %.2f%%）"
          % (p_chk, PHI_AT_BETA_ONE, 100 * dev))

    # ---- 2) 由 φ 反解 β：对每个 (压力, f0) 求 φ(α,β) = f0/γ ----
    inv_beta = []
    for pi in range(PRESSURE_N):
        row = []
        ph = phi[pi]
        # 跳过不可振荡区（φ 恒 0 的低压/低 β 角落）
        lo0 = 0
        while lo0 < BETA_N and ph[lo0] <= 0.0:
            lo0 += 1
        for j in range(F0_N):
            target = f0s[j] / GAMMA_REF
            if lo0 >= BETA_N or target <= ph[lo0]:
                # 该压力下振荡阈值高于目标音高：参考实现用 0 作哨兵，
                # 运行时回退到 β=(f0/(PHI·γ))²（见 syrinx.scm 的 beta_for_f0）
                row.append(0.0)
                continue
            if target >= ph[-1]:
                row.append(betas[-1])
                continue
            lo, hi = lo0, BETA_N - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if ph[mid] <= target:
                    lo = mid
                else:
                    hi = mid
            span = ph[hi] - ph[lo]
            frac = 0.0 if span <= 0 else (target - ph[lo]) / span
            row.append(betas[lo] + (betas[hi] - betas[lo]) * frac)
        inv_beta.append(row)

    # 自检 2：反解出来的 β 代回积分，f0 应落在目标列上（抽查）
    if check:
        worst = 0.0
        for pi in (0, 8, 16, 24, 28):
            a = alpha_of_pressure(pi * 0.05)
            for j in range(0, F0_N, 37):
                b = inv_beta[pi][j]
                if b <= 0.0:
                    continue                     # 哨兵：不可达
                p, _ = simulate(a, b)
                if p <= 0:
                    continue
                err = abs(p * GAMMA_REF - f0s[j]) / f0s[j]
                worst = max(worst, err)
        print("自检：抽查反解 β 的 f0 最大相对误差 %.3f%%" % (100 * worst))
        for pi in (0, 14, 28):
            a = alpha_of_pressure(pi * 0.05)
            print("  压力 %d（α=%.2f）：β(1kHz)=%.3f β(4kHz)=%.3f β(8kHz)=%.3f"
                  % (pi, a, inv_beta[pi][17], inv_beta[pi][124], inv_beta[pi][180]))
        print("耗时 %.1fs" % (time.time() - t_start))
        return 0

    # ---- 3) 输出（两张扁平表；行优先，运行时自己算 (pi*列数 + 列)）----
    def flat(rows):
        return [v for r in rows for v in r]

    def fmt_list(name, vals, per_line=12):
        """生成一个字面量列表：(define NAME '(v1 v2 ...))。"""
        out = ["(define %s '" % name, "  ("]
        for i in range(0, len(vals), per_line):
            chunk = " ".join(("%.6g" % v) for v in vals[i:i + per_line])
            tail = "))" if i + per_line >= len(vals) else ""
            out.append("   " + chunk + tail)
        return "\n".join(out)

    ib = flat(inv_beta)
    ap = flat(amp)
    n_rows = len(ib) // F0_N

    with open(OUT, "w") as f:
        f.write(";; 由 tools/gen_syrinx_tables.py 生成 —— 请勿手工编辑。\n")
        f.write(";; Mindlin–Laje 鸣管振荡器的离线标定表（本仓自测；网格形状同参考实现）。\n")
        f.write(";;   inv-beta[压力行*%d + f0列] → 达到该 f0 所需的 β\n" % F0_N)
        f.write(";;   amp-pp  [压力行*%d + β列]  → 峰峰值（无量纲，用于响度归一）\n" % BETA_N)
        f.write(";; 测定条件：无量纲积分 dτ=%.2f、预热 %d 步、统计 %d 步；\n" % (DTAU, WARM, MEAS))
        f.write(";;   α = 0.05 + 0.4·pressure；f0 网格 %d 列，首列 %.4f Hz、公比 %.7f。\n"
                % (F0_N, F0_BASE, F0_RATIO))
        f.write(";; 自检：α=0.10,β=1.00 → φ=%.5f（参考实测 %.5f）。\n" % (p_chk, PHI_AT_BETA_ONE))
        f.write(";; 表按 12 个一行折行，便于 diff；运行时用 (get_item 扁平下标)。\n")
        f.write(fmt_list("SYRINX_INV_BETA", ib) + "\n\n")
        f.write(fmt_list("SYRINX_AMP_PP", ap) + "\n")
    print("已写出 %s（inv-beta %d 项、amp-pp %d 项，耗时 %.1fs）"
          % (OUT, len(ib), len(ap), time.time() - t_start))
    return 0


if __name__ == "__main__":
    sys.exit(main())
