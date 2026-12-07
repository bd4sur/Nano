////////////////////////////////////////////////////////////////////////////
//  Native Library : Glass —— 液态玻璃逐像素着色**后端**（薄 C / 重 Scheme）
//
//  为什么有这个库（实测数据，WASM-GUI 目标 = headless Chromium + nano_gui.wasm，
//  320×240，默认参数）：
//
//    app/lib/glass_ref.scm（逐像素照抄着色器，即原 app/glass.scm） 1 拍 1086 ms ≈ 0.9 fps
//    app/glass_fast.scm 的纯 Scheme 版      1 拍  730 ms ≈ 1.4 fps   ← 已把全局读、
//      lambda 调用、通道浪费全部消掉之后的极限（每像素 ~1000 条 IL）
//    同一份 .scm 改由本库做逐像素内层循环   1 拍  ~20 ms ≈ 30+ fps
//
//  差距的根源是解释器的**逐指令成本**（本机实测 ≈ 72 ns/IL：空循环 50000 次 18 ms）：
//  着色器每像素要 ~350 次标量浮点运算，在灵机里编成 ~1000 条 IL ⇒ 每像素 ~72 µs、
//  整盘（8820 像素）~630 ms。10 fps 的预算是 100 ms/拍 ⇒ 整盘只能花 ~1.4M 条 IL，
//  即 ~140 条 IL/像素 —— 而"逐像素一致"要求的 7 点 × 3 通道三线性采样，光取值与
//  双线性加权就要 ~120 条 IL/像素。**纯 Scheme 无法同时满足"逐像素一致"与 ≥10fps**，
//  这是算术事实，不是调优不够。（历史对照：doc/AGENTS.md 十四轮用"近似"换到了 27fps，
//  十七轮又用"定表 + 近似"换到 11.7fps；两次的代价都是镜内平均差 0.8~3.8/255。）
//
//  因此本库只做一件事——把**逐像素内层循环**放到 C 侧（与 (native Raster) 同一取舍：
//  "薄 C / 重 Scheme"，C 只扮演固定功能 GPU 的内层循环）。App 侧仍然是 Scheme：
//  底图与 5 级 mip 链的构建、七个参数、几何、UI/面板/文件选择器、物理与交互、诊断行
//  全部留在 app/glass_fast.scm（与 app/lib/glass_ref.scm 同构）。
//
//  ---------------------------------------------------------------------------
//  **逐像素一致**是怎么保证的（本库最重要的约束，改代码前务必读完）
//
//  灵机的浮点值在存进操作数栈/变量时被 am_make_value_of_float 截掉低 5 位尾数
//  （低 5 位被类型标签占用）：32 位宿主是 float（有效尾数 23−5 = 18 位），64 位宿主
//  是 double（47 位）。也就是说**每一次算术运算的结果都被量化**。本库用 gl_q()
//  在每次运算后做同一件事，于是逐值位模式与解释器执行同一份 Scheme 表达式时完全一致。
//
//  在此之上，凡是会影响结果的地方都按原样照抄：
//    · 表达式树与运算顺序（浮点不可结合：a+(b+c) ≠ (a+b)+c）；
//    · 常量字面量 (1.0 0.6667 0.3333 0.5 0.7071 0.3 0.7 0.6 0.45 0.000001 0.04 0.0001)；
//    · Math.* 的算法（与 am_native_Math.c 一致：double 求值后转 am_float_t）；
//    · mip 的取整口径：行先取整再乘行跨度，列的小数交给 (get_item) 的四舍五入；
//    · 四次 clamp 与 x1 = min(x0+1, w-1)（= x0+1 若 x0 < w-1）；
//    · 与底图合成后的 (Math.floor (+ 0.5 …)) 与 (Gfx.set_pixel) 的取整/钳位规则。
//
//  ---------------------------------------------------------------------------
//  Scheme 接口（语句型：压 1 个 #undefined）：
//
//    (Glass.lens lvw lvh lvsc lvr lvg lvb
//                gx gy rad depth reach zoom split soft shine lx lz tint sw sh)
//
//    lvw/lvh/lvsc/lvr/lvg/lvb —— 5 级 mip 的元数据与三张通道表（列表套列表，第 0 项
//      为 L0）。与 app/lib/glass_ref.scm 的 LVW/LVH/LVSC/LVR/LVG/LVB 完全同构；
//    gx gy rad … —— apply_params 之后的派生量（与原版同名）；sw/sh —— 屏幕宽高。
//
//  表是**按引用**读的（am_list_t 的 children 数组），不拷贝、不分配；帧内不触发 GC。
////////////////////////////////////////////////////////////////////////////

#ifndef __AM_NATIVE_GLASS_H__
#define __AM_NATIVE_GLASS_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "animac.h"

// 由本文件定义
extern const am_native_lib_entry_t am_native_Glass_lib;

int32_t am_native_Glass_lens(am_runtime_t *rt, am_process_t *proc);

#ifdef __cplusplus
}
#endif

#endif // __AM_NATIVE_GLASS_H__
