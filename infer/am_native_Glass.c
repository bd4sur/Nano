////////////////////////////////////////////////////////////////////////////
//  Native Library : Glass —— 液态玻璃逐像素着色**后端**（设计说明见 am_native_Glass.h）
//
//  本文件只做一件事：把 app/glass.scm（参考版语意见 app/lib/glass_ref.scm）里
//  那段逐像素内层循环搬到 C 侧。
//  逐值量化（gl_q）、表达式树、运算顺序、常量字面量、Math.* 的算法、mip 取整口径
//  全部与解释器执行同一份 Scheme 表达式时一致 —— 详见 .h 的"逐像素一致"一节。
////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "animac.h"

#include "am_native_Glass.h"
#include "am_native_Gfx.h"
#include "graphics.h"

// ===============================================================================
// 逐值量化：与 am_make_value_of_float 完全一致
//
//   解释器把每个浮点结果存进操作数栈时都要过 am_make_value_of_float：
//   bits >> 5 << 5（低 5 位尾数被类型标签占用，因此被清零）。C 侧必须做同一件事，
//   否则同一份表达式会算出差几个 ULP 的值，进而在 (Math.floor (+ 0.5 …)) 与
//   floor(tx) 的取整边界上翻字节。
// ===============================================================================

typedef am_float_t GLF;

static inline GLF gl_q(GLF x) {
    am_float_bits_t b;
    memcpy(&b, &x, sizeof b);
    b &= ~(am_float_bits_t)31;
    memcpy(&x, &b, sizeof x);
    return x;
}

static inline GLF gl_add(GLF a, GLF b) { return gl_q(a + b); }
static inline GLF gl_sub(GLF a, GLF b) { return gl_q(a - b); }
static inline GLF gl_mul(GLF a, GLF b) { return gl_q(a * b); }

// 除法必须走**真除法**：本工程所有目标都用 -ffast-math 编译，其中的
// -freciprocal-math 会把 "x / 常量/循环不变量" 改写成 "x * (1/y)"，差 1 个 ULP
// （实测：-26.4127/1.24 被改成乘法后与解释器的 divss 结果差 1 ULP，进而在
//  (Math.floor (+ 0.5 …)) 的取整边界上翻字节）。加/减/乘不受影响：每个结果都过了
// gl_q 的掩码，编译器无法跨越它做 FMA 收缩或重结合。这里用 noinline 把除法的
// 除数变成"不可见"的实参，编译器就无从做倒数改写。
#if defined(__GNUC__)
__attribute__((noinline))
#endif
static GLF gl_div_raw(GLF a, GLF b) { return a / b; }

static inline GLF gl_div(GLF a, GLF b) { return gl_q(gl_div_raw(a, b)); }

// Math.* 与 am_native_Math.c 同算法：double 求值 → 转 am_float_t → 量化
static inline GLF gl_sqrt(GLF x)  { return gl_q((GLF)sqrt((double)x)); }
static inline GLF gl_log2(GLF x)  { return gl_q((GLF)log2((double)x)); }
static inline GLF gl_floor(GLF x) { return gl_q((GLF)floor((double)x)); }

// ===============================================================================
// 操作数栈辅助（与其它本地库同形）
// ===============================================================================

static int32_t native_statement_done(am_process_t *proc) {
    if (am_process_push_operand(proc, AM_VALUE_UNDEFINED) != 0) return -1;
    am_process_step(proc);
    return 0;
}

static bool glass_pop_number(am_process_t *proc, GLF *out) {
    am_value_t v = am_process_pop_operand(proc);
    if (v == (am_value_t)UINTPTR_MAX) return false;
    if (!am_value_is_number(v)) return false;
    *out = am_runtime_number_to_float(v);
    return true;
}

// 取列表对象（不拷贝；GC 在 native 调用期间不会发生）
static am_list_t *glass_as_list(am_process_t *proc, am_value_t v) {
    am_value_t obj_val;
    am_object_t *obj;
    if (!am_value_is_handle(v)) return NULL;
    obj_val = am_heap_get(proc->vm_alloc, proc->heap_alloc, proc->heap, am_value_to_handle(v));
    if (!am_value_is_ptr(obj_val)) return NULL;
    obj = am_value_to_ptr(obj_val);
    if (obj->type != AM_OBJECT_TYPE_LIST) return NULL;
    return (am_list_t *)obj;
}

static GLF glass_list_num(const am_list_t *l, size_t i) {
    if (l == NULL || i >= l->length) return (GLF)0;
    return am_runtime_number_to_float(l->children[i]);
}

// ===============================================================================
// 采样：一个"点"的双线性（与 app/lib/glass_ref.scm 的 lvl_sample 逐条对应）
// ===============================================================================

typedef struct {
    GLF i00, i10, i01, i11;
    GLF w00, w10, w01, w11;
} gl_tap_t;

// 读表（与 op_get_item 一致：浮点下标四舍五入后取整、越界返回 0 —— 正常路径不会越界，
// 因为下面已按 clamp 语义把行列钳进 [0, w-1]/[0, h-1]）
static inline GLF gl_tex(const am_list_t *tab, GLF idxf) {
    int32_t i;
    if (tab == NULL) return (GLF)0;
    i = (int32_t)roundf((float)idxf);
    if (i < 0 || (size_t)i >= tab->length) return (GLF)0;
    return am_runtime_number_to_float(tab->children[i]);
}

// tx/ty 已是纹素坐标（px*sc − 0.5）；cw/cwm/chm 为当前级的列数 / 列数−1 / 行数−1
static inline void gl_tap_prep(gl_tap_t *t, GLF tx, GLF ty, GLF cw, GLF cwm, GLF chm) {
    GLF one = gl_q((GLF)1.0);
    GLF ix = gl_floor(tx);
    GLF fx = gl_sub(tx, ix);
    GLF iy = gl_floor(ty);
    GLF fy = gl_sub(ty, iy);
    GLF x0 = ix;
    GLF y0 = iy;
    GLF x1, y1;

    if (x0 < 0.0f) x0 = 0.0f;
    if (x0 > cwm) x0 = cwm;
    if (y0 < 0.0f) y0 = 0.0f;
    if (y0 > chm) y0 = chm;
    x1 = x0;
    if (x0 < cwm) x1 = gl_add(x0, one);
    y1 = y0;
    if (y0 < chm) y1 = gl_add(y0, one);

    t->i00 = gl_add(gl_mul(y0, cw), x0);
    t->i10 = gl_add(t->i00, one);
    t->i01 = gl_add(t->i00, cw);
    t->i11 = gl_add(t->i01, one);

    t->w00 = gl_mul(gl_sub(one, fx), gl_sub(one, fy));
    t->w10 = gl_mul(fx, gl_sub(one, fy));
    t->w01 = gl_mul(gl_sub(one, fx), fy);
    t->w11 = gl_mul(fx, fy);

    (void)x1;
    (void)y1;
}

// 双线性： (+ (* v00 w00) (+ (* v10 w10) (+ (* v01 w01) (* v11 w11))))
static inline GLF gl_bilin(const am_list_t *tab, const gl_tap_t *t) {
    GLF a = gl_mul(gl_tex(tab, t->i00), t->w00);
    GLF b = gl_mul(gl_tex(tab, t->i10), t->w10);
    GLF c = gl_mul(gl_tex(tab, t->i01), t->w01);
    GLF d = gl_mul(gl_tex(tab, t->i11), t->w11);
    return gl_add(a, gl_add(b, gl_add(c, d)));
}

// ===============================================================================
// 一级 mip 的上下文
// ===============================================================================

typedef struct {
    GLF w, h, sc, cwm, chm;
    const am_list_t *tr, *tg, *tb;
} gl_lvl_t;

static bool glass_level(am_process_t *proc,
                        const am_list_t *lw, const am_list_t *lh, const am_list_t *lsc,
                        const am_list_t *lr, const am_list_t *lg, const am_list_t *lb,
                        int li, gl_lvl_t *out)
{
    if (li < 0 || li > 4) return false;
    out->w = glass_list_num(lw, (size_t)li);
    out->h = glass_list_num(lh, (size_t)li);
    out->sc = glass_list_num(lsc, (size_t)li);
    out->cwm = gl_sub(out->w, gl_q((GLF)1.0));
    out->chm = gl_sub(out->h, gl_q((GLF)1.0));
    out->tr = (lr != NULL && (size_t)li < lr->length) ? glass_as_list(proc, lr->children[li]) : NULL;
    out->tg = (lg != NULL && (size_t)li < lg->length) ? glass_as_list(proc, lg->children[li]) : NULL;
    out->tb = (lb != NULL && (size_t)li < lb->length) ? glass_as_list(proc, lb->children[li]) : NULL;
    return out->tr != NULL && out->tg != NULL && out->tb != NULL;
}

// 在某一级上按纹素坐标取一次双线性，三通道写进 q[3]
static inline void glass_sample1(const gl_lvl_t *L, GLF tx, GLF ty, GLF q[3]) {
    gl_tap_t t;
    gl_tap_prep(&t, tx, ty, L->w, L->cwm, L->chm);
    q[0] = gl_bilin(L->tr, &t);
    q[1] = gl_bilin(L->tg, &t);
    q[2] = gl_bilin(L->tb, &t);
}

// ===============================================================================
// (Glass.lens lvw lvh lvsc lvr lvg lvb gx gy rad depth reach zoom split soft shine
//             lx lz tint sw sh)
// ===============================================================================

int32_t am_native_Glass_lens(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g;
    am_value_t v_lb, v_lg, v_lr, v_lsc, v_lh, v_lw;
    GLF sh_f, sw_f, tint, lz, lx, shine, soft, split, zoom, reach, depth, rad, gy, gx;
    am_list_t *lw, *lh, *lsc, *lr, *lg, *lb;
    gl_lvl_t lvls[5];
    const am_list_t *base_r, *base_g, *base_b;
    int k;
    GLF one, zero;
    GLF radp1, lim, swm1, shm1, nlv1;
    GLF ytop, ybot, xlo, xhi;
    int32_t sw, sh;

    // ---- 实参（从右往左弹）----
    if (!glass_pop_number(proc, &sh_f))   return -1;
    if (!glass_pop_number(proc, &sw_f))   return -1;
    if (!glass_pop_number(proc, &tint))   return -1;
    if (!glass_pop_number(proc, &lz))     return -1;
    if (!glass_pop_number(proc, &lx))     return -1;
    if (!glass_pop_number(proc, &shine))  return -1;
    if (!glass_pop_number(proc, &soft))   return -1;
    if (!glass_pop_number(proc, &split))  return -1;
    if (!glass_pop_number(proc, &zoom))   return -1;
    if (!glass_pop_number(proc, &reach))  return -1;
    if (!glass_pop_number(proc, &depth))  return -1;
    if (!glass_pop_number(proc, &rad))    return -1;
    if (!glass_pop_number(proc, &gy))     return -1;
    if (!glass_pop_number(proc, &gx))     return -1;
    v_lb  = am_process_pop_operand(proc);
    v_lg  = am_process_pop_operand(proc);
    v_lr  = am_process_pop_operand(proc);
    v_lsc = am_process_pop_operand(proc);
    v_lh  = am_process_pop_operand(proc);
    v_lw  = am_process_pop_operand(proc);

    lw  = glass_as_list(proc, v_lw);
    lh  = glass_as_list(proc, v_lh);
    lsc = glass_as_list(proc, v_lsc);
    lr  = glass_as_list(proc, v_lr);
    lg  = glass_as_list(proc, v_lg);
    lb  = glass_as_list(proc, v_lb);
    if (lw == NULL || lh == NULL || lsc == NULL || lr == NULL || lg == NULL || lb == NULL) {
        am_runtime_error(rt, L"[Glass] mip 链实参不是列表\n");
        return -1;
    }

    g = am_native_gfx_get();
    if (g == NULL) {
        am_runtime_error(rt, L"[Glass] 未绑定绘图目标\n");
        return -1;
    }

    one  = gl_q((GLF)1.0);
    zero = gl_q((GLF)0.0);
    nlv1 = gl_q((GLF)4.0);              // (- NLV 1.0)，NLV = 5
    sw   = (int32_t)sw_f;
    sh   = (int32_t)sh_f;
    if (sw <= 0 || sh <= 0) return native_statement_done(proc);

    // ---- 五级 mip 上下文（每帧一次；逐像素只按下标取）----
    for (k = 0; k < 5; k++) {
        if (!glass_level(proc, lw, lh, lsc, lr, lg, lb, k, &lvls[k])) {
            am_runtime_error(rt, L"[Glass] mip 链不完整（需要 5 级）\n");
            return -1;
        }
    }
    // 与底图合成时始终取 L0（原版 base_pixel 读的是 LVR/LVG/LVB 的第 0 项）
    base_r = lvls[0].tr;
    base_g = lvls[0].tg;
    base_b = lvls[0].tb;

    // ---- 包围盒（与原版 draw_lens 同式）----
    radp1 = gl_add(rad, one);
    swm1  = gl_sub((GLF)sw, one);
    shm1  = gl_sub((GLF)sh, one);
    lim   = gl_mul(radp1, radp1);
    ytop  = gl_floor(gl_sub(gy, radp1));
    ybot  = gl_floor(gl_add(gy, radp1));
    if (ytop < zero) ytop = zero;
    if (ybot > shm1) ybot = shm1;
    xlo   = gl_floor(gl_sub(gx, radp1));
    xhi   = gl_floor(gl_add(gx, radp1));
    if (xlo < zero) xlo = zero;
    if (xhi > swm1) xhi = swm1;

    // 常量字面量（同 app/lib/glass_ref.scm 的书写，先量化）
    {
        const GLF K1      = gl_q((GLF)1.0);
        const GLF K05     = gl_q((GLF)0.5);
        const GLF K2      = gl_q((GLF)2.0);
        const GLF K3      = gl_q((GLF)3.0);
        const GLF K6667   = gl_q((GLF)0.6667);
        const GLF K3333   = gl_q((GLF)0.3333);
        const GLF K0001   = gl_q((GLF)0.0001);
        const GLF K004    = gl_q((GLF)0.04);
        const GLF K0000001 = gl_q((GLF)0.000001);
        const GLF K_LX    = gl_q((GLF)0.7071);
        const GLF K03     = gl_q((GLF)0.3);
        const GLF K07     = gl_q((GLF)0.7);
        const GLF K06     = gl_q((GLF)0.6);
        const GLF K045    = gl_q((GLF)0.45);
        const GLF K255    = gl_q((GLF)255.0);
        GLF y, x;

        for (y = ytop; y <= ybot; y = gl_add(y, one)) {
            GLF py  = gl_add(y, K05);
            GLF dy  = gl_sub(py, gy);
            GLF dy2 = gl_mul(dy, dy);

            for (x = xlo; x <= xhi; x = gl_add(x, one)) {
                GLF px = gl_add(x, K05);
                GLF dx = gl_sub(px, gx);
                GLF r2 = gl_add(gl_mul(dx, dx), dy2);
                GLF rr, edge, ex, pull, ox, oy, box, boy, sp, sx, sy;
                GLF lod, l0, l1, ff, asp, wid, sp2;
                GLF qr, qg, qb;
                int li0, li1, two, single;

                if (!(r2 <= lim)) continue;

                // ---- 一、几何（shade_pixel 前段）----
                rr   = gl_sqrt(r2);
                edge = gl_sub(rr, rad);
                ex   = gl_div(gl_sub(zero, edge), depth);
                if (ex < zero) ex = zero;
                if (ex > one) ex = one;
                pull = gl_mul(reach, gl_sub(one, gl_sqrt(gl_mul(gl_sub(K2, ex), ex))));
                ox = zero;
                oy = zero;
                if (rr > K0001) {
                    ox = gl_div(dx, rr);
                    oy = gl_div(dy, rr);
                }
                box = gl_add(gx, gl_sub(gl_div(dx, zoom), gl_mul(ox, pull)));
                boy = gl_add(gy, gl_sub(gl_div(dy, zoom), gl_mul(oy, pull)));
                sp = gl_mul(pull, split);
                sx = gl_mul(ox, sp);
                sy = gl_mul(oy, sp);

                // ---- 二、lod ----
                sp2 = gl_mul(sp, sp);
                single = (sp2 < K004) ? 1 : 0;
                lod = soft;
                if (!single) {
                    asp = sp;
                    if (sp < zero) asp = gl_sub(zero, sp);
                    wid = gl_div(asp, K3);
                    if (wid < one) wid = one;
                    wid = gl_log2(wid);
                    if (soft > wid) wid = soft;
                    lod = wid;
                }

                // ---- 三、级号与两级上下文 ----
                l0 = gl_floor(lod);
                if (l0 < zero) l0 = zero;
                if (l0 > nlv1) l0 = nlv1;
                l1 = l0;
                if (l0 < nlv1) l1 = gl_add(l0, one);
                ff = gl_sub(lod, l0);
                two = (!(ff < K0000001) && !(l1 == l0)) ? 1 : 0;
                li0 = (int)l0;
                li1 = two ? (int)l1 : li0;
                (void)li1;

                // ---- 四、取样 ----
                if (single) {
                    // seen(box, boy, SOFT)
                    GLF q[3];
                    // 原版单点捷径取的就是 (box, boy)（不带色散偏移）
                    glass_sample1(&lvls[li0],
                                  gl_sub(gl_mul(box, lvls[li0].sc), K05),
                                  gl_sub(gl_mul(boy, lvls[li0].sc), K05),
                                  q);
                    qr = q[0];
                    qg = q[1];
                    qb = q[2];
                    if (two) {
                        GLF p[3];
                        glass_sample1(&lvls[li1],
                                      gl_sub(gl_mul(box, lvls[li1].sc), K05),
                                      gl_sub(gl_mul(boy, lvls[li1].sc), K05),
                                      p);
                        qr = gl_add(gl_mul(qr, gl_sub(one, ff)), gl_mul(p[0], ff));
                        qg = gl_add(gl_mul(qg, gl_sub(one, ff)), gl_mul(p[1], ff));
                        qb = gl_add(gl_mul(qb, gl_sub(one, ff)), gl_mul(p[2], ff));
                    }
                }
                else {
                    GLF ar, br, bg, cr, cg, dg, eg, eb, fg, fb, gb;
                    GLF p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, p10;
                    gl_tap_t T;

                    // 第一级：a,b,c,d,e,f,g（只取该通道真正用到的那一支）
                    gl_tap_prep(&T, gl_sub(gl_mul(gl_add(box, gl_mul(sx, K1)), lvls[li0].sc), K05),
                                    gl_sub(gl_mul(gl_add(boy, gl_mul(sy, K1)), lvls[li0].sc), K05),
                                    lvls[li0].w, lvls[li0].cwm, lvls[li0].chm);
                    ar = gl_bilin(lvls[li0].tr, &T);

                    gl_tap_prep(&T, gl_sub(gl_mul(gl_add(box, gl_mul(sx, K6667)), lvls[li0].sc), K05),
                                    gl_sub(gl_mul(gl_add(boy, gl_mul(sy, K6667)), lvls[li0].sc), K05),
                                    lvls[li0].w, lvls[li0].cwm, lvls[li0].chm);
                    br = gl_bilin(lvls[li0].tr, &T);
                    bg = gl_bilin(lvls[li0].tg, &T);

                    gl_tap_prep(&T, gl_sub(gl_mul(gl_add(box, gl_mul(sx, K3333)), lvls[li0].sc), K05),
                                    gl_sub(gl_mul(gl_add(boy, gl_mul(sy, K3333)), lvls[li0].sc), K05),
                                    lvls[li0].w, lvls[li0].cwm, lvls[li0].chm);
                    cr = gl_bilin(lvls[li0].tr, &T);
                    cg = gl_bilin(lvls[li0].tg, &T);

                    gl_tap_prep(&T, gl_sub(gl_mul(box, lvls[li0].sc), K05),
                                    gl_sub(gl_mul(boy, lvls[li0].sc), K05),
                                    lvls[li0].w, lvls[li0].cwm, lvls[li0].chm);
                    dg = gl_bilin(lvls[li0].tg, &T);

                    gl_tap_prep(&T, gl_sub(gl_mul(gl_sub(box, gl_mul(sx, K3333)), lvls[li0].sc), K05),
                                    gl_sub(gl_mul(gl_sub(boy, gl_mul(sy, K3333)), lvls[li0].sc), K05),
                                    lvls[li0].w, lvls[li0].cwm, lvls[li0].chm);
                    eg = gl_bilin(lvls[li0].tg, &T);
                    eb = gl_bilin(lvls[li0].tb, &T);

                    gl_tap_prep(&T, gl_sub(gl_mul(gl_sub(box, gl_mul(sx, K6667)), lvls[li0].sc), K05),
                                    gl_sub(gl_mul(gl_sub(boy, gl_mul(sy, K6667)), lvls[li0].sc), K05),
                                    lvls[li0].w, lvls[li0].cwm, lvls[li0].chm);
                    fg = gl_bilin(lvls[li0].tg, &T);
                    fb = gl_bilin(lvls[li0].tb, &T);

                    gl_tap_prep(&T, gl_sub(gl_mul(gl_sub(box, gl_mul(sx, K1)), lvls[li0].sc), K05),
                                    gl_sub(gl_mul(gl_sub(boy, gl_mul(sy, K1)), lvls[li0].sc), K05),
                                    lvls[li0].w, lvls[li0].cwm, lvls[li0].chm);
                    gb = gl_bilin(lvls[li0].tb, &T);

                    if (two) {
                        // 第二级：同七点
                        gl_tap_prep(&T, gl_sub(gl_mul(gl_add(box, gl_mul(sx, K1)), lvls[li1].sc), K05),
                                        gl_sub(gl_mul(gl_add(boy, gl_mul(sy, K1)), lvls[li1].sc), K05),
                                        lvls[li1].w, lvls[li1].cwm, lvls[li1].chm);
                        p0 = gl_bilin(lvls[li1].tr, &T);

                        gl_tap_prep(&T, gl_sub(gl_mul(gl_add(box, gl_mul(sx, K6667)), lvls[li1].sc), K05),
                                        gl_sub(gl_mul(gl_add(boy, gl_mul(sy, K6667)), lvls[li1].sc), K05),
                                        lvls[li1].w, lvls[li1].cwm, lvls[li1].chm);
                        p1 = gl_bilin(lvls[li1].tr, &T);
                        p2 = gl_bilin(lvls[li1].tg, &T);

                        gl_tap_prep(&T, gl_sub(gl_mul(gl_add(box, gl_mul(sx, K3333)), lvls[li1].sc), K05),
                                        gl_sub(gl_mul(gl_add(boy, gl_mul(sy, K3333)), lvls[li1].sc), K05),
                                        lvls[li1].w, lvls[li1].cwm, lvls[li1].chm);
                        p3 = gl_bilin(lvls[li1].tr, &T);
                        p4 = gl_bilin(lvls[li1].tg, &T);

                        gl_tap_prep(&T, gl_sub(gl_mul(box, lvls[li1].sc), K05),
                                        gl_sub(gl_mul(boy, lvls[li1].sc), K05),
                                        lvls[li1].w, lvls[li1].cwm, lvls[li1].chm);
                        p5 = gl_bilin(lvls[li1].tg, &T);

                        gl_tap_prep(&T, gl_sub(gl_mul(gl_sub(box, gl_mul(sx, K3333)), lvls[li1].sc), K05),
                                        gl_sub(gl_mul(gl_sub(boy, gl_mul(sy, K3333)), lvls[li1].sc), K05),
                                        lvls[li1].w, lvls[li1].cwm, lvls[li1].chm);
                        p6 = gl_bilin(lvls[li1].tg, &T);
                        p7 = gl_bilin(lvls[li1].tb, &T);

                        gl_tap_prep(&T, gl_sub(gl_mul(gl_sub(box, gl_mul(sx, K6667)), lvls[li1].sc), K05),
                                        gl_sub(gl_mul(gl_sub(boy, gl_mul(sy, K6667)), lvls[li1].sc), K05),
                                        lvls[li1].w, lvls[li1].cwm, lvls[li1].chm);
                        p8 = gl_bilin(lvls[li1].tg, &T);
                        p9 = gl_bilin(lvls[li1].tb, &T);

                        gl_tap_prep(&T, gl_sub(gl_mul(gl_sub(box, gl_mul(sx, K1)), lvls[li1].sc), K05),
                                        gl_sub(gl_mul(gl_sub(boy, gl_mul(sy, K1)), lvls[li1].sc), K05),
                                        lvls[li1].w, lvls[li1].cwm, lvls[li1].chm);
                        p10 = gl_bilin(lvls[li1].tb, &T);

                        // 两级按 lod 小数混合（每点每通道各混一次，同 seen）
                        ar = gl_add(gl_mul(ar, gl_sub(one, ff)), gl_mul(p0, ff));
                        br = gl_add(gl_mul(br, gl_sub(one, ff)), gl_mul(p1, ff));
                        bg = gl_add(gl_mul(bg, gl_sub(one, ff)), gl_mul(p2, ff));
                        cr = gl_add(gl_mul(cr, gl_sub(one, ff)), gl_mul(p3, ff));
                        cg = gl_add(gl_mul(cg, gl_sub(one, ff)), gl_mul(p4, ff));
                        dg = gl_add(gl_mul(dg, gl_sub(one, ff)), gl_mul(p5, ff));
                        eg = gl_add(gl_mul(eg, gl_sub(one, ff)), gl_mul(p6, ff));
                        eb = gl_add(gl_mul(eb, gl_sub(one, ff)), gl_mul(p7, ff));
                        fg = gl_add(gl_mul(fg, gl_sub(one, ff)), gl_mul(p8, ff));
                        fb = gl_add(gl_mul(fb, gl_sub(one, ff)), gl_mul(p9, ff));
                        gb = gl_add(gl_mul(gb, gl_sub(one, ff)), gl_mul(p10, ff));
                    }

                    // 三角窗加权（shade_pixel 同式）
                    qr = gl_mul(K05, gl_add(ar, gl_add(gl_mul(br, K6667), gl_mul(cr, K3333))));
                    qg = gl_div(gl_add(gl_mul(bg, K3333),
                                       gl_add(gl_mul(cg, K6667),
                                              gl_add(dg, gl_add(gl_mul(eg, K6667),
                                                                gl_mul(fg, K3333))))),
                                K3);
                    qb = gl_mul(K05, gl_add(gl_mul(eb, K3333), gl_add(gl_mul(fb, K6667), gb)));
                }

                // ---- 五、边缘受光（light 段；SHINE=0 时跳过）----
                if (shine > zero) {
                    GLF line = gl_add(one, gl_div(edge, lx));
                    GLF glow, osu, key, fil, lit, kb, gg;
                    if (line < zero) line = zero;
                    if (line > one) line = one;
                    glow = gl_add(one, gl_div(edge, lz));
                    if (glow < zero) glow = zero;
                    if (glow > one) glow = one;
                    osu = gl_add(ox, oy);
                    key = gl_mul(gl_q((GLF)-0.7071), osu);
                    if (key < zero) key = zero;
                    if (key > one) key = one;
                    fil = gl_mul(K_LX, osu);
                    if (fil < zero) fil = zero;
                    if (fil > one) fil = one;
                    kb = gl_mul(K06, fil);
                    if (key > kb) kb = key;              // (mx key (* 0.6 fil))
                    fil = gl_mul(line, line);
                    gg = gl_mul(K045, gl_mul(glow, glow));
                    if (fil > gg) gg = fil;              // (mx (* line line) (* 0.45 …))
                    lit = gl_mul(shine, gl_mul(gl_add(K03, gl_mul(K07, kb)), gg));
                    qr = gl_add(gl_mul(qr, gl_sub(one, lit)), gl_mul(K255, lit));
                    qg = gl_add(gl_mul(qg, gl_sub(one, lit)), gl_mul(K255, lit));
                    qb = gl_add(gl_mul(qb, gl_sub(one, lit)), gl_mul(K255, lit));
                }

                // ---- 六、薄雾（3% 白）----
                qr = gl_add(gl_mul(qr, gl_sub(one, tint)), gl_mul(K255, tint));
                qg = gl_add(gl_mul(qg, gl_sub(one, tint)), gl_mul(K255, tint));
                qb = gl_add(gl_mul(qb, gl_sub(one, tint)), gl_mul(K255, tint));

                // ---- 七、边缘 alpha + 与底图合成 + 写像素 ----
                {
                    GLF alpha = gl_sub(K05, edge);
                    GLF brr, bgg, bbb, ia, o0, o1, o2;
                    int32_t xi, yi;
                    uint8_t cr8, cg8, cb8;

                    if (alpha < zero) alpha = zero;
                    if (alpha > one) alpha = one;
                    ia = gl_sub(one, alpha);
                    {
                        // 底图（始终取 L0）
                        GLF bidx = gl_add(gl_mul(y, (GLF)sw), x);
                        brr = gl_tex(base_r, bidx);
                        bgg = gl_tex(base_g, bidx);
                        bbb = gl_tex(base_b, bidx);
                    }
                    o0 = gl_floor(gl_add(K05, gl_add(gl_mul(qr, alpha), gl_mul(brr, ia))));
                    o1 = gl_floor(gl_add(K05, gl_add(gl_mul(qg, alpha), gl_mul(bgg, ia))));
                    o2 = gl_floor(gl_add(K05, gl_add(gl_mul(qb, alpha), gl_mul(bbb, ia))));

                    cr8 = (uint8_t)((o0 < 0.0f) ? 0.0f : ((o0 > 255.0f) ? 255.0f : o0));
                    cg8 = (uint8_t)((o1 < 0.0f) ? 0.0f : ((o1 > 255.0f) ? 255.0f : o1));
                    cb8 = (uint8_t)((o2 < 0.0f) ? 0.0f : ((o2 > 255.0f) ? 255.0f : o2));

                    xi = (int32_t)x;
                    yi = (int32_t)y;
                    if (xi >= 0 && yi >= 0 && xi < (int32_t)g->width && yi < (int32_t)g->height) {
                        gfx_set_pixel(g, (uint32_t)xi, (uint32_t)yi, cr8, cg8, cb8);
                    }
                }
            }
        }
    }

    return native_statement_done(proc);
}

// ===============================================================================
// 注册表
// ===============================================================================

static const am_native_func_entry_t am_native_Glass_funcs[] = {
    { L"lens", am_native_Glass_lens },
};

const am_native_lib_entry_t am_native_Glass_lib = {
    L"Glass",
    am_native_Glass_funcs,
    sizeof(am_native_Glass_funcs) / sizeof(am_native_Glass_funcs[0])
};
