////////////////////////////////////////////////////////////////////////////
//  Native Library : Gfx —— Nano 图形层的灵机（Animac）本地库封装
//
//  栈纪律（遵循上游“编译期单值栈纪律”契约，见解释器文档 doc/todo/stack_bal.md §11）：
//    - 值型函数（width/height）：弹出全部参数后向操作数栈压入恰好 1 个值（N1）；
//    - 语句型函数（clear/fill_white/set_pixel/draw_*/fill_*/refresh）：弹全部
//      参数后压入 1 个 #undefined（N2）——编译器会在语句位置把它弹出，因此这类
//      函数既可写在语句位置，也可以合法地出现在任何要求“恰好 1 个值”的表达式
//      位置（其值为 #undefined）。
//  任何 native 函数都不得压 0 个或 2 个以上值，否则会破坏编译器的栈平衡假设。
//  同步上游时必须复核本文件与 N1–N10 契约的一致性。
////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <wchar.h>

#include "am_native_Gfx.h"
#include "font_scale.h"
#include "am_native_Fs.h"   // 路径解析复用 Fs 本地库的规则
#include "hal_ram.h"        // platform_malloc（位移栅格暂存缓冲）


// 绘图目标（宿主经 am_native_gfx_bind 注入）
static Nano_GFX *s_gfx = NULL;

// 默认字模：12px 抗锯齿（沿用历史行为；(Gfx.set_font id) 可切到 0=12px 点阵 / 2=16px 抗锯齿）
#define GFX_DEFAULT_FONT_ID (1u)

// 当前字模，由 (Gfx.set_font id) 切换。
// 注意：这是**宿主进程级** static，不是 Nano_GFX 的字段，因此它的生命周期长于
// 一个灵机 App 实例（每个 App 一个 am_runtime_t/内存池，但共用这一份 C 代码）。
// 于是它属于「绘制设置」而非「绘制目标」：宿主必须在冷启动一个 App 时调用
// am_native_gfx_reset() 复位，否则上一个 App 留下的字模会被下一个 App 继承
// （典型症状：先跑一个把字模切到 16px 的 App，再跑 app/2048.scm，2048 的文字
// 全变大字）。App 侧的正确纪律仍然是「在每个绘制段之前 set_font」，见 app/pinball.scm。
static uint32_t s_font_id = GFX_DEFAULT_FONT_ID;

void am_native_gfx_bind(Nano_GFX *gfx) {
    s_gfx = gfx;
}

Nano_GFX *am_native_gfx_get(void) {
    return s_gfx;
}

void am_native_gfx_reset(void) {
    s_font_id = GFX_DEFAULT_FONT_ID;
    // 裁剪矩形存在 Nano_GFX 里（graphics.h），同样是「每个 App 一份」的绘制设置，
    // 也会跨实例残留：上一个 App 忘了 reset_clip，下一个 App 的绘制就被裁掉。
    if (s_gfx != NULL) gfx_reset_clip(s_gfx);
}

// 取当前绘图目标；未绑定时向虚拟机报错并返回 NULL。
static Nano_GFX *native_gfx(am_runtime_t *rt) {
    if (s_gfx == NULL && rt != NULL) {
        am_runtime_error(rt, L"[Gfx] 未绑定绘图目标（宿主未调用 am_native_gfx_bind）\n");
    }
    return s_gfx;
}


// ===============================================================================
// 文字基线补偿：把 (Gfx.draw_text) 的 y 语义统一成「墨迹顶」
// ===============================================================================
// 各字模的「行顶 → 墨迹上缘」并不一致（实测，以 CJK 字形为准）：
//   font 0  12px 点阵   : 墨迹 y_top+0 … y_top+10（行高 13 / 基线 12，字模本身就贴行顶）
//   font 1  12px 抗锯齿 : 墨迹 y_top+2 … y_top+12（行高 15 / 基线 12，CJK 基线上高 10）
//   font 2  16px 抗锯齿 : 墨迹 y_top+1 … y_top+15（行高 18 / 基线 14，CJK 基线上高 13）
//   font 3  24px 抗锯齿 : 行高 30 / 基线 23（MiSans，CJK 基线上高 21）
//   font 4  32px 抗锯齿 : 行高 41 / 基线 32（MiSans，CJK 基线上高 30）
//   font 5  18px 抗锯齿 : 行高 23 / 基线 18（MiSans）
//   font 6  36px 抗锯齿 : 行高 45 / 基线 35（MiSans）
//   空隙一律由 (基线 − CJK 基线上高) 现算（gfx_font_glyph_metrics），不写死。
// 而灵机 App 的版面坐标是**面向 12px 点阵形成的约定**：y 就是一行文字墨迹的顶边
// （页眉 16px 里写 y=2、16px 按钮里写 y=+2、20px 输入框里写 y=+4…）。抗锯齿字模按同一个
// y 绘制时，12px 低 2px、16px 低 1px：页眉、按钮、输入框、框图方框里的字整体贴着框底，
// 与「y = 视觉顶」的约定不符（同一份布局换字模就会上下跳 1~2px）。
// 于是 draw_text 在交给图形层之前先减掉这段「行顶空气」：空隙 = 基线 − CJK 基线上高
// （yOffset），直接从字模度量取，字模换版本/换字号都不会失配；点阵字模没有 alpha 字形表，
// 墨迹本来就贴 y_top，空隙为 0（保持历史行为）。
// 注：(Gfx.draw_text_centered) 的参数是**行框中心**、由图形层按行高居中，抗锯齿字模的
// 墨迹本就落在 cy 上，不需要这层补偿（故只在 draw_text 上做）。
// 合法字体 id：0（12px 二值点阵，可带 Bold 位）或任何能解析出像素字号的 id
// （历史字面 id、语义档位 GFX_FONT_SMALL/MEDIUM/LARGE、显式字号 GFX_FONT_PX(px)；
//   这些都可以再 OR 上 GFX_FONT_ID_BOLD_FLAG）
static int32_t native_font_id_valid(uint32_t font_id) {
    uint32_t base = GFX_FONT_BASE_ID(font_id);
    if (base == GFX_FONT_BITMAP_12) return 1;
    return (gfx_font_native_size(base) > 0.0f) ? 1 : 0;
}

static int32_t native_text_top_gap(uint32_t font_id) {
    float adv = 0.0f, asc = 0.0f, desc = 0.0f, gw = 0.0f, lsb = 0.0f;
    int32_t gap;
    if (GFX_FONT_BASE_ID(font_id) == GFX_FONT_BITMAP_12) return 0; // 点阵字模墨迹本就贴行顶
    if (gfx_font_native_size(font_id) <= 0.0f) return 0;      // 非法 id
    if (gfx_font_glyph_metrics(font_id, (uint32_t)0x4E2D /* 中 */,
                               &adv, &asc, &desc, &gw, &lsb) == 0) return 0;
    gap = gfx_font_baseline(font_id) - (int32_t)(asc + 0.5f);
    return (gap < 0) ? 0 : gap;
}


// 操作数栈辅助
// ===============================================================================

// 从操作数栈中弹出一个数值，统一转换为 float。
// 成功返回 true，失败返回 false。
static bool native_pop_number(am_process_t *proc, am_float_t *out) {
    am_value_t v = am_process_pop_operand(proc);
    if (v == (am_value_t)UINTPTR_MAX) return false;

    if (am_value_is_float(v)) {
        *out = am_value_to_float(v);
        return true;
    }
    if (am_value_is_int(v)) {
        *out = (am_float_t)am_value_to_int(v);
        return true;
    }
    if (am_value_is_uint(v)) {
        *out = (am_float_t)am_value_to_uint(v);
        return true;
    }
    return false;
}

// 弹出数值并截断为 int32。
static bool native_pop_int(am_process_t *proc, int32_t *out) {
    am_float_t f;
    if (!native_pop_number(proc, &f)) return false;
    if (isnan(f)) return false;
    if (f > 2147483647.0)  f = 2147483647.0;
    if (f < -2147483648.0) f = -2147483648.0;
    *out = (int32_t)f;
    return true;
}

// 弹出数值并钳位为 [0,255] 的 uint8 颜色分量。
static bool native_pop_color(am_process_t *proc, uint8_t *out) {
    am_float_t f;
    if (!native_pop_number(proc, &f)) return false;
    if (isnan(f)) return false;
    if (f < 0.0)   f = 0.0;
    if (f > 255.0) f = 255.0;
    *out = (uint8_t)f;
    return true;
}

// 把已取到的通道值钳到 0~255（int 版：新过程的通道参数用 native_pop_int 收，
// 以便与同族过程（rounded_rect 等）的参数顺序写法保持一致）
static void native_clamp_color(int32_t *v) {
    if (*v < 0) *v = 0;
    else if (*v > 255) *v = 255;
}

// 语句型收尾：压 1 个 #undefined 再推进 PC（契约 N2；与 Table.set 等语句型
// native 同范式）。编译器在语句位置会把这个值弹出，因此栈平衡始终成立。
static int32_t native_statement_done(am_process_t *proc) {
    if (am_process_push_operand(proc, AM_VALUE_UNDEFINED) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// 软失败收尾：压 #null 并推进 PC（与 Fs 本地库的软失败约定一致）。
static int32_t native_push_null(am_process_t *proc) {
    if (am_process_push_operand(proc, AM_VALUE_NULL) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// 压入一个两元素数值列表 (a b) 并推进 PC（图片尺寸用）。
static int32_t native_push_pair(am_process_t *proc, am_float_t a, am_float_t b) {
    am_list_t *lst = am_list_create(proc->heap_alloc, 2, AM_LIST_TYPE_DEFAULT, AM_HANDLE_NULL);
    am_list_t *grown;
    am_handle_t lhd;
    if (lst == NULL) return native_push_null(proc);
    grown = am_list_push(proc->heap_alloc, lst, am_make_value_of_float(a));
    if (grown == NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
    lst = grown;
    grown = am_list_push(proc->heap_alloc, lst, am_make_value_of_float(b));
    if (grown == NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
    lst = grown;

    lhd = am_heap_alloc_handle(proc->vm_alloc, proc->heap_alloc, proc->heap);
    if (lhd == AM_HANDLE_NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
    if (am_heap_set(proc->vm_alloc, proc->heap_alloc, proc->heap, lhd,
                    am_make_value_of_ptr((am_object_t *)lst)) != 0) {
        am_list_destroy(proc->heap_alloc, lst);
        am_heap_free_handle(proc->vm_alloc, proc->heap_alloc, proc->heap, lhd);
        return native_push_null(proc);
    }
    if (am_process_push_operand(proc, am_make_value_of_handle(lhd)) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// 把 Scheme 路径解析为 HAL 路径（规则与 Fs 本地库完全一致：相对业务资源根、
// 以 '/' 开头视为绝对路径、拒绝含 ".." 的路径）。成功返回 true。
static bool native_resolve_path(am_wstring_t *ws, char *out, size_t cap) {
    if (ws == NULL || out == NULL) return false;
    return am_native_fs_resolve(ws, out) && strlen(out) < cap;
}

// 数值收尾：压入数值并推进 PC。
static int32_t native_push_number(am_process_t *proc, am_float_t result) {
    if (am_process_push_operand(proc, am_make_value_of_float(result)) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// 布尔收尾（定义见本文件后部 sprite 绘制一节，供前面几个原生复用）。
static int32_t native_push_bool(am_process_t *proc, bool v);

// 压入一个 n 元数值列表并推进 PC（字形度量用）。
static int32_t native_push_number_list(am_process_t *proc, const am_float_t *vals, int32_t n) {
    am_list_t *lst = am_list_create(proc->heap_alloc, (size_t)n, AM_LIST_TYPE_DEFAULT, AM_HANDLE_NULL);
    am_handle_t lhd;
    if (lst == NULL) return native_push_null(proc);
    for (int32_t i = 0; i < n; i++) {
        am_list_t *grown = am_list_push(proc->heap_alloc, lst, am_make_value_of_float(vals[i]));
        if (grown == NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
        lst = grown;
    }
    lhd = am_heap_alloc_handle(proc->vm_alloc, proc->heap_alloc, proc->heap);
    if (lhd == AM_HANDLE_NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
    if (am_heap_set(proc->vm_alloc, proc->heap_alloc, proc->heap, lhd,
                    am_make_value_of_ptr((am_object_t *)lst)) != 0) {
        am_list_destroy(proc->heap_alloc, lst);
        am_heap_free_handle(proc->vm_alloc, proc->heap_alloc, proc->heap, lhd);
        return native_push_null(proc);
    }
    if (am_process_push_operand(proc, am_make_value_of_handle(lhd)) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// 从操作数栈中弹出一个字符串对象。
static bool native_pop_wstring(am_process_t *proc, am_wstring_t **out) {
    am_value_t v = am_process_pop_operand(proc);
    if (v == (am_value_t)UINTPTR_MAX) return false;
    if (!am_value_is_handle(v)) return false;

    am_handle_t hd = am_value_to_handle(v);
    am_value_t obj_val = am_heap_get(proc->vm_alloc, proc->heap_alloc, proc->heap, hd);
    if (!am_value_is_ptr(obj_val)) return false;

    am_object_t *obj = am_value_to_ptr(obj_val);
    if (obj->type != AM_OBJECT_TYPE_WSTRING) return false;

    *out = (am_wstring_t *)obj;
    return true;
}

// 从操作数栈中弹出一个**列表**对象（不复制，仅返回对象指针）。
static bool native_pop_list(am_process_t *proc, am_list_t **out) {
    am_value_t v = am_process_pop_operand(proc);
    if (v == (am_value_t)UINTPTR_MAX) return false;
    if (!am_value_is_handle(v)) return false;

    am_handle_t hd = am_value_to_handle(v);
    am_value_t obj_val = am_heap_get(proc->vm_alloc, proc->heap_alloc, proc->heap, hd);
    if (!am_value_is_ptr(obj_val)) return false;

    am_object_t *obj = am_value_to_ptr(obj_val);
    if (obj->type != AM_OBJECT_TYPE_LIST) return false;

    *out = (am_list_t *)obj;
    return true;
}

// 把列表元素（任意数值类型）转换为 float；非数值返回 false。
static bool native_list_float(am_value_t v, am_float_t *out) {
    if (am_value_is_float(v)) { *out = am_value_to_float(v); return true; }
    if (am_value_is_int(v))   { *out = (am_float_t)am_value_to_int(v); return true; }
    if (am_value_is_uint(v))  { *out = (am_float_t)am_value_to_uint(v); return true; }
    return false;
}

// 高度场栅格转换用的暂存缓冲（跨调用复用，避免每帧向堆申请）
static float  *s_warp_disp = NULL;
static size_t  s_warp_disp_cap = 0;

// 取得至少 need 个 float 的暂存缓冲；失败返回 NULL。
static float *native_warp_disp_scratch(size_t need) {
    if (need <= s_warp_disp_cap) return s_warp_disp;
    float *grown = (float *)platform_malloc(need * sizeof(float));
    if (grown == NULL) return NULL;
    if (s_warp_disp != NULL) free(s_warp_disp);
    s_warp_disp = grown;
    s_warp_disp_cap = need;
    return s_warp_disp;
}

// 将 wstring 对象的内容转换为以 L'\0' 结尾的 wchar_t 缓冲区。
// 缓冲区由进程堆分配器分配，调用者负责 am_free(proc->heap_alloc, buf)。
static wchar_t *wstring_to_buffer(am_process_t *proc, am_wstring_t *ws) {
    if (ws == NULL || ws->length == 0) return NULL;

    wchar_t *buf = (wchar_t *)am_malloc(proc->heap_alloc, (ws->length + 1) * sizeof(wchar_t));
    if (buf == NULL) return NULL;

    for (size_t i = 0; i < ws->length; i++) {
        buf[i] = (wchar_t)am_value_to_wchar(ws->content[i]);
    }
    buf[ws->length] = L'\0';
    return buf;
}


// ===============================================================================
// Native 函数实现
// ===============================================================================

int32_t am_native_Gfx_width(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    (void)proc;
    return native_push_number(proc, (am_float_t)g->width);
}


int32_t am_native_Gfx_height(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    (void)proc;
    return native_push_number(proc, (am_float_t)g->height);
}


int32_t am_native_Gfx_clear(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    (void)proc;
    gfx_soft_clear(g);
    return native_statement_done(proc);
}


int32_t am_native_Gfx_fill_white(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    (void)proc;
    gfx_fill_white(g);
    return native_statement_done(proc);
}


int32_t am_native_Gfx_set_pixel(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    uint8_t b, gc, r;
    int32_t x, y;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_int(proc, &y))    return -1;
    if (!native_pop_int(proc, &x))    return -1;
    // gfx_set_pixel 不做越界裁剪，此处显式判界
    if (x >= 0 && y >= 0 && x < (int32_t)g->width && y < (int32_t)g->height) {
        gfx_set_pixel(g, (uint32_t)x, (uint32_t)y, r, gc, b);
    }
    return native_statement_done(proc);
}


int32_t am_native_Gfx_draw_point(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    uint8_t b, gc, r;
    int32_t x, y;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_int(proc, &y))    return -1;
    if (!native_pop_int(proc, &x))    return -1;
    gfx_draw_point(g, (uint32_t)x, (uint32_t)y, r, gc, b, 1); // 内部含越界/裁剪判界
    return native_statement_done(proc);
}


int32_t am_native_Gfx_draw_line(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    uint8_t b, gc, r;
    int32_t x2, y2, x1, y1;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_int(proc, &y2))   return -1;
    if (!native_pop_int(proc, &x2))   return -1;
    if (!native_pop_int(proc, &y1))   return -1;
    if (!native_pop_int(proc, &x1))   return -1;
    gfx_draw_line(g, (uint32_t)x1, (uint32_t)y1, (uint32_t)x2, (uint32_t)y2, r, gc, b, 1);
    return native_statement_done(proc);
}


int32_t am_native_Gfx_fill_rect(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    uint8_t b, gc, r;
    int32_t h, w, y, x;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_int(proc, &h))    return -1;
    if (!native_pop_int(proc, &w))    return -1;
    if (!native_pop_int(proc, &y))    return -1;
    if (!native_pop_int(proc, &x))    return -1;
    if (w > 0 && h > 0) {
        gfx_draw_rectangle(g, (uint32_t)x, (uint32_t)y, (uint32_t)w, (uint32_t)h, r, gc, b, 1);
    }
    return native_statement_done(proc);
}


int32_t am_native_Gfx_draw_rect(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    uint8_t b, gc, r;
    int32_t h, w, y, x;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_int(proc, &h))    return -1;
    if (!native_pop_int(proc, &w))    return -1;
    if (!native_pop_int(proc, &y))    return -1;
    if (!native_pop_int(proc, &x))    return -1;
    // 1px 边框：四条边各画一条线（gfx_draw_line 自含越界裁剪）
    if (w > 0 && h > 0) {
        int32_t rx1 = x + w - 1;
        int32_t ry1 = y + h - 1;
        gfx_draw_line(g, (uint32_t)x,    (uint32_t)y,    (uint32_t)rx1, (uint32_t)y,    r, gc, b, 1);
        gfx_draw_line(g, (uint32_t)x,    (uint32_t)ry1,  (uint32_t)rx1, (uint32_t)ry1,  r, gc, b, 1);
        gfx_draw_line(g, (uint32_t)x,    (uint32_t)y,    (uint32_t)x,   (uint32_t)ry1,  r, gc, b, 1);
        gfx_draw_line(g, (uint32_t)rx1,  (uint32_t)y,    (uint32_t)rx1, (uint32_t)ry1,  r, gc, b, 1);
    }
    return native_statement_done(proc);
}


// 抗锯齿直线的公共实现：mode 直接透传给 gfx_draw_line_anti_aliasing
// （语义同 gfx_draw_point：1-置色/按覆盖率混合前景色，3-加色）。
static int32_t gfx_draw_line_aa_impl(am_process_t *proc, Nano_GFX *g, uint8_t mode) {
    am_float_t w = 1.0f, y2 = 0.0f, x2 = 0.0f, y1 = 0.0f, x1 = 0.0f;
    uint8_t b, gc, r;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_number(proc, &w)) return -1;
    if (!native_pop_number(proc, &y2)) return -1;
    if (!native_pop_number(proc, &x2)) return -1;
    if (!native_pop_number(proc, &y1)) return -1;
    if (!native_pop_number(proc, &x1)) return -1;
    if (isnan(w) || isnan(y2) || isnan(x2) || isnan(y1) || isnan(x1)) return -1;
    if (w > 0.0f) {
        gfx_draw_line_anti_aliasing(g, (float)x1, (float)y1, (float)x2, (float)y2,
                                    (float)w, r, gc, b, mode);
    }
    return native_statement_done(proc);
}

// (Gfx.draw_line_aa x1:Number y1:Number x2:Number y2:Number width:Number r g b) : #undefined
// —— 抗锯齿直线（吴小林算法，= C 版 gfx_draw_line_anti_aliasing；黄金矿工的钩绳用它）。
//    端点与线宽都按**浮点**取，不做取整：抗锯齿的意义就在于亚像素端点。
//    混合方式固定为**加色**（mode 3：底色 + 覆盖率×颜色）——保持 2026-11 之前的行为，
//    深色底上像"自发光笔画"。**浅色底上不要用它**：加法会把深色墨迹加成纯白
//    （明亮主题的公式矢量符号就是这么整条消失的），改用 (Gfx.draw_line_aa_mode ... 1)。
int32_t am_native_Gfx_draw_line_aa(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    return gfx_draw_line_aa_impl(proc, g, 3);
}

// (Gfx.draw_line_aa_mode x1 y1 x2 y2 width r g b mode:Number) : #undefined
// —— 同上，但**显式给混合方式**（语义同 gfx_draw_point / graphics.h 的说明）：
//    1 = 按覆盖率不透明混合前景色（浅底墨迹的标准画法，明亮主题的公式用它），
//    3 = 加色（深底"发光"笔画），>=4 = 定值 alpha 混合。0/2 极少用。
int32_t am_native_Gfx_draw_line_aa_mode(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    int32_t mode = 1;
    if (g == NULL) return -1;
    if (!native_pop_int(proc, &mode)) return -1;
    if (mode < 0 || mode > 255) mode = 1;
    return gfx_draw_line_aa_impl(proc, g, (uint8_t)mode);
}

int32_t am_native_Gfx_draw_circle(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    uint8_t b, gc, r;
    int32_t rad, cy, cx;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_int(proc, &rad))  return -1;
    if (!native_pop_int(proc, &cy))   return -1;
    if (!native_pop_int(proc, &cx))   return -1;
    if (rad > 0) {
        gfx_draw_circle(g, (uint32_t)cx, (uint32_t)cy, (uint32_t)rad, r, gc, b, 1);
    }
    return native_statement_done(proc);
}


int32_t am_native_Gfx_fill_circle(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    uint8_t b, gc, r;
    int32_t rad, cy, cx;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_int(proc, &rad))  return -1;
    if (!native_pop_int(proc, &cy))   return -1;
    if (!native_pop_int(proc, &cx))   return -1;
    if (rad > 0) {
        gfx_draw_circle_fill(g, (uint32_t)cx, (uint32_t)cy, (uint32_t)rad, r, gc, b, 1);
    }
    return native_statement_done(proc);
}



// (Gfx.fill_circle_aa cx cy r red green blue mode) : #undefined
// —— **边缘抗锯齿**的实心圆。实现与 C 参考实现（ui_musicbox.c 的 musicbox_fill_circle）
//    完全同一算法：以 r 为四角半径画一个 2r×2r 的圆角矩形，角部由 graphics.c 的
//    gfx_rounded_corner_coverage 做 8×8 子采样覆盖率混合（gfx_draw_rounded_rectangle）。
//    为什么不用 gfx_draw_circle_fill（= Gfx.fill_circle）：它是逐点 x²+y² ≤ r² 判定，
//    边缘是硬锯齿；圆形按钮、状态指示灯、进度条拇指这类"小圆"锯齿尤其明显，故一律用它。
//    mode 语义同其它绘图过程（1=置色，>=4=定值 alpha 混合；拇指光晕用 40）。
int32_t am_native_Gfx_fill_circle_aa(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    int32_t mode, b, gc, r, radius, cy, cx;
    if (!native_pop_int(proc, &mode))   return -1;
    if (!native_pop_int(proc, &b))      return -1;
    if (!native_pop_int(proc, &gc))     return -1;
    if (!native_pop_int(proc, &r))      return -1;
    if (!native_pop_int(proc, &radius)) return -1;
    if (!native_pop_int(proc, &cy))     return -1;
    if (!native_pop_int(proc, &cx))     return -1;
    native_clamp_color(&r);
    native_clamp_color(&gc);
    native_clamp_color(&b);
    if (radius > 0) {
        gfx_draw_rounded_rectangle(g, cx - radius, cy - radius, radius * 2, radius * 2,
                                   radius, radius, radius, radius,
                                   (uint8_t)r, (uint8_t)gc, (uint8_t)b,
                                   (uint8_t)(mode < 0 ? 0 : (mode > 255 ? 255 : mode)));
    }
    return native_statement_done(proc);
}

// ===============================================================================
// 粒子/发光体图元：抗锯齿圆点与柔和光斑（C 实现见 graphics.c 的同名函数）
// ===============================================================================
// 三者都是**语句型**（压 1 个 #undefined）；圆心/半径/强度按**浮点**收 ——
// 与上面 (Gfx.fill_circle_aa) 的整数圆心/半径不同，粒子的亚像素位移不会被量化
// （慢速运动的尘埃/粒子用整数圆心会"停两帧蹦一格"）。

// (Gfx.fill_dot_aa cx:Number cy:Number r:Number rr:Number gg:Number bb:Number) : #undefined
// —— 抗锯齿实心圆，**加色**混合（深底"自发光粒子"；浅底请用下面的 _mode ... 1）。
//    半径 0.5~2px 时本身就是软边圆点，不是 2r×2r 的方块。
int32_t am_native_Gfx_fill_dot_aa(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    am_float_t cy = 0.0f, cx = 0.0f, radius = 0.0f;
    uint8_t b, gc, r;
    if (!native_pop_color(proc, &b))       return -1;
    if (!native_pop_color(proc, &gc))      return -1;
    if (!native_pop_color(proc, &r))       return -1;
    if (!native_pop_number(proc, &radius)) return -1;
    if (!native_pop_number(proc, &cy))     return -1;
    if (!native_pop_number(proc, &cx))     return -1;
    if (isnan(radius) || isnan(cy) || isnan(cx)) return -1;
    gfx_fill_dot_anti_aliasing(g, (float)cx, (float)cy, (float)radius, r, gc, b, 3);
    return native_statement_done(proc);
}

// (Gfx.fill_dot_aa_mode cx cy r rr gg bb mode:Number) : #undefined
// —— 同上，显式给混合方式：1 = 按覆盖率不透明混合（浅底墨迹）3 = 加色 >=4 = 定值 alpha。
int32_t am_native_Gfx_fill_dot_aa_mode(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    int32_t mode = 3;
    am_float_t cy = 0.0f, cx = 0.0f, radius = 0.0f;
    uint8_t b, gc, r;
    if (!native_pop_int(proc, &mode))      return -1;
    if (!native_pop_color(proc, &b))       return -1;
    if (!native_pop_color(proc, &gc))      return -1;
    if (!native_pop_color(proc, &r))       return -1;
    if (!native_pop_number(proc, &radius)) return -1;
    if (!native_pop_number(proc, &cy))     return -1;
    if (!native_pop_number(proc, &cx))     return -1;
    if (isnan(radius) || isnan(cy) || isnan(cx)) return -1;
    if (mode < 0 || mode > 255) mode = 3;
    gfx_fill_dot_anti_aliasing(g, (float)cx, (float)cy, (float)radius, r, gc, b, (uint8_t)mode);
    return native_statement_done(proc);
}

// 柔和光斑的公共实现（mode 见 graphics.h 的 gfx_fill_glow_anti_aliasing）：
//   mode >= 4 → alpha 混合（a = gain×剖面），密集粒子场用它（重叠收敛到前景色）；
//   mode == 3 → 加色，稀疏发光体（暗底上的几颗星）用它。
static int32_t fill_glow_impl(am_process_t *proc, Nano_GFX *g, uint8_t mode) {
    am_float_t gain = 0.0f, cy = 0.0f, cx = 0.0f, radius = 0.0f;
    uint8_t b, gc, r;
    if (!native_pop_number(proc, &gain))   return -1;
    if (!native_pop_color(proc, &b))       return -1;
    if (!native_pop_color(proc, &gc))      return -1;
    if (!native_pop_color(proc, &r))       return -1;
    if (!native_pop_number(proc, &radius)) return -1;
    if (!native_pop_number(proc, &cy))     return -1;
    if (!native_pop_number(proc, &cx))     return -1;
    if (isnan(gain) || isnan(radius) || isnan(cy) || isnan(cx)) return -1;
    gfx_fill_glow_anti_aliasing(g, (float)cx, (float)cy, (float)radius, r, gc, b, (float)gain, mode);
    return native_statement_done(proc);
}

// (Gfx.fill_glow_aa cx:Number cy:Number r:Number rr:Number gg:Number bb:Number gain:Number)
//   : #undefined —— 柔和光斑（(1−(d/R)²)² 剖面，中心平顶、边缘平滑到 0），**alpha 混合**。
//   一次调用即取代"两层同心 alpha 圆逼近高斯"的辉光；gain 为强度倍率（典型 0.1~0.5）。
//   **密集粒子场用这一档**：加色版本在几百颗互相重叠时会把内部叠成纯白。
int32_t am_native_Gfx_fill_glow_aa(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    return fill_glow_impl(proc, g, 4);
}

// (Gfx.fill_glow_aa_add cx cy r rr gg bb gain:Number) : #undefined
//   —— 同上但走**加色**混合：只适合稀疏的发光体（暗底上几颗星），重叠多的地方会过曝。
int32_t am_native_Gfx_fill_glow_aa_add(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    return fill_glow_impl(proc, g, 3);
}

// (Gfx.draw_triangle x1 y1 x2 y2 x3 y3 anti_aliasing red green blue mode) : #undefined
// —— 实心三角形（= C 版 gfx_draw_triangle；扫描线填充，三个顶点顺序任意）。
//    用途：播放/上一首/下一首这类矢量图标（C 版音乐盒即用法），不必用 draw_line 逐列拼。
//    坐标按 int32 收下再转 uint32：底层 gfx_draw_triangle 对负坐标不安全（无符号比较会
//    直接判为"在屏幕下方"而丢弃整个三角形），故这里**先把顶点钳到 ≥0** 再交给它；
//    底边越界由底层自行裁剪。anti_aliasing 参数保留但底层当前未使用（同 C 版）。
int32_t am_native_Gfx_draw_triangle(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    int32_t mode, b, gc, r, aa, y3, x3, y2, x2, y1, x1;
    if (g == NULL) return -1;
    if (!native_pop_int(proc, &mode)) return -1;
    if (!native_pop_int(proc, &b))    return -1;
    if (!native_pop_int(proc, &gc))   return -1;
    if (!native_pop_int(proc, &r))    return -1;
    if (!native_pop_int(proc, &aa))   return -1;
    if (!native_pop_int(proc, &y3))   return -1;
    if (!native_pop_int(proc, &x3))   return -1;
    if (!native_pop_int(proc, &y2))   return -1;
    if (!native_pop_int(proc, &x2))   return -1;
    if (!native_pop_int(proc, &y1))   return -1;
    if (!native_pop_int(proc, &x1))   return -1;
    native_clamp_color(&r);
    native_clamp_color(&gc);
    native_clamp_color(&b);
    if (x1 < 0) x1 = 0;
    if (y1 < 0) y1 = 0;
    if (x2 < 0) x2 = 0;
    if (y2 < 0) y2 = 0;
    if (x3 < 0) x3 = 0;
    if (y3 < 0) y3 = 0;
    gfx_draw_triangle(g, (uint32_t)x1, (uint32_t)y1, (uint32_t)x2, (uint32_t)y2,
                      (uint32_t)x3, (uint32_t)y3, aa,
                      (uint8_t)r, (uint8_t)gc, (uint8_t)b,
                      (uint8_t)(mode < 0 ? 0 : (mode > 255 ? 255 : mode)));
    return native_statement_done(proc);
}

// (Gfx.rounded_rect x y w h r_tl r_tr r_br r_bl red green blue mode) : #undefined
// —— 圆角矩形（= C 版 gfx_draw_rounded_rectangle）。水池 App 的底部控件栏与 C 版
//    ui_water.c 逐像素一致所必需：四个圆角半径 + mode（mode>=4 时按 alpha 混合）。
int32_t am_native_Gfx_rounded_rect(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    int32_t mode, b, gc, r, rbl, rbr, rtr, rtl, h, w, y, x;
    if (!native_pop_int(proc, &mode)) return -1;
    if (!native_pop_int(proc, &b))    return -1;
    if (!native_pop_int(proc, &gc))   return -1;
    if (!native_pop_int(proc, &r))    return -1;
    if (!native_pop_int(proc, &rbl))  return -1;
    if (!native_pop_int(proc, &rbr))  return -1;
    if (!native_pop_int(proc, &rtr))  return -1;
    if (!native_pop_int(proc, &rtl))  return -1;
    if (!native_pop_int(proc, &h))    return -1;
    if (!native_pop_int(proc, &w))    return -1;
    if (!native_pop_int(proc, &y))    return -1;
    if (!native_pop_int(proc, &x))    return -1;
    gfx_draw_rounded_rectangle(g, x, y, w, h, rtl, rtr, rbr, rbl,
                               (uint8_t)(r < 0 ? 0 : (r > 255 ? 255 : r)),
                               (uint8_t)(gc < 0 ? 0 : (gc > 255 ? 255 : gc)),
                               (uint8_t)(b < 0 ? 0 : (b > 255 ? 255 : b)),
                               (uint8_t)(mode < 0 ? 0 : (mode > 255 ? 255 : mode)));
    return native_statement_done(proc);
}

// ===============================================================================
// 显式像素字号 / 语义档位（见 graphics.h 与 font_scale.h）
// ===============================================================================

// (Gfx.font_role_px role) : Number
// —— 语义档位当前对应的像素字号（role: 0=小 1=中 2=大；非法 role 返回 0）。
//    与 (Gfx.font_px id) 的区别：这里传的是**档位**而不是字体 id，App 不必知道
//    0x100|role 这种编码；配合 (Gfx.font_locked) 可判断字号是否被固定。
int32_t am_native_Gfx_font_role_px(am_runtime_t *rt, am_process_t *proc) {
    int32_t role = 0;
    (void)rt;
    if (!native_pop_int(proc, &role)) return -1;
    if (role < 0 || role >= (int32_t)FONT_ROLE_COUNT) return native_push_number(proc, 0.0f);
    return native_push_number(proc, (am_float_t)font_scale_px((font_role_t)role));
}

// (Gfx.line_height id) : Number —— 字体 id 的行高（id 同 Gfx.font_info / Gfx.set_font）
int32_t am_native_Gfx_line_height(am_runtime_t *rt, am_process_t *proc) {
    int32_t id = 0;
    (void)rt;
    if (!native_pop_int(proc, &id)) return -1;
    if (id < 0 || !native_font_id_valid((uint32_t)id)) return native_push_number(proc, 0.0f);
    return native_push_number(proc, (am_float_t)gfx_font_line_height((uint32_t)id));
}

// (Gfx.baseline id) : Number —— 字体 id 的基线（行顶到基线的距离）
int32_t am_native_Gfx_baseline(am_runtime_t *rt, am_process_t *proc) {
    int32_t id = 0;
    (void)rt;
    if (!native_pop_int(proc, &id)) return -1;
    if (id < 0 || !native_font_id_valid((uint32_t)id)) return native_push_number(proc, 0.0f);
    return native_push_number(proc, (am_float_t)gfx_font_baseline((uint32_t)id));
}

// (Gfx.font_locked) : Boolean —— 字号是否被固定（选中「预置字库」时为 #t：三档固定 12/12/16）
int32_t am_native_Gfx_font_locked(am_runtime_t *rt, am_process_t *proc) {
    (void)rt;
    return native_push_bool(proc, font_scale_locked());
}

// (Gfx.draw_text_px px text x y red green blue) : #undefined
// —— 与 (Gfx.draw_text) 同语义（y = 墨迹顶），但字号作为参数传入，纯函数式。
int32_t am_native_Gfx_draw_text_px(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    uint8_t b, gc, r;
    int32_t y, x, px;
    am_wstring_t *ws;
    uint32_t id;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_int(proc, &y))    return -1;
    if (!native_pop_int(proc, &x))    return -1;
    if (!native_pop_wstring(proc, &ws)) return -1;
    if (!native_pop_int(proc, &px)) return -1;
    if (px < FONT_SCALE_MIN_PX || px > (int32_t)FONT_SCALE_MAX_PX) return native_statement_done(proc);
    id = GFX_FONT_PX((uint32_t)px);
    {
        wchar_t *text = wstring_to_buffer(proc, ws);
        if (text != NULL) {
            gfx_font_draw_text(g, id, text, x, y - native_text_top_gap(id), r, gc, b, 1);
            am_free(proc->heap_alloc, text);
        }
    }
    return native_statement_done(proc);
}

// (Gfx.draw_text_centered_px px text cx cy red green blue mode) : #undefined
int32_t am_native_Gfx_draw_text_centered_px(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    int32_t mode, cy, cx, px;
    uint8_t b, gc, r;
    am_wstring_t *ws;
    if (!native_pop_int(proc, &mode)) return -1;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_int(proc, &cy))   return -1;
    if (!native_pop_int(proc, &cx))   return -1;
    if (!native_pop_wstring(proc, &ws)) return -1;
    if (!native_pop_int(proc, &px)) return -1;
    if (px < FONT_SCALE_MIN_PX || px > (int32_t)FONT_SCALE_MAX_PX) return native_statement_done(proc);
    {
        wchar_t *text = wstring_to_buffer(proc, ws);
        if (text != NULL) {
            gfx_font_draw_text_centered(g, GFX_FONT_PX((uint32_t)px), text, cx, cy,
                                        (uint8_t)r, (uint8_t)gc, (uint8_t)b, (uint8_t)mode);
            am_free(proc->heap_alloc, text);
        }
    }
    return native_statement_done(proc);
}

// (Gfx.text_width px text) : Number —— 该字号下一行的像素宽
int32_t am_native_Gfx_text_width_px(am_runtime_t *rt, am_process_t *proc) {
    int32_t px, w = 0;
    am_wstring_t *ws;
    (void)rt;
    if (!native_pop_wstring(proc, &ws)) return -1;
    if (!native_pop_int(proc, &px)) return -1;
    {
        wchar_t *text = wstring_to_buffer(proc, ws);
        if (text != NULL) {
            w = gfx_font_measure_text_px((uint32_t)px, text);
            am_free(proc->heap_alloc, text);
        }
    }
    return native_push_number(proc, (am_float_t)w);
}

// (Gfx.font_info_px px) : List | #null —— (半角步进 全角步进 行高 基线)
int32_t am_native_Gfx_font_info_px(am_runtime_t *rt, am_process_t *proc) {
    int32_t px = 0;
    am_list_t *lst;
    am_handle_t lhd;
    (void)rt;
    if (!native_pop_int(proc, &px)) return -1;
    if (px < FONT_SCALE_MIN_PX || px > (int32_t)FONT_SCALE_MAX_PX) return native_push_null(proc);

    lst = am_list_create(proc->heap_alloc, 4, AM_LIST_TYPE_DEFAULT, AM_HANDLE_NULL);
    if (lst == NULL) return native_push_null(proc);
    {
        const am_float_t vals[4] = {
            (am_float_t)gfx_font_char_advance_px((uint32_t)px, (uint32_t)'i'),
            (am_float_t)gfx_font_char_advance_px((uint32_t)px, (uint32_t)0x4E2D),
            (am_float_t)gfx_font_line_height_px((uint32_t)px),
            (am_float_t)gfx_font_baseline_px((uint32_t)px),
        };
        int32_t k;
        for (k = 0; k < 4; k++) {
            am_list_t *grown = am_list_push(proc->heap_alloc, lst, am_make_value_of_float(vals[k]));
            if (grown == NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
            lst = grown;
        }
    }
    lhd = am_heap_alloc_handle(proc->vm_alloc, proc->heap_alloc, proc->heap);
    if (lhd == AM_HANDLE_NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
    if (am_heap_set(proc->vm_alloc, proc->heap_alloc, proc->heap, lhd,
                    am_make_value_of_ptr((am_object_t *)lst)) != 0) {
        am_list_destroy(proc->heap_alloc, lst);
        am_heap_free_handle(proc->vm_alloc, proc->heap_alloc, proc->heap, lhd);
        return native_push_null(proc);
    }
    if (am_process_push_operand(proc, am_make_value_of_handle(lhd)) != 0) return -1;
    am_process_step(proc);
    return 0;
}


// ---- 字重（GFX_FONT_ID_BOLD_FLAG）-------------------------------------------
// 显式像素字号的 _px 系列把 px 单独传参，所以字重需要独立的 _w 变体；
// 收 font id 的接口（draw_text / font_info / line_height / baseline / glyph_metrics）
// 直接对 id 套 GFX_FONT_BOLD() 即可，不必加新函数。

static uint32_t native_px_font_id(int32_t px, int32_t weight) {
    uint32_t id = GFX_FONT_PX((uint32_t)px);
    return (weight != 0) ? GFX_FONT_BOLD(id) : id;
}

// (Gfx.font_bold id) : Number —— 返回带 Bold 位的 font id（非法 id 原样返回）
int32_t am_native_Gfx_font_bold(am_runtime_t *rt, am_process_t *proc) {
    int32_t id = 0;
    (void)rt;
    if (!native_pop_int(proc, &id)) return -1;
    if (id < 0 || !native_font_id_valid((uint32_t)id)) {
        return native_push_number(proc, (am_float_t)id);
    }
    return native_push_number(proc, (am_float_t)GFX_FONT_BOLD((uint32_t)id));
}

// (Gfx.font_is_bold id) : Boolean
int32_t am_native_Gfx_font_is_bold(am_runtime_t *rt, am_process_t *proc) {
    int32_t id = 0;
    (void)rt;
    if (!native_pop_int(proc, &id)) return -1;
    return native_push_bool(proc, GFX_FONT_IS_BOLD((uint32_t)id));
}

// (Gfx.draw_text_px_w px weight text x y red green blue) : #undefined
// —— 同 draw_text_px（y = 墨迹顶），weight != 0 时用 Bold 字形/度量。
int32_t am_native_Gfx_draw_text_px_w(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    uint8_t b, gc, r;
    int32_t y, x, px, weight;
    am_wstring_t *ws;
    uint32_t id;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_int(proc, &y))    return -1;
    if (!native_pop_int(proc, &x))    return -1;
    if (!native_pop_wstring(proc, &ws)) return -1;
    if (!native_pop_int(proc, &weight)) return -1;
    if (!native_pop_int(proc, &px)) return -1;
    if (px < FONT_SCALE_MIN_PX || px > (int32_t)FONT_SCALE_MAX_PX) return native_statement_done(proc);
    id = native_px_font_id(px, weight);
    {
        wchar_t *text = wstring_to_buffer(proc, ws);
        if (text != NULL) {
            gfx_font_draw_text(g, id, text, x, y - native_text_top_gap(id), r, gc, b, 1);
            am_free(proc->heap_alloc, text);
        }
    }
    return native_statement_done(proc);
}

// (Gfx.draw_text_centered_px_w px weight text cx cy red green blue mode) : #undefined
int32_t am_native_Gfx_draw_text_centered_px_w(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    int32_t mode, cy, cx, px, weight;
    uint8_t b, gc, r;
    am_wstring_t *ws;
    uint32_t id;
    if (!native_pop_int(proc, &mode)) return -1;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_int(proc, &cy))   return -1;
    if (!native_pop_int(proc, &cx))   return -1;
    if (!native_pop_wstring(proc, &ws)) return -1;
    if (!native_pop_int(proc, &weight)) return -1;
    if (!native_pop_int(proc, &px)) return -1;
    if (px < FONT_SCALE_MIN_PX || px > (int32_t)FONT_SCALE_MAX_PX) return native_statement_done(proc);
    id = native_px_font_id(px, weight);
    {
        wchar_t *text = wstring_to_buffer(proc, ws);
        if (text != NULL) {
            gfx_font_draw_text_centered(g, id, text, cx, cy,
                                        (uint8_t)r, (uint8_t)gc, (uint8_t)b, (uint8_t)mode);
            am_free(proc->heap_alloc, text);
        }
    }
    return native_statement_done(proc);
}

// (Gfx.text_width_px_w px weight text) : Number
int32_t am_native_Gfx_text_width_px_w(am_runtime_t *rt, am_process_t *proc) {
    int32_t px, weight, w = 0;
    am_wstring_t *ws;
    (void)rt;
    if (!native_pop_wstring(proc, &ws)) return -1;
    if (!native_pop_int(proc, &weight)) return -1;
    if (!native_pop_int(proc, &px)) return -1;
    {
        wchar_t *text = wstring_to_buffer(proc, ws);
        if (text != NULL) {
            w = gfx_font_measure_text(native_px_font_id(px, weight), text);
            am_free(proc->heap_alloc, text);
        }
    }
    return native_push_number(proc, (am_float_t)w);
}

// (Gfx.font_info_px_w px weight) : List | #null —— (半角步进 全角步进 行高 基线)
int32_t am_native_Gfx_font_info_px_w(am_runtime_t *rt, am_process_t *proc) {
    int32_t px = 0, weight = 0;
    uint32_t id;
    am_list_t *lst;
    am_handle_t lhd;
    (void)rt;
    if (!native_pop_int(proc, &weight)) return -1;
    if (!native_pop_int(proc, &px)) return -1;
    if (px < FONT_SCALE_MIN_PX || px > (int32_t)FONT_SCALE_MAX_PX) return native_push_null(proc);
    id = native_px_font_id(px, weight);

    lst = am_list_create(proc->heap_alloc, 4, AM_LIST_TYPE_DEFAULT, AM_HANDLE_NULL);
    if (lst == NULL) return native_push_null(proc);
    {
        const am_float_t vals[4] = {
            (am_float_t)gfx_font_char_advance(id, (uint32_t)'i'),
            (am_float_t)gfx_font_char_advance(id, (uint32_t)0x4E2D),
            (am_float_t)gfx_font_line_height(id),
            (am_float_t)gfx_font_baseline(id),
        };
        int32_t k;
        for (k = 0; k < 4; k++) {
            am_list_t *grown = am_list_push(proc->heap_alloc, lst, am_make_value_of_float(vals[k]));
            if (grown == NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
            lst = grown;
        }
    }
    lhd = am_heap_alloc_handle(proc->vm_alloc, proc->heap_alloc, proc->heap);
    if (lhd == AM_HANDLE_NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
    if (am_heap_set(proc->vm_alloc, proc->heap_alloc, proc->heap, lhd,
                    am_make_value_of_ptr((am_object_t *)lst)) != 0) {
        am_list_destroy(proc->heap_alloc, lst);
        am_heap_free_handle(proc->vm_alloc, proc->heap_alloc, proc->heap, lhd);
        return native_push_null(proc);
    }
    if (am_process_push_operand(proc, am_make_value_of_handle(lhd)) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// (Gfx.set_font_role role) : Boolean —— 0 = 小号、1 = 中号、2 = 大号（按逻辑分辨率预置）
int32_t am_native_Gfx_set_font_role(am_runtime_t *rt, am_process_t *proc) {
    int32_t role = 0;
    (void)rt;
    if (!native_pop_int(proc, &role)) return -1;
    if (role < 0 || role >= (int32_t)FONT_ROLE_COUNT) {
        if (am_process_push_operand(proc, AM_VALUE_FALSE) != 0) return -1;
        am_process_step(proc);
        return 0;
    }
    s_font_id = GFX_FONT_SMALL + (uint32_t)role;
    if (am_process_push_operand(proc, AM_VALUE_TRUE) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// (Gfx.font_px id) : Number —— 该字体 id 当前解析出的像素字号（0 = 点阵/非法）
int32_t am_native_Gfx_font_px(am_runtime_t *rt, am_process_t *proc) {
    int32_t id = 0;
    (void)rt;
    if (!native_pop_int(proc, &id)) return -1;
    if (id < 0 || !native_font_id_valid((uint32_t)id)) return native_push_number(proc, 0.0f);
    return native_push_number(proc, (am_float_t)gfx_font_native_size((uint32_t)id));
}

// ===============================================================================
// (Gfx.draw_text_centered font text cx cy red green blue mode) : #undefined
// —— 以 (cx,cy) 为行框中心绘制一行文本（= C 版 gfx_font_draw_text_centered）。
int32_t am_native_Gfx_draw_text_centered(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    int32_t mode, b, gc, r, cy, cx, font_id;
    am_wstring_t *ws;
    if (!native_pop_int(proc, &mode)) return -1;
    if (!native_pop_int(proc, &b))    return -1;
    if (!native_pop_int(proc, &gc))   return -1;
    if (!native_pop_int(proc, &r))    return -1;
    if (!native_pop_int(proc, &cy))   return -1;
    if (!native_pop_int(proc, &cx))   return -1;
    if (!native_pop_wstring(proc, &ws)) return -1;
    if (!native_pop_int(proc, &font_id)) return -1;
    wchar_t *text = wstring_to_buffer(proc, ws);
    if (text != NULL) {
        gfx_font_draw_text_centered(g, (uint32_t)font_id, text, cx, cy,
                                    (uint8_t)r, (uint8_t)gc, (uint8_t)b, (uint8_t)mode);
        am_free(proc->heap_alloc, text);
    }
    return native_statement_done(proc);
}

// (Gfx.draw_text text x:Number y:Number red:Number green:Number blue:Number) : #undefined
// —— 在 (x, y) 处画一行文本；y 是**墨迹顶**（行内文字的视觉顶边，三种字模一致，
//    见上方 native_text_top_gap 的说明），不是字模行框顶。超宽部分按图形层规则截断。
int32_t am_native_Gfx_draw_text(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    uint8_t b, gc, r;
    int32_t y, x;
    am_wstring_t *ws;
    if (!native_pop_color(proc, &b))  return -1;
    if (!native_pop_color(proc, &gc)) return -1;
    if (!native_pop_color(proc, &r))  return -1;
    if (!native_pop_int(proc, &y))    return -1;
    if (!native_pop_int(proc, &x))    return -1;
    if (!native_pop_wstring(proc, &ws)) return -1;

    wchar_t *text = wstring_to_buffer(proc, ws);
    if (text != NULL) {
        gfx_font_draw_text(g, s_font_id, text, x,
                           y - native_text_top_gap(s_font_id), r, gc, b, 1);
        am_free(proc->heap_alloc, text);
    }
    return native_statement_done(proc);
}


int32_t am_native_Gfx_refresh(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    (void)proc;
    gfx_refresh(g);
    return native_statement_done(proc);
}

int32_t am_native_Gfx_scroll_up(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    int32_t rows = 0;
    if (g == NULL) return -1;
    if (!native_pop_int(proc, &rows)) return -1;
    gfx_scroll_up(g, rows);   // 内部自行处理越界（rows<=0 或 >= 画布高度时空操作）
    return native_statement_done(proc);
}


// (Gfx.get_pixel x:Number y:Number) : List | #null —— 读帧缓冲某像素
//   返回 (r g b)（0..255 的三元列表）；越界/无颜色模式返回 #null。
//   用途：让 Scheme 能"读回"屏幕上已画好的像素（见 graphics.h 的读回说明）。
int32_t am_native_Gfx_get_pixel(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    int32_t y = 0, x = 0;
    uint8_t rgb[3];
    am_float_t vals[3];
    if (g == NULL) return -1;
    if (!native_pop_int(proc, &y)) return -1;
    if (!native_pop_int(proc, &x)) return -1;
    if (x < 0 || y < 0) return native_push_null(proc);
    if (gfx_read_pixel(g, (uint32_t)x, (uint32_t)y, rgb) != 0) return native_push_null(proc);
    vals[0] = (am_float_t)rgb[0];
    vals[1] = (am_float_t)rgb[1];
    vals[2] = (am_float_t)rgb[2];
    return native_push_number_list(proc, vals, 3);
}

// (Gfx.read_row y:Number) : List | #null —— 读帧缓冲一整行
//   返回长度 width*3 的扁平列表 (r g b r g b …)，颜色 0..255；越界返回 #null。
//   一次调用取一行（而不是逐像素取），是为了让"把整屏读回 Scheme"这类用法只花
//   一次 native 调用/行 —— 本工程 app/glass.scm 启动时用它自建底图 mip 链。
int32_t am_native_Gfx_read_row(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    int32_t y = 0;
    if (g == NULL) return -1;
    if (!native_pop_int(proc, &y)) return -1;
    if (y < 0 || (uint32_t)y >= g->height) return native_push_null(proc);
    size_t n = (size_t)g->width * 3u;
    uint8_t *buf = (uint8_t *)platform_malloc(n);
    if (buf == NULL) return native_push_null(proc);
    if (gfx_read_row(g, (uint32_t)y, buf) != 0) {
        free(buf);
        return native_push_null(proc);
    }
    am_list_t *lst = am_list_create(proc->heap_alloc, n, AM_LIST_TYPE_DEFAULT, AM_HANDLE_NULL);
    if (lst == NULL) { free(buf); return native_push_null(proc); }
    for (size_t i = 0; i < n; i++) {
        am_list_t *grown = am_list_push(proc->heap_alloc, lst, am_make_value_of_float((am_float_t)buf[i]));
        if (grown == NULL) { free(buf); am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
        lst = grown;
    }
    free(buf);
    am_handle_t lhd = am_heap_alloc_handle(proc->vm_alloc, proc->heap_alloc, proc->heap);
    if (lhd == AM_HANDLE_NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
    if (am_heap_set(proc->vm_alloc, proc->heap_alloc, proc->heap, lhd,
                    am_make_value_of_ptr((am_object_t *)lst)) != 0) {
        am_list_destroy(proc->heap_alloc, lst);
        am_heap_free_handle(proc->vm_alloc, proc->heap_alloc, proc->heap, lhd);
        return native_push_null(proc);
    }
    if (am_process_push_operand(proc, am_make_value_of_handle(lhd)) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// ===============================================================================
// 库注册表
// ===============================================================================

// (Gfx.image_size path:String) : (宽 高) | #null
// 只读文件头取原始尺寸（stbi_info），不解码像素 —— 供排版阶段算缩放与行高。
// (Gfx.image_size path:String) : (宽 高) | #null
// 只读文件头取原始尺寸（stbi_info），不解码像素 —— 供排版阶段算缩放与行高。
int32_t am_native_Gfx_image_size(am_runtime_t *rt, am_process_t *proc) {
    am_wstring_t *ws = NULL;
    char path[256];
    uint32_t w = 0, h = 0;
    (void)rt;

    if (!native_pop_wstring(proc, &ws)) return -1;
    if (!native_resolve_path(ws, path, sizeof path)) return native_push_null(proc);
    if (gfx_image_info(path, &w, &h) != 0) return native_push_null(proc);
    return native_push_pair(proc, (am_float_t)w, (am_float_t)h);
}

// (Gfx.draw_image path:String x:Number y:Number w:Number h:Number) : Boolean
// 从文件读图、缩放到 (w,h) 并绘制（宿主侧带 LRU 缓存；像素不进解释器堆）。
// 失败（路径非法/文件缺失/解码失败/尺寸非法）返回 #f —— 调用方据此画占位框。
int32_t am_native_Gfx_draw_image(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    am_wstring_t *ws = NULL;
    char path[256];
    int32_t h = 0, w = 0, y = 0, x = 0;
    if (g == NULL) return -1;

    if (!native_pop_int(proc, &h)) return -1;
    if (!native_pop_int(proc, &w)) return -1;
    if (!native_pop_int(proc, &y)) return -1;
    if (!native_pop_int(proc, &x)) return -1;
    if (!native_pop_wstring(proc, &ws)) return -1;

    if (w <= 0 || h <= 0) {
        if (am_process_push_operand(proc, AM_VALUE_FALSE) != 0) return -1;
        am_process_step(proc);
        return 0;
    }
    if (!native_resolve_path(ws, path, sizeof path)) {
        if (am_process_push_operand(proc, AM_VALUE_FALSE) != 0) return -1;
        am_process_step(proc);
        return 0;
    }
    if (gfx_draw_image(g, path, (uint32_t)x, (uint32_t)y, (uint32_t)w, (uint32_t)h, 0) != 0) {
        if (am_process_push_operand(proc, AM_VALUE_FALSE) != 0) return -1;
        am_process_step(proc);
        return 0;
    }
    if (am_process_push_operand(proc, AM_VALUE_TRUE) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// (Gfx.draw_image_region path:String sx:Number sy:Number sw:Number sh:Number
//                        dx:Number dy:Number dw:Number dh:Number) : Boolean
// —— 从图集文件的源矩形 (sx,sy,sw,sh) 裁剪并缩放到屏幕矩形 (dx,dy,dw,dh)。
//    整张图集解码一次常驻宿主侧缓存（按路径 LRU，与 draw_image 的缩放结果缓存独立），
//    之后只做裁剪与缩放，不再读盘/解码。RGB 直写语义同 draw_image（忽略 alpha，
//    适合不透明图块与已预叠底色的玩家精灵）。失败返回 #f。
int32_t am_native_Gfx_draw_image_region(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    am_wstring_t *ws = NULL;
    char path[256];
    int32_t dh = 0, dw = 0, dy = 0, dx = 0;
    int32_t sh = 0, sw = 0, sy = 0, sx = 0;
    if (g == NULL) return -1;

    if (!native_pop_int(proc, &dh)) return -1;
    if (!native_pop_int(proc, &dw)) return -1;
    if (!native_pop_int(proc, &dy)) return -1;
    if (!native_pop_int(proc, &dx)) return -1;
    if (!native_pop_int(proc, &sh)) return -1;
    if (!native_pop_int(proc, &sw)) return -1;
    if (!native_pop_int(proc, &sy)) return -1;
    if (!native_pop_int(proc, &sx)) return -1;
    if (!native_pop_wstring(proc, &ws)) return -1;

    if (sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) {
        if (am_process_push_operand(proc, AM_VALUE_FALSE) != 0) return -1;
        am_process_step(proc);
        return 0;
    }
    if (!native_resolve_path(ws, path, sizeof path)) {
        if (am_process_push_operand(proc, AM_VALUE_FALSE) != 0) return -1;
        am_process_step(proc);
        return 0;
    }
    if (gfx_draw_image_region(g, path, sx, sy, sw, sh, dx, dy, dw, dh) != 0) {
        if (am_process_push_operand(proc, AM_VALUE_FALSE) != 0) return -1;
        am_process_step(proc);
        return 0;
    }
    if (am_process_push_operand(proc, AM_VALUE_TRUE) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// (Gfx.draw_image_refract path:String x:Number y:Number w:Number h:Number
//                         grid_w:Number grid_h:Number height:List strength:Number) : Boolean
// —— **高度场折射**：把图像缩放到 (w,h) 后，按 grid_w×grid_h 的**高度场**（水位/振幅
//    栅格，行优先，0 = 平静水面）对每个像素做折射位移采样：
//        src = dst - strength · ∇h        （∇h 为逐格中心差分，双线性插值到像素）
//    偏移由水面法向（高度场梯度）决定，故圆形波纹的折射纹样**圆形对称于波源**，
//    与波源在屏幕何处无关（详见 graphics.h 的 gfx_draw_image_refract）。
//    height 为行优先的 grid_w*grid_h 个数值；像素全部在宿主侧处理（不进解释器堆）。
//    失败（列表长度不足/参数非法/读文件/解码失败）返回 #f。
// 布尔收尾的前置声明（定义在册表区之间，draw_image_refract 先用到）
static int32_t native_push_bool(am_process_t *proc, bool v);

int32_t am_native_Gfx_draw_image_refract(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    am_wstring_t *ws = NULL;
    am_list_t *height = NULL;
    char path[256];
    am_float_t strength = 0.0f;
    int32_t gh = 0, grid_w = 0, h = 0, w = 0, y = 0, x = 0;
    if (g == NULL) return -1;

    if (!native_pop_number(proc, &strength)) return -1;
    if (!native_pop_list(proc, &height)) return -1;
    if (!native_pop_int(proc, &gh)) return -1;
    if (!native_pop_int(proc, &grid_w)) return -1;
    if (!native_pop_int(proc, &h)) return -1;
    if (!native_pop_int(proc, &w)) return -1;
    if (!native_pop_int(proc, &y)) return -1;
    if (!native_pop_int(proc, &x)) return -1;
    if (!native_pop_wstring(proc, &ws)) return -1;

    if (w <= 0 || h <= 0 || grid_w <= 0 || gh <= 0) return native_push_bool(proc, false);
    if (!(strength > 0.0f)) return native_push_bool(proc, false);
    if (!native_resolve_path(ws, path, sizeof path)) return native_push_bool(proc, false);

    size_t cells = (size_t)grid_w * (size_t)gh;
    if (height == NULL || height->length < cells) return native_push_bool(proc, false);

    float *buf = native_warp_disp_scratch(cells);
    if (buf == NULL) return native_push_bool(proc, false);
    for (size_t i = 0; i < cells; i++) {
        am_float_t one;
        if (!native_list_float(height->children[i], &one)) return native_push_bool(proc, false);
        buf[i] = (float)one;
    }

    if (gfx_draw_image_refract(g, path, (uint32_t)x, (uint32_t)y, (uint32_t)w, (uint32_t)h,
                               (uint32_t)grid_w, (uint32_t)gh, buf, (float)strength) != 0) {
        return native_push_bool(proc, false);
    }
    return native_push_bool(proc, true);
}

// (Gfx.sprite_info path:String) : List | #null
// —— 透明背景贴图的**原始尺寸** (宽 高)。内部会解码一次并常驻缓存（后续 draw_sprite
//    直接命中缓存），因此也用作「进入场景时预热贴图」的手段；失败返回 #null。
int32_t am_native_Gfx_sprite_info(am_runtime_t *rt, am_process_t *proc) {
    am_wstring_t *ws = NULL;
    char path[256];
    int32_t w = 0, h = 0;
    (void)rt;

    if (!native_pop_wstring(proc, &ws)) return -1;
    if (!native_resolve_path(ws, path, sizeof path)) return native_push_null(proc);
    if (gfx_sprite_info(path, &w, &h) != 0) return native_push_null(proc);
    return native_push_pair(proc, (am_float_t)w, (am_float_t)h);
}

// 布尔收尾：压 #t/#f 并推进 PC（值型函数 N1）。
static int32_t native_push_bool(am_process_t *proc, bool v) {
    if (am_process_push_operand(proc, v ? AM_VALUE_TRUE : AM_VALUE_FALSE) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// (Gfx.draw_sprite path:String cx:Number cy:Number) : Boolean
// —— 把透明背景 PNG 按**原始尺寸**、以 (cx,cy) 为**中心** alpha 混合绘制。
//    与 draw_image 的区别：不缩放、保留 alpha（精灵/图标用这个）。
//    失败（路径非法/文件缺失/解码失败）返回 #f。
int32_t am_native_Gfx_draw_sprite(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    am_wstring_t *ws = NULL;
    char path[256];
    int32_t cy = 0, cx = 0;
    if (g == NULL) return -1;

    if (!native_pop_int(proc, &cy)) return -1;
    if (!native_pop_int(proc, &cx)) return -1;
    if (!native_pop_wstring(proc, &ws)) return -1;
    if (!native_resolve_path(ws, path, sizeof path)) return native_push_bool(proc, false);
    return native_push_bool(proc, gfx_draw_sprite(g, path, cx, cy) == 0);
}

// (Gfx.draw_sprite_rotated path:String px:Number py:Number angle:Number) : Boolean
// —— 以 (px,py) 为枢轴（贴图**上缘横向中点**）旋转 angle 弧度（屏幕坐标系，y 轴向下）
//    绘制贴图，使贴图竖直轴线与绳/杆方向对齐。黄金矿工的钩爪用它。
int32_t am_native_Gfx_draw_sprite_rotated(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    am_wstring_t *ws = NULL;
    char path[256];
    am_float_t angle = 0.0f;
    int32_t py = 0, px = 0;
    if (g == NULL) return -1;

    if (!native_pop_number(proc, &angle)) return -1;
    if (!native_pop_int(proc, &py)) return -1;
    if (!native_pop_int(proc, &px)) return -1;
    if (!native_pop_wstring(proc, &ws)) return -1;
    if (!native_resolve_path(ws, path, sizeof path)) return native_push_bool(proc, false);
    return native_push_bool(proc, gfx_draw_sprite_rotated(g, path, px, py, (float)angle) == 0);
}

// (Gfx.set_font id:Number) : Boolean
// —— 选择 Gfx.draw_text 使用的字模：0 = 12px 二值点阵、1 = 12px 抗锯齿、2 = 16px 抗锯齿、
//    3 = 24px、4 = 32px、5 = 18px、6 = 36px 抗锯齿（MiSans 备用字号）。
//    非法 id 返回 #f（软失败，不报错）。字模影响**行高与步进**，调用方切换后应按
//    (Gfx.font_info id) 重新排版（见 app/markdown.scm 的 apply_font）。
int32_t am_native_Gfx_set_font(am_runtime_t *rt, am_process_t *proc) {
    int32_t id = 0;
    (void)rt;
    if (!native_pop_int(proc, &id)) return -1;
    if (id < 0 || !native_font_id_valid((uint32_t)id)) {
        if (am_process_push_operand(proc, AM_VALUE_FALSE) != 0) return -1;
        am_process_step(proc);
        return 0;
    }
    s_font_id = (uint32_t)id;
    if (am_process_push_operand(proc, AM_VALUE_TRUE) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// (Gfx.get_font) : Number
// —— 当前 Gfx.draw_text 使用的字模 id（0/1/2）。只读，供 App 自检与回归台断言
//    "跨 App 不串扰"（见 tools/e2e/browser/regress_font_isolation.js）。
int32_t am_native_Gfx_get_font(am_runtime_t *rt, am_process_t *proc) {
    (void)rt;
    return native_push_number(proc, (am_float_t)s_font_id);
}

// (Gfx.font_info id:Number) : List | #null
// —— 该字模的 (半角步进 全角步进 行高 基线)；id 非法返回 #null。
//    排版端拿它算折行宽度与行高（见 md_layout 的 set_font_metrics）。
//    注意：这里的「基线」是**字模自身**的度量（行顶→基线），与 (Gfx.draw_text) 的 y 参数
//    不是同一个参照：后者是墨迹顶（= 基线 − CJK 基线上高，见 native_text_top_gap）。
int32_t am_native_Gfx_font_info(am_runtime_t *rt, am_process_t *proc) {
    int32_t id = 0;
    am_list_t *lst;
    am_handle_t lhd;
    (void)rt;
    if (!native_pop_int(proc, &id)) return -1;
    if (id < 0 || !native_font_id_valid((uint32_t)id)) return native_push_null(proc);

    lst = am_list_create(proc->heap_alloc, 4, AM_LIST_TYPE_DEFAULT, AM_HANDLE_NULL);
    if (lst == NULL) return native_push_null(proc);
    am_list_t *grown = am_list_push(proc->heap_alloc, lst,
        am_make_value_of_float((am_float_t)gfx_font_char_advance((uint32_t)id, (uint32_t)'i')));
    if (grown == NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
    lst = grown;
    grown = am_list_push(proc->heap_alloc, lst,
        am_make_value_of_float((am_float_t)gfx_font_char_advance((uint32_t)id, (uint32_t)0x4E2D)));
    if (grown == NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
    lst = grown;
    grown = am_list_push(proc->heap_alloc, lst,
        am_make_value_of_float((am_float_t)gfx_font_line_height((uint32_t)id)));
    if (grown == NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
    lst = grown;
    grown = am_list_push(proc->heap_alloc, lst,
        am_make_value_of_float((am_float_t)gfx_font_baseline((uint32_t)id)));
    if (grown == NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
    lst = grown;

    lhd = am_heap_alloc_handle(proc->vm_alloc, proc->heap_alloc, proc->heap);
    if (lhd == AM_HANDLE_NULL) { am_list_destroy(proc->heap_alloc, lst); return native_push_null(proc); }
    if (am_heap_set(proc->vm_alloc, proc->heap_alloc, proc->heap, lhd,
                    am_make_value_of_ptr((am_object_t *)lst)) != 0) {
        am_list_destroy(proc->heap_alloc, lst);
        am_heap_free_handle(proc->vm_alloc, proc->heap_alloc, proc->heap, lhd);
        return native_push_null(proc);
    }
    if (am_process_push_operand(proc, am_make_value_of_handle(lhd)) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// (Gfx.glyph_metrics font:Number cp:Number) : List | #null
// —— 单字形度量 (步进 基线上高 基线下深 位图宽 左侧留白)，均为**字模单位**
//    （12px 字模的 em = 12，16px 字模的 em = 16）；font 非法返回 #null。
//    缺字时：第 1 项为回退字符步进，其余为 0，返回值本身仍是一个 5 元列表（调用方
//    用 “位图宽 = 0” 判缺字；数学排版模块据此改用矢量符号表或 '?' 兵底）。
int32_t am_native_Gfx_glyph_metrics(am_runtime_t *rt, am_process_t *proc) {
    int32_t cp = 0, id = 0;
    float adv = 0.0f, asc = 0.0f, desc = 0.0f, gw = 0.0f, lsb = 0.0f;
    am_float_t vals[5];
    (void)rt;
    if (!native_pop_int(proc, &cp)) return -1;
    if (!native_pop_int(proc, &id)) return -1;
    if (id < 0 || !native_font_id_valid((uint32_t)id)) return native_push_null(proc);
    gfx_font_glyph_metrics((uint32_t)id, (uint32_t)cp, &adv, &asc, &desc, &gw, &lsb);
    vals[0] = (am_float_t)adv;
    vals[1] = (am_float_t)asc;
    vals[2] = (am_float_t)desc;
    vals[3] = (am_float_t)gw;
    vals[4] = (am_float_t)lsb;
    return native_push_number_list(proc, vals, 5);
}

// (Gfx.draw_glyph font:Number cp:Number penx:Number baseliney:Number em:Number
//                sx:Number sy:Number shear:Number bold:Number r g b) : Number
// —— 以 (penx, baseliney) 为笔位/基线绘制一个可缩放字形（数学排版用，语义见
//    graphics.h 的 gfx_font_draw_glyph_scaled）：em 为目标字号（px），sx/sy 为相对该
//    字模原生尺寸的横/纵拉伸（1 = 不变），shear 为切变（0.2 ≈ 数学斜体），bold 非 0
//    时加粗。返回笔位步进（px）；缺字返回 0 且不绘制。
int32_t am_native_Gfx_draw_glyph(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    am_float_t shear = 0.0f, sx = 1.0f, sy = 1.0f, em = 0.0f, by = 0.0f, px = 0.0f;
    int32_t blue = 0, green = 0, red = 0, bold = 0, cp = 0, id = 0;
    int32_t adv;
    if (g == NULL) return -1;
    if (!native_pop_int(proc, &blue)) return -1;
    if (!native_pop_int(proc, &green)) return -1;
    if (!native_pop_int(proc, &red)) return -1;
    if (!native_pop_int(proc, &bold)) return -1;
    if (!native_pop_number(proc, &shear)) return -1;
    if (!native_pop_number(proc, &sy)) return -1;
    if (!native_pop_number(proc, &sx)) return -1;
    if (!native_pop_number(proc, &em)) return -1;
    if (!native_pop_number(proc, &by)) return -1;
    if (!native_pop_number(proc, &px)) return -1;
    if (!native_pop_int(proc, &cp)) return -1;
    if (!native_pop_int(proc, &id)) return -1;
    adv = (int32_t)(gfx_font_draw_glyph_scaled(g, (uint32_t)id, (uint32_t)cp,
                                               (float)px, (float)by, (float)em,
                                               (float)sx, (float)sy, (float)shear,
                                               bold != 0,
                                               (uint8_t)(red < 0 ? 0 : (red > 255 ? 255 : red)),
                                               (uint8_t)(green < 0 ? 0 : (green > 255 ? 255 : green)),
                                               (uint8_t)(blue < 0 ? 0 : (blue > 255 ? 255 : blue))) + 0.5f);
    return native_push_number(proc, (am_float_t)adv);
}

// (Gfx.set_clip x:Number y:Number w:Number h:Number) : #undefined
// —— 设直裁剪矩形（自动与屏幕求交）。此后所有绘制（含 draw_glyph 的重采样、
//    fill_rect / fill_circle）均只落在矩形内，供“公式视口”滚动/缩放时遮住溢出部分。
//    调用方必须成对使用 (Gfx.reset_clip)（见 app/lib/tex_draw.scm）。
int32_t am_native_Gfx_set_clip(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    int32_t h = 0, w = 0, y = 0, x = 0;
    if (g == NULL) return -1;
    if (!native_pop_int(proc, &h)) return -1;
    if (!native_pop_int(proc, &w)) return -1;
    if (!native_pop_int(proc, &y)) return -1;
    if (!native_pop_int(proc, &x)) return -1;
    gfx_set_clip(g, x, y, w, h);
    return native_statement_done(proc);
}

// (Gfx.reset_clip) : #undefined —— 恢复整屏裁剪矩形
int32_t am_native_Gfx_reset_clip(am_runtime_t *rt, am_process_t *proc) {
    Nano_GFX *g = native_gfx(rt);
    if (g == NULL) return -1;
    gfx_reset_clip(g);
    return native_statement_done(proc);
}

static const am_native_func_entry_t am_native_Gfx_funcs[] = {
    { L"width",       am_native_Gfx_width },
    { L"height",      am_native_Gfx_height },
    { L"clear",       am_native_Gfx_clear },
    { L"fill_white",  am_native_Gfx_fill_white },
    { L"set_pixel",   am_native_Gfx_set_pixel },
    { L"draw_point",  am_native_Gfx_draw_point },
    { L"draw_line",   am_native_Gfx_draw_line },
    { L"draw_line_aa", am_native_Gfx_draw_line_aa },
    { L"draw_line_aa_mode", am_native_Gfx_draw_line_aa_mode },
    { L"fill_rect",   am_native_Gfx_fill_rect },
    { L"draw_rect",   am_native_Gfx_draw_rect },
    { L"draw_circle", am_native_Gfx_draw_circle },
    { L"fill_circle", am_native_Gfx_fill_circle },
    { L"fill_circle_aa", am_native_Gfx_fill_circle_aa },
    { L"fill_dot_aa", am_native_Gfx_fill_dot_aa },
    { L"fill_dot_aa_mode", am_native_Gfx_fill_dot_aa_mode },
    { L"fill_glow_aa", am_native_Gfx_fill_glow_aa },
    { L"fill_glow_aa_add", am_native_Gfx_fill_glow_aa_add },
    { L"draw_triangle", am_native_Gfx_draw_triangle },
    { L"draw_text",   am_native_Gfx_draw_text },
    { L"draw_text_px", am_native_Gfx_draw_text_px },
    { L"draw_text_px_w", am_native_Gfx_draw_text_px_w },
    { L"rounded_rect", am_native_Gfx_rounded_rect },
    { L"draw_text_centered", am_native_Gfx_draw_text_centered },
    { L"draw_text_centered_px", am_native_Gfx_draw_text_centered_px },
    { L"draw_text_centered_px_w", am_native_Gfx_draw_text_centered_px_w },
    { L"text_width_px", am_native_Gfx_text_width_px },
    { L"text_width_px_w", am_native_Gfx_text_width_px_w },
    { L"font_info_px", am_native_Gfx_font_info_px },
    { L"font_info_px_w", am_native_Gfx_font_info_px_w },
    { L"font_bold",   am_native_Gfx_font_bold },
    { L"font_is_bold", am_native_Gfx_font_is_bold },
    { L"font_px",     am_native_Gfx_font_px },
    { L"font_role_px", am_native_Gfx_font_role_px },
    { L"line_height", am_native_Gfx_line_height },
    { L"baseline",    am_native_Gfx_baseline },
    { L"font_locked", am_native_Gfx_font_locked },
    { L"set_font_role", am_native_Gfx_set_font_role },
    { L"set_font",    am_native_Gfx_set_font },
    { L"get_font",    am_native_Gfx_get_font },
    { L"font_info",   am_native_Gfx_font_info },
    { L"glyph_metrics", am_native_Gfx_glyph_metrics },
    { L"draw_glyph",  am_native_Gfx_draw_glyph },
    { L"set_clip",    am_native_Gfx_set_clip },
    { L"reset_clip",  am_native_Gfx_reset_clip },
    { L"get_pixel",   am_native_Gfx_get_pixel },
    { L"read_row",    am_native_Gfx_read_row },
    { L"image_size",  am_native_Gfx_image_size },
    { L"draw_image",  am_native_Gfx_draw_image },
    { L"draw_image_region", am_native_Gfx_draw_image_region },
    { L"draw_image_refract", am_native_Gfx_draw_image_refract },
    { L"sprite_info", am_native_Gfx_sprite_info },
    { L"draw_sprite", am_native_Gfx_draw_sprite },
    { L"draw_sprite_rotated", am_native_Gfx_draw_sprite_rotated },
    { L"refresh",     am_native_Gfx_refresh },
    { L"scroll_up",   am_native_Gfx_scroll_up },
};

const am_native_lib_entry_t am_native_Gfx_lib = {
    L"Gfx",
    am_native_Gfx_funcs,
    sizeof(am_native_Gfx_funcs) / sizeof(am_native_Gfx_funcs[0])
};
