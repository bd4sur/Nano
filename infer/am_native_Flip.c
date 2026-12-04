////////////////////////////////////////////////////////////////////////////
//  Native Library : Flip —— 设计说明见 am_native_Flip.h
//
//  本文件只做四件事：
//    1) 把 Scheme 传来的数值参数翻成 flip.c 的 C 参数（零参数校验之外不做任何决定）；
//    2) 记住 init 时给的场景参数（世界尺寸 / 分辨率），step 只带每帧变化的量；
//    3) 把 step 之后的上下腔粒子数缓存成两个只读访问器（避免每帧分配列表）；
//    4) 提供两个宿主出口：set_vibration（= C 版 ui_flip.c 的报警马达）与宿主题查询。
//
//  **本库不含任何 UI 概念**：不画沙漏实体、不画控件、不决定颜色（颜色风格是 flip.c
//  的纯渲染参数，Scheme 侧直接调 Flip.color）。
////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "am_native_Flip.h"
#include "am_native_Gfx.h"

#include "flip.h"
#include "graphics.h"
#include "platform.h"   // set_vibration

// init 时记住的场景参数（step 每帧复用；C 版 ui_flip.c 也是每次渲染都传同一份常量）
static float   s_pool_w = 4.0f / 3.0f;
static float   s_pool_h = 1.0f;
static int32_t s_resolution = 24;

// 上一次 step 的上下腔粒子数（flip.c 的 count_particle 输出）
static int32_t s_upper = 0;
static int32_t s_lower = 0;

// 宿主全局主题（0=深色 1=浅色）
static int32_t s_is_light = 0;

// ===============================================================================
// 操作数栈辅助（与 am_native_Raster.c / am_native_Gfx.c 同一套写法）
// ===============================================================================

static bool native_pop_number(am_process_t *proc, am_float_t *out) {
    am_value_t v = am_process_pop_operand(proc);
    if (v == (am_value_t)UINTPTR_MAX) return false;
    if (am_value_is_float(v)) { *out = am_value_to_float(v); return true; }
    if (am_value_is_int(v))   { *out = (am_float_t)am_value_to_int(v); return true; }
    if (am_value_is_uint(v))  { *out = (am_float_t)am_value_to_uint(v); return true; }
    return false;
}

static bool native_pop_int(am_process_t *proc, int32_t *out) {
    am_float_t f = 0.0f;
    if (!native_pop_number(proc, &f)) return false;
    if (isnan(f)) return false;
    if (f > 2147483647.0f)  f = 2147483647.0f;
    if (f < -2147483648.0f) f = -2147483648.0f;
    *out = (int32_t)f;
    return true;
}

// 语句型收尾：压 1 个 #undefined 再推进 PC（契约 N2）
static int32_t native_statement_done(am_process_t *proc) {
    if (am_process_push_operand(proc, AM_VALUE_UNDEFINED) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// 值型收尾：压 1 个无符号整数再推进 PC
static int32_t native_push_uint(am_process_t *proc, uint32_t v) {
    if (am_process_push_operand(proc, am_make_value_of_uint((am_uint_t)v)) != 0) return -1;
    am_process_step(proc);
    return 0;
}

// ===============================================================================
// Scheme 可见过程
// ===============================================================================

int32_t am_native_Flip_init(am_runtime_t *rt, am_process_t *proc) {
    int32_t hourglass = 0;
    am_float_t seed = 0.0f;
    int32_t resolution = 0;
    am_float_t pool_h = 0.0f;
    am_float_t pool_w = 0.0f;

    (void)rt;
    // 参数从右往左弹（与宿主栈顺序一致）
    if (!native_pop_int(proc, &hourglass))       return -1;
    if (!native_pop_number(proc, &seed))         return -1;
    if (!native_pop_int(proc, &resolution))      return -1;
    if (!native_pop_number(proc, &pool_h))       return -1;
    if (!native_pop_number(proc, &pool_w))       return -1;

    if (!(pool_w > 0.0f)) pool_w = 4.0f / 3.0f;
    if (!(pool_h > 0.0f)) pool_h = 1.0f;
    if (resolution < 4) resolution = 4;
    if (resolution > 256) resolution = 256;

    s_pool_w = (float)pool_w;
    s_pool_h = (float)pool_h;
    s_resolution = resolution;
    s_upper = 0;
    s_lower = 0;

    // seed 是 uint64：Scheme 数值在 32 位宿主上只有 27 位逻辑宽度，故只用其低位——
    // 它只影响瓶颈节流的伪随机释放节奏，取低位完全够用（C 版用宿主毫秒时间戳）。
    uint64_t s = (uint64_t)(uint32_t)(int64_t)seed;
    flip_init(s_pool_w, s_pool_h, s_resolution, s, hourglass != 0 ? 1 : 0);

    return native_statement_done(proc);
}

int32_t am_native_Flip_step(am_runtime_t *rt, am_process_t *proc) {
    int32_t vh = 0, vw = 0, vy = 0, vx = 0;
    int32_t throttle = 0, show_grid = 0, show_particles = 0;
    int32_t separate = 0, compensate = 0;
    am_float_t over_relaxation = 0.0f;
    int32_t particle_iters = 0, pressure_iters = 0;
    am_float_t flip_ratio = 0.0f, dt = 0.0f;
    am_float_t gravity_y = 0.0f, gravity_x = 0.0f;
    Nano_GFX *g = NULL;

    // 参数从右往左弹
    if (!native_pop_int(proc, &vh))               return -1;
    if (!native_pop_int(proc, &vw))               return -1;
    if (!native_pop_int(proc, &vy))               return -1;
    if (!native_pop_int(proc, &vx))               return -1;
    if (!native_pop_int(proc, &throttle))         return -1;
    if (!native_pop_int(proc, &show_grid))        return -1;
    if (!native_pop_int(proc, &show_particles))   return -1;
    if (!native_pop_int(proc, &separate))         return -1;
    if (!native_pop_int(proc, &compensate))       return -1;
    if (!native_pop_number(proc, &over_relaxation)) return -1;
    if (!native_pop_int(proc, &particle_iters))   return -1;
    if (!native_pop_int(proc, &pressure_iters))   return -1;
    if (!native_pop_number(proc, &flip_ratio))    return -1;
    if (!native_pop_number(proc, &dt))            return -1;
    if (!native_pop_number(proc, &gravity_y))     return -1;
    if (!native_pop_number(proc, &gravity_x))     return -1;

    g = am_native_gfx_get();
    if (g == NULL) {
        am_runtime_error(rt, L"[Flip] 未绑定绘图目标（宿主未调用 am_native_gfx_bind）\n");
        return -1;
    }
    if (vw < 1 || vh < 1) return native_statement_done(proc);   // 视口不可见：只吃参数不推进

    if (throttle < 0) throttle = 0;
    if (throttle > 100) throttle = 100;
    if (dt < 0.0f) dt = 0.0f;
    if (dt > 0.1f) dt = 0.1f;

    render_flip(g, vx, vy, vw, vh,
                s_pool_w, s_pool_h, s_resolution,
                (float)gravity_x, (float)gravity_y,
                (float)dt, (float)flip_ratio,
                pressure_iters, particle_iters,
                (float)over_relaxation, compensate, separate,
                show_particles, show_grid,
                throttle,
                &s_upper, &s_lower);

    return native_statement_done(proc);
}

int32_t am_native_Flip_upper(am_runtime_t *rt, am_process_t *proc) {
    (void)rt;
    return native_push_uint(proc, (uint32_t)(s_upper < 0 ? 0 : s_upper));
}

int32_t am_native_Flip_lower(am_runtime_t *rt, am_process_t *proc) {
    (void)rt;
    return native_push_uint(proc, (uint32_t)(s_lower < 0 ? 0 : s_lower));
}

int32_t am_native_Flip_color(am_runtime_t *rt, am_process_t *proc) {
    int32_t style = 0;
    (void)rt;
    if (!native_pop_int(proc, &style)) return -1;
    flip_set_color_style(style);
    return native_statement_done(proc);
}

int32_t am_native_Flip_vibrate(am_runtime_t *rt, am_process_t *proc) {
    int32_t level = 0;
    (void)rt;
    if (!native_pop_int(proc, &level)) return -1;
    if (level < 0) level = 0;
    if (level > 255) level = 255;
    set_vibration((uint32_t)level);
    return native_statement_done(proc);
}

int32_t am_native_Flip_theme(am_runtime_t *rt, am_process_t *proc) {
    (void)rt;
    return native_push_uint(proc, (uint32_t)(s_is_light ? 1 : 0));
}

int32_t am_native_Flip_cleanup(am_runtime_t *rt, am_process_t *proc) {
    (void)rt;
    flip_cleanup();
    s_upper = 0;
    s_lower = 0;
    return native_statement_done(proc);
}

// ===============================================================================
// 宿主服务接口
// ===============================================================================

void am_native_flip_set_theme(int32_t is_light) {
    s_is_light = is_light ? 1 : 0;
}

// ===============================================================================
// 库注册表
// ===============================================================================

static const am_native_func_entry_t am_native_Flip_funcs[] = {
    { L"init",    am_native_Flip_init },
    { L"step",    am_native_Flip_step },
    { L"upper",   am_native_Flip_upper },
    { L"lower",   am_native_Flip_lower },
    { L"color",   am_native_Flip_color },
    { L"vibrate", am_native_Flip_vibrate },
    { L"theme",   am_native_Flip_theme },
    { L"cleanup", am_native_Flip_cleanup },
};

const am_native_lib_entry_t am_native_Flip_lib = {
    L"Flip",
    am_native_Flip_funcs,
    sizeof(am_native_Flip_funcs) / sizeof(am_native_Flip_funcs[0])
};
