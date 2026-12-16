// ui_splash.c —— 首屏（splash）信息层：两种样式 × 亮/暗配色
//
// 样式（Global_State.splash_style）：
//   SPLASH_STYLE_BAR  —— 「底栏渐隐」：底部渐隐黑纱/霜白带；左侧大字时间（hh:mm:ss），
//                        竖细线右侧两行（日期·星期 / 农历）；右下「轻触进入」。
//   SPLASH_STYLE_CARD —— 「浮动卡片」：圆角半透明卡片居中贴底；卡内 时间 + 竖线 +
//                        日期/农历；卡片下方居中提示。
// 配色（Global_State.splash_color_style）：
//   SPLASH_COLOR_LIGHT（默认）—— 亮色：霜白遮罩 + 深色文字（适合明亮壁纸）
//   SPLASH_COLOR_DARK         —— 暗色：黑纱 + 白字（适合偏暗壁纸）
//
// 版面基准（2026-12-16 第 3 版）：**以 960×720 下的版面为设计基准**
//   s = min(W / 960, H / 720)          当前屏幕相对基准的比例
//   u(n) = round(n × s)                基准设计值 n（px）→ 当前屏幕像素
//   基准字号：时间 48px / 日期·农历 24px / 提示 24px / 字标 24px（卡片样式 时间 48、日期 30）
//   ⇒ 320×240 时 s=1/3（时间 16px、日期 8px），640×480 时 s=2/3（时间 32、日期 16），
//     960×720 时 s=1（与基准逐像素一致）。时间不会过大，右侧元素永远留得下宽度。
//
// 字号取法：
//   * 矢量字体：用**精确 px**（round(基准 × s)，上限系统最大字号 48）；
//   * 内置（烧录）字模：没有该 px 时取**最接近的档位**（12/16/18/24/32/36 里挑最近的），
//     绝不做字形缩放（不使用 gfx_font_draw_glyph_scaled）。
//   * 字号与用户自定义字号设置无关（不读 font_scale）。
//
// 时间：统一 hh:mm:ss，**按格子定宽**排版（6 个数字格 + 2 个冒号格，格宽 = 该字号下 '8'
//   的步进）⇒ 时间字段宽度只与字号有关，后面元素（竖线/日期/农历）的 x 坐标不会随秒数跳动。
// 冒号：不用字体里的冒号字形，而是按字号与颜色画两个抗锯齿圆点，垂直对称于数字**墨迹盒**；
//   冒号槽宽 ≈ 一个数字格。
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <wchar.h>
#include <math.h>

#include "graphics.h"
#include "ui.h"
#include "ui_app.h"
#include "ui_splash.h"
#include "platform.h"
#include "font_scale.h"
#include "gfx_font_ttf.h"
#include "nongli.h"
#include "utils.h"

// 版面设计基准（与 960×720 下的实测版面一一对应）
#define SP_BASE_W (960)
#define SP_BASE_H (720)

// 时间排版：HH:MM:SS = 6 个数字 + 2 个冒号，共 8 个等宽格子
#define SP_TIME_SLOTS (8)
// 冒号圆点：半径与偏移都按字号/墨高比例取
#define SP_COLON_R_RATIO    (0.072f)
#define SP_COLON_DY_RATIO   (0.195f)

// ---------------------------------------------------------------------------
// 尺寸度量
// ---------------------------------------------------------------------------

typedef struct {
    int32_t W, H;
    float   s;          // 相对 960×720 基准的缩放
    int32_t hero_px;    // 大字时间
    int32_t row_px;     // 日期 / 农历
    int32_t hint_px;    // 「轻触进入」
    int32_t brand_px;   // 「LLOS」字标
} SplashMetrics;

// 基准设计值（960×720 下的 px）→ 当前屏幕像素
static inline int32_t sp_u(const SplashMetrics *m, float base) {
    int32_t v = (int32_t)(base * m->s + 0.5f);
    return (v < 1) ? 1 : v;
}

// ---------------------------------------------------------------------------
// 配色
// ---------------------------------------------------------------------------

typedef struct { uint8_t r, g, b; } SpRGB;
typedef struct {
    SpRGB text;    // 主文字（时间 / 日期）
    SpRGB sub;     // 次级文字
    SpRGB accent;  // 强调色（农历 / 强调条 / 品牌点）
    SpRGB scrim;   // 遮罩基色
    SpRGB card;    // 卡片底色
    int dark;      // 1 = 暗色风格（白字 + 黑纱）
} SpTheme;

static inline SpRGB sp_rgb(uint8_t r, uint8_t g, uint8_t b) { SpRGB c = { r, g, b }; return c; }

static SpTheme sp_theme(Global_State *gs) {
    SpTheme t;
    if (gs->splash_color_style == SPLASH_COLOR_DARK) {
        t.dark = 1;
        t.text = sp_rgb(255, 255, 255);
        t.sub = sp_rgb(233, 236, 239);
        t.accent = sp_rgb(255, 199, 96);    // 暖金
        t.scrim = sp_rgb(10, 12, 14);
        t.card = sp_rgb(10, 12, 14);
    } else {
        t.dark = 0;
        t.text = sp_rgb(22, 24, 26);
        t.sub = sp_rgb(58, 62, 66);
        t.accent = sp_rgb(158, 96, 8);      // 深琥珀（浅底上保对比度）
        t.scrim = sp_rgb(252, 252, 250);
        t.card = sp_rgb(250, 250, 248);
    }
    return t;
}

// ---------------------------------------------------------------------------
// 基础绘制：alpha 混合矩形 / 线 / 渐变遮罩
// ---------------------------------------------------------------------------

static inline uint8_t sp_a(int a, float k) {
    int v = (int)((float)a * k + 0.5f);
    return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v));
}

static void sp_rect(Nano_GFX *g, int32_t x0, int32_t y0, int32_t w, int32_t h,
                    SpRGB c, uint8_t a) {
    if (a == 0 || w <= 0 || h <= 0) return;
    for (int32_t y = y0; y < y0 + h; y++) {
        if (y < 0 || y >= (int32_t)g->height) continue;
        for (int32_t x = x0; x < x0 + w; x++) {
            if (x < 0 || x >= (int32_t)g->width) continue;
            if (a >= 255) gfx_set_pixel(g, (uint32_t)x, (uint32_t)y, c.r, c.g, c.b);
            else gfx_blend_pixel(g, (uint32_t)x, (uint32_t)y, c.r, c.g, c.b, a);
        }
    }
}

static void sp_hline(Nano_GFX *g, int32_t x0, int32_t x1, int32_t y, SpRGB c, uint8_t a) {
    if (a == 0 || y < 0 || y >= (int32_t)g->height) return;
    if (x0 < 0) x0 = 0;
    if (x1 > (int32_t)g->width) x1 = (int32_t)g->width;
    for (int32_t x = x0; x < x1; x++) gfx_blend_pixel(g, (uint32_t)x, (uint32_t)y, c.r, c.g, c.b, a);
}

// 底部渐隐（上透明 → 下最实）
static void sp_scrim_bottom(Nano_GFX *g, int32_t y_top, int32_t y_bot,
                            SpRGB c, uint8_t a_max, float ease) {
    if (y_bot <= y_top) return;
    float span = (float)(y_bot - y_top);
    for (int32_t y = y_top; y < y_bot; y++) {
        float t = (float)(y - y_top) / span;
        if (ease != 1.0f) t = powf(t, ease);
        uint8_t a = (uint8_t)((float)a_max * t + 0.5f);
        if (a) sp_hline(g, 0, (int32_t)g->width, y, c, a);
    }
}

// 顶部渐隐（上最实 → 下透明）
static void sp_scrim_top(Nano_GFX *g, int32_t y_top, int32_t y_bot,
                         SpRGB c, uint8_t a_max, float ease) {
    if (y_bot <= y_top) return;
    float span = (float)(y_bot - y_top);
    for (int32_t y = y_top; y < y_bot; y++) {
        float t = 1.0f - (float)(y - y_top) / span;
        if (ease != 1.0f) t = powf(t, ease);
        uint8_t a = (uint8_t)((float)a_max * t + 0.5f);
        if (a) sp_hline(g, 0, (int32_t)g->width, y, c, a);
    }
}

// ---------------------------------------------------------------------------
// 字体：只取「当前字体真实存在的字号」（不做字形缩放）
//   矢量字体：任意 8..48px 都精确可用；内置字模：只有若干档位（12/16/18/24/32/36）。
// ---------------------------------------------------------------------------

static int sp_native_ok(int32_t px) {
    if (px < 8 || px > FONT_SCALE_MAX_PX) return 0;
    uint32_t font = GFX_FONT_PX((uint32_t)px);
    float adv = 0, asc = 0, desc = 0, gw = 0, lsb = 0;
    if (!gfx_font_glyph_metrics(font, (uint32_t)'8', &adv, &asc, &desc, &gw, &lsb)) return 0;
    return (adv > 0.0f && (asc + desc) > 0.0f) ? 1 : 0;
}

// 目标 px 没有字模时取「最接近的可用档位」（平手取小）；一个都没有就原样返回
static int32_t sp_nearest_native_px(int32_t px) {
    int32_t best = 0, best_d = 0x7fffffff;
    for (int32_t t = 8; t <= FONT_SCALE_MAX_PX; t++) {
        if (!sp_native_ok(t)) continue;
        int32_t d = t - px;
        if (d < 0) d = -d;
        if (d < best_d || (d == best_d && t < best)) { best_d = d; best = t; }
    }
    return (best > 0) ? best : px;
}

// 基准字号 → 实际字号（矢量字体精确 px；内置字模取最近档位；上限系统最大字号）
static int32_t sp_font_px(const SplashMetrics *m, float base_px) {
    int32_t want = (int32_t)(base_px * m->s + 0.5f);
    if (want < 8) want = 8;
    if (want > FONT_SCALE_MAX_PX) want = FONT_SCALE_MAX_PX;
    if (sp_native_ok(want)) return want;
    return sp_nearest_native_px(want);
}

// 比 px 小的最近一个可用字号（0 = 没有更小的）：版面收字号时只落在有字模的档位上
static int32_t sp_prev_native_px(int32_t px) {
    for (int32_t t = px - 1; t >= 8; t--) if (sp_native_ok(t)) return t;
    return 0;
}

// ---------------------------------------------------------------------------
// 文字
// ---------------------------------------------------------------------------

// 按 font id 绘制一行（ls = 额外字距）；返回步进宽度
static int32_t sp_text_f(Nano_GFX *g, uint32_t font, const wchar_t *s, int32_t x, int32_t y_top,
                         SpRGB c, uint8_t a, int32_t ls) {
    if (s == NULL || a == 0) return 0;
    int32_t pen = x;
    size_t n = wcslen(s);
    for (size_t i = 0; i < n; i++) {
        pen += gfx_font_draw_char(g, font, (uint32_t)s[i], pen, y_top, c.r, c.g, c.b, a);
        if (ls != 0 && i + 1 < n) pen += ls;
    }
    return pen - x;
}

static int32_t sp_text_fw(uint32_t font, const wchar_t *s, int32_t ls) {
    if (s == NULL) return 0;
    int32_t w = 0;
    size_t n = wcslen(s);
    for (size_t i = 0; i < n; i++) {
        w += gfx_font_char_advance(font, (uint32_t)s[i]);
        if (ls != 0 && i + 1 < n) w += ls;
    }
    return w;
}

// 「墨迹盒」度量：返回 asc+desc（墨高），out_asc = 基线上方墨高
static int32_t sp_ink_metrics(uint32_t font, float *out_asc, float *out_desc) {
    float adv = 0, asc = 0, desc = 0, gw = 0, lsb = 0;
    int ok = gfx_font_glyph_metrics(font, (uint32_t)'1', &adv, &asc, &desc, &gw, &lsb);
    if (!ok || (asc + desc) <= 0.0f) {
        int32_t lh = gfx_font_line_height(font);
        asc = (float)lh * 0.72f;
        desc = 0.0f;
    }
    if (out_asc) *out_asc = asc;
    if (out_desc) *out_desc = desc;
    return (int32_t)(asc + desc + 0.5f);
}

// 由「墨迹顶」换算绘制用的 y_top
static int32_t sp_y_for_ink_top(uint32_t font, int32_t ink_top) {
    float asc = 0, desc = 0;
    sp_ink_metrics(font, &asc, &desc);
    return ink_top - gfx_font_baseline(font) + (int32_t)(asc + 0.5f);
}

// ---------------------------------------------------------------------------
// 时间：定宽格子排版（HH:MM:SS），冒号手绘圆点
// ---------------------------------------------------------------------------

// 时间用**粗体**（时间语义上最重，不属于正文）
static inline uint32_t sp_hero_font(int32_t px) {
    return GFX_FONT_PX_BOLD((uint32_t)px);
}

// 一个时间格子的宽度 = 该字号下（粗体）数字 '8' 的步进（等宽格子，保证后续元素 x 固定）
static int32_t sp_slot_w(uint32_t font, int32_t px) {
    int32_t adv = gfx_font_char_advance(font, (uint32_t)'8');
    if (adv <= 0) adv = (px * 3) / 5;
    return adv;
}

// 时间字段总宽：8 个格子
static int32_t sp_time_w(const SplashMetrics *m) {
    return SP_TIME_SLOTS * sp_slot_w(sp_hero_font(m->hero_px), m->hero_px);
}

// 冒号：两个抗锯齿圆点，垂直对称于数字墨迹盒
static void sp_colon(Nano_GFX *g, int32_t slot_x, int32_t slot_w, int32_t ink_cy, int32_t ink_h,
                     int32_t px, SpRGB c, uint8_t a) {
    int32_t cx = slot_x + slot_w / 2;
    int32_t r = (int32_t)((float)px * SP_COLON_R_RATIO + 0.5f);
    if (r < 1) r = 1;
    int32_t dy = (int32_t)((float)ink_h * SP_COLON_DY_RATIO + 0.5f);
    if (dy < r + 1) dy = r + 1;
    gfx_fill_dot_anti_aliasing(g, (float)cx, (float)(ink_cy - dy), (float)r, c.r, c.g, c.b, a);
    gfx_fill_dot_anti_aliasing(g, (float)cx, (float)(ink_cy + dy), (float)r, c.r, c.g, c.b, a);
}

// ---- 带全局 alpha 的字形绘制 ----
// 引擎的 gfx_font_draw_char 把 mode 当"分支选择器"（mode>=4 只是走 alpha 分支），
// 没有全局透明度参数；需要「80% 叠加」这类效果时，这里直接取字形位图自己混合。
#define SP_GLYPH_BUF (56)      // 单字形位图缓冲（px ≤ 48 ⇒ 位图 ≤ 48×48）

static Gfx_Font_Fetch_Fn sp_fetch_fn(int32_t px, int bold) {
    if (gfx_font_ttf_usable()) {
        Gfx_Font_Fetch_Fn fn = NULL;
        if (bold) fn = gfx_font_ttf_fetch_for_px_w((uint32_t)px, GFX_TTF_WEIGHT_BOLD);
        if (fn == NULL) fn = gfx_font_ttf_fetch_for_px((uint32_t)px);
        if (fn != NULL) return fn;
    }
    switch (sp_nearest_native_px(px)) {
        case 12: return (Gfx_Font_Fetch_Fn)gfx_font_12_get_glyph;
        case 16: return (Gfx_Font_Fetch_Fn)gfx_font_16_get_glyph;
        case 18: return (Gfx_Font_Fetch_Fn)gfx_font_18_get_glyph;
        case 24: return (Gfx_Font_Fetch_Fn)gfx_font_24_get_glyph;
        case 32: return (Gfx_Font_Fetch_Fn)gfx_font_32_get_glyph;
        case 36: return (Gfx_Font_Fetch_Fn)gfx_font_36_get_glyph;
        default: return NULL;
    }
}

// 以 (pen_x, baseline_y) 为笔位、按全局 alpha `a` 混合绘制一个字符
static void sp_draw_char_alpha(Nano_GFX *g, Gfx_Font_Fetch_Fn fn, uint32_t cp,
                               int32_t pen_x, int32_t baseline_y, SpRGB c, uint8_t a) {
    uint8_t w = 0, h = 0, adv = 0;
    int8_t xo = 0, yo = 0;
    if (fn == NULL) return;
    if (!fn(cp, NULL, &w, &h, &xo, &yo, &adv)) return;          // 先取元数据
    if (w == 0 || h == 0) return;
    if ((int32_t)w > SP_GLYPH_BUF || (int32_t)h > SP_GLYPH_BUF) return;
    uint8_t alpha[SP_GLYPH_BUF * SP_GLYPH_BUF];
    if (!fn(cp, alpha, &w, &h, &xo, &yo, &adv)) return;          // 再取位图
    int32_t dx = pen_x + (int32_t)xo;
    int32_t dy = baseline_y - (int32_t)yo;
    for (int32_t j = 0; j < (int32_t)h; j++) {
        int32_t py = dy + j;
        if (py < 0 || py >= (int32_t)g->height) continue;
        const uint8_t *row = alpha + j * (int32_t)w;
        for (int32_t i = 0; i < (int32_t)w; i++) {
            uint8_t q = row[i];
            if (q == 0) continue;
            int32_t px = dx + i;
            if (px < 0 || px >= (int32_t)g->width) continue;
            uint32_t a8 = ((uint32_t)q * 17u * (uint32_t)a + 127u) / 255u;
            if (a8 == 0) continue;
            gfx_blend_pixel(g, (uint32_t)px, (uint32_t)py, c.r, c.g, c.b, (uint8_t)a8);
        }
    }
}

// 画 hh:mm:ss：digits 是 6 个数字（无冒号），ink_cy = 数字墨迹盒垂直中心
static void sp_time_draw(Nano_GFX *g, const SplashMetrics *m, const wchar_t *digits,
                         int32_t x, int32_t ink_cy, SpRGB c, uint8_t a) {
    uint32_t font = sp_hero_font(m->hero_px);
    int32_t slot = sp_slot_w(font, m->hero_px);
    float asc = 0, desc = 0;
    int32_t ink_h = sp_ink_metrics(font, &asc, &desc);
    int32_t y_top = sp_y_for_ink_top(font, ink_cy - ink_h / 2);

    // 全局 alpha < 255（亮色风格下的"80% 叠加黑"）时用手绘字形，否则走引擎快路径
    Gfx_Font_Fetch_Fn fn = (a < 255) ? sp_fetch_fn(m->hero_px, 1) : NULL;
    int32_t baseline_y = y_top + gfx_font_baseline(font);
    static const int32_t SLOT_OF_DIGIT[6] = { 0, 1, 3, 4, 6, 7 };
    for (int32_t i = 0; i < 6; i++) {
        int32_t sx = x + SLOT_OF_DIGIT[i] * slot;
        int32_t adv = gfx_font_char_advance(font, (uint32_t)digits[i]);
        int32_t dx = sx + (slot - adv) / 2;         // 数字在格内居中（等宽格，位置稳定）
        if (fn != NULL) {
            sp_draw_char_alpha(g, fn, (uint32_t)digits[i], dx, baseline_y, c, a);
        } else {
            gfx_font_draw_char(g, font, (uint32_t)digits[i], dx, y_top, c.r, c.g, c.b, a);
        }
    }
    sp_colon(g, x + 2 * slot, slot, ink_cy, ink_h, m->hero_px, c, a);
    sp_colon(g, x + 5 * slot, slot, ink_cy, ink_h, m->hero_px, c, a);
}

// 小 chevron（›）：两条 1px 斜线
static void sp_chevron(Nano_GFX *g, int32_t x, int32_t cy, int32_t size, SpRGB c, uint8_t a) {
    int32_t half = size / 2;
    if (half < 1) return;
    gfx_draw_line(g, (uint32_t)x, (uint32_t)(cy - half), (uint32_t)(x + half), (uint32_t)cy,
                  c.r, c.g, c.b, a);
    gfx_draw_line(g, (uint32_t)(x + half), (uint32_t)cy, (uint32_t)x, (uint32_t)(cy + half),
                  c.r, c.g, c.b, a);
}

// ---------------------------------------------------------------------------
// 内容：日期 / 农历 / 时间数字
// ---------------------------------------------------------------------------

typedef struct {
    wchar_t date_cn[48];   // 12月16日 星期三
    wchar_t lunar[64];     // 丙午马年 · 冬月初八
    wchar_t digits[8];     // HHMMSS
} SpClock;

static void sp_clock(Global_State *gs, SpClock *c) {
    static const wchar_t *WD[] = { L"星期日", L"星期一", L"星期二", L"星期三", L"星期四", L"星期五", L"星期六" };
    time_t raw = time(NULL);
    struct tm *tm = localtime(&raw);
    int32_t year = tm->tm_year + 1900, month = tm->tm_mon + 1, day = tm->tm_mday;
    int32_t hour = tm->tm_hour, minute = tm->tm_min, second = tm->tm_sec;
    int32_t wday = tm->tm_wday;
    if (wday < 0 || wday > 6) wday = 0;

    // 时间统一 hh:mm:ss（冒号由 sp_colon 手绘，这里只放 6 个数字）
    swprintf(c->digits, 8, L"%02d%02d%02d", hour, minute, second);
    swprintf(c->date_cn, 48, L"%d月%d日 %ls", month, day, WD[wday]);

    LunarDate *nl = lunar_calculate(year, month, day, hour, minute, second, 8.0);
    c->lunar[0] = L'\0';
    if (nl != NULL) {
        wchar_t tmp[128];
        _mbstowcs(tmp, nl->full_display, 128);
        tmp[127] = L'\0';
        // 「丙午马年 冬月初八」→「丙午马年 · 冬月初八」
        const wchar_t *sp = wcschr(tmp, L' ');
        if (sp != NULL && sp != tmp && sp[1] != L'\0') {
            swprintf(c->lunar, 64, L"%.*ls · %ls", (int)(sp - tmp), tmp, sp + 1);
        } else {
            swprintf(c->lunar, 64, L"%ls", tmp);
        }
    }
    (void)gs;
}

// ---------------------------------------------------------------------------
// 通用元件：品牌 / 电量 / 提示（括号内数字均为 960×720 基准值）
// ---------------------------------------------------------------------------

static void sp_brand(Nano_GFX *g, int32_t x, int32_t y_top, const SplashMetrics *m,
                     const SpTheme *t, uint8_t a) {
    int32_t d = sp_u(m, 15);                                  // 5 × 3
    sp_rect(g, x, y_top + sp_u(m, 9), d, d, t->accent, sp_a(235, a / 255.0f));
    uint32_t font = GFX_FONT_PX((uint32_t)m->brand_px);
    sp_text_f(g, font, L"LLOS", x + d + sp_u(m, 18), y_top, t->text,
              sp_a(150, a / 255.0f), sp_u(m, 4.8f));
}

// 电量胶囊（右上）：仅在带 UPS 的机型上绘制
#ifdef UPS_ENABLED
static void sp_battery(Nano_GFX *g, int32_t x_right, int32_t y_top, const SplashMetrics *m,
                       const SpTheme *t, const Global_State *gs) {
    int32_t h = sp_u(m, 54);
    wchar_t buf[16];
    int soc = (int)gs->ups_soc;
    if (soc < 0) soc = 0;
    if (soc > 100) soc = 100;
    swprintf(buf, 16, L"%d%%", soc);
    uint32_t font = GFX_FONT_PX((uint32_t)m->hint_px);
    int32_t text_w = sp_text_fw(font, buf, 0);
    int32_t w = text_w + sp_u(m, 78);
    int32_t x0 = x_right - w;

    gfx_draw_rounded_rectangle(g, x0, y_top, w, h, h / 2, h / 2, h / 2, h / 2,
                               t->card.r, t->card.g, t->card.b, t->dark ? 96 : 120);
    int32_t ix = x0 + sp_u(m, 24);
    int32_t iy = y_top + h / 2 - sp_u(m, 9);
    int32_t iw = sp_u(m, 27), ih = sp_u(m, 18);
    uint8_t ic = t->dark ? 210 : 170;
    sp_rect(g, ix, iy, iw, 1, t->text, ic);
    sp_rect(g, ix, iy + ih - 1, iw, 1, t->text, ic);
    sp_rect(g, ix, iy, 1, ih, t->text, ic);
    sp_rect(g, ix + iw - 1, iy, 1, ih, t->text, ic);
    sp_rect(g, ix + iw, iy + ih / 3, 1, ih / 3 + 1, t->text, ic);
    sp_rect(g, ix + 1, iy + 1, (iw - 2) * soc / 100, ih - 2, t->text, 200);
    sp_text_f(g, font, buf, ix + iw + sp_u(m, 18),
              y_top + (h - gfx_font_line_height(font)) / 2, t->text, 220, 0);
}
#endif

static void sp_hint_center(Nano_GFX *g, int32_t cx, int32_t y_bottom,
                           const SplashMetrics *m, const SpTheme *t) {
    uint32_t font = GFX_FONT_PX((uint32_t)m->hint_px);
    int32_t lh = gfx_font_line_height(font);
    const wchar_t *txt = L"轻触进入";
    int32_t tw = sp_text_fw(font, txt, sp_u(m, 1.8f));
    int32_t total = tw + sp_u(m, 33);
    int32_t x = cx - total / 2;
    sp_text_f(g, font, txt, x, y_bottom - lh, t->text, 140, sp_u(m, 1.8f));
    sp_chevron(g, x + tw + sp_u(m, 12), y_bottom - lh / 2, sp_u(m, 15), t->text, 170);
}

// ---------------------------------------------------------------------------
// 方案 A：底栏渐隐（方屏与长方形屏同一套横向版面）
// ---------------------------------------------------------------------------

// 底栏渐隐样式：文字统一在等比字号上再放大 ~2px（布局比例不变，只是"略大一号"）
static int32_t sp_bump_px(const SplashMetrics *m, int32_t px) {
    (void)m;
    int32_t v = px + 2;
    if (v > FONT_SCALE_MAX_PX) v = FONT_SCALE_MAX_PX;
    if (v < 8) v = 8;
    if (!sp_native_ok(v)) v = sp_nearest_native_px(v);
    return v;
}

static void sp_draw_bar(Nano_GFX *g, const SplashMetrics *mi, const SpTheme *t,
                        const SpClock *c, const Global_State *gs) {
    // 局部放大后的度量（只有底栏渐隐样式 +2px；浮动卡片样式仍用等比字号）
    SplashMetrics m_local = *mi;
    m_local.hero_px  = sp_bump_px(mi, mi->hero_px);
    m_local.row_px   = sp_bump_px(mi, mi->row_px);
    m_local.hint_px  = sp_bump_px(mi, mi->hint_px);
    m_local.brand_px = sp_bump_px(mi, mi->brand_px);
    const SplashMetrics *m = &m_local;

    int32_t W = m->W, H = m->H;
    int32_t M = sp_u(m, 48);

    // 信息带遮罩。底栏样式没有顶栏（无品牌字标、无顶部渐变），只保留右上角电量胶囊。
    // 暗色沿用「浮动卡片」底栏背景那种柔和强度（0.62H 起、最大 alpha 130），别压太黑。
    if (t->dark) {
        sp_scrim_bottom(g, (int32_t)(H * 0.62f), H, t->scrim, 130, 1.0f);
    } else {
        sp_scrim_bottom(g, H - (int32_t)(H * 0.54f), H, t->scrim, 205, 0.55f);
    }

#ifdef UPS_ENABLED
    sp_battery(g, W - M, M - sp_u(m, 6), m, t, gs);
#endif

    // ---- 宽度保险：先收时间字号、再收日期行字号（基准版面本来留有余量，极少触发）----
    int32_t hero_px = m->hero_px;
    int32_t row_px = m->row_px;
    // 竖线左右两侧边距**对称**：同用一个 gap（时间字段边界 ↔ 竖线 ↔ 日期簇）。
    // 位置仍只由「定宽时间字段」推出，不读实际文字宽度 ⇒ 秒数变化不会让布局跳动。
    int32_t gap_ruler = sp_u(m, 45);
    int32_t gap_cluster = gap_ruler;
    int32_t row_ls = sp_u(m, 0.9f);
    uint32_t row_font = GFX_FONT_PX((uint32_t)row_px);
    int32_t cluster_w = sp_text_fw(row_font, c->date_cn, row_ls);
    {
        int32_t lw = sp_text_fw(row_font, c->lunar, row_ls);
        if (lw > cluster_w) cluster_w = lw;
    }
    int32_t need_w;
    for (;;) {
        need_w = M + SP_TIME_SLOTS * sp_slot_w(sp_hero_font(hero_px), hero_px) + gap_ruler + 1 + gap_cluster
               + cluster_w + M;
        if (need_w <= W) break;
        if (hero_px > 12) {
            int32_t prev = sp_prev_native_px(hero_px);
            if (prev <= 0 || prev < 12) break;
            hero_px = prev;
        } else if (row_px > 8) {
            int32_t prev = sp_prev_native_px(row_px);
            if (prev <= 0) break;
            row_px = prev;
            row_font = GFX_FONT_PX((uint32_t)row_px);
            row_ls = (int32_t)(0.9f * (float)row_px / 24.0f + 0.5f);
            cluster_w = sp_text_fw(row_font, c->date_cn, row_ls);
            int32_t lw = sp_text_fw(row_font, c->lunar, row_ls);
            if (lw > cluster_w) cluster_w = lw;
        } else {
            break;
        }
    }

    SplashMetrics mm = *m;
    mm.hero_px = hero_px;
    mm.row_px = row_px;
    int32_t time_w = sp_time_w(&mm);

    uint32_t hero_font = sp_hero_font(hero_px);
    uint32_t hint_font = GFX_FONT_PX((uint32_t)m->hint_px);
    int32_t hint_h = gfx_font_line_height(hint_font);
    float h_asc = 0, h_desc = 0;
    int32_t hero_ink = sp_ink_metrics(hero_font, &h_asc, &h_desc);
    int32_t row_ink = sp_ink_metrics(row_font, NULL, NULL);
    // 竖向位置沿用改版前的高度（等于仍在底部留出提示行那一行的空间，只是不再绘制提示）
    int32_t ink_bot = H - sp_u(m, 36) - hint_h - sp_u(m, 24);
    int32_t ink_cy = ink_bot - hero_ink / 2;

    // 时间（粗体、等宽格子）。亮色风格下用 80% 不透明度的黑（叠加在壁纸上），
    // 与日期/农历的文字浓度更协调；暗色风格仍为纯白。
    uint8_t hero_a = t->dark ? 255 : 204;
    sp_time_draw(g, &mm, c->digits, M, ink_cy, t->text, hero_a);

    // 竖细线 + 右簇
    int32_t hair_x = M + time_w + gap_ruler;
    sp_rect(g, hair_x, ink_cy - sp_u(m, 39), 1, sp_u(m, 78), t->text, 135);
    int32_t cx = hair_x + 1 + gap_cluster;
    int32_t row_gap = sp_u(m, 15);
    int32_t cluster_h = row_ink * 2 + row_gap;
    int32_t c_top = ink_cy - cluster_h / 2;
    sp_text_f(g, row_font, c->date_cn, cx, sp_y_for_ink_top(row_font, c_top),
              t->text, 228, row_ls);
    sp_text_f(g, row_font, c->lunar, cx, sp_y_for_ink_top(row_font, c_top + row_ink + row_gap),
              t->accent, 250, row_ls);
}

// ---------------------------------------------------------------------------
// 方案 C：浮动卡片
// ---------------------------------------------------------------------------

static void sp_draw_card(Nano_GFX *g, const SplashMetrics *m, const SpTheme *t,
                         const SpClock *c, const Global_State *gs) {
    int32_t W = m->W, H = m->H;
    int32_t M = sp_u(m, 48);

    if (t->dark) {
        sp_scrim_bottom(g, (int32_t)(H * 0.62f), H, t->scrim, 130, 1.0f);
        sp_scrim_top(g, 0, (int32_t)(H * 0.20f), t->scrim, 170, 0.70f);
    } else {
        sp_scrim_bottom(g, (int32_t)(H * 0.62f), H, t->scrim, 120, 1.0f);
        sp_scrim_top(g, 0, (int32_t)(H * 0.20f), t->scrim, 115, 0.70f);
    }

    sp_brand(g, M, M - sp_u(m, 6), m, t, 255);
#ifdef UPS_ENABLED
    sp_battery(g, W - M, M - sp_u(m, 6), m, t, gs);
#endif

    // 卡片几何（基准：宽 ≤ 804、高 174、圆角 27、内边距 42）
    int32_t card_w = W - 2 * M;
    int32_t max_w = sp_u(m, 804);
    if (card_w > max_w) card_w = max_w;
    int32_t card_h = sp_u(m, 174);
    int32_t card_x = (W - card_w) / 2;
    int32_t card_y = H - sp_u(m, 93) - card_h;
    int32_t rad = sp_u(m, 27);
    int32_t bar_w = sp_u(m, 9);
    int32_t pad = sp_u(m, 42);

    // 卡片内字号（基准：时间 48、日期 30）
    int32_t hero_px = sp_font_px(m, 48.0f);
    int32_t row_px = sp_font_px(m, 30.0f);
    int32_t gap_hair = sp_u(m, 30);
    int32_t gap_cluster = sp_u(m, 30);
    uint32_t row_font = GFX_FONT_PX((uint32_t)row_px);
    int32_t cluster_w = sp_text_fw(row_font, c->date_cn, 0);
    {
        int32_t lw = sp_text_fw(row_font, c->lunar, 0);
        if (lw > cluster_w) cluster_w = lw;
    }
    int32_t need_w;
    for (;;) {
        need_w = sp_u(m, 6) + bar_w + pad + SP_TIME_SLOTS * sp_slot_w(sp_hero_font(hero_px), hero_px)
               + gap_hair + 1 + gap_cluster + cluster_w + pad;
        if (need_w <= card_w) break;
        if (hero_px > 12) {
            int32_t prev = sp_prev_native_px(hero_px);
            if (prev <= 0 || prev < 12) break;
            hero_px = prev;
        } else if (row_px > 8) {
            int32_t prev = sp_prev_native_px(row_px);
            if (prev <= 0) break;
            row_px = prev;
            row_font = GFX_FONT_PX((uint32_t)row_px);
            cluster_w = sp_text_fw(row_font, c->date_cn, 0);
            int32_t lw = sp_text_fw(row_font, c->lunar, 0);
            if (lw > cluster_w) cluster_w = lw;
        } else {
            break;
        }
    }

    SplashMetrics mm = *m;
    mm.hero_px = hero_px;
    mm.row_px = row_px;
    int32_t time_w = sp_time_w(&mm);

    // 卡片底 + 1px 描边 + 左侧强调条
    uint8_t card_a = t->dark ? 168 : 200;
    gfx_draw_rounded_rectangle(g, card_x - 1, card_y - 1, card_w + 2, card_h + 2,
                               rad + 1, rad + 1, rad + 1, rad + 1,
                               t->text.r, t->text.g, t->text.b, 45);
    gfx_draw_rounded_rectangle(g, card_x, card_y, card_w, card_h, rad, rad, rad, rad,
                               t->card.r, t->card.g, t->card.b, card_a);
    gfx_draw_rounded_rectangle(g, card_x + sp_u(m, 9), card_y + sp_u(m, 27),
                               bar_w, card_h - sp_u(m, 54),
                               bar_w / 2, bar_w / 2, bar_w / 2, bar_w / 2,
                               t->accent.r, t->accent.g, t->accent.b, 235);

    int32_t ccx = card_y + card_h / 2;
    int32_t t_x = card_x + sp_u(m, 6) + bar_w + pad;
    sp_time_draw(g, &mm, c->digits, t_x, ccx, t->text, 255);

    int32_t hair_x = t_x + time_w + gap_hair;
    sp_rect(g, hair_x, ccx - sp_u(m, 36), 1, sp_u(m, 72), t->text, 75);

    int32_t cx = hair_x + 1 + gap_cluster;
    int32_t row_ink = sp_ink_metrics(row_font, NULL, NULL);
    int32_t row_gap = sp_u(m, 12);
    int32_t cluster_h = row_ink * 2 + row_gap;
    int32_t c_top = ccx - cluster_h / 2;
    sp_text_f(g, row_font, c->date_cn, cx, sp_y_for_ink_top(row_font, c_top), t->text, 220, 0);
    sp_text_f(g, row_font, c->lunar, cx, sp_y_for_ink_top(row_font, c_top + row_ink + row_gap),
              t->accent, 245, 0);

    sp_hint_center(g, W / 2, H - sp_u(m, 30), m, t);
}

// ---------------------------------------------------------------------------
// 入口
// ---------------------------------------------------------------------------

void ui_splash_draw_overlay(Key_Event *key_event, Global_State *global_state) {
    (void)key_event;
    if (global_state == NULL || global_state->gfx == NULL) return;
    Nano_GFX *g = global_state->gfx;

    SplashMetrics m;
    m.W = (int32_t)g->width;
    m.H = (int32_t)g->height;
    float sw = (float)m.W / (float)SP_BASE_W;
    float sh = (float)m.H / (float)SP_BASE_H;
    m.s = (sh < sw) ? sh : sw;
    if (m.s <= 0.0f) m.s = 1.0f;

    // 字号 = 基准字号 × s（矢量字体精确 px；内置字模取最近档位；上限系统最大字号 48）
    m.hero_px  = sp_font_px(&m, 48.0f);
    m.row_px   = sp_font_px(&m, 24.0f);
    m.hint_px  = sp_font_px(&m, 24.0f);
    m.brand_px = sp_font_px(&m, 24.0f);

    SpTheme t = sp_theme(global_state);
    SpClock c;
    sp_clock(global_state, &c);
    if (c.date_cn[0] == L'\0') return;

    if (global_state->splash_style == SPLASH_STYLE_CARD) sp_draw_card(g, &m, &t, &c, global_state);
    else sp_draw_bar(g, &m, &t, &c, global_state);
}
