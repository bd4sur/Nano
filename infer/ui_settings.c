// ui_settings.c —— 系统设置（设置菜单 + 日期/时间/经纬度编辑器）
//
// 设计要点见 ui_settings.h。本文件只依赖图形层与全局状态，不直接访问触屏 HAL：
// 触屏样本由事件层统一采样后经 Key_Event 传入（与项目既有触屏化范式一致）。
//
// 配色隐喻：
//   开 = 绿；关 = 红；强调色 = #66CCFF（亮色主题下小字号文字用深一档的青色保证对比度）。
// 交互：
//   设置菜单：分组卡片列表，上下拖动滚动；点按行/开关/分段控件/步进器。
//   编辑器：大字预览 + 年/月/日（时/分/时区、度/分/秒）三列步进器；
//           点按箭头单步、按住连续调整；方向键切换字段、上下键调整、Enter 保存、Esc 取消。

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "platform.h"
#include "graphics.h"
#include "hal_key.h"
#include "hal_audio_out.h"

#include "ui.h"
#include "ui_button.h"
#include "ui_app.h"
#include "ui_color.h"
#include "ui_settings.h"
#include "font_scale.h"
#include "gfx_font_ttf.h"

// ===============================================================================
// 主题与通用绘图
// ===============================================================================

typedef struct {
    uint8_t bg_top[3];
    uint8_t bg_bot[3];
    uint8_t card[3];
    uint8_t card_edge[3];
    uint8_t surface[3];
    uint8_t surface_press[3];
    uint8_t text[3];
    uint8_t dim[3];
    uint8_t accent[3];      // 强调色 #66CCFF（填充/控件）
    uint8_t accent_ink[3];  // 强调色文字（亮色主题下更深）
    uint8_t accent_soft[3]; // 强调色浅底
    uint8_t on_accent[3];   // 强调色底上的文字
    uint8_t on[3];          // 开 = 绿
    uint8_t on_soft[3];
    uint8_t off[3];         // 关 = 红
    uint8_t off_soft[3];
    uint8_t track[3];
    uint8_t knob[3];
    uint8_t header_pill_bg[3]; // 页眉返回按钮底色（亮色纯白 / 暗色深灰，与原生菜单一致）
} UiSettingsPalette;

static void settings_palette(Global_State *gs, UiSettingsPalette *p) {
    static const UiSettingsPalette dark = {
        .bg_top        = {13, 16, 22},
        .bg_bot        = {22, 28, 38},
        .card          = {27, 33, 44},
        .card_edge     = {42, 52, 68},
        .surface       = {37, 46, 60},
        .surface_press = {58, 74, 96},
        .text          = {237, 242, 249},
        .dim           = {138, 150, 168},
        .accent        = {102, 204, 255},
        .accent_ink    = {102, 204, 255},
        .accent_soft   = {26, 52, 70},
        .on_accent     = {10, 20, 32},
        .on            = {34, 197, 94},
        .on_soft       = {18, 62, 42},
        .off           = {239, 68, 68},
        .off_soft      = {74, 32, 36},
        .track         = {52, 63, 79},
        .knob          = {248, 250, 252},
        .header_pill_bg = {37, 46, 60},
    };
    static const UiSettingsPalette light = {
        .bg_top        = {246, 248, 252},
        .bg_bot        = {228, 235, 245},
        .card          = {255, 255, 255},
        .card_edge     = {218, 226, 238},
        .surface       = {238, 243, 250},
        .surface_press = {212, 226, 242},
        .text          = {24, 32, 46},
        .dim           = {104, 118, 136},
        .accent        = {102, 204, 255},
        .accent_ink    = {12, 132, 186},
        .accent_soft   = {222, 242, 253},
        .on_accent     = {8, 24, 36},
        .on            = {22, 163, 74},
        .on_soft       = {219, 244, 228},
        .off           = {220, 38, 38},
        .off_soft      = {253, 228, 228},
        .track         = {223, 230, 240},
        .knob          = {255, 255, 255},
        .header_pill_bg = {255, 255, 255},
    };
    *p = (gs->ui_color_style == UI_COLOR_LIGHT) ? light : dark;
}

static inline int32_t settings_abs(int32_t v) { return (v < 0) ? -v : v; }

static inline int32_t settings_clamp(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

// 四舍五入（避免依赖浮点 printf/lround 的差异）
static inline int32_t settings_round(float v) {
    return (int32_t)(v + ((v >= 0.0f) ? 0.5f : -0.5f));
}

static void settings_round_rect(Nano_GFX *gfx, int32_t x, int32_t y, int32_t w, int32_t h,
                                int32_t r, const uint8_t c[3], uint8_t mode) {
    if (w <= 0 || h <= 0) return;
    int32_t rm = (w < h) ? (w / 2) : (h / 2);
    if (r > rm) r = rm;
    if (r < 0) r = 0;
    gfx_draw_rounded_rectangle(gfx, x, y, w, h, r, r, r, r, c[0], c[1], c[2], mode);
}

static void settings_circle(Nano_GFX *gfx, int32_t cx, int32_t cy, int32_t r,
                            const uint8_t c[3], uint8_t mode) {
    if (r <= 0) return;
    settings_round_rect(gfx, cx - r, cy - r, r * 2, r * 2, r, c, mode);
}

static void settings_text(Nano_GFX *gfx, uint32_t font, const wchar_t *s,
                          int32_t x, int32_t y_top, const uint8_t c[3], uint8_t mode) {
    gfx_font_draw_text(gfx, font, (wchar_t *)s, x, y_top, c[0], c[1], c[2], mode);
}

static void settings_text_centered(Nano_GFX *gfx, uint32_t font, const wchar_t *s,
                                   int32_t cx, int32_t cy, const uint8_t c[3], uint8_t mode) {
    gfx_font_draw_text_centered(gfx, font, (wchar_t *)s, cx, cy, c[0], c[1], c[2], mode);
}

static void settings_text_right(Nano_GFX *gfx, uint32_t font, const wchar_t *s,
                                int32_t right_x, int32_t y_top, const uint8_t c[3], uint8_t mode) {
    int32_t tw = gfx_font_measure_text(font, (wchar_t *)s);
    gfx_font_draw_text(gfx, font, (wchar_t *)s, right_x - tw, y_top, c[0], c[1], c[2], mode);
}

// 超宽文字截断（大字号 / 窄屏兜底；正常版面下文字本来就放得下）。
//   prefix 版：保留结尾，前缀加省略号（右对齐的值：数字/单位/时区末位更重要）；
//   head 版： 保留开头，尾部加省略号（左对齐的行标签）。
// 汉字不可断字节，逐字符收缩即可。返回实际绘制宽度。
static int32_t settings_text_fit_prefix(uint32_t font, const wchar_t *s, int32_t max_w,
                                        wchar_t *out, size_t n) {
    int32_t len = (int32_t)wcslen(s);
    int32_t ell = gfx_font_measure_text(font, L"\u2026");
    int32_t keep = len;
    while (keep > 0) {
        int32_t w = gfx_font_measure_text(font, (wchar_t *)s + (len - keep));
        if (ell + w <= max_w) break;
        keep--;
    }
    if (keep <= 0) {
        out[0] = L'\u2026';
        out[1] = L'\0';
        return ell;
    }
    if (keep > (int32_t)n - 2) keep = (int32_t)n - 2;
    out[0] = L'\u2026';
    wmemcpy(out + 1, s + (len - keep), (size_t)keep);
    out[1 + keep] = L'\0';
    return ell + gfx_font_measure_text(font, (wchar_t *)s + (len - keep));
}

static int32_t settings_text_fit_head(uint32_t font, const wchar_t *s, int32_t max_w,
                                      wchar_t *out, size_t n) {
    int32_t len = (int32_t)wcslen(s);
    int32_t ell = gfx_font_measure_text(font, L"\u2026");
    int32_t keep = len;
    while (keep > 0) {
        wchar_t tmp[80];
        int32_t k = (keep < (int32_t)n - 1) ? keep : (int32_t)n - 1;
        wmemcpy(tmp, s, (size_t)k);
        tmp[k] = L'\0';
        if (gfx_font_measure_text(font, tmp) + ell <= max_w) break;
        keep--;
    }
    if (keep <= 0) {
        out[0] = L'\u2026';
        out[1] = L'\0';
        return ell;
    }
    if (keep > (int32_t)n - 2) keep = (int32_t)n - 2;
    wmemcpy(out, s, (size_t)keep);
    out[keep] = L'\u2026';
    out[keep + 1] = L'\0';
    return gfx_font_measure_text(font, out);
}

// 左对齐、超宽截尾
static void settings_text_left_max(Nano_GFX *gfx, uint32_t font, const wchar_t *s,
                                   int32_t x, int32_t y_top, int32_t max_w,
                                   const uint8_t c[3], uint8_t mode) {
    if (max_w <= 0) return;
    if (gfx_font_measure_text(font, (wchar_t *)s) <= max_w) {
        settings_text(gfx, font, s, x, y_top, c, mode);
        return;
    }
    wchar_t buf[80];
    settings_text_fit_head(font, s, max_w, buf, sizeof(buf) / sizeof(buf[0]));
    settings_text(gfx, font, buf, x, y_top, c, mode);
}

// 右对齐、超宽截头（保留结尾：数字/单位/时区）
static void settings_text_right_max(Nano_GFX *gfx, uint32_t font, const wchar_t *s,
                                    int32_t right_x, int32_t y_top, int32_t max_w,
                                    const uint8_t c[3], uint8_t mode) {
    if (max_w <= 0) return;
    if (gfx_font_measure_text(font, (wchar_t *)s) <= max_w) {
        settings_text_right(gfx, font, s, right_x, y_top, c, mode);
        return;
    }
    wchar_t buf[80];
    int32_t w = settings_text_fit_prefix(font, s, max_w, buf, sizeof(buf) / sizeof(buf[0]));
    settings_text(gfx, font, buf, right_x - w, y_top, c, mode);
}

static void settings_bg(Nano_GFX *gfx, const UiSettingsPalette *p) {
    int32_t H = (int32_t)gfx->height;
    for (int32_t y = 0; y < H; y += 8) {
        int32_t ye = y + 8;
        if (ye > H) ye = H;
        int32_t t = (H > 1) ? (y * 255 / (H - 1)) : 0;
        uint8_t r = (uint8_t)(p->bg_top[0] + ((int32_t)p->bg_bot[0] - (int32_t)p->bg_top[0]) * t / 255);
        uint8_t g = (uint8_t)(p->bg_top[1] + ((int32_t)p->bg_bot[1] - (int32_t)p->bg_top[1]) * t / 255);
        uint8_t b = (uint8_t)(p->bg_top[2] + ((int32_t)p->bg_bot[2] - (int32_t)p->bg_top[2]) * t / 255);
        gfx_draw_rectangle(gfx, 0, (uint32_t)y, (uint32_t)gfx->width, (uint32_t)(ye - y), r, g, b, 1);
    }
}

// ===============================================================================
// 相对尺寸基准（任意分辨率 / 字号适配）
// ===============================================================================
//
// 设计基准 = **320x240 + 中号 12px / 大号 16px**。本文件所有几何常量都按该基准书写
// （值本身保持原 320x240 版面不变），运行时按基准单位 a 等比换算：
//
//     像素 = round(设计值 × a / 12)
//
// a 取三者最大（见 settings_metrics）：
//   1) 分辨率基准 min(W/320, H/240) × 12（与 font_scale.c 的预置表同一口径）；
//   2) 当前中号字实际 px（正文、行高、控件里的文字要放得下）；
//   3) 当前大号字 × 3/4（标题按 16px = 4a/3 排）。
// 于是默认字体下 a 恰为 12/18/24/36；用户改字号时控件随文字一起放大/缩小；即使用户
// 切到「预置字库」（三档锁在 12/16），高分辨率下版面仍按屏幕等比放大。
// 行高/文字落点一律用字体系统的实际行高（gfx_font_line_height），不再写死。
#define ST_BASE_PX (12)

typedef struct {
    int32_t w, h;
    int32_t a;              // 基准单位（320x240 默认字体下 = 12）
    uint32_t font_body;     // 语义中号（= 旧 GFX_FONT_ALPHA_12）
    uint32_t font_title;    // 语义大号（= 旧 GFX_FONT_ALPHA_16）
    int32_t px_body;        // 中号实际 px
    int32_t px_title;       // 大号实际 px
    int32_t lh_body;        // 中号实际行高
    int32_t lh_title;       // 大号实际行高
} SettingsMetrics;

// 在 [FONT_SCALE_MIN_PX, max_px] 内找最大的像素字号，使其行高 + pad 能放进 box_h。
// 正常版面下直接返回 max_px（绘制与改造前逐像素一致）；只有当字号远大于控件（编辑器
// 被 max_a 收缩、或小屏配大字）时才逐级缩小，保证文字不会溢出框/压到相邻行。
static uint32_t settings_fit_font(int32_t box_h, int32_t pad, int32_t max_px, int32_t *out_lh) {
    if (max_px > FONT_SCALE_MAX_PX) max_px = FONT_SCALE_MAX_PX;
    for (int32_t px = max_px; px >= FONT_SCALE_MIN_PX; px--) {
        uint32_t id = GFX_FONT_PX(px);
        int32_t lh = gfx_font_line_height(id);
        if (lh + pad <= box_h) {
            if (out_lh != NULL) *out_lh = lh;
            return id;
        }
    }
    uint32_t id = GFX_FONT_PX(FONT_SCALE_MIN_PX);
    if (out_lh != NULL) *out_lh = gfx_font_line_height(id);
    return id;
}

// 设计值 → 当前基准下的像素值（四舍五入；负值对称处理，C 的整除是向零截断）
static inline int32_t st_da(int32_t design, int32_t a) {
    if (design >= 0) return (design * a + ST_BASE_PX / 2) / ST_BASE_PX;
    return -(((-design) * a + ST_BASE_PX / 2) / ST_BASE_PX);
}

// 至少 1px（线宽/圆角/小间距用，避免高分辨率下出现 0）
static inline int32_t st_da_min1(int32_t design, int32_t a) {
    int32_t v = st_da(design, a);
    return (v < 1) ? 1 : v;
}

static inline int32_t st_px(const SettingsMetrics *m, int32_t design) {
    return st_da(design, m->a);
}

static inline int32_t st_min1(const SettingsMetrics *m, int32_t design) {
    return st_da_min1(design, m->a);
}

// 分辨率基准字号：k2 = 2 × min(W/320, H/240)，a = round(12 × k2 / 2)
// 与 font_scale.c 的 screen_k2 / 预置表同一口径（320→12、480x360→18、640x480→24、
// 960x720→36；非 4:3 取短边）。
static int32_t settings_screen_unit(Nano_GFX *gfx) {
    int32_t w = (gfx != NULL) ? (int32_t)gfx->width : 320;
    int32_t h = (gfx != NULL) ? (int32_t)gfx->height : 240;
    if (w < 1) w = 320;
    if (h < 1) h = 240;
    int32_t k2w = (w * 2 + 160) / 320;
    int32_t k2h = (h * 2 + 120) / 240;
    int32_t k2 = (k2w < k2h) ? k2w : k2h;
    if (k2 < 1) k2 = 1;
    int32_t a = (ST_BASE_PX * k2 + 1) / 2;
    return (a < 1) ? 1 : a;
}

static void settings_metrics(Global_State *gs, SettingsMetrics *m) {
    Nano_GFX *gfx = gs->gfx;
    memset(m, 0, sizeof(*m));
    m->w = (gfx != NULL) ? (int32_t)gfx->width : 320;
    m->h = (gfx != NULL) ? (int32_t)gfx->height : 240;
    m->font_body = GFX_FONT_MEDIUM;
    m->font_title = GFX_FONT_LARGE;
    m->px_body = font_scale_px(FONT_ROLE_MEDIUM);
    m->px_title = font_scale_px(FONT_ROLE_LARGE);
    m->lh_body = gfx_font_line_height(m->font_body);
    m->lh_title = gfx_font_line_height(m->font_title);

    int32_t a = settings_screen_unit(gfx);
    int32_t medium = m->px_body;
    int32_t large = m->px_title;
    int32_t large_a = (large * 3 + 2) / 4;   // 标题 16px = 4a/3 → a = 3/4 大号字
    if (medium > a) a = medium;
    if (large_a > a) a = large_a;
    if (a < 1) a = 1;
    m->a = a;
}

// 2px（设计值）粗线段：这里刻意用多条**普通**线段（置色）而不是 gfx_draw_line_anti_aliasing——
// 后者在 mode 3（加色）下会把青色在浅底上加成近白色（GUI 设置页本身支持亮/暗两套底），
// 而抗锯齿粗线的接缝还会冒亮点；普通线段厚度一致、颜色精确。
static void settings_thick_line(Nano_GFX *gfx, int32_t x1, int32_t y1, int32_t x2, int32_t y2,
                                int32_t t, const uint8_t c[3]) {
    if (t < 1) t = 1;
    for (int32_t i = 0; i < t; i++) {
        gfx_draw_line(gfx, (uint32_t)x1, (uint32_t)(y1 + i), (uint32_t)x2,
                      (uint32_t)(y2 + i), c[0], c[1], c[2], 1);
    }
}

// 右向 chevron（列表行尾的「进入」提示，矢量绘制避免依赖字库码点）
static void settings_chevron_right(Nano_GFX *gfx, int32_t cx, int32_t cy, int32_t a,
                                   const uint8_t c[3]) {
    int32_t t = st_da_min1(2, a);
    settings_thick_line(gfx, cx + st_da(-2, a), cy + st_da(-5, a),
                        cx + st_da(3, a), cy, t, c);
    settings_thick_line(gfx, cx + st_da(3, a), cy,
                        cx + st_da(-2, a), cy + st_da(5, a), t, c);
}

static void settings_chevron_up(Nano_GFX *gfx, int32_t cx, int32_t cy, int32_t a,
                                const uint8_t c[3]) {
    int32_t t = st_da_min1(2, a);
    settings_thick_line(gfx, cx + st_da(-6, a), cy + st_da(3, a),
                        cx, cy + st_da(-3, a), t, c);
    settings_thick_line(gfx, cx, cy + st_da(-3, a),
                        cx + st_da(6, a), cy + st_da(3, a), t, c);
}

static void settings_chevron_down(Nano_GFX *gfx, int32_t cx, int32_t cy, int32_t a,
                                  const uint8_t c[3]) {
    int32_t t = st_da_min1(2, a);
    settings_thick_line(gfx, cx + st_da(-6, a), cy + st_da(-3, a),
                        cx, cy + st_da(3, a), t, c);
    settings_thick_line(gfx, cx, cy + st_da(3, a),
                        cx + st_da(6, a), cy + st_da(-3, a), t, c);
}

// 矢量加/减号（步进器按钮）
static void settings_minus(Nano_GFX *gfx, int32_t cx, int32_t cy, int32_t a,
                           const uint8_t c[3]) {
    int32_t half = st_da_min1(6, a);
    settings_round_rect(gfx, cx - half, cy - st_da(1, a), half * 2, st_da_min1(2, a),
                        st_da_min1(1, a), c, 1);
}

static void settings_plus(Nano_GFX *gfx, int32_t cx, int32_t cy, int32_t a,
                          const uint8_t c[3]) {
    int32_t half = st_da_min1(6, a);
    int32_t t = st_da_min1(2, a);
    settings_round_rect(gfx, cx - half, cy - st_da(1, a), half * 2, t, st_da_min1(1, a), c, 1);
    settings_round_rect(gfx, cx - st_da(1, a), cy - half, t, half * 2, st_da_min1(1, a), c, 1);
}

// 开关：开=绿、关=红；白色圆钮
static void settings_switch(Nano_GFX *gfx, int32_t x, int32_t y, int32_t on,
                            const SettingsMetrics *m, const UiSettingsPalette *p) {
    const int32_t w = st_px(m, 42), h = st_px(m, 22);
    const int32_t inset = st_px(m, 11);
    const uint8_t *bg = on ? p->on : p->off;
    settings_round_rect(gfx, x, y, w, h, h / 2, bg, 1);
    int32_t knob_cx = on ? (x + w - inset) : (x + inset);
    settings_circle(gfx, knob_cx, y + h / 2, st_px(m, 8), p->knob, 1);
}

// ===============================================================================
// 设置菜单：布局
// ===============================================================================

#define ST_HEADER_H   (32)
#define ST_CARD_X     (10)
#define ST_CARD_R     (12)
#define ST_TITLE_H    (22)
#define ST_SECTION_GAP (10)

enum {
    ROW_DATE = 0,
    ROW_TIME,
    ROW_LON,
    ROW_LAT,
    ROW_BRIGHT,
    ROW_FONT_S,
    ROW_FONT_M,
    ROW_FONT_L,
    ROW_FONT_RESET,
    ROW_FONT,
    ROW_THEME,
    ROW_SPLASH_STYLE,
    ROW_SPLASH_COLOR,
    ROW_VOLUME,
    ROW_KEYFB,
    ROW_IMU,
    ROW_LLM,
    ROW_TTS,
    ROW_ASR,
    ROW_AUTOOFF,
    ROW_COUNT
};

enum {
    SEC_TIME = 0,
    SEC_DISPLAY,
    SEC_SPLASH,     // 「首屏」段落（2026-12-16 首屏改版新增）
    SEC_SOUND,
    SEC_SYSTEM,
    SEC_COUNT
};

typedef struct {
    int32_t section;
    int32_t id;
    const wchar_t *label;
} SettingsRowDef;

static const SettingsRowDef SETTINGS_ROWS[ROW_COUNT] = {
    {SEC_TIME,    ROW_DATE,     L"日期"},
    {SEC_TIME,    ROW_TIME,     L"时间与时区"},
    {SEC_TIME,    ROW_LON,      L"经度"},
    {SEC_TIME,    ROW_LAT,      L"纬度"},
    {SEC_DISPLAY, ROW_BRIGHT,   L"屏幕亮度"},
    {SEC_DISPLAY, ROW_FONT_S,   L"字号·小"},
    {SEC_DISPLAY, ROW_FONT_M,   L"字号·中"},
    {SEC_DISPLAY, ROW_FONT_L,   L"字号·大"},
    {SEC_DISPLAY, ROW_FONT_RESET, L"字号·恢复默认"},
    {SEC_DISPLAY, ROW_FONT,     L"字体"},
    {SEC_DISPLAY, ROW_THEME,    L"颜色风格"},
    {SEC_SPLASH,  ROW_SPLASH_STYLE, L"首屏样式"},
    {SEC_SPLASH,  ROW_SPLASH_COLOR, L"首屏颜色风格"},
    {SEC_SOUND,   ROW_VOLUME,   L"音量"},
    {SEC_SOUND,   ROW_KEYFB,    L"按键提示"},
    {SEC_SYSTEM,  ROW_IMU,      L"姿态传感器"},
    {SEC_SYSTEM,  ROW_LLM,      L"LLM 演示"},
    {SEC_SYSTEM,  ROW_TTS,      L"TTS 设置"},
    {SEC_SYSTEM,  ROW_ASR,      L"ASR 设置"},
    {SEC_SYSTEM,  ROW_AUTOOFF,  L"自动关机"},
};

static const wchar_t *SETTINGS_SECTION_TITLES[SEC_COUNT] = {
    L"时间与位置",
    L"显示",
    L"首屏",
    L"声音与输入",
    L"系统与智能",
};

typedef struct {
    SettingsMetrics m;
    int32_t content_y0, content_y1, content_h;
    int32_t row_y[ROW_COUNT];
    int32_t row_h[ROW_COUNT];
    int32_t section_title_y[SEC_COUNT];
    int32_t section_card_y[SEC_COUNT];
    int32_t section_card_h[SEC_COUNT];
    int32_t total_h;
    int32_t max_scroll;
    int32_t scroll;
} SettingsMenuLayout;

// 行高（设计值 34 / 38，按基准单位等比换算）。亮度/音量已去掉底部滑块，
// 与普通行同高（34），步进器在行内垂直居中。
static int32_t settings_row_height(const SettingsMetrics *m, int32_t id) {
    // 字号三档是步进行（-/+），比普通行略高一点便于触控
    if (id == ROW_FONT_S || id == ROW_FONT_M || id == ROW_FONT_L) return st_px(m, 38);
    return st_px(m, 34);
}

// 设置菜单当前滚动位置（内容区局部坐标的负偏移）
static int32_t s_menu_scroll = 0;

static int32_t settings_card_width(const SettingsMetrics *m) {
    int32_t w = m->w - st_px(m, ST_CARD_X) * 2;
    if (w < st_px(m, 40)) w = st_px(m, 40);
    return w;
}

static void settings_menu_layout(Global_State *gs, SettingsMenuLayout *L) {
    memset(L, 0, sizeof(*L));
    settings_metrics(gs, &L->m);
    L->content_y0 = st_px(&L->m, ST_HEADER_H) + st_px(&L->m, 2);
    L->content_y1 = L->m.h - st_px(&L->m, 2);
    if (L->content_y1 - L->content_y0 < st_px(&L->m, 20)) {
        L->content_y1 = L->content_y0 + st_px(&L->m, 20);
    }
    L->content_h = L->content_y1 - L->content_y0;

    int32_t y = st_px(&L->m, 4); // 内容区局部坐标
    for (int32_t s = 0; s < SEC_COUNT; s++) {
        L->section_title_y[s] = y;
        y += st_px(&L->m, ST_TITLE_H);
        L->section_card_y[s] = y;
        int32_t card_start = y;
        for (int32_t i = 0; i < ROW_COUNT; i++) {
            if (SETTINGS_ROWS[i].section != s) continue;
            int32_t id = SETTINGS_ROWS[i].id;
            L->row_y[id] = y;
            L->row_h[id] = settings_row_height(&L->m, id);
            y += L->row_h[id];
        }
        L->section_card_h[s] = y - card_start;
        y += st_px(&L->m, ST_SECTION_GAP);
    }
    L->total_h = y;

    L->max_scroll = L->total_h - L->content_h + st_px(&L->m, 4);
    if (L->max_scroll < 0) L->max_scroll = 0;

    s_menu_scroll = settings_clamp(s_menu_scroll, 0, L->max_scroll);
    L->scroll = s_menu_scroll;
}

static int32_t settings_row_screen_y(const SettingsMenuLayout *L, int32_t id) {
    return L->content_y0 + L->row_y[id] - L->scroll;
}

// ===============================================================================
// 设置菜单：行控件几何与绘制
// ===============================================================================

typedef enum {
    ST_HIT_NONE = 0,
    ST_HIT_BACK,
    ST_HIT_ROW,      // 整行（进入编辑器 / 开关 / 状态）
    ST_HIT_MINUS,
    ST_HIT_PLUS,
    ST_HIT_CHIP,
} SettingsHitKind;

typedef struct {
    int32_t kind;
    int32_t row;     // ROW_*
    int32_t chip;    // 分段控件序号
} SettingsHit;

#define ST_STEP_BTN_W (26)
#define ST_STEP_VAL_W (46)
#define ST_STEP_GAP   (6)
#define ST_STEP_H     (22)
#define ST_STEP_R     (8)

// 行尾右边界：设计 24（卡片右缘 10 + 内边距 14）
static int32_t settings_row_right(const SettingsMetrics *m) {
    return m->w - st_px(m, 24);
}

static void settings_stepper_geom(const SettingsMetrics *m, int32_t *minus_x, int32_t *val_x,
                                  int32_t *plus_x, int32_t *btn_y, int32_t row_sy) {
    int32_t btn_w = st_px(m, ST_STEP_BTN_W);
    int32_t val_w = st_px(m, ST_STEP_VAL_W);
    int32_t gap = st_px(m, ST_STEP_GAP);
    int32_t right = settings_row_right(m);
    int32_t total = btn_w + gap + val_w + gap + btn_w;
    int32_t x0 = right - total;
    *minus_x = x0;
    *val_x = x0 + btn_w + gap;
    *plus_x = *val_x + val_w + gap;
    *btn_y = row_sy + st_px(m, 6);
}

static int32_t settings_chip_count(int32_t id) {
    switch (id) {
        case ROW_THEME: return 2;
        case ROW_SPLASH_STYLE: return 2;
        case ROW_SPLASH_COLOR: return 2;
        case ROW_KEYFB: return 4;
        case ROW_TTS:   return 3;
        case ROW_ASR:   return 2;
        default:        return 0;
    }
}

static void settings_chip_text(int32_t id, int32_t idx, const wchar_t **out) {
    static const wchar_t *THEME[] = {L"亮色", L"暗色"};
    static const wchar_t *SPLASH_STYLE[] = {L"底栏渐隐", L"浮动卡片"};
    static const wchar_t *SPLASH_COLOR[] = {L"亮色", L"暗色"};
    static const wchar_t *KEYFB[] = {L"无", L"灯光", L"蜂鸣", L"灯光+蜂鸣"};
    static const wchar_t *TTS[]   = {L"关闭", L"实时", L"统一"};
    static const wchar_t *ASR[]   = {L"编辑后提交", L"立刻提交"};
    *out = L"";
    switch (id) {
        case ROW_THEME: if (idx >= 0 && idx < 2) *out = THEME[idx]; break;
        case ROW_SPLASH_STYLE: if (idx >= 0 && idx < 2) *out = SPLASH_STYLE[idx]; break;
        case ROW_SPLASH_COLOR: if (idx >= 0 && idx < 2) *out = SPLASH_COLOR[idx]; break;
        case ROW_KEYFB: if (idx >= 0 && idx < 4) *out = KEYFB[idx]; break;
        case ROW_TTS:   if (idx >= 0 && idx < 3) *out = TTS[idx]; break;
        case ROW_ASR:   if (idx >= 0 && idx < 2) *out = ASR[idx]; break;
        default: break;
    }
}

static int32_t settings_chip_selected(Global_State *gs, int32_t id) {
    switch (id) {
        case ROW_THEME: return (gs->ui_color_style == UI_COLOR_LIGHT) ? 0 : 1;
        case ROW_SPLASH_STYLE: return (gs->splash_style == SPLASH_STYLE_BAR) ? 0 : 1;
        case ROW_SPLASH_COLOR: return (gs->splash_color_style == SPLASH_COLOR_LIGHT) ? 0 : 1;
        case ROW_KEYFB: return gs->key_feedback_mode & 3;
        case ROW_TTS:   return settings_clamp(gs->tts_req_mode, 0, 2);
        case ROW_ASR:   return (gs->is_auto_submit_after_asr != 0) ? 1 : 0;
        default:        return 0;
    }
}

// 分段控件高度（设计 22）
static int32_t settings_chip_h(const SettingsMetrics *m) {
    return st_px(m, 22);
}

// 分段控件：右对齐，返回总宽度；out_x/out_w 可为 NULL
static int32_t settings_chip_geom(const SettingsMetrics *m, int32_t id,
                                  int32_t *out_x, int32_t *out_w) {
    int32_t n = settings_chip_count(id);
    int32_t widths[8];
    int32_t total = 0;
    const int32_t gap = st_px(m, 4);
    for (int32_t i = 0; i < n; i++) {
        const wchar_t *t = NULL;
        settings_chip_text(id, i, &t);
        int32_t tw = gfx_font_measure_text(m->font_body, (wchar_t *)t);
        int32_t w = tw + st_px(m, 16);
        if (w < st_px(m, 30)) w = st_px(m, 30);
        widths[i] = w;
        total += w;
        if (i > 0) total += gap;
    }
    int32_t x = settings_row_right(m) - total;
    for (int32_t i = 0; i < n; i++) {
        out_x[i] = x;
        out_w[i] = widths[i];
        x += widths[i] + gap;
    }
    return total;
}

static void settings_format_tz(int32_t tzmin, wchar_t *out, size_t n) {
    int32_t v = settings_abs(tzmin);
    swprintf(out, n, L"%lc%02d:%02d", (tzmin < 0) ? L'-' : L'+', v / 60, v % 60);
}

static void settings_menu_row_value(Global_State *gs, int32_t id, wchar_t *out, size_t n) {
    if (id == ROW_DATE) {
        swprintf(out, n, L"%04d-%02d-%02d", (int)gs->year, (int)gs->month, (int)gs->day);
    }
    else if (id == ROW_TIME) {
        wchar_t tz[16];
        settings_format_tz(settings_round(gs->timezone * 60.0f), tz, sizeof(tz) / sizeof(tz[0]));
        swprintf(out, n, L"%02d:%02d  UTC%ls", (int)gs->hour, (int)gs->minute, tz);
    }
    else if (id == ROW_LON || id == ROW_LAT) {
        float v = (id == ROW_LON) ? gs->longitude : gs->latitude;
        int32_t total = settings_round((v < 0.0f ? -v : v) * 3600.0f);
        int32_t deg = total / 3600;
        int32_t rem = total % 3600;
        const wchar_t *hemi;
        if (id == ROW_LON) hemi = (v < 0.0f) ? L"W" : L"E";
        else               hemi = (v < 0.0f) ? L"S" : L"N";
        if (id == ROW_LON) {
            swprintf(out, n, L"%ls %03d\u00B0%02d\u2032%02d\u2033", hemi, deg, rem / 60, rem % 60);
        }
        else {
            swprintf(out, n, L"%ls %02d\u00B0%02d\u2032%02d\u2033", hemi, deg, rem / 60, rem % 60);
        }
    }
    else if (id == ROW_BRIGHT) {
        swprintf(out, n, L"%d%%", (int)((gs->brightness * 100) / 255));
    }
    else if (id == ROW_VOLUME) {
        swprintf(out, n, L"%d%%", (int)((gs->volume * 100) / 255));
    }
    else if (id == ROW_FONT_S || id == ROW_FONT_M || id == ROW_FONT_L) {
        int32_t role = (id == ROW_FONT_S) ? FONT_ROLE_SMALL
                     : (id == ROW_FONT_M) ? FONT_ROLE_MEDIUM : FONT_ROLE_LARGE;
        swprintf(out, n, L"%d", (int)font_scale_px((font_role_t)role));
    }
    else if (id == ROW_FONT) {
        // 注意：这里的 n 是调用方给的**缓冲区长度**，字体个数另用 cnt，别遮蔽
        int32_t cnt = gfx_font_ttf_count();
        int32_t sel = gfx_font_ttf_selected();
        if (cnt <= 0) {
            wcsncpy(out, L"未找到字体", n - 1);
            out[n - 1] = L'\0';
        }
        else {
            const wchar_t *nm = gfx_font_ttf_display_name(sel >= 0 ? sel : 0);
            wcsncpy(out, nm, n - 1);
            out[n - 1] = L'\0';
        }
    }
    else if (id == ROW_AUTOOFF) {
        if (gs->auto_shutdown_minutes <= 0) wcscpy(out, L"关闭");
        else swprintf(out, n, L"%d 分钟", (int)gs->auto_shutdown_minutes);
    }
    else if (id == ROW_LLM) {
        wcscpy(out, (gs->llm_enable_observation != 0) ? L"开" : L"关");
    }
    else {
        out[0] = L'\0';
    }
}

static Ui_RGB settings_rgb(const uint8_t c[3]) {
    return (Ui_RGB){c[0], c[1], c[2]};
}

// 通用按钮命中（仅需矩形；圆角半径不参与命中）
static int32_t settings_button_hit(int32_t x, int32_t y, int32_t w, int32_t h,
                                   int32_t r, int32_t px, int32_t py) {
    Ui_Button b;
    ui_button_init(&b, 0, x, y, w, h);
    b.style = UI_BTN_STYLE_ROUNDED;
    b.radius = (int16_t)r;
    return ui_button_hit(&b, px, py);
}

// 设置页通用按钮主题：常态/按下/选中/选中按下。NULL 表示沿用常态色。
static void settings_button_theme(Ui_Button_Theme *t,
                                  const uint8_t *bg, const uint8_t *bg_press,
                                  const uint8_t *fg, const uint8_t *fg_press,
                                  const uint8_t *bg_sel, const uint8_t *bg_sel_press,
                                  const uint8_t *fg_sel, const uint8_t *fg_sel_press) {
    memset(t, 0, sizeof(*t));
    Ui_RGB nbg = settings_rgb(bg);
    Ui_RGB pbg = settings_rgb(bg_press);
    Ui_RGB nfg = settings_rgb(fg);
    Ui_RGB pfg = settings_rgb(fg_press);
    Ui_RGB sbg = (bg_sel != NULL) ? settings_rgb(bg_sel) : nbg;
    Ui_RGB spbg = (bg_sel_press != NULL) ? settings_rgb(bg_sel_press) : pbg;
    Ui_RGB sfg = (fg_sel != NULL) ? settings_rgb(fg_sel) : nfg;
    Ui_RGB spfg = (fg_sel_press != NULL) ? settings_rgb(fg_sel_press) : pfg;

    for (int32_t i = 0; i < UI_BTN_VIS_COUNT; i++) {
        t->bg[i] = nbg;
        t->fg[i] = nfg;
        t->bg_alpha[i] = 1;
        t->border_alpha[i] = 0;
    }
    t->bg[UI_BTN_VIS_PRESSED] = pbg;
    t->fg[UI_BTN_VIS_PRESSED] = pfg;
    t->bg[UI_BTN_VIS_SELECTED] = sbg;
    t->fg[UI_BTN_VIS_SELECTED] = sfg;
    t->bg[UI_BTN_VIS_SELECTED_PRESSED] = spbg;
    t->fg[UI_BTN_VIS_SELECTED_PRESSED] = spfg;
}

static const uint8_t *settings_icon_fg(const UiSettingsPalette *p, Ui_Button_Visual vis) {
    return (vis == UI_BTN_VIS_PRESSED || vis == UI_BTN_VIS_SELECTED_PRESSED)
        ? p->on_accent : p->accent_ink;
}

// 矢量图标绘制上下文：调色板 + 当前基准单位（用作 content_draw 的 user 指针）
typedef struct {
    const UiSettingsPalette *p;
    int32_t a;
} SettingsIconCtx;

static void settings_minus_content(Nano_GFX *g, const Ui_Button *b,
                                   int32_t base_cx, int32_t base_cy,
                                   Ui_Button_Visual vis, void *user) {
    (void)base_cx; (void)base_cy;
    const SettingsIconCtx *ctx = (const SettingsIconCtx *)user;
    settings_minus(g, b->x + b->w / 2, ui_button_icon_cy(b, vis), ctx->a,
                   settings_icon_fg(ctx->p, vis));
}

static void settings_plus_content(Nano_GFX *g, const Ui_Button *b,
                                  int32_t base_cx, int32_t base_cy,
                                  Ui_Button_Visual vis, void *user) {
    (void)base_cx; (void)base_cy;
    const SettingsIconCtx *ctx = (const SettingsIconCtx *)user;
    settings_plus(g, b->x + b->w / 2, ui_button_icon_cy(b, vis), ctx->a,
                  settings_icon_fg(ctx->p, vis));
}

static void settings_up_content(Nano_GFX *g, const Ui_Button *b,
                                int32_t base_cx, int32_t base_cy,
                                Ui_Button_Visual vis, void *user) {
    (void)base_cx; (void)base_cy;
    const SettingsIconCtx *ctx = (const SettingsIconCtx *)user;
    settings_chevron_up(g, b->x + b->w / 2, ui_button_icon_cy(b, vis), ctx->a,
                        settings_icon_fg(ctx->p, vis));
}

static void settings_down_content(Nano_GFX *g, const Ui_Button *b,
                                  int32_t base_cx, int32_t base_cy,
                                  Ui_Button_Visual vis, void *user) {
    (void)base_cx; (void)base_cy;
    const SettingsIconCtx *ctx = (const SettingsIconCtx *)user;
    settings_chevron_down(g, b->x + b->w / 2, ui_button_icon_cy(b, vis), ctx->a,
                          settings_icon_fg(ctx->p, vis));
}

// 页眉右侧动作胶囊（设置=返回；编辑器=取消/保存）的矩形；绘制与命中共用。
// 纵向一律在页眉内垂直居中（不再用设计常量偏移）。
static void settings_header_action_rect(const SettingsMetrics *m,
                                        int32_t *x, int32_t *y, int32_t *w, int32_t *h) {
    *w = st_px(m, 58);
    *h = st_px(m, 24);
    *x = m->w - st_px(m, 10) - *w;
    *y = (st_px(m, ST_HEADER_H) - *h) / 2;
}

// 页眉左侧「取消」胶囊（编辑器专用）的矩形；绘制与命中共用
static void settings_header_cancel_rect(const SettingsMetrics *m,
                                        int32_t *x, int32_t *y, int32_t *w, int32_t *h) {
    *w = st_px(m, 58);
    *h = st_px(m, 24);
    *x = st_px(m, 10);
    *y = (st_px(m, ST_HEADER_H) - *h) / 2;
}

// 页眉文字的光学垂直居中：与 ui_button 的按钮标签同一口径（按文字实际墨迹盒），
// 返回值可直接作为 gfx_font_draw_text_centered 的 cy。用「行框居中」时 CJK 墨迹会
// 因行框降部留白而整体偏上（960x720 实测偏 3~4px），与装饰竖条/按钮不在一条线上。
static int32_t settings_header_text_cy(uint32_t font, const wchar_t *s, int32_t header_h) {
    Ui_Button b;
    ui_button_init(&b, 0, 0, 0, 1, header_h);
    return ui_button_text_cy(&b, font, s, UI_BTN_VIS_NORMAL);
}

static void settings_draw_header(Global_State *gs, const SettingsMetrics *m,
                                 const UiSettingsPalette *p,
                                 const wchar_t *title, const wchar_t *action,
                                 int32_t action_kind, int32_t center_title) {
    Nano_GFX *gfx = gs->gfx;
    int32_t W = m->w;
    int32_t header_h = st_px(m, ST_HEADER_H);
    // 标题字号：页眉装不下大号字时逐级缩小（正常版面下就是大号字，与改造前一致）；
    // 页眉标题用 Bold（有配套 Bold 字体时是真实粗体，否则合成粗体）。
    uint32_t title_font = GFX_FONT_BOLD(settings_fit_font(header_h, st_px(m, 3), m->px_title, NULL));
    int32_t title_lh = gfx_font_line_height(title_font);
    int32_t title_cy = settings_header_text_cy(title_font, title, header_h);

    if (center_title) {
        // 编辑器：标题居中，左右两侧分别留给「取消」「保存」
        settings_text_centered(gfx, title_font, title, W / 2, title_cy, p->text, 1);
    }
    else {
        // 菜单：标题左侧强调色竖条（与标题墨迹/右侧按钮同一条垂直中线）
        int32_t bar_h = st_px(m, 14);
        int32_t bar_y = (header_h - bar_h) / 2;
        settings_round_rect(gfx, st_px(m, 14), bar_y, st_px(m, 3), bar_h,
                            st_min1(m, 1), p->accent, 1);
        int32_t title_y = title_cy - title_lh / 2;
        if (title_y < 0) title_y = 0;
        settings_text(gfx, title_font, title, st_px(m, 24), title_y, p->text, 1);
    }

    // 右侧动作胶囊（设置=返回；编辑器=取消/保存，由调用方用 action_kind 区分配色）
    int32_t bw, bh, bx, by;
    settings_header_action_rect(m, &bx, &by, &bw, &bh);
    const uint8_t *bg = (action_kind == 0) ? p->header_pill_bg : p->surface;
    const uint8_t *fg = p->text;
    if (action_kind == 1) { bg = p->accent; fg = p->on_accent; }
    else if (action_kind == 2) { bg = p->off_soft; fg = p->off; }

    Ui_Button b;
    ui_button_init(&b, 0, bx, by, bw, bh);
    b.style = UI_BTN_STYLE_PILL;
    b.radius = (int16_t)(bh / 2);
    b.flags = UI_BTN_FLAG_DRAW_BG;
    b.font_id = settings_fit_font(bh, st_px(m, 2), m->px_body, NULL);
    b.bold = (action_kind == 1) ? 1 : 0;   // 主操作（保存）用粗体，返回/取消保持常规
    ui_button_set_text(&b, action, NULL);

    Ui_Button_Theme t;
    settings_button_theme(&t, bg, bg, fg, fg, NULL, NULL, NULL, NULL);
    ui_button_draw(gfx, &b, &t, UI_BTN_VIS_NORMAL);

    // 页眉分隔线
    gfx_draw_rectangle(gfx, 0, (uint32_t)(header_h - 1), (uint32_t)W, 1,
                       p->card_edge[0], p->card_edge[1], p->card_edge[2], 1);
}

static void settings_draw_chip(Nano_GFX *gfx, const SettingsMetrics *m,
                               int32_t x, int32_t y, int32_t w, int32_t h,
                               const wchar_t *text, int32_t selected, int32_t pressed,
                               const UiSettingsPalette *p) {
    Ui_Button b;
    ui_button_init(&b, 0, x, y, w, h);
    b.style = UI_BTN_STYLE_PILL;
    b.radius = (int16_t)(h / 2);
    b.flags = UI_BTN_FLAG_DRAW_BG;
    b.font_id = m->font_body;
    b.selected = selected ? 1 : 0;
    ui_button_set_text(&b, text, NULL);

    Ui_Button_Theme t;
    settings_button_theme(&t,
        p->surface, p->surface_press, p->dim, p->dim,
        p->accent, p->accent_ink, p->on_accent, p->on_accent);

    Ui_Button_Visual vis;
    if (pressed) vis = selected ? UI_BTN_VIS_SELECTED_PRESSED : UI_BTN_VIS_PRESSED;
    else         vis = selected ? UI_BTN_VIS_SELECTED : UI_BTN_VIS_NORMAL;
    ui_button_draw(gfx, &b, &t, vis);
}

// ===============================================================================
// 设置菜单：私有交互状态
// ===============================================================================

static SettingsHit s_menu_press;        // 当前按下目标
static int32_t s_menu_touch_active = 0;
static int32_t s_menu_touch_down_x = 0;
static int32_t s_menu_touch_down_y = 0;
static int32_t s_menu_dragging = 0;
static int32_t s_menu_scroll_at_down = 0;
static int32_t s_menu_repeat_started = 0;
static uint64_t s_menu_repeat_next_ms = 0;

// 拖动速度采样（松手惯性初速度估算）与松手惯性滚动。
// 参数与通用菜单控件 ui_main_menu.c 完全一致：指数平滑 0.6/0.4、停顿 >100ms 速度作废、
// 减速度 2000 px/s²、限速 ±4000 px/s、启动阈值 50 px/s、帧间隔限幅 50ms。
#define ST_FLING_DECEL (2000.0f)
#define ST_FLING_VMAX  (4000.0f)
#define ST_FLING_VMIN  (50.0f)
static float s_menu_track_vel = 0.0f;    // 拖动速度（px/s，指数平滑）
static int32_t s_menu_track_scroll = 0;
static uint64_t s_menu_track_ts = 0;
static float s_menu_fling_vel = 0.0f;    // 惯性速度（px/s，0=未激活）
static float s_menu_fling_scroll = 0.0f; // 惯性滚动位置（浮点 px）
static uint64_t s_menu_fling_ts = 0;

static void settings_menu_hit_test(Global_State *gs, const SettingsMenuLayout *L,
                                   int32_t x, int32_t y, SettingsHit *out) {
    (void)gs;
    memset(out, 0, sizeof(*out));
    out->kind = ST_HIT_NONE;
    out->row = -1;
    out->chip = -1;

    const SettingsMetrics *m = &L->m;
    // 页眉返回
    int32_t bx, by, bw, bh;
    settings_header_action_rect(m, &bx, &by, &bw, &bh);
    if (settings_button_hit(bx, by, bw, bh, bh / 2, x, y)) {
        out->kind = ST_HIT_BACK;
        return;
    }
    if (y < L->content_y0 || y >= L->content_y1) return;

    for (int32_t i = 0; i < ROW_COUNT; i++) {
        int32_t id = SETTINGS_ROWS[i].id;
        int32_t sy = settings_row_screen_y(L, id);
        int32_t sh = L->row_h[id];
        if (y < sy || y >= sy + sh) continue;

        out->row = id;
        if (id == ROW_BRIGHT || id == ROW_VOLUME || id == ROW_AUTOOFF ||
            id == ROW_FONT_S || id == ROW_FONT_M || id == ROW_FONT_L) {
            int32_t minus_x, val_x, plus_x, btn_y;
            if ((id == ROW_FONT_S || id == ROW_FONT_M || id == ROW_FONT_L) && font_scale_locked()) {
                out->kind = ST_HIT_NONE;      // 预置字库：字号不可调
                return;
            }
            settings_stepper_geom(m, &minus_x, &val_x, &plus_x, &btn_y, sy);
            (void)val_x;
            int32_t sbw = st_px(m, ST_STEP_BTN_W);
            int32_t sbh = st_px(m, ST_STEP_H);
            int32_t sbr = st_px(m, ST_STEP_R);
            if (settings_button_hit(minus_x, btn_y, sbw, sbh, sbr, x, y)) {
                out->kind = ST_HIT_MINUS;
                return;
            }
            if (settings_button_hit(plus_x, btn_y, sbw, sbh, sbr, x, y)) {
                out->kind = ST_HIT_PLUS;
                return;
            }
            out->kind = ST_HIT_NONE;
            return;
        }
        if (settings_chip_count(id) > 0) {
            int32_t cx[8], cw[8];
            int32_t n = settings_chip_count(id);
            settings_chip_geom(m, id, cx, cw);
            int32_t ch = settings_chip_h(m);
            int32_t chip_y = sy + (sh - ch) / 2;
            for (int32_t c = 0; c < n; c++) {
                if (settings_button_hit(cx[c], chip_y, cw[c], ch, ch / 2, x, y)) {
                    out->kind = ST_HIT_CHIP;
                    out->chip = c;
                    return;
                }
            }
            out->kind = ST_HIT_NONE;
            return;
        }
        if (id == ROW_IMU) {
            out->kind = ST_HIT_NONE;
            return;
        }
        // 日期/时间/经纬度 / 开关：整行可点
        out->kind = ST_HIT_ROW;
        return;
    }
}

// ===============================================================================
// 设置菜单：动作
// ===============================================================================

static void settings_apply_chip(Global_State *gs, int32_t id, int32_t idx) {
    switch (id) {
        case ROW_THEME:
            gs->ui_color_style = (idx == 0) ? UI_COLOR_LIGHT : UI_COLOR_DARK;
            break;
        case ROW_SPLASH_STYLE:
            gs->splash_style = (idx == 0) ? SPLASH_STYLE_BAR : SPLASH_STYLE_CARD;
            break;
        case ROW_SPLASH_COLOR:
            gs->splash_color_style = (idx == 0) ? SPLASH_COLOR_LIGHT : SPLASH_COLOR_DARK;
            break;
        case ROW_KEYFB:
            gs->key_feedback_mode = idx & 3;
            break;
        case ROW_TTS:
            gs->tts_req_mode = settings_clamp(idx, 0, 2);
            break;
        case ROW_ASR:
            gs->is_auto_submit_after_asr = (idx == 0) ? 0 : 1;
            break;
        default:
            break;
    }
}

static void settings_menu_cycle_key(Global_State *gs, int32_t key_code) {
    switch (key_code) {
        case NANO_KEY_9:
            gs->is_auto_submit_after_asr = (gs->is_auto_submit_after_asr == 0) ? 1 : 0;
            break;
        case NANO_KEY_8:
            gs->tts_req_mode = (settings_clamp(gs->tts_req_mode, 0, 2) + 1) % 3;
            break;
        case NANO_KEY_7:
            gs->llm_enable_observation = (gs->llm_enable_observation == 0) ? 1 : 0;
            break;
        case NANO_KEY_0:
            gs->ui_color_style = (gs->ui_color_style == UI_COLOR_LIGHT) ? UI_COLOR_DARK : UI_COLOR_LIGHT;
            break;
        case NANO_KEY_right:
            gs->key_feedback_mode = (gs->key_feedback_mode + 1) & 3;
            break;
        case NANO_KEY_ctrl: {
            static const int32_t OPTIONS[] = {0, 1, 2, 3, 5, 10, 20, 30, 60};
            const int32_t n = (int32_t)(sizeof(OPTIONS) / sizeof(OPTIONS[0]));
            int32_t idx = 0;
            for (int32_t i = 0; i < n; i++) {
                if (OPTIONS[i] == gs->auto_shutdown_minutes) { idx = i; break; }
            }
            idx = (idx + 1) % n;
            gs->auto_shutdown_minutes = OPTIONS[idx];
            gs->auto_shutdown_deadline = (OPTIONS[idx] > 0)
                ? gs->timestamp + (uint64_t)OPTIONS[idx] * 60000ULL : 0;
            break;
        }
        default:
            break;
    }
}

static void settings_menu_adjust_stepper(Global_State *gs, int32_t id, int32_t dir) {
    if (id == ROW_FONT_S || id == ROW_FONT_M || id == ROW_FONT_L) {
        int32_t role = (id == ROW_FONT_S) ? FONT_ROLE_SMALL
                     : (id == ROW_FONT_M) ? FONT_ROLE_MEDIUM : FONT_ROLE_LARGE;
        font_scale_step((font_role_t)role, dir);
        (void)font_scale_save();     // 立即持久化（下次开机沿用）
        return;
    }
    if (id == ROW_BRIGHT) {
        int32_t v = gs->brightness + dir * 16;
        if (v < 16) v = 16;
        if (v > 255) v = 255;
        gs->brightness = v;
        gfx_set_brightness(gs->gfx, gs->brightness);
    }
    else if (id == ROW_VOLUME) {
        int32_t v = gs->volume + dir * 16;
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        gs->volume = v;
        audio_out_set_master_volume((uint8_t)gs->volume);
    }
    else if (id == ROW_AUTOOFF) {
        static const int32_t OPTIONS[] = {0, 1, 2, 3, 5, 10, 20, 30, 60};
        const int32_t n = (int32_t)(sizeof(OPTIONS) / sizeof(OPTIONS[0]));
        int32_t idx = 0;
        for (int32_t i = 0; i < n; i++) {
            if (OPTIONS[i] == gs->auto_shutdown_minutes) { idx = i; break; }
        }
        idx = (idx + dir + n) % n;
        gs->auto_shutdown_minutes = OPTIONS[idx];
        gs->auto_shutdown_deadline = (OPTIONS[idx] > 0)
            ? gs->timestamp + (uint64_t)OPTIONS[idx] * 60000ULL : 0;
    }
}

// 返回 1 表示状态已切换（调用方不要再绘制菜单）
static int32_t settings_menu_activate(Global_State *gs, const SettingsHit *hit) {
    switch (hit->kind) {
        case ST_HIT_BACK:
            gs->STATE = STATE_SPLASH_SCREEN;
            return 1;
        case ST_HIT_CHIP:
            settings_apply_chip(gs, hit->row, hit->chip);
            return 0;
        case ST_HIT_MINUS:
            settings_menu_adjust_stepper(gs, hit->row, -1);
            return 0;
        case ST_HIT_PLUS:
            settings_menu_adjust_stepper(gs, hit->row, +1);
            return 0;
        case ST_HIT_ROW:
            switch (hit->row) {
                case ROW_DATE:
                    ui_settings_editor_enter(gs, UI_SETTINGS_EDIT_DATE);
                    return 1;
                case ROW_TIME:
                    ui_settings_editor_enter(gs, UI_SETTINGS_EDIT_TIME);
                    return 1;
                case ROW_LON:
                    ui_settings_editor_enter(gs, UI_SETTINGS_EDIT_LONGITUDE);
                    return 1;
                case ROW_LAT:
                    ui_settings_editor_enter(gs, UI_SETTINGS_EDIT_LATITUDE);
                    return 1;
                case ROW_LLM:
                    gs->llm_enable_observation = (gs->llm_enable_observation == 0) ? 1 : 0;
                    return 0;
                case ROW_FONT: {
                    int32_t n = gfx_font_ttf_count();
                    if (n > 1) {
                        int32_t cur = gfx_font_ttf_selected();
                        (void)gfx_font_ttf_select((cur + 1) % n);
                    }
                    return 0;
                }
                case ROW_FONT_RESET:
                    font_scale_reset();      // 恢复当前分辨率的预置值（内部会落盘）
                    return 0;
                default:
                    return 0;
            }
        default:
            return 0;
    }
}

// ===============================================================================
// 设置菜单：绘制
// ===============================================================================

static void settings_draw_stepper(Global_State *gs, const SettingsMetrics *m,
                                  const UiSettingsPalette *p,
                                  int32_t id, int32_t sy,
                                  const SettingsHit *press) {
    Nano_GFX *gfx = gs->gfx;
    int32_t minus_x, val_x, plus_x, btn_y;
    settings_stepper_geom(m, &minus_x, &val_x, &plus_x, &btn_y, sy);

    int32_t press_minus = (press != NULL && press->kind == ST_HIT_MINUS && press->row == id);
    int32_t press_plus = (press != NULL && press->kind == ST_HIT_PLUS && press->row == id);

    Ui_Button_Theme step_theme;
    settings_button_theme(&step_theme,
        p->surface, p->accent, p->accent_ink, p->on_accent,
        NULL, NULL, NULL, NULL);

    SettingsIconCtx icon = { p, m->a };
    int32_t btn_w = st_px(m, ST_STEP_BTN_W);
    int32_t btn_h = st_px(m, ST_STEP_H);
    int32_t btn_r = st_px(m, ST_STEP_R);

    Ui_Button b;
    ui_button_init(&b, 0, minus_x, btn_y, btn_w, btn_h);
    b.style = UI_BTN_STYLE_ROUNDED;
    b.radius = (int16_t)btn_r;
    b.flags = UI_BTN_FLAG_DRAW_BG;
    b.content_draw = settings_minus_content;
    b.content_user = (void *)&icon;
    b.press_icon_dy = (int8_t)st_min1(m, 1);
    ui_button_draw(gfx, &b, &step_theme, press_minus ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL);

    ui_button_init(&b, 1, plus_x, btn_y, btn_w, btn_h);
    b.style = UI_BTN_STYLE_ROUNDED;
    b.radius = (int16_t)btn_r;
    b.flags = UI_BTN_FLAG_DRAW_BG;
    b.content_draw = settings_plus_content;
    b.content_user = (void *)&icon;
    b.press_icon_dy = (int8_t)st_min1(m, 1);
    ui_button_draw(gfx, &b, &step_theme, press_plus ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL);

    wchar_t value[32];
    settings_menu_row_value(gs, id, value, sizeof(value) / sizeof(value[0]));
    settings_text_centered(gfx, m->font_body, value,
                           val_x + st_px(m, ST_STEP_VAL_W) / 2, btn_y + btn_h / 2, p->text, 1);

}

// 行标签可用宽度：控件左缘 - 标签左内边距 - 间隙（值行单独处理）
static int32_t settings_row_label_max(const SettingsMetrics *m, int32_t id,
                                      int32_t card_x, int32_t card_w) {
    int32_t label_x = card_x + st_px(m, 14);
    int32_t limit = card_x + card_w - st_px(m, 8);
    if (id == ROW_BRIGHT || id == ROW_VOLUME || id == ROW_AUTOOFF ||
        id == ROW_FONT_S || id == ROW_FONT_M || id == ROW_FONT_L) {
        int32_t minus_x, val_x, plus_x, btn_y;
        settings_stepper_geom(m, &minus_x, &val_x, &plus_x, &btn_y, 0);
        limit = minus_x - st_px(m, 6);
    }
    else if (id == ROW_FONT_RESET) {
        limit = settings_row_right(m) - st_px(m, 56) - st_px(m, 6);
    }
    else if (settings_chip_count(id) > 0) {
        int32_t cx[8], cw[8];
        settings_chip_geom(m, id, cx, cw);
        limit = cx[0] - st_px(m, 6);
    }
    else if (id == ROW_IMU) {
        limit = settings_row_right(m) - st_px(m, 68) - st_px(m, 6);
    }
    else if (id == ROW_LLM) {
        limit = settings_row_right(m) - st_px(m, 42) - st_px(m, 30);
    }
    return limit - label_x;
}

static void settings_draw_row(Global_State *gs, const UiSettingsPalette *p,
                              const SettingsMenuLayout *L, int32_t id,
                              const SettingsHit *press) {
    Nano_GFX *gfx = gs->gfx;
    const SettingsMetrics *m = &L->m;
    int32_t sy = settings_row_screen_y(L, id);
    int32_t sh = L->row_h[id];
    int32_t card_w = settings_card_width(m);
    int32_t card_x = st_px(m, ST_CARD_X);

    // 只绘制与内容区相交的行
    if (sy + sh <= L->content_y0 || sy >= L->content_y1) return;

    const SettingsRowDef *def = NULL;
    for (int32_t i = 0; i < ROW_COUNT; i++) {
        if (SETTINGS_ROWS[i].id == id) { def = &SETTINGS_ROWS[i]; break; }
    }
    if (def == NULL) return;

    // 整行按下高亮（开关/进入类）
    if (press != NULL && press->kind == ST_HIT_ROW && press->row == id) {
        settings_round_rect(gfx, card_x + st_px(m, 2), sy + st_px(m, 1),
                            card_w - st_px(m, 4), sh - st_px(m, 2),
                            st_px(m, 8), p->surface_press, 1);
    }

    int32_t label_h = m->lh_body;
    int32_t label_y = sy + (sh - label_h) / 2;
    int32_t label_x = card_x + st_px(m, 14);
    int32_t label_w = gfx_font_measure_text(m->font_body, (wchar_t *)def->label);

    if (id == ROW_DATE || id == ROW_TIME || id == ROW_LON || id == ROW_LAT || id == ROW_FONT) {
        wchar_t value[48];
        settings_menu_row_value(gs, id, value, sizeof(value) / sizeof(value[0]));
        int32_t right = settings_row_right(m);
        // 标签与右对齐的值分栏：标签最多占 45%，值占剩下的（大字号时各自截断而不是压字）
        int32_t lab_max = (card_w * 45) / 100;
        settings_text_left_max(gfx, m->font_body, def->label, label_x, label_y, lab_max, p->text, 1);
        int32_t used = (label_w < lab_max) ? label_w : lab_max;
        int32_t value_right = right - st_px(m, 16);
        int32_t value_max = value_right - (label_x + used + st_px(m, 6));
        settings_text_right_max(gfx, m->font_body, value, value_right, label_y, value_max, p->text, 1);
        settings_chevron_right(gfx, right - st_px(m, 4), sy + sh / 2, m->a, p->dim);
        return;
    }
    settings_text_left_max(gfx, m->font_body, def->label, label_x, label_y,
                           settings_row_label_max(m, id, card_x, card_w), p->text, 1);
    if (id == ROW_BRIGHT || id == ROW_VOLUME || id == ROW_AUTOOFF ||
             id == ROW_FONT_S || id == ROW_FONT_M || id == ROW_FONT_L) {
        int32_t is_size_row = (id == ROW_FONT_S || id == ROW_FONT_M || id == ROW_FONT_L);
        if (is_size_row && font_scale_locked()) {
            // 「预置字库」模式：字号固定（12/12/16），不画步进按钮，只显示数值
            wchar_t value[16];
            settings_menu_row_value(gs, id, value, sizeof(value) / sizeof(value[0]));
            int32_t vr = m->w - st_px(m, 28);
            settings_text_right_max(gfx, m->font_body, value, vr, label_y,
                                    vr - (label_x + st_px(m, 6)), p->dim, 1);
        }
        else {
            settings_draw_stepper(gs, m, p, id, sy, press);
        }
    }
    else if (id == ROW_FONT_RESET) {
        // 恢复默认：整行可点（走 ST_HIT_ROW → settings_menu_activate）
        const wchar_t *txt = L"恢复";
        int32_t pw = st_px(m, 56), ph = st_px(m, 22);
        int32_t px = settings_row_right(m) - pw;
        int32_t py = sy + (sh - ph) / 2;
        int32_t pressed = (press != NULL && press->kind == ST_HIT_ROW && press->row == id);
        settings_round_rect(gfx, px, py, pw, ph, ph / 2, pressed ? p->surface_press : p->track, 1);
        settings_text_centered(gfx, m->font_body, txt, px + pw / 2, py + ph / 2, p->text, 1);
    }
    else if (settings_chip_count(id) > 0) {
        int32_t n = settings_chip_count(id);
        int32_t cx[8], cw[8];
        settings_chip_geom(m, id, cx, cw);
        int32_t ch = settings_chip_h(m);
        int32_t chip_y = sy + (sh - ch) / 2;
        int32_t sel = settings_chip_selected(gs, id);
        for (int32_t c = 0; c < n; c++) {
            const wchar_t *t = NULL;
            settings_chip_text(id, c, &t);
            int32_t pressed = (press != NULL && press->kind == ST_HIT_CHIP &&
                               press->row == id && press->chip == c);
            settings_draw_chip(gfx, m, cx[c], chip_y, cw[c], ch, t, c == sel, pressed, p);
        }
    }
    else if (id == ROW_IMU) {
        // 状态指示（不做可切换开关：姿态传感器由平台能力决定）
        const wchar_t *txt;
        const uint8_t *bg;
        const uint8_t *fg;
#ifdef IMU_ENABLED
        txt = L"已启用"; bg = p->on_soft; fg = p->on;
#else
        txt = L"不可用"; bg = p->off_soft; fg = p->off;
#endif
        int32_t pw = st_px(m, 68), ph = st_px(m, 22);
        int32_t px = settings_row_right(m) - pw;
        int32_t py = sy + (sh - ph) / 2;
        settings_round_rect(gfx, px, py, pw, ph, ph / 2, bg, 1);
        settings_text_centered(gfx, m->font_body, txt, px + pw / 2, py + ph / 2, fg, 1);
    }
    else if (id == ROW_LLM) {
        int32_t on = (gs->llm_enable_observation != 0);
        int32_t sw = st_px(m, 42);
        int32_t sx = settings_row_right(m) - sw;
        int32_t syy = sy + (sh - st_px(m, 22)) / 2;
        settings_switch(gfx, sx, syy, on, m, p);
        int32_t vr = sx - st_px(m, 10);
        settings_text_right_max(gfx, m->font_body, on ? L"开" : L"关", vr,
                                sy + (sh - label_h) / 2,
                                vr - (label_x + st_px(m, 6)), on ? p->on : p->off, 1);
    }
}

// 列表滚动条（右侧竖条 + 滑块；纯指示，滚动仍由触屏拖动/滚轮/上下键驱动）
static void settings_draw_scrollbar(Global_State *gs, const UiSettingsPalette *p,
                                    const SettingsMenuLayout *L) {
    if (L->max_scroll <= 0) return;
    Nano_GFX *gfx = gs->gfx;
    const SettingsMetrics *m = &L->m;
    int32_t sw = st_min1(m, 3);
    int32_t x = m->w - st_px(m, 7);
    int32_t y = L->content_y0 + st_px(m, 3);
    int32_t h = L->content_h - st_px(m, 6);
    int32_t min_thumb = st_px(m, 20);
    if (h < min_thumb) return;
    settings_round_rect(gfx, x, y, sw, h, sw / 2, p->track, 1);
    int32_t thumb_h = h * L->content_h / L->total_h;
    if (thumb_h < min_thumb) thumb_h = min_thumb;
    if (thumb_h > h) thumb_h = h;
    int32_t travel = h - thumb_h;
    int32_t thumb_y = y + (L->max_scroll > 0 ? travel * L->scroll / L->max_scroll : 0);
    settings_round_rect(gfx, x, thumb_y, sw, thumb_h, sw / 2, p->accent, 150);
}

void ui_settings_menu_draw(Global_State *gs) {
    Nano_GFX *gfx = gs->gfx;
    UiSettingsPalette p;
    settings_palette(gs, &p);
    SettingsMenuLayout L;
    settings_menu_layout(gs, &L);

    settings_bg(gfx, &p);

    // 内容裁剪区：行/卡片/文字都限制在页眉与屏底之间
    gfx_set_clip(gfx, 0, L.content_y0, (int32_t)gfx->width, L.content_h);
    const SettingsMetrics *m = &L.m;
    int32_t card_w = settings_card_width(m);
    int32_t card_x = st_px(m, ST_CARD_X);
    int32_t card_r = st_px(m, ST_CARD_R);

    for (int32_t s = 0; s < SEC_COUNT; s++) {
        // 整组都在视口外（含「标题已露出但一行都没有」的情况）：跳过，
        // 避免列表底部出现一张只有上边框的空卡片。
        int32_t any_visible = 0;
        for (int32_t i = 0; i < ROW_COUNT; i++) {
            if (SETTINGS_ROWS[i].section != s) continue;
            int32_t id = SETTINGS_ROWS[i].id;
            int32_t sy = settings_row_screen_y(&L, id);
            if (sy + L.row_h[id] > L.content_y0 && sy < L.content_y1) {
                any_visible = 1;
                break;
            }
        }
        if (!any_visible) continue;

        // 分组标题
        int32_t ty = L.content_y0 + L.section_title_y[s] - L.scroll;
        if (ty + st_px(m, ST_TITLE_H) > L.content_y0 && ty < L.content_y1) {
            settings_text(gfx, GFX_FONT_BOLD(m->font_body), SETTINGS_SECTION_TITLES[s],
                          card_x + st_px(m, 8), ty + st_px(m, 4), p.dim, 1);
        }

        // 分组卡片
        int32_t cy = L.content_y0 + L.section_card_y[s] - L.scroll;
        int32_t ch = L.section_card_h[s];
        if (cy + ch > L.content_y0 && cy < L.content_y1) {
            settings_round_rect(gfx, card_x, cy, card_w, ch, card_r, p.card_edge, 1);
            settings_round_rect(gfx, card_x + 1, cy + 1, card_w - 2, ch - 2,
                                card_r - 1, p.card, 1);
        }

        // 行间分隔线 + 行内容
        int32_t last_id = -1;
        for (int32_t i = 0; i < ROW_COUNT; i++) {
            if (SETTINGS_ROWS[i].section != s) continue;
            last_id = SETTINGS_ROWS[i].id;
        }
        for (int32_t i = 0; i < ROW_COUNT; i++) {
            if (SETTINGS_ROWS[i].section != s) continue;
            int32_t id = SETTINGS_ROWS[i].id;
            int32_t sy = settings_row_screen_y(&L, id);
            int32_t sh = L.row_h[id];
            if (id != last_id) {
                int32_t sep_y = sy + sh - 1;
                if (sep_y > L.content_y0 && sep_y < L.content_y1) {
                    gfx_draw_rectangle(gfx, (uint32_t)(card_x + st_px(m, 14)), (uint32_t)sep_y,
                                       (uint32_t)(card_w - st_px(m, 28)), 1,
                                       p.card_edge[0], p.card_edge[1], p.card_edge[2], 1);
                }
            }
            settings_draw_row(gs, &p, &L, id, &s_menu_press);
        }
    }

    gfx_reset_clip(gfx);

    // 页眉（裁剪区外，最后绘制，避免被列表内容覆盖）
    settings_draw_header(gs, m, &p, L"系统设置", L"返回", 0, 0);
    settings_draw_scrollbar(gs, &p, &L);

    gfx_refresh(gfx);
}

// ===============================================================================
// 设置菜单：事件
// ===============================================================================

void ui_settings_menu_enter(Global_State *gs, int32_t reset) {
    if (reset) s_menu_scroll = 0;
    memset(&s_menu_press, 0, sizeof(s_menu_press));
    s_menu_press.row = -1;
    s_menu_press.chip = -1;
    s_menu_touch_active = 0;
    s_menu_dragging = 0;
    s_menu_repeat_started = 0;
    s_menu_track_vel = 0.0f;
    s_menu_fling_vel = 0.0f;
    (void)gs;
}

void ui_settings_menu_event(Key_Event *ke, Global_State *gs) {
    SettingsMetrics em;
    settings_metrics(gs, &em);
    int32_t drag_dx = st_px(&em, 8);
    int32_t drag_dy = st_px(&em, 6);

    // 松手惯性（fling）：动画激活期间本 handler 每帧推进一次；任意新触摸/按键/滚轮
    // 立即终止动画（随后的输入逻辑以当前滚动位置接管）。参数同 ui_main_menu.c。
    if (s_menu_fling_vel != 0.0f) {
        if (ke->is_touching || ke->touch_edge != 0 || ke->key_edge != 0 || ke->wheel_dy != 0) {
            s_menu_fling_vel = 0.0f;
        }
        else {
            uint64_t now = get_timestamp_in_ms();
            float dt_s = (float)(now - s_menu_fling_ts) / 1000.0f;
            s_menu_fling_ts = now;
            if (dt_s > 0.05f) dt_s = 0.05f;   // 帧间隔异常（阻塞/掉帧）时限幅，避免跳动
            if (dt_s > 0.0f) {
                SettingsMenuLayout L;
                settings_menu_layout(gs, &L);
                float scroll = s_menu_fling_scroll + s_menu_fling_vel * dt_s;
                float decel = ST_FLING_DECEL * dt_s;      // 线性减速度，速度归零即停
                if (s_menu_fling_vel > 0.0f) {
                    s_menu_fling_vel -= decel;
                    if (s_menu_fling_vel < 0.0f) s_menu_fling_vel = 0.0f;
                }
                else {
                    s_menu_fling_vel += decel;
                    if (s_menu_fling_vel > 0.0f) s_menu_fling_vel = 0.0f;
                }
                if (scroll <= 0.0f) {
                    scroll = 0.0f;
                    s_menu_fling_vel = 0.0f;
                }
                if (scroll >= (float)L.max_scroll) {
                    scroll = (float)L.max_scroll;
                    s_menu_fling_vel = 0.0f;
                }
                s_menu_fling_scroll = scroll;
                int32_t next = (int32_t)scroll;
                if (next != s_menu_scroll) {
                    s_menu_scroll = next;
                    ui_settings_menu_draw(gs);
                }
            }
        }
    }

    // 实体键盘（下降沿 -1 短按 / -2 长按重复）
    if (ke->key_code != NANO_KEY_IDLE && (ke->key_edge == -1 || ke->key_edge == -2)) {
        int32_t key = ke->key_code;
        settings_menu_cycle_key(gs, key);

        if (key == NANO_KEY_esc) {
            gs->STATE = STATE_SPLASH_SCREEN;
            return;
        }
        if (key == NANO_KEY_1) {
            ui_settings_editor_enter(gs, UI_SETTINGS_EDIT_DATE);
            return;
        }
        if (key == NANO_KEY_2) {
            ui_settings_editor_enter(gs, UI_SETTINGS_EDIT_TIME);
            return;
        }
        if (key == NANO_KEY_4) {
            ui_settings_editor_enter(gs, UI_SETTINGS_EDIT_LONGITUDE);
            return;
        }
        if (key == NANO_KEY_5) {
            ui_settings_editor_enter(gs, UI_SETTINGS_EDIT_LATITUDE);
            return;
        }
        if (key == NANO_KEY_3) {
            settings_menu_adjust_stepper(gs, ROW_BRIGHT, +1);
        }
        else if (key == NANO_KEY_6) {
            settings_menu_adjust_stepper(gs, ROW_VOLUME, +1);
        }
        else if (key == NANO_KEY_up) {
            s_menu_scroll = settings_clamp(s_menu_scroll - st_px(&em, 30), 0, 100000);
        }
        else if (key == NANO_KEY_down) {
            s_menu_scroll += st_px(&em, 30);
        }
        else {
            // 数字/0/Ctrl/左右键的循环切换已在 settings_menu_cycle_key 中完成
        }
        ui_settings_menu_draw(gs);
        return;
    }

    // 触屏：按下沿
    if (ke->touch_edge & TOUCH_EDGE_DOWN) {
        s_menu_touch_active = 1;
        s_menu_touch_down_x = ke->touch_down_x;
        s_menu_touch_down_y = ke->touch_down_y;
        s_menu_dragging = 0;
        s_menu_repeat_started = 0;
        s_menu_scroll_at_down = s_menu_scroll;
        s_menu_fling_vel = 0.0f;
        s_menu_track_vel = 0.0f;
        s_menu_track_scroll = s_menu_scroll;
        s_menu_track_ts = get_timestamp_in_ms();

        SettingsMenuLayout L;
        settings_menu_layout(gs, &L);
        settings_menu_hit_test(gs, &L, ke->touch_down_x, ke->touch_down_y, &s_menu_press);
        if (s_menu_press.kind == ST_HIT_MINUS || s_menu_press.kind == ST_HIT_PLUS) {
            s_menu_repeat_next_ms = gs->timestamp + 420;
        }
        else {
            s_menu_repeat_next_ms = 0;
        }
        ui_settings_menu_draw(gs);
    }

    // 触屏：按住（拖动滚动 / 步进器连续调整）
    if (ke->is_touching && s_menu_touch_active) {
        int32_t dx = settings_abs(ke->touch_x - s_menu_touch_down_x);
        int32_t dy = settings_abs(ke->touch_y - s_menu_touch_down_y);
        if (!s_menu_dragging && (dy > drag_dy || dx > drag_dx)) {
            s_menu_dragging = 1;
            memset(&s_menu_press, 0, sizeof(s_menu_press));
            s_menu_press.kind = ST_HIT_NONE;
            s_menu_press.row = -1;
            s_menu_press.chip = -1;
        }

        if (s_menu_dragging) {
            SettingsMenuLayout L;
            settings_menu_layout(gs, &L);
            int32_t new_scroll = s_menu_scroll_at_down - (ke->touch_y - s_menu_touch_down_y);
            new_scroll = settings_clamp(new_scroll, 0, L.max_scroll);
            if (new_scroll != s_menu_scroll) {
                s_menu_scroll = new_scroll;
                ui_settings_menu_draw(gs);
            }
            // 拖动速度采样：指数平滑（0.6/0.4），供松手惯性初速度估算
            uint64_t now = get_timestamp_in_ms();
            uint32_t dt_ms = (uint32_t)(now - s_menu_track_ts);
            if (dt_ms > 0) {
                float v_inst = (float)(new_scroll - s_menu_track_scroll) * 1000.0f / (float)dt_ms;
                s_menu_track_vel = s_menu_track_vel * 0.6f + v_inst * 0.4f;
                s_menu_track_scroll = new_scroll;
                s_menu_track_ts = now;
            }
        }
        else if (s_menu_press.kind == ST_HIT_MINUS || s_menu_press.kind == ST_HIT_PLUS) {
            if (s_menu_repeat_next_ms != 0 && gs->timestamp >= s_menu_repeat_next_ms) {
                settings_menu_adjust_stepper(gs, s_menu_press.row,
                                             s_menu_press.kind == ST_HIT_PLUS ? +1 : -1);
                s_menu_repeat_started = 1;
                s_menu_repeat_next_ms = gs->timestamp + 90;
                ui_settings_menu_draw(gs);
            }
        }
        return;
    }

    // 滚轮/触控板：直接按像素滚动卡片列表（说明见 ui.c ui_wheel_scroll_clamp）。
    // 手指拖动进行中不抢输入；拖动/点按状态机完全不受影响。
    if (ke->wheel_dy != 0) {
        int32_t wdy = ke->wheel_dy;
        ke->wheel_dy = 0;
        if (!s_menu_touch_active) {
            SettingsMenuLayout L;
            settings_menu_layout(gs, &L);
            // 滚轮增量到达这里时已由页面按逻辑分辨率（320×240 基准）等比换算成帧缓冲像素，
            // 版面几何也已按分辨率/字号缩放，直接作用到滚动位置即可（勿再乘 a/12，否则双重缩放）。
            int32_t next = ui_wheel_scroll_clamp(s_menu_scroll, wdy, L.max_scroll);
            if (next != s_menu_scroll) {
                s_menu_scroll = next;
                ui_settings_menu_draw(gs);
            }
        }
    }

    // 触屏：松开沿
    if (ke->touch_edge & TOUCH_EDGE_UP) {
        int32_t changed_state = 0;
        int32_t was_dragging = s_menu_dragging;   // 真实拖动轨迹（已做速度采样）
        // 同一帧内到达的 DOWN+UP（滚轮合成手势、极快点按）没有中间电平帧可做
        // 拖动判定：这里用按下点与松开点的总位移补判，避免把滑动误认成点按。
        if (s_menu_touch_active && !s_menu_dragging) {
            int32_t dx = settings_abs(ke->touch_x - s_menu_touch_down_x);
            int32_t dy = settings_abs(ke->touch_y - s_menu_touch_down_y);
            if (dx > drag_dx || dy > drag_dy) {
                s_menu_dragging = 1;
                SettingsMenuLayout L;
                settings_menu_layout(gs, &L);
                int32_t ns = settings_clamp(s_menu_scroll_at_down -
                                            (ke->touch_y - s_menu_touch_down_y),
                                            0, L.max_scroll);
                if (ns != s_menu_scroll) {
                    s_menu_scroll = ns;
                    ui_settings_menu_draw(gs);
                }
            }
        }
        if (s_menu_touch_active && !s_menu_dragging) {
            SettingsHit up_hit;
            SettingsMenuLayout L;
            settings_menu_layout(gs, &L);
            settings_menu_hit_test(gs, &L, ke->touch_x, ke->touch_y, &up_hit);

            int32_t same = (up_hit.kind == s_menu_press.kind && up_hit.row == s_menu_press.row &&
                            up_hit.chip == s_menu_press.chip);
            if (same && s_menu_press.kind != ST_HIT_NONE) {
                if (s_menu_press.kind == ST_HIT_MINUS || s_menu_press.kind == ST_HIT_PLUS) {
                    if (!s_menu_repeat_started) {
                        settings_menu_adjust_stepper(gs, s_menu_press.row,
                                                     s_menu_press.kind == ST_HIT_PLUS ? +1 : -1);
                    }
                }
                else {
                    changed_state = settings_menu_activate(gs, &s_menu_press);
                }
            }
        }

        // 松手惯性（fling）：只有真实拖动轨迹才启动；手指停顿过久（>100ms 无新采样）
        // 速度作废。参数与通用菜单控件一致（限速/启动阈值见 ST_FLING_*）。
        if (was_dragging && !changed_state) {
            uint64_t now = get_timestamp_in_ms();
            float v0 = (now - s_menu_track_ts <= 100) ? s_menu_track_vel : 0.0f;
            if (v0 > ST_FLING_VMAX) v0 = ST_FLING_VMAX;
            if (v0 < -ST_FLING_VMAX) v0 = -ST_FLING_VMAX;
            if (v0 > ST_FLING_VMIN || v0 < -ST_FLING_VMIN) {
                s_menu_fling_vel = v0;
                s_menu_fling_scroll = (float)s_menu_scroll;
                s_menu_fling_ts = now;
            }
        }

        memset(&s_menu_press, 0, sizeof(s_menu_press));
        s_menu_press.row = -1;
        s_menu_press.chip = -1;
        s_menu_touch_active = 0;
        s_menu_dragging = 0;
        s_menu_repeat_started = 0;

        if (!changed_state) ui_settings_menu_draw(gs);
        return;
    }

    // 电平丢失（异常路径）：清理按住状态
    if (!ke->is_touching && s_menu_touch_active && !(ke->touch_edge & TOUCH_EDGE_UP)) {
        s_menu_touch_active = 0;
        s_menu_dragging = 0;
        s_menu_repeat_started = 0;
        memset(&s_menu_press, 0, sizeof(s_menu_press));
        s_menu_press.row = -1;
        s_menu_press.chip = -1;
    }
}

// ===============================================================================
// 日期/时间/经纬度编辑器
// ===============================================================================

static int32_t s_edit_type = UI_SETTINGS_EDIT_DATE;
static int32_t s_edit_focus = 0;

// 编辑中的值（进入编辑器时从 Global_State 捕获；保存时写回）
static int32_t e_year, e_month, e_day;
static int32_t e_hour, e_minute;
static int32_t e_tzmin;
static int32_t e_arcsec;   // 纬度/经度的绝对秒数（0..max）
static int32_t e_negative; // 1=西经/南纬

// 进入编辑器时的快照（撤销）
static int32_t o_year, o_month, o_day, o_hour, o_minute, o_tzmin, o_arcsec, o_negative;

// 编辑器交互状态
typedef enum {
    ED_HIT_NONE = 0,
    ED_HIT_CANCEL,
    ED_HIT_SAVE,
    ED_HIT_UP,
    ED_HIT_DOWN,
    ED_HIT_VALUE,
    ED_HIT_QUICK0,
    ED_HIT_QUICK1,
    ED_HIT_QUICK2,
} EditorHitKind;

typedef struct {
    int32_t kind;
    int32_t col;
    int32_t idx;
} EditorHit;

static EditorHit s_edit_press;
static int32_t s_edit_touch_active = 0;
static int32_t s_edit_down_x = 0;
static int32_t s_edit_down_y = 0;
static int32_t s_edit_moved = 0;
static int32_t s_edit_repeat_started = 0;
static uint64_t s_edit_repeat_next_ms = 0;

static const wchar_t *settings_edit_title(int32_t type) {
    switch (type) {
        case UI_SETTINGS_EDIT_DATE: return L"日期";
        case UI_SETTINGS_EDIT_TIME: return L"时间与时区";
        case UI_SETTINGS_EDIT_LONGITUDE: return L"经度";
        default: return L"纬度";
    }
}

static int32_t settings_is_leap(int32_t y) {
    return ((y % 4 == 0) && (y % 100 != 0)) || (y % 400 == 0);
}

static int32_t settings_days_in_month(int32_t y, int32_t m) {
    static const int32_t DAYS[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (m < 1) m = 1;
    if (m > 12) m = 12;
    if (m == 2 && settings_is_leap(y)) return 29;
    return DAYS[m - 1];
}

static int32_t settings_arcsec_max(int32_t type) {
    return (type == UI_SETTINGS_EDIT_LONGITUDE ? 180 : 90) * 3600;
}

static void settings_edit_capture(Global_State *gs, int32_t type) {
    e_year = gs->year;
    e_month = gs->month;
    e_day = gs->day;
    e_hour = gs->hour;
    e_minute = gs->minute;
    e_tzmin = settings_round(gs->timezone * 60.0f);
    e_tzmin = settings_clamp(e_tzmin, -12 * 60, 14 * 60);

    e_negative = 0;
    e_arcsec = 0;
    if (type == UI_SETTINGS_EDIT_LONGITUDE || type == UI_SETTINGS_EDIT_LATITUDE) {
        float v = (type == UI_SETTINGS_EDIT_LONGITUDE) ? gs->longitude : gs->latitude;
        if (v < 0.0f) { e_negative = 1; v = -v; }
        e_arcsec = settings_round(v * 3600.0f);
        e_arcsec = settings_clamp(e_arcsec, 0, settings_arcsec_max(type));
    }

    o_year = e_year; o_month = e_month; o_day = e_day;
    o_hour = e_hour; o_minute = e_minute; o_tzmin = e_tzmin;
    o_arcsec = e_arcsec; o_negative = e_negative;
}

static void settings_edit_clamp_day(void) {
    if (e_month < 1) e_month = 1;
    if (e_month > 12) e_month = 12;
    int32_t dim = settings_days_in_month(e_year, e_month);
    if (e_day < 1) e_day = 1;
    if (e_day > dim) e_day = dim;
}

static void settings_edit_adjust(Global_State *gs, int32_t col, int32_t dir) {
    if (s_edit_type == UI_SETTINGS_EDIT_DATE) {
        if (col == 0) {
            e_year = settings_clamp(e_year + dir, 1970, 2099);
            settings_edit_clamp_day();
        }
        else if (col == 1) {
            e_month = ((e_month - 1 + dir) % 12 + 12) % 12 + 1;
            settings_edit_clamp_day();
        }
        else {
            int32_t dim = settings_days_in_month(e_year, e_month);
            if (dir > 0) { e_day = (e_day >= dim) ? 1 : e_day + 1; }
            else         { e_day = (e_day <= 1) ? dim : e_day - 1; }
        }
    }
    else if (s_edit_type == UI_SETTINGS_EDIT_TIME) {
        if (col == 0) {
            e_hour = ((e_hour + dir) % 24 + 24) % 24;
        }
        else if (col == 1) {
            // 分钟步进跨 0/59 时向小时进位/借位（成熟的步进器行为）
            int32_t next = e_minute + dir;
            if (next >= 60) {
                e_minute = 0;
                e_hour = (e_hour + 1) % 24;
            }
            else if (next < 0) {
                e_minute = 59;
                e_hour = (e_hour + 23) % 24;
            }
            else {
                e_minute = next;
            }
        }
        else {
            e_tzmin = settings_clamp(e_tzmin + dir * 15, -12 * 60, 14 * 60);
        }
    }
    else {
        int32_t maxsec = settings_arcsec_max(s_edit_type);
        int32_t step = (col == 0) ? 3600 : ((col == 1) ? 60 : 1);
        e_arcsec = settings_clamp(e_arcsec + dir * step, 0, maxsec);
    }
    (void)gs;
}

static void settings_edit_quick_now(Global_State *gs) {
    if (s_edit_type == UI_SETTINGS_EDIT_DATE) {
        e_year = gs->year;
        e_month = gs->month;
        e_day = gs->day;
        settings_edit_clamp_day();
    }
    else if (s_edit_type == UI_SETTINGS_EDIT_TIME) {
        e_hour = gs->hour;
        e_minute = gs->minute;
    }
}

static void settings_edit_quick_reset(void) {
    e_year = o_year; e_month = o_month; e_day = o_day;
    e_hour = o_hour; e_minute = o_minute; e_tzmin = o_tzmin;
    e_arcsec = o_arcsec; e_negative = o_negative;
}

// 把「宿主本地墙钟时间」写入系统时钟：
//   mktime 按宿主时区把 struct tm 解释为本地时刻，gmtime 再转成 set_sys_time 需要的
//   UTC 字段。这样无论 gs->timezone（天文计算用）与宿主时区是否一致，保存后界面
//   显示的年月日时分秒都与编辑器里看到的一致；改变时区也不会把墙钟拨快/拨慢。
//   mktime 失败（极老/极新日期，或嵌入式 libc 的 TZ 支持缺失）时退回按 gs->timezone
//   做纯算术换算，保持与原实现相同的兜底行为。
static void settings_commit_local_time(int32_t y, int32_t mo, int32_t d,
                                       int32_t h, int32_t mi, int32_t s,
                                       float tz_fallback) {
    struct tm tmv;
    memset(&tmv, 0, sizeof(tmv));
    tmv.tm_year = y - 1900;
    tmv.tm_mon = mo - 1;
    tmv.tm_mday = d;
    tmv.tm_hour = h;
    tmv.tm_min = mi;
    tmv.tm_sec = s;
    tmv.tm_isdst = -1;

    time_t target = mktime(&tmv);
    if (target != (time_t)-1) {
        struct tm *utc = gmtime(&target);
        if (utc != NULL) {
            int32_t uy = utc->tm_year + 1900, um = utc->tm_mon + 1, ud = utc->tm_mday;
            int32_t uh = utc->tm_hour, umin = utc->tm_min, usec = utc->tm_sec;
            set_sys_time(uy, um, ud, uh, umin, usec);
            return;
        }
    }

    int32_t uy = 0, um = 0, ud = 0, uh = 0, umin = 0, usec = 0;
    local_time_to_utc(y, mo, d, h, mi, s, tz_fallback, &uy, &um, &ud, &uh, &umin, &usec);
    set_sys_time(uy, um, ud, uh, umin, usec);
}

static void settings_edit_save(Global_State *gs) {
    if (s_edit_type == UI_SETTINGS_EDIT_DATE) {
        // 只改日期：时分秒沿用当前时刻，避免编辑期间把时钟倒退
        settings_edit_clamp_day();
        settings_commit_local_time(e_year, e_month, e_day,
                                   gs->hour, gs->minute, gs->second, gs->timezone);
        // set_sys_time 改变了「时间戳 → 本地时间」的映射；本帧的 global_state->timestamp
        // 仍是输入事件的宿主时刻，若不在此时同步，下一帧 main_event_handler 会先用旧
        // 时间覆盖 gs 的年月日，导致菜单刚绘制出来仍是旧日期（要等下一次重绘才更新）。
        gs->timestamp = get_timestamp_in_ms();
        gs->year = e_year; gs->month = e_month; gs->day = e_day;
    }
    else if (s_edit_type == UI_SETTINGS_EDIT_TIME) {
        float tz = (float)e_tzmin / 60.0f;
        settings_commit_local_time(gs->year, gs->month, gs->day,
                                   e_hour, e_minute, 0, tz);
        gs->timestamp = get_timestamp_in_ms();
        // 墙钟时间保持编辑器中的值；timezone 单独保存，供天文计算使用。
        gs->hour = e_hour; gs->minute = e_minute; gs->second = 0;
        gs->timezone = tz;
    }
    else {
        float v = (float)e_arcsec / 3600.0f;
        if (e_negative) v = -v;
        if (s_edit_type == UI_SETTINGS_EDIT_LONGITUDE) gs->longitude = v;
        else gs->latitude = v;
    }
    gs->STATE = STATE_SETTING_MENU;
}

// 编辑器版面（全部为屏幕像素）。设计基准（320x240、12/16px）：
//   预览卡 y=36 h=40；三列边距 12 / 间隔 7；
//   标签 y=78、上箭头 y=94、值框 y=124（h=38）、下箭头 y=166（h=24）；
//   快捷行 y=H-44（h=24）、底部提示 y=H-18。
// 纵向的「标签→下箭头」四段在预览下沿与快捷行上沿之间按设计比例插值：4:3 屏上与原
// 版面逐像素一致，更高的屏（480x480）把多出来的高度均摊给各间隙。
typedef struct {
    SettingsMetrics m;
    int32_t col_x[3], col_w[3];
    int32_t preview_y, preview_h, preview_r;
    int32_t label_y, label_lh;
    int32_t up_y, up_h, up_r;
    int32_t val_y, val_h, val_r;
    int32_t down_y;
    int32_t quick_y, quick_h;
    int32_t hint_y, hint_lh;
    // 文字字号：按各自可用高度现算（正常版面下恰好是大/中号，与改造前一致）
    uint32_t preview_font, val_font, label_font, quick_font, hint_font;
} SettingsEditorLayout;

static void settings_editor_layout(Global_State *gs, SettingsEditorLayout *E) {
    memset(E, 0, sizeof(*E));
    SettingsMetrics m;
    settings_metrics(gs, &m);

    // 编辑器需要「设计 240」的整高才放得下。字号被用户调得过大（或屏幕特别矮）时，
    // 只收缩几何基准 a（a ≤ H/20），文字大小不变——与全局确认框 ui_confirm_fit_unit
    // 同一取舍：控件变拘束，但不会叠版/越界。默认字体下五档分辨率 a 不受影响。
    int32_t max_a = (m.h * ST_BASE_PX) / 240;
    if (max_a < ST_BASE_PX) max_a = ST_BASE_PX;
    if (m.a > max_a) m.a = max_a;
    E->m = m;

    int32_t W = m.w, H = m.h;
    int32_t margin = st_px(&m, 12);
    int32_t gap = st_px(&m, 7);
    int32_t cw = (W - margin * 2 - gap * 2) / 3;
    if (cw < 1) cw = 1;
    for (int32_t i = 0; i < 3; i++) {
        E->col_x[i] = margin + i * (cw + gap);
        E->col_w[i] = cw;
    }

    E->preview_y = st_px(&m, 36);
    E->preview_h = st_px(&m, 40);
    E->preview_r = st_px(&m, 12);
    E->quick_y = H - st_px(&m, 44);
    E->quick_h = st_px(&m, 24);
    E->hint_y = H - st_px(&m, 18);
    E->up_h = st_px(&m, 24);
    E->up_r = st_px(&m, 8);
    E->val_h = st_px(&m, 38);
    E->val_r = st_px(&m, 10);

    int32_t down_y = E->quick_y - st_px(&m, 30);
    int32_t top_anchor = E->preview_y + E->preview_h + st_px(&m, 2);
    int32_t bottom_anchor = down_y + E->up_h;               // 设计 190
    int32_t design_top = st_px(&m, 78);                     // 设计 label 顶
    int32_t design_span = st_px(&m, 190) - design_top;       // 设计 112
    if (design_span < 1) design_span = 1;
    int32_t span = bottom_anchor - top_anchor;
    if (span < design_span) span = design_span;              // 已按 max_a 收缩，正常不触发

#define ST_ED_Y(design) (top_anchor + ((st_px(&m, (design)) - design_top) * span) / design_span)
    E->label_y = ST_ED_Y(78);
    E->up_y    = ST_ED_Y(94);
    E->val_y   = ST_ED_Y(124);
    E->down_y  = ST_ED_Y(166);
#undef ST_ED_Y

    // 文字字号：在「设计上该用的大/中号」与「框高放得下」之间取小。
    // 默认字体下三个 fit 都返回原语义字号 → 版面与改造前逐像素一致；
    // 用户把字号调大、几何又被 max_a 收缩时，文字自动降一级而不是溢出框外。
    E->preview_font = settings_fit_font(E->preview_h, st_px(&m, 3), m.px_title, NULL);
    E->val_font     = settings_fit_font(E->val_h, st_px(&m, 3), m.px_title, NULL);
    E->quick_font   = settings_fit_font(E->quick_h, st_px(&m, 2), m.px_body, NULL);
    E->label_font   = settings_fit_font(E->up_y - E->label_y, st_px(&m, 1),
                                        m.px_body, &E->label_lh);
    E->hint_font    = settings_fit_font(H - E->hint_y, 0, m.px_body, &E->hint_lh);
}

static void settings_edit_preview_text(Global_State *gs, wchar_t *out, size_t n) {
    (void)gs;
    if (s_edit_type == UI_SETTINGS_EDIT_DATE) {
        swprintf(out, n, L"%04d-%02d-%02d", e_year, e_month, e_day);
    }
    else if (s_edit_type == UI_SETTINGS_EDIT_TIME) {
        wchar_t tz[16];
        settings_format_tz(e_tzmin, tz, sizeof(tz) / sizeof(tz[0]));
        swprintf(out, n, L"%02d:%02d   UTC%ls", e_hour, e_minute, tz);
    }
    else {
        int32_t deg = e_arcsec / 3600;
        int32_t rem = e_arcsec % 3600;
        const wchar_t *hemi;
        if (s_edit_type == UI_SETTINGS_EDIT_LONGITUDE) hemi = e_negative ? L"W" : L"E";
        else hemi = e_negative ? L"S" : L"N";
        if (s_edit_type == UI_SETTINGS_EDIT_LONGITUDE) {
            swprintf(out, n, L"%ls %03d\u00B0%02d\u2032%02d\u2033", hemi, deg, rem / 60, rem % 60);
        }
        else {
            swprintf(out, n, L"%ls %02d\u00B0%02d\u2032%02d\u2033", hemi, deg, rem / 60, rem % 60);
        }
    }
}

static void settings_edit_col_text(int32_t col, wchar_t *out, size_t n) {
    if (s_edit_type == UI_SETTINGS_EDIT_DATE) {
        if (col == 0) swprintf(out, n, L"%04d", e_year);
        else if (col == 1) swprintf(out, n, L"%02d", e_month);
        else swprintf(out, n, L"%02d", e_day);
    }
    else if (s_edit_type == UI_SETTINGS_EDIT_TIME) {
        if (col == 0) swprintf(out, n, L"%02d", e_hour);
        else if (col == 1) swprintf(out, n, L"%02d", e_minute);
        else settings_format_tz(e_tzmin, out, n);
    }
    else {
        int32_t deg = e_arcsec / 3600;
        int32_t rem = e_arcsec % 3600;
        if (col == 0) {
            swprintf(out, n, (s_edit_type == UI_SETTINGS_EDIT_LONGITUDE) ? L"%03d" : L"%02d", deg);
        }
        else if (col == 1) swprintf(out, n, L"%02d", rem / 60);
        else swprintf(out, n, L"%02d", rem % 60);
    }
}

static void settings_edit_col_label(int32_t col, const wchar_t **out) {
    if (s_edit_type == UI_SETTINGS_EDIT_DATE) {
        *out = (col == 0) ? L"年" : ((col == 1) ? L"月" : L"日");
    }
    else if (s_edit_type == UI_SETTINGS_EDIT_TIME) {
        *out = (col == 0) ? L"时" : ((col == 1) ? L"分" : L"时区");
    }
    else {
        *out = (col == 0) ? L"度" : ((col == 1) ? L"分" : L"秒");
    }
}

static void settings_edit_quick_text(int32_t idx, const wchar_t **out, int32_t *selected) {
    *selected = 0;
    if (s_edit_type == UI_SETTINGS_EDIT_DATE || s_edit_type == UI_SETTINGS_EDIT_TIME) {
        *out = (idx == 0) ? L"此刻" : L"撤销";
    }
    else {
        if (idx == 0) {
            *out = (s_edit_type == UI_SETTINGS_EDIT_LONGITUDE) ? L"东经" : L"北纬";
            *selected = (e_negative == 0);
        }
        else if (idx == 1) {
            *out = (s_edit_type == UI_SETTINGS_EDIT_LONGITUDE) ? L"西经" : L"南纬";
            *selected = (e_negative != 0);
        }
        else {
            *out = L"撤销";
        }
    }
}

static int32_t settings_edit_quick_count(void) {
    return (s_edit_type == UI_SETTINGS_EDIT_DATE || s_edit_type == UI_SETTINGS_EDIT_TIME) ? 2 : 3;
}

static void settings_edit_quick_geom(const SettingsEditorLayout *E, int32_t idx,
                                     int32_t *x, int32_t *w) {
    const SettingsMetrics *m = &E->m;
    int32_t margin = st_px(m, 12);
    int32_t n = settings_edit_quick_count();
    int32_t gap = st_px(m, (n == 2) ? 12 : 10);
    int32_t cw = (m->w - margin * 2 - gap * (n - 1)) / n;
    if (cw < 1) cw = 1;
    *x = margin + idx * (cw + gap);
    *w = cw;
}

void ui_settings_editor_enter(Global_State *gs, int32_t edit_type) {
    s_edit_type = edit_type;
    s_edit_focus = 0;
    settings_edit_capture(gs, edit_type);
    memset(&s_edit_press, 0, sizeof(s_edit_press));
    s_edit_press.kind = ED_HIT_NONE;
    s_edit_press.col = -1;
    s_edit_press.idx = -1;
    s_edit_touch_active = 0;
    s_edit_moved = 0;
    s_edit_repeat_started = 0;
    gs->STATE = STATE_SETTING_INPUT;
}

void ui_settings_editor_draw(Global_State *gs) {
    Nano_GFX *gfx = gs->gfx;
    UiSettingsPalette p;
    settings_palette(gs, &p);

    SettingsEditorLayout E;
    settings_editor_layout(gs, &E);
    const SettingsMetrics *m = &E.m;
    int32_t W = m->w;

    settings_bg(gfx, &p);

    // 页眉：取消 / 标题 / 保存
    settings_draw_header(gs, m, &p, settings_edit_title(s_edit_type), L"保存", 1, 1);
    // 左侧“取消”胶囊（覆盖在页眉左侧）
    {
        Ui_Button b;
        Ui_Button_Theme t;
        int32_t bw, bh, bx, by;
        settings_header_cancel_rect(m, &bx, &by, &bw, &bh);
        ui_button_init(&b, 0, bx, by, bw, bh);
        b.style = UI_BTN_STYLE_PILL;
        b.radius = (int16_t)(bh / 2);
        b.flags = UI_BTN_FLAG_DRAW_BG;
        b.font_id = settings_fit_font(bh, st_px(m, 2), m->px_body, NULL);
        ui_button_set_text(&b, L"取消", NULL);
        settings_button_theme(&t, p.off_soft, p.off_soft, p.off, p.off, NULL, NULL, NULL, NULL);
        ui_button_draw(gfx, &b, &t, UI_BTN_VIS_NORMAL);
    }

    // 预览卡片
    int32_t card_x = st_px(m, 12), card_w = W - st_px(m, 24);
    settings_round_rect(gfx, card_x, E.preview_y, card_w, E.preview_h, E.preview_r,
                        p.card_edge, 1);
    settings_round_rect(gfx, card_x + 1, E.preview_y + 1, card_w - 2, E.preview_h - 2,
                        E.preview_r - 1, p.card, 1);
    settings_round_rect(gfx, card_x + st_px(m, 12), E.preview_y + st_px(m, 11),
                        st_px(m, 3), st_px(m, 18), st_min1(m, 1), p.accent, 1);
    wchar_t preview[64];
    settings_edit_preview_text(gs, preview, sizeof(preview) / sizeof(preview[0]));
    settings_text_centered(gfx, E.preview_font, preview, W / 2,
                           E.preview_y + E.preview_h / 2, p.text, 1);

    SettingsIconCtx icon = { &p, m->a };

    // 三列步进器
    for (int32_t c = 0; c < 3; c++) {
        int32_t x = E.col_x[c];
        int32_t w = E.col_w[c];

        const wchar_t *lab;
        settings_edit_col_label(c, &lab);
        settings_text_centered(gfx, E.label_font, lab, x + w / 2,
                               E.label_y + E.label_lh / 2, p.dim, 1);

        int32_t pressed_up = (s_edit_press.kind == ED_HIT_UP && s_edit_press.col == c);
        int32_t pressed_down = (s_edit_press.kind == ED_HIT_DOWN && s_edit_press.col == c);

        Ui_Button_Theme arrow_theme;
        settings_button_theme(&arrow_theme,
            p.surface, p.accent, p.accent_ink, p.on_accent,
            NULL, NULL, NULL, NULL);

        Ui_Button b;
        ui_button_init(&b, 0, x, E.up_y, w, E.up_h);
        b.style = UI_BTN_STYLE_ROUNDED;
        b.radius = (int16_t)E.up_r;
        b.flags = UI_BTN_FLAG_DRAW_BG;
        b.content_draw = settings_up_content;
        b.content_user = (void *)&icon;
        b.press_icon_dy = (int8_t)st_min1(m, 1);
        ui_button_draw(gfx, &b, &arrow_theme, pressed_up ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL);

        ui_button_init(&b, 1, x, E.down_y, w, E.up_h);
        b.style = UI_BTN_STYLE_ROUNDED;
        b.radius = (int16_t)E.up_r;
        b.flags = UI_BTN_FLAG_DRAW_BG;
        b.content_draw = settings_down_content;
        b.content_user = (void *)&icon;
        b.press_icon_dy = (int8_t)st_min1(m, 1);
        ui_button_draw(gfx, &b, &arrow_theme, pressed_down ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL);

        // 值框：聚焦列用强调色描边
        int32_t focused = (s_edit_focus == c);
        const uint8_t *edge = focused ? p.accent : p.card_edge;
        settings_round_rect(gfx, x, E.val_y, w, E.val_h, E.val_r, edge, 1);
        settings_round_rect(gfx, x + 1, E.val_y + 1, w - 2, E.val_h - 2, E.val_r - 1,
                            (s_edit_press.kind == ED_HIT_VALUE && s_edit_press.col == c)
                                ? p.surface_press : p.card, 1);
        wchar_t val[32];
        settings_edit_col_text(c, val, sizeof(val) / sizeof(val[0]));
        settings_text_centered(gfx, E.val_font, val, x + w / 2,
                               E.val_y + E.val_h / 2, p.text, 1);
    }

    // 快捷操作行
    int32_t qn = settings_edit_quick_count();
    for (int32_t i = 0; i < qn; i++) {
        int32_t qx, qw;
        settings_edit_quick_geom(&E, i, &qx, &qw);
        const wchar_t *t = NULL;
        int32_t selected = 0;
        settings_edit_quick_text(i, &t, &selected);
        int32_t pressed = (s_edit_press.kind == (ED_HIT_QUICK0 + i));

        const uint8_t *bg = p.surface;
        const uint8_t *bg_press = p.surface_press;
        const uint8_t *fg = p.text;
        const uint8_t *fg_press = p.text;
        if (s_edit_type == UI_SETTINGS_EDIT_DATE || s_edit_type == UI_SETTINGS_EDIT_TIME) {
            // 「此刻」=主操作（强调浅底），「撤销」=中性
            if (i == 0) {
                bg = p.accent_soft; bg_press = p.accent;
                fg = p.accent_ink; fg_press = p.on_accent;
            }
            else {
                fg = p.dim; fg_press = p.dim;
            }
        }
        else {
            if (selected) {
                bg = p.accent; bg_press = p.accent_ink;
                fg = p.on_accent; fg_press = p.on_accent;
            }
            else if (i == 2) {
                fg = p.dim; fg_press = p.dim;
            }
        }

        Ui_Button b;
        ui_button_init(&b, 0, qx, E.quick_y, qw, E.quick_h);
        b.style = UI_BTN_STYLE_PILL;
        b.radius = (int16_t)(E.quick_h / 2);
        b.flags = UI_BTN_FLAG_DRAW_BG;
        b.font_id = E.quick_font;
        b.selected = selected ? 1 : 0;
        ui_button_set_text(&b, t, NULL);

        Ui_Button_Theme th;
        settings_button_theme(&th, bg, bg_press, fg, fg_press, NULL, NULL, NULL, NULL);
        ui_button_draw(gfx, &b, &th, pressed ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL);
    }

    // 底部提示
    const wchar_t *hint = L"长按箭头可连续调整";
    if (s_edit_type == UI_SETTINGS_EDIT_TIME) hint = L"时区每次调整 15 分钟";
    settings_text_centered(gfx, E.hint_font, hint, W / 2,
                           E.hint_y + E.hint_lh / 2, p.dim, 1);

    gfx_refresh(gfx);
}

static void settings_edit_hit_test(Global_State *gs, int32_t x, int32_t y, EditorHit *out) {
    memset(out, 0, sizeof(*out));
    out->kind = ED_HIT_NONE;
    out->col = -1;
    out->idx = -1;

    SettingsEditorLayout E;
    settings_editor_layout(gs, &E);
    const SettingsMetrics *m = &E.m;

    int32_t bx, by, bw, bh, hbw, hbh;
    settings_header_cancel_rect(m, &bx, &by, &bw, &bh);
    if (settings_button_hit(bx, by, bw, bh, bh / 2, x, y)) {
        out->kind = ED_HIT_CANCEL;
        return;
    }
    settings_header_action_rect(m, &bx, &by, &hbw, &hbh);
    if (settings_button_hit(bx, by, hbw, hbh, hbh / 2, x, y)) {
        out->kind = ED_HIT_SAVE;
        return;
    }
    for (int32_t c = 0; c < 3; c++) {
        if (settings_button_hit(E.col_x[c], E.up_y, E.col_w[c], E.up_h, E.up_r, x, y)) {
            out->kind = ED_HIT_UP;
            out->col = c;
            return;
        }
        if (settings_button_hit(E.col_x[c], E.down_y, E.col_w[c], E.up_h, E.up_r, x, y)) {
            out->kind = ED_HIT_DOWN;
            out->col = c;
            return;
        }
        if (settings_button_hit(E.col_x[c], E.val_y, E.col_w[c], E.val_h, E.val_r, x, y)) {
            out->kind = ED_HIT_VALUE;
            out->col = c;
            return;
        }
    }
    int32_t qn = settings_edit_quick_count();
    for (int32_t i = 0; i < qn; i++) {
        int32_t qx, qw;
        settings_edit_quick_geom(&E, i, &qx, &qw);
        if (settings_button_hit(qx, E.quick_y, qw, E.quick_h, E.quick_h / 2, x, y)) {
            out->kind = ED_HIT_QUICK0 + i;
            out->idx = i;
            return;
        }
    }
}

void ui_settings_editor_event(Key_Event *ke, Global_State *gs) {
    SettingsEditorLayout el;
    settings_editor_layout(gs, &el);
    int32_t drag_dx = st_px(&el.m, 8);
    int32_t drag_dy = st_px(&el.m, 6);

    // 实体键盘
    if (ke->key_code != NANO_KEY_IDLE && (ke->key_edge == -1 || ke->key_edge == -2)) {
        int32_t key = ke->key_code;
        if (key == NANO_KEY_esc) {
            gs->STATE = STATE_SETTING_MENU;
            return;
        }
        if (key == NANO_KEY_enter) {
            settings_edit_save(gs);
            return;
        }
        if (key == NANO_KEY_left) {
            s_edit_focus = (s_edit_focus + 2) % 3;
            ui_settings_editor_draw(gs);
            return;
        }
        if (key == NANO_KEY_right) {
            s_edit_focus = (s_edit_focus + 1) % 3;
            ui_settings_editor_draw(gs);
            return;
        }
        if (key == NANO_KEY_up) {
            settings_edit_adjust(gs, s_edit_focus, +1);
            ui_settings_editor_draw(gs);
            return;
        }
        if (key == NANO_KEY_down) {
            settings_edit_adjust(gs, s_edit_focus, -1);
            ui_settings_editor_draw(gs);
            return;
        }
        if (key == NANO_KEY_ctrl && (s_edit_type == UI_SETTINGS_EDIT_LONGITUDE ||
                                     s_edit_type == UI_SETTINGS_EDIT_LATITUDE)) {
            e_negative = e_negative ? 0 : 1;
            ui_settings_editor_draw(gs);
            return;
        }
        return;
    }

    // 触屏按下
    if (ke->touch_edge & TOUCH_EDGE_DOWN) {
        s_edit_touch_active = 1;
        s_edit_down_x = ke->touch_down_x;
        s_edit_down_y = ke->touch_down_y;
        s_edit_moved = 0;
        s_edit_repeat_started = 0;
        settings_edit_hit_test(gs, ke->touch_down_x, ke->touch_down_y, &s_edit_press);
        if (s_edit_press.kind == ED_HIT_UP || s_edit_press.kind == ED_HIT_DOWN) {
            s_edit_focus = s_edit_press.col;
            s_edit_repeat_next_ms = gs->timestamp + 420;
        }
        else {
            s_edit_repeat_next_ms = 0;
        }
        ui_settings_editor_draw(gs);
    }

    // 按住：连续调整
    if (ke->is_touching && s_edit_touch_active) {
        if (!s_edit_moved &&
            (settings_abs(ke->touch_x - s_edit_down_x) > drag_dx ||
             settings_abs(ke->touch_y - s_edit_down_y) > drag_dy)) {
            s_edit_moved = 1;
            memset(&s_edit_press, 0, sizeof(s_edit_press));
            s_edit_press.kind = ED_HIT_NONE;
            s_edit_press.col = -1;
            s_edit_press.idx = -1;
        }
        if (!s_edit_moved &&
            (s_edit_press.kind == ED_HIT_UP || s_edit_press.kind == ED_HIT_DOWN) &&
            s_edit_repeat_next_ms != 0 && gs->timestamp >= s_edit_repeat_next_ms) {
            settings_edit_adjust(gs, s_edit_press.col,
                                 (s_edit_press.kind == ED_HIT_UP) ? +1 : -1);
            s_edit_repeat_started = 1;
            s_edit_repeat_next_ms = gs->timestamp + 90;
            ui_settings_editor_draw(gs);
        }
        return;
    }

    // 松开
    if (ke->touch_edge & TOUCH_EDGE_UP) {
        int32_t changed_state = 0;
        // 同一帧 DOWN+UP 的补判（见设置菜单同名注释）：位移超过阈值即视为拖动，
        // 编辑器不滚动，只需取消本次点按。
        if (s_edit_touch_active && !s_edit_moved) {
            if (settings_abs(ke->touch_x - s_edit_down_x) > drag_dx ||
                settings_abs(ke->touch_y - s_edit_down_y) > drag_dy) {
                s_edit_moved = 1;
            }
        }
        if (s_edit_touch_active && !s_edit_moved) {
            EditorHit up_hit;
            settings_edit_hit_test(gs, ke->touch_x, ke->touch_y, &up_hit);
            int32_t same = (up_hit.kind == s_edit_press.kind && up_hit.col == s_edit_press.col);
            if (same && s_edit_press.kind != ED_HIT_NONE) {
                switch (s_edit_press.kind) {
                    case ED_HIT_CANCEL:
                        gs->STATE = STATE_SETTING_MENU;
                        changed_state = 1;
                        break;
                    case ED_HIT_SAVE:
                        settings_edit_save(gs);
                        changed_state = 1;
                        break;
                    case ED_HIT_UP:
                    case ED_HIT_DOWN:
                        if (!s_edit_repeat_started) {
                            settings_edit_adjust(gs, s_edit_press.col,
                                                 (s_edit_press.kind == ED_HIT_UP) ? +1 : -1);
                        }
                        break;
                    case ED_HIT_VALUE:
                        s_edit_focus = s_edit_press.col;
                        break;
                    case ED_HIT_QUICK0:
                    case ED_HIT_QUICK1:
                    case ED_HIT_QUICK2: {
                        int32_t idx = s_edit_press.kind - ED_HIT_QUICK0;
                        if (s_edit_type == UI_SETTINGS_EDIT_DATE || s_edit_type == UI_SETTINGS_EDIT_TIME) {
                            if (idx == 0) settings_edit_quick_now(gs);
                            else settings_edit_quick_reset();
                        }
                        else {
                            if (idx == 0) e_negative = 0;
                            else if (idx == 1) e_negative = 1;
                            else settings_edit_quick_reset();
                        }
                        break;
                    }
                    default:
                        break;
                }
            }
        }

        memset(&s_edit_press, 0, sizeof(s_edit_press));
        s_edit_press.kind = ED_HIT_NONE;
        s_edit_press.col = -1;
        s_edit_press.idx = -1;
        s_edit_touch_active = 0;
        s_edit_moved = 0;
        s_edit_repeat_started = 0;

        if (!changed_state) ui_settings_editor_draw(gs);
        return;
    }

    if (!ke->is_touching && s_edit_touch_active && !(ke->touch_edge & TOUCH_EDGE_UP)) {
        s_edit_touch_active = 0;
        s_edit_moved = 0;
        s_edit_repeat_started = 0;
        memset(&s_edit_press, 0, sizeof(s_edit_press));
        s_edit_press.kind = ED_HIT_NONE;
        s_edit_press.col = -1;
        s_edit_press.idx = -1;
    }
}
