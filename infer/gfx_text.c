// gfx_text.c - 文本绘制、字形缓存与字体回退的绘制消费层
//
// 字体来源解析由 font_manager.c 完成（TTF 优先、内嵌字模兜底）。本文件只消费
// font_style_t：按其中的实际来源/像素字号/字重取字形，用其中的行高与基线排版。
// 字形缓存以（来源，实际 px，实际字重，TTF 代际，码点）为键，所以切换字体或
// 字号不需要依赖调用方记得刷新缓存。
#include "graphics.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <wchar.h>

#include "font.h"
#include "font_baked.h"
#include "hal_os.h"
#include "platform.h"

// 与 graphics.c 相同的 RGB565 转换（独立静态函数，避免把图形内部符号导出）。
static inline uint16_t gfx_text_rgb565(uint8_t r, uint8_t g, uint8_t b) {
    return (uint16_t)(((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3));
}
static inline uint8_t gfx_text_rgb565_r(uint16_t c) {
    uint8_t r = (uint8_t)((c >> 11) & 0x1F);
    return (uint8_t)((r << 3) | (r >> 2));
}
static inline uint8_t gfx_text_rgb565_g(uint16_t c) {
    uint8_t g = (uint8_t)((c >> 5) & 0x3F);
    return (uint8_t)((g << 2) | (g >> 4));
}
static inline uint8_t gfx_text_rgb565_b(uint16_t c) {
    uint8_t b = (uint8_t)(c & 0x1F);
    return (uint8_t)((b << 3) | (b >> 2));
}

// 缓存槽位能容纳的最大字形（对应 font_scale 上限 48px）。
#define GFX_ALPHA_GLYPH_MAX_W (48)
#define GFX_ALPHA_GLYPH_MAX_H (48)

// 回退解码缓冲：覆盖 TTF provider 的最大 64×64 字形。
#define GFX_ALPHA_FALLBACK_MAX_W (64)
#define GFX_ALPHA_FALLBACK_MAX_H (64)
static uint8_t s_alpha_fallback[GFX_ALPHA_FALLBACK_MAX_W * GFX_ALPHA_FALLBACK_MAX_H];

// ===================== Alpha 字形缓存 =====================
#ifndef GFX_GLYPH_CACHE_SIZE
#define GFX_GLYPH_CACHE_SIZE (192)   // 192 槽 × 约 2.4KB ≈ 460KB PSRAM
#endif

typedef struct {
    font_source_t source;        // 字体身份：来源 + 实际 px + 实际字重 + TTF 代际
    int32_t  px;
    int32_t  weight;
    uint32_t generation;
    uint32_t codepoint;
    uint32_t tick;
    uint8_t  valid;
    uint8_t  found;
    uint8_t  w, h;
    int8_t   x_offset, y_offset;
    uint8_t  x_advance;
    uint8_t  alpha[GFX_ALPHA_GLYPH_MAX_W * GFX_ALPHA_GLYPH_MAX_H];
} Gfx_Glyph_Cache_Entry;

static Gfx_Glyph_Cache_Entry *s_glyph_cache = NULL;
static uint32_t s_glyph_cache_tick = 0;
static uint8_t  s_glyph_cache_alloc_failed = 0;

static int glyph_style_eq(const Gfx_Glyph_Cache_Entry *e, const font_style_t *style, uint32_t codepoint) {
    return e->valid &&
           e->source == style->source &&
           e->px == style->px &&
           e->weight == style->weight &&
           e->generation == style->generation &&
           e->codepoint == codepoint;
}

static const Gfx_Glyph_Cache_Entry *gfx_glyph_cache_get(const font_style_t *style, uint32_t codepoint) {
    if (s_glyph_cache == NULL) {
        if (s_glyph_cache_alloc_failed) return NULL;
        s_glyph_cache = (Gfx_Glyph_Cache_Entry *)platform_calloc(GFX_GLYPH_CACHE_SIZE,
                                                                 sizeof(Gfx_Glyph_Cache_Entry));
        if (s_glyph_cache == NULL) {
            s_glyph_cache_alloc_failed = 1;
            return NULL;
        }
    }

    Gfx_Glyph_Cache_Entry *victim = &s_glyph_cache[0];
    for (int32_t i = 0; i < GFX_GLYPH_CACHE_SIZE; i++) {
        Gfx_Glyph_Cache_Entry *e = &s_glyph_cache[i];
        if (glyph_style_eq(e, style, codepoint)) {
            e->tick = ++s_glyph_cache_tick;
            return e;
        }
        if (!e->valid) {
            victim = e;
        }
        else if (victim->valid && e->tick < victim->tick) {
            victim = e;
        }
    }

    uint8_t w = 0, h = 0, x_advance = 0;
    int8_t x_offset = 0, y_offset = 0;
    uint8_t found = font_style_get_glyph(style, codepoint, NULL, &w, &h,
                                         &x_offset, &y_offset, &x_advance);
    if (found && (w > GFX_ALPHA_GLYPH_MAX_W || h > GFX_ALPHA_GLYPH_MAX_H)) {
        return NULL;
    }
    if (found && w > 0 && h > 0) {
        (void)font_style_get_glyph(style, codepoint, victim->alpha, &w, &h,
                                   &x_offset, &y_offset, &x_advance);
    }
    victim->source = style->source;
    victim->px = style->px;
    victim->weight = style->weight;
    victim->generation = style->generation;
    victim->codepoint = codepoint;
    victim->found = found;
    victim->w = w;
    victim->h = h;
    victim->x_offset = x_offset;
    victim->y_offset = y_offset;
    victim->x_advance = x_advance;
    victim->tick = ++s_glyph_cache_tick;
    victim->valid = 1;
    return victim;
}

void gfx_glyph_cache_flush(void) {
    int32_t i;
    if (s_glyph_cache == NULL) return;
    for (i = 0; i < GFX_GLYPH_CACHE_SIZE; i++) {
        s_glyph_cache[i].valid = 0;
        s_glyph_cache[i].found = 0;
        s_glyph_cache[i].tick = 0;
    }
    s_glyph_cache_tick = 0;
}

// 字体行高/基线：全部来自最终解析出的来源。
int32_t gfx_font_line_height(uint32_t font_id) {
    font_style_t style;
    if (!font_resolve_id(font_id, &style)) return 0;
    return style.line_height;
}

int32_t gfx_font_baseline(uint32_t font_id) {
    font_style_t style;
    if (!font_resolve_id(font_id, &style)) return 0;
    return style.baseline;
}

// 逐字符笔位步进宽度（'\n' 为 0；缺字时返回回退字符的宽度）
int32_t gfx_font_char_advance(uint32_t font_id, uint32_t codepoint) {
    font_style_t style;
    const Gfx_Glyph_Cache_Entry *ce;
    uint8_t x_advance = 0;

    if (codepoint == (uint32_t)'\n') return 0;
    if (!font_resolve_id(font_id, &style)) return 0;

    if (font_style_is_bitmap(&style)) {
        return (codepoint < 127u) ? FONT_WIDTH_HALF : FONT_WIDTH_FULL;
    }

    ce = gfx_glyph_cache_get(&style, codepoint);
    if (ce == NULL) {
        if (!font_style_get_glyph(&style, codepoint, NULL, NULL, NULL, NULL, NULL, &x_advance)) {
            if (!font_style_get_glyph(&style, (uint32_t)'?', NULL, NULL, NULL, NULL, NULL, &x_advance)) {
                x_advance = 0;
            }
        }
        return (int32_t)x_advance;
    }
    if (ce->found) return (int32_t)ce->x_advance;
    ce = gfx_glyph_cache_get(&style, (uint32_t)'?');
    return (ce != NULL && ce->found) ? (int32_t)ce->x_advance : 0;
}

// 显示汉字
// x,y:起点坐标
// mode:0,反色显示;1,正常显示
void gfx_draw_char(
    Nano_GFX *gfx, uint32_t x, uint32_t y, const uint8_t *glyph,
    uint8_t font_width, uint8_t font_height,
    uint8_t red, uint8_t green, uint8_t blue, uint8_t mode
) {
    int32_t row_bytes = (font_height + 8 - 1) / 8;
    int32_t col_bytes = font_width;
    for (int32_t j = 0; j < row_bytes; j++) {
        int32_t bits = (j == (row_bytes-1)) ? (8 - ((8 * row_bytes) % font_height)) : 8;
        for (int32_t i = 0; i < col_bytes; i++) {
            uint8_t g = glyph[j * col_bytes + i];
            for (int32_t b = 0; b < bits; b++) {
                uint32_t px = x + i;
                uint32_t py = y + j*8 + b;
                if (px < 0 || px >= gfx->width || py < 0 || py >= gfx->height) continue;
                // if ((g >> b) & 0x1) {
                //     gfx_set_pixel(gfx, px, py, red, green, blue);
                // }
                // else if (mode == 0) {
                //     gfx_add_pixel(gfx, px, py, red, green, blue);
                // }
                if ((g >> b) & 0x1) {
                    gfx_draw_point(gfx, (x+i), (y+j*8+b), red, green, blue, mode);
                }
                else if (mode == 0) {
                    gfx_draw_point(gfx, (x+i), (y+j*8+b), red, green, blue, !mode);
                }
            }
        }
    }
}


// 绘制一行文本
// mode: 1 - 正显，不修改底色
void gfx_draw_textline(Nano_GFX *gfx, wchar_t *line, uint32_t x, uint32_t y, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    uint32_t x_pos = x;
    uint32_t y_pos = y;
    uint32_t len = wcslen(line); // 循环条件内 wcslen 是 O(n^2)，提出
    for (uint32_t i = 0; i < len; i++) {
        uint32_t current_char = line[i];
        uint8_t font_width = 12;
        uint8_t font_height = 12;
        const uint8_t *glyph = gfx_get_glyph(gfx, current_char, &font_width, &font_height);
        if (!glyph) {
            // printf("出现了字库之外的字符！\n");
            glyph = gfx_get_glyph(gfx, 12307, &font_width, &font_height); // 用字脚符号“〓”代替，参考https://ja.wikipedia.org/wiki/下駄記号
        }
        if (x_pos + font_width >= gfx->width) {
            break;
        }
        gfx_draw_char(gfx, x_pos, y_pos, glyph, font_width, font_height, red, green, blue, mode);
        x_pos += font_width;
    }
}




static PLATFORM_IRAM int32_t gfx_draw_glyph_alpha_impl(Nano_GFX *gfx, const font_style_t *style,
                                         uint32_t codepoint, int32_t pen_x, int32_t baseline_y,
                                         uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    uint8_t w = 0, h = 0, x_advance = 0;
    int8_t x_offset = 0, y_offset = 0;
    const uint8_t *alpha = NULL;
    // 缓存不可用时的回退解码缓冲（超大字形 / 缓存分配失败）
    uint8_t *alpha_stack = s_alpha_fallback;

    const Gfx_Glyph_Cache_Entry *ce = gfx_glyph_cache_get(style, codepoint);
    if (ce != NULL) {
        if (!ce->found) return 0; // 缺字缓存
        w = ce->w; h = ce->h;
        x_offset = ce->x_offset; y_offset = ce->y_offset;
        x_advance = ce->x_advance;
        alpha = ce->alpha;
    } else {
        // 回退：原两次调用 + 栈上解码
        if (!font_style_get_glyph(style, codepoint, NULL, &w, &h, &x_offset, &y_offset, &x_advance)) {
            return 0;
        }
        if (w > GFX_ALPHA_FALLBACK_MAX_W || h > GFX_ALPHA_FALLBACK_MAX_H) {
            return 0; // 超出解码缓冲容量，安全起见跳过
        }
        if (w > 0 && h > 0) {
            font_style_get_glyph(style, codepoint, alpha_stack, &w, &h, &x_offset, &y_offset, &x_advance);
        }
        alpha = alpha_stack;
    }
    if (w == 0 || h == 0) {
        return x_advance; // 空白字形（如空格），只推进笔位
    }

    int32_t draw_x = pen_x + x_offset;
    int32_t draw_y = baseline_y - y_offset;

    // 行/列范围按屏幕与裁剪矩形预夹（消除逐像素边界与裁剪检查）
    int32_t i0 = 0;
    if (draw_x + i0 < 0) i0 = -draw_x;
    if (draw_x + i0 < gfx->clip_x0) i0 = gfx->clip_x0 - draw_x;
    int32_t i1 = (int32_t)w;
    if (draw_x + i1 > (int32_t)gfx->width) i1 = (int32_t)gfx->width - draw_x;
    if (draw_x + i1 > gfx->clip_x1) i1 = gfx->clip_x1 - draw_x;
    int32_t j0 = 0;
    if (draw_y + j0 < 0) j0 = -draw_y;
    if (draw_y + j0 < gfx->clip_y0) j0 = gfx->clip_y0 - draw_y;
    int32_t j1 = (int32_t)h;
    if (draw_y + j1 > (int32_t)gfx->height) j1 = (int32_t)gfx->height - draw_y;
    if (draw_y + j1 > gfx->clip_y1) j1 = gfx->clip_y1 - draw_y;
    if (i0 >= i1 || j0 >= j1) return x_advance; // 完全在可视区外

    gfx_mark_dirty(gfx, draw_x + i0, draw_y + j0, i1 - i0, j1 - j0);

    if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint16_t fg565 = gfx_text_rgb565(
            (mode == 0) ? 0 : red, (mode == 0) ? 0 : green, (mode == 0) ? 0 : blue);
        for (int32_t j = j0; j < j1; j++) {
            int32_t py = draw_y + j;
            uint32_t off = 0;
            uint16_t *px = gfx->rgb565_access(gfx, (uint32_t)(draw_x + i0), (uint32_t)py, &off);
            px += off;
            const uint8_t *ar = alpha + j * w + i0;
            if (mode == 2) {
                // 异或无中间态，覆盖率过半才反转（a8=q*17>=128 ⇔ q>=8）
                for (int32_t i = i0; i < i1; i++) {
                    uint8_t q = *ar++;
                    if (style->synthetic_bold && i > 0 && ar[-2] > q) q = ar[-2];
                    if (q >= 8) {
                        uint16_t v = *px;
                        *px = (v == 0) ? 0xFFFF : 0;
                    }
                    px++;
                }
            } else if (mode == 3) {
                // 加色：颜色按覆盖率加权后叠加
                for (int32_t i = i0; i < i1; i++) {
                    uint8_t q = *ar++;
                    if (style->synthetic_bold && i > 0 && ar[-2] > q) q = ar[-2];
                    if (q == 0) { px++; continue; }
                    uint32_t a8 = (uint32_t)((q << 4) | q);
                    uint16_t v = *px;
                    *px = gfx_text_rgb565(
                        MIN(255, gfx_text_rgb565_r(v) + (uint8_t)((red   * a8 + 127) / 255)),
                        MIN(255, gfx_text_rgb565_g(v) + (uint8_t)((green * a8 + 127) / 255)),
                        MIN(255, gfx_text_rgb565_b(v) + (uint8_t)((blue  * a8 + 127) / 255)));
                    px++;
                }
            } else {
                // 置黑(mode 0)/置色(mode 1)/Alpha混合(mode >= 4)：按覆盖率将前景色混合到背景
                for (int32_t i = i0; i < i1; i++) {
                    uint8_t q = *ar++;
                    if (style->synthetic_bold && i > 0 && ar[-2] > q) q = ar[-2];
                    if (q == 0) { px++; continue; }
                    if (q == 15) { *px = fg565; px++; continue; } // 全覆盖直写
                    uint32_t a8 = (uint32_t)((q << 4) | q);
                    uint32_t inv = 255 - a8;
                    uint16_t v = *px;
                    *px = gfx_text_rgb565(
                        (uint8_t)((a8 * ((mode == 0) ? 0 : red)   + inv * gfx_text_rgb565_r(v) + 127) / 255),
                        (uint8_t)((a8 * ((mode == 0) ? 0 : green) + inv * gfx_text_rgb565_g(v) + 127) / 255),
                        (uint8_t)((a8 * ((mode == 0) ? 0 : blue)  + inv * gfx_text_rgb565_b(v) + 127) / 255));
                    px++;
                }
            }
        }
    } else {
        // RGB888 等其余色彩模式：保留原逐像素路径（玲珑仪 llgfx 文本，量小）
        for (int32_t j = 0; j < h; j++) {
            int32_t py = draw_y + j;
            if (py < 0 || py >= (int32_t)gfx->height) continue;
            if (py < gfx->clip_y0 || py >= gfx->clip_y1) continue;
            for (int32_t i = 0; i < w; i++) {
                uint8_t q = alpha[j * w + i];
                if (style->synthetic_bold && i > 0 && alpha[j * w + i - 1] > q) q = alpha[j * w + i - 1];
                if (q == 0) continue;
                int32_t px = draw_x + i;
                if (px < 0 || px >= (int32_t)gfx->width) continue;
                if (px < gfx->clip_x0 || px >= gfx->clip_x1) continue;
                uint8_t a8 = (uint8_t)((q << 4) | q);
                if (mode == 0) {
                    gfx_blend_pixel(gfx, (uint32_t)px, (uint32_t)py, 0, 0, 0, a8);
                }
                else if (mode == 2) {
                    if (a8 >= 128) gfx_reverse_pixel(gfx, (uint32_t)px, (uint32_t)py);
                }
                else if (mode == 3) {
                    gfx_add_pixel(gfx, (uint32_t)px, (uint32_t)py,
                                  (uint8_t)((red * a8 + 127) / 255),
                                  (uint8_t)((green * a8 + 127) / 255),
                                  (uint8_t)((blue * a8 + 127) / 255));
                }
                else {
                    gfx_blend_pixel(gfx, (uint32_t)px, (uint32_t)py, red, green, blue, a8);
                }
            }
        }
    }
    return x_advance;
}


// 在 (x, y_top) 处绘制一个字符，返回实际笔位步进宽度（缺字时绘制回退字符）
int32_t gfx_font_draw_char(Nano_GFX *gfx, uint32_t font_id, uint32_t codepoint, int32_t x, int32_t y_top,
                           uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    font_style_t style;

    if (codepoint == (uint32_t)'\n') return 0;
    if (!font_resolve_id(font_id, &style)) return 0;

    if (!font_style_is_bitmap(&style)) {
        int32_t baseline_y = y_top + style.baseline;
        int32_t advance = gfx_draw_glyph_alpha_impl(gfx, &style, codepoint, x, baseline_y,
                                                    red, green, blue, mode);
        if (advance == 0) {
            advance = gfx_draw_glyph_alpha_impl(gfx, &style, (uint32_t)'?', x, baseline_y,
                                                red, green, blue, mode);
        }
        return advance;
    }

    // 二值点阵字模：缺字用字脚符号“〓”代替。
    uint8_t font_width = FONT_WIDTH_FULL;
    uint8_t font_height = FONT_HEIGHT;
    const uint8_t *glyph = gfx_get_glyph(gfx, codepoint, &font_width, &font_height);
    if (!glyph) {
        glyph = gfx_get_glyph(gfx, 12307, &font_width, &font_height);
        if (!glyph) return 0;
    }
    gfx_draw_char(gfx, (uint32_t)x, (uint32_t)y_top, glyph, font_width, font_height, red, green, blue, mode);
    if (style.synthetic_bold && mode != 2) {
        gfx_draw_char(gfx, (uint32_t)(x + 1), (uint32_t)y_top, glyph, font_width, font_height,
                      red, green, blue, mode);
    }
    return (int32_t)font_width;
}

// 测量一行文本的渲染总宽度（逐字符实际宽度求和），不修改帧缓冲
int32_t gfx_font_measure_text(uint32_t font_id, wchar_t *line) {
    int32_t total_width = 0;
    uint32_t len = wcslen(line);
    for (uint32_t i = 0; i < len; i++) {
        total_width += gfx_font_char_advance(font_id, (uint32_t)line[i]);
    }
    return total_width;
}

// ============================================================================
// 可缩放字形（数学排版用，声明与变换约定见 graphics.h）
// ============================================================================

float gfx_font_native_size(uint32_t font_id) {
    font_style_t style;
    if (!font_resolve_id(font_id, &style) || font_style_is_bitmap(&style)) return 0.0f;
    return (float)style.px;
}

static const Gfx_Glyph_Cache_Entry *gfx_scaled_glyph_entry(const font_style_t *style, uint32_t codepoint) {
    return gfx_glyph_cache_get(style, codepoint);
}

int32_t gfx_font_glyph_metrics(uint32_t font_id, uint32_t codepoint,
                               float *adv, float *asc, float *desc, float *w, float *lsb) {
    font_style_t style;
    const Gfx_Glyph_Cache_Entry *ce;
    if (!font_resolve_id(font_id, &style) || font_style_is_bitmap(&style)) return 0;
    ce = gfx_glyph_cache_get(&style, codepoint);
    if (ce == NULL) {
        uint8_t gw = 0, gh = 0, advb = 0;
        int8_t xo = 0, yo = 0;
        if (!font_style_get_glyph(&style, codepoint, NULL, &gw, &gh, &xo, &yo, &advb)) {
            uint8_t qa = 0;
            if (font_style_get_glyph(&style, (uint32_t)'?', NULL, NULL, NULL, NULL, NULL, &qa)) {
                if (adv) *adv = (float)qa;
            }
            if (asc) *asc = 0.0f;
            if (desc) *desc = 0.0f;
            if (w) *w = 0.0f;
            if (lsb) *lsb = 0.0f;
            return 0;
        }
        if (adv) *adv = (float)advb;
        if (asc) *asc = (float)yo;
        if (desc) *desc = (float)((int32_t)gh - (int32_t)yo);
        if (w) *w = (float)gw;
        if (lsb) *lsb = (float)xo;
        return 1;
    }
    if (!ce->found) {
        const Gfx_Glyph_Cache_Entry *cq = gfx_glyph_cache_get(&style, (uint32_t)'?');
        if (adv) *adv = (cq != NULL && cq->found) ? (float)cq->x_advance : 0.0f;
        if (asc) *asc = 0.0f;
        if (desc) *desc = 0.0f;
        if (w) *w = 0.0f;
        if (lsb) *lsb = 0.0f;
        return 0;
    }
    if (adv) *adv = (float)ce->x_advance;
    if (asc) *asc = (float)ce->y_offset;
    if (desc) *desc = (float)((int32_t)ce->h - (int32_t)ce->y_offset);
    if (w) *w = (float)ce->w;
    if (lsb) *lsb = (float)ce->x_offset;
    return 1;
}


// 字模位图双线性采样（零填充），返回 0..255 覆盖率
static inline float gfx_scaled_sample(const uint8_t *alpha, int32_t w, int32_t h, float i, float j) {
    if (i < -1.0f || j < -1.0f || i > (float)w + 1.0f || j > (float)h + 1.0f) return 0.0f;
    int32_t i0 = (int32_t)floorf(i), j0 = (int32_t)floorf(j);
    float fi = i - (float)i0, fj = j - (float)j0;
    float s = 0.0f;
    for (int32_t dj = 0; dj <= 1; dj++) {
        int32_t jj = j0 + dj;
        if (jj < 0 || jj >= h) continue;
        float wy = (dj == 0) ? (1.0f - fj) : fj;
        if (wy <= 0.0f) continue;
        const uint8_t *row = alpha + (size_t)jj * (size_t)w;
        for (int32_t di = 0; di <= 1; di++) {
            int32_t ii = i0 + di;
            if (ii < 0 || ii >= w) continue;
            float wx = (di == 0) ? (1.0f - fi) : fi;
            if (wx <= 0.0f) continue;
            s += wx * wy * (float)row[ii];
        }
    }
    s *= 17.0f; // 4bpp(0..15) → 0..255
    return s > 255.0f ? 255.0f : s;
}

float gfx_font_draw_glyph_scaled(Nano_GFX *gfx, uint32_t font_id, uint32_t codepoint,
                                 float pen_x, float baseline_y, float em,
                                 float sx, float sy, float shear, int32_t bold,
                                 uint8_t red, uint8_t green, uint8_t blue) {
    font_style_t style;
    // font id 已经是 Bold 字形时，不要再叠加“右移 0.5px 再采”的合成粗体（会过粗）。
    if (GFX_FONT_IS_BOLD(font_id)) bold = 0;
    if (!font_resolve_id(font_id, &style) || font_style_is_bitmap(&style)) return 0.0f;
    const Gfx_Glyph_Cache_Entry *ce = gfx_scaled_glyph_entry(&style, codepoint);
    if (ce == NULL) return 0.0f;
    float native = (float)style.px;
    if (native <= 0.0f || em <= 0.0f) return 0.0f;
    float kx = em * sx / native;
    float ky = em * sy / native;
    if (kx == 0.0f || ky == 0.0f) return 0.0f;
    float advance = (float)ce->x_advance * kx;
    if (!ce->found || ce->w == 0 || ce->h == 0) return advance; // 空格/缺字

    const uint8_t *alpha = ce->alpha;
    int32_t w = (int32_t)ce->w, h = (int32_t)ce->h;
    float xo = (float)ce->x_offset, yo = (float)ce->y_offset;

    // 目标包围盒：字模四角经变换后的外接矩形
    float v_top = yo, v_bot = yo - (float)h;
    float x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
    for (int32_t c = 0; c < 4; c++) {
        float u = (c & 1) ? (xo + (float)w) : xo;
        float v = (c & 2) ? v_bot : v_top;
        float X = pen_x + kx * (u + shear * v);
        float Y = baseline_y - ky * v;
        if (X < x0) x0 = X;
        if (X > x1) x1 = X;
        if (Y < y0) y0 = Y;
        if (Y > y1) y1 = Y;
    }
    int32_t px0 = (int32_t)floorf(x0) - 1, px1 = (int32_t)ceilf(x1) + 1;
    int32_t py0 = (int32_t)floorf(y0) - 1, py1 = (int32_t)ceilf(y1) + 1;

    // 屏幕与裁剪矩形夹取
    int32_t cx0 = gfx->clip_x0 > 0 ? gfx->clip_x0 : 0;
    int32_t cy0 = gfx->clip_y0 > 0 ? gfx->clip_y0 : 0;
    int32_t cx1 = gfx->clip_x1 < (int32_t)gfx->width ? gfx->clip_x1 : (int32_t)gfx->width;
    int32_t cy1 = gfx->clip_y1 < (int32_t)gfx->height ? gfx->clip_y1 : (int32_t)gfx->height;
    if (px0 < cx0) px0 = cx0;
    if (py0 < cy0) py0 = cy0;
    if (px1 > cx1) px1 = cx1;
    if (py1 > cy1) py1 = cy1;
    if (px0 >= px1 || py0 >= py1) return advance;

    gfx_mark_dirty(gfx, px0, py0, px1 - px0, py1 - py0);

    // 覆盖率：在目标像素内 2×2 超采样
    for (int32_t py = py0; py < py1; py++) {
        for (int32_t px = px0; px < px1; px++) {
            float cov = 0.0f, cov_b = 0.0f;
            for (int32_t s = 0; s < 4; s++) {
                float X = (float)px + ((s & 1) ? 0.75f : 0.25f);
                float Y = (float)py + ((s & 2) ? 0.75f : 0.25f);
                float v = (baseline_y - Y) / ky;
                float u = (X - pen_x) / kx - shear * v;
                float i = u - xo - 0.5f;
                float j = yo - v - 0.5f;
                cov += gfx_scaled_sample(alpha, w, h, i, j);
                if (bold) {
                    float Xb = X + 0.5f;
                    float ub = (Xb - pen_x) / kx - shear * v;
                    cov_b += gfx_scaled_sample(alpha, w, h, ub - xo - 0.5f, j);
                }
            }
            cov *= 0.25f;
            if (bold) {
                cov_b *= 0.25f;
                if (cov_b > cov) cov = cov_b;
            }
            int32_t a = (int32_t)(cov + 0.5f);
            if (a <= 0) continue;
            if (a > 255) a = 255;
            gfx_blend_pixel(gfx, (uint32_t)px, (uint32_t)py, red, green, blue, (uint8_t)a);
        }
    }
    return advance;
}


// 绘制一行文本，(x, y_top) 为行框左上角；超宽截断
void gfx_font_draw_text(Nano_GFX *gfx, uint32_t font_id, wchar_t *line, int32_t x, int32_t y_top,
                        uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    int32_t pen_x = x;
    uint32_t len = wcslen(line);
    for (uint32_t i = 0; i < len; i++) {
        pen_x += gfx_font_draw_char(gfx, font_id, (uint32_t)line[i], pen_x, y_top, red, green, blue, mode);
        if (pen_x >= (int32_t)gfx->width) break;
    }
}

// 绘制一行水平垂直居中的文本，(cx, cy) 为行框中心
void gfx_font_draw_text_centered(Nano_GFX *gfx, uint32_t font_id, wchar_t *line, int32_t cx, int32_t cy,
                                 uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    int32_t line_height = gfx_font_line_height(font_id);
    int32_t x_pos = cx - gfx_font_measure_text(font_id, line) / 2;
    int32_t y_pos = cy - line_height / 2;
    if (x_pos < 0) x_pos = 0;
    if (y_pos < 0 || y_pos + line_height > (int32_t)gfx->height) return;
    gfx_font_draw_text(gfx, font_id, line, x_pos, y_pos, red, green, blue, mode);
}

// ============================================================================
// 显式像素字号接口（GFX_FONT_PX(px) 的语法糖）
// ============================================================================
int32_t gfx_font_line_height_px(uint32_t px) {
    return gfx_font_line_height(GFX_FONT_PX(px));
}
int32_t gfx_font_baseline_px(uint32_t px) {
    return gfx_font_baseline(GFX_FONT_PX(px));
}
int32_t gfx_font_char_advance_px(uint32_t px, uint32_t codepoint) {
    return gfx_font_char_advance(GFX_FONT_PX(px), codepoint);
}
int32_t gfx_font_measure_text_px(uint32_t px, wchar_t *line) {
    return gfx_font_measure_text(GFX_FONT_PX(px), line);
}
int32_t gfx_font_draw_char_px(Nano_GFX *gfx, uint32_t px, uint32_t codepoint, int32_t x, int32_t y_top,
                              uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    return gfx_font_draw_char(gfx, GFX_FONT_PX(px), codepoint, x, y_top, red, green, blue, mode);
}
void gfx_font_draw_text_px(Nano_GFX *gfx, uint32_t px, wchar_t *line, int32_t x, int32_t y_top,
                           uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    gfx_font_draw_text(gfx, GFX_FONT_PX(px), line, x, y_top, red, green, blue, mode);
}
void gfx_font_draw_text_centered_px(Nano_GFX *gfx, uint32_t px, wchar_t *line, int32_t cx, int32_t cy,
                                    uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    gfx_font_draw_text_centered(gfx, GFX_FONT_PX(px), line, cx, cy, red, green, blue, mode);
}

// ----------------------------------------------------------------------------
// 兼容接口：16px Alpha 字模
// 实现已统一到字体解析路径；参数中的 16px 仍按公开 font id 解析。
// ----------------------------------------------------------------------------
uint8_t gfx_get_glyph_alpha(uint32_t codepoint, uint8_t *alpha,
                            uint8_t *w, uint8_t *h,
                            int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    font_style_t style;
    if (!font_resolve_id(GFX_FONT_ALPHA_16, &style)) return 0;
    return font_style_get_glyph(&style, codepoint, alpha, w, h,
                                x_offset, y_offset, x_advance);
}

int32_t gfx_draw_glyph_alpha(Nano_GFX *gfx, uint32_t codepoint, int32_t pen_x, int32_t baseline_y,
                             uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    font_style_t style;
    if (!font_resolve_id(GFX_FONT_ALPHA_16, &style) || font_style_is_bitmap(&style)) return 0;
    return gfx_draw_glyph_alpha_impl(gfx, &style, codepoint, pen_x, baseline_y,
                                     red, green, blue, mode);
}

int32_t gfx_measure_textline_alpha(wchar_t *line) {
    return gfx_font_measure_text(GFX_FONT_ALPHA_16, line);
}
void gfx_draw_textline_alpha(Nano_GFX *gfx, wchar_t *line, uint32_t x, uint32_t y,
                             uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    gfx_font_draw_text(gfx, GFX_FONT_ALPHA_16, line, (int32_t)x, (int32_t)y, red, green, blue, mode);
}
void gfx_draw_textline_alpha_centered(Nano_GFX *gfx, wchar_t *line, uint32_t cx, uint32_t cy,
                                      uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_16, line, (int32_t)cx, (int32_t)cy,
                                red, green, blue, mode);
}

// 绘制一行文本，mode为1则为正显，为0则为反白
void gfx_draw_textline_centered(Nano_GFX *gfx, wchar_t *line, uint32_t cx, uint32_t cy, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {

    // 第一遍扫描：计算文本渲染长度
    int32_t total_width = 0;
    uint32_t len = wcslen(line); // 循环条件内 wcslen 是 O(n^2)，提出
    for (uint32_t i = 0; i < len; i++) {
        uint32_t current_char = line[i];
        uint8_t font_width = 12;
        uint8_t font_height = 12;
        const uint8_t *glyph = gfx_get_glyph(gfx, current_char, &font_width, &font_height);
        if (!glyph) {
            glyph = gfx_get_glyph(gfx, 12307, &font_width, &font_height); // 用字脚符号“〓”代替，参考https://ja.wikipedia.org/wiki/下駄記号
        }
        total_width += font_width;
    }

    // 第二遍扫描：渲染
    int32_t x_pos = cx - (total_width/2);
    int32_t y_pos = cy - 6;
    if (y_pos < 0 || y_pos + 6 > gfx->height) return;
    for (uint32_t i = 0; i < len; i++) {
        uint32_t current_char = line[i];
        uint8_t font_width = 12;
        uint8_t font_height = 12;
        const uint8_t *glyph = gfx_get_glyph(gfx, current_char, &font_width, &font_height);
        if (!glyph) {
            glyph = gfx_get_glyph(gfx, 12307, &font_width, &font_height); // 用字脚符号“〓”代替，参考https://ja.wikipedia.org/wiki/下駄記号
        }
        if (x_pos < 0) {
            x_pos += font_width;
            continue;
        }
        else if (x_pos + font_width > gfx->width) {
            break;
        }
        gfx_draw_char(gfx, x_pos, y_pos, glyph, font_width, font_height, red, green, blue, mode);
        x_pos += font_width;
    }
}


void gfx_draw_textline_mini(Nano_GFX *gfx, wchar_t *line, uint32_t x, uint32_t y, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    const uint8_t mini_glyph[43][7] = {
        {3, 5, 0x1F, 0x11, 0x1F, 0x00, 0x00}, // 0
        {3, 5, 0x12, 0x1F, 0x10, 0x00, 0x00}, // 1
        {3, 5, 0x1D, 0x15, 0x17, 0x00, 0x00}, // 2
        {3, 5, 0x15, 0x15, 0x1F, 0x00, 0x00}, // 3
        {3, 5, 0x0F, 0x08, 0x1F, 0x00, 0x00}, // 4
        {3, 5, 0x17, 0x15, 0x1D, 0x00, 0x00}, // 5
        {3, 5, 0x1F, 0x15, 0x1D, 0x00, 0x00}, // 6
        {3, 5, 0x01, 0x01, 0x1F, 0x00, 0x00}, // 7
        {3, 5, 0x1F, 0x15, 0x1F, 0x00, 0x00}, // 8
        {3, 5, 0x17, 0x15, 0x1F, 0x00, 0x00}, // 9

        {3, 5, 0x1E, 0x05, 0x1E, 0x00, 0x00}, // A
        {3, 5, 0x1F, 0x15, 0x0A, 0x00, 0x00}, // B
        {3, 5, 0x0E, 0x11, 0x11, 0x00, 0x00}, // C
        {3, 5, 0x1F, 0x11, 0x0E, 0x00, 0x00}, // D
        {3, 5, 0x1F, 0x15, 0x11, 0x00, 0x00}, // E
        {3, 5, 0x1F, 0x05, 0x11, 0x00, 0x00}, // F
        {3, 5, 0x0E, 0x11, 0x1D, 0x00, 0x00}, // G
        {3, 5, 0x1F, 0x04, 0x1F, 0x00, 0x00}, // H
        {3, 5, 0x11, 0x1F, 0x11, 0x00, 0x00}, // I
        {3, 5, 0x08, 0x10, 0x0F, 0x00, 0x00}, // J
        {4, 5, 0x1F, 0x04, 0x0A, 0x11, 0x00}, // K
        {3, 5, 0x1F, 0x10, 0x10, 0x00, 0x00}, // L
        {5, 5, 0x1F, 0x02, 0x04, 0x02, 0x1F}, // M
        {5, 5, 0x1F, 0x02, 0x04, 0x08, 0x1F}, // N
        {3, 5, 0x0E, 0x11, 0x0E, 0x00, 0x00}, // O
        {3, 5, 0x1F, 0x05, 0x02, 0x00, 0x00}, // P
        {5, 5, 0x0E, 0x11, 0x15, 0x09, 0x16}, // Q
        {3, 5, 0x1F, 0x05, 0x1A, 0x00, 0x00}, // R
        {3, 5, 0x12, 0x15, 0x09, 0x00, 0x00}, // S
        {3, 5, 0x01, 0x1F, 0x01, 0x00, 0x00}, // T
        {3, 5, 0x1F, 0x10, 0x1F, 0x00, 0x00}, // U
        {3, 5, 0x0F, 0x10, 0x0F, 0x00, 0x00}, // V
        {5, 5, 0x0F, 0x10, 0x0C, 0x10, 0x0F}, // W
        {3, 5, 0x1B, 0x04, 0x1B, 0x00, 0x00}, // X
        {3, 5, 0x03, 0x0C, 0x03, 0x00, 0x00}, // Y
        {3, 5, 0x19, 0x15, 0x13, 0x00, 0x00}, // Z

        {3, 5, 0x00, 0x00, 0x00, 0x00, 0x00}, // 空格
        {3, 5, 0x10, 0x00, 0x00, 0x00, 0x00}, // .
        {3, 5, 0x04, 0x04, 0x04, 0x00, 0x00}, // -
        {3, 5, 0x00, 0x0A, 0x00, 0x00, 0x00}, // :
        {3, 5, 0x00, 0x0E, 0x11, 0x00, 0x00}, // (
        {3, 5, 0x11, 0x0E, 0x00, 0x00, 0x00}, // )
        {5, 5, 0x13, 0x0B, 0x04, 0x1A, 0x19}  // %
    };

    uint32_t x_pos = x;
    uint32_t y_pos = y;
    uint32_t len = wcslen(line); // 循环条件内 wcslen 是 O(n^2)，提出
    for (uint32_t i = 0; i < len; i++) {
        wchar_t current_char = line[i];
        uint8_t font_width = 3;
        uint8_t font_height = 5;
        uint8_t *glyph = NULL;
        if (current_char >= L'0' && current_char <= L'9') {
            glyph = (uint8_t *)mini_glyph[current_char - L'0'];
        }
        else if (current_char >= L'A' && current_char <= L'Z') {
            glyph = (uint8_t *)mini_glyph[current_char - L'A' + 10];
        }
        else if (current_char == L' ') {
            glyph = (uint8_t *)mini_glyph[36 + 0];
        }
        else if (current_char == L'.') {
            glyph = (uint8_t *)mini_glyph[36 + 1];
        }
        else if (current_char == L'-') {
            glyph = (uint8_t *)mini_glyph[36 + 2];
        }
        else if (current_char == L':') {
            glyph = (uint8_t *)mini_glyph[36 + 3];
        }
        else if (current_char == L'(') {
            glyph = (uint8_t *)mini_glyph[36 + 4];
        }
        else if (current_char == L')') {
            glyph = (uint8_t *)mini_glyph[36 + 5];
        }
        else if (current_char == L'%') {
            glyph = (uint8_t *)mini_glyph[36 + 6];
        }
        else if (current_char == L'\n') {
            x_pos = x;
            y_pos += font_height + 1;
            continue;
        }
        else {
            // 未知字符，跳过
            x_pos += font_width;
            continue;
        }
        if (x_pos + font_width >= gfx->width) {
            break;
        }
        font_width = glyph[0];
        font_height = glyph[1];
        for (uint32_t i = 0; i < font_width; i++) {
            uint8_t column_data = glyph[2 + i];
            // printf("Column = %d\n", column_data);
            for (uint32_t j = 0; j < font_height; j++) {
                if ((column_data >> j) & 0x01) {
                    gfx_draw_point(gfx, x_pos + i, y_pos + j, red, green, blue, mode);
                }
            }
        }
        x_pos += (font_width + 1); // 字符间隔1像素
    }
}


void gfx_draw_busy(Nano_GFX *gfx) {
    gfx_draw_rectangle(gfx, gfx->width/2 - 50, 0, 100, 14, 0x11, 0x55, 0xee, 1);
    gfx_draw_textline_centered(gfx, L"正在计算...", gfx->width/2, 7, 255, 255, 255, 1);
}




const uint8_t *gfx_get_glyph(Nano_GFX *gfx, uint32_t utf32, uint8_t *font_width, uint8_t *font_height) {
    const uint8_t *glyph = NULL;
    uint8_t w = 0, h = 0;
    (void)gfx;
    if (font_width == NULL || font_height == NULL) return NULL;
    if (!font_baked_get_bitmap(utf32, &glyph, &w, &h)) return NULL;
    *font_width = w;
    *font_height = h;
    return glyph;
}








