// font_baked.c - 三套内嵌字模的统一访问层（实现）
#include "font_baked.h"

#include <stddef.h>

#include "glyph.h"   // 12px 黑白点阵（ASCII_6_12 / GB2312_12_12）
#include "utils.h"   // binary_search

int32_t font_baked_line_height(font_source_t source) {
    switch (source) {
        case FONT_SOURCE_ALPHA_12: return font_baked_12_line_height();
        case FONT_SOURCE_ALPHA_16: return font_baked_16_line_height();
        case FONT_SOURCE_BITMAP_12: return 13;
        default: return 0;
    }
}

int32_t font_baked_baseline(font_source_t source) {
    switch (source) {
        case FONT_SOURCE_ALPHA_12: return font_baked_12_baseline();
        case FONT_SOURCE_ALPHA_16: return font_baked_16_baseline();
        case FONT_SOURCE_BITMAP_12: return 12;
        default: return 0;
    }
}

uint8_t font_baked_get_alpha(font_source_t source, uint32_t codepoint,
                             uint8_t *alpha, uint8_t *w, uint8_t *h,
                             int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    switch (source) {
        case FONT_SOURCE_ALPHA_12:
            return font_baked_12_get_glyph(codepoint, alpha, w, h,
                                           x_offset, y_offset, x_advance);
        case FONT_SOURCE_ALPHA_16:
            return font_baked_16_get_glyph(codepoint, alpha, w, h,
                                           x_offset, y_offset, x_advance);
        default:
            return 0;
    }
}

uint8_t font_baked_get_bitmap(uint32_t codepoint, const uint8_t **glyph,
                              uint8_t *w, uint8_t *h) {
    if (glyph == NULL || w == NULL || h == NULL) return 0;
    if (codepoint < 32u) return 0;
    if (codepoint < 127u) {
        *w = 6;
        *h = 12;
        *glyph = ASCII_6_12[codepoint - 32u];
        return 1;
    }
    {
        int32_t index = binary_search(UTF32_LUT_SORTED, UTF32_LUT_INDEXS,
                                      GLYPH_CHAR_NUM, codepoint);
        if (index >= 0 && index < (int32_t)GLYPH_CHAR_NUM) {
            *w = 12;
            *h = 12;
            *glyph = GB2312_12_12[index];
            return 1;
        }
    }
    return 0;
}
