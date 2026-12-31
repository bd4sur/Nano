// font_baked_16.c - 内嵌 16px Alpha 字模（glyph_16.h）的包装编译单元
//
// 见 font_baked_12.c 的说明：生成头文件内部符号冲突，每个字模单独一个编译单元。
#include "font_baked.h"

#include "glyph_16.h"

uint8_t font_baked_16_get_glyph(uint32_t codepoint, uint8_t *alpha,
                                uint8_t *w, uint8_t *h,
                                int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    return mcu_font_get_glyph(codepoint, alpha, w, h, x_offset, y_offset, x_advance);
}

int32_t font_baked_16_line_height(void) {
    return (int32_t)MCU_FONT_LINE_HEIGHT;
}

int32_t font_baked_16_baseline(void) {
    return (int32_t)MCU_FONT_BASELINE;
}
