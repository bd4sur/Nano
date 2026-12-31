// font_baked_12.c - 内嵌 12px Alpha 字模（glyph_12.h）的包装编译单元
//
// 自动生成的字模头文件内部符号（MCU_FONT_* / mcu_font_*）相互冲突，且共用
// 同一个 include guard，不能与另一个字模头放进同一编译单元。本文件只负责包含
// glyph_12.h 并导出不重名的访问函数；数据本身仍是头文件形式，便于 MCU 构建。
#include "font_baked.h"

#include "glyph_12.h"

uint8_t font_baked_12_get_glyph(uint32_t codepoint, uint8_t *alpha,
                                uint8_t *w, uint8_t *h,
                                int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    return mcu_font_get_glyph(codepoint, alpha, w, h, x_offset, y_offset, x_advance);
}

int32_t font_baked_12_line_height(void) {
    return (int32_t)MCU_FONT_LINE_HEIGHT;
}

int32_t font_baked_12_baseline(void) {
    return (int32_t)MCU_FONT_BASELINE;
}
