// gfx_font_36.c - 36px alpha 字模（glyph_misans_36.h）的包装编译单元
//
// 自动生成的字模头文件内部符号（MCU_FONT_* / mcu_font_*）相互冲突，无法被同一个
// 编译单元同时包含，因此每个字模单独放在一个编译单元中，对外仅暴露本文件中命名
// 唯一的包装函数。
//
// 字体参数（见 glyph_misans_36.h 头注释）：MiSans Regular 36px，行高45，基线35（相对行顶）
// 由此文件支撑 GFX_FONT_ALPHA_36（备用字号，由 LLOS_ALPHA_BIG_FONTS 统一开关）。

#include "graphics.h"
#include "gfx_font_ttf.h"

#if LLOS_ALPHA_BIG_FONTS && LLOS_FONT_BAKED

#include "glyph_misans_36.h"

uint8_t gfx_font_36_get_glyph(uint32_t codepoint, uint8_t *alpha,
                              uint8_t *w, uint8_t *h,
                              int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    return mcu_font_get_glyph(codepoint, alpha, w, h, x_offset, y_offset, x_advance);
}

#else  /* 未编入：字号被 LLOS_ALPHA_BIG_FONTS 关掉，或改用矢量字体（LLOS_FONT_BAKED=0） */

uint8_t gfx_font_36_get_glyph(uint32_t codepoint, uint8_t *alpha,
                              uint8_t *w, uint8_t *h,
                              int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    (void)codepoint; (void)alpha;
    if (w != NULL) { *w = 0u; }
    if (h != NULL) { *h = 0u; }
    if (x_offset != NULL) { *x_offset = 0; }
    if (y_offset != NULL) { *y_offset = 0; }
    if (x_advance != NULL) { *x_advance = 0u; }
    return 0u;   /* 缺字：绘制方按"字符不在字库中"处理，不推进笔位 */
}

#endif /* LLOS_ALPHA_BIG_FONTS */
