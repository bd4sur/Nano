// gfx_font_12.c - 12px alpha 字模（glyph_12.h）的包装编译单元
//
// 自动生成的字模头文件内部符号（MCU_FONT_* / mcu_font_*）相互冲突，无法被同一个编译
// 单元同时包含，因此每个字模单独放在一个编译单元中，对外仅暴露本文件中命名唯一的
// 包装函数。
//
// 字体参数（见 glyph_12.h 头注释）：monospace 12px，行高15，基线12（相对行顶）
//
// 开关：LLOS_FONT_BAKED=0（改用文件系统里的矢量字体）时本文件编译成「全部缺字」空桩，
// 字模数据不进固件——此时字形全部来自 gfx_font_ttf.c（stb_truetype 运行时栅格化）。

#include "graphics.h"
#include "gfx_font_ttf.h"

#if LLOS_FONT_BAKED

#include "glyph_12.h"

uint8_t gfx_font_12_get_glyph(uint32_t codepoint, uint8_t *alpha,
                              uint8_t *w, uint8_t *h,
                              int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    return mcu_font_get_glyph(codepoint, alpha, w, h, x_offset, y_offset, x_advance);
}

#else  /* !LLOS_FONT_BAKED：改用矢量字体，烧录字模不进固件 */

uint8_t gfx_font_12_get_glyph(uint32_t codepoint, uint8_t *alpha,
                              uint8_t *w, uint8_t *h,
                              int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    (void)codepoint; (void)alpha;
    if (w != NULL) { *w = 0u; }
    if (h != NULL) { *h = 0u; }
    if (x_offset != NULL) { *x_offset = 0; }
    if (y_offset != NULL) { *y_offset = 0; }
    if (x_advance != NULL) { *x_advance = 0u; }
    return 0u;
}

#endif /* LLOS_FONT_BAKED */
