// font_baked.h - 三套内嵌字模的统一访问层
//
// 数据仍然是生成的头文件（glyph.h / glyph_12.h / glyph_16.h），每个头文件由
// 独立编译单元包含（生成头内部符号重名），本模块对外只暴露不重名的访问函数。
#ifndef NANO_FONT_BAKED_H
#define NANO_FONT_BAKED_H

#include "font.h"

#ifdef __cplusplus
extern "C" {
#endif

// 内嵌 Alpha 字模（source 必须是 ALPHA_12 / ALPHA_16）
int32_t font_baked_line_height(font_source_t source);
int32_t font_baked_baseline(font_source_t source);
uint8_t font_baked_get_alpha(font_source_t source, uint32_t codepoint,
                             uint8_t *alpha, uint8_t *w, uint8_t *h,
                             int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);

// 内嵌 12px 黑白点阵（1bpp，列优先位图）
uint8_t font_baked_get_bitmap(uint32_t codepoint, const uint8_t **glyph,
                              uint8_t *w, uint8_t *h);

// 两个生成头各自的编译单元（自动生成的数据仍在 .h 中，符号冲突由这两个 TU 隔离）
int32_t font_baked_12_line_height(void);
int32_t font_baked_12_baseline(void);
uint8_t font_baked_12_get_glyph(uint32_t codepoint, uint8_t *alpha,
                                uint8_t *w, uint8_t *h,
                                int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);

int32_t font_baked_16_line_height(void);
int32_t font_baked_16_baseline(void);
uint8_t font_baked_16_get_glyph(uint32_t codepoint, uint8_t *alpha,
                                uint8_t *w, uint8_t *h,
                                int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);

#ifdef __cplusplus
}
#endif

#endif /* NANO_FONT_BAKED_H */
