// font.h - 字体身份、解析结果与字体管理接口
//
// 字形来源只有两类：
//   * 内嵌字模：点阵 12px、抗锯齿 12px、抗锯齿 16px 三套，所有目标无条件编入；
//   * 运行时 TTF：选中了矢量字体且文件加载成功时优先使用。
// 内嵌字模是 TTF 不可用时的回退，也是“预置字库”选择下使用的字体。
//
// 调用方拿到的是解析结果 font_style_t：实际来源、实际像素字号、实际字重、
// 行高/基线和是否需要合成粗体都在这里确定。渲染层不再自行猜回退字号或写死度量。
#ifndef NANO_FONT_H
#define NANO_FONT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    FONT_WEIGHT_REGULAR = 0,
    FONT_WEIGHT_BOLD = 1,
    FONT_WEIGHT_COUNT
} font_weight_t;

typedef enum {
    FONT_SOURCE_BITMAP_12 = 0,  // 内嵌 1bpp 点阵（glyph.h）
    FONT_SOURCE_ALPHA_12,       // 内嵌 4bpp Alpha（glyph_12.h）
    FONT_SOURCE_ALPHA_16,       // 内嵌 4bpp Alpha（glyph_16.h）
    FONT_SOURCE_TTF             // 运行时矢量字体
} font_source_t;

// 一次字体请求的最终解析结果。px/weight 都是**实际使用**的来源参数，
// 不是调用方请求的参数；回退时 px 会变成 12 或 16。
typedef struct {
    font_source_t source;
    int32_t px;
    int32_t weight;
    uint32_t generation;        // TTF 数据代际；内嵌字模恒为 0
    int32_t line_height;
    int32_t baseline;
    uint8_t synthetic_bold;     // 1 = 来源没有真实粗体，由绘制层做 1px 膨胀
} font_style_t;

/* 字体 id 编码（公开绘制 API 的兼容格式）：
 *   0..63       历史字面 id（BITMAP_12 / ALPHA_12 / ALPHA_16）
 *   0x100|role  语义档位（GFX_FONT_SMALL / MEDIUM / LARGE），px 由 font_scale 现取
 *   0x200|px    显式像素字号
 *   0x400       字重（与上面三段正交）
 */
#define GFX_FONT_BITMAP_12 (0)
#define GFX_FONT_ALPHA_12  (1)
#define GFX_FONT_ALPHA_16  (2)

#define GFX_FONT_ID_ROLE_FLAG (0x100u)
#define GFX_FONT_ID_PX_FLAG   (0x200u)
#define GFX_FONT_ID_BOLD_FLAG (0x400u)
#define GFX_FONT_SMALL        (GFX_FONT_ID_ROLE_FLAG | 0u)
#define GFX_FONT_MEDIUM       (GFX_FONT_ID_ROLE_FLAG | 1u)
#define GFX_FONT_LARGE        (GFX_FONT_ID_ROLE_FLAG | 2u)
#define GFX_FONT_PX(px)       (GFX_FONT_ID_PX_FLAG | ((uint32_t)(px) & 0xFFu))
#define GFX_FONT_BOLD(id)     ((uint32_t)(id) | GFX_FONT_ID_BOLD_FLAG)
#define GFX_FONT_IS_BOLD(id)  (((uint32_t)(id) & GFX_FONT_ID_BOLD_FLAG) != 0u)
#define GFX_FONT_BASE_ID(id)  ((uint32_t)(id) & ~GFX_FONT_ID_BOLD_FLAG)
#define GFX_FONT_PX_BOLD(px)  GFX_FONT_BOLD(GFX_FONT_PX(px))

// 把公开 font id 解析成最终字形来源与度量（总是返回一个可用的结果；无法解析时
// 与历史行为一致，落到 12px 点阵）。
int32_t font_resolve_id(uint32_t font_id, font_style_t *out);

// 按显式 px + 字重解析（不经过公开 id）。px <= 0 或字重非法返回 0。
int32_t font_resolve_px(int32_t px, int32_t weight, font_style_t *out);

static inline int32_t font_style_is_bitmap(const font_style_t *style) {
    return style != NULL && style->source == FONT_SOURCE_BITMAP_12;
}

// 从解析结果取 Alpha 字形；点阵来源没有 Alpha 字形，返回 0。
uint8_t font_style_get_glyph(const font_style_t *style, uint32_t codepoint,
                             uint8_t *alpha, uint8_t *w, uint8_t *h,
                             int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);

/* ---- 字体资产管理与设置页接口 ------------------------------------------ */
// 重新扫描字体目录（清空并重建 family 表；设置页读取 count/name 不会触发扫描）
int32_t font_manager_scan(void);
// 可选字体总数 = family 个数 + 1（下标 0 恒为「预置字库」）
int32_t font_manager_count(void);
// 当前生效的下标：0 = 预置字库，i>0 = 第 i 个 family
int32_t font_manager_selected(void);
const wchar_t *font_manager_display_name(int32_t idx);
int32_t font_manager_has_bold(int32_t idx);
// 1 = 当前使用固件内置字模
int32_t font_manager_is_preset(void);
// 切换字体（重建 TTF 状态、更新字号锁并落盘）。0 = 成功
int32_t font_manager_select(int32_t idx);
// 开机：扫描目录并按持久化选择加载
int32_t font_manager_init_saved(void);

#ifdef __cplusplus
}
#endif

#endif /* NANO_FONT_H */
