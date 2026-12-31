// font_ttf.h - 运行时矢量字体（stb_truetype）字形提供者
//
// 本模块只负责已加载 face 的度量与字形栅格化；字体目录扫描、family/字重配对、
// 选中项持久化在 font_manager.c。TTF 不可用（未加载/文件缺失/格式错误）时由
// 字体管理器回退到内嵌字模。
#ifndef NANO_FONT_TTF_H
#define NANO_FONT_TTF_H

#include "font.h"
#include "platform.h"

#ifdef __cplusplus
extern "C" {
#endif

// 1 = 允许加载配套 Bold face（真实粗体）；0 = 只用合成粗体（省约 1.5MB PSRAM）
#ifndef LLOS_FONT_BOLD
#define LLOS_FONT_BOLD (1)
#endif

// 字体目录（用户可放入多个 *-subset.ttf，设置页可选；Regular/Bold 自动配对）
#define FONT_TTF_DIR PLATFORM_ROOT_DIR "/font"

// 默认字体文件（相对 PLATFORM_ROOT_DIR；由 tools/gen_font_subset.py 生成）
#define FONT_TTF_DEFAULT_PATH PLATFORM_ROOT_DIR "/font/MiSans-Regular-subset.ttf"
#define FONT_TTF_BOLD_PATH    PLATFORM_ROOT_DIR "/font/MiSans-Bold-subset.ttf"

// 加载/释放（成功返回 0）。buffer 由 hal_fs 分配到 PSRAM 并常驻。
int32_t font_ttf_load_weight(int32_t weight, const char *path);
void font_ttf_unload_weight(int32_t weight);
void font_ttf_unload(void);

// 登记配套 Bold 的懒加载路径（NULL/空串 = 没有 Bold）；不立即读取文件。
void font_ttf_set_bold_path(const char *path);

// Regular 是否已就绪。不会触发加载/初始化。
int32_t font_ttf_usable(void);
// 尝试让指定字重就绪（0 = 成功；-1 = 无文件/加载失败）。
int32_t font_ttf_weight_ready(int32_t weight);

// 整体度量：按项目字符集逐字累计墨盒得到，按 (weight, px) 缓存。
int32_t font_ttf_line_height_w(int32_t weight, uint32_t px);
int32_t font_ttf_baseline_w(int32_t weight, uint32_t px);

// 取一个字形（px 为 em 像素尺寸）：元数据 + 4bpp Alpha 位图（每字节一像素，0..15）。
// alpha = NULL 时只取元数据。返回 0 表示字符不在字符集/字库中。
uint8_t font_ttf_get_glyph_w(int32_t weight, uint32_t px, uint32_t codepoint,
                             uint8_t *alpha, uint8_t *w, uint8_t *h,
                             int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);

// 当前已加载/释放的字体数据代际（切换字体、加载失败都会变化），供字形缓存作键。
uint32_t font_ttf_generation(void);

#ifdef __cplusplus
}
#endif

#endif /* NANO_FONT_TTF_H */
