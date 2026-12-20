#ifndef __NANO_GFX_H__
#define __NANO_GFX_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "utils.h"

// 图像缓存大小（最大缓存图像数量，LRU 淘汰；每项是一份**已缩放**的 RGB888 位图）。
// 2 → 4：Markdown 插图（见 am_native_Gfx 的 draw_image）会在滚动时反复命中不同图片，
// 2 个槽位几乎必然抖动；4 个槽位约 4×150KB 上限，桌面/WASM/掌机（PSRAM）都放得下。
// 内存极紧的宿主可用 -DGFX_IMAGE_CACHE_SIZE=2 覆盖。
#ifndef GFX_IMAGE_CACHE_SIZE
#define GFX_IMAGE_CACHE_SIZE 4
#endif

#define FONT_HEIGHT (12)
#define FONT_WIDTH_FULL (12)
#define FONT_WIDTH_HALF (6)

#define GFX_COLOR_MODE_BINARY (1)
#define GFX_COLOR_MODE_RGB888 (11)
#define GFX_COLOR_MODE_RGB565 (12)

typedef struct Nano_GFX {
    uint32_t color_mode;

    // 通用帧缓冲
    uint8_t *frame_buffer_rgb888;
    uint16_t *frame_buffer_rgb565;

    uint16_t *frame_buffer_rgb565_top;
    uint16_t *frame_buffer_rgb565_bottom;

    uint32_t width;
    uint32_t height;

    // 裁剪矩形 [clip_x0,clip_x1) x [clip_y0,clip_y1)，默认整屏（gfx_init 初始化，
    // gfx_reset_clip 恢复）。在 gfx_draw_point 与抗锯齿字形绘制的像素落点处生效；
    // 默认整屏时无任何行为变化。供需要亚行像素滚动的控件（如菜单）防止内容画出自身区域。
    int32_t clip_x0;
    int32_t clip_y0;
    int32_t clip_x1;
    int32_t clip_y1;

    uint8_t is_double_buffer;

    uint16_t *(*rgb565_access)(struct Nano_GFX *, uint32_t, uint32_t, uint32_t *);

    // 脏区域管理（A1 局部推帧）：自上次 gfx_refresh 推帧以来被修改像素的包围盒
    // [dirty_x0,dirty_x1) x [dirty_y0,dirty_y1)；dirty_valid=0 表示无脏区（推帧跳过）。
    // 图形层所有写路径内部自动维护（gfx_init 置全屏脏，gfx_refresh 推屏后复位）；
    // 绕过图形层直写帧缓冲的模块（如 ui_ripple 的行指针直写）必须自行调用
    // gfx_mark_dirty / gfx_mark_dirty_full，否则改动不会上屏。
    int32_t dirty_x0;
    int32_t dirty_y0;
    int32_t dirty_x1;
    int32_t dirty_y1;
    uint8_t dirty_valid;

    // 字库

    // 其他元数据

} Nano_GFX;

void gfx_test(Nano_GFX *gfx);

void gfx_init(Nano_GFX *gfx, uint32_t width, uint32_t height, uint32_t color_mode);
void gfx_close(Nano_GFX *gfx);
void gfx_refresh(Nano_GFX *gfx);

// 裁剪矩形：设置后所有绘制仅落在 [x,x+width) x [y,y+height) 内（自动与屏幕求交）；
// gfx_reset_clip 恢复整屏。调用方须成对使用，绘制完成后立即复位，避免泄漏到后续帧。
void gfx_set_clip(Nano_GFX *gfx, int32_t x, int32_t y, int32_t width, int32_t height);
void gfx_reset_clip(Nano_GFX *gfx);

// gfx_refresh 前置/后置钩子：每次推帧前/后各回调一次（渲染任务内同步调用，互斥量保护内）。
// 供叠加层/推帧拦截等机制与正常 UI 刷新严格同步（如历史上的九键提示遮罩：前置叠加、
// 后置恢复）。传 NULL 清除钩子。2026-08 遮罩功能移除后本机制暂无用户，作为图形层通用
// 设施保留；配套的帧缓冲快照/恢复接口（gfx_frame_snapshot/restore）已移除，需要时再恢复。
typedef void (*GFX_Refresh_Hook)(Nano_GFX *gfx);
void gfx_set_refresh_hook(GFX_Refresh_Hook pre_hook, GFX_Refresh_Hook post_hook);

// 帧缓冲整帧快照 / 恢复 / 两帧混合（布局细节封装于图形层：RGB565 单/双缓冲、RGB888）
//
// 快照字节数由 gfx_frame_snapshot_bytes() 给出（不支持的色彩模式——如二值——返回 0）。
// 快照内容与帧缓冲同格式：RGB565 为 width*height 个 uint16_t，RGB888 为 width*height*3 字节。
// 调用方只需准备一块该大小的缓冲，不需要知道双缓冲的上下半屏布局。
//
// gfx_frame_blend(gfx, a, b, alpha)：把“a 到 b”的交叉叠化结果写回帧缓冲，
//   alpha=0 → a，alpha=255 → b；中间值按通道线性混合。
// 恢复到/混合到帧缓冲后会标记全屏脏，调用方随后自行 gfx_refresh() 推屏。
// 典型用途：开机自启 App 最后一帧与 splash 第一帧的交叉叠化（见 ui_app.c 的
// STATE_BOOT_FADE）。
uint32_t gfx_frame_snapshot_bytes(Nano_GFX *gfx);
void     gfx_frame_snapshot(Nano_GFX *gfx, void *dst);
void     gfx_frame_restore(Nano_GFX *gfx, const void *src);
void     gfx_frame_blend(Nano_GFX *gfx, const void *a, const void *b, uint8_t alpha);

// 脏区域标记（A1 局部推帧，见 Nano_GFX 脏区字段注释）：将指定矩形并入脏区
// （自动裁剪到屏幕）；gfx_mark_dirty_full 置全屏脏。仅供绕过图形层绘制 API、
// 直写帧缓冲的模块调用；经 gfx_* 绘制接口的写操作由图形层内部自动维护。
void gfx_mark_dirty(Nano_GFX *gfx, int32_t x, int32_t y, int32_t width, int32_t height);
void gfx_mark_dirty_full(Nano_GFX *gfx);

// 将一幅与帧缓冲同尺寸的 RGB565 帧整体写入帧缓冲，或以 RGB565 像素值写单个像素
// （RGB565 单/双缓冲直写、RGB888 逐像素转换；供水池/水波等内部以 RGB565 渲染的模块使用）
void gfx_blit_rgb565(Nano_GFX *gfx, const uint16_t *src);
void gfx_write_pixel_rgb565(Nano_GFX *gfx, uint32_t x, uint32_t y, uint16_t v);
// 将帧缓冲整体上移 rows 行（底部 rows 行内容保留，由调用方覆写；支持RGB565双缓冲与RGB888）
void gfx_scroll_up(Nano_GFX *gfx, int32_t rows);

void gfx_set_brightness(Nano_GFX *gfx, int32_t brightness);

void gfx_clear(Nano_GFX *gfx);
void gfx_soft_clear(Nano_GFX *gfx);
void gfx_fill_white(Nano_GFX *gfx);

void gfx_get_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y, uint8_t *r, uint8_t *g, uint8_t *b);

void gfx_set_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b);
void gfx_add_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b);
void gfx_blend_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b, uint8_t a);
void gfx_scale_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y, float k);
void gfx_reverse_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y);

void gfx_draw_point(Nano_GFX *gfx, uint32_t x, uint32_t y, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
void gfx_draw_line(Nano_GFX *gfx, uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
// 抗锯齿直线（吴小林 + 粗线段两档；坐标与线宽均取浮点）。mode 语义同 gfx_draw_point：
//   0-置黑 1-置色（按覆盖率不透明混合前景色）2-异或 3-加色（底色 + 覆盖率×颜色）>=4-Alpha混合。
//   注意：**浅底上用 mode 3 会把墨迹加成白色**（加法饱和），深底上 mode 3 才是"自发光"观感。
//   （2026-11-24 之前本函数无视 mode，一律加色——浅色主题下公式矢量符号因此变白。）
void gfx_draw_line_anti_aliasing(Nano_GFX *gfx, float x1, float y1, float x2, float y2, float line_width, uint8_t r, uint8_t g, uint8_t b, uint8_t mode);
// 抗锯齿**实心圆**（圆心/半径为浮点，圆心是像素中心坐标 +0.5 的连续坐标）：
// 边缘按「像素中心到圆心的距离」解析算覆盖率 cov = clamp(r + 0.5 − d, 0, 1)（1px 过渡），
// 所以半径 0.5~2px 的小粒子本身就是软边圆点（不是 2r×2r 的方块），慢速运动的亚像素
// 位移也不会被量化。与 gfx_draw_rounded_rectangle（整数圆心/半径、角部 8×8 超采样）比：
// 更便宜、边缘更平滑，但**没有**"圆角矩形"能力（只画圆）。
// mode 语义同 gfx_draw_point / gfx_draw_line_anti_aliasing
// （0-置黑 1-置色 2-异或 3-加色 >=4-Alpha 混合；深底"发光粒子"用 3）。
void gfx_fill_dot_anti_aliasing(Nano_GFX *gfx, float cx, float cy, float radius,
                                uint8_t r, uint8_t g, uint8_t b, uint8_t mode);
// 柔和光斑：强度剖面 (1 − (d/R)²)² —— 中心平顶、边缘平滑衰减到 0，
// 只用乘加（无 sqrt、无超采样），一次调用即可取代"两层同心 alpha 圆逼近高斯"的辉光。
// gain 为整体强度倍率（通常 < 1），颜色通道按 0..255 收（可先按亮度预乘）。
// mode：3 = 加色（稀疏发光体）；其他值 = 按 gain×剖面 的 alpha 混合（**密集粒子场必须用它**，
// 加色在互相重叠时会把内部叠成纯白）。典型用法：核心用 gfx_fill_dot_anti_aliasing，
// 外面套一发本函数当辉光。
void gfx_fill_glow_anti_aliasing(Nano_GFX *gfx, float cx, float cy, float radius,
                                 uint8_t r, uint8_t g, uint8_t b, float gain, uint8_t mode);
void gfx_draw_rectangle(Nano_GFX *gfx, uint32_t x0, uint32_t y0, uint32_t width, uint32_t height, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
// 抗锯齿圆角矩形（填充语义，同 gfx_draw_rectangle；GUI 元素用）
// 画质优先：四个角部按 8×8 超采样统计覆盖率逐像素混合（内部直行带走行填充快路径）；
// 四个角半径（px）独立可调（顺序：左上/右上/右下/左下，同 CSS），0 表示直角；
// 相邻角半径和超过边长时按比例统一缩小（邻角不重叠，同 CSS 半径缩放规则）；
// mode 语义同 gfx_draw_point（角部覆盖率作为 alpha 参与，同 alpha 字模绘制）。
void gfx_draw_rounded_rectangle(Nano_GFX *gfx, int32_t x0, int32_t y0, int32_t width, int32_t height,
    int32_t radius_tl, int32_t radius_tr, int32_t radius_br, int32_t radius_bl,
    uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
// 以RGB565颜色快速填充矩形（供粒子喷溅等高频小矩形绘制：行指针每行只计算一次、
// 像素直接写入，跳过逐点mode分支与RGB888→RGB565转换；非RGB565色彩模式回退到gfx_draw_rectangle）
void gfx_fill_rect_rgb565(Nano_GFX *gfx, int32_t x0, int32_t y0, int32_t width, int32_t height, uint16_t rgb565);
void gfx_draw_circle(Nano_GFX *gfx, uint32_t cx, uint32_t cy, uint32_t r, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
void gfx_draw_circle_fill(Nano_GFX *gfx, uint32_t cx, uint32_t cy, uint32_t r, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
void gfx_draw_triangle(Nano_GFX *gfx, uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2, int32_t is_anti_aliasing, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
void gfx_draw_sector(Nano_GFX *gfx, int32_t x0, int32_t y0, int32_t r, int32_t angle0, int32_t angle1, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
void gfx_draw_hexagon(Nano_GFX *gfx, uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2, uint32_t x3, uint32_t y3, uint32_t x4, uint32_t y4, uint32_t x5, uint32_t y5, uint32_t x6, uint32_t y6, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
void gfx_draw_char(Nano_GFX *gfx, uint32_t x, uint32_t y, const uint8_t *glyph,
    uint8_t font_width, uint8_t font_height,
    uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);

void gfx_draw_textline(Nano_GFX *gfx, wchar_t *line, uint32_t x, uint32_t y, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);

/* ============================================================================
 * 统一字体接口
 *
 * 支持多套字体（font_id）：
 *   GFX_FONT_BITMAP_12 - 12px 黑白二值点阵字模（glyph.h），行高13（字高12+间距1）
 *   GFX_FONT_ALPHA_12  - 12px alpha 平滑字模（glyph_12.h），行高15，基线12
 *   GFX_FONT_ALPHA_16  - 16px alpha 平滑字模（glyph_16.h），行高18，基线14
 *   GFX_FONT_ALPHA_24  - 24px alpha 平滑字模（glyph_misans_24.h，MiSans Regular），行高30，基线23
 *   GFX_FONT_ALPHA_32  - 32px alpha 平滑字模（glyph_misans_32.h，MiSans Regular），行高41，基线32
 *   GFX_FONT_ALPHA_18  - 18px alpha 平滑字模（glyph_misans_18.h，MiSans Regular），行高23，基线18
 *   GFX_FONT_ALPHA_36  - 36px alpha 平滑字模（glyph_misans_36.h，MiSans Regular），行高45，基线35
 *
 *   18/24/32/36px 是**备用字号**（MiSans 常规体取模，字符集与 12/16px 相同 7540 个码点），
 *   由 LLOS_ALPHA_BIG_FONTS 统一开关；默认 UI 字体仍是 GFX_FONT_ALPHA_16。
 *
 * 约定：
 *   - 同一套字体的行高固定（gfx_font_line_height），与具体字符无关；
 *   - 每个字符的宽度（笔位步进 x_advance）不定，必须逐字符用
 *     gfx_font_char_advance 获取（缺字时返回回退字符的宽度）；
 *   - 文本绘制位置均以“行顶”(y_top) 为基准，基线对齐由字体内部处理：
 *     baseline_y = y_top + gfx_font_baseline(font_id)。
 * ========================================================================== */

/* 18/24/32/36px 备用字号（MiSans）统一开关，默认启用。ESP32 目标的 Flash 装不下
 * 这四套字模（RLE 数据合计约 8.2MB），在 platformio.ini 里用 -DLLOS_ALPHA_BIG_FONTS=0 关掉：
 * 此时 gfx_font_{18,24,32,36}.c 编译成「全部缺字」的空桩，字模数据不进固件。
 *
 * LLOS_FONT_BAKED=0 则把所有字号（含 12/16px）的烧录字模一并关掉：字形全部改由
 * gfx_font_ttf.c 从文件系统的矢量字体（stb_truetype）运行时栅格化，固件里不含任何
 * 字形数据。见 gfx_font_ttf.h。 */
#ifndef LLOS_ALPHA_BIG_FONTS
#define LLOS_ALPHA_BIG_FONTS (1)
#endif

#define GFX_FONT_BITMAP_12 (0)
#define GFX_FONT_ALPHA_12  (1)
#define GFX_FONT_ALPHA_16  (2)
#define GFX_FONT_ALPHA_24  (3)   // MiSans 24px
#define GFX_FONT_ALPHA_32  (4)   // MiSans 32px
#define GFX_FONT_ALPHA_18  (5)   // MiSans 18px
#define GFX_FONT_ALPHA_36  (6)   // MiSans 36px

/* 语义字号（font_scale.h）：px 按逻辑分辨率预置，用户可在运行时调整。
 *   GFX_FONT_SMALL  小号（脚注/次要信息）
 *   GFX_FONT_MEDIUM 中号（标准正文；= 旧 GFX_FONT_ALPHA_12 的语义）
 *   GFX_FONT_LARGE  大号（标题/强调；= 旧 GFX_FONT_ALPHA_16 的语义）
 * 另有 GFX_FONT_PX(px) 直接指定像素字号（8..48）。
 *
 * 字重（0x400 位）与字号/档位正交：任何 font id 都可以套 GFX_FONT_BOLD()。
 *   GFX_FONT_BOLD(GFX_FONT_LARGE)      大号粗体
 *   GFX_FONT_BOLD(GFX_FONT_PX(16))     16px 粗体
 * 有配套 Bold 矢量字体时用真实粗体字形；没有（或预置点阵字库）时图形层做
 * 1px 横向膨胀的合成粗体。字重只影响字形与 Bold 自己的行高/基线，Regular 的
 * 度量与渲染结果完全不变；同一行混排 Regular/Bold 时，调用方要用「公共基线」
 * 对齐（y_top = 公共基线 - gfx_font_baseline(该段 font_id)）。 */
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

// alpha 字模包装函数（分别由 gfx_font_12.c / gfx_font_16.c / gfx_font_24.c /
// gfx_font_32.c / gfx_font_18.c / gfx_font_36.c 实现；自动生成的字模头文件内部符号
// 相互冲突，不能被同一编译单元包含）
uint8_t gfx_font_12_get_glyph(uint32_t codepoint, uint8_t *alpha,
                              uint8_t *w, uint8_t *h,
                              int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);
uint8_t gfx_font_16_get_glyph(uint32_t codepoint, uint8_t *alpha,
                              uint8_t *w, uint8_t *h,
                              int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);
uint8_t gfx_font_24_get_glyph(uint32_t codepoint, uint8_t *alpha,
                              uint8_t *w, uint8_t *h,
                              int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);
uint8_t gfx_font_32_get_glyph(uint32_t codepoint, uint8_t *alpha,
                              uint8_t *w, uint8_t *h,
                              int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);
uint8_t gfx_font_18_get_glyph(uint32_t codepoint, uint8_t *alpha,
                              uint8_t *w, uint8_t *h,
                              int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);
uint8_t gfx_font_36_get_glyph(uint32_t codepoint, uint8_t *alpha,
                              uint8_t *w, uint8_t *h,
                              int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);

// 字体整体参数：行高（固定）、基线（行顶到基线的距离）
int32_t gfx_font_line_height(uint32_t font_id);
int32_t gfx_font_baseline(uint32_t font_id);

/* 混排辅助：已知一行的公共基线，求某字体 run 的 y_top（传给 gfx_font_draw_text）。
 * 同一行同时有 Regular/Bold 时：common_baseline = max(两段 baseline)，
 * 各段 y_top = gfx_font_run_top(该段 font_id, common_baseline)，即可对齐基线。 */
static inline int32_t gfx_font_run_top(uint32_t font_id, int32_t common_baseline) {
    return common_baseline - gfx_font_baseline(font_id);
}

// 逐字符笔位步进宽度（'\n' 为 0；缺字时返回回退字符的宽度）
int32_t gfx_font_char_advance(uint32_t font_id, uint32_t codepoint);

// 作废整个 alpha 字形缓存（切换矢量字体文件后必须调用）
void gfx_glyph_cache_flush(void);

// 在 (x, y_top) 处绘制一个字符，返回实际笔位步进宽度（缺字时绘制回退字符）
// mode: 语义同 gfx_draw_point：0-置黑 1-置色 2-异或 3-加色 >=4-Alpha混合
int32_t gfx_font_draw_char(Nano_GFX *gfx, uint32_t font_id, uint32_t codepoint, int32_t x, int32_t y_top,
                           uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);

// 测量一行文本的渲染总宽度（逐字符实际宽度求和）
int32_t gfx_font_measure_text(uint32_t font_id, wchar_t *line);

// 绘制一行文本，(x, y_top) 为行框左上角；超宽截断
void gfx_font_draw_text(Nano_GFX *gfx, uint32_t font_id, wchar_t *line, int32_t x, int32_t y_top,
                        uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);

// 绘制一行水平垂直居中的文本，(cx, cy) 为行框中心
void gfx_font_draw_text_centered(Nano_GFX *gfx, uint32_t font_id, wchar_t *line, int32_t cx, int32_t cy,
                                 uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);

/* 显式像素字号接口（px = 8..48，对应矢量字体现栅格化；烧录字模模式下取最接近的字号）。
 * 纯函数式：不改变任何"当前字体"状态，适合标题/数学排版/固定字号的场合。 */
int32_t gfx_font_line_height_px(uint32_t px);
int32_t gfx_font_baseline_px(uint32_t px);
int32_t gfx_font_char_advance_px(uint32_t px, uint32_t codepoint);
int32_t gfx_font_measure_text_px(uint32_t px, wchar_t *line);
int32_t gfx_font_draw_char_px(Nano_GFX *gfx, uint32_t px, uint32_t codepoint, int32_t x, int32_t y_top,
                              uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
void gfx_font_draw_text_px(Nano_GFX *gfx, uint32_t px, wchar_t *line, int32_t x, int32_t y_top,
                           uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
void gfx_font_draw_text_centered_px(Nano_GFX *gfx, uint32_t px, wchar_t *line, int32_t cx, int32_t cy,
                                    uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);

// ----------------------------------------------------------------------------
// 可缩放字形（数学排版用）：同一字模按任意 em 大小、横纵独立拉伸、倾斜（斜体）绘制。
//
// 为什么需要：GUI 只有 12/16px 两套固定字号，而数学公式排版要求
//   · 分式/上下标/根号指数按 TeX 的 D/T/S/SS 四级字号逐级缩小（12px → 8.6px → 6.2px）；
//   · 数学变量用斜体（本字模没有斜体字形，用切变合成）；
//   · 括号/积分号/根号按内容高度纵向拉伸。
// 本组接口把「字模位图 → 任意仿射变换 → 覆盖率双线性重采样（2×2 超采样）」做在图形层，
// 字形数据仍走 alpha 字模缓存，像素不进解释器堆。
//
// 变换（字模单位：1 em = 字模自身尺寸，12px 字体为 12、16px 字体为 16）：
//     scale_x = em * sx / native_size,  scale_y = em * sy / native_size
//     X = pen_x + scale_x * (u + shear * v)      v 为基线上方高度（向上为正）
//     Y = baseline_y - scale_y * v
// 即 sx/sy 是「相对该字号原生宽度/高度」的拉伸系数（1 = 不拉伸），shear 是切变
// （0 = 正体，0.2 ≈ 典型数学斜体）。
// ----------------------------------------------------------------------------

// 该字模的原生字号（em 单位，12 或 16）；非法 font_id 返回 0
float gfx_font_native_size(uint32_t font_id);

// 单字形度量（**字模单位**，调用方自行按 em/native_size 缩放）：
//   adv 笔位步进、asc 基线上方高度、desc 基线下方高度（可为负）、w 位图宽、lsb 左侧留白
// 返回值：1 = 字库中存在该码点，0 = 缺字（此时仅 adv 有效，为回退字符的步进）
int32_t gfx_font_glyph_metrics(uint32_t font_id, uint32_t codepoint,
                               float *adv, float *asc, float *desc, float *w, float *lsb);

// 以 (pen_x, baseline_y) 为笔位/基线绘制单个字形，参数见上方说明；
// bold != 0 时做「右移 0.5px 再描一次」的加粗（矢量粗体，用于 \mathbf）。
// 返回笔位步进宽度（px，已按 scale_x 缩放）；缺字返回 0 且不绘制。
float gfx_font_draw_glyph_scaled(Nano_GFX *gfx, uint32_t font_id, uint32_t codepoint,
                                 float pen_x, float baseline_y, float em,
                                 float sx, float sy, float shear, int32_t bold,
                                 uint8_t red, uint8_t green, uint8_t blue);

// ----------------------------------------------------------------------------
// 以下为 16px alpha 字模（GFX_FONT_ALPHA_16）的兼容接口，
// 实现已迁移到统一字体接口之上，新代码请直接使用 gfx_font_* 系列。
// ----------------------------------------------------------------------------
#define GFX_ALPHA_FONT_LINE_HEIGHT (18)
#define GFX_ALPHA_FONT_BASELINE    (14)
uint8_t gfx_get_glyph_alpha(uint32_t codepoint, uint8_t *alpha,
                            uint8_t *w, uint8_t *h,
                            int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);
int32_t gfx_draw_glyph_alpha(Nano_GFX *gfx, uint32_t codepoint, int32_t pen_x, int32_t baseline_y, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
int32_t gfx_measure_textline_alpha(wchar_t *line);
void gfx_draw_textline_alpha(Nano_GFX *gfx, wchar_t *line, uint32_t x, uint32_t y, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
void gfx_draw_textline_alpha_centered(Nano_GFX *gfx, wchar_t *line, uint32_t cx, uint32_t cy, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
void gfx_draw_textline_centered(Nano_GFX *gfx, wchar_t *line, uint32_t cx, uint32_t cy, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);
void gfx_draw_textline_mini(Nano_GFX *gfx, wchar_t *line, uint32_t x, uint32_t y, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode);

void gfx_draw_busy(Nano_GFX *gfx);

const uint8_t *gfx_get_glyph(Nano_GFX *gfx, uint32_t utf32, uint8_t *font_width, uint8_t *font_height);

void gfx_gamma(Nano_GFX *gfx, float gamma);
void gfx_dithering(Nano_GFX *gfx);

void convert_rgb888_to_rgb565_double(Nano_GFX *gfx, uint8_t *rgb888, int32_t width, int32_t height);

// 读取图像文件的**原始尺寸**（只读文件头，不解码像素；供排版阶段算行高/缩放用）。
// 返回 0 成功、-1 失败（文件不存在/格式不支持）。
int32_t gfx_image_info(const char *img_path, uint32_t *out_width, uint32_t *out_height);

// ===========================================================================
// 帧缓冲**读回**（只读）
//
// 为什么需要：图形层此前只有"写"的通路，Scheme App 看不到屏幕上已经画好的像素，
// 于是"按算法逐像素处理一张底图"这类程序只能把底图像素额外做成数据文件随 App 发布。
// 有了读回，App 可以先把底图用 gfx_draw_image 画上去，再把像素**读回** Scheme 侧
// 自行处理（本工程 app/glass.scm 的液态玻璃就用它按需自建 mip 链）。
//
// 语义：
//   · 颜色一律按 RGB888 三分量返回（RGB565 模式下按 5/6/5 位展开到 0..255）；
//   · 不做裁剪（读取不受 gfx_set_clip 影响）；越界返回 0/-1，不报错。
// ===========================================================================

// 读单像素到 out[0..2]（r,g,b）。成功返回 0；越界返回 -1（out 不变）。
int32_t gfx_read_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y, uint8_t *out);

// 读第 y 行到 out[0 .. width*3)（逐个像素 r,g,b）。成功返回 0；越界返回 -1。
int32_t gfx_read_row(Nano_GFX *gfx, uint32_t y, uint8_t *out);

// 从文件读取图像、缩放到 (width,height) 并绘制（带 LRU 缓存）。
// 返回 0 成功、-1 失败（读文件/解码/分配失败）。
int32_t gfx_draw_image(Nano_GFX *gfx, char *img_path, uint32_t x0, uint32_t y0, uint32_t width, uint32_t height, uint8_t is_force_fetch);

// 从图像文件的**源矩形**裁剪并缩放到目标矩形绘制（RGB 直写，语义同 gfx_draw_image：
// 保留 alpha 通道但按 RGB 落屏，适合不透明图块/预叠底色的精灵）。
// 整张图解码一次常驻图集缓存（按路径 LRU，与 gfx_draw_image 的缩放结果缓存独立），
// 之后每次调用只做源矩形裁剪与缩放，不再读文件/解码。
// 源矩形越界自动裁剪到原图边界；目标矩形越界自动裁剪到屏幕边界。
// 返回 0 成功、-1 失败（参数非法/读文件/解码失败/源矩形为空）。
int32_t gfx_draw_image_region(Nano_GFX *gfx, const char *img_path,
                              int32_t src_x, int32_t src_y, int32_t src_w, int32_t src_h,
                              int32_t dst_x, int32_t dst_y, int32_t dst_w, int32_t dst_h);

// 高度场折射绘制（水波/水面波纹）：图像先缩放到 (width,height)，再按 gw×gh 的**高度场**
// （水位/振幅栅格，行优先，0 = 平静；数值为 0 时原样输出）对每个目标像素做折射位移：
//     src = dst - strength · ∇h       （∇h 为逐格中心差分，双线性插值到像素）
// 偏移由水面**法向**（即高度场梯度）决定，故对从波源外扩的圆形波纹，折射纹样
// **圆形对称于波源**，与波源在屏幕何处无关（不能用"以矩形中心为原点的径向缩放"，
// 那会把位移锛在画面中心上，波纹再圆也会被拉成非对称形变）。
// 位移栅格不必与目标尺寸成整数倍关系（按格中心双线性插值到像素）；纹理采样为
// 双线性过滤；缓存/失败语义同 gfx_draw_image。
int32_t gfx_draw_image_refract(Nano_GFX *gfx, char *img_path, uint32_t x0, uint32_t y0,
                               uint32_t width, uint32_t height,
                               uint32_t grid_w, uint32_t grid_h,
                               const float *hgt, float strength);

void gfx_draw_image_buffer(Nano_GFX *gfx, uint8_t *img_buffer, uint32_t buffer_size, uint32_t x0, uint32_t y0, uint32_t width, uint32_t height);

// 从内存缓冲区解码图像为 RGBA 四通道像素（不缩放、不绘制）
// img_buffer: 包含图像文件数据的内存缓冲区（如 PNG/JPG/BMP 等格式）
// buffer_size: 缓冲区的字节长度
// out_width, out_height: 输出图像原始宽高
// 返回值: 解码后的 RGBA 像素缓冲区（platform_malloc 分配，调用者负责 free）；失败返回 NULL
uint8_t *gfx_decode_image_rgba(uint8_t *img_buffer, uint32_t buffer_size, int32_t *out_width, int32_t *out_height);

// 等比“覆盖”解码尺寸：给定原图（仅读头部，不解码像素）与目标矩形 target_w×target_h，
// 返回**保持原图宽高比**、以最小放大倍数覆盖目标矩形所需的解码尺寸（*out_w ≥ target_w
// 且 *out_h ≥ target_h）。调用方据此分配 RGB888 缓冲区，用 gfx_decode_image_buffer 解码到
// 该尺寸，再用 gfx_draw_rgb888_buffer_region 居中裁剪出目标矩形——即“等比铺满 + 居中”，
// 与“拉伸铺满”（直接把 req 宽高设为目标矩形）相对。
// 返回 0 成功、-1 失败（参数非法/头部解析失败）。
int32_t gfx_image_cover_size(const uint8_t *img_buffer, uint32_t buffer_size,
                            uint32_t target_w, uint32_t target_h,
                            uint32_t *out_w, uint32_t *out_h);

int32_t gfx_decode_image_buffer(uint8_t *img_buffer, uint32_t buffer_size, uint32_t req_width, uint32_t req_height, uint8_t *out_rgb888, uint32_t *out_width, uint32_t *out_height);

void gfx_draw_rgb888_buffer(Nano_GFX *gfx, uint8_t *rgb888_buffer, uint32_t img_width, uint32_t img_height, uint32_t x0, uint32_t y0);

// 把 RGB888 缓冲区中的一块子矩形 ([src_x,src_y) 起，宽 width 高 height) 画到目标位置
// (x0,y0)，源矩形/目标矩形都自动裁剪到缓冲区/屏幕边界（不放大、不缩小，逐像素拷贝）。
// gfx_draw_rgb888_buffer 即本函数的 src_x=src_y=0、width=buf_width、height=buf_height 特例。
void gfx_draw_rgb888_buffer_region(Nano_GFX *gfx, const uint8_t *rgb888_buffer,
                                   uint32_t buf_width, uint32_t buf_height,
                                   uint32_t src_x, uint32_t src_y,
                                   uint32_t x0, uint32_t y0,
                                   uint32_t width, uint32_t height);

// ===========================================================================
// 精灵（透明背景贴图）绘制
//
// 与 gfx_draw_image 的分工：后者把图**缩放到目标矩形**、按 RGB 直写（不保留
// alpha，适合照片/插图）；本组函数把图按**原始尺寸**、以 **RGBA alpha 混合**
// 绘制（适合图标/游戏精灵），并带一份 RGBA 解码缓存（键 = 文件路径，LRU 淘汰）。
// 与 ui_icon.c 的 ui_icon_draw_centered / ui_icon_draw_rotated 同一套几何语义
// （居中 / 枢轴=上缘中点旋转），但缓存与实现独立于 UI 层，图形层调用方
// （灵机 App 的 (native Gfx)）无需链接 ui_icon.c。
// 返回 0 成功、-1 失败（文件不存在/解码失败/参数非法）。
// ===========================================================================

// 取精灵原始尺寸（必要时解码并缓存）；返回 0 成功、-1 失败。
int32_t gfx_sprite_info(const char *img_path, int32_t *out_width, int32_t *out_height);

// 以 (cx, cy) 为**中心**绘制精灵（alpha 混合，自动裁剪到屏幕）。
int32_t gfx_draw_sprite(Nano_GFX *gfx, const char *img_path, int32_t cx, int32_t cy);

// 以 (pivot_x, pivot_y) 为**枢轴**（贴图上缘横向中点）旋转 angle_rad 后绘制精灵。
// 逆映射最近邻采样 + alpha 混合；枢轴位置不动，贴图竖直轴线对齐旋转方向
// （与 ui_icon_draw_rotated 完全一致，黄金矿工的钩爪靠它随绳角转动）。
int32_t gfx_draw_sprite_rotated(Nano_GFX *gfx, const char *img_path, int32_t pivot_x, int32_t pivot_y, float angle_rad);

#ifdef __cplusplus
}
#endif

#endif
