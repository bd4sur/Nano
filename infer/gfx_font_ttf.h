// gfx_font_ttf.h - 运行时矢量字体（stb_truetype）字模提供者
//
// 【为什么】原先把字模（4bpp RLE 位图 + 稀疏索引）直接烧进固件：12/16px 两套就占
// 1.5MB，24/32px 再各占 1.6/2.6MB，字号一多就撑爆 Flash（ESP32 6.25MiB 的 APP 分区
// 放不下 18/24/32/36 四套）。改为：**字符集范围内**的矢量字体（MiSans 子集 TTF，
// 1.6MB）放进文件系统，运行时用 stb_truetype 现取现栅格化，4bpp 量化后喂给既有
// 图形层——绘图 API、字形缓存、排版公式全部不变。
//
// 【字符集】项目字符集固定为 7540 个码点（与字模提取脚本同源，见 font_charset.h）：
//   * 覆盖判定：码点不在表内一律按「缺字」处理（走既有 '?' 回退）；
//   * 度量计算：各字号的基线/行高由本表的墨盒范围算出（与 glyph.html 提取口径一致）。
//
// 【字重】一个 family 最多两个 face：Regular / Bold。字体目录里的文件按文件名配对：
//     MiSans-Regular-subset.ttf  +  MiSans-Bold-subset.ttf  →  family "MiSans"
//   * 设置页只列 family；字重由调用方用 font id 的 0x400 位选择（GFX_FONT_BOLD）；
//   * Bold face 懒加载；没有配套 Bold 时图形层退化为合成粗体；
//   * 度量按字重分别计算（Bold 的行高/基线通常比 Regular 大 1~8px），混排由排版层
//     用「公共基线」对齐，Regular 单独排版时行高完全不变。
//
// 【回落】TTF 加载失败（文件缺失/格式错误）时 gfx_font_ttf_usable() 返回 0，
//   graphics.c 自动回落到烧录字模，行为与改造前完全一致。
//
// 【线程】与 alpha 字形缓存同一前提：只在 Core0 渲染任务上使用，无锁。
#ifndef GFX_FONT_TTF_H
#define GFX_FONT_TTF_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// 1 = 启用矢量字体通路（默认开）；0 = 完全走烧录字模（等同改造前）
#ifndef LLOS_FONT_TTF
#define LLOS_FONT_TTF (1)
#endif

// 1 = 仍编入烧录字模（作为矢量字体加载失败时的回落）；
// 0 = 完全不编入烧录字模（固件里不含任何字形数据，字模全部来自文件系统的矢量字体）。
//    此时 gfx_font_{12,16,18,24,32,36}.c 一律编译成「全部缺字」的空桩。
#ifndef LLOS_FONT_BAKED
#define LLOS_FONT_BAKED (1)
#endif

// 1 = 允许加载配套 Bold face（真实粗体）；0 = 只用合成粗体（省 1.5MB PSRAM）。
// 8MB PSRAM 的 ESP32 可以按需关掉；WASM/Linux/大内存 P4 保持 1。
#ifndef LLOS_FONT_BOLD
#define LLOS_FONT_BOLD (1)
#endif

// 字体目录（用户可放入多个 *-subset.ttf，设置页可选；Regular/Bold 自动配对）
#define GFX_FONT_TTF_DIR PLATFORM_ROOT_DIR "/font"

// 默认字体文件（相对 PLATFORM_ROOT_DIR；由 tools/gen_font_subset.py 生成，
// build_wasm_gui.sh 会把它拷到资源目录的 font/ 下，并作为 p1 资源随页面加载）
#define GFX_FONT_TTF_DEFAULT_PATH PLATFORM_ROOT_DIR "/font/MiSans-Regular-subset.ttf"
#define GFX_FONT_TTF_BOLD_PATH    PLATFORM_ROOT_DIR "/font/MiSans-Bold-subset.ttf"

// ---- 字重 ------------------------------------------------------------------
typedef enum {
    GFX_TTF_WEIGHT_REGULAR = 0,
    GFX_TTF_WEIGHT_BOLD = 1,
    GFX_TTF_WEIGHT_COUNT
} gfx_ttf_weight_t;

// 加载字体文件（幂等；成功返回 0）。buffer 由 hal_fs 分配到 PSRAM 并常驻。
// 旧接口 = 加载 Regular face。
int32_t gfx_font_ttf_load(const char *path);

// 按字重加载（weight = GFX_TTF_WEIGHT_*）。Bold 失败只影响粗体，Regular 不受影响。
int32_t gfx_font_ttf_load_weight(int32_t weight, const char *path);

// 懒加载默认字体（内部只尝试一次；失败后保持失败态，可用 gfx_font_ttf_load 强制重试）
int32_t gfx_font_ttf_ensure_loaded(void);

// 1 = 字体已就绪（可用矢量通路；Regular）
int32_t gfx_font_ttf_usable(void);

// 1 = 指定字重当前可用（Bold 会触发一次懒加载；失败后本 family 生命周期内不再重试）
int32_t gfx_font_ttf_weight_usable(int32_t weight);

// 尝试让指定字重就绪（0 = 成功；-1 = 无文件/加载失败）。Bold 用于首次查询时懒加载。
int32_t gfx_font_ttf_weight_ready(int32_t weight);

// 释放字体缓冲（调试/切换字体用；释放后需重新 load）
void gfx_font_ttf_unload(void);
void gfx_font_ttf_unload_weight(int32_t weight);

// 字体整体度量：按字符集逐字累计墨盒得到（与字模提取同口径），结果按 (weight, px) 缓存。
// Bold 不可用时自动回落到 Regular 度量（合成粗体不改变行高/基线）。
int32_t gfx_font_ttf_line_height(uint32_t px);
int32_t gfx_font_ttf_baseline(uint32_t px);
int32_t gfx_font_ttf_line_height_w(int32_t weight, uint32_t px);
int32_t gfx_font_ttf_baseline_w(int32_t weight, uint32_t px);

// 取一个字形（px 为 em 像素尺寸）：元数据 + 4bpp Alpha 位图（每字节一个像素，取值 0..15）
// 签名与 graphics.c 的 Gfx_Font_Get_Glyph_Fn 一致（多一个 weight/px 前置参数）。
// alpha 传 NULL 时只取元数据。返回 0 表示字符不在字符集/字库中。
// Bold 面缺该码点时回退 Regular 面并在输出缓冲里就地做 1px 横向膨胀。
uint8_t gfx_font_ttf_get_glyph(uint32_t px, uint32_t codepoint, uint8_t *alpha,
                               uint8_t *w, uint8_t *h,
                               int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);
uint8_t gfx_font_ttf_get_glyph_w(int32_t weight, uint32_t px, uint32_t codepoint, uint8_t *alpha,
                                 uint8_t *w, uint8_t *h,
                                 int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);

// 取字函数指针类型（与 graphics.c 内部的 Gfx_Font_Get_Glyph_Fn 同构）
typedef uint8_t (*Gfx_Font_Fetch_Fn)(uint32_t codepoint, uint8_t *alpha,
                                     uint8_t *w, uint8_t *h,
                                     int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);

// ---- 字体选择（设置页用）--------------------------------------------------
// 扫描字体目录下的 *.ttf，按「family + 字重」配对（最多 TTF_MAX_FAMILIES 个 family），
// 返回 family 个数（不含预置字库）。
int32_t gfx_font_ttf_scan(void);
// 可选字体总数 = family 个数 + 1（下标 0 恒为「预置字库」）
int32_t gfx_font_ttf_count(void);
// 第 idx 个 family 的显示名（去 ".ttf"、"-subset"、"-Regular"、"-Bold"；越界返回空串）
const wchar_t *gfx_font_ttf_display_name(int32_t idx);
// idx = 展示下标（1..count-1）；1 = 该 family 有配套 Bold 文件（不代表已加载）
int32_t gfx_font_ttf_family_has_bold(int32_t idx);
// 当前生效的字体下标：0 = 预置字库（固件内置 12/16px 等宽字模），i>0 = 第 i 个 family
int32_t gfx_font_ttf_selected(void);
// 1 = 当前用的是预置字库（此时不加载 TTF，图形层走烧录字模）
int32_t gfx_font_ttf_is_preset(void);
// 切换字体（重新加载 Regular + 作废字形缓存 + 落盘；Bold 保持懒加载）。0 = 成功
int32_t gfx_font_ttf_select(int32_t idx);
// 开机：扫描目录并按持久化的选择加载（无选择则取第一个；目录不可用则退默认路径）
int32_t gfx_font_ttf_init_saved(void);

// 取「指定像素字号 / 字重」的取字函数（8..48 由内部 thunk 表提供；超出范围或字体未就绪返回 NULL）。
// 每个 (px, weight) 对应一个独立函数指针，图形层的字形缓存以它作字体身份，
// 因此天然按字号与字重区分。Bold 不可用时返回 NULL（调用方退合成粗体）。
Gfx_Font_Fetch_Fn gfx_font_ttf_fetch_for_px(uint32_t px);
Gfx_Font_Fetch_Fn gfx_font_ttf_fetch_for_px_w(uint32_t px, int32_t weight);

#ifdef __cplusplus
}
#endif

#endif /* GFX_FONT_TTF_H */
