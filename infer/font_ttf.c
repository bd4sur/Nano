// font_ttf.c - 运行时矢量字体（stb_truetype）字形提供者（实现）
//
// 本模块只负责已加载 face 的文件读取、度量计算与字形栅格化。字体目录扫描、
// family/字重配对、选中项持久化在 font_manager.c；TTF 不可用时由字体管理器
// 回退到三套内嵌字模。
//
// 位图口径与 tools/glyph.html 的提取脚本对齐：
//   x_offset = 位图左缘相对笔位的偏移（可为负）= stbtt 的 box.x0
//   y_offset = 基线到位图顶部的距离（向上为正）  = -box.y0
//   x_advance = ceil(advance_width)
//   8bpp 覆盖率 → 4bpp：q = (v + 16) / 17
//
// 【字重】Regular / Bold 各一个 face，Bold 懒加载。没有配套 Bold 文件时
// 字体管理器退化为合成粗体；有 Bold 但某码点缺失时本模块回退 Regular 面并就地膨胀。
#define STB_TRUETYPE_IMPLEMENTATION
#include "vendor/stb_truetype.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "font_ttf.h"
#include "font_charset.h"
#include "hal_fs.h"
#include "hal_ram.h"
#include "platform.h"

// 单字形最大像素尺寸（超出按缺字处理，避免写爆调用方缓冲）
#define FONT_TTF_GLYPH_MAX_W (64)
#define FONT_TTF_GLYPH_MAX_H (64)

// 度量缓存：2 个字重 × 若干字号，线性查找即可
#define FONT_TTF_METRIC_SLOTS (16)

#define FONT_TTF_PATH_MAX     (160)

// 加载真实 Bold 前要求的最小 PSRAM 余量（Bold 子集约 1.6MB；留一点给度量/缓存）。
// 余量不足时直接退合成粗体，避免 8MB PSRAM 机型在「Regular + Bold + 帧缓冲 + 解释器池」
// 叠加时 OOM。可用 -DFONT_TTF_BOLD_MIN_FREE=... 覆盖。
#ifndef FONT_TTF_BOLD_MIN_FREE
#define FONT_TTF_BOLD_MIN_FREE (2u * 1024u * 1024u)
#endif

// ---- 字体 face（每个字重一份） -------------------------------------------
typedef struct {
    uint8_t        *data;      // TTF 文件内容（hal_fs 分配，常驻）
    size_t          size;
    stbtt_fontinfo  font;
    int32_t         offset;
    int32_t         state;     // 0 = 未加载，1 = 就绪，-1 = 加载失败
    char            path[FONT_TTF_PATH_MAX];
} Ttf_Face;

static Ttf_Face s_face[FONT_WEIGHT_COUNT];

// 字体数据代际：加载/释放都会推进，供图形层字形缓存区分新旧字形。
static uint32_t s_generation = 1;

static struct {
    int32_t  weight;                         // 已解析的字重（Bold 不可用时为 Regular）
    uint32_t px;
    int32_t  line_height;
    int32_t  baseline;
    float    scale;
} s_metrics[FONT_TTF_METRIC_SLOTS];
static int32_t s_metrics_num = 0;

// ---------------------------------------------------------------------------
// 小工具
// ---------------------------------------------------------------------------
static int32_t weight_index(int32_t weight) {
    if (weight == FONT_WEIGHT_BOLD) return FONT_WEIGHT_BOLD;
    return FONT_WEIGHT_REGULAR;
}

static const char *weight_name(int32_t weight) {
    return (weight == FONT_WEIGHT_BOLD) ? "Bold" : "Regular";
}

// 字符集查询（font_charset.h 为升序表）
static int32_t charset_has(uint32_t cp) {
    uint32_t lo = 0, hi = FONT_CHARSET_COUNT;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        uint32_t v = font_charset[mid];
        if (cp < v) hi = mid;
        else if (cp > v) lo = mid + 1;
        else return 1;
    }
    return 0;
}

// 8bpp 覆盖率（0..255）→ 4bpp 量级（0..15），原位量化。
// 注意：图形层的 alpha 缓冲是**每像素 1 字节、取值 0..15**（与烧录字模 RLE 解码后的
// 内存布局一致），不是两像素挤一字节的打包格式，所以这里只做量化、不改布局。
static void alpha8_quantize4(uint8_t *buf, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n; i++) {
        uint8_t q = (uint8_t)(((uint32_t)buf[i] + 16u) / 17u);   // 0..15（与提取脚本一致）
        buf[i] = (q > 15u) ? 15u : q;
    }
}

// 合成粗体（只用于“Bold 面存在但缺该码点”的逐字回退）：原地向右膨胀 1px。
// 必须从右往左扫，否则会把已经加粗的像素继续向右传染。
static void alpha_dilate_right(uint8_t *buf, int32_t w, int32_t h) {
    int32_t j, i;
    for (j = 0; j < h; j++) {
        uint8_t *row = buf + (size_t)j * (size_t)w;
        for (i = w - 1; i > 0; i--) {
            if (row[i - 1] > row[i]) row[i] = row[i - 1];
        }
    }
}

// ---------------------------------------------------------------------------
// 加载 / 释放
// ---------------------------------------------------------------------------
void font_ttf_unload_weight(int32_t weight) {
    Ttf_Face *f;
    weight = weight_index(weight);
    f = &s_face[weight];
    if (f->data != NULL) {
        free(f->data);
        f->data = NULL;
    }
    f->size = 0;
    f->offset = 0;
    f->state = 0;
    f->path[0] = '\0';
    s_metrics_num = 0;
    s_generation++;
}

void font_ttf_unload(void) {
    font_ttf_unload_weight(FONT_WEIGHT_REGULAR);
    font_ttf_unload_weight(FONT_WEIGHT_BOLD);
    s_metrics_num = 0;
}

int32_t font_ttf_load_weight(int32_t weight, const char *path) {
    size_t size = 0;
    uint8_t *buf = NULL;
    int32_t off;
    Ttf_Face *f;
    char path_copy[FONT_TTF_PATH_MAX];

    weight = weight_index(weight);
    f = &s_face[weight];
    if (path == NULL || path[0] == '\0') return -1;
    // 调用方可能传的是 f->path 本身（Bold 懒加载就是），unload 会清空它，先拷出来
    snprintf(path_copy, sizeof(path_copy), "%s", path);
    path = path_copy;

    // 同一个文件已经加载过：直接返回（开机时"懒加载默认字体 + 按持久化选择再选一次"
    // 会重复读 1.6MB，这里短路掉）
    if (f->state == 1 && strcmp(f->path, path) == 0) return 0;

    font_ttf_unload_weight(weight);
    if (platform_read_file_to_buffer(path, &buf, &size) != 0 || buf == NULL || size < 64) {
        if (buf != NULL) free(buf);
        f->state = -1;
        printf("[font] %s 矢量字体加载失败: %s\n", weight_name(weight), path);
        return -1;
    }

    off = stbtt_GetFontOffsetForIndex(buf, 0);
    if (off < 0 || !stbtt_InitFont(&f->font, buf, off)) {
        free(buf);
        f->state = -1;
        printf("[font] 不是可用的 TTF/OTF（%s）: %s\n", weight_name(weight), path);
        return -1;
    }

    f->data = buf;
    f->size = size;
    f->offset = off;
    snprintf(f->path, sizeof(f->path), "%s", path);
    f->state = 1;
    s_metrics_num = 0;
    printf("[font] %s 就绪: %s（%u KB，%d 个字形）\n",
           weight_name(weight), path, (unsigned)(size / 1024), f->font.numGlyphs);
    return 0;
}

// Regular 已加载才可用；初始化/目录扫描/选择由字体管理器完成，这里不递归触发。
int32_t font_ttf_usable(void) {
    return s_face[FONT_WEIGHT_REGULAR].state == 1 ? 1 : 0;
}

int32_t font_ttf_weight_ready(int32_t weight) {
    Ttf_Face *f;
    weight = weight_index(weight);
    if (weight == FONT_WEIGHT_REGULAR) {
        return font_ttf_usable() ? 0 : -1;
    }
    if (font_ttf_usable() == 0) return -1;
    f = &s_face[FONT_WEIGHT_BOLD];
    if (f->state == 1) return 0;
    if (f->state == -1) return -1;                 // 失败一次后本 family 内不再重试
#if !LLOS_FONT_BOLD
    f->state = -1;
    return -1;
#endif
    if (f->path[0] == '\0') {                      // 没有配套 Bold 文件
        f->state = -1;
        return -1;
    }
    if (platform_get_free_heap_size() < FONT_TTF_BOLD_MIN_FREE) {
        f->state = -1;
        printf("[font] PSRAM 余量不足（<%u KB），Bold 改用合成粗体\n",
               (unsigned)(FONT_TTF_BOLD_MIN_FREE / 1024u));
        return -1;
    }
    return font_ttf_load_weight(FONT_WEIGHT_BOLD, f->path);
}

void font_ttf_set_bold_path(const char *path) {
    Ttf_Face *f = &s_face[FONT_WEIGHT_BOLD];
    // 调用方应先在切换 family 时 unload_all；这里只登记懒加载路径。
    f->state = 0;
    f->path[0] = '\0';
#if LLOS_FONT_BOLD
    if (path != NULL && path[0] != '\0') {
        snprintf(f->path, sizeof(f->path), "%s", path);
    }
#else
    (void)path;
    f->state = -1;
#endif
    s_metrics_num = 0;
    s_generation++;
}

uint32_t font_ttf_generation(void) {
    return s_generation;
}

// ---------------------------------------------------------------------------
// 度量：按字符集逐字累计墨盒（与提取脚本口径一致），结果按 (weight, px) 缓存
// ---------------------------------------------------------------------------
static int32_t metrics_for_px(int32_t weight, uint32_t px) {
    uint32_t i;
    int32_t  max_asc = 0, max_desc = 0;
    float    scale;
    int32_t  w = weight_index(weight);
    Ttf_Face *f;

    // Bold 没就绪：用 Regular 度量（合成粗体不改变行高/基线）
    if (w == FONT_WEIGHT_BOLD && s_face[FONT_WEIGHT_BOLD].state != 1) {
        w = FONT_WEIGHT_REGULAR;
    }
    f = &s_face[w];

    if (px == 0) px = 16;
    for (i = 0; i < (uint32_t)s_metrics_num; i++) {
        if (s_metrics[i].weight == w && s_metrics[i].px == px) return (int32_t)i;
    }

    // em 像素尺寸语义（与 CSS px 一致，glyph.html 的提取就是 16px em）
    scale = stbtt_ScaleForMappingEmToPixels(&f->font, (float)px);

    for (i = 0; i < FONT_CHARSET_COUNT; i++) {
        int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        int32_t asc, desc;
        if (stbtt_FindGlyphIndex(&f->font, (int)font_charset[i]) == 0) continue;
        stbtt_GetCodepointBitmapBox(&f->font, (int)font_charset[i], scale, scale, &x0, &y0, &x1, &y1);
        if (x1 <= x0 || y1 <= y0) continue;      // 空白字形（空格等）
        asc = (int32_t)ceilf(-(float)y0);        // 基线上高
        desc = (int32_t)ceilf((float)y1);        // 基线下深
        if (asc > max_asc) max_asc = asc;
        if (desc > max_desc) max_desc = desc;
    }
    // 兜底：字符集全是空白（不该发生）时退回 hhea 的 1/4 升部
    if (max_asc <= 0 && max_desc <= 0) {
        int a = 0, d = 0, g = 0;
        stbtt_GetFontVMetrics(&f->font, &a, &d, &g);
        max_asc = (int32_t)ceilf((float)a * scale);
        max_desc = (int32_t)ceilf(-(float)d * scale);
    }

    if (s_metrics_num >= FONT_TTF_METRIC_SLOTS) s_metrics_num = 0;   // 满了从头再来
    s_metrics[s_metrics_num].weight = w;
    s_metrics[s_metrics_num].px = px;
    s_metrics[s_metrics_num].scale = scale;
    s_metrics[s_metrics_num].baseline = max_asc;
    s_metrics[s_metrics_num].line_height = max_asc + max_desc;
    s_metrics_num++;
    return s_metrics_num - 1;
}

int32_t font_ttf_line_height_w(int32_t weight, uint32_t px) {
    int32_t i;
    if (font_ttf_usable() == 0) return 0;
    if (weight_index(weight) == FONT_WEIGHT_BOLD) {
        (void)font_ttf_weight_ready(FONT_WEIGHT_BOLD);
    }
    i = metrics_for_px(weight, px);
    return s_metrics[i].line_height;
}

int32_t font_ttf_baseline_w(int32_t weight, uint32_t px) {
    int32_t i;
    if (font_ttf_usable() == 0) return 0;
    if (weight_index(weight) == FONT_WEIGHT_BOLD) {
        (void)font_ttf_weight_ready(FONT_WEIGHT_BOLD);
    }
    i = metrics_for_px(weight, px);
    return s_metrics[i].baseline;
}

// ---------------------------------------------------------------------------
// 取字形
// ---------------------------------------------------------------------------
uint8_t font_ttf_get_glyph_w(int32_t weight, uint32_t px, uint32_t codepoint, uint8_t *alpha,
                                 uint8_t *w, uint8_t *h,
                                 int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    int32_t mi, gi, ww, fallback = 0;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int32_t gw, gh, advance;
    float scale;
    int adv_raw = 0, lsb_raw = 0;
    Ttf_Face *f;

    if (font_ttf_usable() == 0) return 0;
    ww = weight_index(weight);
    if (ww == FONT_WEIGHT_BOLD) {
        if (font_ttf_weight_ready(FONT_WEIGHT_BOLD) != 0) {
            ww = FONT_WEIGHT_REGULAR;      // 没有真实 Bold：由图形层做合成粗体
        }
    }
    if (charset_has(codepoint) == 0) return 0;              // 字符集之外：按缺字处理

    f = &s_face[ww];
    gi = stbtt_FindGlyphIndex(&f->font, (int)codepoint);
    // 真实 Bold 缺该码点：回退 Regular 面，并对该字就地膨胀（图形层不知道这件事）
    if (gi == 0 && ww == FONT_WEIGHT_BOLD && s_face[FONT_WEIGHT_REGULAR].state == 1) {
        ww = FONT_WEIGHT_REGULAR;
        f = &s_face[ww];
        gi = stbtt_FindGlyphIndex(&f->font, (int)codepoint);
        fallback = 1;
    }
    if (gi == 0) return 0;

    mi = metrics_for_px(ww, px);
    scale = s_metrics[mi].scale;

    stbtt_GetCodepointHMetrics(&f->font, (int)codepoint, &adv_raw, &lsb_raw);
    advance = (int32_t)ceilf((float)adv_raw * scale);
    if (advance < 1) advance = 1;

    stbtt_GetCodepointBitmapBox(&f->font, (int)codepoint, scale, scale, &x0, &y0, &x1, &y1);
    gw = x1 - x0;
    gh = y1 - y0;
    if (gw < 0) gw = 0;
    if (gh < 0) gh = 0;
    if (gw > FONT_TTF_GLYPH_MAX_W || gh > FONT_TTF_GLYPH_MAX_H) {      // 超大字号：不画（安全兜底）
        gw = gh = 0;
    }

    if (w != NULL) *w = (uint8_t)gw;
    if (h != NULL) *h = (uint8_t)gh;
    if (x_offset != NULL) *x_offset = (int8_t)x0;            // 可为负（左侧出血）
    if (y_offset != NULL) *y_offset = (int8_t)(-y0);         // 基线到位图顶部（向上为正）
    if (x_advance != NULL) *x_advance = (uint8_t)advance;

    if (alpha != NULL && gw > 0 && gh > 0) {
        stbtt_MakeCodepointBitmap(&f->font, alpha, gw, gh, gw, scale, scale, (int)codepoint);
        alpha8_quantize4(alpha, (uint32_t)gw * (uint32_t)gh);
        if (fallback) alpha_dilate_right(alpha, gw, gh);
    }
    return 1;
}
