// gfx_font_ttf.c - 运行时矢量字体（stb_truetype）字模提供者（实现）
//
// 与 gfx_font_{12,16,18,24,32,36}.c（烧录字模）输出同构的东西：
//   元数据 (w, h, x_offset, y_offset, x_advance) + 每像素 0..15 的 4bpp Alpha 位图，
// 因此 graphics.c 的字形缓存、裁剪、混合、排版公式一行都不用改。
//
// 位图口径与 tools/glyph.html 的提取脚本对齐：
//   x_offset = 位图左缘相对笔位的偏移（可为负）= stbtt 的 box.x0
//   y_offset = 基线到位图顶部的距离（向上为正）  = -box.y0
//   x_advance = ceil(advance_width)（与提取脚本的 ceil(m.width) 一致）
//   8bpp 覆盖率 → 4bpp：q = (v + 16) / 17（与提取脚本 quantize4 完全一致）
//
// 度量（行高/基线）不用 hhea，而是按项目字符集逐字累计墨盒（与 canvas 的
// actualBoundingBoxAscent/Descent 同口径），这样切换矢量字体后行高基线不跳变。
//
// 【字重】Regular / Bold 各一个 face，Bold 懒加载。没有配套 Bold 文件时
// graphics.c 退化为合成粗体；有 Bold 但某码点缺失时本文件回退 Regular 面并就地膨胀。
#define STB_TRUETYPE_IMPLEMENTATION
#include "vendor/stb_truetype.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gfx_font_ttf.h"
#include "font_scale.h"
#include "font_charset.h"
#include "hal_fs.h"
#include "hal_ram.h"
#include "platform.h"

// 单字形最大像素尺寸（超出按缺字处理，避免写爆调用方缓冲）
#define TTF_GLYPH_MAX_W (64)
#define TTF_GLYPH_MAX_H (64)

// 度量缓存：2 个字重 × 若干字号，线性查找即可
#define TTF_METRIC_SLOTS (16)

#define TTF_MAX_FAMILIES (8)
#define TTF_MAX_FILES    (32)
#define TTF_PATH_MAX     (160)
#define TTF_NAME_MAX     (48)
#define TTF_SEL_FILE     PLATFORM_ROOT_DIR "/data/font_ttf.txt"

// 加载真实 Bold 前要求的最小 PSRAM 余量（Bold 子集约 1.6MB；留一点给度量/缓存）。
// 余量不足时直接退合成粗体，避免 8MB PSRAM 机型在「Regular + Bold + 帧缓冲 + 解释器池」
// 叠加时 OOM。可用 -DGFX_TTF_BOLD_MIN_FREE=... 覆盖。
#ifndef GFX_TTF_BOLD_MIN_FREE
#define GFX_TTF_BOLD_MIN_FREE (2u * 1024u * 1024u)
#endif

// ---- 字体 face（每个字重一份） -------------------------------------------
typedef struct {
    uint8_t        *data;      // TTF 文件内容（hal_fs 分配，常驻）
    size_t          size;
    stbtt_fontinfo  font;
    int32_t         offset;
    int32_t         state;     // 0 = 未加载，1 = 就绪，-1 = 加载失败
    char            path[TTF_PATH_MAX];
} Ttf_Face;

static Ttf_Face s_face[GFX_TTF_WEIGHT_COUNT];

// ---- family（同一字体的 Regular/Bold 配对） -------------------------------
typedef struct {
    char    name[TTF_NAME_MAX];              // 显示名（去后缀/字重）
    wchar_t wname[TTF_NAME_MAX];
    char    file[GFX_TTF_WEIGHT_COUNT][TTF_NAME_MAX];   // 原始文件名
    char    path[GFX_TTF_WEIGHT_COUNT][TTF_PATH_MAX];
    uint8_t present[GFX_TTF_WEIGHT_COUNT];   // 文件存在
} Ttf_Family;

static Ttf_Family s_family[TTF_MAX_FAMILIES];
static int32_t    s_family_count = 0;
static int32_t    s_font_selected = -1;      // 展示下标：0 = 预置字库，i>0 = family[i-1]
static int32_t    s_preset_selected = 0;     // 1 = 当前用固件内置的 12/16px 等宽字模

#define TTF_PRESET_NAME "preset"             // 持久化里代表「预置字库」的键

static struct {
    int32_t  weight;                         // 已解析的字重（Bold 不可用时为 Regular）
    uint32_t px;
    int32_t  line_height;
    int32_t  baseline;
    float    scale;
} s_metrics[TTF_METRIC_SLOTS];
static int32_t s_metrics_num = 0;

// ---------------------------------------------------------------------------
// 小工具
// ---------------------------------------------------------------------------
static int32_t weight_index(int32_t weight) {
    if (weight == GFX_TTF_WEIGHT_BOLD) return GFX_TTF_WEIGHT_BOLD;
    return GFX_TTF_WEIGHT_REGULAR;
}

static const char *weight_name(int32_t weight) {
    return (weight == GFX_TTF_WEIGHT_BOLD) ? "Bold" : "Regular";
}

static int ci_eq(const char *a, const char *b) {
    while (*a != '\0' && *b != '\0') {
        char x = *a++;
        char y = *b++;
        if (x >= 'A' && x <= 'Z') x = (char)(x + ('a' - 'A'));
        if (y >= 'A' && y <= 'Z') y = (char)(y + ('a' - 'A'));
        if (x != y) return 0;
    }
    return (*a == '\0' && *b == '\0') ? 1 : 0;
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
void gfx_font_ttf_unload_weight(int32_t weight) {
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
}

void gfx_font_ttf_unload(void) {
    gfx_font_ttf_unload_weight(GFX_TTF_WEIGHT_REGULAR);
    gfx_font_ttf_unload_weight(GFX_TTF_WEIGHT_BOLD);
    s_metrics_num = 0;
}

int32_t gfx_font_ttf_load_weight(int32_t weight, const char *path) {
    size_t size = 0;
    uint8_t *buf = NULL;
    int32_t off;
    Ttf_Face *f;
    char path_copy[TTF_PATH_MAX];

    weight = weight_index(weight);
    f = &s_face[weight];
    if (path == NULL || path[0] == '\0') return -1;
    // 调用方可能传的是 f->path 本身（Bold 懒加载就是），unload 会清空它，先拷出来
    snprintf(path_copy, sizeof(path_copy), "%s", path);
    path = path_copy;

    // 同一个文件已经加载过：直接返回（开机时"懒加载默认字体 + 按持久化选择再选一次"
    // 会重复读 1.6MB，这里短路掉）
    if (f->state == 1 && strcmp(f->path, path) == 0) return 0;

    gfx_font_ttf_unload_weight(weight);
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

int32_t gfx_font_ttf_load(const char *path) {
    return gfx_font_ttf_load_weight(GFX_TTF_WEIGHT_REGULAR, path);
}

int32_t gfx_font_ttf_ensure_loaded(void) {
    if (s_preset_selected) return -1;     // 预置字库：图形层走烧录字模，不碰 TTF
    if (s_face[GFX_TTF_WEIGHT_REGULAR].state != 0) {
        return s_face[GFX_TTF_WEIGHT_REGULAR].state == 1 ? 0 : -1;
    }
    // 懒加载也走"扫描目录 + 按持久化选择"，这样开机早期（fs 尚未 init 完成时）
    // 触发的首次取字不会白读一遍默认字体，之后 ui_app 再调 init_saved() 也不会重复读。
    return gfx_font_ttf_init_saved();
}

int32_t gfx_font_ttf_usable(void) {
    if (s_preset_selected) return 0;      // 预置字库 = 用固件内置字模
    return gfx_font_ttf_ensure_loaded() == 0 ? 1 : 0;
}

int32_t gfx_font_ttf_is_preset(void) {
    return s_preset_selected;
}

int32_t gfx_font_ttf_weight_ready(int32_t weight) {
    Ttf_Face *f;
    weight = weight_index(weight);
    if (weight == GFX_TTF_WEIGHT_REGULAR) {
        return gfx_font_ttf_usable() ? 0 : -1;
    }
    if (s_preset_selected) return -1;
    if (gfx_font_ttf_usable() == 0) return -1;     // 先把 Regular / init_saved 走通
    f = &s_face[GFX_TTF_WEIGHT_BOLD];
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
    if (platform_get_free_heap_size() < GFX_TTF_BOLD_MIN_FREE) {
        f->state = -1;
        printf("[font] PSRAM 余量不足（<%u KB），Bold 改用合成粗体\n",
               (unsigned)(GFX_TTF_BOLD_MIN_FREE / 1024u));
        return -1;
    }
    return gfx_font_ttf_load_weight(GFX_TTF_WEIGHT_BOLD, f->path);
}

int32_t gfx_font_ttf_weight_usable(int32_t weight) {
    return (gfx_font_ttf_weight_ready(weight) == 0) ? 1 : 0;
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
    if (w == GFX_TTF_WEIGHT_BOLD && s_face[GFX_TTF_WEIGHT_BOLD].state != 1) {
        w = GFX_TTF_WEIGHT_REGULAR;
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

    if (s_metrics_num >= TTF_METRIC_SLOTS) s_metrics_num = 0;   // 满了从头再来
    s_metrics[s_metrics_num].weight = w;
    s_metrics[s_metrics_num].px = px;
    s_metrics[s_metrics_num].scale = scale;
    s_metrics[s_metrics_num].baseline = max_asc;
    s_metrics[s_metrics_num].line_height = max_asc + max_desc;
    s_metrics_num++;
    return s_metrics_num - 1;
}

int32_t gfx_font_ttf_line_height_w(int32_t weight, uint32_t px) {
    int32_t i;
    if (gfx_font_ttf_usable() == 0) return 0;
    if (weight_index(weight) == GFX_TTF_WEIGHT_BOLD) {
        (void)gfx_font_ttf_weight_ready(GFX_TTF_WEIGHT_BOLD);
    }
    i = metrics_for_px(weight, px);
    return s_metrics[i].line_height;
}

int32_t gfx_font_ttf_baseline_w(int32_t weight, uint32_t px) {
    int32_t i;
    if (gfx_font_ttf_usable() == 0) return 0;
    if (weight_index(weight) == GFX_TTF_WEIGHT_BOLD) {
        (void)gfx_font_ttf_weight_ready(GFX_TTF_WEIGHT_BOLD);
    }
    i = metrics_for_px(weight, px);
    return s_metrics[i].baseline;
}

int32_t gfx_font_ttf_line_height(uint32_t px) {
    return gfx_font_ttf_line_height_w(GFX_TTF_WEIGHT_REGULAR, px);
}

int32_t gfx_font_ttf_baseline(uint32_t px) {
    return gfx_font_ttf_baseline_w(GFX_TTF_WEIGHT_REGULAR, px);
}

// ---------------------------------------------------------------------------
// 取字形
// ---------------------------------------------------------------------------
uint8_t gfx_font_ttf_get_glyph_w(int32_t weight, uint32_t px, uint32_t codepoint, uint8_t *alpha,
                                 uint8_t *w, uint8_t *h,
                                 int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    int32_t mi, gi, ww, fallback = 0;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int32_t gw, gh, advance;
    float scale;
    int adv_raw = 0, lsb_raw = 0;
    Ttf_Face *f;

    if (gfx_font_ttf_usable() == 0) return 0;
    ww = weight_index(weight);
    if (ww == GFX_TTF_WEIGHT_BOLD) {
        if (gfx_font_ttf_weight_ready(GFX_TTF_WEIGHT_BOLD) != 0) {
            ww = GFX_TTF_WEIGHT_REGULAR;      // 没有真实 Bold：由图形层做合成粗体
        }
    }
    if (charset_has(codepoint) == 0) return 0;              // 字符集之外：按缺字处理

    f = &s_face[ww];
    gi = stbtt_FindGlyphIndex(&f->font, (int)codepoint);
    // 真实 Bold 缺该码点：回退 Regular 面，并对该字就地膨胀（图形层不知道这件事）
    if (gi == 0 && ww == GFX_TTF_WEIGHT_BOLD && s_face[GFX_TTF_WEIGHT_REGULAR].state == 1) {
        ww = GFX_TTF_WEIGHT_REGULAR;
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
    if (gw > TTF_GLYPH_MAX_W || gh > TTF_GLYPH_MAX_H) {      // 超大字号：不画（安全兜底）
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

uint8_t gfx_font_ttf_get_glyph(uint32_t px, uint32_t codepoint, uint8_t *alpha,
                               uint8_t *w, uint8_t *h,
                               int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    return gfx_font_ttf_get_glyph_w(GFX_TTF_WEIGHT_REGULAR, px, codepoint, alpha, w, h,
                                    x_offset, y_offset, x_advance);
}

// ---------------------------------------------------------------------------
// 字体选择：扫描 font/ 目录（family + 字重配对） + 持久化当前选择
// ---------------------------------------------------------------------------
// graphics.c 提供：切换字体后必须作废字形缓存（缓存键是取字函数指针，不含文件路径）
void gfx_glyph_cache_flush(void);

static int name_ends_with_ttf(const char *n) {
    size_t len = strlen(n);
    if (len < 5) return 0;
    return (n[len - 4] == '.' &&
            (n[len - 3] == 't' || n[len - 3] == 'T') &&
            (n[len - 2] == 't' || n[len - 2] == 'T') &&
            (n[len - 1] == 'f' || n[len - 1] == 'F')) ? 1 : 0;
}

// 解析文件名：
//   MiSans-Regular-subset.ttf → family "MiSans", weight Regular
//   MiSans-Bold-subset.ttf    → family "MiSans", weight Bold
//   YaHeiConsolas-Regular-subset.ttf → family "YaHeiConsolas", Regular
//   mashanzheng.ttf           → family "mashanzheng", Regular（未知字重按 Regular）
// 只把 Regular/Bold 当字重 token；Medium/Light 等仍留在 family 名里，避免误配对。
static void parse_family_weight(const char *file, char *family, size_t fam_n, int32_t *weight) {
    char stem[TTF_NAME_MAX];
    size_t len;
    int32_t sep = -1;
    int32_t i;

    snprintf(stem, sizeof(stem), "%s", file);
    len = strlen(stem);
    if (len > 4 && name_ends_with_ttf(stem)) stem[len -= 4] = '\0';
    // 本项目子集统一带 "-subset" 后缀（大小写按项目约定保持小写）
    if (len > 7 && strncmp(stem + len - 7, "-subset", 7) == 0) stem[len -= 7] = '\0';

    for (i = 0; stem[i] != '\0'; i++) {
        if (stem[i] == '-' || stem[i] == '_' || stem[i] == ' ') sep = i;
    }
    *weight = GFX_TTF_WEIGHT_REGULAR;
    if (sep >= 0) {
        const char *tok = stem + sep + 1;
        if (ci_eq(tok, "regular") || ci_eq(tok, "normal")) {
            stem[sep] = '\0';
            *weight = GFX_TTF_WEIGHT_REGULAR;
        }
        else if (ci_eq(tok, "bold")) {
            stem[sep] = '\0';
            *weight = GFX_TTF_WEIGHT_BOLD;
        }
    }
    snprintf(family, fam_n, "%s", stem);
}

static int32_t find_family(const char *name) {
    int32_t i;
    for (i = 0; i < s_family_count; i++) {
        if (strcmp(s_family[i].name, name) == 0) return i;
    }
    return -1;
}

static int32_t family_new(const char *name) {
    int32_t j, p;
    if (s_family_count >= TTF_MAX_FAMILIES) return -1;
    // 按显示名升序插入（字体数量极少）
    j = s_family_count;
    while (j > 0 && strcmp(s_family[j - 1].name, name) > 0) {
        s_family[j] = s_family[j - 1];
        j--;
    }
    memset(&s_family[j], 0, sizeof(s_family[j]));
    snprintf(s_family[j].name, sizeof(s_family[j].name), "%s", name);
    for (p = 0; p + 1 < TTF_NAME_MAX && name[p] != '\0'; p++) {
        s_family[j].wname[p] = (wchar_t)(unsigned char)name[p];
    }
    s_family[j].wname[p] = L'\0';
    s_family_count++;
    return j;
}

int32_t gfx_font_ttf_scan(void) {
    hal_fs_entry_t ents[TTF_MAX_FILES];
    int32_t n, i, k;

    s_family_count = 0;
    n = list_entries(GFX_FONT_TTF_DIR, ents, TTF_MAX_FILES);
    if (n < 0) return 0;
    for (i = 0; i < n; i++) {
        char family[TTF_NAME_MAX];
        char file[TTF_NAME_MAX];
        int32_t weight, fi;

        if (ents[i].is_dir || !name_ends_with_ttf(ents[i].name)) continue;
        snprintf(file, sizeof(file), "%s", ents[i].name);
        parse_family_weight(file, family, sizeof(family), &weight);
        if (family[0] == '\0') continue;

        fi = find_family(family);
        if (fi < 0) fi = family_new(family);
        if (fi < 0) continue;

        if (s_family[fi].present[weight]) {
            // 同 family 同字重的重复文件：保留先扫描到的，日志提示
            printf("[font] 忽略重复的 %s 字体: %s\n", weight_name(weight), file);
            continue;
        }
        snprintf(s_family[fi].file[weight], TTF_NAME_MAX, "%s", file);
        snprintf(s_family[fi].path[weight], TTF_PATH_MAX, "%s/%s", GFX_FONT_TTF_DIR, file);
        s_family[fi].present[weight] = 1;
    }
    for (k = 0; k < n; k++) {
        if (ents[k].name != NULL) free(ents[k].name);
    }

    // 只有 Bold 没有 Regular 的 family：把 Bold 文件当 Regular 用（Bold 面不再单独加载）
    for (i = 0; i < s_family_count; i++) {
        Ttf_Family *f = &s_family[i];
        if (!f->present[GFX_TTF_WEIGHT_REGULAR] && f->present[GFX_TTF_WEIGHT_BOLD]) {
            memcpy(f->file[GFX_TTF_WEIGHT_REGULAR], f->file[GFX_TTF_WEIGHT_BOLD], TTF_NAME_MAX);
            memcpy(f->path[GFX_TTF_WEIGHT_REGULAR], f->path[GFX_TTF_WEIGHT_BOLD], TTF_PATH_MAX);
            f->present[GFX_TTF_WEIGHT_REGULAR] = 1;
            f->present[GFX_TTF_WEIGHT_BOLD] = 0;
        }
    }
    return s_family_count;
}

int32_t gfx_font_ttf_count(void) {
    (void)gfx_font_ttf_scan();
    return s_family_count + 1;            // +1 = 永远存在的「预置字库」项
}

const wchar_t *gfx_font_ttf_display_name(int32_t idx) {
    if (idx == 0) return L"预置字库";
    if (idx < 1 || idx > s_family_count) return L"";
    return s_family[idx - 1].wname;
}

int32_t gfx_font_ttf_family_has_bold(int32_t idx) {
    if (idx < 1 || idx > s_family_count) return 0;
    return s_family[idx - 1].present[GFX_TTF_WEIGHT_BOLD] ? 1 : 0;
}

int32_t gfx_font_ttf_selected(void) {
    return s_font_selected;
}

// 持久化：一行键名（Regular 文件名，或 "preset" 表示预置字库）
static void font_select_save_name(const char *key) {
    char text[TTF_NAME_MAX + 8];
    int32_t n;
    extern void am_native_fs_on_write(const char *path, const uint8_t *data, size_t size)
        __attribute__((weak));
    if (key == NULL || key[0] == '\0') return;
    n = snprintf(text, sizeof(text), "%s\n", key);
    if (n <= 0) return;
    (void)platform_mkdir(PLATFORM_ROOT_DIR "/data");
    if (platform_write_buffer_to_file(TTF_SEL_FILE, (const uint8_t *)text, (size_t)n) != 0) return;
    if (am_native_fs_on_write) am_native_fs_on_write(TTF_SEL_FILE, (const uint8_t *)text, (size_t)n);
}

static int32_t font_select_load_name(char *out, size_t n) {
    uint8_t *buf = NULL;
    size_t size = 0;
    if (platform_read_file_to_buffer(TTF_SEL_FILE, &buf, &size) != 0 || buf == NULL) return -1;
    {
        size_t k = 0;
        while (k + 1 < n && k < size && buf[k] != '\n' && buf[k] != '\r' && buf[k] != '\0') {
            out[k] = (char)buf[k];
            k++;
        }
        out[k] = '\0';
    }
    free(buf);
    return (out[0] != '\0') ? 0 : -1;
}

int32_t gfx_font_ttf_select(int32_t idx) {
    Ttf_Family *f;

    if (idx < 0 || idx > s_family_count) return -1;

    // ---- 预置字库（固件内置 12px/16px 等宽字模）：不加载任何文件 ----
    if (idx == 0) {
        if (s_preset_selected) return 0;
        gfx_font_ttf_unload();            // 释放 TTF 缓冲
        s_preset_selected = 1;
        s_font_selected = 0;
        font_scale_lock(1);               // 三档固定 12/12/16，且不响应用户调节
        gfx_glyph_cache_flush();          // 字形来源变了：缓存作废
        font_select_save_name(TTF_PRESET_NAME);
        printf("[font] 使用预置字库（内置 12/16px 等宽字模）\n");
        return 0;
    }

    // ---- 文件字体 ----
    f = &s_family[idx - 1];
    if (!f->present[GFX_TTF_WEIGHT_REGULAR]) return -1;
    // 已经是这个 family 且 Regular 已加载：不重复读盘/清缓存/写盘（开机时 init_saved 会被调用两次）
    if (!s_preset_selected && idx == s_font_selected &&
        s_face[GFX_TTF_WEIGHT_REGULAR].state == 1) {
        return 0;
    }

    gfx_font_ttf_unload();
    if (gfx_font_ttf_load_weight(GFX_TTF_WEIGHT_REGULAR, f->path[GFX_TTF_WEIGHT_REGULAR]) != 0) {
        return -1;
    }
    // Bold 只登记路径，首次用到时懒加载；LLOS_FONT_BOLD=0 时连路径都不登记
#if LLOS_FONT_BOLD
    if (f->present[GFX_TTF_WEIGHT_BOLD]) {
        snprintf(s_face[GFX_TTF_WEIGHT_BOLD].path, TTF_PATH_MAX, "%s",
                 f->path[GFX_TTF_WEIGHT_BOLD]);
    }
#endif
    s_preset_selected = 0;
    s_font_selected = idx;
    font_scale_lock(0);                   // 回到"按分辨率预置 + 用户可调"
    gfx_glyph_cache_flush();              // 换了字体/字号来源：缓存里的字形全部作废
    font_select_save_name(f->file[GFX_TTF_WEIGHT_REGULAR]);
    printf("[font] 使用字体: %s（Regular%s）\n", f->name,
           f->present[GFX_TTF_WEIGHT_BOLD] ? " + Bold" : "，无配套 Bold");
    return 0;
}

int32_t gfx_font_ttf_init_saved(void) {
    char saved[TTF_NAME_MAX];
    int32_t i, idx = -1;

    (void)gfx_font_ttf_scan();

    // 1) 有持久化的选择：按键名还原（"preset" = 预置字库，否则按 family 名 /
    //    Regular/Bold 文件名匹配；旧版本存的是文件名，这里保持兼容）
    if (font_select_load_name(saved, sizeof(saved)) == 0) {
        if (strcmp(saved, TTF_PRESET_NAME) == 0) return gfx_font_ttf_select(0);
        for (i = 0; i < s_family_count; i++) {
            Ttf_Family *f = &s_family[i];
            if (strcmp(f->name, saved) == 0 ||
                strcmp(f->file[GFX_TTF_WEIGHT_REGULAR], saved) == 0 ||
                strcmp(f->file[GFX_TTF_WEIGHT_BOLD], saved) == 0) {
                idx = i + 1;
                break;
            }
        }
        if (idx > 0) return gfx_font_ttf_select(idx);
    }

    // 2) 没有持久化（首次开机/存档丢失）：
    //    320x240 基本分辨率 → 默认用预置字库（这是该分辨率下的标准字体）；
    //    **Nano-WASM-GUI 例外**：一律用目录里的矢量字体——首屏要大字时间（32~48px），
    //    而预置字库只有 12/16px 字模、且首屏不允许做字形缩放，画不出来；
    //    其它分辨率 → 用目录里第一个 family（小字号在高 DPI 屏上太糊）。
#if !defined(NANO_WASM_GUI)
    if (SCREEN_WIDTH == 320 && SCREEN_HEIGHT == 240) {
        return gfx_font_ttf_select(0);
    }
#endif
    if (s_family_count > 0) return gfx_font_ttf_select(1);

    // 3) 目录不可用：退回内置默认路径，失败则回落烧录字模
    gfx_font_ttf_unload();
    if (gfx_font_ttf_load_weight(GFX_TTF_WEIGHT_REGULAR, GFX_FONT_TTF_DEFAULT_PATH) != 0) {
        return -1;
    }
#if LLOS_FONT_BOLD
    snprintf(s_face[GFX_TTF_WEIGHT_BOLD].path, TTF_PATH_MAX, "%s", GFX_FONT_TTF_BOLD_PATH);
#endif
    s_preset_selected = 0;
    s_font_selected = -1;
    font_scale_lock(0);
    return 0;
}

// ---------------------------------------------------------------------------
// 逐像素字号 × 字重的 thunk（8..48，覆盖 font_scale 的全部取值域）
//
// 为什么要有 thunk：图形层的字形缓存以「取字函数指针」作为字体身份，缓存键是
// (函数指针, 码点)。给每个 (px, weight) 生成一个独立 thunk，函数指针本身就把字号
// 与字重编码进去，于是缓存天然按字号/字重区分——用户运行时改档位或加粗后不会误用
// 别的字形，也不需要给缓存结构加字段。
// ---------------------------------------------------------------------------
#define TTF_THUNK(name, weight, px) \
    static uint8_t name(uint32_t codepoint, uint8_t *alpha, \
                        uint8_t *w, uint8_t *h, \
                        int8_t *x_offset, int8_t *y_offset, \
                        uint8_t *x_advance) { \
        return gfx_font_ttf_get_glyph_w((weight), (uint32_t)(px), codepoint, alpha, w, h, \
                                        x_offset, y_offset, x_advance); \
    }

#define TTF_THUNK_PAIR(px) \
    TTF_THUNK(ttf_fetch_r_##px, GFX_TTF_WEIGHT_REGULAR, px) \
    TTF_THUNK(ttf_fetch_b_##px, GFX_TTF_WEIGHT_BOLD, px)

TTF_THUNK_PAIR(8)
TTF_THUNK_PAIR(9)
TTF_THUNK_PAIR(10)
TTF_THUNK_PAIR(11)
TTF_THUNK_PAIR(12)
TTF_THUNK_PAIR(13)
TTF_THUNK_PAIR(14)
TTF_THUNK_PAIR(15)
TTF_THUNK_PAIR(16)
TTF_THUNK_PAIR(17)
TTF_THUNK_PAIR(18)
TTF_THUNK_PAIR(19)
TTF_THUNK_PAIR(20)
TTF_THUNK_PAIR(21)
TTF_THUNK_PAIR(22)
TTF_THUNK_PAIR(23)
TTF_THUNK_PAIR(24)
TTF_THUNK_PAIR(25)
TTF_THUNK_PAIR(26)
TTF_THUNK_PAIR(27)
TTF_THUNK_PAIR(28)
TTF_THUNK_PAIR(29)
TTF_THUNK_PAIR(30)
TTF_THUNK_PAIR(31)
TTF_THUNK_PAIR(32)
TTF_THUNK_PAIR(33)
TTF_THUNK_PAIR(34)
TTF_THUNK_PAIR(35)
TTF_THUNK_PAIR(36)
TTF_THUNK_PAIR(37)
TTF_THUNK_PAIR(38)
TTF_THUNK_PAIR(39)
TTF_THUNK_PAIR(40)
TTF_THUNK_PAIR(41)
TTF_THUNK_PAIR(42)
TTF_THUNK_PAIR(43)
TTF_THUNK_PAIR(44)
TTF_THUNK_PAIR(45)
TTF_THUNK_PAIR(46)
TTF_THUNK_PAIR(47)
TTF_THUNK_PAIR(48)

#define TTF_PX_COUNT (FONT_SCALE_MAX_PX - FONT_SCALE_MIN_PX + 1)

static const Gfx_Font_Fetch_Fn s_ttf_by_px[GFX_TTF_WEIGHT_COUNT][TTF_PX_COUNT] = {
    {
        ttf_fetch_r_8, ttf_fetch_r_9, ttf_fetch_r_10, ttf_fetch_r_11, ttf_fetch_r_12, ttf_fetch_r_13, ttf_fetch_r_14, ttf_fetch_r_15, ttf_fetch_r_16, ttf_fetch_r_17, ttf_fetch_r_18, ttf_fetch_r_19, ttf_fetch_r_20, ttf_fetch_r_21, ttf_fetch_r_22, ttf_fetch_r_23, ttf_fetch_r_24, ttf_fetch_r_25, ttf_fetch_r_26, ttf_fetch_r_27, ttf_fetch_r_28, ttf_fetch_r_29, ttf_fetch_r_30, ttf_fetch_r_31, ttf_fetch_r_32, ttf_fetch_r_33, ttf_fetch_r_34, ttf_fetch_r_35, ttf_fetch_r_36, ttf_fetch_r_37, ttf_fetch_r_38, ttf_fetch_r_39, ttf_fetch_r_40, ttf_fetch_r_41, ttf_fetch_r_42, ttf_fetch_r_43, ttf_fetch_r_44, ttf_fetch_r_45, ttf_fetch_r_46, ttf_fetch_r_47, ttf_fetch_r_48
    },
    {
        ttf_fetch_b_8, ttf_fetch_b_9, ttf_fetch_b_10, ttf_fetch_b_11, ttf_fetch_b_12, ttf_fetch_b_13, ttf_fetch_b_14, ttf_fetch_b_15, ttf_fetch_b_16, ttf_fetch_b_17, ttf_fetch_b_18, ttf_fetch_b_19, ttf_fetch_b_20, ttf_fetch_b_21, ttf_fetch_b_22, ttf_fetch_b_23, ttf_fetch_b_24, ttf_fetch_b_25, ttf_fetch_b_26, ttf_fetch_b_27, ttf_fetch_b_28, ttf_fetch_b_29, ttf_fetch_b_30, ttf_fetch_b_31, ttf_fetch_b_32, ttf_fetch_b_33, ttf_fetch_b_34, ttf_fetch_b_35, ttf_fetch_b_36, ttf_fetch_b_37, ttf_fetch_b_38, ttf_fetch_b_39, ttf_fetch_b_40, ttf_fetch_b_41, ttf_fetch_b_42, ttf_fetch_b_43, ttf_fetch_b_44, ttf_fetch_b_45, ttf_fetch_b_46, ttf_fetch_b_47, ttf_fetch_b_48
    }
};

Gfx_Font_Fetch_Fn gfx_font_ttf_fetch_for_px_w(uint32_t px, int32_t weight) {
    int32_t idx;
    int32_t w = weight_index(weight);
    if (gfx_font_ttf_usable() == 0) return NULL;
    if (w == GFX_TTF_WEIGHT_BOLD && gfx_font_ttf_weight_ready(GFX_TTF_WEIGHT_BOLD) != 0) {
        return NULL;                      // 没有真实 Bold：调用方退合成粗体
    }
    idx = (int32_t)px - FONT_SCALE_MIN_PX;
    if (idx < 0 || idx >= TTF_PX_COUNT) return NULL;
    return s_ttf_by_px[w][idx];
}

Gfx_Font_Fetch_Fn gfx_font_ttf_fetch_for_px(uint32_t px) {
    return gfx_font_ttf_fetch_for_px_w(px, GFX_TTF_WEIGHT_REGULAR);
}
