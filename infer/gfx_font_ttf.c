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
#include "platform.h"

// 单字形最大像素尺寸（超出按缺字处理，避免写爆调用方缓冲）
#define TTF_GLYPH_MAX_W (64)
#define TTF_GLYPH_MAX_H (64)

// 度量缓存：少量字号，线性查找即可
#define TTF_METRIC_SLOTS (8)

static uint8_t        *s_data = NULL;      // TTF 文件内容（hal_fs 分配，常驻）
static size_t          s_size = 0;
static stbtt_fontinfo  s_font;
static int32_t         s_state = 0;        // 0 = 未加载，1 = 就绪，-1 = 加载失败
static int32_t         s_offset = 0;
static char            s_loaded_path[160];   // 已加载的字体路径（避免重复读盘）

#define TTF_MAX_FONTS  (8)
#define TTF_PATH_MAX   (160)
#define TTF_NAME_MAX   (48)
#define TTF_SEL_FILE   PLATFORM_ROOT_DIR "/data/font_ttf.txt"

// ---- 字体选择状态（下标 0 = 预置字库，i>0 = font/ 下第 i 个文件）----
static char    s_font_file[TTF_MAX_FONTS][TTF_NAME_MAX];   // 原始文件名（排序/持久化的键）
static char    s_font_name[TTF_MAX_FONTS][TTF_NAME_MAX];   // 显示名（去后缀）
static wchar_t s_font_wname[TTF_MAX_FONTS][TTF_NAME_MAX];
static char    s_font_path[TTF_MAX_FONTS][TTF_PATH_MAX];
static int32_t s_font_count = 0;        // font/ 目录下的 *.ttf 个数（不含预置项）
static int32_t s_font_selected = -1;    // 展示下标：0 = 预置字库，i>0 = s_font_file[i-1]
static int32_t s_preset_selected = 0;   // 1 = 当前用固件内置的 12/16px 等宽字模

#define TTF_PRESET_NAME "preset"        // 持久化里代表「预置字库」的键

static struct {
    uint32_t px;
    int32_t  line_height;
    int32_t  baseline;
    float    scale;
} s_metrics[TTF_METRIC_SLOTS];
static int32_t s_metrics_num = 0;

// ---------------------------------------------------------------------------
// 字符集查询（font_charset.h 为升序表）
// ---------------------------------------------------------------------------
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

// ---------------------------------------------------------------------------
// 加载 / 释放
// ---------------------------------------------------------------------------
void gfx_font_ttf_unload(void) {
    if (s_data != NULL) {
        free(s_data);
        s_data = NULL;
    }
    s_size = 0;
    s_state = 0;
    s_metrics_num = 0;
    s_loaded_path[0] = '\0';
}

int32_t gfx_font_ttf_load(const char *path) {
    size_t size = 0;
    uint8_t *buf = NULL;
    int32_t off;

    if (path == NULL) return -1;
    // 同一个文件已经加载过：直接返回（开机时"懒加载默认字体 + 按持久化选择再选一次"
    // 会重复读 1.6MB，这里短路掉）
    if (s_state == 1 && strcmp(s_loaded_path, path) == 0) return 0;

    gfx_font_ttf_unload();
    if (path == NULL) return -1;
    if (platform_read_file_to_buffer(path, &buf, &size) != 0 || buf == NULL || size < 64) {
        if (buf != NULL) free(buf);
        s_state = -1;
        printf("[font] 矢量字体加载失败: %s\n", path);
        return -1;
    }

    off = stbtt_GetFontOffsetForIndex(buf, 0);
    if (off < 0 || !stbtt_InitFont(&s_font, buf, off)) {
        free(buf);
        s_state = -1;
        printf("[font] 不是可用的 TTF/OTF: %s\n", path);
        return -1;
    }

    s_data = buf;
    s_size = size;
    s_offset = off;
    snprintf(s_loaded_path, sizeof(s_loaded_path), "%s", path);
    s_state = 1;
    s_metrics_num = 0;
    printf("[font] 矢量字体就绪: %s（%u KB，%d 个字形）\n",
           path, (unsigned)(size / 1024), s_font.numGlyphs);
    return 0;
}

int32_t gfx_font_ttf_ensure_loaded(void) {
    if (s_preset_selected) return -1;     // 预置字库：图形层走烧录字模，不碰 TTF
    if (s_state != 0) return s_state == 1 ? 0 : -1;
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

// ---------------------------------------------------------------------------
// 度量：按字符集逐字累计墨盒（与提取脚本口径一致），结果按 px 缓存
// ---------------------------------------------------------------------------
static int32_t metrics_for_px(uint32_t px) {
    uint32_t i;
    int32_t  max_asc = 0, max_desc = 0;
    float    scale;

    if (px == 0) px = 16;
    for (i = 0; i < (uint32_t)s_metrics_num; i++) {
        if (s_metrics[i].px == px) return (int32_t)i;
    }

    // em 像素尺寸语义（与 CSS px 一致，glyph.html 的提取就是 16px em）
    scale = stbtt_ScaleForMappingEmToPixels(&s_font, (float)px);

    for (i = 0; i < FONT_CHARSET_COUNT; i++) {
        int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        int32_t asc, desc;
        if (stbtt_FindGlyphIndex(&s_font, (int)font_charset[i]) == 0) continue;
        stbtt_GetCodepointBitmapBox(&s_font, (int)font_charset[i], scale, scale, &x0, &y0, &x1, &y1);
        if (x1 <= x0 || y1 <= y0) continue;      // 空白字形（空格等）
        asc = (int32_t)ceilf(-(float)y0);        // 基线上高
        desc = (int32_t)ceilf((float)y1);        // 基线下深
        if (asc > max_asc) max_asc = asc;
        if (desc > max_desc) max_desc = desc;
    }
    // 兜底：字符集全是空白（不该发生）时退回 hhea 的 1/4 升部
    if (max_asc <= 0 && max_desc <= 0) {
        int a = 0, d = 0, g = 0;
        stbtt_GetFontVMetrics(&s_font, &a, &d, &g);
        max_asc = (int32_t)ceilf((float)a * scale);
        max_desc = (int32_t)ceilf(-(float)d * scale);
    }

    if (s_metrics_num >= TTF_METRIC_SLOTS) s_metrics_num = 0;   // 满了从头再来
    s_metrics[s_metrics_num].px = px;
    s_metrics[s_metrics_num].scale = scale;
    s_metrics[s_metrics_num].baseline = max_asc;
    s_metrics[s_metrics_num].line_height = max_asc + max_desc;
    s_metrics_num++;
    return s_metrics_num - 1;
}

int32_t gfx_font_ttf_line_height(uint32_t px) {
    int32_t i;
    if (gfx_font_ttf_usable() == 0) return 0;
    i = metrics_for_px(px);
    return s_metrics[i].line_height;
}

int32_t gfx_font_ttf_baseline(uint32_t px) {
    int32_t i;
    if (gfx_font_ttf_usable() == 0) return 0;
    i = metrics_for_px(px);
    return s_metrics[i].baseline;
}

// ---------------------------------------------------------------------------
// 取字形
// ---------------------------------------------------------------------------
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

uint8_t gfx_font_ttf_get_glyph(uint32_t px, uint32_t codepoint, uint8_t *alpha,
                               uint8_t *w, uint8_t *h,
                               int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    int32_t mi, gi;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int32_t gw, gh, advance;
    float scale;
    int adv_raw = 0, lsb_raw = 0;

    if (gfx_font_ttf_usable() == 0) return 0;
    if (charset_has(codepoint) == 0) return 0;              // 字符集之外：按缺字处理
    gi = stbtt_FindGlyphIndex(&s_font, (int)codepoint);
    if (gi == 0) return 0;

    mi = metrics_for_px(px);
    scale = s_metrics[mi].scale;

    stbtt_GetCodepointHMetrics(&s_font, (int)codepoint, &adv_raw, &lsb_raw);
    advance = (int32_t)ceilf((float)adv_raw * scale);
    if (advance < 1) advance = 1;

    stbtt_GetCodepointBitmapBox(&s_font, (int)codepoint, scale, scale, &x0, &y0, &x1, &y1);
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
        stbtt_MakeCodepointBitmap(&s_font, alpha, gw, gh, gw, scale, scale, (int)codepoint);
        alpha8_quantize4(alpha, (uint32_t)gw * (uint32_t)gh);
    }
    return 1;
}

// ---------------------------------------------------------------------------
// 字体选择：扫描 font/ 目录 + 持久化当前选择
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

// 文件名 → 显示名：去掉 ".ttf" 与 "-subset" 后缀（本项目的子集命名约定）
static void make_display_name(const char *file, char *out, size_t n) {
    size_t len = strlen(file);
    if (len > 4) len -= 4;
    // 注意：len 已按扩展名截短，但 file 里那 4 个字符还在，必须用 strncmp 比 7 个字符
    if (len > 7 && strncmp(file + len - 7, "-subset", 7) == 0) len -= 7;
    if (len >= n) len = n - 1;
    memcpy(out, file, len);
    out[len] = '\0';
}

int32_t gfx_font_ttf_scan(void) {
    hal_fs_entry_t ents[32];
    int32_t n, i, j, k;

    s_font_count = 0;
    n = list_entries(GFX_FONT_TTF_DIR, ents, 32);
    if (n < 0) return 0;
    for (i = 0; i < n && s_font_count < TTF_MAX_FONTS; i++) {
        char file[TTF_NAME_MAX];
        char disp[TTF_NAME_MAX];
        size_t p;

        if (ents[i].is_dir || !name_ends_with_ttf(ents[i].name)) continue;
        snprintf(file, sizeof(file), "%s", ents[i].name);
        make_display_name(file, disp, sizeof(disp));

        // 按文件名升序插入（字体数量极少）
        for (j = s_font_count; j > 0 && strcmp(s_font_file[j - 1], file) > 0; j--) {
            memcpy(s_font_file[j], s_font_file[j - 1], TTF_NAME_MAX);
            memcpy(s_font_name[j], s_font_name[j - 1], TTF_NAME_MAX);
            memcpy(s_font_wname[j], s_font_wname[j - 1], sizeof(s_font_wname[j]));
            memcpy(s_font_path[j], s_font_path[j - 1], TTF_PATH_MAX);
        }
        snprintf(s_font_file[j], TTF_NAME_MAX, "%s", file);
        snprintf(s_font_name[j], TTF_NAME_MAX, "%s", disp);
        snprintf(s_font_path[j], TTF_PATH_MAX, "%s/%s", GFX_FONT_TTF_DIR, file);
        for (p = 0; p + 1 < TTF_NAME_MAX && disp[p] != '\0'; p++) {
            s_font_wname[j][p] = (wchar_t)(unsigned char)disp[p];
        }
        s_font_wname[j][p] = L'\0';
        s_font_count++;
    }
    for (k = 0; k < n; k++) {
        if (ents[k].name != NULL) free(ents[k].name);
    }
    return s_font_count;
}

int32_t gfx_font_ttf_count(void) {
    (void)gfx_font_ttf_scan();
    return s_font_count + 1;              // +1 = 永远存在的「预置字库」项
}

const wchar_t *gfx_font_ttf_display_name(int32_t idx) {
    if (idx == 0) return L"预置字库";
    if (idx < 1 || idx > s_font_count) return L"";
    return s_font_wname[idx - 1];
}

int32_t gfx_font_ttf_selected(void) {
    return s_font_selected;
}

// 持久化：一行键名（文件全名，或 "preset" 表示预置字库）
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
    if (idx < 0 || idx > s_font_count) return -1;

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
    {
        int32_t fi = idx - 1;
        // 已经是这个字体且已加载：不重复读盘/清缓存/写盘（开机时 init_saved 会被调用两次）
        if (!s_preset_selected && idx == s_font_selected && s_state == 1) return 0;
        if (gfx_font_ttf_load(s_font_path[fi]) != 0) return -1;
        s_preset_selected = 0;
        s_font_selected = idx;
        font_scale_lock(0);               // 回到"按分辨率预置 + 用户可调"
        gfx_glyph_cache_flush();          // 换了字体/字号来源：缓存里的字形全部作废
        font_select_save_name(s_font_file[fi]);
    }
    return 0;
}

int32_t gfx_font_ttf_init_saved(void) {
    char saved[TTF_NAME_MAX];
    int32_t i, idx = -1;

    (void)gfx_font_ttf_scan();

    // 1) 有持久化的选择：按键名还原（"preset" = 预置字库，否则按文件名匹配）
    if (font_select_load_name(saved, sizeof(saved)) == 0) {
        if (strcmp(saved, TTF_PRESET_NAME) == 0) return gfx_font_ttf_select(0);
        for (i = 0; i < s_font_count; i++) {
            if (strcmp(s_font_file[i], saved) == 0) { idx = i + 1; break; }
        }
        if (idx > 0) return gfx_font_ttf_select(idx);
    }

    // 2) 没有持久化（首次开机/存档丢失）：
    //    320x240 基本分辨率 → 默认用预置字库（这是该分辨率下的标准字体）；
    //    其它分辨率 → 用目录里第一个矢量字体（小字号在高 DPI 屏上太糊）。
    if (SCREEN_WIDTH == 320 && SCREEN_HEIGHT == 240) {
        return gfx_font_ttf_select(0);
    }
    if (s_font_count > 0) return gfx_font_ttf_select(1);

    // 3) 目录不可用：退回内置默认路径，失败则回落烧录字模
    return gfx_font_ttf_load(GFX_FONT_TTF_DEFAULT_PATH);
}

// ---------------------------------------------------------------------------
// 逐像素字号的 thunk（8..48，覆盖 font_scale 的全部取值域）
//
// 为什么要有 thunk：图形层的字形缓存以「取字函数指针」作为字体身份，缓存键是
// (函数指针, 码点)。给每个像素字号生成一个独立 thunk，函数指针本身就把字号编码
// 进去，于是缓存天然按字号区分——用户运行时改档位后不会误用别的字号的字形，
// 也不需要给缓存结构加字段。
// ---------------------------------------------------------------------------
#define TTF_THUNK(px) \
    static uint8_t ttf_fetch_##px(uint32_t codepoint, uint8_t *alpha, \
                                  uint8_t *w, uint8_t *h, \
                                  int8_t *x_offset, int8_t *y_offset, \
                                  uint8_t *x_advance) { \
        return gfx_font_ttf_get_glyph((uint32_t)(px), codepoint, alpha, w, h, \
                                      x_offset, y_offset, x_advance); \
    }

TTF_THUNK(8)
TTF_THUNK(9)
TTF_THUNK(10)
TTF_THUNK(11)
TTF_THUNK(12)
TTF_THUNK(13)
TTF_THUNK(14)
TTF_THUNK(15)
TTF_THUNK(16)
TTF_THUNK(17)
TTF_THUNK(18)
TTF_THUNK(19)
TTF_THUNK(20)
TTF_THUNK(21)
TTF_THUNK(22)
TTF_THUNK(23)
TTF_THUNK(24)
TTF_THUNK(25)
TTF_THUNK(26)
TTF_THUNK(27)
TTF_THUNK(28)
TTF_THUNK(29)
TTF_THUNK(30)
TTF_THUNK(31)
TTF_THUNK(32)
TTF_THUNK(33)
TTF_THUNK(34)
TTF_THUNK(35)
TTF_THUNK(36)
TTF_THUNK(37)
TTF_THUNK(38)
TTF_THUNK(39)
TTF_THUNK(40)
TTF_THUNK(41)
TTF_THUNK(42)
TTF_THUNK(43)
TTF_THUNK(44)
TTF_THUNK(45)
TTF_THUNK(46)
TTF_THUNK(47)
TTF_THUNK(48)

static const Gfx_Font_Fetch_Fn s_ttf_by_px[FONT_SCALE_MAX_PX - FONT_SCALE_MIN_PX + 1] = {
    ttf_fetch_8, ttf_fetch_9, ttf_fetch_10, ttf_fetch_11, ttf_fetch_12, ttf_fetch_13, ttf_fetch_14, ttf_fetch_15, ttf_fetch_16, ttf_fetch_17, ttf_fetch_18, ttf_fetch_19, ttf_fetch_20, ttf_fetch_21, ttf_fetch_22, ttf_fetch_23, ttf_fetch_24, ttf_fetch_25, ttf_fetch_26, ttf_fetch_27, ttf_fetch_28, ttf_fetch_29, ttf_fetch_30, ttf_fetch_31, ttf_fetch_32, ttf_fetch_33, ttf_fetch_34, ttf_fetch_35, ttf_fetch_36, ttf_fetch_37, ttf_fetch_38, ttf_fetch_39, ttf_fetch_40, ttf_fetch_41, ttf_fetch_42, ttf_fetch_43, ttf_fetch_44, ttf_fetch_45, ttf_fetch_46, ttf_fetch_47, ttf_fetch_48
};

Gfx_Font_Fetch_Fn gfx_font_ttf_fetch_for_px(uint32_t px) {
    int32_t idx;
    if (gfx_font_ttf_usable() == 0) return NULL;
    idx = (int32_t)px - FONT_SCALE_MIN_PX;
    if (idx < 0 || idx >= (int32_t)(sizeof(s_ttf_by_px) / sizeof(s_ttf_by_px[0]))) return NULL;
    return s_ttf_by_px[idx];
}
