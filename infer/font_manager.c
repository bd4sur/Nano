// font_manager.c - 字体资产管理与“TTF 优先、内嵌兜底”的统一解析
//
// 所有公开 font id 都在这里解析成 font_style_t：
//   1) TTF 已选中且 Regular 加载成功、且请求 px 在 8..48 → 用 TTF（Bold 优先真实粗体）；
//   2) 否则回退到三套内嵌字模之一（12/16 里取最近，平手取小）。
// 行高/基线由最终选中的来源给出，调用方不需要知道回退发生了。
#include "font.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "font_baked.h"
#include "font_scale.h"
#include "font_ttf.h"
#include "hal_fs.h"
#include "platform.h"

#define FONT_MAX_FAMILIES (8)
#define FONT_MAX_FILES    (32)
#define FONT_NAME_MAX     (48)
#define FONT_PATH_MAX     (160)
#define FONT_SEL_FILE     PLATFORM_ROOT_DIR "/data/font_ttf.txt"
#define FONT_PRESET_NAME  "preset"

typedef struct {
    char    name[FONT_NAME_MAX];
    wchar_t wname[FONT_NAME_MAX];
    char    file[FONT_WEIGHT_COUNT][FONT_NAME_MAX];
    char    path[FONT_WEIGHT_COUNT][FONT_PATH_MAX];
    uint8_t present[FONT_WEIGHT_COUNT];
} Font_Family;

static Font_Family s_family[FONT_MAX_FAMILIES];
static int32_t s_family_count = 0;
static int32_t s_scanned = 0;
static int32_t s_font_selected = -1;   // 0 = 预置字库；i > 0 = family[i-1]
static int32_t s_preset_selected = 0;
static int32_t s_inited = 0;

static const char *weight_name(int32_t weight) {
    return (weight == FONT_WEIGHT_BOLD) ? "Bold" : "Regular";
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
//   mashanzheng.ttf           → family "mashanzheng", Regular（未知字重按 Regular）
static void parse_family_weight(const char *file, char *family, size_t fam_n, int32_t *weight) {
    char stem[FONT_NAME_MAX];
    size_t len;
    int32_t sep = -1;
    int32_t i;

    snprintf(stem, sizeof(stem), "%s", file);
    len = strlen(stem);
    if (len > 4 && name_ends_with_ttf(stem)) stem[len -= 4] = '\0';
    if (len > 7 && strncmp(stem + len - 7, "-subset", 7) == 0) stem[len -= 7] = '\0';

    for (i = 0; stem[i] != '\0'; i++) {
        if (stem[i] == '-' || stem[i] == '_' || stem[i] == ' ') sep = i;
    }
    *weight = FONT_WEIGHT_REGULAR;
    if (sep >= 0) {
        const char *tok = stem + sep + 1;
        if (ci_eq(tok, "regular") || ci_eq(tok, "normal")) {
            stem[sep] = '\0';
            *weight = FONT_WEIGHT_REGULAR;
        }
        else if (ci_eq(tok, "bold")) {
            stem[sep] = '\0';
            *weight = FONT_WEIGHT_BOLD;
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
    if (s_family_count >= FONT_MAX_FAMILIES) return -1;
    j = s_family_count;
    while (j > 0 && strcmp(s_family[j - 1].name, name) > 0) {
        s_family[j] = s_family[j - 1];
        j--;
    }
    memset(&s_family[j], 0, sizeof(s_family[j]));
    snprintf(s_family[j].name, sizeof(s_family[j].name), "%s", name);
    for (p = 0; p + 1 < FONT_NAME_MAX && name[p] != '\0'; p++) {
        s_family[j].wname[p] = (wchar_t)(unsigned char)name[p];
    }
    s_family[j].wname[p] = L'\0';
    s_family_count++;
    return j;
}

int32_t font_manager_scan(void) {
    hal_fs_entry_t ents[FONT_MAX_FILES];
    int32_t n, i, k;

    s_family_count = 0;
    s_scanned = 1;
    n = list_entries(FONT_TTF_DIR, ents, FONT_MAX_FILES);
    if (n < 0) return 0;
    for (i = 0; i < n; i++) {
        char family[FONT_NAME_MAX];
        char file[FONT_NAME_MAX];
        int32_t weight, fi;

        if (ents[i].is_dir || !name_ends_with_ttf(ents[i].name)) continue;
        snprintf(file, sizeof(file), "%s", ents[i].name);
        parse_family_weight(file, family, sizeof(family), &weight);
        if (family[0] == '\0') continue;

        fi = find_family(family);
        if (fi < 0) fi = family_new(family);
        if (fi < 0) continue;
        if (s_family[fi].present[weight]) {
            printf("[font] 忽略重复的 %s 字体: %s\n", weight_name(weight), file);
            continue;
        }
        snprintf(s_family[fi].file[weight], FONT_NAME_MAX, "%s", file);
        snprintf(s_family[fi].path[weight], FONT_PATH_MAX, "%s/%s", FONT_TTF_DIR, file);
        s_family[fi].present[weight] = 1;
    }
    for (k = 0; k < n; k++) {
        if (ents[k].name != NULL) free(ents[k].name);
    }

    // 只有 Bold 没有 Regular 的 family：把 Bold 文件当 Regular 用。
    for (i = 0; i < s_family_count; i++) {
        Font_Family *f = &s_family[i];
        if (!f->present[FONT_WEIGHT_REGULAR] && f->present[FONT_WEIGHT_BOLD]) {
            memcpy(f->file[FONT_WEIGHT_REGULAR], f->file[FONT_WEIGHT_BOLD], FONT_NAME_MAX);
            memcpy(f->path[FONT_WEIGHT_REGULAR], f->path[FONT_WEIGHT_BOLD], FONT_PATH_MAX);
            f->present[FONT_WEIGHT_REGULAR] = 1;
            f->present[FONT_WEIGHT_BOLD] = 0;
        }
    }
    return s_family_count;
}

int32_t font_manager_count(void) {
    if (!s_scanned) (void)font_manager_scan();
    return s_family_count + 1;
}

const wchar_t *font_manager_display_name(int32_t idx) {
    if (idx == 0) return L"预置字库";
    if (idx < 1 || idx > s_family_count) return L"";
    return s_family[idx - 1].wname;
}

int32_t font_manager_has_bold(int32_t idx) {
    if (idx < 1 || idx > s_family_count) return 0;
    return s_family[idx - 1].present[FONT_WEIGHT_BOLD] ? 1 : 0;
}

int32_t font_manager_selected(void) {
    return s_font_selected;
}

int32_t font_manager_is_preset(void) {
    return s_preset_selected;
}

static void font_select_save_name(const char *key) {
    char text[FONT_NAME_MAX + 8];
    int32_t n;
    extern void am_native_fs_on_write(const char *path, const uint8_t *data, size_t size)
        __attribute__((weak));
    if (key == NULL || key[0] == '\0') return;
    n = snprintf(text, sizeof(text), "%s\n", key);
    if (n <= 0) return;
    (void)platform_mkdir(PLATFORM_ROOT_DIR "/data");
    if (platform_write_buffer_to_file(FONT_SEL_FILE, (const uint8_t *)text, (size_t)n) != 0) return;
    if (am_native_fs_on_write) am_native_fs_on_write(FONT_SEL_FILE, (const uint8_t *)text, (size_t)n);
}

static int32_t font_select_load_name(char *out, size_t n) {
    uint8_t *buf = NULL;
    size_t size = 0;
    if (platform_read_file_to_buffer(FONT_SEL_FILE, &buf, &size) != 0 || buf == NULL) return -1;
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

int32_t font_manager_select(int32_t idx) {
    Font_Family *f;

    if (!s_scanned) (void)font_manager_scan();
    if (idx < 0 || idx > s_family_count) return -1;

    // ---- 预置字库：只用内嵌字模，不加载任何文件 ----
    if (idx == 0) {
        if (s_preset_selected) return 0;
        font_ttf_unload();
        s_preset_selected = 1;
        s_font_selected = 0;
        font_scale_lock(1);
        font_select_save_name(FONT_PRESET_NAME);
        printf("[font] 使用预置字库（内置 12/16px 字模）\n");
        return 0;
    }

    // ---- 文件字体 ----
    f = &s_family[idx - 1];
    if (!f->present[FONT_WEIGHT_REGULAR]) return -1;
    if (!s_preset_selected && idx == s_font_selected && font_ttf_usable()) {
        return 0;
    }

    font_ttf_unload();
    if (font_ttf_load_weight(FONT_WEIGHT_REGULAR, f->path[FONT_WEIGHT_REGULAR]) != 0) {
        return -1;
    }
    font_ttf_set_bold_path(f->present[FONT_WEIGHT_BOLD]
                               ? f->path[FONT_WEIGHT_BOLD]
                               : NULL);
    s_preset_selected = 0;
    s_font_selected = idx;
    font_scale_lock(0);
    font_select_save_name(f->file[FONT_WEIGHT_REGULAR]);
    printf("[font] 使用字体: %s（Regular%s）\n", f->name,
           f->present[FONT_WEIGHT_BOLD] ? " + Bold" : "，无配套 Bold");
    return 0;
}

int32_t font_manager_init_saved(void) {
    char saved[FONT_NAME_MAX];
    int32_t i, idx = -1;

    s_inited = 1;
    (void)font_manager_scan();

    // 1) 有持久化的选择：按 family 名或文件名还原（"preset" = 预置字库）。
    if (font_select_load_name(saved, sizeof(saved)) == 0) {
        if (strcmp(saved, FONT_PRESET_NAME) == 0) return font_manager_select(0);
        for (i = 0; i < s_family_count; i++) {
            Font_Family *f = &s_family[i];
            if (strcmp(f->name, saved) == 0 ||
                strcmp(f->file[FONT_WEIGHT_REGULAR], saved) == 0 ||
                strcmp(f->file[FONT_WEIGHT_BOLD], saved) == 0) {
                idx = i + 1;
                break;
            }
        }
        if (idx > 0) return font_manager_select(idx);
    }

    // 2) 无持久化选择：320x240 默认预置字库；WASM 与其它分辨率默认用矢量字体。
#if !defined(NANO_WASM_GUI)
    if (SCREEN_WIDTH == 320 && SCREEN_HEIGHT == 240) {
        return font_manager_select(0);
    }
#endif
    if (s_family_count > 0) return font_manager_select(1);

    // 3) 目录不可用：退回默认路径；失败时解析层自动回退内嵌字模。
    font_ttf_unload();
    if (font_ttf_load_weight(FONT_WEIGHT_REGULAR, FONT_TTF_DEFAULT_PATH) != 0) {
        return -1;
    }
    font_ttf_set_bold_path(FONT_TTF_BOLD_PATH);
    s_preset_selected = 0;
    s_font_selected = -1;
    font_scale_lock(0);
    return 0;
}

static void font_manager_ensure_init(void) {
    if (!s_inited) (void)font_manager_init_saved();
}

static int32_t font_resolve_embedded(int32_t px, int32_t weight, font_style_t *out) {
    int32_t d12 = (px > 12) ? (px - 12) : (12 - px);
    int32_t d16 = (px > 16) ? (px - 16) : (16 - px);
    int32_t use16 = (d16 < d12) ? 1 : 0;
    font_source_t source = use16 ? FONT_SOURCE_ALPHA_16 : FONT_SOURCE_ALPHA_12;

    out->source = source;
    out->px = use16 ? 16 : 12;
    out->weight = FONT_WEIGHT_REGULAR;
    out->generation = 0;
    out->line_height = font_baked_line_height(source);
    out->baseline = font_baked_baseline(source);
    out->synthetic_bold = (weight == FONT_WEIGHT_BOLD) ? 1 : 0;
    return 1;
}

int32_t font_resolve_px(int32_t px, int32_t weight, font_style_t *out) {
    if (out == NULL || px <= 0) return 0;
    if (weight != FONT_WEIGHT_BOLD) weight = FONT_WEIGHT_REGULAR;
    font_manager_ensure_init();

    if (!s_preset_selected && font_ttf_usable() &&
        px >= FONT_SCALE_MIN_PX && px <= FONT_SCALE_MAX_PX) {
        int32_t actual_weight = FONT_WEIGHT_REGULAR;
        int32_t synthetic = 0;
        int32_t lh, bl;
        if (weight == FONT_WEIGHT_BOLD) {
            if (font_ttf_weight_ready(FONT_WEIGHT_BOLD) == 0) {
                actual_weight = FONT_WEIGHT_BOLD;
            } else {
                synthetic = 1;   // 没有真实 Bold：同一 TTF 的 Regular 做合成粗体
            }
        }
        lh = font_ttf_line_height_w(actual_weight, (uint32_t)px);
        bl = font_ttf_baseline_w(actual_weight, (uint32_t)px);
        if (lh > 0 && bl > 0) {
            out->source = FONT_SOURCE_TTF;
            out->px = px;
            out->weight = actual_weight;
            out->generation = font_ttf_generation();
            out->line_height = lh;
            out->baseline = bl;
            out->synthetic_bold = (uint8_t)synthetic;
            return 1;
        }
    }

    return font_resolve_embedded(px, weight, out);
}

static void font_resolve_bitmap(int32_t requested_bold, font_style_t *out) {
    out->source = FONT_SOURCE_BITMAP_12;
    out->px = 12;
    out->weight = FONT_WEIGHT_REGULAR;
    out->generation = 0;
    out->line_height = 13;
    out->baseline = 12;
    out->synthetic_bold = requested_bold ? 1 : 0;
}

int32_t font_resolve_id(uint32_t font_id, font_style_t *out) {
    uint32_t base;
    int32_t requested_bold;
    int32_t px;

    if (out == NULL) return 0;
    base = GFX_FONT_BASE_ID(font_id);
    requested_bold = GFX_FONT_IS_BOLD(font_id);

    if (base == GFX_FONT_BITMAP_12) {
        font_resolve_bitmap(requested_bold, out);
        return 1;
    }
    if ((base & GFX_FONT_ID_PX_FLAG) != 0u) {
        px = (int32_t)(base & 0xFFu);
    }
    else if ((base & GFX_FONT_ID_ROLE_FLAG) != 0u) {
        uint32_t role = base & 0x7Fu;
        px = (role < (uint32_t)FONT_ROLE_COUNT)
                 ? font_scale_px((font_role_t)role)
                 : 0;
    }
    else if (base == GFX_FONT_ALPHA_12) {
        px = font_scale_px(FONT_ROLE_MEDIUM);
    }
    else if (base == GFX_FONT_ALPHA_16) {
        px = font_scale_px(FONT_ROLE_LARGE);
    }
    else {
        px = 0;
    }

    if (px <= 0) {
        // 与历史行为一致：非法/零点阵 id 落到 12px 二值点阵。
        font_resolve_bitmap(requested_bold, out);
        return 1;
    }
    return font_resolve_px(px, requested_bold ? FONT_WEIGHT_BOLD : FONT_WEIGHT_REGULAR, out);
}

uint8_t font_style_get_glyph(const font_style_t *style, uint32_t codepoint,
                             uint8_t *alpha, uint8_t *w, uint8_t *h,
                             int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    if (style == NULL) return 0;
    switch (style->source) {
        case FONT_SOURCE_ALPHA_12:
        case FONT_SOURCE_ALPHA_16:
            return font_baked_get_alpha(style->source, codepoint, alpha, w, h,
                                        x_offset, y_offset, x_advance);
        case FONT_SOURCE_TTF:
            return font_ttf_get_glyph_w(style->weight, (uint32_t)style->px, codepoint,
                                        alpha, w, h, x_offset, y_offset, x_advance);
        case FONT_SOURCE_BITMAP_12:
        default:
            return 0;
    }
}
