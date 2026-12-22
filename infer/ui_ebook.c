#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "ui_ebook.h"
#include "ui_color.h"
#include "ui_button.h"
#include "ui_softkbd.h"
#include "hal_key.h"
#include "platform.h"
#include "font_scale.h"

#define EBOOK_READ_CHUNK      (2048)
#define EBOOK_MAX_GOTO_DIGITS (6)
#define EBOOK_BOOKMARK_FILE   PLATFORM_ROOT_DIR "/data/ebook_bookmarks.txt"
#define EBOOK_MAX_BOOKMARKS   (128)
#define EBOOK_BM_EXCERPT_MAX_CHARS (32)
#define EBOOK_STYLE_FILE      PLATFORM_ROOT_DIR "/data/ebook_style.txt"
#define EBOOK_THEME_COUNT     (5)

// ===============================================================================
// 文件列表（菜单数据，由本模块持有后端存储，菜单控件仅借用指针）
// ===============================================================================

static char    **s_list_mb = NULL;   // UTF-8 完整路径（带前导'/'）
static wchar_t **s_list_w = NULL;    // 显示名（文件名部分）
static const wchar_t **s_items = NULL; // 菜单借用指针表
static int32_t   s_list_count = 0;

// ===============================================================================
// 当前打开的书
// ===============================================================================

static int32_t   s_book_open = 0;
static char      s_book_path[256];      // 当前书的完整路径（书签持久化按书区分）
static wchar_t   s_book_title[64];
static uint32_t *s_page_offsets = NULL; // PSRAM：每页起始字节偏移
static int32_t   s_page_count = 0;      // 总页数
static int32_t   s_page_cap = 0;
static int32_t   s_view_lines = 0;      // 每页行数（一屏）
static int32_t   s_ta_width = 0;        // 折行宽度（px）
static int32_t   s_total_lines = 0;     // 全文总行数（预扫描统计）
static int32_t   s_buf_start_line = 0;  // 缓冲区首行的全局行号（滑动窗口起点）

// “跳转到页”全屏界面
static int32_t   s_goto_active = 0;
static char      s_goto_digits[EBOOK_MAX_GOTO_DIGITS + 1];
static int32_t   s_goto_len = 0;
static int32_t   s_goto_need_input = 0; // 空输入点确认后提示“请输入页码”
static Ui_Button_Tracker s_goto_tracker; // 跳页键盘按下/滑动取消/长按退格

// 当前书的书签（页号升序 + 页首行原文摘录提示）与书签面板状态
static int32_t   s_bm_pages[EBOOK_MAX_BOOKMARKS];
static wchar_t  *s_bm_excerpts = NULL; // PSRAM：EBOOK_MAX_BOOKMARKS 条摘录
static int32_t   s_bm_count = 0;
static int32_t   s_bm_active = 0;
static int32_t   s_bm_selected = -1;
static int32_t   s_bm_scroll_px = 0;
static Ui_Button_Tracker s_bm_tracker;
static int32_t   s_bm_list_drag = 0;
static int32_t   s_bm_drag_down_y = 0;
static int32_t   s_bm_drag_anchor_px = 0;
static int32_t   s_bm_drag_moved = 0;
static int32_t   s_bm_drag_index = -1;

// ===============================================================================
// 阅读颜色主题（文字/底色/顶栏/底栏颜色）
// 0 = 默认：跟随全局亮/暗色彩风格（与改造前的阅读配色一致）；
// 1..3 = 三种亮色预设，4 = 一种暗色预设。
// ===============================================================================

typedef struct {
    uint8_t bg[3];          // 正文背景
    uint8_t text[3];        // 正文文字
    uint8_t header_bg[3];   // 顶栏背景
    uint8_t header_text[3]; // 顶栏文字
    uint8_t footer_bg[3];   // 底栏背景
    uint8_t footer_text[3]; // 底栏文字
    uint8_t accent[3];      // 强调色（竖条/滑条/选中）
    uint8_t on_accent[3];
    uint8_t press_bg[3];    // 底栏按钮按下底色
    uint8_t press_fg[3];
    uint8_t dim[3];
    uint8_t line[3];
    uint8_t pill_bg[3];
} EbookReadingTheme;

static const wchar_t *const S_EBOOK_THEME_NAMES[EBOOK_THEME_COUNT] = {
    L"默认", L"护眼绿", L"暖纸黄", L"浅云灰", L"静谧夜",
};

static const EbookReadingTheme S_EBOOK_THEME_DEFAULT_DARK = {
    .bg          = {6, 6, 6},
    .text        = {255, 255, 255},
    .header_bg   = {18, 22, 30},
    .header_text = {237, 242, 249},
    .footer_bg   = {38, 42, 48},
    .footer_text = {210, 216, 224},
    .accent      = {102, 204, 255},
    .on_accent   = {10, 20, 32},
    .press_bg    = {16, 72, 176},
    .press_fg    = {255, 255, 255},
    .dim         = {138, 150, 168},
    .line        = {42, 52, 68},
    .pill_bg     = {37, 46, 60},
};

static const EbookReadingTheme S_EBOOK_THEME_DEFAULT_LIGHT = {
    .bg          = {255, 255, 255},
    .text        = {0, 0, 0},
    .header_bg   = {238, 242, 248},
    .header_text = {24, 32, 46},
    .footer_bg   = {236, 240, 244},
    .footer_text = {60, 68, 76},
    .accent      = {102, 204, 255},
    .on_accent   = {8, 24, 36},
    .press_bg    = {17, 85, 238},
    .press_fg    = {255, 255, 255},
    .dim         = {104, 118, 136},
    .line        = {205, 214, 226},
    .pill_bg     = {255, 255, 255},
};

static const EbookReadingTheme S_EBOOK_THEME_EXTRA[EBOOK_THEME_COUNT - 1] = {
    {   // 1 护眼绿（亮）
        .bg          = {204, 232, 207},
        .text        = {30, 46, 36},
        .header_bg   = {170, 207, 177},
        .header_text = {22, 42, 30},
        .footer_bg   = {181, 216, 188},
        .footer_text = {30, 50, 36},
        .accent      = {46, 125, 87},
        .on_accent   = {255, 255, 255},
        .press_bg    = {36, 104, 72},
        .press_fg    = {255, 255, 255},
        .dim         = {76, 108, 84},
        .line        = {142, 184, 151},
        .pill_bg     = {214, 238, 218},
    },
    {   // 2 暖纸黄（亮）
        .bg          = {247, 240, 216},
        .text        = {74, 58, 38},
        .header_bg   = {228, 212, 172},
        .header_text = {66, 50, 30},
        .footer_bg   = {235, 221, 186},
        .footer_text = {86, 66, 42},
        .accent      = {176, 112, 42},
        .on_accent   = {255, 255, 255},
        .press_bg    = {146, 90, 30},
        .press_fg    = {255, 255, 255},
        .dim         = {126, 106, 78},
        .line        = {206, 188, 148},
        .pill_bg     = {240, 228, 196},
    },
    {   // 3 浅云灰（亮）
        .bg          = {235, 240, 246},
        .text        = {32, 42, 54},
        .header_bg   = {208, 220, 234},
        .header_text = {28, 38, 52},
        .footer_bg   = {216, 226, 238},
        .footer_text = {44, 56, 72},
        .accent      = {64, 112, 164},
        .on_accent   = {255, 255, 255},
        .press_bg    = {46, 88, 136},
        .press_fg    = {255, 255, 255},
        .dim         = {94, 110, 130},
        .line        = {186, 200, 216},
        .pill_bg     = {238, 244, 250},
    },
    {   // 4 静谧夜（暗）
        .bg          = {16, 20, 28},
        .text        = {206, 214, 226},
        .header_bg   = {26, 34, 48},
        .header_text = {230, 236, 246},
        .footer_bg   = {26, 34, 48},
        .footer_text = {190, 200, 214},
        .accent      = {124, 196, 255},
        .on_accent   = {12, 24, 36},
        .press_bg    = {32, 88, 152},
        .press_fg    = {255, 255, 255},
        .dim         = {144, 156, 174},
        .line        = {48, 60, 78},
        .pill_bg     = {38, 50, 68},
    },
};

static int32_t s_reading_style = 0;
static int32_t s_reading_style_loaded = 0;
static int32_t s_rs_active = 0;
static Ui_Button_Tracker s_rs_tracker;

static void ebook_reading_theme_for(Global_State *gs, int32_t idx, EbookReadingTheme *out) {
    if (out == NULL) return;
    if (idx < 0 || idx >= EBOOK_THEME_COUNT) idx = 0;
    if (idx == 0) {
        *out = (gs != NULL && gs->ui_color_style == UI_COLOR_LIGHT)
            ? S_EBOOK_THEME_DEFAULT_LIGHT : S_EBOOK_THEME_DEFAULT_DARK;
    }
    else {
        *out = S_EBOOK_THEME_EXTRA[idx - 1];
    }
}

static void ebook_reading_theme_get(Global_State *gs, EbookReadingTheme *out) {
    ebook_reading_theme_for(gs, s_reading_style, out);
}

static void ebook_style_load(void) {
    if (s_reading_style_loaded) return;
    s_reading_style_loaded = 1;
    uint8_t *buf = NULL;
    size_t size = 0;
    if (platform_read_file_to_buffer(EBOOK_STYLE_FILE, &buf, &size) != 0 || buf == NULL) {
        return;
    }
    char txt[32];
    size_t n = (size < sizeof(txt) - 1) ? size : sizeof(txt) - 1;
    memcpy(txt, buf, n);
    txt[n] = '\0';
    free(buf);
    int32_t v = atoi(txt);
    if (v < 0 || v >= EBOOK_THEME_COUNT) v = 0;
    s_reading_style = v;
}

static void ebook_style_save(void) {
    char txt[32];
    int32_t n = snprintf(txt, sizeof(txt), "%d\n", (int)s_reading_style);
    if (n <= 0) return;
    (void)platform_mkdir(PLATFORM_ROOT_DIR "/data");
    if (platform_write_buffer_to_file(EBOOK_STYLE_FILE, (const uint8_t *)txt, (size_t)n) != 0) {
        return;
    }
    extern void am_native_fs_on_write(const char *path, const uint8_t *data, size_t size)
        __attribute__((weak));
    if (am_native_fs_on_write) {
        am_native_fs_on_write(EBOOK_STYLE_FILE, (const uint8_t *)txt, (size_t)n);
    }
}

static uint8_t   s_rbuf[EBOOK_READ_CHUNK];

static int32_t   s_scroll_last_page = -1; // 滚动帧轻量渲染的页码跟踪（-1=首次强制更新）
static wchar_t   s_page_info_buf[24];   // 页眉页码字段文本（供顶栏 badge 指针长期持有）

// 惯性滚动（fling）状态——窗内惯性：滚动范围钳制在当前滑动窗口内，动画全程零 SD 访问；
// 物理参数（减速 2000px/s²、初速上限 4000px/s、起动阈值 50px/s、停顿 100ms 作废）
// 与文本控件手势机（ui.c ui_widget_textarea_touch_handler）一致，保证手感统一
static float     s_eb_fling_vel = 0.0f;   // 惯性速度（px/s，0=未激活）
static float     s_eb_fling_px  = 0.0f;   // 惯性滚动位置（全局 px，浮点累加）
static uint64_t  s_eb_fling_ts  = 0;      // 上一帧动画时刻（ms）
static int32_t   s_eb_track_scroll = 0;   // 拖动速度采样：上次滚动位置（全局 px）
static uint64_t  s_eb_track_ts  = 0;      // 拖动速度采样：上次采样时刻（ms）
static float     s_eb_track_vel = 0.0f;   // 拖动速度采样：指数平滑速度（px/s）

// UTF-8 增量解码状态（逐字节喂入，跨块保持）
static uint32_t  s_dec_cp;
static int32_t   s_dec_need;

// 喂入一个字节；完成一个码点时返回1（*cp_out 有效），否则返回0
static int32_t utf8_feed(uint8_t b, uint32_t *cp_out) {
    if (s_dec_need == 0) {
        if (b < 0x80)                    { *cp_out = b; return 1; }
        else if ((b & 0xE0) == 0xC0)     { s_dec_cp = b & 0x1F; s_dec_need = 1; }
        else if ((b & 0xF0) == 0xE0)     { s_dec_cp = b & 0x0F; s_dec_need = 2; }
        else if ((b & 0xF8) == 0xF0)     { s_dec_cp = b & 0x07; s_dec_need = 3; }
        else                             { *cp_out = b; return 1; } // 非法字节按单字节处理
        return 0;
    }
    if ((b & 0xC0) == 0x80) {
        s_dec_cp = (s_dec_cp << 6) | (b & 0x3F);
        s_dec_need--;
        if (s_dec_need == 0) { *cp_out = s_dec_cp; return 1; }
        return 0;
    }
    s_dec_need = 0; // 序列损坏：丢弃前导字节，按新起始字节重新处理
    return utf8_feed(b, cp_out);
}

// ===============================================================================
// 文件列表构建/销毁
// ===============================================================================

static void ebook_free_list(void) {
    if (s_list_mb != NULL) {
        for (int32_t i = 0; i < s_list_count; i++) {
            if (s_list_mb[i] != NULL) free(s_list_mb[i]);
        }
        free(s_list_mb);
        s_list_mb = NULL;
    }
    if (s_list_w != NULL) {
        for (int32_t i = 0; i < s_list_count; i++) {
            if (s_list_w[i] != NULL) free(s_list_w[i]);
        }
        free(s_list_w);
        s_list_w = NULL;
    }
    if (s_items != NULL) {
        free((void *)s_items);
        s_items = NULL;
    }
    s_list_count = 0;
}

int32_t ui_ebook_menu_init(Key_Event *key_event, Global_State *global_state) {
    ebook_free_list();

    int32_t total = list_files(PLATFORM_ROOT_DIR "/ebook", NULL, 0);
    if (total > 0) {
        char **names = (char **)platform_calloc((size_t)total, sizeof(char *));
        s_list_mb = (char **)platform_calloc((size_t)total, sizeof(char *));
        s_list_w  = (wchar_t **)platform_calloc((size_t)total, sizeof(wchar_t *));
        s_items   = (const wchar_t **)platform_calloc((size_t)total, sizeof(wchar_t *));
        if (names != NULL && s_list_mb != NULL && s_list_w != NULL && s_items != NULL
            && list_files(PLATFORM_ROOT_DIR "/ebook", names, total) >= 0) {
            for (int32_t i = 0; i < total; i++) {
                if (names[i] == NULL) continue;
                // 规范为带前缀的完整路径
                char path[160];
                snprintf(path, sizeof(path), PLATFORM_ROOT_DIR "/ebook/%s", names[i]);
                free(names[i]);
                // 仅保留文件（非目录）
                if (platform_is_directory(path)) continue;
                size_t plen = strlen(path);
                s_list_mb[s_list_count] = (char *)platform_malloc(plen + 1);
                s_list_w[s_list_count]  = (wchar_t *)platform_calloc(plen + 1, sizeof(wchar_t));
                if (s_list_mb[s_list_count] == NULL || s_list_w[s_list_count] == NULL) {
                    if (s_list_mb[s_list_count] != NULL) free(s_list_mb[s_list_count]);
                    if (s_list_w[s_list_count]  != NULL) free(s_list_w[s_list_count]);
                    continue;
                }
                memcpy(s_list_mb[s_list_count], path, plen + 1);
                // 显示名：只取最后一段文件名，UTF-8 转宽字符
                const char *disp = strrchr(path, '/') ? strrchr(path, '/') + 1 : path;
                const uint8_t *p = (const uint8_t *)disp;
                int32_t wl = 0;
                s_dec_need = 0;
                while (*p != 0 && wl < (int32_t)plen - 1) {
                    uint32_t cp;
                    if (utf8_feed(*p, &cp)) s_list_w[s_list_count][wl++] = (wchar_t)cp;
                    p++;
                }
                s_list_w[s_list_count][wl] = L'\0';
                s_list_count++;
            }
        }
        if (names != NULL) free(names);
    }

    // 按路径字符串升序（插入排序，UTF-8 字节序即码点序）
    for (int32_t i = 1; i < s_list_count; i++) {
        char *key_mb = s_list_mb[i];
        wchar_t *key_w = s_list_w[i];
        int32_t j = i - 1;
        while (j >= 0 && strcmp(s_list_mb[j], key_mb) > 0) {
            s_list_mb[j + 1] = s_list_mb[j];
            s_list_w[j + 1] = s_list_w[j];
            j--;
        }
        s_list_mb[j + 1] = key_mb;
        s_list_w[j + 1] = key_w;
    }
    for (int32_t i = 0; i < s_list_count; i++) {
        s_items[i] = s_list_w[i];
    }

    global_state->w_menu_main->title = L"电子书";
    global_state->w_menu_main->items = s_items;
    global_state->w_menu_main->item_num = s_list_count;
    ui_widget_menu_init(key_event, global_state, global_state->w_menu_main);
    return 0;
}

// ===============================================================================
// 打开/关闭
// ===============================================================================

void ui_ebook_close(void) {
    s_eb_fling_vel = 0.0f; // 复位惯性（离开阅读不残留动画）
    if (s_book_open) {
        platform_file_close();
    }
    s_book_open = 0;
    if (s_page_offsets != NULL) {
        free(s_page_offsets);
        s_page_offsets = NULL;
    }
    s_page_count = 0;
    s_page_cap = 0;
    s_total_lines = 0;
    s_buf_start_line = 0;
    s_goto_active = 0;
    s_goto_need_input = 0;
    s_bm_active = 0;
    s_bm_count = 0;
    s_bm_selected = -1;
    s_bm_scroll_px = 0;
    s_bm_list_drag = 0;
    s_rs_active = 0;
    if (s_bm_excerpts != NULL) {
        free(s_bm_excerpts);
        s_bm_excerpts = NULL;
    }
    s_book_path[0] = '\0';
}

// 预扫描全文：按与 typeset_line_breaks 一致的折行规则，计算每页（view_lines 行）的起始字节偏移
// 前向声明（定义见下文）
static void ebook_load_window(Key_Event *key_event, Global_State *global_state, int32_t start_line);
static void ebook_bm_load(Global_State *global_state);
static int32_t ui_ebook_footer_height(Global_State *global_state);
static void ui_ebook_footer_colors(Global_State *gs, Ui_RGB *bg, Ui_RGB *press,
                                   Ui_RGB *text, Ui_RGB *on);
static void ui_ebook_redraw_header(Global_State *global_state);

static int32_t ebook_scan_pages(Key_Event *key_event, Global_State *global_state) {
    s_page_cap = 256;
    s_page_offsets = (uint32_t *)platform_calloc((size_t)s_page_cap, sizeof(uint32_t));
    if (s_page_offsets == NULL) {
        return -1;
    }
    s_page_offsets[0] = 0;
    s_page_count = 1;

    int32_t line_x = 0;
    int32_t lines_in_page = 0;
    int32_t char_start = 0;
    uint32_t pos = 0;
    s_dec_need = 0;

    // 打开进度条：总量为文件大小，每消费一块按字节数更新（时间节流，避免刷屏拖慢扫描）
    uint32_t file_size = platform_file_size();
    uint64_t last_bar_ts = 0;

    platform_file_seek(0);
    while (1) {
        int32_t n = platform_file_read(s_rbuf, EBOOK_READ_CHUNK);
        if (n <= 0) break;

        if (file_size > 0) {
            uint64_t now = get_timestamp_in_ms();
            if (now - last_bar_ts > 100) {
                last_bar_ts = now;
                Nano_GFX *gfx = global_state->gfx;
                int32_t w = (int32_t)((uint64_t)pos * gfx->width / file_size);
                gfx_draw_rectangle(gfx, 0, gfx->height - 4, gfx->width, 4, 30, 30, 36, 1);
                gfx_draw_rectangle(gfx, 0, gfx->height - 4, (uint32_t)w, 4, 0x00, 0xaa, 0xff, 1);
                gfx_refresh(gfx);
            }
        }

        for (int32_t i = 0; i < n; i++) {
            uint8_t b = s_rbuf[i];
            if (s_dec_need == 0) char_start = (int32_t)pos;
            pos++;
            uint32_t cp;
            if (!utf8_feed(b, &cp)) continue;
            if (cp == '\r') continue;

            int32_t cw = (cp == '\n') ? 0 : gfx_font_char_advance(global_state->ui_font, cp);
            int32_t new_page_at = -1;
            // 折行判断与 typeset_line_breaks 一致：先判软折行，再判硬换行
            if (line_x + cw >= s_ta_width) {
                lines_in_page++;
                s_total_lines++;
                if (lines_in_page == s_view_lines) new_page_at = char_start;
                line_x = 0;
            }
            else if (cp == '\n') {
                lines_in_page++;
                s_total_lines++;
                if (lines_in_page == s_view_lines) new_page_at = (int32_t)pos;
                line_x = 0;
            }
            line_x += cw;

            if (new_page_at >= 0) {
                if (s_page_count >= s_page_cap) {
                    // 容量倍增（4字节/页，远低于4MB PSRAM预算上限）
                    int32_t new_cap = s_page_cap * 2;
                    uint32_t *np = (uint32_t *)platform_realloc(s_page_offsets, (size_t)new_cap * sizeof(uint32_t));
                    if (np != NULL) {
                        s_page_offsets = np;
                        s_page_cap = new_cap;
                    }
                }
                if (s_page_count < s_page_cap) {
                    s_page_offsets[s_page_count++] = (uint32_t)new_page_at;
                }
                lines_in_page = 0;
            }
        }
    }
    s_total_lines++; // 折行事件数 + 1（首行）= 全文总行数
    return 0;
}

// ===============================================================================
// 书签持久化（页号 + 页首行原文摘录）
// 行格式："<书完整路径>\t<页码>\t<UTF-8摘录>\n"；旧版无第三列也能读取，缺失摘录时
// 从书文件页首行自动提取。同一文件保存多本书，新增/删除只重写当前书的行。
// ===============================================================================

static wchar_t *ebook_bm_excerpt_at(int32_t idx) {
    if (s_bm_excerpts == NULL || idx < 0 || idx >= EBOOK_MAX_BOOKMARKS) return NULL;
    return s_bm_excerpts + (size_t)idx * (size_t)(EBOOK_BM_EXCERPT_MAX_CHARS + 1);
}

static void ebook_bm_excerpt_clear(int32_t idx) {
    wchar_t *dst = ebook_bm_excerpt_at(idx);
    if (dst != NULL) dst[0] = L'\0';
}

static void ebook_bm_excerpt_copy(int32_t dst_idx, int32_t src_idx) {
    wchar_t *dst = ebook_bm_excerpt_at(dst_idx);
    const wchar_t *src = ebook_bm_excerpt_at(src_idx);
    if (dst == NULL) return;
    if (src == NULL) {
        dst[0] = L'\0';
        return;
    }
    wcsncpy(dst, src, EBOOK_BM_EXCERPT_MAX_CHARS);
    dst[EBOOK_BM_EXCERPT_MAX_CHARS] = L'\0';
}

static void ebook_bm_excerpt_set(int32_t idx, const wchar_t *src) {
    wchar_t *dst = ebook_bm_excerpt_at(idx);
    if (dst == NULL) return;
    if (src == NULL) {
        dst[0] = L'\0';
        return;
    }
    wcsncpy(dst, src, EBOOK_BM_EXCERPT_MAX_CHARS);
    dst[EBOOK_BM_EXCERPT_MAX_CHARS] = L'\0';
}

// UTF-8 字节 → 宽字符摘录（压缩空白、去控制字符、按字符数截断）
static void ebook_bm_decode_excerpt(wchar_t *dst, int32_t cap,
                                    const uint8_t *src, size_t len) {
    if (dst == NULL || cap <= 0) return;
    int32_t out = 0;
    int32_t last_space = 1;
    s_dec_need = 0;
    for (size_t i = 0; i < len && out < cap - 1; i++) {
        uint32_t cp;
        if (!utf8_feed(src[i], &cp)) continue;
        if (cp < 0x20 || cp == 0x7f) cp = ' ';
        if (cp == ' ' || cp == 0x3000) {
            if (out <= 0 || last_space) continue;
            dst[out++] = L' ';
            last_space = 1;
        }
        else {
            dst[out++] = (wchar_t)cp;
            last_space = 0;
        }
    }
    while (out > 0 && dst[out - 1] == L' ') out--;
    dst[out] = L'\0';
}

// 提取某页第一行（按当前排版宽度取首行，跳过页首空白/空行）的部分原文作为书签提示
static void ebook_bm_extract_excerpt(Global_State *gs, int32_t page,
                                     wchar_t *dst, int32_t cap) {
    if (dst == NULL || cap <= 0) return;
    dst[0] = L'\0';
    if (!s_book_open || page < 1 || page > s_page_count
        || s_page_offsets == NULL || gs == NULL) {
        return;
    }
    uint32_t offset = s_page_offsets[page - 1];
    if (platform_file_seek(offset) != 0) return;
    int32_t out = 0;
    int32_t line_x = 0;
    int32_t started = 0;
    int32_t last_space = 0;
    int32_t finished = 0;
    s_dec_need = 0;
    while (!finished && out < cap - 1) {
        int32_t n = platform_file_read(s_rbuf, EBOOK_READ_CHUNK);
        if (n <= 0) break;
        for (int32_t i = 0; i < n && out < cap - 1 && !finished; i++) {
            uint32_t cp;
            if (!utf8_feed(s_rbuf[i], &cp)) continue;
            if (cp == '\r') continue;
            if (!started) {
                if (cp == '\n' || cp == '\t' || cp == ' ' || cp == 0x3000
                    || cp < 0x20 || cp == 0x7f) continue;
                started = 1;
                line_x = 0;
                last_space = 0;
            }
            if (cp == '\n') { finished = 1; break; }
            if (cp == '\t' || cp < 0x20 || cp == 0x7f) cp = ' ';
            if (cp == ' ' || cp == 0x3000) {
                if (last_space) continue;
                cp = ' ';
                last_space = 1;
            }
            else {
                last_space = 0;
            }
            int32_t cw = gfx_font_char_advance(gs->ui_font, cp);
            if (out > 0 && s_ta_width > 0 && line_x + cw >= s_ta_width) {
                finished = 1;
                break;
            }
            dst[out++] = (wchar_t)cp;
            line_x += cw;
        }
    }
    while (out > 0 && dst[out - 1] == L' ') out--;
    dst[out] = L'\0';
}

static int32_t ebook_bm_index_of(int32_t page) {
    for (int32_t i = 0; i < s_bm_count; i++) {
        if (s_bm_pages[i] == page) return i;
        if (s_bm_pages[i] > page) break;
    }
    return -1;
}

static int32_t ebook_bm_save(void) {
    if (s_book_path[0] == '\0') return -1;
    size_t path_len = strlen(s_book_path);
    uint8_t *old_buf = NULL;
    size_t old_size = 0;
    int32_t has_old = 0;
    if (platform_read_file_to_buffer(EBOOK_BOOKMARK_FILE, &old_buf, &old_size) == 0
        && old_buf != NULL) {
        has_old = 1;
    }
    size_t entry_cap = path_len + (size_t)EBOOK_BM_EXCERPT_MAX_CHARS * 4 + 32;
    size_t cap = (has_old ? old_size : 0) + (size_t)s_bm_count * entry_cap + 64;
    char *out = (char *)platform_malloc(cap);
    if (out == NULL) {
        if (has_old) free(old_buf);
        return -1;
    }
    size_t len = 0;
    if (has_old) {
        size_t pos = 0;
        while (pos < old_size) {
            size_t start = pos;
            while (pos < old_size && old_buf[pos] != '\n') pos++;
            size_t end = pos;
            int32_t had_nl = 0;
            if (pos < old_size && old_buf[pos] == '\n') { pos++; had_nl = 1; }
            if (end > start && old_buf[end - 1] == '\r') end--;
            if (end <= start) continue;
            size_t tab = start;
            while (tab < end && old_buf[tab] != '\t') tab++;
            int32_t same = 0;
            if (tab < end && path_len > 0 && (size_t)(tab - start) == path_len
                && memcmp(old_buf + start, s_book_path, path_len) == 0) {
                same = 1;
            }
            if (same) continue;
            memcpy(out + len, old_buf + start, end - start);
            len += end - start;
            if (had_nl || pos >= old_size) out[len++] = '\n';
        }
    }
    if (has_old) free(old_buf);
    for (int32_t i = 0; i < s_bm_count; i++) {
        if (len + path_len + 1 >= cap) { free(out); return -1; }
        memcpy(out + len, s_book_path, path_len);
        len += path_len;
        out[len++] = '\t';
        int32_t n = snprintf(out + len, cap - len, "%d\t", (int)s_bm_pages[i]);
        if (n < 0 || (size_t)n >= cap - len) { free(out); return -1; }
        len += (size_t)n;
        char utf8[EBOOK_BM_EXCERPT_MAX_CHARS * 4 + 8];
        uint32_t ulen = 0;
        const wchar_t *ex = ebook_bm_excerpt_at(i);
        if (ex != NULL && ex[0] != L'\0') {
            ulen = _wcstombs(utf8, ex, (uint32_t)sizeof(utf8));
        }
        if (len + (size_t)ulen + 1 >= cap) { free(out); return -1; }
        if (ulen > 0) memcpy(out + len, utf8, ulen);
        len += ulen;
        out[len++] = '\n';
    }
    (void)platform_mkdir(PLATFORM_ROOT_DIR "/data");
    int32_t wr = platform_write_buffer_to_file(EBOOK_BOOKMARK_FILE,
                                               (const uint8_t *)out, len);
    if (wr == 0) {
        extern void am_native_fs_on_write(const char *path, const uint8_t *data, size_t size)
            __attribute__((weak));
        if (am_native_fs_on_write) {
            am_native_fs_on_write(EBOOK_BOOKMARK_FILE, (const uint8_t *)out, len);
        }
    }
    free(out);
    return wr;
}

static void ebook_bm_load(Global_State *global_state) {
    s_bm_count = 0;
    if (s_book_path[0] == '\0') return;
    uint8_t *buf = NULL;
    size_t size = 0;
    if (platform_read_file_to_buffer(EBOOK_BOOKMARK_FILE, &buf, &size) != 0
        || buf == NULL) {
        return;
    }
    size_t path_len = strlen(s_book_path);
    int32_t total = (s_page_count > 0) ? s_page_count : 1;
    size_t pos = 0;
    while (pos < size) {
        size_t start = pos;
        while (pos < size && buf[pos] != '\n') pos++;
        size_t end = pos;
        if (pos < size && buf[pos] == '\n') pos++;
        if (end > start && buf[end - 1] == '\r') end--;
        if (end <= start) continue;
        size_t tab = start;
        while (tab < end && buf[tab] != '\t') tab++;
        if (tab >= end) continue;
        if ((size_t)(tab - start) != path_len
            || memcmp(buf + start, s_book_path, path_len) != 0) continue;
        int32_t page = 0;
        int32_t got = 0;
        size_t k = tab + 1;
        for (; k < end; k++) {
            uint8_t c = buf[k];
            if (c < '0' || c > '9') break;
            got = 1;
            page = page * 10 + (int32_t)(c - '0');
            if (page > 999999) page = 999999;
        }
        if (!got || page < 1 || page > total) continue;
        if (s_bm_count >= EBOOK_MAX_BOOKMARKS) break;
        int32_t at = 0;
        while (at < s_bm_count && s_bm_pages[at] < page) at++;
        if (at < s_bm_count && s_bm_pages[at] == page) continue;
        wchar_t ex_buf[EBOOK_BM_EXCERPT_MAX_CHARS + 1];
        ex_buf[0] = L'\0';
        if (k < end && buf[k] == '\t' && k + 1 < end) {
            ebook_bm_decode_excerpt(ex_buf, EBOOK_BM_EXCERPT_MAX_CHARS + 1,
                                    buf + k + 1, end - k - 1);
        }
        if (ex_buf[0] == L'\0') {
            ebook_bm_extract_excerpt(global_state, page, ex_buf,
                                     EBOOK_BM_EXCERPT_MAX_CHARS + 1);
        }
        for (int32_t i = s_bm_count; i > at; i--) {
            s_bm_pages[i] = s_bm_pages[i - 1];
            ebook_bm_excerpt_copy(i, i - 1);
        }
        s_bm_pages[at] = page;
        ebook_bm_excerpt_set(at, ex_buf);
        s_bm_count++;
    }
    free(buf);
}

static int32_t ebook_bm_add(Global_State *global_state, int32_t page) {
    if (!s_book_open || s_book_path[0] == '\0') return 0;
    int32_t total = (s_page_count > 0) ? s_page_count : 1;
    if (page < 1) page = 1;
    if (page > total) page = total;
    if (ebook_bm_index_of(page) >= 0) return 0;
    if (s_bm_count >= EBOOK_MAX_BOOKMARKS) return 0;
    wchar_t ex_buf[EBOOK_BM_EXCERPT_MAX_CHARS + 1];
    ebook_bm_extract_excerpt(global_state, page, ex_buf, EBOOK_BM_EXCERPT_MAX_CHARS + 1);
    int32_t at = 0;
    while (at < s_bm_count && s_bm_pages[at] < page) at++;
    for (int32_t i = s_bm_count; i > at; i--) {
        s_bm_pages[i] = s_bm_pages[i - 1];
        ebook_bm_excerpt_copy(i, i - 1);
    }
    s_bm_pages[at] = page;
    ebook_bm_excerpt_set(at, ex_buf);
    s_bm_count++;
    (void)ebook_bm_save();
    return 1;
}

static int32_t ebook_bm_remove_at(int32_t idx) {
    if (idx < 0 || idx >= s_bm_count) return 0;
    for (int32_t i = idx; i + 1 < s_bm_count; i++) {
        s_bm_pages[i] = s_bm_pages[i + 1];
        ebook_bm_excerpt_copy(i, i + 1);
    }
    s_bm_count--;
    ebook_bm_excerpt_clear(s_bm_count);
    (void)ebook_bm_save();
    return 1;
}

int32_t ui_ebook_open(Key_Event *key_event, Global_State *global_state, const char *path_mb) {
    ui_ebook_close(); // 防御：关闭上一本
    ebook_style_load();

    // 重置文本控件几何（与通用文本显示控件一致：菜单风格顶栏 + 左右 padding + 右侧滚动条区；
    // 页脚使用电子书底栏高度（1.6×中号字体行高））
    Widget_Textarea_State *ta = global_state->w_textarea_main;
    int32_t line_height = gfx_font_line_height(global_state->ui_font);
    int32_t header_height = ui_theme_header_height(global_state);
    int32_t pad = ui_theme_side_pad(global_state);
    int32_t W = (int32_t)global_state->gfx->width;
    if (pad * 2 >= W) pad = 0;
    ta->header_title = s_book_title;
    ta->header_badge = s_page_info_buf;
    Ui_RGB bg_c, press_c, text_c, on_c;
    ui_ebook_footer_colors(global_state, &bg_c, &press_c, &text_c, &on_c);
    ta->header_badge_bg[0] = bg_c.r; ta->header_badge_bg[1] = bg_c.g; ta->header_badge_bg[2] = bg_c.b;
    ta->header_badge_fg[0] = text_c.r; ta->header_badge_fg[1] = text_c.g; ta->header_badge_fg[2] = text_c.b;
    ta->header_padded = 1;
    ta->x = pad;
    ta->y = header_height;
    ta->width = W - pad * 2;
    ta->custom_footer_h = ui_ebook_footer_height(global_state);
    ta->height = global_state->gfx->height - ui_softkbd_height() - header_height
               - ta->custom_footer_h;
    ta->is_show_scroll_bar = 0; // 关闭控件自带滚动条（缓冲区内行位置），改由本模块绘制总进度条
    s_ta_width = ta->width;
    s_view_lines = ta->height / line_height; // 排版语义页容量（下取整），底部不完整行由 typeset 扩展在绘制端覆盖
    if (s_view_lines <= 0) s_view_lines = 1;

    // 提示正在打开（预扫描大文件需要数秒）：蓝底白字，置于屏幕顶部中央（同“正在计算”横幅）
    gfx_draw_rectangle(global_state->gfx, global_state->gfx->width / 2 - 70, 0, 140, 14, 0x11, 0x55, 0xee, 1);
    gfx_draw_textline_centered(global_state->gfx, L"正在打开，请稍候...", global_state->gfx->width / 2, 7, 255, 255, 255, 1);
    gfx_refresh(global_state->gfx);

    if (platform_file_open(path_mb) != 0) {
        return -1;
    }
    s_book_open = 1;
    snprintf(s_book_path, sizeof(s_book_path), "%s", path_mb);
    s_eb_fling_vel = 0.0f; // 复位惯性（换书/重开不继承上次动画）

    // 标题：仅文件名（最后一个路径分隔符 '/' 之后的部分）
    const char *fname = strrchr(path_mb, '/');
    const uint8_t *p = (const uint8_t *)((fname != NULL) ? (fname + 1) : path_mb);
    int32_t tl = 0;
    s_dec_need = 0;
    while (*p != 0 && tl < 63) {
        uint32_t cp;
        if (utf8_feed(*p, &cp)) s_book_title[tl++] = (wchar_t)cp;
        p++;
    }
    s_book_title[tl] = L'\0';

    if (ebook_scan_pages(key_event, global_state) != 0 || s_page_count <= 0) {
        ui_ebook_close();
        return -2;
    }
    if (s_bm_excerpts == NULL) {
        s_bm_excerpts = (wchar_t *)platform_calloc(
            (size_t)EBOOK_MAX_BOOKMARKS,
            (size_t)(EBOOK_BM_EXCERPT_MAX_CHARS + 1) * sizeof(wchar_t));
    }
    ebook_bm_load(global_state);
    // 换入第一个窗口（否则初次进入阅读状态时控件内仍是旧内容，需翻页才会触发载入）
    ebook_load_window(key_event, global_state, 0);
    return 0;
}

// 按需换入滑动窗口：从文件的第 start_line 行（全局行号，0起）开始解码，
// 尽量填满文本控件缓冲区（容量 UI_STR_BUF_MAX_LENGTH，通常容纳1.2~2.4页），
// 使滚行跨页时页间断续处已在缓冲区内，从SD卡取数对用户无感知。
static void ebook_load_window(Key_Event *key_event, Global_State *global_state, int32_t start_line) {
    if (!s_book_open || s_page_count <= 0) {
        return;
    }
    if (start_line < 0) start_line = 0;
    if (s_total_lines > 0 && start_line >= s_total_lines) start_line = s_total_lines - 1;

    // 起点所在页：seek 到页首后向前跳过 start_line % view_lines 个行首
    int32_t page = start_line / s_view_lines;
    int32_t skip = start_line % s_view_lines;
    uint32_t fend = (page + 1 < s_page_count) ? s_page_offsets[page + 1] : 0xFFFFFFFFUL;

    Widget_Textarea_State *ta = global_state->w_textarea_main;
    platform_file_seek(s_page_offsets[page]);
    uint32_t pos = s_page_offsets[page];
    int32_t out_len = 0;
    int32_t line_x = 0;
    int32_t skipped = 0;
    int32_t collecting = (skip == 0) ? 1 : 0;
    s_dec_need = 0;

    while (out_len < UI_STR_BUF_MAX_LENGTH - 1) {
        int32_t n = platform_file_read(s_rbuf, EBOOK_READ_CHUNK);
        if (n <= 0) break;
        for (int32_t i = 0; i < n && out_len < UI_STR_BUF_MAX_LENGTH - 1; i++) {
            uint8_t b = s_rbuf[i];
            pos++;
            uint32_t cp;
            if (!utf8_feed(b, &cp)) continue;
            if (cp == '\r') continue;

            if (!collecting) {
                if (pos > fend) break; // 跳过阶段不越出本页（防御：末页行数不足时止于EOF）
                int32_t cw = (cp == '\n') ? 0 : gfx_font_char_advance(global_state->ui_font, cp);
                // 折行判断与 typeset_line_breaks 一致：先判软折行，再判硬换行
                if (line_x + cw >= s_ta_width) {
                    if (++skipped == skip) collecting = 1; // 新行从当前字符开始（当前字符也要收）
                    line_x = 0;
                }
                else if (cp == '\n') {
                    if (++skipped == skip) {
                        collecting = 1; // 新行从换行符之后开始（'\n'本身不收）
                        line_x = 0;
                        continue;
                    }
                    line_x = 0;
                }
                line_x += cw;
                if (!collecting) continue;
            }
            ta->text[out_len++] = (wchar_t)cp;
        }
    }
    ta->text[out_len] = L'\0';
    ta->length = out_len;
    ta->current_line = 0;
    ta->scroll_sub_offset = 0; // 换窗整行跳转：吸附回整行（像素滚动不变量）
    ta->is_modified = 1;
    s_buf_start_line = start_line;
    // 立即排版，使 line_num/view_lines 可供滑动判定使用。
    // 必须沿用当前阅读主题的文字色：换窗常发生在轻量滚动渲染路径（is_modified=0，不再重排），
    // 若此时按全局亮/暗默认色排版，滚动后正文会突然变成白色/黑色而丢失阅读主题配色。
    {
        EbookReadingTheme th;
        ebook_reading_theme_get(global_state, &th);
        int32_t old_use = ta->use_custom_colors;
        uint8_t old_text[3] = { ta->custom_text[0], ta->custom_text[1], ta->custom_text[2] };
        ta->use_custom_colors = 1;
        memcpy(ta->custom_text, th.text, 3);
        typeset_line_breaks(key_event, global_state, ta);
        ta->use_custom_colors = (uint8_t)old_use;
        memcpy(ta->custom_text, old_text, 3);
    }
}

// ===============================================================================
// 阅读渲染/事件
// ===============================================================================

static inline int32_t ebook_goto_sc(int32_t design, int32_t a);
static inline int32_t ebook_goto_sc_min1(int32_t design, int32_t a);
static int32_t ebook_goto_unit(Nano_GFX *gfx);

// 总进度滚动条：显示当前页在全部页中的位置（替代文本控件自带的“缓冲区内行位置”滚动条）。
// 样式与通用文本控件/菜单控件的滚动条一致（右侧 padding 区圆角轨道 + accent 滑块）。
static void ui_ebook_draw_progress_bar(Key_Event *key_event, Global_State *global_state) {
    (void)key_event;
    Widget_Textarea_State *ta = global_state->w_textarea_main;
    int32_t pages = (s_page_count <= 0) ? 1 : s_page_count;
    if (pages <= 1 || ta == NULL) return;
    // 以视口首行所在页表示总进度
    int32_t cur_page = (s_buf_start_line + ta->current_line) / ((s_view_lines > 0) ? s_view_lines : 1);
    if (cur_page < 0) cur_page = 0;
    if (cur_page > pages - 1) cur_page = pages - 1;
    EbookReadingTheme th;
    ebook_reading_theme_get(global_state, &th);
    Nano_GFX *gfx = global_state->gfx;
    int32_t a = ebook_goto_unit(gfx);
    int32_t sw = ebook_goto_sc_min1(3, a);
    int32_t sb_x = (int32_t)gfx->width - ebook_goto_sc(7, a);
    int32_t sb_y = ta->y + ebook_goto_sc(4, a);
    int32_t sb_h = ta->height - ebook_goto_sc(8, a);
    if (sb_h <= sw) return;
    int32_t sb_r = sw / 2;
    gfx_draw_rounded_rectangle(gfx, sb_x, sb_y, sw, sb_h,
        sb_r, sb_r, sb_r, sb_r, th.line[0], th.line[1], th.line[2], 1);
    int32_t thumb_h = (int32_t)(((int64_t)sb_h) / pages);
    int32_t min_thumb = ebook_goto_sc_min1(18, a);
    if (thumb_h < min_thumb) thumb_h = min_thumb;
    if (thumb_h > sb_h) thumb_h = sb_h;
    int32_t travel = sb_h - thumb_h;
    int32_t max_scroll = pages - 1;
    int32_t thumb_y = sb_y;
    if (max_scroll > 0 && travel > 0) {
        thumb_y = sb_y + (int32_t)(((int64_t)travel * cur_page) / max_scroll);
    }
    gfx_draw_rounded_rectangle(gfx, sb_x, thumb_y, sw, thumb_h,
        sb_r, sb_r, sb_r, sb_r, th.accent[0], th.accent[1], th.accent[2], 150);
}

// ===============================================================================
// “跳转到页”全屏界面（分辨率自适应 + 亮/暗双主题）
//
// 视觉与原生设置/菜单/音乐盒统一：渐变背景、圆角卡片、强调色确认键；
// 几何以 320x240 为设计基准、按实际分辨率等比缩放，字体按可用框高逐级适配。
// 交互：按下即高亮、滑出按钮取消、退格长按连删；输入行实时校验范围，
// 确认非法时夹到 [1, total]，空输入留在当前界面并提示；触屏右上角“取消”退出。
// 数字/退格只重绘输入卡片与变化的键帽，借助脏区推帧避免整屏闪烁。
// ===============================================================================

#define EBOOK_GOTO_COLS        (4)
#define EBOOK_GOTO_ROWS        (3)
#define EBOOK_GOTO_KEY_COUNT   (EBOOK_GOTO_COLS * EBOOK_GOTO_ROWS)
#define EBOOK_GOTO_ID_BACKSPACE (3)   // 第 0 行第 3 列
#define EBOOK_GOTO_ID_CONFIRM   (11)  // 第 2 行第 3 列
#define EBOOK_GOTO_ID_CANCEL    (EBOOK_GOTO_KEY_COUNT)
#define EBOOK_GOTO_BTN_COUNT    (EBOOK_GOTO_KEY_COUNT + 1)

static const wchar_t *const S_EBOOK_GOTO_LABEL[EBOOK_GOTO_ROWS][EBOOK_GOTO_COLS] = {
    {L"1", L"2", L"3", L"退格"},
    {L"4", L"5", L"6", L"0"},
    {L"7", L"8", L"9", L"确认"},
};

// 与 ui_settings.c / ui.c 菜单调色板同一套数值，保证亮暗主题切换时观感一致
// （跳页与书签两个全屏界面共用）
typedef struct {
    uint8_t bg_top[3];
    uint8_t bg_bot[3];
    uint8_t card[3];
    uint8_t card_edge[3];
    uint8_t field_bg[3];
    uint8_t key[3];
    uint8_t key_press[3];
    uint8_t key_edge[3];
    uint8_t surface[3];
    uint8_t pill_bg[3];
    uint8_t surface_press[3];
    uint8_t text[3];
    uint8_t dim[3];
    uint8_t accent[3];
    uint8_t accent_press[3];
    uint8_t accent_ink[3];
    uint8_t accent_soft[3];
    uint8_t on_accent[3];
    uint8_t on_accent_press[3];
    uint8_t warn[3];
    uint8_t danger[3];
    uint8_t danger_press[3];
    uint8_t danger_soft[3];
} EbookGotoPalette;

static void ebook_goto_palette(Global_State *gs, EbookGotoPalette *p) {
    static const EbookGotoPalette dark = {
        .bg_top          = {13, 16, 22},
        .bg_bot          = {22, 28, 38},
        .card            = {27, 33, 44},
        .card_edge       = {42, 52, 68},
        .field_bg        = {17, 22, 30},
        .key             = {37, 46, 60},
        .key_press       = {58, 74, 96},
        .key_edge        = {52, 63, 79},
        .surface         = {37, 46, 60},
        .pill_bg         = {37, 46, 60},
        .surface_press   = {58, 74, 96},
        .text            = {237, 242, 249},
        .dim             = {138, 150, 168},
        .accent          = {102, 204, 255},
        .accent_press    = {62, 168, 220},
        .accent_ink      = {102, 204, 255},
        .accent_soft     = {26, 52, 70},
        .on_accent       = {10, 20, 32},
        .on_accent_press = {10, 20, 32},
        .warn            = {248, 113, 113},
        .danger          = {248, 113, 113},
        .danger_press    = {150, 55, 60},
        .danger_soft     = {74, 32, 36},
    };
    static const EbookGotoPalette light = {
        .bg_top          = {246, 248, 252},
        .bg_bot          = {228, 235, 245},
        .card            = {255, 255, 255},
        .card_edge       = {218, 226, 238},
        .field_bg        = {243, 247, 252},
        .key             = {255, 255, 255},
        .key_press       = {212, 226, 242},
        .key_edge        = {205, 215, 230},
        .surface         = {238, 243, 250},
        .pill_bg         = {255, 255, 255},
        .surface_press   = {212, 226, 242},
        .text            = {24, 32, 46},
        .dim             = {104, 118, 136},
        .accent          = {102, 204, 255},
        .accent_press    = {23, 74, 184},
        .accent_ink      = {12, 132, 186},
        .accent_soft     = {222, 242, 253},
        .on_accent       = {8, 24, 36},
        .on_accent_press = {255, 255, 255},
        .warn            = {220, 38, 38},
        .danger          = {220, 38, 38},
        .danger_press    = {175, 28, 28},
        .danger_soft     = {253, 228, 228},
    };
    *p = (gs->ui_color_style == UI_COLOR_LIGHT) ? light : dark;
}

typedef struct {
    int32_t w, h, a;
    int32_t header_h;
    int32_t margin_x, margin_y;
    int32_t card_x, card_y, card_w, card_h, card_r;
    int32_t card_pad_x, card_pad_y;
    int32_t field_x, field_y, field_w, field_h, field_r;
    int32_t key_x, key_y, key_w, key_h;
    int32_t cell_w, cell_h, gap, key_r;
    int32_t cancel_x, cancel_y, cancel_w, cancel_h;
    uint32_t title_font, cancel_font, info_font, input_font, key_font;
    int32_t title_lh, cancel_lh, info_lh, input_lh, key_lh;
} EbookGotoLayout;

static inline int32_t ebook_goto_sc(int32_t design, int32_t a) {
    if (design >= 0) return (design * a + 6) / 12;
    return -(((-design) * a + 6) / 12);
}

static inline int32_t ebook_goto_sc_min1(int32_t design, int32_t a) {
    int32_t v = ebook_goto_sc(design, a);
    return (v < 1) ? 1 : v;
}

// 分辨率基准单位（与 ui.c 的 ui_menu_unit / font_scale.c 的 screen_k2 同一口径），
// 再按真实宽高做一次小屏兜底，保证 128x64 等极小屏也能等比压缩。
static int32_t ebook_goto_unit(Nano_GFX *gfx) {
    int32_t w = (gfx != NULL) ? (int32_t)gfx->width : 320;
    int32_t h = (gfx != NULL) ? (int32_t)gfx->height : 240;
    if (w < 1) w = 320;
    if (h < 1) h = 240;
    int32_t k2w = (w * 2 + 160) / 320;
    int32_t k2h = (h * 2 + 120) / 240;
    int32_t k2 = (k2w < k2h) ? k2w : k2h;
    if (k2 < 1) k2 = 1;
    int32_t a = (12 * k2 + 1) / 2;
    int32_t aw = (w * 12 + 160) / 320;
    int32_t ah = (h * 12 + 120) / 240;
    if (aw < 1) aw = 1;
    if (ah < 1) ah = 1;
    if (a > aw) a = aw;
    if (a > ah) a = ah;
    if (a < 1) a = 1;
    return a;
}

static uint32_t ebook_goto_fit_font(int32_t box_h, int32_t pad, int32_t max_px,
                                    int32_t bold, int32_t *out_lh) {
    if (max_px > FONT_SCALE_MAX_PX) max_px = FONT_SCALE_MAX_PX;
    if (max_px < FONT_SCALE_MIN_PX) max_px = FONT_SCALE_MIN_PX;
    if (box_h < 1) box_h = 1;
    for (int32_t px = max_px; px >= FONT_SCALE_MIN_PX; px--) {
        uint32_t fid = GFX_FONT_PX(px);
        if (bold) fid = GFX_FONT_BOLD(fid);
        int32_t lh = gfx_font_line_height(fid);
        if (lh + pad <= box_h) {
            if (out_lh != NULL) *out_lh = lh;
            return fid;
        }
    }
    uint32_t fid = GFX_FONT_PX(FONT_SCALE_MIN_PX);
    if (bold) fid = GFX_FONT_BOLD(fid);
    if (out_lh != NULL) *out_lh = gfx_font_line_height(fid);
    return fid;
}

static void ebook_goto_layout(Global_State *gs, EbookGotoLayout *L) {
    memset(L, 0, sizeof(*L));
    Nano_GFX *gfx = gs->gfx;
    int32_t W = (gfx != NULL) ? (int32_t)gfx->width : 320;
    int32_t H = (gfx != NULL) ? (int32_t)gfx->height : 240;
    if (W < 1) W = 1;
    if (H < 1) H = 1;
    int32_t a = ebook_goto_unit(gfx);
    if (a < 1) a = 1;
    L->w = W; L->h = H; L->a = a;

    int32_t header_h = ui_theme_header_height(gs);
    if (header_h > H / 4) header_h = H / 4;
    if (header_h < 1) header_h = 1;
    L->header_h = header_h;

    L->margin_x = ebook_goto_sc(10, a);
    if (L->margin_x > W / 5) L->margin_x = W / 20;
    if (L->margin_x < 0) L->margin_x = 0;
    L->margin_y = ebook_goto_sc(8, a);
    if (L->margin_y > H / 10) L->margin_y = H / 20;
    if (L->margin_y < 0) L->margin_y = 0;

    int32_t gap = ebook_goto_sc_min1(6, a);
    L->gap = gap;
    int32_t avail_h = H - header_h - L->margin_y * 2;
    if (avail_h < 1) avail_h = 1;
    int32_t min_cell_h = ebook_goto_sc_min1(14, a);
    int32_t card_h = ebook_goto_sc(58, a);
    int32_t max_card_h = avail_h - gap - (EBOOK_GOTO_ROWS * min_cell_h + (EBOOK_GOTO_ROWS - 1) * gap);
    if (max_card_h < 1) max_card_h = 1;
    if (card_h > max_card_h) card_h = max_card_h;
    int32_t min_card_h = ebook_goto_sc_min1(24, a);
    if (card_h < min_card_h && max_card_h >= min_card_h) card_h = min_card_h;
    if (card_h < 1) card_h = 1;

    L->card_x = L->margin_x;
    L->card_w = W - 2 * L->margin_x;
    if (L->card_w < 1) { L->card_x = 0; L->card_w = W; }
    L->card_y = header_h + L->margin_y;
    L->card_h = card_h;
    L->card_r = ebook_goto_sc_min1(12, a);
    int32_t card_min_dim = (L->card_w < L->card_h) ? L->card_w : L->card_h;
    if (L->card_r > card_min_dim / 2) L->card_r = card_min_dim / 2;
    if (L->card_r < 0) L->card_r = 0;

    // 页眉右上角“取消”胶囊
    int32_t cancel_w = ebook_goto_sc(58, a);
    if (cancel_w > W / 2) cancel_w = W / 2;
    if (cancel_w < 1) cancel_w = 1;
    int32_t cancel_h = ebook_goto_sc(24, a);
    if (header_h > 2 && cancel_h > header_h - 2) cancel_h = header_h - 2;
    if (cancel_h < 1) cancel_h = 1;
    L->cancel_w = cancel_w;
    L->cancel_h = cancel_h;
    L->cancel_x = W - L->margin_x - cancel_w;
    if (L->cancel_x < 0) L->cancel_x = 0;
    L->cancel_y = (header_h - cancel_h) / 2;
    if (L->cancel_y < 0) L->cancel_y = 0;

    // 数字键盘：均分剩余区域
    L->key_x = L->margin_x;
    L->key_w = W - 2 * L->margin_x;
    if (L->key_w < 1) { L->key_x = 0; L->key_w = W; }
    L->key_y = L->card_y + L->card_h + gap;
    int32_t key_bottom = H - L->margin_y;
    L->key_h = key_bottom - L->key_y;
    if (L->key_h < 1) L->key_h = 1;
    int32_t cell_w = (L->key_w - (EBOOK_GOTO_COLS - 1) * gap) / EBOOK_GOTO_COLS;
    int32_t cell_h = (L->key_h - (EBOOK_GOTO_ROWS - 1) * gap) / EBOOK_GOTO_ROWS;
    if (cell_w < 1) cell_w = 1;
    if (cell_h < 1) cell_h = 1;
    L->cell_w = cell_w;
    L->cell_h = cell_h;
    L->key_r = ebook_goto_sc_min1(8, a);
    int32_t cell_min_dim = (cell_w < cell_h) ? cell_w : cell_h;
    if (L->key_r > cell_min_dim / 3) L->key_r = cell_min_dim / 3;
    if (L->key_r < 1) L->key_r = 1;

    // 字体：按各自控件可用高度取能放下的最大字号
    L->title_font = ebook_goto_fit_font(header_h, ebook_goto_sc(4, a),
        font_scale_px(FONT_ROLE_LARGE), 1, &L->title_lh);
    L->cancel_font = ebook_goto_fit_font(cancel_h, ebook_goto_sc(2, a),
        font_scale_px(FONT_ROLE_MEDIUM), 0, &L->cancel_lh);

    int32_t pad_x = ebook_goto_sc(8, a);
    int32_t pad_y = ebook_goto_sc(5, a);
    if (pad_x * 2 >= L->card_w) pad_x = 0;
    if (pad_y * 2 >= L->card_h) pad_y = 0;
    L->card_pad_x = pad_x;
    L->card_pad_y = pad_y;

    int32_t info_box_h = ebook_goto_sc(18, a);
    if (info_box_h < 1) info_box_h = 1;
    L->info_font = ebook_goto_fit_font(info_box_h, 0,
        font_scale_px(FONT_ROLE_MEDIUM), 0, &L->info_lh);

    int32_t field_gap = ebook_goto_sc(2, a);
    int32_t inner_h = L->card_h - pad_y * 2;
    int32_t field_h = inner_h - L->info_lh - field_gap;
    int32_t min_field_h = ebook_goto_sc_min1(18, a);
    if (field_h < min_field_h) {
        field_h = min_field_h;
        if (field_h > inner_h - 2) field_h = (inner_h > 2) ? (inner_h - 2) : 1;
    }
    if (field_h < 1) field_h = 1;
    L->field_x = L->card_x + pad_x;
    L->field_w = L->card_w - pad_x * 2;
    if (L->field_w < 1) { L->field_x = L->card_x; L->field_w = L->card_w; }
    L->field_y = L->card_y + pad_y + L->info_lh + field_gap;
    int32_t max_field_bottom = L->card_y + L->card_h - pad_y;
    if (L->field_y + field_h > max_field_bottom) {
        field_h = max_field_bottom - L->field_y;
        if (field_h < 1) {
            field_h = 1;
            L->field_y = max_field_bottom - 1;
            if (L->field_y < L->card_y) L->field_y = L->card_y;
        }
    }
    L->field_h = field_h;
    L->field_r = ebook_goto_sc_min1(8, a);
    int32_t field_min_dim = (L->field_w < L->field_h) ? L->field_w : L->field_h;
    if (L->field_r > field_min_dim / 3) L->field_r = field_min_dim / 3;
    if (L->field_r < 1) L->field_r = 1;

    L->input_font = ebook_goto_fit_font(L->field_h, ebook_goto_sc(4, a),
        font_scale_px(FONT_ROLE_LARGE), 1, &L->input_lh);
    L->key_font = ebook_goto_fit_font(cell_h, ebook_goto_sc(4, a),
        font_scale_px(FONT_ROLE_LARGE), 0, &L->key_lh);
}

// 背景纵向渐变：按全局 8px 带对齐，使局部清底重绘与整屏首帧颜色逐条一致
static void ebook_goto_paint_bg(Nano_GFX *gfx, const EbookGotoPalette *p,
                                int32_t x, int32_t y, int32_t w, int32_t h) {
    if (gfx == NULL || w <= 0 || h <= 0) return;
    int32_t W = (int32_t)gfx->width;
    int32_t H = (int32_t)gfx->height;
    if (x < 0) { w += x; x = 0; }
    if (y < 0) { h += y; y = 0; }
    if (x + w > W) w = W - x;
    if (y + h > H) h = H - y;
    if (w <= 0 || h <= 0) return;
    int32_t denom = (H > 1) ? (H - 1) : 1;
    int32_t y_end = y + h;
    int32_t yy = y;
    while (yy < y_end) {
        int32_t band_start = (yy / 8) * 8;
        int32_t band_end = band_start + 8;
        int32_t ye = (band_end < y_end) ? band_end : y_end;
        int32_t t = (band_start * 255) / denom;
        if (t < 0) t = 0;
        if (t > 255) t = 255;
        uint8_t r = (uint8_t)(p->bg_top[0] + ((int32_t)p->bg_bot[0] - (int32_t)p->bg_top[0]) * t / 255);
        uint8_t g = (uint8_t)(p->bg_top[1] + ((int32_t)p->bg_bot[1] - (int32_t)p->bg_top[1]) * t / 255);
        uint8_t b = (uint8_t)(p->bg_top[2] + ((int32_t)p->bg_bot[2] - (int32_t)p->bg_top[2]) * t / 255);
        gfx_draw_rectangle(gfx, (uint32_t)x, (uint32_t)yy, (uint32_t)w, (uint32_t)(ye - yy), r, g, b, 1);
        yy = ye;
    }
}

static void ebook_panel_paint_header(Global_State *gs, const EbookGotoPalette *p,
                                     int32_t w, int32_t header_h, int32_t a, int32_t margin_x,
                                     uint32_t title_font, int32_t title_lh,
                                     const wchar_t *title) {
    Nano_GFX *gfx = gs->gfx;
    int32_t bar_w = ebook_goto_sc_min1(3, a);
    int32_t bar_h = ebook_goto_sc(14, a);
    int32_t bar_max_h = header_h - ebook_goto_sc(4, a);
    if (bar_h > bar_max_h) bar_h = bar_max_h;
    if (bar_h < bar_w) bar_h = bar_w;
    if (bar_h > header_h) bar_h = header_h;
    if (bar_h < 1) bar_h = 1;
    int32_t left = margin_x;
    int32_t bar_y = (header_h - bar_h) / 2;
    if (bar_y < 0) bar_y = 0;
    gfx_draw_rounded_rectangle(gfx, left, bar_y, bar_w, bar_h,
        bar_w / 2, bar_w / 2, bar_w / 2, bar_w / 2,
        p->accent[0], p->accent[1], p->accent[2], 1);

    int32_t title_x = left + bar_w + ebook_goto_sc(6, a);
    int32_t title_y = (header_h - title_lh) / 2;
    if (title_y < 0) title_y = 0;
    gfx_font_draw_text(gfx, title_font, (wchar_t *)title, title_x, title_y,
        p->text[0], p->text[1], p->text[2], 1);

    if (header_h >= 1) {
        gfx_draw_rectangle(gfx, 0, (uint32_t)(header_h - 1), (uint32_t)w, 1,
            p->card_edge[0], p->card_edge[1], p->card_edge[2], 1);
    }
}

static int32_t ebook_goto_parse_digits(void) {
    int32_t v = 0;
    for (int32_t i = 0; i < s_goto_len; i++) {
        if (s_goto_digits[i] < '0' || s_goto_digits[i] > '9') continue;
        v = v * 10 + (s_goto_digits[i] - '0');
        if (v > 999999) { v = 999999; break; }
    }
    return v;
}

static int32_t ebook_goto_current_page(Global_State *gs) {
    Widget_Textarea_State *ta = gs->w_textarea_main;
    int32_t lines_per_page = (s_view_lines > 0) ? s_view_lines : 1;
    int32_t cur = (s_buf_start_line + ta->current_line) / lines_per_page + 1;
    int32_t total = (s_page_count > 0) ? s_page_count : 1;
    if (cur < 1) cur = 1;
    if (cur > total) cur = total;
    return cur;
}

static void ebook_goto_hint_text(wchar_t *out, size_t n, const EbookGotoPalette *p,
                                 const uint8_t **color) {
    int32_t total = (s_page_count > 0) ? s_page_count : 1;
    if (s_goto_len <= 0) {
        if (s_goto_need_input) {
            swprintf(out, n, L"请输入页码");
            *color = p->warn;
        }
        else {
            swprintf(out, n, L"范围 1-%d", total);
            *color = p->dim;
        }
        return;
    }
    int32_t target = ebook_goto_parse_digits();
    if (target < 1) {
        swprintf(out, n, L"请输入 1-%d", total);
        *color = p->warn;
    }
    else if (target > total) {
        swprintf(out, n, L"超出范围 1-%d", total);
        *color = p->warn;
    }
    else {
        swprintf(out, n, L"跳转到第 %d 页", target);
        *color = p->accent_ink;
    }
}

static void ebook_goto_paint_card(Global_State *gs, const EbookGotoLayout *L,
                                  const EbookGotoPalette *p) {
    Nano_GFX *gfx = gs->gfx;
    // 先用同一条背景渐变清掉旧卡片（含圆角抗锯齿像素），再重绘卡片
    ebook_goto_paint_bg(gfx, p, L->card_x, L->card_y, L->card_w, L->card_h);

    int32_t r = L->card_r;
    gfx_draw_rounded_rectangle(gfx, L->card_x, L->card_y, L->card_w, L->card_h,
        r, r, r, r, p->card_edge[0], p->card_edge[1], p->card_edge[2], 1);
    if (L->card_w > 2 && L->card_h > 2) {
        int32_t ir = (r > 1) ? (r - 1) : 0;
        gfx_draw_rounded_rectangle(gfx, L->card_x + 1, L->card_y + 1,
            L->card_w - 2, L->card_h - 2, ir, ir, ir, ir,
            p->card[0], p->card[1], p->card[2], 1);
    }

    int32_t total = (s_page_count > 0) ? s_page_count : 1;
    int32_t cur_page = ebook_goto_current_page(gs);
    wchar_t cur_buf[48];
    wchar_t hint_buf[48];
    const uint8_t *hint_color = p->dim;
    swprintf(cur_buf, 48, L"当前 %d/%d", cur_page, total);
    ebook_goto_hint_text(hint_buf, 48, p, &hint_color);
    int32_t inner_w = L->card_w - L->card_pad_x * 2;
    if (inner_w < 1) inner_w = 1;
    int32_t min_gap = ebook_goto_sc(6, L->a);
    int32_t hint_w = gfx_font_measure_text(L->info_font, hint_buf);
    int32_t cur_w = gfx_font_measure_text(L->info_font, cur_buf);
    if (cur_w + min_gap + hint_w > inner_w) {
        swprintf(cur_buf, 48, L"%d/%d", cur_page, total);
        cur_w = gfx_font_measure_text(L->info_font, cur_buf);
    }
    if (cur_w + min_gap + hint_w > inner_w) cur_buf[0] = L'\0';
    int32_t info_y = L->card_y + L->card_pad_y;
    if (cur_buf[0] != L'\0') {
        gfx_font_draw_text(gfx, L->info_font, cur_buf,
            L->card_x + L->card_pad_x, info_y,
            p->dim[0], p->dim[1], p->dim[2], 1);
    }
    int32_t hint_x = L->card_x + L->card_w - L->card_pad_x - hint_w;
    if (hint_x < L->card_x + L->card_pad_x) hint_x = L->card_x + L->card_pad_x;
    gfx_font_draw_text(gfx, L->info_font, hint_buf, hint_x, info_y,
        hint_color[0], hint_color[1], hint_color[2], 1);

    // 输入框：空/合法/超范围用不同边框色提示
    const uint8_t *edge = p->card_edge;
    if (s_goto_len > 0) {
        int32_t target = ebook_goto_parse_digits();
        edge = (target >= 1 && target <= total) ? p->accent : p->warn;
    }
    else if (s_goto_need_input) {
        edge = p->warn;
    }
    int32_t fr = L->field_r;
    gfx_draw_rounded_rectangle(gfx, L->field_x, L->field_y, L->field_w, L->field_h,
        fr, fr, fr, fr, edge[0], edge[1], edge[2], 1);
    if (L->field_w > 2 && L->field_h > 2) {
        int32_t ir = (fr > 1) ? (fr - 1) : 0;
        gfx_draw_rounded_rectangle(gfx, L->field_x + 1, L->field_y + 1,
            L->field_w - 2, L->field_h - 2, ir, ir, ir, ir,
            p->field_bg[0], p->field_bg[1], p->field_bg[2], 1);
    }

    if (s_goto_len == 0) {
        gfx_font_draw_text_centered(gfx, L->input_font, (wchar_t *)L"输入页码",
            L->field_x + L->field_w / 2, L->field_y + L->field_h / 2,
            p->dim[0], p->dim[1], p->dim[2], 1);
    }
    else {
        wchar_t digits_w[EBOOK_MAX_GOTO_DIGITS + 2];
        for (int32_t i = 0; i < s_goto_len; i++) digits_w[i] = (wchar_t)s_goto_digits[i];
        digits_w[s_goto_len] = L'\0';
        wchar_t caret_w[2] = {L'_', L'\0'};
        int32_t dw = gfx_font_measure_text(L->input_font, digits_w);
        int32_t cw = gfx_font_measure_text(L->input_font, caret_w);
        int32_t total_w = dw + cw;
        int32_t pad_x = ebook_goto_sc(4, L->a);
        int32_t start_x = L->field_x + (L->field_w - total_w) / 2;
        if (start_x < L->field_x + pad_x) start_x = L->field_x + pad_x;
        int32_t y_top = L->field_y + (L->field_h - L->input_lh) / 2;
        if (y_top < L->field_y) y_top = L->field_y;
        gfx_font_draw_text(gfx, L->input_font, digits_w, start_x, y_top,
            p->text[0], p->text[1], p->text[2], 1);
        gfx_font_draw_text(gfx, L->input_font, caret_w, start_x + dw, y_top,
            p->accent_ink[0], p->accent_ink[1], p->accent_ink[2], 1);
    }
}

static void ebook_goto_build_buttons(const EbookGotoLayout *L,
                                     Ui_Button out[EBOOK_GOTO_BTN_COUNT]) {
    int32_t pdy = ebook_goto_sc(1, L->a);
    if (pdy < 1) pdy = 1;
    if (pdy > 3) pdy = 3;
    for (int32_t row = 0; row < EBOOK_GOTO_ROWS; row++) {
        for (int32_t col = 0; col < EBOOK_GOTO_COLS; col++) {
            int32_t idx = row * EBOOK_GOTO_COLS + col;
            int32_t x = L->key_x + col * (L->cell_w + L->gap);
            int32_t y = L->key_y + row * (L->cell_h + L->gap);
            ui_button_init(&out[idx], idx, x, y, L->cell_w, L->cell_h);
            out[idx].style = UI_BTN_STYLE_ROUNDED;
            out[idx].radius = (int16_t)L->key_r;
            out[idx].flags = UI_BTN_FLAG_DRAW_BG | UI_BTN_FLAG_DRAW_BORDER;
            out[idx].font_id = L->key_font;
            out[idx].press_text_dy = (int8_t)pdy;
            ui_button_set_text(&out[idx], S_EBOOK_GOTO_LABEL[row][col], NULL);
            if (idx == EBOOK_GOTO_ID_BACKSPACE) {
                out[idx].repeat_delay_ms = 450;
                out[idx].repeat_interval_ms = 70;
            }
        }
    }
    Ui_Button *cancel = &out[EBOOK_GOTO_ID_CANCEL];
    ui_button_init(cancel, EBOOK_GOTO_ID_CANCEL,
        L->cancel_x, L->cancel_y, L->cancel_w, L->cancel_h);
    cancel->style = UI_BTN_STYLE_PILL;
    cancel->radius = (int16_t)(L->cancel_h / 2);
    cancel->flags = UI_BTN_FLAG_DRAW_BG;
    cancel->font_id = L->cancel_font;
    cancel->press_text_dy = (int8_t)pdy;
    ui_button_set_text(cancel, L"取消", NULL);
}

static Ui_RGB ebook_goto_rgb(const uint8_t c[3]) {
    return (Ui_RGB){c[0], c[1], c[2]};
}

static void ebook_goto_button_theme(Ui_Button_Theme *t, const EbookGotoPalette *p,
                                    int32_t id) {
    memset(t, 0, sizeof(*t));
    Ui_RGB nbg, pbg, nfg, pfg, edge;
    int32_t border = 0;
    if (id == EBOOK_GOTO_ID_CANCEL) {
        nbg = ebook_goto_rgb(p->pill_bg);
        pbg = ebook_goto_rgb(p->surface_press);
        nfg = ebook_goto_rgb(p->text);
        pfg = ebook_goto_rgb(p->text);
        edge = ebook_goto_rgb(p->card_edge);
    }
    else if (id == EBOOK_GOTO_ID_CONFIRM) {
        nbg = ebook_goto_rgb(p->accent);
        pbg = ebook_goto_rgb(p->accent_press);
        nfg = ebook_goto_rgb(p->on_accent);
        pfg = ebook_goto_rgb(p->on_accent_press);
        edge = ebook_goto_rgb(p->accent);
    }
    else {
        nbg = ebook_goto_rgb(p->key);
        pbg = ebook_goto_rgb(p->key_press);
        nfg = ebook_goto_rgb(p->text);
        pfg = ebook_goto_rgb(p->text);
        edge = ebook_goto_rgb(p->key_edge);
        border = 1;
    }
    for (int32_t i = 0; i < UI_BTN_VIS_COUNT; i++) {
        t->bg[i] = nbg;
        t->fg[i] = nfg;
        t->bg_alpha[i] = 1;
        t->border[i] = edge;
        t->border_alpha[i] = (uint8_t)border;
    }
    t->bg[UI_BTN_VIS_PRESSED] = pbg;
    t->fg[UI_BTN_VIS_PRESSED] = pfg;
    t->bg[UI_BTN_VIS_SELECTED] = nbg;
    t->fg[UI_BTN_VIS_SELECTED] = nfg;
    t->bg[UI_BTN_VIS_SELECTED_PRESSED] = pbg;
    t->fg[UI_BTN_VIS_SELECTED_PRESSED] = pfg;
    t->bg[UI_BTN_VIS_DISABLED] = nbg;
    t->fg[UI_BTN_VIS_DISABLED] = ebook_goto_rgb(p->dim);
}

static void ebook_goto_draw_button(Global_State *gs, const EbookGotoPalette *p,
                                   const Ui_Button *b, Ui_Button_Visual vis) {
    Ui_Button_Theme theme;
    ebook_goto_button_theme(&theme, p, b->id);
    ui_button_draw(gs->gfx, b, &theme, vis);
}

static void ebook_goto_repaint_button(Global_State *gs, const EbookGotoLayout *L,
                                      const EbookGotoPalette *p, Ui_Button *buttons,
                                      const Ui_Button_Tracker *tracker, int32_t id) {
    if (id < 0 || id >= EBOOK_GOTO_BTN_COUNT) return;
    Ui_Button *b = &buttons[id];
    // 先用背景渐变原位清底，再按当前按压态重画（避免圆角/文字残影）
    ebook_goto_paint_bg(gs->gfx, p, b->x, b->y, b->w, b->h);
    (void)L;
    ebook_goto_draw_button(gs, p, b, ui_button_visual(b, tracker));
}

static int32_t ui_ebook_goto_confirm(Key_Event *key_event, Global_State *global_state) {
    if (s_goto_len <= 0) {
        s_goto_need_input = 1;
        return 0;
    }
    s_goto_digits[s_goto_len] = '\0';
    int32_t total = (s_page_count > 0) ? s_page_count : 1;
    int32_t p = ebook_goto_parse_digits();
    if (p < 1) p = 1;
    if (p > total) p = total;
    s_goto_active = 0;
    // 跳页：窗口起点对齐到目标页首行，视口置于缓冲区顶部
    ebook_load_window(key_event, global_state, (p - 1) * s_view_lines);
    return 1;
}

static void ui_ebook_goto_render_full(Key_Event *key_event, Global_State *global_state) {
    (void)key_event;
    EbookGotoLayout L;
    EbookGotoPalette p;
    ebook_goto_layout(global_state, &L);
    ebook_goto_palette(global_state, &p);
    ebook_goto_paint_bg(global_state->gfx, &p, 0, 0, L.w, L.h);
    ebook_panel_paint_header(global_state, &p, L.w, L.header_h, L.a, L.margin_x,
        L.title_font, L.title_lh, L"跳转到页");
    ebook_goto_paint_card(global_state, &L, &p);
    Ui_Button buttons[EBOOK_GOTO_BTN_COUNT];
    ebook_goto_build_buttons(&L, buttons);
    for (int32_t i = 0; i < EBOOK_GOTO_BTN_COUNT; i++) {
        ebook_goto_draw_button(global_state, &p, &buttons[i], UI_BTN_VIS_NORMAL);
    }
    gfx_refresh(global_state->gfx);
}

static void ui_ebook_goto_enter(Key_Event *key_event, Global_State *global_state) {
    s_goto_active = 1;
    s_goto_len = 0;
    s_goto_digits[0] = '\0';
    s_goto_need_input = 0;
    s_eb_fling_vel = 0.0f;
    ui_button_tracker_reset(&s_goto_tracker);
    s_goto_tracker.follow_press = 1;
    s_goto_tracker.require_up_edge = 1;
    EbookGotoLayout L;
    ebook_goto_layout(global_state, &L);
    int32_t th = ebook_goto_sc(6, L.a);
    if (th < 2) th = 2;
    s_goto_tracker.drag_threshold = th;
    ui_ebook_goto_render_full(key_event, global_state);
}

static int32_t ui_ebook_goto_event_handler(Key_Event *key_event, Global_State *global_state) {
    EbookGotoLayout L;
    EbookGotoPalette p;
    ebook_goto_layout(global_state, &L);
    ebook_goto_palette(global_state, &p);

    Ui_Button buttons[EBOOK_GOTO_BTN_COUNT];
    ebook_goto_build_buttons(&L, buttons);
    Ui_Button_Group group;
    group.items = buttons;
    group.count = EBOOK_GOTO_BTN_COUNT;
    group.theme = NULL;
    group.clip_x0 = 0;
    group.clip_y0 = 0;
    group.clip_x1 = 0;
    group.clip_y1 = 0;

    int32_t th = ebook_goto_sc(6, L.a);
    if (th < 2) th = 2;
    s_goto_tracker.drag_threshold = th;

    int32_t prev_pressed = (s_goto_tracker.press_visual
        && s_goto_tracker.pressed_id != UI_BTN_ID_NONE) ? s_goto_tracker.pressed_id : UI_BTN_ID_NONE;
    Ui_Button_Result res = ui_button_group_event(&group, &s_goto_tracker, key_event,
                                                 global_state->timestamp);
    int32_t next_pressed = (s_goto_tracker.press_visual
        && s_goto_tracker.pressed_id != UI_BTN_ID_NONE) ? s_goto_tracker.pressed_id : UI_BTN_ID_NONE;

    int32_t need_buttons = res.visual_changed && (prev_pressed != next_pressed);
    int32_t need_card = 0;
    int32_t need_refresh = 0;

    int32_t clicked = res.clicked_id;
    if (clicked != UI_BTN_ID_NONE) {
        if (clicked == EBOOK_GOTO_ID_CANCEL) {
            s_goto_active = 0;
            ui_button_tracker_reset(&s_goto_tracker);
            ui_ebook_reading_render(key_event, global_state);
            return 0;
        }
        if (clicked == EBOOK_GOTO_ID_CONFIRM) {
            if (ui_ebook_goto_confirm(key_event, global_state)) {
                ui_button_tracker_reset(&s_goto_tracker);
                ui_ebook_reading_render(key_event, global_state);
                return 0;
            }
            need_card = 1;
        }
        else if (clicked == EBOOK_GOTO_ID_BACKSPACE) {
            if (s_goto_len > 0) s_goto_len--;
            s_goto_need_input = 0;
            need_card = 1;
        }
        else if (clicked >= 0 && clicked < EBOOK_GOTO_KEY_COUNT) {
            int32_t row = clicked / EBOOK_GOTO_COLS;
            int32_t col = clicked % EBOOK_GOTO_COLS;
            if (!(row == 0 && col == 3) && !(row == 2 && col == 3)) {
                if (s_goto_len < EBOOK_MAX_GOTO_DIGITS) {
                    char d = (row == 1 && col == 3) ? '0'
                        : (char)('1' + row * 3 + col);
                    s_goto_digits[s_goto_len++] = d;
                    s_goto_need_input = 0;
                }
                need_card = 1;
            }
        }
    }

    // 退格长按连删（按住时组事件持续发 repeated_id）
    if (res.repeated_id == EBOOK_GOTO_ID_BACKSPACE && s_goto_tracker.press_visual
        && s_goto_len > 0) {
        s_goto_len--;
        s_goto_need_input = 0;
        need_card = 1;
    }

    // 硬按键：数字输入、←/退格删位、Enter 确认、ESC 取消
    if (key_event->is_soft_key == 0) {
        int32_t kc = key_event->key_code;
        int8_t ke = key_event->key_edge;
        if (ke == -1 && kc >= NANO_KEY_0 && kc <= NANO_KEY_9) {
            if (s_goto_len < EBOOK_MAX_GOTO_DIGITS) {
                s_goto_digits[s_goto_len++] = (char)('0' + (kc - NANO_KEY_0));
                s_goto_need_input = 0;
                need_card = 1;
            }
        }
        else if ((ke == -1 || ke == -2)
            && (kc == NANO_KEY_left || kc == NANO_KEY_backspace)) {
            if (s_goto_len > 0) {
                s_goto_len--;
                s_goto_need_input = 0;
                need_card = 1;
            }
        }
        else if (ke == -1 && kc == NANO_KEY_enter) {
            if (ui_ebook_goto_confirm(key_event, global_state)) {
                ui_button_tracker_reset(&s_goto_tracker);
                ui_ebook_reading_render(key_event, global_state);
                return 0;
            }
            need_card = 1;
        }
        else if (ke == -1 && kc == NANO_KEY_esc) {
            s_goto_active = 0;
            ui_button_tracker_reset(&s_goto_tracker);
            ui_ebook_reading_render(key_event, global_state);
            return 0;
        }
    }

    if (need_buttons) {
        if (prev_pressed >= 0 && prev_pressed < EBOOK_GOTO_BTN_COUNT) {
            ebook_goto_repaint_button(global_state, &L, &p, buttons, &s_goto_tracker, prev_pressed);
            need_refresh = 1;
        }
        if (next_pressed >= 0 && next_pressed < EBOOK_GOTO_BTN_COUNT
            && next_pressed != prev_pressed) {
            ebook_goto_repaint_button(global_state, &L, &p, buttons, &s_goto_tracker, next_pressed);
            need_refresh = 1;
        }
    }
    if (need_card) {
        ebook_goto_paint_card(global_state, &L, &p);
        need_refresh = 1;
    }
    if (need_refresh) gfx_refresh(global_state->gfx);
    return 0;
}

// ===============================================================================
// “书签”全屏界面（自适应 + 亮/暗双主题）
//
// 顶部卡片显示当前页并提供“添加书签/移除书签”按钮；下方列表按页号升序展示本书书签，
// 点条目跳转、点条目右侧“删除”移除书签。列表支持触屏拖动、滚轮、↑/↓ 选择、
// Enter 跳转、←/退格 删除选中、ESC/右上角“返回”退出。书签页号持久化到
// PLATFORM_ROOT_DIR "/data/ebook_bookmarks.txt"（按书完整路径区分，可长期保留）。
// ===============================================================================

#define EBOOK_BM_BTN_BACK       (1000)
#define EBOOK_BM_BTN_ACTION     (1001)
#define EBOOK_BM_VISIBLE_MAX    (32)

typedef struct {
    int32_t w, h, a;
    int32_t header_h;
    int32_t margin_x, margin_y;
    int32_t back_x, back_y, back_w, back_h;
    int32_t action_x, action_y, action_w, action_h, action_r;
    int32_t action_pad_x, action_pad_y;
    int32_t action_btn_x, action_btn_y, action_btn_w, action_btn_h;
    int32_t text_gap;
    int32_t list_x, list_y, list_w, list_h;
    int32_t row_h, row_gap, row_pitch, row_r, row_pad_x, line_gap;
    int32_t del_w, del_h, del_r;
    uint32_t title_font, cancel_font, small_font, body_font;
    uint32_t action_btn_font, row_font, del_font;
    int32_t title_lh, cancel_lh, small_lh, body_lh;
    int32_t action_btn_lh, row_lh, del_lh;
} EbookBmLayout;

static void ebook_bm_layout(Global_State *gs, EbookBmLayout *L) {
    memset(L, 0, sizeof(*L));
    Nano_GFX *gfx = gs->gfx;
    int32_t W = (gfx != NULL) ? (int32_t)gfx->width : 320;
    int32_t H = (gfx != NULL) ? (int32_t)gfx->height : 240;
    if (W < 1) W = 1;
    if (H < 1) H = 1;
    int32_t a = ebook_goto_unit(gfx);
    if (a < 1) a = 1;
    L->w = W; L->h = H; L->a = a;

    int32_t header_h = ui_theme_header_height(gs);
    if (header_h > H / 4) header_h = H / 4;
    if (header_h < 1) header_h = 1;
    L->header_h = header_h;

    L->margin_x = ebook_goto_sc(10, a);
    if (L->margin_x > W / 5) L->margin_x = W / 20;
    if (L->margin_x < 0) L->margin_x = 0;
    L->margin_y = ebook_goto_sc(8, a);
    if (L->margin_y > H / 10) L->margin_y = H / 20;
    if (L->margin_y < 0) L->margin_y = 0;

    int32_t back_w = ebook_goto_sc(58, a);
    if (back_w > W / 2) back_w = W / 2;
    if (back_w < 1) back_w = 1;
    int32_t back_h = ebook_goto_sc(24, a);
    if (header_h > 2 && back_h > header_h - 2) back_h = header_h - 2;
    if (back_h < 1) back_h = 1;
    L->back_w = back_w;
    L->back_h = back_h;
    L->back_x = W - L->margin_x - back_w;
    if (L->back_x < 0) L->back_x = 0;
    L->back_y = (header_h - back_h) / 2;
    if (L->back_y < 0) L->back_y = 0;

    L->action_x = L->margin_x;
    L->action_w = W - 2 * L->margin_x;
    if (L->action_w < 1) { L->action_x = 0; L->action_w = W; }
    L->action_y = header_h + L->margin_y;
    int32_t gap = ebook_goto_sc_min1(6, a);
    int32_t action_h = ebook_goto_sc(48, a);
    int32_t avail_h = H - L->margin_y - L->action_y;
    if (avail_h < 1) avail_h = 1;
    int32_t min_list_h = ebook_goto_sc(24, a);
    if (min_list_h < 1) min_list_h = 1;
    if (action_h + gap + min_list_h > avail_h) {
        action_h = avail_h - gap - min_list_h;
        int32_t min_action_h = ebook_goto_sc_min1(20, a);
        if (action_h < min_action_h && avail_h >= min_action_h) action_h = min_action_h;
        if (action_h > avail_h) action_h = avail_h;
    }
    if (action_h < 1) action_h = 1;
    L->action_h = action_h;
    L->action_r = ebook_goto_sc_min1(12, a);
    int32_t action_min_dim = (L->action_w < L->action_h) ? L->action_w : L->action_h;
    if (L->action_r > action_min_dim / 2) L->action_r = action_min_dim / 2;
    if (L->action_r < 0) L->action_r = 0;

    L->action_pad_x = ebook_goto_sc(8, a);
    int32_t pad_y = ebook_goto_sc(6, a);
    if (L->action_pad_x * 2 >= L->action_w) L->action_pad_x = 0;
    if (pad_y * 2 >= L->action_h) pad_y = 0;
    L->action_pad_y = pad_y;
    L->text_gap = ebook_goto_sc(2, a);
    if (L->text_gap < 0) L->text_gap = 0;

    int32_t btn_w = ebook_goto_sc(96, a);
    if (btn_w > L->action_w * 2 / 3) btn_w = L->action_w * 2 / 3;
    if (btn_w < 1) btn_w = 1;
    int32_t btn_h = ebook_goto_sc(28, a);
    int32_t max_btn_h = L->action_h - L->action_pad_y * 2;
    if (max_btn_h < 1) max_btn_h = L->action_h;
    if (btn_h > max_btn_h) btn_h = max_btn_h;
    if (btn_h < 1) btn_h = 1;
    L->action_btn_w = btn_w;
    L->action_btn_h = btn_h;
    L->action_btn_x = L->action_x + L->action_w - L->action_pad_x - btn_w;
    if (L->action_btn_x < L->action_x) L->action_btn_x = L->action_x;
    L->action_btn_y = L->action_y + (L->action_h - btn_h) / 2;
    if (L->action_btn_y < L->action_y) L->action_btn_y = L->action_y;

    L->list_x = L->margin_x;
    L->list_w = W - 2 * L->margin_x;
    if (L->list_w < 1) { L->list_x = 0; L->list_w = W; }
    L->list_y = L->action_y + L->action_h + gap;
    if (L->list_y > H - 1) L->list_y = H - 1;
    L->list_h = H - L->margin_y - L->list_y;
    if (L->list_h < 1) L->list_h = 1;

    L->row_h = ebook_goto_sc(42, a);
    if (L->row_h > L->list_h) L->row_h = L->list_h;
    if (L->row_h < 1) L->row_h = 1;
    L->line_gap = ebook_goto_sc(2, a);
    if (L->line_gap < 0) L->line_gap = 0;
    L->row_gap = ebook_goto_sc(4, a);
    if (L->row_gap < 0) L->row_gap = 0;
    L->row_pitch = L->row_h + L->row_gap;
    if (L->row_pitch < 1) L->row_pitch = 1;
    L->row_r = ebook_goto_sc_min1(8, a);
    int32_t row_min_dim = (L->list_w < L->row_h) ? L->list_w : L->row_h;
    if (L->row_r > row_min_dim / 3) L->row_r = row_min_dim / 3;
    if (L->row_r < 1) L->row_r = 1;
    L->row_pad_x = ebook_goto_sc(8, a);
    if (L->row_pad_x * 2 >= L->list_w) L->row_pad_x = 0;

    int32_t del_w = ebook_goto_sc(46, a);
    if (del_w > L->list_w / 2) del_w = L->list_w / 2;
    if (del_w < 1) del_w = 1;
    int32_t del_h = ebook_goto_sc(22, a);
    if (L->row_h > 4 && del_h > L->row_h - 4) del_h = L->row_h - 4;
    if (del_h > L->row_h) del_h = L->row_h;
    if (del_h < 1) del_h = 1;
    L->del_w = del_w;
    L->del_h = del_h;
    L->del_r = ebook_goto_sc_min1(6, a);
    int32_t del_min_dim = (del_w < del_h) ? del_w : del_h;
    if (L->del_r > del_min_dim / 2) L->del_r = del_min_dim / 2;
    if (L->del_r < 1) L->del_r = 1;

    L->title_font = ebook_goto_fit_font(header_h, ebook_goto_sc(4, a),
        font_scale_px(FONT_ROLE_LARGE), 1, &L->title_lh);
    L->cancel_font = ebook_goto_fit_font(back_h, ebook_goto_sc(2, a),
        font_scale_px(FONT_ROLE_MEDIUM), 0, &L->cancel_lh);
    L->small_font = ebook_goto_fit_font(ebook_goto_sc(14, a), 0,
        font_scale_px(FONT_ROLE_SMALL), 0, &L->small_lh);
    L->body_font = ebook_goto_fit_font(ebook_goto_sc(18, a), 0,
        font_scale_px(FONT_ROLE_MEDIUM), 0, &L->body_lh);
    L->action_btn_font = ebook_goto_fit_font(btn_h, ebook_goto_sc(4, a),
        font_scale_px(FONT_ROLE_MEDIUM), 0, &L->action_btn_lh);
    L->row_font = ebook_goto_fit_font(L->row_h, ebook_goto_sc(4, a),
        font_scale_px(FONT_ROLE_MEDIUM), 0, &L->row_lh);
    L->del_font = ebook_goto_fit_font(del_h, ebook_goto_sc(2, a),
        font_scale_px(FONT_ROLE_MEDIUM), 0, &L->del_lh);
}

static int32_t ebook_bm_press_dy(const EbookBmLayout *L) {
    int32_t pdy = ebook_goto_sc(1, L->a);
    if (pdy < 1) pdy = 1;
    if (pdy > 3) pdy = 3;
    return pdy;
}

static int32_t ebook_bm_has_current(Global_State *gs) {
    int32_t cur = ebook_goto_current_page(gs);
    return ebook_bm_index_of(cur) >= 0;
}

static int32_t ebook_bm_content_h(const EbookBmLayout *L) {
    if (s_bm_count <= 0) return 0;
    return s_bm_count * L->row_h + (s_bm_count - 1) * L->row_gap;
}

static int32_t ebook_bm_max_scroll(const EbookBmLayout *L) {
    int32_t max_scroll = ebook_bm_content_h(L) - L->list_h;
    return (max_scroll > 0) ? max_scroll : 0;
}

static void ebook_bm_clamp_scroll(const EbookBmLayout *L) {
    int32_t max_scroll = ebook_bm_max_scroll(L);
    if (s_bm_scroll_px < 0) s_bm_scroll_px = 0;
    if (s_bm_scroll_px > max_scroll) s_bm_scroll_px = max_scroll;
}

static void ebook_bm_ensure_selected_visible(const EbookBmLayout *L) {
    if (s_bm_selected < 0 || s_bm_selected >= s_bm_count) {
        ebook_bm_clamp_scroll(L);
        return;
    }
    int32_t top = s_bm_selected * L->row_pitch;
    int32_t bottom = top + L->row_h;
    if (top < s_bm_scroll_px) s_bm_scroll_px = top;
    if (bottom > s_bm_scroll_px + L->list_h) s_bm_scroll_px = bottom - L->list_h;
    ebook_bm_clamp_scroll(L);
}

static void ebook_bm_reset_selection_after_change(void) {
    if (s_bm_count <= 0) {
        s_bm_selected = -1;
        s_bm_scroll_px = 0;
        return;
    }
    if (s_bm_selected < 0) s_bm_selected = 0;
    if (s_bm_selected >= s_bm_count) s_bm_selected = s_bm_count - 1;
}

enum {
    EBOOK_BM_THEME_NEUTRAL = 0,
    EBOOK_BM_THEME_ACCENT,
    EBOOK_BM_THEME_DANGER
};

static void ebook_bm_make_theme(Ui_Button_Theme *t, const EbookGotoPalette *p, int32_t kind) {
    memset(t, 0, sizeof(*t));
    Ui_RGB nbg, pbg, nfg, pfg, edge;
    if (kind == EBOOK_BM_THEME_ACCENT) {
        nbg = ebook_goto_rgb(p->accent);
        pbg = ebook_goto_rgb(p->accent_press);
        nfg = ebook_goto_rgb(p->on_accent);
        pfg = ebook_goto_rgb(p->on_accent_press);
        edge = ebook_goto_rgb(p->accent);
    }
    else if (kind == EBOOK_BM_THEME_DANGER) {
        nbg = ebook_goto_rgb(p->danger_soft);
        pbg = ebook_goto_rgb(p->danger_press);
        nfg = ebook_goto_rgb(p->danger);
        pfg = (Ui_RGB){255, 255, 255};
        edge = ebook_goto_rgb(p->danger);
    }
    else {
        nbg = ebook_goto_rgb(p->pill_bg);
        pbg = ebook_goto_rgb(p->surface_press);
        nfg = ebook_goto_rgb(p->text);
        pfg = ebook_goto_rgb(p->text);
        edge = ebook_goto_rgb(p->card_edge);
    }
    for (int32_t i = 0; i < UI_BTN_VIS_COUNT; i++) {
        t->bg[i] = nbg;
        t->fg[i] = nfg;
        t->bg_alpha[i] = 1;
        t->border[i] = edge;
        t->border_alpha[i] = 0;
    }
    t->bg[UI_BTN_VIS_PRESSED] = pbg;
    t->fg[UI_BTN_VIS_PRESSED] = pfg;
    t->bg[UI_BTN_VIS_SELECTED] = nbg;
    t->fg[UI_BTN_VIS_SELECTED] = nfg;
    t->bg[UI_BTN_VIS_SELECTED_PRESSED] = pbg;
    t->fg[UI_BTN_VIS_SELECTED_PRESSED] = pfg;
    t->bg[UI_BTN_VIS_DISABLED] = nbg;
    t->fg[UI_BTN_VIS_DISABLED] = ebook_goto_rgb(p->dim);
}

static void ebook_bm_draw_button(Global_State *gs, const EbookGotoPalette *p,
                                 const Ui_Button *b, Ui_Button_Visual vis, int32_t kind) {
    Ui_Button_Theme theme;
    ebook_bm_make_theme(&theme, p, kind);
    ui_button_draw(gs->gfx, b, &theme, vis);
}

static void ebook_bm_init_back_button(const EbookBmLayout *L, Ui_Button *b) {
    ui_button_init(b, EBOOK_BM_BTN_BACK, L->back_x, L->back_y, L->back_w, L->back_h);
    b->style = UI_BTN_STYLE_PILL;
    b->radius = (int16_t)(L->back_h / 2);
    b->flags = UI_BTN_FLAG_DRAW_BG;
    b->font_id = L->cancel_font;
    b->press_text_dy = (int8_t)ebook_bm_press_dy(L);
    ui_button_set_text(b, L"返回", NULL);
}

static void ebook_bm_init_action_button(const EbookBmLayout *L, int32_t has_bm, Ui_Button *b) {
    ui_button_init(b, EBOOK_BM_BTN_ACTION,
        L->action_btn_x, L->action_btn_y, L->action_btn_w, L->action_btn_h);
    b->style = UI_BTN_STYLE_PILL;
    b->radius = (int16_t)(L->action_btn_h / 2);
    b->flags = UI_BTN_FLAG_DRAW_BG;
    b->font_id = L->action_btn_font;
    b->press_text_dy = (int8_t)ebook_bm_press_dy(L);
    ui_button_set_text(b, has_bm ? L"移除书签" : L"添加书签", NULL);
}

static void ebook_bm_repaint_back(Global_State *gs, const EbookBmLayout *L,
                                  const EbookGotoPalette *p, Ui_Button_Visual vis) {
    Ui_Button b;
    ebook_bm_init_back_button(L, &b);
    ebook_goto_paint_bg(gs->gfx, p, b.x, b.y, b.w, b.h);
    ebook_bm_draw_button(gs, p, &b, vis, EBOOK_BM_THEME_NEUTRAL);
}

static void ebook_bm_draw_action_card(Global_State *gs, const EbookBmLayout *L,
                                      const EbookGotoPalette *p, Ui_Button_Visual vis) {
    Nano_GFX *gfx = gs->gfx;
    ebook_goto_paint_bg(gfx, p, L->action_x, L->action_y, L->action_w, L->action_h);
    int32_t r = L->action_r;
    gfx_draw_rounded_rectangle(gfx, L->action_x, L->action_y, L->action_w, L->action_h,
        r, r, r, r, p->card_edge[0], p->card_edge[1], p->card_edge[2], 1);
    if (L->action_w > 2 && L->action_h > 2) {
        int32_t ir = (r > 1) ? (r - 1) : 0;
        gfx_draw_rounded_rectangle(gfx, L->action_x + 1, L->action_y + 1,
            L->action_w - 2, L->action_h - 2, ir, ir, ir, ir,
            p->card[0], p->card[1], p->card[2], 1);
    }

    int32_t cur = ebook_goto_current_page(gs);
    int32_t total = (s_page_count > 0) ? s_page_count : 1;
    int32_t has_bm = ebook_bm_index_of(cur) >= 0;
    int32_t content_h = L->small_lh + L->text_gap + L->body_lh;
    int32_t top = L->action_y + (L->action_h - content_h) / 2;
    if (top < L->action_y) top = L->action_y;
    int32_t tx = L->action_x + L->action_pad_x;
    gfx_font_draw_text(gfx, L->small_font, (wchar_t *)L"当前位置", tx, top,
        p->dim[0], p->dim[1], p->dim[2], 1);
    wchar_t page_buf[48];
    swprintf(page_buf, 48, L"第 %d / %d 页", cur, total);
    gfx_font_draw_text(gfx, L->body_font, page_buf, tx,
        top + L->small_lh + L->text_gap,
        p->text[0], p->text[1], p->text[2], 1);

    Ui_Button b;
    ebook_bm_init_action_button(L, has_bm, &b);
    ebook_bm_draw_button(gs, p, &b, vis,
        has_bm ? EBOOK_BM_THEME_DANGER : EBOOK_BM_THEME_ACCENT);
}

static void ebook_bm_fit_text(uint32_t font, const wchar_t *src, int32_t max_w,
                              wchar_t *out, int32_t out_cap) {
    if (out == NULL || out_cap <= 0) return;
    out[0] = L'\0';
    if (src == NULL || max_w <= 0 || out_cap < 2) return;
    if (gfx_font_measure_text(font, (wchar_t *)src) <= max_w) {
        int32_t l = (int32_t)wcslen(src);
        if (l > out_cap - 1) l = out_cap - 1;
        wmemcpy(out, src, (size_t)l);
        out[l] = L'\0';
        return;
    }
    int32_t len = (int32_t)wcslen(src);
    if (len > out_cap - 2) len = out_cap - 2;
    while (len > 0) {
        wmemcpy(out, src, (size_t)len);
        out[len] = L'\u2026';
        out[len + 1] = L'\0';
        if (gfx_font_measure_text(font, out) <= max_w) return;
        len--;
    }
    out[0] = L'\u2026';
    out[1] = L'\0';
}

static void ebook_bm_draw_row(Global_State *gs, const EbookBmLayout *L,
                              const EbookGotoPalette *p, int32_t idx, int32_t y,
                              const Ui_Button_Tracker *tracker) {
    Nano_GFX *gfx = gs->gfx;
    int32_t selected = (idx == s_bm_selected) ? 1 : 0;
    const uint8_t *fill = selected ? p->accent_soft : p->card;
    const uint8_t *edge = selected ? p->accent : p->card_edge;
    int32_t r = L->row_r;
    gfx_draw_rounded_rectangle(gfx, L->list_x, y, L->list_w, L->row_h,
        r, r, r, r, edge[0], edge[1], edge[2], 1);
    if (L->list_w > 2 && L->row_h > 2) {
        int32_t ir = (r > 1) ? (r - 1) : 0;
        gfx_draw_rounded_rectangle(gfx, L->list_x + 1, y + 1,
            L->list_w - 2, L->row_h - 2, ir, ir, ir, ir,
            fill[0], fill[1], fill[2], 1);
    }

    int32_t tx = L->list_x + L->row_pad_x;
    int32_t content_h = L->row_lh + L->line_gap + L->small_lh;
    int32_t top = y + (L->row_h - content_h) / 2;
    if (top < y) top = y;
    wchar_t label[32];
    swprintf(label, 32, L"第 %d 页", (int)s_bm_pages[idx]);
    gfx_font_draw_text(gfx, L->row_font, label, tx, top,
        p->text[0], p->text[1], p->text[2], 1);

    int32_t del_x = L->list_x + L->list_w - L->row_pad_x - L->del_w;
    int32_t del_y = y + (L->row_h - L->del_h) / 2;
    if (del_y < y) del_y = y;
    int32_t gap = ebook_goto_sc(6, L->a);
    int32_t total = (s_page_count > 0) ? s_page_count : 1;
    wchar_t total_buf[32];
    swprintf(total_buf, 32, L"共 %d 页", total);
    int32_t label_w = gfx_font_measure_text(L->row_font, label);
    int32_t total_w = gfx_font_measure_text(L->small_font, total_buf);
    int32_t total_x = del_x - gap - total_w;
    if (total_x > tx + label_w + gap) {
        int32_t total_y = top + (L->row_lh - L->small_lh) / 2;
        if (total_y < top) total_y = top;
        gfx_font_draw_text(gfx, L->small_font, total_buf, total_x, total_y,
            p->dim[0], p->dim[1], p->dim[2], 1);
    }

    const wchar_t *excerpt = ebook_bm_excerpt_at(idx);
    if (excerpt == NULL || excerpt[0] == L'\0') excerpt = L"（本页无文字）";
    int32_t ex_max_w = del_x - gap - tx;
    wchar_t ex_buf[EBOOK_BM_EXCERPT_MAX_CHARS + 8];
    ebook_bm_fit_text(L->small_font, excerpt, ex_max_w, ex_buf,
                      (int32_t)(sizeof(ex_buf) / sizeof(ex_buf[0])));
    if (ex_buf[0] != L'\0') {
        int32_t ex_y = top + L->row_lh + L->line_gap;
        if (ex_y < top) ex_y = top;
        gfx_font_draw_text(gfx, L->small_font, ex_buf, tx, ex_y,
            p->dim[0], p->dim[1], p->dim[2], 1);
    }

    Ui_Button del;
    ui_button_init(&del, idx, del_x, del_y, L->del_w, L->del_h);
    del.style = UI_BTN_STYLE_ROUNDED;
    del.radius = (int16_t)L->del_r;
    del.flags = UI_BTN_FLAG_DRAW_BG;
    del.font_id = L->del_font;
    del.press_text_dy = (int8_t)ebook_bm_press_dy(L);
    ui_button_set_text(&del, L"删除", NULL);
    Ui_Button_Visual vis = (tracker != NULL && tracker->press_visual
        && tracker->pressed_id == idx) ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL;
    ebook_bm_draw_button(gs, p, &del, vis, EBOOK_BM_THEME_DANGER);
}

static void ebook_bm_paint_list(Global_State *gs, const EbookBmLayout *L,
                                const EbookGotoPalette *p,
                                const Ui_Button_Tracker *tracker) {
    Nano_GFX *gfx = gs->gfx;
    ebook_goto_paint_bg(gfx, p, 0, L->list_y, L->w, L->list_h);
    if (s_bm_count <= 0) {
        wchar_t title[] = L"暂无书签";
        wchar_t hint[] = L"点击添加书签收藏当前页";
        int32_t spacing = ebook_goto_sc(4, L->a);
        int32_t block_h = L->body_lh + spacing + L->small_lh;
        int32_t top = L->list_y + (L->list_h - block_h) / 2;
        if (top < L->list_y) top = L->list_y;
        gfx_font_draw_text_centered(gfx, L->body_font, title, L->w / 2,
            top + L->body_lh / 2, p->dim[0], p->dim[1], p->dim[2], 1);
        gfx_font_draw_text_centered(gfx, L->small_font, hint, L->w / 2,
            top + L->body_lh + spacing + L->small_lh / 2,
            p->dim[0], p->dim[1], p->dim[2], 1);
        return;
    }
    ebook_bm_clamp_scroll(L);
    gfx_set_clip(gfx, L->list_x, L->list_y, L->list_w, L->list_h);
    for (int32_t i = 0; i < s_bm_count; i++) {
        int32_t y = L->list_y - s_bm_scroll_px + i * L->row_pitch;
        if (y + L->row_h <= L->list_y) continue;
        if (y >= L->list_y + L->list_h) break;
        ebook_bm_draw_row(gs, L, p, i, y, tracker);
    }
    gfx_reset_clip(gfx);
    ui_theme_draw_scrollbar(gs, L->w, L->list_y, L->list_h,
                            ebook_bm_content_h(L), L->list_h, s_bm_scroll_px);
}

static int32_t ebook_bm_build_buttons(Global_State *gs, const EbookBmLayout *L,
                                      Ui_Button out[EBOOK_BM_VISIBLE_MAX + 2]) {
    int32_t n = 0;
    ebook_bm_init_back_button(L, &out[n++]);
    ebook_bm_init_action_button(L, ebook_bm_has_current(gs), &out[n++]);
    int32_t pdy = ebook_bm_press_dy(L);
    for (int32_t i = 0; i < s_bm_count && n < EBOOK_BM_VISIBLE_MAX + 2; i++) {
        int32_t y = L->list_y - s_bm_scroll_px + i * L->row_pitch;
        if (y + L->row_h <= L->list_y) continue;
        if (y >= L->list_y + L->list_h) break;
        int32_t del_x = L->list_x + L->list_w - L->row_pad_x - L->del_w;
        int32_t del_y = y + (L->row_h - L->del_h) / 2;
        if (del_y < y) del_y = y;
        ui_button_init(&out[n], i, del_x, del_y, L->del_w, L->del_h);
        out[n].style = UI_BTN_STYLE_ROUNDED;
        out[n].radius = (int16_t)L->del_r;
        out[n].flags = UI_BTN_FLAG_DRAW_BG;
        out[n].font_id = L->del_font;
        out[n].press_text_dy = (int8_t)pdy;
        ui_button_set_text(&out[n], L"删除", NULL);
        n++;
    }
    return n;
}

static void ui_ebook_bm_render_full(Key_Event *key_event, Global_State *global_state) {
    (void)key_event;
    EbookBmLayout L;
    EbookGotoPalette p;
    ebook_bm_layout(global_state, &L);
    ebook_goto_palette(global_state, &p);
    ebook_goto_paint_bg(global_state->gfx, &p, 0, 0, L.w, L.h);
    ebook_panel_paint_header(global_state, &p, L.w, L.header_h, L.a, L.margin_x,
        L.title_font, L.title_lh, L"书签");
    Ui_Button_Visual back_vis = (s_bm_tracker.press_visual
        && s_bm_tracker.pressed_id == EBOOK_BM_BTN_BACK) ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL;
    ebook_bm_repaint_back(global_state, &L, &p, back_vis);
    Ui_Button_Visual action_vis = (s_bm_tracker.press_visual
        && s_bm_tracker.pressed_id == EBOOK_BM_BTN_ACTION) ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL;
    ebook_bm_draw_action_card(global_state, &L, &p, action_vis);
    ebook_bm_paint_list(global_state, &L, &p, &s_bm_tracker);
    gfx_refresh(global_state->gfx);
}

static void ui_ebook_bm_enter(Key_Event *key_event, Global_State *global_state) {
    s_bm_active = 1;
    s_bm_scroll_px = 0;
    s_bm_list_drag = 0;
    s_bm_drag_moved = 0;
    s_bm_drag_index = -1;
    s_bm_selected = (s_bm_count > 0) ? 0 : -1;
    s_eb_fling_vel = 0.0f;
    ui_button_tracker_reset(&s_bm_tracker);
    s_bm_tracker.follow_press = 1;
    s_bm_tracker.require_up_edge = 1;
    ui_ebook_bm_render_full(key_event, global_state);
}

static void ui_ebook_bm_close(Key_Event *key_event, Global_State *global_state) {
    s_bm_active = 0;
    s_bm_list_drag = 0;
    ui_button_tracker_reset(&s_bm_tracker);
    ui_ebook_reading_render(key_event, global_state);
}

static void ui_ebook_bm_jump(Key_Event *key_event, Global_State *global_state, int32_t page) {
    int32_t total = (s_page_count > 0) ? s_page_count : 1;
    if (page < 1) page = 1;
    if (page > total) page = total;
    s_bm_active = 0;
    s_bm_list_drag = 0;
    ui_button_tracker_reset(&s_bm_tracker);
    ebook_load_window(key_event, global_state, (page - 1) * s_view_lines);
    ui_ebook_reading_render(key_event, global_state);
}

static int32_t ui_ebook_bm_event_handler(Key_Event *key_event, Global_State *global_state) {
    EbookBmLayout L;
    EbookGotoPalette p;
    ebook_bm_layout(global_state, &L);
    ebook_goto_palette(global_state, &p);

    if (s_bm_count <= 0) {
        s_bm_selected = -1;
        s_bm_scroll_px = 0;
    }
    else {
        if (s_bm_selected < 0) s_bm_selected = 0;
        if (s_bm_selected >= s_bm_count) s_bm_selected = s_bm_count - 1;
    }
    ebook_bm_clamp_scroll(&L);

    Ui_Button buttons[EBOOK_BM_VISIBLE_MAX + 2];
    int32_t btn_count = ebook_bm_build_buttons(global_state, &L, buttons);
    Ui_Button_Group group;
    group.items = buttons;
    group.count = btn_count;
    group.theme = NULL;
    group.clip_x0 = 0;
    group.clip_y0 = 0;
    group.clip_x1 = 0;
    group.clip_y1 = 0;

    int32_t th = ebook_goto_sc(6, L.a);
    if (th < 2) th = 2;
    s_bm_tracker.drag_threshold = th;

    int32_t down_on_button = 0;
    if (key_event->touch_edge & TOUCH_EDGE_DOWN) {
        int32_t hit = ui_button_group_hit(&group,
            key_event->touch_down_x, key_event->touch_down_y);
        if (hit != UI_BTN_ID_NONE) down_on_button = 1;
    }

    int32_t prev_pressed = (s_bm_tracker.press_visual
        && s_bm_tracker.pressed_id != UI_BTN_ID_NONE) ? s_bm_tracker.pressed_id : UI_BTN_ID_NONE;
    Ui_Button_Result res = ui_button_group_event(&group, &s_bm_tracker, key_event,
                                                 global_state->timestamp);
    int32_t next_pressed = (s_bm_tracker.press_visual
        && s_bm_tracker.pressed_id != UI_BTN_ID_NONE) ? s_bm_tracker.pressed_id : UI_BTN_ID_NONE;

    int32_t need_refresh = 0;
    int32_t need_list = 0;

    int32_t clicked = res.clicked_id;
    if (clicked != UI_BTN_ID_NONE) {
        if (clicked == EBOOK_BM_BTN_BACK) {
            ui_ebook_bm_close(key_event, global_state);
            return 0;
        }
        if (clicked == EBOOK_BM_BTN_ACTION) {
            int32_t cur = ebook_goto_current_page(global_state);
            int32_t idx = ebook_bm_index_of(cur);
            int32_t added_idx = -1;
            if (idx >= 0) {
                ebook_bm_remove_at(idx);
            }
            else if (ebook_bm_add(global_state, cur)) {
                added_idx = ebook_bm_index_of(cur);
            }
            ebook_bm_reset_selection_after_change();
            if (added_idx >= 0) s_bm_selected = added_idx;
            ebook_bm_ensure_selected_visible(&L);
            ui_button_tracker_reset(&s_bm_tracker);
            ui_ebook_bm_render_full(key_event, global_state);
            return 0;
        }
        if (clicked >= 0 && clicked < s_bm_count) {
            ebook_bm_remove_at(clicked);
            ebook_bm_reset_selection_after_change();
            ebook_bm_clamp_scroll(&L);
            ui_button_tracker_reset(&s_bm_tracker);
            ui_ebook_bm_render_full(key_event, global_state);
            return 0;
        }
    }

    // 滚轮滚动书签列表
    if (key_event->wheel_dy != 0 && !s_bm_list_drag) {
        int32_t wdy = key_event->wheel_dy;
        key_event->wheel_dy = 0;
        int32_t old_scroll = s_bm_scroll_px;
        s_bm_scroll_px += wdy;
        ebook_bm_clamp_scroll(&L);
        if (s_bm_scroll_px != old_scroll) need_list = 1;
    }

    // 触屏列表：按下拖动滚动；未拖动松手点击条目跳转
    if (key_event->touch_edge & TOUCH_EDGE_DOWN) {
        int32_t tx = key_event->touch_down_x;
        int32_t ty = key_event->touch_down_y;
        if (!down_on_button
            && tx >= L.list_x && tx < L.list_x + L.list_w
            && ty >= L.list_y && ty < L.list_y + L.list_h) {
            s_bm_list_drag = 1;
            s_bm_drag_down_y = ty;
            s_bm_drag_anchor_px = s_bm_scroll_px;
            s_bm_drag_moved = 0;
            s_bm_drag_index = -1;
            int32_t rel = ty - L.list_y + s_bm_scroll_px;
            if (rel >= 0 && L.row_pitch > 0) {
                int32_t idx = rel / L.row_pitch;
                int32_t within = rel % L.row_pitch;
                if (idx >= 0 && idx < s_bm_count && within < L.row_h) {
                    s_bm_drag_index = idx;
                }
            }
        }
    }
    if (s_bm_list_drag) {
        if ((key_event->touch_edge & TOUCH_EDGE_UP) || !key_event->is_touching) {
            int32_t moved = s_bm_drag_moved;
            int32_t idx = s_bm_drag_index;
            s_bm_list_drag = 0;
            s_bm_drag_moved = 0;
            s_bm_drag_index = -1;
            if (!moved && (key_event->touch_edge & TOUCH_EDGE_UP)
                && idx >= 0 && idx < s_bm_count) {
                s_bm_selected = idx;
                ui_ebook_bm_jump(key_event, global_state, s_bm_pages[idx]);
                return 0;
            }
        }
        else if (key_event->is_touching) {
            int32_t dy = key_event->touch_y - s_bm_drag_down_y;
            int32_t drag_th = ebook_goto_sc(6, L.a);
            if (drag_th < 3) drag_th = 3;
            if (!s_bm_drag_moved && (dy > drag_th || dy < -drag_th)) s_bm_drag_moved = 1;
            if (s_bm_drag_moved) {
                int32_t old_scroll = s_bm_scroll_px;
                s_bm_scroll_px = s_bm_drag_anchor_px - dy;
                ebook_bm_clamp_scroll(&L);
                if (s_bm_scroll_px != old_scroll) need_list = 1;
            }
        }
    }

    // 实体键盘：↑/↓ 选择，Enter 跳转，←/退格 删除选中，0 添加/移除当前页，ESC 返回
    if (key_event->is_soft_key == 0) {
        int32_t kc = key_event->key_code;
        int8_t ke = key_event->key_edge;
        if (ke == -1 && kc == NANO_KEY_esc) {
            ui_ebook_bm_close(key_event, global_state);
            return 0;
        }
        if (ke == -1 && kc == NANO_KEY_enter) {
            if (s_bm_selected >= 0 && s_bm_selected < s_bm_count) {
                ui_ebook_bm_jump(key_event, global_state, s_bm_pages[s_bm_selected]);
                return 0;
            }
        }
        else if ((ke == -1 || ke == -2)
            && (kc == NANO_KEY_up || kc == NANO_KEY_down)) {
            if (s_bm_count > 0) {
                if (s_bm_selected < 0) s_bm_selected = 0;
                else {
                    s_bm_selected += (kc == NANO_KEY_up) ? -1 : 1;
                    if (s_bm_selected < 0) s_bm_selected = 0;
                    if (s_bm_selected >= s_bm_count) s_bm_selected = s_bm_count - 1;
                }
                ebook_bm_ensure_selected_visible(&L);
                need_list = 1;
            }
        }
        else if ((ke == -1 || ke == -2)
            && (kc == NANO_KEY_left || kc == NANO_KEY_backspace)) {
            if (s_bm_selected >= 0 && s_bm_selected < s_bm_count) {
                ebook_bm_remove_at(s_bm_selected);
                ebook_bm_reset_selection_after_change();
                ebook_bm_clamp_scroll(&L);
                ui_button_tracker_reset(&s_bm_tracker);
                ui_ebook_bm_render_full(key_event, global_state);
                return 0;
            }
        }
        else if (ke == -1 && kc == NANO_KEY_0) {
            int32_t cur = ebook_goto_current_page(global_state);
            int32_t idx = ebook_bm_index_of(cur);
            int32_t added_idx = -1;
            if (idx >= 0) {
                ebook_bm_remove_at(idx);
            }
            else if (ebook_bm_add(global_state, cur)) {
                added_idx = ebook_bm_index_of(cur);
            }
            ebook_bm_reset_selection_after_change();
            if (added_idx >= 0) s_bm_selected = added_idx;
            ebook_bm_ensure_selected_visible(&L);
            ui_button_tracker_reset(&s_bm_tracker);
            ui_ebook_bm_render_full(key_event, global_state);
            return 0;
        }
    }

    if (res.visual_changed && prev_pressed != next_pressed) {
        if (prev_pressed == EBOOK_BM_BTN_BACK || next_pressed == EBOOK_BM_BTN_BACK) {
            Ui_Button_Visual vis = (s_bm_tracker.press_visual
                && s_bm_tracker.pressed_id == EBOOK_BM_BTN_BACK)
                ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL;
            ebook_bm_repaint_back(global_state, &L, &p, vis);
            need_refresh = 1;
        }
        if (prev_pressed == EBOOK_BM_BTN_ACTION || next_pressed == EBOOK_BM_BTN_ACTION) {
            Ui_Button_Visual vis = (s_bm_tracker.press_visual
                && s_bm_tracker.pressed_id == EBOOK_BM_BTN_ACTION)
                ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL;
            ebook_bm_draw_action_card(global_state, &L, &p, vis);
            need_refresh = 1;
        }
        if ((prev_pressed >= 0 && prev_pressed < EBOOK_MAX_BOOKMARKS)
            || (next_pressed >= 0 && next_pressed < EBOOK_MAX_BOOKMARKS)) {
            need_list = 1;
        }
    }
    if (need_list) {
        ebook_bm_paint_list(global_state, &L, &p, &s_bm_tracker);
        need_refresh = 1;
    }
    if (need_refresh) gfx_refresh(global_state->gfx);
    return 0;
}

// ===============================================================================
// 阅读设置全屏界面（GUI 平面设计效仿 ui_settings.c）
//
// 目前只有“颜色风格”一项：提供默认 + 3 种亮色 + 1 种暗色共 5 套阅读配色，
// 同时调整正文背景/文字、顶栏背景/文字、底栏背景/文字；下方用迷你阅读界面预览。
// 选择立即生效并持久化到 data/ebook_style.txt。
// ===============================================================================

#define EBOOK_RS_BTN_BACK (2000)

typedef struct {
    int32_t w, h, a;
    int32_t header_h;
    int32_t margin_x, margin_y;
    int32_t back_x, back_y, back_w, back_h;
    int32_t sec1_y, sec1_h;
    int32_t card_x, card_y, card_w, card_h, card_r;
    int32_t chip_x[EBOOK_THEME_COUNT];
    int32_t chip_y[EBOOK_THEME_COUNT];
    int32_t chip_w, chip_h, chip_r;
    int32_t sec2_y, sec2_h;
    int32_t prev_x, prev_y, prev_w, prev_h, prev_r;
    int32_t prev_inner_x, prev_inner_y, prev_inner_w, prev_inner_h;
    int32_t prev_header_h, prev_footer_h;
    uint32_t title_font, back_font, section_font, chip_font;
    uint32_t prev_hfont, prev_ffont, prev_bfont;
    int32_t title_lh, back_lh, section_lh, chip_lh;
    int32_t prev_hlh, prev_flh, prev_blh;
} EbookRsLayout;

static void ebook_rs_layout(Global_State *gs, EbookRsLayout *L) {
    memset(L, 0, sizeof(*L));
    Nano_GFX *gfx = gs->gfx;
    int32_t W = (gfx != NULL) ? (int32_t)gfx->width : 320;
    int32_t H = (gfx != NULL) ? (int32_t)gfx->height : 240;
    if (W < 1) W = 1;
    if (H < 1) H = 1;
    int32_t a = ebook_goto_unit(gfx);
    if (a < 1) a = 1;
    L->w = W; L->h = H; L->a = a;

    int32_t header_h = ui_theme_header_height(gs);
    if (header_h > H / 4) header_h = H / 4;
    if (header_h < 1) header_h = 1;
    L->header_h = header_h;

    L->margin_x = ebook_goto_sc(10, a);
    if (L->margin_x > W / 5) L->margin_x = W / 20;
    if (L->margin_x < 0) L->margin_x = 0;
    L->margin_y = ebook_goto_sc(8, a);
    if (L->margin_y > H / 10) L->margin_y = H / 20;
    if (L->margin_y < 0) L->margin_y = 0;

    int32_t back_w = ebook_goto_sc(58, a);
    if (back_w > W / 2) back_w = W / 2;
    if (back_w < 1) back_w = 1;
    int32_t back_h = ebook_goto_sc(24, a);
    if (header_h > 2 && back_h > header_h - 2) back_h = header_h - 2;
    if (back_h < 1) back_h = 1;
    L->back_w = back_w;
    L->back_h = back_h;
    L->back_x = W - L->margin_x - back_w;
    if (L->back_x < 0) L->back_x = 0;
    L->back_y = (header_h - back_h) / 2;
    if (L->back_y < 0) L->back_y = 0;

    L->title_font = ebook_goto_fit_font(header_h, ebook_goto_sc(4, a),
        font_scale_px(FONT_ROLE_LARGE), 1, &L->title_lh);
    L->back_font = ebook_goto_fit_font(back_h, ebook_goto_sc(2, a),
        font_scale_px(FONT_ROLE_MEDIUM), 0, &L->back_lh);
    L->sec1_h = ebook_goto_sc(18, a);
    if (L->sec1_h < 1) L->sec1_h = 1;
    L->section_font = ebook_goto_fit_font(L->sec1_h, 0,
        font_scale_px(FONT_ROLE_MEDIUM), 1, &L->section_lh);
    L->sec1_y = header_h + L->margin_y;

    L->card_x = L->margin_x;
    L->card_w = W - 2 * L->margin_x;
    if (L->card_w < 1) { L->card_x = 0; L->card_w = W; }
    L->card_y = L->sec1_y + L->sec1_h;
    L->card_r = ebook_goto_sc_min1(12, a);
    int32_t card_min_dim = (L->card_w < H) ? L->card_w : H;
    if (L->card_r > card_min_dim / 2) L->card_r = card_min_dim / 2;
    if (L->card_r < 0) L->card_r = 0;

    int32_t pad_x = ebook_goto_sc(8, a);
    int32_t pad_y = ebook_goto_sc(8, a);
    int32_t gap_x = ebook_goto_sc(6, a);
    int32_t gap_y = ebook_goto_sc(6, a);
    if (pad_x * 2 >= L->card_w) pad_x = 0;
    int32_t chip_h = ebook_goto_sc(28, a);
    if (chip_h < 1) chip_h = 1;
    int32_t inner_w = L->card_w - pad_x * 2;
    if (inner_w < 1) inner_w = 1;
    int32_t cell_w = (inner_w - 2 * gap_x) / 3;
    if (cell_w < 1) cell_w = 1;
    L->chip_w = cell_w;
    L->chip_h = chip_h;
    L->chip_r = (int16_t)(chip_h / 2);
    if (L->chip_r < 1) L->chip_r = 1;
    L->card_h = pad_y * 2 + chip_h * 2 + gap_y;
    if (L->card_h < 1) L->card_h = 1;
    for (int32_t idx = 0; idx < EBOOK_THEME_COUNT; idx++) {
        int32_t row = idx / 3;
        int32_t col = idx % 3;
        int32_t row_items = (row == 0) ? 3 : (EBOOK_THEME_COUNT - 3);
        if (row_items > 3) row_items = 3;
        if (row_items < 1) row_items = 1;
        int32_t row_w = row_items * cell_w + (row_items - 1) * gap_x;
        int32_t start_x = L->card_x + (L->card_w - row_w) / 2;
        L->chip_x[idx] = start_x + col * (cell_w + gap_x);
        L->chip_y[idx] = L->card_y + pad_y + row * (chip_h + gap_y);
    }
    L->chip_font = ebook_goto_fit_font(chip_h, ebook_goto_sc(4, a),
        font_scale_px(FONT_ROLE_MEDIUM), 0, &L->chip_lh);

    L->sec2_h = L->sec1_h;
    L->sec2_y = L->card_y + L->card_h + ebook_goto_sc(6, a);
    L->prev_x = L->margin_x;
    L->prev_w = W - 2 * L->margin_x;
    if (L->prev_w < 1) { L->prev_x = 0; L->prev_w = W; }
    L->prev_y = L->sec2_y + L->sec2_h;
    L->prev_h = H - L->margin_y - L->prev_y;
    if (L->prev_h < 1) L->prev_h = 1;
    L->prev_r = ebook_goto_sc_min1(12, a);
    int32_t prev_min_dim = (L->prev_w < L->prev_h) ? L->prev_w : L->prev_h;
    if (L->prev_r > prev_min_dim / 2) L->prev_r = prev_min_dim / 2;
    if (L->prev_r < 0) L->prev_r = 0;

    int32_t prev_pad = ebook_goto_sc(6, a);
    if (prev_pad * 2 >= L->prev_w) prev_pad = 0;
    if (prev_pad * 2 >= L->prev_h) prev_pad = 0;
    L->prev_inner_x = L->prev_x + prev_pad;
    L->prev_inner_y = L->prev_y + prev_pad;
    L->prev_inner_w = L->prev_w - prev_pad * 2;
    L->prev_inner_h = L->prev_h - prev_pad * 2;
    if (L->prev_inner_w < 1) { L->prev_inner_x = L->prev_x; L->prev_inner_w = L->prev_w; }
    if (L->prev_inner_h < 1) { L->prev_inner_y = L->prev_y; L->prev_inner_h = L->prev_h; }

    int32_t hf_h = L->prev_inner_h * 26 / 100;
    if (hf_h < 1) hf_h = 1;
    if (L->prev_inner_h > 2 && hf_h * 2 >= L->prev_inner_h) {
        hf_h = (L->prev_inner_h - 2) / 2;
        if (hf_h < 1) hf_h = 1;
    }
    L->prev_header_h = hf_h;
    L->prev_footer_h = hf_h;
    int32_t body_h = L->prev_inner_h - L->prev_header_h - L->prev_footer_h;
    if (body_h < 1) body_h = 1;
    L->prev_hfont = ebook_goto_fit_font(L->prev_header_h, 0,
        font_scale_px(FONT_ROLE_SMALL), 0, &L->prev_hlh);
    L->prev_ffont = ebook_goto_fit_font(L->prev_footer_h, 0,
        font_scale_px(FONT_ROLE_SMALL), 0, &L->prev_flh);
    L->prev_bfont = ebook_goto_fit_font(body_h, ebook_goto_sc(2, a),
        font_scale_px(FONT_ROLE_MEDIUM), 0, &L->prev_blh);
}

static void ebook_rs_draw_back(Global_State *gs, const EbookRsLayout *L,
                               const EbookGotoPalette *p, Ui_Button_Visual vis) {
    ebook_goto_paint_bg(gs->gfx, p, L->back_x, L->back_y, L->back_w, L->back_h);
    Ui_Button b;
    ui_button_init(&b, EBOOK_RS_BTN_BACK, L->back_x, L->back_y, L->back_w, L->back_h);
    b.style = UI_BTN_STYLE_PILL;
    b.radius = (int16_t)(L->back_h / 2);
    b.flags = UI_BTN_FLAG_DRAW_BG;
    b.font_id = L->back_font;
    int32_t pdy = ebook_goto_sc(1, L->a);
    if (pdy < 1) pdy = 1;
    if (pdy > 3) pdy = 3;
    b.press_text_dy = (int8_t)pdy;
    ui_button_set_text(&b, L"返回", NULL);
    Ui_Button_Theme th;
    ebook_bm_make_theme(&th, p, EBOOK_BM_THEME_NEUTRAL);
    ui_button_draw(gs->gfx, &b, &th, vis);
}

static void ebook_rs_draw_chip(Global_State *gs, const EbookRsLayout *L,
                               const EbookGotoPalette *p, int32_t idx,
                               const Ui_Button_Tracker *tracker) {
    Ui_Button b;
    ui_button_init(&b, idx, L->chip_x[idx], L->chip_y[idx], L->chip_w, L->chip_h);
    b.style = UI_BTN_STYLE_PILL;
    b.radius = (int16_t)L->chip_r;
    b.flags = UI_BTN_FLAG_DRAW_BG;
    b.font_id = L->chip_font;
    int32_t selected = (idx == s_reading_style) ? 1 : 0;
    b.selected = (uint8_t)selected;
    int32_t pdy = ebook_goto_sc(1, L->a);
    if (pdy < 1) pdy = 1;
    if (pdy > 3) pdy = 3;
    b.press_text_dy = (int8_t)pdy;
    ui_button_set_text(&b, S_EBOOK_THEME_NAMES[idx], NULL);

    Ui_Button_Theme th;
    memset(&th, 0, sizeof(th));
    Ui_RGB nbg = ebook_goto_rgb(selected ? p->accent : p->surface);
    Ui_RGB pbg = ebook_goto_rgb(selected ? p->accent_ink : p->surface_press);
    Ui_RGB nfg = ebook_goto_rgb(selected ? p->on_accent : p->dim);
    Ui_RGB pfg = nfg;
    for (int32_t i = 0; i < UI_BTN_VIS_COUNT; i++) {
        th.bg[i] = nbg;
        th.fg[i] = nfg;
        th.bg_alpha[i] = 1;
        th.border_alpha[i] = 0;
    }
    th.bg[UI_BTN_VIS_PRESSED] = pbg;
    th.fg[UI_BTN_VIS_PRESSED] = pfg;
    th.bg[UI_BTN_VIS_SELECTED] = nbg;
    th.fg[UI_BTN_VIS_SELECTED] = nfg;
    th.bg[UI_BTN_VIS_SELECTED_PRESSED] = pbg;
    th.fg[UI_BTN_VIS_SELECTED_PRESSED] = pfg;

    Ui_Button_Visual vis = ui_button_visual(&b, tracker);
    ui_button_draw(gs->gfx, &b, &th, vis);
}

static void ebook_rs_draw_options_card(Global_State *gs, const EbookRsLayout *L,
                                       const EbookGotoPalette *p,
                                       const Ui_Button_Tracker *tracker) {
    Nano_GFX *gfx = gs->gfx;
    ebook_goto_paint_bg(gfx, p, L->card_x, L->card_y, L->card_w, L->card_h);
    int32_t r = L->card_r;
    gfx_draw_rounded_rectangle(gfx, L->card_x, L->card_y, L->card_w, L->card_h,
        r, r, r, r, p->card_edge[0], p->card_edge[1], p->card_edge[2], 1);
    if (L->card_w > 2 && L->card_h > 2) {
        int32_t ir = (r > 1) ? (r - 1) : 0;
        gfx_draw_rounded_rectangle(gfx, L->card_x + 1, L->card_y + 1,
            L->card_w - 2, L->card_h - 2, ir, ir, ir, ir,
            p->card[0], p->card[1], p->card[2], 1);
    }
    for (int32_t i = 0; i < EBOOK_THEME_COUNT; i++) {
        ebook_rs_draw_chip(gs, L, p, i, tracker);
    }
}

static void ebook_rs_draw_preview(Global_State *gs, const EbookRsLayout *L,
                                  const EbookGotoPalette *p) {
    Nano_GFX *gfx = gs->gfx;
    ebook_goto_paint_bg(gfx, p, L->prev_x, L->prev_y, L->prev_w, L->prev_h);
    int32_t r = L->prev_r;
    gfx_draw_rounded_rectangle(gfx, L->prev_x, L->prev_y, L->prev_w, L->prev_h,
        r, r, r, r, p->card_edge[0], p->card_edge[1], p->card_edge[2], 1);
    if (L->prev_w > 2 && L->prev_h > 2) {
        int32_t ir = (r > 1) ? (r - 1) : 0;
        gfx_draw_rounded_rectangle(gfx, L->prev_x + 1, L->prev_y + 1,
            L->prev_w - 2, L->prev_h - 2, ir, ir, ir, ir,
            p->card[0], p->card[1], p->card[2], 1);
    }

    int32_t ix = L->prev_inner_x;
    int32_t iy = L->prev_inner_y;
    int32_t iw = L->prev_inner_w;
    int32_t ih = L->prev_inner_h;
    if (iw < 4 || ih < 4) return;
    EbookReadingTheme rt;
    ebook_reading_theme_for(gs, s_reading_style, &rt);
    int32_t pr = ebook_goto_sc_min1(8, L->a);
    int32_t pr_min = (iw < ih) ? iw : ih;
    if (pr > pr_min / 2) pr = pr_min / 2;
    if (pr < 1) pr = 1;
    gfx_draw_rounded_rectangle(gfx, ix, iy, iw, ih, pr, pr, pr, pr,
        rt.line[0], rt.line[1], rt.line[2], 1);
    int32_t ir = (pr > 1) ? (pr - 1) : 0;
    gfx_draw_rounded_rectangle(gfx, ix + 1, iy + 1, iw - 2, ih - 2,
        ir, ir, ir, ir, rt.bg[0], rt.bg[1], rt.bg[2], 1);

    int32_t hh = L->prev_header_h;
    int32_t fh = L->prev_footer_h;
    if (hh > ih - 2) hh = ih - 2;
    if (fh > ih - hh - 2) fh = ih - hh - 2;
    if (hh < 1) hh = 1;
    if (fh < 1) fh = 1;
    gfx_draw_rounded_rectangle(gfx, ix + 1, iy + 1, iw - 2, hh,
        ir, ir, 0, 0, rt.header_bg[0], rt.header_bg[1], rt.header_bg[2], 1);
    int32_t fy = iy + ih - 1 - fh;
    gfx_draw_rounded_rectangle(gfx, ix + 1, fy, iw - 2, fh,
        0, 0, ir, ir, rt.footer_bg[0], rt.footer_bg[1], rt.footer_bg[2], 1);

    int32_t pad = ebook_goto_sc(4, L->a);
    if (pad < 1) pad = 1;
    int32_t hy = iy + 1 + (hh - L->prev_hlh) / 2;
    if (hy < iy + 1) hy = iy + 1;
    gfx_font_draw_text(gfx, L->prev_hfont, (wchar_t *)L"标题",
        ix + 1 + pad, hy, rt.header_text[0], rt.header_text[1], rt.header_text[2], 1);
    wchar_t page_preview[16] = L"1/9";
    int32_t pw = gfx_font_measure_text(L->prev_hfont, page_preview);
    int32_t px = ix + iw - 1 - pad - pw;
    if (px > ix + 1 + pad) {
        gfx_font_draw_text(gfx, L->prev_hfont, page_preview, px, hy,
            rt.header_text[0], rt.header_text[1], rt.header_text[2], 1);
    }

    int32_t body_y0 = iy + 1 + hh;
    int32_t body_y1 = fy;
    int32_t by = body_y0 + (body_y1 - body_y0 - L->prev_blh) / 2;
    if (by < body_y0) by = body_y0;
    wchar_t body_sample[32] = L"正文示例 Aa 123";
    wchar_t body_fit[32];
    ebook_bm_fit_text(L->prev_bfont, body_sample, iw - 2 - pad * 2,
                      body_fit, (int32_t)(sizeof(body_fit) / sizeof(body_fit[0])));
    if (body_fit[0] != L'\0') {
        gfx_font_draw_text(gfx, L->prev_bfont, body_fit, ix + 1 + pad, by,
            rt.text[0], rt.text[1], rt.text[2], 1);
    }

    int32_t fty = fy + (fh - L->prev_flh) / 2;
    if (fty < fy) fty = fy;
    gfx_font_draw_text_centered(gfx, L->prev_ffont, (wchar_t *)L"上页  下页  设置",
        ix + iw / 2, fty + L->prev_flh / 2,
        rt.footer_text[0], rt.footer_text[1], rt.footer_text[2], 1);
}

static int32_t ebook_rs_build_buttons(const EbookRsLayout *L,
                                      Ui_Button out[EBOOK_THEME_COUNT + 1]) {
    int32_t n = 0;
    Ui_Button *back = &out[n++];
    ui_button_init(back, EBOOK_RS_BTN_BACK, L->back_x, L->back_y, L->back_w, L->back_h);
    back->style = UI_BTN_STYLE_PILL;
    back->radius = (int16_t)(L->back_h / 2);
    back->flags = UI_BTN_FLAG_DRAW_BG;
    back->font_id = L->back_font;
    ui_button_set_text(back, L"返回", NULL);
    int32_t pdy = ebook_goto_sc(1, L->a);
    if (pdy < 1) pdy = 1;
    if (pdy > 3) pdy = 3;
    back->press_text_dy = (int8_t)pdy;
    for (int32_t i = 0; i < EBOOK_THEME_COUNT; i++) {
        Ui_Button *b = &out[n++];
        ui_button_init(b, i, L->chip_x[i], L->chip_y[i], L->chip_w, L->chip_h);
        b->style = UI_BTN_STYLE_PILL;
        b->radius = (int16_t)L->chip_r;
        b->flags = UI_BTN_FLAG_DRAW_BG;
        b->font_id = L->chip_font;
        b->selected = (uint8_t)(i == s_reading_style);
        b->press_text_dy = (int8_t)pdy;
        ui_button_set_text(b, S_EBOOK_THEME_NAMES[i], NULL);
    }
    return n;
}

static void ui_ebook_rs_render_full(Key_Event *key_event, Global_State *global_state) {
    (void)key_event;
    EbookRsLayout L;
    EbookGotoPalette p;
    ebook_rs_layout(global_state, &L);
    ebook_goto_palette(global_state, &p);
    ebook_goto_paint_bg(global_state->gfx, &p, 0, 0, L.w, L.h);
    ebook_panel_paint_header(global_state, &p, L.w, L.header_h, L.a, L.margin_x,
        L.title_font, L.title_lh, L"阅读设置");
    Ui_Button_Visual back_vis = (s_rs_tracker.press_visual
        && s_rs_tracker.pressed_id == EBOOK_RS_BTN_BACK) ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL;
    ebook_rs_draw_back(global_state, &L, &p, back_vis);

    int32_t sx = L.card_x + ebook_goto_sc(8, L.a);
    int32_t sy = L.sec1_y + (L.sec1_h - L.section_lh) / 2;
    if (sy < L.sec1_y) sy = L.sec1_y;
    gfx_font_draw_text(global_state->gfx, L.section_font, (wchar_t *)L"颜色风格",
        sx, sy, p.dim[0], p.dim[1], p.dim[2], 1);
    ebook_rs_draw_options_card(global_state, &L, &p, &s_rs_tracker);

    int32_t sy2 = L.sec2_y + (L.sec2_h - L.section_lh) / 2;
    if (sy2 < L.sec2_y) sy2 = L.sec2_y;
    gfx_font_draw_text(global_state->gfx, L.section_font, (wchar_t *)L"预览",
        sx, sy2, p.dim[0], p.dim[1], p.dim[2], 1);
    ebook_rs_draw_preview(global_state, &L, &p);
    gfx_refresh(global_state->gfx);
}

static void ui_ebook_rs_enter(Key_Event *key_event, Global_State *global_state) {
    s_rs_active = 1;
    s_eb_fling_vel = 0.0f;
    ui_button_tracker_reset(&s_rs_tracker);
    s_rs_tracker.follow_press = 1;
    s_rs_tracker.require_up_edge = 1;
    ui_ebook_rs_render_full(key_event, global_state);
}

static void ui_ebook_rs_close(Key_Event *key_event, Global_State *global_state) {
    s_rs_active = 0;
    ui_button_tracker_reset(&s_rs_tracker);
    ui_ebook_reading_render(key_event, global_state);
}

static int32_t ui_ebook_rs_event_handler(Key_Event *key_event, Global_State *global_state) {
    EbookRsLayout L;
    EbookGotoPalette p;
    ebook_rs_layout(global_state, &L);
    ebook_goto_palette(global_state, &p);

    Ui_Button buttons[EBOOK_THEME_COUNT + 1];
    int32_t btn_count = ebook_rs_build_buttons(&L, buttons);
    Ui_Button_Group group;
    group.items = buttons;
    group.count = btn_count;
    group.theme = NULL;
    group.clip_x0 = 0;
    group.clip_y0 = 0;
    group.clip_x1 = 0;
    group.clip_y1 = 0;

    int32_t th = ebook_goto_sc(6, L.a);
    if (th < 2) th = 2;
    s_rs_tracker.drag_threshold = th;

    int32_t prev_pressed = (s_rs_tracker.press_visual
        && s_rs_tracker.pressed_id != UI_BTN_ID_NONE) ? s_rs_tracker.pressed_id : UI_BTN_ID_NONE;
    Ui_Button_Result res = ui_button_group_event(&group, &s_rs_tracker, key_event,
                                                 global_state->timestamp);
    int32_t next_pressed = (s_rs_tracker.press_visual
        && s_rs_tracker.pressed_id != UI_BTN_ID_NONE) ? s_rs_tracker.pressed_id : UI_BTN_ID_NONE;

    int32_t need_refresh = 0;
    int32_t clicked = res.clicked_id;
    if (clicked != UI_BTN_ID_NONE) {
        if (clicked == EBOOK_RS_BTN_BACK) {
            ui_ebook_rs_close(key_event, global_state);
            return 0;
        }
        if (clicked >= 0 && clicked < EBOOK_THEME_COUNT) {
            if (s_reading_style != clicked) {
                s_reading_style = clicked;
                ebook_style_save();
            }
            ui_button_tracker_reset(&s_rs_tracker);
            s_rs_tracker.follow_press = 1;
            s_rs_tracker.require_up_edge = 1;
            ui_ebook_rs_render_full(key_event, global_state);
            return 0;
        }
    }

    if (key_event->is_soft_key == 0) {
        int32_t kc = key_event->key_code;
        int8_t ke = key_event->key_edge;
        if (ke == -1 && kc == NANO_KEY_esc) {
            ui_ebook_rs_close(key_event, global_state);
            return 0;
        }
        int32_t dir = 0;
        if (ke == -1 || ke == -2) {
            if (kc == NANO_KEY_left || kc == NANO_KEY_up) dir = -1;
            else if (kc == NANO_KEY_right || kc == NANO_KEY_down) dir = 1;
        }
        if (dir != 0) {
            int32_t old = s_reading_style;
            s_reading_style = (s_reading_style + dir + EBOOK_THEME_COUNT) % EBOOK_THEME_COUNT;
            if (s_reading_style != old) ebook_style_save();
            ui_button_tracker_reset(&s_rs_tracker);
            s_rs_tracker.follow_press = 1;
            s_rs_tracker.require_up_edge = 1;
            ui_ebook_rs_render_full(key_event, global_state);
            return 0;
        }
        if (ke == -1 && kc >= NANO_KEY_1 && kc <= NANO_KEY_5) {
            int32_t idx = (int32_t)(kc - NANO_KEY_1);
            if (idx >= 0 && idx < EBOOK_THEME_COUNT && s_reading_style != idx) {
                s_reading_style = idx;
                ebook_style_save();
            }
            ui_button_tracker_reset(&s_rs_tracker);
            s_rs_tracker.follow_press = 1;
            s_rs_tracker.require_up_edge = 1;
            ui_ebook_rs_render_full(key_event, global_state);
            return 0;
        }
    }

    if (res.visual_changed && prev_pressed != next_pressed) {
        if (prev_pressed == EBOOK_RS_BTN_BACK || next_pressed == EBOOK_RS_BTN_BACK) {
            Ui_Button_Visual vis = (s_rs_tracker.press_visual
                && s_rs_tracker.pressed_id == EBOOK_RS_BTN_BACK)
                ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL;
            ebook_rs_draw_back(global_state, &L, &p, vis);
            need_refresh = 1;
        }
        int32_t chip_prev = (prev_pressed >= 0 && prev_pressed < EBOOK_THEME_COUNT) ? prev_pressed : -1;
        int32_t chip_next = (next_pressed >= 0 && next_pressed < EBOOK_THEME_COUNT) ? next_pressed : -1;
        if (chip_prev >= 0 || chip_next >= 0) {
            ebook_rs_draw_options_card(global_state, &L, &p, &s_rs_tracker);
            need_refresh = 1;
        }
    }
    if (need_refresh) gfx_refresh(global_state->gfx);
    return 0;
}

// ===============================================================================
// 阅读页页脚按钮（5 等分：上页/下页/跳页/书签/设置）
// ===============================================================================

// 底栏高度：当前中号字体行高的 1.6 倍（底栏带与其中的控制按钮同高）
static int32_t ui_ebook_footer_height(Global_State *global_state) {
    int32_t lh = gfx_font_line_height(GFX_FONT_MEDIUM);
    if (lh < 1) lh = 1;
    return (lh * 16 + 5) / 10;
}

static int32_t ui_ebook_footer_top(Global_State *global_state) {
    return (int32_t)global_state->gfx->height - (int32_t)ui_softkbd_height()
         - ui_ebook_footer_height(global_state);
}

// 底栏/页码徽章/阅读主题共用配色（颜色风格由阅读设置面板选择）
static void ui_ebook_footer_colors(Global_State *gs, Ui_RGB *bg, Ui_RGB *press,
                                   Ui_RGB *text, Ui_RGB *on) {
    EbookReadingTheme th;
    ebook_reading_theme_get(gs, &th);
    if (bg)    *bg    = (Ui_RGB){ th.footer_bg[0], th.footer_bg[1], th.footer_bg[2] };
    if (press) *press = (Ui_RGB){ th.press_bg[0], th.press_bg[1], th.press_bg[2] };
    if (text)  *text  = (Ui_RGB){ th.footer_text[0], th.footer_text[1], th.footer_text[2] };
    if (on)    *on    = (Ui_RGB){ th.press_fg[0], th.press_fg[1], th.press_fg[2] };
}

static void ui_ebook_footer_theme(Ui_Button_Theme *t, Global_State *gs) {
    memset(t, 0, sizeof(*t));
    Ui_RGB normal, press, text, on;
    ui_ebook_footer_colors(gs, &normal, &press, &text, &on);
    for (int32_t i = 0; i < UI_BTN_VIS_COUNT; i++) {
        t->bg[i] = normal;
        t->fg[i] = text;
        t->bg_alpha[i] = 1;
        t->border_alpha[i] = 0;
    }
    t->bg[UI_BTN_VIS_PRESSED] = press;
    t->fg[UI_BTN_VIS_PRESSED] = on;
}

#define EBOOK_FOOTER_BTNS (5)

static void ui_ebook_footer_build(Global_State *gs, Ui_Button out[EBOOK_FOOTER_BTNS],
                                  Ui_Button_Group *group) {
    static const wchar_t *labels[EBOOK_FOOTER_BTNS] = {
        L"上页", L"下页", L"跳页", L"书签", L"设置"
    };
    int32_t W = (int32_t)gs->gfx->width;
    int32_t band_h = ui_ebook_footer_height(gs);
    int32_t footer_top = ui_ebook_footer_top(gs);
    int32_t cell_w = W / EBOOK_FOOTER_BTNS;

    for (int32_t i = 0; i < EBOOK_FOOTER_BTNS; i++) {
        int32_t x = i * cell_w + 1;
        int32_t w = cell_w - 2;
        if (i == EBOOK_FOOTER_BTNS - 1) w = W - x - 1;
        ui_button_init(&out[i], i, x, footer_top, w, band_h);
        out[i].style = UI_BTN_STYLE_ROUNDED;
        out[i].radius = 4;
        out[i].flags = UI_BTN_FLAG_DRAW_BG;
        out[i].font_id = GFX_FONT_MEDIUM;
        out[i].press_text_dy = 0; // 页脚带高度紧，文字不做下沉
        ui_button_set_text(&out[i], labels[i], NULL);
    }

    group->items = out;
    group->count = EBOOK_FOOTER_BTNS;
    group->theme = NULL;
    group->clip_x0 = 0;
    group->clip_y0 = 0;
    group->clip_x1 = 0;
    group->clip_y1 = 0;
}

static int32_t ui_ebook_footer_hit(Global_State *gs, int32_t x, int32_t y) {
    Ui_Button buttons[EBOOK_FOOTER_BTNS];
    Ui_Button_Group group;
    ui_ebook_footer_build(gs, buttons, &group);
    int32_t id = ui_button_group_hit(&group, x, y);
    return (id == UI_BTN_ID_NONE) ? -1 : id;
}

static void ui_ebook_draw_footer_buttons(Key_Event *key_event, Global_State *gs) {
    (void)key_event;
    Ui_Button buttons[EBOOK_FOOTER_BTNS];
    Ui_Button_Group group;
    Ui_Button_Theme theme;
    Ui_RGB bar_bg, press, text, on;
    ui_ebook_footer_colors(gs, &bar_bg, &press, &text, &on);
    // 底栏整条背景（高度=1.6×中号字体行高，按钮同高铺满，内容垂直居中）
    gfx_draw_rectangle(gs->gfx, 0, (uint32_t)ui_ebook_footer_top(gs),
                       (uint32_t)gs->gfx->width, (uint32_t)ui_ebook_footer_height(gs),
                       bar_bg.r, bar_bg.g, bar_bg.b, 1);
    ui_ebook_footer_build(gs, buttons, &group);
    ui_ebook_footer_theme(&theme, gs);
    for (int32_t i = 0; i < EBOOK_FOOTER_BTNS; i++) {
        ui_button_draw(gs->gfx, &buttons[i], &theme, UI_BTN_VIS_NORMAL);
    }
}

// 更新页眉页码字段文本（供顶栏 badge 使用），返回当前 1-based 页码
static int32_t ui_ebook_update_page_info(Global_State *global_state) {
    Widget_Textarea_State *ta = global_state->w_textarea_main;
    int32_t cur_page = (s_buf_start_line + ta->current_line)
        / ((s_view_lines > 0) ? s_view_lines : 1) + 1;
    int32_t total = (s_page_count > 0) ? s_page_count : 1;
    swprintf(s_page_info_buf, 24, L"%d/%d", cur_page, total);
    return cur_page;
}

// 阅读页顶栏：几何沿用菜单风格顶栏，颜色取当前阅读主题
static void ui_ebook_draw_reading_header(Global_State *global_state) {
    Nano_GFX *gfx = global_state->gfx;
    int32_t W = (int32_t)gfx->width;
    int32_t header_h = ui_theme_header_height(global_state);
    if (header_h <= 0 || W <= 0) return;
    EbookReadingTheme th;
    ebook_reading_theme_get(global_state, &th);
    gfx_draw_rectangle(gfx, 0, 0, (uint32_t)W, (uint32_t)header_h,
        th.header_bg[0], th.header_bg[1], th.header_bg[2], 1);

    int32_t margin = (header_h * 10 + 16) / 32;
    if (margin < 1) margin = 1;
    int32_t pill_h = (header_h * 24 + 16) / 32;
    if (header_h > 2 && pill_h > header_h - 2) pill_h = header_h - 2;
    if (pill_h < 1) pill_h = 1;
    int32_t pill_w = (header_h * 58 + 16) / 32;
    if (pill_w > W / 2) pill_w = W / 2;
    if (pill_w < 1) pill_w = 1;
    int32_t pill_x = W - margin - pill_w;
    if (pill_x < 0) pill_x = 0;
    int32_t pill_y = (header_h - pill_h) / 2;
    if (pill_y < 0) pill_y = 0;

    int32_t gap = (header_h * 6 + 16) / 32;
    if (gap < 2) gap = 2;
    int32_t badge_lh = gfx_font_line_height(GFX_FONT_MEDIUM);
    int32_t chip_h = badge_lh;
    int32_t max_chip_h = header_h - (header_h * 4 + 16) / 32;
    if (chip_h > max_chip_h) chip_h = max_chip_h;
    if (chip_h < 1) chip_h = 1;
    int32_t chip_pad = (badge_lh * 3) / 4;
    if (chip_pad < 2) chip_pad = 2;
    int32_t chip_w = gfx_font_measure_text(GFX_FONT_MEDIUM, s_page_info_buf) + chip_pad * 2;
    int32_t chip_x = pill_x - gap - chip_w;
    if (chip_x < 0) chip_x = 0;
    int32_t chip_y = (header_h - chip_h) / 2;
    if (chip_y < 0) chip_y = 0;
    int32_t chip_r = chip_h / 4;
    if (chip_r > 4) chip_r = 4;
    if (chip_r < 1) chip_r = 1;
    gfx_draw_rounded_rectangle(gfx, chip_x, chip_y, chip_w, chip_h,
        chip_r, chip_r, chip_r, chip_r,
        th.footer_bg[0], th.footer_bg[1], th.footer_bg[2], 1);
    gfx_font_draw_text_centered(gfx, GFX_FONT_MEDIUM, s_page_info_buf,
        chip_x + chip_w / 2, chip_y + chip_h / 2,
        th.footer_text[0], th.footer_text[1], th.footer_text[2], 1);

    int32_t bar_w = (header_h * 3 + 16) / 32;
    if (bar_w < 1) bar_w = 1;
    int32_t bar_h = (header_h * 14 + 16) / 32;
    if (bar_h < bar_w) bar_h = bar_w;
    if (bar_h > header_h) bar_h = header_h;
    if (bar_h < 1) bar_h = 1;
    int32_t bar_y = (header_h - bar_h) / 2;
    if (bar_y < 0) bar_y = 0;
    gfx_draw_rounded_rectangle(gfx, margin, bar_y, bar_w, bar_h,
        bar_w / 2, bar_w / 2, bar_w / 2, bar_w / 2,
        th.accent[0], th.accent[1], th.accent[2], 1);

    int32_t title_x = margin + bar_w + gap;
    int32_t title_lh = 0;
    int32_t title_pad = (header_h * 2 + 16) / 32;
    if (title_pad < 1) title_pad = 1;
    uint32_t title_font = ebook_goto_fit_font(header_h, title_pad,
        font_scale_px(FONT_ROLE_LARGE), 1, &title_lh);
    int32_t title_max_w = chip_x - gap - title_x;
    if (title_max_w < 0) title_max_w = 0;
    wchar_t title_buf[80];
    ebook_bm_fit_text(title_font, s_book_title, title_max_w,
                      title_buf, (int32_t)(sizeof(title_buf) / sizeof(title_buf[0])));
    int32_t title_y = (header_h - title_lh) / 2;
    if (title_y < 0) title_y = 0;
    if (title_buf[0] != L'\0') {
        gfx_font_draw_text(gfx, title_font, title_buf, title_x, title_y,
            th.header_text[0], th.header_text[1], th.header_text[2], 1);
    }

    Ui_Button pill;
    ui_button_init(&pill, 0, pill_x, pill_y, pill_w, pill_h);
    pill.style = UI_BTN_STYLE_PILL;
    pill.radius = (int16_t)(pill_h / 2);
    pill.flags = UI_BTN_FLAG_DRAW_BG;
    pill.font_id = ebook_goto_fit_font(pill_h, title_pad,
        font_scale_px(FONT_ROLE_MEDIUM), 0, NULL);
    ui_button_set_text(&pill, L"返回", NULL);
    Ui_Button_Theme ptheme;
    memset(&ptheme, 0, sizeof(ptheme));
    Ui_RGB pbg = { th.pill_bg[0], th.pill_bg[1], th.pill_bg[2] };
    Ui_RGB pfg = { th.header_text[0], th.header_text[1], th.header_text[2] };
    for (int32_t i = 0; i < UI_BTN_VIS_COUNT; i++) {
        ptheme.bg[i] = pbg;
        ptheme.fg[i] = pfg;
        ptheme.bg_alpha[i] = 1;
    }
    ui_button_draw(gfx, &pill, &ptheme, UI_BTN_VIS_NORMAL);

    if (header_h >= 1) {
        gfx_draw_rectangle(gfx, 0, (uint32_t)(header_h - 1), (uint32_t)W, 1,
            th.line[0], th.line[1], th.line[2], 1);
    }
}

// 单独重绘顶栏（滚动跨页时更新页码用，不触碰文本区/底栏）
static void ui_ebook_redraw_header(Global_State *global_state) {
    ui_ebook_draw_reading_header(global_state);
}

// 以当前阅读主题绘制文本控件（临时切到自定义配色 + 嵌入模式，绘制后恢复，不污染其它页面）
static void ebook_textarea_draw_themed(Key_Event *key_event, Global_State *global_state,
                                       Widget_Textarea_State *ta,
                                       const EbookReadingTheme *th, int32_t modified) {
    int32_t old_bare = ta->is_bare;
    int32_t old_use = ta->use_custom_colors;
    uint8_t old_bg[3] = { ta->custom_bg[0], ta->custom_bg[1], ta->custom_bg[2] };
    uint8_t old_text[3] = { ta->custom_text[0], ta->custom_text[1], ta->custom_text[2] };
    ta->is_bare = 1;
    ta->use_custom_colors = 1;
    ta->custom_bg[0] = th->bg[0]; ta->custom_bg[1] = th->bg[1]; ta->custom_bg[2] = th->bg[2];
    ta->custom_text[0] = th->text[0]; ta->custom_text[1] = th->text[1]; ta->custom_text[2] = th->text[2];
    ta->is_modified = modified;
    ui_widget_textarea_draw(key_event, global_state, ta);
    ta->is_modified = 1;
    ta->is_bare = old_bare;
    ta->use_custom_colors = (uint8_t)old_use;
    ta->custom_bg[0] = old_bg[0]; ta->custom_bg[1] = old_bg[1]; ta->custom_bg[2] = old_bg[2];
    ta->custom_text[0] = old_text[0]; ta->custom_text[1] = old_text[1]; ta->custom_text[2] = old_text[2];
}

int32_t ui_ebook_reading_render(Key_Event *key_event, Global_State *global_state) {
    Widget_Textarea_State *ta = global_state->w_textarea_main;
    ui_ebook_update_page_info(global_state);
    s_scroll_last_page = (s_buf_start_line + ta->current_line)
        / ((s_view_lines > 0) ? s_view_lines : 1) + 1;
    ta->header_title = s_book_title;
    ta->header_badge = s_page_info_buf;
    ta->is_modified = 1;

    EbookReadingTheme th;
    ebook_reading_theme_get(global_state, &th);

    // 顶栏 + 页脚 5 等分按钮：上页/下页/跳页/书签/设置
    ui_ebook_draw_reading_header(global_state);
    ui_ebook_draw_footer_buttons(key_event, global_state);

    ebook_textarea_draw_themed(key_event, global_state, ta, &th, 1);

    // 总进度滚动条（绘制于文本控件之后，避免被其背景清除覆盖）
    ui_ebook_draw_progress_bar(key_event, global_state);
    gfx_refresh(global_state->gfx);
    return 0;
}

// 轻量滚动渲染（拖动/滚行帧专用，性能专题修复 2026-08）：滚动中页眉标题/页脚软按键/
// 缓冲区排版均不变，只重绘文本区本体与总进度条；页码仅跨页变化时重绘页眉右侧页码
// 徽章。否则每帧全量 typeset_line_breaks（4096 wchar）+ 页眉页脚重绘会把
// 脏区扩满全屏、推帧退化为全屏传输——此为拖动不跟手的根因（对齐自述的滚动帧成本）。
static void ui_ebook_reading_render_scroll(Key_Event *key_event, Global_State *global_state) {
    Widget_Textarea_State *ta = global_state->w_textarea_main;
    EbookReadingTheme th;
    ebook_reading_theme_get(global_state, &th);

    // 缓冲内容未变：以 is_modified=0 包裹跳过全量重排版（与通用事件处理器同一约定）
    ta->is_modified = 0;
    ebook_textarea_draw_themed(key_event, global_state, ta, &th, 0);

    // 页码仅跨页变化时重绘顶栏（标题 + 页码 + 返回胶囊），不触碰文本区与底栏
    int32_t cur_page = ui_ebook_update_page_info(global_state);
    if (cur_page != s_scroll_last_page) {
        s_scroll_last_page = cur_page;
        ui_ebook_redraw_header(global_state);
    }

    // 总进度滚动条（绘制于文本控件之后，避免被其背景清除覆盖）
    ui_ebook_draw_progress_bar(key_event, global_state);
    gfx_refresh(global_state->gfx);
}

// 上一页（窗口起点对齐上一页页首）
static void ui_ebook_prev_page(Key_Event *key_event, Global_State *global_state) {
    int32_t cur_page = (s_buf_start_line + global_state->w_textarea_main->current_line) / s_view_lines;
    if (cur_page > 0) {
        ebook_load_window(key_event, global_state, (cur_page - 1) * s_view_lines);
    }
    ui_ebook_reading_render(key_event, global_state);
}

// 下一页（窗口起点对齐下一页页首）
static void ui_ebook_next_page(Key_Event *key_event, Global_State *global_state) {
    int32_t cur_page = (s_buf_start_line + global_state->w_textarea_main->current_line) / s_view_lines;
    if (cur_page < s_page_count - 1) {
        ebook_load_window(key_event, global_state, (cur_page + 1) * s_view_lines);
    }
    ui_ebook_reading_render(key_event, global_state);
}

// 把一个**全局像素滚动位置**落到视口：必要时滑动重载窗口，再轻量滚动渲染。
// 触屏拖动、滚轮、惯性三者共用：它们只差“新位置怎么算”，落位逻辑必须完全一致
// （含“视口越出缓冲窗口才按需重载”的窗口不变量，否则阅读器会读到窗口外的行）。
static void ebook_apply_scroll_px(Key_Event *key_event, Global_State *global_state, int32_t new_px,
    int32_t line_height, Widget_Textarea_State *ta
) {
    int32_t top_line = new_px / line_height;
    int32_t new_sub = new_px % line_height;
    if (top_line != s_buf_start_line + ta->current_line || new_sub != ta->scroll_sub_offset) {
        // 视口越出缓冲窗口：按需重载（向前预留约一页上文；向后窗口起点即视口首行）
        if (top_line < s_buf_start_line) {
            int32_t new_start = top_line - s_view_lines;
            if (new_start < 0) new_start = 0;
            ebook_load_window(key_event, global_state, new_start);
        }
        else if (top_line + s_view_lines > s_buf_start_line + ta->line_num) {
            ebook_load_window(key_event, global_state, top_line);
        }
        ta->current_line = top_line - s_buf_start_line;
        ta->scroll_sub_offset = new_sub;
        ui_ebook_reading_render_scroll(key_event, global_state); // 轻量滚动渲染（不重排版/不重绘页眉页脚）
    }
}

int32_t ui_ebook_reading_event_handler(Key_Event *key_event, Global_State *global_state) {
    // 阅读设置/书签/跳页界面激活：各自独立事件循环，屏蔽阅读页的拖动滚动、页脚与返回热点，避免误触。
    if (s_rs_active) {
        return ui_ebook_rs_event_handler(key_event, global_state);
    }
    if (s_bm_active) {
        return ui_ebook_bm_event_handler(key_event, global_state);
    }
    if (s_goto_active) {
        return ui_ebook_goto_event_handler(key_event, global_state);
    }

    // 惯性滚动动画（窗内惯性：钳制在当前滑动窗口内推进，动画全程零 SD 访问）：
    // 本处理器每帧被调，惯性逐帧推进；任意新触摸/按键/滚轮立即终止惯性，事件照常下落处理
    if (s_eb_fling_vel != 0.0f) {
        if (key_event->is_touching || key_event->touch_edge != 0 || key_event->key_edge != 0
            || key_event->wheel_dy != 0) {
            s_eb_fling_vel = 0.0f;
        }
        else {
            Widget_Textarea_State *ta = global_state->w_textarea_main;
            int32_t line_height = gfx_font_line_height(global_state->ui_font);
            uint64_t now = global_state->timestamp;
            float dt_s = (float)(now - s_eb_fling_ts) / 1000.0f;
            s_eb_fling_ts = now;
            if (dt_s > 0.05f) dt_s = 0.05f;
            if (dt_s > 0.0f) {
                float scroll = s_eb_fling_px + s_eb_fling_vel * dt_s;
                float decel = 2000.0f * dt_s;
                if (s_eb_fling_vel > 0.0f) {
                    s_eb_fling_vel -= decel;
                    if (s_eb_fling_vel < 0.0f) s_eb_fling_vel = 0.0f;
                }
                else {
                    s_eb_fling_vel += decel;
                    if (s_eb_fling_vel > 0.0f) s_eb_fling_vel = 0.0f;
                }
                // 钳制：窗口可用行程 ∩ 全文范围（撞边即停，不回绕、不触发跨窗重载）
                int32_t max_top = s_buf_start_line + ta->line_num - s_view_lines;
                if (max_top < s_buf_start_line) max_top = s_buf_start_line;
                int32_t lo_px = s_buf_start_line * line_height;
                int32_t hi_px = max_top * line_height;
                int32_t doc_max_px = s_total_lines * line_height - ta->height;
                if (doc_max_px < 0) doc_max_px = 0;
                if (lo_px < 0) lo_px = 0;
                if (hi_px > doc_max_px) hi_px = doc_max_px;
                if (scroll <= (float)lo_px) { scroll = (float)lo_px; s_eb_fling_vel = 0.0f; }
                if (scroll >= (float)hi_px) { scroll = (float)hi_px; s_eb_fling_vel = 0.0f; }
                s_eb_fling_px = scroll;
                int32_t new_px = (int32_t)scroll;
                int32_t top_line = new_px / line_height;
                int32_t new_sub = new_px % line_height;
                if (top_line != s_buf_start_line + ta->current_line || new_sub != ta->scroll_sub_offset) {
                    ta->current_line = top_line - s_buf_start_line;
                    ta->scroll_sub_offset = new_sub;
                    ui_ebook_reading_render_scroll(key_event, global_state);
                }
            }
            return 0; // 惯性进行中（无输入）：本帧不再处理其他
        }
    }

    // 上页/下页触屏按钮的按住反复触发状态（500ms 缓冲：按住不足 500ms 松手=单次触发；
    // 按住满 500ms 后，以最大可能频率（每帧一次）反复触发，直到松手）
    static int32_t  s_pad_hold = 0;      // 0-无 1-按住上页 2-按住下页
    static uint64_t s_pad_hold_ts = 0;   // 按下时刻（ms）
    static int32_t  s_pad_repeating = 0; // 1-已进入反复触发

    int32_t header_h = ui_theme_header_height(global_state); // 菜单风格页眉高度

    // 按下沿：命中上页/下页按钮 → 开始按住跟踪
    if (key_event->touch_edge & TOUCH_EDGE_DOWN) {
        int32_t tx = key_event->touch_down_x;
        int32_t ty = key_event->touch_down_y;
        int32_t id = ui_ebook_footer_hit(global_state, tx, ty);
        if (id == 0 || id == 1) {
            s_pad_hold = id + 1;
            s_pad_hold_ts = global_state->timestamp;
            s_pad_repeating = 0;
        }
    }
    // 按住跟踪中：松手结算/计时/反复触发（本分支独占本次触摸序列）
    if (s_pad_hold != 0) {
        if (key_event->touch_edge & TOUCH_EDGE_UP) {
            // 松手只认 UP 边沿事件（可靠投递，不湮灭），不得以触屏电平作为松手判据：
            // Core1 在松手轮询中先写快照(is_touching=0)再经历按键反馈阻塞（misc_led_blink
            // 同步阻塞 ~10ms）才将 UP 事件入队——窗口内 Core0 空转帧看到“电平0+无边沿”，
            // 若按电平清除按住状态，姗姗来迟的 UP 将无人受理，短按必丢（2026-08 实测故障）。
            if (!s_pad_repeating) {
                if (s_pad_hold == 1) ui_ebook_prev_page(key_event, global_state);
                else                 ui_ebook_next_page(key_event, global_state);
            }
            s_pad_hold = 0;
            s_pad_repeating = 0;
        }
        else if (key_event->is_touching) {
            // 按住中：满 500ms 进入反复触发（缓冲期内不响应）
            if (!s_pad_repeating
                && global_state->timestamp - s_pad_hold_ts >= 500) {
                s_pad_repeating = 1;
            }
            if (s_pad_repeating) {
                if (s_pad_hold == 1) ui_ebook_prev_page(key_event, global_state);
                else                 ui_ebook_next_page(key_event, global_state);
            }
        }
        // 其余情形（电平已松但 UP 尚未到达）：保持跟踪不做任何事，等待 UP 事件；
        // 即使 UP 丢失，残留状态也无害——触发只认 UP 边沿、重复只在按住时进行、
        // 下一次 DOWN 会重新武装（覆盖）本状态
        return 0;
    }

    // 触屏拖动像素级连续滚动（全局行空间 + 滑动窗口融合）+ 松手惯性（窗内）：
    // 按下沿在文本区内锚定全局滚动位置（px），拖动逐帧 1:1 跟手并拆回行号/亚行偏移，
    // 视口首行越出缓冲窗口时按需从 SD 卡滑动重载（与按键滚行同一窗口语义）；
    // 拖动中做速度采样，松手启动窗内惯性（钳制在当前窗口内推进，动画期间零 SD；
    // 预计行程超出窗内剩余行程时，先在动画启动前做一次同步重载重定位窗口）。
    static int32_t s_eb_drag_active = 0;     // 1-正在跟踪一次文本区拖动
    static int32_t s_eb_drag_start_y = 0;    // 按下点 y
    static int32_t s_eb_drag_anchor_px = 0;  // 按下时的全局滚动位置（px）
    {
        int32_t line_height = gfx_font_line_height(global_state->ui_font);
        Widget_Textarea_State *ta = global_state->w_textarea_main;
        // 滚轮/触控板：直接按像素滚动（说明见 ui.c ui_wheel_scroll_clamp）。
        // 走与拖动完全相同的落位通道（ebook_apply_scroll_px），因此跨页/窗口重载
        // 行为一致；区别只在于“新位置”不由触点位移算，而由滚轮增量算。
        if (key_event->wheel_dy != 0) {
            int32_t wdy = key_event->wheel_dy;
            key_event->wheel_dy = 0;
            if (!s_eb_drag_active) {
                int32_t max_px = s_total_lines * line_height - ta->height;
                if (max_px < 0) max_px = 0;
                int32_t cur_px = (s_buf_start_line + ta->current_line) * line_height
                               + ta->scroll_sub_offset;
                int32_t new_px = ui_wheel_scroll_clamp(cur_px, wdy, max_px);
                if (new_px != cur_px) {
                    ebook_apply_scroll_px(key_event, global_state, new_px, line_height, ta);
                }
            }
        }
        if (key_event->touch_edge & TOUCH_EDGE_DOWN) {
            int32_t tx = key_event->touch_down_x;
            int32_t ty = key_event->touch_down_y;
            if (tx >= ta->x && tx < ta->x + ta->width
                && ty >= ta->y && ty < ta->y + ta->height) {
                s_eb_drag_active = 1;
                s_eb_drag_start_y = ty;
                s_eb_drag_anchor_px = (s_buf_start_line + ta->current_line) * line_height
                                    + ta->scroll_sub_offset;
                // 速度采样初始化（供松手惯性初速度估算）
                s_eb_track_scroll = s_eb_drag_anchor_px;
                s_eb_track_ts = global_state->timestamp;
                s_eb_track_vel = 0.0f;
            }
        }
        if (s_eb_drag_active) {
            if ((key_event->touch_edge & TOUCH_EDGE_UP) || !key_event->is_touching) {
                s_eb_drag_active = 0; // 序列结束（松手边沿为准，电平兜底）
                // 松手惯性：停顿过久（>100ms 无新采样）速度作废；限速/阈值与文本控件一致
                uint64_t now = global_state->timestamp;
                float v0 = (now - s_eb_track_ts <= 100) ? s_eb_track_vel : 0.0f;
                if (v0 > 4000.0f) v0 = 4000.0f;
                if (v0 < -4000.0f) v0 = -4000.0f;
                if (v0 > 50.0f || v0 < -50.0f) {
                    int32_t top_line = s_buf_start_line + ta->current_line;
                    int32_t sub = ta->scroll_sub_offset;
                    int32_t cur_px = top_line * line_height + sub;
                    float est = v0 * v0 / (2.0f * 2000.0f); // 预计惯性行程（px）
                    int32_t doc_max_px = s_total_lines * line_height - ta->height;
                    if (doc_max_px < 0) doc_max_px = 0;
                    if (v0 > 0.0f) {
                        // 向前：窗内剩余行程不足且文档未到底 → 窗口起点对齐视口首行（最大前向行程）
                        int32_t fwd_room = (s_buf_start_line + ta->line_num - s_view_lines) * line_height - cur_px;
                        if ((float)fwd_room < est && cur_px < doc_max_px
                            && s_buf_start_line + ta->line_num < s_total_lines) {
                            ebook_load_window(key_event, global_state, top_line);
                            ta->current_line = top_line - s_buf_start_line; // 恢复精确视口（含亚行）
                            ta->scroll_sub_offset = sub;
                        }
                    }
                    else {
                        // 向后：窗内上方余量不足且文档未到顶 → 窗口起点前移约一窗（最大后向行程）
                        int32_t bwd_room = cur_px - s_buf_start_line * line_height;
                        if ((float)bwd_room < est && top_line > 0) {
                            int32_t back = (ta->line_num - s_view_lines > 0)
                                ? (ta->line_num - s_view_lines) : s_view_lines;
                            int32_t new_start = top_line - back;
                            if (new_start < 0) new_start = 0;
                            ebook_load_window(key_event, global_state, new_start);
                            ta->current_line = top_line - s_buf_start_line;
                            ta->scroll_sub_offset = sub;
                        }
                    }
                    s_eb_fling_vel = v0;
                    s_eb_fling_px = (float)((s_buf_start_line + ta->current_line) * line_height
                                            + ta->scroll_sub_offset);
                    s_eb_fling_ts = now;
                }
            }
            else if (key_event->is_touching) {
                int32_t max_px = s_total_lines * line_height - ta->height;
                if (max_px < 0) max_px = 0;
                int32_t new_px = s_eb_drag_anchor_px - (key_event->touch_y - s_eb_drag_start_y);
                if (new_px < 0) new_px = 0;
                if (new_px > max_px) new_px = max_px;
                // 速度采样：指数平滑（0.6/0.4），逐帧采样（无论是否越行）
                {
                    uint64_t now = global_state->timestamp;
                    uint32_t dt_ms = (uint32_t)(now - s_eb_track_ts);
                    if (dt_ms > 0) {
                        float v_inst = (float)(new_px - s_eb_track_scroll) * 1000.0f / (float)dt_ms;
                        s_eb_track_vel = s_eb_track_vel * 0.6f + v_inst * 0.4f;
                        s_eb_track_scroll = new_px;
                        s_eb_track_ts = now;
                    }
                }
                int32_t top_line = new_px / line_height;
                int32_t new_sub = new_px % line_height;
                if (top_line != s_buf_start_line + ta->current_line
                    || new_sub != ta->scroll_sub_offset) {
                    ebook_apply_scroll_px(key_event, global_state, new_px, line_height, ta);
                }
            }
            return 0;
        }
    }

    // 触屏（松手沿 + 按下点坐标；触屏不派生键码，无软按键干扰）：
    // 页眉最右侧“返回”热点；页脚 5 等分热点：上页/下页（按住反复触发，见上）/跳页/书签/设置
    if (key_event->touch_edge & TOUCH_EDGE_UP) {
        int32_t tx = key_event->touch_down_x;
        int32_t ty = key_event->touch_down_y;
        if (ty >= 0 && ty < header_h && tx >= UI_BACK_HOTSPOT_X0((int32_t)global_state->gfx->width)) {
            ui_ebook_close();
            global_state->STATE = STATE_EBOOK;
            return 0;
        }
        {
            int32_t id = ui_ebook_footer_hit(global_state, tx, ty);
            if (id >= 0) {
                // id 0/1（上页/下页）由上方按住跟踪分支处理，此处不再响应
                if (id == 2) {
                    ui_ebook_goto_enter(key_event, global_state); // 全屏跳页界面
                }
                else if (id == 3) {
                    ui_ebook_bm_enter(key_event, global_state);   // 全屏书签界面
                }
                else if (id == 4) {
                    ui_ebook_rs_enter(key_event, global_state);   // 阅读设置界面
                }
                return 0;
            }
        }
    }

    if (key_event->key_edge != -1 && key_event->key_edge != -2) {
        return 0;
    }

    // 过渡期：全部按键响应仅认硬按键（软按键——触屏虚拟键盘派生——一律不响应）
    if (key_event->is_soft_key != 0) {
        return 0;
    }

    // A(ESC)：关闭本书，返回文件菜单
    if (key_event->key_code == NANO_KEY_esc && key_event->key_edge == -1) {
        ui_ebook_close();
        global_state->STATE = STATE_EBOOK;
        return 0;
    }
    // C(Ctrl)：进入“跳转到页”全屏界面
    if (key_event->key_code == NANO_KEY_ctrl && key_event->key_edge == -1) {
        ui_ebook_goto_enter(key_event, global_state);
        return 0;
    }
    // 0：进入书签界面
    if (key_event->key_code == NANO_KEY_0 && key_event->key_edge == -1) {
        ui_ebook_bm_enter(key_event, global_state);
        return 0;
    }
    // 9：进入阅读设置界面
    if (key_event->key_code == NANO_KEY_9 && key_event->key_edge == -1) {
        ui_ebook_rs_enter(key_event, global_state);
        return 0;
    }
    // ←/→：逐行滚行，与分页取数融合——缓冲区是以视口为中心的滑动窗口，
    // 滚行越出窗口时按需从SD卡滑动重载（页间断续处已在缓冲区内，取数无感知）
    if (key_event->key_code == NANO_KEY_left || key_event->key_code == NANO_KEY_right) {
        Widget_Textarea_State *ta = global_state->w_textarea_main;
        int32_t max_top = (s_total_lines > s_view_lines) ? (s_total_lines - s_view_lines) : 0;
        int32_t top = s_buf_start_line + ta->current_line; // 视口首行的全局行号
        if (key_event->key_code == NANO_KEY_left) {
            top = (top <= 0) ? max_top : (top - 1); // 上滚一行，到顶卷回末页
        }
        else {
            top = (top >= max_top) ? 0 : (top + 1); // 下滚一行，到底卷回首頁
        }
        // 视口越出滑动窗口：按需重载（向前预留约一页上文；向后窗口起点即视口首行）
        if (top < s_buf_start_line) {
            int32_t new_start = top - s_view_lines;
            if (new_start < 0) new_start = 0;
            ebook_load_window(key_event, global_state, new_start);
        }
        else if (top + s_view_lines > s_buf_start_line + ta->line_num) {
            ebook_load_window(key_event, global_state, top);
        }
        ta->current_line = top - s_buf_start_line;
        ta->scroll_sub_offset = 0; // 换窗整行跳转：吸附回整行
        ui_ebook_reading_render_scroll(key_event, global_state); // 轻量滚动渲染（不重排版/不重绘页眉页脚）
        return 0;
    }
    // 4：上一页（窗口起点对齐上一页页首）
    if (key_event->key_code == NANO_KEY_4) {
        ui_ebook_prev_page(key_event, global_state);
        return 0;
    }
    // 6：下一页（窗口起点对齐下一页页首）
    if (key_event->key_code == NANO_KEY_6) {
        ui_ebook_next_page(key_event, global_state);
        return 0;
    }
    return 0;
}

int32_t ui_ebook_menu_item_action(Key_Event *ke, Global_State *gs, Widget_Menu_State *ms) {
    int32_t idx = ms->current_item_index;
    if (idx < 0 || idx >= s_list_count) {
        return STATE_EBOOK; // 空列表或越界：留在菜单
    }
    if (ui_ebook_open(ke, gs, s_list_mb[idx]) != 0) {
        return STATE_EBOOK; // 打开失败：留在菜单
    }
    return STATE_EBOOK_READING;
}
