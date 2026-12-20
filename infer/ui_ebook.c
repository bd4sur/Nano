#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include "ui_ebook.h"
#include "ui_color.h"
#include "ui_button.h"
#include "ui_softkbd.h"
#include "hal_key.h"
#include "platform.h"

#define EBOOK_READ_CHUNK      (2048)
#define EBOOK_MAX_GOTO_DIGITS (6)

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
static wchar_t   s_book_title[64];
static uint32_t *s_page_offsets = NULL; // PSRAM：每页起始字节偏移
static int32_t   s_page_count = 0;      // 总页数
static int32_t   s_page_cap = 0;
static int32_t   s_view_lines = 0;      // 每页行数（一屏）
static int32_t   s_ta_width = 0;        // 折行宽度（px）
static int32_t   s_total_lines = 0;     // 全文总行数（预扫描统计）
static int32_t   s_buf_start_line = 0;  // 缓冲区首行的全局行号（滑动窗口起点）

// “跳转到页”模态框
static int32_t   s_goto_active = 0;
static char      s_goto_digits[EBOOK_MAX_GOTO_DIGITS + 1];
static int32_t   s_goto_len = 0;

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
}

// 预扫描全文：按与 typeset_line_breaks 一致的折行规则，计算每页（view_lines 行）的起始字节偏移
// 前向声明（定义见下文）
static void ebook_load_window(Key_Event *key_event, Global_State *global_state, int32_t start_line);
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

int32_t ui_ebook_open(Key_Event *key_event, Global_State *global_state, const char *path_mb) {
    ui_ebook_close(); // 防御：关闭上一本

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
    // 立即排版，使 line_num/view_lines 可供滑动判定使用
    typeset_line_breaks(key_event, global_state, ta);
}

// ===============================================================================
// 阅读渲染/事件
// ===============================================================================

// 总进度滚动条：显示当前页在全部页中的位置（替代文本控件自带的“缓冲区内行位置”滚动条）。
// 样式与通用文本控件/菜单控件的滚动条一致（右侧 padding 区圆角轨道 + accent 滑块）。
static void ui_ebook_draw_progress_bar(Key_Event *key_event, Global_State *global_state) {
    (void)key_event;
    Widget_Textarea_State *ta = global_state->w_textarea_main;
    int32_t pages = (s_page_count <= 0) ? 1 : s_page_count;
    // 以视口首行所在页表示总进度
    int32_t cur_page = (s_buf_start_line + ta->current_line) / ((s_view_lines > 0) ? s_view_lines : 1);
    ui_theme_draw_scrollbar(global_state, (int32_t)global_state->gfx->width,
                            ta->y, ta->height, pages, 1, cur_page);
}

// ===============================================================================
// “跳转到页”全屏界面（2026-08 重构：原模态框+叠加键盘 → 全屏黑底 + 输入行 + 圆角软键盘）
// 进入/确认/取消时整屏切换；交互过程（数字/退格）仅重绘输入行条带
// （ui_ebook_goto_render_input_line），消除旧实现每击键全页重绘（文本区重排版 +
// 全屏推帧）造成的刷新闪烁。键盘键位为圆角矩形（半径 6px，浅灰底 + 深色文字，
//  gfx_draw_rounded_rectangle）。
// ===============================================================================

// 输入行条带（页顶）
#define EBOOK_GOTO_INPUT_Y    (8)
#define EBOOK_GOTO_INPUT_H    (44)

// 键盘布局：3行4列，尽量填满可用空间并留边距/间距（与原模态框键盘同尺寸）
#define EBOOK_GOTO_PAD_X0    (8)
#define EBOOK_GOTO_PAD_Y0    (56)
#define EBOOK_GOTO_PAD_X1    (312)
#define EBOOK_GOTO_PAD_Y1    (232)
#define EBOOK_GOTO_PAD_GAP   (8)
#define EBOOK_GOTO_PAD_COLS  (4)
#define EBOOK_GOTO_PAD_ROWS  (3)
#define EBOOK_GOTO_PAD_CELL_W ((EBOOK_GOTO_PAD_X1 - EBOOK_GOTO_PAD_X0 - (EBOOK_GOTO_PAD_COLS - 1) * EBOOK_GOTO_PAD_GAP) / EBOOK_GOTO_PAD_COLS)
#define EBOOK_GOTO_PAD_CELL_H ((EBOOK_GOTO_PAD_Y1 - EBOOK_GOTO_PAD_Y0 - (EBOOK_GOTO_PAD_ROWS - 1) * EBOOK_GOTO_PAD_GAP) / EBOOK_GOTO_PAD_ROWS)
#define EBOOK_GOTO_KEY_RADIUS (6)

static const wchar_t *const S_EBOOK_GOTO_LABEL[EBOOK_GOTO_PAD_ROWS][EBOOK_GOTO_PAD_COLS] = {
    {L"1", L"2", L"3", L"退格"},
    {L"4", L"5", L"6", L"0"},
    {L"7", L"8", L"9", L"确认"},
};

static void ui_ebook_goto_theme(Ui_Button_Theme *t) {
    memset(t, 0, sizeof(*t));
    Ui_RGB normal = {0x33, 0x33, 0x33};
    Ui_RGB press = {0x55, 0x55, 0x55};
    Ui_RGB text = {0xff, 0xff, 0xff};
    for (int32_t i = 0; i < UI_BTN_VIS_COUNT; i++) {
        t->bg[i] = normal;
        t->fg[i] = text;
        t->bg_alpha[i] = 1;
        t->border_alpha[i] = 0;
    }
    t->bg[UI_BTN_VIS_PRESSED] = press;
}

static void ui_ebook_goto_build_buttons(Ui_Button out[EBOOK_GOTO_PAD_ROWS * EBOOK_GOTO_PAD_COLS]) {
    for (int32_t row = 0; row < EBOOK_GOTO_PAD_ROWS; row++) {
        for (int32_t col = 0; col < EBOOK_GOTO_PAD_COLS; col++) {
            int32_t idx = row * EBOOK_GOTO_PAD_COLS + col;
            int32_t x = EBOOK_GOTO_PAD_X0 + col * (EBOOK_GOTO_PAD_CELL_W + EBOOK_GOTO_PAD_GAP);
            int32_t y = EBOOK_GOTO_PAD_Y0 + row * (EBOOK_GOTO_PAD_CELL_H + EBOOK_GOTO_PAD_GAP);
            ui_button_init(&out[idx], idx, x, y, EBOOK_GOTO_PAD_CELL_W, EBOOK_GOTO_PAD_CELL_H);
            out[idx].style = UI_BTN_STYLE_ROUNDED;
            out[idx].radius = EBOOK_GOTO_KEY_RADIUS;
            out[idx].flags = UI_BTN_FLAG_DRAW_BG;
            out[idx].font_id = GFX_FONT_ALPHA_16;
            ui_button_set_text(&out[idx], S_EBOOK_GOTO_LABEL[row][col], NULL);
        }
    }
}

static int32_t ui_ebook_goto_key_hit(int32_t x, int32_t y) {
    Ui_Button buttons[EBOOK_GOTO_PAD_ROWS * EBOOK_GOTO_PAD_COLS];
    ui_ebook_goto_build_buttons(buttons);
    for (int32_t i = 0; i < EBOOK_GOTO_PAD_ROWS * EBOOK_GOTO_PAD_COLS; i++) {
        if (ui_button_hit(&buttons[i], x, y)) return i;
    }
    return -1;
}

// 跳页确认（硬按键 D 与触屏“确认”按钮共用）
static void ui_ebook_goto_confirm(Key_Event *key_event, Global_State *global_state) {
    s_goto_digits[s_goto_len] = '\0';
    int32_t p = (s_goto_len > 0) ? atoi(s_goto_digits) : 0;
    s_goto_active = 0;
    if (p >= 1) {
        // 跳页：窗口起点对齐到目标页首行，视口置于缓冲区顶部
        ebook_load_window(key_event, global_state, (p - 1) * s_view_lines);
    }
}

// 输入行绘制（只画不刷帧）：黑底回填条带 + 重绘“跳转到页： NNN_”
static void ui_ebook_goto_paint_input_line(Global_State *global_state) {
    Nano_GFX *gfx = global_state->gfx;
    gfx_draw_rectangle(gfx, 0, EBOOK_GOTO_INPUT_Y, gfx->width, EBOOK_GOTO_INPUT_H, 0, 0, 0, 1);
    wchar_t buf[32];
    wchar_t digits_w[EBOOK_MAX_GOTO_DIGITS + 2];
    for (int32_t i = 0; i < s_goto_len; i++) digits_w[i] = (wchar_t)s_goto_digits[i];
    digits_w[s_goto_len] = L'\0';
    swprintf(buf, 32, L"跳转到页： %ls_", digits_w);
    gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_16, buf, gfx->width / 2,
        EBOOK_GOTO_INPUT_Y + EBOOK_GOTO_INPUT_H / 2, 255, 255, 255, 1);
}

// 输入行局部重绘（交互过程唯一重绘点：数字/退格；脏区门控下仅推该条带，无闪烁）
static void ui_ebook_goto_render_input_line(Key_Event *key_event, Global_State *global_state) {
    (void)key_event;
    ui_ebook_goto_paint_input_line(global_state);
    gfx_refresh(global_state->gfx);
}

// “跳转到页”全屏界面整绘（进入时一次）：黑底 + 圆角软键盘 + 输入行，单次推帧
static void ui_ebook_goto_render_full(Key_Event *key_event, Global_State *global_state) {
    (void)key_event;
    Nano_GFX *gfx = global_state->gfx;
    gfx_soft_clear(gfx); // 全屏黑底（不刷帧，末尾统一推屏）

    // 触屏数字键盘（3行4列：1 2 3 退格 / 4 5 6 0 / 7 8 9 确认）
    Ui_Button buttons[EBOOK_GOTO_PAD_ROWS * EBOOK_GOTO_PAD_COLS];
    Ui_Button_Group group;
    Ui_Button_Theme theme;
    ui_ebook_goto_build_buttons(buttons);
    ui_ebook_goto_theme(&theme);
    group.items = buttons;
    group.count = EBOOK_GOTO_PAD_ROWS * EBOOK_GOTO_PAD_COLS;
    group.theme = &theme;
    group.clip_x0 = 0;
    group.clip_y0 = 0;
    group.clip_x1 = 0;
    group.clip_y1 = 0;
    ui_button_group_draw(gfx, &group, NULL);

    ui_ebook_goto_paint_input_line(global_state);
    gfx_refresh(gfx);
}

// ===============================================================================
// 阅读页页脚按钮（4 等分：上页/下页/跳页/书签）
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

// 底栏/页码胶囊共用配色（页码背景色与底栏一致）
static void ui_ebook_footer_colors(Global_State *gs, Ui_RGB *bg, Ui_RGB *press,
                                   Ui_RGB *text, Ui_RGB *on) {
    int32_t light = (gs->ui_color_style == UI_COLOR_LIGHT) ? 1 : 0;
    if (bg)    *bg    = light ? (Ui_RGB){236, 240, 244} : (Ui_RGB){38, 42, 48};
    if (press) *press = light ? (Ui_RGB){17, 85, 238}   : (Ui_RGB){16, 72, 176};
    if (text)  *text  = light ? (Ui_RGB){60, 68, 76}    : (Ui_RGB){210, 216, 224};
    if (on)    *on    = (Ui_RGB){255, 255, 255};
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

static void ui_ebook_footer_build(Global_State *gs, Ui_Button out[4], Ui_Button_Group *group) {
    static const wchar_t *labels[4] = { L"上页", L"下页", L"跳页", L"书签" };
    int32_t W = (int32_t)gs->gfx->width;
    int32_t band_h = ui_ebook_footer_height(gs);
    int32_t footer_top = ui_ebook_footer_top(gs);
    int32_t cell_w = W / 4;

    for (int32_t i = 0; i < 4; i++) {
        int32_t x = i * cell_w + 1;
        int32_t w = cell_w - 2;
        if (i == 3) w = W - x - 1;
        ui_button_init(&out[i], i, x, footer_top, w, band_h);
        out[i].style = UI_BTN_STYLE_ROUNDED;
        out[i].radius = 4;
        out[i].flags = UI_BTN_FLAG_DRAW_BG;
        out[i].font_id = GFX_FONT_MEDIUM;
        out[i].press_text_dy = 0; // 页脚带高度紧，文字不做下沉
        ui_button_set_text(&out[i], labels[i], NULL);
    }

    group->items = out;
    group->count = 4;
    group->theme = NULL;
    group->clip_x0 = 0;
    group->clip_y0 = 0;
    group->clip_x1 = 0;
    group->clip_y1 = 0;
}

static int32_t ui_ebook_footer_hit(Global_State *gs, int32_t x, int32_t y) {
    Ui_Button buttons[4];
    Ui_Button_Group group;
    ui_ebook_footer_build(gs, buttons, &group);
    int32_t id = ui_button_group_hit(&group, x, y);
    return (id == UI_BTN_ID_NONE) ? -1 : id;
}

static void ui_ebook_draw_footer_buttons(Key_Event *key_event, Global_State *gs) {
    (void)key_event;
    Ui_Button buttons[4];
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
    for (int32_t i = 0; i < 4; i++) {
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

// 单独重绘顶栏（滚动跨页时更新页码用，不触碰文本区/底栏）
static void ui_ebook_redraw_header(Global_State *global_state) {
    Ui_RGB bg_c, press_c, text_c, on_c;
    ui_ebook_footer_colors(global_state, &bg_c, &press_c, &text_c, &on_c);
    uint8_t bg3[3] = { bg_c.r, bg_c.g, bg_c.b };
    uint8_t fg3[3] = { text_c.r, text_c.g, text_c.b };
    ui_theme_draw_header(global_state, s_book_title, s_page_info_buf, bg3, fg3,
                         ui_theme_header_height(global_state));
}

int32_t ui_ebook_reading_render(Key_Event *key_event, Global_State *global_state) {
    Widget_Textarea_State *ta = global_state->w_textarea_main;
    ui_ebook_update_page_info(global_state);
    s_scroll_last_page = (s_buf_start_line + ta->current_line)
        / ((s_view_lines > 0) ? s_view_lines : 1) + 1;
    // 顶栏由通用文本控件以菜单风格自绘（标题 + 页码 badge + 返回胶囊）
    ta->header_title = s_book_title;
    ta->header_badge = s_page_info_buf;
    ta->is_modified = 1;

    // 页脚 4 等分按钮：上页/下页/跳页/书签（书签为占位符，暂不实现）
    ui_ebook_draw_footer_buttons(key_event, global_state);

    ui_widget_textarea_draw(key_event, global_state, ta);

    // 总进度滚动条（绘制于文本控件之后，避免被其背景清除覆盖）
    ui_ebook_draw_progress_bar(key_event, global_state);
    gfx_refresh(global_state->gfx);
    return 0;
}

// 轻量滚动渲染（拖动/滚行帧专用，性能专题修复 2026-08）：滚动中页眉标题/页脚软按键/
// 缓冲区排版均不变，只重绘文本区本体与总进度条；页码仅跨页变化时重绘页眉右侧页码
// 胶囊（固定宽度自清洁更新）。否则每帧全量 typeset_line_breaks（4096 wchar）+ 页眉页脚重绘会把
// 脏区扩满全屏、推帧退化为全屏传输——此为拖动不跟手的根因（对齐自述的滚动帧成本）。
static void ui_ebook_reading_render_scroll(Key_Event *key_event, Global_State *global_state) {
    Widget_Textarea_State *ta = global_state->w_textarea_main;

    // 缓冲内容未变：以 is_modified=0 包裹跳过全量重排版（与通用事件处理器同一约定）
    ta->is_modified = 0;
    ui_widget_textarea_draw(key_event, global_state, ta);
    ta->is_modified = 1;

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
        if (!s_goto_active) {
            int32_t id = ui_ebook_footer_hit(global_state, tx, ty);
            if (id == 0 || id == 1) {
                s_pad_hold = id + 1;
                s_pad_hold_ts = global_state->timestamp;
                s_pad_repeating = 0;
            }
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
            if (!s_goto_active && tx >= ta->x && tx < ta->x + ta->width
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
    // 页眉最右侧“返回”热点；页脚 4 等分热点：上页/下页（按住反复触发，见上）/跳页/书签（占位）
    if (key_event->touch_edge & TOUCH_EDGE_UP) {
        int32_t tx = key_event->touch_down_x;
        int32_t ty = key_event->touch_down_y;
        // 跳页界面激活：触屏数字键盘命中判定（退格/确认/数字）；键盘区域外松手沿视为取消
        //（数字输入仅认硬按键与虚拟键盘，纯触屏设备上须有触摸逃生通道）
        if (s_goto_active) {
            if (ty >= EBOOK_GOTO_PAD_Y0 && ty < EBOOK_GOTO_PAD_Y1
                && tx >= EBOOK_GOTO_PAD_X0 && tx < EBOOK_GOTO_PAD_X1) {
                int32_t id = ui_ebook_goto_key_hit(tx, ty);
                if (id >= 0) {
                    int32_t row = id / EBOOK_GOTO_PAD_COLS;
                    int32_t col = id % EBOOK_GOTO_PAD_COLS;
                    if (row == 0 && col == 3) {          // 退格
                        if (s_goto_len > 0) s_goto_len--;
                        ui_ebook_goto_render_input_line(key_event, global_state); // 仅重绘输入行
                    }
                    else if (row == 2 && col == 3) {     // 确认
                        ui_ebook_goto_confirm(key_event, global_state);
                        ui_ebook_reading_render(key_event, global_state); // 恢复阅读页
                    }
                    else {                               // 数字（第二行第4列为 0）
                        if (s_goto_len < EBOOK_MAX_GOTO_DIGITS) {
                            char d = (row == 1 && col == 3) ? '0' : (char)('1' + row * 3 + col);
                            s_goto_digits[s_goto_len++] = d;
                        }
                        ui_ebook_goto_render_input_line(key_event, global_state); // 仅重绘输入行
                    }
                }
                // 命中键盘区域（含按钮间隙/无效格）：内容未变，不重绘（消除闪烁）
                return 0;
            }
            // 键盘区域外松手：取消跳页，恢复阅读页
            s_goto_active = 0;
            ui_ebook_reading_render(key_event, global_state);
            return 0;
        }
        if (ty >= 0 && ty < header_h && tx >= UI_BACK_HOTSPOT_X0((int32_t)global_state->gfx->width)) {
            ui_ebook_close();
            global_state->STATE = STATE_EBOOK;
            return 0;
        }
        {
            int32_t id = ui_ebook_footer_hit(global_state, tx, ty);
            if (id >= 0) {
                // id 0/1（上页/下页）由上方按住跟踪分支处理，此处不再响应
                // id 3：书签（占位符，暂不实现）
                if (id == 2) {
                    s_goto_active = 1;
                    s_goto_len = 0;
                    ui_ebook_goto_render_full(key_event, global_state); // 全屏跳页界面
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

    // 跳页界面激活：数字输入页码，D确认，←删位，A取消
    //（交互期仅重绘输入行；确认/取消恢复阅读页整绘）
    if (s_goto_active) {
        if (key_event->key_code >= NANO_KEY_0 && key_event->key_code <= NANO_KEY_9 && key_event->key_edge == -1) {
            if (s_goto_len < EBOOK_MAX_GOTO_DIGITS) {
                s_goto_digits[s_goto_len++] = (char)key_event->key_code;
            }
            ui_ebook_goto_render_input_line(key_event, global_state);
        }
        else if (key_event->key_code == NANO_KEY_left && key_event->key_edge == -1) {
            if (s_goto_len > 0) s_goto_len--;
            ui_ebook_goto_render_input_line(key_event, global_state);
        }
        else if (key_event->key_code == NANO_KEY_enter && key_event->key_edge == -1) {
            ui_ebook_goto_confirm(key_event, global_state);
            ui_ebook_reading_render(key_event, global_state); // 恢复阅读页
        }
        else if (key_event->key_code == NANO_KEY_esc) {
            s_goto_active = 0;
            ui_ebook_reading_render(key_event, global_state); // 恢复阅读页
        }
        // 其余按键：内容未变，不重绘（消除闪烁）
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
        s_goto_active = 1;
        s_goto_len = 0;
        ui_ebook_goto_render_full(key_event, global_state);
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
