#include <stdint.h>
#include <string.h>

#include "platform.h"
#include "graphics.h"
#include "font_scale.h" // 语义字号 / 任意字号适配
#include "ui.h"         // TOUCH_EDGE_DOWN / TOUCH_EDGE_UP
#include "ui_button.h"

#include "ui_linglong_ctrl.h"

// ===============================================================================
// 玲珑天象仪主界面显式触屏控件
//
// 布局（设计基准 **320x240 + 中号 12px / 大号 16px**；任意分辨率 / 任意字号）：
//   顶部靠右（4 个按钮，按"可见者"右对齐排布）：
//     设置 漫游 控制 退出 —— 其中「控制」是控制面板显隐开关，**永远可见**；
//     「设置」「漫游」只在控制面板展开时才出现（收起时整行只剩 控制 / 退出）。
//   “控制”同显同隐的控件：
//     底部四分之一区域（让出最底部状态栏）：<< 实时 运行/暂停 >>
//     画面中央：3x3 半透明视角九宫格（对应十六键数字键 1~9）
//     九宫格左右两列：投影算法/赤道坐标/地平坐标、体积云/大气散射/地景
//
// 【相对尺寸】本文件所有几何数字都保留 320x240 设计基准下的原像素值，运行时按
//   基准单位 a 等比换算：  像素 = round(设计值 × a / 12)
// a 与项目其余界面（ui_settings.c / 灵机 App / doc/AGENTS.md）同一口径，取三者最大：
//   1) 分辨率基准：min(W/320, H/240) × 12（放大/取整与 font_scale.c 预置表一致）；
//   2) 当前中号字实际 px（按钮里的正文要放得下）；
//   3) 当前大号字 × 3/4（大号字按钮按 16px = 4a/3 排）。
// 默认字体下 a 恰为 12 / 18 / 18 / 24 / 36（320x240、480x360、480x480、640x480、
// 960x720），版面逐像素按比例放大；用户改字号时控件随文字一起缩放；即便切到
// 「预置字库」（三档锁 12/16），高分辨率下版面仍按屏幕等比放大。
//
// 屏幕放不下整套控件（超大字号 / 极窄屏）时，几何基准按「5 列宫格 + 边距」的横向
// 需求与「顶栏→时间面板」的纵向需求收缩，按钮文字再按各自框高逐 px 降级
// （ll_fit_px），保证不互相压字、不越界；默认字体下 fit 恰好返回原字号，逐像素不变。
//
// 绘制与命中判定共用同一套几何（LL_Geom），保证“看得见的一定点得到”。
// ===============================================================================

// ---------------------------------------------------------------------------
// 设计基准常量（320x240 + 中号 12px 下的原始像素值；运行时全部 × a/12）
// ---------------------------------------------------------------------------
#define LL_BASE_PX        (12)   // 设计基准字号（中号）
#define LL_BASE_LARGE_PX  (16)   // 设计基准大号字号

// ---- 顶部按钮栏 -----------------------------------------------------------
// 设置 / 漫游 / 控制 / 退出：漫游开启后底部行换成 6 键移动 pad（长按连续移动）
#define LL_TOP_COUNT      (4)
#define LL_TOP_BTN_W      (52)
#define LL_TOP_BTN_H      (22)
#define LL_TOP_GAP        (4)
#define LL_TOP_MARGIN     (4)
#define LL_TOP_Y          (4)
// 注意：整行按"当前可见的按钮"右对齐排布（见 ll_top_x_of），故没有固定的整行 X0/总宽：
// 面板收起时只剩「控制 / 退出」两枚，展开时四枚，两者都不留空洞。

// ---- 时间控制按钮（底部四分之一区域，底部让出状态栏）-----------------------
#define LL_TIME_COUNT     (4)
#define LL_TIME_BTN_H     (34)
#define LL_TIME_GAP       (4)
#define LL_TIME_MARGIN    (8)
#define LL_TIME_BOTTOM    (14) // 最底部状态栏高度（设计值；实际还会按状态行行高兜底）
#define LL_TIME_STATUS_GAP (4) // 按钮行与底部状态栏之间的空隙
#define LL_TIME_BG_PAD    (4)  // 底衬相对按钮行的上下外扩
#define LL_TIME_BG_MARGIN (4)  // 底衬左右边距
#define LL_TIME_BG_RADIUS (8)

// ---- 漫游移动 pad（开启漫游后替换底部时间按钮行）---------------------------
#define LL_ROAM_COUNT     (6)

// ---- 视角九宫格（画面中央，半透明）----------------------------------------
#define LL_VIEW_COLS      (3)
#define LL_VIEW_ROWS      (3)
#define LL_VIEW_BTN_W     (56)
#define LL_VIEW_BTN_H     (40)
#define LL_VIEW_GAP       (6)
#define LL_VIEW_ABOVE_GAP (6)  // 九宫格底边与时间面板底衬之间的空隙

// ---- 控制面板左右两列设置按钮（与九宫格三行齐平）-------------------------
// 左列：投影算法、赤道坐标、地平坐标
// 右列：体积云（顶格）、大气散射、地景
#define LL_OPT_COUNT      (3)
#define LL_OPT_GAP_X      (6)
#define LL_OPT_LINE_DY    (9)  // 两行按钮：中心到"名称/现值"两行视觉中心的距离

// ---- 设置界面（5x4 显式按钮；标题在第一行按钮上方）--------------------------
#define LL_SET_COLS        (UI_LL_SETTING_COLS)
#define LL_SET_ROWS        (UI_LL_SETTING_ROWS)
// 与控制按钮完全一致的尺寸/间距：56x40、间隙 6；5 列正好横跨 x=8..312，
// 4 行从控制面板首行 y=46 开始，末行到 y=224（底部状态栏 y>=227）。
#define LL_SET_BTN_W       (56)
#define LL_SET_BTN_H       (40)
#define LL_SET_GAP         (6)
#define LL_SET_TITLE_GAP   (18) // 标题行在第一行按钮上方（设计值）
#define LL_SET_LINE_DY     (8)  // 两行文字（名称/现值）中心距的一半

// ---- 版面收缩门限：屏幕至少要有这么大的活动区域 -----------------------------
// 横向：5 列宫格 304 设计 px + 左右各约 4 设计 px 边距；纵向：顶栏(y=4..26) 到
// 时间面板底衬(y=H-56) 再加余量。屏幕更小时按比例收缩 a（字号再降级）。
#define LL_LAYOUT_W        (312)
#define LL_LAYOUT_H        (232)
// 状态行很高时的纵向门限：顶栏(y=4..26) → 九宫格 → 时间面板底衬 → 状态行，
// 设计用量 202，留 6 设计 px 余量。
#define LL_LAYOUT_H_STATUS (208)

// ---- 配色 -----------------------------------------------------------------
#define LL_COLOR_BG_R       (18)
#define LL_COLOR_BG_G       (20)
#define LL_COLOR_BG_B       (26)
#define LL_COLOR_ACTIVE_R   (28)
#define LL_COLOR_ACTIVE_G   (78)
#define LL_COLOR_ACTIVE_B   (150)
#define LL_COLOR_PRESS_R    (64)
#define LL_COLOR_PRESS_G    (120)
#define LL_COLOR_PRESS_B    (200)
#define LL_COLOR_TEXT_R     (240)
#define LL_COLOR_TEXT_G     (240)
#define LL_COLOR_TEXT_B     (240)
#define LL_COLOR_RADIUS     (5)

// 顶部按钮 / 时间按钮 / 视角按钮的填充透明度（视角为“半透明”）
#define LL_ALPHA_TOP        (210)
#define LL_ALPHA_TIME       (210)
#define LL_ALPHA_VIEW       (100)
// 两行文字按钮（控制面板左右设置列 + 设置界面）：名称+现值信息密度高，
// 半透明 100 在正午亮天空上会洗掉文字对比度，故用更实的底色（仍能透出背景）
#define LL_ALPHA_OPTION      (168)
#define LL_ALPHA_OPTION_DIM  (110)
#define LL_COLOR_DIM_R      (168)
#define LL_COLOR_DIM_G      (176)
#define LL_COLOR_DIM_B      (190)

// ---------------------------------------------------------------------------
// 相对尺寸换算
// ---------------------------------------------------------------------------
// 设计值 → 当前像素（四舍五入；负值对称处理，C 的整除是向零截断）
static inline int32_t ll_da(int32_t design, int32_t a) {
    if (design >= 0) return (design * a + LL_BASE_PX / 2) / LL_BASE_PX;
    return -(((-design) * a + LL_BASE_PX / 2) / LL_BASE_PX);
}

static inline int32_t ll_da1(int32_t design, int32_t a) {
    int32_t v = ll_da(design, a);
    return (v < 1) ? 1 : v;
}

// 在 [FONT_SCALE_MIN_PX, max_px] 里找最大的像素字号，使「行高 + extra」能放进 avail_h。
// 默认字体/正常版面下第一次循环即命中（返回 max_px，逐像素不变）；只有用户把字号
// 调得远大于控件、或几何基准被屏幕收缩时才逐级降级，保证文字不溢出按钮。
static int32_t ll_fit_px(int32_t max_px, int32_t avail_h, int32_t extra) {
    if (max_px > FONT_SCALE_MAX_PX) max_px = FONT_SCALE_MAX_PX;
    if (max_px < FONT_SCALE_MIN_PX) max_px = FONT_SCALE_MIN_PX;
    for (int32_t px = max_px; px > FONT_SCALE_MIN_PX; px--) {
        if (gfx_font_line_height(GFX_FONT_PX(px)) + extra <= avail_h) return px;
    }
    return FONT_SCALE_MIN_PX;
}

// 全部控件几何（绘制与命中判定共用；单位：屏幕像素）
typedef struct {
    int32_t w, h;                 // 画布尺寸
    int32_t a;                    // 基准单位（320x240 默认字体下 = 12）
    uint32_t font_body;           // 单行按钮 / 两行按钮正文实际字体
    uint32_t font_large;          // 特殊按钮（设置界面「返回」）字体
    uint32_t font_title;          // 设置界面标题字体
    int32_t press_dy;             // 按下时文字下沉像素
    int32_t radius;               // 按钮圆角

    int32_t top_btn_w, top_btn_h, top_gap, top_margin, top_y;

    int32_t time_btn_w, time_total_w, time_btn_h, time_gap, time_margin;
    int32_t time_y, time_status_gap, time_bg_x, time_bg_y, time_bg_w, time_bg_h;
    int32_t time_bg_radius;
    int32_t roam_btn_w, roam_total_w;

    int32_t view_btn_w, view_btn_h, view_gap;
    int32_t view_total_w, view_total_h, view_x0, view_y0;

    int32_t opt_btn_w, opt_btn_h, opt_gap_x, opt_left_x0, opt_right_x0, opt_row_h;
    int32_t cloud_x, cloud_y, cloud_w, cloud_h;

    int32_t set_btn_w, set_btn_h, set_gap, set_x0, set_y0;
    int32_t set_title_x, set_title_y, set_title_gap;

    int32_t opt_line_dy, set_line_dy;
} LL_Geom;

// 最近一次绘制使用的画布尺寸：命中判定没有 gfx 参数，靠它保证与绘制同源。
// 未绘制过时回落到编译期逻辑分辨率（生产环境二者一致）。
static int32_t s_canvas_w = 0;
static int32_t s_canvas_h = 0;

static void ll_geom_build(LL_Geom *g, int32_t w, int32_t h) {
    if (w < 1) w = (int32_t)SCREEN_WIDTH;
    if (h < 1) h = (int32_t)SCREEN_HEIGHT;
    if (w < 1) w = 320;
    if (h < 1) h = 240;
    g->w = w;
    g->h = h;

    // ---- 基准单位 a：屏幕比例 + 当前字号，三者取大 ----
    // 分辨率基准与 font_scale.c 的预置表同口径：k2 = 2 × min(W/320, H/240)
    int32_t k2w = (w * 2 + 160) / 320;
    int32_t k2h = (h * 2 + 120) / 240;
    int32_t k2 = (k2w < k2h) ? k2w : k2h;
    if (k2 < 1) k2 = 1;
    int32_t a = (LL_BASE_PX * k2 + 1) / 2;

    int32_t px_medium = font_scale_px(FONT_ROLE_MEDIUM);
    int32_t px_large = font_scale_px(FONT_ROLE_LARGE);
    if (px_medium < 1) px_medium = LL_BASE_PX;
    if (px_large < 1) px_large = LL_BASE_LARGE_PX;
    // 底部状态行（ui_linglong_render_frame 用中号字绘制）的实际行高：既是时间按钮行
    // 的底部避让量，也参与下面的纵向门限。
    int32_t status_h = gfx_font_line_height(GFX_FONT_PX(px_medium));
    if (status_h < 1) status_h = LL_TIME_BOTTOM;
    if (px_medium > a) a = px_medium;
    int32_t a_large = (px_large * 3 + 2) / 4; // 16px = 4a/3 → a = 3/4 大号
    if (a_large > a) a = a_large;

    // 屏幕装不下整套控件时按比例收缩（字号随后再按框高降级）
    int32_t a_max_w = (w * LL_BASE_PX) / LL_LAYOUT_W;
    int32_t a_max_h = (h * LL_BASE_PX) / LL_LAYOUT_H;
    // 纵向还有一条更紧的约束：状态行很高（用户把中号调得远大于版面）时，时间面板
    // 被整体抬高，九宫格会被顶到顶栏下面。按「顶栏→时间面板→九宫格」的设计用量
    // （202 设计 px，留余量取 208）反推 a 的上限。
    int32_t avail_v = h - status_h;
    if (avail_v < 1) avail_v = 1;
    int32_t a_max_hs = (avail_v * LL_BASE_PX) / LL_LAYOUT_H_STATUS;
    if (a_max_hs < a_max_h) a_max_h = a_max_hs;
    int32_t a_max = (a_max_w < a_max_h) ? a_max_w : a_max_h;
    if (a_max < 1) a_max = 1;
    if (a > a_max) a = a_max;
    if (a < 1) a = 1;
    g->a = a;

    g->radius = ll_da1(LL_COLOR_RADIUS, a);
    g->press_dy = ll_da(1, a);
    if (g->press_dy < 1) g->press_dy = 1;

    // ---- 顶部按钮栏 ----
    g->top_btn_w  = ll_da1(LL_TOP_BTN_W, a);
    g->top_btn_h  = ll_da1(LL_TOP_BTN_H, a);
    g->top_gap    = ll_da(LL_TOP_GAP, a);
    g->top_margin = ll_da(LL_TOP_MARGIN, a);
    g->top_y      = ll_da(LL_TOP_Y, a);

    // ---- 时间控制按钮（底部四分之一区域，底部让出状态栏）----
    g->time_margin     = ll_da(LL_TIME_MARGIN, a);
    g->time_gap        = ll_da(LL_TIME_GAP, a);
    g->time_btn_h      = ll_da1(LL_TIME_BTN_H, a);
    g->time_status_gap = ll_da(LL_TIME_STATUS_GAP, a);

    // 底部状态栏实际是「中号行高」高的一行文字（ui_linglong_render_frame 绘制）；
    // 设计值 14 在默认字模下已留出空隙，这里再按行高兜底，避免字体行高偏大时压字。
    int32_t bottom = ll_da(LL_TIME_BOTTOM, a);
    if (status_h > 0 && bottom < status_h - g->time_status_gap) {
        bottom = status_h - g->time_status_gap;
    }
    if (bottom < 0) bottom = 0;
    g->time_y = h - bottom - g->time_status_gap - g->time_btn_h;
    if (g->time_y < 0) g->time_y = 0;

    g->time_bg_x      = ll_da(LL_TIME_BG_MARGIN, a);
    g->time_bg_w      = w - 2 * g->time_bg_x;
    if (g->time_bg_w < 1) g->time_bg_w = 1;
    g->time_bg_y      = g->time_y - ll_da(LL_TIME_BG_PAD, a);
    g->time_bg_h      = g->time_btn_h + 2 * ll_da(LL_TIME_BG_PAD, a);
    g->time_bg_radius = ll_da1(LL_TIME_BG_RADIUS, a);

    // 按钮等分剩余宽度（与设计一致：左右各留 margin，按钮之间留 gap）
    int32_t span = w - 2 * g->time_margin - (LL_TIME_COUNT - 1) * g->time_gap;
    g->time_btn_w = span / LL_TIME_COUNT;
    if (g->time_btn_w < 1) g->time_btn_w = 1;
    g->time_total_w = LL_TIME_COUNT * g->time_btn_w + (LL_TIME_COUNT - 1) * g->time_gap;

    span = w - 2 * g->time_margin - (LL_ROAM_COUNT - 1) * g->time_gap;
    g->roam_btn_w = span / LL_ROAM_COUNT;
    if (g->roam_btn_w < 1) g->roam_btn_w = 1;
    g->roam_total_w = LL_ROAM_COUNT * g->roam_btn_w + (LL_ROAM_COUNT - 1) * g->time_gap;

    // ---- 视角九宫格 ----
    g->view_btn_w = ll_da1(LL_VIEW_BTN_W, a);
    g->view_btn_h = ll_da1(LL_VIEW_BTN_H, a);
    g->view_gap   = ll_da(LL_VIEW_GAP, a);
    g->view_total_w = LL_VIEW_COLS * g->view_btn_w + (LL_VIEW_COLS - 1) * g->view_gap;
    g->view_total_h = LL_VIEW_ROWS * g->view_btn_h + (LL_VIEW_ROWS - 1) * g->view_gap;
    g->view_x0 = (w - g->view_total_w) / 2;

    // 纵向居中；若会压到时间面板，则上移到时间面板上方（320x240 下为 46，正好在画面中央偏上）
    int32_t view_y_center = (h - g->view_total_h) / 2;
    int32_t view_y_above  = g->time_bg_y - ll_da(LL_VIEW_ABOVE_GAP, a) - g->view_total_h;
    g->view_y0 = (view_y_center < view_y_above) ? view_y_center : view_y_above;

    // ---- 控制面板左右两列设置按钮（与九宫格三行齐平）----
    g->opt_btn_w    = g->view_btn_w;
    g->opt_btn_h    = g->view_btn_h;
    g->opt_gap_x    = ll_da(LL_OPT_GAP_X, a);
    g->opt_left_x0  = g->view_x0 - g->opt_gap_x - g->opt_btn_w;
    g->opt_right_x0 = g->view_x0 + g->view_total_w + g->view_gap;
    g->opt_row_h    = g->view_btn_h + g->view_gap;

    // ---- 「体积云」开关（控制面板右上角空位，即“右转”右侧；与面板同显同隐）----
    g->cloud_x = g->opt_right_x0;
    g->cloud_y = g->view_y0;
    g->cloud_w = g->view_btn_w;
    g->cloud_h = g->view_btn_h;

    // ---- 设置界面（5x4 显式按钮；标题在第一行按钮上方）----
    g->set_btn_w = ll_da1(LL_SET_BTN_W, a);
    g->set_btn_h = ll_da1(LL_SET_BTN_H, a);
    g->set_gap   = ll_da(LL_SET_GAP, a);
    int32_t set_total_w = LL_SET_COLS * g->set_btn_w + (LL_SET_COLS - 1) * g->set_gap;
    g->set_x0 = (w - set_total_w) / 2;
    g->set_y0 = g->view_y0;
    g->set_title_gap = ll_da(LL_SET_TITLE_GAP, a);
    g->set_title_x = g->set_x0;
    g->set_title_y = g->set_y0 - g->set_title_gap;
    if (g->set_title_y < 0) g->set_title_y = 0;

    // ---- 两行按钮的行距 ----
    // 设计值 × a/12 给出"版面比例"；但若用户字号明显小于版面（例如 960x720 仍用
    // 12px 字），按版面放大出的行距会让上下两行相隔很远，此时按实际行高收紧。
    // 默认字体 / 字号与版面同步时 natural_dy ≥ 设计值，结果与设计逐像素一致。
    int32_t req_lh = gfx_font_line_height(GFX_FONT_PX(px_medium));
    int32_t line_gap = req_lh / 4;
    if (line_gap < 2) line_gap = 2;
    int32_t natural_dy = (req_lh + line_gap) / 2;
    g->opt_line_dy = ll_da(LL_OPT_LINE_DY, a);
    if (natural_dy < g->opt_line_dy) g->opt_line_dy = natural_dy;
    g->set_line_dy = ll_da(LL_SET_LINE_DY, a);
    if (natural_dy < g->set_line_dy) g->set_line_dy = natural_dy;

    // ---- 文字字号：从语义字号起，按各自框高降级到放得下 ----
    int32_t pad = ll_da1(2, a);
    int32_t body_px = ll_fit_px(px_medium, g->top_btn_h - 2 * pad, 0); // 单行（最矮的是顶栏）
    int32_t fit;
    fit = ll_fit_px(px_medium, g->opt_btn_h - 2 * pad, 2 * g->opt_line_dy); // 两行设置列
    if (fit < body_px) body_px = fit;
    fit = ll_fit_px(px_medium, g->set_btn_h - 2 * pad, 2 * g->set_line_dy); // 两行设置界面
    if (fit < body_px) body_px = fit;
    g->font_body = GFX_FONT_PX(body_px);

    g->font_large = GFX_FONT_PX(ll_fit_px(px_large, g->set_btn_h - 2 * pad, 0));
    g->font_title = GFX_FONT_PX(ll_fit_px(px_medium, g->set_title_gap, 0));
}

// 命中判定用（无 gfx 参数）：画布尺寸取最近一次绘制值，未绘制过则用逻辑分辨率
static void ll_geom(LL_Geom *g) {
    int32_t w = (s_canvas_w > 0) ? s_canvas_w : (int32_t)SCREEN_WIDTH;
    int32_t h = (s_canvas_h > 0) ? s_canvas_h : (int32_t)SCREEN_HEIGHT;
    ll_geom_build(g, w, h);
}

// 绘制用：顺带记下画布尺寸，保证随后的命中判定与本次绘制同源
static void ll_geom_draw(LL_Geom *g, Nano_GFX *gfx) {
    if (gfx != NULL) {
        s_canvas_w = (int32_t)gfx->width;
        s_canvas_h = (int32_t)gfx->height;
    }
    ll_geom(g);
}

static int32_t s_controls_visible = 0; // 时间按钮与视角九宫格同显同隐
static int32_t s_pressed = UI_LL_CTRL_NONE; // 当前按住的控件动作（用于高亮）
static uint8_t s_dirty = 0;                // 面板显隐/按住高亮变化，供调用方决定是否重绘

// 拖动视角状态：控制面板隐藏时，按下点不在顶部按钮上即启动拖动
static int32_t s_drag_active = 0;
static int32_t s_drag_last_x = 0;
static int32_t s_drag_last_y = 0;

// 设置界面按住高亮（-1=无；0..19=单元格索引）
static int32_t s_setting_pressed = -1;

// 顶部按钮从左到右的动作
static const int32_t S_TOP_ACTION[LL_TOP_COUNT] = {
    UI_LL_CTRL_SETTINGS, UI_LL_CTRL_ROAM, UI_LL_CTRL_CONTROLS, UI_LL_CTRL_EXIT,
};
static const wchar_t *S_TOP_LABEL[LL_TOP_COUNT] = {
    L"设置", L"漫游", L"控制", L"退出",
};

// 顶部按钮可见性：「控制」是面板显隐开关，永远可见；「退出」同理。
// 「设置」「漫游」属于面板内的功能，只在控制面板展开时出现（收起时不给用户
// 一个"点了会打开看不到的面板里的东西"的入口）。
static int32_t ll_top_visible(int32_t i) {
    int32_t a = S_TOP_ACTION[i];
    if (a == UI_LL_CTRL_CONTROLS || a == UI_LL_CTRL_EXIT) return 1;
    return s_controls_visible ? 1 : 0;
}

// 可见按钮数（用于右对齐排布：收起时不留空洞）
static int32_t ll_top_visible_count(void) {
    int32_t n = 0;
    for (int32_t i = 0; i < LL_TOP_COUNT; i++) if (ll_top_visible(i)) n++;
    return n;
}

// 第 k 个可见按钮的 x（k 从 0 起，按"可见者"右对齐）
static int32_t ll_top_x_of(const LL_Geom *g, int32_t k) {
    int32_t n = ll_top_visible_count();
    int32_t x0 = g->w - g->top_margin - (n * g->top_btn_w + (n - 1) * g->top_gap);
    return x0 + k * (g->top_btn_w + g->top_gap);
}

// 漫游移动 pad：动作、标签与方向位
static const int32_t S_ROAM_ACTION[LL_ROAM_COUNT] = {
    UI_LL_CTRL_MOVE_FWD, UI_LL_CTRL_MOVE_BACK, UI_LL_CTRL_MOVE_LEFT,
    UI_LL_CTRL_MOVE_RIGHT, UI_LL_CTRL_MOVE_UP, UI_LL_CTRL_MOVE_DOWN,
};
static const wchar_t *S_ROAM_LABEL[LL_ROAM_COUNT] = {
    L"前进", L"后退", L"左移", L"右移", L"上升", L"下降",
};
static const int32_t S_ROAM_BIT[LL_ROAM_COUNT] = {
    UI_LL_ROAM_FWD, UI_LL_ROAM_BACK, UI_LL_ROAM_LEFT,
    UI_LL_ROAM_RIGHT, UI_LL_ROAM_UP, UI_LL_ROAM_DOWN,
};

// 漫游状态（绘制/命中/按住轮询共用）：由 ui_linglong_ctrl_draw 的 state 刷新
static int32_t s_roam_enable = 0;
static int32_t s_roam_speed_level = 1;

// 时间按钮从左到右的动作
static const int32_t S_TIME_ACTION[LL_TIME_COUNT] = {
    UI_LL_CTRL_REWIND, UI_LL_CTRL_REALTIME, UI_LL_CTRL_RUNPAUSE, UI_LL_CTRL_FORWARD,
};
static const wchar_t *S_TIME_LABEL[LL_TIME_COUNT] = {
    L"<<", L"实时", L"运行/暂停", L">>",
};

// 视角九宫格：与十六键数字键 1~9 一一对应（正中“归中”不参与按住重复）
static const wchar_t *S_VIEW_LABEL[LL_VIEW_ROWS][LL_VIEW_COLS] = {
    {L"左转", L"低头", L"右转"},
    {L"左倾", L"归中", L"右倾"},
    {L"拉远", L"抬头", L"推近"},
};

// 控制面板左列（原云参数位置）：动作与名称
static const int32_t S_LEFT_ACTION[LL_OPT_COUNT] = {
    UI_LL_CTRL_PROJECTION, UI_LL_CTRL_EQUATORIAL, UI_LL_CTRL_HORIZONTAL,
};
static const wchar_t *S_LEFT_LABEL[LL_OPT_COUNT] = {
    L"投影算法", L"赤道坐标", L"地平坐标",
};

// 控制面板右列（体积云按钮下方两格）：动作与名称
static const int32_t S_RIGHT_ACTION[2] = {
    UI_LL_CTRL_SKY_MODEL, UI_LL_CTRL_LANDSCAPE,
};
static const wchar_t *S_RIGHT_LABEL[2] = {
    L"大气散射", L"地景",
};

// 各设置项的现值名称（索引越界时统一回退到 0）
static const wchar_t *S_PROJECTION_NAME[2] = {L"鱼眼", L"透视"};
static const wchar_t *S_OFF_ON_NAME[2] = {L"关", L"开"};
static const wchar_t *S_HORIZONTAL_NAME[3] = {L"关", L"方位角", L"坐标圈"};
// 大气散射现值名（按下标与 Linglong_Config.sky_model 对应）。「简化模型」「一次散射」
// 两档已从选项里屏蔽（见 ui_linglong.c 的 ui_linglong_next_sky_model），循环不会落到它们，
// 这里保留名称只为“手改配置时也能显示出当前值”。
static const wchar_t *S_SKY_MODEL_NAME[6] = {L"关", L"简化模型", L"一次散射", L"二次散射", L"体积云", L"海洋天空"};
static const wchar_t *S_LANDSCAPE_NAME[4] = {L"关", L"草原", L"卫星照片", L"实时海洋"};

static int32_t ll_in_rect(int32_t x, int32_t y, int32_t rx, int32_t ry, int32_t rw, int32_t rh) {
    return (x >= rx && x < rx + rw && y >= ry && y < ry + rh);
}

// 通用按钮命中（定义在下方；ll_hit_test_g 先用）
static int32_t ll_rect_hit(const LL_Geom *g, int32_t x, int32_t y, int32_t w, int32_t h,
                           int32_t px, int32_t py);

// 命中判定：返回对应动作，未命中返回 NONE
static int32_t ll_hit_test_g(const LL_Geom *g, int32_t x, int32_t y) {
    // 顶部按钮（只对当前可见的做命中；布局按"可见者"右对齐，与绘制同源）
    {
        int32_t k = 0;
        for (int32_t i = 0; i < LL_TOP_COUNT; i++) {
            if (!ll_top_visible(i)) continue;
            int32_t bx = ll_top_x_of(g, k++);
            if (ll_rect_hit(g, bx, g->top_y, g->top_btn_w, g->top_btn_h, x, y)) {
                return S_TOP_ACTION[i];
            }
        }
    }

    // 「体积云」开关（控制面板右上角空位，仅面板可见时）
    if (s_controls_visible && ll_rect_hit(g, g->cloud_x, g->cloud_y, g->cloud_w, g->cloud_h, x, y)) {
        return UI_LL_CTRL_CLOUD_LAYER;
    }

    // 漫游移动 pad（仅“控制”面板可见、且漫游开启时；位置与时间按钮行相同）
    if (s_controls_visible && s_roam_enable &&
        ll_in_rect(x, y, g->time_margin, g->time_y, g->roam_total_w, g->time_btn_h)) {
        for (int32_t i = 0; i < LL_ROAM_COUNT; i++) {
            int32_t bx = g->time_margin + i * (g->roam_btn_w + g->time_gap);
            if (ll_rect_hit(g, bx, g->time_y, g->roam_btn_w, g->time_btn_h, x, y)) {
                return S_ROAM_ACTION[i];
            }
        }
        return UI_LL_CTRL_NONE;
    }

    // 时间控制按钮（仅“控制”面板可见时）
    if (s_controls_visible && !s_roam_enable &&
        ll_in_rect(x, y, g->time_margin, g->time_y, g->time_total_w, g->time_btn_h)) {
        for (int32_t i = 0; i < LL_TIME_COUNT; i++) {
            int32_t bx = g->time_margin + i * (g->time_btn_w + g->time_gap);
            if (ll_rect_hit(g, bx, g->time_y, g->time_btn_w, g->time_btn_h, x, y)) {
                return S_TIME_ACTION[i];
            }
        }
        return UI_LL_CTRL_NONE;
    }

    // 视角九宫格（仅“控制”面板可见时）
    if (s_controls_visible && ll_in_rect(x, y, g->view_x0, g->view_y0,
            g->view_total_w, g->view_total_h)) {
        for (int32_t r = 0; r < LL_VIEW_ROWS; r++) {
            for (int32_t c = 0; c < LL_VIEW_COLS; c++) {
                int32_t bx = g->view_x0 + c * (g->view_btn_w + g->view_gap);
                int32_t by = g->view_y0 + r * (g->view_btn_h + g->view_gap);
                if (ll_rect_hit(g, bx, by, g->view_btn_w, g->view_btn_h, x, y)) {
                    return UI_LL_CTRL_VIEW_1 + r * LL_VIEW_COLS + c;
                }
            }
        }
        return UI_LL_CTRL_NONE;
    }

    // 控制面板左列设置按钮
    if (s_controls_visible && ll_in_rect(x, y, g->opt_left_x0, g->view_y0,
            g->opt_btn_w, LL_OPT_COUNT * g->opt_row_h - g->view_gap)) {
        for (int32_t i = 0; i < LL_OPT_COUNT; i++) {
            if (ll_rect_hit(g, g->opt_left_x0, g->view_y0 + i * g->opt_row_h,
                    g->opt_btn_w, g->opt_btn_h, x, y)) {
                return S_LEFT_ACTION[i];
            }
        }
        return UI_LL_CTRL_NONE;
    }

    // 右列体积云下方两格：大气散射、地景
    if (s_controls_visible && ll_in_rect(x, y, g->opt_right_x0, g->view_y0 + g->opt_row_h,
            g->opt_btn_w, 2 * g->opt_row_h - g->view_gap)) {
        for (int32_t i = 0; i < 2; i++) {
            if (ll_rect_hit(g, g->opt_right_x0, g->view_y0 + (i + 1) * g->opt_row_h,
                    g->opt_btn_w, g->opt_btn_h, x, y)) {
                return S_RIGHT_ACTION[i];
            }
        }
        return UI_LL_CTRL_NONE;
    }

    return UI_LL_CTRL_NONE;
}

static int32_t ll_hit_test(int32_t x, int32_t y) {
    LL_Geom g;
    ll_geom(&g);
    return ll_hit_test_g(&g, x, y);
}

// 视角方向按钮的按住查询（与 ll_hit_test 共用同一套几何，但只认可重复的 8 枚按钮）。
// 供调用方每帧轮询，实现“按住反复触发”。
int32_t ui_linglong_ctrl_view_held(int32_t is_touching, int32_t x, int32_t y) {
    if (!s_controls_visible || !is_touching) return UI_LL_CTRL_NONE;
    LL_Geom g;
    ll_geom(&g);
    for (int32_t r = 0; r < LL_VIEW_ROWS; r++) {
        for (int32_t c = 0; c < LL_VIEW_COLS; c++) {
            int32_t action = UI_LL_CTRL_VIEW_1 + r * LL_VIEW_COLS + c;
            if (action == UI_LL_CTRL_VIEW_CENTER) continue; // 归中：单击生效，不重复
            int32_t bx = g.view_x0 + c * (g.view_btn_w + g.view_gap);
            int32_t by = g.view_y0 + r * (g.view_btn_h + g.view_gap);
            if (ll_rect_hit(&g, bx, by, g.view_btn_w, g.view_btn_h, x, y)) {
                return action;
            }
        }
    }
    return UI_LL_CTRL_NONE;
}

void ui_linglong_ctrl_init(void) {
    ui_linglong_ctrl_reset();
}

void ui_linglong_ctrl_reset(void) {
    s_controls_visible = 0;
    s_pressed = UI_LL_CTRL_NONE;
    s_dirty = 0;
    s_drag_active = 0;
    s_drag_last_x = 0;
    s_drag_last_y = 0;
}

void ui_linglong_ctrl_show_controls(void) {
    if (!s_controls_visible) {
        s_controls_visible = 1;
        s_dirty = 1;
    }
}

void ui_linglong_ctrl_settings_reset(void) {
    s_setting_pressed = -1;
}

uint8_t ui_linglong_ctrl_take_dirty(void) {
    uint8_t d = s_dirty;
    s_dirty = 0;
    return d;
}

int32_t ui_linglong_ctrl_poll_drag(int32_t touch_edge, int32_t is_touching,
                                   int32_t x, int32_t y,
                                   int32_t down_x, int32_t down_y,
                                   int32_t *out_dx, int32_t *out_dy) {
    if (out_dx) *out_dx = 0;
    if (out_dy) *out_dy = 0;

    // 控制面板可见时触屏归按钮/面板，不拖动视角
    if (s_controls_visible) {
        s_drag_active = 0;
        return 0;
    }

    int32_t down = (touch_edge & TOUCH_EDGE_DOWN) != 0;
    int32_t up   = (touch_edge & TOUCH_EDGE_UP) != 0;

    if (down) {
        // 顶部按钮上的按下属于点击，不启动拖动（面板隐藏时顶部按钮仍常驻）
        if (ll_hit_test(down_x, down_y) == UI_LL_CTRL_NONE) {
            s_drag_active = 1;
            s_drag_last_x = down_x;
            s_drag_last_y = down_y;
        }
        else {
            s_drag_active = 0;
        }
        // 亚帧点按（DOWN+UP 同帧）：不产生拖动位移
        if (up) {
            s_drag_active = 0;
            return 0;
        }
    }

    if (!s_drag_active) return 0;

    // 松开沿：用最后有效触点计算最后一段位移，然后结束拖动
    if (!is_touching && !up) {
        s_drag_active = 0;
        return 0;
    }

    int32_t dx = x - s_drag_last_x;
    int32_t dy = y - s_drag_last_y;
    s_drag_last_x = x;
    s_drag_last_y = y;
    if (up) {
        s_drag_active = 0;
    }
    if (dx == 0 && dy == 0) return 0;

    if (out_dx) *out_dx = dx;
    if (out_dy) *out_dy = dy;
    return 1;
}

int32_t ui_linglong_ctrl_handle_touch(int32_t touch_edge, int32_t x, int32_t y,
                                      int32_t down_x, int32_t down_y) {
    int32_t action = UI_LL_CTRL_NONE;

    // 按下沿：只锁存高亮，不触发动作（状态切换一律在松手沿，遵循项目触屏范式）
    if (touch_edge & TOUCH_EDGE_DOWN) {
        int32_t pressed = ll_hit_test(down_x, down_y);
        if (pressed != s_pressed) {
            s_pressed = pressed;
            s_dirty = 1;
        }
    }

    // 松开沿：按下点与松开点必须命中同一个按钮才算一次点击（拖动离手不触发）
    if (touch_edge & TOUCH_EDGE_UP) {
        int32_t down_action = ll_hit_test(down_x, down_y);
        int32_t up_action = ll_hit_test(x, y);
        if (down_action != UI_LL_CTRL_NONE && down_action == s_pressed && up_action == down_action) {
            action = down_action;
        }
        if (s_pressed != UI_LL_CTRL_NONE) {
            s_pressed = UI_LL_CTRL_NONE;
            s_dirty = 1;
        }

        // 顶部“控制”：两组控件同显同隐
        if (action == UI_LL_CTRL_CONTROLS) {
            s_controls_visible = !s_controls_visible;
            s_dirty = 1;
        }
    }

    if (action != UI_LL_CTRL_NONE) {
        s_dirty = 1;
    }

    return action;
}

// 设置界面命中：返回单元格索引，未命中 -1
static int32_t ll_setting_hit_test(int32_t x, int32_t y) {
    LL_Geom g;
    ll_geom(&g);
    for (int32_t r = 0; r < LL_SET_ROWS; r++) {
        for (int32_t c = 0; c < LL_SET_COLS; c++) {
            int32_t bx = g.set_x0 + c * (g.set_btn_w + g.set_gap);
            int32_t by = g.set_y0 + r * (g.set_btn_h + g.set_gap);
            if (ll_rect_hit(&g, bx, by, g.set_btn_w, g.set_btn_h, x, y)) {
                return r * LL_SET_COLS + c;
            }
        }
    }
    return -1;
}

int32_t ui_linglong_ctrl_settings_handle_touch(int32_t touch_edge, int32_t x, int32_t y,
                                               int32_t down_x, int32_t down_y) {
    int32_t cell = -1;

    if (touch_edge & TOUCH_EDGE_DOWN) {
        s_setting_pressed = ll_setting_hit_test(down_x, down_y);
    }

    if (touch_edge & TOUCH_EDGE_UP) {
        int32_t down_cell = ll_setting_hit_test(down_x, down_y);
        int32_t up_cell = ll_setting_hit_test(x, y);
        if (down_cell >= 0 && down_cell == s_setting_pressed && up_cell == down_cell) {
            cell = down_cell;
        }
        s_setting_pressed = -1;
    }

    return cell;
}

static int32_t ll_rect_hit(const LL_Geom *g, int32_t x, int32_t y, int32_t w, int32_t h,
                           int32_t px, int32_t py) {
    Ui_Button b;
    ui_button_init(&b, 0, x, y, w, h);
    b.style = UI_BTN_STYLE_ROUNDED;
    b.radius = (int16_t)g->radius;
    return ui_button_hit(&b, px, py);
}

// 简单单行按钮的文本内容：常态 235、按下 255，保留原来的文字亮度差。
static void ll_simple_content(Nano_GFX *gfx, const Ui_Button *b,
                              int32_t base_cx, int32_t base_cy,
                              Ui_Button_Visual vis, void *user) {
    (void)base_cx;
    (void)base_cy;
    (void)user;
    if (b->label == NULL) return;
    int32_t cy = ui_button_label_cy(b, vis);
    uint8_t mode = (vis == UI_BTN_VIS_PRESSED || vis == UI_BTN_VIS_SELECTED_PRESSED) ? 255 : 235;
    gfx_font_draw_text_centered(gfx, b->font_id, (wchar_t *)b->label,
        b->x + b->w / 2, cy,
        LL_COLOR_TEXT_R, LL_COLOR_TEXT_G, LL_COLOR_TEXT_B, mode);
}

static void ll_simple_theme(Ui_Button_Theme *t, int32_t active, uint8_t alpha) {
    memset(t, 0, sizeof(*t));
    Ui_RGB base = active ? (Ui_RGB){LL_COLOR_ACTIVE_R, LL_COLOR_ACTIVE_G, LL_COLOR_ACTIVE_B}
                         : (Ui_RGB){LL_COLOR_BG_R, LL_COLOR_BG_G, LL_COLOR_BG_B};
    Ui_RGB press = {LL_COLOR_PRESS_R, LL_COLOR_PRESS_G, LL_COLOR_PRESS_B};
    Ui_RGB text = {LL_COLOR_TEXT_R, LL_COLOR_TEXT_G, LL_COLOR_TEXT_B};
    for (int32_t i = 0; i < UI_BTN_VIS_COUNT; i++) {
        t->bg[i] = base;
        t->fg[i] = text;
        t->bg_alpha[i] = alpha;
        t->border_alpha[i] = 0;
    }
    t->bg[UI_BTN_VIS_PRESSED] = press;
    t->bg[UI_BTN_VIS_SELECTED] = base;
    t->bg[UI_BTN_VIS_SELECTED_PRESSED] = press;
}

// 两行/特殊设置按钮的文本内容。颜色、字高、行偏移由调用方填入。
typedef struct {
    uint8_t lr, lg, lb;
    uint8_t vr, vg, vb;
    uint8_t label_alpha;
    uint8_t value_alpha;
    int16_t label_dy;
    int16_t value_dy;
    uint8_t has_value;
} LL_Cell_Content;

static void ll_cell_content(Nano_GFX *gfx, const Ui_Button *b,
                            int32_t base_cx, int32_t base_cy,
                            Ui_Button_Visual vis, void *user) {
    (void)base_cx;
    (void)base_cy;
    if (b->label == NULL) return;
    const LL_Cell_Content *c = (const LL_Cell_Content *)user;
    int32_t cy = ui_button_label_cy(b, vis);
    gfx_font_draw_text_centered(gfx, b->font_id, (wchar_t *)b->label,
        b->x + b->w / 2, cy + c->label_dy,
        c->lr, c->lg, c->lb, c->label_alpha);
    if (c->has_value && b->value != NULL) {
        gfx_font_draw_text_centered(gfx, b->value_font_id, (wchar_t *)b->value,
            b->x + b->w / 2, cy + c->value_dy,
            c->vr, c->vg, c->vb, c->value_alpha);
    }
}

static void ll_cell_theme(Ui_Button_Theme *t, Ui_RGB normal, Ui_RGB pressed,
                          uint8_t alpha_normal, uint8_t alpha_pressed) {
    memset(t, 0, sizeof(*t));
    Ui_RGB text = {LL_COLOR_TEXT_R, LL_COLOR_TEXT_G, LL_COLOR_TEXT_B};
    for (int32_t i = 0; i < UI_BTN_VIS_COUNT; i++) {
        t->bg[i] = normal;
        t->fg[i] = text;
        t->bg_alpha[i] = alpha_normal;
        t->border_alpha[i] = 0;
    }
    t->bg[UI_BTN_VIS_PRESSED] = pressed;
    t->bg_alpha[UI_BTN_VIS_PRESSED] = alpha_pressed;
    t->bg[UI_BTN_VIS_SELECTED] = normal;
    t->bg[UI_BTN_VIS_SELECTED_PRESSED] = pressed;
    t->bg_alpha[UI_BTN_VIS_SELECTED_PRESSED] = alpha_pressed;
}

// 单个按钮：底色 + 居中文字（active=功能激活，pressed=当前按住）
static void ll_draw_button(Nano_GFX *gfx, const LL_Geom *g,
                           int32_t x, int32_t y, int32_t w, int32_t h,
                           const wchar_t *label, uint32_t font_id,
                           int32_t active, int32_t pressed, uint8_t alpha) {
    Ui_Button b;
    ui_button_init(&b, 0, x, y, w, h);
    b.style = UI_BTN_STYLE_ROUNDED;
    b.radius = (int16_t)g->radius;
    b.flags = UI_BTN_FLAG_DRAW_BG;
    b.font_id = font_id;
    b.press_text_dy = (int8_t)g->press_dy;
    b.content_draw = ll_simple_content;
    ui_button_set_text(&b, label, NULL);

    Ui_Button_Theme t;
    ll_simple_theme(&t, active, alpha);

    Ui_Button_Visual vis;
    if (pressed) vis = active ? UI_BTN_VIS_SELECTED_PRESSED : UI_BTN_VIS_PRESSED;
    else         vis = active ? UI_BTN_VIS_SELECTED : UI_BTN_VIS_NORMAL;
    ui_button_draw(gfx, &b, &t, vis);
}

static void ll_draw_top(Nano_GFX *gfx, const LL_Geom *g) {
    int32_t k = 0;
    for (int32_t i = 0; i < LL_TOP_COUNT; i++) {
        if (!ll_top_visible(i)) continue;
        int32_t x = ll_top_x_of(g, k++);
        int32_t active = (S_TOP_ACTION[i] == UI_LL_CTRL_CONTROLS && s_controls_visible)
                      || (S_TOP_ACTION[i] == UI_LL_CTRL_ROAM && s_roam_enable);
        int32_t pressed = (s_pressed == S_TOP_ACTION[i]);
        ll_draw_button(gfx, g, x, g->top_y, g->top_btn_w, g->top_btn_h,
            S_TOP_LABEL[i], g->font_body, active, pressed, LL_ALPHA_TOP);
    }
}

static void ll_draw_roam(Nano_GFX *gfx, const LL_Geom *g, int32_t speed_level) {
    if (!s_controls_visible || !s_roam_enable) return;

    gfx_draw_rounded_rectangle(gfx, g->time_bg_x, g->time_bg_y,
        g->time_bg_w, g->time_bg_h,
        g->time_bg_radius, g->time_bg_radius, g->time_bg_radius, g->time_bg_radius,
        0, 0, 0, 70);

    for (int32_t i = 0; i < LL_ROAM_COUNT; i++) {
        int32_t x = g->time_margin + i * (g->roam_btn_w + g->time_gap);
        int32_t pressed = (s_pressed == S_ROAM_ACTION[i]);
        // 上升/下降用不同底色区分（水平四键为主，垂直两键为辅）
        int32_t active = (i >= 4) ? 1 : 0;
        ll_draw_button(gfx, g, x, g->time_y, g->roam_btn_w, g->time_btn_h,
            S_ROAM_LABEL[i], g->font_body, active, pressed, LL_ALPHA_TIME);
    }
    (void)speed_level;
}

static void ll_draw_time(Nano_GFX *gfx, const LL_Geom *g, int32_t running_state, int32_t speed) {
    if (!s_controls_visible) return;

    // 底衬：让按钮在下四分之一区域（地景/天空）上保持可读，同时仍能透出背景
    gfx_draw_rounded_rectangle(gfx, g->time_bg_x, g->time_bg_y,
        g->time_bg_w, g->time_bg_h,
        g->time_bg_radius, g->time_bg_radius, g->time_bg_radius, g->time_bg_radius,
        0, 0, 0, 70);

    for (int32_t i = 0; i < LL_TIME_COUNT; i++) {
        int32_t x = g->time_margin + i * (g->time_btn_w + g->time_gap);
        int32_t active = 0;
        if (S_TIME_ACTION[i] == UI_LL_CTRL_REALTIME) {
            active = (running_state == 2);
        }
        else if (S_TIME_ACTION[i] == UI_LL_CTRL_RUNPAUSE) {
            active = (running_state != 0);
        }
        else if (S_TIME_ACTION[i] == UI_LL_CTRL_REWIND) {
            active = (running_state == 1 && speed < 0);
        }
        else if (S_TIME_ACTION[i] == UI_LL_CTRL_FORWARD) {
            active = (running_state == 1 && speed > 0);
        }
        int32_t pressed = (s_pressed == S_TIME_ACTION[i]);
        ll_draw_button(gfx, g, x, g->time_y, g->time_btn_w, g->time_btn_h,
            S_TIME_LABEL[i], g->font_body, active, pressed, LL_ALPHA_TIME);
    }
}

static void ll_draw_view(Nano_GFX *gfx, const LL_Geom *g) {
    if (!s_controls_visible) return;

    for (int32_t r = 0; r < LL_VIEW_ROWS; r++) {
        for (int32_t c = 0; c < LL_VIEW_COLS; c++) {
            int32_t x = g->view_x0 + c * (g->view_btn_w + g->view_gap);
            int32_t y = g->view_y0 + r * (g->view_btn_h + g->view_gap);
            int32_t action = UI_LL_CTRL_VIEW_1 + r * LL_VIEW_COLS + c;
            int32_t pressed = (s_pressed == action);
            ll_draw_button(gfx, g, x, y, g->view_btn_w, g->view_btn_h,
                S_VIEW_LABEL[r][c], g->font_body, 0, pressed,
                pressed ? 180 : LL_ALPHA_VIEW);
        }
    }
}

// 两行按钮：上行名称，下行现值（体积云三个参数按钮用，现值直接可见）
// enabled=0 时（当前天空模型不吃体积云参数）整枚画暗，避免“点了没反应”的困惑；
// 点按仍然生效（参数被记住，切到体积云档位即体现）。
static void ll_draw_option_button(Nano_GFX *gfx, const LL_Geom *g,
                                 int32_t x, int32_t y, int32_t w, int32_t h,
                                 const wchar_t *label, const wchar_t *value,
                                 int32_t pressed, int32_t enabled) {
    Ui_Button b;
    ui_button_init(&b, 0, x, y, w, h);
    b.style = UI_BTN_STYLE_ROUNDED;
    b.radius = (int16_t)g->radius;
    b.flags = UI_BTN_FLAG_DRAW_BG;
    b.font_id = g->font_body;
    b.value_font_id = g->font_body;
    b.press_text_dy = (int8_t)g->press_dy;
    b.content_draw = ll_cell_content;
    ui_button_set_text(&b, label, value);

    LL_Cell_Content content;
    content.lr = enabled ? LL_COLOR_TEXT_R : LL_COLOR_DIM_R;
    content.lg = enabled ? LL_COLOR_TEXT_G : LL_COLOR_DIM_G;
    content.lb = enabled ? LL_COLOR_TEXT_B : LL_COLOR_DIM_B;
    content.vr = enabled ? 200 : LL_COLOR_DIM_R;
    content.vg = enabled ? 232 : LL_COLOR_DIM_G;
    content.vb = enabled ? 255 : LL_COLOR_DIM_B;
    content.label_alpha = enabled ? 235 : 200;
    content.value_alpha = enabled ? 245 : 200;
    content.label_dy = (int16_t)(-g->opt_line_dy);
    content.value_dy = (int16_t)(g->opt_line_dy);
    content.has_value = 1;
    b.content_user = &content;

    Ui_Button_Theme t;
    Ui_RGB normal = {LL_COLOR_BG_R, LL_COLOR_BG_G, LL_COLOR_BG_B};
    Ui_RGB press = {LL_COLOR_PRESS_R, LL_COLOR_PRESS_G, LL_COLOR_PRESS_B};
    ll_cell_theme(&t, normal, press,
                  enabled ? LL_ALPHA_OPTION : LL_ALPHA_OPTION_DIM, 205);
    ui_button_draw(gfx, &b, &t, pressed ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL);
}

static const wchar_t *ll_option_name(const wchar_t *const *table, int32_t count, int32_t index) {
    if (index < 0 || index >= count) index = 0;
    return table[index];
}

// 控制面板左右两列设置按钮：两行文字，上行名称、下行现值
static void ll_draw_control_options(Nano_GFX *gfx, const LL_Geom *g,
                                    const UiLinglongCtrlState *st) {
    if (!s_controls_visible) return;

    const wchar_t *left_values[LL_OPT_COUNT];
    left_values[0] = ll_option_name(S_PROJECTION_NAME, 2, st->projection);
    left_values[1] = ll_option_name(S_OFF_ON_NAME, 2, st->equatorial_coord);
    left_values[2] = ll_option_name(S_HORIZONTAL_NAME, 3, st->horizontal_coord);
    for (int32_t i = 0; i < LL_OPT_COUNT; i++) {
        int32_t pressed = (s_pressed == S_LEFT_ACTION[i]);
        ll_draw_option_button(gfx, g, g->opt_left_x0, g->view_y0 + i * g->opt_row_h,
            g->opt_btn_w, g->opt_btn_h,
            S_LEFT_LABEL[i], left_values[i], pressed, 1);
    }

    const wchar_t *right_values[2];
    right_values[0] = ll_option_name(S_SKY_MODEL_NAME, 6, st->sky_model);
    right_values[1] = ll_option_name(S_LANDSCAPE_NAME, 4, st->landscape_index);
    for (int32_t i = 0; i < 2; i++) {
        int32_t pressed = (s_pressed == S_RIGHT_ACTION[i]);
        ll_draw_option_button(gfx, g, g->opt_right_x0, g->view_y0 + (i + 1) * g->opt_row_h,
            g->opt_btn_w, g->opt_btn_h,
            S_RIGHT_LABEL[i], right_values[i], pressed, 1);
    }
}

// 控制面板右上角的「体积云」开关（两行：名称 + 开/关，与左右两列设置按钮同款）
static void ll_draw_cloud_button(Nano_GFX *gfx, const LL_Geom *g, const UiLinglongCtrlState *st) {
    if (!s_controls_visible) return;
    const wchar_t *value = st->cloud_enable ? L"开" : L"关";
    int32_t pressed = (s_pressed == UI_LL_CTRL_CLOUD_LAYER);
    ll_draw_option_button(gfx, g, g->cloud_x, g->cloud_y, g->cloud_w, g->cloud_h,
        L"体积云", value, pressed, 1);
}

// 设置界面的单个按钮：圆角半透明底 + 标签/现值两行；返回按钮用特殊配色与单行大字。
// 设置界面叠加在天空上，用略实的底色保证文字可读。
static void ll_draw_setting_button(Nano_GFX *gfx, const LL_Geom *g,
                                   int32_t x, int32_t y, int32_t w, int32_t h,
                                   const UiLinglongSettingCell *cell, int32_t pressed) {
    // 与两行控制按钮同一半透明底色（两行文字需要比单行视角按钮更实一点）
    Ui_RGB normal = {LL_COLOR_BG_R, LL_COLOR_BG_G, LL_COLOR_BG_B};
    Ui_RGB press = {LL_COLOR_PRESS_R, LL_COLOR_PRESS_G, LL_COLOR_PRESS_B};
    uint8_t alpha_normal = LL_ALPHA_OPTION;
    uint8_t alpha_pressed = 210;

    if (cell->is_special) {
        // “返回”特殊样式：红色系，略实以保证亮天空上仍明显
        normal = (Ui_RGB){150, 60, 50};
        press = (Ui_RGB){200, 100, 80};
        alpha_normal = 230;
    }
    else if (cell->label == NULL) {
        // 无功能备用按钮：更透、无文字，只保留 5x4 网格的占位感
        alpha_normal = 100;
    }

    Ui_Button b;
    ui_button_init(&b, 0, x, y, w, h);
    b.style = UI_BTN_STYLE_ROUNDED;
    b.radius = (int16_t)g->radius;
    b.flags = UI_BTN_FLAG_DRAW_BG;
    b.font_id = cell->is_special ? g->font_large : g->font_body;
    b.value_font_id = g->font_body;
    b.press_text_dy = (int8_t)g->press_dy;
    b.content_draw = ll_cell_content;
    ui_button_set_text(&b, cell->label, cell->value);

    LL_Cell_Content content;
    content.lr = LL_COLOR_TEXT_R;
    content.lg = LL_COLOR_TEXT_G;
    content.lb = LL_COLOR_TEXT_B;
    content.vr = cell->value_r;
    content.vg = cell->value_g;
    content.vb = cell->value_b;
    content.label_alpha = 255;
    content.value_alpha = 255;
    content.label_dy = cell->is_special ? 0 : (int16_t)(-g->set_line_dy);
    content.value_dy = cell->is_special ? 0 : (int16_t)(g->set_line_dy);
    content.has_value = (!cell->is_special && cell->value != NULL) ? 1 : 0;
    b.content_user = &content;

    Ui_Button_Theme t;
    ll_cell_theme(&t, normal, press, alpha_normal, alpha_pressed);
    ui_button_draw(gfx, &b, &t, pressed ? UI_BTN_VIS_PRESSED : UI_BTN_VIS_NORMAL);
}

void ui_linglong_ctrl_draw_settings(Nano_GFX *gfx, const UiLinglongSettingCell *cells) {
    LL_Geom g;
    ll_geom_draw(&g, gfx);

    // 标题：左上角、第一行按钮上方；黑色阴影保证亮天空上仍可读
    gfx_font_draw_text(gfx, g.font_title, (wchar_t *)L"玲珑天象仪设置",
        g.set_title_x + 1, g.set_title_y + 1, 0, 0, 0, 220);
    gfx_font_draw_text(gfx, g.font_title, (wchar_t *)L"玲珑天象仪设置",
        g.set_title_x, g.set_title_y, 240, 240, 240, 255);

    for (int32_t r = 0; r < LL_SET_ROWS; r++) {
        for (int32_t c = 0; c < LL_SET_COLS; c++) {
            int32_t idx = r * LL_SET_COLS + c;
            int32_t x = g.set_x0 + c * (g.set_btn_w + g.set_gap);
            int32_t y = g.set_y0 + r * (g.set_btn_h + g.set_gap);
            ll_draw_setting_button(gfx, &g, x, y, g.set_btn_w, g.set_btn_h,
                &cells[idx], s_setting_pressed == idx);
        }
    }
}

int32_t ui_linglong_ctrl_roam_held(int32_t is_touching, int32_t x, int32_t y) {
    if (!s_controls_visible || !s_roam_enable || !is_touching) return 0;
    LL_Geom g;
    ll_geom(&g);
    int32_t mask = 0;
    for (int32_t i = 0; i < LL_ROAM_COUNT; i++) {
        int32_t bx = g.time_margin + i * (g.roam_btn_w + g.time_gap);
        if (ll_rect_hit(&g, bx, g.time_y, g.roam_btn_w, g.time_btn_h, x, y)) {
            mask |= S_ROAM_BIT[i];
        }
    }
    return mask;
}

void ui_linglong_ctrl_draw(Nano_GFX *gfx, const UiLinglongCtrlState *st) {
    LL_Geom g;
    ll_geom_draw(&g, gfx);

    s_roam_enable = st->roam_enable;
    s_roam_speed_level = st->roam_speed_level;
    ll_draw_top(gfx, &g);
    if (s_roam_enable) ll_draw_roam(gfx, &g, st->roam_speed_level);
    else ll_draw_time(gfx, &g, st->running_state, st->speed);
    ll_draw_view(gfx, &g);
    ll_draw_control_options(gfx, &g, st);
    ll_draw_cloud_button(gfx, &g, st);
}
