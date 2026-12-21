// ui_main_menu.c —— 主菜单（STATE_MAIN_MENU）：表驱动的应用宫格
//
// 本模块从 ui_app.c 剥离而来（2026-11-28）：条目表、几何/配色、绘制（左侧 3 列滚动区 +
// 右侧 1 列固定区）、触屏与键盘交互、以及每个入口的点击行为（menu_act_*）全部集中在这里。
//
// 表驱动：每个入口只有三件事——**标题、图标路径、点击行为**——一律由表给出，绘制与点按
// 分发都只认表：
//   · 内置应用 → 静态表 s_app_menu_builtin_items[]（加一行即新增入口；个别入口可用
//     s_app_menu_hidden_actions[] 只屏蔽"上不上菜单"，点击行为与状态机保留）；
//   · 灵机 App → 进入菜单时扫描 app/ 目录（ui_scheme_app 的 catalog），标题取源码元数据
//     ;@title=，图标默认 icon/default.png（icon/<id>.png 存在则用它），点击行为 = 启动该 App。
//   两者在 s_menu_items[] 里拼成同一张运行时表（行优先排布）。
//
// 后台运行角标：灵机 App 有存活实例（(App.hide) / 退出确认框「后台」/ 留在后台冻结）时
// 图标右上角带绿色角标，点它即恢复同一实例。
//
// 交互（全部触屏自绘控件；实体键盘仅作兜底）：
//   · 左侧滚动区：上下拖动按像素跟手 + 松手惯性；短点按执行条目；左缘竖条是滚动进度条；
//   · 右侧固定区：返回 / 设置 / 自述 / 关机（仅短点按）；
//   · 键盘：数字键 1-9 = 表前 9 项；Esc/Shift/Ctrl/Enter = 返回/设置/自述/关机；上/下整行滚动。
//
// 与其它模块的边界：本模块只做"菜单这一页"；二级菜单（小游戏 STATE_GAME_MENU）仍在
// ui_app.c（init_game_menu / game_menu_item_action），入口动作 menu_act_game 调它。
// ===============================================================================

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "ui_main_menu.h"

#include "graphics.h"
#include "hal_key.h"
#include "platform.h"
#include "ui.h"
#include "ui_color.h"        // UI_COLOR_LIGHT/DARK：主题分支
#include "ui_dict.h"         // ui_dict_enter：词典入口动作
#include "ui_ebook.h"        // ui_ebook_menu_init：电子书入口动作
#include "ui_icon.h"
#include "ui_llm.h"          // init_model_menu：鹦鹉笼入口的动作
#include "font_scale.h"       // font_scale_px：相对布局的字号基准 a
#include "ui_musicbox.h"     // ui_musicbox_menu_init：音乐盒入口动作
#include "ui_ofdm.h"         // ui_ofdm_menu_init：寻呼机入口动作
#include "ui_scheme_app.h"   // 灵机 App 目录扫描 / 启动 / 在途触摸余波抑制
#include "ui_main_menu_model.h" // 分组布局模型（持久化/变更）
#include <wchar.h>
#include <stdlib.h>

// ===============================================================================
// 主菜单：**表驱动**的应用宫格（左侧滚动区 + 右侧固定区）
//
// 布局（几何基准沿用十六宫格：单格宽度 = 屏宽/4，与旧宫格单格同宽）：
//   +---------------------------+---------+
//   | 番茄表 | 鹦鹉笼 | 玲珑仪  |  返回   |  <- 左侧滚动区：3 列 x 一屏 4 行，按条目表
//   | 电子书 | 小游戏 | 寻呼机  |  设置   |     顺序**从左到右、从上到下**依次填格；
//   | 控制台 | 时光集 | BadApple |  自述  |     内容超过一屏可拖动/惯性滚动
//   | …      |        |         |  关机   |  <- 右侧固定区：1 列 x 4 行（静态）
//   +---------------------------+---------+     单格 = 屏宽/4 x 屏高/4
// 单格内的图标/文字改用**相对布局**：以文字字号 a（名义 px）为基准，图标 3a x 3a、
// 圆角 a/4，图标下方留 a/6 间距，再排文字行（行框顶按规格）；图标与文字水平居中，
// 整块版心在按钮内水平/垂直居中。行框底部预留空白会让 CJK 文字视觉偏上，因此整块
// 版心再向下平移“行框底边到文字墨迹底边距离”的一半（方案 A）。字号变化时自动跟随。
//
// 表驱动（2026-11）：每个图标的属性只有三个——**标题、图标路径、点击行为**——
// 一律由表给出，绘制与点按分发都只认表，不再有「画一份、点一份」的重复分支：
//   · 内置应用 → 静态表 s_app_menu_builtin_items[]（C 侧，表里加一行即新增入口；
//     个别入口可用 s_app_menu_hidden_actions[] **屏蔽**——只不上菜单，实现与点击行为
//     都保留，当前屏蔽了与灵机 App 同名的 C 版「音乐盒」「词典」「沙漏番茄钟」，以及
//     已由灵机 App「电子鹦鹉」取代的 C 版「鹦鹉笼」与二级菜单「小游戏」）；
//   · 灵机 App → 进入菜单时扫描 app/ 目录，逐个读出源码头部元数据 ;@title= 当标题
//     （见 ui_scheme_app.h），图标默认 icon/default.png（若 icon/<id>.png 存在则用它），
//     点击行为 = 启动该 App。新增 App = 往 app/ 丢一个带元数据的 .scm，固件无需改动。
//   两者在 s_menu_items[] 里拼成同一张运行时表（行优先排布），容量
//   UI_APP_MENU_ITEM_MAX = 内置上限 + UI_SCHEME_APP_MAX。
//
// 后台运行：某个灵机 App 还有活着的实例（被 (App.hide)、退出确认框的「后台」或
// "回主菜单"留在后台冻结）时，它的图标右上角带**绿色运行角标**，点它即**恢复**
// 同一实例（解释器池与 App 内状态都还在），而不是冷启动。
//
// 交互：
//   - 左侧：触屏控件。上下拖动按像素跟手滚动，松手带惯性；短点按执行对应条目（分组 =
//           打开分组模态框，App = 原点击行为）；长按（≥550ms 且未拖动）打开动作面板。
//           滚动区左缘居中的竖条是滚动进度条（低饱和灰，提示本面板可滚动）。
//   - 右侧：静态按钮，仅响应短点按（返回/设置/自述/关机）。
//   - 分组模态框：3 列网格，内部可滚动；浏览态点 App 启动、点外部/关闭按钮返回；
//           编辑态（分组动作面板「管理应用」）左「添加」右「完成」，点 App 弹移出面板。
//   - 管理：新建分组 / 重命名（复用文本输入控件）/ 添加未归组 App / 移出 / 解散
//           （确认后成员回主菜单）；布局模型无嵌套（成员只允许 App 引用）。
//   - 键盘：数字键 1-9 = 顶层前 9 格；Esc/Shift/Ctrl/Enter = 返回/设置/自述/关机；
//           上/下键整行滚动；模态框内 Esc 关闭、数字键选行/启动、上下键滚动。
//           触屏不派生任何键码（全屏宫格软键已整体退场，见 get_input_event）。
// ===============================================================================

#define UI_APP_MENU_SCROLL_COLS  (3) // 左侧滚动区列数（＝旧宫格的左 3 列）
#define UI_APP_MENU_VISIBLE_ROWS (4) // 左侧滚动区一屏可见行数（3 列 x 4 行 = 12 格恰好一屏）
#define UI_APP_MENU_FIXED_NUM    (4) // 右侧固定区按钮数（返回/设置/自述/关机）

// 条目表容量：内置表上限 + 灵机 App 扫描上限（见 ui_scheme_app.h 的 UI_SCHEME_APP_MAX）
#define UI_APP_MENU_BUILTIN_MAX   (16)
#define UI_APP_MENU_ITEM_MAX      (UI_APP_MENU_BUILTIN_MAX + UI_SCHEME_APP_MAX)
#define UI_APP_MENU_ICON_PATH_MAX (64)
// 默认图标（条目 icon_path 为空串时使用）
#define UI_APP_MENU_DEFAULT_ICON  PLATFORM_ROOT_DIR "/icon/default.png"

// 触屏：拖动判定阈值（累计纵向位移超过该值即认定为本序列是拖动而非点按）
#define UI_APP_MENU_DRAG_THRESHOLD (12)
// 触屏：惯性滚动减速度（px/s^2，与菜单控件一致）与启动/限速阈值
#define UI_APP_MENU_FLING_DECEL    (2000.0f)
#define UI_APP_MENU_FLING_VMAX     (4000.0f)
#define UI_APP_MENU_FLING_VMIN     (50.0f)

// 长按（打开动作面板）：按住达到阈值且未构成拖动，UP 沿结算（避免面板在手指下误触）
#define UI_APP_MENU_LONGPRESS_MS   (550)
// 长按菜单弹出后仍在按住：继续移动超过阈值则从“菜单”切换为“拖动排序”模式。
// 阈值按逻辑分辨率等比计算（320x240 基准 24px，其余档按 min(W/320,H/240) 缩放）。
#define UI_APP_MENU_DRAG_PROMOTE_BASE (24)

// 滚动进度条：贴在滚动区左缘的 2px 宽竖条，总高 = 屏高/8 且垂直居中（不抢眼，只作「可滚动」
// 的提示）。配色为低饱和灰（亮/暗各一套），不跟随菜单/文本框的蓝系滚动条。
// 水平位置保持旧观感：暗色占 x=2,3，亮色因避开黑色屏框而整体左移 1px 占 x=1,2。
#define UI_APP_MENU_SB_X          (0)
#define UI_APP_MENU_SB_W          (2)
#define UI_APP_MENU_SB_TRACK_DIV  (8) // 滚动条总高 = 屏高 / 该值

// -------------------------------------------------------------------------------
// 条目表：{标题, 图标路径, 点击行为}
// -------------------------------------------------------------------------------
// 点击行为签名：返回切换后的状态（= STATE_MAIN_MENU 表示“不切换/留在本菜单”）。
typedef struct Ui_App_Menu_Item Ui_App_Menu_Item;
typedef int32_t (*Ui_App_Menu_Action)(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item);

struct Ui_App_Menu_Item {
    const wchar_t     *title;                     // 标题（NULL = 空位，只铺底色）
    char               icon_path[UI_APP_MENU_ICON_PATH_MAX]; // 图标路径（空串 = UI_APP_MENU_DEFAULT_ICON）
    Ui_App_Menu_Action action;                    // 点击行为（NULL = 无动作）
    int32_t            app_index;                 // 灵机 App 在扫描表中的下标（-1 = 非灵机 App）
    int32_t            running;                   // 1 = 有存活实例（前台/后台），画运行角标
    char               ref[UI_MENU_REF_MAX];      // 稳定引用 "b:<id>" / "s:<id>"（分组配置用）
};

// 内置条目表是**静态常量**（不占运行时缓冲），故用同形但 icon_path 为指针的窄结构
typedef struct {
    const wchar_t     *title;
    const char        *icon_path;
    Ui_App_Menu_Action action;
    const char        *id;                        // 稳定 ASCII id（分组配置引用 b:<id>，务必勿改）
} Ui_App_Menu_Builtin_Item;

// ---------------- 点击行为实现 ----------------
// 图标按相对布局缩放绘制（3a x 3a、圆角 a/4，见 ui_icon_draw_centered_scaled_clip），
// 首次读取解码后常驻缓存。

// 番茄表（电子沙漏）
static int32_t menu_act_flip(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)ke; (void)gs; (void)item;
    return STATE_FLIP;
}

// 鹦鹉笼（模型菜单）
static int32_t menu_act_model(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)item;
    init_model_menu(ke, gs);
    return STATE_MODEL_MENU;
}

// 玲珑仪
static int32_t menu_act_linglong(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)ke; (void)gs; (void)item;
    return STATE_LINGLONG;
}

// 电子书（文件列表菜单）
static int32_t menu_act_ebook(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)item;
    ui_ebook_menu_init(ke, gs);
    return STATE_EBOOK;
}

// 音乐盒（曲目列表菜单）
static int32_t menu_act_musicbox(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)item;
    ui_musicbox_menu_init(ke, gs);
    return STATE_MUSICBOX_MENU;
}

// 小游戏（二级菜单）
static int32_t menu_act_game(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)item;
    init_game_menu(ke, gs);
    return STATE_GAME_MENU;
}

// 寻呼机（OFDM 收发）
static int32_t menu_act_ofdm(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)item;
    ui_ofdm_menu_init(ke, gs);
    return STATE_OFDM_MENU;
}

// 词典：索引就绪（缺失/失效则带进度构建）后进入查询状态；失败则停留在主菜单
// （错误画面已显示，停留片刻后重绘本菜单）
static int32_t menu_act_dict(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)item;
    if (ui_dict_enter(ke, gs) == 0) {
        return STATE_DICT_QUERY;
    }
    sleep_in_ms(1500);
    ui_main_menu_draw(ke, gs, 1);
    return STATE_MAIN_MENU;
}

// 控制台（Animac Scheme 解释器）
static int32_t menu_act_animac(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)ke; (void)gs; (void)item;
    return STATE_ANIMAC_INIT;
}

// 灵机 App：启动（已有后台实例则恢复）—— 行为完全由表项里的 app_index 决定
static int32_t menu_act_scheme_app(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)ke; (void)gs;
    return ui_scheme_app_catalog_enter(item->app_index);
}

// 右侧固定区：返回 / 设置 / 自述 / 关机
static int32_t menu_act_back(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)ke; (void)gs; (void)item;
    return STATE_SPLASH_SCREEN;
}

static int32_t menu_act_settings(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)ke; (void)gs; (void)item;
    return STATE_SETTING_MENU;
}

static int32_t menu_act_readme(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)ke; (void)gs; (void)item;
    return STATE_README;
}

static int32_t menu_act_poweroff(Key_Event *ke, Global_State *gs, const Ui_App_Menu_Item *item) {
    (void)ke; (void)gs; (void)item;
    return STATE_SHUTDOWN;
}

// -------------------------------------------------------------------------------
// 内置条目表（左侧滚动区）。顺序即宫格填充顺序（从左到右、从上到下）。
// 灵机 App 的图标接在这张表后面，由 menu_table_build() 拼上。
//
// 注意：表里可以保留“已屏蔽”的入口——哪些行不上主菜单由 s_app_menu_hidden_actions[]
// 决定（见下方），这样点击行为与表项都还在，恢复时删一行屏蔽记录即可。
// -------------------------------------------------------------------------------
static const Ui_App_Menu_Builtin_Item s_app_menu_builtin_items[] = {
    { L"沙漏番茄钟", PLATFORM_ROOT_DIR "/icon/fanqie.png",   menu_act_flip,     "flip"     },  // 已屏蔽（见下）
    { L"鹦鹉笼", PLATFORM_ROOT_DIR "/icon/nano.png",      menu_act_model,    "model"    },  // 已屏蔽（见下）
    { L"玲珑天象仪", PLATFORM_ROOT_DIR "/icon/linglong.png",  menu_act_linglong, "linglong" },
    { L"电子书", PLATFORM_ROOT_DIR "/icon/ebook.png",     menu_act_ebook,    "ebook"    },
    { L"音乐盒", PLATFORM_ROOT_DIR "/icon/music.png",     menu_act_musicbox, "musicbox" },  // 已屏蔽（见下）
    { L"小游戏", PLATFORM_ROOT_DIR "/icon/game.png",      menu_act_game,     "game"     },  // 已屏蔽（见下）
    { L"声波短消息", PLATFORM_ROOT_DIR "/icon/ptt.png",       menu_act_ofdm,     "ofdm"     },
    { L"词典",   PLATFORM_ROOT_DIR "/icon/dict.png",      menu_act_dict,     "dict"     },  // 已屏蔽（见下）
    { L"灵机控制台", PLATFORM_ROOT_DIR "/icon/animac.png",    menu_act_animac,   "animac"   },
};
#define UI_APP_MENU_BUILTIN_NUM ((int32_t)(sizeof(s_app_menu_builtin_items) / sizeof(s_app_menu_builtin_items[0])))

// 主菜单里**屏蔽**的内置入口（2026-11）：只不摆进格子，功能实现一律保留。
//   · 「音乐盒」—— 灵机 App 版（app/musicbox.scm，图标沿用 icon/music.png）已经在同一张
//     表里，两个同名格子并存会分不清；
//   · 「词典」  —— 同理，app/dict.scm 是灵机 App 版；
//   · 「鹦鹉笼」—— 灵机 App 版「电子鹦鹉」（app/nanochat.scm）已在同一张表里，
//     且沿用同一图标 icon/nano.png（见下方 s_scheme_app_icon_override），两个同名
//     格子并存会分不清；
//   · 「小游戏」—— 二级菜单里的 C 版游戏入口（黄金矿工/遗传算法/水波/水池）退场，
//     游戏类 App 统一由主菜单的灵机 App 入口直达；
//   · 「沙漏番茄钟」—— 灵机 App 版「电子沙漏」（app/hourglass.scm）已在同一张表里，
//     且沿用同一图标 icon/fanqie.png（见下方 s_scheme_app_icon_override），只保留
//     Scheme 版入口。
// 屏蔽的只是**菜单入口**：点击行为（menu_act_musicbox / menu_act_dict /
// menu_act_model / menu_act_game / menu_act_flip）、状态机（STATE_MUSICBOX_MENU /
// STATE_DICT_QUERY / STATE_MODEL_MENU / STATE_GAME_MENU / STATE_FLIP）与 C 侧实现全在，
// 随时可恢复——删掉对应那一行即可。
static const Ui_App_Menu_Action s_app_menu_hidden_actions[] = {
    menu_act_musicbox,
    menu_act_dict,
    menu_act_model,
    menu_act_game,
    menu_act_flip,
};

static int32_t menu_builtin_hidden(Ui_App_Menu_Action action) {
    for (int32_t i = 0; i < (int32_t)(sizeof(s_app_menu_hidden_actions) / sizeof(s_app_menu_hidden_actions[0])); i++) {
        if (s_app_menu_hidden_actions[i] == action) {
            return 1;
        }
    }
    return 0;
}

// 右侧固定区条目（自上而下，各占屏高/4）
static const Ui_App_Menu_Builtin_Item s_app_menu_fixed_items[UI_APP_MENU_FIXED_NUM] = {
    { L"返回", PLATFORM_ROOT_DIR "/icon/home.png",     menu_act_back,     NULL },
    { L"设置", PLATFORM_ROOT_DIR "/icon/settings.png", menu_act_settings, NULL },
    { L"自述", PLATFORM_ROOT_DIR "/icon/readme.png",   menu_act_readme,   NULL },
    { L"关机", PLATFORM_ROOT_DIR "/icon/poweroff.png", menu_act_poweroff, NULL },
};

// 运行时条目表（内置项 + 灵机 App 项；进入菜单时重建，一次性分配后常驻）
static Ui_App_Menu_Item *s_menu_items = NULL;
static int32_t s_menu_item_num = 0;

// -------------------------------------------------------------------------------
// 分组布局运行时视图（由 s_menu_layout + 当前存活 App 目录归并而来）
// -------------------------------------------------------------------------------
typedef struct Ui_Menu_Group_View {
    char    gid[UI_MENU_GID_MAX];
    wchar_t name[UI_MENU_GROUP_NAME_MAX + 1];
    int32_t item_index[UI_MENU_GROUP_MEMBER_MAX]; // 对应 s_menu_items[] 下标（仅存活成员）
    int32_t item_count;      // 当前存活成员数（绘制/模态框）
    int32_t stored_count;    // 配置里的成员引用数（含休眠；用于空态判断）
    int32_t running;         // 1 = 任一存活成员有后台实例
} Ui_Menu_Group_View;

typedef struct Ui_Menu_Top_View {
    int32_t kind;            // UI_MENU_TOP_APP / UI_MENU_TOP_GROUP
    int32_t index;           // APP: s_menu_items 下标；GROUP: s_menu_group_views 下标
} Ui_Menu_Top_View;

static Ui_Menu_Layout s_menu_layout;                    // 持久化模型（静态，避免大栈帧）
static Ui_Menu_Top_View s_menu_top[UI_MENU_TOP_MAX];    // 顶层格子（App 与分组混排）
static int32_t s_menu_top_num = 0;
static Ui_Menu_Group_View s_menu_group_views[UI_MENU_GROUP_MAX];
static int32_t s_menu_group_view_num = 0;

typedef struct Ui_App_Menu_Geometry {
    int32_t cell_w;        // 单格宽度（屏宽/4，与旧宫格单格同宽）
    int32_t scroll_cell_h; // 滚动区单格高度（屏高/4，与旧宫格单格同高）
    int32_t fixed_cell_h;  // 固定区单格高度（屏高/4，与旧宫格第 4 列一致）
    int32_t scroll_x0, scroll_y0, scroll_w, scroll_h; // 滚动区视口
    int32_t fixed_x0, fixed_y0, fixed_w, fixed_h;     // 固定区
    int32_t content_h;     // 滚动内容总高度
    int32_t content_rows;  // 滚动内容总行数（含末行空位所在的整行）
    int32_t max_scroll_px; // 最大滚动位置（0 = 内容不足一屏，不可滚）
    int32_t item_num;      // 滚动区条目数

    // 单格内容的相对布局基准（见文件头）：a = 文字字号（名义 px）
    int32_t font_px;       // a
    int32_t icon_px;       // 3a（图标高宽）
    int32_t gap_px;        // a/6（图标与文字间距）
    int32_t corner_px;     // a/4（图标圆角半径 / 运行角标内缩）
    int32_t line_h;        // 文字行框高度（随字体，绘制文字仍用它）
    int32_t text_ink_bottom; // 文字墨迹底边（相对行框顶，方案 A 的光学补偿基准）
    int32_t cell_content_h; // 版心高度 = 3a + a/6 + 行高
} Ui_App_Menu_Geometry;

// 方案 A：行框高度由字体字符集的最大升部/降部决定（含拉丁字母重音与降部），
// 普通 CJK 文字的墨迹通常到不了行框底部。取几个常用 CJK 字的最大“基线以下墨迹
// 深度”，得到相对行框顶的墨迹底边，供绘制时把整块版心向下做半空白补偿。
// 字体/字号变化时自动重算，无结果时回落到行框高度。
static int32_t menu_text_ink_bottom(int32_t line_h) {
    static const wchar_t sample[] = L"国永沙漏番茄钟书设机";
    int32_t baseline = gfx_font_baseline(GFX_FONT_MEDIUM);
    int32_t bottom = baseline;
    int32_t n = (int32_t)(sizeof(sample) / sizeof(sample[0])) - 1;
    for (int32_t i = 0; i < n; i++) {
        float adv = 0.0f, asc = 0.0f, desc = 0.0f, w = 0.0f, lsb = 0.0f;
        if (gfx_font_glyph_metrics(GFX_FONT_MEDIUM, (uint32_t)sample[i],
                &adv, &asc, &desc, &w, &lsb)) {
            int32_t b = baseline + (int32_t)ceilf(desc);
            if (b > bottom) bottom = b;
        }
    }
    if (bottom < 0) bottom = 0;
    if (bottom > line_h) bottom = line_h;
    return bottom;
}

static void menu_geometry(Nano_GFX *gfx, Ui_App_Menu_Geometry *g) {
    g->item_num = s_menu_top_num;    // 顶层格子数（普通 App + 分组混排）
    g->cell_w        = (int32_t)gfx->width / (UI_APP_MENU_SCROLL_COLS + 1); // 屏宽/4
    g->scroll_cell_h = (int32_t)gfx->height / UI_APP_MENU_VISIBLE_ROWS;     // 屏高/4
    g->fixed_cell_h  = (int32_t)gfx->height / UI_APP_MENU_FIXED_NUM;        // 屏高/4

    g->scroll_x0 = 0;
    g->scroll_y0 = 0;
    g->scroll_w  = g->cell_w * UI_APP_MENU_SCROLL_COLS;
    g->scroll_h  = (int32_t)gfx->height;

    g->fixed_x0 = g->scroll_w;
    g->fixed_y0 = 0;
    g->fixed_w  = (int32_t)gfx->width - g->scroll_w;
    g->fixed_h  = (int32_t)gfx->height;

    int32_t content_rows = (g->item_num + UI_APP_MENU_SCROLL_COLS - 1) / UI_APP_MENU_SCROLL_COLS;
    g->content_rows = content_rows;
    g->content_h = content_rows * g->scroll_cell_h;
    g->max_scroll_px = g->content_h - g->scroll_h;
    if (g->max_scroll_px < 0) {
        g->max_scroll_px = 0;
    }

    // 相对布局：a = 当前文字字号（GFX_FONT_MEDIUM 的物理 px），图标/间距/版心全部由 a 推导
    g->font_px  = font_scale_px(FONT_ROLE_MEDIUM);
    if (g->font_px < 1) g->font_px = 12;              // 防御：字体系统未就绪时按 12px
    g->icon_px  = 3 * g->font_px;                     // 图标高宽相等 = 3a
    g->gap_px   = g->font_px / 6;                     // 图文间距 = a/6
    g->corner_px = g->font_px / 4;                    // 图标圆角 = a/4
    g->line_h   = gfx_font_line_height(GFX_FONT_MEDIUM);
    if (g->line_h < 1) g->line_h = g->font_px;        // 防御：行高至少一个字身
    g->text_ink_bottom = menu_text_ink_bottom(g->line_h); // 方案 A 的墨迹底边
    g->cell_content_h = g->icon_px + g->gap_px + g->line_h; // 版心高 = 图标 + 间距 + 行高
}

typedef struct Ui_App_Menu_Palette {
    uint8_t fixed_bg_r, fixed_bg_g, fixed_bg_b;   // 固定区按钮底色
    uint8_t scroll_bg_r, scroll_bg_g, scroll_bg_b; // 滚动区按钮底色（与固定区不同色）
    uint8_t text_r, text_g, text_b;               // 按钮文字色（两侧一致）
} Ui_App_Menu_Palette;

static void menu_palette(Global_State *global_state, Ui_App_Menu_Palette *p) {
    if (global_state->ui_color_style == UI_COLOR_LIGHT) {
        // 亮色：固定区纯白；滚动区提亮为很淡的蓝灰（比纯白略沉一点，不形成深色块）
        p->fixed_bg_r = 0xff; p->fixed_bg_g = 0xff; p->fixed_bg_b = 0xff;
        p->scroll_bg_r = 0xf1; p->scroll_bg_g = 0xf5; p->scroll_bg_b = 0xfb;
        p->text_r = 0x66; p->text_g = 0x66; p->text_b = 0x66;
    }
    else {
        // 暗色：右固定区比左滚动区亮一档（仍为同系蓝灰），既保留“右侧固定”的暗示，也不与左区割裂
        p->fixed_bg_r = 34; p->fixed_bg_g = 42; p->fixed_bg_b = 58;
        p->scroll_bg_r = 16; p->scroll_bg_g = 22; p->scroll_bg_b = 36;
        p->text_r = 0xcc; p->text_g = 0xcc; p->text_b = 0xcc;
    }
}

// 滚动/惯性状态（本控件为全局唯一实例，静态持有）
typedef struct Ui_App_Menu_Scroll {
    int32_t scroll_px;   // 逻辑滚动位置（0..max_scroll_px）
    // 触摸序列跟踪
    int32_t touch_active;
    int32_t touch_is_dragging;
    int32_t touch_start_x;
    int32_t touch_start_y;
    int32_t touch_anchor_scroll_px; // 按下时的滚动位置（拖动锚点）
    // 拖动速度采样（松手惯性初速度估算）
    int32_t  touch_track_scroll;
    uint64_t touch_track_ts;
    float    touch_track_vel;
    // 松手惯性滚动
    float    fling_velocity;
    float    fling_scroll_px;
    uint64_t fling_last_timestamp;
} Ui_App_Menu_Scroll;

static Ui_App_Menu_Scroll s_app_menu_scroll;

// -------------------------------------------------------------------------------
// 条目表构建（进入主菜单时调用）
// -------------------------------------------------------------------------------
// 灵机 App 专属图标：默认约定是 icon/<id>.png（存在则自动使用）。个别 App 想沿用已有
// 图标时在这里登记 id → 路径，免得为同一张图再存一份副本（图标缓存也少占一个槽）。
static const struct {
    const char *app_id;
    const char *icon_path;
} s_scheme_app_icon_override[] = {
    // 灵机版音乐盒（app/musicbox.scm）沿用 C 版音乐盒的图标
    { "musicbox", PLATFORM_ROOT_DIR "/icon/music.png" },
    // 灵机版「电子鹦鹉」（app/nanochat.scm）沿用原 C 版鹦鹉笼的图标
    { "nanochat", PLATFORM_ROOT_DIR "/icon/nano.png" },
    // 灵机版「贪吃蛇」（app/snake.scm）沿用已退场的 C 版「小游戏」入口图标
    { "snake", PLATFORM_ROOT_DIR "/icon/game.png" },
    // 灵机版「电子沙漏 / 沙漏番茄钟」（app/hourglass.scm）沿用 C 版同功能入口（沙漏番茄钟）的图标
    { "hourglass", PLATFORM_ROOT_DIR "/icon/fanqie.png" },
};

// 图标选择：① 覆盖表 → ② icon/<id>.png（存在则用）→ ③ 留空（绘制时取默认图标）。
// 只做一次存在性探测（open + close，不读内容）。
static void menu_pick_icon(Ui_App_Menu_Item *item, const char *app_id) {
    char path[UI_APP_MENU_ICON_PATH_MAX];
    item->icon_path[0] = '\0';
    if (app_id == NULL || app_id[0] == '\0') {
        return;
    }
    for (int32_t i = 0; i < (int32_t)(sizeof(s_scheme_app_icon_override) / sizeof(s_scheme_app_icon_override[0])); i++) {
        if (strcmp(s_scheme_app_icon_override[i].app_id, app_id) == 0) {
            strncpy(item->icon_path, s_scheme_app_icon_override[i].icon_path, sizeof(item->icon_path) - 1);
            item->icon_path[sizeof(item->icon_path) - 1] = '\0';
            return;
        }
    }
    snprintf(path, sizeof(path), "%s/icon/%s.png", PLATFORM_ROOT_DIR, app_id);
    if (platform_file_open(path) == 0) {
        platform_file_close();
        strncpy(item->icon_path, path, sizeof(item->icon_path) - 1);
        item->icon_path[sizeof(item->icon_path) - 1] = '\0';
    }
}

// 重建条目表：内置项（静态表，顺序不变）+ 灵机 App（按 id 字典序，见 ui_scheme_app.c 的
// 扫描排序）。行优先填充由绘制侧负责，表自身就是“从左到右、从上到下”的顺序。
static void menu_table_build(void) {
    if (s_menu_items == NULL) {
        s_menu_items = (Ui_App_Menu_Item *)platform_calloc(UI_APP_MENU_ITEM_MAX, sizeof(Ui_App_Menu_Item));
        if (s_menu_items == NULL) {   // 防御（实际不可达）：空表，只剩固定区可用
            s_menu_item_num = 0;
            return;
        }
    }
    memset(s_menu_items, 0, sizeof(Ui_App_Menu_Item) * UI_APP_MENU_ITEM_MAX);

    int32_t n = 0;
    int32_t builtin_added = 0;
    for (int32_t i = 0; i < UI_APP_MENU_BUILTIN_NUM && n < UI_APP_MENU_ITEM_MAX; i++) {
        if (menu_builtin_hidden(s_app_menu_builtin_items[i].action)) {
            continue;   // 被屏蔽的内置入口（如 C 版「音乐盒」「词典」）：不上菜单，实现保留
        }
        Ui_App_Menu_Item *item = &s_menu_items[n++];
        item->title = s_app_menu_builtin_items[i].title;
        strncpy(item->icon_path, s_app_menu_builtin_items[i].icon_path, sizeof(item->icon_path) - 1);
        item->action = s_app_menu_builtin_items[i].action;
        item->app_index = -1;
        item->running = 0;
        if (s_app_menu_builtin_items[i].id != NULL) {
            snprintf(item->ref, sizeof(item->ref), "b:%s", s_app_menu_builtin_items[i].id);
        }
        builtin_added++;
    }

    // 灵机 App：重新扫描 app/（支持热插拔），标题取源码元数据 ;@title=。
    // 注意：标题指针指向扫描缓冲，下次 refresh 后失效——所以每次进菜单都整表重建。
    int32_t app_num = ui_scheme_app_catalog_refresh();
    for (int32_t i = 0; i < app_num && n < UI_APP_MENU_ITEM_MAX; i++) {
        Ui_App_Menu_Item *item = &s_menu_items[n++];
        item->title = ui_scheme_app_catalog_title(i);
        item->action = menu_act_scheme_app;
        item->app_index = i;
        item->running = ui_scheme_app_catalog_running(i);
        snprintf(item->ref, sizeof(item->ref), "s:%s", ui_scheme_app_catalog_id(i));
        menu_pick_icon(item, ui_scheme_app_catalog_id(i));
    }
    s_menu_item_num = n;
    printf("[main-menu] 条目表：内置 %d 项（屏蔽 %d 项）+ 灵机 App %d 项 = %d 项\n",
           builtin_added, (int)(UI_APP_MENU_BUILTIN_NUM - builtin_added), app_num, s_menu_item_num);
}

// -------------------------------------------------------------------------------
// 布局归并：模型里的引用 → 当前存活 App 的运行时视图
// -------------------------------------------------------------------------------
static int32_t menu_item_find_by_ref(const char *ref) {
    if (ref == NULL) return -1;
    for (int32_t i = 0; i < s_menu_item_num; i++) {
        if (strcmp(s_menu_items[i].ref, ref) == 0) return i;
    }
    return -1;
}

static int32_t menu_group_view_find(const char *gid) {
    if (gid == NULL) return -1;
    for (int32_t i = 0; i < s_menu_group_view_num; i++) {
        if (strcmp(s_menu_group_views[i].gid, gid) == 0) return i;
    }
    return -1;
}

// 重建 s_menu_top / s_menu_group_views。
//   1) 每个模型分组都生成视图（即使存活成员为 0：保留占位格，允许改名/解散）；
//   2) 组内成员按模型顺序解析为 App 下标；休眠引用跳过但 stored_count 保留；
//   3) 顶层按模型顺序解析（分组引用按 gid 映射）；配置里没有的存活 App 追加到末尾；
//   4) 模型为空（无配置）→ 全部 App 按原目录顺序平铺。
static void menu_layout_resolve(void) {
    uint8_t in_group[UI_APP_MENU_ITEM_MAX];
    uint8_t placed_app[UI_APP_MENU_ITEM_MAX];
    uint8_t group_emitted[UI_MENU_GROUP_MAX];
    memset(in_group, 0, sizeof(in_group));
    memset(placed_app, 0, sizeof(placed_app));
    memset(group_emitted, 0, sizeof(group_emitted));

    s_menu_group_view_num = 0;
    s_menu_top_num = 0;

    // 1) 分组视图
    for (int32_t gi = 0; gi < s_menu_layout.group_count && s_menu_group_view_num < UI_MENU_GROUP_MAX; gi++) {
        const Ui_Menu_Group *mg = &s_menu_layout.groups[gi];
        Ui_Menu_Group_View *v = &s_menu_group_views[s_menu_group_view_num++];
        memset(v, 0, sizeof(*v));
        strncpy(v->gid, mg->gid, sizeof(v->gid) - 1);
        wcsncpy(v->name, mg->name, UI_MENU_GROUP_NAME_MAX);
        v->name[UI_MENU_GROUP_NAME_MAX] = L'\0';
        v->stored_count = mg->member_count;
        for (int32_t mi = 0; mi < mg->member_count && v->item_count < UI_MENU_GROUP_MEMBER_MAX; mi++) {
            int32_t ii = menu_item_find_by_ref(mg->members[mi]);
            if (ii < 0) continue;                 // 休眠成员：保留配置，视图忽略
            if (in_group[ii]) continue;           // 防御：重复引用
            in_group[ii] = 1;
            v->item_index[v->item_count++] = ii;
            if (s_menu_items[ii].running) v->running = 1;
        }
    }

    // 2) 顶层：模型顺序
    for (int32_t ti = 0; ti < s_menu_layout.top_count && s_menu_top_num < UI_MENU_TOP_MAX; ti++) {
        const Ui_Menu_Top_Entry *e = &s_menu_layout.top[ti];
        if (e->kind == UI_MENU_TOP_GROUP) {
            int32_t vi = menu_group_view_find(e->ref);
            if (vi >= 0 && !group_emitted[vi]) {
                group_emitted[vi] = 1;
                if (s_menu_top_num < UI_MENU_TOP_MAX) {
                    s_menu_top[s_menu_top_num].kind = UI_MENU_TOP_GROUP;
                    s_menu_top[s_menu_top_num].index = vi;
                    s_menu_top_num++;
                }
            }
        }
        else {
            int32_t ii = menu_item_find_by_ref(e->ref);
            if (ii >= 0 && !in_group[ii] && !placed_app[ii]) {
                placed_app[ii] = 1;
                if (s_menu_top_num < UI_MENU_TOP_MAX) {
                    s_menu_top[s_menu_top_num].kind = UI_MENU_TOP_APP;
                    s_menu_top[s_menu_top_num].index = ii;
                    s_menu_top_num++;
                }
            }
        }
    }

    // 3) 防御：未出现在 top 的分组补到末尾
    for (int32_t vi = 0; vi < s_menu_group_view_num && s_menu_top_num < UI_MENU_TOP_MAX; vi++) {
        if (!group_emitted[vi]) {
            group_emitted[vi] = 1;
            s_menu_top[s_menu_top_num].kind = UI_MENU_TOP_GROUP;
            s_menu_top[s_menu_top_num].index = vi;
            s_menu_top_num++;
        }
    }

    // 4) 新装/新出现的 App：追加到顶层末尾（不改变已有分组）
    for (int32_t ii = 0; ii < s_menu_item_num && s_menu_top_num < UI_MENU_TOP_MAX; ii++) {
        if (in_group[ii] || placed_app[ii]) continue;
        placed_app[ii] = 1;
        s_menu_top[s_menu_top_num].kind = UI_MENU_TOP_APP;
        s_menu_top[s_menu_top_num].index = ii;
        s_menu_top_num++;
    }
}

// 首次修改布局前：把“默认扁平布局”物化为显式模型（保存完整顶层顺序）
static void menu_layout_materialize_default(void) {
    if (!ui_menu_layout_is_default(&s_menu_layout)) return;
    for (int32_t i = 0; i < s_menu_top_num; i++) {
        if (s_menu_top[i].kind == UI_MENU_TOP_APP) {
            int32_t ii = s_menu_top[i].index;
            if (ii >= 0 && ii < s_menu_item_num) {
                (void)ui_menu_layout_top_add_app(&s_menu_layout, s_menu_items[ii].ref);
            }
        }
    }
}

// 任何修改前：把当前运行时顶层层面的“未跟踪新 App”补进模型（默认扁平 / 热插拔新增 App）
static void menu_layout_ensure_explicit_top(void) {
    menu_layout_materialize_default();
    for (int32_t i = 0; i < s_menu_top_num; i++) {
        if (s_menu_top[i].kind != UI_MENU_TOP_APP) continue;
        int32_t ii = s_menu_top[i].index;
        if (ii < 0 || ii >= s_menu_item_num) continue;
        const char *ref = s_menu_items[ii].ref;
        if (ui_menu_layout_find_top_app(&s_menu_layout, ref) < 0
            && ui_menu_layout_group_of_app(&s_menu_layout, ref) < 0) {
            (void)ui_menu_layout_top_add_app(&s_menu_layout, ref);
        }
    }
}

static int32_t s_menu_layout_dirty = 0; // 1 = 本次保存失败，保留内存布局，不再从文件覆盖

// 布局变更后的统一收尾：保存 + 重建视图 + 夹住顶层滚动位置
static void menu_layout_changed(Global_State *global_state) {
    if (ui_menu_layout_save(&s_menu_layout) == 0) s_menu_layout_dirty = 0;
    else s_menu_layout_dirty = 1;
    menu_layout_resolve();
    Ui_App_Menu_Geometry g;
    menu_geometry(global_state->gfx, &g);
    if (s_app_menu_scroll.scroll_px > g.max_scroll_px) s_app_menu_scroll.scroll_px = g.max_scroll_px;
    if (s_app_menu_scroll.scroll_px < 0) s_app_menu_scroll.scroll_px = 0;
}

#if defined(NANO_PLATFORM_M5COREP4X)
// CoreP4X 的 app/ 扫描与图标探测会阻塞渲染任务；在阻塞前把顶部提示条推到屏上。
// 视觉：深海军蓝渐变 + 青色底边 + 左侧发光加载徽标 + 右侧“请稍候”，
// 不使用虚假百分比，仅表达“系统正在处理”。
static void menu_draw_loading_banner(Global_State *global_state) {
    Nano_GFX *gfx = global_state->gfx;
    if (gfx == NULL) return;

    const int32_t bar_h = 30;
    const int32_t bottom = bar_h - 1;

    // 深海军蓝纵向渐变：顶部更深，底部略亮，保证亮/暗主题下都有足够分离度。
    for (int32_t y = 0; y < bar_h; y++) {
        uint8_t r = (uint8_t)(10 + 12 * y / bottom);
        uint8_t g = (uint8_t)(18 + 32 * y / bottom);
        uint8_t b = (uint8_t)(32 + 48 * y / bottom);
        gfx_draw_line(gfx, 0, y, gfx->width - 1, y, r, g, b, 1);
    }

    // 底部 2px 强调线：暗青打底 + 高亮青色，形成清晰的“处理中”信号。
    gfx_draw_line(gfx, 0, bar_h - 2, gfx->width - 1, bar_h - 2, 21, 74, 108, 1);
    gfx_draw_line(gfx, 0, bottom, gfx->width - 1, bottom, 44, 183, 255, 1);

    // 左侧发光加载徽标：圆角蓝色块 + 三点省略号。
    gfx_fill_glow_anti_aliasing(gfx, 19.0f, 15.0f, 14.0f,
                                44, 183, 255, 0.35f, 4);
    gfx_draw_rounded_rectangle(gfx, 10, 6, 18, 18, 5, 5, 5, 5,
                               30, 111, 232, 1);
    gfx_fill_dot_anti_aliasing(gfx, 15.0f, 15.0f, 1.3f, 160, 210, 255, 1);
    gfx_fill_dot_anti_aliasing(gfx, 19.0f, 15.0f, 1.5f, 255, 255, 255, 1);
    gfx_fill_dot_anti_aliasing(gfx, 23.0f, 15.0f, 1.3f, 160, 210, 255, 1);

    // 主文案（16px 抗锯齿）与右侧辅助文案（12px 低饱和）。
    const int32_t sep_x = gfx->width - 62;
    const int32_t right_cx = gfx->width - 32;
    gfx_font_draw_text_centered(gfx, GFX_FONT_BOLD(GFX_FONT_ALPHA_16),
                                (wchar_t *)L"正在加载主菜单",
                                gfx->width / 2, 15,
                                245, 250, 255, 1);
    gfx_draw_line(gfx, sep_x, 7, sep_x, 22, 52, 85, 120, 1);
    gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_12,
                                (wchar_t *)L"请稍候",
                                right_cx, 15,
                                168, 199, 230, 1);

    gfx_refresh(gfx);
}
#endif

// 进入主菜单：重建条目表（含灵机 App 目录扫描与后台运行角标刷新）、加载分组布局，
// 关闭所有临时模态框/动作面板，复位触摸跟踪，并夹住滚动位置（**不强制回顶**）。
static void menu_overlay_reset_all(void); // 定义见下方模态框段

void ui_main_menu_entry(Global_State *global_state) {
#if defined(NANO_PLATFORM_M5COREP4X)
    // 先把提示条推到屏上，再开始阻塞扫描；后续菜单整屏重绘会覆盖它。
    menu_draw_loading_banner(global_state);
#endif

    menu_table_build();
    if (!s_menu_layout_dirty) {
        (void)ui_menu_layout_load(&s_menu_layout);
    }
    menu_layout_resolve();
    menu_overlay_reset_all();

    int32_t keep_scroll_px = s_app_menu_scroll.scroll_px;
    memset(&s_app_menu_scroll, 0, sizeof(s_app_menu_scroll));
    s_app_menu_scroll.scroll_px = keep_scroll_px;

    Ui_App_Menu_Geometry g;
    menu_geometry(global_state->gfx, &g);
    if (s_app_menu_scroll.scroll_px > g.max_scroll_px) {
        s_app_menu_scroll.scroll_px = g.max_scroll_px;
    }
    printf("[main-menu] 布局：顶层 %d 格（分组 %d 个），配置文件%s\n",
           (int)s_menu_top_num, (int)s_menu_group_view_num,
           ui_menu_layout_is_default(&s_menu_layout) ? "未创建（默认扁平）" : "已加载");
}

// 绘制单格（底色矩形 + 图标 + 文字 + 后台运行角标），单格内容按相对布局排版：
//   - 首列左缘、首行上缘各内缩 1px（旧宫格的 bx/by 规则，避免与屏幕边框粘连）；
//   - 版心 = [图标 3a 高] + [a/6 间距] + [文字行框高]，整块在按钮内水平/垂直居中；
//     随后整块向下平移“行框底边到文字墨迹底边距离”的一半（方案 A），抵消底部空白；
//   - 图标与文字各自水平居中于版心中线；版心宽 = max(3a, 文字宽)。
// icon_path 为 NULL/空串 = 默认图标 icon/default.png；text 为 NULL = 空位（只铺底色）。
// running = 1 时在图标右上角画一个绿色小圆点（“后台有这个 App 的活实例”）。
// icon_clip 为图标的裁剪矩形 {x, y, w, h}（滚动区传视口，防止半格图标画出界）。
static void ui_main_menu_draw_cell(
    Global_State *global_state, const Ui_App_Menu_Geometry *g,
    int32_t x0, int32_t y0, int32_t w, int32_t h,
    int32_t is_first_col, int32_t is_first_row,
    const wchar_t *text, const char *icon_path, int32_t running,
    uint8_t bg_r, uint8_t bg_g, uint8_t bg_b,
    uint8_t text_r, uint8_t text_g, uint8_t text_b,
    const int32_t *icon_clip
) {
    int32_t bx = (is_first_col) ? 1 : 0;
    int32_t by = (is_first_row) ? 1 : 0;
    gfx_draw_rectangle(global_state->gfx, x0 + bx, y0 + by, w - 1 - bx, h - 1 - by, bg_r, bg_g, bg_b, 1);

    // text == NULL：只铺底色（用于内容末行的空位，保持格子网格连续）
    if (text == NULL) {
        return;
    }

    if (icon_path == NULL || icon_path[0] == '\0') {
        icon_path = UI_APP_MENU_DEFAULT_ICON;
    }

    // 版心宽 = max(图标宽, 文字宽)；版心以按钮中心为中线左右居中
    int32_t text_w = gfx_font_measure_text(GFX_FONT_MEDIUM, (wchar_t *)text);
    int32_t content_w = (g->icon_px > text_w) ? g->icon_px : text_w;
    int32_t content_cx = x0 + (w - content_w) / 2 + content_w / 2;

    // 版心高 = 3a + a/6 + 行高；先几何居中，再按方案 A 向下补偿半个底部空白
    int32_t content_top = y0 + (h - g->cell_content_h) / 2
        + (g->line_h - g->text_ink_bottom) / 2;
    int32_t icon_cx = content_cx;
    int32_t icon_cy = content_top + g->icon_px / 2;
    int32_t text_cx = content_cx;
    int32_t text_cy = content_top + g->icon_px + g->gap_px + g->line_h / 2;

    // 图标：3a x 3a，四角圆角 a/4（带 PSRAM 缓存 + 预乘 alpha 缩放）
    ui_icon_draw_centered_scaled_clip(global_state->gfx, icon_path, icon_cx, icon_cy,
        g->icon_px, g->icon_px, g->corner_px, icon_clip);

    // 后台运行角标：图标右上角内侧的一个 7x5 绿点（内缩 a/4）。
    // 用 5 条横线拼出一个近似圆点（比实心方块不抢眼），配色跟亮/暗主题。
    if (running) {
        uint8_t dot_r = 0x3d, dot_g = 0xdc, dot_b = 0x6e;
        if (global_state->ui_color_style == UI_COLOR_LIGHT) {
            dot_r = 0x17; dot_g = 0x8f; dot_b = 0x3a;
        }
        int32_t dot_x = icon_cx + g->icon_px / 2 - g->corner_px;
        int32_t dot_y = icon_cy - g->icon_px / 2 + g->corner_px;
        for (int32_t dy = -2; dy <= 2; dy++) {
            int32_t half = (dy == 0) ? 3 : ((dy == -2 || dy == 2) ? 1 : 2);
            gfx_draw_line(global_state->gfx, dot_x - half, dot_y + dy, dot_x + half, dot_y + dy,
                dot_r, dot_g, dot_b, 1);
        }
    }

    // 文字：与图标同一条垂直中线；cy 为文字行框中心（行高由字体决定）
    gfx_font_draw_text_centered(global_state->gfx, GFX_FONT_MEDIUM, (wchar_t *)text,
        text_cx, text_cy, text_r, text_g, text_b, 1);
}

// 后台运行角标（App 格与分组格共用）：图标右上角内侧的 7x5 绿点（5 条横线近似圆点）
static void menu_draw_running_dot(Global_State *global_state, int32_t dot_x, int32_t dot_y) {
    uint8_t dot_r = 0x3d, dot_g = 0xdc, dot_b = 0x6e;
    if (global_state->ui_color_style == UI_COLOR_LIGHT) {
        dot_r = 0x17; dot_g = 0x8f; dot_b = 0x3a;
    }
    for (int32_t dy = -2; dy <= 2; dy++) {
        int32_t half = (dy == 0) ? 3 : ((dy == -2 || dy == 2) ? 1 : 2);
        gfx_draw_line(global_state->gfx, dot_x - half, dot_y + dy, dot_x + half, dot_y + dy,
            dot_r, dot_g, dot_b, 1);
    }
}

// 单行文本超宽截断为省略号（调用方提供缓冲；不修改源串）
static void menu_text_fit(uint32_t font_id, const wchar_t *src, wchar_t *out, int32_t out_cap, int32_t max_w) {
    if (out == NULL || out_cap <= 0) return;
    if (src == NULL) { out[0] = L'\0'; return; }
    wcsncpy(out, src, (size_t)out_cap - 1);
    out[out_cap - 1] = L'\0';
    if (max_w < 0 || gfx_font_measure_text(font_id, out) <= max_w) return;
    if (out_cap < 3) { out[0] = L'\0'; return; }
    int32_t len = (int32_t)wcslen(out);
    if (len > out_cap - 2) len = out_cap - 2;
    while (len > 0) {
        out[len] = L'…';
        out[len + 1] = L'\0';
        if (gfx_font_measure_text(font_id, out) <= max_w) return;
        len--;
    }
    out[0] = L'\0';
}

// 绘制分组格：与 App 格同一版心几何，图标区换成“文件夹底板 + 2x2 成员缩略图”。
//   成员数 >=2：2x2 缩略图（取前 4 个存活成员，保持组内顺序）；
//   成员数 =1：居中放大单图标（保留分组底板，仍可识别为分组）；
//   存活成员 =0：默认图标占位（配置里的休眠成员原样保留）；
//   存活成员 >4：右下角计数角标；任一成员运行中：右上角绿色运行角标。
static void ui_main_menu_draw_group_cell(
    Global_State *global_state, const Ui_App_Menu_Geometry *g,
    int32_t x0, int32_t y0, int32_t w, int32_t h,
    int32_t is_first_col, int32_t is_first_row,
    const Ui_Menu_Group_View *gv,
    uint8_t bg_r, uint8_t bg_g, uint8_t bg_b,
    uint8_t text_r, uint8_t text_g, uint8_t text_b,
    const int32_t *icon_clip
) {
    int32_t bx = (is_first_col) ? 1 : 0;
    int32_t by = (is_first_row) ? 1 : 0;
    gfx_draw_rectangle(global_state->gfx, x0 + bx, y0 + by, w - 1 - bx, h - 1 - by, bg_r, bg_g, bg_b, 1);
    if (gv == NULL) return;

    int32_t a = g->font_px;
    wchar_t label[64];
    menu_text_fit(GFX_FONT_MEDIUM, gv->name, label, (int32_t)(sizeof(label) / sizeof(label[0])), w - 2 * a / 3);
    int32_t text_w = gfx_font_measure_text(GFX_FONT_MEDIUM, label);
    int32_t content_w = (g->icon_px > text_w) ? g->icon_px : text_w;
    int32_t content_cx = x0 + (w - content_w) / 2 + content_w / 2;
    int32_t content_top = y0 + (h - g->cell_content_h) / 2
        + (g->line_h - g->text_ink_bottom) / 2;
    int32_t icon_cx = content_cx;
    int32_t icon_cy = content_top + g->icon_px / 2;
    int32_t text_cx = content_cx;
    int32_t text_cy = content_top + g->icon_px + g->gap_px + g->line_h / 2;

    // 分组底板：外圈 1px 描边 + 内层圆角填充（与主题一致的浅蓝灰/深蓝灰）
    uint8_t tile_r, tile_g, tile_b, border_r, border_g, border_b;
    if (global_state->ui_color_style == UI_COLOR_LIGHT) {
        tile_r = 0xe8; tile_g = 0xf0; tile_b = 0xfa;
        border_r = 0xb9; border_g = 0xcd; border_b = 0xe8;
    }
    else {
        tile_r = 0x22; tile_g = 0x2e; tile_b = 0x46;
        border_r = 0x3d; border_g = 0x52; border_b = 0x78;
    }
    int32_t tx = icon_cx - g->icon_px / 2;
    int32_t ty = icon_cy - g->icon_px / 2;
    int32_t r = g->corner_px;
    gfx_draw_rounded_rectangle(global_state->gfx, tx - 1, ty - 1, g->icon_px + 2, g->icon_px + 2,
        r + 1, r + 1, r + 1, r + 1, border_r, border_g, border_b, 1);
    gfx_draw_rounded_rectangle(global_state->gfx, tx, ty, g->icon_px, g->icon_px,
        r, r, r, r, tile_r, tile_g, tile_b, 1);

    // 缩略图 / 占位
    if (gv->item_count >= 2) {
        int32_t pad = a / 4;
        if (pad < 1) pad = 1;
        int32_t gap = a / 8;
        if (gap < 1) gap = 1;
        int32_t avail = g->icon_px - 2 * pad - gap;
        int32_t mini = avail / 2;
        if (mini < 4) mini = 4;
        int32_t mini_corner = a / 8;
        if (mini_corner < 1) mini_corner = 1;
        int32_t n = gv->item_count;
        if (n > 4) n = 4;
        for (int32_t i = 0; i < n; i++) {
            int32_t ii = gv->item_index[i];
            if (ii < 0 || ii >= s_menu_item_num) continue;
            const char *path = s_menu_items[ii].icon_path[0] ? s_menu_items[ii].icon_path : UI_APP_MENU_DEFAULT_ICON;
            int32_t col = i % 2, row = i / 2;
            int32_t mcx = tx + pad + col * (mini + gap) + mini / 2;
            int32_t mcy = ty + pad + row * (mini + gap) + mini / 2;
            ui_icon_draw_centered_scaled_clip(global_state->gfx, path, mcx, mcy,
                mini, mini, mini_corner, icon_clip);
        }
    }
    else {
        const char *path = UI_APP_MENU_DEFAULT_ICON;
        if (gv->item_count == 1) {
            int32_t ii = gv->item_index[0];
            if (ii >= 0 && ii < s_menu_item_num && s_menu_items[ii].icon_path[0]) {
                path = s_menu_items[ii].icon_path;
            }
        }
        int32_t big = (g->icon_px * 2) / 3;
        int32_t big_corner = a / 6;
        if (big_corner < 1) big_corner = 1;
        ui_icon_draw_centered_scaled_clip(global_state->gfx, path, icon_cx, icon_cy,
            big, big, big_corner, icon_clip);
    }

    // 计数角标（存活成员 >4 时）
    if (gv->item_count > 4) {
        wchar_t cnt[8];
        if (gv->item_count > 9) wcscpy(cnt, L"9+");
        else swprintf(cnt, sizeof(cnt) / sizeof(cnt[0]), L"%d", (int)gv->item_count);
        int32_t cw_px = gfx_font_measure_text(GFX_FONT_SMALL, cnt);
        int32_t line_h_s = gfx_font_line_height(GFX_FONT_SMALL);
        if (line_h_s < 8) line_h_s = 8;
        int32_t bh = line_h_s + 2;
        if (bh > g->icon_px / 2) bh = g->icon_px / 2;
        int32_t bw = cw_px + 4;
        int32_t bx0 = tx + g->icon_px - bw - 1;
        int32_t by0 = ty + g->icon_px - bh - 1;
        if (bx0 < tx) bx0 = tx;
        if (by0 < ty) by0 = ty;
        uint8_t badge_bg_r = 0x11, badge_bg_g = 0x55, badge_bg_b = 0xee;
        uint8_t badge_fg_r = 240, badge_fg_g = 240, badge_fg_b = 240;
        if (global_state->ui_color_style != UI_COLOR_LIGHT) {
            badge_bg_r = 0x34; badge_bg_g = 0x7a; badge_bg_b = 0xe4;
        }
        gfx_draw_rounded_rectangle(global_state->gfx, bx0, by0, bw, bh,
            bh / 2, bh / 2, bh / 2, bh / 2, badge_bg_r, badge_bg_g, badge_bg_b, 1);
        gfx_font_draw_text_centered(global_state->gfx, GFX_FONT_SMALL, cnt,
            bx0 + bw / 2, by0 + bh / 2, badge_fg_r, badge_fg_g, badge_fg_b, 1);
    }

    // 后台运行角标
    if (gv->running) {
        int32_t dot_x = icon_cx + g->icon_px / 2 - g->corner_px;
        int32_t dot_y = icon_cy - g->icon_px / 2 + g->corner_px;
        menu_draw_running_dot(global_state, dot_x, dot_y);
    }

    // 分组名
    gfx_font_draw_text_centered(global_state->gfx, GFX_FONT_MEDIUM, label,
        text_cx, text_cy, text_r, text_g, text_b, 1);
}

// 滚动进度条：贴滚动区左缘的 2px 低饱和灰竖条。总高 = 屏高/8、垂直居中；
// 轨道高固定，滑块高 = 轨道高 * 可视高 / 内容高，位置按滚动像素线性映射；
// 内容不足一屏时滑块占满轨道（此时也不会有滚动，仅作为“此处可滚”的弱提示）。
static void ui_main_menu_draw_scroll_bar(Global_State *global_state, const Ui_App_Menu_Geometry *g) {
    int32_t track_h = g->scroll_h / UI_APP_MENU_SB_TRACK_DIV;
    if (track_h < 8) track_h = 8; // 小屏兼容：太短就看不出比例了
    int32_t track_y = g->scroll_y0 + (g->scroll_h - track_h) / 2; // 垂直居中
    // 水平位置：保持旧观感（亮色避开黑色屏框，整体左移 1px）
    int32_t x = UI_APP_MENU_SB_X + ((global_state->ui_color_style == UI_COLOR_LIGHT) ? 1 : 2);

    uint8_t track_r = 0, track_g = 0, track_b = 0;
    uint8_t thumb_r = 0, thumb_g = 0, thumb_b = 0;
    if (global_state->ui_color_style == UI_COLOR_LIGHT) {
        track_r = 0xd9; track_g = 0xdd; track_b = 0xe3; // 浅灰（微带蓝，跟面板底色同系）
        thumb_r = 0x99; thumb_g = 0x9e; thumb_b = 0xa7; // 中灰
    }
    else {
        track_r = 0x40; track_g = 0x46; track_b = 0x52; // 深灰（在深色面板上提亮一档，可辨识但不抢眼）
        thumb_r = 0x92; thumb_g = 0x99; thumb_b = 0xa4; // 浅中灰
    }

    // 轨道
    for (int32_t i = 0; i < UI_APP_MENU_SB_W; i++) {
        gfx_draw_line(global_state->gfx, x + i, track_y, x + i, track_y + track_h - 1,
            track_r, track_g, track_b, 1);
    }

    // 滑块
    int32_t content_px = (g->content_h < 1) ? 1 : g->content_h;
    int32_t view_px = (g->scroll_h < 1) ? 1 : g->scroll_h;
    int32_t thumb_h = (content_px <= view_px)
        ? track_h
        : ((view_px * track_h + content_px / 2) / content_px);
    if (thumb_h < 4) thumb_h = 4;
    if (thumb_h > track_h) thumb_h = track_h;
    int32_t thumb_y = track_y + ((s_app_menu_scroll.scroll_px * track_h + content_px / 2) / content_px);
    if (thumb_y + thumb_h > track_y + track_h) thumb_y = track_y + track_h - thumb_h;
    if (thumb_y < track_y) thumb_y = track_y;
    for (int32_t i = 0; i < UI_APP_MENU_SB_W; i++) {
        gfx_draw_line(global_state->gfx, x + i, thumb_y, x + i, thumb_y + thumb_h - 1,
            thumb_r, thumb_g, thumb_b, 1);
    }
}

// 绘制左侧滚动区（底色 + 可见格子 + 左缘滚动进度条）。
// 底色每次重绘都重铺（与旧宫格格间缝隙一致：亮色白 / 暗色黑），既兜住格子之间 1px 的缝，
// 又保证拖动/惯性期间只重绘本区时不残留上一帧的格子痕迹。
static void ui_main_menu_draw_scroll_area(
    Global_State *global_state,
    const Ui_App_Menu_Geometry *g, const Ui_App_Menu_Palette *p
) {
    int32_t scroll_px = s_app_menu_scroll.scroll_px;
    int32_t icon_clip[4] = { g->scroll_x0, g->scroll_y0, g->scroll_w, g->scroll_h };

    gfx_set_clip(global_state->gfx, g->scroll_x0, g->scroll_y0, g->scroll_w, g->scroll_h);

    // 底色（同 gfx_fill_white / gfx_soft_clear 的屏色）
    uint8_t bg_r = 0, bg_g = 0, bg_b = 0;
    if (global_state->ui_color_style == UI_COLOR_LIGHT) {
        bg_r = 0xff; bg_g = 0xff; bg_b = 0xff;
    }
    gfx_draw_rectangle(global_state->gfx, g->scroll_x0, g->scroll_y0, g->scroll_w, g->scroll_h,
        bg_r, bg_g, bg_b, 1);

    // 首个可能可见的行：其格顶 = scroll_y0 + row*cell_h - scroll_px（可为负，被裁剪）
    int32_t first_row = scroll_px / g->scroll_cell_h;
    // 多画一行：亚行滚动时上下各有一个部分可见的格子
    for (int32_t row = first_row; row <= first_row + UI_APP_MENU_VISIBLE_ROWS; row++) {
        int32_t y0 = g->scroll_y0 + row * g->scroll_cell_h - scroll_px;
        if (y0 >= g->scroll_y0 + g->scroll_h) {
            break;
        }
        for (int32_t col = 0; col < UI_APP_MENU_SCROLL_COLS; col++) {
            int32_t index = row * UI_APP_MENU_SCROLL_COLS + col;
            int32_t cx0 = g->scroll_x0 + col * g->cell_w;
            if (index >= g->item_num) {
                // 内容末行的空位：只铺同色底格（不画图标/文字），避免右侧露出黑色空洞
                if (row < g->content_rows) {
                    ui_main_menu_draw_cell(global_state, g,
                        cx0, y0, g->cell_w, g->scroll_cell_h,
                        (col == 0), (row == 0),
                        NULL, NULL, 0,
                        p->scroll_bg_r, p->scroll_bg_g, p->scroll_bg_b,
                        p->text_r, p->text_g, p->text_b,
                        icon_clip);
                }
                continue;
            }
            const Ui_Menu_Top_View *tv = &s_menu_top[index];
            if (tv->kind == UI_MENU_TOP_GROUP) {
                const Ui_Menu_Group_View *gv = (tv->index >= 0 && tv->index < s_menu_group_view_num)
                    ? &s_menu_group_views[tv->index] : NULL;
                ui_main_menu_draw_group_cell(global_state, g,
                    cx0, y0, g->cell_w, g->scroll_cell_h,
                    (col == 0), (row == 0), gv,
                    p->scroll_bg_r, p->scroll_bg_g, p->scroll_bg_b,
                    p->text_r, p->text_g, p->text_b,
                    icon_clip);
            }
            else {
                const Ui_App_Menu_Item *item = (tv->index >= 0 && tv->index < s_menu_item_num)
                    ? &s_menu_items[tv->index] : NULL;
                ui_main_menu_draw_cell(global_state, g,
                    cx0, y0, g->cell_w, g->scroll_cell_h,
                    (col == 0), (row == 0),
                    item ? item->title : NULL, item ? item->icon_path : NULL,
                    item ? item->running : 0,
                    p->scroll_bg_r, p->scroll_bg_g, p->scroll_bg_b,
                    p->text_r, p->text_g, p->text_b,
                    icon_clip);
            }
        }
    }

    gfx_reset_clip(global_state->gfx);

    // 滚动进度条（贴在滚动区左缘，提示左侧面板可上下拖动）
    ui_main_menu_draw_scroll_bar(global_state, g);
}

// ===============================================================================
// 分组模态框 / 动作面板 / 选择器 / 确认框 / 重命名 输入
//
// 全部作为 STATE_MAIN_MENU 内部子状态（s_ov_kind），不新增全局 STATE：
//   · 分组模态框：3 列网格，浏览态点 App 启动、点外部/关闭按钮返回；编辑态（"管理应用"）
//     点 App 弹动作面板，左"添加"右"完成"；
//   · 动作面板：长按 App/分组弹底部面板；分组内图标长按/编辑态点按弹“移出分组”；
//   · 选择器：移入目标分组（含“＋ 新建分组”）/ 向分组添加未归组 App；
//   · 确认框：解散分组前确认，应用回到主菜单；
//   · 重命名：复用现有文本输入控件 w_input_main（拼音/全键盘/九键随系统）；
// 绘制策略：打开/关闭整屏重绘一次（面板外压暗），模态框内部滚动/按下态只重绘不透明面板，
// 不做 framebuffer 快照，不分配新缓冲。
// ===============================================================================
static int32_t menu_activate_item(Key_Event *key_event, Global_State *global_state, int32_t index);

#define MENU_OV_NONE       (0)
#define MENU_OV_GROUP      (1)
#define MENU_OV_SHEET      (2)
#define MENU_OV_PICK       (3)
#define MENU_OV_CONFIRM    (4)
#define MENU_OV_RENAME     (5)

#define MENU_SHEET_TOP_APP     (1)
#define MENU_SHEET_TOP_GROUP   (2)
#define MENU_SHEET_GROUP_APP   (3)

#define MENU_PICK_TARGET   (0)
#define MENU_PICK_ADD      (1)

#define MENU_ACT_NONE      (0)
#define MENU_ACT_NEW_GROUP (1)
#define MENU_ACT_MOVE_GROUP (2)
#define MENU_ACT_RENAME    (3)
#define MENU_ACT_MANAGE    (4)
#define MENU_ACT_DISSOLVE  (5)
#define MENU_ACT_REMOVE_GROUP (6)

#define MENU_HIT_NONE      (-1)
#define MENU_HIT_OUTSIDE   (-2)
#define MENU_HIT_LEFT_BTN  (1)
#define MENU_HIT_RIGHT_BTN (2)
#define MENU_HIT_GRID_BASE (1000)
#define MENU_HIT_SHEET_BASE (2000)
#define MENU_HIT_PICK_BASE (3000)
#define MENU_HIT_CONFIRM_NO (4001)
#define MENU_HIT_CONFIRM_OK (4002)

#define MENU_MODAL_STATE_CANCEL (-1001)
#define MENU_MODAL_STATE_SUBMIT (-1002)

typedef struct Menu_Overlay_Palette {
    uint8_t panel_r, panel_g, panel_b;
    uint8_t border_r, border_g, border_b;
    uint8_t text_r, text_g, text_b;
    uint8_t muted_r, muted_g, muted_b;
    uint8_t accent_r, accent_g, accent_b;
    uint8_t accent_text_r, accent_text_g, accent_text_b;
    uint8_t hover_r, hover_g, hover_b;
    uint8_t divider_r, divider_g, divider_b;
    uint8_t backdrop_alpha;
} Menu_Overlay_Palette;

typedef struct Ui_Menu_Modal_Geo {
    int32_t a, pad, margin, radius, border_w;
    int32_t px, py, pw, ph;
    int32_t header_h, btn_sz;
    int32_t lx, ly, lw, lh;
    int32_t rx, ry, rw, rh;
    int32_t x0, y0, w, h;       // 内容视口（网格/列表）
    int32_t cell_w, cell_h;
    int32_t list_row_h;
    int32_t title_cx, title_cy;
} Ui_Menu_Modal_Geo;

// ---------------------------------------------------------------------------
// 可复用组件 A：上下文菜单（main_menu 内部通用）
//   Ui_Main_Menu_Context_Menu = 标题 + 选项列表（label / action / muted）+ 按下项。
//   顶层 App、顶层分组、分组内 App（浏览态长按 / 编辑态点按）全部走这一套
//   init/add/geom/hit/draw，绘制与命中严格共用同一几何；组件不关心动作含义，
//   调用方按 action 分发。选项列表最多 UI_MENU_CTX_OPT_MAX 项（含“取消”）。
// ---------------------------------------------------------------------------
#define UI_MENU_CTX_OPT_MAX (6)

typedef struct Ui_Main_Menu_Context_Item {
    const wchar_t *label;
    int32_t action;
    int32_t muted;          // 1 = 弱化显示（“取消”行）
} Ui_Main_Menu_Context_Item;

typedef struct Ui_Main_Menu_Context_Menu {
    const wchar_t *title;
    Ui_Main_Menu_Context_Item items[UI_MENU_CTX_OPT_MAX];
    int32_t item_count;
    int32_t pressed;        // 当前按下项下标（-1 = 无）
} Ui_Main_Menu_Context_Menu;

typedef struct Ui_Main_Menu_Context_Geom {
    int32_t px, py, pw, ph;
    int32_t row_h, pad, radius, border_w;
    int32_t item_count;
} Ui_Main_Menu_Context_Geom;

// ---------------------------------------------------------------------------
// 可复用组件 B：长按识别（达阈值即弹出，不等松手）
//   arm(target, now) → 按住期间每帧 fire_if_due(now) → 在 UP 沿用 release_result(now)
//   兜底（慢帧恰好跨阈值）；拖动开始/目标取消时调用 cancel。target 对调用方是
//   不透明整数（顶层格子下标 / 分组内网格下标等）。
// ---------------------------------------------------------------------------
typedef struct Ui_Main_Menu_LongPress {
    uint64_t start_ts;
    int32_t target;         // -1 = 无候选
    int32_t fired;
} Ui_Main_Menu_LongPress;

// 长按拖动排序：候选（菜单刚弹出、手指仍按住）与进行中的拖动状态
typedef struct Ui_Main_Menu_DragCand {
    int32_t active;
    int32_t is_group;       // 0 = 顶层格子，1 = 分组模态框内图标
    int32_t top_kind;       // 顶层：UI_MENU_TOP_APP / UI_MENU_TOP_GROUP
    char    ref[UI_MENU_REF_MAX];          // 顶层 App: App 引用；顶层分组: gid；组内: App 引用
    char    group_gid[UI_MENU_GID_MAX];    // is_group=1 时的源分组
    int32_t group_edit;     // 源分组浏览/编辑态（返回时恢复）
    int32_t group_scroll;   // 源分组滚动位置（返回/下层重绘用）
    int32_t start_x, start_y;
} Ui_Main_Menu_DragCand;

typedef struct Ui_Main_Menu_Drag {
    int32_t active;
    int32_t is_group;
    int32_t top_kind;
    char    ref[UI_MENU_REF_MAX];
    char    group_gid[UI_MENU_GID_MAX];
    int32_t group_edit;
    int32_t finger_x, finger_y;
    int32_t last_x, last_y;
    int32_t changed;        // 本次拖动是否真的改过顺序（决定松手时是否落盘）
    char    group_target_gid[UI_MENU_GID_MAX]; // 非空 = 顶层 App 正悬停在可移入的分组上
} Ui_Main_Menu_Drag;

static void menu_lp_reset(Ui_Main_Menu_LongPress *lp) {
    lp->start_ts = 0;
    lp->target = -1;
    lp->fired = 0;
}
static void menu_lp_arm(Ui_Main_Menu_LongPress *lp, int32_t target, uint64_t now) {
    menu_lp_reset(lp);
    if (target >= 0) {
        lp->target = target;
        lp->start_ts = now;
    }
}
static void menu_lp_cancel(Ui_Main_Menu_LongPress *lp) {
    menu_lp_reset(lp);
}
static int32_t menu_lp_target_get(const Ui_Main_Menu_LongPress *lp) {
    return lp->target;
}
static int32_t menu_lp_fire_if_due(Ui_Main_Menu_LongPress *lp, uint64_t now) {
    if (lp->target < 0 || lp->fired) return 0;
    if (now >= lp->start_ts && now - lp->start_ts >= (uint64_t)UI_APP_MENU_LONGPRESS_MS) {
        lp->fired = 1;
        return 1;
    }
    return 0;
}
// UP 沿结算：返回长按目标下标（>=0）；未构成返回 -1，并复位状态
static int32_t menu_lp_release_result(Ui_Main_Menu_LongPress *lp, uint64_t now) {
    int32_t t = lp->target;
    int32_t hit = 0;
    if (t >= 0 && (lp->fired
        || (now >= lp->start_ts && now - lp->start_ts >= (uint64_t)UI_APP_MENU_LONGPRESS_MS))) {
        hit = 1;
    }
    menu_lp_reset(lp);
    return hit ? t : -1;
}

static int32_t s_ov_kind = MENU_OV_NONE;
static int32_t s_ov_sheet_ctx = 0;
static int32_t s_ov_group_edit = 0;
static int32_t s_ov_pick_mode = MENU_PICK_TARGET;
static char    s_ov_group_gid[UI_MENU_GID_MAX];
static char    s_ov_app_ref[UI_MENU_REF_MAX];
static char    s_ov_ret_gid[UI_MENU_GID_MAX]; // 子浮层返回分组编辑态
static int32_t s_ov_ret_edit = 0;
static int32_t s_ov_saved_group_scroll = 0;
static Ui_App_Menu_Scroll s_ov_scroll; // 复用滚动结构（仅模态框内部使用）
static int32_t s_ov_down_target = MENU_HIT_NONE;
static int32_t s_ov_pressed = 0;
// 长按到阈值立即弹出动作面板时，手指仍按着：本次触摸序列在抬起前全部忽略，
// 防止“菜单弹在手指下 → 同一次按住松手误触发菜单项”。抬起（UP）后清 0，下一次按下才生效。
static int32_t s_ov_swallow_touch = 0;
// 解散分组确认复用项目通用确认模态框（ui.h / ui.c 的 ui_confirm_modal_*）
static Ui_Confirm_Modal s_ov_confirm_modal;
static wchar_t s_ov_confirm_body[96];
// 可复用上下文菜单实例（当前打开的动作面板内容）
static Ui_Main_Menu_Context_Menu s_ctx_menu;
// 长按识别：顶层主菜单格子 / 浮层分组网格格子
static Ui_Main_Menu_LongPress s_base_lp;
static Ui_Main_Menu_LongPress s_ov_lp;
// 长按拖动排序
static Ui_Main_Menu_DragCand s_drag_cand;
static Ui_Main_Menu_Drag s_drag;

static void menu_overlay_palette(Global_State *gs, Menu_Overlay_Palette *p) {
    if (gs->ui_color_style == UI_COLOR_LIGHT) {
        p->panel_r = 250; p->panel_g = 250; p->panel_b = 252;
        p->border_r = 180; p->border_g = 182; p->border_b = 190;
        p->text_r = 17; p->text_g = 17; p->text_b = 17;
        p->muted_r = 110; p->muted_g = 112; p->muted_b = 120;
        p->accent_r = 17; p->accent_g = 85; p->accent_b = 238;
        p->accent_text_r = 245; p->accent_text_g = 245; p->accent_text_b = 245;
        p->hover_r = 224; p->hover_g = 232; p->hover_b = 244;
        p->divider_r = 218; p->divider_g = 222; p->divider_b = 230;
        p->backdrop_alpha = 110;
    }
    else {
        p->panel_r = 24; p->panel_g = 24; p->panel_b = 28;
        p->border_r = 70; p->border_g = 70; p->border_b = 78;
        p->text_r = 240; p->text_g = 240; p->text_b = 240;
        p->muted_r = 160; p->muted_g = 166; p->muted_b = 176;
        p->accent_r = 52; p->accent_g = 122; p->accent_b = 228;
        p->accent_text_r = 245; p->accent_text_g = 245; p->accent_text_b = 245;
        p->hover_r = 42; p->hover_g = 48; p->hover_b = 62;
        p->divider_r = 52; p->divider_g = 56; p->divider_b = 66;
        p->backdrop_alpha = 130;
    }
}

static int32_t menu_i32_clamp(int32_t v, int32_t lo, int32_t hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

static int32_t menu_i32_max(int32_t a, int32_t b) { return (a > b) ? a : b; }

// 长按拖动晋级阈值：按逻辑分辨率等比缩放（320x240 为 24px；480x360/480x480 为 36px；
// 640x480 为 48px；960x720 为 72px）
static int32_t menu_drag_promote_threshold(Global_State *gs) {
    int32_t W = 320, H = 240;
    if (gs != NULL && gs->gfx != NULL) {
        W = (int32_t)gs->gfx->width;
        H = (int32_t)gs->gfx->height;
    }
    if (W < 1) W = 320;
    if (H < 1) H = 240;
    int32_t tw = (UI_APP_MENU_DRAG_PROMOTE_BASE * W) / 320;
    int32_t th = (UI_APP_MENU_DRAG_PROMOTE_BASE * H) / 240;
    int32_t t = (tw < th) ? tw : th; // 按较短边缩放，避免长宽比差异导致阈值失衡
    if (t < 8) t = 8;
    return t;
}

static void menu_modal_geo(Global_State *gs, Ui_Menu_Modal_Geo *mg) {
    Ui_App_Menu_Geometry g;
    menu_geometry(gs->gfx, &g);
    memset(mg, 0, sizeof(*mg));
    mg->a = g.font_px > 0 ? g.font_px : 12;
    mg->margin = mg->a / 2;
    if (mg->margin < 2) mg->margin = 2;
    mg->px = mg->margin;
    mg->py = mg->margin;
    mg->pw = (int32_t)gs->gfx->width - 2 * mg->margin;
    mg->ph = (int32_t)gs->gfx->height - 2 * mg->margin;
    if (mg->pw < 1) mg->pw = 1;
    if (mg->ph < 1) mg->ph = 1;

    int32_t line_large = gfx_font_line_height(GFX_FONT_LARGE);
    if (line_large < 1) line_large = mg->a;
    mg->header_h = line_large + mg->a / 2;
    int32_t hmin = (5 * mg->a) / 2;
    if (mg->header_h < hmin) mg->header_h = hmin;
    if (mg->header_h > mg->ph / 3) mg->header_h = mg->ph / 3;
    if (mg->header_h < mg->a) mg->header_h = mg->a;
    mg->btn_sz = mg->header_h - 2;
    if (mg->btn_sz < mg->a) mg->btn_sz = mg->a;

    mg->radius = (mg->a * 2) / 3;
    if (mg->radius < 3) mg->radius = 3;
    mg->border_w = (mg->a >= 18) ? 2 : 1;
    mg->pad = mg->a / 2;
    if (mg->pad < 2) mg->pad = 2;

    mg->lx = mg->px + mg->pad;
    mg->ly = mg->py + (mg->header_h - mg->btn_sz) / 2;
    mg->lw = mg->btn_sz;
    mg->lh = mg->btn_sz;
    mg->rx = mg->px + mg->pw - mg->pad - mg->btn_sz;
    mg->ry = mg->ly;
    mg->rw = mg->btn_sz;
    mg->rh = mg->btn_sz;
    mg->title_cx = mg->px + mg->pw / 2;
    mg->title_cy = mg->py + mg->header_h / 2;

    mg->x0 = mg->px + mg->pad;
    mg->y0 = mg->py + mg->header_h;
    mg->w = mg->pw - 2 * mg->pad;
    mg->h = mg->ph - mg->header_h - mg->pad;
    if (mg->w < 1) mg->w = 1;
    if (mg->h < 1) mg->h = 1;

    mg->cell_w = mg->w / 3;
    if (mg->cell_w < 1) mg->cell_w = 1;
    int32_t cell_pad_v = (2 * mg->a) / 3;
    if (cell_pad_v < 4) cell_pad_v = 4;
    mg->cell_h = g.cell_content_h + cell_pad_v;
    if (mg->cell_h < 1) mg->cell_h = 1;
    mg->list_row_h = g.line_h + mg->a;
    if (mg->list_row_h < 2 * mg->a) mg->list_row_h = 2 * mg->a;
    if (mg->list_row_h < 1) mg->list_row_h = 1;
}

static void menu_panel_frame(Global_State *gs, int32_t px, int32_t py, int32_t pw, int32_t ph,
                             int32_t radius, int32_t bw, const Menu_Overlay_Palette *pal) {
    if (bw < 1) bw = 1;
    gfx_draw_rounded_rectangle(gs->gfx, px - bw, py - bw, pw + 2 * bw, ph + 2 * bw,
        radius + bw, radius + bw, radius + bw, radius + bw,
        pal->border_r, pal->border_g, pal->border_b, 1);
    gfx_draw_rounded_rectangle(gs->gfx, px, py, pw, ph,
        radius, radius, radius, radius,
        pal->panel_r, pal->panel_g, pal->panel_b, 1);
}

// 面板外区域压暗（只扫面板外的像素；320x240 面板接近全屏，开销很小）
static void menu_dim_outside_panel(Global_State *gs, int32_t px, int32_t py, int32_t pw, int32_t ph,
                                   const Menu_Overlay_Palette *pal) {
    Nano_GFX *gfx = gs->gfx;
    int32_t W = (int32_t)gfx->width;
    int32_t H = (int32_t)gfx->height;
    int32_t x0 = menu_i32_clamp(px, 0, W);
    int32_t y0 = menu_i32_clamp(py, 0, H);
    int32_t x1 = menu_i32_clamp(px + pw, 0, W);
    int32_t y1 = menu_i32_clamp(py + ph, 0, H);
    uint8_t alpha = pal->backdrop_alpha;
    for (int32_t y = 0; y < H; y++) {
        if (y < y0 || y >= y1) {
            for (int32_t x = 0; x < W; x++) gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y, 0, 0, 0, alpha);
        }
        else {
            for (int32_t x = 0; x < x0; x++) gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y, 0, 0, 0, alpha);
            for (int32_t x = x1; x < W; x++) gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y, 0, 0, 0, alpha);
        }
    }
}

static void menu_draw_text_fit_center(Global_State *gs, uint32_t font_id, const wchar_t *text,
                                      int32_t cx, int32_t cy, int32_t max_w,
                                      uint8_t r, uint8_t g, uint8_t b) {
    wchar_t buf[80];
    menu_text_fit(font_id, text, buf, (int32_t)(sizeof(buf) / sizeof(buf[0])), max_w);
    gfx_font_draw_text_centered(gs->gfx, font_id, buf, cx, cy, r, g, b, 1);
}

static void menu_draw_text_fit_left(Global_State *gs, uint32_t font_id, const wchar_t *text,
                                    int32_t x, int32_t cy, int32_t max_w,
                                    uint8_t r, uint8_t g, uint8_t b) {
    wchar_t buf[80];
    menu_text_fit(font_id, text, buf, (int32_t)(sizeof(buf) / sizeof(buf[0])), max_w);
    int32_t lh = gfx_font_line_height(font_id);
    gfx_font_draw_text(gs->gfx, font_id, buf, x, cy - lh / 2, r, g, b, 1);
}

static void menu_draw_header_btn(Global_State *gs, int32_t x, int32_t y, int32_t w, int32_t h,
                                 const wchar_t *label, int32_t is_close, int32_t pressed,
                                 const Menu_Overlay_Palette *pal) {
    int32_t rad = w / 4;
    if (rad < 2) rad = 2;
    if (pressed) {
        gfx_draw_rounded_rectangle(gs->gfx, x, y, w, h, rad, rad, rad, rad,
            pal->hover_r, pal->hover_g, pal->hover_b, 1);
    }
    if (is_close) {
        int32_t m = w / 3;
        int32_t x0 = x + m, y0 = y + m, x1 = x + w - m - 1, y1 = y + h - m - 1;
        int32_t thick = w / 24;          // 大字号/高分辨率时线条跟随加粗（960x720 约 3px）
        if (thick < 1) thick = 1;
        if (thick > 3) thick = 3;
        uint8_t tr = pal->text_r, tg = pal->text_g, tb = pal->text_b;
        for (int32_t t = 0; t < thick; t++) {
            gfx_draw_line(gs->gfx, x0 + t, y0, x1 + t, y1, tr, tg, tb, 1);
            gfx_draw_line(gs->gfx, x0, y0 + t, x1, y1 + t, tr, tg, tb, 1);
            gfx_draw_line(gs->gfx, x0 + t, y1, x1 + t, y0, tr, tg, tb, 1);
            gfx_draw_line(gs->gfx, x0, y1 + t, x1, y0 + t, tr, tg, tb, 1);
        }
    }
    else if (label != NULL) {
        menu_draw_text_fit_center(gs, GFX_FONT_MEDIUM, label, x + w / 2, y + h / 2, w - 2,
            pal->text_r, pal->text_g, pal->text_b);
    }
}

// 通用纵向滚动条（面板内容右侧）
static void menu_draw_scrollbar_v(Global_State *gs, int32_t x, int32_t y, int32_t h,
                                  int32_t scroll_px, int32_t content_px,
                                  const Menu_Overlay_Palette *pal) {
    if (content_px <= h || h < 8) return;
    int32_t track_h = h;
    int32_t thumb_h = (h * h + content_px / 2) / content_px;
    if (thumb_h < 4) thumb_h = 4;
    if (thumb_h > track_h) thumb_h = track_h;
    int32_t thumb_y = y + (scroll_px * track_h + content_px / 2) / content_px;
    if (thumb_y + thumb_h > y + track_h) thumb_y = y + track_h - thumb_h;
    if (thumb_y < y) thumb_y = y;
    gfx_draw_rectangle(gs->gfx, (uint32_t)x, (uint32_t)y, 2, (uint32_t)track_h,
        pal->divider_r, pal->divider_g, pal->divider_b, 1);
    gfx_draw_rectangle(gs->gfx, (uint32_t)x, (uint32_t)thumb_y, 2, (uint32_t)thumb_h,
        pal->muted_r, pal->muted_g, pal->muted_b, 1);
}

// ---- 上下文菜单组件实现 ----
static void menu_ctx_init(Ui_Main_Menu_Context_Menu *cm, const wchar_t *title) {
    memset(cm, 0, sizeof(*cm));
    cm->title = (title != NULL) ? title : L"";
    cm->pressed = -1;
}

static int32_t menu_ctx_add_item(Ui_Main_Menu_Context_Menu *cm, const wchar_t *label,
                                 int32_t action, int32_t muted) {
    if (cm == NULL || cm->item_count >= UI_MENU_CTX_OPT_MAX) return -1;
    int32_t i = cm->item_count++;
    cm->items[i].label = label;
    cm->items[i].action = action;
    cm->items[i].muted = muted ? 1 : 0;
    return i;
}

static void menu_ctx_set_pressed(Ui_Main_Menu_Context_Menu *cm, int32_t idx) {
    if (cm == NULL) return;
    if (idx < 0 || idx >= cm->item_count) idx = -1;
    cm->pressed = idx;
}

static void menu_ctx_geom(Global_State *gs, const Ui_Main_Menu_Context_Menu *cm,
                          Ui_Main_Menu_Context_Geom *gg) {
    Ui_App_Menu_Geometry g;
    menu_geometry(gs->gfx, &g);
    int32_t a = g.font_px > 0 ? g.font_px : 12;
    int32_t margin = a / 2;
    if (margin < 2) margin = 2;
    int32_t row_h = g.line_h + a;
    if (row_h < 2 * a + a / 2) row_h = 2 * a + a / 2;
    int32_t pad = a / 2;
    if (pad < 2) pad = 2;
    int32_t n = (cm != NULL) ? cm->item_count : 0;
    int32_t W = (int32_t)gs->gfx->width;
    int32_t H = (int32_t)gs->gfx->height;
    int32_t w = (W * 3) / 4;
    if (w > W - 2 * margin) w = W - 2 * margin;
    if (w < 1) w = 1;
    int32_t content_h = row_h * (1 + n);
    int32_t h = content_h + 2 * pad;
    if (h > H - 2 * margin) {
        h = H - 2 * margin;
        if (h < 1) h = 1;
        pad = (h - content_h) / 2;
        if (pad < 0) pad = 0;
    }
    if (h < 1) h = 1;
    gg->px = (W - w) / 2;
    gg->py = H - margin - h;
    if (gg->py < margin) gg->py = margin;
    gg->pw = w;
    gg->ph = h;
    gg->row_h = row_h;
    gg->pad = pad;
    gg->item_count = n;
    gg->radius = (a * 2) / 3;
    if (gg->radius < 3) gg->radius = 3;
    gg->border_w = (a >= 18) ? 2 : 1;
}

// 命中：返回选项下标（0..n-1）；MENU_HIT_NONE = 面板内空白/标题行；MENU_HIT_OUTSIDE = 面板外
static int32_t menu_ctx_hit(Global_State *gs, const Ui_Main_Menu_Context_Menu *cm,
                            int32_t x, int32_t y) {
    Ui_Main_Menu_Context_Geom gg;
    menu_ctx_geom(gs, cm, &gg);
    if (x < gg.px || x >= gg.px + gg.pw || y < gg.py || y >= gg.py + gg.ph) return MENU_HIT_OUTSIDE;
    int32_t row = (y - (gg.py + gg.pad)) / gg.row_h;
    if (row <= 0 || row > gg.item_count) return MENU_HIT_NONE;
    return row - 1;
}

// 构建当前上下文的菜单内容（标题 + 选项）；ctx 决定动作集
static void menu_ctx_build_for(Ui_Main_Menu_Context_Menu *cm, int32_t ctx,
                               const char *gid, const char *ref) {
    const wchar_t *title = L"";
    if (ctx == MENU_SHEET_TOP_GROUP) {
        int32_t gi = (gid != NULL) ? ui_menu_layout_find_group(&s_menu_layout, gid) : -1;
        if (gi >= 0) title = s_menu_layout.groups[gi].name;
    }
    else {
        int32_t ii = (ref != NULL) ? menu_item_find_by_ref(ref) : -1;
        if (ii >= 0 && s_menu_items[ii].title != NULL) title = s_menu_items[ii].title;
    }
    menu_ctx_init(cm, title);
    if (ctx == MENU_SHEET_TOP_APP) {
        menu_ctx_add_item(cm, L"新建分组", MENU_ACT_NEW_GROUP, 0);
        menu_ctx_add_item(cm, L"移入分组…", MENU_ACT_MOVE_GROUP, 0);
        menu_ctx_add_item(cm, L"取消", MENU_ACT_NONE, 1);
    }
    else if (ctx == MENU_SHEET_TOP_GROUP) {
        menu_ctx_add_item(cm, L"重命名", MENU_ACT_RENAME, 0);
        menu_ctx_add_item(cm, L"管理应用", MENU_ACT_MANAGE, 0);
        menu_ctx_add_item(cm, L"解散分组", MENU_ACT_DISSOLVE, 0);
        menu_ctx_add_item(cm, L"取消", MENU_ACT_NONE, 1);
    }
    else if (ctx == MENU_SHEET_GROUP_APP) {
        menu_ctx_add_item(cm, L"移出分组", MENU_ACT_REMOVE_GROUP, 0);
        menu_ctx_add_item(cm, L"取消", MENU_ACT_NONE, 1);
    }
}

// 选择器行数据
static int32_t menu_pick_target_gids(char gids[][UI_MENU_GID_MAX], int32_t cap) {
    int32_t n = 0;
    int32_t src = ui_menu_layout_group_of_app(&s_menu_layout, s_ov_app_ref);
    for (int32_t gi = 0; gi < s_menu_layout.group_count && n < cap; gi++) {
        const Ui_Menu_Group *mg = &s_menu_layout.groups[gi];
        if (src >= 0 && gi == src) continue; // 不能移到当前组
        strncpy(gids[n], mg->gid, UI_MENU_GID_MAX - 1);
        gids[n][UI_MENU_GID_MAX - 1] = '\0';
        n++;
    }
    return n;
}

static int32_t menu_pick_add_items(int32_t *items, int32_t cap) {
    int32_t n = 0;
    for (int32_t i = 0; i < s_menu_top_num && n < cap; i++) {
        if (s_menu_top[i].kind != UI_MENU_TOP_APP) continue;
        int32_t ii = s_menu_top[i].index;
        if (ii >= 0 && ii < s_menu_item_num) items[n++] = ii;
    }
    return n;
}

static int32_t menu_group_scroll_max_for(Global_State *gs, const char *gid) {
    Ui_Menu_Modal_Geo mg;
    menu_modal_geo(gs, &mg);
    int32_t vi = menu_group_view_find(gid);
    int32_t n = (vi >= 0) ? s_menu_group_views[vi].item_count : 0;
    int32_t rows = (n + 2) / 3;
    int32_t content_h = rows * mg.cell_h;
    return menu_i32_max(0, content_h - mg.h);
}

static int32_t menu_overlay_scroll_max(Global_State *gs) {
    Ui_Menu_Modal_Geo mg;
    menu_modal_geo(gs, &mg);
    if (s_ov_kind == MENU_OV_GROUP) {
        return menu_group_scroll_max_for(gs, s_ov_group_gid);
    }
    if (s_ov_kind == MENU_OV_PICK) {
        int32_t rows = 0;
        if (s_ov_pick_mode == MENU_PICK_ADD) {
            int32_t items[UI_MENU_TOP_MAX];
            int32_t n = menu_pick_add_items(items, UI_MENU_TOP_MAX);
            rows = n;
        }
        else {
            char gids[UI_MENU_GROUP_MAX][UI_MENU_GID_MAX];
            rows = menu_pick_target_gids(gids, UI_MENU_GROUP_MAX) + 1; // + 新建分组
        }
        int32_t content_h = rows * mg.list_row_h;
        return menu_i32_max(0, content_h - mg.h);
    }
    return 0;
}

static int32_t menu_overlay_hit(Global_State *gs, int32_t x, int32_t y) {
    if (s_ov_kind == MENU_OV_GROUP || s_ov_kind == MENU_OV_PICK) {
        Ui_Menu_Modal_Geo mg;
        menu_modal_geo(gs, &mg);
        if (x < mg.px || x >= mg.px + mg.pw || y < mg.py || y >= mg.py + mg.ph) return MENU_HIT_OUTSIDE;
        if (x >= mg.rx && x < mg.rx + mg.rw && y >= mg.ry && y < mg.ry + mg.rh) return MENU_HIT_RIGHT_BTN;
        if (s_ov_kind == MENU_OV_GROUP && s_ov_group_edit
            && x >= mg.lx && x < mg.lx + mg.lw && y >= mg.ly && y < mg.ly + mg.lh) return MENU_HIT_LEFT_BTN;
        if (x < mg.x0 || x >= mg.x0 + mg.w || y < mg.y0 || y >= mg.y0 + mg.h) return MENU_HIT_NONE;
        int32_t scroll = s_ov_scroll.scroll_px;
        if (s_ov_kind == MENU_OV_GROUP) {
            int32_t vi = menu_group_view_find(s_ov_group_gid);
            int32_t n = (vi >= 0) ? s_menu_group_views[vi].item_count : 0;
            int32_t col = (x - mg.x0) / mg.cell_w;
            int32_t row = (y - mg.y0 + scroll) / mg.cell_h;
            int32_t idx = row * 3 + col;
            if (col >= 0 && col < 3 && row >= 0 && idx >= 0 && idx < n) return MENU_HIT_GRID_BASE + idx;
            return MENU_HIT_NONE;
        }
        int32_t row = (y - mg.y0 + scroll) / mg.list_row_h;
        int32_t rows = 0;
        if (s_ov_pick_mode == MENU_PICK_ADD) {
            int32_t items[UI_MENU_TOP_MAX];
            rows = menu_pick_add_items(items, UI_MENU_TOP_MAX);
        }
        else {
            char gids[UI_MENU_GROUP_MAX][UI_MENU_GID_MAX];
            rows = menu_pick_target_gids(gids, UI_MENU_GROUP_MAX) + 1;
        }
        if (row >= 0 && row < rows) return MENU_HIT_PICK_BASE + row;
        return MENU_HIT_NONE;
    }
    if (s_ov_kind == MENU_OV_SHEET) {
        int32_t hit = menu_ctx_hit(gs, &s_ctx_menu, x, y);
        return (hit >= 0) ? (MENU_HIT_SHEET_BASE + hit) : hit;
    }
    return MENU_HIT_NONE;
}

// ---- 绘制各类面板（只画面板本身，不负责背景压暗） ----
// 分组模态框绘制（可指定 gid / 浏览或编辑态 / 滚动位置 / 按下目标）：
//   - 当前浮层为分组模态框时 pressed_target = s_ov_pressed、scroll 指向 s_ov_scroll.scroll_px；
//   - 作为上下文菜单/选择器下层重绘时 pressed_target = -1、scroll 指向 s_ov_saved_group_scroll。
// 这两条路径共用同一套面板/网格绘制，不保存帧缓冲快照。
static void menu_overlay_draw_group_ex(Global_State *gs, const char *gid, int32_t edit_mode,
                                       int32_t *scroll_px_io, int32_t pressed_target,
                                       const Ui_Menu_Modal_Geo *mg,
                                       const Menu_Overlay_Palette *pal) {
    Ui_App_Menu_Geometry g;
    menu_geometry(gs->gfx, &g);
    menu_panel_frame(gs, mg->px, mg->py, mg->pw, mg->ph, mg->radius, mg->border_w, pal);

    int32_t vi = menu_group_view_find(gid);
    const Ui_Menu_Group_View *gv = (vi >= 0) ? &s_menu_group_views[vi] : NULL;
    int32_t n = gv ? gv->item_count : 0;
    int32_t scroll_max = menu_group_scroll_max_for(gs, gid);
    int32_t scroll = menu_i32_clamp(*scroll_px_io, 0, scroll_max);
    *scroll_px_io = scroll;

    // 页眉标题
    menu_draw_text_fit_center(gs, GFX_FONT_LARGE, gv ? gv->name : L"分组",
        mg->title_cx, mg->title_cy, mg->pw - 2 * (mg->btn_sz + mg->pad) - mg->a,
        pal->text_r, pal->text_g, pal->text_b);

    // 页眉按钮：浏览=右关闭；编辑=左“添加”右“完成”
    if (edit_mode) {
        menu_draw_header_btn(gs, mg->lx, mg->ly, mg->lw, mg->lh, L"添加", 0,
            pressed_target == MENU_HIT_LEFT_BTN, pal);
        menu_draw_header_btn(gs, mg->rx, mg->ry, mg->rw, mg->rh, L"完成", 0,
            pressed_target == MENU_HIT_RIGHT_BTN, pal);
    }
    else {
        menu_draw_header_btn(gs, mg->rx, mg->ry, mg->rw, mg->rh, NULL, 1,
            pressed_target == MENU_HIT_RIGHT_BTN, pal);
    }

    if (n == 0) {
        const wchar_t *msg = L"此分组暂无可用应用";
        menu_draw_text_fit_center(gs, GFX_FONT_MEDIUM, msg,
            mg->x0 + mg->w / 2, mg->y0 + mg->h / 2, mg->w, pal->muted_r, pal->muted_g, pal->muted_b);
    }
    else {
        int32_t icon_clip[4] = { mg->x0, mg->y0, mg->w, mg->h };
        gfx_set_clip(gs->gfx, mg->x0, mg->y0, mg->w, mg->h);
        int32_t first_row = scroll / mg->cell_h;
        int32_t vis_rows = mg->h / mg->cell_h;
        if (vis_rows < 1) vis_rows = 1;
        for (int32_t row = first_row; row <= first_row + vis_rows; row++) {
            int32_t y0 = mg->y0 + row * mg->cell_h - scroll;
            if (y0 >= mg->y0 + mg->h) break;
            if (y0 + mg->cell_h <= mg->y0) continue;
            for (int32_t col = 0; col < 3; col++) {
                int32_t idx = row * 3 + col;
                if (idx >= n) break;
                int32_t ii = gv->item_index[idx];
                if (ii < 0 || ii >= s_menu_item_num) continue;
                const Ui_App_Menu_Item *item = &s_menu_items[ii];
                int32_t x0 = mg->x0 + col * mg->cell_w;
                int32_t pressed = (pressed_target == MENU_HIT_GRID_BASE + idx);
                uint8_t bg_r = pressed ? pal->hover_r : pal->panel_r;
                uint8_t bg_g = pressed ? pal->hover_g : pal->panel_g;
                uint8_t bg_b = pressed ? pal->hover_b : pal->panel_b;
                ui_main_menu_draw_cell(gs, &g, x0, y0, mg->cell_w, mg->cell_h, 0, 0,
                    item->title, item->icon_path, item->running,
                    bg_r, bg_g, bg_b, pal->text_r, pal->text_g, pal->text_b, icon_clip);
            }
        }
        gfx_reset_clip(gs->gfx);
    }

    if (scroll_max > 0) {
        int32_t rows = (n + 2) / 3;
        menu_draw_scrollbar_v(gs, mg->px + mg->pw - 2, mg->y0, mg->h, scroll,
            rows * mg->cell_h, pal);
    }
}

static void menu_overlay_draw_group(Global_State *gs, const Ui_Menu_Modal_Geo *mg,
                                    const Menu_Overlay_Palette *pal) {
    menu_overlay_draw_group_ex(gs, s_ov_group_gid, s_ov_group_edit,
                               &s_ov_scroll.scroll_px, s_ov_pressed, mg, pal);
}

// 上下文菜单 / 添加应用选择器是否叠在分组模态框之上：
// 打开子浮层前 s_ov_ret_gid 已记录父分组 gid（滚动位置 s_ov_saved_group_scroll、
// 浏览/编辑态 s_ov_ret_edit 一并保留），此处只按需重绘父层，不占帧缓冲内存。
static int32_t menu_parent_group_active(void) {
    if (s_ov_kind != MENU_OV_SHEET && s_ov_kind != MENU_OV_PICK) return 0;
    if (s_ov_ret_gid[0] == '\0') return 0;
    if (menu_group_view_find(s_ov_ret_gid) < 0) return 0;
    return 1;
}

// 重绘下层分组模态框：先压暗主菜单，再画分组层（不做按下态；滚动使用保存值）
static void menu_parent_group_draw(Global_State *gs, const Menu_Overlay_Palette *pal) {
    if (!menu_parent_group_active()) return;
    Ui_Menu_Modal_Geo mg;
    menu_modal_geo(gs, &mg);
    int32_t px = mg.px - mg.border_w;
    int32_t py = mg.py - mg.border_w;
    int32_t pw = mg.pw + 2 * mg.border_w;
    int32_t ph = mg.ph + 2 * mg.border_w;
    menu_dim_outside_panel(gs, px, py, pw, ph, pal);
    menu_overlay_draw_group_ex(gs, s_ov_ret_gid, s_ov_ret_edit ? 1 : 0,
                               &s_ov_saved_group_scroll, -1, &mg, pal);
}

// ---- 上下文菜单组件绘制（与 menu_ctx_hit/geom 同一几何） ----
static void menu_ctx_draw(Global_State *gs, const Ui_Main_Menu_Context_Menu *cm,
                          const Menu_Overlay_Palette *pal) {
    Ui_Main_Menu_Context_Geom gg;
    menu_ctx_geom(gs, cm, &gg);
    menu_panel_frame(gs, gg.px, gg.py, gg.pw, gg.ph, gg.radius, gg.border_w, pal);

    Ui_App_Menu_Geometry g;
    menu_geometry(gs->gfx, &g);
    int32_t px = gg.px, py = gg.py, pw = gg.pw;
    int32_t ty = py + gg.pad + gg.row_h / 2;
    menu_draw_text_fit_center(gs, GFX_FONT_MEDIUM, cm->title, px + pw / 2, ty,
        pw - 2 * g.font_px / 2, pal->muted_r, pal->muted_g, pal->muted_b);
    gfx_draw_line(gs->gfx, px + 2, py + gg.pad + gg.row_h - 1,
        px + pw - 3, py + gg.pad + gg.row_h - 1,
        pal->divider_r, pal->divider_g, pal->divider_b, 1);

    for (int32_t i = 0; i < gg.item_count; i++) {
        int32_t y0 = py + gg.pad + (1 + i) * gg.row_h;
        if (cm->pressed == i) {
            gfx_draw_rectangle(gs->gfx, (uint32_t)(px + 2), (uint32_t)y0,
                (uint32_t)(pw - 4), (uint32_t)(gg.row_h - 1),
                pal->hover_r, pal->hover_g, pal->hover_b, 1);
        }
        int32_t muted = cm->items[i].muted;
        uint8_t tr = muted ? pal->muted_r : pal->text_r;
        uint8_t tg = muted ? pal->muted_g : pal->text_g;
        uint8_t tb = muted ? pal->muted_b : pal->text_b;
        menu_draw_text_fit_center(gs, GFX_FONT_MEDIUM, cm->items[i].label, px + pw / 2,
            y0 + gg.row_h / 2, pw - 2 * g.font_px / 2, tr, tg, tb);
        if (i + 1 < gg.item_count) {
            gfx_draw_line(gs->gfx, px + 2, y0 + gg.row_h - 1,
                px + pw - 3, y0 + gg.row_h - 1,
                pal->divider_r, pal->divider_g, pal->divider_b, 1);
        }
    }
}

static void menu_overlay_draw_picker(Global_State *gs, const Ui_Menu_Modal_Geo *mg,
                                     const Menu_Overlay_Palette *pal) {
    menu_panel_frame(gs, mg->px, mg->py, mg->pw, mg->ph, mg->radius, mg->border_w, pal);
    const wchar_t *title = (s_ov_pick_mode == MENU_PICK_ADD) ? L"添加应用" : L"移入分组";
    menu_draw_text_fit_center(gs, GFX_FONT_LARGE, title, mg->title_cx, mg->title_cy,
        mg->pw - 2 * (mg->btn_sz + mg->pad) - mg->a, pal->text_r, pal->text_g, pal->text_b);
    menu_draw_header_btn(gs, mg->rx, mg->ry, mg->rw, mg->rh, NULL, 1,
        s_ov_pressed == MENU_HIT_RIGHT_BTN, pal);

    int32_t scroll_max = menu_overlay_scroll_max(gs);
    s_ov_scroll.scroll_px = menu_i32_clamp(s_ov_scroll.scroll_px, 0, scroll_max);
    int32_t scroll = s_ov_scroll.scroll_px;

    Ui_App_Menu_Geometry g;
    menu_geometry(gs->gfx, &g);
    int32_t row_h = mg->list_row_h;
    int32_t rows = 0;
    char gids[UI_MENU_GROUP_MAX][UI_MENU_GID_MAX];
    int32_t items[UI_MENU_TOP_MAX];
    int32_t ngids = 0, nitems = 0;
    if (s_ov_pick_mode == MENU_PICK_ADD) {
        nitems = menu_pick_add_items(items, UI_MENU_TOP_MAX);
        rows = nitems;
    }
    else {
        ngids = menu_pick_target_gids(gids, UI_MENU_GROUP_MAX);
        rows = ngids + 1;
    }

    if (rows == 0) {
        const wchar_t *msg = L"没有可添加的应用";
        menu_draw_text_fit_center(gs, GFX_FONT_MEDIUM, msg, mg->x0 + mg->w / 2,
            mg->y0 + mg->h / 2, mg->w, pal->muted_r, pal->muted_g, pal->muted_b);
    }
    else {
        int32_t icon_clip[4] = { mg->x0, mg->y0, mg->w, mg->h };
        gfx_set_clip(gs->gfx, mg->x0, mg->y0, mg->w, mg->h);
        int32_t first_row = scroll / row_h;
        int32_t vis_rows = mg->h / row_h;
        if (vis_rows < 1) vis_rows = 1;
        for (int32_t row = first_row; row <= first_row + vis_rows && row < rows; row++) {
            int32_t y0 = mg->y0 + row * row_h - scroll;
            if (y0 >= mg->y0 + mg->h) break;
            if (y0 + row_h <= mg->y0) continue;
            int32_t pressed = (s_ov_pressed == MENU_HIT_PICK_BASE + row);
            if (pressed) {
                gfx_draw_rectangle(gs->gfx, (uint32_t)mg->x0, (uint32_t)y0,
                    (uint32_t)mg->w, (uint32_t)(row_h - 1), pal->hover_r, pal->hover_g, pal->hover_b, 1);
            }
            int32_t icon_sz = 2 * mg->a;
            if (icon_sz > row_h - 2) icon_sz = row_h - 2;
            if (icon_sz < 8) icon_sz = 8;
            int32_t icon_cx = mg->x0 + icon_sz / 2 + mg->a / 3;
            int32_t cy = y0 + row_h / 2;
            int32_t text_x = icon_cx + icon_sz / 2 + mg->a / 3;
            int32_t text_max_w = mg->x0 + mg->w - text_x - mg->a / 2;
            if (text_max_w < 1) text_max_w = 1;

            if (s_ov_pick_mode == MENU_PICK_ADD) {
                if (row >= nitems) continue;
                int32_t ii = items[row];
                const Ui_App_Menu_Item *item = (ii >= 0 && ii < s_menu_item_num) ? &s_menu_items[ii] : NULL;
                if (item == NULL) continue;
                const char *path = item->icon_path[0] ? item->icon_path : UI_APP_MENU_DEFAULT_ICON;
                ui_icon_draw_centered_scaled_clip(gs->gfx, path, icon_cx, cy,
                    icon_sz, icon_sz, mg->a / 6, icon_clip);
                menu_draw_text_fit_left(gs, GFX_FONT_MEDIUM, item->title, text_x, cy, text_max_w,
                    pal->text_r, pal->text_g, pal->text_b);
            }
            else {
                if (row < ngids) {
                    int32_t gi = ui_menu_layout_find_group(&s_menu_layout, gids[row]);
                    const Ui_Menu_Group *mgp = (gi >= 0) ? &s_menu_layout.groups[gi] : NULL;
                    // 小文件夹图标底板
                    int32_t tx = icon_cx - icon_sz / 2;
                    int32_t ty = cy - icon_sz / 2;
                    uint8_t tr, tg, tb, br, bg, bb;
                    if (gs->ui_color_style == UI_COLOR_LIGHT) {
                        tr = 0xe8; tg = 0xf0; tb = 0xfa; br = 0xb9; bg = 0xcd; bb = 0xe8;
                    }
                    else {
                        tr = 0x22; tg = 0x2e; tb = 0x46; br = 0x3d; bg = 0x52; bb = 0x78;
                    }
                    int32_t rr = icon_sz / 4;
                    if (rr < 2) rr = 2;
                    gfx_draw_rounded_rectangle(gs->gfx, tx - 1, ty - 1, icon_sz + 2, icon_sz + 2,
                        rr + 1, rr + 1, rr + 1, rr + 1, br, bg, bb, 1);
                    gfx_draw_rounded_rectangle(gs->gfx, tx, ty, icon_sz, icon_sz,
                        rr, rr, rr, rr, tr, tg, tb, 1);
                    menu_draw_text_fit_left(gs, GFX_FONT_MEDIUM, mgp ? mgp->name : L"分组",
                        text_x, cy, text_max_w, pal->text_r, pal->text_g, pal->text_b);
                    // 右侧成员数（存活成员）
                    int32_t vi = menu_group_view_find(gids[row]);
                    int32_t cnt = (vi >= 0) ? s_menu_group_views[vi].item_count : 0;
                    wchar_t num[12];
                    swprintf(num, sizeof(num) / sizeof(num[0]), L"%d", (int)cnt);
                    menu_draw_text_fit_center(gs, GFX_FONT_SMALL, num,
                        mg->x0 + mg->w - mg->a, cy, mg->a * 2,
                        pal->muted_r, pal->muted_g, pal->muted_b);
                }
                else {
                    // ＋ 新建分组
                    menu_draw_text_fit_left(gs, GFX_FONT_MEDIUM, L"＋ 新建分组",
                        mg->x0 + mg->a / 2, cy, mg->w - mg->a,
                        pal->accent_r, pal->accent_g, pal->accent_b);
                }
            }
            if (row + 1 < rows) {
                gfx_draw_line(gs->gfx, mg->x0, y0 + row_h - 1, mg->x0 + mg->w - 1, y0 + row_h - 1,
                    pal->divider_r, pal->divider_g, pal->divider_b, 1);
            }
        }
        gfx_reset_clip(gs->gfx);
    }

    if (scroll_max > 0) {
        menu_draw_scrollbar_v(gs, mg->px + mg->pw - 2, mg->y0, mg->h, scroll,
            rows * row_h, pal);
    }
}

static void menu_overlay_draw_panel(Global_State *gs) {
    Menu_Overlay_Palette pal;
    menu_overlay_palette(gs, &pal);
    if (s_ov_kind == MENU_OV_GROUP) {
        Ui_Menu_Modal_Geo mg;
        menu_modal_geo(gs, &mg);
        menu_overlay_draw_group(gs, &mg, &pal);
    }
    else if (s_ov_kind == MENU_OV_SHEET) {
        int32_t pressed = (s_ov_pressed >= MENU_HIT_SHEET_BASE)
            ? (s_ov_pressed - MENU_HIT_SHEET_BASE) : -1;
        menu_ctx_set_pressed(&s_ctx_menu, pressed);
        menu_ctx_draw(gs, &s_ctx_menu, &pal);
    }
    else if (s_ov_kind == MENU_OV_PICK) {
        Ui_Menu_Modal_Geo mg;
        menu_modal_geo(gs, &mg);
        menu_overlay_draw_picker(gs, &mg, &pal);
    }
}

// 长按弹出上下文菜单且手指仍按住未拖动时：在上下文菜单上方显示操作提示。
// 只在 s_ov_swallow_touch && s_drag_cand.active 期间绘制；拖动/抬起后消失。
static void menu_draw_drag_hint(Global_State *gs, const Menu_Overlay_Palette *pal) {
    Ui_App_Menu_Geometry g;
    menu_geometry(gs->gfx, &g);
    int32_t a = g.font_px > 0 ? g.font_px : 12;
    int32_t W = (int32_t)gs->gfx->width;
    int32_t H = (int32_t)gs->gfx->height;
    int32_t margin = a / 2;
    if (margin < 2) margin = 2;
    int32_t padx = a / 2;
    if (padx < 4) padx = 4;
    int32_t pady = a / 4;
    if (pady < 2) pady = 2;
    int32_t max_text_w = W - 2 * margin - 2 * padx - 2;
    if (max_text_w < 1) max_text_w = 1;
    wchar_t buf[40];
    menu_text_fit(GFX_FONT_MEDIUM, L"继续拖动可调整顺序", buf,
                  (int32_t)(sizeof(buf) / sizeof(buf[0])), max_text_w);
    int32_t tw = gfx_font_measure_text(GFX_FONT_MEDIUM, buf);
    int32_t w = tw + 2 * padx;
    if (w > W - 2 * margin) w = W - 2 * margin;
    int32_t line_h = g.line_h > 0 ? g.line_h : a;
    int32_t h = line_h + 2 * pady;
    Ui_Main_Menu_Context_Geom cg;
    menu_ctx_geom(gs, &s_ctx_menu, &cg);
    int32_t x = (W - w) / 2;
    int32_t y = cg.py - margin - h; // 贴在上下文菜单面板上方
    if (y < margin) y = margin;
    if (y + h > H - margin) y = H - margin - h;
    if (y < 0) y = 0;
    int32_t r = h / 2;
    if (r < 3) r = 3;
    gfx_draw_rounded_rectangle(gs->gfx, x - 1, y - 1, w + 2, h + 2, r + 1, r + 1, r + 1, r + 1,
        pal->accent_r, pal->accent_g, pal->accent_b, 1);
    gfx_draw_rounded_rectangle(gs->gfx, x, y, w, h, r, r, r, r,
        pal->panel_r, pal->panel_g, pal->panel_b, 1);
    gfx_font_draw_text_centered(gs->gfx, GFX_FONT_MEDIUM, buf, x + w / 2, y + h / 2,
        pal->text_r, pal->text_g, pal->text_b, 1);
}

// 整屏叠加：底层已画好后调用：面板外压暗 + 面板
static void menu_overlay_draw_over(Global_State *gs) {
    if (s_ov_kind == MENU_OV_CONFIRM) {
        // 通用确认模态框自带描边/底色/按钮与推屏（与退出确认等共用同一视觉）
        ui_confirm_modal_draw(gs, &s_ov_confirm_modal);
        return;
    }
    Menu_Overlay_Palette pal;
    menu_overlay_palette(gs, &pal);
    // 合理堆叠：子浮层（上下文菜单 / 添加选择器）打开且父分组仍在时，先把分组层
    // 画在底层主菜单之上，再在该层上压暗并画子浮层；全部按需重绘，无帧缓冲快照。
    menu_parent_group_draw(gs, &pal);
    int32_t px = 0, py = 0, pw = 0, ph = 0;
    if (s_ov_kind == MENU_OV_GROUP || s_ov_kind == MENU_OV_PICK) {
        Ui_Menu_Modal_Geo mg;
        menu_modal_geo(gs, &mg);
        px = mg.px - mg.border_w; py = mg.py - mg.border_w;
        pw = mg.pw + 2 * mg.border_w; ph = mg.ph + 2 * mg.border_w;
    }
    else if (s_ov_kind == MENU_OV_SHEET) {
        Ui_Main_Menu_Context_Geom cg;
        menu_ctx_geom(gs, &s_ctx_menu, &cg);
        px = cg.px - cg.border_w; py = cg.py - cg.border_w;
        pw = cg.pw + 2 * cg.border_w; ph = cg.ph + 2 * cg.border_w;
    }
    if (pw > 0 && ph > 0) menu_dim_outside_panel(gs, px, py, pw, ph, &pal);
    menu_overlay_draw_panel(gs);
    // 长按菜单弹出后手指仍按住且未拖动：在上下文菜单上方提示“继续拖动可调整顺序”
    if (s_ov_kind == MENU_OV_SHEET && s_ov_swallow_touch
        && s_drag_cand.active && !s_drag.active) {
        menu_draw_drag_hint(gs, &pal);
    }
}

static void menu_overlay_redraw_panel(Global_State *gs) {
    menu_overlay_draw_panel(gs);
    gfx_refresh(gs->gfx);
}

// 清空 overlay 状态（不绘制）
static void menu_overlay_state_clear(void) {
    s_ov_kind = MENU_OV_NONE;
    s_ov_sheet_ctx = 0;
    s_ov_group_edit = 0;
    s_ov_pick_mode = MENU_PICK_TARGET;
    s_ov_group_gid[0] = '\0';
    s_ov_app_ref[0] = '\0';
    s_ov_ret_gid[0] = '\0';
    s_ov_ret_edit = 0;
    s_ov_saved_group_scroll = 0;
    s_ov_down_target = MENU_HIT_NONE;
    s_ov_pressed = 0;
    s_ov_swallow_touch = 0;
    s_ov_confirm_modal.armed = UI_CONFIRM_BTN_NONE;
    memset(&s_ov_scroll, 0, sizeof(s_ov_scroll));
    menu_ctx_init(&s_ctx_menu, L"");
    menu_lp_reset(&s_base_lp);
    menu_lp_reset(&s_ov_lp);
    memset(&s_drag_cand, 0, sizeof(s_drag_cand));
    memset(&s_drag, 0, sizeof(s_drag));
}

static void menu_overlay_reset_all(void) {
    menu_overlay_state_clear();
}

static void menu_overlay_begin(Key_Event *ke, Global_State *gs) {
    // 只复位触摸/惯性；保留 caller 已设好的 overlay 状态
    s_ov_down_target = MENU_HIT_NONE;
    s_ov_pressed = 0;
    s_ov_scroll.touch_active = 0;
    s_ov_scroll.touch_is_dragging = 0;
    s_ov_scroll.fling_velocity = 0.0f;
    s_app_menu_scroll.fling_velocity = 0.0f;
    menu_lp_reset(&s_base_lp);
    menu_lp_reset(&s_ov_lp);
    ui_main_menu_draw(ke, gs, 1);
}

static void menu_overlay_close_base(Key_Event *ke, Global_State *gs) {
    menu_overlay_state_clear();
    ui_main_menu_draw(ke, gs, 1);
}

static void menu_overlay_open_group(Key_Event *ke, Global_State *gs, const char *gid, int32_t edit, int32_t keep_scroll) {
    if (menu_group_view_find(gid) < 0) {
        menu_overlay_close_base(ke, gs);
        return;
    }
    int32_t sc = keep_scroll ? s_ov_scroll.scroll_px : 0;
    menu_overlay_state_clear();
    s_ov_kind = MENU_OV_GROUP;
    strncpy(s_ov_group_gid, gid, sizeof(s_ov_group_gid) - 1);
    s_ov_group_edit = edit ? 1 : 0;
    s_ov_scroll.scroll_px = sc;
    menu_overlay_begin(ke, gs);
}

static void menu_overlay_open_sheet(Key_Event *ke, Global_State *gs, int32_t ctx, const char *gid, const char *ref) {
    int32_t saved_group_scroll = s_ov_saved_group_scroll;
    char ret_gid[UI_MENU_GID_MAX];
    int32_t ret_edit = s_ov_ret_edit;
    memcpy(ret_gid, s_ov_ret_gid, sizeof(ret_gid));
    menu_overlay_state_clear();
    s_ov_kind = MENU_OV_SHEET;
    s_ov_sheet_ctx = ctx;
    if (gid != NULL) strncpy(s_ov_group_gid, gid, sizeof(s_ov_group_gid) - 1);
    if (ref != NULL) strncpy(s_ov_app_ref, ref, sizeof(s_ov_app_ref) - 1);
    // 分组内子浮层：记住返回分组态的滚动位置（只对 GROUP_APP 上下文生效）
    if (ctx == MENU_SHEET_GROUP_APP) {
        memcpy(s_ov_ret_gid, ret_gid, sizeof(s_ov_ret_gid));
        s_ov_ret_edit = ret_edit;
        s_ov_saved_group_scroll = saved_group_scroll;
    }
    menu_ctx_build_for(&s_ctx_menu, ctx, s_ov_group_gid, s_ov_app_ref);
    menu_overlay_begin(ke, gs);
}

// 从分组模态框（浏览态长按 / 编辑态点按或长按）打开的动作面板：
// 先记住当前滚动位置与返回模式（0=浏览态，1=编辑态），关闭/移出后回原态
static void menu_open_sheet_from_group(Key_Event *ke, Global_State *gs, const char *gid,
                                       const char *ref, int32_t edit_mode) {
    s_ov_saved_group_scroll = s_ov_scroll.scroll_px;
    strncpy(s_ov_ret_gid, gid, sizeof(s_ov_ret_gid) - 1);
    s_ov_ret_gid[sizeof(s_ov_ret_gid) - 1] = '\0';
    s_ov_ret_edit = edit_mode ? 1 : 0;
    menu_overlay_open_sheet(ke, gs, MENU_SHEET_GROUP_APP, gid, ref);
}

// 打开分组内第 idx 个 App 的上下文菜单（浏览态长按 / 编辑态点按或长按共用）
static int32_t menu_overlay_open_group_app_menu(Key_Event *ke, Global_State *gs, int32_t idx) {
    int32_t vi = menu_group_view_find(s_ov_group_gid);
    if (vi < 0) return 0;
    Ui_Menu_Group_View *gv = &s_menu_group_views[vi];
    if (idx < 0 || idx >= gv->item_count) return 0;
    int32_t ii = gv->item_index[idx];
    if (ii < 0 || ii >= s_menu_item_num) return 0;
    char gid[UI_MENU_GID_MAX];
    char ref[UI_MENU_REF_MAX];
    strncpy(gid, s_ov_group_gid, sizeof(gid) - 1);
    gid[sizeof(gid) - 1] = '\0';
    strncpy(ref, s_menu_items[ii].ref, sizeof(ref) - 1);
    ref[sizeof(ref) - 1] = '\0';
    int32_t edit_mode = s_ov_group_edit ? 1 : 0;
    int32_t group_scroll = s_ov_scroll.scroll_px;
    int32_t start_x = s_ov_scroll.touch_start_x;
    int32_t start_y = s_ov_scroll.touch_start_y;
    int32_t held = ke->is_touching ? 1 : 0;
    menu_open_sheet_from_group(ke, gs, gid, ref, edit_mode);
    if (held) {
        memset(&s_drag_cand, 0, sizeof(s_drag_cand));
        s_drag_cand.active = 1;
        s_drag_cand.is_group = 1;
        memcpy(s_drag_cand.ref, ref, sizeof(s_drag_cand.ref));
        memcpy(s_drag_cand.group_gid, gid, sizeof(s_drag_cand.group_gid));
        s_drag_cand.group_edit = edit_mode;
        s_drag_cand.group_scroll = group_scroll;
        s_drag_cand.start_x = start_x;
        s_drag_cand.start_y = start_y;
        s_ov_swallow_touch = 1;
        // 候选/提示已就绪：补一次重绘把“继续拖动可调整顺序”提示画出来
        ui_main_menu_draw(ke, gs, 1);
    }
    return 1;
}

static void menu_overlay_open_sheet_top(Key_Event *ke, Global_State *gs, int32_t top_index) {
    if (top_index < 0 || top_index >= s_menu_top_num) return;
    const Ui_Menu_Top_View *tv = &s_menu_top[top_index];
    s_ov_ret_gid[0] = '\0';
    s_ov_ret_edit = 0;
    s_ov_saved_group_scroll = 0;
    if (tv->kind == UI_MENU_TOP_GROUP) {
        if (tv->index < 0 || tv->index >= s_menu_group_view_num) return;
        menu_overlay_open_sheet(ke, gs, MENU_SHEET_TOP_GROUP, s_menu_group_views[tv->index].gid, NULL);
    }
    else {
        if (tv->index < 0 || tv->index >= s_menu_item_num) return;
        menu_overlay_open_sheet(ke, gs, MENU_SHEET_TOP_APP, NULL, s_menu_items[tv->index].ref);
    }
}

static void menu_overlay_open_picker(Key_Event *ke, Global_State *gs, int32_t mode) {
    char ret_gid[UI_MENU_GID_MAX];
    int32_t ret_edit = s_ov_ret_edit;
    int32_t saved_scroll = s_ov_saved_group_scroll;
    char app_ref[UI_MENU_REF_MAX];
    char group_gid[UI_MENU_GID_MAX];
    memcpy(ret_gid, s_ov_ret_gid, sizeof(ret_gid));
    memcpy(app_ref, s_ov_app_ref, sizeof(app_ref));
    memcpy(group_gid, s_ov_group_gid, sizeof(group_gid));
    int32_t ctx = s_ov_sheet_ctx;
    menu_overlay_state_clear();
    s_ov_kind = MENU_OV_PICK;
    s_ov_pick_mode = mode;
    memcpy(s_ov_app_ref, app_ref, sizeof(s_ov_app_ref));
    if (mode == MENU_PICK_ADD) {
        // group_gid 为目标分组；返回分组编辑态
        memcpy(s_ov_group_gid, group_gid, sizeof(s_ov_group_gid));
        memcpy(s_ov_ret_gid, group_gid, sizeof(s_ov_ret_gid));
        s_ov_ret_edit = 1;
        s_ov_saved_group_scroll = saved_scroll;
    }
    else {
        // 目标分组选择：从分组内移出时保留返回分组编辑态
        memcpy(s_ov_ret_gid, ret_gid, sizeof(s_ov_ret_gid));
        s_ov_ret_edit = ret_edit;
        s_ov_saved_group_scroll = saved_scroll;
        s_ov_sheet_ctx = ctx;
    }
    menu_overlay_begin(ke, gs);
}

static void menu_overlay_open_confirm(Key_Event *ke, Global_State *gs, const char *gid) {
    menu_overlay_state_clear();
    s_ov_kind = MENU_OV_CONFIRM;
    strncpy(s_ov_group_gid, gid, sizeof(s_ov_group_gid) - 1);
    s_ov_group_gid[sizeof(s_ov_group_gid) - 1] = '\0';
    int32_t gi = ui_menu_layout_find_group(&s_menu_layout, gid);
    const wchar_t *gname = (gi >= 0) ? s_menu_layout.groups[gi].name : L"";
    swprintf(s_ov_confirm_body, sizeof(s_ov_confirm_body) / sizeof(s_ov_confirm_body[0]),
             L"解散「%ls」？应用回主菜单", gname);
    // 通用确认模态框：按钮为项目统一的「确认」/「留下」（确认 = 解散，留下 = 取消）
    ui_confirm_modal_init(&s_ov_confirm_modal, L"解散分组", s_ov_confirm_body, 0);
    menu_overlay_begin(ke, gs);
}

static void menu_overlay_open_rename(Key_Event *ke, Global_State *gs, const char *gid) {
    int32_t gi = ui_menu_layout_find_group(&s_menu_layout, gid);
    if (gi < 0) return;
    Widget_Input_State *in = gs->w_input_main;
    if (in == NULL) { menu_overlay_close_base(ke, gs); return; }
    menu_overlay_state_clear();
    s_ov_kind = MENU_OV_RENAME;
    strncpy(s_ov_group_gid, gid, sizeof(s_ov_group_gid) - 1);
    s_ov_down_target = MENU_HIT_NONE;
    s_ov_pressed = 0;
    ui_widget_input_init(ke, gs, in, (wchar_t *)L"重命名分组");
    const wchar_t *name = s_menu_layout.groups[gi].name;
    for (int32_t i = 0; name[i] != L'\0'; i++) insert_char(in, name[i]);
    in->cursor_pos = (int32_t)in->textarea.length - 1;
    in->desired_x = -1;
    ui_draw_input_buffer(ke, gs, in);
}

// ===============================================================================
// 长按拖动排序（顶层格子 / 分组内图标）
//
// 交互：长按仍先按既有逻辑在阈值处弹出上下文菜单；若手指仍按住并继续移动超过
// 按逻辑分辨率缩放的晋级阈值（menu_drag_promote_threshold），则撤回菜单进入拖动排序：
// 图标跟随手指浮动，经过的
// 目标位置实时调整顺序（只改内存模型，松手时统一保存），到屏幕上下边缘自动滚动。
// 顶层在 s_menu_top 上换序（保留配置中的休眠引用），分组内按组内成员顺序换序。
// ===============================================================================
static int32_t menu_drag_find_top_index(void) {
    for (int32_t i = 0; i < s_menu_top_num; i++) {
        if (s_drag.top_kind == UI_MENU_TOP_GROUP) {
            if (s_menu_top[i].kind != UI_MENU_TOP_GROUP) continue;
            int32_t vi = s_menu_top[i].index;
            if (vi >= 0 && vi < s_menu_group_view_num
                && strcmp(s_menu_group_views[vi].gid, s_drag.ref) == 0) return i;
        }
        else {
            if (s_menu_top[i].kind != UI_MENU_TOP_APP) continue;
            int32_t ii = s_menu_top[i].index;
            if (ii >= 0 && ii < s_menu_item_num
                && strcmp(s_menu_items[ii].ref, s_drag.ref) == 0) return i;
        }
    }
    return -1;
}

static int32_t menu_drag_find_top_group_index(const char *gid) {
    if (gid == NULL || gid[0] == '\0') return -1;
    for (int32_t i = 0; i < s_menu_top_num; i++) {
        if (s_menu_top[i].kind != UI_MENU_TOP_GROUP) continue;
        int32_t vi = s_menu_top[i].index;
        if (vi >= 0 && vi < s_menu_group_view_num
            && strcmp(s_menu_group_views[vi].gid, gid) == 0) return i;
    }
    return -1;
}

static int32_t menu_drag_find_group_index(const Ui_Menu_Group_View *gv) {
    if (gv == NULL) return -1;
    for (int32_t i = 0; i < gv->item_count; i++) {
        int32_t ii = gv->item_index[i];
        if (ii >= 0 && ii < s_menu_item_num && strcmp(s_menu_items[ii].ref, s_drag.ref) == 0) return i;
    }
    return -1;
}

// 按当前手指位置更新自动滚动与顺序；返回 1 = 画面需要重绘（滚动或顺序有变化）
static int32_t menu_drag_update(Global_State *gs) {
    if (!s_drag.active) return 0;
    int32_t changed = 0;

    if (s_drag.is_group) {
        int32_t vi = menu_group_view_find(s_drag.group_gid);
        if (vi < 0) return 0;
        Ui_Menu_Modal_Geo mg;
        menu_modal_geo(gs, &mg);
        int32_t scroll_max = menu_group_scroll_max_for(gs, s_drag.group_gid);
        if (s_ov_scroll.scroll_px > scroll_max) { s_ov_scroll.scroll_px = scroll_max; changed = 1; }
        if (s_ov_scroll.scroll_px < 0) { s_ov_scroll.scroll_px = 0; changed = 1; }

        // 上下边缘自动滚动
        int32_t fx = s_drag.finger_x, fy = s_drag.finger_y;
        if (fx >= mg.x0 && fx < mg.x0 + mg.w) {
            int32_t margin = mg.cell_h / 3;
            int32_t step = mg.cell_h / 6;
            if (step < 2) step = 2;
            if (fy < mg.y0 + margin && s_ov_scroll.scroll_px > 0) {
                s_ov_scroll.scroll_px -= step;
                if (s_ov_scroll.scroll_px < 0) s_ov_scroll.scroll_px = 0;
                changed = 1;
            }
            else if (fy >= mg.y0 + mg.h - margin && s_ov_scroll.scroll_px < scroll_max) {
                s_ov_scroll.scroll_px += step;
                if (s_ov_scroll.scroll_px > scroll_max) s_ov_scroll.scroll_px = scroll_max;
                changed = 1;
            }
        }

        Ui_Menu_Group_View *gv = &s_menu_group_views[vi];
        int32_t n = gv->item_count;
        if (n <= 1) return changed;
        int32_t x = menu_i32_clamp(s_drag.finger_x, mg.x0, mg.x0 + mg.w - 1);
        int32_t y = menu_i32_clamp(s_drag.finger_y, mg.y0, mg.y0 + mg.h - 1);
        int32_t col = (x - mg.x0) / mg.cell_w;
        col = menu_i32_clamp(col, 0, 2);
        int32_t row = (y - mg.y0 + s_ov_scroll.scroll_px) / mg.cell_h;
        int32_t target = row * 3 + col;
        target = menu_i32_clamp(target, 0, n - 1);
        int32_t src = menu_drag_find_group_index(gv);
        if (src >= 0 && target != src) {
            const char *anchor_ref = NULL;
            int32_t anchor_ii = -1;
            if (target < n - 1) {
                int32_t cnt = 0;
                for (int32_t i = 0; i < n; i++) {
                    if (i == src) continue;
                    if (cnt == target) { anchor_ii = gv->item_index[i]; break; }
                    cnt++;
                }
                if (anchor_ii >= 0 && anchor_ii < s_menu_item_num) anchor_ref = s_menu_items[anchor_ii].ref;
            }
            if (target == n - 1 || anchor_ref != NULL) {
                if (ui_menu_layout_move_group_member_before(&s_menu_layout, s_drag.group_gid,
                                                            s_drag.ref, anchor_ref) == 0) {
                    menu_layout_resolve();
                    changed = 1;
                    s_drag.changed = 1;
                }
            }
        }
        return changed;
    }

    Ui_App_Menu_Geometry g;
    menu_geometry(gs->gfx, &g);
    // 上下边缘自动滚动（仅左侧滚动区触发）
    if (s_drag.finger_x >= g.scroll_x0 && s_drag.finger_x < g.scroll_x0 + g.scroll_w) {
        int32_t margin = g.scroll_cell_h / 3;
        int32_t step = g.scroll_cell_h / 6;
        if (step < 2) step = 2;
        if (s_drag.finger_y < g.scroll_y0 + margin && s_app_menu_scroll.scroll_px > 0) {
            s_app_menu_scroll.scroll_px -= step;
            if (s_app_menu_scroll.scroll_px < 0) s_app_menu_scroll.scroll_px = 0;
            changed = 1;
        }
        else if (s_drag.finger_y >= g.scroll_y0 + g.scroll_h - margin
                 && s_app_menu_scroll.scroll_px < g.max_scroll_px) {
            s_app_menu_scroll.scroll_px += step;
            if (s_app_menu_scroll.scroll_px > g.max_scroll_px) s_app_menu_scroll.scroll_px = g.max_scroll_px;
            changed = 1;
        }
    }
    if (s_menu_top_num <= 1) return changed;
    int32_t x = menu_i32_clamp(s_drag.finger_x, g.scroll_x0, g.scroll_x0 + g.scroll_w - 1);
    int32_t y = menu_i32_clamp(s_drag.finger_y, g.scroll_y0, g.scroll_y0 + g.scroll_h - 1);
    int32_t col = (x - g.scroll_x0) / g.cell_w;
    col = menu_i32_clamp(col, 0, UI_APP_MENU_SCROLL_COLS - 1);
    int32_t row = (y - g.scroll_y0 + s_app_menu_scroll.scroll_px) / g.scroll_cell_h;
    int32_t target = row * UI_APP_MENU_SCROLL_COLS + col;
    target = menu_i32_clamp(target, 0, s_menu_top_num - 1);

    // 顶层 App 拖到分组格上：悬停高亮分组，冻结顶层换序，松手移入该分组
    if (s_drag.top_kind == UI_MENU_TOP_APP && s_menu_top[target].kind == UI_MENU_TOP_GROUP) {
        int32_t vi = s_menu_top[target].index;
        if (vi >= 0 && vi < s_menu_group_view_num) {
            const char *gid = s_menu_group_views[vi].gid;
            // 目标分组已满：不视为可移入目标（按普通换序处理）
            int32_t mgi = ui_menu_layout_find_group(&s_menu_layout, gid);
            int32_t full = (mgi >= 0 && s_menu_layout.groups[mgi].member_count >= UI_MENU_GROUP_MEMBER_MAX) ? 1 : 0;
            if (!full) {
                if (strcmp(s_drag.group_target_gid, gid) != 0) {
                    strncpy(s_drag.group_target_gid, gid, sizeof(s_drag.group_target_gid) - 1);
                    s_drag.group_target_gid[sizeof(s_drag.group_target_gid) - 1] = '\0';
                    changed = 1;
                }
                return changed;
            }
        }
    }
    // 离开分组格：清除移入目标高亮，恢复正常换序
    if (s_drag.group_target_gid[0] != '\0') {
        s_drag.group_target_gid[0] = '\0';
        changed = 1;
    }
    int32_t src = menu_drag_find_top_index();
    if (src >= 0 && target != src) {
        int32_t anchor_kind = 0;
        const char *anchor_ref = NULL;
        int32_t anchor_top = -1;
        if (target < s_menu_top_num - 1) {
            int32_t cnt = 0;
            for (int32_t i = 0; i < s_menu_top_num; i++) {
                if (i == src) continue;
                if (cnt == target) { anchor_top = i; break; }
                cnt++;
            }
        }
        if (anchor_top >= 0 && anchor_top < s_menu_top_num) {
            const Ui_Menu_Top_View *av = &s_menu_top[anchor_top];
            if (av->kind == UI_MENU_TOP_GROUP) {
                if (av->index >= 0 && av->index < s_menu_group_view_num) {
                    anchor_kind = UI_MENU_TOP_GROUP;
                    anchor_ref = s_menu_group_views[av->index].gid;
                }
            }
            else {
                if (av->index >= 0 && av->index < s_menu_item_num) {
                    anchor_kind = UI_MENU_TOP_APP;
                    anchor_ref = s_menu_items[av->index].ref;
                }
            }
        }
        if (target == s_menu_top_num - 1 || anchor_ref != NULL) {
            if (ui_menu_layout_move_top_before(&s_menu_layout, s_drag.top_kind, s_drag.ref,
                                               anchor_kind, anchor_ref) == 0) {
                menu_layout_resolve();
                changed = 1;
                s_drag.changed = 1;
            }
        }
    }
    return changed;
}

static void menu_drag_begin_from_cand(Key_Event *ke, Global_State *gs) {
    if (!s_drag_cand.active) return;
    Ui_Main_Menu_DragCand cand = s_drag_cand;
    menu_overlay_state_clear(); // 清掉上下文菜单，清空 cand/drag，再按候选重建拖动状态
    s_drag_cand.active = 0;
    s_ov_swallow_touch = 0;
    if (cand.is_group) {
        s_ov_kind = MENU_OV_GROUP;
        strncpy(s_ov_group_gid, cand.group_gid, sizeof(s_ov_group_gid) - 1);
        s_ov_group_gid[sizeof(s_ov_group_gid) - 1] = '\0';
        s_ov_group_edit = cand.group_edit ? 1 : 0;
        s_ov_scroll.scroll_px = cand.group_scroll;
        s_ov_down_target = MENU_HIT_NONE;
        s_ov_pressed = 0;
    }
    else {
        // 确保模型包含当前所有顶层 App（首次拖动前物化默认布局 / 补上热插拔新 App）
        menu_layout_ensure_explicit_top();
        menu_layout_resolve();
    }
    memset(&s_drag, 0, sizeof(s_drag));
    s_drag.active = 1;
    s_drag.is_group = cand.is_group ? 1 : 0;
    s_drag.top_kind = cand.top_kind;
    memcpy(s_drag.ref, cand.ref, sizeof(s_drag.ref));
    memcpy(s_drag.group_gid, cand.group_gid, sizeof(s_drag.group_gid));
    s_drag.group_edit = cand.group_edit ? 1 : 0;
    s_drag.finger_x = ke->touch_x;
    s_drag.finger_y = ke->touch_y;
    s_drag.last_x = ke->touch_x;
    s_drag.last_y = ke->touch_y;
    s_drag.changed = 0;
    (void)menu_drag_update(gs);
    ui_main_menu_draw(ke, gs, 1);
}

static void menu_drag_event(Key_Event *ke, Global_State *gs) {
    if (!s_drag.active) return;
    int32_t moved = 0;
    if (ke->touch_x != s_drag.last_x || ke->touch_y != s_drag.last_y) {
        s_drag.finger_x = ke->touch_x;
        s_drag.finger_y = ke->touch_y;
        s_drag.last_x = ke->touch_x;
        s_drag.last_y = ke->touch_y;
        moved = 1;
    }
    int32_t changed = menu_drag_update(gs);

    // 松手结算：悬停分组则移入分组，否则有改序才落盘；最后回到原层级
    if ((ke->touch_edge & TOUCH_EDGE_UP) || !ke->is_touching) {
        int32_t dropped_into_group = 0;
        if (s_drag.group_target_gid[0] != '\0' && s_drag.top_kind == UI_MENU_TOP_APP) {
            if (ui_menu_layout_move_app_to_group(&s_menu_layout, s_drag.ref,
                                                 s_drag.group_target_gid) == 0) {
                menu_layout_changed(gs);
                dropped_into_group = 1;
            }
            else {
                printf("[main-menu] 拖入分组失败（分组已满或不存在）\n");
            }
        }
        if (!dropped_into_group && s_drag.changed) {
            menu_layout_changed(gs);
        }
        s_drag.active = 0;
        s_drag.changed = 0;
        s_drag.group_target_gid[0] = '\0';
        s_ov_swallow_touch = 0;
        s_drag_cand.active = 0;
        menu_lp_reset(&s_base_lp);
        menu_lp_reset(&s_ov_lp);
        if (s_ov_kind == MENU_OV_GROUP) {
            s_ov_scroll.scroll_px = menu_i32_clamp(s_ov_scroll.scroll_px, 0, menu_overlay_scroll_max(gs));
            s_ov_down_target = MENU_HIT_NONE;
            s_ov_pressed = 0;
        }
        ui_main_menu_draw(ke, gs, 1);
        return;
    }
    if (moved || changed) {
        ui_main_menu_draw(ke, gs, 1);
    }
}

// 拖动中的视觉：目标格强调框 + 跟随手指的浮动图标卡片（全部自绘，无额外位图缓存）
static void menu_draw_rect_outline(Global_State *gs, int32_t x, int32_t y, int32_t w, int32_t h,
                                   int32_t inset, int32_t thick, uint8_t r, uint8_t g, uint8_t b) {
    int32_t x0 = x + inset, y0 = y + inset;
    int32_t x1 = x + w - 1 - inset, y1 = y + h - 1 - inset;
    if (x1 <= x0 || y1 <= y0) return;
    for (int32_t t = 0; t < thick; t++) {
        gfx_draw_line(gs->gfx, x0 + t, y0 + t, x1 - t, y0 + t, r, g, b, 1);
        gfx_draw_line(gs->gfx, x0 + t, y1 - t, x1 - t, y1 - t, r, g, b, 1);
        gfx_draw_line(gs->gfx, x0 + t, y0 + t, x0 + t, y1 - t, r, g, b, 1);
        gfx_draw_line(gs->gfx, x1 - t, y0 + t, x1 - t, y1 - t, r, g, b, 1);
    }
}

static void menu_drag_draw_over(Global_State *gs) {
    if (!s_drag.active) return;
    Menu_Overlay_Palette pal;
    menu_overlay_palette(gs, &pal);
    Ui_App_Menu_Geometry g;
    menu_geometry(gs->gfx, &g);
    int32_t a = g.font_px > 0 ? g.font_px : 12;
    int32_t W = (int32_t)gs->gfx->width;
    int32_t H = (int32_t)gs->gfx->height;

    // 1) 目标槽位强调框（实时换序后拖动项当前所在格）
    if (s_drag.is_group) {
        int32_t vi = menu_group_view_find(s_drag.group_gid);
        if (vi >= 0) {
            const Ui_Menu_Group_View *gv = &s_menu_group_views[vi];
            int32_t idx = menu_drag_find_group_index(gv);
            if (idx >= 0) {
                Ui_Menu_Modal_Geo mg;
                menu_modal_geo(gs, &mg);
                int32_t col = idx % 3, row = idx / 3;
                int32_t x0 = mg.x0 + col * mg.cell_w;
                int32_t y0 = mg.y0 + row * mg.cell_h - s_ov_scroll.scroll_px;
                gfx_set_clip(gs->gfx, mg.x0, mg.y0, mg.w, mg.h);
                menu_draw_rect_outline(gs, x0, y0, mg.cell_w, mg.cell_h, 2, 2,
                    pal.accent_r, pal.accent_g, pal.accent_b);
                gfx_reset_clip(gs->gfx);
            }
        }
    }
    else {
        int32_t idx = -1;
        if (s_drag.group_target_gid[0] != '\0') {
            idx = menu_drag_find_top_group_index(s_drag.group_target_gid);
        }
        else {
            idx = menu_drag_find_top_index();
        }
        if (idx >= 0) {
            int32_t col = idx % UI_APP_MENU_SCROLL_COLS;
            int32_t row = idx / UI_APP_MENU_SCROLL_COLS;
            int32_t x0 = g.scroll_x0 + col * g.cell_w;
            int32_t y0 = g.scroll_y0 + row * g.scroll_cell_h - s_app_menu_scroll.scroll_px;
            gfx_set_clip(gs->gfx, g.scroll_x0, g.scroll_y0, g.scroll_w, g.scroll_h);
            menu_draw_rect_outline(gs, x0, y0, g.cell_w, g.scroll_cell_h, 2,
                (s_drag.group_target_gid[0] != '\0') ? 3 : 2,
                pal.accent_r, pal.accent_g, pal.accent_b);
            gfx_reset_clip(gs->gfx);
        }
    }

    // 2) 解析被拖动项的标题与图标
    const wchar_t *title = L"";
    const char *icon_path = UI_APP_MENU_DEFAULT_ICON;
    if (s_drag.is_group) {
        int32_t ii = menu_item_find_by_ref(s_drag.ref);
        if (ii >= 0) {
            if (s_menu_items[ii].title != NULL) title = s_menu_items[ii].title;
            if (s_menu_items[ii].icon_path[0] != '\0') icon_path = s_menu_items[ii].icon_path;
        }
    }
    else if (s_drag.top_kind == UI_MENU_TOP_GROUP) {
        int32_t vi = menu_group_view_find(s_drag.ref);
        if (vi >= 0) {
            const Ui_Menu_Group_View *gv = &s_menu_group_views[vi];
            title = gv->name;
            if (gv->item_count > 0) {
                int32_t ii = gv->item_index[0];
                if (ii >= 0 && ii < s_menu_item_num && s_menu_items[ii].icon_path[0] != '\0') {
                    icon_path = s_menu_items[ii].icon_path;
                }
            }
        }
    }
    else {
        int32_t ii = menu_item_find_by_ref(s_drag.ref);
        if (ii >= 0) {
            if (s_menu_items[ii].title != NULL) title = s_menu_items[ii].title;
            if (s_menu_items[ii].icon_path[0] != '\0') icon_path = s_menu_items[ii].icon_path;
        }
    }

    // 3) 浮动卡片：边框强调色 + 面板底色 + 图标 + 单行标题
    wchar_t tbuf[80];
    int32_t max_tw = W - 2 * a - 4;
    if (max_tw < 1) max_tw = 1;
    menu_text_fit(GFX_FONT_MEDIUM, title, tbuf, (int32_t)(sizeof(tbuf) / sizeof(tbuf[0])), max_tw);
    int32_t tw = gfx_font_measure_text(GFX_FONT_MEDIUM, tbuf);
    int32_t box_w = g.icon_px + a;
    if (tw + a > box_w) box_w = tw + a;
    if (box_w > W - 2) box_w = W - 2;
    int32_t box_h = g.icon_px + g.gap_px + g.line_h + a;
    int32_t gx = menu_i32_clamp(s_drag.finger_x, box_w / 2 + 1, W - box_w / 2 - 1);
    int32_t by = s_drag.finger_y - box_h - a / 2; // 优先浮在手指上方，避免被手指遮挡
    if (by < 1) by = s_drag.finger_y + a / 2;     // 顶部空间不足则改到手指下方
    by = menu_i32_clamp(by, 1, H - box_h - 1);
    int32_t bx = gx - box_w / 2;
    int32_t r = g.corner_px;
    if (r < 2) r = 2;
    gfx_draw_rounded_rectangle(gs->gfx, bx - 1, by - 1, box_w + 2, box_h + 2,
        r + 1, r + 1, r + 1, r + 1, pal.accent_r, pal.accent_g, pal.accent_b, 1);
    gfx_draw_rounded_rectangle(gs->gfx, bx, by, box_w, box_h,
        r, r, r, r, pal.panel_r, pal.panel_g, pal.panel_b, 1);
    int32_t icon_cx = gx;
    int32_t icon_cy = by + a / 2 + g.icon_px / 2;
    ui_icon_draw_centered_scaled_clip(gs->gfx, icon_path, icon_cx, icon_cy,
        g.icon_px, g.icon_px, g.corner_px, NULL);
    int32_t text_cy = by + a / 2 + g.icon_px + g.gap_px + g.line_h / 2;
    gfx_font_draw_text_centered(gs->gfx, GFX_FONT_MEDIUM, tbuf, gx, text_cy,
        pal.text_r, pal.text_g, pal.text_b, 1);

    // 顶层 App 悬停在分组上：顶部提示“松手移入「分组名」”
    if (s_drag.group_target_gid[0] != '\0') {
        int32_t vi = menu_group_view_find(s_drag.group_target_gid);
        const wchar_t *gname = (vi >= 0) ? s_menu_group_views[vi].name : L"";
        wchar_t prompt[96];
        swprintf(prompt, sizeof(prompt) / sizeof(prompt[0]), L"松手移入「%ls」", gname);
        int32_t margin = a / 2;
        if (margin < 2) margin = 2;
        int32_t padx = a / 2;
        if (padx < 4) padx = 4;
        int32_t pady = a / 4;
        if (pady < 2) pady = 2;
        int32_t max_tw = W - 2 * margin - 2 * padx - 2;
        if (max_tw < 1) max_tw = 1;
        wchar_t pbuf[96];
        menu_text_fit(GFX_FONT_MEDIUM, prompt, pbuf, (int32_t)(sizeof(pbuf) / sizeof(pbuf[0])), max_tw);
        int32_t ptw = gfx_font_measure_text(GFX_FONT_MEDIUM, pbuf);
        int32_t pw = ptw + 2 * padx;
        if (pw > W - 2 * margin) pw = W - 2 * margin;
        int32_t ph = g.line_h + 2 * pady;
        int32_t px0 = (W - pw) / 2;
        int32_t py0 = margin;
        int32_t pr = ph / 2;
        if (pr < 3) pr = 3;
        gfx_draw_rounded_rectangle(gs->gfx, px0 - 1, py0 - 1, pw + 2, ph + 2,
            pr + 1, pr + 1, pr + 1, pr + 1,
            pal.accent_r, pal.accent_g, pal.accent_b, 1);
        gfx_draw_rounded_rectangle(gs->gfx, px0, py0, pw, ph, pr, pr, pr, pr,
            pal.panel_r, pal.panel_g, pal.panel_b, 1);
        gfx_font_draw_text_centered(gs->gfx, GFX_FONT_MEDIUM, pbuf,
            px0 + pw / 2, py0 + ph / 2, pal.text_r, pal.text_g, pal.text_b, 1);
    }
}

// 子浮层取消/完成后：有返回分组则回分组编辑态（滚动位置保留），否则回主菜单
static void menu_overlay_return_or_base(Key_Event *ke, Global_State *gs) {
    char gid[UI_MENU_GID_MAX];
    memcpy(gid, s_ov_ret_gid, sizeof(gid));
    gid[sizeof(gid) - 1] = '\0';
    int32_t saved = s_ov_saved_group_scroll;
    if (gid[0] != '\0' && menu_group_view_find(gid) >= 0) {
        int32_t edit_mode = s_ov_ret_edit;
        menu_overlay_state_clear();
        s_ov_kind = MENU_OV_GROUP;
        strncpy(s_ov_group_gid, gid, sizeof(s_ov_group_gid) - 1);
        s_ov_group_edit = edit_mode ? 1 : 0;
        s_ov_scroll.scroll_px = saved;
        menu_overlay_begin(ke, gs);
        return;
    }
    menu_overlay_close_base(ke, gs);
}

static void menu_overlay_do_move_to_group(Key_Event *ke, Global_State *gs, const char *dst_gid) {
    menu_layout_ensure_explicit_top();
    if (ui_menu_layout_move_app_to_group(&s_menu_layout, s_ov_app_ref, dst_gid) == 0) {
        menu_layout_changed(gs);
        menu_overlay_close_base(ke, gs);
    }
    else {
        printf("[main-menu] 移入分组失败（容量上限或目标不存在）\n");
    }
}

static void menu_overlay_do_new_group_from_app(Key_Event *ke, Global_State *gs) {
    menu_layout_ensure_explicit_top();
    int32_t src = ui_menu_layout_group_of_app(&s_menu_layout, s_ov_app_ref);
    int32_t ok = -1;
    char new_gid[UI_MENU_GID_MAX];
    if (src >= 0) {
        char src_gid[UI_MENU_GID_MAX];
        strncpy(src_gid, s_menu_layout.groups[src].gid, sizeof(src_gid) - 1);
        src_gid[sizeof(src_gid) - 1] = '\0';
        ok = ui_menu_layout_create_group_from_group_app(&s_menu_layout, src_gid, s_ov_app_ref, new_gid);
    }
    else {
        ok = ui_menu_layout_create_group_from_top_app(&s_menu_layout, s_ov_app_ref, new_gid);
    }
    if (ok == 0) {
        menu_layout_changed(gs);
        menu_overlay_close_base(ke, gs);
    }
    else {
        printf("[main-menu] 新建分组失败（分组数量已达上限）\n");
    }
}

static void menu_overlay_activate(Key_Event *ke, Global_State *gs, int32_t target) {
    if (target <= 0) return;
    if (s_ov_kind == MENU_OV_GROUP) {
        if (target == MENU_HIT_RIGHT_BTN) {
            menu_overlay_close_base(ke, gs);
            return;
        }
        if (target == MENU_HIT_LEFT_BTN && s_ov_group_edit) {
            s_ov_saved_group_scroll = s_ov_scroll.scroll_px;
            menu_overlay_open_picker(ke, gs, MENU_PICK_ADD); // 内部用当前 group_gid 作目标
            return;
        }
        if (target >= MENU_HIT_GRID_BASE) {
            int32_t idx = target - MENU_HIT_GRID_BASE;
            int32_t vi = menu_group_view_find(s_ov_group_gid);
            if (vi < 0) { menu_overlay_close_base(ke, gs); return; }
            Ui_Menu_Group_View *gv = &s_menu_group_views[vi];
            if (idx < 0 || idx >= gv->item_count) return;
            int32_t ii = gv->item_index[idx];
            if (ii < 0 || ii >= s_menu_item_num) return;
            if (s_ov_group_edit) {
                (void)menu_overlay_open_group_app_menu(ke, gs, idx);
            }
            else {
                // 浏览态短点按：关闭模态框后按原表动作启动 App
                menu_overlay_state_clear();
                int32_t new_state = menu_activate_item(ke, gs, ii);
                if (new_state != gs->STATE) {
                    gs->STATE = new_state;
                }
                else {
                    ui_main_menu_draw(ke, gs, 1);
                }
            }
            return;
        }
        return;
    }
    if (s_ov_kind == MENU_OV_SHEET) {
        if (target < MENU_HIT_SHEET_BASE) return;
        int32_t opt_i = target - MENU_HIT_SHEET_BASE;
        if (opt_i < 0 || opt_i >= s_ctx_menu.item_count) return;
        int32_t act = s_ctx_menu.items[opt_i].action;
        if (act == MENU_ACT_NONE) {
            menu_overlay_return_or_base(ke, gs);
            return;
        }
        if (act == MENU_ACT_NEW_GROUP) {
            menu_overlay_do_new_group_from_app(ke, gs);
            return;
        }
        if (act == MENU_ACT_MOVE_GROUP) {
            menu_overlay_open_picker(ke, gs, MENU_PICK_TARGET);
            return;
        }
        if (act == MENU_ACT_RENAME) {
            char gid[UI_MENU_GID_MAX];
            strncpy(gid, s_ov_group_gid, sizeof(gid) - 1);
            gid[sizeof(gid) - 1] = '\0';
            menu_overlay_open_rename(ke, gs, gid);
            return;
        }
        if (act == MENU_ACT_MANAGE) {
            char gid[UI_MENU_GID_MAX];
            strncpy(gid, s_ov_group_gid, sizeof(gid) - 1);
            gid[sizeof(gid) - 1] = '\0';
            menu_overlay_open_group(ke, gs, gid, 1, 0);
            return;
        }
        if (act == MENU_ACT_DISSOLVE) {
            char gid[UI_MENU_GID_MAX];
            strncpy(gid, s_ov_group_gid, sizeof(gid) - 1);
            gid[sizeof(gid) - 1] = '\0';
            menu_overlay_open_confirm(ke, gs, gid);
            return;
        }
        if (act == MENU_ACT_REMOVE_GROUP) {
            char gid[UI_MENU_GID_MAX];
            strncpy(gid, s_ov_group_gid, sizeof(gid) - 1);
            gid[sizeof(gid) - 1] = '\0';
            if (ui_menu_layout_remove_app_from_group(&s_menu_layout, gid, s_ov_app_ref) == 0) {
                menu_layout_changed(gs);
                // 返回原分组态（浏览/编辑由 ret_edit 决定）；分组已解散则回主菜单
                int32_t saved = s_ov_saved_group_scroll;
                int32_t edit_mode = s_ov_ret_edit;
                char ret[UI_MENU_GID_MAX];
                memcpy(ret, gid, sizeof(ret));
                menu_overlay_state_clear();
                if (menu_group_view_find(ret) >= 0) {
                    s_ov_kind = MENU_OV_GROUP;
                    strncpy(s_ov_group_gid, ret, sizeof(s_ov_group_gid) - 1);
                    s_ov_group_edit = edit_mode ? 1 : 0;
                    s_ov_scroll.scroll_px = saved;
                    menu_overlay_begin(ke, gs);
                }
                else {
                    ui_main_menu_draw(ke, gs, 1);
                }
            }
            return;
        }
        return;
    }
    if (s_ov_kind == MENU_OV_PICK) {
        if (target == MENU_HIT_RIGHT_BTN) {
            if (s_ov_pick_mode == MENU_PICK_ADD) {
                menu_overlay_return_or_base(ke, gs);
            }
            else {
                menu_overlay_return_or_base(ke, gs);
            }
            return;
        }
        if (target < MENU_HIT_PICK_BASE) return;
        int32_t row = target - MENU_HIT_PICK_BASE;
        if (s_ov_pick_mode == MENU_PICK_ADD) {
            int32_t items[UI_MENU_TOP_MAX];
            int32_t n = menu_pick_add_items(items, UI_MENU_TOP_MAX);
            if (row < 0 || row >= n) return;
            int32_t ii = items[row];
            if (ii < 0 || ii >= s_menu_item_num) return;
            menu_layout_ensure_explicit_top();
            char dst_gid[UI_MENU_GID_MAX];
            strncpy(dst_gid, s_ov_group_gid, sizeof(dst_gid) - 1);
            dst_gid[sizeof(dst_gid) - 1] = '\0';
            if (ui_menu_layout_move_app_to_group(&s_menu_layout, s_menu_items[ii].ref, dst_gid) == 0) {
                menu_layout_changed(gs);
                if (menu_group_view_find(dst_gid) >= 0) {
                    // 父分组层（在其下）成员已变化：整屏重绘 base + 分组层 + 选择器
                    s_ov_scroll.scroll_px = menu_i32_clamp(s_ov_scroll.scroll_px, 0, menu_overlay_scroll_max(gs));
                    ui_main_menu_draw(ke, gs, 1);
                }
                else {
                    menu_overlay_close_base(ke, gs);
                }
            }
            else {
                printf("[main-menu] 添加应用失败（分组已满）\n");
            }
            return;
        }
        // 目标分组选择器
        char gids[UI_MENU_GROUP_MAX][UI_MENU_GID_MAX];
        int32_t ng = menu_pick_target_gids(gids, UI_MENU_GROUP_MAX);
        if (row < 0 || row > ng) return;
        if (row < ng) {
            menu_overlay_do_move_to_group(ke, gs, gids[row]);
        }
        else {
            menu_overlay_do_new_group_from_app(ke, gs);
        }
        return;
    }
    if (s_ov_kind == MENU_OV_CONFIRM) {
        if (target == MENU_HIT_CONFIRM_OK) {
            char gid[UI_MENU_GID_MAX];
            strncpy(gid, s_ov_group_gid, sizeof(gid) - 1);
            gid[sizeof(gid) - 1] = '\0';
            if (ui_menu_layout_dissolve_group(&s_menu_layout, gid) == 0) {
                menu_layout_changed(gs);
                menu_overlay_close_base(ke, gs);
            }
            return;
        }
        if (target == MENU_HIT_CONFIRM_NO) {
            menu_overlay_close_base(ke, gs);
            return;
        }
    }
}

static void menu_overlay_cancel(Key_Event *ke, Global_State *gs) {
    if (s_ov_kind == MENU_OV_SHEET) {
        menu_overlay_return_or_base(ke, gs);
    }
    else if (s_ov_kind == MENU_OV_PICK) {
        menu_overlay_return_or_base(ke, gs);
    }
    else {
        menu_overlay_close_base(ke, gs);
    }
}

static void menu_rename_event(Key_Event *ke, Global_State *gs) {
    Widget_Input_State *in = gs->w_input_main;
    if (in == NULL) { menu_overlay_close_base(ke, gs); return; }
    // 取消：长按 A/Esc（短按 Esc 是控件自己的退格）；也可点页眉右侧返回热区
    if (ke->key_edge == -2 && ke->key_code == NANO_KEY_esc) {
        ui_widget_input_back_cleanup(gs, in);
        menu_overlay_close_base(ke, gs);
        return;
    }
    int32_t next = ui_widget_input_event_handler(ke, gs, in,
        MENU_MODAL_STATE_CANCEL, STATE_MAIN_MENU, MENU_MODAL_STATE_SUBMIT);
    if (next == MENU_MODAL_STATE_SUBMIT) {
        wchar_t name[UI_MENU_GROUP_NAME_MAX + 1];
        int32_t n = (int32_t)in->textarea.length;
        if (n > UI_MENU_GROUP_NAME_MAX) n = UI_MENU_GROUP_NAME_MAX;
        if (n < 0) n = 0;
        for (int32_t i = 0; i < n; i++) name[i] = in->textarea.text[i];
        name[n] = L'\0';
        char gid[UI_MENU_GID_MAX];
        strncpy(gid, s_ov_group_gid, sizeof(gid) - 1);
        gid[sizeof(gid) - 1] = '\0';
        ui_widget_input_back_cleanup(gs, in);
        if (ui_menu_layout_rename_group(&s_menu_layout, gid, name) == 0) {
            menu_layout_changed(gs);
        }
        menu_overlay_close_base(ke, gs);
    }
    else if (next == MENU_MODAL_STATE_CANCEL) {
        ui_widget_input_back_cleanup(gs, in);
        menu_overlay_close_base(ke, gs);
    }
    // 其余：控件自己绘制并推屏，留在重命名态
}

// 通用确认模态框的宿主事件处理（与 ui_app.c / ui_scheme_app.c 同一范式）：
//   · 触屏：按住期间 ui_confirm_modal_arm 出按下态；UP 沿要求按下点/松开点同属一枚按钮；
//   · 键盘：Enter = 确认（解散），其他任意键（含 Esc）= 留下（安全默认，不破坏数据）。
static void menu_confirm_event(Key_Event *ke, Global_State *gs) {
    if (ke->key_edge == -1 || ke->key_edge == -2) {
        if (ke->key_code == NANO_KEY_enter) {
            menu_overlay_activate(ke, gs, MENU_HIT_CONFIRM_OK);
        }
        else {
            menu_overlay_activate(ke, gs, MENU_HIT_CONFIRM_NO);
        }
        return;
    }
    if (ke->touch_edge & TOUCH_EDGE_UP) {
        int32_t hit = ui_confirm_modal_hit(gs, &s_ov_confirm_modal,
                                           ke->touch_down_x, ke->touch_down_y);
        int32_t rel = ui_confirm_modal_hit(gs, &s_ov_confirm_modal, ke->touch_x, ke->touch_y);
        if (hit != UI_CONFIRM_BTN_NONE && hit == rel) {
            if (hit == UI_CONFIRM_BTN_CONFIRM) {
                menu_overlay_activate(ke, gs, MENU_HIT_CONFIRM_OK);
                return;
            }
            if (hit == UI_CONFIRM_BTN_STAY) {
                menu_overlay_activate(ke, gs, MENU_HIT_CONFIRM_NO);
                return;
            }
        }
        if (ui_confirm_modal_arm(gs, &s_ov_confirm_modal, 0, 0, 0, 0, 0)) {
            ui_confirm_modal_draw(gs, &s_ov_confirm_modal);
        }
        return;
    }
    if (!(ke->touch_edge & TOUCH_EDGE_UP)
        && ui_confirm_modal_arm(gs, &s_ov_confirm_modal, ke->is_touching,
                                ke->touch_down_x, ke->touch_down_y,
                                ke->touch_x, ke->touch_y)) {
        ui_confirm_modal_draw(gs, &s_ov_confirm_modal); // 叠加式重绘（幂等）
    }
}

static void menu_overlay_event(Key_Event *ke, Global_State *gs) {
    if (s_ov_kind == MENU_OV_RENAME) {
        menu_rename_event(ke, gs);
        return;
    }
    if (s_ov_kind == MENU_OV_CONFIRM) {
        menu_confirm_event(ke, gs);
        return;
    }
    // 长按到阈值立即弹出的面板：吞掉同一次按住的整个过程（直到抬起），避免误触发菜单项
    if (s_ov_swallow_touch) {
        if (s_drag_cand.active && ke->is_touching) {
            int32_t dx = ke->touch_x - s_drag_cand.start_x;
            int32_t dy = ke->touch_y - s_drag_cand.start_y;
            int32_t promote = menu_drag_promote_threshold(gs);
            if (dx > promote || dx < -promote || dy > promote || dy < -promote) {
                menu_drag_begin_from_cand(ke, gs); // 菜单弹出后继续拖动 → 切换为拖动排序
                return;
            }
        }
        if ((ke->touch_edge & TOUCH_EDGE_UP) || !ke->is_touching) {
            s_ov_swallow_touch = 0;
            s_drag_cand.active = 0;
            // 抬起后清除“拖动可排序”提示（提示画在面板外，整屏重绘一次）
            ui_main_menu_draw(ke, gs, 1);
        }
        return;
    }
    int32_t scroll_max = menu_overlay_scroll_max(gs);

    // 惯性滚动推进（任意新输入立即终止，交给本帧后续逻辑）
    if (s_ov_scroll.fling_velocity != 0.0f) {
        if (ke->is_touching || ke->touch_edge != 0 || ke->key_edge != 0 || ke->wheel_dy != 0) {
            s_ov_scroll.fling_velocity = 0.0f;
        }
        else {
            uint64_t now = get_timestamp_in_ms();
            float dt_s = (float)(now - s_ov_scroll.fling_last_timestamp) / 1000.0f;
            s_ov_scroll.fling_last_timestamp = now;
            if (dt_s > 0.05f) dt_s = 0.05f;
            if (dt_s > 0.0f) {
                float scroll = s_ov_scroll.fling_scroll_px + s_ov_scroll.fling_velocity * dt_s;
                float decel = UI_APP_MENU_FLING_DECEL * dt_s;
                if (s_ov_scroll.fling_velocity > 0.0f) {
                    s_ov_scroll.fling_velocity -= decel;
                    if (s_ov_scroll.fling_velocity < 0.0f) s_ov_scroll.fling_velocity = 0.0f;
                }
                else {
                    s_ov_scroll.fling_velocity += decel;
                    if (s_ov_scroll.fling_velocity > 0.0f) s_ov_scroll.fling_velocity = 0.0f;
                }
                if (scroll <= 0.0f) { scroll = 0.0f; s_ov_scroll.fling_velocity = 0.0f; }
                if (scroll >= (float)scroll_max) { scroll = (float)scroll_max; s_ov_scroll.fling_velocity = 0.0f; }
                s_ov_scroll.fling_scroll_px = scroll;
                int32_t new_scroll = (int32_t)scroll;
                if (new_scroll != s_ov_scroll.scroll_px) {
                    s_ov_scroll.scroll_px = new_scroll;
                    menu_overlay_redraw_panel(gs);
                }
            }
        }
    }

    // 滚轮
    if (ke->wheel_dy != 0) {
        int32_t wdy = ke->wheel_dy;
        ke->wheel_dy = 0;
        if (!s_ov_scroll.touch_active && scroll_max > 0) {
            int32_t next = ui_wheel_scroll_clamp(s_ov_scroll.scroll_px, wdy, scroll_max);
            if (next != s_ov_scroll.scroll_px) {
                s_ov_scroll.scroll_px = next;
                s_ov_scroll.fling_velocity = 0.0f;
                menu_overlay_redraw_panel(gs);
            }
        }
    }

    // 键盘兜底：Esc 关闭/取消；数字键选择行/启动 App
    if (ke->key_edge == -1 || ke->key_edge == -2) {
        uint8_t key = ke->key_code;
        if (key == NANO_KEY_esc) {
            menu_overlay_cancel(ke, gs);
            return;
        }
        if (s_ov_kind == MENU_OV_GROUP && !s_ov_group_edit && key >= NANO_KEY_1 && key <= NANO_KEY_9) {
            int32_t idx = (int32_t)(key - NANO_KEY_1);
            int32_t vi = menu_group_view_find(s_ov_group_gid);
            if (vi >= 0 && idx < s_menu_group_views[vi].item_count) {
                menu_overlay_activate(ke, gs, MENU_HIT_GRID_BASE + idx);
            }
            return;
        }
        if (s_ov_kind == MENU_OV_SHEET && key >= NANO_KEY_1 && key <= NANO_KEY_9) {
            int32_t idx = (int32_t)(key - NANO_KEY_1);
            if (idx < s_ctx_menu.item_count) menu_overlay_activate(ke, gs, MENU_HIT_SHEET_BASE + idx);
            return;
        }
        if (s_ov_kind == MENU_OV_PICK && key >= NANO_KEY_1 && key <= NANO_KEY_9) {
            int32_t idx = (int32_t)(key - NANO_KEY_1);
            menu_overlay_activate(ke, gs, MENU_HIT_PICK_BASE + idx);
            return;
        }
        if ((key == NANO_KEY_up || key == NANO_KEY_down)
            && (s_ov_kind == MENU_OV_GROUP || s_ov_kind == MENU_OV_PICK)) {
            Ui_Menu_Modal_Geo mg;
            menu_modal_geo(gs, &mg);
            int32_t step = (s_ov_kind == MENU_OV_GROUP) ? mg.cell_h : mg.list_row_h;
            int32_t ns = s_ov_scroll.scroll_px + ((key == NANO_KEY_up) ? -step : step);
            ns = menu_i32_clamp(ns, 0, menu_overlay_scroll_max(gs));
            if (ns != s_ov_scroll.scroll_px) {
                s_ov_scroll.scroll_px = ns;
                s_ov_scroll.fling_velocity = 0.0f;
                menu_overlay_redraw_panel(gs);
            }
            return;
        }
        return;
    }

    // 触摸序列
    if (((ke->touch_edge & TOUCH_EDGE_DOWN) || ke->is_touching) && !s_ov_scroll.touch_active) {
        s_ov_scroll.touch_active = 1;
        s_ov_scroll.touch_is_dragging = 0;
        int32_t sx = (ke->touch_edge & TOUCH_EDGE_DOWN) ? ke->touch_down_x : ke->touch_x;
        int32_t sy = (ke->touch_edge & TOUCH_EDGE_DOWN) ? ke->touch_down_y : ke->touch_y;
        s_ov_scroll.touch_start_x = sx;
        s_ov_scroll.touch_start_y = sy;
        s_ov_scroll.touch_anchor_scroll_px = s_ov_scroll.scroll_px;
        uint64_t now0 = get_timestamp_in_ms();
        s_ov_scroll.touch_track_scroll = s_ov_scroll.scroll_px;
        s_ov_scroll.touch_track_ts = now0;
        s_ov_scroll.touch_track_vel = 0.0f;
        s_ov_down_target = menu_overlay_hit(gs, sx, sy);
        s_ov_pressed = 0;
        // 分组模态框内图标长按（浏览/编辑态均可）：候选目标为网格 cell 下标
        int32_t lp_idx = -1;
        if (s_ov_kind == MENU_OV_GROUP && s_ov_down_target >= MENU_HIT_GRID_BASE) {
            int32_t idx = s_ov_down_target - MENU_HIT_GRID_BASE;
            int32_t vi = menu_group_view_find(s_ov_group_gid);
            if (vi >= 0 && idx >= 0 && idx < s_menu_group_views[vi].item_count) lp_idx = idx;
        }
        menu_lp_arm(&s_ov_lp, lp_idx, now0);
    }
    if (ke->is_touching && s_ov_scroll.touch_active) {
        int32_t dy = ke->touch_y - s_ov_scroll.touch_start_y;
        if (!s_ov_scroll.touch_is_dragging
            && (dy > UI_APP_MENU_DRAG_THRESHOLD || dy < -UI_APP_MENU_DRAG_THRESHOLD)) {
            s_ov_scroll.touch_is_dragging = 1;
            menu_lp_cancel(&s_ov_lp); // 构成拖动：取消长按候选
            if (s_ov_pressed != 0) { s_ov_pressed = 0; menu_overlay_redraw_panel(gs); }
        }
        if (s_ov_scroll.touch_is_dragging) {
            int32_t new_scroll = s_ov_scroll.touch_anchor_scroll_px - dy;
            new_scroll = menu_i32_clamp(new_scroll, 0, scroll_max);
            if (new_scroll != s_ov_scroll.scroll_px) {
                s_ov_scroll.scroll_px = new_scroll;
                menu_overlay_redraw_panel(gs);
            }
            uint64_t now = get_timestamp_in_ms();
            uint32_t dt_ms = (uint32_t)(now - s_ov_scroll.touch_track_ts);
            if (dt_ms > 0) {
                float v_inst = (float)(new_scroll - s_ov_scroll.touch_track_scroll) * 1000.0f / (float)dt_ms;
                s_ov_scroll.touch_track_vel = s_ov_scroll.touch_track_vel * 0.6f + v_inst * 0.4f;
                s_ov_scroll.touch_track_scroll = new_scroll;
                s_ov_scroll.touch_track_ts = now;
            }
        }
        else {
            int32_t cur_hit = menu_overlay_hit(gs, ke->touch_x, ke->touch_y);
            int32_t new_pressed = (cur_hit == s_ov_down_target && s_ov_down_target > 0) ? s_ov_down_target : 0;
            if (new_pressed != s_ov_pressed) {
                s_ov_pressed = new_pressed;
                menu_overlay_redraw_panel(gs);
            }
            // 分组内图标长按：达到阈值立即弹出上下文菜单（不等松手），并吞掉本次按住
            if (s_ov_kind == MENU_OV_GROUP && menu_lp_fire_if_due(&s_ov_lp, get_timestamp_in_ms())) {
                int32_t idx = menu_lp_target_get(&s_ov_lp);
                menu_lp_cancel(&s_ov_lp);
                if (menu_overlay_open_group_app_menu(ke, gs, idx)) {
                    if (ke->is_touching) s_ov_swallow_touch = 1;
                    return;
                }
            }
        }
        return;
    }
    if (((ke->touch_edge & TOUCH_EDGE_UP) || !ke->is_touching) && s_ov_scroll.touch_active) {
        s_ov_scroll.touch_active = 0;
        int32_t was_dragging = s_ov_scroll.touch_is_dragging;
        s_ov_scroll.touch_is_dragging = 0;
        if (was_dragging) {
            menu_lp_cancel(&s_ov_lp);
            uint64_t now = get_timestamp_in_ms();
            float v0 = (now - s_ov_scroll.touch_track_ts <= 100) ? s_ov_scroll.touch_track_vel : 0.0f;
            if (v0 > UI_APP_MENU_FLING_VMAX) v0 = UI_APP_MENU_FLING_VMAX;
            if (v0 < -UI_APP_MENU_FLING_VMAX) v0 = -UI_APP_MENU_FLING_VMAX;
            if (v0 > UI_APP_MENU_FLING_VMIN || v0 < -UI_APP_MENU_FLING_VMIN) {
                s_ov_scroll.fling_velocity = v0;
                s_ov_scroll.fling_scroll_px = (float)s_ov_scroll.scroll_px;
                s_ov_scroll.fling_last_timestamp = now;
            }
            if (s_ov_pressed != 0) { s_ov_pressed = 0; menu_overlay_redraw_panel(gs); }
        }
        else {
            // 松手帧才跨过长按阈值（此前无渲染帧）：按长按结算，优先于短点按
            uint64_t now = get_timestamp_in_ms();
            int32_t lp_idx = (s_ov_kind == MENU_OV_GROUP) ? menu_lp_release_result(&s_ov_lp, now) : -1;
            if (s_ov_kind != MENU_OV_GROUP) menu_lp_cancel(&s_ov_lp);
            if (lp_idx >= 0) {
                s_ov_pressed = 0;
                s_ov_down_target = MENU_HIT_NONE;
                if (menu_overlay_open_group_app_menu(ke, gs, lp_idx)) return;
            }
            int32_t up_hit = menu_overlay_hit(gs, ke->touch_x, ke->touch_y);
            int32_t down_hit = s_ov_down_target;
            int32_t old_pressed = s_ov_pressed;
            s_ov_pressed = 0;
            s_ov_down_target = MENU_HIT_NONE;
            if (down_hit > 0 && up_hit == down_hit) {
                menu_overlay_activate(ke, gs, down_hit);
                return;
            }
            if (down_hit == MENU_HIT_OUTSIDE && up_hit == MENU_HIT_OUTSIDE) {
                menu_overlay_cancel(ke, gs);
                return;
            }
            if (old_pressed != 0) menu_overlay_redraw_panel(gs);
        }
    }
}

// 主菜单绘制：is_full_redraw=1 整屏重绘（清屏 + 滚动区 + 固定区）；
// 0 仅重绘左侧滚动区（拖动/惯性期间逐帧调用，右侧固定区保持不动）。内含推屏。
void ui_main_menu_draw(Key_Event *key_event, Global_State *global_state, int32_t is_full_redraw) {
    Ui_App_Menu_Geometry g;
    Ui_App_Menu_Palette p;
    (void)key_event; // 本控件只消费触屏电平/边沿，绘制不依赖输入事件（保留参数与其它控件同名同形）
    menu_geometry(global_state->gfx, &g);
    menu_palette(global_state, &p);

    if (is_full_redraw) {
        // 清屏
        if (global_state->ui_color_style == UI_COLOR_LIGHT) {
            gfx_fill_white(global_state->gfx);
        }
        else {
            gfx_soft_clear(global_state->gfx);
        }
    }

    // 左侧滚动区
    ui_main_menu_draw_scroll_area(global_state, &g, &p);

    // 右侧固定区（静态 4 格，仅整屏重绘时绘制）
    if (is_full_redraw) {
        for (int32_t i = 0; i < UI_APP_MENU_FIXED_NUM; i++) {
            ui_main_menu_draw_cell(global_state, &g,
                g.fixed_x0, g.fixed_y0 + i * g.fixed_cell_h, g.fixed_w, g.fixed_cell_h,
                0, (i == 0),
                s_app_menu_fixed_items[i].title, s_app_menu_fixed_items[i].icon_path, 0,
                p.fixed_bg_r, p.fixed_bg_g, p.fixed_bg_b,
                p.text_r, p.text_g, p.text_b,
                NULL);
        }
    }

    // 模态框/动作面板：整屏重绘时叠在底层之上（面板外压暗 + 面板）；重命名由输入控件自绘
    if (s_ov_kind != MENU_OV_NONE && s_ov_kind != MENU_OV_RENAME) {
        menu_overlay_draw_over(global_state);
    }

    // 长按拖动排序：强调目标槽位 + 跟随手指的浮动图标卡片
    if (s_drag.active) {
        menu_drag_draw_over(global_state);
    }

    gfx_refresh(global_state->gfx);
}

// 执行滚动区第 index 个条目：**只查表并调它的点击行为**，不再有 per-index 分支。
// 返回切换后的状态（= STATE_MAIN_MENU 表示不切换，如词典索引构建失败后停留）。
static int32_t menu_activate_item(Key_Event *key_event, Global_State *global_state, int32_t index) {
    if (index < 0 || index >= s_menu_item_num) {
        return STATE_MAIN_MENU;
    }
    const Ui_App_Menu_Item *item = &s_menu_items[index];
    if (item->action == NULL) {
        return STATE_MAIN_MENU;   // 空位/占位项：无行为
    }
    return item->action(key_event, global_state, item);
}

// 执行右侧固定区第 index 个按钮（返回/设置/自述/关机），同样查表
static int32_t menu_fixed_action(Key_Event *key_event, Global_State *global_state, int32_t index) {
    if (index < 0 || index >= UI_APP_MENU_FIXED_NUM) {
        return STATE_MAIN_MENU;
    }
    const Ui_App_Menu_Builtin_Item *item = &s_app_menu_fixed_items[index];
    return (item->action != NULL) ? item->action(key_event, global_state, NULL) : STATE_MAIN_MENU;
}

// 顶层坐标 → 顶层格子下标（仅左侧滚动区；固定区/空位返回 -1）
static int32_t menu_top_index_at(Global_State *global_state, int32_t x, int32_t y) {
    Ui_App_Menu_Geometry g;
    menu_geometry(global_state->gfx, &g);
    if (x < g.scroll_x0 || x >= g.scroll_x0 + g.scroll_w
        || y < g.scroll_y0 || y >= g.scroll_y0 + g.scroll_h) return -1;
    int32_t col = (x - g.scroll_x0) / g.cell_w;
    int32_t row = (y - g.scroll_y0 + s_app_menu_scroll.scroll_px) / g.scroll_cell_h;
    int32_t index = row * UI_APP_MENU_SCROLL_COLS + col;
    if (col < 0 || col >= UI_APP_MENU_SCROLL_COLS || row < 0 || index < 0 || index >= s_menu_top_num) return -1;
    return index;
}

// 顶层格子激活：分组 → 打开模态框（留在主菜单）；App → 原表动作
static int32_t menu_activate_top(Key_Event *key_event, Global_State *global_state, int32_t top_index) {
    if (top_index < 0 || top_index >= s_menu_top_num) return STATE_MAIN_MENU;
    const Ui_Menu_Top_View *tv = &s_menu_top[top_index];
    if (tv->kind == UI_MENU_TOP_GROUP) {
        if (tv->index >= 0 && tv->index < s_menu_group_view_num) {
            char gid[UI_MENU_GID_MAX];
            strncpy(gid, s_menu_group_views[tv->index].gid, sizeof(gid) - 1);
            gid[sizeof(gid) - 1] = '\0';
            menu_overlay_open_group(key_event, global_state, gid, 0, 0);
        }
        return STATE_MAIN_MENU;
    }
    return menu_activate_item(key_event, global_state, tv->index);
}

// 长按达成：打开动作面板。若手指仍按着（阈值到即弹出），标记吞掉本次触摸直到抬起；
// 若是在 UP 帧才发现（慢帧恰好跨过阈值），则不再需要吞，因为触摸已结束。
static void menu_base_open_sheet_longpress(Key_Event *key_event, Global_State *global_state, int32_t target) {
    int32_t held = key_event->is_touching ? 1 : 0;
    int32_t start_x = s_app_menu_scroll.touch_start_x;
    int32_t start_y = s_app_menu_scroll.touch_start_y;
    int32_t top_kind = UI_MENU_TOP_APP;
    char ref[UI_MENU_REF_MAX];
    ref[0] = '\0';
    if (target >= 0 && target < s_menu_top_num) {
        const Ui_Menu_Top_View *tv = &s_menu_top[target];
        if (tv->kind == UI_MENU_TOP_GROUP) {
            top_kind = UI_MENU_TOP_GROUP;
            if (tv->index >= 0 && tv->index < s_menu_group_view_num) {
                strncpy(ref, s_menu_group_views[tv->index].gid, sizeof(ref) - 1);
            }
        }
        else {
            top_kind = UI_MENU_TOP_APP;
            if (tv->index >= 0 && tv->index < s_menu_item_num) {
                strncpy(ref, s_menu_items[tv->index].ref, sizeof(ref) - 1);
            }
        }
    }
    s_app_menu_scroll.touch_active = 0;
    s_app_menu_scroll.touch_is_dragging = 0;
    menu_lp_cancel(&s_base_lp);
    menu_overlay_open_sheet_top(key_event, global_state, target);
    if (held) {
        s_ov_swallow_touch = 1;
        memset(&s_drag_cand, 0, sizeof(s_drag_cand));
        s_drag_cand.active = 1;
        s_drag_cand.is_group = 0;
        s_drag_cand.top_kind = top_kind;
        memcpy(s_drag_cand.ref, ref, sizeof(s_drag_cand.ref));
        s_drag_cand.start_x = start_x;
        s_drag_cand.start_y = start_y;
        // 候选/提示已就绪：补一次重绘把“继续拖动可调整顺序”提示画出来
        ui_main_menu_draw(key_event, global_state, 1);
    }
}

void ui_main_menu_event_handler(Key_Event *key_event, Global_State *global_state) {
    Ui_App_Menu_Geometry g;
    menu_geometry(global_state->gfx, &g);

    // 退出/切后台瞬间的在途触摸序列余波：本菜单是 App 退出后的落点，旧序列的触屏电平
    // 与迟到的 UP 边沿若当成一次点按，会直接在宫格里启动 App（见 ui_scheme_app.c 的
    // s_list_touch_guard）。抑制窗口内只剥离触摸字段，按键照常。
    Key_Event ke_filtered = *key_event;
    if (ui_scheme_app_touch_aftermath_filter(&ke_filtered)) {
        key_event = &ke_filtered;
    }

    // 长按拖动排序进行中：输入全部由拖动状态机消费
    if (s_drag.active) {
        menu_drag_event(key_event, global_state);
        return;
    }

    // 模态框/动作面板/选择器等子状态：全部输入由浮层消费，绝不穿透到底层菜单
    if (s_ov_kind != MENU_OV_NONE) {
        menu_overlay_event(key_event, global_state);
        return;
    }

    // ========================================================================
    // 松手惯性滚动（fling）：动画激活期间本 handler 每帧推进一次；
    // 任意新触摸或按键边沿立即终止动画（随后的触摸/按键逻辑以当前滚动位置接管）
    // ========================================================================
    if (s_app_menu_scroll.fling_velocity != 0.0f) {
        if (key_event->is_touching || key_event->touch_edge != 0 || key_event->key_edge != 0
            || key_event->wheel_dy != 0) {
            s_app_menu_scroll.fling_velocity = 0.0f;
        }
        else {
            uint64_t now = get_timestamp_in_ms();
            float dt_s = (float)(now - s_app_menu_scroll.fling_last_timestamp) / 1000.0f;
            s_app_menu_scroll.fling_last_timestamp = now;
            if (dt_s > 0.05f) dt_s = 0.05f; // 帧间隔异常（阻塞/掉帧）时限幅，避免跳动
            if (dt_s > 0.0f) {
                float scroll = s_app_menu_scroll.fling_scroll_px + s_app_menu_scroll.fling_velocity * dt_s;
                // 线性减速度，速度归零即停
                float decel = UI_APP_MENU_FLING_DECEL * dt_s;
                if (s_app_menu_scroll.fling_velocity > 0.0f) {
                    s_app_menu_scroll.fling_velocity -= decel;
                    if (s_app_menu_scroll.fling_velocity < 0.0f) s_app_menu_scroll.fling_velocity = 0.0f;
                }
                else {
                    s_app_menu_scroll.fling_velocity += decel;
                    if (s_app_menu_scroll.fling_velocity > 0.0f) s_app_menu_scroll.fling_velocity = 0.0f;
                }
                if (scroll <= 0.0f) {
                    scroll = 0.0f;
                    s_app_menu_scroll.fling_velocity = 0.0f;
                }
                if (scroll >= (float)g.max_scroll_px) {
                    scroll = (float)g.max_scroll_px;
                    s_app_menu_scroll.fling_velocity = 0.0f;
                }
                s_app_menu_scroll.fling_scroll_px = scroll;
                int32_t new_scroll_px = (int32_t)scroll;
                if (new_scroll_px != s_app_menu_scroll.scroll_px) {
                    s_app_menu_scroll.scroll_px = new_scroll_px;
                    ui_main_menu_draw(key_event, global_state, 0);
                }
            }
        }
    }

    // 滚轮/触控板：直接按像素滚动左侧滚动区（说明见 ui.c ui_wheel_scroll_clamp）。
    // 无锚点、不占触摸状态机，因此一帧可走任意像素，不受画布高度限制。
    if (key_event->wheel_dy != 0) {
        int32_t wdy = key_event->wheel_dy;
        key_event->wheel_dy = 0;
        if (!s_app_menu_scroll.touch_active) {
            int32_t next = ui_wheel_scroll_clamp(s_app_menu_scroll.scroll_px, wdy, g.max_scroll_px);
            if (next != s_app_menu_scroll.scroll_px) {
                s_app_menu_scroll.scroll_px = next;
                s_app_menu_scroll.fling_velocity = 0.0f;
                // 仅重绘左侧滚动区：右侧固定区保持不动
                ui_main_menu_draw(key_event, global_state, 0);
            }
        }
    }

    // ========================================================================
    // 触屏交互（序列开始/结束认 touch_edge 边沿事件，拖动轨迹逐帧读触点快照）：
    //   - 上下拖动：滚动区按像素跟手滚动，松手按速度启动惯性；
    //   - 短点按：执行被点按钮（左滚动区=分组模态框/App，右固定区=返回/设置/自述/关机）；
    //   - 长按（≥550ms 且未拖动）：UP 沿打开动作面板并吞掉本次 UP（避免面板误选/误启动）。
    // 动作一律在松手沿触发，故状态切换后下一状态看到的触屏电平为 0，
    // 不会把本次触摸误当作新的点击（见本文件「输入事件处理」的按键/触屏处理原则第 4 条）。
    // ========================================================================
    if (((key_event->touch_edge & TOUCH_EDGE_DOWN) || key_event->is_touching) && !s_app_menu_scroll.touch_active) {
        s_app_menu_scroll.touch_active = 1;
        s_app_menu_scroll.touch_is_dragging = 0;
        if (key_event->touch_edge & TOUCH_EDGE_DOWN) {
            s_app_menu_scroll.touch_start_x = key_event->touch_down_x;
            s_app_menu_scroll.touch_start_y = key_event->touch_down_y;
        }
        else {
            s_app_menu_scroll.touch_start_x = key_event->touch_x;
            s_app_menu_scroll.touch_start_y = key_event->touch_y;
        }
        uint64_t now0 = get_timestamp_in_ms();
        s_app_menu_scroll.touch_anchor_scroll_px = s_app_menu_scroll.scroll_px;
        s_app_menu_scroll.touch_track_scroll = s_app_menu_scroll.scroll_px;
        s_app_menu_scroll.touch_track_ts = now0;
        s_app_menu_scroll.touch_track_vel = 0.0f;
        // 长按判定起点：按下点命中左侧滚动区格子才有候选（复用长按识别组件）
        menu_lp_arm(&s_base_lp,
            menu_top_index_at(global_state, s_app_menu_scroll.touch_start_x,
                              s_app_menu_scroll.touch_start_y), now0);
    }
    else if (key_event->is_touching && s_app_menu_scroll.touch_active) {
        int32_t dy = key_event->touch_y - s_app_menu_scroll.touch_start_y; // >0：手指下滑
        if (!s_app_menu_scroll.touch_is_dragging
            && (dy > UI_APP_MENU_DRAG_THRESHOLD || dy < -UI_APP_MENU_DRAG_THRESHOLD)) {
            s_app_menu_scroll.touch_is_dragging = 1;
            menu_lp_cancel(&s_base_lp); // 构成拖动：取消长按候选
        }
        if (s_app_menu_scroll.touch_is_dragging) {
            // 手指下滑 → 内容下移 → 滚动位置前移；相对锚点按像素计算，1:1 跟手无累计误差
            int32_t new_scroll_px = s_app_menu_scroll.touch_anchor_scroll_px - dy;
            if (new_scroll_px < 0) new_scroll_px = 0;
            if (new_scroll_px > g.max_scroll_px) new_scroll_px = g.max_scroll_px;
            if (new_scroll_px != s_app_menu_scroll.scroll_px) {
                s_app_menu_scroll.scroll_px = new_scroll_px;
                // 仅重绘左侧滚动区：右侧固定区保持不动
                ui_main_menu_draw(key_event, global_state, 0);
            }
            // 拖动速度采样：指数平滑（0.6/0.4），供松手惯性初速度估算
            uint64_t now = get_timestamp_in_ms();
            uint32_t dt_ms = (uint32_t)(now - s_app_menu_scroll.touch_track_ts);
            if (dt_ms > 0) {
                float v_inst = (float)(new_scroll_px - s_app_menu_scroll.touch_track_scroll) * 1000.0f / (float)dt_ms;
                s_app_menu_scroll.touch_track_vel = s_app_menu_scroll.touch_track_vel * 0.6f + v_inst * 0.4f;
                s_app_menu_scroll.touch_track_scroll = new_scroll_px;
                s_app_menu_scroll.touch_track_ts = now;
            }
        }
        else if (menu_lp_fire_if_due(&s_base_lp, get_timestamp_in_ms())) {
            // 达成长按阈值：立刻弹出动作面板（不等待松手）；本次按住由 swallow 吞掉
            int32_t target = menu_lp_target_get(&s_base_lp);
            menu_base_open_sheet_longpress(key_event, global_state, target);
            return;
        }
    }
    // 触摸序列结束：UP 边沿（同帧 DOWN+UP 的亚帧点按亦走到这里）或电平兜底
    if (((key_event->touch_edge & TOUCH_EDGE_UP) || !key_event->is_touching) && s_app_menu_scroll.touch_active) {
        s_app_menu_scroll.touch_active = 0;
        if (s_app_menu_scroll.touch_is_dragging) {
            // 构成拖动：松手按速度启动惯性（手指停顿过久则速度作废）
            menu_lp_cancel(&s_base_lp);
            uint64_t now = get_timestamp_in_ms();
            float v0 = (now - s_app_menu_scroll.touch_track_ts <= 100) ? s_app_menu_scroll.touch_track_vel : 0.0f;
            if (v0 > UI_APP_MENU_FLING_VMAX) v0 = UI_APP_MENU_FLING_VMAX;
            if (v0 < -UI_APP_MENU_FLING_VMAX) v0 = -UI_APP_MENU_FLING_VMAX;
            if (v0 > UI_APP_MENU_FLING_VMIN || v0 < -UI_APP_MENU_FLING_VMIN) {
                s_app_menu_scroll.fling_velocity = v0;
                s_app_menu_scroll.fling_scroll_px = (float)s_app_menu_scroll.scroll_px;
                s_app_menu_scroll.fling_last_timestamp = now;
            }
        }
        else {
            // 松手帧才跨过阈值（此前没有渲染帧）：此时手指已抬起，直接打开面板
            int32_t lp_target = menu_lp_release_result(&s_base_lp, get_timestamp_in_ms());
            if (lp_target >= 0) {
                menu_base_open_sheet_longpress(key_event, global_state, lp_target);
                return;
            }
            // 点按命中判定：右侧固定区优先（列区不重叠）
            int32_t tx = s_app_menu_scroll.touch_start_x;
            int32_t ty = s_app_menu_scroll.touch_start_y;
            int32_t new_state = STATE_MAIN_MENU;
            if (tx >= g.fixed_x0 && tx < g.fixed_x0 + g.fixed_w && ty >= g.fixed_y0 && ty < g.fixed_y0 + g.fixed_h) {
                int32_t index = (ty - g.fixed_y0) / g.fixed_cell_h;
                if (index >= 0 && index < UI_APP_MENU_FIXED_NUM) {
                    new_state = menu_fixed_action(key_event, global_state, index);
                }
            }
            else if (tx >= g.scroll_x0 && tx < g.scroll_x0 + g.scroll_w
                     && ty >= g.scroll_y0 && ty < g.scroll_y0 + g.scroll_h) {
                // 行号需补偿滚动偏移（滚动位置非整行时，顶/底各有一个部分可见的格子）
                int32_t col = (tx - g.scroll_x0) / g.cell_w;
                int32_t row = (ty - g.scroll_y0 + s_app_menu_scroll.scroll_px) / g.scroll_cell_h;
                int32_t index = row * UI_APP_MENU_SCROLL_COLS + col;
                if (col >= 0 && col < UI_APP_MENU_SCROLL_COLS && index >= 0 && index < g.item_num) {
                    new_state = menu_activate_top(key_event, global_state, index);
                }
            }
            if (new_state != STATE_MAIN_MENU) {
                global_state->STATE = new_state;
            }
            if (s_ov_kind != MENU_OV_NONE) return; // 已打开分组模态框，本帧不再处理键盘
        }
    }

    // ========================================================================
    // 实体键盘（触屏不派生键码，见 get_input_event）：
    // 数字键 1-9 对应顶层前 9 格（分组则打开模态框，App 则启动）；
    // Esc/Shift/Ctrl/Enter 为返回/设置/自述/关机；上/下键为滚动区整行滚动。
    // ========================================================================
    if (key_event->key_edge == -1 || key_event->key_edge == -2) {
        int32_t top_index = -1;
        switch (key_event->key_code) {
            case NANO_KEY_1: top_index = 0; break;
            case NANO_KEY_2: top_index = 1; break;
            case NANO_KEY_3: top_index = 2; break;
            case NANO_KEY_4: top_index = 3; break;
            case NANO_KEY_5: top_index = 4; break;
            case NANO_KEY_6: top_index = 5; break;
            case NANO_KEY_7: top_index = 6; break;
            case NANO_KEY_8: top_index = 7; break;
            case NANO_KEY_9: top_index = 8; break;
            case NANO_KEY_esc:   global_state->STATE = STATE_SPLASH_SCREEN; return;
            case NANO_KEY_shift: global_state->STATE = STATE_SETTING_MENU;  return;
            case NANO_KEY_ctrl:  global_state->STATE = STATE_README;        return;
            case NANO_KEY_enter: global_state->STATE = STATE_SHUTDOWN;      return;
            case NANO_KEY_up:
            case NANO_KEY_down: {
                int32_t step = g.scroll_cell_h;
                int32_t new_scroll_px = s_app_menu_scroll.scroll_px
                    + ((key_event->key_code == NANO_KEY_up) ? -step : step);
                if (new_scroll_px < 0) new_scroll_px = 0;
                if (new_scroll_px > g.max_scroll_px) new_scroll_px = g.max_scroll_px;
                if (new_scroll_px != s_app_menu_scroll.scroll_px) {
                    s_app_menu_scroll.scroll_px = new_scroll_px;
                    s_app_menu_scroll.fling_velocity = 0.0f;
                    ui_main_menu_draw(key_event, global_state, 0);
                }
                return;
            }
            default: return;
        }
        if (top_index >= 0 && top_index < s_menu_top_num) {
            int32_t ns = menu_activate_top(key_event, global_state, top_index);
            if (ns != STATE_MAIN_MENU) global_state->STATE = ns;
        }
    }
}
