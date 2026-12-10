#ifndef __NANO_UI_SETTINGS_H__
#define __NANO_UI_SETTINGS_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "ui.h"

// ===============================================================================
// 系统设置（设置菜单 + 日期/时间/经纬度编辑器）
//
// 视觉与交互范式（与音乐盒/番茄表等已完成触屏化改造的模块一致）：
//   - **相对尺寸**：以 320x240 + 中号 12px / 大号 16px 为设计基准，所有几何值按
//     基准单位 a 等比换算（像素 = round(设计值 × a / 12)）；a = max(分辨率基准
//     min(W/320,H/240)×12, 当前中号 px, 当前大号 px×3/4)，因此默认字体下
//     480x360 / 480x480 / 640x480 / 960x720 分别是 18/18/24/36，用户改字号时
//     控件随文字一起缩放；行高/文字落点用字体实际行高，不写死。
//   - 亮色/暗色双主题，强调色 #66CCFF；
//   - 开关沿用「开=绿、关=红」的颜色隐喻；
//   - 设置菜单为可拖动的分组卡片列表（触屏拖动滚动、滚轮经页面合成手势亦可滚动）；
//   - 日期/时间/经度/纬度使用独立编辑器：大字预览 + 三列步进器 + 快捷操作，
//     支持按住连续调整；实体键盘（方向键/Enter/Esc）照常可用。
//     编辑器纵向在预览卡与快捷行之间按设计比例拉伸（更高的屏均摊间隙）；字号
//     大到超出可用高度时，几何按 a ≤ H/20 收缩，而文字在小/中/大三档里自动降级
//     到「能放进框」的最大字号，不会溢出或压字。
//   - 菜单行的标签 / 右对齐值 / 控件分栏绘制，极窄屏或超大字号下超宽文字加
//     省略号截断（不重叠、不越界）。
//
// 状态机约定：
//   - 菜单态 STATE_SETTING_MENU；编辑器态 STATE_SETTING_INPUT；
//   - 两个状态都直接消费触屏流（触屏不派生任何键码），不再依赖键码语义；
//   - 本模块自行设置 global_state->STATE 完成状态切换。
// ===============================================================================

// 编辑器类型（与历史 value_type 编号一致，便于兼容）
#define UI_SETTINGS_EDIT_DATE      (0) // 日期
#define UI_SETTINGS_EDIT_TIME      (1) // 时间与时区
#define UI_SETTINGS_EDIT_LONGITUDE (2) // 经度
#define UI_SETTINGS_EDIT_LATITUDE  (3) // 纬度

// 进入设置菜单。reset=1 时回到列表顶部（从主菜单进入）；从编辑器返回时传 0 保留滚动位置。
void ui_settings_menu_enter(Global_State *global_state, int32_t reset);

// 绘制设置菜单并推屏（内部调用 gfx_refresh）
void ui_settings_menu_draw(Global_State *global_state);

// 设置菜单事件：实体按键下降沿 + 触屏边沿/电平。可能切换到 STATE_SETTING_INPUT /
// STATE_SPLASH_SCREEN；发生需要重绘的交互时本函数自行重绘并推屏。
void ui_settings_menu_event(Key_Event *key_event, Global_State *global_state);

// 进入编辑器（从菜单的日期/时间/经度/纬度行调用），并设置 STATE_SETTING_INPUT
void ui_settings_editor_enter(Global_State *global_state, int32_t edit_type);

// 绘制编辑器并推屏
void ui_settings_editor_draw(Global_State *global_state);

// 编辑器事件：取消/保存会切回 STATE_SETTING_MENU。
void ui_settings_editor_event(Key_Event *key_event, Global_State *global_state);

#ifdef __cplusplus
}
#endif

#endif
