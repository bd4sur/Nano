#ifndef __NANO_UI_EBOOK_H__
#define __NANO_UI_EBOOK_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "ui.h"
#include "ui_app.h"

// ===============================================================================
// 电子书
//
// - 菜单（复用全局单例 w_menu_main）：枚举 SD 卡根目录全部文件（非目录），
//   按字符串升序排列；选中即打开。
// - 阅读（复用全局单例 w_textarea_main）：文件按需分块读取——打开时预扫描全文，
//   按与 typeset_line_breaks 一致的折行规则计算每页（一屏 view_lines 行）的起始
//   字节偏移并存于 PSRAM；翻页/跳页时按偏移从文件读入文本控件缓冲区。
// - 页眉胶囊显示 当前页/总页数；右侧滚动条显示当前页在全文中的总进度。
//   ←/→ 逐行滚行（文本控件原生交互），4/6 上/下一页；按 C(Ctrl) 或点底栏“跳页”
//   进入全屏“跳转到页”界面（分辨率自适应 + 亮/暗双主题 + 触摸/硬键盘双通道）：
//   数字键输入页码、←/退格删位、Enter 确认、ESC/右上角“取消”返回。
//   点底栏“书签”或按 0 进入全屏书签界面：可添加当前页书签、点条目跳转、
//   书签条目两行显示（页码 + 页首行原文摘录提示）；点“删除”或 ←/退格删除，
//   书签按书保存在 data/ebook_bookmarks.txt。
//   点底栏“设置”或按 9 进入阅读设置：选择颜色风格（默认 + 3 亮色 + 1 暗色），
//   统一调整正文/顶栏/底栏的背景与文字颜色，持久化到 data/ebook_style.txt。
// ===============================================================================

int32_t ui_ebook_menu_init(Key_Event *key_event, Global_State *global_state);
int32_t ui_ebook_menu_item_action(Key_Event *ke, Global_State *gs, Widget_Menu_State *ms);

int32_t ui_ebook_open(Key_Event *key_event, Global_State *global_state, const char *path_mb);
void    ui_ebook_close(void);

int32_t ui_ebook_reading_render(Key_Event *key_event, Global_State *global_state);
int32_t ui_ebook_reading_event_handler(Key_Event *key_event, Global_State *global_state);

#ifdef __cplusplus
}
#endif

#endif
