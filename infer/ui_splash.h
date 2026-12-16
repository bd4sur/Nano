// ui_splash.h —— 首屏（splash）信息层的绘制入口
//
// 分工：壁纸（等比铺满 + 居中裁剪）与清屏由 ui_app.c 的 ui_app_splash_draw() 负责，
// 本模块只画「时间 / 日期·星期 / 农历 / 提示」这一层。两种样式 × 亮暗两套配色，
// 由 Global_State 的 splash_style / splash_color_style 决定（系统设置「首屏」段落）。
//
// 尺寸全部由**语义中号字号** font_scale_px(FONT_ROLE_MEDIUM) 现算：
//   u(n) = round(n × 中号 / 12)        （设计基准：320×240 + 中号 12px）
// 因此换逻辑分辨率（320×240…960×720）、或用户在设置里改字号，版面都等比跟随；
// 宽/方形按 W > 1.15H 分别走横向版面与竖向版面。
#ifndef __NANO_UI_SPLASH_H__
#define __NANO_UI_SPLASH_H__

#include "ui.h"

#ifdef __cplusplus
extern "C" {
#endif

// 在已画好的壁纸上叠加首屏信息层（只绘制、不推屏；调用方负责 gfx_refresh）
void ui_splash_draw_overlay(Key_Event *key_event, Global_State *global_state);

#ifdef __cplusplus
}
#endif

#endif // __NANO_UI_SPLASH_H__
