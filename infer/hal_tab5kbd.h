#ifndef __NANO_TAB5KBD_H__
#define __NANO_TAB5KBD_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "platform.h"
#include "hal_key.h"

// Tab5 Keyboard 物理全键盘（I2C 0x6D，Ext.Port1：SDA=G0 / SCL=G1 / INT=G50）。
// 返回事件使用 NANO_KEY_* 键码，语义与触屏软键盘全键盘一致。
int32_t tab5kbd_init(void);
int32_t tab5kbd_poll(uint8_t *key_code);

#ifdef __cplusplus
}
#endif

#endif
