#include "hal_tab5kbd.h"

#if NANO_HAS_TAB5_KBD

#include <Arduino.h>
#include <Wire.h>
#include <M5UnitUnified.h>
#include <M5UnitUnifiedKEYBOARD.h>

#define TAB5KBD_QUEUE_CAP (64)

static m5::unit::UnitUnified s_units;
static m5::unit::UnitTab5Keyboard s_keyboard;
static uint8_t s_available = 0;
static uint8_t s_prev_modifier = 0;
static uint8_t s_queue[TAB5KBD_QUEUE_CAP];
static uint8_t s_queue_num = 0;
static uint8_t s_queue_idx = 0;

static void tab5kbd_queue_event(uint8_t key_code) {
    if (key_code != NANO_KEY_IDLE && s_queue_num < TAB5KBD_QUEUE_CAP) {
        s_queue[s_queue_num++] = key_code;
    }
}

static uint8_t tab5kbd_map_hid(uint8_t keycode, uint8_t modifier) {
    switch (keycode) {
        case 0x28: return NANO_KEY_enter;
        case 0x29: return NANO_KEY_esc;
        case 0x2A: return NANO_KEY_backspace;
        case 0x2B: return NANO_KEY_tab;
        case 0x2C: return NANO_KEY_space;
        case 0x4A: return NANO_KEY_home;
        case 0x4B: return NANO_KEY_pgup;
        case 0x4C: return NANO_KEY_del;
        case 0x4D: return NANO_KEY_end;
        case 0x4E: return NANO_KEY_pgdn;
        case 0x4F: return NANO_KEY_right;
        case 0x50: return NANO_KEY_left;
        case 0x51: return NANO_KEY_down;
        case 0x52: return NANO_KEY_up;
        default: {
            uint8_t ch = (uint8_t)m5::unit::tab5_keyboard::hidUsageToChar(keycode, modifier);
            return (ch >= 0x20 && ch <= 0x7E) ? ch : NANO_KEY_IDLE;
        }
    }
}

static void tab5kbd_process_event(const m5::unit::tab5_keyboard::Event &evt) {
    if (evt.type != m5::unit::tab5_keyboard::EventType::Hid) return;

    // HID 报文自带修饰键快照；仅在修饰键按下沿注入一次，保持项目的粘滞 Ctrl 语义。
    uint8_t pressed_modifiers = evt.modifier & ~s_prev_modifier;
    s_prev_modifier = evt.modifier;
    if (pressed_modifiers & 0x11) tab5kbd_queue_event(NANO_KEY_ctrl);
    if (pressed_modifiers & 0x44) tab5kbd_queue_event(NANO_KEY_alt);
    if (pressed_modifiers & 0x22) tab5kbd_queue_event(NANO_KEY_shift);

    // keycode=0 表示释放或纯修饰键报文；业务层只消费实体键按下事件。
    if (evt.hid.keycode != 0) {
        tab5kbd_queue_event(tab5kbd_map_hid(evt.hid.keycode, evt.modifier));
    }
}

int32_t tab5kbd_init(void) {
    s_available = 0;
    s_prev_modifier = 0;
    s_queue_num = 0;
    s_queue_idx = 0;

    auto cfg = s_keyboard.config();
    cfg.mode = m5::unit::tab5_keyboard::Mode::HID;
    cfg.irq_pin = 50;
    s_keyboard.config(cfg);

    Wire.end();
    Wire.begin(0, 1, s_keyboard.component_config().clock);
    if (!s_units.add(s_keyboard, Wire) || !s_units.begin()) {
        Serial.println("Tab5 Keyboard: not detected");
        return -1;
    }

    s_available = 1;
    Serial.printf("Tab5 Keyboard: ready (fw %02X, HID mode)\n", s_keyboard.firmwareVersion());
    return 0;
}

int32_t tab5kbd_poll(uint8_t *key_code) {
    if (!s_available || !key_code) return 0;
    if (s_queue_idx < s_queue_num) {
        *key_code = s_queue[s_queue_idx++];
        if (s_queue_idx >= s_queue_num) { s_queue_num = 0; s_queue_idx = 0; }
        return 1;
    }

    s_units.update();
    while (!s_keyboard.empty()) {
        const auto evt = s_keyboard.oldest();
        tab5kbd_process_event(evt);
        s_keyboard.discard();
    }

    if (s_queue_idx < s_queue_num) {
        *key_code = s_queue[s_queue_idx++];
        if (s_queue_idx >= s_queue_num) { s_queue_num = 0; s_queue_idx = 0; }
        return 1;
    }
    return 0;
}

#else

int32_t tab5kbd_init(void) {
    return -1;
}

int32_t tab5kbd_poll(uint8_t *key_code) {
    (void)key_code;
    return 0;
}

#endif
