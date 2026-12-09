// font_scale.c - 语义字号（小/中/大）与像素字号的换算、运行时调整与持久化
#include "font_scale.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hal_fs.h"
#include "platform.h"

// 预置表：逻辑分辨率 → 小/中/大（中号 = 标准大小，由产品定义）
typedef struct {
    int32_t k2;            // 2 * k：k = min(W/320, H/240)，用整数×2 避免浮点
    int32_t px[FONT_ROLE_COUNT];
} FontScalePreset;

static const FontScalePreset PRESETS[] = {
    { 2, { 10, 12, 16 } },   // 320x240（k = 1.0）
    { 3, { 12, 18, 24 } },   // 480x360（k = 1.5）
    { 4, { 18, 24, 32 } },   // 640x480（k = 2.0）
    { 6, { 24, 36, 48 } },   // 960x720（k = 3.0）
};
#define PRESET_NUM ((int32_t)(sizeof(PRESETS) / sizeof(PRESETS[0])))

static int32_t  s_px[FONT_ROLE_COUNT];
static int32_t  s_custom[FONT_ROLE_COUNT];      // 1 = 用户改过
static int32_t  s_inited = 0;
static int32_t  s_locked = 0;          // 1 = 预置字库模式（三档固定 12/12/16）
static uint32_t s_generation = 1;

// 预置字库模式下的固定三档
static const int32_t PRESET_PX[FONT_ROLE_COUNT] = {
    FONT_SCALE_PRESET_SMALL, FONT_SCALE_PRESET_MEDIUM, FONT_SCALE_PRESET_LARGE
};

void font_scale_lock(int32_t on) {
    int32_t i;
    on = (on != 0) ? 1 : 0;
    if (s_locked == on) return;
    s_locked = on;
    for (i = 0; i < FONT_ROLE_COUNT; i++) {
        s_px[i] = font_scale_default_px((font_role_t)i);
        s_custom[i] = 0;
    }
    s_generation++;
}

int32_t font_scale_locked(void) {
    return s_locked;
}

#define FONT_SCALE_FILE PLATFORM_ROOT_DIR "/data/font_scale.txt"

static int32_t clamp_px(int32_t px) {
    if (px < FONT_SCALE_MIN_PX) return FONT_SCALE_MIN_PX;
    if (px > FONT_SCALE_MAX_PX) return FONT_SCALE_MAX_PX;
    return px;
}

// 当前逻辑分辨率的 k×2（下限 1，避免除零）
static int32_t screen_k2(void) {
    int32_t w = (int32_t)SCREEN_WIDTH;
    int32_t h = (int32_t)SCREEN_HEIGHT;
    int32_t k2w, k2h;
    if (w < 1) w = 320;
    if (h < 1) h = 240;
    k2w = (w * 2 + 160) / 320;      // round(2 * w/320)
    k2h = (h * 2 + 120) / 240;      // round(2 * h/240)
    return (k2w < k2h) ? k2w : k2h;
}

int32_t font_scale_default_px(font_role_t role) {
    int32_t k2, i;
    if (role < 0 || role >= FONT_ROLE_COUNT) return 16;
    if (s_locked) return PRESET_PX[role];   // 预置字库：与分辨率无关
    k2 = screen_k2();

    // 表内：命中直接取；表外：按 k2 在相邻两项间线性插值（钳位到首尾）
    if (k2 <= PRESETS[0].k2) return PRESETS[0].px[role];
    if (k2 >= PRESETS[PRESET_NUM - 1].k2) return PRESETS[PRESET_NUM - 1].px[role];
    for (i = 0; i + 1 < PRESET_NUM; i++) {
        if (k2 >= PRESETS[i].k2 && k2 <= PRESETS[i + 1].k2) {
            int32_t k0 = PRESETS[i].k2, k1 = PRESETS[i + 1].k2;
            int32_t p0 = PRESETS[i].px[role], p1 = PRESETS[i + 1].px[role];
            int32_t num = (p1 - p0) * (k2 - k0);
            int32_t den = (k1 - k0);
            int32_t px = p0 + (num + den / 2) / den;   // 四舍五入
            return clamp_px(px);
        }
    }
    return PRESETS[0].px[role];
}

int32_t font_scale_px(font_role_t role) {
    if (role < 0 || role >= FONT_ROLE_COUNT) return 16;
    if (!s_inited) font_scale_init();
    return s_px[role];
}

int32_t font_scale_set_px(font_role_t role, int32_t px) {
    if (role < 0 || role >= FONT_ROLE_COUNT) return 0;
    if (!s_inited) font_scale_init();
    if (s_locked) return s_px[role];        // 预置字库模式不响应用户调节
    px = clamp_px(px);
    if (s_px[role] != px) {
        s_px[role] = px;
        s_generation++;
    }
    s_custom[role] = (px != font_scale_default_px(role)) ? 1 : 0;
    return s_px[role];
}

int32_t font_scale_step(font_role_t role, int32_t dir) {
    if (role < 0 || role >= FONT_ROLE_COUNT) return 0;
    return font_scale_set_px(role, font_scale_px(role) + ((dir >= 0) ? 1 : -1));
}

int32_t font_scale_custom(font_role_t role) {
    if (role < 0 || role >= FONT_ROLE_COUNT) return 0;
    if (!s_inited) font_scale_init();
    return s_custom[role];
}

void font_scale_reset(void) {
    int32_t i;
    for (i = 0; i < FONT_ROLE_COUNT; i++) {
        s_px[i] = font_scale_default_px((font_role_t)i);
        s_custom[i] = 0;
    }
    s_generation++;
    (void)font_scale_save();
}

uint32_t font_scale_generation(void) {
    return s_generation;
}

// ---------------------------------------------------------------------------
// 持久化：一行三整数（"小 中 大"），解析失败按未设置处理
// ---------------------------------------------------------------------------
int32_t font_scale_load(void) {
    uint8_t *buf = NULL;
    size_t size = 0;
    int32_t v[FONT_ROLE_COUNT];
    int32_t i, got = 0;

    if (platform_read_file_to_buffer(FONT_SCALE_FILE, &buf, &size) != 0 || buf == NULL) {
        return -1;
    }
    {
        char text[64];
        size_t n = (size < sizeof(text) - 1) ? size : sizeof(text) - 1;
        memcpy(text, buf, n);
        text[n] = '\0';
        free(buf);
        got = sscanf(text, "%d %d %d", &v[0], &v[1], &v[2]);
    }
    if (got != FONT_ROLE_COUNT) return -1;

    for (i = 0; i < FONT_ROLE_COUNT; i++) {
        s_px[i] = clamp_px(v[i]);
        s_custom[i] = (s_px[i] != font_scale_default_px((font_role_t)i)) ? 1 : 0;
    }
    s_generation++;
    return 0;
}

int32_t font_scale_save(void) {
    char text[64];
    int32_t n = snprintf(text, sizeof(text), "%d %d %d\n",
                         (int)s_px[0], (int)s_px[1], (int)s_px[2]);
    extern void am_native_fs_on_write(const char *path, const uint8_t *data, size_t size)
        __attribute__((weak));
    if (n <= 0) return -1;
    // data/ 目录不一定存在（WASM 的资源清单本来就不下发 data/），先建父目录
    (void)platform_mkdir(PLATFORM_ROOT_DIR "/data");
    if (platform_write_buffer_to_file(FONT_SCALE_FILE, (const uint8_t *)text, (size_t)n) != 0) {
        return -1;
    }
    // WASM：MEMFS 是内存文件系统，真正落盘要靠 am_native_Fs 的弱钩子写进 IndexedDB
    if (am_native_fs_on_write) am_native_fs_on_write(FONT_SCALE_FILE, (const uint8_t *)text, (size_t)n);
    return 0;
}

// ---------------------------------------------------------------------------
void font_scale_init(void) {
    int32_t i;
    s_inited = 1;
    s_locked = 0;
    for (i = 0; i < FONT_ROLE_COUNT; i++) {
        s_px[i] = font_scale_default_px((font_role_t)i);
        s_custom[i] = 0;
    }
    (void)font_scale_load();   // 有用户覆盖则覆盖上面的预置值
    s_generation++;
}
