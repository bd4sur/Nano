// font_scale.h - 语义字号（小/中/大）与具体像素字号之间的全局换算
//
// 【为什么】GUI 里到处写死 `GFX_FONT_ALPHA_12` / `_16` 这类"字面像素字号"，一旦换逻辑
// 分辨率（320x240 → 480x360 → 640x480 → 960x720）或让用户调整字号，几百处调用点都要改。
// 本模块把「语义档位」和「物理字号」解耦：
//
//   语义档位 font_role_t  ←→  像素字号 px（按逻辑分辨率预置，运行时可调）
//
// 预置表（中号 = 标准大小，由产品定义）：
//
//   逻辑分辨率  小   中   大
//   320x240     10   12   16
//   480x360     12   18   24
//   640x480     18   24   32
//   960x720     24   36   48
//
// 其它分辨率按 k = min(W/320, H/240) 在表内分段线性插值（表外钳位）。
//
// 【持久化】用户改过的档位写到 PLATFORM_ROOT_DIR "/data/font_scale.txt"
// （WASM 经 nano-store/IndexedDB 落盘，ESP32/Linux 落 SD/本地文件）。
//
// 【兼容】旧的字面 id（GFX_FONT_ALPHA_12/_16）语义映射见 graphics.c 的
// gfx_font_resolve()：_12 → 中号（正文/次要文本）、_16 → 大号（正文标题），
// 于是"同样的代码在更高分辨率下自动变大"。
#ifndef FONT_SCALE_H
#define FONT_SCALE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    FONT_ROLE_SMALL = 0,    // 小号：脚注/次要信息
    FONT_ROLE_MEDIUM,       // 中号：标准正文（= 旧 GFX_FONT_ALPHA_12 的语义）
    FONT_ROLE_LARGE,        // 大号：标题/强调（= 旧 GFX_FONT_ALPHA_16 的语义）
    FONT_ROLE_COUNT
} font_role_t;

// 字号允许范围（上限受字形缓存槽位约束：48x48 能装下 36px 字形；更大字号会退化为
// 每帧重栅格化，故这里钳到 48）
#define FONT_SCALE_MIN_PX   (8)
#define FONT_SCALE_MAX_PX   (48)

// 「预置字库」模式（内置于固件的 12px/16px 等宽字模）下的固定字号：
// 小 = 中 = 12px、大 = 16px，与逻辑分辨率无关，且不受用户调节。
#define FONT_SCALE_PRESET_SMALL  (12)
#define FONT_SCALE_PRESET_MEDIUM (12)
#define FONT_SCALE_PRESET_LARGE  (16)

// 初始化：按当前逻辑分辨率取预置值，再叠加用户持久化的覆盖值。幂等，可重复调用。
void font_scale_init(void);

// 当前分辨率下的预置值（不含用户覆盖）
int32_t font_scale_default_px(font_role_t role);

// 当前生效的字号（px）
int32_t font_scale_px(font_role_t role);

// 运行时设置（钳位到 [MIN,MAX]，返回实际生效值）。不写盘，调用方按需 save。
int32_t font_scale_set_px(font_role_t role, int32_t px);

// ±1 步进（设置页的 -/+ 按钮用），返回生效值
int32_t font_scale_step(font_role_t role, int32_t dir);

// 该档位是否被用户改过（1 = 自定义，0 = 跟随预置）
int32_t font_scale_custom(font_role_t role);

// 全部恢复为当前分辨率的预置值
void font_scale_reset(void);

// 变更计数：字号或分辨率变化时 +1，供上层（字形缓存/布局）判定是否需要重排
uint32_t font_scale_generation(void);

// 锁定/解锁「预置字库」模式：锁定后三档固定为 12/12/16（与分辨率无关），
// set_px/step 一律无效（返回当前生效值）。由字体管理器的选择（font_manager_select）驱动。
void font_scale_lock(int32_t on);
int32_t font_scale_locked(void);

// 持久化（0 = 成功）
int32_t font_scale_load(void);
int32_t font_scale_save(void);

#ifdef __cplusplus
}
#endif

#endif /* FONT_SCALE_H */
