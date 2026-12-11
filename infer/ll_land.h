// ===============================================================================
// ll_land —— 地景模块：贴图地景 / 实时海洋（波场 + 海面着色）/ 随机岛屿地形
//
// 输入：相机与天文时刻（ll_core）、天景的环境光（ll_atmo 的 Ll_Atmo_Env /
//       ll_atmo_sky_radiance / ll_atmo_night_eval —— 单向依赖，天景不依赖本模块）。
// 输出：直接写入帧缓冲；观察者位置回读（回绕/不钻地钳制后的真实值）。
// ===============================================================================
#ifndef __NANO_LL_LAND_H__
#define __NANO_LL_LAND_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

#include "graphics.h"
#include "ll_core.h"
#include "ll_atmo.h"

// ===============================================================================
// 海况 / 大气可调参数（默认值 = linglong.html 中 web-ocean 移植的默认值，
// 其中观察高度按需求取 5m、泡沫 0、浑浊度取区间最小值、霾 0、能见度取最大值）
// ===============================================================================
typedef struct Linglong_Ocean_Config {
    float cam_y;        // 观察者高度（m）；由 linglong_ocean_set_observer 同步，勿直接设
    float wind_u;       // 10m 风速 m/s
    float wind_dir;     // 波浪行进罗盘方位角（0=北，90=东）
    float fetch;        // 风区长度 m
    float swell_hs;     // 涌浪有效波高 m
    float swell_dir;    // 涌浪方向（罗盘方位角）
    float swell_len;    // 涌浪谱峰波长 m
    float foam;         // 泡沫（白帽）强度，0 = 不显示
    float turbidity;    // 水体浑浊度（0.2 深水暗蓝 ~ 3 浑浊）
    float haze;         // 气溶胶霾倍率（0 = 清透空气）
    float fog_floor;    // 大气透视消光系数 1/m（默认 2e-5 ≈ 150km 能见度）
} Linglong_Ocean_Config;

// ===============================================================================
// 可调档位表（玲珑仪设置界面用；档位序号存在 Linglong_Config，本模块负责映射到物理量）
// ===============================================================================
typedef struct {
    int32_t        level;
    const wchar_t *name;
    float          value;
} Linglong_Ocean_Option;

// 观察高度：5 / 50 / 200 / 1000 / 20000 m（默认 5m）
// 涌浪波高：无 / 0.5 / 1.0 / 1.8（默认）/ 2.5 / 3.5 m
// 涌浪波长：30 / 60 / 90 / 120（默认）/ 160 / 220 / 300 m
const Linglong_Ocean_Option *linglong_ocean_height_options(int32_t *count);
const Linglong_Ocean_Option *linglong_ocean_swell_hs_options(int32_t *count);
const Linglong_Ocean_Option *linglong_ocean_swell_len_options(int32_t *count);

// 按档位序号更新海况（其余参数保持模块默认）。内部只重建真正受影响的部分。
void linglong_ocean_set_levels(int32_t swell_hs_level, int32_t swell_len_level);

// 观察者（相机）世界位置：x 东、y 上（平均海平面 0）、z 北，单位 m。
//   · y 下限钳到 1.5 m（不做水下视角）；
//   · x/z 按世界周期回绕（地形是可平铺周期瓦片，回绕瞬间画面连续）；
//   · 地形就绪时抬到地面以上（不钻地）。
void   linglong_ocean_set_observer(double x, double y, double z);
void   linglong_ocean_get_observer(double *x, double *y, double *z);

// 地形高度（m，相对平均海平面；未启用/未就绪时返回 -WO_ISL_DEEP）。
double linglong_ocean_terrain_height(double x, double z);

// ===============================================================================
// 随机岛屿地形
// ===============================================================================
typedef struct {
    int32_t  enable;    // 0=纯深水；1=随机岛屿
    int32_t  quality;   // 0=省电 1=标准 2=精细
    int32_t  res;       // 高程图分辨率：512 / 1024
    uint32_t seed;      // 0 → 内置默认种子
} Linglong_Terrain_Config;

void    linglong_ocean_terrain_default(Linglong_Terrain_Config *cfg);
void    linglong_ocean_terrain_configure(const Linglong_Terrain_Config *cfg);  // 变更检测 + 懒重建
int32_t linglong_ocean_terrain_progress(void);
int32_t linglong_ocean_terrain_ready(void);
void    linglong_ocean_terrain_regenerate(uint32_t seed);

void linglong_ocean_config_default(Linglong_Ocean_Config *cfg);
void linglong_ocean_configure(const Linglong_Ocean_Config *cfg);

// 每帧准备（地景半边）：先 config（首帧默认值），再由 ll_scene 调天景准备，最后 frames。
void linglong_ocean_prepare(float sun_alt, float sun_azi, float view_f, float sky_radius, int32_t projection);
void ll_land_prepare_config(void);   // 首帧默认配置（原 prepare 开头）
void ll_land_prepare_frames(void);   // 波场烘焙 + 地形渐进生成

// 实时海洋地景绘制：海面（地平线以下）+ 岛屿地形（可露在地平线以上）。
void linglong_ocean_draw_landscape(
    Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection);

// 释放全部堆资源（波场 / 泡沫纹理 / 地形）
void linglong_ocean_free(void);

// ===============================================================================
// 贴图地景（鱼眼照片 / 平面卫星图）：与实时海洋同属地景模块
// ===============================================================================
void ll_land_init(void);            // 分配平面贴图 → 鱼眼的转换缓冲
void ll_land_free_textures(void);   // 释放该缓冲

// 刷新地景贴图（is_flat=1 时按 fov 做平面→鱼眼转换）
void update_landscape(uint8_t *landscape_source, uint32_t width, uint32_t height, int32_t is_flat, float fov);

// 绘制地平线以下的地景（landscape_index 0/1/2）
void draw_horizon(
    Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    float view_height, float sun_alt, int32_t landscape_index,
    int32_t enable_atmosphere_scattering, uint8_t atmo_r, uint8_t atmo_g, uint8_t atmo_b
);

#ifdef __cplusplus
}
#endif

#endif // __NANO_LL_LAND_H__
