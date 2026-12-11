#ifndef __NANO_LL_SCENE_H__
#define __NANO_LL_SCENE_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "graphics.h"
#include "ll_core.h"
#include "ll_atmo.h"
#include "ll_astro.h"
#include "ll_cloud.h"
#include "ll_land.h"


typedef struct Linglong_Config {
    int32_t fb_width;
    int32_t fb_height;
    float sky_radius;
    float center_x;
    float center_y;
    float view_alt;
    float view_azi;
    float view_roll;
    float view_f;

    int32_t year;
    int32_t month;
    int32_t day;
    int32_t hour;
    int32_t minute;
    int32_t second;
    double timezone;
    double longitude;
    double latitude;

    int32_t downsampling_factor;     // 降采样因子（设为0为自动，建议设为2）
    int32_t enable_opt_sym;          // 【废弃】是否启用基于对称性的渲染优化（以画质为代价）
    int32_t enable_opt_lut;          // 是否启用查找表计算加速（以画质为代价）
    int32_t enable_opt_bilinear;     // 是否启用双线性插值以优化画质
 
    int32_t projection;              // 投影算法（0-鱼眼；1-线性透视）
    int32_t sky_model;               // 选择天空模型（0-不启用散射；1-简单散射；2-一次散射；3-二次散射；4-体积云+大气渲染；5-海洋天空）
    int32_t landscape_index;         // 选择地景（0-不启用，地景设为纯黑；1-鱼眼贴图；2-动态地景；3-实时海洋）
    int32_t enable_equatorial_coord; // 是否启用赤道坐标圈
    int32_t enable_horizontal_coord; // 是否启用地平坐标圈（0-不启用；1-仅方位角文字；2-方位角+坐标圈）
    int32_t enable_star_burst;       // 是否启用星芒效果
    int32_t enable_lens_flare;       // 是否启用太阳镜头光晕（离轴色散光斑；默认开）
    int32_t enable_star_name;        // 是否显示恒星名称（0-不显示；1-除行星；2-仅行星；3-全部）
    int32_t enable_planet;           // 是否显示大行星
    int32_t enable_ecliptic_circle;  // 是否显示黄道
    int32_t enable_att_indicator;    // 是否显示姿态指示标记
    int32_t enable_tracking_sun;     // 视线偏航角是否跟踪太阳

    // 体积云参数（仅 sky_model==4 时有效；对应 cloud.c 中已有的云量/云层/精度控制）。
    // 云亮度不在此列：它每帧由太阳高度自动调制（linglong_cloud_brightness_for_sun_alt）。
    int32_t cloud_coverage_level;    // 云量档位 0-5（晴空→疏云→半云→多云→阴天→满云）
    int32_t cloud_layer_mask;        // 云层种类掩码；bit0-浓积云 bit1-高积云 bit2-层积云 bit3-卷层云（15=全部，0=无云）
    int32_t cloud_precision_level;   // 云精度档位 0-2（高/中/低：内部渲染降采样倍数 + ray-march 步距）
    // 是否叠加体积云层（与 sky_model 解耦：任一散射模型上都能叠，对应参考实现
    // linglong.html 的 enable_volumetric_cloud）：0=关 1=开 其它=自动（历史行为：仅 sky_model==4 时开）
    int32_t cloud_enable;

    // 海洋/观察高度参数（观察高度对 sky_model==4/5 或 landscape_index==3 均有效；
    // 档位表见 ll_land.h）。体积云用它决定相机海拔（天空+云层 ray-march 同一来源）。
    // 其余海况（风/泡沫/浑浊度/霾/能见度）按需求固定为模块默认值，不开放给用户。
    int32_t ocean_height_level;      // 观察高度快捷档位 0-7（5m/50m/200m/1000m/4000m/8000m/12000m/20000m）
    int32_t ocean_swell_hs_level;    // 涌浪波高档位 0-5（无/0.5/1.0/1.8/2.5/3.5 m；默认 3=1.8m）
    int32_t ocean_swell_len_level;   // 涌浪波长档位 0-6（30/60/90/120/160/220/300 m；默认 3=120m）

    // 观察者（相机）世界位置：x 东 / y 上 / z 北，单位 m。
    // 漫游模式下由 ui_app 每帧积分；y 是真实高度（上面那个档位只是快捷跳转值），
    // 海洋模块内部会做“不钻地”钳制与水平回绕。
    float   obs_x, obs_y, obs_z;
    int32_t roam_enable;             // 漫游模式开关（控制面板“漫游”按钮）
    int32_t roam_speed_level;        // 漫游速度档位 0-2（10 / 100 / 1000 m/s）

    // 随机岛屿地形（landscape_index==3 时生效；参考 linglong.html 的 === [Islands] ===）
    int32_t terrain_enable;          // 0=纯深水（与移植初版一致，默认）；1=随机岛屿
    int32_t terrain_quality;         // 0=省电 1=标准 2=精细
    int32_t terrain_res;             // 高程图分辨率 512（默认，50m 纹素）/ 1024（25m 纹素）
    uint32_t terrain_seed;           // 地形种子（0 → 内置默认）

    // 以下与天空渲染无关（非render_sky参数）
    int32_t enable_imu;              // 是否启用IMU（使视角随机器姿态旋转）

    float lut_alt_step;              // Inscatter LUT 高度角步长（度），默认 0.5
    float lut_azi_step;              // Inscatter LUT 方位角步长（度），默认 0.5
    float lut_transmittance_step;    // Transmittance LUT 天顶角步长（度），默认 0.5
} Linglong_Config;



void linglong_init(Linglong_Config *cfg);
void linglong_free(void);

// ===============================================================================
// 「云类」（云层掩码）与「云精度」档位表
// 玲珑仪触屏控制面板的对应按钮与控制逻辑共用这一份唯一真源（选项值 + 显示名）。
// ===============================================================================
typedef struct {
    int32_t        value;   // 云类：云层掩码（LINGLONG_CLOUD_LAYER_*）；云精度：档位序号
    const wchar_t *name;    // 按钮上显示的名称
} Linglong_Cloud_Option;

// 返回档位表首地址，*count 写入项数（不会为 0）
const Linglong_Cloud_Option *linglong_cloud_layer_options(int32_t *count);
const Linglong_Cloud_Option *linglong_cloud_precision_options(int32_t *count);

// 体积云层"当前是否生效"的唯一判定（渲染与 UI 共用）：
//   cloud_enable >= 0 时按它（0=关 / 非 0=开）；否则沿用历史行为（仅天空模型 4 叠云）。
static inline int32_t ll_cloud_layer_enabled(int32_t cloud_enable, int32_t sky_model) {
    return (cloud_enable >= 0) ? (cloud_enable != 0) : (sky_model == 4);
}

// 一帧渲染入口（编排层）：构帧 → 天景分遍（底/云/天体/后处理/HUD）→ 地景 → 回读观察者。
// 注：投影/方向图（fisheye_*）已移到 ll_core.h，本头不再重复声明。
// 一帧渲染入口（显式版本）：cloud_enable 与 sky_model 解耦，0=关云层 1=开 其它=自动（仅模型 4）。
void render_sky_ex(Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f,
    int32_t year, int32_t month, int32_t day, int32_t hour, int32_t minute, int32_t second,
    double timezone, double longitude, double latitude,
    int32_t downsampling_factor, int32_t enable_opt_sym, int32_t enable_opt_lut, int32_t enable_opt_bilinear,
    int32_t projection, int32_t sky_model, int32_t landscape_index,
    int32_t enable_equatorial_coord, int32_t enable_horizontal_coord,
    int32_t enable_star_burst, int32_t enable_lens_flare, int32_t enable_star_name,
    int32_t enable_planet, int32_t enable_ecliptic_circle, int32_t enable_att_indicator,
    int32_t enable_tracking_sun,
    int32_t cloud_enable,            // 0=不叠云层 1=叠 其它=自动（仅 sky_model==4）
    int32_t cloud_coverage_level, int32_t cloud_layer_mask, int32_t cloud_precision_level,
    int32_t ocean_swell_hs_level, int32_t ocean_swell_len_level,
    float obs_x, float obs_y, float obs_z,
    int32_t terrain_enable, int32_t terrain_quality, int32_t terrain_res, uint32_t terrain_seed
);

// 兼容入口（cloud_enable=自动 = 历史行为：仅 sky_model==4 时叠云层）
void render_sky(Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f,
    int32_t year, int32_t month, int32_t day, int32_t hour, int32_t minute, int32_t second,
    double timezone, double longitude, double latitude,
    int32_t downsampling_factor,     // 降采样因子（设为0为自动，建议设为2）
    int32_t enable_opt_sym,          // 【废弃】是否启用基于对称性的渲染优化（以画质为代价）
    int32_t enable_opt_lut,          // 是否启用查找表计算加速（以画质为代价）
    int32_t enable_opt_bilinear,     // 是否启用双线性插值以优化画质

    int32_t projection,              // 投影算法（0-鱼眼；1-线性透视）
    int32_t sky_model,               // 选择天空模型（0-不启用散射；1-简单散射；2-一次散射；3-二次散射；4-体积云大气(flower)；5-海洋天空）
    int32_t landscape_index,         // 选择地景（0-不启用，地景设为纯黑；1-鱼眼贴图；2-动态地景；3-实时海洋）
    int32_t enable_equatorial_coord, // 是否启用赤道坐标圈
    int32_t enable_horizontal_coord, // 是否启用地平坐标圈（0-不启用；1-仅方位角文字；2-方位角+坐标圈）
    int32_t enable_star_burst,       // 是否启用星芒效果
    int32_t enable_lens_flare,       // 是否启用太阳镜头光晕（离轴色散光斑；默认开）
    int32_t enable_star_name,        // 是否显示恒星名称（0-不显示；1-除行星；2-仅行星；3-全部）
    int32_t enable_planet,           // 是否显示大行星
    int32_t enable_ecliptic_circle,  // 是否显示黄道
    int32_t enable_att_indicator,    // 是否显示姿态指示标记
    int32_t enable_tracking_sun,     // 视线偏航角是否跟踪太阳
    // 体积云参数（仅 sky_model==4 时有效）
    int32_t cloud_coverage_level,    // 云量档位 0-5
    int32_t cloud_layer_mask,        // 云层种类掩码（bit0-浓积云 / bit1-高积云 / bit2-层积云 / bit3-卷层云）
    int32_t cloud_precision_level,   // 云精度档位 0-2（高/中/低）
    // 海洋/观察高度/地形参数（仅 sky_model==5 或 landscape_index==3 时有效）
    int32_t ocean_swell_hs_level,    // 涌浪波高档位 0-5
    int32_t ocean_swell_len_level,   // 涌浪波长档位 0-6
    float obs_x, float obs_y, float obs_z,   // 观察者世界位置（m；x 东 y 上 z 北）
    int32_t terrain_enable,          // 岛屿地形开关
    int32_t terrain_quality,         // 地形精度档位 0-2
    int32_t terrain_res,             // 高程图分辨率 512/1024
    uint32_t terrain_seed            // 地形种子
);

#ifdef __cplusplus
}
#endif

#endif
