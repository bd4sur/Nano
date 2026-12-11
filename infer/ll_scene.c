#include <stdlib.h>
#include <stdint.h>
#include <stdio.h>
#include <math.h>
#include <string.h>

#include "platform.h"
#include "graphics.h"

#include "ll_core.h"
#include "ll_astro.h"
#include "ll_atmo.h"
#include "ll_cloud.h"
#include "ll_land.h"
#include "ll_scene.h"
#include "ephemeris.h"

#ifndef M_PI
    #define M_PI (3.14159265358979323846)
#endif

#ifndef M_PI_2
    # define M_PI_2 (1.57079632679489661923)
#endif

#define MIN(x,y) (((x) < (y)) ? (x) : (y))
#define MAX(x,y) (((x) > (y)) ? (x) : (y))












// ===============================================================================
// 云类 / 云精度 档位表（玲珑仪触屏控制面板与控制逻辑共用，见 ll_scene.h）
// ===============================================================================

// 云类：云层掩码循环（四层；多开一层，逐像素 ray-march 的成本就上一档）
// 名称按云属给出（与参考实现一致）：浓积云 0.8~4.1km、高积云 3~6.2、层积云 6.2~9.4、卷层云 9.4~11
static const Linglong_Cloud_Option S_CLOUD_LAYER_OPTIONS[] = {
    { LINGLONG_CLOUD_LAYER_AC,                                       L"高积云" },
    { LINGLONG_CLOUD_LAYER_CU,                                       L"浓积云" },
    { LINGLONG_CLOUD_LAYER_CU | LINGLONG_CLOUD_LAYER_AC,                   L"积云+高积" },
    { LINGLONG_CLOUD_LAYER_AC | LINGLONG_CLOUD_LAYER_SC,                   L"高+层积" },
    { LINGLONG_CLOUD_LAYER_ALL,                                      L"全部" },
    { 0,                                                       L"无云" },
};
#define S_CLOUD_LAYER_OPTION_NUM ((int32_t)(sizeof(S_CLOUD_LAYER_OPTIONS) / sizeof(S_CLOUD_LAYER_OPTIONS[0])))

// 云精度：档位序号 → 内部渲染降采样倍数 + ray-march 目标采样步距（km）。
// 中间档 = cloud.c 的 CLOUD_OPT_* 默认（发布值），实测见 doc/AGENTS.md。
static const Linglong_Cloud_Option S_CLOUD_PRECISION_OPTIONS[] = {
    { 0, L"高" },   // 全分辨率 + flower 原步距 0.0625km（WASM 单线程仅低层 ≈3fps）
    { 1, L"中" },   // 半分辨率 + 0.25km（默认，≈12fps）
    { 2, L"低" },   // 1/3 分辨率 + 0.5km（≈20fps，云边缘明显变柔）
};
#define S_CLOUD_PRECISION_OPTION_NUM ((int32_t)(sizeof(S_CLOUD_PRECISION_OPTIONS) / sizeof(S_CLOUD_PRECISION_OPTIONS[0])))

// 云精度档位 → 渲染参数（与 S_CLOUD_PRECISION_OPTIONS 一一对应）
typedef struct {
    int   render_scale;
    float step_nominal_km;
} Linglong_Cloud_Precision;
static const Linglong_Cloud_Precision S_CLOUD_PRECISION_PARAMS[] = {
    { 1, 0.0625f },
    { 2, 0.25f },
    { 3, 0.5f },
};

const Linglong_Cloud_Option *linglong_cloud_layer_options(int32_t *count) {
    if (count) *count = S_CLOUD_LAYER_OPTION_NUM;
    return S_CLOUD_LAYER_OPTIONS;
}

const Linglong_Cloud_Option *linglong_cloud_precision_options(int32_t *count) {
    if (count) *count = S_CLOUD_PRECISION_OPTION_NUM;
    return S_CLOUD_PRECISION_OPTIONS;
}

// ===============================================================================
// 初始化天象仪语境
// ===============================================================================

void linglong_init(Linglong_Config *cfg) {

    ll_land_init();

    cfg->fb_width = 0;
    cfg->fb_height = 0;
    cfg->sky_radius = 0;
    cfg->center_x = 0;
    cfg->center_y = 0;
    cfg->view_alt = 90.0f;
    cfg->view_azi = 180.0f;
    cfg->view_roll = 0.0f;
    cfg->view_f = 1.0f;

    cfg->year = 2026;
    cfg->month = 2;
    cfg->day = 17;
    cfg->hour = 12;
    cfg->minute = 0;
    cfg->second = 0;
    cfg->timezone = 8.0;
    cfg->longitude = 119.0;
    cfg->latitude = 31.0;

    cfg->downsampling_factor = 0;     // 降采样因子（设为0为自动，建议设为2）
    cfg->enable_opt_sym = 0;          // 【废弃】是否启用基于对称性的渲染优化（以画质为代价）
    cfg->enable_opt_lut = 0;          // 是否启用查找表计算加速（以画质为代价）
    cfg->enable_opt_bilinear = 1;     // 是否启用双线性插值以优化画质

    cfg->projection = 0;              // 投影算法（0-鱼眼；1-线性透视）
#if (LL_ENABLE_OCEAN_SKY && LL_ENABLE_LAND_OCEAN)
    cfg->sky_model = 5;               // 默认天空模型：海洋天空（Hillaire LUT 大气）
    cfg->landscape_index = 3;         // 默认地景：实时海洋（web-ocean 移植）
#else
    // 未编入海洋模块的平台（动态地景关闭，如 M5Stack）退回二次散射 + 鱼眼地景贴图：
    // 模型 5 / 地景 3 在该平台上分别退化为二次散射 / 纯黑地景，观感不如原默认值。
    cfg->sky_model = 3;               // 选择天空模型（0-不启用散射；1-简单散射；2-一次散射；3-二次散射）
    cfg->landscape_index = 1;         // 选择地景（0-不启用，地景设为纯黑；1-鱼眼贴图；2-动态地景）
#endif
    cfg->enable_equatorial_coord = 0; // 是否启用赤道坐标圈
    cfg->enable_horizontal_coord = 1; // 是否启用地平坐标圈（0-不启用；1-仅方位角文字；2-方位角+坐标圈）
    cfg->enable_star_burst = 0;       // 星芒效果（太阳十字星芒）：默认关（与镜头光晕二选一，避免两道叠加）
    cfg->enable_lens_flare = 1;       // 是否启用太阳镜头光晕（离轴色散光斑；默认开）
    cfg->enable_star_name = 0;        // 是否显示恒星名称（0-不显示；1-除行星；2-仅行星；3-全部）
    cfg->enable_planet = 1;           // 是否显示大行星
    cfg->enable_ecliptic_circle = 0;  // 是否显示黄道
    cfg->enable_att_indicator = 0;    // 是否显示姿态指示标记
    cfg->enable_tracking_sun = 0;     // 视线偏航角是否跟踪太阳

    cfg->enable_imu = 1;              // 是否启用IMU（使视角随机器姿态旋转）

    // 体积云参数（sky_model==4 时生效；档位/亮度与 cloud.c 独立应用的默认一致）
    // 云量档位（多云）：与参考实现 linglong.html 的默认档一致（4/6）。此前的「半云」
    // 在只有高积云时观感刚好，但浓积云（云底 1.0km 的积云塔）的覆盖率映射在「半云」
    // 档几乎不出云团、只成一层薄纱——它的门限标定是给「多云~满云」这段用的。
    cfg->cloud_coverage_level = 3;
    // 云层种类默认浓积云（0.8~4.1km，云底 1.0km 的积云塔）：四层叠满时逐像素 ray-march
    // 成本过高（WASM 单线程下约 1fps），单开一层时选观感最像“常见晴天积云”的那层。
    // 浓积云每样本 3 次带 mip 的 3D 噪声 + 1 次 curl，比高积云重约 20%（见 doc/AGENTS.md）。
    cfg->cloud_layer_mask = LINGLONG_CLOUD_LAYER_CU;
    cfg->cloud_precision_level = 1;   // 云精度档位（0-高 1-中 2-低；中 = 半分辨率 + 0.25km 步距）
    // 体积云层与大气散射模型解耦（参考实现 linglong.html 的 enable_volumetric_cloud）：
    // 负值 = 自动（沿用历史行为：仅天空模型 4 叠云层），保持旧配置/旧观感逐像素不变；
    // 0 = 任何模型都不叠云；1 = 任何模型都叠云（模型 1/2/3/5 上叠云是新能力）。
    cfg->cloud_enable = -1;

    // 海洋参数（sky_model==5 或 landscape_index==3 时生效；与 celestial_ocean.c 的模块默认一致）
    cfg->ocean_height_level = 0;      // 观察高度快捷档位：5m（真实高度见 obs_y）
    cfg->ocean_swell_hs_level = 3;    // 涌浪波高：1.8m（档位 无/0.5/1.0/1.8/2.5/3.5m）
    cfg->ocean_swell_len_level = 3;   // 涌浪波长：120m（档位 30/60/90/120/160/220/300m）

    // 观察者（相机）世界位置与漫游：开局站在世界原点、离海面 5m，正对主角岛。
    cfg->obs_x = 0.0f;
    cfg->obs_y = 5.0f;
    cfg->obs_z = 0.0f;
    cfg->roam_enable = 0;             // 漫游模式默认关闭（控制面板“漫游”开启）
    cfg->roam_speed_level = 1;        // 速度档：10 / 100（默认）/ 1000 m/s

    // 随机岛屿地形（landscape_index==3 时生效）：默认关闭（纯深水海面，即移植初版观感）
    // 512² 高程图（50m 纹素）；需要岛屿时在设置界面「岛屿地形」打开
    cfg->terrain_enable = 0;
    cfg->terrain_quality = 1;
    cfg->terrain_res = 512;
    cfg->terrain_seed = 20260324u;

    cfg->lut_alt_step = 0.5f;         // Inscatter LUT 高度角步长（度）
    cfg->lut_azi_step = 0.5f;         // Inscatter LUT 方位角步长（度）
    cfg->lut_transmittance_step = 0.5f; // Transmittance LUT 天顶角步长（度）

    // 同步 LUT 步长到 ll_atmo（内部按需分配 LUT）
    ll_atmo_set_lut_steps(cfg->lut_alt_step, cfg->lut_azi_step, cfg->lut_transmittance_step);
}


// ===============================================================================
// 释放天象仪资源
// ===============================================================================

void linglong_free(void) {
    fisheye_dir_map_free();
    ll_atmo_free();
    ll_atmo_free_ocean();
    linglong_ocean_free();
    ll_land_free_textures();
}


// ===============================================================================
// 渲染整个天空
// ===============================================================================

void render_sky_ex(Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f,
    int32_t year, int32_t month, int32_t day, int32_t hour, int32_t minute, int32_t second,
    double timezone, double longitude, double latitude,
    int32_t downsampling_factor,     // 降采样因子（设为0为自动，建议设为2）
    int32_t enable_opt_sym,          // 【废弃】是否启用基于对称性的渲染优化（以画质为代价）
    int32_t enable_opt_lut,          // 是否启用查找表计算加速（以画质为代价）
    int32_t enable_opt_bilinear,     // 是否启用双线性插值以优化画质

    int32_t projection,              // 投影算法（0-鱼眼；1-线性透视）
    int32_t sky_model,               // 选择天空模型（0-不启用散射；1-简单散射；2-一次散射；3-二次散射；4-体积云+大气渲染；5-海洋天空）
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
    // 体积云层开关（与 sky_model 解耦）：0=不叠云 1=叠云 其它=自动（仅 sky_model==4）
    int32_t cloud_enable,
    // 体积云参数（叠云层时有效；sky_model==4 时同时决定背景大气）
    int32_t cloud_coverage_level,    // 云量档位 0-5
    int32_t cloud_layer_mask,        // 云层种类掩码（bit0-浓积云 / bit1-高积云 / bit2-层积云 / bit3-卷层云）
    int32_t cloud_precision_level,   // 云精度档位 0-2（高/中/低）
    // 海洋/观察者/地形参数（仅 sky_model==5 或 landscape_index==3 时有效；档位表见 ll_land.h）
    int32_t ocean_swell_hs_level,    // 涌浪波高档位 0-5
    int32_t ocean_swell_len_level,   // 涌浪波长档位 0-6
    float obs_x, float obs_y, float obs_z,   // 观察者世界位置（m；x 东 y 上 z 北）
    int32_t terrain_enable,          // 岛屿地形开关（0=纯深水）
    int32_t terrain_quality,         // 地形精度档位 0-2
    int32_t terrain_res,             // 高程图分辨率 512/1024
    uint32_t terrain_seed            // 地形种子
) {

    uint32_t fb_width = gfx->width;
    uint32_t fb_height = gfx->height;

    if (fb_width < (int32_t)sky_radius * 2 || fb_height < (int32_t)sky_radius * 2 ||
        center_x < (int32_t)sky_radius || (fb_width - center_x) < (int32_t)sky_radius ||
        center_y < (int32_t)sky_radius || (fb_height - center_y) < (int32_t)sky_radius
    ) {
        return;
    }

    // 计算太阳位置
    double sun_azi = 0.0;
    double sun_alt = 0.0;
    where_is_the_sun(year, month, day, hour, minute, second, timezone, longitude, latitude, &sun_azi, &sun_alt);

    // 视线跟踪太阳
    if (enable_tracking_sun) {
        view_azi = sun_azi;
        // view_alt = MAX(0.0f, sun_alt);
    }

    float sun_x = 0.0f;
    float sun_y = 0.0f;
    float sun_z = 0.0f;
    horizontal_to_xyz(sun_azi, sun_alt, sky_radius, &sun_x, &sun_y, &sun_z);

    float sun_proj_x = 0.0f;
    float sun_proj_y = 0.0f;
    fisheye_project(sun_azi, sun_alt, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &sun_proj_x, &sun_proj_y);

    // 初始化方向图和预积分 LUT。
    // 方向图：散射模型 1~3 的可选加速（enable_opt_lut）与实时海洋地景（landscape_index==3）
    // 共用同一张缓存——两者都逐像素需要「屏幕像素 → 地平系方向」。
    int32_t want_lut_opt = (enable_opt_lut && sky_model > 0 && sky_model < 4) ? 1 : 0;
    int32_t want_dir_map = want_lut_opt;
#if LL_ENABLE_LAND_OCEAN
    if (landscape_index == 3) want_dir_map = 1;
#endif
    if (want_dir_map) {
        fisheye_dir_map_refresh(fb_width, fb_height,
            sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection);
    }
    if (want_lut_opt) {
        sky_transmittance_lut_init();
        sky_inscatter_lut_update(sun_x, sun_y, sun_z, (float)sun_alt, (float)sun_azi, sky_model);
    }

    // 实时海洋 / 海洋天空（web-ocean 移植）：先应用设置界面里的海况档位，再每帧准备
    // （推进海面动画时间 + 按需重建三张大气 LUT + 烘焙波场；两者共用同一份数据）。
    // set_levels 内部做参数比对，档位未变时是空操作（不会每帧重烘）。
    if (sky_model == 5 || landscape_index == 3) {
        // 观察者位置先落到模块（内部做世界周期回绕 + 不钻地钳制 + 高度下限），
        // 再按档位设海况、按配置设地形，最后 prepare（推进动画 / 重建 LUT / 渐进生成地形）。
        linglong_ocean_set_observer((double)obs_x, (double)obs_y, (double)obs_z);
        linglong_ocean_set_levels(ocean_swell_hs_level, ocean_swell_len_level);
        {
            Linglong_Terrain_Config tc;
            linglong_ocean_terrain_default(&tc);
            tc.enable  = (terrain_enable != 0) ? 1 : 0;
            tc.quality = terrain_quality;
            tc.res     = terrain_res;
            tc.seed    = terrain_seed;
            linglong_ocean_terrain_configure(&tc);
        }
        linglong_ocean_prepare((float)sun_alt, (float)sun_azi, f, sky_radius, projection);
    }

    // 天空绘制范围的屏幕坐标
    // int32_t y1 = (int32_t)floorf(center_y - sky_radius);
    // int32_t y2 = (int32_t)floorf(center_y + sky_radius);
    // int32_t x1 = (int32_t)floorf(center_x - sky_radius);
    // int32_t x2 = (int32_t)floorf(center_x + sky_radius);
    int32_t y1 = 0;
    int32_t y2 = fb_height;
    int32_t x1 = 0;
    int32_t x2 = fb_width;

    ////////////////////////////
    // 大气散射 / 体积云天空
    ////////////////////////////

    // 用于计算地景近地大气散射的天光平均色相
    float atmo_r = 0;
    float atmo_g = 0;
    float atmo_b = 0;

    // 体积云：天空与云拆成两遍渲染（见 ll_cloud.h 的 LINGLONG_CLOUD_PASS_* / linglong.html 的
    // “sky_only + 解耦云层”）。云层与散射模型解耦：
    //   · bg_cloud_atmo：背景天穹由云内核的 flower 大气负责（历史“模型 4”）；
    //   · want_cloud   ：是否把体积云层叠到当前背景上（任意模型都可以）。
    // 参考实现（linglong.html render_all）就是这条结构：模型 5 的天空按 sky_only 渲染，
    // 云层与其它模型一样走解耦云通道。
    Linglong_Cloud_Render_Params cp;
    memset(&cp, 0, sizeof(cp));
    int32_t cloud_pass_valid = 0;
    int32_t clouds_nearer_ground = 0;
    float cloud_cam_alt_km = 0.0f;

    const int32_t bg_cloud_atmo = (sky_model == 4);
    const int32_t want_cloud   = (cloud_enable >= 0) ? (cloud_enable != 0) : bg_cloud_atmo;

    if (bg_cloud_atmo || want_cloud) {
        // 云内核参数（光源/相机/云量/精度）。背景为模型 4 时它同时驱动天空遍；
        // 其它模型下只驱动云层遍。
        // 太阳镜头光晕在云内核中不自叠（天象仪自己绘制太阳与星芒），
        // 太阳/月亮/恒星/坐标圈/地景仍由后续步骤叠加绘制。

        // 相机姿态：地平天球（方位角自北、仰角；roll 绕视线轴）
        // → 云渲染 y-up 世界（x东 y上 z南）：yaw=180°-azi, pitch=alt, roll=view_roll
        float norm_azi = fmodf(view_azi, 360.0f);
        if (norm_azi < 0) norm_azi += 360.0f;
        cp.yaw_rad = to_rad_float(180.0f - norm_azi);
        cp.pitch_rad = to_rad_float(MAX(-90.0f, MIN(90.0f, view_alt)));
        cp.roll_rad = to_rad_float(view_roll);
        // 投影映射：天象仪 0=鱼眼 / 1=线性透视 → 云渲染 0=透视 / 1=鱼眼
        cp.proj = (projection == 1) ? 0 : 1;
        if (projection == 1) {
            // 透视：屏幕半高对应半视场角 atan(1/f)（f 为天象仪 view_f）
            float half = atanf(1.0f / MAX(0.05f, f));
            cp.fov_deg = (int)lrintf(to_deg_float(half));
            if (cp.fov_deg < 2) cp.fov_deg = 2;
            if (cp.fov_deg > 89) cp.fov_deg = 89;
        } else {
            // 鱼眼：天象仪等距投影以「天球盘半径 sky_radius = min(W,H)/2」为 90° 基准
            // （θ = (π/2)·r/(sky_radius·f)），而云内核鱼眼以「屏幕对角」为 fov_deg 基准
            // （θ = fov_deg·(r/(H/2))/fishRmax）。两者逐像素对齐需乘 aspect 因子：
            //   fov_deg = 90° · fishRmax · (H/2)/sky_radius / f
            // 320×240、f=1 → 150°（半高 90°、对角 150°，与恒星投影一致；原 90/f 使半高仅 54°，视场偏窄）。
            const float sky_r = MAX(1.0f, sky_radius);
            const float halfH = (float)fb_height / 2.0f;
            const float fishRmax =
                sqrtf((float)(fb_width * fb_width + fb_height * fb_height)
                      / (float)fb_height / (float)fb_height);
            cp.fov_deg = (int)lrintf(90.0f * fishRmax * (halfH / sky_r) / MAX(0.2f, f));
            if (cp.fov_deg < 5) cp.fov_deg = 5;
            if (cp.fov_deg > 170) cp.fov_deg = 170;
        }
        // 场景时间：相对启动的墙钟（驱动云飘移动画；平台无关，取 64 位差再取模，避免精度损失）
        static uint64_t s_cloud_wall0 = 0;
        if (s_cloud_wall0 == 0) s_cloud_wall0 = get_timestamp_in_ms();
        uint64_t wall = get_timestamp_in_ms();
        cp.app_time_sec = (float)((wall - s_cloud_wall0) % 100000u) / 1000.0f;

        // 光源方向由天象仪提供（horizontal_to_xyz 的东/北/上 → 云 y-up 世界 东/上/南）：
        //   天象仪 sun_x=东  sun_y=北  sun_z=上  →  cloud x=东  y=上  z=-北
        cp.sun_dx = sun_x;
        cp.sun_dy = sun_z;
        cp.sun_dz = -sun_y;

        float sr, sg, sb, si;
        linglong_cloud_sun_color((float)sun_alt, &sr, &sg, &sb, &si);
        cp.sun_r = sr; cp.sun_g = sg; cp.sun_b = sb; cp.sun_intensity = si;

        // 云参数：云量与云层来自用户档位；云亮度不做手动档，而是每帧按太阳高度
        // 自动调制（与 linglong.html 同式）：太阳高时云白亮（上限 2.0），日落后转暗，
        // 天文暮光之后压到下限 0.5。亮度值本身经 cloud_apply_brightness 联动反照率/
        // 直射辐照/多重散射/环境补光，是介质光学参数而不是事后乘颜色。
        cp.coverage = linglong_cloud_coverage_for_level(cloud_coverage_level);
        cp.layer_mask = cloud_layer_mask;
        cp.brightness = linglong_cloud_brightness_for_sun_alt((float)sun_alt);
        // 云精度档位 → 内部渲染降采样倍数 + ray-march 步距（越界钳制到中间档）
        {
            int32_t lv = cloud_precision_level;
            if (lv < 0 || lv >= S_CLOUD_PRECISION_OPTION_NUM) lv = 1;
            cp.render_scale = S_CLOUD_PRECISION_PARAMS[lv].render_scale;
            cp.step_nominal_km = S_CLOUD_PRECISION_PARAMS[lv].step_nominal_km;
        }
        // 太阳方向的云透射率（光晕可见度）：置 1 让云内核每帧在天空遍算好可见度，
        // 供 render_sky 末尾统一叠加镜头光晕（天象仪自己绘制太阳盘/星芒，故 PASS_BOTH 的
        // 云内核自叠光晕走不到这里）。关光晕时置 0，省一次沿太阳方向的 ray-march。
        cp.enable_sun_lens = (enable_lens_flare != 0) ? 1 : 0;

        // 观察高度：直接取观察者的真实海拔（漫游时是连续量，档位表只是界面上的
        // 快捷跳转值）。相机海拔同时进入天空积分与云层 ray-march：天空的视角高度、
        // 云的透视/相对高度都由它决定（对应 linglong.html 的 cloud_sky_sync_camera）。
        cloud_cam_alt_km = MAX(0.0f, obs_y) / 1000.0f;
        cp.cam_alt_km = cloud_cam_alt_km;
    }

    if (bg_cloud_atmo) {
        // 背景天穹 = 云内核的 flower 大气（模型 4 的历史行为）
        cp.pass = LINGLONG_CLOUD_PASS_SKY;
        linglong_cloud_render_core(gfx, &cp);
        linglong_cloud_flush(gfx);   // 不透明天空底
    }
    else if (sky_model > 0) {

        // 开启动态地景的情况下：对天空半球进行采样，计算天光平均色相
        if (landscape_index == 2) {
            uint32_t atmo_count = 0;
            for (float ray_alt = 0.0f; ray_alt < 30.0f; ray_alt += 2.0f) {
                for (float ray_azi = 0.0f; ray_azi < 360.0f; ray_azi += 10.0f) {
                    float _ray_x = 0.0f;
                    float _ray_y = 0.0f;
                    float _ray_z = 0.0f;
                    horizontal_to_xyz(ray_azi, ray_alt, sky_radius, &_ray_x, &_ray_y, &_ray_z);
                    float _ar = 0.0f;
                    float _ag = 0.0f;
                    float _ab = 0.0f;
                    calculate_scattered_pixel(_ray_x, _ray_y, _ray_z, sun_x, sun_y, sun_z, &_ar, &_ag, &_ab, enable_opt_lut, sky_model);
                    atmo_r += _ar * 255.0f;
                    atmo_g += _ag * 255.0f;
                    atmo_b += _ab * 255.0f;

                    atmo_count++;
                }
            }
            atmo_r = (atmo_r / atmo_count) * 1.0f;
            atmo_g = (atmo_g / atmo_count) * 1.0f;
            atmo_b = (atmo_b / atmo_count) * 1.0f;

            // 调整饱和度、明度拉满
            float hv = MAX(MAX(atmo_r, atmo_g), atmo_b);
            float sat = 0.8;
            atmo_r = MAX(1.0f, sat * atmo_r + (1 - sat) * hv);
            atmo_g = MAX(1.0f, sat * atmo_g + (1 - sat) * hv);
            atmo_b = MAX(1.0f, sat * atmo_b + (1 - sat) * hv);
            float _k = 255.0f / hv;
            atmo_r = MIN(255.0f, atmo_r * _k);
            atmo_g = MIN(255.0f, atmo_g * _k);
            atmo_b = MIN(255.0f, atmo_b * _k);
        }


        // 根据太阳高度自适应设置降采样因子
        int32_t _downsampling_factor = downsampling_factor;
        if (downsampling_factor == 0) {
            if (sun_alt < -18.0) {
                _downsampling_factor = (enable_opt_bilinear) ? 32 : 8;
            }
            else {
                _downsampling_factor = (enable_opt_bilinear) ? 4 : 2;
            }
        }

        #pragma omp parallel for schedule(static)
        for (int32_t y = y1; y < y2; y += _downsampling_factor) {
            for (int32_t x = x1; x < x2; x += _downsampling_factor) {
                // 观察者到该像素的方向向量（从屏幕坐标系转回地平天球的笛卡尔坐标系）
                float ray_x = 0.0f;
                float ray_y = 0.0f;
                float ray_z = 0.0f;
                // 方向图 / 预积分 LUT 只对散射模型 1~3 有效（模型 4 走云渲染、模型 5 自带 LUT）；
                // 否则上一切换模型留下的缓存会对新模型/新视角生效
                if (enable_opt_lut && sky_model < 4 && fisheye_dir_map_valid()) {
                    fisheye_dir_map_get(x, y, &ray_x, &ray_y, &ray_z);
                }
                else {
                    fisheye_unproject((float)x, (float)y, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &ray_x, &ray_y, &ray_z);
                }

                float red = 0.0f;
                float green = 0.0f;
                float blue = 0.0f;
                if (enable_opt_lut && sky_model < 4 && sky_inscatter_lut_valid()) {
                    sky_inscatter_lut_lookup(ray_x, ray_y, ray_z, sun_x, sun_y, sun_z, &red, &green, &blue);
                }
                else {
                    calculate_scattered_pixel(ray_x, ray_y, ray_z, sun_x, sun_y, sun_z, &red, &green, &blue, enable_opt_lut, sky_model);
                }

                if (enable_opt_bilinear) {
                    gfx_set_pixel(gfx, x, y, (uint8_t)(red * 255.0f), (uint8_t)(green * 255.0f), (uint8_t)(blue  * 255.0f));
                }
                else {
                    for (int32_t i = 0; i < _downsampling_factor; i++) {
                        for (int32_t j = 0; j < _downsampling_factor; j++) {
                            gfx_add_pixel(gfx,
                                (x+i), (y+j), (uint8_t)(red * 255.0f), (uint8_t)(green * 255.0f), (uint8_t)(blue  * 255.0f));
                        }
                    }
                }
            }
        }

        // 双线性插值以缓解块效应
        if (enable_opt_bilinear) {
            int32_t C = _downsampling_factor;
            for (int32_t y = y1; y < y2; y += C) {
                for (int32_t x = x1; x < x2; x += C) {

                    // int32_t r2 = (x-center_x)*(x-center_x) + (y-center_y)*(y-center_y);
                    // if (r2 > (sky_radius+C)*(sky_radius+C)) continue; // NOTE 将滤波范围限定在视野圆内，然而对于任意视角，这是不合理的，故注释之

                    // int32_t idx_11 = ((y+0) * fb_width + (x+0)) * 3;
                    // int32_t idx_12 = (x+C < fb_width)  ? (((y+0) * fb_width + (x+C)) * 3) : idx_11;
                    // int32_t idx_21 = (y+C < fb_height) ? (((y+C) * fb_width + (x+0)) * 3) : idx_11;
                    // int32_t idx_22 = ((x+C < fb_width) && (y+C < fb_height)) ? (((y+C) * fb_width + (x+C)) * 3) : idx_11;

                    uint8_t r11 = 0; uint8_t r12 = 0; uint8_t r21 = 0; uint8_t r22 = 0;
                    uint8_t g11 = 0; uint8_t g12 = 0; uint8_t g21 = 0; uint8_t g22 = 0;
                    uint8_t b11 = 0; uint8_t b12 = 0; uint8_t b21 = 0; uint8_t b22 = 0;

                    // RGB_11
                    gfx_get_pixel(gfx, (x+0), (y+0), &r11, &g11, &b11);

                    // RGB_12
                    if (x+C < fb_width) {
                        gfx_get_pixel(gfx, (x+C), (y+0), &r12, &g12, &b12);
                    }
                    else {
                        gfx_get_pixel(gfx, (x+0), (y+0), &r12, &g12, &b12);
                    }

                    // RGB_21
                    if (y+C < fb_height) {
                        gfx_get_pixel(gfx, (x+0), (y+C), &r21, &g21, &b21);
                    }
                    else {
                        gfx_get_pixel(gfx, (x+0), (y+0), &r12, &g12, &b12);
                    }

                    // RGB_22
                    if ((x+C < fb_width) && (y+C < fb_height)) {
                        gfx_get_pixel(gfx, (x+C), (y+C), &r22, &g22, &b22);
                    }
                    else {
                        gfx_get_pixel(gfx, (x+0), (y+0), &r12, &g12, &b12);
                    }


                    // 检查并处理黑边
                    if (r11+b11+g11 == 0) {
                        if      (r22+b22+g22 != 0) { r11 = r22; g11 = g22; b11 = b22; }
                        else if (r12+b12+g12 != 0) { r11 = r12; g11 = g12; b11 = b12; }
                        else if (r21+b21+g21 != 0) { r11 = r21; g11 = g21; b11 = b21; }
                    }
                    if (r12+b12+g12 == 0) {
                        if      (r22+b22+g22 != 0) { r12 = r22; g12 = g22; b12 = b22; }
                        else if (r11+b11+g11 != 0) { r12 = r11; g12 = g11; b12 = b11; }
                        else if (r21+b21+g21 != 0) { r12 = r21; g12 = g21; b12 = b21; }
                    }
                    if (r21+b21+g21 == 0) {
                        if      (r22+b22+g22 != 0) { r21 = r22; g21 = g22; b21 = b22; }
                        else if (r11+b11+g11 != 0) { r21 = r11; g21 = g11; b21 = b11; }
                        else if (r12+b12+g12 != 0) { r21 = r12; g21 = g12; b21 = b12; }
                    }
                    if (r22+b22+g22 == 0) {
                        if      (r21+b21+g21 != 0) { r22 = r21; g22 = g21; b22 = b21; }
                        else if (r11+b11+g11 != 0) { r22 = r11; g22 = g11; b22 = b11; }
                        else if (r12+b12+g12 != 0) { r22 = r12; g22 = g12; b22 = b12; }
                    }

                    for (int32_t i = 0; i < C; i++) {
                        for (int32_t j = 0; j < C; j++) {
                            if ((x + j >= fb_width) || (y + i >= fb_height)) continue;
                            float v = (float)i / (float)C;
                            float u = (float)j / (float)C;
                            gfx_set_pixel(gfx, (x+j), (y+i),
                                (uint8_t)((1-u)*(1-v)*(float)r11 + u*(1-v)*(float)r12 + (1-u)*v*(float)r21 + u*v*(float)r22),
                                (uint8_t)((1-u)*(1-v)*(float)g11 + u*(1-v)*(float)g12 + (1-u)*v*(float)g21 + u*v*(float)g22),
                                (uint8_t)((1-u)*(1-v)*(float)b11 + u*(1-v)*(float)b12 + (1-u)*v*(float)b21 + u*v*(float)b22));
                        }
                    }
                }
            }
        }
    }

    // 云与地景的遮挡顺序（照搬 linglong.html render_all 的规则）：
    //   观察者 >= 当前最低云底（0.8/3.0/6.2/9.4 km）→ 云比脚下的地景近，必须“地景先、云后”；
    //   否则视野里所有云都在头顶 → “云先、地景后”，近处山/海自然遮住远处地平线上的云。
    // 无云（掩码 0）时 linglong_cloud_lowest_layer_base_km 返回 -1，云遍整体跳过。
    // prepare 只做"参数/场景就绪"，使任意背景模型下都能可靠拿到云底。
    if (want_cloud) {
        linglong_cloud_prepare(&cp);
        float base_km = linglong_cloud_lowest_layer_base_km();
        // 云量为 0（“晴空”档）时云遍没有可画的东西，直接跳过（省一次全屏 ray-march）
        cloud_pass_valid = (base_km >= 0.0f) && (cp.coverage > 0.001f);
        clouds_nearer_ground = cloud_pass_valid && (cloud_cam_alt_km >= base_km);
    }

    // 绘制太阳
    render_sun(gfx,
        sky_radius, center_x, center_y,
        sun_proj_x, sun_proj_y, sun_alt);


    // 计算月球位置并绘制
    render_moon(gfx,
        sky_radius, center_x, center_y,
        view_alt, view_azi, view_roll, f, projection,
        year, month, day, hour, minute, second, timezone, longitude, latitude);

    // 绘制星芒
    if (enable_star_burst && sun_alt > 0) {
        star_burst_filter(gfx, sun_proj_x, sun_proj_y);
    }

    // 绘制恒星
    float mag_offset = -2.0f;
    Sky_Basis star_basis;
    sky_basis_build(&star_basis, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection);
    for (int32_t i = 0; i < STARS_NUM; i++) {
        const float *star_item = STARS[i];
        double alt = 0.0;
        double azi = 0.0;
        equatorial_to_horizontal(
            ra_hms_to_deg(star_item[0], star_item[1], star_item[2]),
            dec_dms_to_decimal(star_item[3], star_item[4], star_item[5]),
            year, month, day, hour, minute, second, timezone, longitude, latitude, &azi, &alt);
        float mag = 0.5f + mag_offset + star_item[6];

        float sx = 0.0f;
        float sy = 0.0f;
        fisheye_project_basis(&star_basis, azi, alt, &sx, &sy);

        draw_star(gfx, sky_radius, center_x, center_y, sx, sy, mag, 1, 255, 255, 255);

        if (enable_star_name == 1 || enable_star_name == 3) {
            if (sx > 0.0f && sx < (float)fb_width && sy > 0.0f && sy < (float)fb_height) {
                gfx_font_draw_text(gfx, GFX_FONT_ALPHA_12, (wchar_t*)STAR_NAME[i], (int32_t)(sx+3), (int32_t)(sy+3), 250, 250, 250, 1);
            }
        }
    }

    // 绘制黄道
    if (enable_ecliptic_circle) {
        draw_ecliptic_circle(gfx,
            sky_radius, center_x, center_y,
            view_alt, view_azi, view_roll, f, projection,
            6, 32, 32, 0,
            year, month, day, hour, minute, second, timezone, longitude, latitude
        );
    }

    // 绘制大行星
    if (enable_planet) {
        for (int32_t i = 8; i >= 1; i--) { // 之所以倒数，是为了让靠近太阳的行星后绘制，使其覆盖在远离太阳的行星上面
            if (i == 3) continue; // 跳过地球
            double planet_azi = 0.0;
            double planet_alt = 0.0;
            where_is_the_planet(year, month, day, hour, minute, second, timezone, longitude, latitude, i, &planet_azi, &planet_alt);

            float planet_proj_x = 0.0f;
            float planet_proj_y = 0.0f;
            fisheye_project(planet_azi, planet_alt, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &planet_proj_x, &planet_proj_y);

            draw_star(gfx, sky_radius, center_x, center_y, planet_proj_x, planet_proj_y,
                0.0f, PLANET_RADIUS[i], PLANET_COLOR_R[i], PLANET_COLOR_G[i], PLANET_COLOR_B[i]);

            if (enable_star_name == 2 || enable_star_name == 3) {
                if (planet_proj_x > 0.0f && planet_proj_x < (float)fb_width && planet_proj_y > 0.0f && planet_proj_y < (float)fb_height) {
                    gfx_font_draw_text(gfx, GFX_FONT_ALPHA_12, (wchar_t*)PLANET_NAME[i], (int32_t)(planet_proj_x+3), (int32_t)(planet_proj_y+3), PLANET_COLOR_R[i], PLANET_COLOR_G[i], PLANET_COLOR_B[i], 1);
                }
            }
        }
    }

    // 绘制赤道坐标网格
    if (enable_equatorial_coord) {
        // 绘制赤道天球子午圈
        for (int32_t i = 0; i < 24; i += 2) {
            int32_t line_width = (i == 0 || i == 12) ? 4 : 1;
            draw_celestial_circle(gfx,
                sky_radius, center_x, center_y,
                view_alt, view_azi, view_roll, f, projection,
                1, (float)i, 0.0f,
                line_width, 8, 16, 32,
                year, month, day, hour, minute, second, timezone, longitude, latitude
            );
        }
        // 绘制赤道天球等纬度圈
        for (int32_t i = -90; i < 90; i += 10) {
            int32_t line_width = (i == 0) ? 4 : 1;
            draw_celestial_circle(gfx,
                sky_radius, center_x, center_y,
                view_alt, view_azi, view_roll, f, projection,
                0, 0.0f, (float)i,
                line_width, 8, 16, 32,
                year, month, day, hour, minute, second, timezone, longitude, latitude
            );
        }
    }


    // 云层与地景的合成顺序（linglong.html render_all 的同款规则）：
    //   · 观察者在云下：云先合成（叠在天空/天体上），随后地景覆盖地平线以下 —— 近景遮远云；
    //   · 观察者在云上：地景先画，云最后合成（云海盖住脚下的地面/海面）。
    // 云遍输出预乘云色 + 透射率，由 linglong_cloud_flush_over 做标准 alpha 合成，
    // 云隙处保留底层（地景/天空），云层处正确遮挡太阳/月/星与地面。
    if (cloud_pass_valid && !clouds_nearer_ground) {
        cp.pass = LINGLONG_CLOUD_PASS_CLOUDS;
        linglong_cloud_render_core(gfx, &cp);
        linglong_cloud_flush_over(gfx);
    }

    // 绘制地景（天空投影圆盘之外的部分）
    float fov = 1.1f;
    float view_height = 1.0f;
    int32_t enable_atmosphere_scattering = 0; // 是否启用大气散射效果（只有在高空时启用）
    if (landscape_index == 3) {
        // 实时海洋（web-ocean 移植）：逐像素射线步进海面 + 物理着色，只覆盖地平线以下。
        // 与参考实现一致：该地景不画贴图、也不做地平线大气混合（大气透视由着色本身完成）。
#if LL_ENABLE_LAND_OCEAN
        linglong_ocean_draw_landscape(gfx,
            sky_radius, center_x, center_y,
            view_alt, view_azi, view_roll, f, projection);
#else
        // 内存紧缺平台（M5Stack）未编入海洋模块：退化为纯黑地景（同 landscape_index==0）
        draw_horizon(gfx,
            sky_radius, center_x, center_y,
            view_alt, view_azi, view_roll, f, projection,
            view_height, sun_alt, 0, 0, 0, 0, 0);
#endif
    }
    else {
        // 鱼眼照片
        if (landscape_index == 1) {
            update_landscape((uint8_t*)FISHEYE_TEXTURE_BUFFER, FISHEYE_TEXTURE_WIDTH, FISHEYE_TEXTURE_HEIGHT, 0, fov);
            enable_atmosphere_scattering = 0;
        }
        // 卫星图（动态地景）
        else if (landscape_index == 2) {
#if LINGLONG_ENABLE_DYNAMIC_LANDSCAPE   // 平面卫星图需要 FLAT 纹理（该宏同时决定纹理是否编入）
            // TODO 几何关系待优化
            fov = (0.45f/90.0f) * fabsf(sun_alt) + 1.1f;
            update_landscape((uint8_t*)FLAT_TEXTURE_BUFFER, FLAT_TEXTURE_WIDTH, FLAT_TEXTURE_HEIGHT, 1, fov);
            view_height = 1.0f;
            // float view_height = 0.01f * fabsf(sun_alt) + 1.0f;
            enable_atmosphere_scattering = 1;
#endif
        }

        draw_horizon(gfx,
            sky_radius, center_x, center_y,
            view_alt, view_azi, view_roll, f, projection,
            view_height, sun_alt, landscape_index, enable_atmosphere_scattering, (uint8_t)atmo_r, (uint8_t)atmo_g, (uint8_t)atmo_b);
    }

    // 观察者在云层上方：地景已经画完，云最后合成，才能看到“脚下的云海”
    if (cloud_pass_valid && clouds_nearer_ground) {
        cp.pass = LINGLONG_CLOUD_PASS_CLOUDS;
        linglong_cloud_render_core(gfx, &cp);
        linglong_cloud_flush_over(gfx);
    }

    // ============================================================================
    // 太阳镜头光晕（参照 linglong.html 的 cloud_sky_lens_hdr）
    // ============================================================================
    // 镜头光晕是光在镜筒内多次反射的产物，属于屏幕空间叠加光：故在天空/云/地景全部
    // 画完之后，把 6 个「离轴色散光斑」以加法叠到帧缓冲上。只保留光斑（参考实现中
    // 太阳周围的散射光晕默认关闭、星芒已移出 lens；太阳盘与星芒仍由天象仪自己绘制）。
    //
    // 三个前提与参考实现一致：
    //   · 太阳在地平线以上（地平线下无直射光，恒不显示，不受开关控制）；
    //   · 太阳在视野前方 —— 鱼眼投影会把背后目标折回画内，必须显式判角
    //     （cos(视线,太阳) > 0.02，即夹角 ≲ 89°）；
    //   · 太阳方向未被云遮死：体积云（模型 4）用云内核算好的透射率，其余模型无云 → 1。
    if (enable_lens_flare && sun_alt >= 0.0f) {
        const float va_rad = to_rad_float(view_alt);
        const float sa_rad = to_rad_float(sun_alt);
        const float dazi_rad = to_rad_float(sun_azi - view_azi);
        const float cos_sep = sinf(va_rad) * sinf(sa_rad)
                            + cosf(va_rad) * cosf(sa_rad) * cosf(dazi_rad);
        if (cos_sep > 0.02f) {
            float lens_vis = 1.0f;
            if (cloud_pass_valid) {
                // 沿太阳方向的云透射率（云遍已算好）；被云完全遮住时不画光晕
                lens_vis = linglong_cloud_sun_visibility();
            }
            if (lens_vis > 0.0f) {
                // 太阳的屏幕 NDC（±1）：与镜头光晕的屏幕空间参数同一坐标系
                const float sun_ndc_x = (sun_proj_x - center_x) / (fb_width * 0.5f);
                const float sun_ndc_y = (center_y - sun_proj_y) / (fb_height * 0.5f);
                linglong_cloud_lens_flare_draw(gfx, sun_ndc_x, sun_ndc_y, lens_vis);
            }
        }
    }


    // 绘制地平坐标网格
    if (enable_horizontal_coord > 0) {
        if (enable_horizontal_coord == 2) {
            // 绘制等仰角圈（地平纬度圈）
            for (int32_t alt = -90; alt <= 90; alt += 10) {
                int32_t line_width = (alt == 0) ? 4 : 1;
                draw_horizontal_altitude_circle(gfx,
                    sky_radius, center_x, center_y,
                    view_alt, view_azi, view_roll, f, projection,
                    (float)alt,
                    line_width, 16, 32, 8
                );
            }
            // 绘制等方位角圈（地平经线圈）- 每隔30度绘制一条线，从0°（北）到330°
            for (int32_t azi = 0; azi < 360; azi += 30) {
                int32_t line_width = 1; // (azi === 0) ? 3 : 2;
                draw_horizontal_azimuth_circle(gfx,
                    sky_radius, center_x, center_y,
                    view_alt, view_azi, view_roll, f, projection,
                    (float)azi,
                    line_width, 16, 32, 8
                );
            }
        }

        float label_x = 0.0f;
        float label_y = 0.0f;
        fisheye_project(0, 6, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &label_x, &label_y);
        gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_12, (wchar_t *)L"北", (int32_t)label_x, (int32_t)label_y, 255, 0, 0, 1);
        fisheye_project(90, 6, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &label_x, &label_y);
        gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_12, (wchar_t *)L"东", (int32_t)label_x, (int32_t)label_y, 255, 0, 0, 1);
        fisheye_project(180, 6, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &label_x, &label_y);
        gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_12, (wchar_t *)L"南", (int32_t)label_x, (int32_t)label_y, 255, 0, 0, 1);
        fisheye_project(270, 6, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &label_x, &label_y);
        gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_12, (wchar_t *)L"西", (int32_t)label_x, (int32_t)label_y, 255, 0, 0, 1);

        fisheye_project(45, 6, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &label_x, &label_y);
        gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_12, (wchar_t *)L"45", (int32_t)label_x, (int32_t)label_y, 255, 0, 0, 1);
        fisheye_project(135, 6, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &label_x, &label_y);
        gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_12, (wchar_t *)L"135", (int32_t)label_x, (int32_t)label_y, 255, 0, 0, 1);
        fisheye_project(225, 6, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &label_x, &label_y);
        gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_12, (wchar_t *)L"225", (int32_t)label_x, (int32_t)label_y, 255, 0, 0, 1);
        fisheye_project(315, 6, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &label_x, &label_y);
        gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_12, (wchar_t *)L"315", (int32_t)label_x, (int32_t)label_y, 255, 0, 0, 1);

    }

    // 绘制姿态仪相关符号
    if (enable_att_indicator > 0) {
        gfx_draw_rectangle(gfx, (center_x - 60), center_y - 2, 50, 4, 255, 255, 0, 1);
        gfx_draw_rectangle(gfx, (center_x - 14), center_y - 2, 4, 10, 255, 255, 0, 1);
        gfx_draw_rectangle(gfx, (center_x + 10), center_y - 2, 50, 4, 255, 255, 0, 1);
        gfx_draw_rectangle(gfx, (center_x + 10), center_y - 2, 4, 10, 255, 255, 0, 1);
        gfx_draw_rectangle(gfx, (center_x - 1), center_y - 1, 2, 2, 255, 255, 0, 1);

        wchar_t euler_angle[59];
        swprintf(euler_angle, 59, L"Pitch:%d  Yaw:%d  Roll:%d  F:%.1f", (int32_t)roundf(view_alt), (int32_t)roundf(view_azi), (int32_t)roundf(view_roll), f);
        gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_12, euler_angle, fb_width/2, fb_height-26, 255, 255, 255, 1);
    }
}

// ===============================================================================
// 兼容入口：cloud_enable = 自动（历史上只有天空模型 4 会叠云层）
// ===============================================================================

void render_sky(Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f,
    int32_t year, int32_t month, int32_t day, int32_t hour, int32_t minute, int32_t second,
    double timezone, double longitude, double latitude,
    int32_t downsampling_factor,
    int32_t enable_opt_sym,
    int32_t enable_opt_lut,
    int32_t enable_opt_bilinear,
    int32_t projection,
    int32_t sky_model,
    int32_t landscape_index,
    int32_t enable_equatorial_coord,
    int32_t enable_horizontal_coord,
    int32_t enable_star_burst,
    int32_t enable_lens_flare,
    int32_t enable_star_name,
    int32_t enable_planet,
    int32_t enable_ecliptic_circle,
    int32_t enable_att_indicator,
    int32_t enable_tracking_sun,
    int32_t cloud_coverage_level,
    int32_t cloud_layer_mask,
    int32_t cloud_precision_level,
    int32_t ocean_swell_hs_level,
    int32_t ocean_swell_len_level,
    float obs_x, float obs_y, float obs_z,
    int32_t terrain_enable,
    int32_t terrain_quality,
    int32_t terrain_res,
    uint32_t terrain_seed
) {
    render_sky_ex(gfx, sky_radius, center_x, center_y,
        view_alt, view_azi, view_roll, f,
        year, month, day, hour, minute, second, timezone, longitude, latitude,
        downsampling_factor, enable_opt_sym, enable_opt_lut, enable_opt_bilinear,
        projection, sky_model, landscape_index,
        enable_equatorial_coord, enable_horizontal_coord,
        enable_star_burst, enable_lens_flare, enable_star_name,
        enable_planet, enable_ecliptic_circle, enable_att_indicator,
        enable_tracking_sun,
        -1 /*自动：仅 sky_model==4 叠云层*/,
        cloud_coverage_level, cloud_layer_mask, cloud_precision_level,
        ocean_swell_hs_level, ocean_swell_len_level,
        obs_x, obs_y, obs_z,
        terrain_enable, terrain_quality, terrain_res, terrain_seed);
}
