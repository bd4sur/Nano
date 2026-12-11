// ===============================================================================
// ll_atmo —— 天景的唯一对外门面：大气散射（5 个模型）+ 摄影光学现象
//             （星芒 / 镜头光晕 / 色调映射）+ 天景参数与分遍 API
//
// 内部分区（实现见 ll_atmo.c）：
//   ① 模型 1/2/3：逐像素散射与预积分 LUT（transmittance + inscatter）
//   ② 模型 4：体积云天空的大气半边（LUT/介质/相位）——与 ll_cloud.c 共用
//   ③ 模型 5：海洋天空（Hillaire LUT 大气 + AgX）
//   ④ 摄影光学：星芒后处理、镜头光晕、色调映射
//   ⑤ 门面：Ll_Sky_Params / Ll_Sky_Plan 与 ll_sky_* 分遍绘制
// ===============================================================================
#ifndef __NANO_LL_ATMO_H__
#define __NANO_LL_ATMO_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

#include "graphics.h"
#include "ll_core.h"

// ---- 模型 1/2/3：逐像素散射 ----
void scatter_model_1(
    float ray_x, float ray_y, float ray_z, float sun_x, float sun_y, float sun_z,
    float *red, float *green, float *blue, int32_t enable_opt_lut
);
void scatter_model_2(
    float ray_x, float ray_y, float ray_z, float sun_x, float sun_y, float sun_z,
    float *red, float *green, float *blue, int32_t enable_opt_lut
);
void scatter_model_3(
    float ray_x, float ray_y, float ray_z, float sun_x, float sun_y, float sun_z,
    float *red, float *green, float *blue, int32_t enable_opt_lut
);
// 模型分发（0/4 不在此处理；5 = 海洋天空经 linglong_ocean_sky_pixel）
void calculate_scattered_pixel(
    float ray_x, float ray_y, float ray_z, float sun_x, float sun_y, float sun_z,
    float *red, float *green, float *blue,
    int32_t enable_opt_lut, int32_t model_index
);

// ===============================================================================
// small helpers（逐像素热路径，内联；天景与地景共用，逐字迁自 celestial_ocean.c）
// ===============================================================================
static inline double wo_saturate(double x) { return x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x); }
static inline double wo_clamp(double a, double b, double c) { return a < b ? b : (a > c ? c : a); }
static inline double wo_mix(double a, double b, double t) { return a + (b - a) * t; }
static inline double wo_smoothstep(double e0, double e1, double x) {
    double t = wo_saturate((x - e0) / (e1 - e0));
    return t * t * (3.0 - 2.0 * t);
}
static inline double wo_max(double a, double b) { return a > b ? a : b; }
static inline double wo_min(double a, double b) { return a < b ? a : b; }

// 快速 exp（AgX 段的实现；逐像素路径用，定义在 ll_atmo.c）
double wo_fast_exp(double x);

// ===============================================================================
// web-ocean 参考实现的物理常量（天景模型 5 与地景实时海洋共用，逐字迁自
// celestial_ocean.c 的「常量」段）。常量数组（WO_RAY_S / WO_OZO_A / WO_SSS_COL /
// WO_SHALLOW_COL / WO_TILES）留在各自使用它的 .c 里，避免跨 TU 的未用告警。
// ===============================================================================

#define WO_PI            (3.14159265358979323846)

// ---- 大气常数（与 web-ocean common.js ATMO_CORE_WGSL 一致）----
#define WO_RG            (6360.0)      // 地球半径 km
#define WO_RT            (6460.0)      // 大气顶半径 km
#define WO_MIE_S         (3.996e-3)
#define WO_MIE_E         (4.40e-3)
#define WO_SUN_SCALE     (14.0)        // 太阳辐照定标（web-ocean sunDir.w）

// LUT 分辨率
#define WO_TRANS_W       (256)
#define WO_TRANS_H       (64)
#define WO_MS_SIZE       (32)
#define WO_SKY_W         (256)
#define WO_SKY_H         (144)

// 夜天光水体环境光提升（只作用于环境光项；日间/晨昏零影响）
#define WO_NIGHT_AMB_GAIN (30.0)

// ---- 海况常量 ----
#define WO_SWELL_SPREAD  (48.0)        // cos^2s 方向分布指数
#define WO_HMAX          (2.2)         // 波场最大高程估计（射线步进起点）
#define WO_MARCH_FAR     (900.0)       // 超过该距离直接取平均海平面
#define WO_ISL_DEEP      (70.0)        // 无岛屿时的海底深度 m（原实现 isl_on=0 分支）

// web-ocean 着色常数（main.js writeFrame）
#define WO_UNRES         (0.0024)      // 未解析坡度方差基线
#define WO_SSS_K         (2.6)

// 夜天光标定量（见 ll_core.h 的夜天光说明）：天空视图 LUT 只含「散射太阳光」…
#define WO_NIGHT_RAD    (7.0e-3)
#define WO_FOAM_J_THRESH (0.36 + 0.12 * 1.0)   // 雅可比白帽阈值
#define WO_FOAM_J_GAIN   (2.5)

#define WO_FOAM_N        (256)

// 表面重力波色散
#define WO_GRAV          (9.81)
#define WO_SURF          (7.4e-5)



// ---- 预积分 LUT（模型 1~3 的 enable_opt_lut 加速） ----
void ll_atmo_set_lut_steps(float alt_step, float azi_step, float transmittance_step);
void   ll_atmo_free(void);
int32_t sky_inscatter_lut_valid(void);
void sky_transmittance_lut_init(void);
void sky_inscatter_lut_update(
    float sun_x, float sun_y, float sun_z,
    float sun_alt, float sun_azi,
    int32_t sky_model
);
void sky_inscatter_lut_lookup(
    float ray_x, float ray_y, float ray_z, float sun_x, float sun_y, float sun_z,
    float *out_r, float *out_g, float *out_b
);

// ===============================================================================
// 海洋天空（模型 5）的每帧环境：天景持有，地景只读（海面反射/雾/天光）
// ===============================================================================
typedef struct Ll_Atmo_Env {
    float  *trans_lut;              // WO_TRANS_W * WO_TRANS_H * 3
    float  *ms_lut;                 // WO_MS_SIZE * WO_MS_SIZE * 3
    float  *sky_lut;                // WO_SKY_W * WO_SKY_H * 3
    double  sun_dir[3];             // 海洋系太阳方向（y 上）
    double  sun_alt;                // 天空视图 LUT 缓存对应的太阳高度角
    double  sky_cam_y;              // 天空视图 LUT 缓存对应的观察高度（m）
    int32_t have_sun;

    double  last_now;               // 上次 prepare 的时刻 ms
    double  app_time;               // 海面动画时间 s
    double  pix_ang;                // 每像素角尺寸 rad

    double  sky_up[3];              // 天顶辐亮度
    double  hemi[3];                // 半球平均辐亮度
    double  sun_e[3];               // 太阳辐照（透射率 LUT × WO_SUN_SCALE）
    double  night_vis;              // 夜天光可见度 0..1

    double  obs_y;                  // 观察高度（m，double，与 s_obs[1] 同源）
    float   cam_y;                  // 观察高度（m，float，透射率/天空视图 LUT 用）
    double  haze;                   // 气溶胶霾倍率（进介质）
    Linglong_Night_Sky night;       // 夜天光仰角表
    int32_t cfg_init;               // 首次 prepare 已完成
} Ll_Atmo_Env;

const Ll_Atmo_Env *ll_atmo_env(void);
void  ll_atmo_prepare_ocean(float sun_alt, float sun_azi, float view_f, float sky_radius,
                            int32_t projection, float cam_y, double obs_y, double haze);
void  ll_atmo_free_ocean(void);
void  ll_atmo_reset_dt(void);
void  ll_atmo_invalidate_luts(void);      // 波形重烘焙后跳过一帧时间累计（原 s_state.last_now = -1）
void  ll_atmo_sky_radiance(double dx, double dy, double dz, double out[3]);
void  ll_atmo_night_eval(double dx, double dy, double dz, double out[3]);


// ---- 模型 5：海洋天空（逐像素；输入为页面地平系 z-up 向量，输出 0..1 已色调映射） ----
void linglong_ocean_sky_pixel(float ray_x, float ray_y, float ray_z,
                              float *red, float *green, float *blue);
// AgX 色调映射（地景海面着色复用同一实现，避免两份色调映射）
void wo_agx_tonemap(double r, double g, double b, double *out);

// ---- 摄影光学：星芒（太阳十字星芒，屏幕空间后处理） ----
void star_burst_filter(Nano_GFX *gfx, float sun_screen_x, float sun_screen_y);

#ifdef __cplusplus
}
#endif

#endif // __NANO_LL_ATMO_H__
