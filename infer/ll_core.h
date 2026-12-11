// ===============================================================================
// ll_core —— 玲珑天象仪渲染底座（不含任何天空/地景策略）
//
// 内容：视觉常量与平台能力开关、基础数学内联、地平天球坐标转换、鱼眼/透视投影
//       （含 Sky_Basis 局部坐标系）、屏幕方向图缓存、夜天光方向分布。
// 依赖：只依赖 platform.h（平台宏）与 C 标准库。天景/地景两侧共用本文件，
//       本文件**不得**包含任何 ll_atmo / ll_astro / ll_cloud / ll_land / ll_scene 头。
// ===============================================================================
#ifndef __NANO_LL_CORE_H__
#define __NANO_LL_CORE_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <math.h>
#include <stdint.h>

#include "platform.h"

// 若干视觉参数
#define LINGLONG_STAR_BURST_RADIUS        (60)
#define LINGLONG_STAR_BURST_DECAY         (0.94f)
#define LINGLONG_HORIZON_BLUR_MARGIN      (10.0f)
#define LINGLONG_CELESTIAL_CIRCLE_POINTS  (180)
#define LINGLONG_HORIZONTAL_CIRCLE_POINTS (180)
#define LINGLONG_ECLIPTIC_CIRCLE_POINTS   (360)
#define LINGLONG_SUN_RADIUS_MIN           (3.0f)
#define LINGLONG_SUN_GLOW_RADIUS          (4)
#define LINGLONG_MOON_RADIUS_MIN          (16.0f)
#define LINGLONG_STAR_GLOW_RADIUS         (0)
// 是否开启动态地景：动态地景需动态分配大量堆内存，若内存紧张，可关闭。同时关闭透视转鱼眼功能，详见代码。
// M5Core2/CoreS3（ESP32）：固件分区 6.5MB 约束 + 堆内存紧张，关闭（与 linglong_m5core2
// 仓库验证过的固件行为一致；该平台的 128x128 鱼眼纹理头亦不含 FLAT 纹理）
#if NANO_IS_M5ESP
    #define LINGLONG_ENABLE_DYNAMIC_LANDSCAPE (0)
#else
    #define LINGLONG_ENABLE_DYNAMIC_LANDSCAPE (1)
#endif

// 渲染能力开关（由上面的平台宏派生；分散的功能各自独立编译/降级）
#define LL_ENABLE_OCEAN_SKY   (LINGLONG_ENABLE_DYNAMIC_LANDSCAPE)  // 模型 5：海洋天空（Hillaire LUT）
#define LL_ENABLE_LAND_OCEAN  (LINGLONG_ENABLE_DYNAMIC_LANDSCAPE)  // 地景 3：实时海洋 + 岛屿地形

// 二次散射模型相关参数
#define LINGLONG_SCATTER_MARCHRAY_NV  (36)
#define LINGLONG_SCATTER_MARCHRAY_NL  (1)
#define LINGLONG_SCATTER_MARCHRAY_V2  (3)
#define LINGLONG_SCATTER_MARCHRAY_NV2 (2)
#define LINGLONG_SCATTER_MARCHRAY_NL2 (2)

#ifndef M_PI
    #define M_PI (3.14159265358979323846)
#endif
#ifndef M_PI_2
    #define M_PI_2 (1.57079632679489661923)
#endif
#ifndef MIN
    #define MIN(x,y) (((x) < (y)) ? (x) : (y))
#endif
#ifndef MAX
    #define MAX(x,y) (((x) > (y)) ? (x) : (y))
#endif

// ===============================================================================
// 基础数学（内联：逐像素热路径）
// ===============================================================================

static inline float expf_fast_schraudolph(float x) {
    if (x > 87.0f) return 3.402823466e+38f;
    if (x < -87.0f) return 0.0f;

    union { float f; int32_t i; } u;
    u.i = (int32_t)(x * 12102203.161561f + 1065353218.0f);  // 127 << 23
    return u.f;
}

static inline float to_deg_float(float rad) {
    return rad * (180.0f / M_PI);
}

static inline float to_rad_float(float deg) {
    return deg * (M_PI / 180.0f);
}

static inline float normalize_angle_float(float angle) {
    angle = fmodf(angle, 360.0f);
    if (angle < 0) angle += 360.0f;
    return angle;
}

// 将hms格式的赤经转为度数
static inline float ra_hms_to_deg(float h, float m, float s) {
    float totalHours = h + m / 60.0f + s / 3600.0f;
    return normalize_angle_float(totalHours * 15.0f);
}

// 将度分秒格式的赤纬转为度数
static inline float dec_dms_to_decimal(float d, float m, float s) {
    float sign = (d < 0.0f) ? (-1.0f) : (1.0f);
    float absD = fabsf(d);
    float decimal = sign * (absD + m / 60.0f + s / 3600.0f);
    return decimal;
}

// ===============================================================================
// 夜天光（night-sky airglow）：散射模型 4 / 5 与实时海洋共用的夜间底色
// （物理说明见本段上方的原注释，逐字保留）
// ===============================================================================
// ===============================================================================
// 夜天光（night-sky airglow）：散射模型 4 / 5 与实时海洋共用的夜间底色
//
// 太阳落下地平线之后，散射模型只剩「散射太阳光」这一项，于是整幅天空、海面反射、
// 环境光、大气透视全部归零 —— 物理上太阳确实不再照亮大气，画面确实该变黑，但真实
// 夜空并不黑：还有一层与太阳无关的微弱自发光。本文件给出这层的方向分布与颜色，
// 供 celestial_ocean.c（模型 5 / 实时海洋）与 cloud.c（模型 4 的体积云天空）共用，
// 保证两个模型的夜天光在物理成分与方向上一致。
//
// ---- 物理依据（无月、无云、远离城市灯光）----
//   夜空总面亮度 ≈ 21.8 mag/arcsec² ≈ 1.5e-4 cd/m²；白天晴天顶 ≈ 4 mag/arcsec²
//   ≈ 5e3 cd/m²。两者比值 ≈ 3e-8（约 17 个星等）。成分与 V 波段占比：
//     · 气辉 airglow   ≈ 60%  90~100 km 的 OI 557.7 nm 绿线 + Na 589 nm 双线 +
//                             OH Meinel 带（红）；随天顶角按 van Rhijn 效应增亮
//     · 积分星光        ≈ 25%  蓝白，随大气质量消光（近地平变暗、偏红）
//     · 黄道光          ≈ 15%  暖白，沿黄道集中在太阳方位、贴地平最亮
//
// ---- 为什么不能直接用物理真值 ----
//   3e-8 的相对亮度落在任何色调映射的可分辨下限之下（8bit 输出恒为 0）。人眼/相机
//   在夜间靠暗适应（视杆细胞，约 +20 EV）把它抬进可见范围。故本函数输出的是
//   「暗适应后的等效辐亮度」：按成分比例归一化到 **天顶 G 通道 = 1**；各模块再乘
//   自己的标定量（见 celestial_ocean.c 的 WO_NIGHT_RAD、cloud.c 的 CLOUD_NIGHT_RAD），
//   标定量按各自色调映射（AgX / ACES）标定到「肉眼可辨的微光」而非常规亮度。
//
// ---- 性能 ----
//   celestial_ocean.c 的逐像素着色要查 3 次天空辐亮度（法向/反射/地平雾），逐次调用
//   完整公式（2 次 sqrt + 3 次 exp）会吃掉约 10% 帧时间。故把「太阳相关」的部分每帧
//   算一次（linglong_night_sky_init 建仰角表），逐像素只剩「归一化 + 线性插值 + 一个

#define LL_NIGHT_LUT_N (25)     // 仰角表节点数（sin alt 0..1 均匀，线性插值）

typedef struct {
    int32_t ready;                          // init 成功（否则 eval 返回 0）
    double  sun_hx, sun_hz;                 // 太阳方向的水平单位向量（黄道光方位）
    double  rad[LL_NIGHT_LUT_N * 3];        // 气辉 + 星光（已含可见度淡入）R/G/B
    double  zod[LL_NIGHT_LUT_N];            // 黄道光的仰角包络（已含可见度淡入）
} Linglong_Night_Sky;

static inline double ll_night_clamp(double x, double lo, double hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

// 反向边界也成立（e0 > e1 时单调递减），便于直接写「越暗越亮」的淡入曲线
static inline double ll_night_smoothstep(double e0, double e1, double x) {
    double t = ll_night_clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// 夜天光可见度：太阳高度角正弦 → [0,1]。散射天光消失之后夜天光才成为天空的主项
// （真值里气辉常亮，只是白天被散射日光淹没）：-1.5° 起淡入、-12° 后满值。
static inline double linglong_night_visibility(double sun_sin_alt) {
    double sun_alt_deg = asinf((float)ll_night_clamp(sun_sin_alt, -1.0, 1.0)) * 57.29577951308232;
    return ll_night_smoothstep(-1.5, -12.0, sun_alt_deg);
}

// 单个仰角节点的完整夜天光计算（init 内部用；uy 为 sin(仰角)，已钳到 [0,1]）
static inline void ll_night_single(double uy, double vis, double out[3], double *zod_env) {
    // ---- 气辉：95 km 发光层的 van Rhijn 增亮 ----
    //   V(z) = 1 / sqrt(1 - (R/(R+H))² sin²z)，R = 6360 km、H = 95 km。
    //   理论值在地平线趋于 5.8；实际被大气消光与有限层厚压住，这里上限取 3.2。
    double vair = 1.0 / sqrt(1.0 - 0.97078 * (1.0 - uy * uy));
    if (vair > 3.2) vair = 3.2;

    // ---- 积分星光：大气质量消光（平面平行 + 曲率近似，天顶 = 1）----
    //   近地平路径变长 → 整体变暗且偏红（蓝光消光系数更大）。
    double am = 1.0 / sqrt(uy * uy + 0.0025);      // 天顶 1.0，仰角 5° ≈ 8.9
    if (am > 25.0) am = 25.0;
    double xm = am - 1.0;
    double stR = exp(-0.14 * xm);
    double stG = exp(-0.19 * xm);
    double stB = exp(-0.26 * xm);

    // 三成分合成（相对权重；天顶 ≈ (0.56, 0.83, 0.77) → 微偏青蓝的夜空）
    const double W_AIR = 0.55, W_STAR = 0.30;
    out[0] = vis * (W_AIR * 0.55 * vair + W_STAR * 0.85 * stR);
    out[1] = vis * (W_AIR * 1.00 * vair + W_STAR * 0.92 * stG);
    out[2] = vis * (W_AIR * 0.85 * vair + W_STAR * 1.00 * stB);

    // 黄道光的仰角包络：贴地平最亮（高度 ≲20° 的锥），天顶方向为 0
    *zod_env = vis * exp(-(uy * uy) / 0.09);
}

// 每帧初始化：太阳方向 (sx,sy,sz)（任意长度，y 轴向上）。太阳在地平线以上时整表为 0。
static inline void linglong_night_sky_init(Linglong_Night_Sky *n,
                                          double sx, double sy, double sz) {
    if (n == NULL) return;
    n->ready = 0;
    n->sun_hx = 1.0; n->sun_hz = 0.0;
    n->zod[0] = 0.0;
    for (int32_t i = 0; i < LL_NIGHT_LUT_N * 3; i++) n->rad[i] = 0.0;

    double sl = sqrt(sx * sx + sy * sy + sz * sz);
    if (sl < 1e-9) return;
    double vx = sx / sl, vy = sy / sl, vz = sz / sl;
    double hl = sqrt(vx * vx + vz * vz);
    if (hl > 1e-6) { n->sun_hx = vx / hl; n->sun_hz = vz / hl; }

    double vis = linglong_night_visibility(vy);
    n->ready = 1;
    if (vis <= 0.0) return;     // 白天/晨昏：整表为 0（eval 早退，逐位无影响）

    for (int32_t i = 0; i < LL_NIGHT_LUT_N; i++) {
        double uy = (double)i / (double)(LL_NIGHT_LUT_N - 1);
        ll_night_single(uy, vis, &n->rad[i * 3], &n->zod[i]);
    }
}

// 夜天光方向分布（相对权重，天顶 G ≈ 1）。
// **视线方向必须是单位向量、y 轴向上**（各调用方传的都是已归一化的视线方向：
// celestial_ocean.c 的 wo_sky_atmo（法向 / 反射方向 / 地平雾方向）与 cloud.c
// 的 rayDir/upDir）；本函数不再做归一化——逐像素路径上省一次 sqrt（实测占夜天光
// 开销的 40%）。
// 黄道光按「水平方向与太阳方位夹角的余弦四次方」近似锥状分布（不做方位归一化：
// 天顶附近其仰角包络本身已衰减到 0）。
static inline void linglong_night_sky_eval(const Linglong_Night_Sky *n,
                                           double dx, double dy, double dz,
                                           double out[3]) {
    out[0] = 0.0; out[1] = 0.0; out[2] = 0.0;
    if (n == NULL || !n->ready) return;

    double ux = dx, uy = dy, uz = dz;   // 已约定为单位向量（见上）

    double f = (uy > 0.0) ? (uy * (double)(LL_NIGHT_LUT_N - 1)) : 0.0;
    int32_t i = (int32_t)f;
    if (i >= LL_NIGHT_LUT_N - 1) { i = LL_NIGHT_LUT_N - 2; f = (double)i; }
    double t = f - (double)i;

    const double *a = &n->rad[i * 3], *b = &n->rad[(i + 1) * 3];
    double r0 = a[0] + (b[0] - a[0]) * t;
    double r1 = a[1] + (b[1] - a[1]) * t;
    double r2 = a[2] + (b[2] - a[2]) * t;
    double ze = n->zod[i] + (n->zod[i + 1] - n->zod[i]) * t;

    // 黄道光：仅当太阳在地平线以下（ze > 0）时才需要算方位
    if (ze > 0.0) {
        double c = ux * n->sun_hx + uz * n->sun_hz;
        if (c > 0.0) {
            double c2 = c * c;
            double w = c2 * c2 * ze;
            r0 += w * 0.15 * 1.00;
            r1 += w * 0.15 * 0.97;
            r2 += w * 0.15 * 0.90;
        }
    }
    out[0] = r0; out[1] = r1; out[2] = r2;
}

// ===============================================================================
// 内置纹理（数据定义在 ll_core.c；全工程只允许那一个 TU 包含 linglong_texture*.h）
// ===============================================================================
extern const uint32_t moon_texture_width;
extern const uint32_t moon_texture_height;
extern const uint8_t  moon_texture_rgb[12288];
extern const uint32_t FISHEYE_TEXTURE_WIDTH;
extern const uint32_t FISHEYE_TEXTURE_HEIGHT;
extern const uint8_t  FISHEYE_TEXTURE_BUFFER[1080000];
#if LINGLONG_ENABLE_DYNAMIC_LANDSCAPE
extern const uint32_t FLAT_TEXTURE_WIDTH;
extern const uint32_t FLAT_TEXTURE_HEIGHT;
extern const uint8_t  FLAT_TEXTURE_BUFFER[600 * 600 * 3];
#endif

// ===============================================================================
// 坐标转换与投影（实现见 ll_core.c）
// ===============================================================================

// 地平天球的球坐标系→地平天球的笛卡尔坐标系（x 东 / y 北 / z 上）
void horizontal_to_xyz(float azimuth_deg, float altitude_deg, float R, float *x, float *y, float *z);
// 地平天球的球坐标系→地平天球的笛卡尔坐标系→投影到地面投影坐标系
void horizontal_to_screen_xy(
    float azimuth_deg, float altitude_deg, float radius,
    float center_x, float center_y, float view_height, float *scr_x, float *scr_y
);
// 已废弃：屏幕坐标系→地面投影坐标系→反演回地平天球的直角坐标系
int32_t screen_xy_to_xyz(
    float scr_x, float scr_y,
    float radius, float center_x, float center_y,
    float *x, float *y, float *z
);
// 笛卡尔坐标系 → 地平天球球坐标系 (altitude, azimuth, radius)
void xyz_to_horizontal(float x, float y, float z, float *azimuth_deg, float *altitude_deg, float *radius);

// 投影/反投影的局部坐标系（只取决于视角参数；每帧建一次，逐像素只做点积）
typedef struct {
    float vx, vy, vz;     // Z 轴：视线方向（单位向量）
    float xx, xy, xz;     // X 轴：屏幕右（已含 roll）
    float yx, yy, yz;     // Y 轴：屏幕上（已含 roll）
    float radius;
    float center_x, center_y;
    float f;
    int32_t projection;
} Sky_Basis;

void sky_basis_build(
    Sky_Basis *b,
    float radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection
);
void fisheye_project_basis(const Sky_Basis *b, float azimuth_deg, float altitude_deg, float *scr_x, float *scr_y);
void fisheye_unproject_basis(const Sky_Basis *b, float scr_x, float scr_y, float *x, float *y, float *z);

// 鱼眼/透视投影（屏幕坐标 ↔ 地平天球方向）
void fisheye_project(
    float azimuth_deg, float altitude_deg, float radius,
    float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f,
    int32_t projection,
    float *scr_x, float *scr_y
);
void fisheye_unproject(
    float scr_x, float scr_y,
    float radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    float *x, float *y, float *z
);

// 屏幕方向图（每个屏幕像素 → 地平系方向）：视角不变时完全可复用。
// refresh 按需重建（参数未变时立即返回），ready 校验尺寸与有效性（宽高不符返回 0）。
void    fisheye_dir_map_refresh(
    uint32_t width, uint32_t height,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection
);
int32_t fisheye_dir_map_ready(int32_t width, int32_t height);
int32_t fisheye_dir_map_valid(void);
void    fisheye_dir_map_get(int32_t x, int32_t y, float *rx, float *ry, float *rz);
void    fisheye_dir_map_free(void);

// 双线性插值采样（越界返回 0；x 环绕、y 钳制）
void bilinear_sample(uint8_t *frame_buffer, uint32_t fb_width, uint32_t fb_height,
                     float x, float y, float *r, float *g, float *b);

#ifdef __cplusplus
}
#endif

#endif // __NANO_LL_CORE_H__
