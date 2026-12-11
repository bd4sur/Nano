// ===============================================================================
// ll_atmo —— 大气散射与摄影光学（实现）
//
//   本文件分区（自上而下）：
//     1) 模型 1/2/3 的逐像素散射 + 统一 dispatch（逐字迁自 celestial.c）
//     2) 模型 1~3 的预积分 LUT（transmittance + inscatter）
//     3) 模型 5 的海洋天空：介质/LUT/天空像素/AgX（逐字迁自 celestial_ocean.c）
//     4) 模型 5 的每帧环境（Ll_Atmo_Env）与对外查询（地景只读）
//     5) 模型 4 的大气半边 / 体积云 → ll_cloud.c；摄影光学（星芒/镜头光晕）随后并入
// ===============================================================================
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "platform.h"
#include "graphics.h"
#include "ll_core.h"
#include "ll_astro.h"   // 星芒复用 get_luminance（亮度定义与天体一致）
#include "ll_atmo.h"

// ===============================================================================
// 散射
// ===============================================================================

// 计算大气散射强度
void scatter_model_1(
    float ray_x, float ray_y, float ray_z, float sun_x, float sun_y, float sun_z,
    float *red, float *green, float *blue,
    int32_t enable_opt_lut
) {

    // 视线向量归一化
    float ray_length = sqrtf(ray_x * ray_x + ray_y * ray_y + ray_z * ray_z);
    if (ray_length == 0.0f) {
        *red = 0;
        *green = 0;
        *blue = 0;
        return;
    }
    float ray_norm_x = ray_x / ray_length;
    float ray_norm_y = ray_y / ray_length;
    float ray_norm_z = ray_z / ray_length;


    // 太阳方向归一化
    float sun_vec_radius = sqrtf(sun_x * sun_x + sun_y * sun_y + sun_z * sun_z);
    if (sun_vec_radius == 0.0f) {
        *red = 0;
        *green = 255.0;
        *blue = 0;
        return;
    }
    float sun_norm_x = sun_x / sun_vec_radius;
    float sun_norm_y = sun_y / sun_vec_radius;
    float sun_norm_z = sun_z / sun_vec_radius;


    // 太阳光入射路径：计算仰角、天顶角、大气光学质量
    float sun_altitude = asinf(MAX(-1.0f, MIN(1.0f, sun_norm_z))); // [-π/2, π/2]
    float sun_altitude_deg = sun_altitude * 180.0f / M_PI;
    float sun_zenith = M_PI_2 - sun_altitude; // [0, π]
    float sun_zenith_deg = 90.0f - sun_altitude_deg;
    float sun_air_mass = 0.0f;
    // Kasten-Young, Ref. https://kexue.fm/archives/396
    if (sun_altitude_deg >= 0.0f) {
        sun_air_mass = 1.0f / (cosf(sun_zenith) + 0.50572f * powf(96.07995f - sun_zenith_deg, -1.6364f));
    }
    else {
        sun_air_mass = 40.0f;
    }


    // 观察者视线的仰角、天顶角、大气光学质量
    float view_zenith = acosf(MAX(0.0f, MIN(1.0f, ray_norm_z)));
    float view_zenith_deg = view_zenith * 180.0f / M_PI;
    float view_altitude_deg = 90.0f - view_zenith_deg;
    float view_air_mass = 0.0f;
    // Kasten-Young
    if (view_altitude_deg >= 0.0f) {
        view_air_mass = 1.0f / (cosf(view_zenith) + 0.50572f * powf(96.07995f - view_zenith_deg, -1.6364f));
    }
    else {
        view_air_mass = 40.0f;
    }


    // 观察方向与太阳方向夹角余弦
    float cos_theta = ray_norm_x * sun_norm_x + ray_norm_y * sun_norm_y + ray_norm_z * sun_norm_z;


    // 米氏散射相函数
    const float MIE_G = 0.9f;
    float mie_phase = powf(1.0f + MIE_G * MIE_G - 2.0f * MIE_G * cos_theta, -1.5f);


    // 瑞利散射相函数
    float rayleigh_phase = (1.0f + cos_theta * cos_theta) * 0.75f;


    // 计算视线方向的大气密度系数：直觉上来看，密度越大，对散射的贡献越大
    float rz = MAX(0.01, ray_norm_z); // 避免除零
    const float ATMOSPHERE_HEIGHT = 8.5f;
    float density_factor = expf_fast_schraudolph(-rz / ATMOSPHERE_HEIGHT);


    // 瑞利散射系数：分波长（RGB通道）计算
    const float RAYLEIGH_BETA = 0.3f;
    const float RAYLEIGH_WAVELENGTH_FACTORS[3] = { 680, 550, 450 };
    // rayleigh_beta_at_wavelength[i] = RAYLEIGH_BETA * Math.pow(rayleigh_ref_wavelength / RAYLEIGH_WAVELENGTH_FACTORS[i], 4);
    float rayleigh_ref_wavelength = RAYLEIGH_WAVELENGTH_FACTORS[1]; // G分量作为参考波长
    float wl_0 = rayleigh_ref_wavelength / RAYLEIGH_WAVELENGTH_FACTORS[0]; // R
    float wl_1 = rayleigh_ref_wavelength / RAYLEIGH_WAVELENGTH_FACTORS[1]; // G
    float wl_2 = rayleigh_ref_wavelength / RAYLEIGH_WAVELENGTH_FACTORS[2]; // B

    float rayleigh_beta_0 = RAYLEIGH_BETA * wl_0 * wl_0 * wl_0 * wl_0; // R
    float rayleigh_beta_1 = RAYLEIGH_BETA * wl_1 * wl_1 * wl_1 * wl_1; // G
    float rayleigh_beta_2 = RAYLEIGH_BETA * wl_2 * wl_2 * wl_2 * wl_2; // B


    // 米氏散射系数：地平线附近，气溶胶浓度剧增（用viewAirMass模拟），米氏散射贡献显著上升
    const float MIE_BETA_BASE = 0.001f;
    const float MIE_BETA_MAX = 0.1f;
    float mie_beta = MIN(MIE_BETA_MAX, MIE_BETA_BASE * view_air_mass);


    // 计算每个通道的散射强度
    
    float mie_contrib = mie_beta * mie_phase;

    float rayleigh_contrib_0 = rayleigh_beta_0 * rayleigh_phase;
    float rayleigh_contrib_1 = rayleigh_beta_1 * rayleigh_phase;
    float rayleigh_contrib_2 = rayleigh_beta_2 * rayleigh_phase;

    float attn_scale = (sun_altitude_deg >= 0) ? (expf_fast_schraudolph(-powf((sun_altitude_deg / 20.0f), 4.0f)) + 0.01f) : (1.0f);

    float attn_0 = expf_fast_schraudolph(-(rayleigh_beta_0 + mie_beta) * view_air_mass * attn_scale);
    float attn_1 = expf_fast_schraudolph(-(rayleigh_beta_1 + mie_beta) * view_air_mass * attn_scale);
    float attn_2 = expf_fast_schraudolph(-(rayleigh_beta_2 + mie_beta) * view_air_mass * attn_scale);

    // 臭氧吸收
    const float OZONE_ABSORPTION[3] = { 0.005,  0.040,  0.025 };
    float ozone_transmittance_0 = expf_fast_schraudolph(-OZONE_ABSORPTION[0] * sun_air_mass * 0.8);
    float ozone_transmittance_1 = expf_fast_schraudolph(-OZONE_ABSORPTION[1] * sun_air_mass * 0.8);
    float ozone_transmittance_2 = expf_fast_schraudolph(-OZONE_ABSORPTION[2] * sun_air_mass * 0.8);

    float scattered_0 = (rayleigh_contrib_0 + mie_contrib) * attn_0 * ozone_transmittance_0 * density_factor;
    float scattered_1 = (rayleigh_contrib_1 + mie_contrib) * attn_1 * ozone_transmittance_1 * density_factor;
    float scattered_2 = (rayleigh_contrib_2 + mie_contrib) * attn_2 * ozone_transmittance_2 * density_factor;

    // 太阳落到地平线以下时，进一步衰减散射光
    float night_attn = (sun_altitude_deg >= 0) ? (1.0f) : MAX(0.0f, expf_fast_schraudolph(0.016f * sun_altitude_deg));
    scattered_0 *= night_attn;
    scattered_1 *= night_attn;
    scattered_2 *= night_attn;

    // 全局增益、限幅、输出
    const float global_gain = 2.0;
    *red   = MIN(1.0f, scattered_0 * global_gain);
    *green = MIN(1.0f, scattered_1 * global_gain);
    *blue  = MIN(1.0f, scattered_2 * global_gain);
}


// 计算大气散射强度（模型2：Nishita模型）
// Ref. https://www.scratchapixel.com/lessons/procedural-generation-virtual-worlds/simulating-sky/simulating-colors-of-the-sky.html
void scatter_model_2(
    float ray_x, float ray_y, float ray_z, float sun_x, float sun_y, float sun_z,
    float *red, float *green, float *blue,
    int32_t enable_opt_lut /* dummy */
) {

    // 视线向量归一化
    float ray_length = sqrtf(ray_x * ray_x + ray_y * ray_y + ray_z * ray_z);
    if (ray_length == 0.0f) {
        *red = 0;
        *green = 0;
        *blue = 0;
        return;
    }
    float ray_norm_x = ray_x / ray_length;
    float ray_norm_y = ray_y / ray_length;
    float ray_norm_z = ray_z / ray_length;


    // 太阳方向归一化
    float sun_vec_radius = sqrtf(sun_x * sun_x + sun_y * sun_y + sun_z * sun_z);
    if (sun_vec_radius == 0.0f) {
        *red = 0;
        *green = 255.0;
        *blue = 0;
        return;
    }
    float sun_norm_x = sun_x / sun_vec_radius;
    float sun_norm_y = sun_y / sun_vec_radius;
    float sun_norm_z = sun_z / sun_vec_radius;

    // 太阳仰角
    float sun_altitude = asinf(MAX(-1.0f, MIN(1.0f, sun_norm_z))); // [-π/2, π/2]
    float sun_altitude_deg = sun_altitude * 180.0f / M_PI;

    // 观察者视线仰角
    float view_zenith = acosf(MAX(0.0f, MIN(1.0f, ray_norm_z)));
    float view_zenith_deg = view_zenith * 180.0f / M_PI;
    float view_altitude_deg = 90.0f - view_zenith_deg;

    // 观察方向与太阳方向夹角余弦
    float cos_theta = ray_norm_x * sun_norm_x + ray_norm_y * sun_norm_y + ray_norm_z * sun_norm_z;

    // 米氏散射相函数
    const float g = 0.76f;
    float mie_phase = 3.0f / (8.0f * M_PI) * ((1.0f - g*g) * (1.0f + cos_theta * cos_theta)) / ((2.0f + g*g) * powf(1.0f + g*g - 2.0f * g * cos_theta, 1.5f));

    // 瑞利散射相函数
    float rayleigh_phase = (1.0f + cos_theta * cos_theta) * 0.75f;

    // 瑞利散射系数：分波长（RGB通道）计算
    const float RAYLEIGH_WAVELENGTH_FACTORS[3] = { 680, 550, 450 };
    const float rayleigh_beta_base = 0.04f;
    // rayleigh_beta_at_wavelength[i] = rayleigh_beta_base * Math.pow(rayleigh_ref_wavelength / RAYLEIGH_WAVELENGTH_FACTORS[i], 4);
    float rayleigh_ref_wavelength = RAYLEIGH_WAVELENGTH_FACTORS[1]; // G分量作为参考波长
    float wl_0 = rayleigh_ref_wavelength / RAYLEIGH_WAVELENGTH_FACTORS[0]; // R
    float wl_1 = rayleigh_ref_wavelength / RAYLEIGH_WAVELENGTH_FACTORS[1]; // G
    float wl_2 = rayleigh_ref_wavelength / RAYLEIGH_WAVELENGTH_FACTORS[2]; // B

    float rayleigh_beta_0 = rayleigh_beta_base * wl_0 * wl_0 * wl_0 * wl_0; // R
    float rayleigh_beta_1 = rayleigh_beta_base * wl_1 * wl_1 * wl_1 * wl_1; // G
    float rayleigh_beta_2 = rayleigh_beta_base * wl_2 * wl_2 * wl_2 * wl_2; // B

    // 米氏散射系数
    float mie_beta = 0.05;

    const float H = 8.0f;   // 大气层厚度
    const float H_R = 8.0f;  // 瑞利散射高度
    const float H_M = 1.2f;  // 米氏散射高度
    // 地球+大气层半径，用于计算几何光程，控制维纳斯带强度
    float R = (sun_altitude_deg >= 0.0f) ? ((3000.0f-300.0f) * expf_fast_schraudolph(-sun_altitude_deg * 0.1f) + 300.0f)
                                         : ((3000.0f-60.0f) * expf_fast_schraudolph(sun_altitude_deg * 0.2f) + 60.0f);

    const int32_t S = 4; // 路径积分的取样点数

    // 已知三角形ABC，AB固定为(R-H)，AC固定为R，角B=α+90°，求BC关于α的表达式。

    float view_alt = (view_altitude_deg >= 90.0f) ? (180.0f - view_altitude_deg) : view_altitude_deg;
    float cos_view_alt = cosf(to_rad_float(view_alt));
    float sin_view_alt = sinf(to_rad_float(view_alt));
    float Lray = sqrtf(R*R - (R-H)*(R-H) * cos_view_alt * cos_view_alt) - (R-H) * sin_view_alt;

    float sun_alt = (sun_altitude_deg >= 90.0f) ? (180.0f - sun_altitude_deg) : sun_altitude_deg;
    float cos_sun_alt = cosf(to_rad_float(sun_alt));
    float sin_sun_alt = sinf(to_rad_float(sun_alt));
    float Lsun = sqrtf(R*R - (R-H)*(R-H) * cos_sun_alt * cos_sun_alt) - (R-H) * sin_sun_alt;

    float sum_R_r = 0.0f; float sum_R_g = 0.0f; float sum_R_b = 0.0f;
    float sum_M_r = 0.0f; float sum_M_g = 0.0f; float sum_M_b = 0.0f;
    float depth_R = 0.0f;
    float depth_M = 0.0f;

    for (int32_t i = 0; i < S; i++) {
        float t = (float)i / (float)S;

        float L_t = t * Lray;
        float dl = L_t / (float)S;
        float h_R_t = t * H_R;
        float h_M_t = t * H_M;
        float density_R_t = expf_fast_schraudolph(-h_R_t / H_R);
        float density_M_t = expf_fast_schraudolph(-h_M_t / H_M);

        depth_R += density_R_t * dl;
        depth_M += density_M_t * dl;

        float depth_sun_R = 0;
        float depth_sun_M = 0;

        float Lsun_t = (1-t) * Lsun;
        float dlsun = Lsun_t / (float)S;

        for (int32_t j = 0; j < S; j++) {
            float n = (float)j / (float)S;
            float hsun_R = h_R_t + n * (1-t) * H_R;
            float hsun_M = h_M_t + n * (1-t) * H_M;
            float density_sun_R = expf_fast_schraudolph(-hsun_R / H_R);
            float density_sun_M = expf_fast_schraudolph(-hsun_M / H_M);
            depth_sun_R += density_sun_R * dlsun;
            depth_sun_M += density_sun_M * dlsun;
        }

        float tau_r = rayleigh_beta_0 * (depth_sun_R + depth_R) + mie_beta * (depth_sun_M + depth_M) * 1.1;
        float tau_g = rayleigh_beta_1 * (depth_sun_R + depth_R) + mie_beta * (depth_sun_M + depth_M) * 1.1;
        float tau_b = rayleigh_beta_2 * (depth_sun_R + depth_R) + mie_beta * (depth_sun_M + depth_M) * 1.1;

        float attn_r = expf_fast_schraudolph(-tau_r);
        float attn_g = expf_fast_schraudolph(-tau_g);
        float attn_b = expf_fast_schraudolph(-tau_b);

        sum_R_r += attn_r * depth_R; sum_R_g += attn_g * depth_R; sum_R_b += attn_b * depth_R;
        sum_M_r += attn_r * depth_M; sum_M_g += attn_g * depth_M; sum_M_b += attn_b * depth_M;
    }

    // 臭氧吸收
    const float OZONE_ABSORPTION[3] = { 0.005,  0.040,  0.025 };
    float oz_factor = 0.16f;
    float oz_r = expf_fast_schraudolph(-OZONE_ABSORPTION[0] * Lsun * oz_factor);
    float oz_g = expf_fast_schraudolph(-OZONE_ABSORPTION[1] * Lsun * oz_factor);
    float oz_b = expf_fast_schraudolph(-OZONE_ABSORPTION[2] * Lsun * oz_factor);

    float scattered_0 = (sum_R_r * rayleigh_beta_0 * rayleigh_phase + sum_M_r * mie_beta * mie_phase) * oz_r;
    float scattered_1 = (sum_R_g * rayleigh_beta_1 * rayleigh_phase + sum_M_g * mie_beta * mie_phase) * oz_g;
    float scattered_2 = (sum_R_b * rayleigh_beta_2 * rayleigh_phase + sum_M_b * mie_beta * mie_phase) * oz_b;

    // 全局增益、限幅、输出
    // const float global_gain = (4.0f-1.8f) * expf_fast_schraudolph(-(sun_altitude_deg / 3.0f) * (sun_altitude_deg / 3.0f)) + 1.8f;
    const float global_gain = 2.0f;
    *red   = MIN(1.0f, scattered_0 * global_gain);
    *green = MIN(1.0f, scattered_1 * global_gain);
    *blue  = MIN(1.0f, scattered_2 * global_gain);
}


/* ================================================================
 * 大气物理常数（国际单位制，长度单位：米）
 *
 * 模型基于 Nishita et al. 1993，扩展如下改进：
 *   · 球形几何（精确射线-球面求交）
 *   · 逐采样点地球遮蔽阴影检测
 *   · 二阶多次散射（对天球方向的数值积分）
 * ================================================================ */
static const float S3_Re  = 6360e3f;          /* 地球半径 (m) */
static const float S3_Ra  = 6420e3f;          /* 大气层外边界半径 (m) */
static const float S3_Hr  = 7994.0f;          /* Rayleigh 标高 (m) */
static const float S3_Hm  = 1200.0f;          /* Mie 标高 (m) */

/* Rayleigh 海平面散射系数 (m⁻¹)，对应 R(680nm) / G(550nm) / B(440nm) */
static const float S3_bR0 = 5.8e-6f;
static const float S3_bR1 = 13.5e-6f;
static const float S3_bR2 = 33.1e-6f;
static const float S3_bM  = 16e-6f;           /* Mie 散射系数 (m⁻¹) */
static const float S3_bMe = 16e-6f * 0.1f;    /* Mie 消光系数 ≈ 1.1 × 散射系数 NOTE 防止地平线消光过度，故将其调整到0.1 */
static const float S3_g   = 0.76f;            /* Mie 各向异性参数（前向散射优势） */
static const float S3_SUN = 20.0f;            /* 太阳强度归一化系数 */

/* 上半球离散采样方向（原始未归一化值，在函数入口处完成归一化）
 * 索引顺序：天顶、偏东上、偏西上、偏北上、偏南上、东北、西北、东南、西南
 * 重要：这些是固定的物理方向，不含任何太阳角度阈值逻辑。 */
static const float s3_amb_raw_x[9] = {  0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f,  1.0f, -1.0f };
static const float s3_amb_raw_y[9] = {  0.0f,  0.0f,  0.0f,  1.0f, -1.0f,  1.0f,  1.0f, -1.0f, -1.0f };
static const float s3_amb_raw_z[9] = {  1.0f,  0.5f,  0.5f,  0.5f,  0.5f,  0.5f,  0.5f,  0.5f,  0.5f };

/* ================================================================
 * 散射相位函数
 *
 * 参数约定与 Nishita 参考代码一致：
 *   μ = dot(视线方向 d, 太阳方向 sunDir)
 *
 * 物理意义：μ 是视线方向与太阳方向的夹角余弦。
 * 对于 Rayleigh（μ² 对称），取值方向不影响结果；
 * 对于 Mie（g=0.76 前向散射），μ=1 时达到峰值，
 * 即观测者朝向太阳时散射最强——物理上正确。
 * ================================================================ */
static float s3_phaseR(float mu) {
    return 3.0f / (16.0f * (float)M_PI) * (1.0f + mu * mu);
}

static float s3_phaseM(float mu) {
    float base = 1.0f + S3_g * S3_g - 2.0f * S3_g * mu;
    if (base < 1e-10f) base = 1e-10f;
    return 3.0f / (8.0f * (float)M_PI)
           * ((1.0f - S3_g * S3_g) * (1.0f + mu * mu))
           / ((2.0f + S3_g * S3_g) * powf(base, 1.5f));
}

/* ================================================================
 * 射线–球面求交（球心在坐标原点，半径 r）
 *
 * |o + t·d|² = r²  =>  t² + 2(o·d)t + (|o|²−r²) = 0
 *
 * 注意：若射线起点在球内（如大气内），则 t₀ < 0 < t₁，
 * 调用处应取 t = max(0, t₀) 作为积分起点。
 *
 * 返回 1  → 有交点，结果写入 *t0, *t1；
 * 返回 0 → 判别式小于 0，无交点。
 * ================================================================ */
static int32_t s3_rsi(
    float ox, float oy, float oz,
    float dx, float dy, float dz,
    float r,
    float *t0, float *t1) {
    float b    = 2.0f * (ox * dx + oy * dy + oz * dz);
    float c    = (ox * ox + oy * oy + oz * oz) - r * r;
    float disc = b * b - 4.0f * c;       /* a = 1（d 已归一化） */
    if (disc < 0.0f) return 0;
    float sq = sqrtf(disc);
    *t0 = (-b - sq) * 0.5f;
    *t1 = (-b + sq) * 0.5f;
    return 1;
}

/* ================================================================
 * 核心单次散射步进（Nishita 1993，公式 4 / 5）
 *
 * 沿射线 o + t·d（t ∈ [t0, t1]）数值积分。
 * 主射线取 nV 个采样点，每点向太阳方向追踪 nL 个次级采样，
 * 判断是否被地球遮挡，并计算两段路径的合并透射率。
 *
 * 输出（通过指针参数）：
 *   *sumR0/1/2 = Σᵢ exp(−τᶜᵢ) · ρR(hᵢ) · Δs   （Rayleigh 加权积分）
 *   *sumM0/1/2 = Σᵢ exp(−τᶜᵢ) · ρM(hᵢ) · Δs   （Mie 加权积分）
 *
 * 最终颜色 = (sumR[c]·βR[c]·PR + sumM[c]·βM·PM) · SUN
 * ================================================================ */
static void s3_marchRay(
    float ox,     float oy,     float oz,
    float dx,     float dy,     float dz,
    float t0,     float t1,     int nV,   int nL,
    float sun_dx, float sun_dy, float sun_dz,
    float *out_sumR0, float *out_sumR1, float *out_sumR2,
    float *out_sumM0, float *out_sumM1, float *out_sumM2
) {
    float segLen = (t1 - t0) / (float)nV;
    float sumR0 = 0.0f, sumR1 = 0.0f, sumR2 = 0.0f;
    float sumM0 = 0.0f, sumM1 = 0.0f, sumM2 = 0.0f;
    float odR = 0.0f, odM = 0.0f;    /* 沿主射线从起点累积的光学深度 */

    for (int i = 0; i < nV; i++) {
        float t     = t0 + ((float)i + 0.5f) * segLen;
        float pos_x = ox + dx * t;
        float pos_y = oy + dy * t;
        float pos_z = oz + dz * t;
        float h     = sqrtf(pos_x * pos_x + pos_y * pos_y + pos_z * pos_z) - S3_Re;
        /* if (h < 0.0f) continue; */   /* 采样点位于地表以下，跳过 */

        /* 当前采样点的大气密度（指数衰减）× 路径增量 */
        float dR = expf_fast_schraudolph(-h / S3_Hr) * segLen;
        float dM = expf_fast_schraudolph(-h / S3_Hm) * segLen;
        odR += dR;
        odM += dM;

        /* ── 向太阳方向追踪次级射线 ── */
        float sh_t0, sh_t1;
        if (!s3_rsi(pos_x, pos_y, pos_z, sun_dx, sun_dy, sun_dz, S3_Ra, &sh_t0, &sh_t1))
            continue;
        if (sh_t1 <= 0.0f) continue;

        float lSeg    = sh_t1 / (float)nL;
        float lR      = 0.0f, lM = 0.0f;
        int32_t blocked = 0;

        for (int j = 0; j < nL; j++) {
            float lt   = ((float)j + 0.5f) * lSeg;
            float lp_x = pos_x + sun_dx * lt;
            float lp_y = pos_y + sun_dy * lt;
            float lp_z = pos_z + sun_dz * lt;
            float lh   = sqrtf(lp_x * lp_x + lp_y * lp_y + lp_z * lp_z) - S3_Re;
            if (lh < 0.0f) { blocked = 1; break; }   /* ← 地球遮蔽：此采样点无直射阳光 */
            lR += expf_fast_schraudolph(-lh / S3_Hr) * lSeg;
            lM += expf_fast_schraudolph(-lh / S3_Hm) * lSeg;
        }
        if (blocked) continue;   /* 整段太阳射线被遮，跳过此视线采样点 */

        /* 合并透射率（公式5：e^a · e^b = e^(a+b)，避免两次指数调用） */
        float odR_lR = odR + lR;
        float odM_lM = odM + lM;
        float tau0   = S3_bR0 * odR_lR + S3_bMe * odM_lM;
        float tau1   = S3_bR1 * odR_lR + S3_bMe * odM_lM;
        float tau2   = S3_bR2 * odR_lR + S3_bMe * odM_lM;
        float atten0 = expf_fast_schraudolph(-tau0);
        float atten1 = expf_fast_schraudolph(-tau1);
        float atten2 = expf_fast_schraudolph(-tau2);
        sumR0 += atten0 * dR;   sumM0 += atten0 * dM;
        sumR1 += atten1 * dR;   sumM1 += atten1 * dM;
        sumR2 += atten2 * dR;   sumM2 += atten2 * dM;
    }

    *out_sumR0 = sumR0;  *out_sumR1 = sumR1;  *out_sumR2 = sumR2;
    *out_sumM0 = sumM0;  *out_sumM1 = sumM1;  *out_sumM2 = sumM2;
}

/* HDR 色调映射（原 JS 局部内联函数，移至函数外部） */
static float s3_hdr_mapping(float x) {
    const float e = 0.2f;
    return (sqrtf(1.0f + e) / 2.0f)
           * (sqrtf((1.0f + x) * (1.0f + x) + e)
              - sqrtf((1.0f - x) * (1.0f - x) + e));
}

/* ================================================================
 * scatter_model_3：大气散射主函数
 * ================================================================ */
void scatter_model_3(
    float ray_x, float ray_y, float ray_z,
    float sun_x, float sun_y, float sun_z,
    float *red, float *green, float *blue,   /* Output */
    int32_t enable_opt_lut                   /* dummy */
) {
    (void)enable_opt_lut;

    /* ================================================================
     * 输入归一化与有效性检验
     * ================================================================ */
    float ray_proc_x = ray_x;
    float ray_proc_y = ray_y;
    float ray_proc_z = (ray_z < 0.0f) ? -ray_z : ray_z;

    /* dir = vNorm(ray_vec_processed) */
    float ray_proc_len = sqrtf(  ray_proc_x * ray_proc_x
                               + ray_proc_y * ray_proc_y
                               + ray_proc_z * ray_proc_z);
    float dir_x, dir_y, dir_z;
    if (ray_proc_len > 1e-12f) {
        dir_x = ray_proc_x / ray_proc_len;
        dir_y = ray_proc_y / ray_proc_len;
        dir_z = ray_proc_z / ray_proc_len;
    } else {
        dir_x = 0.0f;  dir_y = 0.0f;  dir_z = 0.0f;
    }

    /* sunDir = vNorm(sun_vec) */
    float sun_len = sqrtf(sun_x * sun_x + sun_y * sun_y + sun_z * sun_z);
    float sunDir_x, sunDir_y, sunDir_z;
    if (sun_len > 1e-12f) {
        sunDir_x = sun_x / sun_len;
        sunDir_y = sun_y / sun_len;
        sunDir_z = sun_z / sun_len;
    } else {
        sunDir_x = 0.0f;  sunDir_y = 0.0f;  sunDir_z = 0.0f;
    }

    /* if (vLen(dir) < 0.5 || vLen(sunDir) < 0.5) return [0, 0, 0] */
    float dir_vlen    = sqrtf(dir_x    * dir_x    + dir_y    * dir_y    + dir_z    * dir_z);
    float sunDir_vlen = sqrtf(sunDir_x * sunDir_x + sunDir_y * sunDir_y + sunDir_z * sunDir_z);
    if (dir_vlen < 0.5f || sunDir_vlen < 0.5f) {
        *red = 0.0f;  *green = 0.0f;  *blue = 0.0f;
        return;
    }

    /* 观测者位于海平面（坐标系：Z 轴朝上，与原代码一致） */
    const float orig_x = 0.0f;
    const float orig_y = 0.0f;
    const float orig_z = S3_Re + 1.0f;

    /* 太阳仰角 */
    float sdir_z_cl       = sunDir_z < -1.0f ? -1.0f : (sunDir_z > 1.0f ? 1.0f : sunDir_z);
    float sunElevation    = asinf(sdir_z_cl);              /* [-π/2, π/2] */
    float sunElevationDeg = sunElevation * 180.0f / (float)M_PI;

    /* 观察者视线的仰角、天顶角 */
    float dir_z_cl         = dir_z < 0.0f ? 0.0f : (dir_z > 1.0f ? 1.0f : dir_z);
    float viewZenith       = acosf(dir_z_cl);
    float viewZenithDeg    = viewZenith * 180.0f / (float)M_PI;
    float viewElevationDeg = 90.0f - viewZenithDeg;

    /* ================================================================
     * 确定主视线与大气球的有效积分范围
     * ================================================================ */
    float atmHit_t0, atmHit_t1;
    if (!s3_rsi(orig_x, orig_y, orig_z, dir_x, dir_y, dir_z, S3_Ra,
                &atmHit_t0, &atmHit_t1)
        || atmHit_t1 < 0.0f) {
        *red = 0.0f;  *green = 0.0f;  *blue = 0.0f;
        return;
    }
    float tMin = (atmHit_t0 > 0.0f) ? atmHit_t0 : 0.0f;
    float tMax = atmHit_t1;

    float earthHit_t0, earthHit_t1;
    if (s3_rsi(orig_x, orig_y, orig_z, dir_x, dir_y, dir_z, S3_Re,
               &earthHit_t0, &earthHit_t1)
        && earthHit_t0 > 1.0f) {
        /* 视线从外部射入地球（观测者在地面以上，ray 指向地面方向） */
        if (earthHit_t0 < tMax) tMax = earthHit_t0;
    }

    if (tMax <= tMin) {
        *red = 0.0f;  *green = 0.0f;  *blue = 0.0f;
        return;
    }

    /* ================================================================
     * 一阶单次散射（Nishita 核心路径积分）
     * ================================================================ */
    float mu1 = dir_x * sunDir_x + dir_y * sunDir_y + dir_z * sunDir_z;
    float pR1 = s3_phaseR(mu1);
    float pM1 = s3_phaseM(mu1);

    float sc1_sumR0, sc1_sumR1, sc1_sumR2;
    float sc1_sumM0, sc1_sumM1, sc1_sumM2;
    s3_marchRay(
        orig_x, orig_y, orig_z,
        dir_x,  dir_y,  dir_z,
        tMin, tMax, LINGLONG_SCATTER_MARCHRAY_NV, LINGLONG_SCATTER_MARCHRAY_NL,
        sunDir_x, sunDir_y, sunDir_z,
        &sc1_sumR0, &sc1_sumR1, &sc1_sumR2,
        &sc1_sumM0, &sc1_sumM1, &sc1_sumM2);

    /* color 数组直接累加后续贡献，此处先写入一阶结果 */
    float color0 = (sc1_sumR0 * S3_bR0 * pR1 + sc1_sumM0 * S3_bM * pM1) * S3_SUN;
    float color1 = (sc1_sumR1 * S3_bR1 * pR1 + sc1_sumM1 * S3_bM * pM1) * S3_SUN;
    float color2 = (sc1_sumR2 * S3_bR2 * pR1 + sc1_sumM2 * S3_bM * pM1) * S3_SUN;

    /* ================================================================
     * 二阶多次散射（第一性原理数值积分）
     *
     * 物理机制：视线上每个采样点 X 除接受直射阳光（一阶散射）外，
     * 还受到来自其他方向的已散射天光照射。
     *
     * 晨昏时段：下层大气处于地球阴影中，一阶散射贡献极少；
     * 但高层大气仍在阳光照射下，并向各方向发出一次散射天光，
     * 这些光子到达 X 后再次散射至观测者——这是真实黄昏/晨曦
     * 天空亮度的主要物理来源，无需任何阈值判断，完全由几何决定。
     *
     * 积分公式（对视线路径和天球方向各取一次数值积分）：
     *
     *   L₂(eye) = ∫_view T(eye→X) ·
     *       ∫_{4π} L₁(X,ω) · [βR·PR(ω,d) + βM·PM(ω,d)] · dω · dt
     *
     *   其中：
     *     · T(eye→X)  : 视线方向的透射率（已在主射线中累积）
     *     · L₁(X,ω)   : 从 X 沿方向 ω 的一次散射天光辐亮度
     *                    由轻量 marchRay 调用计算（4+4 采样）
     *     · βR·PR + βM·PM : X 处将入射天光向观测者方向散射的强度
     *     · 球面积分用 N_AMB 个均匀方向蒙特卡洛离散化（dΩ = 2π/N）
     *
     * 相位函数方向约定：
     *     入射光子行进方向 = −ω（天光从方向 ω 射向 X）
     *     出射光子行进方向 = −d（从 X 射向眼睛，d = orig→X 方向）
     *     μ_scatter = cos θ = dot(−ω, −d) = dot(ω, d)
     * ================================================================ */

    /* 上半球离散采样方向（9 方向，准均匀覆盖上半球 2π sr）
     * 重要：这些是固定的物理方向，不含任何太阳角度阈值逻辑 */
    float ambDirs_x[9], ambDirs_y[9], ambDirs_z[9];
    for (int k = 0; k < 9; k++) {
        float l = sqrtf(  s3_amb_raw_x[k] * s3_amb_raw_x[k]
                        + s3_amb_raw_y[k] * s3_amb_raw_y[k]
                        + s3_amb_raw_z[k] * s3_amb_raw_z[k]);
        if (l > 1e-12f) {
            ambDirs_x[k] = s3_amb_raw_x[k] / l;
            ambDirs_y[k] = s3_amb_raw_y[k] / l;
            ambDirs_z[k] = s3_amb_raw_z[k] / l;
        } else {
            ambDirs_x[k] = 0.0f;
            ambDirs_y[k] = 0.0f;
            ambDirs_z[k] = 0.0f;
        }
    }

    const int   N_AMB  = 9;
    const float dOmega = 2.0f * (float)M_PI / (float)N_AMB;  /* 每方向代表的立体角（上半球 2π / N_AMB） */

    const int N_V2  = LINGLONG_SCATTER_MARCHRAY_V2;     /* 二阶路径采样数（粗于一阶，节省算力） */
    float     segV2 = (tMax - tMin) / (float)N_V2;
    float     odR2  = 0.0f, odM2 = 0.0f;         /* 累积视线光学深度（eye → 当前采样点） */

    float global_gain = (16.0f - 2.0f)
                        * expf_fast_schraudolph(-(sunElevationDeg / 10.0f) * (sunElevationDeg / 10.0f))
                        + 2.0f;

    for (int i = 0; i < N_V2; i++) {
        float t     = tMin + ((float)i + 0.5f) * segV2;
        float pos_x = orig_x + dir_x * t;
        float pos_y = orig_y + dir_y * t;
        float pos_z = orig_z + dir_z * t;
        float h     = sqrtf(pos_x * pos_x + pos_y * pos_y + pos_z * pos_z) - S3_Re;
        if (h < 0.0f) continue;

        float dR = expf_fast_schraudolph(-h / S3_Hr) * segV2;
        float dM = expf_fast_schraudolph(-h / S3_Hm) * segV2;
        odR2 += dR;
        odM2 += dM;

        /* T(eye → X)：视线方向累积透射率 */
        float Tv0 = expf_fast_schraudolph(-(S3_bR0 * odR2 + S3_bMe * odM2));
        float Tv1 = expf_fast_schraudolph(-(S3_bR1 * odR2 + S3_bMe * odM2));
        float Tv2 = expf_fast_schraudolph(-(S3_bR2 * odR2 + S3_bMe * odM2));

        for (int k = 0; k < N_AMB; k++) {
            float ad_x = ambDirs_x[k];
            float ad_y = ambDirs_y[k];
            float ad_z = ambDirs_z[k];

            /* 从 X 出发沿方向 ad 找到大气出口（X 在大气内，t₀ < 0 < t₁） */
            float aHit_t0, aHit_t1;
            if (!s3_rsi(pos_x, pos_y, pos_z, ad_x, ad_y, ad_z,
                        S3_Ra, &aHit_t0, &aHit_t1))
                continue;
            if (aHit_t1 <= 0.0f) continue;

            /* 计算从 X 出发沿方向 ad 的一次散射天光 L₁(X, ad)
             * 使用轻量级步进（4 主采样 + 4 太阳采样），性能友好 */
            float muA = ad_x * sunDir_x + ad_y * sunDir_y + ad_z * sunDir_z;
            float sc_sumR0, sc_sumR1, sc_sumR2;
            float sc_sumM0, sc_sumM1, sc_sumM2;
            s3_marchRay(
                pos_x, pos_y, pos_z,
                ad_x,  ad_y,  ad_z,
                0.0f, aHit_t1, LINGLONG_SCATTER_MARCHRAY_NV2, LINGLONG_SCATTER_MARCHRAY_NL2,
                sunDir_x, sunDir_y, sunDir_z,
                &sc_sumR0, &sc_sumR1, &sc_sumR2,
                &sc_sumM0, &sc_sumM1, &sc_sumM2);

            float pRA = s3_phaseR(muA);
            float pMA = s3_phaseM(muA);
            float L1_0 = (sc_sumR0 * S3_bR0 * pRA + sc_sumM0 * S3_bM * pMA) * S3_SUN;
            float L1_1 = (sc_sumR1 * S3_bR1 * pRA + sc_sumM1 * S3_bM * pMA) * S3_SUN;
            float L1_2 = (sc_sumR2 * S3_bR2 * pRA + sc_sumM2 * S3_bM * pMA) * S3_SUN;

            /* X 处将天光 L₁ 散射向观测者方向
             * 相位函数参数：μ = dot(ad, dir)（见上方推导） */
            float muS = ad_x * dir_x + ad_y * dir_y + ad_z * dir_z;
            float pRS = s3_phaseR(muS);
            float pMS = s3_phaseM(muS);

            /* 二阶贡献 = L₁ · (βR·PR·ρR·Δs + βM·PM·ρM·Δs) · T(eye→X) · dΩ */
            float sigma0 = S3_bR0 * pRS * dR + S3_bM * pMS * dM;
            float sigma1 = S3_bR1 * pRS * dR + S3_bM * pMS * dM;
            float sigma2 = S3_bR2 * pRS * dR + S3_bM * pMS * dM;
            color0 += L1_0 * sigma0 * Tv0 * dOmega * global_gain;
            color1 += L1_1 * sigma1 * Tv1 * dOmega * global_gain;
            color2 += L1_2 * sigma2 * Tv2 * dOmega * global_gain;
        }
    }

    /* 臭氧吸收 */
    const float ozone_absorption0 = 0.020f;
    const float ozone_absorption1 = 0.040f;
    const float ozone_absorption2 = 0.000f;
    const float oz_scale = 90.0f;
    float oz_path = (tMax - tMin) / S3_Ra;
    color0 *= expf_fast_schraudolph(-ozone_absorption0 * oz_path * oz_scale);
    color1 *= expf_fast_schraudolph(-ozone_absorption1 * oz_path * oz_scale);
    color2 *= expf_fast_schraudolph(-ozone_absorption2 * oz_path * oz_scale);

    /* 拍脑袋：夜天光 */
    float night_light_scale = 1.0f - viewElevationDeg / 120.0f;
    color0 += 0.05f * night_light_scale;
    color1 += 0.06f * night_light_scale;
    color2 += 0.12f * night_light_scale;

    /* HDR */
    color0 = s3_hdr_mapping(color0);
    color1 = s3_hdr_mapping(color1);
    color2 = s3_hdr_mapping(color2);

    // 限幅输出
    *red   = MIN(1.0f, color0);
    *green = MIN(1.0f, color1);
    *blue  = MIN(1.0f, color2);
}



void calculate_scattered_pixel(
    float ray_x, float ray_y, float ray_z, float sun_x, float sun_y, float sun_z,
    float *red, float *green, float *blue,
    int32_t enable_opt_lut,
    int32_t model_index
) {
    if (model_index == 1) {
        scatter_model_1(ray_x, ray_y, ray_z, sun_x, sun_y, sun_z, red, green, blue, enable_opt_lut);
    }
    else if (model_index == 2) {
        scatter_model_2(ray_x, ray_y, ray_z, sun_x, sun_y, sun_z, red, green, blue, enable_opt_lut);
    }
    else if (model_index == 3) {
        scatter_model_3(ray_x, ray_y, ray_z, sun_x, sun_y, sun_z, red, green, blue, enable_opt_lut);
    }
    else if (model_index == 5) {
        // 海洋天空（web-ocean 移植）：三张 LUT 由 linglong_ocean_prepare 每帧准备
#if LINGLONG_ENABLE_DYNAMIC_LANDSCAPE
        linglong_ocean_sky_pixel(ray_x, ray_y, ray_z, red, green, blue);
#else
        // 内存紧缺平台（M5Stack）未编入海洋模块：退化为二次散射，避免选到该档时全黑
        scatter_model_3(ray_x, ray_y, ray_z, sun_x, sun_y, sun_z, red, green, blue, enable_opt_lut);
#endif
    }
    else {
        *red   = 0.0f;
        *green = 0.0f;
        *blue  = 0.0f;
    }
}


// ===============================================================================
// 预积分 LUT（Transmittance + Inscatter）
// ===============================================================================
//
// 设计原则：
//   · 所有 LUT 内存均在首次需要且 enable_opt_lut 为真时才分配。
//   · 步长由 linglong_init 通过 Linglong_Config 传入，运行时确定 LUT 维度。
//   · 当 enable_opt_lut 不启用时，不引入任何 LUT 相关内存开销。

// 全局 LUT 步长（由 linglong_init 设置）
static float g_lut_alt_step = 0.5f;
static float g_lut_azi_step = 0.5f;
static float g_lut_transmittance_step = 0.5f;

// 全局 LUT 维度（运行时计算）
static int g_lut_transmittance_bins = 0;
static int g_lut_inscatter_alt_bins = 0;
static int g_lut_inscatter_azi_bins = 0;

#define S3_LUT_INSCATTER_ALT_MIN  (-10.0f)

// ------------------------------------------------------------------------------
// Transmittance LUT（1D）
// ------------------------------------------------------------------------------
static float *s3_transmittance_lut = NULL;  // [bins * 3]，扁平化存储
static uint8_t s3_transmittance_lut_valid = 0;

static void sky_transmittance_lut_ensure(void) {
    if (s3_transmittance_lut != NULL) return;
    g_lut_transmittance_bins = (int)(90.0f / g_lut_transmittance_step) + 1;
    s3_transmittance_lut = (float *)platform_calloc((size_t)g_lut_transmittance_bins * 3, sizeof(float));
}

void sky_transmittance_lut_init(void) {
    if (s3_transmittance_lut_valid) return;
    sky_transmittance_lut_ensure();
    if (s3_transmittance_lut == NULL) return;

    for (int i = 0; i < g_lut_transmittance_bins; i++) {
        float zenith_deg = (float)i * g_lut_transmittance_step;
        float zenith_rad = to_rad_float(zenith_deg);

        float dx = sinf(zenith_rad);
        float dy = 0.0f;
        float dz = cosf(zenith_rad);

        float ox = 0.0f, oy = 0.0f, oz = S3_Re + 1.0f;

        float t0, t1;
        if (!s3_rsi(ox, oy, oz, dx, dy, dz, S3_Ra, &t0, &t1) || t1 < 0.0f) {
            s3_transmittance_lut[i * 3 + 0] = 1.0f;
            s3_transmittance_lut[i * 3 + 1] = 1.0f;
            s3_transmittance_lut[i * 3 + 2] = 1.0f;
            continue;
        }

        float t_min = (t0 > 0.0f) ? t0 : 0.0f;
        float t_max = t1;

        float earth_t0, earth_t1;
        if (s3_rsi(ox, oy, oz, dx, dy, dz, S3_Re, &earth_t0, &earth_t1)
            && earth_t0 > 1.0f && earth_t0 < t_max) {
            t_max = earth_t0;
        }

        const int n_samples = 36;
        float seg_len = (t_max - t_min) / (float)n_samples;
        float odR = 0.0f, odM = 0.0f;

        for (int j = 0; j < n_samples; j++) {
            float t = t_min + ((float)j + 0.5f) * seg_len;
            float px = ox + dx * t;
            float py = oy + dy * t;
            float pz = oz + dz * t;
            float h = sqrtf(px * px + py * py + pz * pz) - S3_Re;
            if (h < 0.0f) continue;
            odR += expf_fast_schraudolph(-h / S3_Hr) * seg_len;
            odM += expf_fast_schraudolph(-h / S3_Hm) * seg_len;
        }

        s3_transmittance_lut[i * 3 + 0] = expf_fast_schraudolph(-(S3_bR0 * odR + S3_bMe * odM));
        s3_transmittance_lut[i * 3 + 1] = expf_fast_schraudolph(-(S3_bR1 * odR + S3_bMe * odM));
        s3_transmittance_lut[i * 3 + 2] = expf_fast_schraudolph(-(S3_bR2 * odR + S3_bMe * odM));
    }

    s3_transmittance_lut_valid = 1;
}

static inline void sky_transmittance_lut_lookup(float zenith_deg, float *tR, float *tG, float *tB) {
    if (s3_transmittance_lut == NULL) {
        *tR = *tG = *tB = 1.0f;
        return;
    }
    int idx = (int)(zenith_deg / g_lut_transmittance_step + 0.5f);
    if (idx < 0) idx = 0;
    if (idx >= g_lut_transmittance_bins) idx = g_lut_transmittance_bins - 1;
    *tR = s3_transmittance_lut[idx * 3 + 0];
    *tG = s3_transmittance_lut[idx * 3 + 1];
    *tB = s3_transmittance_lut[idx * 3 + 2];
}

// ------------------------------------------------------------------------------
// Inscatter LUT（2D）
// ------------------------------------------------------------------------------
// 参数空间：view_altitude (-10° ~ 90°) × rel_azimuth (0° ~ 180°)

typedef struct {
    float *data;  // [alt_bin][azi_bin][rgb]
    float cached_sun_x;
    float cached_sun_y;
    float cached_sun_z;
    float cached_sun_alt;
    float cached_sun_azi;
    uint8_t valid;
} SkyInscatterLUT;

static SkyInscatterLUT g_sky_inscatter_lut = {0};

static void sky_inscatter_lut_ensure(void) {
    if (g_sky_inscatter_lut.data != NULL) return;
    g_lut_inscatter_alt_bins = (int)((90.0f - S3_LUT_INSCATTER_ALT_MIN) / g_lut_alt_step) + 1;
    g_lut_inscatter_azi_bins = (int)(180.0f / g_lut_azi_step) + 1;
    size_t n = (size_t)g_lut_inscatter_alt_bins * g_lut_inscatter_azi_bins * 3;
    g_sky_inscatter_lut.data = (float *)platform_calloc(n, sizeof(float));
    g_sky_inscatter_lut.valid = 0;
}

void sky_inscatter_lut_update(
    float sun_x, float sun_y, float sun_z,
    float sun_alt, float sun_azi,
    int32_t sky_model
) {
    sky_inscatter_lut_ensure();

    // 阈值：太阳方向变化 < 0.5° 时复用
    float sun_len_sq = sun_x * sun_x + sun_y * sun_y + sun_z * sun_z;
    float cached_len_sq = g_sky_inscatter_lut.cached_sun_x * g_sky_inscatter_lut.cached_sun_x
                        + g_sky_inscatter_lut.cached_sun_y * g_sky_inscatter_lut.cached_sun_y
                        + g_sky_inscatter_lut.cached_sun_z * g_sky_inscatter_lut.cached_sun_z;
    float dot_sun = sun_x * g_sky_inscatter_lut.cached_sun_x
                  + sun_y * g_sky_inscatter_lut.cached_sun_y
                  + sun_z * g_sky_inscatter_lut.cached_sun_z;
    float cos_diff = 0.0f;
    if (sun_len_sq > 1e-12f && cached_len_sq > 1e-12f) {
        cos_diff = dot_sun / sqrtf(sun_len_sq * cached_len_sq);
    }
    if (cos_diff > 1.0f) cos_diff = 1.0f;
    if (cos_diff < -1.0f) cos_diff = -1.0f;
    float angle_diff_deg = to_deg_float(acosf(cos_diff));

    if (g_sky_inscatter_lut.valid && angle_diff_deg < 0.5f) {
        return;
    }

    g_sky_inscatter_lut.cached_sun_x   = sun_x;
    g_sky_inscatter_lut.cached_sun_y   = sun_y;
    g_sky_inscatter_lut.cached_sun_z   = sun_z;
    g_sky_inscatter_lut.cached_sun_alt = sun_alt;
    g_sky_inscatter_lut.cached_sun_azi = sun_azi;

    float sun_azi_rad = to_rad_float(sun_azi);

    #pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < g_lut_inscatter_alt_bins; i++) {
        float alt_deg = S3_LUT_INSCATTER_ALT_MIN + (float)i * g_lut_alt_step;
        float alt_rad = to_rad_float(alt_deg);

        for (int j = 0; j < g_lut_inscatter_azi_bins; j++) {
            float rel_azi_deg = (float)j * g_lut_azi_step;
            float rel_azi_rad = to_rad_float(rel_azi_deg);

            float dir_azi_rad = sun_azi_rad + rel_azi_rad;
            float dir_x = cosf(alt_rad) * sinf(dir_azi_rad);
            float dir_y = cosf(alt_rad) * cosf(dir_azi_rad);
            float dir_z = sinf(alt_rad);

            float r, g, b;
            calculate_scattered_pixel(dir_x, dir_y, dir_z,
                                      sun_x, sun_y, sun_z,
                                      &r, &g, &b, 0, sky_model);

            size_t idx = ((size_t)i * g_lut_inscatter_azi_bins + j) * 3;
            g_sky_inscatter_lut.data[idx + 0] = r;
            g_sky_inscatter_lut.data[idx + 1] = g;
            g_sky_inscatter_lut.data[idx + 2] = b;
        }
    }

    g_sky_inscatter_lut.valid = 1;
}

void sky_inscatter_lut_lookup(
    float ray_x, float ray_y, float ray_z,
    float sun_x, float sun_y, float sun_z,
    float *out_r, float *out_g, float *out_b
) {
    if (g_sky_inscatter_lut.data == NULL) {
        *out_r = *out_g = *out_b = 0.0f;
        return;
    }

    // 1. 视线高度角
    float dir_len = sqrtf(ray_x * ray_x + ray_y * ray_y + ray_z * ray_z);
    float dir_z_norm = (dir_len > 1e-12f) ? (ray_z / dir_len) : 1.0f;
    if (dir_z_norm > 1.0f) dir_z_norm = 1.0f;
    if (dir_z_norm < -1.0f) dir_z_norm = -1.0f;
    float alt_deg = to_deg_float(asinf(dir_z_norm));

    // 2. 相对方位角（水平面投影夹角）
    float dir_x_norm = (dir_len > 1e-12f) ? (ray_x / dir_len) : 0.0f;
    float dir_y_norm = (dir_len > 1e-12f) ? (ray_y / dir_len) : 0.0f;

    float sun_len = sqrtf(sun_x * sun_x + sun_y * sun_y + sun_z * sun_z);
    float sun_x_norm = (sun_len > 1e-12f) ? (sun_x / sun_len) : 0.0f;
    float sun_y_norm = (sun_len > 1e-12f) ? (sun_y / sun_len) : 0.0f;

    float dir_azi = atan2f(dir_x_norm, dir_y_norm);
    float sun_azi = atan2f(sun_x_norm, sun_y_norm);
    float rel_azi = fabsf(dir_azi - sun_azi);
    if (rel_azi > M_PI) rel_azi = 2.0f * M_PI - rel_azi;
    float rel_azi_deg = to_deg_float(rel_azi);

    // 3. 钳制到 LUT 边界
    float alt_clamped = alt_deg;
    if (alt_clamped < S3_LUT_INSCATTER_ALT_MIN) alt_clamped = S3_LUT_INSCATTER_ALT_MIN;
    if (alt_clamped > 90.0f) alt_clamped = 90.0f;
    if (rel_azi_deg < 0.0f) rel_azi_deg = 0.0f;
    if (rel_azi_deg > 180.0f) rel_azi_deg = 180.0f;

    // 4. 双线性插值
    float alt_f = (alt_clamped - S3_LUT_INSCATTER_ALT_MIN) / g_lut_alt_step;
    float azi_f = rel_azi_deg / g_lut_azi_step;

    int alt_i0 = (int)alt_f;
    int azi_j0 = (int)azi_f;
    if (alt_i0 < 0) alt_i0 = 0;
    if (alt_i0 >= g_lut_inscatter_alt_bins - 1) alt_i0 = g_lut_inscatter_alt_bins - 2;
    if (azi_j0 < 0) azi_j0 = 0;
    if (azi_j0 >= g_lut_inscatter_azi_bins - 1) azi_j0 = g_lut_inscatter_azi_bins - 2;

    int alt_i1 = alt_i0 + 1;
    int azi_j1 = azi_j0 + 1;

    float alt_t = alt_f - (float)alt_i0;
    float azi_t = azi_f - (float)azi_j0;

    size_t idx00 = ((size_t)alt_i0 * g_lut_inscatter_azi_bins + azi_j0) * 3;
    size_t idx01 = ((size_t)alt_i0 * g_lut_inscatter_azi_bins + azi_j1) * 3;
    size_t idx10 = ((size_t)alt_i1 * g_lut_inscatter_azi_bins + azi_j0) * 3;
    size_t idx11 = ((size_t)alt_i1 * g_lut_inscatter_azi_bins + azi_j1) * 3;

    for (int c = 0; c < 3; c++) {
        float v0 = g_sky_inscatter_lut.data[idx00 + c] * (1.0f - azi_t)
                 + g_sky_inscatter_lut.data[idx01 + c] * azi_t;
        float v1 = g_sky_inscatter_lut.data[idx10 + c] * (1.0f - azi_t)
                 + g_sky_inscatter_lut.data[idx11 + c] * azi_t;
        float val = v0 * (1.0f - alt_t) + v1 * alt_t;
        if (c == 0) *out_r = val;
        else if (c == 1) *out_g = val;
        else *out_b = val;
    }
}


#if LL_ENABLE_OCEAN_SKY

// ===============================================================================
// 模型 5：海洋天空（Hillaire LUT 大气 + AgX）—— web-ocean 移植
//
// 常量：#define 常量与 Wo_Tile 在 ll_atmo.h（天景/地景共用）；
//       本段专用的光谱数组 WO_RAY_S / WO_OZO_A 见下（随常量段迁入）。
// 说明：本段只含大气/天空与色调映射；海浪与岛屿地形在地景侧（ll_land.c）。
// ===============================================================================

// ===============================================================================
// 常量
// ===============================================================================

#define WO_PI            (3.14159265358979323846)

// ---- 大气常数（与 web-ocean common.js ATMO_CORE_WGSL 一致）----
#define WO_RG            (6360.0)      // 地球半径 km
#define WO_RT            (6460.0)      // 大气顶半径 km
static const double WO_RAY_S[3] = { 5.802e-3, 13.558e-3, 33.1e-3 };
#define WO_MIE_S         (3.996e-3)
#define WO_MIE_E         (4.40e-3)
static const double WO_OZO_A[3] = { 0.650e-3, 1.881e-3, 0.085e-3 };
#define WO_SUN_SCALE     (14.0)        // 太阳辐照定标（web-ocean sunDir.w）

// LUT 分辨率
#define WO_TRANS_W       (256)
#define WO_TRANS_H       (64)
#define WO_MS_SIZE       (32)
#define WO_SKY_W         (256)
#define WO_SKY_H         (144)

// 夜天光水体环境光提升：夜间「水体上涌 = 水反照率(约 2%) × 夜天光(≈0.0075)」≈ 1.5e-4，
// 任何色调映射下都是 8bit 全黑（真实月夜海面肉眼也近乎全黑，只剩掠射角的天空反射）。
// 「夜海不至漆黑一片」需要把水体/泡沫的环境光按暗视觉等效亮度抬升：
//   kAmb = 1 + WO_NIGHT_AMB_GAIN * night
// 只作用于环境光（hemi / 天光散射）项，不碰直射太阳与天空反射，所以日间/晨昏零影响，
// 夜间浪形仍由坡度与菲涅尔调制（不是一块均匀灰板）。
#define WO_NIGHT_AMB_GAIN (30.0)

// ---- 海况常量 ----
#define WO_SWELL_SPREAD  (48.0)        // cos^2s 方向分布指数
#define WO_HMAX          (2.2)         // 波场最大高程估计（射线步进起点）
#define WO_MARCH_FAR     (900.0)       // 超过该距离直接取平均海平面
#define WO_ISL_DEEP      (70.0)        // 无岛屿时的海底深度 m（原实现 isl_on=0 分支）

// web-ocean 着色常数（main.js writeFrame）
#define WO_UNRES         (0.0024)      // 未解析坡度方差基线
#define WO_SSS_K         (2.6)

// 夜天光标定量（见 ll_core.h 的夜天光段）：天空视图 LUT 只含「散射太阳光」，太阳落到
// 地平线以下就逐像素归零（物理正确，但画面全黑）。真实夜空另有气辉 + 星光 + 黄道光：
// 天顶 ≈ 21.8 mag/arcsec² ≈ 1.5e-4 cd/m²，约为本模型白天晴天顶（≈0.15，模型单位）
// 的 3e-8。直接按真值叠加在任何色调映射下都是 8bit 全黑，故这里按「暗适应后等效
// 亮度」标定：0.15（白天晴天顶）× 3e-8（物理比）× 1.6e6（≈ +20.6 EV 的暗适应增益）
// ≈ 7e-3。该值经 AgX 后落在 8~14/255 的微光区间（天顶偏暗、地平略亮）。
#define WO_NIGHT_RAD    (7.0e-3)
#define WO_FOAM_J_THRESH (0.36 + 0.12 * 1.0)   // 雅可比白帽阈值
#define WO_FOAM_J_GAIN   (2.5)

#define WO_FOAM_N        (256)

// 表面重力波色散
#define WO_GRAV          (9.81)
#define WO_SURF          (7.4e-5)


static Ll_Atmo_Env s_state;

// ===============================================================================
// 大气介质（web-ocean medium()）
// ===============================================================================

typedef struct {
    double ray_s[3];
    double mie_s;
    double ext[3];
} Wo_Medium;

static void wo_medium(double h, Wo_Medium *m) {
    double hh = wo_max(h, 0.0);
    double dR = exp(-hh / 8.0);
    // 气溶胶：常规 1.2km 层 + 浓密海洋边界层
    double dM = exp(-hh / 1.2);
    double dO = wo_max(0.0, 1.0 - fabs(hh - 25.0) / 15.0);
    double haze = s_state.haze;
    for (int32_t c = 0; c < 3; c++) {
        m->ray_s[c] = WO_RAY_S[c] * dR;
        m->ext[c] = m->ray_s[c] + WO_MIE_E * dM * haze + WO_OZO_A[c] * dO;
    }
    m->mie_s = WO_MIE_S * dM * haze;
}

static void wo_ray_sphere(double ox, double oy, double oz,
                          double dx, double dy, double dz, double R,
                          double *t0, double *t1) {
    double l = sqrt(ox * ox + oy * oy + oz * oz);
    double b = ox * dx + oy * dy + oz * dz;
    double c = (l - R) * (l + R);
    double d = b * b - c;
    if (d < 0.0) {
        *t0 = -1.0;
        *t1 = -1.0;
        return;
    }
    double s = sqrt(d);
    *t0 = -b - s;
    *t1 = -b + s;
}

static inline double wo_rho_of(double r) {
    double v = (r - WO_RG) * (r + WO_RG);
    return sqrt(wo_max(v, 0.0));
}

static void wo_trans_rmu_to_uv(double r, double mu, double *u, double *v) {
    double H = sqrt(WO_RT * WO_RT - WO_RG * WO_RG);
    double rho = wo_rho_of(r);
    double disc = r * r * (mu * mu - 1.0) + WO_RT * WO_RT;
    double d = wo_max(0.0, -r * mu + sqrt(wo_max(disc, 0.0)));
    double dmin = WO_RT - r;
    double dmax = rho + H;
    *u = (d - dmin) / (dmax - dmin);
    *v = rho / H;
}

static void wo_trans_uv_to_rmu(double u, double v, double *r, double *mu) {
    double H = sqrt(WO_RT * WO_RT - WO_RG * WO_RG);
    double rho = H * v;
    double rr = sqrt(rho * rho + WO_RG * WO_RG);
    double dmin = WO_RT - rr;
    double dmax = rho + H;
    double d = dmin + u * (dmax - dmin);
    double m = 1.0;
    if (d > 0.0) m = (H * H - rho * rho - d * d) / (2.0 * rr * d);
    *r = rr;
    *mu = wo_clamp(m, -1.0, 1.0);
}

static inline double wo_from_unit_to_sub_uvs(double u, double res) {
    return (u + 0.5 / res) * (res / (res + 1.0));
}
static inline double wo_from_sub_uvs_to_unit(double u, double res) {
    return (u - 0.5 / res) * (res / (res - 1.0));
}

static inline double wo_phase_rayleigh(double c) {
    return 3.0 / (16.0 * WO_PI) * (1.0 + c * c);
}
static inline double wo_phase_mie(double c, double g) {
    double g2 = g * g;
    return 3.0 / (8.0 * WO_PI) * ((1.0 - g2) * (1.0 + c * c)) /
        ((2.0 + g2) * pow(wo_max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}

// 观测点 r 处太阳是否低于几何地平
static inline int32_t wo_sun_below_horizon(double r, double mu) {
    return mu < -wo_rho_of(r) / r;
}

// ---- 纹理中心双线性采样（与 GLSL LINEAR 采样约定一致）----
static void wo_bilinear3(const float *lut, int32_t w, int32_t h, double u, double v, double *out) {
    double x = u * w - 0.5, y = v * h - 0.5;
    double fx0 = floor(x), fy0 = floor(y);
    double fx = x - fx0, fy = y - fy0;
    int32_t x0 = (int32_t)fx0, y0 = (int32_t)fy0;
    int32_t x0c = (int32_t)wo_clamp(x0, 0, w - 1), x1c = (int32_t)wo_clamp(x0 + 1, 0, w - 1);
    int32_t y0c = (int32_t)wo_clamp(y0, 0, h - 1), y1c = (int32_t)wo_clamp(y0 + 1, 0, h - 1);
    int32_t i00 = (y0c * w + x0c) * 3, i10 = (y0c * w + x1c) * 3;
    int32_t i01 = (y1c * w + x0c) * 3, i11 = (y1c * w + x1c) * 3;
    double w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy);
    double w01 = (1 - fx) * fy, w11 = fx * fy;
    for (int32_t c = 0; c < 3; c++) {
        out[c] = (double)lut[i00 + c] * w00 + (double)lut[i10 + c] * w10
               + (double)lut[i01 + c] * w01 + (double)lut[i11 + c] * w11;
    }
}

static void wo_sample_trans_lut(double r, double mu, double *out) {
    if (s_state.trans_lut == NULL) {
        out[0] = 0.0; out[1] = 0.0; out[2] = 0.0;
        return;
    }
    double u = 0.0, v = 0.0;
    wo_trans_rmu_to_uv(r, mu, &u, &v);
    wo_bilinear3(s_state.trans_lut, WO_TRANS_W, WO_TRANS_H,
                 wo_clamp(u, 0.0, 1.0), wo_clamp(v, 0.0, 1.0), out);
}


// ===============================================================================
// 透射率 LUT（web-ocean TRANS_LUT）
// ===============================================================================

static int32_t wo_build_trans_lut(void) {
    const int32_t STEPS = 64;
    float *lut = (float *)platform_calloc((size_t)WO_TRANS_W * WO_TRANS_H * 3, sizeof(float));
    if (lut == NULL) return 0;
    if (s_state.trans_lut != NULL) free(s_state.trans_lut);
    s_state.trans_lut = lut;

    #pragma omp parallel for schedule(static)
    for (int32_t y = 0; y < WO_TRANS_H; y++) {
        for (int32_t x = 0; x < WO_TRANS_W; x++) {
            double u = (x + 0.5) / (double)WO_TRANS_W;
            double v = (y + 0.5) / (double)WO_TRANS_H;
            double r = 0.0, mu = 0.0;
            wo_trans_uv_to_rmu(u, v, &r, &mu);
            double ro[3] = { 0.0, r, 0.0 };
            double rd[3] = { sqrt(wo_max(1.0 - mu * mu, 0.0)), mu, 0.0 };
            double t0 = 0.0, t1 = 0.0;
            wo_ray_sphere(ro[0], ro[1], ro[2], rd[0], rd[1], rd[2], WO_RT, &t0, &t1);
            double t_max = t1;
            double od[3] = { 0.0, 0.0, 0.0 };
            double dt = t_max / STEPS;
            for (int32_t i = 0; i < STEPS; i++) {
                double t = (i + 0.5) * dt;
                double px = ro[0] + rd[0] * t;
                double py = ro[1] + rd[1] * t;
                double pz = ro[2] + rd[2] * t;
                Wo_Medium m;
                wo_medium(sqrt(px * px + py * py + pz * pz) - WO_RG, &m);
                od[0] += m.ext[0] * dt;
                od[1] += m.ext[1] * dt;
                od[2] += m.ext[2] * dt;
            }
            int32_t idx = (y * WO_TRANS_W + x) * 3;
            lut[idx + 0] = (float)exp(-od[0]);
            lut[idx + 1] = (float)exp(-od[1]);
            lut[idx + 2] = (float)exp(-od[2]);
        }
    }
    return 1;
}


// ===============================================================================
// 多重散射 LUT（web-ocean MS_LUT）
// ===============================================================================

static int32_t wo_build_ms_lut(void) {
    const int32_t SQ = 8, STEPS = 20;
    float *lut = (float *)platform_calloc((size_t)WO_MS_SIZE * WO_MS_SIZE * 3, sizeof(float));
    if (lut == NULL) return 0;
    if (s_state.ms_lut != NULL) free(s_state.ms_lut);
    s_state.ms_lut = lut;

    #pragma omp parallel for schedule(static)
    for (int32_t y = 0; y < WO_MS_SIZE; y++) {
        for (int32_t x = 0; x < WO_MS_SIZE; x++) {
            double uvx = wo_from_sub_uvs_to_unit((x + 0.5) / (double)WO_MS_SIZE, WO_MS_SIZE);
            double uvy = wo_from_sub_uvs_to_unit((y + 0.5) / (double)WO_MS_SIZE, WO_MS_SIZE);
            double cos_sun = uvx * 2.0 - 1.0;
            double h = wo_max(uvy * (WO_RT - WO_RG), 0.01);
            double r = WO_RG + h;
            double ro[3] = { 0.0, r, 0.0 };
            double sun[3] = { sqrt(wo_max(1.0 - cos_sun * cos_sun, 0.0)), cos_sun, 0.0 };
            double Lsum[3] = { 0.0, 0.0, 0.0 }, Fsum[3] = { 0.0, 0.0, 0.0 };

            for (int32_t a = 0; a < SQ; a++) {
                for (int32_t b = 0; b < SQ; b++) {
                    double th = acos(1.0 - 2.0 * (b + 0.5) / SQ);
                    double ph = 2.0 * WO_PI * (a + 0.5) / SQ;
                    double rd[3] = {
                        sin(th) * cos(ph), cos(th), sin(th) * sin(ph)
                    };
                    double t_top0 = 0.0, t_top1 = 0.0, t_gr0 = 0.0, t_gr1 = 0.0;
                    wo_ray_sphere(ro[0], ro[1], ro[2], rd[0], rd[1], rd[2], WO_RT, &t_top0, &t_top1);
                    wo_ray_sphere(ro[0], ro[1], ro[2], rd[0], rd[1], rd[2], WO_RG, &t_gr0, &t_gr1);
                    double t_max = t_top1;
                    int32_t hit_g = (t_gr0 > 0.0);
                    if (hit_g) t_max = t_gr0;
                    double dt = t_max / STEPS;
                    double T[3] = { 1.0, 1.0, 1.0 };
                    double L[3] = { 0.0, 0.0, 0.0 };
                    double Fms[3] = { 0.0, 0.0, 0.0 };
                    for (int32_t s = 0; s < STEPS; s++) {
                        double t = (s + 0.5) * dt;
                        double px = ro[0] + rd[0] * t;
                        double py = ro[1] + rd[1] * t;
                        double pz = ro[2] + rd[2] * t;
                        double pr = sqrt(px * px + py * py + pz * pz);
                        Wo_Medium m;
                        wo_medium(pr - WO_RG, &m);
                        double scat[3] = {
                            m.ray_s[0] + m.mie_s, m.ray_s[1] + m.mie_s, m.ray_s[2] + m.mie_s
                        };
                        double Ts[3] = {
                            exp(-m.ext[0] * dt), exp(-m.ext[1] * dt), exp(-m.ext[2] * dt)
                        };
                        double smu = (px * sun[0] + py * sun[1] + pz * sun[2]) / pr;
                        double sunT[3];
                        wo_sample_trans_lut(pr, smu, sunT);
                        if (wo_sun_below_horizon(pr, smu)) {
                            sunT[0] = 0.0; sunT[1] = 0.0; sunT[2] = 0.0;
                        }
                        for (int32_t c = 0; c < 3; c++) {
                            double ext = wo_max(m.ext[c], 1e-9);
                            double S = scat[c] * sunT[c] / (4.0 * WO_PI);
                            L[c] += T[c] * (S - S * Ts[c]) / ext;
                            Fms[c] += T[c] * (scat[c] - scat[c] * Ts[c]) / ext;
                            T[c] *= Ts[c];
                        }
                    }
                    if (hit_g) {
                        double pgx = ro[0] + rd[0] * t_max;
                        double pgy = ro[1] + rd[1] * t_max;
                        double pgz = ro[2] + rd[2] * t_max;
                        double ng = 1.0 / sqrt(pgx * pgx + pgy * pgy + pgz * pgz);
                        double smu = (pgx * sun[0] + pgy * sun[1] + pgz * sun[2]) * ng;
                        double transTmp[3];
                        wo_sample_trans_lut(WO_RG, smu, transTmp);
                        double g_wgt = wo_max(smu, 0.0) * 0.06 / WO_PI;
                        for (int32_t c = 0; c < 3; c++) L[c] += T[c] * transTmp[c] * g_wgt;
                    }
                    for (int32_t c = 0; c < 3; c++) {
                        Lsum[c] += L[c];
                        Fsum[c] += Fms[c];
                    }
                }
            }

            double inv_n = 1.0 / (SQ * SQ);
            int32_t idx = (y * WO_MS_SIZE + x) * 3;
            for (int32_t c = 0; c < 3; c++) {
                double L2 = Lsum[c] * inv_n;
                double fms = Fsum[c] * inv_n;
                lut[idx + c] = (float)(L2 / (1.0 - fms));
            }
        }
    }
    return 1;
}


// ===============================================================================
// 天空视图 LUT（web-ocean SKYVIEW_LUT，太阳变化时重算）
// ===============================================================================

static int32_t wo_build_sky_lut(void) {
    const int32_t STEPS = 48;
    if (s_state.trans_lut == NULL || s_state.ms_lut == NULL) return 0;

    float *lut = (float *)platform_calloc((size_t)WO_SKY_W * WO_SKY_H * 3, sizeof(float));
    if (lut == NULL) return 0;
    if (s_state.sky_lut != NULL) free(s_state.sky_lut);
    s_state.sky_lut = lut;

    const double smu = s_state.sun_dir[1];
    const double sun[3] = { sqrt(wo_max(1.0 - smu * smu, 0.0)), smu, 0.0 };
    const double r = WO_RG + (double)s_state.cam_y / 1000.0;
    const double v_horizon = wo_rho_of(r);
    const double cos_beta = v_horizon / r;
    const double beta = acos(wo_clamp(cos_beta, -1.0, 1.0));
    const double zha = WO_PI - beta;

    #pragma omp parallel for schedule(static)
    for (int32_t y = 0; y < WO_SKY_H; y++) {
        for (int32_t x = 0; x < WO_SKY_W; x++) {
            double uvx = wo_from_sub_uvs_to_unit((x + 0.5) / (double)WO_SKY_W, WO_SKY_W);
            double uvy = wo_from_sub_uvs_to_unit((y + 0.5) / (double)WO_SKY_H, WO_SKY_H);
            double vza;
            if (uvy < 0.5) {
                double coord = 2.0 * uvy;
                coord = 1.0 - coord;
                coord *= coord;
                coord = 1.0 - coord;
                vza = zha * coord;
            }
            else {
                double coord = uvy * 2.0 - 1.0;
                coord *= coord;
                vza = zha + beta * coord;
            }
            double vzc = cos(vza), vzs = sin(vza);
            double cx = uvx * uvx;
            double lvc = -(cx * 2.0 - 1.0);
            double lvs = sqrt(wo_max(1.0 - lvc * lvc, 0.0));
            double rd[3] = { vzs * lvc, vzc, vzs * lvs };
            double ro[3] = { 0.0, r, 0.0 };
            double t_top0 = 0.0, t_top1 = 0.0, t_gr0 = 0.0, t_gr1 = 0.0;
            wo_ray_sphere(ro[0], ro[1], ro[2], rd[0], rd[1], rd[2], WO_RT, &t_top0, &t_top1);
            wo_ray_sphere(ro[0], ro[1], ro[2], rd[0], rd[1], rd[2], WO_RG, &t_gr0, &t_gr1);
            double t_max = t_top1;
            if (t_gr0 > 0.0) t_max = t_gr0;
            double cos_t = rd[0] * sun[0] + rd[1] * sun[1] + rd[2] * sun[2];
            double pR = wo_phase_rayleigh(cos_t);
            double pM = wo_phase_mie(cos_t, 0.84);
            double L[3] = { 0.0, 0.0, 0.0 };
            double T[3] = { 1.0, 1.0, 1.0 };
            double t_prev = 0.0;
            for (int32_t i = 0; i < STEPS; i++) {
                double fa = (i + 1.0) / STEPS;
                double tn = t_max * fa * fa;
                double dt = tn - t_prev;
                double t = t_prev + dt * 0.3;
                t_prev = tn;
                double px = ro[0] + rd[0] * t;
                double py = ro[1] + rd[1] * t;
                double pz = ro[2] + rd[2] * t;
                double pr = sqrt(px * px + py * py + pz * pz);
                double h = pr - WO_RG;
                Wo_Medium m;
                wo_medium(h, &m);
                double pmu = (px * sun[0] + py * sun[1] + pz * sun[2]) / pr;
                double sunT[3];
                wo_sample_trans_lut(pr, pmu, sunT);
                if (wo_sun_below_horizon(pr, pmu)) {
                    sunT[0] = 0.0; sunT[1] = 0.0; sunT[2] = 0.0;
                }
                double msu = wo_from_unit_to_sub_uvs(pmu * 0.5 + 0.5, WO_MS_SIZE);
                double msv = wo_from_unit_to_sub_uvs(wo_clamp(h / (WO_RT - WO_RG), 0.0, 1.0), WO_MS_SIZE);
                double ms[3];
                wo_bilinear3(s_state.ms_lut, WO_MS_SIZE, WO_MS_SIZE, msu, msv, ms);
                double Ts[3] = {
                    exp(-m.ext[0] * dt), exp(-m.ext[1] * dt), exp(-m.ext[2] * dt)
                };
                for (int32_t c = 0; c < 3; c++) {
                    double ext = wo_max(m.ext[c], 1e-9);
                    double S = sunT[c] * (m.ray_s[c] * pR + m.mie_s * pM)
                             + ms[c] * (m.ray_s[c] + m.mie_s);
                    L[c] += T[c] * (S - S * Ts[c]) / ext;
                    T[c] *= Ts[c];
                }
            }
            int32_t idx = (y * WO_SKY_W + x) * 3;
            lut[idx + 0] = (float)L[0];
            lut[idx + 1] = (float)L[1];
            lut[idx + 2] = (float)L[2];
        }
    }
    return 1;
}

// ---- 天空视图 LUT 查询（web-ocean skyViewUV / skyAtmo）----
// 阶段2：cos_beta / beta / zha 只依赖观察高度（r = RG + cam_y），原实现每次查询都要
// 重算一遍 acos + sqrt（每次查询 38ns 里占相当一部分，而每像素要查 2 次）；
// 现由 wo_sky_view_uv_params() 在 prepare 里算好，逐像素只读。
static double s_uv_cos_beta = 1.0, s_uv_beta = 0.0, s_uv_zha = WO_PI;

static void wo_sky_view_uv_params(void) {
    double r = WO_RG + (double)s_state.cam_y / 1000.0;
    s_uv_cos_beta = wo_rho_of(r) / r;
    s_uv_beta = acos(wo_clamp(s_uv_cos_beta, -1.0, 1.0));
    s_uv_zha = WO_PI - s_uv_beta;
}

// 快速 acos（性能专项 A5）：sqrt(1-x)·P(x)（P 为 [0,1] 上的 7 次 minimax 多项式，
// x<0 用 acos(x)=π−acos(−x) 折叠）。实测全区间最大绝对误差 2.2e-8 rad，已在 float
// 精度以内。wo_sky_view_uv 每次调用一次 acos（海面每像素 3 次、海洋天空每像素 1 次），
// 库 acos 是 double 的 fdlibm 路径（含范围归约与多分支），是这两条路径的固定大头。
static inline double wo_acos_poly(double x) {
    double s = sqrt(1.0 - x);
    double p = -0.0012624911;
    p = p * x + 0.0066700901;
    p = p * x - 0.0170881256;
    p = p * x + 0.0308918810;
    p = p * x - 0.0501743046;
    p = p * x + 0.0889789874;
    p = p * x - 0.2145988016;
    p = p * x + 1.5707963050;
    return s * p;
}
static inline double wo_fast_acos(double x) {
    if (x >= 1.0) return 0.0;
    if (x <= -1.0) return WO_PI;
    if (x < 0.0) return WO_PI - wo_acos_poly(-x);
    return wo_acos_poly(x);
}

static void wo_sky_view_uv(double dx, double dy, double dz, double *u, double *v) {
    const double cos_beta = s_uv_cos_beta;
    const double beta = s_uv_beta;
    const double zha = s_uv_zha;
    double vzc = wo_clamp(dy, -1.0, 1.0);
    double uv_y;
    if (vzc >= -cos_beta) {
        double coord = wo_fast_acos(vzc) / zha;
        coord = 1.0 - coord;
        coord = sqrt(wo_max(coord, 0.0));
        coord = 1.0 - coord;
        uv_y = coord * 0.5;
    }
    else {
        double coord = (wo_fast_acos(vzc) - zha) / beta;
        coord = sqrt(wo_max(coord, 0.0));
        uv_y = coord * 0.5 + 0.5;
    }
    double dl = sqrt(dx * dx + dz * dz);
    const double *s = s_state.sun_dir;
    double sl = sqrt(s[0] * s[0] + s[2] * s[2]);
    double lvc = 1.0;
    if (dl > 1e-6 && sl > 1e-6) lvc = wo_clamp((dx * s[0] + dz * s[2]) / (dl * sl), -1.0, 1.0);
    double uv_x = sqrt(wo_max(-lvc * 0.5 + 0.5, 0.0));
    *u = wo_from_unit_to_sub_uvs(uv_x, WO_SKY_W);
    *v = wo_from_unit_to_sub_uvs(uv_y, WO_SKY_H);
}

static void wo_sky_atmo(double dx, double dy, double dz, double *out) {
    if (s_state.sky_lut == NULL) {
        out[0] = 0.0; out[1] = 0.0; out[2] = 0.0;
        return;
    }
    double u = 0.0, v = 0.0;
    wo_sky_view_uv(dx, dy, dz, &u, &v);
    wo_bilinear3(s_state.sky_lut, WO_SKY_W, WO_SKY_H,
                 wo_clamp(u, 0.0, 1.0), wo_clamp(v, 0.0, 1.0), out);
    out[0] *= WO_SUN_SCALE;
    out[1] *= WO_SUN_SCALE;
    out[2] *= WO_SUN_SCALE;

    // 夜天光（无月：气辉 + 积分星光 + 黄道光，见 ll_core.h）。在这里叠加的好处是
    // **一处生效、全局一致**：海洋天空像素、海面天空反射、水体/泡沫的环境光（sky_up/hemi）、
    // 大气透视的地平色都从同一份辐亮度取值，夜间不会出现「天空有微光但海面仍全黑」。
    double nw[3];
    linglong_night_sky_eval(&s_state.night, dx, dy, dz, nw);
    out[0] += nw[0] * WO_NIGHT_RAD;
    out[1] += nw[1] * WO_NIGHT_RAD;
    out[2] += nw[2] * WO_NIGHT_RAD;
}


// ===============================================================================
// AgX 色调映射（web-ocean COMPOSITE，去除 bloom/暗角/抖动）
// ===============================================================================

// ---- 快速超越函数（阶段2）----
// AgX 原本每像素调 3 次 log2 + 3 次 pow（实测 58ns/次调用，占整幅约 8%）。
// 这里用「拆阶码 + 多项式」的常用做法，精度足以覆盖 8bit 量化：
//   wo_fast_log2: 相对误差 < 1.5e-6（log2 单位，6 次多项式）
//   wo_fast_exp2: 相对误差 < 2.5e-7（5 次多项式 + 阶码拼接，指数部分精确）
// 两者均为确定性无表实现（不引入 LUT 缓存行开销），且无参数变大时的误差放大
// （exp2 的整数部分由位拼接给出，多项式只在 [-0.5,0.5] 上作用）。

static inline double wo_fast_log2(double x) {
    union { double d; uint64_t u; } v;
    v.d = x;
    int32_t e = (int32_t)((v.u >> 52) & 0x7ffu) - 1023;
    v.u = (v.u & 0x000fffffffffffffull) | 0x3ff0000000000000ull;   // m ∈ [1,2)
    double m = v.d;
    if (m > 1.4142135623730951) { m *= 0.5; e += 1; }              // m ∈ [0.7071,1.4142)
    double u = m - 1.0;                                           // |u| ≤ 0.4143
    double p = 0.17001604029869127;
    p = p * u - 0.26626508770316887;
    p = p * u + 0.29510991069280823;
    p = p * u - 0.35965643173979306;
    p = p * u + 0.48067613580330931;
    p = p * u - 0.72135813570393226;
    p = p * u + 1.4426960473682768;
    return (double)e + u * p;
}

static inline double wo_fast_exp2(double x) {
    double t = floor(x + 0.5);          // 最近整数（多项式区间取 [-0.5,0.5]）
    double f = x - t;
    double p = 0.00015465314751714857;
    p = p * f + 0.0013395282274223199;
    p = p * f + 0.0096180399388676365;
    p = p * f + 0.05550340675121699;
    p = p * f + 0.24022651101359899;
    p = p * f + 0.69314720006502339;
    p = p * f + 0.99999999997183853;    // 2^f，相对误差 < 7e-9
    int32_t n = (int32_t)t;
    if (n > 1023) return 1e300;         // 溢出不返回 inf，避免下游 inf-inf 产 NaN
    if (n < -1022) return 0.0;          // 2^-1022 以下对 8bit 输出等价 0
    union { double d; uint64_t u; } v;
    v.u = (uint64_t)(n + 1023) << 52;
    return p * v.d;
}

double wo_fast_exp(double x) { return wo_fast_exp2(x * 1.4426950408889634); }

// x^1.06（AgX look 的幂项）；x ≤ 0 时返回 0（与原 pow(max(x,0),1.06) 一致）
static inline double wo_fast_pow106(double x) {
    if (x <= 0.0) return 0.0;
    if (x < 1e-300) return 0.0;         // 下溢（pow 的结果早已小于 double 最小正数）
    return wo_fast_exp2(1.06 * wo_fast_log2(x));
}

static inline double wo_agx_contrast(double x) {
    double x2 = x * x;
    double x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x
         + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

void wo_agx_tonemap(double r, double g, double b, double *out) {
    // 曝光（web-ocean 默认 1.35）
    double c0 = r * 1.35, c1 = g * 1.35, c2 = b * 1.35;
    // 白平衡（compData[6] = -0.19）
    c0 *= 0.81;
    c2 *= 1.19;
    // 胶片型高光去饱和：极亮耀斑与太阳趋向白色
    double lum = 0.2126 * c0 + 0.7152 * c1 + 0.0722 * c2;
    double ds = wo_smoothstep(0.7, 6.0, lum) * 0.55;
    c0 = wo_mix(c0, lum, ds);
    c1 = wo_mix(c1, lum, ds);
    c2 = wo_mix(c2, lum, ds);
    // AgX 编码（注意：WGSL/GLSL mat 为列主序，此处按 m*v 的实际作用转写）
    const double min_ev = -12.47393, max_ev = 4.026069;
    double x0 = wo_max(c0, 1e-10), x1 = wo_max(c1, 1e-10), x2 = wo_max(c2, 1e-10);
    double y0 = 0.842479062253094 * x0 + 0.0784335999999992 * x1 + 0.0792237451477643 * x2;
    double y1 = 0.0423282422610123 * x0 + 0.878468636469772 * x1 + 0.0791661274605434 * x2;
    double y2 = 0.0423756549057051 * x0 + 0.0784336 * x1 + 0.879142973793104 * x2;
    y0 = wo_clamp(wo_fast_log2(y0), min_ev, max_ev);
    y1 = wo_clamp(wo_fast_log2(y1), min_ev, max_ev);
    y2 = wo_clamp(wo_fast_log2(y2), min_ev, max_ev);
    y0 = (y0 - min_ev) / (max_ev - min_ev);
    y1 = (y1 - min_ev) / (max_ev - min_ev);
    y2 = (y2 - min_ev) / (max_ev - min_ev);
    y0 = wo_agx_contrast(y0);
    y1 = wo_agx_contrast(y1);
    y2 = wo_agx_contrast(y2);
    // look：sat=1.05，power=1.06
    double l = 0.2126 * y0 + 0.7152 * y1 + 0.0722 * y2;
    double o0 = l + 1.05 * (wo_fast_pow106(y0) - l);
    double o1 = l + 1.05 * (wo_fast_pow106(y1) - l);
    double o2 = l + 1.05 * (wo_fast_pow106(y2) - l);
    // AgX 解码（Eotf，列主序转写）
    double e0 = 1.19687900512017 * o0 - 0.0980208811401368 * o1 - 0.0990297440797205 * o2;
    double e1 = -0.0528968517574562 * o0 + 1.15190312990417 * o1 - 0.0989611768448433 * o2;
    double e2 = -0.0529716355144438 * o0 - 0.0980434501171241 * o1 + 1.15107367264116 * o2;
    out[0] = wo_clamp(e0, 0.0, 1.0);
    out[1] = wo_clamp(e1, 0.0, 1.0);
    out[2] = wo_clamp(e2, 0.0, 1.0);
}


// ===============================================================================
// 海洋天空（散射模型 5，逐像素入口）
// ray_x/y/z 为页面地平坐标系（z 轴向上）向量，输出 0..1（已色调映射）
// ===============================================================================

void linglong_ocean_sky_pixel(float ray_x, float ray_y, float ray_z,
                               float *red, float *green, float *blue) {
    *red = 0.0f; *green = 0.0f; *blue = 0.0f;
    if (s_state.sky_lut == NULL) return;
    double rx = ray_x, ry = ray_y, rz = ray_z;
    double rl = sqrt(rx * rx + ry * ry + rz * rz);
    if (rl < 1e-10) return;
    // 换算到海洋系（x东, y上, z北）并按 skyRadiance 约束仰角
    double dx = rx / rl, dy = rz / rl, dz = ry / rl;
    if (dy < 0.0005) dy = 0.0005;
    double inl = 1.0 / sqrt(dx * dx + dy * dy + dz * dz);
    dx *= inl; dy *= inl; dz *= inl;
    double c[3];
    wo_sky_atmo(dx, dy, dz, c);
    double o[3];
    wo_agx_tonemap(c[0], c[1], c[2], o);
    *red = (float)o[0];
    *green = (float)o[1];
    *blue = (float)o[2];
}


// ===============================================================================
// 模型 5 的对外接口（地景侧只读访问 + 每帧准备）
// ===============================================================================

const Ll_Atmo_Env *ll_atmo_env(void) { return &s_state; }

void ll_atmo_sky_radiance(double dx, double dy, double dz, double out[3]) {
    wo_sky_atmo(dx, dy, dz, out);
}

void ll_atmo_night_eval(double dx, double dy, double dz, double out[3]) {
    linglong_night_sky_eval(&s_state.night, dx, dy, dz, out);
}

void ll_atmo_reset_dt(void) { s_state.last_now = -1.0; }

// 三张大气 LUT 作废（参数变化时调用；下次 prepare 按 NULL 重建）
void ll_atmo_invalidate_luts(void) {
    if (s_state.sky_lut != NULL) { free(s_state.sky_lut); s_state.sky_lut = NULL; }
    if (s_state.ms_lut != NULL) { free(s_state.ms_lut); s_state.ms_lut = NULL; }
    if (s_state.trans_lut != NULL) { free(s_state.trans_lut); s_state.trans_lut = NULL; }
    s_state.have_sun = 0;
}

void ll_atmo_free_ocean(void) {
    if (s_state.trans_lut != NULL) { free(s_state.trans_lut); s_state.trans_lut = NULL; }
    if (s_state.ms_lut != NULL) { free(s_state.ms_lut); s_state.ms_lut = NULL; }
    if (s_state.sky_lut != NULL) { free(s_state.sky_lut); s_state.sky_lut = NULL; }
    memset(&s_state, 0, sizeof(s_state));
}

// 每帧准备（原 linglong_ocean_prepare 的大气/天空半边，语句顺序逐条保留）
//   cam_y ：原 s_cfg.cam_y（由地景侧的 set_observer/configure 维护，含首帧写 5.0 的既有行为）
//   obs_y ：原 s_obs[1]（double，未经 float 截断）
//   haze  ：原 s_cfg.haze
void ll_atmo_prepare_ocean(float sun_alt, float sun_azi, float view_f, float sky_radius,
                           int32_t projection, float cam_y, double obs_y, double haze) {
    // 原 linglong_ocean_configure() 的「首次配置」分支（释放 LUT + 清 have_sun + UV 常量）
    s_state.cam_y = cam_y;
    s_state.haze  = haze;
    s_state.obs_y = obs_y;
    if (!s_state.cfg_init) {
        s_state.cfg_init = 1;
        if (s_state.sky_lut != NULL) { free(s_state.sky_lut); s_state.sky_lut = NULL; }
        if (s_state.ms_lut != NULL) { free(s_state.ms_lut); s_state.ms_lut = NULL; }
        if (s_state.trans_lut != NULL) { free(s_state.trans_lut); s_state.trans_lut = NULL; }
        s_state.have_sun = 0;
        wo_sky_view_uv_params();
    }

    double now = (double)get_timestamp_in_ms();
    if (s_state.last_now > 0.0) {
        double dt = (now - s_state.last_now) / 1000.0;
        if (dt < 0.0) dt = 0.0;
        if (dt > 0.1) dt = 0.1;
        s_state.app_time += dt;
    }
    s_state.last_now = now;

    // 每像素角尺寸（鱼眼：r = f·2R/π·θ；透视：θ ≈ r/(f·R)）
    double f = (view_f > 1e-3f) ? (double)view_f : 1e-3;
    double R = (sky_radius > 1e-3f) ? (double)sky_radius : 1e-3;
    s_state.pix_ang = (projection == 0) ? (WO_PI / (2.0 * f * R)) : (1.0 / (f * R));

    // 太阳方向（海洋系 y 上）
    double e = (double)sun_alt * WO_PI / 180.0;
    double a = (double)sun_azi * WO_PI / 180.0;
    s_state.sun_dir[0] = cos(e) * sin(a);
    s_state.sun_dir[1] = sin(e);
    s_state.sun_dir[2] = cos(e) * cos(a);

    // 夜天光：仰角表（只依赖太阳方向）+ 水体环境光提升用的可见度，每帧算一次
    linglong_night_sky_init(&s_state.night, s_state.sun_dir[0], s_state.sun_dir[1], s_state.sun_dir[2]);
    s_state.night_vis = linglong_night_visibility(s_state.sun_dir[1]);

    double d_alt = s_state.have_sun ? fabs((double)sun_alt - s_state.sun_alt) : 1e9;

    if (s_state.trans_lut == NULL) {
        wo_build_trans_lut();
        wo_build_ms_lut();
    }
    // 阈值 0.25°（与原实现一致）：太阳高度角变化超过该量才重建天空视图 LUT。
    // 注：天空视图 LUT 只依赖太阳高度角（构建时太阳被旋转到 x-y 平面，方位角信息
    // 全部落在 wo_sky_view_uv 的横向坐标里），**与太阳方位角无关**（实测：仅改方位角
    // 160°，LUT 逐元素差异 0/110592）。原实现还拿 dAzi>0.25 做触发条件，等于把重建
    // 频率提高到 ~2.5 倍（实测太阳速率中位 0.0024°/s 高度 + 0.0035°/s 方位，重建间隔
    // 42s → 104s），每次都是 100ms 级卡顿，故此处只看高度角。
    //
    // 观察高度（漫游）：LUT 依赖 r = RG + obs_y/1000，而漫游时高度是连续量，不能靠
    // “参数变了”触发。取相对阈值 Δy > max(25 m, 0.5%·y)：低空缓慢升降时几乎不重建，
    // 高空巡航时阈值自动放大；水平移动对天空零影响（无限平面大气无视差）。
    double d_cam = s_state.have_sun ? fabs(s_state.obs_y - s_state.sky_cam_y) : 1e9;
    const double cam_eps = wo_max(25.0, 0.005 * s_state.obs_y);
    if (s_state.sky_lut == NULL || d_alt > 0.25 || d_cam > cam_eps) {
        if (wo_build_sky_lut()) {
            s_state.sun_alt = (double)sun_alt;
            s_state.sky_cam_y = s_state.obs_y;
            s_state.have_sun = 1;
            wo_sky_view_uv_params();   // 天空视图 UV 的帧常量（只依赖观察高度）
        }
    }

    // 每帧常量：天顶辐亮度 / 半球平均辐亮度 / 太阳辐照。
    // 这些量只随太阳与观察高度变化，原本在 wo_ocean_pixel 里每像素重算一遍
    // （5 次天空视图 LUT 查询 + 1 次透射率查询，实测占整幅耗时 15%）。
    // 计算顺序与逐像素版本逐一对应，保证结果逐位相同。
    if (s_state.sky_lut != NULL && s_state.trans_lut != NULL) {
        double t[3];
        wo_sky_atmo(0.0, 1.0, 0.0, t);
        s_state.sky_up[0] = t[0];
        s_state.sky_up[1] = t[1];
        s_state.sky_up[2] = t[2];
        s_state.hemi[0] = t[0] * 0.4;
        s_state.hemi[1] = t[1] * 0.4;
        s_state.hemi[2] = t[2] * 0.4;
        static const double OB[4][3] = {
            { 0.94, 0.34, 0.0 }, { -0.94, 0.34, 0.0 }, { 0.0, 0.34, 0.94 }, { 0.0, 0.34, -0.94 }
        };
        for (int32_t i = 0; i < 4; i++) {
            wo_sky_atmo(OB[i][0], OB[i][1], OB[i][2], t);
            s_state.hemi[0] += t[0] * 0.15;
            s_state.hemi[1] += t[1] * 0.15;
            s_state.hemi[2] += t[2] * 0.15;
        }
        wo_sample_trans_lut(WO_RG + s_state.obs_y / 1000.0, s_state.sun_dir[1], t);
        s_state.sun_e[0] = t[0] * WO_SUN_SCALE;
        s_state.sun_e[1] = t[1] * WO_SUN_SCALE;
        s_state.sun_e[2] = t[2] * WO_SUN_SCALE;
    }
}

#else  // !LL_ENABLE_OCEAN_SKY

// 内存紧缺平台（M5Stack 等）：模型 5 未编入。天空模型 5 在 ll_scene 里退化到二次散射，
// 地景侧也不会调用下面这些接口（ll_land.c 的降级分支同样不编译海洋实现）。
const Ll_Atmo_Env *ll_atmo_env(void) { static Ll_Atmo_Env e; return &e; }
void ll_atmo_sky_radiance(double dx, double dy, double dz, double out[3]) {
    (void)dx; (void)dy; (void)dz; out[0] = out[1] = out[2] = 0.0;
}
void ll_atmo_night_eval(double dx, double dy, double dz, double out[3]) {
    (void)dx; (void)dy; (void)dz; out[0] = out[1] = out[2] = 0.0;
}
void ll_atmo_prepare_ocean(float sun_alt, float sun_azi, float view_f, float sky_radius,
                           int32_t projection, float cam_y, double obs_y, double haze) {
    (void)sun_alt; (void)sun_azi; (void)view_f; (void)sky_radius;
    (void)projection; (void)cam_y; (void)obs_y; (void)haze;
}
void linglong_ocean_sky_pixel(float ray_x, float ray_y, float ray_z,
                              float *red, float *green, float *blue) {
    (void)ray_x; (void)ray_y; (void)ray_z;
    *red = *green = *blue = 0.0f;
}
void wo_agx_tonemap(double r, double g, double b, double *out) {
    out[0] = r; out[1] = g; out[2] = b;
}
void ll_atmo_reset_dt(void) {}
void ll_atmo_invalidate_luts(void) {}
void ll_atmo_free_ocean(void) {}

#endif  // LL_ENABLE_OCEAN_SKY
// ===============================================================================
// 模型 1~3 的 LUT 控制（linglong_init 同步步长；linglong_free 释放）
// ===============================================================================

// 由 linglong_init（Linglong_Config）同步 LUT 步长；非正值回落 0.5°（原 celestial.c 同式）
void ll_atmo_set_lut_steps(float alt_step, float azi_step, float transmittance_step) {
    g_lut_alt_step = (alt_step > 0.0f) ? alt_step : 0.5f;
    g_lut_azi_step = (azi_step > 0.0f) ? azi_step : 0.5f;
    g_lut_transmittance_step = (transmittance_step > 0.0f) ? transmittance_step : 0.5f;
}

int32_t sky_inscatter_lut_valid(void) {
    return g_sky_inscatter_lut.valid ? 1 : 0;
}

// 释放模型 1~3 的 LUT（逐位等价于原 linglong_free 中的释放段）
void ll_atmo_free(void) {
    if (g_sky_inscatter_lut.data != NULL) {
        free(g_sky_inscatter_lut.data);
        g_sky_inscatter_lut.data = NULL;
        g_sky_inscatter_lut.valid = 0;
    }
    if (s3_transmittance_lut != NULL) {
        free(s3_transmittance_lut);
        s3_transmittance_lut = NULL;
        s3_transmittance_lut_valid = 0;
    }
}


// ===============================================================================
// 摄影光学：星芒（屏幕空间后处理；太阳十字星芒）
// 逐字迁自 celestial.c 的 star_burst_filter（滤波器段）
// ===============================================================================

// ===============================================================================
// 滤波器
// ===============================================================================

void star_burst_filter(Nano_GFX *gfx, float sun_screen_x, float sun_screen_y) {
    uint32_t width = gfx->width;
    uint32_t height = gfx->height;

    // 亮度阈值
    float threshold = 0.9;

    float cx = sun_screen_x;
    float cy = sun_screen_y;
    int32_t ix = (int32_t)(floorf(cx));
    int32_t iy = (int32_t)(floorf(cy));
    if (ix < 0 || ix >= width || iy < 0 || iy >= height) return;

    // 1. 读取原图中该像素的亮度
    uint8_t r8 = 0;
    uint8_t g8 = 0;
    uint8_t b8 = 0;
    gfx_get_pixel(gfx, ix, iy, &r8, &g8, &b8);
    float r = r8 / 255.f;
    float g = g8 / 255.f;
    float b = b8 / 255.f;
    float lum = get_luminance(r, g, b);

    if (lum <= threshold) return; // 不够亮，不绘制星芒

    // 2. 计算星芒颜色和强度
    float factor = MIN(1.0f, (lum - threshold) * 5.0f);
    float sr = r * factor * 255.0f;
    float sg = g * factor * 255.0f;
    float sb = b * factor * 255.0f;

    // 3. 绘制星芒（沿4个方向双向延伸）
    int32_t blurLength = LINGLONG_STAR_BURST_RADIUS;
    float decay = LINGLONG_STAR_BURST_DECAY;

    for (int32_t k = 0; k < 4; k++) {
        float dx = 0.0f;
        float dy = 0.0f;

        switch (k) {
            case 0: dx = 1.0f; dy = 0.0f; break;
            case 1: dx = 0.0f; dy = 1.0f; break;
            case 2: dx = 1.0f; dy = 1.0f; break;
            case 3: dx = 1.0f; dy = -1.0f; break;
            default: break;
        }

        float len = sqrtf(dx*dx + dy*dy);
        float ndx = dx / len;
        float ndy = dy / len;

        for (int32_t d = 1; d <= blurLength; d++) {
            float alpha = powf(decay, (float)d);
            if (alpha < 0.01f) break;

            // 正向
            int32_t px = (int32_t)floorf(cx + ndx * d);
            int32_t py = (int32_t)floorf(cy + ndy * d);
            if (px >= 0 && px < width && py >= 0 && py < height) {
                gfx_add_pixel(gfx, px, py, (uint8_t)(sr * alpha), (uint8_t)(sg * alpha), (uint8_t)(sb * alpha));
            }

            // 反向
            px = (int32_t)floorf(cx - ndx * d);
            py = (int32_t)floorf(cy - ndy * d);
            if (px >= 0 && px < width && py >= 0 && py < height) {
                gfx_add_pixel(gfx, px, py, (uint8_t)(sr * alpha), (uint8_t)(sg * alpha), (uint8_t)(sb * alpha));
            }
        }
    }
}
