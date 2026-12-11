// ===============================================================================
// ll_astro —— 天文要素绘制（日月星、行星、赤道/黄道/地平坐标网格）
// 依赖：ll_core（投影）、ephemeris（历表）、graphics（帧缓冲）。
// ===============================================================================
#ifndef __NANO_LL_ASTRO_H__
#define __NANO_LL_ASTRO_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

#include "graphics.h"
#include "ll_core.h"



// 星表
#if LINGLONG_ENABLE_DYNAMIC_LANDSCAPE
    #define STARS_NUM (89)
#else
    #define STARS_NUM (40)
#endif

extern const float   PLANET_RADIUS[9];
extern const uint8_t PLANET_COLOR_R[9];
extern const uint8_t PLANET_COLOR_G[9];
extern const uint8_t PLANET_COLOR_B[9];
extern const wchar_t PLANET_NAME[9][10];
extern const float   STARS[STARS_NUM][7];
extern const wchar_t STAR_NAME[STARS_NUM][10];

// 从星等转换为相对亮度（归一化到 [0,1]，mag=0 → 1.0，mag=6 → ~0.01）
// 增加一个衰减系数（平均蓝天亮度），以便白天能够掩盖亮星
float magnitude_to_relative_luminance(float mag);
float get_luminance(float r, float g, float b);

void render_sun(Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float sun_proj_x, float sun_proj_y, float sun_altitude_deg
);

void render_moon(Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    int32_t year, int32_t month, int32_t day, int32_t hour, int32_t minute, int32_t second,
    double timezone, double longitude, double latitude
);

void draw_star(Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float sx, float sy, float magnitude, float radius, uint8_t red, uint8_t green, uint8_t blue
);

void draw_celestial_circle(
    Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    int32_t is_meridian, float ra_hours, float dec_deg,
    int32_t line_weight, uint8_t colorR, uint8_t colorG, uint8_t colorB,
    int32_t year, int32_t month, int32_t day, int32_t hour, int32_t minute, int32_t second,
    double timezone, double longitude, double latitude
);

void draw_ecliptic_circle(
    Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    int32_t line_weight, uint8_t colorR, uint8_t colorG, uint8_t colorB,
    int32_t year, int32_t month, int32_t day, int32_t hour, int32_t minute, int32_t second,
    double timezone, double longitude, double latitude
);

void draw_horizontal_altitude_circle(
    Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    float altitude_deg,
    int32_t line_weight, uint8_t colorR, uint8_t colorG, uint8_t colorB
);

void draw_horizontal_azimuth_circle(
    Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    float azimuth_deg,
    int32_t line_weight, uint8_t colorR, uint8_t colorG, uint8_t colorB
);

#ifdef __cplusplus
}
#endif

#endif // __NANO_LL_ASTRO_H__
