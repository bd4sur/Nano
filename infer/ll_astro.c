// ===============================================================================
// ll_astro —— 天文要素绘制（日月星、行星、赤道/黄道/地平坐标网格）
// 实现逐字迁自 celestial.c；依赖 ll_core（投影）、ephemeris（历表）、graphics（帧缓冲）。
// ===============================================================================
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "platform.h"
#include "graphics.h"
#include "ll_core.h"
#include "ll_astro.h"
#include "ephemeris.h"

// 行星相关常量（用于渲染）
//                                        -     1Mer  2Ven  3Ear  4Mars 5Jup  6Sat  7Ura  8Nep
const float   PLANET_RADIUS[9]   = {0.0f, 1.0f, 2.0f, 0.0f, 1.0f, 3.0f, 2.0f, 1.0f, 1.0f};
const uint8_t PLANET_COLOR_R[9]  = {0,    192,  255,  0,    255,  255,  192,  0,    192 };
const uint8_t PLANET_COLOR_G[9]  = {0,    192,  255,  0,    64,   192,  255,  255,  128 };
const uint8_t PLANET_COLOR_B[9]  = {0,    192,  64,   0,    0,    128,  128,  255,  255 };
const wchar_t PLANET_NAME[9][10] = {L"", L"水星", L"金星", L"地球", L"火星", L"木星", L"土星", L"天王星", L"海王星"};

// 星表
#if LINGLONG_ENABLE_DYNAMIC_LANDSCAPE
    #define STARS_NUM (89)
#else
    #define STARS_NUM (40)
#endif

const float STARS[STARS_NUM][7] = {
//(RA)h     m      s    (Dec)d       m      s        Mag
    {2.0f,  32.0f,  9.3f,     89.0f, 16.0f, 10.8f,   2.09f}, // 勾陈一（北极星）
    {11.0f,  3.0f, 45.2f,     61.0f, 44.0f, 47.5f,   1.95f}, // 天枢
    {11.0f,  1.0f, 52.5f,     56.0f, 22.0f, 43.0f,   2.34f}, // 天璇
    {11.0f, 53.0f, 51.4f,     53.0f, 41.0f, 24.5f,   2.42f}, // 天玑
    {12.0f, 15.0f, 27.0f,     57.0f,  1.0f, 39.6f,   3.33f}, // 天权
    {12.0f, 54.0f,  2.8f,     55.0f, 57.0f, 16.2f,   1.75f}, // 玉衡
    {13.0f, 23.0f, 56.3f,     54.0f, 55.0f, 11.3f,   2.25f}, // 开阳
    {13.0f, 47.0f, 32.2f,     49.0f, 18.0f, 28.7f,   1.80f}, // 摇光

    { 6.0f, 45.0f, 91.0f,    -16.0f, 43.0f, 35.0f,  -1.46f}, // 天狼
    {14.0f, 15.0f, 37.6f,     19.0f,  9.0f, 53.3f,  -0.05f}, // 大角
    {18.0f, 36.0f, 55.2f,     38.0f, 46.0f, 59.8f,   0.03f}, // 织女一
    {19.0f, 50.0f, 46.6f,      8.0f, 52.0f, 10.9f,   0.76f}, // 河鼓二
    { 0.0f, 42.0f, 43.6f,     41.0f, 16.0f, 15.7f,   3.40f}, // M31
    { 5.0f, 35.0f,  8.3f,      9.0f, 56.0f,  3.0f,   3.54f}, // 觜宿一
    { 5.0f, 55.0f, 11.4f,      7.0f, 24.0f, 22.2f,   0.42f}, // 参宿四
    { 5.0f, 25.0f,  8.8f,      6.0f, 20.0f, 55.1f,   1.64f}, // 参宿五
    { 5.0f, 40.0f, 46.6f,     -1.0f, 56.0f, 38.7f,   1.77f}, // 参宿一
    { 5.0f, 36.0f, 13.8f,     -1.0f, 12.0f, 12.3f,   1.69f}, // 参宿二
    { 5.0f, 32.0f,  1.4f,      0.0f,-18.0f,  1.9f,   2.41f}, // 参宿三
    { 5.0f, 47.0f, 46.5f,     -9.0f, 40.0f, 17.7f,   2.06f}, // 参宿六
    { 5.0f, 14.0f, 33.2f,     -8.0f, 12.0f, 13.0f,   0.13f}, // 参宿七
    { 5.0f, 35.0f, 27.0f,     -5.0f, 54.0f, 42.2f,   2.77f}, // 伐三
    { 3.0f, 47.0f, 29.4f,     24.0f,  6.0f, 19.6f,   2.87f}, // 昴宿星团

    // 以下是AI生成的，姑且保留，待确认
    { 6.0f, 23.0f, 57.1f,    -52.0f, 41.0f, 45.0f,  -0.72f}, // 老人星（船底座α）
    {14.0f, 39.0f, 35.9f,    -60.0f, 50.0f,  7.0f,  -0.01f}, // 南门二（半人马座α）
    { 5.0f, 16.0f, 41.4f,     45.0f, 59.0f, 53.0f,   0.08f}, // 五车二（御夫座α）
    { 7.0f, 39.0f, 18.1f,      5.0f, 13.0f, 30.0f,   0.38f}, // 南河三（小犬座α）
    { 1.0f, 37.0f, 42.9f,    -57.0f, 14.0f, 12.0f,   0.46f}, // 水委一（波江座α）
    {14.0f,  3.0f, 49.4f,    -60.0f, 22.0f, 23.0f,   0.61f}, // 马腹一（半人马座β）
    { 4.0f, 35.0f, 55.2f,     16.0f, 30.0f, 33.0f,   0.85f}, // 毕宿五（金牛座α）
    {16.0f, 29.0f, 24.4f,    -26.0f, 25.0f, 55.0f,   0.96f}, // 心宿二（天蝎座α，变星）
    {13.0f, 25.0f, 11.6f,    -11.0f,  9.0f, 41.0f,   0.98f}, // 角宿一（室女座α）
    { 7.0f, 45.0f, 18.9f,     28.0f,  1.0f, 34.0f,   1.14f}, // 北河三（双子座β）
    {22.0f, 57.0f, 39.1f,    -29.0f, 37.0f, 20.0f,   1.16f}, // 北落师门（南鱼座α）
    {12.0f, 47.0f, 43.2f,    -59.0f, 41.0f, 19.0f,   1.25f}, // 十字架三（南十字座β）
    {20.0f, 41.0f, 25.9f,     45.0f, 16.0f, 49.0f,   1.25f}, // 天津四（天鹅座α）
    {12.0f, 26.0f, 35.9f,    -63.0f,  5.0f, 57.0f,   1.33f}, // 十字架二（南十字座α）
    {10.0f,  8.0f, 22.3f,     11.0f, 58.0f,  2.0f,   1.35f}, // 轩辕十四（狮子座α）
    {18.0f, 55.0f, 15.9f,    -26.0f, 17.0f, 48.0f,   2.05f}, // 斗宿四/箕宿三（人马座σ）
    { 2.0f,  7.0f, 10.4f,     23.0f, 27.0f, 45.0f,   2.00f}, // 娄宿三（白羊座α）
#if LINGLONG_ENABLE_DYNAMIC_LANDSCAPE
    // 以下更不准确，仅用于视觉效果
    { 0.0f,  9.0f, 10.7f,      29.0f, 18.0f, 44.0f,   2.06f}, // 壁宿二（Alpheratz）
    { 0.0f, 13.0f, 14.2f,      15.0f, 11.0f,  1.0f,   3.41f}, // 雷电一（Lambda Pegasi）
    { 0.0f, 19.0f, 43.6f,      -8.0f, 49.0f, 26.0f,   3.97f}, // 离宫一（Lambda Piscium）
    { 0.0f, 43.0f, 35.4f,     -17.0f, 59.0f, 12.0f,   2.04f}, // 土司空（Diphda）
    { 1.0f,  8.0f, 44.9f,     -10.0f, 10.0f, 56.0f,   3.60f}, // 外屏七（Chi Piscium）
    { 1.0f,  9.0f, 43.9f,      35.0f, 37.0f, 14.0f,   2.05f}, // 奎宿九（Mirach）
    { 2.0f,  2.0f,  2.8f,      -2.0f, 45.0f, 49.0f,   3.82f}, // 右更二（Theta Ceti）
    { 2.0f,  3.0f, 53.9f,      42.0f, 19.0f, 47.0f,   2.27f}, // 王良一（Caph）
    { 3.0f, 47.0f, 29.1f,      24.0f,  6.0f, 18.0f,   1.65f}, // 昴宿六（Alcyone）
    { 4.0f,  5.0f, 16.9f,      15.0f, 23.0f, 54.0f,   3.77f}, // 卷舌二（Xi Persei）
    { 4.0f, 49.0f, 50.4f,       6.0f, 57.0f, 40.0f,   3.77f}, // 砺石四（Gamma Eridani）
    { 6.0f,  8.0f, 57.7f,     -14.0f, 42.0f,  9.0f,   2.89f}, // 军市一（Mirzam）
    { 6.0f, 22.0f, 41.9f,     -17.0f, 57.0f, 21.0f,   2.75f}, // 娄宿三（Hamal）
    { 6.0f, 37.0f, 42.8f,      16.0f, 23.0f, 57.0f,   1.93f}, // 井宿三（Alhena）
    { 6.0f, 58.0f, 37.6f,     -28.0f, 58.0f, 19.0f,   1.50f}, // 弧矢七（Adhara）
    { 7.0f, 24.0f,  5.7f,     -29.0f, 18.0f, 11.0f,   3.02f}, // 孙增一（Delta Canis Majoris）
    { 7.0f, 34.0f, 36.0f,      31.0f, 53.0f, 19.0f,   1.58f}, // 北河二（Castor）
    { 7.0f, 45.0f, 18.9f,      28.0f,  1.0f, 34.0f,   1.14f}, // 北河三（Pollux）
    { 9.0f, 27.0f, 35.2f,      -8.0f, 39.0f, 31.0f,   1.98f}, // 星宿一（Alphard）
    { 9.0f, 45.0f, 51.1f,     -14.0f, 40.0f, 35.0f,   3.11f}, // 柳宿六（Zeta Hydrae）
    {10.0f, 35.0f, 48.4f,      -9.0f, 48.0f, 36.0f,   3.90f}, // 西上相（Theta Leonis）
    {11.0f, 53.0f, 49.8f,      53.0f, 41.0f, 41.0f,   3.01f}, // 文昌四（Al Haud）
    {12.0f, 21.0f, 21.6f,     -57.0f,  6.0f, 45.0f,   1.63f}, // 十字架一（Gacrux）
    {13.0f, 39.0f, 53.1f,     -53.0f, 27.0f, 10.0f,   2.55f}, // 库楼三（Gamma Centauri）
    {13.0f, 47.0f, 32.4f,     -49.0f, 18.0f, 48.0f,   1.86f}, // 海石一（Avior）
    {13.0f, 54.0f, 41.1f,      18.0f, 23.0f, 51.0f,   2.68f}, // 常陈一（Muphrid）
    {14.0f, 16.0f,  6.9f,      51.0f, 22.0f, 21.0f,   3.72f}, // 紫微右垣三（Kappa Draconis）
    {14.0f, 50.0f, 52.5f,     -16.0f,  2.0f, 30.0f,   2.75f}, // 氐宿一（Zubeneschamali）
    {15.0f, 20.0f, 43.7f,      -9.0f, 46.0f, 12.0f,   2.89f}, // 周鼎一（Zubenelgenubi）
    {15.0f, 34.0f, 41.2f,       1.0f, 32.0f, 32.0f,   3.38f}, // 东次相（Delta Virginis）
    {16.0f,  0.0f, 20.0f,     -22.0f, 37.0f, 18.0f,   2.74f}, // 尾宿五（Sargas）
    {16.0f, 35.0f, 52.2f,     -28.0f, 12.0f, 57.0f,   2.60f}, // 尾宿八（Shaula）
    {16.0f, 48.0f, 39.9f,     -69.0f,  1.0f, 40.0f,   2.69f}, // 三角形三（Atria）
    {17.0f, 10.0f, 22.7f,      15.0f, 43.0f, 18.0f,   3.23f}, // 奚仲三（Theta Herculis）
    {17.0f, 14.0f, 38.8f,     -15.0f, 36.0f, 43.0f,   3.49f}, // 宋增一（Kappa Ophiuchi）
    {17.0f, 22.0f, 51.2f,     -24.0f, 59.0f, 58.0f,   2.43f}, // 韩增一（Gamma Ophiuchi）
    {17.0f, 33.0f, 36.5f,     -37.0f,  6.0f, 13.0f,   2.80f}, // 侯（Cebalrai）
    {17.0f, 37.0f, 19.1f,     -42.0f, 59.0f, 52.0f,   2.75f}, // 望远镜座一（Alpha Telescopii）
    {18.0f,  5.0f, 27.2f,     -30.0f, 25.0f,  3.0f,   2.72f}, // 傅说（Phi Sagittarii）
    {18.0f, 21.0f,  8.9f,      -2.0f, 53.0f, 49.0f,   3.39f}, // 箕宿三（Kaus Australis）
    {18.0f, 27.0f, 58.1f,     -25.0f, 15.0f, 18.0f,   2.82f}, // 斗宿四（Nunki）
    {19.0f,  2.0f, 36.7f,     -29.0f, 52.0f, 15.0f,   3.51f}, // 建三（Gamma Telescopii）
    {19.0f, 55.0f, 50.4f,     -60.0f, 21.0f, 34.0f,   2.86f}, // 鸟喙一（Alpha Tucanae）
    {20.0f, 18.0f,  3.4f,     -12.0f, 32.0f, 41.0f,   2.97f}, // 垒壁阵五（Delta Capricorni）
    {20.0f, 25.0f, 38.9f,     -56.0f, 44.0f,  6.0f,   2.75f}, // 孔雀十一（Peacock）
    {21.0f, 31.0f, 33.5f,      -5.0f, 34.0f, 16.0f,   2.90f}, // 虚宿一（Beta Aquarii）
    {21.0f, 44.0f,  8.2f,     -14.0f, 32.0f, 57.0f,   3.73f}, // 危宿一（Alpha Equulei）
    {22.0f,  2.0f, 51.7f,     -43.0f,  8.0f, 45.0f,   3.49f}, // 败臼一（Gamma Gruis）
    {22.0f,  8.0f, 14.0f,     -46.0f, 57.0f, 40.0f,   1.74f}, // 鹤一（Al Nair）
#endif
};

const wchar_t STAR_NAME[STARS_NUM][10] = {
    L"北极星", L"天枢", L"天璇", L"天玑", L"天权", L"玉衡", L"开阳", L"摇光",
    L"天狼", L"大角", L"织女一", L"河鼓二", L"M31",
    L"觜宿一", L"参宿四", L"参宿五", L"参宿一", L"参宿二", L"参宿三", L"参宿六", L"参宿七", L"伐三", L"昴宿星团",
    L"老人", L"南门二", L"五车二", L"南河三", L"水委一", L"马腹一", L"毕宿五", L"心宿二", L"角宿一", L"北河三", L"北落师门", L"十字架三",
    L"天津四", L"十字架二", L"轩辕十四", L"斗宿四", L"娄宿三",
#if LINGLONG_ENABLE_DYNAMIC_LANDSCAPE
    L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", 
    L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", 
    L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", L"", 
    L"", L"", L"", L""
#endif
};


// ===============================================================================
// 幅度转换
// ===============================================================================

// 从星等转换为相对亮度（归一化到 [0,1]，mag=0 → 1.0，mag=6 → ~0.01）
// 增加一个衰减系数（平均蓝天亮度），以便白天能够掩盖亮星
float magnitude_to_relative_luminance(float mag) {
    return 0.7f * powf(10.0f, -0.4f * mag);
}

float get_luminance(float r, float g, float b) {
    return 0.299f * r + 0.587f * g + 0.114f * b;
}


// ===============================================================================
// 绘制坐标系
// ===============================================================================

/**
 * 绘制赤道坐标系下的子午圈或纬度圈（投影到地平屏幕）
 * @param is_meridian - 1: 子午圈（固定RA）；0: 纬度圈（固定Dec）
 * @param ra_hours - 子午圈的赤经（小时），仅当 is_meridian=1 时有效
 * @param dec_deg - 纬度圈的赤纬（度），仅当 is_meridian=0 时有效
 * @param line_weight - 线宽（像素），建议 ≥1
 * @param colorR, colorG, colorB - RGB 颜色分量 [0-255]
 * @param year, month, day, hour, minute, second, timezone, longitude, latitude - 观测参数
 */
void draw_celestial_circle(
    Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    int32_t is_meridian, float ra_hours, float dec_deg,
    int32_t line_weight, uint8_t colorR, uint8_t colorG, uint8_t colorB,
    int32_t year, int32_t month, int32_t day, int32_t hour, int32_t minute, int32_t second,
    double timezone, double longitude, double latitude
) {
    const int32_t POINTS = LINGLONG_CELESTIAL_CIRCLE_POINTS;
    const double eps = 0.5;

    float points_x[LINGLONG_CELESTIAL_CIRCLE_POINTS+1];
    float points_y[LINGLONG_CELESTIAL_CIRCLE_POINTS+1];
    int valid[LINGLONG_CELESTIAL_CIRCLE_POINTS+1];
    // 性能专项 A2：一圈 180~360 个点共用同一套基向量（原实现每点重建一次）
    Sky_Basis basis;
    sky_basis_build(&basis, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection);

    // 子午圈：固定 RA，遍历 Dec ∈ [-90°, +90°]
    if (is_meridian) {
        if (ra_hours < 0.0f || ra_hours > 24.0f) return;
        float ra_deg = fmodf(ra_hours, 24.0f) * 15.0f;
        double alt = 0.0;
        double azi = 0.0;
        for (int32_t i = 0; i <= POINTS; i++) {
            float dec = -90.0f + (180.0f * (float)i / (float)POINTS);
            equatorial_to_horizontal((double)ra_deg, (double)dec, year, month, day, hour, minute, second, timezone, longitude, latitude, &azi, &alt);
            if (alt > eps) {
                float x = 0.0f;
                float y = 0.0f;
                fisheye_project_basis(&basis, azi, alt, &x, &y);
                points_x[i] = x;
                points_y[i] = y;
                valid[i] = 1;
            } else {
                valid[i] = 0;
            }
        }

        // 连接可见段
        for (int32_t i = 0; i < POINTS; i++) {
            if (valid[i] && valid[i + 1]) {
                gfx_draw_line_anti_aliasing(gfx, points_x[i], points_y[i], points_x[i + 1], points_y[i + 1], line_weight, colorR, colorG, colorB, 3);
            }
        }
        // 首尾闭合
        if (valid[POINTS] && valid[0]) {
            gfx_draw_line_anti_aliasing(gfx, points_x[POINTS], points_y[POINTS], points_x[0], points_y[0], line_weight, colorR, colorG, colorB, 3);
        }
    }
    // 纬度圈：固定 Dec，遍历 RA ∈ [0h, 24h)
    else {
        if (dec_deg < -90.0f || dec_deg > 90.0f) return;
        double alt = 0.0;
        double azi = 0.0;
        for (int32_t i = 0; i <= POINTS; i++) {
            float ra_h = 24.0f * (float)i / (float)POINTS;
            float ra_deg = fmodf(ra_h, 24.0f) * 15.0f;
            equatorial_to_horizontal((double)ra_deg, (double)dec_deg, year, month, day, hour, minute, second, timezone, longitude, latitude, &azi, &alt);
            if (alt > eps) {
                float x = 0.0f;
                float y = 0.0f;
                fisheye_project_basis(&basis, azi, alt, &x, &y);
                points_x[i] = x;
                points_y[i] = y;
                valid[i] = 1;
            } else {
                valid[i] = 0;
            }
        }

        // 连接可见段
        for (int32_t i = 0; i < POINTS; i++) {
            if (valid[i] && valid[i + 1]) {
                gfx_draw_line_anti_aliasing(gfx, points_x[i], points_y[i], points_x[i + 1], points_y[i + 1], line_weight, colorR, colorG, colorB, 3);
            }
        }
        // 首尾闭合
        if (valid[POINTS] && valid[0]) {
            gfx_draw_line_anti_aliasing(gfx, points_x[POINTS], points_y[POINTS], points_x[0], points_y[0], line_weight, colorR, colorG, colorB, 3);
        }
    }
}


void draw_ecliptic_circle(
    Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    int32_t line_weight, uint8_t colorR, uint8_t colorG, uint8_t colorB,
    int32_t year, int32_t month, int32_t day, int32_t hour, int32_t minute, int32_t second,
    double timezone, double longitude, double latitude
) {
    float x_prev = 0.0f;
    float y_prev = 0.0f;
    double alt_prev = 0.0f;
    float x_0 = 0.0f;
    float y_0 = 0.0f;
    double alt_0 = 0.0f;

    double eps = 0.5; // 防止两个端点处的点连成弓弦

    double RA = 0.0;
    double Dec = 0.0;
    double alt = 0.0;
    double azi = 0.0;
    // 性能专项 A2：一圈 360 个点共用一套基向量
    Sky_Basis basis;
    sky_basis_build(&basis, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection);
    for (int32_t i = 0; i <= LINGLONG_ECLIPTIC_CIRCLE_POINTS; i++) {
        // 计算黄道上各点的赤经赤纬
        float lambda = (360.0f * (float)i / (float)LINGLONG_ECLIPTIC_CIRCLE_POINTS);
        ecliptic_to_equatorial(lambda, 0, &RA, &Dec);
        // 将其转为地平坐标
        equatorial_to_horizontal(RA, Dec, year, month, day, hour, minute, second, timezone, longitude, latitude, &azi, &alt);

        if (alt > 0.0) {
            float x = 0.0f;
            float y = 0.0f;
            fisheye_project_basis(&basis, azi, alt, &x, &y);

            if (i == 0) {
                x_0 = x;
                y_0 = y;
                alt_0 = alt;
            }
            
            if (alt_prev > eps && alt > eps) {
                gfx_draw_line_anti_aliasing(gfx, x_prev, y_prev, x, y, line_weight, colorR, colorG, colorB, 3);
            }

            x_prev = x;
            y_prev = y;
            alt_prev = alt;
        }
    }
    if (alt_0 > eps && alt > eps) {
        gfx_draw_line_anti_aliasing(gfx, x_prev, y_prev, x_0, y_0, line_weight, colorR, colorG, colorB, 3);
    }

}

// 绘制地平等仰角圈（地平经度圈/高度圈）
void draw_horizontal_altitude_circle(
    Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    float altitude_deg,
    int32_t line_weight, uint8_t colorR, uint8_t colorG, uint8_t colorB
) {
    uint32_t fb_width = gfx->width;
    uint32_t fb_height = gfx->height;

    const int32_t POINTS = LINGLONG_HORIZONTAL_CIRCLE_POINTS;
    const float R = sky_radius;

    float points_x[LINGLONG_HORIZONTAL_CIRCLE_POINTS+1];
    float points_y[LINGLONG_HORIZONTAL_CIRCLE_POINTS+1];
    int valid[LINGLONG_HORIZONTAL_CIRCLE_POINTS+1];
    // 性能专项 A2：一圈 180 个点共用同一套基向量
    Sky_Basis basis;
    sky_basis_build(&basis, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection);

    // 固定仰角，遍历方位角 0°到360°
    for (int32_t i = 0; i <= POINTS; i++) {
        float azimuth_deg = (360.0f * (float)i / (float)POINTS);
        float x = 0.0f;
        float y = 0.0f;
        fisheye_project_basis(&basis, azimuth_deg, altitude_deg, &x, &y);
        // 检查点是否有效（在画面范围内）
        if (x >= 0 && x < fb_width && y >= 0 && y < fb_height) {
            points_x[i] = x;
            points_y[i] = y;
            valid[i] = 1;
        } else {
            valid[i] = 0;
        }
    }

    // 使用抗锯齿 draw_line 连接可见段
    for (int32_t i = 0; i < POINTS; i++) {
        if (valid[i] && valid[i + 1]) {
            gfx_draw_line_anti_aliasing(gfx, points_x[i], points_y[i], points_x[i + 1], points_y[i + 1],
                      line_weight, colorR, colorG, colorB, 3);
        }
    }
}

// 绘制地平等方位角圈（地平经线圈/方位圈）
void draw_horizontal_azimuth_circle(
    Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    float azimuth_deg,
    int32_t line_weight, uint8_t colorR, uint8_t colorG, uint8_t colorB
) {
    uint32_t fb_width = gfx->width;
    uint32_t fb_height = gfx->height;

    const int32_t POINTS = LINGLONG_HORIZONTAL_CIRCLE_POINTS;
    const float R = sky_radius;

    // i 从 -POINTS 到 POINTS，共 2*POINTS+1 个点
    float points_x[2*LINGLONG_HORIZONTAL_CIRCLE_POINTS+1];
    float points_y[2*LINGLONG_HORIZONTAL_CIRCLE_POINTS+1];
    int valid[2*LINGLONG_HORIZONTAL_CIRCLE_POINTS+1];
    // 性能专项 A2：一圈 361 个点共用一套基向量
    Sky_Basis basis;
    sky_basis_build(&basis, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection);

    // 固定方位角，遍历仰角从地平线（0°）到天顶（90°）
    for (int32_t i = -POINTS; i <= POINTS; i++) {
        float altitude_deg = (90.0f * (float)i / (float)POINTS);
        float x = 0.0f;
        float y = 0.0f;
        fisheye_project_basis(&basis, azimuth_deg, altitude_deg, &x, &y);
        int32_t idx = i + POINTS;
        // 检查点是否有效
        if (x >= 0 && x < fb_width && y >= 0 && y < fb_height) {
            points_x[idx] = x;
            points_y[idx] = y;
            valid[idx] = 1;
        } else {
            valid[idx] = 0;
        }
    }

    // 使用抗锯齿 draw_line 连接可见段
    for (int32_t i = 0; i < 2 * POINTS; i++) {
        if (valid[i] && valid[i + 1]) {
            gfx_draw_line_anti_aliasing(gfx, points_x[i], points_y[i], points_x[i + 1], points_y[i + 1],
                      line_weight, colorR, colorG, colorB, 3);
        }
    }
}




// ===============================================================================
// 绘制天体
// ===============================================================================

void render_sun(Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float sun_proj_x, float sun_proj_y, float sun_altitude_deg
) {
    uint32_t fb_width = gfx->width;
    uint32_t fb_height = gfx->height;

    float sun_radius = sky_radius * 0.02;

    // 太阳半径（随高度变化）：地平线附近略大
    float radius = MAX(LINGLONG_SUN_RADIUS_MIN, sun_radius) * (1.0f + 0.2f * MAX(0.0f, 1.0f - sun_altitude_deg / 10.0f));

    // 光晕半径
    int32_t glow_radius = LINGLONG_SUN_GLOW_RADIUS;

    // 太阳颜色：随高度从红→黄→白
    uint8_t r = 0;
    uint8_t g = 0;
    uint8_t b = 0;
    // 接近地平线：深红到橙
    if (sun_altitude_deg < 5.0f) {
        float t = MIN(1.0f, MAX(0.0f, sun_altitude_deg) / 5.0f);
        r = 255;
        g = (uint8_t)roundf(160.0f * t);
        b = (uint8_t)roundf(40.0f * t);
    }
    // 低空：橙黄
    else if (sun_altitude_deg < 15.0f) {
        float t = (sun_altitude_deg - 5.0f) / 10.0f;
        r = 255;
        g = (uint8_t)roundf(160.0f + 95 * t);
        b = (uint8_t)roundf(40.0f + 60 * t);
    }
    // 中天：白色
    else {
        r = 255;
        g = 255;
        b = 255;
    }

    // 抗锯齿边缘宽度
    float edgeSmoothWidth = 1.0f;

    // 绘制太阳本体（带软边缘）
    for (int32_t dy = -glow_radius; dy <= glow_radius; dy++) {
        for (int32_t dx = -glow_radius; dx <= glow_radius; dx++) {
            float dist = sqrtf(dx * dx + dy * dy);
            int32_t px = (int32_t)floorf(sun_proj_x + (float)dx);
            int32_t py = (int32_t)floorf(sun_proj_y + (float)dy);
            if (px < 0 || px >= fb_width || py < 0 || py >= fb_height) continue;

            // 太阳光晕（指数衰减）
            float glow = 0.0f;
            if (dist > radius && dist <= (float)glow_radius) {
                // 光晕强度随距离衰减
                glow = expf_fast_schraudolph(-(dist / (float)glow_radius) * 3.0f);
            }

            // 太阳本体（带抗锯齿）
            float diskWeight = 0.0f;
            if (dist <= radius + edgeSmoothWidth) {
                if (dist <= radius - edgeSmoothWidth) {
                    diskWeight = 1.0f;
                }
                else if (dist < radius + edgeSmoothWidth) {
                    float t = (radius + edgeSmoothWidth - dist) / (2.0f * edgeSmoothWidth);
                    diskWeight = MAX(0.0f, MIN(1.0f, t * t * (3.0f - 2.0f * t)));
                }
            }

            // 合并：中心最亮（diskWeight=1），向外过渡到光晕
            float totalR = diskWeight * r + glow * r;
            float totalG = diskWeight * g + glow * g;
            float totalB = diskWeight * b + glow * b;

            gfx_add_pixel(gfx, px, py, totalR, totalG, totalB);
        }
    }
}


// 基于球面几何晨昏线的月相绘制（带物理合理的软边缘）
void render_moon(Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    int32_t year, int32_t month, int32_t day, int32_t hour, int32_t minute, int32_t second,
    double timezone, double longitude, double latitude
) {
    uint32_t fb_width = gfx->width;
    uint32_t fb_height = gfx->height;

    float lum = 0.8f;

    // 计算月球位置、月相、月球方向角
    double moon_azi = 0.0;
    double moon_alt = 0.0;
    double moon_RA = 0.0;
    double moon_Dec = 0.0;
    double jd = julian_day(year, month, day, hour, minute, second, timezone);
    calculate_lunar_equatorial_coordinates(jd, &moon_RA, &moon_Dec);

    equatorial_to_horizontal(
        moon_RA, moon_Dec, year, month, day, hour, minute, second, timezone,
        longitude, latitude,
        &moon_azi, &moon_alt
    );

    // 计算月球的屏幕投影坐标
    float moon_scr_x = 0.0f;
    float moon_scr_y = 0.0f;
    fisheye_project(moon_azi, moon_alt, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &moon_scr_x, &moon_scr_y);

    // 以下是计算月面贴图的北极（月球地理北极）相对于屏幕y轴的旋转角
    // 这一步是旋转月球地理北极，使其指向其所在的天球子午圈北向切线方向，为后面计算月球亮区旋转角作准备
    // 天球赤道坐标系经圈（子午圈）上，月亮所在位置往北2度的位置，在屏幕上的投影坐标
    double northdelta_azi = 0.0;
    double northdelta_alt = 0.0;
    float northdelta_scr_x = 0.0f;
    float northdelta_scr_y = 0.0f;
    equatorial_to_horizontal(
        moon_RA, moon_Dec + 2, year, month, day, hour, minute, second, timezone,
        longitude, latitude,
        &northdelta_azi, &northdelta_alt
    );
    fisheye_project(northdelta_azi, northdelta_alt, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection, &northdelta_scr_x, &northdelta_scr_y);

    float xa = moon_scr_x;
    float ya = moon_scr_y;
    float xb = northdelta_scr_x;
    float yb = northdelta_scr_y;
    // 计算月面贴图的北极（月球地理北极）相对于屏幕y轴的旋转角
    float tilt_rad = atan2f(xb-xa, -(yb-ya)); // 屏幕坐标系y向下为正
    float tilt_deg = normalize_angle_float(to_deg_float(tilt_rad));

    // 月面视圆盘的亮区拱点，在天球赤道坐标系背景上，相对于天北极方向向东的偏转角度
    float bright_pos_deg = (float)moon_bright_limb_pos_angle(year, month, day, hour, minute, second, timezone);
    bright_pos_deg = normalize_angle_float(bright_pos_deg);
    // 假定月面亮区两端永远是月球的地理南北极
    bright_pos_deg = normalize_angle_float(tilt_deg - (bright_pos_deg-90)); // NOTE 仰视东西颠倒；亮区拱点和亮区的尖尖相差90度

    // 月相
    float moon_i = (float)moon_phase(year, month, day, hour, minute, second, timezone);
    // float moon_k = (1 + cosf(moon_i)) / 2;
    float phase_deg = normalize_angle_float(moon_i - 90);
    float cosPhase = cosf(to_rad_float(phase_deg));
    float sinPhase = sinf(to_rad_float(phase_deg));
    float sunDirX = cosPhase * cosf(to_rad_float(bright_pos_deg));
    float sunDirY = cosPhase * sinf(to_rad_float(bright_pos_deg));
    float sunDirZ = sinPhase;

    float sunLen = sqrtf(sunDirX * sunDirX + sunDirY * sunDirY + sunDirZ * sunDirZ);
    float sunUnitX = (sunLen > 0.0f) ? (sunDirX / sunLen) : 1.0f;
    float sunUnitY = (sunLen > 0.0f) ? (sunDirY / sunLen) : 0.0f;
    float sunUnitZ = (sunLen > 0.0f) ? (sunDirZ / sunLen) : 0.0f;

    // 颜色与环境光
    // const litColor = [220, 220, 200];
    // const darkColor = [10, 10, 20];
    float ambient = 0.01f;

    // 半影角宽度（弧度）
    float PENUMBRA_HALF_ANGLE = 0.2f;

    // 抗锯齿过渡带宽度（像素）
    float edgeSmoothWidth = 1.0f;

    // 显示直径
    float moonRadius = MAX(LINGLONG_MOON_RADIUS_MIN, sky_radius * 0.08);

    float r2 = moonRadius * moonRadius;
    for (int32_t dy = -(int32_t)moonRadius; dy <= (int32_t)moonRadius; dy++) {
        for (int32_t dx = -(int32_t)moonRadius; dx <= (int32_t)moonRadius; dx++) {
            float distance = sqrtf((float)(dx * dx + dy * dy));
            if (distance > moonRadius + edgeSmoothWidth) continue;

            int32_t px = (int32_t)floorf(moon_scr_x + (float)dx);
            int32_t py = (int32_t)floorf(moon_scr_y + (float)dy);
            if (px < 0 || px >= fb_width || py < 0 || py >= fb_height) continue;

            // 计算抗锯齿权重（基于圆盘覆盖比例）
            float moonWeight = 1.0f;
            if (distance <= moonRadius - edgeSmoothWidth) {
                moonWeight = 1.0; // 完全在内部
            }
            else if (distance >= moonRadius + edgeSmoothWidth) {
                moonWeight = 0.0; // 完全在外部（应跳过，但保留以防边界误差）
                continue;
            }
            else {
                // 平滑过渡 [moonRadius - w, moonRadius + w]
                float t = (moonRadius + edgeSmoothWidth - distance) / (2.0f * edgeSmoothWidth);
                moonWeight = MAX(0.0f, MIN(1.0f, t)); // 线性插值，也可用更平滑：moonWeight = t * t * (3 - 2 * t);
            }

            if (moonWeight <= 0) continue;


            // 实际上，(dx, dy, dz) 在半径为 moonRadius 的球面上，所以单位向量为：
            float nx = (float)dx / moonRadius;
            float ny = (float)dy / moonRadius;
            float nz = sqrtf(MAX(0.0f, r2 - dx * dx - dy * dy)) / moonRadius;

            // 关键：计算该点与晨昏线（太阳方向与月球中心构成的大圆）的球面角距离
            // 点积 dot = cos(θ)，其中 θ 是表面点与太阳方向的夹角
            float dot = nx * sunUnitX + ny * sunUnitY + nz * sunUnitZ;
            float angle_from_terminator = acosf(MAX(-1.0f, MIN(1.0f, dot))) - M_PI_2; // ∈ [-π/2, π/2]

            // 软边缘判断
            float intensity = 1.0f;
            if (angle_from_terminator >= PENUMBRA_HALF_ANGLE) {
                intensity = 1.0; // 完全照亮
            }
            else if (angle_from_terminator <= -PENUMBRA_HALF_ANGLE) {
                intensity = ambient; // 完全背光
            }
            else {
                // 映射到 [0,1]
                float t = (angle_from_terminator + PENUMBRA_HALF_ANGLE) / (2.0f * PENUMBRA_HALF_ANGLE);
                float smoothT = t * t * (3.0f - 2.0f * t); // smoothstep
                intensity = ambient + (1.0f - ambient) * smoothT;
            }

            // 调整全局亮度
            intensity *= lum;

            // 纹理映射：先绕 Z 轴旋转 -alpha，再映射到经纬度
            float u_norm = (float)dx / moonRadius;   // ∈ [-1, 1]
            float v_norm = (float)dy / moonRadius;   // ∈ [-1, 1]

            // 绕原点旋转 -alpha（使贴图随光照方向对齐）
            float cosA = cosf(-to_rad_float(tilt_deg));
            float sinA = sinf(-to_rad_float(tilt_deg));
            float u_rot = u_norm * cosA - v_norm * sinA;
            float v_rot = u_norm * sinA + v_norm * cosA;

            // 映射到 [0,1] 贴图空间
            float u = (u_rot + 1.0f) * 0.5f; // [-1,1] → [0,1]
            float v = (v_rot + 1.0f) * 0.5f;

            // 可选：限制在 [0,1] 内（避免边缘采样异常）
            if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) {
                // 可选择 clamp 或 skip；这里 clamp 更安全
                u = MAX(0.0f, MIN(1.0f, u));
                v = MAX(0.0f, MIN(1.0f, v));
            }

            // 双线性采样
            float tx = u * (float)moon_texture_width - 0.5f;
            float ty = v * (float)moon_texture_height - 0.5f;

            float texR = 0.0f;
            float texG = 0.0f;
            float texB = 0.0f;

            bilinear_sample((uint8_t*)moon_texture_rgb, moon_texture_width, moon_texture_height, tx, ty, &texR, &texG, &texB);

            // 应用光照强度
            float r = roundf(texR * intensity);
            float g = roundf(texG * intensity);
            float b = roundf(texB * intensity);

            gfx_add_pixel(gfx, px, py, moonWeight * r, moonWeight * g, moonWeight * b);
        }
    }
}


void draw_star(Nano_GFX *gfx,
    float sky_radius, float center_x, float center_y,
    float sx, float sy, float magnitude, float radius, uint8_t red, uint8_t green, uint8_t blue
) {
    uint32_t fb_width = gfx->width;
    uint32_t fb_height = gfx->height;

    if (sx < 0 || sx >= fb_width || sy < 0 || sy >= fb_height) {
        return;
    }

    int32_t maxGlowRadius = LINGLONG_STAR_GLOW_RADIUS; // 光晕最大半径（像素）

    float starLumBase = magnitude_to_relative_luminance(magnitude);

    // 获取背景亮度用于对比度抑制
    uint8_t bg_r8 = 0;
    uint8_t bg_g8 = 0;
    uint8_t bg_b8 = 0;
    gfx_get_pixel(gfx, (int32_t)sx, (int32_t)sy, &bg_r8, &bg_g8, &bg_b8);

    float bgR = bg_r8 / 255.0f;
    float bgG = bg_g8 / 255.0f;
    float bgB = bg_b8 / 255.0f;
    float bgLum = get_luminance(bgR, bgG, bgB);

    // 遍历光晕区域（正方形包围圆）
    (void)maxGlowRadius;
    int32_t R = 0; // (int32_t)radius + maxGlowRadius;
    for (int32_t dy = -R; dy <= R; dy++) {
        for (int32_t dx = -R; dx <= R; dx++) {
            float dist = sqrtf(dx * dx + dy * dy);
            if (dist > (float)R) continue;

            int32_t px = (int32_t)roundf(sx + (float)dx);
            int32_t py = (int32_t)roundf(sy + (float)dy);
            if (px < 0 || px >= fb_width || py < 0 || py >= fb_height) continue;

            float starLum = 0.0f;
            if (dist <= radius) {
                starLum = starLumBase;
            }
            // 光晕衰减
            else if (dist > radius) {
                starLum = starLumBase * expf_fast_schraudolph(-dist * 1.0f);
            }

            // 对比度抑制：白天背景亮时，星星和光晕都应被压制
            float contrast = starLum / (bgLum + 0.001f);
            float visibility = 1.0f;
            if (contrast < 1.0f) {
                // visibility = Math.pow(contrast, 3);
                visibility = contrast * contrast * contrast;
            }
            starLum *= visibility;

            // 转为 0–255 范围
            uint8_t r = MIN(255, (uint8_t)floorf(starLum * (float)red));
            uint8_t g = MIN(255, (uint8_t)floorf(starLum * (float)green));
            uint8_t b = MIN(255, (uint8_t)floorf(starLum * (float)blue));

            // 叠加到 RGB（保持白色光晕，可改为彩色）
            gfx_add_pixel(gfx, px, py, r, g, b);
        }
    }
}


