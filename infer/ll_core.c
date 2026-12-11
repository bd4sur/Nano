// ===============================================================================
// ll_core —— 玲珑天象仪渲染底座（实现）
// ===============================================================================
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#include "platform.h"

// 纹理数据（月球面 / 鱼眼贴图 / 平面卫星图）的唯一归属 TU：
// 头文件里是 const 数组定义（C 语言外部链接），只能被一个翻译单元包含。
#if NANO_IS_M5ESP
    #include "linglong_texture_m5esp.h"
#else
    #include "linglong_texture.h"
#endif

#include "ll_core.h"

// ===============================================================================
// 坐标转换
// ===============================================================================


// 地平天球的球坐标系→地平天球的笛卡尔坐标系
void horizontal_to_xyz(float azimuth_deg, float altitude_deg, float R, float *x, float *y, float *z) {
    float altRad = to_rad_float(altitude_deg);
    float azRad = to_rad_float(azimuth_deg);
    *x = R * cosf(altRad) * sinf(azRad);
    *y = R * cosf(altRad) * cosf(azRad);
    *z = R * sinf(altRad);
}

// 地平天球的球坐标系→地平天球的笛卡尔坐标系→投影到地面投影坐标系
void horizontal_to_screen_xy(
    float azimuth_deg, float altitude_deg, float radius,
    float center_x, float center_y, float view_height, float *scr_x, float *scr_y
) {
    // 因为是躺在地上看天，所以方位角是从正北逆时针旋转
    float az_rad = (-azimuth_deg * M_PI) / 180.0f;
    float alt_rad = (altitude_deg * M_PI) / 180.0f;
    // 天顶距 θ = π/2 - altitude
    float theta = M_PI_2 - alt_rad;
    // 等距鱼眼投影：r = (2R / π) * θ
    float r = (view_height == 1.0f) ? ((theta / (M_PI / 2.0f)) * radius): (powf(theta / (M_PI / 2.0f), (1.0f / view_height)) * radius);
    // 视野系数，高度越高视野越完整（越接近1），高度越低视野越不完整（越接近0）
    float range = MAX(0.1f, 1.0f - expf_fast_schraudolph(-10.0f * view_height));
    r *= range;
    // float r = (2.0f * radius / M_PI) * theta;
    // 投影到平面：X指向东（注意因为是躺在地上看天，所以东是屏幕坐标系的左侧/负半轴），Y指向北
    float X = r * sinf(az_rad);
    float Y = -r * cosf(az_rad);

    *scr_x = X + center_x;
    *scr_y = Y + center_y;
}


// NOTE 已废弃
// 屏幕坐标系→地面投影坐标系→反演回地平天球的直角坐标系
// 返回值为正：能够反演回球面；返回值为负：无法反演回球面
int32_t screen_xy_to_xyz(
    float scr_x, float scr_y,
    float radius, float center_x, float center_y,
    float *x, float *y, float *z
) {
    float dx = scr_x - center_x;
    float dy = scr_y - center_y;
    float r = sqrtf(dx*dx + dy*dy) / radius; // 归一化半径
    if (r <= 1) {
        float theta = r * M_PI_2; // 天顶角
        float phi = atan2f(dx, dy); // 方位角
        *x = -radius * sinf(theta) * sinf(phi);
        *y = -radius * sinf(theta) * cosf(phi);
        *z =  radius * cosf(theta);
        return 1;
    }
    else {
        *x = 0.0f;
        *y = 0.0f;
        *z = 0.0f;
        return -1;
    }
}


// 笛卡尔坐标系 → 地平天球球坐标系 (altitude, azimuth, radius)
void xyz_to_horizontal(float x, float y, float z, float *azimuth_deg, float *altitude_deg, float *radius) {
    // 1. 计算半径（处理原点情况）
    float R = sqrtf(x * x + y * y + z * z);
    *radius = R;

    if (R < 1e-15f) {
        *azimuth_deg = 0.0f;
        *altitude_deg = 0.0f;
        *radius = 0.0f;
        return; // 原点无定义，返回默认值
    }

    // 2. 计算高度角（钳制避免浮点误差导致 asin 越界）
    float sinAlt = z / R;
    sinAlt = MAX(-1.0f, MIN(1.0f, sinAlt)); // 严格限制在 [-1, 1]
    *altitude_deg = to_deg_float(asinf(sinAlt));

    // 3. 处理天顶/天底（|z| ≈ R 时方位角无定义）
    if (fabsf(z) >= R * (1.0f - 1e-10f)) {
        *azimuth_deg = 0.0f;
        *radius = 0.0f;
        return; // 方位角设为0（惯例）
    }

    // 4. 计算方位角（核心：atan2(x, y) 对应原函数中的 azRad）
    float azRad = atan2f(x, y); // 注意参数顺序：x 对应 sin(azRad), y 对应 cos(azRad)
    *azimuth_deg = normalize_angle_float(to_deg_float(azRad)); // 逆向抵消原函数的 +180°

    return;
}



void cross(float a0, float a1, float a2, float b0, float b1, float b2, float *out0, float *out1, float *out2) {
    *out0 = a1 * b2 - a2 * b1;
    *out1 = a2 * b0 - a0 * b2;
    *out2 = a0 * b1 - a1 * b0;
    return;
}

float dot(float a0, float a1, float a2, float b0, float b1, float b2) {
    return a0 * b0 + a1 * b1 + a2 * b2;
}

void norm(float a0, float a1, float a2, float *out0, float *out1, float *out2) {
    float len = sqrtf(a0 * a0 + a1 * a1 + a2 * a2);
    if (len < 1e-20f) {
        *out0 = 0.0f;
        *out1 = 0.0f;
        *out2 = 0.0f;
    }
    else {
        *out0 = a0 / len;
        *out1 = a1 / len;
        *out2 = a2 / len;
    }
    return;
}


// 地平天球的球坐标系→地平天球的笛卡尔坐标系→投影到地面投影坐标系
// 新增roll_deg参数：滚转角(±90°)，正值为顺时针旋转（从观察者视角，右侧地平线下倾）
//
// 性能专项 A2：投影/反投影的局部坐标系（Z 轴 = 视线，X/Y = 屏幕右/上，均已含
// roll）**只取决于视角参数**，与目标点/像素坐标无关。原实现每次调用都重算一遍
// （每像素/每星/每坐标圈点：4~6 次三角函数 + 2 次归一化 sqrt），是方向图整帧
// 重建时最大的单类开销。现抽成 Sky_Basis：每帧建一次，逐像素只做点积。
void sky_basis_build(
    Sky_Basis *b, float radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection)
{
    // 处理天顶视角的数值稳定性问题（避免除零/奇异点）
    if (fabsf(view_alt - 90.0f) < 1e-5f) view_alt = 89.99f;

    float V_alt_rad = to_rad_float(view_alt);
    float V_azi_rad = to_rad_float(view_azi);

    // Z 轴：视线方向单位向量 v
    float v_x = cosf(V_alt_rad) * sinf(V_azi_rad);
    float v_y = cosf(V_alt_rad) * cosf(V_azi_rad);
    float v_z = sinf(V_alt_rad);

    // Y 轴：天顶[0,0,1]在垂直于视线平面上的投影（指向“上”）
    float dd = v_z;                       // dot(zenith, v)
    float y_prime_x = -dd * v_x;
    float y_prime_y = -dd * v_y;
    float y_prime_z = 1.0f - dd * v_z;
    norm(y_prime_x, y_prime_y, y_prime_z, &y_prime_x, &y_prime_y, &y_prime_z);

    // X 轴：Y × Z（右手系，指向“右”）
    float x_prime_x = 0.0f, x_prime_y = 0.0f, x_prime_z = 0.0f;
    cross(y_prime_x, y_prime_y, y_prime_z, v_x, v_y, v_z,
          &x_prime_x, &x_prime_y, &x_prime_z);
    norm(x_prime_x, x_prime_y, x_prime_z, &x_prime_x, &x_prime_y, &x_prime_z);

    // Roll：绕视线方向旋转局部 XY 平面
    float roll_rad = view_roll * M_PI / 180.0f;
    float cos_roll = cosf(roll_rad);
    float sin_roll = sinf(roll_rad);

    b->vx = v_x; b->vy = v_y; b->vz = v_z;
    b->xx = x_prime_x * cos_roll - y_prime_x * sin_roll;
    b->xy = x_prime_y * cos_roll - y_prime_y * sin_roll;
    b->xz = x_prime_z * cos_roll - y_prime_z * sin_roll;
    b->yx = x_prime_x * sin_roll + y_prime_x * cos_roll;
    b->yy = x_prime_y * sin_roll + y_prime_y * cos_roll;
    b->yz = x_prime_z * sin_roll + y_prime_z * cos_roll;
    b->radius = radius;
    b->center_x = center_x;
    b->center_y = center_y;
    b->f = f;
    b->projection = projection;
}

// 球坐标方向 → 屏幕坐标（已预建基向量）
void fisheye_project_basis(
    const Sky_Basis *b, float azimuth_deg, float altitude_deg,
    float *scr_x, float *scr_y)
{
    const float radius = b->radius;

    // ===== 2. 计算目标点的单位向量 =====
    float v_x = 0.0f, v_y = 0.0f, v_z = 0.0f;
    horizontal_to_xyz(azimuth_deg, altitude_deg, radius, &v_x, &v_y, &v_z);
    float v_norm_x = 0.0f, v_norm_y = 0.0f, v_norm_z = 0.0f;
    norm(v_x, v_y, v_z, &v_norm_x, &v_norm_y, &v_norm_z);

    // ===== 5. 将目标点投影到（已含 roll 的）局部坐标系 =====
    float vx = v_norm_x * b->xx + v_norm_y * b->xy + v_norm_z * b->xz;
    float vy = v_norm_x * b->yx + v_norm_y * b->yy + v_norm_z * b->yz;
    float vz = v_norm_x * b->vx + v_norm_y * b->vy + v_norm_z * b->vz;

    // ===== 6. 投影计算 =====
    if (b->projection == 0) {
        if (vz <= -1.0f) { *scr_x = b->center_x; *scr_y = b->center_y; return; }
        if (vz > 1.0f) vz = 1.0f;
        float theta = acosf(vz);
        float phi_v = -atan2f(vx, vy);
        float r = (b->f * 2.0f * radius / M_PI) * theta;
        *scr_x = r * sinf(phi_v) + b->center_x;
        *scr_y = -r * cosf(phi_v) + b->center_y;
    }
    else if (b->projection == 1) {
        if (vz <= 0.0f) { *scr_x = b->center_x + 1e6; *scr_y = b->center_y + 1e6; return; }
        *scr_x = b->center_x - b->f * radius * vx / vz;
        *scr_y = b->center_y - b->f * radius * vy / vz;
    }
    else {
        *scr_x = b->center_x;
        *scr_y = b->center_y;
    }
}

// 屏幕坐标 → 地平天球方向（已预建基向量）
void fisheye_unproject_basis(
    const Sky_Basis *b, float scr_x, float scr_y,
    float *x, float *y, float *z)
{
    const float radius = b->radius;

    // ===== 1. 屏幕坐标转极坐标 =====
    float dx = b->center_x - scr_x;
    float dy = b->center_y - scr_y;
    float r = sqrtf(dx * dx + dy * dy);

    float phi_prime = 0.0f;
    if (r >= 1e-6f) phi_prime = atan2f(dx, dy);   // 与 project 中的 -atan2f(vx, vy) 互逆

    // ===== 2. 极坐标转局部坐标系单位向量 =====
    float theta = 0.0f;
    if (b->projection == 1) theta = atan2f(r, b->f * radius);
    else                    theta = (M_PI / 2.0f) * (r / (radius * b->f));
    if (theta > M_PI) theta = M_PI;
    if (theta < 0.0f) theta = 0.0f;

    float pxy = sinf(theta);
    float p_prime_x = pxy * sinf(phi_prime);   // 局部X分量
    float p_prime_y = pxy * cosf(phi_prime);   // 局部Y分量
    float p_prime_z = cosf(theta);             // 局部Z分量（沿视线）

    // ===== 5. 局部坐标转地平坐标系 =====
    float px = b->xx * p_prime_x + b->yx * p_prime_y + b->vx * p_prime_z;
    float py = b->xy * p_prime_x + b->yy * p_prime_y + b->vy * p_prime_z;
    float pz = b->xz * p_prime_x + b->yz * p_prime_y + b->vz * p_prime_z;

    // ===== 6. 归一化并缩放到指定 radius =====
    norm(px, py, pz, &px, &py, &pz);
    *x = px * radius;
    *y = py * radius;
    *z = pz * radius;
}

void fisheye_project(
    float azimuth_deg, float altitude_deg, float radius,
    float center_x, float center_y, 
    float view_alt, float view_azi, float view_roll, float f,
    int32_t projection,
    float *scr_x, float *scr_y
) {
    // 快速路径：鱼眼，默认视角且无roll时使用简化投影
    if (projection == 0 && view_alt == 90.0f && view_azi == 180.0f && view_roll == 0.0f && f == 1.0f) {
        horizontal_to_screen_xy(azimuth_deg, altitude_deg, radius, center_x, center_y, 1.0f, scr_x, scr_y);
        return;
    }
    Sky_Basis b;
    sky_basis_build(&b, radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection);
    fisheye_project_basis(&b, azimuth_deg, altitude_deg, scr_x, scr_y);
}

void fisheye_unproject(
    float scr_x, float scr_y,
    float radius, float center_x, float center_y, 
    float view_alt, float view_azi, float view_roll, float f, int32_t projection,
    float *x, float *y, float *z
) {
    Sky_Basis b;
    sky_basis_build(&b, radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection);
    fisheye_unproject_basis(&b, scr_x, scr_y, x, y, z);
}


// ===============================================================================
// 方向图预计算（Sky Direction Map）
// ===============================================================================
//
// 原理：fisheye_unproject 对每个像素的计算包含大量三角函数和矩阵运算。
// 由于这些运算在视角参数不变时可复用，我们预计算一张屏幕大小的方向缓存图，
// 直接存储每个像素对应的 (ray_x, ray_y, ray_z) 世界方向向量。
//
// 精度：基于屏幕像素级采样。以 320x240 屏幕、sky_radius=120 为例，
//       相邻像素中心视角差约 0.35°（边缘）~ 0.0°（中心），满足 0.5° 精度要求。

typedef struct {
    float *dir_x;
    float *dir_y;
    float *dir_z;
    uint32_t width;
    uint32_t height;
    float cached_sky_radius;
    float cached_center_x;
    float cached_center_y;
    float cached_view_alt;
    float cached_view_azi;
    float cached_view_roll;
    float cached_f;
    int32_t cached_projection;
    uint8_t valid;
} SkyDirMap;

static SkyDirMap g_sky_dir_map = {0};

static void sky_dir_map_ensure(uint32_t width, uint32_t height) {
    if (g_sky_dir_map.dir_x == NULL ||
        g_sky_dir_map.width != width ||
        g_sky_dir_map.height != height) {
        if (g_sky_dir_map.dir_x != NULL) {
            free(g_sky_dir_map.dir_x);
            free(g_sky_dir_map.dir_y);
            free(g_sky_dir_map.dir_z);
        }
        g_sky_dir_map.width = width;
        g_sky_dir_map.height = height;
        g_sky_dir_map.dir_x = (float *)platform_calloc(width * height, sizeof(float));
        g_sky_dir_map.dir_y = (float *)platform_calloc(width * height, sizeof(float));
        g_sky_dir_map.dir_z = (float *)platform_calloc(width * height, sizeof(float));
        g_sky_dir_map.valid = 0;
    }
}

static void sky_dir_map_update(
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection
) {
    if (g_sky_dir_map.valid &&
        fabsf(g_sky_dir_map.cached_sky_radius - sky_radius) < 1e-4f &&
        fabsf(g_sky_dir_map.cached_center_x - center_x) < 1e-4f &&
        fabsf(g_sky_dir_map.cached_center_y - center_y) < 1e-4f &&
        fabsf(g_sky_dir_map.cached_view_alt - view_alt) < 1e-4f &&
        fabsf(g_sky_dir_map.cached_view_azi - view_azi) < 1e-4f &&
        fabsf(g_sky_dir_map.cached_view_roll - view_roll) < 1e-4f &&
        fabsf(g_sky_dir_map.cached_f - f) < 1e-4f &&
        g_sky_dir_map.cached_projection == projection) {
        return;
    }

    g_sky_dir_map.cached_sky_radius = sky_radius;
    g_sky_dir_map.cached_center_x   = center_x;
    g_sky_dir_map.cached_center_y   = center_y;
    g_sky_dir_map.cached_view_alt   = view_alt;
    g_sky_dir_map.cached_view_azi   = view_azi;
    g_sky_dir_map.cached_view_roll  = view_roll;
    g_sky_dir_map.cached_f          = f;
    g_sky_dir_map.cached_projection = projection;

    uint32_t w = g_sky_dir_map.width;
    uint32_t h = g_sky_dir_map.height;

    // 性能专项 A2：整屏共用一套基向量（原实现逐像素重建，每像素 4~6 次三角函数
    // + 2 次归一化 sqrt）。视角不变时本函数整体被缓存跳过，故收益出现在拖拽视角时。
    Sky_Basis basis;
    sky_basis_build(&basis, sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection);

    #pragma omp parallel for schedule(static)
    for (int32_t y = 0; y < (int32_t)h; y++) {
        for (int32_t x = 0; x < (int32_t)w; x++) {
            float rx, ry, rz;
            fisheye_unproject_basis(&basis, (float)x, (float)y, &rx, &ry, &rz);
            size_t idx = (size_t)y * w + x;
            g_sky_dir_map.dir_x[idx] = rx;
            g_sky_dir_map.dir_y[idx] = ry;
            g_sky_dir_map.dir_z[idx] = rz;
        }
    }

    g_sky_dir_map.valid = 1;
}

static inline void sky_dir_map_get(int32_t x, int32_t y, float *rx, float *ry, float *rz) {
    size_t idx = (size_t)y * g_sky_dir_map.width + x;
    *rx = g_sky_dir_map.dir_x[idx];
    *ry = g_sky_dir_map.dir_y[idx];
    *rz = g_sky_dir_map.dir_z[idx];
}

// ---- 方向图对外接口（ll_core.h 公开）：供实时海洋地景复用同一张缓存 ----
// 屏幕像素→地平系方向的映射在视角不变时完全可复用；实时海洋地景逐像素也需要它，
// 直接共享 celestial.c 这张图（而不是再算一遍 fisheye_unproject，实测 56ns/px）。
void fisheye_dir_map_refresh(
    uint32_t width, uint32_t height,
    float sky_radius, float center_x, float center_y,
    float view_alt, float view_azi, float view_roll, float f, int32_t projection
) {
    sky_dir_map_ensure(width, height);
    sky_dir_map_update(sky_radius, center_x, center_y, view_alt, view_azi, view_roll, f, projection);
}

int32_t fisheye_dir_map_ready(int32_t width, int32_t height) {
    return (g_sky_dir_map.valid
         && g_sky_dir_map.dir_x != NULL
         && (int32_t)g_sky_dir_map.width == width
         && (int32_t)g_sky_dir_map.height == height) ? 1 : 0;
}

int32_t fisheye_dir_map_valid(void) {
    return g_sky_dir_map.valid ? 1 : 0;
}

void fisheye_dir_map_get(int32_t x, int32_t y, float *rx, float *ry, float *rz) {
    sky_dir_map_get(x, y, rx, ry, rz);
}

/**
 * 双线性插值采样
 * @param {Uint8ClampedArray} frame_buffer - 图像数据
 * @param {number} fb_width - 图像宽度
 * @param {number} fb_height - 图像高度
 * @param {number} x - 采样点 X 坐标 (浮点数)
 * @param {number} y - 采样点 Y 坐标 (浮点数)
 * @returns {number[]} [R, G, B]
 */
void bilinear_sample(uint8_t *frame_buffer, uint32_t fb_width, uint32_t fb_height, float x, float y, float *r, float *g, float *b) {
    // 边界检查
    if (x < 0 || x >= fb_width || y < 0 || y >= fb_height) {
        *r = *g = *b = 0;
        return;
    }

    int32_t x0 = (int32_t)floorf(x);
    int32_t y0 = (int32_t)floorf(y);
    int32_t x1 = (x0 + 1) % fb_width;
    int32_t y1 = MIN(y0 + 1, fb_height - 1);

    float dx = x - (float)x0;
    float dy = y - (float)y0;

    int32_t idx00 = (y0 * fb_width + x0) * 3;
    int32_t idx10 = (y0 * fb_width + x1) * 3;
    int32_t idx01 = (y1 * fb_width + x0) * 3;
    int32_t idx11 = (y1 * fb_width + x1) * 3;

    uint8_t c00_r = frame_buffer[idx00 + 0];
    uint8_t c00_g = frame_buffer[idx00 + 1];
    uint8_t c00_b = frame_buffer[idx00 + 2];

    uint8_t c10_r = frame_buffer[idx10 + 0];
    uint8_t c10_g = frame_buffer[idx10 + 1];
    uint8_t c10_b = frame_buffer[idx10 + 2];

    uint8_t c01_r = frame_buffer[idx01 + 0];
    uint8_t c01_g = frame_buffer[idx01 + 1];
    uint8_t c01_b = frame_buffer[idx01 + 2];

    uint8_t c11_r = frame_buffer[idx11 + 0];
    uint8_t c11_g = frame_buffer[idx11 + 1];
    uint8_t c11_b = frame_buffer[idx11 + 2];

    float r0 = (float)c00_r + dx * (float)(c10_r - c00_r);
    float g0 = (float)c00_g + dx * (float)(c10_g - c00_g);
    float b0 = (float)c00_b + dx * (float)(c10_b - c00_b);

    float r1 = (float)c01_r + dx * (float)(c11_r - c01_r);
    float g1 = (float)c01_g + dx * (float)(c11_g - c01_g);
    float b1 = (float)c01_b + dx * (float)(c11_b - c01_b);

    *r = r0 + dy * (r1 - r0);
    *g = g0 + dy * (g1 - g0);
    *b = b0 + dy * (b1 - b0);
}

// 释放方向图缓存（逐位等价于原 linglong_free 中的释放段）
void fisheye_dir_map_free(void) {
    if (g_sky_dir_map.dir_x != NULL) {
        free(g_sky_dir_map.dir_x);
        free(g_sky_dir_map.dir_y);
        free(g_sky_dir_map.dir_z);
        g_sky_dir_map.dir_x = NULL;
        g_sky_dir_map.dir_y = NULL;
        g_sky_dir_map.dir_z = NULL;
        g_sky_dir_map.valid = 0;
    }
}
