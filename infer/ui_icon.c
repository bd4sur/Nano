#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#include "ui_icon.h"
#include "platform.h"

// 图标像素缓存（常驻 PSRAM，首次请求时建立，永不释放）
// 容量需覆盖全部调用方的**不同路径**总数：主菜单内置 9 + 右固定列 4 + 灵机 App 专属图标
// （UI_SCHEME_APP_MAX = 128 个 id，未提供则共用默认图标 icon/default.png；覆盖表复用的
// 路径不额外占槽）+ 黄金矿工精灵 10 + 默认图标 1，合计约 152。
// 2026-12 由 48 上调为 160：53 个灵机 App 补上 icon/<id>.png 后，48 个槽位在菜单滚到
// 「三维弹球」（按 id 升序约第 40 个 App）之后就被占满；缓存满了是**静默不画**，
// 表现为后半屏图标空白（不是文件缺失，网络/解码都正常）。
// 代价按需发生：每个**用到的**路径才会占一个槽（约 36×36×4 ≈ 5KB），
// 上限 160 槽 ≈ 830KB PSRAM；当前 61 个 App + 内置/固定区实际占用 ~70 槽 ≈ 360KB。
#define UI_ICON_CACHE_MAX_ENTRIES (160)
#define UI_ICON_PATH_MAX_LEN      (64)

typedef struct {
    char path[UI_ICON_PATH_MAX_LEN]; // 缓存键：图标文件路径
    uint8_t *rgba;    // 解码后的 RGBA 像素（PSRAM）；NULL 表示读取/解码失败
    int32_t width;
    int32_t height;
    int32_t is_valid; // 1-槽位已占用（含失败结果）；0-空闲
} UI_Icon_Cache_Entry;

static UI_Icon_Cache_Entry s_icon_cache[UI_ICON_CACHE_MAX_ENTRIES];

// 按路径查找缓存槽位。命中返回已占用槽位；未命中返回空闲槽位（无空闲则返回NULL）
static UI_Icon_Cache_Entry *ui_icon_cache_lookup(const char *path) {
    UI_Icon_Cache_Entry *empty = NULL;
    for (int32_t i = 0; i < UI_ICON_CACHE_MAX_ENTRIES; i++) {
        if (!s_icon_cache[i].is_valid) {
            if (empty == NULL) empty = &s_icon_cache[i];
            continue;
        }
        if (strncmp(s_icon_cache[i].path, path, UI_ICON_PATH_MAX_LEN) == 0) {
            return &s_icon_cache[i];
        }
    }
    return empty;
}

// 按路径取缓存槽位（首次请求时现场从SD卡读取解码）。
// 成功返回槽位（entry->rgba 为 NULL 表示读取/解码失败的缓存结果）；缓存满且未命中返回 NULL。
static UI_Icon_Cache_Entry *ui_icon_cache_load(const char *path) {
    UI_Icon_Cache_Entry *entry = ui_icon_cache_lookup(path);
    if (entry == NULL) {
        return NULL;
    }
    // 首次请求该路径：从SD卡读取并解码为 RGBA 像素，缓存于 PSRAM
    if (!entry->is_valid) {
        uint8_t *file_buffer = NULL;
        size_t file_size = 0;
        entry->rgba = NULL;
        const bool read_ok = (platform_read_file_to_buffer(path, &file_buffer, &file_size) == 0);
        if (read_ok && file_buffer != NULL && file_size > 0) {
            entry->rgba = gfx_decode_image_rgba(file_buffer, (uint32_t)file_size, &entry->width, &entry->height);
        }
        if (file_buffer != NULL) {
            free(file_buffer);
        }
        if (!read_ok) {
            printf("[icon] read failed: %s\n", path);
        } else if (entry->rgba == NULL) {
            printf("[icon] decode failed: %s (%u bytes)\n", path, (unsigned)file_size);
        }
        strncpy(entry->path, path, UI_ICON_PATH_MAX_LEN - 1);
        entry->path[UI_ICON_PATH_MAX_LEN - 1] = '\0';
        entry->is_valid = 1; // 无论成败均占用槽位，避免重复访问SD卡
    }
    return entry;
}

int32_t ui_icon_get_size(const char *path, int32_t *out_width, int32_t *out_height) {
    if (path == NULL) {
        return -1;
    }
    UI_Icon_Cache_Entry *entry = ui_icon_cache_load(path);
    if (entry == NULL || entry->rgba == NULL) {
        return -1;
    }
    if (out_width != NULL)  *out_width = entry->width;
    if (out_height != NULL) *out_height = entry->height;
    return 0;
}

int32_t ui_icon_draw_rotated(Nano_GFX *gfx, const char *path, int32_t pivot_x, int32_t pivot_y, float angle_rad) {
    if (gfx == NULL || path == NULL) {
        return -1;
    }

    UI_Icon_Cache_Entry *entry = ui_icon_cache_load(path);
    if (entry == NULL || entry->rgba == NULL) {
        return -1;
    }

    const int32_t w = entry->width;
    const int32_t h = entry->height;
    const float s = sinf(angle_rad), c = cosf(angle_rad);

    // 贴图局部坐标系：枢轴 = 上缘中点，局部 x∈[-w/2, w/2)，y∈[0, h)
    // 正映射：screen = pivot + lx*(c, -s) + ly*(s, c)（局部竖直轴对齐旋转方向）
    // 先旋转四角求目标包围盒，并裁剪到屏幕
    const float corner_lx[4] = {-w / 2.0f, w / 2.0f, -w / 2.0f, w / 2.0f};
    const float corner_ly[4] = {0.0f, 0.0f, (float)h, (float)h};
    float min_x = 0.0f, max_x = 0.0f, min_y = 0.0f, max_y = 0.0f;
    for (int32_t i = 0; i < 4; i++) {
        float rx = corner_lx[i] * c + corner_ly[i] * s;
        float ry = -corner_lx[i] * s + corner_ly[i] * c;
        if (i == 0 || rx < min_x) min_x = rx;
        if (i == 0 || rx > max_x) max_x = rx;
        if (i == 0 || ry < min_y) min_y = ry;
        if (i == 0 || ry > max_y) max_y = ry;
    }
    int32_t x0 = pivot_x + (int32_t)min_x;
    int32_t x1 = pivot_x + (int32_t)max_x + 1;
    int32_t y0 = pivot_y + (int32_t)min_y;
    int32_t y1 = pivot_y + (int32_t)max_y + 1;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (int32_t)gfx->width)  x1 = (int32_t)gfx->width;
    if (y1 > (int32_t)gfx->height) y1 = (int32_t)gfx->height;

    // 逆映射逐像素采样（最近邻）+ alpha 混合
    for (int32_t y = y0; y < y1; y++) {
        float dy = (float)(y - pivot_y);
        for (int32_t x = x0; x < x1; x++) {
            float dx = (float)(x - pivot_x);
            // 逆旋转：lx = dx*c - dy*s；ly = dx*s + dy*c
            int32_t sx = (int32_t)(dx * c - dy * s + w / 2.0f);
            int32_t sy = (int32_t)(dx * s + dy * c);
            if (sx < 0 || sx >= w || sy < 0 || sy >= h) continue;
            uint32_t src_idx = ((uint32_t)sy * (uint32_t)w + (uint32_t)sx) * 4;
            if (entry->rgba[src_idx + 3] == 0) continue;
            gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y,
                entry->rgba[src_idx], entry->rgba[src_idx + 1], entry->rgba[src_idx + 2], entry->rgba[src_idx + 3]);
        }
    }
    return 0;
}

int32_t ui_icon_draw_centered_clip(Nano_GFX *gfx, const char *path, int32_t cx, int32_t cy,
    int32_t clip_x, int32_t clip_y, int32_t clip_width, int32_t clip_height) {
    if (gfx == NULL || path == NULL) {
        return -1;
    }

    UI_Icon_Cache_Entry *entry = ui_icon_cache_load(path);
    if (entry == NULL) {
        return -1; // 缓存满且未命中：放弃绘制
    }
    if (entry->rgba == NULL) {
        return -1; // 缓存的失败结果：不绘制
    }

    // 图标左上角与目标矩形右/下边界
    int32_t x0 = cx - entry->width / 2;
    int32_t y0 = cy - entry->height / 2;
    int32_t x_begin = x0, y_begin = y0;
    int32_t x_end = x0 + entry->width;
    int32_t y_end = y0 + entry->height;

    // 与屏幕及调用方裁剪矩形求交（负坐标必须先夹到 0，否则 uint32 下会回绕写到界外）
    if (x_begin < 0) x_begin = 0;
    if (y_begin < 0) y_begin = 0;
    if (x_begin < clip_x) x_begin = clip_x;
    if (y_begin < clip_y) y_begin = clip_y;
    if (x_end > (int32_t)gfx->width)  x_end = (int32_t)gfx->width;
    if (y_end > (int32_t)gfx->height) y_end = (int32_t)gfx->height;
    if (x_end > clip_x + clip_width)  x_end = clip_x + clip_width;
    if (y_end > clip_y + clip_height) y_end = clip_y + clip_height;

    // 用缓存像素混合绘制（alpha 混合；源索引用相对图标左上角的偏移回算）
    for (int32_t y = y_begin; y < y_end; y++) {
        uint32_t src_row = (uint32_t)(y - y0) * (uint32_t)entry->width;
        for (int32_t x = x_begin; x < x_end; x++) {
            uint32_t src_idx = (src_row + (uint32_t)(x - x0)) * 4;
            gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y,
                entry->rgba[src_idx], entry->rgba[src_idx + 1], entry->rgba[src_idx + 2], entry->rgba[src_idx + 3]);
        }
    }
    return 0;
}

int32_t ui_icon_draw_centered(Nano_GFX *gfx, const char *path, int32_t cx, int32_t cy) {
    if (gfx == NULL || path == NULL) {
        return -1;
    }

    UI_Icon_Cache_Entry *entry = ui_icon_cache_load(path);
    if (entry == NULL) {
        return -1; // 缓存满且未命中：放弃绘制
    }

    if (entry->rgba == NULL) {
        return -1; // 缓存的失败结果：不绘制
    }

    // 用缓存像素混合绘制（与 gfx_draw_image_buffer 一致：alpha 混合，右/下边界裁剪）
    int32_t x0 = cx - entry->width / 2;
    int32_t y0 = cy - entry->height / 2;
    int32_t x_end = (x0 + entry->width > (int32_t)gfx->width) ? (int32_t)gfx->width : x0 + entry->width;
    int32_t y_end = (y0 + entry->height > (int32_t)gfx->height) ? (int32_t)gfx->height : y0 + entry->height;
    for (int32_t y = y0; y < y_end; y++) {
        for (int32_t x = x0; x < x_end; x++) {
            uint32_t src_idx = ((uint32_t)(y - y0) * (uint32_t)entry->width + (uint32_t)(x - x0)) * 4;
            gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y,
                entry->rgba[src_idx], entry->rgba[src_idx + 1], entry->rgba[src_idx + 2], entry->rgba[src_idx + 3]);
        }
    }
    return 0;
}

// -------------------------------------------------------------------------------
// 缩放 + 圆角绘制（主菜单相对布局用）
// -------------------------------------------------------------------------------
#define UI_ICON_ROUNDED_AA (4) // 每个像素 4x4 超采样求圆角覆盖率

// 点 (px, py) 是否落在 [0,w]x[0,h]、半径 r 的圆角矩形内（局部坐标）。
static int32_t ui_icon_round_rect_contains(float px, float py, float w, float h, float r) {
    if (px < 0.0f || py < 0.0f || px > w || py > h) {
        return 0;
    }
    float ccx = px;
    float ccy = py;
    if (ccx < r) ccx = r;
    else if (ccx > w - r) ccx = w - r;
    if (ccy < r) ccy = r;
    else if (ccy > h - r) ccy = h - r;
    const float dx = px - ccx;
    const float dy = py - ccy;
    return (dx * dx + dy * dy <= r * r) ? 1 : 0;
}

// 像素 (lx, ly) 的圆角覆盖率（0..255，4x4 超采样）
static uint8_t ui_icon_round_rect_coverage(int32_t lx, int32_t ly, int32_t w, int32_t h, int32_t r) {
    if (r <= 0) {
        return 255;
    }
    const float fw = (float)w;
    const float fh = (float)h;
    const float fr = (float)r;
    const float inv = 1.0f / (float)UI_ICON_ROUNDED_AA;
    int32_t hits = 0;
    for (int32_t sy = 0; sy < UI_ICON_ROUNDED_AA; sy++) {
        for (int32_t sx = 0; sx < UI_ICON_ROUNDED_AA; sx++) {
            const float px = (float)lx + ((float)sx + 0.5f) * inv;
            const float py = (float)ly + ((float)sy + 0.5f) * inv;
            if (ui_icon_round_rect_contains(px, py, fw, fh, fr)) {
                hits++;
            }
        }
    }
    return (uint8_t)((hits * 255 + (UI_ICON_ROUNDED_AA * UI_ICON_ROUNDED_AA) / 2)
        / (UI_ICON_ROUNDED_AA * UI_ICON_ROUNDED_AA));
}

int32_t ui_icon_draw_centered_scaled_clip(Nano_GFX *gfx, const char *path, int32_t cx, int32_t cy,
    int32_t dst_width, int32_t dst_height, int32_t corner_radius, const int32_t *clip) {
    if (gfx == NULL || path == NULL || dst_width <= 0 || dst_height <= 0) {
        return -1;
    }

    UI_Icon_Cache_Entry *entry = ui_icon_cache_load(path);
    if (entry == NULL || entry->rgba == NULL) {
        return -1;
    }

    int32_t x0 = cx - dst_width / 2;
    int32_t y0 = cy - dst_height / 2;
    int32_t x_begin = x0, y_begin = y0;
    int32_t x_end = x0 + dst_width;
    int32_t y_end = y0 + dst_height;

    int32_t clip_x = 0, clip_y = 0;
    int32_t clip_w = (int32_t)gfx->width, clip_h = (int32_t)gfx->height;
    if (clip != NULL) {
        clip_x = clip[0]; clip_y = clip[1]; clip_w = clip[2]; clip_h = clip[3];
    }

    // 与屏幕及调用方裁剪矩形求交（负坐标先夹到 0，避免 uint32 回绕）
    if (x_begin < 0) x_begin = 0;
    if (y_begin < 0) y_begin = 0;
    if (x_begin < clip_x) x_begin = clip_x;
    if (y_begin < clip_y) y_begin = clip_y;
    if (x_end > (int32_t)gfx->width) x_end = (int32_t)gfx->width;
    if (y_end > (int32_t)gfx->height) y_end = (int32_t)gfx->height;
    if (x_end > clip_x + clip_w) x_end = clip_x + clip_w;
    if (y_end > clip_y + clip_h) y_end = clip_y + clip_h;
    if (x_begin >= x_end || y_begin >= y_end) {
        return 0; // 完全在可视区外
    }

    int32_t radius = corner_radius;
    if (radius < 0) radius = 0;
    if (radius > dst_width / 2) radius = dst_width / 2;
    if (radius > dst_height / 2) radius = dst_height / 2;

    const int32_t exact = (entry->width == dst_width && entry->height == dst_height);
    const float scale_x = (float)entry->width / (float)dst_width;
    const float scale_y = (float)entry->height / (float)dst_height;
    const int32_t src_w = entry->width;
    const int32_t src_h = entry->height;

    for (int32_t y = y_begin; y < y_end; y++) {
        const int32_t ly = y - y0;
        for (int32_t x = x_begin; x < x_end; x++) {
            const int32_t lx = x - x0;

            // 圆角遮罩：只对四角方块逐像素求覆盖率，直边/中部直接满覆盖
            uint8_t cov = 255;
            if (radius > 0 &&
                ((lx < radius && ly < radius) || (lx >= dst_width - radius && ly < radius) ||
                 (lx < radius && ly >= dst_height - radius) ||
                 (lx >= dst_width - radius && ly >= dst_height - radius))) {
                cov = ui_icon_round_rect_coverage(lx, ly, dst_width, dst_height, radius);
                if (cov == 0) {
                    continue;
                }
            }

            uint8_t r, g, b, a;
            if (exact) {
                const uint32_t src_idx = ((uint32_t)ly * (uint32_t)src_w + (uint32_t)lx) * 4;
                r = entry->rgba[src_idx];
                g = entry->rgba[src_idx + 1];
                b = entry->rgba[src_idx + 2];
                a = entry->rgba[src_idx + 3];
            }
            else {
                // 目标像素中心映射回源坐标（像素中心 -0.5）
                const float sx = ((float)lx + 0.5f) * scale_x - 0.5f;
                const float sy = ((float)ly + 0.5f) * scale_y - 0.5f;
                int32_t ix0 = (int32_t)floorf(sx);
                int32_t iy0 = (int32_t)floorf(sy);
                const float fx = sx - (float)ix0;
                const float fy = sy - (float)iy0;
                int32_t ix1 = ix0 + 1;
                int32_t iy1 = iy0 + 1;
                if (ix0 < 0) ix0 = 0;
                if (ix0 >= src_w) ix0 = src_w - 1;
                if (ix1 < 0) ix1 = 0;
                if (ix1 >= src_w) ix1 = src_w - 1;
                if (iy0 < 0) iy0 = 0;
                if (iy0 >= src_h) iy0 = src_h - 1;
                if (iy1 < 0) iy1 = 0;
                if (iy1 >= src_h) iy1 = src_h - 1;

                const uint32_t i00 = ((uint32_t)iy0 * (uint32_t)src_w + (uint32_t)ix0) * 4;
                const uint32_t i10 = ((uint32_t)iy0 * (uint32_t)src_w + (uint32_t)ix1) * 4;
                const uint32_t i01 = ((uint32_t)iy1 * (uint32_t)src_w + (uint32_t)ix0) * 4;
                const uint32_t i11 = ((uint32_t)iy1 * (uint32_t)src_w + (uint32_t)ix1) * 4;

                // 预乘 alpha 双线性：避免透明像素的 RGB 渗到边缘形成黑边
                const float w00 = (1.0f - fx) * (1.0f - fy);
                const float w10 = fx * (1.0f - fy);
                const float w01 = (1.0f - fx) * fy;
                const float w11 = fx * fy;
                const float a00 = (float)entry->rgba[i00 + 3] / 255.0f;
                const float a10 = (float)entry->rgba[i10 + 3] / 255.0f;
                const float a01 = (float)entry->rgba[i01 + 3] / 255.0f;
                const float a11 = (float)entry->rgba[i11 + 3] / 255.0f;
                const float af = a00 * w00 + a10 * w10 + a01 * w01 + a11 * w11;
                if (af <= 0.0f) {
                    continue;
                }
                const float rf = ((float)entry->rgba[i00] * a00 * w00 + (float)entry->rgba[i10] * a10 * w10 +
                                  (float)entry->rgba[i01] * a01 * w01 + (float)entry->rgba[i11] * a11 * w11) / af;
                const float gf = ((float)entry->rgba[i00 + 1] * a00 * w00 + (float)entry->rgba[i10 + 1] * a10 * w10 +
                                  (float)entry->rgba[i01 + 1] * a01 * w01 + (float)entry->rgba[i11 + 1] * a11 * w11) / af;
                const float bf = ((float)entry->rgba[i00 + 2] * a00 * w00 + (float)entry->rgba[i10 + 2] * a10 * w10 +
                                  (float)entry->rgba[i01 + 2] * a01 * w01 + (float)entry->rgba[i11 + 2] * a11 * w11) / af;
                r = (uint8_t)(rf + 0.5f);
                g = (uint8_t)(gf + 0.5f);
                b = (uint8_t)(bf + 0.5f);
                a = (uint8_t)(af * 255.0f + 0.5f);
            }

            if (cov != 255) {
                a = (uint8_t)(((uint32_t)a * (uint32_t)cov + 127u) / 255u);
            }
            if (a != 0) {
                gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y, r, g, b, a);
            }
        }
    }
    return 0;
}
