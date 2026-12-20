#include "graphics.h"

#include <stdbool.h>

#include "hal_display.h"
#include "hal_fs.h"
#include "hal_os.h"

#include "glyph.h"
#include "gfx_font_ttf.h"
#include "font_scale.h"

// 注意：glyph_12.h / glyph_16.h 为自动生成的字模库，内部符号相互冲突，
// 不直接包含于此；对它们的访问经由 gfx_font_12.c / gfx_font_16.c 提供的
// gfx_font_12_get_glyph / gfx_font_16_get_glyph 包装函数。

// 刷新互斥由 HAL 提供；桌面/WASM 为线程安全或无操作实现。
static platform_mutex_handle_t gfx_refresh_mutex = NULL;

#define GFX_SEM_INIT do { \
    if (gfx_refresh_mutex == NULL) { \
        (void)platform_mutex_create(&gfx_refresh_mutex); \
    } \
} while (0);

#define GFX_SEM_TAKE   platform_mutex_lock(gfx_refresh_mutex);
#define GFX_SEM_GIVE   platform_mutex_unlock(gfx_refresh_mutex);

// B3：热路径函数由 HAL 放入平台的高速执行内存（ESP32 为 IRAM）。


// 图像缓存项结构
typedef struct {
    char path[256];           // 图像路径（key）
    uint8_t *data;            // resize 后的图像数据（RGB888）
    uint32_t width;           // 图像宽度
    uint32_t height;          // 图像高度
    uint8_t valid;            // 此项是否有效
} ImageCacheEntry;

// 图像缓存数组（简单的固定大小缓存，LRU 淘汰）
static ImageCacheEntry s_image_cache[GFX_IMAGE_CACHE_SIZE];
static uint8_t s_cache_initialized = 0;

// 初始化缓存
static void init_image_cache(void) {
    if (s_cache_initialized) return;
    for (int i = 0; i < GFX_IMAGE_CACHE_SIZE; i++) {
        s_image_cache[i].path[0] = '\0';
        s_image_cache[i].data = NULL;
        s_image_cache[i].width = 0;
        s_image_cache[i].height = 0;
        s_image_cache[i].valid = 0;
    }
    s_cache_initialized = 1;
}

// 在缓存中查找图像，返回缓存项指针，未找到返回 NULL
static ImageCacheEntry* find_in_cache(const char *img_path, uint32_t width, uint32_t height) {
    for (int i = 0; i < GFX_IMAGE_CACHE_SIZE; i++) {
        if (s_image_cache[i].valid && 
            strcmp(s_image_cache[i].path, img_path) == 0 &&
            s_image_cache[i].width == width &&
            s_image_cache[i].height == height) {
            return &s_image_cache[i];
        }
    }
    return NULL;
}

// 将图像存入缓存（使用简单的 LRU 策略：将命中项移到最前，新项插入最前，淘汰最后）
static void add_to_cache(const char *img_path, uint8_t *data, uint32_t width, uint32_t height) {
    // 首先检查是否已存在（可能是 force_fetch 情况）
    ImageCacheEntry *existing = find_in_cache(img_path, width, height);
    if (existing) {
        // 更新现有缓存项的数据
        free(existing->data);
        existing->data = data;
        // 移到最前面（LRU）
        ImageCacheEntry temp = *existing;
        int idx = (int)(existing - s_image_cache);
        for (int i = idx; i > 0; i--) {
            s_image_cache[i] = s_image_cache[i - 1];
        }
        s_image_cache[0] = temp;
        return;
    }

    // 淘汰最后一个缓存项（如果已满）
    if (s_image_cache[GFX_IMAGE_CACHE_SIZE - 1].valid) {
        free(s_image_cache[GFX_IMAGE_CACHE_SIZE - 1].data);
    }

    // 将现有项后移
    for (int i = GFX_IMAGE_CACHE_SIZE - 1; i > 0; i--) {
        s_image_cache[i] = s_image_cache[i - 1];
    }

    // 新项插入最前
    s_image_cache[0].valid = 1;
    strncpy(s_image_cache[0].path, img_path, sizeof(s_image_cache[0].path) - 1);
    s_image_cache[0].path[sizeof(s_image_cache[0].path) - 1] = '\0';
    s_image_cache[0].data = data;
    s_image_cache[0].width = width;
    s_image_cache[0].height = height;
}




static inline uint16_t rgb888_to_rgb565(uint8_t r, uint8_t g, uint8_t b) {
    // 方法1
    return ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3);

    // 方法2
    // uint8_t r5 = (r >= 252) ? 31 : (r + 4) >> 3;
    // uint8_t g6 = (g >= 254) ? 63 : (g + 2) >> 2;
    // uint8_t b5 = (b >= 252) ? 31 : (b + 4) >> 3;
    // return (r5 << 11) | (g6 << 5) | b5;

    // 方法3
    // uint8_t r5 = (r * 31 + 127) / 255;  // 0→0, 255→31，中间均匀分布
    // uint8_t g6 = (g * 63 + 127) / 255;  // 0→0, 255→63
    // uint8_t b5 = (b * 31 + 127) / 255;
    // return (r5 << 11) | (g6 << 5) | b5;
}

// #define RGB565_R(v) ((uint8_t)(((uint16_t)(v) & 0xF800) >> 8))
// #define RGB565_G(v) ((uint8_t)(((uint16_t)(v) & 0x07E0) >> 3))
// #define RGB565_B(v) ((uint8_t)(((uint16_t)(v) & 0x001F) << 3))

static inline uint8_t RGB565_R(uint16_t c) {
    uint8_t r = (c >> 11) & 0x1F;
    return (r << 3) | (r >> 2);
}

static inline uint8_t RGB565_G(uint16_t c) {
    uint8_t g = (c >> 5) & 0x3F;
    return (g << 2) | (g >> 4);
}

static inline uint8_t RGB565_B(uint16_t c) {
    uint8_t b = c & 0x1F;
    return (b << 3) | (b >> 2);
}

/*
static void convert_rgb888_to_rgb565(uint8_t *rgb888, uint16_t *rgb565, int width, int height) {
    uint8_t *p = rgb888;
    uint16_t *out = rgb565;
    for (int i = 0; i < width * height; i++) {
        uint8_t r = p[0];
        uint8_t g = p[1];
        uint8_t b = p[2];
        *out++ = rgb888_to_rgb565(r, g, b);
        p += 3;
    }
}

static void convert_rgb565_to_rgb888(uint16_t *rgb565, uint8_t *rgb888, int width, int height) {
    uint16_t *p = rgb565;
    uint8_t *out = rgb888;
    for (int i = 0; i < width * height; i++) {
        uint16_t v = p[i];
        *out++ = RGB565_R(v);
        *out++ = RGB565_G(v);
        *out++ = RGB565_B(v);
    }
}
*/

void convert_rgb888_to_rgb565_double(Nano_GFX *gfx, uint8_t *rgb888, int32_t width, int32_t height) {
    uint8_t *p = rgb888;
    gfx_mark_dirty_full(gfx); // 整帧直写上/下半屏缓冲（玲珑仪），置全屏脏
    uint32_t half_height = gfx->height / 2;
    for (int32_t y = 0; y < height; y++) {
        uint16_t *out;
        uint32_t row_offset;
        if (y < (int32_t)half_height) {
            out = gfx->frame_buffer_rgb565_top;
            row_offset = y * gfx->width;
        } else {
            out = gfx->frame_buffer_rgb565_bottom;
            row_offset = (y - half_height) * gfx->width;
        }
        for (int32_t x = 0; x < width; x++) {
            uint8_t r = p[0];
            uint8_t g = p[1];
            uint8_t b = p[2];
            out[row_offset + x] = rgb888_to_rgb565(r, g, b);
            p += 3;
        }
    }
}

void gfx_test(Nano_GFX *gfx) {
    int32_t width = gfx->width;
    int32_t height = gfx->height;
    for (int32_t x = 0; x < width; x++) {
        float t = (float)x / (float)width;
        uint8_t r = (uint8_t)floorf(t * 256.0f);
        uint8_t g = (uint8_t)floorf(t * 256.0f);
        uint8_t b = (uint8_t)floorf(t * 256.0f);
        gfx_draw_line(gfx, x, 0, x, 59, r, g, b, 1);
        gfx_draw_line(gfx, x, 60, x, 119, r, 0, 0, 1);
        gfx_draw_line(gfx, x, 120, x, 179, 0, g, 0, 1);
        gfx_draw_line(gfx, x, 180, x, 239, 0, 0, b, 1);
    }
}

static uint16_t* gfx_rgb565_ptr_double(Nano_GFX *gfx, uint32_t x, uint32_t y, uint32_t *offset) {
    uint32_t half_height = gfx->height / 2;
    if (y < half_height) {
        *offset = y * gfx->width + x;
        return gfx->frame_buffer_rgb565_top;
    } else {
        *offset = (y - half_height) * gfx->width + x;
        return gfx->frame_buffer_rgb565_bottom;
    }
}

static uint16_t* gfx_rgb565_ptr_single(Nano_GFX *gfx, uint32_t x, uint32_t y, uint32_t *offset) {
    *offset = y * gfx->width + x;
    return gfx->frame_buffer_rgb565;
}

// ============================ 脏区域管理（A1 局部推帧） ============================
// 自上次 gfx_refresh 推帧以来被修改像素的包围盒，见 graphics.h 字段注释。
// 图形层所有写路径（像素函数/快路径/memcpy 类整帧操作）内部自动维护；
// 绕过图形层直写帧缓冲的模块（ui_ripple 行指针直写）须自行 gfx_mark_dirty*。
// 注意：Core1 忙提示（.ino loop 中 STATE_LINGLONG 的 gfx_draw_busy +
// gfx_refresh）也会读写脏区字段，与 Core0 的累积非原子——但该场景下 Core0 下一帧
// 必为全屏重绘（玲珑仪整帧转换置全屏脏），竞争后果有界，可接受。

// 将 [x0,x1) x [y0,y1) 并入脏区（自动裁剪到屏幕；空区间忽略）
static inline void gfx_dirty_expand(Nano_GFX *gfx, int32_t x0, int32_t y0, int32_t x1, int32_t y1) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (int32_t)gfx->width)  x1 = (int32_t)gfx->width;
    if (y1 > (int32_t)gfx->height) y1 = (int32_t)gfx->height;
    if (x1 <= x0 || y1 <= y0) return;
    if (!gfx->dirty_valid) {
        gfx->dirty_x0 = x0; gfx->dirty_y0 = y0;
        gfx->dirty_x1 = x1; gfx->dirty_y1 = y1;
        gfx->dirty_valid = 1;
    } else {
        if (x0 < gfx->dirty_x0) gfx->dirty_x0 = x0;
        if (y0 < gfx->dirty_y0) gfx->dirty_y0 = y0;
        if (x1 > gfx->dirty_x1) gfx->dirty_x1 = x1;
        if (y1 > gfx->dirty_y1) gfx->dirty_y1 = y1;
    }
}

void gfx_mark_dirty(Nano_GFX *gfx, int32_t x, int32_t y, int32_t width, int32_t height) {
    gfx_dirty_expand(gfx, x, y, x + width, y + height);
}

void gfx_mark_dirty_full(Nano_GFX *gfx) {
    gfx->dirty_x0 = 0;
    gfx->dirty_y0 = 0;
    gfx->dirty_x1 = (int32_t)gfx->width;
    gfx->dirty_y1 = (int32_t)gfx->height;
    gfx->dirty_valid = 1;
}

// 前向声明：高性能水平线填充（定义在文件后部，B1 快路径提前引用；
// IRAM_ATTR 只标在定义处——前向声明带段属性会与定义冲突告警）
static inline void gfx_fill_hline_fast(Nano_GFX *gfx, int32_t x_start, int32_t x_end, int32_t y,
    uint8_t r, uint8_t g, uint8_t b, uint8_t mode);

void gfx_init(Nano_GFX *gfx, uint32_t width, uint32_t height, uint32_t color_mode) {
    gfx->color_mode = color_mode;
    gfx->width = width;
    gfx->height = height;
    
    if (!gfx->is_double_buffer) {
        if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
            gfx->frame_buffer_rgb888 = (uint8_t *)platform_calloc(width * height * 3, sizeof(uint8_t));
        }
        else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
            gfx->frame_buffer_rgb565 = (uint16_t *)platform_calloc(width * height, sizeof(uint16_t));
            gfx->frame_buffer_rgb565_top = gfx->frame_buffer_rgb565;
            gfx->frame_buffer_rgb565_bottom = gfx->frame_buffer_rgb565;
            gfx->rgb565_access = gfx_rgb565_ptr_single;
            // NOTE 仅供测试
            // gfx->frame_buffer_rgb888 = (uint8_t *)platform_calloc(width * height * 3, sizeof(uint8_t));
        }
        else return;
    } else {
        if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
            gfx->rgb565_access = gfx_rgb565_ptr_double;
        }
    }
    
    display_hal_init();

    // 裁剪矩形默认整屏（不裁剪）
    gfx->clip_x0 = 0;
    gfx->clip_y0 = 0;
    gfx->clip_x1 = (int32_t)width;
    gfx->clip_y1 = (int32_t)height;

    // 脏区初始为全屏（首次 gfx_refresh 整屏推帧；Nano_GFX 字段变更须同步此处）
    gfx_mark_dirty_full(gfx);

    GFX_SEM_INIT

}


void gfx_close(Nano_GFX *gfx) {
    // display_hal_close();
}

// 裁剪矩形（见 graphics.h）：设置后与屏幕范围求交；调用方须成对使用并及时 gfx_reset_clip
void gfx_set_clip(Nano_GFX *gfx, int32_t x, int32_t y, int32_t width, int32_t height) {
    int32_t x0 = x, y0 = y, x1 = x + width, y1 = y + height;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (int32_t)gfx->width)  x1 = (int32_t)gfx->width;
    if (y1 > (int32_t)gfx->height) y1 = (int32_t)gfx->height;
    if (x1 < x0) x1 = x0;
    if (y1 < y0) y1 = y0;
    gfx->clip_x0 = x0;
    gfx->clip_y0 = y0;
    gfx->clip_x1 = x1;
    gfx->clip_y1 = y1;
}

void gfx_reset_clip(Nano_GFX *gfx) {
    gfx->clip_x0 = 0;
    gfx->clip_y0 = 0;
    gfx->clip_x1 = (int32_t)gfx->width;
    gfx->clip_y1 = (int32_t)gfx->height;
}


// gfx_refresh 前置/后置钩子（见 graphics.h；暂无用户，作为图形层通用设施保留）
static GFX_Refresh_Hook gfx_pre_refresh_hook = NULL;
static GFX_Refresh_Hook gfx_post_refresh_hook = NULL;

void gfx_set_refresh_hook(GFX_Refresh_Hook pre_hook, GFX_Refresh_Hook post_hook) {
    gfx_pre_refresh_hook = pre_hook;
    gfx_post_refresh_hook = post_hook;
}

void gfx_refresh(Nano_GFX *gfx) {

    GFX_SEM_TAKE

    if (gfx_pre_refresh_hook != NULL) {
        gfx_pre_refresh_hook(gfx);
    }

    // A1 局部推帧：只推送脏区包围盒（推屏后复位）。无脏区时跳过推屏——
    // 事件驱动状态下未重绘的冗余 gfx_refresh 调用不再有 SPI 开销。
    // 注意：pre 钩子若在帧缓冲上叠加绘制（经 gfx API 会正确扩脏），post 钩子若直接覆写
    // 帧缓冲，须自行 gfx_mark_dirty* 保证下一帧覆盖其痕迹。
    if (gfx->dirty_valid) {
        uint32_t dx0 = (uint32_t)gfx->dirty_x0;
        uint32_t dy0 = (uint32_t)gfx->dirty_y0;
        uint32_t dw  = (uint32_t)(gfx->dirty_x1 - gfx->dirty_x0);
        uint32_t dh  = (uint32_t)(gfx->dirty_y1 - gfx->dirty_y0);
        if (gfx->is_double_buffer) {
            display_hal_refresh_rgb565_double(gfx->frame_buffer_rgb565_top, gfx->frame_buffer_rgb565_bottom, gfx->width, gfx->height, dx0, dy0, dw, dh);
        } else {
            if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
                display_hal_refresh(gfx->frame_buffer_rgb888, gfx->width, gfx->height, dx0, dy0, dw, dh);
            }
            else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
                display_hal_refresh_rgb565(gfx->frame_buffer_rgb565, gfx->width, gfx->height, dx0, dy0, dw, dh);
            }
        }
        gfx->dirty_valid = 0;
    }

    if (gfx_post_refresh_hook != NULL) {
        gfx_post_refresh_hook(gfx);
    }

    GFX_SEM_GIVE

}

// ===============================================================================
// 帧缓冲整帧快照 / 恢复 / 交叉叠化（布局细节封装于此）
//
// 双缓冲 RGB565 是**上下两个半屏**（不是两个整帧页面），必须逐行走 rgb565_access，
// 不能把 frame_buffer_rgb565 当成连续整帧；RGB888 是连续整帧。
// ===============================================================================

uint32_t gfx_frame_snapshot_bytes(Nano_GFX *gfx) {
    if (gfx == NULL) return 0;
    if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        return gfx->width * gfx->height * (uint32_t)sizeof(uint16_t);
    }
    if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        return gfx->width * gfx->height * 3u;
    }
    return 0;   // 二值等模式不支持整帧混合
}

void gfx_frame_snapshot(Nano_GFX *gfx, void *dst) {
    if (gfx == NULL || dst == NULL) return;
    if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint8_t *out = (uint8_t *)dst;
        size_t row_bytes = (size_t)gfx->width * sizeof(uint16_t);
        for (uint32_t y = 0; y < gfx->height; y++) {
            uint32_t off = 0;
            uint16_t *fb = gfx->rgb565_access(gfx, 0, y, &off);
            memcpy(out + (size_t)y * row_bytes, fb + off, row_bytes);
        }
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        memcpy(dst, gfx->frame_buffer_rgb888, (size_t)gfx->width * gfx->height * 3u);
    }
}

void gfx_frame_restore(Nano_GFX *gfx, const void *src) {
    if (gfx == NULL || src == NULL) return;
    if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        const uint8_t *in = (const uint8_t *)src;
        size_t row_bytes = (size_t)gfx->width * sizeof(uint16_t);
        for (uint32_t y = 0; y < gfx->height; y++) {
            uint32_t off = 0;
            uint16_t *fb = gfx->rgb565_access(gfx, 0, y, &off);
            memcpy(fb + off, in + (size_t)y * row_bytes, row_bytes);
        }
        gfx_mark_dirty_full(gfx);
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        memcpy(gfx->frame_buffer_rgb888, src, (size_t)gfx->width * gfx->height * 3u);
        gfx_mark_dirty_full(gfx);
    }
}

// 单通道线性混合（x*(1-a) + y*a，a=0..255）。除数是常量 255，编译器会转成乘+移位。
static inline uint32_t gfx_blend_channel(uint32_t x, uint32_t y, uint32_t ia, uint32_t a) {
    return (x * ia + y * a + 127u) / 255u;
}

void gfx_frame_blend(Nano_GFX *gfx, const void *a, const void *b, uint8_t alpha) {
    if (gfx == NULL || a == NULL || b == NULL) return;
    if (alpha == 0)   { gfx_frame_restore(gfx, a); return; }
    if (alpha == 255) { gfx_frame_restore(gfx, b); return; }

    uint32_t ia = 255u - (uint32_t)alpha;
    uint32_t av = (uint32_t)alpha;

    if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        const uint16_t *pa = (const uint16_t *)a;
        const uint16_t *pb = (const uint16_t *)b;
        for (uint32_t y = 0; y < gfx->height; y++) {
            uint32_t off = 0;
            uint16_t *dst = gfx->rgb565_access(gfx, 0, y, &off);
            const uint16_t *ra = pa + (size_t)y * gfx->width;
            const uint16_t *rb = pb + (size_t)y * gfx->width;
            for (uint32_t x = 0; x < gfx->width; x++) {
                uint16_t va = ra[x];
                uint16_t vb = rb[x];
                uint32_t r = gfx_blend_channel((va >> 11) & 0x1Fu, (vb >> 11) & 0x1Fu, ia, av);
                uint32_t g = gfx_blend_channel((va >> 5) & 0x3Fu, (vb >> 5) & 0x3Fu, ia, av);
                uint32_t bl = gfx_blend_channel(va & 0x1Fu, vb & 0x1Fu, ia, av);
                dst[off + x] = (uint16_t)((r << 11) | (g << 5) | bl);
            }
        }
        gfx_mark_dirty_full(gfx);
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        const uint8_t *pa = (const uint8_t *)a;
        const uint8_t *pb = (const uint8_t *)b;
        uint8_t *dst = gfx->frame_buffer_rgb888;
        size_t n = (size_t)gfx->width * gfx->height * 3u;
        for (size_t i = 0; i < n; i++) {
            dst[i] = (uint8_t)gfx_blend_channel(pa[i], pb[i], ia, av);
        }
        gfx_mark_dirty_full(gfx);
    }
}

// 将一幅与帧缓冲同尺寸的 RGB565 帧整体写入帧缓冲
// （RGB565 单/双缓冲按布局直拷；RGB888 逐像素转换；布局细节封装于图形层）
void gfx_blit_rgb565(Nano_GFX *gfx, const uint16_t *src) {
    if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        for (uint32_t y = 0; y < gfx->height; y++) {
            uint32_t off = 0;
            uint16_t *fb = gfx->rgb565_access(gfx, 0, y, &off);
            memcpy(fb + off, src + y * gfx->width, gfx->width * sizeof(uint16_t));
        }
        gfx_mark_dirty_full(gfx);
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        uint8_t *dst = gfx->frame_buffer_rgb888;
        uint32_t n = gfx->width * gfx->height;
        for (uint32_t i = 0; i < n; i++) {
            uint16_t v = src[i];
            dst[i * 3]     = RGB565_R(v);
            dst[i * 3 + 1] = RGB565_G(v);
            dst[i * 3 + 2] = RGB565_B(v);
        }
        // 整帧被覆写，必须标脏（此前缺失导致 RGB888 平台上 blit 内容永不上屏，
        // 如 Linux/fb 目标的水池黑屏；RGB565 分支上方已有同样调用）
        gfx_mark_dirty_full(gfx);
    }
}

// 以 RGB565 像素值写单个像素（RGB565 单/双缓冲直写；RGB888 转换；供增量渲染按像素回写）
void gfx_write_pixel_rgb565(Nano_GFX *gfx, uint32_t x, uint32_t y, uint16_t v) {
    if (x >= gfx->width || y >= gfx->height) return;
    gfx_dirty_expand(gfx, (int32_t)x, (int32_t)y, (int32_t)x + 1, (int32_t)y + 1);
    if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint32_t off = 0;
        uint16_t *fb = gfx->rgb565_access(gfx, x, y, &off);
        fb[off] = v;
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        uint8_t *dst = gfx->frame_buffer_rgb888 + (y * gfx->width + x) * 3;
        dst[0] = RGB565_R(v);
        dst[1] = RGB565_G(v);
        dst[2] = RGB565_B(v);
    }
}

// ===========================================================================
// 帧缓冲读回（只读；见 graphics.h 的说明）
// ===========================================================================

int32_t gfx_read_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y, uint8_t *out) {
    if (gfx == NULL || out == NULL) return -1;
    if (x >= gfx->width || y >= gfx->height) return -1;
    if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        const uint8_t *src = gfx->frame_buffer_rgb888 + ((size_t)y * gfx->width + x) * 3;
        out[0] = src[0];
        out[1] = src[1];
        out[2] = src[2];
        return 0;
    }
    if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint32_t off = 0;
        uint16_t *fb = gfx->rgb565_access(gfx, x, y, &off);
        if (fb == NULL) return -1;
        uint16_t v = fb[off];
        out[0] = RGB565_R(v);
        out[1] = RGB565_G(v);
        out[2] = RGB565_B(v);
        return 0;
    }
    return -1;   // 二值模式没有颜色可读
}

int32_t gfx_read_row(Nano_GFX *gfx, uint32_t y, uint8_t *out) {
    if (gfx == NULL || out == NULL) return -1;
    if (y >= gfx->height) return -1;
    for (uint32_t x = 0; x < gfx->width; x++) {
        if (gfx_read_pixel(gfx, x, y, out + (size_t)x * 3) != 0) return -1;
    }
    return 0;
}

// 将帧缓冲整体上移 rows 行（底部 rows 行内容保留，由调用方覆写）
void gfx_scroll_up(Nano_GFX *gfx, int32_t rows) {
    if (rows <= 0 || rows >= (int32_t)gfx->height) return;
    gfx_mark_dirty_full(gfx);

    if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint32_t row_bytes = gfx->width * sizeof(uint16_t);
        if (gfx->is_double_buffer) {
            uint32_t half = gfx->height / 2;
            if ((uint32_t)rows < half) {
                // 上下两半帧在逻辑上是连续整屏：滚动必须跨界衔接。
                // 1. 上半帧尾部 rows 行 ← 下半帧头部 rows 行（必须先于下半帧内移，避免被覆盖）
                memmove((uint8_t *)gfx->frame_buffer_rgb565_top + (half - rows) * row_bytes,
                        gfx->frame_buffer_rgb565_bottom, rows * row_bytes);
                // 2. 上半帧内部上移
                memmove(gfx->frame_buffer_rgb565_top,
                        (uint8_t *)gfx->frame_buffer_rgb565_top + rows * row_bytes,
                        (half - rows) * row_bytes);
                // 3. 下半帧内部上移
                memmove(gfx->frame_buffer_rgb565_bottom,
                        (uint8_t *)gfx->frame_buffer_rgb565_bottom + rows * row_bytes,
                        (half - rows) * row_bytes);
            }
        }
        else if (gfx->frame_buffer_rgb565) {
            memmove(gfx->frame_buffer_rgb565,
                    (uint8_t *)gfx->frame_buffer_rgb565 + rows * row_bytes,
                    (gfx->height - rows) * row_bytes);
        }
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        uint32_t row_bytes = gfx->width * 3;
        memmove(gfx->frame_buffer_rgb888,
                (uint8_t *)gfx->frame_buffer_rgb888 + rows * row_bytes,
                (gfx->height - rows) * row_bytes);
    }
}

// 设置屏幕亮度(0-255)
void gfx_set_brightness(Nano_GFX *gfx, int32_t brightness) {
    display_set_brightness(brightness % 256);
}

// 清屏函数
void gfx_clear(Nano_GFX *gfx) {
    gfx_mark_dirty_full(gfx);
    if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        memset(gfx->frame_buffer_rgb888, 0, gfx->width * gfx->height * 3);
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        if (gfx->is_double_buffer) {
            uint32_t half_height = gfx->height / 2;
            uint32_t top_pixels = gfx->width * half_height;
            uint32_t bottom_pixels = gfx->width * (gfx->height - half_height);
            if (gfx->frame_buffer_rgb565_top) memset(gfx->frame_buffer_rgb565_top, 0, top_pixels * sizeof(uint16_t));
            if (gfx->frame_buffer_rgb565_bottom) memset(gfx->frame_buffer_rgb565_bottom, 0, bottom_pixels * sizeof(uint16_t));
        } else {
            memset(gfx->frame_buffer_rgb565, 0, gfx->width * gfx->height * sizeof(uint16_t));
        }
    }
    gfx_refresh(gfx);
}

// 清屏函数
void gfx_soft_clear(Nano_GFX *gfx) {
    gfx_mark_dirty_full(gfx);
    if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        memset(gfx->frame_buffer_rgb888, 0, gfx->width * gfx->height * 3);
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        if (gfx->is_double_buffer) {
            uint32_t half_height = gfx->height / 2;
            uint32_t top_pixels = gfx->width * half_height;
            uint32_t bottom_pixels = gfx->width * (gfx->height - half_height);
            if (gfx->frame_buffer_rgb565_top) memset(gfx->frame_buffer_rgb565_top, 0, top_pixels * sizeof(uint16_t));
            if (gfx->frame_buffer_rgb565_bottom) memset(gfx->frame_buffer_rgb565_bottom, 0, bottom_pixels * sizeof(uint16_t));
        } else {
            memset(gfx->frame_buffer_rgb565, 0, gfx->width * gfx->height * sizeof(uint16_t));
        }
    }
}

// 用纯白色填充整个屏幕
void gfx_fill_white(Nano_GFX *gfx) {
    gfx_mark_dirty_full(gfx);
    if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        memset(gfx->frame_buffer_rgb888, 255, gfx->width * gfx->height * 3);
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        if (gfx->is_double_buffer) {
            uint32_t half_height = gfx->height / 2;
            uint32_t top_pixels = gfx->width * half_height;
            uint32_t bottom_pixels = gfx->width * (gfx->height - half_height);
            if (gfx->frame_buffer_rgb565_top) memset(gfx->frame_buffer_rgb565_top, 0xFF, top_pixels * sizeof(uint16_t));
            if (gfx->frame_buffer_rgb565_bottom) memset(gfx->frame_buffer_rgb565_bottom, 0xFF, bottom_pixels * sizeof(uint16_t));
        } else {
            memset(gfx->frame_buffer_rgb565, 0xFF, gfx->width * gfx->height * sizeof(uint16_t));
        }
    }
}


void gfx_get_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y, uint8_t *r, uint8_t *g, uint8_t *b) {
    if (x < 0 || y < 0 || x >= gfx->width || y >= gfx->height) {
        *r = 0; *g = 0; *b = 0;
        return;
    }
    else {
        if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
            uint8_t *frame_buffer = gfx->frame_buffer_rgb888;
            uint32_t fb_width = gfx->width;
            uint32_t i = (y * fb_width + x) * 3;
            *r = frame_buffer[i+0];
            *g = frame_buffer[i+1];
            *b = frame_buffer[i+2];
        }
        else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
            uint32_t i;
            uint16_t *frame_buffer = gfx->rgb565_access(gfx, x, y, &i);
            uint16_t v = frame_buffer[i];
            *r = RGB565_R(v);
            *g = RGB565_G(v);
            *b = RGB565_B(v);
        }
    }
}

// 设置像素
inline void gfx_set_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b) {
    gfx_dirty_expand(gfx, (int32_t)x, (int32_t)y, (int32_t)x + 1, (int32_t)y + 1);
    if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        uint8_t *frame_buffer = gfx->frame_buffer_rgb888;
        uint32_t fb_width = gfx->width;
        uint32_t i = (y * fb_width + x) * 3;
        frame_buffer[ i ] = MIN(255, r);
        frame_buffer[i+1] = MIN(255, g);
        frame_buffer[i+2] = MIN(255, b);
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint32_t i;
        uint16_t *frame_buffer = gfx->rgb565_access(gfx, x, y, &i);
        frame_buffer[i] = rgb888_to_rgb565(MIN(255, r), MIN(255, g), MIN(255, b));
    }
}

// 叠加像素
inline void gfx_add_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b) {
    gfx_dirty_expand(gfx, (int32_t)x, (int32_t)y, (int32_t)x + 1, (int32_t)y + 1);
    if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        uint8_t *frame_buffer = gfx->frame_buffer_rgb888;
        uint32_t fb_width = gfx->width;
        uint32_t i = (y * fb_width + x) * 3;
        frame_buffer[ i ] = MIN(255, frame_buffer[ i ] + r);
        frame_buffer[i+1] = MIN(255, frame_buffer[i+1] + g);
        frame_buffer[i+2] = MIN(255, frame_buffer[i+2] + b);
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint32_t i;
        uint16_t *frame_buffer = gfx->rgb565_access(gfx, x, y, &i);
        uint16_t v = frame_buffer[i];
        frame_buffer[i] = rgb888_to_rgb565(
            MIN(255, RGB565_R(v) + r),
            MIN(255, RGB565_G(v) + g),
            MIN(255, RGB565_B(v) + b));
    }
}

// Alpha 混合像素
// a: 0=全透明(保留背景), 255=不透明(完全覆盖为前景色)
inline void gfx_blend_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    if (a == 0) return;
    gfx_dirty_expand(gfx, (int32_t)x, (int32_t)y, (int32_t)x + 1, (int32_t)y + 1);
    if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        uint8_t *frame_buffer = gfx->frame_buffer_rgb888;
        uint32_t fb_width = gfx->width;
        uint32_t i = (y * fb_width + x) * 3;
        if (a == 255) {
            frame_buffer[i]   = r;
            frame_buffer[i+1] = g;
            frame_buffer[i+2] = b;
        } else {
            uint16_t t = a;
            uint16_t inv_t = 255 - a;
            frame_buffer[i]   = (uint8_t)((t * r + inv_t * frame_buffer[i]   + 127) / 255);
            frame_buffer[i+1] = (uint8_t)((t * g + inv_t * frame_buffer[i+1] + 127) / 255);
            frame_buffer[i+2] = (uint8_t)((t * b + inv_t * frame_buffer[i+2] + 127) / 255);
        }
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint32_t i;
        uint16_t *frame_buffer = gfx->rgb565_access(gfx, x, y, &i);
        if (a == 255) {
            frame_buffer[i] = rgb888_to_rgb565(r, g, b);
        } else {
            uint16_t v = frame_buffer[i];
            uint16_t t = a;
            uint16_t inv_t = 255 - a;
            uint8_t br = RGB565_R(v);
            uint8_t bg = RGB565_G(v);
            uint8_t bb = RGB565_B(v);
            uint8_t nr = (uint8_t)((t * r + inv_t * br + 127) / 255);
            uint8_t ng = (uint8_t)((t * g + inv_t * bg + 127) / 255);
            uint8_t nb = (uint8_t)((t * b + inv_t * bb + 127) / 255);
            frame_buffer[i] = rgb888_to_rgb565(nr, ng, nb);
        }
    }
}

// 数乘像素
inline void gfx_scale_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y, float k) {
    gfx_dirty_expand(gfx, (int32_t)x, (int32_t)y, (int32_t)x + 1, (int32_t)y + 1);
    if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        uint8_t *frame_buffer = gfx->frame_buffer_rgb888;
        uint32_t fb_width = gfx->width;
        uint32_t i = (y * fb_width + x) * 3;
        frame_buffer[ i ] = MIN(255, (uint8_t)(k * (float)frame_buffer[ i ]));
        frame_buffer[i+1] = MIN(255, (uint8_t)(k * (float)frame_buffer[i+1]));
        frame_buffer[i+2] = MIN(255, (uint8_t)(k * (float)frame_buffer[i+2]));
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint32_t i;
        uint16_t *frame_buffer = gfx->rgb565_access(gfx, x, y, &i);
        uint16_t v = frame_buffer[i];
        frame_buffer[i] = rgb888_to_rgb565(
            MIN(255, (uint8_t)(k * (float)(RGB565_R(v)))),
            MIN(255, (uint8_t)(k * (float)(RGB565_G(v)))),
            MIN(255, (uint8_t)(k * (float)(RGB565_B(v)))));
    }
}

// Gamma 校正
void gfx_gamma(Nano_GFX *gfx, float gamma) {
    if (gamma <= 0.0f || gamma == 1.0f) return;
    gfx_mark_dirty_full(gfx);

    uint32_t fb_width = gfx->width;
    uint32_t fb_height = gfx->height;

    if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        uint8_t *frame_buffer = gfx->frame_buffer_rgb888;
        if (!frame_buffer) return;
        uint32_t n = fb_width * fb_height * 3;
        for (uint32_t i = 0; i < n; i++) {
            float v = frame_buffer[i] / 255.0f;
            float c = powf(v, gamma) * 255.0f + 0.5f;
            frame_buffer[i] = (uint8_t)MAX(0.0f, MIN(255.0f, c));
        }
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint16_t *frame_buffer = gfx->frame_buffer_rgb565;
        if (!frame_buffer) return;
        uint32_t n = fb_width * fb_height;
        for (uint32_t i = 0; i < n; i++) {
            uint16_t v = frame_buffer[i];
            float r = RGB565_R(v) / 255.0f;
            float g = RGB565_G(v) / 255.0f;
            float b = RGB565_B(v) / 255.0f;
            uint8_t rc = (uint8_t)(MAX(0.0f, MIN(255.0f, powf(r, gamma) * 255.0f + 0.5f)));
            uint8_t gc = (uint8_t)(MAX(0.0f, MIN(255.0f, powf(g, gamma) * 255.0f + 0.5f)));
            uint8_t bc = (uint8_t)(MAX(0.0f, MIN(255.0f, powf(b, gamma) * 255.0f + 0.5f)));
            frame_buffer[i] = rgb888_to_rgb565(rc, gc, bc);
        }
    }
}

// 反转像素
inline void gfx_reverse_pixel(Nano_GFX *gfx, uint32_t x, uint32_t y) {
    gfx_dirty_expand(gfx, (int32_t)x, (int32_t)y, (int32_t)x + 1, (int32_t)y + 1);
    if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        uint8_t *frame_buffer = gfx->frame_buffer_rgb888;
        uint32_t fb_width = gfx->width;
        uint32_t i = (y * fb_width + x) * 3;
        uint8_t r = frame_buffer[i+0];
        uint8_t g = frame_buffer[i+1];
        uint8_t b = frame_buffer[i+2];
        frame_buffer[ i ] = (r == 0) ? 255 : 0;
        frame_buffer[i+1] = (g == 0) ? 255 : 0;
        frame_buffer[i+2] = (b == 0) ? 255 : 0;
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint32_t i;
        uint16_t *frame_buffer = gfx->rgb565_access(gfx, x, y, &i);
        frame_buffer[i] = (frame_buffer[i] == 0) ? 0xFFFF : 0;
    }
}

// 画点
// mode: 0-置黑  1-置色  2-异或  3-加色 >=4-Alpha混合
void PLATFORM_IRAM gfx_draw_point(Nano_GFX *gfx, uint32_t x, uint32_t y, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    if (x < 0 || y < 0 || x >= gfx->width || y >= gfx->height) {
        return;
    }
    // 裁剪矩形（默认整屏；int32 比较同时拦掉 uint32 回绕的负坐标）
    if ((int32_t)x < gfx->clip_x0 || (int32_t)x >= gfx->clip_x1 ||
        (int32_t)y < gfx->clip_y0 || (int32_t)y >= gfx->clip_y1) {
        return;
    }

    // 置0
    if (mode == 0) {
        gfx_set_pixel(gfx, x, y, 0, 0, 0);
    }
    // 正常置位
    else if (mode == 1) {
        gfx_set_pixel(gfx, x, y, red, green, blue);
    }
    // 反转
    else if (mode == 2) {
        gfx_reverse_pixel(gfx, x, y);
    }
    // 叠加
    else if (mode == 3) {
        gfx_add_pixel(gfx, x, y, red, green, blue);
    }
    // Alpha混合
    else {
        gfx_blend_pixel(gfx, x, y, red, green, blue, mode);
    }
}

// 画线
// x1,y1:起点坐标
// x2,y2:结束坐标
void gfx_draw_line(Nano_GFX *gfx, uint32_t x1, uint32_t y1, uint32_t x2, uint32_t y2, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {

    // 垂直线
    if (x1 == x2 && y1 != y2) {
        // B1 快路径：RGB565 且 mode<=3 行直写（按裁剪矩形预夹，mode>=4 回退逐像素）
        if (gfx->color_mode == GFX_COLOR_MODE_RGB565 && mode <= 3) {
            int32_t x = (int32_t)x1;
            int32_t ya = (y1 < y2) ? (int32_t)y1 : (int32_t)y2;
            int32_t yb = (y1 < y2) ? (int32_t)y2 : (int32_t)y1;
            if (x < gfx->clip_x0 || x >= gfx->clip_x1) return;
            if (x < 0 || x >= (int32_t)gfx->width) return;
            if (ya < gfx->clip_y0) ya = gfx->clip_y0;
            if (yb >= gfx->clip_y1) yb = gfx->clip_y1 - 1;
            if (ya < 0) ya = 0;
            if (yb >= (int32_t)gfx->height) yb = (int32_t)gfx->height - 1;
            if (ya > yb) return;
            gfx_dirty_expand(gfx, x, ya, x + 1, yb + 1);
            if (mode == 1 || mode == 0) {
                uint16_t color = (mode == 1) ? rgb888_to_rgb565(red, green, blue) : 0;
                for (int32_t y = ya; y <= yb; y++) {
                    uint32_t off = 0;
                    uint16_t *fb = gfx->rgb565_access(gfx, (uint32_t)x, (uint32_t)y, &off);
                    fb[off] = color;
                }
            } else if (mode == 2) {
                for (int32_t y = ya; y <= yb; y++) {
                    uint32_t off = 0;
                    uint16_t *fb = gfx->rgb565_access(gfx, (uint32_t)x, (uint32_t)y, &off);
                    fb[off] = (fb[off] == 0) ? 0xFFFF : 0;
                }
            } else { // mode == 3
                for (int32_t y = ya; y <= yb; y++) {
                    uint32_t off = 0;
                    uint16_t *fb = gfx->rgb565_access(gfx, (uint32_t)x, (uint32_t)y, &off);
                    uint16_t v = fb[off];
                    fb[off] = rgb888_to_rgb565(
                        MIN(255, RGB565_R(v) + red),
                        MIN(255, RGB565_G(v) + green),
                        MIN(255, RGB565_B(v) + blue));
                }
            }
            return;
        }
        // 慢路径（非 RGB565 / mode>=4）：两端都先转 int32 再比较。
        // 历史缺陷：原来写成 `y <= y2` / `y >= y2`（y 为 int32、y2 为 uint32），
        // C 的常用算术转换会先把 y 提升成 uint32 —— 反向竖线（y1 > y2）递减到 -1 后
        // 变成 4294967295，比较恒真，循环实际不会结束（表现为整机/整页卡死）。
        // 只有走到慢路径时才暴露，故 RGB565 快路径下的回归一直没发现。
        int32_t y_from = (int32_t)y1, y_to = (int32_t)y2;
        int32_t delta = y_to - y_from;
        for (int32_t y = y_from; ((delta >= 0) ? (y <= y_to) : (y >= y_to)); ((delta >= 0) ? (y++) : (y--))) {
            gfx_draw_point(gfx, x1, y, red, green, blue, mode);
        }
    }
    // 水平线（或一点）
    else if (y1 == y2) {
        // B1 快路径：RGB565 且 mode<=3 行直写（fill_hline_fast 自行标脏）
        if (gfx->color_mode == GFX_COLOR_MODE_RGB565 && mode <= 3) {
            int32_t y = (int32_t)y1;
            if (y < gfx->clip_y0 || y >= gfx->clip_y1) return;
            int32_t xa = (x1 < x2) ? (int32_t)x1 : (int32_t)x2;
            int32_t xb = (x1 < x2) ? (int32_t)x2 : (int32_t)x1;
            if (xa < gfx->clip_x0) xa = gfx->clip_x0;
            if (xb >= gfx->clip_x1) xb = gfx->clip_x1 - 1;
            if (xa > xb) return;
            gfx_fill_hline_fast(gfx, xa, xb, y, red, green, blue, mode);
            return;
        }
        // 慢路径的水平线同理：int32 与 uint32 混比会让反向水平线（x1 > x2）死循环
        int32_t x_from = (int32_t)x1, x_to = (int32_t)x2;
        int32_t delta = x_to - x_from;
        for (int32_t x = x_from; ((delta >= 0) ? (x <= x_to) : (x >= x_to)); ((delta >= 0) ? (x++) : (x--))) {
            gfx_draw_point(gfx, x, y1, red, green, blue, mode);
        }
    }
    // 斜线
    else {
        int xerr = 0, yerr = 0, delta_x, delta_y, distance;
        int incx, incy, uRow, uCol;
        delta_x = x2 - x1; // 计算坐标增量
        delta_y = y2 - y1;
        uRow = x1; // 画线起点坐标
        uCol = y1;

        if (delta_x > 0)
            incx = 1; // 设置单步方向
        else if (delta_x == 0)
            incx = 0; // 垂直线
        else {
            incx = -1;
            delta_x = -delta_x;
        }

        if (delta_y > 0)
            incy = 1;
        else if (delta_y == 0)
            incy = 0; // 水平线
        else {
            incy = -1;
            delta_y = -delta_y;
        }

        if (delta_x > delta_y)
            distance = delta_x; // 选取基本增量坐标轴
        else
            distance = delta_y;

        for (int32_t t = 0; t < distance + 1; t++) {
            gfx_draw_point(gfx, uRow, uCol, red, green, blue, mode);
            xerr += delta_x;
            yerr += delta_y;
            if (xerr > distance) {
                xerr -= distance;
                uRow += incx;
            }
            if (yerr > distance) {
                yerr -= distance;
                uCol += incy;
            }
        }
    }
}


// 抗锯齿线段的单像素写入：cov 是该像素的覆盖率（0..1，吴小林/粗线算法的权重）。
// mode 语义同 gfx_draw_point（0-置黑 1-置色 2-异或 3-加色 >=4-Alpha混合）：
//   · mode 3：按覆盖率**加色**（底色 + 覆盖率×颜色）——深底上的"自发光"笔画观感，
//     历史默认；本分支与旧实现逐位一致（直接把浮点权重交给 gfx_add_pixel 截断）。
//   · mode 1 / >=4：按覆盖率**不透明混合**前景色（>=4 时覆盖率再乘 mode alpha）——
//     **浅底上的墨迹必须走这条**。
//   · mode 0：按覆盖率混向黑；mode 2：覆盖率过半反转。
// 历史坑（2026-11-24）：本文件早期无视 mode 一律加色，明亮（浅底）主题下深色墨迹被
// "加"成纯白——公式里的矢量符号（⊢ ↔ ⟨⟩ 等走 AA 直线）整条消失在白底上。
static inline void gfx_aa_line_pixel(Nano_GFX *gfx, int32_t x, int32_t y, float cov,
                                     uint8_t r, uint8_t g, uint8_t b, uint8_t mode) {
    if (cov <= 0.0f) return;
    if (cov > 1.0f) cov = 1.0f;
    if (mode == 3) {
        gfx_add_pixel(gfx, (uint32_t)x, (uint32_t)y, r * cov, g * cov, b * cov);
        return;
    }
    uint8_t a8 = (uint8_t)(cov * 255.0f + 0.5f);
    if (a8 == 0) return;
    if (mode == 0) {
        gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y, 0, 0, 0, a8);
    }
    else if (mode == 2) {
        if (a8 >= 128) gfx_reverse_pixel(gfx, (uint32_t)x, (uint32_t)y);
    }
    else if (mode >= 4) {
        gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y, r, g, b, (uint8_t)((a8 * mode + 127) / 255));
    }
    else { // mode == 1：按覆盖率混合前景色（与 alpha 字模/圆角矩形的既有语义一致）
        gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y, r, g, b, a8);
    }
}

static inline float _fpart(float x) { return x - floorf(x); }
static inline float _rfpart(float x) { return 1.0f - _fpart(x); }

static void gfx_draw_line_xiaolin_wu(Nano_GFX *gfx,
    float x0, float y0, float x1, float y1,
    uint8_t r, uint8_t g, uint8_t b, uint8_t mode
) {
    uint32_t fb_width = gfx->width;
    uint32_t fb_height = gfx->height;

    int steep = fabsf(y1 - y0) > fabsf(x1 - x0);

    if (steep) {
        float t = x0; x0 = y0; y0 = t;
        t = x1; x1 = y1; y1 = t;
    }

    if (x0 > x1) {
        float t = x0; x0 = x1; x1 = t;
        t = y0; y0 = y1; y1 = t;
    }

    float dx = x1 - x0;
    float dy = y1 - y0;
    float gradient = (dx == 0.0f) ? 0.0f : dy / dx;

    // steep 决定算法坐标系与屏幕坐标系的映射关系，从而确定各自的合法边界
    int32_t x_limit = steep ? fb_height : fb_width;   // 算法 x 方向对应屏幕的宽度/高度
    int32_t y_limit = steep ? fb_width  : fb_height;  // 算法 y 方向对应屏幕的高度/宽度

    // handle first endpoint
    float xend = roundf(x0);
    float yend = y0 + gradient * (xend - x0);
    float xgap = _rfpart(x0 + 0.5f);
    int xpxl1 = (int)xend;
    int ypxl1 = (int)floorf(yend);
    if (xpxl1 >= 0 && xpxl1 < x_limit) {
        if (steep) {
            if (ypxl1 >= 0 && ypxl1 < y_limit) {
                gfx_aa_line_pixel(gfx, ypxl1, xpxl1, _rfpart(yend) * xgap, r, g, b, mode);
            }
            if (ypxl1 + 1 >= 0 && ypxl1 + 1 < y_limit) {
                gfx_aa_line_pixel(gfx, ypxl1+1, xpxl1, _fpart(yend)  * xgap, r, g, b, mode);
            }
        } else {
            if (ypxl1 >= 0 && ypxl1 < y_limit) {
                gfx_aa_line_pixel(gfx, xpxl1, ypxl1, _rfpart(yend) * xgap, r, g, b, mode);
            }
            if (ypxl1 + 1 >= 0 && ypxl1 + 1 < y_limit) {
                gfx_aa_line_pixel(gfx, xpxl1, ypxl1+1, _fpart(yend)  * xgap, r, g, b, mode);
            }
        }
    }
    float intery = yend + gradient;

    // handle second endpoint
    xend = roundf(x1);
    yend = y1 + gradient * (xend - x1);
    xgap = _fpart(x1 + 0.5f);
    int xpxl2 = (int)xend;
    int ypxl2 = (int)floorf(yend);
    if (xpxl2 >= 0 && xpxl2 < x_limit) {
        if (steep) {
            if (ypxl2 >= 0 && ypxl2 < y_limit) {
                gfx_aa_line_pixel(gfx, ypxl2, xpxl2, _rfpart(yend) * xgap, r, g, b, mode);
            }
            if (ypxl2 + 1 >= 0 && ypxl2 + 1 < y_limit) {
                gfx_aa_line_pixel(gfx, ypxl2+1, xpxl2, _fpart(yend)  * xgap, r, g, b, mode);
            }
        } else {
            if (ypxl2 >= 0 && ypxl2 < y_limit) {
                gfx_aa_line_pixel(gfx, xpxl2, ypxl2, _rfpart(yend) * xgap, r, g, b, mode);
            }
            if (ypxl2 + 1 >= 0 && ypxl2 + 1 < y_limit) {
                gfx_aa_line_pixel(gfx, xpxl2, ypxl2+1, _fpart(yend)  * xgap, r, g, b, mode);
            }
        }
    }

    // main loop：先对 x 范围做裁剪，消除循环变量本身的越界
    int x_start = xpxl1 + 1;
    int x_end = xpxl2 - 1;
    if (x_start < 0) x_start = 0;
    if (x_end >= x_limit) x_end = x_limit - 1;

    if (steep) {
        for (int x = x_start; x <= x_end; x++) {
            int y_base = (int)floorf(intery);
            if (y_base >= 0 && y_base < y_limit) {
                gfx_aa_line_pixel(gfx, y_base, x, _rfpart(intery), r, g, b, mode);
            }
            if (y_base + 1 >= 0 && y_base + 1 < y_limit) {
                gfx_aa_line_pixel(gfx, y_base+1, x, _fpart(intery), r, g, b, mode);
            }
            intery += gradient;
        }
    } else {
        for (int x = x_start; x <= x_end; x++) {
            int y_base = (int)floorf(intery);
            if (y_base >= 0 && y_base < y_limit) {
                gfx_aa_line_pixel(gfx, x, y_base, _rfpart(intery), r, g, b, mode);
            }
            if (y_base + 1 >= 0 && y_base + 1 < y_limit) {
                gfx_aa_line_pixel(gfx, x, y_base+1, _fpart(intery), r, g, b, mode);
            }
            intery += gradient;
        }
    }
}

void gfx_draw_line_anti_aliasing(Nano_GFX *gfx,
    float x1, float y1, float x2, float y2, float line_width,
    uint8_t r, uint8_t g, uint8_t b, uint8_t mode
) {
    uint32_t fb_width = gfx->width;
    uint32_t fb_height = gfx->height;

    if (line_width <= 0.0f) return;

    // 确保颜色在 [0, 255] 范围内
    uint8_t cr = MAX(0, MIN(255, r));
    uint8_t cg = MAX(0, MIN(255, g));
    uint8_t cb = MAX(0, MIN(255, b));

    // 线宽为1时，使用吴小林算法以获得更锐利的抗锯齿效果
    if (line_width <= 1.0f) {
        gfx_draw_line_xiaolin_wu(gfx, x1, y1, x2, y2, cr, cg, cb, mode);
        return;
    }

    float dx = x2 - x1;
    float dy = y2 - y1;
    float len_sq = dx * dx + dy * dy;

    // 退化为点：绘制圆形
    if (len_sq == 0.0f) { // TODO 与0比较
        float radius = line_width / 2.0f;
        float r_sq = radius * radius;
        int32_t xMin = MAX(0, (int32_t)floorf(x1 - radius));
        int32_t xMax = MIN(fb_width - 1, (int32_t)ceilf(x1 + radius));
        int32_t yMin = MAX(0, (int32_t)floorf(y1 - radius));
        int32_t yMax = MIN(fb_height - 1, (int32_t)ceilf(y1 + radius));

        for (int32_t y = yMin; y <= yMax; y++) {
            for (int32_t x = xMin; x <= xMax; x++) {
                float dist_sq = (float)((x - x1) * (x - x1) + (y - y1) * (y - y1));
                if (dist_sq <= r_sq) {
                    gfx_aa_line_pixel(gfx, x, y, 1.0f, cr, cg, cb, mode);
                }
            }
        }
        return;
    }

    float len = sqrtf(len_sq);
    float half_w = line_width / 2.0f;
    float half_w2 = half_w * half_w;

    // 包围盒（含线宽）
    int32_t xMin = MAX(0, (int32_t)floorf(MIN(x1, x2) - half_w));
    int32_t xMax = MIN(fb_width - 1, (int32_t)ceilf(MAX(x1, x2) + half_w));
    int32_t yMin = MAX(0, (int32_t)floorf(MIN(y1, y2) - half_w));
    int32_t yMax = MIN(fb_height - 1, (int32_t)ceilf(MAX(y1, y2) + half_w));

    if (xMin > xMax || yMin > yMax) return;

    // 只扫描线段附近可能落在线宽内的窄带（原来扫整个外接矩形：长斜线的矩形
    // 面积随长度平方增长，是线宽 >1 时的性能悬崖）。扫描按长轴推进，横/纵带
    // 半宽包含 3px 安全余量（覆盖原实现里 int32 截断导致的距离误差），带外
    // 像素的距离必然 > half_w，不会改变任何有效像素；带内仍走原距离/覆盖率
    // 公式（且先用距离平方跳过 sqrtf），像素输出与逐盒扫描一致。
    float scan_margin = half_w + 3.0f;
    if (fabsf(dx) >= fabsf(dy)) {
        float slope = dy / dx;
        float yhalf = scan_margin * len / fabsf(dx);
        float yline = y1 + ((float)xMin - x1) * slope;
        for (int32_t x = xMin; x <= xMax; x++, yline += slope) {
            int32_t ya = (int32_t)floorf(yline - yhalf) - 1;
            int32_t yb = (int32_t)ceilf(yline + yhalf) + 1;
            if (ya < yMin) ya = yMin;
            if (yb > yMax) yb = yMax;
            for (int32_t y = ya; y <= yb; y++) {
                int32_t px = x - x1;
                int32_t py = y - y1;
                float t = (float)(px * dx + py * dy) / len_sq;
                float closest_x;
                float closest_y;
                if (t < 0.0f) {
                    closest_x = x1;
                    closest_y = y1;
                } else if (t > 1.0f) {
                    closest_x = x2;
                    closest_y = y2;
                } else {
                    closest_x = x1 + t * dx;
                    closest_y = y1 + t * dy;
                }
                float ddx = x - closest_x;
                float ddy = y - closest_y;
                float dist_sq = ddx * ddx + ddy * ddy;
                if (dist_sq > half_w2) continue;
                float dist = sqrtf(dist_sq);
                float alpha = 1.0f;
                float edge_fade = MIN(1.0f, half_w);
                if (dist > half_w - edge_fade) {
                    alpha = (half_w - dist) / edge_fade;
                    alpha = MAX(0.0f, MIN(1.0f, alpha));
                }
                gfx_aa_line_pixel(gfx, x, y, alpha, cr, cg, cb, mode);
            }
        }
    } else {
        float slope = dx / dy;
        float xhalf = scan_margin * len / fabsf(dy);
        float xline = x1 + ((float)yMin - y1) * slope;
        for (int32_t y = yMin; y <= yMax; y++, xline += slope) {
            int32_t xa = (int32_t)floorf(xline - xhalf) - 1;
            int32_t xb = (int32_t)ceilf(xline + xhalf) + 1;
            if (xa < xMin) xa = xMin;
            if (xb > xMax) xb = xMax;
            for (int32_t x = xa; x <= xb; x++) {
                int32_t px = x - x1;
                int32_t py = y - y1;
                float t = (float)(px * dx + py * dy) / len_sq;
                float closest_x;
                float closest_y;
                if (t < 0.0f) {
                    closest_x = x1;
                    closest_y = y1;
                } else if (t > 1.0f) {
                    closest_x = x2;
                    closest_y = y2;
                } else {
                    closest_x = x1 + t * dx;
                    closest_y = y1 + t * dy;
                }
                float ddx = x - closest_x;
                float ddy = y - closest_y;
                float dist_sq = ddx * ddx + ddy * ddy;
                if (dist_sq > half_w2) continue;
                float dist = sqrtf(dist_sq);
                float alpha = 1.0f;
                float edge_fade = MIN(1.0f, half_w);
                if (dist > half_w - edge_fade) {
                    alpha = (half_w - dist) / edge_fade;
                    alpha = MAX(0.0f, MIN(1.0f, alpha));
                }
                gfx_aa_line_pixel(gfx, x, y, alpha, cr, cg, cb, mode);
            }
        }
    }
}

// ============================================================================
// 抗锯齿「圆点」与「柔和光斑」（粒子/发光体的高频小图元）
//
// 为什么需要它们：`gfx_draw_rounded_rectangle`（= (Gfx.fill_circle_aa) 的后端）只收
// **整数**圆心与半径，所以小到 1~3px 的粒子只能画成 2r×2r 的方块，慢速运动还会被
// 量化成整像素跳动（亚像素位移全丢）；而"核心 + 多层同心 alpha 圆"的辉光每组要
// 3~4 次圆角矩形调用。这两个图元把圆心/半径/强度全部按**浮点**收，并按像素解析覆盖率：
//   · dot  —— 实心圆，边缘 1px 线性抗锯齿（SDF 覆盖率），一次调用；
//   · glow —— 径向衰减光斑（(1−(d/R)²)² 剖面，中心平顶、边缘平滑到 0），一次调用
//              取代"多层同心 alpha 圆"，无 sqrt、无超采样。
// 成本：dot 覆盖 π(r+1)² 像素（r=1.5 时 ~20 像素）；glow 覆盖 πR² 像素（R=6.5 时
// ~133 像素，逐像素 2 乘 2 加）——都比"圆角矩形 8×8 角部超采样"便宜且更平滑。
// ============================================================================

// 叠加像素（浮点分量版）：四舍五入后累加。
// 与 gfx_add_pixel 的差别只在"弱光尾巴"：后者收 uint8_t，cov 很小时会被截断成 0，
// 光斑边缘会出现在某一圈突然断掉的台阶。
static inline void gfx_add_pixel_f(Nano_GFX *gfx, int32_t x, int32_t y, float fr, float fg, float fb) {
    if (x < 0 || y < 0 || x >= (int32_t)gfx->width || y >= (int32_t)gfx->height) return;
    if (fr > 255.0f) fr = 255.0f;
    if (fg > 255.0f) fg = 255.0f;
    if (fb > 255.0f) fb = 255.0f;
    uint8_t r = (uint8_t)(fr + 0.5f);
    uint8_t g = (uint8_t)(fg + 0.5f);
    uint8_t b = (uint8_t)(fb + 0.5f);
    if (r == 0 && g == 0 && b == 0) return;
    gfx_add_pixel(gfx, (uint32_t)x, (uint32_t)y, r, g, b);
}

// 抗锯齿实心圆：圆心/半径按浮点取（圆心取**像素中心**为 +0.5 的连续坐标），
// 边缘按「像素中心到圆心的距离」解析计算覆盖率（1px 宽的线性过渡）：
//   cov = clamp(radius + 0.5 − d, 0, 1)
// 于是半径 0.5~2px 的粒子天然就是"软边小圆点"，而半径大时边缘也不会出现阶梯。
// mode 语义同 gfx_draw_point / gfx_draw_line_anti_aliasing：
//   0-置黑 1-置色（按覆盖率不透明混合）2-异或 3-加色（深底自发光）>=4-Alpha 混合。
void gfx_fill_dot_anti_aliasing(Nano_GFX *gfx, float cx, float cy, float radius,
                                uint8_t r, uint8_t g, uint8_t b, uint8_t mode) {
    if (gfx == NULL || !(radius > 0.0f) || radius > 4096.0f) return;   // 上界防御：NaN/inf 不进循环
    const float edge = radius + 0.5f;          // 覆盖率 > 0 的最大距离
    const float edge2 = edge * edge;
    int32_t x0 = (int32_t)floorf(cx - edge);
    int32_t x1 = (int32_t)ceilf(cx + edge);
    int32_t y0 = (int32_t)floorf(cy - edge);
    int32_t y1 = (int32_t)ceilf(cy + edge);
    if (x1 < 0 || y1 < 0 || x0 >= (int32_t)gfx->width || y0 >= (int32_t)gfx->height) return;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (int32_t)gfx->width - 1)  x1 = (int32_t)gfx->width - 1;
    if (y1 > (int32_t)gfx->height - 1) y1 = (int32_t)gfx->height - 1;
    for (int32_t y = y0; y <= y1; y++) {
        float dy = (float)y + 0.5f - cy;
        float dy2 = dy * dy;
        if (dy2 > edge2) continue;
        // 该行与圆相交的 x 范围解析求出：省掉两侧必然无覆盖的像素
        float half = sqrtf(edge2 - dy2);
        int32_t xs = (int32_t)floorf(cx - half);
        int32_t xe = (int32_t)ceilf(cx + half);
        if (xs < x0) xs = x0;
        if (xe > x1) xe = x1;
        for (int32_t x = xs; x <= xe; x++) {
            float dx = (float)x + 0.5f - cx;
            float d = sqrtf(dx * dx + dy2);
            float cov = edge - d;
            if (cov <= 0.0f) continue;
            if (cov > 1.0f) cov = 1.0f;
            if (mode == 3) {
                gfx_add_pixel_f(gfx, x, y, (float)r * cov, (float)g * cov, (float)b * cov);
            }
            else {
                gfx_aa_line_pixel(gfx, x, y, cov, r, g, b, mode);
            }
        }
    }
}

// 柔和光斑：强度按 (1 − (d/R)²)² 衰减 —— 中心平顶、边缘一阶导为 0（视觉上平滑
// "衰减到无"），且只用乘加（不开方、不超采样）。gain 是整体强度倍率（通常 <1），
// 颜色通道仍按 0..255 收。
// mode 语义同其余图元，但**只有两种有意义的取值**：
//   · mode 3（加色）：像素 += 颜色 × gain × 剖面 —— 稀疏的发光体（暗底上几颗星）；
//   · 其他（>=4 定值 alpha 语义）：像素按 a = gain × 剖面 做 alpha 混合 —— **密集粒子
//     场要用这一档**：加色在 640 颗粒子互相重叠时会把字形内部叠成纯白（实测踩到），
//     alpha 混合的上限是"前景色本身"，重叠多次就是收敛到该色（与旧的两层 alpha 圆一致）。
// 用途：一次调用取代"两层同心 alpha 圆逼近高斯"的辉光（原做法每组 2 次圆角矩形）。
void gfx_fill_glow_anti_aliasing(Nano_GFX *gfx, float cx, float cy, float radius,
                                 uint8_t r, uint8_t g, uint8_t b, float gain, uint8_t mode) {
    if (gfx == NULL || !(radius > 0.0f) || radius > 4096.0f || !(gain > 0.0f)) return;
    const float inv_r2 = 1.0f / (radius * radius);
    int32_t x0 = (int32_t)floorf(cx - radius);
    int32_t x1 = (int32_t)ceilf(cx + radius);
    int32_t y0 = (int32_t)floorf(cy - radius);
    int32_t y1 = (int32_t)ceilf(cy + radius);
    if (x1 < 0 || y1 < 0 || x0 >= (int32_t)gfx->width || y0 >= (int32_t)gfx->height) return;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 > (int32_t)gfx->width - 1)  x1 = (int32_t)gfx->width - 1;
    if (y1 > (int32_t)gfx->height - 1) y1 = (int32_t)gfx->height - 1;
    for (int32_t y = y0; y <= y1; y++) {
        float dy = (float)y + 0.5f - cy;
        float dy2 = dy * dy;
        if (dy2 >= radius * radius) continue;
        float half = sqrtf(radius * radius - dy2);
        int32_t xs = (int32_t)floorf(cx - half);
        int32_t xe = (int32_t)ceilf(cx + half);
        if (xs < x0) xs = x0;
        if (xe > x1) xe = x1;
        for (int32_t x = xs; x <= xe; x++) {
            float dx = (float)x + 0.5f - cx;
            float t = 1.0f - (dx * dx + dy2) * inv_r2;
            if (t <= 0.0f) continue;
            float k = t * t * gain;
            if (k <= 0.0f) continue;
            if (mode == 3) {
                gfx_add_pixel_f(gfx, x, y, (float)r * k, (float)g * k, (float)b * k);
            }
            else {
                float a8 = k * 255.0f;
                if (a8 > 255.0f) a8 = 255.0f;
                uint8_t ai = (uint8_t)(a8 + 0.5f);
                if (ai != 0) gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y, r, g, b, ai);
            }
        }
    }
}




// 以RGB565颜色快速填充矩形（供粒子喷溅等高频小矩形绘制：行指针每行只计算一次、
// 像素直接写入，跳过逐点mode分支与RGB888→RGB565转换；非RGB565色彩模式回退到gfx_draw_rectangle）
void PLATFORM_IRAM gfx_fill_rect_rgb565(Nano_GFX *gfx, int32_t x0, int32_t y0, int32_t width, int32_t height, uint16_t rgb565) {
    if (width <= 0 || height <= 0) return;
    if (gfx->color_mode != GFX_COLOR_MODE_RGB565) {
        gfx_draw_rectangle(gfx, (uint32_t)x0, (uint32_t)y0, (uint32_t)width, (uint32_t)height,
            (uint8_t)((rgb565 & 0xF800) >> 8), (uint8_t)((rgb565 & 0x07E0) >> 3), (uint8_t)((rgb565 & 0x001F) << 3), 1);
        return;
    }
    int32_t x1 = x0 + width - 1;
    int32_t y1 = y0 + height - 1;
    // 与屏幕边界求交，完全在外部则直接返回
    if (x1 < 0 || y1 < 0 || x0 >= (int32_t)gfx->width || y0 >= (int32_t)gfx->height) return;
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    if (x1 >= (int32_t)gfx->width)  x1 = (int32_t)gfx->width - 1;
    if (y1 >= (int32_t)gfx->height) y1 = (int32_t)gfx->height - 1;
    gfx_dirty_expand(gfx, x0, y0, x1 + 1, y1 + 1);
    for (int32_t y = y0; y <= y1; y++) {
        uint32_t i;
        uint16_t *fb = gfx->rgb565_access(gfx, (uint32_t)x0, (uint32_t)y, &i);
        for (int32_t x = x0; x <= x1; x++) {
            fb[i++] = rgb565;
        }
    }
}

void gfx_draw_rectangle(Nano_GFX *gfx, uint32_t x0, uint32_t y0, uint32_t width, uint32_t height, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    // B1 快路径：RGB565 且 mode<=3 行直写（与屏幕及裁剪矩形求交后逐行 fill_hline_fast，
    // 其自行标脏；mode>=4 回退逐像素）。菜单背景/高亮条/遮罩等大面积填充的主路径。
    if (gfx->color_mode == GFX_COLOR_MODE_RGB565 && mode <= 3) {
        int32_t ix0 = (int32_t)x0, iy0 = (int32_t)y0;
        int32_t ix1 = (int32_t)x0 + (int32_t)width - 1, iy1 = (int32_t)y0 + (int32_t)height - 1;
        if (ix1 < 0 || iy1 < 0) return;
        if (ix0 >= (int32_t)gfx->width || iy0 >= (int32_t)gfx->height) return;
        if (ix0 < 0) ix0 = 0;
        if (iy0 < 0) iy0 = 0;
        if (ix1 >= (int32_t)gfx->width)  ix1 = (int32_t)gfx->width - 1;
        if (iy1 >= (int32_t)gfx->height) iy1 = (int32_t)gfx->height - 1;
        if (ix0 < gfx->clip_x0) ix0 = gfx->clip_x0;
        if (iy0 < gfx->clip_y0) iy0 = gfx->clip_y0;
        if (ix1 >= gfx->clip_x1) ix1 = gfx->clip_x1 - 1;
        if (iy1 >= gfx->clip_y1) iy1 = gfx->clip_y1 - 1;
        if (ix0 > ix1 || iy0 > iy1) return;
        for (int32_t y = iy0; y <= iy1; y++) {
            gfx_fill_hline_fast(gfx, ix0, ix1, y, red, green, blue, mode);
        }
        return;
    }
    // 慢路径（RGB888 / mode>=4）：入参是 uint32，负坐标（如精灵/图形部分探出左边界时的
    // x0<0）会回绕成巨大正数，`x0 + width` 也跟着回绕 —— 整个矩形被静默丢弃。RGB565 快
    // 路径一直是有符号裁剪的，两条路径行为必须一致，故这里统一按有符号矩形与屏幕/裁剪区求交。
    {
        int32_t ix0 = (int32_t)x0, iy0 = (int32_t)y0;
        int32_t ix1 = (int32_t)x0 + (int32_t)width - 1, iy1 = (int32_t)y0 + (int32_t)height - 1;
        if (ix1 < 0 || iy1 < 0) return;
        if (ix0 >= (int32_t)gfx->width || iy0 >= (int32_t)gfx->height) return;
        if (ix0 < 0) ix0 = 0;
        if (iy0 < 0) iy0 = 0;
        if (ix1 >= (int32_t)gfx->width)  ix1 = (int32_t)gfx->width - 1;
        if (iy1 >= (int32_t)gfx->height) iy1 = (int32_t)gfx->height - 1;
        if (ix0 < gfx->clip_x0) ix0 = gfx->clip_x0;
        if (iy0 < gfx->clip_y0) iy0 = gfx->clip_y0;
        if (ix1 >= gfx->clip_x1) ix1 = gfx->clip_x1 - 1;
        if (iy1 >= gfx->clip_y1) iy1 = gfx->clip_y1 - 1;
        if (ix0 > ix1 || iy0 > iy1) return;
        for (int32_t y = iy0; y <= iy1; y++) {
            for (int32_t x = ix0; x <= ix1; x++) {
                gfx_draw_point(gfx, (uint32_t)x, (uint32_t)y, red, green, blue, mode);
            }
        }
    }
}

// x,y:圆心坐标
// r:圆的半径
void gfx_draw_circle(Nano_GFX *gfx, uint32_t cx, uint32_t cy, uint32_t r, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    if (r == 0) {
        gfx_draw_point(gfx, cx, cy, red, green, blue, mode);
        return;
    }

    int32_t x = 0;
    int32_t y = r;
    int32_t d = 3 - 2 * r;  // 更稳健的初始决策参数（Bresenham 形式）

    while (x <= y) {
        // 定义8个对称点
        int32_t points[8][2] = {
            { cx + x, cy + y },
            { cx + y, cy + x },
            { cx - x, cy + y },
            { cx - y, cy + x },
            { cx + x, cy - y },
            { cx + y, cy - x },
            { cx - x, cy - y },
            { cx - y, cy - x }
        };

        for (int i = 0; i < 8; i++) {
            int32_t px = points[i][0];
            int32_t py = points[i][1];
            // 严格裁剪到屏幕范围
            if (px >= 0 && px < gfx->width && py >= 0 && py < gfx->height) {
                gfx_draw_point(gfx, (uint32_t)px, (uint32_t)py, red, green, blue, mode);
            }
        }

        if (d < 0) {
            d = d + 4 * x + 6;
        } else {
            d = d + 4 * (x - y) + 10;
            y--;
        }
        x++;
    }
}

// 画实心圆
// cx,cy:圆心坐标
// r:圆的半径
void gfx_draw_circle_fill(Nano_GFX *gfx, uint32_t cx, uint32_t cy, uint32_t r, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    if (r == 0) {
        gfx_draw_point(gfx, cx, cy, red, green, blue, mode);
        return;
    }

    int32_t r_sq = (int32_t)r * (int32_t)r;
    int32_t cx_i = (int32_t)cx;
    int32_t cy_i = (int32_t)cy;

    // B1 快路径：RGB565 且 mode<=3 按行求弦宽（精确整数修正），逐行 fill_hline_fast
    // （自行标脏）；与原逐像素 x²+y²<=r² 判定边界完全一致
    if (gfx->color_mode == GFX_COLOR_MODE_RGB565 && mode <= 3) {
        int32_t y0 = cy_i - (int32_t)r;
        int32_t y1 = cy_i + (int32_t)r;
        if (y0 < 0) y0 = 0;
        if (y0 < gfx->clip_y0) y0 = gfx->clip_y0;
        if (y1 >= (int32_t)gfx->height) y1 = (int32_t)gfx->height - 1;
        if (y1 >= gfx->clip_y1) y1 = gfx->clip_y1 - 1;
        for (int32_t y = y0; y <= y1; y++) {
            int32_t dy = y - cy_i;
            int32_t dy_sq = dy * dy;
            int32_t dx = (int32_t)sqrtf((float)(r_sq - dy_sq));
            while ((dx + 1) * (dx + 1) + dy_sq <= r_sq) dx++;
            while (dx * dx + dy_sq > r_sq) dx--;
            int32_t xa = cx_i - dx, xb = cx_i + dx;
            if (xa < gfx->clip_x0) xa = gfx->clip_x0;
            if (xb >= gfx->clip_x1) xb = gfx->clip_x1 - 1;
            if (xa > xb) continue;
            gfx_fill_hline_fast(gfx, xa, xb, y, red, green, blue, mode);
        }
        return;
    }

    for (int32_t y = cy_i - (int32_t)r; y <= cy_i + (int32_t)r; y++) {
        if (y < 0 || y >= (int32_t)gfx->height) continue;
        int32_t dy = y - cy_i;
        int32_t dy_sq = dy * dy;
        for (int32_t x = cx_i - (int32_t)r; x <= cx_i + (int32_t)r; x++) {
            if (x < 0 || x >= (int32_t)gfx->width) continue;
            int32_t dx = x - cx_i;
            if (dx * dx + dy_sq <= r_sq) {
                gfx_draw_point(gfx, (uint32_t)x, (uint32_t)y, red, green, blue, mode);
            }
        }
    }
}

// ===============================================================================
// 抗锯齿圆角矩形（填充语义，GUI 元素用；画质优先）
// 结构：四条直边与中部为轴对齐区域（边缘覆盖率恒为 0/100%，无需抗锯齿）走行填充快路径；
// 仅四个 r×r 角部正方形逐像素做 8×8 超采样覆盖率混合（采样点取子像素网格中心）。
// 边界情况：
//   - 宽/高 <= 0：不绘制；半径 < 0：按 0 处理；
//   - 四角全 0：整委托给 gfx_draw_rectangle（含 B1 行直写快路径）；
//   - 邻角半径和超过所在边长：四角按比例统一缩小（CSS 半径缩放规则，保持形状比例）；
//   - 半径 1~2px 的小角、宽高仅数像素的退化形状：超采样网格比特征细，覆盖率自然正确；
//   - 屏幕边界与裁剪矩形（gfx_set_clip）：所有写入前预夹，脏区只覆盖可见部分。
// ===============================================================================

#define GFX_ROUNDED_RECT_AA (8)  // 角部超采样网格边长（8×8=64 子采样/像素）
#define GFX_ROUNDED_RECT_AA_N (GFX_ROUNDED_RECT_AA * GFX_ROUNDED_RECT_AA)

// 角部像素覆盖率（0..AA_N）：角弧圆心 (cx, cy)（绝对坐标，浮点），半径 rr，像素 (px, py)
static int32_t gfx_rounded_corner_coverage(float cx, float cy, float rr, int32_t px, int32_t py) {
    int32_t count = 0;
    float r2 = rr * rr;
    for (int32_t j = 0; j < GFX_ROUNDED_RECT_AA; j++) {
        float sy = (float)py + ((float)j + 0.5f) / GFX_ROUNDED_RECT_AA;
        float dy2 = (sy - cy) * (sy - cy);
        for (int32_t i = 0; i < GFX_ROUNDED_RECT_AA; i++) {
            float sx = (float)px + ((float)i + 0.5f) / GFX_ROUNDED_RECT_AA;
            float dx = sx - cx;
            if (dx * dx + dy2 <= r2) count++;
        }
    }
    return count;
}

// 角部单像素写入（覆盖率 cov ∈ [0, AA_N]；mode 语义同 alpha 字模绘制：
// 0-按覆盖率向黑混合 1/>=4-按覆盖率混合前景色 2-覆盖率过半反转 3-覆盖率加权叠加）
static void gfx_rounded_corner_put(Nano_GFX *gfx, int32_t px, int32_t py, int32_t cov,
    uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    if (cov <= 0) return;
    // 像素函数不含裁剪，角部逐像素自查屏幕边界与裁剪矩形
    if (px < 0 || py < 0 || px >= (int32_t)gfx->width || py >= (int32_t)gfx->height) return;
    if (px < gfx->clip_x0 || px >= gfx->clip_x1 || py < gfx->clip_y0 || py >= gfx->clip_y1) return;
    uint8_t a8 = (uint8_t)((cov * 255 + GFX_ROUNDED_RECT_AA_N / 2) / GFX_ROUNDED_RECT_AA_N);
    if (mode == 0) {
        gfx_blend_pixel(gfx, (uint32_t)px, (uint32_t)py, 0, 0, 0, a8);
    }
    else if (mode == 2) {
        if (a8 >= 128) gfx_reverse_pixel(gfx, (uint32_t)px, (uint32_t)py);
    }
    else if (mode == 3) {
        gfx_add_pixel(gfx, (uint32_t)px, (uint32_t)py,
                      (uint8_t)((red * a8 + 127) / 255),
                      (uint8_t)((green * a8 + 127) / 255),
                      (uint8_t)((blue * a8 + 127) / 255));
    }
    else if (mode >= 4) {
        // mode>=4 为定值 alpha（语义同 gfx_draw_point）：角部须把覆盖率乘进 alpha，
        // 否则满覆盖像素会按不透明色写入，四角出现比直边更深的“扇形阴影”（半透明圆角矩形）。
        uint8_t alpha = (uint8_t)((a8 * mode + 127) / 255);
        gfx_blend_pixel(gfx, (uint32_t)px, (uint32_t)py, red, green, blue, alpha);
    }
    else {
        // mode==1：按覆盖率混合前景色（抗锯齿圆角的既有语义）
        gfx_blend_pixel(gfx, (uint32_t)px, (uint32_t)py, red, green, blue, a8);
    }
}

// 直边/中部行段填充（端点含）：预夹屏幕与裁剪矩形；mode<=3 走行直写快路径，
// mode>=4（定值 alpha）逐像素混合
static void gfx_rounded_span(Nano_GFX *gfx, int32_t x0, int32_t x1, int32_t y,
    uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    if (y < 0 || y >= (int32_t)gfx->height) return;
    if (y < gfx->clip_y0 || y >= gfx->clip_y1) return;
    if (x0 < 0) x0 = 0;
    if (x0 < gfx->clip_x0) x0 = gfx->clip_x0;
    if (x1 >= (int32_t)gfx->width) x1 = (int32_t)gfx->width - 1;
    if (x1 >= gfx->clip_x1) x1 = gfx->clip_x1 - 1;
    if (x0 > x1) return;
    if (mode <= 3) {
        gfx_fill_hline_fast(gfx, x0, x1, y, red, green, blue, mode);
    }
    else {
        for (int32_t x = x0; x <= x1; x++) {
            gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y, red, green, blue, mode);
        }
    }
}

// 单个角部（r>0 时调用）：遍历 r×r 角部正方形逐像素混合
// corner：0-左上 1-右上 2-右下 3-左下；角弧圆心位于角部正方形靠矩形内部的对角顶点
static void gfx_rounded_corner(Nano_GFX *gfx, int32_t x0, int32_t y0, int32_t w, int32_t h,
    int32_t corner, int32_t r, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    if (r <= 0) return;
    // 角部正方形绝对范围 [bx, bx+r) × [by, by+r) 与圆心 (cx, cy)
    int32_t bx, by;
    float cx, cy;
    switch (corner) {
        case 0:  bx = x0;         by = y0;         cx = (float)(x0 + r);     cy = (float)(y0 + r);     break; // 左上
        case 1:  bx = x0 + w - r; by = y0;         cx = (float)(x0 + w - r); cy = (float)(y0 + r);     break; // 右上
        case 2:  bx = x0 + w - r; by = y0 + h - r; cx = (float)(x0 + w - r); cy = (float)(y0 + h - r); break; // 右下
        default: bx = x0;         by = y0 + h - r; cx = (float)(x0 + r);     cy = (float)(y0 + h - r); break; // 左下
    }
    for (int32_t py = by; py < by + r; py++) {
        for (int32_t px = bx; px < bx + r; px++) {
            gfx_rounded_corner_put(gfx, px, py,
                gfx_rounded_corner_coverage(cx, cy, (float)r, px, py), red, green, blue, mode);
        }
    }
}

void gfx_draw_rounded_rectangle(Nano_GFX *gfx, int32_t x0, int32_t y0, int32_t width, int32_t height,
    int32_t radius_tl, int32_t radius_tr, int32_t radius_br, int32_t radius_bl,
    uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    if (width <= 0 || height <= 0) return;
    // 整体在屏幕/裁剪区外：直接返回
    if (x0 + width <= 0 || y0 + height <= 0) return;
    if (x0 >= (int32_t)gfx->width || y0 >= (int32_t)gfx->height) return;
    if (x0 + width <= gfx->clip_x0 || y0 + height <= gfx->clip_y0) return;
    if (x0 >= gfx->clip_x1 || y0 >= gfx->clip_y1) return;

    int32_t r_tl = radius_tl, r_tr = radius_tr, r_br = radius_br, r_bl = radius_bl;
    if (r_tl < 0) r_tl = 0;
    if (r_tr < 0) r_tr = 0;
    if (r_br < 0) r_br = 0;
    if (r_bl < 0) r_bl = 0;

    // 全直角：委托给 gfx_draw_rectangle（含 B1 行直写快路径）。
    // 先按屏幕预夹：gfx_draw_rectangle 的 uint32 参数语义对负坐标不安全（回绕）
    if (r_tl == 0 && r_tr == 0 && r_br == 0 && r_bl == 0) {
        int32_t cx0 = (x0 < 0) ? 0 : x0;
        int32_t cy0 = (y0 < 0) ? 0 : y0;
        int32_t cx1 = (x0 + width > (int32_t)gfx->width) ? (int32_t)gfx->width : x0 + width;
        int32_t cy1 = (y0 + height > (int32_t)gfx->height) ? (int32_t)gfx->height : y0 + height;
        if (cx0 < cx1 && cy0 < cy1) {
            gfx_draw_rectangle(gfx, (uint32_t)cx0, (uint32_t)cy0, (uint32_t)(cx1 - cx0), (uint32_t)(cy1 - cy0),
                               red, green, blue, mode);
        }
        return;
    }

    // 邻角半径和超过所在边长：四角按比例统一缩小（CSS 半径缩放规则）
    float k = 1.0f;
    if (r_tl + r_tr > width)  { float t = (float)width  / (float)(r_tl + r_tr); if (t < k) k = t; }
    if (r_bl + r_br > width)  { float t = (float)width  / (float)(r_bl + r_br); if (t < k) k = t; }
    if (r_tl + r_bl > height) { float t = (float)height / (float)(r_tl + r_bl); if (t < k) k = t; }
    if (r_tr + r_br > height) { float t = (float)height / (float)(r_tr + r_br); if (t < k) k = t; }
    if (k < 1.0f) {
        r_tl = (int32_t)((float)r_tl * k);
        r_tr = (int32_t)((float)r_tr * k);
        r_br = (int32_t)((float)r_br * k);
        r_bl = (int32_t)((float)r_bl * k);
    }

    int32_t r_top = (r_tl > r_tr) ? r_tl : r_tr;       // 顶带高度
    int32_t r_bottom = (r_bl > r_br) ? r_bl : r_br;    // 底带高度

    // 对角弧行范围重叠的边界情况（如左上/右下角半径均接近全高——同侧边对的约束管不到
    // 对角）：带模型要求顶/底带不重叠，否则中带语义失效且 mode>=4 会重复混合。
    // 处理：再按比例统一缩小至顶底带恰好相接（形状仍为合法圆角矩形，比例不变）
    if (r_top + r_bottom > height) {
        float k2 = (float)height / (float)(r_top + r_bottom);
        r_tl = (int32_t)((float)r_tl * k2);
        r_tr = (int32_t)((float)r_tr * k2);
        r_br = (int32_t)((float)r_br * k2);
        r_bl = (int32_t)((float)r_bl * k2);
        r_top = (r_tl > r_tr) ? r_tl : r_tr;
        r_bottom = (r_bl > r_br) ? r_bl : r_br;
    }

    // 顶带：角部弧所在行，直边段在两角之间（角半径不等时，较小角下方的行直边延伸至边）
    for (int32_t yy = 0; yy < r_top; yy++) {
        int32_t xl = (yy < r_tl) ? x0 + r_tl : x0;
        int32_t xr = (yy < r_tr) ? x0 + width - r_tr - 1 : x0 + width - 1;
        gfx_rounded_span(gfx, xl, xr, y0 + yy, red, green, blue, mode);
    }
    // 中带：全宽直填
    for (int32_t yy = r_top; yy < height - r_bottom; yy++) {
        gfx_rounded_span(gfx, x0, x0 + width - 1, y0 + yy, red, green, blue, mode);
    }
    // 底带：同顶带对称
    for (int32_t yy = height - r_bottom; yy < height; yy++) {
        int32_t xl = (yy >= height - r_bl) ? x0 + r_bl : x0;
        int32_t xr = (yy >= height - r_br) ? x0 + width - r_br - 1 : x0 + width - 1;
        gfx_rounded_span(gfx, xl, xr, y0 + yy, red, green, blue, mode);
    }

    // 四个角部：r×r 正方形逐像素覆盖率混合
    gfx_rounded_corner(gfx, x0, y0, width, height, 0, r_tl, red, green, blue, mode);
    gfx_rounded_corner(gfx, x0, y0, width, height, 1, r_tr, red, green, blue, mode);
    gfx_rounded_corner(gfx, x0, y0, width, height, 2, r_br, red, green, blue, mode);
    gfx_rounded_corner(gfx, x0, y0, width, height, 3, r_bl, red, green, blue, mode);
}

// 显示汉字
// x,y:起点坐标
// mode:0,反色显示;1,正常显示
void gfx_draw_char(
    Nano_GFX *gfx, uint32_t x, uint32_t y, const uint8_t *glyph,
    uint8_t font_width, uint8_t font_height,
    uint8_t red, uint8_t green, uint8_t blue, uint8_t mode
) {
    int32_t row_bytes = (font_height + 8 - 1) / 8;
    int32_t col_bytes = font_width;
    for (int32_t j = 0; j < row_bytes; j++) {
        int32_t bits = (j == (row_bytes-1)) ? (8 - ((8 * row_bytes) % font_height)) : 8;
        for (int32_t i = 0; i < col_bytes; i++) {
            uint8_t g = glyph[j * col_bytes + i];
            for (int32_t b = 0; b < bits; b++) {
                uint32_t px = x + i;
                uint32_t py = y + j*8 + b;
                if (px < 0 || px >= gfx->width || py < 0 || py >= gfx->height) continue;
                // if ((g >> b) & 0x1) {
                //     gfx_set_pixel(gfx, px, py, red, green, blue);
                // }
                // else if (mode == 0) {
                //     gfx_add_pixel(gfx, px, py, red, green, blue);
                // }
                if ((g >> b) & 0x1) {
                    gfx_draw_point(gfx, (x+i), (y+j*8+b), red, green, blue, mode);
                }
                else if (mode == 0) {
                    gfx_draw_point(gfx, (x+i), (y+j*8+b), red, green, blue, !mode);
                }
            }
        }
    }
}


// 绘制一行文本
// mode: 1 - 正显，不修改底色
void gfx_draw_textline(Nano_GFX *gfx, wchar_t *line, uint32_t x, uint32_t y, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    uint32_t x_pos = x;
    uint32_t y_pos = y;
    uint32_t len = wcslen(line); // 循环条件内 wcslen 是 O(n^2)，提出
    for (uint32_t i = 0; i < len; i++) {
        uint32_t current_char = line[i];
        uint8_t font_width = 12;
        uint8_t font_height = 12;
        const uint8_t *glyph = gfx_get_glyph(gfx, current_char, &font_width, &font_height);
        if (!glyph) {
            // printf("出现了字库之外的字符！\n");
            glyph = gfx_get_glyph(gfx, 12307, &font_width, &font_height); // 用字脚符号“〓”代替，参考https://ja.wikipedia.org/wiki/下駄記号
        }
        if (x_pos + font_width >= gfx->width) {
            break;
        }
        gfx_draw_char(gfx, x_pos, y_pos, glyph, font_width, font_height, red, green, blue, mode);
        x_pos += font_width;
    }
}


/* ============================================================================
 * 统一字体接口（声明与字体参数约定见 graphics.h）
 *
 * 二值点阵字模按“行顶”直接绘制；alpha 字模按基线绘制：
 *   drawX = penX + xOffset; drawY = baselineY - yOffset; penX += xAdvance
 *   baseline_y = y_top + gfx_font_baseline(font_id)
 * alpha 字模为 4bpp（0..15），映射到 8bit 覆盖率时 a8 = q * 17 = (q << 4) | q
 * ========================================================================== */

// 缓存槽位能容纳的最大字模。
//  * 矢量字体通路（LLOS_FONT_TTF）：字形是**现栅格化**的，必须能缓存住常用字号，
//    否则每帧重复栅格化会拖垮帧率；48x48 覆盖到 36px（最大 48x38）。
//  * 烧录字模通路：保持原样 24x24（12/16/18px 命中缓存；24/32/36px 走
//    下面的静态 scratch 回退路径，因为烧录位图的解码很便宜）。
#if LLOS_FONT_TTF
#define GFX_ALPHA_GLYPH_MAX_W (48)
#define GFX_ALPHA_GLYPH_MAX_H (48)
#else
#define GFX_ALPHA_GLYPH_MAX_W (24)
#define GFX_ALPHA_GLYPH_MAX_H (24)
#endif

// 回退路径的静态解码缓冲：需覆盖全部 alpha 字体（36px 最大字模 48x38，留余量）。
// alpha 字体只在 Core0 渲染任务上使用（同缓存的无锁前提），故用静态单缓冲而非栈缓冲。
#define GFX_ALPHA_BIG_MAX_W (64)
#define GFX_ALPHA_BIG_MAX_H (56)
static uint8_t s_alpha_big[GFX_ALPHA_BIG_MAX_W * GFX_ALPHA_BIG_MAX_H];

// alpha 字模访问函数原型（与 gfx_font_12_get_glyph / gfx_font_16_get_glyph 一致）
typedef uint8_t (*Gfx_Font_Get_Glyph_Fn)(uint32_t codepoint, uint8_t *alpha,
                                         uint8_t *w, uint8_t *h,
                                         int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance);

// ============================================================================
// 字体 id → 像素字号
//
// id 命名空间（见 graphics.h）：
//   0..63        历史字面 id（BITMAP_12 / ALPHA_12 / ALPHA_16 / ALPHA_18/24/32/36）
//   0x100|role   语义档位（GFX_FONT_SMALL / MEDIUM / LARGE），px 由 font_scale 现取
//   0x200|px     显式像素字号（_px 系列 API 内部使用）
//   0x400        字重（GFX_FONT_BOLD；与上面三段正交，解析前先剥掉）
//
// 历史 id 的语义映射（产品口径）：
//   GFX_FONT_ALPHA_12 → 中号（中号 = 标准正文；320x240 下恰为 12px）
//   GFX_FONT_ALPHA_16 → 大号（320x240 下恰为 16px）
// 于是"同一份代码在更高逻辑分辨率下自动变大"，且在 320x240 下取到的仍是 12px / 16px
//（与改造前相同；字形来源由烧录字模换成了矢量字体，细节见 gfx_font_ttf.c）。
// ============================================================================
static int32_t gfx_font_px_for_id(uint32_t font_id) {
    font_id = GFX_FONT_BASE_ID(font_id);
    if ((font_id & GFX_FONT_ID_PX_FLAG) != 0u) {
        return (int32_t)(font_id & 0xFFu);
    }
    if ((font_id & GFX_FONT_ID_ROLE_FLAG) != 0u) {
        uint32_t role = font_id & 0x7Fu;
        if (role >= (uint32_t)FONT_ROLE_COUNT) return 0;
        return font_scale_px((font_role_t)role);
    }
    switch (font_id) {
        case GFX_FONT_ALPHA_12: return font_scale_px(FONT_ROLE_MEDIUM);
        case GFX_FONT_ALPHA_16: return font_scale_px(FONT_ROLE_LARGE);
        case GFX_FONT_ALPHA_18: return 18;
        case GFX_FONT_ALPHA_24: return 24;
        case GFX_FONT_ALPHA_32: return 32;
        case GFX_FONT_ALPHA_36: return 36;
        default:                return 0;    // 二值点阵等
    }
}

// 像素字号 → 最接近的「烧录字模」取字函数（矢量字体不可用时的回落路径）
static Gfx_Font_Get_Glyph_Fn gfx_font_nearest_baked(int32_t px) {
    static const int32_t  sizes[6] = { 12, 16, 18, 24, 32, 36 };
    static const uint32_t ids[6]   = { GFX_FONT_ALPHA_12, GFX_FONT_ALPHA_16, GFX_FONT_ALPHA_18,
                                       GFX_FONT_ALPHA_24, GFX_FONT_ALPHA_32, GFX_FONT_ALPHA_36 };
    int32_t best = 0, i;
    for (i = 1; i < 6; i++) {
        int32_t d = sizes[i] - px, db = sizes[best] - px;
        if (d < 0) d = -d;
        if (db < 0) db = -db;
        if (d < db) best = i;
    }
    switch (ids[best]) {
        case GFX_FONT_ALPHA_12: return gfx_font_12_get_glyph;
        case GFX_FONT_ALPHA_16: return gfx_font_16_get_glyph;
        case GFX_FONT_ALPHA_18: return gfx_font_18_get_glyph;
        case GFX_FONT_ALPHA_24: return gfx_font_24_get_glyph;
        case GFX_FONT_ALPHA_32: return gfx_font_32_get_glyph;
        case GFX_FONT_ALPHA_36: return gfx_font_36_get_glyph;
        default:                return NULL;
    }
}

// 按字体ID取 alpha 字模访问函数；非 alpha 字体（二值点阵）返回 NULL。
// synthetic_bold（可传 NULL）：Bold 请求没有真实 Bold face 时置 1，调用方在绘制时
// 对覆盖率做 1px 横向膨胀（预置点阵/烧录字模/只有 Regular 的 TTF 都走这条路）。
static Gfx_Font_Get_Glyph_Fn gfx_font_alpha_accessor(uint32_t font_id, int32_t *synthetic_bold) {
    int32_t px = gfx_font_px_for_id(font_id);
    int32_t bold = GFX_FONT_IS_BOLD(font_id);
    if (synthetic_bold != NULL) *synthetic_bold = 0;
    if (px <= 0) return NULL;                 // 二值点阵：没有 alpha 字模
#if LLOS_FONT_TTF
    // 矢量字体通路优先：字形全部由 stb_truetype 现取现栅格化（每 px/字重一个 thunk，
    // 函数指针即字体身份 ⇒ 字形缓存天然按字号与字重区分）。
    {
        Gfx_Font_Fetch_Fn fn = NULL;
        if (bold) {
            fn = gfx_font_ttf_fetch_for_px_w((uint32_t)px, GFX_TTF_WEIGHT_BOLD);
            if (fn != NULL) return fn;        // 真实 Bold
            // 没有配套 Bold：不要掉到烧录字模！继续取同一 TTF 的 Regular thunk，
            // 由绘制层做 1px 膨胀。否则 LLOS_FONT_BAKED=0 时（WASM）烧录字模是空桩，
            // 粗体文本会整段不可见（YaHeiConsolas 等无 Bold 字体即此坑）。
            if (synthetic_bold != NULL) *synthetic_bold = 1;
        }
        fn = gfx_font_ttf_fetch_for_px((uint32_t)px);
        if (fn != NULL) return fn;            // Regular（或合成粗体的字形来源）
    }
#endif
    // TTF 不可用：回落烧录字模；Bold 同样由绘制层做合成粗体
    if (bold && synthetic_bold != NULL) *synthetic_bold = 1;
    return gfx_font_nearest_baked(px);
}

// ===================== alpha 字模缓存（B2 字体渲染优化） =====================
// 每字符两次 get_glyph（元数据 + 4bpp RLE 解码）是文本密集界面的绘制侧主开销，
// 且 UI 文本字符集高度重复。缓存解码结果（元数据 + 每像素 0..15 覆盖率）于 PSRAM，
// tick 式 LRU 淘汰；缺字（字库中不存在）同样缓存（found=0），避免缺字重的文本反复查表。
// 仅 Core0 渲染任务使用 alpha 字体（Core1 忙提示走二值点阵路径），无需跨核锁。
// PSRAM 分配失败时回退原“两次调用 + 栈上解码”路径（行为不变）。
// 注意：缓存项指针仅在下一次缓存访问前有效（可能被后续 LRU 淘汰覆写）。

#ifndef GFX_GLYPH_CACHE_SIZE
#define GFX_GLYPH_CACHE_SIZE (192)   // 192 槽 × 2328B ≈ 436KB PSRAM（TTF 48x48 槽位）
#endif

typedef struct {
    Gfx_Font_Get_Glyph_Fn get_glyph; // 字体身份（12/16px 包装函数地址，天然区分字体）
    uint32_t codepoint;              // 码点
    uint32_t tick;                   // LRU 时间戳（单调递增）
    uint8_t  valid;                  // 槽位有效
    uint8_t  found;                  // 字库中存在（0 = 缺字缓存）
    uint8_t  w, h;
    int8_t   x_offset, y_offset;
    uint8_t  x_advance;
    uint8_t  alpha[GFX_ALPHA_GLYPH_MAX_W * GFX_ALPHA_GLYPH_MAX_H]; // 每像素 1 字节，取值 0..15
} Gfx_Glyph_Cache_Entry;

static Gfx_Glyph_Cache_Entry *s_glyph_cache = NULL;
static uint32_t s_glyph_cache_tick = 0;
static uint8_t  s_glyph_cache_alloc_failed = 0;

// 查缓存，未命中则解码填充（解码直写缓存槽，零栈拷贝）；
// 返回 NULL 表示缓存不可用（PSRAM 分配失败 / 字形超槽容量），调用方走原栈上路径
static const Gfx_Glyph_Cache_Entry *gfx_glyph_cache_get(Gfx_Font_Get_Glyph_Fn get_glyph, uint32_t codepoint) {
    if (s_glyph_cache == NULL) {
        if (s_glyph_cache_alloc_failed) return NULL;
        s_glyph_cache = (Gfx_Glyph_Cache_Entry *)platform_calloc(GFX_GLYPH_CACHE_SIZE, sizeof(Gfx_Glyph_Cache_Entry));
        if (s_glyph_cache == NULL) {
            s_glyph_cache_alloc_failed = 1;
            return NULL;
        }
    }

    Gfx_Glyph_Cache_Entry *victim = &s_glyph_cache[0];
    for (int32_t i = 0; i < GFX_GLYPH_CACHE_SIZE; i++) {
        Gfx_Glyph_Cache_Entry *e = &s_glyph_cache[i];
        if (e->valid && e->get_glyph == get_glyph && e->codepoint == codepoint) {
            e->tick = ++s_glyph_cache_tick;
            return e;
        }
        if (!e->valid) {
            victim = e; // 空槽优先（一旦选中空槽，下方 LRU 比较自动失效）
        }
        else if (victim->valid && e->tick < victim->tick) {
            victim = e;
        }
    }

    // 未命中：先取元数据（超大字形放不进槽位，不缓存，返回 NULL 走栈上路径）
    uint8_t w = 0, h = 0, x_advance = 0;
    int8_t x_offset = 0, y_offset = 0;
    uint8_t found = get_glyph(codepoint, NULL, &w, &h, &x_offset, &y_offset, &x_advance);
    if (found && (w > GFX_ALPHA_GLYPH_MAX_W || h > GFX_ALPHA_GLYPH_MAX_H)) {
        return NULL;
    }
    if (found && w > 0 && h > 0) {
        get_glyph(codepoint, victim->alpha, &w, &h, &x_offset, &y_offset, &x_advance);
    }
    victim->get_glyph = get_glyph;
    victim->codepoint = codepoint;
    victim->found = found;
    victim->w = w;
    victim->h = h;
    victim->x_offset = x_offset;
    victim->y_offset = y_offset;
    victim->x_advance = x_advance;
    victim->tick = ++s_glyph_cache_tick;
    victim->valid = 1; // 最后置位（单线程内无并发，仅为可读性）
    return victim;
}

// 作废整个字形缓存（切换字体文件后必须调用：缓存键是取字函数指针，不含文件路径，
// 同一个 px 对应同一个 thunk，换文件后旧字形会被错误复用）
void gfx_glyph_cache_flush(void) {
    int32_t i;
    if (s_glyph_cache == NULL) return;
    for (i = 0; i < GFX_GLYPH_CACHE_SIZE; i++) {
        s_glyph_cache[i].valid = 0;
        s_glyph_cache[i].found = 0;
        s_glyph_cache[i].tick = 0;
    }
    s_glyph_cache_tick = 0;
}

// 字体行高：同一套字体行高固定，与字符无关
int32_t gfx_font_line_height(uint32_t font_id) {
    int32_t px = gfx_font_px_for_id(font_id);
    int32_t weight = GFX_FONT_IS_BOLD(font_id) ? GFX_TTF_WEIGHT_BOLD : GFX_TTF_WEIGHT_REGULAR;
    if (px > 0) {
#if LLOS_FONT_TTF
        // 矢量字体：行高由「字符集墨盒范围」现算（与字模提取同口径），按 (weight, px) 缓存。
        // Bold 不可用时 _w 内部自动回落到 Regular 度量（合成粗体不改变行高）。
        if (gfx_font_ttf_usable()) {
            int32_t lh = gfx_font_ttf_line_height_w(weight, (uint32_t)px);
            if (lh > 0) return lh;
        }
#endif
        // 烧录字模回落：取最接近字号的常量（见各字模头 MCU_FONT_LINE_HEIGHT）
        {
            static const int32_t sizes[6] = { 12, 16, 18, 24, 32, 36 };
            static const int32_t hs[6]    = { 15, 18, 23, 30, 41, 45 };
            int32_t best = 0, k;
            for (k = 1; k < 6; k++) {
                int32_t d = sizes[k] - px, db = sizes[best] - px;
                if (d < 0) d = -d;
                if (db < 0) db = -db;
                if (d < db) best = k;
            }
            return hs[best];
        }
    }
    // 二值点阵：字高12 + 行间距1
    return 13;
}

// 基线：行顶到基线的距离
int32_t gfx_font_baseline(uint32_t font_id) {
    int32_t px = gfx_font_px_for_id(font_id);
    int32_t weight = GFX_FONT_IS_BOLD(font_id) ? GFX_TTF_WEIGHT_BOLD : GFX_TTF_WEIGHT_REGULAR;
    if (px > 0) {
#if LLOS_FONT_TTF
        if (gfx_font_ttf_usable()) {
            int32_t bl = gfx_font_ttf_baseline_w(weight, (uint32_t)px);
            if (bl > 0) return bl;
        }
#endif
        {
            static const int32_t sizes[6] = { 12, 16, 18, 24, 32, 36 };
            static const int32_t bs[6]    = { 12, 14, 18, 23, 32, 35 };
            int32_t best = 0, k;
            for (k = 1; k < 6; k++) {
                int32_t d = sizes[k] - px, db = sizes[best] - px;
                if (d < 0) d = -d;
                if (db < 0) db = -db;
                if (d < db) best = k;
            }
            return bs[best];
        }
    }
    // 二值点阵：无基线概念，取字模底缘
    return 12;
}

// 逐字符笔位步进宽度（'\n' 为 0；缺字时返回回退字符的宽度）
int32_t gfx_font_char_advance(uint32_t font_id, uint32_t codepoint) {
    if (codepoint == (uint32_t)'\n') return 0;

    Gfx_Font_Get_Glyph_Fn get_glyph = gfx_font_alpha_accessor(font_id, NULL);
    if (get_glyph) {
        const Gfx_Glyph_Cache_Entry *ce = gfx_glyph_cache_get(get_glyph, codepoint);
        if (ce == NULL) {
            // 缓存不可用：原路径（仅取元数据）
            uint8_t x_advance = 0;
            if (!get_glyph(codepoint, NULL, NULL, NULL, NULL, NULL, &x_advance)) {
                // 缺字时用 '?' 代替
                if (!get_glyph((uint32_t)'?', NULL, NULL, NULL, NULL, NULL, &x_advance)) {
                    x_advance = 0;
                }
            }
            return (int32_t)x_advance;
        }
        if (ce->found) return (int32_t)ce->x_advance;
        // 缺字时用 '?' 代替（'?' 亦经缓存）
        const Gfx_Glyph_Cache_Entry *cq = gfx_glyph_cache_get(get_glyph, (uint32_t)'?');
        return (cq != NULL && cq->found) ? (int32_t)cq->x_advance : 0;
    }

    // 二值点阵字模：半角 6px，全角 12px
    return (codepoint < 127) ? FONT_WIDTH_HALF : FONT_WIDTH_FULL;
}

// 在笔位处绘制一个 alpha 字符（内部实现，供各 alpha 字体共用）
// pen_x: 当前笔位横坐标; baseline_y: 基线纵坐标
// mode: 语义同 gfx_draw_point：0-置黑 1-置色 2-异或 3-加色 >=4-Alpha混合
//       字模 4bpp alpha 作为像素覆盖率参与计算；为保证边缘平滑，
//       mode 1 与 >=4 均按覆盖率将前景色混合到背景（即抗锯齿渲染）
// 返回笔位步进宽度（x_advance）；字符不在字库中或字模超大时返回 0（不推进笔位）
// synth_bold：没有真实 Bold face 时，对覆盖率做 1px 横向膨胀（max(q, 左邻)）。
//
// B2 优化：字模经 gfx_glyph_cache_get 取解码缓存（消除每字符两次 get_glyph 与
// 栈上解码）；RGB565 路径按行直写帧缓冲——行/列范围按屏幕与裁剪矩形预夹，
// mode 分支外提，混合公式与原逐像素路径逐位一致（a8 = q*17，四舍五入 (…+127)/255）。
static PLATFORM_IRAM int32_t gfx_draw_glyph_alpha_impl(Nano_GFX *gfx, Gfx_Font_Get_Glyph_Fn get_glyph,
                                         uint32_t codepoint, int32_t pen_x, int32_t baseline_y,
                                         uint8_t red, uint8_t green, uint8_t blue, uint8_t mode,
                                         int32_t synth_bold) {
    uint8_t w = 0, h = 0, x_advance = 0;
    int8_t x_offset = 0, y_offset = 0;
    const uint8_t *alpha = NULL;
    // 缓存不可用时的回退解码缓冲（超大字形 / 缓存分配失败）
    uint8_t *alpha_stack = s_alpha_big;

    const Gfx_Glyph_Cache_Entry *ce = gfx_glyph_cache_get(get_glyph, codepoint);
    if (ce != NULL) {
        if (!ce->found) return 0; // 缺字缓存
        w = ce->w; h = ce->h;
        x_offset = ce->x_offset; y_offset = ce->y_offset;
        x_advance = ce->x_advance;
        alpha = ce->alpha;
    } else {
        // 回退：原两次调用 + 栈上解码
        if (!get_glyph(codepoint, NULL, &w, &h, &x_offset, &y_offset, &x_advance)) {
            return 0;
        }
        if (w > GFX_ALPHA_BIG_MAX_W || h > GFX_ALPHA_BIG_MAX_H) {
            return 0; // 超出解码缓冲容量，安全起见跳过
        }
        if (w > 0 && h > 0) {
            get_glyph(codepoint, alpha_stack, &w, &h, &x_offset, &y_offset, &x_advance);
        }
        alpha = alpha_stack;
    }
    if (w == 0 || h == 0) {
        return x_advance; // 空白字形（如空格），只推进笔位
    }

    int32_t draw_x = pen_x + x_offset;
    int32_t draw_y = baseline_y - y_offset;

    // 行/列范围按屏幕与裁剪矩形预夹（消除逐像素边界与裁剪检查）
    int32_t i0 = 0;
    if (draw_x + i0 < 0) i0 = -draw_x;
    if (draw_x + i0 < gfx->clip_x0) i0 = gfx->clip_x0 - draw_x;
    int32_t i1 = (int32_t)w;
    if (draw_x + i1 > (int32_t)gfx->width) i1 = (int32_t)gfx->width - draw_x;
    if (draw_x + i1 > gfx->clip_x1) i1 = gfx->clip_x1 - draw_x;
    int32_t j0 = 0;
    if (draw_y + j0 < 0) j0 = -draw_y;
    if (draw_y + j0 < gfx->clip_y0) j0 = gfx->clip_y0 - draw_y;
    int32_t j1 = (int32_t)h;
    if (draw_y + j1 > (int32_t)gfx->height) j1 = (int32_t)gfx->height - draw_y;
    if (draw_y + j1 > gfx->clip_y1) j1 = gfx->clip_y1 - draw_y;
    if (i0 >= i1 || j0 >= j1) return x_advance; // 完全在可视区外

    gfx_dirty_expand(gfx, draw_x + i0, draw_y + j0, draw_x + i1, draw_y + j1);

    if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint16_t fg565 = rgb888_to_rgb565(
            (mode == 0) ? 0 : red, (mode == 0) ? 0 : green, (mode == 0) ? 0 : blue);
        for (int32_t j = j0; j < j1; j++) {
            int32_t py = draw_y + j;
            uint32_t off = 0;
            uint16_t *px = gfx->rgb565_access(gfx, (uint32_t)(draw_x + i0), (uint32_t)py, &off);
            px += off;
            const uint8_t *ar = alpha + j * w + i0;
            if (mode == 2) {
                // 异或无中间态，覆盖率过半才反转（a8=q*17>=128 ⇔ q>=8）
                for (int32_t i = i0; i < i1; i++) {
                    uint8_t q = *ar++;
                    if (synth_bold && i > 0 && ar[-2] > q) q = ar[-2];
                    if (q >= 8) {
                        uint16_t v = *px;
                        *px = (v == 0) ? 0xFFFF : 0;
                    }
                    px++;
                }
            } else if (mode == 3) {
                // 加色：颜色按覆盖率加权后叠加
                for (int32_t i = i0; i < i1; i++) {
                    uint8_t q = *ar++;
                    if (synth_bold && i > 0 && ar[-2] > q) q = ar[-2];
                    if (q == 0) { px++; continue; }
                    uint32_t a8 = (uint32_t)((q << 4) | q);
                    uint16_t v = *px;
                    *px = rgb888_to_rgb565(
                        MIN(255, RGB565_R(v) + (uint8_t)((red   * a8 + 127) / 255)),
                        MIN(255, RGB565_G(v) + (uint8_t)((green * a8 + 127) / 255)),
                        MIN(255, RGB565_B(v) + (uint8_t)((blue  * a8 + 127) / 255)));
                    px++;
                }
            } else {
                // 置黑(mode 0)/置色(mode 1)/Alpha混合(mode >= 4)：按覆盖率将前景色混合到背景
                for (int32_t i = i0; i < i1; i++) {
                    uint8_t q = *ar++;
                    if (synth_bold && i > 0 && ar[-2] > q) q = ar[-2];
                    if (q == 0) { px++; continue; }
                    if (q == 15) { *px = fg565; px++; continue; } // 全覆盖直写
                    uint32_t a8 = (uint32_t)((q << 4) | q);
                    uint32_t inv = 255 - a8;
                    uint16_t v = *px;
                    *px = rgb888_to_rgb565(
                        (uint8_t)((a8 * ((mode == 0) ? 0 : red)   + inv * RGB565_R(v) + 127) / 255),
                        (uint8_t)((a8 * ((mode == 0) ? 0 : green) + inv * RGB565_G(v) + 127) / 255),
                        (uint8_t)((a8 * ((mode == 0) ? 0 : blue)  + inv * RGB565_B(v) + 127) / 255));
                    px++;
                }
            }
        }
    } else {
        // RGB888 等其余色彩模式：保留原逐像素路径（玲珑仪 llgfx 文本，量小）
        for (int32_t j = 0; j < h; j++) {
            int32_t py = draw_y + j;
            if (py < 0 || py >= (int32_t)gfx->height) continue;
            if (py < gfx->clip_y0 || py >= gfx->clip_y1) continue;
            for (int32_t i = 0; i < w; i++) {
                uint8_t q = alpha[j * w + i];
                if (synth_bold && i > 0 && alpha[j * w + i - 1] > q) q = alpha[j * w + i - 1];
                if (q == 0) continue;
                int32_t px = draw_x + i;
                if (px < 0 || px >= (int32_t)gfx->width) continue;
                if (px < gfx->clip_x0 || px >= gfx->clip_x1) continue;
                uint8_t a8 = (uint8_t)((q << 4) | q);
                if (mode == 0) {
                    gfx_blend_pixel(gfx, (uint32_t)px, (uint32_t)py, 0, 0, 0, a8);
                }
                else if (mode == 2) {
                    if (a8 >= 128) gfx_reverse_pixel(gfx, (uint32_t)px, (uint32_t)py);
                }
                else if (mode == 3) {
                    gfx_add_pixel(gfx, (uint32_t)px, (uint32_t)py,
                                  (uint8_t)((red * a8 + 127) / 255),
                                  (uint8_t)((green * a8 + 127) / 255),
                                  (uint8_t)((blue * a8 + 127) / 255));
                }
                else {
                    gfx_blend_pixel(gfx, (uint32_t)px, (uint32_t)py, red, green, blue, a8);
                }
            }
        }
    }
    return x_advance;
}

// 在 (x, y_top) 处绘制一个字符，返回实际笔位步进宽度（缺字时绘制回退字符）
int32_t gfx_font_draw_char(Nano_GFX *gfx, uint32_t font_id, uint32_t codepoint, int32_t x, int32_t y_top,
                           uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    if (codepoint == (uint32_t)'\n') return 0;

    int32_t synthetic_bold = 0;
    Gfx_Font_Get_Glyph_Fn get_glyph = gfx_font_alpha_accessor(font_id, &synthetic_bold);
    if (get_glyph) {
        int32_t baseline_y = y_top + gfx_font_baseline(font_id);
        int32_t advance = gfx_draw_glyph_alpha_impl(gfx, get_glyph, codepoint, x, baseline_y,
                                                    red, green, blue, mode, synthetic_bold);
        if (advance == 0) {
            // 缺字时用 '?' 代替
            advance = gfx_draw_glyph_alpha_impl(gfx, get_glyph, (uint32_t)'?', x, baseline_y,
                                                red, green, blue, mode, synthetic_bold);
        }
        return advance;
    }

    // 二值点阵字模：缺字用字脚符号“〓”代替，参考https://ja.wikipedia.org/wiki/下駄記号
    uint8_t font_width = FONT_WIDTH_FULL;
    uint8_t font_height = FONT_HEIGHT;
    const uint8_t *glyph = gfx_get_glyph(gfx, codepoint, &font_width, &font_height);
    if (!glyph) {
        glyph = gfx_get_glyph(gfx, 12307, &font_width, &font_height);
        if (!glyph) return 0;
    }
    gfx_draw_char(gfx, (uint32_t)x, (uint32_t)y_top, glyph, font_width, font_height, red, green, blue, mode);
    // 二值点阵的合成粗体：原位右移 1px 再描一次（XOR 模式双描会相互抵消，保持单描）。
    // 步进宽度不变（与 Regular 完全一致），只影响墨迹。
    if (GFX_FONT_IS_BOLD(font_id) && mode != 2) {
        gfx_draw_char(gfx, (uint32_t)(x + 1), (uint32_t)y_top, glyph, font_width, font_height,
                      red, green, blue, mode);
    }
    return (int32_t)font_width;
}

// 测量一行文本的渲染总宽度（逐字符实际宽度求和），不修改帧缓冲
int32_t gfx_font_measure_text(uint32_t font_id, wchar_t *line) {
    int32_t total_width = 0;
    uint32_t len = wcslen(line); // 循环条件内 wcslen 是 O(n^2)，提出
    for (uint32_t i = 0; i < len; i++) {
        total_width += gfx_font_char_advance(font_id, (uint32_t)line[i]);
    }
    return total_width;
}

/* ============================================================================
 * 可缩放字形（数学排版用，声明与变换约定见 graphics.h）
 *
 * 采样方式：对目标像素做 2×2 超采样，每份样本按逆变换回字模位图做双线性插值
 * （字模位图外一律按 0 处理，即“零填充”，这样缩小后边缘不会发胖）。
 * 缩小（<1.0）时覆盖率偏低是抗锯齿的正常表现；放大时双线性插值足够平滑。
 * ========================================================================== */

float gfx_font_native_size(uint32_t font_id) {
    int32_t px = gfx_font_px_for_id(font_id);
    return (px > 0) ? (float)px : 0.0f;
}

// 取字形元数据（走 alpha 字模缓存；缺字返回 0，adv 为 0）
static const Gfx_Glyph_Cache_Entry *gfx_scaled_glyph_entry(uint32_t font_id, uint32_t codepoint) {
    Gfx_Font_Get_Glyph_Fn get_glyph = gfx_font_alpha_accessor(font_id, NULL);
    if (get_glyph == NULL) return NULL;
    const Gfx_Glyph_Cache_Entry *ce = gfx_glyph_cache_get(get_glyph, codepoint);
    return ce;
}

int32_t gfx_font_glyph_metrics(uint32_t font_id, uint32_t codepoint,
                               float *adv, float *asc, float *desc, float *w, float *lsb) {
    Gfx_Font_Get_Glyph_Fn get_glyph = gfx_font_alpha_accessor(font_id, NULL);
    const Gfx_Glyph_Cache_Entry *ce = (get_glyph != NULL) ? gfx_glyph_cache_get(get_glyph, codepoint) : NULL;
    if (ce == NULL) {
        // 缓存不可用（超大字形 / 缓存分配失败）：直接取元数据，不解码位图。
        // 24/32px 备用大字号的字模全部超过缓存槽位，尺寸计算全靠这里。
        uint8_t gw = 0, gh = 0, advb = 0;
        int8_t xo = 0, yo = 0;
        if (get_glyph == NULL) return 0;
        if (!get_glyph(codepoint, NULL, &gw, &gh, &xo, &yo, &advb)) {
            uint8_t qa = 0;
            if (get_glyph((uint32_t)'?', NULL, NULL, NULL, NULL, NULL, &qa)) {
                if (adv) *adv = (float)qa;
            }
            if (asc) *asc = 0.0f;
            if (desc) *desc = 0.0f;
            if (w) *w = 0.0f;
            if (lsb) *lsb = 0.0f;
            return 0;
        }
        if (adv) *adv = (float)advb;
        if (asc) *asc = (float)yo;
        if (desc) *desc = (float)((int32_t)gh - (int32_t)yo);
        if (w) *w = (float)gw;
        if (lsb) *lsb = (float)xo;
        return 1;
    }
    if (!ce->found) {
        // 缺字：给出回退字符（'?'）的步进，其余为 0，便于调用方兜底
        const Gfx_Glyph_Cache_Entry *cq = gfx_glyph_cache_get(gfx_font_alpha_accessor(font_id, NULL), (uint32_t)'?');
        if (adv) *adv = (cq != NULL && cq->found) ? (float)cq->x_advance : 0.0f;
        if (asc) *asc = 0.0f;
        if (desc) *desc = 0.0f;
        if (w) *w = 0.0f;
        if (lsb) *lsb = 0.0f;
        return 0;
    }
    if (adv) *adv = (float)ce->x_advance;
    if (asc) *asc = (float)ce->y_offset;
    if (desc) *desc = (float)((int32_t)ce->h - (int32_t)ce->y_offset);
    if (w) *w = (float)ce->w;
    if (lsb) *lsb = (float)ce->x_offset;
    return 1;
}

// 字模位图双线性采样（零填充），返回 0..255 覆盖率
static inline float gfx_scaled_sample(const uint8_t *alpha, int32_t w, int32_t h, float i, float j) {
    if (i < -1.0f || j < -1.0f || i > (float)w + 1.0f || j > (float)h + 1.0f) return 0.0f;
    int32_t i0 = (int32_t)floorf(i), j0 = (int32_t)floorf(j);
    float fi = i - (float)i0, fj = j - (float)j0;
    float s = 0.0f;
    for (int32_t dj = 0; dj <= 1; dj++) {
        int32_t jj = j0 + dj;
        if (jj < 0 || jj >= h) continue;
        float wy = (dj == 0) ? (1.0f - fj) : fj;
        if (wy <= 0.0f) continue;
        const uint8_t *row = alpha + (size_t)jj * (size_t)w;
        for (int32_t di = 0; di <= 1; di++) {
            int32_t ii = i0 + di;
            if (ii < 0 || ii >= w) continue;
            float wx = (di == 0) ? (1.0f - fi) : fi;
            if (wx <= 0.0f) continue;
            s += wx * wy * (float)row[ii];
        }
    }
    s *= 17.0f; // 4bpp(0..15) → 0..255
    return s > 255.0f ? 255.0f : s;
}

float gfx_font_draw_glyph_scaled(Nano_GFX *gfx, uint32_t font_id, uint32_t codepoint,
                                 float pen_x, float baseline_y, float em,
                                 float sx, float sy, float shear, int32_t bold,
                                 uint8_t red, uint8_t green, uint8_t blue) {
    // font id 已经是 Bold 字形时，不要再叠加“右移 0.5px 再采”的合成粗体（会过粗）。
    if (GFX_FONT_IS_BOLD(font_id)) bold = 0;
    const Gfx_Glyph_Cache_Entry *ce = gfx_scaled_glyph_entry(font_id, codepoint);
    if (ce == NULL) return 0.0f;
    float native = gfx_font_native_size(font_id);
    if (native <= 0.0f || em <= 0.0f) return 0.0f;
    float kx = em * sx / native;
    float ky = em * sy / native;
    if (kx == 0.0f || ky == 0.0f) return 0.0f;
    float advance = (float)ce->x_advance * kx;
    if (!ce->found || ce->w == 0 || ce->h == 0) return advance; // 空格/缺字

    const uint8_t *alpha = ce->alpha;
    int32_t w = (int32_t)ce->w, h = (int32_t)ce->h;
    float xo = (float)ce->x_offset, yo = (float)ce->y_offset;

    // 目标包围盒：字模四角经变换后的外接矩形
    float v_top = yo, v_bot = yo - (float)h;
    float x0 = INFINITY, x1 = -INFINITY, y0 = INFINITY, y1 = -INFINITY;
    for (int32_t c = 0; c < 4; c++) {
        float u = (c & 1) ? (xo + (float)w) : xo;
        float v = (c & 2) ? v_bot : v_top;
        float X = pen_x + kx * (u + shear * v);
        float Y = baseline_y - ky * v;
        if (X < x0) x0 = X;
        if (X > x1) x1 = X;
        if (Y < y0) y0 = Y;
        if (Y > y1) y1 = Y;
    }
    int32_t px0 = (int32_t)floorf(x0) - 1, px1 = (int32_t)ceilf(x1) + 1;
    int32_t py0 = (int32_t)floorf(y0) - 1, py1 = (int32_t)ceilf(y1) + 1;

    // 屏幕与裁剪矩形夹取
    int32_t cx0 = gfx->clip_x0 > 0 ? gfx->clip_x0 : 0;
    int32_t cy0 = gfx->clip_y0 > 0 ? gfx->clip_y0 : 0;
    int32_t cx1 = gfx->clip_x1 < (int32_t)gfx->width ? gfx->clip_x1 : (int32_t)gfx->width;
    int32_t cy1 = gfx->clip_y1 < (int32_t)gfx->height ? gfx->clip_y1 : (int32_t)gfx->height;
    if (px0 < cx0) px0 = cx0;
    if (py0 < cy0) py0 = cy0;
    if (px1 > cx1) px1 = cx1;
    if (py1 > cy1) py1 = cy1;
    if (px0 >= px1 || py0 >= py1) return advance;

    gfx_dirty_expand(gfx, px0, py0, px1, py1);

    // 覆盖率：在目标像素内 2×2 超采样
    for (int32_t py = py0; py < py1; py++) {
        for (int32_t px = px0; px < px1; px++) {
            float cov = 0.0f, cov_b = 0.0f;
            for (int32_t s = 0; s < 4; s++) {
                float X = (float)px + ((s & 1) ? 0.75f : 0.25f);
                float Y = (float)py + ((s & 2) ? 0.75f : 0.25f);
                float v = (baseline_y - Y) / ky;
                float u = (X - pen_x) / kx - shear * v;
                float i = u - xo - 0.5f;
                float j = yo - v - 0.5f;
                cov += gfx_scaled_sample(alpha, w, h, i, j);
                if (bold) {
                    float Xb = X + 0.5f;
                    float ub = (Xb - pen_x) / kx - shear * v;
                    cov_b += gfx_scaled_sample(alpha, w, h, ub - xo - 0.5f, j);
                }
            }
            cov *= 0.25f;
            if (bold) {
                cov_b *= 0.25f;
                if (cov_b > cov) cov = cov_b;
            }
            int32_t a = (int32_t)(cov + 0.5f);
            if (a <= 0) continue;
            if (a > 255) a = 255;
            gfx_blend_pixel(gfx, (uint32_t)px, (uint32_t)py, red, green, blue, (uint8_t)a);
        }
    }
    return advance;
}

// 绘制一行文本，(x, y_top) 为行框左上角；超宽截断
void gfx_font_draw_text(Nano_GFX *gfx, uint32_t font_id, wchar_t *line, int32_t x, int32_t y_top,
                        uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    int32_t pen_x = x;
    uint32_t len = wcslen(line); // 循环条件内 wcslen 是 O(n^2)，提出
    for (uint32_t i = 0; i < len; i++) {
        pen_x += gfx_font_draw_char(gfx, font_id, (uint32_t)line[i], pen_x, y_top, red, green, blue, mode);
        if (pen_x >= (int32_t)gfx->width) {
            break;
        }
    }
}

// 绘制一行水平垂直居中的文本，(cx, cy) 为行框中心
void gfx_font_draw_text_centered(Nano_GFX *gfx, uint32_t font_id, wchar_t *line, int32_t cx, int32_t cy,
                                 uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    int32_t line_height = gfx_font_line_height(font_id);
    int32_t x_pos = cx - gfx_font_measure_text(font_id, line) / 2;
    int32_t y_pos = cy - line_height / 2;
    if (x_pos < 0) x_pos = 0;
    if (y_pos < 0 || y_pos + line_height > (int32_t)gfx->height) return;
    gfx_font_draw_text(gfx, font_id, line, x_pos, y_pos, red, green, blue, mode);
}


// ============================================================================
// 显式像素字号接口（GFX_FONT_PX(px) 的语法糖）
// ============================================================================
int32_t gfx_font_line_height_px(uint32_t px) {
    return gfx_font_line_height(GFX_FONT_PX(px));
}

int32_t gfx_font_baseline_px(uint32_t px) {
    return gfx_font_baseline(GFX_FONT_PX(px));
}

int32_t gfx_font_char_advance_px(uint32_t px, uint32_t codepoint) {
    return gfx_font_char_advance(GFX_FONT_PX(px), codepoint);
}

int32_t gfx_font_measure_text_px(uint32_t px, wchar_t *line) {
    return gfx_font_measure_text(GFX_FONT_PX(px), line);
}

int32_t gfx_font_draw_char_px(Nano_GFX *gfx, uint32_t px, uint32_t codepoint, int32_t x, int32_t y_top,
                              uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    return gfx_font_draw_char(gfx, GFX_FONT_PX(px), codepoint, x, y_top, red, green, blue, mode);
}

void gfx_font_draw_text_px(Nano_GFX *gfx, uint32_t px, wchar_t *line, int32_t x, int32_t y_top,
                           uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    gfx_font_draw_text(gfx, GFX_FONT_PX(px), line, x, y_top, red, green, blue, mode);
}

void gfx_font_draw_text_centered_px(Nano_GFX *gfx, uint32_t px, wchar_t *line, int32_t cx, int32_t cy,
                                    uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    gfx_font_draw_text_centered(gfx, GFX_FONT_PX(px), line, cx, cy, red, green, blue, mode);
}

// ----------------------------------------------------------------------------
// 兼容接口：16px alpha 字模（GFX_FONT_ALPHA_16）
// ----------------------------------------------------------------------------

// 获取 16px alpha 字模；alpha 传 NULL 时仅提取元数据；返回 1=找到，0=未找到
uint8_t gfx_get_glyph_alpha(uint32_t codepoint, uint8_t *alpha,
                            uint8_t *w, uint8_t *h,
                            int8_t *x_offset, int8_t *y_offset, uint8_t *x_advance) {
    return gfx_font_16_get_glyph(codepoint, alpha, w, h, x_offset, y_offset, x_advance);
}

// 在笔位处绘制一个 16px alpha 字符（pen_x, baseline_y），返回笔位步进宽度
int32_t gfx_draw_glyph_alpha(Nano_GFX *gfx, uint32_t codepoint, int32_t pen_x, int32_t baseline_y,
                             uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    return gfx_draw_glyph_alpha_impl(gfx, gfx_font_16_get_glyph, codepoint, pen_x, baseline_y,
                                     red, green, blue, mode, 0);
}

// 计算一行文本用 16px alpha 字体渲染后的总宽度，不修改帧缓冲
int32_t gfx_measure_textline_alpha(wchar_t *line) {
    return gfx_font_measure_text(GFX_FONT_ALPHA_16, line);
}

// 绘制一行 16px alpha 混合的平滑文本，x,y 为行框左上角
void gfx_draw_textline_alpha(Nano_GFX *gfx, wchar_t *line, uint32_t x, uint32_t y, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    gfx_font_draw_text(gfx, GFX_FONT_ALPHA_16, line, (int32_t)x, (int32_t)y, red, green, blue, mode);
}

// 绘制一行水平垂直居中的 16px alpha 混合平滑文本（cx, cy 为行框中心坐标）
void gfx_draw_textline_alpha_centered(Nano_GFX *gfx, wchar_t *line, uint32_t cx, uint32_t cy, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    gfx_font_draw_text_centered(gfx, GFX_FONT_ALPHA_16, line, (int32_t)cx, (int32_t)cy, red, green, blue, mode);
}


// 绘制一行文本，mode为1则为正显，为0则为反白
void gfx_draw_textline_centered(Nano_GFX *gfx, wchar_t *line, uint32_t cx, uint32_t cy, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {

    // 第一遍扫描：计算文本渲染长度
    int32_t total_width = 0;
    uint32_t len = wcslen(line); // 循环条件内 wcslen 是 O(n^2)，提出
    for (uint32_t i = 0; i < len; i++) {
        uint32_t current_char = line[i];
        uint8_t font_width = 12;
        uint8_t font_height = 12;
        const uint8_t *glyph = gfx_get_glyph(gfx, current_char, &font_width, &font_height);
        if (!glyph) {
            glyph = gfx_get_glyph(gfx, 12307, &font_width, &font_height); // 用字脚符号“〓”代替，参考https://ja.wikipedia.org/wiki/下駄記号
        }
        total_width += font_width;
    }

    // 第二遍扫描：渲染
    int32_t x_pos = cx - (total_width/2);
    int32_t y_pos = cy - 6;
    if (y_pos < 0 || y_pos + 6 > gfx->height) return;
    for (uint32_t i = 0; i < len; i++) {
        uint32_t current_char = line[i];
        uint8_t font_width = 12;
        uint8_t font_height = 12;
        const uint8_t *glyph = gfx_get_glyph(gfx, current_char, &font_width, &font_height);
        if (!glyph) {
            glyph = gfx_get_glyph(gfx, 12307, &font_width, &font_height); // 用字脚符号“〓”代替，参考https://ja.wikipedia.org/wiki/下駄記号
        }
        if (x_pos < 0) {
            x_pos += font_width;
            continue;
        }
        else if (x_pos + font_width > gfx->width) {
            break;
        }
        gfx_draw_char(gfx, x_pos, y_pos, glyph, font_width, font_height, red, green, blue, mode);
        x_pos += font_width;
    }
}


void gfx_draw_textline_mini(Nano_GFX *gfx, wchar_t *line, uint32_t x, uint32_t y, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    const uint8_t mini_glyph[43][7] = {
        {3, 5, 0x1F, 0x11, 0x1F, 0x00, 0x00}, // 0
        {3, 5, 0x12, 0x1F, 0x10, 0x00, 0x00}, // 1
        {3, 5, 0x1D, 0x15, 0x17, 0x00, 0x00}, // 2
        {3, 5, 0x15, 0x15, 0x1F, 0x00, 0x00}, // 3
        {3, 5, 0x0F, 0x08, 0x1F, 0x00, 0x00}, // 4
        {3, 5, 0x17, 0x15, 0x1D, 0x00, 0x00}, // 5
        {3, 5, 0x1F, 0x15, 0x1D, 0x00, 0x00}, // 6
        {3, 5, 0x01, 0x01, 0x1F, 0x00, 0x00}, // 7
        {3, 5, 0x1F, 0x15, 0x1F, 0x00, 0x00}, // 8
        {3, 5, 0x17, 0x15, 0x1F, 0x00, 0x00}, // 9

        {3, 5, 0x1E, 0x05, 0x1E, 0x00, 0x00}, // A
        {3, 5, 0x1F, 0x15, 0x0A, 0x00, 0x00}, // B
        {3, 5, 0x0E, 0x11, 0x11, 0x00, 0x00}, // C
        {3, 5, 0x1F, 0x11, 0x0E, 0x00, 0x00}, // D
        {3, 5, 0x1F, 0x15, 0x11, 0x00, 0x00}, // E
        {3, 5, 0x1F, 0x05, 0x11, 0x00, 0x00}, // F
        {3, 5, 0x0E, 0x11, 0x1D, 0x00, 0x00}, // G
        {3, 5, 0x1F, 0x04, 0x1F, 0x00, 0x00}, // H
        {3, 5, 0x11, 0x1F, 0x11, 0x00, 0x00}, // I
        {3, 5, 0x08, 0x10, 0x0F, 0x00, 0x00}, // J
        {4, 5, 0x1F, 0x04, 0x0A, 0x11, 0x00}, // K
        {3, 5, 0x1F, 0x10, 0x10, 0x00, 0x00}, // L
        {5, 5, 0x1F, 0x02, 0x04, 0x02, 0x1F}, // M
        {5, 5, 0x1F, 0x02, 0x04, 0x08, 0x1F}, // N
        {3, 5, 0x0E, 0x11, 0x0E, 0x00, 0x00}, // O
        {3, 5, 0x1F, 0x05, 0x02, 0x00, 0x00}, // P
        {5, 5, 0x0E, 0x11, 0x15, 0x09, 0x16}, // Q
        {3, 5, 0x1F, 0x05, 0x1A, 0x00, 0x00}, // R
        {3, 5, 0x12, 0x15, 0x09, 0x00, 0x00}, // S
        {3, 5, 0x01, 0x1F, 0x01, 0x00, 0x00}, // T
        {3, 5, 0x1F, 0x10, 0x1F, 0x00, 0x00}, // U
        {3, 5, 0x0F, 0x10, 0x0F, 0x00, 0x00}, // V
        {5, 5, 0x0F, 0x10, 0x0C, 0x10, 0x0F}, // W
        {3, 5, 0x1B, 0x04, 0x1B, 0x00, 0x00}, // X
        {3, 5, 0x03, 0x0C, 0x03, 0x00, 0x00}, // Y
        {3, 5, 0x19, 0x15, 0x13, 0x00, 0x00}, // Z

        {3, 5, 0x00, 0x00, 0x00, 0x00, 0x00}, // 空格
        {3, 5, 0x10, 0x00, 0x00, 0x00, 0x00}, // .
        {3, 5, 0x04, 0x04, 0x04, 0x00, 0x00}, // -
        {3, 5, 0x00, 0x0A, 0x00, 0x00, 0x00}, // :
        {3, 5, 0x00, 0x0E, 0x11, 0x00, 0x00}, // (
        {3, 5, 0x11, 0x0E, 0x00, 0x00, 0x00}, // )
        {5, 5, 0x13, 0x0B, 0x04, 0x1A, 0x19}  // %
    };

    uint32_t x_pos = x;
    uint32_t y_pos = y;
    uint32_t len = wcslen(line); // 循环条件内 wcslen 是 O(n^2)，提出
    for (uint32_t i = 0; i < len; i++) {
        wchar_t current_char = line[i];
        uint8_t font_width = 3;
        uint8_t font_height = 5;
        uint8_t *glyph = NULL;
        if (current_char >= L'0' && current_char <= L'9') {
            glyph = (uint8_t *)mini_glyph[current_char - L'0'];
        }
        else if (current_char >= L'A' && current_char <= L'Z') {
            glyph = (uint8_t *)mini_glyph[current_char - L'A' + 10];
        }
        else if (current_char == L' ') {
            glyph = (uint8_t *)mini_glyph[36 + 0];
        }
        else if (current_char == L'.') {
            glyph = (uint8_t *)mini_glyph[36 + 1];
        }
        else if (current_char == L'-') {
            glyph = (uint8_t *)mini_glyph[36 + 2];
        }
        else if (current_char == L':') {
            glyph = (uint8_t *)mini_glyph[36 + 3];
        }
        else if (current_char == L'(') {
            glyph = (uint8_t *)mini_glyph[36 + 4];
        }
        else if (current_char == L')') {
            glyph = (uint8_t *)mini_glyph[36 + 5];
        }
        else if (current_char == L'%') {
            glyph = (uint8_t *)mini_glyph[36 + 6];
        }
        else if (current_char == L'\n') {
            x_pos = x;
            y_pos += font_height + 1;
            continue;
        }
        else {
            // 未知字符，跳过
            x_pos += font_width;
            continue;
        }
        if (x_pos + font_width >= gfx->width) {
            break;
        }
        font_width = glyph[0];
        font_height = glyph[1];
        for (uint32_t i = 0; i < font_width; i++) {
            uint8_t column_data = glyph[2 + i];
            // printf("Column = %d\n", column_data);
            for (uint32_t j = 0; j < font_height; j++) {
                if ((column_data >> j) & 0x01) {
                    gfx_draw_point(gfx, x_pos + i, y_pos + j, red, green, blue, mode);
                }
            }
        }
        x_pos += (font_width + 1); // 字符间隔1像素
    }
}


void gfx_draw_busy(Nano_GFX *gfx) {
    gfx_draw_rectangle(gfx, gfx->width/2 - 50, 0, 100, 14, 0x11, 0x55, 0xee, 1);
    gfx_draw_textline_centered(gfx, L"正在计算...", gfx->width/2, 7, 255, 255, 255, 1);
}



// 高性能水平线填充辅助函数
// 直接操作帧缓冲区，绕过 gfx_draw_point 的逐像素函数调用开销
static PLATFORM_IRAM inline void gfx_fill_hline_fast(Nano_GFX *gfx, int32_t x_start, int32_t x_end, int32_t y,
    uint8_t r, uint8_t g, uint8_t b, uint8_t mode) {
    if (x_start > x_end) {
        int32_t t = x_start; x_start = x_end; x_end = t;
    }
    if (x_start >= (int32_t)gfx->width) return;
    if (x_end < 0) return;
    if (y < 0 || y >= (int32_t)gfx->height) return;
    if (x_start < 0) x_start = 0;
    if (x_end >= (int32_t)gfx->width) x_end = (int32_t)gfx->width - 1;
    if (x_start > x_end) return;

    gfx_dirty_expand(gfx, x_start, y, x_end + 1, y + 1);

    int32_t count = x_end - x_start + 1;

    if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        uint32_t offset;
        uint16_t *fb = gfx->rgb565_access(gfx, (uint32_t)x_start, (uint32_t)y, &offset);

        if (mode == 1) {
            uint16_t color = rgb888_to_rgb565(r, g, b);
            while (count-- > 0) {
                fb[offset++] = color;
            }
        } else if (mode == 0) {
            while (count-- > 0) {
                fb[offset++] = 0;
            }
        } else if (mode == 2) {
            while (count-- > 0) {
                uint16_t v = fb[offset];
                fb[offset++] = (v == 0) ? 0xFFFF : 0;
            }
        } else { // mode == 3
            while (count-- > 0) {
                uint16_t v = fb[offset];
                fb[offset++] = rgb888_to_rgb565(
                    MIN(255, RGB565_R(v) + r),
                    MIN(255, RGB565_G(v) + g),
                    MIN(255, RGB565_B(v) + b));
            }
        }
    } else if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        uint8_t *fb = gfx->frame_buffer_rgb888;
        uint32_t idx = ((uint32_t)y * gfx->width + (uint32_t)x_start) * 3;

        if (mode == 1) {
            while (count-- > 0) {
                fb[idx++] = r;
                fb[idx++] = g;
                fb[idx++] = b;
            }
        } else if (mode == 0) {
            while (count-- > 0) {
                fb[idx++] = 0;
                fb[idx++] = 0;
                fb[idx++] = 0;
            }
        } else if (mode == 2) {
            while (count-- > 0) {
                uint8_t rr = fb[idx];
                uint8_t gg = fb[idx+1];
                uint8_t bb = fb[idx+2];
                fb[idx++] = (rr == 0) ? 255 : 0;
                fb[idx++] = (gg == 0) ? 255 : 0;
                fb[idx++] = (bb == 0) ? 255 : 0;
            }
        } else { // mode == 3
            while (count-- > 0) {
                fb[idx] = MIN(255, fb[idx] + r); idx++;
                fb[idx] = MIN(255, fb[idx] + g); idx++;
                fb[idx] = MIN(255, fb[idx] + b); idx++;
            }
        }
    }
}

// 绘制实心三角形
// 使用整数扫描线算法填充凸三角形（极致优化版）
// is_anti_aliasing: 保留参数但已去除抗锯齿功能（兼容性）
// mode: 0-置黑 1-置色 2-异或 3-加色
void gfx_draw_triangle(
    Nano_GFX *gfx,
    uint32_t x0, uint32_t y0,
    uint32_t x1, uint32_t y1,
    uint32_t x2, uint32_t y2,
    int32_t is_anti_aliasing,
    uint8_t red, uint8_t green, uint8_t blue, uint8_t mode
) {
    (void)is_anti_aliasing; // 保留参数但不再使用

    // 复制顶点并按 y 坐标排序（sy0 <= sy1 <= sy2）
    uint32_t sx0 = x0, sy0 = y0;
    uint32_t sx1 = x1, sy1 = y1;
    uint32_t sx2 = x2, sy2 = y2;

    #define TRI_SWAP(a, b) do { uint32_t _t = (a); (a) = (b); (b) = _t; } while(0)
    if (sy0 > sy1) { TRI_SWAP(sx0, sx1); TRI_SWAP(sy0, sy1); }
    if (sy1 > sy2) { TRI_SWAP(sx1, sx2); TRI_SWAP(sy1, sy2); }
    if (sy0 > sy1) { TRI_SWAP(sx0, sx1); TRI_SWAP(sy0, sy1); }

    // 退化三角形（共水平线或共点）
    if (sy0 == sy2) return;

    // Y 方向裁剪
    if (sy0 >= gfx->height) return;
    uint32_t sy2_orig = sy2;
    if (sy2 >= gfx->height) sy2 = gfx->height - 1;

    // 长边 (sx0,sy0) -> (sx2,sy2_orig)，使用 16.16 定点数
    // x_step = dx / dy，每行 y 增加 1 时 x 的增量
    int32_t long_dy = (int32_t)(sy2_orig - sy0);
    int32_t long_x  = (int32_t)sx0 << 16;
    int32_t long_step = (((int32_t)sx2 - (int32_t)sx0) << 16) / long_dy;

    // 上半部分：y 从 sy0 到 sy1-1
    if (sy0 < sy1) {
        int32_t top_dy = (int32_t)(sy1 - sy0);
        int32_t top_x  = (int32_t)sx0 << 16;
        int32_t top_step = (((int32_t)sx1 - (int32_t)sx0) << 16) / top_dy;

        uint32_t y_end = sy1;
        if (y_end > gfx->height) y_end = gfx->height;

        for (uint32_t y = sy0; y < y_end; y++) {
            int32_t x_left  = top_x >> 16;
            int32_t x_right = long_x >> 16;
            if (x_left > x_right) {
                int32_t t = x_left; x_left = x_right; x_right = t;
            }
            gfx_fill_hline_fast(gfx, x_left, x_right, (int32_t)y, red, green, blue, mode);
            top_x += top_step;
            long_x += long_step;
        }
    }

    // 下半部分：y 从 sy1 到 sy2（包含 sy2，确保平底三角形底边被填充）
    if (sy1 <= sy2) {
        int32_t bot_x = (int32_t)sx1 << 16;
        int32_t bot_step = 0;
        if (sy1 < sy2) {
            int32_t bot_dy = (int32_t)(sy2_orig - sy1);
            bot_step = (((int32_t)sx2 - (int32_t)sx1) << 16) / bot_dy;
        }

        // 将长边定位到 y = sy1 处（与上半部分自然衔接）
        long_x = ((int32_t)sx0 << 16) + long_step * ((int32_t)sy1 - (int32_t)sy0);

        uint32_t y_end = sy2;

        for (uint32_t y = sy1; y <= y_end; y++) {
            int32_t x_left  = bot_x >> 16;
            int32_t x_right = long_x >> 16;
            if (x_left > x_right) {
                int32_t t = x_left; x_left = x_right; x_right = t;
            }
            gfx_fill_hline_fast(gfx, x_left, x_right, (int32_t)y, red, green, blue, mode);
            bot_x += bot_step;
            long_x += long_step;
        }
    }

    #undef TRI_SWAP
}


// 绘制实心扇形
// x0,y0: 圆心坐标
// r: 半径
// angle0,angle1: 起始和终止角度（0度为正上方12点方向，顺时针增加）
// mode: 0-置黑 1-置色 2-异或 3-加色 >=4-Alpha混合
void gfx_draw_sector(Nano_GFX *gfx, int32_t x0, int32_t y0, int32_t r, int32_t angle0, int32_t angle1, uint8_t red, uint8_t green, uint8_t blue, uint8_t mode) {
    if (r <= 0) return;

    int32_t a0 = ((angle0 % 360) + 360) % 360;
    int32_t a1 = ((angle1 % 360) + 360) % 360;
    int32_t diff = (a1 - a0 + 360) % 360;
    int32_t sweep = angle1 - angle0;

    // diff == 0 时，若 sweep != 0 说明跨过了整圆周，按整圆处理
    if (sweep >= 360 || sweep <= -360 || (diff == 0 && sweep != 0)) {
        // 整圆填充
        int64_t r_sq = (int64_t)r * (int64_t)r;
        int32_t y_start = y0 - r;
        int32_t y_end = y0 + r;
        if (y_start < 0) y_start = 0;
        if (y_end >= (int32_t)gfx->height) y_end = gfx->height - 1;
        for (int32_t y = y_start; y <= y_end; y++) {
            int64_t dy = (int64_t)y - (int64_t)y0;
            int32_t dx_max = (int32_t)sqrtf((float)(r_sq - dy * dy));
            int32_t x_left = x0 - dx_max;
            int32_t x_right = x0 + dx_max;
            if (x_left < 0) x_left = 0;
            if (x_right >= (int32_t)gfx->width) x_right = gfx->width - 1;
            if (x_left <= x_right) {
                if (mode < 4) {
                    gfx_fill_hline_fast(gfx, x_left, x_right, y, red, green, blue, mode);
                } else {
                    for (int32_t x = x_left; x <= x_right; x++) {
                        gfx_draw_point(gfx, (uint32_t)x, (uint32_t)y, red, green, blue, mode);
                    }
                }
            }
        }
        return;
    }

    // 0 度退化扇形
    if (diff == 0) {
        gfx_draw_point(gfx, (uint32_t)x0, (uint32_t)y0, red, green, blue, mode);
        return;
    }

    float rad0 = a0 * (float)M_PI / 180.0f;
    float rad1 = a1 * (float)M_PI / 180.0f;
    float c0 = cosf(rad0);
    float s0 = sinf(rad0);
    float c1 = cosf(rad1);
    float s1 = sinf(rad1);

    int is_large_sector = (diff > 180);

    int64_t r_sq = (int64_t)r * (int64_t)r;
    int32_t y_start = y0 - r;
    int32_t y_end = y0 + r;
    if (y_start < 0) y_start = 0;
    if (y_end >= (int32_t)gfx->height) y_end = gfx->height - 1;

    for (int32_t y = y_start; y <= y_end; y++) {
        int64_t dy = (int64_t)y - (int64_t)y0;
        int64_t dy_sq = dy * dy;
        if (dy_sq > r_sq) continue;
        int32_t dx_max = (int32_t)sqrtf((float)(r_sq - dy_sq));
        int32_t x_left = x0 - dx_max;
        int32_t x_right = x0 + dx_max;
        if (x_left < 0) x_left = 0;
        if (x_right >= (int32_t)gfx->width) x_right = gfx->width - 1;

        int32_t draw_left = -1;
        int32_t draw_right = -1;

        for (int32_t x = x_left; x <= x_right; x++) {
            int32_t dx = x - x0;
            float v0 = c0 * (float)dx + s0 * (float)dy;
            float v1 = c1 * (float)dx + s1 * (float)dy;
            int in_sector;
            if (is_large_sector) {
                in_sector = (v0 >= -1e-3f || v1 <= 1e-3f);
            } else {
                in_sector = (v0 >= -1e-3f && v1 <= 1e-3f);
            }
            if (in_sector) {
                if (draw_left < 0) draw_left = x;
                draw_right = x;
            } else if (draw_left >= 0) {
                break;
            }
        }

        if (draw_left >= 0 && draw_right >= draw_left) {
            if (mode < 4) {
                gfx_fill_hline_fast(gfx, draw_left, draw_right, y, red, green, blue, mode);
            } else {
                for (int32_t x = draw_left; x <= draw_right; x++) {
                    gfx_draw_point(gfx, (uint32_t)x, (uint32_t)y, red, green, blue, mode);
                }
            }
        }
    }
}

// 绘制实心六边形
// 使用扫描线算法填充凸六边形
void gfx_draw_hexagon(
    Nano_GFX *gfx,
    uint32_t x1, uint32_t y1,
    uint32_t x2, uint32_t y2,
    uint32_t x3, uint32_t y3,
    uint32_t x4, uint32_t y4,
    uint32_t x5, uint32_t y5,
    uint32_t x6, uint32_t y6,
    uint8_t red, uint8_t green, uint8_t blue, uint8_t mode
) {
    // 将顶点存储到数组中便于处理
    uint32_t x_coords[6] = {x1, x2, x3, x4, x5, x6};
    uint32_t y_coords[6] = {y1, y2, y3, y4, y5, y6};
    
    // 计算六边形的垂直范围（限制在屏幕范围内）
    uint32_t y_min = y1;
    uint32_t y_max = y1;
    for (int i = 1; i < 6; i++) {
        if (y_coords[i] < y_min) y_min = y_coords[i];
        if (y_coords[i] > y_max) y_max = y_coords[i];
    }
    
    // 限制在画布范围内
    if (y_min >= gfx->height) return;
    if (y_max >= gfx->height) y_max = gfx->height - 1;
    
    // 对每一行扫描线，计算与六边形边的交点
    for (uint32_t y = y_min; y <= y_max; y++) {
        int32_t x_intersections[6];
        int num_intersections = 0;
        
        // 检查每条边与当前水平线的交点
        for (int i = 0; i < 6; i++) {
            uint32_t x_start = x_coords[i];
            uint32_t y_start = y_coords[i];
            uint32_t x_end = x_coords[(i + 1) % 6];
            uint32_t y_end = y_coords[(i + 1) % 6];
            
            // 跳过水平边（已在顶点处处理）
            if (y_start == y_end) continue;
            
            // 检查当前扫描线是否与这条边相交
            // 使用严格的包含-排除规则避免顶点重复计数
            int intersect = 0;
            if (y_start < y_end) {
                // 向上边：y_start <= y < y_end
                intersect = (y >= y_start && y < y_end) ? 1 : 0;
            } else {
                // 向下边：y_end < y <= y_start
                intersect = (y > y_end && y <= y_start) ? 1 : 0;
            }
            
            if (intersect) {
                // 线性插值计算交点的x坐标
                int32_t dy = (int32_t)y_end - (int32_t)y_start;
                int32_t dx = (int32_t)x_end - (int32_t)x_start;
                int32_t dy_scan = (int32_t)y - (int32_t)y_start;
                
                // x = x_start + dx * (y - y_start) / dy
                int32_t x_intersect = (int32_t)x_start + (dx * dy_scan) / dy;
                
                if (num_intersections < 6) {
                    x_intersections[num_intersections++] = x_intersect;
                }
            }
        }
        
        // 对交点进行排序（冒泡排序）
        for (int i = 0; i < num_intersections - 1; i++) {
            for (int j = i + 1; j < num_intersections; j++) {
                if (x_intersections[i] > x_intersections[j]) {
                    int32_t temp = x_intersections[i];
                    x_intersections[i] = x_intersections[j];
                    x_intersections[j] = temp;
                }
            }
        }
        
        // 填充交点之间的区域（凸多边形，成对填充）
        for (int i = 0; i < num_intersections; i += 2) {
            if (i + 1 >= num_intersections) break;
            
            int32_t x_start = x_intersections[i];
            int32_t x_end = x_intersections[i + 1];
            
            // 限制在画布范围内
            if (x_end < 0) continue;
            if (x_start >= (int32_t)gfx->width) continue;
            if (x_start < 0) x_start = 0;
            if (x_end >= (int32_t)gfx->width) x_end = gfx->width - 1;
            
            // 绘制扫描线段
            for (int32_t x = x_start; x <= x_end; x++) {
                gfx_draw_point(gfx, (uint32_t)x, y, red, green, blue, mode);
            }
        }
    }
}

const uint8_t *gfx_get_glyph(Nano_GFX *gfx, uint32_t utf32, uint8_t *font_width, uint8_t *font_height) {
    if (utf32 < 32) {
        return NULL;
    }
    else if (utf32 >= 32 && utf32 < 127) {
        *font_width = 6;
        *font_height = 12;
        return ASCII_6_12[utf32 - 32];
    }
    else {
        int32_t index = binary_search(UTF32_LUT_SORTED, UTF32_LUT_INDEXS, GLYPH_CHAR_NUM, utf32);
        if (index >= 0 && index < 7445) {
            *font_width = 12;
            *font_height = 12;
            return GB2312_12_12[index];
        }
        else {
            return NULL;
        }
    }
}









// 抖动：用于缓解低位深屏幕的色带现象

// 8x8 Bayer矩阵（预缩放至0~255范围，避免运行时乘法）
static const uint8_t bayer8x8[64] = {
    0,  192, 48,  240, 12,  204, 60,  252,
    128,64,  176,112,140,76,  224,160,
    32, 224, 16,  208, 44, 236, 28,  220,
    160,96,  144,80,  172,108,252,188,
    8,  200, 56,  248, 4,  196, 52,  244,
    136,72,  184,120,132,68,  216,152,
    40, 232, 24,  216, 36, 228, 20,  212,
    168,104,152,88,  180,116,244,180
};

// 量化误差补偿表（RGB565量化后还原的亮度偏移补偿）
static const int8_t quant_bias[8] = {0, 1, 1, 2, 2, 3, 3, 4}; // 经验值

void gfx_dithering(Nano_GFX *gfx) {
    uint32_t fb_width = gfx->width;
    uint32_t fb_height = gfx->height;

    if (fb_width <= 0 || fb_height <= 0) return;
    gfx_mark_dirty_full(gfx);

    if (gfx->color_mode == GFX_COLOR_MODE_RGB888) {
        uint8_t *frame_buffer = gfx->frame_buffer_rgb888;
        if (!frame_buffer) return;

        const int32_t stride = fb_width * 3;

        for (int32_t y = 0; y < fb_height; y++) {
            uint8_t *row = frame_buffer + y * stride;
            for (int32_t x = 0; x < fb_width; x++) {
                uint8_t *px = row + x * 3;
                uint8_t r = px[0], g = px[1], b = px[2];

                // 1. 获取Bayer阈值（归一化到0~7范围，匹配5/6bit量化步长）
                uint8_t threshold = bayer8x8[(y & 7) * 8 + (x & 7)] >> 5; // 0~7

                // 2. 应用阈值偏移（模拟误差扩散的视觉效果）
                int32_t r_adj = r + quant_bias[threshold];
                int32_t g_adj = g + quant_bias[threshold];
                int32_t b_adj = b + quant_bias[threshold];

                // 3. 模拟RGB565量化并还原
                uint8_t r5 = (r_adj > 255) ? 31 : (r_adj >> 3);
                uint8_t g6 = (g_adj > 255) ? 63 : (g_adj >> 2);
                uint8_t b5 = (b_adj > 255) ? 31 : (b_adj >> 3);

                px[0] = (r5 << 3) | (r5 >> 2);
                px[1] = (g6 << 2) | (g6 >> 4);
                px[2] = (b5 << 3) | (b5 >> 2);
            }
        }
    }
    else if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        if (gfx->is_double_buffer) {
            uint32_t half_height = gfx->height / 2;

            // 上半区
            uint16_t *frame_buffer = gfx->frame_buffer_rgb565_top;
            if (frame_buffer) {
                for (int32_t y = 0; y < (int32_t)half_height; y++) {
                    for (int32_t x = 0; x < (int32_t)fb_width; x++) {
                        uint32_t i = y * fb_width + x;
                        uint16_t v = frame_buffer[i];

                        uint8_t r = RGB565_R(v);
                        uint8_t g = RGB565_G(v);
                        uint8_t b = RGB565_B(v);

                        // 1. 获取Bayer阈值（归一化到0~7范围，匹配5/6bit量化步长）
                        uint8_t threshold = bayer8x8[(y & 7) * 8 + (x & 7)] >> 5; // 0~7

                        // 2. 应用阈值偏移（模拟误差扩散的视觉效果）
                        int32_t r_adj = r + quant_bias[threshold];
                        int32_t g_adj = g + quant_bias[threshold];
                        int32_t b_adj = b + quant_bias[threshold];

                        // 3. 量化到RGB565
                        frame_buffer[i] = rgb888_to_rgb565(
                            (r_adj > 255) ? 255 : (uint8_t)r_adj,
                            (g_adj > 255) ? 255 : (uint8_t)g_adj,
                            (b_adj > 255) ? 255 : (uint8_t)b_adj
                        );
                    }
                }
            }

            // 下半区
            frame_buffer = gfx->frame_buffer_rgb565_bottom;
            if (frame_buffer) {
                for (int32_t y = 0; y < (int32_t)(gfx->height - half_height); y++) {
                    for (int32_t x = 0; x < (int32_t)fb_width; x++) {
                        uint32_t i = y * fb_width + x;
                        uint16_t v = frame_buffer[i];

                        uint8_t r = RGB565_R(v);
                        uint8_t g = RGB565_G(v);
                        uint8_t b = RGB565_B(v);

                        // 1. 获取Bayer阈值（归一化到0~7范围，匹配5/6bit量化步长）
                        uint8_t threshold = bayer8x8[((y + half_height) & 7) * 8 + (x & 7)] >> 5; // 0~7

                        // 2. 应用阈值偏移（模拟误差扩散的视觉效果）
                        int32_t r_adj = r + quant_bias[threshold];
                        int32_t g_adj = g + quant_bias[threshold];
                        int32_t b_adj = b + quant_bias[threshold];

                        // 3. 量化到RGB565
                        frame_buffer[i] = rgb888_to_rgb565(
                            (r_adj > 255) ? 255 : (uint8_t)r_adj,
                            (g_adj > 255) ? 255 : (uint8_t)g_adj,
                            (b_adj > 255) ? 255 : (uint8_t)b_adj
                        );
                    }
                }
            }
        } else {
            uint16_t *frame_buffer = gfx->frame_buffer_rgb565;
            if (!frame_buffer) return;

            for (int32_t y = 0; y < fb_height; y++) {
                for (int32_t x = 0; x < fb_width; x++) {
                    uint32_t i = y * fb_width + x;
                    uint16_t v = frame_buffer[i];

                    uint8_t r = RGB565_R(v);
                    uint8_t g = RGB565_G(v);
                    uint8_t b = RGB565_B(v);

                    // 1. 获取Bayer阈值（归一化到0~7范围，匹配5/6bit量化步长）
                    uint8_t threshold = bayer8x8[(y & 7) * 8 + (x & 7)] >> 5; // 0~7

                    // 2. 应用阈值偏移（模拟误差扩散的视觉效果）
                    int32_t r_adj = r + quant_bias[threshold];
                    int32_t g_adj = g + quant_bias[threshold];
                    int32_t b_adj = b + quant_bias[threshold];

                    // 3. 量化到RGB565
                    frame_buffer[i] = rgb888_to_rgb565(
                        (r_adj > 255) ? 255 : (uint8_t)r_adj,
                        (g_adj > 255) ? 255 : (uint8_t)g_adj,
                        (b_adj > 255) ? 255 : (uint8_t)b_adj
                    );
                }
            }
        }
    }
}



























#define STBI_MALLOC platform_malloc
#define STBI_REALLOC platform_realloc
#define STBI_FREE free
#define STBIR_MALLOC(size,user_data) platform_malloc(size)
#define STBIR_FREE(ptr,user_data) free(ptr)

// 定义宏以生成 stb 库的实现
#define STB_IMAGE_IMPLEMENTATION
#include "vendor/stb_image.h"

#define STB_IMAGE_RESIZE_IMPLEMENTATION
#include "vendor/stb_image_resize2.h"

#include <string.h>


// 经 HAL 读入压缩字节，再用内存版 stb 解析/解码；所有平台走同一条路径，
// 避免 stdio/VFS 与 SD HAL 的差异渗入图形层。
int32_t gfx_image_info(const char *img_path, uint32_t *out_width, uint32_t *out_height) {
    if (img_path == NULL || out_width == NULL || out_height == NULL) return -1;
    int w = 0, h = 0, channels = 0;
    uint8_t *file_buffer = NULL;
    size_t file_size = 0;
    if (platform_read_file_to_buffer(img_path, &file_buffer, &file_size) != 0) {
        printf("[gfx] image_size read failed: %s\n", img_path);
        return -1;
    }
    int ok = 0;
    if (file_size > 0 && file_size <= INT32_MAX) {
        ok = stbi_info_from_memory(file_buffer, (int)file_size, &w, &h, &channels);
    }
    free(file_buffer);
    if (!ok) {
        printf("[gfx] image_size decode failed: %s (%u bytes)\n", img_path, (unsigned)file_size);
        return -1;
    }
    if (w <= 0 || h <= 0) return -1;
    *out_width = (uint32_t)w;
    *out_height = (uint32_t)h;
    return 0;
}

// 取（必要时解码、缩放并缓存）路径对应的 RGB888 纹理（width×height，3 字节/像素）。
// is_force_fetch 非 0 时忽略缓存、重新读盘并更新缓存。
// 纹理归图像缓存所有，调用方**不得释放**；失败返回 NULL。
static const uint8_t *gfx_image_texture_get(const char *img_path, uint32_t width, uint32_t height, uint8_t is_force_fetch) {
    if (img_path == NULL || width == 0 || height == 0) return NULL;

    init_image_cache();

    if (!is_force_fetch) {
        // 尝试从缓存获取
        ImageCacheEntry *cached = find_in_cache(img_path, width, height);
        if (cached != NULL) {
            // 更新 LRU：将此缓存项移到最前面
            int idx = (int)(cached - s_image_cache);
            if (idx > 0) {
                ImageCacheEntry temp = s_image_cache[idx];
                for (int i = idx; i > 0; i--) {
                    s_image_cache[i] = s_image_cache[i - 1];
                }
                s_image_cache[0] = temp;
            }
            return s_image_cache[0].data;
        }
    }

    uint8_t *file_buffer = NULL;
    size_t file_size = 0;
    if (platform_read_file_to_buffer(img_path, &file_buffer, &file_size) != 0) return NULL;
    if (file_size == 0 || file_size > UINT32_MAX) {
        free(file_buffer);
        return NULL;
    }

    // 分配缩放后图像的内存（RGB888 格式，3字节/像素）
    uint8_t *draw_data = (uint8_t *)platform_malloc((size_t)width * (size_t)height * 3);
    if (draw_data == NULL) {
        free(file_buffer);
        return NULL;
    }

    // 复用带 32KB 栈的大栈执行环境，保持既有 RGB/LRU 语义。
    uint32_t decoded_w = 0, decoded_h = 0;
    int32_t decode_rc = gfx_decode_image_buffer(file_buffer, (uint32_t)file_size,
                                                width, height, draw_data, &decoded_w, &decoded_h);
    free(file_buffer);
    if (decode_rc != 0) {
        free(draw_data);
        return NULL;
    }

    // 存入缓存（缓存接管内存所有权）
    add_to_cache(img_path, draw_data, width, height);
    return s_image_cache[0].data;
}

// 从指定文件读取图像并绘制到 frame_buffer（带缓存）
// img_path: 图像文件路径
// x0, y0: 目标区域左上角坐标
// width, height: 目标区域宽高（图像将被缩放到此大小）
// is_force_fetch: 如果非0，忽略缓存，重新读取并resize图像，并更新缓存
// 返回: 0 成功，-1 失败（读文件/解码/分配失败）
int32_t gfx_draw_image(Nano_GFX *gfx, char *img_path, uint32_t x0, uint32_t y0, uint32_t width, uint32_t height, uint8_t is_force_fetch) {
    const uint8_t *draw_data = gfx_image_texture_get(img_path, width, height, is_force_fetch);
    if (draw_data == NULL) {
        printf("[gfx] draw_image load failed: %s\n", img_path ? img_path : "(null)");
        return -1;
    }
    
    // 将图像绘制到 frame_buffer
    // 裁剪到 gfx 边界
    uint32_t x_end = (x0 + width > gfx->width) ? gfx->width : x0 + width;
    uint32_t y_end = (y0 + height > gfx->height) ? gfx->height : y0 + height;

    // B1 快路径：RGB565 行直写（行指针每行一次，消除逐像素函数调用）
    if (gfx->color_mode == GFX_COLOR_MODE_RGB565 && x_end > x0 && y_end > y0) {
        gfx_dirty_expand(gfx, (int32_t)x0, (int32_t)y0, (int32_t)x_end, (int32_t)y_end);
        for (uint32_t y = y0; y < y_end; y++) {
            uint32_t off = 0;
            uint16_t *fb = gfx->rgb565_access(gfx, x0, y, &off);
            const uint8_t *src = draw_data + ((y - y0) * width) * 3;
            for (uint32_t x = x0; x < x_end; x++) {
                fb[off++] = rgb888_to_rgb565(src[0], src[1], src[2]);
                src += 3;
            }
        }
        return 0;
    }

    for (uint32_t y = y0; y < y_end; y++) {
        for (uint32_t x = x0; x < x_end; x++) {
            // 计算源图像中的像素位置
            uint32_t src_x = x - x0;
            uint32_t src_y = y - y0;
            uint32_t src_idx = (src_y * width + src_x) * 3;

            // 写入frame_buffer
            gfx_set_pixel(gfx, x, y, draw_data[src_idx], draw_data[src_idx + 1], draw_data[src_idx + 2]);
        }
    }
    return 0;
}

// ===========================================================================
// 图集区域绘制（gfx_draw_image_region）
//
// 与 gfx_draw_image 的分工：后者缓存「路径 + 目标尺寸」缩放后的整图；本组接口把
// 整张图集按路径解码为原始 RGBA 常驻缓存，再按源矩形裁剪、缩放到目标矩形。
// 用途：把几十上百张小图拼成少量图集，一次性读取、反复裁剪绘制（魔塔等图块 App）。
// 解码失败也占槽（避免每帧反复读盘/解码），LRU 按 stamp 淘汰最久未用槽位。
// ===========================================================================

#ifndef GFX_REGION_CACHE_SIZE
#define GFX_REGION_CACHE_SIZE 4
#endif
#define GFX_REGION_PATH_MAX (256)

typedef struct {
    char path[GFX_REGION_PATH_MAX];
    uint8_t *rgba;      // 解码后的原始 RGBA 像素；NULL 表示读取/解码失败
    int32_t width;
    int32_t height;
    uint32_t stamp;
    uint8_t valid;
} GfxRegionCacheEntry;

static GfxRegionCacheEntry s_region_cache[GFX_REGION_CACHE_SIZE];
static uint32_t s_region_stamp = 0;

static GfxRegionCacheEntry *region_cache_get(const char *img_path) {
    if (img_path == NULL || img_path[0] == '\0') return NULL;

    GfxRegionCacheEntry *empty = NULL;
    for (int32_t i = 0; i < GFX_REGION_CACHE_SIZE; i++) {
        if (!s_region_cache[i].valid) {
            if (empty == NULL) empty = &s_region_cache[i];
            continue;
        }
        if (strncmp(s_region_cache[i].path, img_path, GFX_REGION_PATH_MAX) == 0) {
            s_region_cache[i].stamp = ++s_region_stamp;
            return &s_region_cache[i];
        }
    }

    GfxRegionCacheEntry *slot = empty;
    if (slot == NULL) {
        slot = &s_region_cache[0];
        for (int32_t i = 1; i < GFX_REGION_CACHE_SIZE; i++) {
            if (s_region_cache[i].stamp < slot->stamp) slot = &s_region_cache[i];
        }
        if (slot->rgba != NULL) free(slot->rgba);
        memset(slot, 0, sizeof *slot);
    }

    strncpy(slot->path, img_path, GFX_REGION_PATH_MAX - 1);
    slot->path[GFX_REGION_PATH_MAX - 1] = '\0';
    slot->stamp = ++s_region_stamp;
    slot->valid = 1;

    uint8_t *file_buffer = NULL;
    size_t file_size = 0;
    if (platform_read_file_to_buffer(img_path, &file_buffer, &file_size) == 0 &&
        file_size > 0 && file_size <= UINT32_MAX) {
        int32_t img_w = 0, img_h = 0;
        uint8_t *img_data = gfx_decode_image_rgba(file_buffer, (uint32_t)file_size, &img_w, &img_h);
        if (img_data != NULL && img_w > 0 && img_h > 0) {
            slot->rgba = img_data;
            slot->width = img_w;
            slot->height = img_h;
        } else if (img_data != NULL) {
            stbi_image_free(img_data);
        }
    }
    if (file_buffer != NULL) free(file_buffer);
    return slot;
}

// 从 RGBA 图集按双线性采样取 RGB（结果按不透明直写使用，忽略 alpha）。
static inline void region_sample_bilinear(const uint8_t *rgba, int32_t aw, int32_t ah,
                                          int32_t sx_lo, int32_t sy_lo,
                                          int32_t sx_hi, int32_t sy_hi,
                                          float fx, float fy,
                                          uint8_t *out_r, uint8_t *out_g, uint8_t *out_b) {
    int32_t x0 = (int32_t)floorf(fx);
    int32_t y0 = (int32_t)floorf(fy);
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;
    int32_t x1 = x0 + 1;
    int32_t y1 = y0 + 1;
    if (x0 < sx_lo) x0 = sx_lo; else if (x0 > sx_hi) x0 = sx_hi;
    if (x1 < sx_lo) x1 = sx_lo; else if (x1 > sx_hi) x1 = sx_hi;
    if (y0 < sy_lo) y0 = sy_lo; else if (y0 > sy_hi) y0 = sy_hi;
    if (y1 < sy_lo) y1 = sy_lo; else if (y1 > sy_hi) y1 = sy_hi;
    const uint8_t *p00 = rgba + ((size_t)y0 * (size_t)aw + (size_t)x0) * 4;
    const uint8_t *p10 = rgba + ((size_t)y0 * (size_t)aw + (size_t)x1) * 4;
    const uint8_t *p01 = rgba + ((size_t)y1 * (size_t)aw + (size_t)x0) * 4;
    const uint8_t *p11 = rgba + ((size_t)y1 * (size_t)aw + (size_t)x1) * 4;
    for (int32_t ch = 0; ch < 3; ch++) {
        float top = (float)p00[ch] + ((float)p10[ch] - (float)p00[ch]) * tx;
        float bot = (float)p01[ch] + ((float)p11[ch] - (float)p01[ch]) * tx;
        float v = top + (bot - top) * ty;
        if (v < 0.0f) v = 0.0f;
        if (v > 255.0f) v = 255.0f;
        uint8_t b = (uint8_t)(v + 0.5f);
        if (ch == 0) *out_r = b;
        else if (ch == 1) *out_g = b;
        else *out_b = b;
    }
    (void)ah;
}

int32_t gfx_draw_image_region(Nano_GFX *gfx, const char *img_path,
                              int32_t src_x, int32_t src_y, int32_t src_w, int32_t src_h,
                              int32_t dst_x, int32_t dst_y, int32_t dst_w, int32_t dst_h) {
    if (gfx == NULL || img_path == NULL) return -1;
    if (src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) return -1;

    GfxRegionCacheEntry *e = region_cache_get(img_path);
    if (e == NULL || e->rgba == NULL || e->width <= 0 || e->height <= 0) return -1;

    // 源矩形裁剪到图集边界
    int64_t sx0 = src_x, sy0 = src_y;
    int64_t sx1 = (int64_t)src_x + (int64_t)src_w;
    int64_t sy1 = (int64_t)src_y + (int64_t)src_h;
    if (sx0 < 0) sx0 = 0;
    if (sy0 < 0) sy0 = 0;
    if (sx1 > e->width) sx1 = e->width;
    if (sy1 > e->height) sy1 = e->height;
    if (sx0 >= sx1 || sy0 >= sy1) return -1;

    // 目标矩形裁剪到屏幕边界
    int64_t dx0 = dst_x, dy0 = dst_y;
    int64_t dx1 = (int64_t)dst_x + (int64_t)dst_w;
    int64_t dy1 = (int64_t)dst_y + (int64_t)dst_h;
    if (dx0 < 0) dx0 = 0;
    if (dy0 < 0) dy0 = 0;
    if (dx1 > (int64_t)gfx->width) dx1 = (int64_t)gfx->width;
    if (dy1 > (int64_t)gfx->height) dy1 = (int64_t)gfx->height;
    if (dx0 >= dx1 || dy0 >= dy1) return 0;

    const int32_t x_start = (int32_t)dx0;
    const int32_t y_start = (int32_t)dy0;
    const int32_t x_end = (int32_t)dx1;
    const int32_t y_end = (int32_t)dy1;
    gfx_dirty_expand(gfx, x_start, y_start, x_end, y_end);

    const int32_t sx_lo = (int32_t)sx0, sy_lo = (int32_t)sy0;
    const int32_t sx_hi = (int32_t)sx1 - 1, sy_hi = (int32_t)sy1 - 1;
    const bool exact_copy = (src_w == dst_w && src_h == dst_h &&
                             src_x >= 0 && src_y >= 0 &&
                             src_x + src_w <= e->width && src_y + src_h <= e->height);
    const bool rgb565 = (gfx->color_mode == GFX_COLOR_MODE_RGB565);
    const float fx_step = (float)src_w / (float)dst_w;
    const float fy_step = (float)src_h / (float)dst_h;
    const float fx_base = (float)src_x + (fx_step - 1.0f) * 0.5f;
    const float fy_base = (float)src_y + (fy_step - 1.0f) * 0.5f;

    for (int32_t y = y_start; y < y_end; y++) {
        uint16_t *fb565 = NULL;
        uint32_t off565 = 0;
        if (rgb565) fb565 = gfx->rgb565_access(gfx, (uint32_t)x_start, (uint32_t)y, &off565);
        const float fy = fy_base + ((float)(y - dst_y) + 0.5f) * fy_step;
        for (int32_t x = x_start; x < x_end; x++) {
            uint8_t r8 = 0, g8 = 0, b8 = 0;
            if (exact_copy) {
                const uint8_t *p = e->rgba + (((size_t)(src_y + (y - dst_y)) * (size_t)e->width) +
                                              (size_t)(src_x + (x - dst_x))) * 4;
                r8 = p[0]; g8 = p[1]; b8 = p[2];
            } else {
                const float fx = fx_base + ((float)(x - dst_x) + 0.5f) * fx_step;
                region_sample_bilinear(e->rgba, e->width, e->height,
                                       sx_lo, sy_lo, sx_hi, sy_hi, fx, fy,
                                       &r8, &g8, &b8);
            }
            if (rgb565) {
                fb565[off565++] = rgb888_to_rgb565(r8, g8, b8);
            } else {
                gfx_set_pixel(gfx, (uint32_t)x, (uint32_t)y, r8, g8, b8);
            }
        }
    }
    return 0;
}

// 双线性过滤一个颜色通道：p** 为四个角像素，ax/ay 为 [0,1) 的插值权重。
static inline float gfx_bilinear_channel(const uint8_t *p00, const uint8_t *p10,
                                         const uint8_t *p01, const uint8_t *p11,
                                         float ax, float ay, int32_t ch) {
    float top = (float)p00[ch] + ((float)p10[ch] - (float)p00[ch]) * ax;
    float bot = (float)p01[ch] + ((float)p11[ch] - (float)p01[ch]) * ax;
    return top + (bot - top) * ay;
}

// 折射位移栅格的逐行梯度暂存（跨调用复用；每行 2 组：列方向 Gx 与行方向 Gy）
static float *s_refract_grad = NULL;
static size_t s_refract_grad_cap = 0;

// 取得至少 need 个 float 的暂存区；失败返回 NULL。
static float *gfx_refract_grad_scratch(size_t need) {
    if (need <= s_refract_grad_cap) return s_refract_grad;
    float *grown = (float *)platform_malloc(need * sizeof(float));
    if (grown == NULL) return NULL;
    if (s_refract_grad != NULL) free(s_refract_grad);
    s_refract_grad = grown;
    s_refract_grad_cap = need;
    return s_refract_grad;
}

// 计算高度场第 j 行各格的**中心差分梯度**（以格为单位）：越界的行列按钳位取，
// 因此边界处梯度自然衰减为 0（水面在屏幕边缘也是平的）。gx/gy 各需 grid_w 个 float。
static void gfx_height_grad_row(const float *hgt, uint32_t grid_w, uint32_t grid_h,
                                int32_t j, float *gx, float *gy, float strength) {
    const int32_t j_up = (j > 0) ? j - 1 : 0;
    const int32_t j_dn = (j + 1 < (int32_t)grid_h) ? j + 1 : (int32_t)grid_h - 1;
    const float *row_up = hgt + (size_t)j_up * grid_w;
    const float *row    = hgt + (size_t)j * grid_w;
    const float *row_dn = hgt + (size_t)j_dn * grid_w;

    for (uint32_t i = 0; i < grid_w; i++) {
        const int32_t i_l = (i > 0) ? (int32_t)i - 1 : 0;
        const int32_t i_r = (i + 1 < grid_w) ? (int32_t)i + 1 : (int32_t)grid_w - 1;
        gx[i] = (row[i_r]  - row[i_l])  * strength;   // 列方向坡度（左右）
        gy[i] = (row_dn[i] - row_up[i]) * strength;   // 行方向坡度（上下）
    }
}

// 高度场折射绘制（水波/水面波纹）：图像缩放到 (width,height)，按 gw×gh 的**高度场**
// （水位/振幅栅格，行优先；0 = 平静水面）对每个目标像素做折射位移采样：
//
//     src = dst − strength · ∇h                （∇h 用中心差分，逐格算、双线性插值到像素）
//     src_x = x − Gx,  src_y = y − Gy,  越界钳位
//
// 为什么用**梯度**而不是"以画面中心为原点的径向缩放"：水面的折射偏移由水面**法向**
// 决定，法向就是高度场的梯度；对圆形外扩的波纹，梯度天然沿半径方向，于是折射纹样
// **圆形对称于波源**（一圈圈同心环），与波源在屏幕何处无关。径向缩放那种写法把
// 位移锚死在矩形中心上，波纹再圆也会被拉成"离屏幕中心越远越夸张"的非对称形变
// （ui_ripple.c 用的是后者，本工程的水波 App 因此显式改成梯度位移）。
//
// 纹理采样为**双线性**（最近邻会把连续位移量化成整数像素 ⇒ 折射出现马赛克）；
// 位移栅格同样按格中心双线性插值到像素（栅格不必与目标尺寸成整数倍关系）。
// 纹理经图像缓存（键 = 路径 + 目标尺寸），像素不进解释器堆。
// 返回 0 成功、-1 失败（参数非法/读文件/解码失败）。
int32_t gfx_draw_image_refract(Nano_GFX *gfx, char *img_path, uint32_t x0, uint32_t y0,
                               uint32_t width, uint32_t height,
                               uint32_t grid_w, uint32_t grid_h,
                               const float *hgt, float strength) {
    if (gfx == NULL || hgt == NULL) return -1;
    if (width == 0 || height == 0 || grid_w == 0 || grid_h == 0) return -1;
    if (!(strength > 0.0f) || !(strength < 1e6f)) return -1;

    const uint8_t *tex = gfx_image_texture_get(img_path, width, height, 0);
    if (tex == NULL) return -1;

    // 目标矩形裁剪到屏幕
    uint32_t x_end = (x0 + width  > gfx->width)  ? gfx->width  : x0 + width;
    uint32_t y_end = (y0 + height > gfx->height) ? gfx->height : y0 + height;
    if (x_end <= x0 || y_end <= y0) return 0;

    gfx_mark_dirty(gfx, (int32_t)x0, (int32_t)y0, (int32_t)(x_end - x0), (int32_t)(y_end - y0));

    // 两行梯度暂存：gx0/gy0 对应格行 j0，gx1/gy1 对应格行 j1（各 grid_w 个）
    float *scratch = gfx_refract_grad_scratch((size_t)grid_w * 4u);
    if (scratch == NULL) return -1;
    float *gx0 = scratch;
    float *gy0 = gx0 + grid_w;
    float *gx1 = gy0 + grid_w;
    float *gy1 = gx1 + grid_w;

    const float gsx = (float)grid_w / (float)width;   // 像素 -> 栅格坐标步进
    const float gsy = (float)grid_h / (float)height;
    const float max_ox = (float)width  * 0.25f;       // 位移上限（防止极端振幅把画面撕碎）
    const float max_oy = (float)height * 0.25f;

    int32_t cached_j0 = -1, cached_j1 = -1;

    for (uint32_t y = y0; y < y_end; y++) {
        // 每行取一次帧缓冲行指针（RGB565 直写；RGB888 逐像素经图形层转换）
        uint16_t *fb_row = NULL;
        if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
            uint32_t row_off = 0;
            fb_row = gfx->rgb565_access(gfx, x0, y, &row_off);
            fb_row += row_off;
        }

        // 行方向（y）的栅格插值权重
        float gy = ((float)(y - y0) + 0.5f) * gsy - 0.5f;
        int32_t j0 = (int32_t)floorf(gy);
        float fy = gy - (float)j0;
        if (j0 < 0) { j0 = 0; fy = 0.0f; }
        else if (j0 > (int32_t)grid_h - 1) { j0 = (int32_t)grid_h - 1; fy = 0.0f; }
        int32_t j1 = (j0 + 1 < (int32_t)grid_h) ? j0 + 1 : j0;

        if (j0 != cached_j0) {
            gfx_height_grad_row(hgt, grid_w, grid_h, j0, gx0, gy0, strength);
            cached_j0 = j0;
        }
        if (j1 != cached_j1) {
            gfx_height_grad_row(hgt, grid_w, grid_h, j1, gx1, gy1, strength);
            cached_j1 = j1;
        }

        for (uint32_t x = x0; x < x_end; x++) {
            // 列方向的栅格插值权重
            float gx = ((float)(x - x0) + 0.5f) * gsx - 0.5f;
            int32_t i0 = (int32_t)floorf(gx);
            float fx = gx - (float)i0;
            if (i0 < 0) { i0 = 0; fx = 0.0f; }
            else if (i0 > (int32_t)grid_w - 1) { i0 = (int32_t)grid_w - 1; fx = 0.0f; }
            int32_t i1 = (i0 + 1 < (int32_t)grid_w) ? i0 + 1 : i0;

            // 双线性插值两个方向的梯度
            float ox = (gx0[i0] + (gx0[i1] - gx0[i0]) * fx)
                     + (((gx1[i0] + (gx1[i1] - gx1[i0]) * fx)
                         - (gx0[i0] + (gx0[i1] - gx0[i0]) * fx)) * fy);
            float oy = (gy0[i0] + (gy0[i1] - gy0[i0]) * fx)
                     + (((gy1[i0] + (gy1[i1] - gy1[i0]) * fx)
                         - (gy0[i0] + (gy0[i1] - gy0[i0]) * fx)) * fy);
            if (!(ox > -1e6f) || !(ox < 1e6f)) ox = 0.0f;    // NaN/Inf 兜底
            if (!(oy > -1e6f) || !(oy < 1e6f)) oy = 0.0f;
            if (ox >  max_ox) ox =  max_ox; else if (ox < -max_ox) ox = -max_ox;
            if (oy >  max_oy) oy =  max_oy; else if (oy < -max_oy) oy = -max_oy;

            // 源坐标（dst 反向偏移；水面法向朝外 ⇒ 该处内容被"吸"向波峰）
            float src_x = (float)(x - x0) - ox;
            float src_y = (float)(y - y0) - oy;
            if (src_x < 0.0f) src_x = 0.0f; else if (src_x > (float)(width  - 1)) src_x = (float)(width  - 1);
            if (src_y < 0.0f) src_y = 0.0f; else if (src_y > (float)(height - 1)) src_y = (float)(height - 1);

            // 纹理双线性过滤（量化到整数像素会把连续位移变成一块块像素 ⇒ 块状折射条纹）
            int32_t sx0 = (int32_t)src_x;
            int32_t sy0 = (int32_t)src_y;
            int32_t sx1 = (sx0 + 1 < (int32_t)width)  ? sx0 + 1 : sx0;
            int32_t sy1 = (sy0 + 1 < (int32_t)height) ? sy0 + 1 : sy0;
            float ax = src_x - (float)sx0;
            float ay = src_y - (float)sy0;
            const uint8_t *p00 = tex + ((size_t)sy0 * width + (size_t)sx0) * 3;
            const uint8_t *p10 = tex + ((size_t)sy0 * width + (size_t)sx1) * 3;
            const uint8_t *p01 = tex + ((size_t)sy1 * width + (size_t)sx0) * 3;
            const uint8_t *p11 = tex + ((size_t)sy1 * width + (size_t)sx1) * 3;
            uint16_t v = rgb888_to_rgb565((uint8_t)(gfx_bilinear_channel(p00, p10, p01, p11, ax, ay, 0) + 0.5f),
                                          (uint8_t)(gfx_bilinear_channel(p00, p10, p01, p11, ax, ay, 1) + 0.5f),
                                          (uint8_t)(gfx_bilinear_channel(p00, p10, p01, p11, ax, ay, 2) + 0.5f));

            if (fb_row != NULL) fb_row[x - x0] = v;
            else gfx_write_pixel_rgb565(gfx, x, y, v);
        }
    }
    return 0;
}

// 从内存缓冲区读取图像并绘制到 frame_buffer（无缓存，每次重新解码和缩放）
// img_buffer: 包含图像文件数据的内存缓冲区（如 PNG/JPG/BMP 等格式）
// buffer_size: 缓冲区的字节长度
// x0, y0: 目标区域左上角坐标
// width, height: 目标区域宽高（图像将被缩放到此大小）
// 图像格式由 stb_image 自动识别

typedef struct {
    Nano_GFX *gfx;
    uint8_t *img_buffer;
    uint32_t buffer_size;
    uint32_t x0;
    uint32_t y0;
    uint32_t width;
    uint32_t height;
} gfx_draw_image_buffer_params_t;

static void gfx_draw_image_buffer_task(void *param) {
    gfx_draw_image_buffer_params_t *p = (gfx_draw_image_buffer_params_t *)param;

    int img_w, img_h, channels;
    // 请求 RGBA 四通道，保留 alpha，绘制时用 gfx_blend_pixel 与背景做 alpha 混合
    unsigned char *img_data = stbi_load_from_memory(p->img_buffer, (int)p->buffer_size, &img_w, &img_h, &channels, 4);
    if (img_data != NULL) {
        uint8_t *draw_data = img_data;
        uint32_t draw_w = img_w;
        uint32_t draw_h = img_h;

        if (!(p->width == 0 && p->height == 0)) {
            draw_data = (uint8_t *)platform_malloc(p->width * p->height * 4);
            if (draw_data != NULL) {
                stbir_resize_uint8_linear(
                    img_data, img_w, img_h, 0,
                    draw_data, (int)p->width, (int)p->height, 0,
                    STBIR_RGBA
                );
                stbi_image_free(img_data);
                draw_w = p->width;
                draw_h = p->height;
            } else {
                stbi_image_free(img_data);
                return;
            }
        }

        uint32_t x_end = (p->x0 + draw_w > p->gfx->width) ? p->gfx->width : p->x0 + draw_w;
        uint32_t y_end = (p->y0 + draw_h > p->gfx->height) ? p->gfx->height : p->y0 + draw_h;

        for (uint32_t y = p->y0; y < y_end; y++) {
            for (uint32_t x = p->x0; x < x_end; x++) {
                uint32_t src_x = x - p->x0;
                uint32_t src_y = y - p->y0;
                uint32_t src_idx = (src_y * draw_w + src_x) * 4;
                gfx_blend_pixel(p->gfx, x, y, draw_data[src_idx], draw_data[src_idx + 1], draw_data[src_idx + 2], draw_data[src_idx + 3]);
            }
        }

        if (p->width == 0 && p->height == 0) {
            stbi_image_free(img_data);
        } else {
            free(draw_data);
        }
    }
}

void gfx_draw_image_buffer(Nano_GFX *gfx, uint8_t *img_buffer, uint32_t buffer_size, uint32_t x0, uint32_t y0, uint32_t width, uint32_t height) {
    if (img_buffer == NULL || buffer_size == 0) {
        return;
    }

    gfx_draw_image_buffer_params_t params = {
        .gfx = gfx,
        .img_buffer = img_buffer,
        .buffer_size = buffer_size,
        .x0 = x0,
        .y0 = y0,
        .width = width,
        .height = height
    };

    if (platform_run_with_stack(gfx_draw_image_buffer_task, &params, 32768) != 0) {
        printf("gfx_draw_image_buffer: stack runner unavailable\n");
    }
}

// ============================================================================
// 新增：图像解码与绘制拆分函数
// ============================================================================

typedef struct {
    uint8_t *img_buffer;
    uint32_t buffer_size;
    uint32_t req_width;
    uint32_t req_height;
    uint8_t *out_rgb888;
    uint32_t *out_width;
    uint32_t *out_height;
    int32_t result;
} gfx_decode_image_buffer_params_t;

static void gfx_decode_image_buffer_task(void *param) {
    gfx_decode_image_buffer_params_t *p = (gfx_decode_image_buffer_params_t *)param;

    int img_w, img_h, channels;
    unsigned char *img_data = stbi_load_from_memory(p->img_buffer, (int)p->buffer_size, &img_w, &img_h, &channels, 3);
    if (img_data == NULL) {
        p->result = -1;
        return;
    }

    if (p->req_width == 0 && p->req_height == 0) {
        memcpy(p->out_rgb888, img_data, img_w * img_h * 3);
        *p->out_width = (uint32_t)img_w;
        *p->out_height = (uint32_t)img_h;
    } else {
        stbir_resize_uint8_linear(
            img_data, img_w, img_h, 0,
            p->out_rgb888, (int)p->req_width, (int)p->req_height, 0,
            STBIR_RGB
        );
        *p->out_width = p->req_width;
        *p->out_height = p->req_height;
    }

    stbi_image_free(img_data);
    p->result = 0;
}

// 等比“覆盖”目标矩形的解码尺寸（保持原图宽高比，取最小放大倍数）。
// 只读图像头部（stbi_info），不分配/解码像素，供调用方据此分配输出缓冲区。
int32_t gfx_image_cover_size(const uint8_t *img_buffer, uint32_t buffer_size,
                             uint32_t target_w, uint32_t target_h,
                             uint32_t *out_w, uint32_t *out_h) {
    if (img_buffer == NULL || buffer_size == 0 || buffer_size > INT32_MAX
        || target_w == 0 || target_h == 0 || out_w == NULL || out_h == NULL) {
        return -1;
    }
    int src_w = 0, src_h = 0, channels = 0;
    if (!stbi_info_from_memory(img_buffer, (int)buffer_size, &src_w, &src_h, &channels)) {
        return -1;
    }
    if (src_w <= 0 || src_h <= 0) return -1;

    // 比例比较用交叉相乘（纯整数，不引入浮点误差）：
    //   src_w/src_h ≥ target_w/target_h  → 原图相对更“宽” → 受**高度**约束
    const uint64_t sw = (uint64_t)src_w, sh = (uint64_t)src_h;
    const uint64_t tw = (uint64_t)target_w, th = (uint64_t)target_h;
    uint32_t dst_w, dst_h;
    if (sw * th >= sh * tw) {
        // 高度对齐屏幕，宽度按比例向上取整（保证 ≥ target_w，不留下细缝）
        dst_h = target_h;
        uint64_t w64 = (sw * th + sh - 1) / sh;
        dst_w = (uint32_t)(w64 < tw ? tw : w64);
    } else {
        dst_w = target_w;
        uint64_t h64 = (sh * tw + sw - 1) / sw;
        dst_h = (uint32_t)(h64 < th ? th : h64);
    }
    *out_w = dst_w;
    *out_h = dst_h;
    return 0;
}

// 从内存缓冲区解码图像到调用者预先分配的 RGB888 缓冲区
// img_buffer: 图像文件数据（PNG/JPG/BMP等）
// buffer_size: 缓冲区字节长度
// req_width, req_height: 请求的输出宽高。若都为0，则按原始图像尺寸输出（调用者需确保 out_rgb888 足够大）。
// out_rgb888: 调用者预先分配的 RGB888 缓冲区（3字节/像素）
// out_width, out_height: 返回实际解码后的图像宽高
// 返回: 0 成功，-1 失败
int32_t gfx_decode_image_buffer(uint8_t *img_buffer, uint32_t buffer_size,
                                uint32_t req_width, uint32_t req_height,
                                uint8_t *out_rgb888,
                                uint32_t *out_width, uint32_t *out_height) {
    if (img_buffer == NULL || buffer_size == 0 || out_rgb888 == NULL || out_width == NULL || out_height == NULL) {
        return -1;
    }

    gfx_decode_image_buffer_params_t params = {
        .img_buffer = img_buffer,
        .buffer_size = buffer_size,
        .req_width = req_width,
        .req_height = req_height,
        .out_rgb888 = out_rgb888,
        .out_width = out_width,
        .out_height = out_height,
        .result = -1
    };

    if (platform_run_with_stack(gfx_decode_image_buffer_task, &params, 32768) != 0) {
        printf("gfx_decode_image_buffer: stack runner unavailable\n");
    }
    return params.result;
}

// 从内存缓冲区解码图像为 RGBA 四通道像素（不缩放、不绘制）
// img_buffer: 图像文件数据（PNG/JPG/BMP等）
// buffer_size: 缓冲区字节长度
// out_width, out_height: 返回解码后的图像宽高
// 返回: 解码后的 RGBA 像素缓冲区（stb_image 经 platform_malloc 分配于PSRAM，调用者负责 free）；失败返回 NULL
typedef struct {
    uint8_t *img_buffer;
    uint32_t buffer_size;
    uint8_t *out_rgba;
    int32_t *out_width;
    int32_t *out_height;
} gfx_decode_image_rgba_params_t;

static void gfx_decode_image_rgba_task(void *param) {
    gfx_decode_image_rgba_params_t *p = (gfx_decode_image_rgba_params_t *)param;
    int img_w, img_h, channels;
    unsigned char *img_data = stbi_load_from_memory(p->img_buffer, (int)p->buffer_size, &img_w, &img_h, &channels, 4);
    if (img_data != NULL) {
        p->out_rgba = img_data;
        *p->out_width = img_w;
        *p->out_height = img_h;
    }
}

uint8_t *gfx_decode_image_rgba(uint8_t *img_buffer, uint32_t buffer_size, int32_t *out_width, int32_t *out_height) {
    if (img_buffer == NULL || buffer_size == 0 || out_width == NULL || out_height == NULL) {
        return NULL;
    }
    *out_width = 0;
    *out_height = 0;

    gfx_decode_image_rgba_params_t params = {
        .img_buffer = img_buffer,
        .buffer_size = buffer_size,
        .out_rgba = NULL,
        .out_width = out_width,
        .out_height = out_height
    };

    if (platform_run_with_stack(gfx_decode_image_rgba_task, &params, 32768) != 0) {
        printf("gfx_decode_image_rgba: stack runner unavailable\n");
    }
    return params.out_rgba;
}

// 将 RGB888 缓冲区中的一块子矩形绘制到 NanoGFX（逐像素拷贝，不缩放）
// rgb888_buffer: RGB888 像素数据（3字节/像素，按行优先连续存储）
// buf_width, buf_height: 整个缓冲区的宽高
// src_x, src_y: 取图左上角在缓冲区内的坐标
// x0, y0: 落屏左上角
// width, height: 要画的宽高
// 源矩形越界部分（→缓冲区边界）与目标越界部分（→屏幕边界）自动裁剪。
void gfx_draw_rgb888_buffer_region(Nano_GFX *gfx, const uint8_t *rgb888_buffer,
                                   uint32_t buf_width, uint32_t buf_height,
                                   uint32_t src_x, uint32_t src_y,
                                   uint32_t x0, uint32_t y0,
                                   uint32_t width, uint32_t height) {
    if (gfx == NULL || rgb888_buffer == NULL || buf_width == 0 || buf_height == 0) return;
    if (width == 0 || height == 0) return;
    if (src_x >= buf_width || src_y >= buf_height) return;
    if (x0 >= gfx->width || y0 >= gfx->height) return;

    // 源矩形裁剪到缓冲区（用 64 位比较，避免 width 取极大值时相加溢出）
    if ((uint64_t)src_x + width > buf_width)   width  = buf_width - src_x;
    if ((uint64_t)src_y + height > buf_height) height = buf_height - src_y;
    // 目标矩形裁剪到屏幕
    if ((uint64_t)x0 + width > gfx->width)   width  = gfx->width - x0;
    if ((uint64_t)y0 + height > gfx->height) height = gfx->height - y0;
    if (width == 0 || height == 0) return;

    const uint32_t x_end = x0 + width;
    const uint32_t y_end = y0 + height;

    // B1 快路径：RGB565 行直写（行指针每行一次，消除逐像素函数调用）
    if (gfx->color_mode == GFX_COLOR_MODE_RGB565) {
        gfx_dirty_expand(gfx, (int32_t)x0, (int32_t)y0, (int32_t)x_end, (int32_t)y_end);
        for (uint32_t y = y0; y < y_end; y++) {
            uint32_t off = 0;
            uint16_t *fb = gfx->rgb565_access(gfx, x0, y, &off);
            const uint8_t *src = rgb888_buffer + (((uint64_t)(src_y + (y - y0)) * buf_width) + src_x) * 3;
            for (uint32_t x = x0; x < x_end; x++) {
                fb[off++] = rgb888_to_rgb565(src[0], src[1], src[2]);
                src += 3;
            }
        }
        return;
    }

    for (uint32_t y = y0; y < y_end; y++) {
        const uint8_t *src_row = rgb888_buffer + ((uint64_t)(src_y + (y - y0)) * buf_width + src_x) * 3;
        for (uint32_t x = x0; x < x_end; x++) {
            const uint8_t *p = src_row + (uint64_t)(x - x0) * 3;
            gfx_set_pixel(gfx, x, y, p[0], p[1], p[2]);
        }
    }
}

// 将 RGB888 图像缓冲区绘制到 NanoGFX（整张图，从 (x0,y0) 起，超出屏幕部分被裁剪）
// rgb888_buffer: RGB888 像素数据（3字节/像素，按行优先连续存储）
// img_width, img_height: 图像宽高
// x0, y0: 绘制起始坐标
void gfx_draw_rgb888_buffer(Nano_GFX *gfx, uint8_t *rgb888_buffer,
                            uint32_t img_width, uint32_t img_height,
                            uint32_t x0, uint32_t y0) {
    gfx_draw_rgb888_buffer_region(gfx, rgb888_buffer, img_width, img_height, 0, 0,
                                  x0, y0, img_width, img_height);
}


// ===========================================================================
// 精灵（透明背景贴图）绘制
//
// 用途：icon/ 下的游戏精灵（黄金矿工 gm_*.png 等）都是**透明背景**的小图，
// 必须按 RGBA alpha 混合、按原始尺寸落屏（gfx_draw_image 会缩放到目标矩形且丢弃
// alpha 通道，画出来是不透明方块）。缓存策略：解码一次常驻，键为文件路径；
// 解码失败也占槽（避免每帧反复读盘/解码），LRU 按 stamp 淘汰最久未用。
// ===========================================================================

#ifndef GFX_SPRITE_CACHE_SIZE
#define GFX_SPRITE_CACHE_SIZE 12     // 12 个槽位：黄金矿工 9 个精灵 + 余量
#endif
#define GFX_SPRITE_PATH_MAX   (128)

typedef struct {
    char path[GFX_SPRITE_PATH_MAX];
    uint8_t *rgba;      // 解码后的 RGBA 像素（原始尺寸）；NULL 表示读取/解码失败
    int32_t width;
    int32_t height;
    uint32_t stamp;     // LRU 时戳（越大越新）
    uint8_t valid;      // 1 = 槽位已占用（含失败结果）
} SpriteCacheEntry;

static SpriteCacheEntry s_sprite_cache[GFX_SPRITE_CACHE_SIZE];
static uint32_t s_sprite_stamp = 0;

// 按路径取缓存项（未命中则现场解码）；path 非法返回 NULL。
static SpriteCacheEntry *sprite_cache_get(const char *img_path) {
    if (img_path == NULL || img_path[0] == '\0') return NULL;

    SpriteCacheEntry *empty = NULL;
    for (int32_t i = 0; i < GFX_SPRITE_CACHE_SIZE; i++) {
        if (!s_sprite_cache[i].valid) {
            if (empty == NULL) empty = &s_sprite_cache[i];
            continue;
        }
        if (strncmp(s_sprite_cache[i].path, img_path, GFX_SPRITE_PATH_MAX) == 0) {
            s_sprite_cache[i].stamp = ++s_sprite_stamp;
            return &s_sprite_cache[i];
        }
    }

    // 未命中：优先空槽，否则淘汰最久未用的槽
    SpriteCacheEntry *slot = empty;
    if (slot == NULL) {
        slot = &s_sprite_cache[0];
        for (int32_t i = 1; i < GFX_SPRITE_CACHE_SIZE; i++) {
            if (s_sprite_cache[i].stamp < slot->stamp) slot = &s_sprite_cache[i];
        }
        if (slot->rgba != NULL) {
            free(slot->rgba);
        }
        memset(slot, 0, sizeof *slot);
    }

    strncpy(slot->path, img_path, GFX_SPRITE_PATH_MAX - 1);
    slot->path[GFX_SPRITE_PATH_MAX - 1] = '\0';
    slot->stamp = ++s_sprite_stamp;
    slot->valid = 1;

    int32_t img_w = 0, img_h = 0;
    unsigned char *img_data = NULL;
    uint8_t *file_buffer = NULL;
    size_t file_size = 0;
    if (platform_read_file_to_buffer(img_path, &file_buffer, &file_size) == 0 &&
        file_size > 0 && file_size <= UINT32_MAX) {
        // 与 C 图标共用大栈内存解码路径，避免平台相关的 stdio 文件加载。
        img_data = gfx_decode_image_rgba(file_buffer, (uint32_t)file_size, &img_w, &img_h);
    }
    if (file_buffer != NULL) free(file_buffer);
    if (img_data != NULL && img_w > 0 && img_h > 0) {
        slot->rgba = img_data;
        slot->width = img_w;
        slot->height = img_h;
    }
    else if (img_data != NULL) {
        stbi_image_free(img_data);
    }
    return slot;
}

int32_t gfx_sprite_info(const char *img_path, int32_t *out_width, int32_t *out_height) {
    SpriteCacheEntry *e = sprite_cache_get(img_path);
    if (e == NULL || e->rgba == NULL) return -1;
    if (out_width != NULL)  *out_width = e->width;
    if (out_height != NULL) *out_height = e->height;
    return 0;
}

int32_t gfx_draw_sprite(Nano_GFX *gfx, const char *img_path, int32_t cx, int32_t cy) {
    if (gfx == NULL) return -1;
    SpriteCacheEntry *e = sprite_cache_get(img_path);
    if (e == NULL || e->rgba == NULL) return -1;

    const int32_t w = e->width;
    const int32_t h = e->height;
    const int32_t x0 = cx - w / 2;
    const int32_t y0 = cy - h / 2;
    int32_t xs = (x0 < 0) ? 0 : x0;
    int32_t ys = (y0 < 0) ? 0 : y0;
    int32_t xe = (x0 + w > (int32_t)gfx->width)  ? (int32_t)gfx->width  : x0 + w;
    int32_t ye = (y0 + h > (int32_t)gfx->height) ? (int32_t)gfx->height : y0 + h;

    for (int32_t y = ys; y < ye; y++) {
        const uint8_t *row = e->rgba + (size_t)(y - y0) * (size_t)w * 4;
        for (int32_t x = xs; x < xe; x++) {
            const uint8_t *src = row + (size_t)(x - x0) * 4;
            if (src[3] == 0) continue;
            gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y, src[0], src[1], src[2], src[3]);
        }
    }
    return 0;
}

int32_t gfx_draw_sprite_rotated(Nano_GFX *gfx, const char *img_path, int32_t pivot_x, int32_t pivot_y, float angle_rad) {
    if (gfx == NULL) return -1;
    SpriteCacheEntry *e = sprite_cache_get(img_path);
    if (e == NULL || e->rgba == NULL) return -1;

    const int32_t w = e->width;
    const int32_t h = e->height;
    const float s = sinf(angle_rad), c = cosf(angle_rad);

    // 贴图局部坐标系：枢轴 = 上缘中点，局部 x∈[-w/2, w/2)，y∈[0, h)
    // 正映射：screen = pivot + lx*(c, -s) + ly*(s, c)（局部竖直轴对齐旋转方向）
    // 先旋转四角求目标包围盒，并裁剪到屏幕
    const float corner_lx[4] = { -w / 2.0f, w / 2.0f, -w / 2.0f, w / 2.0f };
    const float corner_ly[4] = { 0.0f, 0.0f, (float)h, (float)h };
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
            if (e->rgba[src_idx + 3] == 0) continue;
            gfx_blend_pixel(gfx, (uint32_t)x, (uint32_t)y,
                e->rgba[src_idx], e->rgba[src_idx + 1], e->rgba[src_idx + 2], e->rgba[src_idx + 3]);
        }
    }
    return 0;
}
