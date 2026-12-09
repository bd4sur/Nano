#ifndef __NANO_PLATFORM_H__
#define __NANO_PLATFORM_H__

#include "utils.h"

#ifdef __cplusplus
extern "C" {
#endif

// 业务资源根（**唯一事实来源**，两个宏不可互换）
//
//   PLATFORM_ROOT_DIR —— 字符串**前缀**（无尾斜杠），只用于 "PREFIX \"/sub\"" 拼接：
//     ESP32（Arduino/IDF，含 NANO_ESP32_S3/P4）：SD 卡根目录 → 空串，"/dict" 等路径直接落在 SD 根；
//     Linux/WASM：宿主文件系统下的独立工作目录。
//   PLATFORM_ROOT_PATH —— 资源根的**规范路径**，可直接交给 hal_fs（open/opendir/mkdir/list）：
//     ESP32 = "/"（SD 卷根；注意 FatFs 编译为 FF_FS_RPATH=0，**不认 "\." 这类点段**，
//     必须是卷根本身）；其他平台 = PLATFORM_ROOT_DIR。
//   凡"把资源根当目录/路径传"的地方一律用 PLATFORM_ROOT_PATH。
//   （relative-path 解析统一由 am_native_Fs.c 的 am_native_fs_resolve() 做规范化，
//     业务代码正常只需写相对路径、根写作 "."；它不是前缀而是"根路径"，不要互相替代。）
#if defined(ESP32) || defined(ARDUINO_ARCH_ESP32) || defined(ESP_PLATFORM) \
    || defined(NANO_ESP32_S3) || defined(NANO_ESP32_P4)
    #define PLATFORM_ROOT_DIR ""
    #define PLATFORM_ROOT_PATH "/"
#else
    // 桌面/WASM/树莓派等：资源目录的默认位置。部署到别的路径（例如树莓派上放在
    // /opt/linglong、或换一个用户名）时，**构建期**覆盖即可，不必改源码：
    //   make tty CFLAGS+=-DNANO_ROOT_DIR='"/opt/linglong"'
    // 为什么不做成运行时（环境变量）：C 侧 41 处路径都是 `PLATFORM_ROOT_DIR "/x"` 的
    // 字面量拼接、还有 animac 解释器的 base_dir 等，运行时替换要把这些全部改成函数调用，
    // 收益（一个开发期便利）远小于风险；需要多份资源目录时用不同构建或软链接。
    #ifndef NANO_ROOT_DIR
        #define NANO_ROOT_DIR "/home/bd4sur/linglong"
    #endif
    #define PLATFORM_ROOT_DIR NANO_ROOT_DIR
    #define PLATFORM_ROOT_PATH PLATFORM_ROOT_DIR
#endif

// ===============================================================================
// 平台选择
// 默认跟随 Arduino IDE 所选板型自动判定（ARDUINO_M5STACK_* 由 Arduino 核心自动定义）；
// 也可手动取消下方注释之一，强制指定目标平台（优先级高于自动判定）。
// 板型差异一律经 NANO_PLATFORM_* 宏控制，不要在业务代码中散落 #ifdef ARDUINO_*。
// ===============================================================================

// #define NANO_PLATFORM_M5CORE2
// #define NANO_PLATFORM_M5CORES3
// #define NANO_PLATFORM_M5TAB5
// #define NANO_PLATFORM_M5COREP4X

#if !defined(NANO_PLATFORM_M5CORE2) && !defined(NANO_PLATFORM_M5CORES3) \
    && !defined(NANO_PLATFORM_M5TAB5) && !defined(NANO_PLATFORM_M5COREP4X)
    #if defined(ARDUINO_M5STACK_COREP4X)
        #define NANO_PLATFORM_M5COREP4X
    #elif defined(ARDUINO_M5STACK_TAB5)
        #define NANO_PLATFORM_M5TAB5
    #elif defined(ARDUINO_M5STACK_CORES3)
        #define NANO_PLATFORM_M5CORES3
    #else
        #define NANO_PLATFORM_M5CORE2   // 默认（含 ARDUINO_M5STACK_CORE2 及非 Arduino 环境）
    #endif
#endif

// ===============================================================================
// 平台差异参数（由 NANO_PLATFORM_* 宏选择）
// 注意：本头文件同时被纯 C 文件包含，此处只允许出现纯数字/字符串常量，
//       不得引用 ESP-IDF 类型（如 I2S_NUM_0 枚举），需要时在 .cpp 中强制转换。
// ===============================================================================

#if defined(NANO_PLATFORM_M5COREP4X)

    // SD 卡 SPI 引脚（CoreP4X：SCK=LPG10, MISO=LPG8, MOSI=LPG7, CS=G50）
    #define SD_SPI_CS_PIN    (50)
    #define SD_SPI_SCK_PIN   (10)
    #define SD_SPI_MISO_PIN  (8)
    #define SD_SPI_MOSI_PIN  (7)
    // 官方 CoreP4X microSD 示例保守使用 4MHz；这里取 ESP-IDF SDSPI 默认速率上限 20MHz。
    // 实测本机 16GB 卡：20MHz 连续读取校验通过；25MHz 挂载失败且需 VBUS 断电恢复。
    #define SD_SPI_CLOCK_HZ (20000000)

    // MIPI-DSI 由 M5GFX 管理，无 SPI 时钟可覆盖。
    #define DISPLAY_SPI_CLOCK_HZ  (0)

    // 480x480 物理屏中央放置 320x240 逻辑画面：左右各 80，上下各 120。
    #define COREP4X_DISPLAY_X0  (80)
    #define COREP4X_DISPLAY_Y0  (120)


#elif defined(NANO_PLATFORM_M5TAB5)

    // SD 卡 SPI 引脚（Tab5：SCK=43, MISO=39, MOSI=44, CS=42）
    #define SD_SPI_CS_PIN    (42)
    #define SD_SPI_SCK_PIN   (43)
    #define SD_SPI_MISO_PIN  (39)
    #define SD_SPI_MOSI_PIN  (44)

    // MIPI-DSI 由 M5GFX 管理，无 SPI 时钟可覆盖。
    #define DISPLAY_SPI_CLOCK_HZ  (0)

    // 320x240 逻辑分辨率按 3 倍最近邻映射到 960x720；
    // 1280x720 物理屏两侧各留 160 像素，保持 4:3 比例。
    #define TAB5_DISPLAY_SCALE     (3)
    #define TAB5_DISPLAY_X0        (160)
    #define TAB5_DISPLAY_Y0        (0)

#elif defined(NANO_PLATFORM_M5CORES3)

    // SD 卡 SPI 引脚（CoreS3：SCK=36, MISO=35, MOSI=37, CS=4，同 M5Unified 引脚表）
    #define SD_SPI_CS_PIN    (4)
    #define SD_SPI_SCK_PIN   (36)
    #define SD_SPI_MISO_PIN  (35)
    #define SD_SPI_MOSI_PIN  (37)

    // 显示屏 SPI 时钟（Hz）；0 = 不设置，使用 M5GFX 默认值（40MHz）。
    // Core2 上实测 60MHz 稳定（80MHz 闪屏）；CoreS3 自 2026-08 起对齐 60MHz
    // （全屏推帧理论耗时 30.7ms → 20.5ms，帧率上限 32fps → 48fps）；
    // 若真机出现撕裂/闪屏，回退为 0。
    #define DISPLAY_SPI_CLOCK_HZ  (60000000)

    // 麦克风：ES7210 I2S ADC（标准 I2S 模式，非 PDM），与扬声器共用 I2S_NUM_1
    // 引脚（参照 M5Unified）：MCLK=GPIO0, BCLK=GPIO34, WS=GPIO33, DIN=GPIO14
    #define MIC_I2S_PORT     (1)
    #define MIC_PIN_MCLK     (0)
    #define MIC_PIN_BCLK     (34)
    #define MIC_PIN_WS       (33)
    #define MIC_PIN_DATA_IN  (14)

#else // NANO_PLATFORM_M5CORE2

    // SD 卡 SPI 引脚（Core2：SCK=18, MISO=38, MOSI=23, CS=4）
    #define SD_SPI_CS_PIN    (4)
    #define SD_SPI_SCK_PIN   (18)
    #define SD_SPI_MISO_PIN  (38)
    #define SD_SPI_MOSI_PIN  (23)

    // 显示屏 SPI 时钟（Hz）：Core2 实测 60MHz 稳定（原装 40MHz 的 1.5 倍）
    #define DISPLAY_SPI_CLOCK_HZ  (60000000)

    // 麦克风：PDM 硅麦，与扬声器共用 I2S_NUM_0
    // 引脚（参照 M5Core2 FactoryTest）：CLK(WS)=GPIO0, DATA_IN=GPIO34
    #define MIC_I2S_PORT     (0)
    #define MIC_PIN_CLK      (0)
    #define MIC_PIN_DATA_IN  (34)

#endif

#ifndef SD_SPI_CLOCK_HZ
    #define SD_SPI_CLOCK_HZ (25000000)
#endif


// ===============================================================================
// 实体键盘存在性（由平台宏选择）
// 1-有实体键盘：带 I2C 十六键矩阵键盘的 Nano-Pod 系列，以及 NANO_TTY（终端键盘）；
// 0-无实体键盘：M5Core2/M5CoreS3（仅触屏，键码全部来自显式虚拟键盘：触屏软键盘 /
//               16 键虚拟键盘），以及无 UI 的 CLI/SORT/WSS。
// 实体键与触屏派生的虚拟键码同时存在时（如 NANO_TTY），运行时经 Key_Event.is_soft_key
// 区分事件来源（见 ui.h / ui_app.c get_input_event）。
// ===============================================================================
#if defined(NANO_PLATFORM_M5TAB5) \
    || defined(NANO_POD_LITE_RPI5) || defined(NANO_POD_RPI5) \
    || defined(NANO_POD_POCKETTERM35) \
    || defined(NANO_POD_LITE_CUBIE_A7Z) || defined(NANO_POD_CUBIE_A7Z) \
    || defined(NANO_POD_MP135) || defined(NANO_POD_LITE_MARGA) \
    || defined(NANO_ESP32_S3) || defined(NANO_ESP32_P4) \
    || defined(NANO_TTY)
    #define NANO_HAS_HW_KEYBOARD (1)
#else
    #define NANO_HAS_HW_KEYBOARD (0)
#endif


// ===============================================================================
// PMIC 电源键（PEK）存在性（由平台宏选择）
// 1-有 PMIC 电源键：M5Core2（AXP192）/ M5CoreS3（AXP2101），电源键锁屏功能依赖此键
//   （事件经 hal_power.h 的 power_key_poll 轮询产生，NANO_KEY_POWER）；
// 0-无：其余平台无 PMIC 电源键，应用层锁屏逻辑整体不参与编译。
// ===============================================================================
#if defined(NANO_PLATFORM_M5CORE2) || defined(NANO_PLATFORM_M5CORES3)
    #define NANO_HAS_PWR_KEY (1)
#else
    #define NANO_HAS_PWR_KEY (0)
#endif

// ===============================================================================
// Faces Keyboard3 硬件全键盘（由平台宏选择）
// 1-CoreS3：键盘经 Faces Bottom3 的 M5-Bus 挂在内部 I2C 总线（与触屏/PMIC/IMU 共总线），
//   7 位地址 0x08，固件 v03 Normal 模式经 hal_faceskbd 轮询，键码与触屏软键盘全键盘对齐；
// 0-其余平台：不参与编译。
// ===============================================================================
#if defined(NANO_PLATFORM_M5CORES3)
    #define NANO_HAS_FACES_KBD (1)
#else
    #define NANO_HAS_FACES_KBD (0)
#endif

// Tab5 Keyboard（I2C 0x6D，Ext.Port1：SDA=G0 / SCL=G1 / INT=G50）。
#if defined(NANO_PLATFORM_M5TAB5)
    #define NANO_HAS_TAB5_KBD (1)
#else
    #define NANO_HAS_TAB5_KBD (0)
#endif
// ===============================================================================
// M5 掌机 ESP32 Arduino 构建目标判定（M5Core2/M5CoreS3）
// 1-是；0-否。用于 ESP32 资源约束相关的条件编译（内存池上限、纹理分辨率等）。
// 注意：NANO_PLATFORM_M5CORE2 在非 Arduino 环境会被文首默认分支缺省定义，
// 单独 defined(NANO_PLATFORM_M5CORE2) 不是可靠的 M5 ESP32 判据——必须如此相与；
// ARDUINO_ARCH_ESP32 仅 Arduino-ESP32 核心构建定义（纯 IDF 目标不含）。
// ===============================================================================
#if defined(ARDUINO_ARCH_ESP32) \
    && (defined(NANO_PLATFORM_M5CORE2) || defined(NANO_PLATFORM_M5CORES3) \
        || defined(NANO_PLATFORM_M5TAB5) || defined(NANO_PLATFORM_M5COREP4X))
    #define NANO_IS_M5ESP (1)
#else
    #define NANO_IS_M5ESP (0)
#endif


// ===============================================================================
// 全局字符串常量
// ===============================================================================

// 版本号（YYWW）：当前 **ISO 8601 年周**——两位 ISO 周年 + 两位周数（第 1 周 = 含
// 1 月 4 日的那一周；跨年那几天可能属上一年第 52/53 周，如 2650 = 2026 年第 50 周）。
// **由构建脚本注入**，不在源码里写死：Makefile / luckfox.mk / mp135.mk /
// build_wasm_gui.sh / mp135_deploy.sh / android 的 gradle / PlatformIO pre-script
// 各自在构建期计算同一个值，保证产物版本号与构建日期一致。
// 未注入的构建（如 Arduino IDE 直接编译 .ino）回退 "0000"，提示该构建未走标准脚本。
#ifndef LLOS_VERSION
    #define LLOS_VERSION "0000"
#endif

// -------------------------------------------------------------------------------
// 平台标识串（UI 显示用，例如 "M5Core2(ESP32)" / "WASM" / "Android"）
//   * 由下方构建期平台宏自动选择，是"当前跑在什么平台"的**唯一来源**；
//     UI 文本不得再自行写死平台名。
//   * 值必须是**纯字符串字面量**（可与宽/窄字面量相邻拼接）。
//   * 特殊目标可构建期覆盖：Android 复用 NANO_WEB 平台块（见
//     android/app/src/main/cpp/CMakeLists.txt），但额外定义 NANO_ANDROID
//     以获得正确标识；也可直接 -DLLOS_PLATFORM='"Xxx"'（此处 #ifndef 保护）。
// -------------------------------------------------------------------------------
#ifndef LLOS_PLATFORM
    #if defined(NANO_ANDROID)
        #define LLOS_PLATFORM "Android"
    #elif defined(NANO_WASM_GUI)
        #define LLOS_PLATFORM "WASM"
    #elif defined(NANO_WEB)
        #define LLOS_PLATFORM "Linux/Web"
    #elif defined(NANO_TTY)
        #define LLOS_PLATFORM "Linux/TTY"
    #elif defined(NANO_POD_LITE_RPI5) || defined(NANO_POD_RPI5)
        #define LLOS_PLATFORM "RaspberryPi5"
    #elif defined(NANO_POD_POCKETTERM35)
        #define LLOS_PLATFORM "PocketTerm35"
    #elif defined(NANO_POD_LITE_ROCK5BP)
        #define LLOS_PLATFORM "ROCK5B+"
    #elif defined(NANO_POD_LITE_CUBIE_A7Z) || defined(NANO_POD_CUBIE_A7Z)
        #define LLOS_PLATFORM "CubieA7Z"
    #elif defined(NANO_POD_LUCKFOX)
        #define LLOS_PLATFORM "LuckfoxPico"
    #elif defined(NANO_POD_MP135)
        #define LLOS_PLATFORM "MP135"
    #elif defined(NANO_POD_LITE_MARGA)
        #define LLOS_PLATFORM "MARGA"
    #elif defined(NANO_ESP32_S3)
        #define LLOS_PLATFORM "ESP32-S3"
    #elif defined(NANO_ESP32_P4)
        #define LLOS_PLATFORM "ESP32-P4"
    #elif defined(NANO_IS_M5ESP) && (NANO_IS_M5ESP)
        // NANO_PLATFORM_M5CORE2 在非 Arduino 环境也会被缺省定义，故必须与
        // NANO_IS_M5ESP 相与（判据与上面的 M5 ESP32 判定完全一致）。
        #if defined(NANO_PLATFORM_M5TAB5)
            #define LLOS_PLATFORM "M5Tab5(ESP32)"
        #elif defined(NANO_PLATFORM_M5COREP4X)
            #define LLOS_PLATFORM "M5CoreP4X(ESP32)"
        #elif defined(NANO_PLATFORM_M5CORES3)
            #define LLOS_PLATFORM "M5CoreS3(ESP32)"
        #else
            #define LLOS_PLATFORM "M5Core2(ESP32)"
        #endif
    #elif defined(__linux__)
        #define LLOS_PLATFORM "Linux"
    #else
        #define LLOS_PLATFORM "Unknown"
    #endif
#endif

#define LOG_FILE_PATH PLATFORM_ROOT_DIR "/chat.jsonl"

// UI字符串缓冲区最大长度限制
#ifndef UI_STR_BUF_MAX_LENGTH
#define UI_STR_BUF_MAX_LENGTH (16384)
#endif


// ===============================================================================
// 平台相关工具函数
// ===============================================================================

void sleep_in_ms(uint32_t ms);
uint64_t get_timestamp_in_ms();
int32_t graceful_shutdown();

// 将对话记录写入日志文件（JSONL格式）
int32_t write_chat_log(char *filepath, uint64_t timestamp, wchar_t* prompt, wchar_t* response);
// 读取文件，并返回新的wchar数组
wchar_t* read_file_to_wchar(char* filename);

// 根据设备类型选择不同的 m/calloc 实现
void *platform_calloc(size_t n, size_t sizeoftype);
void *platform_calloc_internal(size_t n, size_t sizeoftype);
void *platform_malloc(size_t nbytes);
void *platform_malloc_internal(size_t nbytes);
void *platform_realloc(void *ptr, size_t n);
void *platform_realloc_internal(void *ptr, size_t n);

// 内存使用情况查询（字节）
// external：大容量主堆（ESP32上为PSRAM堆，供大块内存分配）；internal：内部RAM堆
uint32_t platform_get_free_heap_size(void);             // 主堆当前空闲总量
uint32_t platform_get_largest_free_block(void);         // 主堆最大连续空闲块
uint32_t platform_get_free_heap_size_internal(void);    // 内部RAM堆当前空闲总量
uint32_t platform_get_largest_free_block_internal(void); // 内部RAM堆最大连续空闲块

// ===============================================================================
// 任务抽象（ESP32 上由 FreeRTOS 实现；其他平台可用 pthread 等实现）
// 注意：句柄为不透明 void*，业务代码不得依赖其具体类型；
//       任务入口函数返回前必须调用 platform_task_delete_self() 自删（不返回）。
// ===============================================================================

typedef void* platform_task_handle_t;
typedef void (*platform_task_func_t)(void *arg);

// 创建任务。stack_bytes 为栈字节数；priority 数值越大优先级越高；
// core >= 0 时绑定到指定核，core < 0 时不绑核。返回 0 成功，负数失败。
int32_t platform_task_create(platform_task_func_t func, const char *name,
                             uint32_t stack_bytes, void *arg, int32_t priority,
                             int32_t core, platform_task_handle_t *out_handle);
// 任务内自删除（不返回）
void platform_task_delete_self(void);
// 按句柄强制删除任务（用于清理兜底）
void platform_task_delete(platform_task_handle_t handle);
// 任务内延时（毫秒）
void platform_task_delay_ms(uint32_t ms);

// 全内存屏障（跨核 SPSC 无锁同步用：保证屏障前的写先于屏障后的写对外可见）
#if defined(__GNUC__)
    #define platform_memory_barrier() __sync_synchronize()
#else
    #define platform_memory_barrier()  // 其他平台按需实现
#endif

// 文件系统/随机访问等 HAL 原语：**声明统一由 hal_fs.h 提供**（此处不再重复声明，
// 否则改签名时两处必然漂移——2026-12 给 list_files 加容量参数就踩过这个坑）。
// 为兼容既有"只包含 platform.h 就调 HAL"的源码，这里直接 include。
#include "hal_fs.h"

// 设置时间
void set_sys_time(int32_t year, int32_t month, int32_t day, int32_t hour, int32_t minute, int32_t second);

// 初始化文件系统
int32_t fs_init();

// 振动(0-255)
void set_vibration(uint32_t level);

// 全局主音量（0~255）：由 ui_init/系统设置写入（同时应用到扬声器硬件）；
// 音频相关 HAL（如 mic_close 恢复扬声器）读取该值恢复主音量，避免硬编码。
void    platform_set_master_volume(uint8_t volume);
uint8_t platform_get_master_volume(void);









// ===============================================================================
// Nano-Pod-Lite: Raspberry Pi 5
// ===============================================================================
#if defined(NANO_POD_LITE_RPI5)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    #define I2C_DEVFILE "/dev/i2c-1"

    // SPI设备文件
    #define SPI_DEVFILE "/dev/spidev0.0"

    // 模型目录
    #define MODEL_ROOT_DIR "/home/bd4sur/ai/_model/Nano"

    // 屏幕
    #define SSD1306
    #define OLED_I2C_ADDR (0x3c)
    #define SCREEN_WIDTH  (128)
    #define SCREEN_HEIGHT (64)

    // 键盘
    #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    #define BUZZER_GPIO 6

    // IMU
    // #define IMU_ENABLED
    #define IMU_DEVFILE "/dev/ttyAMA0"

    // UPS
    #define UPS_ENABLED
    #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    #define ASR_ENABLED
    #define TTS_ENABLED
    #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    // #define MATMUL_PTHREAD



// ===============================================================================
// Nano-Pod: Raspberry Pi 5 + SPI LCD + IMU
// ===============================================================================
#elif defined(NANO_POD_RPI5)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    #define I2C_DEVFILE "/dev/i2c-1"

    // SPI设备文件
    #define SPI_DEVFILE "/dev/spidev0.0"

    // 模型目录
    #define MODEL_ROOT_DIR "/home/bd4sur/ai/_model/Nano"

    // 屏幕
    #define USE_DEV_LIB
    #define SCREEN_SPI_CS_CHIP  (4)
    #define SCREEN_SPI_CS_LINE  (17)
    #define SCREEN_SPI_RST_CHIP (4)
    #define SCREEN_SPI_RST_LINE (27)
    #define SCREEN_SPI_DC_CHIP  (4)
    #define SCREEN_SPI_DC_LINE  (22)
    #define SCREEN_SPI_BL_CHIP  (4)
    #define SCREEN_SPI_BL_LINE  (25)

    #define OLED_I2C_ADDR (0x3c)
    #define SCREEN_WIDTH  (320)
    #define SCREEN_HEIGHT (240)

    // 键盘
    #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    #define BUZZER_GPIO 6

    // IMU
    #define IMU_ENABLED
    #define IMU_DEVFILE "/dev/ttyAMA0"

    // UPS
    #define UPS_ENABLED
    #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    #define ASR_ENABLED
    #define TTS_ENABLED
    #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    // #define MATMUL_PTHREAD


// ===============================================================================
// Nano-Pod: Waveshare PocketTerm35（树莓派5 + 3.5寸DPI屏640x480 + USB全键盘 + 触屏）
// ===============================================================================
// 与 NANO_POD_RPI5 的差异：
//   显示：微雪 3.5" DPI 屏（dtoverlay=waveshare-35dpi-5b），经 vc4-KMS 暴露为
//         /dev/fb0（640x480 RGB565）→ hal_display_framebuffer_linux.c，
//         编译期 -DFB_UPSCALE=2 将 320x240 逻辑帧放大 2 倍满屏；
//   键盘：外壳键盘为 RP2040 实现的 USB HID 全键盘（无 I2C 十六键矩阵），
//         走 Linux 控制台 stdin（termios 原始模式 + 转义序列解析），
//         映射方式参照 hal_key_ncurses_linux.c 在 PC 控制台上的处理
//         → hal_key_console_linux.c；
//   触屏：Goodix GT911（I2C 0x5d，/dev/input/eventX）→ hal_touch_evdev_linux.c，
//         物理量程 640x480，编译期 -DTOUCH_SCALE=2 还原为逻辑坐标；
//   无 IMU、无 I2C 电量计（UPS 无数据接口）、无蜂鸣器；
//   音频：扬声器经 HiFiBerry DAC（PCM5102A，ALSA card 2），无麦克风。
#elif defined(NANO_POD_POCKETTERM35)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // 模型目录
    #define MODEL_ROOT_DIR "/home/bd4sur/ai/_model/Nano"

    // 屏幕（逻辑分辨率；物理 640x480 由 FB_UPSCALE=2 放大）
    #define SCREEN_WIDTH  (320)
    #define SCREEN_HEIGHT (240)

    // ASR和TTS（无麦克风，ASR 实际不可用；TTS 经本机或外部 TTS 服务，FIFO 非阻塞，无服务时静默失败）
    #define ASR_ENABLED
    #define TTS_ENABLED
    #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"




// ===============================================================================
// Nano-Pod-Lite: Rock 5B+
// ===============================================================================
#elif defined(NANO_POD_LITE_ROCK5BP)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    #define I2C_DEVFILE "/dev/i2c-3"

    // SPI设备文件
    #define SPI_DEVFILE "/dev/spidev0.0"

    // 模型目录
    #define MODEL_ROOT_DIR "/home/bd4sur/ai/_model/Nano"

    // 屏幕
    #define SSD1309
    #define OLED_I2C_ADDR (0x3c)
    #define SCREEN_WIDTH  (128)
    #define SCREEN_HEIGHT (64)

    // 键盘
    #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    #define BUZZER_GPIO 6

    // IMU
    // #define IMU_ENABLED
    #define IMU_DEVFILE "/dev/ttyAMA0"

    // UPS
    // #define UPS_ENABLED
    // #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    #define ASR_ENABLED
    #define TTS_ENABLED
    #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    // #define MATMUL_PTHREAD



// ===============================================================================
// Nano-Pod-Lite: Cubie-A7Z
// ===============================================================================
#elif defined(NANO_POD_LITE_CUBIE_A7Z)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    #define I2C_DEVFILE "/dev/i2c-7"

    // SPI设备文件
    #define SPI_DEVFILE "/dev/spidev1.0"

    // 模型目录
    #define MODEL_ROOT_DIR "/home/radxa/ai/_model/Nano"

    // 屏幕
    #define SSD1306
    #define OLED_I2C_ADDR (0x3c)
    #define SCREEN_WIDTH  (128)
    #define SCREEN_HEIGHT (64)

    // 键盘
    #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    #define BUZZER_GPIO 6

    // IMU
    // #define IMU_ENABLED
    #define IMU_DEVFILE "/dev/ttyAMA0"

    // UPS
    // #define UPS_ENABLED
    #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    // #define ASR_ENABLED
    // #define TTS_ENABLED
    #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    // #define MATMUL_PTHREAD



// ===============================================================================
// Nano-Pod: Cubie-A7Z + SPI LCD + IMU
// ===============================================================================
#elif defined(NANO_POD_CUBIE_A7Z)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    #define I2C_DEVFILE "/dev/i2c-7"

    // SPI设备文件
    #define SPI_DEVFILE "/dev/spidev1.0"

    // 模型目录
    #define MODEL_ROOT_DIR "/home/radxa/ai/_model/Nano"

    // 屏幕
    #define USE_DEV_LIB
    #define SCREEN_SPI_CS_CHIP  (0)
    #define SCREEN_SPI_CS_LINE  (38)
    #define SCREEN_SPI_RST_CHIP (0)
    #define SCREEN_SPI_RST_LINE (36)
    #define SCREEN_SPI_DC_CHIP  (0)
    #define SCREEN_SPI_DC_LINE  (39)
    #define SCREEN_SPI_BL_CHIP  (0)
    #define SCREEN_SPI_BL_LINE  (40)

    #define OLED_I2C_ADDR (0x3c)
    #define SCREEN_WIDTH  (320)
    #define SCREEN_HEIGHT (240)

    // 键盘
    #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    #define BUZZER_GPIO 6

    // IMU
    #define IMU_ENABLED
    #define IMU_DEVFILE "/dev/ttyAS4"

    // UPS
    // #define UPS_ENABLED
    #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    // #define ASR_ENABLED
    // #define TTS_ENABLED
    #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    // #define MATMUL_PTHREAD



// ===============================================================================
// Nano-Pod: STM32MP135 + SPI LCD + IMU
// ===============================================================================
#elif defined(NANO_POD_MP135)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    #define I2C_DEVFILE "/dev/i2c-1"

    // SPI设备文件
    #define SPI_DEVFILE "/dev/spidev1.0"

    // 模型目录
    #define MODEL_ROOT_DIR "/root/ai/_model/Nano"

    // 屏幕
    #define USE_DEV_LIB
#if defined(NANO_POD_LUCKFOX)
    // Luckfox-Pico-86-Panel：720x720 面板按逻辑 360x360 运行，
    // 显示 HAL 以 FB_UPSCALE=2 整 2 倍放大后恰好满屏（无黑边）。
    // 仅 luckfox.mk 定义 NANO_POD_LUCKFOX；其余 NANO_POD_MP135 配置项与本块共用。
    // NANO_POD_LUCKFOX_320X240：可选的 320x240 档（逻辑屏 320x240，显示侧 2 倍放大居中）。
    // 同样只由 luckfox.mk 定义（make -f luckfox.mk pod LCD=320x240），
    // 默认档（不定义）保持 360x360 + FB_UPSCALE=2 的既有分辨率与缩放尺度。
#if defined(NANO_POD_LUCKFOX_320X240)
    #define SCREEN_WIDTH  (320)
    #define SCREEN_HEIGHT (240)
#else
    #define SCREEN_WIDTH  (360)
    #define SCREEN_HEIGHT (360)
#endif
    // 默认背光 100%（覆盖全局默认 204，见本文件末尾 NANO_DEFAULT_BRIGHTNESS）
    #define NANO_DEFAULT_BRIGHTNESS (255)
#else
    #define SCREEN_WIDTH  (320)
    #define SCREEN_HEIGHT (240)
#endif
    #define SCREEN_SPI_CS_CHIP  (7)
    #define SCREEN_SPI_CS_LINE  (5)
    #define SCREEN_SPI_RST_CHIP (8)
    #define SCREEN_SPI_RST_LINE (0)
    #define SCREEN_SPI_DC_CHIP  (7)
    #define SCREEN_SPI_DC_LINE  (4)

    // 键盘
    #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    // #define BUZZER_GPIO 6

    // IMU
    // #define IMU_ENABLED
    // #define IMU_DEVFILE "/dev/ttyAS4"

    // UPS
    #define UPS_ENABLED
    // #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    // #define ASR_ENABLED
    // #define TTS_ENABLED
    #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    // #define MATMUL_PTHREAD



// ===============================================================================
// Nano-Pod-Lite: Make Router Great Again 京东云RE-CS-02、红米AX5等
// ===============================================================================
#elif defined(NANO_POD_LITE_MARGA)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    #define I2C_DEVFILE "/dev/i2c-0"

    // SPI设备文件
    #define SPI_DEVFILE "/dev/spidev0.0"

    // 模型目录
    #define MODEL_ROOT_DIR "/emmc/_model"

    // 屏幕
    #define SSD1309
    #define OLED_I2C_ADDR (0x3c)
    #define SCREEN_WIDTH  (128)
    #define SCREEN_HEIGHT (64)

    // 键盘
    #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    #define BUZZER_GPIO 6

    // IMU
    // #define IMU_ENABLED
    #define IMU_DEVFILE "/dev/ttyAMA0"

    // UPS
    // #define UPS_ENABLED
    // #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    // #define ASR_ENABLED
    // #define TTS_ENABLED
    // #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    #define MATMUL_PTHREAD



// ===============================================================================
// Nano-ESP: ESP32-S3
// ===============================================================================
#elif defined(NANO_ESP32_S3)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (1024)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    // #define I2C_DEVFILE "/dev/i2c-1"

    // SPI设备文件
    // #define SPI_DEVFILE "/dev/spidev0.0"

    // 模型目录
    // #define MODEL_ROOT_DIR "/home/bd4sur/ai/_model/Nano"

    // 屏幕
    #define SSD1306
    #define OLED_I2C_ADDR (0x3c)
    #define SCREEN_WIDTH  (128)
    #define SCREEN_HEIGHT (64)

    // 键盘
    #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    #define BUZZER_GPIO 6

    // IMU
    // #define IMU_ENABLED
    // #define IMU_DEVFILE "/dev/ttyAMA0"

    // UPS
    // #define UPS_ENABLED
    // #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    // #define ASR_ENABLED
    // #define TTS_ENABLED
    // #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    // #define MATMUL_PTHREAD



// ===============================================================================
// Nano-ESP: ESP32-P4
// ===============================================================================
#elif defined(NANO_ESP32_P4)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (1024)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    // #define I2C_DEVFILE "/dev/i2c-1"

    // SPI设备文件
    // #define SPI_DEVFILE "/dev/spidev0.0"

    // 模型目录
    // #define MODEL_ROOT_DIR "/home/bd4sur/ai/_model/Nano"

    // 屏幕
    #define SSD1306
    #define OLED_I2C_ADDR (0x3c)
    #define SCREEN_WIDTH  (128)
    #define SCREEN_HEIGHT (64)

    // 键盘
    #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    #define BUZZER_GPIO 6

    // IMU
    // #define IMU_ENABLED
    // #define IMU_DEVFILE "/dev/ttyAMA0"

    // UPS
    // #define UPS_ENABLED
    // #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    // #define ASR_ENABLED
    // #define TTS_ENABLED
    // #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    // #define MATMUL_PTHREAD



// ===============================================================================
// Nano-TTY: 在终端上模拟Nano-Pod的图形界面和交互
// ===============================================================================
#elif defined(NANO_TTY)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    // #define I2C_DEVFILE "/dev/i2c-1"

    // SPI设备文件
    // #define SPI_DEVFILE "/dev/spidev0.0"

    // 模型目录
    #define MODEL_ROOT_DIR "/home/bd4sur/ai/_model/Nano"

    // 屏幕
    #define NCURSES
    // #define OLED_I2C_ADDR (0x3c)
    #define SCREEN_WIDTH  (320)
    #define SCREEN_HEIGHT (240)

    // 键盘
    // #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    // #define BUZZER_GPIO 6

    // IMU
    // #define IMU_ENABLED
    // #define IMU_DEVFILE "/dev/ttyAMA0"

    // UPS
    // #define UPS_ENABLED
    // #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    // #define ASR_ENABLED
    // #define TTS_ENABLED
    // #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    // #define MATMUL_PTHREAD



// ===============================================================================
// Nano-CLI
// ===============================================================================
#elif defined(NANO_CLI)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    // #define I2C_DEVFILE "/dev/i2c-1"

    // SPI设备文件
    // #define SPI_DEVFILE "/dev/spidev0.0"

    // 模型目录
    #define MODEL_ROOT_DIR "/home/bd4sur/ai/_model/Nano"

    // 屏幕
    // #define SSD1309
    // #define OLED_I2C_ADDR (0x3c)
    // #define SCREEN_WIDTH  (128)
    // #define SCREEN_HEIGHT (64)

    // 键盘
    // #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    // #define BUZZER_GPIO 6

    // IMU
    // #define IMU_ENABLED
    // #define IMU_DEVFILE "/dev/ttyAMA0"

    // UPS
    // #define UPS_ENABLED
    // #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    // #define ASR_ENABLED
    // #define TTS_ENABLED
    // #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    // #define MATMUL_PTHREAD



// ===============================================================================
// Nano-Sort
// ===============================================================================
#elif defined(NANO_SORT)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    // #define I2C_DEVFILE "/dev/i2c-1"

    // SPI设备文件
    // #define SPI_DEVFILE "/dev/spidev0.0"

    // 模型目录
    #define MODEL_ROOT_DIR "/home/bd4sur/ai/_model/Nano"

    // 屏幕
    // #define SSD1309
    // #define OLED_I2C_ADDR (0x3c)
    // #define SCREEN_WIDTH  (128)
    // #define SCREEN_HEIGHT (64)

    // 键盘
    // #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    // #define BUZZER_GPIO 6

    // IMU
    // #define IMU_ENABLED
    // #define IMU_DEVFILE "/dev/ttyAMA0"

    // UPS
    // #define UPS_ENABLED
    // #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    // #define ASR_ENABLED
    // #define TTS_ENABLED
    // #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    // #define MATMUL_PTHREAD



// ===============================================================================
// Nano-Web: C/S 分离架构——服务端渲染 GUI 并经 WebSocket 推流，网页薄客户端远程显示/触屏
// ===============================================================================
// 服务端（本目标 nano_web）：完整运行 GUI 渲染与状态机，显示/触屏经 nano_ws_server
// （极简 HTTP+WebSocket，零第三方依赖）与网页客户端交换帧缓冲脏矩形/触屏事件；
// 客户端（web_remote_client.html）：薄客户端，类远程桌面——画帧缓冲、上报触屏。
// 与 NANO_TTY 同为 PC Linux 全功能 GUI，差异仅在显示/输入通路（无实体键盘：
// NANO_HAS_HW_KEYBOARD=0，对齐 M5Core2 触屏-only 行为）与无音频外设（打桩）。
#elif defined(NANO_WEB)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // 模型目录
    #define MODEL_ROOT_DIR "/home/bd4sur/ai/_model/Nano"

    // 屏幕（逻辑帧缓冲尺寸；网页客户端按此尺寸渲染 canvas）
    #define SCREEN_WIDTH  (320)
    #define SCREEN_HEIGHT (240)

    // Web 服务端默认监听端口（绑定 0.0.0.0；可用环境变量 NANO_WEB_PORT 覆盖）
    #define NANO_WEB_DEFAULT_PORT (9002)

    // 姿态（IMU）：启用（番茄表重力/玲珑仪视角跟随）。数据由网页客户端浏览器
    // DeviceMotion/DeviceOrientation 事件经 WebSocket 上报（hal_imu_web_linux.c），
    // 无串口设备文件（IMU_DEVFILE 不定义，web 目标不编译 hal_imu_imu10_linux.c）。
    #define IMU_ENABLED

    // ASR和TTS（无麦克风/扬声器，均不启用）
    // #define ASR_ENABLED
    // #define TTS_ENABLED



// ===============================================================================
// Nano-WASM-GUI: 浏览器内运行的 WASM 全功能 GUI（Emscripten）
// ===============================================================================
// 与 nano_web 同为「完整 GUI + 触屏交互」目标，差异：本目标把全部业务代码编译为
// WebAssembly 在浏览器内运行（无需服务端），显示/触屏/姿态/音频经 EM_JS/EM_ASM 与
// 页面 JS 桥接；业务资源（图标/壁纸/电子书/词典/音乐/模型等）**不进产物**，
// 由页面按 manifest.json 分级挂载到 MEMFS 的 /home/bd4sur/linglong。
// 构建：infer/build_wasm_gui.sh（产物 infer/webgui/）。
// 区别于 infer/web/（既有 main_wasm.c 的 LLM-only WASM，互不相关）。
// 单线程（无 -pthread/-fopenmp：OpenMP 退化为串行；platform_task_create 恒失败，
// 寻呼机接收等依赖采集任务的调用点降级为「渲染循环内轮询采集」）。
// 音频：扬声器 = Web Audio 时间轴调度（hal_audio_out_wasm.c）；
//       麦克风 = getUserMedia + AudioWorklet 环（hal_audio_in_wasm.c）。
// 姿态经浏览器传感器事件（尽力而为）。
#elif defined(NANO_WASM_GUI)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // 模型目录（WASM 版挂载 linglong/llm 下的 nano-168m/56m-q80；菜单按白名单+存在性过滤）
    #define MODEL_ROOT_DIR PLATFORM_ROOT_DIR "/llm"

    // 屏幕（逻辑帧缓冲尺寸；页面 canvas 按此尺寸）
    //
    // 逻辑分辨率是**编译期常量**（帧缓冲尺寸、版面常量、字号档位都按它算），所以
    // 「换分辨率」= 换一份 wasm 产物，不能在运行时改。build_wasm_gui.sh 每次按
    // 320x240 / 480x360 / 480x480 / 640x480 / 960x720 五档各编一份到
    // webgui/res/<W>x<H>/，页面（webgui/index.html）按 URL ?res=（工具栏下拉切换）加载。
    // 未传 -D（直接手编 / 单测）时回落 320x240。
    #ifndef LLOS_SCREEN_WIDTH
        #define LLOS_SCREEN_WIDTH  (320)
    #endif
    #ifndef LLOS_SCREEN_HEIGHT
        #define LLOS_SCREEN_HEIGHT (240)
    #endif
    #define SCREEN_WIDTH  (LLOS_SCREEN_WIDTH)
    #define SCREEN_HEIGHT (LLOS_SCREEN_HEIGHT)

    // 姿态（IMU）：启用（番茄表重力/玲珑仪视角跟随）。数据由页面 JS 的
    // DeviceMotion/DeviceOrientation 事件经 ccall 注入（hal_imu_wasm.c）。
    #define IMU_ENABLED

    // ASR和TTS（未启用；注意：麦克风/扬声器采集播放**已具备**，这里只是两个
    // 上层业务开关——ASR 需语音模型、TTS 需 Piper，均未移植到本目标）
    // #define ASR_ENABLED
    // #define TTS_ENABLED



// ===============================================================================
// Nano-WSS
// ===============================================================================
#elif defined(NANO_WSS)

    // UI字符串缓冲区最大长度限制
    #define UI_STR_BUF_MAX_LENGTH (16384)

    // I2C端口设备文件（屏幕、键盘、UPS共用）
    // #define I2C_DEVFILE "/dev/i2c-1"

    // SPI设备文件
    // #define SPI_DEVFILE "/dev/spidev0.0"

    // 模型目录
    #define MODEL_ROOT_DIR "/home/bd4sur/ai/_model/Nano"

    // 屏幕
    // #define SSD1309
    // #define OLED_I2C_ADDR (0x3c)
    // #define SCREEN_WIDTH  (128)
    // #define SCREEN_HEIGHT (64)

    // 键盘
    // #define KB_I2C_ADDR (0x27)

    // 蜂鸣器
    // #define BUZZER_ENABLED
    // #define BUZZER_GPIO 6

    // IMU
    // #define IMU_ENABLED
    // #define IMU_DEVFILE "/dev/ttyAMA0"

    // UPS
    // #define UPS_ENABLED
    // #define UPS_I2C_ADDR (0x36)

    // ASR和TTS
    // #define ASR_ENABLED
    // #define TTS_ENABLED
    // #define ASR_SERVER_LOG_PATH "/home/bd4sur/ai/_model/FunASR/log.txt"

    // 是否使用pthread实现的matmul？（用于OpenWrt等对OpenMP不友好的场景）
    // #define MATMUL_PTHREAD


// ===============================================================================
// 玲珑：M5Stack Core2 / CoreS3（ESP32 掌机；显示/触屏/音频/IMU/电源均经
// M5Unified 的 *_m5esp.cpp HAL 实现，引脚参数见文首 M5 引脚段）
// ===============================================================================
#elif defined(NANO_PLATFORM_M5CORE2) || defined(NANO_PLATFORM_M5CORES3) \
      || defined(NANO_PLATFORM_M5TAB5) || defined(NANO_PLATFORM_M5COREP4X)

    // 模型目录（ESP32 端本地推理经 nano_min 的 SD 业务路径，见 nano_min_esp32.cpp；
    // 本宏仅供 ui_llm.c 预设模型表编译，设备上不会按此路径打开文件）
    #define MODEL_ROOT_DIR "/home/bd4sur/ai/_model/Nano"

    // M5 各机型统一使用 320x240 逻辑分辨率；Tab5/CoreP4X 由 HAL 映射并居中到物理屏。
    #define SCREEN_WIDTH  (320)
    #define SCREEN_HEIGHT (240)

    // IMU（Core2: MPU6886；CoreS3: BMI270；CoreP4X: LSM6DS3TR-C，经 M5Unified）
    #define IMU_ENABLED

    // UPS（电量/充电状态经 M5.Power，见 hal_power_m5esp.cpp）
    #define UPS_ENABLED


#else

#endif

// 默认 LCD 背光亮度（0~255；业务层全局初值与 display_hal_init 上电默认值共用）。
// 各平台块可用 #define 覆盖本默认值。
// Luckfox-Pico-86-Panel 默认 100%（255，见其 NANO_POD_LUCKFOX 分支）。
#ifndef NANO_DEFAULT_BRIGHTNESS
#define NANO_DEFAULT_BRIGHTNESS (204)
#endif


#ifdef __cplusplus
}
#endif

#endif
