#include "platform.h"
#include "hal_fs.h"
#include "hal_ram.h" // list_files / platform_read_file_to_buffer 内部经 platform_malloc 分配缓冲

#include <Arduino.h>
#include <SPI.h>
#include <SD.h>
#include <string.h>
#if defined(NANO_PLATFORM_M5COREP4X)
#include <M5Unified.h>
#include <utility/M5IOE1_Class.hpp>
#endif

// SD 卡 SPI 引脚宏（SD_SPI_*_PIN）在 platform.h 中按 NANO_PLATFORM_* 定义

// 文件系统调用计数（见 hal_fs.h 的 hal_fs_debug_get_counts）：只做自增。
// 掌机上这个数字直接对应 SD 访问次数（每次都是毫秒级），是列表页性能的硬指标。
static uint32_t s_fs_opens = 0;
static uint32_t s_fs_stats = 0;
static uint32_t s_fs_dirs  = 0;

void hal_fs_debug_get_counts(uint32_t *opens, uint32_t *stats, uint32_t *dirs) {
    if (opens) *opens = s_fs_opens;
    if (stats) *stats = s_fs_stats;
    if (dirs)  *dirs  = s_fs_dirs;
}

int32_t fs_init() {
    // SD Card Initialization
#if defined(NANO_PLATFORM_M5COREP4X)
    // M5 复位不会断开 microSD 的 3V3_L3B，热复位后卡可能停留在异常总线状态。
    // 先将信号线拉低避免断电期间倒灌，再将 L3B 断电 100ms、重新上电并等待稳定。
    auto& ioe = M5.getIOExpander(0);
    const bool power_config_ok =
        ioe.setHighImpedance(m5::M5IOE1_Class::gpio12, false) &&
        ioe.setDirection(m5::M5IOE1_Class::gpio12, true);
    if (!power_config_ok) {
        printf("L3B power config failed\n");
        return -1;
    }
    pinMode(SD_SPI_CS_PIN, OUTPUT);
    pinMode(SD_SPI_MOSI_PIN, OUTPUT);
    pinMode(SD_SPI_SCK_PIN, OUTPUT);
    digitalWrite(SD_SPI_CS_PIN, LOW);
    digitalWrite(SD_SPI_MOSI_PIN, LOW);
    digitalWrite(SD_SPI_SCK_PIN, LOW);
    if (!ioe.digitalWrite(m5::M5IOE1_Class::gpio12, false)) {
        printf("L3B power off failed\n");
        return -1;
    }
    delay(100);
    if (!ioe.digitalWrite(m5::M5IOE1_Class::gpio12, true)) {
        printf("L3B power on failed\n");
        return -1;
    }
    delay(300);
#endif
    SPI.begin(SD_SPI_SCK_PIN, SD_SPI_MISO_PIN, SD_SPI_MOSI_PIN, SD_SPI_CS_PIN);

    if (!SD.begin(SD_SPI_CS_PIN, SPI, SD_SPI_CLOCK_HZ)) {
        printf("Card failed, or not present");
        return -1;
    }

    uint64_t cardSize = SD.cardSize() / (1024 * 1024);
    printf("SD Card Size: %lluMB\n", cardSize);

    // 自检：资源根必须能当目录打开（掌机上 = SD 卷根 "/"）。
    // FatFs 编译为 FF_FS_RPATH=0，**不认 "/." 这类点段**（见 am_native_Fs.c 的 fs_normalize
    // 注释）——把"根目录打不开"尽早打到串口，而不是让上层静默画成"空目录"。
    // 只打日志不返回失败：SD.begin 成功已经说明卡挂上了，这里只是诊断。
    File root = SD.open(PLATFORM_ROOT_PATH);
    if (!root || !root.isDirectory()) {
        printf("SD root not readable: %s\n", PLATFORM_ROOT_PATH);
    }
    else {
        root.close();
    }

    return 0;
}


int32_t platform_read_file_to_buffer(const char *filepath, uint8_t **buffer, size_t *size) {
    if (!SD.exists(filepath)) {
        printf("!SD.exists(filepath)");
        return -1;
    }

    File file = SD.open(filepath, FILE_READ);
    if (!file) {
        printf("!file");
        return -1;
    }

    size_t fileSize = file.size();
    *buffer = (uint8_t *)platform_malloc(fileSize);
    if (*buffer == NULL) {
        printf("*buffer == NULL");
        file.close();
        return -1;
    }

    size_t bytesRead = file.read(*buffer, fileSize);
    file.close();

    if (bytesRead != fileSize) {
        printf("bytesRead != fileSize");
        free(*buffer);
        *buffer = NULL;
        return -1;
    }

    *size = fileSize;
    return 0;
}

int32_t platform_write_buffer_to_file(const char *filepath, const uint8_t *buffer, size_t size) {
    File file = SD.open(filepath, FILE_WRITE); // 不存在则创建，存在则截断
    if (!file) {
        return -1;
    }
    size_t written = file.write(buffer, size);
    file.close();
    return (written == size) ? 0 : -1;
}

int32_t platform_is_directory(const char *path) {
    s_fs_stats++;
    File f = SD.open(path);
    if (!f) {
        return 0;
    }
    int32_t is_dir = f.isDirectory() ? 1 : 0;
    f.close();
    return is_dir;
}

int32_t platform_mkdir(const char *path) {
    if (platform_is_directory(path)) {
        return 0; // 已存在且为目录
    }
    return SD.mkdir(path) ? 0 : -1;
}

// 删除文件或空目录（非空目录由上层 am_native_Fs.c / Scheme 侧先递归清空）
int32_t platform_remove_path(const char *path) {
    if (!path || path[0] == '\0') {
        return -1;
    }
    if (platform_is_directory(path)) {
        return SD.rmdir(path) ? 0 : -1;
    }
    return SD.remove(path) ? 0 : -1;
}

// 重命名 / 移动（SD 同一挂载点内）
int32_t platform_rename_path(const char *old_path, const char *new_path) {
    if (!old_path || !new_path) {
        return -1;
    }
    return SD.rename(old_path, new_path) ? 0 : -1;
}

// 随机访问文件读取（单句柄）
static File s_platform_file;

int32_t platform_file_open(const char *filepath) {
    s_fs_opens++;
    if (s_platform_file) {
        s_platform_file.close();
    }
    s_platform_file = SD.open(filepath, FILE_READ);
    // 只接受**普通文件**（与 hal_fs_linux.c 同口径）：SD.open 对目录也能成功，
    // 放任它下去会让 (Fs.size 目录) 返回 0、与桌面不一致；统一在这里拒绝。
    if (s_platform_file && s_platform_file.isDirectory()) {
        s_platform_file.close();
        return -1;
    }
    return s_platform_file ? 0 : -1;
}

uint32_t platform_file_size(void) {
    return s_platform_file ? s_platform_file.size() : 0;
}

int32_t platform_file_seek(uint32_t offset) {
    return (s_platform_file && s_platform_file.seek(offset)) ? 0 : -1;
}

int32_t platform_file_read(uint8_t *buffer, size_t size) {
    if (!s_platform_file) {
        return -1;
    }
    return (int32_t)s_platform_file.read(buffer, size);
}

void platform_file_close(void) {
    if (s_platform_file) {
        s_platform_file.close();
    }
}

/**
 * 列出目录中的条目（纯 C 接口）
 *
 * @param dir       目录路径（约定为规范路径：无重复 '/'、无 "." 段）
 * @param filenames 文件名字符串指针数组。
 *                  传 NULL 时仅返回数量，不分配内存；
 *                  非 NULL 时按顺序填充文件名（需预先分配 count 个 char*）
 * @param cap       filenames 容量（cap<=0 = 不限制）
 * @return  >=0: 条目数量
 *           -1: 目录打开失败或路径不是目录
 *           -2: 内存分配失败（仅当 filenames!=NULL 时可能返回）
 *           -3: 条目数超过 cap（未写越界，已填项已回滚释放）
 */
int32_t list_files(const char *dir, char **filenames, int32_t cap)
{
    s_fs_dirs++;
    File root = SD.open(dir);
    if (!root || !root.isDirectory()) {
        return -1;
    }

    int32_t count = 0;
    File entry = root.openNextFile();

    while (entry) {
        if (filenames != NULL) {
            if (cap > 0 && count >= cap) { // 容量不足：不写越界，回滚已填充项
                for (int32_t i = 0; i < count; i++) {
                    free(filenames[i]);
                    filenames[i] = NULL;
                }
                entry.close();
                root.close();
                return -3;
            }
            const char *src = entry.name();          // ESP32 返回 const char*
            // 兼容性防御：arduino-esp32 3.x 的 name() 是**基名**，2.x 曾是**完整路径**。
            // 上层一律把返回值当基名拼路径（root + "/" + name），所以这里只取最后一段。
            const char *slash = strrchr(src, '/');
            if (slash != NULL) src = slash + 1;
            size_t len = strlen(src);

            filenames[count] = (char *)platform_malloc(len + 1); // 文件名缓冲分配在PSRAM
            if (filenames[count] == NULL) {
                /* 分配失败：回滚已分配的内存，避免泄漏 */
                for (int32_t i = 0; i < count; i++) {
                    free(filenames[i]);
                    filenames[i] = NULL;
                }
                entry.close();
                root.close();
                return -2;
            }
            memcpy(filenames[count], src, len + 1);  // 含 '\0'
        }
        count++;
        entry.close();          // 必须及时关闭，释放文件句柄
        entry = root.openNextFile();
    }

    root.close();
    return count;
}

// 一次枚举取回「名字 + 是否目录 + 字节数」。
// ESP32 上这是列表页的关键优化：枚举时 `File` 对象已经带着 isDirectory()/size()，
// 不需要再为每一行单独 SD.open()（一次毫秒级），列表加载从 1+2N 次降到 1 次。
int32_t list_entries(const char *dir, hal_fs_entry_t *out, int32_t cap)
{
    s_fs_dirs++;
    File root = SD.open(dir);
    if (!root || !root.isDirectory()) {
        return -1;
    }

    int32_t count = 0;
    File entry = root.openNextFile();

    while (entry) {
        if (out != NULL) {
            if (cap > 0 && count >= cap) { // 容量不足：不写越界，回滚已填项
                for (int32_t i = 0; i < count; i++) {
                    free(out[i].name);
                    out[i].name = NULL;
                    out[i].is_dir = 0;
                    out[i].size = 0;
                }
                entry.close();
                root.close();
                return -3;
            }

            const char *src = entry.name();
            const char *slash = strrchr(src, '/');   // 兼容 core 2.x 的“完整路径”
            if (slash != NULL) src = slash + 1;
            size_t len = strlen(src);

            char *name = (char *)platform_malloc(len + 1);
            if (name == NULL) {
                for (int32_t i = 0; i < count; i++) {
                    free(out[i].name);
                    out[i].name = NULL;
                }
                entry.close();
                root.close();
                return -2;
            }
            memcpy(name, src, len + 1);

            int32_t is_dir = entry.isDirectory() ? 1 : 0;
            out[count].name = name;
            out[count].is_dir = is_dir;
            out[count].size = is_dir ? 0 : (uint32_t)entry.size();
        }
        count++;
        entry.close();          // 必须及时关闭，释放文件句柄
        entry = root.openNextFile();
    }

    root.close();
    return count;
}

// 主函数：将 prompt 和 response 转义、转换、写入 log.jsonl
int32_t write_chat_log(char *filepath, uint64_t timestamp, wchar_t* prompt, wchar_t* response) {
    // Stub
    return 0;
}

// 读取文件内容（UTF-8），并转换为 wchar_t* 字符串
wchar_t* read_file_to_wchar(char* filename) {
    // Stub
    return NULL;
}
