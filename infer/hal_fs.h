#ifndef __NANO_HAL_FS_H__
#define __NANO_HAL_FS_H__

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ===============================================================================
// hal_fs：文件系统抽象层（硬件无关接口；ESP32 实现见 hal_fs_m5esp.cpp）
//   SD/文件系统根目录前缀见 platform.h 的 PLATFORM_ROOT_DIR；
//   本层函数仅依赖 hal_ram 的内存分配器，各功能模块可直接包含本头文件使用。
// ===============================================================================

// 初始化文件系统（SD 卡）。返回 0 成功，-1 失败
int32_t fs_init();

// 读取二进制文件到内存缓冲区（缓冲经 platform_malloc 分配于 PSRAM，调用方负责 free）
int32_t platform_read_file_to_buffer(const char *filepath, uint8_t **buffer, size_t *size);

// 将内存缓冲区写入文件（不存在则创建，存在则截断覆盖）。返回0成功，-1失败
int32_t platform_write_buffer_to_file(const char *filepath, const uint8_t *buffer, size_t size);

// 判断路径是否为目录（1-是，0-否或打开失败）
int32_t platform_is_directory(const char *path);

// 创建目录（已存在且为目录则视为成功）。返回0成功，-1失败
int32_t platform_mkdir(const char *path);

// 删除文件或**空**目录（非空目录由调用方先递归清空）。返回0成功，-1失败
// （文件管理器的「删除」与 Scheme 侧 (Fs.remove) 的数据通路）
int32_t platform_remove_path(const char *path);

// 重命名 / 移动（同一文件系统内的文件或目录）。返回0成功，-1失败
// 目标是否允许已存在由上层（am_native_Fs.c）先做检查，本层按平台原语行为执行
int32_t platform_rename_path(const char *old_path, const char *new_path);

// 随机访问文件读取（单句柄：同一时刻仅支持一个打开的文件，供电子书/词典等分块读取使用）
// 注意：platform_file_open 只接受**普通文件**（目录一律返回 -1），因此上层
// (Fs.size 目录) / (Fs.read 目录) 会统一软失败为 #null（三平台一致）。
int32_t  platform_file_open(const char *filepath);    // 0成功，-1失败
uint32_t platform_file_size(void);                    // 当前打开文件的大小（字节）
int32_t  platform_file_seek(uint32_t offset);         // 0成功，-1失败
int32_t  platform_file_read(uint8_t *buffer, size_t size); // 实际读取字节数，-1失败
void     platform_file_close(void);

/**
 * 列出目录中的条目（纯 C 接口，文件名缓冲经 platform_malloc 分配于 PSRAM）
 *
 * @param dir       目录路径（约定为**规范路径**：无重复 '/'、无 "." 段；见 am_native_Fs.c）
 * @param filenames 文件名字符串指针数组。
 *                  传 NULL 时仅返回数量，不分配内存；
 *                  非 NULL 时按顺序填充文件名（每个名字由 platform_malloc 分配，调用方 free）
 * @param cap       filenames 的**容量**（元素个数）。cap<=0 表示不限制（旧行为）。
 *                  这是防“两趟枚举之间目录变大”写越界的硬保护：最多写 cap 个指针。
 * @return  >=0: 条目数量（filenames==NULL 时为精确计数）
 *           -1: 目录打开失败或路径不是目录
 *           -2: 内存分配失败（仅当 filenames!=NULL 时可能返回；已填项已回滚释放）
 *           -3: 条目数超过 cap（**未写越界**，已填项已回滚释放；调用方可扩容重试）
 */
int32_t list_files(const char *dir, char **filenames, int32_t cap);

// 目录条目的“一次取齐”结构（见 list_entries）
typedef struct {
    char    *name;    // 基名（platform_malloc 分配，调用方 free）
    int32_t  is_dir;  // 1 = 目录，0 = 文件
    uint32_t size;    // 文件字节数；目录恒为 0
} hal_fs_entry_t;

/**
 * 一次枚举同时取回「名字 + 是否目录 + 字节数」（filemgr / filepicker 列表的底座）
 *
 * 为什么需要：列表页的每一行本来都要单独 stat 两次（is_dir + size），
 * ESP32 每次 SD open 是**毫秒级**，30 项的目录 = 60 次 open；而枚举时 `File`
 * 对象已经带着 isDirectory()/size()，Linux 侧也只多一次 stat。于是把两件事
 * 合并成一个原语，列表加载从 1+2N 次文件系统调用降到 1+N（ESP32 降到 1）。
 *
 * @param dir  目录路径（规范路径）
 * @param out  条目数组；传 NULL 时仅返回数量（不分配内存）
 * @param cap  out 的容量（元素个数）；cap<=0 表示不限制
 * @return  >=0: 条目数量；-1 打不开；-2 内存分配失败；-3 条目数超过 cap（均会回滚）
 *          名字缓冲经 platform_malloc 分配，调用方负责 free（或交给上层统一释放）。
 */
int32_t list_entries(const char *dir, hal_fs_entry_t *out, int32_t cap);

// ---------------------------------------------------------------------------
// 文件系统调用计数（性能回归用；生产上零成本：两个静态计数器的自增）
//
// 为什么需要：列表页的优化目标是"每个目录一次枚举"，而不是每行一次 open/stat。
// 无头回归台（NANO_FS_COUNTERS=1）会打印 FSOPS，用例据此断言"根目录列表 = 1 次枚举、
// 0 次逐项 stat"；换实现后数字退化会被立刻发现。
// ---------------------------------------------------------------------------
void hal_fs_debug_get_counts(uint32_t *opens, uint32_t *stats, uint32_t *dirs);

// 将对话记录写入日志文件（JSONL格式）
int32_t write_chat_log(char *filepath, uint64_t timestamp, wchar_t* prompt, wchar_t* response);
// 读取文件，并返回新的wchar数组
wchar_t* read_file_to_wchar(char* filename);

#ifdef __cplusplus
}
#endif

#endif
