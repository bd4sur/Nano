// hal_fs Linux 实现（PC / 树莓派等普通 Linux 系统）：直接使用宿主原生文件系统。
//
// 路径语义说明：业务路径已统一经 PLATFORM_ROOT_PATH 拼接/规范化（见 platform.h 与
// am_native_Fs.c 的 fs_normalize），本实现将收到的路径按原样传递给宿主文件系统；
// 到达这里的路径约定是**规范路径**（无重复 '/'、无 "." 段、无尾 '/'）。

#include "platform.h"
#include "hal_fs.h"
#include "hal_ram.h" // list_files / platform_read_file_to_buffer 内部经 platform_malloc 分配缓冲

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <locale.h>
#include <dirent.h>
#include <sys/stat.h>

// ---------------------------------------------------------------------------
// 可选「设备语义」模式（只给无头回归台用，运行时环境变量开启，默认关闭）
//
//   NANO_FS_STRICT=1 时，本实现把**含点段的路径**判为失败，模拟 ESP32 的 FatFs：
//   ESP-IDF 把 FF_FS_RPATH 配成 0，"." / ".." 都不是合法路径段（ff.c 的 create_name
//   会把只由点与空格组成的名字剪成空名 → FR_INVALID_NAME）。而 POSIX 老老实实解析
//   "/home/x/."，于是"掌机上根目录打不开"这类 bug 在桌面回归台上**完全看不见**。
//   有这个开关，tools/e2e/native 的路径用例可以在同一台机器上用掌机语义再跑一遍。
//
//   判据与 FatFs 一致：按 '/' 切段，每段去掉尾部空格与点，若剩下为空 → 非法
//   （"."、".."、"..." 非法；"a.txt"、"notes..txt" 合法；重复 '/' 合法）。
// ---------------------------------------------------------------------------
static int fs_strict_mode(void) {
    static int s_strict = -1;
    if (s_strict < 0) {
        const char *v = getenv("NANO_FS_STRICT");
        s_strict = (v && v[0] != '\0' && v[0] != '0') ? 1 : 0;
    }
    return s_strict;
}

static int fs_strict_bad_path(const char *path) {
    const char *p = path;

    if (!fs_strict_mode() || !p) return 0;
    while (*p) {
        while (*p == '/') p++;
        if (!*p) break;
        const char *seg = p;
        while (*p && *p != '/') p++;
        size_t n = (size_t)(p - seg);
        while (n > 0 && (seg[n - 1] == '.' || seg[n - 1] == ' ')) n--;
        if (n == 0) return 1; // 纯点/空格段：FatFs 剪成空名 → 打不开
    }
    return 0;
}

// ---------------------------------------------------------------------------
// 调用计数（见 hal_fs.h 的 hal_fs_debug_get_counts）：只做自增，零分支成本。
//   opens = platform_file_open 次数（逐项 stat 的老写法每行 1~2 次）
//   stats = platform_is_directory 次数
//   dirs  = list_files + list_entries 次数（列表页理想值 = 1）
// ---------------------------------------------------------------------------
static uint32_t s_fs_opens = 0;
static uint32_t s_fs_stats = 0;
static uint32_t s_fs_dirs  = 0;

void hal_fs_debug_get_counts(uint32_t *opens, uint32_t *stats, uint32_t *dirs) {
    if (opens) *opens = s_fs_opens;
    if (stats) *stats = s_fs_stats;
    if (dirs)  *dirs  = s_fs_dirs;
}

// 初始化：资源根不存在就建出来（见下）。宿主原生文件系统本身无需挂载。
int32_t fs_init() {
    // 资源根必须存在：桌面/树莓派上新机器、或 HOME 不同名的用户都可能没有这个目录（
    // 以前这里直接 return 0，于是所有 App 静默拿到空列表/读不到文件）。
    // 逐级 mkdir -p（已存在不算错）；失败不报错——WASM 的 MEMFS 由 loader.js 负责建树，
    // 只读文件系统上也不应因此拒绝启动。
    char buf[256];
    const char *root = PLATFORM_ROOT_PATH;
    size_t len = strlen(root);

    if (len == 0 || len + 1 > sizeof buf) return 0;
    memcpy(buf, root, len + 1);
    for (size_t i = 1; i < len; i++) {
        if (buf[i] == '/') {
            buf[i] = '\0';
            mkdir(buf, 0755);
            buf[i] = '/';
        }
    }
    mkdir(buf, 0755);
    return 0;
}

int32_t platform_read_file_to_buffer(const char *filepath, uint8_t **buffer, size_t *size) {
    if (fs_strict_bad_path(filepath)) return -1;
    FILE *fp = fopen(filepath, "rb");
    if (!fp) {
        return -1;
    }

    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return -1;
    }

    long file_size = ftell(fp);
    if (file_size < 0) {
        fclose(fp);
        return -1;
    }

    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return -1;
    }

    *buffer = (uint8_t *)platform_malloc(file_size);
    if (*buffer == NULL) {
        fclose(fp);
        return -1;
    }

    size_t bytes_read = fread(*buffer, 1, file_size, fp);
    fclose(fp);

    if (bytes_read != (size_t)file_size) {
        free(*buffer);
        *buffer = NULL;
        return -1;
    }

    *size = file_size;
    return 0;
}

// 将缓冲写入文件（不存在则创建，存在则截断）；成功 0，失败 -1
int32_t platform_write_buffer_to_file(const char *filepath, const uint8_t *buffer, size_t size) {
    if (!filepath || (!buffer && size > 0)) return -1;
    if (fs_strict_bad_path(filepath)) return -1;

    FILE *fp = fopen(filepath, "wb");
    if (!fp) return -1;

    size_t written = (size > 0) ? fwrite(buffer, 1, size, fp) : 0;
    fclose(fp);

    return (written == size) ? 0 : -1;
}

// 判断路径是否为目录：1 是；0 否或 stat 失败
int32_t platform_is_directory(const char *path) {
    if (!path) return 0;
    s_fs_stats++;
    if (fs_strict_bad_path(path)) return 0;
    struct stat st;
    if (stat(path, &st) != 0) return 0;
    return S_ISDIR(st.st_mode) ? 1 : 0;
}

int32_t platform_mkdir(const char *path) {
    if (!path || path[0] == '\0') return -1;
    if (fs_strict_bad_path(path)) return -1;
    if (platform_is_directory(path)) {
        return 0; // 已存在且为目录
    }
    return (mkdir(path, 0755) == 0) ? 0 : -1;
}

// POSIX remove() 对文件与**空**目录都适用；非空目录会失败（由上层先递归清空）
int32_t platform_remove_path(const char *path) {
    if (!path || path[0] == '\0') return -1;
    if (fs_strict_bad_path(path)) return -1;
    return (remove(path) == 0) ? 0 : -1;
}

int32_t platform_rename_path(const char *old_path, const char *new_path) {
    if (!old_path || !new_path) return -1;
    if (fs_strict_bad_path(old_path) || fs_strict_bad_path(new_path)) return -1;
    return (rename(old_path, new_path) == 0) ? 0 : -1;
}

// ---------------- 随机访问文件读取（全局单句柄，与 ESP32 SD File 语义一致） ----------------

static FILE *s_platform_file = NULL;

int32_t platform_file_open(const char *filepath) {
    if (!filepath) return -1;
    s_fs_opens++;
    if (fs_strict_bad_path(filepath)) return -1;
    // 只接受**普通文件**：目录能 fopen 成功（Linux 上 fseek/ftell 会给出 LONG_MAX），
    // 于是 (Fs.size 目录) 会返回个几 GB 的假值（而掌机返回 0、文档说 #null）。
    // 在 HAL 里一次拦住，三平台语义才能统一。
    struct stat st;
    if (stat(filepath, &st) != 0 || S_ISDIR(st.st_mode)) return -1;
    platform_file_close(); // 同一时刻仅允许一个打开文件：先关闭旧句柄
    s_platform_file = fopen(filepath, "rb");
    return s_platform_file ? 0 : -1;
}

uint32_t platform_file_size(void) {
    if (!s_platform_file) return 0;
    long cur = ftell(s_platform_file);
    if (fseek(s_platform_file, 0, SEEK_END) != 0) return 0;
    long size = ftell(s_platform_file);
    if (cur >= 0) fseek(s_platform_file, cur, SEEK_SET); // 恢复原读写位置
    return (size > 0) ? (uint32_t)size : 0;
}

int32_t platform_file_seek(uint32_t offset) {
    if (!s_platform_file) return -1;
    return (fseek(s_platform_file, (long)offset, SEEK_SET) == 0) ? 0 : -1;
}

int32_t platform_file_read(uint8_t *buffer, size_t size) {
    if (!s_platform_file || !buffer) return -1;
    return (int32_t)fread(buffer, 1, size, s_platform_file); // 返回实际读取字节数
}

void platform_file_close(void) {
    if (s_platform_file) {
        fclose(s_platform_file);
        s_platform_file = NULL;
    }
}

// 枚举目录下的文件名（不含路径，不含 "." / ".."）。
//   dir       ：目录路径（约定为规范路径）
//   filenames ：为 NULL 时仅返回条目数量；
//               非 NULL 时逐个 platform_malloc 填充文件名（调用方负责 free）。
//   cap       ：filenames 容量（cap<=0 = 不限制）。
// 返回值：>=0 条目数量；-1 目录打开失败；-2 内存分配失败（已填充项回滚释放）；
//         -3 条目数超过 cap（**未写越界**，已填充项回滚释放）。
// qsort 比较器：让目录列举结果按名字排序（原先直接用 readdir 顺序，
// 在 ext4 上受目录哈希影响，同一个 App 列表在不同机器/不同构建之间顺序会变——
// 侧边菜单与 e2e 回归都依赖稳定的顺序）
static int list_files_name_cmp(const void *a, const void *b) {
    const char *const *pa = (const char *const *)a;
    const char *const *pb = (const char *const *)b;
    if (!*pa) return (*pb) ? 1 : 0;
    if (!*pb) return -1;
    return strcmp(*pa, *pb);
}

int32_t list_files(const char *dir, char **filenames, int32_t cap) {
    if (!dir) return -1;
    s_fs_dirs++;
    if (fs_strict_bad_path(dir)) return -1;

    DIR *dp = opendir(dir);
    if (!dp) return -1;

    int32_t count = 0;
    struct dirent *entry;
    while ((entry = readdir(dp)) != NULL) {
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
            continue;
        }
        if (filenames) {
            if (cap > 0 && count >= cap) { // 容量不足：不写越界，回滚已填充项
                for (int32_t i = 0; i < count; i++) {
                    free(filenames[i]);
                    filenames[i] = NULL;
                }
                closedir(dp);
                return -3;
            }
            size_t len = strlen(entry->d_name);
            char *name = (char *)platform_malloc(len + 1);
            if (!name) { // 分配失败：回滚已填充项
                for (int32_t i = 0; i < count; i++) {
                    free(filenames[i]);
                    filenames[i] = NULL;
                }
                closedir(dp);
                return -2;
            }
            memcpy(name, entry->d_name, len + 1);
            filenames[count] = name;
        }
        count++;
    }

    closedir(dp);
    if (filenames && count > 0) qsort(filenames, (size_t)count, sizeof(char *), list_files_name_cmp);
    return count;
}

#define PATH_MAX_LOCAL 512 // 仅本文件内部拼 stat 路径用（超长的条目按普通文件记）

// list_entries 的排序比较器（按名字升序，与 list_files 同口径：让列表顺序与平台无关）
static int list_entries_cmp(const void *a, const void *b) {
    const hal_fs_entry_t *pa = (const hal_fs_entry_t *)a;
    const hal_fs_entry_t *pb = (const hal_fs_entry_t *)b;
    return strcmp(pa->name ? pa->name : "", pb->name ? pb->name : "");
}

// 一次枚举取回「名字 + 是否目录 + 字节数」。
// 每个条目一次 stat（不 fopen）：列表页因此从 1+2N 次文件系统调用降到 1+N 次，
// 且（与 list_files 一样）按容量保护、遇目录变大多返回 -3 让上层扩容重试。
int32_t list_entries(const char *dir, hal_fs_entry_t *out, int32_t cap) {
    if (!dir) return -1;
    s_fs_dirs++;
    if (fs_strict_bad_path(dir)) return -1;

    DIR *dp = opendir(dir);
    if (!dp) return -1;

    int32_t count = 0;
    struct dirent *entry;
    while ((entry = readdir(dp)) != NULL) {
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) continue;

        if (out) {
            if (cap > 0 && count >= cap) { // 容量不足：不写越界，回滚已填项
                for (int32_t i = 0; i < count; i++) {
                    free(out[i].name);
                    out[i].name = NULL;
                    out[i].is_dir = 0;
                    out[i].size = 0;
                }
                closedir(dp);
                return -3;
            }

            size_t len = strlen(entry->d_name);
            char *name = (char *)platform_malloc(len + 1);
            struct stat st;
            char path[PATH_MAX_LOCAL];
            if (!name) {
                for (int32_t i = 0; i < count; i++) {
                    free(out[i].name);
                    out[i].name = NULL;
                }
                closedir(dp);
                return -2;
            }
            memcpy(name, entry->d_name, len + 1);

            out[count].name = name;
            out[count].is_dir = 0;
            out[count].size = 0;
            // 完整路径用于 stat；拼不上就当作普通文件（size 0），不因此整表失败
            int pl = snprintf(path, sizeof path, "%s/%s", dir, entry->d_name);
            if (pl > 0 && pl < (int32_t)sizeof path && stat(path, &st) == 0) {
                if (S_ISDIR(st.st_mode)) out[count].is_dir = 1;
                else out[count].size = (st.st_size > 0) ? (uint32_t)st.st_size : 0;
            }
        }
        count++;
    }

    closedir(dp);
    if (out && count > 0) qsort(out, (size_t)count, sizeof(hal_fs_entry_t), list_entries_cmp);
    return count;
}

// 辅助函数：在 wchar_t 层面对字符串进行 JSON 转义（\n, ", \）
static wchar_t* escape_wchar_string(const wchar_t* wstr) {
    if (!wstr) return NULL;

    size_t len = wcslen(wstr);
    // 最坏情况：每个字符扩展为 2 个宽字符（如 L'\\' → L'\\'L'\\'）
    size_t max_escaped_len = len * 2 + 1;
    wchar_t* escaped = (wchar_t*)calloc(max_escaped_len, sizeof(wchar_t));
    if (!escaped) return NULL;

    wchar_t* out = escaped;
    const wchar_t* p = wstr;

    while (*p) {
        if (*p == L'\n') {
            *out++ = L'\\';
            *out++ = L'n';
        } else if (*p == L'"') {
            *out++ = L'\\';
            *out++ = L'"';
        } else if (*p == L'\\') {
            *out++ = L'\\';
            *out++ = L'\\';
        } else {
            *out++ = *p;
        }
        p++;
    }
    *out = L'\0';
    return escaped;
}

// 将转义后的 wchar_t* 用 wcstombs 转为 char*（依赖当前 locale）
static char* wchar_to_utf8(const wchar_t* wstr) {
    if (!wstr) return NULL;

    size_t len = wcslen(wstr);
    size_t buf_size = len * MB_CUR_MAX + 1;
    char* mbstr = (char*)calloc(buf_size, sizeof(char));
    if (!mbstr) return NULL;

    size_t result = _wcstombs(mbstr, wstr, buf_size);
    if (result == (size_t)-1) {
        free(mbstr);
        return NULL;
    }

    return mbstr;
}

// 将 prompt 和 response 转义、转换、写入 log.jsonl
int32_t write_chat_log(char *filepath, uint64_t timestamp, wchar_t* prompt, wchar_t* response) {

    // 第一步：在 wchar_t 层面转义
    wchar_t* escaped_prompt_w = escape_wchar_string(prompt);
    wchar_t* escaped_response_w = escape_wchar_string(response);

    if (!escaped_prompt_w || !escaped_response_w) {
        free(escaped_prompt_w);
        free(escaped_response_w);
        return -1;
    }

    // 第二步：用 wcstombs 转为 char*（UTF-8）
    char* escaped_prompt = wchar_to_utf8(escaped_prompt_w);
    char* escaped_response = wchar_to_utf8(escaped_response_w);

    free(escaped_prompt_w);
    free(escaped_response_w);

    if (!escaped_prompt || !escaped_response) {
        free(escaped_prompt);
        free(escaped_response);
        return -1;
    }

    // 第三步：写入 JSONL 文件
    FILE* fp = fopen(filepath, "a");
    if (!fp) {
        free(escaped_prompt);
        free(escaped_response);
        return -1;
    }

    fprintf(fp, "{\"timestamp\": %llu, \"prompt\": \"%s\", \"response\": \"%s\"}\n",
            (unsigned long long)timestamp, escaped_prompt, escaped_response);

    fclose(fp);
    free(escaped_prompt);
    free(escaped_response);
    return 0;
}

/**
 * 读取文件内容（UTF-8），并转换为 wchar_t* 字符串
 *
 * @param filename 文件名
 * @return 成功时返回动态分配的 wchar_t*（以 L'\0' 结尾），失败返回 NULL。
 *         调用者需用 free() 释放返回值。
 */
wchar_t* read_file_to_wchar(char* filename) {
    if (!filename) return NULL;

    // 2. 打开文件（当前工作目录）
    FILE* fp = fopen(filename, "rb"); // 用二进制模式避免换行转换
    if (!fp) {
        return NULL;
    }

    // 3. 获取文件大小（可选，用于高效分配）
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    size_t size = ftell(fp);
    if (size < 0) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }

    // 4. 读取全部内容到 char 缓冲区（+1 保证可加 '\0'）
    char* buffer = (char*)calloc(size + 1, sizeof(char));
    if (!buffer) {
        fclose(fp);
        return NULL;
    }

    size_t bytes_read = fread(buffer, 1, size, fp);
    fclose(fp);

    if ((size_t)bytes_read != size) {
        free(buffer);
        return NULL;
    }
    buffer[size] = '\0'; // 确保以 null 结尾（UTF-8 是 null-safe 的）

    // 5. 计算所需 wchar_t 数量
    size_t wlen = size;

    // 6. 分配 wchar_t 缓冲区
    wchar_t* wstr = (wchar_t*)calloc((wlen + 1), sizeof(wchar_t));
    if (!wstr) {
        free(buffer);
        return NULL;
    }

    // 7. 执行实际转换
    (void)_mbstowcs(wstr, buffer, wlen + 1);
    free(buffer);

    return wstr; // 调用者负责 free()
}
