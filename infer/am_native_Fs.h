#ifndef __AM_NATIVE_FS_H__
#define __AM_NATIVE_FS_H__

#ifdef __cplusplus
extern "C" {
#endif

#include "animac.h"

////////////////////////////////////////////////////////////////////////////
//  Native Library : Fs —— 灵机（Animac）文件系统本地库
//
//  为什么需要本库：
//    此前「灵机应用程序」是**只读世界**——数据要么硬编码在 .scm 里，要么经
//    (import 别名 "app/lib/xxx.scm") 以「数据模块」的形式链接进来（星历/星表
//    就是这么做的）。于是所有需要「上次留下的东西」的 App 全部不可写：高分榜、
//    存档、便签、待办、关卡编辑器、日志……本库把 hal_fs 的读写原语以最小面暴露
//    给 Scheme，让 App 能留下数据（浏览器目标还会把写入同步进 IndexedDB，
//    见下方「持久化」一节）。
//
//  能力刻意收窄（与 hal_net 同一取舍）：只做**文本文件**的整读整写 + 目录枚举 +
//  删除 + 改名/移动；不做随机访问、不做二进制、不做递归删除（递归清空目录树由
//  App 侧组合这些原语完成，见 app/filemgr.scm）。
//
//  路径规则（易错，务必按此书写）：
//    · 所有路径在进 HAL 之前**统一规范化**（折叠重复 '/'、丢弃 "." 段、去尾 '/'）；
//      含 ".." **段**的路径一律拒绝（不允许穿越出资源根；注意是段级判定，
//      文件名里带 ".."（如 "notes..txt"）是合法的）；
//    · 相对路径 = **相对业务资源根**：例如 "data/note.txt" 在桌面/WASM 上落到
//      /home/bd4sur/linglong/data/note.txt，在 ESP32 上落到 SD 卡根下的 /data/note.txt；
//    · 资源根本身写作 "."（桌面/WASM 上是资源目录、ESP32 上是 SD 卷根 "/"）；
//      App 只需要这一种写法，不必（也不应）自己拼平台相关路径。
//    · 以 '/' 开头的路径 = **宿主绝对路径**，原样使用（规范化后）。该写法的含义随平台变化
//      （掌机 = SD 卷根，桌面 = 宿主真根），**只用于 App 间传递**（启动参数约定为绝对路径，
//      由 (Fs.abspath) 生成），业务代码请一律用相对路径。
//
//  实现约定（改这里之前先读 am_native_Fs.c 的 fs_normalize 注释）：
//    ESP32 的 FatFs 编译为 FF_FS_RPATH = 0，"." / ".." **不是**合法路径段，
//    所以绝不能让 "<根>/."、"dir/." 这类路径落到 hal_fs——设备上会直接打不开。
//
//  Scheme 接口（全部值型，压 1 值 + step 1 次；失败按软失败约定返回 #null / #f）：
//
//    (Fs.exists path)      : Boolean          —— 文件或目录是否存在
//    (Fs.is_dir path)      : Boolean          —— 是否目录
//    (Fs.size path)        : Number | #null   —— 文件字节数（不存在/是目录 → #null）
//                                                 能装进 VM 立即数整数时返回 int（32 位宿主
//                                                 上限约 64MB）；更大的文件返回 float，
//                                                 以免按 27 位回绕成几十 MB
//    (Fs.list dir)         : List | #null     —— 目录条目名（不含路径，按名字升序）；
//                                                目录打不开 → #null
//    (Fs.entries dir)      : List | #null     —— 目录条目 = `((名字 是否目录 字节数) …)`，
//                                                一次枚举取齐（名字是基名；是否目录为 1/0；
//                                                目录的字节数恒 0）。列表页用它可省掉每行
//                                                两次 stat —— 掌机上那是每屏 ~2N 次 SD open
//                                                （毫秒级），见 hal_fs.h 的 list_entries。
//                                                目录打不开 → #null
//    (Fs.mkdir path)       : Boolean          —— 创建目录（已存在视为成功）
//    (Fs.read path)        : String | #null   —— 整文件读入并按 UTF-8 解码为字符串；
//                                                不存在 / 读失败 / 超过
//                                                AM_NATIVE_FS_READ_MAX → #null
//    (Fs.read_range path offset maxbytes) : (String Number) | #null
//                                              —— **分段读取**（大文件流式处理的底座）：
//                                                 offset 为字节偏移；返回 (文本 下一偏移)
//                                                 （下一偏移 = offset + 实际消费字节数）；
//                                                 offset 越界返回空串（=EOF）；不切断
//                                                 UTF-8 码点；maxbytes 钳到
//                                                 AM_NATIVE_FS_RANGE_MAX。用法见
//                                                 app/lib/md_stream.scm（Markdown 大文件）。
//    (Fs.write path text)  : Boolean          —— 整文件写入（覆盖；自动创建父目录）
//    (Fs.append path text) : Boolean          —— 追加写入（文件不存在等价于写入）
//    (Fs.remove path)      : Boolean          —— 删除**文件**或**空目录**（非空目录返回 #f；
//                                                由 App 先递归清空，见 app/filemgr.scm）；
//                                                拒绍删除业务资源根本身
//    (Fs.rename old new)   : Boolean          —— 重命名 / 移动（文件或目录，同一资源根内）；
//                                                目标已存在时**拒绍**（不静默覆盖）
//    (Fs.abspath path)     : String | #null   —— 相对资源根的路径 → **宿主绝对路径**
//                                                （已是 '/' 开头则原样返回；输出恒为规范路径，
//                                                故 (Fs.abspath ".") == 资源根本身，
//                                                ESP32 上就是 "/"）。
//                                                用途：把路径交给**别的 App**（App.launch 的
//                                                启动参数约定为绝对路径，见 am_native_App.h）；
//                                                非法/超长路径 → #null。
//
//  读入上限：AM_NATIVE_FS_READ_MAX（128 KB）。超限返回 #null 而不是截断——
//  截断会让 App 在不知情的情况下损坏数据；App 可先用 (Fs.size path) 判断。
//
//  持久化（WASM 目标）：Emscripten 的 MEMFS 是内存文件系统，刷新页面即丢失。
//  因此写入成功后本库会调用一个**可选弱钩子** am_native_fs_on_write()；WASM 目标
//  由 hal_fs_persist_wasm.c 提供实现，把文件同步进浏览器 IndexedDB（nano-store），
//  下次启动由 loader.js 以「本机来源」挂载（与用户上传的资源同一通路）。
//  删除/改名同样有**可选弱钩子** am_native_fs_on_remove()：删除成功后删对应键；
//  改名（含目录树改名）成功后新路径重新 put、旧路径的键删掉——否则刷新页面后
//  「已删除的文件」会从 IndexedDB 重新活过来。（目录树改名逐文件搬运，因此大树
//  改名在浏览器里会慢一些，属预期。）
//  未提供钩子的平台（桌面/掌机）不产生任何额外动作。
//
//  与宿主 GUI 的关系：hal_fs 的随机访问 API 是**全局单句柄**（ebook/dict 用），
//  本库的 exists/size/read 会在内部短暂 open/close 该句柄。灵机 App 运行期间宿主
//  GUI 不读文件（单前台 App 模型），故安全；若将来出现并发读，需给 hal_fs 换
//  成多句柄。
//
//  Scheme 侧用法：源码中声明 (native Fs) 后以 Fs.函数名 调用。
////////////////////////////////////////////////////////////////////////////

// 单次读入的字节上限（超出返回 #null，见上）
#define AM_NATIVE_FS_READ_MAX (128u * 1024u)

// Fs.read_range 单次返回的字节上限（超过则钳到本值；一次调用的堆开销因此有界）
#define AM_NATIVE_FS_RANGE_MAX (64u * 1024u)

// 由本文件定义
extern const am_native_lib_entry_t am_native_Fs_lib;

// (Fs.exists path:String) : Boolean
int32_t am_native_Fs_exists(am_runtime_t *rt, am_process_t *proc);

// (Fs.is_dir path:String) : Boolean
int32_t am_native_Fs_is_dir(am_runtime_t *rt, am_process_t *proc);

// (Fs.size path:String) : Number | #null
int32_t am_native_Fs_size(am_runtime_t *rt, am_process_t *proc);

// (Fs.list dir:String) : List | #null
int32_t am_native_Fs_list(am_runtime_t *rt, am_process_t *proc);

// (Fs.entries dir:String) : List | #null —— ((名字 是否目录 字节数) …)
int32_t am_native_Fs_entries(am_runtime_t *rt, am_process_t *proc);

// (Fs.mkdir path:String) : Boolean
int32_t am_native_Fs_mkdir(am_runtime_t *rt, am_process_t *proc);

// (Fs.read path:String) : String | #null
int32_t am_native_Fs_read(am_runtime_t *rt, am_process_t *proc);

// (Fs.read_range path:String offset:Number maxbytes:Number) : (String Number) | #null
int32_t am_native_Fs_read_range(am_runtime_t *rt, am_process_t *proc);

// (Fs.write path:String text:String) : Boolean
int32_t am_native_Fs_write(am_runtime_t *rt, am_process_t *proc);

// (Fs.append path:String text:String) : Boolean
int32_t am_native_Fs_append(am_runtime_t *rt, am_process_t *proc);

// ---------------------------------------------------------------------------
// 供其它本地库复用的路径解析（Gfx 的图片接口需要与 Fs 完全一致的路径规则）
// ---------------------------------------------------------------------------

// 把 Scheme 路径字符串解析为 HAL 路径（规则见本文件头注释：相对业务资源根、
// 以 '/' 开头视为绝对路径、拒绝含 ".." 段的路径）。
// 输出**恒为规范路径**（无重复 '/'、无 "." 段、无尾 '/'）：它是唯一允许进 hal_fs 的形态。
// 返回 true 成功；false 表示路径非法（空/超长/含 ".." 段）。out 需 >= 256 字节。
bool am_native_fs_resolve(am_wstring_t *ws, char *out);

// (Fs.remove path:String) : Boolean —— 删除文件或空目录
int32_t am_native_Fs_remove(am_runtime_t *rt, am_process_t *proc);

// (Fs.rename old:String new:String) : Boolean —— 重命名/移动（目标已存在则 #f）
int32_t am_native_Fs_rename(am_runtime_t *rt, am_process_t *proc);

// (Fs.abspath path:String) : String | #null —— 资源根相对路径 → 宿主绝对路径
//   （已在根外的绝对路径原样返回；输出恒为规范路径；非法/超长 → #null）
int32_t am_native_Fs_abspath(am_runtime_t *rt, am_process_t *proc);

#ifdef __cplusplus
}
#endif

#endif