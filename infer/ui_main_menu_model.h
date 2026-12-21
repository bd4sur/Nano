#ifndef __NANO_UI_MAIN_MENU_MODEL_H__
#define __NANO_UI_MAIN_MENU_MODEL_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>
#include <wchar.h>

// ===============================================================================
// 主菜单分组布局模型（纯数据，无图形依赖）
//
// 只保存「顺序 + 引用」：
//   · 顶层顺序 top[]：普通 App 引用（b:<builtin_id>/s:<scheme_id>）或分组 gid；
//   · 分组 groups[]：gid、显示名、成员 App 引用（只允许 b:/s:，不允许 g: —— 禁止嵌套）；
//   · 未在当前设备上出现的引用（休眠引用）原样保留，等 App 重新出现时回到原位置。
//
// 配置文件：PLATFORM_ROOT_DIR "/data/main_menu_layout.txt"（UTF-8 文本，见 .c 注释）。
// 无配置文件 / 文件损坏时返回空模型（顶层与分组均为空 = 走旧的扁平默认顺序）。
// ===============================================================================

#define UI_MENU_GROUP_MAX         (12)
#define UI_MENU_GROUP_MEMBER_MAX  (32)
#define UI_MENU_GROUP_NAME_MAX    (16)   // 码点数（不含 NUL）
#define UI_MENU_GID_MAX           (8)    // "g12" 等
#define UI_MENU_REF_MAX           (64)   // "b:ebook" / "s:album"
#define UI_MENU_TOP_MAX           (160)  // 144 App + 12 分组 + 余量
#define UI_MENU_LAYOUT_FILE_MAX   (65536)

// 顶层条目类型
#define UI_MENU_TOP_APP           (0)
#define UI_MENU_TOP_GROUP         (1)

typedef struct Ui_Menu_Group {
    char    gid[UI_MENU_GID_MAX];                       // "g1"
    wchar_t name[UI_MENU_GROUP_NAME_MAX + 1];           // 显示名
    char    members[UI_MENU_GROUP_MEMBER_MAX][UI_MENU_REF_MAX];
    int32_t member_count;
} Ui_Menu_Group;

typedef struct Ui_Menu_Top_Entry {
    int32_t kind;                       // UI_MENU_TOP_APP / UI_MENU_TOP_GROUP
    char    ref[UI_MENU_REF_MAX];       // APP: App 引用；GROUP: gid（不带 "g:" 前缀）
} Ui_Menu_Top_Entry;

typedef struct Ui_Menu_Layout {
    Ui_Menu_Group     groups[UI_MENU_GROUP_MAX];
    int32_t           group_count;
    int32_t           next_group_num;   // 新建分组递增编号（永不回退）
    Ui_Menu_Top_Entry top[UI_MENU_TOP_MAX];
    int32_t           top_count;
} Ui_Menu_Layout;

// 复位为空模型（top_count=0/group_count=0 即“默认扁平布局”，不代表已持久化）
void ui_menu_layout_init(Ui_Menu_Layout *m);

// 从配置文件加载。返回 0=成功加载到有效布局；-1=文件不存在或无效（模型被置为空）。
int32_t ui_menu_layout_load(Ui_Menu_Layout *m);

// 保存到配置文件（UTF-8 文本；含 WASM 落盘弱钩子）。返回 0 成功，-1 失败。
int32_t ui_menu_layout_save(const Ui_Menu_Layout *m);

// 1 = 空模型（尚无任何显式布局 / 走默认扁平顺序）
int32_t ui_menu_layout_is_default(const Ui_Menu_Layout *m);

// ---- 查询 ----
int32_t ui_menu_layout_find_group(const Ui_Menu_Layout *m, const char *gid);   // -1 不存在
int32_t ui_menu_layout_find_top_group(const Ui_Menu_Layout *m, const char *gid); // -1
int32_t ui_menu_layout_find_top_app(const Ui_Menu_Layout *m, const char *ref);   // -1
int32_t ui_menu_layout_group_of_app(const Ui_Menu_Layout *m, const char *ref);   // -1=未分组
int32_t ui_menu_layout_group_member_index(const Ui_Menu_Layout *m, const char *gid, const char *ref);
int32_t ui_menu_layout_group_name_is_used(const Ui_Menu_Layout *m, const wchar_t *name);

// ---- 修改（失败时不保证完全无副作用，调用方按返回值决定是否 save/rebuild） ----
// 追加一个顶层 App 引用（用于把默认扁平布局物化成显式布局）
int32_t ui_menu_layout_top_add_app(Ui_Menu_Layout *m, const char *ref);

// 长按拖动排序：把顶层条目（moved_kind/moved_ref）移动到 anchor 条目之前；
// anchor_ref == NULL 表示移到顶层末尾。只改内存模型，保存由调用方在松手时统一做。
int32_t ui_menu_layout_move_top_before(Ui_Menu_Layout *m, int32_t moved_kind, const char *moved_ref,
                                       int32_t anchor_kind, const char *anchor_ref);

// 长按拖动排序：把分组成员 ref 移动到 before_ref 之前；before_ref == NULL 表示移到组末。
// 只改内存模型，保存由调用方在松手时统一做。
int32_t ui_menu_layout_move_group_member_before(Ui_Menu_Layout *m, const char *gid,
                                                const char *ref, const char *before_ref);

// 由顶层 App 原地新建分组（用分组替换该 App 的顶层格子），成员只有该 App
int32_t ui_menu_layout_create_group_from_top_app(Ui_Menu_Layout *m, const char *ref, char *out_gid);

// 由某分组内的 App 新建分组（在源分组之后新建顶层分组，App 从源分组移出）
int32_t ui_menu_layout_create_group_from_group_app(Ui_Menu_Layout *m, const char *src_gid,
                                                   const char *ref, char *out_gid);

// 追加成员到分组（不做源移除；调用方用于“添加应用”）
int32_t ui_menu_layout_add_member(Ui_Menu_Layout *m, const char *gid, const char *ref);

// 把 App（当前在顶层或某分组内）移到目标分组末尾；源分组为空时自动解散
int32_t ui_menu_layout_move_app_to_group(Ui_Menu_Layout *m, const char *ref, const char *dst_gid);

// 把 App 从分组移出到顶层（紧跟原分组之后）；分组为空时自动解散
int32_t ui_menu_layout_remove_app_from_group(Ui_Menu_Layout *m, const char *gid, const char *ref);

// 解散分组：成员按组内顺序展开到原分组的顶层位置，然后删除分组
int32_t ui_menu_layout_dissolve_group(Ui_Menu_Layout *m, const char *gid);

// 重命名分组（去首尾空白、限长；空名保持原名）
int32_t ui_menu_layout_rename_group(Ui_Menu_Layout *m, const char *gid, const wchar_t *name);

// 生成默认分组名“分组 N”（N = 最小未使用的正整数）
void ui_menu_layout_default_name(const Ui_Menu_Layout *m, wchar_t *out, int32_t out_cap);

#ifdef __cplusplus
}
#endif

#endif
