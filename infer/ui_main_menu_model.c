// ui_main_menu_model.c —— 主菜单分组布局模型（纯数据 / 持久化 / 变更操作）
//
// 配置文件：PLATFORM_ROOT_DIR "/data/main_menu_layout.txt"（UTF-8 文本）
//   v1
//   N 3                       // 下一个分组编号（保证 gid 永不复用）
//   G g1 阅读
//   M g1 b:ebook
//   M g1 s:album
//   T g:g1                    // 顶层：分组
//   T s:linglong              // 顶层：普通 App（b:<builtin_id> / s:<scheme_id>）
//
// 语义：
//   · 成员行 M 只允许 App 引用（b:/s:），加载时拒绝 g: —— 从模型层杜绝分组嵌套；
//   · 配置里引用的 App 当前不存在时原样保留（休眠引用），App 热插拔回来后自动回原处；
//   · 配置里没出现的新 App 由上层归并时追加到顶层末尾（本模型不关心存活状态）；
//   · 没有配置文件 / 文件损坏 → 空模型（顶层与分组均为空 = 旧的扁平默认顺序）。

#include "ui_main_menu_model.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "am_host.h"
#include "hal_fs.h"
#include "platform.h"

#define MENU_LAYOUT_FILE     PLATFORM_ROOT_DIR "/data/main_menu_layout.txt"
#define MENU_LAYOUT_TMP_FILE PLATFORM_ROOT_DIR "/data/main_menu_layout.tmp"

// WASM：MEMFS 落盘弱钩子（其他平台不链接则跳过）
extern void am_native_fs_on_write(const char *path, const uint8_t *data, size_t size)
    __attribute__((weak));

// -------------------------------------------------------------------------------
// 基础工具
// -------------------------------------------------------------------------------
void ui_menu_layout_init(Ui_Menu_Layout *m) {
    if (m == NULL) return;
    memset(m, 0, sizeof(*m));
    m->next_group_num = 1;
}

int32_t ui_menu_layout_is_default(const Ui_Menu_Layout *m) {
    return (m == NULL || (m->top_count == 0 && m->group_count == 0)) ? 1 : 0;
}

int32_t ui_menu_layout_find_group(const Ui_Menu_Layout *m, const char *gid) {
    if (m == NULL || gid == NULL) return -1;
    for (int32_t i = 0; i < m->group_count; i++) {
        if (strcmp(m->groups[i].gid, gid) == 0) return i;
    }
    return -1;
}

int32_t ui_menu_layout_find_top_group(const Ui_Menu_Layout *m, const char *gid) {
    if (m == NULL || gid == NULL) return -1;
    for (int32_t i = 0; i < m->top_count; i++) {
        if (m->top[i].kind == UI_MENU_TOP_GROUP && strcmp(m->top[i].ref, gid) == 0) return i;
    }
    return -1;
}

int32_t ui_menu_layout_find_top_app(const Ui_Menu_Layout *m, const char *ref) {
    if (m == NULL || ref == NULL) return -1;
    for (int32_t i = 0; i < m->top_count; i++) {
        if (m->top[i].kind == UI_MENU_TOP_APP && strcmp(m->top[i].ref, ref) == 0) return i;
    }
    return -1;
}

int32_t ui_menu_layout_group_member_index(const Ui_Menu_Layout *m, const char *gid, const char *ref) {
    int32_t gi = ui_menu_layout_find_group(m, gid);
    if (gi < 0 || ref == NULL) return -1;
    for (int32_t i = 0; i < m->groups[gi].member_count; i++) {
        if (strcmp(m->groups[gi].members[i], ref) == 0) return i;
    }
    return -1;
}

int32_t ui_menu_layout_group_of_app(const Ui_Menu_Layout *m, const char *ref) {
    if (m == NULL || ref == NULL) return -1;
    for (int32_t gi = 0; gi < m->group_count; gi++) {
        for (int32_t i = 0; i < m->groups[gi].member_count; i++) {
            if (strcmp(m->groups[gi].members[i], ref) == 0) return gi;
        }
    }
    return -1;
}

int32_t ui_menu_layout_group_name_is_used(const Ui_Menu_Layout *m, const wchar_t *name) {
    if (m == NULL || name == NULL) return 0;
    for (int32_t i = 0; i < m->group_count; i++) {
        if (wcscmp(m->groups[i].name, name) == 0) return 1;
    }
    return 0;
}

void ui_menu_layout_default_name(const Ui_Menu_Layout *m, wchar_t *out, int32_t out_cap) {
    if (out == NULL || out_cap <= 0) return;
    out[0] = L'\0';
    for (int32_t n = 1; n < 1000; n++) {
        wchar_t tmp[UI_MENU_GROUP_NAME_MAX + 8];
        swprintf(tmp, sizeof(tmp) / sizeof(tmp[0]), L"分组 %d", (int)n);
        if (!ui_menu_layout_group_name_is_used(m, tmp)) {
            wcsncpy(out, tmp, (size_t)out_cap - 1);
            out[out_cap - 1] = L'\0';
            return;
        }
    }
    wcsncpy(out, L"分组", (size_t)out_cap - 1);
    out[out_cap - 1] = L'\0';
}

// 校验 App 引用：仅允许 b:<id> / s:<id>（拒绝 g:，防止嵌套）
static int32_t menu_ref_is_app(const char *ref) {
    if (ref == NULL) return 0;
    size_t n = strlen(ref);
    if (n < 3 || n >= UI_MENU_REF_MAX) return 0;
    if (!((ref[0] == 'b' || ref[0] == 's') && ref[1] == ':')) return 0;
    for (size_t i = 2; i < n; i++) {
        unsigned char c = (unsigned char)ref[i];
        if (c <= 0x20 || c == 0x7F || c == '%' || c == '/') return 0;
    }
    return 1;
}

static int32_t menu_gid_valid(const char *gid) {
    if (gid == NULL) return 0;
    size_t n = strlen(gid);
    if (n < 1 || n >= UI_MENU_GID_MAX) return 0;
    for (size_t i = 0; i < n; i++) {
        char c = gid[i];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '_')) return 0;
    }
    return 1;
}

// 从 "g12" 中取数字（取不到返回 0）
static int32_t menu_gid_num(const char *gid) {
    if (gid == NULL || gid[0] != 'g') return 0;
    int32_t n = 0;
    int any = 0;
    for (const char *p = gid + 1; *p; p++) {
        if (*p < '0' || *p > '9') return 0;
        n = n * 10 + (*p - '0');
        any = 1;
        if (n > 1000000) return 0;
    }
    return any ? n : 0;
}

// -------------------------------------------------------------------------------
// 名称转义 / 还原（UTF-8 字节流；仅转义 % 与控制字符，中文保持可读）
// -------------------------------------------------------------------------------
static int32_t menu_escape_utf8(const char *in, char *out, size_t cap) {
    size_t o = 0;
    if (in == NULL || out == NULL || cap == 0) return -1;
    for (const unsigned char *p = (const unsigned char *)in; *p; p++) {
        unsigned char c = *p;
        if (c < 0x20 || c == 0x7F || c == '%') {
            if (o + 3 >= cap) { out[0] = '\0'; return -1; }
            static const char hex[] = "0123456789ABCDEF";
            out[o++] = '%';
            out[o++] = hex[(c >> 4) & 0xF];
            out[o++] = hex[c & 0xF];
        }
        else {
            if (o + 1 >= cap) { out[0] = '\0'; return -1; }
            out[o++] = (char)c;
        }
    }
    out[o] = '\0';
    return 0;
}

static int32_t menu_hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int32_t menu_unescape_utf8(const char *in, char *out, size_t cap) {
    size_t o = 0;
    if (in == NULL || out == NULL || cap == 0) return -1;
    for (const char *p = in; *p; ) {
        unsigned char c = (unsigned char)*p;
        if (c == '%') {
            int32_t h1 = menu_hex_val(p[1]);
            int32_t h2 = (p[1] != '\0') ? menu_hex_val(p[2]) : -1;
            if (h1 < 0 || h2 < 0) { out[0] = '\0'; return -1; }
            if (o + 1 >= cap) { out[0] = '\0'; return -1; }
            out[o++] = (char)((h1 << 4) | h2);
            p += 3;
        }
        else {
            if (o + 1 >= cap) { out[0] = '\0'; return -1; }
            out[o++] = (char)c;
            p++;
        }
    }
    out[o] = '\0';
    return 0;
}

// UTF-8 字节流 → wchar（限长），并去首尾空白/控制字符
static void menu_name_from_utf8(const char *utf8, wchar_t *out, int32_t out_cap) {
    wchar_t tmp[128];
    wchar_t clean[UI_MENU_GROUP_NAME_MAX + 1];
    int32_t cn = 0;
    if (out == NULL || out_cap <= 0) return;
    out[0] = L'\0';
    if (utf8 == NULL) return;
    size_t len = strlen(utf8);
    if (len > sizeof(tmp) / sizeof(tmp[0]) - 2) len = sizeof(tmp) / sizeof(tmp[0]) - 2;
    am_mbstowcs(tmp, utf8, (uint32_t)len);
    // 去控制字符（保留正常空格，末尾统一 trim）
    for (int32_t i = 0; tmp[i] != L'\0'; i++) {
        wchar_t c = tmp[i];
        if (c < 0x20 || c == 0x7F) continue;
        if (cn < UI_MENU_GROUP_NAME_MAX) clean[cn++] = c;
    }
    clean[cn] = L'\0';
    while (cn > 0 && (clean[cn - 1] == L' ' || clean[cn - 1] == L'\t')) cn--;
    clean[cn] = L'\0';
    int32_t start = 0;
    while (clean[start] == L' ' || clean[start] == L'\t') start++;
    wcsncpy(out, clean + start, (size_t)out_cap - 1);
    out[out_cap - 1] = L'\0';
}

// -------------------------------------------------------------------------------
// 数组操作（顶层 / 分组）
// -------------------------------------------------------------------------------
static int32_t menu_top_remove_at(Ui_Menu_Layout *m, int32_t index) {
    if (m == NULL || index < 0 || index >= m->top_count) return -1;
    for (int32_t i = index; i + 1 < m->top_count; i++) m->top[i] = m->top[i + 1];
    m->top_count--;
    return 0;
}

static int32_t menu_top_insert_at(Ui_Menu_Layout *m, int32_t index, int32_t kind, const char *ref) {
    if (m == NULL || ref == NULL || m->top_count >= UI_MENU_TOP_MAX) return -1;
    if (index < 0) index = 0;
    if (index > m->top_count) index = m->top_count;
    for (int32_t i = m->top_count; i > index; i--) m->top[i] = m->top[i - 1];
    m->top[index].kind = kind;
    strncpy(m->top[index].ref, ref, sizeof(m->top[index].ref) - 1);
    m->top[index].ref[sizeof(m->top[index].ref) - 1] = '\0';
    m->top_count++;
    return 0;
}

// 生成新 gid（保证不与现有分组冲突；next_group_num 只增不减）
static void menu_make_gid(Ui_Menu_Layout *m, char *out_gid) {
    if (m->next_group_num < 1) m->next_group_num = 1;
    for (;;) {
        snprintf(out_gid, UI_MENU_GID_MAX, "g%d", (int)m->next_group_num);
        m->next_group_num++;
        if (ui_menu_layout_find_group(m, out_gid) < 0) break;
    }
}

// 新建分组记录（不插入 top）
static int32_t menu_group_new_record(Ui_Menu_Layout *m, const wchar_t *name, char *out_gid) {
    if (m == NULL || m->group_count >= UI_MENU_GROUP_MAX) return -1;
    int32_t gi = m->group_count++;
    Ui_Menu_Group *g = &m->groups[gi];
    memset(g, 0, sizeof(*g));
    char gid[UI_MENU_GID_MAX];
    menu_make_gid(m, gid);          // 先写到临时缓冲：避免 find_group 命中正在创建的空记录后死循环
    strncpy(g->gid, gid, UI_MENU_GID_MAX - 1);
    g->gid[UI_MENU_GID_MAX - 1] = '\0';
    if (name != NULL && name[0] != L'\0') {
        wcsncpy(g->name, name, UI_MENU_GROUP_NAME_MAX);
        g->name[UI_MENU_GROUP_NAME_MAX] = L'\0';
    }
    else {
        ui_menu_layout_default_name(m, g->name, UI_MENU_GROUP_NAME_MAX + 1);
    }
    if (out_gid != NULL) {
        strncpy(out_gid, g->gid, UI_MENU_GID_MAX - 1);
        out_gid[UI_MENU_GID_MAX - 1] = '\0';
    }
    return gi;
}

static int32_t menu_group_append_member(Ui_Menu_Group *g, const char *ref) {
    if (g == NULL || ref == NULL || !menu_ref_is_app(ref)) return -1;
    if (g->member_count >= UI_MENU_GROUP_MEMBER_MAX) return -1;
    for (int32_t i = 0; i < g->member_count; i++) {
        if (strcmp(g->members[i], ref) == 0) return -1;
    }
    strncpy(g->members[g->member_count], ref, UI_MENU_REF_MAX - 1);
    g->members[g->member_count][UI_MENU_REF_MAX - 1] = '\0';
    g->member_count++;
    return 0;
}

static int32_t menu_group_remove_member_at(Ui_Menu_Group *g, int32_t idx) {
    if (g == NULL || idx < 0 || idx >= g->member_count) return -1;
    for (int32_t i = idx; i + 1 < g->member_count; i++) {
        memcpy(g->members[i], g->members[i + 1], UI_MENU_REF_MAX);
    }
    g->member_count--;
    return 0;
}

// -------------------------------------------------------------------------------
// 查询 + 变更 API
// -------------------------------------------------------------------------------
int32_t ui_menu_layout_top_add_app(Ui_Menu_Layout *m, const char *ref) {
    if (m == NULL || !menu_ref_is_app(ref)) return -1;
    if (ui_menu_layout_find_top_app(m, ref) >= 0) return 0;
    return menu_top_insert_at(m, m->top_count, UI_MENU_TOP_APP, ref);
}

static int32_t menu_top_find_entry(const Ui_Menu_Layout *m, int32_t kind, const char *ref) {
    if (m == NULL || ref == NULL) return -1;
    for (int32_t i = 0; i < m->top_count; i++) {
        if (m->top[i].kind == kind && strcmp(m->top[i].ref, ref) == 0) return i;
    }
    return -1;
}

int32_t ui_menu_layout_move_top_before(Ui_Menu_Layout *m, int32_t moved_kind, const char *moved_ref,
                                       int32_t anchor_kind, const char *anchor_ref) {
    if (m == NULL || moved_ref == NULL) return -1;
    int32_t mi = menu_top_find_entry(m, moved_kind, moved_ref);
    if (mi < 0) return -1;
    int32_t ti;
    if (anchor_ref == NULL) {
        ti = m->top_count - 1; // 删除自身后的末尾插入下标
    }
    else {
        int32_t ai = menu_top_find_entry(m, anchor_kind, anchor_ref);
        if (ai < 0) return -1;
        if (ai == mi) return 0;
        ti = (ai > mi) ? (ai - 1) : ai;
    }
    if (ti < 0) ti = 0;
    if (ti >= m->top_count) ti = m->top_count - 1;
    if (ti == mi) return 0;
    Ui_Menu_Top_Entry tmp = m->top[mi];
    if (mi < ti) {
        for (int32_t i = mi; i < ti; i++) m->top[i] = m->top[i + 1];
    }
    else {
        for (int32_t i = mi; i > ti; i--) m->top[i] = m->top[i - 1];
    }
    m->top[ti] = tmp;
    return 0;
}

int32_t ui_menu_layout_move_group_member_before(Ui_Menu_Layout *m, const char *gid,
                                                const char *ref, const char *before_ref) {
    int32_t gi = ui_menu_layout_find_group(m, gid);
    if (gi < 0 || ref == NULL) return -1;
    Ui_Menu_Group *g = &m->groups[gi];
    int32_t mi = -1;
    for (int32_t i = 0; i < g->member_count; i++) {
        if (strcmp(g->members[i], ref) == 0) { mi = i; break; }
    }
    if (mi < 0) return -1;
    int32_t ti;
    if (before_ref == NULL) {
        ti = g->member_count - 1;
    }
    else {
        int32_t bi = -1;
        for (int32_t i = 0; i < g->member_count; i++) {
            if (strcmp(g->members[i], before_ref) == 0) { bi = i; break; }
        }
        if (bi < 0) return -1;
        if (bi == mi) return 0;
        ti = (bi > mi) ? (bi - 1) : bi;
    }
    if (ti < 0) ti = 0;
    if (ti >= g->member_count) ti = g->member_count - 1;
    if (ti == mi) return 0;
    char tmp[UI_MENU_REF_MAX];
    memcpy(tmp, g->members[mi], sizeof(tmp));
    if (mi < ti) {
        for (int32_t i = mi; i < ti; i++) memcpy(g->members[i], g->members[i + 1], UI_MENU_REF_MAX);
    }
    else {
        for (int32_t i = mi; i > ti; i--) memcpy(g->members[i], g->members[i - 1], UI_MENU_REF_MAX);
    }
    memcpy(g->members[ti], tmp, sizeof(tmp));
    return 0;
}

int32_t ui_menu_layout_create_group_from_top_app(Ui_Menu_Layout *m, const char *ref, char *out_gid) {
    if (m == NULL || !menu_ref_is_app(ref)) return -1;
    int32_t ti = ui_menu_layout_find_top_app(m, ref);
    if (ti < 0 || m->group_count >= UI_MENU_GROUP_MAX) return -1;
    int32_t gi = menu_group_new_record(m, NULL, out_gid);
    if (gi < 0) return -1;
    menu_group_append_member(&m->groups[gi], ref);
    m->top[ti].kind = UI_MENU_TOP_GROUP;
    strncpy(m->top[ti].ref, m->groups[gi].gid, sizeof(m->top[ti].ref) - 1);
    m->top[ti].ref[sizeof(m->top[ti].ref) - 1] = '\0';
    return 0;
}

int32_t ui_menu_layout_create_group_from_group_app(Ui_Menu_Layout *m, const char *src_gid,
                                                   const char *ref, char *out_gid) {
    if (m == NULL || src_gid == NULL || !menu_ref_is_app(ref)) return -1;
    int32_t sgi = ui_menu_layout_find_group(m, src_gid);
    if (sgi < 0) return -1;
    int32_t mi = ui_menu_layout_group_member_index(m, src_gid, ref);
    if (mi < 0) return -1;
    int32_t src_top = ui_menu_layout_find_top_group(m, src_gid);
    if (src_top < 0) return -1;
    int32_t will_remove_src = (m->groups[sgi].member_count == 1) ? 1 : 0;
    if (m->group_count - will_remove_src >= UI_MENU_GROUP_MAX) return -1;
    if (!will_remove_src && m->top_count + 1 > UI_MENU_TOP_MAX) return -1;

    // 先新建分组记录（追加到 groups 末尾，不影响 src 索引）
    char new_gid[UI_MENU_GID_MAX];
    int32_t ngi = menu_group_new_record(m, NULL, new_gid);
    if (ngi < 0) return -1;
    menu_group_append_member(&m->groups[ngi], ref);

    // 从源分组成员移除
    menu_group_remove_member_at(&m->groups[sgi], mi);
    int32_t src_removed = 0;
    if (m->groups[sgi].member_count == 0) {
        // 源分组空 → 删除记录与顶层引用；新分组插在原位置
        // 删除 src 记录（ngi 在 src 之后，删除后 ngi 前移 1）
        for (int32_t i = sgi; i + 1 < m->group_count; i++) m->groups[i] = m->groups[i + 1];
        m->group_count--;
        ngi--;
        menu_top_remove_at(m, src_top);
        src_removed = 1;
    }
    int32_t insert_at = src_top + (src_removed ? 0 : 1);
    if (menu_top_insert_at(m, insert_at, UI_MENU_TOP_GROUP, m->groups[ngi].gid) != 0) {
        // 顶层已满（前面已检查，理论不可达）：回滚新分组
        for (int32_t i = ngi; i + 1 < m->group_count; i++) m->groups[i] = m->groups[i + 1];
        m->group_count--;
        return -1;
    }
    if (out_gid != NULL) {
        strncpy(out_gid, m->groups[ngi].gid, UI_MENU_GID_MAX - 1);
        out_gid[UI_MENU_GID_MAX - 1] = '\0';
    }
    return 0;
}

int32_t ui_menu_layout_add_member(Ui_Menu_Layout *m, const char *gid, const char *ref) {
    int32_t gi = ui_menu_layout_find_group(m, gid);
    if (gi < 0 || !menu_ref_is_app(ref)) return -1;
    if (m->groups[gi].member_count >= UI_MENU_GROUP_MEMBER_MAX) return -1;
    if (ui_menu_layout_group_of_app(m, ref) >= 0) return -1;
    if (menu_top_remove_at(m, ui_menu_layout_find_top_app(m, ref)) < 0) {
        // 允许休眠引用直接加入（不在顶层也允许，保持配置兼容）
    }
    return menu_group_append_member(&m->groups[gi], ref);
}

// 把 App 从原位置移除（顶层或源分组）；源分组为空时自动解散。返回 0 成功。
static int32_t menu_app_detach(Ui_Menu_Layout *m, const char *ref) {
    int32_t src_gi = ui_menu_layout_group_of_app(m, ref);
    if (src_gi >= 0) {
        int32_t mi = ui_menu_layout_group_member_index(m, m->groups[src_gi].gid, ref);
        if (mi < 0) return -1;
        menu_group_remove_member_at(&m->groups[src_gi], mi);
        if (m->groups[src_gi].member_count == 0) {
            char gid[UI_MENU_GID_MAX];
            strncpy(gid, m->groups[src_gi].gid, sizeof(gid) - 1);
            gid[sizeof(gid) - 1] = '\0';
            int32_t ti = ui_menu_layout_find_top_group(m, gid);
            if (ti >= 0) menu_top_remove_at(m, ti);
            for (int32_t i = src_gi; i + 1 < m->group_count; i++) m->groups[i] = m->groups[i + 1];
            m->group_count--;
        }
        return 0;
    }
    int32_t ti = ui_menu_layout_find_top_app(m, ref);
    if (ti >= 0) {
        menu_top_remove_at(m, ti);
        return 0;
    }
    return -1;
}

int32_t ui_menu_layout_move_app_to_group(Ui_Menu_Layout *m, const char *ref, const char *dst_gid) {
    if (m == NULL || !menu_ref_is_app(ref) || dst_gid == NULL) return -1;
    int32_t dgi = ui_menu_layout_find_group(m, dst_gid);
    if (dgi < 0) return -1;
    int32_t sgi = ui_menu_layout_group_of_app(m, ref);
    if (sgi >= 0 && strcmp(m->groups[sgi].gid, dst_gid) == 0) return 0; // 已在目标组
    if (m->groups[dgi].member_count >= UI_MENU_GROUP_MEMBER_MAX) return -1;
    if (menu_app_detach(m, ref) != 0) return -1;
    dgi = ui_menu_layout_find_group(m, dst_gid); // detach 可能删除源分组导致下标变化
    if (dgi < 0) return -1;
    return menu_group_append_member(&m->groups[dgi], ref);
}

int32_t ui_menu_layout_remove_app_from_group(Ui_Menu_Layout *m, const char *gid, const char *ref) {
    if (m == NULL || gid == NULL || !menu_ref_is_app(ref)) return -1;
    int32_t gi = ui_menu_layout_find_group(m, gid);
    if (gi < 0) return -1;
    int32_t mi = ui_menu_layout_group_member_index(m, gid, ref);
    if (mi < 0) return -1;
    int32_t top_i = ui_menu_layout_find_top_group(m, gid);
    if (top_i < 0) return -1;
    if (m->groups[gi].member_count > 1 && m->top_count + 1 > UI_MENU_TOP_MAX) return -1;

    menu_group_remove_member_at(&m->groups[gi], mi);
    if (m->groups[gi].member_count == 0) {
        // 空分组自动解散：顶层引用位置直接放回该 App
        menu_top_remove_at(m, top_i);
        if (menu_top_insert_at(m, top_i, UI_MENU_TOP_APP, ref) != 0) return -1;
        for (int32_t i = gi; i + 1 < m->group_count; i++) m->groups[i] = m->groups[i + 1];
        m->group_count--;
        return 0;
    }
    return menu_top_insert_at(m, top_i + 1, UI_MENU_TOP_APP, ref);
}

int32_t ui_menu_layout_dissolve_group(Ui_Menu_Layout *m, const char *gid) {
    if (m == NULL || gid == NULL) return -1;
    int32_t gi = ui_menu_layout_find_group(m, gid);
    if (gi < 0) return -1;
    int32_t top_i = ui_menu_layout_find_top_group(m, gid);
    if (top_i < 0) return -1;
    int32_t n = m->groups[gi].member_count;
    if (m->top_count - 1 + n > UI_MENU_TOP_MAX) return -1;

    // 先留存成员引用（groups 数组接下来会删除该记录）
    char members[UI_MENU_GROUP_MEMBER_MAX][UI_MENU_REF_MAX];
    for (int32_t i = 0; i < n; i++) {
        memcpy(members[i], m->groups[gi].members[i], UI_MENU_REF_MAX);
    }
    // 删除顶层分组引用
    menu_top_remove_at(m, top_i);
    // 在原位置插入成员（按组内顺序；逐个插入保持顺序）
    for (int32_t i = 0; i < n; i++) {
        if (menu_top_insert_at(m, top_i + i, UI_MENU_TOP_APP, members[i]) != 0) {
            // 理论上容量已检查，不会失败
            break;
        }
    }
    // 删除分组记录
    for (int32_t i = gi; i + 1 < m->group_count; i++) m->groups[i] = m->groups[i + 1];
    m->group_count--;
    return 0;
}

int32_t ui_menu_layout_rename_group(Ui_Menu_Layout *m, const char *gid, const wchar_t *name) {
    int32_t gi = ui_menu_layout_find_group(m, gid);
    if (gi < 0 || name == NULL) return -1;
    wchar_t clean[UI_MENU_GROUP_NAME_MAX + 1];
    int32_t n = 0;
    for (int32_t i = 0; name[i] != L'\0' && n < UI_MENU_GROUP_NAME_MAX; i++) {
        wchar_t c = name[i];
        if (c < 0x20 || c == 0x7F) continue;
        clean[n++] = c;
    }
    while (n > 0 && (clean[n - 1] == L' ' || clean[n - 1] == L'\t')) n--;
    clean[n] = L'\0';
    int32_t start = 0;
    while (clean[start] == L' ' || clean[start] == L'\t') start++;
    if (clean[start] == L'\0') return -1; // 空名不生效
    wcsncpy(m->groups[gi].name, clean + start, UI_MENU_GROUP_NAME_MAX);
    m->groups[gi].name[UI_MENU_GROUP_NAME_MAX] = L'\0';
    return 0;
}

// -------------------------------------------------------------------------------
// 归一化
// -------------------------------------------------------------------------------
static void menu_top_compact(Ui_Menu_Layout *m) {
    int32_t keep = 0;
    for (int32_t i = 0; i < m->top_count; i++) {
        Ui_Menu_Top_Entry e = m->top[i];
        int32_t ok = 0;
        if (e.kind == UI_MENU_TOP_GROUP) {
            ok = (ui_menu_layout_find_group(m, e.ref) >= 0) ? 1 : 0;
            if (ok) {
                for (int32_t j = 0; j < keep; j++) {
                    if (m->top[j].kind == UI_MENU_TOP_GROUP && strcmp(m->top[j].ref, e.ref) == 0) { ok = 0; break; }
                }
            }
        }
        else if (e.kind == UI_MENU_TOP_APP && menu_ref_is_app(e.ref)) {
            ok = (ui_menu_layout_group_of_app(m, e.ref) < 0) ? 1 : 0;
            if (ok) {
                for (int32_t j = 0; j < keep; j++) {
                    if (m->top[j].kind == UI_MENU_TOP_APP && strcmp(m->top[j].ref, e.ref) == 0) { ok = 0; break; }
                }
            }
        }
        if (ok) {
            if (keep != i) m->top[keep] = e;
            keep++;
        }
    }
    m->top_count = keep;
}

static void menu_layout_normalize(Ui_Menu_Layout *m) {
    // 1) 组内重复/跨组重复成员：前面的组优先
    for (int32_t gi = 0; gi < m->group_count; gi++) {
        Ui_Menu_Group *g = &m->groups[gi];
        int32_t keep = 0;
        for (int32_t i = 0; i < g->member_count; i++) {
            const char *ref = g->members[i];
            if (!menu_ref_is_app(ref)) continue; // 拒绝非法引用（含 g: 嵌套）
            int32_t dup = 0;
            for (int32_t j = 0; j < keep; j++) {
                if (strcmp(g->members[j], ref) == 0) { dup = 1; break; }
            }
            if (!dup) {
                for (int32_t pgi = 0; pgi < gi && !dup; pgi++) {
                    for (int32_t j = 0; j < m->groups[pgi].member_count; j++) {
                        if (strcmp(m->groups[pgi].members[j], ref) == 0) { dup = 1; break; }
                    }
                }
            }
            if (!dup) {
                if (keep != i) memcpy(g->members[keep], ref, UI_MENU_REF_MAX);
                keep++;
            }
        }
        g->member_count = keep;
    }
    // 2) 删除空分组（连同其顶层引用）
    for (int32_t gi = m->group_count - 1; gi >= 0; gi--) {
        if (m->groups[gi].member_count == 0) {
            char gid[UI_MENU_GID_MAX];
            strncpy(gid, m->groups[gi].gid, sizeof(gid) - 1);
            gid[sizeof(gid) - 1] = '\0';
            int32_t ti = ui_menu_layout_find_top_group(m, gid);
            if (ti >= 0) menu_top_remove_at(m, ti);
            for (int32_t i = gi; i + 1 < m->group_count; i++) m->groups[i] = m->groups[i + 1];
            m->group_count--;
        }
    }
    // 3) 顶层去重 / 去掉与分组成员重复的 App / 去掉失效分组引用
    menu_top_compact(m);
    // 4) 保证每个分组在顶层恰好出现一次（缺失的补到末尾）
    for (int32_t gi = 0; gi < m->group_count; gi++) {
        if (ui_menu_layout_find_top_group(m, m->groups[gi].gid) < 0) {
            if (menu_top_insert_at(m, m->top_count, UI_MENU_TOP_GROUP, m->groups[gi].gid) != 0) break;
        }
    }
    // 5) 补齐 next_group_num（永不小于现有最大编号+1）
    int32_t mx = 0;
    for (int32_t gi = 0; gi < m->group_count; gi++) {
        int32_t n = menu_gid_num(m->groups[gi].gid);
        if (n > mx) mx = n;
    }
    if (m->next_group_num < mx + 1) m->next_group_num = mx + 1;
    if (m->next_group_num < 1) m->next_group_num = 1;
}

// -------------------------------------------------------------------------------
// 加载
// -------------------------------------------------------------------------------
static void menu_trim_line(char *s) {
    size_t n = strlen(s);
    while (n > 0 && (s[n - 1] == '\r' || s[n - 1] == '\n')) s[--n] = '\0';
}

int32_t ui_menu_layout_load(Ui_Menu_Layout *m) {
    if (m == NULL) return -1;
    ui_menu_layout_init(m);

    uint8_t *buf = NULL;
    size_t size = 0;
    if (platform_read_file_to_buffer(MENU_LAYOUT_FILE, &buf, &size) != 0 || buf == NULL) {
        return -1;
    }
    if (size == 0 || size > UI_MENU_LAYOUT_FILE_MAX) {
        free(buf);
        return -1;
    }

    int32_t version_ok = 0;
    int32_t parse_ok = 1;
    size_t pos = 0;
    while (pos < size && parse_ok) {
        char line[512];
        size_t ln = 0;
        while (pos < size && buf[pos] != '\n') {
            if (ln + 1 < sizeof(line)) line[ln++] = (char)buf[pos];
            pos++;
        }
        if (pos < size && buf[pos] == '\n') pos++;
        line[ln] = '\0';
        menu_trim_line(line);
        // 跳过空行 / 注释
        char *p = line;
        while (*p == ' ' || *p == '\t') p++;
        if (*p == '\0' || *p == '#') continue;
        if (!version_ok) {
            if (strcmp(p, "v1") == 0) { version_ok = 1; continue; }
            parse_ok = 0;
            break;
        }
        if (p[0] == 'N' && (p[1] == ' ' || p[1] == '\t')) {
            int32_t n = atoi(p + 1);
            if (n > 0) m->next_group_num = n;
        }
        else if (p[0] == 'G' && (p[1] == ' ' || p[1] == '\t')) {
            char *q = p + 1;
            while (*q == ' ' || *q == '\t') q++;
            char *gid = q;
            while (*q && *q != ' ' && *q != '\t') q++;
            if (*q) *q++ = '\0';
            while (*q == ' ' || *q == '\t') q++;
            if (!menu_gid_valid(gid)) continue;
            if (ui_menu_layout_find_group(m, gid) >= 0) continue;
            if (m->group_count >= UI_MENU_GROUP_MAX) continue;
            char utf8[256];
            if (menu_unescape_utf8(q, utf8, sizeof(utf8)) != 0) utf8[0] = '\0';
            int32_t gi = m->group_count++;
            Ui_Menu_Group *g = &m->groups[gi];
            memset(g, 0, sizeof(*g));
            strncpy(g->gid, gid, UI_MENU_GID_MAX - 1);
            g->gid[UI_MENU_GID_MAX - 1] = '\0';
            menu_name_from_utf8(utf8, g->name, UI_MENU_GROUP_NAME_MAX + 1);
            if (g->name[0] == L'\0') wcscpy(g->name, L"分组");
        }
        else if (p[0] == 'M' && (p[1] == ' ' || p[1] == '\t')) {
            char *q = p + 1;
            while (*q == ' ' || *q == '\t') q++;
            char *gid = q;
            while (*q && *q != ' ' && *q != '\t') q++;
            if (!*q) continue;
            *q++ = '\0';
            while (*q == ' ' || *q == '\t') q++;
            // 取到行尾的引用 token（不允许多余字段）
            char *ref = q;
            char *sp = ref;
            while (*sp && *sp != ' ' && *sp != '\t') sp++;
            if (*sp) *sp = '\0';
            if (!menu_ref_is_app(ref)) continue; // 拒绝 g: 嵌套
            int32_t gi = ui_menu_layout_find_group(m, gid);
            if (gi < 0) continue;
            menu_group_append_member(&m->groups[gi], ref);
        }
        else if (p[0] == 'T' && (p[1] == ' ' || p[1] == '\t')) {
            char *q = p + 1;
            while (*q == ' ' || *q == '\t') q++;
            char *tok = q;
            char *sp = tok;
            while (*sp && *sp != ' ' && *sp != '\t') sp++;
            if (*sp) *sp = '\0';
            if (tok[0] == 'g' && tok[1] == ':') {
                const char *gid = tok + 2;
                if (!menu_gid_valid(gid)) continue;
                if (m->top_count < UI_MENU_TOP_MAX) {
                    m->top[m->top_count].kind = UI_MENU_TOP_GROUP;
                    strncpy(m->top[m->top_count].ref, gid, UI_MENU_REF_MAX - 1);
                    m->top[m->top_count].ref[UI_MENU_REF_MAX - 1] = '\0';
                    m->top_count++;
                }
            }
            else if (menu_ref_is_app(tok)) {
                if (m->top_count < UI_MENU_TOP_MAX) {
                    m->top[m->top_count].kind = UI_MENU_TOP_APP;
                    strncpy(m->top[m->top_count].ref, tok, UI_MENU_REF_MAX - 1);
                    m->top[m->top_count].ref[UI_MENU_REF_MAX - 1] = '\0';
                    m->top_count++;
                }
            }
        }
        // 未知行忽略（前向兼容）
    }
    free(buf);
    if (!version_ok || !parse_ok) {
        ui_menu_layout_init(m);
        return -1;
    }
    menu_layout_normalize(m);
    if (ui_menu_layout_is_default(m)) return -1;
    return 0;
}

// -------------------------------------------------------------------------------
// 保存
// -------------------------------------------------------------------------------
static int32_t menu_buf_append(char *buf, size_t cap, size_t *len, const char *fmt, ...) {
    if (*len >= cap) return -1;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + *len, cap - *len, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= cap - *len) return -1;
    *len += (size_t)n;
    return 0;
}

int32_t ui_menu_layout_save(const Ui_Menu_Layout *m) {
    if (m == NULL) return -1;
    char *buf = (char *)platform_malloc(UI_MENU_LAYOUT_FILE_MAX);
    if (buf == NULL) return -1;
    size_t len = 0;
    int32_t ok = 0;

    if (menu_buf_append(buf, UI_MENU_LAYOUT_FILE_MAX, &len, "v1\nN %d\n",
                        (int)(m->next_group_num > 0 ? m->next_group_num : 1)) != 0) ok = -1;
    for (int32_t gi = 0; gi < m->group_count && ok == 0; gi++) {
        const Ui_Menu_Group *g = &m->groups[gi];
        char utf8[128];
        char esc[256];
        am_wcstombs(utf8, g->name, sizeof(utf8));
        if (menu_escape_utf8(utf8, esc, sizeof(esc)) != 0) esc[0] = '\0';
        if (menu_buf_append(buf, UI_MENU_LAYOUT_FILE_MAX, &len, "G %s %s\n", g->gid, esc) != 0) ok = -1;
        for (int32_t i = 0; i < g->member_count && ok == 0; i++) {
            if (menu_buf_append(buf, UI_MENU_LAYOUT_FILE_MAX, &len, "M %s %s\n",
                                g->gid, g->members[i]) != 0) ok = -1;
        }
    }
    for (int32_t i = 0; i < m->top_count && ok == 0; i++) {
        if (m->top[i].kind == UI_MENU_TOP_GROUP) {
            if (menu_buf_append(buf, UI_MENU_LAYOUT_FILE_MAX, &len, "T g:%s\n", m->top[i].ref) != 0) ok = -1;
        }
        else {
            if (menu_buf_append(buf, UI_MENU_LAYOUT_FILE_MAX, &len, "T %s\n", m->top[i].ref) != 0) ok = -1;
        }
    }
    if (ok != 0) {
        free(buf);
        return -1;
    }

    (void)platform_mkdir(PLATFORM_ROOT_DIR "/data");
    (void)platform_remove_path(MENU_LAYOUT_TMP_FILE);
    int32_t wr = platform_write_buffer_to_file(MENU_LAYOUT_TMP_FILE, (const uint8_t *)buf, len);
    if (wr == 0) {
        (void)platform_remove_path(MENU_LAYOUT_FILE);
        if (platform_rename_path(MENU_LAYOUT_TMP_FILE, MENU_LAYOUT_FILE) != 0) {
            (void)platform_remove_path(MENU_LAYOUT_TMP_FILE);
            wr = platform_write_buffer_to_file(MENU_LAYOUT_FILE, (const uint8_t *)buf, len);
        }
    }
    else {
        wr = platform_write_buffer_to_file(MENU_LAYOUT_FILE, (const uint8_t *)buf, len);
    }
    if (wr == 0) {
        if (am_native_fs_on_write) {
            am_native_fs_on_write(MENU_LAYOUT_FILE, (const uint8_t *)buf, len);
        }
        printf("[main-menu] 分组配置已保存（%u 字节，%d 个分组，顶层 %d 项）\n",
               (unsigned)len, (int)m->group_count, (int)m->top_count);
    }
    else {
        printf("[main-menu] 分组配置保存失败\n");
    }
    free(buf);
    return (wr == 0) ? 0 : -1;
}
