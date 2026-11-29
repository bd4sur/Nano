# 问题报告：运行期错误信息无法区分（附「槽位错乱」误诊复盘）

> 提交方：Nano 仓库（把灵机解释器嵌入为「灵机应用程序」宿主）
> 日期：2026-11-28
> 解释器版本：`infer/vendor/Animac` = 上游 `a60b599` 的 amalgamation 产物（见
> `infer/vendor/Animac/VENDOR.md`；含 P1 帧描述符 + P2 槽位指令族）；另用上游工作副本
> `/home/bd4sur/Animac`（同版本 `src/` 直接编译）交叉验证，两者结论一致
> 宿主：① 桌面 `main`（x86-64, gcc, `-O2`）；② wasm32 探针（emcc 3.1.6, node/V8）
> 附件目录：`doc/reports/animac-2026-11-28/`（5 个最小复现 + 1 个压力用例生成器）

---

## 0. 结论（先看这里）

1. **最初上报的「超大函数有布局敏感的槽位错乱」不成立**。我们按 7×3×2 = 42 组用例
   系统化压测（内部 define 10…400 个、循环体内建闭包、对被捕获局部变量 `set!`、
   `if` 嵌套 1~4 层；另加 200 层嵌套表达式、200 个自由变量 + 200 次 `set!`、
   200 局部 + 200 自由变量混用），**全部通过**，无一例「指令执行异常」。
   （负结果矩阵见 §2，可复跑脚本见附件 `gen_stress.py --matrix`。）
2. **那次失败是我们自己的代码 bug**：把两个对象打包成 `(事件, 状态)` 时写了
   `(cons ev st)`。本语言的 `cons` 是「往列表头加一个元素，第二参数必须是列表」
   （手册 §6.4），于是得到展平后的 5 元列表，后续 `(get_item st 0)` 变成「对数字取下标」
   → 运行期失败。症状与我们臆想的「槽位读错」**完全一样**（同一个 PC、同一条消息），
   这就是误诊的原因。复现见附件 `repro_cons_flatten.scm`。
3. **真正值得上游修的问题是「运行期错误信息」**：`get_item` 参数类型错、`set_item!`
   越界、算术收到 `#undefined`、`car`/`cdr` 空表、`length` 非列表……这些**全部**只报

   ```
   [Runtime] 指令执行异常: PID=0 PC=6
   ```

   不说是哪个内建过程、哪个参数、实际是什么类型。相比之下，编译期元数错误与
   除零错误都有明确消息（见 §4.2 对照表）。本次误诊 100% 可以靠一句
   `get_item: 第 1 个参数不是列表（实际 number）` 避免。

---

## 1. 背景：我们最初报了什么

我们在 `doc/AGENTS.md`（2026-11-28 条目）里写下过这样的判断：

> 本解释器对**大函数/大连表达式**存在布局敏感的槽位错乱（见 2026-10-28 条目里同一类事故；
> 本次实测：一个 70+ 局部、四层嵌套的逐采样内核稳定报「指令执行异常」，操作数栈为空，
> `AM_SLOT_*` 直读全部退化也救不回来）。把内核拆成「每块一次的控制率 + 一层 while 的
> 逐采样」后仍然偶发，直到换成紧凑版本才彻底稳定。

触发场景：我们在 Scheme 里实现一个逐采样的音频合成内核（每采样 20 条算术 + 2 组
二阶 IIR + 若干 `get_item`/`set_item!`，外层 `while`，内部 3~4 层 `if`，约 50 个局部
`define`），运行时报 `[Runtime] 指令执行异常`，且 **PC 稳定可复现**。

因此本报告第一步是**复核这个判断**。

---

## 2. 复核实验：未能复现

### 2.1 压力矩阵（附件 `gen_stress.py`）

每个用例：一个 lambda 内含 N 个局部 `define`，循环体里可选地
（a）创建捕获局部变量的闭包、（b）对被捕获变量 `set!`（迫使闭包走"可变绑定"路径），
（c）把调用包进 1~4 层 `if`，循环内对模块级列表做 `set_item!`。

| N（局部 define） | 闭包 | 变异 | 嵌套 | 结果 |
|---|---|---|---|---|
| 10 / 30 / 70 / 120 / 200 / 300 / 400 | 0 | 0 | 1, 4 | **全部 ok** |
| 同上 | 1 | 0 | 1, 4 | **全部 ok** |
| 同上 | 1 | 1 | 1, 4 | **全部 ok** |

合计 42 组，`42/42 ok`（wasm32 探针，`./run_wasm_probe.sh <case> 600`）。

### 2.2 其它轴向

| 轴向 | 规模 | 结果 |
|---|---|---|
| 超长表达式链 `(+ 1 (+ 1 (+ …)))` | 200 层嵌套 | ok |
| 大函数里引用大量自由变量 | 200 个模块常量 + 200 次 `set!` | ok |
| 局部 + 自由变量混用 | 200 + 200 | ok |
| 桌面宿主 `main`（64 位，`-O2`） | 随机抽测上述用例 | 与 wasm32 一致（ok） |

### 2.3 反证：真正的原因

把当年的写法原样抽出来（附件 `repro_cons_flatten.scm`）：

```scheme
(define ev  (cons 100 (cons 200 (cons 300 (cdr '(0))))))
(define st  (cons 0 (cons 0.0 (cons 0.0 (cons 0 (cdr '(0)))))))   ; 4 元状态表
(define pair (cons ev st))     ; ← 误用：得到 (ev st0 st1 st2 st3)
(length pair)                  ; 5        （不报错，静默"变形"）
(get_item pair 1)              ; 0        （本该是状态表，实际是它的第 0 个元素）
(get_item (get_item pair 1) 0) ; [Runtime] 指令执行异常: PID=0 PC=45
```

也就是说：我们以为 `pair` 是 `(事件 . 状态)`，实际是展平列表；于是渲染函数里
`(get_item st 0)` 的 `st` 是一个**数字**，`op_get_item` 在
`!am_value_is_handle(list_val)` 分支 `return -1`，运行时只打出通用的
「指令执行异常」。我们据此怀疑"槽位读错了对象"——因为从外部看，"取到错误类型的值"
与"槽位指向错"**完全无法区分**。

同类"自己写错但被通用错误信息掩盖"的情形还有两种（附件给了最小用例）：
`set_item!` 越界（`repro_setitem_oor.scm`）、算术收到 `#undefined`
（`repro_add_undef.scm`，`#undefined` 又来自越界 `get_item` 的"软失败"返回值）。
这两类在开发期各出现过多次，每次都会先被误判成解释器问题。

---

## 3. 为什么这条错误信息缺失会"伪装成槽位 bug"

从使用方视角，下面三种根因**产生完全相同的可观测现象**（同一条消息、同样只有 PC）：

| 真实根因 | 外部现象 |
|---|---|
| A. 用户代码把类型搞错了（`cons` 展平、越界取到 `#undefined`） | `[Runtime] 指令执行异常: PID=… PC=…` |
| B. 槽位编号错（帧描述符与代码生成不一致） | 同上 |
| C. 帧描述符缺失，`load_slot` 全部退化到通用 `op_load` 后仍取到错值 | 同上 |

于是开发者只能去 dump IL、加 `AM_SLOT_DEBUG`、甚至重编解释器做插桩——我们为此花了
两天，最后发现是 A。**给内建过程加类型化错误信息，是投入产出比最高的一处改进**。

---

## 4. 可复现的上游问题：运行期内建过程的错误信息

### 4.1 最小用例（附件，全部可在 3 行内复现）

| 附件文件 | 代码 | 当前输出 |
|---|---|---|
| `repro_getitem_number.scm` | `(get_item 42 0)` | `[Runtime] 指令执行异常: PID=0 PC=6` |
| `repro_setitem_oor.scm` | 长度 2 的列表 `(set_item! l 5 1.0)` | `[Runtime] 指令执行异常: PID=0 PC=12` |
| `repro_add_undef.scm` | `(+ u 1)`，`u` 为越界 `get_item` 得到的 `#undefined` | `[Runtime] 指令执行异常: PID=0 PC=9` |
| `repro_car_empty.scm` | `(car (cdr '(0)))` | `[Runtime] 指令执行异常: PID=0 PC=4` |
| `repro_cons_flatten.scm` | 见 §2.3 | `[Runtime] 指令执行异常: PID=0 PC=45` |

`length` 作用于数字、`(+ "abc" 1)`、`(get_item l "x")` 同样是这条消息（已逐条验证）。

### 4.2 现有错误信息风格对照（解释器自己已经有的好例子）

| 场景 | 消息 |
|---|---|
| 编译期元数错 | `[Compiler] 编译错误: 内建过程 pow 只接受 2 个参数，实际传入 1 个` |
| 除零 | `[Runtime] 除零错误` |
| 引用未定义变量 | `[Runtime] load: 变量 <全限定名> 未定义` |
| 调用目标类型错 | `[Runtime] call: 目标对象类型错误` |
| **内建过程参数类型/越界** | **`[Runtime] 指令执行异常: PID=… PC=…`（唯一没有信息的一类）** |

### 4.3 代码定位（`src/am_runtime.c`）

这些处理函数**显式丢弃了 `rt`**，遇到类型错误直接 `return -1`：

```c
static int32_t op_get_item(am_runtime_t *rt, am_process_t *proc, am_value_t operand) {
    (void)rt;                       // ← 想报错也没法报
    (void)operand;
    ...
    if (!am_value_is_handle(list_val) || !am_value_is_number(index_val)) return -1;
    ...
    if (obj->type != AM_OBJECT_TYPE_LIST) return -1;
```

同样的模式存在于：`op_get_item`（:1589）、`op_set_item`（:1632，越界处
`if (idx < 0 || (size_t)idx >= lst->length) return -1;`）、`op_car`（:1491）、
`op_cdr`、`op_list_push`、`op_list_pop`、`op_length`、`op_add`（:2112）及
`op_sub/mul/div/mod/pow`、`op_concat` 等。

分发器在 `am_runtime_tick()`（:3342）里对"处理函数返回 -1"统一打
`[Runtime] 指令执行异常: PID=%zu PC=%zu` —— **处理函数自己 `am_runtime_error()`
过的消息会先被打印出来**（`load: 变量 … 未定义` 就是这么来的），所以只要在处理函数里
补一句具体消息，就能立刻得到可用诊断。

---

## 5. 修改建议

### 5.1 首选（改动小、收益大）：内建过程失败时给出类型化消息

```c
// 建议在 am_runtime.c 增加一个小工具（与 am_debug_opcode_name 同风格；
// 下面用到的谓词都在 include/am_object.h:199-207，无需新增 API）
static const wchar_t *value_type_name(am_value_t v) {
    if (am_value_is_handle(v))  return L"handle";          // 需要时可再细分 list/string/closure
    if (am_value_is_number(v))  return L"number";
    if (am_value_is_undefined(v)) return L"undefined";
    if (am_value_is_null(v))      return L"null";
    if (am_value_is_boolean(v))   return L"boolean";     /* include/am_object.h:199 */
    return L"other";
}

// op_get_item 里：
if (!am_value_is_handle(list_val) || !am_value_is_number(index_val)) {
    wchar_t m[192];
    swprintf(m, 192, L"[Runtime] get_item: 参数类型错误（列表=%ls, 下标=%ls）\n",
             value_type_name(list_val), value_type_name(index_val));
    am_runtime_error(rt, m);
    return -1;
}
if (obj->type != AM_OBJECT_TYPE_LIST) {
    am_runtime_error(rt, L"[Runtime] get_item: 第 1 个参数不是列表\n");
    return -1;
}

// op_set_item 越界处：
if (idx < 0 || (size_t)idx >= lst->length) {
    wchar_t m[192];
    swprintf(m, 192, L"[Runtime] set_item!: 下标越界（index=%ld, 列表长度=%zu）\n",
             (long)idx, lst->length);
    am_runtime_error(rt, m);
    return -1;
}

// op_add 等算术：
if (!am_value_is_number(a) || !am_value_is_number(b)) {
    wchar_t m[192];
    swprintf(m, 192, L"[Runtime] +: 参数不是数字（%ls, %ls）\n",
             value_type_name(b), value_type_name(a));
    am_runtime_error(rt, m);
    return -1;
}
```

要点：

- **不要改语义**：`get_item` 越界仍返回 `#undefined`（手册 §6.4 的行为），
  只有"参数类型错"才升级为错误；`set_item!` 越界本来就是硬错误，只是补上原因。
- 消息里带上**过程名 + 参数位次 + 实际类型**，与现有 `[Compiler] … 只接受 N 个参数`
  和 `[Runtime] load: 变量 … 未定义` 的风格一致。
- 我们建议同时给 `list_push/pop/length/car/cdr/concat` 补同样的消息（同一模板）。

### 5.2 更通用（可选）：分发器统一"事后取证"

在 `am_runtime_tick()` 打通用消息前，若处理函数没有设置过错因，自动补一行
"现场取证"，对所有内建过程一次性生效：

```
[Runtime] 指令执行异常: PID=0 PC=1589 op=get_item 参数类型=[handle, number->? ] 栈顶=[handle, number]
```

`am_debug_opcode_name()` 已能给出 opcode 名字，栈上值的 `am_value_type()` 也可读
（`AM_STACK_DEBUG` 里已经在用），实现成本很低。建议也把这段取证逻辑挂到
现有 `AM_STACK_DEBUG` 之外的一个默认开启的开关上（或至少在 CI 的错误路径里开启）。

### 5.3 文档建议（零代码）

- 手册 §6.4 的 `cons` 条目已写明"不是点对"，但这是**最高频的踩坑点**：
  建议加一条"常见错误"示例，明确 `(cons a b)` 在 `b` 是列表时会得到
  `(a b0 b1 …)`，并指出"把两个对象打包"应写 `(cons a (cons b '()))`。
- 在 §6.4 `set_item!` 处补一句"越界是**运行期错误**（而 `get_item` 越界返回
  `#undefined`）"，这条不对称行为目前只能从手册两处分开的描述里推出来。

---

## 6. 我们这边的处置（已提交）

- 修正 `doc/AGENTS.md` 里"布局敏感槽位错乱"的表述：改为"误诊复盘 + 真实原因是
  `cons` 用法"（保留 2026-10-28 那条 `call: 错误的调用目标` 的既有记录，那条我们
  本轮**未尝试复现**，与本报告无关）。
- `infer/app/lib/bird_synth.scm` / `bird_render.scm` 里"解释器不支持大函数"的注释
  一并更正为"本语言的 `cons` 不是点对，打包两个值要写 `(cons a (cons b '()))`"。
- 代码侧已改成紧凑小函数（这是**我们自己的可读性选择**，不再是"规避解释器缺陷"）。

---

## 7. 附件与运行方法

```
doc/reports/animac-2026-11-28/
├── README.md                     ← 本报告
├── repro_getitem_number.scm      ← (get_item 42 0)
├── repro_setitem_oor.scm         ← (set_item! 长度2的列表 5 1.0)
├── repro_add_undef.scm           ← (+ #undefined 1)
├── repro_car_empty.scm           ← (car '())
├── repro_cons_flatten.scm        ← (cons ev st) 展平导致"对数字取下标"
└── gen_stress.py                 ← 压力用例生成器（--matrix 跑完整矩阵）
```

跑法（仓库内，不需要额外编译）：

```bash
# ① 单个最小用例（wasm32 探针，秒级；脚本内部会自建 emcc 环境）
cd infer/tools/e2e/wasm
./run_wasm_probe.sh "$PWD/../../../doc/reports/animac-2026-11-28/repro_getitem_number.scm" 100
#   → [Runtime] 指令执行异常: PID=0 PC=6

# ② 桌面解释器（仓库根目录下跑，路径相对 CWD）
cd ../../..                      # 回到仓库根
~/Animac/main doc/reports/animac-2026-11-28/repro_car_empty.scm
#   → [Runtime] 指令执行异常: PID=0 PC=4

# ③ 压力矩阵（复核"大函数是否真的有问题"；42 组，约 1 分钟）
cd doc/reports/animac-2026-11-28 && python3 gen_stress.py --matrix
```

> 实测（2026-11-28，两个宿主一致）：① 与 ② 的输出正是报告里引用的那两条消息；
> ③ 42 组全部 `ok`。

---

## 8. 我们对"槽位指令/帧描述符"本身的观察（不作为缺陷上报）

复核过程中顺带确认的**当前行为**（均符合设计，仅供上游参考）：

- `AM_FRAME_TRACE=1` 能打印每个 λ 区间的 `entry/end/nparam/parent/flags` 与
  `load_slot/store_slot/set_slot` 的改写计数；`analysis_gaps=0` 表示没有变量因
  "分析缺口"退回 `varid` 路径 —— 我们在所有压力用例里看到都是 0。
- `AM_SLOT_DEBUG=1` 会打印 `[load_slot-fallback]`，可见 `slot_read` 失败时
  （槽位未 `DEFINED`、或自由变量槽遇到 `closure_fast=false`）会**正确**退化为
  `op_load(varid)`；我们未观察到"退化后仍取到错值"。
- 如果上游愿意，可以在 `slot_read()` 里加一个可选的"影子校验"（与已有的
  `AM_CLOSURE_VERIFY` 同风格）：
  `慢路径 am_process_dereference_from(...)` 的结果与 `b->value` 不一致时报错。
  这样**任何**真正的槽位错乱都会在第一时间自曝，而不需要使用者去对比 IL。
