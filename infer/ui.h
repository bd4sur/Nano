#ifndef __NANO_UI_H__
#define __NANO_UI_H__

#ifdef __cplusplus
extern "C" {
#endif

#include <wchar.h>

#include "graphics.h"
#include "utils.h"
#include "ui_layout.h"


#define IME_MODE_HANZI    (0)
#define IME_MODE_ALPHABET (1)
#define IME_MODE_NUMBER   (2)

#define ALPHABET_COUNTDOWN_MS (500)
#define LONG_PRESS_THRESHOLD (360)

#define MAX_CANDIDATE_NUM (256)     // 候选字最大数量
#define MAX_CANDIDATE_PAGE_NUM (52) // 候选字最大分页数
#define MAX_CANDIDATE_NUM_PER_PAGE (5) // 每页最多有几个候选字（每页5个字，与全键盘拼音输入法一致）

struct Nano_Context;
struct Nano_Session;
struct Linglong_Config;

typedef struct Nano_Context Nano_Context;
typedef struct Nano_Session Nano_Session;

// 启动画面时钟样式 —— 【已停用】2026-12-16 首屏第 2 版起，首屏时间统一为 hh:mm:ss，
// 该设置项已从系统设置中移除；宏与字段保留只为兼容旧代码/存档。
#define SPLASH_CLOCK_SMALL (0)
#define SPLASH_CLOCK_BIG   (1)

// 首屏样式（Global_State.splash_style，系统设置「首屏」段落）
#define SPLASH_STYLE_BAR   (0) // 底栏渐隐（默认）：底部信息带 + 左侧大字时间
#define SPLASH_STYLE_CARD  (1) // 浮动卡片：圆角半透明卡片居中贴底

// 首屏颜色风格（Global_State.splash_color_style，系统设置「首屏」段落）
#define SPLASH_COLOR_LIGHT (0) // 亮色（默认）：霜白遮罩/白卡 + 深色文字
#define SPLASH_COLOR_DARK  (1) // 暗色：黑纱/黑卡 + 白字

typedef struct Widget_Textarea_State Widget_Textarea_State;
typedef struct Widget_Input_State Widget_Input_State;
typedef struct Widget_Menu_State Widget_Menu_State;
typedef struct Linglong_Config Linglong_Config;

// NOTE 增删字段时，务必修改初始化部分
typedef struct Global_State {
    // gfx对象
    Nano_GFX *gfx;

    // UI组件（指向它们的指针），目前暂且硬编码
    Widget_Textarea_State  *w_textarea_main;

    Widget_Input_State     *w_input_main;

    Widget_Menu_State      *w_menu_main; // 全局唯一菜单实例（各菜单场景互斥，进入时重新初始化）

    // 全局状态
    int32_t STATE; // 当前状态
    int32_t PREV_STATE; // 上一状态

    // 全局通用信息
    uint64_t timestamp; // 物理时间戳（ms）
    uint64_t timestamp_last; // 上一次主循环的物理时间戳（ms），用于统计帧率、节流等用途
    // 触屏电平共享快照：由 Core1 的 get_input_event 高频锁存，
    // Core0 渲染任务每帧取用并覆盖到 key_event，供业务逻辑统一经 key_event 消费触屏，
    // 避免把高频电平样本刷入事件队列（挤占一次性按键/手势事件，见 linglong_m5core2.ino）
    volatile int32_t touch_x;       // 触点坐标（is_touching==1 时有效）
    volatile int32_t touch_y;
    volatile int32_t is_touching;   // 触屏电平：1-触摸中，0-未触摸
    // 滚轮/触控板增量累加器（帧缓冲像素）：输入层每产生一个滚轮事件就累加，
    // 消费侧（main_wasm_gui.c 的帧回调）每帧取走并清零，转填 key_event->wheel_dy。
    // 与触屏电平同理走"高频生产、按帧消费"，不进事件队列（那是给一次性边沿用的）。
    volatile int32_t wheel_dy;
    int32_t year;
    int32_t month;
    int32_t day;
    int32_t hour;
    int32_t minute;
    int32_t second;
    int32_t millisecond;
    float timezone;
    float longitude;
    float latitude;
    int32_t timer; // 主循环计数器：从0开始递增，不与物理时间关联
    int32_t focus;
    int32_t is_ctrl_enabled; // 是否处于Ctrl键的激活状态：1-是，0-否
    int32_t ui_color_style;
    uint32_t ui_font; // UI 文本字体（GFX_FONT_*，见 graphics.h）。默认 0 = GFX_FONT_BITMAP_12（12px 二值点阵）

    // LLM相关
    Nano_Context *llm_ctx;
    Nano_Session *llm_session; // LLM一轮对话状态
    int32_t llm_status; // LLM推理状态
    wchar_t *llm_model_name;
    int32_t llm_is_thinking_model;
    char *llm_model_path;
    char *llm_lora_path;
    float llm_repetition_penalty;
    float llm_temperature;
    float llm_top_p;
    uint32_t llm_top_k;
    uint32_t llm_max_seq_len;
    int32_t is_thinking_enabled; // 推理强度档位（1=开/0=关）；文本输入控件的切换入口已移除，当前恒为 1
    wchar_t *llm_output_of_last_session;
    float tps_of_last_session;
    int32_t token_num_of_last_session;
    int32_t llm_enable_observation; // 是否启用推理状态观测

    // ASR相关
    wchar_t *asr_output_buffer;
    int32_t is_auto_submit_after_asr; // ASR结束后立刻提交识别内容到LLM？默认值1（不编辑，立刻提交）
    int32_t is_asr_server_up;
    int32_t is_recording; // 录音状态
    uint64_t asr_start_timestamp; // 录音起始的时间戳

    // TTS相关
    int32_t tts_req_mode; // TTS请求方式：0-关闭（默认值）   1-实时（每生成“一句话”立刻请求TTS）   2-全部生成完成后统一请求TTS

    // IMU相关
    float pitch;
    float roll;
    float yaw;
    float imu_temperature;

    // UPS相关
    int32_t ups_is_charging;
    int32_t ups_voltage; // UPS电压
    int32_t ups_current;
    int32_t ups_soc; // UPS电量

    // 显示相关
    int32_t is_full_refresh; // 作为所有绘制函数的一个参数，用于控制是否整帧刷新。默认为1。0-禁用函数内的clear-refresh，1-启用函数内的clear-refresh
    uint32_t llm_refresh_max_fps; // 设置项：LLM推理过程中屏幕刷新的最高帧率
    uint64_t llm_refresh_timestamp; // LLM推理过程中，上一次刷新屏幕的时间戳。用于控制刷新频率（不高于llm_refresh_max_fps），避免刷新过于频繁，拖累表观TPS（目前LLM推理与屏幕刷新是同步串行的）。
    int32_t brightness; // 屏幕亮度
    int32_t volume;     // 全局主音量（0~255；影响按键音、寻呼机OFDM发射音量、音乐盒初始音量；音乐盒内部调节不回写）
    int32_t auto_shutdown_minutes;   // 自动关机时长设置（分钟；0=关，可选 1/2/3/5/10/20/30/60）
    uint64_t auto_shutdown_deadline; // 自动关机到期时间戳（ms，对 timestamp；0=未启用）
    int32_t key_feedback_mode;       // 按键提示（按键反馈方式）设置：0=无，1=灯光，2=蜂鸣，3=灯光+蜂鸣；默认 1（灯光）（系统设置中循环切换）
    int32_t splash_clock_style;      // 【已停用】首屏时间统一 hh:mm:ss（见 SPLASH_CLOCK_* 注释）
    int32_t splash_style;            // 首屏样式：SPLASH_STYLE_BAR（默认，底栏渐隐）/ SPLASH_STYLE_CARD（浮动卡片）
    int32_t splash_color_style;      // 首屏颜色风格：SPLASH_COLOR_LIGHT（默认，亮色）/ SPLASH_COLOR_DARK（暗色）

    // 玲珑天象仪全局配置
    Linglong_Config *linglong_cfg;
    Nano_GFX *llgfx; // 玲珑仪专用gfx

} Global_State;

// 触屏滑动手势方向（通用）：事件层不做手势识别，由消费者用 UI_Swipe_Tracker
// 从 key_event 的触屏流逐帧自行解释（语义归消费者，如文本输入控件的上滑呼出软键盘）
#define NANO_TOUCH_GESTURE_NONE        (0)
#define NANO_TOUCH_GESTURE_SWIPE_UP    (1)
#define NANO_TOUCH_GESTURE_SWIPE_DOWN  (-1)

// 垂直滑动手势跟踪器（通用解释器）：消费者每帧喂入一次触屏样本（取自 key_event），
// 松手确认后返回手势方向；触摸期间可查询任意方向上的累计位移（"滑动中"判定用）
typedef struct UI_Swipe_Tracker {
    int32_t active;  // 正在跟踪一次触摸序列
    int32_t start_y; // 序列起点y
    int32_t min_y;   // 序列中的最小y（最高点）
    int32_t max_y;   // 序列中的最大y（最低点）
} UI_Swipe_Tracker;

void ui_swipe_tracker_init(UI_Swipe_Tracker *tracker);
// 喂入一帧触屏样本：松手时垂直位移跨越 confirm_px 即返回对应方向手势
// （NANO_TOUCH_GESTURE_SWIPE_UP/DOWN），否则返回 NANO_TOUCH_GESTURE_NONE
int8_t ui_swipe_tracker_feed(UI_Swipe_Tracker *tracker, int32_t is_touching, int32_t touch_y, int32_t confirm_px);
// 当前跟踪序列在指定方向（NANO_TOUCH_GESTURE_SWIPE_UP/DOWN）上的累计位移（px）
int32_t ui_swipe_tracker_displacement(const UI_Swipe_Tracker *tracker, int8_t direction);

typedef struct Key_Event {
    int32_t  event_type; // 事件类型
    int32_t  touch_x;       // 触点坐标（像素；is_touching==1 时有效）
    int32_t  touch_y;
    int32_t  is_touching;   // 触屏电平：1-正在触摸，0-未触摸

    uint8_t  prev_key;   // 上一次按键的键值
    uint8_t  key_code;   // 大于等于16为没有任何按键，0-15为按键
    int8_t   key_edge;   // 0：松开  1：上升沿  -1：下降沿(短按结束)  -2：下降沿(长按结束)
    uint64_t key_timer;  // 按下状态的计时器
    uint8_t  key_mask;   // 长按超时后，键盘软复位标记。此时虽然物理上依然按键，只要软复位标记为1，则认为是无按键，无论是边沿还是按住都不触发。直到物理按键松开后，软复位标记清0。
    uint8_t  key_repeat; // 触发一次长按后，只要不松手，该标记置1，直到物理按键松开后置0。若该标记为1，则在按住时触发连续重复动作。
    uint8_t  is_softkbd; // 键码语义是否与软键盘全键盘对齐：1-是（触屏软键盘或 Faces Keyboard3 硬件全键盘，键码为直接键码，不再经过九键输入法），0-否（16键虚拟键盘/实体16键/玲珑仪自绘控件合成的键码）
    uint8_t  is_soft_key; // 按键来源：1-触屏派生的虚拟按键（触屏软键盘或 16 键虚拟键盘的键码；玲珑仪自绘控件合成的键码亦置 1），0-实体键盘（见 platform.h NANO_HAS_HW_KEYBOARD；Faces Keyboard3 硬件全键盘亦为0）。按下时锁存，下降沿事件沿用
    // 触屏边沿事件（触屏事件队列改造，见 AGENTS.md 第八节）：
    // 边沿检测在生产端（Core1 get_input_event，1-2ms 轮询）完成，DOWN/UP 经 event_queue
    // 可靠投递，Core0 每帧排空合并为位掩码——亚帧短点按不再湮灭。
    // 队列中触屏事件的身份标识：key_code == NANO_KEY_IDLE 且 touch_edge != 0。
    uint8_t  touch_edge;    // 触屏边沿位掩码（TOUCH_EDGE_DOWN/TOUCH_EDGE_UP，同帧可叠加），无边沿为 0
    int32_t  touch_down_x;  // 本次触摸序列按下点坐标（触摸期间及 UP 事件时有效）
    int32_t  touch_down_y;
    // 滚轮/触控板垂直增量（帧缓冲像素，本帧累计值；正 = 内容上滚，看后面的内容）。
    // 只有带回滚轮输入的平台（当前为 WASM GUI，经页面 wheel 事件注入）会填充，
    // 其余平台恒 0，各控件无需为平台特判。
    // 与触屏拖动是两条独立通路：拖动有锚点、受"手指走不出画布"限制；滚轮直接
    // 叠加到滚动位置（无锚点、不占触摸状态机），因此一帧走多少像素由滚轮决定，
    // 不受 240px 画布高度约束，也不会因连续滚动而重复"松手再按下"。
    int32_t  wheel_dy;
} Key_Event;

// 触屏边沿位掩码（Key_Event.touch_edge）
#define TOUCH_EDGE_DOWN (1) // 按下沿
#define TOUCH_EDGE_UP   (2) // 松开沿

// 触屏 UP 沿去抖：松开认定要求连续 N 次轮询（生产端 1-2ms 轮询，N=3 ≈ 3-6ms）均无按压，
// 容忍共享 I2C 总线上偶发单次读抖动造成的假松开（见 ui_app.c get_input_event）。
// WASM 例外：电平来自浏览器 Pointer Events（无边沿抖动），get_input_event 在
// NANO_WASM_GUI 下跳过本去抖，以免 50ms 心跳把 UP 沿推迟到松手后 50~100ms。
#define NANO_TOUCH_UP_DEBOUNCE (3)

typedef struct Widget_Textarea_State {
    int32_t state;
    int32_t x;
    int32_t y; // NOTE 设置文本框高度时，按照当前字体行高（gfx_font_line_height）来计算。例如，使用默认12px点阵字体（行高13）时，如果希望恰好显示4行，则高度应为13*3+12=51px。
    int32_t width;
    int32_t height;
    wchar_t *text;
    uint32_t *style; // 逐字符样式，MSB-0xXXRRGGBB-LSB。最高位为1代表格式控制标记的字符，渲染时忽略。
    int32_t length;
    int32_t *break_pos;
    int32_t line_num;
    int32_t view_lines;
    int32_t view_start_pos;
    int32_t view_end_pos;
    int32_t current_line;
    int32_t is_show_scroll_bar; // 是否显示滚动条：0不显示 1显示
    int32_t is_modified; // 文本内容是否有修改过？默认1。用于控制是否进行typeset_line_breaks排版
    // 嵌入（裸）模式：1=本控件作为宿主的内嵌区域绘制——ui_widget_textarea_draw 不触碰页眉侧文本、
    // 不自行 gfx_refresh（由宿主统一推帧）。电子核桃控制台的日志区即以此模式嵌入输入控件画面。
    int32_t is_bare;
    // 非裸模式下自绘菜单风格顶栏的标题（NULL=沿用旧式自定义页眉，由宿主自行绘制）。
    // 生命周期由调用方保证；ui_widget_textarea_set 会清空它，需在 set 之后绑定。
    const wchar_t *header_title;
    const wchar_t *header_badge; // 页眉右侧附加字段（如电子书页码；NULL=不显示）
    uint8_t header_badge_bg[3];
    uint8_t header_badge_fg[3];
    // 可选自定义配色（电子书阅读主题用）：use_custom_colors=1 时
    // 背景取 custom_bg、默认文字色取 custom_text（内嵌 [#rrggbb] 仍可在其上覆盖）
    uint8_t custom_bg[3];
    uint8_t custom_text[3];
    uint8_t use_custom_colors;
    int32_t header_padded; // 1=当前已按菜单风格顶栏应用左右水平 padding（几何复位用）
    int32_t custom_footer_h; // >0 时覆盖标准页脚高度（如电子书自定义底栏；0=默认行高+1）

    // 像素级连续滚动（见 AGENTS.md 第九节）：
    // 不变量 scroll_px = current_line * line_height + scroll_sub_offset（行高恒定）。
    // current_line 保留为对外行粒度接口；整行路径（按键/外部直写）改写 current_line 时须将 sub 归零。
    int32_t scroll_sub_offset;      // 亚行滚动偏移（px，∈ [0, line_height)）
    // 触屏交互状态（一次触摸序列的跟踪，与菜单控件同范式；见 ui_widget_textarea_touch_handler）
    int32_t touch_active;           // 1-正在跟踪一次触摸序列
    int32_t touch_is_dragging;      // 1-本序列已构成拖动（位移越阈值），松手时不按点按处理
    int32_t touch_start_x;          // 序列起点坐标（点按判定用）
    int32_t touch_start_y;
    int32_t touch_anchor_scroll_px; // 按下时的像素级滚动位置（拖动锚点）
    int32_t touch_track_scroll;     // 上一采样帧的 scroll_px
    uint64_t touch_track_ts;        // 上一采样帧的时间戳（ms）
    float    touch_track_vel;       // 平滑后的拖动速度（px/s）
    float    fling_velocity;        // 松手惯性速度（px/s；0=无惯性动画）
    float    fling_scroll_px;       // 惯性动画中的浮点滚动位置
    uint64_t fling_last_timestamp;  // 上一动画帧的时间戳（ms）
} Widget_Textarea_State;

typedef struct Widget_Input_State {
    // 继承 Widget_Textarea_State
    Widget_Textarea_State textarea;

    // 以下是Widget_Input_State独有的

    int32_t state;                // 控件状态（不复用textarea内部的状态）
    int32_t cursor_pos;           // 光标位置
    int32_t desired_x;            // 上下移动光标时希望保持的视觉x偏移（px，-1表示无效；左右移动/增删字符时重置）
    uint32_t ime_mode_flag;       // 汉英数输入模式标志 0汉字 1英文 2数字
    uint32_t pinyin_keys;         // 单字拼音键码暂存
    // 候选字翻页相关
    uint32_t candidates[MAX_CANDIDATE_NUM]; // 全部候选字/符号
    uint32_t candidate_num;       // 候选字总数
    uint32_t candidate_pages[MAX_CANDIDATE_PAGE_NUM][MAX_CANDIDATE_NUM_PER_PAGE]; // 候选字分页
    uint32_t candidate_page_num;  // 总的候选字分页数
    uint32_t current_page;        // 当前显示的候选字页标号
    // 英文字母输入模式的倒计时
    uint64_t alphabet_click_timestamp; // 按键时刻的时间戳，用于计算倒计时进度条
    int32_t alphabet_is_counting_down; // 1-正在倒计时；0-不在倒计时
    uint32_t alphabet_index;
    uint8_t alphabet_current_key;      // 当前选中的字母按键
    // 杂项
    wchar_t *title_text;  // 顶部标题（页眉右标签固定为「返回 」，由控件自绘）
    // 触屏交互（见 AGENTS.md 第九节）：
    // 页眉左上角输入法状态标签 [汉]/[En]/[数]：点按循环切换输入模式（拖出标签不触发）。
    // 十六键虚拟键盘（ui_grid16kbd 模块，显隐为模块全局状态 ui_grid16kbd_is_visible）：
    // 页脚「九键」按钮呼出/收起（ui_widget_input_toggle_grid16，与触屏软键盘互斥）。
    // 键盘可见时：触屏点按键盘按钮=16 键键盘的键码（键盘区域外的触屏不产生键码），
    // 不解释滚动/光标；键盘隐藏时（默认）：点按=光标定位、滑动=像素滚动。
    uint64_t softkey_swallow_until; // 热点动作后吞掉同一次触摸经 16 键键盘轮询产生的残留键码的截止时间戳（ms）
    int32_t footer_btn_armed;       // 页脚触屏按钮按下态：0=无，1=全键盘，2=九键（按住时当前松手会触发哪一枚）
    int32_t drawn_cursor_pos;       // 上次绘制时的光标位置：光标跟随滚动仅在光标变化时触发，
                                    // 避免触屏手动滚动后被光标跟随拉回（初始 -2 强制首次跟随）
    // 终端模式（电子核桃控制台，见 AGENTS.md）：输入框高度随内容排版行数动态调整——
    // 下沿锚定页脚上沿，以 1 倍行高为步进向上扩张（至少 1 行；上限为日志区至少保留 1 行）。
    // 布局由 ui_widget_input_dyn_layout 计算（绘制/键盘显隐 toggle 时自动重算）。
    int32_t dyn_height;             // 1=启用动态高度终端布局，0=标准全高布局（默认）
    Widget_Textarea_State *log_view; // 关联的只读日志区（绘制于页眉与输入框之间；NULL=无）
} Widget_Input_State;

typedef struct Widget_Menu_State {
    int32_t x;
    int32_t y;
    int32_t zindex;
    int32_t width;
    int32_t height;
    int32_t header_height; // 页眉高度（ui_widget_menu_init 默认与设置页顶栏同高；密集列表界面如词典可覆写）
    int32_t item_height;   // 条目行高（同上，默认字体行高的若干倍，文字在行内纵向居中）
    int32_t current_item_index; // 当前选中（高亮）的条目的标号（注意：选中条目不一定在显示的页面范围内）
    int32_t first_item_intex; // 当前页面显示的第一个条目的标号
    int32_t item_num; // 菜单条目数
    int32_t items_per_page; // 每页容纳的条目数
    const wchar_t *title;   // 菜单标题（借用调用方字符串，不复制；调用方需保证生命周期）
    const wchar_t **items;  // 条目字符串表（借用调用方存储，不复制；调用方需保证生命周期）
    // 触屏交互状态（一次触摸序列的跟踪；见 ui_widget_menu_event_handler）
    // 像素级滚动位置不变量：scroll_px = first_item_intex * item_height + scroll_sub_offset，
    // 拖动期间以像素更新后拆回两者；按键导航等整行路径改写 first_item_intex 时
    // 须同步将 scroll_sub_offset 归零（吸附回整行）。
    int32_t touch_active;           // 1-正在跟踪一次触摸序列
    int32_t touch_is_dragging;      // 1-本序列已构成拖动（累计位移越阈值），松手时不按点击处理
    int32_t touch_start_x;          // 序列起点坐标（点击判定用）
    int32_t touch_start_y;
    int32_t touch_anchor_scroll_px; // 按下时的像素级滚动位置 scroll_px（拖动滚动的锚点）
    int32_t scroll_sub_offset;      // 亚行滚动偏移（px，∈ [0, item_height)）；按键导航时归零
    // 拖动速度采样（松手惯性初速度估算用；按下时复位，拖动帧指数平滑更新）
    int32_t  touch_track_scroll;    // 上一采样帧的 scroll_px
    uint64_t touch_track_ts;        // 上一采样帧的时间戳（ms）
    float    touch_track_vel;       // 平滑后的拖动速度（px/s，>0 表示 scroll_px 增大/内容上移）
    // 松手惯性滚动（fling）：松手时以 touch_track_vel 为初速度启动，handler 每帧
    // 按线性减速度衰减推进，越界/速度归零即停；任意新触摸或按键立即终止动画
    float    fling_velocity;        // 当前惯性速度（px/s；0=无惯性动画）
    float    fling_scroll_px;       // 动画中的浮点滚动位置（保留亚像素，避免逐帧取整损耗）
    uint64_t fling_last_timestamp;  // 上一动画帧的时间戳（ms）
    // 到顶/到底碰撞回弹（overscroll bounce，2026-08）：视觉位移与逻辑滚动位置解耦——
    // bounce 只作绘制端位移（y_pos 附加），first_item_intex/scroll_sub_offset 始终钳在
    // 合法范围，点击命中/Enter 钳制/按键导航零感知。拖动过界为橡皮筋（手指驱动，
    // bounce_velocity=0），松手过界/惯性撞边转为弹簧动画（bounce_velocity 驱动）；
    // 静止时两者恒为 0。与 fling 互斥：fling 撞边即终止并移交弹簧动画。
    float    bounce_offset_px;      // 回弹位移（px；>0=顶端下拉内容下移，<0=底端上拉）
    float    bounce_velocity;       // 回弹弹簧速度（px/s）
    uint64_t bounce_last_timestamp; // 上一回弹动画帧的时间戳（ms）
} Widget_Menu_State;


void ui_draw_header(Key_Event *key_event, Global_State *global_state, wchar_t *text, int32_t is_center);
// 指定高度的页眉绘制（标准页眉为字体行高+1；菜单控件页眉为字体行高的若干倍，见 ui_widget_menu_init）
void ui_draw_header_ex(Key_Event *key_event, Global_State *global_state, wchar_t *text, int32_t is_center, int32_t header_height);
// 菜单风格通用顶栏（与原生菜单/设置页同一套尺寸、配色与返回胶囊；badge 非空时
// 在“返回”胶囊左侧显示附加字段，如电子书页码）
int32_t ui_theme_header_height(Global_State *global_state);
int32_t ui_theme_side_pad(Global_State *global_state);
void ui_theme_draw_header(Global_State *global_state, const wchar_t *title, const wchar_t *badge,
                          const uint8_t *badge_bg, const uint8_t *badge_fg, int32_t header_height);
// 菜单风格滚动条（右侧 padding 区内的圆角轨道 + accent 滑块）
void ui_theme_draw_scrollbar(Global_State *global_state, int32_t right_x, int32_t y, int32_t h,
                             int32_t content_px, int32_t view_px, int32_t scroll_px);

// 页眉完整绘制：底色 + 标题 + 可选左/右侧文本（“返回”等标签作为页眉固有部分，随页眉同时机绘制）。
// 左右侧文本为 12px 抗锯齿、页眉带内垂直居中、页眉文字同色；左侧自 x=0 左对齐，右侧自右缘右对齐
//（尾随空格可作右边距）；传 NULL 或空串表示该侧不绘制。
void ui_draw_header_full(Key_Event *key_event, Global_State *global_state, wchar_t *title, int32_t is_center,
    int32_t header_height, wchar_t *left_text, wchar_t *right_text);
// 仅按需更新页眉左/右侧文本（不重绘标题；各自区域先按页眉底色回填再绘制，自清洁）。
// 典型用途：电子书页眉左侧页码的随页更新。
void ui_draw_header_side_text(Key_Event *key_event, Global_State *global_state, int32_t header_height,
    wchar_t *left_text, wchar_t *right_text);
void ui_draw_footer(Key_Event *key_event, Global_State *global_state, wchar_t *text, int32_t is_center);
// 页脚 4 等分提示区：4 个字符串依次对应底部一行 4 个触屏热点（左→右）的功能提示，
// 横向 4 等分居中对齐，纵向与 ui_draw_footer 一致；NULL 或空串表示该位无功能。
// 调用方（电子书阅读页、词典详情页）在各自事件处理里按同一 4 等分几何做命中判定。
void ui_draw_footer_softkeys(Key_Event *key_event, Global_State *global_state,
    wchar_t *text_key_left, wchar_t *text_key_0, wchar_t *text_key_right, wchar_t *text_key_enter);

// font_id: 文本字体（GFX_FONT_*），决定行高、逐字符宽度、基线与渲染方式
void ui_draw_text_block(Key_Event *key_event, Global_State *global_state, Widget_Textarea_State *textarea_state, uint32_t font_id);

// 排版-折行：按当前字体（global_state->ui_font）逐字符实际宽度计算断行位置
void typeset_line_breaks(Key_Event *key_event, Global_State *global_state, Widget_Textarea_State *textarea_state);
// 排版-视口：line_height 为当前字体行高（gfx_font_line_height）
void typeset_view_range(Widget_Textarea_State *textarea_state, int32_t line_height);



void ui_widget_textarea_init(Key_Event *key_event, Global_State *global_state, Widget_Textarea_State *textarea_state,
    uint32_t max_len);
void ui_widget_textarea_set(Key_Event *key_event, Global_State *global_state, Widget_Textarea_State *textarea_state,
    wchar_t *text, int32_t current_line, int32_t is_show_scroll_bar);
// 绑定菜单风格顶栏标题（在 ui_widget_textarea_set 之后调用；NULL 恢复旧式宿主自绘页眉）
void ui_widget_textarea_set_header_title(Widget_Textarea_State *textarea_state, const wchar_t *title);
// 绑定菜单风格顶栏右侧附加字段（显示在“返回”胶囊左侧；bg/fg 为两套主题的像素颜色）
void ui_widget_textarea_set_header_badge(Widget_Textarea_State *textarea_state, const wchar_t *badge,
                                         const uint8_t bg[3], const uint8_t fg[3]);
// 复位文本框为标准布局几何（页眉与页脚之间的完整文本区，公式同 ui_widget_textarea_init）
// 与滚动位置清零：供改造过几何的宿主（如电子核桃控制台的日志区）退出时善后。
void ui_widget_textarea_reset_geometry(Key_Event *key_event, Global_State *global_state, Widget_Textarea_State *textarea_state);
void ui_widget_textarea_draw(Key_Event *key_event, Global_State *global_state, Widget_Textarea_State *textarea_state);
int32_t ui_widget_textarea_event_handler(
    Key_Event *ke, Global_State *gs, Widget_Textarea_State *ts,
    int32_t prev_focus_state, int32_t current_focus_state
);

// 文本框触屏手势机（像素级连续滚动，与菜单控件同范式；认 touch_edge 边沿事件，电平兜底）：
//   DOWN 锚定 / 拖动跟手（钳制不回绕）/ UP 启动惯性或判定点按；序列起点须在文本区内才激活。
// 返回值：0-无触屏活动；1-滚动活动（拖动/惯性进行中，调用方应重绘并消费本帧）；2-点按（松手且未构成拖动，
//          按下点坐标取 ke->touch_down_x/y，供调用方做命中判定）
int32_t ui_widget_textarea_touch_handler(Key_Event *ke, Global_State *gs, Widget_Textarea_State *ts);

// 点按命中测试：像素坐标 → 光标槽位 s（0..length，即光标左侧字符数，cursor_pos = s - 1）；
// 未命中（坐标在文本区外或文本为空）返回 -1。调用前须保证排版（break_pos）为最新。
int32_t ui_widget_textarea_char_index_at(Key_Event *ke, Global_State *gs, Widget_Textarea_State *ts,
    int32_t px, int32_t py);

// 滚轮/触控板增量作用到像素滚动位置：返回钳在 [0, max_px] 的新位置。
// wheel_dy > 0 = 内容上滚（看后面的内容）。到顶/到底硬钳而**不做**橡皮筋回弹：
// 滚轮是离散输入，回弹会让"已经到底了"看起来像还在动，且反向时得先把越界量
// 磨回来（死区），手感比拖动的橡皮筋差。滚动量按帧累加在 key_event->wheel_dy。
int32_t ui_wheel_scroll_clamp(int32_t cur_px, int32_t wheel_dy, int32_t max_px);

// “返回”软按钮热区左界（页眉最右侧 1/4，与菜单控件约定一致）
#define UI_BACK_HOTSPOT_X0(gfx_width) ((gfx_width) * 3 / 4)

// 标准页眉（顶栏）高度：1.5 倍字体行高（与菜单控件页眉 ui_widget_menu_init 数值一致）
static inline int32_t ui_std_header_height(uint32_t font_id) {
    return gfx_font_line_height(font_id) * 3 / 2;
}

// 输入控件底栏（页脚）高度：2 倍中号字体行高。
// 这条底栏同时承担「全键盘」/「九键」按钮与输入法候选字显示区，高度固定按
// 语义中号档计算（不跟随 ui_font，也不写死像素），绘制、命中与文本区让位共用。
static inline int32_t ui_input_footer_height(void) {
    return gfx_font_line_height(GFX_FONT_MEDIUM) * 2;
}

// 底栏内单行文本的行框顶（相对栏顶）：按给定字体行高在 2 行高底栏内垂直居中。
static inline int32_t ui_input_footer_text_offset(uint32_t font_id) {
    int32_t band = ui_input_footer_height();
    int32_t line = gfx_font_line_height(font_id);
    return (band > line) ? (band - line) / 2 : 0;
}

void ui_widget_input_init(Key_Event *key_event, Global_State *global_state, Widget_Input_State *input_state, wchar_t *title_text);
void ui_widget_input_refresh(Key_Event *key_event, Global_State *global_state, Widget_Input_State *input_state);
// 终端模式动态布局（dyn_height==1 时由绘制/键盘 toggle 自动调用，宿主进入终端时也可显式调用）：
// 输入框下沿锚定页脚上沿、高度=clamp(内容行数,1,上限)*行高；日志区上沿钉页眉下沿、下沿接输入框上沿。
// 调用前须保证输入框已完成排版（line_num 有效，见 typeset_line_breaks）。
void ui_widget_input_dyn_layout(Key_Event *key_event, Global_State *global_state, Widget_Input_State *input_state);
// 切换触屏软键盘显隐（文本输入控件固有功能，供 Ctrl+0 组合键与页脚「全键盘」按钮调用）：
// 联动全键盘拼音组字重置，并重新布局文本区为键盘让出/恢复空间。
void ui_widget_input_toggle_softkbd(Key_Event *key_event, Global_State *global_state);
// 切换16键虚拟键盘显隐（文本输入控件固有功能，供页脚「九键」按钮调用）：
// 与触屏软键盘互斥，联动全键盘拼音组字重置，并重新布局文本区为键盘让出/恢复空间。
void ui_widget_input_toggle_grid16(Key_Event *key_event, Global_State *global_state);
// 在文本框的光标位置之后插入/删除一个字符（触屏软键盘及其拼音输入法也会调用）
void insert_char(Widget_Input_State *input_state, wchar_t new_char);
void delete_char(Widget_Input_State *input_state);
int32_t ui_widget_input_event_handler(
    Key_Event *key_event, Global_State *global_state, Widget_Input_State *input_state,
    int32_t prev_focus_state, int32_t current_focus_state, int32_t next_focus_state
);

// 页眉“返回”按钮善后（输入法全状态复位 + 双键盘收起 + 布局恢复，不动文本缓冲区）：
// 控件原生返回路径固有调用；绕过该路径的宿主退出（如控制台退出确认模态框）须显式调用
void ui_widget_input_back_cleanup(Global_State *global_state, Widget_Input_State *input_state);

void ui_widget_menu_init(Key_Event *key_event, Global_State *global_state, Widget_Menu_State *menu_state);
void ui_widget_menu_refresh(Key_Event *key_event, Global_State *global_state, Widget_Menu_State *menu_state);
void ui_widget_menu_draw(Key_Event *key_event, Global_State *global_state, Widget_Menu_State *menu_state);
int32_t ui_widget_menu_event_handler(
    Key_Event *ke, Global_State *gs, Widget_Menu_State *ms,
    int32_t (*menu_item_action_callback)(Key_Event*, Global_State*, Widget_Menu_State*), int32_t prev_focus_state, int32_t current_focus_state
);

void ui_draw_input_buffer(Key_Event *key_event, Global_State *global_state, Widget_Input_State *input_state);
void ui_draw_input_cursor(Key_Event *key_event, Global_State *global_state, Widget_Input_State *input_state);
void ui_draw_input_pinyin(Key_Event *key_event, Global_State *global_state, Widget_Input_State *input_state, uint32_t is_picking);
void ui_draw_input_symbol(Key_Event *key_event, Global_State *global_state, Widget_Input_State *input_state);

void ui_draw_scroll_bar(Key_Event *key_event, Global_State *global_state, int32_t current_line, int32_t line_num, int32_t view_lines, int32_t x, int32_t y, int32_t width, int32_t height);


// ===============================================================================
// 确认模态框（全局复用组件，实现见 ui.c）
//
// 叠加式（overlay）确认框：在当前画面上叠加一层居中对话框，**不接管事件循环**、
// 不做帧缓冲快照。事件语义（何时弹出、哪枚按钮算确认、确认后做什么）由调用方决定，
// 本组件只负责几何、绘制、命中判定与按下反馈——所有确认框（电子核桃控制台退出、
// 灵机 App 退出/删除确认、(native Ui) 的 (Ui.confirm 标题 正文) 等）因此共用同一份
// 视觉与手感，不会各写一套。
//
// 三种形态由 Ui_Confirm_Modal 描述：
//   · 两枚按钮「确认」「留下」（默认）；
//   · 三枚按钮「确认」「后台」「留下」（with_bg=1）；
//   · 可选正文（body 非空）——对话框自动加高一行（单行居中、超宽截断）。
//
// 布局按**相对尺寸**：以 320x240、正文 12px / 标题 16px 为设计基准，所有几何值
// （对话框 200x96、按钮 84/54x30、圆角 8/6、描边 2、行距……）都按基准单位 a 等比
// 换算（a 同时跟随逻辑分辨率与当前字号，见 ui.c 的 ui_confirm_base_unit）。因此
// 480x360 / 480x480 / 640x480 / 960x720 等分辨率及用户改过的字号下，框、按钮与文字
// 保持同一套比例；小屏或超大字号时自动收缩以免越界。文字走语义字号：标题/两按钮 =
// 大号（旧 16px），正文/三按钮 = 中号（旧 12px）。
// ===============================================================================

// 按钮 ID（ui_confirm_modal_hit / _arm 的返回值；UI_CONFIRM_BTN_NONE = 未命中）
#define UI_CONFIRM_BTN_NONE    (0)
#define UI_CONFIRM_BTN_CONFIRM (1) // 「确认」
#define UI_CONFIRM_BTN_STAY    (2) // 「留下」
#define UI_CONFIRM_BTN_BG      (3) // 「后台」（仅 with_bg=1 的三按钮形态）

// 模态框描述（同时承载按下态）。title/body 为**借用指针**（不复制），调用方须保证
// 其在框存续期间有效——通常是静态/全局缓冲。
typedef struct Ui_Confirm_Modal {
    const wchar_t *title; // 标题（NULL 或空串 → 默认“是否退出？”）
    const wchar_t *body;  // 可选正文（NULL 或空串 → 无正文）
    int32_t with_bg;      // 1=三枚按钮「确认」「后台」「留下」；0=两枚「确认」「留下」
    int32_t armed;        // 按下态（UI_CONFIRM_BTN_*，由 _arm 维护；调用方勿手工设置）
} Ui_Confirm_Modal;

// 新弹一个框时调用：设置文案/形态并清掉按下态（否则上一个框的按下色会“带”到新框上）
static inline void ui_confirm_modal_init(Ui_Confirm_Modal *modal,
    const wchar_t *title, const wchar_t *body, int32_t with_bg) {
    modal->title = title;
    modal->body = body;
    modal->with_bg = with_bg;
    modal->armed = UI_CONFIRM_BTN_NONE;
}

// 叠加绘制（幂等：弹出时画一次、按下态变化时重画一次即可）
void ui_confirm_modal_draw(Global_State *global_state, const Ui_Confirm_Modal *modal);

// 命中判定：返回 UI_CONFIRM_BTN_*（NONE = 未命中）。
// 按钮几何随 with_bg 与正文有无而变，故判定一律以同一个 modal 描述为准，
// 保证与绘制严格一致。
int32_t ui_confirm_modal_hit(Global_State *global_state, const Ui_Confirm_Modal *modal,
                             int32_t x, int32_t y);

// ---- 模态框按钮的「按下」反馈 --------------------------------------------------
// 模态框是**叠加式**的：只在弹出时画一次，触屏结算发生在**松手沿**，所以若不额外
// 处理，手指按住的那一刻看不出“到底选中了哪一枚”。调用方在事件循环里每帧报一次
// 当前触点，绘制端据此把对应按钮画成「按下色」（底色调亮一档 + 标签下沉 1px）。
//
// **手势语义与宿主其它按钮一致（app/lib/button.scm 的 (BTN.track) 同款）**：
//   · 按下 → 按住 → 松开，**三下都在同一枚按钮内**才算一次触发；
//   · 按住后把手指拖出按钮 → 立即恢复常态、不再算按下；拖回来又亮；
//   · 按下点不在按钮内（从外面拖进来）→ 不亮，也不会触发。
// 所以高亮的判据就是“现在松手会不会触发”，两者严格同一口径：
//   按下点命中 X 且**当前点**也命中 X。
//
//   touching = 当前是否按着；down_* = 本次手势按下点；cur_* = 当前触点
//   返回 1 = 按下目标变了（调用方应重绘一次模态框；叠加式重绘是幂等的）
int32_t ui_confirm_modal_arm(Global_State *global_state, Ui_Confirm_Modal *modal,
                             int32_t touching,
                             int32_t down_x, int32_t down_y, int32_t cur_x, int32_t cur_y);


// ===============================================================================
// 七段码
// ===============================================================================

void ui_draw_7seg_string(
    Key_Event *key_event, Global_State *global_state,
    int32_t xx, int32_t yy, wchar_t *text,
    uint8_t red, uint8_t green, uint8_t blue,
    float seg_length, float seg_thickness, float digit_gap, int32_t is_shadow,
    int32_t *text_width, int32_t *text_height
);

// 预计算七段码字符串的渲染宽高（不做实际渲染，纯几何计算无需上下文），
// 供实际绘制前计算布局参数（如居中、右对齐等）
void ui_measure_7seg_string(
    wchar_t *text,
    float seg_length, float seg_thickness, float digit_gap,
    int32_t *text_width, int32_t *text_height
);

// 以 (cx, cy) 为中心绘制七段码字符串
void ui_draw_7seg_string_centered(
    Key_Event *key_event, Global_State *global_state,
    int32_t cx, int32_t cy, wchar_t *text,
    uint8_t red, uint8_t green, uint8_t blue,
    float seg_length, float seg_thickness, float digit_gap, int32_t is_shadow,
    int32_t *text_width, int32_t *text_height
);


#ifdef __cplusplus
}
#endif

#endif
