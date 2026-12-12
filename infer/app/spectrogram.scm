;@id=spectrogram
;@title=声谱仪
;@version=2026-12-12
;; ============================================================================
;; 声谱图（Spectrogram）—— 灵机应用程序（Scheme App）
;;
;; 与原 C 版频谱仪（infer/ui_spectrogram.c，已于 2026-11 移除）对齐的 Scheme 重写：麦克风每来一帧
;; 1024 采样（≈23ms），加 Hann 窗 + FFT，把前 294 个频点按对数幅度映射成 0~255
;; 的强度，再按调色板取色、以 2px 高的新行画在画面底部；整屏向上滚动，于是历史
;; 声谱自然保留（瀑布图）。频率轴（顶部，kHz）与时间轴（左侧，秒）每帧重绘。
;;
;; 分工（关键）：**采集在 C 侧**，(native Audio) 提供开麦 / 读一列 / 原始采样 / 电平表，
;;   详见 infer/am_native_Audio.h。FFT 有**两种可选实现**（底部「硬FFT/软FFT」按钮切换，
;;   默认硬 FFT）：
;;     · 硬 FFT = (Audio.read) 在 C 侧做「加窗 + 基2 FFT + 对数映射」，一次调用拿到
;;       一整列（294 个频点）的 0~255 强度。1024 点 FFT 在 C 里只要几十微秒。
;;     · 软 FFT = (Audio.capture) 只交付 1024 个原始采样，加窗/FFT/映射全在 Scheme 里
;;       做（app/lib/fft.scm）。1024 点 = 5120 个蝶形，每次蝶形 4 读 4 写列表 —— 实测
;;       比硬 FFT 慢两三个数量级，列率从 ~43 列/秒掉到十几列/秒。这是本选项存在的
;;       意义：把"该不该用 native 库"的代价摆在明面上（软模式的时间轴会按实际消耗的
;;       音频帧数自动压缩，标尺仍然诚实）。
;;   两种模式的算法逐项对齐（同一 Hann 窗、同一蝶形顺序、同一 log10(mag+1)·80 映射），
;;   同一帧上逐频点的强度**完全一致**（tools/e2e/native/fft_probe.scm 实测 diff=0）。
;;
;; 交互（**全部触屏控件**；宿主不再为触屏派生任何按键事件）：
;;   底部一排 7 枚按钮（通用控件 app/lib/button.scm）：
;;     基准- / 基准+   基准电平（越大越抑制弱信号），按住连发
;;     范围- / 范围+   动态范围（越小对比越强），按住连发
;;     暂停 / 继续     冻结画面（冻结期间仍消费音频，恢复后立刻回到实时）
;;     热力 / 冰蓝 / 灰度   调色板轮换（按钮标签即当前配色，切换时清屏重画）
;;     硬FFT / 软FFT   切换 FFT 实现侧（C 侧 / Scheme 侧，见上）
;;   右上角「退出」（app/lib/exit.scm）：点按 → 全局确认框；硬 A/ESC 同一条路。
;;   「无麦克风」卡片里的「重试」按钮：重新打开麦克风。
;;   实体键盘兜底（桌面/终端）：←/→ 调基准，4/6 调范围，空格暂停，C 换配色，R 重开麦。
;;
;; 节拍与实时性：
;;   16ms 一拍（浏览器 rAF 下 ≈60Hz），但**列率跟着音频走**：(Audio.read) 一次只取
;;   一帧（1024 采样 = 23ms 音频），每拍最多连取 COL_MAX 帧、每帧画一列——于是
;;   43 列/秒全部上屏（浏览器 AudioWorklet 每 2048 采样投递一次，表现为"一拍 0 列 /
;;   一拍 2 列"交替）。时间轴因此是**精确的音频时间**：一列 = fft/rate ≈ 23.2ms，
;;   1 秒 = 43.1 列 = 86px（不是实测 EMA；宿主再慢也只是滚动变慢，比例关系不变）。
;;
;; **任意分辨率 / 任意字号**（2026-12-12 改造）：版面以 **320x240 + 中号 12px / 行高 15**
;;   为设计基准，运行时按「现测的屏尺寸 + 宿主字号档位」现算成屏幕 px（见 layout_init）：
;;     · 设计比例 K = min(max(min(W/320,H/240), 中号px/12), H/240)，几何一律 ×K
;;       （`(u n)` = round(n·K)，下限 1）；
;;     · 字号只取宿主语义**中号** `(Gfx.font_role_px 1)`，版面装不下时收小到 round(12K)；
;;       文字一律走 `Gfx.draw_text_px` / `Gfx.text_width_px`（显式字号），不依赖
;;       `(Gfx.set_font)` 的宿主单例状态，宽度也不再假设「半角 7 / 全角 12」；
;;     · **顶栏 / 底栏（状态条）/ 下排功能按钮高 = 1.6 × 中号行高**（下限：容得下右上角
;;       `「退出」` 按钮），三者等高；栏内文字按**墨迹盒**垂直居中、按钮按矩形居中、
;;       `「退出」` 经 `(EX.set_bar_h 栏高)` 在栏内居中 —— 全落在同一条中轴线上；
;;     · 纵向弹性：三栏高由行高定，频率轴高由墨高定，于是**绘图区（瀑布）吃掉剩下的
;;       全部高度**；每列高度 `ROW_H = 2K` → 各分辨率下历史列数都≈76~78 列（≈1.8s）；
;;     · 横向弹性：时间轴宽 26K、底栏 7 枚按钮等分屏宽、状态条各部件按实测文字宽排开，
;;       绘图区按 `PLOT_W / nbins` 把每个频点**拉伸**到铺满（频率跨度与基准一致）。
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数；没有一元取负 → (- 0 x)；
;;   没有 let/list/map/append；define 只写在模块顶层或 lambda 体顶层（块内不 define）；
;;   cond 每子句只接受单个表达式；/ 与 mod 恒浮点（索引用 Math.floor 收敛）；
;;   while 循环体不是独立词法区域；0 是真值（布尔一律 #t/#f）；'() 是模块级静态槽，
;;   故空表一律 (cdr '(0)) 现造，绝不对 '() 直接 push。
;; ============================================================================

(native Gfx)
(native Touch)
(native Key)
(native Audio)
(native System)
(native String)
(native Math)
(native App)

(import BTN "app/lib/button.scm")   ; 通用按钮控件（圆角底/描边/居中标签/按住高亮/点按）
(import EX "app/lib/exit.scm")      ; 硬 A/ESC 与右上角「退出」按钮 → 全局退出确认框
(import FFT "app/lib/fft.scm")      ; 纯 Scheme 基2 FFT + Hann 窗 + 对数映射（软 FFT 用）

;; ============================================================================
;; 常量：版面（**320x240 + 中号 12px / 行高 15 设计基准** → 任意分辨率 / 任意字号）
;;
;; 下面 D_* 是 320x240 基准下的像素值（= 改造前写死的版面）；真正的屏幕 px 几何由
;; (layout_init) 在启动时与从后台/设置页返回时按「现测的屏尺寸 + 宿主字号」重算，
;; 存在不带 D_ 前缀的模块级变量里（单位一律是**屏幕 px**；设计值 × K = 屏幕 px）。
;; ============================================================================

(define TICK_MS 16)          ; 一拍 16ms（浏览器 rAF ≈60Hz；音频帧 ≈23ms 一列）
(define SAMPLE_RATE 44100)   ; 与 C 版 SP_SAMPLE_RATE 一致（WASM 上 AudioContext 按此建立）

;; ---- 设计基准尺寸（320x240 基准 px）----------------------------------------
(define D_AXIS_H 14)         ; 频率轴带高（顶栏下，放 kHz 刻度）
(define D_PLOT_X0 26)        ; 左侧时间轴宽度
(define D_ROW_H 2)           ; 每列（一帧音频）高度 = C 版 SP_ROW_H
(define D_BINS 294)          ; 每行可绘制的频点数（基准 320 − 26；运行时还受音频可提供数与绘图区宽约束）
(define D_GAP 2)             ; 绘图区与按钮行 / 按钮行与状态条之间的分隔带
(define D_BTN_GAP 2)         ; 底栏 7 枚按钮的问隔
(define D_BTN_MARGIN 3)      ; 底栏按钮行的外边距
(define D_ACC_X 12)          ; 顶栏标题前的强调色竖条
(define D_ACC_W 3)
(define D_ACC_H 12)
(define D_TITLE_X 20)        ; 顶栏标题左端
(define D_STATE_GAP 10)      ; 状态文字与「退出」按钮 / 状态点之间的距离
(define D_READOUT_X 6)       ; 状态条：读数左端
(define D_ITEM_GAP 4)        ; 状态条：读数/波形/「电平」之间的间隔
(define D_WAVE_H 18)         ; 状态条：波形缩略图高
(define D_WAVE_CW 2)         ; 状态条：波形每列宽（= 列间隔）
(define D_RMS_W 86)          ; 状态条：电平表宽
(define D_RMS_H 6)
(define D_RMS_RIGHT 8)       ; 状态条：电平表距右缘
(define D_CARD_X 30)         ; 提示卡片：左右边距
(define D_CARD_W 260)
(define D_CARD_H 112)
(define D_RETRY_W 64)        ; 卡片内「重试」按钮设计宽
(define D_RETRY_H 20)
(define D_RETRY_DY 72)       ; 「重试」在卡片内的纵向偏移

;; ---- 屏幕 px 版面（layout_init 现算；下面的初值 = 320x240 基准）-----------
(define DW 320)              ; 设计基准宽
(define DH 240)              ; 设计基准高
(define SW 320)              ; 屏宽（px）
(define SH 240)              ; 屏高（px）
(define SC 1.0)              ; min(SW/320, SH/240)：共用控件的装饰缩放口径
(define K 1.0)               ; 设计 → 屏幕比例（跟字号走，见 layout_init）
(define PM 12)               ; 中号有效字号（px，全局唯一字号）
(define FIDM 524)            ; 中号字模 id = 512 + PM（GFX_FONT_PX，见 graphics.h）
(define LHM 15)              ; 中号行高（px，宿主字模度量）
(define INKM 11)             ; 中号墨高（基线上高 + 基线下深）
(define GAPM 2)              ; 中号「行框顶 → 墨迹顶」空隙

(define BAR_H 24)            ; 顶栏 / 底栏 / 下排按钮：三栏等高 = round(1.6 × LHM)
(define TOP_H 24)            ; 顶栏高（= BAR_H）
(define STAT_H 24)           ; 底栏（状态条）高（= BAR_H）
(define BTN_H 24)            ; 下排功能按钮高（= BAR_H）
(define TCY 6)               ; 顶栏文字的**墨迹顶**（栏内垂直居中）
(define CYC 12)              ; 顶栏中线（状态点圆心）
(define EXR 56)              ; 右上角「退出」按钮占位宽（EX.btn_w + 10K）

(define AXIS_Y 24)           ; 频率轴带上沿（= 顶栏下）
(define AXIS_H 14)
(define PLOT_X0 26)          ; 左侧时间轴宽度（px）
(define PLOT_Y0 38)          ; 绘图区上沿
(define PLOT_BOTTOM 186)     ; 绘图区下边界（不含）
(define PLOT_W 294)          ; 绘图区宽
(define PLOT_H 148)          ; 绘图区高
(define ROW_H 2)             ; 每列高度（px）
(define ROWS 74)             ; 绘图区可容纳的历史列数
(define GAPB 2)              ; 分隔带高（px）
(define BAR_Y 190)           ; 下排按钮行上沿
(define STAT_Y 216)          ; 底栏上沿

(define BTN_W 43)            ; 下排 7 枚等宽按钮（基准-/基准+/范围-/范围+/暂停/配色/FFT）
(define BTN_GAP 2)
(define BTN_X0 3)
(define BTN_RAD 6)

(define WAVE_X 118)          ; 波形缩略图
(define WAVE_Y 219)
(define WAVE_W 76)
(define WAVE_H 18)
(define WAVE_CW 2)           ; 每列宽（= 列间隔）
(define WAVE_COLS 38)
(define WAVE_STEP 27)        ; 每列取样的采样间隔（= fft_size / 列数）
(define WAVE_STEP2 9)        ; 列内 3 个取样点的间隔
(define RMS_X 226)           ; 电平表
(define RMS_Y 225)
(define RMS_W 86)
(define RMS_H 6)
(define RMS_RAD 3)
(define LBL_X 198)           ; 「电平」标签左端
;; 底栏退让开关（layout_status 现算）：波形缩略图 / 「电平」标签是否还有地方放
(define wave_show 1)
(define lbl_show 1)
;; 底栏实际绘制的读数文本（可能被裁剪到可用宽）
(define lv_show "基准 240")
(define rg_show "范围 300")

(define CARD_X 30)           ; 「无麦克风」卡片 + 卡片内「重试」按钮
(define CARD_Y 60)
(define CARD_W 260)
(define CARD_H 112)
(define CARD_RAD 12)
(define RETRY_X 128)
(define RETRY_Y 132)
(define RETRY_W 64)
(define RETRY_H 20)

;; C 版的电平映射策略（本库只做宽松钳位，策略在 App 侧，见 am_native_Audio.h）
(define LEVEL_BASE_DEFAULT 240)
(define LEVEL_BASE_STEP 8)
(define LEVEL_BASE_MIN 0)
(define LEVEL_BASE_MAX 240)
(define LEVEL_RANGE_DEFAULT 300)
(define LEVEL_RANGE_STEP 16)
(define LEVEL_RANGE_MIN 32)
(define LEVEL_RANGE_MAX 512)

;; 每拍最多画几列：AudioWorklet 每 2048 采样投递一次（= 两帧），故典型情况是
;; "一拍 0 列 / 一拍 2 列"交替。上限 4 足以跟上 43 列/秒的音频速率，又给单拍
;; 绘制成本封顶（每列约 294 次 fill_rect）。
(define COL_MAX 4)

;; 软 FFT 模式：每拍最多"读掉"多少帧（只分析最新那一帧）。
;; 软 FFT 一列要几毫秒到几十毫秒，跟不上 43 列/秒的音频；把积压的帧读掉再画，
;; 延迟才不会随时间增长（代价是丢帧——时间轴按实际消耗的帧数标定，所以仍然诚实）。
(define SOFT_DRAIN_MAX 8)

;; 按住连发（基准/范围的四个按钮）
(define HOLD_DELAY_MS 360)
(define HOLD_REPEAT_MS 110)
(define ADJUST_FLASH_MS 900)      ; 调节后读数高亮的时长

;; 配色（深色主题，与 C 版各 App 同一套观感）
(define BG_R 12)  (define BG_G 16)  (define BG_B 22)
(define CARD_R 27) (define CARD_G 33) (define CARD_B 44)
(define EDGE_R 48) (define EDGE_G 58) (define EDGE_B 74)
(define SUR_R 38)  (define SUR_G 47)  (define SUR_B 61)
(define ACC_R 56)  (define ACC_G 189) (define ACC_B 248)
(define TXT_R 237) (define TXT_G 242) (define TXT_B 249)
(define DIM_R 140) (define DIM_G 152) (define DIM_B 168)
(define TRK_R 52)  (define TRK_G 63)  (define TRK_B 79)
(define AX_R 150)  (define AX_G 150)  (define AX_B 150)     ; 坐标轴文字
(define TICK_R 96) (define TICK_G 96) (define TICK_B 96)    ; 刻度线
(define WAV_R 90)  (define WAV_G 220) (define WAV_B 200)    ; 波形缩略图
(define WRN_R 255) (define WRN_G 178) (define WRN_B 92)     ; 警示（等数据/无麦克风）
(define DAN_R 248) (define DAN_G 113) (define DAN_B 113)    ; 危险（电平削顶）

;; ============================================================================
;; 状态
;; ============================================================================

(define base LEVEL_BASE_DEFAULT)     ; 基准电平（映射域下限）
(define range LEVEL_RANGE_DEFAULT)   ; 动态范围（映射域宽度）
(define pal_mode 0)                  ; 0=热力 1=冰蓝 2=灰度
(define paused #f)                   ; 画面是否冻结
(define mic_ok #f)                   ; 麦克风是否已打开
(define mic_cols 0)                  ; 已画出的列数（0 = 还没收到数据）
(define mic_err #f)                  ; mic_read 报过硬错误
(define mic_open_ms 0)               ; 最近一次开麦的时刻（"等数据"提示用）

(define fft_size 1024)               ; (Audio.info) 的 FFT 点数
(define max_bins 511)                ; (Audio.info) 的可绘制频点数
(define nbins D_BINS)                ; 实际绘制的频点数（= min(设计频点数, max_bins, 绘图区宽)）
(define bin_hz 43.066)               ; 每个频点的频率宽度（Hz）

(define rms 0)                       ; 最新一帧的时域电平 0~255

;; FFT 实现方式：#f = 硬 FFT（C 侧 (Audio.read)，默认）/ #t = 软 FFT（Scheme 侧 fft.scm）
(define soft_fft #f)
(define fftctx (cdr '(0)))           ; 软 FFT 的上下文（首次启用时才建，约 6.5k 个数）

;; 时间轴标定：
;;   hop_ms = 一帧音频的时长（= 1000·fft/rate ≈ 23.2ms），硬 FFT 下一列恒等于一帧；
;;   row_ms = **一列实际代表的音频时长**。软 FFT 跟不上音频时会一次读掉 k 帧只画一列，
;;            于是 row_ms ≈ k·hop_ms —— 时间轴据此压缩，标尺仍然诚实（每像素对应的
;;            音频时间不变，只是"1 秒"占的像素变少）。
;;   注意用**累计平均**（axis_ms / axis_rows）而不是逐列 EMA：软模式下 k 逐列在 1~8
;;   之间跳，逐列 EMA 会让 row_ms 每列抖动 ±15%，于是 "-1s/-2s" 刻度每列都上下跳几像素
;;   （实测用户直接看得出"时间轴一直在跳"）。累计平均只按 1/N 变化 → 刻度稳定收敛，
;;   且 k 的长期均值本来就该是标定值。
(define hop_ms 23.2)
(define row_ms 23.2)
(define axis_ms 0.0)                 ; 累计"这一标定周期代表了多少音频毫秒"
(define axis_rows 0)                 ; 累计"画了多少列"
(define diag_cols 0)                 ; 上一条诊断行时的列数（算实测列率）
(define diag_ms 0)

(define ntick 0)
(define now_ms 0)
(define last_diag 0)
(define timer_id 0)
(define dirty #t)                    ; 需要重画"静态部分"（顶栏/轴/状态条）
(define want_clear #t)               ; 需要清空绘图区（启动/换配色/从覆盖提示恢复）
(define overlay_kind 0)              ; 绘图区当前盖着的提示：0=无 1=等数据 2=无麦克风

;; 按住连发状态（哪一枚按钮正被按住：-1 无；0..5 底部按钮；6 卡片里的「重试」）
(define hold_btn -1)
(define hold_next 0)
(define prev_armed -1)               ; 上一拍的按住序号（高亮变化时立刻重画）

;; 时间戳哨兵一律用 0（不能用负数）：wasm32 上 (System.timestamp) 返回
;; 「纪元毫秒 mod 2^27」≈1.2e8，而 **有符号整数载荷只有 26 位（±6.7e7）**——
;; 做 (- now_ms -100000) 这种减法，结果 1.2e8 装不进有符号载荷，会静默溢出成
;; 未规定值（实测：读数高亮在浏览器里恒亮、呼吸心跳失效，64 位宿主上却一切正常）。
;; 规矩：只对**两个活时间戳**做差（差值小），哨兵用 0 + 显式判 0。
(define adjust_ms 0)                 ; 最近一次调节电平/范围的时刻（读数高亮）
;; 「无麦克风 / 等数据」两态的画面是静止的，但用户需要"还活着"的反馈：顶部状态点做
;; 呼吸闪烁（每 BLINK_MS 重画一次），并顺带让完全静止的场景也有推帧活动。
(define BLINK_MS 400)
(define blink_ms 0)
(define RETRY_MS 6000)               ; 无麦克风时每 6s 自动重试一次开麦
(define retry_ms 0)

;; 读数/状态文本缓存（**不要每列重新 concat**：短串驻留表的开销见 manual §3.4）
(define lv_text "基准 240")
(define rg_text "范围 300")
(define state_text "启动中")
(define pal_names (cons "热力" (cons "冰蓝" (cons "灰度" (cdr '(0))))))

;; 调色板：三套配色各自三条 256 元列表（R/G/B），启动时建好；切换只换指针
(define cur_r (cdr '(0)))
(define cur_g (cdr '(0)))
(define cur_b (cdr '(0)))
(define pals (cdr '(0)))

;; ============================================================================
;; 通用小工具
;; ============================================================================

(define clamp
  (lambda (v lo hi)
    (if (< v lo) lo (if (> v hi) hi v))))

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))

;; ---- 版面：设计 px → 屏幕 px -----------------------------------------------
;; 尺寸/厚度一律 ×K（下限 1，0 仍为 0）；坐标必须整数（填充与文本偏移都要 int）。
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (Math.round (* n K))))))

;; ---- 文本度量与绘制 --------------------------------------------------------
;; 文字一律用**显式字号**（_px 系列），与 (Gfx.set_font) 的宿主单例状态无关：
;; 「退出」/底栏按钮控件会改那个单例，靠它排版会串扰。
;; (Gfx.draw_text_px) 的 y 是**墨迹顶**（宿主已把行框顶空隙补偿掉，见 am_native_Gfx.c
;; 的 native_text_top_gap），因此“在高度 h 的带上垂直居中”就写成 (h − 墨高)/2。
(define tw (lambda (s) (Gfx.text_width_px PM s)))       ; 中号文本宽（px）
(define dt (lambda (s x y r g b) (Gfx.draw_text_px PM s x y r g b)))
(define dtr (lambda (s right y r g b) (dt s (- right (tw s)) y r g b)))
;; dtc：以 (cx, cy) 为**墨迹中心**画一行（cy − 墨高/2 即墨迹顶）
(define dtc
  (lambda (s cx cy r g b)
    (dt s (- cx (Math.floor (/ (tw s) 2))) (- cy (Math.floor (/ INKM 2))) r g b)))

;; 字模度量：行高 / 墨高（基线上高+下深）/ 「行框顶 → 墨迹顶」空隙。
;; 一律向宿主要，不写死 15/11/2 —— 字号与字体（预置点阵/矢量）变了版面也能跟上。
(define line_h_of
  (lambda (fid fb)
    (define fi (Gfx.font_info fid))
    (if (list? fi) (max2 (Math.round (get_item fi 2)) 1) fb)))
(define ink_h_of
  (lambda (fid fb)
    (define gm (Gfx.glyph_metrics fid 20013))   ;; U+4E2D「中」
    (if (list? gm) (max2 (Math.round (+ (get_item gm 1) (get_item gm 2))) 1) fb)))
(define gap_of
  (lambda (fid fb)
    (define fi (Gfx.font_info fid))
    (define gm (Gfx.glyph_metrics fid 20013))
    (if (if (list? fi) (list? gm) #f)
        (max2 (- (Math.round (get_item fi 3)) (Math.round (get_item gm 1))) 0)
        fb)))

;; 按像素宽裁剪（放得下就原样返回，否则以「…」收尾）：逐字取实测步进
(define clip_px
  (lambda (s maxw)
    (define n (String.length s))
    (define i 0)
    (define w 0)
    (define cw 0)
    (define ell 0)
    (define stop 0)
    (define cut -1)
    (set! ell (tw "…"))
    (if (<= (tw s) maxw)
        s
        {
          (while (and (< i n) (== stop 0))
            {
              (set! cw (tw (String.charAt s i)))
              (if (> (+ (+ w cw) ell) maxw)
                  { (set! cut i) (set! stop 1) }
                  { (set! w (+ w cw)) (set! i (+ i 1)) })
            })
          (if (< cut 0)
              s
              (if (== cut 0) "…" (String.concat (String.slice s 0 cut) "…")))
        })))

;; ============================================================================
;; 调色板（0~255 强度 → RGB；热力配色与原 C 版 ui_spectrogram.c 逐段一致）
;; ============================================================================

(define pal_heat
  (lambda (i)
    (cond ((< i 64) (cons 0 (cons 0 (cons (* i 4) (cdr '(0))))))
          ((< i 128) (cons 0 (cons (* (- i 64) 4) (cons 255 (cdr '(0))))))
          ((< i 192) (cons (* (- i 128) 4) (cons 255
                       (cons (- 255 (* (- i 128) 4)) (cdr '(0))))))
          (else (cons 255 (cons (- 255 (* (- i 192) 4)) (cons 0 (cdr '(0)))))))))

(define pal_ice
  (lambda (i)
    (cond ((< i 64) (cons 0 (cons (Math.floor (/ (* i 48) 64))
                       (cons (+ 8 (Math.floor (/ (* i 132) 64))) (cdr '(0))))))
          ((< i 128) (cons 0 (cons (+ 48 (Math.floor (/ (* (- i 64) 92) 64)))
                       (cons (+ 140 (Math.floor (/ (* (- i 64) 80) 64))) (cdr '(0))))))
          ((< i 192) (cons (Math.floor (/ (* (- i 128) 120) 64))
                       (cons (+ 140 (Math.floor (/ (* (- i 128) 70) 64)))
                       (cons (+ 220 (Math.floor (/ (* (- i 128) 30) 64))) (cdr '(0))))))
          (else (cons (+ 120 (Math.floor (/ (* (- i 192) 135) 63)))
                (cons (+ 210 (Math.floor (/ (* (- i 192) 45) 63)))
                (cons (+ 250 (Math.floor (/ (* (- i 192) 5) 63))) (cdr '(0)))))))))

(define pal_gray
  (lambda (i)
    (cons i (cons i (cons i (cdr '(0)))))))

;; 建一套配色：(R 列表 G 列表 B 列表)
(define build_pal
  (lambda (mode)
    (define r (cdr '(0)))
    (define g (cdr '(0)))
    (define b (cdr '(0)))
    (define i 0)
    (define c (cdr '(0)))
    (while (< i 256)
      {
        (if (== mode 0) (set! c (pal_heat i)) #f)
        (if (== mode 1) (set! c (pal_ice i)) #f)
        (if (== mode 2) (set! c (pal_gray i)) #f)
        (push r (get_item c 0))
        (push g (get_item c 1))
        (push b (get_item c 2))
        (set! i (+ i 1))
      })
    (cons r (cons g (cons b (cdr '(0)))))))

(define build_all_pals
  (lambda ()
    (set! pals (cdr '(0)))
    (push pals (build_pal 0))
    (push pals (build_pal 1))
    (push pals (build_pal 2))
    (select_pal 0)))

;; 切换到第 mode 套配色（只换指针，不重建）
(define select_pal
  (lambda (mode)
    (define p (cdr '(0)))
    (set! pal_mode mode)
    (set! p (get_item pals mode))
    (set! cur_r (get_item p 0))
    (set! cur_g (get_item p 1))
    (set! cur_b (get_item p 2))
    (BTN.set_label b_pal (get_item pal_names mode))
    (set! want_clear #t)
    (set! dirty #t)))

;; ============================================================================
;; 文本缓存（读数/状态；只在值变化时重建）
;; ============================================================================

(define refresh_readout
  (lambda ()
    (set! lv_text (String.concat "基准 " (String.atom_to_string base)))
    (set! rg_text (String.concat "范围 " (String.atom_to_string range)))
    ;; 读数位数/字宽变了，底栏的波形缩略图位置需重排（重叠/留白都会显眼）
    (layout_status)))

(define refresh_state
  (lambda ()
    (define s "")
    (if mic_err
        (set! s "麦克风错误")
        (if (not mic_ok)
            (set! s "无麦克风")
            (if paused
                (set! s "已暂停")
                (if (== mic_cols 0) (set! s "等待数据") (set! s "实时")))))
    (set! state_text s)))

;; ============================================================================
;; 音频：开麦 / 关麦 / 电平与范围
;; ============================================================================

(define apply_level
  (lambda (b r)
    (define nb 0)
    (define nr 0)
    (set! nb (Math.floor (clamp b LEVEL_BASE_MIN LEVEL_BASE_MAX)))
    (set! nr (Math.floor (clamp r LEVEL_RANGE_MIN LEVEL_RANGE_MAX)))
    (if (or (not (== nb base)) (not (== nr range)))
        {
          (set! base nb)
          (set! range nr)
          (Audio.set_level base range)
          (refresh_readout)
          (set! adjust_ms now_ms)
          (set! dirty #t)
        }
        #f)))

(define open_mic
  (lambda ()
    (Audio.close)
    (set! mic_cols 0)
    (set! mic_err #f)
    (set! mic_ok (Audio.open SAMPLE_RATE))
    (set! mic_open_ms now_ms)
    (set! retry_ms now_ms)
    (reset_axis)
    (BTN.reset b_retry)
    (refresh_state)
    (set! overlay_kind (if mic_ok 1 2))
    (set! want_clear #t)
    (set! dirty #t)
    (display "[spectrogram] open=") (display mic_ok)
    (display " info=") (display (Audio.info))
    (newline)))

;; 后台恢复：宿主可能已把音频设备交给别的 App（或页面重建了 AudioContext），
;; 关掉再按原采样率重开；画面整体重画（挂起期间画面归别人）。
;; 顺带重排版面：用户可能先去设置页改了字号/分辨率再回来（(EX.on_resume) 不登记，
;; 因为本 App 自己的 tick 已经先取走了 (App.resumed)）。
(define on_resume
  (lambda ()
    (define was_ok mic_ok)
    (layout_init)
    (style_all_btns)
    (refresh_readout)
    (Audio.close)
    (set! mic_ok (Audio.open SAMPLE_RATE))
    (set! mic_err #f)
    (set! mic_cols 0)
    (set! mic_open_ms now_ms)
    (reset_axis)
    (refresh_state)
    (set! overlay_kind (if mic_ok 1 2))
    (set! want_clear #t)
    (set! dirty #t)
    (display "[spectrogram] resume was=") (display was_ok)
    (display " now=") (display mic_ok) (newline)))

;; ============================================================================
;; 按钮（通用控件；7 枚底部 + 卡片里的「重试」）
;; ============================================================================

(define b_base_dn (BTN.make "基准-" (+ BTN_X0 (* 0 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H))
(define b_base_up (BTN.make "基准+" (+ BTN_X0 (* 1 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H))
(define b_rng_dn  (BTN.make "范围-" (+ BTN_X0 (* 2 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H))
(define b_rng_up  (BTN.make "范围+" (+ BTN_X0 (* 3 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H))
(define b_pause   (BTN.make "暂停"  (+ BTN_X0 (* 4 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H))
(define b_pal     (BTN.make "热力"  (+ BTN_X0 (* 5 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H))
(define b_fft     (BTN.make "硬FFT" (+ BTN_X0 (* 6 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H))
(define b_retry   (BTN.make "重试"  128 132 64 20))

;; 统一按钮外观（深色底 + 1px 描边 + 显式 px 字模 + 强调色按下底）
(define style_btn
  (lambda (b)
    {
      (BTN.set_font b FIDM)
      (BTN.set_text_color b 228 233 240)
      (BTN.set_bg b SUR_R SUR_G SUR_B)
      (BTN.set_active_bg b 116 172 226)
      (BTN.set_radius b BTN_RAD)
      (BTN.set_border b EDGE_R EDGE_G EDGE_B)
    }))

(define style_all_btns
  (lambda ()
    {
      (style_btn b_base_dn) (style_btn b_base_up)
      (style_btn b_rng_dn)  (style_btn b_rng_up)
      (style_btn b_pause)   (style_btn b_pal)
      (style_btn b_fft)
      (style_btn b_retry)
      (BTN.set_active_bg b_retry 116 172 226)
    }))

;; 切换 FFT 实现方式（硬=C 侧 / 软=Scheme 侧）。两种模式的算法逐项对齐，
;; 差别只在"算得快不快"：软模式列率会明显下降（时间轴自动压缩）。
;; 切换时清屏重画——两种实现的浮点末位有差，混在同一张瀑布里没有意义。
(define toggle_fft
  (lambda ()
    (if soft_fft
        { (set! soft_fft #f)
          (BTN.set_label b_fft "硬FFT")
          (set! row_ms hop_ms)
          (set! want_clear #t)
          (set! dirty #t) }
        {
          (if (null? fftctx) (set! fftctx (FFT.make fft_size)) #f)
          (if (null? fftctx)
              {
                (display "[spectrogram] soft fft unavailable") (newline)
              }
              {
                (set! soft_fft #t)
                (BTN.set_label b_fft "软FFT")
                (reset_axis)
                (set! want_clear #t)
                (set! dirty #t)
              })
        })
    (display "[spectrogram] fft=") (display (if soft_fft "soft" "hard")) (newline)))

;; 一枚按钮"生效"时的动作
;;（idx：0 基准- 1 基准+ 2 范围- 3 范围+ 4 暂停 5 配色 6 FFT 7 重试）
(define act
  (lambda (idx)
    (if (== idx 0) (apply_level (- base LEVEL_BASE_STEP) range) #f)
    (if (== idx 1) (apply_level (+ base LEVEL_BASE_STEP) range) #f)
    (if (== idx 2) (apply_level base (- range LEVEL_RANGE_STEP)) #f)
    (if (== idx 3) (apply_level base (+ range LEVEL_RANGE_STEP)) #f)
    (if (== idx 4)
        {
          (set! paused (if paused #f #t))
          (BTN.set_label b_pause (if paused "继续" "暂停"))
          (refresh_state)
          (set! dirty #t)
          (display "[spectrogram] paused=") (display paused) (newline)
        }
        #f)
    (if (== idx 5)
        {
          (select_pal (Math.floor (mod (+ pal_mode 1) 3)))
          (display "[spectrogram] palette=") (display pal_mode) (newline)
        }
        #f)
    (if (== idx 6) (toggle_fft) #f)
    (if (== idx 7) (open_mic) #f)))

;; 哪一枚按钮正被按住（-1 = 没有）。只取电平，不改边沿。
(define armed_idx
  (lambda ()
    (define idx -1)
    (if (BTN.armed b_base_dn) (set! idx 0) #f)
    (if (BTN.armed b_base_up) (set! idx 1) #f)
    (if (BTN.armed b_rng_dn)  (set! idx 2) #f)
    (if (BTN.armed b_rng_up)  (set! idx 3) #f)
    (if (BTN.armed b_pause)   (set! idx 4) #f)
    (if (BTN.armed b_pal)     (set! idx 5) #f)
    (if (BTN.armed b_fft)     (set! idx 6) #f)
    (if (not mic_ok) (if (BTN.armed b_retry) (set! idx 7) #f) #f)
    idx))

;; 每拍一次：先让控件消费触屏边沿（点按在控件内部结算），再按"按住"驱动连发。
(define handle_buttons
  (lambda ()
    (define idx -1)
    (BTN.track b_base_dn)
    (BTN.track b_base_up)
    (BTN.track b_rng_dn)
    (BTN.track b_rng_up)
    (BTN.track b_pause)
    (BTN.track b_pal)
    (BTN.track b_fft)
    (if (not mic_ok) (BTN.track b_retry) #f)
    (set! idx (armed_idx))
    ;; 按住/松手会改变按钮高亮：暂停态下没有新列可画，必须由这里触发一次重画，
    ;; 否则最后画在屏上的是"按下色"，松手后高亮会一直卡住（实测）。
    (if (not (== idx prev_armed)) (set! dirty #t) #f)
    (set! prev_armed idx)
    (if (< idx 0)
        (set! hold_btn -1)
        (if (not (== idx hold_btn))
            {
              ;; 按下沿：立即生效一次；基准/范围类按钮进入连发倒计时
              (set! hold_btn idx)
              (act idx)
              (set! hold_next (+ now_ms HOLD_DELAY_MS))
            }
            (if (and (< idx 4) (>= now_ms hold_next))
                {
                  (act idx)
                  (set! hold_next (+ now_ms HOLD_REPEAT_MS))
                }
                #f)))))

;; ============================================================================
;; 键盘兜底（实体键盘；触屏优先，键码同 hal_key.h 的 NANO_KEY_*）
;; ============================================================================

(define handle_key
  (lambda (k)
    (if (== k 3) (apply_level (- base LEVEL_BASE_STEP) range) #f)      ; ←
    (if (== k 4) (apply_level (+ base LEVEL_BASE_STEP) range) #f)      ; →
    (if (or (== k 52) (== k 2)) (apply_level base (- range LEVEL_RANGE_STEP)) #f)  ; '4'/↓
    (if (or (== k 54) (== k 1)) (apply_level base (+ range LEVEL_RANGE_STEP)) #f)  ; '6'/↑
    (if (or (== k 32) (== k 13)) (act 4) #f)                          ; 空格/回车 = 暂停
    (if (or (== k 99) (== k 67)) (act 5) #f)                          ; 'c'/'C' = 换配色
    (if (or (== k 102) (== k 70)) (act 6) #f)                         ; 'f'/'F' = 硬/软 FFT
    (if (or (== k 114) (== k 82)) (open_mic) #f)))                    ; 'r'/'R' = 重开麦

(define handle_keys
  (lambda ()
    (define k 0)
    (set! k (Key.take_press))
    (while (> k 0)
      { (handle_key k) (set! k (Key.take_press)) })))

;; ============================================================================
;; 版面计算（屏尺寸 + 宿主字号 → 全部几何量；单位一律是**屏幕 px**）
;;
;; 量出来的相对比例（320x240 + 中号 12px / 行高 15 基准）：
;;   顶栏 = 底栏 = 下排按钮高 = round(1.6 × 中号行高)（基准 24；「退出」按钮更高时取按钮高），
;;     三栏等高、栏内文字/按钮/状态点/「退出」全在同一条中轴线上；
;;   顶栏内：强调色竖条 3×12 @x=12、标题 x=20、状态文字右对齐到「退出」左侧（间距 10K）、
;;           状态点圆心 (sx−10, 栏中线)、半径 3K；
;;   频率轴带 = 14 高（顶栏下）：刻度 1×2、标签墨迹在带内居中、
;;           标签 x = 频点位置（0/2k/…/12k 与基准频率跨度一致）；
;;   时间轴条 = 左侧 26 宽：4×1 刻度 + 「-Ns」标签（墨迹中心对齐刻度）、「0s」贴绘图区下沿；
;;   绘图区 = 轴带之下、按钮行之上（中间 2K 分隔带），吃掉全部剩余高度；
;;           每列高 2K、频点数 294 → 各分辨率下历史都≈76 列（≈1.8s）；
;;   下排 7 枚按钮 = 等分屏宽（外边距 3K、间隔 2K），高 1.6 行高、圆角 6K；
;;   底栏：读数 x=6K → 波形缩略图（宽 76K、高 18K、列宽 2K）→「电平」→ 电平表（86K×6K，贴右缘 8K）。
;; 多出来的纵向空间全部给绘图区（480x480 → 115 列），横向由绘图区/按钮行铺满。
;; ============================================================================

;; ----------------------------------------------------------------------------
;; 下排 7 枚按钮：等分屏宽，高 = 栏高（= 1.6 × 行高），字模走显式 px（FIDM）
;; ----------------------------------------------------------------------------
(define place_floor_buttons
  (lambda ()
    {
      (BTN.set_rect b_base_dn (+ BTN_X0 (* 0 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H)
      (BTN.set_rect b_base_up (+ BTN_X0 (* 1 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H)
      (BTN.set_rect b_rng_dn  (+ BTN_X0 (* 2 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H)
      (BTN.set_rect b_rng_up  (+ BTN_X0 (* 3 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H)
      (BTN.set_rect b_pause   (+ BTN_X0 (* 4 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H)
      (BTN.set_rect b_pal     (+ BTN_X0 (* 5 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H)
      (BTN.set_rect b_fft     (+ BTN_X0 (* 6 (+ BTN_W BTN_GAP))) BAR_Y BTN_W BTN_H)
      (BTN.set_radius b_base_dn BTN_RAD) (BTN.set_radius b_base_up BTN_RAD)
      (BTN.set_radius b_rng_dn BTN_RAD)  (BTN.set_radius b_rng_up BTN_RAD)
      (BTN.set_radius b_pause BTN_RAD)   (BTN.set_radius b_pal BTN_RAD)
      (BTN.set_radius b_fft BTN_RAD)
      ;; 标签字模：显式 px（不用语义档位 1——那是宿主单例口径，也在本 App 被收小）
      (BTN.set_font b_base_dn FIDM) (BTN.set_font b_base_up FIDM)
      (BTN.set_font b_rng_dn FIDM)  (BTN.set_font b_rng_up FIDM)
      (BTN.set_font b_pause FIDM)   (BTN.set_font b_pal FIDM)
      (BTN.set_font b_fft FIDM)     (BTN.set_font b_retry FIDM)
      #t }))

;; ----------------------------------------------------------------------------
;; 底栏（状态条）内的部件排布：读数 → 波形缩略图 → 「电平」+ 电平表
;; 宽度全部按**实测文字宽**串起来（换字体/换字号/读数位数变化都不会重叠）；
;; 放不下时按「顺序退让」：① 收窄电平表（下限 48K）→ ② 去掉「电平」标签
;; → ③ 收起波形缩略图 → ④ 裁剪读数文字。任何字号/分辨率下都不会相互压字。
;; ----------------------------------------------------------------------------
(define layout_status
  (lambda ()
    (define tx0 0)
    (define gap 0)
    (define colw 0)
    (define right 0)
    (define avail 0)
    (define wave_min 0)
    (define met 0)
    (define lblpart 0)
    (define text_room 0)
    (define lvw 0)
    (define rgw 0)
    {
      (set! tx0 (u D_READOUT_X))
      (set! gap (u D_ITEM_GAP))
      (set! colw (max2 1 (u D_WAVE_CW)))
      (set! right (- SW (u D_RMS_RIGHT)))
      (set! RMS_H (max2 2 (u D_RMS_H)))
      (set! RMS_RAD (max2 1 (u 3)))
      (set! RMS_Y (+ STAT_Y (max2 0 (Math.floor (/ (- STAT_H RMS_H) 2)))))
      (set! WAVE_H (max2 (u 6) (min2 (u D_WAVE_H) (- STAT_H (* 2 (u 3))))))
      (set! WAVE_Y (+ STAT_Y (max2 0 (Math.floor (/ (- STAT_H WAVE_H) 2)))))
      (set! wave_min (max2 (u 16) (* 8 colw)))
      (set! lbl_show 1)
      (set! wave_show 1)
      (set! lv_show lv_text)
      (set! rg_show rg_text)
      ;; avail = 扣除读数段之后，留给「波形 + 间隔 + 电平标签 + 间隔 + 电平表」的宽
      (set! avail (- (- right tx0)
                     (+ (+ (+ (tw lv_show) gap) (+ (tw rg_show) gap)) gap)))
      ;; ① 电平表：设计宽 → 按需收窄（下限 48K）
      (set! met (u D_RMS_W))
      (set! lblpart (+ (tw "电平") gap))
      (if (< (- (- avail lblpart) met) wave_min)
          (set! met (max2 (u 48) (- (- avail lblpart) wave_min)))
          #f)
      ;; ② 仍不够：去掉「电平」标签
      (if (< (- (- avail lblpart) met) wave_min)
          { (set! lbl_show 0) (set! lblpart 0) }
          #f)
      ;; ③ 仍不够：收起波形缩略图（读数与电平表优先）
      (if (< (- avail met) (* 2 colw))
          (set! wave_show 0)
          #f)
      ;; ④ 连读数都放不下（极端字号 / 窄屏）：先收右读数、再收左读数
      (set! text_room (- (- (- (- right tx0) lblpart) met) gap))
      (if (<= (+ (+ (tw lv_show) gap) (tw rg_show)) text_room)
          #f
          {
            (set! rg_show (clip_px rg_show (max2 8 (- (- text_room (tw lv_show)) gap))))
            (if (<= (+ (+ (tw lv_show) gap) (tw rg_show)) text_room)
                #f
                (set! lv_show (clip_px lv_show (max2 8 (- text_room (tw rg_show))))) )
          })
      ;; 定稿：读数、波形、标签、电平表
      (set! lvw (tw lv_show))
      (set! rgw (tw rg_show))
      (set! RMS_W met)
      (set! RMS_X (max2 0 (- right met)))
      (set! LBL_X (- (- RMS_X gap) (tw "电平")))
      (set! WAVE_X (+ (+ (+ tx0 lvw) gap) (+ rgw gap)))
      (set! WAVE_W (max2 0 (- (- LBL_X gap) WAVE_X)))
      (set! WAVE_CW colw)
      (set! WAVE_COLS (if (== wave_show 1) (Math.floor (/ WAVE_W colw)) 0))
      (if (< WAVE_COLS 4)
          { (set! wave_show 0) (set! WAVE_COLS 0) (set! WAVE_W 0) }
          #f)
      (set! WAVE_STEP (max2 1 (Math.round (/ fft_size (max2 WAVE_COLS 1)))))
      (set! WAVE_STEP2 (max2 1 (Math.round (/ WAVE_STEP 3))))
      #t }))

;; 每行实际绘制的频点数：设计跨度（294）与音频可提供数、绘图区像素宽取小。
;; 频率跨度在所有分辨率下与基准一致（多出来的像素把每个频点**拉伸**开），
;; 因此频率轴刻度（0/2k/…/12k）的物理含义不变。
(define compute_bins
  (lambda ()
    (define n 0)
    (set! n (Math.floor (min2 D_BINS max_bins)))
    (set! n (Math.floor (min2 n (max2 PLOT_W 1))))
    (if (< n 1) (set! n 1) #f)
    (set! nbins n)
    #t))

(define layout_init
  (lambda ()
    (define kx 0.0)
    (define ky 0.0)
    (define pxm 12)
    {
      ;; ---- ① 屏尺寸、设计比例 K、有效字号与字模度量 ----
      (set! SW (Gfx.width))
      (set! SH (Gfx.height))
      (if (< SW 1) (set! SW DW) #f)
      (if (< SH 1) (set! SH DH) #f)
      (set! kx (/ (* 1.0 SW) (* 1.0 DW)))
      (set! ky (/ (* 1.0 SH) (* 1.0 DH)))
      (set! SC (min2 kx ky))
      (set! pxm (max2 (Math.round (Gfx.font_role_px 1)) 8))
      ;; K：分辨率比例优先；字号比它大时版面跟着字长；但设计高 240 必须放得下（K ≤ SH/240）
      (set! K (min2 (max2 (min2 kx ky) (/ (* 1.0 pxm) 12.0)) ky))
      (if (< K 0.35) (set! K 0.35) #f)
      ;; 有效字号：宿主字号 ≤ 设计字号 × K 就用宿主的；否则收小到版面装得下
      (set! PM (max2 (min2 pxm (max2 (Math.round (* 12.0 K)) 8)) 8))
      (set! FIDM (+ 512 PM))
      (set! LHM (line_h_of FIDM 15))
      (set! INKM (ink_h_of FIDM 11))
      (set! GAPM (gap_of FIDM 2))

      ;; ---- ② 三个等高栏：顶栏 / 底栏 / 下排按钮高 = round(1.6 × 中号行高) ----
      ;; 先 (EX.set_bar_h 0) 让 exit.scm 用**当前字号**重算按钮几何（拿到 EX.btn_h），
      ;; 再定栏高，最后 (EX.set_bar_h BAR_H) 让「退出」按钮在栏内垂直居中。
      (EX.set_bar_h 0)
      (set! BAR_H (max2 (Math.round (* 1.6 LHM)) EX.btn_h))
      (set! TOP_H BAR_H)
      (set! STAT_H BAR_H)
      (set! BTN_H BAR_H)
      (set! EXR (+ EX.btn_w (u D_STATE_GAP)))
      (set! TCY (max2 0 (Math.floor (/ (- TOP_H INKM) 2))))
      (set! CYC (Math.floor (/ TOP_H 2)))
      (EX.set_bar_h BAR_H)

      ;; ---- ③ 纵向：频率轴带 / 绘图区 / 按钮行 / 底栏 ----
      (set! AXIS_Y TOP_H)
      (set! AXIS_H (max2 (u D_AXIS_H) (+ INKM (u 4))))
      (set! PLOT_X0 (max2 (u D_PLOT_X0) 14))
      (set! PLOT_Y0 (+ AXIS_Y AXIS_H))
      (set! STAT_Y (- SH STAT_H))
      (set! GAPB (max2 1 (u D_GAP)))
      (set! BAR_Y (- (- STAT_Y GAPB) BTN_H))
      (set! PLOT_BOTTOM (- BAR_Y GAPB))
      (set! PLOT_W (max2 (- SW PLOT_X0) 8))
      (set! PLOT_H (max2 (- PLOT_BOTTOM PLOT_Y0) 1))
      (set! ROW_H (max2 1 (u D_ROW_H)))
      ;; 极端组合（小屏 + 大字号）下宁可让列变矮，也要保证至少 4 列历史
      (if (< PLOT_H (* 4 ROW_H))
          (set! ROW_H (max2 1 (Math.floor (/ PLOT_H 4))))
          #f)
      (set! ROWS (max2 1 (Math.floor (/ PLOT_H ROW_H))))

      ;; ---- ④ 横向：下排 7 枚按钮（等分屏宽）与卡片里的「重试」----
      (set! BTN_GAP (max2 1 (u D_BTN_GAP)))
      (set! BTN_W (max2 8 (Math.floor (/ (- (- SW (* 2 (u D_BTN_MARGIN)))
                                            (* 6 BTN_GAP)) 7))))
      (set! BTN_X0 (max2 0 (Math.floor (/ (- SW (+ (* 7 BTN_W) (* 6 BTN_GAP))) 2))))
      (set! BTN_RAD (max2 2 (u 6)))
      (place_floor_buttons)
      (set! RETRY_W (max2 (u D_RETRY_W) (+ (tw "重试") (u 16))))
      (set! RETRY_W (min2 RETRY_W (max2 (- SW (u 8)) 16)))
      (set! RETRY_H (max2 (u D_RETRY_H) (+ LHM (u 4))))
      (set! RETRY_X (max2 0 (Math.floor (/ (- SW RETRY_W) 2))))

      ;; ---- ⑤ 提示卡片（无麦克风）：在绘图区内居中 ----
      (set! CARD_W (max2 (min2 (u D_CARD_W) (- SW (* 2 (u D_CARD_X)))) (u 120)))
      (set! CARD_X (max2 0 (Math.floor (/ (- SW CARD_W) 2))))
      (set! CARD_H (max2 (u D_CARD_H) (+ (+ (u D_RETRY_DY) RETRY_H) (u 12))))
      (if (> CARD_H PLOT_H) (set! CARD_H PLOT_H) #f)
      (set! CARD_Y (+ PLOT_Y0 (max2 0 (Math.floor (/ (- PLOT_H CARD_H) 2)))))
      (set! CARD_RAD (max2 2 (u 12)))
      (set! RETRY_Y (+ CARD_Y (u D_RETRY_DY)))
      (if (> (+ RETRY_Y RETRY_H) (- (+ CARD_Y CARD_H) (u 6)))
          (set! RETRY_Y (max2 CARD_Y (- (- (+ CARD_Y CARD_H) (u 6)) RETRY_H)))
          #f)
      (BTN.set_rect b_retry RETRY_X RETRY_Y RETRY_W RETRY_H)
      (BTN.set_radius b_retry BTN_RAD)

      ;; ---- ⑥ 底栏部件与频点数 ----
      (layout_status)
      (compute_bins)
      (diag_layout)
      #t }))

;; 版面诊断行（e2e 探针据此断言，不必自己重算公式；每次 layout_init 一条）
(define diag_layout
  (lambda ()
    {
      (display "[spectrogram] layout screen=") (display SW) (display "x") (display SH)
      (display " k=") (display (Math.to_fixed K 3))
      (display " sc=") (display (Math.to_fixed SC 3))
      (display " pm=") (display PM)
      (display " lhm=") (display LHM) (display " inkm=") (display INKM)
      (display " gapm=") (display GAPM)
      (display " bar=") (display BAR_H)
      (display " top=") (display TOP_H) (display " tcy=") (display TCY)
      (display " cyc=") (display CYC)
      (display " exw=") (display EX.btn_w) (display " exh=") (display EX.btn_h)
      (display " exr=") (display EXR)
      (display " axis=") (display AXIS_Y) (display ",") (display AXIS_H)
      (display " plot=") (display PLOT_X0) (display ",") (display PLOT_Y0)
      (display ",") (display PLOT_W) (display ",") (display PLOT_H)
      (display ",") (display PLOT_BOTTOM)
      (display " row=") (display ROW_H) (display " rows=") (display ROWS)
      (display " bins=") (display nbins)
      (display " btn=") (display BTN_X0) (display ",") (display BAR_Y)
      (display ",") (display BTN_W) (display ",") (display BTN_H)
      (display ",") (display BTN_GAP)
      (display " stat=") (display STAT_Y) (display ",") (display STAT_H)
      (display " gap=") (display GAPB)
      (display " readout=") (display (u D_READOUT_X))
      (display " wave=") (display WAVE_X) (display ",") (display WAVE_Y)
      (display ",") (display WAVE_W) (display ",") (display WAVE_H)
      (display ",") (display WAVE_COLS)
      (display " rms=") (display RMS_X) (display ",") (display RMS_Y)
      (display ",") (display RMS_W) (display ",") (display RMS_H)
      (display " card=") (display CARD_X) (display ",") (display CARD_Y)
      (display ",") (display CARD_W) (display ",") (display CARD_H)
      (display " retry=") (display RETRY_X) (display ",") (display RETRY_Y)
      (display ",") (display RETRY_W) (display ",") (display RETRY_H)
      (newline)
      #t }))

;; ============================================================================
;; 绘制：静态部件（顶栏 / 频率轴 / 时间轴 / 状态条）
;; ============================================================================

(define draw_top
  (lambda ()
    (define sr 255) (define sg 255) (define sb 255)
    (define sx 0)
    (define sw_ok 0)
    (define accw 0)
    (define acch 0)
    (define stxt "")
    (define avail 0)
    (define title_end 0)
    (Gfx.fill_rect 0 0 SW TOP_H BG_R BG_G BG_B)
    (Gfx.fill_rect 0 TOP_H SW (max2 1 (u 1)) EDGE_R EDGE_G EDGE_B)
    ;; 标题前的强调色竖条：在栏内垂直居中（高 = max(12K, 墨高)）
    (set! accw (max2 2 (u D_ACC_W)))
    (set! acch (max2 (u D_ACC_H) INKM))
    (Gfx.fill_rect (u D_ACC_X) (max2 0 (Math.floor (/ (- TOP_H acch) 2)))
                   accw acch ACC_R ACC_G ACC_B)
    (dt "声谱图" (u D_TITLE_X) TCY TXT_R TXT_G TXT_B)
    (set! title_end (+ (u D_TITLE_X) (tw "声谱图")))
    ;; 状态文字右对齐到「退出」按钮左侧；左边一颗状态点
    (if (== state_text "实时")
        { (set! sr ACC_R) (set! sg ACC_G) (set! sb ACC_B) }
        (if (== state_text "已暂停")
            { (set! sr 200) (set! sg 208) (set! sb 220) }
            { (set! sr WRN_R) (set! sg WRN_G) (set! sb WRN_B) }))
    ;; 标题与状态文字之间留 8K；放不下就按剩余宽度裁剪（极端字号下仍不压字）
    (set! avail (- (- SW EXR) (+ title_end (u 8))))
    (set! stxt (if (> avail (u 16)) (clip_px state_text avail) ""))
    (set! sx (- (- SW EXR) (tw stxt)))
    (dt stxt sx TCY sr sg sb)
    ;; 状态点：实时/暂停常亮；无麦克风/等数据时呼吸闪烁（画面静止，靠它证明"还活着"）
    (set! sw_ok (max2 2 (u 3)))
    (if (or (not mic_ok) (== mic_cols 0))
        (if (== (Math.floor (mod (/ now_ms BLINK_MS) 2)) 0)
            (Gfx.fill_circle_aa (- sx (u D_STATE_GAP)) CYC sw_ok WRN_R WRN_G WRN_B 1)
            (Gfx.fill_circle_aa (- sx (u D_STATE_GAP)) CYC (max2 1 (u 2)) WRN_R WRN_G WRN_B 64))
        (Gfx.fill_circle_aa (- sx (u D_STATE_GAP)) CYC sw_ok ACC_R ACC_G ACC_B 1))
    ;; 右上角「退出」：**必须每帧调** —— 它除了画按钮，还负责把按钮矩形登记给宿主
    ;; （(App.set_exit_button)），宿主据此在**触摸边沿**上判定命中。只留 (EX.check)
    ;; 的本地电平兜底会出现"看不见按钮、但点那块区域仍能退出"的怪象（漏调一次即复现）。
    (EX.draw_button)))

;; 频率轴：0 / 2k / 4k … 12k（刻度像素位置 = 频点 × bin_hz 反算，
;;   再按「绘图区宽 / 频点数」拉伸到当前分辨率；频率跨度与基准一致）
(define draw_freq_axis
  (lambda ()
    (define fk 2)
    (define px 0)
    (define lb "")
    (define ty 0)
    (define tw2 0)
    (define th2 0)
    (set! ty (+ AXIS_Y (max2 0 (Math.floor (/ (- AXIS_H INKM) 2)))))
    (set! tw2 (max2 1 (u 1)))
    (set! th2 (max2 2 (u 2)))
    (Gfx.fill_rect 0 AXIS_Y SW AXIS_H 0 0 0)
    (dtr "0" (- PLOT_X0 (u 2)) ty AX_R AX_G AX_B)
    (while (<= fk 12)
      {
        (set! px (+ PLOT_X0 (Math.floor (+ (/ (* (* fk 1000.0) PLOT_W)
                                                (* nbins bin_hz)) 0.5))))
        (Gfx.fill_rect (- px (Math.floor (/ tw2 2))) AXIS_Y tw2 th2 TICK_R TICK_G TICK_B)
        (set! lb (String.concat (String.atom_to_string fk) "k"))
        (dt lb (max2 0 (- px (Math.floor (/ (tw lb) 2)))) ty AX_R AX_G AX_B)
        (set! fk (+ fk 2))
      })))

;; 时间轴：底部 0s，向上每整秒一条刻度（-1s / -2s…；按实测列间隔换算像素）
(define draw_time_axis
  (lambda ()
    (define k 1)
    (define y 0)
    (define ppx 0.0)
    (define tx 0)
    (define tw1 0)
    (Gfx.fill_rect 0 PLOT_Y0 PLOT_X0 PLOT_H 0 0 0)
    (set! ppx (/ (* ROW_H 1000.0) row_ms))
    (dt "0s" (u 2) (- (- PLOT_BOTTOM INKM) (u 2)) AX_R AX_G AX_B)
    (set! tx (max2 1 (u 1)))
    (set! tw1 (max2 1 (u 4)))
    (while (<= k 3)
      {
        (set! y (Math.floor (- (- PLOT_BOTTOM (u 1)) (* k ppx))))
        (if (>= y (+ (+ PLOT_Y0 INKM) (u 3)))
            {
              (Gfx.fill_rect (- PLOT_X0 tw1) y tw1 (max2 1 (u 1))
                             TICK_R TICK_G TICK_B)
              (dt (String.concat "-" (String.concat (String.atom_to_string k) "s"))
                  tx (- y (Math.floor (/ INKM 2))) AX_R AX_G AX_B)
            }
            #f)
        (set! k (+ k 1))
      })))

;; 波形缩略图：每列取 3 个采样（间隔 = 每列样点数/3）求 min/max，画成上下对称的包络条。
;; 为什么不"每列取 1 个采样"：1024 采样 / 38 列 = 27，直接抽样对 1kHz 以上的信号是
;; 欠采样（会画出一串毫无意义的点阵）；取窗口极值才是"波形包络"，且能一眼看出静音与削顶。
;; 列数与样点步进由 layout_status 按实际宽度与 fft 点数现算。
(define draw_wave
  (lambda ()
    (define i 0)
    (define k 0)
    (define s 0)
    (define lo 0)
    (define hi 0)
    (define y_hi 0)
    (define y_lo 0)
    (define cy (+ WAVE_Y (Math.floor (/ WAVE_H 2))))
    (Gfx.fill_rect WAVE_X WAVE_Y WAVE_W WAVE_H 7 9 13)
    (Gfx.draw_rect WAVE_X WAVE_Y WAVE_W WAVE_H EDGE_R EDGE_G EDGE_B)
    (while (< i WAVE_COLS)
      {
        (set! lo 0)
        (set! hi 0)
        (set! k 0)
        (while (< k 3)
          {
            (set! s (Audio.sample (+ (* i WAVE_STEP) (* k WAVE_STEP2))))
            (if (< s lo) (set! lo s) #f)
            (if (> s hi) (set! hi s) #f)
            (set! k (+ k 1))
          })
        (set! y_hi (Math.floor (/ (* hi (- WAVE_H 2)) 65536.0)))
        (set! y_lo (Math.floor (/ (* lo (- WAVE_H 2)) 65536.0)))
        (Gfx.fill_rect (+ WAVE_X (* i WAVE_CW)) (+ cy (- 0 y_hi)) WAVE_CW
                       (max2 1 (- y_hi y_lo)) WAV_R WAV_G WAV_B)
        (set! i (+ i 1))
      })))

;; 状态条：基准/范围读数 + 波形缩略图 + 电平表（栏内文字按墨迹盒垂直居中）
(define draw_status
  (lambda ()
    (define fw 0)
    (define flash #f)
    (define fr 0) (define fg 0) (define fb 0)
    (define ty0 0)
    (Gfx.fill_rect 0 STAT_Y SW STAT_H BG_R BG_G BG_B)
    (Gfx.fill_rect 0 STAT_Y SW (max2 1 (u 1)) EDGE_R EDGE_G EDGE_B)
    (set! ty0 (+ STAT_Y (max2 0 (Math.floor (/ (- STAT_H INKM) 2)))))
    ;; 电平/范围读数：刚调节过的 900ms 内用强调色（C 版是限时叠加显示，这里常显 + 高亮）
    (set! flash (and (> adjust_ms 0) (< (- now_ms adjust_ms) ADJUST_FLASH_MS)))
    (if flash { (set! fr ACC_R) (set! fg ACC_G) (set! fb ACC_B) }
              { (set! fr DIM_R) (set! fg DIM_G) (set! fb DIM_B) })
    (dt lv_show (u D_READOUT_X) ty0 fr fg fb)
    (dt rg_show (+ (+ (u D_READOUT_X) (tw lv_show)) (u D_ITEM_GAP)) ty0 fr fg fb)
    (if (== wave_show 1) (draw_wave) #f)
    ;; 电平表（0 = −60dBFS 以下，255 = 满量程；接近削顶转警示色）
    (if (== lbl_show 1)
        (dt "电平" LBL_X ty0 DIM_R DIM_G DIM_B)
        #f)
    (Gfx.rounded_rect RMS_X RMS_Y RMS_W RMS_H RMS_RAD RMS_RAD RMS_RAD RMS_RAD
                      TRK_R TRK_G TRK_B 1)
    (set! fw (Math.floor (/ (* RMS_W rms) 255)))
    (if (> fw 0)
        (if (>= rms 236)
            (Gfx.rounded_rect RMS_X RMS_Y fw RMS_H RMS_RAD RMS_RAD RMS_RAD RMS_RAD
                              DAN_R DAN_G DAN_B 1)
            (Gfx.rounded_rect RMS_X RMS_Y fw RMS_H RMS_RAD RMS_RAD RMS_RAD RMS_RAD
                              ACC_R ACC_G ACC_B 1))
        #f)))

;; 全部静态部件 + 底栏按钮
(define draw_chrome
  (lambda ()
    {
      (draw_top)
      (draw_freq_axis)
      (draw_time_axis)
      (Gfx.fill_rect 0 PLOT_BOTTOM SW GAPB
                     EDGE_R EDGE_G EDGE_B)          ; 绘图区与按钮行之间的分隔带
      (Gfx.fill_rect 0 BAR_Y SW (- SH BAR_Y) BG_R BG_G BG_B)
      (BTN.draw_state b_base_dn (BTN.armed b_base_dn))
      (BTN.draw_state b_base_up (BTN.armed b_base_up))
      (BTN.draw_state b_rng_dn (BTN.armed b_rng_dn))
      (BTN.draw_state b_rng_up (BTN.armed b_rng_up))
      (BTN.draw_state b_pause (BTN.armed b_pause))
      (BTN.draw_state b_pal (BTN.armed b_pal))
      (BTN.draw_state b_fft (BTN.armed b_fft))
      (draw_status)
    }))

;; 绘图区里的提示（等数据 / 无麦克风）；这两种状态不滚动，故可以直接覆盖
(define draw_overlay
  (lambda ()
    (define wait_ms 0)
    (define cy1 0)
    (define cy2 0)
    (if (== overlay_kind 1)
        {
          ;; 已开麦但还没收到第一帧（浏览器授权是异步的）
          (set! wait_ms (- now_ms mic_open_ms))
          (set! cy1 (- (+ PLOT_Y0 (Math.floor (/ PLOT_H 2))) (u 12)))
          (set! cy2 (+ cy1 (u 20)))
          (dtc "正在等待麦克风数据…" (Math.floor (/ SW 2)) cy1 TXT_R TXT_G TXT_B)
          (if (> wait_ms 1200)
              (dtc "浏览器需 HTTPS 访问并允许麦克风权限" (Math.floor (/ SW 2)) cy2
                   WRN_R WRN_G WRN_B)
              (dtc "首次打开约需 1 秒" (Math.floor (/ SW 2)) cy2 DIM_R DIM_G DIM_B))
        }
        #f)
    (if (== overlay_kind 2)
        {
          (Gfx.rounded_rect CARD_X CARD_Y CARD_W CARD_H
                            CARD_RAD CARD_RAD CARD_RAD CARD_RAD EDGE_R EDGE_G EDGE_B 1)
          (Gfx.rounded_rect (+ CARD_X 1) (+ CARD_Y 1) (- CARD_W 2) (- CARD_H 2)
                            (max2 1 (- CARD_RAD 1)) (max2 1 (- CARD_RAD 1))
                            (max2 1 (- CARD_RAD 1)) (max2 1 (- CARD_RAD 1))
                            CARD_R CARD_G CARD_B 1)
          (dtc "麦克风不可用" (Math.floor (/ SW 2)) (+ CARD_Y (u 16)) DAN_R DAN_G DAN_B)
          (dtc "需要 HTTPS 访问并授权麦克风" (Math.floor (/ SW 2)) (+ CARD_Y (u 38))
               DIM_R DIM_G DIM_B)
          (dtc "点下方「重试」重新打开" (Math.floor (/ SW 2)) (+ CARD_Y (u 54))
               DIM_R DIM_G DIM_B)
          (BTN.draw_state b_retry (BTN.armed b_retry))
        }
        #f)))

;; ============================================================================
;; 绘制：声谱列（滚动 + 新列 + 静态部件）
;; ============================================================================

;; 清空绘图区像素（不动 overlay_kind：调用方决定"提示"是否继续显示）
(define clear_plot
  (lambda ()
    (Gfx.fill_rect PLOT_X0 PLOT_Y0 PLOT_W PLOT_H 0 0 0)))

;; 画一列：整屏上滚 ROW_H 行 → 底部按强度逐频点着色 → 重画静态部件 → 推屏
;; 每个频点占 [x0, x1) 一个像素区间（i·PLOT_W/nbins）：基准分辨率下刚好 1px，
;; 高分辨率下自然拉伸铺满（频率跨度不变，分辨率越高每频点越宽）。
(define draw_column
  (lambda ()
    (define x 0)
    (define x0 0)
    (define x1 0)
    (define v 0)
    (Gfx.scroll_up ROW_H)          ; 历史整体上移一行（滚动会整屏标脏）
    (while (< x nbins)
      {
        ;; 硬 FFT：(Audio.read) 已经把这一列算好，按频点取标量；
        ;; 软 FFT：由 (FFT.transform) 刚算完的 re/im 现场做对数映射
        (set! v (if soft_fft (FFT.bin fftctx x base range) (Audio.bin x)))
        (set! x0 (+ PLOT_X0 (Math.floor (/ (* x PLOT_W) nbins))))
        (set! x1 (+ PLOT_X0 (Math.floor (/ (* (+ x 1) PLOT_W) nbins))))
        (Gfx.fill_rect x0 (- PLOT_BOTTOM ROW_H) (max2 1 (- x1 x0)) ROW_H
                       (get_item cur_r v) (get_item cur_g v) (get_item cur_b v))
        (set! x (+ x 1))
      })
    (draw_chrome)
    (Gfx.refresh)
    (set! dirty #f)))

;; 全屏重绘（启动/恢复/换配色）：清绘图区 + 静态部件 + 提示 + 推屏
(define draw_all
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW SH BG_R BG_G BG_B)
      (clear_plot)
      (draw_chrome)
      (draw_overlay)
      (Gfx.refresh)
      (set! dirty #f)
      (set! want_clear #f)
    }))

;; 只重画静态部件与提示（不破坏已滚出的声谱历史）
(define redraw
  (lambda ()
    {
      (draw_chrome)
      (draw_overlay)
      (Gfx.refresh)
      (set! dirty #f)
    }))

;; ============================================================================
;; 每拍：采集 → 绘制
;; ============================================================================

;; 麦克风硬错误的统一处理（采集失败 → 卡片态 + 全屏重绘）
(define mic_error
  (lambda ()
    {
      (set! mic_ok #f)
      (set! mic_err #t)
      (refresh_state)
      (set! overlay_kind 2)
      (set! want_clear #t)
      (display "[spectrogram] mic error") (newline)
    }))

;; 一列就绪后的共用收尾：更新电平/计数、擦掉提示、标定时间轴、画列
;;   frames = 这一列"吃掉"了几帧音频（硬 FFT 恒 1；软 FFT 落后时可能多帧）
;; 重新开始标定时间轴（启动/切 FFT/恢复时调用）：先回到"一列=一帧"，再靠累计平均收敛
(define reset_axis
  (lambda ()
    (set! axis_ms 0.0)
    (set! axis_rows 0)
    (set! row_ms hop_ms)
    #t))

(define commit_column
  (lambda (frames)
    (define d 0.0)
    (set! rms (Audio.rms))
    (set! mic_cols (+ mic_cols 1))
    ;; 从"等数据/无麦克风"提示画面切回瀑布：先把提示擦掉（这两态没有历史可保留）
    (if (not (== overlay_kind 0))
        { (clear_plot) (set! overlay_kind 0) (refresh_state) (set! dirty #t) }
        #f)
    (if (== mic_cols 1)
        { (refresh_state) (set! dirty #t) }
        #f)
    (if paused
        #f
        {
          ;; 时间轴：累计平均（一列代表的音频时长；软 FFT 丢帧时变长 → 标尺自动压缩）
          (set! d (* frames hop_ms))
          (set! axis_ms (+ axis_ms d))
          (set! axis_rows (+ axis_rows 1))
          (if (>= axis_rows 3)
              (set! row_ms (/ axis_ms axis_rows))
              (set! row_ms d))
          (draw_column)
        })))

;; 硬 FFT：一帧一列（C 侧已经把频点算好），每拍最多 COL_MAX 列
(define update_column_hard
  (lambda ()
    (define rc 0)
    (define drawn 0)
    (define stop #f)
    (while (and (not stop) (< drawn COL_MAX))
      {
        (set! rc (Audio.read))
        (if (== rc -1) { (mic_error) (set! stop #t) } #f)
        (if (== rc 1)
            {
              (commit_column 1)
              (set! drawn (+ drawn 1))
            }
            (set! stop #t))
      })))

;; 软 FFT：先把积压的帧读掉（只留最新一帧），再在 Scheme 里做 加窗+FFT+映射，
;; 每拍只画一列（一列要 5120 个蝶形，画多列会拖垮节拍）。
(define update_column_soft
  (lambda ()
    (define rc 0)
    (define drained 0)
    (define stop #f)
    ;; 软 FFT 的上下文首次启用时才建（约 6.5k 个数；建不出来就退回硬 FFT）
    (if (null? fftctx)
        {
          (set! fftctx (FFT.make fft_size))
          (if (null? fftctx)
              {
                (set! soft_fft #f)
                (BTN.set_label b_fft "硬FFT")
                (display "[spectrogram] soft fft unavailable") (newline)
              }
              #f)
        }
        #f)
    (while (and (not stop) (< drained SOFT_DRAIN_MAX))
      {
        (set! rc (Audio.capture))
        (if (== rc -1) { (mic_error) (set! stop #t) } #f)
        (if (== rc 1)
            (set! drained (+ drained 1))
            (set! stop #t))
      })
    (if (> drained 0)
        {
          ;; 暂停时不必做变换（画面冻结，只需照常消费音频，恢复后才不补播旧帧）
          (if paused
              #f
              {
                (FFT.capture fftctx)
                (FFT.transform fftctx)
              })
          (commit_column drained)
        }
        #f)))

(define update_column
  (lambda ()
    (if soft_fft (update_column_soft) (update_column_hard))))

(define diag
  (lambda ()
    (if (>= (- ntick last_diag) 60)
        {
          (set! last_diag ntick)
          (display "[spectrogram] mic=") (display mic_ok)
          (display " cols=") (display mic_cols)
          (display " rms=") (display rms)
          (display " base=") (display base)
          (display " range=") (display range)
          (display " pal=") (display pal_mode)
          (display " paused=") (display paused)
          (display " fft=") (display (if soft_fft "soft" "hard"))
          (display " hist=") (display (Math.floor (/ (* ROWS row_ms) 1000)))
          (display " rows=")
          (if (> (- now_ms diag_ms) 0)
              (display (Math.floor (/ (* 1000.0 (- mic_cols diag_cols)) (- now_ms diag_ms))))
              (display 0))
          (newline)
          (set! diag_cols mic_cols)
          (set! diag_ms now_ms)
        }
        #f)))

(define tick
  (lambda ()
    {
      ;; 顺序要紧：App.resumed 是"取走即清零"，须早于 (EX.check)（它也读一次）
      (if (App.resumed) (on_resume) #f)
      (EX.check)                     ; 硬 A/ESC 与右上角「退出」（可能阻塞）
      (set! ntick (+ ntick 1))
      (set! now_ms (System.timestamp))
      (handle_buttons)
      (handle_keys)
      (update_column)
      ;; 静止两态（无麦克风 / 等数据）：呼吸指示心跳 + 定期自动重试开麦
      (if (or (not mic_ok) (== mic_cols 0))
          {
            (if (or (== blink_ms 0) (>= (- now_ms blink_ms) BLINK_MS))
                { (set! blink_ms now_ms) (set! dirty #t) }
                #f)
            (if (and (not mic_ok) (>= (- now_ms retry_ms) RETRY_MS))
                { (set! retry_ms now_ms) (open_mic) }
                #f)
          }
          #f)
      (if want_clear
          (draw_all)
          (if dirty (redraw) #f))
      (diag)
    }))

;; ============================================================================
;; 启动 / 退出
;; ============================================================================

(define on_exit
  (lambda ()
    {
      (display "[spectrogram] bye") (newline)
      (Audio.close)                  ; 停采集、释放分析缓冲（幂等）
      (System.clear_interval timer_id)
    }))

;; 启动作业：先现算版面（含「退出」按钮几何/栏内居中、按钮行、状态条、提示卡片），
;; 再建调色板/样式/开麦 —— 于是首帧就用正确的几何（顺序反了首帧会用基准值）。
(layout_init)
(build_all_pals)
(refresh_readout)
(style_all_btns)
(BTN.set_label b_pal (get_item pal_names 0))
(set! now_ms (System.timestamp))
(open_mic)
;; 用实际打开的参数校准频率轴（info 在未打开时也返回默认值，不会失败）
(define audio_info (Audio.info))
(if (list? audio_info)
    {
      (set! fft_size (get_item audio_info 1))
      (set! max_bins (get_item audio_info 2))
      (set! bin_hz (/ (get_item audio_info 0) fft_size))
      (set! hop_ms (/ (* 1000.0 fft_size) (get_item audio_info 0)))
      (set! row_ms hop_ms)
      ;; 频点数与波形列数都跟 fft 点数相关
      (compute_bins)
      (layout_status)
    }
    #f)
(refresh_state)
(set! diag_ms now_ms)
(set! blink_ms now_ms)
(set! diag_cols 0)
(draw_all)
(set! timer_id (System.set_interval TICK_MS tick))
(EX.install_with redraw)
(EX.on_exit on_exit)
(display "[spectrogram] start nbins=") (display nbins)
(display " bins_hz=") (display (Math.floor (* 10 bin_hz)))
(newline)
