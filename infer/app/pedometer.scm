;@id=pedometer
;@title=计步器
;@version=2026-12-15
;; ============================================================================
;; 计步器（Pedometer）—— 灵机应用程序
;;
;; 参考实现：原 C 版计步器（infer/ui_pedometer.c / STATE_PEDOMETER，已于 2026-11 移除；
;; 本 App 即其唯一实现）。本 App 是同一算法/同一界面的 Scheme 重做，只针对 **WASM-GUI 目标**（infer/build_wasm_gui.sh →
;; infer/webgui/，不是 infer/web/ 的 LLM-only 路线），并补齐触屏交互。
;;
;; 算法（逐条对应原 C 版，常量也照抄）：
;;   1. 100Hz 内部采样网格：三轴加速度模值 |a| → DC-blocker 高通去重力（R=0.95）→
;;      EMA 低通平滑（α=0.15）。网格用「逻辑时钟追赶」实现：宿主定时器每拍可能跨过
;;      几个 10ms 槽，就把当前加速度值零阶保持补进每个槽（C 版是每 10ms 直接读一次 IMU；
;;      浏览器传感器实际约 20Hz 更新，零阶保持与 C 版语义等价）。
;;   2. 时域候选点：自适应阈值（滑动 2s 窗 均值 + 0.3×标准差，下限 0.015g）且满足
;;      最小间隔 250ms 即记为一步候选（宽条件）。
;;   3. 频域交叉验证：每 1s 对最近 2.56s（256 点 @100Hz）去直流、加 Hann 窗做 FFT，
;;      求 1..10 号 bin（0.39~3.9Hz）的频谱平坦度 SFM=几何均值/算术均值，并取主频；
;;      候选速率与主频在相对容差 0.3（下限 0.3Hz）内一致且 SFM<0.3 时，本窗口的候选点
;;      计入总步数，否则判为无规律抖动全部丢弃。
;;   4. 显示：总步数（16px 大字）、时域步频 / 主频 / SFM / 状态（行走/未确认/静止）、
;;      实时波形（最近 160 点，每点 2px）与峰值标记（橙色竖线）。
;;
;; 与 C 版的差异（都是本宿主环境决定的，写在这里便于回看）：
;;   ① **加速度通道**：C 版 `imu_read_angle(&ax,&ay,&az)` 在 M5Core2 的 HAL 里实际写入的
;;      是加速度计三轴（g），所以它能直接拿模值。而 WASM/Linux/web 的 `imu_read_angle`
;;      是真正的欧拉角（度）——从角度还原不出「步伐引起的模值起伏」。故本轮给 HAL 增加
;;      `imu_read_accel`（g），并在 Imu 本地库暴露 `(Imu.accel_x/y/z/accel_mag)`；
;;      本 App 用 `(Imu.accel_mag)`，与 C 版 `sqrtf(ax²+ay²+az²)` 同义。
;;      无该通道的平台（串口 IMU/无 IMU 桩）返回 #null，App 显示「无加速度数据」。
;;   ② **节拍**：宿主每轮事件循环对同一进程只触发一个定时器回调（见 app/lib/exit.scm
;;      的注释），所以外部节拍取 50ms（≈20Hz）而不是 100Hz；内部仍按 100Hz 网格补采，
;;      于是 FFT 的点数/分辨率与 C 版完全一致（256 点、0.39Hz/bin）。
;;   ③ **时钟**：32 位宿主（wasm32）的 `System.timestamp` 是纪元毫秒 mod 2^27，会回绕。
;;      本 App 只取相邻两拍的差值（负数按 +2^27 校正后钳到 250ms）累加出**自己的逻辑
;;      时钟**，所有节流/窗口判定都用逻辑时钟，跨回绕也正确（C 版直接比较宿主时间戳）。
;;   ④ **交互**：Scheme App 没有宿主页眉/页脚与 D 键语义，本 App 自绘页眉（标题 +
;;      右上角「退出」走 app/lib/exit.scm 的全局确认框）、底部「清零」按钮；键盘
;;      D / Enter 仍可清零（与 C 版 D 键同义）。触屏按钮采用「按下武装、同一按钮内
;;      松手才生效」的既定范式（拖出取消）。
;;   ⑤ **诊断行**：每 2s 向 stdout 打一行 `[pedometer] ...`（步数/候选/步频/主频/SFM/
;;      确认标志/数据源/累计样本数），供宿主回归台与浏览器 e2e 做数值断言（不做 OCR）。
;;
;; 算法上的两处必要修正（保留「时域候选 + 频域校验」的整体结构，只改会直接导致
;; 计数错误的两个局部；理由与实测见 doc/AGENTS.md 的本次条目）：
;;   A. **候选点改为“上穿阈值的上升沿”**（加迟滞：信号回落到阈值以下才重新武装）。
;;      C 版只看 `sig > 阈值`，而阈值只有 0.3×标准差，信号在一个振荡周期里有相当长的
;;      时间都在阈值之上——慢步频时同一周期会反复触发候选点（实测 0.78Hz 注入下
;;      cad_hz 被抬到 2.34Hz），频域校验反而把整窗判成“速率对不上”而丢弃：
;;      10s 只计 1 步。加迟滞后同一周期至多一个候选点（本版同条件 8 步）。
;;   B. **交叉验证的速率改用 cad_hz**（最近若干步间隔的均值）。C 版用「本窗口候选数/1s」
;;      量化到 1Hz：步频 1.78Hz 时每窗口只有 1 个候选，估计值 1.0 与主频 1.95 差 0.95，
;;      超过容差 0.3 → 一半窗口被当成“抖动”丢弃（实测 10s 只计 10 步，而实际约 18 步）。
;;      间隔不足 2 个时退回 C 版的窗口计数。
;;
;; **任意分辨率 / 任意字号**（2026-12-15 改造）：原实现按 **320x240 固定分辨率 + 固定
;;   12px/16px 字模** 写死了全部几何（页眉 20、大字数字 y=27、统计两行 62/80、波形区
;;   100..180（高 80、每点 2px、40px 半高）、「清零」按钮 56x18 @(8,188)、提示文字 @72）。
;;   现以 **320x240 + 中号 12px / 行高 15** 的版面为设计基准，运行时按「现测的屏尺寸 +
;;   宿主语义字号」现算全部几何（见 layout_init），口径与 spectrogram/gomoku/vcodec 等一致：
;;     · 设计比例 K = min(max(min(W/320,H/240), 中号px/12), H/240)，几何一律 ×K
;;       （`(u n)` = round(n·K)，下限 1）；
;;     · 字号取宿主语义档位（正文 = **中号** `(Gfx.font_role_px 1)`、步数大字 = **大号**
;;       `(Gfx.font_role_px 2)`），版面装不下时收小；文字一律走 `Gfx.draw_text_px` /
;;       `Gfx.text_width_px`（显式字号），不再依赖 `(Gfx.set_font)` 的进程单例，宽度也不再
;;       假设「半角 7 / 全角 12」（非基准分辨率下宿主切矢量字体，该推算差 50% 以上）；
;;     · **顶栏 / 底栏高都 = round(1.6 × 中号行高)**，栏内文字按**墨迹盒**垂直居中、按钮按
;;       矩形居中、右上角「退出」经 `(EX.set_bar_h 栏高)` 居中 —— 全落在同一条中轴线上；
;;     · 纵向弹性：三行文字（大字数字 + 两行统计）的高度由字模定，波形区**吃掉顶栏与底栏
;;       之间的全部剩余高度**（档位越高波形越高），波形幅值按区高折算（0.3g = 半高）；
;;     · 横向弹性：波形按 `SW/WAVE_N` 把最近 160 点拉伸铺满；「清零」按钮宽 = 标签实测宽
;;       + 2×16K、高 = max(18K, 墨高 + 4K)，与右侧提示文字串接在底栏内居中。
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数、无一元取负（写 (- 0 x)）；
;; `/` 与 `mod` 恒返回浮点（下标一律 Math.floor）；无 let/list/map/append/case/do/for；
;; `cond` 每子句只接受单个表达式；块 `{...}` 内不 define（define 只出现在 lambda 体
;; 顶部或模块顶层）；`'()` 是模块级静态槽（空表一律用 (cdr (cons 0 '())) 现造）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Imu)        ; (Imu.accel_mag)：三轴含重力加速度模值（g）
(native Key)        ; 键盘 D / Enter 清零
(native Touch)      ; 触屏「清零」按钮
(import EX "app/lib/exit.scm")   ; 硬 A/ESC 与右上角按钮 → 全局退出确认

;; ---- 常量（与原 C 版 ui_pedometer.c 的同名常量一一对应）-------------------

(define FS              100)     ; 内部采样率 Hz（逻辑网格）
(define SAMPLE_MS       10)      ; 网格步长 ms
(define RING            512)     ; 滤波后信号环形缓冲（5.12s）
(define STATS_WIN       200)     ; 阈值统计窗口（2s）
(define FFT_N           256)     ; 频域校验点数（2.56s）
(define FREQ_BIN_MAX    10)      ; 频谱分析 bin 上限（0.39~3.9Hz）
(define VALID_MS        1000)    ; 频域校验周期（1s）
(define MIN_INTERVAL_MS 250)     ; 候选点最小间隔（上限 240 步/分）
(define DC_R            0.95)    ; DC-blocker 反馈系数
(define EMA_A           0.15)    ; EMA 低通系数
(define STD_K           0.3)     ; 自适应阈值 = 均值 + K×标准差
(define TH_MIN          0.015)   ; 阈值下限（g）
(define SFM_MAX         0.3)     ; 频谱平坦度阈值
(define RATE_TOL_REL    0.3)     ; 候选速率与主频的相对容差

(define TICK_MS         50)      ; 宿主定时器节拍（≈20Hz；内部再补到 100Hz 网格）
(define DRAW_MS         66)      ; 重绘节流（≈15fps，同 C 版）
(define DIAG_MS         2000)    ; 诊断行周期
(define TS_WRAP         134217727) ; System.timestamp 在 32 位宿主上的回绕周期 2^27（取 -1
                                   ; 避免超出无符号整数的 27 位逻辑宽度；差 1ms 无影响）

;; ---- 版面：设计基准（320x240 + 中号 12px / 行高 15 / 墨高 11 下的基准 px）------
;; 下面 D_* 是 320x240 基准的像素值（= 改造前写死的版面）；真正的屏幕 px 几何由
;; (layout_init) 在启动时与从后台/设置页返回时按「现测的屏尺寸 + 宿主字号」重算，
;; 存在不带 D_ 前缀的模块级变量里（单位一律是**屏幕 px**；设计值 × K = 屏幕 px）。
(define DW 320)                   ; 设计基准宽
(define DH 240)                   ; 设计基准高
(define D_PAD 6)                  ; 屏左右内边距（标题/统计行/提示）
(define D_NUM_DY 7)               ; 顶栏下沿 → 大字数字墨迹顶
(define D_UNIT_GAP 4)             ; 数字 → 单位「步」
(define D_L1_DY 16)               ; 大字行框底 → 第一行统计文字
(define D_ROW_DY 18)              ; 两行统计的行距
(define D_WAVE_DY 20)             ; 第二行统计 → 波形区上沿
(define D_WAVE_GAP 6)             ; 波形区下沿 → 底栏上沿
(define D_CLR_X 8)                ; 「清零」按钮左端
(define D_CLR_W 56)               ; 按钮宽（中号「清零」24px + 两侧各 16px）
(define D_CLR_H 18)               ; 按钮高
(define D_HINT_GAP 8)             ; 按钮右缘 → 提示文字
(define D_MISS_Y1 0.30)           ; 「无加速度数据」在波形区内的纵向比例
(define D_MISS_Y2 0.52)           ; 「姿态开启」提示的纵向比例
(define WAVE_N 160)               ; 波形显示点数（横向铺满屏宽）
(define MISS1 "无加速度数据")
(define MISS2 "网页：点右下角「姿态」开启（需 HTTPS）")
(define TXT_STEPS_UNIT "步")

;; ---- 版面：屏幕 px（(layout_init) 现算；初值 = 320x240 + 中号 12px 基准）--------
(define SW 320)                   ; 屏宽（px）
(define SH 240)                   ; 屏高（px）
(define SC 1.0)                   ; min(SW/320, SH/240)：纯分辨率缩放比
(define K 1.0)                    ; 设计 → 屏幕比例（跟字号走，见 layout_init）
(define PM 12)                    ; 中号有效字号（正文，px）
(define LHM 15)                   ; 中号行高（px，宿主字模度量）
(define INKM 11)                  ; 中号墨高（基线上高 + 基线下深）
(define PFB 16)                   ; 大字（步数 / 「步」）字号（px）
(define LHL 19)                   ; 大字行高
(define INKL 15)                  ; 大字墨高
(define NUM_PX 16)                ; 大字数字的**实际**字号（装不下可用宽时逐 px 收小）
(define BAR_H 24)                 ; 顶栏 / 底栏高 = round(1.6 × 中号行高)
(define TOP_H 24)                 ; 顶栏高（= BAR_H）
(define BOT_Y 216)                ; 底栏上沿
(define PAD 6)                    ; 屏左右内边距
(define TITLE_Y 6)                ; 标题墨迹顶（栏内垂直居中）
(define NUM_Y 31)                 ; 大字数字墨迹顶
(define UNIT_GAP 4)               ; 数字 → 「步」的间隙
(define NUM_MAXW 308)             ; 大字数字 + 单位可用的最大宽
(define L1_Y 66)                  ; 第一行统计（步频）墨迹顶
(define L2_Y 84)                  ; 第二行统计（主频/SFM）墨迹顶
(define ST_X 260)                 ; 右侧状态词左端（贴右缘，宽度实测）
(define WAVE_Y0 104)              ; 波形区上沿
(define WAVE_H 106)               ; 波形区高（吃掉顶/底栏之间的剩余高度）
(define WAVE_MID 157)             ; 零线（波形区中线）
(define WAVE_SCALE 176.0)         ; 幅值 → px（0.3g = 波形区半高）
(define WAVE_STEP 2)              ; 每样本横向步进（= SW / WAVE_N）
(define WAVE_BOT 210)             ; 波形区下沿（不含）
(define CLR_X 8)                  ; 「清零」按钮
(define CLR_Y 219)
(define CLR_W 56)
(define CLR_H 18)
(define HINT_X 72)                ; 提示文字左端
(define MISS_Y1 136)              ; 「无加速度数据」墨迹顶
(define MISS_Y2 159)              ; 「姿态开启」提示墨迹顶

;; ---- 工具 ------------------------------------------------------------------

;; 造一个全新列表（'() 是模块级静态槽，直接 push 会跨调用累积，见 album/gol 的教训）
(define make_list
  (lambda (n init)
    (define l (cdr (cons 0 (quote ()))))
    (define i 0)
    (while (< i n) { (push l init) (set! i (+ i 1)) })
    l))

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))

;; ---- 版面：设计 px → 屏幕 px -------------------------------------------------
;; 尺寸/厚度一律 ×K（下限 1，0 仍为 0）；坐标必须整数（填充与文本偏移都要 int）
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (Math.round (* n K))))))

;; ---- 文本度量与绘制 ---------------------------------------------------------
;; 文字一律用**显式字号**（_px 系列），不用 (Gfx.set_font) 的进程级单例：
;; 「退出」按钮控件会改那个单例，靠它排版会串扰（见 doc/AGENTS.md 2026-11-14）。
;; (Gfx.draw_text_px) 的 y 是**墨迹顶**（宿主已把行框顶空隙补偿掉），因此
;; 「在高度 h 的带里垂直居中」就写成 (h − 墨高)/2。
(define tw (lambda (s) (Gfx.text_width_px PM s)))                    ; 中号文本宽（px）
(define dt (lambda (s x y r g b) (Gfx.draw_text_px PM s x y r g b)))  ; 中号，y = 墨迹顶
(define twb (lambda (px s) (Gfx.text_width_px px s)))                ; 指定字号的文本宽
(define dtb (lambda (px s x y r g b) (Gfx.draw_text_px px s x y r g b)))

;; 带内文字的墨迹顶（在高度 h 的带里垂直居中）
(define vcenter (lambda (h) (max2 0 (Math.floor (/ (- h INKM) 2)))))

;; 字模度量：行高 / 墨高（基线上高 + 下深）。一律向宿主要，不写死 15/11 ——
;; 字号与字体（预置点阵/矢量）变了版面也能跟上。
(define line_h_of
  (lambda (px fb)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 (Math.round (get_item fi 2)) 1) fb)))
(define ink_h_of
  (lambda (px fb)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ;; U+4E2D「中」
    (if (list? gm) (max2 (Math.round (+ (get_item gm 1) (get_item gm 2))) 1) fb)))

;; 按像素宽裁剪（放得下就原样返回，否则以「…」收尾）：逐字取实测步进
(define clip_px
  (lambda (s maxw)
    (define n (String.length s))
    (define i 0)
    (define w 0)
    (define cw 0)
    (define ell (tw "…"))
    (define stop 0)
    (define cut -1)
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

;; 从 px0 起逐 px 收小字号，直到文本放得进 maxw（下限 8px）
(define fit_px
  (lambda (s maxw px0)
    (define px px0)
    (while (and (> px 8) (> (Gfx.text_width_px px s) maxw))
      (set! px (- px 1)))
    px))

;; 两位小数格式化（Math.to_fixed 返回数字，1.9 会显示成 "1.9"；这里补齐成 "1.90"）
(define fmt2
  (lambda (x)
    (define s (String.atom_to_string (Math.to_fixed x 2)))
    (define n (String.length s))
    (define i 0)
    (define dot -1)
    (while (< i n)
      { (if (== (String.charCodeAt i s) 46) (set! dot i) #f) (set! i (+ i 1)) })
    (if (< dot 0)
        (String.concat s ".00")
        (if (== (- n dot) 2) (String.concat s "0") s))))

;; 环形缓冲取值：k 是**绝对样本序号**（0..sample_total-1；k 可为负，表示启动前的
;; 0 值前史）。环形槽位 = k mod RING；负 k 先 +RING 再取模（mod 的符号跟随被除数）。
(define ring_at
  (lambda (k)
    (get_item ring (Math.floor (mod (+ k RING) RING)))))

;; ---- 状态：时钟/采样 -------------------------------------------------------

(define clk 0)                    ; 逻辑时钟（ms，自启动累计；不随宿主时间戳回绕）
(define prev_now 0)               ; 上一拍的 System.timestamp
(define next_sample_ts 0)         ; 下一个 100Hz 网格槽的到期时刻（逻辑时钟）
(define next_valid_ts 0)          ; 下一次频域校验时刻
(define next_draw_ts 0)           ; 下一次重绘时刻
(define next_diag_ts 0)           ; 下一次诊断输出时刻

(define ring (make_list RING 0.0)) ; 滤波后的信号
(define ring_pos 0)                ; 环形写指针（= sample_total mod RING）
(define sample_total 0)            ; 累计样本数
(define dc_x1 0.0)                 ; DC-blocker 状态
(define dc_y1 0.0)
(define lp_y1 0.0)                 ; EMA 状态
(define primed 0)                  ; 1 = 已经收到过加速度样本（滤波器已初始化）

;; ---- 状态：时域峰值 --------------------------------------------------------

(define peak_thresh TH_MIN)
(define armed 1)                   ; 迟滞标志：信号回落到阈值以下才允许下一个候选点
(define last_step_ms (- 0 1000))   ; 上一个候选点时刻（初值让首个点不受间隔限制）
(define pending 0)                 ; 本窗口内待频域确认的候选步数
(define total_steps 0)             ; 已确认总步数
(define intervals (make_list 6 0)) ; 最近 6 个步间隔（ms）
(define int_num 0)
(define int_pos 0)
(define cad_hz 0.0)                ; 时域步频（Hz）
(define marks (make_list 20 -1))   ; 峰值标记：最近 20 个候选点的绝对样本序号
(define marks_pos 0)

;; ---- 状态：频域校验 --------------------------------------------------------

(define dom_freq 0.0)              ; 主频（Hz）
(define sfm 1.0)                   ; 频谱平坦度（越小越尖锐）
(define confirmed 0)               ; 1 = 本窗口确认为行走

;; ---- 状态：数据源/交互 -----------------------------------------------------

(define has_data 0)                ; 1 = 本拍读到了加速度
(define last_acc 1.0)              ; 最近一次模值（g）
(define timer 0)                   ; 定时器编号
(define t_prev 0)                  ; 上一拍触屏电平
(define t_arm 0)                   ; 「清零」按钮已武装（按下落在按钮内）

;; ---- 状态：文本缓存（避免每帧 String.concat 制造大量短串）--------------------

(define cache_steps -1)
(define cache_cad -1)
(define cache_dom -1)
(define cache_sfm -1)
(define cache_st -1)
(define txt_steps "0")
(define txt_l1 "步频 0 步/分")
(define txt_l2 "主频 0.00 Hz   SFM 1.00")
(define txt_st "无数据")
(define st_r 140)
(define st_g 140)
(define st_b 140)
;; 当行**实际绘制**的文本（按可用宽裁剪后；空格放不下时就是原串）
(define l1_show "步频 0 步/分")
(define l2_show "主频 0.00 Hz   SFM 1.00")
(define st_show "无数据")
(define hint_show "D / ENTER 也可清零")
(define miss1 MISS1)
(define miss2 MISS2)
(define t_dirty 1)                ; 1 = 文本缓存变了，需重算裁剪结果

;; ---- 状态：DSP 常量表 ------------------------------------------------------

(define hann (make_list FFT_N 0.0))       ; Hann 窗
(define tw_re (make_list 128 0.0))        ; e^{-j2πk/N} 实部（N/2 项）
(define tw_im (make_list 128 0.0))        ; 虚部
(define brev (make_list FFT_N 0))         ; 位反转置换表
(define fft_re (make_list FFT_N 0.0))     ; FFT 工作区（原地）
(define fft_im (make_list FFT_N 0.0))

;; 启动时算一次：Hann 窗、旋转因子、位反转表（8 位，N=256）
(define init_tables
  (lambda ()
    (define i 0)
    (define j 0)
    (define t 0)
    (define r 0)
    (define pi2 (* 2.0 (Math.PI)))
    (while (< i FFT_N)
      {
        (set_item! hann i (* 0.5 (- 1.0 (Math.cos (/ (* pi2 i) FFT_N)))))
        (set! t i)
        (set! r 0)
        (set! j 0)
        (while (< j 8)
          {
            (set! r (+ (* r 2) (Math.floor (mod t 2))))
            (set! t (Math.floor (/ t 2)))
            (set! j (+ j 1))
          })
        (set_item! brev i r)
        (set! i (+ i 1))
      })
    (set! i 0)
    (while (< i 128)
      {
        (set_item! tw_re i (Math.cos (- 0.0 (/ (* pi2 i) FFT_N))))
        (set_item! tw_im i (Math.sin (- 0.0 (/ (* pi2 i) FFT_N))))
        (set! i (+ i 1))
      })))

;; ---- 时域：自适应阈值 ------------------------------------------------------

;; 每 10 个样本重算一次：最近 min(sample_total, STATS_WIN) 个样本的 均值 + 0.3×标准差
(define update_stats
  (lambda ()
    (define n (min2 sample_total STATS_WIN))
    (define base (- sample_total n))
    (define i 0)
    (define v 0.0)
    (define mean 0.0)
    (define var 0.0)
    (while (< i n)
      {
        (set! v (ring_at (+ base i)))
        (set! mean (+ mean v))
        (set! i (+ i 1))
      })
    (set! mean (/ mean n))
    (set! i 0)
    (while (< i n)
      {
        (set! v (ring_at (+ base i)))
        (set! var (+ var (* (- v mean) (- v mean))))
        (set! i (+ i 1))
      })
    (set! var (/ var n))
    (set! peak_thresh (+ mean (* STD_K (Math.sqrt var))))
    (if (< peak_thresh TH_MIN) (set! peak_thresh TH_MIN) #f)))

;; ---- 时域：步频 ------------------------------------------------------------

(define update_cadence
  (lambda ()
    (define i 0)
    (define sum 0.0)
    (while (< i int_num)
      {
        (set! sum (+ sum (get_item intervals i)))
        (set! i (+ i 1))
      })
    (set! cad_hz (/ 1000.0 (/ sum int_num)))))

;; ---- 处理一个 100Hz 网格样本 -----------------------------------------------

(define record_step
  (lambda (ts)
    (define iv (- ts last_step_ms))
    ;; 首个候选点之前没有真实间隔（哨兵 -1000），不记入间隔表，否则步频初值会被拉低
    (if (>= last_step_ms 0)
        {
          (if (< int_num 6) (set! int_num (+ int_num 1)) #f)
          (set_item! intervals int_pos iv)
          (set! int_pos (Math.floor (mod (+ int_pos 1) 6)))
        }
        #f)
    (set! last_step_ms ts)
    (set! pending (+ pending 1))
    (set_item! marks marks_pos sample_total)
    (set! marks_pos (Math.floor (mod (+ marks_pos 1) 20)))))

(define process_sample
  (lambda (x ts)
    (define y 0.0)
    (define sig 0.0)
    (if (== primed 0)
        ;; 数据刚到手（首拍或数据源中断后恢复）：只初始化滤波器状态，不产生样本，
        ;; 否则 DC-blocker 会把 0 → 1g 的阶跃当成一个巨大峰值
        { (set! dc_x1 x) (set! dc_y1 0.0) (set! lp_y1 0.0) (set! primed 1) (set! armed 1) }
        {
          (set! y (+ (- x dc_x1) (* DC_R dc_y1)))
          (set! dc_x1 x)
          (set! dc_y1 y)
          (set! lp_y1 (+ lp_y1 (* EMA_A (- y lp_y1))))
          (set! sig lp_y1)
          (set_item! ring ring_pos sig)
          (set! ring_pos (Math.floor (mod (+ ring_pos 1) RING)))
          (set! sample_total (+ sample_total 1))
          (if (== (Math.floor (mod sample_total 10)) 0) (update_stats) #f)
          ;; 候选点 = 一次「上穿阈值」的上升沿（先回落到阈值以下才重新武装）。
          ;; C 版只看 sig>阈值（不要求回落），在慢步频下同一个周期内会反复触发；
          ;; 加迟滞后每个振荡周期至多一个候选点（与"峰值计数"的本意一致）。
          (if (<= sig peak_thresh)
              (set! armed 1)
              (if (and (== armed 1) (>= (- ts last_step_ms) MIN_INTERVAL_MS))
                  { (set! armed 0) (record_step ts) }
                  #f))
          (if (>= int_num 2) (update_cadence) #f)
        })))

;; ---- 频域：原地基 2 迭代 FFT（DIT，位反转输入）-----------------------------

(define fft_exec
  (lambda ()
    (define i 0)
    (define j 0)
    (define len 2)
    (define half 1)
    (define step 128)
    (define a 0)
    (define b 0)
    (define k 0)
    (define wr 0.0)
    (define wi 0.0)
    (define ar 0.0)
    (define ai 0.0)
    (define tr 0.0)
    (define ti 0.0)
    ;; 位反转重排（交换 i 与 brev[i]）
    (set! i 0)
    (while (< i FFT_N)
      {
        (set! j (get_item brev i))
        (if (> j i)
            {
              (set! tr (get_item fft_re i))
              (set! ti (get_item fft_im i))
              (set_item! fft_re i (get_item fft_re j))
              (set_item! fft_im i (get_item fft_im j))
              (set_item! fft_re j tr)
              (set_item! fft_im j ti)
            }
            #f)
        (set! i (+ i 1))
      })
    ;; 蝶形运算：len = 2,4,...,N
    (while (<= len FFT_N)
      {
        (set! half (Math.floor (/ len 2)))
        (set! step (Math.floor (/ FFT_N len)))
        (set! i 0)
        (while (< i FFT_N)
          {
            (set! j 0)
            (while (< j half)
              {
                (set! k (* j step))
                (set! wr (get_item tw_re k))
                (set! wi (get_item tw_im k))
                (set! a (+ i j))
                (set! b (+ a half))
                (set! ar (get_item fft_re a))
                (set! ai (get_item fft_im a))
                (set! tr (- (* wr (get_item fft_re b)) (* wi (get_item fft_im b))))
                (set! ti (+ (* wr (get_item fft_im b)) (* wi (get_item fft_re b))))
                (set_item! fft_re b (- ar tr))
                (set_item! fft_im b (- ai ti))
                (set_item! fft_re a (+ ar tr))
                (set_item! fft_im a (+ ai ti))
                (set! j (+ j 1))
              })
            (set! i (+ i len))
          })
        (set! len (* len 2))
      })))

;; ---- 频域交叉验证（每 1s）--------------------------------------------------

(define freq_validate
  (lambda ()
    (define base (- sample_total FFT_N))
    (define i 0)
    (define mean 0.0)
    (define p 0.0)
    (define log_sum 0.0)
    (define lin_sum 0.0)
    (define peak 0.0)
    (define pbin 0)
    (define b 1)
    (define cand 0.0)
    (define rate 0.0)
    (define tol 0.0)
    ;; 去直流
    (while (< i FFT_N)
      {
        (set! mean (+ mean (ring_at (+ base i))))
        (set! i (+ i 1))
      })
    (set! mean (/ mean FFT_N))
    ;; 加 Hann 窗装入工作区
    (set! i 0)
    (while (< i FFT_N)
      {
        (set_item! fft_re i (* (- (ring_at (+ base i)) mean) (get_item hann i)))
        (set_item! fft_im i 0.0)
        (set! i (+ i 1))
      })
    (fft_exec)
    ;; 1..FREQ_BIN_MAX 号 bin：对数/线性功率和与峰值 bin
    (while (<= b FREQ_BIN_MAX)
      {
        (set! p (+ (+ (* (get_item fft_re b) (get_item fft_re b))
                     (* (get_item fft_im b) (get_item fft_im b)))
                   1e-12))
        (set! log_sum (+ log_sum (Math.log p)))
        (set! lin_sum (+ lin_sum p))
        (if (> p peak) { (set! peak p) (set! pbin b) } #f)
        (set! b (+ b 1))
      })
    (if (< lin_sum 1e-9)
        (set! sfm 1.0)
        (set! sfm (/ (Math.exp (/ log_sum FREQ_BIN_MAX)) (/ lin_sum FREQ_BIN_MAX))))
    (set! dom_freq (* pbin (/ FS FFT_N)))
    ;; 交叉验证：频谱尖锐 且 候选速率与主频大致一致 → 本窗口候选点计入总步数
    ;;
    ;; 速率估计：C 版用「本窗口候选数 / 1s」，量化到 1Hz——步频 60~120 步/分时每窗口
    ;; 只有 1 个候选点，估计值 1.0Hz 与主频 1.8Hz 差 0.8Hz，超过容差，于是**一半窗口
    ;; 被误判为抖动而丢弃**（实测 1.78Hz 走 10s 只记 10 步）。这里改用 C 版自己也算的
    ;; 时域步频 cad_hz（最近若干步间隔的均值，连续值），间隔不足 2 个时退回窗口计数。
    (set! cand (/ pending (/ VALID_MS 1000.0)))
    (set! rate cand)
    (if (>= int_num 2) (set! rate cad_hz) #f)
    (set! tol (* RATE_TOL_REL rate))
    (if (< tol 0.3) (set! tol 0.3) #f)
    (if (and (< sfm SFM_MAX) (> pending 0) (<= (Math.abs (- rate dom_freq)) tol))
        { (set! total_steps (+ total_steps pending)) (set! confirmed 1) }
        (set! confirmed 0))
    (set! pending 0)))

;; ---- 状态词 / 文本缓存 -----------------------------------------------------

;; 0=无加速度数据 1=行走 2=未确认 3=静止
(define status_code
  (lambda ()
    (if (== has_data 0) 0
        (if (== confirmed 1) 1
            (if (> (- clk last_step_ms) 2000) 3 2)))))

(define refresh_text
  (lambda ()
    (define cad_i (Math.floor (* cad_hz 60.0)))
    (define dom_i (Math.floor (* dom_freq 100.0)))
    (define sfm_i (Math.floor (* sfm 100.0)))
    (define st (status_code))
    (if (not (== total_steps cache_steps))
        {
          (set! cache_steps total_steps)
          (set! txt_steps (String.atom_to_string total_steps))
          (set! t_dirty 1)
        }
        #f)
    (if (not (== cad_i cache_cad))
        {
          (set! cache_cad cad_i)
          (set! txt_l1 (String.concat "步频 "
                        (String.concat (String.atom_to_string cad_i) " 步/分")))
          (set! t_dirty 1)
        }
        #f)
    (if (not (and (== dom_i cache_dom) (== sfm_i cache_sfm)))
        {
          (set! cache_dom dom_i)
          (set! cache_sfm sfm_i)
          (set! txt_l2 (String.concat "主频 "
                        (String.concat (fmt2 dom_freq)
                          (String.concat " Hz   SFM "
                            (fmt2 sfm)))))
          (set! t_dirty 1)
        }
        #f)
    (if (not (== st cache_st))
        {
          (set! cache_st st)
          (cond ((== st 0) { (set! txt_st "无数据") (set! st_r 140) (set! st_g 140) (set! st_b 140) })
                ((== st 1) { (set! txt_st "行走")   (set! st_r 0)   (set! st_g 200) (set! st_b 64) })
                ((== st 2) { (set! txt_st "未确认") (set! st_r 255) (set! st_g 160) (set! st_b 0) })
                (else      { (set! txt_st "静止")   (set! st_r 140) (set! st_g 140) (set! st_b 140) }))
          (set! t_dirty 1)
        }
        #f)
    ;; 文本变了就重算「裁剪后的实际绘制串」与大字数字的字号（不每帧算，见 fit_texts）
    (if (== t_dirty 1)
        { (set! t_dirty 0) (num_fit) (fit_texts) }
        #f)))

;; ---- 文本适应（宽 / 字号）--------------------------------------------------

;; 大字数字 + 单位「步」放不进可用宽 → 逐 px 收小字号（下限 8px）
(define num_fit
  (lambda ()
    (define px 8)
    {
      (set! px (fit_px txt_steps (- NUM_MAXW (+ UNIT_GAP (twb PFB TXT_STEPS_UNIT))) PFB))
      (set! NUM_PX px)
      #t }))

;; 每行文本按可用宽裁剪（放得下就原样返回、不分配）：状态词贴右缘，剩下的给第一行统计
(define fit_texts
  (lambda ()
    (define room 0)
    (define stw 0)
    {
      (set! st_show (clip_px txt_st (max2 (u 24) (- (- SW (* 2 PAD)) (u 32)))))
      (set! stw (tw st_show))
      (set! ST_X (- SW (+ PAD stw)))
      (if (< ST_X PAD) (set! ST_X PAD) #f)
      (set! room (- ST_X (+ PAD (u 6))))
      (set! l1_show (clip_px txt_l1 (max2 (u 24) room)))
      (set! l2_show (clip_px txt_l2 (max2 (u 24) (- SW (* 2 PAD)))))
      ;; 底栏：按钮右侧剩下的宽度给提示文字（放不下就整条不画）
      (set! room (- (- SW PAD) HINT_X))
      (set! hint_show (if (> room (u 24)) (clip_px "D / ENTER 也可清零" room) ""))
      ;; 波形区里的两行提示（水平居中由 draw_wave 现算）
      (set! miss1 (clip_px MISS1 (- SW (* 2 PAD))))
      (set! miss2 (clip_px MISS2 (- SW (* 2 PAD))))
      #t }))

;; ---- 版面计算（屏尺寸 + 宿主字号 → 全部几何量；单位一律是**屏幕 px**）----------
;;
;; 量出来的相对比例（320x240 + 中号 12px / 行高 15 基准）：
;;   顶栏 = 底栏 = round(1.6 × 中号行高)（基准 24）；栏内标题、状态词、按钮、提示文字
;;     一律按**墨迹盒**垂直居中（(栏高 − 墨高)/2），右上角「退出」经 (EX.set_bar_h) 居中；
;;   标题 x = 6K；大字数字墨迹顶 = 顶栏下 + 7K；数字与「步」间隙 = 4K（作为一组水平居中）；
;;   两行统计：第一行 = 大字行框底 + 16K，第二行再下 18K（但不小于行高 + 3K）；
;;   波形区 = 第二行之下（间隔 max(20K, 行高 + 5K)）到「底栏上沿 − 6K」，
;;     吃掉剩余高度；零线居中，幅值 0.3g = 区半高，波形横向铺满（160 点，每点 SW/160）；
;;   底栏：「清零」按钮 56×18 @ (8K, 栏内居中)，宽/高按标签实测宽与墨高撑开；
;;     提示文字接在按钮右侧（8K），放不下时裁剪。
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
      (set! LHM (line_h_of PM 15))
      (set! INKM (ink_h_of PM 11))
      ;; 大字：宿主语义「大号」（320x240 基准 16px）；装不下由 num_fit 再收
      (set! PFB (max2 (min2 (Math.round (Gfx.font_role_px 2)) 48) 8))
      (if (< PFB (+ PM 1)) (set! PFB (+ PM 1)) #f)
      (if (> PFB 48) (set! PFB 48) #f)
      (set! LHL (line_h_of PFB 19))
      (set! INKL (ink_h_of PFB 15))

      ;; ---- ② 顶栏 / 底栏：等高 = round(1.6 × 中号行高)；「退出」按钮在栏内居中 ----
      ;; 先 (EX.set_bar_h 0) 让 exit.scm 用**当前字号**重算按钮几何（拿到 EX.btn_h），
      ;; 再定栏高，最后 (EX.set_bar_h BAR_H) 让「退出」按钮在栏内垂直居中。
      (EX.set_bar_h 0)
      (set! BAR_H (max2 (Math.round (* 1.6 LHM)) EX.btn_h))
      (set! TOP_H BAR_H)
      (set! BOT_Y (- SH BAR_H))
      (EX.set_bar_h BAR_H)

      ;; ---- ③ 横向：内边距、标题、大字数字的可用宽 ----
      (set! PAD (u D_PAD))
      (set! TITLE_Y (vcenter TOP_H))
      (set! NUM_MAXW (- SW (* 2 PAD)))
      (set! UNIT_GAP (u D_UNIT_GAP))

      ;; ---- ④ 纵向：大字数字 → 两行统计 → 波形区（吃掉剩余高度）→ 底栏 ----
      (set! NUM_Y (+ TOP_H (u D_NUM_DY)))
      (set! L1_Y (+ (+ NUM_Y LHL) (u D_L1_DY)))
      (set! L2_Y (+ L1_Y (max2 (u D_ROW_DY) (+ LHM (u 3)))))
      (set! WAVE_Y0 (+ L2_Y (max2 (u D_WAVE_DY) (+ LHM (u 5)))))
      (set! WAVE_BOT (- BOT_Y (u D_WAVE_GAP)))
      ;; 极端组合（小屏 + 大字号）下给波形区留个最小高，宁可上移也不越过底栏
      (if (> WAVE_Y0 (- WAVE_BOT (u 24))) (set! WAVE_Y0 (- WAVE_BOT (u 24))) #f)
      (if (< WAVE_Y0 0) (set! WAVE_Y0 0) #f)
      (set! WAVE_H (max2 (- WAVE_BOT WAVE_Y0) 1))
      (set! WAVE_MID (+ WAVE_Y0 (Math.floor (/ WAVE_H 2))))
      (set! WAVE_SCALE (/ (/ (* 1.0 WAVE_H) 2.0) 0.3))      ; 0.3g = 半高
      (set! WAVE_STEP (max2 1 (Math.round (/ (* 1.0 SW) (* 1.0 WAVE_N)))))
      (set! MISS_Y1 (+ WAVE_Y0 (Math.round (* D_MISS_Y1 (* 1.0 WAVE_H)))))
      (set! MISS_Y2 (+ WAVE_Y0 (Math.round (* D_MISS_Y2 (* 1.0 WAVE_H)))))

      ;; ---- ⑤ 底栏：左端「清零」按钮（宽/高跟字号撑开）+ 右侧提示文字 ----
      (set! CLR_X (u D_CLR_X))
      (set! CLR_W (max2 (u D_CLR_W) (+ (tw "清零") (u 16))))
      (set! CLR_W (min2 CLR_W (max2 (- SW (* 2 CLR_X)) 8)))
      (set! CLR_H (max2 (u D_CLR_H) (+ INKM (u 4))))
      (set! CLR_H (min2 CLR_H (max2 (- BAR_H (u 2)) (+ INKM 1))))
      (set! CLR_Y (+ BOT_Y (max2 0 (Math.floor (/ (- BAR_H CLR_H) 2)))))
      (set! HINT_X (+ (+ CLR_X CLR_W) (u D_HINT_GAP)))

      ;; ---- ⑥ 文本适应（大字字号、各行裁剪）+ 诊断行 ----
      (num_fit)
      (fit_texts)
      (diag_layout)
      #t }))

;; 版面诊断行（e2e 探针据此断言，不必自己重算公式；每次 layout_init 一条）
(define diag_layout
  (lambda ()
    {
      (display "[pedometer] layout screen=") (display SW) (display "x") (display SH)
      (display " k=") (display (Math.to_fixed K 3))
      (display " sc=") (display (Math.to_fixed SC 3))
      (display " pm=") (display PM)
      (display " lhm=") (display LHM) (display " inkm=") (display INKM)
      (display " pfb=") (display PFB) (display " lhl=") (display LHL)
      (display " inkl=") (display INKL) (display " numpx=") (display NUM_PX)
      (display " bar=") (display BAR_H)
      (display " top=") (display TOP_H) (display " ty=") (display TITLE_Y)
      (display " exw=") (display EX.btn_w) (display " exh=") (display EX.btn_h)
      (display " numy=") (display NUM_Y) (display " unit=") (display UNIT_GAP)
      (display " l1=") (display L1_Y) (display " l2=") (display L2_Y)
      (display " lx=") (display PAD) (display " statx=") (display ST_X)
      (display " wave=") (display WAVE_Y0) (display ",") (display WAVE_H)
      (display ",") (display WAVE_MID) (display ",") (display WAVE_STEP)
      (display ",") (display WAVE_N)
      (display " wbot=") (display WAVE_BOT)
      (display " bot=") (display BOT_Y) (display ",") (display BAR_H)
      (display " clr=") (display CLR_X) (display ",") (display CLR_Y)
      (display ",") (display CLR_W) (display ",") (display CLR_H)
      (display " hint=") (display HINT_X)
      (display " miss=") (display MISS_Y1) (display ",") (display MISS_Y2)
      (newline)
      #t }))

;; 从后台/设置页返回：用户可能改过字号/分辨率，重排版面并重画
(define relayout
  (lambda ()
    {
      (set! t_dirty 1)
      (layout_init)
      (draw)
      #t }))

;; ---- 绘制 ------------------------------------------------------------------

(define hit_clear
  (lambda (px py)
    (if (and (>= px CLR_X) (< px (+ CLR_X CLR_W)))
        (if (and (>= py CLR_Y) (< py (+ CLR_Y CLR_H))) 1 0)
        0)))

(define draw_clear_button
  (lambda ()
    (define bg (if (== t_arm 1) 74 52))
    {
      (Gfx.fill_rect CLR_X CLR_Y CLR_W CLR_H bg (+ bg 2) (+ bg 12))
      (Gfx.draw_rect CLR_X CLR_Y CLR_W CLR_H 112 118 132)
      ;; 标签：水平居中（实测宽）、垂直居中（墨迹盒）
      (dt "清零"
          (+ CLR_X (Math.floor (/ (- CLR_W (tw "清零")) 2)))
          (+ CLR_Y (vcenter CLR_H))
          225 228 235)
    }))

;; 顶栏（标题 + 右上角「退出」按钮，两者都在栏内垂直居中）
(define draw_top
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW TOP_H 24 28 36)
      (dt "计步器" PAD TITLE_Y 150 210 255)
      (EX.draw_button)
    }))

;; 底栏（「清零」按钮 + 提示文字，两者都在栏内垂直居中）
(define draw_bottom
  (lambda ()
    {
      (Gfx.fill_rect 0 BOT_Y SW BAR_H 24 28 36)
      (draw_clear_button)
      (if (String.equals hint_show "")
          #f
          (dt hint_show HINT_X (+ BOT_Y (vcenter BAR_H)) 110 118 130))
    }))

;; 波形区：零线、阈值线、最近 WAVE_N 个采样（横向铺满屏宽）、峰值标记
(define draw_wave
  (lambda ()
    (define wy0 WAVE_Y0)
    (define wy1 (+ WAVE_Y0 WAVE_H))
    (define wym WAVE_MID)
    (define i 0)
    (define k 0)
    (define v0 0.0)
    (define v1 0.0)
    (define ya 0)
    (define yb 0)
    (define ty 0)
    (define rel 0)
    (define px 0)
    (define mtop 0)
    (define mbot 0)
    {
      (Gfx.fill_rect 0 wy0 SW WAVE_H 10 12 16)
      (Gfx.draw_line 0 wym (- SW 1) wym 58 60 66)
      ;; 阈值线（超过它才算候选点）
      (set! ty (- wym (Math.floor (* peak_thresh WAVE_SCALE))))
      (if (< ty wy0) (set! ty wy0) #f)
      (if (> ty wy1) (set! ty wy1) #f)
      (Gfx.draw_line 0 ty (- SW 1) ty 92 46 46)
      ;; 波形（尚无任何样本时不画，否则会得到一条假的零值直线）
      (set! k (- sample_total WAVE_N))
      (if (== sample_total 0) (set! i (- WAVE_N 1)) #f)   ; 无样本：i 直接置到循环终点，跳过波形
      (while (< i (- WAVE_N 1))
        {
          (set! v0 (ring_at (+ k i)))
          (set! v1 (ring_at (+ k (+ i 1))))
          (set! ya (- wym (Math.floor (* v0 WAVE_SCALE))))
          (set! yb (- wym (Math.floor (* v1 WAVE_SCALE))))
          (if (< ya wy0) (set! ya wy0) #f)
          (if (> ya wy1) (set! ya wy1) #f)
          (if (< yb wy0) (set! yb wy0) #f)
          (if (> yb wy1) (set! yb wy1) #f)
          (Gfx.draw_line (* i WAVE_STEP) ya (* (+ i 1) WAVE_STEP) yb 0 200 255)
          (set! i (+ i 1))
        })
      ;; 峰值标记（橙色竖线；marks 存的是候选点当时的绝对样本序号）
      (set! mtop (+ wy0 (u 4)))
      (set! mbot (+ wy0 (u 12)))
      (if (> mbot wy1) { (set! mtop wy0) (set! mbot (min2 wy1 (+ wy0 1))) } #f)
      (set! i 0)
      (while (< i 20)
        {
          (set! k (get_item marks i))
          (if (>= k 0)
              {
                (set! rel (- sample_total k))
                (if (and (>= rel 0) (< rel WAVE_N))
                    {
                      (set! px (* (- (- WAVE_N 1) rel) WAVE_STEP))
                      (Gfx.draw_line px mtop px mbot 255 96 0)
                    }
                    #f)
              }
              #f)
          (set! i (+ i 1))
        })
      (if (== has_data 0)
          {
            (dt miss1 (Math.floor (/ (- SW (tw miss1)) 2)) MISS_Y1 220 226 236)
            (dt miss2 (Math.floor (/ (- SW (tw miss2)) 2)) MISS_Y2 150 158 172)
          }
          #f)
    }))

(define draw
  (lambda ()
    (define nw 0)
    (define uw 0)
    (define x0 0)
    (refresh_text)
    (Gfx.fill_rect 0 0 SW SH 12 14 18)
    ;; 顶栏（标题 + 右上角「退出」，两者都在栏内垂直居中）
    (draw_top)
    ;; 总步数：大字与单位「步」作为一组水平居中（宽度实测，不用「9px/字」推算）
    (set! nw (twb NUM_PX txt_steps))
    (set! uw (twb NUM_PX TXT_STEPS_UNIT))
    (set! x0 (Math.floor (/ (- SW (+ (+ nw UNIT_GAP) uw)) 2)))
    (if (< x0 0) (set! x0 0) #f)
    (dtb NUM_PX txt_steps x0 NUM_Y 120 220 255)
    (dtb NUM_PX TXT_STEPS_UNIT (+ x0 (+ nw UNIT_GAP)) NUM_Y 190 200 210)
    ;; 两行统计 + 右侧状态词（同一行、同一基线高度）
    (dt l1_show PAD L1_Y 205 210 220)
    (dt l2_show PAD L2_Y 150 160 175)
    (dt st_show ST_X L1_Y st_r st_g st_b)
    ;; 波形 + 底栏（「清零」按钮 + 提示文字）
    (draw_wave)
    (draw_bottom)
    (Gfx.refresh)))

;; ---- 输入 ------------------------------------------------------------------

(define clear_steps
  (lambda ()
    (set! total_steps 0)
    (set! pending 0)
    (set! cache_steps -1)   ; 强制重建大字文本
    (set! t_arm 0)
    #t))

;; 键盘：D / Enter 清零（与 C 版 D 键同义；浏览器里可打印字符就是 ASCII）
(define handle_keys
  (lambda ()
    (define k (Key.take_press))
    (define hit 0)
    (while (not (== k 0))
      {
        (if (== k 13) (set! hit 1) #f)
        (if (== k 100) (set! hit 1) #f)   ; 'd'
        (if (== k 68) (set! hit 1) #f)    ; 'D'
        (set! k (Key.take_press))
      })
    (if (== hit 1) (clear_steps) #f)))

;; 触屏「清零」按钮：按下落在按钮内即武装，在同一按钮内松手才生效（拖出取消）
(define handle_touch
  (lambda ()
    (define down 0)
    (define px 0)
    (define py 0)
    (if (Touch.is_available)
        {
          (set! down (if (Touch.is_pressed) 1 0))
          (set! px (Touch.x))
          (set! py (Touch.y))
          (if (== down 1)
              {
                (if (== t_prev 0)
                    (set! t_arm (if (== (hit_clear px py) 1) 1 0))
                    #f)
                (set! t_prev 1)
              }
              {
                (if (and (== t_prev 1) (== t_arm 1))
                    (if (== (hit_clear px py) 1) (clear_steps) #f)
                    #f)
                (set! t_prev 0)
              })
        }
        #f)))

;; ---- 每拍 ------------------------------------------------------------------

(define tick
  (lambda ()
    (define now 0)
    (define dt 0)
    (define mag 0.0)
    ;; ① 逻辑时钟：只取差值（32 位宿主的 System.timestamp = 纪元毫秒 mod 2^27，
    ;;    差值为负即发生了回绕），再钳到 [1,250]ms 防止挂起后一次补采过多
    (set! now (System.timestamp))
    (set! dt (- now prev_now))
    (if (< dt 0) (set! dt (+ dt TS_WRAP)) #f)
    (set! prev_now now)
    (if (< dt 1) (set! dt 1) #f)
    (if (> dt 250) (set! dt 250) #f)
    (set! clk (+ clk dt))

    ;; ② 读一次加速度模值（浏览器传感器约 20Hz 更新，本拍值在下面的网格里零阶保持）
    (set! mag (Imu.accel_mag))
    (if (number? mag)
        { (set! has_data 1) (set! last_acc mag) }
        { (set! has_data 0) (set! primed 0) })

    ;; ③ 100Hz 网格采样（宿主定时器可能一次跨过多个 10ms 槽）
    (if (== has_data 1)
        (while (>= clk next_sample_ts)
          {
            (process_sample last_acc next_sample_ts)
            (set! next_sample_ts (+ next_sample_ts SAMPLE_MS))
          })
        (if (< next_sample_ts clk)
            (set! next_sample_ts (+ clk SAMPLE_MS))
            #f))

    ;; ④ 每 1s 频域交叉验证（累计样本够一个 FFT 窗口才做）
    (if (>= clk next_valid_ts)
        {
          (if (>= sample_total FFT_N) (freq_validate) #f)
          (set! next_valid_ts (+ next_valid_ts VALID_MS))
          (if (< next_valid_ts clk) (set! next_valid_ts (+ clk VALID_MS)) #f)
        }
        #f)

    ;; ⑤ 输入 + 退出通道（EX.check 每拍轮询返回请求与右上角按钮）
    (handle_keys)
    (handle_touch)
    (EX.check)

    ;; ⑥ 重绘节流（≈15fps）
    (if (>= clk next_draw_ts)
        {
          (set! next_draw_ts (+ clk DRAW_MS))
          (draw)
        }
        #f)

    ;; ⑦ 诊断行（供宿主回归台/浏览器 e2e 做数值断言）
    (if (>= clk next_diag_ts)
        {
          (set! next_diag_ts (+ clk DIAG_MS))
          (display "[pedometer] steps=")
          (display total_steps)
          (display " pending=")
          (display pending)
          (display " cad=")
          (display (Math.to_fixed cad_hz 2))
          (display " dom=")
          (display (Math.to_fixed dom_freq 2))
          (display " sfm=")
          (display (Math.to_fixed sfm 2))
          (display " conf=")
          (display confirmed)
          (display " data=")
          (display has_data)
          (display " samples=")
          (display sample_total)
          (newline)
        }
        #f)))

;; 收尾：停掉本 App 的定时器（实例即将销毁，这里只做礼节性清理）
(define stop
  (lambda ()
    (if (> timer 0) (System.clear_timeout timer) #f)
    (display "[pedometer] bye")
    (newline)))

;; ---- 启动 ------------------------------------------------------------------

;; 启动作业：先现算版面（屏尺寸 + 宿主字号 → 全部几何、含「退出」按钮在栏内居中），
;; 于是首帧就用正确的几何；再装退出通道并开定时器。
(layout_init)
(init_tables)
(EX.install_with draw)
(EX.on_resume relayout)   ; 从后台/设置页回来：用户可能改过字号/分辨率 → 重排 + 重画
(EX.on_exit stop)
(set! prev_now (System.timestamp))
(set! clk 0)
(set! next_sample_ts 0)
(set! next_valid_ts VALID_MS)
(set! next_draw_ts 0)
(set! next_diag_ts 0)
(set! last_step_ms (- 0 1000))
(draw)
(set! timer (System.set_interval TICK_MS (lambda () (tick))))
(display "[pedometer] start fs=")
(display FS)
(display " tick=")
(display TICK_MS)
(newline)
