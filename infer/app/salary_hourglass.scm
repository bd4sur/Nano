;@id=salary_hourglass
;@title=薪水沙漏
;@version=2026-12-17
;; ============================================================================
;; 薪水沙漏（Salary Hourglass）—— 灵机应用程序（Nano-WASM-GUI）
;;
;; 参照 app/hourglass.scm 的界面与交互约定，做一个「不受控」的沙漏：
;;   · 沙漏不由滑杆/启停按钮控制，只由真实时间与用户设置的作息驱动；
;;   · 用户可点底部三枚按钮设置：月薪（元）、每日上班时间、每日下班时间；
;;   · 日期/工作日判断基于 app/lib/almanac.scm（农历/节气/日期算法），
;;     节假日规则封装在 app/lib/workday.scm；
;;   · 当月工作日数 → 日薪；日薪 ÷ (下班−上班) 秒 → 每秒挣钱速率（分/秒）；
;;   · 沙漏粒子由 (native Flip) 的 FLIP 流体求解器真实模拟：重力恒定向下 -9.8，
;;     目标百分比 = 今日已工作时间 / 当日总工时；使用 Flip 既有的 throttle 瓶颈
;;     节流机制（0全开..100堵住）闭环控制流速，使下腔粒子数跟踪目标百分比。
;;   · 信息栏显示：日薪、今日已挣、挣钱速率（分/秒）、本月工作日数、上下班时段。
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数、没有一元取负（写 (- 0 x)）；
;;   没有 let/list/map/append；define 只写在模块顶层或 lambda 体最外层，块内只 set!；
;;   cond 每子句只接受单个表达式；/ 与 mod 恒返回浮点（整数除法用 AL.idiv/imod）；
;;   0 是 #t 意义上的真值，布尔判断一律显式比较；'() 是静态对象，空表一律 (cdr '(0))。
;; ============================================================================

(native Gfx)
(native Flip)
(native Math)
(native String)
(native System)
(native Touch)
(native Time)
(native App)
(native Diag)

(import AL "app/lib/almanac.scm")
(import W  "app/lib/workday.scm")
(import BTN "app/lib/button.scm")
(import EX "app/lib/exit.scm")

;; ---- 配色（深色 HUD，与其它灵机 App 同一套观感）-----------------------------
(define BG0_R 8)   (define BG0_G 11)  (define BG0_B 18)
(define BG1_R 19)  (define BG1_G 25)  (define BG1_B 38)
(define CARD_R 20) (define CARD_G 27) (define CARD_B 38)
(define EDGE_R 56) (define EDGE_G 72) (define EDGE_B 96)
(define SLOT_R 12) (define SLOT_G 17) (define SLOT_B 27)
(define TXT_R 236) (define TXT_G 242) (define TXT_B 250)
(define DIM_R 138) (define DIM_G 152) (define DIM_B 172)
(define ACC_R 255) (define ACC_G 198) (define ACC_B 96)
(define BLUE_R 104) (define BLUE_G 168) (define BLUE_B 246)
(define GRN_R 110) (define GRN_G 231) (define GRN_B 168)
(define RED_R 255) (define RED_G 134) (define RED_B 142)
(define SAND_R 228) (define SAND_G 164) (define SAND_B 68)
(define SANDHI_R 255) (define SANDHI_G 228) (define SANDHI_B 162)
(define RIM_R 44) (define RIM_G 56) (define RIM_B 74)
(define RIMGLOW_R 34) (define RIMGLOW_G 48) (define RIMGLOW_B 70)

;; ---- 版面（由 layout_init 现算；下面初值是 320×240 基准）---------------------
(define SW 320)
(define SH 240)
(define SX 1.0)
(define SY 1.0)
(define SC 1.0)
(define K 1.0)
(define PMW 12)
(define PLW 16)
(define PM 12)
(define PL 16)
(define LHM 15)
(define INKM 11)
(define INKL 13)
(define HDR_H 26)
(define SET_H 48)
(define SET_Y 192)
(define BTN_H 18)
(define BTN_GAP 4)
(define SET_PAD 4)
(define BTN1_X 4) (define BTN1_Y 196) (define BTN1_W 312)
(define BTN2_X 4) (define BTN2_Y 218) (define BTN2_W 154)
(define BTN3_X 162) (define BTN3_Y 218) (define BTN3_W 154)
(define BTN4_X 258) (define BTN4_Y 196) (define BTN4_W 58) (define BTN4_H 18)
(define LCX 4) (define LCY 30) (define LCW 141) (define LCH 158)
(define RCX 149) (define RCY 30) (define RCW 167) (define RCH 158)
(define CARD_RAD 8)
(define INFO_PAD 8)
(define INFO_ROW_H 23)
(define HG_CX 74.5) (define HG_Y0 40) (define HG_Y1 178) (define HG_NY 109)
(define HG_TH 69) (define HG_BH 69)
(define HG_THALF 50.0) (define HG_NHALF 5.0)
(define fl_fit_a 100) (define fl_fit_b 130)
(define fl_fit_w 1.0) (define fl_fit_h 1.0)
(define fl_scale_w 1.0) (define fl_scale_h 1.0)
(define fl_scale 140.0) (define fl_scale_eff 140.0)
(define TICK_MS 33)
(define FLIP_RES 28)
(define FLIP_SEED 20261217)
;; Flip 流体视口（由 layout_init 现算）及控制状态
(define HG_VX 24) (define HG_VY 40) (define HG_VW 100) (define HG_VH 134)
;; Flip 物理网格范围（由固定 pool_w/分辨率推导；用于把粒子范围标定到绘制的沙漏壁）
(define FL_POOL_W 0.7659574468)  ;; = 0.72/0.94，与绘制玻璃外框宽高比一致
(define FL_NX 22) (define FL_NY 28)
(define FL_H 0.0357143) (define FL_R 0.0107143)
(define FL_MINX 0.0464286) (define FL_MAXX 0.7392857)
(define FL_MINY 0.0464286) (define FL_MAXY 0.9535714)
(define FL_WX 0.7857143) (define FL_HY 1.0)
(define flip_total 0)
(define flip_upper 0)
(define flip_lower 0)
(define flip_target 0)
(define flip_thr 70.0)      ;; 当前节流百分比（0=全开，100=堵住）
(define flip_dither 0.0)    ;; 小数节流值的帧间抖动累加器
(define flip_ti 100)        ;; 本帧传给 Flip.step 的整数节流值
(define flip_dt 0.01)       ;; 运行时物理步长（throttle 固定为 1，用 dt 平滑控速）
(define flip_settle 0)      ;; 下班后让剩余沙子落到底的沉降帧计数
(define flip_prev_working 0)
(define now_sod_f 0.0)      ;; 连续秒（含亚秒），避免目标进度每秒跳变
(define flip_dirty 1)
(define flip_ready 0)
;; 目标流量（粒子/步）→ 初始步长（秒）的粗略前馈表（throttle=1, dt=0.01 基准）
(define FF_RATES '(0.0005 0.0012 0.004 0.008 0.014 0.025 0.040 0.054 0.084 0.142))
(define FF_DTS   '(0.0015 0.0020 0.0030 0.0040 0.0060 0.0080 0.0100 0.0120 0.0140 0.0160))
;; 自带数字键盘（模态）几何
(define KP_X 24) (define KP_Y 10) (define KP_W 272) (define KP_H 220)
(define KP_RAD 10) (define KP_PAD 8)
(define KP_TITLE_Y 18) (define KP_INPUT_Y 37) (define KP_INPUT_H 24)
(define KP_HINT_Y 65) (define KP_GRID_Y 84) (define KP_GRID_H 138)
(define KP_KEY_GAP 4) (define KP_KEY_W 61) (define KP_KEY_H 31)

;; ---- 设置与派生状态 --------------------------------------------------------
(define salary_cents 1000000)       ;; 默认月薪 10000.00 元（单位：分）
(define start_sec 32400)            ;; 默认 09:00
(define end_sec 64800)              ;; 默认 18:00

(define TZ_SEC 28800)
(define now_y 2026) (define now_m 1) (define now_d 1)
(define now_sod 0) (define now_h 0) (define now_mi 0)
(define now_wd 0)
(define today_workday #f)
(define workdays_month 0)
(define work_sec 32400)
(define daily_cents 0)
(define base_rate 0.0)
(define cur_rate 0.0)
(define earned_cents 0.0)
(define progress 0.0)
(define working_now 0)
(define elapsed_sec 0)
(define status_code 0)

;; 派生量缓存键（避免每帧重算整月工作日 / 重造短字符串）
(define calc_dk -1)
(define calc_sal -1)
(define calc_st -1)
(define calc_en -1)

;; 文本缓存
(define txt_sal "")
(define txt_st "")
(define txt_en "")
(define txt_daily "")
(define txt_earned "")
(define txt_rate "")
(define txt_date "")
(define txt_workdays "")
(define txt_shift "")
(define txt_status "")
(define raw_sal -1) (define raw_st -1) (define raw_en -1)
(define raw_daily -1) (define raw_earned -1)
(define raw_rate -1) (define raw_rate_on -1)
(define raw_dy -1) (define raw_dm -1) (define raw_dd -1) (define raw_dmi -1)
(define raw_workdays -1) (define raw_shift_st -1) (define raw_shift_en -1)
(define raw_status -1)

;; 动画 / 诊断
(define anim_t 0.0)
(define last_ms 0)
(define diag_t 0)
(define timer 0)
(define exiting 0)
(define touched_modal 0)

;; 自绘数字键盘状态
(define kp_open 0)
(define kp_mode 0)          ;; 1=月薪 2=上班时间 3=下班时间
(define kp_text "")
(define kp_title "")
(define kp_hint "")
(define kp_error "")
(define kp_press -1)
(define kp_pos 0)           ;; 时间模式当前编辑位（0..3，对应 HHMM，自动跳过冒号）

;; 按钮（app/lib/button.scm 描述表）
(define b_sal (BTN.new))
(define b_start (BTN.new))
(define b_end (BTN.new))
(define b_mode (BTN.new))
(define flip_grid 0)          ;; 0=粒子模式 1=网格模式
(define txt_mode "模式 粒子")
(define raw_grid -1)

;; 星期名（周一=0 .. 周日=6）
(define WEEK_CN '("一" "二" "三" "四" "五" "六" "日"))

;; ---- 基础工具 --------------------------------------------------------------
(define rnd (lambda (x) (Math.round x)))
(define mx (lambda (a b) (if (> a b) a b)))
(define mn (lambda (a b) (if (< a b) a b)))
(define absf (lambda (x) (if (< x 0.0) (- 0 x) x)))
(define clampg (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
(define u (lambda (n) (if (<= n 0) 0 (mx 1 (rnd (* n K))))))
(define vcen (lambda (y h) (+ y (mx 0 (Math.floor (/ (- h INKM) 2.0))))))
(define vcen_l (lambda (y h) (+ y (mx 0 (Math.floor (/ (- h INKL) 2.0))))))

(define tw (lambda (px s) (Gfx.text_width_px px s)))
(define tw_b (lambda (s) (Gfx.text_width_px_w PM 1 s)))

(define draw_t (lambda (px s x y r g b)
    (Gfx.draw_text_px px s (rnd x) (rnd y) r g b)))
(define draw_tb (lambda (px s x y r g b)
    (Gfx.draw_text_px_w px 1 s (rnd x) (rnd y) r g b)))
(define draw_tr (lambda (px s right y r g b)
    (draw_t px s (- right (tw px s)) y r g b)))
(define draw_trb (lambda (s right y r g b)
    (draw_tb PM s (- right (tw_b s)) y r g b)))

;; 0 起两位数字符串（0..99）
(define pad2 (lambda (n)
    (String.slice (String.atom_to_string (+ n 100)) 1 3)))

;; 整数分 → "1234.56"
(define fmt_money (lambda (cents)
    (define c (Math.round cents))
    (define ip (Math.floor (/ c 100.0)))
    (define fp (- c (* ip 100.0)))
    (String.concat (String.atom_to_string ip)
                   (String.concat "." (String.slice (String.atom_to_string (+ fp 100.0)) 1 3)))))

;; 浮点数 → 4 位小数（避免 Math.to_fixed 在 32 位宿主留尾巴）
(define fmt_fixed4 (lambda (v)
    (define neg 0)
    (define av v)
    (define ip 0)
    (define fp 0.0)
    (if (< v 0.0) { (set! neg 1) (set! av (- 0 v)) } #f)
    (set! ip (Math.floor av))
    (set! fp (Math.round (* (- av ip) 10000.0)))
    (if (>= fp 10000.0) { (set! ip (+ ip 1)) (set! fp (- fp 10000.0)) } #f)
    (String.concat (if (== neg 1) "-" "")
                   (String.concat (String.atom_to_string ip)
                       (String.concat "."
                           (String.slice (String.atom_to_string (+ fp 10000.0)) 1 5))))))

(define fmt_time_sec (lambda (sec)
    (define s (if (< sec 0) 0 sec))
    (define h (AL.idiv s 3600))
    (define m (AL.idiv (- s (* h 3600)) 60))
    (String.concat (pad2 h) (String.concat ":" (pad2 m)))))

;; 秒 → 4 位 HHMM 数字串（时间键盘编辑用，显示时自动补冒号）
(define time_digits (lambda (sec)
    (define s (if (< sec 0) 0 sec))
    (define h (AL.idiv s 3600))
    (define m (AL.idiv (- s (* h 3600)) 60))
    (String.concat (pad2 h) (pad2 m))))

;; ---- 输入解析（全部纯整数，避免 wasm32 浮点精度影响）----------------------
;; 解析 s[a..b) 的十进制数字；无效返回 -1
(define parse_digits (lambda (s a b)
    (define i a)
    (define v 0)
    (define ok 1)
    (define ch 0)
    (if (>= a b) (set! ok 0) #f)
    (while (and (< i b) (== ok 1))
      {
        (set! ch (String.charCodeAt i s))
        (if (and (>= ch 48) (<= ch 57))
            (set! v (+ (* v 10) (- ch 48)))
            (set! ok 0))
        (set! i (+ i 1))
      })
    (if (== ok 1) v -1)))

;; "10000" / "10000.5" → 分；无效返回 -1
(define parse_money (lambda (s)
    (define n (String.length s))
    (define a 0)
    (define b n)
    (define i 0)
    (define ch 0)
    (define v 0)
    (define frac 0)
    (define fdig 0)
    (define dot 0)
    (define dig 0)
    (define ok 1)
    (while (and (< a n) (== (String.charCodeAt a s) 32)) (set! a (+ a 1)))
    (while (and (> b a) (== (String.charCodeAt (- b 1) s) 32)) (set! b (- b 1)))
    (set! i a)
    (while (< i b)
      {
        (set! ch (String.charCodeAt i s))
        (if (and (>= ch 48) (<= ch 57))
            {
              (set! dig 1)
              (if (== dot 0)
                  (set! v (+ (* v 10) (- ch 48)))
                  (if (< fdig 2)
                      { (set! frac (+ (* frac 10) (- ch 48)))
                        (set! fdig (+ fdig 1)) }
                      #f))
            }
            (if (and (== ch 46) (== dot 0))
                (set! dot 1)
                (set! ok 0)))
        (set! i (+ i 1))
      })
    (if (== ok 0) -1
        (if (== dig 0) -1
            {
              (if (== fdig 1) (set! frac (* frac 10)) #f)
              (+ (* v 100) frac)
            }))))

;; "09:00" → 当日秒数；无效返回 -1
(define parse_time (lambda (s)
    (define n (String.length s))
    (define a 0)
    (define b n)
    (define i 0)
    (define c -1)
    (define h 0)
    (define m 0)
    (while (and (< a n) (== (String.charCodeAt a s) 32)) (set! a (+ a 1)))
    (while (and (> b a) (== (String.charCodeAt (- b 1) s) 32)) (set! b (- b 1)))
    (set! i a)
    (while (and (< i b) (< c 0))
      {
        (if (== (String.charCodeAt i s) 58) (set! c i) #f)
        (set! i (+ i 1))
      })
    (if (< c 0) -1
        {
          (set! h (parse_digits s a c))
          (set! m (parse_digits s (+ c 1) b))
          (if (or (< h 0) (< m 0)) -1
              (if (or (> h 23) (> m 59)) -1
                  (+ (* h 3600) (* m 60))))
        })))

;; ---- 日期/时间与派生计算 ---------------------------------------------------
(define update_now (lambda ()
    (define ud 0)
    (define us 0)
    (define d 0)
    (define s 0)
    (define ym #f)
    (set! ud (Math.round (Time.utc_days)))
    (set! us (+ (Math.round (Time.utc_sod)) TZ_SEC))
    (set! d ud)
    (set! s us)
    (if (>= s 86400) { (set! s (- s 86400)) (set! d (+ d 1)) } #f)
    (set! ym (AL.ymd d))
    (set! now_y (get_item ym 0))
    (set! now_m (get_item ym 1))
    (set! now_d (get_item ym 2))
    (set! now_sod s)
    (set! now_h (AL.idiv s 3600))
    (set! now_mi (AL.idiv (- s (* now_h 3600)) 60))
    (set! now_wd (W.dow now_y now_m now_d))
    #undefined))

(define update_derived (lambda ()
    (define dk 0)
    (set! dk (+ (+ (* now_y 10000) (* now_m 100)) now_d))
    (if (or (not (== dk calc_dk)) (not (== start_sec calc_st)) (not (== end_sec calc_en)))
        (set! flip_dirty 1)
        #f)
    (if (or (not (== dk calc_dk))
            (not (== salary_cents calc_sal))
            (not (== start_sec calc_st))
            (not (== end_sec calc_en)))
        {
          (set! calc_dk dk)
          (set! calc_sal salary_cents)
          (set! calc_st start_sec)
          (set! calc_en end_sec)
          (set! work_sec (- end_sec start_sec))
          (if (<= work_sec 0) (set! work_sec 1) #f)
          (set! today_workday (W.is_workday now_y now_m now_d))
          (set! workdays_month (W.workdays_in_month now_y now_m))
          (if (> workdays_month 0)
              (set! daily_cents (AL.idiv salary_cents workdays_month))
              (set! daily_cents 0))
          (set! base_rate (/ (* 1.0 daily_cents) work_sec))
        }
        #f)
    (if today_workday
        (if (< now_sod_f start_sec)
            { (set! working_now 0) (set! elapsed_sec 0) (set! progress 0.0) }
            (if (>= now_sod_f end_sec)
                { (set! working_now 0) (set! elapsed_sec work_sec) (set! progress 1.0) }
                {
                  (set! working_now 1)
                  (set! elapsed_sec (- now_sod_f start_sec))
                  (set! progress (/ elapsed_sec work_sec))
                }))
        { (set! working_now 0) (set! elapsed_sec 0) (set! progress 0.0) })
    (set! cur_rate (if (== working_now 1) base_rate 0.0))
    (set! earned_cents (* (* 1.0 daily_cents) progress))
    (if (not today_workday)
        (set! status_code 0)
        (if (< now_sod_f start_sec)
            (set! status_code 1)
            (if (>= now_sod_f end_sec)
                (set! status_code 3)
                (set! status_code 2))))
    #undefined))

(define refresh_texts (lambda ()
    (define ec 0)
    (define rv 0)
    (define s "")
    ;; 月薪
    (if (not (== salary_cents raw_sal))
        {
          (set! raw_sal salary_cents)
          (set! txt_sal (String.concat "月薪 " (String.concat (fmt_money salary_cents) " 元")))
          (BTN.set_label b_sal txt_sal)
        }
        #f)
    ;; 上下班时间
    (if (not (== start_sec raw_st))
        {
          (set! raw_st start_sec)
          (set! txt_st (String.concat "上班 " (fmt_time_sec start_sec)))
          (BTN.set_label b_start txt_st)
        }
        #f)
    (if (not (== end_sec raw_en))
        {
          (set! raw_en end_sec)
          (set! txt_en (String.concat "下班 " (fmt_time_sec end_sec)))
          (BTN.set_label b_end txt_en)
        }
        #f)
    ;; 日薪
    (if (not (== daily_cents raw_daily))
        {
          (set! raw_daily daily_cents)
          (set! txt_daily (String.concat (fmt_money daily_cents) " 元"))
        }
        #f)
    ;; 已挣（按分取整，值变才重建字符串）
    (set! ec (Math.round earned_cents))
    (if (not (== ec raw_earned))
        {
          (set! raw_earned ec)
          (set! txt_earned (String.concat (fmt_money ec) " 元"))
        }
        #f)
    ;; 速率（精确到个位数：整数分/秒）
    (set! rv (Math.round cur_rate))
    (if (or (not (== rv raw_rate)) (not (== working_now raw_rate_on)))
        {
          (set! raw_rate rv)
          (set! raw_rate_on working_now)
          (set! txt_rate (String.concat (String.atom_to_string rv) " 分/秒"))
        }
        #f)
    ;; 日期时间
    (if (or (not (== now_y raw_dy)) (not (== now_m raw_dm))
            (not (== now_d raw_dd)) (not (== now_mi raw_dmi)))
        {
          (set! raw_dy now_y) (set! raw_dm now_m)
          (set! raw_dd now_d) (set! raw_dmi now_mi)
          (set! txt_date (String.concat (String.atom_to_string now_y)
                           (String.concat "-" (String.concat (pad2 now_m)
                             (String.concat "-" (String.concat (pad2 now_d)
                               (String.concat " 周" (String.concat (get_item WEEK_CN now_wd)
                                 (String.concat " "
                                   (String.concat (pad2 now_h) (String.concat ":" (pad2 now_mi))))))))))))
        }
        #f)
    ;; 本月工作日
    (if (not (== workdays_month raw_workdays))
        {
          (set! raw_workdays workdays_month)
          (set! txt_workdays (String.concat "本月工作日 "
                                (String.concat (String.atom_to_string workdays_month) " 天")))
        }
        #f)
    ;; 上下班时段
    (if (or (not (== start_sec raw_shift_st)) (not (== end_sec raw_shift_en)))
        {
          (set! raw_shift_st start_sec)
          (set! raw_shift_en end_sec)
          (set! txt_shift (String.concat "时段 "
                             (String.concat (fmt_time_sec start_sec)
                               (String.concat " - " (fmt_time_sec end_sec)))))
        }
        #f)
    ;; 状态
    (if (not (== status_code raw_status))
        {
          (set! raw_status status_code)
          (if (== status_code 0) (set! s "休息日")
              (if (== status_code 1) (set! s "工作日 未上班")
                  (if (== status_code 3) (set! s "工作日 已下班")
                      (set! s "工作日 工作中"))))
          (set! txt_status s)
        }
        #f)
    ;; 模式按钮标签
    (if (not (== flip_grid raw_grid))
        {
          (set! raw_grid flip_grid)
          (if (== flip_grid 1)
              (set! txt_mode "模式 网格")
              (set! txt_mode "模式 粒子"))
          (BTN.set_label b_mode txt_mode)
        }
        #f)
    #undefined))

;; ---- 版面初始化 ------------------------------------------------------------
(define layout_init (lambda ()
    (define fi #null)
    (define gm #null)
    (define gap 0)
    (define innerw 0)
    (define innerh 0)
    (define gw 0.0)
    (define gh 0.0)
    (define availw 0)
    (define bw2 0)
    (set! SW (mx 1 (rnd (Gfx.width))))
    (set! SH (mx 1 (rnd (Gfx.height))))
    (set! SX (/ (* 1.0 SW) 320.0))
    (set! SY (/ (* 1.0 SH) 240.0))
    (set! SC (mx 0.1 (mn SX SY)))
    (set! PMW (clampg (rnd (Gfx.font_role_px 1)) 8 48))
    (set! PLW (clampg (rnd (Gfx.font_role_px 2)) 8 48))
    (set! PM PMW)
    (set! PL PLW)
    (if (< PL PM) (set! PL PM) #f)
    (set! fi (Gfx.font_info_px PM))
    (set! LHM (if (list? fi) (mx 1 (rnd (get_item fi 2))) 15))
    (set! gm (Gfx.glyph_metrics (+ 512 PM) 20013))
    (set! INKM (if (list? gm) (mx 1 (rnd (+ (get_item gm 1) (get_item gm 2)))) 11))
    (set! fi (Gfx.font_info_px PL))
    (if (list? fi) #f #f)
    (set! gm (Gfx.glyph_metrics (+ 512 PL) 20013))
    (set! INKL (if (list? gm) (mx 1 (rnd (+ (get_item gm 1) (get_item gm 2)))) 13))
    ;; 控件厚度比例：既跟画布缩放，也跟字号（避免大字号挤在固定厚度里）
    (set! K (mn (mx SC (/ (* 1.0 PM) 12.0)) (mx SY 0.25)))
    ;; 顶栏高度：至少 1.6 行，且放得下右上角退出按钮
    (EX.set_bar_h 0)
    (set! HDR_H (mx (rnd (* 1.6 LHM)) EX.btn_h))
    (EX.set_bar_h HDR_H)
    ;; 底部三枚设置按钮：两行（月薪一行，上班/下班一行）
    (set! BTN_H (mx (u 18) (+ INKM (u 6))))
    (set! BTN_GAP (u 4))
    (set! SET_PAD (u 4))
    (set! SET_H (+ (+ (* 2 BTN_H) BTN_GAP) (* 2 SET_PAD)))
    (set! SET_Y (- SH SET_H))
    (set! BTN1_X (u 4))
    (set! BTN1_Y (+ SET_Y SET_PAD))
    (set! BTN4_W (mx (u 64) (+ (tw PM "模式 网格") (u 12))))
    (set! BTN1_W (- (- (- SW (* 2 (u 4))) BTN_GAP) BTN4_W))
    (set! BTN4_X (+ (+ BTN1_X BTN1_W) BTN_GAP))
    (set! BTN4_Y BTN1_Y)
    (set! BTN4_H BTN_H)
    (set! BTN2_Y (+ (+ SET_Y SET_PAD) (+ BTN_H BTN_GAP)))
    (set! BTN2_W (Math.floor (/ (- (- SW (* 2 (u 4))) BTN_GAP) 2.0)))
    (set! BTN2_X (u 4))
    (set! BTN3_Y BTN2_Y)
    (set! BTN3_X (+ (+ BTN2_X BTN2_W) BTN_GAP))
    (set! BTN3_W (- (- SW (u 4)) BTN3_X))
    ;; 内容区两张卡片
    (set! LCY (+ HDR_H (u 4)))
    (set! LCH (- (- SET_Y (u 4)) LCY))
    (if (< LCH 24) (set! LCH 24) #f)
    (set! gap (u 4))
    (set! availw (- (- SW (* 2 (u 4))) gap))
    (set! LCW (Math.floor (* availw 0.45)))
    (set! LCX (u 4))
    (set! RCX (+ (+ LCX LCW) gap))
    (set! RCW (- (- SW (u 4)) RCX))
    (set! RCY LCY)
    (set! RCH LCH)
    (set! CARD_RAD (mx 4 (u 8)))
    ;; 信息栏行高
    (set! INFO_PAD (u 8))
    (set! INFO_ROW_H (mx 1 (Math.floor (/ (* 1.0 (- LCH (* 2 INFO_PAD))) 6.0))))
    ;; ---- Flip 物理范围 + 玻璃几何：固定物理比例，适配任意屏幕宽高比 ----
    ;; flip.c 的网格尺寸（FLIP_RES=28、FL_POOL_W=0.72/0.94 时实际为 nx=22、ny=28）：
    ;;   nx = floor(pool_w*res)+1, ny=28, h=max(pool_w/nx, 1/ny), r=0.3/res
    ;; 粒子中心可达范围 = [h+r,(nx-1)h-r] × [h+r,(ny-1)h-r]。
    ;; 先确定物理粒子范围，再让绘制的玻璃外框保持相同宽高比（并留 3px 粒子包络），
    ;; 把整个玻璃等比适配进左卡片；这样任意分辨率/1:1 屏下，物理沙漏与壁都重合。
    (set! innerw (- LCW (* 2 (u 8))))
    (set! innerh (- LCH (* 2 (u 8))))
    (if (< innerw 8) (set! innerw 8) #f)
    (if (< innerh 8) (set! innerh 8) #f)
    (set! FL_NX (+ (Math.floor (* FL_POOL_W FLIP_RES)) 1))
    (set! FL_NY FLIP_RES)
    (set! FL_H (mx (/ FL_POOL_W FL_NX) (/ 1.0 FL_NY)))
    (set! FL_R (/ 0.3 FLIP_RES))
    (set! FL_MINX (+ FL_H FL_R))
    (set! FL_MAXX (- (* (- FL_NX 1) FL_H) FL_R))
    (set! FL_MINY (+ FL_H FL_R))
    (set! FL_MAXY (- (* (- FL_NY 1) FL_H) FL_R))
    (set! FL_WX (* FL_NX FL_H))
    (set! FL_HY (* FL_NY FL_H))
    (set! fl_fit_w (mx 0.001 (- FL_MAXX FL_MINX)))
    (set! fl_fit_h (mx 0.001 (- FL_MAXY FL_MINY)))
    ;; 整数像素/世界单位比例：同时满足宽、高放得下（减 3px 给 3x3 粒子包络）
    (set! fl_scale_w (/ (mx 1.0 (- innerw 3.0)) fl_fit_w))
    (set! fl_scale_h (/ (mx 1.0 (- innerh 3.0)) fl_fit_h))
    (set! fl_scale (mn fl_scale_w fl_scale_h))
    (set! HG_VH (mx 1 (Math.floor fl_scale)))   ;; pool_h=1 -> 渲染比例 = vh
    (set! fl_scale_eff (* 1.0 HG_VH))
    ;; 绘制玻璃外框 = 物理粒子范围×比例 + 3px 包络
    (set! gw (+ (* fl_fit_w fl_scale_eff) 3.0))
    (set! gh (+ (* fl_fit_h fl_scale_eff) 3.0))
    (if (< gw 8.0) (set! gw 8.0) #f)
    (if (< gh 8.0) (set! gh 8.0) #f)
    (set! HG_CX (+ (+ LCX (/ (* 1.0 LCW) 2.0)) 0.0))
    (set! HG_Y0 (+ (+ LCY (/ (* 1.0 LCH) 2.0)) (* (- 0 gh) 0.5)))
    (set! HG_Y1 (+ HG_Y0 gh))
    (set! HG_NY (+ HG_Y0 (* gh 0.5)))
    (set! HG_TH (- HG_NY HG_Y0))
    (set! HG_BH (- HG_Y1 HG_NY))
    (set! HG_THALF (* gw 0.5))
    (set! HG_NHALF (mx (* HG_THALF 0.085) (+ (* 2.0 K) 1.0)))
    ;; 物理网格中心 → 玻璃中心；粒子 3x3 包络贴住玻璃外框
    (set! HG_VW (mx 1 (rnd (* fl_scale_eff FL_WX))))
    (set! HG_VX (rnd (- HG_CX (* (* 0.5 FL_WX) fl_scale_eff))))
    (set! HG_VY (rnd (- (+ HG_NY (* (* 0.5 FL_HY) fl_scale_eff)) HG_VH)))
    ;; 设置按钮几何
    (BTN.set_rect b_sal BTN1_X BTN1_Y BTN1_W BTN_H)
    (BTN.set_rect b_start BTN2_X BTN2_Y BTN2_W BTN_H)
    (BTN.set_rect b_end BTN3_X BTN3_Y BTN3_W BTN_H)
    (BTN.set_rect b_mode BTN4_X BTN4_Y BTN4_W BTN4_H)
    ;; 自绘键盘模态框几何（居中面板，4×4 键）
    (set! KP_W (mn (rnd (* 0.86 SW)) (u 280)))
    (if (< KP_W 160) (set! KP_W 160) #f)
    (set! KP_H (mn (rnd (* 0.92 SH)) (u 220)))
    (if (< KP_H 150) (set! KP_H 150) #f)
    (set! KP_X (Math.floor (/ (- SW KP_W) 2.0)))
    (set! KP_Y (Math.floor (/ (- SH KP_H) 2.0)))
    (set! KP_RAD (mx 6 (u 10)))
    (set! KP_PAD (u 8))
    (set! KP_TITLE_Y (+ KP_Y KP_PAD))
    (set! KP_INPUT_Y (+ (+ KP_TITLE_Y LHM) (u 4)))
    (set! KP_INPUT_H (mx (u 24) (+ INKM (u 8))))
    (set! KP_HINT_Y (+ (+ KP_INPUT_Y KP_INPUT_H) (u 4)))
    (set! KP_GRID_Y (+ (+ KP_HINT_Y LHM) (u 4)))
    (set! KP_GRID_H (- (- (+ KP_Y KP_H) KP_PAD) KP_GRID_Y))
    (if (< KP_GRID_H 40) (set! KP_GRID_H 40) #f)
    (set! KP_KEY_GAP (u 4))
    (set! KP_KEY_W (Math.floor (/ (- (- KP_W (* 2 KP_PAD)) (* 3 KP_KEY_GAP)) 4.0)))
    (set! KP_KEY_H (Math.floor (/ (- KP_GRID_H (* 3 KP_KEY_GAP)) 4.0)))
    (if (< KP_KEY_W 12) (set! KP_KEY_W 12) #f)
    (if (< KP_KEY_H 10) (set! KP_KEY_H 10) #f)
    ;; 诊断行（供无头浏览器探针读取几何）
    (display "[salary_hourglass] layout screen=") (display SW) (display "x") (display SH)
    (display " pm=") (display PM) (display " pl=") (display PL)
    (display " hdr=") (display HDR_H) (display " sety=") (display SET_Y)
    (display " btnh=") (display BTN_H)
    (display " lcard=") (display LCX) (display ",") (display LCY)
    (display ",") (display LCW) (display "x") (display LCH)
    (display " rcard=") (display RCX) (display ",") (display RCY)
    (display ",") (display RCW) (display "x") (display RCH)
    (display " hg=") (display (rnd HG_CX)) (display ",") (display (rnd HG_Y0))
    (display ",") (display (rnd HG_Y1)) (display " w=") (display (rnd (* HG_THALF 2.0)))
    (display " ex=") (display EX.btn_w) (display "x") (display EX.btn_h)
    (display " kp=") (display KP_X) (display ",") (display KP_Y) (display ",") (display KP_W) (display "x") (display KP_H)
    (newline)
    #undefined))

;; ---- 绘图小工具 ------------------------------------------------------------
(define rr (lambda (x y w h r cr cg cb mode)
    (define rm 0)
    (define rad r)
    (if (and (> w 0) (> h 0))
        {
          (set! rm (AL.idiv (mn w h) 2))
          (if (< rad 0) (set! rad 0) #f)
          (if (> rad rm) (set! rad rm) #f)
          (Gfx.rounded_rect (rnd x) (rnd y) (rnd w) (rnd h)
                            (rnd rad) (rnd rad) (rnd rad) (rnd rad)
                            cr cg cb mode)
        }
        #f)))

(define frect (lambda (x y w h cr cg cb)
    (Gfx.fill_rect (rnd x) (rnd y) (rnd w) (rnd h) cr cg cb)))

(define tri (lambda (x1 y1 x2 y2 x3 y3 cr cg cb mode)
    (Gfx.draw_triangle (rnd x1) (rnd y1) (rnd x2) (rnd y2) (rnd x3) (rnd y3)
                       1 cr cg cb mode)))

(define line_aa (lambda (x1 y1 x2 y2 w cr cg cb mode)
    (Gfx.draw_line_aa_mode x1 y1 x2 y2 w cr cg cb mode)))

;; 背景（8px 条带竖向渐变）
(define draw_bg (lambda ()
    (define y 0)
    (define ye 0)
    (define t 0.0)
    (define cr 0)
    (define cg 0)
    (define cb 0)
    (while (< y SH)
      {
        (set! ye (+ y 8))
        (if (> ye SH) (set! ye SH) #f)
        (set! t (if (> SH 1) (/ (* 1.0 y) (- SH 1.0)) 0.0))
        (set! cr (rnd (+ BG0_R (* (- BG1_R BG0_R) t))))
        (set! cg (rnd (+ BG0_G (* (- BG1_G BG0_G) t))))
        (set! cb (rnd (+ BG0_B (* (- BG1_B BG0_B) t))))
        (frect 0 y SW (- ye y) cr cg cb)
        (set! y (+ y 8))
      })
    #undefined))

;; 顶栏：标题 + 状态胶囊（退出按钮由 EX.draw_button 画）
(define draw_header (lambda ()
    (define title_y 0)
    (define cw 0)
    (define chh 0)
    (define cx 0)
    (define cy 0)
    (define colr TXT_R)
    (define colg TXT_G)
    (define colb TXT_B)
    (define padx 0)
    (set! padx (u 5))
    (set! title_y (vcen_l 0 HDR_H))
    (draw_tb PL "薪水沙漏" (u 8) title_y TXT_R TXT_G TXT_B)
    ;; 状态胶囊（动态：休息日/未上班/工作中/已下班）
    (set! chh (mx (u 16) (+ INKM (u 4))))
    (set! cw (+ (tw PM txt_status) (* 2 padx)))
    (set! cx (- (- (EX.bx) (u 6)) cw))
    (if (< cx (+ (+ (u 8) (tw PL "薪水沙漏")) (u 4)))
        (set! cx (+ (+ (u 8) (tw PL "薪水沙漏")) (u 4)))
        #f)
    (set! cy (Math.floor (/ (- HDR_H chh) 2.0)))
    (if (== status_code 2)
        { (set! colr GRN_R) (set! colg GRN_G) (set! colb GRN_B) }
        (if (== status_code 0)
            { (set! colr RED_R) (set! colg RED_G) (set! colb RED_B) }
            { (set! colr ACC_R) (set! colg ACC_G) (set! colb ACC_B) }))
    (rr cx cy cw chh (AL.idiv chh 2) 28 37 52 1)
    (rr cx cy cw chh (AL.idiv chh 2) 48 62 84 1)
    (rr (+ cx 1) (+ cy 1) (- cw 2) (- chh 2) (AL.idiv (- chh 2) 2) 22 29 40 1)
    (draw_t PM txt_status (+ cx padx) (vcen cy chh) colr colg colb)
    ;; 顶栏底边分隔线
    (Gfx.rounded_rect 0 (- HDR_H 1) SW 1 0 0 0 0 EDGE_R EDGE_G EDGE_B 90)
    #undefined))

;; ---- Flip 流体沙漏：背景 / 物理步进 / 前景玻璃 ------------------------------
(define draw_hg_back (lambda ()
    (define cx HG_CX)
    (define y0 HG_Y0)
    (define y1 HG_Y1)
    (define ny HG_NY)
    (define thf HG_THALF)
    (define nh HG_NHALF)
    (define nhh 0.0)
    (set! nhh (mx 1.0 (* 2.0 K)))
    (rr LCX LCY LCW LCH CARD_RAD CARD_R CARD_G CARD_B 1)
    (rr (- LCX 1) (- LCY 1) (+ LCW 2) (+ LCH 2) (+ CARD_RAD 1) EDGE_R EDGE_G EDGE_B 1)
    (rr LCX LCY LCW LCH CARD_RAD CARD_R CARD_G CARD_B 1)
    ;; 玻璃内腔深色底：上腔四边形 + 颈口通道 + 下腔四边形
    (tri (- cx thf) y0 (+ cx thf) y0 (+ cx nh) (- ny nhh) SLOT_R SLOT_G SLOT_B 1)
    (tri (- cx thf) y0 (+ cx nh) (- ny nhh) (- cx nh) (- ny nhh) SLOT_R SLOT_G SLOT_B 1)
    (frect (- cx nh) (- ny nhh) (* nh 2.0) (* nhh 2.0) SLOT_R SLOT_G SLOT_B)
    (tri (- cx nh) (+ ny nhh) (+ cx thf) y1 (- cx thf) y1 SLOT_R SLOT_G SLOT_B 1)
    (tri (- cx nh) (+ ny nhh) (+ cx nh) (+ ny nhh) (+ cx thf) y1 SLOT_R SLOT_G SLOT_B 1)
    #undefined))

;; 用卡片底色遮住物理沙漏落在绘制杯壁之外的部分（视觉上被杯壁挡住）
(define draw_hg_mask (lambda ()
    (define cx HG_CX)
    (define y0 HG_Y0)
    (define y1 HG_Y1)
    (define ny HG_NY)
    (define thf HG_THALF)
    (define nh HG_NHALF)
    (define nhh 0.0)
    (define yt 0.0)
    (define yb 0.0)
    (define bw 0.0)
    (define bx0 0)
    (define by0 0)
    (define bx1 0)
    (define by1 0)
    (define xl 0.0)
    (define xr 0.0)
    (set! nhh (mx 1.0 (* 2.0 K)))
    (set! yt (- ny nhh))
    (set! yb (+ ny nhh))
    (set! bw (- thf nh))
    (set! xl (- cx thf))
    (set! xr (+ cx thf))
    (set! bx0 (+ LCX 1))
    (set! by0 (+ LCY 1))
    (set! bx1 (- (+ LCX LCW) 1))
    (set! by1 (- (+ LCY LCH) 1))
    ;; 卡片内、玻璃外框以外的区域（遮住网格模式下画到框外的物理网格/粒子）
    (frect bx0 by0 (- bx1 bx0) (- y0 by0) CARD_R CARD_G CARD_B)
    (frect bx0 y1 (- bx1 bx0) (- by1 y1) CARD_R CARD_G CARD_B)
    (frect bx0 y0 (- xl bx0) (- y1 y0) CARD_R CARD_G CARD_B)
    (frect xr y0 (- bx1 xr) (- y1 y0) CARD_R CARD_G CARD_B)
    ;; 上腔左右外侧三角
    (tri (- cx thf) y0 (- cx thf) yt (- cx nh) yt CARD_R CARD_G CARD_B 1)
    (tri (+ cx thf) y0 (+ cx thf) yt (+ cx nh) yt CARD_R CARD_G CARD_B 1)
    ;; 颈部左右外侧矩形
    (frect (- cx thf) yt bw (- yb yt) CARD_R CARD_G CARD_B)
    (frect (+ cx nh) yt bw (- yb yt) CARD_R CARD_G CARD_B)
    ;; 下腔左右外侧三角
    (tri (- cx thf) y1 (- cx thf) yb (- cx nh) yb CARD_R CARD_G CARD_B 1)
    (tri (+ cx thf) y1 (+ cx thf) yb (+ cx nh) yb CARD_R CARD_G CARD_B 1)
    #undefined))

;; 杯壁绘制：先整条路径画暗色外沿、再整条路径画柔和芯线，最后在折点补抗锯齿圆关节，
;; 保证折线连续无断点且边缘抗锯齿；颜色柔和但足够清晰。
(define draw_walls (lambda ()
    (define cx HG_CX)
    (define y0 HG_Y0)
    (define y1 HG_Y1)
    (define ny HG_NY)
    (define thf HG_THALF)
    (define nh HG_NHALF)
    (define nhh 0.0)
    (define yt 0.0)
    (define yb 0.0)
    (define xl 0.0)
    (define xr 0.0)
    (define w 0.0)
    (define wo 0.0)
    (set! nhh (mx 1.0 (* 2.0 K)))
    (set! yt (- ny nhh))
    (set! yb (+ ny nhh))
    (set! xl (- cx thf))
    (set! xr (+ cx thf))
    (set! w (mx 4.27 (* 3.47 K)))
    (set! wo (+ w (mx 2.67 (* 2.13 K))))
    ;; ---- 第 1 遍：暗色外沿（所有线段 + 折点圆关节）----
    (line_aa xl y0 (- cx nh) yt wo 12 17 27 1)
    (line_aa (- cx nh) yt (- cx nh) yb wo 12 17 27 1)
    (line_aa (- cx nh) yb xl y1 wo 12 17 27 1)
    (line_aa xr y0 (+ cx nh) yt wo 12 17 27 1)
    (line_aa (+ cx nh) yt (+ cx nh) yb wo 12 17 27 1)
    (line_aa (+ cx nh) yb xr y1 wo 12 17 27 1)
    (line_aa xl y0 xr y0 wo 12 17 27 1)
    (line_aa xl y1 xr y1 wo 12 17 27 1)
    (Gfx.fill_dot_aa_mode xl y0 (* wo 0.5) 12 17 27 1)
    (Gfx.fill_dot_aa_mode xr y0 (* wo 0.5) 12 17 27 1)
    (Gfx.fill_dot_aa_mode xl y1 (* wo 0.5) 12 17 27 1)
    (Gfx.fill_dot_aa_mode xr y1 (* wo 0.5) 12 17 27 1)
    (Gfx.fill_dot_aa_mode (- cx nh) yt (* wo 0.5) 12 17 27 1)
    (Gfx.fill_dot_aa_mode (+ cx nh) yt (* wo 0.5) 12 17 27 1)
    (Gfx.fill_dot_aa_mode (- cx nh) yb (* wo 0.5) 12 17 27 1)
    (Gfx.fill_dot_aa_mode (+ cx nh) yb (* wo 0.5) 12 17 27 1)
    ;; ---- 第 2 遍：柔和亮色芯线（所有线段 + 折点圆关节）----
    (line_aa xl y0 (- cx nh) yt w RIM_R RIM_G RIM_B 1)
    (line_aa (- cx nh) yt (- cx nh) yb w RIM_R RIM_G RIM_B 1)
    (line_aa (- cx nh) yb xl y1 w RIM_R RIM_G RIM_B 1)
    (line_aa xr y0 (+ cx nh) yt w RIM_R RIM_G RIM_B 1)
    (line_aa (+ cx nh) yt (+ cx nh) yb w RIM_R RIM_G RIM_B 1)
    (line_aa (+ cx nh) yb xr y1 w RIM_R RIM_G RIM_B 1)
    (line_aa xl y0 xr y0 w RIM_R RIM_G RIM_B 1)
    (line_aa xl y1 xr y1 w RIM_R RIM_G RIM_B 1)
    (Gfx.fill_dot_aa_mode xl y0 (* w 0.5) RIM_R RIM_G RIM_B 1)
    (Gfx.fill_dot_aa_mode xr y0 (* w 0.5) RIM_R RIM_G RIM_B 1)
    (Gfx.fill_dot_aa_mode xl y1 (* w 0.5) RIM_R RIM_G RIM_B 1)
    (Gfx.fill_dot_aa_mode xr y1 (* w 0.5) RIM_R RIM_G RIM_B 1)
    (Gfx.fill_dot_aa_mode (- cx nh) yt (* w 0.5) RIM_R RIM_G RIM_B 1)
    (Gfx.fill_dot_aa_mode (+ cx nh) yt (* w 0.5) RIM_R RIM_G RIM_B 1)
    (Gfx.fill_dot_aa_mode (- cx nh) yb (* w 0.5) RIM_R RIM_G RIM_B 1)
    (Gfx.fill_dot_aa_mode (+ cx nh) yb (* w 0.5) RIM_R RIM_G RIM_B 1)
    #undefined))

;; 目标流量（粒子/帧）→ 初始 dt 前馈插值
(define flip_ff_dt (lambda (r)
    (define n 10)
    (define i 0)
    (define done 0)
    (define out 0.02)
    (define r0 0.0) (define r1 0.0) (define d0 0.0) (define d1 0.0)
    (if (<= r (get_item FF_RATES 0))
        (set! out (get_item FF_DTS 0))
        {
          (while (and (< i (- n 1)) (== done 0))
            {
              (set! r0 (get_item FF_RATES i))
              (set! r1 (get_item FF_RATES (+ i 1)))
              (if (<= r r1)
                  {
                    (set! d0 (get_item FF_DTS i))
                    (set! d1 (get_item FF_DTS (+ i 1)))
                    (set! out (+ d0 (* (- d1 d0) (/ (- r r0) (- r1 r0)))))
                    (set! done 1)
                  }
                  #f)
              (set! i (+ i 1))
            })
        })
    out))

;; 小数节流值 → 本帧整数 throttle（帧间抖动，平均节流值保持连续）
(define flip_throttle_int (lambda ()
    (define base 0)
    (define frac 0.0)
    (define ti 0)
    (set! base (Math.floor flip_thr))
    (set! frac (- flip_thr base))
    (set! flip_dither (+ flip_dither frac))
    (set! ti base)
    (if (>= flip_dither 1.0)
        {
          (set! flip_dither (- flip_dither 1.0))
          (set! ti (+ base 1))
        }
        #f)
    (if (> ti 100) (set! ti 100) #f)
    (if (< ti 0) (set! ti 0) #f)
    (set! flip_ti ti)
    #undefined))

;; 重新初始化 FLIP 场景，并用真实物理求解器预热到当前进度百分比。
;; 重力始终为恒定向下 -9.8；只通过 Flip 既有的 throttle（瓶颈堵塞节流）控制流速。
(define flip_reset_to_target (lambda ()
    (define target 0)
    (define i 0)
    (define err 0.0)
    (define poolw 0.0)
    (set! poolw FL_POOL_W)
    (Flip.init poolw 1.0 FLIP_RES FLIP_SEED 1)
    (Flip.color 4)
    ;; 先走一步（最大节流、重力向下）取得总粒子数
    (Flip.step 0.0 -9.8 0.01 0.8 20 2 1.0 1 1 0 0 100
               HG_VX HG_VY HG_VW HG_VH)
    (set! flip_upper (Flip.upper))
    (set! flip_lower (Flip.lower))
    (set! flip_total (+ flip_upper flip_lower))
    (set! flip_dither 0.0)
    (set! flip_ti 100)
    (set! flip_ready 1)
    ;; 目标粒子数 = 当前进度百分比 × 总粒子数
    (set! target (Math.floor (+ (* (clampg progress 0.0 1.0) flip_total) 0.5)))
    (set! flip_target target)
    ;; 预热阶段 1：全开节流（throttle=0）快速落沙，先落到目标前 25 颗左右
    (set! i 0)
    (while (and (< i 2000) (< flip_lower (- target 25)))
      {
        (Flip.step 0.0 -9.8 0.01 0.8 20 2 1.0 1 1 0 0 0
                   HG_VX HG_VY HG_VW HG_VH)
        (set! flip_upper (Flip.upper))
        (set! flip_lower (Flip.lower))
        (set! i (+ i 1))
      })
    ;; 预热阶段 2：接近目标时用节流闭环缓慢逼近（不再放大重力）
    (set! flip_thr 80.0)
    (set! flip_dither 0.0)
    (set! i 0)
    (while (and (< i 2000) (< flip_lower target))
      {
        (set! err (- target flip_lower))
        (set! flip_thr (clampg (- flip_thr (* 0.03 err)) 0.0 100.0))
        (flip_throttle_int)
        (Flip.step 0.0 -9.8 0.01 0.8 20 2 1.0 1 1 0 0 flip_ti
                   HG_VX HG_VY HG_VW HG_VH)
        (set! flip_upper (Flip.upper))
        (set! flip_lower (Flip.lower))
        (set! i (+ i 1))
      })
    ;; 关阀沉降：throttle=100，重力仍持续向下
    (set! i 0)
    (while (< i 100)
      {
        (Flip.step 0.0 -9.8 0.01 0.8 20 2 1.0 1 1 0 0 100
                   HG_VX HG_VY HG_VW HG_VH)
        (set! flip_upper (Flip.upper))
        (set! flip_lower (Flip.lower))
        (set! i (+ i 1))
      })
    (set! flip_thr 70.0)
    (set! flip_dither 0.0)
    (set! flip_dt (clampg (flip_ff_dt (/ (* 1.0 flip_total) (* (mx 1 work_sec) 30.0)))
                          0.0005 0.026))
    (set! flip_settle 0)
    (set! flip_prev_working 0)
    #undefined))

(define flip_ensure (lambda ()
    (if (== flip_dirty 1)
        {
          (set! flip_dirty 0)
          (flip_reset_to_target)
        }
        #f)
    #undefined))

;; 每帧的物理步进 + 渲染：重力恒定向下 -9.8，沿用 Flip 既有 throttle 节流机制。
;;   · throttle 越大，瓶颈越堵（0=全开，100=最大节流）；本 App 用闭环误差调节它，
;;     使下腔粒子数跟踪目标百分比（按百分比流动），非工作时段置 100 堵住；
;;   · 帧间用小数抖动让整数 throttle 的平均值连续可调；
;;   · 全程只用 Flip.step / Flip.upper / Flip.lower，不写粒子坐标。
(define flip_step_control (lambda ()
    (define p 0.0)
    (define targetf 0.0)
    (define err 0.0)
    (define delta 0.0)
    (define lim 0.0)
    (define rate 0.0)
    (define sp 1)
    (define sg 0)
    (if (== flip_ready 1)
        {
          (set! p (clampg progress 0.0 1.0))
          (set! targetf (* p flip_total))
          (set! flip_target (Math.floor (+ targetf 0.5)))
          (set! rate (/ (* 1.0 flip_total) (* (mx 1 work_sec) 30.0)))
          (if (== working_now 1)
              {
                ;; 刚进入上班时段：恢复前馈步长，避免从停止状态缓慢爬升
                (if (not (== flip_prev_working 1))
                    (set! flip_dt (clampg (flip_ff_dt rate) 0.0005 0.026))
                    #f)
                (set! flip_settle 0)
                ;; 连续目标的亚粒子误差做缓慢反馈：dt 平滑伸缩，避免一段一段地开阀放沙
                (set! err (- targetf flip_lower))
                (set! delta 0.0)
                (if (> err 1.5) (set! delta (* (* 0.001 err) flip_dt)) #f)
                (if (< err -1.5) (set! delta (* (* 0.001 err) flip_dt)) #f)
                (set! lim (* 0.001 flip_dt))
                (if (> delta lim) (set! delta lim) #f)
                (if (< delta (- 0 lim)) (set! delta (- 0 lim)) #f)
                (set! flip_dt (clampg (+ flip_dt delta) 0.0005 0.026))
              }
              {
                ;; 下班后若沙子没漏完：继续用正常步长把剩余沙子漏完，再短暂沉降
                (if (== flip_prev_working 1) (set! flip_settle 60) #f)
                (set! err (- targetf flip_lower))
                (if (> err 0.5)
                    {
                      (set! flip_dt (clampg (mx flip_dt 0.012) 0.0005 0.026))
                      (set! flip_settle 60)
                    }
                    (if (> flip_settle 0)
                        {
                          (set! flip_dt 0.015)
                          (set! flip_settle (- flip_settle 1))
                        }
                        (set! flip_dt 0.0005)))
              })
          (set! flip_prev_working working_now)
          ;; 按模式显示粒子或网格
          (if (== flip_grid 1)
              { (set! sp 0) (set! sg 1) }
              { (set! sp 1) (set! sg 0) })
          ;; 恒定向下重力 -9.8；瓶颈严格用 Flip 既有 throttle=1（最小节流）机制，
          ;; 下落快慢由平滑连续的 dt（时间尺度）控制
          (Flip.step 0.0 -9.8 flip_dt 0.8 20 2 1.0 1 1 sp sg 1
                     HG_VX HG_VY HG_VW HG_VH)
          (set! flip_ti 1)
          (set! flip_upper (Flip.upper))
          (set! flip_lower (Flip.lower))
        }
        #f)
    #undefined))

;; 左卡片：Flip 粒子在背景与前景玻璃之间渲染（壁外部分被遮挡）
(define draw_hourglass (lambda ()
    (define cx HG_CX)
    (define y0 HG_Y0)
    (define y1 HG_Y1)
    (define ny HG_NY)
    (define thf HG_THALF)
    (define nh HG_NHALF)
    (define neck_hh 0.0)
    (draw_hg_back)
    (flip_step_control)
    ;; 把落在杯壁外的物理粒子遮住
    (draw_hg_mask)
    ;; 瓶颈暖光
    (Gfx.fill_glow_aa cx ny (mx 10.0 (* 14.0 SC)) ACC_R ACC_G ACC_B 0.12)
    ;; 玻璃轮廓（侧壁 + 颈口 + 上下壁，完整连续抗锯齿折线）
    (draw_walls)
    ;; 玻璃反光（仅保留内侧高光；去掉左上/左下斜边外的暗淡细线）
    (line_aa (+ (- cx thf) (* 5.0 K)) (+ y0 (* 6.0 K))
             (+ (- cx nh) (* 1.0 K)) (- ny (* 8.0 K)) (mx 1.0 (* 1.0 K)) 150 188 230 28)
    #undefined))

;; 右卡片：数值信息面板
(define draw_info (lambda ()
    (define right 0)
    (define xl 0)
    (define yc 0)
    (define rate_col_r DIM_R)
    (define rate_col_g DIM_G)
    (define rate_col_b DIM_B)
    (set! right (- (+ RCX RCW) INFO_PAD))
    (set! xl (+ RCX INFO_PAD))
    ;; 卡片底 + 描边
    (rr RCX RCY RCW RCH CARD_RAD CARD_R CARD_G CARD_B 1)
    (rr (- RCX 1) (- RCY 1) (+ RCW 2) (+ RCH 2) (+ CARD_RAD 1) EDGE_R EDGE_G EDGE_B 1)
    (rr RCX RCY RCW RCH CARD_RAD CARD_R CARD_G CARD_B 1)
    ;; 0: 日期 + 星期 + 时钟
    (set! yc (+ (+ RCY INFO_PAD) (Math.floor (/ (- INFO_ROW_H INKM) 2.0))))
    (draw_t PM txt_date xl yc DIM_R DIM_G DIM_B)
    ;; 1: 日薪
    (set! yc (+ (+ (+ RCY INFO_PAD) INFO_ROW_H) (Math.floor (/ (- INFO_ROW_H INKM) 2.0))))
    (draw_t PM "日薪" xl yc DIM_R DIM_G DIM_B)
    (draw_trb txt_daily right yc TXT_R TXT_G TXT_B)
    ;; 2: 已挣
    (set! yc (+ (+ (+ RCY INFO_PAD) (* 2 INFO_ROW_H)) (Math.floor (/ (- INFO_ROW_H INKM) 2.0))))
    (draw_t PM "已挣到" xl yc DIM_R DIM_G DIM_B)
    (draw_trb txt_earned right yc ACC_R ACC_G ACC_B)
    ;; 3: 挣钱速率
    (set! yc (+ (+ (+ RCY INFO_PAD) (* 3 INFO_ROW_H)) (Math.floor (/ (- INFO_ROW_H INKM) 2.0))))
    (draw_t PM "挣钱速率" xl yc DIM_R DIM_G DIM_B)
    (if (== working_now 1)
        { (set! rate_col_r GRN_R) (set! rate_col_g GRN_G) (set! rate_col_b GRN_B) }
        { (set! rate_col_r DIM_R) (set! rate_col_g DIM_G) (set! rate_col_b DIM_B) })
    (draw_trb txt_rate right yc rate_col_r rate_col_g rate_col_b)
    ;; 4: 本月工作日
    (set! yc (+ (+ (+ RCY INFO_PAD) (* 4 INFO_ROW_H)) (Math.floor (/ (- INFO_ROW_H INKM) 2.0))))
    (draw_t PM txt_workdays xl yc DIM_R DIM_G DIM_B)
    ;; 5: 上下班时段
    (set! yc (+ (+ (+ RCY INFO_PAD) (* 5 INFO_ROW_H)) (Math.floor (/ (- INFO_ROW_H INKM) 2.0))))
    (draw_t PM txt_shift xl yc BLUE_R BLUE_G BLUE_B)
    #undefined))

;; 底部三枚设置按钮
(define draw_settings (lambda ()
    (define bw 0)
    (set! bw (mx 1 (u 4)))
    ;; 按钮采用通用控件绘制（圆角底/描边/居中标签/按下高亮）
    (BTN.draw_state b_sal (BTN.armed b_sal))
    (BTN.draw_state b_start (BTN.armed b_start))
    (BTN.draw_state b_end (BTN.armed b_end))
    (BTN.draw_state b_mode (BTN.armed b_mode))
    #undefined))

;; 整帧绘制
(define draw (lambda ()
    (draw_bg)
    (draw_header)
    (draw_hourglass)
    (draw_info)
    (draw_settings)
    (if (== kp_open 1) (draw_keypad) #f)
    (EX.draw_button)
    #undefined))

;; ---- 按钮样式/几何 ---------------------------------------------------------
(define style_btn (lambda (b label x y w h)
    (BTN.set_label b label)
    (BTN.set_rect b x y w h)
    (BTN.set_font b (+ 512 PM))
    (BTN.set_text_color b 232 238 248)
    (BTN.set_bg b 30 39 54)
    (BTN.set_active_bg b 58 118 214)
    (BTN.set_radius b (mx 4 (u 6)))
    (BTN.set_border b 58 74 98)
    #undefined))

(define build_buttons (lambda ()
    (style_btn b_sal txt_sal BTN1_X BTN1_Y BTN1_W BTN_H)
    (style_btn b_start txt_st BTN2_X BTN2_Y BTN2_W BTN_H)
    (style_btn b_end txt_en BTN3_X BTN3_Y BTN3_W BTN_H)
    (style_btn b_mode txt_mode BTN4_X BTN4_Y BTN4_W BTN4_H)
    #undefined))

;; ---- 自绘数字键盘（替代通用文本框）----------------------------------------
(define reset_ui_touch (lambda ()
    (Touch.take_press)
    (Touch.take_release)
    (BTN.reset b_sal)
    (BTN.reset b_start)
    (BTN.reset b_end)
    (BTN.reset b_mode)
    #undefined))

;; 字符串中是否含有某 ASCII 字符（码点 ch）
(define has_char (lambda (s ch)
    (define n (String.length s))
    (define i 0)
    (define f 0)
    (while (and (< i n) (== f 0))
      {
        (if (== (String.charCodeAt i s) ch) (set! f 1) #f)
        (set! i (+ i 1))
      })
    (== f 1)))

;; 键盘 4×4 键面标签：c=列 0..3，r=行 0..3
(define kp_key_label (lambda (c r)
    (if (== c 3)
        (if (== r 0) "删除"
            (if (== r 1) "清空"
                (if (== r 2) "取消" "确定")))
        (if (== r 0)
            (if (== c 0) "1" (if (== c 1) "2" "3"))
            (if (== r 1)
                (if (== c 0) "4" (if (== c 1) "5" "6"))
                (if (== r 2)
                    (if (== c 0) "7" (if (== c 1) "8" "9"))
                    (if (== c 0)
                        (if (== kp_mode 1) "." "")
                        (if (== c 1) "0" "00"))))))))

;; 命中检测：返回键下标 r*4+c，未命中 -1
(define kp_hit (lambda (x y)
    (define r 0)
    (define c 0)
    (define idx -1)
    (define kx 0)
    (define ky 0)
    (while (and (< r 4) (< idx 0))
      {
        (set! c 0)
        (while (and (< c 4) (< idx 0))
          {
            (set! kx (+ (+ KP_X KP_PAD) (* c (+ KP_KEY_W KP_KEY_GAP))))
            (set! ky (+ KP_GRID_Y (* r (+ KP_KEY_H KP_KEY_GAP))))
            (if (and (>= x kx) (< x (+ kx KP_KEY_W))
                     (>= y ky) (< y (+ ky KP_KEY_H)))
                (set! idx (+ (* r 4) c))
                #f)
            (set! c (+ c 1))
          })
        (set! r (+ r 1))
      })
    idx))

(define close_keypad (lambda ()
    (set! kp_open 0)
    (set! kp_press -1)
    (set! kp_error "")
    (EX.set_shown 1)
    (reset_ui_touch)
    #undefined))

(define open_keypad (lambda (mode title hint initial)
    (set! kp_open 1)
    (set! kp_mode mode)
    (set! kp_title title)
    (set! kp_hint hint)
    (set! kp_text initial)
    (set! kp_pos 0)
    (set! kp_error "")
    (set! kp_press -1)
    (EX.set_shown 0)
    (reset_ui_touch)
    #undefined))

(define kp_commit (lambda ()
    (define v -1)
    (define ts "")
    (if (== kp_mode 1)
        {
          (set! v (parse_money kp_text))
          (if (< v 0)
              (set! kp_error "请输入有效金额，如 10000")
              {
                (set! salary_cents v)
                (set! calc_sal -1)
                (close_keypad)
              })
        }
        {
          (set! ts (String.concat (String.slice kp_text 0 2)
                     (String.concat ":" (String.slice kp_text 2 4))))
          (set! v (parse_time ts))
          (if (== kp_mode 2)
              (if (< v 0)
                  (set! kp_error "请输入有效时间，如 09:00")
                  (if (>= v end_sec)
                      (set! kp_error "上班时间必须早于下班时间")
                      {
                        (set! start_sec v)
                        (set! calc_st -1)
                        (close_keypad)
                      }))
              (if (< v 0)
                  (set! kp_error "请输入有效时间，如 18:00")
                  (if (<= v start_sec)
                      (set! kp_error "下班时间必须晚于上班时间")
                      {
                        (set! end_sec v)
                        (set! calc_en -1)
                        (close_keypad)
                      })))
        })
    #undefined))

(define kp_do_key (lambda (idx)
    (define c 0)
    (define r 0)
    (define lab "")
    (define n 0)
    (define lim 0)
    (define i 0)
    (define ch "")
    (set! c (AL.imod idx 4))
    (set! r (AL.idiv idx 4))
    (set! lab (kp_key_label c r))
    (set! n (String.length kp_text))
    (set! lim 12)
    (if (String.equals lab "")
        #f
        (if (== kp_mode 1)
            (if (String.equals lab "删除")
                {
                  (if (> n 0)
                      (set! kp_text (String.slice kp_text 0 (- n 1)))
                      (set! kp_text ""))
                }
                (if (String.equals lab "清空")
                    (set! kp_text "")
                    (if (String.equals lab "取消")
                        (close_keypad)
                        (if (String.equals lab "确定")
                            (kp_commit)
                            {
                              (set! kp_error "")
                              (if (and (String.equals lab ".") (has_char kp_text 46))
                                  #f
                                  (if (<= (+ n (String.length lab)) lim)
                                      (set! kp_text (String.concat kp_text lab))
                                      #f))
                            }))))
            ;; 时间模式：HHMM 四位覆盖式编辑，自动跳过冒号
            (if (String.equals lab "删除")
                (if (> kp_pos 0)
                    {
                      (set! kp_pos (- kp_pos 1))
                      (set! kp_text (String.concat (String.slice kp_text 0 kp_pos)
                                     (String.concat "0" (String.slice kp_text (+ kp_pos 1) 4))))
                    }
                    #f)
                (if (String.equals lab "清空")
                    {
                      (set! kp_text "0000")
                      (set! kp_pos 0)
                    }
                    (if (String.equals lab "取消")
                        (close_keypad)
                        (if (String.equals lab "确定")
                            (kp_commit)
                            {
                              (set! kp_error "")
                              (set! i 0)
                              (while (and (< i (String.length lab)) (< kp_pos 4))
                                {
                                  (set! ch (String.charAt lab i))
                                  (set! kp_text (String.concat (String.slice kp_text 0 kp_pos)
                                                 (String.concat ch (String.slice kp_text (+ kp_pos 1) 4))))
                                  (if (< kp_pos 3) (set! kp_pos (+ kp_pos 1)) #f)
                                  (set! i (+ i 1))
                                })
                            }))))))
    #undefined))

(define handle_keypad_touch (lambda ()
    (define down #f)
    (define up #f)
    (define px 0)
    (define py 0)
    (define hit -1)
    (set! down (Touch.take_press))
    (set! up (Touch.take_release))
    (set! px (Touch.x))
    (set! py (Touch.y))
    (if down
        (set! kp_press (kp_hit px py))
        #f)
    (if up
        {
          (set! hit (kp_hit px py))
          (if (and (>= kp_press 0) (== hit kp_press))
              (kp_do_key kp_press)
              #f)
          (set! kp_press -1)
        }
        (if (not (Touch.is_pressed)) (set! kp_press -1) #f))
    #undefined))

;; 一个键帽（居中标签；单字符用大号字，双字用中号字）
(define kp_draw_key (lambda (lab kx ky active)
    (define bg_r 32) (define bg_g 41) (define bg_b 56)
    (define on_r 58) (define on_g 118) (define on_b 214)
    (define fg_r 236) (define fg_g 242) (define fg_b 250)
    (define rad 0)
    (define twp 0)
    (define tx 0)
    (define ty 0)
    (if (String.equals lab "确定")
        { (set! bg_r 38) (set! bg_g 92) (set! bg_b 176)
          (set! on_r 58) (set! on_g 126) (set! on_b 214) }
        (if (String.equals lab "取消")
            { (set! bg_r 70) (set! bg_g 40) (set! bg_b 48)
              (set! on_r 138) (set! on_g 58) (set! on_b 68) }
            #f))
    (set! rad (mx 3 (u 5)))
    (if active
        (rr kx ky KP_KEY_W KP_KEY_H rad on_r on_g on_b 1)
        (rr kx ky KP_KEY_W KP_KEY_H rad bg_r bg_g bg_b 1))
    (rr (- kx 1) (- ky 1) (+ KP_KEY_W 2) (+ KP_KEY_H 2) (+ rad 1) 58 74 98 1)
    (if active
        (rr kx ky KP_KEY_W KP_KEY_H rad on_r on_g on_b 1)
        (rr kx ky KP_KEY_W KP_KEY_H rad bg_r bg_g bg_b 1))
    (if (<= (String.length lab) 1)
        {
          (set! twp (Gfx.text_width_px PL lab))
          (set! tx (+ kx (Math.floor (/ (- KP_KEY_W twp) 2.0))))
          (set! ty (+ ky (mx 0 (Math.floor (/ (- KP_KEY_H INKL) 2.0)))))
          (draw_tb PL lab tx ty fg_r fg_g fg_b)
        }
        {
          (set! twp (Gfx.text_width_px PM lab))
          (set! tx (+ kx (Math.floor (/ (- KP_KEY_W twp) 2.0))))
          (set! ty (+ ky (mx 0 (Math.floor (/ (- KP_KEY_H INKM) 2.0)))))
          (draw_t PM lab tx ty fg_r fg_g fg_b)
        })
    #undefined))

(define draw_keypad (lambda ()
    (define bx 0)
    (define by 0)
    (define bw 0)
    (define r 0)
    (define c 0)
    (define idx 0)
    (define kx 0)
    (define ky 0)
    (define lab "")
    (define sdisp "")
    (define twp 0)
    (define tx 0)
    (define ty 0)
    (define slotw 0.0)
    (define colw 0.0)
    (define totalw 0.0)
    (define tx0 0.0)
    (define dslot 0.0)
    (define i 0)
    (define ch "")
    (define cw 0.0)
    (define hi_h 0.0)
    (define ci 0)
    (define pre "")
    (define prew 0.0)
    ;; 遮罩
    (Gfx.rounded_rect 0 0 SW SH 0 0 0 0 0 0 0 130)
    ;; 面板
    (rr (- KP_X 1) (- KP_Y 1) (+ KP_W 2) (+ KP_H 2) (+ KP_RAD 1) EDGE_R EDGE_G EDGE_B 1)
    (rr KP_X KP_Y KP_W KP_H KP_RAD CARD_R CARD_G CARD_B 1)
    ;; 标题
    (draw_t PM kp_title (+ KP_X KP_PAD) (vcen KP_TITLE_Y LHM) DIM_R DIM_G DIM_B)
    ;; 输入显示框
    (set! bx (+ KP_X KP_PAD))
    (set! bw (- KP_W (* 2 KP_PAD)))
    (set! by KP_INPUT_Y)
    (rr (- bx 1) (- by 1) (+ bw 2) (+ KP_INPUT_H 2) (u 6) EDGE_R EDGE_G EDGE_B 1)
    (rr bx by bw KP_INPUT_H (u 5) 12 17 27 1)
    (if (== kp_mode 1)
        {
          ;; 月薪：字符串输入，右对齐
          (set! sdisp kp_text)
          (if (String.equals sdisp "") (set! sdisp "0") #f)
          (set! twp (Gfx.text_width_px_w PL 1 sdisp))
          (set! tx (- (+ bx bw) (+ (u 4) twp)))
          (if (< tx (+ bx (u 4))) (set! tx (+ bx (u 4))) #f)
          (draw_tb PL sdisp tx (vcen_l by KP_INPUT_H) TXT_R TXT_G TXT_B)
        }
        {
          ;; 时间：整串 HH:MM 一次绘制，自动冒号；光标按同串前缀实测定位
          (set! sdisp (String.concat (String.slice kp_text 0 2)
                        (String.concat ":" (String.slice kp_text 2 4))))
          (set! twp (Gfx.text_width_px_w PL 1 sdisp))
          (set! tx0 (- (+ bx (/ bw 2.0)) (/ twp 2.0)))
          ;; 光标对应的字符下标（跳过冒号）
          (if (< kp_pos 2) (set! ci kp_pos) (set! ci (+ kp_pos 1)))
          (set! pre (String.slice sdisp 0 ci))
          (set! prew (Gfx.text_width_px_w PL 1 pre))
          (set! ch (String.charAt sdisp ci))
          (set! cw (Gfx.text_width_px_w PL 1 ch))
          (set! dslot (+ tx0 prew))
          (set! hi_h (+ INKL (u 4)))
          (set! ty (+ by (Math.floor (/ (- KP_INPUT_H hi_h) 2.0))))
          (rr (- dslot (u 1)) ty (+ cw (* 2 (u 1))) hi_h (u 4) 36 56 86 1)
          (draw_tb PL sdisp tx0 (vcen_l by KP_INPUT_H) TXT_R TXT_G TXT_B)
        })
    ;; 提示 / 错误行
    (if (String.equals kp_error "")
        (draw_t PM kp_hint (+ KP_X KP_PAD) (vcen KP_HINT_Y LHM) DIM_R DIM_G DIM_B)
        (draw_t PM kp_error (+ KP_X KP_PAD) (vcen KP_HINT_Y LHM) RED_R RED_G RED_B))
    ;; 4×4 键
    (set! r 0)
    (while (< r 4)
      {
        (set! c 0)
        (while (< c 4)
          {
            (set! idx (+ (* r 4) c))
            (set! lab (kp_key_label c r))
            (set! kx (+ (+ KP_X KP_PAD) (* c (+ KP_KEY_W KP_KEY_GAP))))
            (set! ky (+ KP_GRID_Y (* r (+ KP_KEY_H KP_KEY_GAP))))
            (if (> (String.length lab) 0)
                (kp_draw_key lab kx ky (and (== kp_press idx) (Touch.is_pressed)))
                #f)
            (set! c (+ c 1))
          })
        (set! r (+ r 1))
      })
    #undefined))

(define edit_salary (lambda ()
    (open_keypad 1 "设置月薪(元)" "输入月薪金额，支持小数点" (fmt_money salary_cents))))

(define edit_start (lambda ()
    (open_keypad 2 "每日上班时间" "点数字输入4位时间，冒号自动跳过" (time_digits start_sec))))

(define edit_end (lambda ()
    (open_keypad 3 "每日下班时间" "点数字输入4位时间，冒号自动跳过" (time_digits end_sec))))

;; 切换 Flip 渲染模式：粒子模式 / 网格模式
(define toggle_flip_view (lambda ()
    (set! flip_grid (if (== flip_grid 1) 0 1))
    (set! raw_grid -1)
    (refresh_texts)
    #undefined))

;; 每拍轮询按钮：三枚设置按钮 + 模式切换按钮
(define poll_buttons (lambda ()
    (if (BTN.track b_sal) (edit_salary) #f)
    (if (BTN.track b_start) (edit_start) #f)
    (if (BTN.track b_end) (edit_end) #f)
    (if (BTN.track b_mode) (toggle_flip_view) #f)
    #undefined))

;; ---- 退出/恢复/收尾 --------------------------------------------------------
(define cleanup (lambda ()
    (if (== exiting 1) #t
        {
          (set! exiting 1)
          (if (> timer 0) (System.clear_timeout timer) #f)
          (set! timer 0)
          (Flip.cleanup)
          (set! flip_ready 0)
          (display "[salary_hourglass] exit")
          (newline)
        })))

(define redraw (lambda ()
    (update_now)
    (update_derived)
    (refresh_texts)
    (flip_ensure)
    (draw)
    (Gfx.refresh)
    #undefined))

(define relayout (lambda ()
    (layout_init)
    (build_buttons)
    (set! raw_sal -1) (set! raw_st -1) (set! raw_en -1)
    (set! raw_daily -1) (set! raw_earned -1)
    (set! raw_rate -1) (set! raw_rate_on -1)
    (set! raw_dy -1) (set! raw_dm -1) (set! raw_dd -1) (set! raw_dmi -1)
    (set! raw_workdays -1)
    (set! raw_shift_st -1) (set! raw_shift_en -1)
    (set! raw_status -1)
    (set! flip_dirty 1)
    (redraw)
    #undefined))

;; ---- 诊断行 ----------------------------------------------------------------
(define print_diag (lambda ()
    (display "[salary_hourglass] date=")
    (display now_y) (display "-") (display (pad2 now_m)) (display "-") (display (pad2 now_d))
    (display " wd=") (display now_wd)
    (display " work=") (display (if today_workday 1 0))
    (display " wm=") (display workdays_month)
    (display " sal=") (display salary_cents)
    (display " daily=") (display daily_cents)
    (display " start=") (display start_sec)
    (display " end=") (display end_sec)
    (display " now=") (display now_sod)
    (display " working=") (display working_now)
    (display " rate=") (display (Math.to_fixed base_rate 4))
    (display " cur=") (display (Math.to_fixed cur_rate 4))
    (display " earned=") (display (Math.to_fixed earned_cents 2))
    (display " prog=") (display (Math.to_fixed progress 4))
    (display " status=") (display status_code)
    (display " flip=") (display flip_lower) (display "/") (display flip_total)
    (display " ftgt=") (display flip_target)
    (display " dt=") (display (Math.to_fixed flip_dt 4))
    (display " thr=") (display flip_ti)
    (display " grid=") (display flip_grid)
    (newline)
    #undefined))

;; ---- 每拍 ----------------------------------------------------------------
(define tick (lambda ()
    (define nowms 0)
    (define dtms 0)
    (set! nowms (Diag.ms))
    (set! dtms (- nowms last_ms))
    (if (< dtms 0) (set! dtms 0) #f)
    (if (> dtms 250) (set! dtms 250) #f)
    (set! last_ms nowms)
    (set! anim_t (+ anim_t (/ (* 1.0 dtms) 1000.0)))
    (update_now)
    (set! now_sod_f (+ now_sod_f (/ (* 1.0 dtms) 1000.0)))
    (if (>= now_sod_f 86400.0) (set! now_sod_f (- now_sod_f 86400.0)) #f)
    ;; 模态框阻塞期间定时器暂停，恢复后若与宿主秒数偏差过大则重新对齐
    (if (> (- now_sod_f now_sod) 1.0) (set! now_sod_f (* 1.0 now_sod)) #f)
    (if (< (- now_sod_f now_sod) -1.0) (set! now_sod_f (* 1.0 now_sod)) #f)
    (update_derived)
    (refresh_texts)
    (flip_ensure)
    (if (== kp_open 1)
        {
          (if (App.back_requested) (close_keypad) #f)
          (if (== kp_open 1) (handle_keypad_touch) #f)
        }
        {
          (EX.check)
          (poll_buttons)
        })
    (draw)
    (Gfx.refresh)
    (if (>= (- nowms diag_t) 1000)
        {
          (set! diag_t nowms)
          (print_diag)
        }
        #f)
    #undefined))

;; ---- 启动 ----------------------------------------------------------------
(update_now)
(set! now_sod_f (* 1.0 now_sod))
(layout_init)
(update_derived)
(refresh_texts)
(build_buttons)
(EX.install_with redraw)
(EX.on_exit cleanup)
(EX.on_resume relayout)
(flip_ensure)
(draw)
(Gfx.refresh)
(set! last_ms (Diag.ms))
(set! diag_t last_ms)
(print_diag)
(set! timer (System.set_interval TICK_MS tick))
(display "[salary_hourglass] start tick=") (display TICK_MS)
(display " screen=") (display SW) (display "x") (display SH)
(newline)
