;@id=clock
;@title=时钟
;@version=2026-12-31
;; ============================================================================
;; 时钟（clock）—— 灵机应用程序：把光粒时钟与海岸时钟整合为同一个时钟 App
;;
;; 两种画面模式（右上角模式按钮 / 键盘 M 键切换，顶栏常驻）：
;;   · 0 光粒时钟（默认）：大量发光粒子聚集成 Arial 数字（核心库 app/lib/clock_glow.scm，
;;     原 app/chronoglow.scm）；触摸唤醒底部六枚按钮与排斥/涟漪扰动。
;;   · 1 海岸时钟：实时海岸场景 + 大号数字时间 / 公历 / 农历 / 三处海岸地点切换
;;     （核心库 app/lib/clock_shore.scm，原 app/shoreclock.scm；背景 app/lib/shore.scm）。
;;
;; 本文件只承担两模式共用的外壳：
;;   · 单一 System.set_interval 33ms 节拍（光粒每拍推进；海岸按 ~120ms 节流，
;;     保持原 125ms 动画相位节奏）；
;;   · 右上角统一「退出」按钮（app/lib/exit.scm）与「海岸/光粒」模式按钮：两种模式
;;     默认都隐藏，触摸后出现 10 秒（按住续期、超时隐藏）；光粒模式下与底部六枚按钮
;;     同步显隐，海岸模式下由同一套触摸计时控制；
;;   · 触屏边沿只被按钮命中时吞掉，其余原样留给当前模式；键盘 M 也可切换；
;;   · 退出确认/从后台恢复时重排并重绘当前模式。
;;
;; 诊断行：
;;   [clock] layout screen=WxH mode=0|1 mbtn=x,y,w,h pm=…
;;   [clock] mode=0|1（切换时）
;; 原 [cg] / [shoreclock] / [shore] 诊断行保持不变。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Key)
(native Diag)

(import EX "app/lib/exit.scm")
(import BTN "app/lib/button.scm")
(import CG "app/lib/clock_glow.scm")
(import SC "app/lib/clock_shore.scm")

;; ---- 模式与节拍 ------------------------------------------------------------
(define MODE 0)                    ; 0 = 光粒时钟 / 1 = 海岸时钟
(define TICK_MS 33)
(define SHORE_MS 120)              ; 海岸模式重绘间隔（≈原 125ms，8fps）
(define _timer 0)
(define SH_LAST 0)
(define SH_FORCE 1)
(define TOUCH_PREV 0)
(define MB_ARMED_PREV 0)
(define TOP_WANT 0)
(define TOP_SHOWN 0)
(define TOP_DIRTY 0)
(define TOP_T_LAST 0)
(define SHORE_BTMR 0.0)            ; 海岸模式顶部按钮剩余可见秒数（默认 0 = 隐藏）
(define KEY 0)

;; ---- 外壳版面（模式按钮几何，布局时按实测屏宽/字号现算）------------------
(define CW 320)
(define CH 240)
(define SCALE 1.0)
(define PM 12)
(define MB_W 46)
(define MB_H 18)
(define MB_X 220)
(define MB_Y 4)
(define MB_GAP 4)
(define MB_TY 7)
(define MB_IHA 11.0)
(define MB_IHD 1.0)
(define MB_IH 12)

;; 模式按钮的命中状态（BTN 控件只管电平→边沿与吞沿；绘制由本文件完成）
(define mbtn (BTN.new))

;; ---- 小工具 ----------------------------------------------------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))

(define mode_label
  (lambda ()
    (if (== MODE 0) "海岸" "光粒")))

;; ---- 墨迹度量（模式按钮标签按墨迹盒在按钮内垂直居中）--------------------
(define measure_ink
  (lambda ()
    (define gm (Gfx.glyph_metrics (+ 512 PM) 20013))
    (if (list? gm)
        {
          (set! MB_IHA (max2 0.0 (get_item gm 1)))
          (set! MB_IHD (max2 0.0 (get_item gm 2)))
          (set! MB_IH (max2 1 (rnd (+ MB_IHA MB_IHD))))
        }
        {
          (set! MB_IHA 0.0)
          (set! MB_IHD 0.0)
          (set! MB_IH 11)
        })))

;; ---- 版面：模式按钮贴在「退出」按钮左侧，同高同中线 ----------------------
(define layout_shell
  (lambda ()
    (define w 0)
    (define h 0)
    (define ks 1.0)
    (set! w (max2 1 (rnd (Gfx.width))))
    (set! h (max2 1 (rnd (Gfx.height))))
    (set! CW w)
    (set! CH h)
    (set! SCALE (max2 0.01 (min2 (/ (+ 0.0 w) 320.0) (/ (+ 0.0 h) 240.0))))
    (set! ks (max2 1.0 SCALE))
    (set! PM (clampv (rnd (Gfx.font_role_px 1)) 8 48))
    (set! MB_GAP (max2 2 (rnd (* 4.0 ks))))
    (set! MB_W (max2 1 (rnd EX.btn_w)))
    (set! MB_H (max2 1 (rnd EX.btn_h)))
    (set! MB_Y (max2 0 (rnd EX.btn_y)))
    (set! MB_X (- (- (rnd (EX.bx)) MB_W) MB_GAP))
    (measure_ink)
    (set! MB_TY (+ MB_Y (max2 0 (Math.floor (/ (- MB_H MB_IH) 2.0)))))
    (BTN.set_rect mbtn MB_X MB_Y MB_W MB_H)
    (display "[clock] layout screen=") (display CW) (display "x") (display CH)
    (display " mode=") (display MODE)
    (display " mbtn=") (display MB_X) (display ",") (display MB_Y)
    (display ",") (display MB_W) (display ",") (display MB_H)
    (display " pm=") (display PM)
    (newline)
    #t))

;; ---- 右上角模式按钮绘制（与退出按钮同色系；按下高亮）--------------------
(define draw_mode_button
  (lambda ()
    (define label "海岸")
    (define st 0)
    (define rad 0)
    (define rad2 0)
    (define tw1 0)
    (define tx 0)
    (set! label (mode_label))
    (set! st 1)
    (set! rad (max2 1 (rnd (* 4.0 (max2 1.0 SCALE)))))
    (set! rad2 (max2 0 (- rad st)))
    ;; 外圈描边 + 内缩 1px 底色（与 exit.scm/button.scm 同一手法）
    (Gfx.rounded_rect MB_X MB_Y MB_W MB_H rad rad rad rad 120 124 140 1)
    (if (BTN.armed mbtn)
        (Gfx.rounded_rect (+ MB_X st) (+ MB_Y st) (- MB_W (* 2 st)) (- MB_H (* 2 st))
                          rad2 rad2 rad2 rad2 116 172 226 1)
        (Gfx.rounded_rect (+ MB_X st) (+ MB_Y st) (- MB_W (* 2 st)) (- MB_H (* 2 st))
                          rad2 rad2 rad2 rad2 60 62 74 1))
    (set! tw1 (Gfx.text_width_px PM label))
    (set! tx (Math.round (+ MB_X (max2 0.0 (Math.floor (/ (- MB_W tw1) 2.0))))))
    (Gfx.draw_text_px PM label tx MB_TY 225 228 235)
    #t))

(define draw_chrome
  (lambda ()
    {
      (if (== TOP_SHOWN 1) (draw_mode_button) #f)
      (EX.draw_button)
      #t
    }))

;; ---- 模式切换 --------------------------------------------------------------
(define switch_mode
  (lambda ()
    {
      (set! MODE (if (== MODE 0) 1 0))
      (set! SH_FORCE 1)
      (set! MB_ARMED_PREV 0)
      (if (== MODE 0)
          {
            (set! SHORE_BTMR 0.0)
            (CG.on_show)
          }
          {
            ;; 从可见按钮切到海岸时延续 10 秒可见期；若原本隐藏（如键盘直切）则保持隐藏
            (if (== TOP_SHOWN 1)
                (set! SHORE_BTMR 10.0)
                (set! SHORE_BTMR 0.0))
            (SC.on_show)
          })
      (display "[clock] mode=") (display MODE) (newline)
      #t
    }))

;; 顶部两枚按钮（模式 + 退出）与光粒模式底部六枚按钮同步显隐：
;;   · 海岸模式恒显示；
;;   · 光粒模式跟随 (CG.is_visible)（默认隐藏，触摸后与底部按钮同时出现 10 秒，超时同帧隐藏）；
;;   · 显示时与 exit.scm 一致：若手指还按着（正是这一下把按钮唤出来）则等抬起再生效，
;;     避免把“唤醒触摸”误判成点按按钮；隐藏立即生效。
(define update_top_visibility
  (lambda ()
    (define want 0)
    (define lvl 0)
    (define changed 0)
    (set! want (if (== MODE 1)
                   (if (> SHORE_BTMR 0.0) 1 0)
                   (CG.is_visible)))
    (set! lvl (if (Touch.is_pressed) 1 0))
    (if (not (== want TOP_WANT))
        {
          (set! TOP_WANT want)
          (set! changed 1)
          (set! TOP_DIRTY 1)
          (EX.set_shown want)
          (if (== want 0)
              {
                (set! TOP_SHOWN 0)
                (set! MB_ARMED_PREV 0)
                (BTN.reset mbtn)
              }
              #f)
        }
        #f)
    (if (== want 0)
        {
          (if (not (== TOP_SHOWN 0))
              {
                (set! TOP_SHOWN 0)
                (set! MB_ARMED_PREV 0)
                (BTN.reset mbtn)
                (set! TOP_DIRTY 1)
              }
              #f)
        }
        {
          (if (and (== TOP_SHOWN 0) (== lvl 0) (== changed 0))
              {
                (set! TOP_SHOWN 1)
                (BTN.reset mbtn)
                (set! TOP_DIRTY 1)
              }
              #f)
        })
    #t))

;; 键盘统一由外壳消费（库不读 Key）：M/m 切换模式，1/2 直选，Tab/→ 循环切换。
;; 必须排空队列，避免未消费的按键边沿在宿主侧越积越多。
(define read_keys
  (lambda ()
    (set! KEY (Key.take_press))
    (while (> KEY 0)
      {
        (cond ((or (== KEY 109) (== KEY 77)) (switch_mode))
              ((== KEY 49) (if (not (== MODE 0)) (switch_mode) #f))
              ((== KEY 50) (if (not (== MODE 1)) (switch_mode) #f))
              ((or (== KEY 9) (== KEY 3) (== KEY 4)) (switch_mode))
              (else #f))
        (set! KEY (Key.take_press))
      })
    #t))

;; ---- 重绘 / 恢复重排（EX 的 redraw_fn 与 on_resume 钩子）------------------
(define redraw_active
  (lambda ()
    {
      (layout_shell)
      (if (== MODE 0)
          (CG.tick)
          (SC.tick))
      (update_top_visibility)
      (set! SH_FORCE 0)
      (set! SH_LAST (Diag.ms))
      (draw_chrome)
      (Gfx.refresh)
      (set! TOP_DIRTY 0)
      #t
    }))

(define relayout
  (lambda ()
    {
      (CG.relayout)
      (SC.relayout)
      (layout_shell)
      (if (== MODE 0)
          (CG.tick)
          (SC.tick))
      (update_top_visibility)
      (set! SH_FORCE 0)
      (set! SH_LAST (Diag.ms))
      (draw_chrome)
      (Gfx.refresh)
      (set! TOP_DIRTY 0)
      #t
    }))

;; ---- 每拍（33ms）：EX.check → 模式按钮 → 当前模式推进/绘制 → 共用推屏 ---
(define tick
  (lambda ()
    (define now 0)
    (define dt 0)
    (define dirty 0)
    (define lvl 0)
    (define armed 0)
    (set! now (Diag.ms))
    (set! dt (- now TOP_T_LAST))
    (if (< dt 0) (set! dt 0) #f)
    (if (> dt 200) (set! dt 33) #f)
    (set! TOP_T_LAST now)
    ;; 退出确认/右上角「退出」按钮：先于模式逻辑，命中时吞掉这一手边沿
    (EX.check)
    (update_top_visibility)
    ;; 右上角模式按钮：仅在当前可见时参与命中/吞沿（隐藏时按下不反应；
    ;; 唤醒触摸的那一下也不会被当成按钮点按，见 update_top_visibility）。
    (if (and (== TOP_WANT 1) (== TOP_SHOWN 1))
        (if (BTN.track mbtn) (switch_mode) #f)
        #f)
    ;; 键盘 M / 1 / 2 / Tab / → 切换模式（排空队列）
    (read_keys)
    (update_top_visibility)
    (set! lvl (if (Touch.is_pressed) 1 0))
    (if (not (== lvl TOUCH_PREV))
        { (set! TOUCH_PREV lvl) (set! dirty 1) }
        #f)
    ;; 海岸模式顶部按钮自动显隐计时：触摸即续 10 秒（按住期间持续续期），超时隐藏
    (if (== MODE 1)
        {
          (if (> SHORE_BTMR 0.0)
              {
                (set! SHORE_BTMR (- SHORE_BTMR (/ dt 1000.0)))
                (if (< SHORE_BTMR 0.0) (set! SHORE_BTMR 0.0) #f)
              }
              #f)
          (if (== lvl 1) (set! SHORE_BTMR 10.0) #f)
        }
        #f)
    (set! armed (if (and (== TOP_SHOWN 1) (BTN.armed mbtn)) 1 0))
    (if (not (== armed MB_ARMED_PREV))
        { (set! MB_ARMED_PREV armed) (set! dirty 1) }
        #f)
    (if (== MODE 0)
        {
          (CG.tick)
          (set! dirty 1)
        }
        {
          (if (or (== SH_FORCE 1) (>= (- now SH_LAST) SHORE_MS))
              {
                (set! SH_FORCE 0)
                (set! SH_LAST now)
                (SC.tick)
                (set! dirty 1)
              }
              #f)
        })
    ;; 光粒模式里 CG.tick 可能刚更新了控制条剩余时间（出现/超时隐藏），
    ;; 这里立刻同步顶部两枚按钮并在同一帧一起上屏/隐藏。
    (update_top_visibility)
    (if (== TOP_DIRTY 1)
        {
          (set! TOP_DIRTY 0)
          (set! dirty 1)
        }
        #f)
    (if (== dirty 1)
        {
          (draw_chrome)
          (Gfx.refresh)
        }
        #f)
    #t))

;; ---- 启动 ----------------------------------------------------------------
(EX.install_with redraw_active)
(EX.set_shown 0)                   ; 顶部两枚按钮默认隐藏（两种模式一致）
(EX.on_resume relayout)
(CG.init)
(SC.init)
(layout_shell)
(CG.tick)
(update_top_visibility)
(set! SH_FORCE 0)
(set! SH_LAST (Diag.ms))
(set! TOP_T_LAST (Diag.ms))
(draw_chrome)
(Gfx.refresh)
(set! TOP_DIRTY 0)
(set! TOUCH_PREV 0)
(set! MB_ARMED_PREV 0)
(set! _timer (System.set_interval TICK_MS tick))
