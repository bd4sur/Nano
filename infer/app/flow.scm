;@id=flow
;@title=流场
;@version=2026-12-20
;; ============================================================================
;; 流场（Flow）—— 灵机应用程序
;;
;; 把三个流场类 App 整合为同一个 App（参照 app/filter.scm 的集成做法）：
;;   · 光绘流场（原 app/aurora.scm）→ 库 app/lib/flow_aurora.scm
;;   · 混沌蝴蝶（原 app/lorenz.scm）→ 库 app/lib/flow_lorenz.scm
;;   · 热羽流（原 app/plume.scm）   → 库 app/lib/flow_plume.scm
;; 本文件只承担三个模式共用的外壳：画布与字号测量、顶/底栏版面、底栏模式标题、
;; 右下角模式切换按钮、退出按钮、统一节拍与诊断调度。各模式的算法、物理、颜色、
;; 任意分辨率几何与诊断行尽量原样保留在各自库中。
;;
;; 交互：
;;   · 底部右下角按钮循环切换模式：光绘 → 蝴蝶 → 羽流 → 光绘；
;;   · 右上角「退出」与硬 A/ESC 走 app/lib/exit.scm 的统一退出确认；
;;   · 各模式画面全屏铺满，底栏只叠加模式标题与切换按钮。
;;
;; 诊断行（每次 layout 一条）：
;;   [flow] layout screen=WxH sc= k= pmw= pm= lh= ih= bar= top= bot= boty=
;;          hud=x,ty,tw,maxw btn=x,y,w,h m=
;; 周期行（每 400ms）：[flow] m=<0光绘/1蝴蝶/2羽流> ms=<本拍毫秒>
;; 同时保留各模式原有的 [aurora]/[lorenz]/[plume] layout 行与 [fx] 物理诊断行。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Diag)

(import EX "app/lib/exit.scm")
(import FA "app/lib/flow_aurora.scm")
(import FL "app/lib/flow_lorenz.scm")
(import FP "app/lib/flow_plume.scm")

;; ---- 模式：0 = 光绘流场 / 1 = 混沌蝴蝶 / 2 = 热羽流 -------------------------
(define MODE 0)
(define TICK_FLOW 16)              ; 光绘/羽流 60fps 节拍（与各自原 App 一致）
(define TICK_LORENZ 33)            ; 混沌蝴蝶 30fps 节拍（每拍 3 个 Euler 子步）

;; ---- 画布 / 设计基准（320x240 + 中号 12px / 行高 15）-----------------------
(define DW 320.0)
(define DH 240.0)
(define SW 320)
(define SH 240)
(define SX 1.0)
(define SY 1.0)
(define SC 1.0)
(define KS 1.0)
(define K 1.0)
(define PMW 12)
(define PM 12)
(define LH 15)
(define IH 11)

;; ---- 顶 / 底栏与模式切换按钮（初值 = 320x240 基准；layout_init 现算）--------
(define BAR_H 24)
(define TOP_H 24)
(define BOT_H 24)
(define BOT_Y 216)
(define HUD_X 6)
(define HUD_TY 222)
(define HUD_TW 48)
(define HUD_MAXW 308)
(define HUD_S "光绘流场")
(define BTN_W 46)
(define BTN_H 19)
(define BTN_X 270)
(define BTN_Y 218)
(define BTN_PAD 11)
(define TPREV 0)

;; ---- 定时 / 诊断 ------------------------------------------------------------
(define _timer 0)
(define tick_now TICK_FLOW)
(define DMS0 0)

;; ---- 版面小工具 -------------------------------------------------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))
(define tw (lambda (s) (Gfx.text_width_px PM s)))

;; 字模度量：行高 / 墨高（墨高 = CJK「中」的基线上高 + 基线下深）
(define line_h_of
  (lambda (px fb)
    {
      (define fi (Gfx.font_info_px px))
      (if (list? fi) (max2 1 (rnd (get_item fi 2))) fb)
    }))
(define ink_h_of
  (lambda (px fb)
    {
      (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; U+4E2D「中」
      (if (list? gm) (max2 1 (rnd (+ (get_item gm 1) (get_item gm 2)))) fb)
    }))
(define metrics
  (lambda ()
    {
      (set! LH (line_h_of PM 15))
      (set! IH (ink_h_of PM 11))
    }))
;; 在 [y, y+h) 里按墨迹盒垂直居中 → draw_text_px 要的墨迹顶
(define vcen
  (lambda (y h)
    (+ y (max2 0 (Math.floor (/ (- h IH) 2.0))))))
;; 按像素宽裁剪（放得下原样返回，只在 layout / 切模式时调用）
(define clip_px
  (lambda (s maxw)
    {
      (define n (String.length s))
      (define i 0)
      (define acc "")
      (define keep 1)
      (if (<= (tw s) maxw)
          s
          {
            (while (and (< i n) (== keep 1))
              {
                (if (<= (tw (String.concat acc (String.charAt s i))) maxw)
                    (set! acc (String.concat acc (String.charAt s i)))
                    (set! keep 0))
                (set! i (+ i 1))
              })
            acc
          })
    }))

;; ---- 模式标题 / 短标签 ------------------------------------------------------
(define mode_title
  (lambda ()
    (if (== MODE 0) "光绘流场"
        (if (== MODE 1) "混沌蝴蝶" "热羽流"))))
(define mode_short
  (lambda ()
    (if (== MODE 0) "光绘"
        (if (== MODE 1) "蝴蝶" "羽流"))))
(define hud_refresh
  (lambda ()
    {
      (set! HUD_S (clip_px (mode_title) HUD_MAXW))
      (set! HUD_TW (max2 1 (rnd (tw HUD_S))))
    }))

;; ---- 共用版面现算 -----------------------------------------------------------
(define layout_calc
  (lambda ()
    {
      (define ok 1)
      (define title_w 0)
      (define lblmax 0)
      (set! KS (/ (+ 0.0 PM) 12.0))
      (set! K (min2 (max2 SC KS) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (metrics)

      ;; 顶栏 / 底栏：高 = round(1.6 × 中号行高)，下限容下墨高与「退出」按钮
      (set! BAR_H (max2 (rnd (* 1.6 LH))
                         (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h))))
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- SH BOT_H))
      (if (< BOT_Y 1) (set! BOT_Y 1) #f)

      ;; 底部标题（三个模式共用同一位置；文字按墨迹盒在底栏内居中）
      (set! HUD_X (u 6))
      (set! HUD_MAXW (max2 1 (- SW (* 2 HUD_X))))
      (hud_refresh)
      (set! HUD_TY (+ BOT_Y (vcen 0 BOT_H)))

      ;; 底栏右下角模式切换按钮：宽 = 最长短标签实测宽 + 两侧留白
      (set! BTN_PAD (u 11))
      (set! lblmax (max2 (tw "光绘") (max2 (tw "蝴蝶") (tw "羽流"))))
      (set! BTN_W (max2 1 (rnd (+ lblmax (* 2 BTN_PAD)))))
      (set! BTN_H (max2 1 (rnd (min2 BAR_H (+ LH (u 4))))))
      (set! BTN_Y (+ BOT_Y (Math.floor (/ (- BAR_H BTN_H) 2.0))))
      (set! BTN_X (- (- SW (u 4)) BTN_W))

      ;; 放得下吗？放不下就逐 px 收小有效字号（下限 8）
      (set! title_w (max2 (tw "光绘流场") (max2 (tw "混沌蝴蝶") (tw "热羽流"))))
      (if (> (+ (* 2 HUD_X) title_w) SW) (set! ok 0) #f)
      (if (> (+ (+ HUD_X title_w) (u 4)) BTN_X) (set! ok 0) #f)
      (if (< BTN_X 0) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) SW) (set! ok 0) #f)
      (if (> BAR_H SH) (set! ok 0) #f)
      ok
    }))

(define diag_layout
  (lambda () {
    (display "[flow] layout screen=") (display SW) (display "x") (display SH)
    (display " sc=") (display (Math.to_fixed SC 3))
    (display " k=") (display (Math.to_fixed K 3))
    (display " pmw=") (display PMW) (display " pm=") (display PM)
    (display " lh=") (display LH) (display " ih=") (display IH)
    (display " bar=") (display BAR_H)
    (display " top=") (display TOP_H) (display " bot=") (display BOT_H)
    (display " boty=") (display BOT_Y)
    (display " hud=") (display HUD_X) (display ",") (display HUD_TY)
    (display ",") (display HUD_TW) (display ",") (display HUD_MAXW)
    (display " btn=") (display (rnd BTN_X)) (display ",")
    (display (rnd BTN_Y)) (display ",")
    (display (rnd BTN_W)) (display ",") (display (rnd BTN_H))
    (display " m=") (display MODE)
    (newline)
    #t
  }))

(define layout_init
  (lambda ()
    {
      (define done 0)
      (define t1 0)
      (define t2 0)
      (define t3 0)
      (set! SW (max2 1 (rnd (Gfx.width))))
      (set! SH (max2 1 (rnd (Gfx.height))))
      (set! SX (/ (+ 0.0 SW) DW))
      (set! SY (/ (+ 0.0 SH) DH))
      (set! SC (max2 0.01 (min2 SX SY)))
      (set! PMW (clampv (rnd (Gfx.font_role_px 1)) 8 48))
      (set! PM PMW)
      ;; 先让 exit.scm 按当前字号重算按钮几何（拿 btn_h 作为栏高下限）
      (EX.set_bar_h 0)
      (set! done 0)
      (while (== done 0)
        {
          (set! done (layout_calc))
          (if (== done 1)
              #f
              (if (> PM 8)
                  (set! PM (- PM 1))
                  (set! done 1)))
        })
      (EX.set_bar_h BAR_H)
      (hud_refresh)
      (set! t1 (max2 1 (rnd (tw "光绘流场"))))
      (set! t2 (max2 1 (rnd (tw "混沌蝴蝶"))))
      (set! t3 (max2 1 (rnd (tw "热羽流"))))
      (diag_layout)
      ;; 把共用版面量分发给三个模式库（各自算本模式几何并输出原诊断行）
      (FA.set_metrics SW SH SX SY SC KS K PMW PM LH IH BAR_H TOP_H BOT_H BOT_Y HUD_X HUD_TY t1)
      (FL.set_metrics SW SH SX SY SC KS K PMW PM LH IH BAR_H TOP_H BOT_H BOT_Y HUD_X HUD_TY t2)
      (FP.set_metrics SW SH SX SY SC KS K PMW PM LH IH BAR_H TOP_H BOT_H BOT_Y HUD_X HUD_TY t3)
      #t
    }))

(define relayout
  (lambda ()
    {
      (layout_init)
      (FP.rebuild)                 ; 热羽流原 relayout 会按新几何重建粒子
      (FA.reset_clock)
      (FL.reset_clock)
      (FP.reset_clock)
      #t
    }))

;; ---- 共用绘制：底栏标题 + 模式切换按钮 --------------------------------------
(define draw_hud
  (lambda ()
    (Gfx.draw_text_px PM HUD_S HUD_X HUD_TY 150 255 215)))

(define draw_mode_button
  (lambda () {
    (define s (mode_short))
    (define tw1 (tw s))
    (Gfx.rounded_rect BTN_X BTN_Y BTN_W BTN_H
                      (u 6) (u 6) (u 6) (u 6)
                      0 0 0 120)
    (Gfx.draw_text_px PM s
        (Math.round (+ BTN_X (max2 0 (Math.floor (/ (- BTN_W tw1) 2.0)))))
        (vcen BTN_Y BTN_H)
        235 240 248)
  }))

(define hit_mode_button
  (lambda (tx ty)
    (and (and (>= tx BTN_X) (< tx (+ BTN_X BTN_W)))
         (and (>= ty BTN_Y) (< ty (+ BTN_Y BTN_H))))))

;; ---- 模式切换 / 节拍 --------------------------------------------------------
(define set_tick
  (lambda (ms)
    (if (== ms tick_now)
        #f
        {
          (System.clear_interval _timer)
          (set! _timer (System.set_interval ms tick))
          (set! tick_now ms)
        })))

(define cycle_mode
  (lambda () {
    (set! MODE (if (== MODE 0) 1 (if (== MODE 1) 2 0)))
    (hud_refresh)
    (if (== MODE 0) (FA.reset_clock)
        (if (== MODE 1) (FL.reset_clock)
            (FP.reset_clock)))
    (set_tick (if (== MODE 1) TICK_LORENZ TICK_FLOW))
    (display "[flow] mode=") (display MODE) (newline)
    #t
  }))

(define handle_touch
  (lambda () {
    (define tx (Touch.x))
    (define ty (Touch.y))
    (define lvl (Touch.is_pressed))
    (define pe (Touch.take_press))
    (Touch.take_release)
    (define press_edge (or pe (and lvl (== TPREV 0))))
    (if press_edge
        (if (hit_mode_button tx ty)
            (cycle_mode)
            #f)
        #f)
    (set! TPREV (if lvl 1 0))
  }))

(define tick
  (lambda () {
    (define w0 0)
    (set! w0 (Diag.ms))
    (EX.check)
    (handle_touch)
    (if (== MODE 0) (FA.step w0)
        (if (== MODE 1) (FL.step w0)
            (FP.step w0)))
    (draw_hud)
    (draw_mode_button)
    (EX.draw_button)
    (Gfx.refresh)
    (if (== MODE 0) (FA.frame_done w0)
        (if (== MODE 1) (FL.frame_done w0)
            (FP.frame_done w0)))
    (if (> (- (Diag.ms) DMS0) 400)
        {
          (set! DMS0 (Diag.ms))
          (display "[flow] m=") (display MODE)
          (display " ms=") (display (- (Diag.ms) w0))
          (newline)
        }
        #f)
  }))

;; ---- 启动 -------------------------------------------------------------------
(EX.install)
(EX.on_resume relayout)
(layout_init)
(FA.init)
(FL.init)
(FP.init)
(FA.reset_clock)
(FL.reset_clock)
(FP.reset_clock)
(if (== MODE 0) (FA.first_frame)
    (if (== MODE 1) (FL.first_frame)
        (FP.first_frame)))
(draw_hud)
(draw_mode_button)
(EX.draw_button)
(Gfx.refresh)
(set! DMS0 (Diag.ms))
(set! tick_now TICK_FLOW)
(set! _timer (System.set_interval TICK_FLOW tick))
