;@id=filter
;@title=滤镜
;@version=2026-12-18
;; ============================================================================
;; 滤镜（Photo Filters）—— 灵机应用程序
;;
;; 把三个在图片上叠加滤镜的应用整合为同一个 App：
;;   · 液态玻璃（原 app/glass.scm）→ 库 app/lib/filter_glass.scm（算法/物理/参数/双算法）
;;   · 水波（原 app/ripple.scm）    → 库 app/lib/filter_ripple.scm（二维波场折射）
;;   · 雨滴（原 app/raindrop.scm）  → 库 app/lib/filter_raindrop.scm（雨珠/高度场/物理）
;; 本文件只承担三个滤镜共用的外壳：底图选取与加载（app/lib/filepicker.scm）、
;; 通用参数面板与滑块、底部按钮条（滤镜切换 / 参数 / 底图 / 动作）、提示条、
;; 退出按钮与每拍调度。各滤镜的算法与交互逻辑尽量原样保留在各自库中。
;;
;; 交互：
;;   · 底部第 1 枚按钮（显示当前滤镜名「玻璃 / 水波 / 雨滴」）循环切换滤镜；
;;   · 「参数」打开当前滤镜的参数面板滑块（水波无参数）；
;;   · 「底图」打开共用文件选择器，选中后三套滤镜都改用新底图（玻璃重建 mip 链）；
;;   · 第 4 枚动作按钮：玻璃=加速/参考算法切换，水波=复位波场，雨滴=新雨；
;;   · 画布上的手势沿用各自原 App：
;;       玻璃：拖动圆盘 / 点空白滑过去；水波：按住激起波纹；雨滴：拖动擦玻璃、点按加水珠。
;;
;; 诊断行（每 400ms 一条）：
;;   [filter] m=<0玻璃/1水波/2雨滴> ms=<本拍毫秒> img=<底图> a=<算法>
;; 同时输出当前滤镜原有的 [glass]/[rain]/[ripple] 行，便于端到端断言。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Diag)

(import EX "app/lib/exit.scm")
(import FP "app/lib/filepicker.scm")
(import FG "app/lib/filter_glass.scm")
(import FR "app/lib/filter_ripple.scm")
(import FD "app/lib/filter_raindrop.scm")

;; ---- 底图与画布 -------------------------------------------------------------

(define IMG "wallpaper/wp.png")
(define IMG_EXTS "png,jpg,jpeg,bmp,gif,tga")
(define TICK_MS 33)

;; ---- 滤镜模式：0 = 液态玻璃 / 1 = 水波 / 2 = 雨滴 ---------------------------

(define MODE 0)

;; ---- 版面（设计基准 320×240 + 中号 12px / 行高 15，layout_init 现算）--------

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
(define PLW 16)
(define PL 16)
(define LHM 15)
(define INKM 11)
(define INKL 13)
(define BAR_H 24)
(define TOP_H 24)
(define BOT_H 24)
(define BOT_Y 216)
(define PANEL_Y 106)
(define PANEL_H 134)
(define PANEL_PAD_B 5)
(define ROW_Y0 130)
(define ROW_H 15)
(define TX0 84.0)
(define TX1 236.0)
(define VALUE_X 244.0)
(define LABEL_X 8.0)
(define TITLE_X 8.0)
(define KNOB_R 4.0)
(define TRACK_TH 1)
(define COL_X 268)
(define COL_Y 110)
(define COL_W 46)
(define COL_H 15)
(define COL_PAD 11)
(define BTN_N 4)
(define BTN_GAP 4)
(define BTN_MX 4)
(define BTN_PAD 11)
(define BTN_W 46)
(define BTN_H 19)
(define BTN_Y 218)
(define MSG_Y 190)
(define MSG_H 17)
(define MSG_PADX 5)
(define MSG_EXTRA 8)
(define MSG_PADY 3)

;; ---- 交互 / 定时 ------------------------------------------------------------

(define PANEL 0)
(define SEL -1)
(define TOUCH_OWNER 0)          ;; 0 无 / 1 外壳 UI / 2 画布（当前滤镜）
(define TPREV 0)
(define FORCE 1)
(define MSG "")
(define MSGT 0.0)
(define FRAMES 0)
(define MS0 0)
(define MST 0)
(define DMS0 0)
(define _timer 0)
(define tick_now TICK_MS)

;; ---- 小工具 -----------------------------------------------------------------

(define mx (lambda (a b) (if (> a b) a b)))
(define mn (lambda (a b) (if (< a b) a b)))
(define absf (lambda (x) (if (< x 0.0) (- 0 x) x)))
(define cl01 (lambda (x) (if (< x 0.0) 0.0 (if (> x 1.0) 1.0 x))))
(define clampg
  (lambda (v lo hi)
    (if (< v lo) lo (if (> v hi) hi v))))
(define rnd (lambda (x) (Math.round x)))

(define fmt_num
  (lambda (v prec)
    (if (== prec 0)
        (String.atom_to_string (Math.round v))
        {
          (define sc (if (== prec 1) 10.0 100.0))
          (define pad (if (== prec 1) 10.0 100.0))
          (define neg (if (< v 0.0) 1 0))
          (define av (if (== neg 1) (- 0 v) v))
          (define n (Math.round (* av sc)))
          (define ip (Math.floor (/ n sc)))
          (define fp (- n (* ip sc)))
          (String.concat (if (== neg 1) "-" "")
                         (String.concat (String.atom_to_string ip)
                                        (String.concat
                                          "."
                                          (String.slice (String.atom_to_string (+ fp pad))
                                                       1 (+ 1 prec)))))
        })))

;; ---- 当前滤镜的参数表访问 ----------------------------------------------------

(define pcount
  (lambda ()
    (if (== MODE 0) (FG.param_n)
        (if (== MODE 1) (FR.param_n)
            (FD.param_n)))))

(define param_name
  (lambda (i)
    (if (== MODE 0) (FG.param_name i)
        (if (== MODE 1) (FR.param_name i)
            (FD.param_name i)))))

(define param_min
  (lambda (i)
    (if (== MODE 0) (FG.param_min i)
        (if (== MODE 1) (FR.param_min i)
            (FD.param_min i)))))

(define param_max
  (lambda (i)
    (if (== MODE 0) (FG.param_max i)
        (if (== MODE 1) (FR.param_max i)
            (FD.param_max i)))))

(define param_step
  (lambda (i)
    (if (== MODE 0) (FG.param_step i)
        (if (== MODE 1) (FR.param_step i)
            (FD.param_step i)))))

(define param_prec
  (lambda (i)
    (if (== MODE 0) (FG.param_prec i)
        (if (== MODE 1) (FR.param_prec i)
            (FD.param_prec i)))))

(define param_value
  (lambda (i)
    (if (== MODE 0) (FG.param_value i)
        (if (== MODE 1) (FR.param_value i)
            (FD.param_value i)))))

(define param_set
  (lambda (i v)
    (if (== MODE 0) (FG.param_set i v)
        (if (== MODE 1) #t
            (FD.param_set i v)))))

(define filter_title
  (lambda ()
    (if (== MODE 0) "滤镜 · 液态玻璃"
        (if (== MODE 1) "滤镜 · 水波"
            "滤镜 · 雨滴"))))

(define panel_title
  (lambda ()
    (if (== MODE 0) "液态玻璃 · 参数" "雨滴 · 参数")))

(define btn_label
  (lambda (i)
    (if (== i 0)
        (if (== MODE 0) "玻璃" (if (== MODE 1) "水波" "雨滴"))
        (if (== i 1) "参数"
            (if (== i 2) "底图"
                (if (== MODE 0)
                    (if (== (FG.algo) 0) "加速" "参考")
                    (if (== MODE 1) "复位" "新雨")))))))

;; ---- 版面工具 ---------------------------------------------------------------

(define u (lambda (n) (if (<= n 0) 0 (mx 1 (Math.round (* n K))))))
(define tw (lambda (s) (Gfx.text_width_px PM s)))
(define line_h_of
  (lambda (px fb)
    {
      (define fi (Gfx.font_info_px px))
      (if (list? fi) (mx 1 (Math.round (get_item fi 2))) fb)
    }))
(define ink_h_of
  (lambda (px fb)
    {
      (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
      (if (list? gm) (mx 1 (Math.round (+ (get_item gm 1) (get_item gm 2)))) fb)
    }))
(define metrics
  (lambda ()
    {
      (set! LHM (line_h_of PM 15))
      (set! INKM (ink_h_of PM 11))
      (set! INKL (ink_h_of PL 13))
    }))
(define vcen
  (lambda (y h)
    (+ y (mx 0 (Math.floor (/ (- h INKM) 2.0))))))
(define vcen_l
  (lambda (y h)
    (+ y (mx 0 (Math.floor (/ (- h INKL) 2.0))))))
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

(define btn_x (lambda (i) (+ BTN_MX (* i (+ BTN_W BTN_GAP)))))

(define hit_button
  (lambda (tx ty)
    (if (or (< ty BTN_Y) (>= ty (+ BTN_Y BTN_H)))
        -1
        {
          (define i 0)
          (define hit -1)
          (while (< i BTN_N) {
            (if (and (>= tx (btn_x i)) (< tx (+ (btn_x i) BTN_W))) (set! hit i) #f)
            (set! i (+ i 1))
          })
          hit
        })))

(define row_of
  (lambda (y)
    (if (< y ROW_Y0)
        -1
        {
          (define i (Math.floor (/ (- y ROW_Y0) ROW_H)))
          (if (and (>= i 0) (< i (pcount))) i -1)
        })))

;; 滑块 tx → 量化值 → 写入当前滤镜
(define param_apply
  (lambda (i tx)
    {
      (define lo (param_min i))
      (define hi (param_max i))
      (define st (param_step i))
      (define f (cl01 (/ (- tx TX0) (- TX1 TX0))))
      (define v (+ lo (* f (- hi lo))))
      (define q (* st (Math.round (/ v st))))
      (if (< q lo) (set! q lo) #f)
      (if (> q hi) (set! q hi) #f)
      (if (not (== q (param_value i)))
          {
            (param_set i q)
            (set! FORCE 1)
          }
          #f)
    }))

;; ---- 版面现算 ---------------------------------------------------------------

(define layout_calc
  (lambda ()
    {
      (define title_w 0)
      (define lmax 0)
      (define vmax 0)
      (define slot 0)
      (define ok 1)
      (set! KS (/ (+ 0.0 PM) 12.0))
      (set! K (mn (mx SC KS) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (metrics)

      (set! BAR_H (mx (Math.round (* 1.6 LHM)) (Math.round EX.btn_h)))
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- SH BOT_H))

      (set! BTN_GAP (u 4))
      (set! BTN_MX (u 4))
      (set! BTN_PAD (u 11))
      (set! lmax (mx (tw "玻璃")
                     (mx (tw "水波")
                         (mx (tw "雨滴")
                             (mx (tw "参数")
                                 (mx (tw "底图")
                                     (mx (tw "加速")
                                         (mx (tw "参考")
                                             (mx (tw "复位") (tw "新雨"))))))))))
      (set! slot (Math.floor (/ (- (- SW (* 2 BTN_MX)) (* BTN_GAP (- BTN_N 1))) BTN_N)))
      (if (< slot 1) (set! slot 1) #f)
      (set! BTN_W (Math.round (mn (+ lmax (* 2 BTN_PAD)) slot)))
      (if (< BTN_W 1) (set! BTN_W 1) #f)
      (set! BTN_H (Math.round (mn BAR_H (+ LHM (u 4)))))
      (if (< BTN_H 1) (set! BTN_H 1) #f)
      (set! BTN_Y (+ BOT_Y (Math.floor (/ (- BAR_H BTN_H) 2))))

      (set! MSG_PADX (u 5))
      (set! MSG_EXTRA (u 8))
      (set! MSG_PADY (u 3))
      (set! MSG_H (+ INKM (* 2 MSG_PADY)))
      (set! MSG_Y (mx TOP_H (- BOT_Y (u 26))))

      (set! PANEL_PAD_B (u 5))
      (set! ROW_H (mx LHM (+ INKM (* 2 (u 1)))))
      (define pn (pcount))
      (define rowsn (if (< pn 1) 0 pn))
      (set! PANEL_H (+ (+ BAR_H (* ROW_H rowsn)) PANEL_PAD_B))
      (set! PANEL_Y (- SH PANEL_H))
      (set! ROW_Y0 (+ PANEL_Y BAR_H))

      (set! LABEL_X (u 8))
      (set! TITLE_X (u 8))
      (set! TX0 (Math.round (* (* 1.0 SW) (/ 84.0 320.0))))
      (set! TX1 (Math.round (* (* 1.0 SW) (/ 236.0 320.0))))
      (set! VALUE_X (Math.round (* (* 1.0 SW) (/ 244.0 320.0))))
      (set! KNOB_R (mx 1.5 (* 4.0 K)))
      (set! TRACK_TH (mx 1 (Math.round K)))

      (set! COL_PAD (u 11))
      (set! COL_W (Math.round (+ (tw "收起") (* 2 COL_PAD))))
      (set! COL_H LHM)
      (set! COL_X (- (- SW (u 6)) COL_W))
      (set! COL_Y (+ PANEL_Y (Math.floor (/ (- BAR_H COL_H) 2))))

      (set! title_w (mx (tw (filter_title)) (tw (panel_title))))
      (set! vmax (mx (tw "120") (mx (tw "3.00") (mx (tw "12.0") (mx (tw "0.80") (mx (tw "60") (tw "1.80")))))))
      (if (> (+ (+ TITLE_X title_w) (u 6)) (Math.round (EX.bx))) (set! ok 0) #f)
      (if (> (+ lmax (* 2 BTN_PAD)) slot) (set! ok 0) #f)
      (if (> (+ LABEL_X lmax) TX0)
          (if (> (pcount) 0) (set! ok 0) #f)
          #f)
      (if (> (+ VALUE_X vmax) (- SW (u 4)))
          (if (> (pcount) 0) (set! ok 0) #f)
          #f)
      (if (> (pcount) 0)
          (if (> (+ TITLE_X (tw (panel_title))) COL_X)
              (if (> (+ (+ TITLE_X (tw (panel_title))) (u 6)) COL_X) (set! ok 0) #f)
              #f)
          #f)
      (if (> (pcount) 0)
          (if (< PANEL_Y (+ TOP_H (u 4))) (set! ok 0) #f)
          #f)
      (if (< COL_X 0) (set! ok 0) #f)
      (if (< TX1 (+ TX0 1)) (set! ok 0) #f)
      ok
    }))

(define diag_layout
  (lambda () {
    (display "[filter] layout screen=") (display SW) (display "x") (display SH)
    (display " sx=") (display (Math.to_fixed SX 3))
    (display " sy=") (display (Math.to_fixed SY 3))
    (display " sc=") (display (Math.to_fixed SC 3))
    (display " k=") (display (Math.to_fixed K 3))
    (display " pm=") (display PM)
    (display " bar=") (display BAR_H)
    (display " top=") (display TOP_H)
    (display " bot=") (display BOT_H)
    (display " boty=") (display BOT_Y)
    (display " ex=") (display (rnd (EX.bx)))
    (display ",") (display (rnd EX.btn_y))
    (display ",") (display (rnd EX.btn_w))
    (display ",") (display (rnd EX.btn_h))
    (display " panel=") (display PANEL_Y) (display ",") (display PANEL_H)
    (display " row=") (display ROW_Y0) (display ",") (display ROW_H)
    (display " track=") (display TX0) (display ",") (display TX1)
    (display " col=") (display COL_X) (display ",") (display COL_Y)
    (display ",") (display COL_W) (display ",") (display COL_H)
    (display " btn=") (display BTN_Y) (display ",") (display BTN_H)
    (display ",") (display BTN_W)
    (display " msg=") (display MSG_Y) (display ",") (display MSG_H)
    (newline)
    #t
  }))

(define layout_init
  (lambda () {
    (define done 0)
    (set! SW (mx 1 (Math.round (Gfx.width))))
    (set! SH (mx 1 (Math.round (Gfx.height))))
    (set! SX (/ (+ 0.0 SW) DW))
    (set! SY (/ (+ 0.0 SH) DH))
    (set! SC (mx 0.01 (mn SX SY)))
    (set! PMW (clampg (Math.round (Gfx.font_role_px 1)) 8 48))
    (set! PLW (clampg (Math.round (Gfx.font_role_px 2)) 8 48))
    (set! PM PMW)
    (set! PL (mx PLW PMW))
    (EX.set_bar_h 0)
    (set! done 0)
    (while (== done 0)
      {
        (set! done (layout_calc))
        (if (== done 1)
            #f
            (if (> PM 8)
                { (set! PM (- PM 1)) (set! PL (mx PL PM)) }
                (set! done 1)))
      })
    (EX.set_bar_h BAR_H)
    (FG.set_metrics SW SH SX SY SC PM PL)
    (FR.set_metrics SW SH SC)
    (FD.set_metrics SW SH SX SY SC K PM)
    (diag_layout)
    #t
  }))

;; ---- 绘制：标题 / 参数面板 / 底部按钮 / 提示条 ------------------------------

(define draw_title
  (lambda () {
    (define exl (Math.round (EX.bx)))
    (define maxw (mx 1 (- (- exl TITLE_X) (u 4))))
    (Gfx.draw_text_px PM (clip_px (filter_title) maxw)
        TITLE_X (vcen 0 BAR_H) 235 240 250)
  }))

(define draw_slider
  (lambda (i y)
    {
      (define v (param_value i))
      (define lo (param_min i))
      (define hi (param_max i))
      (define f (cl01 (/ (- v lo) (- hi lo))))
      (define kx (+ TX0 (* f (- TX1 TX0))))
      (define ky (+ y (Math.round (* ROW_H 0.5))))
      (define kxi (Math.round kx))
      (define thi (Math.floor (/ TRACK_TH 2.0)))
      (Gfx.draw_text_px PM (param_name i) LABEL_X (vcen y ROW_H) 210 216 226)
      (Gfx.fill_rect TX0 (- ky thi) (mx 1 (- TX1 TX0)) TRACK_TH 76 82 96)
      (if (> kxi TX0)
          (Gfx.fill_rect TX0 (- ky thi) (mx 1 (- kxi TX0)) TRACK_TH 118 176 236)
          #f)
      (Gfx.fill_dot_aa_mode kx ky KNOB_R 226 236 250 255)
      (Gfx.draw_text_px PM (fmt_num v (param_prec i)) VALUE_X (vcen y ROW_H) 226 232 244)
    }))

(define draw_panel
  (lambda () {
    (define cw (tw "收起"))
    (define i 0)
    (define avail (mx 1 (- (- COL_X (u 6)) TITLE_X)))
    (Gfx.rounded_rect 0 PANEL_Y SW PANEL_H (u 8) (u 8) 0 0 12 14 18 226)
    (Gfx.draw_text_px PM (clip_px (panel_title) avail) TITLE_X (vcen PANEL_Y BAR_H) 150 196 240)
    (Gfx.rounded_rect COL_X COL_Y COL_W COL_H (u 4) (u 4) (u 4) (u 4) 60 62 74 255)
    (Gfx.draw_text_px PM "收起"
        (+ COL_X (mx 0 (Math.floor (/ (- COL_W cw) 2.0))))
        (vcen COL_Y COL_H)
        225 228 235)
    (while (< i (pcount)) {
      (draw_slider i (+ ROW_Y0 (* i ROW_H)))
      (set! i (+ i 1))
    })
  }))

(define draw_buttons
  (lambda () {
    (define i 0)
    (define s "")
    (define tw1 0)
    (while (< i BTN_N) {
      (set! s (btn_label i))
      (set! tw1 (tw s))
      (Gfx.rounded_rect (btn_x i) BTN_Y BTN_W BTN_H (u 6) (u 6) (u 6) (u 6) 0 0 0 120)
      (Gfx.draw_text_px PM s
          (Math.round (+ (btn_x i) (mx 0 (Math.floor (/ (- BTN_W tw1) 2.0)))))
          (vcen BTN_Y BTN_H)
          235 240 248)
      (set! i (+ i 1))
    })
  }))

(define draw_msg
  (lambda ()
    (if (and (> MSGT 0.0) (< (Diag.ms) MSGT))
        {
          (define w (+ (tw MSG) MSG_EXTRA))
          (define bw (Math.round (mn w (mx 1 (- SW (u 4))))))
          (define bx (Math.floor (/ (- SW bw) 2.0)))
          (define maxw (mx 1 (- bw MSG_EXTRA)))
          (define show (clip_px MSG maxw))
          (Gfx.rounded_rect bx MSG_Y bw MSG_H (u 5) (u 5) (u 5) (u 5) 0 0 0 200)
          (Gfx.draw_text_px PM show (+ bx MSG_PADX) (vcen MSG_Y MSG_H) 235 240 250)
        }
        #f)))

;; ---- 滤镜切换 / 动作 ---------------------------------------------------------

(define cycle_mode
  (lambda () {
    (set! MODE (if (== MODE 0) 1 (if (== MODE 1) 2 0)))
    (set! PANEL 0)
    (set! SEL -1)
    (set! TOUCH_OWNER 0)
    (set! FORCE 1)
    (layout_init)
    (FG.apply_params)
    (FD.apply_params)
    (set! MSG (filter_title))
    (set! MSGT (+ (Diag.ms) 1200))
  }))

(define do_action
  (lambda ()
    (if (== MODE 0)
        {
          (FG.toggle_algo)
          (set! MSG (if (== (FG.algo) 0) "算法：加速版（C 内层循环）" "算法：参考实现（逐像素 Scheme，较慢）"))
          (set! MSGT (+ (Diag.ms) 2000))
          (set! FORCE 1)
        }
        (if (== MODE 1)
            {
              (FR.reset_action)
              (set! MSG "水波已复位")
              (set! MSGT (+ (Diag.ms) 1000))
              (set! FORCE 1)
            }
            {
              (FD.reset_action)
              (set! MSG "新雨")
              (set! MSGT (+ (Diag.ms) 900))
              (set! FORCE 1)
            }))))

;; ---- 共用底图选择 / 加载（原三 App 的选图逻辑合并到这里）---------------------

(define dir_of
  (lambda (p) {
    (define n (String.length p))
    (define i (- n 1))
    (define k -1)
    (while (>= i 0) {
      (if (== (String.charCodeAt i p) 47)
          { (set! k i) break }
          #f)
      (set! i (- i 1))
    })
    (if (== k 0) "/" (if (< k 0) "." (String.slice p 0 k)))
  }))

(define start_picker
  (lambda () {
    (set! PANEL 0)
    (set! SEL -1)
    (set! TOUCH_OWNER 0)
    (FP.start_at "选择底图" IMG_EXTS (dir_of IMG))
    (set_tick (FP.tick_ms))
  }))

(define set_base_image
  (lambda (p) {
    (if (null? (Gfx.image_size p))
        {
          (set! MSG (String.concat "无法解码：" p))
          (set! MSGT (+ (Diag.ms) 2200))
        }
        {
          (set! IMG p)
          (FG.set_image p)
          (FR.set_image p)
          (FD.set_image p)
          (set! MSG (String.concat "底图已换为 " p))
          (set! MSGT (+ (Diag.ms) 1600))
        })
    (set! FORCE 1)
  }))

(define after_picker
  (lambda () {
    (Touch.take_press)
    (Touch.take_release)
    (set! TPREV (if (Touch.is_pressed) 1 0))
    (set! TOUCH_OWNER 0)
    (set! SEL -1)
    (set! FORCE 1)
  }))

(define tick_picker
  (lambda () {
    (define r (FP.step))
    (if (== r 1)
        {
          (define picked (FP.result))
          (FP.reset)
          (set_tick TICK_MS)
          (set_base_image picked)
          (after_picker)
        }
        #f)
    (if (== r 2)
        {
          (FP.reset)
          (set_tick TICK_MS)
          (after_picker)
        }
        #f)
  }))

;; ---- 触屏：外壳 UI + 当前滤镜画布 --------------------------------------------

(define touch_lib
  (lambda (tx ty lvl pe re active)
    (if (== MODE 0) (FG.touch tx ty lvl pe re active)
        (if (== MODE 1) (FR.touch tx ty lvl pe re active)
            (FD.touch tx ty lvl pe re active)))))

(define handle_touch
  (lambda () {
    (define tx (Touch.x))
    (define ty (Touch.y))
    (define lvl (Touch.is_pressed))
    (define pe (Touch.take_press))
    (define re (Touch.take_release))
    (define press_edge (or pe (and lvl (== TPREV 0))))
    (define release_edge (or re (and (not lvl) (== TPREV 1))))
    (define active 0)
    (define pe_lib #f)
    (define re_lib #f)

    (if press_edge
        (if (== PANEL 1)
            (if (>= ty PANEL_Y)
                {
                  (set! TOUCH_OWNER 1)
                  (set! FORCE 1)
                  (if (and (>= tx COL_X) (< tx (+ COL_X COL_W))
                           (< ty (+ (+ PANEL_Y BAR_H) (u 2))))
                      { (set! PANEL 0) (set! SEL -1) }
                      {
                        (set! SEL (row_of ty))
                        (if (>= SEL 0) (param_apply SEL tx) #f)
                      })
                }
                {
                  (set! TOUCH_OWNER 1)
                  (set! PANEL 0)
                  (set! SEL -1)
                  (set! FORCE 1)
                })
            {
              (define bi (hit_button tx ty))
              (if (>= bi 0)
                  {
                    (set! TOUCH_OWNER 1)
                    (set! FORCE 1)
                    (if (== bi 0) (cycle_mode) #f)
                    (if (== bi 1)
                        (if (> (pcount) 0)
                            {
                              (set! PANEL 1)
                              (set! SEL -1)
                              (if (== MODE 0) (FG.fit_above PANEL_Y) #f)
                            }
                            {
                              (set! MSG "水波：按住画面激起波纹")
                              (set! MSGT (+ (Diag.ms) 1400))
                            })
                        #f)
                    (if (== bi 2) (start_picker) #f)
                    (if (== bi 3) (do_action) #f)
                  }
                  {
                    (set! TOUCH_OWNER 2)
                    (set! pe_lib #t)
                  })
            })
        #f)

    (if (and release_edge (== TOUCH_OWNER 2))
        (set! re_lib #t)
        #f)

    ;; 持有 UI 的拖动滑块
    (if (and lvl (== TOUCH_OWNER 1) (not press_edge))
        (if (>= SEL 0) (param_apply SEL tx) #f)
        #f)

    (if (== TOUCH_OWNER 2) (set! active 1) #f)
    (touch_lib tx ty lvl pe_lib re_lib active)

    (if release_edge
        {
          (set! TOUCH_OWNER 0)
          (set! SEL -1)
          (set! TPREV 0)
        }
        (set! TPREV (if lvl 1 0)))
  }))

;; ---- 绘制一帧 ---------------------------------------------------------------

(define draw_frame
  (lambda () {
    (if (== MODE 0) (FG.render)
        (if (== MODE 1) (FR.render)
            (FD.render)))
    (draw_title)
    (if (== PANEL 1) (draw_panel) (draw_buttons))
    (draw_msg)
  }))

(define force_redraw (lambda () (set! FORCE 1)))

;; ---- 节拍：常规 33ms；文件选择器活动期间 16ms -------------------------------

(define set_tick
  (lambda (ms)
    (if (== ms tick_now)
        #f
        {
          (System.clear_interval _timer)
          (set! _timer (System.set_interval ms on_tick))
          (set! tick_now ms)
        })))

(define on_tick
  (lambda ()
    (if (FP.active)
        (tick_picker)
        (tick))))

(define tick
  (lambda () {
    (set! MS0 (Diag.ms))
    (EX.check)
    (if (== MODE 0) (FG.begin_tick) #f)
    (handle_touch)
    (if (== MODE 0) (FG.step)
        (if (== MODE 1) (FR.step)
            (FD.step)))
    (if (and (> MSGT 0.0) (> (Diag.ms) MSGT))
        { (set! MSGT 0.0) (set! FORCE 1) }
        #f)
    (define need 0)
    (if (or (== FORCE 1) (not (== MODE 0)))
        (set! need 1)
        (if (== (FG.want_redraw) 1) (set! need 1) #f))
    (if (== need 1)
        {
          (draw_frame)
          (EX.draw_button)
          (Gfx.refresh)
          (if (== MODE 0) (FG.mark_drawn) #f)
          (set! FORCE 0)
          (set! FRAMES (+ FRAMES 1))
        }
        #f)
    (if (== MODE 0) (FG.end_tick) #f)
    (set! MST (- (Diag.ms) MS0))
    (if (> (- (Diag.ms) DMS0) 400)
        {
          (set! DMS0 (Diag.ms))
          (display "[filter] m=") (display MODE)
          (display " ms=") (display MST)
          (display " img=") (display IMG)
          (if (== MODE 0) (FG.print_diag)
              (if (== MODE 1) (FR.print_diag)
                  (FD.print_diag)))
        }
        #f)
  }))

;; ---- 底图读不到时的错误画面 --------------------------------------------------

(define draw_error
  (lambda () {
    (define x0 (u 6))
    (define maxw (mx 1 (- SW (* 2 x0))))
    (define y1 (Math.round (* (* 1.0 SH) (/ 100.0 240.0))))
    (define y2 (Math.round (* (* 1.0 SH) (/ 120.0 240.0))))
    (define y3 (Math.round (* (* 1.0 SH) (/ 220.0 240.0))))
    (define err_s (String.concat "读取 " (String.concat IMG " 失败")))
    (Gfx.clear)
    (Gfx.draw_text_px PL "滤镜" x0 (vcen_l 0 BAR_H) 255 255 255)
    (Gfx.draw_text_px PM (clip_px err_s maxw) x0 y1 255 80 80)
    (Gfx.draw_text_px PM (clip_px "请将图片放入资源根目录" maxw) x0 y2 180 180 180)
    (Gfx.draw_text_px PM "A返回" x0 y3 180 180 180)
    (EX.draw_button)
    (Gfx.refresh)
  }))

(define error_tick
  (lambda () {
    (EX.check)
    (draw_error)
  }))

;; ---- 从后台/设置页恢复：字号可能变过 → 重排版面并强制重画 --------------------

(define relayout
  (lambda () {
    (layout_init)
    (FG.apply_params)
    (FD.apply_params)
    (set! FORCE 1)
    #t
  }))

;; ---- 启动 -------------------------------------------------------------------

(EX.install_with force_redraw)
(EX.on_resume relayout)
(layout_init)

(if (null? (Gfx.image_size IMG))
    {
      (draw_error)
      (set! tick_now 200)
      (set! _timer (System.set_interval 200 error_tick))
    }
    {
      (FG.init)
      (FR.init)
      (FD.init)
      (FG.set_image IMG)
      (FR.set_image IMG)
      (FD.set_image IMG)
      (draw_frame)
      (EX.draw_button)
      (Gfx.refresh)
      (FG.mark_drawn)
      (set! FORCE 0)
      (set! DMS0 (Diag.ms))
      (set! tick_now TICK_MS)
      (set! _timer (System.set_interval TICK_MS on_tick))
    })
