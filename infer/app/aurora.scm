;@id=aurora
;@title=光绘流场
;@version=2026-12-17
;; ============================================================================
;; 光绘流场（aurora）—— 灵机 App：760 颗粒子沿平滑流场漂移，拖出短光丝（30fps）
;;
;; 技法：**加色抗锯齿线**（Gfx.draw_line_aa 的 mode=3）＝"自发光"——黑底上叠线越多越亮，
;; 天然得到光丝的观感，不需要任何后期处理。
;;
;; 流场：每颗粒子所在位置的**角**由两个低频正弦叠加（近似 curl noise 的走向）给出，
;; 外加一条随粒子序号 i 的相位错开（避免全体同向流动），再取 1.5 倍角走一步定长位移：
;;     a  = sin(x·0.013 + t·0.55) + cos(y·0.011 − t·0.37) + 0.35·sin(i·0.19 + t·0.15)
;;     nx = x + 5·cos(1.5a)
;;     ny = y + 5·sin(1.5a) + 0.6      ; +0.6 微小的向下偏置，画面重心略沉
;; 于是同一片场里粒子速度方向连续变化，画出**流线**而不是散点。
;;
;; 寿命：每颗粒子有 120~440 拍的寿命，寿命尽或飞出画面即**重投**到随机位置
;; （不让粒子被流场的吸引子吸成一团）。每拍只画**一步**短线段，
;; 配合 Gfx.clear 就是"短曝光光绘"：只在当前位置留下一小截丝。
;;
;; 颜色：色相随 (a, t) 在青→绿→紫之间缓慢游走，饱和度固定 0.78（不灰不荧光），
;; 每条丝再加一条 0.6px 偏移、强度 0.30 的副线 ⇒ 边缘软过渡（比单线细一圈，不发毛）。
;;
;; 严格按解释器约束书写（manual.md + doc/AGENTS.md）：算术**恒二元**（一元取负、
;; 三元加法都会静默污染操作数栈 → 指令执行异常）；无 list/let/map/append；
;; 局部量在 lambda 体首部一次声明、循环里 set!（lambda 体内的 define 每次调用都会
;; 新建闭包环境）；只有 #f 是假；Math.PI 是函数；cond 子句只容一个表达式（多句用 {}）；
;; (cons 0 '()) 的哑元素要 pop；运行期不造字符串（颜色走全局寄存器，数字不上屏）。
;;
;; **任意分辨率 / 任意字号**（2026-12-17 改造）：以 320x240 + 中号 12px / 行高 15 的
;; 原始版面为设计基准，由「现测画布尺寸 + 宿主语义字号」在 layout_init 现算全部屏幕
;; 几何：
;;   · 顶栏（右上角「退出」按钮）与底栏（左下角「光绘流场」标题）高度仍按
;;     round(1.6 × 中号行高) 计算（下限：容下墨高与「退出」按钮），但**不画空白栏底**：
;;     流场铺满整屏，文字按墨迹盒、按钮按矩形叠加在画面上下对应的布局区域内并垂直居中
;;     （右上角按钮经 (EX.set_bar_h 栏高) 与顶栏中线对齐）；
;;   · 流场粒子覆盖整屏（0..W × 0..H）；按画布比例 SC=min(W/320,H/240) 缩放
;;     步长/偏置/伴线偏移与空间频率（320x240 时与原参数逐值相同），寿命/时间项不变；
;;   · 字号只取宿主语义**中号**（(Gfx.font_role_px 1)），文字用 (Gfx.draw_text_px)
;;     显式字号，宽度用 (Gfx.text_width_px) 实测；极端字号下逐 px 收小有效 PM
;;     （下限 8），保证标题与流场都放得下。
;; 只涉及 Nano-WASM-GUI 目标（infer/build_wasm_gui.sh 产物），与 infer/web/ 无关。
;;
;; 诊断行（每次 layout_init 一条，供端到端脚本核对几何）：
;;   [aurora] layout screen=WxH sc= k= pmw= pm= lh= ih= bar= top= bot= boty=
;;            play=y0,y1,h ex=x,y,w,h hud=x,ty,tw,ih flow=step,bias,coff,fx,fy np=
;; 性能诊断（每 30 拍一条，供测速）：
;;   [fx] fx=flow avg_ms=<每拍实际干活时长> ticks=<拍数>
;; ============================================================================

(native Gfx)
(native Math)
(native Diag)
(native System)

(import EX "app/lib/exit.scm")

;; ---- 画布 / 设计基准（320x240 + 中号 12px / 行高 15）-----------------------
(define DW 320.0)
(define DH 240.0)
(define TICK_MS 33)                ; 30fps 节拍（宿主时间片会自动分帧，长帧不卡死）
(define NP 760)                    ; 粒子数（与基准一致；大屏不再乘面积，保 30fps 预算）

(define SW 320)                    ; 屏宽（layout_init 现测）
(define SH 240)                    ; 屏高
(define SX 1.0)                    ; SW / 320
(define SY 1.0)                    ; SH / 240
(define SC 1.0)                    ; min(SX, SY)：流场视觉比例
(define KS 1.0)                    ; PM / 12（字号比例）
(define K 1.0)                     ; max(SC, KS) 上限 SY：边距/厚度比例
(define PMW 12)                    ; 宿主语义中号字号（诊断用）
(define PM 12)                     ; 有效中号字号（极端字号下逐 px 收小，下限 8）
(define LH 15)                     ; 中号行高（现问宿主）
(define IH 11)                     ; 中号墨高（「中」基线上高 + 下深）

;; ---- 两栏 / 版面（初值 = 320x240 基准；layout_init 现算）--------------------
;; 栏高只作为叠加内容的纵向布局锚点（不绘制空白底色条）；流场铺满整屏。
(define BAR_H 24)                  ; 顶栏 / 底栏布局高 = round(1.6 × LH)
(define TOP_H 24)                  ; 顶栏布局高
(define BOT_H 24)                  ; 底栏布局高
(define BOT_Y 216)                 ; 底栏布局上沿（贴屏底）
(define PLAY_Y0 0)                 ; 有效内容区上沿 = 屏幕顶
(define PLAY_Y1 240)               ; 有效内容区下沿 = 屏幕底
(define PLAY_H 240)                ; 有效内容区高度 = 整屏
(define HUD_X 6)                   ; 底栏标题左缘
(define HUD_TY 219)                ; 底栏标题墨迹顶（按墨迹盒垂直居中）
(define HUD_TW 48)                 ; 标题实测像素宽（诊断用）

;; ---- 流场几何（基准 320x240 下 = 原值；按 SC 等比缩放）---------------------
(define FLOW_STEP 5.0)             ; 每拍位移长度（基准 5.0）
(define FLOW_BIAS 0.6)             ; 向下偏置（基准 0.6）
(define FLOW_COFF 0.6)             ; 伴线偏移（基准 0.6）
(define FLOW_FX 0.013)             ; x 空间频率（基准 0.013；屏幕坐标下除以 SC）
(define FLOW_FY 0.011)             ; y 空间频率（基准 0.011；屏幕坐标下除以 SC）

;; ---- 版面小工具 -----------------------------------------------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))

;; 设计 px → 屏幕 px（边距/厚度用；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))

;; 字模度量（layout_init 现测，不写死 15/11）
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

;; ---- 状态 ----------------------------------------------------------------
(define T 0.0)                     ; 累计秒
(define FRAMES 0)
(define ACC 0.0)                   ; 每拍毫秒累加
(define LASTMS 0)
(define TICKS 0)                   ; 总拍数（诊断用）

;; ---- 颜色寄存器（避免每次分配三元列表）-----------------------------------
(define HR 0.0)
(define HG 0.0)
(define HB 0.0)

;; (hsv h s v)：h 为色相环（任意实数，自动取模），写 HR/HG/HB（0..255 浮点）。
;; **不在体内写 define**：热路径函数每帧被调上千次，define 会每次新建闭包环境。
(define _h6 0.0)
(define _hi 0.0)
(define _hf 0.0)
(define _p 0.0)
(define _q 0.0)
(define _w 0.0)

(define hsv
  (lambda (h s v)
    (set! _h6 (* (mod (+ h 64.0) 1.0) 6.0))
    (set! _hi (Math.floor _h6))
    (set! _hf (- _h6 _hi))
    (set! _p (* v (- 1.0 s)))
    (set! _q (* v (- 1.0 (* s _hf))))
    (set! _w (* v (- 1.0 (* s (- 1.0 _hf)))))
    (cond ((< _hi 1.0) { (set! HR (* v 255.0)) (set! HG (* _w 255.0)) (set! HB (* _p 255.0)) })
          ((< _hi 2.0) { (set! HR (* _q 255.0)) (set! HG (* v 255.0)) (set! HB (* _p 255.0)) })
          ((< _hi 3.0) { (set! HR (* _p 255.0)) (set! HG (* v 255.0)) (set! HB (* _w 255.0)) })
          ((< _hi 4.0) { (set! HR (* _p 255.0)) (set! HG (* _q 255.0)) (set! HB (* v 255.0)) })
          ((< _hi 5.0) { (set! HR (* _w 255.0)) (set! HG (* _p 255.0)) (set! HB (* v 255.0)) })
          (else       { (set! HR (* v 255.0)) (set! HG (* _p 255.0)) (set! HB (* _q 255.0)) }))))

;; ---- 加色抗锯齿线：k 直接缩放颜色 = 光的强度（加法混合，重叠处自然饱和）---
(define seg
  (lambda (x1 y1 x2 y2 w k)
    ;; 颜色直接给浮点：Gfx 的整型参数在 C 侧按 (int) 截断（正值即 floor），
    ;; 而 k ≤ 1 保证颜色 ≤ 255，不会回绕 —— 于是每条线省掉 3 次 Math.floor 调用。
    (Gfx.draw_line_aa x1 y1 x2 y2 w (* HR k) (* HG k) (* HB k))))

;; ---- 粒子状态 ------------------------------------------------------------
(define PX '())
(define PY '())
(define PL '())   ; 寿命（拍）

(define build_parts
  (lambda ()
    (define lx (cons 0 '()))
    (define ly (cons 0 '()))
    (define ll (cons 0 '()))
    (pop lx) (pop ly) (pop ll)
    (define i 0)
    (while (< i NP) {
      (push lx (* (Math.random) SW))
      (push ly (+ PLAY_Y0 (* (Math.random) PLAY_H)))
      (push ll (Math.floor (+ 120.0 (* (Math.random) 320.0))))
      (set! i (+ i 1))
    })
    (set! PX lx) (set! PY ly) (set! PL ll)))

;; ---- 版面现算（启动一次；从后台/设置页返回时经 EX.on_resume 再算一次）------
(define layout_calc
  (lambda ()
    {
      (define ok 1)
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
      ;; 有效内容（流场）铺满整屏；栏高仅用于文字/按钮的纵向锚点
      (set! PLAY_Y0 0)
      (set! PLAY_Y1 SH)
      (set! PLAY_H SH)

      ;; 底部标题（原 HUD 左下角）：水平左缘按 K，垂直按墨迹盒在底部布局区内居中
      (set! HUD_X (u 6))
      (set! HUD_TY (+ BOT_Y (vcen 0 BOT_H)))
      (set! HUD_TW (max2 1 (rnd (Gfx.text_width_px PM "光绘流场"))))

      ;; 流场几何按画布比例 SC 缩放（320x240 下与原值逐值相同）
      (set! FLOW_STEP (* 5.0 SC))
      (set! FLOW_BIAS (* 0.6 SC))
      (set! FLOW_COFF (* 0.6 SC))
      (set! FLOW_FX (/ 0.013 SC))
      (set! FLOW_FY (/ 0.011 SC))

      ;; 放得下吗？放不下就逐 px 收小有效字号（下限 8）
      (if (> (+ HUD_X HUD_TW) (- SW HUD_X)) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) SW) (set! ok 0) #f)
      ok
    }))

(define diag_layout
  (lambda () {
    (display "[aurora] layout screen=") (display SW) (display "x") (display SH)
    (display " sc=") (display (Math.to_fixed SC 3))
    (display " k=") (display (Math.to_fixed K 3))
    (display " pmw=") (display PMW) (display " pm=") (display PM)
    (display " lh=") (display LH) (display " ih=") (display IH)
    (display " bar=") (display BAR_H)
    (display " top=") (display TOP_H) (display " bot=") (display BOT_H)
    (display " boty=") (display BOT_Y)
    (display " play=") (display PLAY_Y0) (display ",") (display PLAY_Y1)
    (display ",") (display PLAY_H)
    (display " ex=") (display (rnd (EX.bx))) (display ",")
    (display (rnd EX.btn_y)) (display ",")
    (display (rnd EX.btn_w)) (display ",") (display (rnd EX.btn_h))
    (display " hud=") (display HUD_X) (display ",") (display HUD_TY)
    (display ",") (display HUD_TW) (display ",") (display IH)
    (display " flow=") (display (Math.to_fixed FLOW_STEP 3)) (display ",")
    (display (Math.to_fixed FLOW_BIAS 3)) (display ",")
    (display (Math.to_fixed FLOW_COFF 3)) (display ",")
    (display (Math.to_fixed FLOW_FX 5)) (display ",")
    (display (Math.to_fixed FLOW_FY 5))
    (display " np=") (display NP)
    (newline)
    #t
  }))

(define layout_init
  (lambda ()
    {
      (define done 0)
      (set! SW (max2 1 (rnd (Gfx.width))))
      (set! SH (max2 1 (rnd (Gfx.height))))
      (set! SX (/ (+ 0.0 SW) DW))
      (set! SY (/ (+ 0.0 SH) DH))
      (set! SC (max2 0.01 (min2 SX SY)))
      (set! PMW (clampv (rnd (Gfx.font_role_px 1)) 8 48))
      (set! PM PMW)
      ;; 先让 exit.scm 按当前字号重算按钮几何（拿 btn_h 作为栏高下限）
      (EX.set_bar_h 0)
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
      (diag_layout)
      #t
    }))

(define relayout
  (lambda ()
    {
      (layout_init)
      #t
    }))

(define draw_flow
  (lambda (t)
    (define i 0)
    (define x 0.0)
    (define y 0.0)
    (define a 0.0)
    (define nx 0.0)
    (define ny 0.0)
    (define life 0)
    (define wrap 0)
    (Gfx.clear)
    (set! i 0)
    (while (< i NP) {
      (set! x (get_item PX i))
      (set! y (get_item PY i))
      (set! life (- (get_item PL i) 1))
      ;; 流场角：两个低频正弦叠加（近似 curl noise 的走向），外加随 i 的相位错开
      (set! a (+ (+ (Math.sin (+ (* x FLOW_FX) (* t 0.55)))
                    (Math.cos (+ (* y FLOW_FY) (- 0.0 (* t 0.37)))))
                 (* 0.35 (Math.sin (+ (* i 0.19) (* t 0.15))))))
      (set! nx (+ x (* FLOW_STEP (Math.cos (* a 1.5)))))
      (set! ny (+ y (+ (* FLOW_STEP (Math.sin (* a 1.5))) FLOW_BIAS)))
      (set! wrap 0)
      (if (< nx 0.0) (set! wrap 1) (if (> nx SW) (set! wrap 1) #f))
      (if (< ny PLAY_Y0) (set! wrap 1) (if (> ny PLAY_Y1) (set! wrap 1) #f))
      (if (or (== wrap 1) (< life 1))
          { ;; 重投：换个位置重新开始（不让粒子挤进流场的吸引子）
            (set! nx (* (Math.random) SW))
            (set! ny (+ PLAY_Y0 (* (Math.random) PLAY_H)))
            (set! life (Math.floor (+ 120.0 (* (Math.random) 320.0))))
          }
          { ;; 正常推进：画一条加色线段（短曝光下的光丝）
            (hsv (+ 0.50 (* 0.30 (Math.sin (+ (* a 0.85) (* t 0.25))))) 0.78 1.0)
            (seg x y nx ny 1.0 0.80)
            (seg (+ x FLOW_COFF) (+ y FLOW_COFF)
                 (+ nx FLOW_COFF) (+ ny FLOW_COFF) 1.0 0.30)
          })
      (set_item! PX i nx)
      (set_item! PY i ny)
      (set_item! PL i life)
      (set! i (+ i 1))
    })))

(define hud
  (lambda ()
    (Gfx.draw_text_px PM "光绘流场" HUD_X HUD_TY 150 255 215)))

;; ---- 每拍 ----------------------------------------------------------------
(define tick
  (lambda ()
    (define now 0)
    (define dt 0.0)
    (define w0 0)
    (set! w0 (Diag.ms))
    (set! now w0)
    (set! dt (- now LASTMS))
    (set! LASTMS now)
    (if (> dt 200.0) (set! dt 33.0) #f)
    (set! T (+ T (/ dt 1000.0)))
    (EX.check)
    (draw_flow T)
    (hud)
    (EX.draw_button)
    (Gfx.refresh)
    (set! TICKS (+ TICKS 1))
    ;; 计时口径：**本拍实际干活的时间**（进入 tick 到推屏结束），不含定时器等待
    (set! ACC (+ ACC (- (Diag.ms) w0)))
    (set! FRAMES (+ FRAMES 1))
    (if (>= FRAMES 30)
        {
          (display "[fx] fx=flow avg_ms=") (display (/ ACC 30.0))
          (display " ticks=") (display TICKS)
          (newline)
          (set! FRAMES 0)
          (set! ACC 0.0)
        }
        #f)))

;; ---- 启动 ----------------------------------------------------------------
(define _timer 0)

(EX.install)
(EX.on_resume relayout)
(layout_init)
(build_parts)
(set! LASTMS (Diag.ms))
(draw_flow T)
(hud)
(EX.draw_button)
(Gfx.refresh)
(set! _timer (System.set_interval TICK_MS tick))
