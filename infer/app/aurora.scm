;@id=aurora
;@title=光绘流场
;@version=2026-12-04
;; ============================================================================
;; 光绘流场（aurora）—— 灵机 App：760 颗粒子沿平滑流场漂移，拖出短光丝（320x240 / 30fps）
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
;; 解释器约束（manual.md + doc/AGENTS.md，逐条遵守）：算术**恒二元**（一元取负、
;; 三元加法都会静默污染操作数栈 → 指令执行异常）；无 list/let/map/append；
;; 局部量在 lambda 体首部一次声明、循环里 set!（lambda 体内的 define 每次调用都会
;; 新建闭包环境）；只有 #f 是假；Math.PI 是函数；cond 子句只容一个表达式（多句用 {}）；
;; (cons 0 '()) 的哑元素要 pop；运行期不造字符串（颜色走全局寄存器，数字不上屏）。
;;
;; 诊断行（每 30 拍一条，供端到端脚本断言/测速）：
;;   [fx] fx=flow avg_ms=<每拍实际干活时长> ticks=<拍数>
;; ============================================================================

(native Gfx)
(native Math)
(native Diag)
(native System)

(import EX "app/lib/exit.scm")

(define SW (Gfx.width))            ; 320
(define SH (Gfx.height))           ; 240
(define TICK_MS 33)                ; 30fps 节拍（宿主时间片会自动分帧，长帧不卡死）
(define NP 760)                    ; 粒子数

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
      (push ly (* (Math.random) SH))
      (push ll (Math.floor (+ 120.0 (* (Math.random) 320.0))))
      (set! i (+ i 1))
    })
    (set! PX lx) (set! PY ly) (set! PL ll)))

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
      (set! a (+ (+ (Math.sin (+ (* x 0.013) (* t 0.55)))
                    (Math.cos (+ (* y 0.011) (- 0.0 (* t 0.37)))))
                 (* 0.35 (Math.sin (+ (* i 0.19) (* t 0.15))))))
      (set! nx (+ x (* 5.0 (Math.cos (* a 1.5)))))
      (set! ny (+ y (+ (* 5.0 (Math.sin (* a 1.5))) 0.6)))
      (set! wrap 0)
      (if (< nx 0.0) (set! wrap 1) (if (> nx SW) (set! wrap 1) #f))
      (if (< ny 0.0) (set! wrap 1) (if (> ny SH) (set! wrap 1) #f))
      (if (or (== wrap 1) (< life 1))
          { ;; 重投：换个位置重新开始（不让粒子挤进流场的吸引子）
            (set! nx (* (Math.random) SW))
            (set! ny (* (Math.random) SH))
            (set! life (Math.floor (+ 120.0 (* (Math.random) 320.0))))
          }
          { ;; 正常推进：画一条加色线段（短曝光下的光丝）
            (hsv (+ 0.50 (* 0.30 (Math.sin (+ (* a 0.85) (* t 0.25))))) 0.78 1.0)
            (seg x y nx ny 1.0 0.80)
            (seg (+ x 0.6) (+ y 0.6) (+ nx 0.6) (+ ny 0.6) 1.0 0.30)
          })
      (set_item! PX i nx)
      (set_item! PY i ny)
      (set_item! PL i life)
      (set! i (+ i 1))
    })))

(define hud
  (lambda ()
    (Gfx.draw_text "光绘流场" 6 222 150 255 215)))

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
(build_parts)
(set! LASTMS (Diag.ms))
(draw_flow T)
(hud)
(EX.draw_button)
(Gfx.refresh)
(set! _timer (System.set_interval TICK_MS tick))
