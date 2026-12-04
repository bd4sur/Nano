;@id=plume
;@title=热羽流
;@version=2026-12-04
;; ============================================================================
;; 热羽流（plume）—— 灵机 App：热浮力羽流 / 余烬（Rayleigh–Bénard 的粗糙版）
;;
;; 物理：每颗粒子带一个温度 T（0..1 的无量纲"超温"），受三件事支配：
;;   ① **浮力**：a_y = −(T − T_amb)·g   —— 热的上浮、冷的下沉（这就是羽流的唯一驱动）；
;;   ② **牛顿冷却**：T ← T − (T − T_amb)·k·dt —— 上升过程中被环境卷吸（entrainment）降温，
;;      于是羽流越往上越"散"、越暗，最后变成飘落的余烬；
;;   ③ **剪切 + 卷曲**：环境水平风随高度/时间变化（低频谱），并有一个指向源轴的
;;      弱回复力 —— 两者合起来把羽流搓成蘑菇云的卷边（真实羽流的涡环特征）。
;; 源在屏幕底部中央：粒子烧尽（T→T_amb）或飞出画面就在源头重投，热源持续供料。
;;
;; 观感：温度着色的加色丝 —— 高温黄白、中温橙、低温深红；亮度 ∝ T，
;; 并叠一层逐颗相位不同的闪烁（余烬的"明灭"）。丝长 ∝ 速度（快的地方拉得长）。
;;
;; 可断言量（诊断行）：**浮力通量** flux = mean(T·(−v_y)) 恒为正（羽流确实在上升）、
;; 平均高度 ymean 与平均温度 Tmean 趋于定常（稳态羽流）。
;;
;; 解释器约束（manual.md + doc/AGENTS.md）：算术恒二元；无 list/let/map；
;; 局部量在 lambda 体首部一次声明；cond 子句只容一个表达式；只有 #f 是假；
;; 一元取负写 (- 0.0 x)；热路径不写 define；运行期不造字符串。
;;
;; 诊断行（每 30 拍）：[fx] plume flux=<浮力通量> Tmean=<平均温度> ymean=<平均高度>
;;                        ms=<每拍 ms>
;; ============================================================================

(native Gfx)
(native Math)
(native Diag)
(native System)

(import EX "app/lib/exit.scm")

(define SW (Gfx.width))            ; 320
(define SH (Gfx.height))           ; 240
(define CX (* SW 0.5))
(define TICK_MS 33)
(define NP 560)                    ; 粒子（余烬）数
(define AMB 0.06)                  ; 环境温度（无量纲）
(define KC 1.10)                   ; 冷却系数（1/s）
(define GB 330.0)                  ; 浮力加速度（px/s² 每单位超温）
(define WA 260.0)                  ; 环境剪切加速度（px/s²）
(define DRAG 0.85)                 ; 阻尼（1/s）

;; ---- 状态 ----------------------------------------------------------------
(define T 0.0)
(define LASTMS 0)
(define FRAMES 0)
(define TICKS 0)
(define ACC 0.0)
(define FLUX 0.0)
(define TMEAN 0.0)
(define YMEAN 0.0)
(define PX '())
(define PY '())
(define VX '())
(define VY '())
(define PT '())                    ; 温度

;; ---- 颜色寄存器 ----------------------------------------------------------
(define HR 0.0)
(define HG 0.0)
(define HB 0.0)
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

(define seg
  (lambda (x1 y1 x2 y2 w k)
    (Gfx.draw_line_aa x1 y1 x2 y2 w (* HR k) (* HG k) (* HB k))))

;; ---- 初始化：均匀散布（第一拍就会被源重投成羽流）------------------------
(define build
  (lambda ()
    (define lx (cons 0 '()))
    (define ly (cons 0 '()))
    (define lvx (cons 0 '()))
    (define lvy (cons 0 '()))
    (define lt (cons 0 '()))
    (pop lx) (pop ly) (pop lvx) (pop lvy) (pop lt)
    (define i 0)
    (while (< i NP) {
      (push lx (+ CX (* 60.0 (- (Math.random) 0.5))))
      (push ly (* (Math.random) SH))
      (push lvx 0.0)
      (push lvy (- 0.0 (* 40.0 (Math.random))))
      (push lt (+ AMB (* (- 1.0 AMB) (Math.random))))
      (set! i (+ i 1))
    })
    (set! PX lx) (set! PY ly) (set! VX lvx) (set! VY lvy) (set! PT lt)))

;; ---- 每拍 ----------------------------------------------------------------
(define draw
  (lambda (t dt)
    (define i 0)
    (define x 0.0)
    (define y 0.0)
    (define vx 0.0)
    (define vy 0.0)
    (define tf 0.0)
    (define sp 0.0)
    (define fl 0.0)
    (define tm 0.0)
    (define ym 0.0)
    (define kk 0.0)
    (Gfx.clear)
    (set! fl 0.0)
    (set! tm 0.0)
    (set! ym 0.0)
    (set! i 0)
    (while (< i NP) {
      (set! x (get_item PX i))
      (set! y (get_item PY i))
      (set! vx (get_item VX i))
      (set! vy (get_item VY i))
      (set! tf (get_item PT i))
      ;; ① 牛顿冷却（环境卷吸）
      (set! tf (- tf (* (- tf AMB) (* KC dt))))
      ;; ② 浮力：热上升、冷下沉
      (set! vy (- vy (* (- tf AMB) (* GB dt))))
      ;; ③ 环境剪切（随高度与时间变化的低频谱）+ 指向源轴的弱回复
      (set! vx (+ vx (* (Math.sin (+ (* y 0.021) (* t 0.90))) (* WA dt))))
      (set! vx (- vx (* (- x CX) (* 0.30 dt))))
      ;; ④ 阻尼
      (set! vx (* vx (- 1.0 (* DRAG dt))))
      (set! vy (* vy (- 1.0 (* DRAG dt))))
      (set! x (+ x (* vx dt)))
      (set! y (+ y (* vy dt)))
      ;; ---- 温度着色：黄白 → 橙 → 深红，亮度 ∝ T，叠一层余烬明灭 ---------
      (set! sp (Math.sqrt (+ (* vx vx) (* vy vy))))
      (hsv (- 0.14 (* 0.16 (- 1.0 tf))) 0.86 1.0)
      (set! kk (* (+ 0.30 (* 0.70 tf))
                  (+ 0.78 (* 0.22 (Math.sin (+ (* i 1.7) (* t 9.0)))))))
      (seg x y (+ x (* vx 0.16)) (+ y (* vy 0.16)) 1.5 kk)
      (seg (+ x 0.8) (+ y 0.8) (+ (+ x 0.8) (* vx 0.16)) (+ (+ y 0.8) (* vy 0.16))
           1.0 (* 0.30 kk))
      ;; ---- 诊断累加 ------------------------------------------------------
      (set! fl (+ fl (* tf (- 0.0 vy))))
      (set! tm (+ tm tf))
      (set! ym (+ ym y))
      ;; ---- 烧尽 / 飞出画面 → 在源头重投（热源供料）-----------------------
      (if (< tf 0.10)
          { (set! x (+ CX (* 96.0 (- (Math.random) 0.5))))
            (set! y (- SH 3.0))
            (set! vx (* 26.0 (- (Math.random) 0.5)))
            (set! vy (- 0.0 (+ 30.0 (* 55.0 (Math.random)))))
            (set! tf (+ 0.80 (* 0.20 (Math.random))))
          }
          #f)
      (if (< y 1.0)
          { (set! x (+ CX (* 96.0 (- (Math.random) 0.5))))
            (set! y (- SH 3.0))
            (set! vx (* 26.0 (- (Math.random) 0.5)))
            (set! vy (- 0.0 (+ 30.0 (* 55.0 (Math.random)))))
            (set! tf (+ 0.80 (* 0.20 (Math.random))))
          }
          #f)
      (set_item! PX i x)
      (set_item! PY i y)
      (set_item! VX i vx)
      (set_item! VY i vy)
      (set_item! PT i tf)
      (set! i (+ i 1))
    })
    (set! FLUX (/ fl NP))
    (set! TMEAN (/ tm NP))
    (set! YMEAN (/ ym NP))
    ;; 热源本体：底边中央一条柔光（羽流的"炉口"）
    (Gfx.fill_glow_aa CX (- SH 6.0) 34.0 255.0 170.0 70.0 0.18)))

(define hud
  (lambda ()
    (Gfx.draw_text "热羽流" 6 222 150 255 215)))

;; ---- 每拍 ----------------------------------------------------------------
(define tick
  (lambda ()
    (define now 0)
    (define dt 0.0)
    (define w0 0)
    (set! w0 (Diag.ms))
    (set! now w0)
    (set! dt (/ (- now LASTMS) 1000.0))
    (set! LASTMS now)
    (if (> dt 0.2) (set! dt 0.033) #f)
    (set! T (+ T dt))
    (EX.check)
    (draw T dt)
    (hud)
    (EX.draw_button)
    (Gfx.refresh)
    (set! TICKS (+ TICKS 1))
    (set! ACC (+ ACC (- (Diag.ms) w0)))
    (set! FRAMES (+ FRAMES 1))
    (if (>= FRAMES 30)
        {
          (display "[fx] plume flux=") (display FLUX)
          (display " Tmean=") (display TMEAN)
          (display " ymean=") (display YMEAN)
          (display " ms=") (display (/ ACC 30.0))
          (newline)
          (set! FRAMES 0)
          (set! ACC 0.0)
        }
        #f)))

;; ---- 启动 ----------------------------------------------------------------
(define _timer 0)

(EX.install)
(build)
(set! LASTMS (Diag.ms))
(draw 0.0 0.0)
(hud)
(EX.draw_button)
(Gfx.refresh)
(set! _timer (System.set_interval TICK_MS tick))
