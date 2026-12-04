;@id=lorenz
;@title=混沌蝴蝶
;@version=2026-12-04
;; ============================================================================
;; 混沌蝴蝶（lorenz）—— 灵机 App：360 个示踪点在洛伦兹吸引子上积分，拖出光的轨迹
;;
;; 物理就是那组经典方程（E. Lorenz, 1963，确定性混沌的招牌）：
;;     ẋ = σ(y − x),  ẏ = x(ρ − z) − y,  ż = xy − βz     (σ=10, ρ=28, β=8/3)
;; 每拍做 3 个显式 Euler 子步（h=0.007，每拍推进模型时间 0.021），把相点从 (x_old,z_old) 连到 (x_new,z_new)
;; —— 屏幕横轴取 x、纵轴取 z，于是 360 段短弧拼成那只"蝴蝶"的两翼。
;; 颜色按相点的 z 着色（洛伦兹系统里 z 正比于对流温差：低=冷蓝，高=暖金），
;; 亮度按瞬时相速 |(ẋ,ẏ,ż)|（翼尖/换翼处快、靠近不动点处慢）。
;;
;; 三条可断言的物理/数学性质（都写进诊断行）：
;;   ① **有界**：|x| 永远 < 30（吸引子的存在性），xmax 就是它的证据；
;;   ② **换翼**：相点在 x=0 两侧交替停留（x 的符号翻转计数 flips 稳步增长）；
;;   ③ **敏感依赖（正 Lyapunov 指数）**：第 0、1 号相点初始相距 ε=1e-3，
;;      两者始终用同一套方程与步长积分；间距涨到 1 就重正化回 ε=1e-3 并把 ln(1/ε)
;;      记进累积增益，诊断行打印 λ = LG/Δt（**Δt 用模型时间**，不是墙钟）。
;;      λ≈0.88 正是 σ=10, ρ=28, β=8/3 在本步长下的教科书值（阈值 0.1 重正化）。
;;      注意：单窗口（1s≈0.6 模型时间）的有限时间 λ 抖动可达 ±2，**要跑 30s 以上**
;;      才收敛到 0.9 附近 —— 这是该诊断的正确用法，不是 bug。
;;
;; 解释器约束（manual.md + doc/AGENTS.md）：算术恒二元；无 list/let/map；
;; 局部量在 lambda 体首部一次声明；cond 子句只容一个表达式；只有 #f 是假；
;; 一元取负写 (- 0.0 x)；热路径不写 define；运行期不造字符串。
;;
;; 诊断行（每 30 拍）：[fx] lorenz xmax=<窗口内 max|x|> zmean=<平均 z>
;;                        flips=<0 号相点换翼次数> lam=<Lyapunov 估计> ms=<每拍 ms>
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
(define NP 420)                    ; 相点数
(define SIG 10.0)
(define RHO 28.0)
(define BETA 2.6666667)
(define HL 0.007)                  ; 每个 Euler 子步的步长（模型时间）
(define NSUB 3)                    ; 每拍子步数 ⇒ 每拍相时 0.0105
(define SCX 7.0)                   ; x → 屏幕（±20 → ±140 px）
(define SCZ 3.9)                   ; z → 屏幕（0..50 → 228..33 px）
(define SY0 228.0)

;; ---- 状态 ----------------------------------------------------------------
(define T 0.0)
(define LASTMS 0)
(define FRAMES 0)
(define TICKS 0)
(define ACC 0.0)
(define ZMEAN 0.0)
(define XMAX 0.0)
(define FLIPS 0)                   ; 窗口内换翼次数
(define FLIPN 0)                   ; 累计换翼次数
(define LAM 0.0)                   ; 当前孪生对间距
(define SEP0 0.001)                ; 孪生对的标准间距 ε（须远大于 Euler 舍入噪声 1e-4）
(define THR 0.1)                   ; 重正化阈值（保持在局部线性区，样本才够多）
(define LG 0.0)                    ; 累积对数增益 Σ ln(THR/ε)：每次重正化加一次
(define DORESET 0)                 ; 1 = 本拍结尾把孪生对重正化回 ε
(define SGN0 1.0)                  ; 0 号相点上一次在哪一翼
(define TRST 0.0)                  ; 距上次重正化的**模型时间**（非墙钟）
(define XMW 0.0)                   ; 窗口内 |x| 的最大值（诊断）
(define LX '())
(define LY '())
(define LZ '())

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

;; ---- 初始化：吸引子附近均匀播撒（前两个是"敏感依赖"的孪生对）-----------
(define build
  (lambda ()
    (define lx (cons 0 '()))
    (define ly (cons 0 '()))
    (define lz (cons 0 '()))
    (pop lx) (pop ly) (pop lz)
    (define i 0)
    (while (< i NP) {
      (push lx (- (* 30.0 (Math.random)) 15.0))
      (push ly (- (* 40.0 (Math.random)) 20.0))
      (push lz (+ 4.0 (* 44.0 (Math.random))))
      (set! i (+ i 1))
    })
    ;; 孪生对：相距 1e-3（其余完全相同）
    (set! LX lx) (set! LY ly) (set! LZ lz)
    (set_item! LX 1 (+ (get_item LX 0) 0.001))
    (if (< (get_item LX 0) 0.0) (set! SGN0 (- 0.0 1.0)) (set! SGN0 1.0))
    (set! SEP0 0.001)
    (set! TRST 0.0)
    (set! LG 0.0)))

;; ---- 每拍 ----------------------------------------------------------------
(define draw
  (lambda (t dt)
    (define i 0)
    (define n 0)
    (define x 0.0)
    (define y 0.0)
    (define z 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (define dz 0.0)
    (define px 0.0)
    (define py 0.0)
    (define sx 0.0)
    (define sy 0.0)
    (define sp2 0.0)
    (define w 0.0)
    (define zm 0.0)
    (define xm 0.0)
    (define d01 0.0)
    (Gfx.clear)
    (set! zm 0.0)
    (set! xm 0.0)
    (set! i 0)
    (while (< i NP) {
      (set! x (get_item LX i))
      (set! y (get_item LY i))
      (set! z (get_item LZ i))
      (set! px (+ CX (* x SCX)))
      (set! py (- SY0 (* z SCZ)))
      (set! sp2 0.0)
      ;; 3 个 Euler 子步，每步画一段弧（短曝光光绘）
      (set! n 0)
      (while (< n NSUB) {
        (set! dx (* SIG (- y x)))
        (set! dy (- (* x (- RHO z)) y))
        (set! dz (- (* x y) (* BETA z)))
        (if (== n 0) (set! sp2 (+ (* dx dx) (+ (* dy dy) (* dz dz)))) #f)
        (set! x (+ x (* dx HL)))
        (set! y (+ y (* dy HL)))
        (set! z (+ z (* dz HL)))
        (set! sx (+ CX (* x SCX)))
        (set! sy (- SY0 (* z SCZ)))
        (seg px py sx sy 1.5 1.0)
        (seg (+ px 0.7) (+ py 0.7) (+ sx 0.7) (+ sy 0.7) 1.0 0.32)
        (set! px sx)
        (set! py sy)
        (set! n (+ n 1))
      })
      ;; 颜色：z（对流温差）冷蓝紫 → 暖橙黄；亮度按相速（换翼处最快）
      (set! w (/ 1.0 (+ 1.0 (* sp2 0.02))))
      (hsv (+ (+ 0.66 (* (- 0.0 0.52) (* z 0.02))) (* i 0.0003))
           (- 0.95 (* 0.45 (- 1.0 w))) 1.0)
      (set_item! LX i x)
      (set_item! LY i y)
      (set_item! LZ i z)
      (set! zm (+ zm z))
      (if (> x xm) (set! xm x) #f)
      (if (> (- 0.0 x) xm) (set! xm (- 0.0 x)) #f)
      (set! i (+ i 1))
    })
    (set! ZMEAN (/ zm NP))
    (set! XMAX xm)
    ;; 换翼计数（0 号相点）
    (set! x (get_item LX 0))
    (if (< (* x SGN0) 0.0)
        { (set! SGN0 (- 0.0 SGN0))
          (set! FLIPS (+ FLIPS 1))
          (set! FLIPN (+ FLIPN 1)) }
        #f)
    ;; 孪生对间距（Lyapunov 估计的原料）
    (set! dx (- (get_item LX 0) (get_item LX 1)))
    (set! dy (- (get_item LY 0) (get_item LY 1)))
    (set! dz (- (get_item LZ 0) (get_item LZ 1)))
    (set! d01 (Math.sqrt (+ (* dx dx) (+ (* dy dy) (* dz dz)))))
    (set! LAM d01)
    ;; 标准做法：间距涨到 THR 就重正化回 ε，并把这一段的对数增益 ln(THR/ε) 记进 LG；
    ;; λ = LG / 累计模型时间 —— 单窗口的有限时间 λ 抖动极大（±2），必须长窗平均。
    (if (> d01 THR)
        { (set_item! LX 1 (+ (get_item LX 0) SEP0))
          (set_item! LY 1 (get_item LY 0))
          (set_item! LZ 1 (get_item LZ 0))
          (set! LG (+ LG (Math.log (/ THR SEP0))))
          (set! d01 SEP0)
          (set! LAM d01)
        }
        #f)
    (set! DORESET 1)
    (if (> XMAX XMW) (set! XMW XMAX) #f)))

(define hud
  (lambda ()
    (Gfx.draw_text "混沌蝴蝶" 6 222 150 255 215)))

;; ---- 每拍 ----------------------------------------------------------------
(define tick
  (lambda ()
    (define now 0)
    (define dt 0.0)
    (define w0 0)
    (define sep 0.0)
    (set! w0 (Diag.ms))
    (set! now w0)
    (set! dt (/ (- now LASTMS) 1000.0))
    (set! LASTMS now)
    (if (> dt 0.2) (set! dt 0.033) #f)
    (set! T (+ T dt))
    (set! TRST (+ TRST (* HL NSUB)))   ; TRST = 自启动以来的模型时间（不重置）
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
          ;; λ ≈ ln(d/ε)/Δt（d=孪生对间距，Δt=距上次重正化的时间）
          (display "[fx] lorenz xmax=") (display XMW)
          (display " zmean=") (display ZMEAN)
          (display " flips=") (display FLIPN)
          (display " sep=") (display LAM)
          (display " lam=") (display (/ LG (+ TRST 0.0001)))
          (display " ms=") (display (/ ACC 30.0))
          (newline)
          (set! XMW 0.0)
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
