;; ============================================================================
;; syrinx.scm —— 「百鸟园」合成内核：**Mindlin–Laje 鸣管模型的忠实复现**
;;
;; 算法出处：https://github.com/emwstudio/esp32-perch（`src/syrinx.cpp`，ESP32 版；
;; 上游是 sha5b/M5Stack-Lyrebird 的 AudioWorklet 合成器）。本文件按它**逐函数、逐常量**
;; 复现，没有替换成别的合成法：
;;
;;   syrinxNote()         → SYN.note            （音节起音：轮廓/包络/AM/颤音/γ/双声门）
;;   syrinxRender()       → SYN.render_chunk    （控制率 32 采样 + 逐采样 + 末尾 tanh 软限幅）
;;   stepOsc()            → render_block 内的振荡器段（ODE + 半隐式欧拉 + 逐侧 180Hz 高通）
;;   betaForF0()          → SYN.beta_for        （压力×f0 双线性表反解 β）
;;   ampPP()              → SYN.amp_for         （压力×β 双线性表 → 峰峰振幅，响度归一）
;;   Biquad::setBandpass  → render_block 内的 RBJ 系数（声道 4 条：主/失谐 × 基波/2f0）
;;   Biquad::process      → render_block 内的直接 II 型转置实现（与参考同款）
;;   contourLogAt()       → SYN.contour_log
;;   gammaForContour()    → SYN.gamma_for_contour
;;   oversampleForGamma() → render_block 内的子步数
;;   标定表               → app/lib/syrinx_tables.scm（本仓自测，见 tools/gen_syrinx_tables.py）
;;
;; 与参考实现的一处**数值形式差异**（方程不变，必须记下来）：
;;   参考实现用 float32 直接积分 dx/dt、dy/dt，其中 γ² ≈ 5.76e8，各项相差 8~9 个数量级；
;;   而本项目的灵机解释器在 wasm32 上只有约 **6 位有效数字**（manual §6.2.1 写的是 IEEE-754
;;   双精度，但宿主的 am_float_t 是 float32、且尾数要让出 5 个类型位：实测
;;   `(+ 0.1 0.2) = 0.299999`、`(- (+ 1e9 1) 1e9) = 0`、`12345.6789 → 12345.7`）。
;;   照搬会在每个采样点丢掉三位数字。所以积分改在**无量纲时间**里做：u = y/γ、τ = γt，
;;
;;       dx/dτ = u
;;       du/dτ = -α - βx - x³ - x²u + x² - xu        （与原式逐项一一对应）
;;
;;   所有量变为 O(1)，γ 从积分里彻底消失（只在 φ→f0 与声源归一化各出现一次）。
;;   子步长仍是参考实现的取法：sub = clamp(round(γ/(sr·DTAU)), 16, 64)、dτ = γ/(sr·sub)，
;;   其中 DTAU = 0.05 就是参考实现的 γ·dt（它取 0.06，同一量级；标定表按 0.05 实测）。
;;
;; 接口
;;   (SYN.plan syllables songs mode pitch_pct tempo_pct song_idx) : Plan
;;        syllables：音节参数表（12 元：见 app/lib/bird_data.scm 的格式说明）
;;        songs：曲目表 ((音节下标...) (间隔秒...))
;;   (SYN.render_chunk plan pos count) : (样本表 峰值) | (#null 0)    int16 值
;;   (SYN.snapshot plan pos) : 声部快照，每项 (个体号 基频 包络0..1)（星图用）
;;   (SYN.trace plan)        : 每音节 (起点采样 时长采样 中位音高 个体号)
;;   (SYN.total plan) / (SYN.rate plan) / (SYN.events plan)
;;   (SYN.voices plan)       : 声部池上限（=8，参考实现的 SYRINX_MAX_VOICES）
;;
;; 解释器约束（manual.md）：算术/比较恒二参数；没有一元取负 → (- 0 x)；没有 let/list/map；
;;   define 只写在模块顶层或 lambda 体顶部；0 是真值（布尔用 #t/#f）；空表用 (cdr '(0)) 现造；
;;   cons 是"往列表头加元素"（第二参数必须是列表）。
;; ============================================================================

(native Math)
(native String)

(import TB "app/lib/syrinx_tables.scm")

;; ---- 采样与速率 ----
(define SR 22050)
(define CTRL 32)
(define CTRL_MASK 31)
(define DTAU 0.05)
(define TWO_PI 6.283185307179586)
(define MAX_VOICES 8)

;; ---- 物理/标定常量（逐个取自 syrinx.cpp）----
(define GAMMA_REF 24000.0)
(define PHI_AT_BETA_ONE 0.17061)
(define DETUNE_TWO 1.0040348)
(define LOG_DETUNE_TWO 0.0040267)
(define DEFAULT_ATTACK 0.008)
(define RELEASE_S 0.006)
(define DECAY_TAU_DIVISOR 2.5)
(define HOLD_FRACTION 0.75)
(define SOURCE_GAIN 0.35)
(define ODE_X0 1.0e-4)
(define MIX_DRIVE 1.28)
(define MIX_TRIM 0.95)
(define PRESSURE_STEP_INV 20.0)
(define BETA_ROWS 29)
(define BETA_N 206)
(define F0_N 192)
(define F0_BASE 906.4768)
(define F0_RATIO 1.0150616)
(define GAMMA_MIN 1200.0)
(define GAMMA_MAX 150000.0)
(define MAX_CONTOUR 8)
(define TAIL_S 0.02)         ; 包络之后的余音尾巴（参考实现用 dur+0.02 作 durSamples）
(define SONG_TAIL_S 0.10)
(define GAP_TAIL_S 0.12)
(define SONG_REPEAT 2)      ; 每只鸟在同一份计划里唱几遍
(define REST_S 1.2)         ; 两遍之间的停顿（参考实现里鸟与鸟之间约 1~2 秒）

(define TIMBRE_GAIN (cons 1.0 (cons 1.25 (cons 1.75 (cdr '(0))))))
(define TIMBRE_Q (cons 9.0 (cons 5.0 (cons 3.0 (cdr '(0))))))

(define SRC_HP_COEFF (Math.exp (/ (- 0 (* TWO_PI 180.0)) SR)))
(define LP_COEFF (- 1.0 (Math.exp (/ (- 0 (* TWO_PI 12000.0)) SR))))
(define F0_LOG_BASE (Math.log F0_BASE))
(define F0_INV_LOG_R (/ 1.0 (Math.log F0_RATIO)))

;; ---- 小工具 ----
(define min2f (lambda (a b) (if (< a b) a b)))
(define max2f (lambda (a b) (if (> a b) a b)))
(define clampf (lambda (v lo hi) (max2f lo (min2f hi v))))
(define wrapn (lambda (i n) (mod (+ (mod i n) n) n)))

;; tanh 到 ~1e-5（参考实现的 7/6 阶 Padé，外侧饱和）
(define fast_tanh
  (lambda (x)
    (define x2 0.0)
    (define num 0.0)
    (define den 0.0)
    (if (< x -3.0) -1.0
        (if (> x 3.0) 1.0
            {
              (set! x2 (* x x))
              (set! num (* x (+ 135135.0 (* x2 (+ 17325.0 (* x2 (+ 378.0 x2)))))))
              (set! den (+ 135135.0 (* x2 (+ 62370.0 (* x2 (+ 3150.0 (* 28.0 x2)))))))
              (/ num den)
            }))))

;; ============================================================================
;; 标定表查询（两个都对应参考实现的同名函数）
;; ============================================================================

;; 压力行 + 行内比例：(行 比例)
(define pressure_row
  (lambda (pressure)
    (define p (* pressure PRESSURE_STEP_INV))
    (define pi (Math.floor p))
    (if (< pi 0) (set! pi 0) (if (> pi (- BETA_ROWS 2)) (set! pi (- BETA_ROWS 2)) #f))
    (cons pi (cons (clampf (- p pi) 0.0 1.0) (cdr '(0))))))

;; betaForF0：由 (目标 f0, logF0, 压力, gammaK, logGammaK) 反解 β。
;;   f0 网格是几何级数，所以列号 = 一次乘法（参考实现同）；表里 0 = 不可达哨兵，
;;   此时回退到解析式 β=(f0/(PHI_AT_BETA_ONE·γ))²（参考实现同）。
(define beta_for
  (lambda (target_f0 log_f0 pressure gamma_k log_gamma_k)
    (define row (cdr '(0)))
    (define pi 0)
    (define pf 0.0)
    (define f0 0.0)
    (define lo 0)
    (define ffrac 0.0)
    (define base 0)
    (define a 0.0)
    (define b 0.0)
    (define beta 0.0)
    (define span 0.0)
    (set! f0 (* target_f0 gamma_k))
    (set! row (pressure_row pressure))
    (set! pi (get_item row 0))
    (set! pf (get_item row 1))
    (set! f0 (clampf f0 (get_item F0_GRID 0) (get_item F0_GRID (- F0_N 1))))
    (set! lo (Math.floor (* (+ (+ log_f0 log_gamma_k) (- 0 F0_LOG_BASE)) F0_INV_LOG_R)))
    (if (< lo 0) (set! lo 0) (if (> lo (- F0_N 2)) (set! lo (- F0_N 2)) #f))
    ;; 网格是"几何到 2.5e-6"而非精确几何：把列号拨到真正所在的那格
    (if (and (< lo (- F0_N 2)) (<= (get_item F0_GRID (+ lo 1)) f0))
        (set! lo (+ lo 1))
        (if (and (> lo 0) (> (get_item F0_GRID lo) f0)) (set! lo (- lo 1)) #f))
    (set! span (- (get_item F0_GRID (+ lo 1)) (get_item F0_GRID lo)))
    (if (<= span 0.0) (set! span 1.0) #f)
    (set! ffrac (/ (- f0 (get_item F0_GRID lo)) span))
    (set! base (* pi F0_N))
    (set! a (+ (get_item TB.SYRINX_INV_BETA (+ base lo))
               (* (- (get_item TB.SYRINX_INV_BETA (+ base (+ lo 1)))
                     (get_item TB.SYRINX_INV_BETA (+ base lo))) ffrac)))
    (set! b (+ (get_item TB.SYRINX_INV_BETA (+ (+ base F0_N) lo))
               (* (- (get_item TB.SYRINX_INV_BETA (+ (+ base F0_N) (+ lo 1)))
                     (get_item TB.SYRINX_INV_BETA (+ (+ base F0_N) lo))) ffrac)))
    (set! beta (+ a (* (- b a) pf)))
    (if (<= beta 0.0)
        {
          (set! beta (/ f0 (* PHI_AT_BETA_ONE GAMMA_REF)))
          (set! beta (* beta beta))
        }
        #f)
    (clampf beta 0.12 16.0)))

;; ampPP：由 (α, β, 压力) 查峰峰振幅；β 网格三段均匀 → 下标是算术（参考实现同）
(define amp_for
  (lambda (alpha beta pressure)
    (define row (cdr '(0)))
    (define pi 0)
    (define pf 0.0)
    (define bi 0)
    (define bspan 0.0)
    (define bf 0.0)
    (define base 0)
    (define a 0.0)
    (define b 0.0)
    (define amp 0.0)
    (if (< beta 1.0) (set! bi (Math.floor (* (- beta 0.15) 100.0)))
        (if (< beta 4.0) (set! bi (+ 85 (Math.floor (* (- beta 1.0) 20.0))))
            (set! bi (+ 145 (Math.floor (* (- beta 4.0) 5.0))))))
    (if (< bi 0) (set! bi 0) (if (> bi (- BETA_N 2)) (set! bi (- BETA_N 2)) #f))
    (set! row (pressure_row pressure))
    (set! pi (get_item row 0))
    (set! pf (get_item row 1))
    (set! bspan (- (get_item BETA_GRID (+ bi 1)) (get_item BETA_GRID bi)))
    (if (<= bspan 0.0) (set! bspan 1.0) #f)
    (set! bf (clampf (/ (- beta (get_item BETA_GRID bi)) bspan) 0.0 1.0))
    (set! base (* pi BETA_N))
    (set! a (+ (get_item TB.SYRINX_AMP_PP (+ base bi))
               (* (- (get_item TB.SYRINX_AMP_PP (+ base (+ bi 1)))
                     (get_item TB.SYRINX_AMP_PP (+ base bi))) bf)))
    (set! b (+ (get_item TB.SYRINX_AMP_PP (+ (+ base BETA_N) bi))
               (* (- (get_item TB.SYRINX_AMP_PP (+ (+ base BETA_N) (+ bi 1)))
                     (get_item TB.SYRINX_AMP_PP (+ (+ base BETA_N) bi))) bf)))
    (set! amp (+ a (* (- b a) pf)))
    ;; 非振荡区（表里 amp≈0）会除出噪声 → 参考实现的解析兜底式
    (if (> amp 0.05) amp (+ 0.5 (+ (* 3.4 alpha) (* 0.62 beta))))))

;; gamma 网格（192 列；运行时算一次）
(define build_f0grid
  (lambda ()
    (define i 0)
    (define l (cdr '(0)))
    (define v F0_BASE)
    (while (< i F0_N) { (push l v) (set! v (* v F0_RATIO)) (set! i (+ i 1)) })
    l))
(define build_betagrid
  (lambda ()
    (define i 0)
    (define l (cdr '(0)))
    (while (< i 86) { (push l (+ 0.15 (* 0.01 i))) (set! i (+ i 1)) })
    (while (< i 146) { (push l (+ 1.0 (* 0.05 (- i 85)))) (set! i (+ i 1)) })
    (while (< i BETA_N) { (push l (+ 4.0 (* 0.2 (- i 145)))) (set! i (+ i 1)) })
    l))
(define F0_GRID (build_f0grid))
(define BETA_GRID (build_betagrid))

;; ============================================================================
;; 参数表 P / 状态表 S 的字段下标
;; ============================================================================

;; P（起音时一次算好，之后只读）
(define P_DUR 0)          ; 音节时长（秒）
(define P_LEVEL 1)        ; 气流强度 0~1
(define P_TIMBRE 2)       ; 0/1/2
(define P_HOLD 3)         ; 1=保持后衰减
(define P_TWO 4)          ; 1=双声门（失谐第二侧）
(define P_ATTACK 5)
(define P_HARMONIC 6)
(define P_AMDEPTH 7)
(define P_HASAM 8)
(define P_AMOMEGA 9)
(define P_AMROTC 10)
(define P_AMROTS 11)
(define P_VIBDEPTH 12)
(define P_HASVIB 13)
(define P_VIBROTC 14)
(define P_VIBROTS 15)
(define P_START 16)       ; 起始采样
(define P_ENVN 17)        ; 包络采样数
(define P_DURS 18)        ; 总采样数（含余音尾巴）
(define P_GAMMA 19)
(define P_GAMMAK 20)
(define P_LOGGAMMAK 21)
(define P_SUB 22)         ; 子步数
(define P_DT 23)          ; 无量纲步长（= γ/(sr·sub)）
(define P_ENVATKS 24)
(define P_ENVATKN 25)
(define P_ENVKNEES 26)
(define P_ENVKNEEN 27)
(define P_ENVHOLD 28)
(define P_ENVINVTAU 29)
(define P_ENVDECMUL 30)
(define P_ENVRELSTART 31)
(define P_ENVRELN 32)
(define P_ENVRELINC 33)
(define P_QT 34)
(define P_TGAIN 35)
(define P_GAIN 36)
(define P_TAG 37)
(define P_NC 38)          ; 轮廓点数
(define P_CONT 39)        ; 轮廓 (t0 loghz0 t1 loghz1 ...)
(define P_MED 40)         ; 轮廓中位音高（界面/星图用）

;; S（逐采样状态，跨块延续）
(define S_POS 0)
(define S_X0 1)
(define S_U0 2)
(define S_X1 3)
(define S_U1 4)
(define S_T0X1 5)  (define S_T0X2 6)  (define S_T0Y1 7)  (define S_T0Y2 8)
(define S_H0X1 9)  (define S_H0X2 10) (define S_H0Y1 11) (define S_H0Y2 12)
(define S_T1X1 13) (define S_T1X2 14) (define S_T1Y1 15) (define S_T1Y2 16)
(define S_H1X1 17) (define S_H1X2 18) (define S_H1Y1 19) (define S_H1Y2 20)
(define S_SHPX0 21) (define S_SHPY0 22) (define S_SHPX1 23) (define S_SHPY1 24)
(define S_DCX 25) (define S_DCY 26) (define S_LPY 27)
(define S_ENV 28)
(define S_ENVPHASE 29)
(define S_AMC 30) (define S_AMS 31)
(define S_VIBC 32) (define S_VIBS 33)
(define S_SEG 34)
(define S_F0 35) (define S_LOGF0 36) (define S_F0RATIO 37) (define S_LOGF0INC 38)
(define S_EXACT 39) (define S_VIBOFF 40) (define S_VIBINC 41)
(define S_NFIELD 42)

;; ============================================================================
;; 音节 → 声部参数（对应 syrinxNote）
;; ============================================================================

;; 轮廓（log 域扁平表）在 u 处的 log 音高；seg 游标随调用前进/回退一格
(define contour_log
  (lambda (cont nc u seg)
    (define n2 (/ nc 2))
    (define s seg)
    (define t0 0.0)
    (define t1 0.0)
    (define frac 0.0)
    (define out 0.0)
    (if (<= u (get_item cont 0))
        (set! out (get_item cont 1))
        (if (>= u (get_item cont (- (* n2 2) 2)))
            (set! out (get_item cont (- (* n2 2) 1)))
            {
              (while (and (< s (- n2 1)) (> u (get_item cont (* (+ s 1) 2))))
                (set! s (+ s 1)))
              (while (and (> s 0) (< u (get_item cont (* s 2))))
                (set! s (- s 1)))
              (set! t0 (get_item cont (* s 2)))
              (set! t1 (get_item cont (* (+ s 1) 2)))
              (set! frac (/ (- u t0) (max2f 1e-6 (- t1 t0))))
              (set! out (+ (get_item cont (+ (* s 2) 1))
                           (* (- (get_item cont (+ (* (+ s 1) 2) 1))
                                 (get_item cont (+ (* s 2) 1))) frac)))
            }))
    (cons out (cons s (cdr '(0))))))

;; gammaForContour：轮廓各点音高的几何平均 / PHI_AT_BETA_ONE，钳到 [1200,150000]
(define gamma_for_contour
  (lambda (flat)
    (define n (length flat))
    (define i 1)
    (define sum 0.0)
    (define c 0)
    (define ref 0.0)
    (while (< i n)
      { (set! sum (+ sum (Math.log (max2f 80.0 (get_item flat i)))))
        (set! c (+ c 1))
        (set! i (+ i 2)) })
    (if (< c 1) (set! c 1) #f)
    (set! ref (/ (Math.exp (/ sum c)) PHI_AT_BETA_ONE))
    (clampf ref GAMMA_MIN GAMMA_MAX)))

;; 轮廓 → 中位音高（线性域几何平均也算得出来，但星图用线性平均足够）
(define contour_median
  (lambda (flat)
    (define n (length flat))
    (define i 1)
    (define s 0.0)
    (define c 0)
    (while (< i n) { (set! s (+ s (get_item flat i))) (set! c (+ c 1)) (set! i (+ i 2)) })
    (if (> c 0) (/ s c) 1000.0)))

;; 由音节参数 + 个体（voicing）造一个声部：(参数表 状态表)
(define note
  (lambda (syl start pitch_mul dur_scale level_scale gain tag)
    (define dur (* (get_item syl 0) dur_scale))
    (define level (min2f 1.0 (* (get_item syl 1) level_scale)))
    (define timbre (get_item syl 2))
    (define hold (get_item syl 3))
    (define two (get_item syl 4))
    (define atk (get_item syl 5))
    (define harm (get_item syl 6))
    (define am (get_item syl 7))
    (define amd (get_item syl 8))
    (define vib (get_item syl 9))
    (define vibd (get_item syl 10))
    (define flat0 (get_item syl 11))
    (define flat (cdr '(0)))
    (define cl (cdr '(0)))
    (define i 0)
    (define n 0)
    (define logp 0.0)
    (define med 0.0)
    (define gamma 0.0)
    (define sub 16)
    (define envn 2)
    (define durs 2)
    (define atks 0.008)
    (define knee 0.1)
    (define tau 0.1)
    (define reln 0)
    (define amw 0.0)
    (define vibw 0.0)
    (define st (cdr '(0)))
    (define z 0)
    (define p (cdr '(0)))

    (if (> timbre 2) (set! timbre 0) #f)
    (if (< dur 0.02) (set! dur 0.02) #f)
    (if (< level 0.0) (set! level 0.0) #f)

    ;; 轮廓：取前 MAX_CONTOUR 点，频率乘个体音高倍数，转 log
    (set! n (min2f MAX_CONTOUR (Math.floor (/ (length flat0) 2))))
    (set! logp (Math.log (max2f pitch_mul 0.01)))
    (while (< i n)
      { (push flat (get_item flat0 (* i 2)))
        (push flat (* (get_item flat0 (+ (* i 2) 1)) pitch_mul))
        (set! i (+ i 1)) })
    (set! med (contour_median flat))
    (set! i 1)
    (while (< i (length flat))
      { (push cl (get_item flat (- i 1)))
        (push cl (Math.log (max2f 1.0 (get_item flat i))))
        (set! i (+ i 2)) })

    ;; gamma 是纯时间尺度；音高倍数同样缩放它（参考实现同）
    (set! gamma (clampf (* (gamma_for_contour flat) (max2f pitch_mul 0.01)) GAMMA_MIN GAMMA_MAX))
    ;; 子步数：γ/(sr·DTAU) 四舍五入并钳到 [16,64]；步长 dτ = γ/(sr·sub)
    (set! sub (Math.floor (+ 0.5 (/ gamma (* SR DTAU)))))
    (if (< sub 16) (set! sub 16) (if (> sub 64) (set! sub 64) #f))

    ;; 包络（参数与参考实现逐项一致）
    (set! envn (Math.floor (+ 0.5 (* dur SR))))
    (if (< envn 2) (set! envn 2) #f)
    (set! durs (Math.floor (+ 0.5 (* (+ dur TAIL_S) SR))))
    (set! atks (if (> atk 0.0) atk DEFAULT_ATTACK))
    (set! atks (clampf atks (/ 1.0 SR) (* 0.9 (/ envn SR))))
    (set! knee (* HOLD_FRACTION (/ envn SR)))
    (set! tau (/ (/ envn SR) DECAY_TAU_DIVISOR))
    (set! reln (Math.floor (+ 0.5 (* RELEASE_S SR))))
    (if (or (<= reln 1) (>= reln envn)) (set! reln 0) #f)

    ;; AM / 颤音角速
    (set! amw (/ (* TWO_PI am) SR))
    (set! vibw (/ (* (* TWO_PI vib) CTRL) SR))

    ;; ---- 参数表 ----
    (push p dur) (push p level) (push p timbre) (push p hold) (push p two)
    (push p atks) (push p harm)
    (push p amd)
    (push p (if (and (> amd 0.0) (> am 0.0)) #t #f))
    (push p amw)
    (push p (if (and (> amd 0.0) (> am 0.0)) (Math.cos amw) 1.0))
    (push p (if (and (> amd 0.0) (> am 0.0)) (Math.sin amw) 0.0))
    (push p vibd)
    (push p (if (and (> vibd 0.0) (> vib 0.0)) #t #f))
    (push p (if (and (> vibd 0.0) (> vib 0.0)) (Math.cos vibw) 1.0))
    (push p (if (and (> vibd 0.0) (> vib 0.0)) (Math.sin vibw) 0.0))
    (push p start)
    (push p envn)
    (push p durs)
    (push p gamma)
    (push p (/ GAMMA_REF gamma))                      ; gammaK
    (push p (Math.log (/ GAMMA_REF gamma)))           ; logGammaK
    (push p sub)
    (push p (/ gamma (* SR sub)))                     ; dτ
    (push p atks)
    (push p (max2f 1 (Math.floor (+ 0.5 (* atks SR)))))
    (push p knee)
    (push p (+ (Math.floor (* knee SR)) 1))
    (push p hold)
    (push p (/ 1.0 tau))
    (push p (Math.exp (/ (- 0 (/ 1.0 tau)) SR)))
    (push p (- envn (if (> reln 0) reln 0)))
    (push p reln)
    (push p (if (> reln 1) (/ 1.0 (- reln 1)) 0.0))
    (push p (get_item TIMBRE_Q timbre))
    (push p (get_item TIMBRE_GAIN timbre))
    (push p gain)
    (push p tag)
    (push p (/ (length cl) 2))
    (push p cl)
    (push p med)

    ;; ---- 状态表 ----
    (set! z 0)
    (while (< z S_NFIELD) { (push st 0.0) (set! z (+ z 1)) })
    (set_item! st S_X0 ODE_X0)
    (set_item! st S_X1 ODE_X0)
    (set_item! st S_AMC 1.0)
    (set_item! st S_VIBC 1.0)
    (set_item! st S_LOGF0 (get_item cl 1))
    (set_item! st S_F0 (Math.exp (get_item cl 1)))
    (set_item! st S_F0RATIO 1.0)
    (cons p (cons st (cdr '(0))))))

;; ============================================================================
;; 渲染：一个控制块（≤32 采样）的一个声部
;;   对应 syrinxRender 的内层循环。所有逐采样状态在这一块内是局部变量，
;;   块首把事件参数与状态从表里取出、块尾写回（每块 2×S_NFIELD 次取放，摊薄到 32 采样）。
;; ============================================================================

(define render_block
  (lambda (p s out base n)
    ;; ---- 参数（块首取一次）----
    (define envn (get_item p P_ENVN))
    (define durs (get_item p P_DURS))
    (define dur (get_item p P_DUR))
    (define level (get_item p P_LEVEL))
    (define tq (get_item p P_QT))
    (define tgain (get_item p P_TGAIN))
    (define gain (get_item p P_GAIN))
    (define harm (get_item p P_HARMONIC))
    (define two (get_item p P_TWO))
    (define gammaK (get_item p P_GAMMAK))
    (define logGammaK (get_item p P_LOGGAMMAK))
    (define sub (get_item p P_SUB))
    (define dt (get_item p P_DT))
    (define amdepth (get_item p P_AMDEPTH))
    (define hasam (get_item p P_HASAM))
    (define amomega (get_item p P_AMOMEGA))
    (define amrotc (get_item p P_AMROTC))
    (define amrots (get_item p P_AMROTS))
    (define vibdepth (get_item p P_VIBDEPTH))
    (define hasvib (get_item p P_HASVIB))
    (define vibrotc (get_item p P_VIBROTC))
    (define virots (get_item p P_VIBROTS))
    (define cont (get_item p P_CONT))
    (define nc (get_item p P_NC))
    (define atkS (get_item p P_ENVATKS))
    (define kneeS (get_item p P_ENVKNEES))
    (define kneeN (get_item p P_ENVKNEEN))
    (define envHold (get_item p P_ENVHOLD))
    (define invTau (get_item p P_ENVINVTAU))
    (define decMul (get_item p P_ENVDECMUL))
    (define relStart (get_item p P_ENVRELSTART))
    (define relN (get_item p P_ENVRELN))
    (define relInc (get_item p P_ENVRELINC))
    (define harmGain (* harm 0.5))
    (define invDur (/ 1.0 dur))
    (define invSr (/ 1.0 SR))
    (define harmOn (if (> harm 0.0) #t #f))

    ;; ---- 状态（块首取出）----
    (define idx (get_item s S_POS))
    (define x0 (get_item s S_X0)) (define u0 (get_item s S_U0))
    (define x1 (get_item s S_X1)) (define u1 (get_item s S_U1))
    (define t0x1 (get_item s S_T0X1)) (define t0x2 (get_item s S_T0X2))
    (define t0y1 (get_item s S_T0Y1)) (define t0y2 (get_item s S_T0Y2))
    (define h0x1 (get_item s S_H0X1)) (define h0x2 (get_item s S_H0X2))
    (define h0y1 (get_item s S_H0Y1)) (define h0y2 (get_item s S_H0Y2))
    (define t1x1 (get_item s S_T1X1)) (define t1x2 (get_item s S_T1X2))
    (define t1y1 (get_item s S_T1Y1)) (define t1y2 (get_item s S_T1Y2))
    (define h1x1 (get_item s S_H1X1)) (define h1x2 (get_item s S_H1X2))
    (define h1y1 (get_item s S_H1Y1)) (define h1y2 (get_item s S_H1Y2))
    (define shpx0 (get_item s S_SHPX0)) (define shpy0 (get_item s S_SHPY0))
    (define shpx1 (get_item s S_SHPX1)) (define shpy1 (get_item s S_SHPY1))
    (define dcX (get_item s S_DCX)) (define dcY (get_item s S_DCY))
    (define lpY (get_item s S_LPY))
    (define env (get_item s S_ENV))
    (define envPhase (get_item s S_ENVPHASE))
    (define amC (get_item s S_AMC)) (define amS (get_item s S_AMS))
    (define vibC (get_item s S_VIBC)) (define vibS (get_item s S_VIBS))
    (define seg (get_item s S_SEG))
    (define f0 (get_item s S_F0)) (define logF0 (get_item s S_LOGF0))
    (define f0Ratio (get_item s S_F0RATIO)) (define logF0Inc (get_item s S_LOGF0INC))
    (define exact (get_item s S_EXACT))
    (define vibOff (get_item s S_VIBOFF)) (define vibInc (get_item s S_VIBINC))

    ;; ---- 控制率（块首）：轮廓 / 颤音 / 音高斜坡 / 四条带通系数 ----
    (define uNow (min2f 1.0 (/ (* 1.0 idx) (* SR dur))))
    (define uEnd (min2f 1.0 (/ (* 1.0 (+ idx n)) (* SR dur))))
    (define segBefore seg)
    (define cl (cdr '(0)))
    (define logNow 0.0)
    (define logEnd 0.0)
    (define controlN 1)
    (define bw 0.0) (define al 0.0) (define a0 1.0)
    (define tb0 0.0) (define tb2 0.0) (define ta1 0.0) (define ta2 0.0)
    (define hb0 0.0) (define hb2 0.0) (define ha1 0.0) (define ha2 0.0)
    (define cb0 0.0) (define cb2 0.0) (define ca1 0.0) (define ca2 0.0)
    (define db0 0.0) (define db2 0.0) (define da1 0.0) (define da2 0.0)
    (define tbA 0.0) (define tbB 0.0) (define vibNow 0.0) (define vibEnd 0.0)

    (set! cl (contour_log cont nc uNow seg))
    (set! logNow (get_item cl 0))
    (set! seg (get_item cl 1))
    (set! cl (contour_log cont nc uEnd seg))
    (set! logEnd (get_item cl 0))
    (set! exact (if (== seg (get_item cl 1)) #f #t))
    (set! seg (get_item cl 1))
    (if hasvib
        {
          (set! vibNow (Math.log (+ 1.0 (* vibdepth vibS))))
          (set! logNow (+ logNow vibNow))
          (set! tbA (* vibC vibrotc))
          (set! tbB (* vibS virots))
          (set! vibS (+ (* vibS vibrotc) (* vibC virots)))
          (set! vibC (- tbA tbB))
          (set! vibEnd (Math.log (+ 1.0 (* vibdepth vibS))))
          (set! logEnd (+ logEnd vibEnd))
        }
        { (set! vibNow 0.0) (set! vibEnd 0.0) })
    (set! logF0 logNow)
    (set! f0 (Math.exp logNow))
    (set! controlN (- envn idx))
    (if (> controlN CTRL) (set! controlN CTRL) #f)
    (if (< controlN 1) (set! controlN 1) #f)
    (set! logF0Inc (/ (- logEnd logNow) controlN))
    (set! f0Ratio (Math.exp logF0Inc))
    (set! vibOff vibNow)
    (set! vibInc (/ (- vibEnd vibNow) controlN))

    ;; 声道带通（侧 0，基波）
    (set! bw (/ (* TWO_PI (clampf f0 40.0 (* 0.45 SR))) SR))
    (set! al (/ (Math.sin bw) (* 2.0 (max2f tq 0.3))))
    (set! a0 (+ 1.0 al))
    (set! tb0 (/ al a0)) (set! tb2 (/ (- 0 al) a0))
    (set! ta1 (/ (- 0 (* 2.0 (Math.cos bw))) a0))
    (set! ta2 (/ (- 1.0 al) a0))
    (if harmOn
        {
          (set! bw (/ (* TWO_PI (clampf (* f0 2.0) 40.0 (* 0.45 SR))) SR))
          (set! al (/ (Math.sin bw) (* 2.0 (max2f tq 0.3))))
          (set! a0 (+ 1.0 al))
          (set! hb0 (/ al a0)) (set! hb2 (/ (- 0 al) a0))
          (set! ha1 (/ (- 0 (* 2.0 (Math.cos bw))) a0))
          (set! ha2 (/ (- 1.0 al) a0))
        }
        #f)
    ;; 侧 1（失谐第二声门）的带通
    (if (> two 0)
        {
          (set! bw (/ (* TWO_PI (clampf (* f0 DETUNE_TWO) 40.0 (* 0.45 SR))) SR))
          (set! al (/ (Math.sin bw) (* 2.0 (max2f tq 0.3))))
          (set! a0 (+ 1.0 al))
          (set! cb0 (/ al a0)) (set! cb2 (/ (- 0 al) a0))
          (set! ca1 (/ (- 0 (* 2.0 (Math.cos bw))) a0))
          (set! ca2 (/ (- 1.0 al) a0))
          (if harmOn
              {
                (set! bw (/ (* TWO_PI (clampf (* (* f0 2.0) DETUNE_TWO) 40.0 (* 0.45 SR))) SR))
                (set! al (/ (Math.sin bw) (* 2.0 (max2f tq 0.3))))
                (set! a0 (+ 1.0 al))
                (set! db0 (/ al a0)) (set! db2 (/ (- 0 al) a0))
                (set! da1 (/ (- 0 (* 2.0 (Math.cos bw))) a0))
                (set! da2 (/ (- 1.0 al) a0))
              }
              #f)
        }
        #f)

    ;; ---- 逐采样 ----
    (define i 0)
    (define k 0)
    (define ctr 0)
    (define x2 0.0) (define du 0.0) (define press 0.0) (define alpha 0.0)
    (define beta 0.0) (define amph 1.0) (define ssc 0.0)
    (define betaB 0.0) (define ampB 1.0) (define sscB 0.0)
    (define src 0.0) (define hp 0.0) (define v 0.0) (define hh 0.0)
    (define vB 0.0) (define hhB 0.0) (define sample 0.0)
    (define envout 0.0) (define psr 0.0) (define tt 0.0) (define ref 0.0) (define rr 0.0)
    (define uNext 0.0) (define adv 0.0) (define ph 0.0)

    (while (< i n)
      {
        ;; ---- 包络（参考实现的增量式：控制边界用闭合式重锚，其余用衰减乘子）----
        (set! envout 0.0)
        (if (>= idx envn)
            (set! env 0.0)
            {
              (set! tt (* idx invSr))
              (if (< tt atkS)
                  (set! env (/ tt atkS))
                  (if (and (> envHold 0) (< idx kneeN))
                      (set! env 1.0)
                      (if (> envPhase 0)
                          (if (== ctr 0)
                              {
                                (set! ref (if (> envHold 0) kneeS atkS))
                                (set! env (if (> tt ref)
                                              (Math.exp (* (- 0 (- tt ref)) invTau))
                                              1.0))
                              }
                              (set! env (* env decMul)))
                          {
                            (set! envPhase 1)
                            (set! ref (if (> envHold 0) kneeS atkS))
                            (set! env (if (> tt ref)
                                          (Math.exp (* (- 0 (- tt ref)) invTau))
                                          1.0))
                          })))
              (set! envout env)
              (if (and (> relN 0) (>= idx relStart))
                  {
                    (set! rr (- 1.0 (* (- idx relStart) relInc)))
                    (if (< rr 0.0) (set! rr 0.0) #f)
                    (set! envout (* envout rr))
                  }
                  #f)
            })

        ;; ---- 调幅：只调制气压（参考实现 §8.1）----
        (set! psr envout)
        (if hasam
            {
              (if (== ctr 0)
                  { (set! ph (* amomega idx)) (set! amC (Math.cos ph)) (set! amS (Math.sin ph)) }
                  #f)
              (set! psr (* psr (- 1.0 (* amdepth (- 0.5 (* 0.5 amC))))))
              (set! tbA (* amC amrotc))
              (set! tbB (* amS amrots))
              (set! amS (+ (* amS amrotc) (* amC amrots)))
              (set! amC (- tbA tbB))
            }
            #f)

        ;; ---- 气压 → α / β / 振幅归一 ----
        (set! press (clampf (* (* level psr) tgain) 0.0 1.4))
        (set! alpha (+ 0.05 (* 0.4 press)))
        (set! beta (beta_for f0 logF0 press gammaK logGammaK))
        (set! amph (amp_for alpha beta press))
        (set! ssc (/ SOURCE_GAIN amph))

        ;; ---- 振荡器侧 0：sub 步半隐式欧拉（无量纲）----
        (set! k 0)
        (while (< k sub)
          {
            (set! x2 (* x0 x0))
            (set! du (- 0 (+ alpha (* beta x0))))
            (set! du (- du (* x2 x0)))
            (set! du (- du (* x2 u0)))
            (set! du (+ du x2))
            (set! du (- du (* x0 u0)))
            (set! x0 (+ x0 (* u0 dt)))
            (set! u0 (+ u0 (* du dt)))
            (set! k (+ k 1)) })
        (if (not (and (< (Math.abs x0) 1000000.0) (< (Math.abs u0) 1.0e12)))
            { (set! x0 ODE_X0) (set! u0 0.0) }
            #f)
        (set! src (* u0 ssc))
        ;; 声源 180Hz 一阶高通（逐侧）
        (set! hp (- (+ src (* SRC_HP_COEFF shpy0)) shpx0))
        (set! shpx0 src) (set! shpy0 hp)
        ;; 声道带通 + 2f0 谐波支路
        (set! v (- (- (+ (* tb0 hp) (* tb2 t0x2)) (* ta1 t0y1)) (* ta2 t0y2)))
        (set! t0x2 t0x1) (set! t0x1 hp) (set! t0y2 t0y1) (set! t0y1 v)
        (if harmOn
            {
              (set! hh (- (- (+ (* hb0 hp) (* hb2 h0x2)) (* ha1 h0y1)) (* ha2 h0y2)))
              (set! h0x2 h0x1) (set! h0x1 hp) (set! h0y2 h0y1) (set! h0y1 hh)
              (set! v (+ v (* harmGain hh)))
            }
            #f)

        ;; ---- 侧 1：失谐第二声门（参考实现的 twoVoices 分支）----
        (if (> two 0)
            {
              (set! betaB (beta_for (* f0 DETUNE_TWO) (+ logF0 LOG_DETUNE_TWO) press gammaK logGammaK))
              (set! ampB (amp_for alpha betaB press))
              (set! sscB (/ SOURCE_GAIN ampB))
              (set! k 0)
              (while (< k sub)
                {
                  (set! x2 (* x1 x1))
                  (set! du (- 0 (+ alpha (* betaB x1))))
                  (set! du (- du (* x2 x1)))
                  (set! du (- du (* x2 u1)))
                  (set! du (+ du x2))
                  (set! du (- du (* x1 u1)))
                  (set! x1 (+ x1 (* u1 dt)))
                  (set! u1 (+ u1 (* du dt)))
                  (set! k (+ k 1)) })
              (if (not (and (< (Math.abs x1) 1000000.0) (< (Math.abs u1) 1.0e12)))
                  { (set! x1 ODE_X0) (set! u1 0.0) }
                  #f)
              (set! src (* u1 sscB))
              (set! hp (- (+ src (* SRC_HP_COEFF shpy1)) shpx1))
              (set! shpx1 src) (set! shpy1 hp)
              (set! vB (- (- (+ (* cb0 hp) (* cb2 t1x2)) (* ca1 t1y1)) (* ca2 t1y2)))
              (set! t1x2 t1x1) (set! t1x1 hp) (set! t1y2 t1y1) (set! t1y1 vB)
              (if harmOn
                  {
                    (set! hhB (- (- (+ (* db0 hp) (* db2 h1x2)) (* da1 h1y1)) (* da2 h1y2)))
                    (set! h1x2 h1x1) (set! h1x1 hp) (set! h1y2 h1y1) (set! h1y1 hhB)
                    (set! vB (+ vB (* harmGain hhB)))
                  }
                  #f)
              (set! v (+ (* 0.5 v) (* 0.5 vB)))
            }
            #f)

        (set! sample v)

        ;; ---- 音高斜坡推进（拐点块内逐点精确）----
        (if exact
            {
              (set! uNext (min2f 1.0 (/ (* (+ idx 1) 1.0) (* SR dur))))
              (set! adv (+ ctr 1))
              (set! cl (contour_log cont nc uNext seg))
              (set! seg (get_item cl 1))
              (set! logF0 (+ (+ (get_item cl 0) vibOff) (* vibInc adv)))
              (set! f0 (Math.exp logF0))
            }
            {
              (set! f0 (* f0 f0Ratio))
              (set! logF0 (+ logF0 logF0Inc))
            })

        ;; ---- 输出直流阻断 + 12kHz 气管滚降 + 包络输出增益 ----
        (set! hp (- (+ sample (* SRC_HP_COEFF dcY)) dcX))
        (set! dcX sample)
        (set! dcY hp)
        (set! lpY (+ lpY (* LP_COEFF (- hp lpY))))
        (set_item! out (+ base i) (+ (get_item out (+ base i)) (* (* lpY gain) envout)))

        (set! idx (+ idx 1))
        (set! ctr (+ ctr 1))
        (if (>= ctr CTRL) (set! ctr 0) #f)
        (set! i (+ i 1))
      })

    ;; ---- 写回状态 ----
    (set_item! s S_POS idx)
    (set_item! s S_X0 x0) (set_item! s S_U0 u0)
    (set_item! s S_X1 x1) (set_item! s S_U1 u1)
    (set_item! s S_T0X1 t0x1) (set_item! s S_T0X2 t0x2)
    (set_item! s S_T0Y1 t0y1) (set_item! s S_T0Y2 t0y2)
    (set_item! s S_H0X1 h0x1) (set_item! s S_H0X2 h0x2)
    (set_item! s S_H0Y1 h0y1) (set_item! s S_H0Y2 h0y2)
    (set_item! s S_T1X1 t1x1) (set_item! s S_T1X2 t1x2)
    (set_item! s S_T1Y1 t1y1) (set_item! s S_T1Y2 t1y2)
    (set_item! s S_H1X1 h1x1) (set_item! s S_H1X2 h1x2)
    (set_item! s S_H1Y1 h1y1) (set_item! s S_H1Y2 h1y2)
    (set_item! s S_SHPX0 shpx0) (set_item! s S_SHPY0 shpy0)
    (set_item! s S_SHPX1 shpx1) (set_item! s S_SHPY1 shpy1)
    (set_item! s S_DCX dcX) (set_item! s S_DCY dcY) (set_item! s S_LPY lpY)
    (set_item! s S_ENV env) (set_item! s S_ENVPHASE envPhase)
    (set_item! s S_AMC amC) (set_item! s S_AMS amS)
    (set_item! s S_VIBC vibC) (set_item! s S_VIBS vibS)
    (set_item! s S_SEG seg)
    (set_item! s S_F0 f0) (set_item! s S_LOGF0 logF0)
    (set_item! s S_F0RATIO f0Ratio) (set_item! s S_LOGF0INC logF0Inc)
    (set_item! s S_EXACT exact)
    (set_item! s S_VIBOFF vibOff) (set_item! s S_VIBINC vibInc)
    #t))

;; ============================================================================
;; 计划：把（音节 + 曲目 + 模式）排成时间轴
;;
;; 个体（Individual）的抖动范围照抄参考实现 src/chorus.cpp 的 makeIndividual：
;;   音高 ±90 音分、时长 ±9%、气流 ±12%、调幅 ±10%、颤音 ±18%、谐波 ±22%，
;;   每个音节再叠 TREMBOR=0.6% 的"手抖"。参考实现用 fnv1a/mulberry32 做 32 位散列，
;;   而本解释器的整数只有约 27 位（类型标签占位），所以这里用一个小 LCG 生成
;;   同等分布的抖动——分布一致、具体数值不同（鸟种集合也不一样，逐位复刻没有意义）。
;; ============================================================================

(define TREMBOR 0.006)
(define LCG_STATE 12345.0)

;; [0,1) 的伪随机（线性同余，浮点实现）
(define rnd
  (lambda ()
    (set! LCG_STATE (mod (+ (* LCG_STATE 1103515245.0) 12345.0) 2147483648.0))
    (/ LCG_STATE 2147483648.0)))

;; 参考实现的 spread(index, salt)：个体编号决定、跨启动稳定
(define spread
  (lambda (index salt)
    (define v (mod (+ (* (+ index 1) 0.6180339887) salt) 1.0))
    (- v 0.5)))

(define jitter
  (lambda (amount)
    (* (- (* (rnd) 2.0) 1.0) amount)))

;; 一个个体：返回 (音高倍数 时长倍数 气流倍数 调幅倍数 颤音倍数 谐波倍数 增益 标签)
(define make_individual
  (lambda (species index tag gain)
    (define cents (* (spread index 0.0) 90.0))
    (define pitchmul (Math.pow 2.0 (/ cents 1200.0)))
    (cons pitchmul
      (cons (* 1.0 (+ 1.0 (jitter 0.09)))
        (cons (+ 1.0 (jitter 0.12))
          (cons (+ 1.0 (jitter 0.10))
            (cons (+ 1.0 (* (spread index 0.37) 0.18))
              (cons (+ 1.0 (jitter 0.22))
                (cons gain (cons tag (cdr '(0))))))))))))

;; 三种模式的鸟数（参考实现单个鸟种槽位是 4 只个体；我们额外给"独唱/应答"）
(define parts_for
  (lambda (mode)
    (if (== mode 0) 1 (if (== mode 1) 2 4))))

;; 乐句时长（秒）
(define song_len
  (lambda (syls songs k ds)
    (define idx (get_item (get_item songs k) 0))
    (define gaps (get_item (get_item songs k) 1))
    (define n (length idx))
    (define i 0)
    (define s 0.0)
    (while (< i n)
      { (set! s (+ s (* (get_item (get_item syls (get_item idx i)) 0) ds)))
        (if (< (+ i 1) n) (set! s (+ s (get_item gaps i))) #f)
        (set! i (+ i 1)) })
    s))

;; 造 Plan：(总采样数 采样率 事件表 状态表 轨迹表)
(define plan
  (lambda (syllables songs mode pitch_pct tempo_pct song_idx)
    (define pmul (/ (+ 100.0 pitch_pct) 100.0))
    (define tmul (/ 100.0 (+ 100.0 tempo_pct)))
    (define nbirds (parts_for mode))
    (define nsongs (max2f 1 (length songs)))
    (define sk (wrapn song_idx nsongs))
    (define evs (cdr '(0)))
    (define sts (cdr '(0)))
    (define trace (cdr '(0)))
    (define b 0)
    (define indiv (cdr '(0)))
    (define pm 1.0) (define ds 1.0) (define ls 1.0) (define ams 1.0)
    (define vbs 1.0) (define hms 1.0) (define gn 1.0) (define tag 0)
    (define idx (cdr '(0)))
    (define gaps (cdr '(0)))
    (define nsyl 0)
    (define j 0)
    (define t 0.0)
    (define pair (cdr '(0)))
    (define p (cdr '(0)))
    (define e (cdr '(0)))
    (define syl (cdr '(0)))
    (define maxend 0.0)
    (define total 0)
    (define wob 1.0)
    (define rep 0)

    (set! LCG_STATE 98765.0)
    (while (< b nbirds)
      {
        ;; 个体增益：参考实现 startSong(...) 的 gain —— 独奏 0.8、合唱/应答 0.45+rand·0.5
        (set! gn (if (== nbirds 1) 0.8 (+ 0.45 (* (rnd) 0.5))))
        (set! indiv (make_individual 0 b b gn))
        (set! pm (get_item indiv 0))
        (set! ds (get_item indiv 1))
        (set! ls (get_item indiv 2))
        (set! ams (get_item indiv 3))
        (set! vbs (get_item indiv 4))
        (set! hms (get_item indiv 5))
        (set! gn (get_item indiv 6))
        (set! tag (get_item indiv 7))
        (set! idx (get_item (get_item songs sk) 0))
        (set! gaps (get_item (get_item songs sk) 1))
        (set! nsyl (length idx))
        ;; 各鸟错开相位：应答/齐鸣是"一唱一和"与"轮唱"
        (set! t (* (/ b nbirds) (* 1.55 (song_len syllables songs sk (* ds tmul)))))
        (set! rep 0)
        (while (< rep SONG_REPEAT)
          {
        (set! j 0)
        (while (< j nsyl)
          {
            (set! syl (get_item syllables (get_item idx j)))
            (set! wob (+ 1.0 (jitter TREMBOR)))
            (set! pair (note syl
                             (Math.floor (+ 0.5 (* t SR)))
                             (* (* pm pmul) wob)
                             (* (* ds tmul) (+ 1.0 (jitter TREMBOR)))
                             ls
                             gn
                             tag))
            (set! p (get_item pair 0))
            (set! e (get_item pair 1))
            ;; 个体/×音符的 调幅·颤音·谐波 缩放，直接落在参数表上
            (set_item! p P_AMDEPTH (* (get_item p P_AMDEPTH) ams))
            (set_item! p P_VIBDEPTH (* (get_item p P_VIBDEPTH) vbs))
            (set_item! p P_HARMONIC (* (get_item p P_HARMONIC) hms))
            (if (> (get_item p P_VIBDEPTH) 0.0) #f
                (set_item! p P_HASVIB #f))
            (if (> (get_item p P_AMDEPTH) 0.0) #f
                (set_item! p P_HASAM #f))
            (push evs p)
            (push sts e)
            (push trace (cons (get_item p P_START)
                         (cons (get_item p P_ENVN)
                          (cons (get_item p P_MED)
                           (cons tag (cdr '(0)))))))
            (set! t (+ t (/ (* 1.0 (get_item p P_ENVN)) SR)))
            (if (< (+ j 1) nsyl) (set! t (+ t (get_item gaps j))) #f)
            (set! j (+ j 1)) })
            ;; 一遍唱完：停顿一会儿再唱（星图的"臂"也因此在停顿处断开重长）
            (set! t (+ t REST_S))
            (set! rep (+ rep 1)) })
        (if (> t maxend) (set! maxend t) #f)
        (set! b (+ b 1)) })

    (set! total (Math.floor (+ 0.5 (* (+ maxend (+ SONG_TAIL_S GAP_TAIL_S)) SR))))
    (if (< total 1000) (set! total 1000) #f)
    (cons total (cons SR (cons evs (cons sts (cons trace (cdr '(0)))))))))

(define total (lambda (pl) (get_item pl 0)))
(define rate (lambda (pl) (get_item pl 1)))
(define events (lambda (pl) (get_item pl 2)))
(define trace (lambda (pl) (get_item pl 4)))
(define voices (lambda (pl) MAX_VOICES))

;; ============================================================================
;; 渲染一块样本：所有声部 → 混音软限幅 → int16
;;   对应 syrinxRender（末尾 fastTanh(MIX_DRIVE·x)·MIX_TRIM）
;; ============================================================================

(define render_chunk
  (lambda (pl pos count)
    (define evs (get_item pl 2))
    (define sts (get_item pl 3))
    (define nev (length evs))
    (define out (cdr '(0)))
    (define i 0)
    (define k 0)
    (define e (cdr '(0)))
    (define p (cdr '(0)))
    (define s (cdr '(0)))
    (define start 0)
    (define durs 0)
    (define a 0)
    (define b 0)
    (define idx 0)
    (define toNext 0)
    (define n 0)
    (define any #f)
    (define v 0.0)
    (define av 0.0)
    (define peak 0.0)
    (define iv 0)

    ;; 有没有事件与 [pos, pos+count) 相交
    (while (< i nev)
      {
        (set! e (get_item evs i))
        (set! start (get_item e P_START))
        (if (and (< start (+ pos count)) (> (+ start (get_item e P_DURS)) pos))
            (set! any #t)
            #f)
        (set! i (+ i 1)) })

    (if (not any)
        (cons #null (cons 0.0 (cdr '(0))))
        {
          (set! k 0)
          (while (< k count) { (push out 0.0) (set! k (+ k 1)) })

          (set! i 0)
          (while (< i nev)
            {
              (set! e (get_item evs i))
              (set! p e)
              (set! s (get_item sts i))
              (set! start (get_item p P_START))
              (set! durs (get_item p P_DURS))
              (set! a (max2f pos start))
              (set! b (min2f (+ pos count) (+ start durs)))
              (while (< a b)
                {
                  ;; 每块的起点都落在该事件自己的控制块边界上（参考实现同）
                  (set! idx (- a start))
                  (set! toNext (- CTRL (mod idx CTRL)))
                  (set! n (min2f toNext (- b a)))
                  (render_block p s out (- a pos) n)
                  (set! a (+ a n)) })
              (set! i (+ i 1)) })

          ;; 混音软限幅（参考实现：tanh(drive·x)·trim，天花板 0.95）→ int16
          (set! k 0)
          (while (< k count)
            {
              (set! v (* (fast_tanh (* (get_item out k) MIX_DRIVE)) MIX_TRIM))
              (set! av (Math.abs v))
              (if (> av peak) (set! peak av) #f)
              (set! iv (Math.floor (+ 0.5 (* v 32767.0))))
              (if (< v 0.0) (set! iv (Math.floor (- (* v 32767.0) 0.5))) #f)
              (set_item! out k iv)
              (set! k (+ k 1)) })
          (cons out (cons peak (cdr '(0))))
        })))

;; 该位置各声部的快照 (个体号 基频 包络)：星图用（同参考实现的 syrinxSnapshot）
(define snapshot
  (lambda (pl pos)
    (define evs (get_item pl 2))
    (define nev (length evs))
    (define i 0)
    (define e (cdr '(0)))
    (define start 0)
    (define idx 0)
    (define envn 0)
    (define dur 0.0)
    (define t 0.0)
    (define env 0.0)
    (define cl (cdr '(0)))
    (define cont (cdr '(0)))
    (define out (cdr '(0)))
    (while (< i nev)
      {
        (set! e (get_item evs i))
        (set! start (get_item e P_START))
        (if (and (<= start pos) (< pos (+ start (get_item e P_DURS))))
            {
              (set! idx (- pos start))
              (set! envn (get_item e P_ENVN))
              (set! dur (get_item e P_DUR))
              (set! t (min2f 1.0 (/ (* 1.0 idx) (* SR dur))))
              (set! cont (get_item e P_CONT))
              (set! cl (contour_log cont (get_item e P_NC) t 0))
              ;; 包络：与 render_block 同一套闭合式
              (set! env 0.0)
              (if (< idx envn)
                  {
                    (if (< (* idx (/ 1.0 SR)) (get_item e P_ENVATKS))
                        (set! env (/ (* idx (/ 1.0 SR)) (get_item e P_ENVATKS)))
                        (if (and (> (get_item e P_ENVHOLD) 0) (< idx (get_item e P_ENVKNEEN)))
                            (set! env 1.0)
                            {
                              (set! t (* idx (/ 1.0 SR)))
                              (set! dur (if (> (get_item e P_ENVHOLD) 0)
                                            (get_item e P_ENVKNEES)
                                            (get_item e P_ENVATKS)))
                              (set! env (if (> t dur)
                                            (Math.exp (* (- 0 (- t dur)) (get_item e P_ENVINVTAU)))
                                            1.0))
                            }))
                    (if (and (> (get_item e P_ENVRELN) 0) (>= idx (get_item e P_ENVRELSTART)))
                        {
                          (set! t (- 1.0 (* (- idx (get_item e P_ENVRELSTART))
                                            (get_item e P_ENVRELINC))))
                          (if (< t 0.0) (set! t 0.0) #f)
                          (set! env (* env t))
                        }
                        #f)
                  }
                  #f)
              (push out (cons (get_item e P_TAG)
                         (cons (Math.exp (get_item cl 0))
                          (cons env (cdr '(0))))))
            }
            #f)
        (set! i (+ i 1)) })
    out))
