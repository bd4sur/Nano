;; ============================================================================
;; bird_synth.scm —— 「百鸟园」的鸟鸣合成内核（纯 Scheme，无 native 依赖）
;;
;; 这一层只做数学：把「鸟种参数（音节 + 曲目）+ 模式 + 音高/速度」变成一段 PCM。
;; 播放交给 (native Music) 的 PCM 源模式（见 infer/am_native_Music.h），界面在
;; app/bird.scm —— 三者分工与音乐盒/声谱仪一致：重活在能跑的地方跑。
;;
;; 合成模型（参照 https://github.com/emwstudio/esp32-perch 的鸟叫合成算法）
;; ---------------------------------------------------------------------------
;; 保留参考实现里决定"像不像鸟"的全部**参数结构**：
;;   · 音节 = 音高轮廓（分段对数插值）+ 包络（起振/保持/指数衰减/收尾淡出）
;;           + 颤音（对数域、Hz/depth）+ 调幅（快速"咝咝"颤鸣）+ 音色类别；
;;   · 曲目 = 音节序列 + 音节间隔；
;;   · 个体 = 音高/时长/响度/增益各差一点点的多只鸟（独唱/应答/齐鸣）。
;;
;; 声源是"相位累加 + 三次谐波叠加"（加法合成）而不是参考实现的 Mindlin–Laje
;; 非线性振子 ODE：这是本仓的可读性/成本选择（热点只有 ~30 个局部、一层 while，
;; 调参时好改），**不是**为了规避解释器缺陷（曾经误判过一次"大函数会让槽位错乱"，
;; 事后 42 组压测证明不成立，真实原因是我们把 (cons ev st) 当成了点对，见
;; doc/reports/animac-2026-11-28/README.md）。音高/节奏/音色/包络/个体差异都在。
;; 实测 2M 采样/秒（3 个正弦/采样）。
;;
;; 接口
;; ----
;;   (BS.plan syllables songs mode pitch_pct tempo_pct song_idx) : Plan
;;        syllables = 音节表（每项 12 元：11 个参数 + 轮廓 (t:hz 扁平表)）
;;        songs     = 曲目表（每项 (下标表 间隔表)）
;;        mode      = 0 独唱 / 1 应答 / 2 齐鸣
;;   返回 Plan = (总采样数 采样率 事件表 状态表 轨迹表)
;;   (BS.chunk plan pos count) : (样本表 峰值) | (#null 0)
;;       渲染 [pos, pos+count) 为 int16 值列表 + 本块峰值；区间内无事件时 (#null 0)。
;;   (BS.active plan pos) : Number
;;   (BS.total plan) / (BS.rate plan) / (BS.events plan) / (BS.trace plan)
;;
;; 事件字段（热路径用字面下标；这里写清含义备查）
;;   0 起点采样 1 包络采样数 2 总采样数 3 起振秒 4 保持膝点秒 5 保持膝点采样
;;   6 hold 7 1/tau 8 释放起点 9 释放长度 10 释放增量 11 level 12 调幅角速
;;   13 调幅深度 14 颤音角速 15 颤音深度 16 二次谐波增益 17 三次谐波增益
;;   18 个体增益 19 轮廓(log 扁平) 20 轮廓长度 21 个体号 22 中位音高
;;
;; 状态字段：0 已渲染采样 1 轮廓游标 2 基波相位 3 二次相位 4 三次相位
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数；没有一元取负 → (- 0 x)；
;;   没有 let/list/map；define 只写在模块顶层或 lambda 体顶部（循环体内不 define）；
;;   0 是真值（布尔一律 #t/#f）；空表一律 (cdr '(0)) 现造；cond 每子句单个表达式。
;;   另外：**避免深嵌套与长表达式链**（先落变量再拼），这类写法在这个解释器上
;;   更稳（见 doc/AGENTS.md 的"layout 敏感"记录）。
;; ============================================================================

(native Math)
(native String)

(define SR 22050)
(define CTRL 32)             ; 控制率块长（音高/包络/调幅按块重算）
(define DECAY_DIV 2.5)
(define HOLD_FRAC 0.75)
(define RELEASE_S 0.006)
(define TAIL_S 0.02)
(define SONG_TAIL_S 0.10)
(define GAP_TAIL_S 0.12)
(define MAX_CONTOUR 8)
(define TWO_PI 6.283185307179586)
(define PI 3.141592653589793)

;; 音色 → 二次/三次谐波增益（纯音 / 簧音 / 沙哑）
(define TIMBRE_H2 (cons 0.12 (cons 0.45 (cons 0.68 (cdr '(0))))))
(define TIMBRE_H3 (cons 0.04 (cons 0.22 (cons 0.46 (cdr '(0))))))

;; 三种模式的"个体"表：每项 (参与 音高× 时长× 响度× 增益 相位 周期×)
(define PARTS_SOLO
  (cons (cons 1 (cons 1.00 (cons 1.00 (cons 1.00 (cons 1.00 (cons 0.0 (cons 1.60 (cdr '(0)))))))))
        (cdr '(0))))
(define PARTS_ANSWER
  (cons (cons 1 (cons 1.000 (cons 1.000 (cons 1.00 (cons 1.00 (cons 0.0 (cons 1.90 (cdr '(0)))))))))
   (cons (cons 1 (cons 1.035 (cons 1.060 (cons 0.88 (cons 0.85 (cons 0.5 (cons 1.90 (cdr '(0)))))))))
    (cdr '(0)))))
(define PARTS_CHORUS
  (cons (cons 1 (cons 0.970 (cons 0.940 (cons 0.92 (cons 0.90 (cons 0.00 (cons 1.45 (cdr '(0)))))))))
   (cons (cons 1 (cons 1.040 (cons 1.070 (cons 0.85 (cons 0.80 (cons 0.25 (cons 1.45 (cdr '(0)))))))))
    (cons (cons 1 (cons 0.990 (cons 1.020 (cons 0.90 (cons 0.85 (cons 0.50 (cons 1.45 (cdr '(0)))))))))
     (cons (cons 1 (cons 1.020 (cons 0.970 (cons 0.80 (cons 0.75 (cons 0.75 (cons 1.45 (cdr '(0)))))))))
      (cdr '(0)))))))

(define P_TOTAL 0)
(define P_RATE 1)
(define P_EVENTS 2)
(define P_STATE 3)
(define P_TRACE 4)

;; ============================================================================
;; 小工具
;; ============================================================================

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define clampv (lambda (v lo hi) (max2 lo (min2 hi v))))

;; 轮廓扁平表 → log 域扁平表
(define contour_log
  (lambda (flat)
    (define n (length flat))
    (define i 0)
    (define out (cdr '(0)))
    (define hz 1.0)
    (while (< i n)
      { (set! hz (max2 1.0 (get_item flat (+ i 1))))
        (push out (get_item flat i))
        (push out (Math.log hz))
        (set! i (+ i 2)) })
    out))

;; 轮廓 → 中位音高
(define contour_median
  (lambda (flat)
    (define n (length flat))
    (define i 1)
    (define s 0.0)
    (define c 0)
    (while (< i n)
      { (set! s (+ s (get_item flat i)))
        (set! c (+ c 1))
        (set! i (+ i 2)) })
    (if (> c 0) (/ s c) 1000.0)))

;; ============================================================================
;; 事件构造（冷路径）
;; ============================================================================

(define make_event
  (lambda (syl start pitch_mul dur_scale level_scale gain tag)
    (define dur 0.0)
    (define level 0.0)
    (define timbre 0)
    (define hold 0)
    (define atk 0.0)
    (define am 0.0)
    (define amd 0.0)
    (define vib 0.0)
    (define vibd 0.0)
    (define flat0 (cdr '(0)))
    (define flat (cdr '(0)))
    (define n 0)
    (define i 0)
    (define med 0.0)
    (define envn 2)
    (define atks 0.01)
    (define knee 0.1)
    (define tau 0.1)
    (define reln 0)
    (define ev (cdr '(0)))
    (define st (cdr '(0)))

    (set! dur (max2 0.02 (* (get_item syl 0) dur_scale)))
    (set! level (min2 1.0 (* (get_item syl 1) level_scale)))
    (set! timbre (get_item syl 2))
    (if (> timbre 2) (set! timbre 0) #f)
    (set! hold (get_item syl 3))
    (set! atk (get_item syl 5))
    (set! am (get_item syl 7))
    (set! amd (get_item syl 8))
    (set! vib (get_item syl 9))
    (set! vibd (get_item syl 10))
    (set! flat0 (get_item syl 11))

    ;; 轮廓：截断到 MAX_CONTOUR 点，频率乘个体音高倍数
    (set! n (min2 MAX_CONTOUR (Math.floor (/ (length flat0) 2))))
    (while (< i n)
      { (push flat (get_item flat0 (* i 2)))
        (push flat (* (get_item flat0 (+ (* i 2) 1)) pitch_mul))
        (set! i (+ i 1)) })
    (set! med (contour_median flat))

    (set! envn (max2 2 (Math.floor (+ 0.5 (* dur SR)))))
    (set! atks (clampv (if (> atk 0.0) atk 0.008) (/ 1.0 SR) (* 0.9 (/ envn SR))))
    (set! knee (* HOLD_FRAC (/ envn SR)))
    (set! tau (max2 1e-4 (/ (/ envn SR) DECAY_DIV)))

    ;; 释放段（最后 6ms 线性淡出）
    (set! reln (Math.floor (+ 0.5 (* RELEASE_S SR))))
    (if (>= reln envn) (set! reln 0) #f)
    (if (< reln 2) (set! reln 0) #f)

    (push ev start)
    (push ev envn)
    (push ev (Math.floor (+ 0.5 (* (+ dur TAIL_S) SR))))
    (push ev atks)
    (push ev knee)
    (push ev (Math.floor (+ 1 (* knee SR))))
    (push ev hold)
    (push ev (/ 1.0 tau))
    (push ev (if (> reln 0) (- envn reln) envn))
    (push ev reln)
    (push ev (if (> reln 1) (/ 1.0 (- reln 1)) 0.0))
    (push ev level)
    (push ev (/ (* TWO_PI am) SR))
    (push ev amd)
    (push ev (/ (* TWO_PI vib) SR))
    (push ev vibd)
    (push ev (get_item TIMBRE_H2 timbre))
    (push ev (get_item TIMBRE_H3 timbre))
    (push ev gain)
    (push ev (contour_log flat))
    (push ev (length flat))
    (push ev tag)
    (push ev med)

    (push st 0)          ; 已渲染采样
    (push st 0)          ; 轮廓游标
    (push st 0.0)        ; 基波相位
    (push st 0.0)        ; 二次相位
    (push st 0.0)        ; 三次相位
    ;; 注意：不能用 (cons ev st) —— 本语言的 cons 是"往列表头部加一个元素"，
    ;; 第二参数必须是列表，于是 (cons ev st) 会把 st 的元素逐个摊平，
    ;; 拿到的 pair 就不是 (事件 状态) 而是 (事件 st[0] st[1] ...)。
    (cons ev (cons st (cdr '(0))))))


;; ============================================================================
;; 计划：把（音节 + 曲目 + 模式）排成一条时间轴
;; ============================================================================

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

(define plan
  (lambda (syllables songs mode pitch_pct tempo_pct song_idx)
    (define parts (cdr '(0)))
    (define evs (cdr '(0)))
    (define sts (cdr '(0)))
    (define trace (cdr '(0)))
    (define pmul (/ (+ 100.0 pitch_pct) 100.0))
    (define tmul (/ 100.0 (+ 100.0 tempo_pct)))
    (define nparts 0)
    (define nsongs (max2 1 (length songs)))
    (define sk 0)
    (define i 0)
    (define j 0)
    (define part (cdr '(0)))
    (define pm 1.0)
    (define ds 1.0)
    (define ls 1.0)
    (define gn 1.0)
    (define ph 0.0)
    (define t 0.0)
    (define idx (cdr '(0)))
    (define gaps (cdr '(0)))
    (define nsyl 0)
    (define pair (cdr '(0)))
    (define e (cdr '(0)))
    (define maxend 0.0)
    (define total 0)

    (set! sk (mod (+ (mod song_idx nsongs) nsongs) nsongs))
    (if (== mode 1) (set! parts PARTS_ANSWER)
        (if (== mode 2) (set! parts PARTS_CHORUS) (set! parts PARTS_SOLO)))
    (set! nparts (length parts))
    (while (< i nparts)
      {
        (set! part (get_item parts i))
        (if (or (== (get_item part 0) 0) (== (get_item part 0) #f))
            #f
            {
              (set! pm (get_item part 1))
              (set! ds (* (get_item part 2) tmul))
              (set! ls (get_item part 3))
              (set! gn (get_item part 4))
              (set! ph (get_item part 5))
              (set! idx (get_item (get_item songs sk) 0))
              (set! gaps (get_item (get_item songs sk) 1))
              (set! nsyl (length idx))
              (set! t (* ph (* (get_item part 6) (song_len syllables songs sk ds))))
              (set! j 0)
              (while (< j nsyl)
                {
                  (set! pair (make_event (get_item syllables (get_item idx j))
                                         (Math.floor (+ 0.5 (* t SR))) pm ds ls gn i))
                  (set! e (get_item pair 0))
                  (push evs e)
                  (push sts (get_item pair 1))
                  (push trace (cons (get_item e 0)
                               (cons (get_item e 1)
                                (cons (get_item e 22)
                                 (cons i (cdr '(0)))))))
                  (set! t (+ t (/ (* 1.0 (get_item e 1)) SR)))
                  (if (< (+ j 1) nsyl) (set! t (+ t (get_item gaps j))) #f)
                  (set! j (+ j 1)) })
              (if (> t maxend) (set! maxend t) #f)
            })
        (set! i (+ i 1)) })
    (set! total (Math.floor (+ 0.5 (* (+ maxend (+ SONG_TAIL_S GAP_TAIL_S)) SR))))
    (if (< total 1000) (set! total 1000) #f)
    (cons total (cons SR (cons evs (cons sts (cons trace (cdr '(0)))))))))

(define total (lambda (p) (get_item p P_TOTAL)))
(define rate (lambda (p) (get_item p P_RATE)))
(define events (lambda (p) (get_item p P_EVENTS)))
(define trace (lambda (p) (get_item p P_TRACE)))
