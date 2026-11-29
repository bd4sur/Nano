;; ============================================================================
;; bird_render.scm —— 「百鸟园」的**采样渲染**（与 bird_synth.scm 的计划部分拆开）
;;
;; 为什么单独一个模块：渲染（逐采样）与计划（排时间轴）是两件事，拆开后各自 ~200 行、
;; 改一处不会牵动另一处，也便于单独做离线回归（tools/e2e/native/bird_probe.scm）。
;; 注：曾经怀疑"同一模块里函数太多会让解释器槽位错乱"，已证伪——真实原因是把
;; (cons ev st) 当成点对用（本语言 cons 是"往列表头加元素"），见
;; doc/reports/animac-2026-11-28/README.md。
;; 事件/状态字段的含义见 bird_synth.scm 的文件头。
;; ============================================================================

(native Math)

(define CTRL 32)
(define TWO_PI 6.283185307179586)
(define SR 22050)

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))

;; ============================================================================
;; 逐采样渲染一个事件在本块内的部分
;;   ev/st 见文件头；out 是本块缓冲（float 累加），dst0 为本块内起点，n 为采样数
;; ============================================================================

(define render_ev
  (lambda (ev st out dst0 n)
    (define idx (get_item st 0))
    (define seg (get_item st 1))
    (define ph (get_item st 2))
    (define ph2 (get_item st 3))
    (define ph3 (get_item st 4))
    (define k 0)
    (define u 0.0)
    (define logf0 0.0)
    (define f0 440.0)
    (define inc 0.0)
    (define env 0.0)
    (define amp 0.0)
    (define t 0.0)
    (define ref 0.0)
    (define pfac 1.0)
    (define s 0.0)
    (define v 0.0)
    (define t0 0.0)
    (define t1 0.0)
    (define frac 0.0)
    (define n2 0)

    (set! n2 (/ (get_item ev 20) 2))
    (while (< k n)
      {
        ;; ---- 控制率（每 CTRL 采样）：音高轮廓 + 颤音 + 包络 ----
        (if (== (mod idx CTRL) 0)
            {
              (set! u (min2 1.0 (/ (* 1.0 idx) (get_item ev 1))))
              (if (<= u (get_item (get_item ev 19) 0))
                  (set! logf0 (get_item (get_item ev 19) 1))
                  (if (>= u (get_item (get_item ev 19) (- (get_item ev 20) 2)))
                      (set! logf0 (get_item (get_item ev 19) (- (get_item ev 20) 1)))
                      {
                        (while (and (< seg (- n2 1)) (> u (get_item (get_item ev 19) (* (+ seg 1) 2))))
                          (set! seg (+ seg 1)))
                        (while (and (> seg 0) (< u (get_item (get_item ev 19) (* seg 2))))
                          (set! seg (- seg 1)))
                        (set! t0 (get_item (get_item ev 19) (* seg 2)))
                        (set! t1 (get_item (get_item ev 19) (* (+ seg 1) 2)))
                        (set! frac (/ (- u t0) (max2 1e-6 (- t1 t0))))
                        (set! logf0 (+ (get_item (get_item ev 19) (+ (* seg 2) 1))
                                       (* (- (get_item (get_item ev 19) (+ (* (+ seg 1) 2) 1))
                                             (get_item (get_item ev 19) (+ (* seg 2) 1))) frac)))
                      }))
              (if (> (get_item ev 15) 0.0)
                  (set! logf0 (+ logf0 (Math.log (+ 1.0 (* (get_item ev 15) (Math.sin (* (get_item ev 14) idx)))))))
                  #f)
              (set! f0 (Math.exp logf0))
              (set! inc (/ (* TWO_PI f0) SR))
              ;; 包络
              (set! t (/ (* 1.0 idx) SR))
              (if (< t (get_item ev 3))
                  (set! env (/ t (get_item ev 3)))
                  (if (and (> (get_item ev 6) 0) (< idx (get_item ev 5)))
                      (set! env 1.0)
                      {
                        (set! ref (if (> (get_item ev 6) 0) (get_item ev 4) (get_item ev 3)))
                        (if (> t ref)
                            (set! env (Math.exp (* (- 0 (- t ref)) (get_item ev 7))))
                            (set! env 1.0))
                      }))
              (if (and (> (get_item ev 9) 0) (>= idx (get_item ev 8)))
                  {
                    (set! pfac (- 1.0 (* (- idx (get_item ev 8)) (get_item ev 10))))
                    (if (< pfac 0.0) (set! pfac 0.0) #f)
                    (set! env (* env pfac))
                  }
                  #f)
              (set! amp (* (* env (get_item ev 11)) (get_item ev 18)))
              ;; 调幅（只改振幅，快速"咝咝"颤鸣）
              (if (and (> (get_item ev 13) 0.0) (> (get_item ev 12) 0.0))
                  (set! amp (* amp (- 1.0 (* (get_item ev 13) (- 0.5 (* 0.5 (Math.cos (* (get_item ev 12) idx))))))))
                  #f)
            }
            #f)
        ;; ---- 逐采样：相位累加 + 三次谐波叠加 ----
        (set! ph (+ ph inc))
        (set! ph2 (+ ph2 (* 2.0 inc)))
        (set! ph3 (+ ph3 (* 3.0 inc)))
        (set! s (Math.sin ph))
        (set! v (* s amp))
        (set! v (+ v (* (* (Math.sin ph2) (get_item ev 16)) amp)))
        (set! v (+ v (* (* (Math.sin ph3) (get_item ev 17)) amp)))
        (set! v (* v 0.6))
        (set_item! out (+ dst0 k) (+ (get_item out (+ dst0 k)) v))
        (set! idx (+ idx 1))
        (set! k (+ k 1))
      })

    (set_item! st 0 idx)
    (set_item! st 1 seg)
    (set_item! st 2 ph)
    (set_item! st 3 ph2)
    (set_item! st 4 ph3)
    #t))


;; ============================================================================
;; 取一块样本
;; ============================================================================

(define chunk
  (lambda (pl pos count)
    (define evs (get_item pl 2))
    (define sts (get_item pl 3))
    (define nev (length evs))
    (define out (cdr '(0)))
    (define i 0)
    (define k 0)
    (define any #f)
    (define s0 0)
    (define e (cdr '(0)))
    (define dst 0)
    (define take 0)
    (define v 0.0)
    (define av 0.0)
    (define peak 0.0)

    (while (< i nev)
      {
        (set! e (get_item evs i))
        (set! s0 (get_item e 0))
        (if (and (< s0 (+ pos count)) (> (+ s0 (get_item e 2)) pos))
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
              (set! s0 (get_item e 0))
              (set! dst (max2 0 (- s0 pos)))
              (set! take (min2 (- count dst) (- (+ s0 (get_item e 2)) (max2 s0 pos))))
              (if (> take 0)
                  (render_ev e (get_item sts i) out dst take)
                  #f)
              (set! i (+ i 1)) })
          (set! k 0)
          (while (< k count)
            {
              (set! v (get_item out k))
              (if (> v 1.0) (set! v 1.0) (if (< v -1.0) (set! v -1.0) #f))
              (set_item! out k (Math.floor (+ 0.5 (* v 32767.0))))
              (set! av (Math.abs v))
              (if (> av peak) (set! peak av) #f)
              (set! k (+ k 1)) })
          (cons out (cons peak (cdr '(0))))
        })))

(define active
  (lambda (pl pos)
    (define evs (get_item pl 2))
    (define n (length evs))
    (define i 0)
    (define c 0)
    (define s0 0)
    (while (< i n)
      {
        (set! s0 (get_item (get_item evs i) 0))
        (if (and (<= s0 pos) (< pos (+ s0 (get_item (get_item evs i) 2))))
            (set! c (+ c 1))
            #f)
        (set! i (+ i 1)) })
    c))
