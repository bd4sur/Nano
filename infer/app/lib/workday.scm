;; ============================================================================
;; workday.scm —— 工作日/节假日判断（基于 app/lib/almanac.scm 的日历算法）
;;
;; 规则（需求给定的简化口径）：
;;   · 周六、周日放假；
;;   · 元旦放假 1 天（周三不调休；否则合并临近周末凑成 3 天）；
;;   · 春节从除夕开始放假 4 天（合并周末调休凑成 9 天）；
;;   · 清明节放假 1 天（周三不调休；否则合并临近周末凑成 3 天）；
;;   · 劳动节 5 月 1 日起放假 2 天（合并周末调休凑成 5 天）；
;;   · 端午节、中秋节各放假 1 天（周三不调休；否则合并临近周末凑成 3 天）；
;;   · 国庆节公历 10 月 1 日至 7 日放假 7 天。
;;
;; “合并临近周末调休凑成 N 天”的确定性口径：在包含法定假日的所有连续 N 天窗口里，
;; 取包含周末天数最多的那个（让假期尽量靠住周末）；并列时取窗口起点离法定起始日最近
;; 的那个（保持原日期居中）。1 天假遇周三无法借到周末，按规则不调休、只放当天。
;; 周末始终放假（本模型不把周末改成补班日）。
;;
;; 农历日期（除夕/端午/中秋）与清明节气均取自 app/lib/almanac.scm（AL）；
;; 大整数除法/取余用 AL.idiv / AL.imod（32 位 wasm 浮点尾数不足以做整数除法）。
;; ============================================================================

(native Math)
(native String)

(import AL "app/lib/almanac.scm")

(define newl (lambda () (cdr '(0))))
(define mk2 (lambda (a b) (cons a (cons b (newl)))))
(define absi (lambda (x) (if (< x 0) (- 0 x) x)))

;; 1970-01-01 是周四；返回 0=周一 .. 6=周日
(define dow_dn
  (lambda (dn) (AL.imod (+ dn 3) 7)))

(define dow
  (lambda (y m d) (dow_dn (AL.daynum y m d))))

(define is_weekend_dn
  (lambda (dn) (>= (dow_dn dn) 5)))

;; 农历 y 年正月初一的公历日序号（从公历 y-01-20 起向后找最多 45 天）
(define lunar_new_year
  (lambda (y)
    (define dn (AL.daynum y 1 20))
    (define i 0)
    (define found 0)
    (define res 0)
    (define ym #f)
    (define ld #f)
    (define yy 0) (define mm 0) (define dd 0)
    (while (and (== found 0) (< i 45))
      {
        (set! ym (AL.ymd dn))
        (set! yy (get_item ym 0))
        (set! mm (get_item ym 1))
        (set! dd (get_item ym 2))
        (set! ld (AL.lunar_date yy mm dd))
        (if (not (== ld #f))
            (if (and (== (get_item ld 0) y)
                     (== (get_item ld 1) 1)
                     (== (get_item ld 2) 1)
                     (== (get_item ld 3) 0))
                { (set! res dn) (set! found 1) }
                #f)
            #f)
        (set! dn (+ dn 1))
        (set! i (+ i 1))
      })
    res))

;; 农历 y 年 lm 月 ld 日 → 公历日序号（只取非闰月）
(define lunar_to_solar
  (lambda (y lm ld)
    (define dn (lunar_new_year y))
    (define m 1)
    (define row #f)
    (define md 29)
    (define leapm 0)
    (define leapd 29)
    (while (< m lm)
      {
        (set! row (AL.month_leap_days y m))
        (set! md (get_item row 0))
        (set! leapm (get_item row 1))
        (set! leapd (get_item row 2))
        (set! dn (+ dn md))
        (if (== leapm m) (set! dn (+ dn leapd)) #f)
        (set! m (+ m 1))
      })
    (+ dn (- ld 1))))

;; 连续 n 天窗口内的周末天数
(define count_weekends
  (lambda (start_dn n)
    (define w (dow_dn start_dn))
    (define i 0)
    (define c 0)
    (while (< i n)
      {
        (if (>= (AL.imod (+ w i) 7) 5) (set! c (+ c 1)) #f)
        (set! i (+ i 1))
      })
    c))

;; 把一个法定节日块 [anchor, anchor+base_len-1] 扩成 target_len 天的连续假期。
;; wed_exc=1：anchor 为周三时不调休（只放 base_len 天）。
;; 返回 (start_dn end_dn)
(define merge_block
  (lambda (anchor base_len target_len wed_exc)
    (define extra (- target_len base_len))
    (define wed (dow_dn anchor))
    (define s 0)
    (define best_s 0)
    (define best_w -1)
    (define best_a 99999)
    (define w 0)
    (define a 0)
    (if (and (== wed_exc 1) (== wed 2))
        (mk2 anchor (+ anchor (- base_len 1)))
        (if (<= extra 0)
            (mk2 anchor (+ anchor (- base_len 1)))
            {
              (set! s (- 0 extra))
              (while (<= s 0)
                {
                  (set! w (count_weekends (+ anchor s) target_len))
                  (set! a (absi s))
                  (if (or (> w best_w) (and (== w best_w) (< a best_a)))
                      { (set! best_w w) (set! best_s s) (set! best_a a) }
                      #f)
                  (set! s (+ s 1))
                })
              (mk2 (+ anchor best_s) (+ (+ anchor best_s) (- target_len 1)))
            }))))

(define year_solar_term
  (lambda (y idx)
    (get_item (get_item (AL.year_solar y) idx) 0)))

(define solar_term_day
  (lambda (y idx)
    (get_item (get_item (AL.year_solar y) idx) 1)))

(define add_block
  (lambda (L anchor base_len target_len wed_exc)
    (define b (merge_block anchor base_len target_len wed_exc))
    (push L b)
    #undefined))

(define build_intervals
  (lambda (y)
    (define L (newl))
    (define cny 0)
    (define qm 0) (define qd 0)
    (define dw 0) (define du 0)
    (define zq 0) (define zq2 0)
    ;; 元旦（当年；另加次年元旦，覆盖 12 月 31 日被次年元旦假期并入的情况）
    (add_block L (AL.daynum y 1 1) 1 3 1)
    (add_block L (AL.daynum (+ y 1) 1 1) 1 3 1)
    ;; 春节：除夕起 4 天 → 合并周末凑 9 天
    (set! cny (lunar_new_year y))
    (add_block L (- cny 1) 4 9 0)
    ;; 清明：节气“清明”（24 节气第 6 项，0 起）1 天 → 3 天（周三不调休）
    (set! qm (get_item (get_item (AL.year_solar y) 6) 0))
    (set! qd (get_item (get_item (AL.year_solar y) 6) 1))
    (add_block L (AL.daynum y qm qd) 1 3 1)
    ;; 劳动节：5 月 1 日起 2 天 → 5 天
    (add_block L (AL.daynum y 5 1) 2 5 0)
    ;; 端午：农历 5/5，1 天 → 3 天（周三不调休）
    (set! dw (lunar_to_solar y 5 5))
    (add_block L dw 1 3 1)
    ;; 中秋：农历 8/15，1 天 → 3 天（周三不调休）
    (set! zq (lunar_to_solar y 8 15))
    (add_block L zq 1 3 1)
    ;; 国庆：10 月 1 日至 7 日固定 7 天
    (set! du (AL.daynum y 10 1))
    (add_block L du 7 7 0)
    L))

;; 年度假期区间缓存（按年重建；查询跨年时自动切换）
(define cache_y -1)
(define cache_L (newl))

(define ensure_cache
  (lambda (y)
    (if (not (== y cache_y))
        {
          (set! cache_y y)
          (set! cache_L (build_intervals y))
        }
        #f)
    #undefined))

(define in_holiday
  (lambda (dn L)
    (define i 0)
    (define n (length L))
    (define e #f)
    (define hit 0)
    (while (and (== hit 0) (< i n))
      {
        (set! e (get_item L i))
        (if (and (>= dn (get_item e 0)) (<= dn (get_item e 1)))
            (set! hit 1)
            #f)
        (set! i (+ i 1))
      })
    (== hit 1)))

(define is_workday
  (lambda (y m d)
    (define dn (AL.daynum y m d))
    (if (or (< y 1901) (> y 2098))
        (< (dow_dn dn) 5)
        {
          (ensure_cache y)
          (and (< (dow_dn dn) 5) (not (in_holiday dn cache_L)))
        })))

(define days_in_month
  (lambda (y m)
    (if (== m 12)
        (- (AL.daynum (+ y 1) 1 1) (AL.daynum y 12 1))
        (- (AL.daynum y (+ m 1) 1) (AL.daynum y m 1)))))

(define workdays_in_month
  (lambda (y m)
    (define n (days_in_month y m))
    (define d 1)
    (define c 0)
    (while (<= d n)
      {
        (if (is_workday y m d) (set! c (+ c 1)) #f)
        (set! d (+ d 1))
      })
    c))
