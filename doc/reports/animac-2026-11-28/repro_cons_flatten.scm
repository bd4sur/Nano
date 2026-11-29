;; 复现 5（**这不是解释器的 bug**，是"错误信息不够"的最佳例证）
;; 本语言没有点对：cons 是"往列表头加一个元素"，第二参数必须是列表（手册 §6.4）。
;; 我们把两个对象打包成 (事件, 状态) 时写了 (cons ev st)，于是得到一个长度 5 的"展平"列表，
;; 事件状态的位置全错，后续 (get_item st 0) 就变成"对数字取下标"——
;; 症状与"槽位错乱"完全一样（同一个 PC、同一条消息），我们据此误诊了两天。
(native System)
(define ev (cons 100 (cons 200 (cons 300 (cdr '(0))))))
(define st (cons 0 (cons 0.0 (cons 0.0 (cons 0 (cdr '(0)))))))   ; 4 元状态表
(define pair (cons ev st))            ; ← 误用：期望 (ev . st)，实际 (ev st0 st1 st2 st3)
(display "pair 的长度 = ") (display (length pair)) (newline)      ; 5
(display "pair[1] = ") (display (get_item pair 1)) (newline)      ; 0（状态表的第 0 个元素）
(define st2 (get_item pair 1))
(display (get_item st2 0))            ; ← 这里报"指令执行异常"：对数字取下标
