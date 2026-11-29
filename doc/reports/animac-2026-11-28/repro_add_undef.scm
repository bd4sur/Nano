;; 复现 3：算术运算符收到 #undefined（这里来自越界 get_item）
;; 现象： "[Runtime] 指令执行异常: PID=0 PC=9"
;; 期望： "+: 参数不是数字（第 1 个参数实际为 undefined）"
(native System)
(define u (get_item (cdr '(0)) 0))   ; 空表取下标 0 → #undefined（手册 §6.4）
(display (+ u 1))
