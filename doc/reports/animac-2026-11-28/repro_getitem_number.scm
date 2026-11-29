;; 复现 1：get_item 的第 1 个参数不是列表（本例是数字）
;; 现象：只打印 "[Runtime] 指令执行异常: PID=0 PC=6"，不说是哪个内建过程、哪个参数、实际类型。
;; 这正是我们把 (cons a b) 误当点对、把状态表位置写错时看到的那条消息。
(native System)
(define n 42)
(display (get_item n 0))     ; ← 期望：get_item 参数类型错误（第 1 个参数应为列表，实际 number）
