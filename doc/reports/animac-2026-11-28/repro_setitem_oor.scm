;; 复现 2：set_item! 下标越界
;; 现象：同样是 "[Runtime] 指令执行异常: PID=0 PC=12"（不给出 index / 列表长度）
;; 对照：get_item 越界按手册返回 #undefined（软失败），而 set_item! 越界是硬错误——
;;       两者应当有明确且互相呼应的错误信息。
(native System)
(define l (cons 1 (cons 2 (cdr '(0)))))   ; 长度 2
(set_item! l 5 1.0)                       ; ← 期望：set_item! 下标越界（index=5，长度=2）
(display "after")
