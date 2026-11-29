;; 复现 4：car/cdr 作用于空表
;; 现象： "[Runtime] 指令执行异常: PID=0 PC=4"
(native System)
(display (car (cdr '(0))))
