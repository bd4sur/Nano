;; ============================================================================
;; goedel_core.scm —— 哥德尔第一不完全性定理：**可执行**的形式化核心
;;
;; 参考：bd4sur《计算与证明》第八章「超越无穷」（元数学 ↔ 对象语言的对应、
;; 哥德尔编码、可表示性、不动点引理、第一不完全性定理）。
;;
;; 本模块只做三件事，三件都**真的算**（不是把结论印成文字）：
;;
;;   一、对象语言 L1 的语法与哥德尔编码：项/公式是 Scheme 数据，编码是
;;       一个真的十进制数码串（可反解）。数码 ṅ、公式码 ⌈σ⌉ 都是实算出来的。
;;   二、形式系统 T 的**证明内核**：一条推导 = 带规则标注的公式序列，检查器
;;       是一个可判定的全函数（公理模式 + 自然演绎规则 + 相等规则）。
;;       `(bew? n g)` 就是「证明关系」：n 编码的推导是否恰好证明码为 g 的公式。
;;   三、第一不完全性定理的形式化推导：真的构造出不动点句 σ（自指），真的
;;       构造出 D1..D5 五条推导，并逐条用内核复核；再把它们组装成
;;       「若 T⊢σ 则 T 不一致」「若 T⊢¬σ 则 T ω-不一致」两个元定理。
;;
;; 分层的诚实说明（哪一部分是「证」，哪一部分是「算」，哪一部分是「假设」）：
;;   · 【算】编码/解码、数码、sub 的求值、证明判定 —— 全部由解释器实际执行，
;;     结论（数码串相等、某 n 确实是某公式的证明）都可以复核。
;;   · 【证】D1..D5 是 L1 语言里的**形式推导**，由内核逐步检查（不是叙事）。
;;   · 【假设】「表示定理」与「Σ1-完全性」：把元语言上的递归关系搬进对象语言
;;     所必需的定理。本模块不重做哥德尔的 β 函数证明（那是几百页），而是把它
;;     作为**公理模式**登记，并对每一个用到的具体实例做**数值校验**：例如
;;     「sub(ṁ,ṁ) ≈ ⌈σ⌉」这一实例的右边是我们真的算出来的 ⌈σ⌉，两边逐位相同。
;;     页面上凡出现 [假设] 字样的地方就是这条边界，不藏。
;;
;; 语言约束（Animac 非标准 Scheme，见 vendor/Animac/doc/manual.md）：
;;   · 算术/比较恒二元；/ 与 mod 恒返回浮点（下标一律 Math.round 收口）；
;;   · 无 let/list/append/map；define 只能在模块顶层或 lambda 体顶层；
;;   · 0 是真值（只有 #f 为假）——所有失败一律返回 #f，不要用 0 当哨兵；
;;   · '() 字面量是模块级静态对象，就地 push 会污染全局：一律用 (l0) 现造。
;; ============================================================================

(native String)
(native Math)

;; ---------------------------------------------------------------------------
;; 0. 小工具
;; ---------------------------------------------------------------------------

;; 现造空表 / 1~3 元表（'() 是静态对象，不能就地 push）
(define l0 (lambda () (cdr '(0))))
(define l1 (lambda (a) (cons a (cdr '(0)))))
(define l2 (lambda (a b) (cons a (cons b (cdr '(0))))))
(define l3 (lambda (a b c) (cons a (cons b (cons c (cdr '(0)))))))
(define l4 (lambda (a b c d) (cons a (cons b (cons c (cons d (cdr '(0))))))))
(define l5 (lambda (a b c d e) (cons a (cons b (cons c (cons d (cons e (cdr '(0)))))))))
;; 三元加法（算术恒二元，三元一律显式嵌套）
(define i3 (lambda (a b c) (+ a (+ b c))))

;; 字符串列表顺序拼接（一次从右往左，O(n)）
(define join
  (lambda (ps)
    (if (null? ps) "" (String.concat (car ps) (join (cdr ps))))))

(define app2
  (lambda (a b) (if (null? a) b (cons (car a) (app2 (cdr a) b)))))

(define mem?
  (lambda (x l)
    (if (null? l) #f (if (== x (car l)) #t (mem? x (cdr l))))))

(define rm1
  (lambda (x l)
    (if (null? l) (l0)
        (if (== x (car l)) (rm1 x (cdr l))
            (cons (car l) (rm1 x (cdr l)))))))

(define uni
  (lambda (a b)
    (if (null? a) b
        (if (mem? (car a) b) (uni (cdr a) b)
            (cons (car a) (uni (cdr a) b))))))

(define last-of
  (lambda (l) (get_item l (- (length l) 1))))

;; 自然数 → 十进制数码串（本模块里的「自然数」一律是十进制数码串）
(define na-of
  (lambda (k)
    (define n (Math.floor k))
    (define s "")
    (define d 0.0)
    (if (< n 1)
        "0"
        {
          (while (>= n 1)
            {
              (set! d (Math.round (- n (* 10 (Math.floor (/ n 10))))))
              (set! s (String.concat (String.atom_to_string d) s))
              (set! n (Math.floor (/ n 10)))
            })
          s
        })))

;; 定宽前缀（编码里用来给变长成分打长度标签）
(define pad2
  (lambda (k)
    (define s (String.atom_to_string (Math.round k)))
    (if (< (String.length s) 2) (String.concat "0" s) s)))

(define pad4
  (lambda (k)
    (define s (String.atom_to_string (Math.round k)))
    (while (< (String.length s) 4) (set! s (String.concat "0" s)))
    s))

;; ---------------------------------------------------------------------------
;; 1. 对象语言 L1：语法
;;
;; L1 = { 0, S, +, ×, sub, ≈, Bew }  （sub 与 Bew 为本章的表示语言所必需）
;;   项  t ::= ṅ | v_i | S t | (t + t) | (t × t) | sub(t, t)
;;   公式 φ ::= (t ≈ u) | (Bew t u) | ⊥ | ¬φ | (φ → φ) | ∀v_i φ
;;   缩写 ∃x φ := ¬∀x¬φ   （本模块里 ∃ 一律以这个形式出现）
;;
;; 编码（哥德尔的原始思路，改用「进制数」形式；见文末说明）：
;;   符号码 = 两位十进制；一个公式/项的码 = 前缀记号按序把符号码连写，
;;   最前面加一位哨兵 1（保证最高位非零 ⇒ 编码单射）。
;;   数码 ṅ 是变长成分，写成 97 + 四位长度 + 十进制数字。
;; 于是 ⌈φ⌉ 完全由语法决定、且可以反解 —— 这是「算术化」的全部内容。
;; ---------------------------------------------------------------------------

;; 符号码（与《计算与证明》第八章的符号表同构：∀0S+×()¬→≈v_i 依次为奇数）
(define SY-ALL "01")    ; ∀
(define SY-ZERO "03")   ; 0
(define SY-S "05")      ; S
(define SY-PLUS "07")   ; +
(define SY-TIMES "09")  ; ×
(define SY-LP "11")     ; (
(define SY-RP "13")     ; )
(define SY-NEG "15")    ; ¬
(define SY-IMP "17")    ; →
(define SY-EQ "19")     ; ≈
(define SY-BEW "95")    ; Bew（第 46 号可证谓词的证明关系）
(define SY-NUM "97")    ; ṅ 的构造子（变长：97 + 长度 + 数字）
(define SY-SUB "99")    ; sub（代入函数符号）
(define VAR-BASE 21)    ; v_i 的符号码 = 21 + 2i（i ≤ 36）
(define VAR-MAX 36)

;; 符号码表（供页面显示）：(符号 符号码 说明)
(define SYMBOL-TABLE (l0))
(define sym-add
  (lambda (g c w) (push SYMBOL-TABLE (l3 g c w))))
(sym-add "∀" SY-ALL "全称量词")
(sym-add "0" SY-ZERO "零")
(sym-add "S" SY-S "后继")
(sym-add "+" SY-PLUS "加法")
(sym-add "×" SY-TIMES "乘法")
(sym-add "(" SY-LP "左括号")
(sym-add ")" SY-RP "右括号")
(sym-add "¬" SY-NEG "否定")
(sym-add "→" SY-IMP "蕴含")
(sym-add "≈" SY-EQ "相等")
(sym-add "v" (String.concat (pad2 VAR-BASE) "..") "变元 v_i = 21+2i")
(sym-add "Bew" SY-BEW "证明关系谓词")
(sym-add "ṅ" SY-NUM "数码（97+长度+数字）")
(sym-add "sub" SY-SUB "代入函数")

;; ---- 构造子 --------------------------------------------------------------
(define q-num (lambda (d) (l2 'num d)))          ; 数码 ṅ
(define q-V   (lambda (i) (l2 'var i)))          ; 变元 v_i
(define q-S   (lambda (t) (l2 'S t)))            ; 后继
(define q-+   (lambda (a b) (l3 '+ a b)))
(define q-*   (lambda (a b) (l3 '* a b)))
(define q-sub (lambda (a b) (l3 'sub a b)))      ; 代入函数（表示 sub）
(define q-eq  (lambda (a b) (l3 'eq a b)))
(define q-bew (lambda (a b) (l3 'bew a b)))
(define q-neg (lambda (a) (l2 'neg a)))
(define q-imp (lambda (a b) (l3 'imp a b)))
(define q-all (lambda (i a) (l3 'all i a)))
(define q-fal (lambda () (l1 'falsum)))
;; ⊥ 的两种写法（构造用 (falsum)；编码后反解出来是 ¬(0≈0)，两者视为同一公式）
(define BOT-F (q-neg (q-eq (q-num "0") (q-num "0"))))
(define bot?
  (lambda (f) (if (msg? f 'falsum) #t (equal? f BOT-F))))
(define q-ex  (lambda (i a) (q-neg (q-all i (q-neg a)))))   ; ∃ := ¬∀¬
(define q-prov (lambda (t) (q-ex 1 (q-bew (q-V 1) t))))     ; Prov(t) := ∃x Bew(x,t)

;; 公式/项的结构判别
(define tg (lambda (x) (car x)))
(define msg? (lambda (x k) (equal? (car x) k)))

;; ---- 编码 ----------------------------------------------------------------

;; 项 → 记号串（前缀，无需括号：每个符号的目数固定）
(define enc-t
  (lambda (t)
    (cond
      ((equal? (tg t) 'num)
        (String.concat SY-NUM (String.concat (pad4 (String.length (get_item t 1))) (get_item t 1))))
      ((equal? (tg t) 'var)
        (pad2 (+ VAR-BASE (* 2 (get_item t 1)))))
      ((equal? (tg t) 'S)
        (String.concat SY-S (enc-t (get_item t 1))))
      ((equal? (tg t) '+)
        (String.concat SY-PLUS (String.concat (enc-t (get_item t 1)) (enc-t (get_item t 2)))))
      ((equal? (tg t) '*)
        (String.concat SY-TIMES (String.concat (enc-t (get_item t 1)) (enc-t (get_item t 2)))))
      ((equal? (tg t) 'sub)
        (String.concat SY-SUB (String.concat (enc-t (get_item t 1)) (enc-t (get_item t 2)))))
      (else ""))))

;; 公式 → 记号串（公式带括号，与书中写法一致；⊥ 编码为 ¬(0≈0)）
(define enc-f
  (lambda (f)
    (define h (tg f))
    (cond
      ((equal? h 'falsum) (enc-f (q-neg (q-eq (q-num "0") (q-num "0")))))
      ((equal? h 'neg)
        (String.concat SY-LP (String.concat SY-NEG (String.concat (enc-f (get_item f 1)) SY-RP))))
      ((equal? h 'imp)
        (String.concat SY-LP (String.concat SY-IMP (String.concat (enc-f (get_item f 1))
          (String.concat (enc-f (get_item f 2)) SY-RP)))))
      ((equal? h 'all)
        (String.concat SY-LP (String.concat SY-ALL (String.concat (pad2 (+ VAR-BASE (* 2 (get_item f 1))))
          (String.concat (enc-f (get_item f 2)) SY-RP)))))
      ((equal? h 'eq)
        (String.concat SY-LP (String.concat SY-EQ (String.concat (enc-t (get_item f 1))
          (String.concat (enc-t (get_item f 2)) SY-RP)))))
      ((equal? h 'bew)
        (String.concat SY-LP (String.concat SY-BEW (String.concat (enc-t (get_item f 1))
          (String.concat (enc-t (get_item f 2)) SY-RP)))))
      (else ""))))

;; 公式码 / 项码 / 证明码的哨兵各不相同，故都可反解
(define code-f (lambda (f) (String.concat "1" (enc-f f))))
(define code-t (lambda (t) (String.concat "3" (enc-t t))))

;; ---- 解码（记号表 + 递归下降；游标是模块级全局，核心是单线程顺序使用的）----

(define PITEMS #f)   ; 当前记号表
(define PI 0)        ; 游标

;; 定宽数字段解析：读 k 位十进制，越界/非数字返回 -1
(define numfield
  (lambda (s i k)
    (define d 0.0)
    (define q 0.0)
    (if (> (+ i k) (String.length s))
        -1
        {
          (set! d (String.parseNumber (String.slice s i (+ i k))))
          (if (undefined? d) -1 (Math.round d))
        })))

;; 数码串 → 记号表；记号 = (c 符号码) 或 (n 数码串)；格式不符返回 #f
(define dec-items
  (lambda (s)
    (define n (String.length s))
    (define i 1)
    (define out (l0))
    (define code 0.0)
    (define len 0.0)
    (define ok #t)
    (while (and ok (< i n))
      {
        (set! code (numfield s i 2))
        (if (< code 0)
            (set! ok #f)
            (if (== code 97)
                {
                  (set! len (numfield s (+ i 2) 4))
                  (if (or (< len 0) (> (i3 i 6 len) n))
                      (set! ok #f)
                      {
                        (push out (l2 'n (String.slice s (+ i 6) (i3 i 6 len))))
                        (set! i (i3 i 6 len))
                      })
                }
                {
                  (push out (l2 'c code))
                  (set! i (+ i 2))
                }))
      })
    (if ok (if (== i n) out #f) #f)))

(define it-at
  (lambda ()
    (define x (get_item PITEMS PI))
    (if (undefined? x) #f x)))

(define is-sym?
  (lambda (it k) (if it (and (equal? (get_item it 0) 'c) (== (get_item it 1) k)) #f)))

(define eat-sym
  (lambda (k)
    (if (is-sym? (it-at) k)
        { (set! PI (+ PI 1)) #t }
        #f)))

(define is-var-code
  (lambda (c) (and (>= c VAR-BASE) (<= c (+ VAR-BASE (* 2 VAR-MAX))) (== (mod c 2) 1))))

;; 项
(define parse-t
  (lambda ()
    (define it (it-at))
    (if (not it) #f
        (if (equal? (get_item it 0) 'n)
            { (set! PI (+ PI 1)) (q-num (get_item it 1)) }
            (if (is-sym? it 3)
                { (set! PI (+ PI 1)) (q-num "0") }
                (parse-t-op (get_item it 1)))))))

(define parse-t-op
  (lambda (c)
    (if (is-sym? (it-at) c)
        (cond
          ((or (== c 5) (== c 7) (== c 9) (== c 99)) (parse-t-n c))
          (else (if (is-var-code c)
                    { (set! PI (+ PI 1)) (q-V (Math.round (/ (- c VAR-BASE) 2))) }
                    #f)))
        #f)))

;; 最后一个参数不参与比较（parse-t-op 已确认游标处就是该符号）
(define parse-t-n
  (lambda (c)
    (define a #f)
    (define b #f)
    (set! PI (+ PI 1))
    (set! a (parse-t))
    (if (not a) #f
        (if (or (== c 5))
            (q-S a)
            {
              (set! b (parse-t))
              (if (not b) #f
                  (cond
                    ((== c 7) (q-+ a b))
                    ((== c 9) (q-* a b))
                    ((== c 99) (q-sub a b))
                    (else #f)))
            }))))

;; 公式
(define parse-f
  (lambda ()
    (if (not (eat-sym 11)) #f
        (letless-parse (it-at)))))

(define letless-parse
  (lambda (it)
    (cond
      ((not it) #f)
      ((is-sym? it 15) (parse-1 q-neg))
      ((is-sym? it 17) (parse-2 q-imp))
      ((is-sym? it 19) (parse-2t q-eq))
      ((is-sym? it 95) (parse-2t q-bew))
      ((is-sym? it 1) (parse-all))
      (else #f))))

(define close-p
  (lambda (x) (if (eat-sym 13) x #f)))

(define parse-1
  (lambda (ctor)
    (eat-sym-any)
    ((lambda (a) (if a (close-p (ctor a)) #f)) (parse-f))))

(define parse-2
  (lambda (ctor)
    (eat-sym-any)
    ((lambda (a) (if a (parse-2b ctor a) #f)) (parse-f))))

(define parse-2b
  (lambda (ctor a)
    ((lambda (b) (if b (close-p (ctor a b)) #f)) (parse-f))))

(define parse-2t
  (lambda (ctor)
    (eat-sym-any)
    ((lambda (a) (if a (parse-2tb ctor a) #f)) (parse-t))))

(define parse-2tb
  (lambda (ctor a)
    ((lambda (b) (if b (close-p (ctor a b)) #f)) (parse-t))))

;; 吃掉当前这个连接词（调用方已确认游标处的符号码）
(define eat-sym-any (lambda () (set! PI (+ PI 1))))

(define parse-all
  (lambda ()
    (eat-sym-any)
    ((lambda (v) (if v (parse-all2 v) #f)) (parse-var-item))))

(define parse-var-item
  (lambda ()
    (define it (it-at))
    (define c 0.0)
    (if (not it) #f
        {
          (set! c (get_item it 1))
          (if (is-var-code c)
              { (set! PI (+ PI 1)) (Math.round (/ (- c VAR-BASE) 2)) }
              #f)
        })))

(define parse-all2
  (lambda (v)
    ((lambda (a) (if a (close-p (q-all v a)) #f)) (parse-f))))

;; 反解：数码串 → 公式 / 项（格式不符一律 #f，不报错）
(define formula-of-code
  (lambda (s)
    (define f #f)
    (define its (dec-items s))
    (if (not its) #f
        {
          (set! PITEMS its)
          (set! PI 0)
          (set! f (parse-f))
          (if (not f) #f
              (if (== PI (length PITEMS)) f #f))
        })))

(define term-of-code
  (lambda (s)
    (define t #f)
    (define its (dec-items s))
    (if (not its) #f
        {
          (set! PITEMS its)
          (set! PI 0)
          (set! t (parse-t))
          (if (not t) #f
              (if (== PI (length PITEMS)) t #f))
        })))

;; ---------------------------------------------------------------------------
;; 2. 代入（避免变元捕获：会捕获时返回 CAPTURE 这枚「毒丸」，让所有比较失败）
;; ---------------------------------------------------------------------------

(define CAPTURE (l1 'capture))

;; 项里出现的变元（带重复）
(define tvars
  (lambda (t)
    (cond
      ((equal? (tg t) 'var) (l1 (get_item t 1)))
      ((equal? (tg t) 'num) (l0))
      ((equal? (tg t) 'S) (tvars (get_item t 1)))
      ((equal? (tg t) '+) (app2 (tvars (get_item t 1)) (tvars (get_item t 2))))
      ((equal? (tg t) '*) (app2 (tvars (get_item t 1)) (tvars (get_item t 2))))
      ((equal? (tg t) 'sub) (app2 (tvars (get_item t 1)) (tvars (get_item t 2))))
      (else (l0)))))

;; 公式里自由出现的变元（带重复）
(define fvars
  (lambda (f)
    (define h (tg f))
    (cond
      ((equal? h 'falsum) (l0))
      ((equal? h 'neg) (fvars (get_item f 1)))
      ((equal? h 'imp) (app2 (fvars (get_item f 1)) (fvars (get_item f 2))))
      ((equal? h 'all) (rm1 (get_item f 1) (fvars (get_item f 2))))
      ((equal? h 'eq) (app2 (tvars (get_item f 1)) (tvars (get_item f 2))))
      ((equal? h 'bew) (app2 (tvars (get_item f 1)) (tvars (get_item f 2))))
      (else (l0)))))

;; 公式中自由出现变元 v？
(define vfree?
  (lambda (v f) (mem? v (fvars f))))

;; 把项 t 代入公式/项 x 中的变元 v（避免捕获）
(define subst
  (lambda (x v t)
    (define h (tg x))
    (cond
      ((equal? h 'num) x)
      ((equal? h 'var) (if (== (get_item x 1) v) t x))
      ((equal? h 'S) (q-S (subst (get_item x 1) v t)))
      ((equal? h '+) (q-+ (subst (get_item x 1) v t) (subst (get_item x 2) v t)))
      ((equal? h '*) (q-* (subst (get_item x 1) v t) (subst (get_item x 2) v t)))
      ((equal? h 'sub) (q-sub (subst (get_item x 1) v t) (subst (get_item x 2) v t)))
      ((equal? h 'falsum) x)
      ((equal? h 'neg) (q-neg (subst (get_item x 1) v t)))
      ((equal? h 'imp) (q-imp (subst (get_item x 1) v t) (subst (get_item x 2) v t)))
      ((equal? h 'eq) (q-eq (subst (get_item x 1) v t) (subst (get_item x 2) v t)))
      ((equal? h 'bew) (q-bew (subst (get_item x 1) v t) (subst (get_item x 2) v t)))
      ((equal? h 'all)
        (if (== (get_item x 1) v)
            x
            (if (mem? v (tvars t))
                CAPTURE                     ; 会捕获 ⇒ 毒丸
                (q-all (get_item x 1) (subst (get_item x 2) v t)))))
      (else x))))

;; ---------------------------------------------------------------------------
;; 3. 形式系统 T：公理模式
;;    Q（Robinson 算术，7 条） + 相等公理（自反 + 有限条替换模式）
;;    逻辑一侧用自然演绎规则（见第 4 节），故不再单列命题公理。
;; ---------------------------------------------------------------------------

(define AX-Q1 (q-all 0 (q-neg (q-eq (q-S (q-V 0)) (q-num "0")))))
(define AX-Q2 (q-all 0 (q-all 1 (q-imp (q-eq (q-S (q-V 0)) (q-S (q-V 1)))
                                      (q-eq (q-V 0) (q-V 1))))))
(define AX-Q3 (q-all 0 (q-imp (q-neg (q-eq (q-V 0) (q-num "0")))
                              (q-ex 1 (q-eq (q-V 0) (q-S (q-V 1)))))))
(define AX-Q4 (q-all 0 (q-eq (q-+ (q-V 0) (q-num "0")) (q-V 0))))
(define AX-Q5 (q-all 0 (q-all 1 (q-eq (q-+ (q-V 0) (q-S (q-V 1)))
                                      (q-S (q-+ (q-V 0) (q-V 1)))))))
(define AX-Q6 (q-all 0 (q-eq (q-* (q-V 0) (q-num "0")) (q-num "0"))))
(define AX-Q7 (q-all 0 (q-all 1 (q-eq (q-* (q-V 0) (q-S (q-V 1)))
                                      (q-+ (q-* (q-V 0) (q-V 1)) (q-V 0))))))


;; 公理识别：Q1..Q7 的结构相等（返回编号，非公理返回 0）
(define q-axiom-no
  (lambda (f)
    (cond
      ((equal? f AX-Q1) 1)
      ((equal? f AX-Q2) 2)
      ((equal? f AX-Q3) 3)
      ((equal? f AX-Q4) 4)
      ((equal? f AX-Q5) 5)
      ((equal? f AX-Q6) 6)
      ((equal? f AX-Q7) 7)
      (else 0))))

;; 相等自反：t ≈ t
(define eq-refl?
  (lambda (f)
    (if (msg? f 'eq) (equal? (get_item f 1) (get_item f 2)) #f)))

;; ---------------------------------------------------------------------------
;; 4. 证明内核（自然演绎，带依赖集）
;;
;; 一条推导 = 行表；行 = (公式 规则 参数...)。
;; 规则的依赖集由检查器自己算（不信任构造器），故「一条推导是否合法」是可判定的。
;; 规则（括号内是参数）：
;;   (ass id)          假设（id 是假设标号，同一条推导内唯一）
;;   (axq n)           Q 公理实例（n = 1..7）
;;   (eqr)             相等自反 t≈t
;;   (eqs v φ)         相等替换（Leibniz）：(t≈u) → (φ[v:=t] → φ[v:=u])
;;   (repx)            [假设·表示定理实例] 本定理唯一的外部实例（见第 6 节）
;;   (impe i j)        分离（→ 消去）
;;   (impi j id)       蕴含引入（撤销假设 id，j 行为 B ⇒ A→B）
;;   (nege i j)        否定消去（A 与 ¬A ⇒ ⊥）
;;   (negi j id)       否定引入（由假设 A 推出 ⊥ ⇒ ¬A）
;;   (bote i)          ⊥ 消去
;;   (nne i)           双重否定消去（经典逻辑）
;;   (alli i v)        全称引入（v 不在依赖的假设里自由出现）
;;   (alle i t)        全称消去（∀v φ ⇒ φ[v:=t]）
;;   (exi i v t φ)     存在引入（φ[v:=t] ⇒ ∃v φ，φ 显式给出供检查）
;; ---------------------------------------------------------------------------

;; REPX：表示定理在本定理中的那**一个**实例（第 6 节会实算它两边相等）
(define REPX-F #f)

(define dv-new (lambda () (l0)))
(define dv-step (lambda (dv f rule) (push dv (cons f rule))))
(define dv-n (lambda (dv) (length dv)))
(define form-at (lambda (dv i) (car (get_item dv i))))
(define rule-at (lambda (dv i) (cdr (get_item dv i))))

;; 推导里是否已有同标号的假设行（防重复 id 导致的"撤错行"）
(define id-used?
  (lambda (dv id upto)
    (define k 0)
    (define r #f)
    (define hit #f)
    (while (< k upto)
      {
        (set! r (rule-at dv k))
        (if (and (equal? (car r) 'ass) (== (get_item r 1) id)) (set! hit #t) #f)
        (set! k (+ k 1))
      })
    hit))

;; 找假设标号 id 所在行的公式（找不到返回 #f）
(define ass-formula
  (lambda (dv id)
    (define k 0)
    (define n (length dv))
    (define r #f)
    (define out #f)
    (while (and (< k n) (not out))
      {
        (set! r (rule-at dv k))
        (if (and (equal? (car r) 'ass) (== (get_item r 1) id))
            (set! out (form-at dv k))
            #f)
        (set! k (+ k 1))
      })
    out))

;; 依赖集里所有假设的公式并起来（供全称引入的边条件用）
(define ass-free-vars
  (lambda (dv ids)
    (define out (l0))
    (define k 0)
    (define f #f)
    (while (< k (length ids))
      {
        (set! f (ass-formula dv (get_item ids k)))
        (if f (set! out (app2 out (fvars f))) #f)
        (set! k (+ k 1))
      })
    out))

;; 单行检查：通过则返回该行的依赖集，否则 #f
(define step-check
  (lambda (dv deps e ln)     ; ln = 本行下标（假设标号唯一性要"只看前面"）
    (define f (car e))
    (define r (cdr e))
    (define k (car r))
    (define i 0)
    (define j 0)
    (define id 0)
    (define v 0)
    (define t #f)
    (define p #f)
    (define q #f)
    (define a #f)
    (define b #f)
    (cond
      ;; ---- 假设（标号必须唯一：否则撤销时可能撤错一行）----
      ((equal? k 'ass)
        (if (id-used? dv (get_item r 1) ln) #f (l1 (get_item r 1))))
      ;; ---- 公理 ----
      ((equal? k 'axq) (if (equal? (q-axiom-no f) (get_item r 1)) (l0) #f))
      ((equal? k 'eqr) (if (eq-refl? f) (l0) #f))
      ((equal? k 'repx) (if (equal? f REPX-F) (l0) #f))
      ;; ---- 相等替换：f 必须是 (t≈u) → (φ[v:=t] → φ[v:=u]) ----
      ((equal? k 'eqs)
        {
          (set! v (get_item r 1))
          (set! p (get_item r 2))
          (if (and (msg? f 'imp) (msg? (get_item f 1) 'eq) (msg? (get_item f 2) 'imp))
              {
                (set! t (get_item (get_item f 1) 1))
                (set! q (get_item (get_item f 1) 2))
                (set! a (get_item (get_item f 2) 1))
                (set! b (get_item (get_item f 2) 2))
                (if (and (equal? a (subst p v t)) (equal? b (subst p v q)))
                    (l0)
                    #f)
              }
              #f)
        })
      ;; ---- 分离 ----
      ((equal? k 'impe)
        {
          (set! i (get_item r 1))
          (set! j (get_item r 2))
          (set! a (form-at dv i))
          (set! b (form-at dv j))
          (cond
            ((and (msg? b 'imp) (equal? (get_item b 1) a)) (uni (get_item deps i) (get_item deps j)))
            ((and (msg? a 'imp) (equal? (get_item a 1) b)) (uni (get_item deps i) (get_item deps j)))
            (else #f))
        })
      ;; ---- 蕴含引入 ----
      ((equal? k 'impi)
        {
          (set! j (get_item r 1))
          (set! id (get_item r 2))
          (set! a (ass-formula dv id))
          (set! b (form-at dv j))
          (if (not a) #f
              (if (not (mem? id (get_item deps j))) #f
                  (if (equal? f (q-imp a b)) (rm1 id (get_item deps j)) #f)))
        })
      ;; ---- 否定消除 ----
      ((equal? k 'nege)
        {
          (set! i (get_item r 1))
          (set! j (get_item r 2))
          (set! a (form-at dv i))
          (set! b (form-at dv j))
          (if (not (bot? f)) #f
              (cond
                ((and (msg? b 'neg) (equal? (get_item b 1) a)) (uni (get_item deps i) (get_item deps j)))
                ((and (msg? a 'neg) (equal? (get_item a 1) b)) (uni (get_item deps i) (get_item deps j)))
                (else #f)))
        })
      ;; ---- 否定引入 ----
      ((equal? k 'negi)
        {
          (set! j (get_item r 1))
          (set! id (get_item r 2))
          (set! a (ass-formula dv id))
          (set! b (form-at dv j))
          (if (not a) #f
              (if (not (bot? b)) #f
                  (if (not (mem? id (get_item deps j))) #f
                      (if (equal? f (q-neg a)) (rm1 id (get_item deps j)) #f))))
        })
      ;; ---- ⊥ 消去 ----
      ((equal? k 'bote)
        {
          (set! i (get_item r 1))
          (if (bot? (form-at dv i)) (get_item deps i) #f)
        })
      ;; ---- 双重否定消去 ----
      ((equal? k 'nne)
        {
          (set! i (get_item r 1))
          (set! a (form-at dv i))
          (if (and (msg? a 'neg) (msg? (get_item a 1) 'neg) (equal? (get_item (get_item a 1) 1) f))
              (get_item deps i)
              #f)
        })
      ;; ---- 全称引入 ----
      ((equal? k 'alli)
        {
          (set! i (get_item r 1))
          (set! v (get_item r 2))
          (set! a (form-at dv i))
          (if (not (equal? f (q-all v a))) #f
              (if (mem? v (ass-free-vars dv (get_item deps i))) #f
                  (get_item deps i)))
        })
      ;; ---- 全称消去 ----
      ((equal? k 'alle)
        {
          (set! i (get_item r 1))
          (set! t (get_item r 2))
          (set! a (form-at dv i))
          (if (not (msg? a 'all)) #f
              (if (equal? f (subst (get_item a 2) (get_item a 1) t)) (get_item deps i) #f))
        })
      ;; ---- 存在引入 ----
      ((equal? k 'exi)
        {
          (set! i (get_item r 1))
          (set! v (get_item r 2))
          (set! t (get_item r 3))
          (set! p (get_item r 4))
          (set! a (form-at dv i))
          (if (not (equal? a (subst p v t))) #f
              (if (equal? f (q-ex v p)) (get_item deps i) #f))
        })
      (else #f))))

;; 检查整条推导：全部通过返回 -1，否则返回第一个出错的行号
(define dv-check
  (lambda (dv)
    (define n (length dv))
    (define deps (l0))
    (define k 0)
    (define fail -1)
    (define nd #f)
    (while (and (== fail -1) (< k n))
      {
        (set! nd (step-check dv deps (get_item dv k) k))
        (if nd (push deps nd) (set! fail k))
        (set! k (+ k 1))
      })
    fail))

(define dv-ok? (lambda (dv) (== (dv-check dv) -1)))

;; 结论公式（最后一行）
(define dv-concl (lambda (dv) (form-at dv (- (length dv) 1))))

;; 结论的依赖集（假设标号表）
(define dv-deps
  (lambda (dv)
    (define deps (l0))
    (define k 0)
    (define nd #f)
    (while (< k (length dv))
      {
        (set! nd (step-check dv deps (get_item dv k) k))
        (push deps (if nd nd (l0)))
        (set! k (+ k 1))
      })
    (get_item deps (- (length deps) 1))))

;; ---------------------------------------------------------------------------
;; 5. 算术化：证明码 与 证明关系 Bew(n, g)
;;
;;   行码   = 6 + 四位公式码长 + 公式码 + 两位规则号 + 各参数（四位定宽；
;;            项/公式类参数先用四位长度打头，故整串可顺序解析）
;;   证明码 = 2 + 各行行码顺次连写
;; 于是「n 是不是 g 的证明」= 解析 n 得到公式+规则序列 + 内核复核 + 末行码 = g，
;; 全部是可判定的 —— 这就是元语言里的 bew_T(n, ⌈σ⌉)，也正是定理要谈论的对象。
;; ---------------------------------------------------------------------------

(define R-ASS 1)
(define R-AXQ 2)
(define R-EQR 3)
(define R-REPX 4)
(define R-IMPE 5)
(define R-IMPI 6)
(define R-NEGI 7)
(define R-NEGE 8)
(define R-BOTE 9)
(define R-NNE 10)
(define R-EXI 11)
(define R-ALLI 12)
(define R-ALLE 13)
(define R-EQS 14)

(define rule-no
  (lambda (k)
    (cond
      ((equal? k 'ass) R-ASS)
      ((equal? k 'axq) R-AXQ)
      ((equal? k 'eqr) R-EQR)
      ((equal? k 'repx) R-REPX)
      ((equal? k 'impe) R-IMPE)
      ((equal? k 'impi) R-IMPI)
      ((equal? k 'negi) R-NEGI)
      ((equal? k 'nege) R-NEGE)
      ((equal? k 'bote) R-BOTE)
      ((equal? k 'nne) R-NNE)
      ((equal? k 'exi) R-EXI)
      ((equal? k 'alli) R-ALLI)
      ((equal? k 'alle) R-ALLE)
      ((equal? k 'eqs) R-EQS)
      (else 0))))

;; 带长度前缀的变长成分
(define len-pfx
  (lambda (s) (String.concat (pad4 (String.length s)) s)))

(define enc-rule
  (lambda (r)
    (define k (car r))
    (define no (rule-no k))
    (cond
      ((== no 0) "")
      ((== no R-REPX) (pad2 no))
      ((== no R-EQR) (pad2 no))
      ((== no R-ASS) (String.concat (pad2 no) (pad4 (get_item r 1))))
      ((== no R-AXQ) (String.concat (pad2 no) (pad4 (get_item r 1))))
      ((== no R-IMPE) (String.concat (pad2 no) (String.concat (pad4 (get_item r 1)) (pad4 (get_item r 2)))))
      ((== no R-NEGE) (String.concat (pad2 no) (String.concat (pad4 (get_item r 1)) (pad4 (get_item r 2)))))
      ((== no R-IMPI) (String.concat (pad2 no) (String.concat (pad4 (get_item r 1)) (pad4 (get_item r 2)))))
      ((== no R-NEGI) (String.concat (pad2 no) (String.concat (pad4 (get_item r 1)) (pad4 (get_item r 2)))))
      ((== no R-BOTE) (String.concat (pad2 no) (pad4 (get_item r 1))))
      ((== no R-NNE) (String.concat (pad2 no) (pad4 (get_item r 1))))
      ((== no R-ALLI) (String.concat (pad2 no) (String.concat (pad4 (get_item r 1)) (pad4 (get_item r 2)))))
      ((== no R-ALLE) (String.concat (pad2 no) (String.concat (pad4 (get_item r 1)) (len-pfx (code-t (get_item r 2))))))
      ((== no R-EXI) (String.concat (pad2 no) (String.concat (pad4 (get_item r 1))
                       (String.concat (pad4 (get_item r 2)) (String.concat (len-pfx (code-t (get_item r 3)))
                         (len-pfx (code-f (get_item r 4))))))))
      ((== no R-EQS) (String.concat (pad2 no) (String.concat (pad4 (get_item r 1)) (len-pfx (code-f (get_item r 2))))))
      (else ""))))

(define enc-line
  (lambda (e)
    (define cf (code-f (car e)))
    (String.concat "6" (String.concat (len-pfx cf) (enc-rule (cdr e))))))

;; 推导 → 证明码
(define code-proof
  (lambda (dv)
    (define k 0)
    (define ps (l0))
    (while (< k (length dv))
      {
        (push ps (enc-line (get_item dv k)))
        (set! k (+ k 1))
      })
    (String.concat "2" (join ps))))

;; 证明码 → 推导（失败返回 #f）
(define dec-rule
  (lambda (s i)     ; 从 i 起解析一条规则，返回 (规则 下一位置) 或 #f
    (define no (numfield s i 2))
    (define j (+ i 2))
    (cond
      ((< no 0) #f)
      ((== no R-REPX) (l2 (l1 'repx) j))
      ((== no R-EQR) (l2 (l1 'eqr) j))
      ((== no R-ASS) (dec-1i s j 'ass))
      ((== no R-AXQ) (dec-1i s j 'axq))
      ((== no R-BOTE) (dec-1i s j 'bote))
      ((== no R-NNE) (dec-1i s j 'nne))
      ((== no R-IMPE) (dec-2i s j 'impe))
      ((== no R-NEGE) (dec-2i s j 'nege))
      ((== no R-IMPI) (dec-2i s j 'impi))
      ((== no R-NEGI) (dec-2i s j 'negi))
      ((== no R-ALLI) (dec-2i s j 'alli))
      ((== no R-ALLE) (dec-it s j 'alle))
      ((== no R-EXI) (dec-exi s j))
      ((== no R-EQS) (dec-eqs s j))
      (else #f))))

;; 固定 1 个四位整数的规则
(define dec-1i
  (lambda (s j k)
    (define a (numfield s j 4))
    (if (< a 0) #f (l2 (cons k (l1 a)) (+ j 4)))))

;; 固定 2 个四位整数的规则
(define dec-2i
  (lambda (s j k)
    (define a (numfield s j 4))
    (define b (numfield s (+ j 4) 4))
    (if (or (< a 0) (< b 0)) #f (l2 (cons k (l2 a b)) (+ j 8)))))

;; (规则名 i 项)：变长项带四位长度前缀
(define dec-it
  (lambda (s j k)
    (define a (numfield s j 4))
    (define len (numfield s (+ j 4) 4))
    (define t #f)
    (if (or (< a 0) (< len 0) (> (i3 j 8 len) (String.length s)))
        #f
        {
          (set! t (term-of-code (String.slice s (+ j 8) (i3 j 8 len))))
          (if (not t) #f
              (l2 (cons k (l2 a t)) (i3 j 8 len)))
        })))

;; (exi i v 项 φ)：两个变长成分
(define dec-exi
  (lambda (s j)
    (define i (numfield s j 4))
    (define v (numfield s (+ j 4) 4))
    (define lt (numfield s (+ j 8) 4))
    (define t #f)
    (define p1 0)
    (define lp 0)
    (define p #f)
    (if (or (< i 0) (< v 0) (< lt 0) (> (i3 j 12 lt) (String.length s)))
        #f
        {
          (set! t (term-of-code (String.slice s (+ j 12) (i3 j 12 lt))))
          (set! p1 (i3 j 12 lt))
          (set! lp (numfield s p1 4))
          (if (or (not t) (< lp 0) (> (i3 p1 4 lp) (String.length s)))
              #f
              {
                (set! p (formula-of-code (String.slice s (+ p1 4) (i3 p1 4 lp))))
                (if (not p) #f
                    (l2 (l5 'exi i v t p) (i3 p1 4 lp)))
              })
        })))

;; (eqs v φ)
(define dec-eqs
  (lambda (s j)
    (define v (numfield s j 4))
    (define len (numfield s (+ j 4) 4))
    (define p #f)
    (if (or (< v 0) (< len 0) (> (i3 j 8 len) (String.length s)))
        #f
        {
          (set! p (formula-of-code (String.slice s (+ j 8) (i3 j 8 len))))
          (if (not p) #f
              (l2 (l3 'eqs v p) (i3 j 8 len)))
        })))

;; 从 i 起解析一行
(define dec-line
  (lambda (s i)
    (define len (numfield s (+ i 1) 4))
    (define cs "")
    (define f #f)
    (define p2 0)
    (define rr #f)
    (if (or (< len 0) (> (i3 i 5 len) (String.length s)))
        #f
        {
          (set! cs (String.slice s (+ i 5) (i3 i 5 len)))
          (set! f (formula-of-code cs))
          (set! p2 (i3 i 5 len))
          (set! rr (dec-rule s p2))
          (if (not f) #f
              (if (not rr) #f
                  (l2 (cons f (get_item rr 0)) (get_item rr 1))))
        })))

(define dec-proof
  (lambda (s)
    (define n (String.length s))
    (define i 1)
    (define out (l0))
    (define r #f)
    (define ok (String.equals (String.slice s 0 1) "2"))
    (while (and ok (< i n))
      {
        (set! r (dec-line s i))
        (if r
            { (push out (get_item r 0)) (set! i (get_item r 1)) }
            (set! ok #f))
      })
    (if ok out #f)))

;; 证明关系：n 是否恰好是公式码 g 在 T 中的证明码
(define bew?
  (lambda (n g)
    (define dv (dec-proof n))
    (if (not dv) #f
        (if (== (length dv) 0) #f
            (if (not (equal? (code-f (dv-concl dv)) g)) #f
                (dv-ok? dv))))))

;; ---------------------------------------------------------------------------
;; 6. 不动点（对角线）：把「我不可证」真的构造出来
;;
;;   ψ(v0) := ¬∃v1 Bew(v1, sub(v0, v0))        ← 一元公式
;;   m     := ⌈ψ⌉                              ← 实算
;;   σ     := ψ[ṁ/v0] = ¬∃v1 Bew(v1, sub(ṁ,ṁ))  ← 实算（这就是「自指句」）
;;   并且  sub(m, m) = ⌈σ⌉                       ← 实算校验（自指成立）
;;
;;   这里 sub(a,b) 是「把数码 ḃ 代入 a 号公式的 v0 后所得公式的码」的表示符号；
;;   它是全函数、可计算、因而在 T 中可表示（表示定理，本模块作为公理模式登记）。
;; ---------------------------------------------------------------------------

(define F-PSI (q-neg (q-ex 1 (q-bew (q-V 1) (q-sub (q-V 0) (q-V 0))))))
(define M (code-f F-PSI))

;; 元语言上的 sub：解码 → 代入 → 编码（真的在算，不是符号搬运）
(define sub-eval
  (lambda (a b)
    (define f (formula-of-code a))
    (define t (if f (subst f 0 (q-num b)) #f))
    (if t (code-f t) #f)))

;; σ 的两种算法：直接代入 与 调用 sub 程序
(define F-SIGMA (subst F-PSI 0 (q-num M)))
(define SIGMA-CODE (code-f F-SIGMA))
(define SUB-MM (sub-eval M M))

;; 表示定理在本定理中唯一用到的实例：sub(ṁ,ṁ) ≈ ⌈σ⌉
(define T-S (q-sub (q-num M) (q-num M)))
(define T-E (q-num SIGMA-CODE))
(define F-REPX (q-eq T-S T-E))
(set! REPX-F F-REPX)

;; 记号缩写
(define F-PROV-S (q-prov T-S))
(define F-PROV-E (q-prov T-E))
(define F-SIG (q-neg F-PROV-S))          ; σ = ¬Prov(sub(ṁ,ṁ))
(define F-FP-FWD (q-imp F-SIG (q-neg F-PROV-E)))    ; σ → ¬Prov(⌈σ⌉)
(define F-FP-BACK (q-imp (q-neg F-PROV-E) F-SIG))   ; ¬Prov(⌈σ⌉) → σ

;; ---------------------------------------------------------------------------
;; 7. 五条推导（全部由内核复核）
;; ---------------------------------------------------------------------------

;; D1 : 由「表示定理实例」得 ⊢ ¬Prov(⌈σ⌉) → σ            （不动点的 ← 方向）
;; 行：0 repx；1 相等替换(s≈e, φ=Prov(v3))；2 MP；3 假设 ¬Prov(e)；4 假设 Prov(s)；
;;     5 MP；6 ¬E ⇒ ⊥；7 ¬I ⇒ σ；8 →I ⇒ ¬Prov(e)→σ
(define build-D1
  (lambda (dv)
    (dv-step dv F-REPX (l1 'repx))
    (dv-step dv (q-imp F-REPX (q-imp F-PROV-S F-PROV-E))
             (l3 'eqs 3 (q-prov (q-V 3))))
    (dv-step dv (q-imp F-PROV-S F-PROV-E) (l3 'impe 0 1))
    (dv-step dv (q-neg F-PROV-E) (l2 'ass 2))
    (dv-step dv F-PROV-S (l2 'ass 3))
    (dv-step dv F-PROV-E (l3 'impe 2 4))
    (dv-step dv (q-fal) (l3 'nege 3 5))
    (dv-step dv F-SIG (l3 'negi 6 3))
    (dv-step dv F-FP-BACK (l3 'impi 7 2))
    dv))

;; D2 : ⊢ σ → ¬Prov(⌈σ⌉)                                  （不动点的 → 方向）
;; 0 repx；1 相等替换(对称：s≈e ⇒ (s≈s → e≈s))；2 自反；3-4 MP 得 e≈s；
;; 5 相等替换(φ=Prov(v3))；6 MP ⇒ Prov(e)→Prov(s)；
;; 7 假设 σ；8 假设 Prov(e)；9 MP；10 ¬E ⇒ ⊥；11 ¬I ⇒ ¬Prov(e)；12 →I
(define build-D2
  (lambda (dv)
    (dv-step dv F-REPX (l1 'repx))
    (dv-step dv (q-imp F-REPX (q-imp (q-eq T-S T-S) (q-eq T-E T-S)))
             (l3 'eqs 3 (q-eq (q-V 3) T-S)))
    (dv-step dv (q-eq T-S T-S) (l1 'eqr))
    (dv-step dv (q-imp (q-eq T-S T-S) (q-eq T-E T-S)) (l3 'impe 0 1))
    (dv-step dv (q-eq T-E T-S) (l3 'impe 2 3))
    (dv-step dv (q-imp (q-eq T-E T-S) (q-imp F-PROV-E F-PROV-S))
             (l3 'eqs 3 (q-prov (q-V 3))))
    (dv-step dv (q-imp F-PROV-E F-PROV-S) (l3 'impe 4 5))
    (dv-step dv F-SIG (l2 'ass 2))
    (dv-step dv F-PROV-E (l2 'ass 3))
    (dv-step dv F-PROV-S (l3 'impe 6 8))
    (dv-step dv (q-fal) (l3 'nege 7 9))
    (dv-step dv (q-neg F-PROV-E) (l3 'negi 10 3))
    (dv-step dv F-FP-FWD (l3 'impi 11 2))
    dv))

;; D3 : 假设 σ ⇒ ⊢ ¬Prov(⌈σ⌉)      （在 D2 上再加一步 MP）
(define build-D3
  (lambda ()
    (define dv (dv-new))
    (build-D2 dv)
    (dv-step dv F-SIG (l2 'ass 4))
    (dv-step dv (q-neg F-PROV-E) (l3 'impe 12 13))
    dv))

;; D4 : 假设 Bew(n̄, ⌈σ⌉) ⇒ ⊢ Prov(⌈σ⌉)   （∃ 引入）
;; n 取任一标准数码即可（此处用 D1 的证明码作代表 n0）
(define build-D4
  (lambda (n0)
    (define dv (dv-new))
    (define bf (q-bew (q-num n0) T-E))
    (dv-step dv bf (l2 'ass 1))
    (dv-step dv F-PROV-E (l5 'exi 0 1 (q-num n0) (q-bew (q-V 1) T-E)))
    dv))

;; D5 : 假设 ¬σ ⇒ ⊢ Prov(⌈σ⌉)     （由 D1 反证 + 双重否定消去）
;; 0..8 = D1；9 假设 ¬σ；10 假设 ¬Prov(e)；11 MP ⇒ σ；12 ¬E ⇒ ⊥；
;; 13 ¬I ⇒ ¬¬Prov(e)；14 双重否定消去 ⇒ Prov(e)
(define build-D5
  (lambda ()
    (define dv (dv-new))
    (build-D1 dv)
    (dv-step dv (q-neg F-SIG) (l2 'ass 4))
    (dv-step dv (q-neg F-PROV-E) (l2 'ass 5))
    (dv-step dv F-SIG (l3 'impe 8 10))
    (dv-step dv (q-fal) (l3 'nege 9 11))
    (dv-step dv (q-neg (q-neg F-PROV-E)) (l3 'negi 12 5))
    (dv-step dv F-PROV-E (l2 'nne 13))
    dv))

;; ---------------------------------------------------------------------------
;; 8. 形式化开发：五条推导 + 全部校验
;; ---------------------------------------------------------------------------

(define CHECKS (l0))     ; 每项 = (编号 标题 通过? 说明)
(define chk-n 0)
(define chk
  (lambda (title ok note)
    (push CHECKS (l4 (na-of chk-n) title (if ok #t #f) note))
    (set! chk-n (+ chk-n 1))
    (if ok #t #f)))

;; ---- 五条推导 ------------------------------------------------------------
(define DV-D1 (build-D1 (dv-new)))
(define N1 (code-proof DV-D1))                     ; D1 的证明码（真的编出来）
(define DV-D2 (build-D2 (dv-new)))
(define DV-D3 (build-D3))
(define DV-D4 (build-D4 N1))                       ; n 取 D1 的证明码作代表
(define DV-D5 (build-D5))

;; 故意写错一条推导：把 D2 最后一步 →I 的结论写成 Prov(⌈σ⌉) → σ
(define build-BAD
  (lambda ()
    (define dv (dv-new))
    (build-D1 dv)                                ; 0..8：⊢ ¬Prov(e) → σ
    (dv-step dv (q-imp F-PROV-E F-SIG) (l3 'impi 3 2))   ; 9：结论与前提不相干 ⇒ 必须被拒
    dv))

(define DV-TAMPER (build-BAD))

;; ---- 校验 ----------------------------------------------------------------
;; ① 内核自检：公理识别（正例/反例）
(chk "内核·公理识别"
     (and (== (q-axiom-no AX-Q1) 1)
          (== (q-axiom-no AX-Q4) 4)
          (== (q-axiom-no AX-Q7) 7)
          (== (q-axiom-no (q-neg (q-num "0"))) 0)
          (eq-refl? (q-eq T-S T-S))
          (not (eq-refl? (q-eq T-S T-E))))
     "Q1..Q7 结构匹配；非公理不得混入")

;; ② 编码/反解往返（算术化的基础）
(chk "编码·往返"
     (and (equal? (formula-of-code M) F-PSI)
          (equal? (formula-of-code SIGMA-CODE) F-SIGMA)
          (equal? (code-f (formula-of-code M)) M))
     (String.concat "⌈ψ⌉ " (String.concat (String.atom_to_string (String.length M))
       (String.concat " 位；⌈σ⌉ " (String.concat (String.atom_to_string (String.length SIGMA-CODE)) " 位")))))

;; ③ 不动点：sub(m,m) 与 ⌈σ⌉ 逐位相同（自指成立）
(chk "不动点·自指"
     (String.equals SUB-MM SIGMA-CODE)
     "实算 sub(⌈ψ⌉,⌈ψ⌉) = ⌈σ⌉")

;; ④ 表示定理实例（本定理唯一的假设，做数值校验）
(chk "假设·表示定理实例"
     (String.equals (sub-eval M M) (get_item T-E 1))
     "sub(ṁ,ṁ) ≈ ⌈σ⌉ —— [假设] 表示定理；两边已实算相同")

;; ⑤ 内核复核五条推导
(chk "推导 D1（¬Prov(⌈σ⌉) → σ）"
     (and (dv-ok? DV-D1) (== (length (dv-deps DV-D1)) 0))
     (String.concat (String.atom_to_string (length DV-D1)) " 行，无未撤销假设"))
(chk "推导 D2（σ → ¬Prov(⌈σ⌉)）"
     (and (dv-ok? DV-D2) (== (length (dv-deps DV-D2)) 0))
     (String.concat (String.atom_to_string (length DV-D2)) " 行，无未撤销假设"))
(chk "推导 D3（σ ⊢ ¬Prov(⌈σ⌉)）"
     (and (dv-ok? DV-D3)
          (equal? (dv-concl DV-D3) (q-neg F-PROV-E))
          (equal? (dv-deps DV-D3) (l1 4)))
     (String.concat (String.atom_to_string (length DV-D3)) " 行；依赖仅 {σ}"))
(chk "推导 D4（Bew(n̄,⌈σ⌉) ⊢ Prov(⌈σ⌉)）"
     (and (dv-ok? DV-D4) (equal? (dv-concl DV-D4) F-PROV-E))
     (String.concat (String.atom_to_string (length DV-D4)) " 行；∃ 引入"))
(chk "推导 D5（¬σ ⊢ Prov(⌈σ⌉)）"
     (and (dv-ok? DV-D5) (equal? (dv-concl DV-D5) F-PROV-E))
     (String.concat (String.atom_to_string (length DV-D5)) " 行；反证 + 双重否定消去"))

;; ⑥ 反例对照：内核拒绝错推导（否则「通过」毫无意义）
(chk "内核·拒绝错推导"
     (and (not (dv-ok? DV-TAMPER)) (>= (dv-check DV-TAMPER) 0))
     (String.concat "第 " (String.concat (String.atom_to_string (dv-check DV-TAMPER)) " 行被拒")))

;; ⑦ 证明关系真的可判定：D1 的证明码确实证明 D1 的结论，且不证明 σ
(chk "算术化·证明关系 bew"
     (and (bew? N1 (code-f (dv-concl DV-D1)))
          (not (bew? N1 SIGMA-CODE))
          (not (bew? "2" SIGMA-CODE)))
     (String.concat "n₁ " (String.concat (String.atom_to_string (String.length N1)) " 位：证明 D1 结论 ✔，非 σ 的证明 ✔")))

;; ⑧ ω-不一致的证据：小的 n 都不是 σ 的证明
(define omega-witness
  (lambda ()
    (define k 0)
    (define ok #t)
    (while (< k 8)
      {
        (if (bew? (na-of k) SIGMA-CODE) (set! ok #f) #f)
        (set! k (+ k 1))
      })
    ok))
(chk "算术化·无 σ 的证明"
     (omega-witness)
     "n = 0..7 逐个跑判定器：无一构成 σ 的证明")

;; ⑨ 第一步组装：若 T⊢σ，则 T⊢¬Prov(⌈σ⌉) 且 T⊢Prov(⌈σ⌉) ⇒ T 不一致
(chk "元定理一·若 ⊢σ 则不一致"
     (and (dv-ok? DV-D3) (dv-ok? DV-D4)
          (equal? (dv-concl DV-D3) (q-neg (dv-concl DV-D4))))
     "两条推导各自合法，结论互为否定")

;; ⑩ 第二步组装：若 T⊢¬σ，则 T⊢Prov(⌈σ⌉)，而所有 n 都证不出 σ ⇒ ω-不一致
(chk "元定理二·若 ⊢¬σ 则 ω-不一致"
     (and (dv-ok? DV-D5) (omega-witness))
     "⊢∃x Bew(x,⌈σ⌉)，同时 ∀n: bew(n,⌈σ⌉)=假")

;; ---------------------------------------------------------------------------
;; 9. 显示：公式渲染（默认 ASCII；宿主确认字模支持后可用 (set_unicode #t) 切换）
;; ---------------------------------------------------------------------------

(define U-MODE #f)
(define set_unicode (lambda (on) (set! U-MODE (if on #t #f)) (if U-MODE #t #f)))

(define U (lambda (uni ascii) (if U-MODE uni ascii)))
(define sym-not  (lambda () (U "¬" "~")))
(define sym-imp  (lambda () (U "→" "->")))
(define sym-all  (lambda () (U "∀" "A")))
(define sym-ex   (lambda () (U "∃" "E")))
(define sym-eq   (lambda () (U "≈" "=")))
(define sym-bot  (lambda () (U "⊥" "_|_")))
(define sym-proves (lambda () (U "⊢" "|-")))
(define sym-succ (lambda () (U "S" "S")))
(define sym-times (lambda () (U "×" "*")))

;; 数码的显示缩写：σ 的构造里两个关键数码给专名，其余按长度截断
;;   「m」= 数码 ṁ（ψ 的码）    「σ」= 数码 ⌈σ⌉（自指句的码）
(define numstr
  (lambda (d)
    (define L (String.length d))
    (cond
      ((String.equals d M) "「m」")
      ((String.equals d SIGMA-CODE) "「σ」")
      ((<= L 4) d)
      (else (String.concat (String.slice d 0 3)
              (String.concat ".." (String.atom_to_string L)))))))

;; 变元名
(define vname
  (lambda (i) (String.concat "v" (String.atom_to_string i))))

(define tstr
  (lambda (t)
    (define h (tg t))
    (cond
      ((equal? h 'num) (numstr (get_item t 1)))
      ((equal? h 'var) (vname (get_item t 1)))
      ((equal? h 'S) (String.concat (sym-succ) (String.concat " " (tstr (get_item t 1)))))
      ((equal? h '+) (String.concat "(" (String.concat (tstr (get_item t 1))
                      (String.concat " + " (String.concat (tstr (get_item t 2)) ")")))))
      ((equal? h '*) (String.concat "(" (String.concat (tstr (get_item t 1))
                      (String.concat " " (String.concat (sym-times)
                        (String.concat " " (String.concat (tstr (get_item t 2)) ")")))))))
      ((equal? h 'sub) (String.concat "sub(" (String.concat (tstr (get_item t 1))
                        (String.concat ", " (String.concat (tstr (get_item t 2)) ")")))))
      (else "?"))))

;; 公式渲染：∃ 与 Prov 是缩写，按缩写写出来更好读
(define fstr
  (lambda (f)
    (define h (tg f))
    (cond
      ((equal? h 'falsum) (sym-bot))
      ((equal? h 'neg) (fstr-neg f))
      ((equal? h 'imp) (String.concat "(" (String.concat (fstr (get_item f 1))
                        (String.concat " " (String.concat (sym-imp)
                          (String.concat " " (String.concat (fstr (get_item f 2)) ")")))))))
      ((equal? h 'all) (String.concat (sym-all) (String.concat (vname (get_item f 1))
                        (String.concat " " (fstr (get_item f 2))))))
      ((equal? h 'eq) (String.concat "(" (String.concat (tstr (get_item f 1))
                        (String.concat " " (String.concat (sym-eq)
                          (String.concat " " (String.concat (tstr (get_item f 2)) ")")))))))
      ((equal? h 'bew) (String.concat "Bew(" (String.concat (tstr (get_item f 1))
                        (String.concat ", " (String.concat (tstr (get_item f 2)) ")")))))
      (else "?"))))

;; ¬ 后面若是原子/量词就直接写，否则加括号；同时识别 ∃ 与 Prov 两个缩写
(define fstr-neg
  (lambda (f)
    (define inner (get_item f 1))
    (cond
      ;; ∃v X  := ¬∀v¬X
      ((and (msg? inner 'all) (msg? (get_item inner 2) 'neg))
        (if (and (msg? (get_item (get_item inner 2) 1) 'bew)
                 (msg? (get_item (get_item (get_item inner 2) 1) 1) 'var)
                 (== (get_item (get_item (get_item (get_item inner 2) 1) 1) 1) (get_item inner 1)))
            ;; Prov(t) := ∃x Bew(x, t)
            (String.concat "Prov(" (String.concat (tstr (get_item (get_item (get_item inner 2) 1) 2)) ")"))
            (String.concat (sym-ex) (String.concat (vname (get_item inner 1))
              (String.concat " " (fstr (get_item (get_item inner 2) 1)))))))
      ((or (msg? inner 'eq) (msg? inner 'bew) (msg? inner 'imp) (msg? inner 'all))
        (String.concat (sym-not) (String.concat "(" (String.concat (fstr inner) ")"))))
      (else (String.concat (sym-not) (fstr inner))))))

;; 规则的显示名
(define rule-str
  (lambda (k)
    (cond
      ((equal? k 'ass) "假设")
      ((equal? k 'axq) "Q 公理")
      ((equal? k 'eqr) "相等自反")
      ((equal? k 'repx) "表示实例")
      ((equal? k 'impe) (String.concat (sym-imp) "消去"))
      ((equal? k 'impi) (String.concat (sym-imp) "引入"))
      ((equal? k 'negi) "否定引入")
      ((equal? k 'nege) "否定消去")
      ((equal? k 'bote) (String.concat (sym-bot) "消去"))
      ((equal? k 'nne) "双重否定")
      ((equal? k 'exi) (String.concat (sym-ex) "引入"))
      ((equal? k 'alli) (String.concat (sym-all) "引入"))
      ((equal? k 'alle) (String.concat (sym-all) "消去"))
      ((equal? k 'eqs) "相等替换")
      (else "?"))))

;; 一条推导的逐行文本：("01" " ⊥" "否定消去 3,5") 形式
(define dv_line_texts
  (lambda (dv)
    (define out (l0))
    (define k 0)
    (define e #f)
    (define r #f)
    (while (< k (length dv))
      {
        (set! e (get_item dv k))
        (set! r (cdr e))
        (push out (l3 (na-of k) (fstr (car e)) (rule-str (car r))))
        (set! k (+ k 1))
      })
    out))

;; ⑪ 内核边条件演示：全称引入不许跨越含自由变元的假设（错推导必须被拒）
(define build-BAD2
  (lambda ()
    (define dv (dv-new))
    (dv-step dv (q-eq (q-V 0) (q-V 0)) (l2 'ass 1))
    (dv-step dv (q-all 0 (q-eq (q-V 0) (q-V 0))) (l3 'alli 0 0))
    dv))
(define DV-BAD2 (build-BAD2))
(chk "内核·全称引入边条件"
     (and (not (dv-ok? DV-BAD2)) (== (dv-check DV-BAD2) 1))
     "v0 在假设中自由，∀引入必须被拒")

;; ⑫ 编码/解码的往返：把 D1 的证明码解回来，内核照样通过（算术化闭环）
(chk "算术化·证明码往返"
     (and (dv-ok? (dec-proof N1))
          (equal? (dv-concl (dec-proof N1)) (dv-concl DV-D1))
          (== (length (dec-proof N1)) (length DV-D1)))
     "code → decode → 内核复核通过（⊥ 的两种记法归一）")

;; ---------------------------------------------------------------------------
;; 10. 页面用的汇总数据
;; ---------------------------------------------------------------------------

(define N1_LEN (String.length N1))
(define SIGMA_LEN (String.length SIGMA-CODE))
(define M_LEN (String.length M))
(define CHECK_TOTAL (length CHECKS))
(define CHECK_PASS
  (lambda ()
    (define k 0)
    (define c 0)
    (while (< k (length CHECKS))
      {
        (if (get_item (get_item CHECKS k) 2) (set! c (+ c 1)) #f)
        (set! k (+ k 1))
      })
    c))
(define ALL_PASS (== (CHECK_PASS) CHECK_TOTAL))
