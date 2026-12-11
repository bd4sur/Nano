;@id=calculator
;@title=计算器
;@version=2026-12-11
;; ============================================================================
;; 触屏计算器（Touch Calculator）—— Nano「灵机应用程序」Scheme App
;;
;; 组成：
;;   · app/lib/infix.scm —— 中缀表达式**解析器**（lexer + parser + eval），
;;     逐字取自上游 Animac 回归用例 test/calculator.scm（仅改 import 路径、
;;     加固 eval 的失效路径、新增 validate/calc、并把算子接到数值塔，见该文件头注释）；
;;   · app/lib/numtower.scm —— **数值塔**（精确整数 ⊂ 精确分数 ⊂ 浮点），
;;     底层是 app/lib/bigint.scm（十进制大整数 + FFT 卷积乘法）；
;;   · 本文件 —— 计算器界面：键位布局、计算历史、触屏交互。**不实现任何表达式
;;     语法**，一切求值都走 app/lib/infix.scm（parse 与 eval 的唯一来源）。
;;
;; 功能：
;;   · 中缀输入：数字/小数点/四则/乘方 ^/取余 %/括号，一元负号，自动补右括号；
;;   · 函数：sin cos tan log exp sqrt（√ 键插入 "sqrt("），π 键插入数值常量；
;;   · **精确算术**（与常见掌上计算器不同的地方）：数字字面量与 + - * / % ^ 全程
;;     走数值塔，只要操作数精确，结果就精确——
;;       "1÷3" 得 1/3（而不是 0.333333），“1÷3+1÷6” 得 1/2， "0.1+0.2" 得 0.3；
;;       大整数不再溢出（wasm32 的原生整数只有 27 位！），“123456789×987654321”
;;       得 121932631112635269，“2^100” 得 31 位整数（显示为 1.26765e+30，
;;       完整值留在 Ans/续算里）；完全平方数的 sqrt 精确（sqrt(4÷9) → 2/3）。
;;     只有超越函数（sin/cos/tan/exp/log、非完全平方开方、非整数指数）才落浮点。
;;     显示规则：能写成不长的小数就写小数（0.125、0.3），否则写既约分数
;;     （1/3、22/7）；十进制位数过多时用科学计数法（由整数运算生成，
;;     与宿主浮点精度无关）。
;;   · Ans 键复用上次结果；AC 全清、DEL 退格（可长按连删）；
;;   · **计算历史**：显示区上 5 行为最近 5 次计算（先进先出、仅内存、不落盘、
;;     不持久化），最下一整行是**当前计算**（高亮条 + 亮字），输入过程中实时预览；
;;   · "=" 提交：把自动补齐括号后的表达式定稿、缓存结果供 Ans、置「可续算」态
;;     （随后按数字键用结果开新表达式，按运算符键则在结果上继续算）。
;;
;; 界面（**任意逻辑分辨率 / 任意字号**，键为矩形、无圆角；结果与历史均为正文字号
;; 文本，不使用数码管）。版面以 320x240 + 中号 12px 为**设计基准**，相对比例如下：
;;      0 .. 98   显示区（98/240 ≈ 0.408 屏高）：5 行历史（行距 14 = 行高 15 − 1，
;;                首行顶端 1）+ 当前计算行（高亮条 72..90、上下各 1px 描边、底部留白 6）
;;    100 .. 240  键区：6 列 x 5 行，每键 53x28（= 屏宽/6 × 键区高/5，内缩 1px 画底色块）
;;   键区整体位于 y>=100（键盘下半屏更好按）。注：触屏不派生任何按键事件（全屏宫格
;;   软键已整体退场），App 内的返回全靠自绘按钮；退出由 app/lib/exit.scm 的
;;   硬 A/ESC 全局确认框负责（见 infer/am_native_App.h）。
;;
;; 自适应口径（layout_init 一处现算，doc/AGENTS.md 2026-12-11 条目）：
;;   · 正文取宿主「中号」档位 PX = (Gfx.font_role_px 1)（320x240→12、480x360/480x480→18、
;;     640x480→24、960x720→36，用户可在设置页再调），KS = PX/12 是**字号比例**：
;;     首行顶端 / 描边 / 键内缩 / 文本边距 / 底部留白等间距量一律 ×KS；
;;   · 行高由宿主度量 ((Gfx.font_info_px PX) 第 3 项)，行距 LP = 行高 − KS（基准 14），
;;     换成行高更大的字体也不会压行；
;;   · 显示区高由「行数×LP + 高亮条 + 描边 + 留白」推出，**键区吃掉剩余全部高度**
;;     ⇒ 任意宽高比都填满整屏（不做等比世界缩放、不留黑边）；
;;   · 键宽 = 屏宽/6、键高 = 键区高/5，余数留在右侧/底部（键始终是矩形、不拉伸）；
;;   · 字号相对屏幕过大（键区装不下一行字）时逐条减少**显示**的历史行（内存仍留 5 条），
;;     键面字仍放不下就按实测宽/键高缩小键面字号 KF（< PX）。
;;   · 文本一律 (Gfx.draw_text_px)/(Gfx.text_width_px) 显式给字号并**实测宽度**，
;;     不再假设「半角 7px / 全角 12px」（480x360 起宿主动用矢量字体，步进不等宽）。
;;
;; 健壮性设计（这是本 App 与上游用例的关键差异）：
;;   上游 calculator.scm 是批处理用例，输入固定且合法；交互式输入则可能残缺
;;   （"1+"、"sqrt"、"5/0"）。灵机没有异常机制，一旦虚拟机报错，**出错进程即被
;;   终止**，宿主还会把错误文字叠加到画面上。因此求值路径做了两层防护：
;;     1) app/lib/infix.scm 的 validate：按文法对词元序列做前置校验，杜绝 parser
;;        因「期待操作数却读到输入末尾」而越界取值（上游 parser 在这类输入上会
;;        直接运行时错误）；
;;     2) 加固后的 eval + calc：只对数字做运算，除数为 0 与非数字操作数都返回
;;        符号 'err 而非崩溃（NaN/inf 由界面层再行拦截）。
;;   本 App 因此可以在任意按键序列下持续运行，不会把进程跑死。
;;
;; 两处浮点相关平台约束（详见 doc/AGENTS.md 同名条目）：
;;   · 上游 lexer 的 read_number 只认数字与小数点、**不认指数形式**，所以「续算」
;;     与 Ans 键都优先用「把原表达式括号化」的方式，而不是把 %g 的
;;     "1.23457e+14" 塞回表达式（那会无法词法分析）；
;;   · wasm32 的解释器浮点载荷位宽小于 double（约 6 位有效数字）。精确数因此
;;     全部走 app/lib/bigint.scm 的十进制整数实现，**不经浮点**；只有超越函数
;;     的结果会受这条约束影响。
;;
;; 解释器约束（manual.md）：算术固定二参数、无一元取负（负数直接写字面量）、
;; 无 let/list/append/map；cond 每子句只接受单个表达式（多语句用花括号）；
;; / 与 mod 恒返回浮点（下标一律 Math.round/floor 收口）；块内只 set! 不 define
;; （热路径局部量用模块级临时变量，见 doc/AGENTS.md 的布局敏感槽位提示）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)

(import I "app/lib/infix.scm")
(import NT "app/lib/numtower.scm")   ; 数值塔：精确数 → 显示串
(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 全局退出确认

;; ---- 画布与布局 -----------------------------------------------------------

(define SW (Gfx.width))                  ; 逻辑宽（layout_init 会重新取）
(define SH (Gfx.height))                 ; 逻辑高
(define COLS 6)
(define ROWS 5)
(define HIST_MAX 5)                      ; 历史记录条数（内存里始终保留 5 条）
(define TICK_MS 33)                      ; 触屏采样节拍（约 30fps）

;; 设计基准值（320x240 + 12px 正文字号下的实测版面，见文件头的比例表）
(define D_PX 12)                         ; 基准正文字号
(define D_BAR_H 19)                      ; 基准高亮条高

(define TEXT_MAXW (- SW 16))             ; 一行可用的像素宽度（左右各留 TM）

;; ---- 键盘表（行优先，6 列 x 5 行）----------------------------------------
;; 键面文字同时是动作的依据（见 press_key）：
;;   数字/./括号/%/^/-/+ → 原样追加；÷ → "/"，× → "*"；√ → "sqrt("；
;;   sin/cos/tan/log/exp → 追加同名函数名 + "("；π → 追加数值常量；其余为控制键。

(define KEY_LABELS '(
  "AC" "DEL" "("  ")"   "%"   "÷"
  "7"  "8"   "9"  "Ans" "π"   "×"
  "4"  "5"   "6"  "sin" "cos" "-"
  "1"  "2"   "3"  "tan" "log" "+"
  "0"  "."   "√"  "exp" "^"   "="))

(define KEY_N 30)

;; ===========================================================================
;; 版面：设计基准（320x240 / 12px）→ 任意分辨率 + 任意字号
;;
;; 所有几何都由 layout_init 从一个字号比例 KS 与画布宽高现算：基准分辨率上每个
;; 表达式都化简回原值（PX=12、KS=1、LP=14、DISP_H=98、KEY_W=53、KEY_H=28…），
;; 所以 320x240 的版面与改造前逐像素一致（等价于改造前「按过任一键之后」的稳态帧）；
;; 高分辨率/大字号则等比摊开。
;; ===========================================================================

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))

;; 第 i 个键的标签
(define key_label (lambda (i) (get_item KEY_LABELS i)))

;; 全部键面标签在字号 f 下的最大像素宽（键面字放不下时据此缩小 KF）
(define label_maxw
  (lambda (f) {
    (define i 0)
    (define w 0)
    (define w1 0)
    (while (< i KEY_N) {
      (set! w1 (Gfx.text_width_px f (key_label i)))
      (if (> w1 w) (set! w w1) #f)
      (set! i (+ i 1))
    })
    w
  }))

;; 按当前的 HIST_N 算一次纵向版面（写 BAR_Y / DISP_H / KEY_Y0 / KEY_H），返回键高
(define layout_column
  (lambda () {
    (set! BAR_Y (+ TOPY (+ (* HIST_N LP) BOR)))
    (set! DISP_H (+ BAR_Y (+ BAR_H (+ BOR BOTP))))
    (set! KEY_Y0 (+ DISP_H (Math.round (* 2.0 KS))))
    (set! KEY_H (Math.floor (/ (- SH KEY_Y0) ROWS)))
    KEY_H
  }))

;; 现算全部版面量。幂等：启动、从设置页/后台恢复、换分辨率时都可重调。
(define layout_init
  (lambda () {
    (define fi #null)
    (define minh 0)
    (define avail 0)
    (define lw 0)
    (set! SW (Gfx.width))
    (set! SH (Gfx.height))
    (if (< SW 1) (set! SW 320) #f)
    (if (< SH 1) (set! SH 240) #f)
    ;; ① 字号与字号比例（宿主「中号」档位；钳到字体系统允许的 8..48px）
    (set! PX (clampv (Math.round (Gfx.font_role_px 1)) 8 48))
    (set! KS (/ PX D_PX))
    ;; ② 行高（宿主度量；取不到时按 12px 字模的 15px 等比外推）与行距
    (set! fi (Gfx.font_info_px PX))
    (set! LH (if (list? fi) (max2 1 (get_item fi 2)) (Math.round (* 15.0 KS))))
    (set! LP (max2 1 (Math.round (- LH KS))))
    ;; ③ 间距量：基准 1 / 6 / 8 / 19 px × KS（首行顶、底部留白、文本边距、高亮条高）
    (set! TOPY (max2 0 (Math.round KS)))
    (set! BOR (max2 1 (Math.round KS)))
    (set! BOTP (max2 0 (Math.round (* 6.0 KS))))
    (set! TM (max2 1 (Math.round (* 8.0 KS))))
    (set! TEXT_MAXW (max2 8 (- SW (* 2 TM))))
    (set! BAR_H (max2 (Math.round (* D_BAR_H KS)) (+ LH (Math.round (* 2.0 KS)))))
    (set! KINS (max2 1 (Math.round KS)))
    (set! EK (max2 1.0 (min2 (/ (* 1.0 SW) 320.0) (/ (* 1.0 SH) 240.0))))
    ;; ④ 横向：6 列等分，余数留在右侧（基准 320 = 6×53 + 2）
    (set! KEY_W (max2 1 (Math.floor (/ SW COLS))))
    ;; ⑤ 纵向：键区吃掉剩余高度；连一行字都装不下就逐条减少**显示**的历史行
    (set! minh (+ LH (Math.round (* 2.0 KS))))
    (set! HIST_N HIST_MAX)
    (layout_column)
    (while (and (> HIST_N 0) (< KEY_H minh))
      {
        (set! HIST_N (- HIST_N 1))
        (layout_column)
      })
    (if (< KEY_H 1) (set! KEY_H 1) #f)
    ;; ⑥ 键面字号：标签实测宽 / 键高放不下就缩小（下限 8px，与字体系统一致）
    (set! KF PX)
    (set! avail (max2 8 (- KEY_W (* 2 (max2 1 (Math.round (* 3.0 KS)))))))
    (set! lw (label_maxw PX))
    (if (and (> lw 0) (> lw avail))
        {
          (set! KF (clampv (Math.floor (* PX (/ avail lw))) 8 PX))
          (set! lw (label_maxw KF))
          (if (and (> lw avail) (> KF 8)) (set! KF (- KF 1)) #f)
        }
        #f)
    ;; 极端情形（字号远大于屏幕档位）：键高连一行字都装不下时再按高度收口，
    ;; 否则键面字会被上下裁掉（480x360 + 中号 48px 实测键高 48 / 行高 60）。
    (set! avail (max2 8 (- KEY_H (* 2 (max2 1 (Math.round (* 2.0 KS)))))))
    (if (> KF avail) (set! KF (clampv avail 8 PX)) #f)
    (set! KDY (max2 0 (Math.round (/ (- KEY_H KF) 2))))
    ;; 诊断行（e2e 判据来源，与其它 App 的 "[app] layout …" 同风格）
    (display "[calculator] layout screen=") (display SW) (display "x") (display SH)
    (display " font=") (display PX) (display " lh=") (display LH)
    (display " pitch=") (display LP) (display " disp=") (display DISP_H)
    (display " bar=") (display BAR_Y) (display ",") (display BAR_H)
    (display " key=") (display KEY_W) (display "x") (display KEY_H)
    (display " keyy=") (display KEY_Y0) (display " kf=") (display KF)
    (display " kdy=") (display KDY) (display " tm=") (display TM)
    (display " hist=") (display HIST_N)
    (display " ek=") (display (Math.to_fixed EK 3))
    (newline)
  }))

;; ---- 状态 -----------------------------------------------------------------

(define expr "")            ; 正在编辑的表达式文本（ASCII，供解析器用）
(define ans "")             ; 上次 "=" 的结果**显示串**（可能含指数形式）
(define ans_expr "")        ; 上次 "=" 的表达式原文（续算/Ans 用它，精度无损且可词法分析）
(define committed 0)        ; 1 = 刚按过 "="，当前行显示已提交的计算

;; 当前行（行 5）两段文本：line_l 亮字（表达式）、line_r 彩色尾段（值/提示）
(define line_l "")
(define line_r "")
(define line_kind 0)        ; 0-无 1-值(绿) 2-错误(红) 3-提示(灰)
(define pend_l "")          ; 已提交、仍占据当前行的计算（表达式部分）
(define pend_r "")          ; 同上（结果部分）

;; 计算历史：h0 最旧 … h4 最新（先进先出，仅内存）
(define h0 "")
(define h1 "")
(define h2 "")
(define h3 "")
(define h4 "")

(define dirty 1)            ; 1 = 需要重绘
(define prev_pressed #f)    ; 上一拍的触屏电平
(define press_k -1)         ; 按下时命中的键下标（-1 = 未命中键区）
(define press_t 0)          ; 按下时刻（ms，用于长按判定）
(define rep_t 0)            ; 上一次连发动作的时刻（ms）
(define repeated 0)         ; 本次按下已进入长按连发（松手时不再重复一次）

;; 版面（由 layout_init 现算；下面的初值是 320x240 + 12px 的基准版面，
;; 使 (Gfx.width/height) 读取失败等退化情形也有一份可用的静态版面）
(define PX 12)              ; 正文字号（宿主中号档位）
(define LH 15)              ; 正文行高（宿主度量）
(define KS 1.0)             ; 字号比例 = PX/12
(define LP 14)              ; 显示区行距（= 行高 − KS）
(define TOPY 1)             ; 首行文本顶端
(define BOR 1)              ; 高亮条上下描边粗细
(define BAR_H 19)           ; 当前计算行的高亮条高
(define BAR_Y 72)           ; 高亮条顶端
(define DISP_H 98)          ; 显示区高度（键区从它下面起）
(define BOTP 6)             ; 显示区底部留白
(define HIST_N 5)           ; **实际显示**的历史行数（空间不足时下调，内存仍留 5 条）
(define KEY_Y0 100)         ; 键区顶端
(define KEY_W 53)           ; 键宽（= 屏宽/6）
(define KEY_H 28)           ; 键高（= 键区高/5）
(define KINS 1)             ; 键底色块内缩（留出 1px 间隙）
(define KF 12)              ; 键面字号（放不下时 < PX）
(define KDY 8)              ; 键面文字顶端相对键顶的偏移（= (键高 − 键面字号)/2）
(define TM 8)               ; 文本左右边距
(define EK 1.0)             ; 退出按钮位置的比例（= min(W/320, H/240)，≥1）

;; 模块级临时量（该解释器对块内 define 的槽位布局敏感，热路径一律 define 在此）
(define kr 0)               ; 键底色
(define kg 0)
(define kb 0)
(define cc 0)               ; 字符码点
(define cw "")              ; 临时字符串
(define now_ms 0)           ; 当前时刻（ms）

;; ===========================================================================
;; 文本工具
;; ===========================================================================

;; 单字符是否为 0..9
(define digit_char
  (lambda (ch) {
    (set! cc (String.charCodeAt 0 ch))
    (and (>= cc 48) (<= cc 57))
  }))

;; 一行文本的像素宽度（正文字号 PX；480x360 起宿主用矢量字体，步进不等宽，
;; 不能再用「半角 7 / 全角 12」的假设，一律实测）
(define text_width (lambda (s) (Gfx.text_width_px PX s)))

;; 从左侧裁剪以适配 maxw 像素（保留尾部；一行放不下时用），字号 f
(define tail_to_fit_px
  (lambda (f s maxw) {
    (define n (String.length s))
    (define i (- n 1))
    (define w 0)
    (define start n)
    (while (>= i 0) {
      (set! w (+ w (Gfx.text_width_px f (String.charAt s i))))
      (if (<= w maxw) (set! start i) { (set! i -1) })
      (set! i (- i 1))
    })
    (if (== start n) "" (String.slice s start n))
  }))

;; 同上，正文字号 PX（历史行用）
(define tail_to_fit (lambda (s maxw) (tail_to_fit_px PX s maxw)))

;; 展示用美化：* → ×、/ → ÷（只影响显示，表达式本体保持 ASCII 供解析器使用）
(define pretty
  (lambda (s) {
    (define n (String.length s))
    (define i 0)
    (define out "")
    (while (< i n) {
      (set! cw (String.charAt s i))
      (if (String.equals cw "*") (set! cw "×") #f)
      (if (String.equals cw "/") (set! cw "÷") #f)
      (set! out (String.concat out cw))
      (set! i (+ i 1))
    })
    out
  }))

;; 数字串能否直接回填进表达式：上游 lexer 的 read_number 只认数字与小数点，
;; 指数形式（"1.23457e+14"）无法词法分析
(define lexer_safe
  (lambda (s) {
    (define n (String.length s))
    (define i 0)
    (define ok #t)
    (while (and ok (< i n)) {
      (set! cc (String.charCodeAt 0 (String.charAt s i)))
      (if (or (and (>= cc 48) (<= cc 57))
              (== cc 46)
              (and (== cc 45) (== i 0)))
          #f
          { (set! ok #f) })
      (set! i (+ i 1))
    })
    (and ok (> n 0))
  }))

;; 历史槽位按下标取（0 最旧 … 4 最新）
(define hist_get
  (lambda (i)
    (cond ((== i 0) h0)
          ((== i 1) h1)
          ((== i 2) h2)
          ((== i 3) h3)
          (else h4))))

;; ===========================================================================
;; 绘制：历史记录行 + 当前计算行 + 矩形按键
;; ===========================================================================

;; 第 i 行历史文本的顶端 y（i 从 0 = 屏上最旧的一行算）
(define line_y (lambda (i) (+ TOPY (* i LP))))

;; 居中一行键面文字（按**实测宽**居中，字号 KF）
(define text_center
  (lambda (s x y w r g b) {
    (define ox (Math.floor (/ (- w (Gfx.text_width_px KF s)) 2)))
    (Gfx.draw_text_px KF s (+ x ox) y r g b)
  }))

;; 历史记录：屏上最旧在上、最新在下（紧贴当前计算行），灰字。
;; 空间不足时 HIST_N < 5：只显示**最新**的 HIST_N 条（hist_get 的尾部）。
(define draw_history
  (lambda () {
    (define i 0)
    (define w 0)
    (define off (- HIST_MAX HIST_N))
    (while (< i HIST_N) {
      (set! cw (tail_to_fit (hist_get (+ off i)) TEXT_MAXW))
      (if (> (String.length cw) 0)
          {
            (set! w (text_width cw))
            (Gfx.draw_text_px PX cw (- (- SW TM) w) (line_y i) 108 122 140)
          }
          #f)
      (set! i (+ i 1))
    })
  }))

;; 当前计算行：整行高亮条 + 「表达式（亮）+ 值/原因（绿/红/灰）」
(define draw_current
  (lambda () {
    (define wl 0)
    (define wr 0)
    (define x0 0)
    (define ty 0)
    (define cf PX)
    (define r 236)
    (define g 244)
    (define b 252)
    (cond ((== line_kind 1) { (set! r 118) (set! g 228) (set! b 172) })   ; 结果
          ((== line_kind 2) { (set! r 255) (set! g 124) (set! b 104) })   ; 错误
          ((== line_kind 3) { (set! r 128) (set! g 142) (set! b 160) })   ; 提示
          (else #f))
    ;; 高亮条与上下描边（当前计算所在行；描边/留白随字号缩放）
    (Gfx.fill_rect 0 (- BAR_Y BOR) SW BOR 46 66 92)
    (Gfx.fill_rect 0 BAR_Y SW BAR_H 30 45 64)
    (Gfx.fill_rect 0 (+ BAR_Y BAR_H) SW BOR 46 66 92)
    ;; 值/提示自身就超出可用宽（字号远大于屏幕档位的极端情形）：把本行字号收口到放得下，
    ;; 否则右侧会被屏缘硬裁（实测 480x360 + 中号 48px 的提示行两端都被切掉）。
    (set! cf PX)
    (set! wr (Gfx.text_width_px cf line_r))
    (if (> wr TEXT_MAXW)
        {
          (set! cf (max2 8 (Math.floor (* cf (/ TEXT_MAXW wr)))))
          (set! wr (Gfx.text_width_px cf line_r))
        }
        #f)
    ;; 行内文字垂直居中（基准：条高 19、字 12 → 顶端偏移 4）
    (set! ty (+ BAR_Y (Math.round (/ (- BAR_H cf) 2))))
    ;; 表达式过长时只留尾部，确保右侧的值/提示始终可见
    (set! cw (tail_to_fit_px cf line_l (- TEXT_MAXW wr)))
    (set! wl (Gfx.text_width_px cf cw))
    (set! x0 (- (- SW TM) (+ wl wr)))
    (if (< x0 TM) (set! x0 TM) #f)
    (if (> (String.length cw) 0) (Gfx.draw_text_px cf cw x0 ty 238 245 252) #f)
    (if (> (String.length line_r) 0)
        (Gfx.draw_text_px cf line_r (+ x0 wl) ty r g b)
        #f)
  }))

;; 键面底色（按类别），结果写入 kr/kg/kb
(define key_color
  (lambda (lab)
    (cond ((String.equals lab "AC") { (set! kr 146) (set! kg 62) (set! kb 54) })
          ((String.equals lab "DEL") { (set! kr 78) (set! kg 70) (set! kb 62) })
          ((String.equals lab "=") { (set! kr 36) (set! kg 138) (set! kb 92) })
          ((String.equals lab "÷") { (set! kr 32) (set! kg 62) (set! kb 112) })
          ((String.equals lab "×") { (set! kr 32) (set! kg 62) (set! kb 112) })
          ((String.equals lab "-") { (set! kr 32) (set! kg 62) (set! kb 112) })
          ((String.equals lab "+") { (set! kr 32) (set! kg 62) (set! kb 112) })
          ((String.equals lab "^") { (set! kr 32) (set! kg 62) (set! kb 112) })
          ((String.equals lab "%") { (set! kr 32) (set! kg 62) (set! kb 112) })
          ((String.equals lab "(") { (set! kr 30) (set! kg 52) (set! kb 90) })
          ((String.equals lab ")") { (set! kr 30) (set! kg 52) (set! kb 90) })
          ((String.equals lab "Ans") { (set! kr 62) (set! kg 74) (set! kb 98) })
          (else { (set! kr 44) (set! kg 50) (set! kb 60) }))))

;; 画一个矩形键（KINS px 间隙、无圆角；键面字号 KF、按实测宽居中）
(define draw_key
  (lambda (k) {
    (define lab (get_item KEY_LABELS k))
    (define x (* (mod k COLS) KEY_W))
    (define y (+ KEY_Y0 (* (Math.floor (/ k COLS)) KEY_H)))
    (define fg_r 226)
    (define fg_g 232)
    (define fg_b 240)
    (key_color lab)
    (cond ((== k press_k) {
             (set! kr (+ kr 52))
             (set! kg (+ kg 52))
             (set! kb (+ kb 52))
           })
          (else #f))
    (if (or (String.equals lab "AC") (String.equals lab "DEL") (String.equals lab "="))
        { (set! fg_r 255) (set! fg_g 255) (set! fg_b 255) }
        #f)
    (Gfx.fill_rect (+ x KINS) (+ y KINS) (- KEY_W (* 2 KINS)) (- KEY_H (* 2 KINS)) kr kg kb)
    (text_center lab x (+ y KDY) KEY_W fg_r fg_g fg_b)
  }))

;; 整屏重绘（只在状态变化时调用）
(define redraw
  (lambda () {
    (define i 0)
    (Gfx.fill_rect 0 0 SW SH 10 12 16)
    (Gfx.fill_rect 0 0 SW DISP_H 16 20 26)
    (draw_history)
    (draw_current)
    (set! i 0)
    (while (< i KEY_N) {
      (draw_key i)
      (set! i (+ i 1))
    })
      (EX.draw_button_at (Math.round (* 2.0 EK)) (Math.round (* 2.0 EK)))
                               ; 顶部整块是显示区：按钮放左上角（表达式右对齐，很少顶到左边）
      (Gfx.refresh)
    (set! dirty 0)
  }))

;; ===========================================================================
;; 求值（全部经由 app/lib/infix.scm；本文件只有「结果如何呈现」的逻辑）
;; ===========================================================================

;; 统计未闭合的左括号数（"sqrt(" → 1），供 "=" 时自动补齐右括号
(define unclosed
  (lambda (s) {
    (define n (String.length s))
    (define i 0)
    (define depth 0)
    (while (< i n) {
      (set! cc (String.charCodeAt 0 (String.charAt s i)))
      (if (== cc 40) (set! depth (+ depth 1)) #f)
      (if (== cc 41) (if (> depth 0) (set! depth (- depth 1)) #f) #f)
      (set! i (+ i 1))
    })
    depth
  }))

;; 补右括号
(define autoclose
  (lambda (s) {
    (define n (unclosed s))
    (define i 0)
    (define out s)
    (while (< i n) {
      (set! out (String.concat out ")"))
      (set! i (+ i 1))
    })
    out
  }))

;; 数值 → 显示串；返回 "" 表示无法显示（NaN/溢出）
;; 求值结果可能是**精确数**（大整数 / 既约分数，见 app/lib/numtower.scm）：
;;   · 整数照写；十进制位数过多时退化为科学计数法（精确值仍留在 Ans 里）；
;;   · 有限小数写成小数（0.125、0.3），无限小数写成既约分数（1/3、22/7）。
(define fmt
  (lambda (v)
    (NT.to_string v)))

;; 刷新当前行文本：
;;   已提交        → 「表达式 = 结果」
;;   输入中且有值  → 「表达式 = 预览值」
;;   输入中不完整  → 只显示表达式（不打扰；原因留到按 "=" 时给）
;;   按 "=" 失败   → 表达式 + 原因（红）
(define refresh_line
  (lambda (alert) {
    (define v 0)
    (define s "")
    (cond ((== committed 1)
           { (set! line_l pend_l)
             (set! line_r (String.concat " = " pend_r))
             (set! line_kind 1) })
          ((== (String.length expr) 0)
           { (set! line_l "")
             (set! line_r "输入表达式，按 = 计算")
             (set! line_kind 3) })
          (else
           {
             (set! v (I.calc expr))
             (set! line_l (pretty expr))
             (if (NT.num? v)
                 {
                   (set! s (fmt v))
                   (if (== (String.length s) 0)
                       { (set! line_r (if (== alert 1) " = 非实数" ""))
                         (set! line_kind (if (== alert 1) 2 0)) }
                       { (set! line_r (String.concat " = " s))
                         (set! line_kind 1) })
                 }
                 { (set! line_r (if (== alert 1) (String.concat "  " (I.calc_reason v)) ""))
                   (set! line_kind (if (== alert 1) 2 0)) })
           }))
  }))

;; ===========================================================================
;; 计算历史（先进先出，仅内存）
;; ===========================================================================

(define hist_push
  (lambda (s) {
    (set! h0 h1)
    (set! h1 h2)
    (set! h2 h3)
    (set! h3 h4)
    (set! h4 s)
  }))

;; 结束「当前计算」：把它移入历史，腾出高亮行给下一次计算
(define close_pending
  (lambda () {
    (if (> (String.length pend_r) 0)
        { (hist_push (String.concat pend_l (String.concat " = " pend_r)))
          (set! pend_l "")
          (set! pend_r "") }
        #f)
    (set! committed 0)
  }))

;; ===========================================================================
;; 键动作
;; ===========================================================================

;; 追加文本。kind 1 = 「值起点」键（数字/函数/括号/常数）：若刚按过 "="，
;; 则另起一个新表达式；kind 0 = 运算符键：把上次的表达式括号化后继续算
;; （用原表达式而不是 %g 结果串，既无损又能被上游 lexer 识别）。
(define ins
  (lambda (s kind) {
    (if (== committed 1)
        {
          (close_pending)
          (if (and (== kind 0) (> (String.length ans_expr) 0))
              (set! expr (String.concat "(" (String.concat ans_expr ")")))
              (set! expr ""))
        }
        #f)
    (set! expr (String.concat expr s))
    (refresh_line 0)
    (set! dirty 1)
  }))

;; 小数点是否可以追加：当前数字段里已有 '.' 就不允许（"1.2.3" 会被上游 lexer 静默截断）
(define dot_ok
  (lambda () {
    (define n (String.length expr))
    (define i (- n 1))
    (define seen 0)
    (while (>= i 0) {
      (set! cc (String.charCodeAt 0 (String.charAt expr i)))
      (if (== cc 46) (set! seen 1) #f)
      (if (and (>= cc 48) (<= cc 57)) #f { (set! i -1) })
      (set! i (- i 1))
    })
    (== seen 0)
  }))

;; 小数点键：末尾不是数字时补一个 0（上游 lexer 只认"数字开头的数"，
;; 否则 ".5" / "0+." 会触发 "Unexpected character: ." 而整串解析失败）
(define do_dot
  (lambda () {
    (define n (String.length expr))
    (if (not (dot_ok))
        { (set! line_r "小数点重复") (set! line_kind 2) (set! dirty 1) }
        (if (and (== committed 0) (> n 0) (digit_char (String.charAt expr (- n 1))))
            (ins "." 1)
            (ins "0." 1)))
  }))

(define do_ac
  (lambda () {
    (close_pending)
    (set! expr "")
    (refresh_line 0)
    (set! dirty 1)
  }))

(define do_del
  (lambda () {
    (define n (String.length expr))
    (if (== committed 1) (close_pending) #f)
    (if (> n 0) (set! expr (String.slice expr 0 (- n 1))) #f)
    (refresh_line 0)
    (set! dirty 1)
  }))

;; "=" 提交：定稿表达式（补齐右括号）→ 求值 → 当前行改为「表达式 = 结果」，
;; 结果进 Ans、「可续算」态
(define do_eq
  (lambda () {
    (define e2 (autoclose expr))
    (define v 0)
    (define s "")
    (cond ((== committed 1) #f)          ; 已提交过：避免同一条重复入历史
          ((== (String.length expr) 0)
           { (set! line_l "")
             (set! line_r "请先输入表达式")
             (set! line_kind 2)
             (set! dirty 1) })
          (else
           {
             (set! v (I.calc e2))
             (if (NT.num? v)
                 {
                   (set! s (fmt v))
                   (if (== (String.length s) 0)
                       { (set! line_l (pretty e2))
                         (set! line_r " = 非实数")
                         (set! line_kind 2)
                         (set! dirty 1) }
                       {
                         (set! expr e2)
                         (set! ans s)
                         (set! ans_expr e2)
                         (set! pend_l (pretty e2))
                         (set! pend_r s)
                         (set! committed 1)
                         (refresh_line 1)
                         (set! dirty 1)
                       })
                 }
                 { (set! line_l (pretty e2))
                   (set! line_r (String.concat "  " (I.calc_reason v)))
                   (set! line_kind 2)
                   (set! dirty 1) })
           }))
  }))

;; Ans 键要插入的文本：普通十进制结果直接用结果串本身；指数形式（lexer 无法
;; 词法分析）则回退为「上次表达式括号化」——等值且可解析
(define ans_text
  (lambda ()
    (if (== (String.length ans) 0) "0"
        (if (lexer_safe ans) ans
            (String.concat "(" (String.concat ans_expr ")"))))))

(define press_key
  (lambda (k) {
    (define lab (get_item KEY_LABELS k))
    (cond ((String.equals lab "AC") (do_ac))
          ((String.equals lab "DEL") (do_del))
          ((String.equals lab "=") (do_eq))
          ((String.equals lab "Ans") (ins (ans_text) 1))
          ((String.equals lab "π") (ins "3.14159265358979" 1))
          ((String.equals lab "√") (ins "sqrt(" 1))
          ((String.equals lab "sin") (ins "sin(" 1))
          ((String.equals lab "cos") (ins "cos(" 1))
          ((String.equals lab "tan") (ins "tan(" 1))
          ((String.equals lab "log") (ins "log(" 1))
          ((String.equals lab "exp") (ins "exp(" 1))
          ((String.equals lab "÷") (ins "/" 0))
          ((String.equals lab "×") (ins "*" 0))
          ((String.equals lab ".") (do_dot))
          (else (ins lab 1)))
  }))

;; ===========================================================================
;; 触屏：电平采样 + 自建边沿（按下记录命中的键，松手且仍在同一键才触发）
;; ===========================================================================

(define hit
  (lambda (x y) {
    (define c (Math.floor (/ x KEY_W)))
    (define r (Math.floor (/ (- y KEY_Y0) KEY_H)))
    (if (or (< x 0) (< y KEY_Y0) (>= c COLS) (>= r ROWS))
        -1
        (Math.round (+ (* r COLS) c)))
  }))

;; 长按参数（DEL 按住连续退格；其他键不连发）
(define HOLD_MS 450)        ; 按住多久后开始连发
(define REPEAT_MS 90)       ; 连发间隔

(define tick
  (lambda () {
    (EX.check)
    (define p (Touch.is_pressed))
    ;; 触点坐标在松开后仍保留最后一次按下期间的值（am_native_Touch 的缓存语义），
    ;; 故无条件据此求键位：松开判定要与按下时命中的同一个键比较。
    (define k (hit (Touch.x) (Touch.y)))
    (cond ((and p (not prev_pressed)) {
             (set! prev_pressed #t)
             (set! press_k k)
             (set! press_t (System.timestamp))
             (set! rep_t press_t)
             (set! repeated 0)
             (set! dirty 1)
           })
          ((and (not p) prev_pressed) {
             (set! prev_pressed #f)
             ;; 已经连发过的长按不再补一次动作（否则松手会多退一格）
             (if (and (>= press_k 0) (== k press_k) (== repeated 0))
                 (press_key press_k)
                 #f)
             (set! press_k -1)
             (set! dirty 1)
           })
          (else #f))
    ;; 长按 DEL：连续退格（now_ms 为模块级临时量，避免块内 define）
    (if (and p (== press_k 1))
        {
          (set! now_ms (System.timestamp))
          (if (and (> (- now_ms press_t) HOLD_MS) (> (- now_ms rep_t) REPEAT_MS))
              { (do_del) (set! rep_t now_ms) (set! repeated 1) }
              #f)
        }
        #f)
    (if (== dirty 1) (redraw) #f)
  }))

;; ===========================================================================
;; 启动
;; ===========================================================================

;; 从设置页改完字号 / 从后台或别的 App 回来：重排 + 重绘（由 (EX.on_resume) 调用）
(define relayout_resume
  (lambda () {
    (layout_init)
    (set! dirty 1)
    (redraw)
  }))

(layout_init)
(refresh_line 0)

;; ---- 退出：硬 A/ESC → 宿主全局退出确认框（见 app/lib/exit.scm）----
;;  确认 → 宿主本帧末销毁本 App；留下 → 继续运行（并调 redraw 擦掉对话框残影）
;;  必须**先**装：install 时按分辨率给退出按钮定尺寸（scale_geom），否则首帧会用
;;  46x16 的基准几何画在大屏上（960x720 实测标签被裁成空白圆角块），而本 App 是
;;  「有状态才重绘」，不会自己补画一次。
(EX.install_with redraw)
(EX.on_resume relayout_resume)

(redraw)
(System.set_interval TICK_MS tick)
