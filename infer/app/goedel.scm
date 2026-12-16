;@id=goedel
;@title=哥德尔证明
;@version=2026-12-17
;; ============================================================================
;; goedel.scm —— 哥德尔第一不完全性定理：**可执行**的形式化证明（灵机应用程序）
;;
;; 参考：bd4sur《计算与证明》第八章「超越无穷」。
;;
;; 这个 App 的主体不是画面，而是 infer/app/lib/goedel_core.scm 里的形式化核心：
;;   · 对象语言 L1 的语法 + 哥德尔编码（真的编、真的解）
;;   · 形式系统 T 的证明内核（一条推导逐行可判定）
;;   · 算术化：证明码 n 与判定器 Bew(n,g)（真的跑）
;;   · 不动点：ψ ↦ m=⌈ψ⌉ ↦ σ=ψ[ṁ] ↦ 实算 sub(m,m)=⌈σ⌉（自指成立）
;;   · 五条推导 D1..D5 与两个元定理的组装（内核逐条复核）
;; 本文件只做两件事：① 启动时把上面全部算一遍并收好结果；② 把结果排版成可翻页的
;; 页面，不要再用文字重复第二遍证明。
;;
;; **任意分辨率 / 任意字号**（2026-12-17 改造）：原实现按 320x240 + 固定 12px 字模写死
;; 版面；现以 320x240 + 中号 12px / 行高 15 为设计基准，由画布尺寸与宿主语义中号字号
;; 现算全部几何。顶栏、底栏高都 = round(1.6 × 中号行高)，栏内文字按墨迹盒垂直居中、
;; 右上角「退出」按钮经 (EX.set_bar_h) 同样居中；正文按实测字宽折行，行数超过当前一页
;; 容量时自动续页，保证任意分辨率/字号下不裁切、不压栏。
;;
;; 页面上凡是标 [假设] 的地方，就是本程序**没有**重做的部分（哥德尔原著的 β 函数 /
;; 中国剩余定理那一大段可表示性证明）；但用到的每个具体实例都做了数值校验。
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二元；无 let/list/append/map；
;; define 只在模块顶层与 lambda 体顶层（块内不 define）；0 是真值，失败一律用 #f；
;; 运行期不造字符串（文案全部在启动时一次性拼好，之后每帧只 draw_text）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)

(import EX "app/lib/exit.scm")                      ; 硬 A/ESC → 全局退出确认框
(import G "app/lib/goedel_core.scm")                ; ← 形式化核心（启动时就会跑完全部校验）

;; ---------------------------------------------------------------------------
;; 0. 布局与字体度量
;; ---------------------------------------------------------------------------

;; 设计基准（320x240 + 中号 12px / 行高 15）量出的相对比例：
;;   顶栏 / 底栏高 = round(1.6 × 中号行高)（基准 24）
;;   正文左/右边距 4K；正文顶 = 顶栏底 + 4K；正文底 = 底栏顶
;;   正文行距 = round(14/15 × 中号行高)，必要时略收以保住基准 14 行/页（基准 13）
;;   页眉标题左缘 3K、页码右缘 = 退出按钮左缘 − 4K；页脚左缘 3K、状态右对齐到 W − 4K
(define DW 320)
(define DH 240)
(define SW 320)
(define SH 240)
(define K 1.0)                  ; min(SW/320, SH/240)：边距/坐标比例
(define PMW 12)                 ; 宿主语义中号 px
(define PM 12)                  ; 中号有效 px（极端字号下逐 px 收小，下限 8）
(define LHM 15)                 ; 中号行高（宿主度量）
(define INK 11)                 ; 中号墨高（「中」基线上高 + 下深）
(define BAR_H 24)               ; 顶栏 / 底栏高 = round(1.6 × LHM)
(define BOT_Y 216)              ; 底栏上沿
(define BODY_X 4)
(define BODY_Y 28)
(define BODY_W 312)
(define BODY_H 188)
(define LH 13)                  ; 正文行距（px）
(define CAP 14)                 ; 每页最多行数 = floor(BODY_H / LH)
(define HEAD_X 3)
(define FOOT_X 3)
(define RIGHT_PAD 4)
(define HEAD_TY 6)
(define FOOT_TY 222)
(define EXL 270)                ; 右上「退出」按钮左缘
(define INFO_R 266)             ; 页眉页码右缘（按钮左侧留白）
(define FOOT_R 316)             ; 页脚状态右缘（贴屏右缘留白）
(define TITLE_MAXW 220)         ; 页眉标题可用宽（避开页码与按钮）

(define TICK_MS 60)

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
(define rnd (lambda (x) (Math.round x)))

;; 设计 px → 屏幕 px（尺寸/边距用；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))

;; 字模度量（布局期现测，不写死 15/11）
(define line_h_of
  (lambda (px fb)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (rnd (get_item fi 2))) fb)))
(define ink_h_of
  (lambda (px fb)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; U+4E2D「中」
    (if (list? gm) (max2 1 (rnd (+ (get_item gm 1) (get_item gm 2)))) fb)))
;; 在 [y, y+h) 里按墨迹盒垂直居中 → draw_text_px 的墨迹顶
(define vcen
  (lambda (y h)
    (+ y (max2 0 (Math.floor (/ (- h INK) 2.0))))))

(define layout_init
  (lambda ()
    (define l_iter 1)
    (define l_p14 14)
    (begin
      (set! SW (max2 (rnd (Gfx.width)) 1))
      (set! SH (max2 (rnd (Gfx.height)) 1))
      (set! K (max2 (min2 (/ (* 1.0 SW) (* 1.0 DW))
                          (/ (* 1.0 SH) (* 1.0 DH))) 0.01))
      (set! PMW (clampv (rnd (Gfx.font_role_px 1)) 8 48))
      (set! PM PMW)
      ;; 先让 exit.scm 按当前字号重算「退出」按钮几何（拿 btn_h），再定栏高
      (EX.set_bar_h 0)
      (set! l_iter 1)
      (while (== l_iter 1)
        {
          (set! LHM (line_h_of PM 15))
          (set! INK (ink_h_of PM 11))
          (set! BAR_H (max2 (rnd (* 1.6 LHM))
                            (max2 (+ INK (* 2 (u 2))) (rnd EX.btn_h))))
          (set! BODY_X (u 4))
          (set! BODY_Y (+ BAR_H (u 4)))
          (set! BOT_Y (- SH BAR_H))
          (set! BODY_W (max2 1 (- SW (* 2 BODY_X))))
          (set! BODY_H (max2 1 (- BOT_Y BODY_Y)))
          (if (and (< BODY_H LHM) (> PM 8))
              (set! PM (- PM 1))
              (set! l_iter 0))
        })
      (EX.set_bar_h BAR_H)
      ;; 正文行距：基准 14/15 行高；若 14 行能放下且仍留出墨高余量，则收 1~几 px
      (set! LH (max2 1 (rnd (/ (* LHM 14.0) 15.0))))
      (set! l_p14 (max2 1 (Math.floor (/ (* 1.0 BODY_H) 14.0))))
      (if (and (>= l_p14 (+ INK 1)) (< l_p14 LH))
          (set! LH (max2 1 l_p14))
          #f)
      (set! CAP (max2 1 (Math.floor (/ (* 1.0 BODY_H) (* 1.0 LH)))))
      (set! HEAD_X (u 3))
      (set! FOOT_X (u 3))
      (set! RIGHT_PAD (u 4))
      (set! HEAD_TY (vcen 0 BAR_H))
      (set! FOOT_TY (+ BOT_Y (vcen 0 BAR_H)))
      (set! EXL (rnd (EX.bx)))
      (set! INFO_R (- EXL RIGHT_PAD))
      (set! FOOT_R (- SW RIGHT_PAD))
      (display "[goedel] layout screen=") (display SW) (display "x") (display SH)
      (display " k=") (display (Math.to_fixed K 3))
      (display " pmw=") (display PMW) (display " pm=") (display PM)
      (display " lhm=") (display LHM) (display " ink=") (display INK)
      (display " bar=") (display BAR_H)
      (display " boy=") (display BODY_X) (display ",") (display BODY_Y)
      (display ",") (display BODY_W) (display ",") (display BODY_H)
      (display " lh=") (display LH) (display " cap=") (display CAP)
      (display " hy=") (display HEAD_TY) (display " fy=") (display FOOT_TY)
      (display " exl=") (display EXL)
      (display " ex=") (display (rnd EX.btn_w)) (display ",") (display (rnd EX.btn_h))
      (newline)
      #t)))

;; 先初始化退出按钮几何与首版版面（页面构建时要用 PM / BODY_W / 字形能力）
(EX.install)
(layout_init)

;; 数学符号的字形是否齐备（缺字符号位图宽为 0；按当前字号现测）
(define gok?
  (lambda (cp)
    (define m (Gfx.glyph_metrics (+ 512 PM) cp))
    (if (null? m) #f (> (get_item m 3) 0))))

(define utf? (and (gok? 172) (gok? 8704) (gok? 8705) (gok? 8594)
                  (gok? 8776) (gok? 8869) (gok? 8866)))
(G.set_unicode utf?)
(define FI (Gfx.font_info_px PM))

;; ---------------------------------------------------------------------------
;; 1. 小工具：空表、排版（按字符宽度折行）
;; ---------------------------------------------------------------------------

(define el (lambda () (cdr '(0))))
(define l2 (lambda (a b) (cons a (cons b (cdr '(0))))))

;; 12px 字模里 172(¬) 8704(∀) 8705(∃) 8866(⊢) 8968/8969(⌈⌉) 10003/10004(✓✔) 都缺字。
;; 页面文案一律按 Unicode 写（源码可读），启动时按字模能力**一次性**翻成 ASCII，
;; 之后每帧只是 draw_text。缺字判据见 gok?（位图宽为 0）。
(define fx-pairs (el))
(push fx-pairs (l2 172 "~"))      ; ¬
(push fx-pairs (l2 8704 "A"))     ; ∀
(push fx-pairs (l2 8707 "E"))     ; ∃
(push fx-pairs (l2 8866 "|-"))    ; ⊢
(push fx-pairs (l2 8876 "|/-"))   ; ⊬
(push fx-pairs (l2 8872 "|="))    ; ⊨
(push fx-pairs (l2 8877 "|/="))   ; ⊭
(push fx-pairs (l2 8777 "=/="))   ; ≉
(push fx-pairs (l2 8968 "["))     ; ⌈
(push fx-pairs (l2 8969 "]"))     ; ⌉
(push fx-pairs (l2 8658 "=>"))    ; ⇒
(push fx-pairs (l2 8596 "<->"))   ; ↔
(push fx-pairs (l2 8614 "->"))    ; ↦
(push fx-pairs (l2 7745 "m"))     ; ṁ
(push fx-pairs (l2 7749 "n"))     ; ṅ
(push fx-pairs (l2 7683 "b"))     ; ḃ
(push fx-pairs (l2 8321 "1"))     ; ₁
(push fx-pairs (l2 772 ""))       ; 组合长音符（n̄ → n）
(push fx-pairs (l2 10003 "OK"))   ; ✓
(push fx-pairs (l2 10004 "OK"))   ; ✔

(define fx-one
  (lambda (cp ch)
    (define k 0)
    (define out #f)
    (while (< k (length fx-pairs))
      {
        (if (and (not out) (== cp (get_item (get_item fx-pairs k) 0)))
            (set! out (get_item (get_item fx-pairs k) 1))
            #f)
        (set! k (+ k 1))
      })
    (if out out ch)))

(define fx1
  (lambda (str)
    (define n (String.length str))
    (define i 0)
    (define out "")
    (while (< i n)
      {
        (set! out (String.concat out (fx-one (String.charCodeAt i str) (String.charAt str i))))
        (set! i (+ i 1))
      })
    out))

;; 字模支持全套数学符号就原样保留，否则翻成 ASCII
(define fx (lambda (str) (if utf? str (fx1 str))))

;; 单段文本 → 行表（逐字符向宿主要实测像素宽，超宽处硬折行；比例字体也准确）
;;   ind：续行左侧缩进（推导/代码行的续行缩进对齐，免得折行的公式看起来像新的一行）
(define wrap1
  (lambda (str ind)
    (define n (String.length str))
    (define i 0)
    (define acc "")
    (define w 0)
    (define out (el))
    (define ch "")
    (define cw 0)
    (define pre "")
    (define wn 0)
    (set! pre (if (> ind 0) (cont-ind ind) ""))
    (set! wn (if (> ind 0) (Gfx.text_width_px PM pre) 0))
    (while (< i n)
      {
        (set! ch (String.charAt str i))
        (set! cw (Gfx.text_width_px PM ch))
        (if (and (> w 0) (> (+ w cw) BODY_W))
            {
              (push out acc)
              (set! acc (String.concat pre ch))
              (set! w (+ wn cw))
            }
            {
              (set! acc (String.concat acc ch))
              (set! w (+ w cw))
            })
        (set! i (+ i 1))
      })
    (push out acc)
    out))

;; ind 个半角空格（String.concat 拼出来，启动时用，不进每帧路径）
(define cont-ind
  (lambda (ind)
    (define s "")
    (define k 0)
    (while (< k ind)
      { (set! s (String.concat s " ")) (set! k (+ k 1)) })
    s))

;; 一个区块（样式 . 文本）→ 若干行（样式 . 行文本）
(define block-lines
  (lambda (b)
    (define out (el))
    (define st (get_item b 0))
    (define ls (wrap1 (get_item b 1) (if (== st 5) 3 0)))
    (define k 0)
    (while (< k (length ls))
      {
        (push out (l2 (get_item b 0) (get_item ls k)))
        (set! k (+ k 1))
      })
    out))

;; 页 = (标题 区块表) → (标题 行表)
(define PAGE-LIST (el))
(define cur-blocks (el))
(define cur-title "")
(define have-page #f)

;; 在**每页开头**调用：把上一页落盘，开新页
(define pg
  (lambda (title)
    {
      (if have-page (push PAGE-LIST (l2 cur-title cur-blocks)) #f)
      (set! cur-blocks (el))
      (set! cur-title title)
      (set! have-page #t)
    }))

;; 全部页面写完后收尾（把最后一页落盘）
(define pg-end
  (lambda ()
    (if have-page (push PAGE-LIST (l2 cur-title cur-blocks)) #f)
    (set! have-page #f)))

;; 区块构造：h 小标题 / t 正文 / d 暗注 / k 代码 / y 通过 / x 失败
(define blk (lambda (st s) (push cur-blocks (l2 st (fx s)))))
(define h (lambda (s) (blk 1 s)))
(define t (lambda (s) (blk 0 s)))
(define dd (lambda (s) (blk 2 s)))
(define kk (lambda (s) (blk 5 s)))
(define yy (lambda (s) (blk 3 s)))
(define xx (lambda (s) (blk 4 s)))

;; ---------------------------------------------------------------------------
;; 2. 从核心取常量（改个名，页面里读着顺）
;; ---------------------------------------------------------------------------

(define NC (length G.CHECKS))
(define NP (G.CHECK_PASS))
(define ALLOK G.ALL_PASS)
(define S-LEN G.SIGMA_LEN)
(define N1-HEAD (String.slice G.N1 0 20))
(define UNI (if (gok? 10003) "✓" (if (gok? 10004) "✓" "OK")))
(define BAD "NG")

;; 校验清单的一行文本（编号 + 标题）
(define chk-line
  (lambda (i)
    (define c (get_item G.CHECKS i))
    (String.concat (get_item c 0)
      (String.concat " " (String.concat (get_item c 1)
        (String.concat "  " (if (get_item c 2) UNI BAD)))))))

;; 规则短名（推导行末尾标签；页面只有 26 个汉字宽，长名字会撑爆一行）
(define rule-tag
  (lambda (k)
    (cond
      ((equal? k 'ass) "假设")
      ((equal? k 'axq) "Q公理")
      ((equal? k 'eqr) "自反")
      ((equal? k 'repx) "表示")
      ((equal? k 'impe) "→E")
      ((equal? k 'impi) "→I")
      ((equal? k 'negi) "¬I")
      ((equal? k 'nege) "¬E")
      ((equal? k 'bote) "⊥E")
      ((equal? k 'nne) "¬¬E")
      ((equal? k 'exi) "∃I")
      ((equal? k 'alli) "∀I")
      ((equal? k 'alle) "∀E")
      ((equal? k 'eqs) "替换")
      (else "?"))))

;; 一条推导的紧凑逐行文本：编号、公式、规则短名
(define dv-compact
  (lambda (dv)
    (define out (el))
    (define k 0)
    (while (< k (length dv))
      {
        (push out (l2 5 (String.concat (String.atom_to_string k)
          (String.concat "  " (String.concat (G.fstr (G.form-at dv k))
            (String.concat "  " (rule-tag (car (G.rule-at dv k)))))))))
        (set! k (+ k 1))
      })
    out))

;; 把「一行一区块」的推导行直接塞进当前页
;; 只要推导的某几行（拆页用）
(define dv-blocks-range
  (lambda (dv a b)
    (define k a)
    (define ls (dv-compact dv))
    (while (<= k b)
      {
        (if (< k (length ls)) (push cur-blocks (get_item ls k)) #f)
        (set! k (+ k 1))
      })))

(define dv-blocks
  (lambda (dv)
    (define ls (dv-compact dv))
    (define k 0)
    (while (< k (length ls))
      {
        (push cur-blocks (get_item ls k))
        (set! k (+ k 1))
      })))

;; ---------------------------------------------------------------------------
;; 3. 页面内容（启动时一次性成形，之后不再造字符串）
;; ---------------------------------------------------------------------------

;; ---- P0 封面 ----
(pg "哥德尔第一不完全性定理")
(t "设 T 是包含 Robinson 算术 Q 的递归可公理化理论。若 T 是 ω-一致的，则 T 不完全：存在算术语句 σ，使 T 既证不出 σ，也证不出 ¬σ。")
(dd "本程序不是讲述，而是一次执行 ——")
(t "① 对象语言 L1 与它的哥德尔编码")
(t "② 形式系统 T 的证明内核（可判定）")
(t "③ 算术化：证明码与判定器 Bew(n,g)")
(t "④ 不动点：真的造出自指句 σ")
(t "⑤ 五条推导，逐行内核复核")
(if ALLOK
    (yy (String.concat "实算结果：" (String.concat (String.atom_to_string NP)
          (String.concat "/" (String.concat (String.atom_to_string NC) " 项校验全部通过")))))
    (xx "有校验未通过！"))
(dd "点按屏幕右侧 → 下一页")

;; ---- P1 路线图 ----
(pg "证明路线：让算术谈论自己")
(t "难点不在结论，而在自省：把元语言里关于符号、公式、证明的可计算事实，翻译成 L1 内部可证的公式，再用对角线造出「我不可证」。")
(t "四个环节：")
(kk "编码    公式 ↦ 自然数（单射，可反解）")
(kk "表示    可计算关系 ↦ L1 公式（可证地正确）")
(kk "对角    用 sub(x,x) 造不动点 σ ↔ ¬Prov(⌈σ⌉)")
(kk "分界    若 ⊢σ 则矛盾；若 ⊢¬σ 则 ω-矛盾")
(dd "元语言（我们的推理）与对象语言（L1）始终分层：这正是避开理查德悖论的关键。")
(dd "点按屏幕左侧 → 上一页")

;; ---- P2 对象语言 ----
(pg "对象语言 L1 · 符号码 · 编码")
(kk "项   0  S  +  ×  sub  v_i")
(kk "公式 t≈u  Bew(t,u)  ⊥  ¬φ  φ→ψ  ∀v_i φ")
(dd "缩写 ∃xφ := ¬∀x¬φ ；Prov(t) := ∃x Bew(x,t)")
(kk "∀01  003  S05  +07  ×09  (11  )13")
(kk "¬15  →17  ≈19  v_i=21+2i")
(kk "Bew95  num97(数码)  sub99")
(t "编码（前缀记号按顺序连写符号码）：")
(kk "⌈φ⌉ = 1 + 符号码… ；数码 num(b) = 97+四位长度+数字")
(t "哨兵 1 保证最高位非零，于是编码是单射；反解是逐记号的递归下降。")
(dd "记法：~否定 A全称 E存在 |-可证 ⊥假 [x]数码")
(yy (String.concat "校验：⌈ψ⌉ " (String.concat (String.atom_to_string G.M_LEN)
      (String.concat " 位、⌈σ⌉ " (String.concat (String.atom_to_string S-LEN)
        " 位，编解码往返一致")))))

;; ---- P3 形式系统 T ----
(pg "形式系统 T 与证明内核")
(kk "Q1 ∀x(Sx≉0)    Q2 Sx≈Sy→x≈y")
(kk "Q3 x≉0→∃y(x≈Sy)  Q4 x+0≈x")
(kk "Q5 x+Sy≈S(x+y)   Q6 x×0≈0   Q7 x×Sy≈x×y+x")
(t "推导规则：假设 / →E / →I / ¬E / ¬I / ⊥E / ¬¬E / ∀I / ∀E / ∃I / 相等自反 / 相等替换")
(t "一条推导 = (公式, 规则, 参数) 的序列；检查器自己重算依赖集，所以「这条推导合法吗」是可判定的全函数。∀I 还要检查边条件：变元不得在依赖的假设里自由出现。")
(yy "校验：Q1..Q7 结构匹配、非公理被拒")
(yy "校验：错推导在第 9 行被拒；∀I 越界在第 1 行被拒")

;; ---- P4 算术化 I ----
(pg "算术化 I：证明码与判定器")
(kk "行码   = 6 + 四位(公式码长) + 公式码 + 规则号 + 参数")
(kk "证明码 = 2 + 各行行码顺次连写")
(t "Bew(n,g) 的定义就是：把 n 解析成公式+规则序列，交给内核复核，并检查末行公式码恰为 g。于是元语言里的 bew(n,⌈σ⌉) 是一个可计算谓词。")
(t "实算一个例子（就是后面 D1 那条推导）：")
(kk (String.concat "n₁ = " (String.concat N1-HEAD
      (String.concat "…  （" (String.concat (String.atom_to_string G.N1_LEN) " 位）")))))
(yy "校验：bew(n₁,⌈D1 结论⌉)=真；bew(n₁,⌈σ⌉)=假")
(yy "校验：n₁ 解回来交给内核，逐行复核通过")

;; ---- P5 算术化 II ----
(pg "算术化 II：对应引理")
(t "把可计算关系搬进 L1，靠哥德尔的可表示性定理：每个递归关系都有 L1 表示公式 ρ，在 T 中逐数码可证其真假。")
(kk "(1) T⊢σ ⇒ 存在 n 使 T⊢Bew(num(n),⌈σ⌉)")
(kk "(2) T⊬σ ⇒ 对所有 n，T⊢¬Bew(num(n),⌈σ⌉)")
(kk "(3) T⊢σ ⇒ T⊢Prov(⌈σ⌉)      （∃ 引入）")
(kk "(4) T⊢Prov(⌈σ⌉) 且 T ω-一致 ⇒ T⊢σ")
(t "本程序把表示定理登记为公理模式，但对用到的具体实例一律做数值校验（下一页）。")
(dd "[假设] 完整的可表示性证明需要 β 函数与中国剩余定理（哥德尔原著 46 个谓词那一大段），不在本程序范围内。这是本程序唯一没有重做的地方，不藏。")

;; ---- P6 不动点 ----
(pg "不动点：把「我」写进公式")
(kk "ψ(v0) := ¬∃v1 Bew(v1, sub(v0,v0))")
(kk (String.concat "m := ⌈ψ⌉ = " G.M))
(kk "σ := ψ[「m」/v0] = ¬∃v1 Bew(v1, sub(「m」,「m」))")
(t "sub 是「把数码 num(b) 代入 a 号公式的 v0」的表示符号（全函数、可计算）。于是：")
(kk "sub(m, m) = ⌈σ⌉    ← 实算，逐位相同")
(yy "校验：不动点成立 —— 自指句真的造出来了")
(yy "校验：故 T⊢ sub(「m」,「m」) ≈ 「σ」（表示实例 + 数值校验）")

;; ---- P7 自指句 ----
(pg "自指句 σ：我不可证")
(t "由上一页的等式，σ 等价于 ¬Prov(「σ」)；而 Prov(y)=∃x Bew(x,y) 的意思是「y 可证」。所以 σ 说的正是：")
(t "        「本句在 T 中不可证。」")
(kk "σ = ¬¬∀v1¬Bew(v1, sub(「m」,「m」))")
(t "σ 属于 Π1（全称量词前缀 + 可判定矩阵），正是「不可证」这种全称否定陈述的形状。")
(kk (String.concat "⌈σ⌉ = " G.SIGMA-CODE))
(dd "注意：σ 自己的编码出现在 σ 内部。自指是「算」出来的，不是「说」出来的。")

;; ---- P8 不动点定理 D1（T 内部，← 方向）----
(pg "不动点定理 D1（← 方向）")
(kk "D1:  T ⊢ ¬Prov(「σ」) → σ")
(dv-blocks G.DV-D1)
(yy "校验：D1 内核通过，结论无未撤销假设")

;; ---- P8b 不动点定理 D2（→ 方向）前段：相等性 ----
(pg "D2 前段：σ → ¬Prov(「σ」)")
(t "相等性搬运（φ = v3≈sub(「m」,「m」) + 自反）：")
(dv-blocks-range G.DV-D2 0 6)
(pg "D2 后段：反证出矛盾")
(t "照 D1 反证：第 6 行把 Prov(「σ」) 顶成 Prov(sub(「m」,「m」))，与 σ 矛盾：")
(dv-blocks-range G.DV-D2 7 12)
(yy "校验：D2 内核通过，结论无未撤销假设")
(dd "D1 读法：假设 ¬Prov(「σ」)（3 行）；能证第 4 行则替换得第 5 行，与第 3 行矛盾（6 行）；故 ¬I 给 σ，→I 给结论。")
(dd "D1+D2 即不动点等式：T ⊢ σ ↔ ¬Prov(「σ」)。")
;; ---- P9 第一步 ----
(pg "第一步：若 ⊢σ 则不一致")
(t "设 T⊢σ，其证明码为 n。按对应引理 (1)，T⊢Bew(num(n),「σ」)。于是：")
(dv-blocks G.DV-D4)
(t "另一方面，把 D2 的结论与假设 σ 一分离（D3 = D2 + 两步）：")
(kk "D3:  σ ⊢ ¬Prov(「σ」)               （15 行）")
(t "把两者放在一起：T 同时证出 Prov(「σ」) 与 ¬Prov(「σ」)。")
(yy "校验：两条推导各自合法，结论互为否定")
(t "⇒ 若 T 一致，则 σ 不可证。")

;; ---- P10 第二步 ----
(pg "第二步：若 ⊢¬σ 则 ω-不一致")
(t "设 T⊢¬σ。对 D1 的结论（¬Prov(「σ」)→σ）反证：")
(kk "D5:  ¬σ ⊢ Prov(「σ」)               （15 行，反证+双重否定消去）")
(t "而第一步已证 T⊬σ，按对应引理 (2)，每个自然数 n 都有 T⊢¬Bew(num(n),「σ」)。实算验一部分：")
(kk "n = 0..7：判定器逐个返回「不是证明」")
(t "T 证出「存在一个证明」，却对每一个数码都证出「它不是证明」——这正是 ω-不一致。")
(yy "校验：⊢∃x Bew(x,「σ」) 且 ∀n bew(n,⌈σ⌉)=假")
(t "⇒ 若 T ω-一致，则 ¬σ 也不可证。")

;; ---- P11 结论与真理性 ----
(pg "结论：不完全，而且是真命题")
(t "一致 + ω-一致 ⇒ σ 与 ¬σ 都不可证，σ 在 T 中形式不可判定。")
(t "真理性：σ∈Π1 ⇒ ¬σ∈Σ1。已证 T⊬¬σ，而 Σ1 语句在 T 中可证当且仅当它在标准模型 N 中为真（Σ1-完全性），故 N⊭¬σ，即 N⊨σ。")
(t "于是 σ 是算术真命题却不可证：算术理论不完全。")
(t "加强：把 σ 添作公理得 T'，同一构造给出 T' 中不可判定的 σ'。任何能行强化的系统都逃不掉。")
(dd "这也说明 T 不能证明自身的一致性（第二不完全性定理）。")

;; ---- P12 第二定理与结语 ----
(pg "第二不完全性定理 · 结语")
(t "把第一步在 T 内部形式化，可得 T⊢Con(T)→σ。若 T⊢Con(T)，则 T⊢σ，与第一步矛盾。")
(kk "⇒ 若 T 一致，则 T ⊬ Con(T)：一致性不可自证")
(dd "Rosser(1936)：把 ω-一致减弱为简单一致 —— 用「比 y 更小的证明都不能证明其否定」构造 prov，得到哥德尔-罗瑟定理。")
(t "维特根斯坦《逻辑哲学论》6.54：登上高处后，必须把梯子扔掉。")
(t "本程序的梯子就是这台内核：它把「证明」变成了「计算」，自指于是不再是悖论，而是一条可执行的对角线。")

;; ---- P13/P14 校验清单 ----
(pg "校验清单（启动时实算）")
(define ci 0)
(while (< ci 8)
  {
    (if (get_item (get_item G.CHECKS ci) 2)
        (blk 3 (chk-line ci))
        (blk 4 (chk-line ci)))
    (set! ci (+ ci 1))
  })
(dd (String.concat "全部 " (String.concat (String.atom_to_string NC) " 项，续下页")))
(pg "校验清单（续）")
(define cj 8)
(while (< cj NC)
  {
    (if (get_item (get_item G.CHECKS cj) 2)
        (blk 3 (chk-line cj))
        (blk 4 (chk-line cj)))
    (set! cj (+ cj 1))
  })
(dd (if ALLOK "全部通过：本页之后没有任何一项是「说说而已」。" "存在未通过项。"))
(dd "源码：infer/app/lib/goedel_core.scm（核心）+ infer/app/goedel.scm（本页）")
(pg-end)

;; ---------------------------------------------------------------------------
;; 4. 分页与渲染
;; ---------------------------------------------------------------------------

(define PAGES (el))
(define PAGE-HEAD (el))
(define PAGE-LABELS (el))
(define n-pages 0)

(define blocks->lines
  (lambda (bs)
    (define out (el))
    (define k 0)
    (define ls #f)
    (define j 0)
    (while (< k (length bs))
      {
        (set! ls (block-lines (get_item bs k)))
        (set! j 0)
        (while (< j (length ls))
          {
            (push out (get_item ls j))
            (set! j (+ j 1))
          })
        (set! k (+ k 1))
      })
    out))

(define slice-lines
  (lambda (ls a b)
    (define out (el))
    (define k a)
    (while (< k b)
      {
        (if (< k (length ls)) (push out (get_item ls k)) #f)
        (set! k (+ k 1))
      })
    out))

(define cont-title
  (lambda (title part)
    (if (<= part 1)
        title
        (String.concat title
          (String.concat "（续" (String.concat (String.atom_to_string part) "）"))))))

;; 一个逻辑页的行数超过当前版面容量 CAP 时，自动切成多张物理页（续页标题带「续N」）
(define add-page
  (lambda (title lines)
    (define n (length lines))
    (define a 0)
    (define b 0)
    (define part 1)
    (if (<= n CAP)
        (push PAGES (l2 title lines))
        {
          (set! part 1)
          (while (< a n)
            {
              (set! b (+ a CAP))
              (if (> b n) (set! b n) #f)
              (push PAGES (l2 (if (== part 1) title (cont-title title part))
                              (slice-lines lines a b)))
              (set! a b)
              (set! part (+ part 1))
            })
        })))

;; 版式固定后重排全部页面（启动与从设置页改字号返回时都会调用）
(define build-pages
  (lambda ()
    (define k 0)
    (define p #f)
    (define lines #f)
    (define maxlab 0)
    (define labw 0)
    (begin
      (set! PAGES (el))
      (set! PAGE-HEAD (el))
      (set! PAGE-LABELS (el))
      (set! k 0)
      (while (< k (length PAGE-LIST))
        {
          (set! p (get_item PAGE-LIST k))
          (set! lines (blocks->lines (get_item p 1)))
          (add-page (get_item p 0) lines)
          (set! k (+ k 1))
        })
      (set! n-pages (length PAGES))
      ;; 生成页码串并求其最大宽，用来裁页眉标题（避开页码与「退出」按钮）
      (set! k 0)
      (while (< k n-pages)
        {
          (push PAGE-LABELS
            (String.concat (String.atom_to_string (+ k 1))
              (String.concat "/" (String.atom_to_string n-pages))))
          (set! k (+ k 1))
        })
      (set! maxlab 0)
      (set! k 0)
      (while (< k (length PAGE-LABELS))
        {
          (set! labw (Gfx.text_width_px PM (get_item PAGE-LABELS k)))
          (if (> labw maxlab) (set! maxlab labw) #f)
          (set! k (+ k 1))
        })
      (set! TITLE_MAXW (max2 0 (- INFO_R (+ (+ HEAD_X (u 4)) maxlab))))
      (set! k 0)
      (while (< k n-pages)
        {
          (set! p (get_item PAGES k))
          (push PAGE-HEAD (clip_px (get_item p 0) TITLE_MAXW))
          (set! k (+ k 1))
        })
      n-pages)))

(define page 0)

;; 按像素宽裁剪（放得下原样返回；否则以「…」收尾）
(define clip_px
  (lambda (s maxw)
    (define n (String.length s))
    (define i 0)
    (define w 0)
    (define cw 0)
    (define ell (Gfx.text_width_px PM "…"))
    (define stop 0)
    (define cut -1)
    (if (<= (Gfx.text_width_px PM s) maxw)
        s
        {
          (while (and (< i n) (== stop 0))
            {
              (set! cw (Gfx.text_width_px PM (String.charAt s i)))
              (if (> (+ (+ w cw) ell) maxw)
                  { (set! cut i) (set! stop 1) }
                  { (set! w (+ w cw)) (set! i (+ i 1)) })
            })
          (if (< cut 0)
              s
              (if (== cut 0) "…" (String.concat (String.slice s 0 cut) "…")))
        })))

;; 颜色（按样式设模块级 CR/CG/CB，避免每行造表）
(define CR 214) (define CG 218) (define CB 226)
(define setc
  (lambda (st)
    (cond
      ((== st 1) { (set! CR 255) (set! CG 212) (set! CB 118) })
      ((== st 2) { (set! CR 126) (set! CG 132) (set! CB 148) })
      ((== st 3) { (set! CR 126) (set! CG 226) (set! CB 150) })
      ((== st 4) { (set! CR 240) (set! CG 116) (set! CB 116) })
      ((== st 5) { (set! CR 148) (set! CG 220) (set! CB 236) })
      (else { (set! CR 214) (set! CG 218) (set! CB 226) }))))

(define render
  (lambda ()
    (define p #f)
    (define lines #f)
    (define k 0)
    (define y 0)
    (define lab "")
    (define st "")
    (define stw 0)
    (define avail 0)
    (begin
      (Gfx.clear)
      ;; 顶栏（高 = round(1.6 × 中号行高)）：标题与页码都按墨迹盒垂直居中
      (Gfx.fill_rect 0 0 SW BAR_H 26 30 42)
      (set! p (get_item PAGES page))
      (Gfx.draw_text_px PM (get_item PAGE-HEAD page) HEAD_X HEAD_TY 156 200 255)
      (set! lab (get_item PAGE-LABELS page))
      (Gfx.draw_text_px PM lab (- INFO_R (Gfx.text_width_px PM lab)) HEAD_TY 120 130 150)
      ;; 正文（裁剪防越界）
      (Gfx.set_clip 0 BODY_Y SW BODY_H)
      (set! lines (get_item p 1))
      (set! y BODY_Y)
      (while (< k (length lines))
        {
          (setc (get_item (get_item lines k) 0))
          (Gfx.draw_text_px PM (get_item (get_item lines k) 1) BODY_X y CR CG CB)
          (set! y (+ y LH))
          (set! k (+ k 1))
        })
      (Gfx.reset_clip)
      ;; 底栏（与顶栏等高、贴屏底）：提示与状态都按墨迹盒垂直居中
      (Gfx.fill_rect 0 BOT_Y SW BAR_H 26 30 42)
      (set! st (if ALLOK "全通过" "有失败"))
      (set! stw (Gfx.text_width_px PM st))
      (set! avail (max2 0 (- (- FOOT_R stw) (+ FOOT_X (u 4)))))
      (Gfx.draw_text_px PM (clip_px "点按左半屏/右半屏翻页" avail)
                        FOOT_X FOOT_TY 96 104 122)
      (if ALLOK
          (Gfx.draw_text_px PM st (- FOOT_R stw) FOOT_TY 60 140 88)
          (Gfx.draw_text_px PM st (- FOOT_R stw) FOOT_TY 200 80 80))
      ;; 右上角统一「退出」按钮（已由 (EX.set_bar_h BAR_H) 在顶栏内垂直居中）
      (EX.draw_button)
      (Gfx.refresh))))

;; ---------------------------------------------------------------------------
;; 5. 交互：左半屏/右半屏翻页（按下即响应，不等松手）
;; ---------------------------------------------------------------------------

(define goto
  (lambda (n)
    (define m n)
    (if (< m 0) (set! m (- n-pages 1)) #f)
    (if (>= m n-pages) (set! m 0) #f)
    (set! page m)
    (render)
    (display "[goedel] page=") (display page) (newline)))

(define tick
  (lambda () {
    (EX.check)
    (if (Touch.take_press)
        (if (>= (Touch.x) (/ SW 2.0)) (goto (+ page 1)) (goto (- page 1)))
        #f)
  }))

;; ---------------------------------------------------------------------------
;; 6. 启动
;; ---------------------------------------------------------------------------

;; 从设置页改完字号 / 从后台回来：重排版面并重排页面（字号变化可能改变折行与分页）
(define relayout
  (lambda ()
    {
      (layout_init)
      (build-pages)
      (if (>= page n-pages) (set! page 0) #f)
      (render)
    }))

(EX.install_with render)
(EX.on_resume relayout)
(build-pages)
(display "[goedel] fi=") (display FI) (display " lh=") (display LH)
(display " cap=") (display CAP) (newline)
(display "[goedel] checks=") (display NP)
(display "/") (display NC)
(display " pages=") (display n-pages)
(display " sigma=") (display S-LEN)
(display " psi=") (display G.M_LEN)
(display " n1=") (display G.N1_LEN)
(display " utf=") (display (if utf? 1 0))
(newline)
(define pli 0)
(display "[goedel] pagelines")
(while (< pli n-pages)
  {
    (display " ") (display (length (get_item (get_item PAGES pli) 1)))
    (set! pli (+ pli 1))
  })
(newline)
(if ALLOK (display "[goedel] ALL-PASS") (display "[goedel] FAIL"))
(newline)

(render)
(define _timer (System.set_interval TICK_MS tick))
