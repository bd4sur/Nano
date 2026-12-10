;; ============================================================================
;; tex_layout.scm —— LaTeX 数学公式的盒子排版（TeX 风格的 atom 间距 + 四级字号）
;;
;; 输入：tex_parse.scm 产出的语法树
;; 输出：把绘制操作压进 tex_base 的操作缓冲，并返回整式尺寸 (宽 基线以上高 基线以下深)
;;
;; 排版模型（与 TeX 的对应关系）：
;;   · 字号四级：D（display，16px）/ T（text，12px）/ S（script，8.6px）/ SS（6.2px）；
;;     上下标降一级（D/T → S，S → SS），分式的分子分母降一级。
;;   · **字形来自 TeX 自备的矢量字库**（app/lib/tex_font.scm 光栅化 MathJax 字体）：
;;     字母/希腊字母走数学斜体、数字与运算符走正体、\mathfrak 是真 Fraktur、
;;     \mathcal 是真花体，∑ ∏ ∫ 与定界符取 Size1~4 的"变量尺寸"字形。
;;     宿主字模只在两个字库都没有该字符时兜底（汉字 \text、极端符号）。
;;   · atom 间距：8 个原子类（Ord Op Bin Rel Open Close Punct Inner）× 18 分制薄/中/厚
;;     空隙表，行首与 Bin 在 Bin/Op/Rel/Open/Punct 之后按 TeX 规则降为 Ord（一元负号）。
;;   · 分数轴（axis）取 0.26em：分式横线、大运算符的垂直中心都对齐到它。
;;   · 上下标：上标基线抬高 max(0.42em, 底高的 0.94 倍)，下标下移 0.2em，
;;     二者重叠时把下标再压低（TeX 规则 18 的简化）。
;;   · 定界符按内容高度现场绘制（小尺寸直接用字形，大尺寸用矢量曲线——
;;     位图括号纵向拉伸会退化成一根竖线）。
;;
;; 所有坐标单位为像素，原点在式子左端、基线 y=0（y 向下为正）。
;; 灵机约束：算术恒二参数、无 let/max/min/abs、块内不 define、cond 单表达式。
;;
;; 两个「行级」特性（不是盒子，而是改行内布局）：
;;   · 否定 \not：先排被否定符号，再在其包围盒上叠一道斜杠（盒子尺寸不变，原子类跟随底符）；
;;   · 公式编号 \tag{}：不占行内位置，整行排完后贴到行末（空 0.9em + 「(编号)」），
;;     盒子宽度随之右延——整式居中/等比缩放的宿主（App 与 Markdown）会带着编号一起缩放。
;; ============================================================================

(native Gfx)
(native Math)
(native String)

(import B "app/lib/tex_base.scm")
(import S "app/lib/tex_sym.scm")
(import F "app/lib/tex_font.scm")   ;; TeX 自备矢量字库（MathJax 字体的 Scheme 光栅化）

;; ---------------------------------------------------------------------------
;; 字号与字模
;; ---------------------------------------------------------------------------

;; 四级字号（px）。D 与 T **同号**（与 TeX 一致：\displaystyle 不改变基准字号，只改变
;; 分式的分子分母风格与大运算符尺寸/上下限位置）；S = 0.7×基准，SS = 0.45×基准。
(define EMS '(16 16 11.2 7.2))
(define emul 1.0)
(define  set_emul (lambda (k) (set! emul k)))
(define  get_emul (lambda () emul))
(define  em_of (lambda (st) (* (get_item EMS st) emul)))

;; ---- 字模选择（任意字号）---------------------------------------------------
;;
;; 字形是**按本征字号栅格化、再按 em/本征字号 缩放**绘制的（见 graphic.h 的
;; gfx_font_draw_glyph_scaled）。所以「挑哪个字模 id」直接决定清晰度：拿 16px 字模去画
;; 48px 的字是把位图放大 3 倍（糊），反之缩小则丢失细节。
;;
;; 本机可用字模有两类（见 graphics.h 的 GFX_FONT_ALPHA_*）：
;;   · **预置字库模式**（320×240 基本分辨率默认选它，`(Gfx.font_locked)` 为真）：
;;     只有 12px / 16px 两档烧录字模，其余字号在图形层内部回落到“尺寸最接近的烧录字模”
;;     —— 此时只能在这两档里挑，否则请求 24px 却拿到 16px 位图，再按 24 当本征尺寸
;;     缩放 → 整式凭空小掉 1/3（实测过）。
;;   · **矢量字体模式**（其它分辨率默认，或用户选了 TTF）：任意 px 都能精确栅格化。
;;     这时按 em 就近挑一档本征字号（误差最多 1.5×，且 6 档覆盖 12~36px）。
;;
;; fine_fonts 在每次 layout() 入口现查一次（宿主可能在两次排版之间换了字体）。
(define fine_fonts 0)
(define  pick_fonts (lambda () (set! fine_fonts (if (Gfx.font_locked) 0 1))))

;; 本征字号档（与 graphics.h 的 id 对应）：1=12px、2=16px、5=18px、3=24px、4=32px、6=36px
(define  font_of (lambda (em)
  (if (== fine_fonts 0)
      (if (>= em 13.5) 2 1)
      (if (< em 14.5) 1
        (if (< em 17.0) 2
          (if (< em 21.0) 5
            (if (< em 28.0) 3
              (if (< em 34.0) 4 6))))))))

(define  nat_of (lambda (fid)
  (if (== fid 2) 16
    (if (== fid 5) 18
      (if (== fid 3) 24
        (if (== fid 4) 32
          (if (== fid 6) 36 12)))))))

;; 当前字体状态（0 = 数学默认：字母斜、数字/运算符正；1 = 强制正体；2 = 强制斜体）
(define cur_it 0)
(define cur_bold 0)
;; 具名字体（\mathcal \mathscr \mathfrak \mathsf \mathtt）：-1 = 自动（按 it/bold 选）
(define cur_face -1)

;; 具名字体下的字形选择：该字体有就用，没有就退回自动选择
(define  face_pick (lambda (face cp it bold)
  (if (F.has face cp) `(,face 0) (F.pick cp it bold))))

;; ---------------------------------------------------------------------------
;; 字形度量缓存（同一次排版内同字符会反复出现；一次 native 调用约百条 VM 指令）
;; 记录形态：(fid cp 步进 上高 下深 位图宽)，单位=字模单位
;; ---------------------------------------------------------------------------

(define mcache (B.empty))
(define mmtmp #f)

(define  mc_get (lambda (fid cp)
  (define i 0)
  (define n (length mcache))
  (define e #f)
  (define r #f)
  (while (< i n)
    {
      (set! e (get_item mcache i))
      (if (and (== (get_item e 0) fid) (== (get_item e 1) cp))
          { (set! r e) (set! i n) }
          (set! i (+ i 1)))
    })
  (if r
      r
      {
        (set! mmtmp (Gfx.glyph_metrics fid cp))
        (if (null? mmtmp)
            (set! r `(,fid ,cp 0 0 0 0 0))
            (set! r `(,fid ,cp ,(get_item mmtmp 0) ,(get_item mmtmp 1)
                           ,(get_item mmtmp 2) ,(get_item mmtmp 3) ,(get_item mmtmp 4))))
        (if (< (length mcache) 128) (push mcache r) #f)
        r
      })))

;; ---------------------------------------------------------------------------
;; 原子类与间距
;;   0=Ord 1=Op 2=Bin 3=Rel 4=Open 5=Close 6=Punct 7=Inner，-1=不成原子（空白节点）
;; ---------------------------------------------------------------------------

(define BINOPS '(43 45 177 8723 215 183 247 8727 8902 8746 8745 8853 8855 8857
                 8854 8728 8846 8852 8851 8726 8743 8744 8901))
(define RELOPS '(61 60 62 8804 8805 8800 8776 8764 8771 8773 8801 8733 8810 8811
                 8869 8741 8712 8713 8715 8834 8835 8838 8839 8594 8592 8596
                 8658 8656 8660 8614 8593 8595 8597 8599 8600 8756 8755 8866
                 8867 8784 8781 8826 8827 8828 8829 8842 8843 8739 8740 8904
                 8871 8872 8598 8601 8618 8652 8663 8776 8784 58))
(define OPENOPS '(40 91 123 10216 8970 8968))
(define CLOSEOPS '(41 93 125 10217 8971 8969 33 63))
(define PUNCTOPS '(44 59))

(define  mem_int (lambda (cp lst)
  (define i 0)
  (define n (length lst))
  (define r #f)
  (while (< i n)
    {
      (if (== (get_item lst i) cp) { (set! r #t) (set! i n) } (set! i (+ i 1)))
    })
  r))

(define  char_cls (lambda (cp)
  (cond
    ((mem_int cp BINOPS) 2)
    ((mem_int cp RELOPS) 3)
    ((mem_int cp OPENOPS) 4)
    ((mem_int cp CLOSEOPS) 5)
    ((mem_int cp PUNCTOPS) 6)
    (else 0))))

;; 行主序 8×8：thin=1 med=2 thick=3（单位 1/18 em）；Bin 行的 "*" 位置填 med（不可达）
(define SPTAB
  '(0 1 2 3 0 0 0 1
    1 1 2 3 0 0 0 1
    2 2 2 2 2 2 2 2
    3 3 2 0 3 0 0 3
    0 0 2 0 0 0 0 0
    0 1 2 3 0 0 0 1
    1 1 2 1 1 1 1 1
    1 1 2 3 1 0 1 1))

(define  space_of (lambda (prev cur st)
  (define v (get_item SPTAB (+ (* prev 8) cur)))
  (if (== v 0) 0.0 (* v (/ (em_of st) 18)))))

;; 数学斜体的字符集：拉丁字母、希腊小写、少数变体字母
(define  italic_ch (lambda (cp)
  (or (and (>= cp 65) (<= cp 90))
      (and (>= cp 97) (<= cp 122))
      (and (>= cp 945) (<= cp 969))
      (== cp 1013) (== cp 977) (== cp 981) (== cp 1009) (== cp 1008)
      (== cp 305) (== cp 567))))

;; ---------------------------------------------------------------------------
;; 节点类
;; ---------------------------------------------------------------------------

(define  cls_of (lambda (node)
  (define tag #f)
  (define r 0)
  (if (not node) 0
    {
  (set! tag (get_item node 0))
  (cond
    ((equal? tag "c") (char_cls (get_item node 1)))
    ((equal? tag "o") 1)
    ((equal? tag "f") 7)
    ((equal? tag "s") (cls_of (get_item node 1)))
    ((equal? tag "n") (cls_of (get_item node 1)))
    ((equal? tag "r") 0)
    ((equal? tag "d") 7)
    ((equal? tag "a") (cls_of (get_item node 2)))
    ((equal? tag "k") -1)
    ((equal? tag "T") -1)
    ((equal? tag "m") 0)
    ((equal? tag "F")
      {
        (set! r (get_item node 2))
        (if (null? r) 0 (cls_of (get_item r 0)))
      })
    ((equal? tag "g")
      {
        (set! r (get_item node 1))
        (if (null? r) 0 (cls_of (get_item r 0)))
      })
    (else 0))})))

;; ---------------------------------------------------------------------------
;; 单字符排版（emul2: 相对当前样式的额外字号倍数，大运算符用）
;; ---------------------------------------------------------------------------

(define  lay_char_em (lambda (cp st x y emul2)
  (define em (* (em_of st) emul2))
  (define sel #f)
  (define fid -1)
  (define faux 0)
  (define m #f)
  (define k 0.0)
  (define hfid (font_of em))
  (define hk 0.0)
  (define sh 0.0)
  (define e #f)
  (define adv 0.0)
  (define asc 0.0)
  (define dsc 0.0)
  (define ic 0.0)
  (define inkr 0.0)
  (define r #f)
  (set! hk (/ em (nat_of hfid)))
  (cond
    ((== cp 32) (set! r `(,(* 0.33 em) 0.0 0.0)))
    (else
      {
        ;; ① TeX 自备字库（MathJax 矢量字体）里的字形
        (set! sel (if (>= cur_face 0)
                      (face_pick cur_face cp cur_it cur_bold)
                      (F.pick cp cur_it cur_bold)))
        (set! fid (get_item sel 0))
        (set! faux (get_item sel 1))
        (cond
          ((>= fid 0)
            {
              (set! k (/ em 1000.0))
              (set! m (F.metrics fid cp))
              (set! adv (* (get_item m 0) k))
              (set! asc (* (get_item m 1) k))
              (set! dsc (* (get_item m 2) k))
              (set! ic (* (F.icorr fid cp) k))
              (B.v x y em 1.0 1.0 fid cp faux)
              ;; 墨迹右边界 = 左留白 + 墨迹宽（= xmax）
              (set! inkr (* (+ (get_item m 4) (get_item m 3)) k))
              (set! r `(,(B.mx (+ adv ic) inkr) ,(B.mx asc 0.0) ,(B.mx dsc 0.0)))
            })
          (else
            {
              ;; ② 回落：宿主字模（缺字的数学符号交给 tex_sym 的矢量笔画）
              (if (== cur_it 2)
                  (set! sh 0.2)
                  (if (and (== cur_it 0) (italic_ch cp)) (set! sh 0.2) #f))
              (set! e (mc_get hfid cp))
              (if (== (get_item e 5) 0)
                  (set! r (S.draw cp x y em hfid cur_bold))
                  (set! r #f))
              (if r
                  #f
                  {
                    (set! adv (* (get_item e 2) hk))
                    (set! asc (* (get_item e 3) hk))
                    (set! dsc (* (get_item e 4) hk))
                    (if (> sh 0) (set! ic (* 0.05 em)) #f)
                    (B.g x y em 1 1 cp sh cur_bold hfid)
                    (set! inkr (* hk (+ (get_item e 6) (get_item e 5))))
                    (if (> sh 0) (set! inkr (B.mx inkr (+ inkr (* (* sh asc) 0.55)))) #f)
                    (set! r `(,(B.mx (+ adv ic) inkr) ,(B.mx asc 0.0) ,(B.mx dsc 0.0)))
                  })
            }))
      }))
  r))

(define  lay_char (lambda (cp st x y) (lay_char_em cp st x y 1.0)))

;; ---------------------------------------------------------------------------
;; 正文（\text{}）：正体、空格 0.32em、缺字留空
;; ---------------------------------------------------------------------------

(define  lay_text (lambda (s st x y)
  (define em (em_of st))
  (define k (/ em 1000.0))
  (define hfid (font_of em))
  (define hk (/ em (nat_of hfid)))
  (define i 0)
  (define n (String.length s))
  (define pen x)
  (define cp 0)
  (define sel #f)
  (define fid -1)
  (define m #f)
  (define e #f)
  (define h 0.0)
  (define d 0.0)
  (define asc 0.0)
  (define dsc 0.0)
  (while (< i n)
    {
      (set! cp (String.charCodeAt i s))
      (cond
        ((== cp 32) (set! pen (+ pen (* 0.32 em))))
        ((== cp 126) (set! pen (+ pen (* 0.4 em))))   ;; ~ 作为空格
        (else
          {
            ;; \text{} 里的字：TeX 正体字库有就用它（西文/希腊），
            ;; 没有（汉字等）回落宿主字模——正文文字仍与文章同字体。
            (set! sel (F.pick cp 1 cur_bold))
            (set! fid (get_item sel 0))
            (cond
              ((>= fid 0)
                {
                  (set! m (F.metrics fid cp))
                  (B.v pen y em 1.0 1.0 fid cp (get_item sel 1))
                  (set! asc (* (get_item m 1) k))
                  (set! dsc (* (get_item m 2) k))
                  (set! h (B.mx h asc))
                  (set! d (B.mx d dsc))
                  (set! pen (+ pen (* (get_item m 0) k)))
                })
              (else
                {
                  (set! e (mc_get hfid cp))
                  (if (== (get_item e 5) 0)
                      (set! pen (+ pen (* 0.55 em)))
                      {
                        (B.g pen y em 1 1 cp 0 cur_bold hfid)
                        (set! asc (* (get_item e 3) hk))
                        (set! dsc (* (get_item e 4) hk))
                        (set! h (B.mx h asc))
                        (set! d (B.mx d dsc))
                        (set! pen (+ pen (* (get_item e 2) hk)))
                      })
                }))
          }))
      (set! i (+ i 1))
    })
  `(,(- pen x) ,h ,d)))

;; ---------------------------------------------------------------------------
;; 水平序列（含 atom 间距）
;; ---------------------------------------------------------------------------

(define  lay_row (lambda (nodes st x y)
  (define n (length nodes))
  (define i 0)
  (define prev -1)
  (define pen x)
  (define h 0.0)
  (define d 0.0)
  (define node #f)
  (define cls 0)
  (define sp 0.0)
  (define bx #f)
  ;; \tag{...}：标签不参与行内排版，等整行排完再贴到行末（见循环之后的处理）
  (define tagtxt #f)
  (define tb #f)
  (while (< i n)
    {
      (set! node (get_item nodes i))
      (if (equal? (get_item node 0) "T")
          (set! tagtxt (get_item node 1))
          {
            (set! cls (cls_of node))
            (if (and (== cls 2)
                     (or (== prev -1) (== prev 1) (== prev 2) (== prev 3) (== prev 4) (== prev 6)))
                (set! cls 0)
                #f)
            (set! sp (if (or (== prev -1) (== cls -1)) 0.0 (space_of prev cls st)))
            (set! pen (+ pen sp))
            (set! bx (lay node st pen y))
            (set! pen (+ pen (get_item bx 0)))
            (set! h (B.mx h (get_item bx 1)))
            (set! d (B.mx d (get_item bx 2)))
            (if (== cls -1) #f (set! prev cls))
          })
      (set! i (+ i 1))
    })
  ;; 公式编号：空 0.9em 后接「(n)」，盒子宽度随之向右延长（Markdown 阅读器与公式
  ;; App 都是整式居中/等比缩放，因此编号会跟着公式走而不是钉在屏幕右缘）。
  (if tagtxt
      {
        (set! pen (+ pen (* 0.9 (em_of st))))
        (set! tb (lay_text (String.concat "(" (String.concat tagtxt ")")) st pen y))
        (set! pen (+ pen (get_item tb 0)))
        (set! h (B.mx h (get_item tb 1)))
        (set! d (B.mx d (get_item tb 2)))
      }
      #f)
  `(,(- pen x) ,h ,d)))

;; ---------------------------------------------------------------------------
;; 上下标（普通原子）
;; ---------------------------------------------------------------------------

(define  italic_corr (lambda (node st)
  (define tag (get_item node 0))
  (define cp 0)
  (define sel #f)
  (define fid -1)
  (define k 0.0)
  (if (equal? tag "c")
      {
        (set! cp (get_item node 1))
        (set! sel (if (>= cur_face 0)
                      (face_pick cur_face cp cur_it cur_bold)
                      (F.pick cp cur_it cur_bold)))
        (set! fid (get_item sel 0))
        (if (< fid 0)
            0.0
            {
              (set! k (/ (em_of st) 1000.0))
              (* (F.icorr fid cp) k)
            })
      }
      0.0)))

(define  lay_ord_scripts (lambda (base sub sup st x y)
  (define em (em_of st))
  (define sst (if (<= st 1) 2 3))
  (define ic 0.0)
  (define bx #f)
  (define bw 0.0)
  (define bh 0.0)
  (define bd 0.0)
  (define sx 0.0)
  (define supsh 0.0)
  (define subdr 0.0)
  (define u0 0)
  (define ubx #f)
  (define uh 0.0)
  (define ud 0.0)
  (define uw 0.0)
  (define d0 0)
  (define dbx #f)
  (define dh 0.0)
  (define dd 0.0)
  (define dw 0.0)
  (define rw 0.0)
  (define need 0.0)
  (set! bx (lay base st x y))
  (set! bw (get_item bx 0))
  (set! bh (get_item bx 1))
  (set! bd (get_item bx 2))
  (set! ic (italic_corr base st))
  (set! sx (+ x (+ bw ic)))
  ;; 侧置上下标的垂直位置按 TeX 规则 18（非 limits 情形）：
  ;;   上标基线抬 u = 基数高 h − 0.4·x-height（且有下限 ≈0.42em）
  ;;   下标基线降 v = 基数深 d + 0.2·x-height（且有下限 ≈0.2em）
  ;; 早期写成「u = h − 0.06em、v = 固定 0.2em」：基数换成 TeX 字库后 ∑/∫ 的墨迹
  ;; 又高又深（h≈0.96em、d≈0.44em），u 直接顶到墨迹顶端、v 又完全没算深度 ——
  ;; 于是积分/求和的侧置上下限整体偏高（用户报的正是这个）。x-height 取 MathJax
  ;; 字库的 0.442em（Main: 442/1000）。
  (set! supsh (B.mx (* 0.42 em) (- bh (* 0.4 (* 0.442 em)))))
  (set! subdr (B.mx (* 0.2 em) (+ bd (* 0.2 (* 0.442 em)))))
  ;; 上标
  (if sup
      {
        (set! u0 (B.count))
        (set! ubx (lay sup sst sx (- y supsh)))
        (set! uw (get_item ubx 0))
        (set! uh (get_item ubx 1))
        (set! ud (get_item ubx 2))
      }
      #f)
  ;; 下标（先按名义位置排，再按与上标的重叠量压低）
  (if sub
      {
        (set! d0 (B.count))
        (set! dbx (lay sub sst sx (+ y subdr)))
        (set! dw (get_item dbx 0))
        (set! dh (get_item dbx 1))
        (set! dd (get_item dbx 2))
        (if sup
            {
              ;; 下标顶端不得高于上标底端（留 0.08em 间隙）
              (set! need (+ dh (+ (- 0 supsh) (+ ud (* 0.08 em)))))
              (if (> need subdr)
                  {
                    (B.shift d0 (B.count) 0.0 (- need subdr))
                    (set! subdr need)
                  }
                  #f)
            }
            #f)
      }
      #f)
  (set! rw (B.mx uw dw))
  `(,(B.sum3 (+ bw ic) rw (* 0.03 em))
    ,(B.mx bh (if sup (+ supsh uh) 0.0))
    ,(B.mx bd (if sub (+ subdr dd) 0.0)))))

;; ---------------------------------------------------------------------------
;; 大运算符本体（符号放大到轴线居中；名字用正体文本）
;; ---------------------------------------------------------------------------

(define LIMIT_OPS '(8721 8719 8720 8899 8898 8897 8896))

(define  lay_bigop_body (lambda (op st x y)
  (define kind (get_item op 1))
  (define val (get_item op 2))
  (define em (em_of st))
  (define need 0.0)
  (define d #f)
  (define sel #f)
  (define fid -1)
  (define sy 1.0)
  (define m #f)
  (define k 0.0)
  (define adv 0.0)
  (define h 0.0)
  (define dd 0.0)
  (define gy 0.0)
  (define r #f)
  (cond
    ((== kind 1)
      {
        ;; 名字型大运算符（\sin \lim …）：正体文本，坐在基线上
        (set! r (lay_text val st x y))
        r
      })
    (else
      {
        ;; 符号型（∑ ∏ ∫ ⋃ …）：TeX 的「变量尺寸运算符」在 Size1~4 字库里。
        ;; **display 级（st=0）用大号字形（Size2，约 1.4em）**，text/script 级用
        ;; Size1（约 1.0em）——与 TeX 的 display/text 变体一致（早期把小字级也取
        ;; 1.02em，恰好越过了 Size1 的 1.0em，反而挑了更大的 Size2）。
        (set! need (if (== st 0) (* 1.35 em) (* 0.98 em)))
        (set! d (F.delim val need 0.0 em))
        (if (not d)
            (lay_char_em val st x y (if (<= st 1) 1.45 1.0))
            {
              (set! fid (get_item d 0))
              (set! sy (get_item d 1))
              (set! m (F.metrics fid val))
              (set! k (/ em 1000.0))
              (set! adv (* (get_item m 0) k))
              (set! h (* (* (get_item m 1) k) sy))
              (set! dd (* (* (get_item m 2) k) sy))
              ;; 让**墨迹中心**落到数学轴线上（0.26em 上方，与分数线同高）。
              ;;   墨迹占 [gy-h, gy+dd]（y 向下），中心 = gy+(dd-h)/2 = -0.26em
              ;;   ⇒ gy = -0.26em + (h-dd)/2
              ;; 注意符号：早期写成 "-0.26em - (h-dd)/2"（把 TeX 里 (d-h) 的减数顺序
              ;; 写反了），∑/∫ 整体上浮约半行高——用户报的"求和号/积分号偏高"就是它。
              (set! gy (+ (- 0 (* 0.26 em)) (/ (- h dd) 2)))
              (B.v x gy em 1.0 sy fid val 0)
              `(,adv ,(- h gy) ,(+ dd gy))
            })
      }))))

;; 上下限版（\sum_{i=1}^{n}、\lim_{x\to 0}）
;; 三段（运算符、上限、下限）各自居中到最宽者；区间平移互不重叠（按发射顺序记界）。
(define  lay_limits (lambda (op sub sup st x y)
  (define em (em_of st))
  (define sst (if (<= st 1) 2 3))
  (define o0 0)
  (define o1 0)
  (define obx #f)
  (define ow 0.0)
  (define oh 0.0)
  (define od 0.0)
  (define p0 0)
  (define p1 0)
  (define pbx #f)
  (define pw 0.0)
  (define ph 0.0)
  (define pd 0.0)
  (define q0 0)
  (define q1 0)
  (define qbx #f)
  (define qw 0.0)
  (define qh 0.0)
  (define qd 0.0)
  (define tot 0.0)
  (set! o0 (B.count))
  (set! obx (lay_bigop_body op st x y))
  (set! o1 (B.count))
  (set! ow (get_item obx 0))
  (set! oh (get_item obx 1))
  (set! od (get_item obx 2))
  (set! tot ow)
  (if sup
      {
        (set! p0 (B.count))
        (set! pbx (lay sup sst x (- y oh)))
        (set! p1 (B.count))
        (set! pw (get_item pbx 0))
        (set! ph (get_item pbx 1))
        (set! pd (get_item pbx 2))
        (B.shift p0 p1 0.0 (- 0 (+ (* 0.14 em) pd)))
        (set! tot (B.mx tot pw))
      }
      #f)
  (if sub
      {
        (set! q0 (B.count))
        (set! qbx (lay sub sst x (+ y od)))
        (set! q1 (B.count))
        (set! qw (get_item qbx 0))
        (set! qh (get_item qbx 1))
        (set! qd (get_item qbx 2))
        (B.shift q0 q1 0.0 (+ (* 0.14 em) qh))
        (set! tot (B.mx tot qw))
      }
      #f)
  ;; 水平居中
  (if (> tot ow) (B.shift o0 o1 (/ (- tot ow) 2) 0.0) #f)
  (if (and sup (> tot pw)) (B.shift p0 p1 (/ (- tot pw) 2) 0.0) #f)
  (if (and sub (> tot qw)) (B.shift q0 q1 (/ (- tot qw) 2) 0.0) #f)
  `(,tot
    ,(if sup (B.sum3 (+ oh (* 0.14 em)) pd ph) oh)
    ,(if sub (B.sum3 (+ od (* 0.14 em)) qh qd) od))))

;; 同侧版（\int_0^1、\sin^2）：符号在左，上下标在右侧
(define  lay_side_scripts (lambda (op sub sup st x y)
  (define em (em_of st))
  (define sst (if (<= st 1) 2 3))
  (define obx #f)
  (define bw 0.0)
  (define bh 0.0)
  (define bd 0.0)
  (define sx 0.0)
  (define supsh 0.0)
  (define subdr 0.0)
  (define uw 0.0)
  (define uh 0.0)
  (define ud 0.0)
  (define dw 0.0)
  (define dh 0.0)
  (define dd 0.0)
  (define ubx #f)
  (define dbx #f)
  (define d0 0)
  (define need 0.0)
  (set! obx (lay_bigop_body op st x y))
  (set! bw (get_item obx 0))
  (set! bh (get_item obx 1))
  (set! bd (get_item obx 2))
  (set! sx (+ x (+ bw (* 0.16 em))))
  ;; 同侧上下标的位置同样按 TeX 规则 18（见 lay_ord_scripts 处的说明）：
  ;; 上标抬高 h − 0.4·x-height，下标降低 d + 0.2·x-height（x-height = 0.442em）。
  ;; 早期是「h − 0.12em」与「0.35·d（下限 0.2em）」：∫ 的深度只有 0.31em，0.35·d
  ;; 算出来 0.11em 低于下限，下标就固定贴在 0.2em —— 积分上下限因此悬在积分号中段。
  (set! supsh (B.mx (* 0.42 em) (- bh (* 0.4 (* 0.442 em)))))
  (set! subdr (B.mx (* 0.2 em) (+ bd (* 0.2 (* 0.442 em)))))
  (if sup
      {
        (set! ubx (lay sup sst sx (- y supsh)))
        (set! uw (get_item ubx 0))
        (set! uh (get_item ubx 1))
        (set! ud (get_item ubx 2))
      }
      #f)
  (if sub
      {
        (set! d0 (B.count))
        (set! dbx (lay sub sst sx (+ y subdr)))
        (set! dw (get_item dbx 0))
        (set! dh (get_item dbx 1))
        (set! dd (get_item dbx 2))
        (if sup
            {
              (set! need (+ dh (+ (- 0 supsh) (+ ud (* 0.08 em)))))
              (if (> need subdr)
                  {
                    (B.shift d0 (B.count) 0.0 (- need subdr))
                    (set! subdr need)
                  }
                  #f)
            }
            #f)
      }
      #f)
  `(,(B.sum4 bw (* 0.06 em) (B.mx uw dw) (* 0.03 em))
    ,(B.mx bh (if sup (+ supsh uh) 0.0))
    ,(B.mx bd (if sub (+ subdr dd) 0.0)))))

(define  lay_bigop_scripts (lambda (op sub sup st x y)
  (define lim (get_item op 3))
  (define kind (get_item op 1))
  (define val (get_item op 2))
  (define above #f)
  (set! above
    (cond
      ((== lim 1) #t)
      ((== lim 2) #f)
      ((== kind 1) (<= st 1))            ;; \lim \max 等：显示/正文样式都置下
      (else (and (<= st 1) (mem_int val LIMIT_OPS)))))
  (if above
      (lay_limits op sub sup st x y)
      (lay_side_scripts op sub sup st x y))))

;; ---------------------------------------------------------------------------
;; 分式 / 二项式系数
;; ---------------------------------------------------------------------------

(define  lay_frac (lambda (node st x y)
  (define num (get_item node 1))
  (define den (get_item node 2))
  (define ruleon (get_item node 3))
  (define em (em_of st))
  (define cst (B.mn (+ st 1) 3))
  (define axis (* 0.26 em))
  (define rth (B.mx 1.0 (* 0.055 em)))
  (define clr (* 0.16 em))
  (define pad (* 0.1 em))
  (define n0 0)
  (define nbx #f)
  (define n1 0)
  (define dbx #f)
  (define d1 0)
  (define nw 0.0)
  (define nh 0.0)
  (define nd 0.0)
  (define dw 0.0)
  (define dh 0.0)
  (define dd 0.0)
  (define w 0.0)
  (define ny 0.0)
  (define dy 0.0)
  (define r #f)
  (set! n0 (B.count))
  (set! nbx (lay num cst 0.0 0.0))
  (set! n1 (B.count))
  (set! dbx (lay den cst 0.0 0.0))
  (set! d1 (B.count))
  (set! nw (get_item nbx 0))
  (set! nh (get_item nbx 1))
  (set! nd (get_item nbx 2))
  (set! dw (get_item dbx 0))
  (set! dh (get_item dbx 1))
  (set! dd (get_item dbx 2))
  (set! w (+ (B.mx nw dw) (* 2 pad)))
  (set! ny (- 0 (+ axis (+ (/ rth 2) (+ clr nd)))))
  (set! dy (+ (- dh (- axis (/ rth 2))) clr))
  (B.shift n0 n1 (+ x (/ (- w nw) 2)) (+ y ny))
  (B.shift n1 d1 (+ x (/ (- w dw) 2)) (+ y dy))
  (if (== ruleon 1) (B.r x (- y (+ axis (/ rth 2))) w rth) #f)
  `(,w
    ,(B.sum4 axis (/ rth 2) clr (+ nd nh))
    ,(+ (- axis (/ rth 2)) (+ clr (+ dh dd))))))

;; ---------------------------------------------------------------------------
;; 根号：矢量绘制（钩+斜杆+横线），指数放在左上
;; ---------------------------------------------------------------------------

(define  lay_sqrt (lambda (node st x y)
  (define idx (get_item node 1))
  (define body (get_item node 2))
  (define em (em_of st))
  (define b0 0)
  (define bbx #f)
  (define bw 0.0)
  (define bh 0.0)
  (define bd 0.0)
  (define rth 0.0)
  (define lw 0.0)
  (define top 0.0)
  (define vtx 0.0)
  (define hgt 0.0)
  (define radw 0.0)
  (define i0 0)
  (define ibx #f)
  (define iw 0.0)
  (define ih 0.0)
  (define idx_shift 0.0)
  (set! rth (B.mx 1.0 (* 0.05 em)))
  (set! lw 0.9)
  (set! b0 (B.count))
  (set! bbx (lay body st 0.0 y))
  (set! bw (get_item bbx 0))
  (set! bh (get_item bbx 1))
  (set! bd (get_item bbx 2))
  ;; 上横线（上挑笔画的终点）贴着本体顶端；谷底（起笔与斜杆的交点）跟着本体的**深度**
  ;; 走 —— 这样分式/求和/积分/行列式这类又高又深的本体，左侧的根号也会完整覆盖。
  (set! top (- y (+ bh (* 0.16 em))))
  (set! vtx (+ y (+ bd (* 0.13 em))))
  (set! hgt (- vtx top))
  ;; 根号左侧的横向宽度随总高度增长（斜杆因此不会变成一条陡到看不清的竖线）
  (set! radw (+ (* 0.24 em) (* 0.20 hgt)))
  (B.shift b0 (B.count) (+ x radw) 0.0)
  ;; 起笔（左上→右下的短笔，v1 漏掉的就是这一笔）→ 谷底 → 长斜杆 → 上横线
  (B.l (+ x (* 0.01 em)) (- vtx (* 0.26 em)) (+ x (* 0.14 em)) vtx lw)
  (B.l (+ x (* 0.14 em)) vtx (+ x (- radw (* 0.08 em))) top lw)
  (B.r (+ x (- radw (* 0.10 em))) (- top (/ rth 2)) (+ bw (* 0.12 em)) rth)
  ;; 指数（n 次根）：贴在横线上方、斜杆顶端附近
  (if idx
      {
        (set! i0 (B.count))
        (set! ibx (lay idx 3 0.0 top))
        (set! iw (get_item ibx 0))
        (set! ih (get_item ibx 1))
        (set! idx_shift (- (* radw 0.8) iw))
        (if (< idx_shift 0.0) (set! idx_shift 0.0) #f)
        (B.shift i0 (B.count) (+ x idx_shift) (* 0.04 em))
      }
      #f)
  `(,(B.sum3 radw bw (* 0.06 em))
    ,(B.sum3 (- y top) (/ rth 2) (if idx (+ ih (* 0.1 em)) 0.0))
    ,(+ (- vtx y) (/ lw 2)))))

;; ---------------------------------------------------------------------------
;; 定界符：小尺寸用字形，大尺寸用矢量曲线
;; ---------------------------------------------------------------------------

;; 返回 (宽 上高 下深)
(define  draw_delim_vec (lambda (cp x y hr dr em)
  (define lw 0.9)
  (define H (+ hr dr))
  (define mid (- y (/ (- hr dr) 2)))
  (define top (- y hr))
  (define bot (+ y dr))
  (define w 0.0)
  (define PI (Math.PI))
  (cond
    ;; 圆括号：半椭圆。**方向务必核对**：圆心放在 (x+w, mid)、半径 = w 时，
    ;; 角度 0° 是"最右"、180° 是"最左"。左括号要经过 180°（90° → 270°），
    ;; 右括号才经过 0°（-90° → 90°）。早期左括号写成了 -90° → +90°（经过 0°），
    ;; 于是所有走高定界符路径的 `(` 都画成了 `)`——用户报的"左括号方向反了"正是它。
    ((== cp 40)
      {
        (set! w (+ (* 0.28 em) (* 0.12 H)))
        (B.arc (+ x w) mid w (/ H 2) (* 0.5 PI) (* 1.5 PI) 14 lw)
        `(,w ,hr ,dr)
      })
    ((== cp 41)
      {
        (set! w (+ (* 0.28 em) (* 0.12 H)))
        (B.arc x mid w (/ H 2) (/ PI 2) (- 0 (/ PI 2)) 14 lw)
        `(,w ,hr ,dr)
      })
    ;; 方括号：竖线 + 上下横挑
    ((== cp 91)
      {
        (set! w (* 0.3 em))
        (B.l (+ x (* 0.1 em)) top (+ x (* 0.1 em)) bot lw)
        (B.l (+ x (* 0.1 em)) top (+ x w) top lw)
        (B.l (+ x (* 0.1 em)) bot (+ x w) bot lw)
        `(,w ,hr ,dr)
      })
    ((== cp 93)
      {
        (set! w (* 0.3 em))
        (B.l (+ x (- w (* 0.1 em))) top (+ x (- w (* 0.1 em))) bot lw)
        (B.l x top (+ x (- w (* 0.1 em))) top lw)
        (B.l x bot (+ x (- w (* 0.1 em))) bot lw)
        `(,w ,hr ,dr)
      })
    ;; 花括号：**上下钩 + 竖段 + 中央尖角**四段拼（原实现是两个"半椭圆"，
    ;; 那画出来就是个圆括号，正是 "\left\{ … \right\}" 显示成 ( ) 的原因）。
    ((== cp 123)
      {
        (set! w (* 0.42 em))
        (B.brace_left x top mid bot w lw)
        `(,w ,hr ,dr)
      })
    ((== cp 125)
      {
        (set! w (* 0.42 em))
        (B.brace_right x top mid bot w lw)
        `(,w ,hr ,dr)
      })
    ;; 尖括号
    ((== cp 10216)
      {
        (set! w (* 0.32 em))
        (B.l (+ x w) top x mid lw)
        (B.l x mid (+ x w) bot lw)
        `(,w ,hr ,dr)
      })
    ((== cp 10217)
      {
        (set! w (* 0.32 em))
        (B.l x top (+ x w) mid lw)
        (B.l (+ x w) mid x bot lw)
        `(,w ,hr ,dr)
      })
    ;; 竖线
    ((== cp 124)
      {
        (set! w (* 0.14 em))
        (B.l (+ x (* 0.07 em)) top (+ x (* 0.07 em)) bot lw)
        `(,w ,hr ,dr)
      })
    ((== cp 8214)
      {
        (set! w (* 0.3 em))
        (B.l (+ x (* 0.08 em)) top (+ x (* 0.08 em)) bot lw)
        (B.l (+ x (* 0.22 em)) top (+ x (* 0.22 em)) bot lw)
        `(,w ,hr ,dr)
      })
    ;; 地板/天花板
    ((== cp 8970)
      {
        (set! w (* 0.3 em))
        (B.l (+ x (* 0.1 em)) top (+ x (* 0.1 em)) (- bot (/ lw 2)) lw)
        (B.l (+ x (* 0.1 em)) (- bot (/ lw 2)) (+ x w) (- bot (/ lw 2)) lw)
        `(,w ,hr ,dr)
      })
    ((== cp 8971)
      {
        (set! w (* 0.3 em))
        (B.l (+ x (- w (* 0.1 em))) top (+ x (- w (* 0.1 em))) (- bot (/ lw 2)) lw)
        (B.l x (- bot (/ lw 2)) (+ x (- w (* 0.1 em))) (- bot (/ lw 2)) lw)
        `(,w ,hr ,dr)
      })
    ((== cp 8968)
      {
        (set! w (* 0.3 em))
        (B.l (+ x (* 0.1 em)) (+ top (/ lw 2)) (+ x (* 0.1 em)) bot lw)
        (B.l (+ x (* 0.1 em)) (+ top (/ lw 2)) (+ x w) (+ top (/ lw 2)) lw)
        `(,w ,hr ,dr)
      })
    ((== cp 8969)
      {
        (set! w (* 0.3 em))
        (B.l (+ x (- w (* 0.1 em))) (+ top (/ lw 2)) (+ x (- w (* 0.1 em))) bot lw)
        (B.l x (+ top (/ lw 2)) (+ x (- w (* 0.1 em))) (+ top (/ lw 2)) lw)
        `(,w ,hr ,dr)
      })
    ;; 其他：把字形纵向拉伸兜底
    (else
      {
        (set! w (* 0.45 em))
        (B.g x y em 1 1.35 0 0 cur_bold (font_of em))
        `(,w ,hr ,dr)
      }))))

;; 定界符：优先用 TeX 自备字库的 Size1~4 字形（纵向可拉伸），
;; 字库里没有的才落到矢量曲线（tex_layout 的 draw_delim_vec）。
;; 返回 (宽 上高 下深)
(define  draw_delim (lambda (cp x y hr dr em)
  (define d #f)
  (define fid -1)
  (define sy 1.0)
  (define m #f)
  (define k 0.0)
  (define adv 0.0)
  (define asc 0.0)
  (define dsc 0.0)
  (define gy 0.0)
  (define cy 0.0)
  (set! d (F.delim cp hr dr em))
  (cond
    (d
      {
        (set! fid (get_item d 0))
        (set! sy (get_item d 1))
        (set! m (F.metrics fid cp))
        (set! k (/ em 1000.0))
        (set! adv (* (get_item m 0) k))
        (set! asc (* (* (get_item m 1) k) sy))
        (set! dsc (* (* (get_item m 2) k) sy))
        ;; 墨迹纵向中心对齐到本体中心：基线 = 中心 - (下深-上高)/2
        (set! cy (+ y (/ (- dr hr) 2)))
        (set! gy (- cy (/ (- dsc asc) 2)))
        (B.v x gy em 1.0 sy fid cp 0)
        `(,adv ,(B.mx asc hr) ,(B.mx dsc dr))
      })
    (else (draw_delim_vec cp x y hr dr em)))))

(define  lay_delim (lambda (node st x y)
  (define open (get_item node 1))
  (define close (get_item node 2))
  (define body (get_item node 3))
  (define em (em_of st))
  (define b0 0)
  (define bbx #f)
  (define bw 0.0)
  (define bh 0.0)
  (define bd 0.0)
  (define hr 0.0)
  (define dr 0.0)
  (define obx #f)
  (define cbx #f)
  (define ow 0.0)
  (define cw 0.0)
  (define oh 0.0)
  (define od 0.0)
  (define ch 0.0)
  (define cd 0.0)
  (define b1 0)
  (set! b0 (B.count))
  (set! bbx (lay body st 0.0 y))
  (set! b1 (B.count))
  (set! bw (get_item bbx 0))
  (set! bh (get_item bbx 1))
  (set! bd (get_item bbx 2))
  (set! hr (+ bh (* 0.1 em)))
  (set! dr (+ bd (* 0.1 em)))
  ;; 先按内容高度决定开括号尺寸（只算宽度，不发射操作）
  (if open
      {
        (set! obx (draw_delim open x y hr dr em))
        (set! ow (get_item obx 0))
        (set! oh (get_item obx 1))
        (set! od (get_item obx 2))
      }
      #f)
  (B.shift b0 b1 (+ x ow) 0.0)
  (if close
      {
        (set! cbx (draw_delim close (+ x (+ ow bw)) y hr dr em))
        (set! cw (get_item cbx 0))
        (set! ch (get_item cbx 1))
        (set! cd (get_item cbx 2))
      }
      #f)
  `(,(B.sum3 ow bw cw) ,(B.mx bh (B.mx oh ch)) ,(B.mx bd (B.mx od cd)))))

;; ---------------------------------------------------------------------------
;; 重音 / 上划线 / 下划线
;; ---------------------------------------------------------------------------

;; 把字形重音（^ ~ 等）画在本体上方：按**墨迹底边**定位（这些字形的墨迹全在基线上方，
;; desc 为负，直接按基线摆会浮空一大截）。
;; 返回：重音相对本体顶端的高度贡献。
;; 把字形重音画在本体上方（按**墨迹盒**定位与横向拉伸），返回重音带来的额外高度。
;;   要点：重音字形（ˆ ˜ ˙ ¨ ´ ↝）的墨迹并不在基线上——它们的上高/下深都是"基线上方
;;   的一段"，而且组合记号（如 U+20D7 ↝）的步进可能是 0。所以横向定位与拉伸都必须
;;   用墨迹盒（xmin/宽），不能用步进。
;;   字库里没有的重音回落宿主字模。
;; 可横向拉伸的重音：ˆ(U+02C6) ˜(U+02DC) ↝(U+20D7)
(define  acc_stretchy (lambda (cp)
  (if (== cp 710) #t (if (== cp 732) #t (if (== cp 8407) #t #f)))))

(define  lay_accent_glyph (lambda (cp bw bh x y em)
  (define sel (F.pick cp 1 0))
  (define fid (get_item sel 0))
  (define m #f)
  (define k (/ em 1000.0))
  (define inkx 0.0)
  (define inkw 0.0)
  (define asc 0.0)
  (define dsc 0.0)
  (define sx 1.0)
  (define gap (* 0.05 em))
  (define gx 0.0)
  (define gy 0.0)
  (define hfid 0)
  (define hk 0.0)
  (define e #f)
  (cond
    ((>= fid 0)
      {
        (set! m (F.metrics fid cp))
        (set! inkx (* (get_item m 4) k))
        (set! inkw (* (get_item m 3) k))
        (set! asc (* (get_item m 1) k))
        (set! dsc (* (get_item m 2) k))
        (if (< inkw 0.01) (set! inkw 0.01) #f)
        ;; 宽本体：可拉伸的重音（ˆ ˜ ↝）横向拉到本体宽的 0.9（TeX 的宽重音做法）；
        ;; 点/双点/锐音符这类**不可拉伸**（拉长了就成了横杠/怪形）。
        (if (and (acc_stretchy cp) (> bw (* 1.15 inkw)))
            (set! sx (/ (* 0.9 bw) inkw))
            #f)
        ;; 墨迹左缘居中：penx = x + (bw - inkw*sx)/2 - inkx*sx
        (set! gx (- (+ x (/ (- bw (* inkw sx)) 2)) (* inkx sx)))
        ;; 墨迹底边贴在本体顶上（间隔 gap）
        (set! gy (- (- (- y bh) gap) dsc))
        (B.v gx gy em sx 1.0 fid cp 0)
        (+ gap (+ asc dsc))
      })
    (else
      {
        (set! hfid (font_of em))
        (set! hk (/ em (nat_of hfid)))
        (set! e (mc_get hfid cp))
        (set! inkx (* (get_item e 6) hk))
        (set! asc (* (get_item e 3) hk))
        (set! dsc (* (get_item e 4) hk))
        (set! gx (+ x (/ (- bw (* (get_item e 2) hk)) 2)))
        (set! gy (- (- (- y bh) gap) dsc))
        (B.g gx gy em 1 1 cp 0 cur_bold hfid)
        (+ gap (+ asc dsc))
      }))))

(define  lay_accent (lambda (node st x y)
  (define name (get_item node 1))
  (define body (get_item node 2))
  (define em (em_of st))
  (define b0 0)
  (define bbx #f)
  (define bw 0.0)
  (define bh 0.0)
  (define bd 0.0)
  (define rth 0.0)
  (define lw 0.0)
  (define ly 0.0)
  (define ah 0.0)
  (define cy 0.0)
  (define hw 0.0)
  (define cx 0.0)
  (set! b0 (B.count))
  (set! bbx (lay body st x y))
  (set! bw (get_item bbx 0))
  (set! bh (get_item bbx 1))
  (set! bd (get_item bbx 2))
  (set! rth (B.mx 1.0 (* 0.055 em)))
  (set! lw 0.9)
  (set! cx (+ x (/ bw 2)))          ;; 重音一律以**本体中心**为基准
  (cond
    ((or (equal? name "overline") (equal? name "bar"))
      {
        (set! ly (- y (+ bh (* 0.14 em))))
        (B.r (- x (* 0.02 em)) (- ly (/ rth 2)) (+ bw (* 0.04 em)) rth)
        `(,bw ,(+ bh (+ (* 0.14 em) (/ rth 2))) ,bd)
      })
    ((equal? name "underline")
      {
        (set! ly (+ y (+ bd (* 0.12 em))))
        (B.r (- x (* 0.02 em)) ly (+ bw (* 0.04 em)) rth)
        `(,bw ,bh ,(+ bd (+ (* 0.12 em) rth)))
      })
    ((equal? name "vec")
      {
        (set! ah (lay_accent_glyph 8407 bw bh x y em))  ;; ↝ U+20D7（组合右箭头）
        `(,bw ,(+ bh ah) ,bd)
      })
    ((equal? name "vecleft")
      {
        (set! cy (- y (+ bh (* 0.1 em))))
        (set! hw (* 0.16 em))
        (set! ah (* 0.14 em))
        (if (equal? name "vec")
            {
              (B.l (+ x (* 0.04 em)) cy (- (+ x bw) (* 0.04 em)) cy lw)
              (B.l (- (+ x bw) (* 0.04 em)) cy (- (+ x bw) (+ (* 0.04 em) ah)) (- cy ah) lw)
              (B.l (- (+ x bw) (* 0.04 em)) cy (- (+ x bw) (+ (* 0.04 em) ah)) (+ cy ah) lw)
            }
            {
              (B.l (+ x (* 0.04 em)) cy (- (+ x bw) (* 0.04 em)) cy lw)
              (B.l (+ x (* 0.04 em)) cy (+ (+ x (* 0.04 em)) ah) (- cy ah) lw)
              (B.l (+ x (* 0.04 em)) cy (+ (+ x (* 0.04 em)) ah) (+ cy ah) lw)
            })
        `(,bw ,(+ bh (+ (* 0.1 em) ah)) ,bd)
      })
    ((equal? name "hat")
      {
        (set! ah (lay_accent_glyph 710 bw bh x y em))   ;; ˆ U+02C6
        `(,bw ,(+ bh ah) ,bd)
      })
    ((equal? name "tilde")
      {
        (set! ah (lay_accent_glyph 732 bw bh x y em))   ;; ˜ U+02DC
        `(,bw ,(+ bh ah) ,bd)
      })
    ((equal? name "dot")
      {
        (set! ah (lay_accent_glyph 729 bw bh x y em))   ;; ˙ U+02D9
        `(,bw ,(+ bh ah) ,bd)
      })
    ((equal? name "ddot")
      {
        (set! ah (lay_accent_glyph 168 bw bh x y em))   ;; ¨ U+00A8
        `(,bw ,(+ bh ah) ,bd)
      })
    ((equal? name "acute")
      {
        (set! ah (lay_accent_glyph 180 bw bh x y em))   ;; ´ U+00B4
        `(,bw ,(+ bh ah) ,bd)
      })
    (else `(,bw ,bh ,bd)))))

;; ---------------------------------------------------------------------------
;; 否定（\not）：先排被否定的符号，再在其包围盒上从**左下到右上**叠一道斜杠
;; （TeX 的 \not 也是这么画的；字模里没有现成的 ∉ ∤ ∦ 一族，用叠笔比造字更可靠）。
;; ---------------------------------------------------------------------------

(define  lay_not (lambda (node st x y)
  (define inner (get_item node 1))
  (define em (em_of st))
  (define bx #f)
  (define w 0.0)
  (define h 0.0)
  (define d 0.0)
  (define lw 0.0)
  (define hh 0.0)
  (set! bx (lay inner st x y))
  (set! w (get_item bx 0))
  (set! h (B.mx (get_item bx 1) (* 0.42 em)))
  (set! d (get_item bx 2))
  (set! lw (B.mn (B.mx 0.8 (* 0.05 em)) 1.0))
  (set! hh (B.mx h (* 0.5 em)))
  (B.l (- x (* 0.02 em)) (+ y (+ d (* 0.02 em)))
       (+ (+ x w) (* 0.02 em)) (- y (+ hh (* 0.02 em))) lw)
  `(,w ,h ,d)))

;; ---------------------------------------------------------------------------
;; 字体切换
;; ---------------------------------------------------------------------------

(define  lay_font (lambda (node st x y)
  (define name (get_item node 1))
  (define nodes (get_item node 2))
  (define sb cur_bold)
  (define si cur_it)
  (define sf cur_face)
  (define r #f)
  (cond
    ;; \mathbf：正体粗
    ((equal? name "bf") { (set! cur_bold 1) (set! cur_it 1) (set! cur_face -1) })
    ;; \mathbb：TeX 双线体（本字库没有 blackboard 字形，用粗正体代替）
    ((equal? name "bb") { (set! cur_bold 1) (set! cur_it 1) (set! cur_face -1) })
    ((equal? name "rm") { (set! cur_it 1) (set! cur_face -1) })
    ((equal? name "it") { (set! cur_it 2) (set! cur_face -1) })
    ;; 花体 / 手写体 / 哥特体 / 无衬线 / 等宽：TeX 自备字库里有真字形
    ((equal? name "cal") { (set! cur_face F.F_CAL) (set! cur_it 1) })
    ((equal? name "scr") { (set! cur_face F.F_SCR) (set! cur_it 1) })
    ((equal? name "frak") { (set! cur_face F.F_FRAK) (set! cur_it 1) })
    ((equal? name "sf") { (set! cur_face F.F_SF) (set! cur_it 1) })
    ((equal? name "tt") { (set! cur_face F.F_TT) (set! cur_it 1) })
    ((equal? name "bfit") { (set! cur_bold 1) (set! cur_it 2) (set! cur_face -1) })
    (else #f))
  (set! r (lay_row nodes st x y))
  (set! cur_bold sb)
  (set! cur_it si)
  (set! cur_face sf)
  r))

;; ---------------------------------------------------------------------------
;; 矩阵 / 方程组 / aligned
;; ---------------------------------------------------------------------------

(define  lay_matrix (lambda (node st x y)
  (define kind (get_item node 1))
  (define rows (get_item node 2))
  (define gaps (get_item node 3))
  (define gn 0)
  (define em (em_of st))
  (define colgap (* 0.8 em))
  (define rowgap (* 0.45 em))
  (define r 0)
  (define c 0)
  (define ncell 0)
  (define cell #f)
  (define cw 0.0)
  (define rh 0.0)
  (define rd 0.0)
  (define totw 0.0)
  (define cbase 0.0)
  (define ytop 0.0)
  (define base 0.0)
  (define dx 0.0)
  (define ow 0.0)
  (define obx #f)
  (define cbx #f)
  (define cw2 0.0)
  (define hr 0.0)
  (define dr 0.0)
  (define align 0)
  (define off 0.0)
  (define rec #f)
  (define cells #f)
  ;; 矩阵的状态全部是**局部量**：单元格里可以再嵌一个矩阵（递归调用不会互相踩）
  (define mrowbuf (B.empty))   ;; 每行：cell 记录列表
  (define mrowrec (B.empty))   ;; 每行记录：(宽 上高 下深)
  (define mcolw (B.empty))     ;; 每列宽
  (define mncol 0)
  (define mnrow (length rows))
  (define mtotal 0.0)
  (define pad 0.0)
  (define mcellrec #f)
  (define mr #f)
  (define mst0 0)
  (define mbx #f)
  ;; `\\[4pt]` 这类可选行距：gaps[r] = (数值 是否em)，作用在第 r 行与第 r+1 行之间
  (set! gn (if (list? gaps) (length gaps) 0))
  (define gapv (lambda (r)
    (define gg '(0.0 0))
    (if (< r gn) (set! gg (get_item gaps r)) #f)
    (if (not (list? gg)) (set! gg '(0.0 0)) #f)
    (if (== (get_item gg 1) 1) (* (get_item gg 0) em) (get_item gg 0)))) 
  ;; ① 逐个单元格排版到原点，记录区间与尺寸
  (set! r 0)
  (while (< r mnrow)
    {
      (set! cells (get_item rows r))
      (set! ncell (length cells))
      (set! mr (B.empty))
      (set! rh 0.0)
      (set! rd 0.0)
      (set! c 0)
      (while (< c ncell)
        {
          (set! mst0 (B.count))
          (set! mbx (lay `("g" ,(get_item cells c)) st 0.0 0.0))
          (set! mcellrec `(,mst0 ,(- (B.count) mst0)
                           ,(get_item mbx 0) ,(get_item mbx 1) ,(get_item mbx 2)))
          (push mr mcellrec)
          (set! rh (B.mx rh (get_item mbx 1)))
          (set! rd (B.mx rd (get_item mbx 2)))
          (set! c (+ c 1))
        })
      (push mrowbuf mr)
      (push mrowrec `(,rh ,rd))
      (if (> ncell mncol) (set! mncol ncell) #f)
      (set! r (+ r 1))
    })
  ;; ② 列宽 = 该列最宽单元格
  (set! c 0)
  (while (< c mncol)
    {
      (set! cw 0.0)
      (set! r 0)
      (while (< r mnrow)
        {
          (set! mr (get_item mrowbuf r))
          (if (< c (length mr))
              (set! cw (B.mx cw (get_item (get_item mr c) 2)))
              #f)
          (set! r (+ r 1))
        })
      (push mcolw cw)
      (set! c (+ c 1))
    })
  ;; ③ 总宽与行基线
  (set! totw 0.0)
  (set! c 0)
  (while (< c mncol)
    {
      (set! totw (+ totw (get_item mcolw c)))
      (if (> c 0) (set! totw (+ totw colgap)) #f)
      (set! c (+ c 1))
    })
  (set! mtotal 0.0)
  (set! r 0)
  (while (< r mnrow)
    {
      (set! rec (get_item mrowrec r))
      (set! mtotal (+ mtotal (get_item rec 0)))
      (set! mtotal (+ mtotal (get_item rec 1)))
      (if (> r 0) (set! mtotal (+ mtotal (+ rowgap (gapv (- r 1))))) #f)
      (set! r (+ r 1))
    })
  ;; ④ 定界符宽度（先算，单元格整体右移让开）
  (set! hr (/ mtotal 2))
  (set! dr (- mtotal hr))
  (set! ow 0.0)
  (set! cw2 0.0)
  (set! pad (* 0.1 em))
  ;; 只有 1..6 有开定界符：matrix/array/gathered/smallmatrix(0) 与 aligned/split(7)
  ;; **没有定界符**。早期写成 (<= kind 6) 把 kind=0 也算了进去，而 delim_open 的兜底
  ;; 分支返回 '('，于是 \\begin{matrix}…\end{matrix} 被凭空套上一对圆括号
  ;; （配合 \\left|…\\right| 就表现为"行列式两端的高括号方向反了"）。
  (if (and (>= kind 1) (<= kind 6))
      {
        (set! obx (draw_delim (delim_open kind) x y hr dr em))
        (set! ow (+ (get_item obx 0) pad))
      }
      #f)
  ;; ⑤ 逐行逐列平移单元格
  (set! ytop (- y hr))
  (set! base ytop)
  (set! r 0)
  (while (< r mnrow)
    {
      (set! rec (get_item mrowrec r))
      (set! base (+ ytop (get_item rec 0)))
      (set! cbase x)
      (set! cells (get_item mrowbuf r))
      (set! c 0)
      (while (< c (length cells))
        {
          (set! mcellrec (get_item cells c))
          (set! align 0)
          (cond
            ((== kind 6) (set! align 0))                    ;; cases：左对齐
            ((== kind 7) (if (== (mod c 2) 0.0) (set! align 1) (set! align 0)))
            (else (set! align 2)))                          ;; 其余居中
          (set! off 0.0)
          (cond
            ((== align 0) (set! off 0.0))
            ((== align 1) (set! off (- (get_item mcolw c) (get_item mcellrec 2))))
            (else (set! off (/ (- (get_item mcolw c) (get_item mcellrec 2)) 2))))
          (set! dx (+ ow (+ cbase off)))
          (B.shift (get_item mcellrec 0)
                   (+ (get_item mcellrec 0) (get_item mcellrec 1))
                   dx (- base 0.0))
          (set! cbase (+ cbase (+ (get_item mcolw c) colgap)))
          (set! c (+ c 1))
        })
      (set! ytop (+ ytop (B.sum3 (get_item rec 0) (get_item rec 1) (+ rowgap (gapv r)))))
      (set! r (+ r 1))
    })
  ;; ⑥ 闭合定界符
  (if (and (>= kind 1) (<= kind 5))
      {
        (set! cbx (draw_delim (delim_close kind) (+ x (+ ow totw)) y hr dr em))
        (set! cw2 (+ (get_item cbx 0) pad))
      }
      #f)
  `(,(B.sum3 ow totw cw2) ,hr ,dr)))

(define  delim_open (lambda (kind)
  (cond ((== kind 1) 40) ((== kind 2) 91) ((== kind 3) 123)
        ((== kind 4) 124) ((== kind 5) 8214) ((== kind 6) 123) (else #f))))

(define  delim_close (lambda (kind)
  (cond ((== kind 1) 41) ((== kind 2) 93) ((== kind 3) 125)
        ((== kind 4) 124) ((== kind 5) 8214) (else #f))))

;; ---------------------------------------------------------------------------
;; 分发
;; ---------------------------------------------------------------------------

(define  lay (lambda (node st x y)
  (define tag #f)
  (if (not node) `(0.0 0.0 0.0)
    {
  (set! tag (get_item node 0))
  (cond
    ((equal? tag "c") (lay_char (get_item node 1) st x y))
    ((equal? tag "g") (lay_row (get_item node 1) st x y))
    ((equal? tag "f") (lay_frac node st x y))
    ((equal? tag "r") (lay_sqrt node st x y))
    ((equal? tag "s") (lay_scripts node st x y))
    ((equal? tag "o") (lay_bigop_body node st x y))
    ((equal? tag "n") (lay_not node st x y))
    ((equal? tag "T") `(0.0 0.0 0.0))       ;; 孤立的 \tag：已由 lay_row 消费，不占位
    ((equal? tag "d") (lay_delim node st x y))
    ((equal? tag "a") (lay_accent node st x y))
    ((equal? tag "t") (lay_text (get_item node 1) st x y))
    ((equal? tag "F") (lay_font node st x y))
    ((equal? tag "k") `(,(* (get_item node 1) (em_of st)) 0.0 0.0))
    ((equal? tag "m") (lay_matrix node st x y))
    ((equal? tag "x") (lay_text (get_item node 1) st x y))
    (else `(0.0 0.0 0.0)))})))

(define  lay_scripts (lambda (node st x y)
  (define base (get_item node 1))
  (define sub (get_item node 2))
  (define sup (get_item node 3))
  (if (equal? (get_item base 0) "o")
      (lay_bigop_scripts base sub sup st x y)
      (lay_ord_scripts base sub sup st x y))))

;; ---------------------------------------------------------------------------
;; 对外入口：排版一个公式树
;;   返回 (宽 上高 下深)；绘制操作在 tex_base 的缓冲里（下标 0..count-1）
;; ---------------------------------------------------------------------------

(define  layout (lambda (ast st)
  (B.reset)
  (set! mcache (B.empty))
  (set! cur_it 0)
  (set! cur_bold 0)
  (set! cur_face -1)
  (pick_fonts)                     ;; 宿主当前可用字模（预置字库 / 矢量字体），见 font_of
  (lay ast st 0.0 0.0)))
