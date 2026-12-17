;@id=mathjax
;@title=MathJax
;@version=2026-12-17
;; ============================================================================
;; mathjax.scm —— 灵机「LaTeX 公式排版」（类 MathJax 的数学公式渲染器）
;;
;; 2026-12：字形不再取自宿主全局字模，改用 **MathJax 的 TeX 矢量字库**（公式引擎自备
;; 字体，见 app/lib/tex_font.scm + tools/gen_tex_fonts.py）；字号仍是可变的（em 就是
;; 像素字号），因此缩放不再有"位图放大"的糊边。
;;
;; 输入：MathJax 兼容的 LaTeX 数学串（不含 $ 定界符）
;; 输出：按 TeX 规则的排版结果（D/T/S/SS 四级字号、atom 间距、分式轴线、
;;       按内容高度伸缩的定界符、大运算符的上下限……），直接画到帧缓冲上。
;;
;; 组成（本文件只做界面与交互，排版能力全部来自 lib/）：
;;   app/lib/tex_parse.scm   词法 + 语法分析（LaTeX 子集 → 语法树）
;;   app/lib/tex_layout.scm  盒子排版（TeX 风格的尺寸/间距/上下标/分式/根号/矩阵）
;;   app/lib/tex_sym.scm     字模里没有的数学符号（矢量绘制 / 字形翻转镜像合成）
;;   app/lib/tex_draw.scm    操作流绘制（视口裁剪 + 线段 Cohen–Sutherland 裁剪）
;;   app/lib/tex_base.scm    操作缓冲 + 曲线工具
;;
;; 支持的 LaTeX 子集（覆盖高等数学/普通物理常用写法）：
;;   分式 \frac \dfrac \tfrac \cfrac、二项式 \binom、根号 \sqrt[n]{}
;;   上下标 ^ _（含 \limits \nolimits）、大运算符 \sum \prod \int \iint \iiint \oint
;;   \bigcup \bigcap，带限函数名 \lim \max \min \sup \inf \det \gcd，正体函数名
;;   \sin \cos \tan \log \ln \exp …；\left( \right) 及 \big… 系列（含 \left.）
;;   重音 \vec \hat \tilde \bar \overline \underline \dot \ddot \acute
;;   字体 \mathrm \mathbf \mathit \mathcal \mathbb \mathfrak \mathscr \boldsymbol \pmb
;;   逻辑/证明论 \vdash \models \vDash \not\vdash \not\models \not\in \lnot \neg \forall \exists
;;   \nexists \aleph，音乐记号 \sharp \natural（哥德尔编码/解码），\lceil \rceil
;;   公式编号 \tag{}（贴在本行末尾，带括号），\begin{align} 的 & 列对齐
;;   正文 \text \mbox、空白 \, \; \: \! \quad \qquad
;;   矩阵/方程组/对齐 \begin{matrix|pmatrix|bmatrix|Bmatrix|vmatrix|Vmatrix|cases|aligned|gathered}
;;   希腊字母（大小写）、常用关系/运算/集合/箭头/杂项符号（缺字用矢量或字形变形补齐）
;;   Markdown 来源的容错：\\ 被写成 \\\\ 时按一个行分隔处理
;;   不支持的：自定义宏/宏包、\over 一类中缀形式、颜色、图片
;;
;; 交互：
;;   ◀ ▶ 切换内置示例公式；「编辑」弹出输入框（触屏软键盘含 \ { } ^ _）；
;;   − + 缩放（重新排版，不是位图放大），「1:1」回到自适应；公式区按住拖动可平移；
;;   右上角「退出」与硬 ESC 走全局确认框（app/lib/exit.scm）。
;;
;; 排版性能：一次排版的成本 ≈ 每个字形 1 次 native 度量调用 + 1 个绘制操作。
;; 所以只在「换公式 / 缩放 / 换字号」时重排，拖动平移只重画不重排；每拍只在脏时推屏。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Ui)
(native App)

(import EX "app/lib/exit.scm")
(import P "app/lib/tex_parse.scm")
(import L "app/lib/tex_layout.scm")
(import D "app/lib/tex_draw.scm")
(import B "app/lib/tex_base.scm")

;; ---------------------------------------------------------------------------
;; 画布与配色
;; ---------------------------------------------------------------------------

;; ---- 画布 / 设计基准（320x240 + 中号 12px / 行高 16）-----------------------
;; 全部版面以 320x240 固定版式为基准，按「画布尺寸 + 宿主语义中号字号」现算：
;;   · 顶栏（标题 / 页码 / 退出按钮）与底栏（6 枚按钮）高 = round(1.6 × 中号行高)，
;;     栏内文字按墨迹盒、按钮按矩形垂直居中；
;;   · 公式视口 = 顶栏底 .. 底栏顶 − 源文本行（一行中号行高），公式基准字号随中号字号
;;     等比缩放（原 320x240/12px 下 = 1），超宽/超高仍按原规则自动缩小重排；
;;   · 所有边距 / 间距 / 线宽按厚度比例 K 缩放。
(define DW 320.0)
(define DH 240.0)
(define SW 320)
(define SH 240)
(define SX 1.0)
(define SY 1.0)
(define SC 1.0)
(define KS 1.0)
(define K 1.0)
(define PMW 12)             ;; 宿主语义中号字号
(define PM 12)              ;; 有效中号字号（极端字号下逐 px 收小，下限 8）
(define LH 16)              ;; 中号行高
(define IH 11)              ;; 中号墨高（U+4E2D「中」）
(define BASE_EM 1.0)        ;; 公式基准字号倍率 = PM / 12

(define TOP_H 26)           ;; 顶栏高 = round(1.6 × LH)
(define BOT_H 26)           ;; 底栏高 = 顶栏高
(define BOT_Y 214)          ;; 底栏上沿（贴屏底）
(define SRC_H 16)           ;; 源文本行高（一行中号行高）
(define SRC_X 4)            ;; 源文本左缘
(define SRC_MAXW 312)       ;; 源文本可用宽
(define SRC_Y 200)          ;; 源文本墨迹顶（在源文本行内垂直居中）
(define VIEW_Y 26)          ;; 公式视口上沿
(define VIEW_H 172)         ;; 公式视口高
(define BORDER 1)           ;; 视口顶边线粗
(define VY 27)              ;; 公式裁剪区顶（= VIEW_Y + BORDER）
(define VHH 171)            ;; 公式裁剪区高（= VIEW_H - BORDER）
(define VMARGIN 4)          ;; 公式自动适配时的留白
(define TOP_TY 7)           ;; 顶栏文字墨迹顶（栏内垂直居中）
(define LAB_R 264)          ;; 页码右缘（退出按钮左侧）

(define BTN_MX 4)           ;; 底栏按钮左边距
(define BTN_MR 1)           ;; 底栏按钮右边距
(define BTN_GAP 3)          ;; 按钮间距
(define BTN_W 50)           ;; 按钮宽
(define BTN_H 18)           ;; 按钮高
(define BTN_Y 218)          ;; 按钮上沿（底栏内垂直居中）
(define BTN_PADX 6)         ;; 按钮标签左内边距
(define BF 12)              ;; 按钮标签字号（放不下时收小，下限 8）
(define BIH 11)             ;; 按钮标签墨高（对应 BF）
(define VBTY 221)           ;; 按钮标签墨迹顶（按钮内垂直居中）
(define TITLE "LaTeX 公式排版")

(define COL_BG_R 18)
(define COL_BG_G 20)
(define COL_BG_B 26)
(define COL_VIEW_R 26)
(define COL_VIEW_G 28)
(define COL_VIEW_B 36)
(define COL_FG_R 234)
(define COL_FG_G 236)
(define COL_FG_B 244)
(define COL_DIM_R 122)
(define COL_DIM_G 128)
(define COL_DIM_B 146)
(define COL_BTN_R 52)
(define COL_BTN_G 56)
(define COL_BTN_B 68)
(define COL_EDGE_R 96)
(define COL_EDGE_G 102)
(define COL_EDGE_B 120)
(define COL_ON_R 96)
(define COL_ON_G 168)
(define COL_ON_B 255)

;; ---------------------------------------------------------------------------
;; 内置示例公式（覆盖：分式/根号/上下标/大运算符/矩阵/方程组/对齐/重音/字体/正文）
;; ---------------------------------------------------------------------------

(define DEMOS '(
  "x=\\frac{-b\\pm\\sqrt{b^2-4ac}}{2a}"
  "e^{i\\pi}+1=0"
  "e^x=\\sum_{n=0}^{\\infty}\\frac{x^n}{n!}"
  "\\int_{-\\infty}^{\\infty}e^{-x^2}\\,dx=\\sqrt{\\pi}"
  "\\lim_{x\\to 0}\\frac{\\sin x}{x}=1"
  "\\frac{d}{dx}\\left(\\sin x\\right)=\\cos x"
  "\\vec{F}=m\\vec{a},\\quad \\vec{F}=-\\frac{Gm_1m_2}{r^2}\\hat{r}"
  "\\nabla\\times\\vec{E}=-\\frac{\\partial\\vec{B}}{\\partial t},\\quad \\nabla\\cdot\\vec{B}=0"
  "i\\hbar\\frac{\\partial\\psi}{\\partial t}=\\hat{H}\\psi"
  "\\oint_{\\partial S}\\vec{B}\\cdot d\\vec{l}=\\mu_0 I+\\mu_0\\varepsilon_0\\frac{d\\Phi_E}{dt}"
  "\\begin{pmatrix}a&b\\\\c&d\\end{pmatrix}\\begin{pmatrix}x\\\\y\\end{pmatrix}=\\begin{pmatrix}ax+by\\\\cx+dy\\end{pmatrix}"
  "\\begin{vmatrix}\\frac{a}{b}&1\\\\0&\\frac{c}{d}\\end{vmatrix}=\\frac{ad-bc}{bd}"
  "\\left\\{\\frac{1}{n}\\right\\}_{n=1}^{\\infty},\\qquad \\begin{pmatrix}1&0\\\\[4pt]0&1\\end{pmatrix}"
  "|x|=\\begin{cases}x,&x\\ge 0\\\\-x,&x<0\\end{cases}"
  "(a+b)^n=\\sum_{k=0}^{n}\\binom{n}{k}a^{n-k}b^k"
  "\\forall\\varepsilon>0,\\ \\exists\\delta>0:\\ |x-a|<\\delta\\Rightarrow|f(x)-f(a)|<\\varepsilon"
  "\\begin{aligned}a^2-b^2&=(a-b)(a+b)\\\\a^3\\pm b^3&=(a\\pm b)(a^2\\mp ab+b^2)\\end{aligned}"
  "\\text{欧拉公式：}e^{i\\theta}=\\cos\\theta+i\\sin\\theta"
  "m_1\\ddot{x}_1=-k(x_1-x_2),\\quad m_2\\ddot{x}_2=k(x_1-x_2)"
  "\\mathbb{R}^n\\to\\mathbb{R}^m,\\quad \\mathbf{v}=\\frac{d\\mathbf{r}}{dt}"
  ;; 逻辑/证明论（数理逻辑文章里的典型写法：推导符、满足关系、否定、哥德尔编码）
  "T\\vdash\\sigma\\ \\Leftrightarrow\\ \\mathrm{bew}_T(\\lceil\\sigma\\rceil)"
  "\\mathfrak{N}\\models\\tau,\\quad \\mathfrak{N}\\not\\models\\neg\\sigma,\\quad \\mathfrak{M}\\not\\vDash\\sigma"
  "\\mathrm{bew}(n,\\sharp\\sigma)\\in\\mathbb{N}^2,\\quad \\natural n=\\sigma,\\quad \\aleph_0"
  "\\begin{aligned}x&=y+z\\\\u&=v-w\\end{aligned}\\tag{4}"
))

;; ---------------------------------------------------------------------------
;; 状态
;; ---------------------------------------------------------------------------

(define cur 0)
(define src "")
(define ast #f)
(define box '(0.0 0.0 0.0))
(define zoom 1.0)        ;; 用户缩放（相对自适应）
(define fit 1.0)         ;; 自动适配系数
(define panx 0.0)
(define pany 0.0)
(define dirty #t)
(define drag 0)
(define dragx 0)
(define dragy 0)
(define tick #f)
(define msg "")

;; 从后台/挂起恢复时补一次重绘（本 App 只在脏时推屏，否则画面会停在挂起前）
(define mark_dirty (lambda () (set! dirty #t)))
(define BTNS '("←" "→" "编辑" "-" "+" "1:1"))

;; ---------------------------------------------------------------------------
;; 版面小工具（相对尺寸 / 宿主度量 / 文字裁剪）
;; ---------------------------------------------------------------------------

(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))

;; 设计 px → 屏幕 px（0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))

;; 中号字文本像素宽
(define tw (lambda (s) (Gfx.text_width_px PM s)))

(define line_h_of
  (lambda (px fb)
    {
      (define fi (Gfx.font_info_px px))
      (if (list? fi) (max2 1 (rnd (get_item fi 2))) fb)
    }))
(define ink_h_of
  (lambda (px fb)
    {
      (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ;; U+4E2D「中」
      (if (list? gm) (max2 1 (rnd (+ (get_item gm 1) (get_item gm 2)))) fb)
    }))
(define metrics
  (lambda ()
    {
      (set! LH (line_h_of PM 16))
      (set! IH (ink_h_of PM 11))
    }))

;; 在 [y, y+h) 内按给定墨高 ih 垂直居中 → draw_text_px 要的墨迹顶
(define vcen_ih
  (lambda (y h ih)
    (+ y (max2 0 (Math.floor (/ (- h ih) 2.0))))))
(define vcen (lambda (y h) (vcen_ih y h IH)))

;; 底栏第 i 枚按钮的左缘（按钮等宽均分，余数留右侧）
(define btn_x (lambda (i) (+ BTN_MX (* i (+ BTN_W BTN_GAP)))))

;; 按像素宽裁剪（放得下原样返回；放不下以 … 收尾）
(define clip_px
  (lambda (s maxw px)
    (define n (String.length s))
    (define i 0)
    (define acc "")
    (define keep 1)
    (define ell "…")
    (define lim 0)
    (if (<= maxw 0)
        ""
        (if (<= (Gfx.text_width_px px s) maxw)
            s
            {
              (set! lim (- maxw (Gfx.text_width_px px ell)))
              (if (< lim 0) (set! lim 0) #f)
              (while (and (< i n) (== keep 1))
                {
                  (if (<= (Gfx.text_width_px px (String.concat acc (String.charAt s i))) lim)
                      (set! acc (String.concat acc (String.charAt s i)))
                      (set! keep 0))
                  (set! i (+ i 1))
                })
              (if (== (String.length acc) 0) "" (String.concat acc ell))
            }))))

;; ---------------------------------------------------------------------------
;; 版面现算（启动一次；从后台/设置页返回时经 EX.on_resume 再算一次）
;; ---------------------------------------------------------------------------

(define layout_calc (lambda ()
  (define ok 1)
  (define limw 0)
  (define padx 0)
  {
    (set! KS (/ (+ 0.0 PM) 12.0))
    (set! K (min2 (max2 SC KS) SY))
    (if (< K 0.05) (set! K 0.05) #f)
    (metrics)
    ;; 先让 exit.scm 用当前宿主字号重算「退出」按钮几何（拿 btn_h 作栏高下限）
    (EX.set_bar_h 0)
    (set! TOP_H (max2 (max2 (rnd (* 1.6 LH)) (+ IH (* 2 (u 2)))) (rnd EX.btn_h)))
    (if (< TOP_H 1) (set! TOP_H 1) #f)
    (set! BOT_H TOP_H)
    (set! BOT_Y (- SH BOT_H))
    (set! SRC_H LH)
    (set! VIEW_Y TOP_H)
    (set! BORDER (max2 1 (rnd K)))
    (set! VIEW_H (max2 1 (- (- BOT_Y SRC_H) VIEW_Y)))
    (set! VY (+ VIEW_Y BORDER))
    (set! VHH (max2 1 (- VIEW_H BORDER)))
    (set! VMARGIN (max2 1 (u 4)))
    (set! SRC_X (u 4))
    (set! SRC_MAXW (max2 1 (- SW (* 2 SRC_X))))
    (set! SRC_Y (vcen (- BOT_Y SRC_H) SRC_H))
    (set! TOP_TY (vcen 0 TOP_H))
    ;; 底栏 6 枚按钮：按基准比例均分（320 宽下仍是 4/57/110/163/216/269、宽 50）
    (set! BTN_MX (u 4))
    (set! BTN_MR (u 1))
    (set! BTN_GAP (u 3))
    (set! BTN_W (max2 1 (Math.floor (/ (- (- (- SW BTN_MX) BTN_MR) (* 5 BTN_GAP)) 6.0))))
    (set! padx (u 4))
    (set! BTN_H (max2 1 (- BOT_H (* 2 padx))))
    (set! BTN_Y (+ BOT_Y (Math.floor (/ (- BOT_H BTN_H) 2.0))))
    (set! BTN_PADX (u 6))
    ;; 按钮标签字号：宽度放得下「编辑」且高度不出按钮（下限 8）
    (set! BF PM)
    (set! limw (- BTN_W (* 2 BTN_PADX)))
    (if (< limw 1) (set! limw 1) #f)
    (while (and (> BF 8) (> (Gfx.text_width_px BF "编辑") limw))
      (set! BF (- BF 1)))
    (while (and (> BF 8) (> (ink_h_of BF 11) (- BTN_H (u 2))))
      (set! BF (- BF 1)))
    (set! BIH (ink_h_of BF 11))
    (set! VBTY (vcen_ih BTN_Y BTN_H BIH))
    ;; 顶栏页码右缘 = 「退出」按钮左缘 − 间距（避免任意字号下重叠）
    (set! LAB_R (- (EX.bx) (u 6)))
    (if (< LAB_R 1) (set! LAB_R 1) #f)
    ;; 视口至少留得下两行墨迹（极端字号下由 layout_init 逐 px 收小 PM）
    (if (< VIEW_H (max2 (max2 (* 2 IH) (u 8)) 1)) (set! ok 0) #f)
    ok
  }))

(define diag_layout (lambda ()
  {
    (display "[mathjax] layout screen=") (display SW) (display "x") (display SH)
    (display " sx=") (display (Math.to_fixed SX 3))
    (display " sy=") (display (Math.to_fixed SY 3))
    (display " sc=") (display (Math.to_fixed SC 3))
    (display " ks=") (display (Math.to_fixed KS 3))
    (display " k=") (display (Math.to_fixed K 3))
    (display " pmw=") (display PMW) (display " pm=") (display PM)
    (display " lh=") (display LH) (display " ih=") (display IH)
    (display " top=") (display TOP_H) (display " bot=") (display BOT_H)
    (display " boty=") (display BOT_Y)
    (display " view=") (display VIEW_Y) (display ",") (display VIEW_H)
    (display " src=") (display SRC_Y) (display ",") (display SRC_H)
    (display " btn=") (display BTN_Y) (display ",") (display BTN_H)
    (display ",") (display BTN_W)
    (display " bf=") (display BF)
    (display " ex=") (display (rnd (EX.bx))) (display ",")
    (display (rnd EX.btn_y)) (display ",")
    (display (rnd EX.btn_w)) (display ",") (display (rnd EX.btn_h))
    (newline)
    #t
  }))

(define layout_init (lambda ()
  {
    (define done 0)
    (set! SW (max2 1 (rnd (Gfx.width))))
    (set! SH (max2 1 (rnd (Gfx.height))))
    (set! SX (/ (+ 0.0 SW) DW))
    (set! SY (/ (+ 0.0 SH) DH))
    (set! SC (max2 0.01 (min2 SX SY)))
    (set! PMW (clampv (rnd (Gfx.font_role_px 1)) 8 48))
    (set! PM PMW)
    (while (== done 0)
      {
        (set! done (layout_calc))
        (if (== done 1)
            #f
            (if (> PM 8)
                (set! PM (- PM 1))
                (set! done 1)))
      })
    (EX.set_bar_h TOP_H)
    (set! BASE_EM (/ (+ 0.0 PM) 12.0))
    (diag_layout)
    #t
  }))

(define relayout (lambda ()
  {
    (layout_init)
    (do_layout)
    #t
  }))

;; ---------------------------------------------------------------------------
;; 排版
;; ---------------------------------------------------------------------------

;; 自动适配：先按当前缩放排一遍，超出视口就等比缩小并**重排**（不是位图缩放，
;; 这样字形始终落在字模的清晰尺度上）。
(define do_layout (lambda ()
  (define w 0.0)
  (define h 0.0)
  (define d 0.0)
  (define kx 0.0)
  (define ky 0.0)
  (define k 0.0)
  (define kmin 0.0)
  (define em0 1.0)
  (set! ast (P.parse src))
  ;; 基准字号随中号字号等比缩放（320x240 + 12px 下 = 1）；用户缩放叠加其上。
  (set! em0 (* BASE_EM zoom))
  (set! kmin (/ 0.28 (max2 1.0 BASE_EM)))
  (L.set_emul em0)
  (set! box (L.layout ast 0))
  (set! w (get_item box 0))
  (set! h (get_item box 1))
  (set! d (get_item box 2))
  (set! kx (/ (max2 1.0 (- SW (* 2.0 VMARGIN))) (B.mx w 1.0)))
  (set! ky (/ (max2 1.0 (- VHH (* 2.0 VMARGIN))) (B.mx (+ h d) 1.0)))
  (set! k (B.mn kx ky))
  (cond
    ((> k 1.0) (set! k 1.0))
    ((< k kmin) (set! k kmin))
    (else #f))
  (set! fit k)
  (if (< k 0.999)
      {
        (L.set_emul (* em0 k))
        (set! box (L.layout ast 0))
      }
      #f)
  (set! panx 0.0)
  (set! pany 0.0)
  (set! dirty #t)))

(define set_source (lambda (s)
  (set! src s)
  (set! msg "")
  (do_layout)))

;; ---------------------------------------------------------------------------
;; 绘制
;; ---------------------------------------------------------------------------

(define draw_button (lambda (i on)
  (define x (btn_x i))
  (define bg (if on COL_ON_R COL_BTN_R))
  (define bg2 (if on COL_ON_G COL_BTN_G))
  (define bg3 (if on COL_ON_B COL_BTN_B))
  (Gfx.fill_rect x BTN_Y BTN_W BTN_H bg bg2 bg3)
  (Gfx.draw_rect x BTN_Y BTN_W BTN_H COL_EDGE_R COL_EDGE_G COL_EDGE_B)
  (Gfx.draw_text_px BF (get_item BTNS i) (+ x BTN_PADX) VBTY
                    COL_FG_R COL_FG_G COL_FG_B)))

;; 源文本（单行，按当前字号实测宽裁剪）
(define draw_src (lambda ()
  (Gfx.draw_text_px PM (clip_px src SRC_MAXW PM) SRC_X SRC_Y
                    COL_DIM_R COL_DIM_G COL_DIM_B)))

(define draw_all (lambda ()
  (define w 0.0)
  (define h 0.0)
  (define d 0.0)
  (define ox 0.0)
  (define oy 0.0)
  (define lab "")
  (define num "")
  (define labw 0.0)
  (define labx 0.0)
  (define tx 0)
  (define tmax 0)
  ;; 背景与顶栏
  (Gfx.fill_rect 0 0 SW SH COL_BG_R COL_BG_G COL_BG_B)
  (set! num (String.atom_to_string (+ cur 1)))
  (set! lab (String.concat num (String.concat "/" (String.atom_to_string (length DEMOS)))))
  (set! labw (Gfx.text_width_px PM lab))
  (set! labx (max2 0 (- LAB_R labw)))
  (set! tx (u 6))
  (set! tmax (max2 0 (- (- labx tx) (u 4))))
  (Gfx.draw_text_px PM (clip_px TITLE tmax PM) tx TOP_TY COL_FG_R COL_FG_G COL_FG_B)
  (Gfx.draw_text_px PM lab labx TOP_TY COL_DIM_R COL_DIM_G COL_DIM_B)
  ;; 公式视口
  (Gfx.fill_rect 0 VIEW_Y SW VIEW_H COL_VIEW_R COL_VIEW_G COL_VIEW_B)
  (Gfx.fill_rect 0 VIEW_Y SW BORDER 44 48 60)
  (Gfx.set_clip 0 VY SW VHH)
  (D.set_view 0 VY SW VHH)
  (set! w (get_item box 0))
  (set! h (get_item box 1))
  (set! d (get_item box 2))
  (set! ox (+ (/ (- SW w) 2) panx))
  (set! oy (+ (+ VY (/ (- VHH (+ h d)) 2)) h))
  (set! oy (+ oy pany))
  (D.draw ox oy COL_FG_R COL_FG_G COL_FG_B)
  (Gfx.reset_clip)
  ;; 源文本 + 底栏按钮 + 退出
  (draw_src)
  (Gfx.draw_text_px PM (clip_px msg SRC_MAXW PM) SRC_X SRC_Y
                    COL_ON_R COL_ON_G COL_ON_B)
  (draw_button 0 #f)
  (draw_button 1 #f)
  (draw_button 2 #f)
  (draw_button 3 #f)
  (draw_button 4 #f)
  (draw_button 5 (if (< (B.absf (- zoom 1.0)) 0.001) #f #t))
  (EX.draw_button)
  (set! dirty #f)
  (Gfx.refresh)))

;; ---------------------------------------------------------------------------
;; 交互
;; ---------------------------------------------------------------------------

(define go_formula (lambda (i)
  (define n (length DEMOS))
  (set! cur (mod (+ i n) n))
  (set! zoom 1.0)
  (set_source (get_item DEMOS cur))))

(define zoom_by (lambda (k)
  (set! zoom (* zoom k))
  (if (< zoom 0.45) (set! zoom 0.45) #f)
  (if (> zoom 3.0) (set! zoom 3.0) #f)
  (do_layout)))

(define edit_source (lambda ()
  (define r #f)
  (set! r (Ui.input_with "输入 LaTeX 公式" src))
  (if (null? r)
      (set! dirty #t)
      {
        (set! src r)
        (set! msg "")
        (do_layout)
      })))

(define in_view (lambda (px py)
  (and (>= py VIEW_Y) (< py (+ VIEW_Y VIEW_H)))))

(define do_button (lambda (px py)
  (define i 0)
  (define hit -1)
  (while (< i 6)
    {
      (if (and (>= px (btn_x i)) (< px (+ (btn_x i) BTN_W)))
          (if (and (>= py BTN_Y) (< py (+ BTN_Y BTN_H)))
              (set! hit i)
              #f)
          #f)
      (set! i (+ i 1))
    })
  (cond
    ((== hit 0) (go_formula (- cur 1)))
    ((== hit 1) (go_formula (+ cur 1)))
    ((== hit 2) (edit_source))
    ((== hit 3) (zoom_by 0.8))
    ((== hit 4) (zoom_by 1.25))
    ((== hit 5)
      {
        (set! zoom 1.0)
        (do_layout)
      })
    (else #f))))

(define on_tick (lambda ()
  (define pressed #f)
  (define px 0)
  (define py 0)
  (set! pressed (Touch.is_pressed))
  (if (Touch.take_press)
      {
        (set! px (Touch.x))
        (set! py (Touch.y))
        (if (in_view px py)
            {
              (set! drag 1)
              (set! dragx px)
              (set! dragy py)
            }
            (do_button px py))
      }
      #f)
  (if (and (== drag 1) pressed)
      {
        (set! panx (+ panx (- (Touch.x) dragx)))
        (set! pany (+ pany (- (Touch.y) dragy)))
        (set! dragx (Touch.x))
        (set! dragy (Touch.y))
        (set! dirty #t)
      }
      #f)
  (if (Touch.take_release) (set! drag 0) #f)
  (EX.check)
  (if dirty (draw_all) #f)))

;; ---------------------------------------------------------------------------
;; 启动
;; ---------------------------------------------------------------------------

(EX.install_with mark_dirty)
(EX.on_resume relayout)
(layout_init)
(set! cur 0)
(set! src (get_item DEMOS 0))
(do_layout)
(draw_all)
(set! tick (System.set_interval 33 on_tick))
