;; ============================================================================
;; 人工生命合集（app/emergence.scm）共用版面与度量 —— alife_layout.scm
;;
;; 为什么要单独一个模块：本合集是「一个外壳 + 四个页面库」，五者对版面有**同一批**
;; 硬约束（顶栏高、底栏高、内容区上下界、字号、缩放因子）。以前这些常量是各自写在
;; 每个文件里的字面量（TAB_H 18 / HUD_H 12 / HUD_TOP 30 …），注释里写着"两者必须
;; 一致"——那正是版面前提一变就散架的写法。现在只有这一份：
;;     (import AL "app/lib/alife_layout.scm")   ; 外壳与四个页面库都这么写
;;     (AL.ensure)                              ; 模块加载时调一次（幂等）
;;
;; ---------------------------------------------------------------------------
;; 设计基准：320×240 + 宿主「中号」12px（行高 15 / 「中」墨迹高 11）
;;
;;   K   = min(W/320, H/240)           —— **设计 px → 屏幕 px** 的等比因子（厚度量用它）
;;   顶栏 = 底栏 = round(1.6 × 中号行高) —— 需求硬约束（320×240 上 = 24；旧版是 12/18）
;;   内容区 = 顶栏以下、底栏以上         —— 各页自己按需切网格 / 世界坐标
;;
;; 两类量分工（与 doc/AGENTS.md 里各 App 的分辨率适配条目同一口径）：
;;   · **厚度量**（边距/间隙/内衬/细胞/圆点）跟 K：`(AL.sx n)` = round(n·K)，
;;     `(AL.spx n)` 再夹下限 1（0 在设计里表示"不画"，需要 1px 时才用 spx）；
;;   · **竖向行量**（两条栏高、栏内文字的居中线）跟**字体行高**：字大了栏就跟着高。
;;     字号一律取宿主**语义档位**（(Gfx.font_role_px 1) 中号），320×240→12、
;;     480×360/480×480→18、640×480→24、960×720→36；用户改字号时全部跟着走。
;;
;; 文字一律显式 px 绘制（Gfx.draw_text_px 一族），不碰 (Gfx.set_font) 的进程级单例；
;; 宽度问宿主实测（Gfx.text_width_px），不按"半角 6 / 全角 12"估——换矢量字体
;; （MiSans 是比例字体）后按字符数推算必然错位。
;;
;; 垂直居中按**墨迹盒**：`Gfx.draw_text_px` 的 y 就是墨迹顶，所以"在 [y,y+h) 里居中"
;; 写 `y + ⌊(h − 墨高)/2⌋`（`AL.vcen`）。按行框居中会整体偏上——CJK 行框含降部留白。
;;
;; 解释器约束（manual.md）：算术恒二参数；无 list/let；lambda 体内 define 只放开头；
;; 语句位置的 if 两分支都要留下值。
;; ============================================================================

(native Gfx)
(native Math)
(native String)

;; ---- 设计基准 ----
(define DW 320.0)
(define DH 240.0)

;; ---- 运行时现算的量（下面的初值 = 320×240 + 中号 12px 那一档的结果）----
(define SW 320)               ; 画布宽（px）
(define SH 240)               ; 画布高（px）
(define K 1.0)                ; 设计 px → 屏幕 px 的等比因子
(define PM 12)                ; 中号字号（px，宿主语义「中号」）
(define LH 15)                ; 中号行高
(define IH 11)                ; 中号墨迹高（「中」的基线上高 + 下深）
(define TOP_H 24)             ; 顶栏高 = round(1.6 × 中号行高)
(define TAB_H 24)             ; 底栏（页签栏）高，同上（两栏同高）
(define EXBH 16)              ; exit.scm 的「退出」按钮高（同公式镜像，见 relayout）
(define TAB_Y 216)            ; 底栏顶边 = SH − TAB_H
(define CONT_Y 24)            ; 内容区顶 = TOP_H
(define CONT_H 192)           ; 内容区高 = TAB_Y − TOP_H
(define MG 2)                 ; 小边距（页签左缘 / 页签间隙）
(define PAD 6)                ; 内容内边距（HUD 文字左缘等）
(define ready 0)              ; 1 = 已算过一次（ensure 幂等）

;; ---- 小工具 ---------------------------------------------------------------

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define clampv
  (lambda (v lo hi)
    (if (< v lo) lo (if (> v hi) hi v))))

;; 设计 px → 屏幕 px（厚度量）
(define sx (lambda (v) (Math.round (* (* 1.0 v) K))))
;; 同上但**不为负**（1px 细线/描边用；0.4K 这类小于 1 的值在 K<1 时会取到 0，即不画）
(define spx (lambda (v) (max2 0 (Math.round (* (* 1.0 v) K)))))

;; 宿主字模度量：px → 行高 / 墨迹高（宿主给不出时按 px 兜底）
(define font_lh
  (lambda (px)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (get_item fi 2)) (+ px 3))))
(define font_ink
  (lambda (px)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; 20013 = U+4E2D「中」
    (if (list? gm) (max2 1 (+ (get_item gm 1) (get_item gm 2))) px)))

;; 字符串像素宽（中号；一律问宿主实测，不按半角 6 / 全角 12 估）
(define tw (lambda (s) (Gfx.text_width_px PM s)))

;; 墨迹在 [y, y+h) 里垂直居中的**墨迹顶**（draw_text_px 的 y 就是墨迹顶）
(define vcen (lambda (y h) (+ y (Math.floor (/ (- h IH) 2)))))

;; 在矩形里居中画一行字（指定字号）：墨迹盒垂直居中 + 水平居中；比盒子宽就贴左缘。
;; 页签标签用它（极端版面下字会被 (fit_px) 收小，所以字号要能单独给）。
(define tbox_px
  (lambda (s x y w h px r g b) {
    (define ww (Gfx.text_width_px px s))
    (define ih (font_ink px))
    (define tx 0)
    (set! tx (if (> ww w) x (+ x (Math.floor (/ (- w ww) 2)))))
    (Gfx.draw_text_px px s tx (+ y (Math.floor (/ (- h ih) 2))) r g b)
  }))

;; 字号收缩到字符串放得下（下限 8px；极端版面下标签回退用）
(define fit_px
  (lambda (s maxw px) {
    (define p px)
    (while (and (> p 8) (> (Gfx.text_width_px p s) maxw)) (set! p (- p 1)))
    p
  }))

;; 按像素宽裁字（放得下原样返回，放不下以 … 收尾）
(define clip_w
  (lambda (s maxw) {
    (define n (String.length s))
    (define i 0)
    (define w 0)
    (define cw 0)
    (define cut -1)
    (if (<= (tw s) maxw)
        s
        {
          (while (and (< i n) (< cut 0))
            {
              (set! cw (Gfx.text_width_px PM (String.fromCharCode (String.charCodeAt i s))))
              (if (> (+ w cw) (- maxw (tw "…")))
                  (set! cut i)
                  { (set! w (+ w cw)) (set! i (+ i 1)) })
            })
          (if (< cut 0)
              s
              (if (== cut 0) "" (String.concat (String.slice s 0 cut) "…")))
        }))))

;; ---- 单行 HUD 的分段排版 ---------------------------------------------------
;; 三段（标题 | 参数 | 右对齐的计数）以前排两行，现在两条栏都只有 1.6 行高、装不下
;; 两行字，故一律**一行**：左段顺排（放不下就 … 收尾），末段贴右缘（与左段冲突就跳过）。
(define seg_x 0)
(define seg_y 0)
(define seg_lim 0)
(define seg_gap 2)

(define seg_begin
  (lambda (x y lim g)
    { (set! seg_x x) (set! seg_y y) (set! seg_lim lim) (set! seg_gap g) }))

;; 左排一段：整段放得下就整段画，否则以 … 收尾；每段之后留一个间隔
(define seg_add
  (lambda (s r gg bb) {
    (define room (- seg_lim seg_x))
    (define w 0)
    (if (< room 1)
        #f
        { (set! w (tw s))
          (if (<= w room)
              (Gfx.draw_text_px PM s seg_x seg_y r gg bb)
              (Gfx.draw_text_px PM (clip_w s room) seg_x seg_y r gg bb))
          (set! seg_x (+ (+ seg_x (min2 w room)) seg_gap)) })
  }))

;; 贴右缘（seg_lim）画一段；与已排的左段重叠就跳过
(define seg_right
  (lambda (s r gg bb) {
    (define w (tw s))
    (define x (- seg_lim w))
    (if (< x (+ seg_x seg_gap))
        #f
        { (Gfx.draw_text_px PM s x seg_y r gg bb)
          (set! seg_x (+ x seg_gap)) })
  }))

;; ---- 版面计算 -------------------------------------------------------------

(define relayout
  (lambda () {
    (set! SW (max2 1 (Math.round (Gfx.width))))
    (set! SH (max2 1 (Math.round (Gfx.height))))
    (set! K (min2 (/ (* 1.0 SW) DW) (/ (* 1.0 SH) DH)))
    (if (< K 0.1) (set! K 0.1) #f)
    ;; 字号：宿主语义档位（钳在字体系统的 8..48 范围内）
    (set! PM (clampv (Math.round (Gfx.font_role_px 1)) 8 48))
    (set! LH (font_lh PM))
    (set! IH (font_ink PM))
    ;; 需求硬约束：顶栏与底栏同高 = round(1.6 × 中号行高)。
    ;; 唯一的例外：页签栏里得放得下 exit.scm 的「退出」按钮——它的高由 exit.scm 自己按
    ;; K 与字号算（max(round(16K), LH + 2K)，这里镜像同一公式）。字号相对屏幕很小
    ;; （如 960×720 + 12px 字）时按钮会比 1.6 行高更高，这时把两条栏一起抬到「按钮高
    ;; + 2K」——宁可栏高一点，也不让按钮越出栏外（与 cnn/bird 的顶栏同一处理）。
    (set! EXBH (max2 (Math.round (* 16.0 K)) (+ LH (Math.round (* 2.0 K)))))
    (set! TOP_H (max2 (max2 1 (Math.round (* 1.6 LH))) (+ EXBH (Math.round (* 2.0 K)))))
    (set! TAB_H TOP_H)
    (set! TAB_Y (- SH TAB_H))
    (set! CONT_Y TOP_H)
    ;; 极端情形（超大字号 + 矮屏）至少给内容区留 1px：宁可内容被挤扁，也不让上下界交叉
    (set! CONT_H (max2 1 (- TAB_Y TOP_H)))
    ;; 厚度量
    (set! MG (max2 2 (Math.round (* 2.0 K))))
    (set! PAD (max2 3 (Math.round (* 6.0 K))))
    #t)))

;; 幂等初始化：模块加载时（外壳与四个页面库的顶层）各调一次，只有第一次真算
(define ensure
  (lambda ()
    (if (== ready 1)
        #t
        { (relayout) (set! ready 1) })))

;; ---- 诊断行（浏览器探针 / 宿主回归台据此核对几何，不必写死基准坐标）------

(define diag
  (lambda () {
    (display "[alife] layout screen=") (display SW) (display "x") (display SH)
    (display " k=") (display (Math.to_fixed K 3))
    (display " pm=") (display PM)
    (display " lh=") (display LH)
    (display " ih=") (display IH)
    (display " top_h=") (display TOP_H)
    (display " tab_h=") (display TAB_H)
    (display " exbh=") (display EXBH)
    (display " tab_y=") (display TAB_Y)
    (display " cont_y=") (display CONT_Y)
    (display " cont_h=") (display CONT_H)
    (display " mg=") (display MG)
    (display " pad=") (display PAD)
    (newline)
  }))
