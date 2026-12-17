;@id=turtle
;@title=乌龟绘图
;@version=2026-12-17
;; ============================================================================
;; 海龟绘图 + L-system —— 灵机应用程序（"解释器里跑解释器"）
;;
;; 运行环境：灵机（Animac）解释器 + Nano Gfx 本地库
;;
;; 这个 App 里跑着两台解释器：
;;   1) 外层：灵机，执行本文件（Scheme）；
;;   2) 内层：本文件用 Scheme 写的一个小型 L-system / Logo 解释器——
;;      ① 生成文法：按规则表把公理逐代重写成一条长符号串（基因组）；
;;      ② 海龟状态机：逐字符执行 F G f + - [ ] | 八条指令，驱动画笔。
;;      内层"程序"就是重写出来的符号串本身。
;;
;; 为什么适合灵机：解释器由宿主按时间片协作调度，因此内层指令流的执行位置
;; （cursor）与海龟状态（位置/方向/栈）都能存进模块变量，每个 tick 推进
;; 若干条指令——等价于一台可暂停/可续跑的虚拟机，实现代价为 0。
;;
;; 取景：先"空跑一遍"（不画线、只记录包围盒）算出缩放入参，再从头画，
;;       所以任何预设都能自动铺满画布，无需手调常量。
;;
;; 成本（host x86-64 实测）：整套 App 跑 4000 帧（6 个预设各一轮）墙钟 0.76 s；
;;       单个预设含"重写+完整生长"共 60~120 ms；单 tick（220 符号）≈2.4 ms，
;;       相对 40 ms 定时器周期余量充足（若某代重写超过时间片，宿主会自动切帧，
;;       这正是协作调度的用处）。
;;
;; 本解释器的两个书写约定（本次踩坑，务必遵守）：
;;   1) 算术一律二元嵌套：(+ a b c) 只会发射一条 add，多出来的操作数滞留在
;;      操作数栈上并污染后续表达式 —— 例如 (+ 1 (- 100 20 5)) 会算成 115。
;;   2) cond 子句只能带一个表达式，且子句多了会编译失败（无诊断输出）；
;;      热路径统一用平铺 if / { } 块。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 全局退出确认

;; ---- 画布与调度参数 --------------------------------------------------------

;; ---- 任意分辨率 / 任意字号（2026-12-17 改造）--------------------------------
;; 原实现按 320x240 固定分辨率 + 固定 12px/16px 字模写死几何（顶/底 HUD 各 34、
;; 左右留白 8、进度/规则坐标 6/20/30/15 等）。现在以 320x240 版面比例为设计基准，
;; 由「现测画布尺寸 + 宿主语义中号字号」在 layout_init 现算全部屏幕几何：
;;   · 顶栏、底栏高度都 = round(1.6 × 中号字体行高)（下限容下墨高与右上角退出按钮），
;;     栏内文字一律按墨迹盒在栏内垂直居中；右上角「退出」按钮经 (EX.set_bar_h 栏高)
;;     与顶栏共用同一条中线；
;;   · 原顶栏两行（预设名 / 进度+序号）合并为同一行：左预设名、中进度、右序号
;;     （避让退出按钮）；原底栏优先显示规则串（放得下时右侧再显示提示行）；
;;   · 绘图区留白、画笔线宽随 K 缩放；自动取景只使用顶/底栏之间的可用区域，
;;     因此任意分辨率下分形都能铺满画布且不侵入 HUD；
;;   · 文字一律 (Gfx.draw_text_px PM) 显式字号 + (Gfx.text_width_px) 实测并裁剪，
;;     不依赖 (Gfx.set_font) 的进程级单例；极端字号下 layout_init 逐 px 收小有效
;;     PM（下限 8），保证顶/底栏单行内容放得下且两栏总高 ≤ 65% 屏高。
;;   · (EX.on_resume relayout) 在从后台/设置页恢复（字号可能变化）时重排并重绘。
;; 只涉及 Nano-WASM-GUI 目标（infer/build_wasm_gui.sh 产物），与 infer/web/ 无关。

(define DW 320.0)
(define DH 240.0)
(define W 320)              ; 画布宽（layout_init 现测）
(define H 240)              ; 画布高
(define SX 1.0)             ; W / 320
(define SY 1.0)             ; H / 240
(define SC 1.0)             ; min(SX, SY)
(define KS 1.0)             ; PM / 12
(define K 1.0)              ; min(max(SC, KS), SY)：边距/线宽比例
(define PMW 12)             ; 宿主语义中号字号（诊断用）
(define PM 12)              ; 有效中号字号（极端字号下逐 px 收小）
(define LH 15)              ; 中号行高（现问宿主）
(define IH 11)              ; 中号墨高（「中」基线上高 + 下深）
(define BAR_H 24)           ; 顶栏/底栏高 = max(round(1.6×LH), 墨高+..., EX.btn_h)
(define HUD_TOP 24)         ; 顶栏高
(define HUD_BOT 24)         ; 底栏高
(define BOT_Y 216)          ; 底栏顶边（贴屏底）
(define MARGIN 8)           ; 图形四周留白（随 K 缩放）
(define PADX 6)             ; HUD 左右内边距
(define HUD_GAP 8)          ; 顶栏标题与进度之间的间隔
(define TOP_TY 6)           ; 顶栏文字墨迹顶（栏内垂直居中）
(define BOT_TY 222)         ; 底栏文字墨迹顶
(define EXL 270)            ; 右上角「退出」按钮左缘
(define IDX_X 246)          ; 顶栏右侧预设序号 x
(define IDX_W 18)           ; 预设序号预留宽
(define RULE_MAXW 308)      ; 底栏规则串可用宽
(define PEN_W 1)            ; 画笔线宽（随 K 缩放）
(define TICK_MS 40)         ; 定时器周期（25 tick/s）
(define SYM_PER_TICK 220)   ; 每个 tick 推进的符号数（生长速度）
(define HOLD_TICKS 75)      ; 画完后停留的 tick 数（75×40ms = 3s）
(define MAX_LEN 120000)     ; 基因组上限，防止某个预设爆炸
(define DEG2RAD 0.017453292519943295)

;; ---- 版面工具 / 现算 ------------------------------------------------------

(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv
  (lambda (v lo hi)
    {
      (define r 0)
      (set! r (rnd v))
      (if (< r lo) (set! r lo) #f)
      (if (> r hi) (set! r hi) #f)
      r
    }))

;; 设计 px → 屏幕 px（厚度/边距/线宽）
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))
;; 文字一律显式字号（_px 系列，避免 (Gfx.set_font) 进程级单例串扰）
(define tw (lambda (s) (Gfx.text_width_px PM s)))
(define dt (lambda (s x y r g b) (Gfx.draw_text_px PM s x y r g b)))
;; 在高度 h 的带内按墨迹盒居中：返回 (Gfx.draw_text_px) 的 y（墨迹顶）
(define vcen (lambda (y0 h) (+ y0 (Math.floor (/ (- h IH) 2.0)))))
(define line_h_of
  (lambda (px fb)
    {
      (define fi #null)
      (set! fi (Gfx.font_info_px px))
      (if (list? fi) (max2 (rnd (get_item fi 2)) 1) fb)
    }))
(define ink_h_of
  (lambda (px fb)
    {
      (define gm #null)
      (set! gm (Gfx.glyph_metrics (+ 512 px) 20013))
      (if (list? gm) (max2 (rnd (+ (get_item gm 1) (get_item gm 2))) 1) fb)
    }))
;; 放得下原样返回；放不下逐字截断并以「…」收尾
(define fit_px
  (lambda (s maxw)
    {
      (define n 0) (define i 0) (define w 0) (define cw 0)
      (define ell 0) (define stop 0) (define cut -1)
      (set! n (String.length s))
      (if (<= (tw s) maxw)
          s
          {
            (set! ell (tw "…"))
            (if (< maxw ell)
                ""
                {
                  (while (and (< i n) (== stop 0))
                    {
                      (set! cw (tw (String.charAt s i)))
                      (if (> (+ (+ w cw) ell) maxw)
                          { (set! cut i) (set! stop 1) }
                          { (set! w (+ w cw)) (set! i (+ i 1)) })
                    })
                  (if (< cut 0)
                      s
                      (if (== cut 0) "…" (String.concat (String.slice s 0 cut) "…")))
                })
          })
    }))

(define layout_init
  (lambda ()
    {
      (define done 0)
      (define ok 0)
      (define idxw 0)
      (define idx 0)
      (define tmax 0)
      (define tp 0)
      ;; ① 画布尺寸 / 比例 / 宿主语义字号
      (set! W (max2 1 (rnd (Gfx.width))))
      (set! H (max2 1 (rnd (Gfx.height))))
      (set! SX (/ (+ 0.0 W) DW))
      (set! SY (/ (+ 0.0 H) DH))
      (set! SC (max2 0.01 (min2 SX SY)))
      (set! PMW (clampv (Gfx.font_role_px 1) 8 48))
      (set! PM PMW)
      ;; 先让 exit.scm 用当前宿主字号算好按钮几何（EX.btn_h 是栏高下限）
      (EX.set_bar_h 0)
      (set! done 0)
      (while (== done 0)
        {
          (set! KS (/ (+ 0.0 PM) 12.0))
          (set! K (min2 (max2 SC KS) SY))
          (if (< K 0.05) (set! K 0.05) #f)
          (set! LH (line_h_of PM 15))
          (set! IH (ink_h_of PM 11))
          ;; ② 顶/底栏等高：round(1.6 × 中号行高)，下限容下墨高与退出按钮
          (set! BAR_H (max2 (rnd (* 1.6 LH))
                            (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h))))
          (if (< BAR_H 1) (set! BAR_H 1) #f)
          (set! HUD_TOP BAR_H)
          (set! HUD_BOT BAR_H)
          (set! PADX (u 6))
          (set! HUD_GAP (u 8))
          (set! EXL (rnd (EX.bx)))
          (set! idxw (rnd (tw "6/6")))
          (set! idx (- (- EXL (u 6)) idxw))
          (set! tmax (- (- idx (u 8)) PADX))
          ;; ③ 极端字号下顶栏单行放不下 → 逐 px 收小有效 PM（下限 8）
          (set! tp (+ (+ (rnd (tw "谢尔宾斯基三角")) HUD_GAP)
                      (rnd (tw "100%   120000 符号"))))
          (set! ok 1)
          (if (> tp tmax) (set! ok 0) #f)
          (if (> (* 2 BAR_H) (* H 0.65)) (set! ok 0) #f)
          (if (== ok 1)
              (set! done 1)
              (if (> PM 8)
                  (set! PM (- PM 1))
                  (set! done 1)))
        })
      ;; 让「退出」按钮在顶栏内垂直居中（与顶栏文字同一条中线）
      (EX.set_bar_h BAR_H)
      (set! EXL (rnd (EX.bx)))
      (set! IDX_W (rnd (tw "6/6")))
      (set! IDX_X (- (- EXL (u 6)) IDX_W))
      (set! BOT_Y (- H HUD_BOT))
      (set! TOP_TY (vcen 0 HUD_TOP))
      (set! BOT_TY (vcen BOT_Y HUD_BOT))
      (set! MARGIN (u 8))
      (set! PEN_W (max2 1 (rnd K)))
      (set! RULE_MAXW (max2 1 (- W (* 2 PADX))))
      (layout_log)
      #t
    }))

;; 版面诊断行（e2e 探针据此断言；不必自己重算公式）
(define layout_log
  (lambda ()
    {
      (display "[turtle] layout screen=")
      (display W) (display "x") (display H)
      (display " sx=") (display (Math.to_fixed SX 3))
      (display " sy=") (display (Math.to_fixed SY 3))
      (display " sc=") (display (Math.to_fixed SC 3))
      (display " ks=") (display (Math.to_fixed KS 3))
      (display " k=") (display (Math.to_fixed K 3))
      (display " pmw=") (display PMW)
      (display " pm=") (display PM)
      (display " lh=") (display LH)
      (display " ih=") (display IH)
      (display " bar=") (display BAR_H)
      (display " top=") (display HUD_TOP)
      (display " bot=") (display HUD_BOT)
      (display " boty=") (display BOT_Y)
      (display " margin=") (display MARGIN)
      (display " pen=") (display PEN_W)
      (display " padx=") (display PADX)
      (display " ex=") (display EXL) (display ",") (display (rnd EX.btn_y))
                      (display ",") (display (rnd EX.btn_w))
                      (display ",") (display (rnd EX.btn_h))
      (display " idx=") (display IDX_X) (display ",") (display IDX_W)
      (display " toptext=") (display PADX) (display ",") (display TOP_TY)
      (display " rule=") (display PADX) (display ",") (display BOT_TY)
                      (display ",") (display RULE_MAXW)
      (newline)
    }))

(define relayout
  (lambda ()
    {
      (layout_init)
      (load_preset pidx)
      #t
    }))

;; ---- 字符码（内层指令集）---------------------------------------------------

(define CH_F 70)      ; F、G：前进 1 单位并落笔画线
(define CH_G 71)
(define CH_f 102)     ; f：前进 1 单位但不画线（空移）
(define CH_PLUS 43)   ; +：左转 angle
(define CH_MINUS 45)  ; -：右转 angle
(define CH_LB 91)     ; [ ：压栈（保存位置/方向）
(define CH_RB 93)     ; ] ：出栈（恢复位置/方向）
(define CH_BAR 124)   ; | ：掉头 180°
;; 非终结符（X Y A B）只在重写阶段有意义，海龟阶段直接忽略
(define CH_X 88)
(define CH_Y 89)
(define CH_A 65)
(define CH_B 66)

;; ---- 基因组：双缓冲 --------------------------------------------------------
;; 两个模块级列表轮换使用，set_item! 原地覆写。
;; 注意：'() 字面量是模块级静态槽，push 会跨调用累积，所以只在模块级各取一次，
;; 之后只往这两个缓冲里 push（扩容）或 set_item!（覆写），不再产生新的字面量。

(define gA (quote ()))
(define gB (quote ()))
(define lenA 0)
(define lenB 0)

;; 把 buf[j] 写成 v；容量不够时 push 扩展（push 只作用在模块级缓冲上）
(define store
  (lambda (buf j v)
    (while (< (length buf) (+ j 1)) { (push buf 0) })
    (set_item! buf j v)))

;; ---- 规则表：128 项，按字符码索引；项为 0 表示"无规则，原样保留" ----------

(define rule_tab (quote ()))
(define init_rule_tab
  (lambda ()
    (while (< (length rule_tab) 128) { (push rule_tab 0) })))

(define clear_rules
  (lambda ()
    (define i 0)
    (set! i 0)
    (while (< i 128) { (set_item! rule_tab i 0) (set! i (+ i 1)) })))

(define rule!
  (lambda (c lst) (set_item! rule_tab c lst)))

;; ---- 重写一代 --------------------------------------------------------------

(define rewrite_once
  (lambda ()
    (define i 0) (define j 0) (define c 0) (define rep 0)
    (define k 0) (define n 0) (define tg 0) (define tn 0)
    (set! i 0) (set! j 0)
    (while (< i lenA) {
      (set! c (get_item gA i))
      (set! rep (get_item rule_tab c))
      (if (== rep 0)
          { (store gB j c) (set! j (+ j 1)) }
          { (set! n (length rep)) (set! k 0)
            (while (and (< k n) (< j MAX_LEN))
              { (store gB j (get_item rep k)) (set! j (+ j 1)) (set! k (+ k 1)) }) })
      (set! i (+ i 1))
    })
    (set! lenB j)
    ;; 交换 A/B（gA 变成新基因组，gB 成为下次的写入缓冲）
    (set! tg gA) (set! gA gB) (set! gB tg)
    (set! tn lenA) (set! lenA lenB) (set! lenB tn)))

;; ---- 海龟状态 --------------------------------------------------------------
;; 位置用"单位坐标"（步长恒为 1），方向保存为单位向量 (dx,dy)（屏幕坐标 y 向下），
;; 转向时用预设角度的 (cdd,sdd) 做旋转，因此热路径里没有三角函数。

(define tx 0.0) (define ty 0.0)
(define dx 0.0) (define dy -1.0)      ; 起始朝上
(define depth 0)                      ; 嵌套深度（用于取色）
(define stack (quote ()))             ; 每层压入 x,y,dx,dy 四个数
(define cursor 0)                     ; 内层指令流的位置（可跨帧保存）
(define cdd 1.0) (define sdd 0.0)     ; 当前预设的 cos(angle)、sin(angle)

;; 取景：单位坐标 → 屏幕坐标
(define scale 1.0) (define ox 0.0) (define oy 0.0)
(define minx 0.0) (define maxx 0.0) (define miny 0.0) (define maxy 0.0)

;; 当前画笔颜色（随深度变化）
(define col_r 150) (define col_g 120) (define col_b 80)

(define reset_turtle
  (lambda ()
    (set! tx 0.0) (set! ty 0.0)
    (set! dx 0.0) (set! dy -1.0)
    (set! depth 0) (set! cursor 0)
    (while (> (length stack) 0) { (pop stack) })))

(define pen_color
  (lambda (d)
    (if (== d 0)
        { (set! col_r 150) (set! col_g 116) (set! col_b 74) }        ; 主干：棕
        (if (< d 3)
            { (set! col_r 74) (set! col_g 150) (set! col_b 88) }     ; 分枝：深绿
            { (set! col_r 138) (set! col_g 226) (set! col_b 152) })))) ; 末梢：亮绿

(define rotate
  (lambda (sgn)
    (define ndx 0.0) (define ndy 0.0)
    (if (> sgn 0)
        { (set! ndx (- (* cdd dx) (* sdd dy)))
          (set! ndy (+ (* sdd dx) (* cdd dy))) }
        { (set! ndx (+ (* cdd dx) (* sdd dy)))
          (set! ndy (- (* cdd dy) (* sdd dx))) })
    (set! dx ndx) (set! dy ndy)))

;; 前进一个单位：pen=1 落笔画线（画模式下），pen=0 空移
(define forward
  (lambda (draw pen)
    (define nx 0.0) (define ny 0.0)
    (define x1 0) (define y1 0) (define x2 0) (define y2 0)
    (set! nx (+ tx dx))
    (set! ny (+ ty dy))
    (if (== pen 1)
        (if (== draw 1)
            { (pen_color depth)
              (set! x1 (Math.round (+ ox (* scale tx))))
              (set! y1 (Math.round (+ oy (* scale ty))))
              (set! x2 (Math.round (+ ox (* scale nx))))
              (set! y2 (Math.round (+ oy (* scale ny))))
              (if (<= PEN_W 1)
                  (Gfx.draw_line x1 y1 x2 y2 col_r col_g col_b)
                  (Gfx.draw_line_aa_mode x1 y1 x2 y2 PEN_W col_r col_g col_b 1)) }
            { (if (< nx minx) { (set! minx nx) })
              (if (> nx maxx) { (set! maxx nx) })
              (if (< ny miny) { (set! miny ny) })
              (if (> ny maxy) { (set! maxy ny) }) })
        {})
    (set! tx nx) (set! ty ny)))

;; ---- 内层解释器：执行一条指令 ----------------------------------------------

(define step1
  (lambda (draw)
    (define c 0)
    (set! c (get_item gA cursor))
    (if (== c CH_F) { (forward draw 1) } {})
    (if (== c CH_G) { (forward draw 1) } {})
    (if (== c CH_f) { (forward draw 0) } {})
    (if (== c CH_PLUS) { (rotate 1) } {})
    (if (== c CH_MINUS) { (rotate -1) } {})
    (if (== c CH_BAR) { (set! dx (- 0.0 dx)) (set! dy (- 0.0 dy)) } {})
    (if (== c CH_LB)
        { (push stack tx) (push stack ty) (push stack dx) (push stack dy)
          (set! depth (+ depth 1)) }
        {})
    (if (== c CH_RB)
        { (set! dy (pop stack)) (set! dx (pop stack))
          (set! ty (pop stack)) (set! tx (pop stack))
          (if (> depth 0) { (set! depth (- depth 1)) }) }
        {})
    (set! cursor (+ cursor 1))))

;; ---- 自动取景：空跑一遍求包围盒 --------------------------------------------

(define compute_bounds
  (lambda ()
    (define ww 0.0) (define hh 0.0) (define s1 0.0) (define s2 0.0)
    (reset_turtle)
    (set! minx tx) (set! maxx tx) (set! miny ty) (set! maxy ty)
    (while (< cursor lenA) { (step1 0) })
    (set! ww (- maxx minx))
    (set! hh (- maxy miny))
    (if (< ww 0.001) { (set! ww 1.0) })
    (if (< hh 0.001) { (set! hh 1.0) })
    (set! s1 (/ (max2 1 (- W (* MARGIN 2))) ww))
    (set! s2 (/ (max2 1 (- (- (- H HUD_TOP) HUD_BOT) (* MARGIN 2))) hh))
    (set! scale (if (< s1 s2) s1 s2))
    (set! ox (- (/ W 2.0) (* scale (+ minx (/ ww 2.0)))))
    (set! oy (- (+ HUD_TOP (/ (- (- H HUD_TOP) HUD_BOT) 2.0))
                (* scale (+ miny (/ hh 2.0)))))
    (reset_turtle)))

;; ---- 预设（公理 / 角度 / 代数 / 规则） -------------------------------------
;; 每个预设 = 一条公理 + 若干重写规则 + 转角 + 迭代代数。
;; 规则用字符码字面量书写，行尾注释给出可读形式。

(define preset_count 6)
(define pidx 0)
(define angle_deg 25.0)
(define iters 5)
(define pname "分形树")
(define prule "X → F+[[X]-X]-F[-FX]+X, F → FF")

(define set_axiom
  (lambda (c) (set! lenA 1) (store gA 0 c)))

(define load_preset
  (lambda (id)
    (define it 0)
    (clear_rules)
    (Gfx.clear)
    (set! pidx id)
    (if (== id 0)
        { (set! pname "分形树")
          (set! prule "X → F+[[X]-X]-F[-FX]+X, F → FF")
          (set! angle_deg 25.0) (set! iters 5)
          ;; F + [ [ X ] - X ] - F [ - F X ] + X
          (rule! CH_X (quote (70 43 91 91 88 93 45 88 93 45 70 91 45 70 88 93 43 88)))
          ;; F F
          (rule! CH_F (quote (70 70)))
          (set_axiom CH_X) }
        {})
    (if (== id 1)
        { (set! pname "科赫雪花")
          (set! prule "F → F+F--F+F")
          (set! angle_deg 60.0) (set! iters 4)
          (rule! CH_F (quote (70 43 70 45 45 70 43 70)))
          (set! lenA 5)
          (store gA 0 CH_F) (store gA 1 CH_MINUS) (store gA 2 CH_MINUS)
          (store gA 3 CH_F) (store gA 4 CH_MINUS) (store gA 5 CH_MINUS)
          (store gA 6 CH_F) (set! lenA 7) }
        {})
    (if (== id 2)
        { (set! pname "龙曲线")
          (set! prule "X → X+YF+, Y → -FX-Y")
          (set! angle_deg 90.0) (set! iters 11)
          ;; X + Y F +
          (rule! CH_X (quote (88 43 89 70 43)))
          ;; - F X - Y
          (rule! CH_Y (quote (45 70 88 45 89)))
          (set! lenA 2) (store gA 0 CH_F) (store gA 1 CH_X) }
        {})
    (if (== id 3)
        { (set! pname "希尔伯特曲线")
          (set! prule "A → +BF-AFA-FB+, B → -AF+BFB+FA-")
          (set! angle_deg 90.0) (set! iters 5)
          ;; + B F - A F A - F B +
          (rule! CH_A (quote (43 66 70 45 65 70 65 45 70 66 43)))
          ;; - A F + B F B + F A -
          (rule! CH_B (quote (45 65 70 43 66 70 66 43 70 65 45)))
          (set_axiom CH_A) }
        {})
    (if (== id 4)
        { (set! pname "谢尔宾斯基三角")
          (set! prule "F → F-G+F+G-F, G → GG")
          (set! angle_deg 120.0) (set! iters 5)
          ;; F - G + F + G - F
          (rule! CH_F (quote (70 45 71 43 70 43 71 45 70)))
          ;; G G
          (rule! CH_G (quote (71 71)))
          (set! lenA 5)
          (store gA 0 CH_F) (store gA 1 CH_MINUS) (store gA 2 CH_G)
          (store gA 3 CH_MINUS) (store gA 4 CH_G) }
        {})
    (if (== id 5)
        { (set! pname "海藻")
          (set! prule "F → FF-[-F+F+F]+[+F-F-F]")
          (set! angle_deg 22.5) (set! iters 4)
          ;; F F - [ - F + F + F ] + [ + F - F - F ]
          (rule! CH_F (quote (70 70 45 91 45 70 43 70 43 70 93 43 91 43 70 45 70 45 70 93)))
          (set_axiom CH_F) }
        {})
    ;; 逐代重写
    (set! it 0)
    (while (< it iters) { (rewrite_once) (set! it (+ it 1)) })
    ;; 转角 → 旋转系数（热路径不再需要三角函数）
    (set! cdd (Math.cos (* angle_deg DEG2RAD)))
    (set! sdd (Math.sin (* angle_deg DEG2RAD)))
    (compute_bounds)
    ;; 开始生长
    (set! st 1)))

;; 字符串拼接：String.concat 只接受两个参数，这里做成 3~6 元的便捷包装
(define cat3 (lambda (a b c) (String.concat a (String.concat b c))))
(define cat4 (lambda (a b c d) (String.concat a (cat3 b c d))))
(define cat5 (lambda (a b c d e) (String.concat a (cat4 b c d e))))
(define cat6 (lambda (a b c d e f) (String.concat a (cat5 b c d e f))))

;; ---- 状态机与 HUD ----------------------------------------------------------

(define st 0)         ; 0=待机 1=生长中 2=画完停留
(define hold 0)
(define _timer 0)

(define pct
  (lambda ()
    (define v 0)
    (set! v 100)
    (if (> lenA 0) { (set! v (Math.floor (* 100.0 (/ cursor (+ lenA 0.0))))) })
    v))

(define draw_hud
  (lambda ()
    (define pstr "")
    (define istr "")
    (define idxw 0)
    (define idxx 0)
    (define tmax 0)
    (define ttl "")
    (define ttw 0)
    (define pstart 0)
    (define pw 0)
    (define hint "")
    (define htw 0)
    ;; 两条 HUD 带每 tick 清黑再写，避免数字变化叠加成糊字；绘图区已排除这两块
    (Gfx.fill_rect 0 0 W HUD_TOP 0 0 0)
    (Gfx.fill_rect 0 BOT_Y W HUD_BOT 0 0 0)
    ;; 顶栏单行：预设名（左）→ 进度（中）→ 序号（右，避让「退出」按钮）
    (set! istr (cat3 (String.atom_to_string (+ pidx 1)) "/"
                     (String.atom_to_string preset_count)))
    (set! idxw (rnd (tw istr)))
    (set! idxx (- (- EXL (u 6)) idxw))
    (if (< idxx PADX) (set! idxx PADX) #f)
    (set! tmax (- (- idxx (u 8)) PADX))
    (if (< tmax 1) (set! tmax 1) #f)
    (set! ttl (fit_px pname tmax))
    (set! ttw (rnd (tw ttl)))
    (dt ttl PADX TOP_TY 210 232 255)
    (set! pstart (+ (+ PADX ttw) HUD_GAP))
    (set! pstr (cat4 (String.atom_to_string (pct)) "%   "
                     (String.atom_to_string lenA) " 符号"))
    (set! pw (- (- idxx (u 8)) pstart))
    (if (> pw 1)
        {
          (set! pstr (fit_px pstr pw))
          (dt pstr pstart TOP_TY 120 160 190)
        }
        #f)
    (dt istr idxx TOP_TY 120 160 190)
    ;; 底栏单行：规则串优先（放不下裁剪）；若还容得下提示行则并排显示
    (dt (fit_px prule RULE_MAXW) PADX BOT_TY 120 158 190)
    (set! hint "内层解释器：逐字符执行指令流，可跨帧续跑")
    (set! htw (rnd (tw hint)))
    (if (<= (+ (+ (rnd (tw prule)) HUD_GAP) htw) RULE_MAXW)
        (dt hint (- (- W PADX) htw) BOT_TY 78 104 130)
        #f)))

;; ---- 主循环（定时器驱动） --------------------------------------------------

(define tick
  (lambda ()
    (EX.check)
    (define n 0)
    (if (== st 1)
        { (set! n 0)
          (while (and (< n SYM_PER_TICK) (< cursor lenA))
            { (step1 1) (set! n (+ n 1)) })
          (draw_hud)
      (EX.draw_button)
      (Gfx.refresh)
          (if (>= cursor lenA)
              { (set! st 2) (set! hold 0) }) }
        { (if (== st 2)
              { (set! hold (+ hold 1))
                (if (>= hold HOLD_TICKS)
                    { (define nx 0) (set! nx (+ pidx 1))
                      (if (>= nx preset_count) { (set! nx 0) })
                      (load_preset nx) }) }
              {}) })))

;; ---- 启动 ------------------------------------------------------------------

(init_rule_tab)
(layout_init)
(set! st 0)
(load_preset 0)
(set! _timer (System.set_interval TICK_MS tick))

;; ---- 退出：硬 A/ESC → 宿主全局退出确认框（见 app/lib/exit.scm）----
;;  确认 → 宿主本帧末销毁本 App；留下 → 继续运行
(EX.install)
(EX.on_resume relayout)
