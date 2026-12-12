;@id=evolution
;@title=演化算法
;@version=2026-12-12
;; ============================================================================
;; 演化算法（Evolution）—— 灵机应用程序：两种"遗传算法解一个具体问题"的合集
;;
;; 运行环境：灵机（Animac）解释器 + Nano Gfx / Touch / Key / App 本地库
;;
;; 本 App 把原先两个独立 App 合并成一页两签（底部页签栏），Tab / ←→ / 数字键 1~2
;; 或点页签切换：
;;     ① 旅行商   app/lib/evo_tsp.scm      （34 个城市的 TSP：轮盘赌 + 精英保留 +
;;                                          顺序交叉 + 逆转变异，回路逐帧演化）
;;     ② 图像演化 app/lib/evo_genetic.scm  （"基因组 → 图像"的六档编码：16×16 /
;;                                          32×32 / 64×64 逐格，三角 / 频域 / 四叉树）
;;
;; 分工（这是本文件唯一的架构决定）：
;;   · 两个算法各自是一个**库**（app/lib/evo_*.scm），内部状态全部是模块级变量；
;;     它们不再自装定时器、不再推屏、不再管退出按钮与时间片。对外入口：
;;         init     —— 一次性初始化（撒种/建代价矩阵/建参考表/画首帧）
;;         tick     —— 推进一拍（内部可能被抢占拆到多帧，宿主不关心）
;;         draw     —— 只重绘整屏，不改状态（切页回来/模态框关闭后补帧）
;;         budget   —— 本页需要的单帧时间片
;;         steps    —— 本页已推进的代数（诊断行用）
;;         feed_key —— 收到一个按下沿的键码（Enter/D = 重新演化、g/G = 换编码档）
;;   · 本 App 只做一个"单定时器 + 页签 + 退出按钮 + 键盘分发"的外壳：每拍先处理
;;     输入，再调当前页的 tick，然后画页签栏、画「退出」按钮、推屏。
;;
;; 为什么两个功能**不耦合**：两个库互不 import、互不引用任何名字，各自的内存与节拍
;; 完全独立；唯一的联系是本文件里那两个 if 分发表。将来要拆回去（或加第三页）只动
;; 本文件，两个算法文件一行都不用改。
;;
;; 为什么切换能"保持状态不变"：状态活在库的模块级变量里，切页只是**不再调它的
;; tick**——不销毁、不重置、不重新初始化。切回来时用 draw 补一帧即可。
;; 反过来的代价：后台页**不推进**（省 CPU；两个页各自的种群都很重）。
;;
;; 节拍（为什么不是每 8ms 一拍一代就算完）：一个进程只能有一个定时器（上游运行时
;; 每轮事件循环对同一进程只触发一个定时器回调，见 app/lib/exit.scm 头部），所以两页
;; 共用一个 8ms 的定时器（≈每个宿主帧一次回调），每页再按「每几拍走一步」自己的节奏：
;;     旅行商   每拍 1 代（≈60 代/秒，与原 App 的"一拍一代"一致）
;;     图像演化 每拍 BATCH=6 代（库内部节流绘制，与原 App 16ms/拍 × 6 代一致）
;;
;; 单帧预算（App.set_timeslice）：宿主每帧只驱动解释器一个时间片（默认 312500 条
;; 指令）。两页需求差 4 倍（旅行商 300000、图像演化 1250000），故**切页时**按该页的
;; budget 申请；超过上限的部分本来就会被抢占拆到相邻几帧里跑完。
;;
;; 版面（**相对尺寸**：以 320×240 为设计基准，按「现测屏尺寸 + 宿主语义字号」现算）：
;;   y 0..BAR_H     当前页的内容区（各页自己带页眉，自己决定怎么排）
;;   y (H-TB_H)..H  页签栏：2 个页签（**整组水平居中**）
;;   右上角固定是「退出」按钮（栏内垂直居中，与其它 App 一致）
;; 两条栏的高度都是 **round(1.6 × 中号字体行高)**（需求；320×240 + 中号 12px 时为 24），
;; 栏内文字与按钮一律**垂直居中**（文字按墨迹盒、按钮按矩形，共用同一条中线）。
;; 详见下方「版面几何」段的基准比例表。
;; 页签栏由本 App **在页的内容画完之后**覆盖绘制，所以各页可以放心整屏重绘
;; （包括 Gfx.clear）；各页只需把内容铺到 y<(H-TB_H) 为止（TB_H 由本文件的
;; (TSP.set_layout)/(GEN.set_layout) 交付给两个库，不再各自写死 18）。两页的图形部分
;; （TSP 地图、演化图像）各自按**可用区里最大可行的比例**缩放并在块内居中（小数倍；
;; 城市点半径/线宽/格子边界各自取整，3×5 超小标签用整数倍）。
;;
;; 输入：
;;   · 触屏：点页签切换（只吞掉落在页签里那一手的按下/松开沿，页的内容区照旧收得到
;;     触摸——旅行商的"点地图重开"、图像演化的"重新演化按钮/模式钮"都还在）；
;;   · 键盘：（native Key）Tab / → 下一签，← 上一签，1~2 直跳；其余键原样转发给当前
;;     页（Enter/D = 重新演化，g/G = 换编码档）。**键盘必须由本文件统一分发**：
;;     (Key.take_press) 是"取走即清零"的锁存，两方各自取会把对方的键吃掉；
;;   · 硬 A/ESC：与其它 App 一致——(EX.check) 弹全局退出确认框。
;;
;; 解释器约束（manual.md + doc/AGENTS.md，逐条遵守）：算术恒二参数；无 list/let；
;; lambda 体内 define 只放在开头；'() 是模块级静态字面量，只可安全 push 一次；
;; 语句位置的 if 两个分支都要留下值（否则操作数栈失衡）；(Key.take_press) 的 0 是
;; "没有按键"，故 while 条件用 (> key 0)。
;; ============================================================================

(native Gfx)
(native Math)
(native System)
(native Touch)
(native Key)
(native App)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC + 底部「退出」按钮 → 全局退出确认框

;; 两个算法（原 app/tsp.scm / app/genetic.scm，2026-11-30 并入本 App 后降格为库；
;; 库名不能带点号，别名不能与被导入名冲突）
(import TSP "app/lib/evo_tsp.scm")
(import GEN "app/lib/evo_genetic.scm")

;; ---- 版面几何（设计基准 320×240 → 任意分辨率 / 任意字号）--------------------
;;
;; 量出来的相对比例（320×240 + 中号 12px：行高 15 / 墨高 11 基准）：
;;
;;   元素（基准 px）            相对度量                                        320×240 现值
;;   顶栏（各页的页眉）14/12    **round(1.6 × 中号行高)**（需求；下限：容得下「退出」钮）  24
;;   页签栏 18                  同上（两条栏同高，需求）                          24
;;   页签 72×16 @x=87,y=222     宽 = max(72K, 最宽标签 + 2×12K)；高 = 栏高 − 2×内缩(2K)； 72×20 @87,222
;;                              整组（2 个 + 间距）**水平居中**；标签水平居中
;;   页签间距 2 / 栏内内缩 2    ×K（K = 设计→屏幕比例，跟字号与分辨率走）             2 / 2
;;   页签标签 12px 抗锯齿       = 中号语义档位（放不下时逐 px 收小到 8px 为止）        12
;;   「退出」按钮 46×16@(270,2)  app/lib/exit.scm 自算几何，(EX.set_bar_h) 让它在     46×17 @(270,3)
;;                              顶栏内垂直居中
;;
;; 换算口径（与其它已适配的 App 一致）：
;;   · SC = min(W/320, H/240)：右上角「退出」等**共用控件**的装饰缩放口径（exit.scm 自算）。
;;   · K = min(max(SC, 字号比), H/240)：本文件的版面比例。分辨率比例优先；用户把字号调大时
;;     版面跟着字长；但设计高 240 必须放得下（K ≤ H/240）。
;;   · 厚度量（间距/内缩/细线）一律 ×K：u(n) = max(1, round(n×K))。
;;   · 竖向「行量」（两条栏高、页签栏高）跟**字体行高**；字号一律取宿主语义档位（中号）。
;;   · 一切屏幕 px 几何都在 (layout_init) 里定下来，draw_* 只读这些模块级变量。

(define DW 320)                   ; 设计基准宽
(define DH 240)                   ; 设计基准高
(define SW 320)                   ; 屏宽（屏幕 px，layout_init 现测）
(define SH 240)                   ; 屏高
(define SC 1.0)                   ; min(SW/320, SH/240)：共用控件（EX）的缩放口径
(define K 1.0)                    ; 设计→屏幕比例（跟字号走，上限 SH/240）
(define PM 12)                    ; 中号有效字号（px）
(define PL 16)                    ; 大号有效字号（px）
(define LM 15)                    ; 中号行高（px）
(define LL 18)                    ; 大号行高（px）
(define IM 11)                    ; 中号墨高（px）

(define TAB_N 2)                  ; 页签数
(define BAR_H 24)                 ; 顶栏（各页页眉）高 = round(1.6 × 中号行高)
(define TB_H 24)                  ; 页签栏高（同上；经 set_layout 交付两个库）
(define TB_Y 216)                 ; 页签栏顶边
(define TB_W 72)                  ; 页签宽（4 个全角字 + 两侧各 12px 内边距）
(define TB_GAP 2)                 ; 页签间距
(define TB_INS 2)                 ; 页签底板相对栏的上下内缩
(define TB_X 87)                  ; 页签整组左界（水平居中）
(define TB_FPX 12)                ; 页签字号（px；中号，放不下时收小）
(define TB_INK 11)                ; 页签标签墨高（px，垂直居中用）
(define TICK_MS 8)                ; 单定时器周期（≈每个宿主帧一次回调）

;; ---- 小工具（本解释器没有 let/min/max；算术恒二元）--------------------------

(define rnd (lambda (x) (Math.round x)))
(define mini (lambda (a b) (if (< a b) a b)))
(define maxi (lambda (a b) (if (> a b) a b)))
;; 设计 px → 屏幕 px（尺寸/厚度/间距用；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (maxi (rnd (* n K)) 1))))
;; 文本宽度（px）：交宿主按**该字号**实测（非基准分辨率下宿主可能切到比例字体）
(define twp (lambda (px s) (Gfx.text_width_px px s)))
;; 字模度量：行高 / 墨高（墨高 = CJK「中」的基线上高 + 基线下深）
(define line_h_of
  (lambda (px fb) {
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (maxi (rnd (get_item fi 2)) 1) fb) }))
(define ink_h_of
  (lambda (px fb) {
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
    (if (list? gm) (maxi (rnd (+ (get_item gm 1) (get_item gm 2))) 1) fb) }))

;; ---- 版面现算（启动一次；从后台/设置页返回时经 (EX.on_resume) 再算一次——
;;      用户可能先在设置里改了字号）。一切屏幕 px 几何都在这里定下来。----------

;; 页签几何：宽按**实测标签宽**撑开（≥ 设计值 72K），整组水平居中；返回整组总宽
;; （layout_init 据此判定“放不下 → 收小字号”）。
(define tab_geom
  (lambda () {
    (define lw 0)
    (define tot 0)
    (set! lw (maxi (twp TB_FPX "旅行商") (twp TB_FPX "图像演化")))
    (set! TB_W (maxi (rnd (* 72.0 K)) (+ lw (* 2 (u 12)))))
    (set! tot (- (* TAB_N (+ TB_W TB_GAP)) TB_GAP))
    (set! TB_X (maxi 0 (Math.floor (/ (- SW tot) 2))))
    tot }))

(define layout_init
  (lambda ()
    (define kx 0.0)
    (define ky 0.0)
    (define kf 0.0)
    (define pxm 12)
    (define pxl 16)
    (define n 0)
    {
      ;; ---- ① 屏尺寸 / 比例 / 有效字号 ----
      (set! SW (maxi (rnd (Gfx.width)) 1))
      (set! SH (maxi (rnd (Gfx.height)) 1))
      (set! kx (/ (* 1.0 SW) (* 1.0 DW)))
      (set! ky (/ (* 1.0 SH) (* 1.0 DH)))
      (set! SC (maxi (mini kx ky) 0.01))
      (set! pxm (maxi (rnd (Gfx.font_role_px 1)) 8))
      (set! pxl (maxi (rnd (Gfx.font_role_px 2)) 8))
      (if (< pxl pxm) (set! pxl pxm) #f)
      (set! kf (maxi (/ (* 1.0 pxm) 12.0) (/ (* 1.0 pxl) 16.0)))
      (set! K (mini (maxi (mini kx ky) kf) ky))
      (if (< K 0.35) (set! K 0.35) #f)
      (set! PM (mini pxm (maxi (rnd (* 12.0 K)) 8)))
      (set! PL (mini pxl (maxi (rnd (* 16.0 K)) 8)))
      (if (< PL PM) (set! PL PM) #f)
      (set! LM (line_h_of PM 15))
      (set! LL (line_h_of PL 18))
      (set! IM (ink_h_of PM 11))

      ;; ---- ② 两条栏：高 = round(1.6 × 中号行高) ----
      ;; 先 (EX.set_bar_h 0) 让 exit.scm 用**当前字号**重算自己的按钮几何（拿到 btn_h），
      ;; 再定栏高（下限：容得下「退出」按钮），最后 (EX.set_bar_h 栏高) 让按钮在栏内居中。
      (EX.set_bar_h 0)
      (set! BAR_H (maxi (rnd (* 1.6 LM)) EX.btn_h))       ; 下限：容得下「退出」按钮
      (set! TB_H BAR_H)
      (EX.set_bar_h BAR_H)
      (set! TB_Y (- SH TB_H))

      ;; ---- ③ 页签：宽跟标签，整组居中；窄屏 + 大字时逐 px 收小标签字号 ----
      (set! TB_GAP (u 2))
      (set! TB_INS (u 2))
      (set! TB_FPX (mini PM 48))
      (set! n (tab_geom))
      (while (and (> TB_FPX 8) (> n (- SW (* 4 (u 2)))))
        { (set! TB_FPX (- TB_FPX 1))
          (set! n (tab_geom)) })
      (set! TB_INK (ink_h_of TB_FPX IM))

      ;; ---- ④ 交付几何给两个库（页眉/页签栏高 + 右上角「退出」按钮的位置基准）----
      (TSP.set_layout BAR_H TB_H)
      (GEN.set_layout BAR_H TB_H EX.btn_w EX.btn_margin)
      (diag_layout)
    }))

;; 诊断行（e2e 探针据此断言栏高/居中；每次 layout_init 一条）
(define diag_layout
  (lambda () {
    (display "[evolution] layout screen=") (display SW) (display "x") (display SH)
    (display " k=") (display (Math.to_fixed K 3))
    (display " sc=") (display (Math.to_fixed SC 3))
    (display " pm=") (display PM)
    (display " pl=") (display PL)
    (display " lhm=") (display LM)
    (display " llm=") (display LL)
    (display " im=") (display IM)
    (display " barh=") (display BAR_H)
    (display " tabh=") (display TB_H)
    (display " taby=") (display TB_Y)
    (display " tabw=") (display TB_W)
    (display " tabgap=") (display TB_GAP)
    (display " tabins=") (display TB_INS)
    (display " tabx=") (display TB_X)
    (display " tabfpx=") (display TB_FPX)
    (display " tabink=") (display TB_INK)
    (display " exw=") (display EX.btn_w)
    (display " exh=") (display EX.btn_h)
    (display " exm=") (display EX.btn_margin)
    (newline) }))

;; ---- 当前页与节拍计数 ------------------------------------------------------

(define cur 0)                    ; 当前页（0..1）
(define tpx 0)                    ; 触屏坐标临时量（块内不能 define）
(define tpy 0)
(define tprev 0)                  ; 上一拍是否按住（电平→边沿）
(define thit -1)                  ; 页签命中结果临时量（-1 = 没命中，这一手归页/退出按钮）
(define swallow 0)                ; 本手是"点页签"的：松开沿也要吞掉（页看不到这一手）
(define key 0)                    ; Key.take_press 的临时量
(define dirty 0)                  ; 页签栏/按钮/输入造成的画面脏（页自己的脏标记见 page_dirty）
(define _timer 0)                 ; 定时器编号（只为让下面那句 set! 有绑定）

;; 节拍：每拍（≈每个宿主帧一次回调）两页都推进一步。只有一档常量、不再设“每几拍走
;; 一步”的计数器：宿主每轮事件循环只触发一次定时器回调，8ms 周期在宿主帧率下实际
;; 就是"每帧一拍"，与两个原始 App 各自的定时器节奏一致（旅行商 1 代/拍；图像演化
;; 一拍 BATCH=6 代，绘制在库内部按代数节流）。

;; 每页的单帧时间片（各库自己声明，这里只做分发）
(define budget_of
  (lambda (i)
    (if (== i 0) TSP.budget GEN.budget)))

;; 页签文案（"旅行商" 3 字、"图像演化" 4 字；页签宽按**实测**标签宽撑开，故任何字号都放得下）
(define label_of
  (lambda (i)
    (if (== i 0) "旅行商" "图像演化")))

;; 页名（诊断行用）
(define name_of
  (lambda (i)
    (if (== i 0) "tsp" "genetic")))

;; 该页已推进的代数（诊断用：切页时打一行，e2e 据此断言"切页不重置状态"）
(define steps_of
  (lambda (i)
    (if (== i 0) (TSP.steps) (GEN.steps))))

;; ---- 分发：推进 / 重绘 / 键盘（用平铺 if，不建闭包表）-----------------------

(define run_tick
  (lambda ()
    (if (== cur 0) (TSP.tick) #f)
    (if (== cur 1) (GEN.tick) #f)))

(define run_draw
  (lambda ()
    (if (== cur 0) (TSP.draw) #f)
    (if (== cur 1) (GEN.draw) #f)))

;; 当前页这一拍有没有画过（读后清零）。两个库各自维护脏标记：旅行商每拍都画（恒 1），
;; 图像演化每 DRAW_EVERY 代才画一帧。本 App 据此决定"要不要重画页签栏 + 推屏"——
;; 图像演化那些"只是又算了几代、画面没变"的拍子因此不会每帧白推一次（与
;; app/emergence.scm 对慢节拍页的处理同一口径）。
(define page_dirty
  (lambda ()
    (if (== cur 0) (TSP.take_dirty) (GEN.take_dirty))))

;; 本拍没被页签吃掉的键转发给当前页（只认两边各自约定的键码，其余忽略）
(define run_key
  (lambda (k)
    (if (== cur 0) (TSP.feed_key k) #f)
    (if (== cur 1) (GEN.feed_key k) #f)))

;; ---- 页签栏 ----------------------------------------------------------------

;; 页签 i 的左边（320 屏：87、161 —— 整组居中）
(define tab_x
  (lambda (i)
    (+ TB_X (* i (+ TB_W TB_GAP)))))

;; 命中的页签下标；不在页签里返回 -1（触屏判定用，坐标为像素）。
;; 页签以外的地方（含页签栏的空白段、右上角的「退出」按钮）一律返回 -1：
;; 那些手势归页内容 / (EX.check)，本 App 不吞。
(define tab_hit
  (lambda (px py)
    (if (< py TB_Y)
        -1
        (if (>= py (+ TB_Y TB_H))
            -1
            (if (< px TB_X)
                -1
                (if (< px (+ TB_X (* TAB_N (+ TB_W TB_GAP))))
                    (Math.floor (/ (- px TB_X) (+ TB_W TB_GAP)))
                    -1))))))

;; 画页签栏：深底 + 顶边细线 + 2 个页签（当前页高亮、整组居中）+ 不画退出按钮
;; （「退出」按钮在右上角，由调用方的 (draw_exit) 画）。
;; 标签**显式字号**绘制（不碰 (Gfx.set_font) 的进程级单例），水平/垂直都居中
;; （draw_text_px 的 y 是墨迹顶，故竖直按墨迹盒居中 = 与栏中线对齐）。
(define draw_tabs
  (lambda ()
    (define i 0)
    (define x 0)
    (define lw 0)
    (define ly 0)
    {
      (Gfx.fill_rect 0 TB_Y SW TB_H 16 17 21)
      (Gfx.fill_rect 0 TB_Y SW (u 1) 58 60 72)   ; 顶边细线：内容区 / 页签栏分界
      (set! ly (+ TB_Y (maxi 0 (Math.floor (/ (- TB_H TB_INK) 2.0)))))
      (set! i 0)
      (while (< i TAB_N) {
        (set! x (tab_x i))
        (set! lw (twp TB_FPX (label_of i)))
        (if (== i cur)
            { (Gfx.fill_rect x (+ TB_Y TB_INS) TB_W (- TB_H (* 2 TB_INS)) 96 152 216)
              (Gfx.draw_text_px TB_FPX (label_of i)
                                (+ x (maxi 0 (Math.floor (/ (- TB_W lw) 2.0)))) ly
                                10 14 22) }
            { (Gfx.fill_rect x (+ TB_Y TB_INS) TB_W (- TB_H (* 2 TB_INS)) 38 40 50)
              (Gfx.draw_text_px TB_FPX (label_of i)
                                (+ x (maxi 0 (Math.floor (/ (- TB_W lw) 2.0)))) ly
                                188 196 212) })
        (set! i (+ i 1)) })
    }))

;; 右上角的「退出」按钮：位置/尺寸全由 app/lib/exit.scm 自算（贴右缘、在顶栏内
;; 垂直居中——(EX.set_bar_h 栏高) 已在 layout_init 里设过）；热区同样由它登记。
(define draw_exit
  (lambda ()
    (EX.draw_button)))

;; ---- 整帧重绘（EX 的"留下"之后 / 从后台恢复时用）-------------------------

(define redraw
  (lambda ()
    {
      (run_draw)
      (draw_tabs)
      (draw_exit)
      (Gfx.refresh)
    }))

;; 从后台/设置页返回：用户可能改过字号 → 重算全部相对几何（两栏高/页签/两个库的版面）
;; 并重绘。状态（种群/代数）不重置——它活在两个库的模块级变量里。
(define relayout
  (lambda ()
    {
      (layout_init)
      (redraw)
    }))

;; ---- 切页 ------------------------------------------------------------------

;; 切到第 i 页：换时间片 → 立刻补一帧。状态由各库自己保留，这里不做任何重置。
(define switch_to
  (lambda (i)
    (if (== i cur)
        #f
        (if (< i 0)
            #f
            (if (>= i TAB_N)
                #f
                {
                  (set! cur i)
                  (set! dirty 1)
                  (App.set_timeslice (budget_of i))
                  (run_draw)
                  (display "[evolution] tab=") (display i)
                  (display " ") (display (name_of i))
                  (display " steps=") (display (steps_of i))
                  ;; 两页各自已推进的代数（tsp/genetic）：e2e 用它断言"切页保留状态、
                  ;; 后台页不推进"（切页那一刻打一行）。
                  (display " all=") (display (TSP.steps))
                  (display "/") (display (GEN.steps)) (newline)
                })))))

(define next_tab
  (lambda ()
    (switch_to (mod (+ cur 1) TAB_N))))

(define prev_tab
  (lambda ()
    (switch_to (mod (+ cur (- TAB_N 1)) TAB_N))))

;; ---- 输入：触屏页签 --------------------------------------------------------

;; 用**电平 + 自算边沿**判定（同 app/lib/button.scm 的 track / emergence 的页签栏）：
;; 命中页签才 (Touch.take_press) 吞掉这一下，页的内容区照旧收得到触摸。
;; 吞过按下沿的那一手，其**松开沿也要吞**（否则慢节奏页会把"没按过的松开"当成一次
;; 点按：图像演化的底部热区就是靠松开沿触发的）。
(define read_touch
  (lambda ()
    (if (Touch.is_available)
        {
          (if (Touch.is_pressed)
              {
                (if (== tprev 0)
                    {
                      (set! dirty 1)
                      (set! tpx (Touch.x))
                      (set! tpy (Touch.y))
                      (set! thit (tab_hit tpx tpy))
                      (if (>= thit 0)
                          { (Touch.take_press) (set! swallow 1) (switch_to thit) }
                          #f)
                    }
                    #f)
                (set! tprev 1)
              }
              {
                (if (== tprev 1)
                    { (set! dirty 1)
                      (if (== swallow 1) { (Touch.take_release) (set! swallow 0) } #f) }
                    #f)
                (set! tprev 0)
              })
        }
        #f)))

;; ---- 输入：键盘 ------------------------------------------------------------

;; 一次取完本拍所有按下沿（不取完会在队列里攒着，切页会"连跳好几页"）。
;; 键码见 hal_key.h：tab=9 left=3 right=4，'1'/'2' = 49/50。自己处理的键之外**原样
;; 转发**给当前页（Enter=13 重开旅行商 / 重开图像演化，d/D=100/68，g/G=103/71 换档）。
;; 27（ESC/A）不在这里处理——它由宿主记成返回请求，交给 (EX.check)。
(define read_key
  (lambda ()
    (if (Key.is_available)
        {
          (set! key (Key.take_press))
          (while (> key 0)
            {
              (set! dirty 1)
              (if (== key 9) (next_tab)
                  (if (== key 3) (prev_tab)
                      (if (== key 4) (next_tab)
                          (if (== key 49) (switch_to 0)
                              (if (== key 50) (switch_to 1)
                                  (run_key key))))))
              (set! key (Key.take_press))
            })
        }
        #f)))

;; ---- 主循环 ----------------------------------------------------------------

(define on_tick
  (lambda ()
    (define pd 0)
    {
      (EX.check)                 ; 返回请求 / 右上角「退出」按钮（宿主在触摸边沿判定）
      (read_touch)               ; 点页签切换（命中才吞这一手）
      (read_key)                 ; Tab / ←→ / 1~2，其余转发给当前页
      (run_tick)                 ; 当前页推进一拍（内部自己决定画不画、节流多少代）
      (set! pd (page_dirty))     ; 页这一拍画没画（无论下面推不推屏，先把标记消费掉）
      ;; 页内容画完之后覆盖画页签栏与退出按钮（各页整屏重绘会盖掉它们），然后统一
      ;; 推屏——页自己一律不调 (Gfx.refresh)。只有"画面真的变了"才做：
      ;; 慢节拍的页（图像演化每 DRAW_EVERY 代一帧）不必每帧把同一帧再推给宿主一次。
      (if (or (== dirty 1) (== pd 1))
          { (set! dirty 0) (draw_tabs) (draw_exit) (Gfx.refresh) }
          #f)
    }))

;; ---- 启动 ------------------------------------------------------------------
;;   顺序有意如此：
;;     ① (layout_init) —— 先现算两条栏高与页签几何（内含 EX 按钮几何的重算与 set_bar_h，
;;        所以右上角「退出」按钮在首帧就是居中且不越屏的）；
;;     ② (EX.install_with redraw) —— 登记“留下之后的重绘”，按钮文案/几何就位；
;;     ③ 两个库的 set_layout —— 把页眉高/页签栏高（+右上角按钮宽度基准）交给它们，
;;        它们据此现算自己的版面（早于 init，故首帧就是新版面）；
;;     ④ 两库的 init 各自撒种/建代价矩阵/建参考表。之后状态一直留在自己的模块里，
;;        切页只换"谁在被 tick"与时间片。

(layout_init)
(EX.install_with redraw)
(EX.on_resume relayout)      ; 从后台/设置页返回：字号可能变了 → 重算版面 + 重绘
(TSP.init)
(GEN.init)
(App.set_timeslice (budget_of 0))
(redraw)
(display "[evolution] boot tabs=") (display TAB_N) (newline)
(set! _timer (System.set_interval TICK_MS on_tick))

;; ---- 退出：硬 A/ESC / 右上角按钮 → 宿主全局退出确认框（见 app/lib/exit.scm）----
;;  确认 → 宿主本帧末销毁本 App；留下 → (redraw) 擦掉对话框残影（已在上面登记）
