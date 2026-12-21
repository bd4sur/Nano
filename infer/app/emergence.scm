;@id=emergence
;@title=人工生命
;@version=2026-12-21
;; ============================================================================
;; 人工生命（Emergence / ALife）—— 灵机应用程序：五个"简单规则 → 复杂行为"的合集
;;
;; 运行环境：灵机（Animac）解释器 + Nano Gfx / Touch / Key / Diag 本地库
;;
;; 本 App 把原先五个独立 App 合并成一页五签（底部页签栏），Tab / ←→ / 数字键 1~5
;; 或点页签切换：
;;     ① 生命游戏   app/lib/alife_gol.scm        （康威，B3/S23，离散二值 CA）
;;     ② 反应扩散   app/lib/alife_grayscott.scm  （Gray-Scott PDE 数值解）
;;     ③ Lenia      app/lib/alife_lenia.scm      （连续态元胞自动机，环形核卷积）
;;     ④ 粒子生命   app/lib/alife_particle.scm   （离格多体：距离核力自组织）
;;     ⑤ 流沙       app/lib/alife_fallingsand.scm（106×80 颗粒物理沙盒，8 材质）
;;
;; 分工（这是本文件唯一的架构决定）：
;;   · 五个模型各自是一个**库**（app/lib/alife_*.scm），内部状态全部是模块级变量；
;;     它们不再自装定时器、不再推屏、不再管退出按钮。对外只有四个入口：
;;         init   —— 一次性初始化（撒种/建核/分配表）
;;         tick   —— 推进一拍（内部可能被抢占拆到多帧，宿主不关心）
;;         draw   —— 只重绘整屏，不改状态（切页回来/模态框关闭后补帧）
;;         budget —— 本页需要的单帧时间片（见下）
;;   · 本 App 只做一个"单定时器 + 页签 + 退出按钮"的外壳：每拍先处理输入，再按当前
;;     页的节拍决定要不要调它的 tick，然后画页签栏、画「退出」按钮、推屏。
;;
;; 为什么切换能"保持状态不变"：状态活在库的模块级变量里，切页只是**不再调它的
;; tick**——不销毁、不重置、不重新初始化。切回来时用 draw 补一帧即可。
;; 反过来说，后台页**不推进**（省 CPU；五个模型都在同一进程里跑会很重）。
;;
;; 节拍（为什么不是每拍都 tick）：一个进程只能有一个定时器（上游运行时每轮事件循环
;; 对同一进程只触发一个定时器回调，见 app/lib/exit.scm 头部），所以五页共用一个 8ms
;; 的定时器（≈每个宿主帧一次回调），每页再按「每几拍走一步」自己的节奏：
;;     生命游戏 每拍 1 代（≈60 代/秒，与原 App 一致）
;;     反应扩散 每 6 拍 1 步（≈10 步/秒，与原 App 的 wasm 实测 8~12fps 同量级）
;;     Lenia    每 3 拍 1 步（≈20 步/秒，原 App 50ms/拍 × 2 步的实测同量级）
;;     粒子生命 每拍 1 步（≈60 步/秒，与原 App 一致）
;;     流沙     每 2 拍 1 步（≈30 步/秒，与原独立 App 的 TICK_MS=33 一致）
;; 计时用**回调计数**而不是 (Diag.ms) 的差值：宿主只在本轮有空时才触发回调，错过的
;; 周期会被合并，按墙上时间做累加会让慢机上的页跳步；按帧计数则每页的"一步/几帧"
;; 在任何帧率下都是同一个观感。
;;
;; 单帧预算（App.set_timeslice）：宿主每帧只驱动解释器一个时间片（默认 312500 条
;; 指令）。各页需求差一个数量级，故**切页时**按该页的 budget 申请；超过上限的部分
;; （反应扩散/Lenia 的一步）本来就会被抢占拆到相邻几帧里跑完，与它们作为独立 App
;; 时的行为一致。
;;
;; 版面（任意逻辑分辨率 / 任意宿主字号，几何全在 app/lib/alife_layout.scm）：
;;   y 0..TOP_H-1        当前页的顶栏（各页自己画：一行 HUD = 标题 | 参数 | 右侧计数）
;;   y TOP_H..TAB_Y-1    当前页的内容区（各页自己按需切网格 / 世界坐标）
;;   y TAB_Y..SH-1       页签栏：5 个页签等分「左缘 → 退出按钮前」的宽度 + 右端「退出」
;; 顶栏与页签栏的高度都 = round(1.6 × 中号字体行高)，栏内文字与按钮一律垂直居中。
;; 这两个高度只有一份定义（alife_layout.scm 的 TOP_H / TAB_H，外壳与五个页面库共用）；
;; 以前每个文件各写一个 18/12/30 的字面量、靠注释“必须一致”的做法已删除。
;; 页签栏由本 App **在页的内容画完之后**覆盖绘制，所以各页可以放心整屏重绘
;; （包括 Gfx.clear）；各页只需把内容铺到 y<TAB_Y 为止。
;;
;; 输入：
;;   · 触屏：点页签切换（只吞掉落在页签栏里的按下沿，页的内容区照旧收得到触摸）；
;;   · 键盘：（native Key）Tab / → 下一签，← 上一签，1~5 直跳；
;;   · 硬 A/ESC：与其它 App 一致——(EX.check) 弹全局退出确认框。
;;
;; 解释器约束（manual.md + doc/AGENTS.md，逐条遵守）：算术恒二参数；无 list/let；
;; lambda 体内 define 只放在开头；`'()` 是模块级静态字面量，只可安全 push 一次；
;; 语句位置的 if 两个分支都要留下值（否则操作数栈失衡）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Key)
(native App)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC + 底部「退出」按钮 → 全局退出确认框
(import AL "app/lib/alife_layout.scm") ; 共用版面：顶栏/底栏高、内容区、字号、缩放因子

(AL.ensure)                      ; 幂等：读画布尺寸与宿主字号，算一遍全套几何

;; 版面小工具的本地别名（定义在 alife_layout.scm）
(define max2 AL.max2)
(define min2 AL.min2)

;; 五个模型（原 app/gol.scm / grayscott.scm / lenia.scm / particlelife.scm /
;; fallingsand.scm，2026-11 / 2026-12 并入本 App 后降格为库；别名不能冲突）
(import GOL "app/lib/alife_gol.scm")
(import GS  "app/lib/alife_grayscott.scm")
(import LN  "app/lib/alife_lenia.scm")
(import PL  "app/lib/alife_particle.scm")
(import FS  "app/lib/alife_fallingsand.scm")

;; ---- 版面几何 --------------------------------------------------------------
;; 全部来自 alife_layout.scm（K = min(W/320,H/240)，顶栏/底栏 = round(1.6×中号行高)）：
;;   320×240 → 两条栏 24 / 内容区 24..216；960×720 → 两条栏 72 / 内容区 72..648。

(define W AL.SW)                  ; 画布宽
(define H AL.SH)                  ; 画布高
(define TAB_N 5)                  ; 页签数
(define TB_H AL.TAB_H)            ; 页签栏高度（= 顶栏高 = round(1.6×中号行高)）
(define TB_Y AL.TAB_Y)            ; 页签栏顶边 = H − TB_H
(define TB_X AL.MG)               ; 第一个页签的左边
(define TB_GAP AL.MG)             ; 页签间距
(define TB_W 64)                  ; 页签宽度（由 (tab_w) 按屏宽现算，这里只是初值）
(define TB_GX 6)                  ; 最后一个页签与「退出」按钮之间的间隙（(tab_gx) 现算）
;; 「退出」按钮：页签栏右端（与栏内文字同一条中线）。宽度取 EX.btn_w 而不是写死——
;; 那个按钮加宽过（36 → 46），且会随分辨率 / 字号等比放大（见 app/lib/exit.scm）。
(define TICK_MS 8)                ; 单定时器周期（≈每个宿主帧一次回调）

;; 页签 / 退出按钮之间的间隙：设计 3px × K（320×240 上是 6，与旧版一致）
(define tab_gx
  (lambda () (max2 TB_GAP (Math.round (* 3.0 AL.K)))))

;; 页签宽：把「左缘 → 退出按钮左缘前」的剩余宽度四等分。
;; 320×240 上 = (320 − 2 − 3×2 − 6 − 46 − 4) / 4 = 64（与旧版的 64×4 一致）。
(define tab_w
  (lambda ()
    (max2 1
      (Math.floor (/ (* 1.0 (- (- (- (- W TB_X)
                                     (* TB_GAP (- TAB_N 1)))
                                  TB_GX)
                               (+ EX.btn_w EX.btn_margin)))
                    TAB_N)))))

;; 现算并缓存页签几何（绘制与命中两处共用；EX 的按钮文案会变（退出↔返回）、
;; 宽度也可能跟着变，所以每拍重算，别在启动时快照）
(define tab_geom
  (lambda () {
    (set! TB_GX (tab_gx))
    (set! TB_W (tab_w))
  }))

;; 「退出」按钮的左上角：贴页签栏右缘、在栏内垂直居中
(define EB_X (lambda () (- (- W EX.btn_w) EX.btn_margin)))
(define EB_Y (lambda () (+ TB_Y (Math.floor (/ (- TB_H EX.btn_h) 2)))))

;; ---- 当前页与节拍计数 ------------------------------------------------------

(define cur 0)                    ; 当前页（0..3）
(define acc 0)                    ; 距上一拍已过的回调数（到 pace 就推进一步）
(define tpx 0)                    ; 触屏坐标临时量（块内不能 define）
(define tpy 0)
(define tprev 0)                  ; 上一拍是否按住（电平→边沿）
(define dirty 1)                  ; 本拍画面是否需要推屏（省掉"什么都没变"的重复 refresh）
(define thit -1)                  ; 页签命中结果临时量（-1 = 没命中）
(define key 0)                    ; Key.take_press 的临时量
(define _timer 0)                 ; 定时器编号（只为让下面那句 set! 有绑定）

;; 每页的节拍：每几个回调走一步（见文件头的「节拍」）
(define pace_of
  (lambda (i)
    (if (== i 0) 1
        (if (== i 1) 6
            (if (== i 2) 3
                (if (== i 3) 1 2))))))

;; 每页的单帧时间片（各库自己声明，这里只做分发）
(define budget_of
  (lambda (i)
    (if (== i 0) GOL.budget
        (if (== i 1) GS.budget
            (if (== i 2) LN.budget
                (if (== i 3) PL.budget FS.budget))))))

;; 页签文案（中号字；320×240 上 5 个页签各约 51px，4 个全角字由 fit_px 自动收小；
;; 再窄就把该页签的字号收小，见 (draw_tabs)）
(define label_of
  (lambda (i)
    (if (== i 0) "生命游戏"
        (if (== i 1) "反应扩散"
            (if (== i 2) "Lenia"
                (if (== i 3) "粒子生命" "流沙"))))))

;; 页名（诊断行用）
(define name_of
  (lambda (i)
    (if (== i 0) "gol"
        (if (== i 1) "grayscott"
            (if (== i 2) "lenia"
                (if (== i 3) "particlelife" "fallingsand"))))))

;; 该页已推进的步数（诊断用：切页时打一行，e2e 据此断言"切页不重置状态"）
(define steps_of
  (lambda (i)
    (if (== i 0) (GOL.steps)
        (if (== i 1) (GS.steps)
            (if (== i 2) (LN.steps)
                (if (== i 3) (PL.steps) (FS.steps)))))))

;; ---- 分发：推进 / 重绘（用平铺 if，不建闭包表）-----------------------------

(define run_tick
  (lambda ()
    (if (== cur 0) (GOL.tick) #f)
    (if (== cur 1) (GS.tick) #f)
    (if (== cur 2) (LN.tick) #f)
    (if (== cur 3) (PL.tick) #f)
    (if (== cur 4) (FS.tick) #f)))

(define run_draw
  (lambda ()
    (if (== cur 0) (GOL.draw) #f)
    (if (== cur 1) (GS.draw) #f)
    (if (== cur 2) (LN.draw) #f)
    (if (== cur 3) (PL.draw) #f)
    (if (== cur 4) (FS.draw) #f)))

;; ---- 页签栏 ----------------------------------------------------------------

;; 页签 i 的左边（步进 = 页签宽 + 间隙；320×240 上 5 枚页签步进 53，右端 265，
;; 给右端的「退出」按钮（x=270 起）留 5px）
(define tab_x
  (lambda (i)
    (+ TB_X (* i (+ TB_W TB_GAP)))))

;; 命中的页签下标；不在页签栏里返回 -1（触屏判定用，坐标为像素）
(define tab_hit
  (lambda (px py) {
    (tab_geom)
    (if (< py TB_Y)
        -1
        (if (>= py (+ TB_Y TB_H))
            -1
            (if (< px TB_X)
                -1
                (if (< px (+ TB_X (* TAB_N (+ TB_W TB_GAP))))
                    (Math.floor (/ (- px TB_X) (+ TB_W TB_GAP)))
                    -1))))
  }))

;; 画页签栏：深底 + 顶边细线 + 5 个页签（当前页高亮）+ 不画退出按钮（调用方画）
;; 页签文字一律走 AL.tbox_px：墨迹盒垂直居中 + 水平居中，放不下就把该页签的字号收小；
;; 不再用 (Gfx.set_font) 的进程级单例，也不再写死 12px / 左内衬 8px。
(define draw_tabs
  (lambda ()
    (define i 0)
    (define x 0)
    (define ty 0)
    (define th 0)
    (define pad 0)
    (define lab "")
    (define lpx 12)
    (tab_geom)
    ;; 页签在栏内的上下内衬：设计 2px × K，但总要留得下一行中号字的墨迹
    (set! pad (min2 (max2 1 (Math.round (* 2.0 AL.K)))
                    (max2 1 (Math.floor (/ (- TB_H AL.IH) 2)))))
    (set! ty (+ TB_Y pad))
    (set! th (max2 1 (- TB_H (* 2 pad))))
    (Gfx.fill_rect 0 TB_Y W TB_H 16 17 21)
    (Gfx.fill_rect 0 TB_Y W (AL.spx 1) 58 60 72)    ; 顶边细线：内容区 / 页签栏分界
    (set! i 0)
    (while (< i TAB_N) {
      (set! x (tab_x i))
      (set! lab (label_of i))
      ;; 标签字号：中号为上限，页签内宽放不下就收小（下限 8px，与字体系统一致）
      (set! lpx (AL.fit_px lab (- TB_W (max2 2 (Math.round (* 4.0 AL.K)))) AL.PM))
      (if (== i cur)
          { (Gfx.fill_rect x ty TB_W th 96 152 216)
            (AL.tbox_px lab x ty TB_W th lpx 10 14 22) }
          { (Gfx.fill_rect x ty TB_W th 38 40 50)
            (AL.tbox_px lab x ty TB_W th lpx 188 196 212) })
      (set! i (+ i 1)) })))

;; 右下角的「退出」按钮（位置由 EX 记录；热区由 (App.set_exit_button) 登记）。
;; 每拍现算位置：栏高 / 字号 / 按钮文案变化时它自动跟着走，且与页签文字同一条中线。
(define draw_exit
  (lambda ()
    (EX.draw_button_at (EB_X) (EB_Y))))

;; ---- 整帧重绘（EX 的"留下"之后 / 从后台恢复时用）-------------------------

(define redraw
  (lambda ()
    {
      (run_draw)
      (draw_tabs)
      (draw_exit)
      (Gfx.refresh)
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
                  (set! acc 0)
                  (set! dirty 1)
                  (App.set_timeslice (budget_of i))
                  (run_draw)
                  (display "[emergence] tab=") (display i)
                  (display " ") (display (name_of i))
                  (display " steps=") (display (steps_of i))
                  ;; 五页各自已推进的步数（gol/grayscott/lenia/particlelife/fallingsand）：
                  ;; e2e 用它断言"切页保留状态、后台页不推进"（切页那一刻打一行）。
                  (display " all=") (display (GOL.steps)) (display "/") (display (GS.steps))
                  (display "/") (display (LN.steps)) (display "/") (display (PL.steps))
                  (display "/") (display (FS.steps)) (newline)
                })))))

(define next_tab
  (lambda ()
    (switch_to (mod (+ cur 1) TAB_N))))

(define prev_tab
  (lambda ()
    (switch_to (mod (+ cur (- TAB_N 1)) TAB_N))))

;; ---- 输入：触屏页签 --------------------------------------------------------

;; 与 particlelife 的「重置」按钮同一手法：用**电平 + 自算边沿**判定，
;; 命中才取走按下沿（吞掉这一下，页的内容区不会把它当成自己的点按）。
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
                      (if (>= tpy TB_Y)
                          { (set! thit (tab_hit tpx tpy))
                            (if (>= thit 0) (switch_to thit) #f)
                            (Touch.take_press) }
                          #f)
                    }
                    #f)
                (set! tprev 1)
              }
              { (if (== tprev 1) (set! dirty 1) #f) (set! tprev 0) })
        }
        #f)))

;; ---- 输入：键盘 ------------------------------------------------------------

;; 一次取完本拍所有按下沿（不取完会在队列里攒着，切页会"连跳好几页"）。
;; 键码见 manual / hal_key.h：tab=9 left=3 right=4，'1'..'5' = 49..53。
;; 27（ESC/A）不在这里处理——它由宿主记成返回请求，交给 (EX.check)。
(define handle_key
  (lambda (k)
    (if (== k 9) (next_tab) #f)
    (if (== k 3) (prev_tab) #f)
    (if (== k 4) (next_tab) #f)
    (if (>= k 49) { (if (<= k 53) (switch_to (- k 49)) #f) } #f)))

(define read_key
  (lambda ()
    (if (Key.is_available)
        {
          (set! key (Key.take_press))
          (while (> key 0)
            {
              (set! dirty 1)
              (handle_key key)
              (set! key (Key.take_press))
            })
        }
        #f)))

;; ---- 主循环 ----------------------------------------------------------------

(define on_tick
  (lambda ()
    {
      (EX.check)                 ; 返回请求 / 右下角「退出」按钮（宿主在触摸边沿判定）
      (read_touch)               ; 点页签切换
      (read_key)                 ; Tab / ←→ / 1~5
      (set! acc (+ acc 1))
      (if (>= acc (pace_of cur))
          { (set! acc 0) (set! dirty 1) (run_tick) }
          #f)
      (draw_tabs)
      (draw_exit)
      ;; 只有"画的内容真的变了"才推屏：慢节拍的页（反应扩散/ Lenia）不必每拍把同一帧
      ;; 再推给宿主一次。页签栏/退出按钮仍然每拍重画（它们压在页的内容之上，页自己
      ;; 整屏重绘会盖掉），但重画本身不产生推屏。
      (if (== dirty 1)
          { (set! dirty 0) (Gfx.refresh) }
          #f)
    }))

;; ---- 版面诊断行（浏览器探针据此核对几何，不必写死基准坐标）-----------------

(define diag_layout
  (lambda ()
    (define pad 0)
    (define th 0)
    {
      (tab_geom)
      (set! pad (max2 1 (Math.round (* 2.0 AL.K))))
      (set! th (max2 1 (- TB_H (* 2 pad))))
      (display "[emergence] tabs n=") (display TAB_N)
      (display " w=") (display TB_W)
      (display " x0=") (display TB_X)
      (display " gap=") (display TB_GAP)
      (display " y=") (display TB_Y)
      (display " h=") (display TB_H)
      (display " th=") (display th)
      (display " ty=") (display (+ TB_Y pad))
      (display " ebx=") (display (EB_X))
      (display " eby=") (display (EB_Y))
      (display " ebw=") (display EX.btn_w)
      (display " ebh=") (display EX.btn_h)
      (newline)
    }))

;; ---- 启动 ------------------------------------------------------------------
;;   顺序：`(AL.ensure)`（import 处已跑）→ `EX.install_with`（exit.scm 按分辨率/字号先算
;;   自己的按钮几何，本 App 的页签宽要用 EX.btn_w）→ 五个库的 init（各自撒种/建核/
;;   分配表，并按 alife_layout 的几何切网格）→ 首帧 → 诊断行 → 定时器。

(EX.install_with redraw)
(GOL.init)
(GS.init)
(LN.init)
(PL.init)
(FS.init)
(App.set_timeslice (budget_of 0))
(Gfx.clear)
(GOL.draw)
(draw_tabs)
(draw_exit)
(Gfx.refresh)
(display "[emergence] boot tabs=") (display TAB_N) (newline)
(AL.diag)
(diag_layout)
(set! _timer (System.set_interval TICK_MS on_tick))

;; ---- 退出：硬 A/ESC / 页签栏右端按钮 → 宿主全局退出确认框（见 app/lib/exit.scm）----
;;  确认 → 宿主本帧末销毁本 App；留下 → redraw 擦掉对话框残影
;;  （(EX.install_with redraw) 已在上面启动段调过，这里只记语义。）
