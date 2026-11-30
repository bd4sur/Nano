;@id=evolution
;@title=演化算法
;@version=2026-11-30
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
;; 版面（自适应任意 ≥320×240 的屏幕；下面 W/H 是实际屏幕尺寸）：
;;   y 0..(H-18)  当前页的内容区（各页自己带页眉，自己决定怎么排）
;;   y (H-18)..H  页签栏（18px）：2 个页签（72×16，间隔 2px，**整组水平居中**）
;;   右上角 (W-50, 2) 固定是「退出」按钮，与其它 App 一致
;; 页签栏由本 App **在页的内容画完之后**覆盖绘制，所以各页可以放心整屏重绘
;; （包括 Gfx.clear）；各页只需把内容铺到 y<(H-18) 为止（TAB_H=18 在两个库里都是
;; 常量；旅行商的曲线、图像演化的按钮带都已让开这一条）。两页的图形部分（TSP 地图、
;; 演化图像）各自按**整数倍**放大并在可用区域里居中，页眉/页签/按钮的文字尺寸不变。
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

;; ---- 版面几何 --------------------------------------------------------------

(define W (Gfx.width))            ; 屏幕宽（≥320）
(define H (Gfx.height))           ; 屏幕高（≥240）
(define TAB_N 2)                  ; 页签数
(define TB_H 18)                  ; 页签栏高度（与两个库里的 TAB_H / TAB_Y 常量必须一致）
(define TB_Y (- H TB_H))          ; 页签栏顶边
(define TB_W 72)                  ; 页签宽度（4 个全角字 48px + 两侧内边距 = 64 < 72）
(define TB_GAP 2)                 ; 页签间距
;; 页签整组**水平居中**（退出按钮已挪到右上角，页签栏右侧不再有按钮要避让）
(define TB_X (Math.floor (/ (- W (- (* TAB_N (+ TB_W TB_GAP)) TB_GAP)) 2)))
;; 「退出」按钮：**右上角**（与其它 App 一致）。宽度取 EX.btn_w 而不是写死——
;; 那个按钮加宽过（36 → 46），写死会把按钮推出屏幕右缘。
(define EB_X (- W (+ EX.btn_w 4)))
(define EB_Y 2)
(define TICK_MS 8)                ; 单定时器周期（≈每个宿主帧一次回调）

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

;; 页签文案（12px 字："旅行商" 3 字 = 36px、"图像演化" 4 字 = 48px，都放得下）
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
;; （「退出」按钮在右上角，由调用方的 (draw_exit) 画）
(define draw_tabs
  (lambda ()
    (define i 0)
    (define x 0)
    (Gfx.set_font 1)                       ; 12px 抗锯齿字（字模是跨 App 共享的静态量）
    (Gfx.fill_rect 0 TB_Y W TB_H 16 17 21)
    (Gfx.fill_rect 0 TB_Y W 1 58 60 72)    ; 顶边细线：内容区 / 页签栏分界
    (set! i 0)
    (while (< i TAB_N) {
      (set! x (tab_x i))
      (if (== i cur)
          { (Gfx.fill_rect x (+ TB_Y 2) TB_W (- TB_H 4) 96 152 216)
            (Gfx.draw_text (label_of i) (+ x 12) (+ TB_Y 2) 10 14 22) }
          { (Gfx.fill_rect x (+ TB_Y 2) TB_W (- TB_H 4) 38 40 50)
            (Gfx.draw_text (label_of i) (+ x 12) (+ TB_Y 2) 188 196 212) })
      (set! i (+ i 1)) })))

;; 右上角的「退出」按钮（位置由 EX 记录；热区由 (App.set_exit_button) 登记）
(define draw_exit
  (lambda ()
    (EX.draw_button_at EB_X EB_Y)))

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
;;   两个库的 init 都跑一遍（各自撒种/建代价矩阵/建参考表）。之后每页的状态一直留在
;;   自己的模块里，切页只换"谁在被 tick"与时间片。

(TSP.init)
(GEN.init)
(App.set_timeslice (budget_of 0))
(Gfx.clear)
(TSP.draw)
(draw_tabs)
(draw_exit)
(Gfx.refresh)
(display "[evolution] boot tabs=") (display TAB_N) (newline)
(set! _timer (System.set_interval TICK_MS on_tick))

;; ---- 退出：硬 A/ESC / 右上角按钮 → 宿主全局退出确认框（见 app/lib/exit.scm）----
;;  确认 → 宿主本帧末销毁本 App；留下 → redraw 擦掉对话框残影
(EX.install_with redraw)
