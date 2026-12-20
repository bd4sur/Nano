;@id=verlet
;@title=多体与水草
;@version=2026-12-20
;; ============================================================================
;; Verlet 物理玩具 + 发光水草 —— 灵机应用程序（双摆 / 绳 / 布 / 发光水草）
;;
;; 运行环境：灵机（Animac）解释器 + Nano Gfx / System / Touch / Diag 本地库
;;
;; 2026-12-20：原 app/kelp.scm（发光水草）整体并入本 App，作为第 4 个功能
;; （底部按钮栏切换：双摆 / 绳 / 布 / 水草；水草功能内保留原左上角「草地 ↔ 水草」
;; 模式按钮）。原 verlet 的三个场景不再自动轮播，改为按钮点按切换、停留在所选功能。
;;
;; 三个 Verlet 场景：
;;   ① 双摆：拉格朗日方程 + 半隐式欧拉（每步 4 个子步），笔尖留下渐隐轨迹；
;;   ② 绳：两条绳子（每条 28 个质点）挂在顶部，重力 + 摆动风，位置级约束松弛；
;;   ③ 布：20×13 网格（260 个质点 / 487 根约束），顶边若干点固定，风吹出褶皱。
;;
;; 第 ④ 个功能（发光水草，原 kelp.scm 整体移植）：
;;   · 草地模式（MODE 0）：50×25 = 1250 根单模弯曲模型，淡色抗锯齿线（mode 1）
;;     铺满内容区，流场正弦摆动；手指拖动搅水、点按激发扩散光环；
;;   · 水草模式（MODE 1）：原 34×22 节位置型 Verlet 链（常量加 K 前缀），状态常驻；
;;   · 两套模型的状态都常驻，切换只改 MODE，不重置；切到其它功能时本功能不推进。
;;   · 单帧时间片：水草功能需要 (App.set_timeslice 900000)（默认 312500 不够
;;     1250 根 × 5 段的预算），切到水草功能时申请，切回 Verlet 场景恢复默认值。
;;
;; 版面：顶部栏放标题/统计（水草功能放模式按钮与交互提示）与右上角退出按钮；
;; 底部栏放 4 个功能按钮（双摆 / 绳 / 布 / 水草），均为通用控件 app/lib/button.scm。
;; 所有几何按实际画布尺寸与宿主语义中号字号现算（任意分辨率 / 任意字号）。
;;
;; 方法说明（Verlet 位置积分）：
;;   每步先由"当前位置 − 上一位置"得到速度，再加外力更新位置；
;;   然后对每根约束做若干轮松弛：把两个质点沿连线各推回一半偏差（固定点权重 0）。
;;   速度隐含在位置差里，所以不需要显式存速度，也不会数值爆掉。
;;
;; ---------------------------------------------------------------------------
;; 节奏：**物理按墙钟走，渲染尽力而为**（2026-11-18 重做计时模型）
;;
;;   旧版把「一拍 = 一个物理步」绑在 System.set_interval 的定时间隔上（40ms）。宿主的
;;   定时器只在 GUI 帧边界（浏览器 rAF ≈16.7ms、掌机 30fps）检查到期，而周期定时器又是
;;   按「触发时刻 + 间隔」重排的，于是 40ms 被向上量化到 3 帧 = 50ms：实际只有 20 拍/秒，
;;   既比设计的 25Hz 慢 25%，画面也发涩（见 app/lib/badapple.scm 文件头的同一记录）。
;;
;;   现在改成两级：
;;     · 节拍（TICK_MS = 16）：只管"尽量每帧画一次"——60Hz 宿主就是 ~60 拍/秒；
;;     · 物理步（STEP_MS = 20）：**由墙钟差值累加器驱动**，一拍可能跑 0~3 步，跑多少
;;       只取决于真实流逝的时间。计时用 (System.timestamp)：它是宿主的**整数毫秒**
;;       （27 位无符号，算术精确，不受 wasm32 短尾数影响），而且在回归台上是虚拟时钟
;;       ——于是“逐帧比对”类回归仍能确定性地复现本 App 的演化。
;;   于是物理的真实速度与宿主帧率**解耦**：快机器 60 拍/秒（画得顺）、慢机器 20 拍/秒
;;   （物理照样按真实时间推进，不会像旧版那样在 30fps 宿主上退化成 15Hz）。
;;   卡顿/切后台恢复时对积压做上限（RESYNC_MS）与丢弃，不会"补课"雪崩。
;;
;;   物理常量按「步长 20ms」重新标定（旧版是 40ms/步）：位置级外力（重力、风）是每步
;;   的**位移**，随 dt² 缩放 → ÷4；速度阻尼是每步的乘性因子 → 开方；风的正弦相位、
;;   双摆的积分步长随 dt 线性缩放。三个场景的**真实速度与旧版一致**，只是采样率翻倍。
;;   场景轮播按步数计（SCENE_STEPS = 1400 步 × 20ms = 28s，与旧版 700 拍 × 40ms 相同）。
;;
;; 实测（本机无头 Chromium + wasm32，320×240 软件光栅）：物理恒定 50 步/秒（旧版 20 步/秒）；
;;   渲染 双摆 ~57、绳 ~50、布 ~44 拍/秒（旧版三个场景一律 20 拍/秒）。单步耗时：
;;   双摆 <0.2ms、绳 ~0.7ms、布 ~3ms；每拍另加 ~1.5ms 绘制 + ~0.3ms 推屏（旧版布每拍
;;   ~6ms，而且一拍只算一个 40ms 的物理步）。
;;
;; 顺带做的热点优化（都是 IL 层等价改写，不改画面与物理语义）：
;;   · 列表下标都是整数，去掉全部 (Math.floor i) —— get_item/set_item! 本来就接受浮点
;;     下标（四舍五入），循环里每处一次 native 调用是纯浪费（旧版布场景每步 ~2 万个）；
;;   · 松弛循环把 pxa/pya/pxb/pyb 各读一次（旧版每根约束读 8 次位置、写 4 次）；
;;     两端都是自由点时走"各退一半"的快路径，省掉两次除法（布/绳里 99% 是这种）；
;;   · 积分循环复用已读出的 px/py 写 qx/qy；风的相位在循环外算好并 mod 2π（长时间运行
;;     也不会因为相位变大而在 wasm32 短尾数上抖动）；
;;   · 双摆轨迹改成每 2 个物理步记一个点（= 40ms 模拟时间一个点），环状缓冲长度不变，
;;     轨迹的**时间跨度**与旧版一致；绘制时按下标顺序走一遍环，不再每段两次 mod+floor。
;;
;; 按《灵机用户参考手册》编写（这些点都踩过，务必遵守）：
;;   · 算术运算固定二参数（(+ a b c) 会被错误编译），取负写 (- 0 x)；
;;   · `/` 恒为浮点、`mod` 恒返回浮点且符号随被除数 —— 列表下标一律用整数循环变量；
;;   · 没有 let/case/do/for/return；没有 list/append/map/for-each；
;;   · define 只能写 (define f (lambda ...))，同一作用域内不得重名；
;;   · cond 每个子句只接受单个表达式；while 体不是独立词法区域；
;;   · and/or 结果恒为布尔；Math 库没有 min/max；Math.PI 是函数要 (Math.PI)；
;;   · (cons 0 '()) 建出的表带一个哑元素，须先 pop 掉；
;;   · 定时器回调包一层 lambda 注册（wasm32 上"自由变量很多的模块级闭包"直接注册
;;     会一次都不触发，见 app/doom.scm 文件头的同一记录）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native Diag)
(native System)
(native Touch)
(native App)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 全局退出确认框
(import BTN "app/lib/button.scm") ; 底部功能按钮 / 水草模式按钮

;; ---- 画布 / 设计基准（320x240 + 中号 12px / 行高 16）---------------------
;; 任意分辨率 / 任意字号改造：所有屏幕几何由 layout_init 按实际画布尺寸与
;; 宿主语义中号字号现算；顶栏（退出按钮）与底栏（HUD）等高 = round(1.6 × 中号
;; 行高)（下限容下墨高与退出按钮），栏内文字按墨迹盒、按钮按矩形垂直居中。

(define DW 320.0)
(define DH 240.0)
(define SW 320)                    ; 屏宽（layout_init 现测）
(define SH 240)                    ; 屏高
(define SX 1.0)                    ; SW / 320
(define SY 1.0)                    ; SH / 240
(define SC 1.0)                    ; min(SX, SY)：场景几何视觉比例
(define KS 1.0)                    ; PM / 12（字号比例）
(define K 1.0)                     ; min(max(SC, KS), SY)：边距/厚度比例
(define GSC 1.0)                   ; 场景几何比例（极端栏高下按可用高度收缩）
(define PMW 12)                    ; 宿主语义中号字号（诊断用）
(define PM 12)                     ; 有效中号字号（极端字号下逐 px 收小，下限 8）
(define LH 16)                     ; 中号行高（现问宿主）
(define IH 12)                     ; 中号墨高（「中」基线上高 + 下深）

;; ---- 虚拟顶栏 / 底栏（初值 = 320x240 基准；layout_init 现算）---------------
(define BAR_H 26)
(define TOP_H 26)
(define BOT_H 26)
(define BOT_Y 214)
(define VH 214)                    ; 场景可绘制高度 = 底栏上沿
(define VHF 214.0)
(define HUD_X 4)
(define HUD_TY 219)
(define HUD_TW 48)
(define HUD_MAXW 188)
(define HUD_RIGHT 266)
(define HUD_ST_X 196)
(define HUD_STW 96)
(define HUD_ST_MAXW 120)
(define HUD_TITLE "双摆 · 混沌轨迹")
(define HUD_STAT_SAMPLE "999ms  质点 999")
(define CLX0 2.0)
(define CLX1 318.0)
(define CLY0 2.0)
(define CLY1 212.0)

;; ---- 顶栏（水草模式按钮 / 提示）与底栏功能按钮（初值；layout_init 现算）----
(define EXL 270)
(define MB_X 6)                    ; 水草功能左上角「草地 ↔ 水草」按钮
(define MB_Y 5)
(define MB_W 56)
(define MB_H 16)
(define HINT_X 68)
(define HINT_TY 7)
(define HINT_TW 96)
(define HINT_MAXW 198)
(define HINT_S "拖动搅水 · 点按激波")
(define TB_X 4)                    ; 底部 4 个功能按钮（等分）
(define TB_Y 216)
(define TB_W 75)
(define TB_H 20)
(define TB_GAP 3)
(define TB_N 4)

(define TICK_MS 16)              ; 节拍：尽量每帧一拍（60Hz 宿主 → ~60 拍/秒）
(define STEP_MS 20)              ; 物理步长（毫秒，真实时间）
(define STEP_MAX 3)              ; 单拍最多推进的物理步数（防卡顿后的"补课"雪崩）
(define RESYNC_MS 200)           ; 单拍最多认领的流逝时间（切后台/长卡顿后的上限）
(define SCENE_STEPS 1400)        ; 每个场景 1400 步 × 20ms = 28 s

;; ---- 通用 Verlet 存储 ------------------------------------------------------
;; 位置 px/py；上一位置 qx/qy；权重 fg（0=固定点，1=自由点）
;; 约束：ca/cb 为两端点下标，cl 为静止长度

(define px (cons 0 (quote ())))
(define py (cons 0 (quote ())))
(define qx (cons 0 (quote ())))
(define qy (cons 0 (quote ())))
(define fg (cons 0 (quote ())))
(define ca (cons 0 (quote ())))
(define cb (cons 0 (quote ())))
(define cl (cons 0 (quote ())))
(define anx (cons 0 (quote ())))   ; 固定点的基准位置，用于让锚点轻微摆动
(define any (cons 0 (quote ())))

;; 每步的重力位移与每步的速度阻尼（按 20ms 步长标定；旧版 40ms 步长时为 0.30 / 0.994）
(define GRAV 0.075)
(define DAMP 0.997)

(define clear_world
  (lambda ()
    (while (> (length px) 0) { (pop px) })
    (while (> (length py) 0) { (pop py) })
    (while (> (length qx) 0) { (pop qx) })
    (while (> (length qy) 0) { (pop qy) })
    (while (> (length fg) 0) { (pop fg) })
    (while (> (length ca) 0) { (pop ca) })
    (while (> (length cb) 0) { (pop cb) })
    (while (> (length cl) 0) { (pop cl) })
    (while (> (length anx) 0) { (pop anx) })
    (while (> (length any) 0) { (pop any) })))

;; 加一个质点；pinned=1 表示固定不动
(define add_p
  (lambda (x y pinned)
    (push px x)
    (push py y)
    (push qx x)
    (push qy y)
    (if (== pinned 1) { (push fg 0.0) } { (push fg 1.0) })
    (push anx x)
    (push any y)))

(define add_c
  (lambda (i j len)
    (push ca i)
    (push cb j)
    (push cl len)))

;; ---- Verlet 一步：积分 + 约束松弛 ------------------------------------------

(define integrate_step
  (lambda (wind t)
    (define i 0) (define n 0)
    (define vx 0.0) (define vy 0.0) (define fx 0.0) (define fy 0.0)
    (define x 0.0) (define y 0.0) (define oy 0.0) (define ph 0.0)
    ;; 风的相位在循环外算好（并按 2π 折回：长时间运行也不会在 wasm32 的短尾数上抖动）
    (define ph1 0.0) (define ph2 0.0)
    (set! ph1 (mod (* 0.0225 (+ t 0.0)) 6.283185307))
    (set! ph2 (mod (* 0.0155 (+ t 0.0)) 6.283185307))
    (set! n (length px))
    (set! i 0)
    (while (< i n) {
      (if (> (get_item fg i) 0.5)
          {
            (set! x (get_item px i))
            (set! y (get_item py i))
            (set! vx (* (- x (get_item qx i)) DAMP))
            (set! vy (* (- y (get_item qy i)) DAMP))
            ;; 风：沿 x 方向，按质点序号与时间做正弦扰动，配合少量竖直分量
            (set! ph (+ (* 0.11 i) ph1))
            (set! fx (* (* wind SC) (Math.sin ph)))
            (set! ph (+ (* 0.07 i) ph2))
            (set! oy (* 0.35 (Math.sin ph)))
            (set! fy (+ (* GRAV SC) (* (* wind SC) oy)))
            (set_item! qx i x)
            (set_item! qy i y)
            (set_item! px i (+ x (+ vx fx)))
            (set_item! py i (+ y (+ vy fy))) }
          {})
      (set! i (+ i 1)) })))

(define clamp_world
  (lambda ()
    (define i 0) (define n 0) (define x 0.0) (define y 0.0)
    (set! n (length px))
    (set! i 0)
    (while (< i n) {
      (if (> (get_item fg i) 0.5)
          {
            (set! x (get_item px i))
            (set! y (get_item py i))
            (if (< x CLX0) { (set! x CLX0) })
            (if (> x CLX1) { (set! x CLX1) })
            (if (< y CLY0) { (set! y CLY0) })
            (if (> y CLY1) { (set! y CLY1) })
            (set_item! px i x)
            (set_item! py i y) }
          {})
      (set! i (+ i 1)) })))

;; 让固定点轻微摆动（持续给整个系统注入能量，避免几秒后完全静止）
(define sway_pins
  (lambda (amp spd phase)
    (define i 0) (define n 0)
    (define sx 0.0) (define sy 0.0)
    (set! n (length fg))
    (set! i 0)
    (while (< i n) {
      (if (< (get_item fg i) 0.5)
          {
            (set! sx (+ (get_item anx i) (* (* amp SX) (Math.sin (+ (* spd i) phase)))))
            (set! sy (get_item any i))
            (set_item! px i sx)
            (set_item! py i sy) }
          {})
      (set! i (+ i 1)) })))

;; 约束松弛。每根约束：读 4 个位置、写 4 个位置（旧版读 8 次——位置被读了两遍）。
;; 绝大多数约束两端都是自由点（wa=wb=1），走"各退一半偏差"的快路径：省掉两次除法；
;; 含固定点的约束（布/绳的锚点相连的那几根）走通用式。
(define relax
  (lambda (iters)
    (define it 0) (define k 0) (define na 0)
    (define ia 0) (define ib 0) (define ws 0.0)
    (define dx 0.0) (define dy 0.0) (define d 0.0) (define diff 0.0)
    (define pxa 0.0) (define pya 0.0) (define pxb 0.0) (define pyb 0.0)
    (define ax 0.0) (define ay 0.0) (define wa 0.0) (define wb 0.0)
    (set! na (length ca))
    (set! it 0)
    (while (< it iters) {
      (set! k 0)
      (while (< k na) {
        (set! ia (get_item ca k))
        (set! ib (get_item cb k))
        (set! pxa (get_item px ia))
        (set! pya (get_item py ia))
        (set! pxb (get_item px ib))
        (set! pyb (get_item py ib))
        (set! dx (- pxb pxa))
        (set! dy (- pyb pya))
        (set! d (Math.sqrt (+ (* dx dx) (* dy dy))))
        (if (< d 0.000001) { (set! d 0.000001) })
        (set! diff (/ (- d (get_item cl k)) d))
        (set! wa (get_item fg ia))
        (set! wb (get_item fg ib))
        (set! ws (+ wa wb))
        (if (> ws 1.5)
            {
              (set! ax (* 0.5 (* dx diff)))
              (set! ay (* 0.5 (* dy diff)))
              (set_item! px ia (+ pxa ax))
              (set_item! py ia (+ pya ay))
              (set_item! px ib (- pxb ax))
              (set_item! py ib (- pyb ay)) }
            { (if (> ws 0.0001)
                  {
                    (set! ax (/ (* dx diff) ws))
                    (set! ay (/ (* dy diff) ws))
                    (set_item! px ia (+ pxa (* ax wa)))
                    (set_item! py ia (+ pya (* ay wa)))
                    (set_item! px ib (- pxb (* ax wb)))
                    (set_item! py ib (- pyb (* ay wb))) }
                  {}) })
        (set! k (+ k 1)) })
      (set! it (+ it 1)) })))

;; 把所有约束画成线段（颜色由竖直位置与序号决定）
(define draw_links
  (lambda (r0 g0 b0 r1 g1 b1)
    (define k 0) (define na 0) (define ia 0) (define ib 0)
    (define y 0.0) (define f 0.0) (define r 0) (define g 0) (define b 0)
    (define dr 0.0) (define dg 0.0) (define db 0.0)
    (set! dr (- r1 r0))
    (set! dg (- g1 g0))
    (set! db (- b1 b0))
    (set! na (length ca))
    (set! k 0)
    (while (< k na) {
      (set! ia (get_item ca k))
      (set! ib (get_item cb k))
      (set! y (get_item py ia))
      (set! f (/ y VHF))
      (if (> f 1.0) { (set! f 1.0) })
      (if (< f 0.0) { (set! f 0.0) })
      (set! r (Math.floor (+ r0 (* dr f))))
      (set! g (Math.floor (+ g0 (* dg f))))
      (set! b (Math.floor (+ b0 (* db f))))
      (Gfx.draw_line (Math.floor (get_item px ia)) (Math.floor (get_item py ia))
                     (Math.floor (get_item px ib)) (Math.floor (get_item py ib))
                     r g b)
      (set! k (+ k 1)) })))

(define draw_pins
  (lambda (r g b)
    (define i 0) (define n 0)
    (set! n (length fg))
    (set! i 0)
    (while (< i n) {
      (if (< (get_item fg i) 0.5)
          { (Gfx.fill_circle (Math.floor (get_item px i))
                             (Math.floor (get_item py i)) R_PIN r g b) }
          {})
      (set! i (+ i 1)) })))

;; ---- 背景 ------------------------------------------------------------------

(define draw_bg
  (lambda ()
    (define i 0) (define y0 0) (define y1 0) (define f 0.0)
    (define r 0) (define g 0) (define b 0)
    (set! i 0)
    (while (< i 8) {
      (set! y0 (Math.floor (/ (* i VH) 8)))
      (set! y1 (Math.floor (/ (* (+ i 1) VH) 8)))
      (set! f (/ (+ i 0.0) 7.0))
      (set! r (Math.floor (+ 8.0 (* 22.0 f))))
      (set! g (Math.floor (+ 12.0 (* 34.0 f))))
      (set! b (Math.floor (+ 28.0 (* 54.0 f))))
      (Gfx.fill_rect 0 y0 SW (- y1 y0) r g b)
      (set! i (+ i 1)) })))

;; ---- 场景 0：双摆 ----------------------------------------------------------

(define th1 2.1) (define th2 2.5)
(define w1 0.0) (define w2 0.0)
(define L1 66.0) (define L2 54.0)
(define PIVX 160.0) (define PIVY 120.0)
(define PG 9.81)
(define LOFF 1.0)                 ; 双线杆的副线偏移（按 K）
(define R_PIV 3.0) (define R_MID 5.0) (define R_END 6.0) (define R_PIN 3.0)
(define TN 420)                  ; 轨迹点上限（每 2 步一点 = 40ms 模拟时间，总跨度 16.8 s）
(define TNF 419.0)
(define trail (cons 0 (quote ())))
(define trail_i 0)
(define bobx 0.0) (define boby 0.0)

(define scene0_init
  (lambda ()
    (define i 0)
    (clear_world)
    (while (> (length trail) 0) { (pop trail) })
    (set! i 0)
    (while (< i (* 2 TN)) { (push trail 0.0) (set! i (+ i 1)) })
    (set! trail_i 0)
    (set! th1 2.1) (set! th2 2.5)
    (set! w1 0.0) (set! w2 0.0)))

;; 单子步：拉格朗日方程（m1=m2=1）
(define pend_sub
  (lambda (dt)
    (define d 0.0) (define den 0.0) (define sd 0.0)
    (define n1 0.0) (define n2 0.0) (define t1 0.0) (define t2 0.0)
    (define t3 0.0) (define a1 0.0) (define a2 0.0)
    (set! d (- th1 th2))
    (set! den (- 3.0 (Math.cos (* 2.0 d))))
    (set! sd (Math.sin d))
    ;; a1 = [ -g(3 sinθ1 + sin(θ1-2θ2)) - 2 sin(d)(ω2²L2 + ω1²L1 cos d) ] / (L1·den)
    (set! t1 (* 3.0 (Math.sin th1)))
    (set! t2 (Math.sin (- th1 (* 2.0 th2))))
    (set! t3 (* (- 0.0 PG) (+ t1 t2)))
    (set! n1 (* w2 w2))
    (set! n1 (* n1 L2))
    (set! n2 (* w1 w1))
    (set! n2 (* n2 L1))
    (set! n2 (* n2 (Math.cos d)))
    (set! n1 (+ n1 n2))
    (set! n1 (* 2.0 (* sd n1)))
    (set! a1 (/ (- t3 n1) (* L1 den)))
    ;; a2 = 2 sin(d)(ω1²L1·2 + 2g cosθ1 + ω2²L2 cos d) / (L2·den)
    (set! n1 (* w1 w1))
    (set! n1 (* n1 L1))
    (set! n1 (* n1 2.0))
    (set! n2 (* PG 2.0))
    (set! n2 (* n2 (Math.cos th1)))
    (set! n1 (+ n1 n2))
    (set! n2 (* w2 w2))
    (set! n2 (* n2 L2))
    (set! n2 (* n2 (Math.cos d)))
    (set! n1 (+ n1 n2))
    (set! a2 (/ (* 2.0 (* sd n1)) (* L2 den)))
    ;; 半隐式欧拉
    (set! w1 (+ w1 (* a1 dt)))
    (set! w2 (+ w2 (* a2 dt)))
    (set! th1 (+ th1 (* w1 dt)))
    (set! th2 (+ th2 (* w2 dt)))))

(define scene0_step
  (lambda (t)
    (define s 0) (define x1 0.0) (define y1 0.0) (define idx 0)
    ;; 4 × 0.005 s = 20 ms 模拟时间/步（旧版 8 × 0.005 s = 40 ms/拍）
    (set! s 0)
    (while (< s 4) { (pend_sub 0.005) (set! s (+ s 1)) })
    (set! x1 (+ PIVX (* L1 (Math.sin th1))))
    (set! y1 (+ PIVY (* L1 (Math.cos th1))))
    (set! bobx (+ x1 (* L2 (Math.sin th2))))
    (set! boby (+ y1 (* L2 (Math.cos th2))))
    ;; 轨迹每 2 步记一点（= 40ms 模拟时间一点），时间跨度与旧版一致
    (if (== (mod t 2) 0)
        {
          (set! idx (* 2 trail_i))
          (set_item! trail idx bobx)
          (set_item! trail (+ idx 1) boby)
          (set! trail_i (+ trail_i 1))
          (if (>= trail_i TN) { (set! trail_i 0) }) }
        {})))

(define scene0_draw
  (lambda ()
    (define k 0) (define ia 0) (define ib 0) (define idx 0)
    (define x0 0.0) (define y0 0.0) (define x1 0.0) (define y1 0.0)
    (define f 0.0) (define r 0) (define g 0) (define b 0)
    (define x1j 0.0) (define y1j 0.0)
    ;; 轨迹：越旧越暗（环状缓冲，从最旧的点开始顺着走到最新的点）
    (set! ia (Math.floor (mod (+ trail_i 1) TN)))
    (set! k 0)
    (while (< k (- TN 1)) {
      (set! ib (+ ia 1))
      (if (>= ib TN) { (set! ib 0) })
      (set! idx (* 2 ia))
      (set! x0 (get_item trail idx))
      (set! y0 (get_item trail (+ idx 1)))
      (set! idx (* 2 ib))
      (set! x1 (get_item trail idx))
      (set! y1 (get_item trail (+ idx 1)))
      (set! f (/ (+ k 0.0) TNF))
      (set! r (Math.floor (+ 30.0 (* 190.0 f))))
      (set! g (Math.floor (+ 40.0 (* 120.0 f))))
      (set! b (Math.floor (+ 70.0 (* 150.0 f))))
      (if (> (+ x0 y0) 1.0)
          { (Gfx.draw_line (Math.floor x0) (Math.floor y0)
                           (Math.floor x1) (Math.floor y1) r g b) }
          {})
      (set! ia ib)
      (set! k (+ k 1)) })
    ;; 两根杆 + 两个球
    (set! x1j (+ PIVX (* L1 (Math.sin th1))))
    (set! y1j (+ PIVY (* L1 (Math.cos th1))))
    (Gfx.draw_line (Math.floor PIVX) (Math.floor PIVY) (Math.floor x1j) (Math.floor y1j) 210 220 240)
    (Gfx.draw_line (Math.floor (+ PIVX LOFF)) (Math.floor PIVY) (Math.floor (+ x1j LOFF)) (Math.floor y1j) 210 220 240)
    (Gfx.draw_line (Math.floor x1j) (Math.floor y1j) (Math.floor bobx) (Math.floor boby) 210 220 240)
    (Gfx.draw_line (Math.floor (+ x1j LOFF)) (Math.floor y1j) (Math.floor (+ bobx LOFF)) (Math.floor boby) 210 220 240)
    (Gfx.fill_circle (Math.floor PIVX) (Math.floor PIVY) R_PIV 240 240 250)
    (Gfx.fill_circle (Math.floor x1j) (Math.floor y1j) R_MID 255 214 120)
    (Gfx.fill_circle (Math.floor bobx) (Math.floor boby) R_END 255 128 96)))

;; ---- 场景 1：绳 ------------------------------------------------------------

(define rope_n 28)
(define ROPE_X1 92.0) (define ROPE_X2 232.0)
(define ROPE_Y1 20.0) (define ROPE_Y2 26.0)
(define ROPE_SEG 7.0) (define ROPE_AMP 17.0)

(define scene1_init
  (lambda ()
    (define i 0) (define seg 7.0) (define x0 0.0) (define y0 0.0)
    (define amp 17.0)
    (clear_world)
    ;; 两条绳，锚点分别在左、右上方，长度不同
    (set! seg ROPE_SEG)
    (set! amp ROPE_AMP)
    (set! x0 ROPE_X1)
    (set! y0 ROPE_Y1)
    (set! i 0)
    (while (< i rope_n) {
      (if (== i 0)
          { (add_p x0 y0 1) }
          { (add_p (+ x0 (* amp (Math.sin (* 0.31 (+ i 0.0)))))
                   (+ y0 (* seg (+ i 0.0))) 0) })
      (if (> i 0) { (add_c (- i 1) i seg) })
      (set! i (+ i 1)) })
    (set! x0 ROPE_X2)
    (set! y0 ROPE_Y2)
    (set! i 0)
    (while (< i rope_n) {
      (if (== i 0)
          { (add_p x0 y0 1) }
          { (add_p (+ x0 (* (- 0.0 amp) (Math.sin (* 0.29 (+ i 0.0)))))
                   (+ y0 (* seg (+ i 0.0))) 0) })
      (if (> i 0) { (add_c (+ rope_n (- i 1)) (+ rope_n i) seg) })
      (set! i (+ i 1)) })))

(define scene1_step
  (lambda (t)
    (sway_pins 22.0 0.055 0.0)
    (integrate_step 0.04 t)
    (relax 6)
    (clamp_world)))

(define scene1_draw
  (lambda ()
    (draw_links 90 200 255 150 130 255)
    (draw_pins 255 235 150)))

;; ---- 场景 2：布 ------------------------------------------------------------

(define CW2 20)
(define CH2 13)
(define SPX 14.0)
(define X0 27.0)
(define Y0 34.0)

(define scene2_init
  (lambda ()
    (define j 0) (define i 0) (define n 0)
    (clear_world)
    (set! j 0)
    (while (< j CH2) {
      (set! i 0)
      (while (< i CW2) {
        (set! n (+ (* j CW2) i))
        ;; 顶边每隔 5 个点固定一个，形成窗帘式褶皱
        (if (== j 0)
            { (if (== (mod i 5) 0) { (add_p (+ X0 (* SPX i)) Y0 1) } { (add_p (+ X0 (* SPX i)) Y0 0) }) }
            { (add_p (+ X0 (* SPX i)) (+ Y0 (* SPX j)) 0) })
        (if (> i 0) { (add_c (- n 1) n SPX) })
        (if (> j 0) { (add_c (- n CW2) n SPX) })
        (set! i (+ i 1)) })
      (set! j (+ j 1)) })))

(define scene2_step
  (lambda (t)
    (sway_pins 7.0 0.09 0.0)
    (integrate_step 0.065 t)
    (relax 3)
    (clamp_world)))

(define scene2_draw
  (lambda ()
    (draw_links 120 200 255 235 225 250)
    (draw_pins 255 240 160)))

;; ---- 场景调度 --------------------------------------------------------------

(define scene 0)
(define sname "双摆")
(define scene_count 3)
(define frame_ms 0)
(define step_no 0)               ; 物理步计数（风的时间基准）
(define scene_steps 0)           ; 本场景已推进的物理步数

(define load_scene
  (lambda (i)
    (set! scene i)
    (set! scene_steps 0)
    (if (== i 0) { (set! sname "双摆 · 混沌轨迹") (scene0_init) })
    (if (== i 1) { (set! sname "绳 · 双摆绳") (scene1_init) })
    (if (== i 2) { (set! sname "布 · 风吹褶皱") (scene2_init) })))

(define step_scene
  (lambda ()
    (if (== scene 0) { (scene0_step step_no) })
    (if (== scene 1) { (scene1_step step_no) })
    (if (== scene 2) { (scene2_step step_no) })
    (set! step_no (+ step_no 1))
    (set! scene_steps (+ scene_steps 1))))

(define draw_scene
  (lambda ()
    (if (== scene 0) { (scene0_draw) })
    (if (== scene 1) { (scene1_draw) })
    (if (== scene 2) { (scene2_draw) })))

;; ---- 版面现算（320x240 基准；任意分辨率 / 任意字号）----------------------

(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))

;; 设计 px → 屏幕 px（边距/厚度用；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))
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
      (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; U+4E2D「中」
      (if (list? gm) (max2 1 (rnd (+ (get_item gm 1) (get_item gm 2)))) fb)
    }))
(define metrics
  (lambda ()
    {
      (set! LH (line_h_of PM 15))
      (set! IH (ink_h_of PM 11))
    }))

;; 在 [y, y+h) 内按墨迹盒垂直居中 → draw_text_px 要的墨迹顶
(define vcen
  (lambda (y h)
    (+ y (max2 0 (Math.floor (/ (- h IH) 2.0))))))

;; 按像素宽裁剪（正常字号不触发；极端字号下作兜底）
(define clip_px
  (lambda (s maxw)
    {
      (define n (String.length s))
      (define i 0)
      (define acc "")
      (define keep 1)
      (if (<= (tw s) maxw)
          s
          {
            (while (and (< i n) (== keep 1))
              {
                (if (<= (tw (String.concat acc (String.charAt s i))) maxw)
                    (set! acc (String.concat acc (String.charAt s i)))
                    (set! keep 0))
                (set! i (+ i 1))
              })
            acc
          })
    }))

;; ============================================================================
;; 发光水草（原 app/kelp.scm 整体并入；功能 3）
;;
;; 草地模式（MODE 0）：50×25 根单模弯曲模型（每根只维护弯曲角 b / 角速度 bv，
;;   沿弧长行走生成形状）；水草模式（MODE 1）：原 34×22 节位置型 Verlet 链。
;; 两套状态常驻，左上角按钮只改 MODE；切到其它功能时不推进本功能。
;; ============================================================================

(define NCOL 50)                   ; 草地列数（根数固定，保性能预算）
(define NROW 25)                   ; 草地行数
(define NS (* NCOL NROW))
(define L0 4.5)                    ; 每节步长（px，按 SC）
(define NMIN 4)                    ; 每根最少节数
(define NMAX 5)                    ; 每根最多节数
(define FUR_MX 4)                  ; 草地根节点左右边距
(define FUR_MY 8)                  ; 草地根节点上下边距
(define FUR_JY 5.0)                ; 草地行抖动幅度
(define FFX 0.017)                 ; 草地流场 x 空间频率
(define FFY 0.011)                 ; 草地流场 y 空间频率（低频）
(define FFY2 0.023)                ; 草地流场 y 空间频率（高频）
(define RING_W 2.0)                ; 激波光环线宽
(define GLOW_R 26.0)               ; 手指柔光半径

;; ---- 弯曲动力学 ----
(define K1 24.0)                   ; 弹簧（1/s²）
(define K2 4.6)                    ; 阻尼（1/s）
(define BMAX 0.95)                 ; 平衡弯角幅值（弧度）
(define DROOP 0.16)                ; 静态下垂（弧度）

;; ---- 交互 ----
(define FR 64.0)                   ; 手指影响半径（px，按 SC）
(define FR2I (/ 1.0 (* FR FR)))
(define FVMAX 700.0)               ; 手指速度上限（按 SC）
(define FKICK 1.9)                 ; 平衡弯角被手指推开的幅度
(define FLIFT 0.55)                ; 同时把下垂"抬"起来
(define PW 22.0)                   ; 激波环半宽（按 SC）
(define PWI (/ 1.0 PW))
(define PRMAX 240.0)               ; 激波最大半径（按 SC）
(define PSPD 250.0)                ; 激波扩散速度（按 SC）
(define PKICK 1.6)

;; ---- 状态 ----
(define MODE 0)                    ; 0 = 草地；1 = 水草（Verlet 链）
(define MB '())                    ; 水草模式切换按钮（app/lib/button.scm）
(define FB0 '())                   ; 底部功能按钮
(define FB1 '())
(define FB2 '())
(define FB3 '())
(define FEATURE 0)                 ; 0 双摆 / 1 绳 / 2 布 / 3 水草
(define feature_count 4)
(define MNAME "草地")

(define T 0.0)                     ; 水草功能自己的模拟时间（仅激活时推进）
(define LASTMS 0)
(define FRAMES 0)                  ; 水草诊断帧计数
(define TICKS 0)
(define ACC 0.0)
(define NODES 0)                   ; 本帧段数（诊断）
(define BEND 0.0)                  ; 平均 |b|
(define SWAY 0.0)                  ; 平均 |bv|
(define STIR 0)
(define HITMAX 0)                  ; 窗口内命中根数峰值
(define HIT 0)

(define RX '())                    ; 根 x
(define RY '())                    ; 根 y
(define RN '())                    ; 节数
(define RP '())                    ; 预计算的倾斜角 lean0
(define RB '())                    ; 弯曲角 b
(define RV '())                    ; 弯曲角速度 bv

;; 手指
(define FT #f)
(define FPV #f)
(define FX 0.0)
(define FY 0.0)
(define PFX 0.0)
(define PFY 0.0)
(define FVX 0.0)
(define FVY 0.0)

;; 激波
(define PA 0)
(define PX0 0.0)
(define PY0 0.0)
(define PR 0.0)
(define PLO 0.0)
(define PHI 0.0)

;; 触屏 UI 手势门控：从顶栏/底栏开始的触摸不传给水草交互
(define UIPREV 0)
(define UIGUARD 0)

;; ---- 颜色寄存器 ----
(define HR 0.0)
(define HG 0.0)
(define HB 0.0)
(define _h6 0.0)
(define _hi 0.0)
(define _hf 0.0)
(define _p 0.0)
(define _q 0.0)
(define _w 0.0)
(define _i 0)
(define _x 0.0)
(define _y 0.0)
(define _y2 0.0)

(define hsv
  (lambda (h s v)
    (set! _h6 (* (mod (+ h 64.0) 1.0) 6.0))
    (set! _hi (Math.floor _h6))
    (set! _hf (- _h6 _hi))
    (set! _p (* v (- 1.0 s)))
    (set! _q (* v (- 1.0 (* s _hf))))
    (set! _w (* v (- 1.0 (* s (- 1.0 _hf)))))
    (cond ((< _hi 1.0) { (set! HR (* v 255.0)) (set! HG (* _w 255.0)) (set! HB (* _p 255.0)) })
          ((< _hi 2.0) { (set! HR (* _q 255.0)) (set! HG (* v 255.0)) (set! HB (* _p 255.0)) })
          ((< _hi 3.0) { (set! HR (* _p 255.0)) (set! HG (* v 255.0)) (set! HB (* _w 255.0)) })
          ((< _hi 4.0) { (set! HR (* _p 255.0)) (set! HG (* _q 255.0)) (set! HB (* v 255.0)) })
          ((< _hi 5.0) { (set! HR (* _w 255.0)) (set! HG (* _p 255.0)) (set! HB (* v 255.0)) })
          (else       { (set! HR (* v 255.0)) (set! HG (* _p 255.0)) (set! HB (* _q 255.0)) }))))

;; 加色抗锯齿线（mode 3）：水面波光、激波光环
(define seg
  (lambda (x1 y1 x2 y2 w k)
    (Gfx.draw_line_aa x1 y1 x2 y2 w (* HR k) (* HG k) (* HB k))))

;; 发丝本体：mode 1（按覆盖率不透明混合）+ 吴小林路径（w=1.0）
(define segm
  (lambda (x1 y1 x2 y2 w k)
    (Gfx.draw_line_aa_mode x1 y1 x2 y2 w (* HR k) (* HG k) (* HB k) 1)))

;; ---- 初始化：根节点铺满内容区（行内抖动），按从上到下顺序 ⇒ 下层压住上层 ---
(define build_fur
  (lambda ()
    (define lrx (cons 0 '()))
    (define lry (cons 0 '()))
    (define lrn (cons 0 '()))
    (define lrp (cons 0 '()))
    (define lrb (cons 0 '()))
    (define lrv (cons 0 '()))
    (pop lrx) (pop lry) (pop lrn) (pop lrp) (pop lrb) (pop lrv)
    (define row 0)
    (define col 0)
    (define sx 0.0)
    (define sy 0.0)
    (define ph 0.0)
    (define y0 0.0)
    (define yh 0.0)
    (set! y0 (+ (+ 0.0 TOP_H) FUR_MY))
    (set! yh (- (+ 0.0 VH) (+ (+ 0.0 TOP_H) (* 2 FUR_MY))))
    (if (< yh 1.0) (set! yh 1.0) #f)
    (while (< row NROW) {
      (set! sy (+ (+ y0
                     (* row (/ yh (- NROW 1))))
                  (* FUR_JY (- (Math.random) 0.5))))
      (set! col 0)
      (while (< col NCOL) {
        (set! sx (+ (+ (+ 0.0 FUR_MX)
                       (* col (/ (- SW (* 2 FUR_MX)) (- NCOL 1))))
                    (* (/ (- SW (* 2 FUR_MX)) (- NCOL 1)) (- (Math.random) 0.5))))
        (set! ph (* 6.2831853 (Math.random)))
        (push lrx sx)
        (push lry sy)
        (push lrn (Math.floor (+ NMIN (* (- (+ NMAX 1) NMIN) (Math.random)))))
        (push lrp (* 0.22 (Math.sin ph)))
        (push lrb (* 0.12 (Math.sin ph)))
        (push lrv 0.0)
        (set! col (+ col 1))
      })
      (set! row (+ row 1))
    })
    (set! RX lrx) (set! RY lry) (set! RN lrn) (set! RP lrp)
    (set! RB lrb) (set! RV lrv)))

;; ---- 水草模式（MODE 1）—— 原 kelp.scm 的位置型 Verlet 链，常量加 K 前缀 ----
(define NB 34)
(define NN 22)
(define KL0 9.0)                    ; 段长（按 SC）
(define KELP_MX 10)                ; 水草根部左右边距
(define KELP_MY 4)                 ; 水草根部距内容区底边
(define FLOOR_H 4)                 ; 海底底边厚度
(define FLOOR_CLAMP 207.0)         ; 节点不穿过海底的 y 上限
(define DR 5.0)
(define HST (/ 1.0 (- NB 1)))
(define INVN (/ 1.0 (- NN 1)))
(define FA 150.0)                  ; 流场/浮力加速度尺度（按 SC）
(define FB 360.0)                  ; 浮力（按 SC）
(define KFR 56.0)                  ; 水草手指影响半径（按 SC）
(define KFR2I (/ 1.0 (* KFR KFR)))
(define DTX 0.004)
(define DTY 0.0016)
(define DPK 0.030)
(define DSW 0.010)
(define DUP 0.22)                  ; 手指上抬位移（按 SC）
(define KR 9.0)
(define KPACC 1800.0)              ; 激波冲击加速度（按 SC）
(define KBIAS 34.0)                ; 逐链水流偏置（按 SC）
(define KF_YS 0.021)               ; 水草流场空间频率（x/y 各自按屏比例）
(define KF_XS 0.013)
(define KF_YH 0.058)
(define KF_XB 0.017)
(define PX '())
(define PY '())
(define OX '())
(define OY '())

(define build_kelp
  (lambda ()
    (define lx (cons 0 '()))
    (define ly (cons 0 '()))
    (define lox (cons 0 '()))
    (define loy (cons 0 '()))
    (pop lx) (pop ly) (pop lox) (pop loy)
    (define b 0)
    (define n 0)
    (define rx 0.0)
    (define sx 0.0)
    (define sy 0.0)
    (define ry 0.0)
    (while (< b NB) {
      (set! rx (+ (+ (+ 0.0 KELP_MX)
                     (* b (/ (- SW (* 2 KELP_MX)) (- NB 1))))
                  (* (* 5.0 SC) (- (Math.random) 0.5))))
      (set! ry (+ (- (+ 0.0 VH) KELP_MY) (* (* 3.0 SC) (Math.sin (* b 0.7)))))
      (set! n 0)
      (while (< n NN) {
        (set! sx (+ rx (* (* 2.0 SC) (- (Math.random) 0.5))))
        (set! sy (- ry (* n KL0)))
        (push lx sx)
        (push ly sy)
        (push lox sx)
        (push loy sy)
        (set! n (+ n 1))
      })
      (set! b (+ b 1))
    })
    (set! PX lx) (set! PY ly) (set! OX lox) (set! OY loy)))

(define KIACT 0)

(define step_kelp
  (lambda (t dt ft fx fy fvx fvy pa px0 py0 pr)
    (define b 0)
    (define n 0)
    (define plo 0.0)
    (define phi 0.0)
    (define i 0)
    (define x 0.0)
    (define y 0.0)
    (define ox 0.0)
    (define oy 0.0)
    (define ax 0.0)
    (define ay 0.0)
    (define nx 0.0)
    (define ny 0.0)
    (define xp 0.0)
    (define yp 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (define d 0.0)
    (define fr 0.0)
    (define hf 0.0)
    (define gb 0.0)
    (define bb 0.0)
    (define xr 0.0)
    (define iv 0.0)
    (define ex 0.0)
    (define ey 0.0)
    (define sex 0.0)
    (define sey 0.0)
    (define dt2 0.0)
    (define dmp 0.0)
    (define tv 0.0)
    (define tvx 0.0)
    (define tvy 0.0)
    (define kk 0.0)
    (define ddx 0.0)
    (define ddy 0.0)
    (define rr2 0.0)
    (define f 0.0)
    (define sg 0.0)
    (define srr 0.0)
    (define irr 0.0)
    (define ncnt 0)
    (set! plo (- pr PW))
    (set! plo (* plo plo))
    (set! phi (+ pr PW))
    (set! phi (* phi phi))
    (set! KIACT 0)
    (if ft (set! KIACT 1) #f)
    (if (== pa 1) (set! KIACT 1) #f)
    (set! dt2 (* dt dt))
    (set! dmp (Math.exp (* (- 0.0 DR) dt)))
    (set! ncnt 0)
    (set! tv 0.0)
    (set! b 0)
    (while (< b NB) {
      (set! i (* b NN))
      (set! hf (* b HST))
      (if (< hf 0.5)
          { (set! HR (+ 60.0 (* 120.0 hf)))
            (set! HG (+ 235.0 (* (- 0.0 190.0) hf)))
            (set! HB 255.0) }
          { (set! hf (- (* 2.0 hf) 1.0))
            (set! HR (+ 130.0 (* 125.0 hf)))
            (set! HG (+ 140.0 (* (- 0.0 45.0) hf)))
            (set! HB (+ 255.0 (* (- 0.0 40.0) hf))) })
      (set! gb (* FA (+ 0.35 (* 0.85 (Math.abs (Math.sin (+ (* b 0.9) (* t 0.45))))))))
      (set! bb (* KBIAS (Math.sin (+ (* b 1.7) (* t 0.23)))))
      (set! xp (get_item PX i))
      (set! yp (get_item PY i))
      (set! xr xp)
      (set! n 1)
      (while (< n NN) {
        (set! i (+ i 1))
        (set! x (get_item PX i))
        (set! y (get_item PY i))
        (set! ox (get_item OX i))
        (set! oy (get_item OY i))
        (set! ax (+ (* (+ (Math.sin (+ (* y KF_YS) (* t 1.10)))
                          (+ (Math.cos (+ (* x KF_XS) (- (* t 0.80) (* b 0.42))))
                             (* 0.85 (Math.sin (+ (* y KF_YH) (- (* b 0.29) (* t 1.70)))))))
                        gb)
                     bb))
        (set! ay (- (* (Math.cos (+ (* x KF_XB) (+ (* t 0.95) (* b 0.31)))) (* FA 0.6)) FB))
        (if (== KIACT 1)
            {
              (if (== pa 1)
                  {
                    (set! ddx (- x px0))
                    (set! ddy (- y py0))
                    (set! rr2 (+ (* ddx ddx) (* ddy ddy)))
                    (if (and (> rr2 plo) (< rr2 phi))
                        {
                          (set! srr (Math.sqrt rr2))
                          (set! f (* (- 1.0 (* (Math.abs (- srr pr)) PWI)) KPACC))
                          (set! irr (/ 1.0 (+ srr 0.001)))
                          (set! ax (+ ax (* (* ddx irr) f)))
                          (set! ay (+ ay (* (* ddy irr) f)))
                          (set! ay (- ay (* f 0.25)))
                        }
                        #f)
                  }
                  #f)
            }
            #f)
        (set! ax (- ax (* (- x xr) KR)))
        (set! nx (+ (+ x (* (- x ox) dmp)) (* ax dt2)))
        (set! ny (+ (+ y (* (- y oy) dmp)) (* ay dt2)))
        (if ft
            {
              (set! ddx (- x fx))
              (set! ddy (- y fy))
              (set! f (- 1.0 (* (+ (* ddx ddx) (* ddy ddy)) KFR2I)))
              (if (> f 0.0)
                  {
                    (set! nx (+ nx (* (* fvx f) DTX)))
                    (set! ny (+ ny (* (* fvy f) DTY)))
                    (set! nx (+ nx (* (* ddx f) DPK)))
                    (set! nx (- nx (* (* ddy f) DSW)))
                    (set! ny (+ ny (* (* ddx f) DSW)))
                    (set! ny (- ny (* f DUP)))
                    (set! ncnt (+ ncnt 1))
                  }
                  #f)
            }
            #f)
        (if (> ny (+ yp (* 0.05 KL0))) (set! ny (+ yp (* 0.05 KL0))) #f)
        (if (> ny FLOOR_CLAMP) (set! ny FLOOR_CLAMP) #f)
        (set! dx (- nx xp))
        (set! dy (- ny yp))
        (set! d (+ (Math.sqrt (+ (* dx dx) (* dy dy))) 0.0001))
        (set! fr (/ (- d KL0) d))
        (set! nx (- nx (* dx fr)))
        (set! ny (- ny (* dy fr)))
        (set_item! PX i nx)
        (set_item! PY i ny)
        (set_item! OX i (- x (* dx fr)))
        (set_item! OY i (- y (* dy fr)))
        (set! kk (+ (+ 0.58 (* 0.42 (* n INVN))) (* 3.0 (Math.abs fr))))
        (if (> kk 1.0) (set! kk 1.0) #f)
        (set! iv (/ 1.0 (+ d 0.0001)))
        (set! ex (* dx iv))
        (set! ey (* dy iv))
        (set! sex (* ex 0.6))
        (set! sey (* ey 0.6))
        (segm (- xp sex) (- yp sey) (+ nx sex) (+ ny sey) 1.0 kk)
        (segm (- (+ xp 0.5) sex) (- yp sey) (+ (+ nx 0.5) sex) (+ ny sey) 1.0 kk)
        (if (== n (- NN 1))
            { (set! tvx (- nx x)) (set! tvy (- ny y))
              (set! tv (+ tv (Math.sqrt (+ (* tvx tvx) (* tvy tvy))))) }
            #f)
        (set! xp nx)
        (set! yp ny)
        (set! n (+ n 1))
      })
      (set! b (+ b 1))
    })
    (Gfx.fill_rect 0.0 (- VH FLOOR_H) SW FLOOR_H 14.0 30.0 38.0)))

(define bg
  (lambda (t)
    (Gfx.clear)))

;; ---- 草地模式每拍 ----
(define draw_fur
  (lambda (t dt)
    (define i 0)
    (define r 0)
    (define c 0)
    (define n 0)
    (define ni 0)
    (define x 0.0)
    (define y 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (define ndx 0.0)
    (define ndy 0.0)
    (define xm 0.0)
    (define ym 0.0)
    (define b 0.0)
    (define bv 0.0)
    (define bt 0.0)
    (define dth 0.0)
    (define cc 0.0)
    (define ss 0.0)
    (define th 0.0)
    (define invn 0.0)
    (define kk 0.0)
    (define ks 0.0)
    (define ph 0.0)
    (define lean 0.0)
    (define rg 0.0)
    (define rx 0.0)
    (define ry 0.0)
    (define ddx 0.0)
    (define ddy 0.0)
    (define f 0.0)
    (define sgn 0.0)
    (define tt 0.0)
    (define hf 0.0)
    (define sumb 0.0)
    (define sumv 0.0)
    (define cnt 0.0)
    (define nseg 0)
    (define hit 0)
    (set! sumb 0.0)
    (set! sumv 0.0)
    (set! cnt 0.0)
    (set! nseg 0)
    (set! hit 0)
    (set! r 0)
    (set! i -1)
    (while (< r NROW) {
      (set! ry (get_item RY (* r NCOL)))
      (set! c 0)
      (while (< c NCOL) {
      (set! i (+ i 1))
      (set! rx (get_item RX i))
      (set! ni (get_item RN i))
      (set! ph (get_item RP i))
      (set! b (get_item RB i))
      (set! bv (get_item RV i))
      (set! bt (* BMAX (Math.sin (+ (* rx FFX) (+ (* ry FFY) (+ (* t 0.9) ph))))))
      (set! bt (+ bt (* (* 0.45 BMAX) (Math.cos (+ (* ry FFY2) (+ (- 0.0 (* t 1.35)) (* ph 2.0)))))))
      (if FT
          {
            (set! ddx (- rx FX))
            (set! ddy (- ry FY))
            (set! f (- 1.0 (* (+ (* ddx ddx) (* ddy ddy)) FR2I)))
            (if (> f 0.0)
                {
                  (if (< ddx 0.0) (set! sgn (- 0.0 1.0)) (set! sgn 1.0))
                  (set! bt (- bt (* sgn (* f FKICK))))
                  (set! bt (+ bt (* f FLIFT)))
                  (set! hit (+ hit 1))
                }
                #f)
          }
          #f)
      (if (== PA 1)
          {
            (set! ddx (- rx PX0))
            (set! ddy (- ry PY0))
            (set! rg (+ (* ddx ddx) (* ddy ddy)))
            (if (and (> rg PLO) (< rg PHI))
                {
                  (if (< ddx 0.0) (set! sgn (- 0.0 1.0)) (set! sgn 1.0))
                  (set! bt (- bt (* sgn PKICK)))
                }
                #f)
          }
          #f)
      (set! bv (+ bv (* (- (* K1 (- bt b)) (* K2 bv)) dt)))
      (set! b (+ b (* bv dt)))
      (set! invn (/ 1.0 ni))
      (set! lean (+ ph (* 0.45 b)))
      (set! th lean)
      (set! dx (Math.sin lean))
      (set! dy (- 0.0 (Math.cos lean)))
      (set! x rx)
      (set! y ry)
      (set! tt (+ (/ rx SW) (* 0.012 (- (mod i 5.0) 2.0))))
      (if (< tt 0.5)
          { (set! HR (+ 60.0 (* 120.0 tt)))
            (set! HG (+ 235.0 (* (- 0.0 190.0) tt)))
            (set! HB 255.0) }
          { (set! hf (- (* 2.0 tt) 1.0))
            (set! HR (+ 130.0 (* 125.0 hf)))
            (set! HG (+ 140.0 (* (- 0.0 45.0) hf)))
            (set! HB (+ 255.0 (* (- 0.0 40.0) hf))) })
      (set! kk 0.30)
      (set! ks (* 0.78 invn))
      (set! n 0)
      (while (< n ni) {
        (set! th (+ th (* (+ b DROOP)
                           (* (* (+ 0.4 (* 1.2 (* n invn)))
                                 (+ 0.55 (* 0.9 (* n invn))))
                              invn))))
        (set! dx (Math.sin th))
        (set! dy (- 0.0 (Math.cos th)))
        (set! xm (+ x (* dx L0)))
        (set! ym (- y (* dy L0)))
        (set! kk (+ kk ks))
        (Gfx.draw_line_aa_mode (- x (* dx 0.6)) (- y (* dy 0.6))
              (+ xm (* dx 0.6)) (- ym (* dy 0.6)) 1.0
              (* HR kk) (* HG kk) (* HB kk) 1)
        (set! x xm)
        (set! y ym)
        (set! n (+ n 1))
      })
      (set_item! RB i b)
      (set_item! RV i bv)
      (set! sumb (+ sumb (Math.abs b)))
      (set! sumv (+ sumv (Math.abs bv)))
      (set! cnt (+ cnt 1.0))
      (set! nseg (+ nseg ni))
      (set! c (+ c 1))
      })
      (set! r (+ r 1))
    })
    (set! NODES nseg)
    (set! BEND (/ sumb cnt))
    (set! SWAY (/ sumv cnt))
    (if (> hit HITMAX) (set! HITMAX hit) #f)
    (set! HIT hit)
    #f))

;; 两种模式共用的交互反馈：激波光环 + 手指柔光
(define overlay
  (lambda ()
    (define kk 0.0)
    (if (== PA 1)
        {
          (set! kk (* 0.9 (- 1.0 (/ PR PRMAX))))
          (ring PX0 PY0 PR kk)
          (ring PX0 PY0 (* PR 0.88) (* 0.45 kk))
        }
        #f)
    (if FT
        (Gfx.fill_glow_aa_add FX FY GLOW_R 110.0 210.0 255.0 0.22)
        #f)))

;; 水草功能整拍：清屏 → 当前模式的草/发 → 共享反馈
(define draw_kelp
  (lambda (t dt)
    (bg t)
    (if (== MODE 0)
        (draw_fur t dt)
        (step_kelp t dt FT FX FY FVX FVY PA PX0 PY0 PR))
    (overlay)))

;; 切模式：两套模型的内部状态都常驻，切换只改一个开关（下一拍就换过来）
(define toggle_mode
  (lambda ()
    (if (== MODE 0) (set! MODE 1) (set! MODE 0))
    (if (== MODE 0) (set! MNAME "草地") (set! MNAME "水草"))
    (BTN.set_label MB (if (== MODE 0) "水草" "草地"))
    (BTN.reset MB)
    (display "[verlet] kelp_mode=") (display MNAME) (newline)))

;; 一个会淡出的光环（24 段 AA 加色线）
(define ring
  (lambda (cx cy r kk)
    (define k 0)
    (define a 0.0)
    (define a2 0.0)
    (hsv 0.52 0.35 1.0)
    (set! k 0)
    (while (< k 24) {
      (set! a (* k 0.26179939))
      (set! a2 (+ a 0.26179939))
      (seg (+ cx (* r (Math.cos a))) (+ cy (* r (Math.sin a)))
           (+ cx (* r (Math.cos a2))) (+ cy (* r (Math.sin a2))) RING_W kk)
      (set! k (+ k 1))
    })))

;; ---- 手指 / 激波状态推进（仅在功能 3 激活时调用）---------------------------
(define interact
  (lambda (t dt)
    (define idt 0.0)
    (if (== UIGUARD 1)
        {
          (set! FT #f)
          (set! FPV #f)
        }
        {
          (if (Touch.take_press)
              { (set! PA 1) (set! PX0 (Touch.x)) (set! PY0 (Touch.y)) (set! PR 0.0) }
              #f)
          (set! FT (Touch.is_pressed))
          (if FT
              {
                (set! FX (Touch.x))
                (set! FY (Touch.y))
                (if FPV
                    {
                      (set! idt (/ 1.0 (+ dt 0.0001)))
                      (set! FVX (* (- FX PFX) idt))
                      (set! FVY (* (- FY PFY) idt))
                      (if (> FVX FVMAX) (set! FVX FVMAX) #f)
                      (if (< FVX (- 0.0 FVMAX)) (set! FVX (- 0.0 FVMAX)) #f)
                      (if (> FVY FVMAX) (set! FVY FVMAX) #f)
                      (if (< FVY (- 0.0 FVMAX)) (set! FVY (- 0.0 FVMAX)) #f)
                    }
                    { (set! FVX 0.0) (set! FVY 0.0) })
                (set! PFX FX)
                (set! PFY FY)
                (set! STIR (+ STIR 1))
              }
              #f)
          (set! FPV FT)
        })
    (if (== PA 1)
        {
          (set! PR (+ PR (* PSPD dt)))
          (set! PLO (- PR PW))
          (set! PLO (* PLO PLO))
          (set! PHI (+ PR PW))
          (set! PHI (* PHI PHI))
          (if (> PR PRMAX) (set! PA 0) #f)
        }
        #f)))

(define layout_calc
  (lambda ()
    {
      (define ok 1)
      (define mh 0.0)
      (define mw 0.0)
      (define lmax 0.0)
      (define hintw 0.0)
      (set! KS (/ (+ 0.0 PM) 12.0))
      (set! K (min2 (max2 SC KS) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (metrics)

      ;; 顶栏 / 底栏：高 = round(1.6 × 中号行高)，下限容下墨高与「退出」按钮
      (set! BAR_H (max2 (rnd (* 1.6 LH))
                         (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h))))
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- SH BOT_H))
      (if (< BOT_Y 1) (set! BOT_Y 1) #f)
      (set! VH BOT_Y)
      (set! VHF (+ VH 0.0))
      (set! EXL (rnd (EX.bx)))

      ;; 顶栏：标题 + 右侧统计（Verlet 场景）；水草功能用模式按钮 + 交互提示
      (set! HUD_X (u 4))
      (set! HUD_TY (vcen 0 TOP_H))
      (set! HUD_RIGHT (max2 HUD_X (- EXL (u 4))))
      (set! HUD_MAXW (max2 1 (- HUD_RIGHT HUD_X)))
      (set! HUD_ST_MAXW HUD_MAXW)
      (set! HUD_TW (max2 1 (rnd (tw HUD_TITLE))))
      (set! HUD_STW (max2 1 (rnd (tw HUD_STAT_SAMPLE))))
      (set! HUD_ST_X (max2 HUD_X (- HUD_RIGHT HUD_STW)))

      (set! MB_X (u 6))
      (set! MB_H (max2 1 (min2 BAR_H (max2 (u 16) LH))))
      (set! lmax (max2 (tw "水草") (tw "草地")))
      (set! MB_W (max2 1 (max2 (u 56) (+ (rnd lmax) (* 2 (u 4))))))
      (set! MB_Y (+ 0 (Math.floor (/ (- TOP_H MB_H) 2.0))))
      (set! HINT_X (+ (+ MB_X MB_W) (u 6)))
      (set! HINT_MAXW (max2 1 (- (- EXL (u 4)) HINT_X)))
      (set! HINT_S (clip_px "拖动搅水 · 点按激波" HINT_MAXW))
      (set! HINT_TW (rnd (tw HINT_S)))
      (set! HINT_TY (vcen 0 TOP_H))
      (set! hintw (rnd (tw "拖动搅水 · 点按激波")))

      ;; 底栏：4 个等分功能按钮
      (set! TB_X (u 4))
      (set! TB_GAP (max2 1 (u 3)))
      (set! TB_H (max2 1 (min2 BOT_H (max2 (u 16) LH))))
      (set! TB_Y (+ BOT_Y (Math.floor (/ (- BOT_H TB_H) 2.0))))
      (set! TB_W (max2 1 (Math.floor (/ (- (- (+ 0.0 SW) (* 2.0 TB_X))
                                        (* 3.0 TB_GAP)) 4.0))))

      ;; Verlet 场景边界与几何（内容区 = [TOP_H, VH]）
      (set! CLX0 (u 2))
      (set! CLX1 (- SW (u 2)))
      (set! CLY0 (+ TOP_H (u 2)))
      (set! CLY1 (- VH (u 2)))
      (set! GSC (min2 SC (/ (+ 0.0 (- VH TOP_H)) 214.0)))
      (if (< GSC 0.05) (set! GSC 0.05) #f)
      (set! L1 (* 66.0 GSC))
      (set! L2 (* 54.0 GSC))
      (set! PG (* 9.81 GSC))
      (set! PIVX (* 0.5 (+ 0.0 SW)))
      (set! PIVY (* 0.5 (+ (+ 0.0 TOP_H) (+ 0.0 VH))))
      (set! LOFF (max2 1.0 (rnd (* 1.0 K))))
      (set! R_PIV (max2 1.0 (rnd (* 3.0 GSC))))
      (set! R_MID (max2 1.0 (rnd (* 5.0 GSC))))
      (set! R_END (max2 1.0 (rnd (* 6.0 GSC))))
      (set! R_PIN (max2 1.0 (rnd (* 3.0 GSC))))

      (set! ROPE_X1 (* (+ 0.0 SW) (/ 92.0 320.0)))
      (set! ROPE_X2 (* (+ 0.0 SW) (/ 232.0 320.0)))
      (set! ROPE_Y1 (+ TOP_H (* 4.0 SY)))
      (set! ROPE_Y2 (+ TOP_H (* 10.0 SY)))
      (set! ROPE_SEG (/ (+ 0.0 (- VH TOP_H)) 32.0))
      (if (< ROPE_SEG 0.5) (set! ROPE_SEG 0.5) #f)
      (set! ROPE_AMP (* 17.0 (/ ROPE_SEG 7.0)))

      (set! SPX (* 14.0 SC))
      (set! Y0 (+ TOP_H (* 8.0 SY)))
      (set! mh (/ (- (- (+ 0.0 VH) Y0) (u 4)) 12.0))
      (if (> SPX mh) (set! SPX (max2 1.0 mh)) #f)
      (set! mw (/ (- (+ 0.0 SW) (* 2.0 (u 8))) 19.0))
      (if (> SPX mw) (set! SPX (max2 1.0 mw)) #f)
      (set! X0 (* 0.5 (- (+ 0.0 SW) (* SPX (- CW2 1)))))

      ;; 发光水草几何（草地 + 水草两套模型；都在内容区内）
      (set! L0 (* 4.5 SC))
      (set! FR (* 64.0 SC))
      (if (< FR 1.0) (set! FR 1.0) #f)
      (set! FR2I (/ 1.0 (* FR FR)))
      (set! PW (* 22.0 SC))
      (if (< PW 1.0) (set! PW 1.0) #f)
      (set! PWI (/ 1.0 PW))
      (set! PRMAX (* 240.0 SC))
      (set! PSPD (* 250.0 SC))
      (set! FVMAX (* 700.0 SC))
      (set! RING_W (max2 1.0 (* 2.0 SC)))
      (set! GLOW_R (* 26.0 SC))
      (set! FUR_MX (u 4))
      (set! FUR_MY (u 8))
      (set! FUR_JY (* 5.0 SC))
      (set! FFX (/ 0.017 (max2 0.01 SX)))
      (set! FFY (/ 0.011 (max2 0.01 SY)))
      (set! FFY2 (/ 0.023 (max2 0.01 SY)))

      (set! KL0 (* 9.0 SC))
      (set! KELP_MX (u 10))
      (set! KELP_MY (u 4))
      (set! FLOOR_H (u 4))
      (set! FLOOR_CLAMP (- (+ 0.0 VH) (* 3.0 SC)))
      (set! FA (* 150.0 SC))
      (set! FB (* 360.0 SC))
      (set! KFR (* 56.0 SC))
      (if (< KFR 1.0) (set! KFR 1.0) #f)
      (set! KFR2I (/ 1.0 (* KFR KFR)))
      (set! DUP (* 0.22 SC))
      (set! KPACC (* 1800.0 SC))
      (set! KBIAS (* 34.0 SC))
      (set! KF_YS (/ 0.021 (max2 0.01 SY)))
      (set! KF_XS (/ 0.013 (max2 0.01 SX)))
      (set! KF_YH (/ 0.058 (max2 0.01 SY)))
      (set! KF_XB (/ 0.017 (max2 0.01 SX)))

      ;; 放得下吗？放不下就逐 px 收小有效字号（下限 8）
      (if (> (* 2 BAR_H) (* SH 0.70)) (set! ok 0) #f)
      (if (> (+ HUD_TW (+ HUD_STW (u 4))) HUD_MAXW) (set! ok 0) #f)
      (if (> (+ (+ MB_X MB_W) (+ (u 6) hintw)) EXL) (set! ok 0) #f)
      (if (> (+ MB_X MB_W) (- EXL (u 4))) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) SW) (set! ok 0) #f)
      (if (> (* 4 TB_W) SW) (set! ok 0) #f)
      (if (> TB_H BOT_H) (set! ok 0) #f)
      (if (> BAR_H SH) (set! ok 0) #f)
      ok
    }))

(define diag_layout
  (lambda () {
    (display "[verlet] layout screen=") (display SW) (display "x") (display SH)
    (display " sx=") (display (Math.to_fixed SX 3))
    (display " sy=") (display (Math.to_fixed SY 3))
    (display " sc=") (display (Math.to_fixed SC 3))
    (display " ks=") (display (Math.to_fixed KS 3))
    (display " k=") (display (Math.to_fixed K 3))
    (display " gsc=") (display (Math.to_fixed GSC 3))
    (display " pmw=") (display PMW) (display " pm=") (display PM)
    (display " lh=") (display LH) (display " ih=") (display IH)
    (display " bar=") (display BAR_H)
    (display " top=") (display TOP_H) (display " bot=") (display BOT_H)
    (display " boty=") (display BOT_Y)
    (display " ex=") (display (rnd (EX.bx))) (display ",")
    (display (rnd EX.btn_y)) (display ",")
    (display (rnd EX.btn_w)) (display ",") (display (rnd EX.btn_h))
    (display " hud=") (display HUD_X) (display ",") (display HUD_TY)
    (display ",") (display HUD_TW) (display ",") (display HUD_MAXW)
    (display ",") (display HUD_ST_X) (display ",") (display HUD_STW)
    (display ",") (display HUD_ST_MAXW)
    (display " geo=") (display (Math.to_fixed L1 2)) (display ",")
    (display (Math.to_fixed L2 2)) (display ",")
    (display (Math.to_fixed PIVX 2)) (display ",")
    (display (Math.to_fixed PIVY 2)) (display ",")
    (display (Math.to_fixed LOFF 2)) (display ",")
    (display R_PIV) (display ",") (display R_MID) (display ",")
    (display R_END) (display ",") (display R_PIN)
    (display " rope=") (display (Math.to_fixed ROPE_X1 2)) (display ",")
    (display (Math.to_fixed ROPE_X2 2)) (display ",")
    (display (Math.to_fixed ROPE_Y1 2)) (display ",")
    (display (Math.to_fixed ROPE_Y2 2)) (display ",")
    (display (Math.to_fixed ROPE_SEG 3)) (display ",")
    (display (Math.to_fixed ROPE_AMP 3))
    (display " cloth=") (display (Math.to_fixed SPX 3)) (display ",")
    (display (Math.to_fixed X0 2)) (display ",") (display (Math.to_fixed Y0 2))
    (display ",") (display (Math.to_fixed CLX0 2)) (display ",")
    (display (Math.to_fixed CLX1 2)) (display ",") (display (Math.to_fixed CLY0 2))
    (display ",") (display (Math.to_fixed CLY1 2))
    (display " mb=") (display MB_X) (display ",") (display MB_Y)
    (display ",") (display MB_W) (display ",") (display MB_H)
    (display " tb=") (display TB_X) (display ",") (display TB_Y)
    (display ",") (display TB_W) (display ",") (display TB_H)
    (display ",") (display TB_GAP)
    (display " hint=") (display HINT_X) (display ",") (display HINT_TY)
    (display ",") (display HINT_TW) (display ",") (display HINT_MAXW)
    (newline)
    #t
  }))

(define layout_init
  (lambda ()
    {
      (define done 0)
      (set! SW (max2 1 (rnd (Gfx.width))))
      (set! SH (max2 1 (rnd (Gfx.height))))
      (set! SX (/ (+ 0.0 SW) DW))
      (set! SY (/ (+ 0.0 SH) DH))
      (set! SC (max2 0.01 (min2 SX SY)))
      (set! PMW (clampv (rnd (Gfx.font_role_px 1)) 8 48))
      (set! PM PMW)
      ;; 先让 exit.scm 按当前字号重算按钮几何（拿 btn_h 作为栏高下限）
      (EX.set_bar_h 0)
      (while (== done 0)
        {
          (set! done (layout_calc))
          (if (== done 1)
              #f
              (if (> PM 8)
                  (set! PM (- PM 1))
                  (set! done 1)))
        })
      (EX.set_bar_h BAR_H)
      (update_controls)
      (diag_layout)
      #t
    }))

;; ---- HUD -------------------------------------------------------------------

(define ds "")
(define cat3 (lambda (a b c) (String.concat a (String.concat b c))))

(define draw_hud
  (lambda ()
    (define title "")
    (define stat "")
    (define stw 0)
    (define tmax 0)
    (set! ds (cat3 (String.atom_to_string frame_ms) "ms  质点 "
                   (String.atom_to_string (length px))))
    (set! stat (if (> (tw ds) HUD_ST_MAXW) (clip_px ds HUD_ST_MAXW) ds))
    (set! stw (rnd (tw stat)))
    (set! HUD_ST_X (max2 HUD_X (- HUD_RIGHT stw)))
    (set! tmax (- HUD_ST_X (+ HUD_X (u 4))))
    (if (< tmax 1) (set! tmax 1) #f)
    (set! title (if (> (tw sname) tmax) (clip_px sname tmax) sname))
    (Gfx.draw_text_px PM title HUD_X HUD_TY 200 214 236)
    (Gfx.draw_text_px PM stat HUD_ST_X HUD_TY 110 130 160)))

;; 顶栏：深底 + 当前功能的标题/统计（水草功能画模式按钮 + 交互提示）
(define draw_top_bar
  (lambda ()
    (Gfx.fill_rect 0 0 SW TOP_H 10 12 20)
    (if (< FEATURE 3)
        (draw_hud)
        {
          (BTN.draw_state MB (BTN.armed MB))
          (Gfx.draw_text_px PM HINT_S HINT_X HINT_TY 84 150 170)
        })))

;; 底栏：4 个功能按钮（当前功能高亮；按下其它按钮即时高亮）
(define draw_bottom_bar
  (lambda ()
    {
      (Gfx.fill_rect 0 BOT_Y SW BOT_H 10 12 20)
      (Gfx.fill_rect 0 BOT_Y SW (max2 1 (u 1)) 42 48 62)
      (BTN.draw_state FB0 (if (== FEATURE 0) #t (BTN.armed FB0)))
      (BTN.draw_state FB1 (if (== FEATURE 1) #t (BTN.armed FB1)))
      (BTN.draw_state FB2 (if (== FEATURE 2) #t (BTN.armed FB2)))
      (BTN.draw_state FB3 (if (== FEATURE 3) #t (BTN.armed FB3)))
      #t
    }))

;; 版面变化时同步按钮几何/字体/配色（启动与恢复时由 layout_init 调用）
(define update_controls
  (lambda ()
    {
      (BTN.set_font MB (+ 512 PM))
      (BTN.set_radius MB (u 6))
      (BTN.set_rect MB MB_X MB_Y MB_W MB_H)
      (BTN.set_label MB (if (== MODE 0) "水草" "草地"))
      (BTN.reset MB)

      (BTN.set_font FB0 (+ 512 PM))
      (BTN.set_text_color FB0 230 236 246)
      (BTN.set_bg FB0 34 46 62)
      (BTN.set_active_bg FB0 96 152 216)
      (BTN.set_border FB0 80 90 112)
      (BTN.set_radius FB0 (u 5))
      (BTN.set_rect FB0 TB_X TB_Y TB_W TB_H)
      (BTN.reset FB0)

      (BTN.set_font FB1 (+ 512 PM))
      (BTN.set_text_color FB1 230 236 246)
      (BTN.set_bg FB1 34 46 62)
      (BTN.set_active_bg FB1 96 152 216)
      (BTN.set_border FB1 80 90 112)
      (BTN.set_radius FB1 (u 5))
      (BTN.set_rect FB1 (+ TB_X (+ TB_W TB_GAP)) TB_Y TB_W TB_H)
      (BTN.reset FB1)

      (BTN.set_font FB2 (+ 512 PM))
      (BTN.set_text_color FB2 230 236 246)
      (BTN.set_bg FB2 34 46 62)
      (BTN.set_active_bg FB2 96 152 216)
      (BTN.set_border FB2 80 90 112)
      (BTN.set_radius FB2 (u 5))
      (BTN.set_rect FB2 (+ TB_X (* 2 (+ TB_W TB_GAP))) TB_Y TB_W TB_H)
      (BTN.reset FB2)

      (BTN.set_font FB3 (+ 512 PM))
      (BTN.set_text_color FB3 230 236 246)
      (BTN.set_bg FB3 34 46 62)
      (BTN.set_active_bg FB3 96 152 216)
      (BTN.set_border FB3 80 90 112)
      (BTN.set_radius FB3 (u 5))
      (BTN.set_rect FB3 (+ TB_X (* 3 (+ TB_W TB_GAP))) TB_Y TB_W TB_H)
      (BTN.reset FB3)
      #t
    }))

;; ---- 输入：顶/底栏手势门控与功能按钮 --------------------------------------
;; 从顶栏/底栏开始的触摸属于 UI（按钮/退出），不传给水草交互；按下沿在此吞掉，
;; 避免松手后残留的按下边沿在下一拍被水草当成激波。
(define ui_gate
  (lambda ()
    (define down 0)
    (set! down (Touch.is_pressed))
    (if down
        (if (== UIPREV 0)
            {
              (if (or (< (Touch.y) TOP_H) (>= (Touch.y) BOT_Y))
                  { (set! UIGUARD 1) (Touch.take_press) }
                  (set! UIGUARD 0))
            }
            #f)
        {
          (if (== UIPREV 1)
              {
                (if (== UIGUARD 1) (Touch.take_release) #f)
                (set! UIGUARD 0)
              }
              #f)
        })
    (set! UIPREV (if down 1 0))))

(define handle_tabs
  (lambda ()
    (if (BTN.track FB0) (switch_feature 0) #f)
    (if (BTN.track FB1) (switch_feature 1) #f)
    (if (BTN.track FB2) (switch_feature 2) #f)
    (if (BTN.track FB3) (switch_feature 3) #f)
    (if (== FEATURE 3)
        (if (BTN.track MB) (toggle_mode) #f)
        #f)))

(define feature_name_of
  (lambda (i)
    (if (== i 0) "pendulum"
        (if (== i 1) "rope"
            (if (== i 2) "cloth" "kelp")))))

(define switch_feature
  (lambda (i)
    (define done 0)
    (if (== i FEATURE)
        (set! done 1)
        (if (or (< i 0) (>= i feature_count))
            (set! done 1)
            {
              (set! FEATURE i)
              (set! FT #f)
              (set! FPV #f)
              (set! UIGUARD 0)
              (BTN.reset MB)
              (if (< i 3)
                  {
                    (set! scene i)
                    (load_scene i)
                    (App.set_timeslice 312500)
                  }
                  {
                    (set! FRAMES 0)
                    (set! ACC 0.0)
                    (set! HITMAX 0)
                    (App.set_timeslice 900000)
                  })
              (set! last_ms (System.timestamp))
              (set! acc_ms 0)
              (set! frame_ms 0)
              (display "[verlet] feature=") (display i)
              (display " name=") (display (feature_name_of i))
              (display " mode=")
              (if (== i 3) (display MNAME) (display sname))
              (newline)
              (set! done 1)
            }))
    done))

;; ---- 主流程 ----------------------------------------------------------------

;; 墙钟累加器：把"流逝了多少毫秒"换成"该跑几个物理步"，与宿主帧率解耦
(define acc_ms 0)
(define last_ms 0)
(define _timer 0)

;; 整帧重绘（退出确认框「留下」/恢复时用；物理推进留给下一拍）
(define redraw
  (lambda ()
    {
      (if (< FEATURE 3)
          { (draw_bg) (draw_scene) }
          { (draw_kelp T 0.0) })
      (set! frame_ms 0)
      (draw_top_bar)
      (draw_bottom_bar)
      (EX.draw_button)
      (Gfx.refresh)
      #t
    }))

(define relayout
  (lambda ()
    {
      (layout_init)
      (build_fur)
      (build_kelp)
      (if (< FEATURE 3) (load_scene FEATURE) #f)
      (set! T 0.0)
      (set! last_ms (System.timestamp))
      (set! acc_ms 0)
      (set! frame_ms 0)
      (redraw)
      #t
    }))

(define tick_fn
  (lambda ()
    (EX.check)
    (define w0 0) (define t0 0) (define dt 0) (define steps 0) (define dtk 0.0)
    (set! w0 (Diag.ms))
    (ui_gate)
    (handle_tabs)
    (set! t0 (System.timestamp))
    (set! dt (- t0 last_ms))
    (if (< dt 0) { (set! dt 0) })              ; 27 位毫秒计时器回绕的兜底
    (if (> dt RESYNC_MS) { (set! dt RESYNC_MS) })   ; 切后台/长卡顿：只认领上限那么多
    (set! last_ms t0)
    (if (< FEATURE 3)
        {
          (set! acc_ms (+ acc_ms dt))
          (set! steps 0)
          (while (and (>= acc_ms STEP_MS) (< steps STEP_MAX)) {
            (step_scene)
            (set! acc_ms (- acc_ms STEP_MS))
            (set! steps (+ steps 1)) })
          (if (>= acc_ms STEP_MS) { (set! acc_ms 0) })
          (draw_bg)
          (draw_scene)
        }
        {
          (set! dtk (/ (+ 0.0 dt) 1000.0))
          (if (> dtk 0.2) (set! dtk 0.0167) #f)
          (if (< dtk 0.0001) (set! dtk 0.0167) #f)
          (set! T (+ T dtk))
          (interact T dtk)
          (draw_kelp T dtk)
        })
    (set! frame_ms (- (System.timestamp) t0))
    (draw_top_bar)
    (draw_bottom_bar)
    (EX.draw_button)
    (Gfx.refresh)
    (if (== FEATURE 3)
        {
          (set! FRAMES (+ FRAMES 1))
          (set! ACC (+ ACC (- (Diag.ms) w0)))
          (if (>= FRAMES 60)
              {
                (display "[fx] kelp mode=") (display MNAME)
                (if (== MODE 0)
                    { (display " nodes=") (display NODES)
                      (display " bend=") (display BEND)
                      (display " sway=") (display SWAY)
                      (display " hit=") (display HITMAX) }
                    { (display " nodes=714") (display " hit=") (display HITMAX) })
                (display " stir=") (display STIR)
                (display " slice=") (display (Diag.timeslice))
                (display " ms=") (display (/ ACC 60.0))
                (newline)
                (set! FRAMES 0)
                (set! ACC 0.0)
                (set! HITMAX 0)
              }
              #f)
        }
        #f)))

;; ---- 启动 ------------------------------------------------------------------

(pop px) (pop py) (pop qx) (pop qy) (pop fg)
(pop ca) (pop cb) (pop cl) (pop anx) (pop any)
(pop trail)
(set! MB (BTN.make "水草" 6 5 56 16))
(set! FB0 (BTN.make "双摆" 4 216 75 20))
(set! FB1 (BTN.make "绳" 82 216 75 20))
(set! FB2 (BTN.make "布" 160 216 75 20))
(set! FB3 (BTN.make "发光水草" 238 216 75 20))
(EX.install_with redraw)
(EX.on_resume relayout)
(set! FEATURE 0)
(set! scene 0)
(set! last_ms (System.timestamp))
(set! acc_ms 0)
(App.set_timeslice 312500)
(relayout)
(display "[verlet] boot feature=0 name=pendulum mode=") (display sname) (newline)
;; 定时器回调包一层 lambda 注册：wasm32 上"自由变量很多的模块级闭包"直接注册会
;; 一次都不触发（见 app/doom.scm 文件头的同一记录）。
(set! _timer (System.set_interval TICK_MS (lambda () (tick_fn))))
