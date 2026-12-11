;@id=airport
;@title=机场调度
;@version=2026-12-11
;; ============================================================================
;; 机场调度（Airport）—— 灵机（Animac）Scheme App（单文件）
;;
;; 运行环境：灵机（Animac）解释器 + Nano Gfx / Math / String / System / Touch / Diag
;;           本地库；编译目标 Nano-WASM-GUI（浏览器内）。
;;
;; **任意分辨率 / 任意字号**（2026-12-11 改造，见下方「画布与自适应版面」）：
;;   版面以 320x240 + 12px 正文为设计基准，运行时按等比因子 RS = min(W/320, H/240)
;;   换算；设计坐标系里的**屏宽/屏高** SW×SH（≥320×240）决定「多出来的空间怎么用」：
;;   多出来的高度全给上方空域（跑道/滑行道/机库贴着底部，即地面带高度恒定），
;;   多出来的宽度变成更长的跑道与更疏的机库。字号取宿主「中号」档位
;;   （(Gfx.font_role_px 1)：320x240→12、480x360/480x480→18、640x480→24、960x720→36；
;;   用户可在设置里改），HUD 高度随行高撑开，其余文字位置按行高现算。
;;   HUD 右侧留出统一「退出」按钮的实测几何（(EX.btn_w) 等，320x240 上仍是 54x18）。
;;
;; 画面是一张机场俯视图：中部一条**横向跑道**（设计坐标 y≈148..170），其**左端是绿色的
;; 「着陆区」（接地区域）**——像现实里的跑道入口一样，飞机只能从这一小段接地、
;; 并且只能朝一个方向（向右）落地滑跑；跑道下方一条滑行道与四个**机库**；
;; 上方空域画着雷达同心圆参考线。下方「玩法」里的一切尺寸/距离都是**设计 px**
;; （基准分辨率 320x240 上与屏幕 px 同值，高分辨率下乘以 RS）。
;;
;; 玩法（参考 Flight Control 的手感，只做**降落**、不做起飞）：
;;   · 飞机从画面左 / 右 / 上三边的随机位置飞入，速度大致相同（27~33 px/s），
;;     航向指向空域内随机一点；
;;   · 玩家用手指**从飞机身上拖出一条航线**：按住飞机（22px 内）开始画，手指移动
;;     即采样航路点（每 7px 一点，最多 64 点），松手生效 —— 飞机随即沿折线飞行。
;;     再按住同一架飞机重画一条，即**改航**（旧的航线被替换）。
;;   · 航线终点落在**着陆区**（跑道左端那一小段）内 → 飞机先**逐渐缩小**（视觉上
;;     从空中降到地面），接地后对齐跑道中线朝右滑跑，滑到跑道右端再滑进**最近的**
;;     机库（以缩小后的形态滑行），得 100 分；
;;   · 终点不在着陆区（包括落在跑道的中/右段）→ 不认为引导成功，飞机沿最后一段的
;;     方向继续直飞（还可以再次改航）；
;;   · 画成**闭环**（首尾点相距 < 18px）即为**盘旋航线**：飞机会绕着它一圈圈转，
;;     这正是"用盘旋等方式规划航路"的工具（让一架等，另一架先落）。
;;
;; 判负：两架**空中**飞机相撞（相距 < 10px），或未受控的飞机飞出空域。
;;   结束面板显示原因与得分，点按屏幕（右上角「退出」按钮以外）重新开始。
;;
;; 难度：随存活时间缓慢加压 —— 出生间隔 6.5s → 3.0s，空中上限 2 → 6 架
;;   （前 35s 最多两架，之后每 35s 多一架；见 spawn_gap / max_air）。
;;
;; ---------------------------------------------------------------------------
;; 解释器约束（manual.md + doc/AGENTS.md 的血泪教训，逐条遵守）：
;;   · 算术/比较运算符**恒二元**（`(* a b c)` 会污染操作数栈）；
;;   · 没有一元取负（写 `(- 0 x)`）、没有 let/do/for/case/list/append/map；
;;   · `define` 只写在模块顶层或 lambda 体顶层（块内只能 `set!`）；同一 lambda 体的
;;     局部 define 保持精简（本文件最多 8 个/函数），暂存量一律走模块级 scratch；
;;   · `cond` 每个子句只接受单个表达式；`while` 循环体不是独立词法区域；
;;   · `if` 多写第 4 个参数**不报错**而是静默丢弃 —— 真分支要多条语句必须用 `{ }`；
;;   · `/`、`mod` 恒返回浮点，列表下标一律整数；
;;   · `'()` 字面量是**模块级静态单例**，空表一律 `(cdr '(0))` 现造；
;;   · Math.PI 是函数，要写 `(Math.PI)`；
;;   · **不使用嵌套列表**（把 list 穿过函数边界/桶套桶曾触发解释器布局敏感的
;;     "指令执行异常"）：飞机状态一律并行扁平数组（angrybirds 的同一套做法）；
;;   · 定时器回调用一层 lambda 注册；**只用一条 set_interval**（上游每轮事件循环对
;;     同一进程只触发一个定时器回调，多个 interval 会互相错开、拉长节拍）；
;;   · 任何运行期错误都会**终止整个 Scheme 进程**（画面定格）：所以所有除法都防 0，
;;     所有列表下标都先钳位。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Diag)

(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 宿主全局退出确认框 + 右上角「退出」按钮

;; ============================================================================
;; 画布与自适应版面
;; ----------------------------------------------------------------------------
;; 口径（与 app/album.scm、app/angrybirds.scm、app/benchmark.scm 同一套）：
;;   · 所有版面数字仍是 **320x240 设计坐标系**里的值；
;;     RS = min(W/320, H/240) 把设计 px 等比映射到逻辑像素（无偏置，原点即屏幕原点）。
;;   · 设计坐标下的屏宽/屏高 SW = W/RS ≥ 320、SH = H/RS ≥ 240：
;;       - 宽屏（SW > 320）→ 跑道更长、机库更疏（左右边距按比例走）；
;;       - 高屏（SH > 240）→ 多出来的高度全给上方空域：跑道/滑行道/机库整体下移
;;         （GY = SH − 240），地面带高度因此与基准分辨率完全一致。
;;   · 物理量与玩法阈值（速度/半径/相撞距离/采样步长）也一律是设计 px，随 RS 等比
;;     放大 —— 于是「同一套手感」在任何分辨率下都成立（基准分辨率上 RS = 1，
;;     设计与像素同值，版面与改造前逐像素同构）。
;;   · 字号**不写死**：正文取宿主「中号」档位（(Gfx.font_role_px 1)），行高/度量问
;;     宿主（(Gfx.font_info_px)），HUD 高度 = max(18×RS, 行高 + 2×RS)。
;;     文本一律走 (Gfx.draw_text_px)/(Gfx.draw_text_centered_px) 显式给字号，
;;     不依赖 (Gfx.set_font) 的宿主单例状态。
;; ============================================================================

(define W (Gfx.width))          ; 逻辑画布宽（屏幕 px）
(define H (Gfx.height))         ; 逻辑画布高（屏幕 px）
(define DW 320.0)               ; 设计基准宽
(define DH 240.0)               ; 设计基准高
(define RS 1.0)                 ; 设计 px → 屏幕 px 的等比缩放（layout_canvas）
(define SW 320.0)               ; 设计坐标下的屏宽（≥ 320）
(define SH 240.0)               ; 设计坐标下的屏高（≥ 240）
(define GY 0.0)                 ; 竖直余量 = SH − 240（全部给上方空域）
(define KX 1.0)                 ; 横向伸展因子 = SW/320（屏幕级：边距/装饰尺寸）
(define KW 1.0)                 ; 跑道伸展因子 = 跑道宽/248（跑道内的标记间距）

;; ---- 字号与 HUD（屏幕 px；layout_font 里算）----
(define FM 12)                  ; 正文字号（宿主中号档位的 px）
(define LHP 15.0)               ; 正文行高（屏幕 px）
(define LHD 15.0)               ; 正文行高（设计 px，= LHP/RS）
(define HDP 18)                 ; HUD 高（屏幕 px）
(define HUD_H 18.0)             ; HUD 高（设计 px）
(define HUD_HTY 2)              ; HUD 文本行框顶（屏幕 px，按 HUD 字号在栏内居中）
(define HX1 4) (define HX2 96) (define HX3 178)   ; HUD 三列左缘（屏幕 px）
(define HP1 92) (define HP2 82)   ; HUD 栏距（屏幕 px；大字号下改为紧凑栏距，见 hud_update）
(define HUF 12)                ; HUD 字号（屏幕 px；三栏放不下时按比例缩小，见 hud_update）
(define HFN 12)                ; 操作提示字号（屏幕 px；提示比屏宽长时按比例缩小）
(define EXR 54.0)               ; 右上角「退出」按钮 + 边距的占位（设计 px）

;; ---- 跑道几何（设计坐标；**左端是接地区域**，着陆后沿中线滑到右端再进机库）----
(define RX0 36) (define RX1 284) (define RW 248)
(define RY0 148) (define RY1 170)
(define RY_MID 159.0)
(define ROLL_X1 278.0)
;; 接地区域（touchdown zone）：跑道**左端**的一小段，只有航线的终点落在它里面才算
;; "引导到跑道下降"（对应现实里跑道入口的接地区标记）。与跑道同宽（y 上留 4px 容差）。
(define TDZ_X0 58) (define TDZ_X1 126)
(define TDZ_Y0 144) (define TDZ_Y1 174)

;; ---- 机库几何（四个，横排在跑道下方）-------------------------------------
(define HG_N 4)
(define HG_W 64) (define HG_GAP 10) (define HG_STEP 74)
(define HG_H 34)
(define HG_X0 19)
(define HG_Y 196)
(define HG_HALF 32)
(define HG_CY 208.0)

;; ---- 滑行道 / 雷达参考圆（设计坐标）----
(define TX0 10) (define TXW 300) (define TY0 174) (define TH 10)
(define RCX 160.0) (define RCY 92.0)
(define RR1 32) (define RR2 60) (define RR3 88)

;; ---- 结束面板（设计坐标；layout_overlay 按文字实测宽高现算）----
(define OVF 12) (define OHL 15.0)   ; 结束面板字号（屏幕 px）与其行高（设计 px）
(define OVP 20) (define OVPAD 6) (define OVN 0)   ; 面板行距/内边距/迭代计数（设计 px）
(define OV_X 34) (define OV_Y 77) (define OV_W 252) (define OV_H 86)
(define OV_R1 83) (define OV_R2 103) (define OV_R3 123) (define OV_R4 143)

;; ---- 节奏 ----
(define TICK_MS 33)             ; 一拍 ≈ 30fps（飞机速度 ~30px/s → 每拍位移 1px）
(define DT_MAX_MS 60)           ; 单拍最多认领的流逝时间（切后台回来不"补课"）

;; ---- 飞机与航线参数 -------------------------------------------------------
(define NP 8)                   ; 飞机槽位数（同时在空中的上限见 max_air）
(define MAXWP 64)               ; 每架飞机最多的航路点数

(define GRAB_R2 484.0)          ; 22² : 按住飞机开始画航线的宽容半径
(define COLL_D2 100.0)          ; 10² : 两架空中飞机相撞的距离平方
(define WARN_D2 784.0)          ; 28² : 近距告警（画红圈 + 连线）
(define MIN_SEG2 49.0)          ;  7² : 航路点采样步长（手指移动超过它才记一点）
(define LOOP_CLOSE2 324.0)      ; 18² : 首尾点近于此 → 判为闭环（盘旋航线）
(define MIN_WP 3)               ; 少于 3 个点的笔画不算航线（误触保护）

;; ---- 下降缩小：空中 = 1.0，落地 = GROUND_SZ；距接地点 DESCENT_D 内逐渐缩小 ----
(define GROUND_SZ 0.56)
(define DESCENT_D 78.0)
(define SZ_K 9.0)               ; 缩放跟随速度（每秒收敛比例）

(define SPD_MIN 27.0)
(define SPD_VAR 6.0)
(define ROLL_SPD 64.0)          ; 跑道上滑行速度
(define TAXI_SPD 72.0)          ; 滑行道速度

;; ============================================================================
;; 设计坐标 → 屏幕坐标 与 文字助手
;; ============================================================================

(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
(define cl0 (lambda (v) (if (< v 0) 0 v)))   ; 线段端点的非负钳位（Gfx.draw_line 吃 uint32）

;; 设计 px → 屏幕 px（浮点版给抗锯齿图元，sxi/syi 取整给整型图元）
(define sxf (lambda (x) (* x RS)))
(define syf (lambda (y) (* y RS)))
(define sxi (lambda (x) (Math.round (* x RS))))
(define syi (lambda (y) (Math.round (* y RS))))
;; 尺寸换算：下限 1（否则高 DPI 下 1 设计 px 的细节会整条消失；0 仍保持 0）
(define ssz
  (lambda (v)
    (if (<= v 0) 0 (max2 1 (Math.round (* v RS))))))
(define ssp (lambda (v) (max2 1.0 (* v RS))))

;; 直线（设计坐标入口；端点先钳到 ≥0 再换算——负值会被 draw_line 当成天文数字）
(define dln
  (lambda (x1 y1 x2 y2 r g b)
    (Gfx.draw_line (sxi (cl0 x1)) (syi (cl0 y1))
                   (sxi (cl0 x2)) (syi (cl0 y2)) r g b)))

;; 文字（设计坐标入口；(x,y) 是行框左上角 / 中心）
(define dtxt (lambda (s x y r g b) (Gfx.draw_text_px FM s (sxi x) (syi y) r g b)))
(define dtxtp (lambda (f s x y r g b) (Gfx.draw_text_px f s (sxi x) (syi y) r g b)))
(define dtxtc
  (lambda (s cx cy r g b) (Gfx.draw_text_centered_px FM s (sxi cx) (syi cy) r g b 1)))

;; ---- 飞机状态 -------------------------------------------------------------
(define ST_FLY 0)               ; 直线飞行（未受控 / 航线飞完）
(define ST_ROUTE 1)             ; 沿航路点飞行
(define ST_GROUND 2)            ; 跑道上滑行
(define ST_TAXI 3)              ; 滑向机库

;; ============================================================================
;; 扁平数组（并行列表；启动时一次建好，此后只用 set_item! 原地改写，零分配）
;; ============================================================================

(define mklist
  (lambda (n)
    (define i 0)
    (define l (cdr '(0)))
    (set! i 0)
    (while (< i n)
      {
        (push l 0)
        (set! i (+ i 1))
      })
    l))

(define p_st (mklist NP))        ;; 状态（-1 = 空槽）
(define p_x (mklist NP))
(define p_y (mklist NP))
(define p_h (mklist NP))         ;; 航向（弧度，设计坐标系：x 右、y 下）
(define p_sp (mklist NP))        ;; 速度（设计 px/s，屏幕速度 = ×RS）
(define p_rn (mklist NP))        ;; 本机航路点数
(define p_ri (mklist NP))        ;; 正在追的航路点下标
(define p_lp (mklist NP))        ;; 1 = 闭环盘旋
(define p_col (mklist NP))       ;; 涂装编号 0..3
(define p_hg (mklist NP))        ;; 目标机库号
(define p_warn (mklist NP))      ;; 1 = 本拍处于近距告警
(define p_sz (mklist NP))        ;; 当前绘制缩放（1.0 空中 → GROUND_SZ 落地）
(define p_tx (mklist NP))        ;; 地面滑行目标（跑道端 / 机库门）
(define p_ty (mklist NP))
(define r_x (mklist (* NP MAXWP)))   ;; 航路点（扁平：base = i*MAXWP）
(define r_y (mklist (* NP MAXWP)))
(define s_x (mklist MAXWP))          ;; 正在画的笔画（提交前的暂存）
(define s_y (mklist MAXWP))
(define hg_n (mklist HG_N))          ;; 各机库已接收的飞机数

;; ============================================================================
;; 模块级暂存量（scratch）—— 解释器对"局部槽位"有布局敏感的隐患，热路径上的
;; 中间量一律放模块级变量，函数体里只留少量局部 define。
;; ============================================================================

(define mx 0.0) (define my 0.0) (define mh 0.0) (define msp 0.0)
(define mst 0)
(define mtx 0.0) (define mty 0.0) (define mdx 0.0) (define mdy 0.0)
(define md 0.0) (define mstep 0.0)
(define mhgi 0) (define mk 0) (define dk 0)
(define t1x 0.0) (define t1y 0.0) (define t2x 0.0) (define t2y 0.0)
(define t3x 0.0) (define t3y 0.0)
(define ux 0.0) (define uy 0.0) (define vx 0.0) (define vy 0.0)
(define dc_r 0) (define dc_g 0) (define dc_b 0)
(define dn_r 54) (define dn_g 66) (define dn_b 78)
(define pc_r 240) (define pc_g 244) (define pc_b 250)

;; ============================================================================
;; 游戏状态
;; ============================================================================

(define mode 0)                 ; 0 = 运行中，1 = 已结束（等点按重开）
(define score 0)
(define landed 0)
(define air_n 0)
(define elapsed 0.0)
(define spawn_acc 0.0)
(define drawing -1)             ; 正在给哪架飞机画航线（-1 = 没在画）
(define sn 0)                   ; 笔画的点数
(define prev_touch 0)
(define last_ts 0)
(define over_txt "")
(define txt_over_score "")
(define txt_over_land "")
(define hint_t 14.0)            ; 开场提示的剩余显示时间（秒）
(define hint2_t 0.0)            ; 首次着陆后"可以画闭环盘旋"的提示计时
(define flash_t 0.0)            ; 跑道上"着陆"闪光的剩余时间
(define fl_x 0.0)
(define fl_y 0.0)
(define boom_t 0.0)             ; 撞机爆点的剩余动画时间
(define boom_x 0.0)
(define boom_y 0.0)

;; HUD 文本缓存（只在数值变化时重建，避免每拍制造短串垃圾）
(define txt_score "")
(define txt_land "")
(define txt_air "")
(define hg_txt (mklist HG_N))

;; 自观测
(define ft_sum 0)
(define ft_n 0)
(define ft_max 0)
(define ft_t0 0)
(define dg_n 0)
(define dg_s 0)

;; ============================================================================
;; 小工具
;; ============================================================================

(define dist2
  (lambda (ax ay bx by)
    (define ddx (- ax bx))
    (define ddy (- ay by))
    (+ (* ddx ddx) (* ddy ddy))))

;; 颜色表（飞机涂装）
(define set_plane_color
  (lambda (c)
    (if (== c 0) { (set! pc_r 240) (set! pc_g 244) (set! pc_b 250) } #f)
    (if (== c 1) { (set! pc_r 255) (set! pc_g 196) (set! pc_b 84) } #f)
    (if (== c 2) { (set! pc_r 110) (set! pc_g 220) (set! pc_b 235) } #f)
    (if (== c 3) { (set! pc_r 250) (set! pc_g 132) (set! pc_b 168) } #f)))

;; HUD 文本 + 三栏左缘 + 字号（屏幕 px）。
;;   栏距：**基准栏距**（92·RS / 82·RS，与改造前的三栏位置一致）优先；大字号下基准栏距
;;   放不进「屏宽 − 退出按钮」时退化为**紧凑栏距**（上一栏实测宽 + 24·RS），并把 HUD
;;   字号按比例缩小到放得下（不低于 8px）。只缩 HUD，正文与玩法字号不受影响。
(define hud_update
  (lambda ()
    (define w1 0)
    (define w2 0)
    (define w3 0)
    (define gap 0)
    (define avail 0)
    (define need 0)
    (define compact 0)
    {
      (set! txt_score (String.concat "得分 " (String.atom_to_string score)))
      (set! txt_land (String.concat "着陆 " (String.atom_to_string landed)))
      (set! txt_air (String.concat "空中 " (String.atom_to_string air_n)))
      (set! HX1 (Math.round (* 4.0 RS)))
      (set! gap (Math.round (* 24.0 RS)))
      (set! HUF FM)
      (set! w1 (Gfx.text_width_px HUF txt_score))
      (set! w2 (Gfx.text_width_px HUF txt_land))
      (set! w3 (Gfx.text_width_px HUF txt_air))
      ;; 可用宽 = 屏宽 − HUD 左内边距 − 右上角「退出」按钮（含两侧边距）
      (set! avail (- (- W HX1) (+ (* 1.0 EX.btn_w) (* 2.0 EX.btn_margin))))
      (if (< avail 16) (set! avail 16) #f)
      ;; 栏距：① **基准栏距**（92·RS / 82·RS，与改造前的三栏位置一致），但一栏放不下自己的
      ;; 文字时按「实测宽 + 24·RS」撑开；② 放不进可用宽时退化为**紧凑栏距**，并把 HUD
      ;; 字号按比例缩小（不低于 8px）直到放得下。只缩 HUD，正文与玩法字号不受影响。
      (set! HP1 (max2 (Math.round (* 92.0 RS)) (+ w1 gap)))
      (set! HP2 (max2 (Math.round (* 82.0 RS)) (+ w2 gap)))
      (set! need (+ (+ HP1 HP2) w3))
      (if (> need avail)
          {
            (set! compact 1)
            (set! need (+ (+ (+ w1 w2) w3) (* 2 gap)))
            (while (and (> need avail) (> HUF 8))
              {
                (set! HUF (Math.floor (* HUF (/ avail need))))
                (if (< HUF 8) (set! HUF 8) #f)
                (set! w1 (Gfx.text_width_px HUF txt_score))
                (set! w2 (Gfx.text_width_px HUF txt_land))
                (set! w3 (Gfx.text_width_px HUF txt_air))
                (set! need (+ (+ (+ w1 w2) w3) (* 2 gap)))
              })
            (set! HP1 (+ w1 gap))
            (set! HP2 (+ w2 gap))
          }
          #f)
      ;; HUD 文本行框顶：按（最终）HUD 字号的行高在栏内垂直居中
      (set! HUD_HTY (Math.round (* 0.5 (- HDP (get_item (Gfx.font_info_px HUF) 2)))))
      (if (< HUD_HTY 0) (set! HUD_HTY 0) #f)
      (set! HX2 (+ HX1 HP1))
      (set! HX3 (+ HX2 HP2))
    }))

;; ============================================================================
;; 版面计算（启动一次 + 每次从设置/后台回来重算：字号码可能变了）
;; ============================================================================

;; ① 缩放因子与设计坐标系下的屏宽/屏高
(define layout_canvas
  (lambda ()
    (define fk 0.0)
    (define fy 0.0)
    {
      (set! fk (/ (* 1.0 W) DW))
      (set! fy (/ (* 1.0 H) DH))
      (set! RS (min2 fk fy))
      (if (< RS 0.05) (set! RS 0.05) #f)      ; 退化分辨率也能画
      (set! SW (/ (* 1.0 W) RS))
      (set! SH (/ (* 1.0 H) RS))
      (set! GY (- SH DH))
      (if (< GY 0.0) (set! GY 0.0) #f)
      (set! KX (/ SW 320.0))
    }))

;; ② 字号（宿主语义中号档位）与 HUD 高度
;;    HUD 高 = max(18×RS, 行高 + 2×RS)：基准分辨率上是 18（与原版面一致），
;;    字号调大时自动抽出足够的高度给一行正文 + 上下 1×RS 的呼吸空间。
(define layout_font
  (lambda ()
    (define fi #null)
    (define hw 0)
    (define hw2 0)
    {
      (set! FM (Math.round (Gfx.font_role_px 1)))
      (set! FM (clampv FM 8 48))
      (set! fi (Gfx.font_info_px FM))
      (set! LHP 15.0)
      (if (list? fi) (set! LHP (get_item fi 2)) #f)
      (if (< LHP 1.0) (set! LHP (* 15.0 RS)) #f)
      (set! LHD (/ LHP RS))
      (set! HDP (max2 (Math.round (* 18.0 RS)) (+ LHP (Math.round (* 2.0 RS)))))
      (set! HUD_H (/ (* 1.0 HDP) RS))
      ;; 操作提示的宽度上限 = 屏宽 − 两侧各 6 设计 px（基准 308px）：超了就按比例缩小字号，
      ;; 免得大字号下提示被屏幕右缘硬生生截断（与 HUD 同一套“放不下就缩这一行”的兜底）。
      (set! HFN FM)
      (set! hw (Gfx.text_width_px HFN "拖出航线，终点落在跑道左端「着陆区」"))
      (set! hw2 (Gfx.text_width_px HFN "航线画成闭环 = 盘旋等待"))
      (if (> hw2 hw) (set! hw hw2) #f)
      (set! hw2 (- W (Math.round (* 12.0 RS))))
      (if (< hw2 16) (set! hw2 16) #f)
      (if (> hw hw2)
          {
            (set! HFN (Math.floor (* HFN (/ hw2 hw))))
            (if (< HFN 8) (set! HFN 8) #f)
          }
          #f)
    }))

;; ③ 跑道 / 接地区 / 机库 / 滑行道 / 雷达圆
(define layout_field
  (lambda ()
    (define m 0)
    {
      ;; 跑道：左右边距 = 36/320 屏宽（基准 36），因此宽屏上跑道更长
      (set! m (Math.round (* 36.0 KX)))
      (set! RX0 m)
      (set! RX1 (Math.round (- SW m)))
      (set! RW (- RX1 RX0))
      (if (< RW 40) { (set! RX0 4) (set! RX1 (- (Math.round SW) 4)) (set! RW (- RX1 RX0)) } #f)
      (set! KW (/ (* 1.0 RW) 248.0))
      ;; 竖直：地面带（跑道→机库）高度恒定，多出来的高度全给上方空域
      (set! RY0 (+ 148.0 GY))
      (set! RY1 (+ 170.0 GY))
      (set! RY_MID (+ 159.0 GY))
      (set! ROLL_X1 (- RX1 (* 6.0 KX)))
      ;; 接地区域：跑道左端起 22 + 宽 68（按跑道长等比）
      (set! TDZ_X0 (+ RX0 (Math.round (* RW 0.08871))))
      (set! TDZ_X1 (+ RX0 (Math.round (* RW 0.36290))))
      (set! TDZ_Y0 (- RY0 4.0))
      (set! TDZ_Y1 (+ RY1 4.0))
      ;; 机库：宽/高/间距都按屏宽等比（基准 64 / 34 / 74）
      (set! HG_W (Math.round (* 64.0 KX)))
      (set! HG_GAP (Math.round (* 10.0 KX)))
      (set! HG_STEP (+ HG_W HG_GAP))
      (set! HG_X0 (Math.round (* 19.0 KX)))
      (set! HG_H (Math.round (* 34.0 KX)))
      (set! HG_HALF (Math.round (* 0.5 HG_W)))
      (set! HG_Y (+ 196.0 GY))
      (set! HG_CY (+ HG_Y (Math.round (* 0.35294 HG_H))))   ; 门厅中线 12/34
      ;; 滑行道
      (set! TX0 (Math.round (* 10.0 KX)))
      (set! TXW (Math.round (- SW (* 2.0 TX0))))
      (set! TY0 (+ RY1 4.0))
      (set! TH (Math.round (* 10.0 KX)))
      ;; 雷达参考圆：圆心 = 空域竖直中点略偏下（基准 92），半径按屏宽等比
      (set! RCX (* 0.5 SW))
      (set! RCY (+ HUD_H (* 0.57 (- RY0 HUD_H))))
      (set! RR1 (Math.round (* 32.0 KX)))
      (set! RR2 (Math.round (* 60.0 KX)))
      (set! RR3 (Math.round (* 88.0 KX)))
    }))

;; ④ 结束面板：字号先取正文号，横向（放得进屏宽 − 24 设计 px）或纵向（放得进 HUD 以下的
;;    区域）任一放不下就按比例缩小（不低于 8px），再据行高算行距/内边距/面板尺寸。
(define ov_widest
  (lambda ()
    (define wm 0)
    (define w 0)
    {
      (set! wm (Gfx.text_width_px OVF "点按屏幕重新开始"))
      (set! w (Gfx.text_width_px OVF over_txt))
      (if (> w wm) (set! wm w) #f)
      (set! w (Gfx.text_width_px OVF txt_over_score))
      (if (> w wm) (set! wm w) #f)
      (set! w (Gfx.text_width_px OVF txt_over_land))
      (if (> w wm) (set! wm w) #f)
      wm }))

(define layout_overlay
  (lambda ()
    (define fl #null)
    (define hl 15.0)
    (define fit 1.0)
    (define done 0)
    {
      (set! OVF FM)
      (set! OVN 0)
      (while (and (== done 0) (< OVN 6))
        {
          (set! OVN (+ OVN 1))
          (set! fl (Gfx.font_info_px OVF))
          (set! hl 15.0)
          (if (list? fl) (set! hl (* 1.0 (get_item fl 2))) #f)
          (set! OHL (/ hl RS))
          (set! OVP (max2 6 (Math.round (* OHL 1.3333))))
          (set! OVPAD (max2 3 (Math.round (* OHL 0.42))))
          (set! OV_W (max2 (Math.round (* 252.0 KX))
                           (Math.round (+ (/ (* 1.0 (ov_widest)) RS) (* 2.0 OVPAD)))))
          (set! OV_H (Math.round (+ (+ (* 3.0 OVP) OHL) (* 2.0 OVPAD))))
          ;; 横向 / 纵向两个约束取较小者；>= 1 就算排得下
          (set! fit 1.0)
          (if (> OV_W (- SW 4.0))
              (set! fit (min2 fit (/ (- SW 4.0) (* 1.0 OV_W))))
              #f)
          (if (> OV_H (- SH HUD_H))
              (set! fit (min2 fit (/ (- SH HUD_H) (* 1.0 OV_H))))
              #f)
          (if (>= fit 0.999) (set! done 1) #f)
          (if (<= OVF 8) (set! done 1) #f)
          (if (== done 0)
              {
                (set! OVF (Math.floor (* OVF fit)))
                (if (< OVF 8) (set! OVF 8) #f)
              }
              #f)
        })
      (set! OV_X (Math.round (* 0.5 (- SW OV_W))))
      (set! OV_Y (Math.round (* 0.5 (- SH OV_H))))
      (if (< OV_X 2) (set! OV_X 2) #f)
      (if (< OV_Y HUD_H) (set! OV_Y (Math.round HUD_H)) #f)
      (set! OV_R1 (+ OV_Y OVPAD))
      (set! OV_R2 (+ OV_R1 OVP))
      (set! OV_R3 (+ OV_R2 OVP))
      (set! OV_R4 (+ OV_R3 OVP))
    }))

;; ⑤ 一次算全部版面 + 打印诊断行（e2e 脚本的判据来源，见 doc/AGENTS.md）
(define layout_init
  (lambda ()
    {
      (layout_canvas)
      (layout_font)
      (layout_field)
      ;; 右上角「退出」按钮：几何按屏宽/字号重算，并在 HUD 栏内垂直居中
      (EX.set_bar_h HUD_H)
      (set! EXR (/ (+ (* 1.0 EX.btn_w) (* 2.0 EX.btn_margin)) RS))
      (hud_update)
      (layout_overlay)
      (display "[airport] layout screen=") (display W) (display "x") (display H)
      (display " rs=") (display (Math.to_fixed RS 3))
      (display " design=") (display (Math.round SW)) (display "x") (display (Math.round SH))
      (display " font=") (display FM) (display " lh=") (display (Math.to_fixed LHP 2))
      (display " hud=") (display HDP)
      (display " rwy=") (display (Math.round RX0)) (display ",") (display (Math.round RY0))
      (display ",") (display (Math.round RX1)) (display ",") (display (Math.round RY1))
      (display " tdz=") (display (Math.round TDZ_X0)) (display ",") (display (Math.round TDZ_X1))
      (display ",") (display (Math.round TDZ_Y0)) (display ",") (display (Math.round TDZ_Y1))
      (display " hg=") (display HG_X0) (display ",") (display HG_STEP)
      (display ",") (display HG_W) (display ",") (display (Math.round HG_Y))
      (display " ex=") (display (Math.round EXR))
      (display " hudf=") (display HUF) (display " hintf=") (display HFN)
      (display " hudx=") (display HX1) (display ",") (display HX2) (display ",") (display HX3)
      (newline)
    }))

;; 从设置页改完字号 / 从后台或别的 App 回来：重排 + 重绘（由 (EX.on_resume) 调用）
(define relayout
  (lambda ()
    {
      (layout_init)
      (draw_all)
    }))

;; 终点是否落在**跑道左端的接地区域**里（只有这里才算"引导到跑道下降"）
(define in_tdz
  (lambda (x y)
    (and (>= x TDZ_X0) (<= x TDZ_X1) (and (>= y TDZ_Y0) (<= y TDZ_Y1)))))

;; 本次出生间隔（秒）：随时间缓慢加压
(define spawn_gap
  (lambda ()
    (define g (- 6.5 (* elapsed 0.045)))
    (if (< g 3.0) (set! g 3.0) #f)
    g))

;; 同时在空中的上限：2 → 6 架
(define max_air
  (lambda ()
    (define n (+ 2 (Math.floor (/ elapsed 35.0))))
    (if (> n 6) (set! n 6) #f)
    n))

;; ============================================================================
;; 开局 / 重开
;; ============================================================================

(define reset_game
  (lambda ()
    (define i 0)
    {
      (set! i 0)
      (while (< i NP)
        {
          (set_item! p_st i -1)
          (set_item! p_rn i 0)
          (set_item! p_ri i 0)
          (set_item! p_lp i 0)
          (set_item! p_warn i 0)
          (set_item! p_sz i 1.0)
          (set_item! p_hg i 0)
          (set_item! p_x i 0.0)
          (set_item! p_y i 0.0)
          (set_item! p_h i 0.0)
          (set_item! p_sp i SPD_MIN)
          (set_item! p_tx i 0.0)
          (set_item! p_ty i 0.0)
          (set! i (+ i 1))
        })
      (set! i 0)
      (while (< i HG_N)
        { (set_item! hg_n i 0) (set! i (+ i 1)) })
      (set! score 0)
      (set! landed 0)
      (set! air_n 0)
      (set! elapsed 0.0)
      (set! spawn_acc 3.4)      ; 出生间隔 6.5s → 约 3.1s 后第一架进近
      (set! drawing -1)
      (set! sn 0)
      (set! prev_touch 0)
      (set! mode 0)
      (set! over_txt "")
      (set! txt_over_score "")
      (set! txt_over_land "")
      (set! hint_t 14.0)
      (set! hint2_t 0.0)
      (set! flash_t 0.0)
      (set! boom_t 0.0)
      (hud_update)
    }))

(define game_over
  (lambda (txt)
    (if (== mode 0)
        {
          (set! mode 1)
          (set! over_txt txt)
          (set! txt_over_score (String.concat "得分 " (String.atom_to_string score)))
          (set! txt_over_land (String.concat "着陆 " (String.concat (String.atom_to_string landed) " 架")))
          (layout_overlay)        ; 面板宽高按文字实测宽高 + 行高现算
          ;; 面板几何（e2e 判据来源）：位置/尺寸/四行文字行框顶/字号，单位都是设计 px
          (display "[airport] overlay x=") (display (Math.round OV_X))
          (display " y=") (display (Math.round OV_Y))
          (display " w=") (display (Math.round OV_W))
          (display " h=") (display (Math.round OV_H))
          (display " r=") (display (Math.round OV_R1)) (display ",")
          (display (Math.round OV_R2)) (display ",")
          (display (Math.round OV_R3)) (display ",")
          (display (Math.round OV_R4))
          (display " font=") (display OVF) (display " lh=") (display (Math.to_fixed OHL 2))
          (newline)
          (display "[airport] over ") (display txt)
          (display " score=") (display score) (newline)
        }
        #f)))

;; ============================================================================
;; 出生
;; ============================================================================

;; 找一个空槽；没有就返回 -1
(define find_slot
  (lambda ()
    (define i 0)
    (define r -1)
    (set! i 0)
    (while (< i NP)
      {
        (if (== (get_item p_st i) -1)
            (if (== r -1) (set! r i) #f)
            #f)
        (set! i (+ i 1))
      })
    r))

;; 当前位置是否离已有空中飞机太近（避免一出生就撞上）
(define spawn_clear
  (lambda (x y)
    (define i 0)
    (define ok 1)
    (set! i 0)
    (while (< i NP)
      {
        (if (>= (get_item p_st i) 0)
            (if (>= (get_item p_st i) 2)
                #f
                (if (< (dist2 x y (get_item p_x i) (get_item p_y i)) 3600.0)
                    (set! ok 0)
                    #f))
            #f)
        (set! i (+ i 1))
      })
    ok))

(define spawn_plane
  (lambda ()
    (define i -1)
    (define ed 0)
    (define sx 0.0)
    (define sy 0.0)
    (define ax 0.0)
    (define ay 0.0)
    (define tries 0)
    {
      (set! i (find_slot))
      (if (< i 0)
          #f
          {
            ;; 随机选边（左 / 右 / 上，各 1/3），取 8 次直到不与其他飞机挤在一起
            (set! tries 0)
            (set! sx 0.0)
            (set! sy 0.0)
            (while (< tries 8)
              {
                (set! ed (Math.floor (* (Math.random) 3.0)))
                (if (== ed 0)
                    { (set! sx -14.0) (set! sy (+ 24.0 (* (Math.random) (- SH 70.0)))) }
                    #f)
                (if (== ed 1)
                    { (set! sx (+ SW 14.0)) (set! sy (+ 24.0 (* (Math.random) (- SH 70.0)))) }
                    #f)
                (if (== ed 2)
                    { (set! sx (+ 30.0 (* (Math.random) (- SW 60.0)))) (set! sy -14.0) }
                    #f)
                (if (== (spawn_clear sx sy) 1)
                    (set! tries 8)
                    (set! tries (+ tries 1)))
              })
            ;; 航向：指向空域内随机一点（保证朝画面里飞）
            (set! ax (+ 50.0 (* (Math.random) (- SW 100.0))))
            (set! ay (+ 40.0 (* (Math.random) 100.0)))
            (set_item! p_x i sx)
            (set_item! p_y i sy)
            (set_item! p_h i (Math.atan2 (- ay sy) (- ax sx)))
            (set_item! p_sp i (+ SPD_MIN (* (Math.random) SPD_VAR)))
            (set_item! p_st i ST_FLY)
            (set_item! p_rn i 0)
            (set_item! p_ri i 0)
            (set_item! p_lp i 0)
            (set_item! p_warn i 0)
            (set_item! p_sz i 1.0)
            (set_item! p_col i (Math.floor (* (Math.random) 4.0)))
            (display "[airport] spawn ") (display i)
            (display " at ") (display (Math.round sx))
            (display ",") (display (Math.round sy)) (newline)
          })
    }))

;; ============================================================================
;; 着陆 / 滑行
;; ============================================================================

;; 接地：p_st → 2，对齐跑道中线并向近端滑行。mx/my/mh 是本拍的"当前位姿"，
;; step_air 会把它们写回数组，所以这里只改 mx/my/mh。
(define land_plane
  (lambda (i x y)
    {
      (set! mx x)
      (set! my RY_MID)
      (set_item! p_st i ST_GROUND)
      (set_item! p_rn i 0)
      (set_item! p_ri i 0)
      (set! mst ST_GROUND)
      ;; 单向跑道：接地区在左端，落地后一律朝右滑跑
      (set! mh 0.0)
      (set_item! p_tx i ROLL_X1)
      (set_item! p_ty i RY_MID)
      (set! flash_t 0.45)
      (set! fl_x mx)
      (set! fl_y my)
      (display "[airport] touchdown ") (display i) (newline)
    }))

;; 离跑道出口（x 坐标）最近的机库 —— 飞机从哪一端滑出就进哪一端的机库，
;; 视觉上"就近入库"、滑行距离短（占用计数只用于机库上的绿灯指示）。
(define pick_hangar
  (lambda (x)
    (define k 1)
    (define best 0)
    (define d 0.0)
    (define bd 0.0)
    (set! k 1)
    (set! best 0)
    (set! bd (Math.abs (- (+ (+ HG_X0 (* 0 HG_STEP)) HG_HALF) x)))
    (while (< k HG_N)
      {
        (set! d (Math.abs (- (+ (+ HG_X0 (* k HG_STEP)) HG_HALF) x)))
        (if (< d bd)
            { (set! bd d) (set! best k) }
            #f)
        (set! k (+ k 1))
      })
    best))

;; 航线飞完：在跑道上就着陆，否则沿最后一段方向继续直飞
(define route_end
  (lambda (i)
    (if (== (in_tdz mx my) #t)
        (land_plane i mx my)
        {
          (set_item! p_st i ST_FLY)
          (set_item! p_rn i 0)
          (set_item! p_ri i 0)
          (set_item! p_lp i 0)
          (set! mst ST_FLY)
        })))

;; ============================================================================
;; 每拍推进一架飞机
;; ============================================================================

;; 沿航路点前进（mx/my/mh 为入口位姿，出口写回）
(define follow_route
  (lambda (i dt)
    (define base (* i MAXWP))
    (define rn (get_item p_rn i))
    (define ri (get_item p_ri i))
    (define step 0.0)
    (define guard 0)
    {
      (if (< ri 0) (set! ri 0) #f)
      (if (>= ri rn)
          (if (== (get_item p_lp i) 1) (set! ri 0) (route_end i))
          #f)
      (set! step (* msp dt))
      (set! guard 0)
      (while (and (== mst ST_ROUTE) (< guard 12))
        {
          (set! guard (+ guard 1))
          (set! mtx (get_item r_x (+ base ri)))
          (set! mty (get_item r_y (+ base ri)))
          (set! mdx (- mtx mx))
          (set! mdy (- mty my))
          (set! md (Math.sqrt (+ (* mdx mdx) (* mdy mdy))))
          (if (< md 0.001)
              (set! ri (+ ri 1))       ; 重合点直接跳过
              (if (<= md step)
                  {
                    (set! mx mtx)
                    (set! my mty)
                    (set! step (- step md))
                    (set! ri (+ ri 1))
                  }
                  {
                    (set! mh (Math.atan2 mdy mdx))
                    (set! mx (+ mx (* (/ mdx md) step)))
                    (set! my (+ my (* (/ mdy md) step)))
                    (set! step 0.0)
                    (set! guard 12)     ; 本拍位移用完
                  }))
          (if (== mst ST_ROUTE)
              (if (>= ri rn)
                  (if (== (get_item p_lp i) 1)
                      (set! ri 0)
                      (route_end i))
                  #f)
              #f)
        })
      (set_item! p_ri i ri)
    }))

;; 每拍的绘制缩放 p_sz：
;;   · 空中默认 1.0；
;;   · 航线**终点落在接地区**且已进入 DESCENT_D 范围时，按距离从 1.0 线性收到
;;     GROUND_SZ —— 视觉上就是"从空中逐渐下降到地面"；
;;   · 落地后（滑跑 / 滑行）固定 GROUND_SZ，即"以缩小的形态滑到机库"。
;; 用一阶跟随（SZ_K/秒）平滑，换航线或落地的一瞬间不会跳变。
(define update_size
  (lambda (i dt)
    (define st (get_item p_st i))
    (define cur (get_item p_sz i))
    (define tgt 1.0)
    (define k 0.0)
    (define base 0)
    {
      (set! tgt 1.0)
      (if (>= st ST_GROUND)
          (set! tgt GROUND_SZ)
          (if (== st ST_ROUTE)
              (if (> (get_item p_rn i) 0)
                  {
                    (set! base (* i MAXWP))
                    (set! mtx (get_item r_x (+ base (- (get_item p_rn i) 1))))
                    (set! mty (get_item r_y (+ base (- (get_item p_rn i) 1))))
                    (if (== (in_tdz mtx mty) #t)
                        {
                          (set! mdx (- mtx (get_item p_x i)))
                          (set! mdy (- mty (get_item p_y i)))
                          (set! md (Math.sqrt (+ (* mdx mdx) (* mdy mdy))))
                          (if (> md DESCENT_D) (set! md DESCENT_D) #f)
                          (set! tgt (+ GROUND_SZ (* (- 1.0 GROUND_SZ) (/ md DESCENT_D))))
                        }
                        #f)
                  }
                  #f)
              #f))
      (set! k (* SZ_K dt))
      (if (> k 1.0) (set! k 1.0) #f)
      (set_item! p_sz i (+ cur (* (- tgt cur) k)))
    }))

;; 空中（直线 / 航线）
(define step_air
  (lambda (i dt)
    {
      (set! mx (get_item p_x i))
      (set! my (get_item p_y i))
      (set! mh (get_item p_h i))
      (set! msp (get_item p_sp i))
      (set! mst (get_item p_st i))
      (if (== mst ST_ROUTE)
          (follow_route i dt)
          {
            (set! mx (+ mx (* (* msp (Math.cos mh)) dt)))
            (set! my (+ my (* (* msp (Math.sin mh)) dt)))
          })
      (set_item! p_x i mx)
      (set_item! p_y i my)
      (set_item! p_h i mh)
      (update_size i dt)
    }))

;; 地上（跑道滑行 → 机库）
(define step_ground
  (lambda (i dt)
    (define st 0)
    {
      (set! mx (get_item p_x i))
      (set! my (get_item p_y i))
      (set! mtx (get_item p_tx i))
      (set! mty (get_item p_ty i))
      (set! mdx (- mtx mx))
      (set! mdy (- mty my))
      (set! md (Math.sqrt (+ (* mdx mdx) (* mdy mdy))))
      (set! mh (Math.atan2 mdy mdx))
      (if (== (get_item p_st i) ST_GROUND)
          (set! mstep (* ROLL_SPD dt))
          (set! mstep (* TAXI_SPD dt)))
      (if (<= md mstep)
          {
            (set! mx mtx)
            (set! my mty)
            (if (== (get_item p_st i) ST_GROUND)
                {
                  ;; 到跑道端：选机库，转入滑行
                  (set! mhgi (pick_hangar mx))
                  (set_item! p_hg i mhgi)
                  (set_item! p_tx i (+ (+ HG_X0 (* mhgi HG_STEP)) HG_HALF))
                  (set_item! p_ty i HG_CY)
                  (set_item! p_st i ST_TAXI)
                }
                {
                  ;; 进机库：回收槽位 + 计分
                  (set! mhgi (get_item p_hg i))
                  (if (< mhgi 0) (set! mhgi 0) #f)
                  (if (>= mhgi HG_N) (set! mhgi (- HG_N 1)) #f)
                  (set_item! hg_n mhgi (+ (get_item hg_n mhgi) 1))
                  (set_item! p_st i -1)
                  (set_item! p_rn i 0)
                  (set! score (+ score 100))
                  (set! landed (+ landed 1))
                  (if (== landed 1) (set! hint2_t 12.0) #f)
                  (hud_update)
                  (display "[airport] parked ") (display i)
                  (display " hangar=") (display mhgi) (newline)
                })
          }
          {
            (set! mx (+ mx (* (/ mdx md) mstep)))
            (set! my (+ my (* (/ mdy md) mstep)))
          })
      (set_item! p_x i mx)
      (set_item! p_y i my)
      (set_item! p_h i mh)
      (update_size i dt)
    }))

;; 全部飞机推进一步
(define step_planes
  (lambda (dt)
    (define i 0)
    {
      (set! i 0)
      (while (< i NP)
        {
          (if (>= (get_item p_st i) 0)
              (if (>= (get_item p_st i) 2)
                  (step_ground i dt)
                  (step_air i dt))
              #f)
          (set! i (+ i 1))
        })
    }))

;; 近距告警 + 相撞 + 出界 + 空中计数
(define check_flight
  (lambda ()
    (define i 0)
    (define j 0)
    (define n 0)
    (define a 0)
    (define crash 0)
    {
      (set! i 0)
      (while (< i NP)
        { (set_item! p_warn i 0) (set! i (+ i 1)) })
      ;; 出界（只算空中）
      (set! i 0)
      (while (< i NP)
        {
          (set! a (get_item p_st i))
          (if (or (== a ST_FLY) (== a ST_ROUTE))
              {
                (set! n (+ n 1))
                (if (< (get_item p_x i) -30.0) (set! crash 1) #f)
                (if (> (get_item p_x i) (+ SW 30.0)) (set! crash 1) #f)
                (if (< (get_item p_y i) -30.0) (set! crash 1) #f)
                (if (> (get_item p_y i) (+ SH 30.0)) (set! crash 1) #f)
              }
              #f)
          (set! i (+ i 1))
        })
      (if (> crash 0) (game_over "飞机飞离空域") #f)
      ;; 两两：相撞 / 告警
      (set! i 0)
      (while (< i NP)
        {
          (set! j (+ i 1))
          (while (< j NP)
            {
              (if (and (>= (get_item p_st i) 0) (<= (get_item p_st i) ST_ROUTE))
                  (if (and (>= (get_item p_st j) 0) (<= (get_item p_st j) ST_ROUTE))
                      {
                        (set! md (dist2 (get_item p_x i) (get_item p_y i)
                                       (get_item p_x j) (get_item p_y j)))
                        (if (< md COLL_D2)
                            {
                              (set! boom_x (/ (+ (get_item p_x i) (get_item p_x j)) 2.0))
                              (set! boom_y (/ (+ (get_item p_y i) (get_item p_y j)) 2.0))
                              (set! boom_t 0.9)
                              (game_over "空中相撞")
                            }
                            (if (< md WARN_D2)
                                {
                                  (set_item! p_warn i 1)
                                  (set_item! p_warn j 1)
                                }
                                #f))
                      }
                      #f)
                  #f)
              (set! j (+ j 1))
            })
          (set! i (+ i 1))
        })
      (if (not (== n air_n))
          { (set! air_n n) (hud_update) }
          #f)
    }))

;; ============================================================================
;; 触屏：画航线
;; ============================================================================

;; 按下时：找 22px 内最近的空中飞机，成为本次笔画的目标
(define grab_plane
  (lambda (tx ty)
    (define i 0)
    (define best -1)
    (define bd 0.0)
    (define d 0.0)
    (set! i 0)
    (while (< i NP)
      {
        (if (and (>= (get_item p_st i) 0) (<= (get_item p_st i) ST_ROUTE))
            {
              (set! d (dist2 tx ty (get_item p_x i) (get_item p_y i)))
              (if (< d GRAB_R2)
                  (if (or (== best -1) (< d bd))
                      { (set! best i) (set! bd d) }
                      #f)
                  #f)
            }
            #f)
        (set! i (+ i 1))
      })
    (set! drawing best)
    (set! sn 0)
    best))

;; 笔画采样：手指移动超过 MIN_SEG 才记一点
(define stroke_add
  (lambda (tx ty)
    (define ok 0)
    (if (< sn MAXWP)
        {
          (if (== sn 0)
              (set! ok 1)
              (if (>= (dist2 tx ty (get_item s_x (- sn 1)) (get_item s_y (- sn 1))) MIN_SEG2)
                  (set! ok 1)
                  #f))
          (if (== ok 1)
              {
                (set_item! s_x sn tx)
                (set_item! s_y sn ty)
                (set! sn (+ sn 1))
              }
              #f)
        }
        #f)))

;; 提交笔画为航线
(define commit_route
  (lambda (i)
    (define base (* i MAXWP))
    (define k 0)
    (define lp 0)
    {
      ;; sn 不会超过 MAXWP，再钳一次防御
      (if (> sn MAXWP) (set! sn MAXWP) #f)
      (set! k 0)
      (while (< k sn)
        {
          (set_item! r_x (+ base k) (get_item s_x k))
          (set_item! r_y (+ base k) (get_item s_y k))
          (set! k (+ k 1))
        })
      (set! lp 0)
      (if (>= sn 6)
          (if (< (dist2 (get_item s_x 0) (get_item s_y 0)
                        (get_item s_x (- sn 1)) (get_item s_y (- sn 1))) LOOP_CLOSE2)
              (set! lp 1)
              #f)
          #f)
      (set_item! p_rn i sn)
      (set_item! p_ri i 0)
      (set_item! p_lp i lp)
      (set_item! p_st i ST_ROUTE)
      (display "[airport] route plane=") (display i)
      (display " n=") (display sn)
      (display " loop=") (display lp)
      (display " end=") (display (Math.round (get_item s_x (- sn 1))))
      (display ",") (display (Math.round (get_item s_y (- sn 1))))
      (newline)
    }))

;; 松手：点数够就提交，否作为误触丢弃
(define stroke_end
  (lambda ()
    (if (>= sn MIN_WP)
        (if (>= drawing 0) (commit_route drawing) #f)
        #f)
    (set! drawing -1)
    (set! sn 0)))

(define do_input
  (lambda ()
    (define tx 0)
    (define ty 0)
    (define pressed 0)
    {
      (set! pressed (if (Touch.is_pressed) 1 0))
      ;; 触屏坐标是**屏幕 px**，玩法判据是**设计 px**：先除 RS（保留小数，抓取半径
      ;; 也会随 RS 等比放大，所以判断距离时不需要取整）
      (set! tx (/ (Touch.x) RS))
      (set! ty (/ (Touch.y) RS))
      (if (== mode 1)
          (if (and (== pressed 1) (== prev_touch 0))
              ;; 结束态：点按重开（右上角「退出」按钮区域留给 EX）
              (if (and (< tx (- SW EXR)) (> ty HUD_H))
                  (reset_game)
                  #f)
              #f)
          {
            (if (and (== pressed 1) (== prev_touch 0))
                (if (> ty (- HUD_H 2)) (grab_plane tx ty) #f)
                #f)
            (if (>= drawing 0)
                (if (== pressed 1)
                    (stroke_add tx ty)
                    (stroke_end))
                #f)
          })
      (set! prev_touch pressed)
    }))

;; ============================================================================
;; 绘制
;; ============================================================================

;; 机库编号文本（启动时建一次）
(define init_labels
  (lambda ()
    (define k 0)
    {
      (set! k 0)
      (while (< k HG_N)
        {
          (set_item! hg_txt k (String.atom_to_string (+ k 1)))
          (set! k (+ k 1))
        })
    }))

;; 设计 px 的比例尺助手（跑道内的水平标记间距随跑道长伸缩，基准分辨率上均为原值）
(define kx (lambda (v) (Math.round (* v KX))))
(define kw (lambda (v) (Math.round (* v KW))))

(define draw_field
  (lambda ()
    (define k 0)
    (define x 0)
    (define n 0)
    (define step 0)
    (define hs 0.0)
    {
      ;; 空域底色（整屏）+ 雷达同心圆
      (Gfx.fill_rect 0 0 W H 13 21 25)
      (Gfx.draw_circle (sxi RCX) (syi RCY) (ssz RR1) 21 33 37)
      (Gfx.draw_circle (sxi RCX) (syi RCY) (ssz RR2) 20 31 35)
      (Gfx.draw_circle (sxi RCX) (syi RCY) (ssz RR3) 19 29 33)
      ;; 跑道
      (Gfx.fill_rect (sxi RX0) (syi RY0) (ssz (- (+ RX1 1) RX0)) (ssz (- (+ RY1 1) RY0)) 30 33 39)
      (Gfx.draw_rect (sxi RX0) (syi RY0) (ssz (- (+ RX1 1) RX0)) (ssz (- (+ RY1 1) RY0)) 108 116 128)
      ;; 接地区域（跑道左端）：淡绿色带 + 边框 + 接地带白条 + 上方标注
      (Gfx.rounded_rect (sxi TDZ_X0) (syi RY0) (ssz (+ 1 (- TDZ_X1 TDZ_X0))) (ssz (+ 1 (- RY1 RY0)))
                        (ssz 2) (ssz 2) (ssz 2) (ssz 2) 34 118 88 96)
      (Gfx.draw_rect (sxi TDZ_X0) (syi RY0) (ssz (+ 1 (- TDZ_X1 TDZ_X0))) (ssz (+ 1 (- RY1 RY0))) 62 172 124)
      ;; 接地带白条：宽度 68 的接地区里放得下几组就画几组（基准 2 组，间距 26/宽 16）
      (set! hs (/ (- TDZ_X1 TDZ_X0) 68.0))
      (set! step (max2 6 (Math.round (* 26.0 hs))))
      (set! n (- (- (- TDZ_X1 TDZ_X0) (Math.round (* 9.0 hs))) (Math.round (* 16.0 hs))))
      (set! n (+ 1 (Math.floor (/ (- n 1) step))))
      (if (< n 1) (set! n 1) #f)
      (if (> n 8) (set! n 8) #f)
      (set! k 0)
      (while (< k n)
        {
          (Gfx.fill_rect (sxi (+ (+ TDZ_X0 (Math.round (* 9.0 hs))) (* k step)))
                         (syi (+ RY0 4)) (ssz (Math.round (* 16.0 hs))) (ssz 3) 222 230 238)
          (Gfx.fill_rect (sxi (+ (+ TDZ_X0 (Math.round (* 9.0 hs))) (* k step)))
                         (syi (+ RY0 15)) (ssz (Math.round (* 16.0 hs))) (ssz 3) 222 230 238)
          (set! k (+ k 1))
        })
      (dtxt "着陆区" TDZ_X0 (- RY0 LHD) 126 196 156)
      ;; 两端阈值标记（各 4 条）
      (set! k 0)
      (while (< k 4)
        {
          (Gfx.fill_rect (sxi (+ RX0 (kx 5))) (syi (+ (+ RY0 2) (* k 5))) (ssz (kx 12)) (ssz 3) 222 228 236)
          (Gfx.fill_rect (sxi (- RX1 (kx 17))) (syi (+ (+ RY0 2) (* k 5))) (ssz (kx 12)) (ssz 3) 222 228 236)
          (set! k (+ k 1))
        })
      ;; 中线虚线：按跑道长等分（基准分辨率上恰好 8 段，间距 29 / 长 13 / 起于 30）
      (set! step (max2 4 (kw 29)))
      (set! n (- (- RW (kw 30)) (kw 13)))
      (set! n (+ 1 (Math.floor (/ (- n 1) step))))
      (if (< n 1) (set! n 1) #f)
      (if (> n 80) (set! n 80) #f)
      (set! k 0)
      (while (< k n)
        {
          (Gfx.fill_rect (sxi (+ (+ RX0 (kw 30)) (* k step))) (syi (- RY_MID 1))
                         (ssz (kw 13)) (ssz 2) 208 214 224)
          (set! k (+ k 1))
        })
      ;; 接地带标记（两端各三联）
      (set! k 0)
      (while (< k 3)
        {
          (Gfx.fill_rect (sxi (+ (+ RX0 (kx 60)) (* k (kx 6)))) (syi (+ RY0 3)) (ssz (kx 3)) (ssz 6) 170 178 190)
          (Gfx.fill_rect (sxi (- RX1 (+ (kx 60) (* k (kx 6))))) (syi (+ RY0 3)) (ssz (kx 3)) (ssz 6) 170 178 190)
          (set! k (+ k 1))
        })
      ;; 滑行道 / 停机坪（两条跑道→滑行道联络道）
      (Gfx.fill_rect (sxi TX0) (syi TY0) (ssz TXW) (ssz TH) 44 50 58)
      (Gfx.fill_rect (sxi (- RX0 (kx 2))) (syi (+ RY1 1)) (ssz (kx 10)) (ssz 4) 44 50 58)
      (Gfx.fill_rect (sxi (- RX1 (kx 8))) (syi (+ RY1 1)) (ssz (kx 10)) (ssz 4) 44 50 58)
      ;; 机库（内部细节按 HG_W/64 缩放，基准分辨率上与原值一致）
      (set! hs (/ (* 1.0 HG_W) 64.0))
      (set! k 0)
      (while (< k HG_N)
        {
          (set! x (+ HG_X0 (* k HG_STEP)))
          (Gfx.fill_rect (sxi (- (+ x HG_HALF) (max2 1 (Math.round hs))))
                         (syi (- HG_Y (Math.round (* 12.0 hs))))
                         (ssz (max2 1 (Math.round (* 3.0 hs)))) (ssz (Math.round (* 12.0 hs))) 44 50 58)
          (Gfx.rounded_rect (sxi x) (syi HG_Y) (ssz HG_W) (ssz HG_H)
                            (ssz (Math.round (* 5.0 hs))) (ssz (Math.round (* 5.0 hs)))
                            (ssz (Math.round (* 5.0 hs))) (ssz (Math.round (* 5.0 hs))) 58 66 80 1)
          (Gfx.rounded_rect (sxi (+ x (Math.round (* 3.0 hs)))) (syi (+ HG_Y (Math.round (* 3.0 hs))))
                            (ssz (- HG_W (* 2.0 (Math.round (* 3.0 hs)))))
                            (ssz (- HG_H (* 2.0 (Math.round (* 3.0 hs)))))
                            (ssz (Math.round (* 3.0 hs))) (ssz (Math.round (* 3.0 hs)))
                            (ssz (Math.round (* 3.0 hs))) (ssz (Math.round (* 3.0 hs))) 33 39 49 1)
          (Gfx.fill_rect (sxi (+ x (Math.round (* 9.0 hs)))) (syi (+ HG_Y (Math.round (* 24.0 hs))))
                         (ssz (- HG_W (* 2.0 (Math.round (* 9.0 hs))))) (ssz (Math.round (* 7.0 hs))) 74 84 100)
          (dtxtc (get_item hg_txt k) (+ x HG_HALF) HG_CY 148 164 186)
          ;; 机库占用指示（最多画 3 个绿点）
          (set! mk 0)
          (while (< mk (get_item hg_n k))
            {
              (if (< mk 3)
                  (Gfx.fill_rect (sxi (+ (+ x (Math.round (* 5.0 hs))) (* mk (Math.round (* 6.0 hs)))))
                                 (syi (+ HG_Y (Math.round (* 4.0 hs))))
                                 (ssz (max2 1 (Math.round (* 3.0 hs))))
                                 (ssz (max2 1 (Math.round (* 3.0 hs)))) 90 210 130)
                  #f)
              (set! mk (+ mk 1))
            })
          (set! k (+ k 1))
        })
      ;; 着陆闪光（跑道中线附近的一圈亮线）
      (if (> flash_t 0.0)
          {
            (Gfx.draw_rect (sxi (- fl_x 9)) (syi (+ RY0 4)) (ssz 18) (ssz 15) 120 255 170)
            (Gfx.draw_circle (sxi fl_x) (syi RY_MID) (ssz 6) 120 255 170)
          }
          #f)
    }))

;; 航线（剩余航路点）
(define draw_route
  (lambda (i)
    (define rn 0)
    (define ri 0)
    (define base 0)
    (define k 0)
    (define lx 0.0)
    (define ly 0.0)
    {
      (set! rn (get_item p_rn i))
      (set! ri (get_item p_ri i))
      (if (and (== (get_item p_st i) ST_ROUTE) (> rn 0))
          {
            (set! base (* i MAXWP))
            (if (< ri 0) (set! ri 0) #f)
            (if (>= ri rn) (set! ri 0) #f)
            (set! lx (get_item p_x i))
            (set! ly (get_item p_y i))
            (set! k ri)
            (while (< k rn)
              {
                (dln lx ly (get_item r_x (+ base k)) (get_item r_y (+ base k)) 44 188 184)
                (set! lx (get_item r_x (+ base k)))
                (set! ly (get_item r_y (+ base k)))
                (set! k (+ k 1))
              })
            ;; 终点标记（跑道上的终点画绿圈，其余画灰圈）
            (if (== (in_tdz lx ly) #t)
                (Gfx.draw_circle (sxi lx) (syi ly) (ssz 5) 110 250 150)
                (Gfx.draw_circle (sxi lx) (syi ly) (ssz 3) 150 176 190))
            (set! k (+ ri 1))
            (while (< k rn)
              {
                (if (== (mod k 3) 0)
                    (Gfx.draw_point (sxi (get_item r_x (+ base k)))
                                    (syi (get_item r_y (+ base k)))
                                    90 140 140)
                    #f)
                (set! k (+ k 1))
              })
          }
          #f)
    }))

;; 正在画的笔画
(define draw_stroke
  (lambda ()
    (define k 1)
    {
      (if (>= sn 2)
          {
            (set! k 1)
            (while (< k sn)
              {
                (Gfx.draw_line_aa_mode (cl0 (sxf (get_item s_x (- k 1)))) (cl0 (syf (get_item s_y (- k 1))))
                                       (cl0 (sxf (get_item s_x k))) (cl0 (syf (get_item s_y k)))
                                       (ssp 1.6) 120 255 130 1)
                (set! k (+ k 1))
              })
            (Gfx.draw_circle (sxi (get_item s_x 0)) (syi (get_item s_y 0)) (ssz 4) 120 255 130)
            (Gfx.fill_dot_aa (sxf (get_item s_x (- sn 1))) (syf (get_item s_y (- sn 1)))
                             (ssp 2.0) 120 255 130)
            ;; 终点落在跑道上 = 可以着陆（绿圈），否则 = 只会继续直飞（橙圈）
            (if (== (in_tdz (get_item s_x (- sn 1)) (get_item s_y (- sn 1))) #t)
                (Gfx.draw_circle (sxi (get_item s_x (- sn 1))) (syi (get_item s_y (- sn 1))) (ssz 7) 110 250 150)
                (Gfx.draw_circle (sxi (get_item s_x (- sn 1))) (syi (get_item s_y (- sn 1))) (ssz 7) 235 168 90))
          }
          #f)
    }))

(define draw_plane
  (lambda (i)
    (define st 0)
    (define px 0.0)
    (define py 0.0)
    (define ph 0.0)
    (define cr 0.0)
    (define sr 0.0)
    (define sz 0.0)
    {
      (set! st (get_item p_st i))
      (if (>= st 0)
          {
            (set! px (get_item p_x i))
            (set! py (get_item p_y i))
            (set! ph (get_item p_h i))
            (set! cr (Math.cos ph))
            (set! sr (Math.sin ph))
            (set! sz (get_item p_sz i))
            (set_plane_color (get_item p_col i))
            ;; 绘制颜色：落地（或已开始下降）的飞机把涂装压暗成"蒙灰"，配合缩小
            (if (>= st 2)
                { (set! dc_r (/ (+ pc_r 96) 2))
                  (set! dc_g (/ (+ pc_g 100) 2))
                  (set! dc_b (/ (+ pc_b 112) 2)) }
                { (set! dc_r pc_r) (set! dc_g pc_g) (set! dc_b pc_b) })
            ;; 前向/侧向单位向量（含缩放）
            (set! ux (* cr sz))
            (set! uy (* sr sz))
            (set! vx (* (- 0.0 sr) sz))
            (set! vy (* cr sz))
            ;; 机身：实心三角（尾宽 → 头尖），下面垫一层深色大一号做描边
            (set! t1x (+ px (* 9.4 ux)))
            (set! t1y (+ py (* 9.4 uy)))
            (set! t2x (+ (- px (* 6.6 ux)) (* 7.4 vx)))
            (set! t2y (+ (- py (* 6.6 uy)) (* 7.4 vy)))
            (set! t3x (- (- px (* 6.6 ux)) (* 7.4 vx)))
            (set! t3y (- (- py (* 6.6 uy)) (* 7.4 vy)))
            (Gfx.draw_triangle (sxf (+ px (* 11.0 ux))) (syf (+ py (* 11.0 uy)))
                               (sxf (+ (- px (* 8.0 ux)) (* 9.0 vx)))
                               (syf (+ (- py (* 8.0 uy)) (* 9.0 vy)))
                               (sxf (- (- px (* 8.0 ux)) (* 9.0 vx)))
                               (syf (- (- py (* 8.0 uy)) (* 9.0 vy)))
                               0 8 12 16 1)
            (Gfx.draw_triangle (sxf t1x) (syf t1y) (sxf t2x) (syf t2y) (sxf t3x) (syf t3y)
                               0 dc_r dc_g dc_b 1)
            ;; 未受控（直线飞行）的飞机：画三段虚线预告"它要往哪飞"；
            ;; 已经贴近画布边缘（快要飞出空域）时虚线转成橙红色报警
            (if (== st ST_FLY)
                {
                  (if (or (or (< px 34.0) (> px (- SW 34.0)))
                          (or (< py 30.0) (> py (- SH 72.0))))
                      { (set! dn_r 232) (set! dn_g 116) (set! dn_b 74) }
                      { (set! dn_r 54) (set! dn_g 66) (set! dn_b 78) })
                  (set! dk 0)
                  (while (< dk 3)
                    {
                      (dln (+ px (* (+ 18.0 (* dk 13.0)) ux))
                           (+ py (* (+ 18.0 (* dk 13.0)) uy))
                           (+ px (* (+ 24.0 (* dk 13.0)) ux))
                           (+ py (* (+ 24.0 (* dk 13.0)) uy))
                           dn_r dn_g dn_b)
                      (set! dk (+ dk 1))
                    })
                }
                #f)
            ;; 空中时画一段航向指示线（雷达航迹感）+ 近距告警圈
            (if (< st 2)
                {
                  (dln (+ px (* 10.0 ux)) (+ py (* 10.0 uy))
                       (+ px (* 17.0 ux)) (+ py (* 17.0 uy))
                       (- dc_r 60) (- dc_g 60) (- dc_b 50))
                  (if (== (get_item p_warn i) 1)
                      (Gfx.draw_circle (sxi px) (syi py) (ssz 10) 250 90 80)
                      #f)
                }
                #f)
            ;; 空中时画一段航向指示线（雷达航迹感）+ 近距告警圈
            (if (< st 2)
                {
                  (dln (+ px (* 8.0 ux)) (+ py (* 8.0 uy))
                       (+ px (* 16.0 ux)) (+ py (* 16.0 uy))
                       (- dc_r 60) (- dc_g 60) (- dc_b 50))
                  (if (== (get_item p_warn i) 1)
                      (Gfx.draw_circle (sxi px) (syi py) (ssz 9) 250 90 80)
                      #f)
                }
                #f)
          }
          #f)
    }))

;; 爆点（撞机后的扩散环）
(define draw_boom
  (lambda ()
    (define r 0.0)
    (if (> boom_t 0.0)
        {
          (set! r (+ 5.0 (* (- 0.9 boom_t) 34.0)))
          (Gfx.draw_circle (sxi boom_x) (syi boom_y) (ssz r) 250 140 60)
          (Gfx.draw_circle (sxi boom_x) (syi boom_y) (ssz (* r 0.6)) 250 210 120)
        }
        #f)))

;; HUD：栏高 HDP（屏幕 px，含字体呼吸空间），三栏左缘由 hud_update 现算；
;; 右侧是统一「退出」按钮（(EX.draw_button)，在栏内垂直居中）。
(define draw_hud
  (lambda ()
    {
      (Gfx.fill_rect 0 0 W HDP 8 12 18)
      (Gfx.draw_line 0 HDP (- W 1) HDP 30 44 52)
      (Gfx.draw_text_px HUF txt_score HX1 HUD_HTY 226 232 242)
      (Gfx.draw_text_px HUF txt_land HX2 HUD_HTY 140 226 156)
      (Gfx.draw_text_px HUF txt_air HX3 HUD_HTY 180 208 240)
      ;; 开场操作提示（14 秒后消失）；行距 = 正文行高 × 16/15（基准 16px）
      (if (> hint_t 0.0)
          (dtxtp HFN "拖出航线，终点落在跑道左端「着陆区」" (kx 6) (+ HUD_H (kx 8)) 138 176 170)
          #f)
      (if (> hint2_t 0.0)
          (dtxtp HFN "航线画成闭环 = 盘旋等待" (kx 6) (+ (+ HUD_H (kx 8)) (Math.round (* LHD 1.0667))) 196 186 128)
          #f)
      (EX.draw_button)
    }))

;; 结束面板：宽高由内容现算（layout_overlay），四行在面板内均分
(define draw_overlay
  (lambda ()
    (if (== mode 1)
        {
          (Gfx.rounded_rect (sxi OV_X) (syi OV_Y) (ssz OV_W) (ssz OV_H)
                            (ssz 8) (ssz 8) (ssz 8) (ssz 8) 8 14 20 232)
          (Gfx.draw_rect (sxi OV_X) (syi OV_Y) (ssz OV_W) (ssz OV_H) 74 102 116)
          (Gfx.draw_text_centered_px OVF over_txt (sxi (+ OV_X (/ OV_W 2.0))) (syi OV_R1) 252 122 110 1)
          (Gfx.draw_text_centered_px OVF txt_over_score (sxi (+ OV_X (/ OV_W 2.0))) (syi OV_R2) 240 216 132 1)
          (Gfx.draw_text_centered_px OVF txt_over_land (sxi (+ OV_X (/ OV_W 2.0))) (syi OV_R3) 172 200 214 1)
          (Gfx.draw_text_centered_px OVF "点按屏幕重新开始" (sxi (+ OV_X (/ OV_W 2.0))) (syi OV_R4) 138 162 174 1)
        }
        #f)))

(define draw_all
  (lambda ()
    (define i 0)
    {
      (draw_field)
      (set! i 0)
      (while (< i NP)
        { (draw_route i) (set! i (+ i 1)) })
      (draw_stroke)
      (set! i 0)
      (while (< i NP)
        { (draw_plane i) (set! i (+ i 1)) })
      (draw_boom)
      (draw_hud)
      (draw_overlay)
    }))

;; ============================================================================
;; 每拍
;; ============================================================================

(define tick
  (lambda ()
    (define now 0)
    (define d 0)
    (define dt 0.0)
    {
      (set! now (System.timestamp))
      (set! d (- now last_ts))
      (if (< d 0) (set! d (+ d 134217728)))    ; wasm32 的 27 位时间戳回绕
      (if (< d 1) (set! d 1) #f)
      (if (> d DT_MAX_MS) (set! d DT_MAX_MS) #f)
      (set! last_ts now)
      (set! dt (/ d 1000.0))
      (set! ft_t0 (Diag.ms))
      (do_input)
      (if (== mode 0)
          {
            (set! elapsed (+ elapsed dt))
            (if (> hint_t 0.0) (set! hint_t (- hint_t dt)) #f)
            (if (> hint2_t 0.0) (set! hint2_t (- hint2_t dt)) #f)
            (step_planes dt)
            (check_flight)
            ;; 出生节拍
            (set! spawn_acc (+ spawn_acc dt))
            (if (> spawn_acc (spawn_gap))
                (if (< air_n (max_air))
                    {
                      (set! spawn_acc 0.0)
                      (spawn_plane)
                    }
                    (set! spawn_acc (spawn_gap)))
                #f)
          }
          #f)
      (if (> flash_t 0.0) (set! flash_t (- flash_t dt)) #f)
      (if (> boom_t 0.0) (set! boom_t (- boom_t dt)) #f)
      (draw_all)
      (EX.check)
      (Gfx.refresh)
      ;; 自观测（每 60 拍一行；分母为 0 时跳过，任何运行期错误都会停掉进程）
      (set! ft_sum (+ ft_sum (- (Diag.ms) ft_t0)))
      (set! ft_n (+ ft_n 1))
      (if (> (- (Diag.ms) ft_t0) ft_max) (set! ft_max (- (Diag.ms) ft_t0)) #f)
      (set! dg_n (+ dg_n 1))
      (if (>= dg_n 30)
          {
            (if (> ft_n 0)
                {
                  (display "[airport] st=") (display mode)
                  (display " t=") (display (Math.to_fixed elapsed 2))
                  (display " score=") (display score)
                  (display " land=") (display landed)
                  (display " air=") (display air_n)
                  (display " draw=") (display drawing)
                  (display " ms=") (display (Math.to_fixed (/ ft_sum ft_n) 2))
                  (display " max=") (display ft_max)
                  ;; 飞机现场：p<槽位>=<状态>@<x>,<y>（探测脚本据此找飞机的位置）
                  (set! dg_s 0)
                  (while (< dg_s NP)
                    {
                      (if (>= (get_item p_st dg_s) 0)
                          {
                            (display " p") (display dg_s)
                            (display "=") (display (get_item p_st dg_s))
                            (display "@") (display (Math.round (get_item p_x dg_s)))
                            (display ",") (display (Math.round (get_item p_y dg_s)))
                          }
                          #f)
                      (set! dg_s (+ dg_s 1))
                    })
                  (newline)
                }
                #f)
            (set! dg_n 0)
            (set! ft_sum 0)
            (set! ft_n 0)
            (set! ft_max 0)
          }
          #f)
      0
    }))

;; ============================================================================
;; 启动
;; ============================================================================

(define main
  (lambda ()
    {
      (init_labels)
      (reset_game)
      ;; EX 先安装（按钮几何按屏宽/字号算），版面再按 HUD 高把按钮放到栏内居中
      (EX.install_with draw_all)
      (layout_init)                 ; 同时重算 HUD 列左缘（按真实字号/分辨率）
      (EX.on_resume relayout)       ; 从设置页/后台回来：字号可能变了 → 重排 + 重绘
      (set! last_ts (System.timestamp))
      (draw_all)
      (Gfx.refresh)
      (System.set_interval TICK_MS (lambda () (tick)))
      (display "[airport] start") (newline)
      0
    }))

(main)
