;; ============================================================================
;; 遗传算法求解旅行商问题（TSP）—— 《演化算法》合集 app/evolution.scm 的「旅行商」页
;;
;; 本文件原本是独立 App（app/tsp.scm）。2026-11-30 与 app/genetic.scm 合并成一个
;; App《演化算法》（app/evolution.scm）后**降格为库**：
;;   · 不再自己装定时器、不再刷屏、不再管退出按钮与时间片——节拍/推屏/退出由宿主
;;     App 负责（与 app/lib/alife_*.scm 被 app/emergence.scm 并入后的分工完全相同）；
;;   · 对外只有这些入口：
;;       init      —— 一次性初始化（投影/代价矩阵/种群/首帧）
;;       tick      —— 推进一拍（演化一代 + 整屏重绘）；内部可能被抢占拆到多帧
;;       draw      —— 只重绘整屏、不改状态（切页回来/模态框关闭后补帧）
;;       budget    —— 本页需要的单帧时间片（宿主切到本页时 (App.set_timeslice budget)）
;;       steps     —— 已演化代数（宿主切页时打诊断行）
;;       feed_key  —— 收到一个按下沿的键码（键盘由宿主 App 统一分发；只认 Enter）
;;   触屏不由宿主导流：本库自己在 tick 里取触点（宿主只吞掉落在页签栏里的那一下），
;;   因为"点地图 = 重新撒种"本来就是本页的语义。
;;
;; 版面（相对尺寸）：整体上移一点以让出底部页签栏（宿主画页签 + 「退出」按钮；
;; 页签栏高由宿主经 (set_layout) 交付，= round(1.6 × 中号行高)，320×240 上是 24）。
;; 除此之外画面布局与原独立 App 同构（图形按可用区里最大可行的比例缩放）。
;;
;; 历史参考：原本另有一份 C 版实现（infer/ui_tsp.h + 状态机 STATE_GENETIC_TSP，已
;; 于 2026-11-27 彻底退场，只留 git 历史）。本文件现在就是 TSP 的**唯一实现**：同一套
;; 算法与同一幅画面（城市散点 + 最优回路 + 距离下降曲线 + 顶栏读数）用 Scheme 写成
;; **插件式 App**：放进业务资源目录 app/ 即被发现，固件零改动。
;;
;; 画面布局（与 C 版常量逐一对齐，320×240）：
;;   · 顶栏        y 0..13   深灰底 (39,39,39) + 12px 抗锯齿白字
;;   · 地图        y 14..209 经纬度线性投影（lon 85..130、lat 18..48，左右各留 6px）
;;   · 曲线        y 216..237 深灰底 (20,20,20) + 绿色折线（最近 300 代最优距离）
;;   城市点 青色实心圆 r=2；城市名 3×5 超小字体（app/lib/mini_font.scm）；
;;   回路 抗锯齿**黄**线（用浮点屏幕坐标，避免整数截断产生的纯水平/垂直段）。
;;
;; 超小字体为什么要单独成库：C 版用 graphics.c 的 gfx_draw_textline_mini（3×5
;; 位图字模）画 34 个城市三字码与曲线读数。Scheme 侧把同一套字模封装成
;; app/lib/mini_font.scm（(import MF ...) 即可复用，任何 App 都能用它画小标注），
;; 而不是再往 Gfx 本地库加一个 native 过程——见该模块头部的说明。
;;
;; ---------------------------------------------------------------------------
;; 性能设计（2026-11 重构；wasm 目标实测：单代 6ms → 1.1ms，帧率 20 → 60fps）
;;
;; 本解释器里三种操作最贵：**本地库过程调用 ≈1µs**、**列表 get_item/set_item!
;; ≈0.5µs**、普通 VM 指令 ≈0.15µs。上一版每代 6ms、整屏绘制 5.8ms，一拍 12ms
;; 只能每 3 帧跑一次（画面 20 次/秒，看着卡）。对策：
;;
;;   1) **适应度增量维护**（省掉"每代重新评估全部个体"）：
;;      每个个体出生时就带着自己的回路长度（`lenv`），下一代：
;;        · 无交叉的子代 = 父代**引用共享**（`set_item!` 一个槽位即完成"拷贝"，
;;          因为个体列表在出生后永不原地修改）；
;;        · 只有交叉子代要算一遍 34 条边（`path-len`，约 60µs）；
;;        · 逆转变异只换掉两条边界边（整段反转时还可能换到收尾边），长度按几次
;;          查表求差（`invert-mutate`）。
;;      于是每代只有 ~P-CROSS×POP 个个体需要评估，而不是全部 POP 个。
;;   2) **轮盘赌用二分查找**：累积分布每代算一遍，选择时 7 次比较（原来线性扫描
;;      平均 POP/2 次）。
;;   3) **整表拷贝靠 cdr/cons**：本解释器的 `cdr`/`cons` 是 C 层整表复制（3 条指令），
;;      比逐元素 get_item/set_item!（68 条指令）快一个数量级。变异走 copy-on-write。
;;   4) **超小字体预展开像素表**（见 mini_font.scm）：34 个标签 3.7ms → ≈0.4ms。
;;   5) **曲线抽稀**：历史窗口满时每 `k` 个点取一个（最多画 ~100 段 AA 线），
;;      形状不变，绘制时间砍半。
;;   6) **一拍一代 + 每帧推屏**（与 C 版逐帧节奏一致）：定时器间隔 1ms（= 每轮
;;      事件循环一次 = 每帧一次），每拍**只演一代**，然后整屏重绘并推屏。于是
;;      "代"与"帧"一一对应（60Hz 屏 = 60 代/秒），画面呈现的是每一代的瞬时状态。
;;
;;      **为什么不再一拍多代（2026-11-27）**：C 版 ui_app_tsp_refresh 每帧只做一次
;;      evolve + 整屏重绘，观感是"回路每帧都在变"；而一拍 2 代时每帧显示的是第
;;      2、4、6… 代的画面，中间那一代被整帧跳过（顶栏代数也是 +2/+2），看起来就是
;;      "跳过了很多中间状态"。单拍成本实测 ≈4ms（3~5ms：演化 ≈2ms + 整屏绘制
;;      ≈1ms + 推屏/输入检查 ≈1ms），在 60Hz 的 16.7ms 与 120Hz 的 8.3ms 帧预算内
;;      都留足余量，因此也不再需要"帧预算制"那种按拍多跑几代的节流（旧版 2 代/拍
;;      = 120 代/秒，而 C 版是 60 代/秒）。
;;
;; ---------------------------------------------------------------------------
;; 遗传算法（与 C 版同一套骨架：轮盘赌 + 精英保留 + 顺序交叉）：
;;   · 个体 = 34 个城市的排列（0..33）；种群 POP 个个体（C 版 500，Scheme 侧取
;;     100/60，见 POP 的注释——解释器比 C 慢，靠减少种群换帧率）；
;;   · 适应度 = N / 回路长度（越短越大）；轮盘赌选择；
;;   · 精英保留：每代最好的个体原样进下一代 0 号位；
;;   · 顺序交叉（OX，概率 0.2）、逆转变异（概率 0.05，见下）；
;;   · 每拍演化一代、整屏重绘一次（与 C 版逐帧节奏相同）。
;;
;; 与 C 版**逐条对齐**的两处（2026-11-27，原先本版"按原意"改过，现回归 C 版行为）：
;;   1) **距离度量**：cost 矩阵逐条复刻 C 版 tsp_path_length 的 if/else 链——
;;      乌鲁木齐-拉萨(5,4)、乌鲁木齐-西宁(5,14) 两个"偏好对"**只加 -0.1、不累加
;;      真实距离**，乌鲁木齐-哈尔滨(5,9) **只加 100000、不累加真实距离**（C 版这几个
;;      分支把距离项整段跳过了，这是它的原样行为）；另外**收尾边 path[0]→path[N-1]
;;      不走上述判断**，恒用纯欧氏距离（C 版最后一行 sum += tsp_distance(...)）。
;;      于是顶栏"距离"读数与曲线纵轴跟 C 版同量级、同走势。
;;   2) **绘制的个体**：与 C 版一样，用**上一代评估出的 best_id** 去索引**新一代**
;;      种群的同一个槽位（那个槽位是轮盘赌子代，不是精英）。所以画面每帧都是一个
;;      "瞬时个体"，回路逐帧小幅变化；若只画精英（当代最优），回路会长时间纹丝
;;      不动、偶尔整段跳变——这正是"看着像跳过了很多中间状态"的来源。
;;
;; 仅存的有意差异（算法内部，不影响逐帧观感）：
;;   1) 变异算子换成"逆转变异"（随机选一段、整段反转），而不是 C 版的"交换两个
;;      城市"。理由：交换变异把两条边拆掉再接两条随机边，几乎从不缩短回路长度
;;      （TSP 里它基本是纯噪声）；逆转变异恰好落在 2-opt 邻域里（只改两条边），
;;      是 TSP 遗传算法最常用的变异算子。同样 100 个体的纯 GA，实测同样代数下
;;      最优距离：400 代 183 vs 213、550 代 169 vs 197（2-opt 参考最优 154.6）。
;;      变异概率同时按"每代变异个体数"折算（500×0.01 ≈ 5 → 100×0.05 = 5）。
;;
;; 交互：
;;   · 演化自动进行（每帧一代）；每帧整屏重绘（推屏由宿主 App 做）；
;;   · **点地图**（或实体键盘 Enter）重新撒种、从第 0 代重新演化 —— 对应 C 版的
;;     D/Enter 键；地图左下角有 "TAP=NEW" 提示；
;;   · 右上角「退出」按钮与硬 A/ESC 归宿主 App（app/evolution.scm 的 (EX.check)）。
;;
;; 解释器约束（manual.md，逐条遵守）：算术恒二参数（多元乘法会被编译器吃掉左值）；
;;   无 let/list/map/apply；cond 每子句单个表达式；while 循环体不是独立词法区域
;;   （循环变量一律在 lambda 体顶层 define）；System.set_interval 产值须用 set! 消费；
;;   native 绘图过程是语句型（弹参后压 1 个 #undefined，语句位置由编译器弹出）。
;; ============================================================================

;; 运行环境：灵机（Animac）解释器 + Nano Gfx / Touch / App 本地库。
;; 注意：本库**不** import exit.scm——退出按钮归宿主 App（页签栏右下角）；
;; 键盘也由宿主统一分发（(Key.take_press) 只能被一方取走，见 evolution.scm）。
(native Gfx)
(native Math)
(native String)
(native Touch)
(native App)
(import MF "app/lib/mini_font.scm")   ; 3×5 超小字体（城市三字码、曲线读数）

;; ---- 城市数据：34 个中国主要城市（经度 纬度，与 C 版 tsp_map 逐项一致） -----

(define N 34)

(define city-ll
  '(116.46 39.92   117.20 39.13   121.48 31.22   106.54 29.59
    91.11  29.97   87.68  43.77   106.27 38.47   111.65 40.82
    108.33 22.84   126.63 45.75   125.35 43.88   123.38 41.80
    114.48 38.03   112.53 37.87   101.74 36.56   117.00 36.65
    113.60 34.76   118.78 32.04   117.27 31.86   120.19 30.26
    119.30 26.08   115.89 28.68   113.00 28.21   114.31 30.52
    113.23 23.16   121.50 25.05   110.35 20.02   103.73 36.03
    108.95 34.27   104.06 30.67   106.71 26.57   102.73 25.04
    114.10 22.20   113.33 22.13))

(define city-name
  '("PEK" "TSN" "SHA" "CKG" "LXA" "URC" "INC" "HET" "NNG"
    "HRB" "CGQ" "SHE" "SJW" "TYN" "XNN" "TNA" "CGO" "NKG"
    "HFE" "HGH" "FOC" "KHN" "CSX" "WUH" "CAN" "TPE" "HAK"
    "LHW" "XIY" "TFU" "KWE" "KMG" "HKG" "MFM"))

;; ---- 算法参数 --------------------------------------------------------------
;; 种群规模按平台取两档 —— 解释器比编译代码慢约一个数量级，一"代"的成本 ≈
;; POP ×（基因拷贝 + 交叉子代评估），wasm 实测一代 ≈2ms（整屏绘制另 ≈1ms）。
;; 交叉概率与 C 版一致（0.2）。变异概率则按"每代实际变异的个体数"折算：C 版是
;; 500 × 0.01 = 5 个/代，本版 100 × 0.05 = 5 个/代。
;;
;; **一拍一代**（与 C 版逐帧节奏一致）：宿主每轮事件循环只触发一个定时器回调
;; = 每帧一拍，每拍演化一代后整屏重绘并推屏——代数与帧一一对应，画面看到的就是
;; 每一代的瞬时状态。一拍一代（实测 ≈4ms）在 60Hz（16.7ms）与 120Hz（8.3ms）的
;; 帧预算内都留足余量，故不再需要"帧预算制"那种按拍跑若干代的节流。
(define P-CROSS 0.2)
(define P-MUT   0.05)
(define HIST    300)   ; 距离曲线保留的代数（C 版 TSP_HISTORY_SIZE）
(define POP (if (String.equals (App.platform) "m5esp") 60 100))

;; ---- 画面布局（**相对尺寸**：以 320×240 为设计基准，启动时现算）--------------
;; 三条横向带（自上而下）：
;;   ① 顶栏       y 0..BAR_H        （距离/代数读数；「退出」按钮由宿主画在右上角）
;;   ② 地图       剩余高度里**按最大可行比例 MS 缩放并居中**的一块（见下）
;;   ③ 距离曲线   y CURVE_TOP..(SH-TAB_H)
;;
;; 量出来的相对比例（320×240 + 中号 12px：行高 15 / 墨高 11 基准）：
;;   顶栏 14              → **round(1.6 × 中号行高)**（需求；栏内文字按墨迹盒垂直居中）→ 24
;;   顶栏字 12px@(2,1)     → 中号语义档位（放不下时逐 px 收小）              12@(2,6)
;;   地图 320×178 逻辑尺寸 → 不变（C 版投影）；屏上按最大可行比例缩放并居中  306×170
;;   距离曲线 22          → max(22K, 3×5 读数 + 上下各 3K)                    22
;;   曲线读数 3×5@(4,2)   → 整数倍 MFS = max(1, round(SC)) 放大              1
;;
;; 地图的**逻辑尺寸**与 C 版/原 App 一致：320×178（经度 85..130、纬度 18..48 线性
;; 投影到这块画布上）。屏幕更大时整块按 MS = min(W/320, 可用高/178) 缩放并居中——
;; MS 是**小数**（与 vcodec 的图形窗口同一口径）：逐点坐标/线宽/点半径各自取整，
;; 只有 3×5 超小标签必须整数倍放大（MFS = max(1, round(SC))）。
;; BAR_H / TAB_H：宿主 app/evolution.scm 经 (set_layout 栏高 页签栏高) 告知
;; （两条栏高都 = round(1.6 × 中号行高)，由宿主统一现算——单一事实来源）。

;; 本解释器没有 min/max/rnd（manual.md），且顶层 define 的初值按书写顺序求值，
;; 故这些小工具放在**用到它们的语句之前**。
(define mini (lambda (a b) (if (< a b) a b)))
(define maxi (lambda (a b) (if (> a b) a b)))
(define rnd (lambda (x) (Math.round x)))

(define SW 320)              ; 屏宽（layout 现测）
(define SH 240)              ; 屏高
(define SC 1.0)              ; min(SW/320, SH/240)
(define K 1.0)               ; 设计→屏幕比例（跟字号走，上限 SH/240）
(define PM 12)               ; 中号有效字号（px）
(define LM 15)               ; 中号行高
(define IM 11)               ; 中号墨高

(define BAR_H 24)            ; 顶栏高（宿主交付）
(define TAB_H 24)            ; 宿主页签栏高（宿主交付）
(define CURVE_H 22)          ; 距离曲线带高
(define CURVE_TOP 200)       ; 曲线带顶边
(define MAP_LW 320.0)        ; 地图逻辑宽（C 版 tsp_map 的 320）
(define MAP_LH 178.0)        ; 地图逻辑高（C 版 14..192 的 178）
(define MAP_AREA_H 178)      ; 地图可用高
(define MS 1)                ; 地图缩放比例（小数，见 layout）
(define MW 320)              ; 地图实际像素宽（= 320×MS）
(define MH 178)              ; 地图实际像素高（= 178×MS）
(define MX 0)                ; 地图左上角（水平居中）
(define MY 24)               ; 地图左上角（块内垂直居中）
(define MR 2)                ; 城市点半径（原 2px × MS）
(define MWID 1.0)            ; 回路线宽（浮点：draw_line_aa 的 width）
(define HF 12)               ; 顶栏字号（px）
(define HY 6)                ; 顶栏文字墨迹顶（栏内垂直居中）
(define MFS 1)               ; 曲线读数的 3×5 超小字整数放大倍数
(define CLX 4)               ; 曲线读数左上角 x
(define CLY 202)             ; 曲线读数左上角 y

;; 设计 px → 屏幕 px（厚度量：间距/内缩；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (maxi (rnd (* n K)) 1))))
(define twp (lambda (px s) (Gfx.text_width_px px s)))
(define line_h_of
  (lambda (px fb) {
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (maxi (rnd (get_item fi 2)) 1) fb) }))
(define ink_h_of
  (lambda (px fb) {
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
    (if (list? gm) (maxi (rnd (+ (get_item gm 1) (get_item gm 2))) 1) fb) }))
;; 能放进 maxw 的最大字号（下限 8px）
(define fit_px
  (lambda (s maxw px) {
    (define p px)
    (while (and (> p 8) (> (twp p s) maxw)) (set! p (- p 1)))
    p }))

;; 版面现算（启动时；(set_layout) 也会调）。draw_* 只读这里的模块级变量。
(define layout
  (lambda ()
    (define kx 0.0)
    (define ky 0.0)
    (define kf 0.0)
    (define pxm 12)
    (define pxl 16)
    {
      (set! SW (maxi (rnd (Gfx.width)) 1))
      (set! SH (maxi (rnd (Gfx.height)) 1))
      (set! kx (/ (* 1.0 SW) 320.0))
      (set! ky (/ (* 1.0 SH) 240.0))
      (set! SC (maxi (mini kx ky) 0.01))
      (set! pxm (maxi (rnd (Gfx.font_role_px 1)) 8))
      (set! pxl (maxi (rnd (Gfx.font_role_px 2)) 8))
      (if (< pxl pxm) (set! pxl pxm) #f)
      (set! kf (maxi (/ (* 1.0 pxm) 12.0) (/ (* 1.0 pxl) 16.0)))
      (set! K (mini (maxi (mini kx ky) kf) ky))
      (if (< K 0.35) (set! K 0.35) #f)
      (set! PM (mini pxm (maxi (rnd (* 12.0 K)) 8)))
      (set! LM (line_h_of PM 15))
      (set! IM (ink_h_of PM 11))
      ;; ---- 三条带 ----
      ;; 地图比例 MS 是**小数**（= 能放进地图区、又不超出屏宽的最大比例）。为什么不再只
      ;; 允许整数倍：① 480×360 的可用高 253 / 178 = 1.42，取整只能 1 倍，地图只占 2/3 宽；
      ;; ② 320×240 在新栏高下可用高只有 ~170 < 178，取整 1 倍会**溢出到曲线/页眉**上。
      ;; 小数倍时逐点坐标/线宽/点半径各自取整（与 vcodec 的图形窗口同一口径）；只有 3×5
      ;; 超小标签必须整数倍放大（MFS，逐像素方块，非整数倍会糊成半透明噪点）。
      (set! MFS (maxi 1 (rnd SC)))
      (set! CURVE_H (maxi (rnd (* 22.0 K)) (+ (* 5 MFS) (* 2 (u 3)))))
      (set! CURVE_TOP (- (- SH TAB_H) CURVE_H))
      (set! MAP_AREA_H (- CURVE_TOP BAR_H))
      ;; 图形块与上下两条带之间各留 u(3) 的呼吸位
      (set! MS (mini (/ (* 1.0 (- SW (* 2 (u 3)))) MAP_LW)
                     (/ (* 1.0 (- MAP_AREA_H (* 2 (u 3)))) MAP_LH)))
      (set! MW (Math.floor (* MAP_LW MS)))
      (set! MH (Math.floor (* MAP_LH MS)))
      (set! MX (Math.floor (/ (- SW MW) 2)))
      (set! MY (+ BAR_H (Math.floor (/ (- MAP_AREA_H MH) 2))))
      (set! MR (maxi 1 (rnd (* 2.0 MS))))
      (set! MWID (maxi 1.0 MS))
      ;; 顶栏文字：墨迹盒垂直居中；太长（窄屏 + 大字）时逐 px 收小
      (set! HF (fit_px "TSP | 距离:8888.8 | 代数:888888" (- SW (* 2 (u 2))) PM))
      (set! HY (maxi 0 (Math.floor (/ (- BAR_H IM) 2.0))))
      (set! CLX (u 4))
      (set! CLY (+ CURVE_TOP (u 2)))
      ;; 地图坐标跟 MX/MY/MS 走
      (init-screen)
      (diag_layout)
    }))

;; 宿主 app/evolution.scm 交付两条栏高（它统一现算 1.6 × 中号行高）
(define set_layout
  (lambda (bar tab)
    {
      (set! BAR_H (maxi (rnd bar) 1))
      (set! TAB_H (maxi (rnd tab) 1))
      (layout)
    }))

;; 诊断行（e2e 探针据此断言版面；每次 layout 一条）
(define diag_layout
  (lambda () {
    (display "[tsp] layout screen=") (display SW) (display "x") (display SH)
    (display " k=") (display (Math.to_fixed K 3))
    (display " sc=") (display (Math.to_fixed SC 3))
    (display " pm=") (display PM)
    (display " lh=") (display LM)
    (display " im=") (display IM)
    (display " barh=") (display BAR_H)
    (display " tabh=") (display TAB_H)
    (display " curve=") (display CURVE_TOP) (display ",") (display CURVE_H)
    (display " map=") (display MX) (display ",") (display MY)
    (display ",") (display MW) (display ",") (display MH)
    (display " ms=") (display MS)
    (display " hf=") (display HF)
    (display " hy=") (display HY)
    (display " mfs=") (display MFS)
    (display " cls=") (display CLX) (display ",") (display CLY)
    (newline) }))

;; 本页需要的单帧时间片（宿主切到本页时调 (App.set_timeslice budget)）。
;; 一拍 = 一代（演化 ≈2ms + 整屏绘制 ≈1ms + 输入检查 ≈1ms）；取 300000 仍有数倍
;; 余量，宿主把该值夹在默认值（312500）的 1/10 ~ 4 倍之间。
(define budget 300000)

;; ---- 状态 ------------------------------------------------------------------
;; 种群是"个体列表的列表"：个体 = 长度 N 的基因列表。要点：
;;   · 个体列表一旦出生就**不再原地修改**（变异走 copy-on-write），因此种群里的
;;     槽位可以直接存父代个体的**引用**——"复制一个个体"就是 set_item! 一个槽位
;;     （3 条指令），而不是逐元素拷贝（68 条指令）；
;;   · 每个个体配一个已知的回路长度，选择/排名不再需要重新评估（增量适应度）。
;; 空表一律 (cdr '(0)) 现造：'() 字面量是模块级静态槽，push 进去会污染后续复用。

(define pop (cdr '(0)))        ; 当代种群（POP 个个体）
(define nextpop (cdr '(0)))    ; 下一代种群（POP 个个体）
(define lenv (cdr '(0)))       ; 各代个体的回路长度（POP）
(define nextlen (cdr '(0)))
(define fitv (cdr '(0)))       ; 各代个体的适应度 = N/长度（POP）
(define nextfit (cdr '(0)))
(define cum (cdr '(0)))        ; 适应度的累积分布（POP，未归一化）
(define used (cdr '(0)))       ; OX 占位标记（N）：存"本轮编号"，免每轮复位
(define history (cdr '(0)))    ; 历史最优距离（HIST，环形）
(define cost (cdr '(0)))       ; 内部边代价矩阵（N×N 扁平；含 C 版的偏好/排除偏移）
(define dist (cdr '(0)))       ; 纯欧氏距离矩阵（N×N 扁平；收尾边专用，见 path-len）
(define tmpl (cdr '(0)))       ; N 个 -1 的模板（交叉子代"待填"的种子，廉价复制）
(define seq (cdr '(0)))        ; (0 1 … N-1) 模板（初始种群的种子）
(define cx (cdr '(0)))         ; 城市屏幕坐标（浮点，N）
(define cy (cdr '(0)))

(define gen 0)                 ; 代数
(define hist-n 0)              ; 已记录的历史点数（可超过 HIST）
(define total-fit 1.0)         ; 当代适应度总和
(define best-id 0)             ; 当代最优个体的槽位（精英保留 → 恒为 0）
(define best-len 0.0)          ; 当代最优回路的长度
(define xid 0)                 ; 交叉轮次编号（OX 的 used 标记用）

;; ---- 小工具 ----------------------------------------------------------------

;; 从 [0,n) 取一个随机整数（浮点形式；本解释器的列表索引接受整数型浮点）
(define rnd-int
  (lambda (n) (Math.floor (* (Math.random) n))))

;; 新建长度为 n、元素全为 v 的列表
(define make-fill
  (lambda (n v) {
    (define l (cdr '(0)))
    (define i 0)
    (while (< i n) { (push l v) (set! i (+ i 1)) })
    l
  }))

;; (0 1 … n-1) 序列（初始种群的种子）
(define make-seq
  (lambda (n) {
    (define l (cdr '(0)))
    (define i 0)
    (while (< i n) { (push l i) (set! i (+ i 1)) })
    l
  }))

;; 基因列表整表复制：本解释器的 cdr/cons 是 C 层复制，3 条指令搞定；
;; 逐元素 get_item/set_item! 要 68 条（实测差 ~10 倍）。非空列表专用。
(define copy-list
  (lambda (lst) (cons (get_item lst 0) (cdr lst))))

;; 一位小数，等价 printf "%.1f"。
;; **不能**直接 String.atom_to_string 一个浮点数：wasm32 的浮点尾数只有约 19 位，
;; 267.3 会打成 "267.29999"（见 doc/AGENTS.md 的踩坑记录）。故先放大十倍取整，
;; 再拆成整数段与小数段分别转字符串。
(define fmt1
  (lambda (v) {
    (define q (Math.round (* 10.0 v)))
    (define ip (Math.floor (/ q 10.0)))
    (define fp (- q (* ip 10.0)))
    (String.concat (String.atom_to_string ip)
      (String.concat "." (String.atom_to_string fp)))
  }))

;; ---- 初始化：屏幕投影 / 代价矩阵 -------------------------------------------

;; 经纬度 → 屏幕坐标（与 C 版 tsp_lonlat_to_screen_f 同一投影，只是多乘一次 MS）
;; 先算**逻辑坐标**（0..319 × 0..177，与原 App 逐像素同构），再乘整数倍 MS 并加上
;; 地图原点 (MX,MY)。左右各留 6px、上不留下边留 1px 的钳位同样按逻辑坐标做。
(define init-screen
  (lambda () {
    (define i 0)
    (define lon 0.0)
    (define lat 0.0)
    (define px 0.0)
    (define py 0.0)
    (set! cx (cdr '(0)))
    (set! cy (cdr '(0)))
    (while (< i N) {
      (set! lon (get_item city-ll (* i 2)))
      (set! lat (get_item city-ll (+ (* i 2) 1)))
      (set! px (+ 6.0 (/ (* (- lon 85.0) (- MAP_LW 12.0)) 45.0)))
      (set! py (/ (* (- 48.0 lat) MAP_LH) 30.0))
      (if (< px 0.0) (set! px 0.0) #f)
      (if (> px (- MAP_LW 7.0)) (set! px (- MAP_LW 7.0)) #f)
      (if (< py 0.0) (set! py 0.0) #f)
      (if (> py (- MAP_LH 1.0)) (set! py (- MAP_LH 1.0)) #f)
      (push cx (+ MX (Math.floor (* px MS))))
      (push cy (+ MY (Math.floor (* py MS))))
      (set! i (+ i 1))
    })
  }))

;; 代价矩阵（逐条复刻 C 版 tsp_path_length）：
;;   · cost[i*N+j] 用于**内部边**：命中偏好对（乌市-拉萨、乌市-西宁）时只给 -0.1，
;;     命中排除对（乌市-哈市）时只给 100000，**都不累加真实距离**——这是 C 版
;;     if/else 链的原样语义（距离项被整段跳过了），照抄才能让顶栏距离与 C 版一致；
;;   · dist[i*N+j] 是纯欧氏距离，供**收尾边**使用：C 版最后一条边
;;     path[0]→path[N-1] 恒用 tsp_distance，不走上面的偏好/排除判断。
(define init-cost
  (lambda () {
    (define i 0)
    (define j 0)
    (define dx 0.0)
    (define dy 0.0)
    (define d 0.0)
    (define c 0.0)
    (define cm (cdr '(0)))
    (define dm (cdr '(0)))
    (while (< i N) {
      (set! j 0)
      (while (< j N) {
        (set! dx (- (get_item city-ll (* i 2)) (get_item city-ll (* j 2))))
        (set! dy (- (get_item city-ll (+ (* i 2) 1))
                    (get_item city-ll (+ (* j 2) 1))))
        (set! d (Math.sqrt (+ (* dx dx) (* dy dy))))
        (push dm d)
        (cond ((and (== i 5) (== j 4)) (set! c -0.1))
              ((and (== i 4) (== j 5)) (set! c -0.1))
              ((and (== i 5) (== j 14)) (set! c -0.1))
              ((and (== i 14) (== j 5)) (set! c -0.1))
              ((and (== i 5) (== j 9)) (set! c 100000.0))
              ((and (== i 9) (== j 5)) (set! c 100000.0))
              (else (set! c d)))
        (push cm c)
        (set! j (+ j 1))
      })
      (set! i (+ i 1))
    })
    (set! cost cm)
    (set! dist dm)
  }))

;; ---- 回路长度：34 条内部边 + 1 条收尾边（与 C 版 tsp_path_length 逐项一致）----
;; 内部边查 cost（带偏好/排除偏移），**收尾边查 dist**（纯欧氏距离）。
;; 只在交叉子代出生时调用。
(define path-len
  (lambda (ind) {
    (define cm cost)
    (define dm dist)
    (define j 1)
    (define first (get_item ind 0))
    (define a first)
    (define b 0)
    (define ln 0.0)
    (while (< j N) {
      (set! b (get_item ind j))
      (set! ln (+ ln (get_item cm (+ (* a N) b))))
      (set! a b)
      (set! j (+ j 1))
    })
    (+ ln (get_item dm (+ (* first N) a)))
  }))

;; ---- 初始化：随机种群（同时算出每个个体的长度与适应度） --------------------
(define build-pop
  (lambda () {
    (define p (cdr '(0)))
    (define l (cdr '(0)))
    (define f (cdr '(0)))
    (define i 0)
    (define j 0)
    (define k 0)
    (define t 0)
    (define ind (cdr '(0)))
    (define ln 0.0)
    (while (< i POP) {
      (set! ind (copy-list seq))
      (set! j (- N 1))
      (while (> j 0) {
        (set! k (rnd-int (+ j 1)))
        (set! t (get_item ind j))
        (set_item! ind j (get_item ind k))
        (set_item! ind k t)
        (set! j (- j 1))
      })
      (set! ln (path-len ind))
      (push p ind)
      (push l ln)
      (push f (/ N ln))
      (set! i (+ i 1))
    })
    (set! pop p)
    (set! lenv l)
    (set! fitv f)
  }))

;; ---- 每代一次：找最优个体 + 累积分布（增量适应度，不再重新评估） -----------
;; 最优判定用 `>=`（平局取**最后一个**），与 C 版 tsp_eden_evaluate 的
;; `if (fit >= max_value)` 一致；best-id 只在本代用，下一代绘制时它恰好是
;; 「旧代 best_id 索引新代种群」的下标（与 C 版同一手法，见 draw-map）。
(define scan
  (lambda () {
    (define fv fitv)
    (define i 0)
    (define c 0.0)
    (define bestf -1.0e30)
    (define besti 0)
    (define v 0.0)
    (set! i 0)
    (while (< i POP) {
      (set! v (get_item fv i))
      (set! c (+ c v))
      (set_item! cum i c)
      (if (>= v bestf) {
            (set! bestf v)
            (set! besti i)
          }
          #f)
      (set! i (+ i 1))
    })
    (set! total-fit c)
    (set! best-id besti)
    (set! best-len (get_item lenv besti))
  }))

;; ---- 轮盘赌选择（在累积分布上二分，返回被选中的个体下标） ------------------
(define roulette
  (lambda () {
    (define ptr (* (Math.random) total-fit))
    (define lo 0)
    (define hi (- POP 1))
    (define mid 0.0)
    (while (< lo hi) {
      (set! mid (Math.floor (/ (+ lo hi) 2)))
      (if (<= (get_item cum mid) ptr)
          (set! lo (+ mid 1))
          (set! hi mid))
    })
    lo
  }))

;; ---- 顺序交叉（OX）：返回新个体 = a 的一段连续基因 + b 的其余基因按原顺序 ----
;; used 里存"本轮编号"而不是 1/0，于是每轮无需复位（省 N 次 set_item!）。
(define make-crossover
  (lambda (ia ib) {
    (define pa (get_item pop ia))
    (define pb (get_item pop ib))
    (define ch (copy-list tmpl))
    (define q1 (rnd-int N))
    (define q2 (rnd-int N))
    (define lo (if (< q1 q2) q1 q2))
    (define hi (if (< q1 q2) q2 q1))
    (define i 0)
    (define bi 0)
    (define gv 0)
    (set! xid (+ xid 1))
    ;; 1) 保留 a 的 [lo,hi] 段
    (set! i lo)
    (while (<= i hi) {
      (set! gv (get_item pa i))
      (set_item! ch i gv)
      (set_item! used gv xid)
      (set! i (+ i 1))
    })
    ;; 2) 其余位置按 b 的顺序填入未被占用的城市
    (set! bi 0)
    (set! i 0)
    (while (< i N) {
      (if (== -1 (get_item ch i))
          {
            (while (== xid (get_item used (get_item pb bi)))
              (set! bi (+ bi 1)))
            (set! gv (get_item pb bi))
            (set_item! ch i gv)
            (set_item! used gv xid)
            (set! bi (+ bi 1))
          }
          #f)
      (set! i (+ i 1))
    })
    ch
  }))

;; ---- 逆转变异（原地反转一段，返回新的回路长度） ----------------------------
;; 段内边集合反转后不变，只有**两条边界边**被替换：(prev,a)(b,nxt) → (prev,b)(a,nxt)；
;; 若反转段贴到排列两端，还会动到**收尾边** path[0]→path[N-1]（C 版那条边永远用
;; 纯距离 dist，不走 cost）——四种情形分别算：
;;   lo>0        ：内部边 (prev,a) → (prev,b)
;;   hi<N-1      ：内部边 (b,nxt)  → (a,nxt)
;;   lo==0       ：收尾边 (a,last) → (b,last)
;;   hi==N-1     ：收尾边 (first,b) → (first,a)
;; 于是长度只需几次查表求差，不必重扫 34 条边。
(define invert-mutate
  (lambda (ch ln) {
    (define cm cost)
    (define dm dist)
    (define q1 (rnd-int N))
    (define q2 (rnd-int N))
    (define lo (if (< q1 q2) q1 q2))
    (define hi (if (< q1 q2) q2 q1))
    (define p 0)
    (define q 0)
    (define a 0)
    (define b 0)
    (define t 0)
    (define d 0.0)
    (cond ((>= lo hi) ln)                       ; 空段 / 单点：不动
          ((and (== lo 0) (== hi (- N 1))) ln)  ; 整条回路反转：边集合不变
          (else {
            (set! a (get_item ch lo))
            (set! b (get_item ch hi))
            (set! d 0.0)
            (if (> lo 0) {
                  (set! p (get_item ch (- lo 1)))
                  (set! d (- (+ d (get_item cm (+ (* p N) b)))
                             (get_item cm (+ (* p N) a))))
                }
                #f)
            (if (< hi (- N 1)) {
                  (set! q (get_item ch (+ hi 1)))
                  (set! d (- (+ d (get_item cm (+ (* a N) q)))
                             (get_item cm (+ (* b N) q))))
                }
                #f)
            (if (== lo 0) {
                  (set! q (get_item ch (- N 1)))
                  (set! d (- (+ d (get_item dm (+ (* b N) q)))
                             (get_item dm (+ (* a N) q))))
                }
                #f)
            (if (== hi (- N 1)) {
                  (set! p (get_item ch 0))
                  (set! d (- (+ d (get_item dm (+ (* p N) a)))
                             (get_item dm (+ (* p N) b))))
                }
                #f)
            (while (< lo hi) {
              (set! t (get_item ch lo))
              (set_item! ch lo (get_item ch hi))
              (set_item! ch hi t)
              (set! lo (+ lo 1))
              (set! hi (- hi 1))
            })
            (+ ln d)
          }))
  }))

;; ---- 记录当代最优距离（环形缓冲） ------------------------------------------
(define record
  (lambda () {
    (set_item! history (mod hist-n HIST) best-len)
    (set! hist-n (+ hist-n 1))
  }))

;; ---- 演化一代：选代/交叉/变异/精英 → 翻页 -----------------------------------
(define evolve
  (lambda () {
    (define nb 1)
    (define p1 0)
    (define p2 0)
    (define ch (cdr '(0)))
    (define ln 0.0)
    (define nx nextpop)
    (define nl nextlen)
    (define nf nextfit)
    (define t (cdr '(0)))
    (scan)
    (record)
    ;; 精英保留：当代最优原样进下一代 0 号位（存的是**引用**，零拷贝）
    (set_item! nx 0 (get_item pop best-id))
    (set_item! nl 0 (get_item lenv best-id))
    (set_item! nf 0 (get_item fitv best-id))
    (while (< nb POP) {
      (set! p1 (roulette))
      (if (<= (Math.random) P-CROSS)
          {
            (set! p2 (roulette))
            (set! ch (make-crossover p1 p2))
            (set! ln (path-len ch))
          }
          {
            ;; 无交叉 = 父代个体的引用（个体出生后不再原地改，故可安全共享）
            (set! ch (get_item pop p1))
            (set! ln (get_item lenv p1))
          })
      (if (<= (Math.random) P-MUT)
          {
            ;; 变异走 copy-on-write：先整表复制，再原地反转并增量更新长度
            (set! ch (copy-list ch))
            (set! ln (invert-mutate ch ln))
          }
          #f)
      (set_item! nx nb ch)
      (set_item! nl nb ln)
      (set_item! nf nb (/ N ln))
      (set! nb (+ nb 1))
    })
    (set! t pop)
    (set! pop nx)
    (set! nextpop t)
    (set! t lenv)
    (set! lenv nl)
    (set! nextlen t)
    (set! t fitv)
    (set! fitv nf)
    (set! nextfit t)
    ;; **best-id 故意保留**（不清 0）：它来自上一代种群的评估，新一代同一槽位
    ;; 是轮盘赌子代 —— 绘制时就用它索引新种群，与 C 版逐帧“画一个瞬时个体”一致。
    (set! gen (+ gen 1))
  }))

;; ---- 重新撒种：从第 0 代重开（C 版的 D/Enter 键） ---------------------------
(define reset
  (lambda () {
    (set! gen 0)
    (set! hist-n 0)
    (set! best-len 0.0)
    (set! best-id 0)
    (build-pop)
    (set! nextpop (make-fill POP 0))
    (set! nextlen (make-fill POP 0.0))
    (set! nextfit (make-fill POP 0.0))
  }))

;; ============================================================================
;; 绘制
;; ============================================================================

;; 顶栏：深灰底 + 中号白字（字模与位置同 C 版；C 版用的是 graphics.c 的
;; 12px 二值点阵 gfx_draw_textline，本 App 改用抗锯齿字模以与其余 App 一致）。
;; 字号显式给（(Gfx.draw_text_px)，不碰 (Gfx.set_font) 的进程级单例），
;; 纵向按**墨迹盒**居中：draw_text_px 的 y 就是墨迹顶，HY = (栏高 − 墨高)/2。
(define draw-header
  (lambda () {
    (Gfx.fill_rect 0 0 SW BAR_H 39 39 39)
    (Gfx.draw_text_px HF
      (String.concat "TSP | 距离:"
        (String.concat (fmt1 best-len)
          (String.concat " | 代数:" (String.atom_to_string gen))))
      (u 2) HY 255 255 255)
  }))

;; 地图：城市点（青 0,255,255）→ 城市名（超小字体）→ 最优回路（抗锯齿黄线
;; 255,255,0，加色模式：黑底上即纯黄；压过青点时相加成白色高光）
;; 绘制顺序与 C 版一致：路径画在标签之上。
;; **画的是哪个个体**：与 C 版一致——上一代评估得到的 best-id 去索引**新一代**
;; 种群（该槽位是轮盘赌子代）。因此回路每帧都在小幅变化（"瞬时个体"），
;; 而不是长时间纹丝不动的当代最优。
(define draw-map
  (lambda () {
    (define ind (get_item pop best-id))
    (define i 0)
    (define a 0)
    (define c 0)
    ;; 城市点半径 2px × MS（原 2px）；标签偏移 3px × MS；回路线宽 1.0 × MS
    (while (< i N) {
      (Gfx.fill_circle (get_item cx i) (get_item cy i) MR 0 255 255)
      (set! i (+ i 1))
    })
    (set! i 0)
    (while (< i N) {
      ;; 半透明白（C 版 mode=127）→ 黑底上等价于中灰；用超小字体库绘制
      ;; （3×5 字模要整数倍放大，故用 MFS；偏移仍按浮点 MS 缩放后取整）
      (MF.draw_s (get_item city-name i)
                 (rnd (+ (get_item cx i) (* 3.0 MS)))
                 (rnd (+ (get_item cy i) (* 3.0 MS)))
                 127 127 127 MFS)
      (set! i (+ i 1))
    })
    (set! i 1)
    (while (< i N) {
      (set! a (get_item ind (- i 1)))
      (set! c (get_item ind i))
      (Gfx.draw_line_aa (get_item cx a) (get_item cy a)
                        (get_item cx c) (get_item cy c) MWID 255 255 0)
      (set! i (+ i 1))
    })
    (set! a (get_item ind (- N 1)))
    (set! c (get_item ind 0))
    (Gfx.draw_line_aa (get_item cx a) (get_item cy a)
                      (get_item cx c) (get_item cy c) MWID 255 255 0)
    ;; 左下角操作提示（地图西南角没有城市，正好空着；贴着地图块左下角）
    (MF.draw_s "TAP=NEW"
               (rnd (+ MX (* 6.0 MS))) (rnd (+ MY (- MH (* 12.0 MS))))
               96 96 96 MFS)
  }))

;; 距离曲线：最近 HIST 代的最优路径长度（绿折线）+ 当前值（超小字体白字）
;; **抽稀**：窗口满时每隔 kmax 个点取一个（目标 ≤100 段）。AA 线是本地库调用
;; （~5µs/次）加每段十几次 VM 运算（~2µs），300 段就要 2ms+；抽到 100 段后
;; ~0.8ms，而 22px 高的趋势线肉眼无差别。
;; 纵轴自适应时 y 必落在 [CURVE_TOP, CURVE_TOP+CURVE_H-1] 内（hmin/hmax 就取自
;; 同一批数据），故不必逐段钳位——省掉每段 4 次比较。
(define draw-curve
  (lambda () {
    (define valid (if (< hist-n HIST) hist-n HIST))
    (define start (if (<= hist-n HIST) 0 (mod hist-n HIST)))
    (define kmax (if (> valid 100) (+ 1 (Math.floor (/ (- valid 1) 100))) 1))
    (define hs history)
    (define hmin 1.0e30)
    (define hmax 0.0)
    (define i 0)
    (define v 0.0)
    (define x0 0.0)
    (define y0 0.0)
    (define x1 0.0)
    (define y1 0.0)
    (define xs 1.0)
    (define ys 1.0)
    (Gfx.fill_rect 0 CURVE_TOP SW CURVE_H 20 20 20)
    (if (> valid 0)
        {
          ;; 纵轴自适应：取窗口内的最小/最大值（C 版同）
          (set! i 0)
          (while (< i valid) {
            (set! v (get_item hs (mod (+ start i) HIST)))
            (if (< v hmin) (set! hmin v) #f)
            (if (> v hmax) (set! hmax v) #f)
            (set! i (+ i 1))
          })
          (if (<= hmax hmin) (set! hmax (+ hmin 1.0)) #f)
          (if (> valid 1)
              {
                (set! xs (/ SW (- valid 1)))
                (set! ys (/ (- CURVE_H 1) (- hmax hmin)))
                (set! i 0)
                (while (< i valid) {
                  (set! x0 (* i xs))
                  (set! y0 (+ CURVE_TOP (* (- hmax (get_item hs (mod (+ start i) HIST))) ys)))
                  (set! x1 (+ x0 (* kmax xs)))
                  (set! y1 (+ CURVE_TOP (* (- hmax (get_item hs (mod (+ start (+ i kmax)) HIST))) ys)))
                  (Gfx.draw_line_aa x0 y0 x1 y1 MWID 0 255 0)
                  (set! i (+ i kmax))
                })
              }
              #f)
          (MF.draw_s (fmt1 best-len) CLX CLY 255 255 255 MFS)
        }
        #f)
  }))

;; 整屏重绘（不含推屏）
(define draw
  (lambda () {
    (Gfx.clear)
    (draw-header)
    (draw-map)
    (draw-curve)
    (set! dirty 1)          ; 告诉宿主"画面变了，需要重画页签栏 + 推屏"
  }))

;; 本拍是否画过（读后清零）。宿主据此决定要不要重画页签栏并推屏——本页每拍都画，
;; 所以恒为 1；与 evo_genetic.scm 的同名入口同一契约（那边是每 DRAW_EVERY 代才置 1）。
(define take_dirty
  (lambda () {
    (define d dirty)
    (set! dirty 0)
    d}))

;; ============================================================================
;; 交互与主循环
;; ============================================================================

;; 是否有"重新演化"请求：实体键盘 Enter（由宿主 App 经 feed_key 转发，见文件末尾
;; 的 restart-req 标志），或点在地图块里（触屏，本库自己采样）。命中范围就是地图的
;; 实际矩形（居中后左右可能留黑边：那部分不算）。
;; 落在页签栏/「退出」按钮上的那一次按下/松开已被宿主吞掉，不会误触发重开。
(define restart-requested
  (lambda () {
    (define hit 0)
    (define tx 0)
    (define ty 0)
    (if (== restart-req 1) { (set! restart-req 0) (set! hit 1) } #f)
    (if (Touch.is_available)
        {
          (if (Touch.take_press)
              {
                (set! tx (Touch.x))
                (set! ty (Touch.y))
                (if (and (and (>= tx MX) (< tx (+ MX MW)))
                         (and (>= ty MY) (< ty (+ MY MH))))
                    (set! hit 1)
                    #f)
              }
              #f)
          (Touch.take_release)
        }
        #f)
    hit
  }))

;; 每拍一步：重开（如请求）→ **演化一代** → 整屏重绘。
;; 推屏与时间片由宿主 App 负责（宿主每拍画完页签栏后 (Gfx.refresh)）。
;;
;; **一拍只演一代**（与 C 版 ui_app_tsp_refresh 的逐帧节奏一致）：宿主每轮事件
;; 循环只触发一个定时器回调 = 每帧一拍，于是"代"与"帧"一一对应（60Hz 屏 =
;; 60 代/秒），画面呈现的永远是**这一代的瞬时状态**，不会因一拍跑多代而跳过
;; 中间状态。单拍成本实测 ≈4ms（3~5ms：演化 ≈2ms + 整屏绘制 ≈1ms + 输入检查
;; ≈1ms），60Hz/120Hz 帧预算内都留足余量（见文件头第 6 条）。
(define tick
  (lambda () {
    ;; 退出按钮/返回请求由宿主 App 每拍 (EX.check)；本库不碰
    (if (== (restart-requested) 1)
        { (display "TSP restart") (newline)   ; 诊断行（e2e 断言"点地图/Enter 重开"生效）
          (reset) }
        #f)
    (evolve)
    (draw)
  }))

;; 键盘：宿主 App 把本拍未消费的按下沿逐个转发进来（见 app/evolution.scm 的
;; read_key）。只认 Enter（13 = NANO_KEY_enter）= 重新撒种，与 C 版 D/Enter 同义。
(define restart-req 0)
(define dirty 1)             ; 画面脏标记（见 take_dirty）
(define feed_key
  (lambda (k)
    (if (== k 13) (set! restart-req 1) #f)))

;; 已演化代数（宿主切页时打诊断行，e2e 据此断言"切页不重置状态"）
(define steps
  (lambda () gen))

;; ---- 启动（由宿主 App 调一次）-----------------------------------------------
;; 时间片由宿主按 (budget) 申请（**按最坏一拍 ×1.3 设**，不要按上限给）：
;; 时间片是解释器唯一的让出点——给少了这一拍会被抢占、跨两帧才画完（画面顿，见
;; doc/AGENTS.md 2026-11-14 踩坑 2），给多了则一拍万一超时就独占主线程很久才让出
;; （直接掉帧）。本版一拍只演一代（≈50k 条 VM 指令），budget=300000 有 6 倍余量。
(define init
  (lambda () {
    (layout)                     ; 现算版面（幂等；宿主通常已通过 set_layout 调过一次）
    (init-cost)
    (set! tmpl (make-fill N -1))
    (set! seq (make-seq N))
    (set! cum (make-fill POP 0.0))
    (set! used (make-fill N 0))
    (set! history (make-fill HIST 0.0))
    (init-screen)
    (reset)
    (evolve)
    (draw)
  }))

;; ---- 本库作为库被 import 时**不做任何事**（不装定时器、不刷屏、不初始化）----
;;   旧版独立 App 在这一行的位置是 (App.set_timeslice 300000) / 一串初始化语句 /
;;   (set! _timer (System.set_interval 1 tick)) / (EX.install)。现在这些职责全归
;;   宿主 app/evolution.scm。
