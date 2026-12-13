;@id=maze3d
;@title=三维迷宫
;@version=2026-12-12
;; ============================================================================
;; 三维迷宫（第一人称漫游）—— 灵机应用程序
;;
;; 灵感来自 Windows 95 的 "3D Maze" 屏保：以第一人称视角在迷宫里自动穿行，
;; 转过拐角时会看到新的走廊。这里同样不需要任何 3D 硬件——
;;
;; 渲染用经典的 **raycasting**（Wolfenstein 3D 那套）：
;;   视线平面 → 每列一条射线 → 用 DDA 步进网格找第一个墙格 → 墙高 = 焦距/垂直距离
;;   → 画一根竖条。距离越远越暗（雾），东西向与南北向墙面亮度不同（假光照），
;;   墙格颜色由格子坐标哈希决定（相邻墙块颜色不同，拐角一眼可见）。
;; 顶棚与地板用几条渐变横带打底，墙条覆盖其上。
;;
;; **相机投影只有一个基准比例**：焦距/画面高 = 160/224（320×240 基准重得的比值），
;; 相机平面半长由 PLANE = (W/2)/FOCAL 导出（见下方“相机投影”一节），因此横向/纵向
;; 放大率一致、像素是正方形；分辨率/宽高比变了，竖向构图仍与基准 1:1。
;; 另有一个“镜头半径” NEAR_DIST：墙高按 (pdist + NEAR_DIST) 投影，保证**任何时刻
;; 都不会被一整面墙遮死**（顶棚与地板恒有可见条带）——旧版 66° + 焦距钉死成画面高，
;; 走廊两侧 0.5 格外的墙投影高度达 448px（画面只有 224px），画面经常只剩一两块纯色墙
;;（同一座迷宫逐帧 A/B：旧版 15.8% 的帧前三色占比 ≥85%，改后 **0%**）。
;;
;; 自动漫游（本平台 Scheme App 暂无按键通道）：
;;   迷宫由"递归回溯"算法随机生成（保证连通、无环）；
;;   **路径由 A\* 预先算好**（曼哈顿启发式 + 线性扫描取最小 f），拿到格心序列后再
;;   逐个航点走过去——不是盲目游走，所以镜头沿着有目的性的路线推进。
;;   到达目标格后随机挑一个远端格重新规划，形成"一直在赶路"的观感。
;; 转向是**平缓**的：角速度 0.10 rad/拍（90° 要约 16 拍 ≈0.6 s），且转向未完成时
;;   按角度差压低前进速度；遇到需要掉头（角度差 > 2.4 rad）时更慢，像一点一点把
;;   车头掰过来，而不是瞬间甩头。
;; 左上角常驻**迷宫全图**（基准 3 像素/格）：墙、通路、A\* 规划路线、以及摄像机位置与
;; 朝向。
;;
;; 成本实测（host x86-64）：160 根竖条（每列 2 像素宽）× 平均 ~8 次 DDA 步进，
;; 单帧约 3~4 ms；定时器 40 ms/帧 → 约 10% CPU。浏览器 wasm32 约 15~20 fps。
;;
;; ---- 分辨率 / 字号适配（2026-12-12）---------------------------------------
;; 早期版本按 **320×240 固定分辨率 + 固定 12px 字模** 写死了全部几何（底栏 16、
;; 竖条 2px×160 根、焦距 160 = 屏宽一半、小地图 3px/格 @(4,4)、摄像机点 3×3、
;; 朝向线 7px、HUD 三段文字 x=4/150/220 @y=+2）。现在改成 **以 320×240 的版面
;; 比例为基准、由「画布尺寸 + 宿主语义字号」现算**：
;;   · 厚度/间距（竖条宽、小地图格、摄像机点、边距/细线）—— `u(n) = max(1, round(n×K))`，
;;     `K = min(max(min(W/320,H/240), 中号px/12), H/240)`（与其它已适配 App 同口径）；
;;   · 竖向「行量」（顶栏/底栏高）跟 **宿主中号字行高**：两条栏都是
;;     `max(round(1.6 × 行高), 「退出」按钮高)`，栏内文字按**墨迹盒**、按钮按矩形
;;     垂直居中（共用同一条中线）；
;;   · 3D 画面的**竖向构图**与基准 1:1（焦距 = 160/224 × 画面高），故顶棚/地板露出的
;;     比例、"永不被一面墙遮死"的性质在任何分辨率下都不变（横向视场角随宽高比自适应）；
;;   · 字号一律取宿主语义档位（中号），不再用 (Gfx.set_font) 的进程级单例。
;; 新增顶栏（标题 + 右上角「退出」按钮），3D 画面在两条栏之间，小地图贴在画面左上角。
;; 见 layout_init（启动一次 + 从后台/设置页返回时再算一次）。
;;
;; 书写约定（本解释器的坑，详见 app/turtle.scm 头部）：算术一律二元嵌套
;;（用 infer/tools/e2e/host/check_multi_operand.py 静态检查）；cond 子句只能带
;; 一个表达式且多子句编译失败；Math 库没有 min/max；括号与花括号都要数。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Diag)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 全局退出确认

;; ---- 版面（320×240 设计基准 → 任意分辨率 / 任意字号）-----------------------
;;
;; 量出来的相对比例（基准：320×240 + 中号 12px，行高 15 / 墨高 11；原版面是
;; 「3D 画面 224 高 + 底部信息带 16 高」，无顶栏）：
;;
;;   元素（基准 px）              相对度量                                  320×240 现值
;;   顶栏 ——（新增）              max(round(1.6 × 中号行高), 「退出」钮高)     24
;;   底栏（原 HUD 16）            同上（两条栏同高，需求）                     24
;;   3D 画面 224 高               屏高 − 两条栏（余量全给它）                  192
;;   竖条宽 2、160 根              COLPX = u(2)；NCOL = ⌈屏宽/COLPX⌉           2 / 160
;;   焦距 160（= 画面高 224 ×      FOCAL = round(160/224 × 画面高)（竖向构图     137
;;     0.7143）                   与基准 1:1）
;;   小地图 每格 3px @(4,4)         MMS = u(3)；外缘 u(4)；摄像机点 u(3)；      3 @(4,28)
;;     摄像机点 3×3、朝向线 7        朝向线 u(7)
;;   文字 12px 抗锯齿               中号语义档位 PM（栏内按墨迹盒垂直居中）     12
;;
;; 换算口径（与其它已适配 App 一致）：
;;   · SC = min(W/320, H/240)：右上角「退出」等**共用控件**的装饰缩放口径（exit.scm 自算）。
;;   · K = min(max(SC, 字号比), H/240)：本 App 的版面比例（厚度量一律 ×K）。
;;   · 竖向「行量」（两条栏高）跟**中号字体行高**；字号取宿主语义档位（中号）。
;;   · 一切屏幕 px 几何都在 (layout_init) 里定下来，draw_* 只读这些模块级变量。

(define DW 320.0)                 ; 设计基准宽
(define DH 240.0)                 ; 设计基准高
(define SW 320)                   ; 屏宽（layout_init 现测）
(define SH 240)                   ; 屏高
(define SC 1.0)                   ; min(SW/320, SH/240)：共用控件（EX）的缩放口径
(define K 1.0)                    ; 设计→屏幕比例（跟字号走，上限 SH/240）
(define PM 12)                    ; 中号有效字号（px）
(define LM 15)                    ; 中号行高（px）
(define IM 11)                    ; 中号墨高（px，CJK「中」的基线上高 + 下深）

;; 两条栏：高 = max(round(1.6 × 中号行高), 右上角「退出」按钮高)；两条栏同高
(define BAR_H 24)                 ; 栏高
(define TOP_H 24)                 ; 顶栏高（画面之上）
(define BOT_H 24)                 ; 底栏高（画面之下）
(define BOT_Y 216)                ; 底栏顶边（= SH − BOT_H，贴屏底）
(define VY 24)                    ; 3D 画面顶边（= TOP_H）
(define VH 192)                   ; 3D 画面高（= SH − TOP_H − BOT_H）

;; 竖条与小地图（小地图贴在画面内左上角）
(define COLPX 2)                  ; 每根竖条的像素宽
(define NCOL 160)                 ; 竖条根数
(define MMX 4)                    ; 小地图左缘
(define MMY 28)                   ; 小地图上缘（= VY + u(4)）
(define MMS 3)                    ; 小地图每格的像素
(define MMW 75)                   ; 小地图总宽（= MW × MMS，layout_init 现算）
(define MMH 57)                   ; 小地图总高（= MH × MMS）
(define MCAM 3)                   ; 摄像机点边长
(define MHD 7)                    ; 朝向线长

;; 栏内文字（字号/墨高/标题串都在 layout_init 里定）
(define TT_PX 12)                 ; 顶栏标题字号（放不下时逐 px 收小）
(define TT_INK 11)                ; 顶栏标题墨高（垂直居中用）
(define TT_X 4)                   ; 顶栏标题左缘
(define TT_X2 60)                 ; 主题名的左缘（= TT_X + 基名实测宽）
(define TT_SHOW 1)                ; 1 = 标题后面还能画出主题名
(define HS_PX 12)                 ; 底栏字号
(define HS_INK 11)                ; 底栏墨高

(define TICK_MS 40)
(define MAZE_TICKS 1600)          ; 走这么多拍后换一座迷宫

;; ---- 相机投影（竖向构图与 320×240 基准 1:1）------------------------------
;; 基准版面里焦距 160px、画面 224px（= 240 − 底栏 16），即 **FOCAL/画面高 = 160/224**。
;; 保持这个比值，墙面投影的竖高就恒等于基准版面的比例：走廊两侧墙永远占总高的
;; 同一份额，顶棚与地板的可见条带在任何分辨率/宽高比下都一致。焦距由画面高导出后，
;; 相机平面半长取 PLANE = (W/2)/FOCAL，使横向/纵向放大率一致（像素是正方形）。
;; 横向视场角随宽高比自适应（320×240 新版面约 99°），不再把 90° 当硬约束——
;; 屏幕不是 4:3（如 480×480）时，钉死纵向比横向更符合「观感一致」的要求。
(define FOCAL 137)                ; 焦距（px）：墙高 lh = FOCAL/(pdist + NEAR_DIST)
(define PLANE 1.17)               ; 相机平面半长（= (SW/2)/FOCAL）

;; 近墙投影距离的“镜头半径”。走廊只有 1 格宽，镜头恒在格心、离四壁 0.5 格，
;; 正视一面墙时投影高度 = FOCAL/0.5，远高于画面——于是“整面墙贴脸”把顶棚与地板
;; 全部挡死（满屏色块）。墙高改按 (pdist + NEAR_DIST) 投影，等价于摄像机不是一个点，
;; 而是离墙面留了一个镜头半径。
;; **最坏情况（保证永不满屏）**：pdist 是“沿视线轴的垂直距离”，
;; 当镜头斜 45° 对着墙角时它最小 —— pdist = 0.5·cos45° ≈ 0.354 格
;;（实测 238 帧最小值 0.355）。墙高上界 = FOCAL/(0.354+0.45) = 0.888 × 画面高
;; < 画面高：顶棚与地板恒有可见条带，任何时刻都不会被一整面墙遮死（这个性质与
;; 分辨率无关，因为 FOCAL 恒与画面高成正比）。NEAR_DIST 是世界单位（格），不随
;; 分辨率变。远处几乎无影响（3 格处墙高 46px vs 53px，差 13%，观感上察觉不到）。
(define NEAR_DIST 0.45)

;; ---- 小工具（本解释器没有 min/max/let；算术恒二元）--------------------------

(define mini (lambda (a b) (if (< a b) a b)))
(define maxi (lambda (a b) (if (> a b) a b)))
(define rndi (lambda (x) (Math.round x)))
;; 设计 px → 屏幕 px（厚度/间距/细线；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (maxi (rndi (* n K)) 1))))
;; 文本宽度（px）：交宿主按**该字号**实测（非基准档位下宿主可能切到比例字体）
(define twp (lambda (px s) (Gfx.text_width_px px s)))
;; 字模度量：行高 / 墨高（墨高 = CJK「中」的基线上高 + 基线下深）
(define line_h_of
  (lambda (px fb) {
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (maxi (rndi (get_item fi 2)) 1) fb) }))
(define ink_h_of
  (lambda (px fb) {
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
    (if (list? gm) (maxi (rndi (+ (get_item gm 1) (get_item gm 2))) 1) fb) }))
;; 栏内竖直居中：给墨高与栏高，返回**墨迹顶**（draw_text_px 的 y 就是墨迹顶）
(define vcen (lambda (ink barh) (maxi 0 (Math.floor (/ (- barh ink) 2.0)))))
;; 收字号：从 px 逐 1 收到实测宽 ≤ maxw（下限 8）
(define fit_px
  (lambda (px maxw s)
    (define p px)
    (while (and (> p 8) (> (twp p s) maxw)) { (set! p (- p 1)) })
    p))

;; 顶栏标题：基名固定，主题后缀由 theme_set 拼一次（不在每帧拼）
(define title_base "三维迷宫")
(define theme_suffix " · 浅色")

;; ---- 版面现算（启动一次；从后台/设置页返回时再算一次）----------------------

;; 由中号字号 px 推两条栏高与画面区（字号可在极端情况下被 layout_init 收小）
(define lay_metrics
  (lambda (px)
    {
      (set! PM px)
      (set! LM (line_h_of PM 15))
      (set! IM (ink_h_of PM 11))
      ;; 两条栏高 = round(1.6 × 中号行高)；下限是右上角「退出」按钮高（字号远大于
      ;; 分辨率档位时按钮会按字行高撑开，见 app/lib/exit.scm）
      (set! BAR_H (maxi (rndi (* 1.6 LM)) EX.btn_h))
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- SH BOT_H))
      (set! VY TOP_H)
      (set! VH (- (- SH TOP_H) BOT_H))
      #t }))

(define layout_init
  (lambda ()
    (define kx 0.0) (define ky 0.0) (define kf 0.0)
    (define pxm 12) (define pxl 16)
    (define maxw 0) (define est_l 0) (define est_r 0)
    {
      ;; ---- ① 屏尺寸 / 比例 / 有效字号 ----
      (set! SW (maxi (rndi (Gfx.width)) 1))
      (set! SH (maxi (rndi (Gfx.height)) 1))
      (set! kx (/ (* 1.0 SW) DW))
      (set! ky (/ (* 1.0 SH) DH))
      (set! SC (maxi (mini kx ky) 0.01))
      (set! pxm (maxi (rndi (Gfx.font_role_px 1)) 8))
      (set! pxl (maxi (rndi (Gfx.font_role_px 2)) 8))
      (if (< pxl pxm) (set! pxl pxm) #f)
      (set! kf (maxi (/ (* 1.0 pxm) 12.0) (/ (* 1.0 pxl) 16.0)))
      (set! K (mini (maxi (mini kx ky) kf) ky))
      (if (< K 0.35) (set! K 0.35) #f)

      ;; ---- ② 两条栏（先让 exit.scm 按当前字号重算按钮几何 → 拿到 EX.btn_h）----
      (EX.set_bar_h 0)
      (lay_metrics (mini pxm (maxi (rndi (* 12.0 K)) 8)))
      ;; 极端字号（如 320×240 + 中号 48px）：两条栏会把画面挤没 → 逐 px 收小中号
      ;; 字号，直到画面区至少还有 3 条栏高。
      (while (and (> PM 8) (< VH (* 3 BAR_H))) { (lay_metrics (- PM 1)) })

      ;; ---- ③ 竖条 / 焦距：竖向构图与 320×240 基准 1:1（焦距 = 160/224 × 画面高）----
      (set! COLPX (maxi (u 2) 1))
      (set! NCOL (maxi (rndi (+ (/ (* 1.0 SW) (+ COLPX 0.0)) 0.499)) 8))
      (set! FOCAL (maxi (rndi (* (/ 160.0 224.0) (+ VH 0.0))) 8))
      (set! PLANE (/ (* SW 0.5) (+ FOCAL 0.0)))

      ;; ---- ④ 小地图（贴着画面左上角，每格 u(3) px）----
      (set! MMS (maxi (u 3) 1))
      (set! MMX (u 4))
      (set! MMY (+ VY (u 4)))
      ;; 画面太矮时（极端字号）逐格收小，保证小地图不出画面、不压到底栏
      (while (and (> MMS 1) (> (+ MMY (* MH MMS)) (- BOT_Y (u 4))))
        { (set! MMS (- MMS 1)) })
      (set! MMW (* MW MMS))
      (set! MMH (* MH MMS))
      (set! MCAM (maxi (u 3) 1))
      (set! MHD (maxi (u 7) 2))

      ;; ---- ⑤ 栏内文字：中号字，放不下就收小（标题先舍主题名，再收字号）----
      (set! TT_X (u 4))
      (set! maxw (- (- SW (+ EX.btn_w EX.btn_margin)) (* 2 (u 4))))
      (set! TT_PX PM)
      (set! TT_SHOW 1)
      (if (> (+ (twp TT_PX title_base) (twp TT_PX theme_suffix)) maxw)
          { (set! TT_SHOW 0)
            (if (> (twp TT_PX title_base) maxw)
                { (set! TT_PX (fit_px TT_PX maxw title_base)) }
                #f) }
          #f)
      (set! TT_INK (ink_h_of TT_PX IM))
      (set! TT_X2 (+ TT_X (twp TT_PX title_base)))
      (set! HS_PX PM)
      (set! est_l (twp HS_PX "第888局"))
      (set! est_r (twp HS_PX "A* 888/888  888ms"))
      (while (and (> HS_PX 8) (> (+ (+ est_l est_r) (* 4 (u 4))) SW))
        { (set! HS_PX (- HS_PX 1))
          (set! est_l (twp HS_PX "第888局"))
          (set! est_r (twp HS_PX "A* 888/888  888ms")) })
      (set! HS_INK (ink_h_of HS_PX IM))

      ;; ---- ⑥ 右上角「退出」按钮在顶栏内垂直居中（热区也随这一步同步）----
      (EX.set_bar_h BAR_H)
      (diag_layout)
    }))

;; 诊断行（e2e 探针据此断言两条栏高与栏内居中；layout_init 每次一条）
(define diag_layout
  (lambda ()
    {
      (display "[maze3d] layout screen=") (display SW) (display "x") (display SH)
      (display " k=") (display (Math.to_fixed K 3))
      (display " sc=") (display (Math.to_fixed SC 3))
      (display " rolem=") (display (Gfx.font_role_px 1))
      (display " rolel=") (display (Gfx.font_role_px 2))
      (display " pm=") (display PM)
      (display " lhm=") (display LM)
      (display " im=") (display IM)
      (display " barh=") (display BAR_H)
      (display " top=") (display TOP_H)
      (display " bot=") (display BOT_H)
      (display " boty=") (display BOT_Y)
      (display " vy=") (display VY)
      (display " vh=") (display VH)
      (display " colpx=") (display COLPX)
      (display " ncol=") (display NCOL)
      (display " focal=") (display FOCAL)
      (display " plane=") (display (Math.to_fixed PLANE 3))
      (display " mmx=") (display MMX)
      (display " mmy=") (display MMY)
      (display " mms=") (display MMS)
      (display " mmw=") (display MMW)
      (display " mmh=") (display MMH)
      (display " mcam=") (display MCAM)
      (display " mhd=") (display MHD)
      (display " ttpx=") (display TT_PX)
      (display " ttink=") (display TT_INK)
      (display " ttshow=") (display TT_SHOW)
      (display " hspx=") (display HS_PX)
      (display " hsink=") (display HS_INK)
      (display " exw=") (display EX.btn_w)
      (display " exh=") (display EX.btn_h)
      (display " exm=") (display EX.btn_margin)
      (newline) }))

;; ---- 迷宫尺寸（格子数）-----------------------------------------------------

(define CW 12)                    ; 横向格子
(define CH 9)                     ; 纵向格子
(define MW (+ (* 2 CW) 1))        ; 地图宽（含墙）
(define MH (+ (* 2 CH) 1))        ; 地图高
(define MSIZE (* MW MH))

(define map (cons 0 (quote ())))  ; 1=墙 0=通路
(define visited (cons 0 (quote ())))

;; ---- 玩家状态 --------------------------------------------------------------

(define posx 1.5) (define posy 1.5)
(define ang 0.0)                  ; 当前朝向（弧度）
(define tang 0.0)                 ; 目标朝向（平滑转向用）
(define dirx 1.0) (define diry 0.0)
(define planex 0.0) (define planey 1.0)    ; 相机平面（长度 PLANE，方向垂直于朝向）
(define SPEED 0.075)              ; 每拍前进的格数
(define TURN_RATE 0.10)           ; 每拍转向弧度（平缓：90° 约 16 拍）

(define cellx 0) (define celly 0) ; 当前所在格（格子坐标，不是地图坐标）
(define tgtx 0) (define tgty 0)   ; 目标格
(define lastdx 0) (define lastdy 0) ; 上一步的格间方向（避免立刻回头）

(define maze_seed 0)
(define tick_no 0)
(define frame_ms 0)

;; ---- 随机数 ----------------------------------------------------------------

;; 用 Math.random（vendored 实现是 srand(time)+rand()，各宿主都有）。
;; 不用自建 LCG：乘法会超 27 位整数载荷，在 wasm32 / armv7 这类 32 位宿主上会溢出。
(define rnd (lambda () (Math.random)))

(define rnd_int
  (lambda (n)
    (define v 0)
    (set! v (Math.floor (* (rnd) (+ n 0.0))))
    (if (>= v n) { (set! v 0) })
    (if (< v 0) { (set! v 0) })
    v))

;; ---- 迷宫生成（递归回溯 + 显式栈）------------------------------------------

(define map_at
  (lambda (mx my) (get_item map (+ (* my MW) mx))))

(define map_set
  (lambda (mx my v) (set_item! map (+ (* my MW) mx) v)))

(define gen_maze
  (lambda ()
    (define i 0) (define x 0) (define y 0) (define stack (cons 0 (quote ())))
    (define cx 0) (define cy 0) (define n 0) (define tried 0) (define ok 0)
    (define nx 0) (define ny 0) (define dirs 0) (define d 0) (define pick 0)
    ;; 全填墙
    (set! i 0)
    (while (< i MSIZE) { (set_item! map i 1) (set_item! visited i 0) (set! i (+ i 1)) })
    (pop stack)
    ;; 从 (0,0) 开始
    (set! cx 0) (set! cy 0)
    (set_item! visited (+ (* cy CW) cx) 1)
    (map_set (+ (* 2 cx) 1) (+ (* 2 cy) 1) 0)
    (push stack cx) (push stack cy)
    (while (> (length stack) 0) {
      (set! cy (pop stack)) (set! cx (pop stack))
      ;; 收集未访问邻居（0=东 1=南 2=西 3=北）
      (set! dirs (cons 0 (quote ())))
      (pop dirs)
      (set! d 0)
      (while (< d 4) {
        (set! nx cx) (set! ny cy)
        (if (== d 0) { (set! nx (+ cx 1)) })
        (if (== d 1) { (set! ny (+ cy 1)) })
        (if (== d 2) { (set! nx (- cx 1)) })
        (if (== d 3) { (set! ny (- cy 1)) })
        (set! ok 0)
        (if (>= nx 0) { (if (< nx CW) { (if (>= ny 0) { (if (< ny CH) {
          (if (== (get_item visited (+ (* ny CW) nx)) 0) { (set! ok 1) }) }) }) }) })
        (if (== ok 1) { (push dirs d) })
        (set! d (+ d 1)) })
      (set! n (length dirs))
      (if (> n 0)
          {
            ;; 本格还有未访问邻居：把自己压回栈，再选一个邻居打通并前进
            (push stack cx) (push stack cy)
            (set! pick (rnd_int n))
            (set! d (get_item dirs pick))
            (set! nx cx) (set! ny cy)
            (if (== d 0) { (set! nx (+ cx 1)) })
            (if (== d 1) { (set! ny (+ cy 1)) })
            (if (== d 2) { (set! nx (- cx 1)) })
            (if (== d 3) { (set! ny (- cy 1)) })
            ;; 打通两格之间的墙
            (map_set (+ (+ (* 2 cx) 1) (- nx cx)) (+ (+ (* 2 cy) 1) (- ny cy)) 0)
            (map_set (+ (* 2 nx) 1) (+ (* 2 ny) 1) 0)
            (set_item! visited (+ (* ny CW) nx) 1)
            (push stack nx) (push stack ny) }
          {})
      (set! tried (+ tried 1)) })
    (pop stack)))

;; ---- 起始位置 --------------------------------------------------------------

(define reset_player
  (lambda ()
    (set! posx 1.5) (set! posy 1.5)
    (set! cellx 0) (set! celly 0)
    (set! tgtx 0) (set! tgty 0)
    (set! lastdx 0) (set! lastdy 0)
    (set! ang 0.0) (set! tang 0.0)
    (set! dirx 1.0) (set! diry 0.0)
    (set! planex 0.0) (set! planey PLANE)
    ;; 若东侧是墙就朝南
    (if (== (map_at 2 1) 1) { (set! ang 1.5708) (set! tang 1.5708)
                              (set! dirx 0.0) (set! diry 1.0)
                              (set! planex (- 0.0 PLANE)) (set! planey 0.0) })
    (set! tgtx cellx) (set! tgty celly)
    (plan_leg)
    (take_waypoint)))

;; ---- 朝向平滑过渡 ----------------------------------------------------------

(define apply_angle
  (lambda (a)
    (set! ang a)
    (set! dirx (Math.cos ang))
    (set! diry (Math.sin ang))
    (set! planex (* (- 0.0 (Math.sin ang)) PLANE))
    (set! planey (* (Math.cos ang) PLANE))))

(define turn_toward
  (lambda ()
    (define d 0.0) (define dd 0.0)
    (set! d (- tang ang))
    ;; 归一到 (-π, π]
    (while (> d 3.14159) { (set! d (- d 6.28318)) })
    (while (< d -3.14159) { (set! d (+ d 6.28318)) })
    (set! dd d)
    (if (> dd TURN_RATE) { (set! dd TURN_RATE) })
    (if (< dd (- 0.0 TURN_RATE)) { (set! dd (- 0.0 TURN_RATE)) })
    (if (> (Math.abs d) 0.001) { (apply_angle (+ ang dd)) })))

;; ---- 走到下一格 ------------------------------------------------------------

(define open_at
  (lambda (mx my)
    (define v 1)
    (if (>= mx 0) { (if (< mx MW) { (if (>= my 0) { (if (< my MH) {
      (set! v (map_at mx my)) }) }) }) })
    (if (== v 0) { 1 } { 0 })))

;; ---- A* 路径规划 -----------------------------------------------------------
;; 节点 = 格子 (cx,cy)，邻居 = 相邻且中间的墙已打通；代价 1（4 邻域），
;; 启发式 = 曼哈顿距离。规模只有 12×9=108 个节点，所以开表用普通列表 + 线性取最小，
;; 不必上二叉堆。

(define gs (cons 0 (quote ())))     ; g 值
(define fs (cons 0 (quote ())))     ; f 值
(define came (cons 0 (quote ())))   ; 父节点
(define inopen (cons 0 (quote ()))) ; 是否在开表中

(define astar_init
  (lambda ()
    (pop gs) (pop fs) (pop came) (pop inopen)
    (define k 0)
    (while (< k (* CW CH)) {
      (push gs 1e9) (push fs 1e9) (push came -1) (push inopen 0)
      (set! k (+ k 1)) })))

;; 两格之间是否连通（中间那道墙必须已被打通）
(define linked
  (lambda (ax ay bx by)
    (define wx 0) (define wy 0) (define v 1)
    (set! wx (+ (+ (* 2 ax) 1) (- bx ax)))
    (set! wy (+ (+ (* 2 ay) 1) (- by ay)))
    (if (>= wx 0) { (if (< wx MW) { (if (>= wy 0) { (if (< wy MH) {
      (set! v (map_at wx wy)) }) }) }) })
    (if (== v 0) { 1 } { 0 })))

(define hcost
  (lambda (a b)
    (define ax 0) (define ay 0) (define bx 0) (define by 0) (define d 0)
    (set! ax (mod a CW)) (set! ay (Math.floor (/ (+ a 0.0) (+ CW 0.0))))
    (set! bx (mod b CW)) (set! by (Math.floor (/ (+ b 0.0) (+ CW 0.0))))
    (set! d (+ (Math.abs (- ax bx)) (Math.abs (- ay by))))
    d))

;; 返回格心序列（列表，从当前格之后的第一格开始）
;; A* 的工作数组是模块级复用的 —— **每次搜索前必须整体重置**。
;; 不重置的话：上一轮留在开表里的节点 inopen 仍为 1（不会再入表），
;; g/f 也还是旧值（新路径不再更新），于是第二次及以后的搜索会直接失败、
;; 返回空路径 —— 表现就是"到了终点却停在原地、小地图上的目标点乱跳"。
(define astar_reset
  (lambda ()
    (define k 0)
    (set! k 0)
    (while (< k (* CW CH)) {
      (set_item! gs k 1e9)
      (set_item! fs k 1e9)
      (set_item! came k -1)
      (set_item! inopen k 0)
      (set! k (+ k 1)) })))

(define plan_path
  (lambda (sx sy gx gy)
    (define start 0) (define goal 0) (define open (cons 0 (quote ())))
    (define cur 0) (define best 0) (define bestf 0) (define found 0)
    (define n 0) (define i 0) (define c 0) (define cx 0) (define cy 0)
    (define nb 0) (define nx 0) (define ny 0) (define tg 0) (define tgv 0)
    (define path (cons 0 (quote ()))) (define rev (cons 0 (quote ())))
    (pop open) (pop path) (pop rev)
    (astar_reset)
    (set! start (Math.floor (+ (* sy CW) sx)))
    (set! goal (Math.floor (+ (* gy CW) gx)))
    (set_item! gs start 0)
    (set_item! fs start (hcost start goal))
    (push open start)
    (set_item! inopen start 1)
    (set! found 0)
    (set! i 0)
    (while (and (== found 0) (> (length open) 0) (< i 4000))
      {
        ;; 取 f 最小的节点
        (set! n (length open))
        (set! best 0) (set! bestf 1e9) (set! c 0)
        (while (< c n) {
          (set! cur (get_item open c))
          (if (< (get_item fs cur) bestf) { (set! bestf (get_item fs cur)) (set! best c) })
          (set! c (+ c 1)) })
        (set! cur (get_item open best))
        (set_item! inopen cur 0)
        ;; 从开表移除（末尾补位 + pop）
        (set! n (- n 1))
        (set_item! open best (get_item open n))
        (pop open)
        (if (== cur goal) { (set! found 1) }
            {
              (set! cx (Math.floor (mod cur CW)))
              (set! cy (Math.floor (/ (+ cur 0.0) (+ CW 0.0))))
              ;; 四个邻居
              (set! nb 0)
              (while (< nb 4) {
                (set! nx cx) (set! ny cy)
                (if (== nb 0) { (set! nx (+ cx 1)) })
                (if (== nb 1) { (set! ny (+ cy 1)) })
                (if (== nb 2) { (set! nx (- cx 1)) })
                (if (== nb 3) { (set! ny (- cy 1)) })
                (if (>= nx 0)
                    { (if (< nx CW)
                          { (if (>= ny 0)
                                { (if (< ny CH)
                                      {
                                        (if (== (linked cx cy nx ny) 1)
                                            {
                                              (set! tg (Math.floor (+ (* ny CW) nx)))
                                              (set! tgv (+ (get_item gs cur) 1))
                                              (if (< tgv (get_item gs tg))
                                                  {
                                                    (set_item! came tg cur)
                                                    (set_item! gs tg tgv)
                                                    (set_item! fs tg (+ tgv (hcost tg goal)))
                                                    (if (== (get_item inopen tg) 0)
                                                        { (push open tg) (set_item! inopen tg 1) }
                                                        {}) }
                                                  {}) }
                                            {}) }
                                      {}) }
                                {}) }
                          {}) }
                    {})
                (set! nb (+ nb 1)) }) })
        (set! i (+ i 1)) })
    ;; 回溯：从 goal 走回 start（不含 start），再反转成前进顺序
    (if (== found 1)
        {
          (set! cur goal)
          (while (> cur -1) { (push rev cur) (set! cur (get_item came cur)) })
          (pop rev)                      ; 去掉起点自身
          (while (> (length rev) 0) { (push path (pop rev)) }) }
        {})
    path))

(define path (cons 0 (quote ())))
(define path_i 0)
(define goalx 0) (define goaly 0)
(define plan_fail 0)             ; 连续规划失败次数（A* 找不到路时的兜底）
(define rounds 0)                ; 已完成局数
(define ticks_in_round 0)        ; 本局已走 tick 数（看门狗兜底）

(define plan_leg
  (lambda ()
    (define cand (cons 0 (quote ())))
    (define xx 0) (define yy 0) (define d 0) (define n 0) (define pick 0)
    (pop path)
    (pop cand)
    (set! path_i 0)
    ;; 目标：随机取一个"曼哈顿距离 ≥ 10"的格子（先列候选，保证一定能选到远处）
    (set! yy 0)
    (while (< yy CH) {
      (set! xx 0)
      (while (< xx CW) {
        (set! d (+ (Math.abs (- xx cellx)) (Math.abs (- yy celly))))
        (if (>= d 10) { (push cand (Math.floor (+ (* yy CW) xx))) })
        (set! xx (+ xx 1)) })
      (set! yy (+ yy 1)) })
    (set! n (length cand))
    (if (> n 0)
        {
          (set! pick (Math.floor (mod (rnd_int n) n)))
          (set! goalx (Math.floor (mod (get_item cand pick) CW)))
          (set! goaly (Math.floor (/ (+ (get_item cand pick) 0.0) (+ CW 0.0)))) }
        { (set! goalx (mod (+ cellx 6) CW))
          (set! goaly (mod (+ celly 4) CH)) })
    (set! path (plan_path cellx celly goalx goaly))
    (set! path_i 0)
    (if (== (length path) 0)
        { (set! plan_fail (+ plan_fail 1)) }
        { (set! plan_fail 0) })))

;; 一局结束（走到目标格）：换配色 → 生成新迷宫 → 重新出发
(define next_round
  (lambda ()
    (set! rounds (+ rounds 1))
    (set! maze_seed (+ maze_seed 1))
    (theme_set (Math.floor (mod maze_seed theme_count)))
    (gen_maze)
    (reset_player)
    (set! ticks_in_round 0)))

;; 取下一个航点（格心 + 目标朝向）
(define take_waypoint
  (lambda ()
    (define id 0)
    (if (>= path_i (length path))
        {
          ;; 航点走完：若正站在终点格上 → 开下一局；否则再规划一段
          (if (and (== cellx goalx) (== celly goaly))
              { (next_round) }
              { (plan_leg) }) }
        {})
    ;; 连续规划失败（理论上不该发生）→ 兜底换局，绝不卡死
    (if (>= plan_fail 3) { (set! plan_fail 0) (next_round) })
    (if (> (length path) 0)
        {
          (set! id (get_item path (Math.floor path_i)))
          (set! tgtx (Math.floor (mod id CW)))
          (set! tgty (Math.floor (/ (+ id 0.0) (+ CW 0.0))))
          (set! path_i (+ path_i 1))
          ;; 目标朝向
          (if (> tgtx cellx) { (set! tang 0.0) })
          (if (< tgtx cellx) { (set! tang 3.14159) })
          (if (> tgty celly) { (set! tang 1.5708) })
          (if (< tgty celly) { (set! tang -1.5708) }) }
        { (set! tgtx cellx) (set! tgty celly) })))

(define step_walk
  (lambda ()
    (define cx 0.0) (define cy 0.0) (define dvx 0.0) (define dvy 0.0) (define dl 0.0)
    (define sp 0.0) (define ad 0.0)
    (turn_toward)
    ;; 目标格心（地图连续坐标：格 (i,j) 的格心 = (2i+1.5, 2j+1.5)）
    (set! cx (+ (* (+ tgtx 0.0) 2.0) 1.5))
    (set! cy (+ (* (+ tgty 0.0) 2.0) 1.5))
    (set! dvx (- cx posx))
    (set! dvy (- cy posy))
    (set! dl (Math.sqrt (+ (* dvx dvx) (* dvy dvy))))
    ;; 转向没完成时压低速度；掉头（|角度差| 大）时压得更狠，像一点点掰车头
    (set! ad (Math.abs (- tang ang)))
    (set! sp (* SPEED 1.0))
    (if (> ad 1.2) { (set! sp (* SPEED 0.45)) })
    (if (> ad 2.4) { (set! sp (* SPEED 0.22)) })
    (if (> dl 1e-6)
        { (if (> dl sp)
              { (set! posx (+ posx (* (/ dvx dl) sp)))
                (set! posy (+ posy (* (/ dvy dl) sp))) }
              { (set! posx cx) (set! posy cy)
                (set! cellx tgtx) (set! celly tgty)
                (take_waypoint) }) }
        { (set! cellx tgtx) (set! celly tgty) (take_waypoint) })))

;; ---- 渲染 ------------------------------------------------------------------

(define draw_backdrop
  (lambda ()
    (define i 0) (define y0 0) (define y1 0) (define y2 0)
    (define half 0) (define f 0.0) (define r 0) (define g 0) (define b 0)
    (set! half (/ VH 2))
    ;; **分段边界必须先取整再用**：`/` 在本解释器里恒为浮点，若把浮点 y0/y1 直接交给
    ;; fill_rect，native 会各自截断——高度 (y1-y0) 截断后比 y 的差值小，于是每隔几段
    ;; 就漏掉一整行（黑线）。这里先 floor 到整数，再用 y1-y0 作为高度，保证首尾相接。
    ;; y 坐标全部是**画面内**的（0..VH），画到屏上时再加 VY 偏移。
    (set! i 0)
    (while (< i 10) {
      (set! y0 (Math.floor (/ (* i half) 10)))
      (set! y1 (Math.floor (/ (* (+ i 1) half) 10)))
      (set! f (/ (+ i 0.0) 9.0))
      (set! r (Math.floor (+ cAr (* (- cBr cAr) f))))
      (set! g (Math.floor (+ cAg (* (- cBg cAg) f))))
      (set! b (Math.floor (+ cAb (* (- cBb cAb) f))))
      (Gfx.fill_rect 0 (+ VY y0) SW (- y1 y0) r g b)
      (set! i (+ i 1)) })
    (set! i 0)
    (while (< i 10) {
      (set! y0 (Math.floor (+ half (/ (* i half) 10))))
      (set! y1 (Math.floor (+ half (/ (* (+ i 1) half) 10))))
      (set! f (/ (+ i 0.0) 9.0))
      (set! r (Math.floor (+ fAr (* (- fBr fAr) f))))
      (set! g (Math.floor (+ fAg (* (- fBg fAg) f))))
      (set! b (Math.floor (+ fAb (* (- fBb fAb) f))))
      (Gfx.fill_rect 0 (+ VY y0) SW (- y1 y0) r g b)
      (set! i (+ i 1)) })))

(define render
  (lambda ()
    (define col 0) (define camx 0.0) (define rdx 0.0) (define rdy 0.0)
    (define mx 0) (define my 0) (define ddx 0.0) (define ddy 0.0)
    (define sx 0.0) (define sy 0.0) (define stx 0) (define sty 0) (define side 0)
    (define hit 0) (define guard 0) (define pdist 0.0) (define lh 0.0)
    (define y0 0) (define y1 0) (define r 0) (define g 0) (define b 0)
    (define shade 0.0) (define base 0) (define hh 0)
    (define wallx 0.0) (define stripe 0) (define hm 0) (define hm2 0)
    (define CX 0.0) (define CY 0.0)
    (define x0 0) (define cw 0)
    (draw_backdrop)
    (set! CX (+ posx 0.0))
    (set! CY (+ posy 0.0))
    (set! col 0)
    (while (< col NCOL) {
      ;; 列中心在整个视场内的归一化位置 camx ∈ [-1, 1)（与基准 320×240 同一口径：
      ;; 第 col 根竖条覆盖 [col·COLPX, (col+1)·COLPX)，取它的中心）
      (set! camx (- (/ (* (+ col 0.5) 2.0) (+ NCOL 0.0)) 1.0))
      (set! rdx (+ dirx (* planex camx)))
      (set! rdy (+ diry (* planey camx)))
      (set! mx (Math.floor CX))
      (set! my (Math.floor CY))
      (if (== rdx 0.0) { (set! ddx 1e30) } { (set! ddx (Math.abs (/ 1.0 rdx))) })
      (if (== rdy 0.0) { (set! ddy 1e30) } { (set! ddy (Math.abs (/ 1.0 rdy))) })
      (if (< rdx 0.0)
          { (set! stx -1) (set! sx (* (- CX mx) ddx)) }
          { (set! stx 1) (set! sx (* (- (+ mx 1.0) CX) ddx)) })
      (if (< rdy 0.0)
          { (set! sty -1) (set! sy (* (- CY my) ddy)) }
          { (set! sty 1) (set! sy (* (- (+ my 1.0) CY) ddy)) })
      (set! hit 0) (set! side 0) (set! guard 0)
      (while (and (== hit 0) (< guard 40))
        {
          (if (< sx sy)
              { (set! sx (+ sx ddx)) (set! mx (+ mx stx)) (set! side 0) }
              { (set! sy (+ sy ddy)) (set! my (+ my sty)) (set! side 1) })
          (set! guard (+ guard 1))
          (if (== (open_at mx my) 0) { (set! hit 1) })
        })
      (if (== side 0)
          { (set! pdist (- sx ddx)) }
          { (set! pdist (- sy ddy)) })
      (if (< pdist 0.05) { (set! pdist 0.05) })
      (set! lh (/ FOCAL (+ pdist NEAR_DIST)))   ; 墙高投影：焦距/(距离+镜头半径)
      ;; y 是**画面内**坐标（0..VH），后面统一加 VY 偏移画到屏上
      (set! y0 (Math.floor (- (/ VH 2.0) (/ lh 2.0))))
      (set! y1 (Math.floor (+ (/ VH 2.0) (/ lh 2.0))))
      (if (< y0 0) { (set! y0 0) })
      (if (> y1 VH) { (set! y1 VH) })
      (set! y0 (+ VY y0))
      (set! y1 (+ VY y1))
      (set! x0 (* col COLPX))
      (set! cw (mini COLPX (- SW x0)))   ; 最右一列可能不足 COLPX（屏宽不整除）
      ;; 墙色：格子哈希选基色，南北/东西面亮度不同，再加距离雾
      (set! base (mod (+ (* mx 5) (* my 3)) 4))
      (if (== base 0) { (set! r w0r) (set! g w0g) (set! b w0b) })
      (if (== base 1) { (set! r w1r) (set! g w1g) (set! b w1b) })
      (if (== base 2) { (set! r w2r) (set! g w2g) (set! b w2b) })
      (if (== base 3) { (set! r w3r) (set! g w3g) (set! b w3b) })
      ;; 距离雾：与"空气色"插值（shade=1 是原色，越小越接近空气色）
      (set! shade (/ 1.0 (+ 1.0 (* (* fogk pdist) pdist))))
      (if (== side 1) { (set! shade (* shade sidek)) })
      ;; 墙面纹理：命中点在格内的横向位置 → 竖条纹；再叠一条"踢脚线"暗带
      (if (== side 0)
          { (set! wallx (+ CY (* pdist rdy))) }
          { (set! wallx (+ CX (* pdist rdx))) })
      (set! wallx (- wallx (Math.floor wallx)))
      (set! stripe (Math.floor (* wallx 6.0)))
      (if (== (mod stripe 2) 1) { (set! shade (* shade stripek)) })
      ;; 混合：base 与空气色按 shade 插值（shade=1 时就是原色，越小越接近空气）
      (set! r (Math.floor (+ airr (* (- r airr) shade))))
      (set! g (Math.floor (+ airg (* (- g airg) shade))))
      (set! b (Math.floor (+ airb (* (- b airb) shade))))
      (set! hh (- y1 y0))
      (if (and (> hh 0) (> cw 0))
          {
            ;; 三段：顶部"顶角线"略暗、中段原色、下段"踢脚线"更暗
            (set! hm (+ y0 (Math.floor (* hh 0.08))))
            (Gfx.fill_rect x0 y0 cw (- hm y0)
                           (Math.floor (* r crownk)) (Math.floor (* g crownk)) (Math.floor (* b crownk)))
            (set! hm2 (+ hm (Math.floor (* hh 0.54))))
            (Gfx.fill_rect x0 hm cw (- hm2 hm) r g b)
            (Gfx.fill_rect x0 hm2 cw (- y1 hm2)
                           (Math.floor (* r basek)) (Math.floor (* g basek)) (Math.floor (* b basek))) })
      (set! col (+ col 1)) })
    (draw_minimap)))

;; ---- 配色主题（可切换）-----------------------------------------------------
;; 所有颜色都提到这里：换主题只是重设这一批变量，绘制函数里不再出现裸颜色值。
;; 三套：浅色（白天走廊）/ 暗色（原版、夜晚走廊）/ 夜蓝（冷调霓虹）。

(define theme 0)
(define themename "浅色")
(define theme_count 3)

;; 顶棚：自上而下 lerp(ceilA → ceilB)；地板：地平线 → 底部 lerp(floorA → floorB)
(define cAr 0) (define cAg 0) (define cAb 0)
(define cBr 0) (define cBg 0) (define cBb 0)
(define fAr 0) (define fAg 0) (define fAb 0)
(define fBr 0) (define fBg 0) (define fBb 0)
;; 四面墙的基色
(define w0r 0) (define w0g 0) (define w0b 0)
(define w1r 0) (define w1g 0) (define w1b 0)
(define w2r 0) (define w2g 0) (define w2b 0)
(define w3r 0) (define w3g 0) (define w3b 0)
;; 空气色（雾的目标色）与各调制系数
(define airr 0) (define airg 0) (define airb 0)
(define fogk 0.13)
(define sidek 0.90)
(define stripek 0.90)
(define crownk 0.94)
(define basek 0.84)
;; 小地图与 HUD
(define mbgr 0) (define mbgg 0) (define mbgb 0)       ; 小地图底
(define mwllr 0) (define mwllg 0) (define mwllb 0)    ; 小地图墙
(define mpthr 0) (define mpthg 0) (define mpthb 0)    ; 规划路线
(define mgolr 0) (define mgolg 0) (define mgolb 0)    ; 目标格
(define mcamr 0) (define mcamg 0) (define mcamb 0)    ; 摄像机
(define mhedr 0) (define mhedg 0) (define mhedb 0)    ; 朝向线
(define mbdrr 0) (define mbdrg 0) (define mbdrb 0)    ; 边框
(define hudr 0) (define hudg 0) (define hudb 0)       ; HUD 底
(define hfgr 0) (define hfgg 0) (define hfgb 0)       ; HUD 主文字
(define hf2r 0) (define hf2g 0) (define hf2b 0)       ; HUD 次文字

(define theme_set
  (lambda (t)
    (set! theme t)
    (if (== t 0)
        {
          (set! themename "浅色")
          (set! cAr 253) (set! cAg 253) (set! cAb 255)
          (set! cBr 232) (set! cBg 234) (set! cBb 240)
          (set! fAr 219) (set! fAg 213) (set! fAb 201)
          (set! fBr 198) (set! fBg 190) (set! fBb 176)
          (set! w0r 250) (set! w0g 238) (set! w0b 205)
          (set! w1r 190) (set! w1g 218) (set! w1b 248)
          (set! w2r 186) (set! w2g 236) (set! w2b 206)
          (set! w3r 252) (set! w3g 206) (set! w3b 190)
          (set! airr 198) (set! airg 208) (set! airb 224)
          (set! fogk 0.13) (set! sidek 0.90) (set! stripek 0.90)
          (set! crownk 0.94) (set! basek 0.84)
          (set! mbgr 246) (set! mbgg 247) (set! mbgb 250)
          (set! mwllr 150) (set! mwllg 166) (set! mwllb 194)
          (set! mpthr 78) (set! mpthg 168) (set! mpthb 104)
          (set! mgolr 226) (set! mgolg 96) (set! mgolb 92)
          (set! mcamr 232) (set! mcamg 106) (set! mcamb 38)
          (set! mhedr 214) (set! mhedg 84) (set! mhedb 30)
          (set! mbdrr 188) (set! mbdrg 196) (set! mbdrb 210)
          (set! hudr 246) (set! hudg 247) (set! hudb 250)
          (set! hfgr 52) (set! hfgg 64) (set! hfgb 84)
          (set! hf2r 96) (set! hf2g 112) (set! hf2b 138) }
        {})
    (if (== t 1)
        {
          (set! themename "暗色")
          (set! cAr 16) (set! cAg 21) (set! cAb 32)
          (set! cBr 51) (set! cBg 56) (set! cBb 67)
          (set! fAr 52) (set! fAg 52) (set! fAb 45)
          (set! fBr 8) (set! fBg 8) (set! fBb 13)
          (set! w0r 190) (set! w0g 170) (set! w0b 140)
          (set! w1r 165) (set! w1g 150) (set! w1b 175)
          (set! w2r 150) (set! w2g 175) (set! w2b 160)
          (set! w3r 185) (set! w3g 155) (set! w3b 130)
          (set! airr 10) (set! airg 12) (set! airb 18)
          (set! fogk 0.30) (set! sidek 0.72) (set! stripek 0.82)
          (set! crownk 1.00) (set! basek 0.72)
          (set! mbgr 8) (set! mbgg 10) (set! mbgb 18)
          (set! mwllr 118) (set! mwllg 138) (set! mwllb 168)
          (set! mpthr 60) (set! mpthg 150) (set! mpthb 80)
          (set! mgolr 220) (set! mgolg 90) (set! mgolb 90)
          (set! mcamr 255) (set! mcamg 235) (set! mcamb 120)
          (set! mhedr 255) (set! mhedg 215) (set! mhedb 90)
          (set! mbdrr 70) (set! mbdrg 90) (set! mbdrb 120)
          (set! hudr 0) (set! hudg 0) (set! hudb 0)
          (set! hfgr 200) (set! hfgg 215) (set! hfgb 235)
          (set! hf2r 110) (set! hf2g 140) (set! hf2b 170) }
        {})
    (if (== t 2)
        {
          (set! themename "夜蓝")
          (set! cAr 12) (set! cAg 20) (set! cAb 42)
          (set! cBr 20) (set! cBg 32) (set! cBb 58)
          (set! fAr 16) (set! fAg 24) (set! fAb 40)
          (set! fBr 6) (set! fBg 9) (set! fBb 16)
          (set! w0r 62) (set! w0g 122) (set! w0b 152)
          (set! w1r 74) (set! w1g 102) (set! w1b 146)
          (set! w2r 52) (set! w2g 148) (set! w2b 134)
          (set! w3r 96) (set! w3g 134) (set! w3b 176)
          (set! airr 12) (set! airg 20) (set! airb 38)
          (set! fogk 0.16) (set! sidek 0.80) (set! stripek 0.88)
          (set! crownk 1.00) (set! basek 0.78)
          (set! mbgr 10) (set! mbgg 16) (set! mbgb 30)
          (set! mwllr 60) (set! mwllg 110) (set! mwllb 150)
          (set! mpthr 60) (set! mpthg 200) (set! mpthb 160)
          (set! mgolr 250) (set! mgolg 160) (set! mgolb 60)
          (set! mcamr 255) (set! mcamg 220) (set! mcamb 80)
          (set! mhedr 255) (set! mhedg 200) (set! mhedb 60)
          (set! mbdrr 40) (set! mbdrg 70) (set! mbdrb 100)
          (set! hudr 8) (set! hudg 14) (set! hudb 28)
          (set! hfgr 170) (set! hfgg 230) (set! hfgb 250)
          (set! hf2r 90) (set! hf2g 140) (set! hf2b 170) }
        {})
    ;; 顶栏标题的主题后缀只在这里拼一次（各主题名同为 2 字，宽度一致，
    ;; 故换主题不需要重算版面）；draw_top 直接画这串。
    (set! theme_suffix (cat3 " · " themename ""))))

;; ---- 左上角迷宫全图（贴在 3D 画面内左上角；每格 MMS px、外缘 MMX/MMY 由
;;      layout_init 现算）--------------------------------------------------------

(define draw_minimap
  (lambda ()
    (define mx 0) (define my 0) (define i 0) (define id 0) (define cx 0) (define cy 0)
    (define px 0) (define py 0) (define hx 0) (define hy 0)
    (define co 0) (define bd 0)
    ;; 底板
    (Gfx.fill_rect MMX MMY MMW MMH mbgr mbgg mbgb)
    ;; 墙
    (set! my 0)
    (while (< my MH) {
      (set! mx 0)
      (while (< mx MW) {
        (if (== (map_at mx my) 1)
            { (Gfx.fill_rect (+ MMX (* mx MMS)) (+ MMY (* my MMS)) MMS MMS mwllr mwllg mwllb) }
            {})
        (set! mx (+ mx 1)) })
      (set! my (+ my 1)) })
    ;; A* 规划路线（还没走到的航点，用暗绿点标出）
    (set! i path_i)
    (while (< i (length path)) {
      (set! id (get_item path (Math.floor i)))
      (set! cx (Math.floor (mod id CW)))
      (set! cy (Math.floor (/ (+ id 0.0) (+ CW 0.0))))
      (Gfx.fill_rect (+ MMX (* (+ (* cx 2) 1) MMS)) (+ MMY (* (+ (* cy 2) 1) MMS)) MMS MMS mpthr mpthg mpthb)
      (set! i (+ i 1)) })
    ;; 目标格
    (Gfx.fill_rect (+ MMX (* (+ (* goalx 2) 1) MMS)) (+ MMY (* (+ (* goaly 2) 1) MMS)) MMS MMS mgolr mgolg mgolb)
    ;; 摄像机：位置 + 朝向短线（尺寸随分辨率等比，摄像机点以像素中心对齐）
    (set! px (+ MMX (Math.floor (* posx MMS))))
    (set! py (+ MMY (Math.floor (* posy MMS))))
    (set! co (Math.floor (/ MCAM 2.0)))
    (Gfx.fill_rect (- px co) (- py co) MCAM MCAM mcamr mcamg mcamb)
    (set! hx (+ px (Math.floor (* dirx (+ MHD 0.0)))))
    (set! hy (+ py (Math.floor (* diry (+ MHD 0.0)))))
    (Gfx.draw_line px py hx hy mhedr mhedg mhedb)
    ;; 边框
    (set! bd (u 1))
    (Gfx.draw_rect (- MMX bd) (- MMY bd) (+ MMW (* 2 bd)) (+ MMH (* 2 bd)) mbdrr mbdrg mbdrb)))

;; ---- 顶栏（标题 + 右上角「退出」按钮）--------------------------------------

;; 栏底 + 内侧细线；标题按**墨迹盒**垂直居中（draw_text_px 的 y = 墨迹顶）。
;; 主题名是独立一段（theme_set 拼好的 theme_suffix），放得下才画（layout_init
;; 定 TT_SHOW），两段字串都是模块级常量/缓存，不在每帧拼字符串。
(define draw_top
  (lambda ()
    (define ly 0)
    {
      (Gfx.fill_rect 0 0 SW TOP_H hudr hudg hudb)
      (Gfx.fill_rect 0 (- TOP_H (u 1)) SW (u 1) mbdrr mbdrg mbdrb)
      (set! ly (vcen TT_INK TOP_H))
      (Gfx.draw_text_px TT_PX title_base TT_X ly hfgr hfgg hfgb)
      (if (== TT_SHOW 1)
          (Gfx.draw_text_px TT_PX theme_suffix TT_X2 ly hf2r hf2g hf2b)
          #f)
      #t }))

;; ---- 底栏（信息带：第 N 局 + A* 进度/帧时）---------------------------------

(define cat3 (lambda (a b c) (String.concat a (String.concat b c))))

;; 底栏两段文字缓存：只在数值变化时重拼（每帧拼短串会产生垃圾，见 manual §3.4）
(define s_round "")
(define s_stat "")
(define l_round -1)
(define l_pi -1)
(define l_pn -1)
(define l_ms -1)

(define upd_hud_text
  (lambda ()
    {
      (if (== l_round rounds)
          #f
          { (set! l_round rounds)
            (set! s_round (cat3 "第" (String.atom_to_string (+ rounds 1)) "局")) })
      (if (and (== l_pi path_i) (and (== l_pn (length path)) (== l_ms frame_ms)))
          #f
          { (set! l_pi path_i)
            (set! l_pn (length path))
            (set! l_ms frame_ms)
            (set! s_stat (cat3 "A* " (String.atom_to_string path_i)
                               (cat3 "/" (String.atom_to_string l_pn)
                                     (cat3 "  " (String.atom_to_string frame_ms) "ms")))) })
      #t }))

(define draw_bottom
  (lambda ()
    (define ly 0) (define lw 0) (define rw 0) (define rx 0)
    {
      (Gfx.fill_rect 0 BOT_Y SW BOT_H hudr hudg hudb)
      (Gfx.fill_rect 0 BOT_Y SW (u 1) mbdrr mbdrg mbdrb)
      (upd_hud_text)
      (set! ly (+ BOT_Y (vcen HS_INK BOT_H)))
      (set! lw (twp HS_PX s_round))
      (Gfx.draw_text_px HS_PX s_round (u 4) ly hfgr hfgg hfgb)
      (set! rw (twp HS_PX s_stat))
      (set! rx (- (- SW (u 4)) rw))
      ;; 放不下就不画右段（极端字号下宁可少一段字，也不要两段重叠）
      (if (> rx (+ (+ (u 4) lw) (u 4)))
          (Gfx.draw_text_px HS_PX s_stat rx ly hf2r hf2g hf2b)
          #f)
      #t }))

;; 栏、按钮一把画完（EX 的「留下」补偿帧与从后台恢复时用）
(define draw_bars
  (lambda ()
    {
      (draw_top)
      (draw_bottom)
      (EX.draw_button)
      #t }))

;; 整屏重绘（不改状态）：退出确认框关掉后擦残影 / 从后台恢复时补一帧
(define redraw
  (lambda ()
    {
      (render)
      (draw_bars)
      (Gfx.refresh)
      #t }))

;; ---- 主流程 ----------------------------------------------------------------

(define new_maze
  (lambda ()
    (set! maze_seed (+ maze_seed 1))
    (gen_maze)
    (reset_player)
    (set! tick_no 0)))

(define tick_fn
  (lambda ()
    (EX.check)
    (define t0 0) (define k 0)
    (set! t0 (Diag.ms))
    (set! k 0)
    (while (< k 2) { (step_walk) (set! k (+ k 1)) })
    (render)
    (set! frame_ms (- (Diag.ms) t0))
    (draw_bars)
    (Gfx.refresh)
    (set! tick_no (+ tick_no 1))
    (set! ticks_in_round (+ ticks_in_round 1))
    ;; 看门狗：一局走太久（正常几十拍就到终点）说明出了问题，强制换局
    (if (> ticks_in_round MAZE_TICKS) { (next_round) })))

;; ---- 启动 ------------------------------------------------------------------

;; 重算全部相对几何后整屏重绘（从后台/设置页返回：字号可能变了）
(define relayout
  (lambda ()
    {
      (layout_init)
      (redraw)
      #t }))

(pop map) (pop visited)
(define q 0)
(while (< q MSIZE) { (push map 1) (push visited 0) (set! q (+ q 1)) })
(theme_set 0)
;; 先算版面（栏高/字号/焦距/小地图）再启动：首帧就用缩放后的几何，
;; 「退出」按钮的栏内居中也在 layout_init 里定下来。
(layout_init)
(astar_init)
(new_maze)
(set! _timer (System.set_interval TICK_MS tick_fn))

;; ---- 退出：硬 A/ESC → 宿主全局退出确认框（见 app/lib/exit.scm）----
;;  确认 → 宿主本帧末销毁本 App；留下 → 补一帧（redraw 抹掉对话框残影）。
;;  从后台/设置页回来时用户可能改过字号 → 先重算版面再补帧。
(EX.on_resume relayout)
(EX.install_with redraw)
