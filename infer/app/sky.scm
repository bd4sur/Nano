;@id=sky
;@title=大气散射
;@version=2026-12-07
;; ============================================================================
;; 玲珑天象仪 —— 五种大气散射模型合一（Atmospheric Sky）—— 灵机应用程序
;;
;; 本 App 是 UI 入口；5 种大气散射算法已拆到 app/lib/atmos.scm（Atmos 库），
;; 原先独立的 sky.scm / sky2.scm / sky3.scm 与 C 版另外两种算法的对应关系：
;;   模型 1「瑞利-米氏解析」← sky.scm（scatter_model_1：Rayleigh+Mie 解析式）
;;   模型 2「Nishita 单次」← sky2.scm（Nishita 单次散射 4×4 积分）
;;   模型 3「Nishita 多次」← sky3.scm（一阶 + 二阶多次散射）
;;   模型 4「Bruneton/Hillaire LUT」← cloud.c（透射率+多重散射 LUT，ACES；不含体积云）
;;   模型 5「Hillaire 天空 LUT」← celestial_ocean.c（天空视图 LUT，AgX；不含海面）
;;
;; 五种模型共享同一套视角、太阳位置、HUD、时钟、退出/后台与触屏交互：
;;   · 屏幕左上「模型n/5」按钮：点按循环切换模型（1→2→3→4→5→1）；
;;     完整算法名显示在按钮下方一行。
;;   · 左右边缘的 −10 / +10 按钮：把时刻前后移动 10 分钟，进入「手动」模式
;;     （不再跟随实时太阳，右下时钟冻结在所选时刻）；
;;   · 长按任一时刻按钮 0.7 s：偏移归零，回到实时跟随；
;;   · 右上角「退出」按钮与硬 A/ESC：沿用 app/lib/exit.scm 的全局确认框。
;;
;; 视角与投影（五模型一致）：
;;   - 视线固定朝天顶：天顶居中，取「人在地面抬头看天」的视角——
;;     **屏幕上方为正北、左侧为正东**（与俯视地图左右相反）；等距方位角投影，
;;     天空为屏幕内切圆，圆外恒黑；视线单位向量 v=(−sinθ·dx/r, −sinθ·dy/r, cosθ)
;;     （x 东、y 北、z 上；dx 向右、dy 向下）。
;;   - 太阳位置取自共享星历模块（app/lib/ephem.scm）：按当前系统时间（叠加手动
;;     偏移）与项目默认观测点南京 119.0°E / 32.0°N / UTC+8 求太阳地平坐标；
;;     渲染完成后显示太阳高度/方位与时刻，太阳移动超过 RE_RENDER_DEG 后自动重绘。
;;
;; 渲染策略：
;;   - 模型 1/2 用 2×2 采样块，圆界骑跨块逐像素判定（原 sky/sky2 行为）；
;;   - 模型 3/4/5 用 4×4 采样 + 双线性重建 + 圆界 1px 覆盖率抗锯齿；
;;     模型 4/5 的 LUT shader 内联在本文件；
;;   - 模型 1/2 每步画 BAND_ROWS 行并推屏；模型 3/4/5 每步推进 SAMPLES_PER_STEP 个
;;     采样点、每画完一行推屏一次，并在行边界顺带采一次触屏（长帧渲染途中也能
;;     在约一行内响应模型/时刻按钮）。
;;
;; 实现约束（灵机解释器手册）：算术恒二参数；块内 define 仅作局部临时量；语句
;; 位置的 if 分支保持净零；颜色以浮点直接交给 Gfx（宿主钳位 [0,255]）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Time)
(native Touch)

(import Ephem "app/lib/ephem.scm")
(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 全局退出确认
(import Atmos "app/lib/atmos.scm") ; 5 种大气散射算法（纯计算库）

;; ---- 画布与投影几何 --------------------------------------------------------

(define SW (Gfx.width))
(define SH (Gfx.height))
(define CX (/ SW 2.0))              ; 屏幕中心（天顶投影点）
(define CY (/ SH 2.0))
(define R_SCR 60.0)                  ; 天空圆半径（px）；原为 min(CX,CY)=120
(define R_SCR2 (* R_SCR R_SCR))
(define out_r 0.0)
(define out_g 0.0)
(define out_b 0.0)

;; 模型 1/2：2×2 采样块
(define SS2 2)
(define COLS_S2 (Math.floor (/ SW SS2)))
(define ROWS_S2 (Math.floor (/ SH SS2)))
(define BAND_ROWS1 6)               ; 模型 1 每步渲染的采样行数
(define BAND_ROWS2 3)               ; 模型 2 每步渲染的采样行数（单点更贵）

;; 模型 3/4/5：4×4 采样 + 双线性重建（更细的采样块）
(define SS3 4)
(define HALF_S3 (/ SS3 2.0))        ; 采样块中心到块边界的偏移
(define COLS_S3 (Math.floor (/ SW SS3)))
(define ROWS_S3 (Math.floor (/ SH SS3)))

;; 模型 3 的圆界保护带：采样域向圆外多取 1.5 个采样格，保护带取地平线颜色。
;; 让圆内边缘的双线性插值不再混入“圆外=黑”的零值；最终仍由 blit_band
;; 按 r<=R_SCR 逐像素裁切并做 1px 覆盖率抗锯齿。
(define EDGE_GUARD (* 1.5 SS3))
(define R_GUARD (+ R_SCR EDGE_GUARD))
(define R_GUARD2 (* R_GUARD R_GUARD))
(define SAMPLES_PER_STEP 4096)      ; 模型 3 每步推进的采样点数（吃满解释器时间片）

(define HOLD_MS 700)                ; 渲染完成后的初始停留（毫秒）
(define HOLD_CHECK_MS 700)          ; 停留期间检查太阳位置的间隔

;; ---- 当前模型 --------------------------------------------------------------
;; 0 = 瑞利-米氏解析，1 = Nishita 单次，2 = Nishita 多次，3/4 = LUT 大气。
(define model 0)
(define MODEL_BTN_X 4)
(define MODEL_BTN_Y 2)
(define MODEL_BTN_W 84)
(define MODEL_BTN_H 16)

;; ---- 太阳位置与时刻偏移 ----------------------------------------------------
;; 观测点：项目默认南京 119.0°E / 32.0°N / UTC+8（见 app/lib/ephem.scm）。
;; sun_x/sun_y/sun_z 为太阳单位向量（x 东、y 北、z 天顶）；sun_az/sun_alt_deg 供显示。
(define sun_az 0.0)                 ; 太阳方位角（北=0°，东=90°），显示用
(define sun_alt_deg 90.0)           ; 太阳高度角（度）
(define sun_x 0.0)
(define sun_y 0.0)
(define sun_z 1.0)

;; 时刻偏移（手动查看其他时刻）。实时跟随模式下偏移为 0；点按左右按钮 ±10 分钟后
;; 进入「手动」，画面不再随实时时间自动重绘（冻结在被选中的时刻），长按任一按钮
;; 回到实时跟随。偏移只作用在「取时」这一处：sun_from_ephem 与 now_string 共用。
(define t_shift_min 0)              ; 相对实时的分钟偏移（10 的整数倍）
(define manual 0)                   ; 0=实时跟随，1=手动（画面冻结在该时刻）
(define cur_days 0.0)               ; 最近一次取时的 UTC 天数（已含偏移）
(define cur_sod 0.0)                ; 最近一次取时的 UTC 秒数（已含偏移）

;; 取当前时刻并叠加偏移，写入 cur_days/cur_sod（日/秒进位在这做掉）
(define now_shifted
  (lambda () {
    (define ld (Time.utc_days))
    (define ls (+ (Time.utc_sod) (* 60 t_shift_min)))
    (while (>= ls 86400) { (set! ls (- ls 86400)) (set! ld (+ ld 1)) })
    (while (< ls 0) { (set! ls (+ ls 86400)) (set! ld (- ld 1)) })
    (set! cur_days ld)
    (set! cur_sod ls)
  }))

;; 取太阳位置（公共部分；各模型的帧级常量由 model_setup 另行计算）
(define sun_from_ephem
  (lambda () {
    (now_shifted)
    (Ephem.set_time cur_days cur_sod)
    (Ephem.set_gmst)
    (Ephem.sun_equatorial)
    (Ephem.sun_altaz)
    (set! sun_az (Ephem.get_az))
    (set! sun_alt_deg (Ephem.get_alt))
    (define azr (Ephem.to_rad sun_az))
    (define elr (Ephem.to_rad sun_alt_deg))
    (define ca (Math.cos elr))
    (set! sun_x (* ca (Math.sin azr)))
    (set! sun_y (* ca (Math.cos azr)))
    (set! sun_z (Math.sin elr))
  }))

;; ---- 模型 1/2 的行级预计算 -------------------------------------------------
(define row_dy 0.0)                 ; py - CY
(define row_ady1 0.0)               ; (|dy|+1)²：采样块最远角距离平方的行常量部分

;; ---- 圆界边缘带的逐像素落点（模型 1/2）------------------------------------
;; 采样块骑跨天空圆界时，4 个像素各自按精确半径判定（保证圆外像素恒为黑）。
(define edge_px
  (lambda (px py dx fr fg fb) {
    (define ddx (- dx 0.5))
    (define ddy (- row_dy 0.5))
    (if (<= (+ (* ddx ddx) (* ddy ddy)) R_SCR2) { (Gfx.set_pixel px py fr fg fb) })
    (set! ddx (+ dx 0.5))
    (if (<= (+ (* ddx ddx) (* ddy ddy)) R_SCR2) { (Gfx.set_pixel (+ px 1) py fr fg fb) })
    (set! ddx (- dx 0.5))
    (set! ddy (+ row_dy 0.5))
    (if (<= (+ (* ddx ddx) (* ddy ddy)) R_SCR2) { (Gfx.set_pixel px (+ py 1) fr fg fb) })
    (set! ddx (+ dx 0.5))
    (if (<= (+ (* ddx ddx) (* ddy ddy)) R_SCR2) { (Gfx.set_pixel (+ px 1) (+ py 1) fr fg fb) })
  }))

;; ---- 模型 1/2：2×2 采样块（颜色由 Atmos 库计算）-----------------------
(define shade1
  (lambda (px py dx r2) {
    (Atmos.shade dx row_dy)
    (define fr (Atmos.get_r))
    (define fg (Atmos.get_g))
    (define fb (Atmos.get_b))
    (define adx (if (< dx 0.0) (- 0.0 dx) dx))
    (if (<= (+ (* (+ adx 1.0) (+ adx 1.0)) row_ady1) R_SCR2)
        { (Gfx.fill_rect px py SS2 SS2 fr fg fb) }
        { (edge_px px py dx fr fg fb) })
  }))

(define shade2
  (lambda (px py dx r2) {
    (Atmos.shade dx row_dy)
    (define fr (Atmos.get_r))
    (define fg (Atmos.get_g))
    (define fb (Atmos.get_b))
    (define adx (if (< dx 0.0) (- 0.0 dx) dx))
    (if (<= (+ (* (+ adx 1.0) (+ adx 1.0)) row_ady1) R_SCR2)
        { (Gfx.fill_rect px py SS2 SS2 fr fg fb) }
        { (edge_px px py dx fr fg fb) })
  }))

;; ---- 模型 3 采样网格 + 双线性重建 -----------------------------------------
;; 采样阶段只把每个采样点的三通道颜色推进三张列表（行主序，索引 = 采样行*COLS_S3+采样列）；
;; 绘制阶段对每个像素取相邻 4 个采样点做双线性插值后逐像素写点（圆外像素不画，保持
;; Gfx.clear 的黑）。天空辐照度是平滑的低频场，双线性重建在视觉上等同于提高采样密度，
;; 而模型求值次数（几乎全部成本）不变。
;; 采样点坐标约定：采样行 sy / 采样列 sx 对应像素 (sx*SS3, sy*SS3)。
(define GRID_N (* ROWS_S3 COLS_S3))
(define pad_grid
  (lambda (acc n) {
    (define i 0)
    (while (< i n) { (push acc 0.0) (set! i (+ i 1)) })
    acc
  }))
;; 每个 '() 字面量只 push 一次（模块级字面量是静态槽，反复 push 会累积）
(define grid_r (pad_grid '() GRID_N))
(define grid_g (pad_grid '() GRID_N))
(define grid_b (pad_grid '() GRID_N))
(define INV_SS3 (/ 1.0 SS3))
(define INV_2R (/ 1.0 (* 2.0 R_SCR)))
(define GRID_ROW_LAST (- ROWS_S3 1))
(define GRID_COL_LAST (- COLS_S3 1))

;; 画一条采样带：输出行 [b*SS3, (b+1)*SS3)，使用采样行 b 与 b+1（越界时钳位到末行）。
;; 每条采样带在对应采样行算完后调用一次 → 保持逐带渐进上屏。
(define blit_band
  (lambda (b) {
    (define jA 0) (define jB 0)
    (define baseA 0) (define baseB 0)
    (define cur_r 0.0) (define cur_g 0.0) (define cur_b 0.0)
    (define nxt_r 0.0) (define nxt_g 0.0) (define nxt_b 0.0)
    (define k 0) (define y 0) (define ty 0.0) (define w0 0.0)
    (define dyc 0.0) (define dyc2 0.0)
    (define sx 0) (define sc 0)
    (define dr 0.0) (define dg 0.0) (define db 0.0)
    (define kx 0) (define x 0)
    (define ddx 0.0) (define r2p 0.0) (define cov 0.0)
    (set! jA b)
    (set! jB (+ b 1))
    (if (> jB GRID_ROW_LAST) { (set! jB GRID_ROW_LAST) })
    (set! baseA (* jA COLS_S3))
    (set! baseB (* jB COLS_S3))
    (set! k 0)
    (while (< k SS3) {
      (set! y (+ (* b SS3) k))
      (set! ty (* k INV_SS3))
      (set! w0 (- 1.0 ty))
      (set! dyc (- (+ y 0.5) CY))
      (set! dyc2 (* dyc dyc))
      (set! cur_r (+ (* w0 (get_item grid_r baseA)) (* ty (get_item grid_r baseB))))
      (set! cur_g (+ (* w0 (get_item grid_g baseA)) (* ty (get_item grid_g baseB))))
      (set! cur_b (+ (* w0 (get_item grid_b baseA)) (* ty (get_item grid_b baseB))))
      (set! sx 0)
      (while (< sx COLS_S3) {
        (set! sc (+ sx 1))
        (if (> sc GRID_COL_LAST) { (set! sc GRID_COL_LAST) })
        (set! nxt_r (+ (* w0 (get_item grid_r (+ baseA sc))) (* ty (get_item grid_r (+ baseB sc)))))
        (set! nxt_g (+ (* w0 (get_item grid_g (+ baseA sc))) (* ty (get_item grid_g (+ baseB sc)))))
        (set! nxt_b (+ (* w0 (get_item grid_b (+ baseA sc))) (* ty (get_item grid_b (+ baseB sc)))))
        (set! dr (* (- nxt_r cur_r) INV_SS3))
        (set! dg (* (- nxt_g cur_g) INV_SS3))
        (set! db (* (- nxt_b cur_b) INV_SS3))
        (set! kx 0)
        (while (< kx SS3) {
          (set! x (+ (* sx SS3) kx))
          (set! ddx (- (+ x 0.5) CX))
          (set! r2p (+ (* ddx ddx) dyc2))
          (if (<= r2p R_SCR2)
              {
                (set! cov (* (- R_SCR2 r2p) INV_2R))
                (if (> cov 1.0) { (set! cov 1.0) })
                (Gfx.set_pixel x y
                  (* cov (+ cur_r (* kx dr)))
                  (* cov (+ cur_g (* kx dg)))
                  (* cov (+ cur_b (* kx db))))
              })
          (set! kx (+ kx 1))
        })
        (set! cur_r nxt_r) (set! cur_g nxt_g) (set! cur_b nxt_b)
        (set! sx (+ sx 1))
      })
      (set! k (+ k 1))
    })
  }))

;; ---- 渲染状态 --------------------------------------------------------------
(define render_y 0)                 ; 模型 1/2：下一个待渲染的采样行
(define cur_x 0)                    ; 模型 3：当前采样列
(define cur_y 0)                    ; 模型 3：当前采样行
(define hold_until 0)               ; 当前天空渲染完成后停留的截止时刻（毫秒）

;; ---- 模型 1 分带推进 -------------------------------------------------------
(define render_band1
  (lambda () {
    (define end_y (+ render_y BAND_ROWS1))
    (if (> end_y ROWS_S2) { (set! end_y ROWS_S2) })
    (define sy render_y)
    (while (< sy end_y) {
      (define py (+ (* sy SS2) 1))
      (set! row_dy (- py CY))
      (define ady (if (< row_dy 0.0) (- 0.0 row_dy) row_dy))
      (set! row_ady1 (* (+ ady 1.0) (+ ady 1.0)))
      (define sx 0)
      (while (< sx COLS_S2) {
        (define px (+ (* sx SS2) 1))
        (define dx (- px CX))
        (define r2 (+ (* dx dx) (* row_dy row_dy)))
        (if (<= r2 R_SCR2) { (shade1 px py dx r2) })
        (set! sx (+ sx 1))
      })
      (set! sy (+ sy 1))
    })
    (set! render_y end_y)
    (if (>= render_y ROWS_S2)
        {
          (set! hold_until (+ (System.timestamp) HOLD_MS))
          (draw_caption)
        })
      (EX.draw_button)
      (Gfx.refresh)
  }))

;; ---- 模型 2 分带推进 -------------------------------------------------------
(define render_band2
  (lambda () {
    (define end_y (+ render_y BAND_ROWS2))
    (if (> end_y ROWS_S2) { (set! end_y ROWS_S2) })
    (define sy render_y)
    (while (< sy end_y) {
      (define py (+ (* sy SS2) 1))
      (set! row_dy (- py CY))
      (define ady (if (< row_dy 0.0) (- 0.0 row_dy) row_dy))
      (set! row_ady1 (* (+ ady 1.0) (+ ady 1.0)))
      (define sx 0)
      (while (< sx COLS_S2) {
        (define px (+ (* sx SS2) 1))
        (define dx (- px CX))
        (define r2 (+ (* dx dx) (* row_dy row_dy)))
        (if (<= r2 R_SCR2) { (shade2 px py dx r2) })
        (set! sx (+ sx 1))
      })
      (set! sy (+ sy 1))
    })
    (set! render_y end_y)
    (if (>= render_y ROWS_S2)
        {
          (set! hold_until (+ (System.timestamp) HOLD_MS))
          (draw_caption)
        })
      (EX.draw_button)
      (Gfx.refresh)
  }))

;; ---- 模型 2/3/4 的统一采样入口（颜色由 Atmos 库计算）-----------------------
(define shade_grid
  (lambda (dx dy) {
    (Atmos.shade dx dy)
    (set! out_r (Atmos.get_r))
    (set! out_g (Atmos.get_g))
    (set! out_b (Atmos.get_b))
  }))

;; 圆界保护带：圆外钳到地平线，避免插值混入负高度角的地面颜色。
(define shade_grid_guard
  (lambda (dx dy) {
    (define r (Math.sqrt (+ (* dx dx) (* dy dy))))
    (if (> r R_SCR)
        { (define s (/ R_SCR r))
          (shade_grid (* dx s) (* dy s)) }
        { (shade_grid dx dy) })
  }))

;; ---- 模型 3 逐采样点推进（每画完一个采样行推屏一次）------------------------
(define render_chunk
  (lambda () {
    (define painted 0)
    (define aborted 0)
    (while (and (< painted SAMPLES_PER_STEP) (< cur_y ROWS_S3) (== aborted 0)) {
      (define dx (- (+ (* cur_x SS3) HALF_S3) CX))
      (define dy (- (+ (* cur_y SS3) HALF_S3) CY))
      (define r2 (+ (* dx dx) (* dy dy)))
      ;; 圆内 + 保护带都真实求值；保护带取地平线颜色（见 shade_grid_guard），
      ;; 只用于圆内边缘的双线性插值，最终由 blit_band 裁到圆周。
      (if (<= r2 R_GUARD2)
          { (shade_grid_guard dx dy) (set! painted (+ painted 1)) }
          { ;; 保护带之外才填黑（保证网格索引对齐）
            (set! out_r 0.0) (set! out_g 0.0) (set! out_b 0.0) })
      (set_item! grid_r (+ (* cur_y COLS_S3) cur_x) out_r)
      (set_item! grid_g (+ (* cur_y COLS_S3) cur_x) out_g)
      (set_item! grid_b (+ (* cur_y COLS_S3) cur_x) out_b)
      (set! cur_x (+ cur_x 1))
      (if (>= cur_x COLS_S3)
          { (set! cur_x 0)
            (set! cur_y (+ cur_y 1))
            ;; 采样行 s 算完后，采样带 s-1（需采样行 s-1 与 s）才可重建并上屏
            (if (>= cur_y 2) { (blit_band (- cur_y 2)) })
            (EX.draw_button)
            (Gfx.refresh)
            ;; 行边界顺带采一次触屏：长帧渲染途中点按钮也能在一行内响应。
            ;; 若这一下把模型从 3 切走，advance 已清屏并复位渲染状态，本拍的
            ;; render_chunk 必须立即收手，否则会把旧模型的采样继续画到新画面上。
            (touch_poll)
            (if (< model 2) { (set! aborted 1) }) })
    })
    (if (and (== aborted 0) (>= cur_y ROWS_S3))
        {
          ;; 末尾一条带（最后采样行以下）用末行钳位补画
          (blit_band GRID_ROW_LAST)
          ;; 本帧天空完成：记下太阳、画字幕、推屏，并进入停留/重绘判断
          (set! hold_until (+ (System.timestamp) HOLD_MS))
          (draw_caption)
          (EX.draw_button)
          (Gfx.refresh)
        })
  }))

;; ---- 渲染控制：实时太阳 + 移动判据 ----------------------------------------
(define RE_RENDER_DEG 0.4)          ; 太阳移动超过该角度（度）后重绘
(define rendered_az 0.0)            ; 本帧天空对应的太阳方位/高度
(define rendered_el 0.0)

;; 读一次实时太阳位置（不改变本帧渲染所用的 sun_*），判断是否已明显移动
(define sun_moved_enough
  (lambda () {
    (now_shifted)
    (Ephem.set_time cur_days cur_sod)
    (Ephem.set_gmst)
    (Ephem.sun_equatorial)
    (Ephem.sun_altaz)
    (define az (Ephem.get_az))
    (define el (Ephem.get_alt))
    (define d_az (- az rendered_az))
    (if (> d_az 180.0) { (set! d_az (- d_az 360.0)) })
    (if (< d_az -180.0) { (set! d_az (+ d_az 360.0)) })
    (define d_el (- el rendered_el))
    (define da (Math.abs d_az))
    (define de (Math.abs d_el))
    (if (> (+ da de) RE_RENDER_DEG) 1 0)
  }))

;; ---- HUD：左上模型/太阳高度/方位 · 左下标题 · 右下当前时间 -----------------
;; 字体为 12px 等宽（ASCII 步进 7px、CJK 步进 12px、行高 15）。
(define absv (lambda (v) (if (< v 0.0) (- 0.0 v) v)))

(define pad2
  (lambda (n) {
    (define v (Math.floor n))
    (if (< v 10.0)
        (String.concat "0" (String.atom_to_string v))
        (String.atom_to_string v))
  }))

;; 保留 1 位小数
(define fixed1
  (lambda (v) {
    (define neg (if (< v 0.0) 1 0))
    (define xs (Math.floor (+ (* (absv v) 10.0) 0.5)))
    (define ip (Math.floor (/ xs 10.0)))
    (define fp (- xs (* ip 10.0)))
    (String.concat (if (== neg 1) "-" "")
      (String.concat (String.atom_to_string ip)
        (String.concat "." (String.atom_to_string fp))))
  }))

;; 带符号（太阳高度用）
(define deg_signed1
  (lambda (v) (String.concat (if (>= v 0.0) "+" "-") (String.concat (fixed1 (absv v)) "°"))))

(define hud_clock_x 181)
(define hud_clock_y 224)
(define hud_clock_w 137)
(define hud_clock_h 15)
(define last_sec -1)

;; 当前本地时间 "YYYY-MM-DD hh:mm:ss"（北京时间 = UTC+8；含手动偏移）
(define now_string
  (lambda () {
    (now_shifted)
    (define ld cur_days)
    (define ls (+ cur_sod Ephem.TZ_SEC))
    (if (>= ls 86400) { (set! ls (- ls 86400)) (set! ld (+ ld 1)) })
    (Ephem.civil ld)
    (define hh (Math.floor (/ ls 3600.0)))
    (define mi (Math.floor (/ (- ls (* hh 3600.0)) 60.0)))
    (define ss (- ls (+ (* hh 3600.0) (* mi 60.0))))
    (String.concat (String.atom_to_string (Ephem.get_civ_y))
      (String.concat "-" (String.concat (pad2 (Ephem.get_civ_m))
        (String.concat "-" (String.concat (pad2 (Ephem.get_civ_d))
          (String.concat " " (String.concat (pad2 hh)
            (String.concat ":" (String.concat (pad2 mi)
              (String.concat ":" (pad2 ss)))))))))))
  }))

;; 模型名（完整算法名；左上按钮只显示“模型n/5”，完整名单独一行）
(define model_name
  (lambda ()
    (if (== model 0) "瑞利-米氏解析散射(Kasten-Young大气质量)"
        (if (== model 1) "Nishita单次散射(4x4路径积分)"
            (if (== model 2) "Nishita一阶+二阶多次散射(9方向)"
                (if (== model 3) "Bruneton/Hillaire透射率+多重散射LUT(ACES)"
                    "Hillaire天空视图LUT(AgX)"))))))

(define model_label
  (lambda ()
    (String.concat "模型"
      (String.concat (String.atom_to_string (+ model 1)) "/5"))))

;; 左上模型按钮：点按循环切换。按钮 x≤88、y≤18，整块落在天空圆外的黑区。
(define draw_model_button
  (lambda () {
    (Gfx.fill_rect MODEL_BTN_X MODEL_BTN_Y MODEL_BTN_W MODEL_BTN_H 20 26 38)
    (Gfx.draw_rect MODEL_BTN_X MODEL_BTN_Y MODEL_BTN_W MODEL_BTN_H 110 140 180)
    (Gfx.draw_text (model_label) (+ MODEL_BTN_X 4) (+ MODEL_BTN_Y 2) 190 210 235)
  }))

;; 手动模式提示：画在左下圆外黑区（y=194/209，x≤64），逐行渲染不会覆盖。
(define off_str
  (lambda (v)
    (if (>= v 0) (String.concat "+" (String.atom_to_string v)) (String.atom_to_string v))))

(define manual_txt
  (lambda ()
    (if (== t_shift_min 0)
        "手动"
        (String.concat "手动" (String.concat (off_str t_shift_min) "分")))))

(define draw_manual_hint
  (lambda () {
    (if (== manual 1)
        { (Gfx.draw_text (manual_txt) 4 194 224 196 128)
          (Gfx.draw_text "长按回实时" 4 209 150 142 112) })
  }))

;; ---- 右下角时间：透明底 ----------------------------------------------------
;; 时钟块横跨天空圆界，因此每次重画前先把这块区域的“真实背景”恢复出来：
;; 模型 1/2 重新着色相交的采样块（圆外用黑块补），模型 3 直接对采样网格做双线性重建。
;; 采样块左上角为 (2sx+1, 2sy+1)（模型 1/2）或 (5sx, 5sy)（模型 3）。

;; 模型 1/2 的时钟背景：相交采样块重着色
(define clock_bg_sx0_2 (Math.floor (/ (- hud_clock_x 2) SS2)))
(define clock_bg_sx1_2 (Math.floor (/ (- (+ hud_clock_x hud_clock_w) 2) SS2)))
(define clock_bg_sy0_2 (Math.floor (/ (- hud_clock_y 2) SS2)))
(define clock_bg_sy1_2 (Math.floor (/ (- (+ hud_clock_y hud_clock_h) 2) SS2)))

(define repaint_clock_bg12
  (lambda () {
    (define sy clock_bg_sy0_2)
    (while (<= sy clock_bg_sy1_2) {
      (define py (+ (* sy SS2) 1))
      (set! row_dy (- py CY))
      (define ady (if (< row_dy 0.0) (- 0.0 row_dy) row_dy))
      (set! row_ady1 (* (+ ady 1.0) (+ ady 1.0)))
      (define sx clock_bg_sx0_2)
      (while (<= sx clock_bg_sx1_2) {
        (define px (+ (* sx SS2) 1))
        (define dx (- px CX))
        (define r2 (+ (* dx dx) (* row_dy row_dy)))
        (if (<= r2 R_SCR2)
            { (if (== model 0) { (shade1 px py dx r2) } { (shade2 px py dx r2) }) }
            { (Gfx.fill_rect px py SS2 SS2 0 0 0) })
        (set! sx (+ sx 1))
      })
      (set! sy (+ sy 1))
    })
  }))

;; 模型 3 的时钟背景：对采样网格双线性重建（与 blit_band 同一套插值与圆界判定）
(define repaint_clock_bg3
  (lambda () {
    (define y hud_clock_y)
    (while (< y (+ hud_clock_y hud_clock_h)) {
      (define uy (* y INV_SS3))
      (define j0 (Math.floor uy))
      (define ty (- uy j0))
      (if (> j0 GRID_ROW_LAST) { (set! j0 GRID_ROW_LAST) (set! ty 0.0) })
      (define j1 (+ j0 1))
      (if (> j1 GRID_ROW_LAST) { (set! j1 GRID_ROW_LAST) })
      (define base0 (* j0 COLS_S3))
      (define base1 (* j1 COLS_S3))
      (define w0 (- 1.0 ty))
      (define ddy (- (+ y 0.5) CY))
      (define x hud_clock_x)
      (while (< x (+ hud_clock_x hud_clock_w)) {
        (define ddx (- (+ x 0.5) CX))
        (if (<= (+ (* ddx ddx) (* ddy ddy)) R_SCR2)
            {
              (define ux (* x INV_SS3))
              (define i0 (Math.floor ux))
              (define tx (- ux i0))
              (if (> i0 GRID_COL_LAST) { (set! i0 GRID_COL_LAST) (set! tx 0.0) })
              (define i1 (+ i0 1))
              (if (> i1 GRID_COL_LAST) { (set! i1 GRID_COL_LAST) })
              (define t0 (- 1.0 tx))
              ;; 与 blit_band 用同一个圆界覆盖率，避免每秒重绘在圆周上留下接缝
              (define cov (* (- R_SCR2 (+ (* ddx ddx) (* ddy ddy))) INV_2R))
              (if (> cov 1.0) { (set! cov 1.0) })
              (Gfx.set_pixel x y
                (* cov (+ (* t0 (+ (* w0 (get_item grid_r (+ base0 i0))) (* ty (get_item grid_r (+ base1 i0)))))
                          (* tx (+ (* w0 (get_item grid_r (+ base0 i1))) (* ty (get_item grid_r (+ base1 i1)))))))
                (* cov (+ (* t0 (+ (* w0 (get_item grid_g (+ base0 i0))) (* ty (get_item grid_g (+ base1 i0)))))
                          (* tx (+ (* w0 (get_item grid_g (+ base0 i1))) (* ty (get_item grid_g (+ base1 i1)))))))
                (* cov (+ (* t0 (+ (* w0 (get_item grid_b (+ base0 i0))) (* ty (get_item grid_b (+ base1 i0)))))
                          (* tx (+ (* w0 (get_item grid_b (+ base0 i1))) (* ty (get_item grid_b (+ base1 i1))))))))
            }
            { (Gfx.set_pixel x y 0 0 0) })
        (set! x (+ x 1))
      })
      (set! y (+ y 1))
    })
  }))

(define repaint_clock_bg
  (lambda ()
    (if (< model 2) (repaint_clock_bg12) (repaint_clock_bg3))))

;; 右下角时间：先恢复该块的真实背景（透明底），再画时间
(define draw_clock
  (lambda () {
    (repaint_clock_bg)
    (Gfx.draw_text (now_string) hud_clock_x (+ hud_clock_y 2) 190 202 214)
    (EX.draw_button)
    (Gfx.refresh)
  }))

;; 每秒刷新一次时间（仅在天空渲染完成后调用，避免被逐行绘制覆盖）
;; 手动模式下冻结：画面停在被选中的时刻，时钟不再走。
(define clock_tick
  (lambda () {
    (if (== manual 0) {
      (define us (Time.utc_sod))
      (if (not (== us last_sec)) { (set! last_sec us) (draw_clock) })
    })
  }))

;; 每帧天空完成时：左上模型按钮 + 太阳高度/方位、左下标题、右下时间
(define draw_caption
  (lambda () {
    (draw_model_button)
    (Gfx.draw_text (model_name) 4 21 190 210 235)
    (Gfx.draw_text (String.concat "太阳高度" (String.concat (deg_signed1 sun_alt_deg)
                     (String.concat "  方位" (String.concat (fixed1 sun_az) "°"))))
                   4 36 214 224 238)
    (Gfx.draw_text "玲珑天象仪(基于灵机解释器)" 4 225 170 185 205)
    (draw_manual_hint)
    (set! last_sec -1)
    (draw_clock)
  }))

;; ---- 触屏按钮：左上模型切换 · 左右时刻 −10/+10 分钟 ------------------------
;; 侧边按钮位置：天空圆是 240×320 屏的内切圆（半径 120、圆心居中），屏幕两侧约 40px
;; 恒为黑、且逐行重建只画圆内像素，所以按钮画一次不会被覆盖；纵向放在中部（y=94~146）
;; 也避开了左上模型/太阳信息区。
(define BTN_W 24)
(define BTN_H 52)
(define BTN_M 3)
(define BTN_LX BTN_M)
(define BTN_RX (- SW (+ BTN_M BTN_W)))
(define BTN_Y (Math.floor (- (/ SH 2.0) (/ BTN_H 2.0))))
(define BTN_HOLD_MS 700)            ; 按住超过该时长 = 回到实时跟随

(define has_touch 0)                ; 宿主是否提供触屏（无触屏时不画按钮/不响应）
(define btn_dn_at 0)                ; 时刻按钮本次按下的时刻（长按判定用）
(define btn_dn_hold 0)              ; 本次按下是否已触发过长按

;; 单个侧边按钮：方向 dir=1 向右（快进）、-1 向左（快退）；label 为 "+10" / "-10"
(define draw_side_button
  (lambda (bx dir label) {
    (define cr 52) (define cg 78) (define cb 110)
    ;; 手动模式下边框转金：一眼能看出「已不跟随实时」
    (if (== manual 1) { (set! cr 200) (set! cg 156) (set! cb 64) })
    (Gfx.fill_rect bx BTN_Y BTN_W BTN_H 20 26 38)
    (Gfx.draw_rect bx BTN_Y BTN_W BTN_H cr cg cb)
    ;; 三角箭头（宽 8、半高 8）
    (define cx (+ bx 12))
    (define cy (+ BTN_Y 15))
    (define i 0)
    (while (< i 8) {
      (define half (- 8 i))
      (define xx (if (== dir 1) (+ (- cx 4) i) (- (+ cx 4) i)))
      (Gfx.fill_rect xx (- cy half) 1 (* 2 half) 150 190 230)
      (set! i (+ i 1))
    })
    (Gfx.draw_text label (+ bx 2) (+ BTN_Y 30) 150 190 230)
  }))

(define draw_buttons
  (lambda () {
    (if (== has_touch 1)
        { (draw_side_button BTN_LX -1 "-10")
          (draw_side_button BTN_RX 1 "+10") })
  }))

;; 点按命中判定（返回 #t/#f；本语言只有 #f 为假，不能返回 0/1）
(define in_rect
  (lambda (px py bx by bw bh)
    (and (>= px bx) (< px (+ bx bw)) (>= py by) (< py (+ by bh)))))

;; 采一次触屏并处理按钮：
;;   点按左上模型按钮 → 循环切换模型并重新起帧；
;;   点按左/右时刻按钮 → t_shift_min 干 10 分钟，进入手动模式，重新起帧；
;;   按住任一时刻按钮 ≥BTN_HOLD_MS → 偏移归零，回到实时跟随。
;; 返回值：1 表示本拍已换模型/时刻并重新起帧（调用方据此跳过本拍的停留逻辑）。
(define touch_poll
  (lambda () {
    (define acted 0)
    (if (== has_touch 1)
        {
          (define pressed (Touch.is_pressed))
          (define px (Touch.x))
          (define py (Touch.y))
          (if (Touch.take_press)
              {
                (if (in_rect px py MODEL_BTN_X MODEL_BTN_Y MODEL_BTN_W MODEL_BTN_H)
                    { ;; 循环切模型；model 保持整数（不用 mod，避免浮点）
                      (if (== model 4) { (set! model 0) } { (set! model (+ model 1)) })
                      (set! btn_dn_at 0) (set! btn_dn_hold 0) (set! acted 1) }
                    { (if (in_rect px py BTN_LX BTN_Y BTN_W BTN_H)
                          { (set! btn_dn_at (System.timestamp)) (set! btn_dn_hold 0)
                            (set! t_shift_min (- t_shift_min 10)) (set! manual 1) (set! acted 1) }
                          { (if (in_rect px py BTN_RX BTN_Y BTN_W BTN_H)
                                { (set! btn_dn_at (System.timestamp)) (set! btn_dn_hold 0)
                                  (set! t_shift_min (+ t_shift_min 10)) (set! manual 1) (set! acted 1) }) }) })
              })
          (if (and pressed (== btn_dn_hold 0) (> btn_dn_at 0))
              { (if (> (- (System.timestamp) btn_dn_at) BTN_HOLD_MS)
                    { (set! btn_dn_hold 1) (set! t_shift_min 0) (set! manual 0) (set! acted 1) }) })
          (if (not pressed) { (set! btn_dn_at 0) })
        })
    (if (== acted 1) { (advance) })
    acted
  }))

;; ---- 重新起帧：取时 → 模型帧常量 → 复位渲染状态 → 清屏并画按钮 -------------
(define advance
  (lambda () {
    (sun_from_ephem)
    (model_setup)
    (set! rendered_az sun_az)
    (set! rendered_el sun_alt_deg)
    (set! render_y 0)
    (set! cur_x 0)
    (set! cur_y 0)
    (set! last_sec -1)                ; 时刻变了 → 右下时钟重画
    (Gfx.clear)
    (draw_model_button)
    (draw_buttons)
    (draw_manual_hint)
  }))

;; 模型切换/启动时重算当前模型需要的帧级常量
(define model_setup
  (lambda () {
    (Atmos.setup model R_SCR sun_x sun_y sun_z sun_alt_deg)
  }))

;; ---- 停留/重绘判断 ---------------------------------------------------------
(define hold_step
  (lambda (acted) {
    (if (== acted 1)
        { #undefined }                  ; 刚换了模型/时刻并已重新起帧，本拍不再做停留逻辑
        { (clock_tick)                  ; 右下角时间每秒走一次（手动模式冻结）
          (if (> (System.timestamp) hold_until)
              { (if (== manual 0)
                    { (if (== (sun_moved_enough) 1)
                          { (advance) }
                          { (set! hold_until (+ (System.timestamp) HOLD_CHECK_MS)) }) }
                    { (set! hold_until (+ (System.timestamp) HOLD_CHECK_MS)) }) }) })
  }))

;; ---- 步进循环 --------------------------------------------------------------
(define step
  (lambda () {
    (EX.check)
    (define acted (touch_poll))       ; 触屏按钮在任何阶段都响应
    (if (>= model 2)
        { (if (< cur_y ROWS_S3)
              { (render_chunk) }
              { (hold_step acted) }) }
        { (if (< render_y ROWS_S2)
              { (if (== model 0) { (render_band1) } { (render_band2) }) }
              { (hold_step acted) }) })
  }))

;; ---- 启动：实时太阳 → 清屏（含按钮）→ 步进循环 ------------------------------
(set! has_touch (if (Touch.is_available) 1 0))
(set! model 0)
(set! t_shift_min 0)
(set! manual 0)
(advance)
(set! update_timer (System.set_interval 16 step))

;; ---- 退出：硬 A/ESC → 宿主全局退出确认框（见 app/lib/exit.scm）----
;;  确认 → 宿主本帧末销毁本 App；留下 → 继续运行（并调 advance 擦掉对话框残影）
(EX.install_with advance)
