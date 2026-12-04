;@id=hourglass
;@title=电子沙漏
;@version=2026-12-04
;; ============================================================================
;; 电子沙漏（沙漏番茄钟 · FLIP 流体）—— 灵机应用程序
;;
;; 参考实现：C 版「沙漏番茄钟」（infer/ui_flip.c 的界面与交互 + infer/flip.c 的
;; FLIP 流体求解器，菜单入口 menu_act_flip / STATE_FLIP）。本 App 是同一功能/同一
;; 界面的 Scheme 重做，只针对 **WASM-GUI 目标**（infer/build_wasm_gui.sh →
;; infer/webgui/，不是 infer/web/ 的 LLM-only 路线），并补齐触屏交互。
;;
;; 分层（与 C 版一一对应，只是把"界面"从 C 挪到了 Scheme）：
;;   infer/flip.c            FLIP 求解 + 粒子/网格渲染（纯计算与像素写入，无 UI 概念）
;;   infer/am_native_Flip.c  新增的本地库 (native Flip)：求解器 ↔ 解释器的中介层
;;   本文件                  版面/配色/控件/触屏命中/计时与报警状态机（= ui_flip.c）
;;
;; 为什么物理留在 C、界面搬到 Scheme：
;;   · 求解器是逐粒子 × 逐格点的内层循环（637 颗粒子、33×25 MAC 网格、每帧 20 轮
;;     Jacobi 压力迭代 + 2 轮粒子分离）。实测纯 Scheme 跑不到 30fps，而 flip.c 在
;;     wasm32 上单帧约 2~3ms——所以 **求解与它的可视化渲染原样复用 flip.c**。
;;   · 界面是几十个图元 + 一个状态机，Scheme 侧毫无压力；放在 .scm 里则改版面不必重编
;;     固件（灵机 App 的既定好处），也复用了 app/lib 的控件组件。
;;
;; 与 C 版逐条对齐的东西（照抄常量与公式，勿"顺手优化"）：
;;   · 版面：320×240 设计基准按 (SX,SY,RS) 三个比例缩放（= flip_ui_layout 的
;;     FX/FY/FR 宏）。所有控件矩形、仪表槽、弹层色块的位置与 320×240 时逐像素相同。
;;   · 配色：深/浅两套 chrome（跟随宿主全局主题，经 (Flip.theme) 查询）、5 档色彩风格
;;     （黄/蓝/绿/青/彩）派生强调色（accent / accent_dim / accent_off / on_accent）。
;;   · 物理参数：pool_width = 屏宽/屏高、pool_height = 1.0、resolution = 24、
;;     dt = 1.6/60（节流时 0.6/60）、flip_ratio 0.8、压力迭代 20、粒子分离 2 轮、
;;     over_relaxation 1.0、compensate_drift 1、separate_particles 1。
;;   · 重力：屏幕系重力取反后喂给 flip.c（后者 y 向上为正）。无姿态数据时
;;     (Imu.gravity_*) 给 (0,+9.8) → flip 拿到 (0,-9.8)，与 C 版缺省一致。
;;   · 节流：沙漏模式可开；节流度由右栏滑杆设定（10~100，初始 50），实际值按进度自适应
;;     `thr = (1-50)·p² + 50`（C 版原式），自由模式整条机制关闭。
;;   · 计时/复位判定：上腔空 → 计时停止；下腔空（= 被翻转过来）→ 重新计时；
;;     自由模式没有"流完"，计时退化为秒表。
;;   · 计时显示：MM:SS 七段码（段长 8、段粗 2、间隔 2，与 C 版同参数）+ 百分秒小字。
;;   · 报警：仅沙漏模式 + 节流开启 + 真实计时 ≥3s 流完才触发；鸣震 600ms / 静默 600ms，
;;     共 6 个周期，跨帧非阻塞状态机（同一套相位机）。
;;   · 流量读数：每 1000ms 统计一次上腔粒子数的变化率（首拍只建基线，避免假尖峰）。
;;
;; 与 C 版的**有意差异**（都是灵机 App 宿主的既定约定）：
;;   ① 退出：C 版点「退出」/ESC 直接回主菜单；本 App 与**其它灵机 App 一致**，先弹宿主
;;      的全局退出确认框（(App.exit) → 「确认 / 后台 / 留下」，退出型确认框；被别的 App
;;      拉起时标题变「退出并返回 X？」）。确认 → 收尾（停定时器/关马达/释放求解器）→
;;      (App.exit_now)；「后台」→ 实例冻结保留（解释器与流体状态都在，恢复时补一帧）；
;;      「留下」→ 立刻重绘一帧（确认框是宿主叠加画的，没有帧缓冲快照）。
;;      右上角那枚「退出」胶囊仍是本 App 自绘（版面与 C 版逐像素一致），点击后走同一条
;;      确认流程；app/lib/exit.scm（EX）负责硬 A/ESC 的返回请求与恢复重绘，它自带的
;;      按钮用 (EX.set_shown 0) 隐去（本 App 有自己的可见入口）。
;;   ② 帧率：C 版 render_frame 自带 30fps 节流（高性能平台上否则物理会以百倍速演化）。
;;      本 App 的节拍就是 33ms（(System.set_interval 33 …)），等价于 C 版在 30fps 下
;;      的固定步长推进——物理流速、计时、流量统计全部一致。
;;
;; 控件实现说明（"尽量复用 lib 已有组件"）：
;;   · 底部控制条的四组按钮（复位 / 画风三分段 / 节流开关 / 配色）与右上「退出」胶囊、
;;     顶栏模式胶囊**用 app/lib/button.scm 的控件描述表绘制**（圆角底 + 1px 描边 +
;;     按下高亮）。四态（常态/按下/选中/选中按下）用"状态变化时改控件配色参数"实现
;;     （sync_buttons / sync_view_cell / sync_swatch），绘制路径零额外分配。
;;   · 例外：画风格子与节流按钮的**标签自绘**——通用控件为标签预留两侧各 4px 内边距，
;;     26px 宽的格子放不下两字（24px）、"节流 开"（43px）也超出可用 42px，会被裁成
;;     空串 / "节流 …"；C 版 ui_button 不裁剪标签（只按屏幕边缘截断），故按 C 版定位自绘。
;;   · **命中判定不用 (BTN.track)**：C 版的范式是"按下点锁存控件、松手沿结算"，而且
;;     右栏滑杆的拖动优先级高于普通按钮、配色弹层是模态——这些都不是逐按钮电平记账
;;     能表达的。故本 App 用与 C 版逐句一致的按下/松开边沿状态机（flip_ui_hit /
;;     flip_ui_view_index / flip_ui_slider_set / flip_ui_swatch_hit 的直译）。
;;   · 顶栏状态胶囊、七段码计时、左右仪表槽、沙漏实体/玻璃、配色弹层为自绘。
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数、无一元取负（写 (- 0 x)）；
;; `/` 与 `mod` 恒返回浮点（取整一律 Math.floor / Math.round）；无 let/list/map/append/
;; case/do/for；`cond` 每子句只接受单个表达式；块 {...} 内不 define；空表一律
;; (cdr (cons 0 (quote ()))) 现造（'() 是模块级静态槽，就地 push 不安全）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Key)
(native Imu)
(native App)
(native Flip)

(import BTN "app/lib/button.scm")   ; 通用按钮控件（圆角底/描边/居中标签/标签裁剪）
(import EX "app/lib/exit.scm")      ; 退出确认 / 硬 A/ESC 返回请求 / 恢复重绘（宿主全局确认框）

;; ---- 常量（与 ui_flip.c 同名常量一一对应）---------------------------------

(define FLIP_RESOLUTION 24)      ; 纵向网格数（flip_init 的 resolution）
(define FLIP_DT_FREE 0.0266667)  ; 自由模式固定步长 1.6/60
(define FLIP_DT_THROTTLE 0.01)   ; 沙漏+节流 0.6/60
(define FLIP_DT_NORMAL 0.0266667); 沙漏不节流 1.6/60
(define VIEW_PARTICLE 0)
(define VIEW_GRID 1)
(define VIEW_BOTH 2)
(define COLOR_STYLES 5)

(define UI_NONE -1)
(define UI_EXIT 0)
(define UI_RESET 1)
(define UI_VIEW 2)
(define UI_THROTTLE 3)
(define UI_SLIDER 4)
(define UI_PALETTE 5)
(define UI_MODE 6)

(define TICK_MS 33)              ; ≈30fps（= C 版 render_frame 的 33ms 节流）
(define DIAG_MS 1000)

;; ---- 缩放（= flip_ui_layout 的 FX/FY/FR）-----------------------------------

(define SW (Gfx.width))
(define SH (Gfx.height))
(define SX (/ SW 320.0))
(define SY (/ SH 240.0))
(define RS (if (< SX SY) SX SY))

(define dround (lambda (v) (Math.floor (+ v 0.5))))
(define fx (lambda (v) (dround (* v SX))))
(define fy (lambda (v) (dround (* v SY))))
(define fr (lambda (v) (dround (* v RS))))
(define idiv (lambda (a b) (Math.floor (/ a b))))
(define min2 (lambda (a b) (if (< a b) a b)))
(define max2 (lambda (a b) (if (> a b) a b)))

;; ---- 版面（绘制与命中判定共用同一份；= flip_ui_layout）---------------------

(define header_h (fy 30))
(define title_x (fx 8))
(define title_y (fy 5))
(define chip_h (fy 17))
(define chip_x (fx 78))
(define chip_y (fy 6))
(define chip_w (fx 54))
(define mode_w (fx 33))
(define mode_h (fy 17))
(define mode_x (+ chip_x (+ chip_w (fx 2))))
(define mode_y chip_y)
(define mode_r (idiv mode_h 2))
(define timer_y (fy 4))
(define seg_len (max2 (fr 8) 4))
(define seg_thick (max2 (fr 2) 1))
(define seg_gap (max2 (fr 2) 1))
(define exit_w (fx 46))
(define exit_h (fy 20))
(define exit_r (idiv exit_h 2))
(define exit_x (- (- SW (fx 8)) exit_w))
(define exit_y (fy 5))
(define timer_right (- exit_x (fx 8)))

(define fluid_w (fx 224))
(define fluid_h (fy 168))
(define card_r (fr 10))
(define card_w (+ fluid_w (* 2 (fx 4))))
(define card_h (+ fluid_h (* 2 (fy 4))))
(define card_x (idiv (- SW card_w) 2))
(define card_y (+ header_h (fy 2)))
(define fluid_x (+ card_x (fx 4)))
(define fluid_y (+ card_y (fy 4)))

(define rail_y card_y)
(define rail_h card_h)
(define lrail_w card_x)
(define lrail_cx (idiv lrail_w 2))
(define rrail_x (+ card_x card_w))
(define rrail_w (- SW rrail_x))
(define rrail_cx (+ rrail_x (idiv rrail_w 2)))
(define label_cy (+ rail_y (fy 10)))
(define gauge_w (max2 (fx 10) 6))
(define gauge_h (fy 88))
(define gauge_y (+ rail_y (fy 22)))
(define lgauge_x (- lrail_cx (idiv gauge_w 2)))
(define rgauge_x (- rrail_cx (idiv gauge_w 2)))
(define gauge_value_cy (+ rail_y (fy 118)))
(define gauge_caption_cy (+ rail_y (fy 138)))
(define knob_r (max2 (fr 5) 3))

(define dock_y (+ card_y card_h))
(define dock_h (- SH dock_y))
(define btn_h (fy 26))
(define btn_h2 (min2 btn_h (- dock_h (fy 4))))
(define btn_h3 (max2 btn_h2 12))
(define btn_y (+ dock_y (idiv (- dock_h btn_h3) 2)))
(define btn_h_final btn_h3)
(define btn_r (fr 8))
(define reset_x (fx 6))
(define reset_w (fx 50))
(define view_x (fx 60))
(define view_w (fx 90))
(define view_cell_w (idiv view_w 3))
(define thr_x (fx 154))
(define thr_w (fx 50))
(define pal_x (fx 208))
(define pal_w (fx 46))
(define stat_cx (fx 286))
(define stat_y1 (+ dock_y (fy 9)))
(define stat_y2 (+ dock_y (fy 23)))

(define pick_w (fx 300))
(define pick_h (fy 66))
(define pick_x (idiv (- SW pick_w) 2))
(define pick_y (idiv (- SH pick_h) 2))
(define pick_r (fr 10))
(define pick_title_x (+ pick_x (fx 10)))
(define pick_title_y (+ pick_y (fy 6)))
(define sw_gap (fx 4))
(define sw_w (idiv (- (- pick_w (fx 18)) (* 4 sw_gap)) COLOR_STYLES))
(define sw_h (fy 34))
(define sw_r (fr 8))
(define sw_x (+ pick_x (idiv (- pick_w (+ (* COLOR_STYLES sw_w) (* (- COLOR_STYLES 1) sw_gap))) 2)))
(define sw_y (+ pick_y (fy 26)))

;; ---- 色彩风格（= flip_accent_dark / flip_accent_light / flip_style_names）--

(define accent_dark
  '((255 181 71) (86 156 255) (86 214 132) (86 214 214) (150 172 196)))
(define accent_light
  '((232 138 31) (37 99 235) (22 163 74) (8 145 178) (100 116 139)))
(define style_names '("黄" "蓝" "绿" "青" "彩"))

;; ---- chrome 配色（= Flip_Ui_Palette；深/浅两套，逐值照抄）------------------

;; PAL 的下标（三元列表 (r g b)）
(define P_BG_TOP 0)
(define P_BG_BOT 1)
(define P_CARD_EDGE 2)
(define P_PANEL 3)
(define P_SURFACE 4)
(define P_SURFACE_PRESS 5)
(define P_SURFACE_EDGE 6)
(define P_ACCENT 7)
(define P_ACCENT_DIM 8)
(define P_ACCENT_OFF 9)
(define P_ON_ACCENT 10)
(define P_TEXT 11)
(define P_DIM 12)
(define P_TIMER 13)
(define P_TRACK 14)
(define P_WALL_EDGE 15)   ; C 版调色板有这一项，本 App 未用到（保留下标对齐）
(define P_FLUID_TOP 16)
(define P_FLUID_BOT 17)

;; 舞台拟物色（两套主题共用；= k_stage_bevel / k_stage_case / k_stage_plate_*）
(define k_bevel_r 78) (define k_bevel_g 94) (define k_bevel_b 120)
(define k_case_r 34) (define k_case_g 43) (define k_case_b 58)
(define k_plhi_r 70) (define k_plhi_g 86) (define k_plhi_b 112)
(define k_pllo_r 16) (define k_pllo_g 21) (define k_pllo_b 30)
(define k_wallhi_r 32) (define k_wallhi_g 41) (define k_wallhi_b 56)
(define k_walllo_r 19) (define k_walllo_g 25) (define k_walllo_b 37)
(define k_rim_r 104) (define k_rim_g 132) (define k_rim_b 170)
(define k_rimglow_r 34) (define k_rimglow_g 46) (define k_rimglow_b 66)

(define PAL (cdr (cons 0 (quote ()))))
(define sep_alpha 70)
(define is_light 0)

(define elist (lambda () (cdr (cons 0 (quote ())))))
(define d3 (lambda (a b c) (cons a (cons b (cons c (elist))))))

(define pal (lambda (i) (get_item PAL i)))
(define pr (lambda (i) (get_item (pal i) 0)))
(define pg (lambda (i) (get_item (pal i) 1)))
(define pb (lambda (i) (get_item (pal i) 2)))
(define c0 (lambda (t) (get_item t 0)))
(define c1 (lambda (t) (get_item t 1)))
(define c2 (lambda (t) (get_item t 2)))

;; 强调色上的文字色：按亮度选深/浅（亮底配深字、暗底配白字）
(define style_on_accent
  (lambda (t)
    (define lum (idiv (+ (+ (* (c0 t) 299) (* (c1 t) 587)) (* (c2 t) 114)) 1000))
    (if (> lum 140) (d3 28 19 5) (d3 255 255 255))))

(define style_accent
  (lambda (style)
    (define s style)
    (if (< s 0) (set! s 0) #f)
    (if (>= s COLOR_STYLES) (set! s 0) #f)
    (if (== is_light 1) (get_item accent_light s) (get_item accent_dark s))))

;; 重建配色表（= flip_ui_palette）。主题或色彩风格变化时调用一次。
(define apply_palette
  (lambda ()
    (define a #f)
    (define mixc #f)
    (define dimk 0)
    (define offw 0)
    (define on #f)
    (define l (elist))
    ;; 深/浅两套 chrome（逐值照抄 flip_ui_palette 的 dark/light 表）
    (if (== is_light 1)
        {
          (push l (d3 247 249 253))   ; bg_top
          (push l (d3 228 235 245))   ; bg_bot
          (push l (d3 196 207 224))   ; card_edge
          (push l (d3 25 32 46))      ; panel
          (push l (d3 255 255 255))   ; surface
          (push l (d3 224 234 247))   ; surface_press
          (push l (d3 206 217 232))   ; surface_edge
          (set! sep_alpha 36)
        }
        {
          (push l (d3 8 11 18))
          (push l (d3 17 23 35))
          (push l (d3 60 74 100))
          (push l (d3 25 32 46))
          (push l (d3 28 36 50))
          (push l (d3 48 62 84))
          (push l (d3 54 68 92))
          (set! sep_alpha 70)
        })
    ;; 强调色由当前色彩风格派生
    (set! a (style_accent color_style))
    (set! mixc (if (== is_light 1) (get_item l P_SURFACE) (get_item l P_PANEL)))
    (set! dimk (if (== is_light 1) 82 68))
    (set! offw (if (== is_light 1) 52 38))
    (set! on (style_on_accent a))
    (push l a)                                                  ; accent
    (push l (d3 (idiv (* (c0 a) dimk) 100)
                (idiv (* (c1 a) dimk) 100)
                (idiv (* (c2 a) dimk) 100)))                    ; accent_dim
    (push l (d3 (idiv (+ (* (c0 a) offw) (* (c0 mixc) (- 100 offw))) 100)
                (idiv (+ (* (c1 a) offw) (* (c1 mixc) (- 100 offw))) 100)
                (idiv (+ (* (c2 a) offw) (* (c2 mixc) (- 100 offw))) 100))) ; accent_off
    (push l on)                                                 ; on_accent
    (if (== is_light 1)
        {
          (push l (d3 28 36 50))    ; text
          (push l (d3 106 121 140));  dim
          (push l (d3 28 36 50))    ; timer
          (push l (d3 219 227 239));  track
        }
        {
          (push l (d3 236 242 250))
          (push l (d3 138 152 172))
          (push l (d3 250 246 238))
          (push l (d3 38 48 64))
        })
    (push l (d3 84 106 142))        ; wall_edge
    (push l (d3 8 12 19))           ; fluid_top
    (push l (d3 3 5 9))             ; fluid_bot
    (set! PAL l)
    (sync_buttons)))

;; ---- 绘图小工具（= flip_ui_round / flip_ui_circle / flip_ui_text）----------

(define rr
  (lambda (x y w h r i)
    (define rm 0)
    (define rad r)
    (if (and (> w 0) (> h 0))
        {
          (set! rm (idiv (min2 w h) 2))
          (if (< rad 0) (set! rad 0) #f)
          (if (> rad rm) (set! rad rm) #f)
          (Gfx.rounded_rect x y w h rad rad rad rad (pr i) (pg i) (pb i) 1)
        }
        #f)))

(define rr_rgb
  (lambda (x y w h r cr cg cb)
    (define rm 0)
    (define rad r)
    (if (and (> w 0) (> h 0))
        {
          (set! rm (idiv (min2 w h) 2))
          (if (< rad 0) (set! rad 0) #f)
          (if (> rad rm) (set! rad rm) #f)
          (Gfx.rounded_rect x y w h rad rad rad rad cr cg cb 1)
        }
        #f)))

(define cir
  (lambda (cx cy r i)
    (if (> r 0) (Gfx.fill_circle_aa cx cy r (pr i) (pg i) (pb i) 1) #f)))

(define frect_rgb (lambda (x y w h cr cg cb) (Gfx.fill_rect x y w h cr cg cb)))
(define frect_a (lambda (x y w h i a) (Gfx.rounded_rect x y w h 0 0 0 0 (pr i) (pg i) (pb i) a)))
(define frect_ar (lambda (x y w h cr cg cb a) (Gfx.rounded_rect x y w h 0 0 0 0 cr cg cb a)))

;; 12px / 16px 文字的墨迹顶补偿（C 版 gfx_font_draw_text 的 y 是行框顶，
;; 而灵机 (Gfx.draw_text) 的 y 是墨迹顶；两者相差 = 基线 − 基线上高）。
(define fi12 (Gfx.font_info 1))
(define fi16 (Gfx.font_info 2))
(define half_w (if (null? fi12) 7 (get_item fi12 0)))
(define base12 (if (null? fi12) 12 (get_item fi12 3)))
(define base16 (if (null? fi16) 14 (get_item fi16 3)))
(define gmCJK (Gfx.glyph_metrics 1 20013))
(define asc12 (if (null? gmCJK) 10 (get_item gmCJK 1)))
(define gmCJK16 (Gfx.glyph_metrics 2 20013))
(define asc16 (if (null? gmCJK16) 13 (get_item gmCJK16 1)))
(define gap12 (max2 0 (- base12 (dround asc12))))
(define gap16 (max2 0 (- base16 (dround asc16))))

;; 注意： (Gfx.draw_text) 用的是**当前字模**（(Gfx.set_font) 设的宿主单例状态），
;; 所以 16px 的两处（标题、仪表读数）必须先切字模再切回来——与 app/pedometer.scm
;; 的 (Gfx.set_font 2) … (Gfx.set_font 1) 同一做法。
(define txt12
  (lambda (s x y i)
    (Gfx.set_font 1)
    (Gfx.draw_text s x (+ y gap12) (pr i) (pg i) (pb i))))
(define txt16
  (lambda (s x y i)
    {
      (Gfx.set_font 2)
      (Gfx.draw_text s x (+ y gap16) (pr i) (pg i) (pb i))
      (Gfx.set_font 1)
    }))
(define txtc12 (lambda (s cx cy i) (Gfx.draw_text_centered 1 s cx cy (pr i) (pg i) (pb i) 1)))
(define txtc16 (lambda (s cx cy i) (Gfx.draw_text_centered 2 s cx cy (pr i) (pg i) (pb i) 1)))

;; 柔和光斑（= flip_ui_radial_glow 的近似：同色、同半径、同峰值 alpha；
;; 剖面用图形层的 (1−(d/R)²)²，比 C 版 (1−d/R)² 中心更平、边缘更陡，视觉一致）
(define glow (lambda (cx cy r i gain) (Gfx.fill_glow_aa cx cy r (pr i) (pg i) (pb i) gain)))

;; ---- 七段码（= ui_draw_7seg_digit / ui_draw_7seg_colon 的精简直译）--------
;; 段索引：0 上、1 右上、2 右下、3 下、4 左下、5 左上、6 中
(define seg_map
  '((1 1 1 1 1 1 0) (0 1 1 0 0 0 0) (1 1 0 1 1 0 1) (1 1 1 1 0 0 1) (0 1 1 0 0 1 1)
    (1 0 1 1 0 1 1) (1 0 1 1 1 1 1) (1 1 1 0 0 0 0) (1 1 1 1 1 1 1) (1 1 1 1 0 1 1)))
(define seg_on (lambda (d k) (get_item (get_item seg_map d) k)))

;; 一段（含两端的圆头像素；= draw_seg_rect 在 1~2px 粗细下的等价画法）
(define seg_rect
  (lambda (x y w h on cr cg cb)
    (define t 0)
    (define i 1)
    (define y1 0)
    (define y2 0)
    (define x1 0)
    (define x2 0)
    (if (== on 1)
        {
          (frect_rgb x y w h cr cg cb)
          (if (> w h)
              {
                (set! t h)
                (while (<= i (idiv t 2))
                  {
                    (set! y1 (+ y (+ (idiv t 2) (- 0 (idiv (- t (* 2 i)) 2)))))
                    (set! y2 (+ y (+ (idiv t 2) (idiv (- t (* 2 i)) 2))))
                    (frect_rgb (- x i) y1 1 (+ (- y2 y1) 1) cr cg cb)
                    (frect_rgb (+ x w) y1 1 (+ (- y2 y1) 1) cr cg cb)
                    (set! i (+ i 1))
                  })
              }
              {
                (set! t w)
                (while (<= i (idiv t 2))
                  {
                    (set! x1 (+ x (+ (idiv t 2) (- 0 (idiv (- t (* 2 i)) 2)))))
                    (set! x2 (+ x (+ (idiv t 2) (idiv (- t (* 2 i)) 2))))
                    (frect_rgb x1 (- y i) (+ (- x2 x1) 1) 1 cr cg cb)
                    (frect_rgb x1 (+ y h) (+ (- x2 x1) 1) 1 cr cg cb)
                    (set! i (+ i 1))
                  })
              })
        }
        #f)))

(define seg_digit
  (lambda (d ox oy l w cr cg cb)
    (seg_rect (+ ox w) oy l w (seg_on d 0) cr cg cb)
    (seg_rect (+ (+ ox w) l) (+ oy w) w l (seg_on d 1) cr cg cb)
    (seg_rect (+ (+ ox w) l) (+ (+ (+ oy w) l) w) w l (seg_on d 2) cr cg cb)
    (seg_rect (+ ox w) (+ (+ (+ oy w) l) (+ w l)) l w (seg_on d 3) cr cg cb)
    (seg_rect ox (+ (+ oy w) (+ l w)) w l (seg_on d 4) cr cg cb)
    (seg_rect ox (+ oy w) w l (seg_on d 5) cr cg cb)
    (seg_rect (+ ox w) (+ (+ oy w) l) l w (seg_on d 6) cr cg cb)))

(define seg_colon
  (lambda (ox oy l w cr cg cb)
    (define h (+ (* 2 l) (* 3 w)))
    (define dw (idiv (+ l (* 2 w)) 2))
    (define cx (+ ox (idiv dw 2)))
    (define x0 (- cx (idiv w 2)))
    (define y1 (- (Math.floor (+ oy (* h 0.25))) (idiv w 2)))
    (define y2 (- (Math.floor (+ oy (* h 0.75))) (idiv w 2)))
    (frect_rgb x0 y1 w w cr cg cb)
    (frect_rgb x0 y2 w w cr cg cb)))

;; "MM:SS" 的总宽度（= ui_measure_7seg_string 的步进规则）
(define seg_str_w
  (lambda ()
    (define dw (+ seg_len (* 2 seg_thick)))
    (define colw (idiv dw 2))
    (dround (+ (* 4 (+ dw seg_gap)) (+ colw seg_gap)))))

(define seg_str_h (lambda () (+ (* 2 seg_len) (* 3 seg_thick))))

(define seg_draw_2
  (lambda (n ox oy cr cg cb)
    (define dw (+ seg_len (* 2 seg_thick)))
    (seg_digit (idiv n 10) ox oy seg_len seg_thick cr cg cb)
    (seg_digit (Math.floor (mod n 10)) (+ ox (+ dw seg_gap)) oy seg_len seg_thick cr cg cb)))

;; ---- 文本缓存（避免每帧 String.concat 制造短串，见 manual §3.4）----------

(define txt_cs ".")
(define cache_cs -1)
(define txt_prog "0%")
(define cache_prog -1)
(define txt_remain "余0")
(define cache_remain -1)
(define txt_thrv "50%")
(define cache_thrv -1)
(define txt_cur "当前50")
(define cache_cur_raw 99999999)   ; eff × (开?1:-1)：关/开的同一数值要各自刷新一次文案
(define txt_flow "0/s")
(define cache_flow -100000)
(define pad2
  (lambda (n)
    (String.concat (String.fromCharCode (+ 48 (idiv n 10)))
                   (String.fromCharCode (+ 48 (Math.floor (mod n 10)))))))

(define refresh_texts
  (lambda (prog remaining thrv eff flow)
    (define pct (Math.floor (+ (* prog 100.0) 0.5)))
    (define fl (Math.floor (+ flow 0.5)))
    (if (not (== pct cache_prog))
        { (set! cache_prog pct)
          (set! txt_prog (String.concat (String.atom_to_string pct) "%")) } #f)
    (if (not (== remaining cache_remain))
        { (set! cache_remain remaining)
          (set! txt_remain (String.concat "余" (String.atom_to_string remaining))) } #f)
    (if (not (== thrv cache_thrv))
        { (set! cache_thrv thrv)
          (set! txt_thrv (String.concat (String.atom_to_string thrv) "%")) } #f)
    (if (not (== (* eff (if (== is_throttle 1) 1 -1)) cache_cur_raw))
        { (set! cache_cur_raw (* eff (if (== is_throttle 1) 1 -1)))
          (if (== is_throttle 1)
              (set! txt_cur (String.concat "当前" (String.atom_to_string eff)))
              (set! txt_cur "已关闭")) } #f)
    (if (not (== fl cache_flow))
        { (set! cache_flow fl)
          (set! txt_flow (String.concat (String.atom_to_string fl) "/s")) } #f)))

;; ---- 状态 ---------------------------------------------------------------

(define color_style 0)
(define picker_open 0)
(define picker_pressed UI_NONE)
(define free_mode 0)

(define view_mode VIEW_PARTICLE)
(define show_particles 1)
(define show_grid 0)
(define is_throttle 0)
(define throttle 0)
(define init_throttle 50)

(define last_upper_count -1)
(define last_upper_ts 0)
(define flow_per_sec 0.0)

(define start_ts 0)
(define stop_ts 0)
(define is_running 1)

(define alarm_count 0)
(define alarm_phase 0)
(define alarm_phase_ts 0)

(define pressed UI_NONE)
(define pressed_view VIEW_PARTICLE)
(define slider_active 0)
;; ESC 有两路：(native Key) 的旁路键码 27，与宿主 GUI 的"硬 A/ESC → 返回请求"。同一次按键
;; 两路都会到，而且未必落在同一拍——弹层打开时它只应关弹层（= C 版模态语义），所以关掉
;; 弹层后开一个几拍的**守卫窗口**：窗口内到达的返回请求与 ESC 键码一律吃掉，不弹退出确认框。
(define esc_guard 0)
;; 收尾只做一次（自绘胶囊的确认流程与 EX 的确认流程共用同一份收尾）
(define exiting 0)

;; 物理输出（每拍由 Flip.step 之后的两个访问器刷新）
(define upper_count 0)
(define lower_count 0)
(define gravity_x 0.0)
(define gravity_y -9.8)

;; 逻辑时钟（32 位宿主的 System.timestamp 会在 2^27 ms 回绕，只取差值累加）
(define clk 0)
(define prev_now 0)
(define next_draw_ts 0)
(define next_diag_ts 0)
(define timer 0)

(define TS_WRAP 134217727)

;; ---- 按钮控件（app/lib/button.scm 的描述表；绘制复用、命中自管）----------

(define btn_exit (BTN.new))
(define btn_reset (BTN.new))
(define btn_v0 (BTN.new))
(define btn_v1 (BTN.new))
(define btn_v2 (BTN.new))
(define btn_thr (BTN.new))
(define btn_pal (BTN.new))
(define btn_mode (BTN.new))
(define btn_sw0 (BTN.new))
(define btn_sw1 (BTN.new))
(define btn_sw2 (BTN.new))
(define btn_sw3 (BTN.new))
(define btn_sw4 (BTN.new))

;; 三元列表 → 控件配色参数
(define btn_bg (lambda (b t) (BTN.set_bg b (c0 t) (c1 t) (c2 t))))
(define btn_on (lambda (b t) (BTN.set_active_bg b (c0 t) (c1 t) (c2 t))))
(define btn_fg (lambda (b t) (BTN.set_text_color b (c0 t) (c1 t) (c2 t))))
(define btn_brd (lambda (b t) (BTN.set_border b (c0 t) (c1 t) (c2 t))))

;; 视图三分段：选中态 = 强调色底；未选中 = 容器底色（等价于"不画底"）
(define sync_view_cell
  (lambda (b selected)
    (if (== selected 1)
        { (btn_bg b (pal P_ACCENT))
          (btn_on b (pal P_ACCENT_DIM))
          (btn_fg b (pal P_ON_ACCENT)) }
        { (btn_bg b (pal P_SURFACE))
          (btn_on b (pal P_SURFACE_PRESS))
          (btn_fg b (pal P_DIM)) })))

;; 所有控件的配色/几何同步（配色表或状态变化时调用，绘制路径不调用）
(define sync_buttons
  (lambda ()
    (define surf (pal P_SURFACE))
    (define prs (pal P_SURFACE_PRESS))
    (define edge (pal P_SURFACE_EDGE))
    (define txt (pal P_TEXT))
    (define dim (pal P_DIM))
    (define on (pal P_ON_ACCENT))
    (define acc (pal P_ACCENT))
    (define accd (pal P_ACCENT_DIM))
    (define off (pal P_ACCENT_OFF))
    (define i 0)
    ;; 顶栏：退出胶囊 / 模式胶囊
    (btn_bg btn_exit surf)
    (btn_on btn_exit prs)
    (btn_fg btn_exit txt)
    (btn_brd btn_exit edge)
    (btn_bg btn_mode surf)
    (btn_on btn_mode prs)
    (btn_fg btn_mode acc)
    (btn_brd btn_mode edge)
    ;; 底部：复位
    (btn_bg btn_reset surf)
    (btn_on btn_reset prs)
    (btn_fg btn_reset txt)
    (btn_brd btn_reset edge)
    ;; 底部：画风三分段（选中项跟随 view_mode）
    (sync_view_cell btn_v0 (if (== view_mode VIEW_PARTICLE) 1 0))
    (sync_view_cell btn_v1 (if (== view_mode VIEW_GRID) 1 0))
    (sync_view_cell btn_v2 (if (== view_mode VIEW_BOTH) 1 0))
    ;; 底部：节流开关（开=强调色底、无描边；关/自由=弱化底色 + 1px 描边，= C 版
    ;; flip_ui_button_theme 的 kind 0/1 与 border_alpha：选中态不描边）
    (if (== is_throttle 1)
        {
          (btn_bg btn_thr acc)
          (btn_on btn_thr accd)
          (btn_fg btn_thr on)
          (BTN.no_border btn_thr)
        }
        {
          (btn_bg btn_thr surf)
          (btn_on btn_thr prs)
          (btn_fg btn_thr dim)
          (btn_brd btn_thr edge)
        })
    (if (== free_mode 1) (btn_fg btn_thr dim) #f)
    ;; 底部：配色胶囊（标签为空，内容自绘）
    (btn_bg btn_pal surf)
    (btn_on btn_pal prs)
    (btn_fg btn_pal txt)
    (btn_brd btn_pal edge)
    ;; 弹层色块：底色 = 该档强调色，文字 = 其上的对比色
    (set! i 0)
    (while (< i COLOR_STYLES)
      {
        (if (== i 0) (sync_swatch btn_sw0 0) #f)
        (if (== i 1) (sync_swatch btn_sw1 1) #f)
        (if (== i 2) (sync_swatch btn_sw2 2) #f)
        (if (== i 3) (sync_swatch btn_sw3 3) #f)
        (if (== i 4) (sync_swatch btn_sw4 4) #f)
        (set! i (+ i 1))
      })
    #t))

;; 单个色块按钮的配色（按下底色 = 强调色与文字色按 70/255 混合）
(define sync_swatch
  (lambda (b i)
    (define a (style_accent i))
    (define on (style_on_accent a))
    (btn_bg b a)
    (btn_on b (d3 (idiv (+ (* (c0 a) 185) (* (c0 on) 70)) 255)
                  (idiv (+ (* (c1 a) 185) (* (c1 on) 70)) 255)
                  (idiv (+ (* (c2 a) 185) (* (c2 on) 70)) 255)))
    (btn_fg b on)
    (BTN.no_border b)
    #t))

;; 控件几何/文案（一次设定；模式胶囊的文案随 free_mode 变）
(define setup_buttons
  (lambda ()
    (define i 0)
    (define cx 0)
    (define cw 0)
    (BTN.set_font btn_exit 1)
    (BTN.set_rect btn_exit exit_x exit_y exit_w exit_h)
    (BTN.set_radius btn_exit exit_r)
    (BTN.set_label btn_exit "退出")

    (BTN.set_font btn_mode 1)
    (BTN.set_rect btn_mode mode_x mode_y mode_w mode_h)
    (BTN.set_radius btn_mode mode_r)

    (BTN.set_font btn_reset 1)
    (BTN.set_rect btn_reset reset_x btn_y reset_w btn_h_final)
    (BTN.set_radius btn_reset btn_r)
    (BTN.set_label btn_reset "复位")

    (BTN.set_font btn_v0 1)
    (BTN.set_font btn_v1 1)
    (BTN.set_font btn_v2 1)
    (BTN.set_radius btn_v0 (- btn_r 2))
    (BTN.set_radius btn_v1 (- btn_r 2))
    (BTN.set_radius btn_v2 (- btn_r 2))
    ;; 画风三分段与节流按钮的标签**自绘**（见 draw_dock）：通用控件为标签预留了
    ;; 两侧各 4px 内边距，26px 宽的格子里放不下两字（24px）→ 会被裁成空串；
    ;; C 版 ui_button 不裁剪标签（只在屏幕边缘截断），故这几处按 C 版定位自绘。
    (BTN.set_label btn_v0 "")
    (BTN.set_label btn_v1 "")
    (BTN.set_label btn_v2 "")
    (BTN.set_rect btn_v0 (+ (+ view_x 2) 0) (+ btn_y 2) (- view_cell_w 4) (- btn_h_final 4))
    (BTN.set_rect btn_v1 (+ (+ view_x view_cell_w) 2) (+ btn_y 2) (- view_cell_w 4) (- btn_h_final 4))
    (set! cx (+ view_x (* view_cell_w 2)))
    (set! cw (- (+ view_x view_w) cx))
    (BTN.set_rect btn_v2 (+ cx 2) (+ btn_y 2) (- cw 4) (- btn_h_final 4))

    (BTN.set_font btn_thr 1)
    (BTN.set_rect btn_thr thr_x btn_y thr_w btn_h_final)
    (BTN.set_radius btn_thr btn_r)

    (BTN.set_font btn_pal 1)
    (BTN.set_rect btn_pal pal_x btn_y pal_w btn_h_final)
    (BTN.set_radius btn_pal btn_r)
    (BTN.set_label btn_pal "")

    (BTN.set_font btn_sw0 1)
    (BTN.set_font btn_sw1 1)
    (BTN.set_font btn_sw2 1)
    (BTN.set_font btn_sw3 1)
    (BTN.set_font btn_sw4 1)
    (set! i 0)
    (while (< i COLOR_STYLES)
      {
        (if (== i 0) { (BTN.set_pos btn_sw0 (+ sw_x 0) sw_y)
                       (BTN.set_size btn_sw0 sw_w sw_h)
                       (BTN.set_radius btn_sw0 sw_r)
                       (BTN.set_label btn_sw0 (get_item style_names 0)) } #f)
        (if (== i 1) { (BTN.set_pos btn_sw1 (+ sw_x (+ sw_w sw_gap)) sw_y)
                       (BTN.set_size btn_sw1 sw_w sw_h)
                       (BTN.set_radius btn_sw1 sw_r)
                       (BTN.set_label btn_sw1 (get_item style_names 1)) } #f)
        (if (== i 2) { (BTN.set_pos btn_sw2 (+ sw_x (* 2 (+ sw_w sw_gap))) sw_y)
                       (BTN.set_size btn_sw2 sw_w sw_h)
                       (BTN.set_radius btn_sw2 sw_r)
                       (BTN.set_label btn_sw2 (get_item style_names 2)) } #f)
        (if (== i 3) { (BTN.set_pos btn_sw3 (+ sw_x (* 3 (+ sw_w sw_gap))) sw_y)
                       (BTN.set_size btn_sw3 sw_w sw_h)
                       (BTN.set_radius btn_sw3 sw_r)
                       (BTN.set_label btn_sw3 (get_item style_names 3)) } #f)
        (if (== i 4) { (BTN.set_pos btn_sw4 (+ sw_x (* 4 (+ sw_w sw_gap))) sw_y)
                       (BTN.set_size btn_sw4 sw_w sw_h)
                       (BTN.set_radius btn_sw4 sw_r)
                       (BTN.set_label btn_sw4 (get_item style_names 4)) } #f)
        (set! i (+ i 1))
      })
    (sync_mode_label)))

(define sync_mode_label
  (lambda ()
    (if (== free_mode 1) (BTN.set_label btn_mode "沙漏") (BTN.set_label btn_mode "自由"))
    ;; 节流按钮的文案同样自绘（"节流 开" 43px > 控件可用 42px，会被裁成"节流 …"）
    (BTN.set_label btn_thr "")
    #t))

;; ---- 背景（= flip_ui_bg：8px 条带竖向渐变，条带按全局 y 对齐）--------------

(define draw_bg
  (lambda ()
    (define y 0)
    (define ye 0)
    (define t 0)
    (define cr 0)
    (define cg 0)
    (define cb 0)
    (while (< y SH)
      {
        (set! ye (+ y 8))
        (if (> ye SH) (set! ye SH) #f)
        (set! t (if (> SH 1) (idiv (* y 255) (- SH 1)) 0))
        (set! cr (+ (pr P_BG_TOP) (idiv (* (- (pr P_BG_BOT) (pr P_BG_TOP)) t) 255)))
        (set! cg (+ (pg P_BG_TOP) (idiv (* (- (pg P_BG_BOT) (pg P_BG_TOP)) t) 255)))
        (set! cb (+ (pb P_BG_TOP) (idiv (* (- (pb P_BG_BOT) (pb P_BG_TOP)) t) 255)))
        (frect_rgb 0 y SW (- ye y) cr cg cb)
        (set! y (+ y 8))
      })))

;; ---- 舞台外框（= flip_ui_draw_stage_frame）--------------------------------

(define draw_stage_frame
  (lambda (finished sand_at_bottom)
    (define plate_x 0)
    (define plate_w 0)
    (define gcx 0)
    (define gcy 0)
    (define rg 0)
    (define pool_y 0)
    (define prr 0)
    (define i 0)
    (define y0 0)
    (define y1 0)
    (define t 0)
    (define cr 0)
    (define cg 0)
    (define cb 0)
    ;; 外框：1px 深边（完成态染强调色）+ 1px 倒角高光 + 壳体
    (if (== finished 1)
        (rr (- card_x 1) (- card_y 1) (+ card_w 2) (+ card_h 2) (+ card_r 1) P_ACCENT_DIM)
        (rr (- card_x 1) (- card_y 1) (+ card_w 2) (+ card_h 2) (+ card_r 1) P_CARD_EDGE))
    (rr_rgb card_x card_y card_w card_h card_r k_bevel_r k_bevel_g k_bevel_b)
    (rr_rgb (+ card_x 1) (+ card_y 1) (- card_w 2) (- card_h 2) (- card_r 1)
            k_case_r k_case_g k_case_b)
    ;; 上下压板
    (set! plate_x (+ (+ card_x (idiv card_r 2)) 1))
    (set! plate_w (- card_w (* 2 (+ (idiv card_r 2) 1))))
    (rr_rgb plate_x (+ card_y 1) plate_w 2 1 k_plhi_r k_plhi_g k_plhi_b)
    (frect_rgb plate_x (+ card_y 3) plate_w 1 k_pllo_r k_pllo_g k_pllo_b)
    (frect_rgb plate_x (- (+ card_y card_h) 3) plate_w 1 k_plhi_r k_plhi_g k_plhi_b)
    (rr_rgb plate_x (- (+ card_y card_h) 2) plate_w 2 1 k_pllo_r k_pllo_g k_pllo_b)
    ;; 侧边框 1px 倒角（左亮右暗）
    (frect_rgb (+ card_x 2) (+ (+ card_y card_r) 2) 1 (- card_h (* 2 (+ card_r 2))) 52 64 84)
    (frect_rgb (- (+ card_x card_w) 3) (+ (+ card_y card_r) 2) 1 (- card_h (* 2 (+ card_r 2))) 12 16 24)
    ;; 流体视口底色：上暗下更暗的竖向渐变（4 段）
    (set! i 0)
    (while (< i 4)
      {
        (set! y0 (+ fluid_y (idiv (* fluid_h i) 4)))
        (set! y1 (+ fluid_y (idiv (* fluid_h (+ i 1)) 4)))
        (set! t (* i 85))
        (set! cr (+ (pr P_FLUID_TOP) (idiv (* (- (pr P_FLUID_BOT) (pr P_FLUID_TOP)) t) 255)))
        (set! cg (+ (pg P_FLUID_TOP) (idiv (* (- (pg P_FLUID_BOT) (pg P_FLUID_TOP)) t) 255)))
        (set! cb (+ (pb P_FLUID_TOP) (idiv (* (- (pb P_FLUID_BOT) (pb P_FLUID_TOP)) t) 255)))
        (frect_rgb fluid_x y0 fluid_w (- y1 y0) cr cg cb)
        (set! i (+ i 1))
      })
    ;; 瓶颈暖光（自由模式没有瓶颈）
    (set! gcx (+ fluid_x (idiv fluid_w 2)))
    (set! gcy (+ fluid_y (idiv fluid_h 2)))
    (set! rg (idiv (min2 fluid_w fluid_h) 5))
    (if (== free_mode 0) (glow gcx gcy rg P_ACCENT 0.102) #f)
    ;; 沙池底光：跟随重力落在沙粒堆积的一侧
    (if (== sand_at_bottom 1)
        (set! pool_y (+ fluid_y (idiv (* fluid_h 74) 100)))
        (set! pool_y (+ fluid_y (idiv (* fluid_h 26) 100))))
    (set! prr (idiv (min2 fluid_w fluid_h) 4))
    (glow gcx pool_y prr P_ACCENT 0.071)
    #t))

;; ---- 沙漏实体（= flip_ui_draw_walls：6 段梯形渐变 + 玻璃内沿）--------------

(define wall_edge
  (lambda (y is_right)
    (if (<= y yn0)
        (if (== is_right 1)
            (+ fxe (/ (* (- y fy2) (- xr fxe)) (- yn0 fy2)))
            (+ fx2 (/ (* (- y fy2) (- xl fx2)) (- yn0 fy2))))
        (if (<= y yn1)
            (if (== is_right 1) xr xl)
            (if (== is_right 1)
                (+ xr (/ (* (- y yn1) (- fxe xr)) (- fye yn1)))
                (+ xl (/ (* (- y yn1) (- fx2 xl)) (- fye yn1))))))))

(define fx2 0) (define fy2 0) (define fxe 0) (define fye 0)
(define xl 0.0) (define xr 0.0) (define yn0 0.0) (define yn1 0.0)

(define setup_walls
  (lambda ()
    (set! fx2 fluid_x)
    (set! fy2 fluid_y)
    (set! fxe (+ fluid_x fluid_w))
    (set! fye (+ fluid_y fluid_h))
    (set! xl (+ fx2 (* 0.46875 fluid_w)))
    (set! xr (+ fx2 (* 0.55625 fluid_w)))
    (set! yn0 (+ fy2 (* 0.46667 fluid_h)))
    (set! yn1 (+ fy2 (* 0.5 fluid_h)))))

(define draw_walls
  (lambda ()
    (define bands 6)
    (define b 0)
    (define y0 0)
    (define y1 0)
    (define t 0.0)
    (define cr 0)
    (define cg 0)
    (define cb 0)
    (define lx0 0)
    (define lx1 0)
    (define rx0 0)
    (define rx1 0)
    (define iy0 (dround yn0))
    (define iy1 (dround yn1))
    (define ix (dround xl))
    (define ix2 (dround xr))
    (while (< b bands)
      {
        (set! y0 (+ fy2 (idiv (* fluid_h b) bands)))
        (set! y1 (+ fy2 (idiv (* fluid_h (+ b 1)) bands)))
        (set! t (/ (+ b 0.5) bands))
        (set! cr (dround (+ k_wallhi_r (* (- k_walllo_r k_wallhi_r) t))))
        (set! cg (dround (+ k_wallhi_g (* (- k_walllo_g k_wallhi_g) t))))
        (set! cb (dround (+ k_wallhi_b (* (- k_walllo_b k_wallhi_b) t))))
        (set! lx0 (dround (wall_edge y0 0)))
        (set! lx1 (dround (wall_edge y1 0)))
        (set! rx0 (dround (wall_edge y0 1)))
        (set! rx1 (dround (wall_edge y1 1)))
        (Gfx.draw_triangle fx2 y0 lx0 y0 lx1 y1 1 cr cg cb 1)
        (Gfx.draw_triangle fx2 y0 lx1 y1 fx2 y1 1 cr cg cb 1)
        (Gfx.draw_triangle fxe y0 rx0 y0 rx1 y1 1 cr cg cb 1)
        (Gfx.draw_triangle fxe y0 rx1 y1 fxe y1 1 cr cg cb 1)
        (set! b (+ b 1))
      })
    ;; 玻璃内沿：1.8px 低亮度辉光 + 1px 亮边（加色模式 3）
    (Gfx.draw_line_aa_mode fx2 fy2 xl yn0 1.8 k_rimglow_r k_rimglow_g k_rimglow_b 3)
    (Gfx.draw_line_aa_mode fx2 fy2 xl yn0 1.0 k_rim_r k_rim_g k_rim_b 3)
    (Gfx.draw_line_aa_mode xl yn0 xl yn1 1.8 k_rimglow_r k_rimglow_g k_rimglow_b 3)
    (Gfx.draw_line_aa_mode xl yn0 xl yn1 1.0 k_rim_r k_rim_g k_rim_b 3)
    (Gfx.draw_line_aa_mode xl yn1 fx2 fye 1.8 k_rimglow_r k_rimglow_g k_rimglow_b 3)
    (Gfx.draw_line_aa_mode xl yn1 fx2 fye 1.0 k_rim_r k_rim_g k_rim_b 3)
    (Gfx.draw_line_aa_mode fxe fy2 xr yn0 1.8 k_rimglow_r k_rimglow_g k_rimglow_b 3)
    (Gfx.draw_line_aa_mode fxe fy2 xr yn0 1.0 k_rim_r k_rim_g k_rim_b 3)
    (Gfx.draw_line_aa_mode xr yn0 xr yn1 1.8 k_rimglow_r k_rimglow_g k_rimglow_b 3)
    (Gfx.draw_line_aa_mode xr yn0 xr yn1 1.0 k_rim_r k_rim_g k_rim_b 3)
    (Gfx.draw_line_aa_mode xr yn1 fxe fye 1.8 k_rimglow_r k_rimglow_g k_rimglow_b 3)
    (Gfx.draw_line_aa_mode xr yn1 fxe fye 1.0 k_rim_r k_rim_g k_rim_b 3)
    ;; 颈口一线微光
    (frect_a ix iy1 (- ix2 ix) 1 P_ACCENT_DIM 110)
    ;; 压板内侧：顶部亮边 + 阴影；底部阴影 + 暗边
    (frect_rgb fluid_x fluid_y fluid_w 1 k_plhi_r k_plhi_g k_plhi_b)
    (frect_ar fluid_x (+ fluid_y 1) fluid_w 1 0 0 0 90)
    (frect_ar fluid_x (- fye 2) fluid_w 1 0 0 0 90)
    (frect_rgb fluid_x (- fye 1) fluid_w 1 k_pllo_r k_pllo_g k_pllo_b)
    #t))

;; ---- 自由模式矩形槽四壁（= flip_ui_draw_tank_edges）------------------------

(define draw_tank_edges
  (lambda ()
    (frect_rgb fluid_x (+ fluid_y 1) 1 (- fluid_h 2) k_pllo_r k_pllo_g k_pllo_b)
    (frect_rgb (- (+ fluid_x fluid_w) 1) (+ fluid_y 1) 1 (- fluid_h 2) k_pllo_r k_pllo_g k_pllo_b)
    (frect_rgb fluid_x (- (+ fluid_y fluid_h) 1) fluid_w 1 k_pllo_r k_pllo_g k_pllo_b)
    (frect_rgb fluid_x fluid_y fluid_w 1 k_plhi_r k_plhi_g k_plhi_b)
    (frect_ar fluid_x (+ fluid_y 1) fluid_w 1 0 0 0 90)
    (frect_ar fluid_x (- (+ fluid_y fluid_h) 2) fluid_w 1 0 0 0 90)
    #t))

;; ---- 前玻璃（= flip_ui_draw_glass：斜向反光 + 上下内阴影）------------------

(define draw_glass
  (lambda ()
    (define i 0)
    (define a 0)
    ;; 斜向反光：三层由宽到窄、由暗到亮（低加色值，避免压过粒子）
    (Gfx.draw_triangle (+ fluid_x (idiv (* fluid_w 4) 100)) fluid_y
                       (+ fluid_x (idiv (* fluid_w 40) 100)) fluid_y
                       (+ fluid_x (idiv (* fluid_w 60) 100)) (+ fluid_y fluid_h)
                       1 2 3 4 3)
    (Gfx.draw_triangle (+ fluid_x (idiv (* fluid_w 4) 100)) fluid_y
                       (+ fluid_x (idiv (* fluid_w 60) 100)) (+ fluid_y fluid_h)
                       (+ fluid_x (idiv (* fluid_w 26) 100)) (+ fluid_y fluid_h)
                       1 2 3 4 3)
    (Gfx.draw_triangle (+ fluid_x (idiv (* fluid_w 19) 100)) fluid_y
                       (+ fluid_x (idiv (* fluid_w 30) 100)) fluid_y
                       (+ fluid_x (idiv (* fluid_w 51) 100)) (+ fluid_y fluid_h)
                       1 3 3 5 3)
    (Gfx.draw_triangle (+ fluid_x (idiv (* fluid_w 19) 100)) fluid_y
                       (+ fluid_x (idiv (* fluid_w 51) 100)) (+ fluid_y fluid_h)
                       (+ fluid_x (idiv (* fluid_w 40) 100)) (+ fluid_y fluid_h)
                       1 3 3 5 3)
    (Gfx.draw_triangle (+ fluid_x (idiv (* fluid_w 24) 100)) fluid_y
                       (+ fluid_x (idiv (* fluid_w 27) 100)) fluid_y
                       (+ fluid_x (idiv (* fluid_w 48) 100)) (+ fluid_y fluid_h)
                       1 3 4 6 3)
    (Gfx.draw_triangle (+ fluid_x (idiv (* fluid_w 24) 100)) fluid_y
                       (+ fluid_x (idiv (* fluid_w 48) 100)) (+ fluid_y fluid_h)
                       (+ fluid_x (idiv (* fluid_w 45) 100)) (+ fluid_y fluid_h)
                       1 3 4 6 3)
    ;; 上下内阴影（逐像素 alpha）：玻璃凹陷的深度
    (set! i 1)
    (while (<= i 4)
      {
        (set! a (- 28 (* (- i 1) 7)))
        (frect_ar fluid_x (+ fluid_y i) fluid_w 1 0 0 0 a)
        (frect_ar fluid_x (- (- (+ fluid_y fluid_h) 1) i) fluid_w 1 0 0 0 a)
        (set! i (+ i 1))
      })
    ;; 自由模式的矩形槽：左右内壁也补一道内阴影
    (if (== free_mode 1)
        {
          (set! i 1)
          (while (<= i 3)
            {
              (set! a (- 22 (* (- i 1) 6)))
              (frect_ar (+ fluid_x i) (+ fluid_y 4) 1 (- fluid_h 8) 0 0 0 a)
              (frect_ar (- (- (+ fluid_x fluid_w) 1) i) (+ fluid_y 4) 1 (- fluid_h 8) 0 0 0 a)
              (set! i (+ i 1))
            })
        }
        #f)
    #t))

;; ---- 左仪表：进度竖槽（= flip_ui_draw_progress_rail）-----------------------

(define draw_progress_rail
  (lambda (progress remaining grow_up)
    (define fill_h 0)
    (define fy3 0)
    (define i 1)
    (define ty 0)
    (txtc12 "进度" lrail_cx label_cy P_DIM)
    (rr lgauge_x gauge_y gauge_w gauge_h (idiv gauge_w 2) P_TRACK)
    (set! fill_h (dround (* progress gauge_h)))
    (if (> fill_h 0)
        {
          (if (== grow_up 1)
              (set! fy3 (+ gauge_y (- gauge_h fill_h)))
              (set! fy3 gauge_y))
          (rr lgauge_x fy3 gauge_w fill_h (idiv gauge_w 2) P_ACCENT)
        }
        #f)
    (while (< i 4)
      {
        (set! ty (+ gauge_y (idiv (* gauge_h i) 4)))
        (frect_a (+ lgauge_x 1) ty (- gauge_w 2) 1 P_BG_TOP 90)
        (set! i (+ i 1))
      })
    (txtc16 txt_prog lrail_cx gauge_value_cy P_TEXT)
    (txtc12 txt_remain lrail_cx gauge_caption_cy P_DIM)
    #t))

;; 节流度 → 推钮 y（= flip_ui_slider_knob_y）
(define knob_y_of
  (lambda (value)
    (define t (/ (- value 10.0) 90.0))
    (if (< t 0.0) (set! t 0.0) #f)
    (if (> t 1.0) (set! t 1.0) #f)
    (+ gauge_y (- gauge_h (dround (* t gauge_h))))))

;; ---- 右仪表：节流度竖槽（= flip_ui_draw_throttle_rail）--------------------

(define draw_throttle_rail
  (lambda (value effective enabled)
    (define knob_y 0)
    (define fill_y 0)
    (define fill_h 0)
    (define eff_y 0)
    (define knob_w (* gauge_w 2))
    (define knob_h (* knob_r 2))
    (define kx 0)
    (define ky 0)
    (txtc12 "节流度" rrail_cx label_cy P_DIM)
    (rr rgauge_x gauge_y gauge_w gauge_h (idiv gauge_w 2) P_TRACK)
    (set! knob_y (knob_y_of value))
    (set! fill_y knob_y)
    (if (< fill_y gauge_y) (set! fill_y gauge_y) #f)
    (set! fill_h (- (+ gauge_y gauge_h) fill_y))
    (if (> fill_h 0)
        (if (== enabled 1)
            (rr rgauge_x fill_y gauge_w fill_h (idiv gauge_w 2) P_ACCENT)
            (rr rgauge_x fill_y gauge_w fill_h (idiv gauge_w 2) P_ACCENT_OFF))
        #f)
    ;; 当前自适应节流值：槽内一道细标线（关闭时不画）
    (if (== enabled 1)
        {
          (set! eff_y (knob_y_of effective))
          (frect_a (- rgauge_x 2) eff_y (+ gauge_w 4) 1 P_TEXT 120)
        }
        #f)
    ;; 推钮：横向小胶囊（比槽宽，像推子）
    (set! kx (- rrail_cx (idiv knob_w 2)))
    (set! ky (- knob_y (idiv knob_h 2)))
    (rr (- kx 1) (- ky 1) (+ knob_w 2) (+ knob_h 2) (+ (idiv knob_h 2) 1) P_BG_TOP)
    (if (== pressed UI_SLIDER)
        (if (== enabled 1)
            (rr kx ky knob_w knob_h (idiv knob_h 2) P_ACCENT)
            (rr kx ky knob_w knob_h (idiv knob_h 2) P_ACCENT_DIM))
        (if (== enabled 1)
            (rr kx ky knob_w knob_h (idiv knob_h 2) P_ACCENT)
            (rr kx ky knob_w knob_h (idiv knob_h 2) P_ACCENT_OFF)))
    (frect_a (- (+ kx (idiv knob_w 2)) 3) (+ ky (idiv knob_h 2)) 6 1
              P_ON_ACCENT (if (== enabled 1) 90 40))
    (if (== enabled 1)
        (txtc16 txt_thrv rrail_cx gauge_value_cy P_TEXT)
        (txtc16 txt_thrv rrail_cx gauge_value_cy P_DIM))
    (if (== enabled 1)
        (txtc12 txt_cur rrail_cx gauge_caption_cy P_ACCENT)
        (txtc12 txt_cur rrail_cx gauge_caption_cy P_DIM))
    #t))

;; ---- 自由模式仪表（= flip_ui_draw_free_rails）------------------------------

(define draw_free_rails
  (lambda (total)
    (define cy (+ rail_y (idiv rail_h 2)))
    (define y_label (- cy 28))
    (define y_value cy)
    (define y_caption (+ cy 24))
    (txtc12 "粒子" lrail_cx y_label P_DIM)
    (txtc16 (String.atom_to_string total) lrail_cx y_value P_TEXT)
    (txtc12 "矩形槽" lrail_cx y_caption P_DIM)
    (txtc12 "模式" rrail_cx y_label P_DIM)
    (txtc16 "自由" rrail_cx y_value P_ACCENT)
    (txtc12 "无节流" rrail_cx y_caption P_DIM)
    #t))

;; ---- 顶栏（= flip_ui_draw_header）-----------------------------------------

(define draw_header
  (lambda (elapsed running)
    (define total_sec (idiv elapsed 1000))
    (define mm (idiv total_sec 60))
    (define ss (Math.floor (mod total_sec 60)))
    (define cs (idiv (Math.floor (mod elapsed 1000)) 10))
    (define chip_cy (+ chip_y (idiv chip_h 2)))
    (define tw (seg_str_w))
    (define th (seg_str_h))
    (define cw (dround (* 3 half_w)))
    (define tx 0)
    (define dw (+ seg_len (* 2 seg_thick)))
    (define colw (idiv dw 2))
    ;; 标题
    (txt16 "电子沙漏" title_x title_y P_TEXT)
    ;; 状态胶囊
    (if (== running 1)
        {
          (rr chip_x chip_y chip_w chip_h (idiv chip_h 2) P_SURFACE)
          (rr chip_x chip_y chip_w chip_h (idiv chip_h 2) P_SURFACE_EDGE)
          (rr (+ chip_x 1) (+ chip_y 1) (- chip_w 2) (- chip_h 2) (- (idiv chip_h 2) 1) P_SURFACE)
          (cir (+ chip_x (idiv chip_h 2)) chip_cy (idiv chip_h 6) P_ACCENT)
          (txtc12 "运行中" (+ (+ chip_x (idiv chip_w 2)) (idiv chip_h 4)) chip_cy P_DIM)
        }
        {
          (rr chip_x chip_y chip_w chip_h (idiv chip_h 2) P_ACCENT)
          (cir (+ chip_x (idiv chip_h 2)) chip_cy (idiv chip_h 6) P_ON_ACCENT)
          (txtc12 "已完成" (+ (+ chip_x (idiv chip_w 2)) (idiv chip_h 4)) chip_cy P_ON_ACCENT)
        })
    ;; 模式切换胶囊（文字是"将要切换到的模式"）
    (if (== pressed UI_MODE)
        (btn_brd btn_mode (pal P_ACCENT))
        (btn_brd btn_mode (pal P_SURFACE_EDGE)))
    (BTN.draw_state btn_mode (== pressed UI_MODE))
    ;; 数码计时：MM:SS + 百分秒（右对齐到退出按钮左侧）
    (set! tx (- timer_right (+ (+ tw (* 2 seg_gap)) cw)))
    (if (< tx (+ (+ mode_x mode_w) 2)) (set! tx (+ (+ mode_x mode_w) 2)) #f)
    (if (== running 1)
        {
          (seg_draw_2 mm tx timer_y (pr P_TIMER) (pg P_TIMER) (pb P_TIMER))
          (seg_colon (+ tx (* 2 (+ dw seg_gap))) timer_y seg_len seg_thick
                     (pr P_TIMER) (pg P_TIMER) (pb P_TIMER))
          (seg_draw_2 ss (+ (+ tx (* 2 (+ dw seg_gap))) (+ colw seg_gap)) timer_y
                      (pr P_TIMER) (pg P_TIMER) (pb P_TIMER))
        }
        {
          (seg_draw_2 mm tx timer_y (pr P_ACCENT) (pg P_ACCENT) (pb P_ACCENT))
          (seg_colon (+ tx (* 2 (+ dw seg_gap))) timer_y seg_len seg_thick
                     (pr P_ACCENT) (pg P_ACCENT) (pb P_ACCENT))
          (seg_draw_2 ss (+ (+ tx (* 2 (+ dw seg_gap))) (+ colw seg_gap)) timer_y
                      (pr P_ACCENT) (pg P_ACCENT) (pb P_ACCENT))
        })
    (if (not (== cs cache_cs))
        { (set! cache_cs cs)
          (set! txt_cs (String.concat "." (pad2 cs))) } #f)
    (txt12 txt_cs (+ (+ tx tw) (* 2 seg_gap)) (+ timer_y (- th 13)) P_DIM)
    ;; 退出胶囊
    (if (== pressed UI_EXIT)
        {
          (btn_fg btn_exit (pal P_ACCENT))
          (btn_brd btn_exit (pal P_ACCENT))
        }
        {
          (btn_fg btn_exit (pal P_TEXT))
          (btn_brd btn_exit (pal P_SURFACE_EDGE))
        })
    (BTN.draw_state btn_exit (== pressed UI_EXIT))
    ;; 顶栏分隔线（半透明黑，深浅主题用不同 alpha）
    (Gfx.rounded_rect 0 (- header_h 1) SW 1 0 0 0 0 0 0 0 sep_alpha)
    #t))

;; ---- 底部控制条（= flip_ui_draw_dock）-------------------------------------

;; 按状态在 (cx,cy) 居中画标签（按下时整体下沉 1px，= ui_button 的 press_text_dy）
(define btn_label
  (lambda (cx cy s i pressed)
    (if pressed
        (txtc12 s cx (+ cy 1) i)
        (txtc12 s cx cy i))
    #t))

;; 画风三分段的格子标签（选中项 = 强调色上的对比色，其余弱化色）
(define seg_label
  (lambda (i)
    (define cx (+ (+ view_x (* i view_cell_w)) (idiv view_cell_w 2)))
    (define cy (+ btn_y (idiv btn_h_final 2)))
    (define s "")
    (define ci P_DIM)
    (if (== i 0) (set! s "粒子") #f)
    (if (== i 1) (set! s "网格") #f)
    (if (== i 2) (set! s "叠加") #f)
    (if (== view_mode i) (set! ci P_ON_ACCENT) (set! ci P_DIM))
    (txtc12 s cx cy ci)
    #t))

;; 节流按钮的文案与文字色（关/自由模式弱化，按下时恢复主色，与 C 版的 kind=1 一致）
(define thr_text
  (lambda ()
    (if (== free_mode 1) "节流 -"
        (if (== is_throttle 1) "节流 开" "节流 关"))))

(define thr_text_color
  (lambda ()
    (if (== is_throttle 1) P_ON_ACCENT
        (if (== pressed UI_THROTTLE) P_TEXT P_DIM))))

(define draw_dock
  (lambda (flow)
    (define gx view_x)
    (define gy btn_y)
    (define gw view_w)
    (define gh btn_h_final)
    ;; 复位
    (BTN.draw_state btn_reset (== pressed UI_RESET))
    ;; 画风：三分段控件（容器底 + 1px 描边 + 三个格子）
    (rr gx gy gw gh btn_r P_SURFACE)
    (rr gx gy gw gh btn_r P_SURFACE_EDGE)
    (rr (+ gx 1) (+ gy 1) (- gw 2) (- gh 2) (- btn_r 1) P_SURFACE)
    (BTN.draw_state btn_v0 (and (== pressed UI_VIEW) (== pressed_view VIEW_PARTICLE)))
    (BTN.draw_state btn_v1 (and (== pressed UI_VIEW) (== pressed_view VIEW_GRID)))
    (BTN.draw_state btn_v2 (and (== pressed UI_VIEW) (== pressed_view VIEW_BOTH)))
    ;; 三段标签（选中项 = 强调色上的对比色；其余弱化色；按下不改变文字色，与 C 版一致）
    (seg_label 0)
    (seg_label 1)
    (seg_label 2)
    ;; 节流开关
    (BTN.draw_state btn_thr (== pressed UI_THROTTLE))
    (btn_label (+ thr_x (idiv thr_w 2)) (+ btn_y (idiv btn_h_final 2)) (thr_text) (thr_text_color) (== pressed UI_THROTTLE))
    ;; 配色胶囊（底板由控件画，圆点 + 文字自绘）
    (BTN.draw_state btn_pal (== pressed UI_PALETTE))
    (set! gx (- (+ pal_x (idiv pal_w 2)) 16))
    (cir (+ gx 3) (+ btn_y (idiv btn_h_final 2)) 3 P_ACCENT)
    (txt12 "配色" (+ gx 9) (- (+ btn_y (idiv btn_h_final 2)) 7) P_TEXT)
    ;; 流量读数
    (txtc12 "流量" stat_cx stat_y1 P_DIM)
    (if (< flow 0.5)
        (txtc12 txt_flow stat_cx stat_y2 P_DIM)
        (txtc12 txt_flow stat_cx stat_y2 P_ACCENT))
    #t))

;; ---- 配色选择弹层（= flip_ui_draw_picker：模态遮罩 + 居中卡片 + 5 个色块）--

(define draw_picker
  (lambda ()
    (define i 0)
    (define sx 0)
    ;; 遮罩
    (frect_ar 0 0 SW SH 0 0 0 110)
    ;; 卡片
    (rr (- pick_x 1) (- pick_y 1) (+ pick_w 2) (+ pick_h 2) (+ pick_r 1) P_CARD_EDGE)
    (rr pick_x pick_y pick_w pick_h pick_r P_SURFACE)
    (txt12 "色彩风格" pick_title_x pick_title_y P_TEXT)
    (set! i 0)
    (while (< i COLOR_STYLES)
      {
        (set! sx (+ sw_x (* i (+ sw_w sw_gap))))
        (if (== i color_style)
            (rr (- sx 2) (- sw_y 2) (+ sw_w 4) (+ sw_h 4) (+ sw_r 2) P_TEXT)
            #f)
        (if (== i 0) (BTN.draw_state btn_sw0 (== i picker_pressed)) #f)
        (if (== i 1) (BTN.draw_state btn_sw1 (== i picker_pressed)) #f)
        (if (== i 2) (BTN.draw_state btn_sw2 (== i picker_pressed)) #f)
        (if (== i 3) (BTN.draw_state btn_sw3 (== i picker_pressed)) #f)
        (if (== i 4) (BTN.draw_state btn_sw4 (== i picker_pressed)) #f)
        (set! i (+ i 1))
      })
    #t))

;; ---- 画风切换（= flip_ui_apply_view）--------------------------------------

(define apply_view
  (lambda (mode)
    (define m mode)
    (if (< m 0) (set! m 0) #f)
    (if (> m 2) (set! m 2) #f)
    (set! view_mode m)
    (if (== m VIEW_PARTICLE) { (set! show_grid 0) (set! show_particles 1) } #f)
    (if (== m VIEW_GRID) { (set! show_grid 1) (set! show_particles 0) } #f)
    (if (== m VIEW_BOTH) { (set! show_grid 1) (set! show_particles 1) } #f)
    (sync_view_cell btn_v0 (if (== view_mode VIEW_PARTICLE) 1 0))
    (sync_view_cell btn_v1 (if (== view_mode VIEW_GRID) 1 0))
    (sync_view_cell btn_v2 (if (== view_mode VIEW_BOTH) 1 0))
    #t))

;; ---- 复位/初始化（= ui_flip_init）----------------------------------------

(define init_sim
  (lambda ()
    (define seed 0)
    (set! start_ts clk)
    (set! stop_ts 0)
    (set! is_running 1)
    (set! alarm_count 0)
    (set! alarm_phase 0)
    (set! last_upper_count -1)
    (set! last_upper_ts clk)
    (set! flow_per_sec 0.0)
    (set! pressed UI_NONE)
    (set! slider_active 0)
    (set! picker_open 0)
    (set! picker_pressed UI_NONE)
    (set! seed (Math.floor (mod clk 100000)))
    (if (== free_mode 1)
        (Flip.init (/ SW SH) 1.0 FLIP_RESOLUTION seed 0)
        (Flip.init (/ SW SH) 1.0 FLIP_RESOLUTION seed 1))
    #t))

;; ---- 每帧绘制（= ui_flip_render_frame）------------------------------------

(define draw
  (lambda ()
    (define elapsed 0)
    (define cur 0)
    (define total 0)
    (define progress 0.0)
    (define remaining 0)
    (define dt 0.0)
    (define thr 0)
    (define dtms 0)
    (define finished 0)
    (define sand_bottom 0)
    ;; 主题跟随宿主全局设置（深/浅色）
    (if (not (== (Flip.theme) is_light))
        { (set! is_light (Flip.theme)) (apply_palette) } #f)
    (set! finished (if (== is_running 1) 0 1))
    (set! sand_bottom (if (<= gravity_y 0.0) 1 0))
    ;; ---- 背景 + 舞台外框 ----
    (draw_bg)
    (draw_stage_frame finished sand_bottom)
    ;; ---- 流体：只画进舞台视口（视口与屏幕同宽高比 ⇒ 物理参数不变）----
    (if (== free_mode 1)
        (set! dt FLIP_DT_FREE)
        (if (== is_throttle 1) (set! dt FLIP_DT_THROTTLE) (set! dt FLIP_DT_NORMAL)))
    (set! thr (if (== free_mode 1) 0 (if (== is_throttle 1) throttle 0)))
    (Flip.color color_style)
    (Flip.step gravity_x gravity_y dt 0.8 20 2 1.0 1 1
               show_particles show_grid thr
               fluid_x fluid_y fluid_w fluid_h)
    (set! upper_count (Flip.upper))
    (set! lower_count (Flip.lower))
    ;; 沙漏实体 / 矩形槽四壁盖在粒子之上；前玻璃再压一层
    (if (== free_mode 1) (draw_tank_edges) (draw_walls))
    (draw_glass)
    ;; ---- 沙漏重置判定；自由模式没有"流完"，计时器只做秒表 ----
    (if (== free_mode 1)
        { (set! stop_ts 0) (set! is_running 1) }
        (if (or (and (< lower_count 1) (< gravity_y 0.0))
                (and (< upper_count 1) (> gravity_y 0.0)))
            { (set! start_ts clk)
              (set! stop_ts 0)
              (set! is_running 1)
              (set! alarm_count 0) }
            (if (or (and (< upper_count 1) (< gravity_y 0.0))
                    (and (< lower_count 1) (> gravity_y 0.0)))
                {
                  (if (== stop_ts 0) (set! stop_ts clk) #f)
                  (set! is_running 0)
                }
                #f)))
    ;; ---- 计时 ----
    (set! cur (if (== is_running 1) clk stop_ts))
    (if (< cur start_ts) (set! cur start_ts) #f)
    (set! elapsed (- cur start_ts))
    ;; ---- 每 1000ms 统计一次粒子流量（首拍只建立基线）----
    (if (< last_upper_count 0)
        { (set! flow_per_sec 0.0)
          (set! last_upper_count upper_count)
          (set! last_upper_ts clk) }
        (if (>= (- clk last_upper_ts) 1000)
            {
              (set! dtms (- clk last_upper_ts))
              (if (> dtms 0)
                  (set! flow_per_sec (/ (* (- upper_count last_upper_count) 1000.0) dtms))
                  #f)
              (set! last_upper_count upper_count)
              (set! last_upper_ts clk)
            }
            #f))
    ;; ---- 沙漏进度：相对重力方向，已落下的沙量占比 ----
    (set! total (+ upper_count lower_count))
    (set! progress 0.0)
    (if (> total 0)
        (if (<= gravity_y 0.0)
            (set! progress (/ lower_count total))
            (set! progress (/ upper_count total)))
        #f)
    (if (<= gravity_y 0.0)
        (set! remaining upper_count)
        (set! remaining lower_count))
    ;; 根据沙漏进度调整节流度（自由模式关闭全部节流机制）
    (if (== free_mode 1)
        (set! throttle 0)
        (set! throttle (dround (+ (* (* (- 1.0 init_throttle) progress) progress) init_throttle))))
    ;; ---- 到时提醒（非阻塞状态机：跨帧推进震动节奏）----
    (if (and (== free_mode 0) (== is_running 0) (== is_throttle 1) (< alarm_count 6))
        (if (and (>= stop_ts start_ts) (>= (- stop_ts start_ts) 3000))
            {
              (if (== alarm_phase 0)
                  { (Flip.vibrate 222)
                    (set! alarm_phase_ts clk)
                    (set! alarm_phase 1) }
                  (if (and (== alarm_phase 1) (>= (- clk alarm_phase_ts) 600))
                      { (Flip.vibrate 0)
                        (set! alarm_phase_ts clk)
                        (set! alarm_phase 2) }
                      (if (and (== alarm_phase 2) (>= (- clk alarm_phase_ts) 600))
                          { (set! alarm_count (+ alarm_count 1))
                            (set! alarm_phase 0) }
                          #f)))
            }
            #f)
        (if (not (== alarm_phase 0))
            { (Flip.vibrate 0) (set! alarm_phase 0) }
            #f))
    ;; ---- 文本缓存 ----
    (refresh_texts progress remaining init_throttle throttle (Math.abs flow_per_sec))
    ;; ---- chrome：顶栏 / 左右仪表 / 底部控制条 ----
    (draw_header elapsed is_running)
    (if (== free_mode 1)
        (draw_free_rails total)
        {
          (draw_progress_rail progress remaining sand_bottom)
          (draw_throttle_rail init_throttle throttle is_throttle)
        })
    (draw_dock (Math.abs flow_per_sec))
    ;; 配色选择弹层（模态）：画在全部 chrome 之上
    (if (== picker_open 1) (draw_picker) #f)
    (Gfx.refresh)
    #t))

;; ---- 触屏命中（= flip_ui_hit / flip_ui_view_index / flip_ui_swatch_hit）----

(define in_rect
  (lambda (x y w h px py)
    (and (>= px x) (< px (+ x w)) (>= py y) (< py (+ y h)))))

(define hit_ui
  (lambda (x y)
    (if (in_rect exit_x exit_y exit_w exit_h x y) UI_EXIT
        (if (in_rect mode_x mode_y mode_w mode_h x y) UI_MODE
            (if (and (>= y btn_y) (< y (+ btn_y btn_h_final)))
                (if (in_rect reset_x btn_y reset_w btn_h_final x y) UI_RESET
                    (if (in_rect view_x btn_y view_w btn_h_final x y) UI_VIEW
                        (if (and (== free_mode 0) (in_rect thr_x btn_y thr_w btn_h_final x y))
                            UI_THROTTLE
                            (if (in_rect pal_x btn_y pal_w btn_h_final x y)
                                UI_PALETTE
                                UI_NONE))))
                (if (and (== free_mode 0)
                         (>= x rrail_x) (< x (+ rrail_x rrail_w))
                         (>= y (- gauge_y knob_r)) (<= y (+ (+ gauge_y gauge_h) knob_r)))
                    UI_SLIDER
                    UI_NONE))))))

(define view_index_of
  (lambda (x)
    (define rel 0)
    (define idx 0)
    (if (< x view_x) 0
        {
          (set! rel (- x view_x))
          (if (>= rel view_w) 2
              {
                (set! idx (idiv rel (if (> view_cell_w 0) view_cell_w 1)))
                (if (< idx 0) (set! idx 0) #f)
                (if (> idx 2) (set! idx 2) #f)
                idx
              })
        })))

(define swatch_hit
  (lambda (x y)
    (define i 0)
    (define r UI_NONE)
    (while (< i COLOR_STYLES)
      {
        (if (in_rect (+ sw_x (* i (+ sw_w sw_gap))) sw_y sw_w sw_h x y) (set! r i) #f)
        (set! i (+ i 1))
      })
    r))

;; 节流度滑杆：把触点 y 换算成 10~100（= flip_ui_slider_set）
(define slider_set
  (lambda (y)
    (define t (/ (- (+ gauge_y gauge_h) y) (if (> gauge_h 0) gauge_h 1)))
    (define v 0)
    (if (< t 0.0) (set! t 0.0) #f)
    (if (> t 1.0) (set! t 1.0) #f)
    (set! v (+ 10 (dround (* t 90.0))))
    (if (< v 10) (set! v 10) #f)
    (if (> v 100) (set! v 100) #f)
    (set! init_throttle v)
    #t))

;; ---- 控件动作（= ui_flip_event_handler 的松手沿结算）----------------------

(define toggle_mode
  (lambda ()
    (set! free_mode (if (== free_mode 1) 0 1))
    (sync_mode_label)
    (sync_buttons)
    (init_sim)
    #t))

;; 收尾（停定时器/关马达/释放求解器）。**只做一次**，两条退出路径共用。
(define cleanup
  (lambda ()
    (if (== exiting 1) #t
        {
          (set! exiting 1)
          (if (> timer 0) (System.clear_timeout timer) #f)
          (set! timer 0)
          (Flip.vibrate 0)
          (Flip.cleanup)
          (display "[hourglass] exit")
          (newline)
        })))

;; 退出：先弹**宿主全局退出确认框**（与其它灵机 App 完全一致）。
;; (App.exit) 是阻塞调用：确认框存续期间本虚拟机进程挂起，界面由宿主控件负责；
;;   · 确认 → 收尾 + (App.exit_now)（宿主在本帧末销毁实例、回主菜单或返回链上的上一个 App）；
;;   · 留下 → 立即重绘一帧（确认框是叠加画的，关掉后画面还留着框的像素）；
;;   · 后台 → (App.exit) 返回 #f 且宿主置"切后台"，实例冻结保留（本帧末回主菜单，
;;     主菜单图标带运行角标；再从菜单点进来恢复同一实例）。
(define request_exit
  (lambda ()
    (if (== exiting 1) #t
        {
          (Touch.take_release)          ; 先结束本次按钮手势，避免返回后旧分支再次进入
          (if (App.exit)
              {
                (cleanup)
                (App.exit_now)
              }
              (draw))
        })))

(define do_action
  (lambda (hit)
    (if (== hit UI_EXIT) (request_exit) #f)
    (if (== hit UI_RESET) (init_sim) #f)
    (if (== hit UI_VIEW) (apply_view pressed_view) #f)
    (if (== hit UI_THROTTLE)
        {
          (if (== free_mode 0)
              {
                (set! is_throttle (if (== is_throttle 1) 0 1))
                (sync_mode_label)
                (sync_buttons)
              }
              #f)
        }
        #f)
    (if (== hit UI_PALETTE) { (set! picker_open 1) (set! picker_pressed UI_NONE) } #f)
    (if (== hit UI_MODE) (toggle_mode) #f)
    #t))

;; ---- 触屏（按下锁存 + 松手沿结算；= flip_ui_event_handler 的触屏段）-------

(define handle_picker_touch
  (lambda ()
    (define down (Touch.take_press))
    (define up (Touch.take_release))
    (define px 0)
    (define py 0)
    (define idx 0)
    (define rel 0)
    (if down (set! picker_pressed (swatch_hit (Touch.x) (Touch.y))) #f)
    (if up
        {
          (set! px (Touch.x))
          (set! py (Touch.y))
          (set! idx picker_pressed)
          (set! rel (swatch_hit px py))
          (set! picker_pressed UI_NONE)
          (if (and (>= idx 0) (== idx rel))
              {
                (set! color_style idx)
                (set! picker_open 0)
                (apply_palette)
                (Flip.color color_style)
              }
              (if (not (in_rect pick_x pick_y pick_w pick_h px py))
                  (set! picker_open 0)
                  #f))
        }
        #f)
    #t))

(define handle_touch
  (lambda ()
    (define down (Touch.take_press))
    (define up (Touch.take_release))
    (define px 0)
    (define py 0)
    (define hit UI_NONE)
    (define rel_hit UI_NONE)
    (define same #f)
    (set! px (Touch.x))
    (set! py (Touch.y))
    (if down
        {
          (set! pressed (hit_ui px py))
          (set! slider_active 0)
          (if (== pressed UI_VIEW) (set! pressed_view (view_index_of px)) #f)
          (if (== pressed UI_SLIDER)
              { (set! slider_active 1) (slider_set py) }
              #f)
        }
        #f)
    (if (and (== slider_active 1) (Touch.is_pressed)) (slider_set (Touch.y)) #f)
    (if up
        {
          (set! hit pressed)
          (if (== hit UI_SLIDER)
              (set! slider_active 0)
              (if (not (== hit UI_NONE))
                  {
                    (set! rel_hit (hit_ui px py))
                    (set! same (== rel_hit hit))
                    (if (and (== hit UI_VIEW)
                             (not (== (view_index_of px) pressed_view)))
                        (set! same #f)
                        #f)
                    (if same (do_action hit) #f)
                  }
                  #f))
          (set! pressed UI_NONE)
          (set! slider_active 0)
        }
        #f)
    #t))

;; ---- 实体键盘兜底（= ui_flip_event_handler 的键盘段）----------------------

(define handle_one_key
  (lambda (k)
    ;; ESC 的"退出"语义归宿主返回请求（(App.back_requested) → EX → 全局确认框），
    ;; 这里只处理"弹层打开时 ESC 关弹层"，并开启守卫窗口吃掉这次手势的另一路。
    (if (== k 27)
        (if (> esc_guard 0)
            #f                                       ; 已由返回请求这一路处理
            (if (== picker_open 1)
                { (set! picker_open 0) (set! esc_guard 3) }
                #f))
        #f)
    (if (== k 3) (apply_view (Math.floor (mod (+ view_mode 1) 3))) #f)     ; ←
    (if (== k 4) (apply_view (Math.floor (mod (+ view_mode 2) 3))) #f)     ; →
    (if (== k 49)                                                          ; '1'
        (if (== free_mode 0)
            {
              (set! is_throttle (if (== is_throttle 1) 0 1))
              (sync_mode_label)
              (sync_buttons)
            }
            #f)
        #f)
    (if (== k 50) (toggle_mode) #f)                                        ; '2'
    (if (== k 5)                                                           ; CTRL
        {
          (set! init_throttle (+ init_throttle 10))
          (if (> init_throttle 100) (set! init_throttle 10) #f)
        }
        #f)
    (if (== k 13) (init_sim) #f)                                           ; ENTER
    #t))

(define handle_keys
  (lambda ()
    (define k (Key.take_press))
    (while (not (== k 0))
      {
        (handle_one_key k)
        (set! k (Key.take_press))
      })))

;; ---- 重力（= C 版非 ESP32 分支：Imu 屏幕系重力 → flip 世界系）-------------

(define read_gravity
  (lambda ()
    (define gxs 0.0)
    (define gys 0.0)
    (set! gxs (Imu.gravity_x))
    (set! gys (Imu.gravity_y))
    (if (number? gxs) (set! gravity_x gxs) (set! gravity_x 0.0))
    ;; flip.c 的世界坐标 y 向上为正，Imu 给的是屏幕系 y 向下 → y 分量取反
    (if (number? gys) (set! gravity_y (- 0 gys)) (set! gravity_y -9.8))
    #t))

;; ---- 每拍 ----------------------------------------------------------------

(define tick
  (lambda ()
    (define now 0)
    (define dt 0)
    ;; ① 逻辑时钟（32 位宿主的 System.timestamp = 纪元毫秒 mod 2^27）
    (set! now (System.timestamp))
    (set! dt (- now prev_now))
    (if (< dt 0) (set! dt (+ dt TS_WRAP)) #f)
    (set! prev_now now)
    (if (< dt 1) (set! dt 1) #f)
    (if (> dt 250) (set! dt 250) #f)
    (set! clk (+ clk dt))
    ;; ② 姿态 → 重力
    (read_gravity)
    ;; ③ 配色弹层是模态：它打开期间的返回请求只用来关弹层（取走即清零，EX 就看不到了）
    (if (== picker_open 1)
        (if (App.back_requested)
            { (set! picker_open 0) (set! esc_guard 3) }
            #f)
        #f)
    ;; ④ 输入：配色弹层打开时先吃掉触屏与 ESC
    (handle_keys)
    (if (== picker_open 1) (handle_picker_touch) (handle_touch))
    ;; ⑤ 守卫窗口：ESC 手势的另一路（键码/返回请求可能分两拍到）在窗口内一律吃掉
    (if (> esc_guard 0)
        {
          (if (App.back_requested) #f #f)   ; 取走即清零
          (set! esc_guard (- esc_guard 1))
        }
        #f)
    ;; ⑥ 硬 A/ESC 的返回请求 → 宿主全局退出确认框；从后台/挂起恢复 → 补一帧
    (EX.check)
    ;; ⑦ 绘制（33ms 一拍 = C 版 30fps 节流）
    (if (>= clk next_draw_ts)
        {
          (set! next_draw_ts (+ clk TICK_MS))
          (draw)
        }
        #f)
    ;; ⑧ 诊断行（供宿主回归台/浏览器 e2e 做数值断言）
    (if (>= clk next_diag_ts)
        {
          (set! next_diag_ts (+ clk DIAG_MS))
          (display "[hourglass] up=") (display upper_count)
          (display " lo=") (display lower_count)
          (display " run=") (display is_running)
          (display " thr=") (display throttle)
          (display " on=") (display is_throttle)
          (display " init=") (display init_throttle)
          (display " flow=") (display (Math.to_fixed flow_per_sec 1))
          (display " free=") (display free_mode)
          (display " style=") (display color_style)
          (display " view=") (display view_mode)
          (display " alarm=") (display alarm_count)
          (display " gx=") (display (Math.to_fixed gravity_x 1))
          (display " gy=") (display (Math.to_fixed gravity_y 1))
          (display " light=") (display is_light)
          (display " t=") (display clk)
          (newline)
        }
        #f)))

;; ---- 启动 ----------------------------------------------------------------

(set! prev_now (System.timestamp))
(set! clk 0)
(set! next_draw_ts 0)
(set! next_diag_ts 0)
(set! is_light (Flip.theme))
(apply_palette)
(setup_buttons)
(setup_walls)
(sync_buttons)
(init_sim)
;; 退出通道：EX 负责硬 A/ESC 的返回请求、恢复重绘与两段式收尾；
;; 它自带的右上角按钮隐去（本 App 的「退出」胶囊自绘，版面与 C 版一致）。
(EX.install_with draw)
(EX.on_exit cleanup)
(EX.set_shown 0)
(draw)
(set! timer (System.set_interval TICK_MS (lambda () (tick))))
(display "[hourglass] start tick=") (display TICK_MS)
(display " res=") (display FLIP_RESOLUTION)
(display " sw=") (display SW) (display "x") (display SH)
(newline)
