;@id=globe
;@title=玲珑地球仪
;@version=2026-12-31
;; ============================================================================
;; 玲珑地球仪（Globe）—— 灵机应用程序
;;
;; 一枚"玲珑地球仪"：观察者悬在地球**任意一点的正上方**俯视球心，**旋转角任意**
;;（画面"上方"指向哪由 view_roll 决定，0 = 正北朝上）。画面里的地球就是此刻真实的
;; 那一面 —— 晨昏线的位置与倾角由**当前 UTC 时间**经星历解算得到，夜半球的城市灯光
;; 落在晨昏线的夜侧，大气散射的蓝色边缘与海面太阳反光随太阳方位实时变化。
;; 云层（低云 + 高空卷云）可开关；不做极光/闪电（按需求范围）。
;;
;; 画面构成（**任意分辨率/任意字号自适应**；地球半径 = 90px × GSC、球心在屏幕正中）：
;;   · 地表：NASA Blue Marble（无云）1° 网格 —— 数据在 app/lib/earth_tex.scm（生成物）
;;   · 夜灯：NASA Black Marble 1° 网格 —— 同一份贴图的第四通道（含水面标记）
;;   · 大气：**视线方向的空气柱密度**（Kasten 型空气量）+ 大气自身照明 → 色调映射加色。
;;     天顶方向只有淡淡一层蓝，掠射方向空气量陡增 ⇒ 视圆盘亮区内部是宝石蓝的散射光，
;;     最外圈过曝成青白，圆盘边缘"化开"（大气厚度按视觉需求夸大，HS=0.033R）。
;;   · 极光：南北**地磁极**周围的极光椭圆（绿色 557.7nm / 红色 630.0nm），用三层同心
;;     发射壳（86/201/277km）近似幕帘的**垂直结构** —— 侧视时是下绿上红、有厚度、
;;     能高出地平线的幕墙，俯视时是略微展开的椭圆环。只在暗侧可见（极昼看不到）。
;;     详见下方「极光」常量块。
;;   · 反光：海面（贴图蓝通道占优处）按半角向量做镜面高光，光斑位置即真实太阳反光点
;;   · 星空：几十颗暗星（只画在辉光窗之外，重绘地球擦不到）
;;   · 空间站：中国空间站（CSS / 天和核心舱，NORAD 48274）的**轨道环 + 此刻的真实位置**。
;;     两行根数（TLE）内嵌在 app/lib/orbit.scm，位置**完全本地推算**（开普勒方程 +
;;     J2 长期摄动，不联网），随时刻推进；时间机器拖动时也跟着走。
;;     轨道按**真实物理比例**绘制：与地球同一把尺（1 px ≈ 70.9 km），所以 388 km 的
;;     轨道高度在画面上只有 5.5 px —— 轨道环就贴着地球边缘外面一小圈（这是真实比例，
;;     不是画小了）。被地球挡住的弧段不画（正交投影：天顶分量 < 0 且在视盘内）。
;;     左下角给出推算值：距地高度 / 轨道速度 / 星下点大地纬经度。
;;   · HUD：顶栏（高 = 1.6×中号行高）内左侧**北京日期 + 时刻**（YYYY-MM-DD / hh:mm:ss
;;     两行）、正中**视角读数**（整数度）、右侧「退出」按钮；底部信息行右端时间徽标
;;     （暂停或 ±h:mm，琥珀色；时间机器的键位仍在，只是不再占按钮）
;;   · 底部控制条（5 枚，矩形在底栏内垂直居中）：[-15°] [+15°] [复位] [有云/无云] [空间站]
;;   · 右上角：「退出」（app/lib/exit.scm 画在右上角，随屏宽定位）
;;
;; 相机（视点在任意点、任意滚转角）：
;;   观察者在 (φ0, λ0) 正上方沿径向俯视球心（正交投影，视圆盘半径固定 = R 像素）。
;;   设屏幕右向/上向单位向量 = (cosρ·E - sinρ·N, sinρ·E + cosρ·N)（ρ = 滚转角，
;;   E/N = 视点局部系的东/北），则屏幕偏移 (dx,dy) 处：
;;       p  = dx/R,  qs = -dy/R,  q = p² + qs²
;;       xE =  p·cosρ + qs·sinρ      球面点法向的"东"分量
;;       xN = -p·sinρ + qs·cosρ      球面点法向的"北"分量
;;       xU = sqrt(1 - q)            天顶分量（正对观察者；q≤1 时在球面上）
;;   ⇒  sinLat = sinφ0·xU + cosφ0·xN          （贴图行号 ∝ sinLat，省掉 asin）
;;       Δλ     = atan2(xE, cosφ0·xU - sinφ0·xN)（经度偏移，贴图列 = λ + 60）
;;   φ0=0、λ0=120°E、ρ=0 时它逐式退化为原来的定点公式（u→xE、sinLat→xN、w→xU）。
;;   **着色内核全部在视点局部系里做**（dot = n·s、(e,n) 切平面分量、半角向量），
;;   所以只需要把太阳方向投影到当前视点的东/北/天：
;;     · 太阳赤纬 δ、赤经 α ← (Ephem.sun_equatorial)；GMST ← (Ephem.set_gmst)
;;     · 次太阳点经度 λs = α - GMST，与视点的经度差 Δ = λs - λ0
;;     · sEast = cosδ·sinΔ,  sNorth = -sinφ0·cosδ·cosΔ + cosφ0·sinδ,
;;       sUp = cosφ0·cosδ·cosΔ + sinφ0·sinδ
;;   逐像素 dot = n·s 就是太阳天顶角余弦：>0 昼、<0 夜；dot=0 的大圆在屏幕上的投影
;;   即晨昏线（一个椭圆），dot∈[-0.2,0] 是暮光过渡带。
;;
;; 渲染节奏（为什么不是每帧整屏重算）：太阳在屏幕上每分钟只移动 0.4 像素，所以：
;;     · 场景（球体/大气）每 SCENE_S=30 秒重算一次，按 STRIP 条带顺序绘制、每条推屏
;;       （时间片不足时由宿主自动跨帧续跑）；逐像素内核做了**数值逐位等价**的优化
;;       （局部槽化热循环、精确常量折叠、复用逐位相同的子表达式），WASM 实测较原版
;;       快约 4 倍，且画质/像素与原版完全一致；
;;     · 只有左上角时钟每秒钟重画两行字（fill_rect + draw_text，脏区极小）。
;;   稳态 CPU 占用几个百分点（实测 2.6%，含空间站图层）。
;;   空间站图层另有一条轻路径：标记在屏幕上只走 0.09 px/s（92.3 分钟绕一圈 ~600 px），
;;   所以每 ST_UPD_TK 拍（≈10 s）只把**标记前后两个包围盒的并集**那一小片重画一遍
;;   （窗内跑着色内核、窗外填背景渐变），不必等 30 s 的整帧重算 —— 见 st_patch。
;;   轨道环是 1px **抗锯齿**线（亮黄）：抗锯齿不是幂等的，所以它每帧只在"像素刚好是
;;   背景状态"的位置画一次 —— 分条重绘期间不画，收尾时擦掉球外旧环再整条画一次
;;   （见 st_ring / st_erase_ring 的注释）。
;;   拖动时不能等 0.35s/帧：视点一动就先出**粗预览**（每 ST_PREV=4 像素采一个样、
;;   4×4 像素块一次 fill_rect 填同色，像素量 1/16 ⇒ 整帧约 33ms ≈ 30 帧/秒，够跟手）；
;;   松手后再走上面那条整质量的分条渐进路径（cam_settle 倒计时到 0 才开始）。
;;
;; 时间机器（**按钮已去掉，只留键盘**：←/→ = ∓2 分钟、↑ = 实时、↓ = 暂停/运行）：
;;   运行态的显示时刻 = 实时 UTC + off_s；暂停冻结时刻（sim_d/sim_s 不再跟随实时），
;;   再按「运行」时把"冻结期间积累的时间差"折进 off_s —— 于是画面从你冻结的那一刻继续。
;;   状态显示在底部信息行右端的琥珀色徽标里（暂停 / ±h:mm）。
;;   任何时刻变化都置 scene_dirty，让下一拍立刻重算场景（晨昏线跟着跳）。
;;
;; 时区：左上角是**北京时间**（UTC+8，与设备本地时区无关），日期由共享星历的
;;   (Ephem.civil) 按北京日算出，跨日自动进位。
;;
;; 输入：
;;   · 触屏空白处**拖动** → 移动视点（Google Earth 手感：手指往哪拖，地面就往哪走；
;;     水平方向按 1/cos(φ0) 补偿，高纬处经线收敛不打滑；竖直方向拖到 ±90° 处截住）；
;;     **点按**（位移 < 3px）= 显示/隐藏 HUD 文字。按下落在按钮上则不拖动。
;;   · 底部 [-15°]/[+15°] 滚转画面（点按 ±15°，按住每 120ms 连发一档，**在键上横向滑动
;;     = 拨轮连续滚转**，所以旋转角是任意的）、[复位] 回 0°N 120°E 正北朝上、
;;     [空间站] 切换空间站图层（轨道环 + 位置标记 + 左下角推算值）的显隐。
;;   · 键盘 a/d 经度、w/s 纬度、`,`/`.` 滚转、r 复位（各 5°/15° 一档），
;;     ←/→ = ∓2 分钟，↑ = 实时，↓ = 暂停/运行，c = 云层，i = 空间站图层，
;;     空格/回车 = HUD 开关；
;;     硬 A/ESC 与**右上角「退出」**按钮 → 全局退出确认框（app/lib/exit.scm）。
;;
;; 解释器约束（manual.md + doc/AGENTS.md，逐条遵守）：算术恒二参数；无 let/list/map；
;;   lambda 体内 define 只放在开头；语句位置的 if 两分支都要有值（补 #f）；
;;   `'()` 是模块级静态槽，只 push 一次；块内不 define。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Time)
(native Touch)
(native Key)
(native App)

(import EX "app/lib/exit.scm")      ; 硬 A/ESC + 右上角「退出」按钮 → 全局退出确认框
(import Ephem "app/lib/ephem.scm")  ; 太阳赤纬/赤经、GMST、民用历
(import Orb "app/lib/orbit.scm")    ; 空间站 TLE + 本地轨道推算（开普勒 + J2）
(import ET "app/lib/earth_tex.scm") ; 地表四通道贴图（生成物，见 tools/gen_earth_tex.py）

;; ---- 版面（320x240 设计基准 → 任意分辨率 / 任意字号）-----------------------
;;
;; 设计基准：320x240、中号 12px / 行高 16px。所有屏幕几何由 layout_init 按
;; 实际画布尺寸与宿主语义中号字号现算（单位/比例见下方各字段注释）：
;;   · SX=W/320、SY=H/240、SC=min(SX,SY)、KS=PM/12、
;;     K=min(max(SC,KS),SY)  —— 边距/厚度/控件缩放（与 kelp/verlet/svm 同一口径）；
;;   · GSC=min(SC, (屏高-顶栏-底栏)/188) —— 地球及其全部同心几何的缩放
;;     （320x240 基准下 GSC=1、RAD=90；顶/底栏因字号增大而变高时球自动收小）；
;;   · 顶栏 / 底栏高度 = round(1.6 × 中号行高)（下限容下墨高与右上角「退出」按钮）；
;;     顶栏内两行时钟块、居中视角读数、退出按钮都垂直居中；底栏 5 枚按钮矩形在栏内
;;     垂直居中，按钮标签按墨迹盒在按钮内居中。

(define DW 320.0)                   ; 设计基准宽
(define DH 240.0)                   ; 设计基准高
(define W 320)                      ; 画布宽（layout_init 现测）
(define H 240)                      ; 画布高
(define SX 1.0)                     ; W / 320
(define SY 1.0)                     ; H / 240
(define SC 1.0)                     ; min(SX, SY)
(define GSC 1.0)                    ; 地球几何比例（可在极小高度下再收缩）
(define KS 1.0)                     ; PM / 12
(define K 1.0)                      ; min(max(SC, KS), SY)
(define PMW 12)                     ; 宿主语义中号字号
(define PM 12)                      ; 有效中号字号（极端字号下逐 px 收小，下限 8）
(define LH 16)                      ; 中号行高（现问宿主）
(define IH 11)                      ; 中号墨高（「中」基线上高 + 下深）
(define CX 160.0)                   ; 球心 = 屏幕水平正中
(define CY 120.0)                   ; 球心 = 屏幕垂直正中
(define RAD 90.0)                   ; 球半径（= 90 × GSC）
(define RINV (/ 1.0 90.0))          ; 1/R
(define R2I (/ 1.0 8100.0))         ; 1/R²
(define DEG 57.29577951308232)      ; 180/π
(define PI 3.141592653589793)

;; 顶栏 / 底栏与控件（初值 = 320x240 基准；layout_init 现算）
(define BAR_H 26)
(define TOP_H 26)
(define BOT_H 26)
(define BOT_Y 214)
(define VH 188)
(define EXIT_X 270)                 ; 右上角「退出/返回」按钮（由 exit.scm 现算）
(define EXIT_Y 4)
(define EXIT_W 46)
(define EXIT_H 18)
(define CLK_X 6)
(define CLK_W 68)
(define CLK_Y1 1)
(define CLK_Y2 13)
(define CLK_LS 12)
(define VIEW_W 110)
(define VIEW_TY 2)
(define INFO_H 16)
(define INFO_Y 198)
(define INFO_MAXW 44)
(define INFO_X0 270)
(define BTN_H 18)
(define BTN_N 5)
(define BTN_GAP 4)
(define BTN_X0 4)
(define BTN_Y 218)
(define BTN_W 59.2)
(define BTN_R 4)
(define ST_CARD_X 6)
(define ST_CARD_Y 169)
(define CARD_LS 14)
(define CARD_W1 72)
(define CARD_W2 76)
(define CARD_W3 84)
(define CARD_WMAX 84)
(define CARD_H 44)
(define STAR_TOP 33)
(define STAR_N 200)
(define BG_BAND 6)
(define DRAG_TH 3.0)
(define ST_MR 7.0)                  ; 空间站标记光晕半径
(define ST_CR 5)                    ; 标记准星圈半径
(define ST_DR 2.0)                  ; 标记亮核半径
(define ST_PAD 9.0)                 ; 标记包围盒半边长
(define cam_k (/ DEG 90.0))         ; 拖动一像素对应的角位移（度）
(define DIAL_K 0.5)                 ; 拨轮灵敏度：滑动一像素转多少度

;; ---- 版面小工具（任意分辨率 / 任意字号）----------------------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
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

(define layout_calc
  (lambda ()
    {
      (define ok 1)
      (define clock_need 0.0)
      (define view_need 0.0)
      (define view_x0 0)
      (define view_x1 0)
      (define label_need 0.0)
      (define info_need 0.0)
      (define card_w 0)
      (set! KS (/ (+ 0.0 PM) 12.0))
      (set! K (min2 (max2 (max2 SC KS) 0.05) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (metrics)

      ;; 顶栏 / 底栏：高 = round(1.6 × 中号行高)，下限容下墨高与「退出」按钮
      (set! BAR_H (max2 (rnd (* 1.6 LH))
                        (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h))))
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- H BOT_H))
      (if (< BOT_Y 1) (set! BOT_Y 1) #f)
      (set! VH (- BOT_Y TOP_H))
      (if (< VH 1) (set! VH 1) #f)

      ;; 地球几何：基准比例 min(SX,SY)；两栏占高后再按可用高度收缩
      (set! GSC (min2 SC (/ (+ 0.0 VH) 188.0)))
      (if (< GSC 0.01) (set! GSC 0.01) #f)
      (set! CX (/ (+ 0.0 W) 2.0))
      (set! CY (/ (+ 0.0 H) 2.0))
      (set! RAD (* 90.0 GSC))
      (if (< RAD 1.0) (set! RAD 1.0) #f)
      (set! RINV (/ 1.0 RAD))
      (set! R2I (/ 1.0 (* RAD RAD)))
      (set! EDGE_K (* RAD EDGE_FADE))
      (set! XMAXR (* RAD XMAX))
      (set! XMAX2 (* XMAXR XMAXR))
      (set! ROW_Y0 (Math.ceil (- CY XMAXR)))
      (if (< ROW_Y0 0) (set! ROW_Y0 0) #f)
      (set! ROW_Y1 (Math.ceil (+ CY XMAXR)))
      (if (> ROW_Y1 H) (set! ROW_Y1 H) #f)
      (set! STRIP (max2 1 (rnd (* 10.0 SY))))
      (set! ST_PREV (max2 1.0 (* 4.0 GSC)))
      (set! ST_MR (max2 1.0 (* 7.0 GSC)))
      (set! ST_CR (max2 1 (rnd (* 5.0 GSC))))
      (set! ST_DR (max2 1.0 (* 2.0 GSC)))
      (set! ST_PAD (max2 3.0 (* 9.0 GSC)))
      (set! cam_k (/ DEG RAD))
      (set! DIAL_K (/ 0.5 (max2 0.01 SX)))
      (set! DRAG_TH (max2 1.0 (* 3.0 SC)))
      (set! STAR_N (Math.floor (/ (* (+ 0.0 W) (+ 0.0 H)) 384.0)))
      (set! STAR_TOP (rnd (* 33.0 SY)))
      (set! BG_BAND (max2 1 (rnd (* 6.0 SY))))

      ;; 顶栏：左侧两行时钟块 / 正中视角读数 / 右侧退出按钮（全部垂直居中）
      (set! CLK_X (u 6))
      (set! CLK_LS (max2 IH PM))
      (set! CLK_Y1 (max2 0 (Math.floor (/ (- TOP_H (+ CLK_LS IH)) 2.0))))
      (set! CLK_Y2 (+ CLK_Y1 CLK_LS))
      (set! clock_need (max2 (tw "9999-99-99") (tw "99:99:99")))
      (set! CLK_W (max2 1 (rnd clock_need)))
      (set! view_need (tw "180S 180W R-180°"))
      (set! VIEW_W (max2 1 (+ (rnd view_need) (* 2 (u 2)))))
      (set! VIEW_TY (vcen 0 TOP_H))
      (set! EXIT_X (rnd (EX.bx)))
      (set! EXIT_Y (rnd EX.btn_y))
      (set! EXIT_W (rnd EX.btn_w))
      (set! EXIT_H (rnd EX.btn_h))
      (set! view_x0 (rnd (/ (- (+ 0.0 W) VIEW_W) 2.0)))
      (set! view_x1 (+ view_x0 VIEW_W))
      (if (< (+ (+ CLK_X CLK_W) (u 4)) view_x0) #f (set! ok 0))
      (if (< (+ view_x1 (u 4)) EXIT_X) #f (set! ok 0))
      (if (< (+ CLK_X CLK_W) W) #f (set! ok 0))
      (if (< (+ EXIT_X EXIT_W) W) #f (set! ok 0))

      ;; 底栏：5 枚按钮等分屏宽、在栏内垂直居中；标签按墨迹盒在按钮内居中
      (set! BTN_X0 (u 4))
      (set! BTN_GAP (u 4))
      (set! BTN_H (max2 1 (min2 BOT_H (max2 (u 18) LH))))
      (set! BTN_Y (+ BOT_Y (Math.floor (/ (- BOT_H BTN_H) 2.0))))
      (set! BTN_W (/ (- (- (+ 0.0 W) (* 2 BTN_X0)) (* (- BTN_N 1) BTN_GAP)) BTN_N))
      (if (< BTN_W 1.0) (set! BTN_W 1.0) #f)
      (set! BTN_R (u 4))
      (if (< BTN_R 1) (set! BTN_R 1) #f)
      (set! label_need (max2 (tw "-15°")
                       (max2 (tw "+15°")
                       (max2 (tw "复位")
                       (max2 (tw "有云")
                       (max2 (tw "无云") (tw "空间站")))))))
      (if (< (+ label_need (* 2 (u 2))) BTN_W) #f (set! ok 0))
      (if (< BTN_Y BOT_Y) (set! ok 0) #f)
      (if (< (+ BTN_Y BTN_H) (+ (+ BOT_Y BOT_H) 1)) #f (set! ok 0))

      ;; 底部信息行（控制条正上方）：右端时间徽标，按墨迹盒垂直居中
      (set! INFO_H (max2 LH (+ IH (* 2 (u 2)))))
      (set! INFO_Y (- BOT_Y INFO_H))
      (if (< INFO_Y TOP_H) (set! INFO_Y TOP_H) #f)
      (set! info_need (max2 (tw "暂停") (max2 (tw "+99:59") (tw "-99:59"))))
      (set! INFO_MAXW (+ (rnd info_need) (u 4)))
      (set! INFO_X0 (max2 0 (- (- W (u 4)) INFO_MAXW)))
      (if (< (+ INFO_X0 INFO_MAXW) (+ W 1)) #f (set! ok 0))

      ;; 左下角空间站信息卡：随球心左下位置，按字号行距排三行
      (set! ST_CARD_X (u 6))
      (set! CARD_LS (max2 (+ IH (u 1)) (rnd (* 0.875 LH))))
      (set! CARD_W1 (rnd (+ (tw "距地 999km") (u 4))))
      (set! CARD_W2 (rnd (+ (tw "v 99.99km/s") (u 4))))
      (set! CARD_W3 (rnd (+ (tw "90.0N 180.0W") (u 4))))
      (set! CARD_WMAX (max2 CARD_W1 (max2 CARD_W2 CARD_W3)))
      (set! CARD_H (+ (+ (* 2 CARD_LS) IH) (* 2 (u 2))))
      (set! card_w (+ ST_CARD_X CARD_WMAX))
      (set! ST_CARD_Y (rnd (min2 (+ CY (* 56.0 GSC)) (- (- BOT_Y CARD_H) (u 1)))))
      (if (< ST_CARD_Y 0) (set! ST_CARD_Y 0) #f)

      ;; 放不下吗？放不下就逐 px 收小有效字号（下限 8，见 layout_init）
      (if (> (* 2 BAR_H) (* H 0.70)) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) W) (set! ok 0) #f)
      (if (> card_w W) (set! ok 0) #f)
      (if (> (+ INFO_X0 INFO_MAXW) (+ W 1)) (set! ok 0) #f)
      (if (> (+ ST_CARD_X CARD_WMAX) (+ W 1)) (set! ok 0) #f)
      ok
    }))

(define layout_log
  (lambda () {
    (display "[globe] layout screen=") (display W) (display "x") (display H)
    (display " sx=") (display (Math.to_fixed SX 3))
    (display " sy=") (display (Math.to_fixed SY 3))
    (display " sc=") (display (Math.to_fixed SC 3))
    (display " gsc=") (display (Math.to_fixed GSC 3))
    (display " ks=") (display (Math.to_fixed KS 3))
    (display " k=") (display (Math.to_fixed K 3))
    (display " pmw=") (display PMW) (display " pm=") (display PM)
    (display " lh=") (display LH) (display " ih=") (display IH)
    (display " bar=") (display BAR_H)
    (display " top=") (display TOP_H) (display " bot=") (display BOT_H)
    (display " boty=") (display BOT_Y)
    (display " ex=") (display EXIT_X) (display ",") (display EXIT_Y)
    (display ",") (display EXIT_W) (display ",") (display EXIT_H)
    (display " clk=") (display CLK_X) (display ",") (display CLK_Y1)
    (display ",") (display CLK_Y2) (display ",") (display CLK_W)
    (display " view=") (display VIEW_TY) (display ",") (display VIEW_W)
    (display " info=") (display INFO_X0) (display ",") (display INFO_Y)
    (display ",") (display INFO_MAXW) (display ",") (display INFO_H)
    (display " btn=") (display BTN_X0) (display ",") (display BTN_Y)
    (display ",") (display (Math.to_fixed BTN_W 2)) (display ",")
    (display BTN_H) (display ",") (display BTN_GAP)
    (display " geo=") (display (Math.floor CX)) (display ",")
    (display (Math.floor CY)) (display ",")
    (display (Math.to_fixed RAD 2)) (display ",")
    (display ROW_Y0) (display "..") (display ROW_Y1)
    (display " card=") (display ST_CARD_X) (display ",") (display ST_CARD_Y)
    (display ",") (display CARD_LS) (display ",") (display CARD_WMAX)
    (display ",") (display CARD_H)
    (display " bg=") (display BG_BAND)
    (newline)
    #t
  }))

(define layout_init
  (lambda ()
    {
      (define done 0)
      (set! W (max2 1 (rnd (Gfx.width))))
      (set! H (max2 1 (rnd (Gfx.height))))
      (set! SX (/ (+ 0.0 W) DW))
      (set! SY (/ (+ 0.0 H) DH))
      (set! SC (max2 0.01 (min2 SX SY)))
      (set! PMW (clampv (rnd (Gfx.font_role_px 1)) 8 48))
      (set! PM PMW)
      (set! done 0)
      (while (== done 0)
        {
          (EX.set_bar_h 0)
          (set! done (layout_calc))
          (if (== done 1)
              #f
              (if (> PM 8)
                  (set! PM (- PM 1))
                  (set! done 1)))
        })
      (EX.set_bar_h BAR_H)
      (set! EXIT_X (rnd (EX.bx)))
      (set! EXIT_Y (rnd EX.btn_y))
      (set! EXIT_W (rnd EX.btn_w))
      (set! EXIT_H (rnd EX.btn_h))
      (layout_log)
      #t
    }))

;; 渲染窗口：球体 + 球外 HALO_U（≈4px）的一层薄辉光
(define HALO_U 0.045)               ; 球外辉光的径向厚度（归一化半径；≈4px）。
                                    ; 真实大气 ~100km/6371km ≈ 1.6%（1.4px），
                                    ; 这里留 3 倍余量让它可见而不显得"裹了层厚壳"
(define HS 0.033)                   ; 大气标高（归一化半径；**视觉上把大气厚度夸大**：
                                    ; 真实 100km/6371km ≈ 0.016，这里取 0.02–0.03 的量级，
                                    ; 配合下方的边缘羽化让视圆盘边缘"化开"）
(define HS2 (* 2.0 HS))
(define AIR0 (/ 1.0 (Math.sqrt HS2)))   ; b=1 处的空气量（内外圈在此严格连续）
(define S3L (- (* AIR0 (* AIR0 AIR0)) 0.55))  ; b=1 处的 s3（= 内圈的 air³-FLOOR），
                                              ; 球外用它做三次缓出的起点
(define XMAX (+ 1.0 HALO_U))        ; 渲染半径 = 1.045R（球外辉光在 HALO_U 处平滑归零）
(define XMAXR (* RAD XMAX))
(define XMAX2 (* XMAXR XMAXR))
(define ATM_R 0.021)                ; 大气内散射通道增益（色调映射前；R:G:B ≈ 1:3.6:12）
(define ATM_G 0.076)
(define ATM_B 0.260)
(define ATM_FLOOR 0.55)             ; 空气量立方的扣除（天顶方向散射几乎抵消，只留淡淡一层蓝）
(define ATM_AMB 0.007)              ; 夜侧气辉/多次散射的下限（夜缘只留一道暗蓝弧）
;; 大气自身的照明比地表"高"：地平线下 ~7° 以内的高层大气仍被太阳照到，于是晨昏线
;; 两侧会出现一道大气辉光亮边（真实轨道照片里的日出/日落带）。
(define ATM_LIFT 0.10)              ; 被照到的最低太阳天顶角余弦
(define ATM_LIFT_K 4.5)             ; 斜率（抬升后的照明在此饱和）
(define EDGE_FADE 0.071)            ; 地表边缘羽化（最外 ~7px 淡出，交给大气接管）

;; 渲染行范围与每拍行数（初值；layout_init 按球心/屏高/字号现算）
(define ROW_Y0 26)
(define ROW_Y1 214)
(define STRIP 10)                   ; 整质量：每拍画 STRIP(10×SY) 行
(define ST_PREV 4.0)                ; 粗预览采样步长（像素）：像素量 1/16 ⇒ 实测 ≈33ms/整帧

;; 贴图取址（列数/行数取自生成模块，单一事实来源）
(define TCOLS ET.TW)                ; 361：列数（含环绕复制列）
(define ROWH (/ (- ET.TH 1) 2.0))   ; 90：行号 = (1 - sinLat) * ROWH
(define ROWLAST (- ET.TH 1))        ; 180：最大行号（贴图越界保护）
(define TXR ET.TXR)                 ; 白天红通道（码点 = 0x100 + 值）
(define TXG ET.TXG)
(define TXB ET.TXB)
(define TXN ET.TXN)                 ; 夜间灯光（水面码点再 +0x100）
(define TXW ET.TXW)                 ; 低云云量（程序化生成，见 tools/cloud_field.py）
(define TXC ET.TXC)                 ; 高空卷云（薄、丝缕状，叠加在低云之上）

;; 昼夜（**单一连续式**：地表亮度/色相只由太阳天顶角余弦 dot 驱动，不按昼/夜分支——
;;   否则两侧各用一套系数，必然在 dot=0 处留下一条亮度与色相的断层线）
(define SUN_FLOOR 0.014)            ; 无直射时的地表残余反照率（星光/大气辉光）
(define SUN_SOFT 0.10)              ; 直射份额的软化宽度（dot=0 处恰为 0，连续）
(define DUSK_HI 0.12)               ; 城市灯开始点亮的天顶角余弦
(define DUSK_SPAN 0.33)             ; 完全点亮的跨度（dot: 0.12 → -0.21）
;; 云：一次查表 + alpha 合成。云量 0..255 → alpha 0..CLOUD_MAX
;;   云的几何厚度远小于 1°/像素，所以不做三维体渲染；用"平面云层 + 太阳漫射照明"近似，
;;   掠射处只做更弱的视线暗化（云比地表高、多次散射更强）。
(define CLOUD_MAX 0.92)             ; 云量 255 时的最大遮蔽
(define CLOUD_K 0.0036078)          ; = CLOUD_MAX / 255
(define CIRRUS_K 0.0021569)         ; 卷云通道 0..255 → 不透明度 0..0.55
(define CIRRUS_ALB 246.0)          ; 卷云反照率（薄而亮、略偏冷）
(define CLOUD_LIFT 0.035)           ; 云顶比地面高 ⇒ 晨昏线附近晚一点变暗（可见的细节）
(define CLOUD_BASE 188.0)          ; 极薄云的反照率（灰白）
(define CLOUD_DENSE 62.0)          ; 厚度带来的增量：厚云顶 → 纯白（188+62·a）
;; 海面太阳反光（半角向量；nh≤0 处自然为 0，连续）
(define GLINT_CORE 150.0)           ; 亮斑强度（直径较大）
(define GLINT_CORE_K 110.0)         ; 光斑角半径（≈7px 半径）
(define GLINT_WIDE 58.0)            ; 光斑外的大光晕强度
(define GLINT_WIDE_K 20.0)
;; 大气：低太阳时的红化斜率（入射阳光穿过更长气柱 → 蓝先被散射掉）
(define SUN_RED 0.30)
;; 米氏散射（气溶胶/尘埃/水汽）：与瑞利互补的另一半 —— **近全谱白**（所以能把蓝调
;;   压成灰白、给亮区铺一层朦胧的薄雾，去掉"塑料感/空气过于澄澈"）、**强前向散射**
;;   （Henyey-Greenstein g=0.65，太阳在镜头背后时最亮）、柱密度随空气量²增长（比瑞利的
;;   ³ 缓，所以白雾铺满整个亮区而不只是描边）。
;;   相函数是**帧常量**：平行入射 + 平行投影 ⇒ 盘面处处同一个散射角 cosΘ = sUp。
(define MIE_G 0.65)                 ; 各向异性因子
(define MIE_ISO 0.60)               ; 各向同性底（多次散射的粗近似）
(define MIE_A 0.035)                ; 柱密度项（随空气量²增长，主要压在边缘）
(define MIE_FLAT 0.014)             ; **平坦项**：气溶胶垂直光学厚度带来的均匀白纱
                                    ;   （整片亮区都被抬一点、颜色被压灰 → 朦胧感）
(define MIE_PHASE 1.0)              ; 相函数（每帧由 SU 更新）

;; 极光（南北**地磁极**处的极光椭圆；三层球壳 = 垂直结构）
;;
;; 物理依据与近似：
;;   · 位置：极光椭圆绕**地磁轴**而不是地理轴（地磁北极 IGRF 偶极轴 2025 历元在
;;     80.7°N / 72.7°W，与地理轴差 ~9.3°）。南北椭圆关于地磁轴共轭对称，所以
;;     用同一个 |cos(与地磁轴的夹角)| 就能同时覆盖两极：椭圆峰值在磁纬 67.5°
;;     （地磁余纬 22.5°，静稳-中等活动量级）。
;;   · **垂直结构**：极光是沿磁力线悬挂的"幕帘"，从 ~90km 一直延伸到 ~300km，
;;     不是贴在地面上的零厚度光影。这里用**三层同心发射壳**近似这条垂直剖面：
;;       L1  1.0165R（105km）  绿 557.7nm  O(¹S) 最亮、最窄，下缘锐（赤道侧收窄）
;;       L2  1.0305R（194km）  绿青（绿线的上段 + 少量蓝紫）  过渡层
;;       L3  1.0425R（271km）  红 630.0nm  O(¹D) 弥散、最宽、上缘柔
;;     视线（正交投影下方向恒为视轴）分别与三层球壳求交，命中点的地磁纬决定是否
;;     落在椭圆上。三层在屏幕上的径向错位 ≈1.3px：**侧视（近地平线）时是一堵有
;;     厚度、下绿上红、上缘化开的幕墙**；俯视时是略微展开的椭圆环。
;;     三层都受渲染窗（1.045R）限制 —— 真实红层可到 400km，这里截到 271km。
;;   · 可见性：极光只在**暗**天空可见 —— 用发射层处的太阳天顶角余弦门控（dot>0 时
;;     完全没有），所以极昼一侧不会出现极光（与真实一致：夏季极盖区看不到）。
;;   · 沿椭圆的疏密与折叠：磁赤道面两根基向量在视点系的投影给出磁经度的前两阶
;;     谐波，既用来让椭圆中心线起伏（折叠/弧带），也用来做亮暗结（亚暴鼓包）。
(define MAG_LAT 80.7)               ; 地磁北极纬度（度）
(define MAG_LON -72.7)              ; 地磁北极经度（度，东经为正）
(define AUR_R1 1.0135)              ; 层 1（86km，绿，下缘锐）
(define AUR_R2 1.0315)              ; 层 2（201km，绿青）
(define AUR_R3 1.0435)              ; 层 3（277km，红，弥散上缘；受渲染窗 1.045R 限制）
(define AUR_R1Q (* AUR_R1 AUR_R1))
(define AUR_R2Q (* AUR_R2 AUR_R2))
(define AUR_R3Q (* AUR_R3 AUR_R3))
(define AUR_I1 (/ 1.0 AUR_R1))
(define AUR_I2 (/ 1.0 AUR_R2))
(define AUR_I3 (/ 1.0 AUR_R3))
(define AUR_C1 (Math.cos (* 22.6 (/ PI 180.0))))   ; 各层椭圆中心（磁纬 67.4/67.9/68.6°）
(define AUR_C2 (Math.cos (* 22.1 (/ PI 180.0))))
(define AUR_C3 (Math.cos (* 21.4 (/ PI 180.0))))
(define AUR_W1 0.029)               ; 各层带宽（cos 空间；≈±4.4°/±6.1°/±11° 磁纬）
(define AUR_W2 0.040)
(define AUR_W3 0.075)               ; 红层最宽（越往高处幕帘越发散）
(define AUR_V1 (/ 1.0 AUR_W1))      ; 预算倒数（逐像素不做除法）
(define AUR_V2 (/ 1.0 AUR_W2))
(define AUR_V3 (/ 1.0 AUR_W3))
(define AUR_ASY 1.25)               ; 层 1 不对称度：赤道侧更陡（幕帘下缘硬边朝赤道）
(define AUR_WAVS 0.011)             ; 折叠波幅（cos 空间；三层同时位移）
(define AUR_D0 0.02)                ; 白天门控：dot > -0.02 开始变暗
(define AUR_DK 8.0)                 ; 门控斜率（dot < -0.145 时全黑）
(define AUR_NB 0.55)                ; 磁午夜侧的亮度下限（极盖内仍随太阳高度变亮）
(define AUR_G1 92.0)                ; 层 1 峰值亮度（0..255 加色）
(define AUR_G2 46.0)                ; 层 2
(define AUR_G3 50.0)                ; 层 3（红）峰值亮度（弥散，所以给得比绿层高）
;; 预筛窗口：外层 ±2.4 带宽（再留折叠波/内层偏移的余量）——用 |cos|² 判，
;; 南北共轭对称所以一个窗口覆盖两极，且省掉 abs 与除法
(define AUR_PLO (- AUR_C3 (* 2.4 AUR_W3)))
(define AUR_PHI (+ AUR_C3 (* 2.4 AUR_W3)))
(define AUR_PL (* AUR_PLO AUR_PLO))
(define AUR_PH (* AUR_PHI AUR_PHI))

;; 精确等价常量折叠（原表达式的常量部分只算一次，量化值与原逐像素计算逐位相同）
(define HS2P1 (+ 1.0 HS2))
(define ATM_AMB1 (- 1.0 ATM_AMB))
(define SUN_FLOOR1 (- 1.0 SUN_FLOOR))
(define EDGE_K 0.0)                 ; RAD × EDGE_FADE（layout_calc 现算）

;; 空间站图层（中国空间站 CSS / 天和）：绘制参数
;;
;; 比例：与地球同一把尺 —— 地球半径 RAD 像素 = RE_EQ 6378.137 km ⇒ 1 px ≈ 70.9 km。
;;   轨道半长轴 6766 km ⇒ 半径 95.5 px：**只比地球视半径大 5.5 px**。这就是真实
;;   比例的后果（388 km / 6378 km = 6.1%），所以轨道环看起来“贴在地球边缘外面”
;;   而不会飘得很远 —— 不要为了好看把它画大。
;; 刷新：标记的屏幕移速 ≈ 0.09 px/s（92.3 分钟绕一圈 ~600 px），所以整帧场景
;;   （30 s）之间只需重画**标记占用的一小片**（见 st_patch），左下角数值每秒刷一次。
;; 线型：1px 抗锯齿（亮黄）。抗锯齿按覆盖率混合、**不幂等**，所以环在每条绘制路径上
;;   都只画一次（详见 st_ring 上方的说明）。
(define ST_N 180)                   ; 轨道环采样数（每段 ≈3.3px，首尾闭合）
(define ST_UPD_TK 500)              ; 每多少拍刷新一次图层位置（≈10 s；标记只走
                                    ;   0.09 px/s，一步不到 1 px，看着是连续移动）
(define ORB_R 255)                    ; 轨道环颜色：**亮黄**。按覆盖率不透明混合（mode 1）：
(define ORB_G 232)                    ;   暗底上是一条鲜黄的细线，压在地球亮面上也不会
(define ORB_B 60)                     ;   像加色混合那样过曝成白光
(define DEGR (/ PI 180.0))          ; 度 → 弧度（着色内核只用 DEG）

;; 配色
(define BG_R 1.0)                   ; 背景（近黑深蓝）
(define BG_G 2.0)
(define BG_B 6.0)
(define HUD_R 168)                  ; HUD 文字
(define HUD_G 194)
(define HUD_B 216)

;; 节拍
(define SCENE_S 30.0)               ; 场景重算周期（秒）
(define TICK_MS 20)                 ; 定时器周期（毫秒）
(define CAM_SETTLE 10)              ; 视角改动后等多少拍（实际一拍 ≈20~35ms）再画整质量
(define REPEAT_DELAY 400)           ; 滚转键按住多久开始连发（ms）
(define REPEAT_GAP 120)             ; 连发间隔（ms）
(define CAM_ROLL 15.0)              ; 滚转键一档（度）
(define CAM_KEY 5.0)                ; 键盘平移一档（度）

;; ---- 视点（相机）-----------------------------------------------------------
;;
;; 观察者在 (view_lat, view_lon) 正上方沿径向俯视球心（正交投影，视圆盘半径固定）。
;; 屏幕像素 → 球面法向（视点局部系：东 E / 北 N / 天 U）：
;;     p  = dx/R,  qs = -dy/R,  q = p² + qs²
;;     xE =  p·cosρ + qs·sinρ        (ρ = view_roll)
;;     xN = -p·sinρ + qs·cosρ
;;     xU = sqrt(1 - q)              正对观察者；q≤1 表示落在球面上
;;   sinLat = sinφ0·xU + cosφ0·xN,   Δλ = atan2(xE, cosφ0·xU - sinφ0·xN)
;; φ0=0、λ0=120°E、ρ=0 时与原来的定点公式逐式相同（xE→u、xN→sinLat、xU→w），
;; 因此默认视角下的画面与“定点俯视”版本逐位一致。
;;
;; 着色内核全部在这个**随视点旋转的**局部系里做（dot = n·s、切平面分量、半角向量），
;; 所以视点一变只需重算 sun_local 里的三个分量，逐像素代码不必知道纬度/经度。
(define view_lat 0.0)               ; 视点纬度（度，-90..90）
(define view_lon 120.0)             ; 视点经度（度，0..360）
(define view_roll 0.0)              ; 画面滚转角（度，0..360；0 = 正北朝上）
(define vlat_s 0.0)                 ; sin/cos 视点纬度（view_update 里预算）
(define vlat_c 1.0)
(define RC RINV)                    ; RINV·cosρ（屏幕切平面 → 局部系）
(define RS 0.0)                     ; RINV·sinρ
(define RSn 0.0)                    ; -RINV·sinρ
(define lonbase 180.0)              ; 贴图列基准 = view_lon + 60（列中心经度 = 列 + 60）
(define cam_dirty 0)                ; 1 = 视角变了，待重画
(define cam_settle 0)               ; 整质量重绘的倒计时（拍）
(define dragging 0)                 ; 1 = 拖动手势进行中
(define acc_x 0.0)                  ; 拖动累计位移（尚未应用）
(define acc_y 0.0)
(define drag_moved 0)               ; 1 = 本次按下已超过点按阈值（不再算点击）
(define in_btn 0)                   ; 1 = 本次按下落在按钮上（不拖动）
(define last_x 0.0)                 ; 上一拍触点
(define last_y 0.0)
(define press_ms 0)                 ; 按钮按下时刻（ms，System.timestamp）
(define hold_ms 0)                  ; 按住已持续时长（ms）
(define rep_done 0)                 ; 已连发的档数（滚转键）
(define dial0 0.0)                  ; 按下滚转键时的滚转角（拨轮手势的起点）

;; ---- 太阳与世界状态 --------------------------------------------------------

(define SE 0.0)                     ; 太阳方向（视点局部系：东/北/天）
(define SN 0.0)
(define SU -1.0)
(define HX 0.0)                     ; 半角向量（太阳 + 视线 (0,0,1)）
(define HY 0.0)
(define HZ 1.0)
(define SUNUP 0.0)                  ; max(0, SU)
(define DEC_DEG 0.0)                ; 太阳赤纬（度，HUD）
(define SDR 0.0)                    ; 太阳赤纬（弧度）
(define SLON 0.0)                   ; 次太阳点经度 λs = α - GMST（度，不做环绕）
;; 地磁极 + 磁赤道面两根基向量，都投影在视点局部系（东/北/天）里，每帧算一次
(define ME 0.0) (define MN 0.0) (define MU 1.0)      ; 地磁北极方向
(define PE 0.0) (define PN 0.0) (define PU 0.0)      ; 磁赤道基向量 1（磁经度 0°）
(define QE 0.0) (define QN 0.0) (define QU 0.0)      ; 磁赤道基向量 2（磁经度 90°）

;; ---- 运行状态 --------------------------------------------------------------

(define rnd_y ROW_Y0)               ; 下一待绘制行
(define rnd_mode 0)                 ; 0 = 空闲，1 = 整质量分条绘制中
(define prev_dirty 0)               ; 1 = 粗预览画过，整质量重绘前需清理预览越界环带
(define bar_dirty 0)                ; 1 = 底栏按钮区被擦除/重绘覆盖，需补画底栏
(define hud_dim 0)                  ; 1 = HUD 已隐藏
(define clk_sec -1)                 ; 上次绘制时钟的 sim_s（-1 = 待重画）
(define scen_sod 0.0)               ; 上次场景开始的 UTC 秒
(define dt_s 0.0)                   ; 场景计时临时量
(define bj_y 2026)                  ; 北京日期的年/月/日（HUD，由 bj_sync 算）
(define bj_m 1)
(define bj_dd 1)
(define bj_d 0)                     ; 北京日（1970 起的天数）
(define bj_s 0.0)                   ; 北京当日秒数
(define ui_dirty 0)                 ; 1 = 时间机器/云层状态变了，待补画 HUD
;; 时间机器：[−2分] [+2分] [实时] [暂停/运行]
;;   运行态的显示时刻 = 实时 UTC + off_s（所以"暂停一段时间再恢复"会自然积累成偏置，
;;   画面里的晨昏线也就一直停留在你离开时的那一刻 —— 直到按『实时』）。
(define off_s 0)                    ; 相对实时的偏置（秒）
(define paused 0)                   ; 1 = 时间冻结
(define sim_d 0)                    ; 模拟 UTC 日数
(define sim_s 0)                    ; 模拟 UTC 当日秒
(define scene_dirty 0)              ; 1 = 立刻重算场景（改时刻后置位）
(define tprev 0)                    ; 触屏上一拍是否按住
(define bi -1)                      ; 命中的按钮下标
(define clouds_on 1)                ; 1 = 显示云（底部第 4 枚按钮 / 键位 c）
(define keyv 0)                     ; Key.take_press 临时量
(define _timer 0)                   ; 定时器编号（消费 set_interval 的返回值）

;; 空间站图层的运行状态
(define st_on 1)                    ; 1 = 显示（第 5 枚按钮 / 键位 i）
(define st_tk 0)                    ; 拍计数（到 ST_UPD_TK 刷新一次图层）
(define st_t 0.0)                   ; 图层采样基准时刻（相对 TLE 历元的秒数）
(define st_dt 0.0)                  ; 采样步长（秒）
(define st_cr 1.0)                  ; cos/sin(滚转角)：每帧算一次，逐点复用
(define st_sr 0.0)
(define st_mx 0.0)                  ; 标记屏幕坐标（当前）
(define st_my 0.0)
(define st_mv 0)                    ; 1 = 标记可见（未被地球遮挡）
(define st_bx0 0) (define st_by0 0) ; 已画标记的包围盒（st_patch 据此擦除）
(define st_bx1 0) (define st_by1 0)
(define st_nx0 0) (define st_ny0 0) ; 本次重算出来的新包围盒
(define st_nx1 0) (define st_ny1 0)
(define st_dd 0)                    ; 上一次完整画完图层时的时刻（判"时刻大跳"用）
(define st_ds 0.0)
(define PROJ_X 0.0)                 ; proj_pt 的输出（屏幕坐标 + 天顶分量）
(define PROJ_Y 0.0)
(define PROJ_U 0.0)
(define st_lx '())                  ; 轨道环屏幕坐标缓存（启动时 push 一次，之后 set_item!）
(define st_ly '())
(define st_lv '())                  ; 1 = 该采样点可见

;; ---- 星图（只画一次；重绘地球的区域在辉光窗之内，擦不到它们） --------------

(define star_x '())
(define star_y '())
(define star_b '())

;; 星数按屏幕面积定（layout_init 现算：320x240 ⇒ 200，480x360 ⇒ 450）
(define mkc_stars
  (lambda ()
    (define n 0)
    (define xx 0.0)
    (define yy 0.0)
    (define dd 0.0)
    (while (< n STAR_N) {
      (set! xx (* (Math.random) W))
      (set! yy (* (Math.random) H))
      (set! dd (Math.sqrt (+ (* (- xx CX) (- xx CX)) (* (- yy CY) (- yy CY)))))
      ;; 只取辉光窗外（1.2R）且避开顶部/底部文字带与信息卡的点；
      ;; 左下角留给空间站信息卡（那块会被每秒重画，星点被擦掉就补不回来）
      (if (and (> dd (* RAD 1.2))
               (and (> yy (+ 0.0 STAR_TOP))
                    (and (< yy (- INFO_Y (u 5)))
                         (not (and (< xx (+ (+ ST_CARD_X CARD_WMAX) (u 4)))
                                   (> yy (- ST_CARD_Y (u 10))))))))
          {
            (push star_x (Math.floor xx))
            (push star_y (Math.floor yy))
            (push star_b (+ 26.0 (* (Math.random) 90.0)))
          }
          #f)
      (set! n (+ n 1))
    })))

(define draw_stars
  (lambda ()
    (define i 0)
    (define b 0.0)
    (define n (length star_x))
    (while (< i n) {
      (set! b (get_item star_b i))
      (Gfx.set_pixel (get_item star_x i) (get_item star_y i)
                     (+ b 4.0) (+ b 7.0) (+ b 12.0))
      (set! i (+ i 1))
    })))

;; ---- 时间机器 --------------------------------------------------------------

;; 把 sim_s 归一化到 [0, 86400)，并进位/借位到 sim_d
(define time_norm
  (lambda ()
    (while (>= sim_s 86400) {
      (set! sim_s (- sim_s 86400))
      (set! sim_d (+ sim_d 1))
    })
    (while (< sim_s 0) {
      (set! sim_s (+ sim_s 86400))
      (set! sim_d (- sim_d 1))
    })))

;; 运行态：模拟时刻 ← 实时 + 偏置（暂停时不调用，时刻冻结）
(define time_sync
  (lambda ()
    (set! sim_d (Time.utc_days))
    (set! sim_s (+ (Time.utc_sod) off_s))
    (time_norm)))

;; 步进 d 秒（±120）：暂停时直接挪冻结的时刻，运行态挪偏置
(define time_step
  (lambda (d)
    (if (== paused 1)
        {
          (set! sim_s (+ sim_s d))
          (time_norm)
        }
        {
          (set! off_s (+ off_s d))
          (time_sync)
        })
    (set! scene_dirty 1)
    (set! ui_dirty 1)))

;; 从暂停恢复：把"冻结期间积累的时间差"折进偏置，于是从冻结那一刻继续走
(define time_resume
  (lambda ()
    (set! off_s (+ (* (- sim_d (Time.utc_days)) 86400)
                   (- sim_s (Time.utc_sod))))
    (set! paused 0)
    (time_sync)
    (set! scene_dirty 1)
    (set! ui_dirty 1)))

;; 回到实时：偏置清零 + 解除暂停
(define time_live
  (lambda ()
    (set! off_s 0)
    (set! paused 0)
    (time_sync)
    (set! scene_dirty 1)
    (set! ui_dirty 1)))

;; 暂停/运行切换（键位 ↓；按钮已去掉）
(define time_toggle_pause
  (lambda ()
    (if (== paused 1)
        (time_resume)
        (set! paused 1))
    (set! ui_dirty 1)))

;; 云层开关（底部第 4 枚按钮 / 键位 c）：画面内容变了，立刻重算一帧场景
(define clouds_toggle
  (lambda ()
    (set! clouds_on (if (== clouds_on 1) 0 1))
    (set! scene_dirty 1)
    (set! ui_dirty 1)
    (display "[globe] clouds=") (display clouds_on) (newline)))

;; 诊断行（e2e 断言时刻确实被改过；每次按钮动作打一行）
(define time_log
  (lambda ()
    (display "[globe] time day=") (display sim_d)
    (display " sod=") (display sim_s)
    (display " off=") (display off_s)
    (display " paused=") (display paused)
    (newline)))

;; ---- 底部控制条（5 枚按钮；右上角「退出」由 app/lib/exit.scm 画在右上角）----
;;
;; 索引：0 = [-15°]、1 = [+15°]、2 = [复位]、3 = [有云/无云]、4 = [空间站]。
;; 按下落在任一按钮上就不拖动；滚转键（0/1）按住 400ms 后每 120ms 连发一档，
;; 在其上**横向滑动 = 拨轮**（连续滚转，任意角度）。时间机器的 -2/+2/实时/暂停
;; 按钮已去掉，只留键位（←/→/↑/↓），状态显示在底部信息行右端的徽标里。

;; 底部控制条 / 信息行 / 空间站信息卡的位置与尺寸由 layout_init 现算
;; （320x240 基准：按钮 y=218..236、信息行 y=198..214、卡片在球心左下）。

(define btn_x (lambda (i) (+ BTN_X0 (* i (+ BTN_W BTN_GAP)))))

(define btn_label
  (lambda (i)
    (if (== i 0) "-15°"
        (if (== i 1) "+15°"
            (if (== i 2) "复位"
                (if (== i 3) (if (== clouds_on 1) "有云" "无云")
                    "空间站"))))))

;; 高亮：『复位』在视点已回到默认（0°N 120°E 正北朝上）时高亮；
;; 『有云/无云』高亮 = 当前有云；『空间站』高亮 = 图层可见；滚转键不高亮
(define btn_active
  (lambda (i)
    (if (== i 2)
        (if (and (and (== view_lat 0.0) (== view_lon 120.0)) (== view_roll 0.0)) 1 0)
        (if (== i 3) clouds_on
            (if (== i 4) st_on 0)))))

;; 一枚按钮（高亮版 / 常态）：标签按实测宽水平居中、按墨迹盒在按钮内垂直居中
(define draw_btn
  (lambda (x y w h lab act)
    (define lx (+ x (* (- w (text_w lab)) 0.5)))
    (define ty (vcen y h))
    (define ri (max2 0 (- BTN_R 1)))
    (if (== act 1)
        {
          (Gfx.rounded_rect x y w h BTN_R BTN_R BTN_R BTN_R 108 168 232 1)
          (Gfx.rounded_rect (+ x 1) (+ y 1) (- w 2) (- h 2) ri ri ri ri 96 152 216 1)
          (Gfx.draw_text_px PM lab (rnd lx) ty 8 16 28)
        }
        {
          (Gfx.rounded_rect x y w h BTN_R BTN_R BTN_R BTN_R 52 74 104 1)
          (Gfx.rounded_rect (+ x 1) (+ y 1) (- w 2) (- h 2) ri ri ri ri 24 30 46 1)
          (Gfx.draw_text_px PM lab (rnd lx) ty 186 208 232)
        })))

(define draw_btns
  (lambda ()
    (define i 0)
    (while (< i BTN_N) {
      (draw_btn (btn_x i) BTN_Y BTN_W BTN_H (btn_label i) (btn_active i))
      (set! i (+ i 1))
    })))

;; 恢复底栏（工程底栏区无星点：星图只画在 INFO_Y 上方）：先按背景渐变重铺整条底栏，
;; 再重画 5 枚按钮。仅在擦除/重绘确实压到按钮区后调用，避免非幂等 AA 重描与误伤。
(define repair_bar
  (lambda ()
    (bg_fill 0 BOT_Y W (- H BOT_Y))
    (draw_btns)
    (set! bar_dirty 0)))

;; 触点落在哪个按钮上（不在控制条里返回 -1）
(define btn_hit
  (lambda (px py)
    (define r -1)
    (define i 0)
    (if (and (>= py BTN_Y) (< py (+ BTN_Y BTN_H)))
        {
          (while (< i BTN_N) {
            (if (and (>= px (btn_x i)) (< px (+ (btn_x i) BTN_W)))
                (set! r i)
                #f)
            (set! i (+ i 1))
          })
        }
        #f)
    r))

(define btn_do
  (lambda (i)
    (if (== i 0) (cam_roll (- 0.0 CAM_ROLL)) #f)
    (if (== i 1) (cam_roll CAM_ROLL) #f)
    (if (== i 2) (cam_reset) #f)
    (if (== i 3) (clouds_toggle) #f)
    (if (== i 4) (st_toggle) #f)
    ;; 高亮/读数可能变了：补画控制条与顶栏/信息行（画面本身由下一拍处理）
    (draw_btns)
    (draw_view)
    (draw_info)
    (Gfx.refresh)))

;; ---- 星历：太阳方向 --------------------------------------------------------

;; 只跟“时刻”有关的量：赤纬、次太阳点经度、民用历（每次重建场景算一遍）
(define sun_ephem
  (lambda ()
    (Ephem.set_time sim_d sim_s)
    (Ephem.set_gmst)
    (Ephem.sun_equatorial)
    (set! DEC_DEG Ephem.s_dec)
    (set! SDR (* Ephem.s_dec (/ PI 180.0)))
    ;; 次太阳点经度 λs = α - GMST。**不做环绕**：后面只用 sin/cos(λs - λ0)，
    ;; 环绕只会引入浮点误差（且会让默认视角的画面与旧版差一两个像素）。
    (set! SLON (- Ephem.s_ra Ephem.e_gmst))))

;; 太阳方向投影到**当前视点**的局部系（东/北/天）。视点一变就要重算。
;;   Δ = λs - λ0；  sE = cosδ·sinΔ
;;   sN = -sinφ0·cosδ·cosΔ + cosφ0·sinδ
;;   sU =  cosφ0·cosδ·cosΔ + sinφ0·sinδ
;; φ0=0、λ0=120°E 时退化为旧版的 (-cosδ sinH, sinδ, cosδ cosH)（H = 120°-λs）。
(define sun_local
  (lambda ()
    (define dlt 0.0)
    (define cdl 0.0)
    (define sdl 0.0)
    (define sd 0.0)
    (define hl 0.0)
    (define hg 0.0)
    (define hg1 0.0)
    (set! dlt (* (- SLON view_lon) (/ PI 180.0)))
    (set! sd (Math.sin SDR))
    (set! cdl (* (Math.cos SDR) (Math.cos dlt)))
    (set! sdl (* (Math.cos SDR) (Math.sin dlt)))
    (set! SE sdl)
    (set! SN (+ (* (- 0.0 vlat_s) cdl) (* vlat_c sd)))
    (set! SU (+ (* vlat_c cdl) (* vlat_s sd)))
    (set! hl (Math.sqrt (+ (* SE SE) (+ (* SN SN) (* (+ SU 1.0) (+ SU 1.0))))))
    ;; 太阳正对镜头背面（SU = -1）时半角向量退化，钳一下防除零
    (if (< hl 0.001) (set! hl 0.001) #f)
    (set! HX (/ SE hl))
    (set! HY (/ SN hl))
    (set! HZ (/ (+ SU 1.0) hl))
    (set! SUNUP (if (> SU 0.0) SU 0.0))
    ;; 米氏相函数：HG(g) 归一化到"太阳在镜头正后方(=1)"，再与各向同性底混合
    (set! hg (/ (- 1.0 (* MIE_G MIE_G))
                (Math.pow (- (+ 1.0 (* MIE_G MIE_G))
                             (* (* 2.0 MIE_G) SU)) 1.5)))
    (set! hg1 (/ (- 1.0 (* MIE_G MIE_G)) (Math.pow (- 1.0 MIE_G) 1.5)))
    (set! MIE_PHASE (+ MIE_ISO (* (- 1.0 MIE_ISO) (/ hg hg1))))))

;; 地磁极方向与磁赤道面基向量 → 视点局部系（东/北/天）。与 sun_local 同一套旋转：
;;   Δ = λm - λ0；p = (cosφm·sinΔ, -sinφ0·cosφm·cosΔ + cosφ0·sinφm,
;;                     cosφ0·cosφm·cosΔ + sinφ0·sinφm)
;; 磁赤道基向量取"极点所在经线的东西向 e"与 e×p（沿经线向北）：
;;   E' = cosΔ, N' = -sinφ0·sinΔ, U' = cosφ0·sinΔ                     （东西向）
;;   E' = -sinφm·sinΔ, N' = sinφ0·sinφm·cosΔ + cosφ0·cosφm,
;;   U' = -cosφ0·sinφm·cosΔ + sinφ0·cosφm                             （沿经线）
(define aurora_update
  (lambda ()
    (define dlt 0.0)
    (define cl 0.0)
    (define sl 0.0)
    (define cx 0.0)
    (define sy 0.0)
    (set! dlt (* (- MAG_LON view_lon) (/ PI 180.0)))
    (set! cl (Math.cos (* MAG_LAT (/ PI 180.0))))
    (set! sl (Math.sin (* MAG_LAT (/ PI 180.0))))
    (set! cx (* cl (Math.cos dlt)))
    (set! sy (Math.sin dlt))
    (set! ME (* cl sy))
    (set! MN (+ (* (- 0.0 vlat_s) cx) (* vlat_c sl)))
    (set! MU (+ (* vlat_c cx) (* vlat_s sl)))
    (set! PE (Math.cos dlt))
    (set! PN (* (- 0.0 vlat_s) sy))
    (set! PU (* vlat_c sy))
    (set! QE (* (- 0.0 sl) sy))
    (set! QN (+ (* (* vlat_s sl) (Math.cos dlt)) (* vlat_c cl)))
    (set! QU (+ (* (* (- 0.0 vlat_c) sl) (Math.cos dlt)) (* vlat_s cl)))))

;; ---- 空间站图层（CSS / 天和）------------------------------------------------
;;
;; 轨道环：卫星在**地固系**里的闭合轨迹（一个周期采样 ST_N 点）。比例与地球完全
;;   一致（RAD 像素 = 6378.137 km），所以它不是“装饰性的一个大圈”——它就在地球
;;   边缘外 5.5 px 处。位置标记：此刻的推算位置（发光点 + 一个细圈）；在地球背面
;;   （天顶分量 < 0 且投影落在视盘内）的弧段不画。
;; 数据/算法：app/lib/orbit.scm（内嵌 TLE、开普勒推进 + J2 长期项，纯本地计算）。
;; 刷新：整帧场景每 30 s 一次；图层本身另按 ST_UPD_TK 拍重画一小片（见 st_patch）——
;;   标记每秒才走 0.09 px，没必要每拍重算。

;; 缓存槽：启动时一次性 push（模块级 '() 是静态槽，只 push 一次）
(define mkc_orb
  (lambda ()
    (define k 0)
    (while (< k ST_N) {
      (push st_lx 0.0)
      (push st_ly 0.0)
      (push st_lv 0)
      (set! k (+ k 1))
    })))

;; 地固纬经度（度）+ 半径因子 kf（1 = 地球表面）→ 屏幕坐标（写 PROJ_X/PROJ_Y/PROJ_U）。
;;   与着色内核同一套旋转：屏幕切平面按滚转角旋到视点局部系（东/北/天），
;;   再取东/北两个分量正交投影（天顶分量 U 只用于遮挡判定）。
(define proj_pt
  (lambda (latd lond kf)
    (define d 0.0)
    (define cl 0.0)
    (define sl 0.0)
    (define cd 0.0)
    (define sd 0.0)
    (define ee 0.0)
    (define nn 0.0)
    (set! d (* (- lond view_lon) DEGR))
    (set! cl (Math.cos (* latd DEGR)))
    (set! sl (Math.sin (* latd DEGR)))
    (set! cd (Math.cos d))
    (set! sd (Math.sin d))
    (set! ee (* kf (* cl sd)))
    (set! nn (* kf (+ (* (- 0.0 vlat_s) (* cl cd)) (* vlat_c sl))))
    (set! PROJ_X (+ CX (* RAD (- (* ee st_cr) (* nn st_sr)))))
    (set! PROJ_Y (- CY (* RAD (+ (* ee st_sr) (* nn st_cr)))))
    (set! PROJ_U (* kf (+ (* vlat_c (* cl cd)) (* vlat_s sl))))))

;; 正交投影下的遮挡：在地球背面（U<0）且投影点落在视盘内（距球心 < RAD）
(define st_hidden
  (lambda (x y u)
    (and (< u 0.0)
         (< (+ (* (- x CX) (- x CX)) (* (- y CY) (- y CY))) (* RAD RAD)))))

;; 重建图层缓存 + 标记位置（每帧场景开始时、每次图层刷新时各一次）
(define st_begin
  (lambda ()
    (define k 0)
    (define kf 0.0)
    (define x 0.0)
    (define y 0.0)
    (Orb.set_time sim_d sim_s)
    (set! st_t Orb.orb_t)
    (set! st_dt (/ Orb.PERIOD ST_N))
    (set! st_cr (Math.cos (* view_roll DEGR)))
    (set! st_sr (Math.sin (* view_roll DEGR)))
    (set! k 0)
    (while (< k ST_N) {
      (Orb.ring (+ st_t (* k st_dt)))   ; 环上每点都用**当前** GMST（见 orbit.scm）
      (set! kf (/ Orb.orb_r Orb.RE_EQ))
      (proj_pt Orb.orb_lat Orb.orb_lon kf)
      (set! x PROJ_X)
      (set! y PROJ_Y)
      (set_item! st_lx k x)
      (set_item! st_ly k y)
      (if (st_hidden x y PROJ_U) (set_item! st_lv k 0) (set_item! st_lv k 1))
      (set! k (+ k 1))
    })
    ;; 标记 = 采样点 0（此刻）；顺带算出它的包围盒（st_patch 据此擦旧、画新）
    (set! st_mx (get_item st_lx 0))
    (set! st_my (get_item st_ly 0))
    (set! st_mv (get_item st_lv 0))
    (set! st_nx0 (Math.floor (- st_mx ST_PAD)))
    (set! st_ny0 (Math.floor (- st_my ST_PAD)))
    (set! st_nx1 (+ (Math.floor (+ st_mx ST_PAD)) 1))
    (set! st_ny1 (+ (Math.floor (+ st_my ST_PAD)) 1))))

;; 整帧路径（分条重绘 / 退出确认框关闭后的整屏重画）画完图层后，把"已画包围盒"
;; 同步为当前标记的包围盒 —— 否则第一次局部重画会拿初值 0 去并集，一擦擦到整屏。
(define st_mark_b
  (lambda ()
    (set! st_bx0 st_nx0) (set! st_bx1 st_nx1)
    (set! st_by0 st_ny0) (set! st_by1 st_ny1)
    ;; 当前位置标记（含光晕）落到下沿按钮区时，画完标记后需恢复底栏按钮
    (if (and (< (* 1.0 st_bx0) (- W BTN_X0))
             (and (and (> (* 1.0 st_bx1) BTN_X0)
                       (< (* 1.0 st_by0) (+ BTN_Y BTN_H)))
                  (> (* 1.0 st_by1) BTN_Y)))
        (set! bar_dirty 1)
        #f)))

;; 一段轨道线，按行裁剪到 [ya, yb) 后**抗锯齿**绘制（1px、不透明混合）。
;; 为什么不用 (Gfx.set_clip) 限制范围：裁剪矩形只对 draw_point / fill_rect / 圆角矩形 /
;; draw_line 生效，而抗锯齿线走的是 blend_pixel（光斑走 add_pixel）——对它们无效。
;; 所以局部重画改用这里的**参数化行裁剪**：解出 y(t) ∈ [ya,yb) 的那一段再画。
(define st_line_clip
  (lambda (x0 y0 x1 y1 ya yb)
    (define dx 0.0)
    (define dy 0.0)
    (define ta 0.0)
    (define tb 0.0)
    (define t0 0.0)
    (define t1 0.0)
    (set! dx (- x1 x0))
    (set! dy (- y1 y0))
    (if (== dy 0.0)
        (if (and (>= y0 (* 1.0 ya)) (< y0 (* 1.0 yb)))
            (Gfx.draw_line_aa_mode x0 y0 x1 y1 (max2 1.0 GSC) ORB_R ORB_G ORB_B 1)
            #f)
        {
          (set! ta (/ (- ya y0) dy))
          (set! tb (/ (- yb y0) dy))
          (set! t0 ta)
          (set! t1 tb)
          (if (> t0 t1) { (set! t0 tb) (set! t1 ta) } #f)
          (if (< t0 0.0) (set! t0 0.0) #f)
          (if (> t1 1.0) (set! t1 1.0) #f)
          (if (>= t0 t1)
              #f
              (Gfx.draw_line_aa_mode (+ x0 (* t0 dx)) (+ y0 (* t0 dy))
                                     (+ x0 (* t1 dx)) (+ y0 (* t1 dy))
                                     (max2 1.0 GSC) ORB_R ORB_G ORB_B 1))
        })))

;; 轨道环：只画两端都可见的弧段（被地球挡住的不画）。
;;
;; 抗锯齿线**不是幂等**的（按覆盖率混合，同一处画两遍就更实一分），所以本图层每帧
;; 只在"像素刚好是背景状态"的位置画一次：
;;   · 场景整帧：分条重绘期间不画，`rnd_finish` 里擦一遍球外旧环再整条画一次；
;;   · 粗预览（拖动）：每帧先擦旧环 → 粗预览重画球内 → 整条画一次；
;;   · 局部重画（标记）：只擦标记那一小片，环按行裁剪只补这一片。
;; 1px 的环在 320x240 上是技术线条，抗锯齿让它在亮地球上不再是硬边台阶。
(define st_ring
  (lambda (ya yb)
    (define k 0)
    (define k2 0)
    (if (== st_on 1)
        {
          (set! k 0)
          (while (< k ST_N) {
            (set! k2 (+ k 1))
            (if (>= k2 ST_N) (set! k2 0) #f)
            (if (and (== (get_item st_lv k) 1) (== (get_item st_lv k2) 1))
                (st_line_clip (get_item st_lx k) (get_item st_ly k)
                              (get_item st_lx k2) (get_item st_ly k2) ya yb)
                #f)
            (set! k (+ k 1))
          })
        }
        #f)))

;; 当前位置标记：一层加色光斑 + 一个细准星圈 + 亮核（画在环之后）。
;; 注意它**不是**幂等的（光斑按 alpha 叠加）：每次都要先擦干净再画一次。
;;
;; 卫星在地球背面时（vis=0）**什么都不画** —— 真实遮挡就是看不见；位置本身仍然有
;; 左下角的三行推算值（距地/速度/星下点）可读。（早期版本在这里画过一个很暗的空心圈
;; 当"被遮挡"提示，但它等于把卫星画穿了地球，已去掉。）
(define st_marker
  (lambda ()
    (if (and (== st_on 1) (== st_mv 1))
        {
          (Gfx.fill_glow_aa_add st_mx st_my ST_MR 70 170 220 0.55)
          (Gfx.draw_circle (Math.round st_mx) (Math.round st_my) ST_CR 46 120 152)
          (Gfx.fill_dot_aa st_mx st_my ST_DR 210 246 255)
        }
        #f)))

;; 只把矩形 [x0,x1)×[y0,y1) 里**落在渲染窗之外**的部分填回背景渐变（窗内不动，
;; 留给着色内核重画）。球外除了背景没有别的内容：星点半径 > 1.2R（108px），而轨道环
;; 最多到 ~97px（含抗锯齿溢出），所以"背景 = 那条渐变公式"在这里是精确的。
(define st_bg_out
  (lambda (x0 y0 x1 y1)
    ;; 若擦除矩形压到底栏按钮区，记录待补画（背景重填会盖掉按钮）
    (if (and (< (* 1.0 x0) (- W BTN_X0))
             (and (and (> (* 1.0 x1) BTN_X0)
                       (< (* 1.0 y0) (+ BTN_Y BTN_H)))
                  (> (* 1.0 y1) BTN_Y)))
        (set! bar_dirty 1)
        #f)
    (define y y0)
    (define dy 0.0)
    (define dy2 0.0)
    (define xe 0.0)
    (define xa 0.0)
    (define xb 0.0)
    (define la 0.0)
    (define lb 0.0)
    (while (< y y1) {
      (set! dy (- (* 1.0 y) CY))
      (set! dy2 (* dy dy))
      (set! xa 0.0)
      (set! xb 0.0)                       ; 窗宽 0 ⇒ 整行都在窗外
      (if (< dy2 XMAX2)
          {
            (set! xe (Math.sqrt (- XMAX2 dy2)))
            (set! xa (- CX xe))
            (set! xb (+ CX xe))
          }
          #f)
      ;; 左段 [x0, xa)
      (set! la (* 1.0 x0))
      (set! lb xa)
      (if (> lb (* 1.0 x1)) (set! lb (* 1.0 x1)) #f)
      (if (> lb la) (bg_fill la y (- (Math.floor lb) la) 1) #f)
      ;; 右段 [xb, x1]
      (set! la xb)
      (if (< la (* 1.0 x0)) (set! la (* 1.0 x0)) #f)
      (if (> (* 1.0 x1) la)
          (bg_fill (Math.floor la) y (+ 1 (- x1 (Math.floor la))) 1)
          #f)
      (set! y (+ y 1))
    })))

;; 擦掉**上一次画出的**轨道环的球外部分（沿旧路径把那一带填回背景渐变）。
;;
;; 逐段擦：包围盒左右上下各留 1px（抗锯齿的溢出像素落在线的两侧），并且**只填渲染窗
;; 之外**那一侧（窗内留给着色内核重画）。旧版只擦"两端都在窗外"的整段，跨地球边缘的
;; 那几段球外部分永远擦不掉 —— 拖动视点后就在地球边缘留下一圈残影（本次修的就是它）。
;; 必须在 st_begin（它会覆盖缓存）之前调用。
(define st_erase_ring
  (lambda ()
    (define k 0)
    (define k2 0)
    (define x0 0.0)
    (define y0 0.0)
    (define x1 0.0)
    (define y1 0.0)
    (define lx 0.0)
    (define hx 0.0)
    (define ly 0.0)
    (define hy 0.0)
    (while (< k ST_N) {
      (set! k2 (+ k 1))
      (if (>= k2 ST_N) (set! k2 0) #f)
      (if (and (== (get_item st_lv k) 1) (== (get_item st_lv k2) 1))
          {
            (set! x0 (get_item st_lx k))
            (set! y0 (get_item st_ly k))
            (set! x1 (get_item st_lx k2))
            (set! y1 (get_item st_ly k2))
            (set! lx x0)
            (set! hx x1)
            (if (< x1 x0) { (set! lx x1) (set! hx x0) } #f)
            (set! ly y0)
            (set! hy y1)
            (if (< y1 y0) { (set! ly y1) (set! hy y0) } #f)
            (st_bg_out (Math.floor (- lx 1.0))
                       (Math.floor (- ly 1.0))
                       (+ (Math.floor (+ hx 1.0)) 1)
                       (+ (Math.floor (+ hy 1.0)) 1))
          }
          #f)
      (set! k (+ k 1))
    })))

;; 擦掉标记的球外部分（球内那部分由场景重绘/粗预览覆盖）
(define st_erase_marker
  (lambda ()
    (st_bg_out st_bx0 st_by0 st_bx1 st_by1)))

;; 清理粗预览块可能越出整质量渲染覆盖范围的环带（仅在预览后启动整质量重绘前调用）。
;; 预览块（ST_PREV×ST_PREV）会涂到圆盘边缘外/整质量采样漏掉的最右列；这里在整质量
;; 着色前把 [RIN, ROUT] 环带先填回背景渐变，随后整质量只覆盖自己实际绘制的像素，
;; 未被覆盖的边缘像素就保持正确的背景（不再留预览残影）；环/标记/HUD 稍后按原顺序重画。
;; 预览帧本身的绘制路径完全不变。
(define st_clean_band
  (lambda ()
    (define y 0)
    (define dy 0.0)
    (define dy2 0.0)
    (define rin 0.0)
    (define rout 0.0)
    (define rin2 0.0)
    (define rout2 0.0)
    (define xo 0.0)
    (define xi 0.0)
    (define xl 0.0)
    (define xr 0.0)
    (define xa 0.0)
    (define xb 0.0)
    (define w 0.0)
    (set! rin (- XMAXR 3.0))
    (if (< rin 0.0) (set! rin 0.0) #f)
    (set! rout (+ XMAXR (- ST_PREV 0.5)))
    (set! rin2 (* rin rin))
    (set! rout2 (* rout rout))
    (if (and (< (- CY rout) (+ BTN_Y BTN_H))
             (> (+ CY rout) BTN_Y))
        (set! bar_dirty 1)
        #f)
    (while (< y H) {
      (set! dy (- (* 1.0 y) CY))
      (set! dy2 (* dy dy))
      (if (< dy2 rout2)
          {
            (set! xo (Math.sqrt (- rout2 dy2)))
            (set! xl (- CX xo))
            (set! xr (+ CX xo))
            (if (< dy2 rin2)
                {
                  (set! xi (Math.sqrt (- rin2 dy2)))
                  ;; 左环带 [xl, CX-xi)，右环带 (CX+xi, xr]
                  (set! xa (Math.floor (- xl 1.0)))
                  (set! xb (Math.floor (+ (- CX xi) 1.0)))
                  (if (< xa 0.0) (set! xa 0.0) #f)
                  (if (> xb (* 1.0 W)) (set! xb (* 1.0 W)) #f)
                  (if (> xb xa) (bg_fill xa y (- xb xa) 1.0) #f)
                  (set! xa (Math.floor (- (+ CX xi) 1.0)))
                  (set! xb (Math.floor (+ xr 2.0)))
                  (if (< xa 0.0) (set! xa 0.0) #f)
                  (if (> xb (* 1.0 W)) (set! xb (* 1.0 W)) #f)
                  (if (> xb xa) (bg_fill xa y (- xb xa) 1.0) #f)
                }
                {
                  (set! xa (Math.floor (- xl 1.0)))
                  (set! xb (Math.floor (+ xr 2.0)))
                  (if (< xa 0.0) (set! xa 0.0) #f)
                  (if (> xb (* 1.0 W)) (set! xb (* 1.0 W)) #f)
                  (if (> xb xa) (bg_fill xa y (- xb xa) 1.0) #f)
                })
          }
          #f)
      (set! y (+ y 1))
    })))

;; 背景重填的"只在渲染窗之外"版本（st_bg_out 的矩形封装，x1/y1 为并集边界）。
;; 贴在屏幕四边的文字带（信息行、空间站信息卡）用了它：**绝不能拿不透明的背景色
;; 去盖渲染窗**——球心居中后（矮屏 320x240：球的视圆盘底缘在 y=210）信息行
;; (y=INFO_Y..+14) 一定压在球的底部，整条刷背景就会把地球"切"出一条黑条。
;; 文字本身都落在窗体之外（见各自的宽度说明），所以只擦窗外就够了。
(define bg_out_rect
  (lambda (x0 y0 w h)
    (st_bg_out x0 y0 (+ x0 w) (+ y0 h))))

;; 矩形与渲染窗（球 + 球外辉光那个圆）是否相交：取矩形离圆心最近的点
(define rect_in_win
  (lambda (x0 y0 x1 y1)
    (define px 0.0)
    (define py 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (set! px (if (< CX x0) x0 (if (> CX x1) x1 CX)))
    (set! py (if (< CY y0) y0 (if (> CY y1) y1 CY)))
    (set! dx (- px CX))
    (set! dy (- py CY))
    (< (+ (* dx dx) (* dy dy)) XMAX2)))

(define st_card_erase
  (lambda ()
    ;; 只擦渲染窗之外那部分背景；每行擦除宽度按当前字号实测（三行样本串 + 余量），
    ;; 不随手加宽：这些列贴着轨道环，多擦会蹭掉环的球外段。
    (bg_out_rect ST_CARD_X (- ST_CARD_Y (u 2)) CARD_W1 (+ IH (u 4)))
    (bg_out_rect ST_CARD_X (- (+ ST_CARD_Y CARD_LS) (u 2)) CARD_W2 (+ IH (u 4)))
    (bg_out_rect ST_CARD_X (- (+ ST_CARD_Y (* 2 CARD_LS)) (u 2)) CARD_W3 (+ IH (u 4)))))

;; 左下角推算值：距地高度 / 轨道速度 / 星下点（大地纬经度）。数值**每秒**重算一次
;; （Orb.set_time 只有一次开普勒迭代 + 十几次三角函数，比画三行字便宜）。
(define st_card
  (lambda ()
    (define ala 0.0)
    (define alo 0.0)
    (define s "")
    (st_card_erase)
    (if (and (== st_on 1) (== hud_dim 0))
        {
          (Orb.set_time sim_d sim_s)
          (set! s (String.concat "距地 " (String.concat
                     (String.atom_to_string (Math.floor (+ Orb.orb_alt 0.5))) "km")))
          (Gfx.draw_text_px PM s ST_CARD_X ST_CARD_Y HUD_R HUD_G HUD_B)
          (set! s (String.concat "v " (String.concat (num_fix Orb.orb_v 2) "km/s")))
          (Gfx.draw_text_px PM s ST_CARD_X (+ ST_CARD_Y CARD_LS) 150 208 236)
          (set! ala (Math.abs Orb.orb_latg))
          (set! alo Orb.orb_lon)
          (if (> alo 180.0) (set! alo (- 360.0 alo)) #f)
          (set! s (num_fix ala 1))
          (set! s (String.concat s (if (>= Orb.orb_latg 0.0) "N " "S ")))
          (set! s (String.concat s (num_fix alo 1)))
          (set! s (String.concat s (if (> Orb.orb_lon 180.0) "W" "E")))
          (Gfx.draw_text_px PM s ST_CARD_X (+ ST_CARD_Y (* 2 CARD_LS)) HUD_R HUD_G HUD_B)
        }
        #f)))

;; 把 [y0,y1) 行、[x0,x1] 列那一带重画一遍：着色窗之外填背景渐变（与 draw_bg
;; 同一条带公式）、窗内跑同一套着色内核 —— 于是旧图层被真正擦掉，而不是拿一块纯色
;; 去盖。**只填标记那一带的列**：背景重填是不透明的、会顺手擦掉落在里面的星点/按钮
;; 边缘，范围越小越安全。
(define st_repaint
  (lambda (y0 y1 x0 x1)
    (define y y0)
    (define dy 0.0)
    (define dy2 0.0)
    (define xe 0.0)
    (define xa 0.0)
    (define xb 0.0)
    (define la 0.0)
    (define lb 0.0)
    (while (< y y1) {
      (set! dy (- (* 1.0 y) CY))
      (set! dy2 (* dy dy))
      (set! xa 0.0)
      (set! xb (* 1.0 W))
      (if (< dy2 XMAX2)
          {
            (set! xe (Math.sqrt (- XMAX2 dy2)))
            (set! xa (- CX xe))
            (set! xb (+ CX xe))
          }
          #f)
      (set! xa (if (< xa 0.0) 0.0 xa))
      (if (> xb (* 1.0 W)) (set! xb (* 1.0 W)) #f)
      ;; 左段 [x0, xa) 与右段 [xb, x1] 在着色窗之外
      (set! la x0)
      (set! lb xa)
      (if (> lb x1) (set! lb x1) #f)
      (if (> lb la) (bg_fill la y (- (Math.floor lb) la) 1) #f)
      (set! la xb)
      (if (< la x0) (set! la x0) #f)
      (if (< x1 la) (set! la x1) #f)
      (if (> x1 la) (bg_fill (Math.floor la) y (+ 1 (- x1 (Math.floor la))) 1) #f)
      (set! y (+ y 1))
    })
    (rnd_draw y0 y1 1.0)))

;; 矩形相交（用于判定"这一带碰到了哪块 UI"）
(define rect_hit
  (lambda (x0 y0 x1 y1 rx0 ry0 rx1 ry1)
    (and (< x0 rx1) (and (> x1 rx0) (and (< y0 ry1) (> y1 ry0))))))

;; 图层刷新：只重画标记前后两个包围盒的并集那一小片（整帧场景 ~30 s 才重算一次）。
;; 行内先擦（st_repaint）→ 裁到这一带重画图层 → 补被这一带碰到的 UI。
;; 注意：按钮/退出按钮的圆角与抗锯齿边缘**不是**幂等绘制（重复画会越描越深），
;; 所以只有真的碰到才补画；控制条（y ≥ BTN_Y）永远不会被碰到，一律不碰。
(define st_patch
  (lambda ()
    (define y0 0)
    (define y1 0)
    (define x0 0)
    (define x1 0)
    (define oy0 st_by0)
    (define oy1 st_by1)
    (define ox0 st_bx0)
    (define ox1 st_bx1)
    (st_begin)
    (set! y0 st_ny0)
    (if (< oy0 y0) (set! y0 oy0) #f)
    (set! y1 st_ny1)
    (if (> oy1 y1) (set! y1 oy1) #f)
    (set! x0 (- st_nx0 2))
    (if (< (- ox0 2) x0) (set! x0 (- ox0 2)) #f)
    (set! x1 (+ st_nx1 2))
    (if (> (+ ox1 2) x1) (set! x1 (+ ox1 2)) #f)
    (if (< y0 0) (set! y0 0) #f)
    (if (> y1 H) (set! y1 H) #f)
    (if (< x0 0) (set! x0 0) #f)
    (if (> x1 W) (set! x1 W) #f)
    (if (and (< (* 1.0 x0) (- W BTN_X0))
             (and (and (> (* 1.0 x1) BTN_X0)
                       (< (* 1.0 y0) (+ BTN_Y BTN_H)))
                  (> (* 1.0 y1) BTN_Y)))
        (set! bar_dirty 1)
        #f)
    (st_repaint y0 y1 x0 x1)        ; 这一带先精确擦回背景状态
    (st_ring y0 y1)                 ; 环只补这一带（AA 线不受裁剪区约束 ⇒ 行裁剪）
    (st_marker)
    (if (rect_hit x0 y0 x1 y1 (- ST_CARD_X (u 2)) (- ST_CARD_Y (u 4))
                 (+ (+ ST_CARD_X CARD_WMAX) (u 4)) (+ (+ ST_CARD_Y CARD_H) (u 2))) (st_card) #f)
    (if (rect_hit x0 y0 x1 y1 (- EXIT_X (u 2)) (- EXIT_Y (u 2))
                 (+ (+ EXIT_X EXIT_W) (u 2)) (+ (+ EXIT_Y EXIT_H) (u 2)))
        (if (== hud_dim 0) (EX.draw_button_at EXIT_X EXIT_Y) #f)
        #f)
    (if (rect_hit x0 y0 x1 y1 INFO_X0 (- INFO_Y (u 3)) W (+ (+ INFO_Y INFO_H) (u 2)))
        (if (== hud_dim 0) (draw_info) #f)
        #f)
    (if (rect_hit x0 y0 x1 y1 (rnd (- (/ W 2.0) (/ VIEW_W 2.0))) 0
                 (rnd (+ (/ W 2.0) (/ VIEW_W 2.0))) TOP_H)
        (if (== hud_dim 0) (draw_view) #f)
        #f)
    (if (rect_hit x0 y0 x1 y1 0 0 (+ (+ CLK_X CLK_W) (u 2)) TOP_H)
        (if (== hud_dim 0) (draw_clock) #f)
        #f)
    (if (== bar_dirty 1) (repair_bar) #f)
    (Gfx.refresh)
    (set! st_bx0 st_nx0) (set! st_bx1 st_nx1)
    (set! st_by0 st_ny0) (set! st_by1 st_ny1)
    (st_log)))

;; 图层开关（第 5 枚按钮 / 键位 i）：轨道环的显隐必须重算一帧场景才能擦干净
(define st_toggle
  (lambda ()
    (set! st_on (if (== st_on 1) 0 1))
    (set! scene_dirty 1)
    (set! ui_dirty 1)
    (Orb.set_time sim_d sim_s)
    (st_log)))

;; 诊断行（e2e 断言：星下点/高度/速度/屏幕坐标/TLE 历元与年龄）
(define st_log
  (lambda ()
    (Orb.set_time sim_d sim_s)      ; st_begin 的 ring 采样会把 orb_* 停在第 180 个采样点上
    (display "[globe] station on=") (display st_on)
    (display " lat=") (display (num_fix Orb.orb_latg 2))
    (display " lon=") (display (num_fix Orb.orb_lon 2))
    (display " alt=") (display (num_fix Orb.orb_alt 1))
    (display " v=") (display (num_fix Orb.orb_v 2))
    (display " r=") (display (num_fix (/ Orb.orb_r Orb.RE_EQ) 2))
    (display " sx=") (display (num_fix st_mx 1))
    (display " sy=") (display (num_fix st_my 1))
    (display " vis=") (display st_mv)
    (display " tle=") (display (Orb.tle_date_str))
    (display " age=") (display (num_fix Orb.orb_age 2))
    (newline)))

;; ---- 视点（相机）操作 ----------------------------------------------------

;; 滚转/经度环绕到 [0,360)，纬度不环绕（直接截到 ±90°）
(define view_norm
  (lambda ()
    (while (>= view_lon 360.0) (set! view_lon (- view_lon 360.0)))
    (while (< view_lon 0.0) (set! view_lon (+ view_lon 360.0)))
    (while (>= view_roll 360.0) (set! view_roll (- view_roll 360.0)))
    (while (< view_roll 0.0) (set! view_roll (+ view_roll 360.0)))
    (view_update)))

;; 视点参数变了：重算三角函数、贴图列基准、屏幕→局部系的旋转系数，再重投太阳
(define view_update
  (lambda ()
    (define a 0.0)
    (set! a (* view_lat (/ PI 180.0)))
    (set! vlat_s (Math.sin a))
    (set! vlat_c (Math.cos a))
    (set! a (* view_roll (/ PI 180.0)))
    (set! RC (* RINV (Math.cos a)))
    (set! RS (* RINV (Math.sin a)))
    (set! RSn (- 0.0 RS))
    (set! lonbase (+ view_lon 60.0))
    (sun_local)
    (aurora_update)))

;; 平移视点（度）：dlat 向北为正，dlon 向东为正。经度方向按 1/cos(φ0) 补偿
;; （拖动时屏幕位移与经度的关系就是 cos(φ0) 倍；高纬下限 0.25 防“打滑”）。
(define cam_nudge
  (lambda (dlat dlon)
    (define cf 0.0)
    (set! view_lat (+ view_lat dlat))
    (if (> view_lat 90.0) (set! view_lat 90.0) #f)
    (if (< view_lat (- 0.0 90.0)) (set! view_lat (- 0.0 90.0)) #f)
    (set! cf (Math.cos (* view_lat (/ PI 180.0))))
    (if (< cf 0.25) (set! cf 0.25) #f)
    (set! view_lon (+ view_lon (/ dlon cf)))
    (view_norm)
    (set! rnd_mode 0)               ; 正在跑的旧视角整质量重绘作废（随后有粗预览盖满）
    (set! cam_dirty 1)
    (set! cam_settle CAM_SETTLE)))

;; 手指拖动 (dx,dy) 像素 → 视点移动（Google Earth 手感：手指往哪拖，地面就往哪走）
;; 拖右 ⇒ 视点往西（经度减），拖下 ⇒ 视点往北（纬度增）。
(define cam_move
  (lambda (dx dy)
    (cam_nudge (* dy cam_k) (* (- 0.0 dx) cam_k))))

;; 滚转到指定角度（度，任意实数）—— 拨轮手势与键盘/按钮都走这里
(define cam_roll_set
  (lambda (r)
    (set! view_roll r)
    (view_norm)
    (set! rnd_mode 0)
    (set! cam_dirty 1)
    (set! cam_settle CAM_SETTLE)))

;; 滚转一档（度）
(define cam_roll
  (lambda (d)
    (cam_roll_set (+ view_roll d))))

;; 复位：回到 0°N 120°E、正北朝上（与启动时的视角一致）
(define cam_reset
  (lambda ()
    (set! view_lat 0.0)
    (set! view_lon 120.0)
    (set! view_roll 0.0)
    (view_norm)
    (set! rnd_mode 0)
    (set! cam_dirty 1)
    (set! cam_settle 1)             ; 下一拍立刻开始整质量重绘
    (display "[globe] view reset") (newline)))

;; 视角诊断行（e2e / 与 Python 参考渲染器对比用；每次整质量重绘开始时打一行）。
;; bj= 是左上角时钟用的**同一份**北京日期/时刻（同一函数拼出来的字符串），
;; 供 e2e 断言"北京时间 = UTC+8 且格式为 YYYY-MM-DD / hh:mm:ss"。
(define view_log
  (lambda (tag)
    (bj_sync)
    (display "[globe] ") (display tag)
    (display " lat=") (display (num_fix view_lat 2))
    (display " lon=") (display (num_fix view_lon 2))
    (display " roll=") (display (num_fix view_roll 1))
    (display " hud=") (display (view_str))
    (display " sun=(")
    (display (Math.to_fixed SE 4)) (display ",")
    (display (Math.to_fixed SN 4)) (display ",")
    (display (Math.to_fixed SU 4)) (display ")")
    (display " bj=") (display (bj_date_str)) (display "T") (display (bj_time_str))
    (newline)))

;; ---- 场景绘制 ---------------------------------------------------------------
;;
;; 逐像素着色内核。st = 采样步长：1 = 整质量（每拍 STRIP 行、分条推进），
;; st > 1 = 粗预览（每个 st×st 像素块只算一次，fill_rect 一次填满）。
;; 拖动时走粗预览（像素量 1/st²，整帧 ≈33ms），松手后由 cam_settle 倒计时
;; 回到整质量分条重绘。所有着色计算都在**视点局部系**里做：屏幕切平面分量
;; (dxf,dyf)/R 先按滚转角旋到 (xe,xn)，再用 xU = w 补齐球面法向。

(define rnd_start
  (lambda ()
    (define jump 0)
    (sun_ephem)
    (view_update)
    ;; 时刻大跳（时间机器的 ←/→/↑/↓、跨日）时，屏上的旧环已经不在新路径附近：
    ;; 先用**旧缓存**把它擦掉，否则它会在球外一直留到收尾（甚至变成残影）。
    ;; 正常 30 s 周期只漂 0.2 px，收尾时按新路径擦一遍（±1px 余量）就够。
    (if (not (== st_dd sim_d)) (set! jump 1) #f)
    (if (> (Math.abs (- sim_s st_ds)) 240.0) (set! jump 1) #f)
    (if (== jump 1)
        {
          (st_erase_ring)
          (st_erase_marker)
        }
        #f)
    (if (== prev_dirty 1)
        {
          (st_clean_band)
          (set! prev_dirty 0)
        }
        #f)
    (if (== bar_dirty 1) (repair_bar) #f)
    (st_begin)                      ; 空间站图层缓存（与当前视点/时刻一致）
    (set! scen_sod sim_s)
    (set! scene_dirty 0)
    (set! rnd_y ROW_Y0)
    (set! rnd_mode 1)
    (set! st_tk 0)
    (view_log "scene start")
    (st_log)))                      ; 诊断行：每帧场景开始时打一行（e2e 用）

(define rnd_draw
  (lambda (y0 y1 st)
    ;; 热循环只读局部槽（原模块变量的值在本调用内不变 → 数值逐位相同，仅省去逐像素 load）
    (define W_ W) (define CX_ CX) (define CY_ CY) (define R2I_ R2I)
    (define XM2_ XMAX2) (define RAD_ RAD) (define DEG_ DEG) (define ROWH_ ROWH)
    (define TCOLS_ TCOLS) (define ROWLAST_ ROWLAST) (define RC_ RC)
    (define RS_ RS) (define RSn_ RSn) (define vlat_s_ vlat_s) (define vlat_c_ vlat_c)
    (define SE_ SE) (define SN_ SN) (define SU_ SU) (define lonbase_ lonbase)
    (define HX_ HX) (define HY_ HY) (define HZ_ HZ) (define clouds_ clouds_on)
    (define ATM_R_ ATM_R) (define ATM_G_ ATM_G) (define ATM_B_ ATM_B)
    (define ATM_FLOOR_ ATM_FLOOR) (define ATM_AMB_ ATM_AMB) (define ATM_AMB1_ ATM_AMB1)
    (define ATM_LIFT_ ATM_LIFT) (define ATM_LIFT_K_ ATM_LIFT_K)
    (define EDGE_K_ EDGE_K) (define HS2P1_ HS2P1)
    (define SUN_FLOOR_ SUN_FLOOR) (define SUN_FLOOR1_ SUN_FLOOR1)
    (define SUN_SOFT_ SUN_SOFT) (define DUSK_HI_ DUSK_HI) (define DUSK_SPAN_ DUSK_SPAN)
    (define CLOUD_K_ CLOUD_K) (define CIRRUS_K_ CIRRUS_K)
    (define CIRRUS_ALB_ CIRRUS_ALB) (define CLOUD_LIFT_ CLOUD_LIFT)
    (define CLOUD_BASE_ CLOUD_BASE) (define CLOUD_DENSE_ CLOUD_DENSE)
    (define GLINT_CORE_ GLINT_CORE) (define GLINT_CORE_K_ GLINT_CORE_K)
    (define GLINT_WIDE_ GLINT_WIDE) (define GLINT_WIDE_K_ GLINT_WIDE_K)
    (define SUN_RED_ SUN_RED) (define MIE_A_ MIE_A) (define MIE_FLAT_ MIE_FLAT)
    (define MIE_PHASE_ MIE_PHASE)
    (define ME_ ME) (define MN_ MN) (define MU_ MU)
    (define PE_ PE) (define PN_ PN) (define PU_ PU)
    (define QE_ QE) (define QN_ QN) (define QU_ QU)
    (define AUR_R1Q_ AUR_R1Q) (define AUR_R2Q_ AUR_R2Q) (define AUR_R3Q_ AUR_R3Q)
    (define AUR_I1_ AUR_I1) (define AUR_I2_ AUR_I2) (define AUR_I3_ AUR_I3)
    (define AUR_C1_ AUR_C1) (define AUR_C2_ AUR_C2) (define AUR_C3_ AUR_C3)
    (define AUR_V1_ AUR_V1) (define AUR_V2_ AUR_V2) (define AUR_V3_ AUR_V3)
    (define AUR_ASY_ AUR_ASY) (define AUR_WAVS_ AUR_WAVS)
    (define AUR_D0_ AUR_D0) (define AUR_DK_ AUR_DK) (define AUR_NB_ AUR_NB)
    (define AUR_G1_ AUR_G1) (define AUR_G2_ AUR_G2) (define AUR_G3_ AUR_G3)
    (define AUR_PL_ AUR_PL) (define AUR_PH_ AUR_PH)
    (define HALO_U_ HALO_U) (define AIR0_ AIR0) (define S3L_ S3L)
    (define BG_R_ BG_R) (define BG_G_ BG_G) (define BG_B_ BG_B)
    (define TXR_ TXR) (define TXG_ TXG) (define TXB_ TXB)
    (define TXN_ TXN) (define TXW_ TXW) (define TXC_ TXC)
    (define y y0)
    (define yend y1)
    (define hf (* 0.5 (- st 1.0)))      ; 块中心相对块左上角的偏移
    (define bh st)                      ; 本行像素块的高度（末端块会被 yend 截短）
    (define xa 0.0)
    (define xb 0.0)
    (define x 0.0)
    (define dyf 0.0)
    (define dy2 0.0)
    (define rowc 0.0)
    (define rown 0.0)
    (define dxf 0.0)
    (define q 0.0)
    (define xe 0.0)
    (define xn 0.0)
    (define w 0.0)
    (define sny 0.0)
    (define rowoff 0.0)
    (define dlon 0.0)
    (define dot 0.0)
    (define col 0.0)
    (define idx 0.0)
    (define cr 0.0)
    (define cg 0.0)
    (define cb 0.0)
    (define r 0.0)
    (define g 0.0)
    (define b 0.0)
    (define k 0.0)
    (define nh 0.0)
    (define dev 0.0)
    (define t1 0.0)
    (define t2 0.0)
    (define gl 0.0)
    (define nc 0.0)
    (define nv 0.0)
    (define lk 0.0)
    (define sunv 0.0)
    (define dl 0.0)
    (define datm 0.0)
    (define sfac 0.0)
    (define dusk 0.0)
    (define airs 0.0)
    (define warm 0.0)
    (define mie 0.0)
    (define ca 0.0)
    (define csun 0.0)
    (define scloud SUN_FLOOR_)
    (define ca1 0.0)
    (define clca 0.0)
    (define cl 0.0)
    (define lit 0.0)
    (define air 0.0)
    (define s3 0.0)
    (define sl 0.0)
    (define sa 0.0)
    (define ar 0.0)
    (define ag 0.0)
    (define ab 0.0)
    (define cov 0.0)
    (define bo 0.0)
    (define xo 0.0)
    (define xext 0.0)
    (define rr 0.0)
    (define gg 0.0)
    (define bb 0.0)
    (define au 0.0)
    (define at 0.0)
    (define av 0.0)
    (define aw 0.0)
    (define bu 0.0)
    (define g1 0.0)
    (define rd 0.0)
    (define bl 0.0)
    (define dk 0.0)
    (define md 0.0)
    (define dn 0.0)
    (define nb 0.0)
    (define aa 0.0)
    (define ab2 0.0)
    (define us 0.0)
    (define us3 0.0)
    (define go 0)
    (define hxy 0.0)
    (define av1 0.0)
    (define av2 0.0)
    (define av3 0.0)
    (define at3 0.0)
    (define g2 0.0)
    (define g3 0.0)
    (define wv 0.0)
    (while (< y yend) {
      (set! dyf (- (+ y hf) CY_))
      (set! dy2 (* dyf dyf))
      ;; 粗预览的像素块不越出渲染窗（否则会在窗口下沿留一条被压暗的缝）
      (set! bh st)
      (if (> (+ y st) yend) (set! bh (- yend y)) #f)
      (if (< dy2 XM2_)
          {
            ;; 屏幕切平面 → 视点局部系（东,北）：按滚转角旋转。dyf 对一行是常量，
            ;; 所以 rowc/rown 提到行外算，逐像素只剩两次乘法。
            (set! rowc (* (- 0.0 dyf) RS_))
            (set! rown (* (- 0.0 dyf) RC_))
            (set! xext (Math.sqrt (- XM2_ dy2)))
            (set! xa (- CX_ xext))
            (set! xb (+ CX_ xext))
            (set! xa (if (< xa 0.0) 0.0 xa))
            (set! xb (if (> xb (- W_ 1)) (- W_ 1) xb))
            (set! x xa)
            (while (< x xb) {
              (set! dxf (- (+ x hf) CX_))
              (set! q (* (+ (* dxf dxf) dy2) R2I_))
              (if (< q 1.0)
                  { ; ==================== 球面 ====================
                    (set! w (Math.sqrt (- 1.0 q)))
                    (set! xe (+ (* dxf RC_) rowc))
                    (set! xn (+ (* dxf RSn_) rown))
                    (set! dot (+ (* xe SE_) (+ (* xn SN_) (* w SU_))))
                    ;; 经度偏移：Δλ = atan2(xE, cosφ0·xU - sinφ0·xN)
                    (set! col (+ (* (Math.atan2 xe (- (* vlat_c_ w) (* vlat_s_ xn))) DEG_) lonbase_))
                    ;; 列环绕（lonbase_ ∈ [60,420)、Δλ ∈ (-180,180] ⇒ 至多溢出一次）
                    (set! col (if (< col 0.0) (+ col 360.0) col))
                    (set! col (if (>= col 360.0) (- col 360.0) col))
                    ;; 行号必须先取整再乘列数：idx = rowoff + col 、charCodeAt 向下截断，
                    ;; 行号的小数部分会被当成列偏移（旧版 lat=0 时 (1-sinLat)*90 恒为整数，
                    ;; 所以这个隷没暴露；一有纬度/滚转就是满屏环形噪点）。
                    ;; 四舍五入（不是向下取整）：贴图第 r 行的中心在行号 r+0.5 处，
                    ;; 而默认视角下每行恰好落在 .0 —— 向下取整会让 1e-14 的浮点噪声
                    ;; 把整行错到上一行（与旧版逐位不一致），四舍五入稳定。
                    (set! sny (* (- 1.0 (+ (* vlat_s_ w) (* vlat_c_ xn))) ROWH_))
                    (set! sny (if (< sny 0.0) 0.0 (if (> sny ROWLAST_) ROWLAST_ sny)))
                    (set! idx (+ (* (Math.floor (+ sny 0.5)) TCOLS_) col))
                    (set! cr (- (String.charCodeAt idx TXR_) 256.0))
                    (set! cg (- (String.charCodeAt idx TXG_) 256.0))
                    (set! cb (- (String.charCodeAt idx TXB_) 256.0))
                    ;; ---- 地表：太阳漫射（余弦定律）+ 城市灯（随暮色渐亮），**一式到底** ----
                    ;;   sunv = max(0,dot) 只是"直射"的余弦；dot<0 时它连续地变为 0，
                    ;;   残余反照率 SUN_FLOOR_ 在两侧取同一个值 ⇒ 晨昏线上亮度连续。
                    ;;   色相也连续：没有任何"昼/夜两套系数"。
                    (set! sunv (if (> dot 0.0) dot 0.0))
                    (set! k (* (+ SUN_FLOOR_
                                  (* SUN_FLOOR1_ (/ sunv (+ sunv SUN_SOFT_))))
                                (+ 0.44 (* 0.56 w))))      ; 视线角暗化（limb darkening）
                    (set! r (* cr k))
                    (set! g (* cg k))
                    (set! b (* cb k))
                    ;; 城市灯：dot 从 DUSK_HI_ 降到 DUSK_HI_-DUSK_SPAN_ 之间连续点亮
                    (set! dusk (/ (- DUSK_HI_ dot) DUSK_SPAN_))
                    (set! dusk (if (< dusk 0.0) 0.0 (if (> dusk 1.0) 1.0 dusk)))
                    (if (> dusk 0.0)
                        {
                          (set! nc (String.charCodeAt idx TXN_))
                          (set! lk (* (if (> nc 511.0) (- nc 512.0) (- nc 256.0)) dusk))
                          (set! r (+ r (* lk 1.28)))
                          (set! g (+ g (* lk 0.98)))
                          (set! b (+ b (* lk 0.62)))
                        }
                        #f)
                    ;; 海面太阳反光：半角向量 nh，nh≤0 处光斑自然为 0（连续）
                    (if (> (- cb cr) 6.0)
                        {
                          (set! nh (+ (* xe HX_) (+ (* xn HY_) (* w HZ_))))
                          (if (> nh 0.0)
                              {
                                (set! dev (- 1.0 nh))
                                (set! t1 (+ 1.0 (* dev GLINT_CORE_K_)))
                                (set! t2 (+ 1.0 (* dev GLINT_WIDE_K_)))
                                (set! gl (+ (/ GLINT_CORE_ (* t1 t1))
                                            (/ GLINT_WIDE_ (* t2 t2))))
                                (set! r (+ r gl))
                                (set! g (+ g (* gl 0.98)))
                                (set! b (+ b (* gl 0.94)))
                              }
                              #f)
                        }
                        #f)
                    ;; ---- 云层合成（在边缘羽化之前，于是云也随地表一起在视圆盘边缘淡出）----
                    ;;   两层：低云（团块，随厚度由灰白到纯白）+ 高空卷云（薄、丝缕、略偏冷）
                    (set! ca (if (== clouds_ 1)
                                 (* (- (String.charCodeAt idx TXW_) 256.0) CLOUD_K_)
                                 0.0))
                    (if (> ca 0.0)
                        {
                          ;; 云体亮度随"云量/厚度"变化：薄云/边缘发灰、厚云顶纯白
                          ;; —— 只有单一 alpha 通道时，这一项是唯一的"体积感"来源。
                          ;; 云顶高度带来的"晚变暗"：照明里把太阳高度抬 CLOUD_LIFT_（≈2°）
                          (set! csun (+ sunv CLOUD_LIFT_))
                          (set! scloud (+ SUN_FLOOR_ (* SUN_FLOOR1_
                                                 (/ csun (+ csun SUN_SOFT_)))))
                          (set! cl (* (* scloud
                                         (+ 0.62 (* 0.38 w)))
                                      (+ CLOUD_BASE_ (* CLOUD_DENSE_ ca))))
                          (set! ca1 (- 1.0 ca))
                          (set! clca (* cl ca))
                          (set! r (+ (* r ca1) clca))
                          (set! g (+ (* g ca1) clca))
                          (set! b (+ (* b ca1) (* (* cl 1.03) ca)))
                        }
                        #f)
                    (set! ca (if (== clouds_ 1)
                                 (* (- (String.charCodeAt idx TXC_) 256.0) CIRRUS_K_)
                                 0.0))
                    (if (> ca 0.0)
                        {
                          (set! cl (* (* scloud
                                         (+ 0.70 (* 0.30 w)))
                                      CIRRUS_ALB_))
                          (set! ca1 (- 1.0 ca))
                          (set! clca (* cl ca))
                          (set! r (+ (* r ca1) clca))
                          (set! g (+ (* g ca1) clca))
                          (set! b (+ (* b ca1) (* (* cl 1.05) ca)))
                        }
                        #f)
                    ;; 地表边缘羽化：掠射处贴图被压缩成互相矛盾的明暗 texel（锯齿环），
                    ;; 而且大气厚度被夸大后边缘本就该"化开"，所以表面要在最外 ~7px 平滑淡出、
                    ;; 让大气层接管（smoothstep，避免线性斜坡留下环带）。
                    (set! cov (* (- 1.0 q) EDGE_K_))
                    (set! cov (if (> cov 1.0) 1.0 cov))
                    (set! cov (* cov (* cov (- 3.0 (* 2.0 cov)))))
                    (set! r (* r cov))
                    (set! g (* g cov))
                    (set! b (* b cov))
                    ;; 大气内散射（视线在球内：透过大气壳看到地表）
                    ;;   air = 视线方向上的**空气柱密度**（Kasten 型空气量近似
                    ;;   1/sqrt(1-b²+2H)）：天顶 ≈1，掠射（b→1）≈5；
                    ;;   立方后掠射/天顶的比值 ≈125 —— 这正是"宝石蓝只在天顶附近淡淡一层、
                    ;;   越靠边缘越浓、最后在边缘处过曝成青白"的物理来源。
                    (set! air (/ 1.0 (Math.sqrt (- HS2P1_ q))))
                    (set! s3 (- (* air (* air air)) ATM_FLOOR_))
                    (set! s3 (if (< s3 0.0) 0.0 s3))
                    ;; 大气照明用**切点法向的太阳投影** dl = xE·sEast + xN·sNorth
                    ;;（**不含 w 项**）。理由：决定这段大气亮不亮的是"视线掠射路径上
                    ;;  最近点的法向"，而球面在天顶方向每像素只转 0.6°、在视圆盘边缘却
                    ;;  一转就是 6°（球面与视线相切）——用含 w 的地表法向做照明，亮环内侧
                    ;;  必然出现 1px 的亮度断层；dl 跨边缘连续且平滑。
                    (set! dl (+ (* xe SE_) (* xn SN_)))
                    ;; 照明/入射气柱用的天顶角余弦：取 "地表法向" 与 "切点法向" 的较大者
                    ;;   datm = dl + max(0, w·sUp)（= max(dot, dl)）
                    ;;   · 盘面内部（w 大）：= dot —— 散射层就在地表附近，太阳高度取地表值
                    ;;   · 视圆盘边缘（w→0）：= dl —— 与球外连续，且不会因球面相切而 1px 跳变
                    (set! datm dl)
                    (if (> SU_ 0.0) (set! datm (+ dl (* w SU_))) #f)
                    (set! lit (* (+ datm ATM_LIFT_) ATM_LIFT_K_))
                    (set! lit (if (< lit 0.0) 0.0 (if (> lit 1.0) 1.0 lit)))
                    ;; 拆成两股：**被阳光照到的那股**（沿视线看到的日照大气）与**环境那股**
                    ;; （气辉/多次散射）。只有前者按"入射阳光穿过的气柱长度"红化并衰减，
                    ;; 后者保持蓝 —— 否则夜半球的边缘会被红化成灰，而真实轨道照片里它仍是蓝的。
                    ;;   airs = 太阳方向空气量（1/sqrt(cos²+2H)：天顶 1、晨昏 ~4.2）
                    ;;   warm = 蓝的保留率（1/(1+0.3(airs-1))：天顶 1 → 晨昏 ~0.51）
                    ;;   透射率取 warm³ ⇒ 晨昏线附近既偏暖又明显变暗，不会与正午亮环同亮。
                    (set! sunv (if (< datm 0.0) 0.0 datm))
                    (set! warm (/ 1.0 (+ 1.0 (* SUN_RED_
                                  (- (/ 1.0 (Math.sqrt (+ (* sunv sunv) HS2))) 1.0)))))
                    (set! sl (* (* (* s3 ATM_AMB1_) lit) (* warm (* warm warm))))
                    (set! sa (* s3 ATM_AMB_))
                    ;; 米氏白雾：与瑞利同源衰减（入射光谱），但**三通道等权** ⇒
                    ;;   叠在蓝调之上会把亮区压向灰白、并抬起暗部（朦胧感）。
                    (set! mie (* (* (+ MIE_FLAT_ (* MIE_A_ (* air air))) (* lit MIE_PHASE_))
                                warm))
                    (set! ar (+ (+ (* (* sl ATM_R_) (- 2.0 warm)) (* sa ATM_R_)) mie))
                    (set! ag (+ (+ (* (* sl ATM_G_) (+ 0.4 (* 0.6 warm))) (* sa ATM_G_)) mie))
                    (set! ab (+ (+ (* (* sl ATM_B_) warm) (* sa ATM_B_)) mie))
                    (set! rr (+ r (/ (* 255.0 ar) (+ ar 1.0))))
                    (set! gg (+ g (/ (* 255.0 ag) (+ ag 1.0))))
                    (set! bb (+ b (/ (* 255.0 ab) (+ ab 1.0))))}
                  { ; ==================== 球外：只有大气（柔和边缘） ====================
                    ;; 球外只有大气：柱密度从 b=1 处的值起，按三次缓出平滑归零
                    ;;   用 exp(-u/H)³ 曾让辉光每 1px 掉一半（1/e 尺度只剩 3px），
                    ;;   肉眼就是"一圈硬边的亮环"；三次窗在整个 HALO_U_（≈12px）上
                    ;;   连续衰减且末端斜率为 0 ⇒ 边缘化开、与球内在 b=1 严格连续。
                    (set! xo (- 1.0 (/ (- (Math.sqrt q) 1.0) HALO_U_)))
                    (set! xo (if (< xo 0.0) 0.0 xo))
                    (set! s3 (* S3L_ (* xo (* xo xo))))
                    (set! xe (+ (* dxf RC_) rowc))
                    (set! xn (+ (* dxf RSn_) rown))
                    (set! dl (+ (* xe SE_) (* xn SN_)))   ; 缘上法向的太阳投影（可为负）
                    (set! lit (* (+ dl ATM_LIFT_) ATM_LIFT_K_))
                    (set! lit (if (< lit 0.0) 0.0 (if (> lit 1.0) 1.0 lit)))
                    ;; 球外没有地表法向，入射气柱就看切点方向（w = 0）：sunv = max(0, dl)
                    (set! sunv (if (< dl 0.0) 0.0 dl))
                    (set! warm (/ 1.0 (+ 1.0 (* SUN_RED_
                                  (- (/ 1.0 (Math.sqrt (+ (* sunv sunv) HS2))) 1.0)))))
                    (set! sl (* (* (* s3 ATM_AMB1_) lit) (* warm (* warm warm))))
                    (set! sa (* s3 ATM_AMB_))
                    (set! air (* AIR0_ xo))          ; 与球内在 b=1 处衔接的等效空气量
                    (set! mie (* (* (+ MIE_FLAT_ (* MIE_A_ (* air air))) (* lit MIE_PHASE_))
                                warm))
                    (set! ar (+ (+ (* (* sl ATM_R_) (- 2.0 warm)) (* sa ATM_R_)) mie))
                    (set! ag (+ (+ (* (* sl ATM_G_) (+ 0.4 (* 0.6 warm))) (* sa ATM_G_)) mie))
                    (set! ab (+ (+ (* (* sl ATM_B_) warm) (* sa ATM_B_)) mie))
                    (set! rr (+ BG_R_ (/ (* 255.0 ar) (+ ar 1.0))))
                    (set! gg (+ BG_G_ (/ (* 255.0 ag) (+ ag 1.0))))
                    (set! bb (+ BG_B_ (/ (* 255.0 ab) (+ ab 1.0))))})
              ;; ==================== 极光（体发射；三层球壳 = 垂直结构）====================
              ;; 视线（正交投影 ⇒ 方向恒为视轴）与三层发射壳求交：命中点地磁纬决定是否
              ;; 落在椭圆上。外层（红）最宽，先算它做窗口预筛 —— 绝大多数像素在这里就退出。
              (if (< q AUR_R3Q_)
                  {
                    (set! hxy (+ (* xe ME_) (* xn MN_)))       ; 三层共用的切平面投影
                    (set! us3 (Math.sqrt (- AUR_R3Q_ q)))
                    (set! at3 (* (+ hxy (* us3 MU_)) AUR_I3_))
                    ;; 预筛用 |cos|²（南北共轭对称 ⇒ 一个窗口覆盖两极），省 abs 与除法
                    (set! av3 (* at3 at3))
                    (if (and (> av3 AUR_PL_) (< av3 AUR_PH_))
                        {
                    ;; ---- 沿椭圆的折叠与亮暗结（磁经度前两阶谐波；纯乘加）----
                    (set! aa (* (+ (* xe PE_) (+ (* xn PN_) (* us3 PU_))) AUR_I3_))
                    (set! ab2 (* (+ (* xe QE_) (+ (* xn QN_) (* us3 QU_))) AUR_I3_))
                    (set! wv (* AUR_WAVS_ (+ (* 0.55 aa) (+ (* 0.35 ab2)
                                            (* 0.40 (- (* aa aa) (* ab2 ab2)))))))
                    (set! md (+ 1.0 (+ (* 0.45 ab2) (+ (* 0.25 aa)
                                          (* 0.35 (- (* ab2 ab2) (* aa aa)))))))
                    (set! md (if (< md 0.35) 0.35 (if (> md 1.7) 1.7 md)))
                    ;; ---- 夜侧门控 + 磁午夜增亮（用外层壳算**太阳**天顶角；三层差别 <2px）----
                    (set! dn (* (+ (* xe SE_) (+ (* xn SN_) (* us3 SU_))) AUR_I3_))
                    (set! dk (* (+ (- 0.0 dn) AUR_D0_) AUR_DK_))
                    (set! dk (if (< dk 0.0) 0.0 (if (> dk 1.0) 1.0 dk)))
                    (set! nb (- 0.0 dn))
                    (set! nb (if (< nb 0.0) 0.0 (if (> nb 1.0) 1.0 nb)))
                    (set! dk (* dk (* md (+ AUR_NB_ (* (- 1.0 AUR_NB_) nb)))))
                    ;; ---- 层 1（86km，绿，下缘锐）----
                    ;; 注意：南北两个椭圆关于地磁轴共轭 ⇒ 每层都要先取 |cos| 再算带宽坐标
                    ;; （只对北侧取绝对值的话，南半球的极光会整块消失）。
                    (set! g1 0.0)
                    (if (< q AUR_R1Q_)
                        {
                          (set! us (Math.sqrt (- AUR_R1Q_ q)))
                          (set! av1 (* (+ hxy (* us MU_)) AUR_I1_))
                          (set! av1 (if (< av1 0.0) (- 0.0 av1) av1))
                          (set! av1 (* (- (+ av1 wv) AUR_C1_) AUR_V1_))
                          (set! av1 (if (< av1 0.0) (* av1 AUR_ASY_) av1))
                          (set! g1 (- 1.0 (* av1 av1)))
                          (set! g1 (if (< g1 0.0) 0.0 g1))
                          (set! g1 (* g1 g1))
                        }
                        #f)
                    ;; ---- 层 2 / 层 3 只在整质量时算 ----
                    ;;   粗预览的像素块是 4×4，而三层的屏幕间距只有 ~1px：预览里根本分不出来，
                    ;;   却要多付两次 sqrt + 二十来条指令（拖动时的预览是时间敏感路径）。
                    (set! g2 0.0)
                    (set! g3 0.0)
                    (if (== st 1.0)
                        {
                          ;; 层 2（201km，绿青，过渡）
                          (if (< q AUR_R2Q_)
                              {
                                (set! us (Math.sqrt (- AUR_R2Q_ q)))
                                (set! av2 (* (+ hxy (* us MU_)) AUR_I2_))
                                (set! av2 (if (< av2 0.0) (- 0.0 av2) av2))
                                (set! av2 (* (- (+ av2 wv) AUR_C2_) AUR_V2_))
                                (set! g2 (- 1.0 (* av2 av2)))
                                (set! g2 (if (< g2 0.0) 0.0 g2))
                                (set! g2 (* g2 g2))
                              }
                              #f)
                          (set! at3 (if (< at3 0.0) (- 0.0 at3) at3))   ; 南北共轭
                          ;; 层 3（277km，红，弥散上缘）
                          (set! av3 (* (- (+ at3 wv) AUR_C3_) AUR_V3_))
                          (set! g3 (- 1.0 (* av3 av3)))
                          (set! g3 (if (< g3 0.0) 0.0 g3))
                          (set! g3 (* g3 g3))
                        }
                        #f)
                    ;; ---- 加色合成：下绿（G 主导）→ 上红（R 主导）----
                    (set! g1 (* g1 dk))
                    (set! g2 (* g2 dk))
                    (set! g3 (* g3 dk))
                    (set! rr (+ (+ (+ rr (* g1 (* AUR_G1_ 0.34)))
                                      (* g2 (* AUR_G2_ 0.32)))
                                   (* g3 AUR_G3_)))
                    (set! gg (+ (+ (+ gg (* g1 AUR_G1_))
                                      (* g2 (* AUR_G2_ 0.92)))
                                   (* g3 (* AUR_G3_ 0.28))))
                    (set! bb (+ (+ (+ bb (* g1 (* AUR_G1_ 0.50)))
                                      (* g2 (* AUR_G2_ 0.66)))
                                   (* g3 (* AUR_G3_ 0.34))))
                        }
                        #f)
                  }
                  #f)
              (if (== st 1.0)
                  (Gfx.set_pixel x y rr gg bb)
                  (Gfx.fill_rect x y st bh rr gg bb))
              (set! x (+ x st))
            })
          }
          #f)
      (set! y (+ y st))
    })))

;; 整质量：每拍画 STRIP 行
(define rnd_step
  (lambda ()
    ;; 一次拍内按原 STRIP 边界顺序画完全部条带：保留每次 rnd_draw 调用边界（含 csun
    ;; 跨像素状态）、每条的 ui_repair 与 Gfx.refresh，输出帧序列与逐条拍完全一致。
    (define y0 0)
    (define yend 0)
    (while (< rnd_y ROW_Y1) {
      (set! y0 rnd_y)
      (set! yend (+ y0 STRIP))
      (if (> yend ROW_Y1) (set! yend ROW_Y1) #f)
      (rnd_draw y0 yend 1.0)
      (set! rnd_y yend)
      (if (>= rnd_y ROW_Y1) (set! rnd_mode 0) #f)
      (ui_repair y0 yend)
      (Gfx.refresh)
    })))

;; 粗预览：本拍把整帧（粗采样）画完 —— 拖动时每拍一张，够跟手。
;; 视点一变，旧图层就"错位"了：球内那部分由粗预览重画盖掉，球外那部分必须自己擦
;; （环 → 背景色折线，标记 → 包围盒填背景），否则拖一会儿就会留下一堆残环。
(define rnd_preview
  (lambda ()
    (st_erase_ring)
    (st_erase_marker)
    (st_begin)
    (rnd_draw ROW_Y0 ROW_Y1 ST_PREV)
    (st_ring 0 H)
    (st_marker)
    (ui_repair ROW_Y0 ROW_Y1)
    (st_mark_b)                     ; 下一帧要按**这一帧**的标记位置去擦（预览帧之间也在动）
    (set! prev_dirty 1)
    (if (== bar_dirty 1) (repair_bar) #f)
    (Gfx.refresh)))

;; 一帧整质量场景画完后的收尾（诊断行；渲染窗只到第 ROW_Y1-1 行，球外的 HUD 不会被它擦到）
(define rnd_finish
  (lambda ()
    ;; 球内那半已被分条重绘覆盖；球外的旧环/旧标记在这里擦掉，然后把环与标记
    ;; **各画一次**（抗锯齿线不能重复叠加）
    (st_erase_ring)
    (st_erase_marker)
    (st_ring 0 H)
    (st_marker)
    (st_mark_b)
    (set! st_dd sim_d)
    (set! st_ds sim_s)
    (ui_repair ROW_Y0 ROW_Y1)
    (if (== bar_dirty 1) (repair_bar) #f)
    (display "[globe] scene done heap=")
    (display (get_item (System.memstat) 3)) (newline)))

;; ---- HUD -------------------------------------------------------------------

;; 定长小数：把 v 写成 nd（1 或 2）位小数。**不用 (Math.to_fixed)**——32 位宿主上
;; 它的取整会留下 7.67999 这样的尾巴（wasm 实测）；这里用整数运算自己拼。
(define num_fix
  (lambda (v nd)
    (define neg 0)
    (define a 0.0)
    (define iv 0.0)
    (define fr 0.0)
    (define sc 10.0)
    (define pad "")
    (if (== nd 2) (set! sc 100.0) #f)
    (if (< v 0.0) (set! neg 1) #f)
    (set! a (Math.abs v))
    (set! iv (Math.floor a))
    (set! fr (Math.floor (+ (* (- a iv) sc) 0.5)))
    (if (>= fr sc) { (set! fr 0.0) (set! iv (+ iv 1.0)) } #f)
    (if (and (== nd 2) (< fr 10.0)) (set! pad "0") #f)
    (String.concat (if (== neg 1) "-" "")
      (String.concat (String.atom_to_string iv)
        (String.concat "." (String.concat pad (String.atom_to_string fr)))))))

;; 单行文本宽度：用当前中号字号的实测步进宽（不再按 7/12px 估算）
(define text_w
  (lambda (s)
    (Gfx.text_width_px PM s)))

(define pad2
  (lambda (v)
    (if (< v 10.0)
        (String.concat "0" (String.atom_to_string (Math.floor v)))
        (String.atom_to_string (Math.floor v)))))

;; 北京时间 = UTC + 8h：先按小时偏置拆出"北京日/当日秒"，民用历仍走共享星历
;; 的 (Ephem.civil)（跨日、跨月、跨年都由它处理）
(define bj_sync
  (lambda ()
    (set! bj_d sim_d)
    (set! bj_s (+ sim_s 28800.0))
    (while (>= bj_s 86400.0) {
      (set! bj_s (- bj_s 86400.0))
      (set! bj_d (+ bj_d 1))
    })
    (Ephem.civil bj_d)
    (set! bj_y (Ephem.get_civ_y))
    (set! bj_m (Ephem.get_civ_m))
    (set! bj_dd (Ephem.get_civ_d))))

;; "YYYY-MM-DD"
(define bj_date_str
  (lambda ()
    (String.concat (String.atom_to_string bj_y)
      (String.concat "-" (String.concat (pad2 bj_m)
        (String.concat "-" (pad2 bj_dd)))))))

;; "hh:mm:ss"
(define bj_time_str
  (lambda ()
    (define sec0 0.0)
    (define min0 0.0)
    (define hr0 0.0)
    (set! sec0 (mod bj_s 60.0))
    (set! min0 (mod (/ (- bj_s sec0) 60.0) 60.0))
    (set! hr0 (/ (- (- bj_s sec0) (* min0 60.0)) 3600.0))
    (String.concat (pad2 hr0) (String.concat ":" (String.concat (pad2 min0)
      (String.concat ":" (pad2 sec0)))))))

;; 左上角时钟：两行左对齐（日期 / 时刻），两行作为一块在顶栏内垂直居中；
;; 行距 CLK_LS = max(IH, PM)（保证两行墨迹盒都在 1.6×行高的顶栏内）。
(define draw_clock
  (lambda ()
    (if (== hud_dim 1)
        #f
        {
          (bj_sync)
          (bg_out_rect 0 0 (+ (+ CLK_X CLK_W) (u 2)) TOP_H)
          (Gfx.draw_text_px PM (bj_date_str) CLK_X CLK_Y1 HUD_R HUD_G HUD_B)
          (Gfx.draw_text_px PM (bj_time_str) CLK_X CLK_Y2 HUD_R HUD_G HUD_B)
        })))

;; 视角读数（顶栏居中）：**整数度、不带小数点** ——
;;   纬度 0..90°N/S、经度 0..180°E/W、滚转 R±0..180°（均四舍五入到个位）。
;; 旧版是 “38.1N 17.7W R-15°”（0.1° 精度），但顶栏正中只有 ~112px 宽，小数位挤不下；
;; 而且拖动时小数末位每帧都在跳，反而更难读。
(define view_str
  (lambda ()
    (define s "")
    (define ala 0.0)
    (define alo 0.0)
    (define rv 0.0)
    (set! ala (Math.floor (+ (Math.abs view_lat) 0.5)))
    (set! alo view_lon)
    (if (> alo 180.0)
        (set! alo (Math.floor (+ (- 360.0 alo) 0.5)))
        (set! alo (Math.floor (+ alo 0.5))))
    (set! rv view_roll)                              ; 0..360 → -180..180
    (if (> rv 180.0) (set! rv (- rv 360.0)) #f)
    (set! s (String.atom_to_string ala))
    (set! s (String.concat s (if (>= view_lat 0.0) "N " "S ")))
    (set! s (String.concat s (String.atom_to_string alo)))
    (set! s (String.concat s (if (> view_lon 180.0) "W " "E ")))
    (set! s (String.concat s "R"))
    (set! s (String.concat s (if (>= rv 0.0) "+" "-")))
    (set! s (String.concat s (String.atom_to_string
                              (Math.floor (+ (Math.abs rv) 0.5)))))
    (String.concat s "°")))

;; 顶栏正中的视角读数（先擦后画；按墨迹盒在顶栏内垂直居中、按实测宽水平居中）。
(define draw_view
  (lambda ()
    (define s "")
    (define vx 0)
    (if (== hud_dim 1)
        #f
        {
          (set! s (view_str))
          (bg_out_rect (rnd (- (/ W 2.0) (/ VIEW_W 2.0))) 0 VIEW_W TOP_H)
          (set! vx (rnd (- (/ W 2.0) (* (text_w s) 0.5))))
          (Gfx.draw_text_px PM s vx VIEW_TY HUD_R HUD_G HUD_B)
        })))

;; 时间状态徽标（底部信息行右端，琥珀色）：暂停 → "暂停"；有偏置 → ±h:mm；实时 → 空
(define badge_str
  (lambda ()
    (define s "")
    (define mins 0.0)
    (define oh 0.0)
    (define om 0.0)
    (define av 0.0)
    (set! av (Math.abs off_s))
    (if (== paused 1)
        (set! s "暂停")
        (if (> av 0.0)
            {
              (set! mins (Math.floor (/ av 60.0)))
              (set! oh (Math.floor (/ mins 60.0)))
              (set! om (- mins (* oh 60.0)))
              (set! s (String.concat (if (< off_s 0.0) "-" "+")
                       (String.concat (String.atom_to_string oh)
                       (String.concat ":" (pad2 om)))))
            }
            #f))
    s))

;; 底部信息行的擦除：只擦右端时间徽标的固定最大宽度框（按字号现算，只擦渲染窗
;; 之外，不会把球底缘切成黑条；左侧空间站信息卡自己擦自己的矩形）。
(define info_erase
  (lambda ()
    (bg_out_rect INFO_X0 INFO_Y INFO_MAXW INFO_H)))

;; 底部信息行（控制条正上方）：只放右端的时间徽标（按墨迹盒在信息行内垂直居中）。
(define draw_info
  (lambda ()
    (define b "")
    (define tx 0)
    (if (== hud_dim 1)
        #f
        {
          (info_erase)
          (set! b (badge_str))
          (if (> (String.length b) 0)
              {
                (set! tx (- (- W (u 9)) (text_w b)))
                (Gfx.draw_text_px PM b (rnd tx) (vcen INFO_Y INFO_H) 226 186 110)
              }
              #f)
        })))

;; 只擦 HUD 文字所在的小矩形（不碰球/辉光/控制条/退出按钮/空间站图层）
(define clear_hud
  (lambda ()
    (bg_out_rect 0 0 (+ (+ CLK_X CLK_W) (u 2)) TOP_H)
    (bg_out_rect (rnd (- (/ W 2.0) (/ VIEW_W 2.0))) 0 VIEW_W TOP_H)
    (info_erase)
    (st_card_erase)))

;; 分条/粗预览重绘擦到的 HUD 补画。文字带都贴在屏幕边上、横向落在球（含球外辉光）
;; 之外 —— 480x360 与 320x240 上都一次不会命中；只有屏幕小到文字带真的被那个圆
;; 碰到（rect_in_win 判定）时才重画那一块（否则分条推进会把它们擦掉再补不回来）。
;; 只用**幂等**的画法：reset 按钮/退出按钮的圆角与抗锯齿边缘重复画会变深，所以
;; 仅在真被碰到时补一次（与 st_patch 同一策略）。
(define ui_repair
  (lambda (y0 y1)
    (if (and (== hud_dim 0) (rect_in_win 0 0 (+ (+ CLK_X CLK_W) (u 2)) TOP_H))
        (draw_clock)
        #f)
    (if (and (== hud_dim 0) (rect_in_win (rnd (- (/ W 2.0) (/ VIEW_W 2.0))) 0
                                      (rnd (+ (/ W 2.0) (/ VIEW_W 2.0))) TOP_H))
        (draw_view)
        #f)
    (if (and (== hud_dim 0) (rect_in_win (- EXIT_X (u 2)) (- EXIT_Y (u 2))
                                      (+ (+ EXIT_X EXIT_W) (u 2)) (+ (+ EXIT_Y EXIT_H) (u 2))))
        (EX.draw_button_at EXIT_X EXIT_Y)
        #f)
    (if (and (== hud_dim 0) (rect_in_win INFO_X0 (- INFO_Y (u 3)) W (+ (+ INFO_Y INFO_H) (u 2))))
        (draw_info)
        #f)
    (if (rect_in_win (- ST_CARD_X (u 2)) (- ST_CARD_Y (u 4))
                     (+ (+ ST_CARD_X CARD_WMAX) (u 4)) (+ (+ ST_CARD_Y CARD_H) (u 2)))
        (st_card)
        #f)))

;; ---- 输入 ------------------------------------------------------------------

(define toggle_hud
  (lambda ()
    (set! hud_dim (if (== hud_dim 1) 0 1))
    (set! clk_sec -1)
    (if (== hud_dim 1)
        (clear_hud)
        {
          (draw_stars)
          (draw_clock)
          (draw_view)
          (draw_info)
        })
    (st_card)
    (Gfx.refresh)))

;; 触屏：
;;   · 按下落在**普通按钮**上 → 按下沿就执行（[复位] / [有云/无云]）
;;   · 按下落在**滚转键**上 → 不动：松手算点按（±15°），按住 400ms 后每 120ms 连发一档；
;;     **横向滑动**（>3px）= 拨轮：连续滚转（一像素 DIAL_K 度）⇒ 任意旋转角
;;   · 按下落在空白处 → 位移超 3px 就当拖动（每拍取增量、累计后一次性应用），
;;     松手时：整段都没拖动 ⇒ 算点按（切换 HUD），拖过 ⇒ 立刻重画整质量
;;
;;   in_btn：0 = 空白处（拖动改视点），1 = 普通按钮，2 = 滚转键（拨轮）
(define read_touch
  (lambda ()
    (define tx 0.0)
    (define ty 0.0)
    (if (Touch.is_available)
        {
          (if (Touch.is_pressed)
              {
                (set! tx (Touch.x))
                (set! ty (Touch.y))
                (if (== tprev 0)
                    { ; ---- 按下沿 ----
                      (Touch.take_press)
                      (set! last_x tx)
                      (set! last_y ty)
                      (set! acc_x 0.0)
                      (set! acc_y 0.0)
                      (set! drag_moved 0)
                      (set! rep_done 0)
                      (set! press_ms (System.timestamp))
                      (set! bi (btn_hit tx ty))
                      (set! in_btn 0)
                      (if (>= bi 0)
                          (if (and (>= bi 0) (< bi 2))
                              { ; 滚转键：先不动作 —— 松手才算点按，滑动则转成拨轮
                                (set! in_btn 2)
                                (set! dial0 view_roll)
                              }
                              { (set! in_btn 1)
                                (btn_do bi) })
                          #f)
                    }
                    { ; ---- 按住 ----
                      (set! acc_x (+ acc_x (- tx last_x)))
                      (set! acc_y (+ acc_y (- ty last_y)))
                      (set! last_x tx)
                      (set! last_y ty)
                      (if (== in_btn 2)
                          { ; 滚转键：横向滑动 = 拨轮（连续滚转）；不动则长按连发 ±15°
                            (if (== drag_moved 0)
                                (if (> (Math.abs acc_x) DRAG_TH)
                                    (set! drag_moved 1)
                                    #f)
                                #f)
                            (if (== drag_moved 1)
                                { ; 拨轮：右滑 = 画面顺时针转（滚转角减小）
                                  (set! dragging 1)
                                  (cam_roll_set (- dial0 (* DIAL_K acc_x)))
                                  (set! dial0 view_roll)
                                  (set! acc_x 0.0)
                                  (set! acc_y 0.0)
                                }
                                { ; 长按连发：按时钟算而不按拍数（wasm 上一拍 30~50ms）
                                  (set! hold_ms (- (System.timestamp) press_ms))
                                  (if (and (>= hold_ms REPEAT_DELAY)
                                           (>= hold_ms (+ REPEAT_DELAY (* rep_done REPEAT_GAP))))
                                      {
                                        (set! rep_done (+ rep_done 1))
                                        (btn_do bi)
                                      }
                                      #f)
                                })
                          }
                          (if (== in_btn 0)
                              { ; 空白处：超过阈值就成拖动（把已累计的位移一次性补上，不丢头）
                                (if (== drag_moved 0)
                                    (if (> (+ (Math.abs acc_x) (Math.abs acc_y)) DRAG_TH)
                                        (set! drag_moved 1)
                                        #f)
                                    #f)
                                (if (== drag_moved 1)
                                    {
                                      (set! dragging 1)
                                      (cam_move acc_x acc_y)
                                      (set! acc_x 0.0)
                                      (set! acc_y 0.0)
                                    }
                                    #f)
                              }
                              #f))
                    })
                (set! tprev 1)
              }
              { ; ---- 未按下 ----
                (if (== tprev 1)
                    { ; 松开沿
                      (Touch.take_release)
                      (set! dragging 0)
                      ;; 松手时把还没应用的那点位移补上（一拍的亚像素残量不丢）
                      (if (== in_btn 2)
                          { ; 滚转键：没滑动也没连发过 ⇒ 算一次点按（±15°）
                            (if (and (== drag_moved 1) (not (== acc_x 0.0)))
                                (cam_roll_set (- dial0 (* DIAL_K acc_x)))
                                #f)
                            (if (and (== drag_moved 0) (== rep_done 0))
                                (btn_do bi)
                                #f)
                            (set! cam_settle 1)
                          }
                          (if (== drag_moved 1)
                              { (if (or (not (== acc_x 0.0)) (not (== acc_y 0.0)))
                                    (cam_move acc_x acc_y)
                                    #f)
                                (set! acc_x 0.0)
                                (set! acc_y 0.0)
                                (set! cam_settle 1) }   ; 拖完立刻回到整质量重绘
                              (if (== in_btn 0) (toggle_hud) #f)))
                    }
                    #f)
                (set! tprev 0)
              })
        }
        #f)))

;; 键盘：←/→ 步进 2 分钟，↑ 实时，↓ 暂停/运行，空格/回车 HUD 开关，c 云层；
;;   a/d 经度、w/s 纬度、`,`/`.` 滚转、r 复位视点（按钮没有的项都在这里）
(define read_key
  (lambda ()
    (if (Key.is_available)
        {
          (set! keyv (Key.take_press))
          (while (> keyv 0)
            {
              ;; 时间机器（按钮已去掉，只剩键位）
              (if (== keyv 3) (time_step -120) #f)
              (if (== keyv 4) (time_step 120) #f)
              (if (== keyv 1) (time_live) #f)
              (if (== keyv 2) (time_toggle_pause) #f)
              ;; 云层 / 视角
              (if (or (== keyv 99) (== keyv 67)) (clouds_toggle) #f)
              (if (or (== keyv 105) (== keyv 73)) (st_toggle) #f)   ; i = 空间站图层
              (if (or (== keyv 97) (== keyv 65)) (cam_nudge 0.0 (- 0.0 CAM_KEY)) #f)
              (if (or (== keyv 100) (== keyv 68)) (cam_nudge 0.0 CAM_KEY) #f)
              (if (or (== keyv 119) (== keyv 87)) (cam_nudge CAM_KEY 0.0) #f)
              (if (or (== keyv 115) (== keyv 83)) (cam_nudge (- 0.0 CAM_KEY) 0.0) #f)
              (if (or (== keyv 44) (== keyv 60)) (cam_roll (- 0.0 CAM_ROLL)) #f)
              (if (or (== keyv 46) (== keyv 62)) (cam_roll CAM_ROLL) #f)
              (if (or (== keyv 114) (== keyv 82)) (cam_reset) #f)
              (if (or (== keyv 32) (== keyv 13)) (toggle_hud) #f)
              (set! keyv (Key.take_press))
            })
        }
        #f)))

;; ---- 背景（一条极淡的深蓝渐变，40 条横带） --------------------------------

(define draw_bg
  (lambda ()
    (define i 0)
    (define y 0)
    (define h 0)
    ;; 横带高 = 6×SY 取整（bg_fill 用同一条带划分），带数恒为约 40 条；
    ;; 末带可能不足 BG_BAND。
    (while (< y H) {
      (set! h BG_BAND)
      (if (> (+ y BG_BAND) H) (set! h (- H y)) #f)
      (Gfx.fill_rect 0 y W h
                     (+ BG_R (* i 0.02)) (+ BG_G (* i 0.035)) (+ BG_B (* i 0.09)))
      (set! i (+ i 1))
      (set! y (+ y BG_BAND))
    })))

;; 同一套渐变重填一小块（供“只擦一小片”的场景更新用：空间站图层的行列重绘、
;; 左下角信息卡的擦除）——颜色公式与 draw_bg 逐字一致，否则会留下色差方块。
(define bg_fill
  (lambda (x y w h)
    (define yy y)
    (define ye (+ y h))
    (define i 0)
    (define y2 0.0)
    (while (< yy ye) {
      (set! i (Math.floor (/ yy (+ 0.0 BG_BAND))))
      (set! y2 (* (+ i 1) (+ 0.0 BG_BAND)))
      (if (> y2 ye) (set! y2 ye) #f)
      (Gfx.fill_rect x yy w (- y2 yy)
                     (+ BG_R (* i 0.02)) (+ BG_G (* i 0.035)) (+ BG_B (* i 0.09)))
      (set! yy y2)
    })))

;; ---- 每拍 ------------------------------------------------------------------

(define redraw_all
  (lambda ()
    (draw_bg)
    (draw_stars)
    (EX.draw_button_at EXIT_X EXIT_Y)
    (draw_btns)
    (set! bar_dirty 0)
    ;; 先补 HUD（球体由随后的分条绘制补），退出确认框关掉后立刻恢复原样
    (draw_clock)
    (draw_view)
    (draw_info)
    (st_card)
    (set! clk_sec -1)
    (set! prev_dirty 0)
    (set! rnd_y ROW_Y0)
    (set! rnd_mode 1)
    (st_begin)
    (st_mark_b)
    (Gfx.refresh)))

(define on_tick
  (lambda ()
    (EX.check)                          ; 硬 A/ESC / 右上角「退出」
    (read_touch)
    (read_key)
    (if (== paused 0) (time_sync) #f)    ; 运行态：模拟时刻 = 实时 + 偏置
    ;; 时钟：每秒一次（暂停时 sim_s 不动，自然不重画）
    (if (== sim_s clk_sec)
        #f
        {
          (set! clk_sec sim_s)
          (draw_clock)
          (st_card)                     ; 空间站推算值跟着每秒刷新
        })
    ;; ---- 时间机器/云层状态变了（键盘触发）：补画控制条高亮与信息行 ----
    (if (== ui_dirty 1)
        {
          (set! ui_dirty 0)
          (set! clk_sec -1)
          (draw_btns)
          (draw_view)
          (draw_info)
          (time_log)
        }
        #f)
    ;; ---- 视角变了：先出粗预览（拖动时每拍一张），跟手不卡 ----
    (if (== cam_dirty 1)
        {
          (set! cam_dirty 0)
          (rnd_preview)
          (draw_view)
          (draw_info)
        }
        #f)
    ;; ---- 相机稳定倒计时：拖动/按键停手 CAM_SETTLE 拍后回到整质量分条重绘 ----
    (if (and (== dragging 0) (== rnd_mode 0) (> cam_settle 0))
        {
          (set! cam_settle (- cam_settle 1))
          (if (== cam_settle 0) (rnd_start) #f)
        }
        #f)
    ;; ---- 整质量分条推进 ----
    (if (== rnd_mode 1)
        {
          (rnd_step)
          (if (== rnd_mode 0)
              (rnd_finish)
              #f)
        }
        #f)
    ;; ---- 空间站图层：每 ST_UPD_TK 拍把标记推到新位置（0.09 px/s，不必每拍）----
    ;;   只重画标记占用的一小片行；正在分条重绘/拖动时跳过（那时整帧在重画）。
    (if (and (and (== st_on 1) (== rnd_mode 0)) (and (== dragging 0) (== cam_settle 0)))
        {
          (set! st_tk (+ st_tk 1))
          (if (>= st_tk ST_UPD_TK)
              {
                (set! st_tk 0)
                (st_patch)
              }
              #f)
        }
        (set! st_tk 0))
    ;; ---- 场景调度（时间变化 / 云层开关）：只在空闲时重算 ----
    (if (and (and (== rnd_mode 0) (== dragging 0)) (== cam_settle 0))
        {
          (set! dt_s (- sim_s scen_sod))
          (if (< dt_s 0.0) (set! dt_s (+ dt_s 86400.0)) #f)
          (if (or (>= dt_s SCENE_S) (== scene_dirty 1))
              (rnd_start)
              #f)
        }
        #f)
    (Gfx.refresh)))

;; ---- 启动 ------------------------------------------------------------------

(define relayout
  (lambda ()
    {
      (layout_init)
      (view_norm)
      (draw_bg)
      (draw_stars)
      (EX.draw_button_at EXIT_X EXIT_Y)
      (draw_btns)
      (set! bar_dirty 0)
      (rnd_start)
      (draw_clock)
      (draw_view)
      (draw_info)
      (st_card)
      (Gfx.refresh)
    }))

(if (String.equals (App.platform) "wasm-gui")
    (App.set_timeslice 1250000)
    #f)
(EX.install_with redraw_all)
(layout_init)
(mkc_stars)
(mkc_orb)                   ; 空间站图层缓存槽（一次性 push）
(EX.on_resume relayout)
(view_norm)                 ; 初始视角：0°N 120°E、正北朝上（与定点俯视版逐位一致）
(time_live)                 ; 初始：显示实时
(draw_bg)
(draw_stars)
(EX.draw_button_at EXIT_X EXIT_Y)   ; 右上角「退出」
(draw_btns)
(set! bar_dirty 0)
(rnd_start)                 ; 第一帧场景（分条渐进，由定时器逐拍推进）
(draw_clock)
(draw_view)                 ; 顶栏正中的视角读数（整数度）
(draw_info)
(st_card)                   ; 左下角空间站推算值
(st_log)                    ; 诊断行：星下点/高度/速度/屏幕坐标/TLE 年龄
(Gfx.refresh)
(set! _timer (System.set_interval TICK_MS on_tick))
(display "[globe] sun=(")
(display (Math.to_fixed SE 3)) (display ",")
(display (Math.to_fixed SN 3)) (display ",")
(display (Math.to_fixed SU 3))
(display ") dec=") (display (Math.to_fixed DEC_DEG 2))
(display " tex=") (display (String.length TXR))
(display " mem=") (display (get_item (System.memstat) 2))
(display "/") (display (get_item (System.memstat) 3))
(newline)
