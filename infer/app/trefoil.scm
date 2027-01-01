;@id=trefoil
;@title=三叶结
;@version=2027-01-01
;; ============================================================================
;; 三叶结（Trefoil）—— 灵机应用程序
;;
;; 一个可以**用手指拖动旋转视角**的 3D 三叶结。纯 Scheme 实现，没有任何 3D
;; 硬件/本地光栅库依赖：几何、旋转、透视投影、照明、深度排序与三角形填充全部
;; 在解释器里完成，只调用通用的 (native Gfx) 绘图原语。
;;
;; 几何与渲染：
;;   · 三叶结中心线取标准参数方程（周期 2π，闭合无接缝）：
;;       x = sin t + 2 sin 2t
;;       y = cos t − 2 cos 2t
;;       z = −sin 3t
;;     用解析的一阶/二阶导数构造 Frenet 标架 (T, N, B)，沿曲线扫出圆管网格：
;;     NSEG=64 段 × NSIDE=16 边形截面，双重三角形（共 2048 个面）。
;;   · 每帧按当前 (yaw, pitch) 组装旋转矩阵，透视投影到屏幕；背面剔除 +
;;     画家算法（按面平均视深分桶，由远及近用 Gfx.draw_triangle 填充）。
;;   · 兰伯特漫反射 + 高光（半角向量 16 次幂）+ 随曲线参数平滑变化的双色/三色
;;     渐变材质；远处略暗，近处略亮，交叉处的遮挡由画家算法决定。
;;   · 深蓝渐变背景 + 柔和中心辉光。
;;   · 左下角：一枚随视角同步旋转的小三维 xyz 坐标轴（X 红 / Y 绿 / Z 蓝），
;;     直观显示当前物体姿态。
;;
;; 交互（单点触屏）：
;;   · 按住并拖动：水平拖动改变 yaw（绕竖轴转），竖直拖动改变 pitch（俯仰，
;;     限制在 ±83° 内防翻转），松手后保持当前视角。
;;   · 点按（位移不超过 3px）：视角复位到初始的 3/4 视角。
;;   · 右上角「退出」与硬 A/ESC 走 app/lib/exit.scm 的统一退出确认流程。
;;   · 只在视角变化 / 重排 / 退出确认框关闭后重绘，静止时几乎零渲染开销。
;;   · WASM 目标启动时把单帧时间片拉满（(App.set_timeslice 1250000)），避免一帧
;;     2048 个三角形被解释器时间片抢占拆到多帧，拖动时保持跟手。
;;
;; 任意分辨率 / 任意字号（Nano-WASM-GUI 五档 320×240…960×720 均可用）：
;;   · 以 320×240 + 中号 12px 为设计基准，由现测画布尺寸与宿主语义中号字号现算
;;     顶/底栏高度、三维绘图区、投影中心、结体缩放与拖拽灵敏度；
;;   · 顶栏：左侧标题；右上角「退出」按钮经 (EX.set_bar_h BAR_H) 在栏内居中；
;;     底栏：操作提示（按实际字宽裁剪）。文字一律 (Gfx.draw_text_px PM) 显式字号；
;;   · 极端字号下 layout_init 逐 px 收小有效 PM（下限 8），保证两栏放得下。
;;
;; 诊断行（每次 layout 一条）：[trefoil] layout screen=WxH sx= sy= sc= ks= k=
;;   pmw= pm= lh= ih= bar= top= bot= boty= ex=x,y,w,h geo=cx,cy,scale,dk
;;   giz=ax,ay,rad,px
;; 视角行（拖动松手/点按复位时一条）：[trefoil] view yaw=<弧度> pitch=<弧度>
;;
;; 书写约定（灵机解释器的坑，详见 manual.md 与 app/turtle.scm 头部）：
;;   算术/比较一律二元；无 let/list/map/apply；cond 子句只容一个表达式（这里全用
;;   平铺 if）；内部 define 只放 lambda 体顶部；`/` 与 `mod` 恒返回浮点；
;;   `(cons 0 '())` 的哑元素要 pop 掉再作为空缓冲使用。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native App)
(native Diag)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC / 右上角按钮 → 全局退出确认

;; ---- 设计基准 / 版面（320×240 + 中号 12px；layout_init 现测）-----------------
(define DW 320.0)
(define DH 240.0)
(define SW 320)                    ; 画布宽
(define SH 240)                    ; 画布高
(define SX 1.0)                    ; SW / 320
(define SY 1.0)                    ; SH / 240
(define SC 1.0)                    ; min(SX, SY)
(define KS 1.0)                    ; PM / 12
(define K 1.0)                     ; min(max(SC, KS), SY)
(define PMW 12)                    ; 宿主语义中号字号（诊断）
(define PM 12)                     ; 有效中号字号（极端字号下逐 px 收小）
(define LH 15)                     ; 中号行高
(define IH 11)                     ; 中号墨高（「中」基线上高 + 下深）
(define BAR_H 26)                  ; 顶/底栏高 = max(round(1.6·LH), IH+2u(2), EX.btn_h)
(define TOP_H 26)                  ; 顶栏高
(define BOT_H 26)                  ; 底栏高
(define BOT_Y 214)                 ; 底栏上沿（贴屏底）
(define HUD_TY 7)                  ; 顶栏文字墨迹顶
(define HINT_TY 220)               ; 底栏文字墨迹顶
(define TITLE_X 8)                 ; 标题左缘
(define HINT_X 8)                  ; 提示左缘
(define TITLE_W 40)                ; 标题实测宽（诊断）
(define HINT_W 120)                ; 提示当前裁剪后宽（诊断）
(define HINT_S "拖动旋转视角 · 点按复位")
(define HINT_S_SHOWN "拖动旋转视角 · 点按复位")
(define CX 160.0)                  ; 三维绘图区中心
(define CY 120.0)
(define SCALE 24.0)                ; 世界单位 → 像素
(define DK 0.011)                  ; 拖拽灵敏度（弧度/像素）
(define GAX 27.0)                  ; 左下角 xyz 坐标系原点
(define GAY 179.0)
(define GRAD 17.0)                 ; 坐标轴长度（像素）
(define GP 9)                      ; 坐标轴字母字号（像素）
(define GW 1.6)                    ; 坐标轴线宽（像素）

;; ---- 三维几何常量 -----------------------------------------------------------
;; 中心线参数方程（标准三叶结）：x=sin t+2sin 2t, y=cos t−2cos 2t, z=−sin 3t
;; 最大半径 3.0（t 使 x/y 同相位时），加上管半径 0.34 后按 7.1 世界单位直径适配
;; 绘图区短边；透视相机距离 D=10（弱透视，转动到任意方向都不会被放大裁切）。
(define PI2 6.283185307179586)
(define PHI_B 2.0943951023931953)  ; 2π/3
(define PHI_C 4.1887902047863905)  ; 4π/3
(define NSEG 64)                   ; 沿曲线段数
(define NSIDE 16)                  ; 管截面边数
(define NV (* NSEG NSIDE))         ; 顶点数
(define NF (* (* NSEG NSIDE) 2))   ; 三角形数
(define TUBE_R 0.34)               ; 管半径（世界单位）
(define CAM_D 10.0)                ; 透视相机距离
(define LIGHT_X -0.42)             ; 视空间光照方向（归一化：左上前）
(define LIGHT_Y 0.58)
(define LIGHT_Z 0.70)
(define HX -0.229)                 ; 半角向量 normalize(L + (0,0,1))
(define HY 0.316)
(define HZ 0.920)
(define NB 32)                     ; 深度分桶数
(define Z_FAR -3.6)                ; 深度映射范围（世界 z ∈ [-3.6, 3.6]）
(define Z_SPAN 7.2)

;; 初始视角（3/4 侧视：能同时看清三个环瓣与 z 向起伏）
(define YAW0 0.62)
(define PITCH0 0.42)
(define PITCH_MAX 1.45)
(define yaw YAW0)
(define pitch PITCH0)

;; ---- 旋转矩阵（R = Rx(pitch)·Ry(yaw)） --------------------------------------
(define m00 1.0) (define m01 0.0) (define m02 0.0)
(define m10 0.0) (define m11 1.0) (define m12 0.0)
(define m20 0.0) (define m21 0.0) (define m22 1.0)

;; ---- 网格缓冲（模块级预建列表；之后只读/覆写，不逐帧分配）------------------
(define VGX (cons 0 '()))          ; 顶点对象坐标 x,y,z 平铺
(define VGY (cons 0 '()))
(define VGZ (cons 0 '()))
(define VNX (cons 0 '()))          ; 顶点法线（径向单位向量）x,y,z 平铺
(define VNY (cons 0 '()))
(define VNZ (cons 0 '()))
(define FIA (cons 0 '()))          ; 每面三个顶点索引
(define FIB (cons 0 '()))
(define FIC (cons 0 '()))
(define FNR (cons 0 '()))          ; 每面对象空间法线（单位向量）
(define FNG (cons 0 '()))
(define FNB (cons 0 '()))
(define FCR (cons 0 '()))          ; 每面材质基色（0..255）
(define FCG (cons 0 '()))
(define FCB (cons 0 '()))

;; 每帧缓冲：投影结果（sx,sy,vz 平铺）、面桶号、桶计数/指针、绘制顺序
(define SBUF (cons 0 '()))
(define FBK (cons 0 '()))
(define BCNT (cons 0 '()))
(define BPOS (cons 0 '()))
(define ORDER (cons 0 '()))

(define buf_clear
  (lambda (b) (while (> (length b) 0) { (pop b) })))

(define init_lists
  (lambda ()
    {
      (pop VGX) (pop VGY) (pop VGZ)
      (pop VNX) (pop VNY) (pop VNZ)
      (pop FIA) (pop FIB) (pop FIC)
      (pop FNR) (pop FNG) (pop FNB)
      (pop FCR) (pop FCG) (pop FCB)
      (pop SBUF) (pop FBK) (pop BCNT) (pop BPOS) (pop ORDER)
    }))

;; ---- 版面小工具（无 min/max/let；算术恒二元）-------------------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampg (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))
(define tw (lambda (s) (Gfx.text_width_px PM s)))
(define line_h_of
  (lambda (px fb)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (rnd (get_item fi 2))) fb)))
(define ink_h_of
  (lambda (px fb)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
    (if (list? gm) (max2 1 (rnd (+ (get_item gm 1) (get_item gm 2)))) fb)))
(define vcen
  (lambda (y h)
    (+ y (max2 0 (Math.floor (/ (- h IH) 2.0))))))
(define clip_px
  (lambda (s maxw)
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
        })))

;; ---- 版面现算 ---------------------------------------------------------------
(define layout_calc
  (lambda ()
    (define ok 1)
    (define avail 0)
    (define exl 0)
    {
      (set! KS (/ (+ PM 0.0) 12.0))
      (set! K (min2 (max2 SC KS) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (set! LH (line_h_of PM 15))
      (set! IH (ink_h_of PM 11))

      ;; 顶栏 / 底栏：高 = round(1.6×中号行高)，下限容下墨高与「退出」按钮
      (set! BAR_H (max2 (rnd (* 1.6 LH))
                        (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h))))
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- SH BOT_H))
      (if (< BOT_Y (+ TOP_H 8)) (set! BOT_Y (+ TOP_H 8)) #f)

      ;; 栏内文字墨迹顶（按墨迹盒垂直居中）
      (set! HUD_TY (vcen 0 TOP_H))
      (set! HINT_TY (+ BOT_Y (vcen 0 BOT_H)))
      (set! TITLE_X (u 8))
      (set! HINT_X (u 8))

      ;; 三维绘图区：顶栏下沿到底栏上沿，留 u(4) 安全边距
      (set! CX (* SW 0.5))
      (set! CY (/ (+ (+ TOP_H BOT_Y) 0.0) 2.0))
      (set! avail (- (min2 SW (- BOT_Y TOP_H)) (* 2 (u 4))))
      (if (< avail 8) (set! avail 8) #f)
      (set! SCALE (/ (+ avail 0.0) 7.1))
      ;; 拖拽灵敏度：同样的手指比例位移在各分辨率下转同样的角度
      (set! DK (/ (* 0.011 240.0) (+ SH 0.0)))

      ;; 左下角 xyz 坐标系：放在绘图区左下角，四周留白避免压到底栏/左缘
      (set! GRAD (max2 10.0 (u 17)))
      (set! GAX (+ (u 10) GRAD))
      (set! GAY (- BOT_Y (+ (u 18) GRAD)))
      (if (< GAY (+ TOP_H (+ GRAD (u 4)))) (set! GAY (+ TOP_H (+ GRAD (u 4)))) #f)
      (set! GP (clampg (rnd (* PM 0.75)) 8 20))
      (set! GW (max2 1.5 (* 1.6 K)))

      ;; 文字宽度 / 可裁剪空间
      (set! TITLE_W (max2 1 (rnd (tw "三叶结"))))
      (set! exl (rnd (EX.bx)))
      (set! avail (max2 1 (- SW (* 2 HINT_X))))
      (if (> (tw HINT_S) avail) (set! ok 0) #f)
      (set! HINT_S_SHOWN (clip_px HINT_S avail))
      (set! HINT_W (max2 1 (rnd (tw HINT_S_SHOWN))))

      ;; 放得下吗？（放不下由 layout_init 逐 px 收小 PM）
      (if (> (+ TITLE_X TITLE_W) (- exl (u 4))) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) SW) (set! ok 0) #f)
      (if (> BAR_H SH) (set! ok 0) #f)
      (if (> (* 2 BAR_H) SH) (set! ok 0) #f)
      ok
    }))

(define diag_layout
  (lambda ()
    {
      (display "[trefoil] layout screen=") (display SW) (display "x") (display SH)
      (display " sx=") (display (Math.to_fixed SX 3))
      (display " sy=") (display (Math.to_fixed SY 3))
      (display " sc=") (display (Math.to_fixed SC 3))
      (display " ks=") (display (Math.to_fixed KS 3))
      (display " k=") (display (Math.to_fixed K 3))
      (display " pmw=") (display PMW) (display " pm=") (display PM)
      (display " lh=") (display LH) (display " ih=") (display IH)
      (display " bar=") (display BAR_H)
      (display " top=") (display TOP_H) (display " bot=") (display BOT_H)
      (display " boty=") (display BOT_Y)
      (display " ex=") (display (rnd (EX.bx))) (display ",")
      (display (rnd EX.btn_y)) (display ",")
      (display (rnd EX.btn_w)) (display ",") (display (rnd EX.btn_h))
      (display " geo=") (display (Math.to_fixed CX 2)) (display ",")
      (display (Math.to_fixed CY 2)) (display ",")
      (display (Math.to_fixed SCALE 3)) (display ",")
      (display (Math.to_fixed DK 5))
      (display " giz=") (display (rnd GAX)) (display ",")
      (display (rnd GAY)) (display ",")
      (display (rnd GRAD)) (display ",")
      (display GP)
      (newline)
      #t
    }))

(define layout_init
  (lambda ()
    (define done 0)
    {
      (set! SW (max2 1 (rnd (Gfx.width))))
      (set! SH (max2 1 (rnd (Gfx.height))))
      (set! SX (/ (+ SW 0.0) DW))
      (set! SY (/ (+ SH 0.0) DH))
      (set! SC (max2 0.01 (min2 SX SY)))
      (set! PMW (clampg (rnd (Gfx.font_role_px 1)) 8 48))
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
      (diag_layout)
      #t
    }))

;; ---- 网格生成：沿三叶结扫出圆管 ---------------------------------------------
;; 生成 NSIDE 个截面的单位圆 (cos v, sin v)，按两条正交法线 N/B 组合成径向。
(define build_mesh
  (lambda ()
    (define ca (cons 0 '()))
    (define sb (cons 0 '()))
    (define j 0)
    (define i 0)
    (define t 0.0)
    (define ct 0.0) (define st 0.0) (define c2t 0.0) (define s2t 0.0)
    (define c3t 0.0) (define s3t 0.0)
    (define px 0.0) (define py 0.0) (define pz 0.0)
    (define dx 0.0) (define dy 0.0) (define dz 0.0)
    (define ddx 0.0) (define ddy 0.0) (define ddz 0.0)
    (define tl 0.0) (define tx 0.0) (define ty 0.0) (define tz 0.0)
    (define bx 0.0) (define by 0.0) (define bz 0.0) (define bl 0.0)
    (define nx 0.0) (define ny 0.0) (define nz 0.0)
    (define cv 0.0) (define sv 0.0)
    (define rx 0.0) (define ry 0.0) (define rz 0.0)
    (define i2 0) (define j2 0)
    (define a 0) (define b 0) (define c 0) (define d 0)
    (define fnx 0.0) (define fny 0.0) (define fnz 0.0) (define fl 0.0)
    (define wA 0.0) (define wB 0.0) (define wC 0.0)
    (define br 0.0) (define bg 0.0) (define bb 0.0)
    (define tm 0.0)
    {
      (pop ca) (pop sb)
      (buf_clear VGX) (buf_clear VGY) (buf_clear VGZ)
      (buf_clear VNX) (buf_clear VNY) (buf_clear VNZ)
      (buf_clear FIA) (buf_clear FIB) (buf_clear FIC)
      (buf_clear FNR) (buf_clear FNG) (buf_clear FNB)
      (buf_clear FCR) (buf_clear FCG) (buf_clear FCB)

      ;; 截面单位圆上的点
      (set! j 0)
      (while (< j NSIDE)
        {
          (set! t (* PI2 (/ (+ j 0.0) (+ NSIDE 0.0))))
          (push ca (Math.cos t))
          (push sb (Math.sin t))
          (set! j (+ j 1))
        })

      ;; 顶点 + 顶点法线（径向）
      (set! i 0)
      (while (< i NSEG)
        {
          (set! t (* PI2 (/ (+ i 0.0) (+ NSEG 0.0))))
          (set! ct (Math.cos t)) (set! st (Math.sin t))
          (set! c2t (Math.cos (* 2.0 t))) (set! s2t (Math.sin (* 2.0 t)))
          (set! c3t (Math.cos (* 3.0 t))) (set! s3t (Math.sin (* 3.0 t)))

          ;; 中心线 p(t)
          (set! px (+ st (* 2.0 s2t)))
          (set! py (- ct (* 2.0 c2t)))
          (set! pz (- 0.0 s3t))
          ;; 一阶导 p'(t)
          (set! dx (+ ct (* 4.0 c2t)))
          (set! dy (+ (- 0.0 st) (* 4.0 s2t)))
          (set! dz (- 0.0 (* 3.0 c3t)))
          ;; 二阶导 p''(t)
          (set! ddx (+ (- 0.0 st) (- 0.0 (* 8.0 s2t))))
          (set! ddy (+ (- 0.0 ct) (* 8.0 c2t)))
          (set! ddz (* 9.0 s3t))

          ;; T = p'/|p'|
          (set! tl (Math.sqrt (+ (* dx dx) (+ (* dy dy) (* dz dz)))))
          (set! tx (/ dx tl)) (set! ty (/ dy tl)) (set! tz (/ dz tl))
          ;; B = normalize(T × p'')
          (set! bx (- (* ty ddz) (* tz ddy)))
          (set! by (- (* tz ddx) (* tx ddz)))
          (set! bz (- (* tx ddy) (* ty ddx)))
          (set! bl (Math.sqrt (+ (* bx bx) (+ (* by by) (* bz bz)))))
          (set! bx (/ bx bl)) (set! by (/ by bl)) (set! bz (/ bz bl))
          ;; N = B × T（与 B、T 构成右手正交标架）
          (set! nx (- (* by tz) (* bz ty)))
          (set! ny (- (* bz tx) (* bx tz)))
          (set! nz (- (* bx ty) (* by tx)))

          (set! j 0)
          (while (< j NSIDE)
            {
              (set! cv (get_item ca j))
              (set! sv (get_item sb j))
              (set! rx (+ (* cv nx) (* sv bx)))
              (set! ry (+ (* cv ny) (* sv by)))
              (set! rz (+ (* cv nz) (* sv bz)))
              (push VGX (+ px (* TUBE_R rx)))
              (push VGY (+ py (* TUBE_R ry)))
              (push VGZ (+ pz (* TUBE_R rz)))
              (push VNX rx) (push VNY ry) (push VNZ rz)
              (set! j (+ j 1))
            })
          (set! i (+ i 1))
        })

      ;; 面：每个四边形拆成两个三角形；法线取三顶点径向法线的归一化平均。
      ;; 材质颜色按曲线参数的周期余弦加权三色渐变（闭合无缝）。
      (set! i 0)
      (while (< i NSEG)
        {
          (set! i2 (+ i 1))
          (if (== i2 NSEG) (set! i2 0) #f)
          (set! tm (* PI2 (/ (+ i 0.5) (+ NSEG 0.0))))
          (set! wA (+ 0.5 (* 0.5 (Math.cos tm))))
          (set! wB (+ 0.5 (* 0.5 (Math.cos (+ tm PHI_B)))))
          (set! wC (+ 0.5 (* 0.5 (Math.cos (+ tm PHI_C)))))
          ;; 三色：青蓝 / 靛紫 / 玫红；权重和为 1.5，除以 1.5 保持亮度
          (set! br (/ (+ (+ (* 64.0 wA) (* 132.0 wB)) (* 255.0 wC)) 1.5))
          (set! bg (/ (+ (+ (* 218.0 wA) (* 112.0 wB)) (* 100.0 wC)) 1.5))
          (set! bb (/ (+ (+ (* 255.0 wA) (* 255.0 wB)) (* 160.0 wC)) 1.5))

          (set! j 0)
          (while (< j NSIDE)
            {
              (set! j2 (+ j 1))
              (if (== j2 NSIDE) (set! j2 0) #f)
              (set! a (+ (* i NSIDE) j))
              (set! b (+ (* i2 NSIDE) j))
              (set! c (+ (* i2 NSIDE) j2))
              (set! d (+ (* i NSIDE) j2))

              ;; 三角形 (a,b,c)
              (push FIA a) (push FIB b) (push FIC c)
              (set! fnx (+ (get_item VNX a)
                           (+ (get_item VNX b)
                              (get_item VNX c))))
              (set! fny (+ (get_item VNY a)
                           (+ (get_item VNY b)
                              (get_item VNY c))))
              (set! fnz (+ (get_item VNZ a)
                           (+ (get_item VNZ b)
                              (get_item VNZ c))))
              (set! fl (Math.sqrt (+ (* fnx fnx) (+ (* fny fny) (* fnz fnz)))))
              (if (< fl 1e-9) (set! fl 1.0) #f)
              (push FNR (/ fnx fl)) (push FNG (/ fny fl)) (push FNB (/ fnz fl))
              (push FCR br) (push FCG bg) (push FCB bb)

              ;; 三角形 (a,c,d)
              (push FIA a) (push FIB c) (push FIC d)
              (set! fnx (+ (get_item VNX a)
                           (+ (get_item VNX c)
                              (get_item VNX d))))
              (set! fny (+ (get_item VNY a)
                           (+ (get_item VNY c)
                              (get_item VNY d))))
              (set! fnz (+ (get_item VNZ a)
                           (+ (get_item VNZ c)
                              (get_item VNZ d))))
              (set! fl (Math.sqrt (+ (* fnx fnx) (+ (* fny fny) (* fnz fnz)))))
              (if (< fl 1e-9) (set! fl 1.0) #f)
              (push FNR (/ fnx fl)) (push FNG (/ fny fl)) (push FNB (/ fnz fl))
              (push FCR br) (push FCG bg) (push FCB bb)

              (set! j (+ j 1))
            })
          (set! i (+ i 1))
        })
      #t
    }))

;; 每帧缓冲按固定长度初始化（之前为 0 长度）
(define init_frame_buffers
  (lambda ()
    (define i 0)
    {
      (buf_clear SBUF) (buf_clear FBK)
      (buf_clear BCNT) (buf_clear BPOS) (buf_clear ORDER)
      (set! i 0)
      (while (< i (* NV 3)) { (push SBUF 0.0) (set! i (+ i 1)) })
      (set! i 0)
      (while (< i NF) { (push FBK 0) (push ORDER 0) (set! i (+ i 1)) })
      (set! i 0)
      (while (< i NB) { (push BCNT 0) (push BPOS 0) (set! i (+ i 1)) })
      #t
    }))

;; ---- 旋转矩阵 ---------------------------------------------------------------
(define update_matrix
  (lambda ()
    (define cy 0.0) (define sy 0.0) (define cp 0.0) (define sp 0.0)
    {
      (set! cy (Math.cos yaw)) (set! sy (Math.sin yaw))
      (set! cp (Math.cos pitch)) (set! sp (Math.sin pitch))
      ;; R = Rx(pitch)·Ry(yaw)
      (set! m00 cy)            (set! m01 0.0)   (set! m02 sy)
      (set! m10 (* sy sp))     (set! m11 cp)    (set! m12 (- 0.0 (* cy sp)))
      (set! m20 (- 0.0 (* sy cp))) (set! m21 sp) (set! m22 (* cy cp))
    }))

;; ---- 顶点变换 + 透视投影 ----------------------------------------------------
(define project_verts
  (lambda ()
    (define i 0)
    (define x 0.0) (define y 0.0) (define z 0.0)
    (define rx 0.0) (define ry 0.0) (define rz 0.0)
    (define den 0.0) (define p 0.0)
    {
      (set! i 0)
      (while (< i NV)
        {
          (set! x (get_item VGX i))
          (set! y (get_item VGY i))
          (set! z (get_item VGZ i))
          (set! rx (+ (* m00 x) (+ (* m01 y) (* m02 z))))
          (set! ry (+ (* m10 x) (+ (* m11 y) (* m12 z))))
          (set! rz (+ (* m20 x) (+ (* m21 y) (* m22 z))))
          (set! den (- CAM_D rz))
          (if (< den 1.2) (set! den 1.2) #f)
          (set! p (/ CAM_D den))
          (set_item! SBUF (* i 3) (Math.round (+ CX (* (* rx p) SCALE))))
          (set_item! SBUF (+ (* i 3) 1) (Math.round (- CY (* (* ry p) SCALE))))
          (set_item! SBUF (+ (* i 3) 2) rz)
          (set! i (+ i 1))
        })
      #t
    }))

;; 面剔除 + 深度分桶（第一趟）
(define bucket_faces
  (lambda ()
    (define i 0)
    (define fz 0.0)
    (define z0 0.0) (define z1 0.0) (define z2 0.0)
    (define za 0.0)
    (define b 0)
    (define vis 0)
    {
      (set! i 0)
      (while (< i NB) { (set_item! BCNT i 0) (set! i (+ i 1)) })
      (set! i 0)
      (set! vis 0)
      (while (< i NF)
        {
          ;; 只旋转法线 z 分量（背面剔除：法线朝 +z = 朝相机）
          (set! fz (+ (* m20 (get_item FNR i))
                      (+ (* m21 (get_item FNG i)) (* m22 (get_item FNB i)))))
          (if (> fz -0.02)
              {
                (set! z0 (get_item SBUF (+ (* (get_item FIA i) 3) 2)))
                (set! z1 (get_item SBUF (+ (* (get_item FIB i) 3) 2)))
                (set! z2 (get_item SBUF (+ (* (get_item FIC i) 3) 2)))
                (set! za (/ (+ (+ z0 z1) z2) 3.0))
                (set! b (Math.floor (/ (* (- za Z_FAR) NB) Z_SPAN)))
                (if (< b 0) (set! b 0) #f)
                (if (>= b NB) (set! b (- NB 1)) #f)
                (set_item! FBK i b)
                (set_item! BCNT b (+ (get_item BCNT b) 1))
                (set! vis (+ vis 1))
              }
              (set_item! FBK i -1))
          (set! i (+ i 1))
        })
      vis
    }))

;; 计数排序前缀和 + 落位（远桶在前）
(define sort_faces
  (lambda ()
    (define i 0)
    (define nb 0)
    (define off 0)
    (define b 0)
    {
      (set! off 0)
      (set! nb 0)
      (while (< nb NB)
        {
          (set_item! BPOS nb off)
          (set! off (+ off (get_item BCNT nb)))
          (set! nb (+ nb 1))
        })
      (set! i 0)
      (while (< i NF)
        {
          (set! b (get_item FBK i))
          (if (>= b 0)
              {
                (set_item! ORDER (get_item BPOS b) i)
                (set_item! BPOS b (+ (get_item BPOS b) 1))
              }
              #f)
          (set! i (+ i 1))
        })
      #t
    }))

;; ---- 绘制三维网格（画家顺序 + 兰伯特 + 高光 + 深度衰减）-------------------
(define draw_mesh
  (lambda (vis)
    (define t 0)
    (define f 0)
    (define ia 0) (define ib 0) (define ic 0)
    (define x0 0.0) (define y0 0.0) (define x1 0.0) (define y1 0.0)
    (define x2 0.0) (define y2 0.0)
    (define nx 0.0) (define ny 0.0) (define nz 0.0)
    (define ndl 0.0) (define ndh 0.0)
    (define spec 0.0)
    (define lit 0.0)
    (define z0 0.0) (define z1 0.0) (define z2 0.0) (define za 0.0)
    (define dsh 0.834)
    (define cr 0.0) (define cg 0.0) (define cb 0.0)
    (define r 0.0) (define g 0.0) (define b 0.0)
    {
      (set! t 0)
      (while (< t vis)
        {
          (set! f (get_item ORDER t))
          (set! ia (get_item FIA f))
          (set! ib (get_item FIB f))
          (set! ic (get_item FIC f))
          (set! x0 (get_item SBUF (* ia 3)))
          (set! y0 (get_item SBUF (+ (* ia 3) 1)))
          (set! x1 (get_item SBUF (* ib 3)))
          (set! y1 (get_item SBUF (+ (* ib 3) 1)))
          (set! x2 (get_item SBUF (* ic 3)))
          (set! y2 (get_item SBUF (+ (* ic 3) 1)))

          ;; 视空间法线
          (set! nx (+ (* m00 (get_item FNR f))
                      (+ (* m01 (get_item FNG f)) (* m02 (get_item FNB f)))))
          (set! ny (+ (* m10 (get_item FNR f))
                      (+ (* m11 (get_item FNG f)) (* m12 (get_item FNB f)))))
          (set! nz (+ (* m20 (get_item FNR f))
                      (+ (* m21 (get_item FNG f)) (* m22 (get_item FNB f)))))

          ;; 兰伯特漫反射
          (set! ndl (+ (* nx LIGHT_X) (+ (* ny LIGHT_Y) (* nz LIGHT_Z))))
          (if (< ndl 0.0) (set! ndl 0.0) #f)
          ;; 高光：半角向量点积，16 次幂（4 次平方，避免 Math.pow）
          (set! ndh (+ (* nx HX) (+ (* ny HY) (* nz HZ))))
          (if (< ndh 0.0) (set! ndh 0.0) #f)
          (set! spec (* ndh ndh))
          (set! spec (* spec spec))
          (set! spec (* spec spec))
          (set! spec (* spec spec))

          ;; 深度衰减（远的略暗）
          (set! z0 (get_item SBUF (+ (* ia 3) 2)))
          (set! z1 (get_item SBUF (+ (* ib 3) 2)))
          (set! z2 (get_item SBUF (+ (* ic 3) 2)))
          (set! za (/ (+ (+ z0 z1) z2) 3.0))
          (set! dsh (+ 0.80 (* 0.07 za)))
          (if (< dsh 0.55) (set! dsh 0.55) #f)
          (if (> dsh 1.05) (set! dsh 1.05) #f)

          (set! lit (+ 0.22 (* 0.78 ndl)))
          (set! cr (get_item FCR f))
          (set! cg (get_item FCG f))
          (set! cb (get_item FCB f))
          (set! r (+ (* (* cr lit) dsh) (* spec 220.0)))
          (set! g (+ (* (* cg lit) dsh) (* spec 220.0)))
          (set! b (+ (* (* cb lit) dsh) (* spec 220.0)))

          (Gfx.draw_triangle x0 y0 x1 y1 x2 y2 0 r g b 1)
          (set! t (+ t 1))
        })
      #t
    }))

;; ---- 背景：深蓝竖向渐变 + 中心柔光 -----------------------------------------
(define draw_bg
  (lambda ()
    (define i 0)
    (define n 12)
    (define bh 1.0)
    (define y 0.0)
    (define y2 0.0)
    (define rr 0.0) (define gg 0.0) (define bb 0.0)
    {
      (set! bh (/ (+ SH 0.0) (+ n 0.0)))
      (set! i 0)
      (while (< i n)
        {
          (set! y (* i bh))
          (set! y2 (* (+ i 1) bh))
          (if (== i (- n 1)) (set! y2 (+ SH 0.0)) #f)
          ;; 顶部更暗（5,9,20），底部略亮（10,15,31）
          (set! rr (+ 5.0 (* i 0.42)))
          (set! gg (+ 9.0 (* i 0.50)))
          (set! bb (+ 20.0 (* i 0.92)))
          (Gfx.fill_rect 0 y SW (- y2 y) rr gg bb)
          (set! i (+ i 1))
        })
      ;; 中心柔光（加色，给结体一点环境光晕）
      (Gfx.fill_glow_aa_add CX CY (* (* 0.68 SCALE) 3.34) 28 62 138 0.38)
      #t
    }))

;; ---- 左下角小 xyz 坐标系（随视角同步旋转）-----------------------------------
(define gizmo_axis
  (lambda (ax ay cr cg cb label)
    (define x1 0.0) (define y1 0.0)
    (define rl 0.0) (define ux 0.0) (define uy 0.0)
    (define hlen 0.0) (define hhalf 0.0)
    (define bx 0.0) (define by 0.0)
    (define px 0.0) (define py 0.0)
    (define tx 0.0) (define ty 0.0)
    (define off 0.0)
    (define lw 0.0)
    {
      (set! x1 (+ GAX (* ax GRAD)))
      (set! y1 (- GAY (* ay GRAD)))
      (Gfx.draw_line_aa_mode GAX GAY x1 y1 GW cr cg cb 1)
      (set! rl (Math.sqrt (+ (* ax ax) (* ay ay))))
      (set! off (+ (* GP 0.80) 2.0))
      (if (> rl 0.12)
          {
            (set! ux (/ ax rl))
            (set! uy (/ (- 0.0 ay) rl))
            (set! hlen (max2 3.0 (u 5)))
            (set! hhalf (max2 2.0 (u 3)))
            (set! bx (- x1 (* ux hlen)))
            (set! by (- y1 (* uy hlen)))
            (set! px (- 0.0 uy))
            (set! py ux)
            (Gfx.draw_line_aa_mode x1 y1
                                   (+ bx (* px hhalf)) (+ by (* py hhalf))
                                   (* GW 0.85) cr cg cb 1)
            (Gfx.draw_line_aa_mode x1 y1
                                   (- bx (* px hhalf)) (- by (* py hhalf))
                                   (* GW 0.85) cr cg cb 1)
            (set! tx (+ x1 (* ux off)))
            (set! ty (+ y1 (* uy off)))
          }
          {
            (set! tx x1)
            (set! ty y1)
          })
      (set! lw (Gfx.text_width_px GP label))
      (Gfx.draw_text_px GP label (- tx (* 0.5 lw)) (- ty (* 0.5 GP)) cr cg cb)
      #t
    }))

(define draw_gizmo
  (lambda ()
    {
      ;; 低透明度圆底，把三根轴线从背景里托出来
      (Gfx.fill_circle_aa (Math.round GAX) (Math.round GAY)
                          (Math.round (+ GRAD (u 6)))
                          14 24 44 96)
      ;; X（红）/ Y（绿）/ Z（蓝）—— 与主视图共用同一个旋转矩阵
      (gizmo_axis m00 m10 255 92 92 "x")
      (gizmo_axis m01 m11 96 224 128 "y")
      (gizmo_axis m02 m12 88 168 255 "z")
      ;; 原点小亮点
      (Gfx.fill_dot_aa_mode GAX GAY (max2 1.4 (* 1.1 K)) 230 238 250 1)
      #t
    }))

;; ---- HUD --------------------------------------------------------------------
(define draw_hud
  (lambda ()
    {
      ;; 顶栏 / 底栏底色（与背景渐变协调的深色条）
      (Gfx.fill_rect 0 0 SW TOP_H 5 8 17)
      (Gfx.fill_rect 0 BOT_Y SW BOT_H 5 8 17)
      ;; 细分隔线：一条低亮度蓝线
      (Gfx.fill_rect 0 TOP_H SW 1 24 42 70)
      (Gfx.fill_rect 0 BOT_Y SW 1 24 42 70)
      ;; 顶栏标题
      (Gfx.draw_text_px PM "三叶结" TITLE_X HUD_TY 226 236 248)
      ;; 底栏提示
      (Gfx.draw_text_px PM HINT_S_SHOWN HINT_X HINT_TY 132 158 192)
      #t
    }))

;; ---- 整帧渲染 ---------------------------------------------------------------
(define render_ms 0)
(define frame_no 0)

(define render_scene
  (lambda ()
    (define t0 0)
    (define vis 0)
    {
      (set! t0 (Diag.ms))
      (update_matrix)
      (project_verts)
      (set! vis (bucket_faces))
      (sort_faces)
      (draw_bg)
      (draw_mesh vis)
      (draw_gizmo)
      (draw_hud)
      (EX.draw_button)
      (Gfx.refresh)
      (set! frame_no (+ frame_no 1))
      (set! render_ms (- (Diag.ms) t0))
      #t
    }))

(define redraw_all
  (lambda ()
    {
      (render_scene)
      #t
    }))

;; ---- 交互：单指拖动旋转，点按复位 ------------------------------------------
(define tprev 0)
(define drag_on 0)
(define drag_moved 0)
(define press_ms 0)
(define last_x 0.0) (define last_y 0.0)
(define acc_x 0.0) (define acc_y 0.0)
(define view_dirty 0)
(define last_log_ms 0)

(define log_view
  (lambda ()
    {
      (display "[trefoil] view yaw=")
      (display (Math.to_fixed yaw 3))
      (display " pitch=")
      (display (Math.to_fixed pitch 3))
      (display " ms=")
      (display (Math.to_fixed render_ms 1))
      (newline)
      #t
    }))

(define apply_drag
  (lambda (dx dy)
    {
      (set! yaw (+ yaw (* dx DK)))
      (set! pitch (+ pitch (* dy DK)))
      (if (< pitch (- 0.0 PITCH_MAX)) (set! pitch (- 0.0 PITCH_MAX)) #f)
      (if (> pitch PITCH_MAX) (set! pitch PITCH_MAX) #f)
      (set! view_dirty 1)
      #t
    }))

(define reset_view
  (lambda ()
    {
      (set! yaw YAW0)
      (set! pitch PITCH0)
      (set! view_dirty 1)
      #t
    }))

(define read_touch
  (lambda ()
    (define pressed 0)
    (define tx 0.0)
    (define ty 0.0)
    {
      (set! pressed (if (Touch.is_pressed) 1 0))
      (if (== pressed 1)
          {
            (set! tx (Touch.x))
            (set! ty (Touch.y))
            (if (== tprev 0)
                {
                  ;; 按下沿：BTN.track 在退出按钮上会取走 take_press → 不吃这次手势
                  (if (Touch.take_press)
                      {
                        (set! drag_on 1)
                        (set! drag_moved 0)
                        (set! last_x tx)
                        (set! last_y ty)
                        (set! acc_x 0.0)
                        (set! acc_y 0.0)
                        (set! press_ms (System.timestamp))
                      }
                      { (set! drag_on 0) (set! drag_moved 0) })
                }
                #f)
            (if (== drag_on 1)
                {
                  (set! acc_x (+ acc_x (- tx last_x)))
                  (set! acc_y (+ acc_y (- ty last_y)))
                  (set! last_x tx)
                  (set! last_y ty)
                  (if (== drag_moved 0)
                      (if (> (+ (Math.abs acc_x) (Math.abs acc_y)) 3.0)
                          { (set! drag_moved 1)
                            (apply_drag acc_x acc_y)
                            (set! acc_x 0.0)
                            (set! acc_y 0.0) }
                          #f)
                      {
                        (apply_drag acc_x acc_y)
                        (set! acc_x 0.0)
                        (set! acc_y 0.0)
                      })
                }
                #f)
            (set! tprev 1)
          }
          {
            (if (== tprev 1)
                {
                  (Touch.take_release)
                  (if (== drag_on 1)
                      {
                        (if (== drag_moved 0)
                            { (reset_view) (log_view) }
                            {
                              (if (or (not (== acc_x 0.0)) (not (== acc_y 0.0)))
                                  (apply_drag acc_x acc_y)
                                  #f)
                              (set! acc_x 0.0) (set! acc_y 0.0)
                              (log_view)
                            })
                      }
                      #f)
                  (set! drag_on 0)
                  (set! drag_moved 0)
                }
                {
                  ;; 亚帧快速点按：按下+松开都发生在两拍之间（两个沿都还锁存着）
                  (if (Touch.take_release)
                      {
                        (if (Touch.take_press)
                            { (reset_view) (log_view) }
                            #f)
                      }
                      #f)
                })
            (set! tprev 0)
          })
      #t
    }))

;; ---- 主循环 ----------------------------------------------------------------
(define tick
  (lambda ()
    {
      (EX.check)
      (read_touch)
      (if (== view_dirty 1)
          {
            (set! view_dirty 0)
            (render_scene)
          }
          #f)
      #t
    }))

;; ---- 从后台/设置页恢复：重算版面再重绘 -------------------------------------
(define relayout
  (lambda ()
    {
      (layout_init)
      (render_scene)
      #t
    }))

;; ---- 启动 ------------------------------------------------------------------
(define _timer 0)

(init_lists)
(build_mesh)
(init_frame_buffers)
(if (String.equals (App.platform) "wasm-gui")
    (App.set_timeslice 1250000)
    #f)
(EX.install_with redraw_all)
(EX.on_resume relayout)
(layout_init)
(render_scene)
(set! _timer (System.set_interval 33 tick))
