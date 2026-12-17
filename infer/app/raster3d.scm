;@id=raster3d
;@title=三维物体
;@version=2026-12-17
;; ============================================================================
;; 3D 软件光栅化 —— 灵机应用程序（旋转的环面 / 二十面体 / 莫比乌斯带）
;;
;; **任意分辨率 / 任意字号**（2026-12-17 改造）：原实现按 320×240 固定分辨率 +
;; 固定 12px 字模写死 HUD（顶 30 / 底 20）与形体缩放（58/80/62）、扫描行厚 2px。
;; 现以 320×240 为设计基准，由「现测画布尺寸 + 宿主语义中号字号」在 layout_init
;; 现算全部几何：
;;   · 顶栏 / 底栏高度都 = round(1.6 × 中号行高)（下限容下墨高与右上角「退出」按钮）；
;;     顶栏单行放标题 + 三列统计文字，底栏单行放形状说明，均按墨迹盒垂直居中；
;;     右上角「退出」经 (EX.set_bar_h 栏高) 与顶栏中线对齐；
;;   · 3D 绘图区 = 顶栏下沿到底栏上沿；投影中心 = 绘图区中心；形体缩放按绘图区
;;     相对比例（320×240 基准 190px 高）缩放，扫描行厚 2px 同步缩放；
;;   · 字号只取宿主语义中号 (Gfx.font_role_px 1)，文字一律 (Gfx.draw_text_px) 显式
;;     字号、宽度用 (Gfx.text_width_px) 实测；极端字号下逐 px 收小有效 PM（下限 8）。
;; 只涉及 Nano-WASM-GUI 目标（infer/build_wasm_gui.sh 产物），与 infer/web/ 无关。
;; 诊断行（每次 layout_init 一条）：
;;   [raster3d] layout screen=WxH sx= sy= sc= ks= k= gs= pmw= pm= lh= ih=
;;              bar= top= bot= boty= title=x,ty,tw stats=x1,x2,x3,w1,w2,w3
;;              hint=x,ty,tw ex=x,y,w,h geo=cx,cy,scale,rowstep
;;
;; 运行环境：灵机（Animac）解释器 + Nano Gfx 本地库 + Diag 本地库
;;
;; 本 App 自己画 3D：没有 OpenGL，也没有 z-buffer，全部在 Scheme 里做——
;;   ① 顶点：单位空间坐标（对象空间），一次性程序化生成；
;;   ② 旋转：每帧由 (ax, ay) 组装 3×3 旋转矩阵 R = Rx·Ry（正交，故法线也用 R 变换，
;;      不必重新归一化）；
;;   ③ 投影：透视 p = D/(D−z)（相机在 +z，D=3），屏幕坐标 = 中心 + 坐标·p·缩放；
;;   ④ 面序：画家算法。按面深度（顶点 z 均值）分桶（16 桶）后由远及近绘制，
;;      避免 O(n log n) 排序；桶用预建列表 + pop 清空，零分配；
;;   ⑤ 光栅化：逐三角形扫描线——每行用三条边的行交求出 [xl,xr]，再用一次
;;      Gfx.draw_line 填整行（本机实测 draw_line 仅 ~0.25 µs/次，比逐像素
;;      set_pixel 便宜一个数量级）；每轮画 2 行（2px 扫描行）以减半解释器开销；
;;   ⑥ 着色：平面着色 + 兰伯特光照，双面材质（莫比乌斯带）取 |n·L| 并关闭背面剔除。
;;
;; 成本实测（host x86-64）：单帧约 2~3 ms（三角形 100~170 个、扫描行 600~1500 行），
;; 定时器 50 ms/帧 → CPU 占用约 5%。浏览器 wasm32 上因解释器慢约 6 倍，帧率约 10~15 fps。
;;
;; 书写约定（本解释器的坑，详见 app/turtle.scm 头部）：算术一律二元嵌套；
;; cond 子句只能带一个表达式且子句多了会编译失败，故全部用平铺 if。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Diag)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 全局退出确认

;; ---- 画布 / 设计基准 / 版面（320×240 + 中号 12px / 行高 15）------------------
(define DW 320.0)
(define DH 240.0)
(define TICK_MS 50)

(define SW 320)                    ; 画布宽（layout_init 现测）
(define SH 240)                    ; 画布高
(define SX 1.0)                    ; SW / 320
(define SY 1.0)                    ; SH / 240
(define SC 1.0)                    ; min(SX, SY)：视觉比例
(define KS 1.0)                    ; PM / 12（字号比例）
(define K 1.0)                     ; min(max(SC, KS), SY)：边距/厚度比例
(define GS 1.0)                    ; 绘图区相对比例（形体缩放 / 扫描行厚）
(define PMW 12)                    ; 宿主语义中号字号（诊断）
(define PM 12)                     ; 有效中号字号（极端字号下逐 px 收小）
(define LH 15)                     ; 中号行高（现问宿主）
(define IH 11)                     ; 中号墨高（「中」基线上高 + 下深）

(define BAR_H 24)                  ; 顶栏 / 底栏高 = round(1.6 × LH)
(define TOP_H 24)
(define BOT_H 24)
(define BOT_Y 216)                 ; 底栏上沿（贴屏底）
(define YMIN 24)                   ; 绘图区上沿（含）
(define YMAX 215)                  ; 绘图区下沿（含）
(define XMIN 0)
(define XMAX 319)
(define CX 160.0)                  ; 绘图区中心
(define CY 120.0)

(define HUD_TY 6)                  ; 顶栏文字墨迹顶
(define HINT_TY 222)               ; 底栏文字墨迹顶
(define TITLE_X 8)
(define TITLE_MAXW 60)             ; 三个形状名中最宽者
(define STAT_X1 76)                ; 三角形统计列
(define STAT_X2 143)               ; 帧数列
(define STAT_X3 198)               ; 绘制耗时列
(define STAT_W1 61)
(define STAT_W2 49)
(define STAT_W3 60)
(define HINT_X 8)
(define HINT_MAXW 295)
(define EXL 270)                   ; 右上角「退出」按钮左缘

(define HINT_TORUS "环面 torus：12×6 四边形网格，画家算法 + 兰伯特着色")
(define HINT_ICOSA "正二十面体 · 12 顶点 20 面 · 平面着色")
(define HINT_MOBIUS "莫比乌斯带 · 单侧曲面 · 不剔除背面")

(define D 3.0)                    ; 相机距离（透视强度）
(define base_scale 58.0)           ; 每个形体自己的设计缩放（见 build_*）
(define shape_scale 58.0)          ; 单位空间 → 像素（= base_scale × GS）
(define ROWSTEP 2)                ; 每轮扫描行数（2px 基准，按 GS 缩放）
(define NB 16)                    ; 深度分桶数
(define Z_FAR -1.8)               ; 深度映射范围
(define Z_SPAN 3.6)
(define AX_STEP 0.020)
(define AY_STEP 0.031)
(define SHAPE_TICKS 100)          ; 每个形体停留的 tick 数（5 s）
(define LIGHT_X -0.35)            ; 视空间光照方向（已归一化）
(define LIGHT_Y 0.55)
(define LIGHT_Z 0.76)

;; ---- 版面小工具（本解释器没有 min/max/let；算术恒二元）----------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampg (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
;; 设计 px → 屏幕 px（边距/厚度/留白；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))
;; 文本像素宽（按当前有效 PM 实测）
(define tw (lambda (s) (Gfx.text_width_px PM s)))
;; 字模度量：行高 / 墨高（墨高 = CJK「中」的基线上高 + 基线下深）
(define line_h_of
  (lambda (px fb)
    (define fi (Gfx.font_info_px px))
    (if (list? fi) (max2 1 (rnd (get_item fi 2))) fb)))
(define ink_h_of
  (lambda (px fb)
    (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
    (if (list? gm) (max2 1 (rnd (+ (get_item gm 1) (get_item gm 2)))) fb)))
;; 在 [y, y+h) 里按墨迹盒垂直居中 → draw_text_px 的墨迹顶
(define vcen
  (lambda (y h)
    (+ y (max2 0 (Math.floor (/ (- h IH) 2.0))))))
;; 按像素宽裁剪（放得下原样返回）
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

;; ---- 版面现算（启动一次；从后台/设置页返回时经 EX.on_resume 再算一次）--------
(define layout_calc
  (lambda ()
    (define exl 0)
    (define titlemax 0)
    (define gap 0)
    (define pad 0)
    (define w1 0)
    (define w2 0)
    (define w3 0)
    (define h1 0)
    (define h2 0)
    (define h3 0)
    (define hintmax 0)
    (define drawerh 0)
    (define ok 1)
    {
      (set! KS (/ (+ PM 0.0) 12.0))
      (set! K (min2 (max2 SC KS) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (set! LH (line_h_of PM 15))
      (set! IH (ink_h_of PM 11))

      ;; 顶栏 / 底栏：高 = round(1.6 × 中号行高)，下限容下墨高与「退出」按钮
      (set! BAR_H (max2 (rnd (* 1.6 LH))
                        (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h))))
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- SH BOT_H))
      (set! YMIN TOP_H)
      (set! YMAX (- BOT_Y 1))
      (set! XMIN 0)
      (set! XMAX (- SW 1))
      (set! CX (* SW 0.5))
      (set! CY (/ (+ (+ TOP_H BOT_Y) 0.0) 2.0))

      ;; 形体缩放 / 扫描行厚：以 320×240 时绘图区 190px 高为基准（默认五档同 SC）
      (set! drawerh (max2 1 (- BOT_Y TOP_H)))
      (set! GS (min2 (max2 SX 0.05)
                     (max2 0.05 (/ (+ drawerh 0.0) 190.0))))
      (set! shape_scale (* base_scale GS))
      (set! ROWSTEP (max2 1 (rnd (* 2.0 GS))))

      ;; 栏内文字的墨迹顶（按墨迹盒垂直居中）
      (set! HUD_TY (vcen 0 TOP_H))
      (set! HINT_TY (+ BOT_Y (vcen 0 BOT_H)))
      (set! TITLE_X (u 8))
      (set! HINT_X (u 8))
      (set! exl (rnd (EX.bx)))
      (set! EXL exl)

      ;; 顶栏单行：左标题 + 三列统计（列宽按最宽样本实测 + 留白）
      (set! titlemax (max2 (tw "环面")
                           (max2 (tw "二十面体") (tw "莫比乌斯带"))))
      (set! TITLE_MAXW titlemax)
      (set! gap (u 8))
      (set! pad (u 2))
      (set! STAT_X1 (+ (+ TITLE_X titlemax) gap))
      (set! w1 (tw "三角形 144"))
      (set! STAT_W1 (+ w1 pad))
      (set! STAT_X2 (+ (+ STAT_X1 STAT_W1) gap))
      (set! w2 (tw "帧 8888"))
      (set! STAT_W2 (+ w2 pad))
      (set! STAT_X3 (+ (+ STAT_X2 STAT_W2) gap))
      (set! w3 (tw "绘制 888"))
      (set! STAT_W3 (max2 1 (- (- exl (u 6)) STAT_X3)))

      ;; 底栏提示：三句中最宽者不得超屏（左右各留 u(8)）
      (set! h1 (tw HINT_TORUS))
      (set! h2 (tw HINT_ICOSA))
      (set! h3 (tw HINT_MOBIUS))
      (set! hintmax (max2 h1 (max2 h2 h3)))
      (set! HINT_MAXW hintmax)

      ;; 放得下吗？放不下就逐 px 收小有效字号（下限 8，见 layout_init）
      (if (> (+ STAT_X3 w3) (- exl (u 6))) (set! ok 0) #f)
      (if (> hintmax (- SW (* 2 HINT_X))) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) SW) (set! ok 0) #f)
      (if (> BAR_H SH) (set! ok 0) #f)
      ok
    }))

(define diag_layout
  (lambda ()
    {
      (display "[raster3d] layout screen=") (display SW) (display "x") (display SH)
      (display " sx=") (display (Math.to_fixed SX 3))
      (display " sy=") (display (Math.to_fixed SY 3))
      (display " sc=") (display (Math.to_fixed SC 3))
      (display " ks=") (display (Math.to_fixed KS 3))
      (display " k=") (display (Math.to_fixed K 3))
      (display " gs=") (display (Math.to_fixed GS 3))
      (display " pmw=") (display PMW) (display " pm=") (display PM)
      (display " lh=") (display LH) (display " ih=") (display IH)
      (display " bar=") (display BAR_H)
      (display " top=") (display TOP_H) (display " bot=") (display BOT_H)
      (display " boty=") (display BOT_Y)
      (display " title=") (display TITLE_X) (display ",")
      (display HUD_TY) (display ",") (display TITLE_MAXW)
      (display " stats=") (display STAT_X1) (display ",")
      (display STAT_X2) (display ",") (display STAT_X3) (display ",")
      (display STAT_W1) (display ",") (display STAT_W2) (display ",")
      (display STAT_W3)
      (display " hint=") (display HINT_X) (display ",")
      (display HINT_TY) (display ",") (display HINT_MAXW)
      (display " ex=") (display (rnd (EX.bx))) (display ",")
      (display (rnd EX.btn_y)) (display ",")
      (display (rnd EX.btn_w)) (display ",") (display (rnd EX.btn_h))
      (display " geo=") (display (Math.to_fixed CX 3)) (display ",")
      (display (Math.to_fixed CY 3)) (display ",")
      (display (Math.to_fixed shape_scale 3)) (display ",")
      (display ROWSTEP)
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

;; ---- 旋转矩阵 --------------------------------------------------------------

(define m00 1.0) (define m01 0.0) (define m02 0.0)
(define m10 0.0) (define m11 1.0) (define m12 0.0)
(define m20 0.0) (define m21 0.0) (define m22 1.0)
(define ax 0.55) (define ay 0.0)

(define update_rot
  (lambda ()
    (define cx 0.0) (define sx 0.0) (define cy 0.0) (define sy 0.0)
    (set! ax (+ ax AX_STEP))
    (set! ay (+ ay AY_STEP))
    (set! cx (Math.cos ax)) (set! sx (Math.sin ax))
    (set! cy (Math.cos ay)) (set! sy (Math.sin ay))
    ;; R = Rx(ax)·Ry(ay)
    (set! m00 cy)          (set! m01 0.0)  (set! m02 sy)
    (set! m10 (* sx sy))   (set! m11 cx)   (set! m12 (- 0.0 (* sx cy)))
    (set! m20 (- 0.0 (* cx sy))) (set! m21 sx) (set! m22 (* cx cy))))

;; ---- 几何缓冲（模块级预建，之后只 push / set_item! / pop，不产生新字面量）----

(define vbuf (cons 0 (quote ())))   ; 顶点：x,y,z 平铺（pop 掉哑元素 → 长度 0）
(define tbuf (cons 0 (quote ())))   ; 三角形：三个顶点索引平铺
(define nbuf (cons 0 (quote ())))   ; 面法线（对象空间，已归一化）
(define sbuf (cons 0 (quote ())))   ; 每帧投影结果：sx,sy,z 平铺

(define num_v 0)
(define num_t 0)

(define buf_clear
  (lambda (b) (while (> (length b) 0) { (pop b) })))

;; (cons 0 '()) 建出来的是长度 1 的列表，那个 0 是哑元素；这里统一 pop 掉，
;; 让所有缓冲从长度 0 开始（否则 get_item 下标会整体偏移一位）
(define init_buffers
  (lambda ()
    (pop vbuf) (pop tbuf) (pop nbuf) (pop sbuf)
    (pop dbuf) (pop bcnt) (pop bpos) (pop order)))

(define put_v
  (lambda (x y z) (push vbuf x) (push vbuf y) (push vbuf z)))

(define put_t
  (lambda (a b c) (push tbuf a) (push tbuf b) (push tbuf c)))

;; 面法线：由三个对象空间顶点求叉积并归一化，追加进 nbuf
(define put_n
  (lambda (ia ib ic)
    (define ax1 0.0) (define ay1 0.0) (define az1 0.0)
    (define bx1 0.0) (define by1 0.0) (define bz1 0.0)
    (define nx 0.0) (define ny 0.0) (define nz 0.0) (define ln 0.0)
    (set! ax1 (- (get_item vbuf (+ (* ib 3) 0)) (get_item vbuf (+ (* ia 3) 0))))
    (set! ay1 (- (get_item vbuf (+ (* ib 3) 1)) (get_item vbuf (+ (* ia 3) 1))))
    (set! az1 (- (get_item vbuf (+ (* ib 3) 2)) (get_item vbuf (+ (* ia 3) 2))))
    (set! bx1 (- (get_item vbuf (+ (* ic 3) 0)) (get_item vbuf (+ (* ia 3) 0))))
    (set! by1 (- (get_item vbuf (+ (* ic 3) 1)) (get_item vbuf (+ (* ia 3) 1))))
    (set! bz1 (- (get_item vbuf (+ (* ic 3) 2)) (get_item vbuf (+ (* ia 3) 2))))
    (set! nx (- (* ay1 bz1) (* az1 by1)))
    (set! ny (- (* az1 bx1) (* ax1 bz1)))
    (set! nz (- (* ax1 by1) (* ay1 bx1)))
    (set! ln (Math.sqrt (+ (* nx nx) (+ (* ny ny) (* nz nz)))))
    (if (< ln 1e-9) { (set! ln 1.0) })
    (push nbuf (/ nx ln)) (push nbuf (/ ny ln)) (push nbuf (/ nz ln))))

;; 四边形 → 两个三角形 + 两条法线
(define put_quad
  (lambda (a b c d)
    (put_t a b c)
    (put_t a c d)
    (put_n a b c)
    (put_n a c d)))

;; ---- 形体生成 --------------------------------------------------------------

(define shape 0)
(define shape_name "环面")
(define shape_hint HINT_TORUS)
(define double_sided 0)          ; 1 = 不剔除背面（莫比乌斯带）
(define base_r 230) (define base_g 150) (define base_b 90)

(define two_pi (* 2.0 (Math.PI)))   ; Math.PI 是函数，必须调用

(define build_torus
  (lambda ()
    (define nu 12) (define nv 6)
    (define i 0) (define j 0)
    (define u 0.0) (define v 0.0) (define cu 0.0) (define su 0.0) (define cv 0.0) (define sv 0.0)
    (define rr 0.0)
    (buf_clear vbuf) (buf_clear tbuf) (buf_clear nbuf)
    (set! i 0)
    (while (<= i nu) {
      (set! u (* two_pi (/ (+ i 0.0) (+ nu 0.0))))
      (set! cu (Math.cos u)) (set! su (Math.sin u))
      (set! j 0)
      (while (<= j nv) {
        (set! v (* two_pi (/ (+ j 0.0) (+ nv 0.0))))
        (set! cv (Math.cos v)) (set! sv (Math.sin v))
        (set! rr (+ 1.0 (* 0.42 cv)))
        (put_v (* rr cu) (* 0.42 sv) (* rr su))
        (set! j (+ j 1)) })
      (set! i (+ i 1)) })
    (set! i 0)
    (while (< i nu) {
      (set! j 0)
      (while (< j nv) {
        (put_quad (+ (* i (+ nv 1)) j)
                  (+ (* (+ i 1) (+ nv 1)) j)
                  (+ (* (+ i 1) (+ nv 1)) (+ j 1))
                  (+ (* i (+ nv 1)) (+ j 1)))
        (set! j (+ j 1)) })
      (set! i (+ i 1)) })
    (set! num_v (/ (length vbuf) 3))
    (set! num_t (/ (length tbuf) 3))
    (set! base_r 230) (set! base_g 150) (set! base_b 80)
    (set! base_scale 58.0)
    (set! shape_scale (* base_scale GS))
    (set! double_sided 0)
    (set! shape_name "环面")
    (set! shape_hint HINT_TORUS)))

(define build_icosa
  (lambda ()
    (define t 0.0) (define ln 0.0)
    (define vs (cons 0 (quote ())))
    (pop vs)                      ; 去掉哑元素，令下标从 0 开始对应第 0 个坐标
    (define fs (cons 0 (quote ())))
    (define i 0)
    (set! t (/ (+ 1.0 (Math.sqrt 5.0)) 2.0))
    (buf_clear vbuf) (buf_clear tbuf) (buf_clear nbuf)
    ;; 12 个顶点（正二十面体标准坐标）
    (push vs (- 0.0 1.0)) (push vs t) (push vs 0.0)
    (push vs 1.0) (push vs t) (push vs 0.0)
    (push vs (- 0.0 1.0)) (push vs (- 0.0 t)) (push vs 0.0)
    (push vs 1.0) (push vs (- 0.0 t)) (push vs 0.0)
    (push vs 0.0) (push vs (- 0.0 1.0)) (push vs t)
    (push vs 0.0) (push vs 1.0) (push vs t)
    (push vs 0.0) (push vs (- 0.0 1.0)) (push vs (- 0.0 t))
    (push vs 0.0) (push vs 1.0) (push vs (- 0.0 t))
    (push vs t) (push vs 0.0) (push vs (- 0.0 1.0))
    (push vs t) (push vs 0.0) (push vs 1.0)
    (push vs (- 0.0 t)) (push vs 0.0) (push vs (- 0.0 1.0))
    (push vs (- 0.0 t)) (push vs 0.0) (push vs 1.0)
    ;; 归一化到单位球
    (set! i 0)
    (while (< i 12) {
      (set! ln (Math.sqrt (+ (* (get_item vs (+ (* i 3) 0)) (get_item vs (+ (* i 3) 0)))
                            (+ (* (get_item vs (+ (* i 3) 1)) (get_item vs (+ (* i 3) 1)))
                               (* (get_item vs (+ (* i 3) 2)) (get_item vs (+ (* i 3) 2)))))))
      (put_v (/ (get_item vs (+ (* i 3) 0)) ln)
             (/ (get_item vs (+ (* i 3) 1)) ln)
             (/ (get_item vs (+ (* i 3) 2)) ln))
      (set! i (+ i 1)) })
    ;; 20 个面
    (set! fs (quote (0 11 5 0 5 1 0 1 7 0 7 10 0 10 11
                     1 5 9 5 11 4 11 10 2 10 7 6 7 1 8
                     3 9 4 3 4 2 3 2 6 3 6 8 3 8 9
                     4 9 5 2 4 11 6 2 10 8 6 7 9 8 1)))
    (set! i 0)
    (while (< i 60) {
      (put_t (get_item fs i) (get_item fs (+ i 1)) (get_item fs (+ i 2)))
      (put_n (get_item fs i) (get_item fs (+ i 1)) (get_item fs (+ i 2)))
      (set! i (+ i 3)) })
    (set! num_v (/ (length vbuf) 3))
    (set! num_t (/ (length tbuf) 3))
    (set! base_r 120) (set! base_g 210) (set! base_b 235)
    (set! base_scale 80.0)
    (set! shape_scale (* base_scale GS))
    (set! double_sided 0)
    (set! shape_name "二十面体")
    (set! shape_hint HINT_ICOSA)))

(define build_mobius
  (lambda ()
    (define nu 18) (define nv 3)
    (define i 0) (define j 0)
    (define u 0.0) (define v 0.0) (define cu 0.0) (define su 0.0)
    (define ch 0.0) (define sh 0.0) (define cc 0.0) (define vv 0.0)
    (buf_clear vbuf) (buf_clear tbuf) (buf_clear nbuf)
    (set! i 0)
    (while (<= i nu) {
      (set! u (* two_pi (/ (+ i 0.0) (+ nu 0.0))))
      (set! cu (Math.cos u)) (set! su (Math.sin u))
      (set! ch (Math.cos (* 0.5 u))) (set! sh (Math.sin (* 0.5 u)))
      (set! j 0)
      (while (<= j nv) {
        (set! v (+ -0.42 (* 0.84 (/ (+ j 0.0) (+ nv 0.0)))))
        ;; 接缝处（i = nu）把横向参数取反，形成半扭转闭合
        (set! vv v)
        (if (== i nu) { (set! vv (- 0.0 v)) })
        (set! cc (+ 0.9 (* vv ch)))
        (put_v (* cc cu) (* vv sh) (* cc su))
        (set! j (+ j 1)) })
      (set! i (+ i 1)) })
    (set! i 0)
    (while (< i nu) {
      (set! j 0)
      (while (< j nv) {
        (put_quad (+ (* i (+ nv 1)) j)
                  (+ (* (+ i 1) (+ nv 1)) j)
                  (+ (* (+ i 1) (+ nv 1)) (+ j 1))
                  (+ (* i (+ nv 1)) (+ j 1)))
        (set! j (+ j 1)) })
      (set! i (+ i 1)) })
    (set! num_v (/ (length vbuf) 3))
    (set! num_t (/ (length tbuf) 3))
    (set! base_r 225) (set! base_g 110) (set! base_b 200)
    (set! base_scale 62.0)
    (set! shape_scale (* base_scale GS))
    (set! double_sided 1)
    (set! shape_name "莫比乌斯带")
    (set! shape_hint HINT_MOBIUS)))

;; ---- 深度排序：计数排序（画家算法）------------------------------------------
;; 不排序也不做 z-buffer：把三角形按深度装进 NB 个"桶"，由远及近绘制。
;; 实现用计数排序（三趟 O(N) 扫描）+ 一个扁平索引数组，避免嵌套列表与任何
;; 逐帧分配；所有缓冲都是模块级预建列表，只 set_item! 覆写。

(define dbuf (cons 0 (quote ())))    ; 每三角形：桶编号（-1 = 已剔除）
(define bcnt (cons 0 (quote ())))    ; 桶计数
(define bpos (cons 0 (quote ())))    ; 桶写指针
(define order (cons 0 (quote ())))   ; 排序结果：三角形索引序列（远 → 近）

;; 保证 buf 至少有 n 个槽位（只增长，不收缩）
(define ensure_cap
  (lambda (buf n)
    (while (< (length buf) n) { (push buf 0) })))

(define init_sort_buffers
  (lambda ()
    (ensure_cap bcnt NB)
    (ensure_cap bpos NB)))

(define buckets_of
  (lambda (z)
    (define k 0)
    (set! k (Math.floor (/ (* (- z Z_FAR) NB) Z_SPAN)))
    (if (< k 0) { (set! k 0) })
    (if (>= k NB) { (set! k (- NB 1)) })
    k))

;; ---- 变换与投影 ------------------------------------------------------------

(define transform
  (lambda ()
    (define i 0) (define x 0.0) (define y 0.0) (define z 0.0)
    (define rx 0.0) (define ry 0.0) (define rz 0.0) (define p 0.0)
    (while (> (length sbuf) 0) { (pop sbuf) })
    (set! i 0)
    (while (< i num_v) {
      (set! x (get_item vbuf (+ (* i 3) 0)))
      (set! y (get_item vbuf (+ (* i 3) 1)))
      (set! z (get_item vbuf (+ (* i 3) 2)))
      (set! rx (+ (* m00 x) (+ (* m01 y) (* m02 z))))
      (set! ry (+ (* m10 x) (+ (* m11 y) (* m12 z))))
      (set! rz (+ (* m20 x) (+ (* m21 y) (* m22 z))))
      (set! p (/ D (- D rz)))
      (push sbuf (+ CX (* (* rx p) shape_scale)))
      (push sbuf (- CY (* (* ry p) shape_scale)))
      (push sbuf rz)
      (set! i (+ i 1)) })))

;; ---- 绘制：三角形扫描线 ----------------------------------------------------

(define draw_tri
  (lambda (t r g b)
    (define i0 0) (define i1 0) (define i2 0)
    (define x0 0.0) (define y0 0.0) (define x1 0.0) (define y1 0.0) (define x2 0.0) (define y2 0.0)
    (define ytop 0.0) (define ybot 0.0) (define ya 0) (define yb 0) (define y 0) (define yc 0.0)
    (define xl 0.0) (define xr 0.0) (define tmp 0.0) (define cnt 0)
    (define dy 0)
    (set! i0 (get_item tbuf (+ (* t 3) 0)))
    (set! i1 (get_item tbuf (+ (* t 3) 1)))
    (set! i2 (get_item tbuf (+ (* t 3) 2)))
    (set! x0 (get_item sbuf (+ (* i0 3) 0))) (set! y0 (get_item sbuf (+ (* i0 3) 1)))
    (set! x1 (get_item sbuf (+ (* i1 3) 0))) (set! y1 (get_item sbuf (+ (* i1 3) 1)))
    (set! x2 (get_item sbuf (+ (* i2 3) 0))) (set! y2 (get_item sbuf (+ (* i2 3) 1)))
    ;; 本解释器的 Math 库没有 min/max（只有 floor/ceil/round/abs…），自己比较
    (set! ytop y0)
    (if (< y1 ytop) { (set! ytop y1) })
    (if (< y2 ytop) { (set! ytop y2) })
    (set! ybot y0)
    (if (> y1 ybot) { (set! ybot y1) })
    (if (> y2 ybot) { (set! ybot y2) })
    (set! ya (Math.floor (+ ytop 0.5)))
    (set! yb (Math.floor (+ ybot 0.5)))
    (if (< ya YMIN) { (set! ya YMIN) })
    (if (> yb YMAX) { (set! yb YMAX) })
    ;; 起点对齐到 ROWSTEP 网格（以 YMIN 为原点）：相邻三角形步长一致，避免错位留缝
    (set! ya (- ya YMIN))
    (set! ya (+ YMIN (- ya (mod ya ROWSTEP))))
    (set! y ya)
    (while (<= y yb) {
      (set! yc (+ y 0.5))
      (set! xl 1e9) (set! xr -1e9) (set! cnt 0)
      ;; 三条边：取与该扫描行相交的边的 x
      (if (or (and (<= y0 yc) (> y1 yc)) (and (<= y1 yc) (> y0 yc)))
          { (set! tmp (+ x0 (* (/ (- yc y0) (- y1 y0)) (- x1 x0))))
            (set! cnt (+ cnt 1))
            (if (< tmp xl) { (set! xl tmp) })
            (if (> tmp xr) { (set! xr tmp) }) })
      (if (or (and (<= y1 yc) (> y2 yc)) (and (<= y2 yc) (> y1 yc)))
          { (set! tmp (+ x1 (* (/ (- yc y1) (- y2 y1)) (- x2 x1))))
            (set! cnt (+ cnt 1))
            (if (< tmp xl) { (set! xl tmp) })
            (if (> tmp xr) { (set! xr tmp) }) })
      (if (or (and (<= y2 yc) (> y0 yc)) (and (<= y0 yc) (> y2 yc)))
          { (set! tmp (+ x2 (* (/ (- yc y2) (- y0 y2)) (- x0 x2))))
            (set! cnt (+ cnt 1))
            (if (< tmp xl) { (set! xl tmp) })
            (if (> tmp xr) { (set! xr tmp) }) })
      (if (< xr xl) { (set! tmp xl) (set! xl xr) (set! xr tmp) })
      (set! xl (Math.floor xl))
      (set! xr (Math.floor xr))
      (if (< xl XMIN) { (set! xl XMIN) })
      (if (> xr XMAX) { (set! xr XMAX) })
      (if (and (>= cnt 2) (<= xl xr))
          {
            (set! dy 0)
            (while (and (< dy ROWSTEP) (<= (+ y dy) yb))
              {
                (Gfx.draw_line xl (+ y dy) xr (+ y dy) r g b)
                (set! dy (+ dy 1))
              })
          })
      (set! y (+ y ROWSTEP)) })))

;; ---- 每帧：变换 → 分桶 → 由远及近光栅化 ------------------------------------

(define frame_no 0)
(define fps_ms 0)
(define t_prev 0)
(define tri_drawn 0)
(define row_count 0)

(define render3d
  (lambda ()
    (define t 0) (define i 0) (define nb 0) (define off 0) (define tmp 0)
    (define nx 0.0) (define ny 0.0) (define nz 0.0) (define lit 0.0)
    (define zc 0.0) (define vis 0) (define idx 0) (define r 0) (define g 0) (define bl 0)
    (update_rot)
    (transform)
    ;; 趟 1：算每三角形深度 → 桶编号（写进 dbuf 的是桶编号），并累计桶计数
    (set! nb 0)
    (while (< nb NB) { (set_item! bcnt nb 0) (set! nb (+ nb 1)) })
    (ensure_cap dbuf num_t)
    (ensure_cap order num_t)
    (set! t 0)
    (set! vis 0)
    (while (< t num_t) {
      (set! i (* t 3))
      ;; 面法线（对象空间）用 R 旋转到视空间；R 正交，故仍是单位向量
      (set! nx (+ (* m00 (get_item nbuf i)) (+ (* m01 (get_item nbuf (+ i 1)))
                                              (* m02 (get_item nbuf (+ i 2))))))
      (set! ny (+ (* m10 (get_item nbuf i)) (+ (* m11 (get_item nbuf (+ i 1)))
                                              (* m12 (get_item nbuf (+ i 2))))))
      (set! nz (+ (* m20 (get_item nbuf i)) (+ (* m21 (get_item nbuf (+ i 1)))
                                              (* m22 (get_item nbuf (+ i 2))))))
      (set! lit (+ (* nx LIGHT_X) (+ (* ny LIGHT_Y) (* nz LIGHT_Z))))
      (set! idx -1)
      ;; 背面剔除留 0.05 的余量：正好侧对视线的面（轮廓边）也画上，避免轮廓出现 1px 缺口；
      ;; 它们深度更大，画家算法会先画，不会遮住正面
      (if (>= lit -0.05) { (set! idx 1) } { (if (== double_sided 1) { (set! idx 1) }) })
      (if (== idx 1)
          {
            (set! zc (/ (+ (get_item sbuf (+ (* (get_item tbuf i) 3) 2))
                           (+ (get_item sbuf (+ (* (get_item tbuf (+ i 1)) 3) 2))
                              (get_item sbuf (+ (* (get_item tbuf (+ i 2)) 3) 2))))
                        3.0))
            (set! idx (buckets_of zc))
            (set_item! bcnt idx (+ (get_item bcnt idx) 1))
            (set! vis (+ vis 1)) }
          {})
      ;; 不论可见与否都记下桶编号，趟 3 按它落位（不可见者记 -1）
      (set_item! dbuf t idx)
      (set! t (+ t 1)) })
    ;; 趟 2：前缀和 → 每桶起始写指针
    (set! off 0)
    (set! nb 0)
    (while (< nb NB) {
      (set_item! bpos nb off)
      (set! off (+ off (get_item bcnt nb)))
      (set! nb (+ nb 1)) })
    ;; 趟 3：按桶把三角形索引写进 order（远桶在前）
    (set! t 0)
    (while (< t num_t) {
      (set! idx (get_item dbuf t))
      (if (>= idx 0)
          { (set_item! order (get_item bpos idx) t)
            (set_item! bpos idx (+ (get_item bpos idx) 1)) }
          {})
      (set! t (+ t 1)) })
    ;; 绘制：order 已按远→近排好
    (set! tri_drawn vis)
    (set! t 0)
    (while (< t vis) {
      (set! idx (get_item order t))
      (set! i (* idx 3))
      (set! nx (+ (* m00 (get_item nbuf i)) (+ (* m01 (get_item nbuf (+ i 1)))
                                              (* m02 (get_item nbuf (+ i 2))))))
      (set! ny (+ (* m10 (get_item nbuf i)) (+ (* m11 (get_item nbuf (+ i 1)))
                                              (* m12 (get_item nbuf (+ i 2))))))
      (set! nz (+ (* m20 (get_item nbuf i)) (+ (* m21 (get_item nbuf (+ i 1)))
                                              (* m22 (get_item nbuf (+ i 2))))))
      (set! lit (+ (* nx LIGHT_X) (+ (* ny LIGHT_Y) (* nz LIGHT_Z))))
      (if (< lit 0.0) { (set! lit (- 0.0 lit)) })
      (set! lit (+ 0.18 (* 0.82 lit)))
      (set! r (Math.floor (* lit base_r)))
      (set! g (Math.floor (* lit base_g)))
      (set! bl (Math.floor (* lit base_b)))
      (draw_tri idx r g bl)
      (set! t (+ t 1)) })))

;; ---- HUD -------------------------------------------------------------------
;; 顶栏/底栏黑底 + 单行文字：顶栏左标题 + 三列统计，底栏形状说明。
;; 所有文字按墨迹盒在各自栏内垂直居中（draw_text_px 的 y = 墨迹顶）；
;; 右上角「退出」按钮由 EX 按栏高中线居中（layout_init 里 EX.set_bar_h BAR_H）。

(define ds "")

(define draw_hud
  (lambda ()
    (define maxw 0)
    {
      (Gfx.fill_rect 0 0 SW TOP_H 0 0 0)
      (Gfx.fill_rect 0 BOT_Y SW BOT_H 0 0 0)
      (Gfx.draw_text_px PM shape_name TITLE_X HUD_TY 225 235 245)
      (set! ds (String.concat "三角形 " (String.atom_to_string tri_drawn)))
      (Gfx.draw_text_px PM (clip_px ds STAT_W1) STAT_X1 HUD_TY 130 165 195)
      (set! ds (String.concat "帧 " (String.atom_to_string frame_no)))
      (Gfx.draw_text_px PM (clip_px ds STAT_W2) STAT_X2 HUD_TY 130 165 195)
      (set! ds (String.concat "绘制 " (String.atom_to_string fps_ms)))
      (Gfx.draw_text_px PM (clip_px ds STAT_W3) STAT_X3 HUD_TY 130 165 195)
      (set! maxw (max2 1 (- SW (* 2 HINT_X))))
      (Gfx.draw_text_px PM (clip_px shape_hint maxw) HINT_X HINT_TY 110 140 170)
    }))

;; ---- 主流程 ----------------------------------------------------------------

(define tick_fn
  (lambda ()
    (define t 0)
    {
      (EX.check)
      (set! t (Diag.ms))
      (Gfx.fill_rect 0 TOP_H SW (max2 1 (- BOT_Y TOP_H)) 0 0 0)
      (render3d)
      (set! frame_no (+ frame_no 1))
      (set! fps_ms (- (Diag.ms) t))
      (draw_hud)
      (EX.draw_button)
      (Gfx.refresh)
      (if (>= frame_no (* SHAPE_TICKS (+ shape 1)))
          { (set! shape (mod (+ shape 1) 3))
            (if (== shape 0) { (build_torus) })
            (if (== shape 1) { (build_icosa) })
            (if (== shape 2) { (build_mobius) }) })
    }))

;; 整屏重绘（退出确认框留下后擦残影；从后台/设置页恢复后补帧）
(define redraw
  (lambda ()
    {
      (Gfx.fill_rect 0 TOP_H SW (max2 1 (- BOT_Y TOP_H)) 0 0 0)
      (render3d)
      (draw_hud)
      (EX.draw_button)
      (Gfx.refresh)
      #t
    }))

;; 从后台/设置页恢复：字号可能变过 → 重算版面再整屏重绘
(define relayout
  (lambda ()
    {
      (layout_init)
      (redraw)
      #t
    }))

;; ---- 启动 ------------------------------------------------------------------

(init_buffers)
(init_sort_buffers)
(EX.install_with redraw)
(EX.on_resume relayout)
(build_torus)
(layout_init)
(set! _timer (System.set_interval TICK_MS tick_fn))
