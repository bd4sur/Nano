;@id=primeknots
;@title=素纽结
;@version=2027-01-01
;; ============================================================================
;; 素纽结（Prime Knots，交叉数 ≤ 8）—— 灵机应用程序
;;
;; 参照 Wikipedia《List of prime knots》（https://en.wikipedia.org/wiki/List_of_prime_knots），
;; 绘制全部交叉数不大于 8 的素纽结，共 35 个：
;;   · 交叉数 3：3_1（三叶结）
;;   · 交叉数 4：4_1（八字结）
;;   · 交叉数 5：5_1（五叶结）、5_2（三扭结）
;;   · 交叉数 6：6_1、6_2、6_3
;;   · 交叉数 7：7_1 … 7_7
;;   · 交叉数 8：8_1 … 8_21
;;
;; 几何与渲染（纯 Scheme，无 3D 硬件/本地光栅库）：
;;   · 每个纽结离线生成为平滑 3D 中心线：先由标准 DT 码/正交平面嵌入得到正交结图，
;;     再对交叉点之间的折线段做 Chaikin 角点切割（交叉点固定不动，保证交叉点坐标与
;;     拓扑不变），得到圆润连续的曲线；主体在 xy 平面，交叉处一根股线抬到 +z（上/over）、
;;     另一根压到 -z（下/under），z 向过渡用平滑余弦鼓包，其余平直段 z=0。
;;     采样按平面切线夹角（约 9°）+ 最大弦长自适应（最多 232 环），所有纽结归一化到
;;     统一尺寸并烘焙在下方 KNOTS 表中（扁平 x y z ... 列表）。
;;   · 运行时按当前选中纽结的中心线扫出圆管网格（NSIDE=18 边形截面）：
;;     顶点法线径向朝外，面法线取三顶点法线平均；画家算法按面平均视深分桶由远及近，
;;     用 Gfx.draw_triangle 填充；兰伯特漫反射 + 16 次幂高光 + 深度衰减。
;;   · 材质色沿曲线弧长做青蓝→靛紫→玫红三色平滑渐变（闭合无缝）。
;;   · 深蓝竖向渐变背景 + 中心柔光；左下角有随视角同步旋转的小 xyz 坐标系
;;     （X 红 / Y 绿 / Z 蓝，带箭头与字母）。
;;
;; 交互：
;;   · 单指拖动：水平拖动改变 yaw（绕竖轴），竖直拖动改变 pitch（俯仰，限制 ±83°）；
;;   · 点按空白：视角复位到初始 3/4 视角；
;;   · 底栏三枚按钮：上一个 / 列表 / 下一个；
;;   · 「列表」打开 7×5 素纽结选择面板（按交叉数递增顺序排列，共 35 格），点任一格切换；
;;   · 右上角「退出」与硬 A/ESC 走 app/lib/exit.scm 的统一退出确认。
;;   · 只在视角/选结/切列表变化时重绘；静止时几乎零渲染开销。
;;
;; 任意分辨率 / 任意字号（Nano-WASM-GUI 五档 320×240…960×720 均可用）：
;;   · 以 320×240 + 中号 12px 为设计基准；layout_init 现测画布尺寸与宿主语义中号字号，
;;     计算顶/底栏、三维绘图区、投影中心、结体缩放、拖拽灵敏度、按钮/列表几何与字号；
;;   · 极端字号下逐 px 收小有效 PM（下限 8），保证两栏、三个按钮与 7×5 列表都放得下。
;;   · WASM 目标启动时把单帧时间片拉满（(App.set_timeslice 1250000)），避免重建网格
;;     或一帧 3500+ 面被时间片抢占拆到多帧，拖动保持跟手。
;;
;; 诊断行（每次 layout 一条）：
;;   [primeknots] layout screen=WxH sx= sy= sc= ks= k= pmw= pm= lh= ih=
;;             bar= top= bot= boty= ex=x,y,w,h geo=cx,cy,scale,dk
;;             giz=ax,ay,rad,px list=x,y,w,h,gap btn=x,y,w,h,gap
;; 选结行（每次切换纽结一条）：
;;   [primeknots] knot <id> idx=n/35 nseg=<ring数>
;; 视角行（拖动松手/点按复位时一条）：
;;   [primeknots] view knot=<id> yaw=<弧度> pitch=<弧度> ms=<本帧毫秒>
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
(import EX "app/lib/exit.scm")    ; 硬 A/ESC / 右上角按钮 → 全局退出确认
(import BTN "app/lib/button.scm") ; 底栏三枚按钮（上一个 / 列表 / 下一个）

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
(define TITLE_X 8)                 ; 标题左缘
(define TITLE_S "素纽结")
(define TITLE_W 36)                ; 标题实测宽
(define HINT_S "拖动旋转·点按复位")
(define HINT_S_SHOWN "拖动旋转·点按复位")
(define HINT_W 0)                  ; 提示实测宽
(define HINT_TX 0)                 ; 提示左缘（右对齐到退出按钮前）
(define CUR_MAXW 0)                ; 最长 id 实测宽（版面判断用）
(define LIST_SUB_S "选择素纽结 · 共35个")
(define LIST_SUB_W 0)
(define LHINT_S "点按选择")
(define LHINT_W 0)
(define LHINT_TX 0)
(define CUR_X 0)                   ; 当前 id 文字左缘

;; 左下角 xyz 坐标系
(define GAX 27.0)                  ; 原点
(define GAY 179.0)
(define GRAD 17.0)                 ; 坐标轴长度（像素）
(define GP 9)                      ; 字母字号（像素）
(define GW 1.6)                    ; 轴线线宽（像素）

;; 底栏三枚按钮（上一个 / 列表 / 下一个）
(define BTN_PREV (BTN.new))
(define BTN_LIST (BTN.new))
(define BTN_NEXT (BTN.new))
(define BTPAD 7)                   ; 设计基准两侧内边距
(define BTH 20)                    ; 按钮高
(define BW1 56) (define BW2 44) (define BW3 56)
(define BX1 8.0) (define BX2 140.0) (define BX3 260.0)
(define BTN_Y 217)
(define BTNGAP 54)

;; 7×5 选择面板
(define LCOLS 7)
(define LROWS 5)
(define LGX 7.0)                   ; 面板左上角
(define LGY 26.0)
(define LCW 41.0)                  ; 单格宽高
(define LCH 33.0)
(define LGAP 3.0)                  ; 格间距
(define LTOTW 305.0)               ; 面板总宽高
(define LTOTH 177.0)
(define LRAD 4.0)                  ; 格圆角
(define LGX0 6)
(define LAVH 178.0)

;; 三维投影 / 拖拽
(define CX 160.0)                  ; 三维绘图区中心
(define CY 120.0)
(define SCALE 25.0)                ; 世界单位 → 像素
(define DK 0.011)                  ; 拖拽灵敏度（弧度/像素）
(define PITCH_MAX 1.45)
(define YAW0 0.62)
(define PITCH0 0.42)
(define yaw YAW0)
(define pitch PITCH0)

;; 网格参数（运行期按选中纽结的中心线重建；上限 140 环）
(define NSIDE 18)                  ; 管截面边数
(define MAX_NSEG 260)              ; 最多环数（当前数据最大 232）
(define MAX_NV (* MAX_NSEG NSIDE))
(define MAX_NF (* (* MAX_NSEG NSIDE) 2))
(define NB 32)                     ; 深度分桶数
(define Z_FAR -3.6)
(define Z_SPAN 7.2)
(define PI2 6.283185307179586)
(define PHI_B 2.0943951023931953)
(define PHI_C 4.1887902047863905)
(define LIGHT_X -0.42)             ; 视空间光照方向（左上前）
(define LIGHT_Y 0.58)
(define LIGHT_Z 0.70)
(define HX -0.229)                 ; 半角向量 normalize(L + (0,0,1))
(define HY 0.316)
(define HZ 0.920)

;; 当前选中的纽结
(define KNOT_N 0)
(define CUR_IDX 0)
(define CUR_ID "3_1")
(define CUR_CROSS 3)
(define CUR_PTS '())
(define TR 0.3)                    ; 当前管半径（世界单位）
(define SHOW_LIST 0)               ; 1 = 7×5 选择面板打开

;; ---- 弹性物理参数（能量最小化 + 阻尼） -------------------------------------
(define PH_DT 0.02)                ; 积分步长
(define PH_DAMP 0.94)              ; 每步速度阻尼（摩擦；<1 防无限振荡）
(define PH_KS 1500.0)              ; 拉伸弹簧刚度（保持边长 = PH_L0）
(define PH_KB 60.0)                ; 弯曲刚度（四阶离散弯曲能）
(define PH_KREP 120.0)             ; 非邻接节点软排斥刚度
(define PH_RCF 2.2)                ; 排斥截断半径 = PH_RCF × TR（管径防穿插）
(define PH_SKIP 3)                 ; 沿曲线相隔 ≤3 个节点的邻居不做排斥
(define GRID_G 8)                  ; 排斥空间网格每轴格数（覆盖 [-4,4]^3）
(define GRID_G2 64)
(define GRID_CELLS 512)
(define GRID_BIAS 4.0)
(define PH_SUBSTEPS 12)            ; 每拍物理子步数（控制松弛动画节奏）
(define PH_MAXSTEPS 1100)          ; 最大物理步数（兜底休眠）
(define PH_KE_STOP 0.03)           ; 动能低于此值视为已稳定
(define PH_STILL_NEED 8)           ; 连续多步低于阈值后休眠
(define NPHYS 0)                   ; 当前中心线节点数
(define PH_L0 0.2)                 ; 当前均匀边长
(define PH_RC 0.5)                 ; 当前排斥截断半径
(define PH_STEP 0)
(define PH_ACTIVE 0)
(define PH_STILL 0)
(define PH_KE 0.0)
(define PH_RC2 0.25)               ; PH_RC²
(define PH_SKIN 0.40)              ; 邻接对表外扩余量（减少重建/防漏对）
(define PH_SKIN2 0.81)
(define MAX_PAIR 4096)             ; 邻接对表容量
(define PAIR_I #null) (define PAIR_J #null)
(define NPAIR 0)

;; 物理缓冲（init_buffers 预分配；load_knot 拷贝初值）
(define PX #null) (define PY #null) (define PZ #null)
(define PVX #null) (define PVY #null) (define PVZ #null)
(define PFX #null) (define PFY #null) (define PFZ #null)
(define PH_GRID #null)
(define PH_NEXT #null)

;; 网格运行期缓冲（init_buffers 预分配；之后只 set_item!，切换纽结不分配新表）
(define VGX #null) (define VGY #null) (define VGZ #null)
(define VNX #null) (define VNY #null) (define VNZ #null)
(define FIA #null) (define FIB #null) (define FIC #null)
(define FNR #null) (define FNG #null) (define FNB #null)
(define FCR #null) (define FCG #null) (define FCB #null)
(define SBUF #null) (define FBK #null) (define BCNT #null) (define BPOS #null) (define ORDER #null)
(define CLEN #null) (define RCR #null) (define RCG #null) (define RCB #null)
(define CA #null) (define CB #null)
(define NSEG_CUR 0)
(define NV_CUR 0)
(define NF_CUR 0)
(define TOTLEN 1.0)

;; 旋转矩阵（R = Rx(pitch)·Ry(yaw)）
(define m00 1.0) (define m01 0.0) (define m02 0.0)
(define m10 0.0) (define m11 1.0) (define m12 0.0)
(define m20 0.0) (define m21 0.0) (define m22 1.0)

;; ---- 小工具 -----------------------------------------------------------------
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
(define zero_list
  (lambda (n)
    (define b (cons 0 '()))
    (define i 0)
    {
      (pop b)
      (while (< i n) { (push b 0.0) (set! i (+ i 1)) })
      b
    }))

;; ---- 版面现算 ---------------------------------------------------------------
(define layout_calc
  (lambda ()
    (define ok 1)
    (define avail 0)
    (define availlistw 0)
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
      (set! TITLE_X (u 8))

      ;; 三维绘图区：顶栏下沿到底栏上沿，留 u(4) 安全边距
      (set! CX (* SW 0.5))
      (set! CY (/ (+ (+ TOP_H BOT_Y) 0.0) 2.0))
      (set! avail (- (min2 SW (- BOT_Y TOP_H)) (* 2 (u 4))))
      (if (< avail 8) (set! avail 8) #f)
      (set! SCALE (/ (+ avail 0.0) 7.1))
      (set! DK (/ (* 0.011 240.0) (+ SH 0.0)))

      ;; 左下角 xyz 坐标系：放在绘图区左下角，四周留白避免压到底栏/左缘
      (set! GRAD (max2 10.0 (u 17)))
      (set! GAX (+ (u 10) GRAD))
      (set! GAY (- BOT_Y (+ (u 18) GRAD)))
      (if (< GAY (+ TOP_H (+ GRAD (u 4)))) (set! GAY (+ TOP_H (+ GRAD (u 4)))) #f)
      (set! GP (clampg (rnd (* PM 0.75)) 8 20))
      (set! GW (max2 1.5 (* 1.6 K)))

      ;; 顶栏文字：标题 + 当前 id/副标题 + 右侧操作提示（都在退出按钮左边）
      (set! TITLE_W (max2 1 (rnd (tw TITLE_S))))
      (set! CUR_MAXW (max2 1 (rnd (tw "8_21"))))
      (set! HINT_W (max2 1 (rnd (tw HINT_S))))
      (set! LIST_SUB_W (max2 1 (rnd (tw LIST_SUB_S))))
      (set! LHINT_W (max2 1 (rnd (tw LHINT_S))))
      (set! exl (rnd (EX.bx)))
      (set! HINT_TX (max2 0 (- (- exl (u 4)) HINT_W)))
      (set! LHINT_TX (max2 0 (- (- exl (u 4)) LHINT_W)))
      (set! CUR_X (+ (+ TITLE_X TITLE_W) (u 8)))
      (if (> (+ (+ CUR_X CUR_MAXW) (u 4)) HINT_TX) (set! ok 0) #f)
      (if (> (+ (+ CUR_X LIST_SUB_W) (u 4)) LHINT_TX) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) SW) (set! ok 0) #f)
      (if (> BAR_H SH) (set! ok 0) #f)
      (if (> (* 2 BAR_H) SH) (set! ok 0) #f)

      ;; 底栏三枚按钮：宽度按标签实测宽 + 两侧内边距；剩余空间平分到两处间隔
      (set! BTPAD (u 7))
      (set! BTH (max2 1 (min2 (- BAR_H (* 2 (u 2))) (+ LH (u 4)))))
      (set! BW1 (+ (rnd (tw "上一个")) (* 2 BTPAD)))
      (set! BW2 (+ (rnd (tw "列表")) (* 2 BTPAD)))
      (set! BW3 (+ (rnd (tw "下一个")) (* 2 BTPAD)))
      (set! BTN_Y (+ BOT_Y (Math.floor (/ (- BAR_H BTH) 2.0))))
      (set! avail (- (- SW (* 2 (u 8))) (+ BW1 (+ BW2 BW3))))
      (if (< avail 0) (set! ok 0) #f)
      (set! BTNGAP (if (< avail 0) 0 (Math.floor (/ avail 2.0))))
      (set! BX1 (u 8))
      (set! BX2 (+ (+ BX1 BW1) BTNGAP))
      (set! BX3 (+ (+ BX2 BW2) BTNGAP))
      (if (< BTH IH) (set! ok 0) #f)
      (BTN.set_rect BTN_PREV (rnd BX1) BTN_Y (rnd BW1) (rnd BTH))
      (BTN.set_rect BTN_LIST (rnd BX2) BTN_Y (rnd BW2) (rnd BTH))
      (BTN.set_rect BTN_NEXT (rnd BX3) BTN_Y (rnd BW3) (rnd BTH))
      (BTN.set_font BTN_PREV (+ 512 PM))
      (BTN.set_font BTN_LIST (+ 512 PM))
      (BTN.set_font BTN_NEXT (+ 512 PM))
      (set! LRAD (max2 2.0 (u 4)))
      (BTN.set_radius BTN_PREV (rnd (u 5)))
      (BTN.set_radius BTN_LIST (rnd (u 5)))
      (BTN.set_radius BTN_NEXT (rnd (u 5)))

      ;; 7×5 选择面板：35 格按交叉数递增顺序（3、4、5、6、7、8）
      (set! LGAP (max2 2.0 (u 3)))
      (set! LGX0 (u 6))
      (set! availlistw (- (- SW (* 2 LGX0)) (* 6 LGAP)))
      ;; 注意：6 个间隔 → 上面写法是 6*LGAP；分母 7 取整
      (set! LCW (Math.floor (/ availlistw 7.0)))
      (set! LTOTW (- (* (+ LCW LGAP) 7.0) LGAP))
      (set! LGX (Math.floor (/ (- SW LTOTW) 2.0)))
      (set! LAVH (- (- BOT_Y TOP_H) (* 2 (u 5))))
      (set! LCH (Math.floor (/ (- LAVH (* 4 LGAP)) 5.0)))
      (set! LTOTH (- (* (+ LCH LGAP) 5.0) LGAP))
      (set! LGY (+ TOP_H (Math.floor (/ (- (- BOT_Y TOP_H) LTOTH) 2.0))))
      (if (< LCW (+ (rnd (tw "8_21")) (* 2 (u 3)))) (set! ok 0) #f)
      (if (< LCH (+ IH (* 2 (u 2)))) (set! ok 0) #f)
      (if (< LTOTW (- SW (* 2 (u 4)))) #f (if (> LTOTW SW) (set! ok 0) #f))
      ok
    }))

(define diag_layout
  (lambda ()
    {
      (display "[primeknots] layout screen=") (display SW) (display "x") (display SH)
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
      (display " list=") (display (rnd LGX)) (display ",")
      (display (rnd LGY)) (display ",")
      (display (rnd LCW)) (display ",") (display (rnd LCH)) (display ",")
      (display (rnd LGAP))
      (display " btn=") (display (rnd BX1)) (display ",")
      (display (rnd BTN_Y)) (display ",")
      (display (rnd BW1)) (display ",") (display (rnd BTH)) (display ",")
      (display (rnd BTNGAP))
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

;; ---- 网格缓冲预分配 ---------------------------------------------------------
(define init_buffers
  (lambda ()
    (define i 0)
    (define tt 0.0)
    {
      (set! VGX (zero_list MAX_NV)) (set! VGY (zero_list MAX_NV)) (set! VGZ (zero_list MAX_NV))
      (set! VNX (zero_list MAX_NV)) (set! VNY (zero_list MAX_NV)) (set! VNZ (zero_list MAX_NV))
      (set! FIA (zero_list MAX_NF)) (set! FIB (zero_list MAX_NF)) (set! FIC (zero_list MAX_NF))
      (set! FNR (zero_list MAX_NF)) (set! FNG (zero_list MAX_NF)) (set! FNB (zero_list MAX_NF))
      (set! FCR (zero_list MAX_NF)) (set! FCG (zero_list MAX_NF)) (set! FCB (zero_list MAX_NF))
      (set! SBUF (zero_list (* MAX_NV 3)))
      (set! FBK (zero_list MAX_NF)) (set! ORDER (zero_list MAX_NF))
      (set! BCNT (zero_list NB)) (set! BPOS (zero_list NB))
      (set! CLEN (zero_list (+ MAX_NSEG 1)))
      (set! RCR (zero_list MAX_NSEG)) (set! RCG (zero_list MAX_NSEG)) (set! RCB (zero_list MAX_NSEG))
      (set! CA (zero_list NSIDE)) (set! CB (zero_list NSIDE))
      (set! PX (zero_list MAX_NSEG)) (set! PY (zero_list MAX_NSEG)) (set! PZ (zero_list MAX_NSEG))
      (set! PVX (zero_list MAX_NSEG)) (set! PVY (zero_list MAX_NSEG)) (set! PVZ (zero_list MAX_NSEG))
      (set! PFX (zero_list MAX_NSEG)) (set! PFY (zero_list MAX_NSEG)) (set! PFZ (zero_list MAX_NSEG))
      (set! PH_GRID (zero_list GRID_CELLS))
      (set! PH_NEXT (zero_list MAX_NSEG))
      (set! PAIR_I (zero_list MAX_PAIR)) (set! PAIR_J (zero_list MAX_PAIR))
      (set! i 0)
      (while (< i NSIDE)
        {
          (set! tt (* PI2 (/ (+ i 0.0) (+ NSIDE 0.0))))
          (set_item! CA i (Math.cos tt))
          (set_item! CB i (Math.sin tt))
          (set! i (+ i 1))
        })
      #t
    }))

;; ---- 从中心线扫出圆管网格 ---------------------------------------------------
;; 中心线来自物理缓冲 PX/PY/PZ（NPHYS 个闭合节点）；TR 为当前管半径（世界单位）。
;; 完整重建一次（顶点/法线/材质色/拓扑面表）；物理帧用 update_mesh_geometry 轻量更新。
(define build_mesh_for
  (lambda ()
    (define N 0)
    (define i 0) (define j 0) (define f 0)
    (define i2 0) (define j2 0)
    (define im 0) (define ip 0)
    (define x 0.0) (define y 0.0) (define z 0.0)
    (define x2 0.0) (define y2 0.0) (define z2 0.0)
    (define xp 0.0) (define yp 0.0) (define zp 0.0)
    (define xm 0.0) (define ym 0.0) (define zm 0.0)
    (define total 0.0) (define segl 0.0) (define sacc 0.0)
    (define tm 0.0) (define wA 0.0) (define wB 0.0) (define wC 0.0)
    (define br 0.0) (define bgg 0.0) (define bb 0.0)
    (define tx 0.0) (define ty 0.0) (define tz 0.0) (define tl 0.0)
    (define nx 0.0) (define ny 0.0) (define nz 0.0) (define nl 0.0)
    (define bx 0.0) (define by 0.0) (define bz 0.0)
    (define cv 0.0) (define sv 0.0)
    (define rx 0.0) (define ry 0.0) (define rz 0.0)
    (define vi 0) (define a 0) (define b 0) (define c 0) (define d 0)
    (define fnx 0.0) (define fny 0.0) (define fnz 0.0) (define fl 0.0)
    {
      (set! N NPHYS)
      (set! NSEG_CUR N)
      (set! NV_CUR (* N NSIDE))
      (set! NF_CUR (* (* N NSIDE) 2))

      ;; 1) 累计弦长（用于材质色沿弧长分布）
      (set! i 0) (set! sacc 0.0)
      (while (< i N)
        {
          (set_item! CLEN i sacc)
          (set! j (+ i 1))
          (if (== j N) (set! j 0) #f)
          (set! x (get_item PX i))
          (set! y (get_item PY i))
          (set! z (get_item PZ i))
          (set! x2 (get_item PX j))
          (set! y2 (get_item PY j))
          (set! z2 (get_item PZ j))
          (set! segl (Math.sqrt (+ (* (- x2 x) (- x2 x))
                                   (+ (* (- y2 y) (- y2 y)) (* (- z2 z) (- z2 z))))))
          (set! sacc (+ sacc segl))
          (set! i (+ i 1))
        })
      (set_item! CLEN N sacc)
      (set! total sacc)
      (if (< total 1e-6) (set! total 1.0) #f)
      (set! TOTLEN total)

      ;; 2) 每环材质色：青蓝 / 靛紫 / 玫红三色周期渐变
      (set! i 0)
      (while (< i N)
        {
          (set! tm (* PI2 (/ (get_item CLEN i) total)))
          (set! wA (+ 0.5 (* 0.5 (Math.cos tm))))
          (set! wB (+ 0.5 (* 0.5 (Math.cos (+ tm PHI_B)))))
          (set! wC (+ 0.5 (* 0.5 (Math.cos (+ tm PHI_C)))))
          (set_item! RCR i (/ (+ (+ (* 64.0 wA) (* 132.0 wB)) (* 255.0 wC)) 1.5))
          (set_item! RCG i (/ (+ (+ (* 218.0 wA) (* 112.0 wB)) (* 100.0 wC)) 1.5))
          (set_item! RCB i (/ (+ (+ (* 255.0 wA) (* 255.0 wB)) (* 160.0 wC)) 1.5))
          (set! i (+ i 1))
        })

      ;; 3) 顶点：中心线 + 全局参考 Z 投影出连续无接缝的截面标架
      (set! i 0)
      (while (< i N)
        {
          (set! im (- i 1))
          (if (< im 0) (set! im (- N 1)) #f)
          (set! ip (+ i 1))
          (if (>= ip N) (set! ip 0) #f)
          (set! x (get_item PX i))
          (set! y (get_item PY i))
          (set! z (get_item PZ i))
          (set! xp (get_item PX ip))
          (set! yp (get_item PY ip))
          (set! zp (get_item PZ ip))
          (set! xm (get_item PX im))
          (set! ym (get_item PY im))
          (set! zm (get_item PZ im))
          ;; 切线 T（中心差分）
          (set! tx (- xp xm)) (set! ty (- yp ym)) (set! tz (- zp zm))
          (set! tl (Math.sqrt (+ (* tx tx) (+ (* ty ty) (* tz tz)))))
          (if (< tl 1e-9) (set! tl 1.0) #f)
          (set! tx (/ tx tl)) (set! ty (/ ty tl)) (set! tz (/ tz tl))
          ;; N = normalize(Z - (Z·T)T)，Z=(0,0,1)
          (set! nx (- 0.0 (* tz tx)))
          (set! ny (- 0.0 (* tz ty)))
          (set! nz (- 1.0 (* tz tz)))
          (set! nl (Math.sqrt (+ (* nx nx) (+ (* ny ny) (* nz nz)))))
          (if (< nl 1e-9)
              { (set! nx 1.0) (set! ny 0.0) (set! nz 0.0) (set! nl 1.0) }
              #f)
          (set! nx (/ nx nl)) (set! ny (/ ny nl)) (set! nz (/ nz nl))
          ;; B = T × N
          (set! bx (- (* ty nz) (* tz ny)))
          (set! by (- (* tz nx) (* tx nz)))
          (set! bz (- (* tx ny) (* ty nx)))
          (set! j 0)
          (while (< j NSIDE)
            {
              (set! cv (get_item CA j))
              (set! sv (get_item CB j))
              (set! rx (+ (* cv nx) (* sv bx)))
              (set! ry (+ (* cv ny) (* sv by)))
              (set! rz (+ (* cv nz) (* sv bz)))
              (set! vi (+ (* i NSIDE) j))
              (set_item! VGX vi (+ x (* TR rx)))
              (set_item! VGY vi (+ y (* TR ry)))
              (set_item! VGZ vi (+ z (* TR rz)))
              (set_item! VNX vi rx) (set_item! VNY vi ry) (set_item! VNZ vi rz)
              (set! j (+ j 1))
            })
          (set! i (+ i 1))
        })

      ;; 4) 面：每个四边形拆两个三角形；法线取三顶点径向法线平均并归一化
      (set! f 0)
      (set! i 0)
      (while (< i N)
        {
          (set! i2 (+ i 1))
          (if (== i2 N) (set! i2 0) #f)
          (set! br (get_item RCR i))
          (set! bgg (get_item RCG i))
          (set! bb (get_item RCB i))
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
              (set_item! FIA f a) (set_item! FIB f b) (set_item! FIC f c)
              (set! fnx (+ (get_item VNX a) (+ (get_item VNX b) (get_item VNX c))))
              (set! fny (+ (get_item VNY a) (+ (get_item VNY b) (get_item VNY c))))
              (set! fnz (+ (get_item VNZ a) (+ (get_item VNZ b) (get_item VNZ c))))
              (set! fl (Math.sqrt (+ (* fnx fnx) (+ (* fny fny) (* fnz fnz)))))
              (if (< fl 1e-9) (set! fl 1.0) #f)
              (set_item! FNR f (/ fnx fl)) (set_item! FNG f (/ fny fl)) (set_item! FNB f (/ fnz fl))
              (set_item! FCR f br) (set_item! FCG f bgg) (set_item! FCB f bb)
              (set! f (+ f 1))

              ;; 三角形 (a,c,d)
              (set_item! FIA f a) (set_item! FIB f c) (set_item! FIC f d)
              (set! fnx (+ (get_item VNX a) (+ (get_item VNX c) (get_item VNX d))))
              (set! fny (+ (get_item VNY a) (+ (get_item VNY c) (get_item VNY d))))
              (set! fnz (+ (get_item VNZ a) (+ (get_item VNZ c) (get_item VNZ d))))
              (set! fl (Math.sqrt (+ (* fnx fnx) (+ (* fny fny) (* fnz fnz)))))
              (if (< fl 1e-9) (set! fl 1.0) #f)
              (set_item! FNR f (/ fnx fl)) (set_item! FNG f (/ fny fl)) (set_item! FNB f (/ fnz fl))
              (set_item! FCR f br) (set_item! FCG f bgg) (set_item! FCB f bb)
              (set! f (+ f 1))

              (set! j (+ j 1))
            })
          (set! i (+ i 1))
        })
      #t
    }))



;; ---- 物理帧的轻量网格更新 ---------------------------------------------------
;; 只根据物理位置更新环顶点/顶点法线/面法线；拓扑（FIA/FIB/FIC）与材质色沿用加载时的
;; 烘焙值，不重复计算 CLEN/渐变/面索引，明显降低每帧重建开销。
(define update_mesh_geometry
  (lambda ()
    (define N NPHYS)
    (define i 0) (define j 0) (define im 0) (define ip 0)
    (define f 0) (define vi 0) (define a 0) (define b 0) (define c 0)
    (define x 0.0) (define y 0.0) (define z 0.0)
    (define xp 0.0) (define yp 0.0) (define zp 0.0)
    (define xm 0.0) (define ym 0.0) (define zm 0.0)
    (define tx 0.0) (define ty 0.0) (define tz 0.0) (define tl 0.0)
    (define nx 0.0) (define ny 0.0) (define nz 0.0) (define nl 0.0)
    (define bx 0.0) (define by 0.0) (define bz 0.0)
    (define cv 0.0) (define sv 0.0)
    (define rx 0.0) (define ry 0.0) (define rz 0.0)
    (define fnx 0.0) (define fny 0.0) (define fnz 0.0) (define fl 0.0)
    {
      (set! NSEG_CUR N)
      (set! i 0)
      (while (< i N)
        {
          (set! im (- i 1))
          (if (< im 0) (set! im (- N 1)) #f)
          (set! ip (+ i 1))
          (if (>= ip N) (set! ip 0) #f)
          (set! x (get_item PX i)) (set! y (get_item PY i)) (set! z (get_item PZ i))
          (set! xp (get_item PX ip)) (set! yp (get_item PY ip)) (set! zp (get_item PZ ip))
          (set! xm (get_item PX im)) (set! ym (get_item PY im)) (set! zm (get_item PZ im))
          (set! tx (- xp xm)) (set! ty (- yp ym)) (set! tz (- zp zm))
          (set! tl (Math.sqrt (+ (* tx tx) (+ (* ty ty) (* tz tz)))))
          (if (< tl 1e-9) (set! tl 1.0) #f)
          (set! tx (/ tx tl)) (set! ty (/ ty tl)) (set! tz (/ tz tl))
          (set! nx (- 0.0 (* tz tx)))
          (set! ny (- 0.0 (* tz ty)))
          (set! nz (- 1.0 (* tz tz)))
          (set! nl (Math.sqrt (+ (* nx nx) (+ (* ny ny) (* nz nz)))))
          (if (< nl 1e-9)
              { (set! nx 1.0) (set! ny 0.0) (set! nz 0.0) (set! nl 1.0) }
              #f)
          (set! nx (/ nx nl)) (set! ny (/ ny nl)) (set! nz (/ nz nl))
          (set! bx (- (* ty nz) (* tz ny)))
          (set! by (- (* tz nx) (* tx nz)))
          (set! bz (- (* tx ny) (* ty nx)))
          (set! j 0)
          (while (< j NSIDE)
            {
              (set! cv (get_item CA j))
              (set! sv (get_item CB j))
              (set! rx (+ (* cv nx) (* sv bx)))
              (set! ry (+ (* cv ny) (* sv by)))
              (set! rz (+ (* cv nz) (* sv bz)))
              (set! vi (+ (* i NSIDE) j))
              (set_item! VGX vi (+ x (* TR rx)))
              (set_item! VGY vi (+ y (* TR ry)))
              (set_item! VGZ vi (+ z (* TR rz)))
              (set_item! VNX vi rx) (set_item! VNY vi ry) (set_item! VNZ vi rz)
              (set! j (+ j 1))
            })
          (set! i (+ i 1))
        })
      ;; 面法线：三顶点径向法线平均归一化
      (set! f 0)
      (while (< f NF_CUR)
        {
          (set! a (get_item FIA f)) (set! b (get_item FIB f)) (set! c (get_item FIC f))
          (set! fnx (+ (get_item VNX a) (+ (get_item VNX b) (get_item VNX c))))
          (set! fny (+ (get_item VNY a) (+ (get_item VNY b) (get_item VNY c))))
          (set! fnz (+ (get_item VNZ a) (+ (get_item VNZ b) (get_item VNZ c))))
          (set! fl (Math.sqrt (+ (* fnx fnx) (+ (* fny fny) (* fnz fnz)))))
          (if (< fl 1e-9) (set! fl 1.0) #f)
          (set_item! FNR f (/ fnx fl)) (set_item! FNG f (/ fny fl)) (set_item! FNB f (/ fnz fl))
          (set! f (+ f 1))
        })
      #t
    }))

;; ---- 弹性物理：能量最小化（弹簧张力 + 四阶弯曲 + 非邻接排斥）---------------
;; 力为负梯度；半隐式欧拉 + 速度阻尼（摩擦）；每步把合力/质心归零避免整体漂移。
(define phys_springs
  (lambda ()
    (define N NPHYS)
    (define xs PX) (define ys PY) (define zs PZ)
    (define fxs PFX) (define fys PFY) (define fzs PFZ)
    (define i 0) (define j 0)
    (define dx 0.0) (define dy 0.0) (define dz 0.0)
    (define dist 0.0) (define coef 0.0)
    {
      (set! i 0)
      (while (< i N)
        {
          (set! j (+ i 1))
          (if (>= j N) (set! j 0) #f)
          (set! dx (- (get_item xs j) (get_item xs i)))
          (set! dy (- (get_item ys j) (get_item ys i)))
          (set! dz (- (get_item zs j) (get_item zs i)))
          (set! dist (Math.sqrt (+ (* dx dx) (+ (* dy dy) (* dz dz)))))
          (if (< dist 1e-9) (set! dist 1e-9) #f)
          (set! coef (/ (* PH_KS (- dist PH_L0)) dist))
          (set! dx (* coef dx)) (set! dy (* coef dy)) (set! dz (* coef dz))
          (set_item! fxs i (+ (get_item fxs i) dx))
          (set_item! fys i (+ (get_item fys i) dy))
          (set_item! fzs i (+ (get_item fzs i) dz))
          (set_item! fxs j (- (get_item fxs j) dx))
          (set_item! fys j (- (get_item fys j) dy))
          (set_item! fzs j (- (get_item fzs j) dz))
          (set! i (+ i 1))
        })
      #t
    }))

(define phys_bending
  (lambda ()
    (define N NPHYS)
    (define xs PX) (define ys PY) (define zs PZ)
    (define fxs PFX) (define fys PFY) (define fzs PFZ)
    (define i 0) (define im2 0) (define im1 0) (define ip1 0) (define ip2 0)
    (define xm2 0.0) (define ym2 0.0) (define zm2 0.0)
    (define xm1 0.0) (define ym1 0.0) (define zm1 0.0)
    (define xi 0.0) (define yi 0.0) (define zi 0.0)
    (define xp1 0.0) (define yp1 0.0) (define zp1 0.0)
    (define xp2 0.0) (define yp2 0.0) (define zp2 0.0)
    (define d4x 0.0) (define d4y 0.0) (define d4z 0.0)
    {
      (set! i 0)
      (while (< i N)
        {
          (set! im2 (- i 2))
          (if (< im2 0) (set! im2 (+ im2 N)) #f)
          (if (< im2 0) (set! im2 (+ im2 N)) #f)
          (set! im1 (- i 1))
          (if (< im1 0) (set! im1 (+ im1 N)) #f)
          (set! ip1 (+ i 1))
          (if (>= ip1 N) (set! ip1 (- ip1 N)) #f)
          (set! ip2 (+ i 2))
          (if (>= ip2 N) (set! ip2 (- ip2 N)) #f)
          (if (>= ip2 N) (set! ip2 (- ip2 N)) #f)
          (set! xm2 (get_item xs im2)) (set! ym2 (get_item ys im2)) (set! zm2 (get_item zs im2))
          (set! xm1 (get_item xs im1)) (set! ym1 (get_item ys im1)) (set! zm1 (get_item zs im1))
          (set! xi (get_item xs i)) (set! yi (get_item ys i)) (set! zi (get_item zs i))
          (set! xp1 (get_item xs ip1)) (set! yp1 (get_item ys ip1)) (set! zp1 (get_item zs ip1))
          (set! xp2 (get_item xs ip2)) (set! yp2 (get_item ys ip2)) (set! zp2 (get_item zs ip2))
          (set! d4x (+ (+ (+ xm2 xp2) (* 6.0 xi)) (* -4.0 (+ xm1 xp1))))
          (set! d4y (+ (+ (+ ym2 yp2) (* 6.0 yi)) (* -4.0 (+ ym1 yp1))))
          (set! d4z (+ (+ (+ zm2 zp2) (* 6.0 zi)) (* -4.0 (+ zm1 zp1))))
          (set_item! fxs i (- (get_item fxs i) (* PH_KB d4x)))
          (set_item! fys i (- (get_item fys i) (* PH_KB d4y)))
          (set_item! fzs i (- (get_item fzs i) (* PH_KB d4z)))
          (set! i (+ i 1))
        })
      #t
    }))

(define phys_build_pairs
  (lambda ()
    (define N NPHYS)
    (define xs PX) (define ys PY) (define zs PZ)
    (define grid PH_GRID) (define nxt PH_NEXT)
    (define pii PAIR_I) (define pjj PAIR_J)
    (define i 0) (define j 0) (define head 0)
    (define xi 0.0) (define yi 0.0) (define zi 0.0)
    (define ix 0) (define iy 0) (define iz 0)
    (define cx 0) (define cy 0) (define cz 0)
    (define xlo 0) (define xhi 0) (define ylo 0) (define yhi 0) (define zlo 0) (define zhi 0)
    (define cidx 0) (define dij 0) (define cyc 0)
    (define dx 0.0) (define dy 0.0) (define dz 0.0)
    (define r2 0.0) (define np 0)
    {
      ;; 清空网格并插入全部节点
      (set! i 0)
      (while (< i GRID_CELLS) { (set_item! grid i -1) (set! i (+ i 1)) })
      (set! i 0)
      (while (< i N)
        {
          (set! ix (Math.floor (+ (get_item xs i) GRID_BIAS)))
          (if (< ix 0) (set! ix 0) #f)
          (if (>= ix GRID_G) (set! ix (- GRID_G 1)) #f)
          (set! iy (Math.floor (+ (get_item ys i) GRID_BIAS)))
          (if (< iy 0) (set! iy 0) #f)
          (if (>= iy GRID_G) (set! iy (- GRID_G 1)) #f)
          (set! iz (Math.floor (+ (get_item zs i) GRID_BIAS)))
          (if (< iz 0) (set! iz 0) #f)
          (if (>= iz GRID_G) (set! iz (- GRID_G 1)) #f)
          (set! cidx (+ (+ ix (* GRID_G iy)) (* GRID_G2 iz)))
          (set_item! nxt i (get_item grid cidx))
          (set_item! grid cidx i)
          (set! i (+ i 1))
        })
      ;; 邻域收集候选对（比 PH_RC 外扩 PH_SKIN；只存 i<j 且环间隔>PH_SKIP）
      (set! np 0)
      (set! i 0)
      (while (< i N)
        {
          (set! xi (get_item xs i)) (set! yi (get_item ys i)) (set! zi (get_item zs i))
          (set! ix (Math.floor (+ xi GRID_BIAS)))
          (if (< ix 0) (set! ix 0) #f)
          (if (>= ix GRID_G) (set! ix (- GRID_G 1)) #f)
          (set! iy (Math.floor (+ yi GRID_BIAS)))
          (if (< iy 0) (set! iy 0) #f)
          (if (>= iy GRID_G) (set! iy (- GRID_G 1)) #f)
          (set! iz (Math.floor (+ zi GRID_BIAS)))
          (if (< iz 0) (set! iz 0) #f)
          (if (>= iz GRID_G) (set! iz (- GRID_G 1)) #f)
          (set! xlo (max2 0 (- ix 1))) (set! xhi (min2 (- GRID_G 1) (+ ix 1)))
          (set! ylo (max2 0 (- iy 1))) (set! yhi (min2 (- GRID_G 1) (+ iy 1)))
          (set! zlo (max2 0 (- iz 1))) (set! zhi (min2 (- GRID_G 1) (+ iz 1)))
          (set! cz zlo)
          (while (<= cz zhi)
            {
              (set! cy ylo)
              (while (<= cy yhi)
                {
                  (set! cx xlo)
                  (while (<= cx xhi)
                    {
                      (set! cidx (+ (+ cx (* GRID_G cy)) (* GRID_G2 cz)))
                      (set! head (get_item grid cidx))
                      (while (>= head 0)
                        {
                          (set! j head)
                          (set! head (get_item nxt j))
                          (if (and (> j i) (< np MAX_PAIR))
                              {
                                (set! dij (- j i))
                                (set! cyc (min2 dij (- N dij)))
                                (if (> cyc PH_SKIP)
                                    {
                                      (set! dx (- xi (get_item xs j)))
                                      (set! dy (- yi (get_item ys j)))
                                      (set! dz (- zi (get_item zs j)))
                                      (set! r2 (+ (* dx dx) (+ (* dy dy) (* dz dz))))
                                      (if (< r2 PH_SKIN2)
                                          {
                                            (set_item! pii np i)
                                            (set_item! pjj np j)
                                            (set! np (+ np 1))
                                          }
                                          #f)
                                    }
                                    #f)
                              }
                              #f)
                        })
                      (set! cx (+ cx 1))
                    })
                  (set! cy (+ cy 1))
                })
              (set! cz (+ cz 1))
            })
          (set! i (+ i 1))
        })
      (set! NPAIR np)
      #t
    }))

(define phys_repulsion
  (lambda ()
    (define xs PX) (define ys PY) (define zs PZ)
    (define fxs PFX) (define fys PFY) (define fzs PFZ)
    (define pii PAIR_I) (define pjj PAIR_J)
    (define p 0) (define np NPAIR)
    (define i 0) (define j 0)
    (define dx 0.0) (define dy 0.0) (define dz 0.0)
    (define r2 0.0) (define r 0.0) (define coef 0.0)
    {
      (set! p 0)
      (while (< p np)
        {
          (set! i (get_item pii p))
          (set! j (get_item pjj p))
          (set! dx (- (get_item xs i) (get_item xs j)))
          (set! dy (- (get_item ys i) (get_item ys j)))
          (set! dz (- (get_item zs i) (get_item zs j)))
          (set! r2 (+ (* dx dx) (+ (* dy dy) (* dz dz))))
          (if (< r2 PH_RC2)
              (if (> r2 1e-12)
                  {
                    (set! r (Math.sqrt r2))
                    (set! coef (/ (* PH_KREP (- PH_RC r)) r))
                    (set_item! fxs i (+ (get_item fxs i) (* coef dx)))
                    (set_item! fys i (+ (get_item fys i) (* coef dy)))
                    (set_item! fzs i (+ (get_item fzs i) (* coef dz)))
                    (set_item! fxs j (- (get_item fxs j) (* coef dx)))
                    (set_item! fys j (- (get_item fys j) (* coef dy)))
                    (set_item! fzs j (- (get_item fzs j) (* coef dz)))
                  }
                  #f)
              #f)
          (set! p (+ p 1))
        })
      #t
    }))

(define phys_integrate
  (lambda ()
    (define N NPHYS)
    (define i 0)
    (define sx 0.0) (define sy 0.0) (define sz 0.0)
    (define mx 0.0) (define my 0.0) (define mz 0.0)
    (define vx 0.0) (define vy 0.0) (define vz 0.0)
    (define ke 0.0) (define vv 0.0)
    {
      ;; 合力归零（内力守恒；防止整体漂移）
      (set! sx 0.0) (set! sy 0.0) (set! sz 0.0)
      (set! i 0)
      (while (< i N)
        {
          (set! sx (+ sx (get_item PFX i)))
          (set! sy (+ sy (get_item PFY i)))
          (set! sz (+ sz (get_item PFZ i)))
          (set! i (+ i 1))
        })
      (set! mx (/ sx (+ N 0.0))) (set! my (/ sy (+ N 0.0))) (set! mz (/ sz (+ N 0.0)))
      ;; 半隐式欧拉 + 速度阻尼
      (set! i 0) (set! ke 0.0)
      (while (< i N)
        {
          (set! vx (* (+ (get_item PVX i) (* (- (get_item PFX i) mx) PH_DT)) PH_DAMP))
          (set! vy (* (+ (get_item PVY i) (* (- (get_item PFY i) my) PH_DT)) PH_DAMP))
          (set! vz (* (+ (get_item PVZ i) (* (- (get_item PFZ i) mz) PH_DT)) PH_DAMP))
          (set_item! PVX i vx) (set_item! PVY i vy) (set_item! PVZ i vz)
          (set_item! PX i (+ (get_item PX i) (* vx PH_DT)))
          (set_item! PY i (+ (get_item PY i) (* vy PH_DT)))
          (set_item! PZ i (+ (get_item PZ i) (* vz PH_DT)))
          (set! vv (+ (* vx vx) (+ (* vy vy) (* vz vz))))
          (set! ke (+ ke (* 0.5 vv)))
          (set! i (+ i 1))
        })
      ;; 质心归零（位置居中）
      (set! sx 0.0) (set! sy 0.0) (set! sz 0.0)
      (set! i 0)
      (while (< i N)
        {
          (set! sx (+ sx (get_item PX i)))
          (set! sy (+ sy (get_item PY i)))
          (set! sz (+ sz (get_item PZ i)))
          (set! i (+ i 1))
        })
      (set! mx (/ sx (+ N 0.0))) (set! my (/ sy (+ N 0.0))) (set! mz (/ sz (+ N 0.0)))
      (set! i 0)
      (while (< i N)
        {
          (set_item! PX i (- (get_item PX i) mx))
          (set_item! PY i (- (get_item PY i) my))
          (set_item! PZ i (- (get_item PZ i) mz))
          (set! i (+ i 1))
        })
      (set! PH_KE ke)
      #t
    }))

(define phys_step
  (lambda ()
    (define i 0)
    (define N NPHYS)
    {
      ;; 每步先清零受力缓存
      (set! i 0)
      (while (< i N)
        {
          (set_item! PFX i 0.0)
          (set_item! PFY i 0.0)
          (set_item! PFZ i 0.0)
          (set! i (+ i 1))
        })
      (if (and (> PH_STEP 0) (== (mod PH_STEP 8) 0))
          (phys_build_pairs)
          #f)
      (phys_springs)
      (phys_bending)
      (phys_repulsion)
      (phys_integrate)
      (set! PH_STEP (+ PH_STEP 1))
      (if (< PH_KE PH_KE_STOP)
          (set! PH_STILL (+ PH_STILL 1))
          (set! PH_STILL 0))
      (if (or (>= PH_STILL PH_STILL_NEED) (>= PH_STEP PH_MAXSTEPS))
          {
            (set! PH_ACTIVE 0)
            (display "[primeknots] relaxed knot=") (display CUR_ID)
            (display " steps=") (display PH_STEP)
            (display " ke=") (display (Math.to_fixed PH_KE 4))
            (newline)
          }
          #f)
      #t
    }))

(define physics_frame
  (lambda ()
    (define k 0)
    (define ran 0)
    {
      (while (and (< k PH_SUBSTEPS) (== PH_ACTIVE 1))
        {
          (phys_step)
          (set! k (+ k 1))
          (set! ran 1)
        })
      (if (== ran 1)
          {
            (update_mesh_geometry)
            (set! view_dirty 1)
          }
          #f)
      #t
    }))

;; ---- 旋转矩阵 / 投影 / 深度分桶 --------------------------------------------
(define update_matrix
  (lambda ()
    (define cy 0.0) (define sy 0.0) (define cp 0.0) (define sp 0.0)
    {
      (set! cy (Math.cos yaw)) (set! sy (Math.sin yaw))
      (set! cp (Math.cos pitch)) (set! sp (Math.sin pitch))
      (set! m00 cy)            (set! m01 0.0)   (set! m02 sy)
      (set! m10 (* sy sp))     (set! m11 cp)    (set! m12 (- 0.0 (* cy sp)))
      (set! m20 (- 0.0 (* sy cp))) (set! m21 sp) (set! m22 (* cy cp))
    }))

(define project_verts
  (lambda ()
    (define i 0)
    (define x 0.0) (define y 0.0) (define z 0.0)
    (define rx 0.0) (define ry 0.0) (define rz 0.0)
    (define den 0.0) (define p 0.0)
    {
      (set! i 0)
      (while (< i NV_CUR)
        {
          (set! x (get_item VGX i))
          (set! y (get_item VGY i))
          (set! z (get_item VGZ i))
          (set! rx (+ (* m00 x) (+ (* m01 y) (* m02 z))))
          (set! ry (+ (* m10 x) (+ (* m11 y) (* m12 z))))
          (set! rz (+ (* m20 x) (+ (* m21 y) (* m22 z))))
          (set! den (- 10.0 rz))
          (if (< den 1.2) (set! den 1.2) #f)
          (set! p (/ 10.0 den))
          (set_item! SBUF (* i 3) (Math.round (+ CX (* (* rx p) SCALE))))
          (set_item! SBUF (+ (* i 3) 1) (Math.round (- CY (* (* ry p) SCALE))))
          (set_item! SBUF (+ (* i 3) 2) rz)
          (set! i (+ i 1))
        })
      #t
    }))

(define bucket_faces
  (lambda ()
    (define i 0)
    (define fz 0.0)
    (define z0 0.0) (define z1 0.0) (define z2 0.0)
    (define za 0.0) (define b 0) (define vis 0)
    {
      (set! i 0)
      (while (< i NB) { (set_item! BCNT i 0) (set! i (+ i 1)) })
      (set! i 0) (set! vis 0)
      (while (< i NF_CUR)
        {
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

(define sort_faces
  (lambda ()
    (define i 0) (define nb 0) (define off 0) (define b 0)
    {
      (set! off 0) (set! nb 0)
      (while (< nb NB)
        {
          (set_item! BPOS nb off)
          (set! off (+ off (get_item BCNT nb)))
          (set! nb (+ nb 1))
        })
      (set! i 0)
      (while (< i NF_CUR)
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

;; ---- 绘制网格（画家顺序 + 兰伯特 + 高光 + 深度衰减）-----------------------
(define draw_mesh
  (lambda (vis)
    (define t 0) (define f 0)
    (define ia 0) (define ib 0) (define ic 0)
    (define x0 0.0) (define y0 0.0) (define x1 0.0) (define y1 0.0)
    (define x2 0.0) (define y2 0.0)
    (define nx 0.0) (define ny 0.0) (define nz 0.0)
    (define ndl 0.0) (define ndh 0.0) (define spec 0.0) (define lit 0.0)
    (define z0 0.0) (define z1 0.0) (define z2 0.0) (define za 0.0)
    (define dsh 0.83)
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

          (set! nx (+ (* m00 (get_item FNR f))
                      (+ (* m01 (get_item FNG f)) (* m02 (get_item FNB f)))))
          (set! ny (+ (* m10 (get_item FNR f))
                      (+ (* m11 (get_item FNG f)) (* m12 (get_item FNB f)))))
          (set! nz (+ (* m20 (get_item FNR f))
                      (+ (* m21 (get_item FNG f)) (* m22 (get_item FNB f)))))

          (set! ndl (+ (* nx LIGHT_X) (+ (* ny LIGHT_Y) (* nz LIGHT_Z))))
          (if (< ndl 0.0) (set! ndl 0.0) #f)
          (set! ndh (+ (* nx HX) (+ (* ny HY) (* nz HZ))))
          (if (< ndh 0.0) (set! ndh 0.0) #f)
          (set! spec (* ndh ndh)) (set! spec (* spec spec))
          (set! spec (* spec spec)) (set! spec (* spec spec))

          (set! z0 (get_item SBUF (+ (* ia 3) 2)))
          (set! z1 (get_item SBUF (+ (* ib 3) 2)))
          (set! z2 (get_item SBUF (+ (* ic 3) 2)))
          (set! za (/ (+ (+ z0 z1) z2) 3.0))
          (set! dsh (+ 0.80 (* 0.07 za)))
          (if (< dsh 0.55) (set! dsh 0.55) #f)
          (if (> dsh 1.05) (set! dsh 1.05) #f)

          (set! lit (+ 0.22 (* 0.78 ndl)))
          (set! cr (get_item FCR f)) (set! cg (get_item FCG f)) (set! cb (get_item FCB f))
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
    (define i 0) (define n 12) (define bh 1.0)
    (define y 0.0) (define y2 0.0)
    (define rr 0.0) (define gg 0.0) (define bb 0.0)
    {
      (set! bh (/ (+ SH 0.0) (+ n 0.0)))
      (set! i 0)
      (while (< i n)
        {
          (set! y (* i bh)) (set! y2 (* (+ i 1) bh))
          (if (== i (- n 1)) (set! y2 (+ SH 0.0)) #f)
          (set! rr (+ 5.0 (* i 0.42)))
          (set! gg (+ 9.0 (* i 0.50)))
          (set! bb (+ 20.0 (* i 0.92)))
          (Gfx.fill_rect 0 y SW (- y2 y) rr gg bb)
          (set! i (+ i 1))
        })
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
    (define off 0.0) (define lw 0.0)
    {
      (set! x1 (+ GAX (* ax GRAD)))
      (set! y1 (- GAY (* ay GRAD)))
      (Gfx.draw_line_aa_mode GAX GAY x1 y1 GW cr cg cb 1)
      (set! rl (Math.sqrt (+ (* ax ax) (* ay ay))))
      (set! off (+ (* GP 0.80) 2.0))
      (if (> rl 0.12)
          {
            (set! ux (/ ax rl)) (set! uy (/ (- 0.0 ay) rl))
            (set! hlen (max2 3.0 (u 5))) (set! hhalf (max2 2.0 (u 3)))
            (set! bx (- x1 (* ux hlen))) (set! by (- y1 (* uy hlen)))
            (set! px (- 0.0 uy)) (set! py ux)
            (Gfx.draw_line_aa_mode x1 y1
                                   (+ bx (* px hhalf)) (+ by (* py hhalf))
                                   (* GW 0.85) cr cg cb 1)
            (Gfx.draw_line_aa_mode x1 y1
                                   (- bx (* px hhalf)) (- by (* py hhalf))
                                   (* GW 0.85) cr cg cb 1)
            (set! tx (+ x1 (* ux off))) (set! ty (+ y1 (* uy off)))
          }
          { (set! tx x1) (set! ty y1) })
      (set! lw (Gfx.text_width_px GP label))
      (Gfx.draw_text_px GP label (- tx (* 0.5 lw)) (- ty (* 0.5 GP)) cr cg cb)
      #t
    }))

(define draw_gizmo
  (lambda ()
    {
      (Gfx.fill_circle_aa (Math.round GAX) (Math.round GAY)
                          (Math.round (+ GRAD (u 6))) 14 24 44 96)
      (gizmo_axis m00 m10 255 92 92 "x")
      (gizmo_axis m01 m11 96 224 128 "y")
      (gizmo_axis m02 m12 88 168 255 "z")
      (Gfx.fill_dot_aa_mode GAX GAY (max2 1.4 (* 1.1 K)) 230 238 250 1)
      #t
    }))

;; ---- 7×5 选择面板 -----------------------------------------------------------
(define draw_list
  (lambda ()
    (define i 0) (define row 0) (define col 0)
    (define x 0.0) (define y 0.0)
    (define cr 0) (define sel 0)
    (define zbr 0.0) (define zbg 0.0) (define zbb 0.0)
    (define br 0.0) (define bg 0.0) (define bb 0.0)
    (define tr 0.0) (define tg 0.0) (define tb 0.0)
    (define label "") (define lw 0.0)
    {
      (Gfx.fill_rect 0 TOP_H SW (- BOT_Y TOP_H) 6 10 20)
      (set! i 0)
      (while (< i KNOT_N)
        {
          (set! row (Math.floor (/ i 7.0)))
          (set! col (- i (* row 7.0)))
          (set! x (+ LGX (* col (+ LCW LGAP))))
          (set! y (+ LGY (* row (+ LCH LGAP))))
          (set! sel (if (== i CUR_IDX) 1 0))
          (if (== sel 1)
              {
                (set! br 52.0) (set! bg 104.0) (set! bb 154.0)
                (set! zbr 130.0) (set! zbg 190.0) (set! zbb 230.0)
                (set! tr 246.0) (set! tg 250.0) (set! tb 255.0)
              }
              {
                (set! cr (get_item (get_item KNOTS i) 1))
                (if (== cr 7)
                    { (set! br 28.0) (set! bg 42.0) (set! bb 64.0)
                      (set! zbr 74.0) (set! zbg 104.0) (set! zbb 140.0) }
                    { (if (== cr 8)
                          { (set! br 24.0) (set! bg 34.0) (set! bb 56.0)
                            (set! zbr 58.0) (set! zbg 82.0) (set! zbb 118.0) }
                          { (set! br 32.0) (set! bg 44.0) (set! bb 62.0)
                            (set! zbr 70.0) (set! zbg 94.0) (set! zbb 126.0) }) })
                (set! tr 214.0) (set! tg 228.0) (set! tb 244.0)
              })
          (Gfx.rounded_rect x y LCW LCH LRAD LRAD LRAD LRAD zbr zbg zbb 1)
          (Gfx.rounded_rect (+ x 1.0) (+ y 1.0)
                            (- LCW 2.0) (- LCH 2.0)
                            (max2 1.0 (- LRAD 1.0)) (max2 1.0 (- LRAD 1.0))
                            (max2 1.0 (- LRAD 1.0)) (max2 1.0 (- LRAD 1.0))
                            br bg bb 1)
          (set! label (get_item (get_item KNOTS i) 0))
          (set! lw (tw label))
          (Gfx.draw_text_px PM label
                             (+ x (Math.floor (/ (- LCW lw) 2.0)))
                             (+ y (Math.floor (/ (- LCH IH) 2.0)))
                             tr tg tb)
          (set! i (+ i 1))
        })
      #t
    }))

(define list_hit
  (lambda (tx ty)
    (define col 0) (define row 0) (define idx -1)
    (define x0 0.0) (define y0 0.0)
    {
      (if (and (>= tx LGX)
               (and (< tx (+ LGX LTOTW))
                    (and (>= ty LGY) (< ty (+ LGY LTOTH)))))
          {
            (set! col (Math.floor (/ (- tx LGX) (+ LCW LGAP))))
            (set! row (Math.floor (/ (- ty LGY) (+ LCH LGAP))))
            (set! x0 (+ LGX (* col (+ LCW LGAP))))
            (set! y0 (+ LGY (* row (+ LCH LGAP))))
            (if (and (< tx (+ x0 LCW)) (and (< ty (+ y0 LCH))
                                           (and (>= col 0) (< col LCOLS))))
                {
                  (set! idx (Math.round (+ (* row LCOLS) col)))
                  (if (or (< idx 0) (>= idx KNOT_N)) (set! idx -1) #f)
                }
                #f)
          }
          #f)
      idx
    }))

;; ---- HUD / 按钮 -------------------------------------------------------------
(define draw_hud
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW TOP_H 5 8 17)
      (Gfx.fill_rect 0 BOT_Y SW BOT_H 5 8 17)
      (Gfx.fill_rect 0 TOP_H SW 1 24 42 70)
      (Gfx.fill_rect 0 BOT_Y SW 1 24 42 70)
      (Gfx.draw_text_px PM TITLE_S TITLE_X HUD_TY 226 236 248)
      (if (== SHOW_LIST 1)
          {
            (Gfx.draw_text_px PM LIST_SUB_S CUR_X HUD_TY 130 165 195)
            (Gfx.draw_text_px PM LHINT_S LHINT_TX HUD_TY 110 135 165)
          }
          {
            (Gfx.draw_text_px PM CUR_ID CUR_X HUD_TY 120 210 255)
            (Gfx.draw_text_px PM HINT_S_SHOWN HINT_TX HUD_TY 118 140 168)
          })
      #t
    }))

(define draw_buttons
  (lambda ()
    {
      (BTN.draw_state BTN_PREV (BTN.armed BTN_PREV))
      (BTN.draw_state BTN_LIST (BTN.armed BTN_LIST))
      (BTN.draw_state BTN_NEXT (BTN.armed BTN_NEXT))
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
      (if (== SHOW_LIST 0)
          {
            (project_verts)
            (set! vis (bucket_faces))
            (sort_faces)
          }
          (set! vis 0))
      (draw_bg)
      (if (== SHOW_LIST 0)
          {
            (draw_mesh vis)
            (draw_gizmo)
          }
          (draw_list))
      (draw_hud)
      (draw_buttons)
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

;; ---- 选结 / 模式切换 --------------------------------------------------------
(define load_knot
  (lambda (idx)
    (define ent #null)
    (define pts '())
    (define N 0)
    (define i 0) (define j 0)
    (define x 0.0) (define y 0.0) (define z 0.0)
    (define x2 0.0) (define y2 0.0) (define z2 0.0)
    (define dx 0.0) (define dy 0.0) (define dz 0.0)
    (define dist 0.0) (define total 0.0)
    {
      (if (< idx 0) (set! idx (+ idx KNOT_N)) #f)
      (if (>= idx KNOT_N) (set! idx 0) #f)
      (set! CUR_IDX idx)
      (set! ent (get_item KNOTS idx))
      (set! CUR_ID (get_item ent 0))
      (set! CUR_CROSS (get_item ent 1))
      (set! TR (get_item ent 2))
      (set! CUR_PTS (get_item ent 3))
      ;; 把烘焙中心线拷入物理缓冲，速度/受力清零
      (set! N (Math.round (/ (+ (length CUR_PTS) 0.0) 3.0)))
      (set! NPHYS N)
      (set! i 0)
      (while (< i N)
        {
          (set! x (get_item CUR_PTS (+ (* i 3) 0)))
          (set! y (get_item CUR_PTS (+ (* i 3) 1)))
          (set! z (get_item CUR_PTS (+ (* i 3) 2)))
          (set_item! PX i x) (set_item! PY i y) (set_item! PZ i z)
          (set_item! PVX i 0.0) (set_item! PVY i 0.0) (set_item! PVZ i 0.0)
          (set_item! PFX i 0.0) (set_item! PFY i 0.0) (set_item! PFZ i 0.0)
          (set! i (+ i 1))
        })
      ;; 平均边长（弹簧静止长度）与排斥截断半径
      (set! total 0.0)
      (set! i 0)
      (while (< i N)
        {
          (set! j (+ i 1))
          (if (>= j N) (set! j 0) #f)
          (set! dx (- (get_item PX j) (get_item PX i)))
          (set! dy (- (get_item PY j) (get_item PY i)))
          (set! dz (- (get_item PZ j) (get_item PZ i)))
          (set! dist (Math.sqrt (+ (* dx dx) (+ (* dy dy) (* dz dz)))))
          (set! total (+ total dist))
          (set! i (+ i 1))
        })
      (set! PH_L0 (/ total (+ N 0.0)))
      (set! PH_RC (* PH_RCF TR))
      (set! PH_RC2 (* PH_RC PH_RC))
      (set! PH_SKIN (+ PH_RC 0.40))
      (set! PH_SKIN2 (* PH_SKIN PH_SKIN))
      (phys_build_pairs)
      (set! PH_STEP 0)
      (set! PH_STILL 0)
      (set! PH_KE 999.0)
      (set! PH_ACTIVE 1)
      (build_mesh_for)
      (set! yaw YAW0)
      (set! pitch PITCH0)
      (display "[primeknots] knot ")
      (display CUR_ID)
      (display " idx=") (display (+ idx 1)) (display "/") (display KNOT_N)
      (display " nseg=") (display NSEG_CUR)
      (display " l0=") (display (Math.to_fixed PH_L0 3))
      (newline)
      #t
    }))

(define set_list_mode
  (lambda (v)
    {
      (set! SHOW_LIST v)
      (if (== v 1)
          (BTN.set_label BTN_LIST "返回")
          (BTN.set_label BTN_LIST "列表"))
      (set! drag_on 0)
      (set! drag_moved 0)
      (set! view_dirty 1)
      #t
    }))

(define choose_knot
  (lambda (idx)
    {
      (load_knot idx)
      (if (== SHOW_LIST 1)
          (set_list_mode 0)
          (set! view_dirty 1))
      #t
    }))

(define track_buttons
  (lambda ()
    {
      (if (BTN.track BTN_PREV)
          (choose_knot (- CUR_IDX 1))
          #f)
      (if (BTN.track BTN_NEXT)
          (choose_knot (+ CUR_IDX 1))
          #f)
      (if (BTN.track BTN_LIST)
          (set_list_mode (- 1 SHOW_LIST))
          #f)
      #t
    }))

;; ---- 交互：单指拖动旋转，点按复位；列表模式点格选结 -------------------------
(define tprev 0)
(define drag_on 0)
(define drag_moved 0)
(define last_x 0.0) (define last_y 0.0)
(define acc_x 0.0) (define acc_y 0.0)
(define view_dirty 0)

(define log_view
  (lambda ()
    {
      (display "[primeknots] view knot=")
      (display CUR_ID)
      (display " yaw=")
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
      (set! pitch (- pitch (* dy DK)))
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
    (define tx 0.0) (define ty 0.0)
    (define hit -1)
    {
      (set! pressed (if (Touch.is_pressed) 1 0))
      (if (== SHOW_LIST 1)
          {
            ;; 选择面板：按下沿落在某格就立即选结并返回主视图
            (if (== pressed 1)
                {
                  (set! tx (Touch.x)) (set! ty (Touch.y))
                  (if (== tprev 0)
                      {
                        (if (Touch.take_press)
                            {
                              (set! hit (list_hit tx ty))
                              (if (>= hit 0) (choose_knot hit) #f)
                            }
                            #f)
                      }
                      #f)
                  (set! tprev 1)
                }
                {
                  (if (== tprev 1)
                      { (Touch.take_release) (set! tprev 0) }
                      { (if (Touch.take_release)
                            { (if (Touch.take_press) #f #f) }
                            #f) })
                })
          }
          {
            ;; 主视图：单指拖动旋转 / 点按复位
            (if (== pressed 1)
                {
                  (set! tx (Touch.x)) (set! ty (Touch.y))
                  (if (== tprev 0)
                      {
                        (if (Touch.take_press)
                            {
                              (set! drag_on 1)
                              (set! drag_moved 0)
                              (set! last_x tx) (set! last_y ty)
                              (set! acc_x 0.0) (set! acc_y 0.0)
                            }
                            { (set! drag_on 0) (set! drag_moved 0) })
                      }
                      #f)
                  (if (== drag_on 1)
                      {
                        (set! acc_x (+ acc_x (- tx last_x)))
                        (set! acc_y (+ acc_y (- ty last_y)))
                        (set! last_x tx) (set! last_y ty)
                        (if (== drag_moved 0)
                            (if (> (+ (Math.abs acc_x) (Math.abs acc_y)) 3.0)
                                { (set! drag_moved 1)
                                  (apply_drag acc_x acc_y)
                                  (set! acc_x 0.0) (set! acc_y 0.0) }
                                #f)
                            {
                              (apply_drag acc_x acc_y)
                              (set! acc_x 0.0) (set! acc_y 0.0)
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
                        (set! drag_on 0) (set! drag_moved 0) (set! tprev 0)
                      }
                      {
                        (if (Touch.take_release)
                            {
                              (if (Touch.take_press)
                                  { (reset_view) (log_view) }
                                  #f)
                            }
                            #f)
                      })
                })
          })
      #t
    }))

;; ---- 主循环 ----------------------------------------------------------------
(define tick
  (lambda ()
    {
      (EX.check)
      (track_buttons)
      (read_touch)
      (if (and (== PH_ACTIVE 1) (== SHOW_LIST 0))
          (physics_frame)
          #f)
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

;; ---- 按钮样式 --------------------------------------------------------------
(define init_buttons
  (lambda ()
    {
      (BTN.set_label BTN_PREV "上一个")
      (BTN.set_label BTN_LIST "列表")
      (BTN.set_label BTN_NEXT "下一个")
      (BTN.set_text_color BTN_PREV 226 236 248)
      (BTN.set_text_color BTN_LIST 226 236 248)
      (BTN.set_text_color BTN_NEXT 226 236 248)
      (BTN.set_bg BTN_PREV 34 46 64)
      (BTN.set_bg BTN_LIST 34 46 64)
      (BTN.set_bg BTN_NEXT 34 46 64)
      (BTN.set_active_bg BTN_PREV 88 146 206)
      (BTN.set_active_bg BTN_LIST 88 146 206)
      (BTN.set_active_bg BTN_NEXT 88 146 206)
      (BTN.set_border BTN_PREV 86 104 130)
      (BTN.set_border BTN_LIST 86 104 130)
      (BTN.set_border BTN_NEXT 86 104 130)
      #t
    }))

(define KNOTS
  '(
    ("3_1" 3 0.300 (0.806 0.806 0.742 0.622 0.806 0.650 0.487 0.806 0.490 0.366 0.806 0.318 0.240 0.806 0.150 0.079 0.806 0.018 -0.129 0.801 0.000 -0.335 0.761 0.000 -0.524 0.672 0.000 -0.672 0.524 0.000 -0.761 0.335 0.000 -0.801 0.129 0.000 -0.806 -0.079 -0.018 -0.806 -0.240 -0.150 -0.806 -0.366 -0.318 -0.806 -0.487 -0.490 -0.806 -0.622 -0.650 -0.806 -0.806 -0.742 -0.806 -0.991 -0.649 -0.806 -1.128 -0.487 -0.806 -1.249 -0.313 -0.806 -1.378 -0.144 -0.806 -1.543 -0.014 -0.799 -1.753 0.000 -0.757 -1.961 0.000 -0.662 -2.150 0.000 -0.508 -2.294 0.000 -0.315 -2.379 0.000 -0.106 -2.415 0.000 0.106 -2.415 0.000 0.315 -2.379 0.000 0.508 -2.294 0.000 0.662 -2.150 0.000 0.757 -1.961 0.000 0.799 -1.753 0.000 0.806 -1.543 0.014 0.806 -1.378 0.144 0.806 -1.249 0.313 0.806 -1.128 0.487 0.806 -0.991 0.649 0.806 -0.806 0.742 0.806 -0.611 0.639 0.806 -0.468 0.464 0.806 -0.338 0.278 0.806 -0.195 0.103 0.806 0.000 -0.000 0.806 0.195 -0.103 0.806 0.338 -0.278 0.806 0.468 -0.464 0.806 0.611 -0.639 0.806 0.806 -0.742 0.806 0.995 -0.646 0.806 1.133 -0.479 0.806 1.257 -0.301 0.806 1.390 -0.130 0.806 1.565 -0.007 0.787 1.780 0.000 0.698 1.976 0.000 0.546 2.130 0.000 0.358 2.238 0.000 0.154 2.311 0.000 -0.057 2.360 0.000 -0.272 2.391 0.000 -0.488 2.410 0.000 -0.705 2.417 0.000 -0.921 2.416 0.000 -1.138 2.399 0.000 -1.351 2.362 0.000 -1.559 2.301 0.000 -1.756 2.210 0.000 -1.935 2.088 0.000 -2.088 1.935 0.000 -2.210 1.756 0.000 -2.301 1.559 0.000 -2.362 1.351 0.000 -2.399 1.138 0.000 -2.416 0.921 0.000 -2.417 0.705 0.000 -2.410 0.488 0.000 -2.391 0.272 0.000 -2.360 0.057 0.000 -2.311 -0.154 0.000 -2.238 -0.358 0.000 -2.130 -0.546 0.000 -1.976 -0.698 0.000 -1.780 -0.787 0.000 -1.565 -0.806 0.007 -1.390 -0.806 0.130 -1.257 -0.806 0.301 -1.133 -0.806 0.479 -0.995 -0.806 0.646 -0.806 -0.806 0.742 -0.611 -0.806 0.639 -0.468 -0.806 0.464 -0.338 -0.806 0.278 -0.195 -0.806 0.103 0.000 -0.806 -0.000 0.195 -0.806 -0.103 0.338 -0.806 -0.278 0.468 -0.806 -0.464 0.611 -0.806 -0.639 0.806 -0.806 -0.742 0.991 -0.806 -0.649 1.128 -0.806 -0.487 1.249 -0.806 -0.313 1.378 -0.806 -0.144 1.543 -0.806 -0.014 1.753 -0.799 0.000 1.961 -0.757 0.000 2.150 -0.662 0.000 2.294 -0.508 0.000 2.379 -0.315 0.000 2.415 -0.106 0.000 2.415 0.106 0.000 2.379 0.315 0.000 2.294 0.508 0.000 2.150 0.662 0.000 1.961 0.757 0.000 1.753 0.799 0.000 1.543 0.806 0.014 1.378 0.806 0.144 1.249 0.806 0.313 1.128 0.806 0.487 0.991 0.806 0.649))
    ("4_1" 4 0.288 (0.000 1.152 -0.530 0.000 0.984 -0.427 0.000 0.864 -0.265 0.000 0.743 -0.103 0.000 0.576 -0.000 0.000 0.409 0.103 0.000 0.288 0.265 0.000 0.167 0.427 0.000 0.000 0.530 0.000 -0.167 0.427 0.000 -0.288 0.265 0.000 -0.409 0.103 0.000 -0.576 -0.000 0.000 -0.743 -0.103 0.000 -0.864 -0.265 0.000 -0.984 -0.427 0.000 -1.152 -0.530 0.000 -1.313 -0.433 0.000 -1.430 -0.279 0.000 -1.544 -0.122 0.000 -1.694 -0.005 0.025 -1.885 0.000 0.128 -2.047 0.000 0.286 -2.158 0.000 0.467 -2.227 0.000 0.656 -2.269 0.000 0.849 -2.292 0.000 1.042 -2.302 0.000 1.236 -2.301 0.000 1.428 -2.275 0.000 1.612 -2.215 0.000 1.780 -2.119 0.000 1.924 -1.990 0.000 2.039 -1.834 0.000 2.127 -1.662 0.000 2.193 -1.479 0.000 2.240 -1.291 0.000 2.272 -1.100 0.000 2.291 -0.907 0.000 2.301 -0.714 0.000 2.303 -0.520 0.000 2.297 -0.326 0.000 2.281 -0.133 0.000 2.255 0.059 0.000 2.215 0.249 0.000 2.158 0.434 0.000 2.079 0.611 0.000 1.976 0.775 0.000 1.844 0.917 0.000 1.686 1.028 0.000 1.507 1.102 0.000 1.318 1.142 0.000 1.124 1.152 0.000 0.930 1.152 0.000 0.736 1.152 0.000 0.543 1.152 0.005 0.392 1.152 0.122 0.278 1.152 0.279 0.162 1.152 0.433 0.000 1.152 0.530 -0.163 1.152 0.431 -0.281 1.152 0.275 -0.397 1.152 0.116 -0.552 1.152 0.002 -0.748 1.136 0.000 -0.931 1.068 0.000 -1.068 0.931 0.000 -1.136 0.748 0.000 -1.152 0.552 -0.002 -1.152 0.397 -0.116 -1.152 0.281 -0.275 -1.152 0.163 -0.431 -1.152 0.000 -0.530 -1.152 -0.163 -0.431 -1.152 -0.281 -0.275 -1.152 -0.397 -0.116 -1.152 -0.552 -0.002 -1.136 -0.748 0.000 -1.068 -0.931 0.000 -0.931 -1.068 0.000 -0.748 -1.136 0.000 -0.552 -1.152 0.002 -0.397 -1.152 0.116 -0.281 -1.152 0.275 -0.163 -1.152 0.431 0.000 -1.152 0.530 0.162 -1.152 0.433 0.278 -1.152 0.279 0.392 -1.152 0.122 0.542 -1.152 0.005 0.735 -1.139 0.000 0.917 -1.076 0.000 1.058 -0.946 0.000 1.132 -0.768 0.000 1.152 -0.576 0.000 1.132 -0.383 0.000 1.058 -0.206 0.000 0.917 -0.075 0.000 0.735 -0.013 0.000 0.542 0.000 -0.005 0.392 0.000 -0.122 0.278 0.000 -0.279 0.162 0.000 -0.433 0.000 0.000 -0.530 -0.167 0.000 -0.427 -0.288 0.000 -0.265 -0.409 0.000 -0.103 -0.576 0.000 0.000 -0.743 0.000 0.103 -0.864 0.000 0.265 -0.984 0.000 0.427 -1.152 0.000 0.530 -1.312 0.000 0.434 -1.428 0.000 0.281 -1.541 0.000 0.125 -1.689 0.000 0.006 -1.879 0.023 0.000 -2.042 0.122 0.000 -2.154 0.278 0.000 -2.224 0.457 0.000 -2.267 0.644 0.000 -2.290 0.835 0.000 -2.301 1.027 0.000 -2.302 1.220 0.000 -2.287 1.412 0.000 -2.248 1.600 0.000 -2.181 1.780 0.000 -2.079 1.943 0.000 -1.943 2.079 0.000 -1.780 2.181 0.000 -1.600 2.248 0.000 -1.412 2.287 0.000 -1.220 2.302 0.000 -1.027 2.301 0.000 -0.835 2.290 0.000 -0.644 2.267 0.000 -0.457 2.224 0.000 -0.278 2.154 0.000 -0.122 2.042 0.000 -0.023 1.879 0.000 0.000 1.689 -0.006 0.000 1.541 -0.125 0.000 1.428 -0.281 0.000 1.312 -0.434))
    ("5_1" 5 0.300 (1.360 0.000 0.625 1.360 0.180 0.524 1.360 0.310 0.356 1.360 0.432 0.183 1.360 0.580 0.033 1.360 0.779 -0.033 1.360 0.927 -0.183 1.360 1.050 -0.356 1.360 1.180 -0.524 1.360 1.360 -0.625 1.360 1.539 -0.524 1.360 1.669 -0.357 1.360 1.791 -0.184 1.360 1.939 -0.034 1.351 2.143 0.000 1.274 2.338 0.000 1.125 2.487 0.000 0.938 2.586 0.000 0.736 2.648 0.000 0.528 2.687 0.000 0.317 2.709 0.000 0.106 2.718 0.000 -0.106 2.718 0.000 -0.317 2.709 0.000 -0.528 2.687 0.000 -0.736 2.648 0.000 -0.938 2.586 0.000 -1.125 2.487 0.000 -1.274 2.338 0.000 -1.351 2.143 0.000 -1.360 1.939 0.034 -1.360 1.791 0.184 -1.360 1.669 0.357 -1.360 1.539 0.524 -1.360 1.360 0.625 -1.360 1.176 0.520 -1.360 1.043 0.347 -1.360 0.917 0.170 -1.360 0.759 0.021 -1.360 0.545 0.000 -1.360 0.327 0.000 -1.360 0.109 0.000 -1.360 -0.109 0.000 -1.360 -0.327 0.000 -1.360 -0.545 0.000 -1.360 -0.759 -0.021 -1.360 -0.917 -0.170 -1.360 -1.043 -0.347 -1.360 -1.176 -0.520 -1.360 -1.360 -0.625 -1.360 -1.542 -0.520 -1.360 -1.674 -0.349 -1.360 -1.800 -0.173 -1.360 -1.955 -0.024 -1.353 -2.168 0.000 -1.302 -2.378 0.000 -1.183 -2.556 0.000 -0.999 -2.669 0.000 -0.788 -2.715 0.000 -0.572 -2.715 0.000 -0.360 -2.669 0.000 -0.177 -2.556 0.000 -0.058 -2.378 0.000 -0.007 -2.168 0.000 0.000 -1.955 0.024 0.000 -1.800 0.173 0.000 -1.674 0.349 0.000 -1.542 0.520 0.000 -1.360 0.625 0.000 -1.178 0.522 0.000 -1.047 0.351 0.000 -0.922 0.176 0.000 -0.769 0.026 0.006 -0.559 0.000 0.054 -0.350 0.000 0.170 -0.170 0.000 0.350 -0.054 0.000 0.559 -0.006 0.000 0.769 0.000 -0.026 0.922 0.000 -0.176 1.047 0.000 -0.351 1.178 0.000 -0.522 1.360 0.000 -0.625 1.542 0.000 -0.520 1.674 0.000 -0.349 1.800 0.000 -0.173 1.955 0.000 -0.024 2.168 0.007 0.000 2.378 0.058 0.000 2.556 0.177 0.000 2.669 0.360 0.000 2.715 0.572 0.000 2.715 0.788 0.000 2.669 0.999 0.000 2.556 1.183 0.000 2.378 1.302 0.000 2.168 1.353 0.000 1.955 1.360 0.024 1.800 1.360 0.173 1.674 1.360 0.349 1.542 1.360 0.520 1.360 1.360 0.625 1.176 1.360 0.520 1.043 1.360 0.347 0.917 1.360 0.170 0.759 1.360 0.021 0.545 1.360 0.000 0.327 1.360 0.000 0.109 1.360 0.000 -0.109 1.360 0.000 -0.327 1.360 0.000 -0.545 1.360 0.000 -0.759 1.360 -0.021 -0.917 1.360 -0.170 -1.043 1.360 -0.347 -1.176 1.360 -0.520 -1.360 1.360 -0.625 -1.539 1.360 -0.524 -1.669 1.360 -0.357 -1.791 1.360 -0.184 -1.939 1.360 -0.034 -2.143 1.351 0.000 -2.338 1.274 0.000 -2.487 1.125 0.000 -2.586 0.938 0.000 -2.648 0.736 0.000 -2.687 0.528 0.000 -2.709 0.317 0.000 -2.718 0.106 0.000 -2.718 -0.106 0.000 -2.709 -0.317 0.000 -2.687 -0.528 0.000 -2.648 -0.736 0.000 -2.586 -0.938 0.000 -2.487 -1.125 0.000 -2.338 -1.274 0.000 -2.143 -1.351 0.000 -1.939 -1.360 0.034 -1.791 -1.360 0.184 -1.669 -1.360 0.357 -1.539 -1.360 0.524 -1.360 -1.360 0.625 -1.180 -1.360 0.524 -1.050 -1.360 0.356 -0.927 -1.360 0.183 -0.779 -1.360 0.033 -0.580 -1.360 -0.033 -0.432 -1.360 -0.183 -0.310 -1.360 -0.356 -0.180 -1.360 -0.524 0.000 -1.360 -0.625 0.182 -1.360 -0.522 0.313 -1.360 -0.351 0.438 -1.360 -0.176 0.591 -1.360 -0.026 0.801 -1.354 0.000 1.010 -1.305 0.000 1.190 -1.190 0.000 1.305 -1.010 0.000 1.354 -0.801 0.000 1.360 -0.591 0.026 1.360 -0.438 0.176 1.360 -0.313 0.351 1.360 -0.182 0.522))
    ("5_2" 5 0.296 (0.000 -1.184 -0.545 -0.156 -1.184 -0.456 -0.270 -1.184 -0.310 -0.377 -1.184 -0.160 -0.506 -1.184 -0.028 -0.679 -1.184 0.028 -0.808 -1.184 0.160 -0.915 -1.184 0.310 -1.028 -1.184 0.456 -1.184 -1.184 0.545 -1.343 -1.184 0.453 -1.458 -1.184 0.304 -1.568 -1.184 0.150 -1.703 -1.184 0.021 -1.888 -1.179 0.000 -2.071 -1.134 0.000 -2.227 -1.030 0.000 -2.325 -0.870 0.000 -2.365 -0.686 0.000 -2.365 -0.498 0.000 -2.325 -0.314 0.000 -2.227 -0.154 0.000 -2.071 -0.050 0.000 -1.888 -0.006 0.000 -1.703 0.000 -0.021 -1.568 0.000 -0.150 -1.458 0.000 -0.304 -1.343 0.000 -0.453 -1.184 0.000 -0.545 -1.028 0.000 -0.456 -0.915 0.000 -0.310 -0.808 0.000 -0.160 -0.679 0.000 -0.028 -0.506 0.000 0.028 -0.377 0.000 0.160 -0.270 0.000 0.310 -0.156 0.000 0.456 0.000 0.000 0.545 0.159 0.000 0.453 0.274 0.000 0.304 0.384 0.000 0.150 0.519 0.000 0.021 0.704 0.006 0.000 0.887 0.050 0.000 1.042 0.154 0.000 1.141 0.314 0.000 1.180 0.498 0.000 1.180 0.686 0.000 1.141 0.870 0.000 1.042 1.030 0.000 0.887 1.134 0.000 0.704 1.179 0.000 0.519 1.184 -0.021 0.384 1.184 -0.150 0.274 1.184 -0.304 0.159 1.184 -0.453 0.000 1.184 -0.545 -0.158 1.184 -0.454 -0.273 1.184 -0.306 -0.381 1.184 -0.153 -0.515 1.184 -0.023 -0.698 1.179 0.000 -0.880 1.137 0.000 -1.036 1.036 0.000 -1.137 0.880 0.000 -1.179 0.698 0.000 -1.184 0.515 0.023 -1.184 0.381 0.153 -1.184 0.273 0.306 -1.184 0.158 0.454 -1.184 0.000 0.545 -1.184 -0.156 0.456 -1.184 -0.270 0.310 -1.184 -0.377 0.160 -1.184 -0.506 0.028 -1.184 -0.679 -0.028 -1.184 -0.808 -0.160 -1.184 -0.915 -0.310 -1.184 -1.028 -0.456 -1.184 -1.184 -0.545 -1.184 -1.343 -0.453 -1.184 -1.458 -0.304 -1.184 -1.568 -0.150 -1.184 -1.703 -0.021 -1.179 -1.888 0.000 -1.134 -2.071 0.000 -1.030 -2.227 0.000 -0.870 -2.325 0.000 -0.686 -2.365 0.000 -0.498 -2.365 0.000 -0.314 -2.325 0.000 -0.154 -2.227 0.000 -0.050 -2.071 0.000 -0.006 -1.888 0.000 0.000 -1.703 0.021 0.000 -1.568 0.150 0.000 -1.458 0.304 0.000 -1.343 0.453 0.000 -1.184 0.545 0.000 -1.028 0.456 0.000 -0.915 0.310 0.000 -0.808 0.160 0.000 -0.679 0.028 0.000 -0.506 -0.028 0.000 -0.377 -0.160 0.000 -0.270 -0.310 0.000 -0.156 -0.456 0.000 0.000 -0.545 0.000 0.156 -0.456 0.000 0.270 -0.310 0.000 0.377 -0.160 0.000 0.506 -0.028 0.000 0.679 0.028 0.000 0.808 0.160 0.000 0.915 0.310 0.000 1.028 0.456 0.000 1.184 0.545 0.000 1.345 0.452 0.000 1.461 0.301 0.000 1.571 0.146 0.000 1.710 0.017 0.014 1.896 0.000 0.096 2.066 0.000 0.240 2.190 0.000 0.413 2.269 0.000 0.597 2.319 0.000 0.785 2.348 0.000 0.975 2.364 0.000 1.165 2.369 0.000 1.355 2.359 0.000 1.542 2.321 0.000 1.718 2.250 0.000 1.876 2.144 0.000 2.010 2.009 0.000 2.117 1.852 0.000 2.200 1.680 0.000 2.262 1.500 0.000 2.306 1.315 0.000 2.337 1.127 0.000 2.356 0.937 0.000 2.366 0.747 0.000 2.369 0.557 0.000 2.364 0.366 0.000 2.350 0.176 0.000 2.327 -0.013 0.000 2.291 -0.200 0.000 2.241 -0.384 0.000 2.172 -0.561 0.000 2.081 -0.728 0.000 1.964 -0.878 0.000 1.820 -1.003 0.000 1.654 -1.096 0.000 1.473 -1.154 0.000 1.285 -1.181 0.000 1.094 -1.184 0.000 0.904 -1.184 0.000 0.713 -1.184 0.000 0.525 -1.184 -0.017 0.387 -1.184 -0.146 0.276 -1.184 -0.301 0.160 -1.184 -0.452))
    ("6_1" 6 0.257 (0.513 -1.026 -0.472 0.513 -1.185 -0.370 0.513 -1.299 -0.213 0.513 -1.420 -0.061 0.515 -1.596 0.000 0.553 -1.785 0.000 0.662 -1.944 0.000 0.834 -2.030 0.000 1.026 -2.053 0.000 1.219 -2.030 0.000 1.391 -1.944 0.000 1.500 -1.785 0.000 1.538 -1.596 0.000 1.540 -1.420 0.061 1.540 -1.299 0.213 1.540 -1.185 0.370 1.540 -1.026 0.472 1.540 -0.871 0.373 1.540 -0.759 0.220 1.540 -0.643 0.070 1.540 -0.475 0.000 1.540 -0.285 0.000 1.540 -0.095 0.000 1.540 0.095 0.000 1.540 0.285 0.000 1.540 0.475 0.000 1.540 0.643 -0.070 1.540 0.759 -0.220 1.540 0.871 -0.373 1.540 1.026 -0.472 1.540 1.182 -0.373 1.540 1.295 -0.220 1.540 1.411 -0.069 1.538 1.580 0.000 1.479 1.759 0.000 1.344 1.890 0.000 1.171 1.970 0.000 0.987 2.017 0.000 0.798 2.041 0.000 0.608 2.052 0.000 0.418 2.052 0.000 0.228 2.041 0.000 0.039 2.017 0.000 -0.145 1.970 0.000 -0.317 1.890 0.000 -0.453 1.759 0.000 -0.512 1.580 0.000 -0.513 1.411 0.069 -0.513 1.295 0.220 -0.513 1.182 0.373 -0.513 1.026 0.472 -0.513 0.861 0.361 -0.513 0.740 0.194 -0.513 0.607 0.038 -0.513 0.420 -0.038 -0.513 0.286 -0.194 -0.513 0.166 -0.361 -0.513 0.000 -0.472 -0.513 -0.166 -0.361 -0.513 -0.286 -0.194 -0.513 -0.420 -0.038 -0.513 -0.607 0.038 -0.513 -0.740 0.194 -0.513 -0.861 0.361 -0.513 -1.026 0.472 -0.513 -1.185 0.369 -0.513 -1.301 0.211 -0.513 -1.422 0.058 -0.517 -1.601 0.000 -0.589 -1.780 0.000 -0.736 -1.907 0.000 -0.916 -1.981 0.000 -1.107 -2.024 0.000 -1.302 -2.045 0.000 -1.497 -2.053 0.000 -1.692 -2.044 0.000 -1.883 -2.001 0.000 -2.059 -1.917 0.000 -2.210 -1.793 0.000 -2.328 -1.639 0.000 -2.417 -1.464 0.000 -2.479 -1.279 0.000 -2.522 -1.088 0.000 -2.548 -0.895 0.000 -2.562 -0.700 0.000 -2.566 -0.504 0.000 -2.561 -0.309 0.000 -2.546 -0.114 0.000 -2.518 0.080 0.000 -2.474 0.270 0.000 -2.410 0.455 0.000 -2.319 0.627 0.000 -2.197 0.780 0.000 -2.043 0.900 0.000 -1.865 0.980 0.000 -1.674 1.019 0.000 -1.479 1.026 0.000 -1.283 1.026 0.000 -1.088 1.026 0.000 -0.909 1.026 -0.058 -0.787 1.026 -0.211 -0.672 1.026 -0.369 -0.513 1.026 -0.472 -0.358 1.026 -0.373 -0.246 1.026 -0.220 -0.129 1.026 -0.070 0.039 1.026 0.000 0.228 1.026 0.000 0.418 1.026 0.000 0.608 1.026 0.000 0.798 1.026 0.000 0.988 1.026 0.000 1.156 1.026 0.070 1.272 1.026 0.220 1.384 1.026 0.373 1.540 1.026 0.472 1.695 1.026 0.373 1.808 1.026 0.220 1.924 1.026 0.069 2.093 1.025 0.000 2.272 0.966 0.000 2.404 0.830 0.000 2.484 0.658 0.000 2.530 0.474 0.000 2.555 0.285 0.000 2.565 0.095 0.000 2.565 -0.095 0.000 2.555 -0.285 0.000 2.530 -0.474 0.000 2.484 -0.658 0.000 2.404 -0.830 0.000 2.272 -0.966 0.000 2.093 -1.025 0.000 1.924 -1.026 -0.069 1.808 -1.026 -0.220 1.695 -1.026 -0.373 1.540 -1.026 -0.472 1.374 -1.026 -0.361 1.254 -1.026 -0.194 1.120 -1.026 -0.038 0.933 -1.026 0.038 0.799 -1.026 0.194 0.679 -1.026 0.361 0.513 -1.026 0.472 0.348 -1.026 0.361 0.227 -1.026 0.194 0.094 -1.026 0.038 -0.094 -1.026 -0.038 -0.227 -1.026 -0.194 -0.348 -1.026 -0.361 -0.513 -1.026 -0.472 -0.671 -1.026 -0.370 -0.786 -1.026 -0.213 -0.906 -1.026 -0.061 -1.083 -1.025 0.000 -1.272 -0.987 0.000 -1.430 -0.878 0.000 -1.517 -0.706 0.000 -1.540 -0.513 0.000 -1.517 -0.321 0.000 -1.430 -0.149 0.000 -1.272 -0.040 0.000 -1.083 -0.002 0.000 -0.906 0.000 0.061 -0.786 0.000 0.213 -0.671 0.000 0.370 -0.513 0.000 0.472 -0.358 0.000 0.373 -0.246 0.000 0.221 -0.130 0.000 0.071 0.037 -0.001 0.000 0.224 -0.032 0.000 0.385 -0.128 0.000 0.481 -0.289 0.000 0.513 -0.476 0.000 0.513 -0.643 -0.071 0.513 -0.759 -0.221 0.513 -0.871 -0.373))
    ("6_2" 6 0.300 (0.000 -1.360 0.625 0.000 -1.180 0.524 0.000 -1.050 0.356 0.000 -0.927 0.183 0.000 -0.779 0.033 0.000 -0.580 -0.033 0.000 -0.432 -0.183 0.000 -0.310 -0.356 0.000 -0.180 -0.524 0.000 0.000 -0.625 0.000 0.180 -0.524 0.000 0.310 -0.356 0.000 0.432 -0.183 0.000 0.580 -0.033 0.000 0.779 0.033 0.000 0.927 0.183 0.000 1.050 0.356 0.000 1.180 0.524 0.000 1.360 0.625 0.000 1.542 0.520 0.000 1.674 0.349 0.000 1.800 0.173 0.000 1.955 0.024 -0.007 2.168 0.000 -0.058 2.378 0.000 -0.177 2.556 0.000 -0.360 2.669 0.000 -0.572 2.715 0.000 -0.788 2.715 0.000 -0.999 2.669 0.000 -1.183 2.556 0.000 -1.302 2.378 0.000 -1.353 2.168 0.000 -1.360 1.955 -0.024 -1.360 1.800 -0.173 -1.360 1.674 -0.349 -1.360 1.542 -0.520 -1.360 1.360 -0.625 -1.360 1.178 -0.522 -1.360 1.047 -0.351 -1.360 0.922 -0.176 -1.360 0.769 -0.026 -1.354 0.559 0.000 -1.305 0.350 0.000 -1.190 0.170 0.000 -1.010 0.054 0.000 -0.801 0.006 0.000 -0.591 0.000 0.026 -0.438 0.000 0.176 -0.313 0.000 0.351 -0.182 0.000 0.522 0.000 0.000 0.625 0.180 0.000 0.524 0.310 0.000 0.356 0.432 0.000 0.183 0.580 0.000 0.033 0.779 0.000 -0.033 0.927 0.000 -0.183 1.050 0.000 -0.356 1.180 0.000 -0.524 1.360 0.000 -0.625 1.542 0.000 -0.520 1.674 0.000 -0.349 1.800 0.000 -0.173 1.955 0.000 -0.024 2.168 -0.007 0.000 2.378 -0.058 0.000 2.556 -0.177 0.000 2.669 -0.360 0.000 2.715 -0.572 0.000 2.715 -0.788 0.000 2.669 -0.999 0.000 2.556 -1.183 0.000 2.378 -1.302 0.000 2.168 -1.353 0.000 1.955 -1.360 0.024 1.800 -1.360 0.173 1.674 -1.360 0.349 1.542 -1.360 0.520 1.360 -1.360 0.625 1.180 -1.360 0.524 1.050 -1.360 0.356 0.927 -1.360 0.183 0.779 -1.360 0.033 0.580 -1.360 -0.033 0.432 -1.360 -0.183 0.310 -1.360 -0.356 0.180 -1.360 -0.524 0.000 -1.360 -0.625 -0.187 -1.360 -0.515 -0.323 -1.360 -0.337 -0.454 -1.360 -0.156 -0.621 -1.360 -0.012 -0.844 -1.360 0.000 -1.067 -1.360 0.000 -1.291 -1.360 0.000 -1.515 -1.355 0.000 -1.737 -1.329 0.000 -1.954 -1.275 0.000 -2.159 -1.186 0.000 -2.341 -1.056 0.000 -2.489 -0.889 0.000 -2.597 -0.694 0.000 -2.667 -0.482 0.000 -2.705 -0.261 0.000 -2.719 -0.038 0.000 -2.716 0.186 0.000 -2.701 0.409 0.000 -2.671 0.630 0.000 -2.618 0.848 0.000 -2.531 1.054 0.000 -2.395 1.230 0.000 -2.201 1.338 0.000 -1.981 1.360 0.012 -1.813 1.360 0.156 -1.682 1.360 0.337 -1.547 1.360 0.515 -1.360 1.360 0.625 -1.180 1.360 0.524 -1.050 1.360 0.356 -0.927 1.360 0.183 -0.779 1.360 0.033 -0.580 1.360 -0.033 -0.432 1.360 -0.183 -0.310 1.360 -0.356 -0.180 1.360 -0.524 0.000 1.360 -0.625 0.182 1.360 -0.522 0.313 1.360 -0.351 0.438 1.360 -0.176 0.591 1.360 -0.026 0.801 1.354 0.000 1.010 1.305 0.000 1.190 1.190 0.000 1.305 1.010 0.000 1.354 0.801 0.000 1.360 0.591 0.026 1.360 0.438 0.176 1.360 0.313 0.351 1.360 0.182 0.522 1.360 0.000 0.625 1.360 -0.180 0.524 1.360 -0.310 0.356 1.360 -0.432 0.183 1.360 -0.580 0.033 1.360 -0.779 -0.033 1.360 -0.927 -0.183 1.360 -1.050 -0.356 1.360 -1.180 -0.524 1.360 -1.360 -0.625 1.360 -1.542 -0.520 1.360 -1.674 -0.349 1.360 -1.800 -0.173 1.360 -1.955 -0.024 1.353 -2.168 0.000 1.302 -2.378 0.000 1.183 -2.556 0.000 0.999 -2.669 0.000 0.788 -2.715 0.000 0.572 -2.715 0.000 0.360 -2.669 0.000 0.177 -2.556 0.000 0.058 -2.378 0.000 0.007 -2.168 0.000 0.000 -1.955 0.024 0.000 -1.800 0.173 0.000 -1.674 0.349 0.000 -1.542 0.520))
    ("6_3" 6 0.232 (-1.393 0.464 -0.427 -1.393 0.607 -0.335 -1.393 0.711 -0.193 -1.393 0.820 -0.055 -1.391 0.979 0.000 -1.357 1.151 0.000 -1.258 1.294 0.000 -1.102 1.372 0.000 -0.928 1.393 0.000 -0.754 1.372 0.000 -0.599 1.294 0.000 -0.500 1.151 0.000 -0.466 0.979 0.000 -0.464 0.820 0.055 -0.464 0.711 0.193 -0.464 0.607 0.335 -0.464 0.464 0.427 -0.464 0.314 0.326 -0.464 0.206 0.175 -0.464 0.085 0.034 -0.464 -0.085 -0.034 -0.464 -0.206 -0.175 -0.464 -0.314 -0.326 -0.464 -0.464 -0.427 -0.464 -0.608 -0.333 -0.464 -0.713 -0.190 -0.464 -0.823 -0.052 -0.464 -0.985 0.000 -0.464 -1.163 0.000 -0.464 -1.340 0.000 -0.460 -1.517 0.000 -0.435 -1.692 0.000 -0.383 -1.861 0.000 -0.296 -2.015 0.000 -0.172 -2.142 0.000 -0.021 -2.232 0.000 0.147 -2.288 0.000 0.322 -2.315 0.000 0.499 -2.321 0.000 0.676 -2.314 0.000 0.853 -2.295 0.000 1.026 -2.257 0.000 1.189 -2.190 0.000 1.323 -2.076 0.000 1.389 -1.914 0.000 1.393 -1.751 0.052 1.393 -1.641 0.190 1.393 -1.537 0.333 1.393 -1.393 0.427 1.393 -1.243 0.326 1.393 -1.134 0.175 1.393 -1.013 0.034 1.393 -0.844 -0.034 1.393 -0.723 -0.175 1.393 -0.614 -0.326 1.393 -0.464 -0.427 1.393 -0.318 -0.330 1.393 -0.211 -0.183 1.393 -0.096 -0.044 1.393 0.074 0.000 1.393 0.255 0.000 1.393 0.437 0.000 1.393 0.618 0.000 1.393 0.800 0.000 1.392 0.981 0.000 1.378 1.162 0.000 1.345 1.340 0.000 1.288 1.512 0.000 1.205 1.673 0.000 1.097 1.819 0.000 0.966 1.944 0.000 0.817 2.048 0.000 0.656 2.130 0.000 0.486 2.195 0.000 0.311 2.243 0.000 0.133 2.278 0.000 -0.047 2.301 0.000 -0.228 2.315 0.000 -0.409 2.321 0.000 -0.590 2.320 0.000 -0.772 2.314 0.000 -0.953 2.302 0.000 -1.133 2.284 0.000 -1.313 2.257 0.000 -1.490 2.219 0.000 -1.664 2.169 0.000 -1.833 2.101 0.000 -1.990 2.011 0.000 -2.129 1.894 0.000 -2.235 1.748 0.000 -2.300 1.580 0.000 -2.321 1.400 0.000 -2.317 1.218 0.000 -2.300 1.038 0.000 -2.265 0.860 0.000 -2.202 0.690 0.000 -2.092 0.547 0.000 -1.930 0.470 0.000 -1.761 0.464 0.044 -1.646 0.464 0.183 -1.539 0.464 0.330 -1.393 0.464 0.427 -1.243 0.464 0.326 -1.134 0.464 0.175 -1.013 0.464 0.034 -0.844 0.464 -0.034 -0.723 0.464 -0.175 -0.614 0.464 -0.326 -0.464 0.464 -0.427 -0.314 0.464 -0.326 -0.205 0.464 -0.174 -0.083 0.464 -0.033 0.096 0.459 0.000 0.274 0.404 0.000 0.404 0.274 0.000 0.459 0.096 0.000 0.464 -0.083 0.033 0.464 -0.205 0.174 0.464 -0.314 0.326 0.464 -0.464 0.427 0.464 -0.614 0.326 0.464 -0.724 0.174 0.464 -0.845 0.033 0.470 -1.024 0.000 0.524 -1.202 0.000 0.655 -1.333 0.000 0.832 -1.387 0.000 1.011 -1.393 -0.033 1.133 -1.393 -0.174 1.242 -1.393 -0.326 1.393 -1.393 -0.427 1.536 -1.393 -0.335 1.639 -1.393 -0.193 1.748 -1.393 -0.055 1.908 -1.391 0.000 2.079 -1.357 0.000 2.222 -1.258 0.000 2.301 -1.102 0.000 2.321 -0.928 0.000 2.301 -0.754 0.000 2.222 -0.599 0.000 2.079 -0.500 0.000 1.908 -0.466 0.000 1.748 -0.464 0.055 1.639 -0.464 0.193 1.536 -0.464 0.335 1.393 -0.464 0.427 1.243 -0.464 0.326 1.134 -0.464 0.175 1.013 -0.464 0.034 0.844 -0.464 -0.034 0.723 -0.464 -0.175 0.614 -0.464 -0.326 0.464 -0.464 -0.427 0.314 -0.464 -0.326 0.206 -0.464 -0.175 0.085 -0.464 -0.034 -0.085 -0.464 0.034 -0.206 -0.464 0.175 -0.314 -0.464 0.326 -0.464 -0.464 0.427 -0.614 -0.464 0.326 -0.724 -0.464 0.174 -0.845 -0.464 0.033 -1.024 -0.459 0.000 -1.202 -0.404 0.000 -1.333 -0.274 0.000 -1.387 -0.096 0.000 -1.393 0.083 -0.033 -1.393 0.205 -0.174 -1.393 0.314 -0.326))
    ("7_1" 7 0.227 (-1.817 1.363 0.418 -1.817 1.226 0.330 -1.817 1.126 0.195 -1.817 1.023 0.062 -1.817 0.875 0.000 -1.817 0.706 0.000 -1.817 0.538 0.000 -1.817 0.370 0.000 -1.817 0.202 0.000 -1.817 0.034 0.000 -1.817 -0.115 -0.062 -1.817 -0.217 -0.195 -1.817 -0.317 -0.330 -1.817 -0.454 -0.418 -1.817 -0.594 -0.327 -1.817 -0.696 -0.189 -1.817 -0.802 -0.054 -1.816 -0.958 0.000 -1.782 -1.126 0.000 -1.686 -1.266 0.000 -1.533 -1.343 0.000 -1.363 -1.363 0.000 -1.193 -1.343 0.000 -1.040 -1.266 0.000 -0.944 -1.126 0.000 -0.910 -0.958 0.000 -0.909 -0.802 0.054 -0.909 -0.696 0.189 -0.909 -0.594 0.327 -0.909 -0.454 0.418 -0.909 -0.314 0.327 -0.909 -0.213 0.189 -0.909 -0.106 0.054 -0.907 0.050 0.000 -0.874 0.218 0.000 -0.777 0.358 0.000 -0.625 0.434 0.000 -0.454 0.454 0.000 -0.284 0.434 0.000 -0.132 0.358 0.000 -0.035 0.218 0.000 -0.001 0.050 0.000 0.000 -0.106 -0.054 0.000 -0.213 -0.189 0.000 -0.314 -0.327 0.000 -0.454 -0.418 0.000 -0.592 -0.331 0.000 -0.691 -0.195 0.000 -0.794 -0.063 0.001 -0.942 0.000 0.028 -1.107 0.000 0.114 -1.249 0.000 0.256 -1.335 0.000 0.421 -1.362 0.000 0.569 -1.363 0.063 0.672 -1.363 0.195 0.771 -1.363 0.331 0.909 -1.363 0.418 1.055 -1.363 0.319 1.162 -1.363 0.172 1.280 -1.363 0.034 1.446 -1.363 -0.034 1.564 -1.363 -0.172 1.671 -1.363 -0.319 1.817 -1.363 -0.418 1.959 -1.363 -0.325 2.062 -1.363 -0.184 2.172 -1.363 -0.048 2.333 -1.356 0.000 2.481 -1.267 0.000 2.574 -1.120 0.000 2.633 -0.956 0.000 2.671 -0.785 0.000 2.696 -0.612 0.000 2.712 -0.437 0.000 2.721 -0.262 0.000 2.726 -0.088 0.000 2.726 0.088 0.000 2.721 0.262 0.000 2.712 0.437 0.000 2.696 0.612 0.000 2.671 0.785 0.000 2.633 0.956 0.000 2.574 1.120 0.000 2.481 1.267 0.000 2.333 1.356 0.000 2.172 1.363 0.048 2.062 1.363 0.184 1.959 1.363 0.325 1.817 1.363 0.418 1.676 1.363 0.326 1.574 1.363 0.185 1.465 1.363 0.050 1.305 1.363 0.000 1.131 1.363 0.000 0.957 1.363 0.000 0.783 1.363 0.000 0.609 1.363 0.000 0.435 1.363 0.000 0.261 1.363 0.000 0.087 1.363 0.000 -0.087 1.363 0.000 -0.261 1.363 0.000 -0.435 1.363 0.000 -0.609 1.363 0.000 -0.783 1.363 0.000 -0.957 1.363 0.000 -1.131 1.363 0.000 -1.305 1.363 0.000 -1.465 1.363 -0.050 -1.574 1.363 -0.185 -1.676 1.363 -0.326 -1.817 1.363 -0.418 -1.961 1.363 -0.324 -2.064 1.363 -0.181 -2.176 1.363 -0.044 -2.341 1.357 0.000 -2.500 1.284 0.000 -2.607 1.146 0.000 -2.670 0.981 0.000 -2.704 0.807 0.000 -2.721 0.631 0.000 -2.726 0.454 0.000 -2.721 0.278 0.000 -2.704 0.101 0.000 -2.670 -0.072 0.000 -2.607 -0.237 0.000 -2.500 -0.376 0.000 -2.341 -0.449 0.000 -2.176 -0.454 0.044 -2.064 -0.454 0.181 -1.961 -0.454 0.324 -1.817 -0.454 0.418 -1.671 -0.454 0.319 -1.564 -0.454 0.172 -1.446 -0.454 0.034 -1.280 -0.454 -0.034 -1.162 -0.454 -0.172 -1.055 -0.454 -0.319 -0.909 -0.454 -0.418 -0.762 -0.454 -0.319 -0.655 -0.454 -0.172 -0.537 -0.454 -0.034 -0.371 -0.454 0.034 -0.253 -0.454 0.172 -0.147 -0.454 0.319 0.000 -0.454 0.418 0.137 -0.454 0.331 0.237 -0.454 0.195 0.339 -0.454 0.063 0.487 -0.455 0.000 0.652 -0.483 0.000 0.795 -0.568 0.000 0.881 -0.711 0.000 0.908 -0.876 0.000 0.909 -1.024 -0.063 0.909 -1.126 -0.195 0.909 -1.226 -0.331 0.909 -1.363 -0.418 0.909 -1.503 -0.327 0.909 -1.604 -0.189 0.909 -1.711 -0.054 0.910 -1.867 0.000 0.944 -2.035 0.000 1.040 -2.175 0.000 1.193 -2.252 0.000 1.363 -2.272 0.000 1.533 -2.252 0.000 1.686 -2.175 0.000 1.782 -2.035 0.000 1.816 -1.867 0.000 1.817 -1.711 0.054 1.817 -1.604 0.189 1.817 -1.503 0.327 1.817 -1.363 0.418 1.817 -1.223 0.328 1.817 -1.122 0.189 1.817 -1.015 0.054 1.817 -0.859 0.000 1.817 -0.687 0.000 1.817 -0.516 0.000 1.817 -0.344 0.000 1.817 -0.172 0.000 1.817 -0.000 0.000 1.817 0.172 0.000 1.817 0.344 0.000 1.817 0.516 0.000 1.817 0.687 0.000 1.817 0.859 0.000 1.817 1.015 -0.054 1.817 1.122 -0.189 1.817 1.223 -0.328 1.817 1.363 -0.418 1.817 1.505 -0.325 1.817 1.607 -0.184 1.817 1.717 -0.049 1.809 1.877 0.000 1.707 2.014 0.000 1.554 2.098 0.000 1.388 2.152 0.000 1.218 2.189 0.000 1.045 2.217 0.000 0.872 2.236 0.000 0.698 2.251 0.000 0.524 2.261 0.000 0.349 2.267 0.000 0.175 2.271 0.000 0.000 2.272 0.000 -0.175 2.271 0.000 -0.349 2.267 0.000 -0.524 2.261 0.000 -0.698 2.251 0.000 -0.872 2.236 0.000 -1.045 2.217 0.000 -1.218 2.189 0.000 -1.388 2.152 0.000 -1.554 2.098 0.000 -1.707 2.014 0.000 -1.809 1.877 0.000 -1.817 1.717 0.049 -1.817 1.607 0.184 -1.817 1.505 0.325))
    ("7_2" 7 0.227 (1.817 1.363 0.418 1.817 1.217 0.320 1.817 1.110 0.172 1.817 0.992 0.034 1.817 0.819 0.000 1.817 0.637 0.000 1.817 0.455 0.000 1.817 0.273 0.000 1.817 0.091 0.000 1.817 -0.091 0.000 1.817 -0.273 0.000 1.817 -0.455 0.000 1.817 -0.637 0.000 1.817 -0.819 0.000 1.817 -0.992 -0.034 1.817 -1.110 -0.172 1.817 -1.217 -0.320 1.817 -1.363 -0.418 1.817 -1.510 -0.319 1.817 -1.617 -0.170 1.817 -1.737 -0.032 1.812 -1.913 0.000 1.758 -2.087 0.000 1.629 -2.214 0.000 1.455 -2.267 0.000 1.272 -2.267 0.000 1.097 -2.214 0.000 0.968 -2.087 0.000 0.914 -1.913 0.000 0.909 -1.737 0.032 0.909 -1.617 0.170 0.909 -1.510 0.319 0.909 -1.363 0.418 0.909 -1.217 0.321 0.909 -1.112 0.174 0.909 -0.995 0.037 0.909 -0.824 0.000 0.909 -0.643 0.000 0.909 -0.463 0.000 0.900 -0.282 0.000 0.867 -0.105 0.000 0.801 0.063 0.000 0.698 0.211 0.000 0.558 0.324 0.000 0.394 0.399 0.000 0.218 0.439 0.000 0.038 0.454 0.000 -0.143 0.451 0.000 -0.323 0.437 0.000 -0.501 0.405 0.000 -0.671 0.346 0.000 -0.818 0.242 0.000 -0.900 0.084 0.000 -0.909 -0.087 -0.037 -0.909 -0.203 -0.174 -0.909 -0.309 -0.321 -0.909 -0.454 -0.418 -0.909 -0.601 -0.319 -0.909 -0.708 -0.170 -0.909 -0.828 -0.032 -0.903 -1.003 0.000 -0.850 -1.177 0.000 -0.722 -1.304 0.000 -0.548 -1.358 0.000 -0.373 -1.363 0.032 -0.254 -1.363 0.170 -0.147 -1.363 0.319 0.000 -1.363 0.418 0.147 -1.363 0.319 0.253 -1.363 0.172 0.371 -1.363 0.034 0.537 -1.363 -0.034 0.655 -1.363 -0.172 0.762 -1.363 -0.319 0.909 -1.363 -0.418 1.055 -1.363 -0.319 1.162 -1.363 -0.172 1.280 -1.363 -0.034 1.446 -1.363 0.034 1.564 -1.363 0.172 1.671 -1.363 0.319 1.817 -1.363 0.418 1.964 -1.363 0.320 2.071 -1.363 0.172 2.189 -1.363 0.034 2.361 -1.348 0.000 2.504 -1.239 0.000 2.591 -1.080 0.000 2.646 -0.906 0.000 2.680 -0.727 0.000 2.703 -0.546 0.000 2.717 -0.364 0.000 2.724 -0.182 0.000 2.726 -0.000 0.000 2.724 0.182 0.000 2.717 0.364 0.000 2.703 0.546 0.000 2.680 0.727 0.000 2.646 0.906 0.000 2.591 1.080 0.000 2.504 1.239 0.000 2.361 1.348 0.000 2.189 1.363 -0.034 2.071 1.363 -0.172 1.964 1.363 -0.320 1.817 1.363 -0.418 1.671 1.363 -0.320 1.565 1.363 -0.172 1.447 1.363 -0.035 1.273 1.363 0.000 1.092 1.363 0.000 0.910 1.363 0.000 0.728 1.363 0.000 0.546 1.363 0.000 0.364 1.363 0.000 0.182 1.363 0.000 -0.000 1.363 0.000 -0.182 1.363 0.000 -0.364 1.363 0.000 -0.546 1.363 0.000 -0.728 1.363 0.000 -0.910 1.363 0.000 -1.092 1.363 0.000 -1.273 1.363 0.000 -1.447 1.363 0.035 -1.565 1.363 0.172 -1.671 1.363 0.320 -1.817 1.363 0.418 -1.966 1.363 0.316 -2.075 1.363 0.165 -2.198 1.363 0.027 -2.377 1.349 0.000 -2.533 1.252 0.000 -2.631 1.095 0.000 -2.685 0.917 0.000 -2.713 0.733 0.000 -2.725 0.547 0.000 -2.725 0.361 0.000 -2.713 0.175 0.000 -2.685 -0.009 0.000 -2.631 -0.186 0.000 -2.533 -0.344 0.000 -2.377 -0.440 0.000 -2.198 -0.454 -0.027 -2.075 -0.454 -0.165 -1.966 -0.454 -0.316 -1.817 -0.454 -0.418 -1.671 -0.454 -0.319 -1.564 -0.454 -0.172 -1.446 -0.454 -0.034 -1.280 -0.454 0.034 -1.162 -0.454 0.172 -1.055 -0.454 0.319 -0.909 -0.454 0.418 -0.762 -0.454 0.319 -0.655 -0.454 0.170 -0.536 -0.454 0.032 -0.360 -0.460 0.000 -0.186 -0.513 0.000 -0.059 -0.641 0.000 -0.005 -0.815 0.000 0.000 -0.990 -0.032 0.000 -1.109 -0.170 0.000 -1.216 -0.319 0.000 -1.363 -0.418 0.000 -1.509 -0.321 0.000 -1.614 -0.174 0.000 -1.731 -0.037 -0.009 -1.901 0.000 -0.091 -2.060 0.000 -0.238 -2.163 0.000 -0.408 -2.222 0.000 -0.586 -2.254 0.000 -0.766 -2.269 0.000 -0.947 -2.271 0.000 -1.127 -2.257 0.000 -1.302 -2.216 0.000 -1.467 -2.141 0.000 -1.606 -2.028 0.000 -1.710 -1.881 0.000 -1.775 -1.712 0.000 -1.808 -1.535 0.000 -1.817 -1.355 0.000 -1.817 -1.174 0.000 -1.817 -0.993 0.000 -1.817 -0.822 0.037 -1.817 -0.706 0.174 -1.817 -0.600 0.321 -1.817 -0.454 0.418 -1.817 -0.308 0.320 -1.817 -0.201 0.172 -1.817 -0.083 0.034 -1.817 0.090 0.000 -1.817 0.272 0.000 -1.817 0.454 0.000 -1.817 0.636 0.000 -1.817 0.819 0.000 -1.817 0.992 -0.034 -1.817 1.110 -0.172 -1.817 1.217 -0.320 -1.817 1.363 -0.418 -1.817 1.513 -0.316 -1.817 1.622 -0.164 -1.817 1.746 -0.025 -1.790 1.922 0.000 -1.655 2.049 0.000 -1.484 2.123 0.000 -1.303 2.172 0.000 -1.119 2.206 0.000 -0.934 2.230 0.000 -0.748 2.247 0.000 -0.561 2.259 0.000 -0.374 2.266 0.000 -0.187 2.270 0.000 -0.000 2.272 0.000 0.187 2.270 0.000 0.374 2.266 0.000 0.561 2.259 0.000 0.748 2.247 0.000 0.934 2.230 0.000 1.119 2.206 0.000 1.303 2.172 0.000 1.484 2.123 0.000 1.655 2.049 0.000 1.790 1.922 0.000 1.817 1.746 0.025 1.817 1.622 0.164 1.817 1.513 0.316))
    ("7_3" 7 0.210 (0.000 0.421 0.387 0.000 0.275 0.284 0.000 0.169 0.134 0.000 0.038 0.008 0.000 -0.145 0.000 0.000 -0.329 0.000 0.000 -0.513 0.000 0.000 -0.696 0.000 0.000 -0.879 -0.008 0.000 -1.010 -0.134 0.000 -1.117 -0.284 0.000 -1.262 -0.387 0.000 -1.406 -0.286 0.000 -1.512 -0.137 0.000 -1.639 -0.010 0.025 -1.816 0.000 0.139 -1.955 0.000 0.302 -2.035 0.000 0.479 -2.078 0.000 0.659 -2.098 0.000 0.841 -2.103 0.000 1.023 -2.098 0.000 1.204 -2.078 0.000 1.381 -2.035 0.000 1.543 -1.955 0.000 1.657 -1.816 0.000 1.682 -1.639 0.010 1.682 -1.512 0.137 1.682 -1.406 0.286 1.682 -1.262 0.387 1.682 -1.126 0.296 1.682 -1.027 0.159 1.682 -0.918 0.031 1.682 -0.764 -0.031 1.682 -0.655 -0.159 1.682 -0.556 -0.296 1.682 -0.421 -0.387 1.682 -0.274 -0.282 1.682 -0.166 -0.130 1.682 -0.031 -0.005 1.665 0.154 0.000 1.577 0.315 0.000 1.415 0.403 0.000 1.231 0.421 0.005 1.096 0.421 0.130 0.988 0.421 0.282 0.841 0.421 0.387 0.706 0.421 0.296 0.607 0.421 0.159 0.497 0.421 0.031 0.344 0.421 -0.031 0.234 0.421 -0.159 0.136 0.421 -0.296 0.000 0.421 -0.387 -0.136 0.421 -0.296 -0.234 0.421 -0.159 -0.344 0.421 -0.031 -0.497 0.421 0.031 -0.607 0.421 0.159 -0.706 0.421 0.296 -0.841 0.421 0.387 -0.985 0.421 0.286 -1.091 0.421 0.137 -1.218 0.421 0.010 -1.396 0.395 0.000 -1.535 0.281 0.000 -1.615 0.119 0.000 -1.657 -0.058 0.000 -1.677 -0.239 0.000 -1.682 -0.421 0.000 -1.677 -0.602 0.000 -1.657 -0.783 0.000 -1.615 -0.960 0.000 -1.535 -1.123 0.000 -1.396 -1.236 0.000 -1.218 -1.262 -0.010 -1.091 -1.262 -0.137 -0.985 -1.262 -0.286 -0.841 -1.262 -0.387 -0.706 -1.262 -0.296 -0.607 -1.262 -0.159 -0.497 -1.262 -0.031 -0.344 -1.262 0.031 -0.234 -1.262 0.159 -0.136 -1.262 0.296 0.000 -1.262 0.387 0.145 -1.262 0.284 0.252 -1.262 0.134 0.383 -1.262 0.008 0.565 -1.262 0.000 0.749 -1.262 0.000 0.933 -1.262 0.000 1.117 -1.262 0.000 1.300 -1.262 -0.008 1.431 -1.262 -0.134 1.537 -1.262 -0.284 1.682 -1.262 -0.387 1.826 -1.262 -0.286 1.932 -1.262 -0.137 2.060 -1.262 -0.010 2.239 -1.249 0.000 2.402 -1.172 0.000 2.499 -1.021 0.000 2.524 -0.841 0.000 2.499 -0.662 0.000 2.402 -0.510 0.000 2.239 -0.434 0.000 2.060 -0.421 0.010 1.932 -0.421 0.137 1.826 -0.421 0.286 1.682 -0.421 0.387 1.536 -0.421 0.282 1.428 -0.421 0.130 1.293 -0.421 0.005 1.108 -0.403 0.000 0.946 -0.315 0.000 0.859 -0.154 0.000 0.841 0.031 -0.005 0.841 0.166 -0.130 0.841 0.274 -0.282 0.841 0.421 -0.387 0.841 0.562 -0.289 0.841 0.665 -0.145 0.841 0.786 -0.016 0.841 0.961 0.000 0.841 1.138 0.000 0.839 1.316 0.000 0.805 1.490 0.000 0.724 1.647 0.000 0.603 1.776 0.000 0.456 1.875 0.000 0.294 1.948 0.000 0.125 2.002 0.000 -0.049 2.041 0.000 -0.224 2.068 0.000 -0.401 2.086 0.000 -0.578 2.098 0.000 -0.755 2.103 0.000 -0.933 2.102 0.000 -1.110 2.089 0.000 -1.285 2.061 0.000 -1.457 2.016 0.000 -1.623 1.952 0.000 -1.779 1.868 0.000 -1.922 1.763 0.000 -2.050 1.640 0.000 -2.160 1.501 0.000 -2.253 1.349 0.000 -2.328 1.189 0.000 -2.389 1.022 0.000 -2.436 0.851 0.000 -2.471 0.677 0.000 -2.497 0.501 0.000 -2.513 0.324 0.000 -2.522 0.147 0.000 -2.524 -0.031 0.000 -2.522 -0.208 0.000 -2.516 -0.386 0.000 -2.506 -0.563 0.000 -2.492 -0.740 0.000 -2.472 -0.917 0.000 -2.445 -1.092 0.000 -2.409 -1.266 0.000 -2.363 -1.438 0.000 -2.302 -1.604 0.000 -2.223 -1.763 0.000 -2.118 -1.906 0.000 -1.983 -2.020 0.000 -1.820 -2.088 0.000 -1.643 -2.103 0.000 -1.466 -2.095 0.000 -1.290 -2.072 0.000 -1.118 -2.027 0.000 -0.963 -1.942 0.000 -0.860 -1.800 0.000 -0.841 -1.627 0.016 -0.841 -1.506 0.145 -0.841 -1.403 0.289 -0.841 -1.262 0.387 -0.841 -1.117 0.284 -0.841 -1.010 0.134 -0.841 -0.879 0.008 -0.841 -0.696 0.000 -0.841 -0.513 0.000 -0.841 -0.329 0.000 -0.841 -0.145 0.000 -0.841 0.038 -0.008 -0.841 0.169 -0.134 -0.841 0.275 -0.284 -0.841 0.421 -0.387 -0.841 0.565 -0.286 -0.841 0.670 -0.137 -0.841 0.798 -0.010 -0.828 0.977 0.000 -0.751 1.140 0.000 -0.600 1.237 0.000 -0.421 1.262 0.000 -0.241 1.237 0.000 -0.090 1.140 0.000 -0.013 0.977 0.000 0.000 0.798 0.010 0.000 0.670 0.137 0.000 0.565 0.286))
    ("7_4" 7 0.300 (1.360 0.000 0.625 1.360 0.180 0.524 1.360 0.310 0.356 1.360 0.432 0.183 1.360 0.580 0.033 1.360 0.779 -0.033 1.360 0.927 -0.183 1.360 1.050 -0.356 1.360 1.180 -0.524 1.360 1.360 -0.625 1.360 1.542 -0.520 1.360 1.674 -0.349 1.360 1.800 -0.173 1.360 1.955 -0.024 1.353 2.168 0.000 1.302 2.378 0.000 1.183 2.556 0.000 0.999 2.669 0.000 0.788 2.715 0.000 0.572 2.715 0.000 0.360 2.669 0.000 0.177 2.556 0.000 0.058 2.378 0.000 0.007 2.168 0.000 0.000 1.955 0.024 0.000 1.800 0.173 0.000 1.674 0.349 0.000 1.542 0.520 0.000 1.360 0.625 0.000 1.180 0.524 0.000 1.050 0.356 0.000 0.927 0.183 0.000 0.779 0.033 0.000 0.580 -0.033 0.000 0.432 -0.183 0.000 0.310 -0.356 0.000 0.180 -0.524 0.000 0.000 -0.625 0.000 -0.180 -0.524 0.000 -0.310 -0.356 0.000 -0.432 -0.183 0.000 -0.580 -0.033 0.000 -0.779 0.033 0.000 -0.927 0.183 0.000 -1.050 0.356 0.000 -1.180 0.524 0.000 -1.360 0.625 0.000 -1.542 0.520 0.000 -1.674 0.349 0.000 -1.800 0.173 0.000 -1.955 0.024 -0.007 -2.168 0.000 -0.058 -2.378 0.000 -0.177 -2.556 0.000 -0.360 -2.669 0.000 -0.572 -2.715 0.000 -0.788 -2.715 0.000 -0.999 -2.669 0.000 -1.183 -2.556 0.000 -1.302 -2.378 0.000 -1.353 -2.168 0.000 -1.360 -1.955 -0.024 -1.360 -1.800 -0.173 -1.360 -1.674 -0.349 -1.360 -1.542 -0.520 -1.360 -1.360 -0.625 -1.360 -1.180 -0.524 -1.360 -1.050 -0.356 -1.360 -0.927 -0.183 -1.360 -0.779 -0.033 -1.360 -0.580 0.033 -1.360 -0.432 0.183 -1.360 -0.310 0.356 -1.360 -0.180 0.524 -1.360 0.000 0.625 -1.360 0.182 0.522 -1.360 0.313 0.351 -1.360 0.438 0.176 -1.360 0.591 0.026 -1.354 0.801 0.000 -1.305 1.010 0.000 -1.190 1.190 0.000 -1.010 1.305 0.000 -0.801 1.354 0.000 -0.591 1.360 -0.026 -0.438 1.360 -0.176 -0.313 1.360 -0.351 -0.182 1.360 -0.522 0.000 1.360 -0.625 0.180 1.360 -0.524 0.310 1.360 -0.356 0.432 1.360 -0.183 0.580 1.360 -0.033 0.779 1.360 0.033 0.927 1.360 0.183 1.050 1.360 0.356 1.180 1.360 0.524 1.360 1.360 0.625 1.542 1.360 0.520 1.674 1.360 0.349 1.800 1.360 0.173 1.955 1.360 0.024 2.168 1.353 0.000 2.378 1.302 0.000 2.556 1.183 0.000 2.669 0.999 0.000 2.715 0.788 0.000 2.715 0.572 0.000 2.669 0.360 0.000 2.556 0.177 0.000 2.378 0.058 0.000 2.168 0.007 0.000 1.955 0.000 -0.024 1.800 0.000 -0.173 1.674 0.000 -0.349 1.542 0.000 -0.520 1.360 0.000 -0.625 1.180 0.000 -0.524 1.050 0.000 -0.356 0.927 0.000 -0.183 0.779 0.000 -0.033 0.580 0.000 0.033 0.432 0.000 0.183 0.310 0.000 0.356 0.180 0.000 0.524 0.000 0.000 0.625 -0.180 0.000 0.524 -0.310 0.000 0.356 -0.432 0.000 0.183 -0.580 0.000 0.033 -0.779 0.000 -0.033 -0.927 0.000 -0.183 -1.050 0.000 -0.356 -1.180 0.000 -0.524 -1.360 0.000 -0.625 -1.542 0.000 -0.520 -1.674 0.000 -0.349 -1.800 0.000 -0.173 -1.955 0.000 -0.024 -2.168 -0.007 0.000 -2.378 -0.058 0.000 -2.556 -0.177 0.000 -2.669 -0.360 0.000 -2.715 -0.572 0.000 -2.715 -0.788 0.000 -2.669 -0.999 0.000 -2.556 -1.183 0.000 -2.378 -1.302 0.000 -2.168 -1.353 0.000 -1.955 -1.360 0.024 -1.800 -1.360 0.173 -1.674 -1.360 0.349 -1.542 -1.360 0.520 -1.360 -1.360 0.625 -1.180 -1.360 0.524 -1.050 -1.360 0.356 -0.927 -1.360 0.183 -0.779 -1.360 0.033 -0.580 -1.360 -0.033 -0.432 -1.360 -0.183 -0.310 -1.360 -0.356 -0.180 -1.360 -0.524 0.000 -1.360 -0.625 0.182 -1.360 -0.522 0.313 -1.360 -0.351 0.438 -1.360 -0.176 0.591 -1.360 -0.026 0.801 -1.354 0.000 1.010 -1.305 0.000 1.190 -1.190 0.000 1.305 -1.010 0.000 1.354 -0.801 0.000 1.360 -0.591 0.026 1.360 -0.438 0.176 1.360 -0.313 0.351 1.360 -0.182 0.522))
    ("7_5" 7 0.270 (1.617 -1.078 0.496 1.617 -1.244 0.389 1.617 -1.365 0.224 1.617 -1.491 0.064 1.616 -1.676 0.000 1.576 -1.876 0.000 1.461 -2.042 0.000 1.280 -2.133 0.000 1.078 -2.157 0.000 0.876 -2.133 0.000 0.696 -2.042 0.000 0.581 -1.876 0.000 0.541 -1.676 0.000 0.539 -1.491 -0.064 0.539 -1.365 -0.224 0.539 -1.244 -0.389 0.539 -1.078 -0.496 0.539 -0.922 -0.400 0.539 -0.809 -0.248 0.539 -0.696 -0.096 0.539 -0.539 -0.000 0.539 -0.383 0.096 0.539 -0.270 0.248 0.539 -0.157 0.400 0.539 0.000 0.496 0.539 0.166 0.389 0.539 0.286 0.224 0.539 0.413 0.064 0.537 0.598 0.000 0.497 0.797 0.000 0.383 0.964 0.000 0.202 1.055 0.000 0.000 1.078 0.000 -0.202 1.055 0.000 -0.383 0.964 0.000 -0.497 0.797 0.000 -0.537 0.598 0.000 -0.539 0.413 -0.064 -0.539 0.286 -0.224 -0.539 0.166 -0.389 -0.539 0.000 -0.496 -0.539 -0.157 -0.400 -0.539 -0.270 -0.248 -0.539 -0.383 -0.096 -0.539 -0.539 0.000 -0.539 -0.696 0.096 -0.539 -0.809 0.248 -0.539 -0.922 0.400 -0.539 -1.078 0.496 -0.539 -1.244 0.389 -0.539 -1.365 0.224 -0.539 -1.491 0.064 -0.541 -1.676 0.000 -0.581 -1.876 0.000 -0.696 -2.042 0.000 -0.876 -2.133 0.000 -1.078 -2.157 0.000 -1.280 -2.133 0.000 -1.461 -2.042 0.000 -1.576 -1.876 0.000 -1.616 -1.676 0.000 -1.617 -1.491 -0.064 -1.617 -1.365 -0.224 -1.617 -1.244 -0.389 -1.617 -1.078 -0.496 -1.617 -0.922 -0.400 -1.617 -0.809 -0.248 -1.617 -0.696 -0.096 -1.617 -0.539 -0.000 -1.617 -0.383 0.096 -1.617 -0.270 0.248 -1.617 -0.157 0.400 -1.617 0.000 0.496 -1.617 0.164 0.391 -1.617 0.283 0.229 -1.617 0.407 0.071 -1.617 0.586 0.000 -1.617 0.787 0.000 -1.617 0.988 0.000 -1.612 1.189 0.000 -1.566 1.385 0.000 -1.474 1.563 0.000 -1.341 1.713 0.000 -1.179 1.832 0.000 -1.000 1.923 0.000 -0.812 1.994 0.000 -0.618 2.047 0.000 -0.421 2.086 0.000 -0.222 2.115 0.000 -0.022 2.136 0.000 0.179 2.148 0.000 0.380 2.155 0.000 0.581 2.157 0.000 0.782 2.151 0.000 0.982 2.138 0.000 1.182 2.114 0.000 1.380 2.079 0.000 1.575 2.031 0.000 1.765 1.966 0.000 1.948 1.883 0.000 2.120 1.779 0.000 2.276 1.652 0.000 2.410 1.502 0.000 2.519 1.333 0.000 2.600 1.150 0.000 2.654 0.956 0.000 2.685 0.758 0.000 2.696 0.557 0.000 2.694 0.356 0.000 2.687 0.155 0.000 2.674 -0.046 0.000 2.653 -0.246 0.000 2.620 -0.444 0.000 2.572 -0.639 0.000 2.498 -0.826 0.000 2.381 -0.988 0.000 2.203 -1.075 0.000 2.024 -1.078 -0.070 1.900 -1.078 -0.229 1.782 -1.078 -0.391 1.617 -1.078 -0.496 1.461 -1.078 -0.400 1.348 -1.078 -0.248 1.235 -1.078 -0.096 1.078 -1.078 0.000 0.922 -1.078 0.096 0.809 -1.078 0.248 0.696 -1.078 0.400 0.539 -1.078 0.496 0.383 -1.078 0.400 0.270 -1.078 0.248 0.157 -1.078 0.096 0.000 -1.078 0.000 -0.157 -1.078 -0.096 -0.270 -1.078 -0.248 -0.383 -1.078 -0.400 -0.539 -1.078 -0.496 -0.696 -1.078 -0.400 -0.809 -1.078 -0.248 -0.922 -1.078 -0.096 -1.078 -1.078 0.000 -1.235 -1.078 0.096 -1.348 -1.078 0.248 -1.461 -1.078 0.400 -1.617 -1.078 0.496 -1.784 -1.078 0.389 -1.904 -1.078 0.224 -2.031 -1.078 0.064 -2.216 -1.077 0.000 -2.415 -1.037 0.000 -2.581 -0.922 0.000 -2.672 -0.741 0.000 -2.696 -0.539 0.000 -2.672 -0.337 0.000 -2.581 -0.156 0.000 -2.415 -0.042 0.000 -2.216 -0.002 0.000 -2.031 0.000 -0.064 -1.904 0.000 -0.224 -1.784 0.000 -0.389 -1.617 0.000 -0.496 -1.461 0.000 -0.400 -1.348 0.000 -0.248 -1.235 0.000 -0.096 -1.078 0.000 0.000 -0.922 0.000 0.096 -0.809 0.000 0.248 -0.696 0.000 0.400 -0.539 0.000 0.496 -0.383 0.000 0.400 -0.270 0.000 0.248 -0.157 0.000 0.096 -0.000 0.000 0.000 0.157 0.000 -0.096 0.270 0.000 -0.248 0.383 0.000 -0.400 0.539 0.000 -0.496 0.702 0.000 -0.392 0.820 0.000 -0.232 0.942 0.000 -0.075 1.118 -0.001 0.000 1.313 -0.033 0.000 1.483 -0.135 0.000 1.584 -0.304 0.000 1.617 -0.500 0.000 1.617 -0.676 0.075 1.617 -0.798 0.232 1.617 -0.915 0.392))
    ("7_6" 7 0.257 (-0.513 1.026 0.472 -0.513 0.877 0.380 -0.513 0.770 0.236 -0.513 0.662 0.092 -0.513 0.513 -0.000 -0.513 0.364 -0.092 -0.513 0.257 -0.236 -0.513 0.149 -0.380 -0.513 0.000 -0.472 -0.513 -0.155 -0.373 -0.513 -0.267 -0.221 -0.513 -0.383 -0.071 -0.514 -0.550 0.000 -0.545 -0.737 0.000 -0.641 -0.898 0.000 -0.802 -0.994 0.000 -0.989 -1.026 0.000 -1.156 -1.026 0.071 -1.272 -1.026 0.221 -1.384 -1.026 0.373 -1.539 -1.026 0.472 -1.690 -1.026 0.379 -1.799 -1.026 0.232 -1.909 -1.026 0.086 -2.063 -1.026 0.000 -2.244 -1.004 0.000 -2.407 -0.925 0.000 -2.517 -0.781 0.000 -2.561 -0.604 0.000 -2.561 -0.422 0.000 -2.517 -0.245 0.000 -2.407 -0.101 0.000 -2.244 -0.022 0.000 -2.063 -0.000 0.000 -1.909 0.000 -0.086 -1.799 0.000 -0.232 -1.690 0.000 -0.379 -1.539 0.000 -0.472 -1.390 0.000 -0.380 -1.283 0.000 -0.236 -1.175 0.000 -0.092 -1.026 0.000 -0.000 -0.877 0.000 0.092 -0.770 0.000 0.236 -0.662 0.000 0.380 -0.513 0.000 0.472 -0.364 0.000 0.380 -0.257 0.000 0.236 -0.149 0.000 0.092 -0.000 0.000 0.000 0.149 0.000 -0.092 0.257 0.000 -0.236 0.364 0.000 -0.380 0.513 0.000 -0.472 0.662 0.000 -0.380 0.770 0.000 -0.236 0.877 0.000 -0.092 1.026 0.000 0.000 1.175 0.000 0.092 1.283 0.000 0.236 1.390 0.000 0.380 1.539 0.000 0.472 1.690 0.000 0.378 1.799 0.000 0.231 1.909 0.000 0.085 2.064 -0.000 0.000 2.241 -0.043 0.000 2.378 -0.161 0.000 2.466 -0.321 0.000 2.518 -0.497 0.000 2.547 -0.677 0.000 2.562 -0.860 0.000 2.565 -1.043 0.000 2.544 -1.225 0.000 2.483 -1.397 0.000 2.382 -1.549 0.000 2.249 -1.674 0.000 2.095 -1.774 0.000 1.929 -1.851 0.000 1.756 -1.910 0.000 1.579 -1.956 0.000 1.399 -1.990 0.000 1.218 -2.016 0.000 1.035 -2.033 0.000 0.852 -2.045 0.000 0.669 -2.051 0.000 0.486 -2.052 0.000 0.303 -2.051 0.000 0.120 -2.047 0.000 -0.063 -2.041 0.000 -0.246 -2.031 0.000 -0.428 -2.017 0.000 -0.611 -1.997 0.000 -0.792 -1.972 0.000 -0.972 -1.937 0.000 -1.148 -1.889 0.000 -1.318 -1.821 0.000 -1.466 -1.715 0.000 -1.539 -1.551 0.000 -1.539 -1.396 -0.085 -1.539 -1.286 -0.231 -1.539 -1.177 -0.378 -1.539 -1.026 -0.472 -1.539 -0.877 -0.380 -1.539 -0.770 -0.236 -1.539 -0.662 -0.092 -1.539 -0.513 0.000 -1.539 -0.364 0.092 -1.539 -0.257 0.236 -1.539 -0.149 0.380 -1.539 0.000 0.472 -1.539 0.155 0.373 -1.539 0.267 0.221 -1.539 0.383 0.071 -1.539 0.550 0.000 -1.507 0.737 0.000 -1.411 0.898 0.000 -1.250 0.994 0.000 -1.064 1.026 0.000 -0.896 1.026 -0.071 -0.780 1.026 -0.221 -0.668 1.026 -0.373 -0.513 1.026 -0.472 -0.364 1.026 -0.380 -0.257 1.026 -0.236 -0.149 1.026 -0.092 -0.000 1.026 -0.000 0.149 1.026 0.092 0.257 1.026 0.236 0.364 1.026 0.380 0.513 1.026 0.472 0.668 1.026 0.373 0.780 1.026 0.221 0.896 1.026 0.071 1.064 1.026 0.000 1.250 0.994 0.000 1.411 0.898 0.000 1.507 0.737 0.000 1.539 0.550 0.000 1.539 0.383 -0.071 1.539 0.267 -0.221 1.539 0.155 -0.373 1.539 0.000 -0.472 1.539 -0.151 -0.379 1.539 -0.259 -0.232 1.539 -0.369 -0.086 1.539 -0.523 0.000 1.517 -0.704 0.000 1.438 -0.868 0.000 1.294 -0.977 0.000 1.117 -1.022 0.000 0.935 -1.022 0.000 0.758 -0.977 0.000 0.614 -0.868 0.000 0.535 -0.704 0.000 0.513 -0.523 0.000 0.513 -0.369 0.086 0.513 -0.259 0.232 0.513 -0.151 0.379 0.513 0.000 0.472 0.513 0.149 0.380 0.513 0.257 0.236 0.513 0.364 0.092 0.513 0.513 0.000 0.513 0.662 -0.092 0.513 0.770 -0.236 0.513 0.877 -0.380 0.513 1.026 -0.472 0.513 1.177 -0.379 0.513 1.286 -0.232 0.513 1.396 -0.086 0.513 1.550 0.000 0.491 1.731 0.000 0.412 1.894 0.000 0.268 2.004 0.000 0.091 2.048 0.000 -0.091 2.048 0.000 -0.268 2.004 0.000 -0.412 1.894 0.000 -0.491 1.731 0.000 -0.513 1.550 0.000 -0.513 1.396 0.086 -0.513 1.286 0.232 -0.513 1.177 0.379))
    ("7_7" 7 0.252 (1.511 -1.511 -0.463 1.511 -1.365 -0.374 1.511 -1.260 -0.232 1.511 -1.154 -0.090 1.511 -1.008 0.000 1.511 -0.861 0.090 1.511 -0.756 0.232 1.511 -0.650 0.374 1.511 -0.504 0.463 1.511 -0.352 0.367 1.511 -0.241 0.217 1.511 -0.128 0.070 1.511 0.037 0.000 1.480 0.220 0.000 1.385 0.378 0.000 1.227 0.473 0.000 1.044 0.503 0.000 0.880 0.504 -0.070 0.766 0.504 -0.217 0.656 0.504 -0.367 0.504 0.504 -0.463 0.358 0.504 -0.374 0.252 0.504 -0.232 0.146 0.504 -0.090 0.000 0.504 0.000 -0.146 0.504 0.090 -0.252 0.504 0.232 -0.358 0.504 0.374 -0.504 0.504 0.463 -0.656 0.504 0.367 -0.766 0.504 0.217 -0.880 0.504 0.070 -1.044 0.504 0.000 -1.227 0.535 0.000 -1.385 0.630 0.000 -1.480 0.788 0.000 -1.511 0.971 0.000 -1.511 1.135 -0.070 -1.511 1.249 -0.217 -1.511 1.359 -0.367 -1.511 1.511 -0.463 -1.511 1.667 -0.363 -1.511 1.779 -0.209 -1.511 1.897 -0.060 -1.510 2.070 0.000 -1.472 2.256 0.000 -1.365 2.412 0.000 -1.196 2.497 0.000 -1.008 2.519 0.000 -0.819 2.497 0.000 -0.650 2.412 0.000 -0.543 2.256 0.000 -0.505 2.070 0.000 -0.504 1.897 0.060 -0.504 1.779 0.209 -0.504 1.667 0.363 -0.504 1.511 0.463 -0.504 1.365 0.374 -0.504 1.260 0.232 -0.504 1.154 0.090 -0.504 1.008 -0.000 -0.504 0.861 -0.090 -0.504 0.756 -0.232 -0.504 0.650 -0.374 -0.504 0.504 -0.463 -0.504 0.352 -0.367 -0.504 0.241 -0.217 -0.504 0.128 -0.070 -0.503 -0.037 0.000 -0.473 -0.220 0.000 -0.378 -0.378 0.000 -0.220 -0.473 0.000 -0.037 -0.503 0.000 0.128 -0.504 0.070 0.241 -0.504 0.217 0.352 -0.504 0.367 0.504 -0.504 0.463 0.650 -0.504 0.374 0.756 -0.504 0.232 0.861 -0.504 0.090 1.008 -0.504 0.000 1.154 -0.504 -0.090 1.260 -0.504 -0.232 1.365 -0.504 -0.374 1.511 -0.504 -0.463 1.667 -0.504 -0.363 1.779 -0.504 -0.209 1.897 -0.504 -0.060 2.070 -0.505 0.000 2.256 -0.543 0.000 2.412 -0.650 0.000 2.497 -0.819 0.000 2.519 -1.008 0.000 2.497 -1.196 0.000 2.412 -1.365 0.000 2.256 -1.472 0.000 2.070 -1.510 0.000 1.897 -1.511 0.060 1.779 -1.511 0.209 1.667 -1.511 0.363 1.511 -1.511 0.463 1.359 -1.511 0.367 1.249 -1.511 0.217 1.135 -1.511 0.070 0.971 -1.511 0.000 0.788 -1.480 0.000 0.630 -1.385 0.000 0.535 -1.227 0.000 0.504 -1.044 0.000 0.504 -0.880 -0.070 0.504 -0.766 -0.217 0.504 -0.656 -0.367 0.504 -0.504 -0.463 0.504 -0.358 -0.374 0.504 -0.252 -0.232 0.504 -0.146 -0.090 0.504 0.000 0.000 0.504 0.146 0.090 0.504 0.252 0.232 0.504 0.358 0.374 0.504 0.504 0.463 0.504 0.656 0.367 0.504 0.766 0.217 0.504 0.880 0.070 0.503 1.044 0.000 0.473 1.227 0.000 0.378 1.385 0.000 0.220 1.480 0.000 0.037 1.511 0.000 -0.128 1.511 -0.070 -0.241 1.511 -0.217 -0.352 1.511 -0.367 -0.504 1.511 -0.463 -0.650 1.511 -0.374 -0.756 1.511 -0.232 -0.861 1.511 -0.090 -1.008 1.511 -0.000 -1.154 1.511 0.090 -1.260 1.511 0.232 -1.365 1.511 0.374 -1.511 1.511 0.463 -1.663 1.511 0.367 -1.773 1.511 0.218 -1.886 1.511 0.072 -2.048 1.509 0.000 -2.207 1.420 0.000 -2.306 1.265 0.000 -2.370 1.091 0.000 -2.415 0.911 0.000 -2.447 0.729 0.000 -2.471 0.545 0.000 -2.489 0.361 0.000 -2.502 0.176 0.000 -2.510 -0.009 0.000 -2.516 -0.194 0.000 -2.518 -0.379 0.000 -2.519 -0.565 0.000 -2.511 -0.750 0.000 -2.493 -0.934 0.000 -2.464 -1.117 0.000 -2.420 -1.297 0.000 -2.362 -1.473 0.000 -2.286 -1.642 0.000 -2.192 -1.801 0.000 -2.079 -1.948 0.000 -1.948 -2.079 0.000 -1.801 -2.192 0.000 -1.642 -2.286 0.000 -1.473 -2.362 0.000 -1.297 -2.420 0.000 -1.117 -2.464 0.000 -0.934 -2.493 0.000 -0.750 -2.511 0.000 -0.565 -2.519 0.000 -0.379 -2.518 0.000 -0.194 -2.516 0.000 -0.009 -2.510 0.000 0.176 -2.502 0.000 0.361 -2.489 0.000 0.545 -2.471 0.000 0.729 -2.447 0.000 0.911 -2.415 0.000 1.091 -2.370 0.000 1.265 -2.306 0.000 1.420 -2.207 0.000 1.509 -2.048 0.000 1.511 -1.886 -0.072 1.511 -1.773 -0.218 1.511 -1.663 -0.367))
    ("8_1" 8 0.208 (-0.832 -1.248 -0.383 -0.832 -1.114 -0.293 -0.832 -1.016 -0.158 -0.832 -0.908 -0.031 -0.832 -0.749 0.000 -0.832 -0.583 0.000 -0.832 -0.416 0.000 -0.832 -0.249 0.000 -0.832 -0.083 0.000 -0.832 0.076 0.031 -0.832 0.184 0.158 -0.832 0.282 0.293 -0.832 0.416 0.383 -0.832 0.550 0.293 -0.832 0.648 0.157 -0.832 0.756 0.031 -0.832 0.908 -0.031 -0.832 1.016 -0.157 -0.832 1.114 -0.293 -0.832 1.248 -0.383 -0.832 1.384 -0.291 -0.832 1.482 -0.154 -0.832 1.593 -0.027 -0.843 1.755 0.000 -0.928 1.899 0.000 -1.069 1.990 0.000 -1.230 2.041 0.000 -1.397 2.067 0.000 -1.566 2.079 0.000 -1.735 2.077 0.000 -1.899 2.041 0.000 -2.048 1.962 0.000 -2.171 1.846 0.000 -2.266 1.707 0.000 -2.337 1.554 0.000 -2.390 1.393 0.000 -2.429 1.229 0.000 -2.457 1.062 0.000 -2.476 0.894 0.000 -2.488 0.726 0.000 -2.495 0.557 0.000 -2.496 0.388 0.000 -2.493 0.219 0.000 -2.485 0.050 0.000 -2.470 -0.119 0.000 -2.448 -0.286 0.000 -2.417 -0.452 0.000 -2.374 -0.616 0.000 -2.315 -0.774 0.000 -2.237 -0.924 0.000 -2.133 -1.057 0.000 -2.001 -1.161 0.000 -1.845 -1.226 0.000 -1.678 -1.248 0.000 -1.509 -1.248 0.000 -1.340 -1.248 0.000 -1.177 -1.248 0.027 -1.066 -1.248 0.154 -0.968 -1.248 0.291 -0.832 -1.248 0.383 -0.698 -1.248 0.293 -0.601 -1.248 0.158 -0.493 -1.248 0.031 -0.334 -1.248 0.000 -0.167 -1.248 0.000 -0.001 -1.248 0.000 0.166 -1.248 0.000 0.333 -1.248 0.000 0.499 -1.248 0.000 0.666 -1.248 0.000 0.833 -1.248 0.000 0.999 -1.248 0.000 1.166 -1.248 0.000 1.325 -1.248 -0.031 1.433 -1.248 -0.158 1.530 -1.248 -0.293 1.664 -1.248 -0.383 1.799 -1.248 -0.292 1.897 -1.248 -0.156 2.007 -1.248 -0.029 2.167 -1.243 0.000 2.327 -1.194 0.000 2.443 -1.076 0.000 2.491 -0.916 0.000 2.491 -0.748 0.000 2.443 -0.588 0.000 2.327 -0.471 0.000 2.167 -0.421 0.000 2.007 -0.416 0.029 1.897 -0.416 0.156 1.799 -0.416 0.292 1.664 -0.416 0.383 1.529 -0.416 0.292 1.431 -0.416 0.156 1.322 -0.416 0.029 1.161 -0.411 0.000 1.001 -0.362 0.000 0.885 -0.244 0.000 0.837 -0.084 0.000 0.837 0.084 0.000 0.885 0.244 0.000 1.001 0.362 0.000 1.161 0.411 0.000 1.322 0.416 -0.029 1.431 0.416 -0.156 1.529 0.416 -0.292 1.664 0.416 -0.383 1.799 0.416 -0.292 1.897 0.416 -0.156 2.007 0.416 -0.029 2.167 0.421 0.000 2.327 0.471 0.000 2.443 0.588 0.000 2.491 0.748 0.000 2.491 0.916 0.000 2.443 1.076 0.000 2.327 1.194 0.000 2.167 1.243 0.000 2.007 1.248 0.029 1.897 1.248 0.156 1.799 1.248 0.292 1.664 1.248 0.383 1.530 1.248 0.293 1.432 1.248 0.158 1.324 1.248 0.031 1.165 1.248 0.000 0.999 1.248 0.000 0.832 1.248 0.000 0.665 1.248 0.000 0.499 1.248 0.000 0.340 1.248 -0.031 0.232 1.248 -0.158 0.134 1.248 -0.293 0.000 1.248 -0.383 -0.134 1.248 -0.293 -0.232 1.248 -0.157 -0.340 1.248 -0.031 -0.492 1.248 0.031 -0.600 1.248 0.157 -0.698 1.248 0.293 -0.832 1.248 0.383 -0.967 1.248 0.292 -1.065 1.248 0.156 -1.174 1.248 0.029 -1.335 1.243 0.000 -1.495 1.194 0.000 -1.611 1.076 0.000 -1.659 0.916 0.000 -1.659 0.748 0.000 -1.611 0.588 0.000 -1.495 0.471 0.000 -1.335 0.421 0.000 -1.174 0.416 -0.029 -1.065 0.416 -0.156 -0.967 0.416 -0.292 -0.832 0.416 -0.383 -0.697 0.416 -0.292 -0.599 0.416 -0.156 -0.490 0.416 -0.030 -0.330 0.421 0.000 -0.171 0.470 0.000 -0.054 0.587 0.000 -0.005 0.746 0.000 0.000 0.906 0.030 0.000 1.015 0.156 0.000 1.113 0.292 0.000 1.248 0.383 0.000 1.385 0.290 0.000 1.484 0.151 0.000 1.597 0.024 0.013 1.761 0.000 0.101 1.904 0.000 0.245 1.993 0.000 0.408 2.043 0.000 0.577 2.068 0.000 0.747 2.079 0.000 0.917 2.079 0.000 1.087 2.068 0.000 1.256 2.043 0.000 1.419 1.993 0.000 1.563 1.904 0.000 1.651 1.761 0.000 1.664 1.597 -0.024 1.664 1.484 -0.151 1.664 1.385 -0.290 1.664 1.248 -0.383 1.664 1.114 -0.293 1.664 1.016 -0.157 1.664 0.908 -0.031 1.664 0.756 0.031 1.664 0.648 0.157 1.664 0.550 0.293 1.664 0.416 0.383 1.664 0.282 0.293 1.664 0.184 0.157 1.664 0.076 0.031 1.664 -0.076 -0.031 1.664 -0.184 -0.157 1.664 -0.282 -0.293 1.664 -0.416 -0.383 1.664 -0.550 -0.293 1.664 -0.648 -0.157 1.664 -0.756 -0.031 1.664 -0.908 0.031 1.664 -1.016 0.157 1.664 -1.114 0.293 1.664 -1.248 0.383 1.664 -1.382 0.293 1.664 -1.480 0.157 1.664 -1.588 0.031 1.651 -1.746 0.000 1.551 -1.877 0.000 1.405 -1.957 0.000 1.246 -2.006 0.000 1.082 -2.038 0.000 0.916 -2.059 0.000 0.750 -2.071 0.000 0.583 -2.078 0.000 0.416 -2.080 0.000 0.249 -2.078 0.000 0.082 -2.071 0.000 -0.084 -2.059 0.000 -0.250 -2.038 0.000 -0.414 -2.006 0.000 -0.573 -1.957 0.000 -0.719 -1.877 0.000 -0.819 -1.746 0.000 -0.832 -1.588 -0.031 -0.832 -1.480 -0.157 -0.832 -1.382 -0.293))
    ("8_2" 8 0.227 (1.817 1.363 -0.418 1.817 1.217 -0.320 1.817 1.110 -0.172 1.817 0.992 -0.034 1.817 0.819 0.000 1.817 0.637 0.000 1.817 0.455 0.000 1.817 0.273 0.000 1.817 0.091 0.000 1.817 -0.091 0.000 1.817 -0.273 0.000 1.817 -0.455 0.000 1.817 -0.637 0.000 1.817 -0.819 0.000 1.817 -0.992 0.034 1.817 -1.110 0.172 1.817 -1.217 0.320 1.817 -1.363 0.418 1.817 -1.510 0.319 1.817 -1.617 0.170 1.817 -1.737 0.032 1.812 -1.913 0.000 1.758 -2.087 0.000 1.629 -2.214 0.000 1.455 -2.267 0.000 1.272 -2.267 0.000 1.097 -2.214 0.000 0.968 -2.087 0.000 0.914 -1.913 0.000 0.909 -1.737 -0.032 0.909 -1.617 -0.170 0.909 -1.510 -0.319 0.909 -1.363 -0.418 0.909 -1.217 -0.321 0.909 -1.112 -0.174 0.909 -0.995 -0.037 0.909 -0.824 0.000 0.909 -0.643 0.000 0.909 -0.463 0.000 0.900 -0.282 0.000 0.867 -0.105 0.000 0.801 0.063 0.000 0.698 0.211 0.000 0.558 0.324 0.000 0.394 0.399 0.000 0.218 0.439 0.000 0.038 0.454 0.000 -0.143 0.451 0.000 -0.323 0.437 0.000 -0.501 0.405 0.000 -0.671 0.346 0.000 -0.818 0.242 0.000 -0.900 0.084 0.000 -0.909 -0.087 0.037 -0.909 -0.203 0.174 -0.909 -0.309 0.321 -0.909 -0.454 0.418 -0.909 -0.601 0.319 -0.909 -0.708 0.172 -0.909 -0.826 0.034 -0.909 -0.992 -0.034 -0.909 -1.110 -0.172 -0.909 -1.216 -0.319 -0.909 -1.363 -0.418 -0.909 -1.510 -0.319 -0.909 -1.617 -0.170 -0.909 -1.737 -0.032 -0.903 -1.913 0.000 -0.849 -2.087 0.000 -0.720 -2.214 0.000 -0.546 -2.267 0.000 -0.363 -2.267 0.000 -0.188 -2.214 0.000 -0.060 -2.087 0.000 -0.006 -1.913 0.000 0.000 -1.737 0.032 0.000 -1.617 0.170 0.000 -1.510 0.319 0.000 -1.363 0.418 0.000 -1.216 0.319 0.000 -1.109 0.170 0.000 -0.990 0.032 -0.005 -0.815 0.000 -0.059 -0.641 0.000 -0.186 -0.513 0.000 -0.360 -0.460 0.000 -0.536 -0.454 -0.032 -0.655 -0.454 -0.170 -0.762 -0.454 -0.319 -0.909 -0.454 -0.418 -1.055 -0.454 -0.319 -1.162 -0.454 -0.172 -1.280 -0.454 -0.034 -1.446 -0.454 0.034 -1.564 -0.454 0.172 -1.671 -0.454 0.319 -1.817 -0.454 0.418 -1.966 -0.454 0.316 -2.075 -0.454 0.165 -2.198 -0.454 0.027 -2.377 -0.440 0.000 -2.533 -0.344 0.000 -2.631 -0.186 0.000 -2.685 -0.009 0.000 -2.713 0.175 0.000 -2.725 0.361 0.000 -2.725 0.547 0.000 -2.713 0.733 0.000 -2.685 0.917 0.000 -2.631 1.095 0.000 -2.533 1.252 0.000 -2.377 1.349 0.000 -2.198 1.363 -0.027 -2.075 1.363 -0.165 -1.966 1.363 -0.316 -1.817 1.363 -0.418 -1.671 1.363 -0.320 -1.565 1.363 -0.172 -1.447 1.363 -0.035 -1.273 1.363 0.000 -1.092 1.363 0.000 -0.910 1.363 0.000 -0.728 1.363 0.000 -0.546 1.363 0.000 -0.364 1.363 0.000 -0.182 1.363 0.000 0.000 1.363 0.000 0.182 1.363 0.000 0.364 1.363 0.000 0.546 1.363 0.000 0.728 1.363 0.000 0.910 1.363 0.000 1.092 1.363 0.000 1.273 1.363 0.000 1.447 1.363 0.035 1.565 1.363 0.172 1.671 1.363 0.320 1.817 1.363 0.418 1.964 1.363 0.320 2.071 1.363 0.172 2.189 1.363 0.034 2.361 1.348 0.000 2.504 1.239 0.000 2.591 1.080 0.000 2.646 0.906 0.000 2.680 0.727 0.000 2.703 0.546 0.000 2.717 0.364 0.000 2.724 0.182 0.000 2.726 0.000 0.000 2.724 -0.182 0.000 2.717 -0.364 0.000 2.703 -0.546 0.000 2.680 -0.727 0.000 2.646 -0.906 0.000 2.591 -1.080 0.000 2.504 -1.239 0.000 2.361 -1.348 0.000 2.189 -1.363 -0.034 2.071 -1.363 -0.172 1.964 -1.363 -0.320 1.817 -1.363 -0.418 1.671 -1.363 -0.319 1.564 -1.363 -0.172 1.446 -1.363 -0.034 1.280 -1.363 0.034 1.162 -1.363 0.172 1.055 -1.363 0.319 0.909 -1.363 0.418 0.762 -1.363 0.319 0.655 -1.363 0.172 0.537 -1.363 0.034 0.371 -1.363 -0.034 0.253 -1.363 -0.172 0.147 -1.363 -0.319 0.000 -1.363 -0.418 -0.147 -1.363 -0.319 -0.253 -1.363 -0.172 -0.371 -1.363 -0.034 -0.537 -1.363 0.034 -0.655 -1.363 0.172 -0.762 -1.363 0.319 -0.909 -1.363 0.418 -1.056 -1.363 0.319 -1.163 -1.363 0.170 -1.282 -1.363 0.032 -1.457 -1.358 0.000 -1.631 -1.304 0.000 -1.759 -1.177 0.000 -1.812 -1.003 0.000 -1.817 -0.828 -0.032 -1.817 -0.708 -0.170 -1.817 -0.601 -0.319 -1.817 -0.454 -0.418 -1.817 -0.308 -0.320 -1.817 -0.201 -0.172 -1.817 -0.083 -0.034 -1.817 0.090 0.000 -1.817 0.272 0.000 -1.817 0.454 0.000 -1.817 0.636 0.000 -1.817 0.819 0.000 -1.817 0.992 0.034 -1.817 1.110 0.172 -1.817 1.217 0.320 -1.817 1.363 0.418 -1.817 1.513 0.316 -1.817 1.622 0.164 -1.817 1.746 0.025 -1.790 1.922 0.000 -1.655 2.049 0.000 -1.484 2.123 0.000 -1.303 2.172 0.000 -1.119 2.206 0.000 -0.934 2.230 0.000 -0.748 2.247 0.000 -0.561 2.259 0.000 -0.374 2.266 0.000 -0.187 2.270 0.000 -0.000 2.272 0.000 0.187 2.270 0.000 0.374 2.266 0.000 0.561 2.259 0.000 0.748 2.247 0.000 0.934 2.230 0.000 1.119 2.206 0.000 1.303 2.172 0.000 1.484 2.123 0.000 1.655 2.049 0.000 1.790 1.922 0.000 1.817 1.746 -0.025 1.817 1.622 -0.164 1.817 1.513 -0.316))
    ("8_3" 8 0.194 (1.163 -0.388 -0.357 1.038 -0.388 -0.273 0.947 -0.388 -0.146 0.846 -0.388 -0.029 0.704 -0.388 0.029 0.604 -0.388 0.146 0.513 -0.388 0.273 0.388 -0.388 0.357 0.254 -0.388 0.262 0.155 -0.388 0.124 0.035 -0.388 0.007 -0.133 -0.388 0.000 -0.303 -0.388 0.000 -0.472 -0.388 0.000 -0.642 -0.388 0.000 -0.810 -0.388 -0.007 -0.931 -0.388 -0.124 -1.029 -0.388 -0.262 -1.163 -0.388 -0.357 -1.295 -0.388 -0.263 -1.393 -0.388 -0.127 -1.510 -0.388 -0.009 -1.676 -0.375 0.000 -1.826 -0.305 0.000 -1.915 -0.165 0.000 -1.938 -0.000 0.000 -1.915 0.165 0.000 -1.826 0.305 0.000 -1.676 0.375 0.000 -1.510 0.388 0.009 -1.393 0.388 0.127 -1.295 0.388 0.263 -1.163 0.388 0.357 -1.028 0.388 0.260 -0.928 0.388 0.120 -0.804 0.388 0.005 -0.634 0.404 0.000 -0.484 0.484 0.000 -0.404 0.634 0.000 -0.388 0.804 -0.005 -0.388 0.928 -0.120 -0.388 1.028 -0.260 -0.388 1.163 -0.357 -0.388 1.294 -0.265 -0.388 1.391 -0.130 -0.388 1.505 -0.012 -0.417 1.664 0.000 -0.535 1.777 0.000 -0.687 1.844 0.000 -0.847 1.884 0.000 -1.011 1.910 0.000 -1.176 1.926 0.000 -1.342 1.934 0.000 -1.507 1.938 0.000 -1.673 1.932 0.000 -1.836 1.904 0.000 -1.993 1.850 0.000 -2.136 1.768 0.000 -2.263 1.661 0.000 -2.369 1.534 0.000 -2.456 1.394 0.000 -2.526 1.243 0.000 -2.581 1.087 0.000 -2.623 0.927 0.000 -2.656 0.764 0.000 -2.680 0.600 0.000 -2.696 0.435 0.000 -2.707 0.270 0.000 -2.712 0.104 0.000 -2.713 -0.062 0.000 -2.706 -0.227 0.000 -2.691 -0.392 0.000 -2.666 -0.556 0.000 -2.630 -0.718 0.000 -2.582 -0.877 0.000 -2.520 -1.030 0.000 -2.443 -1.177 0.000 -2.350 -1.314 0.000 -2.242 -1.440 0.000 -2.120 -1.551 0.000 -1.985 -1.648 0.000 -1.840 -1.728 0.000 -1.688 -1.794 0.000 -1.530 -1.845 0.000 -1.369 -1.884 0.000 -1.206 -1.911 0.000 -1.041 -1.928 0.000 -0.875 -1.937 0.000 -0.710 -1.938 0.000 -0.544 -1.935 0.000 -0.378 -1.929 0.000 -0.213 -1.919 0.000 -0.048 -1.904 0.000 0.117 -1.883 0.000 0.280 -1.856 0.000 0.442 -1.820 0.000 0.601 -1.773 0.000 0.755 -1.711 0.000 0.899 -1.629 0.000 1.024 -1.522 0.000 1.116 -1.384 0.000 1.159 -1.225 0.000 1.163 -1.060 0.000 1.163 -0.894 0.000 1.163 -0.730 0.012 1.163 -0.615 0.130 1.163 -0.519 0.265 1.163 -0.388 0.357 1.163 -0.252 0.260 1.163 -0.153 0.120 1.163 -0.029 0.005 1.179 0.142 0.000 1.260 0.291 0.000 1.409 0.372 0.000 1.579 0.388 -0.005 1.703 0.388 -0.120 1.803 0.388 -0.260 1.938 0.388 -0.357 2.070 0.388 -0.263 2.168 0.388 -0.127 2.285 0.388 -0.009 2.451 0.400 0.000 2.601 0.470 0.000 2.690 0.610 0.000 2.713 0.775 0.000 2.690 0.941 0.000 2.601 1.080 0.000 2.451 1.151 0.000 2.285 1.163 0.009 2.168 1.163 0.127 2.070 1.163 0.263 1.938 1.163 0.357 1.804 1.163 0.262 1.706 1.163 0.124 1.585 1.163 0.007 1.417 1.163 0.000 1.247 1.163 0.000 1.078 1.163 0.000 0.909 1.163 0.000 0.740 1.163 -0.007 0.620 1.163 -0.124 0.521 1.163 -0.262 0.388 1.163 -0.357 0.263 1.163 -0.273 0.172 1.163 -0.146 0.071 1.163 -0.029 -0.071 1.163 0.029 -0.172 1.163 0.146 -0.263 1.163 0.273 -0.388 1.163 0.357 -0.523 1.163 0.260 -0.622 1.163 0.120 -0.747 1.163 0.005 -0.917 1.147 0.000 -1.066 1.066 0.000 -1.147 0.917 0.000 -1.163 0.747 -0.005 -1.163 0.622 -0.120 -1.163 0.523 -0.260 -1.163 0.388 -0.357 -1.163 0.263 -0.273 -1.163 0.172 -0.146 -1.163 0.071 -0.029 -1.163 -0.071 0.029 -1.163 -0.172 0.146 -1.163 -0.263 0.273 -1.163 -0.388 0.357 -1.163 -0.520 0.263 -1.163 -0.618 0.127 -1.163 -0.735 0.009 -1.139 -0.898 0.000 -1.034 -1.026 0.000 -0.885 -1.100 0.000 -0.722 -1.139 0.000 -0.555 -1.158 0.000 -0.388 -1.163 0.000 -0.220 -1.158 0.000 -0.053 -1.139 0.000 0.109 -1.100 0.000 0.259 -1.026 0.000 0.364 -0.898 0.000 0.388 -0.735 -0.009 0.388 -0.618 -0.127 0.388 -0.520 -0.263 0.388 -0.388 -0.357 0.388 -0.254 -0.262 0.388 -0.155 -0.124 0.388 -0.035 -0.007 0.388 0.133 0.000 0.388 0.303 0.000 0.388 0.472 0.000 0.388 0.642 0.000 0.388 0.810 0.007 0.388 0.931 0.124 0.388 1.029 0.262 0.388 1.163 0.357 0.388 1.295 0.263 0.388 1.393 0.127 0.388 1.510 0.009 0.411 1.673 0.000 0.516 1.802 0.000 0.666 1.876 0.000 0.829 1.914 0.000 0.995 1.933 0.000 1.163 1.938 0.000 1.330 1.933 0.000 1.497 1.914 0.000 1.660 1.876 0.000 1.809 1.802 0.000 1.914 1.673 0.000 1.938 1.510 -0.009 1.938 1.393 -0.127 1.938 1.295 -0.263 1.938 1.163 -0.357 1.938 1.038 -0.273 1.938 0.947 -0.146 1.938 0.846 -0.029 1.938 0.704 0.029 1.938 0.604 0.146 1.938 0.513 0.273 1.938 0.388 0.357 1.938 0.252 0.260 1.938 0.153 0.120 1.938 0.029 0.005 1.922 -0.142 0.000 1.841 -0.291 0.000 1.692 -0.372 0.000 1.522 -0.388 -0.005 1.398 -0.388 -0.120 1.298 -0.388 -0.260))
    ("8_4" 8 0.258 (1.550 -0.517 -0.475 1.550 -0.367 -0.383 1.550 -0.258 -0.238 1.550 -0.150 -0.092 1.550 0.000 0.000 1.550 0.150 0.092 1.550 0.258 0.238 1.550 0.367 0.383 1.550 0.517 0.475 1.550 0.673 0.376 1.550 0.786 0.222 1.550 0.902 0.071 1.549 1.071 0.000 1.518 1.258 0.000 1.421 1.421 0.000 1.258 1.518 0.000 1.071 1.549 0.000 0.902 1.550 -0.071 0.786 1.550 -0.222 0.673 1.550 -0.376 0.517 1.550 -0.475 0.367 1.550 -0.383 0.258 1.550 -0.238 0.150 1.550 -0.092 0.000 1.550 0.000 -0.150 1.550 0.092 -0.258 1.550 0.238 -0.367 1.550 0.383 -0.517 1.550 0.475 -0.673 1.550 0.376 -0.786 1.550 0.221 -0.903 1.550 0.070 -1.073 1.548 0.000 -1.253 1.489 0.000 -1.386 1.353 0.000 -1.466 1.180 0.000 -1.513 0.995 0.000 -1.538 0.805 0.000 -1.549 0.614 0.000 -1.550 0.423 0.000 -1.550 0.231 0.000 -1.550 0.040 0.000 -1.550 -0.130 -0.070 -1.550 -0.247 -0.221 -1.550 -0.360 -0.375 -1.550 -0.517 -0.475 -1.550 -0.667 -0.383 -1.550 -0.775 -0.238 -1.550 -0.883 -0.092 -1.550 -1.033 0.000 -1.550 -1.183 0.092 -1.550 -1.292 0.238 -1.550 -1.400 0.383 -1.550 -1.550 0.475 -1.550 -1.709 0.372 -1.550 -1.824 0.214 -1.550 -1.946 0.062 -1.548 -2.123 0.000 -1.510 -2.314 0.000 -1.400 -2.473 0.000 -1.227 -2.560 0.000 -1.033 -2.583 0.000 -0.840 -2.560 0.000 -0.666 -2.473 0.000 -0.557 -2.314 0.000 -0.518 -2.123 0.000 -0.517 -1.946 -0.062 -0.517 -1.824 -0.214 -0.517 -1.709 -0.372 -0.517 -1.550 -0.475 -0.517 -1.400 -0.383 -0.517 -1.292 -0.238 -0.517 -1.183 -0.092 -0.517 -1.033 0.000 -0.517 -0.883 0.092 -0.517 -0.775 0.238 -0.517 -0.667 0.383 -0.517 -0.517 0.475 -0.517 -0.360 0.376 -0.517 -0.247 0.222 -0.517 -0.130 0.071 -0.517 0.039 0.000 -0.517 0.230 0.000 -0.517 0.421 0.000 -0.517 0.612 0.000 -0.517 0.803 0.000 -0.517 0.994 0.000 -0.517 1.163 -0.071 -0.517 1.280 -0.222 -0.517 1.394 -0.376 -0.517 1.550 -0.475 -0.517 1.709 -0.372 -0.517 1.824 -0.214 -0.517 1.946 -0.062 -0.515 2.123 0.000 -0.477 2.314 0.000 -0.367 2.473 0.000 -0.194 2.560 0.000 0.000 2.583 0.000 0.194 2.560 0.000 0.367 2.473 0.000 0.477 2.314 0.000 0.515 2.123 0.000 0.517 1.946 0.062 0.517 1.824 0.214 0.517 1.709 0.372 0.517 1.550 0.475 0.517 1.394 0.376 0.517 1.281 0.222 0.517 1.164 0.071 0.517 0.996 0.000 0.549 0.808 0.000 0.646 0.646 0.000 0.808 0.549 0.000 0.996 0.517 0.000 1.164 0.517 -0.071 1.281 0.517 -0.222 1.394 0.517 -0.376 1.550 0.517 -0.475 1.709 0.517 -0.372 1.824 0.517 -0.214 1.946 0.517 -0.062 2.123 0.515 0.000 2.314 0.477 0.000 2.473 0.367 0.000 2.560 0.194 0.000 2.583 -0.000 0.000 2.560 -0.194 0.000 2.473 -0.367 0.000 2.314 -0.477 0.000 2.123 -0.515 0.000 1.946 -0.517 0.062 1.824 -0.517 0.214 1.709 -0.517 0.372 1.550 -0.517 0.475 1.394 -0.517 0.376 1.280 -0.517 0.222 1.163 -0.517 0.071 0.994 -0.517 0.000 0.803 -0.517 0.000 0.612 -0.517 0.000 0.421 -0.517 0.000 0.230 -0.517 0.000 0.039 -0.517 0.000 -0.130 -0.517 -0.071 -0.247 -0.517 -0.222 -0.360 -0.517 -0.376 -0.517 -0.517 -0.475 -0.667 -0.517 -0.383 -0.775 -0.517 -0.238 -0.883 -0.517 -0.092 -1.033 -0.517 0.000 -1.183 -0.517 0.092 -1.292 -0.517 0.238 -1.400 -0.517 0.383 -1.550 -0.517 0.475 -1.709 -0.517 0.372 -1.824 -0.517 0.214 -1.946 -0.517 0.062 -2.123 -0.518 0.000 -2.314 -0.557 0.000 -2.473 -0.666 0.000 -2.560 -0.840 0.000 -2.583 -1.033 0.000 -2.560 -1.227 0.000 -2.473 -1.400 0.000 -2.314 -1.510 0.000 -2.123 -1.548 0.000 -1.946 -1.550 -0.062 -1.824 -1.550 -0.214 -1.709 -1.550 -0.372 -1.550 -1.550 -0.475 -1.400 -1.550 -0.383 -1.292 -1.550 -0.238 -1.183 -1.550 -0.092 -1.033 -1.550 0.000 -0.883 -1.550 0.092 -0.775 -1.550 0.238 -0.667 -1.550 0.383 -0.517 -1.550 0.475 -0.360 -1.550 0.375 -0.247 -1.550 0.221 -0.130 -1.550 0.070 0.040 -1.550 0.000 0.231 -1.550 0.000 0.423 -1.550 0.000 0.614 -1.549 0.000 0.805 -1.538 0.000 0.995 -1.513 0.000 1.180 -1.466 0.000 1.353 -1.386 0.000 1.489 -1.253 0.000 1.548 -1.073 0.000 1.550 -0.903 -0.070 1.550 -0.786 -0.221 1.550 -0.673 -0.376))
    ("8_5" 8 0.265 (-1.593 -0.531 0.488 -1.593 -0.360 0.374 -1.593 -0.235 0.201 -1.593 -0.098 0.040 -1.593 0.105 0.000 -1.593 0.318 0.000 -1.593 0.531 0.000 -1.593 0.744 0.000 -1.593 0.956 0.000 -1.593 1.159 -0.040 -1.593 1.297 -0.201 -1.593 1.422 -0.374 -1.593 1.593 -0.488 -1.593 1.760 -0.378 -1.593 1.881 -0.211 -1.593 2.012 -0.051 -1.586 2.204 0.000 -1.501 2.390 0.000 -1.339 2.516 0.000 -1.146 2.589 0.000 -0.943 2.629 0.000 -0.738 2.649 0.000 -0.531 2.655 0.000 -0.324 2.649 0.000 -0.119 2.629 0.000 0.084 2.589 0.000 0.277 2.516 0.000 0.439 2.390 0.000 0.524 2.204 0.000 0.531 2.012 0.051 0.531 1.881 0.211 0.531 1.760 0.378 0.531 1.593 0.488 0.531 1.421 0.373 0.531 1.297 0.201 0.531 1.159 0.039 0.531 0.965 -0.039 0.531 0.827 -0.201 0.531 0.702 -0.373 0.531 0.531 -0.488 0.531 0.359 -0.373 0.531 0.234 -0.199 0.531 0.095 -0.038 0.525 -0.110 0.000 0.462 -0.313 0.000 0.313 -0.462 0.000 0.110 -0.525 0.000 -0.095 -0.531 0.038 -0.234 -0.531 0.199 -0.359 -0.531 0.373 -0.531 -0.531 0.488 -0.702 -0.531 0.373 -0.827 -0.531 0.201 -0.965 -0.531 0.039 -1.159 -0.531 -0.039 -1.297 -0.531 -0.201 -1.421 -0.531 -0.373 -1.593 -0.531 -0.488 -1.760 -0.531 -0.378 -1.881 -0.531 -0.211 -2.012 -0.531 -0.051 -2.204 -0.524 0.000 -2.390 -0.439 0.000 -2.516 -0.277 0.000 -2.589 -0.084 0.000 -2.629 0.119 0.000 -2.649 0.324 0.000 -2.655 0.531 0.000 -2.649 0.738 0.000 -2.629 0.943 0.000 -2.589 1.146 0.000 -2.516 1.339 0.000 -2.390 1.501 0.000 -2.204 1.586 0.000 -2.012 1.593 0.051 -1.881 1.593 0.211 -1.760 1.593 0.378 -1.593 1.593 0.488 -1.422 1.593 0.374 -1.297 1.593 0.201 -1.159 1.593 0.040 -0.956 1.593 0.000 -0.744 1.593 0.000 -0.531 1.593 0.000 -0.318 1.593 0.000 -0.105 1.593 0.000 0.098 1.593 -0.040 0.235 1.593 -0.201 0.360 1.593 -0.374 0.531 1.593 -0.488 0.703 1.593 -0.373 0.828 1.593 -0.199 0.967 1.593 -0.038 1.172 1.586 0.000 1.375 1.524 0.000 1.524 1.375 0.000 1.586 1.172 0.000 1.593 0.967 0.038 1.593 0.828 0.199 1.593 0.703 0.373 1.593 0.531 0.488 1.593 0.360 0.374 1.593 0.235 0.201 1.593 0.098 0.040 1.593 -0.105 0.000 1.593 -0.318 0.000 1.593 -0.531 0.000 1.593 -0.744 0.000 1.593 -0.956 0.000 1.593 -1.159 -0.040 1.593 -1.297 -0.201 1.593 -1.422 -0.374 1.593 -1.593 -0.488 1.593 -1.760 -0.378 1.593 -1.881 -0.211 1.593 -2.012 -0.051 1.586 -2.204 0.000 1.501 -2.390 0.000 1.339 -2.516 0.000 1.146 -2.589 0.000 0.943 -2.629 0.000 0.738 -2.649 0.000 0.531 -2.655 0.000 0.324 -2.649 0.000 0.119 -2.629 0.000 -0.084 -2.589 0.000 -0.277 -2.516 0.000 -0.439 -2.390 0.000 -0.524 -2.204 0.000 -0.531 -2.012 0.051 -0.531 -1.881 0.211 -0.531 -1.760 0.378 -0.531 -1.593 0.488 -0.531 -1.421 0.373 -0.531 -1.297 0.201 -0.531 -1.159 0.039 -0.531 -0.965 -0.039 -0.531 -0.827 -0.201 -0.531 -0.702 -0.373 -0.531 -0.531 -0.488 -0.531 -0.359 -0.373 -0.531 -0.234 -0.199 -0.531 -0.095 -0.038 -0.525 0.110 0.000 -0.462 0.313 0.000 -0.313 0.462 0.000 -0.110 0.525 0.000 0.095 0.531 0.038 0.234 0.531 0.199 0.359 0.531 0.373 0.531 0.531 0.488 0.702 0.531 0.373 0.827 0.531 0.201 0.965 0.531 0.039 1.159 0.531 -0.039 1.297 0.531 -0.201 1.421 0.531 -0.373 1.593 0.531 -0.488 1.760 0.531 -0.378 1.881 0.531 -0.211 2.012 0.531 -0.051 2.204 0.524 0.000 2.390 0.439 0.000 2.516 0.277 0.000 2.589 0.084 0.000 2.629 -0.119 0.000 2.649 -0.324 0.000 2.655 -0.531 0.000 2.649 -0.738 0.000 2.629 -0.943 0.000 2.589 -1.146 0.000 2.516 -1.339 0.000 2.390 -1.501 0.000 2.204 -1.586 0.000 2.012 -1.593 0.051 1.881 -1.593 0.211 1.760 -1.593 0.378 1.593 -1.593 0.488 1.422 -1.593 0.374 1.297 -1.593 0.201 1.159 -1.593 0.040 0.956 -1.593 0.000 0.744 -1.593 0.000 0.531 -1.593 0.000 0.318 -1.593 0.000 0.105 -1.593 0.000 -0.098 -1.593 -0.040 -0.235 -1.593 -0.201 -0.360 -1.593 -0.374 -0.531 -1.593 -0.488 -0.703 -1.593 -0.373 -0.828 -1.593 -0.199 -0.967 -1.593 -0.038 -1.172 -1.586 0.000 -1.375 -1.524 0.000 -1.524 -1.375 0.000 -1.586 -1.172 0.000 -1.593 -0.967 0.038 -1.593 -0.828 0.199 -1.593 -0.703 0.373))
    ("8_6" 8 0.222 (1.775 0.444 -0.408 1.632 0.444 -0.312 1.528 0.444 -0.168 1.413 0.444 -0.033 1.251 0.444 0.033 1.135 0.444 0.168 1.031 0.444 0.312 0.888 0.444 0.408 0.744 0.444 0.312 0.640 0.444 0.166 0.523 0.444 0.031 0.352 0.439 0.000 0.182 0.387 0.000 0.057 0.262 0.000 0.005 0.092 0.000 0.000 -0.079 -0.031 0.000 -0.196 -0.166 0.000 -0.300 -0.312 0.000 -0.444 -0.408 0.000 -0.588 -0.311 0.000 -0.692 -0.166 0.000 -0.809 -0.031 -0.005 -0.981 0.000 -0.058 -1.151 0.000 -0.184 -1.275 0.000 -0.354 -1.327 0.000 -0.533 -1.327 0.000 -0.704 -1.275 0.000 -0.830 -1.151 0.000 -0.882 -0.981 0.000 -0.888 -0.809 0.031 -0.888 -0.692 0.166 -0.888 -0.588 0.311 -0.888 -0.444 0.408 -0.888 -0.301 0.312 -0.888 -0.197 0.168 -0.888 -0.082 0.033 -0.888 0.088 0.000 -0.888 0.266 0.000 -0.888 0.444 0.000 -0.888 0.622 0.000 -0.888 0.800 0.000 -0.888 0.969 -0.033 -0.888 1.085 -0.168 -0.888 1.189 -0.312 -0.888 1.332 -0.408 -0.888 1.475 -0.311 -0.888 1.580 -0.166 -0.888 1.697 -0.031 -0.893 1.869 0.000 -0.946 2.039 0.000 -1.072 2.163 0.000 -1.242 2.214 0.000 -1.421 2.214 0.000 -1.592 2.163 0.000 -1.717 2.039 0.000 -1.770 1.869 0.000 -1.775 1.697 0.031 -1.775 1.580 0.166 -1.775 1.475 0.311 -1.775 1.332 0.408 -1.775 1.183 0.306 -1.775 1.075 0.154 -1.775 0.948 0.019 -1.775 0.766 0.000 -1.775 0.579 0.000 -1.775 0.393 0.000 -1.766 0.207 0.000 -1.742 0.022 0.000 -1.693 -0.157 0.000 -1.602 -0.319 0.000 -1.452 -0.425 0.000 -1.271 -0.444 -0.019 -1.145 -0.444 -0.154 -1.036 -0.444 -0.306 -0.888 -0.444 -0.408 -0.745 -0.444 -0.312 -0.640 -0.444 -0.168 -0.525 -0.444 -0.033 -0.363 -0.444 0.033 -0.247 -0.444 0.168 -0.143 -0.444 0.312 0.000 -0.444 0.408 0.144 -0.444 0.312 0.248 -0.444 0.166 0.365 -0.444 0.031 0.536 -0.439 0.000 0.706 -0.387 0.000 0.830 -0.262 0.000 0.882 -0.092 0.000 0.888 0.079 -0.031 0.888 0.196 -0.166 0.888 0.300 -0.312 0.888 0.444 -0.408 0.888 0.587 -0.312 0.888 0.691 -0.168 0.888 0.807 -0.033 0.888 0.969 0.033 0.888 1.084 0.168 0.888 1.188 0.312 0.888 1.332 0.408 0.888 1.475 0.311 0.888 1.580 0.166 0.888 1.697 0.031 0.893 1.869 0.000 0.946 2.039 0.000 1.072 2.163 0.000 1.242 2.214 0.000 1.421 2.214 0.000 1.592 2.163 0.000 1.717 2.039 0.000 1.770 1.869 0.000 1.775 1.697 -0.031 1.775 1.580 -0.166 1.775 1.475 -0.311 1.775 1.332 -0.408 1.775 1.188 -0.312 1.775 1.084 -0.168 1.775 0.969 -0.033 1.775 0.807 0.033 1.775 0.691 0.168 1.775 0.587 0.312 1.775 0.444 0.408 1.775 0.296 0.306 1.775 0.187 0.155 1.775 0.061 0.019 1.775 -0.121 0.000 1.775 -0.307 0.000 1.775 -0.493 0.000 1.775 -0.680 0.000 1.775 -0.866 0.000 1.766 -1.051 0.000 1.732 -1.234 0.000 1.668 -1.409 0.000 1.574 -1.569 0.000 1.453 -1.710 0.000 1.310 -1.828 0.000 1.151 -1.926 0.000 0.982 -2.004 0.000 0.807 -2.066 0.000 0.627 -2.114 0.000 0.445 -2.152 0.000 0.261 -2.179 0.000 0.076 -2.199 0.000 -0.110 -2.211 0.000 -0.296 -2.218 0.000 -0.482 -2.219 0.000 -0.668 -2.215 0.000 -0.854 -2.203 0.000 -1.039 -2.182 0.000 -1.223 -2.152 0.000 -1.404 -2.111 0.000 -1.582 -2.057 0.000 -1.755 -1.989 0.000 -1.921 -1.904 0.000 -2.076 -1.801 0.000 -2.217 -1.680 0.000 -2.340 -1.540 0.000 -2.443 -1.386 0.000 -2.525 -1.219 0.000 -2.586 -1.043 0.000 -2.628 -0.862 0.000 -2.653 -0.677 0.000 -2.663 -0.492 0.000 -2.662 -0.306 0.000 -2.659 -0.119 0.000 -2.652 0.067 0.000 -2.642 0.252 0.000 -2.626 0.438 0.000 -2.603 0.623 0.000 -2.571 0.806 0.000 -2.525 0.986 0.000 -2.454 1.158 0.000 -2.334 1.298 0.000 -2.158 1.332 -0.019 -2.032 1.332 -0.155 -1.924 1.332 -0.306 -1.775 1.332 -0.408 -1.632 1.332 -0.312 -1.528 1.332 -0.168 -1.413 1.332 -0.033 -1.251 1.332 0.033 -1.135 1.332 0.168 -1.031 1.332 0.312 -0.888 1.332 0.408 -0.745 1.332 0.312 -0.641 1.332 0.168 -0.525 1.332 0.033 -0.356 1.332 0.000 -0.178 1.332 0.000 0.000 1.332 0.000 0.178 1.332 0.000 0.356 1.332 0.000 0.525 1.332 -0.033 0.641 1.332 -0.168 0.745 1.332 -0.312 0.888 1.332 -0.408 1.031 1.332 -0.312 1.135 1.332 -0.168 1.251 1.332 -0.033 1.413 1.332 0.033 1.528 1.332 0.168 1.632 1.332 0.312 1.775 1.332 0.408 1.919 1.332 0.311 2.024 1.332 0.166 2.141 1.332 0.031 2.312 1.326 0.000 2.482 1.273 0.000 2.607 1.148 0.000 2.658 0.977 0.000 2.658 0.798 0.000 2.607 0.628 0.000 2.482 0.502 0.000 2.312 0.449 0.000 2.141 0.444 -0.031 2.024 0.444 -0.166 1.919 0.444 -0.311))
    ("8_7" 8 0.227 (1.819 0.909 0.418 1.672 0.909 0.320 1.566 0.909 0.172 1.448 0.909 0.034 1.274 0.909 0.000 1.092 0.909 0.000 0.909 0.909 0.000 0.727 0.909 0.000 0.545 0.909 0.000 0.371 0.909 -0.034 0.253 0.909 -0.172 0.147 0.909 -0.320 0.000 0.909 -0.418 -0.147 0.909 -0.320 -0.253 0.909 -0.172 -0.372 0.909 -0.034 -0.538 0.909 0.034 -0.656 0.909 0.172 -0.763 0.909 0.320 -0.909 0.909 0.418 -1.057 0.909 0.319 -1.164 0.909 0.170 -1.284 0.909 0.032 -1.459 0.904 0.000 -1.634 0.850 0.000 -1.761 0.721 0.000 -1.814 0.546 0.000 -1.814 0.363 0.000 -1.761 0.188 0.000 -1.634 0.060 0.000 -1.459 0.006 0.000 -1.284 0.000 -0.032 -1.164 0.000 -0.170 -1.057 0.000 -0.319 -0.909 0.000 -0.418 -0.763 0.000 -0.320 -0.656 0.000 -0.172 -0.538 0.000 -0.034 -0.372 0.000 0.034 -0.253 0.000 0.172 -0.147 0.000 0.320 0.000 0.000 0.418 0.147 0.000 0.319 0.254 0.000 0.171 0.373 0.000 0.032 0.549 -0.005 0.000 0.723 -0.059 0.000 0.851 -0.187 0.000 0.904 -0.361 0.000 0.909 -0.536 -0.032 0.909 -0.655 -0.171 0.909 -0.762 -0.319 0.909 -0.909 -0.418 0.909 -1.057 -0.319 0.909 -1.164 -0.170 0.909 -1.284 -0.032 0.915 -1.459 0.000 0.969 -1.634 0.000 1.098 -1.761 0.000 1.272 -1.814 0.000 1.456 -1.814 0.000 1.630 -1.761 0.000 1.759 -1.634 0.000 1.813 -1.459 0.000 1.819 -1.284 0.032 1.819 -1.164 0.170 1.819 -1.057 0.319 1.819 -0.909 0.418 1.819 -0.763 0.320 1.819 -0.656 0.172 1.819 -0.538 0.034 1.819 -0.364 0.000 1.819 -0.182 0.000 1.819 -0.000 0.000 1.819 0.182 0.000 1.819 0.364 0.000 1.819 0.538 -0.034 1.819 0.656 -0.172 1.819 0.763 -0.320 1.819 0.909 -0.418 1.819 1.058 -0.317 1.819 1.167 -0.165 1.819 1.290 -0.027 1.805 1.469 0.000 1.708 1.626 0.000 1.551 1.724 0.000 1.373 1.778 0.000 1.188 1.806 0.000 1.003 1.817 0.000 0.816 1.817 0.000 0.630 1.806 0.000 0.446 1.778 0.000 0.268 1.724 0.000 0.111 1.626 0.000 0.014 1.469 0.000 0.000 1.290 0.027 0.000 1.167 0.165 0.000 1.058 0.317 0.000 0.909 0.418 0.000 0.763 0.320 0.000 0.656 0.172 0.000 0.538 0.034 0.000 0.372 -0.034 0.000 0.253 -0.172 0.000 0.147 -0.320 0.000 0.000 -0.418 0.000 -0.147 -0.320 0.000 -0.253 -0.172 0.000 -0.372 -0.034 0.000 -0.538 0.034 0.000 -0.656 0.172 0.000 -0.763 0.320 0.000 -0.909 0.418 0.000 -1.057 0.319 0.000 -1.164 0.170 0.000 -1.284 0.031 -0.016 -1.458 0.000 -0.128 -1.600 0.000 -0.290 -1.687 0.000 -0.466 -1.740 0.000 -0.646 -1.774 0.000 -0.828 -1.797 0.000 -1.011 -1.810 0.000 -1.195 -1.817 0.000 -1.379 -1.819 0.000 -1.562 -1.808 0.000 -1.743 -1.778 0.000 -1.918 -1.723 0.000 -2.083 -1.642 0.000 -2.231 -1.533 0.000 -2.358 -1.401 0.000 -2.463 -1.251 0.000 -2.546 -1.087 0.000 -2.609 -0.915 0.000 -2.657 -0.737 0.000 -2.690 -0.557 0.000 -2.712 -0.374 0.000 -2.724 -0.191 0.000 -2.728 -0.008 0.000 -2.726 0.176 0.000 -2.718 0.360 0.000 -2.704 0.543 0.000 -2.682 0.725 0.000 -2.651 0.906 0.000 -2.607 1.084 0.000 -2.548 1.258 0.000 -2.469 1.424 0.000 -2.364 1.574 0.000 -2.228 1.697 0.000 -2.065 1.780 0.000 -1.885 1.816 0.000 -1.702 1.817 0.000 -1.518 1.804 0.000 -1.337 1.774 0.000 -1.163 1.717 0.000 -1.010 1.617 0.000 -0.921 1.459 0.000 -0.909 1.284 -0.031 -0.909 1.164 -0.170 -0.909 1.057 -0.319 -0.909 0.909 -0.418 -0.909 0.763 -0.320 -0.909 0.656 -0.172 -0.909 0.538 -0.034 -0.909 0.372 0.034 -0.909 0.253 0.172 -0.909 0.147 0.320 -0.909 0.000 0.418 -0.909 -0.147 0.319 -0.909 -0.254 0.171 -0.909 -0.373 0.032 -0.904 -0.549 0.000 -0.851 -0.723 0.000 -0.723 -0.851 0.000 -0.549 -0.904 0.000 -0.373 -0.909 -0.032 -0.254 -0.909 -0.171 -0.147 -0.909 -0.319 0.000 -0.909 -0.418 0.147 -0.909 -0.320 0.253 -0.909 -0.172 0.372 -0.909 -0.034 0.538 -0.909 0.034 0.656 -0.909 0.172 0.763 -0.909 0.320 0.909 -0.909 0.418 1.056 -0.909 0.320 1.163 -0.909 0.172 1.281 -0.909 0.034 1.447 -0.909 -0.034 1.565 -0.909 -0.172 1.672 -0.909 -0.320 1.819 -0.909 -0.418 1.968 -0.909 -0.317 2.077 -0.909 -0.165 2.200 -0.909 -0.027 2.379 -0.895 0.000 2.535 -0.799 0.000 2.633 -0.641 0.000 2.687 -0.463 0.000 2.715 -0.279 0.000 2.727 -0.093 0.000 2.727 0.093 0.000 2.715 0.279 0.000 2.687 0.463 0.000 2.633 0.641 0.000 2.535 0.799 0.000 2.379 0.895 0.000 2.200 0.909 0.027 2.077 0.909 0.165 1.968 0.909 0.317))
    ("8_8" 8 0.205 (-0.819 -0.410 0.377 -0.678 -0.410 0.277 -0.574 -0.410 0.131 -0.447 -0.410 0.008 -0.269 -0.410 0.000 -0.090 -0.410 0.000 0.090 -0.410 0.000 0.269 -0.410 0.000 0.447 -0.410 -0.008 0.574 -0.410 -0.131 0.678 -0.410 -0.277 0.819 -0.410 -0.377 0.952 -0.410 -0.288 1.048 -0.410 -0.154 1.156 -0.410 -0.029 1.314 -0.415 0.000 1.470 -0.463 0.000 1.586 -0.578 0.000 1.634 -0.735 0.000 1.639 -0.892 0.029 1.639 -1.000 0.154 1.639 -1.096 0.288 1.639 -1.229 0.377 1.639 -1.369 0.278 1.639 -1.472 0.134 1.639 -1.596 0.010 1.626 -1.771 0.000 1.551 -1.930 0.000 1.404 -2.024 0.000 1.229 -2.048 0.000 1.054 -2.024 0.000 0.907 -1.930 0.000 0.832 -1.771 0.000 0.819 -1.596 -0.010 0.819 -1.472 -0.134 0.819 -1.369 -0.278 0.819 -1.229 -0.377 0.819 -1.097 -0.288 0.819 -1.001 -0.155 0.819 -0.894 -0.030 0.819 -0.745 0.030 0.819 -0.638 0.155 0.819 -0.542 0.288 0.819 -0.410 0.377 0.819 -0.268 0.277 0.819 -0.164 0.131 0.819 -0.037 0.008 0.819 0.141 0.000 0.819 0.320 0.000 0.819 0.499 0.000 0.819 0.678 0.000 0.819 0.856 -0.008 0.819 0.984 -0.131 0.819 1.088 -0.277 0.819 1.229 -0.377 0.819 1.369 -0.278 0.819 1.472 -0.134 0.819 1.596 -0.010 0.806 1.771 0.000 0.732 1.930 0.000 0.584 2.024 0.000 0.410 2.048 0.000 0.235 2.024 0.000 0.088 1.930 0.000 0.013 1.771 0.000 0.000 1.596 0.010 0.000 1.472 0.134 0.000 1.369 0.278 0.000 1.229 0.377 0.000 1.096 0.288 0.000 1.000 0.154 0.000 0.892 0.029 -0.005 0.735 0.000 -0.053 0.578 0.000 -0.168 0.463 0.000 -0.325 0.415 0.000 -0.483 0.410 -0.029 -0.590 0.410 -0.154 -0.687 0.410 -0.288 -0.819 0.410 -0.377 -0.955 0.410 -0.284 -1.053 0.410 -0.146 -1.166 0.410 -0.021 -1.331 0.410 0.000 -1.501 0.410 0.000 -1.670 0.409 0.000 -1.838 0.389 0.000 -1.998 0.333 0.000 -2.137 0.237 0.000 -2.248 0.110 0.000 -2.329 -0.039 0.000 -2.386 -0.198 0.000 -2.423 -0.364 0.000 -2.445 -0.532 0.000 -2.456 -0.701 0.000 -2.458 -0.870 0.000 -2.451 -1.039 0.000 -2.433 -1.208 0.000 -2.403 -1.375 0.000 -2.355 -1.537 0.000 -2.284 -1.691 0.000 -2.185 -1.828 0.000 -2.057 -1.938 0.000 -1.904 -2.010 0.000 -1.738 -2.043 0.000 -1.569 -2.047 0.000 -1.400 -2.038 0.000 -1.232 -2.014 0.000 -1.070 -1.966 0.000 -0.925 -1.880 0.000 -0.834 -1.740 0.000 -0.819 -1.576 0.021 -0.819 -1.463 0.146 -0.819 -1.364 0.284 -0.819 -1.229 0.377 -0.819 -1.097 0.288 -0.819 -1.001 0.155 -0.819 -0.894 0.030 -0.819 -0.745 -0.030 -0.819 -0.638 -0.155 -0.819 -0.542 -0.288 -0.819 -0.410 -0.377 -0.819 -0.277 -0.288 -0.819 -0.181 -0.155 -0.819 -0.075 -0.030 -0.819 0.075 0.030 -0.819 0.181 0.155 -0.819 0.277 0.288 -0.819 0.410 0.377 -0.819 0.542 0.288 -0.819 0.639 0.154 -0.819 0.746 0.029 -0.814 0.904 0.000 -0.766 1.061 0.000 -0.651 1.176 0.000 -0.494 1.224 0.000 -0.336 1.229 -0.029 -0.229 1.229 -0.154 -0.133 1.229 -0.288 0.000 1.229 -0.377 0.132 1.229 -0.288 0.228 1.229 -0.155 0.335 1.229 -0.030 0.484 1.229 0.030 0.591 1.229 0.155 0.687 1.229 0.288 0.819 1.229 0.377 0.956 1.229 0.282 1.056 1.229 0.143 1.172 1.229 0.018 1.340 1.229 0.000 1.512 1.229 0.000 1.683 1.228 0.000 1.853 1.205 0.000 2.013 1.144 0.000 2.151 1.044 0.000 2.260 0.911 0.000 2.339 0.759 0.000 2.393 0.596 0.000 2.427 0.428 0.000 2.448 0.258 0.000 2.457 0.087 0.000 2.457 -0.085 0.000 2.453 -0.257 0.000 2.443 -0.428 0.000 2.425 -0.599 0.000 2.396 -0.768 0.000 2.352 -0.933 0.000 2.279 -1.088 0.000 2.155 -1.205 0.000 1.991 -1.229 -0.018 1.875 -1.229 -0.143 1.775 -1.229 -0.282 1.639 -1.229 -0.377 1.506 -1.229 -0.288 1.410 -1.229 -0.155 1.304 -1.229 -0.030 1.154 -1.229 0.030 1.048 -1.229 0.155 0.951 -1.229 0.288 0.819 -1.229 0.377 0.678 -1.229 0.277 0.574 -1.229 0.131 0.447 -1.229 0.008 0.269 -1.229 0.000 0.090 -1.229 0.000 -0.090 -1.229 0.000 -0.269 -1.229 0.000 -0.447 -1.229 -0.008 -0.574 -1.229 -0.131 -0.678 -1.229 -0.277 -0.819 -1.229 -0.377 -0.959 -1.229 -0.278 -1.062 -1.229 -0.134 -1.187 -1.229 -0.010 -1.361 -1.216 0.000 -1.520 -1.141 0.000 -1.614 -0.994 0.000 -1.639 -0.819 0.000 -1.614 -0.644 0.000 -1.520 -0.497 0.000 -1.361 -0.423 0.000 -1.187 -0.410 0.010 -1.062 -0.410 0.134 -0.959 -0.410 0.278))
    ("8_9" 8 0.207 (0.828 -0.828 -0.381 0.828 -0.962 -0.291 0.828 -1.059 -0.156 0.828 -1.167 -0.031 0.828 -1.318 0.031 0.828 -1.426 0.156 0.828 -1.523 0.291 0.828 -1.656 0.381 0.828 -1.798 0.281 0.828 -1.902 0.135 0.828 -2.028 0.010 0.841 -2.205 0.000 0.917 -2.365 0.000 1.066 -2.460 0.000 1.242 -2.485 0.000 1.419 -2.460 0.000 1.568 -2.365 0.000 1.643 -2.205 0.000 1.656 -2.028 -0.010 1.656 -1.902 -0.135 1.656 -1.798 -0.281 1.656 -1.656 -0.381 1.656 -1.523 -0.291 1.656 -1.426 -0.156 1.656 -1.318 -0.031 1.656 -1.167 0.031 1.656 -1.059 0.156 1.656 -0.962 0.291 1.656 -0.828 0.381 1.656 -0.688 0.284 1.656 -0.586 0.140 1.656 -0.465 0.015 1.656 -0.291 0.000 1.656 -0.115 0.000 1.656 0.061 0.000 1.656 0.237 0.000 1.656 0.413 0.000 1.656 0.589 0.000 1.656 0.765 0.000 1.655 0.941 0.000 1.643 1.116 0.000 1.619 1.291 0.000 1.580 1.463 0.000 1.525 1.630 0.000 1.451 1.789 0.000 1.357 1.938 0.000 1.242 2.071 0.000 1.109 2.186 0.000 0.960 2.280 0.000 0.801 2.354 0.000 0.633 2.409 0.000 0.462 2.447 0.000 0.287 2.471 0.000 0.112 2.483 0.000 -0.064 2.484 0.000 -0.240 2.480 0.000 -0.416 2.470 0.000 -0.591 2.452 0.000 -0.765 2.426 0.000 -0.937 2.388 0.000 -1.105 2.336 0.000 -1.266 2.265 0.000 -1.414 2.170 0.000 -1.536 2.043 0.000 -1.618 1.889 0.000 -1.654 1.717 0.000 -1.656 1.541 0.000 -1.656 1.365 0.000 -1.656 1.191 -0.014 -1.656 1.070 -0.140 -1.656 0.968 -0.284 -1.656 0.828 -0.381 -1.656 0.687 -0.281 -1.656 0.582 -0.135 -1.656 0.457 -0.010 -1.643 0.280 0.000 -1.568 0.120 0.000 -1.419 0.024 0.000 -1.242 0.000 0.000 -1.066 0.024 0.000 -0.917 0.120 0.000 -0.841 0.280 0.000 -0.828 0.457 0.010 -0.828 0.582 0.135 -0.828 0.687 0.281 -0.828 0.828 0.381 -0.828 0.970 0.281 -0.828 1.074 0.135 -0.828 1.200 0.010 -0.815 1.376 0.000 -0.740 1.537 0.000 -0.591 1.632 0.000 -0.414 1.656 0.000 -0.237 1.632 0.000 -0.088 1.537 0.000 -0.013 1.376 0.000 0.000 1.200 -0.010 0.000 1.074 -0.135 0.000 0.970 -0.281 0.000 0.828 -0.381 0.000 0.685 -0.280 0.000 0.580 -0.132 0.000 0.452 -0.008 0.000 0.272 0.000 0.000 0.091 0.000 0.000 -0.091 0.000 0.000 -0.272 0.000 0.000 -0.452 0.008 0.000 -0.580 0.132 0.000 -0.685 0.280 0.000 -0.828 0.381 0.000 -0.973 0.278 0.000 -1.079 0.128 0.000 -1.212 0.005 0.017 -1.394 0.000 0.104 -1.553 0.000 0.263 -1.639 0.000 0.445 -1.656 -0.005 0.577 -1.656 -0.128 0.684 -1.656 -0.278 0.828 -1.656 -0.381 0.962 -1.656 -0.291 1.059 -1.656 -0.156 1.167 -1.656 -0.031 1.318 -1.656 0.031 1.426 -1.656 0.156 1.523 -1.656 0.291 1.656 -1.656 0.381 1.798 -1.656 0.281 1.902 -1.656 0.135 2.028 -1.656 0.010 2.205 -1.643 0.000 2.365 -1.568 0.000 2.460 -1.419 0.000 2.485 -1.242 0.000 2.460 -1.066 0.000 2.365 -0.917 0.000 2.205 -0.841 0.000 2.028 -0.828 -0.010 1.902 -0.828 -0.135 1.798 -0.828 -0.281 1.656 -0.828 -0.381 1.523 -0.828 -0.291 1.426 -0.828 -0.156 1.318 -0.828 -0.031 1.167 -0.828 0.031 1.059 -0.828 0.156 0.962 -0.828 0.291 0.828 -0.828 0.381 0.695 -0.828 0.291 0.597 -0.828 0.156 0.490 -0.828 0.031 0.339 -0.828 -0.031 0.231 -0.828 -0.156 0.134 -0.828 -0.291 0.000 -0.828 -0.381 -0.139 -0.828 -0.285 -0.241 -0.828 -0.143 -0.360 -0.828 -0.016 -0.531 -0.828 0.000 -0.706 -0.828 0.000 -0.881 -0.828 0.000 -1.055 -0.828 0.000 -1.230 -0.828 0.000 -1.404 -0.824 0.000 -1.579 -0.811 0.000 -1.751 -0.784 0.000 -1.920 -0.740 0.000 -2.082 -0.675 0.000 -2.229 -0.581 0.000 -2.350 -0.456 0.000 -2.433 -0.303 0.000 -2.476 -0.134 0.000 -2.485 0.040 0.000 -2.477 0.215 0.000 -2.454 0.388 0.000 -2.409 0.556 0.000 -2.325 0.709 0.000 -2.186 0.810 0.000 -2.016 0.828 0.016 -1.897 0.828 0.143 -1.795 0.828 0.285 -1.656 0.828 0.381 -1.523 0.828 0.291 -1.426 0.828 0.156 -1.318 0.828 0.031 -1.167 0.828 -0.031 -1.059 0.828 -0.156 -0.962 0.828 -0.291 -0.828 0.828 -0.381 -0.695 0.828 -0.291 -0.597 0.828 -0.156 -0.490 0.828 -0.031 -0.339 0.828 0.031 -0.231 0.828 0.156 -0.134 0.828 0.291 0.000 0.828 0.381 0.138 0.828 0.285 0.240 0.828 0.144 0.357 0.828 0.017 0.526 0.811 0.000 0.666 0.712 0.000 0.751 0.561 0.000 0.797 0.393 0.000 0.820 0.221 0.000 0.828 0.047 0.000 0.828 -0.126 0.000 0.828 -0.300 0.000 0.828 -0.471 -0.018 0.828 -0.589 -0.144 0.828 -0.690 -0.285))
    ("8_10" 8 0.265 (0.531 -0.531 0.488 0.531 -0.703 0.372 0.531 -0.828 0.198 0.531 -0.968 0.037 0.524 -1.173 0.000 0.461 -1.377 0.000 0.311 -1.525 0.000 0.107 -1.587 0.000 -0.107 -1.587 0.000 -0.311 -1.525 0.000 -0.461 -1.377 0.000 -0.524 -1.173 0.000 -0.531 -0.968 -0.037 -0.531 -0.828 -0.198 -0.531 -0.703 -0.372 -0.531 -0.531 -0.488 -0.531 -0.360 -0.373 -0.531 -0.235 -0.201 -0.531 -0.097 -0.039 -0.531 0.097 0.039 -0.531 0.235 0.201 -0.531 0.360 0.373 -0.531 0.531 0.488 -0.531 0.702 0.373 -0.531 0.827 0.201 -0.531 0.965 0.039 -0.531 1.159 -0.039 -0.531 1.297 -0.201 -0.531 1.421 -0.373 -0.531 1.593 -0.488 -0.531 1.760 -0.378 -0.531 1.881 -0.211 -0.531 2.012 -0.051 -0.524 2.204 0.000 -0.439 2.390 0.000 -0.277 2.516 0.000 -0.084 2.589 0.000 0.119 2.629 0.000 0.324 2.649 0.000 0.531 2.655 0.000 0.738 2.649 0.000 0.943 2.629 0.000 1.146 2.589 0.000 1.339 2.516 0.000 1.501 2.390 0.000 1.586 2.204 0.000 1.593 2.012 0.051 1.593 1.881 0.211 1.593 1.760 0.378 1.593 1.593 0.488 1.593 1.422 0.374 1.593 1.297 0.201 1.593 1.159 0.040 1.593 0.956 0.000 1.593 0.744 0.000 1.593 0.531 0.000 1.593 0.318 0.000 1.593 0.105 0.000 1.593 -0.098 -0.040 1.593 -0.235 -0.201 1.593 -0.360 -0.374 1.593 -0.531 -0.488 1.593 -0.700 -0.376 1.593 -0.822 -0.207 1.593 -0.955 -0.047 1.593 -1.152 0.000 1.593 -1.361 0.000 1.593 -1.570 0.000 1.579 -1.778 0.000 1.527 -1.980 0.000 1.429 -2.164 0.000 1.289 -2.318 0.000 1.117 -2.436 0.000 0.926 -2.522 0.000 0.726 -2.581 0.000 0.521 -2.620 0.000 0.313 -2.643 0.000 0.104 -2.653 0.000 -0.104 -2.653 0.000 -0.313 -2.643 0.000 -0.521 -2.620 0.000 -0.726 -2.581 0.000 -0.926 -2.522 0.000 -1.117 -2.436 0.000 -1.289 -2.318 0.000 -1.429 -2.164 0.000 -1.527 -1.980 0.000 -1.579 -1.778 0.000 -1.593 -1.570 0.000 -1.593 -1.361 0.000 -1.593 -1.152 0.000 -1.593 -0.955 0.047 -1.593 -0.822 0.207 -1.593 -0.700 0.376 -1.593 -0.531 0.488 -1.593 -0.360 0.373 -1.593 -0.235 0.201 -1.593 -0.097 0.039 -1.593 0.097 -0.039 -1.593 0.235 -0.201 -1.593 0.360 -0.373 -1.593 0.531 -0.488 -1.593 0.703 -0.373 -1.593 0.828 -0.199 -1.593 0.967 -0.038 -1.586 1.172 0.000 -1.524 1.375 0.000 -1.375 1.524 0.000 -1.172 1.586 0.000 -0.967 1.593 0.038 -0.828 1.593 0.199 -0.703 1.593 0.373 -0.531 1.593 0.488 -0.360 1.593 0.374 -0.235 1.593 0.201 -0.098 1.593 0.040 0.105 1.593 0.000 0.318 1.593 0.000 0.531 1.593 0.000 0.744 1.593 0.000 0.956 1.593 0.000 1.159 1.593 -0.040 1.297 1.593 -0.201 1.422 1.593 -0.374 1.593 1.593 -0.488 1.760 1.593 -0.378 1.881 1.593 -0.211 2.012 1.593 -0.051 2.204 1.586 0.000 2.390 1.501 0.000 2.516 1.339 0.000 2.589 1.146 0.000 2.629 0.943 0.000 2.649 0.738 0.000 2.655 0.531 0.000 2.649 0.324 0.000 2.629 0.119 0.000 2.589 -0.084 0.000 2.516 -0.277 0.000 2.390 -0.439 0.000 2.204 -0.524 0.000 2.012 -0.531 0.051 1.881 -0.531 0.211 1.760 -0.531 0.378 1.593 -0.531 0.488 1.421 -0.531 0.373 1.297 -0.531 0.201 1.159 -0.531 0.039 0.965 -0.531 -0.039 0.827 -0.531 -0.201 0.702 -0.531 -0.373 0.531 -0.531 -0.488 0.360 -0.531 -0.373 0.235 -0.531 -0.201 0.097 -0.531 -0.039 -0.097 -0.531 0.039 -0.235 -0.531 0.201 -0.360 -0.531 0.373 -0.531 -0.531 0.488 -0.702 -0.531 0.373 -0.827 -0.531 0.201 -0.965 -0.531 0.039 -1.159 -0.531 -0.039 -1.297 -0.531 -0.201 -1.421 -0.531 -0.373 -1.593 -0.531 -0.488 -1.765 -0.531 -0.372 -1.890 -0.531 -0.198 -2.030 -0.531 -0.037 -2.235 -0.524 0.000 -2.438 -0.461 0.000 -2.587 -0.311 0.000 -2.649 -0.107 0.000 -2.649 0.107 0.000 -2.587 0.311 0.000 -2.438 0.461 0.000 -2.235 0.524 0.000 -2.030 0.531 0.037 -1.890 0.531 0.198 -1.765 0.531 0.372 -1.593 0.531 0.488 -1.421 0.531 0.373 -1.297 0.531 0.201 -1.159 0.531 0.039 -0.965 0.531 -0.039 -0.827 0.531 -0.201 -0.702 0.531 -0.373 -0.531 0.531 -0.488 -0.359 0.531 -0.373 -0.234 0.531 -0.199 -0.095 0.531 -0.038 0.110 0.525 0.000 0.313 0.462 0.000 0.462 0.313 0.000 0.525 0.110 0.000 0.531 -0.095 0.038 0.531 -0.234 0.199 0.531 -0.359 0.373))
    ("8_11" 8 0.222 (0.000 0.444 -0.408 0.000 0.301 -0.312 0.000 0.197 -0.168 0.000 0.082 -0.033 0.000 -0.088 0.000 0.000 -0.266 0.000 0.000 -0.444 0.000 0.000 -0.622 0.000 0.000 -0.800 0.000 0.000 -0.969 0.033 0.000 -1.085 0.168 0.000 -1.189 0.312 0.000 -1.332 0.408 0.000 -1.475 0.311 0.000 -1.580 0.166 0.000 -1.697 0.031 -0.005 -1.869 0.000 -0.058 -2.039 0.000 -0.184 -2.163 0.000 -0.354 -2.214 0.000 -0.533 -2.214 0.000 -0.704 -2.163 0.000 -0.830 -2.039 0.000 -0.882 -1.869 0.000 -0.888 -1.697 -0.031 -0.888 -1.580 -0.166 -0.888 -1.475 -0.311 -0.888 -1.332 -0.408 -0.888 -1.189 -0.312 -0.888 -1.085 -0.168 -0.888 -0.969 -0.033 -0.888 -0.800 0.000 -0.888 -0.622 0.000 -0.888 -0.444 0.000 -0.888 -0.266 0.000 -0.888 -0.088 0.000 -0.888 0.082 0.033 -0.888 0.197 0.168 -0.888 0.301 0.312 -0.888 0.444 0.408 -0.888 0.588 0.312 -0.888 0.692 0.166 -0.888 0.808 0.031 -0.893 0.979 0.000 -0.945 1.149 0.000 -1.070 1.274 0.000 -1.240 1.326 0.000 -1.411 1.332 -0.031 -1.527 1.332 -0.166 -1.632 1.332 -0.312 -1.775 1.332 -0.408 -1.919 1.332 -0.311 -2.024 1.332 -0.166 -2.141 1.332 -0.031 -2.312 1.326 0.000 -2.482 1.273 0.000 -2.607 1.148 0.000 -2.658 0.977 0.000 -2.658 0.798 0.000 -2.607 0.628 0.000 -2.482 0.502 0.000 -2.312 0.449 0.000 -2.141 0.444 0.031 -2.024 0.444 0.166 -1.919 0.444 0.311 -1.775 0.444 0.408 -1.632 0.444 0.312 -1.528 0.444 0.168 -1.413 0.444 0.033 -1.251 0.444 -0.033 -1.135 0.444 -0.168 -1.031 0.444 -0.312 -0.888 0.444 -0.408 -0.745 0.444 -0.312 -0.640 0.444 -0.168 -0.525 0.444 -0.033 -0.363 0.444 0.033 -0.247 0.444 0.168 -0.143 0.444 0.312 0.000 0.444 0.408 0.143 0.444 0.312 0.247 0.444 0.168 0.363 0.444 0.033 0.525 0.444 -0.033 0.640 0.444 -0.168 0.745 0.444 -0.312 0.888 0.444 -0.408 1.031 0.444 -0.312 1.135 0.444 -0.168 1.251 0.444 -0.033 1.413 0.444 0.033 1.528 0.444 0.168 1.632 0.444 0.312 1.775 0.444 0.408 1.920 0.444 0.310 2.026 0.444 0.164 2.144 0.444 0.028 2.317 0.432 0.000 2.470 0.341 0.000 2.567 0.190 0.000 2.621 0.018 0.000 2.650 -0.160 0.000 2.662 -0.340 0.000 2.661 -0.521 0.000 2.631 -0.699 0.000 2.562 -0.865 0.000 2.454 -1.009 0.000 2.313 -1.121 0.000 2.152 -1.203 0.000 1.981 -1.260 0.000 1.805 -1.297 0.000 1.625 -1.319 0.000 1.445 -1.330 0.000 1.265 -1.332 0.000 1.084 -1.332 0.000 0.904 -1.332 0.000 0.723 -1.332 0.000 0.543 -1.332 0.000 0.369 -1.332 -0.029 0.250 -1.332 -0.164 0.145 -1.332 -0.310 0.000 -1.332 -0.408 -0.143 -1.332 -0.312 -0.247 -1.332 -0.168 -0.363 -1.332 -0.033 -0.525 -1.332 0.033 -0.640 -1.332 0.168 -0.745 -1.332 0.312 -0.888 -1.332 0.408 -1.029 -1.332 0.315 -1.131 -1.332 0.173 -1.243 -1.332 0.039 -1.407 -1.325 0.000 -1.561 -1.249 0.000 -1.665 -1.109 0.000 -1.724 -0.945 0.000 -1.756 -0.774 0.000 -1.772 -0.600 0.000 -1.775 -0.425 0.000 -1.775 -0.250 0.000 -1.775 -0.075 0.000 -1.775 0.089 -0.039 -1.775 0.200 -0.173 -1.775 0.303 -0.315 -1.775 0.444 -0.408 -1.775 0.587 -0.312 -1.775 0.691 -0.168 -1.775 0.807 -0.033 -1.775 0.969 0.033 -1.775 1.084 0.168 -1.775 1.188 0.312 -1.775 1.332 0.408 -1.775 1.477 0.309 -1.775 1.584 0.161 -1.775 1.705 0.025 -1.749 1.877 0.000 -1.618 2.000 0.000 -1.452 2.074 0.000 -1.276 2.121 0.000 -1.096 2.155 0.000 -0.916 2.178 0.000 -0.734 2.195 0.000 -0.552 2.206 0.000 -0.370 2.214 0.000 -0.188 2.218 0.000 -0.005 2.219 0.000 0.177 2.217 0.000 0.359 2.209 0.000 0.541 2.195 0.000 0.722 2.173 0.000 0.901 2.140 0.000 1.078 2.096 0.000 1.250 2.035 0.000 1.412 1.953 0.000 1.558 1.844 0.000 1.675 1.704 0.000 1.748 1.538 0.000 1.775 1.358 0.000 1.775 1.176 0.000 1.775 0.994 0.000 1.775 0.817 -0.025 1.775 0.696 -0.161 1.775 0.590 -0.309 1.775 0.444 -0.408 1.775 0.300 -0.311 1.775 0.195 -0.166 1.775 0.078 -0.031 1.770 -0.093 0.000 1.717 -0.263 0.000 1.592 -0.388 0.000 1.421 -0.439 0.000 1.242 -0.439 0.000 1.072 -0.388 0.000 0.946 -0.263 0.000 0.893 -0.093 0.000 0.888 0.078 0.031 0.888 0.195 0.166 0.888 0.300 0.311 0.888 0.444 0.408 0.888 0.588 0.311 0.888 0.692 0.166 0.888 0.809 0.031 0.882 0.981 0.000 0.830 1.151 0.000 0.704 1.275 0.000 0.533 1.327 0.000 0.354 1.327 0.000 0.184 1.275 0.000 0.058 1.151 0.000 0.005 0.981 0.000 0.000 0.809 -0.031 0.000 0.692 -0.166 0.000 0.588 -0.311))
    ("8_12" 8 0.190 (-0.761 1.522 -0.350 -0.761 1.389 -0.255 -0.761 1.291 -0.118 -0.761 1.169 -0.005 -0.745 1.002 0.000 -0.666 0.856 0.000 -0.519 0.777 0.000 -0.352 0.761 0.005 -0.231 0.761 0.118 -0.133 0.761 0.255 0.000 0.761 0.350 0.130 0.761 0.258 0.226 0.761 0.124 0.341 0.761 0.009 0.503 0.749 0.000 0.651 0.680 0.000 0.738 0.543 0.000 0.761 0.380 0.000 0.738 0.218 0.000 0.651 0.081 0.000 0.503 0.012 0.000 0.341 0.000 -0.009 0.226 0.000 -0.124 0.130 0.000 -0.258 0.000 0.000 -0.350 -0.131 0.000 -0.257 -0.228 0.000 -0.122 -0.346 0.000 -0.007 -0.511 0.000 0.000 -0.678 0.000 0.000 -0.844 0.000 0.000 -1.010 0.000 0.000 -1.176 0.000 0.007 -1.294 0.000 0.122 -1.390 0.000 0.257 -1.522 0.000 0.350 -1.652 0.000 0.258 -1.748 0.000 0.124 -1.863 0.000 0.009 -2.025 -0.012 0.000 -2.173 -0.081 0.000 -2.260 -0.218 0.000 -2.283 -0.380 0.000 -2.260 -0.543 0.000 -2.173 -0.680 0.000 -2.025 -0.749 0.000 -1.863 -0.761 -0.009 -1.748 -0.761 -0.124 -1.652 -0.761 -0.258 -1.522 -0.761 -0.350 -1.390 -0.761 -0.257 -1.294 -0.761 -0.122 -1.176 -0.761 -0.007 -1.010 -0.761 0.000 -0.844 -0.761 0.000 -0.678 -0.761 0.000 -0.511 -0.761 0.000 -0.346 -0.761 0.007 -0.228 -0.761 0.122 -0.131 -0.761 0.257 0.000 -0.761 0.350 0.131 -0.761 0.257 0.228 -0.761 0.122 0.346 -0.761 0.007 0.511 -0.761 0.000 0.678 -0.761 0.000 0.844 -0.761 0.000 1.010 -0.761 0.000 1.176 -0.761 -0.007 1.294 -0.761 -0.122 1.390 -0.761 -0.257 1.522 -0.761 -0.350 1.651 -0.761 -0.259 1.747 -0.761 -0.126 1.861 -0.761 -0.010 2.020 -0.783 0.000 2.146 -0.884 0.000 2.220 -1.029 0.000 2.259 -1.188 0.000 2.277 -1.351 0.000 2.283 -1.514 0.000 2.261 -1.676 0.000 2.189 -1.822 0.000 2.076 -1.941 0.000 1.940 -2.031 0.000 1.791 -2.099 0.000 1.636 -2.151 0.000 1.477 -2.190 0.000 1.316 -2.220 0.000 1.153 -2.243 0.000 0.991 -2.259 0.000 0.827 -2.271 0.000 0.664 -2.278 0.000 0.500 -2.282 0.000 0.336 -2.283 0.000 0.172 -2.280 0.000 0.009 -2.275 0.000 -0.155 -2.265 0.000 -0.318 -2.251 0.000 -0.481 -2.231 0.000 -0.642 -2.205 0.000 -0.802 -2.170 0.000 -0.959 -2.124 0.000 -1.112 -2.064 0.000 -1.255 -1.985 0.000 -1.380 -1.880 0.000 -1.473 -1.746 0.000 -1.518 -1.589 0.000 -1.522 -1.426 0.000 -1.522 -1.262 0.000 -1.522 -1.100 0.010 -1.522 -0.986 0.126 -1.522 -0.891 0.259 -1.522 -0.761 0.350 -1.522 -0.622 0.248 -1.522 -0.519 0.103 -1.522 -0.380 0.000 -1.522 -0.242 -0.103 -1.522 -0.138 -0.248 -1.522 0.000 -0.350 -1.522 0.134 -0.253 -1.522 0.234 -0.114 -1.522 0.360 -0.003 -1.522 0.531 0.000 -1.522 0.702 0.000 -1.520 0.873 0.000 -1.505 1.043 0.000 -1.472 1.211 0.000 -1.406 1.368 0.000 -1.286 1.487 0.000 -1.121 1.522 0.003 -0.994 1.522 0.114 -0.895 1.522 0.253 -0.761 1.522 0.350 -0.622 1.522 0.248 -0.519 1.522 0.103 -0.380 1.522 0.000 -0.242 1.522 -0.103 -0.138 1.522 -0.248 0.000 1.522 -0.350 0.130 1.522 -0.259 0.225 1.522 -0.126 0.339 1.522 -0.010 0.501 1.522 0.000 0.665 1.522 0.000 0.828 1.519 0.000 0.989 1.491 0.000 1.139 1.425 0.000 1.265 1.322 0.000 1.361 1.189 0.000 1.428 1.040 0.000 1.473 0.883 0.000 1.502 0.722 0.000 1.517 0.559 0.000 1.522 0.395 0.000 1.522 0.231 0.000 1.522 0.068 0.000 1.522 -0.096 0.000 1.522 -0.260 0.000 1.522 -0.422 0.011 1.522 -0.536 0.126 1.522 -0.631 0.259 1.522 -0.761 0.350 1.522 -0.891 0.258 1.522 -0.987 0.124 1.522 -1.102 0.009 1.499 -1.262 0.000 1.396 -1.388 0.000 1.249 -1.461 0.000 1.089 -1.499 0.000 0.925 -1.517 0.000 0.761 -1.522 0.000 0.596 -1.517 0.000 0.433 -1.499 0.000 0.273 -1.461 0.000 0.126 -1.388 0.000 0.023 -1.262 0.000 0.000 -1.102 -0.009 0.000 -0.987 -0.124 0.000 -0.891 -0.258 0.000 -0.761 -0.350 0.000 -0.622 -0.248 0.000 -0.519 -0.103 0.000 -0.380 -0.000 0.000 -0.242 0.103 0.000 -0.138 0.248 0.000 0.000 0.350 0.000 0.138 0.248 0.000 0.242 0.103 0.000 0.380 0.000 0.000 0.519 -0.103 0.000 0.622 -0.248 0.000 0.761 -0.350 0.000 0.899 -0.248 0.000 1.003 -0.103 0.000 1.141 0.000 0.000 1.280 0.103 0.000 1.383 0.248 0.000 1.522 0.350 0.000 1.652 0.258 0.000 1.748 0.124 0.000 1.863 0.009 -0.012 2.025 0.000 -0.081 2.173 0.000 -0.218 2.260 0.000 -0.380 2.283 0.000 -0.543 2.260 0.000 -0.680 2.173 0.000 -0.749 2.025 0.000 -0.761 1.863 -0.009 -0.761 1.748 -0.124 -0.761 1.652 -0.258))
    ("8_13" 8 0.265 (-1.589 0.000 0.487 -1.418 0.000 0.372 -1.294 0.000 0.200 -1.156 0.000 0.039 -0.962 0.000 -0.039 -0.825 0.000 -0.200 -0.700 0.000 -0.372 -0.530 0.000 -0.487 -0.359 0.000 -0.372 -0.234 0.000 -0.200 -0.097 0.000 -0.039 0.097 0.000 0.039 0.234 0.000 0.200 0.359 0.000 0.372 0.530 0.000 0.487 0.690 0.000 0.385 0.805 0.000 0.228 0.925 0.000 0.073 1.098 0.001 0.000 1.290 0.033 0.000 1.456 0.132 0.000 1.556 0.299 0.000 1.588 0.491 0.000 1.589 0.664 -0.073 1.589 0.783 -0.228 1.589 0.899 -0.385 1.589 1.059 -0.487 1.589 1.222 -0.382 1.589 1.340 -0.220 1.589 1.465 -0.063 1.587 1.647 0.000 1.548 1.842 0.000 1.435 2.006 0.000 1.258 2.095 0.000 1.059 2.118 0.000 0.861 2.095 0.000 0.683 2.006 0.000 0.571 1.842 0.000 0.531 1.647 0.000 0.530 1.465 0.063 0.530 1.340 0.220 0.530 1.222 0.382 0.530 1.059 0.487 0.530 0.888 0.372 0.530 0.764 0.200 0.530 0.626 0.039 0.530 0.433 -0.039 0.530 0.295 -0.200 0.530 0.171 -0.372 0.530 0.000 -0.487 0.530 -0.160 -0.385 0.530 -0.276 -0.228 0.530 -0.395 -0.073 0.529 -0.568 0.000 0.497 -0.760 0.000 0.397 -0.927 0.000 0.231 -1.026 0.000 0.039 -1.058 0.000 -0.134 -1.059 0.073 -0.254 -1.059 0.228 -0.370 -1.059 0.385 -0.530 -1.059 0.487 -0.690 -1.059 0.385 -0.805 -1.059 0.228 -0.925 -1.059 0.073 -1.098 -1.058 0.000 -1.290 -1.026 0.000 -1.456 -0.927 0.000 -1.556 -0.760 0.000 -1.588 -0.568 0.000 -1.589 -0.395 -0.073 -1.589 -0.276 -0.228 -1.589 -0.160 -0.385 -1.589 0.000 -0.487 -1.589 0.171 -0.372 -1.589 0.295 -0.200 -1.589 0.433 -0.039 -1.589 0.626 0.039 -1.589 0.764 0.200 -1.589 0.888 0.372 -1.589 1.059 0.487 -1.589 1.222 0.382 -1.589 1.340 0.220 -1.589 1.465 0.063 -1.587 1.647 0.000 -1.548 1.842 0.000 -1.435 2.006 0.000 -1.258 2.095 0.000 -1.059 2.118 0.000 -0.861 2.095 0.000 -0.683 2.006 0.000 -0.571 1.842 0.000 -0.531 1.647 0.000 -0.530 1.465 -0.063 -0.530 1.340 -0.220 -0.530 1.222 -0.382 -0.530 1.059 -0.487 -0.530 0.888 -0.372 -0.530 0.764 -0.200 -0.530 0.626 -0.039 -0.530 0.433 0.039 -0.530 0.295 0.200 -0.530 0.171 0.372 -0.530 0.000 0.487 -0.530 -0.171 0.372 -0.530 -0.295 0.200 -0.530 -0.433 0.039 -0.530 -0.626 -0.039 -0.530 -0.764 -0.200 -0.530 -0.888 -0.372 -0.530 -1.059 -0.487 -0.530 -1.220 -0.384 -0.530 -1.336 -0.226 -0.530 -1.457 -0.070 -0.527 -1.632 0.000 -0.443 -1.807 0.000 -0.285 -1.923 0.000 -0.102 -1.996 0.000 0.089 -2.043 0.000 0.283 -2.075 0.000 0.479 -2.096 0.000 0.675 -2.109 0.000 0.872 -2.116 0.000 1.069 -2.118 0.000 1.265 -2.111 0.000 1.461 -2.089 0.000 1.654 -2.049 0.000 1.841 -1.987 0.000 2.017 -1.901 0.000 2.178 -1.788 0.000 2.317 -1.649 0.000 2.430 -1.488 0.000 2.517 -1.311 0.000 2.579 -1.124 0.000 2.619 -0.931 0.000 2.641 -0.736 0.000 2.648 -0.539 0.000 2.646 -0.342 0.000 2.639 -0.145 0.000 2.626 0.051 0.000 2.605 0.247 0.000 2.573 0.441 0.000 2.525 0.632 0.000 2.452 0.815 0.000 2.337 0.973 0.000 2.162 1.056 0.000 1.987 1.059 0.070 1.866 1.059 0.226 1.750 1.059 0.384 1.589 1.059 0.487 1.418 1.059 0.372 1.294 1.059 0.200 1.156 1.059 0.039 0.962 1.059 -0.039 0.825 1.059 -0.200 0.700 1.059 -0.372 0.530 1.059 -0.487 0.359 1.059 -0.372 0.234 1.059 -0.200 0.097 1.059 -0.039 -0.097 1.059 0.039 -0.234 1.059 0.200 -0.359 1.059 0.372 -0.530 1.059 0.487 -0.700 1.059 0.372 -0.825 1.059 0.200 -0.962 1.059 0.039 -1.156 1.059 -0.039 -1.294 1.059 -0.200 -1.418 1.059 -0.372 -1.589 1.059 -0.487 -1.752 1.059 -0.382 -1.870 1.059 -0.220 -1.994 1.059 -0.063 -2.176 1.057 0.000 -2.372 1.018 0.000 -2.535 0.906 0.000 -2.625 0.728 0.000 -2.648 0.530 0.000 -2.625 0.331 0.000 -2.535 0.154 0.000 -2.372 0.041 0.000 -2.176 0.002 0.000 -1.994 0.000 0.063 -1.870 0.000 0.220 -1.752 0.000 0.382))
    ("8_14" 8 0.190 (1.522 0.000 -0.350 1.522 -0.130 -0.258 1.522 -0.226 -0.124 1.522 -0.341 -0.009 1.510 -0.503 0.000 1.440 -0.651 0.000 1.304 -0.738 0.000 1.141 -0.761 0.000 0.979 -0.738 0.000 0.842 -0.651 0.000 0.773 -0.503 0.000 0.761 -0.341 0.009 0.761 -0.226 0.124 0.761 -0.130 0.258 0.761 0.000 0.350 0.761 0.138 0.248 0.761 0.242 0.103 0.761 0.380 0.000 0.761 0.519 -0.103 0.761 0.622 -0.248 0.761 0.761 -0.350 0.761 0.894 -0.255 0.761 0.991 -0.118 0.761 1.113 -0.005 0.745 1.280 0.000 0.666 1.427 0.000 0.519 1.506 0.000 0.352 1.522 0.005 0.231 1.522 0.118 0.133 1.522 0.255 0.000 1.522 0.350 -0.138 1.522 0.248 -0.242 1.522 0.103 -0.380 1.522 0.000 -0.519 1.522 -0.103 -0.622 1.522 -0.248 -0.761 1.522 -0.350 -0.893 1.522 -0.256 -0.990 1.522 -0.119 -1.111 1.522 -0.006 -1.278 1.522 0.000 -1.446 1.522 0.000 -1.613 1.514 0.000 -1.771 1.460 0.000 -1.903 1.358 0.000 -2.004 1.225 0.000 -2.080 1.075 0.000 -2.138 0.918 0.000 -2.181 0.756 0.000 -2.214 0.591 0.000 -2.239 0.425 0.000 -2.257 0.258 0.000 -2.269 0.091 0.000 -2.277 -0.077 0.000 -2.282 -0.244 0.000 -2.283 -0.412 0.000 -2.280 -0.580 0.000 -2.275 -0.747 0.000 -2.265 -0.915 0.000 -2.250 -1.082 0.000 -2.230 -1.249 0.000 -2.203 -1.414 0.000 -2.166 -1.578 0.000 -2.118 -1.738 0.000 -2.054 -1.894 0.000 -1.970 -2.038 0.000 -1.857 -2.162 0.000 -1.714 -2.248 0.000 -1.550 -2.282 0.000 -1.383 -2.279 0.000 -1.216 -2.263 0.000 -1.052 -2.227 0.000 -0.900 -2.158 0.000 -0.789 -2.035 0.000 -0.761 -1.872 0.006 -0.761 -1.751 0.119 -0.761 -1.654 0.256 -0.761 -1.522 0.350 -0.761 -1.393 0.260 -0.761 -1.299 0.129 -0.761 -1.188 0.013 -0.761 -1.028 0.000 -0.761 -0.866 0.000 -0.761 -0.704 0.000 -0.761 -0.542 0.000 -0.761 -0.380 0.000 -0.761 -0.219 0.000 -0.761 -0.057 0.000 -0.761 0.105 0.000 -0.761 0.267 0.000 -0.761 0.427 -0.013 -0.761 0.538 -0.129 -0.761 0.632 -0.260 -0.761 0.761 -0.350 -0.761 0.899 -0.248 -0.761 1.003 -0.103 -0.761 1.141 0.000 -0.761 1.280 0.103 -0.761 1.383 0.248 -0.761 1.522 0.350 -0.761 1.652 0.258 -0.761 1.748 0.124 -0.761 1.863 0.009 -0.749 2.025 0.000 -0.680 2.173 0.000 -0.543 2.260 0.000 -0.380 2.283 0.000 -0.218 2.260 0.000 -0.081 2.173 0.000 -0.012 2.025 0.000 0.000 1.863 -0.009 0.000 1.748 -0.124 0.000 1.652 -0.258 0.000 1.522 -0.350 0.000 1.383 -0.248 0.000 1.280 -0.103 0.000 1.141 -0.000 0.000 1.003 0.103 0.000 0.899 0.248 0.000 0.761 0.350 0.000 0.628 0.255 0.000 0.530 0.118 0.000 0.408 0.005 0.016 0.242 0.000 0.095 0.095 0.000 0.242 0.016 0.000 0.408 0.000 -0.005 0.530 0.000 -0.118 0.628 0.000 -0.255 0.761 0.000 -0.350 0.899 0.000 -0.248 1.003 0.000 -0.103 1.141 0.000 0.000 1.280 0.000 0.103 1.383 0.000 0.248 1.522 0.000 0.350 1.654 0.000 0.255 1.752 0.000 0.118 1.873 0.000 0.005 2.037 -0.029 0.000 2.160 -0.141 0.000 2.228 -0.295 0.000 2.264 -0.459 0.000 2.279 -0.626 0.000 2.282 -0.795 0.000 2.252 -0.960 0.000 2.177 -1.110 0.000 2.061 -1.231 0.000 1.920 -1.323 0.000 1.766 -1.389 0.000 1.604 -1.438 0.000 1.440 -1.472 0.000 1.273 -1.496 0.000 1.105 -1.511 0.000 0.937 -1.519 0.000 0.769 -1.522 0.000 0.600 -1.522 0.000 0.432 -1.522 0.000 0.264 -1.522 0.000 0.095 -1.522 0.000 -0.073 -1.522 0.000 -0.241 -1.522 0.000 -0.409 -1.522 -0.005 -0.531 -1.522 -0.118 -0.628 -1.522 -0.255 -0.761 -1.522 -0.350 -0.892 -1.522 -0.257 -0.989 -1.522 -0.121 -1.107 -1.522 -0.007 -1.266 -1.485 0.000 -1.374 -1.360 0.000 -1.436 -1.206 0.000 -1.474 -1.044 0.000 -1.498 -0.879 0.000 -1.512 -0.713 0.000 -1.520 -0.547 0.000 -1.522 -0.380 0.000 -1.520 -0.214 0.000 -1.512 -0.048 0.000 -1.498 0.118 0.000 -1.474 0.283 0.000 -1.436 0.445 0.000 -1.374 0.599 0.000 -1.266 0.724 0.000 -1.107 0.761 0.007 -0.989 0.761 0.121 -0.892 0.761 0.257 -0.761 0.761 0.350 -0.622 0.761 0.248 -0.519 0.761 0.103 -0.380 0.761 0.000 -0.242 0.761 -0.103 -0.138 0.761 -0.248 0.000 0.761 -0.350 0.138 0.761 -0.248 0.242 0.761 -0.103 0.380 0.761 -0.000 0.519 0.761 0.103 0.622 0.761 0.248 0.761 0.761 0.350 0.894 0.761 0.255 0.991 0.761 0.118 1.113 0.761 0.005 1.280 0.745 0.000 1.427 0.666 0.000 1.506 0.519 0.000 1.522 0.352 -0.005 1.522 0.231 -0.118 1.522 0.133 -0.255))
    ("8_15" 8 0.222 (1.775 1.332 0.408 1.927 1.332 0.301 2.039 1.332 0.145 2.173 1.332 0.011 2.363 1.318 0.000 2.535 1.237 0.000 2.637 1.077 0.000 2.663 0.888 0.000 2.637 0.698 0.000 2.535 0.539 0.000 2.363 0.458 0.000 2.173 0.444 -0.011 2.039 0.444 -0.145 1.927 0.444 -0.301 1.775 0.444 -0.408 1.632 0.444 -0.312 1.528 0.444 -0.168 1.413 0.444 -0.033 1.243 0.444 0.000 1.066 0.444 0.000 0.888 0.444 0.000 0.710 0.444 0.000 0.532 0.444 0.000 0.362 0.444 0.033 0.247 0.444 0.168 0.143 0.444 0.312 0.000 0.444 0.408 -0.144 0.444 0.312 -0.248 0.444 0.166 -0.365 0.444 0.031 -0.536 0.439 0.000 -0.706 0.387 0.000 -0.830 0.262 0.000 -0.882 0.092 0.000 -0.888 -0.079 -0.031 -0.888 -0.196 -0.166 -0.888 -0.300 -0.312 -0.888 -0.444 -0.408 -0.888 -0.587 -0.312 -0.888 -0.691 -0.168 -0.888 -0.807 -0.033 -0.888 -0.969 0.033 -0.888 -1.084 0.168 -0.888 -1.188 0.312 -0.888 -1.332 0.408 -0.888 -1.483 0.301 -0.888 -1.595 0.145 -0.888 -1.730 0.011 -0.902 -1.919 0.000 -0.983 -2.091 0.000 -1.142 -2.193 0.000 -1.332 -2.219 0.000 -1.521 -2.193 0.000 -1.681 -2.091 0.000 -1.761 -1.919 0.000 -1.775 -1.730 -0.011 -1.775 -1.595 -0.145 -1.775 -1.483 -0.301 -1.775 -1.332 -0.408 -1.775 -1.188 -0.312 -1.775 -1.083 -0.166 -1.775 -0.967 -0.031 -1.770 -0.796 0.000 -1.718 -0.626 0.000 -1.593 -0.501 0.000 -1.423 -0.449 0.000 -1.252 -0.444 0.031 -1.136 -0.444 0.166 -1.031 -0.444 0.312 -0.888 -0.444 0.408 -0.745 -0.444 0.312 -0.640 -0.444 0.168 -0.525 -0.444 0.033 -0.363 -0.444 -0.033 -0.247 -0.444 -0.168 -0.143 -0.444 -0.312 0.000 -0.444 -0.408 0.152 -0.444 -0.301 0.263 -0.444 -0.145 0.398 -0.444 -0.011 0.587 -0.458 0.000 0.759 -0.539 0.000 0.862 -0.698 0.000 0.888 -0.888 0.000 0.862 -1.077 0.000 0.759 -1.237 0.000 0.587 -1.318 0.000 0.398 -1.332 0.011 0.263 -1.332 0.145 0.152 -1.332 0.301 0.000 -1.332 0.408 -0.143 -1.332 0.312 -0.247 -1.332 0.168 -0.363 -1.332 0.033 -0.525 -1.332 -0.033 -0.640 -1.332 -0.168 -0.745 -1.332 -0.312 -0.888 -1.332 -0.408 -1.031 -1.332 -0.312 -1.135 -1.332 -0.168 -1.251 -1.332 -0.033 -1.413 -1.332 0.033 -1.528 -1.332 0.168 -1.632 -1.332 0.312 -1.775 -1.332 0.408 -1.924 -1.332 0.305 -2.033 -1.332 0.153 -2.160 -1.332 0.018 -2.337 -1.295 0.000 -2.456 -1.154 0.000 -2.526 -0.981 0.000 -2.572 -0.799 0.000 -2.604 -0.615 0.000 -2.627 -0.429 0.000 -2.642 -0.243 0.000 -2.653 -0.056 0.000 -2.659 0.131 0.000 -2.663 0.318 0.000 -2.662 0.505 0.000 -2.652 0.692 0.000 -2.625 0.877 0.000 -2.582 1.059 0.000 -2.519 1.235 0.000 -2.434 1.402 0.000 -2.328 1.556 0.000 -2.202 1.694 0.000 -2.059 1.814 0.000 -1.902 1.915 0.000 -1.734 1.998 0.000 -1.559 2.065 0.000 -1.380 2.117 0.000 -1.197 2.157 0.000 -1.012 2.186 0.000 -0.826 2.205 0.000 -0.639 2.216 0.000 -0.452 2.219 0.000 -0.265 2.219 0.000 -0.078 2.216 0.000 0.109 2.211 0.000 0.296 2.204 0.000 0.483 2.194 0.000 0.669 2.181 0.000 0.855 2.163 0.000 1.041 2.139 0.000 1.225 2.107 0.000 1.407 2.063 0.000 1.582 1.999 0.000 1.733 1.890 0.000 1.775 1.716 -0.018 1.775 1.589 -0.153 1.775 1.480 -0.305 1.775 1.332 -0.408 1.775 1.188 -0.312 1.775 1.084 -0.168 1.775 0.969 -0.033 1.775 0.807 0.033 1.775 0.691 0.168 1.775 0.587 0.312 1.775 0.444 0.408 1.775 0.295 0.305 1.775 0.186 0.153 1.775 0.059 0.017 1.775 -0.125 0.000 1.775 -0.313 0.000 1.775 -0.500 0.000 1.775 -0.687 0.000 1.775 -0.874 0.000 1.771 -1.061 0.000 1.757 -1.248 0.000 1.728 -1.433 0.000 1.681 -1.614 0.000 1.611 -1.788 0.000 1.511 -1.945 0.000 1.376 -2.075 0.000 1.212 -2.164 0.000 1.031 -2.210 0.000 0.844 -2.219 0.000 0.657 -2.211 0.000 0.472 -2.187 0.000 0.291 -2.138 0.000 0.128 -2.049 0.000 0.020 -1.899 0.000 0.000 -1.717 -0.017 0.000 -1.589 -0.153 0.000 -1.480 -0.305 0.000 -1.332 -0.408 0.000 -1.188 -0.312 0.000 -1.084 -0.168 0.000 -0.969 -0.033 0.000 -0.807 0.033 0.000 -0.691 0.168 0.000 -0.587 0.312 0.000 -0.444 0.408 0.000 -0.301 0.312 0.000 -0.196 0.168 0.000 -0.081 0.033 0.000 0.081 -0.033 0.000 0.196 -0.168 0.000 0.301 -0.312 0.000 0.444 -0.408 0.000 0.592 -0.306 0.000 0.701 -0.154 0.000 0.827 -0.019 0.019 1.008 0.000 0.125 1.158 0.000 0.287 1.249 0.000 0.466 1.298 0.000 0.651 1.322 0.000 0.837 1.331 0.000 1.023 1.332 0.000 1.210 1.332 0.000 1.392 1.332 0.019 1.519 1.332 0.154 1.627 1.332 0.306))
    ("8_16" 8 0.237 (-0.474 0.474 0.436 -0.474 0.627 0.333 -0.474 0.738 0.179 -0.474 0.862 0.035 -0.474 1.035 -0.035 -0.474 1.158 -0.179 -0.474 1.270 -0.333 -0.474 1.423 -0.436 -0.474 1.576 -0.333 -0.474 1.688 -0.177 -0.474 1.813 -0.033 -0.468 1.996 0.000 -0.412 2.178 0.000 -0.278 2.311 0.000 -0.096 2.365 0.000 0.096 2.365 0.000 0.278 2.311 0.000 0.412 2.178 0.000 0.468 1.996 0.000 0.474 1.813 0.033 0.474 1.688 0.177 0.474 1.576 0.333 0.474 1.423 0.436 0.474 1.270 0.333 0.474 1.158 0.179 0.474 1.035 0.035 0.474 0.862 -0.035 0.474 0.738 -0.179 0.474 0.627 -0.333 0.474 0.474 -0.436 0.474 0.321 -0.333 0.474 0.210 -0.179 0.474 0.087 -0.035 0.474 -0.087 0.035 0.474 -0.210 0.179 0.474 -0.321 0.333 0.474 -0.474 0.436 0.474 -0.627 0.333 0.474 -0.738 0.179 0.474 -0.862 0.035 0.474 -1.035 -0.035 0.474 -1.158 -0.179 0.474 -1.270 -0.333 0.474 -1.423 -0.436 0.474 -1.579 -0.329 0.474 -1.694 -0.169 0.474 -1.825 -0.024 0.450 -2.013 0.000 0.320 -2.157 0.000 0.144 -2.243 0.000 -0.045 -2.297 0.000 -0.238 -2.330 0.000 -0.434 -2.352 0.000 -0.630 -2.364 0.000 -0.826 -2.370 0.000 -1.022 -2.370 0.000 -1.218 -2.357 0.000 -1.412 -2.325 0.000 -1.601 -2.271 0.000 -1.780 -2.191 0.000 -1.943 -2.081 0.000 -2.081 -1.943 0.000 -2.191 -1.780 0.000 -2.271 -1.601 0.000 -2.325 -1.412 0.000 -2.357 -1.218 0.000 -2.370 -1.022 0.000 -2.370 -0.826 0.000 -2.364 -0.630 0.000 -2.352 -0.434 0.000 -2.330 -0.238 0.000 -2.297 -0.045 0.000 -2.243 0.144 0.000 -2.157 0.320 0.000 -2.013 0.450 0.000 -1.825 0.474 0.024 -1.694 0.474 0.169 -1.579 0.474 0.329 -1.423 0.474 0.436 -1.270 0.474 0.333 -1.158 0.474 0.179 -1.035 0.474 0.035 -0.862 0.474 -0.035 -0.738 0.474 -0.179 -0.627 0.474 -0.333 -0.474 0.474 -0.436 -0.321 0.474 -0.333 -0.210 0.474 -0.179 -0.087 0.474 -0.035 0.087 0.474 0.035 0.210 0.474 0.179 0.321 0.474 0.333 0.474 0.474 0.436 0.627 0.474 0.333 0.738 0.474 0.179 0.862 0.474 0.035 1.035 0.474 -0.035 1.158 0.474 -0.179 1.270 0.474 -0.333 1.423 0.474 -0.436 1.580 0.474 -0.328 1.694 0.474 -0.169 1.826 0.474 -0.024 2.016 0.457 0.000 2.178 0.350 0.000 2.277 0.181 0.000 2.332 -0.008 0.000 2.359 -0.203 0.000 2.370 -0.399 0.000 2.367 -0.596 0.000 2.339 -0.790 0.000 2.277 -0.977 0.000 2.173 -1.143 0.000 2.026 -1.273 0.000 1.850 -1.359 0.000 1.659 -1.406 0.000 1.463 -1.422 0.000 1.266 -1.423 0.000 1.069 -1.423 0.000 0.878 -1.423 0.024 0.746 -1.423 0.169 0.631 -1.423 0.328 0.474 -1.423 0.436 0.314 -1.423 0.325 0.197 -1.423 0.162 0.060 -1.423 0.017 -0.138 -1.423 0.000 -0.339 -1.423 0.000 -0.540 -1.421 0.000 -0.740 -1.401 0.000 -0.933 -1.347 0.000 -1.109 -1.251 0.000 -1.251 -1.109 0.000 -1.347 -0.933 0.000 -1.401 -0.740 0.000 -1.421 -0.540 0.000 -1.423 -0.339 0.000 -1.423 -0.138 0.000 -1.423 0.060 -0.017 -1.423 0.197 -0.162 -1.423 0.314 -0.325 -1.423 0.474 -0.436 -1.423 0.628 -0.333 -1.423 0.739 -0.178 -1.423 0.864 -0.034 -1.417 1.046 0.000 -1.361 1.228 0.000 -1.228 1.361 0.000 -1.046 1.417 0.000 -0.864 1.423 0.034 -0.739 1.423 0.178 -0.628 1.423 0.333 -0.474 1.423 0.436 -0.321 1.423 0.333 -0.210 1.423 0.179 -0.087 1.423 0.035 0.087 1.423 -0.035 0.210 1.423 -0.179 0.321 1.423 -0.333 0.474 1.423 -0.436 0.628 1.423 -0.333 0.739 1.423 -0.178 0.864 1.423 -0.034 1.046 1.417 0.000 1.228 1.361 0.000 1.361 1.228 0.000 1.417 1.046 0.000 1.423 0.864 0.034 1.423 0.739 0.178 1.423 0.628 0.333 1.423 0.474 0.436 1.423 0.321 0.333 1.423 0.209 0.178 1.423 0.085 0.034 1.417 -0.098 0.000 1.361 -0.280 0.000 1.228 -0.413 0.000 1.046 -0.469 0.000 0.864 -0.474 -0.034 0.739 -0.474 -0.178 0.628 -0.474 -0.333 0.474 -0.474 -0.436 0.321 -0.474 -0.333 0.209 -0.474 -0.178 0.085 -0.474 -0.034 -0.098 -0.469 0.000 -0.280 -0.413 0.000 -0.413 -0.280 0.000 -0.469 -0.098 0.000 -0.474 0.085 0.034 -0.474 0.209 0.178 -0.474 0.321 0.333))
    ("8_17" 8 0.273 (0.545 -1.636 0.502 0.545 -1.460 0.383 0.545 -1.332 0.206 0.545 -1.190 0.040 0.545 -0.991 -0.040 0.545 -0.849 -0.206 0.545 -0.721 -0.383 0.545 -0.545 -0.502 0.545 -0.369 -0.383 0.545 -0.241 -0.206 0.545 -0.100 -0.040 0.545 0.100 0.040 0.545 0.241 0.206 0.545 0.369 0.383 0.545 0.545 0.502 0.545 0.721 0.383 0.545 0.849 0.206 0.545 0.991 0.040 0.545 1.190 -0.040 0.545 1.332 -0.206 0.545 1.460 -0.383 0.545 1.636 -0.502 0.545 1.805 -0.392 0.545 1.928 -0.223 0.545 2.058 -0.061 0.541 2.248 0.000 0.464 2.439 0.000 0.306 2.572 0.000 0.114 2.651 0.000 -0.089 2.696 0.000 -0.296 2.718 0.000 -0.504 2.726 0.000 -0.712 2.720 0.000 -0.918 2.688 0.000 -1.115 2.623 0.000 -1.293 2.516 0.000 -1.438 2.367 0.000 -1.540 2.186 0.000 -1.602 1.988 0.000 -1.631 1.782 0.000 -1.636 1.574 0.000 -1.636 1.366 0.000 -1.636 1.157 0.000 -1.636 0.967 0.061 -1.636 0.837 0.223 -1.636 0.714 0.392 -1.636 0.545 0.502 -1.636 0.369 0.383 -1.636 0.240 0.205 -1.636 0.097 0.039 -1.629 -0.113 0.000 -1.566 -0.322 0.000 -1.412 -0.475 0.000 -1.203 -0.539 0.000 -0.993 -0.545 -0.039 -0.850 -0.545 -0.205 -0.722 -0.545 -0.383 -0.545 -0.545 -0.502 -0.369 -0.545 -0.383 -0.241 -0.545 -0.206 -0.100 -0.545 -0.040 0.100 -0.545 0.040 0.241 -0.545 0.206 0.369 -0.545 0.383 0.545 -0.545 0.502 0.713 -0.545 0.393 0.835 -0.545 0.226 0.963 -0.545 0.065 1.150 -0.544 0.000 1.352 -0.503 0.000 1.520 -0.387 0.000 1.612 -0.204 0.000 1.636 0.000 0.000 1.612 0.204 0.000 1.520 0.387 0.000 1.352 0.503 0.000 1.150 0.544 0.000 0.963 0.545 -0.065 0.835 0.545 -0.226 0.713 0.545 -0.393 0.545 0.545 -0.502 0.369 0.545 -0.383 0.241 0.545 -0.206 0.100 0.545 -0.040 -0.100 0.545 0.040 -0.241 0.545 0.206 -0.369 0.545 0.383 -0.545 0.545 0.502 -0.721 0.545 0.383 -0.849 0.545 0.206 -0.991 0.545 0.040 -1.190 0.545 -0.040 -1.332 0.545 -0.206 -1.460 0.545 -0.383 -1.636 0.545 -0.502 -1.805 0.545 -0.392 -1.928 0.545 -0.223 -2.058 0.545 -0.061 -2.248 0.541 0.000 -2.439 0.464 0.000 -2.572 0.306 0.000 -2.651 0.114 0.000 -2.696 -0.089 0.000 -2.718 -0.296 0.000 -2.726 -0.504 0.000 -2.720 -0.712 0.000 -2.688 -0.918 0.000 -2.623 -1.115 0.000 -2.516 -1.293 0.000 -2.367 -1.438 0.000 -2.186 -1.540 0.000 -1.988 -1.602 0.000 -1.782 -1.631 0.000 -1.574 -1.636 0.000 -1.366 -1.636 0.000 -1.157 -1.636 0.000 -0.967 -1.636 0.061 -0.837 -1.636 0.223 -0.714 -1.636 0.392 -0.545 -1.636 0.502 -0.369 -1.636 0.383 -0.241 -1.636 0.206 -0.100 -1.636 0.040 0.100 -1.636 -0.040 0.241 -1.636 -0.206 0.369 -1.636 -0.383 0.545 -1.636 -0.502 0.719 -1.636 -0.387 0.844 -1.636 -0.213 0.981 -1.636 -0.048 1.183 -1.636 0.000 1.398 -1.636 0.000 1.613 -1.636 0.000 1.827 -1.622 0.000 2.034 -1.568 0.000 2.223 -1.468 0.000 2.381 -1.323 0.000 2.502 -1.147 0.000 2.591 -0.952 0.000 2.651 -0.746 0.000 2.691 -0.535 0.000 2.715 -0.322 0.000 2.725 -0.107 0.000 2.725 0.107 0.000 2.715 0.322 0.000 2.691 0.535 0.000 2.651 0.746 0.000 2.591 0.952 0.000 2.502 1.147 0.000 2.381 1.323 0.000 2.223 1.468 0.000 2.034 1.568 0.000 1.827 1.622 0.000 1.613 1.636 0.000 1.398 1.636 0.000 1.183 1.636 0.000 0.981 1.636 0.048 0.844 1.636 0.213 0.719 1.636 0.387 0.545 1.636 0.502 0.369 1.636 0.383 0.240 1.636 0.205 0.097 1.636 0.039 -0.113 1.629 0.000 -0.322 1.566 0.000 -0.475 1.412 0.000 -0.539 1.203 0.000 -0.545 0.993 -0.039 -0.545 0.850 -0.205 -0.545 0.722 -0.383 -0.545 0.545 -0.502 -0.545 0.369 -0.383 -0.545 0.241 -0.206 -0.545 0.100 -0.040 -0.545 -0.100 0.040 -0.545 -0.241 0.206 -0.545 -0.369 0.383 -0.545 -0.545 0.502 -0.545 -0.721 0.383 -0.545 -0.849 0.206 -0.545 -0.991 0.040 -0.545 -1.190 -0.040 -0.545 -1.332 -0.206 -0.545 -1.460 -0.383 -0.545 -1.636 -0.502 -0.545 -1.804 -0.393 -0.545 -1.926 -0.226 -0.545 -2.054 -0.065 -0.544 -2.241 0.000 -0.503 -2.442 0.000 -0.387 -2.610 0.000 -0.204 -2.703 0.000 -0.000 -2.727 0.000 0.204 -2.703 0.000 0.387 -2.610 0.000 0.503 -2.442 0.000 0.544 -2.241 0.000 0.545 -2.054 0.065 0.545 -1.926 0.226 0.545 -1.804 0.393))
    ("8_18" 8 0.237 (-1.423 0.474 -0.436 -1.423 0.321 -0.333 -1.423 0.209 -0.178 -1.423 0.085 -0.034 -1.417 -0.098 0.000 -1.361 -0.280 0.000 -1.228 -0.413 0.000 -1.046 -0.469 0.000 -0.864 -0.474 0.034 -0.739 -0.474 0.178 -0.628 -0.474 0.333 -0.474 -0.474 0.436 -0.321 -0.474 0.333 -0.210 -0.474 0.179 -0.087 -0.474 0.035 0.087 -0.474 -0.035 0.210 -0.474 -0.179 0.321 -0.474 -0.333 0.474 -0.474 -0.436 0.627 -0.474 -0.333 0.738 -0.474 -0.179 0.862 -0.474 -0.035 1.035 -0.474 0.035 1.158 -0.474 0.179 1.270 -0.474 0.333 1.423 -0.474 0.436 1.580 -0.474 0.328 1.694 -0.474 0.169 1.826 -0.474 0.024 2.016 -0.457 0.000 2.178 -0.350 0.000 2.277 -0.181 0.000 2.332 0.008 0.000 2.359 0.203 0.000 2.370 0.399 0.000 2.367 0.596 0.000 2.339 0.790 0.000 2.277 0.977 0.000 2.173 1.143 0.000 2.026 1.273 0.000 1.850 1.359 0.000 1.659 1.406 0.000 1.463 1.422 0.000 1.266 1.423 0.000 1.069 1.423 0.000 0.878 1.423 -0.024 0.746 1.423 -0.169 0.631 1.423 -0.328 0.474 1.423 -0.436 0.321 1.423 -0.333 0.209 1.423 -0.178 0.085 1.423 -0.034 -0.098 1.417 0.000 -0.280 1.361 0.000 -0.413 1.228 0.000 -0.469 1.046 0.000 -0.474 0.864 0.034 -0.474 0.739 0.178 -0.474 0.628 0.333 -0.474 0.474 0.436 -0.474 0.321 0.333 -0.474 0.210 0.179 -0.474 0.087 0.035 -0.474 -0.087 -0.035 -0.474 -0.210 -0.179 -0.474 -0.321 -0.333 -0.474 -0.474 -0.436 -0.474 -0.628 -0.333 -0.474 -0.739 -0.178 -0.474 -0.864 -0.034 -0.469 -1.046 0.000 -0.413 -1.228 0.000 -0.280 -1.361 0.000 -0.098 -1.417 0.000 0.085 -1.423 0.034 0.209 -1.423 0.178 0.321 -1.423 0.333 0.474 -1.423 0.436 0.628 -1.423 0.333 0.739 -1.423 0.178 0.864 -1.423 0.034 1.046 -1.417 0.000 1.228 -1.361 0.000 1.361 -1.228 0.000 1.417 -1.046 0.000 1.423 -0.864 -0.034 1.423 -0.739 -0.178 1.423 -0.628 -0.333 1.423 -0.474 -0.436 1.423 -0.321 -0.333 1.423 -0.209 -0.178 1.423 -0.085 -0.034 1.417 0.098 0.000 1.361 0.280 0.000 1.228 0.413 0.000 1.046 0.469 0.000 0.864 0.474 0.034 0.739 0.474 0.178 0.628 0.474 0.333 0.474 0.474 0.436 0.321 0.474 0.333 0.210 0.474 0.179 0.087 0.474 0.035 -0.087 0.474 -0.035 -0.210 0.474 -0.179 -0.321 0.474 -0.333 -0.474 0.474 -0.436 -0.627 0.474 -0.333 -0.738 0.474 -0.179 -0.862 0.474 -0.035 -1.035 0.474 0.035 -1.158 0.474 0.179 -1.270 0.474 0.333 -1.423 0.474 0.436 -1.579 0.474 0.329 -1.694 0.474 0.169 -1.825 0.474 0.024 -2.013 0.450 0.000 -2.157 0.320 0.000 -2.243 0.144 0.000 -2.297 -0.045 0.000 -2.330 -0.238 0.000 -2.352 -0.434 0.000 -2.364 -0.630 0.000 -2.370 -0.826 0.000 -2.370 -1.022 0.000 -2.357 -1.218 0.000 -2.325 -1.412 0.000 -2.271 -1.601 0.000 -2.191 -1.780 0.000 -2.081 -1.943 0.000 -1.943 -2.081 0.000 -1.780 -2.191 0.000 -1.601 -2.271 0.000 -1.412 -2.325 0.000 -1.218 -2.357 0.000 -1.022 -2.370 0.000 -0.826 -2.370 0.000 -0.630 -2.364 0.000 -0.434 -2.352 0.000 -0.238 -2.330 0.000 -0.045 -2.297 0.000 0.144 -2.243 0.000 0.320 -2.157 0.000 0.450 -2.013 0.000 0.474 -1.825 -0.024 0.474 -1.694 -0.169 0.474 -1.579 -0.329 0.474 -1.423 -0.436 0.474 -1.270 -0.333 0.474 -1.158 -0.179 0.474 -1.035 -0.035 0.474 -0.862 0.035 0.474 -0.738 0.179 0.474 -0.627 0.333 0.474 -0.474 0.436 0.474 -0.321 0.333 0.474 -0.210 0.179 0.474 -0.087 0.035 0.474 0.087 -0.035 0.474 0.210 -0.179 0.474 0.321 -0.333 0.474 0.474 -0.436 0.474 0.627 -0.333 0.474 0.738 -0.179 0.474 0.862 -0.035 0.474 1.035 0.035 0.474 1.158 0.179 0.474 1.270 0.333 0.474 1.423 0.436 0.474 1.580 0.328 0.474 1.694 0.169 0.474 1.826 0.024 0.457 2.016 0.000 0.350 2.178 0.000 0.181 2.277 0.000 -0.008 2.332 0.000 -0.203 2.359 0.000 -0.399 2.370 0.000 -0.596 2.367 0.000 -0.790 2.339 0.000 -0.977 2.277 0.000 -1.143 2.173 0.000 -1.273 2.026 0.000 -1.359 1.850 0.000 -1.406 1.659 0.000 -1.422 1.463 0.000 -1.423 1.266 0.000 -1.423 1.069 0.000 -1.423 0.878 -0.024 -1.423 0.746 -0.169 -1.423 0.631 -0.328))
    ("8_19" 8 0.243 (-1.458 -1.458 -0.447 -1.302 -1.458 -0.342 -1.188 -1.458 -0.184 -1.061 -1.458 -0.037 -0.876 -1.458 0.000 -0.681 -1.458 0.000 -0.486 -1.458 0.000 -0.291 -1.458 0.000 -0.096 -1.458 0.000 0.089 -1.458 0.037 0.215 -1.458 0.184 0.329 -1.458 0.342 0.486 -1.458 0.447 0.643 -1.458 0.341 0.758 -1.458 0.182 0.885 -1.458 0.034 1.073 -1.452 0.000 1.259 -1.395 0.000 1.395 -1.259 0.000 1.452 -1.073 0.000 1.458 -0.885 -0.034 1.458 -0.758 -0.182 1.458 -0.643 -0.341 1.458 -0.486 -0.447 1.458 -0.329 -0.342 1.458 -0.215 -0.184 1.458 -0.089 -0.036 1.458 0.089 0.036 1.458 0.215 0.184 1.458 0.329 0.342 1.458 0.486 0.447 1.458 0.643 0.341 1.458 0.758 0.182 1.458 0.885 0.034 1.452 1.073 0.000 1.395 1.259 0.000 1.259 1.395 0.000 1.073 1.452 0.000 0.885 1.458 -0.034 0.758 1.458 -0.182 0.643 1.458 -0.341 0.486 1.458 -0.447 0.329 1.458 -0.341 0.214 1.458 -0.182 0.087 1.458 -0.034 -0.100 1.452 0.000 -0.287 1.395 0.000 -0.423 1.259 0.000 -0.480 1.073 0.000 -0.486 0.885 -0.034 -0.486 0.758 -0.182 -0.486 0.643 -0.341 -0.486 0.486 -0.447 -0.486 0.329 -0.341 -0.486 0.214 -0.182 -0.486 0.087 -0.034 -0.480 -0.100 0.000 -0.423 -0.287 0.000 -0.287 -0.423 0.000 -0.100 -0.480 0.000 0.087 -0.486 0.034 0.214 -0.486 0.182 0.329 -0.486 0.341 0.486 -0.486 0.447 0.643 -0.486 0.342 0.757 -0.486 0.184 0.883 -0.486 0.036 1.061 -0.486 0.036 1.187 -0.486 0.184 1.301 -0.486 0.342 1.458 -0.486 0.447 1.616 -0.486 0.341 1.730 -0.486 0.182 1.858 -0.486 0.034 2.046 -0.480 0.000 2.232 -0.422 0.000 2.369 -0.285 0.000 2.425 -0.098 0.000 2.425 0.098 0.000 2.369 0.285 0.000 2.232 0.422 0.000 2.046 0.480 0.000 1.858 0.486 -0.034 1.730 0.486 -0.182 1.616 0.486 -0.341 1.458 0.486 -0.447 1.301 0.486 -0.342 1.187 0.486 -0.184 1.061 0.486 -0.036 0.883 0.486 -0.036 0.757 0.486 -0.184 0.643 0.486 -0.342 0.486 0.486 -0.447 0.329 0.486 -0.342 0.215 0.486 -0.184 0.089 0.486 -0.036 -0.089 0.486 0.036 -0.215 0.486 0.184 -0.329 0.486 0.342 -0.486 0.486 0.447 -0.641 0.486 0.345 -0.753 0.486 0.190 -0.875 0.486 0.043 -1.054 0.479 0.000 -1.224 0.395 0.000 -1.337 0.242 0.000 -1.402 0.063 0.000 -1.437 -0.125 0.000 -1.454 -0.316 0.000 -1.458 -0.507 0.000 -1.458 -0.698 0.000 -1.458 -0.890 0.000 -1.458 -1.070 0.043 -1.458 -1.192 0.190 -1.458 -1.304 0.345 -1.458 -1.458 0.447 -1.458 -1.618 0.339 -1.458 -1.734 0.177 -1.458 -1.865 0.028 -1.443 -2.057 0.000 -1.340 -2.224 0.000 -1.172 -2.329 0.000 -0.981 -2.387 0.000 -0.784 -2.417 0.000 -0.586 -2.429 0.000 -0.386 -2.429 0.000 -0.188 -2.417 0.000 0.009 -2.387 0.000 0.199 -2.329 0.000 0.368 -2.224 0.000 0.471 -2.057 0.000 0.486 -1.865 -0.028 0.486 -1.734 -0.177 0.486 -1.618 -0.339 0.486 -1.458 -0.447 0.486 -1.301 -0.342 0.486 -1.187 -0.184 0.486 -1.061 -0.036 0.486 -0.883 -0.036 0.486 -0.757 -0.184 0.486 -0.643 -0.342 0.486 -0.486 -0.447 0.486 -0.329 -0.342 0.486 -0.215 -0.184 0.486 -0.089 -0.036 0.486 0.089 0.036 0.486 0.215 0.184 0.486 0.329 0.342 0.486 0.486 0.447 0.486 0.643 0.342 0.486 0.757 0.184 0.486 0.883 0.036 0.486 1.061 0.036 0.486 1.187 0.184 0.486 1.301 0.342 0.486 1.458 0.447 0.486 1.617 0.340 0.486 1.732 0.179 0.486 1.862 0.031 0.467 2.051 0.000 0.343 2.201 0.000 0.168 2.292 0.000 -0.022 2.349 0.000 -0.216 2.385 0.000 -0.413 2.408 0.000 -0.610 2.422 0.000 -0.808 2.429 0.000 -1.006 2.430 0.000 -1.203 2.417 0.000 -1.398 2.382 0.000 -1.585 2.320 0.000 -1.761 2.228 0.000 -1.918 2.108 0.000 -2.052 1.963 0.000 -2.161 1.798 0.000 -2.247 1.620 0.000 -2.313 1.434 0.000 -2.361 1.242 0.000 -2.395 1.047 0.000 -2.416 0.850 0.000 -2.428 0.653 0.000 -2.430 0.455 0.000 -2.429 0.257 0.000 -2.424 0.059 0.000 -2.415 -0.138 0.000 -2.402 -0.336 0.000 -2.384 -0.533 0.000 -2.357 -0.729 0.000 -2.321 -0.923 0.000 -2.267 -1.114 0.000 -2.186 -1.294 0.000 -2.049 -1.433 0.000 -1.862 -1.458 -0.031 -1.732 -1.458 -0.179 -1.617 -1.458 -0.340))
    ("8_20" 8 0.237 (1.423 0.474 0.436 1.270 0.474 0.333 1.158 0.474 0.179 1.035 0.474 0.035 0.862 0.474 -0.035 0.738 0.474 -0.179 0.627 0.474 -0.333 0.474 0.474 -0.436 0.321 0.474 -0.333 0.210 0.474 -0.179 0.087 0.474 -0.035 -0.087 0.474 0.035 -0.210 0.474 0.179 -0.321 0.474 0.333 -0.474 0.474 0.436 -0.627 0.474 0.333 -0.738 0.474 0.179 -0.862 0.474 0.035 -1.035 0.474 -0.035 -1.158 0.474 -0.179 -1.270 0.474 -0.333 -1.423 0.474 -0.436 -1.579 0.474 -0.329 -1.694 0.474 -0.169 -1.825 0.474 -0.024 -2.013 0.450 0.000 -2.157 0.320 0.000 -2.243 0.144 0.000 -2.297 -0.045 0.000 -2.330 -0.238 0.000 -2.352 -0.434 0.000 -2.364 -0.630 0.000 -2.370 -0.826 0.000 -2.370 -1.022 0.000 -2.357 -1.218 0.000 -2.325 -1.412 0.000 -2.271 -1.601 0.000 -2.191 -1.780 0.000 -2.081 -1.943 0.000 -1.943 -2.081 0.000 -1.780 -2.191 0.000 -1.601 -2.271 0.000 -1.412 -2.325 0.000 -1.218 -2.357 0.000 -1.022 -2.370 0.000 -0.826 -2.370 0.000 -0.630 -2.364 0.000 -0.434 -2.352 0.000 -0.238 -2.330 0.000 -0.045 -2.297 0.000 0.144 -2.243 0.000 0.320 -2.157 0.000 0.450 -2.013 0.000 0.474 -1.825 -0.024 0.474 -1.694 -0.169 0.474 -1.579 -0.329 0.474 -1.423 -0.436 0.474 -1.270 -0.333 0.474 -1.158 -0.179 0.474 -1.035 -0.035 0.474 -0.862 0.035 0.474 -0.738 0.179 0.474 -0.627 0.333 0.474 -0.474 0.436 0.474 -0.321 0.333 0.474 -0.210 0.179 0.474 -0.087 0.035 0.474 0.087 0.035 0.474 0.210 0.179 0.474 0.321 0.333 0.474 0.474 0.436 0.474 0.628 0.333 0.474 0.740 0.177 0.474 0.864 0.033 0.468 1.048 0.000 0.412 1.229 0.000 0.278 1.362 0.000 0.096 1.417 0.000 -0.096 1.417 0.000 -0.278 1.362 0.000 -0.412 1.229 0.000 -0.468 1.048 0.000 -0.474 0.864 -0.033 -0.474 0.740 -0.177 -0.474 0.628 -0.333 -0.474 0.474 -0.436 -0.474 0.321 -0.333 -0.474 0.210 -0.179 -0.474 0.087 -0.035 -0.474 -0.087 -0.035 -0.474 -0.210 -0.179 -0.474 -0.321 -0.333 -0.474 -0.474 -0.436 -0.474 -0.628 -0.333 -0.474 -0.739 -0.178 -0.474 -0.864 -0.034 -0.469 -1.046 0.000 -0.413 -1.228 0.000 -0.280 -1.361 0.000 -0.098 -1.417 0.000 0.085 -1.423 0.034 0.209 -1.423 0.178 0.321 -1.423 0.333 0.474 -1.423 0.436 0.628 -1.423 0.333 0.739 -1.423 0.178 0.864 -1.423 0.034 1.046 -1.417 0.000 1.228 -1.361 0.000 1.361 -1.228 0.000 1.417 -1.046 0.000 1.423 -0.864 0.034 1.423 -0.739 0.178 1.423 -0.628 0.333 1.423 -0.474 0.436 1.423 -0.321 0.333 1.423 -0.210 0.179 1.423 -0.087 0.035 1.423 0.087 -0.035 1.423 0.210 -0.179 1.423 0.321 -0.333 1.423 0.474 -0.436 1.423 0.629 -0.332 1.423 0.741 -0.176 1.423 0.867 -0.031 1.423 1.052 0.000 1.423 1.245 0.000 1.423 1.437 0.000 1.404 1.629 0.000 1.346 1.812 0.000 1.245 1.975 0.000 1.105 2.107 0.000 0.940 2.205 0.000 0.761 2.275 0.000 0.574 2.322 0.000 0.384 2.351 0.000 0.192 2.366 0.000 0.000 2.371 0.000 -0.192 2.366 0.000 -0.384 2.351 0.000 -0.574 2.322 0.000 -0.761 2.275 0.000 -0.940 2.205 0.000 -1.105 2.107 0.000 -1.245 1.975 0.000 -1.346 1.812 0.000 -1.404 1.629 0.000 -1.423 1.437 0.000 -1.423 1.245 0.000 -1.423 1.052 0.000 -1.423 0.867 0.031 -1.423 0.741 0.176 -1.423 0.629 0.332 -1.423 0.474 0.436 -1.423 0.321 0.333 -1.423 0.209 0.178 -1.423 0.085 0.034 -1.417 -0.098 0.000 -1.361 -0.280 0.000 -1.228 -0.413 0.000 -1.046 -0.469 0.000 -0.864 -0.474 0.034 -0.739 -0.474 0.178 -0.628 -0.474 0.333 -0.474 -0.474 0.436 -0.321 -0.474 0.333 -0.210 -0.474 0.179 -0.087 -0.474 0.035 0.087 -0.474 -0.035 0.210 -0.474 -0.179 0.321 -0.474 -0.333 0.474 -0.474 -0.436 0.627 -0.474 -0.333 0.738 -0.474 -0.179 0.862 -0.474 -0.035 1.035 -0.474 -0.035 1.158 -0.474 -0.179 1.270 -0.474 -0.333 1.423 -0.474 -0.436 1.576 -0.474 -0.333 1.688 -0.474 -0.177 1.813 -0.474 -0.033 1.996 -0.468 0.000 2.178 -0.412 0.000 2.311 -0.278 0.000 2.365 -0.096 0.000 2.365 0.096 0.000 2.311 0.278 0.000 2.178 0.412 0.000 1.996 0.468 0.000 1.813 0.474 0.033 1.688 0.474 0.177 1.576 0.474 0.333))
    ("8_21" 8 0.273 (0.545 -1.636 0.502 0.545 -1.460 0.383 0.545 -1.332 0.206 0.545 -1.190 0.040 0.545 -0.991 0.040 0.545 -0.849 0.206 0.545 -0.721 0.383 0.545 -0.545 0.502 0.545 -0.369 0.383 0.545 -0.241 0.206 0.545 -0.100 0.040 0.545 0.100 -0.040 0.545 0.241 -0.206 0.545 0.369 -0.383 0.545 0.545 -0.502 0.545 0.721 -0.383 0.545 0.849 -0.206 0.545 0.991 -0.040 0.545 1.190 0.040 0.545 1.332 0.206 0.545 1.460 0.383 0.545 1.636 0.502 0.545 1.805 0.392 0.545 1.928 0.223 0.545 2.058 0.061 0.541 2.248 0.000 0.464 2.439 0.000 0.306 2.572 0.000 0.114 2.651 0.000 -0.089 2.696 0.000 -0.296 2.718 0.000 -0.504 2.726 0.000 -0.712 2.720 0.000 -0.918 2.688 0.000 -1.115 2.623 0.000 -1.293 2.516 0.000 -1.438 2.367 0.000 -1.540 2.186 0.000 -1.602 1.988 0.000 -1.631 1.782 0.000 -1.636 1.574 0.000 -1.636 1.366 0.000 -1.636 1.157 0.000 -1.636 0.967 0.061 -1.636 0.837 0.223 -1.636 0.714 0.392 -1.636 0.545 0.502 -1.636 0.369 0.383 -1.636 0.240 0.205 -1.636 0.097 0.039 -1.629 -0.113 0.000 -1.566 -0.322 0.000 -1.412 -0.475 0.000 -1.203 -0.539 0.000 -0.993 -0.545 -0.039 -0.850 -0.545 -0.205 -0.722 -0.545 -0.383 -0.545 -0.545 -0.502 -0.369 -0.545 -0.383 -0.241 -0.545 -0.206 -0.100 -0.545 -0.040 0.100 -0.545 -0.040 0.241 -0.545 -0.206 0.369 -0.545 -0.383 0.545 -0.545 -0.502 0.713 -0.545 -0.393 0.835 -0.545 -0.226 0.963 -0.545 -0.065 1.150 -0.544 0.000 1.352 -0.503 0.000 1.520 -0.387 0.000 1.612 -0.204 0.000 1.636 0.000 0.000 1.612 0.204 0.000 1.520 0.387 0.000 1.352 0.503 0.000 1.150 0.544 0.000 0.963 0.545 0.065 0.835 0.545 0.226 0.713 0.545 0.393 0.545 0.545 0.502 0.369 0.545 0.383 0.241 0.545 0.206 0.100 0.545 0.040 -0.100 0.545 -0.040 -0.241 0.545 -0.206 -0.369 0.545 -0.383 -0.545 0.545 -0.502 -0.721 0.545 -0.383 -0.849 0.545 -0.206 -0.991 0.545 -0.040 -1.190 0.545 -0.040 -1.332 0.545 -0.206 -1.460 0.545 -0.383 -1.636 0.545 -0.502 -1.805 0.545 -0.392 -1.928 0.545 -0.223 -2.058 0.545 -0.061 -2.248 0.541 0.000 -2.439 0.464 0.000 -2.572 0.306 0.000 -2.651 0.114 0.000 -2.696 -0.089 0.000 -2.718 -0.296 0.000 -2.726 -0.504 0.000 -2.720 -0.712 0.000 -2.688 -0.918 0.000 -2.623 -1.115 0.000 -2.516 -1.293 0.000 -2.367 -1.438 0.000 -2.186 -1.540 0.000 -1.988 -1.602 0.000 -1.782 -1.631 0.000 -1.574 -1.636 0.000 -1.366 -1.636 0.000 -1.157 -1.636 0.000 -0.967 -1.636 0.061 -0.837 -1.636 0.223 -0.714 -1.636 0.392 -0.545 -1.636 0.502 -0.369 -1.636 0.383 -0.241 -1.636 0.206 -0.100 -1.636 0.040 0.100 -1.636 -0.040 0.241 -1.636 -0.206 0.369 -1.636 -0.383 0.545 -1.636 -0.502 0.719 -1.636 -0.387 0.844 -1.636 -0.213 0.981 -1.636 -0.048 1.183 -1.636 0.000 1.398 -1.636 0.000 1.613 -1.636 0.000 1.827 -1.622 0.000 2.034 -1.568 0.000 2.223 -1.468 0.000 2.381 -1.323 0.000 2.502 -1.147 0.000 2.591 -0.952 0.000 2.651 -0.746 0.000 2.691 -0.535 0.000 2.715 -0.322 0.000 2.725 -0.107 0.000 2.725 0.107 0.000 2.715 0.322 0.000 2.691 0.535 0.000 2.651 0.746 0.000 2.591 0.952 0.000 2.502 1.147 0.000 2.381 1.323 0.000 2.223 1.468 0.000 2.034 1.568 0.000 1.827 1.622 0.000 1.613 1.636 0.000 1.398 1.636 0.000 1.183 1.636 0.000 0.981 1.636 -0.048 0.844 1.636 -0.213 0.719 1.636 -0.387 0.545 1.636 -0.502 0.369 1.636 -0.383 0.240 1.636 -0.205 0.097 1.636 -0.039 -0.113 1.629 0.000 -0.322 1.566 0.000 -0.475 1.412 0.000 -0.539 1.203 0.000 -0.545 0.993 0.039 -0.545 0.850 0.205 -0.545 0.722 0.383 -0.545 0.545 0.502 -0.545 0.369 0.383 -0.545 0.241 0.206 -0.545 0.100 0.040 -0.545 -0.100 0.040 -0.545 -0.241 0.206 -0.545 -0.369 0.383 -0.545 -0.545 0.502 -0.545 -0.721 0.383 -0.545 -0.849 0.206 -0.545 -0.991 0.040 -0.545 -1.190 -0.040 -0.545 -1.332 -0.206 -0.545 -1.460 -0.383 -0.545 -1.636 -0.502 -0.545 -1.804 -0.393 -0.545 -1.926 -0.226 -0.545 -2.054 -0.065 -0.544 -2.241 0.000 -0.503 -2.442 0.000 -0.387 -2.610 0.000 -0.204 -2.703 0.000 -0.000 -2.727 0.000 0.204 -2.703 0.000 0.387 -2.610 0.000 0.503 -2.442 0.000 0.544 -2.241 0.000 0.545 -2.054 0.065 0.545 -1.926 0.226 0.545 -1.804 0.393))
  ))

;; ---- 启动 ------------------------------------------------------------------
(define _timer 0)

(init_buffers)
(init_buttons)
(if (String.equals (App.platform) "wasm-gui")
    (App.set_timeslice 1250000)
    #f)
(EX.install_with redraw_all)
(EX.on_resume relayout)
(set! KNOT_N (length KNOTS))
(load_knot 0)
(layout_init)
(render_scene)
(set! _timer (System.set_interval 33 tick))
