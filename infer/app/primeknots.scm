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
;;   · 每个纽结的中心线取自 Knot Atlas《Database of Ideal Knots》（Brian Gilbert）
;;     中对应素纽结的 Fourier 级数重建：这是使绳长/半径比（ropelength）最小的**理想纽结**
;;     构型，天然具有该纽结应有的对称性与最舒展的几何形态；3_1 即标准三重对称三叶结，
;;     4_1、5_1、7_1、8_19 等也各自保持圆润对称的理想形态。
;;     Fourier 曲线经弧长均匀重采样为 160 环，取细管半径（0.18×绳径，恢复旧版细管观感），
;;     并归一化到统一屏幕尺寸后烘焙在下方 KNOTS 表中（扁平 x y z ... 列表）。
;;   · 物理松弛演示：以上述理想构型为目标平衡态（形状记忆锚定弹簧），先由平滑环境
;;     形变生成同一拓扑的初始构型，再用「链边弹簧 + 目标曲率弯曲弹簧 + 非邻接软排斥
;;     + 锚定弹簧」的过阻尼弹性网络动力学松弛回理想形状；松弛结束后 snap 到精确目标，
;;     保留静态对称构型（无持续果冻式振动）。管面按局部弹性势能做暖色→原渐变热图，
;;     叠加力矢量箭头与左上角能量曲线/步数 HUD；切换纽结或按底栏「松弛」可重播过程。
;;   · 运行时按当前选中纽结的中心线扫出圆管网格（NSIDE=18 边形截面）：
;;     顶点法线径向朝外，面法线取三顶点法线平均；画家算法按面平均视深分桶由远及近，
;;     用 Gfx.draw_triangle 填充；兰伯特漫反射 + 16 次幂高光 + 深度衰减。
;;   · 材质色沿曲线弧长做青蓝→靛紫→玫红三色平滑渐变（闭合无缝）。
;;   · 深蓝竖向渐变背景 + 中心柔光；左下角有随视角同步旋转的小 xyz 坐标系
;;     （X 红 / Y 绿 / Z 蓝，带箭头与字母）。
;;
;; 交互：
;;   · 单指拖动：水平拖动改变 yaw（绕竖轴），竖直拖动改变 pitch（俯仰，限制 ±83°）；
;;   · 点按空白：视角复位到初始对称轴视角（正对 xy 平面，呈现理想纽结的对称形态）；
;;   · 底栏四枚按钮：上一个 / 列表 / 下一个 / 松弛（重播物理松弛过程）；
;;   · 「列表」打开 7×5 素纽结选择面板（按交叉数递增顺序排列，共 35 格），点任一格切换；
;;   · 右上角「退出」与硬 A/ESC 走 app/lib/exit.scm 的统一退出确认。
;;   · 只在视角/选结/切列表变化时重绘；静止时几乎零渲染开销。
;;
;; 任意分辨率 / 任意字号（Nano-WASM-GUI 五档 320×240…960×720 均可用）：
;;   · 以 320×240 + 中号 12px 为设计基准；layout_init 现测画布尺寸与宿主语义中号字号，
;;     计算顶/底栏、三维绘图区、投影中心、结体缩放、拖拽灵敏度、按钮/列表几何与字号；
;;   · 极端字号下逐 px 收小有效 PM（下限 8），保证两栏、四个按钮与 7×5 列表都放得下。
;;   · WASM 目标启动时把单帧时间片拉满（(App.set_timeslice 1250000)），避免重建网格
;;     或一帧 2240+ 面被时间片抢占拆到多帧，拖动保持跟手。
;;   · 松弛动画使用 80 环 × 14 边轻量预览网格（约 30fps）；收敛 snap 后切回
;;     160 环 × 18 边全质量网格，静态外观与刚才的理想对称构型完全一致。
;;
;; 诊断行（每次 layout 一条）：
;;   [primeknots] layout screen=WxH sx= sy= sc= ks= k= pmw= pm= lh= ih=
;;             bar= top= bot= boty= ex=x,y,w,h geo=cx,cy,scale,dk
;;             giz=ax,ay,rad,px list=x,y,w,h,gap btn=x,y,w,h,gap
;; 选结行（每次切换纽结一条）：
;;   [primeknots] knot <id> idx=n/35 nseg=<ring数>
;; 视角行（拖动松手/点按复位时一条）：
;;   [primeknots] view knot=<id> yaw=<弧度> pitch=<弧度> ms=<本帧毫秒>
;; 物理松弛收敛行（每次松弛结束一条）：
;;   [primeknots] relax knot=<id> steps=<步数> conv=<0|1> phys_ms=<毫秒> tick_ms=<毫秒> ticks=<拍数>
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
(import BTN "app/lib/button.scm") ; 底栏四枚按钮（上一个 / 列表 / 下一个 / 松弛）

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

;; 底栏四枚按钮（上一个 / 列表 / 下一个 / 松弛）
(define BTN_PREV (BTN.new))
(define BTN_LIST (BTN.new))
(define BTN_NEXT (BTN.new))
(define BTN_REL (BTN.new))
(define BTPAD 7)                   ; 设计基准两侧内边距
(define BTH 20)                    ; 按钮高
(define BW1 56) (define BW2 44) (define BW3 56) (define BW4 44)
(define BX1 8.0) (define BX2 140.0) (define BX3 260.0) (define BX4 272.0)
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
(define YAW0 0.0)
(define PITCH0 0.0)
(define yaw YAW0)
(define pitch PITCH0)

;; 网格参数（运行期按选中纽结的中心线重建；上限 140 环）
(define NSIDE 18)                  ; 静态管截面边数
(define MAX_NSEG 260)              ; 最多环数（当前数据 160 环）
(define PREV_N 80)                 ; 松弛预览环数（每 2 个中心线节点取 1）
(define PREV_SIDE 14)              ; 松弛预览截面边数
(define PREV_STRIDE 2)
(define MAX_PNV (* PREV_N PREV_SIDE))
(define MAX_PNF (* (* PREV_N PREV_SIDE) 2))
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

;; 当前中心线坐标（PX/PY/PZ 为当前构型；TX/TY/TZ 为烘焙理想目标）
(define NPHYS 0)
(define PX #null) (define PY #null) (define PZ #null)
(define TX #null) (define TY #null) (define TZ #null)

;; ---- 物理松弛：参数 / 状态 / 缓冲 ------------------------------------------
(define MAX_PAIRS 320)             ; 初始形变后近邻排斥对上限（实测最大 233）
(define PH_SUB 1)                  ; 每拍积分步数（33ms 一拍）
(define PH_DT 0.02)                ; 积分时间步
(define PH_DAMP 0.84)              ; 每步速度阻尼（过阻尼松弛）
(define PH_KA 48.0)                ; 形状记忆锚定弹簧刚度
(define PH_KS 320.0)               ; 链边弹簧刚度
(define PH_KB 120.0)               ; 目标自然曲率弯曲刚度
(define PH_KR 40.0)                ; 非邻接软排斥刚度
(define PH_RCF 3.8)                ; 排斥截断半径系数（×TR）
(define PH_SKIP 8)                 ; 同一股线近邻豁免（索引间距）
(define PH_MAXSTEPS 180)
(define PH_VEPS 0.025)             ; 收敛阈值：最大速度
(define PH_DEPS 0.03)              ; 收敛阈值：最大偏离
(define HIST_MAX 64)               ; 能量曲线采样点数
(define RH_X 8.0) (define RH_Y 30.0) (define RH_W 88.0) (define RH_H 50.0)
(define REL_ACTIVE 0)              ; 1 = 物理松弛中
(define REL_DONE 0)                ; 1 = 刚收敛（HUD 短暂显示“已收敛”）
(define REL_PANEL 0)               ; 1 = 显示左上角松弛 HUD
(define REL_DONE_T 0)              ; 收敛后 HUD 停留拍数
(define REL_STEP 0)
(define REL_ENERGY 0.0)
(define REL_EKIN 0.0)
(define REL_EMAX 1.0)              ; 初始局部最大弹性能（热图归一化基准）
(define REL_FMAX 1.0)              ; 当前最大力幅（力箭头归一化基准）
(define REL_VMAX 0.0)
(define REL_DMAX 0.0)
(define REL_HIST_N 0)
(define REL_PMS 0.0) (define REL_RMS 0.0) (define REL_TICKS 0)
(define VX #null) (define VY #null) (define VZ #null)
(define FX #null) (define FY #null) (define FZ #null)
(define RX #null) (define RY #null) (define RZ #null)
(define BR #null) (define BG #null) (define BB #null)
(define CA_P #null) (define CB_P #null)
(define PFIA #null) (define PFIB #null) (define PFIC #null)
(define CFA #null) (define CFB #null) (define CFC #null)
(define DISP_SIDE 18)
(define TOPO_N 0)
(define TD2X #null) (define TD2Y #null) (define TD2Z #null)
(define EL0 #null) (define HEN #null) (define HIST #null)
(define PAIR_A #null) (define PAIR_B #null) (define PAIR_N 0)

;; 网格运行期缓冲（init_buffers 预分配；之后只 set_item!，切换纽结不分配新表）
(define VGX #null) (define VGY #null) (define VGZ #null)
(define VNX #null) (define VNY #null) (define VNZ #null)
(define FIA #null) (define FIB #null) (define FIC #null)
(define FNR #null) (define FNG #null) (define FNB #null)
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

      ;; 底栏四枚按钮：宽度按标签实测宽 + 两侧内边距；剩余空间平分到三处间隔
      (set! BTPAD (u 7))
      (set! BTH (max2 1 (min2 (- BAR_H (* 2 (u 2))) (+ LH (u 4)))))
      (set! BW1 (+ (rnd (tw "上一个")) (* 2 BTPAD)))
      (set! BW2 (+ (rnd (tw "列表")) (* 2 BTPAD)))
      (set! BW3 (+ (rnd (tw "下一个")) (* 2 BTPAD)))
      (set! BW4 (+ (rnd (tw "松弛")) (* 2 BTPAD)))
      (set! BTN_Y (+ BOT_Y (Math.floor (/ (- BAR_H BTH) 2.0))))
      (set! avail (- (- SW (* 2 (u 8))) (+ (+ BW1 BW2) (+ BW3 BW4))))
      (if (< avail 0) (set! ok 0) #f)
      (set! BTNGAP (if (< avail 0) 0 (Math.floor (/ avail 3.0))))
      (set! BX1 (u 8))
      (set! BX2 (+ (+ BX1 BW1) BTNGAP))
      (set! BX3 (+ (+ BX2 BW2) BTNGAP))
      (set! BX4 (+ (+ BX3 BW3) BTNGAP))
      (if (< BTH IH) (set! ok 0) #f)
      (BTN.set_rect BTN_PREV (rnd BX1) BTN_Y (rnd BW1) (rnd BTH))
      (BTN.set_rect BTN_LIST (rnd BX2) BTN_Y (rnd BW2) (rnd BTH))
      (BTN.set_rect BTN_NEXT (rnd BX3) BTN_Y (rnd BW3) (rnd BTH))
      (BTN.set_rect BTN_REL (rnd BX4) BTN_Y (rnd BW4) (rnd BTH))
      (BTN.set_font BTN_PREV (+ 512 PM))
      (BTN.set_font BTN_LIST (+ 512 PM))
      (BTN.set_font BTN_NEXT (+ 512 PM))
      (BTN.set_font BTN_REL (+ 512 PM))
      (set! LRAD (max2 2.0 (u 4)))
      (BTN.set_radius BTN_PREV (rnd (u 5)))
      (BTN.set_radius BTN_LIST (rnd (u 5)))
      (BTN.set_radius BTN_NEXT (rnd (u 5)))
      (BTN.set_radius BTN_REL (rnd (u 5)))
      ;; 松弛 HUD 面板（左上角，随字号/分辨率缩放）
      (set! RH_X (u 8))
      (set! RH_Y (+ TOP_H (u 5)))
      (set! RH_W (u 88))
      (set! RH_H (u 50))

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
      (set! SBUF (zero_list (* MAX_NV 3)))
      (set! FBK (zero_list MAX_NF)) (set! ORDER (zero_list MAX_NF))
      (set! BCNT (zero_list NB)) (set! BPOS (zero_list NB))
      (set! CLEN (zero_list (+ MAX_NSEG 1)))
      (set! RCR (zero_list MAX_NSEG)) (set! RCG (zero_list MAX_NSEG)) (set! RCB (zero_list MAX_NSEG))
      (set! CA (zero_list NSIDE)) (set! CB (zero_list NSIDE))
      (set! PX (zero_list MAX_NSEG)) (set! PY (zero_list MAX_NSEG)) (set! PZ (zero_list MAX_NSEG))
      (set! TX (zero_list MAX_NSEG)) (set! TY (zero_list MAX_NSEG)) (set! TZ (zero_list MAX_NSEG))
      (set! VX (zero_list MAX_NSEG)) (set! VY (zero_list MAX_NSEG)) (set! VZ (zero_list MAX_NSEG))
      (set! FX (zero_list MAX_NSEG)) (set! FY (zero_list MAX_NSEG)) (set! FZ (zero_list MAX_NSEG))
      (set! RX (zero_list MAX_NSEG)) (set! RY (zero_list MAX_NSEG)) (set! RZ (zero_list MAX_NSEG))
      (set! TD2X (zero_list MAX_NSEG)) (set! TD2Y (zero_list MAX_NSEG)) (set! TD2Z (zero_list MAX_NSEG))
      (set! EL0 (zero_list MAX_NSEG)) (set! HEN (zero_list MAX_NSEG))
      (set! BR (zero_list MAX_NSEG)) (set! BG (zero_list MAX_NSEG)) (set! BB (zero_list MAX_NSEG))
      (set! CA_P (zero_list PREV_SIDE)) (set! CB_P (zero_list PREV_SIDE))
      (set! PFIA (zero_list MAX_PNF)) (set! PFIB (zero_list MAX_PNF)) (set! PFIC (zero_list MAX_PNF))
      (set! CFA FIA) (set! CFB FIB) (set! CFC FIC)
      (set! HIST (zero_list HIST_MAX))
      (set! PAIR_A (zero_list MAX_PAIRS)) (set! PAIR_B (zero_list MAX_PAIRS))
      (set! PAIR_N 0)
      (set! i 0)
      (while (< i NSIDE)
        {
          (set! tt (* PI2 (/ (+ i 0.0) (+ NSIDE 0.0))))
          (set_item! CA i (Math.cos tt))
          (set_item! CB i (Math.sin tt))
          (set! i (+ i 1))
        })
      (set! i 0)
      (while (< i PREV_SIDE)
        {
          (set! tt (* PI2 (/ (+ i 0.0) (+ PREV_SIDE 0.0))))
          (set_item! CA_P i (Math.cos tt))
          (set_item! CB_P i (Math.sin tt))
          (set! i (+ i 1))
        })
      #t
    }))

;; ---- 网格拓扑/弧长基色缓存 + 运行时顶点更新（松弛期用轻量预览网格）------------
(define init_base_colors
  (lambda ()
    (define n NPHYS)
    (define i 0) (define j 0)
    (define x 0.0) (define y 0.0) (define z 0.0)
    (define x2 0.0) (define y2 0.0) (define z2 0.0)
    (define segl 0.0) (define sacc 0.0) (define total 0.0)
    (define tm 0.0) (define wA 0.0) (define wB 0.0) (define wC 0.0)
    (define rr 0.0) (define gg 0.0) (define bb 0.0)
    {
      (set! i 0) (set! sacc 0.0)
      (while (< i n)
        {
          (set_item! CLEN i sacc)
          (set! j (+ i 1))
          (if (== j n) (set! j 0) #f)
          (set! x (get_item TX i)) (set! y (get_item TY i)) (set! z (get_item TZ i))
          (set! x2 (get_item TX j)) (set! y2 (get_item TY j)) (set! z2 (get_item TZ j))
          (set! segl (Math.sqrt (+ (* (- x2 x) (- x2 x))
                                   (+ (* (- y2 y) (- y2 y)) (* (- z2 z) (- z2 z))))))
          (set! sacc (+ sacc segl))
          (set! i (+ i 1))
        })
      (set_item! CLEN n sacc)
      (set! total sacc)
      (if (< total 1e-6) (set! total 1.0) #f)
      (set! TOTLEN total)

      (set! i 0)
      (while (< i n)
        {
          (set! tm (* PI2 (/ (get_item CLEN i) total)))
          (set! wA (+ 0.5 (* 0.5 (Math.cos tm))))
          (set! wB (+ 0.5 (* 0.5 (Math.cos (+ tm PHI_B)))))
          (set! wC (+ 0.5 (* 0.5 (Math.cos (+ tm PHI_C)))))
          (set! rr (/ (+ (+ (* 64.0 wA) (* 132.0 wB)) (* 255.0 wC)) 1.5))
          (set! gg (/ (+ (+ (* 218.0 wA) (* 112.0 wB)) (* 100.0 wC)) 1.5))
          (set! bb (/ (+ (+ (* 255.0 wA) (* 255.0 wB)) (* 160.0 wC)) 1.5))
          (set_item! BR i rr) (set_item! BG i gg) (set_item! BB i bb)
          (set_item! RCR i rr) (set_item! RCG i gg) (set_item! RCB i bb)
          (set! i (+ i 1))
        })
      #t
    }))

;; 面索引只依赖环数与截面边数：全质量网格与松弛预览网格都在这里一次性建好。
(define init_face_topology
  (lambda ()
    (define n NPHYS)
    (define i 0) (define j 0) (define f 0)
    (define i2 0) (define j2 0)
    (define a 0) (define b 0) (define c 0) (define d 0)
    {
      (if (== TOPO_N n)
          #t
          {
            ;; 全质量网格（160 环 × 18 边）
            (set! f 0) (set! i 0)
            (while (< i n)
              {
                (set! i2 (+ i 1))
                (if (== i2 n) (set! i2 0) #f)
                (set! j 0)
                (while (< j NSIDE)
                  {
                    (set! j2 (+ j 1))
                    (if (== j2 NSIDE) (set! j2 0) #f)
                    (set! a (+ (* i NSIDE) j))
                    (set! b (+ (* i2 NSIDE) j))
                    (set! c (+ (* i2 NSIDE) j2))
                    (set! d (+ (* i NSIDE) j2))
                    (set_item! FIA f a) (set_item! FIB f b) (set_item! FIC f c)
                    (set! f (+ f 1))
                    (set_item! FIA f a) (set_item! FIB f c) (set_item! FIC f d)
                    (set! f (+ f 1))
                    (set! j (+ j 1))
                  })
                (set! i (+ i 1))
              })
            ;; 预览网格（PREV_N 环 × PREV_SIDE 边）
            (set! f 0) (set! i 0)
            (while (< i PREV_N)
              {
                (set! i2 (+ i 1))
                (if (== i2 PREV_N) (set! i2 0) #f)
                (set! j 0)
                (while (< j PREV_SIDE)
                  {
                    (set! j2 (+ j 1))
                    (if (== j2 PREV_SIDE) (set! j2 0) #f)
                    (set! a (+ (* i PREV_SIDE) j))
                    (set! b (+ (* i2 PREV_SIDE) j))
                    (set! c (+ (* i2 PREV_SIDE) j2))
                    (set! d (+ (* i PREV_SIDE) j2))
                    (set_item! PFIA f a) (set_item! PFIB f b) (set_item! PFIC f c)
                    (set! f (+ f 1))
                    (set_item! PFIA f a) (set_item! PFIB f c) (set_item! PFIC f d)
                    (set! f (+ f 1))
                    (set! j (+ j 1))
                  })
                (set! i (+ i 1))
              })
            (set! TOPO_N n)
            #t
          })
      #t
    }))

;; 全质量网格（静态/收敛后显示：NPHYS 环 × NSIDE 边）
(define build_full_mesh
  (lambda ()
    (define N 0)
    (define i 0) (define j 0) (define im 0) (define ip 0)
    (define x 0.0) (define y 0.0) (define z 0.0)
    (define xp 0.0) (define yp 0.0) (define zp 0.0)
    (define xm 0.0) (define ym 0.0) (define zm 0.0)
    (define baseR 0.0) (define baseG 0.0) (define baseB 0.0)
    (define tx 0.0) (define ty 0.0) (define tz 0.0) (define tl 0.0)
    (define nx 0.0) (define ny 0.0) (define nz 0.0) (define nl 0.0)
    (define bx 0.0) (define by 0.0) (define bz 0.0)
    (define cv 0.0) (define sv 0.0)
    (define rx 0.0) (define ry 0.0) (define rz 0.0)
    (define vi 0)
    {
      (set! N NPHYS)
      (set! NSEG_CUR N)
      (set! DISP_SIDE NSIDE)
      (set! CFA FIA) (set! CFB FIB) (set! CFC FIC)
      (set! NV_CUR (* N NSIDE))
      (set! NF_CUR (* (* N NSIDE) 2))

      (set! i 0)
      (while (< i N)
        {
          (set! baseR (get_item BR i))
          (set! baseG (get_item BG i))
          (set! baseB (get_item BB i))
          (set_item! RCR i baseR)
          (set_item! RCG i baseG)
          (set_item! RCB i baseB)
          (set! i (+ i 1))
        })

      (set! i 0)
      (while (< i N)
        {
          (set! im (- i 1)) (if (< im 0) (set! im (- N 1)) #f)
          (set! ip (+ i 1)) (if (>= ip N) (set! ip 0) #f)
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
      #t
    }))

;; 松弛预览网格（PREV_N 环 × PREV_SIDE 边，约 1/3 面数；动画流畅，收敛后切回全质量网格）
(define build_preview_mesh
  (lambda ()
    (define i 0) (define j 0) (define im 0) (define ip 0)
    (define ii 0) (define iim 0) (define iip 0)
    (define x 0.0) (define y 0.0) (define z 0.0)
    (define xp 0.0) (define yp 0.0) (define zp 0.0)
    (define xm 0.0) (define ym 0.0) (define zm 0.0)
    (define baseR 0.0) (define baseG 0.0) (define baseB 0.0)
    (define heat 0.0) (define mix 0.0)
    (define tx 0.0) (define ty 0.0) (define tz 0.0) (define tl 0.0)
    (define nx 0.0) (define ny 0.0) (define nz 0.0) (define nl 0.0)
    (define bx 0.0) (define by 0.0) (define bz 0.0)
    (define cv 0.0) (define sv 0.0)
    (define rx 0.0) (define ry 0.0) (define rz 0.0)
    (define vi 0)
    {
      (set! NSEG_CUR NPHYS)
      (set! DISP_SIDE PREV_SIDE)
      (set! CFA PFIA) (set! CFB PFIB) (set! CFC PFIC)
      (set! NV_CUR (* PREV_N PREV_SIDE))
      (set! NF_CUR (* (* PREV_N PREV_SIDE) 2))

      (set! i 0)
      (while (< i PREV_N)
        {
          (set! ii (* i PREV_STRIDE))
          (set! baseR (get_item BR ii))
          (set! baseG (get_item BG ii))
          (set! baseB (get_item BB ii))
          (if (== REL_ACTIVE 1)
              {
                (if (< REL_EMAX 1e-9)
                    (set! heat 0.0)
                    (set! heat (/ (get_item HEN ii) REL_EMAX)))
                (if (< heat 0.0) (set! heat 0.0) #f)
                (if (> heat 1.0) (set! heat 1.0) #f)
                (set! heat (Math.sqrt heat))
                (set! mix (* 0.90 heat))
                (set! baseR (+ (* baseR (- 1.0 mix)) (* 255.0 mix)))
                (set! baseG (+ (* baseG (- 1.0 mix)) (* 164.0 mix)))
                (set! baseB (+ (* baseB (- 1.0 mix)) (* 52.0 mix)))
              }
              #f)
          (set_item! RCR i baseR)
          (set_item! RCG i baseG)
          (set_item! RCB i baseB)
          (set! i (+ i 1))
        })

      (set! i 0)
      (while (< i PREV_N)
        {
          (set! im (- i 1)) (if (< im 0) (set! im (- PREV_N 1)) #f)
          (set! ip (+ i 1)) (if (>= ip PREV_N) (set! ip 0) #f)
          (set! ii (* i PREV_STRIDE))
          (set! iim (* im PREV_STRIDE))
          (set! iip (* ip PREV_STRIDE))
          (set! x (get_item PX ii)) (set! y (get_item PY ii)) (set! z (get_item PZ ii))
          (set! xp (get_item PX iip)) (set! yp (get_item PY iip)) (set! zp (get_item PZ iip))
          (set! xm (get_item PX iim)) (set! ym (get_item PY iim)) (set! zm (get_item PZ iim))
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
          (while (< j PREV_SIDE)
            {
              (set! cv (get_item CA_P j))
              (set! sv (get_item CB_P j))
              (set! rx (+ (* cv nx) (* sv bx)))
              (set! ry (+ (* cv ny) (* sv by)))
              (set! rz (+ (* cv nz) (* sv bz)))
              (set! vi (+ (* i PREV_SIDE) j))
              (set_item! VGX vi (+ x (* TR rx)))
              (set_item! VGY vi (+ y (* TR ry)))
              (set_item! VGZ vi (+ z (* TR rz)))
              (set_item! VNX vi rx) (set_item! VNY vi ry) (set_item! VNZ vi rz)
              (set! j (+ j 1))
            })
          (set! i (+ i 1))
        })
      #t
    }))

(define build_mesh_for
  (lambda ()
    {
      (if (== REL_ACTIVE 1)
          (build_preview_mesh)
          (build_full_mesh))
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
    (define fnx 0.0) (define fny 0.0) (define fnz 0.0) (define fl 0.0)
    (define ia 0) (define ib 0) (define ic 0)
    (define z0 0.0) (define z1 0.0) (define z2 0.0)
    (define za 0.0) (define b 0) (define vis 0)
    {
      (set! i 0)
      (while (< i NB) { (set_item! BCNT i 0) (set! i (+ i 1)) })
      (set! i 0) (set! vis 0)
      (while (< i NF_CUR)
        {
          (set! ia (get_item CFA i))
          (set! ib (get_item CFB i))
          (set! ic (get_item CFC i))
          (set! fnx (+ (get_item VNX ia) (+ (get_item VNX ib) (get_item VNX ic))))
          (set! fny (+ (get_item VNY ia) (+ (get_item VNY ib) (get_item VNY ic))))
          (set! fnz (+ (get_item VNZ ia) (+ (get_item VNZ ib) (get_item VNZ ic))))
          (set! fl (Math.sqrt (+ (* fnx fnx) (+ (* fny fny) (* fnz fnz)))))
          (if (< fl 1e-9) (set! fl 1.0) #f)
          (set! fnx (/ fnx fl)) (set! fny (/ fny fl)) (set! fnz (/ fnz fl))
          (set! fz (+ (* m20 fnx) (+ (* m21 fny) (* m22 fnz))))
          (if (> fz -0.02)
              {
                (set_item! FNR i fnx) (set_item! FNG i fny) (set_item! FNB i fnz)
                (set! z0 (get_item SBUF (+ (* ia 3) 2)))
                (set! z1 (get_item SBUF (+ (* ib 3) 2)))
                (set! z2 (get_item SBUF (+ (* ic 3) 2)))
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
    (define ri 0)
    {
      (set! t 0)
      (while (< t vis)
        {
          (set! f (get_item ORDER t))
          (set! ia (get_item CFA f))
          (set! ib (get_item CFB f))
          (set! ic (get_item CFC f))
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
          (set! ri (Math.floor (/ f (* 2.0 DISP_SIDE))))
          (set! cr (get_item RCR ri)) (set! cg (get_item RCG ri)) (set! cb (get_item RCB ri))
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
      (BTN.draw_state BTN_REL (BTN.armed BTN_REL))
      #t
    }))

;; ---- 物理松弛可视化：力矢量箭头 + 左上角能量/步数/曲线 HUD ----------------
(define draw_relax_arrows
  (lambda ()
    (define i 0)
    (define x 0.0) (define y 0.0) (define z 0.0)
    (define rx 0.0) (define ry 0.0) (define rz 0.0)
    (define p 0.0) (define sx 0.0) (define sy 0.0)
    (define frx 0.0) (define fry 0.0) (define frz 0.0)
    (define fm 0.0) (define lpx 0.0) (define ux 0.0) (define uy 0.0)
    (define ex 0.0) (define ey 0.0) (define aw 0.0)
    {
      (if (and (== REL_ACTIVE 1) (> REL_FMAX 1e-6))
          {
            (set! aw (max2 1.2 (* 1.1 K)))
            (set! i 0)
            (while (< i NPHYS)
              {
                (set! x (get_item PX i))
                (set! y (get_item PY i))
                (set! z (get_item PZ i))
                (set! rx (+ (* m00 x) (+ (* m01 y) (* m02 z))))
                (set! ry (+ (* m10 x) (+ (* m11 y) (* m12 z))))
                (set! rz (+ (* m20 x) (+ (* m21 y) (* m22 z))))
                (set! p (/ 10.0 (max2 1.2 (- 10.0 rz))))
                (set! sx (+ CX (* (* rx p) SCALE)))
                (set! sy (- CY (* (* ry p) SCALE)))
                (set! frx (+ (* m00 (get_item FX i))
                             (+ (* m01 (get_item FY i)) (* m02 (get_item FZ i)))))
                (set! fry (+ (* m10 (get_item FX i))
                             (+ (* m11 (get_item FY i)) (* m12 (get_item FZ i)))))
                (set! frz (+ (* m20 (get_item FX i))
                             (+ (* m21 (get_item FY i)) (* m22 (get_item FZ i)))))
                (set! fm (Math.sqrt (+ (* frx frx) (+ (* fry fry) (* frz frz)))))
                (if (> fm 1e-6)
                    {
                      (set! lpx (* (u 10) (Math.sqrt (/ fm REL_FMAX))))
                      (set! ux (/ frx fm))
                      (set! uy (/ (- 0.0 fry) fm))
                      (if (> lpx 1.0)
                          {
                            (set! ex (+ sx (* ux lpx)))
                            (set! ey (+ sy (* uy lpx)))
                            (Gfx.draw_line_aa_mode sx sy ex ey aw 255 202 96 1)
                          }
                          #f)
                    }
                    #f)
                (set! i (+ i 10))
              })
          }
          #f)
      #t
    }))

(define draw_relax_hud
  (lambda ()
    (define x 0.0) (define y 0.0) (define w 0.0) (define h 0.0)
    (define gx 0.0) (define gy 0.0) (define gw 0.0) (define gh 0.0)
    (define n 0) (define i 0)
    (define lmin 0.0) (define lmax 0.0) (define lv 0.0) (define span 0.0)
    (define x0 0.0) (define y0 0.0) (define x1 0.0) (define y1 0.0)
    (define v0 0.0) (define v1 0.0)
    (define sval "") (define sw 0.0) (define lw 0.0) (define rad 0)
    {
      (set! x RH_X) (set! y RH_Y) (set! w RH_W) (set! h RH_H)
      (set! rad (rnd (u 5)))
      (set! lw (max2 1.2 (* 1.1 K)))
      (Gfx.rounded_rect (rnd x) (rnd y) (rnd w) (rnd h) rad rad rad rad 8 14 26 208)
      (if (== REL_DONE 1)
          (Gfx.draw_text_px GP "已收敛" (rnd (+ x (u 4))) (rnd (+ y (u 3))) 145 235 180)
          (Gfx.draw_text_px GP "弹性松弛" (rnd (+ x (u 4))) (rnd (+ y (u 3))) 186 224 255))

      (set! sval (String.atom_to_string (Math.round REL_STEP)))
      (set! sw (Gfx.text_width_px GP sval))
      (Gfx.draw_text_px GP sval
                         (rnd (- (+ x w) (+ (u 4) sw)))
                         (rnd (+ y (u 3))) 255 208 120)

      (Gfx.draw_text_px GP "E" (rnd (+ x (u 4))) (rnd (+ y (u 16))) 150 185 220)
      (set! sval (String.atom_to_string (Math.round REL_ENERGY)))
      (Gfx.draw_text_px GP sval (rnd (+ x (u 13))) (rnd (+ y (u 16))) 240 246 255)
      (Gfx.draw_text_px GP "K" (rnd (+ x (u 48))) (rnd (+ y (u 16))) 150 185 220)
      (set! sval (String.atom_to_string (Math.round REL_EKIN)))
      (Gfx.draw_text_px GP sval (rnd (+ x (u 57))) (rnd (+ y (u 16))) 240 246 255)

      (set! gx (+ x (u 4)))
      (set! gy (+ y (u 28)))
      (set! gw (- w (u 8)))
      (set! gh (- h (u 34)))
      (if (< gh 6.0) (set! gh 6.0) #f)
      (set! n REL_HIST_N)
      (if (> n 1)
          {
            (set! lmin 1e9)
            (set! lmax (- 0.0 1e9))
            (set! i 0)
            (while (< i n)
              {
                (set! lv (Math.log (+ (get_item HIST i) 0.001)))
                (if (< lv lmin) (set! lmin lv) #f)
                (if (> lv lmax) (set! lmax lv) #f)
                (set! i (+ i 1))
              })
            (set! span (- lmax lmin))
            (if (< span 1e-4) (set! span 1e-4) #f)
            (set! i 1)
            (while (< i n)
              {
                (set! v0 (Math.log (+ (get_item HIST (- i 1)) 0.001)))
                (set! v1 (Math.log (+ (get_item HIST i) 0.001)))
                (set! x0 (+ gx (* gw (/ (- i 1.0) (- n 1.0)))))
                (set! x1 (+ gx (* gw (/ (+ i 0.0) (- n 1.0)))))
                (set! y0 (- (+ gy gh) (* gh (/ (- v0 lmin) span))))
                (set! y1 (- (+ gy gh) (* gh (/ (- v1 lmin) span))))
                (Gfx.draw_line_aa_mode x0 y0 x1 y1 lw 255 194 96 1)
                (set! i (+ i 1))
              })
          }
          #f)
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
            (draw_relax_arrows)
            (draw_gizmo)
            (if (== REL_PANEL 1) (draw_relax_hud) #f)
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

;; ---- 物理松弛：弹性网络动力学 + 局部能量热图 --------------------------------
;; 目标 TX/TY/TZ 是烘焙好的理想纽结（对称、舒展的平衡构型）。初始状态由同一目标
;; 经过平滑环境形变（压缩 + 低频波）得到，保持拓扑不变；随后在阻尼动力学下松弛：
;;   1) 链边弹簧：每段静止长度 EL0[i]（取自目标），保持弧长均匀；
;;   2) 弯曲弹簧：四阶差分残差 R_i = D2(P)-D2(T)，恢复目标自然曲率；
;;   3) 非邻接软排斥：仅对初始形变后距离小于 3.8×TR 的非相邻节点对生效，防止穿透；
;;   4) 形状记忆锚定弹簧：把每个材料点拉回理想构型的对应位置（保证最终精确收敛）。
;; 每拍（33ms）执行 1 步显示积分；能量耗散到阈值后 snap 到目标，留下静态对称构型。
(define compute_target_geom
  (lambda ()
    (define n NPHYS)
    (define i 0) (define j 0) (define im 0) (define ip 0)
    (define dx 0.0) (define dy 0.0) (define dz 0.0) (define l 0.0)
    {
      (set! i 0)
      (while (< i n)
        {
          (set! j (+ i 1))
          (if (== j n) (set! j 0) #f)
          (set! dx (- (get_item TX j) (get_item TX i)))
          (set! dy (- (get_item TY j) (get_item TY i)))
          (set! dz (- (get_item TZ j) (get_item TZ i)))
          (set! l (Math.sqrt (+ (* dx dx) (+ (* dy dy) (* dz dz)))))
          (set_item! EL0 i l)
          (set! im (- i 1))
          (if (< im 0) (set! im (- n 1)) #f)
          (set! ip (+ i 1))
          (if (>= ip n) (set! ip 0) #f)
          (set_item! TD2X i (+ (- (get_item TX im) (* 2.0 (get_item TX i))) (get_item TX ip)))
          (set_item! TD2Y i (+ (- (get_item TY im) (* 2.0 (get_item TY i))) (get_item TY ip)))
          (set_item! TD2Z i (+ (- (get_item TZ im) (* 2.0 (get_item TZ i))) (get_item TZ ip)))
          (set! i (+ i 1))
        })
      #t
    }))

(define seed_relax_state
  (lambda ()
    (define n NPHYS)
    (define i 0)
    (define x 0.0) (define y 0.0) (define z 0.0)
    (define px 0.0) (define py 0.0) (define pz 0.0)
    {
      (set! i 0)
      (while (< i n)
        {
          (set! x (get_item TX i))
          (set! y (get_item TY i))
          (set! z (get_item TZ i))
          (set! px (+ (+ (* 0.84 x) (* 0.38 (Math.sin (+ (* 0.70 y) 0.4)))) (* 0.10 z)))
          (set! py (- (- (* 0.84 y) (* 0.34 (Math.sin (+ (* 0.62 x) 1.2)))) (* 0.08 z)))
          (set! pz (+ (+ (* 0.90 z) (* 0.34 (Math.sin (+ (* 0.85 x) 0.7))))
                       (* 0.14 (Math.sin (+ (* 0.65 y) 0.3)))))
          (set_item! PX i px)
          (set_item! PY i py)
          (set_item! PZ i pz)
          (set_item! VX i 0.0)
          (set_item! VY i 0.0)
          (set_item! VZ i 0.0)
          (set_item! FX i 0.0)
          (set_item! FY i 0.0)
          (set_item! FZ i 0.0)
          (set! i (+ i 1))
        })
      #t
    }))

(define build_physics_pairs
  (lambda ()
    (define n NPHYS)
    (define i 0) (define j 0)
    (define sep 0) (define rc 0.0) (define rc2 0.0)
    (define dx 0.0) (define dy 0.0) (define dz 0.0) (define d2 0.0)
    {
      (set! PAIR_N 0)
      (set! rc (* PH_RCF TR))
      (set! rc2 (* rc rc))
      (set! i 0)
      (while (< i n)
        {
          (set! j (+ i 1))
          (while (< j n)
            {
              (set! sep (- j i))
              (if (> sep (/ n 2.0)) (set! sep (- n sep)) #f)
              (if (> sep PH_SKIP)
                  {
                    (set! dx (- (get_item PX i) (get_item PX j)))
                    (set! dy (- (get_item PY i) (get_item PY j)))
                    (set! dz (- (get_item PZ i) (get_item PZ j)))
                    (set! d2 (+ (* dx dx) (+ (* dy dy) (* dz dz))))
                    (if (< d2 rc2)
                        (if (< PAIR_N MAX_PAIRS)
                            {
                              (set_item! PAIR_A PAIR_N i)
                              (set_item! PAIR_B PAIR_N j)
                              (set! PAIR_N (+ PAIR_N 1))
                            }
                            #f)
                        #f)
                  }
                  #f)
              (set! j (+ j 1))
            })
          (set! i (+ i 1))
        })
      #t
    }))

(define compute_energy
  (lambda ()
    (define n NPHYS)
    (define i 0) (define j 0) (define im 0) (define ip 0)
    (define a 0) (define b 0)
    (define dx 0.0) (define dy 0.0) (define dz 0.0)
    (define ex 0.0) (define ey 0.0) (define ez 0.0) (define len 0.0) (define dl 0.0)
    (define rx 0.0) (define ry 0.0) (define rz 0.0)
    (define vx 0.0) (define vy 0.0) (define vz 0.0)
    (define eedge 0.0) (define ebend 0.0) (define eanch 0.0) (define erep 0.0)
    (define ekin 0.0) (define vmax2 0.0) (define dmax2 0.0) (define v2 0.0)
    (define d2tmp 0.0) (define raw 0.0)
    (define rc 0.0) (define d 0.0) (define dd 0.0)
    {
      (set! eedge 0.0) (set! ebend 0.0) (set! eanch 0.0) (set! ekin 0.0)
      (set! vmax2 0.0) (set! dmax2 0.0)
      (set! i 0)
      (while (< i n)
        {
          (set! dx (- (get_item PX i) (get_item TX i)))
          (set! dy (- (get_item PY i) (get_item TY i)))
          (set! dz (- (get_item PZ i) (get_item TZ i)))
          (set! d2tmp (+ (* dx dx) (+ (* dy dy) (* dz dz))))
          (set! eanch (+ eanch (* 0.5 (* PH_KA d2tmp))))
          (if (> d2tmp dmax2) (set! dmax2 d2tmp) #f)

          (set! j (+ i 1))
          (if (== j n) (set! j 0) #f)
          (set! ex (- (get_item PX j) (get_item PX i)))
          (set! ey (- (get_item PY j) (get_item PY i)))
          (set! ez (- (get_item PZ j) (get_item PZ i)))
          (set! len (Math.sqrt (+ (* ex ex) (+ (* ey ey) (* ez ez)))))
          (set! dl (- len (get_item EL0 i)))
          (set! eedge (+ eedge (* 0.5 (* PH_KS (* dl dl)))))

          (set! im (- i 1))
          (if (< im 0) (set! im (- n 1)) #f)
          (set! ip (+ i 1))
          (if (>= ip n) (set! ip 0) #f)
          (set! rx (- (+ (- (get_item PX im) (* 2.0 (get_item PX i))) (get_item PX ip))
                      (get_item TD2X i)))
          (set! ry (- (+ (- (get_item PY im) (* 2.0 (get_item PY i))) (get_item PY ip))
                      (get_item TD2Y i)))
          (set! rz (- (+ (- (get_item PZ im) (* 2.0 (get_item PZ i))) (get_item PZ ip))
                      (get_item TD2Z i)))
          (set! ebend (+ ebend (* 0.5 (* PH_KB (+ (* rx rx) (+ (* ry ry) (* rz rz)))))))
          (set! raw (+ (* PH_KA d2tmp)
                       (* PH_KB (+ (* rx rx) (+ (* ry ry) (* rz rz))))))
          (set_item! HEN i raw)

          (set! vx (get_item VX i))
          (set! vy (get_item VY i))
          (set! vz (get_item VZ i))
          (set! v2 (+ (* vx vx) (+ (* vy vy) (* vz vz))))
          (set! ekin (+ ekin (* 0.5 v2)))
          (if (> v2 vmax2) (set! vmax2 v2) #f)
          (set! i (+ i 1))
        })

      (set! erep 0.0)
      (set! rc (* PH_RCF TR))
      (set! i 0)
      (while (< i PAIR_N)
        {
          (set! a (get_item PAIR_A i))
          (set! b (get_item PAIR_B i))
          (set! dx (- (get_item PX a) (get_item PX b)))
          (set! dy (- (get_item PY a) (get_item PY b)))
          (set! dz (- (get_item PZ a) (get_item PZ b)))
          (set! d (Math.sqrt (+ (* dx dx) (+ (* dy dy) (* dz dz)))))
          (if (< d rc)
              {
                (set! dd (- rc d))
                (set! erep (+ erep (* 0.5 (* PH_KR (* dd dd)))))
              }
              #f)
          (set! i (+ i 1))
        })

      (set! REL_ENERGY (+ (+ eedge ebend) (+ eanch erep)))
      (set! REL_EKIN ekin)
      (set! REL_VMAX (Math.sqrt vmax2))
      (set! REL_DMAX (Math.sqrt dmax2))
      #t
    }))

(define physics_step
  (lambda ()
    (define n NPHYS)
    (define i 0) (define j 0) (define im 0) (define ip 0)
    (define a 0) (define b 0)
    (define x 0.0) (define y 0.0) (define z 0.0)
    (define ex 0.0) (define ey 0.0) (define ez 0.0)
    (define len 0.0) (define f 0.0) (define fx 0.0) (define fy 0.0) (define fz 0.0)
    (define rx 0.0) (define ry 0.0) (define rz 0.0)
    (define d4x 0.0) (define d4y 0.0) (define d4z 0.0)
    (define vx 0.0) (define vy 0.0) (define vz 0.0)
    (define p2 0.0) (define fmax2 0.0)
    (define rc 0.0) (define dx 0.0) (define dy 0.0) (define dz 0.0)
    (define d 0.0) (define fm 0.0)
    {
      ;; 1) 形状记忆锚定弹簧（理想构型为自然位置）
      (set! i 0)
      (while (< i n)
        {
          (set_item! FX i (* PH_KA (- (get_item TX i) (get_item PX i))))
          (set_item! FY i (* PH_KA (- (get_item TY i) (get_item PY i))))
          (set_item! FZ i (* PH_KA (- (get_item TZ i) (get_item PZ i))))
          (set! i (+ i 1))
        })

      ;; 2) 链边弹簧（静止长度取目标边 EL0[i]）
      (set! i 0)
      (while (< i n)
        {
          (set! j (+ i 1))
          (if (== j n) (set! j 0) #f)
          (set! ex (- (get_item PX j) (get_item PX i)))
          (set! ey (- (get_item PY j) (get_item PY i)))
          (set! ez (- (get_item PZ j) (get_item PZ i)))
          (set! len (Math.sqrt (+ (* ex ex) (+ (* ey ey) (* ez ez)))))
          (if (< len 1e-9) (set! len 1e-9) #f)
          (set! f (/ (* PH_KS (- len (get_item EL0 i))) len))
          (set! fx (* f ex))
          (set! fy (* f ey))
          (set! fz (* f ez))
          (set_item! FX i (+ (get_item FX i) fx))
          (set_item! FY i (+ (get_item FY i) fy))
          (set_item! FZ i (+ (get_item FZ i) fz))
          (set_item! FX j (- (get_item FX j) fx))
          (set_item! FY j (- (get_item FY j) fy))
          (set_item! FZ j (- (get_item FZ j) fz))
          (set! i (+ i 1))
        })

      ;; 3) 自然曲率弯曲弹簧：R = D2(P) - D2(T)，力 = -KB * D2(R)
      (set! i 0)
      (while (< i n)
        {
          (set! im (- i 1))
          (if (< im 0) (set! im (- n 1)) #f)
          (set! ip (+ i 1))
          (if (>= ip n) (set! ip 0) #f)
          (set_item! RX i (- (+ (- (get_item PX im) (* 2.0 (get_item PX i))) (get_item PX ip))
                             (get_item TD2X i)))
          (set_item! RY i (- (+ (- (get_item PY im) (* 2.0 (get_item PY i))) (get_item PY ip))
                             (get_item TD2Y i)))
          (set_item! RZ i (- (+ (- (get_item PZ im) (* 2.0 (get_item PZ i))) (get_item PZ ip))
                             (get_item TD2Z i)))
          (set! i (+ i 1))
        })
      (set! i 0)
      (while (< i n)
        {
          (set! im (- i 1))
          (if (< im 0) (set! im (- n 1)) #f)
          (set! ip (+ i 1))
          (if (>= ip n) (set! ip 0) #f)
          (set! d4x (+ (- (get_item RX im) (* 2.0 (get_item RX i))) (get_item RX ip)))
          (set! d4y (+ (- (get_item RY im) (* 2.0 (get_item RY i))) (get_item RY ip)))
          (set! d4z (+ (- (get_item RZ im) (* 2.0 (get_item RZ i))) (get_item RZ ip)))
          (set_item! FX i (- (get_item FX i) (* PH_KB d4x)))
          (set_item! FY i (- (get_item FY i) (* PH_KB d4y)))
          (set_item! FZ i (- (get_item FZ i) (* PH_KB d4z)))
          (set! i (+ i 1))
        })

      ;; 4) 非邻接软排斥（截断半径外为零，理想构型处为零）
      (set! rc (* PH_RCF TR))
      (set! i 0)
      (while (< i PAIR_N)
        {
          (set! a (get_item PAIR_A i))
          (set! b (get_item PAIR_B i))
          (set! dx (- (get_item PX a) (get_item PX b)))
          (set! dy (- (get_item PY a) (get_item PY b)))
          (set! dz (- (get_item PZ a) (get_item PZ b)))
          (set! d (Math.sqrt (+ (* dx dx) (+ (* dy dy) (* dz dz)))))
          (if (and (< d rc) (> d 1e-9))
              {
                (set! fm (/ (* PH_KR (- rc d)) d))
                (set! fx (* fm dx))
                (set! fy (* fm dy))
                (set! fz (* fm dz))
                (set_item! FX a (+ (get_item FX a) fx))
                (set_item! FY a (+ (get_item FY a) fy))
                (set_item! FZ a (+ (get_item FZ a) fz))
                (set_item! FX b (- (get_item FX b) fx))
                (set_item! FY b (- (get_item FY b) fy))
                (set_item! FZ b (- (get_item FZ b) fz))
              }
              #f)
          (set! i (+ i 1))
        })

      ;; 5) 半隐式欧拉积分 + 过阻尼耗散；记录本步最大力幅（箭头归一化用）
      (set! fmax2 0.0)
      (set! i 0)
      (while (< i n)
        {
          (set! fx (get_item FX i))
          (set! fy (get_item FY i))
          (set! fz (get_item FZ i))
          (set! p2 (+ (* fx fx) (+ (* fy fy) (* fz fz))))
          (if (> p2 fmax2) (set! fmax2 p2) #f)
          (set! vx (* (+ (get_item VX i) (* fx PH_DT)) PH_DAMP))
          (set! vy (* (+ (get_item VY i) (* fy PH_DT)) PH_DAMP))
          (set! vz (* (+ (get_item VZ i) (* fz PH_DT)) PH_DAMP))
          (set_item! VX i vx)
          (set_item! VY i vy)
          (set_item! VZ i vz)
          (set_item! PX i (+ (get_item PX i) (* vx PH_DT)))
          (set_item! PY i (+ (get_item PY i) (* vy PH_DT)))
          (set_item! PZ i (+ (get_item PZ i) (* vz PH_DT)))
          (set! i (+ i 1))
        })
      (set! REL_FMAX (Math.sqrt fmax2))
      (set! REL_STEP (+ REL_STEP 1))
      #t
    }))

(define push_history
  (lambda ()
    (define i 0)
    {
      (if (< REL_HIST_N HIST_MAX)
          {
            (set_item! HIST REL_HIST_N REL_ENERGY)
            (set! REL_HIST_N (+ REL_HIST_N 1))
          }
          {
            (set! i 1)
            (while (< i HIST_MAX)
              {
                (set_item! HIST (- i 1) (get_item HIST i))
                (set! i (+ i 1))
              })
            (set_item! HIST (- HIST_MAX 1) REL_ENERGY)
          })
      #t
    }))

(define start_relaxation
  (lambda ()
    (define i 0)
    {
      (seed_relax_state)
      (build_physics_pairs)
      (set! REL_STEP 0)
      (set! REL_ACTIVE 1)
      (set! REL_DONE 0)
      (set! REL_PANEL 1)
      (set! REL_DONE_T 0)
      (set! REL_HIST_N 0)
      (set! REL_PMS 0.0) (set! REL_RMS 0.0) (set! REL_TICKS 0)
      (set! REL_FMAX 1.0)
      (set! REL_EMAX 1e-6)
      (compute_energy)
      (set! i 0)
      (while (< i NPHYS)
        {
          (if (> (get_item HEN i) REL_EMAX) (set! REL_EMAX (get_item HEN i)) #f)
          (set! i (+ i 1))
        })
      (push_history)
      (build_mesh_for)
      #t
    }))

(define physics_tick
  (lambda ()
    (define i 0)
    (define conv 0)
    (define pt0 0)
    {
      (set! pt0 (Diag.ms))
      (if (== REL_ACTIVE 1)
          {
            (physics_step)
            (compute_energy)
            (push_history)
            (set! conv 0)
            (if (>= REL_STEP PH_MAXSTEPS) (set! conv 1) #f)
            (if (and (> REL_STEP 20) (and (< REL_VMAX PH_VEPS) (< REL_DMAX PH_DEPS)))
                (set! conv 1)
                #f)
            (if (== conv 1)
                {
                  (set! i 0)
                  (while (< i NPHYS)
                    {
                      (set_item! PX i (get_item TX i))
                      (set_item! PY i (get_item TY i))
                      (set_item! PZ i (get_item TZ i))
                      (set_item! VX i 0.0)
                      (set_item! VY i 0.0)
                      (set_item! VZ i 0.0)
                      (set! i (+ i 1))
                    })
                  (set! REL_ACTIVE 0)
                  (set! REL_DONE 1)
                  (set! REL_DONE_T 24)
                  (compute_energy)
                  (build_mesh_for)
                  (display "[primeknots] relax knot=") (display CUR_ID)
                  (display " steps=") (display REL_STEP)
                  (display " conv=") (display conv)
                  (display " phys_ms=") (display (Math.round REL_PMS))
                  (display " tick_ms=") (display (Math.round REL_RMS))
                  (display " ticks=") (display REL_TICKS)
                  (newline)
                }
                {
                  (build_mesh_for)
                })
            (set! view_dirty 1)
          }
          #f)
      (set! REL_PMS (+ REL_PMS (- (Diag.ms) pt0)))
      #t
    }))


;; ---- 选结 / 模式切换 --------------------------------------------------------
(define load_knot
  (lambda (idx)
    (define ent #null)
    (define pts '())
    (define n 0)
    (define i 0)
    (define x 0.0) (define y 0.0) (define z 0.0)
    {
      (if (< idx 0) (set! idx (+ idx KNOT_N)) #f)
      (if (>= idx KNOT_N) (set! idx 0) #f)
      (set! CUR_IDX idx)
      (set! ent (get_item KNOTS idx))
      (set! CUR_ID (get_item ent 0))
      (set! CUR_CROSS (get_item ent 1))
      (set! TR (get_item ent 2))
      (set! CUR_PTS (get_item ent 3))
      ;; 理想构型写入目标缓冲；当前状态先做平滑环境形变，再启动物理松弛
      (set! n (Math.round (/ (+ (length CUR_PTS) 0.0) 3.0)))
      (set! NPHYS n)
      (set! i 0)
      (while (< i n)
        {
          (set! x (get_item CUR_PTS (+ (* i 3) 0)))
          (set! y (get_item CUR_PTS (+ (* i 3) 1)))
          (set! z (get_item CUR_PTS (+ (* i 3) 2)))
          (set_item! TX i x)
          (set_item! TY i y)
          (set_item! TZ i z)
          (set! i (+ i 1))
        })
      (compute_target_geom)
      (init_base_colors)
      (init_face_topology)
      (start_relaxation)
      (set! yaw YAW0)
      (set! pitch PITCH0)
      (display "[primeknots] knot ")
      (display CUR_ID)
      (display " idx=") (display (+ idx 1)) (display "/") (display KNOT_N)
      (display " nseg=") (display NSEG_CUR)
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

(define replay_relax
  (lambda ()
    {
      (if (== SHOW_LIST 1) (set_list_mode 0) #f)
      (start_relaxation)
      (set! view_dirty 1)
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
      (if (BTN.track BTN_REL)
          (replay_relax)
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
    (define tt0 0)
    {
      (set! tt0 (Diag.ms))
      (EX.check)
      (track_buttons)
      (read_touch)
      (if (== REL_ACTIVE 1)
          (physics_tick)
          (if (> REL_DONE_T 0)
              {
                (set! REL_DONE_T (- REL_DONE_T 1))
                (if (== REL_DONE_T 0)
                    {
                      (set! REL_PANEL 0)
                      (set! REL_DONE 0)
                      (set! view_dirty 1)
                    }
                    #f)
              }
              #f))
      (if (== view_dirty 1)
          {
            (set! view_dirty 0)
            (render_scene)
          }
          #f)
      (set! REL_RMS (+ REL_RMS (- (Diag.ms) tt0)))
      (set! REL_TICKS (+ REL_TICKS 1))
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
      (BTN.set_label BTN_REL "松弛")
      (BTN.set_text_color BTN_PREV 226 236 248)
      (BTN.set_text_color BTN_LIST 226 236 248)
      (BTN.set_text_color BTN_NEXT 226 236 248)
      (BTN.set_text_color BTN_REL 226 236 248)
      (BTN.set_bg BTN_PREV 34 46 64)
      (BTN.set_bg BTN_LIST 34 46 64)
      (BTN.set_bg BTN_NEXT 34 46 64)
      (BTN.set_bg BTN_REL 34 46 64)
      (BTN.set_active_bg BTN_PREV 88 146 206)
      (BTN.set_active_bg BTN_LIST 88 146 206)
      (BTN.set_active_bg BTN_NEXT 88 146 206)
      (BTN.set_active_bg BTN_REL 88 146 206)
      (BTN.set_border BTN_PREV 86 104 130)
      (BTN.set_border BTN_LIST 86 104 130)
      (BTN.set_border BTN_NEXT 86 104 130)
      (BTN.set_border BTN_REL 86 104 130)
      #t
    }))

(define KNOTS
  '(
    ("3_1" 3 0.3156 (2.1555 1.4602 0.5533 2.2830 1.3622 0.4737 2.3972 1.2525 0.3895 2.4969 1.1322 0.3016 2.5813 1.0024 0.2109 2.6491 0.8647 0.1182 2.6999 0.7204 0.0247 2.7330 0.5710 -0.0690 2.7480 0.4186 -0.1623 2.7448 0.2645 -0.2541 2.7234 0.1106 -0.3436 2.6840 -0.0416 -0.4299 2.6271 -0.1905 -0.5121 2.5533 -0.3347 -0.5890 2.4632 -0.4728 -0.6597 2.3579 -0.6033 -0.7235 2.2386 -0.7250 -0.7794 2.1066 -0.8369 -0.8263 1.9632 -0.9379 -0.8639 1.8100 -1.0271 -0.8914 1.6487 -1.1037 -0.9081 1.4811 -1.1671 -0.9135 1.3089 -1.2169 -0.9074 1.1340 -1.2526 -0.8895 0.9586 -1.2745 -0.8593 0.7846 -1.2825 -0.8167 0.6139 -1.2770 -0.7617 0.4490 -1.2585 -0.6937 0.2920 -1.2281 -0.6126 0.1448 -1.1874 -0.5185 0.0105 -1.1378 -0.4106 -0.1081 -1.0834 -0.2876 -0.2050 -1.0320 -0.1459 -0.2902 -0.9992 0.0085 -0.3814 -0.9843 0.1622 -0.4935 -0.9764 0.3017 -0.6247 -0.9593 0.4227 -0.7662 -0.9292 0.5286 -0.9136 -0.8851 0.6208 -1.0636 -0.8268 0.7000 -1.2137 -0.7541 0.7659 -1.3615 -0.6676 0.8191 -1.5049 -0.5678 0.8598 -1.6419 -0.4556 0.8883 -1.7707 -0.3319 0.9045 -1.8897 -0.1978 0.9090 -1.9974 -0.0545 0.9022 -2.0926 0.0964 0.8841 -2.1741 0.2536 0.8555 -2.2408 0.4156 0.8171 -2.2921 0.5807 0.7694 -2.3271 0.7473 0.7129 -2.3456 0.9138 0.6488 -2.3471 1.0785 0.5778 -2.3317 1.2397 0.5008 -2.2993 1.3959 0.4187 -2.2504 1.5454 0.3327 -2.1853 1.6868 0.2436 -2.1048 1.8184 0.1521 -2.0098 1.9391 0.0594 -1.9012 2.0473 -0.0336 -1.7803 2.1418 -0.1264 -1.6485 2.2216 -0.2183 -1.5072 2.2859 -0.3082 -1.3579 2.3339 -0.3952 -1.2023 2.3652 -0.4786 -1.0416 2.3793 -0.5572 -0.8777 2.3765 -0.6298 -0.7121 2.3566 -0.6958 -0.5466 2.3200 -0.7543 -0.3826 2.2672 -0.8042 -0.2218 2.1988 -0.8447 -0.0659 2.1157 -0.8756 0.0837 2.0188 -0.8960 0.2255 1.9094 -0.9054 0.3582 1.7888 -0.9035 0.4804 1.6582 -0.8899 0.5911 1.5195 -0.8643 0.6892 1.3742 -0.8263 0.7742 1.2246 -0.7759 0.8456 1.0725 -0.7129 0.9026 0.9204 -0.6370 0.9451 0.7706 -0.5479 0.9739 0.6262 -0.4456 0.9895 0.4913 -0.3285 0.9951 0.3728 -0.1942 1.0038 0.2783 -0.0421 1.0304 0.1897 0.1116 1.0760 0.0958 0.2571 1.1277 -0.0208 0.3831 1.1752 -0.1541 0.4933 1.2142 -0.3004 0.5893 1.2424 -0.4570 0.6721 1.2589 -0.6214 0.7420 1.2624 -0.7914 0.7989 1.2521 -0.9649 0.8433 1.2279 -1.1397 0.8754 1.1896 -1.3137 0.8952 1.1374 -1.4851 0.9034 1.0715 -1.6519 0.9001 0.9924 -1.8122 0.8856 0.9006 -1.9643 0.8603 0.7972 -2.1065 0.8250 0.6830 -2.2373 0.7802 0.5589 -2.3552 0.7266 0.4264 -2.4590 0.6649 0.2864 -2.5477 0.5961 0.1405 -2.6202 0.5211 -0.0099 -2.6756 0.4407 -0.1634 -2.7136 0.3560 -0.3184 -2.7336 0.2681 -0.4732 -2.7354 0.1775 -0.6263 -2.7190 0.0855 -0.7759 -2.6846 -0.0072 -0.9205 -2.6326 -0.0998 -1.0581 -2.5634 -0.1916 -1.1875 -2.4781 -0.2819 -1.3073 -2.3773 -0.3694 -1.4161 -2.2623 -0.4537 -1.5129 -2.1342 -0.5336 -1.5967 -1.9941 -0.6080 -1.6668 -1.8437 -0.6760 -1.7225 -1.6845 -0.7369 -1.7634 -1.5180 -0.7897 -1.7893 -1.3460 -0.8334 -1.7999 -1.1703 -0.8675 -1.7955 -0.9926 -0.8915 -1.7761 -0.8147 -0.9045 -1.7421 -0.6386 -0.9063 -1.6944 -0.4660 -0.8965 -1.6335 -0.2987 -0.8749 -1.5604 -0.1385 -0.8409 -1.4763 0.0130 -0.7946 -1.3827 0.1541 -0.7356 -1.2814 0.2835 -0.6637 -1.1745 0.3998 -0.5788 -1.0642 0.5014 -0.4805 -0.9543 0.5877 -0.3680 -0.8506 0.6570 -0.2393 -0.7658 0.7115 -0.0912 -0.6987 0.7739 0.0630 -0.6419 0.8522 0.2139 -0.5726 0.9513 0.3462 -0.4861 1.0577 0.4617 -0.3839 1.1647 0.5630 -0.2671 1.2686 0.6509 -0.1369 1.3668 0.7257 0.0052 1.4572 0.7874 0.1574 1.5382 0.8367 0.3183 1.6083 0.8735 0.4863 1.6662 0.8978 0.6596 1.7110 0.9102 0.8362 1.7419 0.9109 1.0145 1.7584 0.9003 1.1925 1.7601 0.8786 1.3685 1.7467 0.8464 1.5406 1.7184 0.8046 1.7070 1.6752 0.7535 1.8660 1.6174 0.6939 2.0160 1.5455 0.6269))
    ("4_1" 4 0.3011 (-0.8419 0.0562 1.4282 -0.8223 0.2047 1.2673 -0.7714 0.3472 1.1079 -0.6867 0.4838 0.9580 -0.5683 0.6151 0.8277 -0.4423 0.7595 0.7202 -0.3075 0.9143 0.6416 -0.1659 1.0746 0.5904 -0.0202 1.2375 0.5670 0.1388 1.3884 0.5493 0.3064 1.5246 0.5085 0.4792 1.6445 0.4444 0.6542 1.7458 0.3583 0.8284 1.8271 0.2515 0.9987 1.8867 0.1259 1.1623 1.9235 -0.0162 1.3166 1.9369 -0.1723 1.4584 1.9269 -0.3399 1.5857 1.8935 -0.5161 1.6961 1.8371 -0.6977 1.7879 1.7589 -0.8814 1.8592 1.6602 -1.0645 1.9088 1.5430 -1.2437 1.9355 1.4093 -1.4162 1.9390 1.2615 -1.5789 1.9193 1.1021 -1.7290 1.8766 0.9338 -1.8639 1.8118 0.7596 -1.9813 1.7259 0.5824 -2.0790 1.6211 0.4047 -2.1550 1.4993 0.2294 -2.2076 1.3637 0.0585 -2.2353 1.2189 -0.1069 -2.2354 1.0678 -0.2641 -2.2076 0.9112 -0.4089 -2.1542 0.7503 -0.5374 -2.0773 0.5865 -0.6466 -1.9794 0.4219 -0.7338 -1.8626 0.2587 -0.7969 -1.7296 0.0982 -0.8337 -1.5839 -0.0568 -0.8429 -1.4283 -0.2053 -0.8230 -1.2674 -0.3479 -0.7719 -1.1082 -0.4846 -0.6870 -0.9585 -0.6158 -0.5684 -0.8282 -0.7599 -0.4420 -0.7207 -0.9144 -0.3068 -0.6423 -1.0747 -0.1651 -0.5913 -1.2376 -0.0194 -0.5680 -1.3888 0.1392 -0.5501 -1.5252 0.3067 -0.5092 -1.6455 0.4791 -0.4448 -1.7468 0.6542 -0.3587 -1.8281 0.8282 -0.2518 -1.8879 0.9983 -0.1261 -1.9248 1.1619 0.0161 -1.9384 1.3159 0.1724 -1.9286 1.4576 0.3402 -1.8951 1.5849 0.5163 -1.8390 1.6951 0.6981 -1.7613 1.7863 0.8824 -1.6627 1.8575 1.0655 -1.5456 1.9071 1.2448 -1.4117 1.9339 1.4172 -1.2638 1.9376 1.5798 -1.1042 1.9181 1.7297 -0.9356 1.8757 1.8643 -0.7610 1.8112 1.9813 -0.5836 1.7256 2.0788 -0.4056 1.6210 2.1546 -0.2301 1.4995 2.2070 -0.0592 1.3640 2.2346 0.1061 1.2191 2.2349 0.2633 1.0680 2.2071 0.4082 0.9115 2.1536 0.5366 0.7503 2.0768 0.6459 0.5867 1.9788 0.7332 0.4223 1.8619 0.7963 0.2589 1.7290 0.8334 0.0989 1.5828 0.8429 -0.0558 1.4270 0.8230 -0.2043 1.2662 0.7718 -0.3470 1.1070 0.6869 -0.4837 0.9574 0.5683 -0.6152 0.8273 0.4421 -0.7596 0.7202 0.3069 -0.9144 0.6419 0.1649 -1.0743 0.5909 0.0188 -1.2369 0.5678 -0.1401 -1.3878 0.5503 -0.3077 -1.5242 0.5095 -0.4802 -1.6443 0.4453 -0.6553 -1.7457 0.3594 -0.8295 -1.8269 0.2526 -0.9999 -1.8866 0.1271 -1.1636 -1.9234 -0.0149 -1.3178 -1.9370 -0.1710 -1.4597 -1.9270 -0.3386 -1.5870 -1.8935 -0.5147 -1.6975 -1.8374 -0.6963 -1.7891 -1.7594 -0.8803 -1.8603 -1.6609 -1.0635 -1.9098 -1.5439 -1.2428 -1.9367 -1.4102 -1.4153 -1.9403 -1.2625 -1.5781 -1.9206 -1.1031 -1.7282 -1.8780 -0.9349 -1.8632 -1.8133 -0.7605 -1.9805 -1.7275 -0.5833 -2.0783 -1.6224 -0.4059 -2.1546 -1.5003 -0.2310 -2.2077 -1.3646 -0.0603 -2.2355 -1.2195 0.1048 -2.2361 -1.0681 0.2618 -2.2086 -0.9114 0.4066 -2.1554 -0.7503 0.5350 -2.0788 -0.5867 0.6444 -1.9808 -0.4219 0.7316 -1.8643 -0.2584 0.7945 -1.7315 -0.0984 0.8318 -1.5854 0.0562 0.8415 -1.4294 0.2045 0.8218 -1.2684 0.3470 0.7710 -1.1089 0.4834 0.6864 -0.9589 0.6146 0.5678 -0.8285 0.7588 0.4418 -0.7208 0.9137 0.3069 -0.6423 1.0741 0.1656 -0.5911 1.2378 0.0207 -0.5676 1.3890 -0.1378 -0.5499 1.5256 -0.3052 -0.5089 1.6458 -0.4777 -0.4447 1.7473 -0.6527 -0.3587 1.8286 -0.8268 -0.2519 1.8885 -0.9970 -0.1262 1.9255 -1.1605 0.0160 1.9393 -1.3144 0.1723 1.9293 -1.4565 0.3398 1.8959 -1.5838 0.5159 1.8398 -1.6941 0.6976 1.7617 -1.7860 0.8814 1.6633 -1.8572 1.0647 1.5463 -1.9066 1.2442 1.4128 -1.9333 1.4168 1.2651 -1.9369 1.5795 1.1057 -1.9172 1.7297 0.9375 -1.8746 1.8646 0.7630 -1.8101 1.9818 0.5856 -1.7246 2.0795 0.4075 -1.6202 2.1551 0.2320 -1.4986 2.2077 0.0611 -1.3632 2.2353 -0.1040 -1.2181 2.2360 -0.2611 -1.0668 2.2085 -0.4060 -0.9102 2.1552 -0.5346 -0.7493 2.0784 -0.6442 -0.5859 1.9803 -0.7316 -0.4215 1.8634 -0.7950 -0.2585 1.7302 -0.8322 -0.0985 1.5841))
    ("5_1" 5 0.2430 (0.6705 0.7620 0.1613 0.6456 0.8384 -0.0204 0.6179 0.9541 -0.1796 0.5670 1.0905 -0.3151 0.4907 1.2342 -0.4295 0.3898 1.3777 -0.5234 0.2657 1.5146 -0.5971 0.1212 1.6403 -0.6511 -0.0411 1.7498 -0.6864 -0.2174 1.8402 -0.7039 -0.4045 1.9079 -0.7045 -0.5982 1.9509 -0.6899 -0.7943 1.9679 -0.6610 -0.9887 1.9580 -0.6197 -1.1772 1.9214 -0.5675 -1.3557 1.8588 -0.5057 -1.5205 1.7712 -0.4367 -1.6679 1.6606 -0.3618 -1.7952 1.5293 -0.2834 -1.8996 1.3803 -0.2029 -1.9791 1.2164 -0.1229 -2.0317 1.0411 -0.0449 -2.0564 0.8575 0.0277 -2.0531 0.6692 0.0919 -2.0218 0.4800 0.1451 -1.9641 0.2936 0.1838 -1.8820 0.1136 0.2049 -1.7785 -0.0563 0.2048 -1.6589 -0.2130 0.1789 -1.5318 -0.3533 0.1185 -1.4190 -0.4836 0.0192 -1.3360 -0.6277 -0.0897 -1.2715 -0.7928 -0.1798 -1.1934 -0.9684 -0.2303 -1.0928 -1.1386 -0.2521 -0.9710 -1.2960 -0.2527 -0.8303 -1.4356 -0.2362 -0.6728 -1.5534 -0.2064 -0.5014 -1.6461 -0.1662 -0.3199 -1.7121 -0.1184 -0.1317 -1.7496 -0.0659 0.0594 -1.7581 -0.0111 0.2495 -1.7378 0.0441 0.4348 -1.6889 0.0975 0.6116 -1.6121 0.1468 0.7763 -1.5089 0.1894 0.9257 -1.3816 0.2222 1.0566 -1.2332 0.2422 1.1673 -1.0679 0.2456 1.2567 -0.8910 0.2284 1.3226 -0.7092 0.1827 1.3749 -0.5373 0.0976 1.4456 -0.3852 -0.0091 1.5472 -0.2459 -0.1083 1.6641 -0.0978 -0.1705 1.7730 0.0665 -0.1969 1.8646 0.2431 -0.1973 1.9344 0.4282 -0.1764 1.9792 0.6183 -0.1383 1.9974 0.8093 -0.0858 1.9879 0.9977 -0.0224 1.9505 1.1795 0.0493 1.8860 1.3513 0.1261 1.7955 1.5097 0.2055 1.6808 1.6519 0.2845 1.5447 1.7744 0.3623 1.3898 1.8749 0.4362 1.2193 1.9516 0.5045 1.0368 2.0024 0.5654 0.8462 2.0263 0.6172 0.6516 2.0231 0.6583 0.4571 1.9929 0.6871 0.2668 1.9367 0.7022 0.0849 1.8561 0.7019 -0.0850 1.7540 0.6849 -0.2392 1.6331 0.6505 -0.3747 1.4973 0.5977 -0.4888 1.3514 0.5251 -0.5799 1.2005 0.4327 -0.6459 1.0507 0.3197 -0.6870 0.9100 0.1853 -0.7064 0.7912 0.0272 -0.7256 0.7118 -0.1539 -0.7624 0.6564 -0.3416 -0.8327 0.6120 -0.5221 -0.9371 0.5652 -0.6847 -1.0665 0.5095 -0.8252 -1.2131 0.4425 -0.9418 -1.3707 0.3620 -1.0326 -1.5345 0.2690 -1.0969 -1.6992 0.1638 -1.1339 -1.8602 0.0472 -1.1435 -2.0133 -0.0786 -1.1261 -2.1553 -0.2110 -1.0826 -2.2819 -0.3485 -1.0143 -2.3898 -0.4887 -0.9233 -2.4773 -0.6281 -0.8114 -2.5417 -0.7646 -0.6818 -2.5810 -0.8959 -0.5376 -2.5951 -1.0189 -0.3819 -2.5832 -1.1307 -0.2177 -2.5452 -1.2298 -0.0494 -2.4821 -1.3131 0.1199 -2.3949 -1.3803 0.2856 -2.2854 -1.4292 0.4444 -2.1560 -1.4600 0.5923 -2.0091 -1.4713 0.7261 -1.8483 -1.4634 0.8430 -1.6767 -1.4368 0.9401 -1.4981 -1.3919 1.0153 -1.3158 -1.3307 1.0666 -1.1338 -1.2547 1.0925 -0.9557 -1.1660 1.0920 -0.7852 -1.0670 1.0650 -0.6253 -0.9615 1.0113 -0.4793 -0.8524 0.9315 -0.3502 -0.7434 0.8264 -0.2391 -0.6398 0.6981 -0.1484 -0.5464 0.5476 -0.0774 -0.4710 0.3778 -0.0255 -0.4225 0.1921 0.0154 -0.4088 -0.0021 0.0581 -0.4178 -0.1962 0.1144 -0.4603 -0.3821 0.1915 -0.5278 -0.5526 0.2901 -0.6117 -0.7036 0.4089 -0.7051 -0.8329 0.5469 -0.8022 -0.9384 0.7010 -0.8991 -1.0188 0.8684 -0.9919 -1.0729 1.0461 -1.0772 -1.1001 1.2304 -1.1522 -1.1003 1.4173 -1.2153 -1.0742 1.6033 -1.2634 -1.0226 1.7845 -1.2954 -0.9468 1.9569 -1.3111 -0.8487 2.1171 -1.3087 -0.7308 2.2616 -1.2884 -0.5955 2.3877 -1.2505 -0.4463 2.4926 -1.1947 -0.2867 2.5737 -1.1235 -0.1196 2.6294 -1.0374 0.0509 2.6591 -0.9378 0.2206 2.6619 -0.8271 0.3858 2.6384 -0.7068 0.5426 2.5884 -0.5804 0.6879 2.5140 -0.4495 0.8180 2.4165 -0.3172 0.9301 2.2978 -0.1864 1.0217 2.1616 -0.0585 1.0902 2.0107 0.0636 1.1339 1.8487 0.1778 1.1512 1.6797 0.2824 1.1415 1.5083 0.3763 1.1045 1.3387 0.4580 1.0401 1.1761 0.5273 0.9488 1.0253 0.5848 0.8325 0.8927 0.6313 0.6917 0.7847 0.6711 0.5295 0.7106 0.7100 0.3493))
    ("5_2" 5 0.2396 (0.1936 2.1950 -0.9776 0.0361 2.1747 -0.8471 -0.1095 2.1257 -0.7104 -0.2381 2.0513 -0.5684 -0.3455 1.9533 -0.4231 -0.4281 1.8348 -0.2768 -0.4828 1.6997 -0.1318 -0.5066 1.5529 0.0100 -0.4946 1.4021 0.1491 -0.4436 1.2563 0.2846 -0.3525 1.1290 0.4175 -0.2477 1.0262 0.5611 -0.1381 0.9564 0.7204 -0.0220 0.9178 0.8856 0.1104 0.8977 1.0414 0.2532 0.8528 1.1823 0.3955 0.7786 1.3108 0.5337 0.6768 1.4240 0.6646 0.5501 1.5192 0.7857 0.4016 1.5937 0.8928 0.2343 1.6468 0.9844 0.0526 1.6761 1.0598 -0.1386 1.6797 1.1177 -0.3345 1.6573 1.1565 -0.5307 1.6095 1.1741 -0.7227 1.5383 1.1705 -0.9059 1.4449 1.1460 -1.0757 1.3317 1.1003 -1.2284 1.2019 1.0344 -1.3603 1.0587 0.9486 -1.4693 0.9069 0.8438 -1.5528 0.7510 0.7214 -1.6098 0.5960 0.5832 -1.6390 0.4467 0.4310 -1.6404 0.3085 0.2662 -1.6158 0.1881 0.0893 -1.5689 0.0948 -0.1020 -1.5131 0.0458 -0.3034 -1.4850 0.0157 -0.5020 -1.4853 -0.0354 -0.6839 -1.4823 -0.1308 -0.8473 -1.4610 -0.2536 -0.9910 -1.4182 -0.3942 -1.1130 -1.3537 -0.5466 -1.2113 -1.2679 -0.7054 -1.2855 -1.1612 -0.8647 -1.3350 -1.0351 -1.0194 -1.3590 -0.8920 -1.1650 -1.3578 -0.7347 -1.2974 -1.3316 -0.5669 -1.4132 -1.2819 -0.3919 -1.5088 -1.2094 -0.2141 -1.5824 -1.1164 -0.0375 -1.6316 -1.0050 0.1336 -1.6555 -0.8773 0.2947 -1.6541 -0.7361 0.4418 -1.6275 -0.5860 0.5722 -1.5754 -0.4296 0.6822 -1.4999 -0.2693 0.7681 -1.4041 -0.1087 0.8278 -1.2904 0.0480 0.8600 -1.1613 0.1965 0.8645 -1.0193 0.3203 0.8741 -0.8555 0.4427 0.9144 -0.6953 0.5631 0.9883 -0.5462 0.6856 1.0890 -0.4154 0.7776 1.2188 -0.2855 0.8324 1.3654 -0.1523 0.8505 1.5183 -0.0163 0.8347 1.6685 0.1232 0.7876 1.8095 0.2652 0.7113 1.9365 0.4077 0.6087 2.0455 0.5486 0.4828 2.1336 0.6853 0.3382 2.1980 0.8164 0.1795 2.2331 0.9422 0.0116 2.2373 1.0608 -0.1610 2.2109 1.1692 -0.3343 2.1554 1.2649 -0.5068 2.0743 1.3420 -0.6752 1.9703 1.3974 -0.8357 1.8459 1.4298 -0.9846 1.7044 1.4381 -1.1180 1.5488 1.4225 -1.2333 1.3833 1.3829 -1.3273 1.2114 1.3205 -1.3981 1.0376 1.2367 -1.4438 0.8658 1.1335 -1.4632 0.7000 1.0134 -1.4558 0.5441 0.8796 -1.4215 0.4016 0.7355 -1.3613 0.2759 0.5843 -1.2764 0.1702 0.4298 -1.1692 0.0868 0.2755 -1.0420 0.0275 0.1252 -0.9073 -0.0219 -0.0223 -0.7726 -0.0714 -0.1698 -0.6375 -0.1209 -0.3169 -0.4921 -0.1753 -0.4518 -0.3478 -0.2644 -0.5674 -0.2238 -0.3625 -0.6985 -0.1331 -0.4801 -0.8404 -0.0694 -0.6237 -0.9730 -0.0269 -0.7893 -1.0870 -0.0027 -0.9719 -1.1782 0.0057 -1.1667 -1.2433 0.0022 -1.3691 -1.2791 -0.0115 -1.5742 -1.2846 -0.0347 -1.7769 -1.2595 -0.0655 -1.9725 -1.2044 -0.1022 -2.1565 -1.1204 -0.1430 -2.3244 -1.0090 -0.1863 -2.4724 -0.8731 -0.2311 -2.5971 -0.7159 -0.2745 -2.6957 -0.5408 -0.3159 -2.7657 -0.3520 -0.3551 -2.8053 -0.1541 -0.3889 -2.8140 0.0485 -0.4197 -2.7909 0.2504 -0.4451 -2.7366 0.4471 -0.4641 -2.6530 0.6340 -0.4764 -2.5418 0.8064 -0.4820 -2.4057 0.9604 -0.4793 -2.2482 1.0924 -0.4691 -2.0728 1.1992 -0.4496 -1.8843 1.2790 -0.4223 -1.6869 1.3292 -0.3859 -1.4855 1.3490 -0.3401 -1.2854 1.3381 -0.2845 -1.0917 1.2973 -0.2195 -0.9094 1.2281 -0.1444 -0.7437 1.1323 -0.0581 -0.6001 1.0133 0.0429 -0.4833 0.8777 0.1619 -0.4002 0.7323 0.3080 -0.3436 0.5993 0.4707 -0.2997 0.4819 0.6234 -0.2714 0.3471 0.7625 -0.2434 0.1982 0.8994 -0.2155 0.0471 1.0361 -0.1874 -0.1041 1.1728 -0.1591 -0.2554 1.2995 -0.1125 -0.4104 1.4092 -0.0393 -0.5681 1.4994 0.0590 -0.7245 1.5681 0.1800 -0.8758 1.6134 0.3208 -1.0186 1.6344 0.4781 -1.1493 1.6309 0.6484 -1.2644 1.6028 0.8274 -1.3616 1.5505 1.0107 -1.4386 1.4757 1.1942 -1.4932 1.3804 1.3737 -1.5240 1.2667 1.5449 -1.5303 1.1372 1.7035 -1.5120 0.9951 1.8459 -1.4696 0.8434 1.9683 -1.4043 0.6855 2.0678 -1.3181 0.5229 2.1405 -1.2154 0.3574 2.1834 -1.1013))
    ("6_1" 6 0.2263 (1.2107 1.4197 1.5249 1.2894 1.2116 1.5162 1.3506 1.0022 1.4724 1.3921 0.7978 1.3947 1.4123 0.6047 1.2858 1.4114 0.4292 1.1489 1.3887 0.2767 0.9884 1.3448 0.1517 0.8095 1.2813 0.0584 0.6176 1.2036 -0.0072 0.4194 1.1246 -0.0700 0.2206 1.0458 -0.1328 0.0218 0.9541 -0.1948 -0.1714 0.8391 -0.2542 -0.3528 0.7139 -0.3262 -0.5223 0.6318 -0.4065 -0.7127 0.5800 -0.5226 -0.8951 0.5374 -0.6790 -1.0475 0.4934 -0.8633 -1.1640 0.4410 -1.0649 -1.2424 0.3782 -1.2746 -1.2825 0.3024 -1.4839 -1.2844 0.2147 -1.6853 -1.2488 0.1160 -1.8719 -1.1780 0.0083 -2.0372 -1.0750 -0.1067 -2.1756 -0.9440 -0.2261 -2.2827 -0.7897 -0.3462 -2.3550 -0.6168 -0.4625 -2.3908 -0.4304 -0.5726 -2.3886 -0.2370 -0.6726 -2.3482 -0.0422 -0.7606 -2.2707 0.1469 -0.8347 -2.1582 0.3241 -0.8950 -2.0133 0.4820 -0.9411 -1.8406 0.6145 -0.9752 -1.6451 0.7153 -1.0012 -1.4333 0.7784 -1.0252 -1.2129 0.7973 -1.0660 -0.9969 0.7654 -1.1492 -0.7956 0.7204 -1.2530 -0.5994 0.7130 -1.3236 -0.3918 0.7504 -1.3519 -0.1778 0.8045 -1.3362 0.0369 0.8607 -1.2793 0.2460 0.9114 -1.1844 0.4435 0.9506 -1.0568 0.6244 0.9737 -0.9008 0.7830 0.9810 -0.7215 0.9145 0.9709 -0.5257 1.0160 0.9412 -0.3189 1.0843 0.8949 -0.1077 1.1173 0.8330 0.1013 1.1142 0.7565 0.2975 1.0882 0.6551 0.4871 1.0936 0.5388 0.6711 1.1413 0.4232 0.8483 1.2277 0.3201 0.9910 1.3458 0.1970 1.0939 1.4791 0.0516 1.1568 1.6148 -0.1132 1.1825 1.7421 -0.2940 1.1730 1.8536 -0.4863 1.1300 1.9450 -0.6847 1.0575 2.0113 -0.8844 0.9601 2.0466 -1.0814 0.8439 2.0459 -1.2712 0.7131 2.0107 -1.4479 0.5694 1.9446 -1.6045 0.4150 1.8511 -1.7347 0.2540 1.7338 -1.8342 0.0914 1.5967 -1.8996 -0.0684 1.4445 -1.9288 -0.2201 1.2818 -1.9210 -0.3588 1.1136 -1.8763 -0.4805 0.9454 -1.7961 -0.5809 0.7820 -1.6831 -0.6568 0.6285 -1.5409 -0.7055 0.4894 -1.3741 -0.7259 0.3695 -1.1877 -0.7167 0.2719 -0.9879 -0.6781 0.1995 -0.7809 -0.6113 0.1546 -0.5734 -0.5231 0.1326 -0.3700 -0.4330 0.1117 -0.1672 -0.3430 0.0755 0.0333 -0.2505 0.0131 0.2260 -0.1542 -0.0678 0.4100 -0.0886 -0.1213 0.6150 -0.0727 -0.1541 0.8345 -0.0996 -0.1875 1.0529 -0.1665 -0.2272 1.2614 -0.2694 -0.2732 1.4533 -0.4041 -0.3285 1.6217 -0.5645 -0.3940 1.7613 -0.7455 -0.4678 1.8680 -0.9403 -0.5490 1.9384 -1.1423 -0.6369 1.9705 -1.3445 -0.7296 1.9632 -1.5407 -0.8243 1.9174 -1.7239 -0.9195 1.8343 -1.8885 -1.0124 1.7167 -2.0289 -1.1009 1.5684 -2.1405 -1.1818 1.3937 -2.2207 -1.2518 1.1981 -2.2656 -1.3108 0.9883 -2.2745 -1.3556 0.7704 -2.2464 -1.3868 0.5519 -2.1823 -1.4030 0.3393 -2.0845 -1.4033 0.1394 -1.9545 -1.3921 -0.0410 -1.7969 -1.3677 -0.1962 -1.6160 -1.3325 -0.3209 -1.4169 -1.2905 -0.4113 -1.2055 -1.2448 -0.4637 -0.9879 -1.1997 -0.4756 -0.7706 -1.1614 -0.4468 -0.5605 -1.1382 -0.3774 -0.3650 -1.1446 -0.2718 -0.1827 -1.1952 -0.1543 0.0011 -1.2804 -0.0635 0.2001 -1.3720 -0.0251 0.4091 -1.4481 -0.0291 0.6225 -1.4979 -0.0680 0.8337 -1.5175 -0.1353 1.0368 -1.5052 -0.2257 1.2259 -1.4591 -0.3335 1.3962 -1.3813 -0.4539 1.5432 -1.2731 -0.5812 1.6627 -1.1363 -0.7100 1.7519 -0.9745 -0.8341 1.8078 -0.7926 -0.9496 1.8295 -0.5958 -1.0511 1.8166 -0.3903 -1.1357 1.7687 -0.1832 -1.2019 1.6881 0.0195 -1.2462 1.5766 0.2108 -1.2685 1.4398 0.3863 -1.2651 1.2789 0.5383 -1.2414 1.0997 0.6627 -1.1972 0.9080 0.7560 -1.1331 0.7092 0.8146 -1.0520 0.5236 0.8741 -0.9445 0.3516 0.9694 -0.8402 0.1976 1.1013 -0.7487 0.0641 1.2618 -0.6724 -0.0239 1.4443 -0.5807 -0.0686 1.6312 -0.4686 -0.0749 1.8105 -0.3370 -0.0493 1.9726 -0.1866 0.0052 2.1113 -0.0213 0.0845 2.2221 0.1548 0.1833 2.3003 0.3382 0.2948 2.3401 0.5266 0.4133 2.3396 0.7151 0.5323 2.2994 0.8987 0.6531 2.2222 1.0690 0.7750 2.1115 1.2188 0.8955 1.9711 1.3425 1.0102 1.8053 1.4369 1.1166 1.6196 1.4981))
    ("6_2" 6 0.2272 (1.5242 0.6768 1.8994 1.6878 0.5290 1.8566 1.8309 0.3738 1.7801 1.9464 0.2139 1.6728 2.0307 0.0549 1.5384 2.0837 -0.0958 1.3805 2.1052 -0.2319 1.2032 2.0951 -0.3484 1.0115 2.0541 -0.4423 0.8115 1.9828 -0.5102 0.6097 1.8834 -0.5504 0.4123 1.7589 -0.5614 0.2257 1.6131 -0.5431 0.0559 1.4505 -0.4963 -0.0918 1.2762 -0.4225 -0.2126 1.0995 -0.3499 -0.3308 0.9317 -0.3048 -0.4732 0.7796 -0.2963 -0.6380 0.6646 -0.2813 -0.8301 0.5827 -0.2527 -1.0373 0.5157 -0.2070 -1.2469 0.4147 -0.1563 -1.4409 0.2799 -0.1062 -1.6135 0.1157 -0.0586 -1.7591 -0.0727 -0.0147 -1.8733 -0.2793 0.0241 -1.9521 -0.4977 0.0566 -1.9934 -0.7209 0.0817 -1.9957 -0.9417 0.0989 -1.9588 -1.1533 0.1081 -1.8839 -1.3487 0.1120 -1.7733 -1.5208 0.1130 -1.6290 -1.6650 0.1075 -1.4569 -1.7772 0.0925 -1.2630 -1.8542 0.0663 -1.0536 -1.8936 0.0281 -0.8358 -1.8945 -0.0232 -0.6172 -1.8572 -0.0886 -0.4056 -1.7839 -0.1698 -0.2096 -1.6797 -0.2701 -0.0378 -1.5534 -0.3975 0.0968 -1.4382 -0.5629 0.1952 -1.3616 -0.7426 0.3058 -1.2916 -0.8895 0.4600 -1.2026 -0.9969 0.6360 -1.0943 -1.0694 0.8190 -0.9630 -1.1079 0.9970 -0.8059 -1.1155 1.1572 -0.6277 -1.0963 1.2924 -0.4356 -1.0517 1.4000 -0.2381 -0.9798 1.4791 -0.0409 -0.8834 1.5267 0.1500 -0.7659 1.5408 0.3302 -0.6335 1.5196 0.4943 -0.4909 1.4633 0.6376 -0.3428 1.3739 0.7554 -0.1934 1.2546 0.8432 -0.0459 1.1098 0.9116 0.1035 0.9564 1.0051 0.2600 0.8253 1.1324 0.4167 0.7278 1.2615 0.5892 0.6671 1.3427 0.7937 0.6229 1.3818 1.0085 0.5703 1.3807 1.2239 0.5070 1.3415 1.4319 0.4319 1.2677 1.6265 0.3473 1.1614 1.8017 0.2554 1.0258 1.9483 0.1528 0.8669 2.0608 0.0408 0.6906 2.1351 -0.0768 0.5056 2.1702 -0.1992 0.3192 2.1649 -0.3243 0.1373 2.1196 -0.4479 -0.0372 2.0378 -0.5634 -0.1998 1.9214 -0.6656 -0.3458 1.7734 -0.7507 -0.4705 1.5984 -0.8158 -0.5701 1.4017 -0.8587 -0.6414 1.1896 -0.8781 -0.6819 0.9687 -0.8737 -0.6900 0.7460 -0.8458 -0.6660 0.5283 -0.7958 -0.6368 0.3104 -0.7499 -0.6294 0.0863 -0.7357 -0.6449 -0.1368 -0.7550 -0.6760 -0.3522 -0.8102 -0.7563 -0.5510 -0.8758 -0.8805 -0.7304 -0.9288 -1.0355 -0.8904 -0.9567 -1.2116 -1.0298 -0.9560 -1.4009 -1.1462 -0.9238 -1.5958 -1.2377 -0.8599 -1.7887 -1.3031 -0.7653 -1.9729 -1.3415 -0.6425 -2.1416 -1.3528 -0.4948 -2.2892 -1.3373 -0.3263 -2.4106 -1.2962 -0.1418 -2.5014 -1.2314 0.0531 -2.5585 -1.1454 0.2526 -2.5801 -1.0409 0.4502 -2.5656 -0.9213 0.6397 -2.5152 -0.7905 0.8152 -2.4308 -0.6528 0.9713 -2.3148 -0.5126 1.1029 -2.1709 -0.3745 1.2062 -2.0033 -0.2434 1.2780 -1.8170 -0.1239 1.3163 -1.6177 -0.0206 1.3207 -1.4108 0.0620 1.2915 -1.2024 0.1193 1.2306 -0.9982 0.1475 1.1414 -0.8039 0.1438 1.0289 -0.6255 0.1065 0.8978 -0.4680 0.0344 0.7549 -0.3355 -0.0697 0.6063 -0.2295 -0.2071 0.4642 -0.1297 -0.3848 0.3703 -0.0566 -0.5819 0.2910 -0.0030 -0.7913 0.2294 0.0706 -0.9890 0.1523 0.1689 -1.1648 0.0529 0.2887 -1.3131 -0.0658 0.4260 -1.4291 -0.2004 0.5761 -1.5095 -0.3470 0.7341 -1.5516 -0.5009 0.8949 -1.5541 -0.6577 1.0538 -1.5167 -0.8119 1.2066 -1.4405 -0.9578 1.3498 -1.3279 -1.0892 1.4808 -1.1827 -1.1995 1.5947 -1.0095 -1.2860 1.6861 -0.8141 -1.3484 1.7513 -0.6025 -1.3859 1.7876 -0.3811 -1.3979 1.7925 -0.1570 -1.3854 1.7640 0.0631 -1.3508 1.7007 0.2719 -1.2975 1.6050 0.4626 -1.2274 1.4823 0.6292 -1.1402 1.3378 0.7665 -1.0366 1.1767 0.8701 -0.9195 1.0039 0.9368 -0.7924 0.8249 0.9651 -0.6598 0.6459 0.9535 -0.5246 0.5008 0.9141 -0.3580 0.3688 0.9053 -0.1767 0.2427 0.9457 0.0043 0.1600 1.0226 0.1981 0.1208 1.1027 0.4042 0.1214 1.1686 0.6188 0.1614 1.2214 0.8334 0.2365 1.2541 1.0425 0.3426 1.2634 1.2403 0.4752 1.2478 1.4209 0.6292 1.2066 1.5790 0.7994 1.1405 1.7098 0.9798 1.0514 1.8096 1.1644 0.9418 1.8755 1.3477 0.8156 1.9058))
    ("6_3" 6 0.2471 (1.5360 -0.8226 2.1192 1.3155 -0.9354 2.1254 1.0876 -1.0271 2.0930 0.8599 -1.0952 2.0228 0.6403 -1.1381 1.9164 0.4361 -1.1554 1.7772 0.2547 -1.1475 1.6087 0.1024 -1.1152 1.4160 -0.0142 -1.0626 1.2038 -0.0901 -0.9943 0.9781 -0.1218 -0.9141 0.7458 -0.1059 -0.8286 0.5139 -0.0457 -0.7386 0.2911 0.0573 -0.6867 0.0722 0.1942 -0.6688 -0.1336 0.3551 -0.6798 -0.3218 0.5284 -0.7135 -0.4961 0.7042 -0.7433 -0.6685 0.8880 -0.7361 -0.8344 1.0752 -0.6859 -0.9887 1.2597 -0.5942 -1.1264 1.4360 -0.4644 -1.2423 1.5983 -0.3005 -1.3328 1.7414 -0.1080 -1.3948 1.8600 0.1072 -1.4271 1.9500 0.3380 -1.4287 2.0107 0.5762 -1.3975 2.0398 0.8141 -1.3348 2.0362 1.0453 -1.2456 2.0002 1.2637 -1.1343 1.9297 1.4617 -1.0031 1.8254 1.6285 -0.8526 1.6924 1.7569 -0.6877 1.5403 1.8464 -0.5138 1.3738 1.8971 -0.3374 1.1981 1.9060 -0.1630 1.0170 1.8716 0.0026 0.8352 1.7954 0.1527 0.6586 1.6796 0.2823 0.4922 1.5286 0.3865 0.3428 1.3465 0.4635 0.2151 1.1394 0.5101 0.0884 0.9279 0.5366 -0.0623 0.7386 0.5895 -0.2447 0.5928 0.6709 -0.4535 0.4899 0.7556 -0.6752 0.3893 0.8024 -0.8820 0.2572 0.8372 -1.0770 0.1067 0.8668 -1.2717 -0.0442 0.8961 -1.4666 -0.1949 0.9257 -1.6609 -0.3473 0.9485 -1.8493 -0.5074 0.9323 -2.0256 -0.6711 0.8732 -2.1845 -0.8326 0.7729 -2.3201 -0.9875 0.6351 -2.4284 -1.1302 0.4639 -2.5059 -1.2562 0.2652 -2.5511 -1.3600 0.0448 -2.5630 -1.4379 -0.1901 -2.5411 -1.4872 -0.4319 -2.4860 -1.5070 -0.6726 -2.3985 -1.4973 -0.9043 -2.2788 -1.4619 -1.1183 -2.1294 -1.4036 -1.3071 -1.9534 -1.3262 -1.4633 -1.7579 -1.2309 -1.5820 -1.5527 -1.1174 -1.6619 -1.3461 -0.9862 -1.7010 -1.1458 -0.8404 -1.6983 -0.9597 -0.6829 -1.6546 -0.7955 -0.5171 -1.5715 -0.6621 -0.3444 -1.4542 -0.5673 -0.1681 -1.3082 -0.5193 0.0088 -1.1418 -0.5182 0.1810 -0.9636 -0.5696 0.3566 -0.7973 -0.6510 0.5577 -0.6779 -0.7612 0.7634 -0.5944 -0.8791 0.9569 -0.4942 -0.9724 1.1413 -0.3576 -1.0367 1.3119 -0.1898 -1.0702 1.4632 0.0036 -1.0748 1.5895 0.2167 -1.0534 1.6847 0.4444 -1.0080 1.7437 0.6808 -0.9374 1.7646 0.9173 -0.8390 1.7493 1.1441 -0.7138 1.6992 1.3519 -0.5668 1.6173 1.5337 -0.4015 1.5086 1.6829 -0.2212 1.3809 1.7950 -0.0341 1.2364 1.8695 0.1513 1.0756 1.9031 0.3295 0.9036 1.8948 0.4946 0.7260 1.8441 0.6410 0.5482 1.7529 0.7639 0.3759 1.6240 0.8592 0.2146 1.4618 0.9238 0.0679 1.2729 0.9894 -0.0904 1.0938 1.0768 -0.2697 0.9470 1.1827 -0.4669 0.8414 1.2430 -0.6947 0.7655 1.2569 -0.9320 0.6954 1.2259 -1.1672 0.6241 1.1512 -1.3892 0.5436 1.0374 -1.5879 0.4490 0.8914 -1.7561 0.3404 0.7177 -1.8879 0.2228 0.5218 -1.9808 0.1030 0.3087 -2.0344 -0.0114 0.0836 -2.0467 -0.1142 -0.1466 -2.0174 -0.2011 -0.3734 -1.9476 -0.2724 -0.5897 -1.8388 -0.3249 -0.7889 -1.6948 -0.3559 -0.9640 -1.5198 -0.3655 -1.1095 -1.3196 -0.3531 -1.2180 -1.0987 -0.3265 -1.3176 -0.8718 -0.3318 -1.4438 -0.6623 -0.3704 -1.6026 -0.4828 -0.4331 -1.7419 -0.3187 -0.5548 -1.8392 -0.1612 -0.7192 -1.8900 -0.0039 -0.9037 -1.8953 0.1534 -1.0951 -1.8582 0.3079 -1.2853 -1.7785 0.4592 -1.4645 -1.6579 0.6076 -1.6219 -1.5015 0.7507 -1.7502 -1.3150 0.8836 -1.8447 -1.1049 1.0013 -1.9029 -0.8784 1.0998 -1.9222 -0.6421 1.1723 -1.9056 -0.4035 1.2177 -1.8565 -0.1700 1.2348 -1.7754 0.0516 1.2205 -1.6655 0.2539 1.1750 -1.5300 0.4303 1.1014 -1.3723 0.5747 1.0012 -1.1976 0.6827 0.8780 -1.0118 0.7658 0.7515 -0.8154 0.8790 0.6478 -0.6209 1.0283 0.5716 -0.4386 1.2104 0.5350 -0.2748 1.4125 0.5330 -0.1314 1.6213 0.5616 -0.0008 1.8133 0.5764 0.1551 1.9822 0.5620 0.3358 2.1224 0.5191 0.5355 2.2295 0.4488 0.7476 2.3000 0.3532 0.9650 2.3313 0.2364 1.1813 2.3228 0.1012 1.3887 2.2754 -0.0488 1.5802 2.1905 -0.2087 1.7493 2.0708 -0.3732 1.8908 1.9193 -0.5355 2.0007 1.7399 -0.6883 2.0769))
    ("7_1" 7 0.2099 (2.4393 1.1328 -0.0934 2.3401 1.2133 -0.2767 2.2055 1.2769 -0.4432 2.0402 1.3211 -0.5868 1.8500 1.3468 -0.7011 1.6417 1.3534 -0.7816 1.4228 1.3415 -0.8244 1.2011 1.3141 -0.8266 0.9845 1.2762 -0.7872 0.7817 1.2316 -0.7050 0.5998 1.1895 -0.5826 0.4473 1.1617 -0.4219 0.3279 1.1654 -0.2332 0.2195 1.2111 -0.0438 0.0919 1.3037 0.1141 -0.0690 1.4039 0.2319 -0.2600 1.4874 0.3117 -0.4720 1.5404 0.3576 -0.6940 1.5579 0.3753 -0.9162 1.5364 0.3697 -1.1298 1.4758 0.3450 -1.3266 1.3777 0.3056 -1.4998 1.2457 0.2558 -1.6435 1.0843 0.1991 -1.7526 0.8985 0.1401 -1.8231 0.6940 0.0843 -1.8519 0.4775 0.0379 -1.8385 0.2564 0.0093 -1.7851 0.0397 0.0099 -1.7032 -0.1613 0.0603 -1.6404 -0.3522 0.1574 -1.6260 -0.5539 0.2519 -1.6231 -0.7725 0.2958 -1.5961 -0.9941 0.2900 -1.5354 -1.2051 0.2497 -1.4400 -1.3966 0.1855 -1.3125 -1.5615 0.1053 -1.1567 -1.6944 0.0160 -0.9776 -1.7913 -0.0758 -0.7818 -1.8504 -0.1658 -0.5755 -1.8697 -0.2492 -0.3650 -1.8480 -0.3210 -0.1575 -1.7860 -0.3754 0.0403 -1.6867 -0.4057 0.2221 -1.5571 -0.4052 0.3817 -1.4066 -0.3638 0.5200 -1.2600 -0.2685 0.6662 -1.1510 -0.1399 0.8438 -1.0714 -0.0307 1.0330 -0.9662 0.0232 1.2084 -0.8293 0.0423 1.3552 -0.6610 0.0389 1.4670 -0.4683 0.0224 1.5387 -0.2578 0.0019 1.5676 -0.0368 -0.0138 1.5556 0.1862 -0.0143 1.5029 0.4016 0.0110 1.4208 0.5945 0.0860 1.3638 0.7789 0.1980 1.3515 0.9785 0.2969 1.3430 1.1973 0.3396 1.3143 1.4187 0.3355 1.2591 1.6312 0.2943 1.1757 1.8259 0.2235 1.0649 1.9957 0.1296 0.9288 2.1343 0.0193 0.7712 2.2374 -0.1009 0.5973 2.3016 -0.2256 0.4128 2.3249 -0.3493 0.2241 2.3058 -0.4674 0.0377 2.2453 -0.5746 -0.1400 2.1452 -0.6659 -0.3025 2.0096 -0.7371 -0.4454 1.8443 -0.7835 -0.5644 1.6561 -0.8019 -0.6554 1.4524 -0.7905 -0.7184 1.2426 -0.7469 -0.7526 1.0355 -0.6705 -0.7589 0.8408 -0.5612 -0.7428 0.6697 -0.4186 -0.7132 0.5349 -0.2432 -0.6889 0.4505 -0.0383 -0.6906 0.4082 0.1813 -0.7282 0.3815 0.3996 -0.8158 0.3681 0.6045 -0.9451 0.3572 0.7863 -1.1088 0.3409 0.9374 -1.2976 0.3149 1.0539 -1.5031 0.2754 1.1319 -1.7166 0.2215 1.1698 -1.9296 0.1544 1.1672 -2.1334 0.0733 1.1247 -2.3202 -0.0194 1.0446 -2.4837 -0.1194 0.9298 -2.6166 -0.2262 0.7855 -2.7147 -0.3347 0.6166 -2.7739 -0.4411 0.4294 -2.7918 -0.5426 0.2312 -2.7675 -0.6365 0.0299 -2.7020 -0.7191 -0.1671 -2.5973 -0.7898 -0.3513 -2.4573 -0.8455 -0.5163 -2.2873 -0.8842 -0.6558 -2.0933 -0.9066 -0.7644 -1.8823 -0.9115 -0.8374 -1.6618 -0.9004 -0.8714 -1.4398 -0.8762 -0.8648 -1.2246 -0.8407 -0.8167 -1.0241 -0.7982 -0.7277 -0.8455 -0.7551 -0.6007 -0.6964 -0.7191 -0.4385 -0.5825 -0.7039 -0.2471 -0.5066 -0.7236 -0.0381 -0.4498 -0.7799 0.1705 -0.3884 -0.8837 0.3583 -0.3147 -1.0258 0.5139 -0.2222 -1.1909 0.6325 -0.1108 -1.3673 0.7125 0.0194 -1.5443 0.7527 0.1659 -1.7129 0.7533 0.3231 -1.8670 0.7151 0.4874 -1.9988 0.6408 0.6541 -2.1023 0.5341 0.8168 -2.1742 0.3989 0.9709 -2.2107 0.2413 1.1110 -2.2103 0.0673 1.2319 -2.1726 -0.1167 1.3312 -2.0977 -0.3023 1.4040 -1.9894 -0.4836 1.4498 -1.8499 -0.6520 1.4651 -1.6860 -0.8029 1.4514 -1.5025 -0.9297 1.4078 -1.3067 -1.0281 1.3382 -1.1048 -1.0936 1.2448 -0.9041 -1.1234 1.1323 -0.7113 -1.1152 1.0069 -0.5324 -1.0685 0.8747 -0.3734 -0.9839 0.7431 -0.2395 -0.8630 0.6213 -0.1334 -0.7087 0.5181 -0.0576 -0.5257 0.4430 -0.0122 -0.3203 0.4046 0.0083 -0.1015 0.4074 0.0142 0.1218 0.4472 0.0051 0.3413 0.5335 -0.0059 0.5470 0.6601 -0.0133 0.7309 0.8205 -0.0098 0.8863 1.0068 0.0063 1.0085 1.2107 0.0387 1.0938 1.4232 0.0892 1.1407 1.6357 0.1577 1.1487 1.8403 0.2420 1.1179 2.0285 0.3416 1.0505 2.1937 0.4525 0.9490 2.3299 0.5711 0.8175 2.4317 0.6931 0.6604 2.4956 0.8146 0.4842 2.5185 0.9308 0.2948 2.4996 1.0374 0.0994))
    ("7_2" 7 0.2184 (0.2289 2.1339 1.5863 0.1213 2.2818 1.4281 0.0220 2.3942 1.2384 -0.0657 2.4662 1.0249 -0.1411 2.4948 0.7970 -0.2061 2.4762 0.5648 -0.2581 2.4092 0.3384 -0.2897 2.2999 0.1251 -0.2945 2.1563 -0.0694 -0.2680 1.9853 -0.2383 -0.2077 1.7954 -0.3750 -0.1066 1.6013 -0.4777 0.0383 1.4194 -0.5427 0.2237 1.2718 -0.5906 0.4331 1.1673 -0.6513 0.6593 1.1075 -0.7126 0.8896 1.0482 -0.7565 1.1060 0.9451 -0.7875 1.2997 0.8014 -0.8053 1.4633 0.6234 -0.8090 1.5909 0.4182 -0.7991 1.6785 0.1944 -0.7724 1.7211 -0.0399 -0.7309 1.7163 -0.2756 -0.6772 1.6633 -0.5035 -0.6162 1.5620 -0.7146 -0.5562 1.4177 -0.9024 -0.5076 1.2366 -1.0607 -0.4850 1.0333 -1.1874 -0.5141 0.8513 -1.3250 -0.5932 0.7021 -1.5032 -0.6583 0.5497 -1.6907 -0.6602 0.3819 -1.8580 -0.6128 0.2013 -1.9942 -0.5273 0.0116 -2.0914 -0.4132 -0.1816 -2.1446 -0.2778 -0.3727 -2.1510 -0.1299 -0.5561 -2.1105 0.0224 -0.7245 -2.0243 0.1730 -0.8720 -1.8956 0.3148 -0.9960 -1.7285 0.4381 -1.0927 -1.5294 0.5352 -1.1639 -1.3063 0.5954 -1.2136 -1.0702 0.6069 -1.2674 -0.8404 0.5555 -1.3718 -0.6317 0.4934 -1.4968 -0.4255 0.4842 -1.5861 -0.2045 0.5241 -1.6284 0.0252 0.5863 -1.6188 0.2568 0.6548 -1.5595 0.4821 0.7196 -1.4545 0.6931 0.7736 -1.3090 0.8818 0.8145 -1.1292 1.0414 0.8406 -0.9220 1.1657 0.8510 -0.6951 1.2491 0.8472 -0.4573 1.2884 0.8275 -0.2184 1.2837 0.7905 0.0153 1.2922 0.7287 0.2405 1.3485 0.6612 0.4507 1.4524 0.6025 0.6259 1.5941 0.5155 0.7604 1.7506 0.3897 0.8550 1.9057 0.2303 0.9118 2.0460 0.0418 0.9317 2.1632 -0.1687 0.9180 2.2500 -0.3940 0.8751 2.2988 -0.6269 0.8092 2.3031 -0.8595 0.7232 2.2641 -1.0820 0.6150 2.1880 -1.2845 0.4876 2.0784 -1.4583 0.3459 1.9395 -1.5966 0.1957 1.7770 -1.6938 0.0421 1.5977 -1.7461 -0.1087 1.4087 -1.7511 -0.2498 1.2169 -1.7092 -0.3754 1.0297 -1.6218 -0.4810 0.8548 -1.4924 -0.5626 0.6995 -1.3260 -0.6172 0.5700 -1.1293 -0.6424 0.4712 -0.9100 -0.6368 0.4070 -0.6770 -0.6153 0.3620 -0.4400 -0.5895 0.3153 -0.2037 -0.5445 0.2625 0.0282 -0.4751 0.2018 0.2520 -0.4165 0.1277 0.4747 -0.4080 0.0743 0.7100 -0.4552 0.0255 0.9419 -0.5503 -0.0316 1.1568 -0.6861 -0.0991 1.3450 -0.8547 -0.1799 1.4983 -1.0475 -0.2719 1.6115 -1.2555 -0.3749 1.6793 -1.4689 -0.4867 1.6997 -1.6793 -0.6027 1.6724 -1.8765 -0.7213 1.5983 -2.0525 -0.8388 1.4813 -2.2004 -0.9499 1.3255 -2.3128 -1.0527 1.1377 -2.3861 -1.1422 0.9255 -2.4163 -1.2161 0.6972 -2.4019 -1.2728 0.4626 -2.3420 -1.3126 0.2318 -2.2402 -1.3318 0.0133 -2.0994 -1.3333 -0.1833 -1.9255 -1.3155 -0.3503 -1.7246 -1.2822 -0.4808 -1.5047 -1.2346 -0.5691 -1.2741 -1.1753 -0.6114 -1.0410 -1.1113 -0.6059 -0.8144 -1.0471 -0.5514 -0.6025 -0.9900 -0.4500 -0.4130 -0.9505 -0.3052 -0.2524 -0.9426 -0.1250 -0.1151 -0.9788 0.0709 0.0176 -1.0662 0.2527 0.1613 -1.1959 0.3974 0.3187 -1.3499 0.4970 0.4878 -1.5145 0.5499 0.6645 -1.6795 0.5541 0.8444 -1.8349 0.5103 1.0222 -1.9729 0.4218 1.1902 -2.0881 0.2916 1.3449 -2.1729 0.1262 1.4795 -2.2249 -0.0678 1.5892 -2.2412 -0.2826 1.6716 -2.2194 -0.5089 1.7225 -2.1615 -0.7381 1.7397 -2.0687 -0.9607 1.7252 -1.9438 -1.1672 1.6789 -1.7914 -1.3491 1.6048 -1.6167 -1.4990 1.5045 -1.4273 -1.6109 1.3836 -1.2296 -1.6799 1.2493 -1.0299 -1.7029 1.1051 -0.8373 -1.6790 0.9594 -0.6577 -1.6084 0.8212 -0.4960 -1.4934 0.6981 -0.3580 -1.3377 0.5980 -0.2470 -1.1476 0.5300 -0.1647 -0.9308 0.5024 -0.1099 -0.6970 0.5317 -0.0729 -0.4603 0.6126 -0.0281 -0.2368 0.7037 0.0387 -0.0227 0.7666 0.1088 0.2002 0.8021 0.1803 0.4288 0.8298 0.2518 0.6585 0.8573 0.3231 0.8883 0.8754 0.4131 1.1120 0.8712 0.5413 1.3170 0.8451 0.7028 1.4951 0.7979 0.8911 1.6392 0.7320 1.0991 1.7434 0.6497 1.3183 1.8039 0.5550 1.5403 1.8178 0.4500 1.7557 1.7852 0.3394 1.9560 1.7071))
    ("7_3" 7 0.1968 (0.4283 -0.2175 0.1943 0.4208 -0.4320 0.2313 0.4320 -0.6282 0.3256 0.4777 -0.8035 0.4469 0.5597 -0.9539 0.5819 0.6749 -1.0754 0.7217 0.8211 -1.1651 0.8565 0.9926 -1.2207 0.9792 1.1834 -1.2420 1.0826 1.3858 -1.2286 1.1629 1.5926 -1.1824 1.2147 1.7958 -1.1058 1.2353 1.9873 -1.0021 1.2244 2.1602 -0.8765 1.1807 2.3072 -0.7333 1.1068 2.4228 -0.5789 1.0050 2.5023 -0.4193 0.8793 2.5423 -0.2610 0.7347 2.5420 -0.1110 0.5764 2.5012 0.0247 0.4106 2.4220 0.1399 0.2432 2.3085 0.2290 0.0796 2.1653 0.2871 -0.0744 1.9990 0.3108 -0.2134 1.8178 0.2976 -0.3341 1.6310 0.2454 -0.4339 1.4495 0.1527 -0.5112 1.2873 0.0195 -0.5701 1.1657 -0.1536 -0.6218 1.0806 -0.3409 -0.6943 1.0144 -0.5084 -0.8164 0.9331 -0.6346 -0.9744 0.8267 -0.7188 -1.1450 0.6962 -0.7632 -1.3141 0.5450 -0.7695 -1.4712 0.3776 -0.7406 -1.6079 0.1976 -0.6810 -1.7157 0.0111 -0.5949 -1.7891 -0.1751 -0.4870 -1.8248 -0.3541 -0.3625 -1.8206 -0.5192 -0.2270 -1.7764 -0.6639 -0.0862 -1.6940 -0.7827 0.0543 -1.5768 -0.8707 0.1889 -1.4294 -0.9251 0.3111 -1.2571 -0.9417 0.4195 -1.0686 -0.9206 0.5096 -0.8711 -0.8626 0.5767 -0.6718 -0.7695 0.6190 -0.4791 -0.6618 0.6498 -0.2917 -0.5842 0.6972 -0.0935 -0.5551 0.7535 0.1152 -0.5415 0.8530 0.3084 -0.5753 0.9722 0.4878 -0.6544 1.0918 0.6521 -0.7739 1.2018 0.7976 -0.9287 1.2934 0.9210 -1.1110 1.3595 1.0209 -1.3127 1.3955 1.0955 -1.5255 1.3993 1.1435 -1.7406 1.3697 1.1636 -1.9494 1.3068 1.1563 -2.1434 1.2132 1.1221 -2.3149 1.0919 1.0633 -2.4567 0.9477 0.9818 -2.5638 0.7863 0.8815 -2.6310 0.6137 0.7663 -2.6564 0.4383 0.6392 -2.6385 0.2651 0.5078 -2.5782 0.1018 0.3764 -2.4780 -0.0456 0.2507 -2.3416 -0.1725 0.1373 -2.1741 -0.2745 0.0417 -1.9821 -0.3476 -0.0316 -1.7732 -0.3915 -0.0763 -1.5560 -0.4081 -0.0869 -1.3399 -0.3982 -0.0598 -1.1351 -0.3668 0.0081 -0.9538 -0.3267 0.1218 -0.7944 -0.3158 0.2704 -0.6690 -0.2847 0.4458 -0.5767 -0.2419 0.6390 -0.4689 -0.2013 0.8242 -0.3260 -0.1683 0.9856 -0.1538 -0.1420 1.1170 0.0410 -0.1211 1.2129 0.2511 -0.1061 1.2694 0.4686 -0.0967 1.2832 0.6847 -0.0946 1.2538 0.8907 -0.1020 1.1826 1.0780 -0.1212 1.0725 1.2383 -0.1559 0.9288 1.3645 -0.2121 0.7600 1.4514 -0.2992 0.5802 1.5086 -0.4349 0.4198 1.5964 -0.5853 0.2888 1.7213 -0.6957 0.1487 1.8484 -0.7588 -0.0168 1.9600 -0.7821 -0.2028 2.0466 -0.7695 -0.4025 2.1015 -0.7261 -0.6091 2.1204 -0.6573 -0.8152 2.1020 -0.5673 -1.0130 2.0458 -0.4620 -1.1956 1.9538 -0.3464 -1.3561 1.8295 -0.2256 -1.4885 1.6776 -0.1045 -1.5876 1.5037 0.0121 -1.6488 1.3141 0.1177 -1.6708 1.1158 0.2067 -1.6530 0.9158 0.2735 -1.5973 0.7215 0.3131 -1.5065 0.5389 0.3210 -1.3875 0.3750 0.2920 -1.2466 0.2329 0.2220 -1.0969 0.1165 0.1081 -0.9521 0.0189 -0.0488 -0.8368 -0.0948 -0.2214 -0.7668 -0.1655 -0.4200 -0.7113 -0.2132 -0.6215 -0.6419 -0.2557 -0.8198 -0.5608 -0.3186 -1.0019 -0.4585 -0.4062 -1.1569 -0.3325 -0.5142 -1.2789 -0.1874 -0.6384 -1.3631 -0.0292 -0.7762 -1.4062 0.1343 -0.9182 -1.4063 0.2999 -1.0580 -1.3631 0.4616 -1.1916 -1.2782 0.6116 -1.3127 -1.1551 0.7449 -1.4170 -0.9988 0.8556 -1.5012 -0.8155 0.9385 -1.5634 -0.6127 0.9894 -1.6014 -0.3985 1.0058 -1.6151 -0.1818 0.9858 -1.6074 0.0280 0.9267 -1.5875 0.2209 0.8269 -1.5649 0.3845 0.6849 -1.5720 0.5108 0.5075 -1.6193 0.6484 0.3452 -1.6423 0.8250 0.2199 -1.6184 1.0148 0.1153 -1.5513 1.2023 0.0264 -1.4435 1.3755 -0.0508 -1.2997 1.5246 -0.1191 -1.1262 1.6432 -0.1773 -0.9302 1.7270 -0.2234 -0.7194 1.7716 -0.2576 -0.5024 1.7749 -0.2793 -0.2878 1.7366 -0.2875 -0.0843 1.6584 -0.2828 0.0999 1.5428 -0.2662 0.2576 1.3946 -0.2388 0.3831 1.2212 -0.1966 0.4710 1.0291 -0.1425 0.5185 0.8260 -0.0785 0.5231 0.6197 -0.0080 0.4879 0.4175 0.0664 0.4530 0.2131 0.1346 0.4373 0.0002 0.1795))
    ("7_4" 7 0.2101 (1.2563 -0.3732 -0.2358 1.4643 -0.4420 -0.1541 1.6839 -0.4592 -0.0749 1.9014 -0.4276 0.0057 2.1050 -0.3493 0.0904 2.2852 -0.2298 0.1799 2.4347 -0.0748 0.2717 2.5469 0.1088 0.3641 2.6163 0.3122 0.4567 2.6406 0.5274 0.5455 2.6184 0.7452 0.6284 2.5502 0.9568 0.7019 2.4388 1.1528 0.7646 2.2893 1.3261 0.8135 2.1069 1.4688 0.8477 1.8995 1.5763 0.8634 1.6751 1.6427 0.8644 1.4427 1.6663 0.8478 1.2119 1.6459 0.8150 0.9913 1.5817 0.7698 0.7901 1.4751 0.7157 0.6162 1.3298 0.6570 0.4761 1.1511 0.6002 0.3757 0.9459 0.5493 0.3193 0.7221 0.5104 0.3070 0.4892 0.4916 0.3387 0.2574 0.4891 0.3896 0.0388 0.5533 0.4665 -0.1611 0.6469 0.5751 -0.3427 0.7478 0.6665 -0.5438 0.8254 0.7311 -0.7643 0.8700 0.7658 -0.9956 0.8800 0.7687 -1.2284 0.8556 0.7397 -1.4536 0.7991 0.6814 -1.6620 0.7098 0.5942 -1.8453 0.5932 0.4767 -1.9961 0.4581 0.3329 -2.1080 0.3113 0.1718 -2.1765 0.1558 0.0036 -2.1994 -0.0054 -0.1644 -2.1761 -0.1668 -0.3248 -2.1070 -0.3226 -0.4686 -1.9947 -0.4692 -0.5870 -1.8432 -0.6027 -0.6753 -1.6597 -0.7181 -0.7342 -1.4512 -0.8066 -0.7634 -1.2258 -0.8629 -0.7618 -0.9928 -0.8847 -0.7293 -0.7613 -0.8713 -0.6661 -0.5407 -0.8253 -0.5749 -0.3397 -0.7472 -0.4665 -0.1581 -0.6462 -0.3909 0.0430 -0.5539 -0.3405 0.2629 -0.4943 -0.3104 0.4949 -0.5004 -0.3241 0.7275 -0.5215 -0.3834 0.9505 -0.5608 -0.4853 1.1546 -0.6130 -0.6273 1.3318 -0.6697 -0.8033 1.4753 -0.7266 -1.0062 1.5799 -0.7785 -1.2278 1.6430 -0.8198 -1.4594 1.6617 -0.8486 -1.6918 1.6368 -0.8600 -1.9157 1.5683 -0.8566 -2.1222 1.4602 -0.8349 -2.3029 1.3162 -0.7977 -2.4509 1.1427 -0.7448 -2.5595 0.9462 -0.6787 -2.6250 0.7344 -0.6036 -2.6446 0.5165 -0.5202 -2.6175 0.3015 -0.4318 -2.5447 0.0984 -0.3410 -2.4301 -0.0839 -0.2491 -2.2780 -0.2378 -0.1600 -2.0948 -0.3560 -0.0747 -1.8892 -0.4325 0.0070 -1.6707 -0.4629 0.0851 -1.4500 -0.4431 0.1604 -1.2428 -0.3721 0.2422 -1.0739 -0.2523 0.3503 -0.9310 -0.1396 0.4973 -0.8172 -0.0460 0.6792 -0.7357 0.0274 0.8860 -0.6474 0.0933 1.0926 -0.5195 0.1638 1.2755 -0.3570 0.2329 1.4292 -0.1661 0.2984 1.5477 0.0467 0.3586 1.6244 0.2728 0.4100 1.6565 0.5025 0.4531 1.6424 0.7257 0.4888 1.5817 0.9353 0.5106 1.4796 1.1221 0.5168 1.3388 1.2750 0.5087 1.1619 1.3858 0.4986 0.9559 1.4545 0.5038 0.7324 1.4740 0.5486 0.5041 1.5027 0.6394 0.2905 1.5840 0.7109 0.0836 1.6835 0.7248 -0.1278 1.7783 0.6871 -0.3384 1.8559 0.6028 -0.5424 1.9089 0.4789 -0.7338 1.9325 0.3228 -0.9066 1.9238 0.1420 -1.0551 1.8829 -0.0555 -1.1739 1.8100 -0.2610 -1.2590 1.7076 -0.4656 -1.3087 1.5754 -0.6581 -1.3236 1.4169 -0.8292 -1.3039 1.2415 -0.9742 -1.2491 1.0584 -1.0892 -1.1593 0.8756 -1.1698 -1.0373 0.7011 -1.2138 -0.8875 0.5411 -1.2185 -0.7168 0.4014 -1.1831 -0.5323 0.2848 -1.1115 -0.3422 0.1517 -1.0516 -0.1591 -0.0101 -1.0318 0.0082 -0.1675 -1.0591 0.1787 -0.2960 -1.1258 0.3626 -0.4154 -1.1960 0.5514 -0.5582 -1.2272 0.7342 -0.7200 -1.2178 0.9032 -0.8942 -1.1683 1.0515 -1.0756 -1.0820 1.1717 -1.2567 -0.9621 1.2591 -1.4303 -0.8137 1.3102 -1.5868 -0.6403 1.3256 -1.7166 -0.4465 1.3068 -1.8155 -0.2413 1.2529 -1.8834 -0.0352 1.1649 -1.9197 0.1617 1.0437 -1.9235 0.3410 0.8932 -1.8960 0.4942 0.7184 -1.8400 0.6138 0.5251 -1.7604 0.6925 0.3196 -1.6664 0.7245 0.1077 -1.5697 0.7032 -0.1042 -1.4971 0.6243 -0.3117 -1.4771 0.5358 -0.5273 -1.4545 0.4976 -0.7565 -1.3820 0.4925 -0.9790 -1.2689 0.5024 -1.1837 -1.1130 0.5083 -1.3580 -0.9245 0.4995 -1.4965 -0.7141 0.4743 -1.5959 -0.4899 0.4381 -1.6528 -0.2603 0.3937 -1.6630 -0.0351 0.3409 -1.6275 0.1770 0.2840 -1.5465 0.3665 0.2197 -1.4249 0.5264 0.1500 -1.2688 0.6519 0.0830 -1.0829 0.7385 0.0209 -0.8744 0.8246 -0.0491 -0.6683 0.9418 -0.1412 -0.4877 1.0852 -0.2554 -0.3424))
    ("7_5" 7 0.2169 (1.1501 0.8799 0.6613 1.3856 0.9498 0.6702 1.6236 1.0103 0.6688 1.8649 1.0373 0.6332 2.1000 1.0284 0.5635 2.3190 0.9845 0.4620 2.5131 0.9069 0.3336 2.6738 0.8008 0.1814 2.7943 0.6710 0.0117 2.8697 0.5225 -0.1686 2.8967 0.3630 -0.3530 2.8742 0.1980 -0.5333 2.8037 0.0324 -0.7001 2.6887 -0.1296 -0.8441 2.5346 -0.2850 -0.9548 2.3476 -0.4254 -1.0294 2.1354 -0.5420 -1.0690 1.9054 -0.6273 -1.0752 1.6664 -0.6759 -1.0485 1.4281 -0.6849 -0.9907 1.1998 -0.6509 -0.9074 0.9910 -0.5716 -0.8060 0.8107 -0.4462 -0.6968 0.6653 -0.2781 -0.5931 0.5627 -0.0740 -0.5053 0.4686 0.1510 -0.4833 0.3822 0.3786 -0.5148 0.3354 0.6187 -0.5365 0.2911 0.8603 -0.5462 0.2301 1.0980 -0.5516 0.1240 1.3192 -0.5475 -0.0239 1.5145 -0.5341 -0.2074 1.6760 -0.5123 -0.4189 1.7967 -0.4828 -0.6496 1.8719 -0.4462 -0.8898 1.8984 -0.4037 -1.1302 1.8751 -0.3603 -1.3607 1.8033 -0.3162 -1.5708 1.6862 -0.2677 -1.7501 1.5284 -0.2116 -1.8915 1.3360 -0.1552 -1.9925 1.1174 -0.1082 -2.0495 0.8807 -0.0776 -2.0602 0.6358 -0.0683 -2.0256 0.3937 -0.0875 -1.9525 0.1671 -0.1461 -1.8601 -0.0274 -0.2626 -1.8092 -0.2115 -0.4163 -1.7931 -0.4246 -0.5355 -1.7668 -0.6600 -0.5996 -1.7015 -0.8954 -0.6205 -1.5909 -1.1141 -0.6104 -1.4407 -1.3055 -0.5784 -1.2599 -1.4640 -0.5292 -1.0562 -1.5829 -0.4614 -0.8394 -1.6571 -0.3737 -0.6168 -1.6840 -0.2740 -0.3958 -1.6611 -0.1699 -0.1852 -1.5902 -0.0657 0.0051 -1.4757 0.0386 0.1758 -1.3313 0.1408 0.3454 -1.1855 0.2427 0.5151 -1.0399 0.3448 0.6833 -0.8912 0.4446 0.8271 -0.7262 0.5556 0.9450 -0.5738 0.7075 1.0334 -0.4438 0.8958 1.0693 -0.3204 1.1047 1.0530 -0.1958 1.3155 0.9873 -0.0547 1.5050 0.8838 0.1027 1.6622 0.7437 0.2654 1.7808 0.5751 0.4275 1.8549 0.3856 0.5809 1.8830 0.1888 0.7259 1.8623 -0.0057 0.8590 1.7937 -0.1935 0.9719 1.6832 -0.3694 1.0582 1.5354 -0.5270 1.1130 1.3555 -0.6597 1.1331 1.1501 -0.7621 1.1174 0.9277 -0.8302 1.0662 0.6976 -0.8618 0.9811 0.4696 -0.8549 0.8678 0.2520 -0.8431 0.7701 0.0271 -0.8631 0.7092 -0.2097 -0.9080 0.6939 -0.4504 -0.9989 0.7075 -0.6776 -1.1432 0.7238 -0.8753 -1.3277 0.7314 -1.0367 -1.5405 0.7186 -1.1582 -1.7698 0.6821 -1.2376 -2.0048 0.6216 -1.2734 -2.2344 0.5351 -1.2663 -2.4484 0.4257 -1.2172 -2.6380 0.2966 -1.1300 -2.7944 0.1515 -1.0087 -2.9108 -0.0039 -0.8587 -2.9832 -0.1625 -0.6860 -3.0074 -0.3183 -0.4980 -2.9829 -0.4658 -0.3034 -2.9107 -0.5983 -0.1100 -2.7936 -0.7119 0.0733 -2.6364 -0.8010 0.2393 -2.4455 -0.8641 0.3800 -2.2283 -0.8988 0.4887 -1.9932 -0.9060 0.5586 -1.7499 -0.8883 0.5859 -1.5088 -0.8469 0.5683 -1.2799 -0.7838 0.5064 -1.0723 -0.7063 0.4008 -0.8951 -0.6227 0.2534 -0.7545 -0.5359 0.0719 -0.6544 -0.4827 -0.1448 -0.5887 -0.4738 -0.3809 -0.5757 -0.4526 -0.6252 -0.5415 -0.3999 -0.8623 -0.4639 -0.3273 -1.0835 -0.3446 -0.2441 -1.2811 -0.1878 -0.1540 -1.4470 -0.0016 -0.0591 -1.5757 0.2055 0.0415 -1.6604 0.4253 0.1442 -1.6972 0.6497 0.2422 -1.6826 0.8685 0.3318 -1.6168 1.0708 0.4116 -1.5033 1.2497 0.4739 -1.3474 1.4005 0.5113 -1.1574 1.5229 0.5171 -0.9448 1.6122 0.4867 -0.7184 1.6669 0.4121 -0.4913 1.6963 0.2757 -0.2906 1.7421 0.0988 -0.1270 1.8342 -0.0852 0.0066 1.9536 -0.2760 0.1048 2.0433 -0.4813 0.2047 2.0891 -0.6884 0.3281 2.0887 -0.8889 0.4696 2.0422 -1.0745 0.6233 1.9522 -1.2366 0.7840 1.8218 -1.3694 0.9439 1.6568 -1.4669 1.0971 1.4642 -1.5246 1.2378 1.2515 -1.5408 1.3591 1.0274 -1.5151 1.4557 0.8019 -1.4476 1.5251 0.5842 -1.3413 1.5640 0.3825 -1.2017 1.5702 0.2030 -1.0371 1.5402 0.0533 -0.8553 1.4715 -0.0578 -0.6607 1.3715 -0.1231 -0.4559 1.2532 -0.1396 -0.2482 1.1236 -0.1084 -0.0500 0.9825 -0.0311 0.1294 0.8343 0.1019 0.3020 0.7235 0.2691 0.4770 0.6841 0.4600 0.6291 0.6637 0.6807 0.7352 0.6467 0.9147 0.8099 0.6524))
    ("7_6" 7 0.2406 (2.0093 1.8021 -0.2068 2.0409 1.6087 -0.0157 2.0354 1.3869 0.1446 1.9923 1.1465 0.2681 1.9126 0.8979 0.3502 1.7992 0.6516 0.3876 1.6570 0.4179 0.3787 1.4924 0.2057 0.3252 1.3223 0.0012 0.2586 1.1621 -0.2138 0.2031 1.0281 -0.4521 0.1893 0.9542 -0.7150 0.1821 0.9302 -0.9858 0.2057 0.9129 -1.2378 0.3102 0.8778 -1.4558 0.4718 0.8139 -1.6345 0.6689 0.7196 -1.7689 0.8878 0.5968 -1.8557 1.1165 0.4495 -1.8945 1.3440 0.2812 -1.8854 1.5596 0.0909 -1.8292 1.7481 -0.1138 -1.7288 1.8994 -0.3249 -1.5908 2.0058 -0.5325 -1.4222 2.0640 -0.7252 -1.2283 2.0773 -0.8933 -1.0146 2.0455 -1.0294 -0.7893 1.9701 -1.1275 -0.5618 1.8540 -1.1843 -0.3418 1.7014 -1.1976 -0.1388 1.5182 -1.1675 0.0393 1.3124 -1.1418 0.2259 1.1138 -1.1629 0.4399 0.9455 -1.2016 0.6810 0.8238 -1.1709 0.9400 0.7415 -1.0848 1.1889 0.6668 -0.9479 1.4119 0.5869 -0.7682 1.5923 0.4868 -0.5584 1.7221 0.3684 -0.3292 1.7948 0.2379 -0.0938 1.8120 0.0993 0.1352 1.7730 -0.0454 0.3515 1.6810 -0.1857 0.5502 1.5401 -0.3108 0.7241 1.3581 -0.4183 0.8755 1.1576 -0.5274 1.0468 0.9949 -0.6655 1.2430 0.8885 -0.8238 1.3929 0.8087 -1.0376 1.4835 0.7219 -1.2809 1.5223 0.6196 -1.5318 1.5102 0.5019 -1.7787 1.4492 0.3609 -2.0051 1.3439 0.1947 -2.1952 1.2022 0.0112 -2.3405 1.0318 -0.1808 -2.4352 0.8385 -0.3703 -2.4762 0.6285 -0.5457 -2.4688 0.4092 -0.6999 -2.4136 0.1894 -0.8281 -2.3126 -0.0223 -0.9237 -2.1677 -0.2171 -0.9828 -1.9847 -0.3868 -1.0026 -1.7709 -0.5241 -0.9824 -1.5350 -0.6236 -0.9233 -1.2869 -0.7028 -0.8455 -1.0362 -0.7828 -0.7676 -0.7858 -0.8904 -0.6849 -0.5481 -1.0438 -0.5962 -0.3394 -1.2400 -0.5066 -0.1711 -1.4711 -0.4463 -0.0374 -1.7213 -0.4064 0.0674 -1.9530 -0.3435 0.1987 -2.1511 -0.2505 0.3632 -2.3074 -0.1314 0.5538 -2.4153 0.0095 0.7621 -2.4706 0.1664 0.9795 -2.4721 0.3331 1.1966 -2.4185 0.5035 1.4040 -2.3121 0.6690 1.5942 -2.1560 0.8189 1.7618 -1.9559 0.9444 1.9001 -1.7215 1.0419 2.0023 -1.4637 1.1122 2.0616 -1.1937 1.1551 2.0742 -0.9225 1.1691 2.0399 -0.6613 1.1534 1.9595 -0.4214 1.1094 1.8353 -0.2130 1.0409 1.6716 -0.0456 0.9532 1.4736 0.0728 0.8535 1.2480 0.1365 0.7495 1.0030 0.1436 0.6494 0.7483 0.0945 0.5498 0.4982 -0.0079 0.4667 0.2583 -0.1509 0.4511 0.0269 -0.3055 0.5164 -0.1892 -0.4780 0.6147 -0.3774 -0.6765 0.6733 -0.5562 -0.8692 0.6661 -0.7503 -1.0684 0.6057 -0.9280 -1.2694 0.4965 -1.0784 -1.4640 0.3432 -1.1949 -1.6440 0.1523 -1.2726 -1.8015 -0.0686 -1.3085 -1.9287 -0.3109 -1.3024 -2.0170 -0.5660 -1.2575 -2.0618 -0.8236 -1.1765 -2.0659 -1.0706 -1.0587 -2.0341 -1.2942 -0.9040 -1.9672 -1.4851 -0.7196 -1.8657 -1.6366 -0.5156 -1.7326 -1.7430 -0.3013 -1.5729 -1.8000 -0.0865 -1.3933 -1.8053 0.1200 -1.2012 -1.7587 0.3093 -1.0048 -1.6621 0.4737 -0.8127 -1.5194 0.6065 -0.6329 -1.3367 0.7024 -0.4739 -1.1218 0.7623 -0.3138 -0.9156 0.8443 -0.1403 -0.7473 0.9721 0.0333 -0.6302 1.1473 0.2463 -0.5726 1.3090 0.4901 -0.5603 1.4324 0.7529 -0.5833 1.5050 1.0225 -0.6268 1.5225 1.2877 -0.6824 1.4842 1.5379 -0.7437 1.3916 1.7627 -0.8058 1.2484 1.9542 -0.8647 1.0618 2.1056 -0.9151 0.8395 2.2104 -0.9478 0.5887 2.2642 -0.9610 0.3207 2.2650 -0.9537 0.0472 2.2125 -0.9263 -0.2200 2.1089 -0.8846 -0.4699 1.9580 -0.8333 -0.6925 1.7656 -0.7758 -0.8785 1.5395 -0.7143 -1.0200 1.2897 -0.6501 -1.1114 1.0293 -0.5752 -1.1483 0.7954 -0.4337 -1.1417 0.5841 -0.2609 -1.1627 0.4031 -0.0684 -1.2327 0.2793 0.1318 -1.3705 0.2088 0.3585 -1.5069 0.1870 0.6063 -1.6207 0.2201 0.8622 -1.7119 0.3021 1.1166 -1.7709 0.4256 1.3599 -1.7921 0.5825 1.5833 -1.7723 0.7644 1.7784 -1.7109 0.9626 1.9378 -1.6098 1.1680 2.0563 -1.4729 1.3689 2.1306 -1.3026 1.5533 2.1585 -1.1023 1.7123 2.1395 -0.8804 1.8425 2.0725 -0.6491 1.9423 1.9587 -0.4211))
    ("7_7" 7 0.2361 (0.2825 0.6204 0.4788 0.1970 0.3679 0.4472 0.0821 0.1251 0.4470 -0.0240 -0.1053 0.5307 -0.0876 -0.3262 0.6693 -0.0976 -0.5438 0.8263 -0.0527 -0.7500 0.9921 0.0451 -0.9377 1.1573 0.1917 -1.1011 1.3117 0.3811 -1.2351 1.4469 0.6054 -1.3351 1.5554 0.8548 -1.3981 1.6320 1.1191 -1.4221 1.6732 1.3871 -1.4073 1.6760 1.6481 -1.3565 1.6389 1.8908 -1.2747 1.5584 2.1047 -1.1657 1.4383 2.2814 -1.0309 1.2876 2.4132 -0.8745 1.1137 2.4949 -0.7025 0.9245 2.5230 -0.5219 0.7279 2.4960 -0.3403 0.5320 2.4153 -0.1655 0.3449 2.2842 -0.0052 0.1740 2.1081 0.1335 0.0263 1.8946 0.2446 -0.0926 1.6535 0.3240 -0.1807 1.4212 0.4050 -0.2881 1.2202 0.5050 -0.4353 1.0624 0.6269 -0.6149 0.9521 0.7727 -0.8115 0.8735 0.9250 -1.0186 0.7541 1.0565 -1.2199 0.5898 1.1604 -1.4050 0.3876 1.2328 -1.5662 0.1561 1.2707 -1.6966 -0.0949 1.2741 -1.7920 -0.3559 1.2461 -1.8485 -0.6177 1.1877 -1.8600 -0.8682 1.0970 -1.8272 -1.0955 0.9752 -1.7528 -1.2891 0.8272 -1.6401 -1.4400 0.6590 -1.4952 -1.5412 0.4779 -1.3249 -1.5909 0.2923 -1.1372 -1.5910 0.1101 -0.9400 -1.5395 -0.0612 -0.7398 -1.4382 -0.2108 -0.5414 -1.3279 -0.3088 -0.3170 -1.2708 -0.4120 -0.0761 -1.2889 -0.5273 0.1648 -1.3593 -0.5996 0.4135 -1.4486 -0.6187 0.6659 -1.5563 -0.5815 0.9089 -1.6698 -0.4894 1.1340 -1.7782 -0.3470 1.3341 -1.8739 -0.1610 1.5024 -1.9508 0.0607 1.6328 -2.0046 0.3085 1.7213 -2.0320 0.5718 1.7659 -2.0264 0.8402 1.7670 -1.9834 1.1020 1.7262 -1.9049 1.3455 1.6452 -1.7971 1.5608 1.5264 -1.6695 1.7395 1.3719 -1.5289 1.8745 1.1872 -1.3820 1.9604 0.9796 -1.2342 1.9932 0.7579 -1.0906 1.9717 0.5320 -0.9566 1.8966 0.3119 -0.8372 1.7708 0.1069 -0.7375 1.5996 -0.0742 -0.6604 1.3912 -0.2252 -0.5906 1.1735 -0.3667 -0.5211 0.9555 -0.5081 -0.4439 0.7336 -0.6387 -0.3540 0.5097 -0.7573 -0.2945 0.3099 -0.9247 -0.2863 0.1445 -1.1361 -0.3010 -0.0305 -1.3391 -0.2883 -0.2380 -1.5089 -0.2430 -0.4676 -1.6405 -0.1670 -0.7097 -1.7283 -0.0659 -0.9551 -1.7687 0.0510 -1.1966 -1.7586 0.1765 -1.4258 -1.6971 0.3089 -1.6292 -1.5824 0.4507 -1.7943 -1.4253 0.5977 -1.9136 -1.2350 0.7467 -1.9815 -1.0223 0.8931 -1.9964 -0.7977 1.0264 -1.9610 -0.5673 1.1390 -1.8754 -0.3391 1.2253 -1.7428 -0.1222 1.2813 -1.5693 0.0749 1.3047 -1.3621 0.2439 1.2945 -1.1295 0.3777 1.2534 -0.8844 0.4799 1.2199 -0.6544 0.6143 1.2140 -0.4527 0.7911 1.1940 -0.2948 1.0063 1.1105 -0.1669 1.2269 0.9709 -0.0469 1.4222 0.7874 0.0688 1.5802 0.5710 0.1823 1.6913 0.3330 0.2914 1.7507 0.0834 0.3902 1.7550 -0.1640 0.4813 1.7046 -0.3977 0.5622 1.6002 -0.6108 0.6252 1.4495 -0.7945 0.6695 1.2588 -0.9466 0.6869 1.0381 -1.1165 0.6802 0.8304 -1.3264 0.6879 0.6637 -1.5663 0.7063 0.5461 -1.8164 0.6500 0.4679 -2.0476 0.5327 0.3985 -2.2483 0.3694 0.3266 -2.4118 0.1699 0.2522 -2.5289 -0.0575 0.1707 -2.5920 -0.3005 0.0758 -2.5980 -0.5476 -0.0288 -2.5462 -0.7881 -0.1363 -2.4408 -1.0096 -0.2452 -2.2878 -1.2030 -0.3514 -2.0960 -1.3648 -0.4471 -1.8716 -1.4887 -0.5267 -1.6222 -1.5690 -0.5855 -1.3581 -1.6022 -0.6205 -1.0902 -1.5872 -0.6302 -0.8298 -1.5242 -0.6142 -0.5876 -1.4156 -0.5738 -0.3703 -1.2696 -0.5131 -0.1524 -1.1201 -0.4645 0.0777 -0.9818 -0.4646 0.3087 -0.8540 -0.5140 0.5307 -0.7462 -0.6179 0.7473 -0.6932 -0.7673 0.9514 -0.6757 -0.9412 1.1509 -0.6175 -1.1111 1.3526 -0.5121 -1.2535 1.5479 -0.3634 -1.3624 1.7284 -0.1779 -1.4336 1.8864 0.0370 -1.4640 2.0156 0.2720 -1.4523 2.1107 0.5173 -1.3986 2.1702 0.7616 -1.3045 2.1944 0.9931 -1.1707 2.1763 1.2032 -1.0047 2.1114 1.3873 -0.8204 2.0064 1.5379 -0.6244 1.8663 1.6468 -0.4229 1.6976 1.7090 -0.2236 1.5077 1.7215 -0.0343 1.3048 1.6836 0.1374 1.0974 1.5970 0.2843 0.8941 1.4652 0.4000 0.7035 1.2939 0.4798 0.5334 1.0902 0.5203 0.3911 0.8625 0.5199))
    ("8_1" 8 0.2011 (0.0106 2.1405 1.0664 0.1095 1.9905 1.2365 0.2243 1.8114 1.3629 0.3492 1.6121 1.4394 0.4775 1.4018 1.4624 0.6039 1.1916 1.4307 0.7210 0.9908 1.3459 0.8240 0.8101 1.2120 0.9079 0.6581 1.0357 0.9677 0.5419 0.8257 0.9959 0.4644 0.5925 0.9961 0.4155 0.3496 0.9784 0.3630 0.1080 0.9551 0.2682 -0.1186 0.9736 0.1493 -0.3342 1.0532 0.0226 -0.5307 1.1516 -0.1513 -0.6761 1.2376 -0.3641 -0.7678 1.2935 -0.6008 -0.8126 1.3112 -0.8475 -0.8162 1.2863 -1.0915 -0.7841 1.2185 -1.3208 -0.7207 1.1097 -1.5251 -0.6332 0.9639 -1.6946 -0.5273 0.7849 -1.8207 -0.4124 0.5784 -1.8971 -0.2996 0.3516 -1.9198 -0.2038 0.1130 -1.8890 -0.1482 -0.1283 -1.8381 -0.1639 -0.3710 -1.8380 -0.2102 -0.6147 -1.8762 -0.2042 -0.8502 -1.8905 -0.1307 -1.0672 -1.8631 -0.0152 -1.2572 -1.7911 0.1259 -1.4135 -1.6757 0.2789 -1.5311 -1.5216 0.4327 -1.6064 -1.3348 0.5763 -1.6371 -1.1242 0.7024 -1.6230 -0.8974 0.8003 -1.5671 -0.6644 0.8616 -1.4754 -0.4354 0.8778 -1.3598 -0.2206 0.8379 -1.2498 -0.0277 0.7304 -1.1925 0.1648 0.5863 -1.1648 0.3875 0.4833 -1.0922 0.6188 0.4359 -0.9626 0.8283 0.4156 -0.7860 1.0012 0.4063 -0.5742 1.1288 0.4006 -0.3394 1.2064 0.3946 -0.0934 1.2326 0.3863 0.1505 1.2720 0.3730 0.3787 1.3644 0.3500 0.5791 1.5076 0.3287 0.7421 1.6800 0.2598 0.8664 1.8559 0.1384 0.9551 2.0164 -0.0276 1.0129 2.1475 -0.2293 1.0427 2.2408 -0.4565 1.0496 2.2864 -0.6995 1.0371 2.2784 -0.9464 1.0074 2.2184 -1.1845 0.9570 2.1126 -1.4024 0.8837 1.9679 -1.5892 0.7899 1.7921 -1.7358 0.6811 1.5934 -1.8351 0.5620 1.3817 -1.8821 0.4383 1.1676 -1.8747 0.3154 0.9619 -1.8131 0.2004 0.7741 -1.7004 0.0996 0.6130 -1.5420 0.0183 0.4863 -1.3457 -0.0397 0.4003 -1.1211 -0.0769 0.3484 -0.8817 -0.1127 0.2990 -0.6414 -0.1483 0.2496 -0.4011 -0.1635 0.1998 -0.1591 -0.1389 0.1495 0.0820 -0.0916 0.1161 0.3228 -0.0722 0.1298 0.5688 -0.0965 0.1949 0.8059 -0.1712 0.2913 1.0211 -0.2927 0.3987 1.2078 -0.4576 0.5044 1.3588 -0.6580 0.5998 1.4682 -0.8836 0.6787 1.5322 -1.1240 0.7345 1.5486 -1.3678 0.7626 1.5175 -1.6030 0.7617 1.4409 -1.8180 0.7318 1.3222 -2.0028 0.6715 1.1692 -2.1484 0.5845 0.9891 -2.2476 0.4734 0.7916 -2.2960 0.3431 0.5870 -2.2912 0.2005 0.3849 -2.2333 0.0516 0.1960 -2.1263 -0.0981 0.0307 -1.9750 -0.2413 -0.1027 -1.7875 -0.3732 -0.1956 -1.5745 -0.4900 -0.2426 -1.3479 -0.5890 -0.2384 -1.1214 -0.6690 -0.1798 -0.9122 -0.7366 -0.0666 -0.7421 -0.7999 0.1009 -0.6223 -0.8764 0.3037 -0.5438 -0.9963 0.5048 -0.4999 -1.1671 0.6779 -0.4744 -1.3758 0.8082 -0.4577 -1.6094 0.8879 -0.4429 -1.8551 0.9127 -0.4282 -2.1002 0.8825 -0.4102 -2.3324 0.7991 -0.3875 -2.5399 0.6664 -0.3602 -2.7128 0.4916 -0.3289 -2.8428 0.2835 -0.2920 -2.9232 0.0524 -0.2541 -2.9499 -0.1906 -0.2127 -2.9218 -0.4328 -0.1714 -2.8400 -0.6626 -0.1275 -2.7093 -0.8680 -0.0856 -2.5355 -1.0391 -0.0457 -2.3279 -1.1674 -0.0093 -2.0964 -1.2467 0.0235 -1.8525 -1.2723 0.0539 -1.6087 -1.2432 0.0825 -1.3774 -1.1606 0.1117 -1.1709 -1.0275 0.1470 -1.0006 -0.8516 0.1956 -0.8781 -0.6424 0.2685 -0.8113 -0.4160 0.3782 -0.8024 -0.1945 0.5231 -0.8164 0.0047 0.7222 -0.8267 0.1506 0.9505 -0.8102 0.2442 1.1873 -0.7567 0.2913 1.4174 -0.6661 0.2967 1.6273 -0.5392 0.2647 1.8067 -0.3815 0.2001 1.9457 -0.1978 0.1100 2.0363 0.0054 0.0018 2.0731 0.2186 -0.1181 2.0547 0.4313 -0.2431 1.9825 0.6338 -0.3655 1.8597 0.8153 -0.4804 1.6936 0.9671 -0.5831 1.4918 1.0804 -0.6706 1.2646 1.1493 -0.7401 1.0224 1.1724 -0.7842 0.7770 1.2031 -0.7783 0.5448 1.2877 -0.7687 0.3387 1.4243 -0.7680 0.1684 1.5976 -0.7228 0.0345 1.7822 -0.6272 -0.0630 1.9599 -0.4856 -0.1266 2.1163 -0.3047 -0.1594 2.2401 -0.0930 -0.1671 2.3201 0.1409 -0.1547 2.3482 0.3863 -0.1243 2.3240 0.6307 -0.0688 2.2534 0.8612))
    ("8_2" 8 0.1999 (1.8624 -0.2704 -1.4852 2.0196 -0.3862 -1.3335 2.1484 -0.4771 -1.1430 2.2398 -0.5410 -0.9224 2.2846 -0.5801 -0.6824 2.2782 -0.5948 -0.4358 2.2248 -0.5802 -0.1948 2.1308 -0.5343 0.0292 2.0008 -0.4582 0.2253 1.8405 -0.3561 0.3834 1.6580 -0.2334 0.4963 1.4601 -0.0986 0.5580 1.2572 0.0426 0.5675 1.0538 0.1815 0.5905 0.8597 0.3095 0.6727 0.7009 0.4523 0.7950 0.5921 0.6344 0.9221 0.4802 0.8322 1.0193 0.3231 1.0080 1.0939 0.1288 1.1528 1.1427 -0.0934 1.2590 1.1642 -0.3324 1.3221 1.1576 -0.5761 1.3407 1.1201 -0.8120 1.3143 1.0511 -1.0285 1.2426 0.9556 -1.2162 1.1248 0.8461 -1.3660 0.9631 0.7342 -1.4729 0.7629 0.6366 -1.5349 0.5312 0.5789 -1.5878 0.2903 0.5910 -1.6965 0.0699 0.6163 -1.8237 -0.1372 0.5738 -1.9228 -0.3393 0.4719 -1.9781 -0.5340 0.3299 -1.9841 -0.7163 0.1632 -1.9376 -0.8821 -0.0142 -1.8416 -1.0249 -0.1918 -1.7004 -1.1392 -0.3595 -1.5198 -1.2208 -0.5072 -1.3077 -1.2674 -0.6254 -1.0735 -1.2807 -0.7034 -0.8283 -1.2657 -0.7307 -0.5858 -1.2381 -0.6943 -0.3597 -1.2410 -0.5954 -0.1302 -1.2924 -0.5211 0.1150 -1.3233 -0.5131 0.3598 -1.3019 -0.5359 0.5903 -1.2174 -0.5644 0.7948 -1.0806 -0.5886 0.9652 -0.9018 -0.5996 1.0963 -0.6921 -0.5984 1.1804 -0.4602 -0.5828 1.2393 -0.2209 -0.5591 1.3430 0.0029 -0.5422 1.4971 0.1960 -0.5454 1.6193 0.4009 -0.6093 1.6847 0.6249 -0.6907 1.6948 0.8580 -0.7726 1.6521 1.0884 -0.8514 1.5566 1.3058 -0.9200 1.4112 1.5009 -0.9632 1.2264 1.6646 -0.9765 1.0159 1.7923 -0.9548 0.7920 1.8797 -0.8969 0.5656 1.9235 -0.8075 0.3455 1.9198 -0.6951 0.1410 1.8675 -0.5663 -0.0384 1.7672 -0.4289 -0.1841 1.6234 -0.2902 -0.2891 1.4430 -0.1576 -0.3481 1.2356 -0.0368 -0.3618 1.0128 0.0702 -0.3682 0.7901 0.1784 -0.3884 0.5906 0.3230 -0.4207 0.4271 0.5057 -0.4557 0.3082 0.7194 -0.5222 0.2449 0.9487 -0.6337 0.2243 1.1683 -0.7863 0.2374 1.3623 -0.9751 0.2736 1.5177 -1.1901 0.3270 1.6275 -1.4223 0.3894 1.6848 -1.6609 0.4540 1.6870 -1.8942 0.5171 1.6347 -2.1107 0.5747 1.5302 -2.3011 0.6194 1.3789 -2.4552 0.6516 1.1883 -2.5665 0.6656 0.9680 -2.6281 0.6641 0.7286 -2.6384 0.6426 0.4825 -2.5971 0.6029 0.2420 -2.5067 0.5456 0.0191 -2.3723 0.4724 -0.1751 -2.1998 0.3877 -0.3306 -2.0005 0.2908 -0.4401 -1.7840 0.1860 -0.4974 -1.5622 0.0768 -0.4991 -1.3500 -0.0382 -0.4458 -1.1614 -0.1575 -0.3395 -1.0125 -0.2844 -0.1885 -0.9235 -0.4276 -0.0083 -0.8801 -0.5959 0.1673 -0.8691 -0.8052 0.2980 -0.8690 -1.0402 0.3744 -0.8657 -1.2866 0.3931 -0.8524 -1.5308 0.3566 -0.8272 -1.7602 0.2680 -0.7856 -1.9632 0.1332 -0.7281 -2.1300 -0.0401 -0.6554 -2.2527 -0.2420 -0.5701 -2.3248 -0.4626 -0.4750 -2.3430 -0.6900 -0.3744 -2.3066 -0.9129 -0.2750 -2.2170 -1.1208 -0.1812 -2.0792 -1.3034 -0.0957 -1.8999 -1.4507 -0.0244 -1.6879 -1.5559 0.0328 -1.4542 -1.6129 0.0751 -1.2107 -1.6174 0.1030 -0.9701 -1.5677 0.1194 -0.7453 -1.4663 0.1219 -0.5475 -1.3180 0.1133 -0.3878 -1.1295 0.1013 -0.2742 -0.9102 0.0950 -0.2152 -0.6703 0.1101 -0.2110 -0.4237 0.1603 -0.2577 -0.1864 0.2065 -0.3609 0.0335 0.2273 -0.4984 0.2384 0.2667 -0.6071 0.4569 0.3380 -0.6720 0.6846 0.4388 -0.6907 0.9096 0.5617 -0.6616 1.1221 0.6993 -0.5843 1.3124 0.8456 -0.4632 1.4707 0.9937 -0.3043 1.5889 1.1387 -0.1172 1.6601 1.2789 0.0856 1.6770 1.4080 0.2930 1.6387 1.5136 0.4984 1.5505 1.5886 0.6936 1.4186 1.6266 0.8713 1.2509 1.6232 1.0238 1.0564 1.5748 1.1455 0.8467 1.4833 1.2304 0.6333 1.3540 1.2738 0.4271 1.1981 1.2727 0.2352 1.0245 1.2250 0.0657 0.8515 1.1265 -0.0800 0.7286 0.9826 -0.2393 0.6260 0.8768 -0.4372 0.5757 0.8130 -0.6701 0.5934 0.7518 -0.9089 0.6614 0.6642 -1.1294 0.7732 0.5567 -1.3219 0.9225 0.4352 -1.4771 1.0988 0.3000 -1.5856 1.2914 0.1557 -1.6419 1.4896 0.0079 -1.6434 1.6826 -0.1371 -1.5902))
    ("8_3" 8 0.2074 (0.9039 1.5221 0.9203 0.8369 1.7071 0.7570 0.7618 1.8481 0.5573 0.6811 1.9383 0.3320 0.5971 1.9729 0.0929 0.5129 1.9507 -0.1476 0.4317 1.8728 -0.3772 0.3573 1.7429 -0.5846 0.2939 1.5676 -0.7597 0.2461 1.3558 -0.8949 0.2175 1.1178 -0.9842 0.2097 0.8652 -1.0234 0.2233 0.6101 -1.0106 0.2454 0.3574 -0.9742 0.2416 0.1037 -0.9424 0.1906 -0.1466 -0.9559 0.1765 -0.3916 -1.0264 0.1416 -0.6079 -1.1579 0.0685 -0.7862 -1.3258 -0.0469 -0.9209 -1.5100 -0.2014 -1.0115 -1.6925 -0.3901 -1.0579 -1.8588 -0.6047 -1.0609 -1.9979 -0.8359 -1.0228 -2.1005 -1.0729 -0.9477 -2.1603 -1.3049 -0.8408 -2.1731 -1.5210 -0.7087 -2.1375 -1.7107 -0.5580 -2.0555 -1.8646 -0.3957 -1.9316 -1.9759 -0.2314 -1.7703 -2.0400 -0.0760 -1.5775 -2.0555 0.0587 -1.3606 -2.0244 0.1604 -1.1281 -1.9546 0.2151 -0.8884 -1.8659 0.2013 -0.6496 -1.8181 0.1383 -0.4066 -1.8066 0.1235 -0.1523 -1.7637 0.1749 0.0943 -1.6735 0.2625 0.3169 -1.5359 0.3681 0.5048 -1.3575 0.4789 0.6506 -1.1466 0.5853 0.7487 -0.9138 0.6803 0.7957 -0.6703 0.7584 0.7907 -0.4280 0.8164 0.7331 -0.1988 0.8546 0.6260 0.0055 0.8734 0.4733 0.1894 0.8672 0.2952 0.3923 0.8384 0.1425 0.6292 0.8155 0.0487 0.8660 0.8593 -0.0362 1.1072 0.9394 -0.0617 1.3448 1.0252 -0.0228 1.5687 1.0986 0.0766 1.7710 1.1479 0.2249 1.9449 1.1638 0.4118 2.0840 1.1425 0.6254 2.1832 1.0827 0.8534 2.2394 0.9859 1.0834 2.2505 0.8554 1.3030 2.2174 0.6975 1.5016 2.1409 0.5202 1.6692 2.0255 0.3314 1.7975 1.8783 0.1387 1.8788 1.7085 -0.0505 1.9073 1.5283 -0.2297 1.8793 1.3516 -0.3940 1.7947 1.1968 -0.5409 1.6541 1.0926 -0.6771 1.4653 1.0464 -0.8419 1.2756 0.9702 -1.0361 1.1290 0.8279 -1.2041 0.9992 0.6442 -1.3252 0.8691 0.4369 -1.3905 0.7343 0.2217 -1.3976 0.5963 0.0122 -1.3474 0.4586 -0.1799 -1.2430 0.3258 -0.3447 -1.0901 0.2037 -0.4748 -0.8969 0.0982 -0.5649 -0.6720 0.0160 -0.6133 -0.4264 -0.0364 -0.6215 -0.1747 -0.0827 -0.6379 0.0682 -0.1619 -0.6734 0.2991 -0.2670 -0.7371 0.5344 -0.3416 -0.8507 0.7630 -0.3523 -1.0119 0.9611 -0.3378 -1.2120 1.1177 -0.3096 -1.4419 1.2242 -0.2752 -1.6900 1.2761 -0.2407 -1.9440 1.2718 -0.2112 -2.1917 1.2115 -0.1902 -2.4209 1.0985 -0.1809 -2.6208 0.9389 -0.1854 -2.7817 0.7411 -0.2045 -2.8956 0.5146 -0.2381 -2.9573 0.2708 -0.2849 -2.9631 0.0218 -0.3430 -2.9135 -0.2201 -0.4097 -2.8106 -0.4426 -0.4824 -2.6598 -0.6347 -0.5583 -2.4691 -0.7869 -0.6352 -2.2480 -0.8908 -0.7109 -2.0080 -0.9406 -0.7838 -1.7620 -0.9342 -0.8535 -1.5235 -0.8704 -0.9202 -1.3074 -0.7511 -0.9869 -1.1286 -0.5842 -1.0608 -1.0062 -0.3820 -1.1576 -0.9242 -0.1857 -1.2995 -0.8287 -0.0435 -1.4886 -0.6854 0.0444 -1.6811 -0.4984 0.0917 -1.8489 -0.2786 0.1065 -1.9788 -0.0374 0.0942 -2.0630 0.2144 0.0625 -2.0945 0.4651 0.0183 -2.0699 0.7024 -0.0343 -1.9902 0.9146 -0.0911 -1.8593 1.0916 -0.1480 -1.6837 1.2248 -0.2015 -1.4720 1.3076 -0.2485 -1.2346 1.3358 -0.2871 -0.9834 1.3084 -0.3168 -0.7308 1.2268 -0.3377 -0.4893 1.0947 -0.3493 -0.2706 0.9181 -0.3509 -0.0856 0.7252 -0.3434 0.0828 0.5561 -0.3186 0.2735 0.4113 -0.2645 0.4777 0.2650 -0.2326 0.6844 0.1174 -0.2811 0.8872 0.0042 -0.3806 1.0938 -0.0627 -0.5180 1.2988 -0.0775 -0.6809 1.4954 -0.0387 -0.8571 1.6767 0.0525 -1.0357 1.8355 0.1924 -1.2055 1.9658 0.3745 -1.3568 2.0625 0.5901 -1.4809 2.1224 0.8285 -1.5709 2.1434 1.0784 -1.6219 2.1248 1.3276 -1.6313 2.0678 1.5636 -1.5980 1.9752 1.7751 -1.5239 1.8519 1.9515 -1.4121 1.7043 2.0843 -1.2674 1.5403 2.1676 -1.0964 1.3695 2.1972 -0.9060 1.2013 2.1725 -0.7044 1.0458 2.0958 -0.4998 0.9130 1.9713 -0.3002 0.8127 1.8075 -0.1123 0.7554 1.6185 0.0597 0.7506 1.4259 0.2150 0.8135 1.2662 0.3763 0.9317 1.1613 0.5780 1.0474 1.0890 0.8157 1.1068 1.0260 1.0634 1.1021 0.9655 1.3035 1.0379))
    ("8_4" 8 0.1972 (0.5364 -0.8700 0.1941 0.4726 -0.6418 0.2533 0.4518 -0.4183 0.3497 0.4529 -0.2256 0.4979 0.4589 -0.0761 0.6907 0.5093 0.0484 0.8951 0.5518 0.2020 1.0802 0.5683 0.3909 1.2343 0.5613 0.6069 1.3481 0.5324 0.8400 1.4150 0.4825 1.0785 1.4323 0.4091 1.3094 1.4019 0.3130 1.5202 1.3245 0.1987 1.6994 1.2043 0.0733 1.8383 1.0473 -0.0516 1.9330 0.8599 -0.1672 1.9803 0.6500 -0.2661 1.9781 0.4267 -0.3372 1.9276 0.1986 -0.3765 1.8314 -0.0224 -0.3853 1.6935 -0.2238 -0.3692 1.5189 -0.3940 -0.3271 1.3176 -0.5258 -0.2622 1.0983 -0.6114 -0.1774 0.8721 -0.6471 -0.0769 0.6500 -0.6309 0.0257 0.4327 -0.5861 0.0891 0.1968 -0.5787 0.1689 -0.0250 -0.6378 0.2358 -0.2304 -0.7520 0.2579 -0.4222 -0.9015 0.2276 -0.5936 -1.0727 0.1458 -0.7393 -1.2508 0.0154 -0.8573 -1.4202 -0.1575 -0.9484 -1.5667 -0.3641 -1.0101 -1.6813 -0.5942 -1.0410 -1.7574 -0.8363 -1.0416 -1.7897 -1.0784 -1.0118 -1.7776 -1.3087 -0.9530 -1.7211 -1.5159 -0.8705 -1.6217 -1.6896 -0.7674 -1.4843 -1.8213 -0.6522 -1.3139 -1.9040 -0.5350 -1.1162 -1.9343 -0.4272 -0.8993 -1.9134 -0.3447 -0.6705 -1.8471 -0.3141 -0.4380 -1.7949 -0.3448 -0.2017 -1.7976 -0.3597 0.0414 -1.7978 -0.3014 0.2783 -1.7653 -0.1946 0.4955 -1.6953 -0.0557 0.6837 -1.5890 0.1023 0.8367 -1.4434 0.2629 0.9492 -1.2665 0.4168 1.0176 -1.0692 0.5595 1.0373 -0.8597 0.6816 1.0081 -0.6476 0.7759 0.9322 -0.4443 0.8394 0.8126 -0.2607 0.8702 0.6544 -0.0718 0.8975 0.5019 0.1403 0.9575 0.3985 0.3390 1.0685 0.3112 0.5051 1.2236 0.2212 0.6805 1.3636 0.1249 0.8846 1.4572 0.0286 1.1068 1.4998 -0.0633 1.3372 1.4902 -0.1438 1.5643 1.4283 -0.2093 1.7758 1.3168 -0.2591 1.9599 1.1603 -0.2944 2.1046 0.9649 -0.3174 2.2066 0.7429 -0.3205 2.2629 0.5062 -0.2999 2.2705 0.2662 -0.2550 2.2294 0.0353 -0.1866 2.1428 -0.1741 -0.0957 2.0171 -0.3501 0.0176 1.8630 -0.4818 0.1539 1.6970 -0.5588 0.3152 1.5545 -0.5762 0.5120 1.4602 -0.6085 0.7348 1.3433 -0.6968 0.9298 1.1851 -0.8020 1.0834 0.9900 -0.8980 1.1942 0.7644 -0.9621 1.2622 0.5235 -0.9906 1.2910 0.2796 -0.9839 1.2804 0.0447 -0.9439 1.2269 -0.1693 -0.8744 1.1317 -0.3521 -0.7729 1.0054 -0.4951 -0.6456 0.8537 -0.5922 -0.5006 0.6828 -0.6385 -0.3450 0.5002 -0.6675 -0.1846 0.3178 -0.7335 -0.0102 0.1600 -0.8391 0.1729 0.0375 -0.9709 0.3642 -0.0366 -1.1466 0.5299 -0.0717 -1.3573 0.6530 -0.0829 -1.5904 0.7255 -0.0782 -1.8338 0.7432 -0.0675 -2.0749 0.7061 -0.0558 -2.3018 0.6164 -0.0450 -2.5033 0.4784 -0.0403 -2.6696 0.2996 -0.0435 -2.7928 0.0889 -0.0537 -2.8669 -0.1428 -0.0748 -2.8877 -0.3847 -0.1017 -2.8550 -0.6239 -0.1388 -2.7694 -0.8487 -0.1813 -2.6361 -1.0477 -0.2292 -2.4618 -1.2110 -0.2800 -2.2558 -1.3303 -0.3349 -2.0284 -1.3996 -0.3911 -1.7910 -1.4151 -0.4462 -1.5560 -1.3761 -0.5004 -1.3360 -1.2847 -0.5538 -1.1433 -1.1444 -0.6073 -0.9894 -0.9634 -0.6638 -0.8853 -0.7528 -0.7301 -0.8415 -0.5304 -0.8195 -0.8380 -0.3264 -0.9541 -0.7996 -0.1646 -1.1321 -0.6991 -0.0309 -1.3099 -0.5474 0.0830 -1.4636 -0.3578 0.1783 -1.5848 -0.1408 0.2616 -1.6594 0.0902 0.3389 -1.6772 0.3220 0.4070 -1.6411 0.5427 0.4622 -1.5524 0.7422 0.4980 -1.4161 0.9088 0.5182 -1.2387 1.0360 0.5181 -1.0302 1.1191 0.4984 -0.8012 1.1540 0.4578 -0.5629 1.1567 0.4149 -0.3221 1.1918 0.4056 -0.0806 1.2652 0.4367 0.1501 1.3787 0.4969 0.3571 1.5483 0.5202 0.5311 1.7390 0.4913 0.6808 1.9320 0.4106 0.8069 2.1138 0.2822 0.9074 2.2713 0.1111 0.9820 2.3948 -0.0940 1.0303 2.4779 -0.3228 1.0510 2.5153 -0.5641 1.0451 2.5040 -0.8062 1.0145 2.4443 -1.0369 0.9610 2.3396 -1.2450 0.8878 2.1938 -1.4199 0.7993 2.0151 -1.5535 0.7000 1.8118 -1.6382 0.5945 1.5939 -1.6711 0.4891 1.3720 -1.6498 0.3891 1.1568 -1.5755 0.3008 0.9574 -1.4529 0.2311 0.7826 -1.2881 0.1870 0.6404 -1.0900 0.1733))
    ("8_5" 8 0.2316 (0.7583 -0.6743 0.1604 0.6544 -0.6189 -0.1040 0.5842 -0.6257 -0.3844 0.5809 -0.6769 -0.6690 0.6446 -0.7314 -0.9461 0.7737 -0.7812 -1.2003 0.9593 -0.8166 -1.4196 1.1891 -0.8295 -1.5952 1.4497 -0.8133 -1.7201 1.7267 -0.7657 -1.7897 2.0053 -0.6880 -1.8023 2.2709 -0.5822 -1.7571 2.5098 -0.4521 -1.6579 2.7095 -0.3042 -1.5095 2.8596 -0.1447 -1.3202 2.9527 0.0189 -1.1002 2.9834 0.1791 -0.8610 2.9498 0.3289 -0.6156 2.8539 0.4615 -0.3768 2.6998 0.5712 -0.1577 2.4957 0.6544 0.0300 2.2512 0.7087 0.1752 1.9783 0.7337 0.2685 1.6908 0.7326 0.3026 1.4037 0.7141 0.2716 1.1332 0.6874 0.1720 0.8948 0.6635 0.0099 0.7004 0.6758 -0.2041 0.5383 0.7579 -0.4293 0.4120 0.8914 -0.6531 0.2508 1.0288 -0.8505 0.0445 1.1223 -1.0308 -0.1965 1.1675 -1.1846 -0.4600 1.1623 -1.3045 -0.7325 1.1069 -1.3852 -1.0013 1.0064 -1.4231 -1.2539 0.8656 -1.4113 -1.4753 0.6913 -1.3450 -1.6530 0.4882 -1.2402 -1.7763 0.2610 -1.1098 -1.8358 0.0168 -0.9664 -1.8230 -0.2369 -0.8282 -1.7387 -0.4979 -0.7381 -1.6668 -0.7772 -0.7156 -1.6628 -1.0623 -0.6702 -1.6767 -1.3224 -0.5444 -1.6777 -1.5446 -0.3589 -1.6547 -1.7199 -0.1298 -1.6023 -1.8423 0.1273 -1.5193 -1.9087 0.3966 -1.4034 -1.9195 0.6616 -1.2518 -1.8771 0.9045 -1.0767 -1.7832 1.1151 -0.8906 -1.6406 1.2850 -0.7040 -1.4553 1.4059 -0.5265 -1.2363 1.4720 -0.3674 -0.9945 1.4799 -0.2348 -0.7423 1.4289 -0.1267 -0.4955 1.3227 0.0135 -0.2605 1.2278 0.1918 -0.0371 1.1830 0.4135 0.1480 1.2020 0.5977 0.3503 1.2938 0.7122 0.5855 1.4175 0.7605 0.8447 1.5368 0.7440 1.1160 1.6362 0.6679 1.3866 1.7056 0.5386 1.6435 1.7382 0.3649 1.8750 1.7296 0.1574 2.0706 1.6796 -0.0721 2.2226 1.5899 -0.3082 2.3246 1.4570 -0.5357 2.3725 1.2845 -0.7424 2.3646 1.0821 -0.9220 2.2993 0.8646 -1.0683 2.1793 0.6455 -1.1743 2.0093 0.4365 -1.2344 1.7981 0.2478 -1.2456 1.5569 0.0881 -1.2062 1.2977 -0.0346 -1.1177 1.0339 -0.1147 -0.9845 0.7799 -0.1557 -0.8438 0.5392 -0.2339 -0.7204 0.3154 -0.3700 -0.6163 0.1234 -0.5600 -0.5432 -0.0230 -0.7981 -0.5421 -0.1483 -1.0590 -0.6095 -0.2634 -1.3158 -0.7425 -0.3699 -1.5498 -0.9297 -0.4724 -1.7453 -1.1596 -0.5700 -1.8917 -1.4196 -0.6616 -1.9800 -1.6956 -0.7455 -2.0053 -1.9729 -0.8189 -1.9663 -2.2373 -0.8794 -1.8651 -2.4750 -0.9250 -1.7063 -2.6738 -0.9542 -1.4979 -2.8232 -0.9661 -1.2502 -2.9157 -0.9613 -0.9759 -2.9458 -0.9413 -0.6887 -2.9124 -0.9073 -0.4031 -2.8169 -0.8620 -0.1336 -2.6637 -0.8094 0.1063 -2.4602 -0.7540 0.3046 -2.2166 -0.7017 0.4520 -1.9443 -0.6589 0.5405 -1.6571 -0.6333 0.5659 -1.3700 -0.6370 0.5299 -1.1007 -0.6872 0.4371 -0.8672 -0.8006 0.3099 -0.6569 -0.9716 0.2084 -0.4839 -1.1908 0.1320 -0.3302 -1.4301 0.0757 -0.1326 -1.6316 0.0112 0.1039 -1.7817 -0.0619 0.3673 -1.8728 -0.1401 0.6442 -1.9008 -0.2199 0.9211 -1.8662 -0.2973 1.1860 -1.7725 -0.3670 1.4248 -1.6181 -0.4209 1.6227 -1.4099 -0.4560 1.7671 -1.1597 -0.4744 1.8526 -0.8837 -0.4930 1.8722 -0.5965 -0.5221 1.8201 -0.3181 -0.5792 1.7290 -0.0738 -0.7039 1.6956 0.1639 -0.8652 1.7104 0.4329 -0.9692 1.7150 0.7211 -0.9950 1.6907 1.0069 -0.9566 1.6336 1.2754 -0.8646 1.5406 1.5140 -0.7294 1.4053 1.7085 -0.5633 1.2305 1.8482 -0.3797 1.0236 1.9282 -0.1937 0.7987 1.9477 -0.0124 0.5703 1.9049 0.1604 0.3508 1.8002 0.3174 0.1517 1.6382 0.4513 -0.0130 1.4339 0.5736 -0.1737 1.2571 0.7371 -0.3536 1.1465 0.9348 -0.4872 1.0742 1.1802 -0.5380 0.9964 1.4541 -0.5219 0.8916 1.7235 -0.4500 0.7570 1.9694 -0.3308 0.5937 2.1766 -0.1744 0.4078 2.3339 0.0094 0.2075 2.4337 0.2115 0.0038 2.4721 0.4227 -0.1927 2.4479 0.6268 -0.3782 2.3600 0.8048 -0.5509 2.2107 0.9428 -0.7048 2.0081 1.0383 -0.8282 1.7642 1.0926 -0.9112 1.4923 1.1051 -0.9482 1.2054 1.0749 -0.9371 0.9177 1.0028 -0.8789 0.6434 0.8914 -0.7773 0.3962))
    ("8_6" 8 0.2106 (1.7576 1.3475 -0.7631 1.6309 1.5503 -0.8761 1.4578 1.7334 -0.9568 1.2474 1.8877 -1.0006 1.0105 2.0053 -1.0056 0.7590 2.0800 -0.9716 0.5060 2.1084 -0.8997 0.2638 2.0882 -0.7953 0.0428 2.0207 -0.6664 -0.1469 1.9040 -0.5237 -0.2927 1.7417 -0.3742 -0.3845 1.5490 -0.2180 -0.4178 1.3447 -0.0533 -0.3902 1.1423 0.1148 -0.3052 0.9437 0.2674 -0.1615 0.7857 0.4222 0.0146 0.7110 0.6044 0.2123 0.6765 0.7769 0.4317 0.6856 0.9244 0.6588 0.7456 1.0462 0.8893 0.8237 1.1512 1.1390 0.8684 1.2264 1.4010 0.8694 1.2628 1.6620 0.8262 1.2587 1.9085 0.7411 1.2146 2.1280 0.6181 1.1330 2.3100 0.4663 1.0153 2.4445 0.2923 0.8684 2.5253 0.1067 0.6981 2.5478 -0.0829 0.5149 2.5109 -0.2650 0.3267 2.4166 -0.4313 0.1438 2.2687 -0.5795 -0.0179 2.0749 -0.7051 -0.1468 1.8451 -0.8062 -0.2300 1.5950 -0.8886 -0.2520 1.3538 -0.9826 -0.1998 1.1398 -1.1299 -0.1522 0.9174 -1.2695 -0.1822 0.6805 -1.3614 -0.2548 0.4315 -1.3847 -0.3405 0.1832 -1.3438 -0.4221 -0.0529 -1.2470 -0.4922 -0.2637 -1.0988 -0.5517 -0.4391 -0.9052 -0.5937 -0.5684 -0.6760 -0.6208 -0.6496 -0.4243 -0.6221 -0.6949 -0.1666 -0.5811 -0.7893 0.0735 -0.5245 -0.9281 0.2975 -0.5178 -1.1118 0.4841 -0.5558 -1.3311 0.6228 -0.6064 -1.5771 0.7052 -0.6581 -1.8367 0.7288 -0.7033 -2.0966 0.6935 -0.7378 -2.3438 0.6011 -0.7557 -2.5661 0.4577 -0.7534 -2.7518 0.2706 -0.7321 -2.8922 0.0505 -0.6893 -2.9812 -0.1898 -0.6234 -3.0149 -0.4378 -0.5379 -2.9905 -0.6810 -0.4366 -2.9109 -0.9065 -0.3235 -2.7788 -1.1024 -0.2045 -2.6011 -1.2592 -0.0869 -2.3884 -1.3681 0.0266 -2.1512 -1.4231 0.1298 -1.9022 -1.4211 0.2193 -1.6561 -1.3609 0.2952 -1.4261 -1.2444 0.3544 -1.2267 -1.0766 0.3999 -1.0732 -0.8652 0.4404 -0.9806 -0.6215 0.4844 -0.9537 -0.3673 0.5516 -0.9590 -0.1313 0.6708 -1.0024 0.0768 0.8283 -1.0429 0.2744 0.9996 -1.0389 0.4973 1.1420 -0.9897 0.7346 1.2481 -0.8982 0.9745 1.3120 -0.7689 1.2045 1.3306 -0.6094 1.4139 1.3038 -0.4263 1.5923 1.2354 -0.2254 1.7298 1.1318 -0.0128 1.8164 1.0004 0.1974 1.8486 0.8430 0.3865 1.8279 0.6593 0.5489 1.7551 0.4636 0.6769 1.6259 0.2719 0.7496 1.4571 0.0816 0.7593 1.2773 -0.1120 0.7004 1.1149 -0.3121 0.6014 0.9998 -0.5287 0.4665 0.9323 -0.7461 0.2874 0.8635 -0.9283 0.1081 0.7676 -1.0983 -0.0711 0.6714 -1.2684 -0.2510 0.5746 -1.4373 -0.4495 0.4654 -1.5740 -0.6674 0.3411 -1.6580 -0.8922 0.2045 -1.6865 -1.1139 0.0637 -1.6549 -1.3228 -0.0714 -1.5648 -1.5081 -0.1971 -1.4238 -1.6596 -0.3088 -1.2380 -1.7661 -0.3977 -1.0129 -1.8236 -0.4477 -0.7599 -1.8439 -0.4345 -0.4965 -1.8820 -0.3490 -0.2499 -1.9789 -0.2673 -0.0180 -2.0752 -0.2582 0.2276 -2.1208 -0.3019 0.4843 -2.1088 -0.3741 0.7384 -2.0395 -0.4623 0.9780 -1.9169 -0.5573 1.1923 -1.7453 -0.6450 1.3735 -1.5310 -0.7109 1.5138 -1.2869 -0.7528 1.6068 -1.0263 -0.7763 1.6464 -0.7624 -0.7809 1.6298 -0.5084 -0.7683 1.5569 -0.2774 -0.7399 1.4312 -0.0810 -0.6953 1.2596 0.0707 -0.6353 1.0513 0.1700 -0.5649 0.8165 0.2225 -0.4875 0.5685 0.2697 -0.4070 0.3204 0.3176 -0.2969 0.0843 0.4026 -0.2165 -0.1525 0.4785 -0.1973 -0.4042 0.5431 -0.2527 -0.6547 0.6240 -0.3616 -0.8818 0.7213 -0.5178 -1.0717 0.8368 -0.7086 -1.2140 0.9660 -0.9218 -1.3025 1.1045 -1.1452 -1.3318 1.2478 -1.3654 -1.3009 1.3912 -1.5691 -1.2119 1.5284 -1.7456 -1.0704 1.6554 -1.8839 -0.8841 1.7661 -1.9772 -0.6627 1.8541 -2.0205 -0.4170 1.9176 -2.0104 -0.1603 1.9514 -1.9484 0.0946 1.9548 -1.8366 0.3343 1.9277 -1.6810 0.5466 1.8736 -1.4889 0.7203 1.7971 -1.2688 0.8454 1.7064 -1.0303 0.9155 1.6079 -0.7851 0.9263 1.5102 -0.5446 0.8756 1.4276 -0.3181 0.7668 1.3798 -0.1156 0.6039 1.3912 0.0652 0.4114 1.4609 0.2423 0.2278 1.5827 0.4000 0.0534 1.7155 0.5529 -0.1176 1.8103 0.7281 -0.2917 1.8497 0.9255 -0.4633 1.8319 1.1357 -0.6231))
    ("8_7" 8 0.1988 (1.0304 0.7959 -0.5610 0.8584 0.7619 -0.3846 0.7031 0.6929 -0.2022 0.5491 0.6235 -0.0189 0.4100 0.5804 0.1828 0.3006 0.5806 0.4061 0.2322 0.6388 0.6379 0.2213 0.7066 0.8770 0.2668 0.7795 1.1104 0.3679 0.8483 1.3270 0.5183 0.9054 1.5166 0.7092 0.9444 1.6713 0.9300 0.9595 1.7849 1.1695 0.9504 1.8518 1.4150 0.9153 1.8702 1.6541 0.8536 1.8396 1.8733 0.7641 1.7635 2.0620 0.6535 1.6449 2.2116 0.5319 1.4877 2.3150 0.4071 1.2990 2.3666 0.2843 1.0889 2.3643 0.1714 0.8672 2.3081 0.0733 0.6456 2.2010 -0.0040 0.4348 2.0478 -0.0588 0.2466 1.8562 -0.0893 0.0910 1.6406 -0.1142 -0.0313 1.4459 -0.1714 -0.1752 1.2917 -0.2653 -0.3459 1.1895 -0.3921 -0.5339 1.1271 -0.5408 -0.7238 1.0336 -0.6859 -0.9030 0.8923 -0.8062 -1.0686 0.7088 -0.8976 -1.2096 0.4927 -0.9566 -1.3178 0.2550 -0.9821 -1.3865 0.0080 -0.9713 -1.4140 -0.2357 -0.9240 -1.3985 -0.4618 -0.8390 -1.3398 -0.6577 -0.7151 -1.2491 -0.8156 -0.5527 -1.1463 -0.9225 -0.3528 -1.0445 -0.9692 -0.1190 -0.9774 -1.0062 0.1272 -0.9753 -1.0952 0.3566 -1.0094 -1.2427 0.5536 -1.0443 -1.4332 0.7124 -1.0630 -1.6537 0.8275 -1.0570 -1.8898 0.8966 -1.0204 -2.1281 0.9187 -0.9524 -2.3562 0.8937 -0.8563 -2.5610 0.8254 -0.7328 -2.7318 0.7187 -0.5867 -2.8603 0.5789 -0.4260 -2.9388 0.4143 -0.2568 -2.9641 0.2321 -0.0894 -2.9343 0.0434 0.0700 -2.8507 -0.1431 0.2119 -2.7179 -0.3161 0.3316 -2.5426 -0.4681 0.4211 -2.3333 -0.5896 0.4789 -2.1001 -0.6729 0.5031 -1.8548 -0.7127 0.4933 -1.6094 -0.7042 0.4535 -1.3762 -0.6459 0.3897 -1.1676 -0.5385 0.3072 -0.9942 -0.3846 0.2170 -0.8658 -0.1860 0.1415 -0.7756 0.0443 0.1125 -0.7343 0.2876 0.0839 -0.7403 0.5325 0.0385 -0.7101 0.7772 0.0054 -0.6288 1.0120 -0.0069 -0.5017 1.2255 0.0043 -0.3348 1.4068 0.0384 -0.1370 1.5469 0.0943 0.0815 1.6388 0.1699 0.3105 1.6784 0.2588 0.5379 1.6639 0.3587 0.7540 1.5967 0.4619 0.9504 1.4774 0.5571 1.1155 1.3095 0.6371 1.2398 1.1028 0.6978 1.3130 0.8706 0.7490 1.3293 0.6292 0.8064 1.2845 0.4031 0.8989 1.2535 0.2022 1.0422 1.2419 0.0297 1.2215 1.2104 -0.1547 1.3854 1.1446 -0.3596 1.5102 1.0475 -0.5744 1.5896 0.9249 -0.7889 1.6191 0.7847 -0.9933 1.5973 0.6349 -1.1796 1.5281 0.4847 -1.3399 1.4114 0.3374 -1.4612 1.2519 0.2034 -1.5368 1.0566 0.0883 -1.5610 0.8374 -0.0033 -1.5338 0.6078 -0.0751 -1.4556 0.3827 -0.1174 -1.3358 0.1687 -0.1255 -1.1785 -0.0238 -0.1002 -0.9904 -0.1847 -0.0425 -0.7806 -0.3052 0.0344 -0.5590 -0.3891 0.0639 -0.3391 -0.5012 0.0945 -0.1534 -0.6620 0.1250 -0.0159 -0.8670 0.1132 0.0816 -1.0954 0.0518 0.1412 -1.3289 -0.0580 0.1679 -1.5504 -0.2125 0.1659 -1.7454 -0.4042 0.1430 -1.9022 -0.6247 0.1070 -2.0117 -0.8627 0.0628 -2.0688 -1.1069 0.0151 -2.0699 -1.3447 -0.0340 -2.0158 -1.5643 -0.0812 -1.9089 -1.7547 -0.1250 -1.7550 -1.9064 -0.1622 -1.5614 -2.0114 -0.1882 -1.3373 -2.0653 -0.1971 -1.0947 -2.0674 -0.1804 -0.8465 -2.0198 -0.1297 -0.6078 -1.9357 -0.0272 -0.3982 -1.8700 0.1327 -0.2196 -1.8561 0.2792 -0.0199 -1.8314 0.3592 0.2141 -1.7706 0.3891 0.4532 -1.6635 0.3814 0.6776 -1.5172 0.3424 0.8750 -1.3384 0.2770 1.0351 -1.1342 0.1920 1.1490 -0.9150 0.0923 1.2116 -0.6922 -0.0180 1.2200 -0.4789 -0.1379 1.1751 -0.2831 -0.2593 1.0806 -0.0881 -0.3681 0.9704 0.1175 -0.4417 0.8506 0.3283 -0.4854 0.7250 0.5355 -0.5615 0.6107 0.7232 -0.7045 0.5328 0.8925 -0.8816 0.4877 1.0715 -1.0394 0.4172 1.2655 -1.1551 0.3130 1.4646 -1.2230 0.1802 1.6583 -1.2398 0.0250 1.8370 -1.2046 -0.1444 1.9915 -1.1215 -0.3209 2.1150 -0.9972 -0.4975 2.1981 -0.8321 -0.6638 2.2338 -0.6320 -0.8070 2.2240 -0.4118 -0.9224 2.1730 -0.1834 -1.0070 2.0798 0.0418 -1.0570 1.9506 0.2541 -1.0667 1.7909 0.4424 -1.0359 1.6098 0.5976 -0.9652 1.4163 0.7118 -0.8585 1.2196 0.7789 -0.7217))
    ("8_8" 8 0.2157 (2.3138 -0.6299 -0.7594 2.2582 -0.6358 -0.4934 2.1482 -0.6193 -0.2454 1.9888 -0.5849 -0.0280 1.7880 -0.5327 0.1476 1.5558 -0.4660 0.2721 1.3067 -0.3897 0.3511 1.0722 -0.3173 0.4679 0.8702 -0.2564 0.6390 0.7173 -0.1613 0.8428 0.6147 -0.0439 1.0655 0.5374 0.0840 1.2932 0.4603 0.2117 1.5211 0.3684 0.3558 1.7325 0.2471 0.5319 1.9002 0.1025 0.7309 2.0157 -0.0582 0.9424 2.0732 -0.2268 1.1556 2.0708 -0.3941 1.3612 2.0102 -0.5533 1.5498 1.8964 -0.7028 1.7047 1.7305 -0.8335 1.8177 1.5208 -0.9373 1.8821 1.2781 -1.0065 1.8932 1.0156 -1.0356 1.8528 0.7484 -1.0185 1.7750 0.4885 -0.9503 1.6721 0.2464 -0.8214 1.5596 0.0356 -0.6220 1.4793 -0.1292 -0.4156 1.4621 -0.3046 -0.2194 1.5086 -0.4871 -0.0083 1.5540 -0.6522 0.2153 1.5408 -0.8061 0.4443 1.4729 -0.9358 0.6693 1.3528 -1.0298 0.8799 1.1895 -1.0825 1.0625 0.9885 -1.0927 1.2017 0.7575 -1.0600 1.2875 0.5082 -0.9938 1.3153 0.2485 -0.9187 1.2749 -0.0111 -0.8509 1.1745 -0.2634 -0.8463 1.1256 -0.5273 -0.8889 1.1190 -0.7893 -0.9623 1.0787 -1.0519 -1.0195 0.9866 -1.3064 -1.0446 0.8483 -1.5401 -1.0350 0.6713 -1.7415 -0.9901 0.4647 -1.8999 -0.9122 0.2396 -2.0082 -0.8051 0.0043 -2.0612 -0.6796 -0.2257 -2.0566 -0.5350 -0.4364 -1.9904 -0.3769 -0.6221 -1.8619 -0.2257 -0.7875 -1.6818 -0.1076 -0.9415 -1.4635 -0.0620 -1.1314 -1.2699 -0.0671 -1.3554 -1.1208 -0.0328 -1.5489 -0.9659 0.0777 -1.6904 -0.7912 0.2304 -1.7757 -0.5995 0.4031 -1.7988 -0.3913 0.5761 -1.7608 -0.1721 0.7322 -1.6669 0.0483 0.8605 -1.5219 0.2560 0.9591 -1.3321 0.4389 1.0253 -1.1061 0.5867 1.0564 -0.8559 0.6926 1.0494 -0.6004 0.7632 0.9919 -0.3616 0.8677 0.9153 -0.1490 1.0322 0.8812 0.0025 1.2572 0.8700 0.1096 1.5018 0.8198 0.1587 1.7563 0.7384 0.1511 2.0029 0.6245 0.0927 2.2257 0.4803 -0.0084 2.4115 0.3096 -0.1432 2.5501 0.1186 -0.3043 2.6352 -0.0832 -0.4804 2.6616 -0.2885 -0.6565 2.6249 -0.4922 -0.8218 2.5264 -0.6841 -0.9711 2.3728 -0.8514 -1.1043 2.1739 -0.9801 -1.2152 1.9403 -1.0639 -1.2965 1.6833 -1.0990 -1.3453 1.4165 -1.0828 -1.3589 1.1533 -1.0162 -1.3340 0.9067 -0.9048 -1.2712 0.6891 -0.7545 -1.1738 0.5110 -0.5736 -1.0653 0.3489 -0.3835 -0.9567 0.1867 -0.1935 -0.8363 0.0275 -0.0087 -0.6990 -0.1207 0.1736 -0.6146 -0.2733 0.3820 -0.5971 -0.4292 0.6036 -0.6423 -0.6072 0.8039 -0.7372 -0.8043 0.9650 -0.8699 -1.0140 1.0758 -1.0276 -1.2289 1.1288 -1.1966 -1.4416 1.1201 -1.3662 -1.6424 1.0511 -1.5245 -1.8236 0.9247 -1.6616 -1.9772 0.7473 -1.7716 -2.0951 0.5285 -1.8464 -2.1716 0.2787 -1.8815 -2.2046 0.0112 -1.8731 -2.1932 -0.2602 -1.8217 -2.1386 -0.5214 -1.7266 -2.0466 -0.7588 -1.5946 -1.9213 -0.9606 -1.4310 -1.7697 -1.1160 -1.2437 -1.6012 -1.2179 -1.0413 -1.4248 -1.2601 -0.8303 -1.2545 -1.2408 -0.6188 -1.1034 -1.1618 -0.4177 -0.9804 -1.0266 -0.2324 -0.8977 -0.8458 -0.0713 -0.8643 -0.6296 0.0669 -0.8927 -0.3976 0.1961 -0.9878 -0.1783 0.3039 -1.1370 0.0218 0.4180 -1.2966 0.2100 0.5609 -1.4057 0.4138 0.7245 -1.4571 0.6247 0.9001 -1.4482 0.8319 1.0791 -1.3795 1.0246 1.2519 -1.2544 1.1931 1.4095 -1.0796 1.3289 1.5426 -0.8636 1.4263 1.6472 -0.6179 1.4772 1.7243 -0.3574 1.4739 1.7678 -0.0949 1.4182 1.7697 0.1580 1.3186 1.7259 0.3894 1.1831 1.6342 0.5889 1.0229 1.5047 0.7443 0.8413 1.3462 0.8471 0.6460 1.1685 0.8916 0.4452 0.9799 0.8757 0.2501 0.7825 0.8025 0.0787 0.5698 0.6832 -0.0411 0.4013 0.5277 -0.1873 0.2548 0.4129 -0.3843 0.1511 0.3500 -0.6277 0.1059 0.2946 -0.8897 0.1265 0.2368 -1.1544 0.2096 0.1785 -1.4065 0.3506 0.1173 -1.6305 0.5395 0.0500 -1.8140 0.7641 -0.0254 -1.9472 1.0118 -0.1073 -2.0233 1.2692 -0.1931 -2.0387 1.5234 -0.2782 -1.9933 1.7620 -0.3569 -1.8897 1.9725 -0.4270 -1.7327 2.1402 -0.4936 -1.5295 2.2555 -0.5540 -1.2909 2.3132 -0.6025 -1.0298))
    ("8_9" 8 0.1985 (0.3001 0.5662 -0.0538 0.3202 0.7710 -0.1941 0.3529 1.0024 -0.2801 0.4117 1.2426 -0.3110 0.4977 1.4755 -0.2905 0.6124 1.6866 -0.2243 0.7545 1.8637 -0.1216 0.9185 1.9974 0.0098 1.0972 2.0810 0.1621 1.2816 2.1104 0.3271 1.4640 2.0836 0.4948 1.6343 2.0019 0.6573 1.7856 1.8699 0.8049 1.9095 1.6935 0.9300 1.9971 1.4824 1.0293 2.0466 1.2471 1.0948 2.0556 0.9998 1.1234 2.0231 0.7529 1.1135 1.9530 0.5189 1.0641 1.8510 0.3096 0.9754 1.7246 0.1357 0.8493 1.5825 0.0066 0.6906 1.4388 -0.0716 0.5027 1.3162 -0.0958 0.2875 1.2440 -0.0852 0.0494 1.2259 -0.0954 -0.1989 1.2597 -0.1204 -0.4446 1.3065 -0.1511 -0.6880 1.3104 -0.1915 -0.9338 1.2595 -0.2420 -1.1725 1.1562 -0.2999 -1.3917 1.0060 -0.3626 -1.5804 0.8169 -0.4286 -1.7288 0.6003 -0.4966 -1.8317 0.3672 -0.5659 -1.8863 0.1273 -0.6331 -1.8847 -0.1074 -0.6898 -1.8236 -0.3232 -0.7325 -1.7067 -0.5084 -0.7569 -1.5418 -0.6572 -0.7543 -1.3420 -0.7651 -0.7304 -1.1185 -0.8240 -0.6915 -0.8795 -0.8301 -0.6363 -0.6366 -0.7824 -0.5681 -0.4017 -0.6932 -0.4945 -0.1805 -0.6580 -0.4110 0.0510 -0.6624 -0.3693 0.2955 -0.7170 -0.3698 0.5386 -0.8252 -0.3841 0.7625 -0.9832 -0.4027 0.9543 -1.1812 -0.4197 1.1047 -1.4083 -0.4318 1.2063 -1.6529 -0.4340 1.2542 -1.9017 -0.4226 1.2471 -2.1419 -0.3956 1.1865 -2.3613 -0.3536 1.0762 -2.5487 -0.2963 0.9222 -2.6947 -0.2264 0.7328 -2.7912 -0.1460 0.5176 -2.8339 -0.0594 0.2879 -2.8200 0.0269 0.0545 -2.7506 0.1077 -0.1708 -2.6293 0.1812 -0.3757 -2.4622 0.2462 -0.5487 -2.2579 0.3007 -0.6805 -2.0274 0.3451 -0.7640 -1.7825 0.3811 -0.7924 -1.5374 0.4134 -0.7616 -1.3070 0.4483 -0.6737 -1.1083 0.4928 -0.5304 -0.9516 0.5734 -0.3545 -0.8359 0.6890 -0.1666 -0.7681 0.8280 0.0290 -0.6896 0.9715 0.2170 -0.5600 1.0969 0.3890 -0.3870 1.1960 0.5384 -0.1788 1.2615 0.6587 0.0540 1.2912 0.7424 0.2992 1.2835 0.7863 0.5443 1.2395 0.7861 0.7782 1.1695 0.7364 0.9896 1.0888 0.6323 1.1657 1.0207 0.4708 1.3321 1.0083 0.2859 1.5380 0.9824 0.1490 1.7504 0.9002 0.0482 1.9455 0.7658 -0.0288 2.1094 0.5870 -0.0860 2.2322 0.3735 -0.1241 2.3069 0.1367 -0.1451 2.3285 -0.1114 -0.1524 2.2958 -0.3584 -0.1466 2.2088 -0.5914 -0.1312 2.0725 -0.7983 -0.1047 1.8948 -0.9688 -0.0666 1.6849 -1.0944 -0.0191 1.4532 -1.1683 0.0351 1.2120 -1.1871 0.0949 0.9740 -1.1501 0.1591 0.7385 -1.0855 0.2095 0.4928 -1.0692 0.2477 0.2518 -1.1230 0.2791 0.0317 -1.2325 0.3200 -0.1804 -1.3605 0.3481 -0.4152 -1.4426 0.3637 -0.6626 -1.4723 0.3628 -0.9101 -1.4461 0.3511 -1.1451 -1.3664 0.3279 -1.3555 -1.2364 0.2972 -1.5323 -1.0650 0.2590 -1.6642 -0.8584 0.2142 -1.7373 -0.6245 0.1707 -1.7580 -0.3769 0.1522 -1.7371 -0.1327 0.1918 -1.7415 0.0990 0.2827 -1.7933 0.3379 0.3273 -1.8405 0.5810 0.3015 -1.8617 0.8156 0.2203 -1.8515 1.0319 0.0971 -1.7966 1.2213 -0.0550 -1.6967 1.3767 -0.2223 -1.5636 1.4901 -0.3998 -1.4026 1.5551 -0.5787 -1.2209 1.5683 -0.7486 -1.0261 1.5302 -0.8993 -0.8282 1.4429 -1.0231 -0.6403 1.3090 -1.1171 -0.4725 1.1348 -1.1773 -0.3338 0.9291 -1.2010 -0.2308 0.7027 -1.1866 -0.1503 0.4692 -1.1501 -0.0585 0.2452 -1.0895 0.0458 0.0377 -0.9985 0.1495 -0.1576 -0.8829 0.2300 -0.3767 -0.7961 0.2833 -0.6193 -0.7816 0.3249 -0.8617 -0.8228 0.3495 -1.1087 -0.8454 0.3772 -1.3541 -0.8122 0.4074 -1.5853 -0.7243 0.4383 -1.7907 -0.5866 0.4695 -1.9601 -0.4065 0.5058 -2.0873 -0.1953 0.5505 -2.1645 0.0374 0.5942 -2.1819 0.2819 0.6285 -2.1382 0.5248 0.6442 -2.0408 0.7536 0.6418 -1.8993 0.9588 0.6285 -1.7183 1.1295 0.6074 -1.5042 1.2553 0.5809 -1.2679 1.3299 0.5460 -1.0220 1.3498 0.5046 -0.7789 1.3139 0.4591 -0.5510 1.2240 0.4113 -0.3500 1.0847 0.3630 -0.1732 0.9151 0.3147 0.0027 0.7446 0.2725 0.1664 0.5617 0.2388 0.2764 0.3406 0.2533 0.3985 0.1246))
    ("8_10" 8 0.2021 (1.0775 0.0837 -1.0697 0.9687 -0.1178 -0.9567 0.8436 -0.2797 -0.8043 0.7611 -0.4294 -0.6144 0.7108 -0.6216 -0.4546 0.7034 -0.8530 -0.3493 0.7648 -1.0829 -0.2566 0.8810 -1.2873 -0.1571 1.0473 -1.4558 -0.0616 1.2510 -1.5767 0.0336 1.4788 -1.6433 0.1279 1.7163 -1.6524 0.2211 1.9504 -1.6045 0.3113 2.1682 -1.5019 0.3964 2.3554 -1.3488 0.4783 2.5010 -1.1533 0.5541 2.5984 -0.9261 0.6183 2.6463 -0.6788 0.6604 2.6433 -0.4240 0.6756 2.5897 -0.1746 0.6629 2.4881 0.0564 0.6235 2.3429 0.2569 0.5609 2.1606 0.4165 0.4803 1.9505 0.5269 0.3860 1.7243 0.5825 0.2814 1.4932 0.5976 0.1727 1.2620 0.6110 0.0638 1.0301 0.6236 -0.0438 0.7890 0.6273 -0.1291 0.5666 0.6565 -0.2497 0.3774 0.7277 -0.4043 0.2107 0.8619 -0.5437 0.0761 1.0391 -0.6691 -0.0546 1.2380 -0.7617 -0.2300 1.4066 -0.8392 -0.4427 1.5332 -0.9020 -0.6817 1.6114 -0.9465 -0.9347 1.6378 -0.9689 -1.1887 1.6109 -0.9681 -1.4305 1.5330 -0.9423 -1.6476 1.4074 -0.8943 -1.8296 1.2415 -0.8267 -1.9659 1.0455 -0.7363 -2.0490 0.8281 -0.6311 -2.0761 0.5961 -0.5282 -2.0442 0.3596 -0.4374 -1.9572 0.1287 -0.3719 -1.8216 -0.0864 -0.3545 -1.6773 -0.2887 -0.4113 -1.5847 -0.5161 -0.4800 -1.5018 -0.7573 -0.4734 -1.3997 -0.9822 -0.4088 -1.2600 -1.1698 -0.3069 -1.0850 -1.3099 -0.1845 -0.8881 -1.4003 -0.0494 -0.6808 -1.4340 0.0959 -0.4735 -1.4096 0.2430 -0.2783 -1.3282 0.3862 -0.1002 -1.1945 0.5111 0.0530 -1.0158 0.6102 0.1824 -0.8031 0.6652 0.2927 -0.5729 0.6584 0.3993 -0.3408 0.6624 0.5137 -0.1193 0.7182 0.6308 0.0668 0.8467 0.7014 0.2505 1.0088 0.7056 0.4369 1.1832 0.6491 0.6253 1.3459 0.5400 0.8128 1.4807 0.3876 0.9928 1.5786 0.1971 1.1522 1.6380 -0.0212 1.2834 1.6554 -0.2539 1.3833 1.6228 -0.4839 1.4550 1.5380 -0.6979 1.4962 1.4049 -0.8845 1.5055 1.2310 -1.0334 1.4839 1.0246 -1.1401 1.4265 0.7998 -1.2014 1.3361 0.5690 -1.2144 1.2151 0.3444 -1.1759 1.0737 0.1354 -1.0882 0.9188 -0.0478 -0.9993 0.7697 -0.2352 -0.9567 0.6413 -0.4517 -0.9542 0.5482 -0.6893 -1.0181 0.4715 -0.9240 -1.1425 0.3912 -1.1318 -1.3133 0.2984 -1.2974 -1.5131 0.1897 -1.4135 -1.7289 0.0679 -1.4749 -1.9467 -0.0654 -1.4786 -2.1529 -0.2064 -1.4257 -2.3367 -0.3488 -1.3201 -2.4874 -0.4862 -1.1664 -2.5962 -0.6131 -0.9734 -2.6579 -0.7229 -0.7512 -2.6689 -0.8094 -0.5112 -2.6291 -0.8690 -0.2661 -2.5394 -0.8996 -0.0290 -2.4050 -0.8993 0.1881 -2.2317 -0.8703 0.3734 -2.0282 -0.8137 0.5170 -1.8042 -0.7350 0.6110 -1.5685 -0.6444 0.6486 -1.3329 -0.5484 0.6268 -1.1096 -0.4544 0.5461 -0.9074 -0.3754 0.4119 -0.7380 -0.3132 0.2311 -0.5961 -0.3138 0.0204 -0.4812 -0.3634 -0.2016 -0.4170 -0.4395 -0.4369 -0.3901 -0.5526 -0.6642 -0.3299 -0.6912 -0.8701 -0.2160 -0.8267 -1.0541 -0.0542 -0.9520 -1.2069 0.1471 -1.0602 -1.3207 0.3771 -1.1470 -1.3898 0.6243 -1.2071 -1.4127 0.8765 -1.2405 -1.3892 1.1227 -1.2371 -1.3220 1.3493 -1.1950 -1.2122 1.5435 -1.1184 -1.0651 1.6914 -1.0111 -0.8870 1.7858 -0.8841 -0.6865 1.8278 -0.7553 -0.4700 1.8140 -0.6355 -0.2449 1.7427 -0.5482 -0.0163 1.6269 -0.5336 0.2102 1.5484 -0.5654 0.4508 1.5068 -0.6430 0.6905 1.4372 -0.7247 0.9222 1.3228 -0.7731 1.1454 1.1702 -0.7833 1.3499 0.9871 -0.7537 1.5254 0.7812 -0.6902 1.6624 0.5593 -0.5983 1.7489 0.3315 -0.4865 1.7771 0.1132 -0.3572 1.7485 -0.0802 -0.2098 1.6704 -0.2380 -0.0494 1.5496 -0.3519 0.1175 1.3935 -0.4136 0.2845 1.2104 -0.4165 0.4482 1.0146 -0.3588 0.6007 0.8185 -0.2371 0.7688 0.6707 -0.1327 0.9823 0.5782 -0.0313 1.2102 0.5240 0.1074 1.4098 0.4458 0.2686 1.5709 0.3305 0.4436 1.6851 0.1837 0.6214 1.7477 0.0114 0.7890 1.7565 -0.1810 0.9303 1.7117 -0.3888 1.0405 1.6161 -0.5984 1.1231 1.4723 -0.7926 1.1827 1.2842 -0.9547 1.2181 1.0620 -1.0752 1.2277 0.8173 -1.1476 1.2099 0.5634 -1.1687 1.1593 0.3146 -1.1420))
    ("8_11" 8 0.1903 (1.4600 1.7515 0.6812 1.6771 1.6550 0.6453 1.8655 1.5148 0.5940 2.0159 1.3380 0.5314 2.1199 1.1335 0.4598 2.1719 0.9136 0.3781 2.1686 0.6920 0.2850 2.1112 0.4780 0.1919 2.0032 0.2821 0.1039 1.8495 0.1133 0.0287 1.6582 -0.0196 -0.0305 1.4391 -0.1094 -0.0718 1.2061 -0.1590 -0.1064 0.9874 -0.2364 -0.1684 0.8028 -0.3667 -0.2493 0.6471 -0.5408 -0.3062 0.5317 -0.7461 -0.3545 0.4344 -0.9613 -0.4017 0.3163 -1.1681 -0.4349 0.1611 -1.3517 -0.4370 -0.0252 -1.5016 -0.4134 -0.2342 -1.6093 -0.3634 -0.4526 -1.6715 -0.2847 -0.6712 -1.6837 -0.1854 -0.8774 -1.6465 -0.0675 -1.0630 -1.5612 0.0592 -1.2145 -1.4285 0.1900 -1.3141 -1.2569 0.3251 -1.3586 -1.0772 0.4780 -1.3543 -0.9328 0.6698 -1.3901 -0.8220 0.8795 -1.4789 -0.6776 1.0495 -1.5805 -0.4961 1.1697 -1.6748 -0.2866 1.2400 -1.7503 -0.0595 1.2624 -1.7933 0.1759 1.2398 -1.7938 0.4084 1.1790 -1.7593 0.6251 1.0809 -1.6939 0.8144 0.9479 -1.5989 0.9666 0.7880 -1.4802 1.0736 0.6085 -1.3441 1.1298 0.4185 -1.1963 1.1326 0.2289 -1.0445 1.0822 0.0496 -0.8979 0.9806 -0.1116 -0.7632 0.8347 -0.2474 -0.6324 0.6772 -0.3743 -0.4822 0.5203 -0.4779 -0.3167 0.3636 -0.5555 -0.1722 0.2039 -0.6622 -0.0847 0.0439 -0.8176 -0.0207 -0.0798 -1.0132 0.0535 -0.1404 -1.2333 0.1448 -0.1369 -1.4554 0.2567 -0.0806 -1.6605 0.3888 0.0182 -1.8353 0.5367 0.1508 -1.9707 0.6957 0.3072 -2.0603 0.8635 0.4756 -2.0955 1.0338 0.6439 -2.0747 1.1982 0.8022 -1.9993 1.3480 0.9417 -1.8734 1.4733 1.0587 -1.7049 1.5643 1.1516 -1.5027 1.6169 1.2146 -1.2768 1.6257 1.2470 -1.0388 1.5930 1.2439 -0.8006 1.5216 1.2047 -0.5745 1.4134 1.1326 -0.3724 1.2875 1.0428 -0.1877 1.1816 0.9510 0.0077 1.1243 0.8584 0.2220 1.1238 0.7755 0.4474 1.0965 0.7444 0.6838 1.0098 0.7318 0.9076 0.8744 0.7227 1.1059 0.6984 0.7103 1.2691 0.4915 0.6786 1.3872 0.2674 0.6241 1.4548 0.0387 0.5519 1.4695 -0.1835 0.4684 1.4315 -0.3904 0.3862 1.3411 -0.5723 0.3117 1.2028 -0.7195 0.2456 1.0245 -0.8247 0.1892 0.8159 -0.9418 0.1444 0.6108 -1.1034 0.1003 0.4384 -1.3016 0.0688 0.3066 -1.5232 0.0168 0.2300 -1.7470 -0.0668 0.2049 -1.9556 -0.1844 0.2257 -2.1351 -0.3333 0.2838 -2.2758 -0.5074 0.3712 -2.3692 -0.7008 0.4792 -2.4102 -0.9050 0.5991 -2.3973 -1.1095 0.7248 -2.3303 -1.3050 0.8475 -2.2128 -1.4820 0.9598 -2.0509 -1.6310 1.0567 -1.8531 -1.7439 1.1335 -1.6296 -1.8145 1.1866 -1.3919 -1.8415 1.2103 -1.1524 -1.8219 1.2055 -0.9232 -1.7590 1.1697 -0.7164 -1.6575 1.1012 -0.5429 -1.5239 1.0022 -0.4111 -1.3680 0.8754 -0.3284 -1.1977 0.7273 -0.2998 -1.0245 0.5632 -0.3240 -0.8639 0.3861 -0.3995 -0.7250 0.2051 -0.5030 -0.6537 0.0008 -0.6412 -0.6233 -0.1928 -0.8080 -0.5868 -0.3620 -0.9476 -0.5053 -0.5399 -1.0440 -0.3927 -0.7291 -1.0938 -0.2552 -0.9199 -1.0944 -0.0999 -1.1034 -1.0461 0.0690 -1.2674 -0.9532 0.2478 -1.3983 -0.8188 0.4250 -1.4893 -0.6512 0.5911 -1.5351 -0.4582 0.7343 -1.5357 -0.2473 0.8442 -1.5005 -0.0267 0.9128 -1.4341 0.1940 0.9328 -1.3410 0.4047 0.8971 -1.2314 0.5959 0.7992 -1.1241 0.7580 0.6399 -1.0482 0.9166 0.4603 -1.0325 1.0862 0.2960 -1.0774 1.2183 0.1063 -1.1417 1.3286 -0.1064 -1.1609 1.4214 -0.3260 -1.1297 1.4906 -0.5420 -1.0501 1.5314 -0.7438 -0.9261 1.5484 -0.9180 -0.7614 1.5424 -1.0541 -0.5634 1.5146 -1.1446 -0.3425 1.4631 -1.1851 -0.1113 1.3773 -1.1807 0.1132 1.2595 -1.1354 0.3177 1.1185 -1.0509 0.4931 0.9664 -0.9277 0.6325 0.8140 -0.7694 0.7300 0.6692 -0.5843 0.7805 0.5392 -0.3822 0.7813 0.4143 -0.1853 0.7241 0.2927 -0.0118 0.6106 0.2063 0.1786 0.4921 0.1340 0.3956 0.4184 0.0764 0.6288 0.4148 0.0659 0.8679 0.4364 0.1103 1.1001 0.4792 0.2078 1.3130 0.5332 0.3525 1.4965 0.5895 0.5368 1.6424 0.6398 0.7513 1.7439 0.6777 0.9848 1.7971 0.6983 1.2252 1.7996 0.6996))
    ("8_12" 8 0.2162 (1.3485 1.1751 0.4269 1.6187 1.2326 0.4412 1.8950 1.2322 0.4304 2.1630 1.1740 0.3944 2.4084 1.0616 0.3344 2.6183 0.9012 0.2525 2.7815 0.7015 0.1525 2.8893 0.4730 0.0401 2.9363 0.2275 -0.0782 2.9202 -0.0235 -0.1931 2.8413 -0.2692 -0.2924 2.7036 -0.4963 -0.3695 2.5159 -0.6909 -0.4278 2.2870 -0.8406 -0.4685 2.0287 -0.9365 -0.4919 1.7545 -0.9719 -0.4998 1.4796 -0.9428 -0.4971 1.2203 -0.8470 -0.4933 0.9935 -0.6893 -0.5023 0.8156 -0.4808 -0.5329 0.6667 -0.2766 -0.6438 0.5481 -0.0873 -0.8072 0.4603 0.1018 -0.9898 0.3742 0.2908 -1.1734 0.2886 0.4800 -1.3569 0.1934 0.6742 -1.5297 0.0626 0.8823 -1.6564 -0.0993 1.0948 -1.7279 -0.2837 1.3005 -1.7406 -0.4808 1.4890 -1.6941 -0.6806 1.6506 -1.5918 -0.8724 1.7788 -1.4393 -1.0466 1.8683 -1.2439 -1.1953 1.9111 -1.0147 -1.3154 1.8973 -0.7661 -1.4002 1.8238 -0.5134 -1.4443 1.6948 -0.2730 -1.4381 1.5303 -0.0507 -1.3764 1.3496 0.1493 -1.2536 1.1725 0.3221 -1.0611 1.0479 0.4761 -0.8802 0.9788 0.6734 -0.7131 0.9575 0.8933 -0.5222 0.9165 1.0893 -0.3117 0.8353 1.2494 -0.0872 0.7189 1.3614 0.1413 0.5738 1.4184 0.3576 0.4017 1.4166 0.5471 0.2099 1.3556 0.7022 0.0150 1.2358 0.8030 -0.1780 1.0660 0.8172 -0.3827 0.8813 0.7980 -0.6213 0.7429 0.7509 -0.8805 0.6588 0.6898 -1.1380 0.5777 0.6328 -1.3914 0.4809 0.5742 -1.6441 0.3833 0.4800 -1.8765 0.2667 0.3400 -2.0711 0.1287 0.1613 -2.2177 -0.0232 -0.0468 -2.3087 -0.1810 -0.2730 -2.3406 -0.3369 -0.5061 -2.3134 -0.4834 -0.7345 -2.2263 -0.6127 -0.9419 -2.0810 -0.7238 -1.1139 -1.8838 -0.8129 -1.2405 -1.6458 -0.8745 -1.3166 -1.3812 -0.8993 -1.3474 -1.1071 -0.8784 -1.3430 -0.8400 -0.8069 -1.3125 -0.5991 -0.6753 -1.2779 -0.4151 -0.4732 -1.2901 -0.2750 -0.2353 -1.3778 -0.1446 -0.0077 -1.5049 -0.0597 0.2227 -1.6555 0.0025 0.4469 -1.7829 0.1060 0.6695 -1.8738 0.2603 0.8803 -1.9236 0.4571 1.0681 -1.9301 0.6864 1.2225 -1.8939 0.9363 1.3352 -1.8175 1.1942 1.3994 -1.7052 1.4467 1.4119 -1.5620 1.6800 1.3724 -1.3914 1.8795 1.2855 -1.1982 2.0320 1.1595 -0.9935 2.1290 1.0009 -0.7925 2.1692 0.8152 -0.6088 2.1528 0.6092 -0.4532 2.0805 0.3923 -0.3355 1.9568 0.1747 -0.2647 1.7895 -0.0338 -0.2485 1.5902 -0.2247 -0.2923 1.3743 -0.3919 -0.3948 1.1567 -0.5281 -0.5466 0.9470 -0.6231 -0.7601 0.8117 -0.7345 -1.0021 0.7354 -0.8449 -1.2624 0.7065 -0.9322 -1.5363 0.6693 -0.9388 -1.7969 0.5811 -0.9099 -2.0301 0.4444 -0.8514 -2.2235 0.2655 -0.7675 -2.3673 0.0537 -0.6627 -2.4540 -0.1787 -0.5406 -2.4787 -0.4176 -0.4033 -2.4396 -0.6485 -0.2563 -2.3388 -0.8589 -0.1078 -2.1814 -1.0365 0.0342 -1.9778 -1.1790 0.1557 -1.7372 -1.2813 0.2456 -1.4715 -1.3397 0.2951 -1.1954 -1.3551 0.2960 -0.9256 -1.3307 0.2413 -0.6802 -1.2739 0.1276 -0.4734 -1.1945 -0.0379 -0.3171 -1.1409 -0.2585 -0.2027 -1.1507 -0.5100 -0.1229 -1.1915 -0.7722 -0.0074 -1.2052 -1.0231 0.1511 -1.1809 -1.2485 0.3447 -1.1205 -1.4365 0.5628 -1.0265 -1.5784 0.7913 -0.8996 -1.6688 1.0168 -0.7431 -1.7023 1.2279 -0.5667 -1.6748 1.4133 -0.3812 -1.5871 1.5626 -0.1975 -1.4442 1.6715 -0.0292 -1.2536 1.7429 0.1092 -1.0250 1.7746 0.2061 -0.7680 1.7697 0.2496 -0.4951 1.7435 0.2167 -0.2225 1.7438 0.1074 0.0315 1.8119 -0.0110 0.2720 1.9257 -0.1462 0.4849 2.0015 -0.3056 0.6978 2.0143 -0.4701 0.9198 1.9636 -0.6306 1.1392 1.8522 -0.7783 1.3447 1.6858 -0.9053 1.5255 1.4733 -1.0046 1.6720 1.2260 -1.0707 1.7768 0.9571 -1.1001 1.8344 0.6808 -1.0913 1.8423 0.4114 -1.0459 1.7992 0.1634 -0.9711 1.7026 -0.0493 -0.8712 1.5567 -0.2167 -0.7465 1.3753 -0.3295 -0.6001 1.1696 -0.3815 -0.4374 0.9521 -0.3701 -0.2696 0.7327 -0.2957 -0.1160 0.5151 -0.1632 0.0462 0.3353 0.0078 0.2432 0.2471 0.2038 0.4371 0.2255 0.4223 0.6067 0.2285 0.6467 0.7612 0.2788 0.8720 0.9130 0.3340 1.0989 1.0625 0.3886))
    ("8_13" 8 0.1971 (0.9074 0.7495 -0.9738 0.7263 0.7372 -0.8039 0.5755 0.6819 -0.6141 0.4617 0.5850 -0.4155 0.3756 0.4815 -0.2063 0.2603 0.4107 0.0024 0.1430 0.4208 0.2204 0.0634 0.4914 0.4449 0.0339 0.5857 0.6731 0.0594 0.6992 0.8928 0.1390 0.8209 1.0944 0.2690 0.9408 1.2692 0.4426 1.0510 1.4089 0.6509 1.1445 1.5072 0.8833 1.2161 1.5590 1.1279 1.2602 1.5639 1.3728 1.2725 1.5227 1.6059 1.2456 1.4408 1.8145 1.1822 1.3213 1.9882 1.0903 1.1690 2.1175 0.9776 0.9891 2.1955 0.8506 0.7901 2.2186 0.7148 0.5831 2.1856 0.5748 0.3804 2.0979 0.4392 0.1913 1.9604 0.3141 0.0263 1.7800 0.2061 -0.1064 1.5750 0.1106 -0.2108 1.3986 -0.0137 -0.3342 1.2682 -0.1656 -0.4813 1.1901 -0.3271 -0.6535 1.1568 -0.4943 -0.8350 1.0914 -0.6682 -1.0003 0.9762 -0.8390 -1.1394 0.8171 -0.9975 -1.2461 0.6230 -1.1368 -1.3151 0.4020 -1.2458 -1.3481 0.1639 -1.3172 -1.3433 -0.0785 -1.3487 -1.2980 -0.3104 -1.3419 -1.2088 -0.5184 -1.3000 -1.0793 -0.6910 -1.2255 -0.9167 -0.8189 -1.1251 -0.7286 -0.8988 -1.0054 -0.5257 -0.9274 -0.8697 -0.3194 -0.9024 -0.7203 -0.1222 -0.8309 -0.5601 0.0543 -0.7944 -0.3755 0.2158 -0.8164 -0.1914 0.3808 -0.8884 -0.0539 0.5750 -1.0135 0.0684 0.7514 -1.1855 0.1700 0.8993 -1.3943 0.2525 1.0060 -1.6276 0.3162 1.0638 -1.8722 0.3599 1.0691 -2.1151 0.3832 1.0214 -2.3428 0.3902 0.9219 -2.5431 0.3832 0.7748 -2.7061 0.3621 0.5882 -2.8230 0.3277 0.3715 -2.8877 0.2862 0.1351 -2.8969 0.2355 -0.1081 -2.8503 0.1801 -0.3460 -2.7496 0.1250 -0.5665 -2.6004 0.0712 -0.7579 -2.4101 0.0230 -0.9106 -2.1889 -0.0134 -1.0180 -1.9478 -0.0361 -1.0741 -1.6992 -0.0396 -1.0768 -1.4563 -0.0177 -1.0288 -1.2332 0.0361 -0.9334 -1.0441 0.1304 -0.8029 -0.9007 0.2748 -0.6605 -0.7806 0.4617 -0.5489 -0.6968 0.6805 -0.4658 -0.6270 0.9103 -0.4005 -0.5164 1.1158 -0.3148 -0.3676 1.2874 -0.2135 -0.1856 1.4162 -0.1035 0.0211 1.4960 0.0093 0.2444 1.5212 0.1155 0.4677 1.4866 0.2191 0.6786 1.3963 0.3148 0.8649 1.2543 0.3978 1.0113 1.0679 0.4728 1.1021 0.8496 0.5489 1.1297 0.6325 0.6658 1.1669 0.4490 0.8292 1.2159 0.3055 1.0264 1.2441 0.1477 1.2165 1.2458 -0.0462 1.3721 1.2221 -0.2663 1.4852 1.1721 -0.5009 1.5506 1.0980 -0.7378 1.5650 1.0060 -0.9658 1.5276 0.9066 -1.1756 1.4388 0.8075 -1.3581 1.3021 0.7116 -1.5013 1.1229 0.6183 -1.5940 0.9121 0.5204 -1.6256 0.6859 0.4209 -1.6016 0.4592 0.3289 -1.5248 0.2414 0.2546 -1.3984 0.0406 0.2041 -1.2283 -0.1335 0.1813 -1.0237 -0.2729 0.1662 -0.7979 -0.3767 0.1161 -0.5935 -0.5076 0.0452 -0.4438 -0.6930 0.0204 -0.3056 -0.8983 0.0113 -0.1510 -1.0933 -0.0255 0.0214 -1.2686 -0.1078 0.2063 -1.4130 -0.2326 0.3928 -1.5201 -0.3920 0.5727 -1.5836 -0.5783 0.7365 -1.6001 -0.7823 0.8752 -1.5691 -0.9921 0.9834 -1.4910 -1.1973 1.0548 -1.3702 -1.3871 1.0867 -1.2129 -1.5492 1.0806 -1.0246 -1.6755 1.0342 -0.8155 -1.7654 0.9452 -0.6014 -1.8164 0.8142 -0.3965 -1.8321 0.6434 -0.2166 -1.8186 0.4361 -0.0807 -1.8048 0.1979 -0.0126 -1.8465 -0.0411 0.0405 -1.8883 -0.2544 0.1603 -1.8899 -0.4444 0.3207 -1.8340 -0.6137 0.4937 -1.7220 -0.7616 0.6592 -1.5645 -0.8831 0.8084 -1.3684 -0.9728 0.9322 -1.1442 -1.0218 1.0276 -0.9034 -1.0284 1.0893 -0.6575 -0.9974 1.1092 -0.4193 -0.9300 1.0865 -0.2009 -0.8286 1.0248 -0.0116 -0.6984 0.9293 0.1833 -0.5920 0.8174 0.3985 -0.5350 0.7065 0.6227 -0.5292 0.5991 0.8449 -0.5929 0.5094 1.0655 -0.6992 0.4658 1.2747 -0.8201 0.4072 1.4856 -0.9045 0.3063 1.6890 -0.9461 0.1695 1.8740 -0.9430 0.0035 2.0305 -0.8961 -0.1839 2.1495 -0.8094 -0.3843 2.2261 -0.6861 -0.5861 2.2591 -0.5305 -0.7772 2.2461 -0.3475 -0.9449 2.1808 -0.1547 -1.0877 2.0699 0.0378 -1.1992 1.9192 0.2214 -1.2725 1.7376 0.3888 -1.3013 1.5353 0.5323 -1.2834 1.3227 0.6443 -1.2198 1.1097 0.7179 -1.1148))
    ("8_14" 8 0.2096 (2.5995 -0.0936 0.6277 2.4816 -0.3205 0.5477 2.3137 -0.5118 0.4643 2.1046 -0.6571 0.3811 1.8656 -0.7488 0.3023 1.6090 -0.7825 0.2331 1.3480 -0.7846 0.1701 1.0961 -0.7868 0.0791 0.8698 -0.7862 -0.0644 0.6703 -0.7732 -0.2430 0.5196 -0.7845 -0.4631 0.4640 -0.8261 -0.7212 0.4524 -0.8260 -0.9886 0.4864 -0.7862 -1.2512 0.5714 -0.7144 -1.4949 0.6964 -0.6082 -1.7066 0.8459 -0.4617 -1.8737 1.0096 -0.2838 -1.9891 1.1834 -0.0885 -2.0477 1.3609 0.1121 -2.0450 1.5329 0.3072 -1.9812 1.6912 0.4859 -1.8597 1.8262 0.6398 -1.6869 1.9311 0.7602 -1.4719 2.0010 0.8404 -1.2260 2.0321 0.8763 -0.9624 2.0223 0.8663 -0.6949 1.9732 0.8099 -0.4377 1.8863 0.7112 -0.2043 1.7667 0.5750 -0.0070 1.6423 0.4481 0.1935 1.5470 0.3642 0.4292 1.4882 0.3291 0.6876 1.3906 0.3710 0.9331 1.2474 0.4525 1.1442 1.0637 0.5507 1.3126 0.8399 0.6421 1.4276 0.5883 0.7113 1.4881 0.3240 0.7543 1.4927 0.0615 0.7737 1.4425 -0.1848 0.7738 1.3372 -0.4014 0.7568 1.1806 -0.5800 0.7242 0.9833 -0.7759 0.6860 0.8046 -1.0087 0.6568 0.6756 -1.2676 0.6487 0.6073 -1.5346 0.6643 0.5923 -1.8022 0.6570 0.5823 -2.0600 0.6127 0.5245 -2.2943 0.5328 0.4220 -2.4927 0.4226 0.2798 -2.6448 0.2877 0.1054 -2.7426 0.1357 -0.0923 -2.7810 -0.0221 -0.3054 -2.7578 -0.1785 -0.5216 -2.6745 -0.3286 -0.7272 -2.5352 -0.4689 -0.9079 -2.3469 -0.5948 -1.0508 -2.1203 -0.6919 -1.1558 -1.8673 -0.7537 -1.2183 -1.6009 -0.7736 -1.2375 -1.3352 -0.7508 -1.2116 -1.0845 -0.6859 -1.1432 -0.8625 -0.5788 -1.0384 -0.6815 -0.4337 -0.9046 -0.5512 -0.2545 -0.7540 -0.4764 -0.0559 -0.5909 -0.4628 0.1792 -0.4650 -0.4969 0.4379 -0.4049 -0.5320 0.7032 -0.3873 -0.5781 0.9659 -0.3614 -0.6434 1.2126 -0.2801 -0.7250 1.4304 -0.1471 -0.8195 1.6073 0.0304 -0.9230 1.7341 0.2424 -1.0294 1.8040 0.4781 -1.1329 1.8135 0.7250 -1.2263 1.7621 0.9707 -1.3049 1.6527 1.2023 -1.3675 1.4907 1.4062 -1.4156 1.2855 1.5716 -1.4481 1.0471 1.6892 -1.4555 0.7862 1.7488 -1.4299 0.5196 1.7539 -1.3775 0.2610 1.7070 -1.3022 0.0238 1.6080 -1.2113 -0.1801 1.4599 -1.1065 -0.3394 1.2718 -0.9927 -0.4457 1.0538 -0.8768 -0.4964 0.8175 -0.7605 -0.5655 0.5863 -0.6487 -0.7080 0.3901 -0.5379 -0.9024 0.2427 -0.4335 -1.1273 0.1407 -0.3269 -1.3671 0.0874 -0.1737 -1.5797 0.0321 0.0175 -1.7500 -0.0468 0.2361 -1.8689 -0.1458 0.4707 -1.9302 -0.2596 0.7077 -1.9313 -0.3845 0.9365 -1.8746 -0.5120 1.1472 -1.7658 -0.6368 1.3303 -1.6071 -0.7511 1.4747 -1.4027 -0.8465 1.5709 -1.1630 -0.9172 1.6143 -0.9018 -0.9576 1.6034 -0.6343 -0.9581 1.5334 -0.3775 -0.9301 1.4006 -0.1469 -0.8993 1.2164 0.0472 -0.8911 1.0069 0.2085 -0.9338 0.7848 0.3297 -1.0217 0.5606 0.4062 -1.1471 0.3374 0.4682 -1.2828 0.1122 0.5288 -1.4157 -0.1344 0.5717 -1.5113 -0.3978 0.5920 -1.5563 -0.6655 0.5935 -1.5466 -0.9245 0.5766 -1.4804 -1.1596 0.5337 -1.3595 -1.3576 0.4703 -1.1907 -1.5071 0.3897 -0.9837 -1.5976 0.2873 -0.7535 -1.6259 0.1529 -0.5238 -1.6168 -0.0359 -0.3351 -1.6457 -0.2558 -0.1851 -1.7229 -0.4859 -0.0716 -1.7802 -0.7224 0.0404 -1.7818 -0.9525 0.1777 -1.7275 -1.1639 0.3330 -1.6205 -1.3458 0.4979 -1.4674 -1.4896 0.6643 -1.2776 -1.5904 0.8244 -1.0641 -1.6373 0.9792 -0.8333 -1.6258 1.1145 -0.5927 -1.5589 1.2109 -0.3576 -1.4410 1.2612 -0.1433 -1.2805 1.2719 0.0439 -1.0907 1.2444 0.1933 -0.8781 1.1794 0.2952 -0.6518 1.0786 0.3432 -0.4228 0.9482 0.3352 -0.2038 0.7941 0.3168 -0.0079 0.6124 0.3359 0.2115 0.4599 0.3761 0.4587 0.3661 0.4369 0.7172 0.3330 0.5491 0.9600 0.3458 0.7076 1.1706 0.3929 0.9059 1.3361 0.4638 1.1346 1.4468 0.5484 1.3824 1.4982 0.6363 1.6377 1.4889 0.7168 1.8871 1.4203 0.7864 2.1192 1.2962 0.8365 2.3235 1.1242 0.8559 2.4888 0.9138 0.8441 2.6041 0.6743 0.8108 2.6624 0.4173 0.7626 2.6608 0.1567 0.7005))
    ("8_15" 8 0.1963 (1.1952 -0.3903 -1.0512 1.1726 -0.6385 -1.0766 1.1187 -0.8823 -1.0558 1.0335 -1.1083 -0.9892 0.9122 -1.3008 -0.8848 0.7580 -1.4464 -0.7515 0.5867 -1.5413 -0.5953 0.4125 -1.5834 -0.4201 0.2403 -1.5731 -0.2383 0.0772 -1.5080 -0.0596 -0.0656 -1.3901 0.1091 -0.1828 -1.2251 0.2568 -0.2709 -1.0216 0.3732 -0.3460 -0.7899 0.4309 -0.4051 -0.5504 0.4755 -0.4664 -0.3270 0.5710 -0.5284 -0.1373 0.7216 -0.5425 0.0389 0.8990 -0.4981 0.2122 1.0743 -0.3992 0.3814 1.2304 -0.2516 0.5357 1.3614 -0.0628 0.6684 1.4590 0.1569 0.7744 1.5159 0.3952 0.8510 1.5265 0.6372 0.8999 1.4846 0.8695 0.9183 1.3927 1.0820 0.9010 1.2610 1.2646 0.8476 1.0980 1.4075 0.7590 0.9123 1.5035 0.6402 0.7137 1.5733 0.5262 0.5016 1.6853 0.4508 0.2909 1.8388 0.4182 0.0961 1.9655 0.4602 -0.1154 2.0397 0.5422 -0.3401 2.0598 0.6441 -0.5682 2.0252 0.7543 -0.7904 1.9332 0.8582 -0.9990 1.7880 0.9440 -1.1841 1.5985 1.0054 -1.3359 1.3765 1.0370 -1.4476 1.1352 1.0379 -1.5153 0.8868 1.0119 -1.5356 0.6428 0.9644 -1.5046 0.4158 0.8957 -1.4239 0.2175 0.8117 -1.2959 0.0583 0.7173 -1.1269 -0.0532 0.6167 -0.9264 -0.1390 0.5394 -0.7040 -0.2588 0.4971 -0.4879 -0.4123 0.4916 -0.2901 -0.6060 0.5405 -0.1402 -0.8227 0.5989 -0.0290 -1.0365 0.6174 0.1005 -1.2426 0.6224 0.2438 -1.4487 0.6275 0.3871 -1.6555 0.6244 0.5291 -1.8629 0.5711 0.6592 -2.0607 0.4645 0.7700 -2.2389 0.3103 0.8550 -2.3877 0.1165 0.9107 -2.5010 -0.1059 0.9314 -2.5740 -0.3450 0.9147 -2.6026 -0.5883 0.8621 -2.5859 -0.8226 0.7751 -2.5235 -1.0362 0.6599 -2.4129 -1.2202 0.5310 -2.2583 -1.3639 0.3960 -2.0709 -1.4601 0.2603 -1.8655 -1.5026 0.1232 -1.6537 -1.4885 -0.0097 -1.4473 -1.4176 -0.1328 -1.2612 -1.2924 -0.2442 -1.1104 -1.1187 -0.3433 -1.0067 -0.9081 -0.4307 -0.9602 -0.6736 -0.5038 -0.9848 -0.4487 -0.6102 -1.0510 -0.2588 -0.7596 -1.1340 -0.0629 -0.8918 -1.1824 0.1628 -0.9892 -1.1921 0.4057 -1.0501 -1.1674 0.6541 -1.0710 -1.1113 0.8971 -1.0463 -1.0223 1.1207 -0.9769 -0.8961 1.3092 -0.8710 -0.7386 1.4501 -0.7365 -0.5662 1.5403 -0.5786 -0.3923 1.5780 -0.4021 -0.2220 1.5632 -0.2188 -0.0625 1.4938 -0.0385 0.0779 1.3715 0.1291 0.1909 1.2031 0.2762 0.2766 0.9968 0.3892 0.3525 0.7636 0.4395 0.4106 0.5241 0.4850 0.4740 0.3014 0.5809 0.5349 0.1139 0.7346 0.5448 -0.0634 0.9112 0.4963 -0.2384 1.0838 0.3937 -0.4069 1.2382 0.2429 -0.5607 1.3662 0.0519 -0.6938 1.4587 -0.1694 -0.7988 1.5111 -0.4086 -0.8731 1.5181 -0.6503 -0.9198 1.4723 -0.8822 -0.9342 1.3786 -1.0940 -0.9099 1.2469 -1.2752 -0.8488 1.0851 -1.4162 -0.7548 0.9005 -1.5097 -0.6309 0.7038 -1.5782 -0.5150 0.4924 -1.6897 -0.4380 0.2820 -1.8420 -0.4037 0.0867 -1.9673 -0.4446 -0.1259 -2.0416 -0.5271 -0.3504 -2.0620 -0.6307 -0.5777 -2.0277 -0.7428 -0.7991 -1.9358 -0.8488 -1.0066 -1.7905 -0.9366 -1.1907 -1.6007 -1.0005 -1.3412 -1.3785 -1.0358 -1.4513 -1.1369 -1.0401 -1.5177 -0.8882 -1.0166 -1.5369 -0.6437 -0.9727 -1.5044 -0.4162 -0.9072 -1.4225 -0.2174 -0.8255 -1.2937 -0.0581 -0.7308 -1.1251 0.0533 -0.6280 -0.9256 0.1408 -0.5481 -0.7048 0.2626 -0.5042 -0.4901 0.4169 -0.4981 -0.2929 0.6110 -0.5468 -0.1436 0.8289 -0.6031 -0.0338 1.0439 -0.6190 0.0942 1.2495 -0.6196 0.2383 1.4551 -0.6205 0.3824 1.6611 -0.6147 0.5255 1.8670 -0.5607 0.6577 2.0628 -0.4532 0.7711 2.2385 -0.2980 0.8595 2.3853 -0.1035 0.9177 2.4971 0.1195 0.9404 2.5683 0.3593 0.9261 2.5958 0.6030 0.8750 2.5786 0.8376 0.7888 2.5153 1.0515 0.6748 2.4040 1.2353 0.5461 2.2490 1.3792 0.4118 2.0620 1.4748 0.2753 1.8575 1.5165 0.1366 1.6471 1.5017 0.0015 1.4420 1.4302 -0.1233 1.2573 1.3044 -0.2366 1.1073 1.1305 -0.3365 1.0044 0.9198 -0.4245 0.9579 0.6851 -0.4972 0.9833 0.4586 -0.5999 1.0500 0.2674 -0.7473 1.1338 0.0746 -0.8836 1.1841 -0.1488 -0.9854))
    ("8_16" 8 0.2313 (-0.0025 2.2935 0.0137 0.1883 2.4995 -0.0751 0.4191 2.6521 -0.1762 0.6766 2.7442 -0.2857 0.9479 2.7724 -0.3967 1.2186 2.7340 -0.5062 1.4698 2.6285 -0.6179 1.6856 2.4618 -0.7291 1.8550 2.2448 -0.8336 1.9712 1.9888 -0.9214 2.0310 1.7077 -0.9863 2.0323 1.4152 -1.0209 1.9739 1.1266 -1.0270 1.8579 0.8567 -1.0049 1.6902 0.6199 -0.9545 1.4822 0.4243 -0.8807 1.2668 0.2384 -0.8022 1.0513 0.0525 -0.7239 0.8337 -0.1328 -0.6505 0.5909 -0.2971 -0.6230 0.3780 -0.4956 -0.6633 0.2218 -0.7396 -0.7170 0.1044 -0.9986 -0.7958 -0.0087 -1.2586 -0.8778 -0.1358 -1.5189 -0.9312 -0.2871 -1.7715 -0.9226 -0.4570 -2.0019 -0.8532 -0.6378 -2.1972 -0.7270 -0.8195 -2.3478 -0.5508 -0.9888 -2.4489 -0.3320 -1.1372 -2.4985 -0.0823 -1.2510 -2.4979 0.1894 -1.3272 -2.4376 0.4673 -1.3647 -2.3169 0.7332 -1.3630 -2.1425 0.9705 -1.3348 -1.9222 1.1640 -1.2827 -1.6694 1.3061 -1.2029 -1.3996 1.3932 -1.0925 -1.1279 1.4205 -0.9616 -0.8663 1.3854 -0.8119 -0.6289 1.2955 -0.6504 -0.3901 1.2346 -0.5031 -0.1359 1.2444 -0.3850 0.1189 1.3331 -0.2840 0.3659 1.4588 -0.1542 0.6186 1.5369 0.0012 0.8681 1.5549 0.1800 1.0983 1.5126 0.3693 1.2993 1.4100 0.5575 1.4611 1.2515 0.7328 1.5770 1.0450 0.8840 1.6412 0.8005 0.9989 1.6495 0.5296 1.0611 1.6097 0.2446 1.0549 1.5406 -0.0415 0.9559 1.4884 -0.3124 0.8293 1.5018 -0.5773 0.7518 1.5857 -0.8488 0.6812 1.7028 -1.1099 0.5637 1.7791 -1.3690 0.4060 1.8031 -1.6166 0.2142 1.7749 -1.8384 -0.0003 1.6950 -2.0237 -0.2255 1.5671 -2.1641 -0.4489 1.3968 -2.2526 -0.6529 1.1874 -2.2889 -0.8264 0.9503 -2.2694 -0.9606 0.6994 -2.1936 -1.0516 0.4502 -2.0654 -1.1026 0.2203 -1.8886 -1.1138 0.0242 -1.6691 -1.0879 -0.1247 -1.4163 -1.0331 -0.2112 -1.1403 -0.9679 -0.2181 -0.8536 -0.9144 -0.1416 -0.5745 -0.9118 -0.0210 -0.3073 -1.0019 0.0982 -0.0534 -1.1470 0.2224 0.1710 -1.3336 0.3267 0.3734 -1.4943 0.3907 0.6117 -1.6052 0.4228 0.8827 -1.6604 0.4218 1.1720 -1.6567 0.3877 1.4646 -1.5949 0.3214 1.7448 -1.4800 0.2258 1.9987 -1.3199 0.1091 2.2168 -1.1162 -0.0187 2.3867 -0.8797 -0.1587 2.4923 -0.6257 -0.3038 2.5260 -0.3689 -0.4432 2.4887 -0.1216 -0.5711 2.3921 0.1028 -0.6826 2.2373 0.2935 -0.7696 2.0304 0.4408 -0.8266 1.7817 0.5352 -0.8533 1.5040 0.5727 -0.8502 1.2118 0.6173 -0.8621 0.9208 0.7208 -0.9135 0.6505 0.8696 -1.0232 0.4212 1.0322 -1.1639 0.2192 1.1744 -1.2692 -0.0163 1.2845 -1.3247 -0.2838 1.3533 -1.3322 -0.5702 1.3703 -1.2978 -0.8622 1.3348 -1.2195 -1.1439 1.2506 -1.0982 -1.3987 1.1248 -0.9392 -1.6123 0.9746 -0.7443 -1.7741 0.8102 -0.5221 -1.8758 0.6397 -0.2846 -1.9120 0.4732 -0.0437 -1.8810 0.3163 0.1859 -1.7838 0.1777 0.3923 -1.6259 0.0545 0.5594 -1.4176 -0.1146 0.6970 -1.2195 -0.3112 0.8713 -1.0869 -0.5552 1.0180 -1.0148 -0.8374 1.0888 -0.9708 -1.1297 1.0836 -0.9362 -1.4112 1.0078 -0.8948 -1.6669 0.8708 -0.8435 -1.8849 0.6823 -0.7820 -2.0544 0.4527 -0.7093 -2.1631 0.1952 -0.6167 -2.2024 -0.0725 -0.5005 -2.1729 -0.3348 -0.3698 -2.0765 -0.5815 -0.2411 -1.9205 -0.8019 -0.1231 -1.7131 -0.9862 -0.0243 -1.4645 -1.1249 0.0513 -1.1867 -1.2092 0.1011 -0.9000 -1.2570 0.1508 -0.6360 -1.3508 0.2401 -0.4226 -1.5199 0.3520 -0.2516 -1.7337 0.4612 -0.0707 -1.9249 0.5935 0.1489 -2.0618 0.7341 0.3957 -2.1369 0.8763 0.6567 -2.1464 1.0125 0.9210 -2.0931 1.1312 1.1792 -1.9834 1.2213 1.4162 -1.8176 1.2764 1.6132 -1.6002 1.3003 1.7566 -1.3430 1.2945 1.8402 -1.0618 1.2679 1.8631 -0.7717 1.2216 1.8247 -0.4874 1.1552 1.7266 -0.2245 1.0655 1.5743 0.0031 0.9571 1.3746 0.1844 0.8387 1.1376 0.3095 0.7166 0.8757 0.3718 0.5972 0.6074 0.4252 0.4877 0.3643 0.5332 0.3609 0.1341 0.6981 0.2869 -0.0511 0.9247 0.2540 -0.1763 1.1895 0.2231 -0.2338 1.4761 0.1879 -0.2220 1.7669 0.1428 -0.1427 2.0448 0.0860))
    ("8_17" 8 0.2094 (0.6033 -0.7972 0.1340 0.6347 -0.8554 -0.1277 0.7170 -0.9680 -0.3580 0.8638 -1.0731 -0.5589 1.0645 -1.1522 -0.7213 1.3030 -1.1949 -0.8408 1.5614 -1.1921 -0.9195 1.8238 -1.1404 -0.9584 2.0752 -1.0415 -0.9579 2.3024 -0.8998 -0.9213 2.4899 -0.7167 -0.8558 2.6259 -0.5007 -0.7675 2.7052 -0.2660 -0.6596 2.7252 -0.0280 -0.5332 2.6856 0.1984 -0.3912 2.5886 0.4007 -0.2406 2.4398 0.5677 -0.0891 2.2469 0.6909 0.0544 2.0202 0.7637 0.1821 1.7708 0.7837 0.2843 1.5123 0.7503 0.3553 1.2462 0.7153 0.3873 0.9777 0.7376 0.4087 0.7195 0.8167 0.4156 0.4919 0.9616 0.4084 0.3075 1.1590 0.4024 0.1558 1.3821 0.3841 -0.0315 1.5735 0.3476 -0.2559 1.7177 0.3044 -0.5032 1.8080 0.2438 -0.7628 1.8355 0.1744 -1.0202 1.7978 0.1016 -1.2603 1.6969 0.0298 -1.4722 1.5397 -0.0285 -1.6472 1.3371 -0.0648 -1.7769 1.1003 -0.0746 -1.8546 0.8421 -0.0568 -1.8761 0.5763 -0.0133 -1.8375 0.3151 0.0443 -1.7505 0.0626 0.0842 -1.6949 -0.2017 0.0776 -1.6996 -0.4689 0.0381 -1.7117 -0.7121 -0.0774 -1.6977 -0.9180 -0.2518 -1.6443 -1.0868 -0.4559 -1.5383 -1.2154 -0.6684 -1.3792 -1.3039 -0.8678 -1.1761 -1.3489 -1.0401 -0.9475 -1.3454 -1.1842 -0.7085 -1.2903 -1.2975 -0.4734 -1.1829 -1.3763 -0.2518 -1.0329 -1.4141 -0.0560 -0.8468 -1.4082 0.1027 -0.6336 -1.3598 0.2170 -0.4058 -1.2701 0.2964 -0.1945 -1.1222 0.3489 0.0028 -0.9447 0.4161 0.2242 -0.8048 0.5075 0.4641 -0.7238 0.6167 0.7108 -0.7397 0.7461 0.9480 -0.7410 0.8710 1.1796 -0.6798 0.9819 1.3948 -0.5598 1.0726 1.5821 -0.3875 1.1433 1.7313 -0.1735 1.1962 1.8339 0.0708 1.2227 1.8778 0.3358 1.2149 1.8599 0.6052 1.1674 1.7939 0.8630 1.0899 1.6837 1.0973 0.9869 1.5318 1.2956 0.8632 1.3447 1.4463 0.7258 1.1324 1.5412 0.5826 0.9058 1.5753 0.4402 0.6780 1.5467 0.3076 0.4603 1.4570 0.1899 0.2660 1.3108 0.0462 0.1079 1.1453 -0.1353 -0.0543 1.0284 -0.3426 -0.2186 0.9758 -0.5857 -0.3364 0.9674 -0.8428 -0.4128 1.0003 -1.1003 -0.4453 1.0754 -1.3544 -0.4551 1.1686 -1.6204 -0.4579 1.2159 -1.8901 -0.4520 1.2014 -2.1490 -0.4381 1.1255 -2.3833 -0.4163 0.9926 -2.5801 -0.3899 0.8094 -2.7291 -0.3622 0.5857 -2.8222 -0.3346 0.3336 -2.8543 -0.3087 0.0666 -2.8237 -0.2841 -0.2008 -2.7323 -0.2567 -0.4535 -2.5847 -0.2208 -0.6770 -2.3889 -0.1779 -0.8581 -2.1561 -0.1371 -0.9889 -1.8980 -0.1093 -1.0640 -1.6284 -0.1021 -1.0802 -1.3623 -0.1193 -1.0370 -1.1154 -0.1656 -0.9378 -0.9033 -0.2448 -0.7905 -0.7367 -0.3503 -0.6060 -0.6188 -0.5186 -0.4313 -0.5486 -0.7306 -0.2792 -0.5249 -0.9683 -0.1528 -0.4701 -1.2204 -0.0727 -0.3559 -1.4522 0.0064 -0.1888 -1.6509 0.0811 0.0224 -1.8055 0.1481 0.2664 -1.9088 0.2010 0.5296 -1.9560 0.2404 0.7982 -1.9461 0.2680 1.0582 -1.8754 0.2870 1.2921 -1.7410 0.3001 1.4854 -1.5524 0.3007 1.6312 -1.3258 0.2803 1.7282 -1.0775 0.2360 1.7705 -0.8207 0.1631 1.7560 -0.5725 0.0578 1.6887 -0.3586 -0.0919 1.5995 -0.2092 -0.2979 1.5626 -0.0863 -0.5354 1.5709 -0.0038 -0.7926 1.5453 0.0562 -1.0548 1.4654 0.1364 -1.3002 1.3379 0.2331 -1.5180 1.1684 0.3440 -1.6968 0.9619 0.4628 -1.8242 0.7247 0.5729 -1.8915 0.4710 0.6655 -1.8943 0.2198 0.7438 -1.8331 -0.0132 0.8111 -1.7138 -0.2173 0.8633 -1.5444 -0.3841 0.8956 -1.3343 -0.5042 0.9054 -1.0924 -0.5704 0.8908 -0.8308 -0.5925 0.8537 -0.5636 -0.6187 0.7815 -0.3042 -0.6756 0.6923 -0.0554 -0.7357 0.6560 0.2054 -0.8188 0.7078 0.4562 -0.9073 0.7620 0.7057 -0.9611 0.7681 0.9704 -0.9747 0.7265 1.2370 -0.9486 0.6377 1.4908 -0.8901 0.5024 1.7173 -0.8115 0.3217 1.9020 -0.7079 0.1104 2.0345 -0.5674 -0.1069 2.1123 -0.3975 -0.3158 2.1343 -0.2104 -0.5075 2.0988 -0.0195 -0.6751 2.0065 0.1620 -0.8118 1.8604 0.3231 -0.9116 1.6678 0.4560 -0.9682 1.4395 0.5525 -0.9796 1.1874 0.6071 -0.9455 0.9250 0.6160 -0.8683 0.6662 0.5965 -0.8060 0.4039))
    ("8_18" 8 0.2521 (1.2925 1.3514 1.7734 1.2030 1.6637 1.7349 1.0734 1.9501 1.6437 0.9042 2.1945 1.5073 0.7028 2.3779 1.3265 0.4857 2.4863 1.1074 0.2782 2.5219 0.8570 0.0950 2.4885 0.5880 -0.0591 2.3902 0.3166 -0.1792 2.2271 0.0598 -0.2635 2.0048 -0.1649 -0.3070 1.7355 -0.3455 -0.3517 1.4416 -0.4823 -0.4562 1.1789 -0.6462 -0.6138 0.9870 -0.8587 -0.7893 0.8614 -1.1047 -0.9989 0.7810 -1.3421 -1.2331 0.6519 -1.5305 -1.4607 0.4636 -1.6711 -1.6698 0.2267 -1.7558 -1.8509 -0.0447 -1.7794 -1.9945 -0.3363 -1.7420 -2.0916 -0.6358 -1.6525 -2.1358 -0.9287 -1.5139 -2.1154 -1.1967 -1.3279 -2.0319 -1.4199 -1.1039 -1.9058 -1.5826 -0.8498 -1.7506 -1.6795 -0.5784 -1.5740 -1.7095 -0.3046 -1.3735 -1.6705 -0.0490 -1.1596 -1.5635 0.1741 -0.9427 -1.3951 0.3519 -0.7008 -1.2288 0.4967 -0.4443 -1.1361 0.6760 -0.2109 -1.1264 0.9049 -0.0152 -1.1724 1.1631 0.1945 -1.2662 1.3956 0.4555 -1.3270 1.5832 0.7524 -1.3442 1.7194 1.0693 -1.3180 1.7961 1.3891 -1.2502 1.8088 1.6938 -1.1407 1.7617 1.9698 -0.9964 1.6610 2.2022 -0.8222 1.5107 2.3696 -0.6239 1.3118 2.4592 -0.4137 1.0779 2.4768 -0.2188 0.8159 2.4283 -0.0502 0.5396 2.3143 0.0905 0.2671 2.1348 0.1993 0.0162 1.9001 0.2694 -0.2006 1.6221 0.2972 -0.3708 1.3288 0.3473 -0.5070 1.0779 0.4585 -0.6835 0.9004 0.6140 -0.9099 0.7878 0.7869 -1.1639 0.7136 1.0035 -1.3964 0.5861 1.2429 -1.5792 0.4007 1.4772 -1.7126 0.1689 1.6951 -1.7884 -0.0953 1.8878 -1.7999 -0.3802 2.0410 -1.7508 -0.6730 2.1464 -1.6496 -0.9618 2.1948 -1.5038 -1.2253 2.1783 -1.3111 -1.4445 2.0993 -1.0816 -1.6037 1.9775 -0.8231 -1.6972 1.8252 -0.5490 -1.7238 1.6475 -0.2756 -1.6819 1.4449 -0.0222 -1.5741 1.2262 0.1959 -1.4064 1.0035 0.3671 -1.2254 0.7634 0.4962 -1.1089 0.5031 0.6558 -1.0795 0.2545 0.8661 -1.1125 0.0353 1.1068 -1.2065 -0.1686 1.3440 -1.2965 -0.4230 1.5289 -1.3425 -0.7168 1.6652 -1.3427 -1.0339 1.7453 -1.2956 -1.3570 1.7669 -1.2058 -1.6692 1.7278 -1.0763 -1.9553 1.6360 -0.9067 -2.1992 1.4989 -0.7049 -2.3819 1.3179 -0.4874 -2.4897 1.0988 -0.2793 -2.5243 0.8489 -0.0961 -2.4905 0.5799 0.0584 -2.3909 0.3092 0.1799 -2.2268 0.0537 0.2643 -2.0038 -0.1703 0.3074 -1.7341 -0.3504 0.3526 -1.4399 -0.4863 0.4578 -1.1769 -0.6493 0.6156 -0.9843 -0.8610 0.7916 -0.8580 -1.1063 1.0022 -0.7770 -1.3427 1.2364 -0.6471 -1.5304 1.4639 -0.4581 -1.6702 1.6728 -0.2207 -1.7541 1.8531 0.0513 -1.7771 1.9968 0.3427 -1.7382 2.0947 0.6413 -1.6467 2.1386 0.9338 -1.5072 2.1178 1.2012 -1.3202 2.0336 1.4235 -1.0957 1.9072 1.5853 -0.8410 1.7522 1.6812 -0.5693 1.5749 1.7100 -0.2958 1.3745 1.6698 -0.0404 1.1599 1.5623 0.1819 0.9419 1.3937 0.3580 0.6995 1.2272 0.5018 0.4427 1.1340 0.6805 0.2090 1.1238 0.9091 0.0129 1.1689 1.1671 -0.1972 1.2615 1.3998 -0.4586 1.3218 1.5871 -0.7559 1.3388 1.7225 -1.0731 1.3127 1.7983 -1.3929 1.2450 1.8100 -1.6976 1.1358 1.7620 -1.9732 0.9914 1.6604 -2.2052 0.8176 1.5090 -2.3722 0.6200 1.3093 -2.4615 0.4106 1.0745 -2.4785 0.2166 0.8117 -2.4295 0.0491 0.5348 -2.3147 -0.0916 0.2627 -2.1348 -0.1994 0.0117 -1.8993 -0.2695 -0.2044 -1.6213 -0.2962 -0.3746 -1.3277 -0.3459 -0.5103 -1.0765 -0.4564 -0.6868 -0.8988 -0.6110 -0.9136 -0.7856 -0.7836 -1.1676 -0.7110 -0.9993 -1.4008 -0.5831 -1.2381 -1.5842 -0.3978 -1.4724 -1.7176 -0.1660 -1.6904 -1.7936 0.0987 -1.8821 -1.8059 0.3832 -2.0359 -1.7564 0.6760 -2.1414 -1.6551 0.9644 -2.1903 -1.5087 1.2275 -2.1746 -1.3154 1.4463 -2.0963 -1.0852 1.6049 -1.9752 -0.8261 1.6980 -1.8241 -0.5511 1.7243 -1.6469 -0.2774 1.6823 -1.4445 -0.0239 1.5737 -1.2270 0.1951 1.4058 -1.0046 0.3664 1.2245 -0.7648 0.4958 1.1077 -0.5052 0.6561 1.0776 -0.2570 0.8668 1.1101 -0.0387 1.1085 1.2040 0.1644 1.3463 1.2941 0.4182 1.5320 1.3401 0.7116 1.6692 1.3396 1.0284 1.7508))
    ("8_19" 8 0.2364 (-0.9150 0.6290 0.4913 -0.8319 0.8537 0.5627 -0.7091 1.0651 0.6146 -0.5502 1.2542 0.6535 -0.3582 1.4122 0.6789 -0.1410 1.5352 0.6914 0.0950 1.6177 0.6920 0.3414 1.6581 0.6814 0.5907 1.6548 0.6620 0.8382 1.6253 0.6387 1.0856 1.5953 0.6154 1.3329 1.5652 0.5919 1.5793 1.5329 0.5618 1.8216 1.4922 0.5143 2.0559 1.4383 0.4452 2.2756 1.3630 0.3526 2.4725 1.2591 0.2390 2.6381 1.1236 0.1097 2.7663 0.9609 -0.0301 2.8523 0.7768 -0.1756 2.8934 0.5772 -0.3203 2.8881 0.3694 -0.4589 2.8366 0.1605 -0.5862 2.7406 -0.0415 -0.6978 2.6037 -0.2294 -0.7896 2.4310 -0.3964 -0.8584 2.2284 -0.5362 -0.9018 2.0036 -0.6443 -0.9175 1.7662 -0.7206 -0.9012 1.5268 -0.7702 -0.8489 1.2960 -0.8002 -0.7578 1.0830 -0.8171 -0.6280 0.8963 -0.8300 -0.4622 0.7419 -0.8471 -0.2664 0.6285 -0.8640 -0.0445 0.5304 -0.9139 0.1799 0.3847 -0.9521 0.3791 0.2067 -0.9575 0.5544 0.0190 -0.9156 0.7139 -0.1541 -0.8261 0.8703 -0.3034 -0.7238 1.0428 -0.4872 -0.6568 1.1978 -0.7063 -0.6084 1.3073 -0.9446 -0.5628 1.3671 -1.1867 -0.5024 1.3819 -1.4213 -0.4193 1.3589 -1.6395 -0.3136 1.2981 -1.8344 -0.1893 1.2029 -1.9988 -0.0490 1.0774 -2.1277 0.1026 0.9261 -2.2155 0.2629 0.7556 -2.2596 0.4267 0.5719 -2.2749 0.5904 0.3832 -2.2894 0.7542 0.1945 -2.3037 0.9181 0.0058 -2.3181 1.0818 -0.1829 -2.3262 1.2374 -0.3787 -2.3165 1.3731 -0.5886 -2.2810 1.4844 -0.8097 -2.2126 1.5678 -1.0351 -2.1073 1.6219 -1.2552 -1.9673 1.6467 -1.4608 -1.7972 1.6425 -1.6439 -1.6038 1.6082 -1.7984 -1.3936 1.5458 -1.9183 -1.1744 1.4574 -1.9996 -0.9543 1.3459 -2.0393 -0.7404 1.2165 -2.0353 -0.5405 1.0744 -1.9876 -0.3610 0.9257 -1.8974 -0.2086 0.7754 -1.7683 -0.0869 0.6306 -1.6048 0.0083 0.5045 -1.4111 0.0795 0.4053 -1.1930 0.1319 0.3415 -0.9570 0.1729 0.3186 -0.7115 0.2081 0.3388 -0.4648 0.2426 0.3843 -0.2212 0.3040 0.4080 0.0201 0.3650 0.3962 0.2623 0.4478 0.3597 0.4955 0.5486 0.3063 0.7181 0.6546 0.2195 0.9273 0.7478 0.0974 1.1245 0.8190 -0.0588 1.3063 0.8601 -0.2442 1.4687 0.8640 -0.4503 1.6100 0.8294 -0.6688 1.7264 0.7584 -0.8925 1.8124 0.6521 -1.1120 1.8668 0.5152 -1.3202 1.8867 0.3527 -1.5094 1.8713 0.1708 -1.6732 1.8206 -0.0251 -1.8045 1.7380 -0.2287 -1.8983 1.6273 -0.4319 -1.9515 1.4919 -0.6276 -1.9620 1.3368 -0.8116 -1.9300 1.1705 -0.9841 -1.8595 1.0038 -1.1462 -1.7570 0.8432 -1.3025 -1.6356 0.6900 -1.4585 -1.5121 0.5381 -1.6144 -1.3884 0.3863 -1.7693 -1.2643 0.2338 -1.9054 -1.1314 0.0714 -2.0122 -0.9831 -0.0993 -2.0812 -0.8159 -0.2719 -2.1069 -0.6318 -0.4390 -2.0876 -0.4375 -0.5950 -2.0251 -0.2395 -0.7343 -1.9224 -0.0437 -0.8508 -1.7827 0.1435 -0.9398 -1.6144 0.3196 -0.9955 -1.4333 0.4915 -0.9983 -1.2631 0.6649 -0.9414 -1.1312 0.8492 -0.8365 -0.9987 1.0446 -0.7543 -0.8315 1.2219 -0.6988 -0.6361 1.3748 -0.6679 -0.4185 1.4975 -0.6597 -0.1837 1.5830 -0.6672 0.0619 1.6269 -0.6830 0.3114 1.6270 -0.6986 0.5573 1.5826 -0.7053 0.7908 1.4936 -0.7013 1.0035 1.3632 -0.6864 1.1877 1.1963 -0.6608 1.3378 1.0018 -0.6152 1.4505 0.7939 -0.5347 1.5343 0.5920 -0.4137 1.5908 0.4154 -0.2466 1.6419 0.2716 -0.0485 1.7020 0.0995 0.1225 1.7577 -0.1027 0.2584 1.8086 -0.3274 0.3554 1.8449 -0.5680 0.4127 1.8581 -0.8168 0.4325 1.8421 -1.0659 0.4181 1.7911 -1.3069 0.3760 1.7010 -1.5317 0.3142 1.5735 -1.7322 0.2367 1.4117 -1.9012 0.1489 1.2218 -2.0325 0.0530 1.0108 -2.1212 -0.0473 0.7864 -2.1642 -0.1486 0.5554 -2.1602 -0.2440 0.3256 -2.1099 -0.3283 0.1045 -2.0157 -0.3971 -0.0991 -1.8804 -0.4491 -0.2776 -1.7089 -0.4835 -0.4255 -1.5079 -0.4978 -0.5436 -1.2877 -0.4874 -0.6340 -1.0573 -0.4515 -0.7001 -0.8240 -0.3900 -0.7610 -0.6006 -0.2957 -0.8375 -0.3998 -0.1681 -0.9141 -0.2138 -0.0194 -0.9562 -0.0263 0.1404 -0.9650 0.1797 0.2818 -0.9578 0.4012 0.3979))
    ("8_20" 8 0.2537 (-0.5909 1.6554 0.9538 -0.5030 1.8073 1.1686 -0.3724 1.9257 1.3830 -0.2041 2.0054 1.5887 -0.0046 2.0435 1.7778 0.2170 2.0365 1.9446 0.4512 1.9838 2.0838 0.6877 1.8862 2.1910 0.9159 1.7462 2.2639 1.1269 1.5696 2.3002 1.3154 1.3661 2.2948 1.4748 1.1440 2.2470 1.5983 0.9111 2.1605 1.7009 0.6754 2.0548 1.8035 0.4397 1.9491 1.9059 0.2040 1.8434 2.0086 -0.0318 1.7379 2.1110 -0.2674 1.6319 2.1969 -0.4970 1.5019 2.2525 -0.7082 1.3307 2.2731 -0.8951 1.1267 2.2575 -1.0515 0.8980 2.2031 -1.1729 0.6545 2.1128 -1.2534 0.4047 1.9920 -1.2885 0.1574 1.8477 -1.2747 -0.0792 1.6881 -1.2106 -0.2969 1.5237 -1.0958 -0.4886 1.3723 -0.9285 -0.6497 1.2670 -0.7132 -0.7883 1.1971 -0.5061 -0.9586 1.1035 -0.3434 -1.1630 0.9972 -0.2261 -1.3909 0.8855 -0.1364 -1.6290 0.7736 -0.0467 -1.8672 0.6595 0.0450 -2.1033 0.5220 0.1554 -2.3178 0.3517 0.2818 -2.4966 0.1482 0.4127 -2.6325 -0.0813 0.5415 -2.7204 -0.3268 0.6658 -2.7562 -0.5789 0.7805 -2.7387 -0.8283 0.8800 -2.6687 -1.0648 0.9618 -2.5488 -1.2800 1.0208 -2.3839 -1.4661 1.0539 -2.1808 -1.6164 1.0582 -1.9476 -1.7261 1.0312 -1.6941 -1.7931 0.9710 -1.4317 -1.8145 0.8801 -1.1704 -1.7940 0.7570 -0.9225 -1.7412 0.5989 -0.7007 -1.6683 0.4057 -0.5153 -1.5878 0.1811 -0.3737 -1.5090 -0.0681 -0.2807 -1.4760 -0.3351 -0.2144 -1.4878 -0.5946 -0.1170 -1.5189 -0.8304 0.0260 -1.5626 -1.0331 0.2103 -1.6088 -1.1950 0.4309 -1.6460 -1.3113 0.6801 -1.6630 -1.3807 0.9482 -1.6506 -1.4046 1.2243 -1.6046 -1.3857 1.4973 -1.5278 -1.3237 1.7567 -1.4208 -1.2230 1.9920 -1.2883 -1.0870 2.1944 -1.1348 -0.9215 2.3558 -0.9669 -0.7325 2.4701 -0.7902 -0.5279 2.5328 -0.6112 -0.3161 2.5413 -0.4366 -0.1053 2.4955 -0.2722 0.0953 2.3969 -0.1226 0.2775 2.2505 0.0165 0.4314 2.0660 0.1487 0.5556 1.8557 0.2772 0.6551 1.6303 0.4109 0.7486 1.4056 0.5575 0.8796 1.2100 0.6817 1.0478 1.0280 0.7743 1.1840 0.8049 0.8397 1.2738 0.5507 0.8635 1.3349 0.2810 0.8406 1.3692 0.0066 0.7761 1.3741 -0.2632 0.6709 1.3480 -0.5188 0.5311 1.2911 -0.7516 0.3614 1.2033 -0.9529 0.1697 1.0863 -1.1158 -0.0365 0.9432 -1.2344 -0.2454 0.7757 -1.3069 -0.4196 0.5648 -1.3512 -0.5420 0.3219 -1.4062 -0.6851 0.1016 -1.4952 -0.8723 -0.0876 -1.5735 -1.0954 -0.2432 -1.6283 -1.3445 -0.3634 -1.6512 -1.6077 -0.4495 -1.6340 -1.8711 -0.5086 -1.5698 -2.1220 -0.5452 -1.4571 -2.3503 -0.5601 -1.3000 -2.5475 -0.5517 -1.1050 -2.7053 -0.5214 -0.8788 -2.8170 -0.4725 -0.6295 -2.8773 -0.4098 -0.3661 -2.8829 -0.3376 -0.0982 -2.8340 -0.2629 0.1645 -2.7323 -0.1864 0.4111 -2.5819 -0.1140 0.6327 -2.3887 -0.0527 0.8222 -2.1604 -0.0060 0.9729 -1.9058 0.0220 1.0797 -1.6357 0.0210 1.1432 -1.3627 -0.0206 1.1704 -1.0993 -0.1079 1.1694 -0.8572 -0.2421 1.1503 -0.6411 -0.4156 1.1357 -0.4061 -0.5614 1.1539 -0.1406 -0.6406 1.1615 0.1349 -0.6622 1.1378 0.4040 -0.6392 1.0747 0.6538 -0.5728 0.9742 0.8730 -0.4665 0.8415 1.0549 -0.3317 0.6809 1.2214 -0.1689 0.5307 1.4246 -0.0109 0.4276 1.6579 0.0807 0.3090 1.8914 0.1184 0.1639 2.1077 0.1090 -0.0095 2.2951 0.0591 -0.2080 2.4455 -0.0273 -0.4246 2.5524 -0.1455 -0.6517 2.6097 -0.2871 -0.8833 2.6151 -0.4452 -1.1113 2.5680 -0.6133 -1.3270 2.4703 -0.7846 -1.5222 2.3254 -0.9516 -1.6899 2.1391 -1.1071 -1.8245 1.9187 -1.2463 -1.9195 1.6727 -1.3641 -1.9709 1.4114 -1.4571 -1.9770 1.1443 -1.5209 -1.9373 0.8816 -1.5524 -1.8536 0.6316 -1.5433 -1.7337 0.4029 -1.4913 -1.5855 0.2064 -1.4041 -1.4100 0.0506 -1.2888 -1.2114 -0.0591 -1.1496 -0.9979 -0.1186 -0.9905 -0.7784 -0.1288 -0.8068 -0.5711 -0.0946 -0.5916 -0.3994 -0.0667 -0.3520 -0.2619 -0.0714 -0.1027 -0.1395 -0.1071 0.1534 -0.0392 -0.2074 0.3946 0.0533 -0.3426 0.6157 0.1533 -0.4788 0.8350 0.2554 -0.5760 1.0567 0.3911 -0.6281 1.2727 0.5572 -0.6331 1.4749 0.7472))
    ("8_21" 8 0.2283 (-0.4819 0.6169 1.0043 -0.5027 0.3742 1.0927 -0.4876 0.1200 1.1420 -0.4370 -0.1340 1.1541 -0.3533 -0.3781 1.1279 -0.2406 -0.6027 1.0634 -0.1031 -0.7984 0.9631 0.0561 -0.9563 0.8327 0.2251 -1.0707 0.6730 0.3714 -1.1417 0.4712 0.4869 -1.1658 0.2403 0.5751 -1.1592 -0.0036 0.6638 -1.1938 -0.2449 0.8085 -1.2506 -0.4520 1.0006 -1.3005 -0.6189 1.2247 -1.3305 -0.7457 1.4695 -1.3312 -0.8312 1.7233 -1.2995 -0.8744 1.9745 -1.2350 -0.8758 2.2122 -1.1389 -0.8367 2.4258 -1.0129 -0.7607 2.6061 -0.8620 -0.6514 2.7457 -0.6920 -0.5140 2.8389 -0.5095 -0.3551 2.8811 -0.3218 -0.1811 2.8710 -0.1359 -0.0006 2.8094 0.0374 0.1823 2.6985 0.1931 0.3576 2.5432 0.3234 0.5192 2.3495 0.4238 0.6595 2.1248 0.4937 0.7684 1.8780 0.5363 0.8355 1.6201 0.5462 0.8613 1.3625 0.5189 0.8492 1.1155 0.4553 0.8019 0.8896 0.3584 0.7193 0.6942 0.2556 0.5838 0.5390 0.1626 0.3981 0.3773 0.0990 0.2062 0.1674 0.0700 0.0567 -0.0590 0.0833 -0.0692 -0.2779 0.1492 -0.1914 -0.4586 0.2666 -0.3348 -0.6098 0.4259 -0.4733 -0.7905 0.5821 -0.5737 -1.0038 0.7214 -0.6216 -1.2408 0.8257 -0.6353 -1.4931 0.8853 -0.6261 -1.7503 0.8973 -0.5956 -2.0021 0.8603 -0.5457 -2.2375 0.7778 -0.4747 -2.4458 0.6552 -0.3806 -2.6172 0.4971 -0.2671 -2.7459 0.3079 -0.1451 -2.8278 0.0939 -0.0236 -2.8602 -0.1366 0.0908 -2.8410 -0.3731 0.1954 -2.7701 -0.6046 0.2885 -2.6514 -0.8225 0.3638 -2.4899 -1.0182 0.4174 -2.2921 -1.1833 0.4473 -2.0666 -1.3113 0.4506 -1.8232 -1.3974 0.4260 -1.5731 -1.4398 0.3722 -1.3275 -1.4375 0.2890 -1.0985 -1.3922 0.1761 -0.8980 -1.3101 0.0336 -0.7406 -1.2027 -0.1419 -0.6424 -1.0989 -0.3582 -0.5573 -1.0231 -0.5913 -0.4444 -0.9464 -0.8118 -0.3000 -0.8346 -0.9957 -0.1325 -0.6917 -1.1326 0.0301 -0.5144 -1.2294 0.1791 -0.3091 -1.2834 0.3066 -0.0835 -1.2933 0.4079 0.1528 -1.2586 0.4786 0.3901 -1.1816 0.5173 0.6187 -1.0653 0.5227 0.8298 -0.9146 0.4934 1.0137 -0.7343 0.4718 1.1586 -0.5204 0.4923 1.2654 -0.2852 0.5669 1.3514 -0.0522 0.6177 1.4709 0.1723 0.6150 1.5963 0.3993 0.5631 1.7259 0.6180 0.4631 1.8463 0.8248 0.3187 1.9422 1.0176 0.1358 2.0081 1.1893 -0.0772 2.0399 1.3338 -0.3105 2.0338 1.4468 -0.5543 1.9901 1.5239 -0.7974 1.9090 1.5633 -1.0301 1.7945 1.5627 -1.2421 1.6502 1.5235 -1.4243 1.4820 1.4476 -1.5692 1.2970 1.3379 -1.6712 1.1036 1.1984 -1.7278 0.9065 1.0394 -1.7408 0.7063 0.8748 -1.7163 0.5047 0.7132 -1.6614 0.3030 0.5590 -1.6097 0.1053 0.3989 -1.5878 -0.0708 0.2097 -1.5975 -0.2179 -0.0037 -1.6481 -0.3213 -0.2360 -1.7357 -0.4597 -0.4364 -1.8046 -0.6491 -0.5994 -1.8344 -0.8704 -0.7311 -1.8202 -1.1085 -0.8327 -1.7603 -1.3501 -0.9055 -1.6556 -1.5833 -0.9496 -1.5106 -1.7978 -0.9646 -1.3306 -1.9841 -0.9522 -1.1248 -2.1364 -0.9111 -0.9024 -2.2495 -0.8402 -0.6739 -2.3196 -0.7395 -0.4471 -2.3490 -0.6164 -0.2213 -2.3714 -0.4899 0.0044 -2.3939 -0.3633 0.2299 -2.4160 -0.2363 0.4556 -2.4384 -0.1096 0.6840 -2.4357 0.0134 0.9121 -2.3818 0.1244 1.1315 -2.2797 0.2178 1.3320 -2.1336 0.2936 1.5033 -1.9479 0.3522 1.6377 -1.7295 0.3909 1.7300 -1.4877 0.4073 1.7774 -1.2331 0.3956 1.7792 -0.9775 0.3519 1.7398 -0.7348 0.2698 1.6702 -0.5222 0.1394 1.6199 -0.3455 -0.0435 1.6124 -0.1441 -0.2054 1.6204 0.0873 -0.3226 1.6496 0.3341 -0.3968 1.6908 0.5861 -0.4443 1.7311 0.8384 -0.4917 1.7458 1.0919 -0.5454 1.7241 1.3440 -0.6031 1.6614 1.5897 -0.6581 1.5539 1.8218 -0.7015 1.4037 2.0320 -0.7238 1.2169 2.2119 -0.7226 1.0013 2.3539 -0.6980 0.7662 2.4524 -0.6502 0.5209 2.5028 -0.5826 0.2762 2.5034 -0.4967 0.0424 2.4544 -0.3957 -0.1700 2.3583 -0.2821 -0.3518 2.2196 -0.1598 -0.4948 2.0454 -0.0315 -0.5928 1.8435 0.0987 -0.6428 1.6285 0.2348 -0.6438 1.4141 0.3809 -0.5912 1.2066 0.5270 -0.5089 1.0275 0.6957 -0.4729 0.8364 0.8667))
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
