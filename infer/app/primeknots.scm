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
;;   · 每个纽结的中心线以 Knot Atlas《Database of Ideal Knots》（Brian Gilbert）的
;;     Fourier 级数重建为基础（最小绳长比的理想构型，512 点 SONO 结果拟合到 256 阶）。
;;     原始 Fourier 数据含 512 点折线拟合的高频坐标波纹（幅度很小但曲率放大 k² 后会
;;     在管面形成小曲率扭动），因此烘焙前在弧长参数域做四阶低通正则化，截止阶数
;;     按交叉数自适应取 2×c（c=3..8）：既去掉高频扭动又保留宏观构型；
;;     torus 纽结的数据库构型是随机 SONO 得到的破缺对称局部极小，因此
;;     3_1 直接采用与独立三叶结 App 相同的解析参数方程（精确三重对称、解析光滑），
;;     5_1/7_1/8_19 改用精确旋转对称环面结参数（T(2,5)、T(2,7)、T(3,4)，按理想厚度归一化），
;;     使 5_1 五重、7_1 七重、8_19 四重旋转对称。
;;     所有中心线按弧长均匀重采样为 160 环，取细管半径（0.18×绳径），
;;     并归一化到统一屏幕尺寸后烘焙在下方 KNOTS 表中（扁平 x y z ... 列表）。
;;   · 物理松弛演示：以上述理想构型为目标平衡态（形状记忆锚定弹簧），先由平滑环境
;;     形变生成同一拓扑的初始构型，再用「链边弹簧 + 目标曲率弯曲弹簧 + 非邻接软排斥
;;     + 锚定弹簧」的过阻尼弹性网络动力学松弛回理想形状；松弛结束后 snap 到精确目标，
;;     保留静态对称构型（无持续果冻式振动）。管面按局部弹性势能做暖色→原渐变热图，
;;     叠加力矢量箭头与左上角能量曲线/步数 HUD；切换纽结或按底栏「松弛」可重播过程。
;;   · 运行时按当前选中纽结的中心线扫出圆管网格（NSIDE=18 边形截面）：
;;     截面标架采用旋转最小化平行输运（build_ring_frames）：逐环把上一环法线投影到
;;     当前切线垂直平面，并在闭环处按 holonomy 扭转均匀修正，避免以固定全局 Z 为
;;     参考系时切线接近 ±Z 造成的法线翻折/突扭（即旧实现稳态“小曲率扭动”的根因）；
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
(define BTNGAP 4)
(define BTM 4)                     ; 底栏按钮左右边距（与按钮间隔相等）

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
(define FTX #null) (define FTY #null) (define FTZ #null)
(define FNX #null) (define FNY #null) (define FNZ #null)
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

      ;; 底栏四枚按钮：等宽铺满底栏，左右边距与三处按钮间距一致、均匀分布
      ;; 宽度先取 floor(可用宽度/4)，余下 0–3px 依次分给前几枚，保证总宽精确填满
      (set! BTPAD (u 2))
      (set! BTH (max2 1 (min2 (- BAR_H (* 2 (u 2))) (+ LH (u 4)))))
      (set! BTM (u 4))
      (set! BTNGAP (u 4))
      (set! avail (- (- SW (* 2 BTM)) (* 3 BTNGAP)))
      (if (< avail 1) (set! ok 0) #f)
      (set! BW1 (Math.floor (/ avail 4.0)))
      (set! BW2 BW1) (set! BW3 BW1) (set! BW4 BW1)
      (set! avail (- avail (* 4 BW1)))
      (if (> avail 0.5)
          { (set! BW1 (+ BW1 1)) (set! avail (- avail 1)) }
          #f)
      (if (> avail 0.5)
          { (set! BW2 (+ BW2 1)) (set! avail (- avail 1)) }
          #f)
      (if (> avail 0.5)
          { (set! BW3 (+ BW3 1)) (set! avail (- avail 1)) }
          #f)
      (if (> avail 0.5)
          { (set! BW4 (+ BW4 1)) (set! avail (- avail 1)) }
          #f)
      (set! BTN_Y (+ BOT_Y (Math.floor (/ (- BAR_H BTH) 2.0))))
      (set! BX1 (+ BTM 0.0))
      (set! BX2 (+ (+ BX1 BW1) BTNGAP))
      (set! BX3 (+ (+ BX2 BW2) BTNGAP))
      (set! BX4 (+ (+ BX3 BW3) BTNGAP))
      (if (< BW1 (+ (max2 (tw "上一个") (max2 (tw "列表")
                          (max2 (tw "下一个") (tw "松弛"))))
                    (* 2 BTPAD)))
          (set! ok 0)
          #f)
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
      (set! FTX (zero_list MAX_NSEG)) (set! FTY (zero_list MAX_NSEG)) (set! FTZ (zero_list MAX_NSEG))
      (set! FNX (zero_list MAX_NSEG)) (set! FNY (zero_list MAX_NSEG)) (set! FNZ (zero_list MAX_NSEG))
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

;; 旋转最小化标架（rotation-minimizing frame）：沿中心线平行输运法线，避免以全局 Z
;; 为参考在切线接近 ±Z 时法线翻折/突扭；闭环处再按弧长均匀分配 holonomy 扭转，
;; 使首尾截面标架无缝闭合。
(define build_ring_frames
  (lambda (n stride)
    (define i 0) (define im 0) (define ip 0)
    (define idx 0) (define idxm 0) (define idxp 0)
    (define tx 0.0) (define ty 0.0) (define tz 0.0) (define tl 0.0)
    (define px 0.0) (define py 0.0) (define pz 0.0)
    (define nx 0.0) (define ny 0.0) (define nz 0.0) (define nl 0.0)
    (define dot 0.0) (define ax 0.0) (define ay 0.0) (define az 0.0)
    (define refx 0.0) (define refy 0.0) (define refz 0.0)
    (define nendx 0.0) (define nendy 0.0) (define nendz 0.0)
    (define n0x 0.0) (define n0y 0.0) (define n0z 0.0)
    (define dot2 0.0)
    (define cx 0.0) (define cy 0.0) (define cz 0.0)
    (define alpha 0.0) (define th 0.0) (define cs 0.0) (define sn 0.0)
    (define nx2 0.0) (define ny2 0.0) (define nz2 0.0)
    {
      ;; 1) 逐环切线 + 把上一环法线投影到当前切线垂直平面（平行输运）
      (set! i 0)
      (while (< i n)
        {
          (set! im (- i 1)) (if (< im 0) (set! im (- n 1)) #f)
          (set! ip (+ i 1)) (if (>= ip n) (set! ip 0) #f)
          (set! idx (* i stride))
          (set! idxm (* im stride))
          (set! idxp (* ip stride))
          (set! tx (- (get_item PX idxp) (get_item PX idxm)))
          (set! ty (- (get_item PY idxp) (get_item PY idxm)))
          (set! tz (- (get_item PZ idxp) (get_item PZ idxm)))
          (set! tl (Math.sqrt (+ (* tx tx) (+ (* ty ty) (* tz tz)))))
          (if (< tl 1e-9) (set! tl 1.0) #f)
          (set! tx (/ tx tl)) (set! ty (/ ty tl)) (set! tz (/ tz tl))
          (set_item! FTX i tx) (set_item! FTY i ty) (set_item! FTZ i tz)
          (if (== i 0)
              {
                ;; 初始法线：挑与首切线最不共线的坐标轴作参考
                (set! ax (Math.abs tx)) (set! ay (Math.abs ty)) (set! az (Math.abs tz))
                (if (and (<= ax ay) (<= ax az))
                    { (set! refx 1.0) (set! refy 0.0) (set! refz 0.0) }
                    (if (<= ay az)
                        { (set! refx 0.0) (set! refy 1.0) (set! refz 0.0) }
                        { (set! refx 0.0) (set! refy 0.0) (set! refz 1.0) }))
                (set! dot (+ (* refx tx) (+ (* refy ty) (* refz tz))))
                (set! nx (- refx (* dot tx)))
                (set! ny (- refy (* dot ty)))
                (set! nz (- refz (* dot tz)))
              }
              {
                (set! px (get_item FNX (- i 1)))
                (set! py (get_item FNY (- i 1)))
                (set! pz (get_item FNZ (- i 1)))
                (set! dot (+ (* px tx) (+ (* py ty) (* pz tz))))
                (set! nx (- px (* dot tx)))
                (set! ny (- py (* dot ty)))
                (set! nz (- pz (* dot tz)))
              })
          (set! nl (Math.sqrt (+ (* nx nx) (+ (* ny ny) (* nz nz)))))
          (if (< nl 1e-9)
              { (set! nx 1.0) (set! ny 0.0) (set! nz 0.0) (set! nl 1.0) }
              #f)
          (set! nx (/ nx nl)) (set! ny (/ ny nl)) (set! nz (/ nz nl))
          (set_item! FNX i nx) (set_item! FNY i ny) (set_item! FNZ i nz)
          (set! i (+ i 1))
        })

      ;; 2) 闭环 holonomy 扭转：把末环法线输运回首切线，求与首法线的有符号夹角
      (set! tx (get_item FTX 0)) (set! ty (get_item FTY 0)) (set! tz (get_item FTZ 0))
      (set! nx (get_item FNX (- n 1))) (set! ny (get_item FNY (- n 1))) (set! nz (get_item FNZ (- n 1)))
      (set! dot (+ (* nx tx) (+ (* ny ty) (* nz tz))))
      (set! nendx (- nx (* dot tx)))
      (set! nendy (- ny (* dot ty)))
      (set! nendz (- nz (* dot tz)))
      (set! nl (Math.sqrt (+ (* nendx nendx) (+ (* nendy nendy) (* nendz nendz)))))
      (if (< nl 1e-9) (set! nl 1.0) #f)
      (set! nendx (/ nendx nl)) (set! nendy (/ nendy nl)) (set! nendz (/ nendz nl))
      (set! n0x (get_item FNX 0)) (set! n0y (get_item FNY 0)) (set! n0z (get_item FNZ 0))
      (set! cx (- (* nendy n0z) (* nendz n0y)))
      (set! cy (- (* nendz n0x) (* nendx n0z)))
      (set! cz (- (* nendx n0y) (* nendy n0x)))
      (set! dot (+ (* tx cx) (+ (* ty cy) (* tz cz))))
      (set! dot2 (+ (* nendx n0x) (+ (* nendy n0y) (* nendz n0z))))
      (set! alpha (Math.atan2 dot dot2))

      ;; 3) 把修正角按环序均匀转回每环法线（绕各自切线旋转，保持法线垂直于切线）
      (set! i 0)
      (while (< i n)
        {
          (set! th (* alpha (/ (+ i 0.0) (+ n 0.0))))
          (set! cs (Math.cos th)) (set! sn (Math.sin th))
          (set! tx (get_item FTX i)) (set! ty (get_item FTY i)) (set! tz (get_item FTZ i))
          (set! nx (get_item FNX i)) (set! ny (get_item FNY i)) (set! nz (get_item FNZ i))
          (set! cx (- (* ty nz) (* tz ny)))
          (set! cy (- (* tz nx) (* tx nz)))
          (set! cz (- (* tx ny) (* ty nx)))
          (set! nx2 (+ (* nx cs) (* cx sn)))
          (set! ny2 (+ (* ny cs) (* cy sn)))
          (set! nz2 (+ (* nz cs) (* cz sn)))
          (set_item! FNX i nx2) (set_item! FNY i ny2) (set_item! FNZ i nz2)
          (set! i (+ i 1))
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

      (build_ring_frames N 1)
      (set! i 0)
      (while (< i N)
        {
          (set! x (get_item PX i)) (set! y (get_item PY i)) (set! z (get_item PZ i))
          (set! tx (get_item FTX i)) (set! ty (get_item FTY i)) (set! tz (get_item FTZ i))
          (set! nx (get_item FNX i)) (set! ny (get_item FNY i)) (set! nz (get_item FNZ i))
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

      (build_ring_frames PREV_N PREV_STRIDE)
      (set! i 0)
      (while (< i PREV_N)
        {
          (set! ii (* i PREV_STRIDE))
          (set! x (get_item PX ii)) (set! y (get_item PY ii)) (set! z (get_item PZ ii))
          (set! tx (get_item FTX i)) (set! ty (get_item FTY i)) (set! tz (get_item FTZ i))
          (set! nx (get_item FNX i)) (set! ny (get_item FNY i)) (set! nz (get_item FNZ i))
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
    ("3_1" 3 0.3138 (0.0000 -0.9239 0.0000 0.1427 -0.9209 -0.0856 0.2855 -0.9116 -0.1707 0.4282 -0.8960 -0.2549 0.5710 -0.8740 -0.3376 0.7136 -0.8453 -0.4184 0.8562 -0.8098 -0.4966 0.9985 -0.7670 -0.5715 1.1405 -0.7166 -0.6424 1.2817 -0.6582 -0.7083 1.4218 -0.5912 -0.7682 1.5602 -0.5151 -0.8206 1.6960 -0.4293 -0.8642 1.8280 -0.3336 -0.8972 1.9546 -0.2276 -0.9177 2.0738 -0.1117 -0.9239 2.1833 0.0132 -0.9140 2.2804 0.1455 -0.8872 2.3629 0.2831 -0.8433 2.4292 0.4232 -0.7831 2.4785 0.5635 -0.7084 2.5106 0.7016 -0.6214 2.5260 0.8359 -0.5245 2.5256 0.9652 -0.4198 2.5101 1.0888 -0.3094 2.4803 1.2059 -0.1951 2.4368 1.3163 -0.0784 2.3801 1.4195 0.0392 2.3105 1.5150 0.1564 2.2282 1.6022 0.2717 2.1332 1.6806 0.3836 2.0256 1.7492 0.4904 1.9056 1.8068 0.5901 1.7737 1.8524 0.6807 1.6309 1.8846 0.7597 1.4789 1.9023 0.8250 1.3201 1.9047 0.8745 1.1575 1.8918 0.9070 0.9942 1.8642 0.9224 0.8331 1.8230 0.9214 0.6762 1.7699 0.9055 0.5251 1.7065 0.8765 0.3806 1.6344 0.8362 0.2432 1.5549 0.7866 0.1127 1.4690 0.7290 -0.0107 1.3776 0.6650 -0.1275 1.2813 0.5957 -0.2378 1.1808 0.5220 -0.3419 1.0763 0.4448 -0.4400 0.9682 0.3648 -0.5323 0.8567 0.2826 -0.6190 0.7420 0.1989 -0.7002 0.6240 0.1140 -0.7761 0.5030 0.0285 -0.8465 0.3789 -0.0571 -0.9117 0.2516 -0.1424 -0.9714 0.1213 -0.2269 -1.0255 -0.0123 -0.3102 -1.0740 -0.1491 -0.3917 -1.1166 -0.2892 -0.4709 -1.1529 -0.4327 -0.5470 -1.1825 -0.5796 -0.6193 -1.2050 -0.7300 -0.6870 -1.2198 -0.8837 -0.7490 -1.2261 -1.0407 -0.8041 -1.2230 -1.2004 -0.8508 -1.2097 -1.3621 -0.8875 -1.1852 -1.5248 -0.9124 -1.1487 -1.6867 -0.9235 -1.0995 -1.8456 -0.9192 -1.0376 -1.9985 -0.8981 -0.9635 -2.1424 -0.8598 -0.8785 -2.2744 -0.8049 -0.7844 -2.3923 -0.7348 -0.6829 -2.4945 -0.6517 -0.5758 -2.5805 -0.5578 -0.4646 -2.6502 -0.4554 -0.3506 -2.7038 -0.3467 -0.2347 -2.7417 -0.2336 -0.1176 -2.7643 -0.1175 0.0000 -2.7718 0.0000 0.1176 -2.7643 0.1175 0.2347 -2.7417 0.2336 0.3506 -2.7038 0.3467 0.4646 -2.6502 0.4554 0.5758 -2.5805 0.5578 0.6829 -2.4945 0.6517 0.7844 -2.3923 0.7348 0.8785 -2.2744 0.8049 0.9635 -2.1424 0.8598 1.0376 -1.9985 0.8981 1.0995 -1.8456 0.9192 1.1487 -1.6867 0.9235 1.1852 -1.5248 0.9124 1.2097 -1.3621 0.8875 1.2230 -1.2004 0.8508 1.2261 -1.0407 0.8041 1.2198 -0.8837 0.7490 1.2050 -0.7300 0.6870 1.1825 -0.5796 0.6193 1.1529 -0.4327 0.5470 1.1166 -0.2892 0.4709 1.0740 -0.1491 0.3917 1.0255 -0.0123 0.3102 0.9714 0.1213 0.2269 0.9117 0.2516 0.1424 0.8465 0.3789 0.0571 0.7761 0.5030 -0.0285 0.7002 0.6240 -0.1140 0.6190 0.7420 -0.1989 0.5323 0.8567 -0.2826 0.4400 0.9682 -0.3648 0.3419 1.0763 -0.4448 0.2378 1.1808 -0.5220 0.1275 1.2813 -0.5957 0.0107 1.3776 -0.6650 -0.1127 1.4690 -0.7290 -0.2432 1.5549 -0.7866 -0.3806 1.6344 -0.8362 -0.5251 1.7065 -0.8765 -0.6762 1.7699 -0.9055 -0.8331 1.8230 -0.9214 -0.9942 1.8642 -0.9224 -1.1575 1.8918 -0.9070 -1.3201 1.9047 -0.8745 -1.4789 1.9023 -0.8250 -1.6309 1.8846 -0.7597 -1.7737 1.8524 -0.6807 -1.9056 1.8068 -0.5901 -2.0256 1.7492 -0.4904 -2.1332 1.6806 -0.3836 -2.2282 1.6022 -0.2717 -2.3105 1.5150 -0.1564 -2.3801 1.4195 -0.0392 -2.4368 1.3163 0.0784 -2.4803 1.2059 0.1951 -2.5101 1.0888 0.3094 -2.5256 0.9652 0.4198 -2.5260 0.8359 0.5245 -2.5106 0.7016 0.6214 -2.4785 0.5635 0.7084 -2.4292 0.4232 0.7831 -2.3629 0.2831 0.8433 -2.2804 0.1455 0.8872 -2.1833 0.0132 0.9140 -2.0738 -0.1117 0.9239 -1.9546 -0.2276 0.9177 -1.8280 -0.3336 0.8972 -1.6960 -0.4293 0.8642 -1.5602 -0.5151 0.8206 -1.4218 -0.5912 0.7682 -1.2817 -0.6582 0.7083 -1.1405 -0.7166 0.6424 -0.9985 -0.7670 0.5715 -0.8562 -0.8098 0.4966 -0.7136 -0.8453 0.4184 -0.5710 -0.8740 0.3376 -0.4282 -0.8960 0.2549 -0.2855 -0.9116 0.1707 -0.1427 -0.9209 0.0856))
    ("4_1" 4 0.3062 (-0.7844 0.0346 1.4795 -0.7632 0.2006 1.3442 -0.7159 0.3643 1.2129 -0.6446 0.5252 1.0891 -0.5520 0.6828 0.9753 -0.4415 0.8364 0.8726 -0.3164 0.9852 0.7804 -0.1792 1.1286 0.6968 -0.0324 1.2653 0.6189 0.1225 1.3943 0.5431 0.2839 1.5139 0.4656 0.4503 1.6225 0.3829 0.6201 1.7180 0.2913 0.7913 1.7981 0.1883 0.9611 1.8602 0.0716 1.1266 1.9020 -0.0595 1.2841 1.9214 -0.2047 1.4301 1.9174 -0.3627 1.5614 1.8893 -0.5308 1.6752 1.8378 -0.7060 1.7694 1.7639 -0.8847 1.8424 1.6692 -1.0636 1.8935 1.5558 -1.2391 1.9222 1.4257 -1.4081 1.9283 1.2813 -1.5675 1.9123 1.1250 -1.7145 1.8746 0.9592 -1.8464 1.8163 0.7865 -1.9607 1.7386 0.6095 -2.0552 1.6429 0.4311 -2.1280 1.5311 0.2541 -2.1776 1.4052 0.0815 -2.2029 1.2672 -0.0837 -2.2033 1.1195 -0.2382 -2.1791 0.9640 -0.3790 -2.1311 0.8028 -0.5030 -2.0610 0.6376 -0.6075 -1.9710 0.4700 -0.6899 -1.8641 0.3014 -0.7480 -1.7437 0.1328 -0.7802 -1.6140 -0.0349 -0.7856 -1.4793 -0.2010 -0.7640 -1.3442 -0.3648 -0.7164 -1.2130 -0.5257 -0.6448 -1.0893 -0.6833 -0.5520 -0.9758 -0.8368 -0.4414 -0.8732 -0.9857 -0.3162 -0.7811 -1.1290 -0.1790 -0.6975 -1.2658 -0.0322 -0.6196 -1.3948 0.1227 -0.5438 -1.5145 0.2839 -0.4663 -1.6233 0.4502 -0.3835 -1.7189 0.6199 -0.2919 -1.7991 0.7910 -0.1887 -1.8614 0.9607 -0.0719 -1.9033 1.1260 0.0593 -1.9230 1.2833 0.2047 -1.9191 1.4292 0.3628 -1.8912 1.5604 0.5311 -1.8398 1.6740 0.7064 -1.7660 1.7681 0.8852 -1.6714 1.8411 1.0641 -1.5580 1.8922 1.2397 -1.4280 1.9209 1.4087 -1.2835 1.9272 1.5680 -1.1271 1.9113 1.7149 -0.9612 1.8738 1.8466 -0.7883 1.8157 1.9608 -0.6112 1.7381 2.0552 -0.4326 1.6426 2.1279 -0.2554 1.5310 2.1773 -0.0827 1.4052 2.2025 0.0826 1.2674 2.2029 0.2372 1.1198 2.1786 0.3781 0.9644 2.1306 0.5022 0.8033 2.0604 0.6068 0.6382 1.9703 0.6893 0.4707 1.8634 0.7475 0.3022 1.7430 0.7799 0.1336 1.6132 0.7853 -0.0341 1.4785 0.7639 -0.2002 1.3434 0.7163 -0.3640 1.2122 0.6447 -0.5249 1.0886 0.5520 -0.6825 0.9751 0.4413 -0.8361 0.8726 0.3159 -0.9849 0.7806 0.1786 -1.1283 0.6972 0.0316 -1.2650 0.6195 -0.1233 -1.3939 0.5438 -0.2848 -1.5136 0.4666 -0.4513 -1.6222 0.3839 -0.6211 -1.7177 0.2925 -0.7923 -1.7978 0.1896 -0.9622 -1.8600 0.0730 -1.1277 -1.9019 -0.0580 -1.2852 -1.9215 -0.2032 -1.4313 -1.9175 -0.3611 -1.5626 -1.8896 -0.5293 -1.6764 -1.8382 -0.7045 -1.7706 -1.7644 -0.8833 -1.8437 -1.6699 -1.0622 -1.8948 -1.5566 -1.2378 -1.9235 -1.4267 -1.4069 -1.9297 -1.2824 -1.5664 -1.9136 -1.1262 -1.7136 -1.8760 -0.9606 -1.8456 -1.8177 -0.7880 -1.9601 -1.7398 -0.6112 -2.0548 -1.6441 -0.4329 -2.1279 -1.5322 -0.2560 -2.1777 -1.4061 -0.0835 -2.2033 -1.2681 0.0815 -2.2040 -1.1202 0.2360 -2.1800 -0.9646 0.3767 -2.1322 -0.8033 0.5007 -2.0623 -0.6381 0.6053 -1.9724 -0.4706 0.6877 -1.8655 -0.3020 0.7460 -1.7452 -0.1334 0.7784 -1.6154 0.0342 0.7841 -1.4806 0.2002 0.7628 -1.3453 0.3639 0.7155 -1.2140 0.5249 0.6443 -1.0901 0.6824 0.5518 -0.9763 0.8361 0.4415 -0.8736 0.9851 0.3165 -0.7813 1.1286 0.1796 -0.6976 1.2655 0.0330 -0.6196 1.3947 -0.1217 -0.5437 1.5146 -0.2828 -0.4662 1.6234 -0.4491 -0.3834 1.7192 -0.6187 -0.2918 1.7995 -0.7897 -0.1887 1.8619 -0.9594 -0.0720 1.9039 -1.1247 0.0592 1.9236 -1.2822 0.2045 1.9198 -1.4281 0.3626 1.8920 -1.5593 0.5308 1.8406 -1.6731 0.7060 1.7669 -1.7672 0.8849 1.6724 -1.8403 1.0638 1.5590 -1.8914 1.2394 1.4291 -1.9201 1.4085 1.2848 -1.9264 1.5679 1.1285 -1.9104 1.7150 0.9627 -1.8729 1.8469 0.7899 -1.8147 1.9612 0.6129 -1.7371 2.0557 0.4344 -1.6416 2.1286 0.2573 -1.5299 2.1782 0.0846 -1.4041 2.2035 -0.0807 -1.2663 2.2040 -0.2353 -1.1187 2.1798 -0.3762 -0.9634 2.1318 -0.5005 -0.8023 2.0617 -0.6052 -0.6373 1.9717 -0.6878 -0.4699 1.8647 -0.7462 -0.3014 1.7443 -0.7787 -0.1329 1.6144))
    ("5_1" 5 0.2571 (2.8630 0.0000 0.0000 2.8473 0.1868 0.1167 2.8004 0.3700 0.2308 2.7230 0.5459 0.3397 2.6164 0.7108 0.4406 2.4823 0.8615 0.5306 2.3233 0.9945 0.6066 2.1426 1.1071 0.6651 1.9445 1.1970 0.7027 1.7341 1.2629 0.7157 1.5180 1.3051 0.7008 1.3030 1.3259 0.6551 1.0965 1.3303 0.5772 0.9049 1.3259 0.4675 0.7324 1.3227 0.3297 0.5794 1.3315 0.1706 0.4424 1.3614 0.0000 0.3139 1.4178 -0.1706 0.1850 1.5006 -0.3297 0.0473 1.6046 -0.4675 -0.1052 1.7207 -0.5772 -0.2748 1.8386 -0.6551 -0.4610 1.9481 -0.7008 -0.6607 2.0410 -0.7157 -0.8695 2.1113 -0.7027 -1.0827 2.1550 -0.6651 -1.2950 2.1702 -0.6066 -1.5019 2.1560 -0.5306 -1.6989 2.1130 -0.4406 -1.8821 2.0422 -0.3397 -2.0481 1.9454 -0.2308 -2.1937 1.8247 -0.1167 -2.3162 1.6828 0.0000 -2.4133 1.5224 0.1167 -2.4830 1.3467 0.2308 -2.5238 1.1590 0.3397 -2.5345 0.9628 0.4406 -2.5146 0.7621 0.5306 -2.4641 0.5610 0.6066 -2.3841 0.3637 0.6651 -2.2766 0.1746 0.7027 -2.1452 -0.0024 0.7157 -1.9952 -0.1636 0.7008 -1.8335 -0.3068 0.6551 -1.6690 -0.4317 0.5772 -1.5114 -0.5408 0.4675 -1.3700 -0.6397 0.3297 -1.2514 -0.7367 0.1706 -1.1581 -0.8414 0.0000 -1.0873 -0.9625 -0.1706 -1.0317 -1.1053 -0.3297 -0.9814 -1.2703 -0.4675 -0.9263 -1.4539 -0.5772 -0.8584 -1.6489 -0.6551 -0.7721 -1.8470 -0.7008 -0.6652 -2.0395 -0.7157 -0.5375 -2.2192 -0.7027 -0.3908 -2.3798 -0.6651 -0.2279 -2.5169 -0.6066 -0.0522 -2.6271 -0.5306 0.1325 -2.7080 -0.4406 0.3223 -2.7584 -0.3397 0.5135 -2.7777 -0.2308 0.7022 -2.7656 -0.1167 0.8847 -2.7228 0.0000 1.0575 -2.6502 0.1167 1.2172 -2.5490 0.2308 1.3606 -2.4211 0.3397 1.4846 -2.2687 0.4406 1.5864 -2.0946 0.5306 1.6638 -1.9023 0.6066 1.7150 -1.6956 0.6651 1.7392 -1.4794 0.7027 1.7369 -1.2590 0.7157 1.7103 -1.0404 0.7008 1.6637 -0.8295 0.6551 1.6040 -0.6317 0.5772 1.5406 -0.4509 0.4675 1.4843 -0.2878 0.3297 1.4454 -0.1396 0.1706 1.4315 0.0000 0.0000 1.4454 0.1396 -0.1706 1.4843 0.2878 -0.3297 1.5406 0.4509 -0.4675 1.6040 0.6317 -0.5772 1.6637 0.8295 -0.6551 1.7103 1.0404 -0.7008 1.7369 1.2590 -0.7157 1.7392 1.4794 -0.7027 1.7150 1.6956 -0.6651 1.6638 1.9023 -0.6066 1.5864 2.0946 -0.5306 1.4846 2.2687 -0.4406 1.3606 2.4211 -0.3397 1.2172 2.5490 -0.2308 1.0575 2.6502 -0.1167 0.8847 2.7228 0.0000 0.7022 2.7656 0.1167 0.5135 2.7777 0.2308 0.3223 2.7584 0.3397 0.1325 2.7080 0.4406 -0.0522 2.6271 0.5306 -0.2279 2.5169 0.6066 -0.3908 2.3798 0.6651 -0.5375 2.2192 0.7027 -0.6652 2.0395 0.7157 -0.7721 1.8470 0.7008 -0.8584 1.6489 0.6551 -0.9263 1.4539 0.5772 -0.9814 1.2703 0.4675 -1.0317 1.1053 0.3297 -1.0873 0.9625 0.1706 -1.1581 0.8414 0.0000 -1.2514 0.7367 -0.1706 -1.3700 0.6397 -0.3297 -1.5114 0.5408 -0.4675 -1.6690 0.4317 -0.5772 -1.8335 0.3068 -0.6551 -1.9952 0.1636 -0.7008 -2.1452 0.0024 -0.7157 -2.2766 -0.1746 -0.7027 -2.3841 -0.3637 -0.6651 -2.4641 -0.5610 -0.6066 -2.5146 -0.7621 -0.5306 -2.5345 -0.9628 -0.4406 -2.5238 -1.1590 -0.3397 -2.4830 -1.3467 -0.2308 -2.4133 -1.5224 -0.1167 -2.3162 -1.6828 0.0000 -2.1937 -1.8247 0.1167 -2.0481 -1.9454 0.2308 -1.8821 -2.0422 0.3397 -1.6989 -2.1130 0.4406 -1.5019 -2.1560 0.5306 -1.2950 -2.1702 0.6066 -1.0827 -2.1550 0.6651 -0.8695 -2.1113 0.7027 -0.6607 -2.0410 0.7157 -0.4610 -1.9481 0.7008 -0.2748 -1.8386 0.6551 -0.1052 -1.7207 0.5772 0.0473 -1.6046 0.4675 0.1850 -1.5006 0.3297 0.3139 -1.4178 0.1706 0.4424 -1.3614 0.0000 0.5794 -1.3315 -0.1706 0.7324 -1.3227 -0.3297 0.9049 -1.3259 -0.4675 1.0965 -1.3303 -0.5772 1.3030 -1.3259 -0.6551 1.5180 -1.3051 -0.7008 1.7341 -1.2629 -0.7157 1.9445 -1.1970 -0.7027 2.1426 -1.1071 -0.6651 2.3233 -0.9945 -0.6066 2.4823 -0.8615 -0.5306 2.6164 -0.7108 -0.4406 2.7230 -0.5459 -0.3397 2.8004 -0.3700 -0.2308 2.8473 -0.1868 -0.1167))
    ("5_2" 5 0.2423 (0.1926 2.1716 -0.9989 0.0408 2.1528 -0.8681 -0.0980 2.1063 -0.7300 -0.2194 2.0348 -0.5863 -0.3191 1.9415 -0.4384 -0.3933 1.8309 -0.2875 -0.4388 1.7084 -0.1345 -0.4536 1.5802 0.0200 -0.4373 1.4530 0.1751 -0.3918 1.3328 0.3300 -0.3210 1.2237 0.4837 -0.2300 1.1270 0.6351 -0.1237 1.0413 0.7832 -0.0060 0.9628 0.9266 0.1198 0.8862 1.0640 0.2511 0.8057 1.1938 0.3853 0.7157 1.3141 0.5195 0.6115 1.4222 0.6502 0.4895 1.5148 0.7735 0.3484 1.5883 0.8853 0.1891 1.6394 0.9821 0.0146 1.6657 1.0609 -0.1706 1.6659 1.1199 -0.3612 1.6401 1.1581 -0.5522 1.5892 1.1746 -0.7385 1.5151 1.1691 -0.9158 1.4199 1.1413 -1.0798 1.3066 1.0910 -1.2268 1.1786 1.0185 -1.3535 1.0401 0.9241 -1.4574 0.8958 0.8093 -1.5370 0.7510 0.6761 -1.5925 0.6107 0.5272 -1.6256 0.4793 0.3662 -1.6395 0.3591 0.1965 -1.6383 0.2507 0.0212 -1.6260 0.1522 -0.1567 -1.6059 0.0600 -0.3347 -1.5801 -0.0309 -0.5096 -1.5485 -0.1257 -0.6782 -1.5097 -0.2288 -0.8366 -1.4610 -0.3433 -0.9802 -1.3994 -0.4702 -1.1049 -1.3222 -0.6081 -1.2068 -1.2277 -0.7537 -1.2832 -1.1153 -0.9022 -1.3327 -0.9860 -1.0482 -1.3549 -0.8417 -1.1867 -1.3504 -0.6851 -1.3131 -1.3199 -0.5195 -1.4233 -1.2648 -0.3485 -1.5141 -1.1865 -0.1763 -1.5826 -1.0868 -0.0071 -1.6267 -0.9681 0.1544 -1.6449 -0.8335 0.3037 -1.6364 -0.6868 0.4371 -1.6020 -0.5323 0.5521 -1.5435 -0.3744 0.6484 -1.4640 -0.2169 0.7278 -1.3669 -0.0625 0.7939 -1.2556 0.0865 0.8519 -1.1331 0.2286 0.9073 -1.0015 0.3624 0.9664 -0.8630 0.4856 1.0347 -0.7191 0.5954 1.1167 -0.5715 0.6872 1.2148 -0.4216 0.7560 1.3285 -0.2704 0.7974 1.4547 -0.1192 0.8084 1.5878 0.0314 0.7881 1.7212 0.1807 0.7375 1.8486 0.3281 0.6585 1.9638 0.4730 0.5541 2.0620 0.6143 0.4277 2.1387 0.7508 0.2832 2.1908 0.8809 0.1248 2.2160 1.0025 -0.0432 2.2131 1.1133 -0.2165 2.1820 1.2109 -0.3909 2.1238 1.2928 -0.5625 2.0404 1.3567 -0.7278 1.9343 1.4008 -0.8831 1.8084 1.4235 -1.0254 1.6660 1.4240 -1.1515 1.5107 1.4017 -1.2585 1.3462 1.3567 -1.3436 1.1767 1.2895 -1.4045 1.0064 1.2013 -1.4389 0.8397 1.0939 -1.4458 0.6813 0.9700 -1.4249 0.5353 0.8331 -1.3776 0.4048 0.6873 -1.3071 0.2914 0.5367 -1.2174 0.1944 0.3847 -1.1128 0.1116 0.2338 -0.9978 0.0393 0.0851 -0.8759 -0.0270 -0.0610 -0.7505 -0.0919 -0.2047 -0.6244 -0.1602 -0.3462 -0.5010 -0.2367 -0.4858 -0.3838 -0.3262 -0.6230 -0.2770 -0.4324 -0.7567 -0.1847 -0.5583 -0.8838 -0.1104 -0.7048 -1.0001 -0.0557 -0.8706 -1.1002 -0.0207 -1.0523 -1.1791 -0.0039 -1.2455 -1.2330 -0.0030 -1.4451 -1.2592 -0.0153 -1.6459 -1.2564 -0.0383 -1.8432 -1.2241 -0.0695 -2.0324 -1.1630 -0.1069 -2.2092 -1.0742 -0.1483 -2.3693 -0.9595 -0.1921 -2.5093 -0.8217 -0.2366 -2.6257 -0.6637 -0.2805 -2.7160 -0.4892 -0.3224 -2.7778 -0.3023 -0.3614 -2.8098 -0.1075 -0.3965 -2.8111 0.0907 -0.4268 -2.7818 0.2875 -0.4517 -2.7225 0.4783 -0.4704 -2.6347 0.6584 -0.4826 -2.5205 0.8237 -0.4875 -2.3827 0.9703 -0.4847 -2.2246 1.0948 -0.4735 -2.0501 1.1945 -0.4535 -1.8635 1.2671 -0.4237 -1.6693 1.3110 -0.3835 -1.4726 1.3255 -0.3318 -1.2787 1.3105 -0.2676 -1.0930 1.2670 -0.1902 -0.9208 1.1973 -0.0992 -0.7670 1.1048 0.0050 -0.6350 0.9941 0.1210 -0.5263 0.8706 0.2464 -0.4398 0.7389 0.3785 -0.3725 0.6026 0.5144 -0.3201 0.4634 0.6516 -0.2781 0.3221 0.7882 -0.2417 0.1785 0.9225 -0.2064 0.0326 1.0529 -0.1677 -0.1160 1.1774 -0.1210 -0.2674 1.2934 -0.0620 -0.4211 1.3977 0.0133 -0.5760 1.4865 0.1079 -0.7299 1.5562 0.2231 -0.8796 1.6035 0.3582 -1.0210 1.6265 0.5107 -1.1503 1.6242 0.6770 -1.2637 1.5968 0.8524 -1.3584 1.5455 1.0324 -1.4325 1.4718 1.2123 -1.4843 1.3775 1.3878 -1.5133 1.2649 1.5545 -1.5191 1.1362 1.7083 -1.5021 0.9942 1.8455 -1.4631 0.8415 1.9623 -1.4035 0.6814 2.0555 -1.3249 0.5172 2.1226 -1.2297 0.3529 2.1616 -1.1202))
    ("6_1" 6 0.2280 (1.2116 1.4275 1.5109 1.2881 1.2242 1.5032 1.3472 1.0195 1.4606 1.3868 0.8200 1.3838 1.4054 0.6327 1.2753 1.4026 0.4634 1.1389 1.3791 0.3166 0.9804 1.3374 0.1936 0.8060 1.2808 0.0927 0.6218 1.2126 0.0098 0.4326 1.1361 -0.0607 0.2415 1.0536 -0.1246 0.0505 0.9676 -0.1877 -0.1392 0.8802 -0.2561 -0.3264 0.7945 -0.3357 -0.5098 0.7132 -0.4328 -0.6867 0.6383 -0.5525 -0.8521 0.5694 -0.6974 -0.9988 0.5038 -0.8664 -1.1187 0.4380 -1.0544 -1.2056 0.3680 -1.2541 -1.2553 0.2911 -1.4570 -1.2665 0.2056 -1.6550 -1.2397 0.1112 -1.8404 -1.1769 0.0088 -2.0065 -1.0812 -0.0998 -2.1475 -0.9565 -0.2122 -2.2588 -0.8074 -0.3254 -2.3366 -0.6390 -0.4363 -2.3785 -0.4568 -0.5421 -2.3828 -0.2670 -0.6403 -2.3487 -0.0762 -0.7291 -2.2767 0.1087 -0.8075 -2.1685 0.2800 -0.8759 -2.0276 0.4307 -0.9360 -1.8596 0.5547 -0.9905 -1.6713 0.6489 -1.0426 -1.4704 0.7138 -1.0949 -1.2631 0.7539 -1.1485 -1.0535 0.7766 -1.2019 -0.8429 0.7904 -1.2508 -0.6313 0.8032 -1.2879 -0.4176 0.8206 -1.3050 -0.2021 0.8450 -1.2936 0.0128 0.8754 -1.2470 0.2226 0.9081 -1.1623 0.4205 0.9376 -1.0403 0.5991 0.9581 -0.8860 0.7519 0.9651 -0.7070 0.8748 0.9556 -0.5122 0.9676 0.9290 -0.3095 1.0336 0.8860 -0.1050 1.0795 0.8277 0.0973 1.1135 0.7554 0.2948 1.1451 0.6695 0.4845 1.1835 0.5703 0.6627 1.2368 0.4575 0.8233 1.3098 0.3305 0.9591 1.4028 0.1885 1.0633 1.5112 0.0316 1.1317 1.6268 -0.1392 1.1632 1.7405 -0.3218 1.1589 1.8435 -0.5131 1.1214 1.9285 -0.7096 1.0540 1.9893 -0.9071 0.9606 2.0218 -1.1006 0.8455 2.0235 -1.2850 0.7128 1.9937 -1.4545 0.5669 1.9336 -1.6040 0.4120 1.8457 -1.7284 0.2522 1.7334 -1.8239 0.0918 1.6010 -1.8872 -0.0647 1.4531 -1.9160 -0.2131 1.2944 -1.9095 -0.3490 1.1301 -1.8672 -0.4679 0.9653 -1.7901 -0.5655 0.8053 -1.6802 -0.6380 0.6554 -1.5405 -0.6824 0.5204 -1.3761 -0.6972 0.4040 -1.1931 -0.6835 0.3080 -0.9986 -0.6447 0.2314 -0.7988 -0.5858 0.1708 -0.5983 -0.5130 0.1215 -0.3993 -0.4321 0.0789 -0.2018 -0.3490 0.0386 -0.0048 -0.2699 -0.0018 0.1939 -0.2018 -0.0435 0.3963 -0.1527 -0.0864 0.6038 -0.1312 -0.1302 0.8157 -0.1442 -0.1757 1.0278 -0.1956 -0.2241 1.2334 -0.2849 -0.2769 1.4243 -0.4082 -0.3356 1.5934 -0.5598 -0.4010 1.7347 -0.7331 -0.4734 1.8440 -0.9214 -0.5525 1.9182 -1.1180 -0.6374 1.9555 -1.3161 -0.7268 1.9549 -1.5093 -0.8188 1.9166 -1.6913 -0.9113 1.8419 -1.8561 -1.0019 1.7330 -1.9986 -1.0881 1.5934 -2.1143 -1.1674 1.4274 -2.1994 -1.2376 1.2401 -2.2513 -1.2966 1.0375 -2.2683 -1.3428 0.8258 -2.2498 -1.3751 0.6116 -2.1961 -1.3929 0.4018 -2.1083 -1.3963 0.2030 -1.9884 -1.3860 0.0220 -1.8393 -1.3639 -0.1345 -1.6650 -1.3325 -0.2604 -1.4705 -1.2961 -0.3501 -1.2622 -1.2600 -0.4007 -1.0472 -1.2304 -0.4123 -0.8317 -1.2131 -0.3895 -0.6198 -1.2124 -0.3408 -0.4125 -1.2299 -0.2771 -0.2084 -1.2648 -0.2103 -0.0044 -1.3131 -0.1518 0.2022 -1.3681 -0.1118 0.4127 -1.4210 -0.0983 0.6255 -1.4617 -0.1156 0.8363 -1.4810 -0.1646 1.0392 -1.4718 -0.2419 1.2278 -1.4304 -0.3415 1.3967 -1.3563 -0.4564 1.5415 -1.2511 -0.5797 1.6588 -1.1179 -0.7051 1.7458 -0.9605 -0.8271 1.8004 -0.7836 -0.9410 1.8209 -0.5925 -1.0424 1.8061 -0.3932 -1.1277 1.7557 -0.1923 -1.1937 1.6708 0.0028 -1.2377 1.5545 0.1852 -1.2584 1.4122 0.3495 -1.2559 1.2507 0.4931 -1.2322 1.0774 0.6176 -1.1902 0.8987 0.7278 -1.1329 0.7203 0.8310 -1.0632 0.5469 0.9355 -0.9833 0.3841 1.0493 -0.8946 0.2382 1.1783 -0.7979 0.1166 1.3246 -0.6926 0.0266 1.4852 -0.5770 -0.0275 1.6527 -0.4496 -0.0448 1.8177 -0.3092 -0.0278 1.9706 -0.1557 0.0195 2.1033 0.0098 0.0921 2.2091 0.1853 0.1848 2.2827 0.3676 0.2923 2.3207 0.5526 0.4099 2.3209 0.7353 0.5333 2.2834 0.9103 0.6587 2.2096 1.0717 0.7830 2.1025 1.2142 0.9032 1.9658 1.3330 1.0165 1.8041 1.4240 1.1202 1.6228 1.4841))
    ("6_2" 6 0.2292 (1.5280 0.6746 1.8927 1.6852 0.5267 1.8521 1.8231 0.3725 1.7785 1.9371 0.2164 1.6743 2.0233 0.0633 1.5427 2.0791 -0.0816 1.3874 2.1023 -0.2132 1.2132 2.0920 -0.3265 1.0254 2.0484 -0.4168 0.8301 1.9733 -0.4810 0.6340 1.8705 -0.5180 0.4435 1.7458 -0.5290 0.2630 1.6058 -0.5181 0.0940 1.4568 -0.4906 -0.0653 1.3045 -0.4524 -0.2192 1.1538 -0.4091 -0.3733 1.0090 -0.3649 -0.5328 0.8733 -0.3221 -0.7003 0.7474 -0.2808 -0.8758 0.6285 -0.2399 -1.0562 0.5107 -0.1984 -1.2371 0.3861 -0.1556 -1.4131 0.2474 -0.1118 -1.5779 0.0894 -0.0679 -1.7241 -0.0897 -0.0255 -1.8439 -0.2878 0.0137 -1.9300 -0.4994 0.0481 -1.9776 -0.7170 0.0766 -1.9844 -0.9328 0.0988 -1.9509 -1.1396 0.1141 -1.8787 -1.3307 0.1225 -1.7708 -1.5002 0.1233 -1.6312 -1.6427 0.1152 -1.4643 -1.7537 0.0967 -1.2758 -1.8298 0.0654 -1.0722 -1.8690 0.0192 -0.8612 -1.8718 -0.0440 -0.6509 -1.8417 -0.1251 -0.4490 -1.7849 -0.2233 -0.2609 -1.7090 -0.3363 -0.0884 -1.6215 -0.4603 0.0706 -1.5273 -0.5897 0.2213 -1.4285 -0.7183 0.3698 -1.3239 -0.8387 0.5212 -1.2104 -0.9431 0.6777 -1.0840 -1.0247 0.8378 -0.9418 -1.0778 0.9965 -0.7825 -1.0990 1.1462 -0.6077 -1.0875 1.2785 -0.4210 -1.0445 1.3859 -0.2281 -0.9731 1.4624 -0.0351 -0.8773 1.5043 0.1517 -0.7621 1.5102 0.3269 -0.6328 1.4814 0.4869 -0.4944 1.4221 0.6306 -0.3506 1.3389 0.7595 -0.2030 1.2391 0.8761 -0.0517 1.1302 0.9835 0.1048 1.0194 1.0836 0.2689 0.9126 1.1753 0.4425 0.8139 1.2543 0.6273 0.7249 1.3140 0.8229 0.6443 1.3474 1.0264 0.5686 1.3492 1.2327 0.4933 1.3161 1.4349 0.4143 1.2476 1.6251 0.3286 1.1460 1.7955 0.2344 1.0155 1.9389 0.1314 0.8617 2.0497 0.0206 0.6912 2.1241 -0.0960 0.5107 2.1600 -0.2158 0.3266 2.1566 -0.3353 0.1447 2.1140 -0.4508 -0.0291 2.0334 -0.5581 -0.1892 1.9169 -0.6529 -0.3301 1.7677 -0.7310 -0.4466 1.5910 -0.7893 -0.5356 1.3938 -0.8267 -0.5967 1.1836 -0.8449 -0.6333 0.9669 -0.8479 -0.6512 0.7479 -0.8416 -0.6580 0.5283 -0.8322 -0.6624 0.3086 -0.8261 -0.6735 0.0890 -0.8282 -0.7003 -0.1287 -0.8411 -0.7512 -0.3412 -0.8639 -0.8322 -0.5435 -0.8915 -0.9453 -0.7302 -0.9157 -1.0881 -0.8966 -0.9271 -1.2546 -1.0395 -0.9179 -1.4369 -1.1567 -0.8828 -1.6266 -1.2469 -0.8188 -1.8154 -1.3094 -0.7257 -1.9954 -1.3442 -0.6049 -2.1600 -1.3519 -0.4597 -2.3031 -1.3333 -0.2942 -2.4199 -1.2899 -0.1134 -2.5065 -1.2236 0.0772 -2.5602 -1.1368 0.2716 -2.5793 -1.0322 0.4637 -2.5632 -0.9134 0.6477 -2.5124 -0.7839 0.8176 -2.4285 -0.6479 0.9682 -2.3141 -0.5098 1.0949 -2.1726 -0.3741 1.1939 -2.0083 -0.2455 1.2623 -1.8259 -0.1288 1.2984 -1.6305 -0.0286 1.3018 -1.4276 0.0503 1.2731 -1.2228 0.1033 1.2143 -1.0219 0.1261 1.1288 -0.8306 0.1148 1.0216 -0.6545 0.0668 0.8997 -0.4979 -0.0179 0.7712 -0.3627 -0.1359 0.6446 -0.2477 -0.2806 0.5259 -0.1487 -0.4441 0.4173 -0.0596 -0.6181 0.3168 0.0264 -0.7958 0.2199 0.1161 -0.9704 0.1210 0.2156 -1.1351 0.0147 0.3292 -1.2819 -0.1029 0.4585 -1.4023 -0.2334 0.6021 -1.4882 -0.3754 0.7561 -1.5341 -0.5250 0.9150 -1.5379 -0.6765 1.0731 -1.4999 -0.8240 1.2253 -1.4228 -0.9622 1.3671 -1.3101 -1.0863 1.4942 -1.1660 -1.1926 1.6026 -0.9954 -1.2783 1.6887 -0.8035 -1.3415 1.7490 -0.5961 -1.3812 1.7805 -0.3794 -1.3972 1.7809 -0.1599 -1.3897 1.7486 0.0552 -1.3596 1.6834 0.2584 -1.3081 1.5868 0.4422 -1.2368 1.4627 0.6000 -1.1480 1.3172 0.7274 -1.0440 1.1578 0.8235 -0.9273 0.9921 0.8909 -0.7997 0.8268 0.9355 -0.6619 0.6677 0.9647 -0.5130 0.5202 0.9872 -0.3517 0.3895 1.0111 -0.1766 0.2819 1.0420 0.0125 0.2043 1.0817 0.2140 0.1622 1.1272 0.4247 0.1586 1.1725 0.6395 0.1934 1.2107 0.8530 0.2641 1.2354 1.0594 0.3670 1.2418 1.2533 0.4971 1.2265 1.4295 0.6492 1.1877 1.5831 0.8173 1.1253 1.7098 0.9953 1.0404 1.8062 1.1772 0.9350 1.8697 1.3567 0.8119 1.8987))
    ("6_3" 6 0.2496 (1.5365 -0.8079 2.1190 1.3217 -0.9208 2.1238 1.0990 -1.0121 2.0914 0.8761 -1.0792 2.0225 0.6606 -1.1211 1.9186 0.4604 -1.1375 1.7823 0.2827 -1.1298 1.6170 0.1343 -1.1005 1.4270 0.0214 -1.0538 1.2172 -0.0511 -0.9950 0.9931 -0.0800 -0.9311 0.7607 -0.0643 -0.8697 0.5263 -0.0065 -0.8177 0.2963 0.0880 -0.7797 0.0758 0.2117 -0.7558 -0.1320 0.3572 -0.7423 -0.3263 0.5184 -0.7321 -0.5079 0.6910 -0.7168 -0.6784 0.8717 -0.6872 -0.8382 1.0571 -0.6344 -0.9862 1.2423 -0.5513 -1.1195 1.4213 -0.4335 -1.2338 1.5871 -0.2811 -1.3243 1.7332 -0.0976 -1.3872 1.8542 0.1103 -1.4200 1.9467 0.3348 -1.4221 2.0082 0.5679 -1.3937 2.0375 0.8020 -1.3362 2.0341 1.0297 -1.2518 1.9981 1.2436 -1.1427 1.9305 1.4369 -1.0121 1.8334 1.6026 -0.8636 1.7101 1.7348 -0.7016 1.5650 1.8285 -0.5310 1.4030 1.8800 -0.3576 1.2300 1.8872 -0.1875 1.0517 1.8499 -0.0270 0.8740 1.7709 0.1185 0.7013 1.6562 0.2451 0.5358 1.5141 0.3520 0.3764 1.3537 0.4411 0.2199 1.1836 0.5164 0.0614 1.0115 0.5826 -0.1036 0.8438 0.6438 -0.2778 0.6846 0.7024 -0.4611 0.5350 0.7582 -0.6514 0.3927 0.8099 -0.8457 0.2541 0.8560 -1.0416 0.1154 0.8949 -1.2374 -0.0257 0.9242 -1.4317 -0.1709 0.9407 -1.6228 -0.3211 0.9396 -1.8083 -0.4761 0.9149 -1.9845 -0.6345 0.8610 -2.1464 -0.7928 0.7733 -2.2886 -0.9463 0.6501 -2.4057 -1.0896 0.4929 -2.4934 -1.2173 0.3059 -2.5487 -1.3248 0.0954 -2.5700 -1.4088 -0.1314 -2.5567 -1.4669 -0.3668 -2.5090 -1.4983 -0.6028 -2.4276 -1.5028 -0.8315 -2.3146 -1.4813 -1.0453 -2.1729 -1.4351 -1.2370 -2.0068 -1.3659 -1.4000 -1.8219 -1.2759 -1.5290 -1.6250 -1.1668 -1.6202 -1.4239 -1.0407 -1.6711 -1.2268 -0.8992 -1.6810 -1.0425 -0.7441 -1.6507 -0.8799 -0.5771 -1.5827 -0.7479 -0.3999 -1.4821 -0.6540 -0.2149 -1.3561 -0.6025 -0.0245 -1.2145 -0.5933 0.1683 -1.0671 -0.6206 0.3612 -0.9219 -0.6754 0.5522 -0.7819 -0.7477 0.7398 -0.6452 -0.8276 0.9225 -0.5062 -0.9059 1.0986 -0.3580 -0.9742 1.2648 -0.1944 -1.0245 1.4161 -0.0111 -1.0501 1.5462 0.1923 -1.0464 1.6482 0.4126 -1.0114 1.7169 0.6428 -0.9456 1.7495 0.8742 -0.8509 1.7460 1.0977 -0.7305 1.7079 1.3050 -0.5879 1.6383 1.4888 -0.4276 1.5406 1.6427 -0.2542 1.4189 1.7615 -0.0735 1.2774 1.8406 0.1083 1.1207 1.8771 0.2847 0.9540 1.8703 0.4498 0.7825 1.8224 0.5995 0.6102 1.7390 0.7321 0.4394 1.6282 0.8483 0.2695 1.4989 0.9498 0.0979 1.3598 1.0385 -0.0792 1.2189 1.1144 -0.2659 1.0829 1.1747 -0.4643 0.9563 1.2139 -0.6744 0.8407 1.2254 -0.8928 0.7347 1.2036 -1.1132 0.6349 1.1449 -1.3275 0.5368 1.0484 -1.5266 0.4369 0.9160 -1.7019 0.3334 0.7516 -1.8454 0.2269 0.5611 -1.9514 0.1203 0.3508 -2.0159 0.0174 0.1280 -2.0363 -0.0769 -0.0995 -2.0124 -0.1581 -0.3237 -1.9456 -0.2231 -0.5373 -1.8404 -0.2707 -0.7353 -1.7032 -0.3022 -0.9155 -1.5415 -0.3221 -1.0790 -1.3622 -0.3366 -1.2287 -1.1714 -0.3538 -1.3680 -0.9742 -0.3820 -1.4990 -0.7752 -0.4299 -1.6203 -0.5783 -0.5045 -1.7262 -0.3867 -0.6098 -1.8082 -0.2024 -0.7449 -1.8580 -0.0257 -0.9039 -1.8699 0.1438 -1.0774 -1.8407 0.3070 -1.2548 -1.7698 0.4640 -1.4260 -1.6588 0.6139 -1.5815 -1.5112 0.7547 -1.7130 -1.3319 0.8833 -1.8144 -1.1274 0.9958 -1.8812 -0.9048 1.0881 -1.9107 -0.6719 1.1560 -1.9023 -0.4369 1.1960 -1.8565 -0.2081 1.2060 -1.7759 0.0067 1.1861 -1.6645 0.2023 1.1391 -1.5284 0.3772 1.0708 -1.3741 0.5340 0.9885 -1.2077 0.6790 0.8999 -1.0338 0.8201 0.8128 -0.8560 0.9654 0.7345 -0.6774 1.1200 0.6706 -0.5010 1.2849 0.6238 -0.3287 1.4569 0.5921 -0.1599 1.6306 0.5697 0.0088 1.7997 0.5484 0.1822 1.9573 0.5198 0.3650 2.0959 0.4761 0.5597 2.2075 0.4116 0.7655 2.2847 0.3234 0.9782 2.3222 0.2120 1.1906 2.3178 0.0809 1.3948 2.2721 -0.0650 1.5834 2.1875 -0.2196 1.7504 2.0671 -0.3770 1.8907 1.9152 -0.5312 2.0008 1.7365 -0.6765 2.0776))
    ("7_1" 7 0.2154 (2.9110 0.0000 0.0000 2.8868 0.1986 0.1444 2.8148 0.3907 0.2815 2.6974 0.5699 0.4039 2.5391 0.7306 0.5039 2.3463 0.8678 0.5736 2.1282 0.9785 0.6053 1.8967 1.0627 0.5923 1.6661 1.1244 0.5302 1.4514 1.1729 0.4190 1.2649 1.2225 0.2651 1.1133 1.2897 0.0824 0.9942 1.3889 -0.1096 0.8973 1.5275 -0.2893 0.8076 1.7030 -0.4377 0.7108 1.9044 -0.5421 0.5964 2.1158 -0.5971 0.4594 2.3209 -0.6034 0.2998 2.5052 -0.5658 0.1206 2.6575 -0.4912 -0.0729 2.7701 -0.3876 -0.2745 2.8380 -0.2627 -0.4776 2.8586 -0.1240 -0.6755 2.8312 0.0208 -0.8616 2.7568 0.1646 -1.0300 2.6376 0.3001 -1.1750 2.4779 0.4197 -1.2921 2.2832 0.5159 -1.3785 2.0614 0.5806 -1.4336 1.8223 0.6063 -1.4605 1.5780 0.5865 -1.4672 1.3413 0.5172 -1.4666 1.1246 0.3994 -1.4759 0.9362 0.2404 -1.5125 0.7774 0.0551 -1.5889 0.6419 -0.1365 -1.7084 0.5172 -0.3128 -1.8639 0.3895 -0.4555 -2.0407 0.2478 -0.5530 -2.2208 0.0862 -0.6009 -2.3874 -0.0956 -0.6005 -2.5269 -0.2944 -0.5572 -2.6299 -0.5041 -0.4780 -2.6903 -0.7180 -0.3709 -2.7050 -0.9288 -0.2435 -2.6733 -1.1295 -0.1036 -2.5962 -1.3136 0.0416 -2.4763 -1.4749 0.1846 -2.3174 -1.6082 0.3183 -2.1250 -1.7092 0.4351 -1.9058 -1.7750 0.5272 -1.6683 -1.8047 0.5868 -1.4224 -1.8007 0.6064 -1.1792 -1.7692 0.5796 -0.9496 -1.7216 0.5033 -0.7419 -1.6740 0.3789 -0.5597 -1.6449 0.2151 -0.3995 -1.6511 0.0276 -0.2513 -1.7020 -0.1631 -0.1023 -1.7965 -0.3356 0.0591 -1.9233 -0.4724 0.2395 -2.0651 -0.5629 0.4398 -2.2031 -0.6037 0.6561 -2.3214 -0.5968 0.8818 -2.4082 -0.5479 1.1089 -2.4560 -0.4643 1.3294 -2.4611 -0.3537 1.5358 -2.4223 -0.2241 1.7210 -2.3408 -0.0830 1.8791 -2.2191 0.0623 2.0048 -2.0614 0.2045 2.0940 -1.8728 0.3362 2.1439 -1.6597 0.4499 2.1535 -1.4294 0.5379 2.1243 -1.1905 0.5922 2.0613 -0.9524 0.6055 1.9737 -0.7243 0.5718 1.8758 -0.5139 0.4883 1.7854 -0.3252 0.3576 1.7213 -0.1566 0.1893 1.6981 0.0000 0.0000 1.7213 0.1566 -0.1893 1.7854 0.3252 -0.3576 1.8758 0.5139 -0.4883 1.9737 0.7243 -0.5718 2.0613 0.9524 -0.6055 2.1243 1.1905 -0.5922 2.1535 1.4294 -0.5379 2.1439 1.6597 -0.4499 2.0940 1.8728 -0.3362 2.0048 2.0614 -0.2045 1.8791 2.2191 -0.0623 1.7210 2.3408 0.0830 1.5358 2.4223 0.2241 1.3294 2.4611 0.3537 1.1089 2.4560 0.4643 0.8818 2.4082 0.5479 0.6561 2.3214 0.5968 0.4398 2.2031 0.6037 0.2395 2.0651 0.5629 0.0591 1.9233 0.4724 -0.1023 1.7965 0.3356 -0.2513 1.7020 0.1631 -0.3995 1.6511 -0.0276 -0.5597 1.6449 -0.2151 -0.7419 1.6740 -0.3789 -0.9496 1.7216 -0.5033 -1.1792 1.7692 -0.5796 -1.4224 1.8007 -0.6064 -1.6683 1.8047 -0.5868 -1.9058 1.7750 -0.5272 -2.1250 1.7092 -0.4351 -2.3174 1.6082 -0.3183 -2.4763 1.4749 -0.1846 -2.5962 1.3136 -0.0416 -2.6733 1.1295 0.1036 -2.7050 0.9288 0.2435 -2.6903 0.7180 0.3709 -2.6299 0.5041 0.4780 -2.5269 0.2944 0.5572 -2.3874 0.0956 0.6005 -2.2208 -0.0862 0.6009 -2.0407 -0.2478 0.5530 -1.8639 -0.3895 0.4555 -1.7084 -0.5172 0.3128 -1.5889 -0.6419 0.1365 -1.5125 -0.7774 -0.0551 -1.4759 -0.9362 -0.2404 -1.4666 -1.1246 -0.3994 -1.4672 -1.3413 -0.5172 -1.4605 -1.5780 -0.5865 -1.4336 -1.8223 -0.6063 -1.3785 -2.0614 -0.5806 -1.2921 -2.2832 -0.5159 -1.1750 -2.4779 -0.4197 -1.0300 -2.6376 -0.3001 -0.8616 -2.7568 -0.1646 -0.6755 -2.8312 -0.0208 -0.4776 -2.8586 0.1240 -0.2745 -2.8380 0.2627 -0.0729 -2.7701 0.3876 0.1206 -2.6575 0.4912 0.2998 -2.5052 0.5658 0.4594 -2.3209 0.6034 0.5964 -2.1158 0.5971 0.7108 -1.9044 0.5421 0.8076 -1.7030 0.4377 0.8973 -1.5275 0.2893 0.9942 -1.3889 0.1096 1.1133 -1.2897 -0.0824 1.2649 -1.2225 -0.2651 1.4514 -1.1729 -0.4190 1.6661 -1.1244 -0.5302 1.8967 -1.0627 -0.5923 2.1282 -0.9785 -0.6053 2.3463 -0.8678 -0.5736 2.5391 -0.7306 -0.5039 2.6974 -0.5699 -0.4039 2.8148 -0.3907 -0.2815 2.8868 -0.1986 -0.1444))
    ("7_2" 7 0.2197 (0.2340 2.1343 1.5780 0.1275 2.2786 1.4235 0.0265 2.3875 1.2391 -0.0661 2.4559 1.0322 -0.1473 2.4805 0.8112 -0.2140 2.4599 0.5850 -0.2625 2.3952 0.3625 -0.2880 2.2905 0.1517 -0.2854 2.1525 -0.0406 -0.2493 1.9904 -0.2093 -0.1754 1.8161 -0.3513 -0.0618 1.6429 -0.4661 0.0883 1.4836 -0.5564 0.2672 1.3453 -0.6271 0.4648 1.2273 -0.6835 0.6722 1.1216 -0.7288 0.8818 1.0164 -0.7640 1.0864 0.8993 -0.7887 1.2775 0.7598 -0.8014 1.4448 0.5922 -0.8004 1.5771 0.3966 -0.7845 1.6654 0.1791 -0.7543 1.7037 -0.0507 -0.7129 1.6905 -0.2824 -0.6662 1.6282 -0.5063 -0.6216 1.5235 -0.7159 -0.5869 1.3865 -0.9083 -0.5681 1.2288 -1.0852 -0.5670 1.0605 -1.2517 -0.5795 0.8880 -1.4136 -0.5967 0.7133 -1.5736 -0.6062 0.5353 -1.7297 -0.5955 0.3520 -1.8742 -0.5552 0.1631 -1.9963 -0.4811 -0.0293 -2.0848 -0.3753 -0.2211 -2.1311 -0.2446 -0.4074 -2.1303 -0.0986 -0.5831 -2.0811 0.0522 -0.7437 -1.9848 0.1971 -0.8859 -1.8460 0.3256 -1.0087 -1.6718 0.4289 -1.1140 -1.4724 0.5012 -1.2066 -1.2582 0.5424 -1.2920 -1.0377 0.5584 -1.3744 -0.8153 0.5598 -1.4537 -0.5918 0.5588 -1.5241 -0.3656 0.5662 -1.5755 -0.1353 0.5882 -1.5959 0.0977 0.6257 -1.5748 0.3284 0.6744 -1.5063 0.5487 0.7273 -1.3898 0.7487 0.7766 -1.2306 0.9194 0.8156 -1.0384 1.0554 0.8404 -0.8244 1.1565 0.8494 -0.5988 1.2288 0.8427 -0.3690 1.2828 0.8210 -0.1399 1.3315 0.7843 0.0842 1.3885 0.7319 0.2972 1.4647 0.6616 0.4906 1.5658 0.5696 0.6546 1.6894 0.4518 0.7818 1.8260 0.3062 0.8694 1.9625 0.1338 0.9177 2.0863 -0.0621 0.9295 2.1867 -0.2762 0.9080 2.2555 -0.5017 0.8570 2.2871 -0.7307 0.7801 2.2789 -0.9545 0.6808 2.2312 -1.1640 0.5628 2.1465 -1.3509 0.4298 2.0290 -1.5077 0.2862 1.8843 -1.6281 0.1370 1.7185 -1.7074 -0.0126 1.5383 -1.7422 -0.1570 1.3511 -1.7309 -0.2903 1.1641 -1.6733 -0.4068 0.9852 -1.5711 -0.5011 0.8216 -1.4283 -0.5693 0.6795 -1.2517 -0.6096 0.5619 -1.0501 -0.6233 0.4684 -0.8328 -0.6145 0.3947 -0.6078 -0.5887 0.3345 -0.3799 -0.5521 0.2819 -0.1516 -0.5121 0.2323 0.0768 -0.4776 0.1825 0.3061 -0.4600 0.1307 0.5367 -0.4714 0.0756 0.7669 -0.5216 0.0154 0.9903 -0.6152 -0.0520 1.1970 -0.7496 -0.1282 1.3763 -0.9174 -0.2140 1.5195 -1.1090 -0.3093 1.6206 -1.3144 -0.4131 1.6765 -1.5236 -0.5235 1.6856 -1.7275 -0.6379 1.6483 -1.9172 -0.7534 1.5664 -2.0848 -0.8666 1.4433 -2.2232 -0.9738 1.2839 -2.3264 -1.0717 1.0946 -2.3901 -1.1571 0.8832 -2.4115 -1.2275 0.6582 -2.3892 -1.2807 0.4286 -2.3241 -1.3156 0.2037 -2.2184 -1.3314 -0.0076 -2.0758 -1.3281 -0.1966 -1.9017 -1.3066 -0.3555 -1.7022 -1.2688 -0.4771 -1.4847 -1.2177 -0.5555 -1.2577 -1.1580 -0.5858 -1.0301 -1.0961 -0.5660 -0.8105 -1.0405 -0.4973 -0.6056 -1.0004 -0.3856 -0.4185 -0.9846 -0.2414 -0.2477 -0.9999 -0.0779 -0.0884 -1.0504 0.0900 0.0664 -1.1367 0.2471 0.2231 -1.2554 0.3792 0.3857 -1.3990 0.4739 0.5554 -1.5566 0.5228 0.7299 -1.7165 0.5219 0.9052 -1.8674 0.4716 1.0760 -2.0001 0.3754 1.2368 -2.1076 0.2389 1.3824 -2.1848 0.0689 1.5077 -2.2282 -0.1271 1.6086 -2.2358 -0.3412 1.6817 -2.2069 -0.5645 1.7243 -2.1423 -0.7883 1.7352 -2.0440 -1.0034 1.7145 -1.9157 -1.2012 1.6635 -1.7618 -1.3738 1.5846 -1.5881 -1.5140 1.4817 -1.4010 -1.6162 1.3597 -1.2071 -1.6761 1.2243 -1.0135 -1.6907 1.0825 -0.8266 -1.6588 0.9422 -0.6527 -1.5807 0.8123 -0.4971 -1.4585 0.7023 -0.3638 -1.2967 0.6214 -0.2548 -1.1028 0.5758 -0.1688 -0.8870 0.5666 -0.1011 -0.6602 0.5884 -0.0450 -0.4309 0.6315 0.0062 -0.2035 0.6852 0.0579 0.0216 0.7401 0.1134 0.2455 0.7897 0.1757 0.4689 0.8298 0.2484 0.6910 0.8573 0.3358 0.9096 0.8695 0.4434 1.1203 0.8636 0.5758 1.3167 0.8380 0.7349 1.4902 0.7921 0.9188 1.6321 0.7274 1.1220 1.7350 0.6465 1.3365 1.7940 0.5529 1.5535 1.8070 0.4504 1.7644 1.7738 0.3428 1.9605 1.6964))
    ("7_3" 7 0.1981 (0.4383 -0.2282 0.2142 0.4387 -0.4295 0.2852 0.4605 -0.6223 0.3738 0.5109 -0.7992 0.4816 0.5940 -0.9523 0.6045 0.7099 -1.0752 0.7345 0.8552 -1.1643 0.8624 1.0247 -1.2184 0.9798 1.2121 -1.2375 1.0797 1.4104 -1.2227 1.1566 1.6123 -1.1758 1.2064 1.8104 -1.0995 1.2264 1.9971 -0.9973 1.2153 2.1653 -0.8734 1.1730 2.3085 -0.7328 1.1010 2.4211 -0.5811 1.0022 2.4987 -0.4244 0.8802 2.5384 -0.2690 0.7398 2.5386 -0.1211 0.5862 2.4994 0.0129 0.4251 2.4226 0.1269 0.2622 2.3113 0.2148 0.1030 2.1705 0.2706 -0.0470 2.0077 0.2890 -0.1833 1.8329 0.2663 -0.3031 1.6577 0.2021 -0.4062 1.4933 0.1004 -0.4962 1.3470 -0.0300 -0.5806 1.2204 -0.1776 -0.6685 1.1094 -0.3299 -0.7688 1.0060 -0.4737 -0.8878 0.9002 -0.5965 -1.0264 0.7832 -0.6876 -1.1797 0.6495 -0.7400 -1.3372 0.4980 -0.7515 -1.4867 0.3311 -0.7245 -1.6165 0.1536 -0.6642 -1.7179 -0.0286 -0.5763 -1.7852 -0.2091 -0.4670 -1.8150 -0.3817 -0.3421 -1.8060 -0.5398 -0.2074 -1.7580 -0.6768 -0.0683 -1.6723 -0.7863 0.0692 -1.5518 -0.8624 0.1993 -1.4011 -0.9011 0.3162 -1.2272 -0.9024 0.4161 -1.0388 -0.8715 0.4983 -0.8444 -0.8173 0.5659 -0.6493 -0.7505 0.6247 -0.4552 -0.6827 0.6820 -0.2610 -0.6252 0.7453 -0.0654 -0.5897 0.8206 0.1310 -0.5868 0.9106 0.3243 -0.6247 1.0121 0.5078 -0.7057 1.1168 0.6748 -0.8270 1.2145 0.8203 -0.9822 1.2961 0.9416 -1.1635 1.3545 1.0372 -1.3629 1.3849 1.1063 -1.5719 1.3841 1.1483 -1.7820 1.3511 1.1633 -1.9848 1.2862 1.1514 -2.1720 1.1915 1.1139 -2.3365 1.0706 1.0525 -2.4716 0.9280 0.9696 -2.5720 0.7694 0.8686 -2.6339 0.6011 0.7532 -2.6546 0.4298 0.6280 -2.6335 0.2621 0.4981 -2.5714 0.1043 0.3689 -2.4705 -0.0379 0.2462 -2.3348 -0.1597 0.1358 -2.1694 -0.2578 0.0438 -1.9805 -0.3300 -0.0237 -1.7756 -0.3757 -0.0605 -1.5634 -0.3962 -0.0607 -1.3542 -0.3948 -0.0202 -1.1581 -0.3770 0.0614 -0.9823 -0.3490 0.1788 -0.8280 -0.3158 0.3224 -0.6903 -0.2802 0.4816 -0.5600 -0.2438 0.6468 -0.4266 -0.2079 0.8096 -0.2803 -0.1739 0.9613 -0.1144 -0.1433 1.0917 0.0728 -0.1177 1.1905 0.2770 -0.0991 1.2487 0.4895 -0.0900 1.2612 0.7000 -0.0932 1.2278 0.8983 -0.1119 1.1521 1.0768 -0.1491 1.0417 1.2314 -0.2066 0.9065 1.3630 -0.2832 0.7570 1.4770 -0.3748 0.6015 1.5813 -0.4744 0.4439 1.6828 -0.5721 0.2835 1.7848 -0.6571 0.1164 1.8850 -0.7189 -0.0616 1.9762 -0.7496 -0.2519 2.0491 -0.7457 -0.4522 2.0948 -0.7081 -0.6569 2.1073 -0.6413 -0.8590 2.0838 -0.5516 -1.0509 2.0240 -0.4452 -1.2257 1.9299 -0.3283 -1.3771 1.8049 -0.2066 -1.4996 1.6535 -0.0858 -1.5887 1.4813 0.0285 -1.6409 1.2945 0.1304 -1.6548 1.0999 0.2140 -1.6307 0.9041 0.2736 -1.5711 0.7134 0.3034 -1.4807 0.5333 0.2979 -1.3667 0.3690 0.2528 -1.2387 0.2243 0.1666 -1.1080 0.1012 0.0428 -0.9857 -0.0010 -0.1104 -0.8781 -0.0854 -0.2828 -0.7848 -0.1568 -0.4652 -0.6997 -0.2217 -0.6502 -0.6153 -0.2875 -0.8316 -0.5237 -0.3615 -1.0020 -0.4187 -0.4498 -1.1526 -0.2961 -0.5548 -1.2736 -0.1556 -0.6755 -1.3566 -0.0007 -0.8070 -1.3962 0.1623 -0.9432 -1.3912 0.3262 -1.0777 -1.3427 0.4843 -1.2049 -1.2536 0.6304 -1.3198 -1.1280 0.7586 -1.4186 -0.9707 0.8634 -1.4982 -0.7880 0.9390 -1.5572 -0.5874 0.9805 -1.5963 -0.3779 0.9838 -1.6186 -0.1690 0.9477 -1.6294 0.0311 0.8747 -1.6345 0.2179 0.7716 -1.6381 0.3919 0.6480 -1.6408 0.5581 0.5140 -1.6380 0.7234 0.3789 -1.6215 0.8925 0.2497 -1.5812 1.0655 0.1315 -1.5088 1.2371 0.0276 -1.4005 1.3982 -0.0606 -1.2575 1.5386 -0.1332 -1.0851 1.6499 -0.1909 -0.8909 1.7261 -0.2346 -0.6832 1.7637 -0.2650 -0.4708 1.7610 -0.2823 -0.2620 1.7180 -0.2868 -0.0655 1.6359 -0.2782 0.1105 1.5176 -0.2568 0.2581 1.3676 -0.2230 0.3711 1.1924 -0.1784 0.4466 1.0000 -0.1257 0.4867 0.7985 -0.0686 0.4978 0.5934 -0.0106 0.4894 0.3876 0.0459 0.4711 0.1820 0.1004 0.4516 -0.0235 0.1549))
    ("7_4" 7 0.2116 (1.3194 -0.3511 -0.2686 1.5123 -0.4019 -0.1566 1.7183 -0.4156 -0.0582 1.9261 -0.3856 0.0325 2.1235 -0.3106 0.1203 2.2993 -0.1936 0.2081 2.4441 -0.0405 0.2969 2.5512 0.1407 0.3862 2.6160 0.3415 0.4744 2.6359 0.5529 0.5593 2.6103 0.7660 0.6383 2.5405 0.9721 0.7087 2.4292 1.1629 0.7680 2.2809 1.3308 0.8140 2.1014 1.4691 0.8449 1.8978 1.5723 0.8595 1.6783 1.6364 0.8576 1.4514 1.6585 0.8397 1.2259 1.6375 0.8075 1.0107 1.5738 0.7635 0.8141 1.4691 0.7117 0.6439 1.3266 0.6570 0.5070 1.1508 0.6054 0.4095 0.9482 0.5639 0.3549 0.7275 0.5399 0.3429 0.4992 0.5393 0.3678 0.2731 0.5640 0.4201 0.0552 0.6106 0.4890 -0.1548 0.6708 0.5648 -0.3614 0.7346 0.6378 -0.5708 0.7919 0.6986 -0.7876 0.8329 0.7379 -1.0125 0.8488 0.7481 -1.2404 0.8329 0.7245 -1.4622 0.7828 0.6667 -1.6675 0.7004 0.5772 -1.8471 0.5908 0.4604 -1.9938 0.4600 0.3219 -2.1024 0.3140 0.1684 -2.1693 0.1581 0.0072 -2.1922 -0.0025 -0.1541 -2.1706 -0.1631 -0.3082 -2.1050 -0.3189 -0.4477 -1.9975 -0.4649 -0.5659 -1.8518 -0.5955 -0.6573 -1.6731 -0.7050 -0.7172 -1.4683 -0.7871 -0.7431 -1.2467 -0.8370 -0.7353 -1.0187 -0.8525 -0.6981 -0.7935 -0.8364 -0.6391 -0.5762 -0.7952 -0.5673 -0.3663 -0.7382 -0.4923 -0.1592 -0.6750 -0.4238 0.0511 -0.6158 -0.3718 0.2694 -0.5705 -0.3470 0.4956 -0.5471 -0.3592 0.7240 -0.5489 -0.4140 0.9445 -0.5737 -0.5120 1.1469 -0.6154 -0.6493 1.3224 -0.6664 -0.8202 1.4647 -0.7198 -1.0174 1.5693 -0.7694 -1.2332 1.6329 -0.8106 -1.4591 1.6539 -0.8396 -1.6863 1.6319 -0.8540 -1.9059 1.5681 -0.8522 -2.1092 1.4651 -0.8340 -2.2883 1.3270 -0.7998 -2.4361 1.1595 -0.7509 -2.5466 0.9689 -0.6893 -2.6156 0.7631 -0.6174 -2.6400 0.5501 -0.5378 -2.6189 0.3387 -0.4532 -2.5528 0.1378 -0.3660 -2.4444 -0.0435 -0.2785 -2.2981 -0.1966 -0.1921 -2.1211 -0.3137 -0.1071 -1.9225 -0.3888 -0.0221 -1.7137 -0.4188 0.0661 -1.5068 -0.4048 0.1627 -1.3134 -0.3533 0.2735 -1.1415 -0.2757 0.4030 -0.9929 -0.1854 0.5520 -0.8635 -0.0931 0.7168 -0.7441 -0.0047 0.8912 -0.6235 0.0781 1.0675 -0.4902 0.1553 1.2369 -0.3355 0.2273 1.3894 -0.1554 0.2934 1.5140 0.0481 0.3522 1.6000 0.2675 0.4023 1.6401 0.4924 0.4427 1.6310 0.7114 0.4733 1.5730 0.9140 0.4957 1.4694 1.0912 0.5130 1.3259 1.2376 0.5298 1.1510 1.3530 0.5512 0.9545 1.4429 0.5799 0.7458 1.5162 0.6146 0.5316 1.5832 0.6491 0.3153 1.6510 0.6731 0.0979 1.7220 0.6742 -0.1198 1.7925 0.6414 -0.3350 1.8550 0.5684 -0.5425 1.9004 0.4549 -0.7358 1.9212 0.3062 -0.9083 1.9125 0.1309 -1.0548 1.8722 -0.0616 -1.1716 1.8001 -0.2616 -1.2559 1.6979 -0.4599 -1.3059 1.5682 -0.6478 -1.3203 1.4158 -0.8167 -1.2980 1.2467 -0.9590 -1.2394 1.0690 -1.0684 -1.1460 0.8910 -1.1413 -1.0221 0.7202 -1.1786 -0.8746 0.5604 -1.1862 -0.7109 0.4113 -1.1735 -0.5375 0.2699 -1.1524 -0.3585 0.1319 -1.1345 -0.1766 -0.0053 -1.1285 0.0067 -0.1426 -1.1377 0.1898 -0.2806 -1.1581 0.3715 -0.4223 -1.1803 0.5501 -0.5719 -1.1924 0.7231 -0.7323 -1.1829 0.8861 -0.9033 -1.1425 1.0326 -1.0807 -1.0659 1.1549 -1.2572 -0.9529 1.2463 -1.4245 -0.8076 1.3026 -1.5749 -0.6364 1.3224 -1.7020 -0.4470 1.3056 -1.8014 -0.2478 1.2532 -1.8702 -0.0477 1.1667 -1.9073 0.1442 1.0479 -1.9129 0.3182 0.8996 -1.8897 0.4646 0.7255 -1.8429 0.5749 0.5308 -1.7804 0.6443 0.3220 -1.7112 0.6735 0.1058 -1.6426 0.6693 -0.1125 -1.5774 0.6432 -0.3305 -1.5128 0.6074 -0.5474 -1.4408 0.5720 -0.7619 -1.3515 0.5428 -0.9707 -1.2356 0.5207 -1.1668 -1.0882 0.5029 -1.3409 -0.9100 0.4844 -1.4829 -0.7065 0.4607 -1.5846 -0.4870 0.4290 -1.6402 -0.2622 0.3882 -1.6468 -0.0432 0.3383 -1.6043 0.1596 0.2805 -1.5160 0.3391 0.2160 -1.3896 0.4933 0.1460 -1.2356 0.6265 0.0711 -1.0651 0.7476 -0.0093 -0.8880 0.8678 -0.0955 -0.7131 0.9982 -0.1859 -0.5480 1.1474 -0.2747 -0.3987))
    ("7_5" 7 0.2185 (1.1516 0.9117 0.6652 1.3849 0.9704 0.6607 1.6216 1.0102 0.6440 1.8587 1.0274 0.6073 2.0905 1.0174 0.5441 2.3084 0.9770 0.4511 2.5026 0.9055 0.3290 2.6641 0.8053 0.1820 2.7858 0.6806 0.0166 2.8633 0.5369 -0.1598 2.8939 0.3798 -0.3390 2.8768 0.2148 -0.5128 2.8133 0.0475 -0.6733 2.7059 -0.1162 -0.8126 2.5591 -0.2702 -0.9243 2.3790 -0.4080 -1.0038 2.1728 -0.5229 -1.0486 1.9485 -0.6086 -1.0585 1.7148 -0.6593 -1.0353 1.4805 -0.6700 -0.9828 1.2548 -0.6366 -0.9074 1.0466 -0.5569 -0.8179 0.8636 -0.4314 -0.7259 0.7111 -0.2648 -0.6439 0.5896 -0.0669 -0.5821 0.4944 0.1508 -0.5446 0.4179 0.3783 -0.5280 0.3504 0.6093 -0.5252 0.2812 0.8399 -0.5289 0.1992 1.0661 -0.5333 0.0935 1.2821 -0.5339 -0.0438 1.4793 -0.5272 -0.2153 1.6470 -0.5113 -0.4170 1.7749 -0.4857 -0.6405 1.8562 -0.4513 -0.8749 1.8880 -0.4096 -1.1098 1.8699 -0.3621 -1.3349 1.8038 -0.3103 -1.5409 1.6924 -0.2562 -1.7189 1.5402 -0.2028 -1.8618 1.3529 -0.1552 -1.9641 1.1384 -0.1198 -2.0239 0.9062 -0.1040 -2.0436 0.6669 -0.1138 -2.0307 0.4299 -0.1520 -1.9956 0.2006 -0.2159 -1.9487 -0.0207 -0.2981 -1.8960 -0.2379 -0.3875 -1.8378 -0.4557 -0.4716 -1.7688 -0.6761 -0.5391 -1.6804 -0.8958 -0.5811 -1.5650 -1.1063 -0.5928 -1.4189 -1.2961 -0.5739 -1.2437 -1.4538 -0.5275 -1.0452 -1.5703 -0.4587 -0.8316 -1.6397 -0.3732 -0.6123 -1.6603 -0.2773 -0.3955 -1.6346 -0.1766 -0.1876 -1.5690 -0.0751 0.0084 -1.4723 0.0253 0.1925 -1.3537 0.1251 0.3657 -1.2208 0.2266 0.5282 -1.0793 0.3336 0.6786 -0.9327 0.4511 0.8124 -0.7839 0.5847 0.9225 -0.6354 0.7386 1.0006 -0.4889 0.9125 1.0386 -0.3436 1.1002 1.0317 -0.1975 1.2909 0.9790 -0.0476 1.4712 0.8833 0.1071 1.6281 0.7505 0.2653 1.7509 0.5887 0.4234 1.8318 0.4070 0.5768 1.8667 0.2147 0.7202 1.8542 0.0202 0.8485 1.7955 -0.1686 0.9561 1.6929 -0.3441 1.0373 1.5503 -0.4987 1.0869 1.3731 -0.6253 1.1021 1.1695 -0.7198 1.0844 0.9492 -0.7835 1.0400 0.7216 -0.8227 0.9787 0.4923 -0.8475 0.9108 0.2627 -0.8700 0.8464 0.0318 -0.9037 0.7935 -0.2005 -0.9618 0.7570 -0.4310 -1.0552 0.7365 -0.6515 -1.1895 0.7259 -0.8505 -1.3624 0.7152 -1.0170 -1.5656 0.6947 -1.1435 -1.7880 0.6569 -1.2262 -2.0177 0.5973 -1.2640 -2.2432 0.5145 -1.2579 -2.4539 0.4093 -1.2100 -2.6403 0.2845 -1.1240 -2.7945 0.1443 -1.0043 -2.9098 -0.0059 -0.8563 -2.9815 -0.1601 -0.6866 -3.0067 -0.3123 -0.5023 -2.9842 -0.4562 -0.3112 -2.9151 -0.5862 -0.1213 -2.8020 -0.6975 0.0592 -2.6495 -0.7859 0.2225 -2.4638 -0.8490 0.3613 -2.2520 -0.8853 0.4690 -2.0226 -0.8950 0.5399 -1.7847 -0.8795 0.5695 -1.5479 -0.8420 0.5540 -1.3226 -0.7871 0.4912 -1.1194 -0.7214 0.3813 -0.9476 -0.6528 0.2280 -0.8118 -0.5885 0.0404 -0.7096 -0.5322 -0.1699 -0.6320 -0.4821 -0.3921 -0.5661 -0.4329 -0.6184 -0.4977 -0.3787 -0.8427 -0.4131 -0.3151 -1.0587 -0.3015 -0.2395 -1.2578 -0.1575 -0.1519 -1.4291 0.0177 -0.0546 -1.5616 0.2172 0.0483 -1.6471 0.4310 0.1524 -1.6813 0.6485 0.2526 -1.6633 0.8600 0.3436 -1.5946 1.0568 0.4196 -1.4796 1.2324 0.4741 -1.3249 1.3831 0.5003 -1.1395 1.5082 0.4920 -0.9344 1.6105 0.4443 -0.7222 1.6960 0.3553 -0.5160 1.7724 0.2284 -0.3266 1.8458 0.0717 -0.1595 1.9177 -0.1054 -0.0134 1.9838 -0.2956 0.1184 2.0361 -0.4937 0.2447 2.0652 -0.6946 0.3738 2.0615 -0.8918 0.5113 2.0176 -1.0767 0.6585 1.9305 -1.2392 0.8125 1.8021 -1.3706 0.9673 1.6385 -1.4649 1.1158 1.4474 -1.5189 1.2511 1.2374 -1.5313 1.3674 1.0173 -1.5028 1.4595 0.7957 -1.4351 1.5231 0.5813 -1.3314 1.5551 0.3826 -1.1962 1.5535 0.2080 -1.0350 1.5180 0.0649 -0.8540 1.4510 -0.0399 -0.6591 1.3571 -0.1014 -0.4565 1.2436 -0.1158 -0.2514 1.1192 -0.0809 -0.0492 0.9942 0.0032 0.1450 0.8804 0.1325 0.3256 0.7890 0.2988 0.4871 0.7255 0.4917 0.6258 0.6883 0.7020 0.7412 0.6710 0.9233 0.8356 0.6660))
    ("7_6" 7 0.2426 (2.0118 1.8016 -0.2252 2.0403 1.6126 -0.0381 2.0290 1.3955 0.1177 1.9782 1.1602 0.2343 1.8918 0.9177 0.3073 1.7778 0.6776 0.3386 1.6462 0.4444 0.3355 1.5069 0.2170 0.3091 1.3689 -0.0097 0.2719 1.2403 -0.2422 0.2368 1.1284 -0.4847 0.2173 1.0379 -0.7365 0.2267 0.9675 -0.9898 0.2770 0.9085 -1.2314 0.3756 0.8482 -1.4477 0.5211 0.7748 -1.6273 0.7052 0.6801 -1.7630 0.9154 0.5601 -1.8507 1.1378 0.4144 -1.8888 1.3590 0.2455 -1.8781 1.5661 0.0578 -1.8209 1.7479 -0.1419 -1.7207 1.8949 -0.3455 -1.5826 2.0000 -0.5438 -1.4128 2.0582 -0.7271 -1.2182 2.0674 -0.8865 -1.0070 2.0280 -1.0151 -0.7880 1.9438 -1.1101 -0.5691 1.8226 -1.1733 -0.3549 1.6748 -1.2100 -0.1457 1.5115 -1.2271 0.0622 1.3433 -1.2299 0.2744 1.1797 -1.2194 0.4950 1.0281 -1.1908 0.7246 0.8930 -1.1355 0.9581 0.7741 -1.0450 1.1858 0.6662 -0.9143 1.3947 0.5617 -0.7438 1.5699 0.4533 -0.5395 1.6972 0.3367 -0.3133 1.7665 0.2122 -0.0792 1.7748 0.0830 0.1503 1.7278 -0.0462 0.3678 1.6366 -0.1729 0.5708 1.5146 -0.2980 0.7604 1.3750 -0.4261 0.9382 1.2297 -0.5641 1.1040 1.0882 -0.7198 1.2528 0.9561 -0.8991 1.3747 0.8332 -1.1034 1.4592 0.7144 -1.3279 1.4988 0.5922 -1.5627 1.4897 0.4592 -1.7947 1.4318 0.3109 -2.0097 1.3287 0.1469 -2.1941 1.1868 -0.0291 -2.3370 1.0141 -0.2102 -2.4315 0.8191 -0.3881 -2.4747 0.6099 -0.5547 -2.4660 0.3948 -0.7021 -2.4065 0.1820 -0.8230 -2.2984 -0.0194 -0.9113 -2.1461 -0.2014 -0.9632 -1.9570 -0.3594 -0.9787 -1.7415 -0.4940 -0.9620 -1.5106 -0.6119 -0.9200 -1.2737 -0.7236 -0.8598 -1.0377 -0.8416 -0.7878 -0.8082 -0.9776 -0.7095 -0.5911 -1.1388 -0.6300 -0.3926 -1.3245 -0.5529 -0.2156 -1.5271 -0.4786 -0.0567 -1.7359 -0.4031 0.0933 -1.9399 -0.3197 0.2457 -2.1271 -0.2216 0.4103 -2.2842 -0.1043 0.5925 -2.3982 0.0329 0.7919 -2.4593 0.1863 1.0023 -2.4628 0.3490 1.2146 -2.4090 0.5130 1.4190 -2.3016 0.6701 1.6069 -2.1461 0.8134 1.7709 -1.9496 0.9367 1.9042 -1.7207 1.0355 2.0012 -1.4691 1.1069 2.0574 -1.2052 1.1490 2.0697 -0.9399 1.1613 2.0368 -0.6845 1.1446 1.9590 -0.4497 1.1009 1.8385 -0.2456 1.0342 1.6789 -0.0812 0.9498 1.4855 0.0361 0.8552 1.2645 0.1011 0.7593 1.0234 0.1110 0.6725 0.7705 0.0674 0.6058 0.5152 -0.0234 0.5676 0.2665 -0.1512 0.5599 0.0314 -0.3051 0.5750 -0.1873 -0.4777 0.5982 -0.3910 -0.6646 0.6127 -0.5823 -0.8627 0.6024 -0.7622 -1.0677 0.5542 -0.9275 -1.2727 0.4601 -1.0712 -1.4692 0.3188 -1.1852 -1.6480 0.1357 -1.2629 -1.8014 -0.0802 -1.3005 -1.9235 -0.3182 -1.2970 -2.0100 -0.5676 -1.2531 -2.0585 -0.8174 -1.1706 -2.0684 -1.0571 -1.0523 -2.0400 -1.2768 -0.9022 -1.9748 -1.4670 -0.7257 -1.8751 -1.6196 -0.5299 -1.7443 -1.7268 -0.3227 -1.5872 -1.7827 -0.1135 -1.4110 -1.7833 0.0877 -1.2247 -1.7294 0.2719 -1.0372 -1.6275 0.4335 -0.8550 -1.4893 0.5727 -0.6796 -1.3280 0.6953 -0.5079 -1.1571 0.8099 -0.3338 -0.9896 0.9258 -0.1497 -0.8388 1.0489 0.0515 -0.7179 1.1775 0.2745 -0.6367 1.3013 0.5185 -0.5984 1.4041 0.7777 -0.5989 1.4700 1.0428 -0.6294 1.4881 1.3033 -0.6793 1.4531 1.5486 -0.7392 1.3648 1.7693 -0.8007 1.2267 1.9570 -0.8573 1.0447 2.1049 -0.9037 0.8266 2.2070 -0.9362 0.5815 2.2589 -0.9525 0.3196 2.2575 -0.9519 0.0521 2.2016 -0.9351 -0.2089 2.0926 -0.9035 -0.4511 1.9356 -0.8588 -0.6630 1.7402 -0.8020 -0.8368 1.5190 -0.7323 -0.9703 1.2849 -0.6468 -1.0684 1.0498 -0.5411 -1.1412 0.8243 -0.4100 -1.2021 0.6189 -0.2503 -1.2653 0.4457 -0.0610 -1.3412 0.3169 0.1550 -1.4324 0.2408 0.3915 -1.5315 0.2199 0.6408 -1.6264 0.2520 0.8945 -1.7049 0.3321 1.1444 -1.7570 0.4533 1.3821 -1.7753 0.6078 1.5996 -1.7551 0.7865 1.7893 -1.6946 0.9798 1.9446 -1.5942 1.1781 2.0601 -1.4566 1.3717 2.1318 -1.2865 1.5520 2.1574 -1.0905 1.7114 2.1357 -0.8767 1.8440 2.0676 -0.6546 1.9454 1.9550 -0.4341))
    ("7_7" 7 0.2381 (0.2688 0.6350 0.4946 0.1545 0.3984 0.5096 0.0570 0.1565 0.5453 -0.0179 -0.0864 0.6130 -0.0605 -0.3245 0.7161 -0.0611 -0.5512 0.8491 -0.0138 -0.7607 1.0007 0.0831 -0.9478 1.1579 0.2271 -1.1082 1.3085 0.4126 -1.2380 1.4419 0.6322 -1.3343 1.5498 0.8764 -1.3947 1.6259 1.1353 -1.4183 1.6655 1.3978 -1.4054 1.6660 1.6533 -1.3575 1.6267 1.8912 -1.2771 1.5487 2.1016 -1.1677 1.4353 2.2758 -1.0332 1.2915 2.4062 -0.8784 1.1238 2.4863 -0.7088 0.9396 2.5111 -0.5314 0.7473 2.4784 -0.3540 0.5562 2.3908 -0.1851 0.3748 2.2562 -0.0313 0.2093 2.0871 0.1049 0.0607 1.8969 0.2259 -0.0754 1.6982 0.3374 -0.2074 1.5024 0.4469 -0.3452 1.3190 0.5605 -0.4962 1.1537 0.6802 -0.6624 1.0047 0.8039 -0.8409 0.8626 0.9261 -1.0258 0.7140 1.0402 -1.2109 0.5465 1.1388 -1.3884 0.3524 1.2139 -1.5492 0.1307 1.2588 -1.6831 -0.1129 1.2691 -1.7813 -0.3682 1.2434 -1.8383 -0.6236 1.1826 -1.8516 -0.8671 1.0885 -1.8214 -1.0872 0.9642 -1.7496 -1.2726 0.8138 -1.6395 -1.4133 0.6439 -1.4967 -1.5035 0.4632 -1.3286 -1.5434 0.2811 -1.1430 -1.5405 0.1062 -0.9465 -1.5071 -0.0562 -0.7421 -1.4585 -0.2032 -0.5291 -1.4112 -0.3333 -0.3052 -1.3814 -0.4442 -0.0684 -1.3821 -0.5298 0.1803 -1.4186 -0.5805 0.4356 -1.4876 -0.5869 0.6892 -1.5797 -0.5432 0.9315 -1.6829 -0.4488 1.1540 -1.7858 -0.3066 1.3497 -1.8787 -0.1225 1.5127 -1.9533 0.0960 1.6384 -2.0034 0.3396 1.7236 -2.0246 0.5981 1.7663 -2.0140 0.8608 1.7657 -1.9711 1.1165 1.7223 -1.8977 1.3545 1.6383 -1.7977 1.5650 1.5166 -1.6765 1.7394 1.3615 -1.5402 1.8703 1.1787 -1.3954 1.9518 0.9751 -1.2484 1.9798 0.7590 -1.1057 1.9528 0.5399 -0.9727 1.8733 0.3274 -0.8535 1.7482 0.1292 -0.7492 1.5878 -0.0515 -0.6588 1.4030 -0.2157 -0.5798 1.2035 -0.3682 -0.5100 0.9966 -0.5154 -0.4489 0.7876 -0.6635 -0.3972 0.5804 -0.8177 -0.3560 0.3773 -0.9800 -0.3239 0.1769 -1.1479 -0.2956 -0.0257 -1.3138 -0.2630 -0.2367 -1.4677 -0.2174 -0.4606 -1.5982 -0.1527 -0.6970 -1.6936 -0.0661 -0.9402 -1.7435 0.0410 -1.1802 -1.7419 0.1651 -1.4055 -1.6878 0.3016 -1.6051 -1.5848 0.4462 -1.7695 -1.4393 0.5946 -1.8912 -1.2597 0.7421 -1.9645 -1.0548 0.8833 -1.9857 -0.8341 1.0119 -1.9531 -0.6072 1.1218 -1.8683 -0.3840 1.2078 -1.7366 -0.1733 1.2677 -1.5677 0.0192 1.3024 -1.3734 0.1933 1.3152 -1.1651 0.3538 1.3095 -0.9527 0.5094 1.2874 -0.7448 0.6693 1.2475 -0.5484 0.8400 1.1842 -0.3687 1.0216 1.0899 -0.2076 1.2070 0.9588 -0.0635 1.3837 0.7894 0.0671 1.5366 0.5855 0.1873 1.6510 0.3560 0.2985 1.7145 0.1138 0.4002 1.7201 -0.1275 0.4905 1.6680 -0.3574 0.5674 1.5660 -0.5720 0.6295 1.4270 -0.7740 0.6762 1.2648 -0.9706 0.7072 1.0924 -1.1705 0.7211 0.9216 -1.3803 0.7147 0.7628 -1.6007 0.6807 0.6232 -1.8252 0.6109 0.5052 -2.0414 0.4995 0.4053 -2.2360 0.3465 0.3165 -2.3964 0.1564 0.2314 -2.5126 -0.0626 0.1439 -2.5770 -0.2999 0.0508 -2.5859 -0.5431 -0.0483 -2.5390 -0.7804 -0.1512 -2.4393 -1.0008 -0.2540 -2.2919 -1.1953 -0.3518 -2.1033 -1.3562 -0.4391 -1.8809 -1.4769 -0.5103 -1.6340 -1.5518 -0.5606 -1.3738 -1.5780 -0.5871 -1.1117 -1.5572 -0.5905 -0.8563 -1.4956 -0.5760 -0.6111 -1.4028 -0.5523 -0.3744 -1.2895 -0.5304 -0.1420 -1.1660 -0.5231 0.0895 -1.0425 -0.5430 0.3198 -0.9284 -0.5991 0.5452 -0.8295 -0.6921 0.7626 -0.7442 -0.8136 0.9720 -0.6627 -0.9510 1.1753 -0.5721 -1.0916 1.3736 -0.4597 -1.2231 1.5648 -0.3165 -1.3333 1.7428 -0.1391 -1.4104 1.8996 0.0688 -1.4460 2.0275 0.2982 -1.4362 2.1210 0.5377 -1.3818 2.1766 0.7763 -1.2865 2.1923 1.0039 -1.1558 2.1675 1.2115 -0.9964 2.1027 1.3914 -0.8160 2.0002 1.5366 -0.6223 1.8640 1.6414 -0.4233 1.6993 1.7010 -0.2272 1.5126 1.7118 -0.0425 1.3119 1.6722 0.1224 1.1061 1.5831 0.2596 0.9051 1.4489 0.3630 0.7175 1.2778 0.4314 0.5485 1.0797 0.4692 0.3995 0.8634 0.4860))
    ("8_1" 8 0.2023 (0.0190 2.1423 1.0612 0.1169 1.9963 1.2276 0.2289 1.8216 1.3523 0.3504 1.6269 1.4291 0.4760 1.4215 1.4539 0.5998 1.2156 1.4245 0.7146 1.0198 1.3407 0.8135 0.8447 1.2062 0.8903 0.6985 1.0292 0.9424 0.5834 0.8226 0.9723 0.4942 0.5992 0.9872 0.4196 0.3690 0.9964 0.3460 0.1381 1.0112 0.2599 -0.0881 1.0420 0.1500 -0.3018 1.0934 0.0079 -0.4910 1.1593 -0.1693 -0.6419 1.2244 -0.3781 -0.7456 1.2723 -0.6089 -0.8001 1.2901 -0.8501 -0.8089 1.2698 -1.0893 -0.7779 1.2074 -1.3143 -0.7142 1.1022 -1.5137 -0.6263 0.9561 -1.6775 -0.5245 0.7737 -1.7984 -0.4211 0.5628 -1.8742 -0.3297 0.3334 -1.9109 -0.2610 0.0951 -1.9209 -0.2179 -0.1461 -1.9187 -0.1934 -0.3877 -1.9133 -0.1725 -0.6274 -1.9048 -0.1372 -0.8603 -1.8848 -0.0734 -1.0772 -1.8409 0.0246 -1.2674 -1.7629 0.1524 -1.4214 -1.6466 0.2985 -1.5332 -1.4933 0.4486 -1.6002 -1.3080 0.5890 -1.6225 -1.0978 0.7069 -1.6033 -0.8715 0.7905 -1.5503 -0.6388 0.8307 -1.4758 -0.4085 0.8244 -1.3931 -0.1858 0.7770 -1.3112 0.0298 0.7020 -1.2305 0.2418 0.6162 -1.1414 0.4524 0.5358 -1.0288 0.6573 0.4721 -0.8802 0.8438 0.4305 -0.6944 0.9975 0.4090 -0.4823 1.1141 0.4005 -0.2567 1.2030 0.3971 -0.0271 1.2810 0.3919 0.1994 1.3665 0.3780 0.4145 1.4735 0.3472 0.6079 1.6071 0.2890 0.7692 1.7603 0.1937 0.8932 1.9170 0.0573 0.9804 2.0598 -0.1176 1.0345 2.1738 -0.3242 1.0600 2.2481 -0.5531 1.0604 2.2757 -0.7935 1.0385 2.2538 -1.0336 0.9957 2.1836 -1.2612 0.9332 2.0697 -1.4654 0.8522 1.9187 -1.6364 0.7551 1.7389 -1.7662 0.6452 1.5396 -1.8485 0.5270 1.3306 -1.8790 0.4058 1.1224 -1.8557 0.2876 0.9255 -1.7792 0.1788 0.7494 -1.6538 0.0847 0.6010 -1.4872 0.0084 0.4825 -1.2902 -0.0495 0.3908 -1.0735 -0.0902 0.3195 -0.8454 -0.1152 0.2619 -0.6112 -0.1252 0.2143 -0.3736 -0.1218 0.1768 -0.1341 -0.1096 0.1531 0.1069 -0.0986 0.1501 0.3491 -0.1030 0.1745 0.5901 -0.1380 0.2295 0.8233 -0.2148 0.3107 1.0379 -0.3368 0.4076 1.2230 -0.5008 0.5078 1.3700 -0.6990 0.6002 1.4739 -0.9214 0.6762 1.5317 -1.1572 0.7297 1.5427 -1.3951 0.7565 1.5075 -1.6239 0.7544 1.4287 -1.8328 0.7228 1.3104 -2.0116 0.6624 1.1589 -2.1519 0.5758 0.9817 -2.2473 0.4666 0.7878 -2.2929 0.3397 0.5869 -2.2870 0.2008 0.3887 -2.2297 0.0560 0.2035 -2.1238 -0.0887 0.0408 -1.9745 -0.2272 -0.0898 -1.7896 -0.3549 -0.1796 -1.5797 -0.4681 -0.2209 -1.3588 -0.5661 -0.2083 -1.1428 -0.6515 -0.1405 -0.9471 -0.7317 -0.0228 -0.7831 -0.8173 0.1334 -0.6559 -0.9207 0.3117 -0.5647 -1.0530 0.4928 -0.5047 -1.2205 0.6569 -0.4681 -1.4218 0.7862 -0.4465 -1.6487 0.8673 -0.4319 -1.8888 0.8933 -0.4185 -2.1285 0.8629 -0.4027 -2.3549 0.7787 -0.3825 -2.5565 0.6464 -0.3572 -2.7238 0.4733 -0.3268 -2.8488 0.2682 -0.2921 -2.9255 0.0413 -0.2539 -2.9504 -0.1964 -0.2134 -2.9221 -0.4334 -0.1717 -2.8421 -0.6580 -0.1301 -2.7144 -0.8594 -0.0900 -2.5451 -1.0276 -0.0525 -2.3424 -1.1545 -0.0183 -2.1162 -1.2336 0.0123 -1.8777 -1.2603 0.0405 -1.6389 -1.2322 0.0686 -1.4132 -1.1497 0.1009 -1.2137 -1.0167 0.1438 -1.0520 -0.8419 0.2051 -0.9354 -0.6389 0.2924 -0.8636 -0.4248 0.4122 -0.8282 -0.2174 0.5680 -0.8139 -0.0325 0.7583 -0.8026 0.1166 0.9751 -0.7768 0.2210 1.2043 -0.7233 0.2773 1.4294 -0.6354 0.2877 1.6356 -0.5123 0.2578 1.8105 -0.3574 0.1947 1.9450 -0.1768 0.1058 2.0320 0.0218 -0.0017 2.0668 0.2294 -0.1211 2.0467 0.4356 -0.2461 1.9718 0.6294 -0.3703 1.8455 0.7996 -0.4869 1.6760 0.9384 -0.5899 1.4754 1.0444 -0.6746 1.2558 1.1247 -0.7383 1.0270 1.1930 -0.7803 0.7967 1.2661 -0.8005 0.5733 1.3600 -0.7978 0.3673 1.4835 -0.7680 0.1895 1.6348 -0.7041 0.0474 1.8015 -0.6012 -0.0573 1.9667 -0.4586 -0.1267 2.1145 -0.2799 -0.1646 2.2315 -0.0715 -0.1746 2.3080 0.1579 -0.1595 2.3376 0.3977 -0.1212 2.3183 0.6359 -0.0612 2.2517 0.8607))
    ("8_2" 8 0.2009 (1.8663 -0.2644 -1.4777 2.0209 -0.3769 -1.3296 2.1449 -0.4688 -1.1434 2.2315 -0.5366 -0.9280 2.2754 -0.5778 -0.6938 2.2736 -0.5907 -0.4524 2.2255 -0.5740 -0.2161 2.1332 -0.5275 0.0025 2.0021 -0.4527 0.1914 1.8408 -0.3543 0.3423 1.6603 -0.2385 0.4544 1.4708 -0.1111 0.5353 1.2805 0.0247 0.5989 1.0956 0.1684 0.6611 0.9218 0.3208 0.7338 0.7624 0.4820 0.8190 0.6135 0.6500 0.9102 0.4640 0.8194 0.9979 0.3005 0.9816 1.0725 0.1133 1.1255 1.1258 -0.0990 1.2386 1.1506 -0.3298 1.3102 1.1431 -0.5671 1.3337 1.1034 -0.7977 1.3066 1.0361 -1.0097 1.2289 0.9498 -1.1941 1.1034 0.8565 -1.3469 0.9372 0.7696 -1.4705 0.7412 0.6996 -1.5738 0.5280 0.6493 -1.6676 0.3077 0.6118 -1.7587 0.0868 0.5721 -1.8454 -0.1316 0.5132 -1.9174 -0.3440 0.4224 -1.9605 -0.5459 0.2963 -1.9619 -0.7311 0.1409 -1.9147 -0.8941 -0.0313 -1.8178 -1.0305 -0.2058 -1.6743 -1.1371 -0.3686 -1.4905 -1.2129 -0.5061 -1.2758 -1.2602 -0.6068 -1.0421 -1.2850 -0.6638 -0.8007 -1.2968 -0.6782 -0.5593 -1.3042 -0.6602 -0.3196 -1.3112 -0.6254 -0.0798 -1.3132 -0.5906 0.1607 -1.2979 -0.5674 0.3977 -1.2494 -0.5595 0.6203 -1.1551 -0.5631 0.8166 -1.0139 -0.5699 0.9802 -0.8357 -0.5732 1.1147 -0.6343 -0.5712 1.2298 -0.4212 -0.5667 1.3361 -0.2034 -0.5659 1.4395 0.0154 -0.5761 1.5369 0.2355 -0.6040 1.6165 0.4590 -0.6522 1.6635 0.6873 -0.7173 1.6653 0.9177 -0.7910 1.6150 1.1433 -0.8622 1.5125 1.3547 -0.9192 1.3638 1.5423 -0.9526 1.1790 1.6983 -0.9561 0.9701 1.8165 -0.9276 0.7485 1.8927 -0.8679 0.5250 1.9234 -0.7806 0.3100 1.9059 -0.6713 0.1140 1.8387 -0.5468 -0.0529 1.7239 -0.4149 -0.1827 1.5682 -0.2830 -0.2734 1.3835 -0.1556 -0.3301 1.1832 -0.0318 -0.3626 0.9790 0.0943 -0.3830 0.7808 0.2321 -0.4030 0.5991 0.3909 -0.4340 0.4457 0.5754 -0.4871 0.3315 0.7818 -0.5721 0.2624 0.9974 -0.6939 0.2365 1.2046 -0.8521 0.2461 1.3871 -1.0422 0.2822 1.5322 -1.2564 0.3357 1.6308 -1.4851 0.3985 1.6776 -1.7178 0.4639 1.6703 -1.9434 0.5263 1.6095 -2.1512 0.5808 1.4985 -2.3314 0.6239 1.3432 -2.4755 0.6526 1.1511 -2.5765 0.6649 0.9317 -2.6297 0.6596 0.6958 -2.6328 0.6364 0.4552 -2.5859 0.5958 0.2214 -2.4916 0.5389 0.0061 -2.3547 0.4677 -0.1800 -2.1821 0.3841 -0.3273 -1.9831 0.2902 -0.4276 -1.7693 0.1877 -0.4743 -1.5544 0.0773 -0.4643 -1.3540 -0.0412 -0.3993 -1.1822 -0.1701 -0.2881 -1.0487 -0.3129 -0.1457 -0.9560 -0.4747 0.0085 -0.8998 -0.6599 0.1538 -0.8710 -0.8697 0.2707 -0.8580 -1.1000 0.3433 -0.8491 -1.3409 0.3617 -0.8347 -1.5791 0.3232 -0.8084 -1.8011 0.2313 -0.7668 -1.9952 0.0932 -0.7094 -2.1518 -0.0819 -0.6373 -2.2638 -0.2837 -0.5532 -2.3260 -0.5017 -0.4606 -2.3357 -0.7250 -0.3642 -2.2925 -0.9425 -0.2684 -2.1985 -1.1436 -0.1777 -2.0582 -1.3185 -0.0962 -1.8786 -1.4584 -0.0266 -1.6686 -1.5561 0.0290 -1.4386 -1.6061 0.0700 -1.2003 -1.6053 0.0966 -0.9657 -1.5530 0.1106 -0.7470 -1.4509 0.1146 -0.5558 -1.3029 0.1130 -0.4035 -1.1151 0.1114 -0.3003 -0.8966 0.1157 -0.2526 -0.6596 0.1297 -0.2598 -0.4183 0.1537 -0.3118 -0.1831 0.1863 -0.3927 0.0429 0.2285 -0.4846 0.2630 0.2844 -0.5702 0.4826 0.3594 -0.6328 0.7041 0.4568 -0.6576 0.9241 0.5759 -0.6350 1.1333 0.7118 -0.5628 1.3198 0.8579 -0.4456 1.4727 1.0075 -0.2917 1.5840 1.1544 -0.1107 1.6481 1.2924 0.0874 1.6622 1.4147 0.2929 1.6260 1.5140 0.4969 1.5422 1.5833 0.6912 1.4162 1.6163 0.8683 1.2548 1.6077 1.0204 1.0671 1.5551 1.1396 0.8635 1.4605 1.2188 0.6556 1.3321 1.2539 0.4537 1.1831 1.2460 0.2632 1.0281 1.2011 0.0827 0.8811 1.1280 -0.0954 0.7553 1.0376 -0.2814 0.6632 0.9407 -0.4832 0.6174 0.8441 -0.7001 0.6253 0.7477 -0.9217 0.6863 0.6469 -1.1329 0.7940 0.5370 -1.3194 0.9393 0.4158 -1.4700 1.1122 0.2839 -1.5758 1.3019 0.1444 -1.6309 1.4976 0.0024 -1.6324 1.6889 -0.1360 -1.5803))
    ("8_3" 8 0.2088 (0.8931 1.5192 0.8997 0.8246 1.7021 0.7434 0.7520 1.8414 0.5487 0.6748 1.9304 0.3280 0.5944 1.9653 0.0936 0.5136 1.9447 -0.1422 0.4358 1.8691 -0.3677 0.3654 1.7412 -0.5708 0.3070 1.5666 -0.7402 0.2647 1.3549 -0.8664 0.2397 1.1189 -0.9460 0.2297 0.8716 -0.9843 0.2291 0.6212 -0.9937 0.2310 0.3705 -0.9910 0.2282 0.1198 -0.9942 0.2147 -0.1288 -1.0213 0.1849 -0.3684 -1.0873 0.1317 -0.5864 -1.1979 0.0476 -0.7697 -1.3458 -0.0711 -0.9101 -1.5153 -0.2245 -1.0046 -1.6890 -0.4088 -1.0533 -1.8510 -0.6177 -1.0578 -1.9885 -0.8426 -1.0212 -2.0917 -1.0736 -0.9474 -2.1536 -1.2997 -0.8416 -2.1700 -1.5103 -0.7101 -2.1397 -1.6955 -0.5601 -2.0635 -1.8464 -0.4006 -1.9437 -1.9563 -0.2421 -1.7843 -2.0214 -0.0971 -1.5912 -2.0431 0.0218 -1.3721 -2.0290 0.1054 -1.1366 -1.9913 0.1527 -0.8935 -1.9424 0.1723 -0.6485 -1.8892 0.1799 -0.4036 -1.8299 0.1937 -0.1605 -1.7553 0.2280 0.0762 -1.6537 0.2892 0.2966 -1.5167 0.3745 0.4878 -1.3427 0.4745 0.6371 -1.1366 0.5770 0.7349 -0.9085 0.6710 0.7759 -0.6711 0.7479 0.7596 -0.4367 0.8033 0.6916 -0.2131 0.8372 0.5841 -0.0004 0.8540 0.4526 0.2078 0.8608 0.3130 0.4204 0.8667 0.1805 0.6447 0.8826 0.0700 0.8815 0.9173 -0.0031 1.1249 0.9710 -0.0246 1.3639 1.0343 0.0130 1.5879 1.0928 0.1078 1.7883 1.1332 0.2519 1.9588 1.1456 0.4346 2.0937 1.1240 0.6442 2.1887 1.0660 0.8683 2.2408 0.9726 1.0944 2.2484 0.8471 1.3107 2.2119 0.6951 1.5061 2.1339 0.5233 1.6703 2.0190 0.3386 1.7939 1.8753 0.1479 1.8687 1.7140 -0.0422 1.8884 1.5492 -0.2268 1.8515 1.3949 -0.4032 1.7636 1.2598 -0.5721 1.6372 1.1428 -0.7363 1.4883 1.0336 -0.8978 1.3307 0.9164 -1.0537 1.1732 0.7771 -1.1940 1.0194 0.6093 -1.3039 0.8697 0.4167 -1.3683 0.7236 0.2110 -1.3767 0.5815 0.0077 -1.3255 0.4451 -0.1781 -1.2172 0.3175 -0.3341 -1.0593 0.2022 -0.4531 -0.8634 0.1016 -0.5354 -0.6431 0.0155 -0.5884 -0.4101 -0.0599 -0.6246 -0.1719 -0.1291 -0.6587 0.0677 -0.1945 -0.7055 0.3068 -0.2536 -0.7796 0.5416 -0.2991 -0.8929 0.7634 -0.3238 -1.0498 0.9582 -0.3256 -1.2462 1.1121 -0.3088 -1.4720 1.2161 -0.2809 -1.7152 1.2656 -0.2495 -1.9637 1.2597 -0.2209 -2.2057 1.1995 -0.2002 -2.4298 1.0886 -0.1906 -2.6253 0.9326 -0.1942 -2.7831 0.7393 -0.2120 -2.8955 0.5180 -0.2439 -2.9570 0.2796 -0.2885 -2.9648 0.0358 -0.3440 -2.9185 -0.2016 -0.4080 -2.8206 -0.4211 -0.4777 -2.6758 -0.6117 -0.5505 -2.4912 -0.7636 -0.6241 -2.2758 -0.8679 -0.6970 -2.0413 -0.9175 -0.7685 -1.8018 -0.9077 -0.8400 -1.5732 -0.8392 -0.9148 -1.3693 -0.7206 -0.9983 -1.1971 -0.5679 -1.0968 -1.0527 -0.4012 -1.2158 -0.9232 -0.2400 -1.3573 -0.7905 -0.1005 -1.5176 -0.6377 0.0053 -1.6853 -0.4545 0.0715 -1.8423 -0.2409 0.0990 -1.9694 -0.0047 0.0941 -2.0516 0.2421 0.0653 -2.0807 0.4868 0.0207 -2.0541 0.7174 -0.0331 -1.9734 0.9230 -0.0907 -1.8430 1.0937 -0.1483 -1.6694 1.2210 -0.2025 -1.4609 1.2974 -0.2504 -1.2276 1.3183 -0.2897 -0.9815 1.2827 -0.3180 -0.7354 1.1962 -0.3339 -0.5012 1.0699 -0.3371 -0.2849 0.9179 -0.3289 -0.0858 0.7534 -0.3123 0.1026 0.5864 -0.2929 0.2886 0.4233 -0.2800 0.4786 0.2696 -0.2870 0.6763 0.1333 -0.3277 0.8823 0.0262 -0.4102 1.0928 -0.0394 -0.5325 1.3009 -0.0555 -0.6849 1.4986 -0.0193 -0.8544 1.6789 0.0680 -1.0284 1.8361 0.2025 -1.1953 1.9651 0.3781 -1.3451 2.0617 0.5866 -1.4693 2.1226 0.8183 -1.5609 2.1456 1.0621 -1.6151 2.1302 1.3062 -1.6290 2.0773 1.5389 -1.6016 1.9896 1.7490 -1.5343 1.8714 1.9263 -1.4301 1.7289 2.0623 -1.2935 1.5694 2.1504 -1.1304 1.4015 2.1859 -0.9471 1.2349 2.1667 -0.7509 1.0810 2.0941 -0.5492 0.9521 1.9748 -0.3491 0.8609 1.8224 -0.1558 0.8166 1.6549 0.0302 0.8210 1.4906 0.2139 0.8657 1.3426 0.4042 0.9342 1.2174 0.6096 1.0044 1.1154 0.8332 1.0522 1.0321 1.0691 1.0570 0.9604 1.3034 1.0066))
    ("8_4" 8 0.1984 (0.5632 -0.8851 0.2145 0.4961 -0.6675 0.2858 0.4651 -0.4595 0.3987 0.4627 -0.2705 0.5448 0.4795 -0.0995 0.7111 0.5058 0.0635 0.8842 0.5321 0.2319 1.0520 0.5490 0.4170 1.2023 0.5482 0.6237 1.3217 0.5238 0.8486 1.3979 0.4737 1.0805 1.4237 0.3993 1.3057 1.3978 0.3044 1.5118 1.3237 0.1946 1.6884 1.2065 0.0769 1.8278 1.0525 -0.0408 1.9246 0.8687 -0.1505 1.9754 0.6628 -0.2446 1.9783 0.4434 -0.3166 1.9334 0.2203 -0.3617 1.8421 0.0045 -0.3772 1.7076 -0.1921 -0.3626 1.5361 -0.3573 -0.3199 1.3366 -0.4813 -0.2545 1.1211 -0.5606 -0.1737 0.8999 -0.6011 -0.0850 0.6783 -0.6164 0.0052 0.4569 -0.6246 0.0909 0.2346 -0.6449 0.1650 0.0130 -0.6951 0.2167 -0.2018 -0.7856 0.2329 -0.4016 -0.9150 0.2042 -0.5793 -1.0717 0.1271 -0.7305 -1.2395 0.0033 -0.8528 -1.4028 -0.1621 -0.9454 -1.5479 -0.3610 -1.0074 -1.6645 -0.5837 -1.0384 -1.7445 -0.8193 -1.0386 -1.7832 -1.0561 -1.0089 -1.7780 -1.2824 -0.9515 -1.7284 -1.4870 -0.8706 -1.6357 -1.6591 -0.7726 -1.5026 -1.7901 -0.6667 -1.3335 -1.8750 -0.5647 -1.1351 -1.9155 -0.4782 -0.9162 -1.9207 -0.4145 -0.6859 -1.9040 -0.3723 -0.4512 -1.8779 -0.3418 -0.2154 -1.8483 -0.3070 0.0194 -1.8124 -0.2518 0.2492 -1.7616 -0.1661 0.4664 -1.6860 -0.0487 0.6600 -1.5785 0.0930 0.8192 -1.4373 0.2465 0.9352 -1.2660 0.3985 1.0021 -1.0723 0.5371 1.0173 -0.8671 0.6542 0.9832 -0.6605 0.7474 0.9077 -0.4587 0.8211 0.8028 -0.2627 0.8853 0.6817 -0.0703 0.9522 0.5564 0.1203 1.0322 0.4360 0.3088 1.1284 0.3246 0.4968 1.2347 0.2218 0.6898 1.3376 0.1250 0.8938 1.4212 0.0326 1.1107 1.4697 -0.0549 1.3357 1.4706 -0.1348 1.5581 1.4180 -0.2034 1.7653 1.3130 -0.2581 1.9459 1.1618 -0.2968 2.0910 0.9735 -0.3183 2.1944 0.7583 -0.3205 2.2518 0.5274 -0.3012 2.2614 0.2928 -0.2583 2.2238 0.0674 -0.1894 2.1437 -0.1356 -0.0929 2.0308 -0.3053 0.0314 1.8988 -0.4366 0.1809 1.7606 -0.5339 0.3500 1.6234 -0.6087 0.5310 1.4856 -0.6755 0.7148 1.3385 -0.7443 0.8904 1.1720 -0.8168 1.0457 0.9797 -0.8865 1.1690 0.7625 -0.9422 1.2510 0.5286 -0.9730 1.2871 0.2902 -0.9722 1.2763 0.0610 -0.9369 1.2204 -0.1457 -0.8676 1.1234 -0.3188 -0.7678 0.9928 -0.4531 -0.6438 0.8391 -0.5522 -0.5023 0.6739 -0.6272 -0.3477 0.5076 -0.6940 -0.1820 0.3486 -0.7695 -0.0063 0.2052 -0.8690 0.1752 0.0858 -1.0029 0.3523 -0.0021 -1.1744 0.5090 -0.0564 -1.3788 0.6297 -0.0815 -1.6059 0.7031 -0.0859 -1.8435 0.7237 -0.0783 -2.0796 0.6903 -0.0662 -2.3022 0.6051 -0.0550 -2.5007 0.4725 -0.0485 -2.6653 0.2997 -0.0492 -2.7884 0.0953 -0.0584 -2.8639 -0.1304 -0.0764 -2.8882 -0.3664 -0.1030 -2.8604 -0.6010 -0.1373 -2.7816 -0.8226 -0.1782 -2.6562 -1.0204 -0.2242 -2.4902 -1.1847 -0.2738 -2.2920 -1.3073 -0.3254 -2.0713 -1.3818 -0.3779 -1.8395 -1.4035 -0.4304 -1.6092 -1.3698 -0.4832 -1.3944 -1.2815 -0.5380 -1.2089 -1.1441 -0.5985 -1.0626 -0.9694 -0.6697 -0.9568 -0.7741 -0.7575 -0.8819 -0.5748 -0.8661 -0.8201 -0.3843 -0.9967 -0.7495 -0.2106 -1.1451 -0.6512 -0.0578 -1.3002 -0.5141 0.0731 -1.4454 -0.3378 0.1833 -1.5626 -0.1306 0.2755 -1.6369 0.0943 0.3522 -1.6591 0.3223 0.4142 -1.6258 0.5391 0.4608 -1.5378 0.7314 0.4906 -1.3996 0.8883 0.5031 -1.2202 1.0052 0.5008 -1.0119 1.0860 0.4891 -0.7873 1.1423 0.4753 -0.5553 1.1900 0.4669 -0.3211 1.2469 0.4689 -0.0888 1.3284 0.4805 0.1356 1.4440 0.4919 0.3444 1.5936 0.4867 0.5304 1.7677 0.4487 0.6893 1.9508 0.3679 0.8194 2.1264 0.2415 0.9203 2.2799 0.0736 0.9924 2.4001 -0.1278 1.0365 2.4794 -0.3523 1.0535 2.5131 -0.5885 1.0447 2.4994 -0.8245 1.0120 2.4389 -1.0490 0.9577 2.3345 -1.2508 0.8847 2.1912 -1.4203 0.7968 2.0160 -1.5492 0.6983 1.8173 -1.6310 0.5943 1.6048 -1.6620 0.4902 1.3883 -1.6408 0.3919 1.1777 -1.5685 0.3057 0.9822 -1.4493 0.2382 0.8102 -1.2892 0.1960 0.6688 -1.0972 0.1859))
    ("8_5" 8 0.2334 (0.7737 -0.7361 0.1363 0.6883 -0.6971 -0.1310 0.6352 -0.6851 -0.4088 0.6336 -0.7011 -0.6913 0.6951 -0.7355 -0.9652 0.8204 -0.7742 -1.2158 1.0017 -0.8034 -1.4309 1.2271 -0.8130 -1.6016 1.4827 -0.7965 -1.7218 1.7540 -0.7507 -1.7876 2.0265 -0.6752 -1.7971 2.2860 -0.5723 -1.7511 2.5192 -0.4460 -1.6527 2.7143 -0.3017 -1.5071 2.8615 -0.1462 -1.3222 2.9532 0.0135 -1.1074 2.9848 0.1699 -0.8738 2.9545 0.3160 -0.6334 2.8635 0.4451 -0.3986 2.7159 0.5519 -0.1821 2.5187 0.6326 0.0040 2.2813 0.6857 0.1483 2.0152 0.7126 0.2404 1.7341 0.7183 0.2718 1.4535 0.7125 0.2372 1.1887 0.7084 0.1377 0.9519 0.7207 -0.0166 0.7464 0.7598 -0.2075 0.5653 0.8265 -0.4150 0.3941 0.9124 -0.6240 0.2157 1.0033 -0.8246 0.0158 1.0824 -1.0092 -0.2126 1.1326 -1.1686 -0.4667 1.1401 -1.2927 -0.7346 1.0981 -1.3730 -1.0003 1.0067 -1.4050 -1.2475 0.8702 -1.3889 -1.4610 0.6943 -1.3298 -1.6279 0.4855 -1.2374 -1.7398 0.2506 -1.1261 -1.7963 -0.0021 -1.0117 -1.8071 -0.2648 -0.9062 -1.7894 -0.5318 -0.8127 -1.7612 -0.7993 -0.7230 -1.7343 -1.0622 -0.6207 -1.7108 -1.3112 -0.4878 -1.6849 -1.5327 -0.3135 -1.6466 -1.7121 -0.0981 -1.5865 -1.8389 0.1475 -1.4988 -1.9082 0.4074 -1.3819 -1.9195 0.6648 -1.2381 -1.8741 0.9041 -1.0733 -1.7748 1.1114 -0.8961 -1.6261 1.2741 -0.7167 -1.4364 1.3828 -0.5440 -1.2182 1.4343 -0.3822 -0.9858 1.4347 -0.2284 -0.7504 1.3988 -0.0751 -0.5178 1.3460 0.0855 -0.2893 1.2980 0.2549 -0.0633 1.2752 0.4233 0.1638 1.2918 0.5710 0.3982 1.3500 0.6767 0.6453 1.4388 0.7256 0.9054 1.5390 0.7111 1.1726 1.6307 0.6348 1.4366 1.6975 0.5044 1.6857 1.7285 0.3305 1.9086 1.7178 0.1255 2.0958 1.6636 -0.0979 2.2397 1.5665 -0.3269 2.3344 1.4300 -0.5493 2.3757 1.2600 -0.7542 2.3612 1.0654 -0.9320 2.2907 0.8569 -1.0742 2.1659 0.6466 -1.1730 1.9915 0.4471 -1.2222 1.7767 0.2698 -1.2201 1.5351 0.1225 -1.1712 1.2824 0.0045 -1.0854 1.0309 -0.0939 -0.9749 0.7878 -0.1889 -0.8532 0.5570 -0.2995 -0.7356 0.3426 -0.4425 -0.6407 0.1498 -0.6266 -0.5881 -0.0178 -0.8483 -0.5930 -0.1614 -1.0919 -0.6618 -0.2858 -1.3365 -0.7923 -0.3967 -1.5616 -0.9766 -0.4983 -1.7507 -1.2033 -0.5926 -1.8912 -1.4591 -0.6799 -1.9746 -1.7299 -0.7592 -1.9961 -2.0010 -0.8285 -1.9548 -2.2587 -0.8857 -1.8528 -2.4897 -0.9289 -1.6953 -2.6826 -0.9565 -1.4901 -2.8275 -0.9679 -1.2474 -2.9173 -0.9628 -0.9791 -2.9472 -0.9420 -0.6986 -2.9153 -0.9071 -0.4196 -2.8231 -0.8609 -0.1562 -2.6745 -0.8070 0.0785 -2.4763 -0.7508 0.2723 -2.2379 -0.6994 0.4158 -1.9712 -0.6623 0.5024 -1.6900 -0.6507 0.5303 -1.4095 -0.6772 0.5044 -1.1447 -0.7510 0.4374 -0.9055 -0.8732 0.3482 -0.6924 -1.0347 0.2546 -0.4967 -1.2198 0.1662 -0.3043 -1.4112 0.0845 -0.0997 -1.5914 0.0070 0.1278 -1.7418 -0.0693 0.3804 -1.8442 -0.1454 0.6503 -1.8847 -0.2196 0.9233 -1.8574 -0.2883 1.1832 -1.7635 -0.3484 1.4144 -1.6085 -0.3985 1.6029 -1.4018 -0.4405 1.7384 -1.1567 -0.4806 1.8176 -0.8891 -0.5275 1.8463 -0.6141 -0.5889 1.8393 -0.3419 -0.6673 1.8143 -0.0742 -0.7574 1.7857 0.1937 -0.8456 1.7586 0.4676 -0.9130 1.7284 0.7477 -0.9410 1.6845 1.0263 -0.9175 1.6156 1.2897 -0.8406 1.5133 1.5228 -0.7172 1.3737 1.7117 -0.5597 1.1986 1.8449 -0.3820 0.9955 1.9150 -0.1980 0.7766 1.9200 -0.0190 0.5551 1.8658 0.1488 0.3415 1.7653 0.3054 0.1414 1.6345 0.4577 -0.0432 1.4901 0.6170 -0.2100 1.3470 0.7960 -0.3511 1.2151 1.0030 -0.4529 1.0952 1.2384 -0.5021 0.9795 1.4920 -0.4925 0.8563 1.7465 -0.4256 0.7165 1.9833 -0.3085 0.5565 2.1850 -0.1516 0.3778 2.3382 0.0331 0.1861 2.4341 0.2329 -0.0112 2.4682 0.4353 -0.2068 2.4392 0.6276 -0.3933 2.3484 0.7980 -0.5632 2.1995 0.9355 -0.7082 1.9994 1.0317 -0.8194 1.7577 1.0810 -0.8888 1.4881 1.0822 -0.9132 1.2062 1.0403 -0.8968 0.9267 0.9657 -0.8513 0.6572 0.8719 -0.7923 0.3963))
    ("8_6" 8 0.2120 (1.7381 1.3627 -0.7636 1.6164 1.5625 -0.8750 1.4467 1.7425 -0.9524 1.2397 1.8931 -0.9932 1.0069 2.0071 -0.9964 0.7601 2.0789 -0.9630 0.5110 2.1043 -0.8956 0.2717 2.0810 -0.7987 0.0541 2.0089 -0.6778 -0.1304 1.8911 -0.5389 -0.2715 1.7348 -0.3876 -0.3612 1.5513 -0.2281 -0.3949 1.3544 -0.0629 -0.3706 1.1598 0.1067 -0.2893 0.9850 0.2799 -0.1565 0.8479 0.4551 0.0165 0.7611 0.6274 0.2165 0.7251 0.7885 0.4329 0.7298 0.9317 0.6603 0.7601 1.0531 0.8980 0.7986 1.1503 1.1465 0.8279 1.2197 1.4033 0.8321 1.2561 1.6605 0.7996 1.2545 1.9053 0.7257 1.2121 2.1237 0.6128 1.1303 2.3041 0.4683 1.0130 2.4378 0.3014 0.8665 2.5184 0.1215 0.6981 2.5418 -0.0622 0.5167 2.5058 -0.2417 0.3332 2.4115 -0.4103 0.1604 2.2641 -0.5637 0.0123 2.0746 -0.7009 -0.0994 1.8580 -0.8251 -0.1699 1.6285 -0.9414 -0.2046 1.3950 -1.0545 -0.2175 1.1594 -1.1637 -0.2267 0.9192 -1.2601 -0.2478 0.6723 -1.3284 -0.2887 0.4209 -1.3510 -0.3483 0.1740 -1.3145 -0.4179 -0.0553 -1.2148 -0.4856 -0.2537 -1.0576 -0.5407 -0.4142 -0.8571 -0.5765 -0.5398 -0.6305 -0.5920 -0.6428 -0.3921 -0.5909 -0.7409 -0.1518 -0.5806 -0.8532 0.0822 -0.5710 -0.9957 0.2990 -0.5725 -1.1773 0.4831 -0.5910 -1.3956 0.6186 -0.6246 -1.6396 0.6954 -0.6655 -1.8954 0.7107 -0.7047 -2.1490 0.6666 -0.7346 -2.3881 0.5674 -0.7496 -2.6010 0.4195 -0.7459 -2.7775 0.2313 -0.7213 -2.9092 0.0128 -0.6751 -2.9898 -0.2243 -0.6082 -3.0155 -0.4677 -0.5229 -2.9852 -0.7050 -0.4228 -2.9004 -0.9238 -0.3127 -2.7653 -1.1129 -0.1979 -2.5871 -1.2626 -0.0838 -2.3748 -1.3648 0.0244 -2.1399 -1.4135 0.1226 -1.8954 -1.4051 0.2082 -1.6556 -1.3386 0.2808 -1.4357 -1.2162 0.3427 -1.2508 -1.0439 0.3999 -1.1134 -0.8328 0.4613 -1.0293 -0.5995 0.5368 -0.9930 -0.3612 0.6326 -0.9899 -0.1287 0.7483 -1.0015 0.0965 0.8772 -1.0095 0.3201 1.0092 -0.9974 0.5485 1.1320 -0.9517 0.7834 1.2320 -0.8651 1.0192 1.2959 -0.7377 1.2441 1.3157 -0.5761 1.4451 1.2900 -0.3892 1.6115 1.2224 -0.1865 1.7350 1.1183 0.0219 1.8092 0.9831 0.2244 1.8300 0.8226 0.4081 1.7969 0.6428 0.5602 1.7140 0.4500 0.6690 1.5915 0.2491 0.7253 1.4447 0.0429 0.7248 1.2923 -0.1668 0.6703 1.1512 -0.3774 0.5707 1.0304 -0.5844 0.4380 0.9285 -0.7829 0.2827 0.8380 -0.9703 0.1123 0.7506 -1.1457 -0.0697 0.6600 -1.3074 -0.2628 0.5613 -1.4503 -0.4675 0.4511 -1.5657 -0.6826 0.3279 -1.6422 -0.9030 0.1939 -1.6688 -1.1197 0.0549 -1.6385 -1.3219 -0.0804 -1.5491 -1.4994 -0.2017 -1.4044 -1.6452 -0.2980 -1.2130 -1.7579 -0.3602 -0.9879 -1.8437 -0.3852 -0.7443 -1.9135 -0.3788 -0.4943 -1.9767 -0.3553 -0.2434 -2.0354 -0.3329 0.0086 -2.0819 -0.3285 0.2640 -2.1015 -0.3522 0.5216 -2.0792 -0.4046 0.7746 -2.0055 -0.4778 1.0121 -1.8787 -0.5595 1.2228 -1.7037 -0.6376 1.3974 -1.4896 -0.7028 1.5282 -1.2482 -0.7499 1.6099 -0.9919 -0.7766 1.6384 -0.7341 -0.7824 1.6117 -0.4886 -0.7675 1.5299 -0.2690 -0.7328 1.3967 -0.0861 -0.6801 1.2207 0.0555 -0.6127 1.0141 0.1594 -0.5352 0.7892 0.2358 -0.4529 0.5550 0.2967 -0.3722 0.3157 0.3527 -0.3023 0.0719 0.4115 -0.2568 -0.1768 0.4778 -0.2513 -0.4276 0.5543 -0.2981 -0.6708 0.6436 -0.4002 -0.8916 0.7468 -0.5508 -1.0755 0.8635 -0.7379 -1.2118 0.9918 -0.9477 -1.2937 1.1286 -1.1665 -1.3181 1.2697 -1.3813 -1.2841 1.4103 -1.5798 -1.1943 1.5450 -1.7507 -1.0535 1.6684 -1.8848 -0.8691 1.7751 -1.9747 -0.6506 1.8603 -2.0157 -0.4092 1.9198 -2.0054 -0.1571 1.9509 -1.9441 0.0928 1.9521 -1.8347 0.3278 1.9241 -1.6823 0.5356 1.8695 -1.4938 0.7051 1.7935 -1.2780 0.8268 1.7037 -1.0441 0.8935 1.6104 -0.8024 0.9009 1.5270 -0.5626 0.8487 1.4686 -0.3336 0.7423 1.4482 -0.1219 0.5941 1.4711 0.0704 0.4215 1.5309 0.2466 0.2405 1.6132 0.4139 0.0596 1.7002 0.5817 -0.1187 1.7729 0.7587 -0.2941 1.8128 0.9502 -0.4646 1.8039 1.1545 -0.6240))
    ("8_7" 8 0.2001 (1.0465 0.7600 -0.5744 0.8694 0.7439 -0.4076 0.7061 0.7092 -0.2297 0.5579 0.6710 -0.0397 0.4285 0.6437 0.1652 0.3262 0.6389 0.3863 0.2624 0.6621 0.6201 0.2474 0.7094 0.8585 0.2863 0.7708 1.0909 0.3787 0.8349 1.3068 0.5197 0.8914 1.4971 0.7016 0.9322 1.6538 0.9144 0.9515 1.7706 1.1468 0.9459 1.8429 1.3869 0.9136 1.8681 1.6222 0.8553 1.8458 1.8410 0.7732 1.7773 2.0325 0.6720 1.6661 2.1872 0.5576 1.5168 2.2972 0.4370 1.3361 2.3556 0.3177 1.1320 2.3579 0.2070 0.9153 2.3039 0.1113 0.6981 2.1995 0.0335 0.4922 2.0569 -0.0283 0.3043 1.8911 -0.0817 0.1336 1.7164 -0.1373 -0.0274 1.5467 -0.2062 -0.1886 1.3937 -0.2954 -0.3562 1.2614 -0.4044 -0.5298 1.1422 -0.5260 -0.7045 1.0204 -0.6508 -0.8752 0.8797 -0.7686 -1.0357 0.7087 -0.8690 -1.1772 0.5049 -0.9415 -1.2891 0.2756 -0.9779 -1.3619 0.0339 -0.9734 -1.3906 -0.2043 -0.9256 -1.3763 -0.4239 -0.8335 -1.3257 -0.6122 -0.6984 -1.2513 -0.7627 -0.5249 -1.1702 -0.8779 -0.3222 -1.0995 -0.9708 -0.1019 -1.0514 -1.0612 0.1236 -1.0297 -1.1699 0.3419 -1.0294 -1.3116 0.5398 -1.0394 -1.4915 0.7037 -1.0453 -1.7034 0.8230 -1.0338 -1.9338 0.8920 -0.9961 -2.1669 0.9107 -0.9285 -2.3885 0.8818 -0.8318 -2.5862 0.8100 -0.7093 -2.7500 0.7007 -0.5660 -2.8713 0.5603 -0.4084 -2.9442 0.3962 -0.2439 -2.9648 0.2167 -0.0805 -2.9319 0.0312 0.0737 -2.8472 -0.1510 0.2112 -2.7148 -0.3204 0.3255 -2.5412 -0.4679 0.4116 -2.3350 -0.5854 0.4664 -2.1062 -0.6656 0.4888 -1.8657 -0.7026 0.4798 -1.6253 -0.6918 0.4429 -1.3974 -0.6298 0.3840 -1.1948 -0.5160 0.3114 -1.0292 -0.3544 0.2359 -0.9065 -0.1555 0.1674 -0.8230 0.0664 0.1107 -0.7666 0.2994 0.0658 -0.7205 0.5366 0.0318 -0.6661 0.7733 0.0099 -0.5865 1.0037 0.0036 -0.4702 1.2173 0.0165 -0.3141 1.4009 0.0512 -0.1239 1.5423 0.1066 0.0897 1.6338 0.1793 0.3148 1.6716 0.2641 0.5400 1.6546 0.3551 0.7540 1.5832 0.4467 0.9452 1.4603 0.5340 1.1028 1.2932 0.6149 1.2188 1.0934 0.6919 1.2909 0.8749 0.7722 1.3229 0.6515 0.8643 1.3235 0.4338 0.9740 1.3027 0.2262 1.1004 1.2658 0.0265 1.2357 1.2126 -0.1717 1.3675 1.1394 -0.3743 1.4817 1.0436 -0.5828 1.5637 0.9256 -0.7925 1.6012 0.7899 -0.9942 1.5873 0.6437 -1.1774 1.5215 0.4946 -1.3324 1.4073 0.3498 -1.4506 1.2512 0.2161 -1.5252 1.0619 0.0995 -1.5511 0.8497 0.0058 -1.5256 0.6265 -0.0603 -1.4490 0.4051 -0.0951 -1.3256 0.1981 -0.0986 -1.1650 0.0151 -0.0757 -0.9795 -0.1415 -0.0350 -0.7815 -0.2780 0.0135 -0.5804 -0.4074 0.0603 -0.3851 -0.5459 0.0958 -0.2061 -0.7076 0.1090 -0.0557 -0.8986 0.0877 0.0567 -1.1135 0.0234 0.1283 -1.3370 -0.0862 0.1628 -1.5516 -0.2382 0.1669 -1.7418 -0.4261 0.1481 -1.8954 -0.6415 0.1132 -2.0036 -0.8739 0.0679 -2.0603 -1.1120 0.0169 -2.0627 -1.3439 -0.0361 -2.0106 -1.5580 -0.0872 -1.9065 -1.7433 -0.1326 -1.7553 -1.8904 -0.1671 -1.5644 -1.9922 -0.1838 -1.3439 -2.0463 -0.1755 -1.1066 -2.0571 -0.1369 -0.8663 -2.0358 -0.0679 -0.6335 -1.9961 0.0249 -0.4115 -1.9487 0.1292 -0.1960 -1.8966 0.2290 0.0205 -1.8342 0.3084 0.2424 -1.7513 0.3552 0.4667 -1.6388 0.3632 0.6825 -1.4928 0.3330 0.8749 -1.3158 0.2702 1.0298 -1.1152 0.1830 1.1368 -0.9012 0.0801 1.1907 -0.6839 -0.0298 1.1926 -0.4704 -0.1394 1.1499 -0.2634 -0.2436 1.0738 -0.0618 -0.3408 0.9768 0.1368 -0.4343 0.8702 0.3335 -0.5314 0.7634 0.5275 -0.6403 0.6632 0.7175 -0.7634 0.5723 0.9047 -0.8941 0.4860 1.0929 -1.0196 0.3946 1.2851 -1.1252 0.2880 1.4800 -1.1957 0.1600 1.6705 -1.2196 0.0102 1.8463 -1.1912 -0.1558 1.9974 -1.1117 -0.3293 2.1156 -0.9859 -0.5010 2.1949 -0.8211 -0.6618 2.2315 -0.6263 -0.8031 2.2244 -0.4118 -0.9182 2.1745 -0.1885 -1.0017 2.0847 0.0326 -1.0500 1.9589 0.2409 -1.0601 1.8027 0.4254 -1.0308 1.6236 0.5756 -0.9627 1.4311 0.6828 -0.8593 1.2356 0.7431 -0.7271))
    ("8_8" 8 0.2172 (2.3101 -0.6236 -0.7758 2.2504 -0.6293 -0.5163 2.1335 -0.6149 -0.2775 1.9692 -0.5821 -0.0703 1.7720 -0.5348 0.1028 1.5570 -0.4767 0.2497 1.3375 -0.4102 0.3863 1.1258 -0.3356 0.5307 0.9348 -0.2511 0.6965 0.7748 -0.1548 0.8869 0.6467 -0.0463 1.0942 0.5414 0.0749 1.3074 0.4448 0.2106 1.5158 0.3439 0.3648 1.7087 0.2284 0.5403 1.8728 0.0939 0.7359 1.9938 -0.0579 0.9445 2.0601 -0.2207 1.1552 2.0660 -0.3868 1.3562 2.0117 -0.5487 1.5363 1.9009 -0.6993 1.6851 1.7392 -0.8306 1.7932 1.5343 -0.9341 1.8544 1.2967 -1.0012 1.8670 1.0393 -1.0244 1.8366 0.7757 -0.9982 1.7748 0.5179 -0.9204 1.6987 0.2747 -0.7940 1.6271 0.0513 -0.6287 1.5752 -0.1514 -0.4380 1.5482 -0.3359 -0.2321 1.5383 -0.5054 -0.0154 1.5296 -0.6609 0.2104 1.5031 -0.8005 0.4416 1.4419 -0.9182 0.6692 1.3342 -1.0051 0.8785 1.1770 -1.0532 1.0534 0.9765 -1.0612 1.1817 0.7444 -1.0368 1.2586 0.4928 -0.9945 1.2875 0.2312 -0.9518 1.2781 -0.0339 -0.9240 1.2442 -0.2985 -0.9197 1.1968 -0.5605 -0.9375 1.1383 -0.8191 -0.9685 1.0623 -1.0730 -0.9994 0.9595 -1.3185 -1.0167 0.8229 -1.5471 -1.0085 0.6511 -1.7465 -0.9674 0.4496 -1.9032 -0.8915 0.2285 -2.0066 -0.7850 -0.0006 -2.0500 -0.6566 -0.2273 -2.0310 -0.5180 -0.4436 -1.9533 -0.3834 -0.6472 -1.8276 -0.2658 -0.8404 -1.6696 -0.1717 -1.0282 -1.4952 -0.0973 -1.2137 -1.3157 -0.0293 -1.3930 -1.1345 0.0495 -1.5549 -0.9491 0.1524 -1.6831 -0.7554 0.2831 -1.7619 -0.5511 0.4348 -1.7805 -0.3380 0.5934 -1.7344 -0.1226 0.7428 -1.6258 0.0852 0.8690 -1.4632 0.2743 0.9622 -1.2604 0.4376 1.0186 -1.0336 0.5762 1.0405 -0.7973 0.6999 1.0341 -0.5628 0.8246 1.0074 -0.3415 0.9682 0.9682 -0.1471 1.1443 0.9209 0.0045 1.3557 0.8636 0.1016 1.5923 0.7895 0.1403 1.8371 0.6922 0.1229 2.0723 0.5684 0.0561 2.2820 0.4184 -0.0517 2.4533 0.2453 -0.1909 2.5763 0.0544 -0.3513 2.6441 -0.1472 -0.5225 2.6523 -0.3510 -0.6947 2.6004 -0.5475 -0.8589 2.4911 -0.7265 -1.0081 2.3305 -0.8778 -1.1366 2.1273 -0.9924 -1.2391 1.8919 -1.0634 -1.3108 1.6364 -1.0859 -1.3473 1.3741 -1.0580 -1.3463 1.1188 -0.9820 -1.3088 0.8825 -0.8648 -1.2398 0.6717 -0.7168 -1.1476 0.4860 -0.5489 -1.0412 0.3199 -0.3692 -0.9294 0.1662 -0.1818 -0.8213 0.0181 0.0122 -0.7291 -0.1313 0.2132 -0.6676 -0.2884 0.4197 -0.6509 -0.4589 0.6238 -0.6869 -0.6454 0.8105 -0.7733 -0.8463 0.9625 -0.8998 -1.0566 1.0657 -1.0529 -1.2695 1.1121 -1.2188 -1.4775 1.0983 -1.3847 -1.6725 1.0252 -1.5397 -1.8468 0.8965 -1.6739 -1.9929 0.7188 -1.7795 -2.1044 0.5012 -1.8501 -2.1764 0.2547 -1.8810 -2.2060 -0.0082 -1.8699 -2.1924 -0.2740 -1.8165 -2.1373 -0.5291 -1.7228 -2.0443 -0.7604 -1.5928 -1.9190 -0.9562 -1.4325 -1.7687 -1.1067 -1.2486 -1.6025 -1.2043 -1.0489 -1.4308 -1.2441 -0.8411 -1.2654 -1.2240 -0.6330 -1.1193 -1.1448 -0.4323 -1.0064 -1.0112 -0.2460 -0.9397 -0.8330 -0.0791 -0.9281 -0.6258 0.0678 -0.9704 -0.4076 0.1995 -1.0542 -0.1913 0.3246 -1.1612 0.0188 0.4530 -1.2708 0.2256 0.5931 -1.3628 0.4331 0.7492 -1.4171 0.6422 0.9190 -1.4174 0.8474 1.0944 -1.3558 1.0380 1.2645 -1.2342 1.2029 1.4198 -1.0613 1.3329 1.5530 -0.8484 1.4215 1.6585 -0.6076 1.4645 1.7315 -0.3515 1.4600 1.7678 -0.0925 1.4090 1.7639 0.1568 1.3154 1.7176 0.3845 1.1852 1.6290 0.5785 1.0257 1.5010 0.7275 0.8458 1.3402 0.8221 0.6559 1.1564 0.8584 0.4666 0.9614 0.8401 0.2858 0.7664 0.7786 0.1146 0.5808 0.6883 -0.0545 0.4135 0.5841 -0.2343 0.2751 0.4799 -0.4370 0.1789 0.3855 -0.6668 0.1378 0.3042 -0.9171 0.1589 0.2334 -1.1729 0.2416 0.1679 -1.4174 0.3802 0.1027 -1.6353 0.5656 0.0342 -1.8138 0.7865 -0.0392 -1.9434 1.0302 -0.1172 -2.0172 1.2836 -0.1982 -2.0316 1.5331 -0.2795 -1.9863 1.7659 -0.3585 -1.8838 1.9698 -0.4326 -1.7291 2.1338 -0.4992 -1.5301 2.2492 -0.5556 -1.2968 2.3093 -0.5981 -1.0408))
    ("8_9" 8 0.1997 (0.2787 0.6199 -0.0300 0.3101 0.8202 -0.1656 0.3599 1.0420 -0.2539 0.4312 1.2726 -0.2889 0.5262 1.4965 -0.2718 0.6456 1.6995 -0.2087 0.7878 1.8699 -0.1075 0.9489 1.9982 0.0232 1.1231 2.0774 0.1745 1.3029 2.1033 0.3372 1.4800 2.0745 0.5024 1.6456 1.9924 0.6615 1.7915 1.8614 0.8066 1.9098 1.6878 0.9305 1.9946 1.4806 1.0273 2.0415 1.2502 1.0920 2.0479 1.0081 1.1209 2.0142 0.7667 1.1115 1.9434 0.5386 1.0623 1.8416 0.3358 0.9730 1.7190 0.1686 0.8447 1.5897 0.0433 0.6801 1.4703 -0.0393 0.4841 1.3765 -0.0863 0.2638 1.3174 -0.1107 0.0282 1.2910 -0.1265 -0.2142 1.2858 -0.1437 -0.4579 1.2843 -0.1678 -0.7011 1.2674 -0.2019 -0.9424 1.2178 -0.2473 -1.1770 1.1236 -0.3034 -1.3950 0.9827 -0.3675 -1.5833 0.8011 -0.4364 -1.7308 0.5899 -0.5067 -1.8305 0.3607 -0.5749 -1.8782 0.1251 -0.6375 -1.8716 -0.1051 -0.6900 -1.8103 -0.3174 -0.7278 -1.6966 -0.5000 -0.7466 -1.5361 -0.6421 -0.7438 -1.3380 -0.7361 -0.7196 -1.1143 -0.7810 -0.6773 -0.8782 -0.7841 -0.6226 -0.6403 -0.7602 -0.5621 -0.4047 -0.7273 -0.5022 -0.1701 -0.7049 -0.4498 0.0675 -0.7117 -0.4119 0.3086 -0.7632 -0.3932 0.5463 -0.8670 -0.3921 0.7668 -1.0209 -0.4020 0.9557 -1.2155 -0.4153 1.1019 -1.4391 -0.4248 1.1989 -1.6788 -0.4254 1.2435 -1.9223 -0.4135 1.2346 -2.1570 -0.3870 1.1738 -2.3711 -0.3453 1.0647 -2.5539 -0.2894 0.9132 -2.6960 -0.2213 0.7270 -2.7902 -0.1444 0.5156 -2.8319 -0.0627 0.2896 -2.8187 0.0194 0.0603 -2.7512 0.0979 -0.1605 -2.6330 0.1695 -0.3615 -2.4700 0.2323 -0.5317 -2.2706 0.2857 -0.6614 -2.0451 0.3312 -0.7426 -1.8062 0.3723 -0.7689 -1.5684 0.4151 -0.7369 -1.3472 0.4672 -0.6484 -1.1563 0.5357 -0.5131 -1.0007 0.6237 -0.3468 -0.8747 0.7285 -0.1657 -0.7642 0.8439 0.0192 -0.6514 0.9623 0.2008 -0.5194 1.0746 0.3729 -0.3560 1.1701 0.5270 -0.1576 1.2375 0.6517 0.0691 1.2699 0.7352 0.3104 1.2673 0.7693 0.5517 1.2370 0.7516 0.7821 1.1904 0.6860 0.9971 1.1380 0.5827 1.1991 1.0848 0.4560 1.3948 1.0279 0.3210 1.5893 0.9570 0.1912 1.7813 0.8588 0.0768 1.9618 0.7232 -0.0156 2.1170 0.5477 -0.0834 2.2335 0.3380 -0.1274 2.3024 0.1053 -0.1510 2.3189 -0.1379 -0.1575 2.2817 -0.3788 -0.1498 2.1916 -0.6045 -0.1294 2.0522 -0.8020 -0.0976 1.8708 -0.9594 -0.0556 1.6586 -1.0687 -0.0055 1.4288 -1.1300 0.0493 1.1922 -1.1534 0.1052 0.9539 -1.1558 0.1594 0.7148 -1.1573 0.2098 0.4754 -1.1760 0.2549 0.2384 -1.2206 0.2936 0.0048 -1.2857 0.3245 -0.2283 -1.3556 0.3460 -0.4660 -1.4111 0.3565 -0.7090 -1.4337 0.3544 -0.9512 -1.4085 0.3395 -1.1798 -1.3279 0.3135 -1.3802 -1.1930 0.2810 -1.5407 -1.0123 0.2488 -1.6562 -0.7988 0.2253 -1.7303 -0.5663 0.2173 -1.7742 -0.3262 0.2268 -1.8017 -0.0843 0.2481 -1.8239 0.1583 0.2680 -1.8442 0.4017 0.2693 -1.8575 0.6432 0.2365 -1.8535 0.8753 0.1612 -1.8212 1.0871 0.0449 -1.7537 1.2684 -0.1037 -1.6500 1.4106 -0.2724 -1.5135 1.5079 -0.4496 -1.3507 1.5566 -0.6246 -1.1697 1.5544 -0.7880 -0.9797 1.5012 -0.9313 -0.7911 1.3990 -1.0474 -0.6140 1.2533 -1.1303 -0.4561 1.0733 -1.1769 -0.3204 0.8707 -1.1880 -0.2045 0.6567 -1.1675 -0.1026 0.4393 -1.1222 -0.0094 0.2221 -1.0602 0.0774 0.0042 -0.9912 0.1565 -0.2180 -0.9274 0.2248 -0.4477 -0.8797 0.2803 -0.6839 -0.8513 0.3241 -0.9236 -0.8329 0.3598 -1.1640 -0.8072 0.3913 -1.4007 -0.7561 0.4224 -1.6252 -0.6656 0.4554 -1.8250 -0.5297 0.4910 -1.9872 -0.3511 0.5287 -2.1019 -0.1393 0.5660 -2.1628 0.0939 0.5990 -2.1675 0.3355 0.6237 -2.1167 0.5727 0.6372 -2.0147 0.7939 0.6386 -1.8675 0.9883 0.6283 -1.6822 1.1466 0.6074 -1.4676 1.2606 0.5772 -1.2339 1.3237 0.5391 -0.9932 1.3322 0.4949 -0.7577 1.2867 0.4471 -0.5376 1.1927 0.3987 -0.3387 1.0597 0.3528 -0.1610 0.8985 0.3127 -0.0012 0.7181 0.2823 0.1467 0.5260 0.2651 0.2916 0.3299 0.2637 0.4454 0.1401))
    ("8_10" 8 0.2034 (1.0535 0.1260 -1.0522 0.9605 -0.0799 -0.9448 0.8696 -0.2730 -0.8141 0.7944 -0.4641 -0.6711 0.7492 -0.6634 -0.5270 0.7483 -0.8731 -0.3912 0.8020 -1.0838 -0.2682 0.9118 -1.2788 -0.1573 1.0708 -1.4420 -0.0551 1.2676 -1.5615 0.0418 1.4889 -1.6293 0.1359 1.7207 -1.6412 0.2280 1.9494 -1.5966 0.3181 2.1619 -1.4977 0.4045 2.3462 -1.3496 0.4850 2.4927 -1.1600 0.5557 2.5943 -0.9389 0.6123 2.6468 -0.6976 0.6502 2.6485 -0.4483 0.6655 2.5992 -0.2036 0.6560 2.5009 0.0233 0.6214 2.3579 0.2197 0.5636 2.1783 0.3753 0.4865 1.9732 0.4858 0.3960 1.7538 0.5548 0.2977 1.5286 0.5927 0.1953 1.3023 0.6128 0.0902 1.0774 0.6282 -0.0186 0.8565 0.6523 -0.1337 0.6445 0.6996 -0.2577 0.4477 0.7815 -0.3886 0.2693 0.8999 -0.5177 0.1039 1.0453 -0.6366 -0.0610 1.2023 -0.7404 -0.2395 1.3545 -0.8275 -0.4415 1.4849 -0.8962 -0.6686 1.5771 -0.9441 -0.9136 1.6192 -0.9683 -1.1630 1.6063 -0.9674 -1.4023 1.5398 -0.9413 -1.6185 1.4251 -0.8916 -1.8003 1.2689 -0.8214 -1.9380 1.0787 -0.7360 -2.0237 0.8631 -0.6437 -2.0538 0.6311 -0.5561 -2.0306 0.3925 -0.4859 -1.9645 0.1554 -0.4419 -1.8706 -0.0758 -0.4248 -1.7635 -0.3020 -0.4258 -1.6509 -0.5256 -0.4288 -1.5327 -0.7458 -0.4161 -1.4026 -0.9551 -0.3740 -1.2538 -1.1404 -0.2967 -1.0834 -1.2867 -0.1873 -0.8944 -1.3819 -0.0548 -0.6940 -1.4188 0.0896 -0.4914 -1.3950 0.2336 -0.2960 -1.3126 0.3656 -0.1156 -1.1793 0.4757 0.0457 -1.0076 0.5591 0.1886 -0.8113 0.6195 0.3167 -0.6017 0.6679 0.4331 -0.3866 0.7209 0.5370 -0.1712 0.7944 0.6204 0.0403 0.8984 0.6702 0.2460 1.0313 0.6739 0.4458 1.1814 0.6248 0.6393 1.3316 0.5229 0.8245 1.4647 0.3739 0.9969 1.5670 0.1874 1.1511 1.6289 -0.0249 1.2819 1.6444 -0.2497 1.3853 1.6110 -0.4739 1.4588 1.5288 -0.6843 1.5001 1.4007 -0.8689 1.5074 1.2326 -1.0164 1.4793 1.0331 -1.1178 1.4161 0.8138 -1.1689 1.3221 0.5881 -1.1734 1.2058 0.3668 -1.1426 1.0774 0.1544 -1.0928 0.9455 -0.0525 -1.0423 0.8165 -0.2610 -1.0103 0.6950 -0.4773 -1.0154 0.5835 -0.7010 -1.0717 0.4807 -0.9216 -1.1828 0.3815 -1.1220 -1.3412 0.2791 -1.2857 -1.5332 0.1687 -1.4012 -1.7432 0.0482 -1.4623 -1.9565 -0.0817 -1.4667 -2.1595 -0.2179 -1.4152 -2.3402 -0.3555 -1.3112 -2.4884 -0.4889 -1.1608 -2.5963 -0.6117 -0.9719 -2.6582 -0.7181 -0.7545 -2.6709 -0.8027 -0.5199 -2.6338 -0.8615 -0.2799 -2.5485 -0.8918 -0.0471 -2.4192 -0.8926 0.1666 -2.2518 -0.8648 0.3500 -2.0541 -0.8114 0.4930 -1.8352 -0.7372 0.5877 -1.6050 -0.6492 0.6283 -1.3739 -0.5560 0.6114 -1.1524 -0.4679 0.5368 -0.9509 -0.3969 0.4076 -0.7781 -0.3553 0.2321 -0.6395 -0.3525 0.0244 -0.5335 -0.3897 -0.1989 -0.4510 -0.4614 -0.4239 -0.3766 -0.5599 -0.6415 -0.2921 -0.6773 -0.8457 -0.1813 -0.8045 -1.0303 -0.0332 -0.9309 -1.1868 0.1542 -1.0452 -1.3061 0.3738 -1.1374 -1.3812 0.6138 -1.2003 -1.4095 0.8612 -1.2299 -1.3911 1.1028 -1.2237 -1.3280 1.3253 -1.1812 -1.2229 1.5158 -1.1055 -1.0802 1.6631 -1.0042 -0.9058 1.7602 -0.8893 -0.7064 1.8053 -0.7760 -0.4883 1.8024 -0.6809 -0.2573 1.7614 -0.6186 -0.0187 1.6964 -0.5964 0.2217 1.6197 -0.6104 0.4594 1.5349 -0.6482 0.6918 1.4369 -0.6941 0.9175 1.3175 -0.7325 1.1339 1.1696 -0.7497 1.3347 0.9912 -0.7359 1.5091 0.7870 -0.6873 1.6444 0.5671 -0.6062 1.7303 0.3442 -0.4980 1.7617 0.1318 -0.3686 1.7383 -0.0574 -0.2233 1.6641 -0.2118 -0.0663 1.5463 -0.3220 0.0991 1.3949 -0.3814 0.2707 1.2233 -0.3880 0.4482 1.0476 -0.3463 0.6324 0.8838 -0.2666 0.8231 0.7431 -0.1606 1.0174 0.6263 -0.0355 1.2084 0.5240 0.1067 1.3871 0.4217 0.2645 1.5424 0.3054 0.4334 1.6618 0.1651 0.6050 1.7333 -0.0017 0.7677 1.7498 -0.1904 0.9119 1.7097 -0.3904 1.0313 1.6163 -0.5889 1.1234 1.4750 -0.7731 1.1871 1.2924 -0.9312 1.2212 1.0767 -1.0524 1.2240 0.8386 -1.1278 1.1947 0.5919 -1.1520 1.1354 0.3507 -1.1247))
    ("8_11" 8 0.1915 (1.4628 1.7453 0.6784 1.6752 1.6504 0.6458 1.8599 1.5138 0.5973 2.0079 1.3423 0.5349 2.1112 1.1448 0.4611 2.1639 0.9313 0.3785 2.1615 0.7136 0.2907 2.1027 0.5040 0.2027 1.9910 0.3150 0.1196 1.8356 0.1551 0.0454 1.6506 0.0251 -0.0191 1.4496 -0.0827 -0.0770 1.2442 -0.1829 -0.1332 1.0444 -0.2927 -0.1914 0.8602 -0.4259 -0.2517 0.6984 -0.5864 -0.3097 0.5568 -0.7674 -0.3603 0.4246 -0.9580 -0.3996 0.2875 -1.1478 -0.4233 0.1332 -1.3252 -0.4269 -0.0448 -1.4772 -0.4062 -0.2448 -1.5907 -0.3588 -0.4580 -1.6559 -0.2852 -0.6714 -1.6681 -0.1880 -0.8708 -1.6280 -0.0708 -1.0434 -1.5416 0.0630 -1.1804 -1.4203 0.2103 -1.2808 -1.2785 0.3688 -1.3529 -1.1291 0.5357 -1.4105 -0.9778 0.7065 -1.4680 -0.8219 0.8731 -1.5339 -0.6535 1.0236 -1.6078 -0.4656 1.1439 -1.6810 -0.2566 1.2223 -1.7409 -0.0315 1.2524 -1.7761 0.1999 1.2340 -1.7796 0.4262 1.1711 -1.7493 0.6356 1.0693 -1.6865 0.8178 0.9350 -1.5946 0.9633 0.7752 -1.4784 1.0641 0.5978 -1.3437 1.1141 0.4120 -1.1976 1.1107 0.2282 -1.0472 1.0563 0.0561 -0.8983 0.9594 -0.0978 -0.7537 0.8316 -0.2322 -0.6137 0.6844 -0.3512 -0.4785 0.5270 -0.4622 -0.3497 0.3663 -0.5761 -0.2306 0.2101 -0.7055 -0.1236 0.0701 -0.8611 -0.0265 -0.0379 -1.0458 0.0686 -0.0987 -1.2518 0.1703 -0.1047 -1.4633 0.2851 -0.0574 -1.6626 0.4157 0.0354 -1.8342 0.5616 0.1631 -1.9667 0.7197 0.3144 -2.0520 0.8851 0.4779 -2.0849 1.0509 0.6429 -2.0637 1.2093 0.7997 -1.9897 1.3516 0.9407 -1.8671 1.4691 1.0597 -1.7023 1.5540 1.1515 -1.5035 1.5998 1.2114 -1.2811 1.6040 1.2366 -1.0476 1.5696 1.2272 -0.8154 1.5060 1.1876 -0.5925 1.4259 1.1256 -0.3802 1.3419 1.0501 -0.1737 1.2643 0.9701 0.0336 1.1971 0.8944 0.2461 1.1353 0.8304 0.4639 1.0654 0.7820 0.6833 0.9720 0.7474 0.8964 0.8441 0.7202 1.0916 0.6786 0.6917 1.2558 0.4807 0.6537 1.3764 0.2619 0.6020 1.4439 0.0366 0.5370 1.4530 -0.1809 0.4638 1.4036 -0.3791 0.3896 1.3017 -0.5531 0.3207 1.1594 -0.7066 0.2601 0.9918 -0.8506 0.2078 0.8131 -0.9992 0.1610 0.6367 -1.1650 0.1147 0.4765 -1.3541 0.0614 0.3476 -1.5620 -0.0080 0.2632 -1.7745 -0.1018 0.2295 -1.9747 -0.2238 0.2441 -2.1473 -0.3731 0.2990 -2.2814 -0.5459 0.3847 -2.3689 -0.7357 0.4918 -2.4052 -0.9346 0.6114 -2.3884 -1.1334 0.7352 -2.3193 -1.3226 0.8559 -2.2015 -1.4928 0.9669 -2.0410 -1.6354 1.0622 -1.8462 -1.7430 1.1372 -1.6269 -1.8104 1.1877 -1.3944 -1.8344 1.2108 -1.1605 -1.8145 1.2044 -0.9369 -1.7528 1.1675 -0.7349 -1.6536 1.1001 -0.5650 -1.5236 1.0034 -0.4361 -1.3715 0.8792 -0.3560 -1.2084 0.7306 -0.3298 -1.0476 0.5615 -0.3578 -0.9033 0.3784 -0.4324 -0.7860 0.1890 -0.5398 -0.6961 0.0002 -0.6653 -0.6235 -0.1852 -0.7951 -0.5536 -0.3687 -0.9151 -0.4725 -0.5541 -1.0108 -0.3698 -0.7427 -1.0678 -0.2410 -0.9306 -1.0765 -0.0879 -1.1084 -1.0341 0.0822 -1.2645 -0.9436 0.2598 -1.3887 -0.8117 0.4342 -1.4741 -0.6461 0.5950 -1.5176 -0.4552 0.7318 -1.5198 -0.2472 0.8350 -1.4849 -0.0297 0.8959 -1.4202 0.1895 0.9070 -1.3367 0.4031 0.8643 -1.2490 0.6045 0.7694 -1.1744 0.7888 0.6317 -1.1268 0.9542 0.4656 -1.1097 1.1008 0.2816 -1.1142 1.2288 0.0844 -1.1242 1.3386 -0.1236 -1.1213 1.4291 -0.3381 -1.0888 1.4977 -0.5503 -1.0151 1.5416 -0.7475 -0.8954 1.5593 -0.9168 -0.7337 1.5503 -1.0483 -0.5394 1.5145 -1.1364 -0.3247 1.4517 -1.1790 -0.1024 1.3625 -1.1761 0.1148 1.2489 -1.1294 0.3151 1.1156 -1.0414 0.4872 0.9689 -0.9159 0.6209 0.8169 -0.7596 0.7081 0.6677 -0.5819 0.7445 0.5280 -0.3933 0.7337 0.4017 -0.2005 0.6866 0.2912 -0.0041 0.6189 0.1988 0.2005 0.5485 0.1292 0.4178 0.4920 0.0901 0.6476 0.4620 0.0915 0.8824 0.4626 0.1401 1.1106 0.4896 0.2374 1.3198 0.5334 0.3798 1.4997 0.5835 0.5605 1.6422 0.6306 0.7703 1.7411 0.6675 0.9985 1.7921 0.6892 1.2334 1.7934 0.6931))
    ("8_12" 8 0.2177 (1.3848 1.1627 0.4050 1.6504 1.2135 0.4226 1.9212 1.2133 0.4159 2.1840 1.1572 0.3824 2.4240 1.0468 0.3231 2.6282 0.8887 0.2417 2.7861 0.6917 0.1437 2.8902 0.4662 0.0357 2.9351 0.2233 -0.0753 2.9187 -0.0252 -0.1817 2.8415 -0.2668 -0.2766 2.7071 -0.4885 -0.3548 2.5225 -0.6777 -0.4138 2.2972 -0.8228 -0.4530 2.0432 -0.9140 -0.4748 1.7743 -0.9445 -0.4842 1.5056 -0.9116 -0.4897 1.2518 -0.8179 -0.5030 1.0258 -0.6729 -0.5382 0.8355 -0.4929 -0.6073 0.6825 -0.2969 -0.7149 0.5613 -0.0988 -0.8550 0.4614 0.0958 -1.0156 0.3709 0.2878 -1.1847 0.2782 0.4810 -1.3512 0.1725 0.6796 -1.5029 0.0450 0.8852 -1.6252 -0.1084 1.0945 -1.7030 -0.2850 1.2986 -1.7248 -0.4762 1.4865 -1.6865 -0.6718 1.6476 -1.5909 -0.8619 1.7735 -1.4448 -1.0380 1.8565 -1.2565 -1.1916 1.8903 -1.0361 -1.3142 1.8705 -0.7955 -1.3971 1.7982 -0.5481 -1.4329 1.6822 -0.3060 -1.4175 1.5386 -0.0768 -1.3508 1.3870 0.1376 -1.2381 1.2461 0.3400 -1.0901 1.1289 0.5347 -0.9190 1.0377 0.7244 -0.7324 0.9639 0.9070 -0.5321 0.8933 1.0760 -0.3182 0.8111 1.2209 -0.0931 0.7055 1.3287 0.1345 0.5703 1.3855 0.3495 0.4059 1.3822 0.5345 0.2182 1.3202 0.6753 0.0140 1.2115 0.7654 -0.2027 1.0761 0.8068 -0.4304 0.9351 0.8085 -0.6677 0.8038 0.7811 -0.9113 0.6874 0.7330 -1.1567 0.5821 0.6675 -1.3997 0.4806 0.5829 -1.6350 0.3752 0.4735 -1.8544 0.2593 0.3334 -2.0465 0.1292 0.1607 -2.1980 -0.0144 -0.0401 -2.2971 -0.1666 -0.2595 -2.3369 -0.3204 -0.4852 -2.3147 -0.4684 -0.7042 -2.2312 -0.6041 -0.9032 -2.0900 -0.7213 -1.0703 -1.8978 -0.8133 -1.1965 -1.6656 -0.8723 -1.2787 -1.4083 -0.8904 -1.3210 -1.1425 -0.8602 -1.3345 -0.8853 -0.7765 -1.3366 -0.6524 -0.6382 -1.3482 -0.4556 -0.4525 -1.3864 -0.2980 -0.2354 -1.4565 -0.1729 -0.0052 -1.5513 -0.0669 0.2258 -1.6582 0.0371 0.4526 -1.7629 0.1570 0.6723 -1.8504 0.3073 0.8802 -1.9065 0.4953 1.0671 -1.9209 0.7177 1.2207 -1.8898 0.9630 1.3309 -1.8151 1.2160 1.3922 -1.7017 1.4617 1.4031 -1.5555 1.6865 1.3651 -1.3832 1.8780 1.2817 -1.1930 2.0259 1.1580 -0.9949 2.1221 1.0004 -0.8004 2.1621 0.8163 -0.6212 2.1446 0.6140 -0.4691 2.0718 0.4021 -0.3546 1.9491 0.1895 -0.2870 1.7859 -0.0158 -0.2735 1.5948 -0.2071 -0.3190 1.3915 -0.3802 -0.4251 1.1944 -0.5325 -0.5879 1.0221 -0.6632 -0.7962 0.8866 -0.7711 -1.0343 0.7860 -0.8530 -1.2881 0.7057 -0.9046 -1.5467 0.6257 -0.9224 -1.7985 0.5269 -0.9050 -2.0296 0.3954 -0.8530 -2.2242 0.2265 -0.7697 -2.3681 0.0250 -0.6603 -2.4525 -0.1976 -0.5313 -2.4735 -0.4272 -0.3894 -2.4312 -0.6501 -0.2414 -2.3290 -0.8539 -0.0953 -2.1724 -1.0287 0.0399 -1.9698 -1.1672 0.1543 -1.7314 -1.2651 0.2376 -1.4698 -1.3209 0.2792 -1.1997 -1.3370 0.2697 -0.9381 -1.3208 0.2018 -0.7019 -1.2857 0.0744 -0.5024 -1.2482 -0.1049 -0.3401 -1.2213 -0.3205 -0.2043 -1.2076 -0.5550 -0.0780 -1.1998 -0.7951 0.0566 -1.1862 -1.0303 0.2131 -1.1540 -1.2494 0.3975 -1.0926 -1.4381 0.6059 -0.9962 -1.5815 0.8265 -0.8656 -1.6684 1.0445 -0.7071 -1.6936 1.2463 -0.5305 -1.6566 1.4210 -0.3474 -1.5603 1.5613 -0.1709 -1.4102 1.6643 -0.0151 -1.2142 1.7321 0.1063 -0.9817 1.7722 0.1810 -0.7245 1.7971 0.2007 -0.4554 1.8219 0.1647 -0.1880 1.8573 0.0819 0.0677 1.9035 -0.0344 0.3084 1.9498 -0.1734 0.5368 1.9794 -0.3271 0.7583 1.9744 -0.4883 0.9763 1.9198 -0.6478 1.1884 1.8077 -0.7949 1.3862 1.6399 -0.9192 1.5585 1.4259 -1.0131 1.6953 1.1790 -1.0726 1.7892 0.9132 -1.0961 1.8355 0.6427 -1.0840 1.8314 0.3815 -1.0381 1.7764 0.1434 -0.9616 1.6724 -0.0589 -0.8582 1.5250 -0.2149 -0.7323 1.3429 -0.3167 -0.5882 1.1374 -0.3592 -0.4299 0.9219 -0.3406 -0.2604 0.7115 -0.2620 -0.0812 0.5244 -0.1302 0.1056 0.3795 0.0416 0.2944 0.2892 0.2380 0.4772 0.2513 0.4479 0.6489 0.2541 0.6664 0.8071 0.2834 0.8935 0.9494 0.3258 1.1321 1.0709 0.3698))
    ("8_13" 8 0.1985 (0.9367 0.7158 -0.9788 0.7575 0.6990 -0.8149 0.6016 0.6523 -0.6336 0.4665 0.5904 -0.4404 0.3471 0.5301 -0.2366 0.2403 0.4890 -0.0215 0.1498 0.4824 0.2044 0.0862 0.5182 0.4365 0.0621 0.5925 0.6669 0.0857 0.6945 0.8865 0.1599 0.8111 1.0867 0.2829 0.9302 1.2596 0.4491 1.0415 1.3981 0.6502 1.1364 1.4969 0.8760 1.2081 1.5521 1.1152 1.2514 1.5622 1.3558 1.2628 1.5276 1.5856 1.2410 1.4508 1.7931 1.1871 1.3357 1.9675 1.1045 1.1875 2.0993 0.9985 1.0127 2.1803 0.8751 0.8194 2.2043 0.7413 0.6177 2.1700 0.6047 0.4193 2.0828 0.4720 0.2349 1.9556 0.3463 0.0695 1.8047 0.2257 -0.0791 1.6464 0.1040 -0.2191 1.4963 -0.0262 -0.3603 1.3660 -0.1689 -0.5088 1.2588 -0.3229 -0.6643 1.1657 -0.4846 -0.8213 1.0703 -0.6505 -0.9723 0.9552 -0.8159 -1.1092 0.8083 -0.9735 -1.2226 0.6262 -1.1133 -1.3031 0.4141 -1.2252 -1.3441 0.1834 -1.3024 -1.3424 -0.0524 -1.3417 -1.2976 -0.2797 -1.3428 -1.2109 -0.4847 -1.3070 -1.0850 -0.6545 -1.2370 -0.9256 -0.7785 -1.1372 -0.7417 -0.8523 -1.0141 -0.5452 -0.8808 -0.8744 -0.3477 -0.8776 -0.7240 -0.1560 -0.8611 -0.5663 0.0292 -0.8516 -0.4043 0.2111 -0.8689 -0.2430 0.3928 -0.9293 -0.0905 0.5726 -1.0413 0.0449 0.7408 -1.2027 0.1578 0.8834 -1.4033 0.2469 0.9882 -1.6299 0.3131 1.0469 -1.8688 0.3582 1.0554 -2.1069 0.3842 1.0123 -2.3314 0.3929 0.9191 -2.5308 0.3861 0.7797 -2.6946 0.3657 0.6010 -2.8144 0.3333 0.3918 -2.8841 0.2912 0.1625 -2.9001 0.2417 -0.0752 -2.8614 0.1872 -0.3092 -2.7700 0.1308 -0.5275 -2.6304 0.0760 -0.7190 -2.4495 0.0265 -0.8740 -2.2365 -0.0130 -0.9847 -2.0023 -0.0370 -1.0462 -1.7593 -0.0390 -1.0566 -1.5207 -0.0114 -1.0182 -1.3000 0.0534 -0.9390 -1.1087 0.1597 -0.8328 -0.9518 0.3054 -0.7171 -0.8252 0.4812 -0.6057 -0.7175 0.6747 -0.5037 -0.6134 0.8737 -0.4089 -0.4976 1.0668 -0.3156 -0.3575 1.2409 -0.2187 -0.1865 1.3806 -0.1164 0.0130 1.4711 -0.0108 0.2301 1.5022 0.0942 0.4492 1.4712 0.1950 0.6543 1.3826 0.2912 0.8324 1.2462 0.3855 0.9755 1.0759 0.4845 1.0818 0.8874 0.5963 1.1559 0.6953 0.7265 1.2056 0.5082 0.8745 1.2367 0.3259 1.0333 1.2509 0.1413 1.1919 1.2468 -0.0545 1.3368 1.2218 -0.2667 1.4536 1.1747 -0.4934 1.5286 1.1071 -0.7259 1.5523 1.0236 -0.9522 1.5214 0.9295 -1.1605 1.4380 0.8297 -1.3398 1.3072 0.7276 -1.4801 1.1367 0.6255 -1.5726 0.9363 0.5256 -1.6103 0.7177 0.4316 -1.5899 0.4943 0.3480 -1.5133 0.2791 0.2787 -1.3886 0.0819 0.2247 -1.2288 -0.0938 0.1830 -1.0481 -0.2520 0.1486 -0.8595 -0.4026 0.1168 -0.6733 -0.5568 0.0854 -0.4956 -0.7207 0.0528 -0.3259 -0.8928 0.0136 -0.1589 -1.0660 -0.0415 0.0116 -1.2312 -0.1229 0.1884 -1.3776 -0.2379 0.3692 -1.4930 -0.3871 0.5465 -1.5670 -0.5648 0.7107 -1.5930 -0.7609 0.8526 -1.5694 -0.9643 0.9654 -1.4981 -1.1639 1.0440 -1.3832 -1.3493 1.0843 -1.2310 -1.5116 1.0830 -1.0497 -1.6436 1.0374 -0.8505 -1.7418 0.9462 -0.6475 -1.8073 0.8113 -0.4559 -1.8465 0.6395 -0.2880 -1.8692 0.4417 -0.1476 -1.8841 0.2295 -0.0286 -1.8944 0.0128 0.0828 -1.8948 -0.2003 0.2011 -1.8735 -0.4027 0.3349 -1.8172 -0.5871 0.4836 -1.7165 -0.7458 0.6381 -1.5699 -0.8718 0.7856 -1.3825 -0.9598 0.9134 -1.1646 -1.0057 1.0110 -0.9288 -1.0083 1.0709 -0.6892 -0.9709 1.0897 -0.4564 -0.9023 1.0696 -0.2349 -0.8156 1.0168 -0.0217 -0.7261 0.9397 0.1905 -0.6507 0.8467 0.4082 -0.6063 0.7468 0.6312 -0.6049 0.6492 0.8540 -0.6458 0.5595 1.0718 -0.7150 0.4749 1.2844 -0.7940 0.3853 1.4921 -0.8646 0.2791 1.6918 -0.9102 0.1475 1.8755 -0.9178 -0.0119 2.0320 -0.8804 -0.1942 2.1517 -0.7983 -0.3894 2.2284 -0.6769 -0.5858 2.2590 -0.5243 -0.7727 2.2423 -0.3494 -0.9411 2.1793 -0.1622 -1.0831 2.0731 0.0274 -1.1925 1.9288 0.2099 -1.2639 1.7536 0.3761 -1.2932 1.5561 0.5173 -1.2782 1.3463 0.6251 -1.2183 1.1360 0.6923 -1.1164))
    ("8_14" 8 0.2111 (2.5982 -0.0795 0.6367 2.4799 -0.3006 0.5603 2.3106 -0.4848 0.4824 2.1020 -0.6243 0.4061 1.8688 -0.7184 0.3316 1.6241 -0.7745 0.2548 1.3780 -0.8033 0.1680 1.1388 -0.8158 0.0604 0.9165 -0.8206 -0.0790 0.7250 -0.8239 -0.2580 0.5806 -0.8275 -0.4766 0.4955 -0.8264 -0.7244 0.4710 -0.8103 -0.9849 0.5014 -0.7692 -1.2420 0.5788 -0.6968 -1.4817 0.6947 -0.5903 -1.6913 0.8396 -0.4509 -1.8595 1.0040 -0.2840 -1.9771 1.1787 -0.0984 -2.0382 1.3552 0.0953 -2.0399 1.5255 0.2862 -1.9825 1.6816 0.4635 -1.8689 1.8161 0.6173 -1.7046 1.9218 0.7381 -1.4975 1.9924 0.8175 -1.2580 2.0236 0.8499 -0.9998 2.0150 0.8345 -0.7383 1.9719 0.7783 -0.4857 1.9028 0.6942 -0.2468 1.8173 0.5981 -0.0177 1.7225 0.5069 0.2096 1.6218 0.4374 0.4419 1.5128 0.4040 0.6782 1.3868 0.4133 0.9081 1.2341 0.4607 1.1160 1.0484 0.5325 1.2866 0.8295 0.6115 1.4070 0.5846 0.6819 1.4679 0.3276 0.7326 1.4652 0.0742 0.7598 1.4036 -0.1651 0.7659 1.2963 -0.3898 0.7567 1.1607 -0.6077 0.7389 1.0150 -0.8302 0.7185 0.8770 -1.0653 0.7000 0.7615 -1.3126 0.6840 0.6747 -1.5665 0.6658 0.6099 -1.8207 0.6367 0.5509 -2.0684 0.5874 0.4790 -2.2987 0.5111 0.3795 -2.4972 0.4057 0.2445 -2.6492 0.2749 0.0758 -2.7447 0.1267 -0.1180 -2.7794 -0.0303 -0.3250 -2.7529 -0.1881 -0.5326 -2.6677 -0.3396 -0.7288 -2.5286 -0.4780 -0.9027 -2.3429 -0.5964 -1.0448 -2.1202 -0.6878 -1.1485 -1.8719 -0.7459 -1.2092 -1.6110 -0.7659 -1.2251 -1.3513 -0.7446 -1.1969 -1.1066 -0.6806 -1.1281 -0.8901 -0.5740 -1.0259 -0.7131 -0.4263 -0.9011 -0.5843 -0.2407 -0.7683 -0.5069 -0.0233 -0.6440 -0.4770 0.2160 -0.5411 -0.4844 0.4660 -0.4613 -0.5184 0.7178 -0.3947 -0.5722 0.9651 -0.3248 -0.6425 1.2012 -0.2342 -0.7276 1.4156 -0.1093 -0.8246 1.5943 0.0562 -0.9287 1.7238 0.2588 -1.0343 1.7952 0.4877 -1.1359 1.8053 0.7291 -1.2289 1.7552 0.9690 -1.3096 1.6486 1.1945 -1.3750 1.4914 1.3939 -1.4224 1.2915 1.5567 -1.4489 1.0588 1.6744 -1.4515 0.8051 1.7399 -1.4281 0.5442 1.7489 -1.3788 0.2916 1.6996 -1.3062 0.0627 1.5947 -1.2160 -0.1307 1.4424 -1.1150 -0.2858 1.2564 -1.0085 -0.4110 1.0517 -0.8993 -0.5234 0.8408 -0.7880 -0.6440 0.6357 -0.6744 -0.7906 0.4501 -0.5577 -0.9682 0.2962 -0.4345 -1.1669 0.1769 -0.2978 -1.3706 0.0832 -0.1393 -1.5630 0.0008 0.0464 -1.7280 -0.0836 0.2581 -1.8500 -0.1786 0.4875 -1.9167 -0.2866 0.7217 -1.9222 -0.4041 0.9479 -1.8675 -0.5247 1.1550 -1.7566 -0.6409 1.3333 -1.5951 -0.7450 1.4732 -1.3904 -0.8299 1.5658 -1.1526 -0.8898 1.6041 -0.8955 -0.9230 1.5846 -0.6343 -0.9336 1.5082 -0.3836 -0.9324 1.3797 -0.1551 -0.9351 1.2084 0.0423 -0.9571 1.0079 0.2033 -1.0083 0.7915 0.3280 -1.0888 0.5679 0.4217 -1.1896 0.3392 0.4916 -1.2981 0.1028 0.5434 -1.4002 -0.1443 0.5795 -1.4810 -0.4021 0.5994 -1.5252 -0.6642 0.6014 -1.5191 -0.9176 0.5826 -1.4550 -1.1462 0.5407 -1.3340 -1.3362 0.4737 -1.1665 -1.4809 0.3796 -0.9692 -1.5822 0.2561 -0.7611 -1.6497 0.1022 -0.5596 -1.6967 -0.0799 -0.3765 -1.7335 -0.2837 -0.2151 -1.7617 -0.5012 -0.0705 -1.7739 -0.7246 0.0670 -1.7587 -0.9460 0.2073 -1.7045 -1.1548 0.3566 -1.6047 -1.3381 0.5152 -1.4594 -1.4832 0.6781 -1.2753 -1.5807 0.8372 -1.0623 -1.6250 0.9833 -0.8314 -1.6143 1.1068 -0.5946 -1.5499 1.1989 -0.3647 -1.4363 1.2526 -0.1544 -1.2803 1.2640 0.0240 -1.0911 1.2317 0.1610 -0.8801 1.1580 0.2527 -0.6593 1.0504 0.3044 -0.4374 0.9200 0.3289 -0.2169 0.7795 0.3423 0.0060 0.6412 0.3608 0.2375 0.5186 0.3995 0.4800 0.4262 0.4720 0.7268 0.3759 0.5870 0.9622 0.3714 0.7455 1.1678 0.4069 0.9420 1.3290 0.4708 1.1672 1.4367 0.5506 1.4105 1.4862 0.6345 1.6605 1.4763 0.7128 1.9052 1.4081 0.7773 2.1328 1.2858 0.8218 2.3315 1.1162 0.8425 2.4910 0.9082 0.8388 2.6025 0.6724 0.8125 2.6598 0.4206 0.7672 2.6588 0.1655 0.7072))
    ("8_15" 8 0.1976 (1.1690 -0.4188 -1.0329 1.1548 -0.6626 -1.0568 1.1028 -0.9015 -1.0371 1.0130 -1.1206 -0.9730 0.8902 -1.3061 -0.8698 0.7422 -1.4479 -0.7350 0.5781 -1.5397 -0.5773 0.4070 -1.5774 -0.4055 0.2375 -1.5590 -0.2291 0.0777 -1.4847 -0.0584 -0.0652 -1.3590 0.0965 -0.1875 -1.1923 0.2289 -0.2893 -0.9979 0.3394 -0.3734 -0.7882 0.4364 -0.4420 -0.5730 0.5334 -0.4937 -0.3595 0.6436 -0.5217 -0.1532 0.7742 -0.5158 0.0423 0.9226 -0.4664 0.2255 1.0785 -0.3689 0.3943 1.2275 -0.2244 0.5458 1.3556 -0.0394 0.6758 1.4507 0.1761 0.7802 1.5042 0.4097 0.8548 1.5102 0.6475 0.8957 1.4666 0.8753 0.9002 1.3758 1.0807 0.8688 1.2452 1.2567 0.8073 1.0854 1.4047 0.7264 0.9067 1.5321 0.6391 0.7154 1.6494 0.5600 0.5143 1.7636 0.5039 0.3041 1.8730 0.4838 0.0852 1.9656 0.5063 -0.1411 2.0252 0.5675 -0.3712 2.0388 0.6555 -0.5998 1.9991 0.7556 -0.8203 1.9046 0.8531 -1.0246 1.7592 0.9361 -1.2039 1.5713 0.9957 -1.3499 1.3521 1.0271 -1.4556 1.1142 1.0285 -1.5155 0.8707 1.0009 -1.5254 0.6350 0.9474 -1.4832 0.4201 0.8740 -1.3905 0.2341 0.7895 -1.2542 0.0773 0.7045 -1.0853 -0.0592 0.6293 -0.8952 -0.1900 0.5730 -0.6949 -0.3305 0.5426 -0.4956 -0.4901 0.5401 -0.3089 -0.6691 0.5596 -0.1416 -0.8618 0.5887 0.0082 -1.0624 0.6159 0.1478 -1.2672 0.6327 0.2828 -1.4741 0.6316 0.4155 -1.6815 0.6037 0.5444 -1.8856 0.5397 0.6651 -2.0798 0.4327 0.7703 -2.2550 0.2815 0.8520 -2.4018 0.0918 0.9033 -2.5126 -0.1265 0.9202 -2.5820 -0.3611 0.9017 -2.6067 -0.5995 0.8494 -2.5848 -0.8297 0.7671 -2.5163 -1.0400 0.6609 -2.4036 -1.2197 0.5377 -2.2521 -1.3595 0.4046 -2.0703 -1.4515 0.2679 -1.8693 -1.4906 0.1327 -1.6621 -1.4738 0.0024 -1.4628 -1.4011 -0.1208 -1.2866 -1.2757 -0.2366 -1.1485 -1.1055 -0.3467 -1.0600 -0.9038 -0.4547 -1.0240 -0.6870 -0.5642 -1.0318 -0.4685 -0.6763 -1.0671 -0.2520 -0.7872 -1.1118 -0.0331 -0.8898 -1.1493 0.1944 -0.9748 -1.1653 0.4327 -1.0323 -1.1487 0.6767 -1.0523 -1.0937 0.9145 -1.0289 -1.0007 1.1313 -0.9617 -0.8749 1.3134 -0.8560 -0.7248 1.4511 -0.7194 -0.5597 1.5384 -0.5602 -0.3889 1.5716 -0.3872 -0.2207 1.5487 -0.2100 -0.0632 1.4700 -0.0392 0.0773 1.3405 0.1149 0.1972 1.1709 0.2457 0.2973 0.9745 0.3543 0.3803 0.7636 0.4495 0.4481 0.5476 0.5454 0.4988 0.3336 0.6552 0.5253 0.1271 0.7855 0.5169 -0.0688 0.9334 0.4644 -0.2522 1.0879 0.3634 -0.4211 1.2345 0.2158 -0.5723 1.3592 0.0282 -0.7015 1.4504 -0.1890 -0.8043 1.4997 -0.4235 -0.8763 1.5020 -0.6614 -0.9135 1.4555 -0.8886 -0.9131 1.3629 -1.0926 -0.8762 1.2317 -1.2670 -0.8091 1.0724 -1.4132 -0.7230 0.8946 -1.5390 -0.6315 0.7043 -1.6548 -0.5490 0.5038 -1.7680 -0.4905 0.2936 -1.8766 -0.4691 0.0744 -1.9685 -0.4913 -0.1521 -2.0276 -0.5532 -0.3822 -2.0409 -0.6425 -0.6103 -2.0010 -0.7443 -0.8300 -1.9063 -0.8441 -1.0331 -1.7607 -0.9295 -1.2111 -1.5725 -0.9920 -1.3555 -1.3530 -1.0265 -1.4596 -1.1148 -1.0311 -1.5178 -0.8708 -1.0066 -1.5261 -0.6348 -0.9558 -1.4825 -0.4196 -0.8844 -1.3888 -0.2334 -0.8012 -1.2522 -0.0762 -0.7163 -1.0835 0.0610 -0.6404 -0.8942 0.1929 -0.5828 -0.6949 0.3347 -0.5510 -0.4968 0.4955 -0.5469 -0.3112 0.6757 -0.5645 -0.1450 0.8693 -0.5914 0.0041 1.0705 -0.6159 0.1434 1.2753 -0.6297 0.2787 1.4818 -0.6256 0.4120 1.6880 -0.5952 0.5422 1.8904 -0.5291 0.6647 2.0825 -0.4205 0.7721 2.2555 -0.2683 0.8563 2.4002 -0.0776 0.9101 2.5091 0.1414 0.9293 2.5768 0.3767 0.9127 2.6000 0.6156 0.8619 2.5768 0.8460 0.7807 2.5074 1.0563 0.6752 2.3941 1.2359 0.5521 2.2423 1.3751 0.4188 2.0608 1.4665 0.2814 1.8605 1.5047 0.1448 1.6543 1.4870 0.0131 1.4562 1.4133 -0.1115 1.2813 1.2871 -0.2283 1.1444 1.1163 -0.3390 1.0569 0.9141 -0.4470 1.0218 0.6971 -0.5562 1.0304 0.4786 -0.6682 1.0665 0.2625 -0.7798 1.1122 0.0446 -0.8841 1.1511 -0.1816 -0.9719))
    ("8_16" 8 0.2331 (0.0146 2.2920 -0.0003 0.2005 2.4955 -0.0838 0.4255 2.6478 -0.1792 0.6771 2.7412 -0.2838 0.9413 2.7709 -0.3947 1.2034 2.7353 -0.5086 1.4488 2.6360 -0.6221 1.6636 2.4781 -0.7310 1.8364 2.2701 -0.8300 1.9583 2.0227 -0.9132 2.0230 1.7489 -0.9746 2.0269 1.4630 -1.0092 1.9705 1.1806 -1.0144 1.8596 0.9158 -0.9911 1.7052 0.6768 -0.9446 1.5205 0.4639 -0.8832 1.3169 0.2705 -0.8167 1.1028 0.0870 -0.7554 0.8847 -0.0965 -0.7100 0.6708 -0.2891 -0.6912 0.4721 -0.4978 -0.7042 0.2973 -0.7236 -0.7447 0.1453 -0.9626 -0.8000 0.0063 -1.2097 -0.8542 -0.1315 -1.4605 -0.8905 -0.2783 -1.7087 -0.8919 -0.4386 -1.9434 -0.8443 -0.6095 -2.1504 -0.7402 -0.7827 -2.3168 -0.5813 -0.9474 -2.4340 -0.3762 -1.0936 -2.4976 -0.1364 -1.2137 -2.5054 0.1253 -1.3019 -2.4559 0.3950 -1.3550 -2.3496 0.6573 -1.3717 -2.1896 0.8961 -1.3528 -1.9831 1.0959 -1.3008 -1.7420 1.2445 -1.2194 -1.4815 1.3364 -1.1144 -1.2159 1.3760 -0.9924 -0.9545 1.3772 -0.8595 -0.6989 1.3602 -0.7211 -0.4459 1.3469 -0.5827 -0.1929 1.3551 -0.4475 0.0596 1.3899 -0.3134 0.3100 1.4413 -0.1733 0.5576 1.4897 -0.0195 0.8004 1.5137 0.1516 1.0315 1.4939 0.3364 1.2384 1.4168 0.5243 1.4072 1.2787 0.7000 1.5277 1.0853 0.8482 1.5973 0.8484 0.9553 1.6216 0.5821 1.0127 1.6148 0.2998 1.0186 1.5969 0.0121 0.9793 1.5885 -0.2734 0.9075 1.6033 -0.5524 0.8149 1.6425 -0.8228 0.7051 1.6952 -1.0844 0.5748 1.7440 -1.3372 0.4190 1.7705 -1.5784 0.2359 1.7583 -1.8006 0.0300 1.6968 -1.9924 -0.1878 1.5831 -2.1425 -0.4039 1.4214 -2.2427 -0.6048 1.2203 -2.2888 -0.7790 0.9912 -2.2791 -0.9180 0.7475 -2.2139 -1.0163 0.5042 -2.0954 -1.0723 0.2773 -1.9271 -1.0883 0.0833 -1.7150 -1.0715 -0.0621 -1.4669 -1.0351 -0.1460 -1.1939 -0.9987 -0.1630 -0.9088 -0.9846 -0.1186 -0.6245 -1.0110 -0.0301 -0.3516 -1.0835 0.0796 -0.0950 -1.1931 0.1902 0.1479 -1.3227 0.2871 0.3868 -1.4517 0.3607 0.6341 -1.5592 0.4038 0.8981 -1.6255 0.4118 1.1784 -1.6364 0.3830 1.4646 -1.5871 0.3202 1.7413 -1.4806 0.2289 1.9928 -1.3239 0.1156 2.2062 -1.1259 -0.0137 2.3706 -0.8969 -0.1525 2.4766 -0.6494 -0.2939 2.5176 -0.3974 -0.4305 2.4906 -0.1552 -0.5547 2.3966 0.0631 -0.6597 2.2409 0.2466 -0.7412 2.0343 0.3916 -0.8000 1.7922 0.5039 -0.8428 1.5300 0.5973 -0.8809 1.2596 0.6885 -0.9265 0.9896 0.7906 -0.9887 0.7269 0.9067 -1.0677 0.4748 1.0302 -1.1544 0.2288 1.1495 -1.2345 -0.0215 1.2509 -1.2925 -0.2852 1.3199 -1.3147 -0.5641 1.3445 -1.2917 -0.8501 1.3195 -1.2202 -1.1278 1.2476 -1.1024 -1.3805 1.1365 -0.9432 -1.5932 0.9967 -0.7493 -1.7538 0.8393 -0.5293 -1.8524 0.6752 -0.2947 -1.8830 0.5133 -0.0592 -1.8471 0.3576 0.1653 -1.7551 0.2051 0.3723 -1.6243 0.0465 0.5602 -1.4734 -0.1307 0.7297 -1.3213 -0.3375 0.8773 -1.1851 -0.5788 0.9909 -1.0760 -0.8482 1.0533 -0.9956 -1.1299 1.0525 -0.9360 -1.4055 0.9858 -0.8853 -1.6582 0.8580 -0.8327 -1.8740 0.6778 -0.7705 -2.0412 0.4562 -0.6936 -2.1494 0.2062 -0.6003 -2.1909 -0.0574 -0.4922 -2.1617 -0.3187 -0.3749 -2.0631 -0.5622 -0.2572 -1.9031 -0.7753 -0.1479 -1.6963 -0.9517 -0.0523 -1.4595 -1.0945 0.0300 -1.2084 -1.2155 0.1047 -0.9553 -1.3316 0.1808 -0.7106 -1.4584 0.2664 -0.4808 -1.6020 0.3654 -0.2639 -1.7556 0.4778 -0.0494 -1.9033 0.6023 0.1747 -2.0263 0.7358 0.4154 -2.1065 0.8726 0.6709 -2.1288 1.0037 0.9314 -2.0860 1.1186 1.1828 -1.9787 1.2090 1.4104 -1.8133 1.2703 1.6007 -1.5994 1.3014 1.7431 -1.3490 1.3036 1.8299 -1.0755 1.2791 1.8561 -0.7930 1.2298 1.8188 -0.5168 1.1574 1.7187 -0.2633 1.0645 1.5619 -0.0475 0.9561 1.3614 0.1237 0.8398 1.1328 0.2551 0.7228 0.8895 0.3621 0.6104 0.6415 0.4662 0.5057 0.3984 0.5899 0.4119 0.1737 0.7524 0.3332 -0.0131 0.9625 0.2712 -0.1429 1.2146 0.2218 -0.2047 1.4922 0.1767 -0.1961 1.7758 0.1280 -0.1207 2.0477 0.0701))
    ("8_17" 8 0.2110 (0.6346 -0.8891 0.1314 0.6874 -0.9289 -0.1240 0.7842 -0.9958 -0.3599 0.9324 -1.0722 -0.5639 1.1285 -1.1366 -0.7278 1.3604 -1.1709 -0.8481 1.6125 -1.1637 -0.9248 1.8680 -1.1096 -0.9600 2.1112 -1.0079 -0.9572 2.3277 -0.8623 -0.9202 2.5053 -0.6793 -0.8535 2.6345 -0.4688 -0.7614 2.7088 -0.2427 -0.6480 2.7249 -0.0144 -0.5173 2.6815 0.2024 -0.3738 2.5802 0.3937 -0.2237 2.4259 0.5472 -0.0750 2.2285 0.6548 0.0625 2.0011 0.7176 0.1805 1.7561 0.7463 0.2744 1.5017 0.7593 0.3439 1.2425 0.7786 0.3907 0.9845 0.8270 0.4177 0.7378 0.9197 0.4273 0.5121 1.0563 0.4227 0.3067 1.2214 0.4063 0.1097 1.3953 0.3789 -0.0937 1.5592 0.3403 -0.3143 1.6949 0.2897 -0.5547 1.7839 0.2282 -0.8076 1.8119 0.1596 -1.0589 1.7726 0.0909 -1.2932 1.6684 0.0303 -1.4967 1.5072 -0.0142 -1.6584 1.3003 -0.0367 -1.7709 1.0620 -0.0355 -1.8338 0.8066 -0.0148 -1.8542 0.5452 0.0158 -1.8441 0.2828 0.0436 -1.8180 0.0203 0.0542 -1.7880 -0.2411 0.0332 -1.7595 -0.4953 -0.0313 -1.7271 -0.7313 -0.1446 -1.6783 -0.9378 -0.3011 -1.5997 -1.1073 -0.4872 -1.4821 -1.2346 -0.6858 -1.3235 -1.3161 -0.8799 -1.1295 -1.3489 -1.0552 -0.9109 -1.3318 -1.2015 -0.6809 -1.2653 -1.3116 -0.4531 -1.1519 -1.3801 -0.2410 -0.9972 -1.4029 -0.0564 -0.8105 -1.3791 0.0940 -0.6042 -1.3132 0.2120 -0.3889 -1.2161 0.3063 -0.1699 -1.1026 0.3892 0.0539 -0.9894 0.4726 0.2847 -0.8916 0.5638 0.5209 -0.8166 0.6648 0.7578 -0.7579 0.7733 0.9910 -0.6977 0.8842 1.2159 -0.6151 0.9905 1.4246 -0.4937 1.0837 1.6052 -0.3259 1.1561 1.7450 -0.1146 1.2016 1.8346 0.1290 1.2167 1.8695 0.3898 1.1996 1.8501 0.6521 1.1513 1.7797 0.9015 1.0745 1.6631 1.1250 0.9731 1.5056 1.3105 0.8528 1.3144 1.4461 0.7202 1.0998 1.5224 0.5827 0.8754 1.5361 0.4449 0.6545 1.4933 0.3065 0.4462 1.4087 0.1614 0.2535 1.3012 -0.0003 0.0761 1.1913 -0.1881 -0.0853 1.1002 -0.4057 -0.2241 1.0463 -0.6464 -0.3313 1.0371 -0.8986 -0.4039 1.0641 -1.1553 -0.4465 1.1092 -1.4151 -0.4665 1.1520 -1.6783 -0.4700 1.1723 -1.9412 -0.4614 1.1521 -2.1937 -0.4441 1.0785 -2.4213 -0.4210 0.9478 -2.6097 -0.3945 0.7653 -2.7482 -0.3666 0.5429 -2.8304 -0.3377 0.2941 -2.8531 -0.3076 0.0332 -2.8155 -0.2754 -0.2257 -2.7195 -0.2403 -0.4686 -2.5700 -0.2027 -0.6824 -2.3748 -0.1651 -0.8555 -2.1441 -0.1323 -0.9788 -1.8903 -0.1106 -1.0463 -1.6269 -0.1072 -1.0550 -1.3691 -0.1301 -1.0056 -1.1326 -0.1866 -0.9041 -0.9317 -0.2828 -0.7634 -0.7744 -0.4207 -0.6030 -0.6589 -0.5962 -0.4435 -0.5722 -0.7994 -0.2990 -0.4949 -1.0192 -0.1746 -0.4056 -1.2444 -0.0695 -0.2860 -1.4621 0.0196 -0.1246 -1.6564 0.0952 0.0797 -1.8103 0.1587 0.3177 -1.9108 0.2106 0.5749 -1.9507 0.2519 0.8356 -1.9279 0.2831 1.0844 -1.8436 0.3041 1.3067 -1.7024 0.3129 1.4904 -1.5136 0.3058 1.6272 -1.2901 0.2772 1.7139 -1.0476 0.2209 1.7520 -0.8030 0.1302 1.7493 -0.5742 -0.0006 1.7196 -0.3762 -0.1723 1.6782 -0.2166 -0.3782 1.6340 -0.0920 -0.6067 1.5846 0.0078 -0.8462 1.5197 0.0952 -1.0868 1.4273 0.1814 -1.3186 1.2976 0.2740 -1.5288 1.1265 0.3748 -1.7021 0.9179 0.4802 -1.8236 0.6831 0.5835 -1.8836 0.4372 0.6781 -1.8787 0.1958 0.7592 -1.8106 -0.0267 0.8232 -1.6848 -0.2186 0.8668 -1.5093 -0.3718 0.8879 -1.2958 -0.4852 0.8864 -1.0576 -0.5653 0.8659 -0.8068 -0.6243 0.8326 -0.5515 -0.6754 0.7955 -0.2950 -0.7280 0.7652 -0.0379 -0.7856 0.7496 0.2194 -0.8457 0.7474 0.4766 -0.9010 0.7472 0.7349 -0.9414 0.7321 0.9954 -0.9572 0.6860 1.2547 -0.9410 0.5978 1.5026 -0.8896 0.4647 1.7241 -0.8040 0.2936 1.9053 -0.6870 0.0972 2.0365 -0.5428 -0.1099 2.1128 -0.3772 -0.3140 2.1321 -0.1981 -0.5036 2.0940 -0.0155 -0.6685 1.9994 0.1588 -0.7994 1.8514 0.3121 -0.8892 1.6568 0.4332 -0.9351 1.4273 0.5170 -0.9426 1.1773 0.5667 -0.9248 0.9187 0.5926 -0.8986 0.6571 0.6093 -0.8817 0.3940))
    ("8_18" 8 0.2550 (1.2698 1.3797 1.7692 1.1842 1.6860 1.7374 1.0549 1.9645 1.6484 0.8896 2.1992 1.5077 0.6995 2.3767 1.3220 0.4985 2.4866 1.0991 0.3019 2.5221 0.8496 0.1239 2.4813 0.5873 -0.0255 2.3688 0.3280 -0.1438 2.1970 0.0855 -0.2375 1.9840 -0.1345 -0.3200 1.7488 -0.3358 -0.4089 1.5096 -0.5296 -0.5202 1.2841 -0.7279 -0.6629 1.0861 -0.9351 -0.8359 0.9167 -1.1447 -1.0332 0.7616 -1.3438 -1.2464 0.5989 -1.5189 -1.4643 0.4095 -1.6569 -1.6726 0.1835 -1.7453 -1.8550 -0.0773 -1.7753 -1.9974 -0.3618 -1.7443 -2.0905 -0.6543 -1.6549 -2.1292 -0.9379 -1.5125 -2.1118 -1.1952 -1.3237 -2.0409 -1.4093 -1.0973 -1.9225 -1.5650 -0.8445 -1.7656 -1.6522 -0.5801 -1.5805 -1.6689 -0.3199 -1.3773 -1.6241 -0.0768 -1.1635 -1.5364 0.1449 -0.9424 -1.4292 0.3505 -0.7145 -1.3277 0.5516 -0.4816 -1.2550 0.7590 -0.2472 -1.2243 0.9750 -0.0108 -1.2327 1.1909 0.2354 -1.2640 1.3934 0.5011 -1.2972 1.5690 0.7908 -1.3121 1.7040 1.0994 -1.2931 1.7856 1.4125 -1.2317 1.8061 1.7118 -1.1276 1.7641 1.9800 -0.9859 1.6632 2.2020 -0.8149 1.5095 2.3648 -0.6254 1.3101 2.4583 -0.4304 1.0748 2.4765 -0.2442 0.8157 2.4187 -0.0793 0.5480 2.2910 0.0561 0.2881 2.1074 0.1614 0.0481 1.8866 0.2444 -0.1686 1.6476 0.3194 -0.3684 1.4084 0.4042 -0.5639 1.1868 0.5147 -0.7669 0.9960 0.6586 -0.9799 0.8351 0.8348 -1.1935 0.6877 1.0369 -1.3935 0.5314 1.2568 -1.5661 0.3475 1.4830 -1.6981 0.1268 1.7003 -1.7775 -0.1284 1.8918 -1.7967 -0.4070 2.0429 -1.7544 -0.6935 2.1436 -1.6546 -0.9714 2.1888 -1.5033 -1.2237 2.1771 -1.3073 -1.4336 2.1110 -1.0756 -1.5862 1.9962 -0.8193 -1.6710 1.8411 -0.5530 -1.6850 1.6556 -0.2931 -1.6360 1.4499 -0.0530 -1.5418 1.2323 0.1622 -1.4254 1.0067 0.3577 -1.3120 0.7733 0.5455 -1.2258 0.5329 0.7388 -1.1843 0.2893 0.9423 -1.1889 0.0446 1.1489 -1.2255 -0.2061 1.3449 -1.2723 -0.4725 1.5164 -1.3073 -0.7609 1.6505 -1.3115 -1.0692 1.7355 -1.2728 -1.3854 1.7628 -1.1871 -1.6916 1.7302 -1.0576 -1.9698 1.6405 -0.8920 -2.2040 1.4993 -0.7016 -2.3809 1.3133 -0.5001 -2.4900 1.0904 -0.3031 -2.5247 0.8412 -0.1247 -2.4829 0.5793 0.0252 -2.3695 0.3207 0.1439 -2.1969 0.0789 0.2380 -1.9832 -0.1402 0.3208 -1.7475 -0.3407 0.4101 -1.5078 -0.5337 0.5219 -1.2818 -0.7312 0.6650 -1.0832 -0.9376 0.8384 -0.9132 -1.1463 1.0360 -0.7574 -1.3446 1.2494 -0.5940 -1.5188 1.4674 -0.4041 -1.6560 1.6756 -0.1776 -1.7434 1.8578 0.0835 -1.7723 2.0002 0.3679 -1.7400 2.0932 0.6600 -1.6494 2.1317 0.9430 -1.5059 2.1141 1.1996 -1.3161 2.0429 1.4128 -1.0889 1.9242 1.5676 -0.8357 1.7669 1.6538 -0.5712 1.5814 1.6696 -0.3112 1.3778 1.6239 -0.0686 1.1635 1.5355 0.1523 0.9419 1.4277 0.3570 0.7135 1.3258 0.5573 0.4802 1.2525 0.7640 0.2453 1.2212 0.9794 0.0085 1.2289 1.1949 -0.2380 1.2596 1.3971 -0.5041 1.2923 1.5723 -0.7941 1.3069 1.7067 -1.1028 1.2877 1.7877 -1.4160 1.2264 1.8073 -1.7152 1.1225 1.7644 -1.9832 0.9812 1.6626 -2.2050 0.8106 1.5079 -2.3674 0.6217 1.3077 -2.4605 0.4274 1.0716 -2.4782 0.2419 0.8119 -2.4198 0.0778 0.5439 -2.2916 -0.0570 0.2839 -2.1075 -0.1616 0.0440 -1.8863 -0.2440 -0.1725 -1.6470 -0.3184 -0.3721 -1.4074 -0.4025 -0.5674 -1.1854 -0.5122 -0.7705 -0.9943 -0.6555 -0.9836 -0.8330 -0.8310 -1.1975 -0.6853 -1.0326 -1.3978 -0.5288 -1.2520 -1.5708 -0.3447 -1.4778 -1.7032 -0.1239 -1.6949 -1.7830 0.1314 -1.8864 -1.8023 0.4098 -2.0376 -1.7601 0.6961 -2.1387 -1.6600 0.9737 -2.1844 -1.5083 1.2257 -2.1734 -1.3119 1.4352 -2.1081 -1.0795 1.5875 -1.9942 -0.8226 1.6719 -1.8399 -0.5558 1.6855 -1.6551 -0.2952 1.6362 -1.4501 -0.0546 1.5416 -1.2331 0.1610 1.4249 -1.0081 0.3569 1.3110 -0.7752 0.5452 1.2245 -0.5354 0.7389 1.1826 -0.2923 0.9430 1.1868 -0.0483 1.1504 1.2230 0.2018 1.3472 1.2697 0.4676 1.5196 1.3045 0.7556 1.6548 1.3086 1.0636 1.7408))
    ("8_19" 8 0.2338 (2.8819 0.0000 0.0000 2.8644 0.2567 0.1008 2.8121 0.5090 0.2004 2.7258 0.7526 0.2979 2.6064 0.9832 0.3921 2.4556 1.1966 0.4818 2.2754 1.3885 0.5656 2.0685 1.5548 0.6420 1.8381 1.6915 0.7095 1.5884 1.7951 0.7661 1.3241 1.8624 0.8096 1.0508 1.8908 0.8377 0.7751 1.8790 0.8476 0.5042 1.8271 0.8361 0.2456 1.7372 0.8001 0.0066 1.6145 0.7364 -0.2071 1.4668 0.6425 -0.3931 1.3053 0.5178 -0.5544 1.1415 0.3644 -0.6991 0.9850 0.1885 -0.8391 0.8391 0.0000 -0.9850 0.6991 -0.1885 -1.1415 0.5544 -0.3644 -1.3053 0.3931 -0.5178 -1.4668 0.2071 -0.6425 -1.6145 -0.0066 -0.7364 -1.7372 -0.2456 -0.8001 -1.8271 -0.5042 -0.8361 -1.8790 -0.7751 -0.8476 -1.8908 -1.0508 -0.8377 -1.8624 -1.3241 -0.8096 -1.7951 -1.5884 -0.7661 -1.6915 -1.8381 -0.7095 -1.5548 -2.0685 -0.6420 -1.3885 -2.2754 -0.5656 -1.1966 -2.4556 -0.4818 -0.9832 -2.6064 -0.3921 -0.7526 -2.7258 -0.2979 -0.5090 -2.8121 -0.2004 -0.2567 -2.8644 -0.1008 0.0000 -2.8819 0.0000 0.2567 -2.8644 0.1008 0.5090 -2.8121 0.2004 0.7526 -2.7258 0.2979 0.9832 -2.6064 0.3921 1.1966 -2.4556 0.4818 1.3885 -2.2754 0.5656 1.5548 -2.0685 0.6420 1.6915 -1.8381 0.7095 1.7951 -1.5884 0.7661 1.8624 -1.3241 0.8096 1.8908 -1.0508 0.8377 1.8790 -0.7751 0.8476 1.8271 -0.5042 0.8361 1.7372 -0.2456 0.8001 1.6145 -0.0066 0.7364 1.4668 0.2071 0.6425 1.3053 0.3931 0.5178 1.1415 0.5544 0.3644 0.9850 0.6991 0.1885 0.8391 0.8391 0.0000 0.6991 0.9850 -0.1885 0.5544 1.1415 -0.3644 0.3931 1.3053 -0.5178 0.2071 1.4668 -0.6425 -0.0066 1.6145 -0.7364 -0.2456 1.7372 -0.8001 -0.5042 1.8271 -0.8361 -0.7751 1.8790 -0.8476 -1.0508 1.8908 -0.8377 -1.3241 1.8624 -0.8096 -1.5884 1.7951 -0.7661 -1.8381 1.6915 -0.7095 -2.0685 1.5548 -0.6420 -2.2754 1.3885 -0.5656 -2.4556 1.1966 -0.4818 -2.6064 0.9832 -0.3921 -2.7258 0.7526 -0.2979 -2.8121 0.5090 -0.2004 -2.8644 0.2567 -0.1008 -2.8819 0.0000 0.0000 -2.8644 -0.2567 0.1008 -2.8121 -0.5090 0.2004 -2.7258 -0.7526 0.2979 -2.6064 -0.9832 0.3921 -2.4556 -1.1966 0.4818 -2.2754 -1.3885 0.5656 -2.0685 -1.5548 0.6420 -1.8381 -1.6915 0.7095 -1.5884 -1.7951 0.7661 -1.3241 -1.8624 0.8096 -1.0508 -1.8908 0.8377 -0.7751 -1.8790 0.8476 -0.5042 -1.8271 0.8361 -0.2456 -1.7372 0.8001 -0.0066 -1.6145 0.7364 0.2071 -1.4668 0.6425 0.3931 -1.3053 0.5178 0.5544 -1.1415 0.3644 0.6991 -0.9850 0.1885 0.8391 -0.8391 0.0000 0.9850 -0.6991 -0.1885 1.1415 -0.5544 -0.3644 1.3053 -0.3931 -0.5178 1.4668 -0.2071 -0.6425 1.6145 0.0066 -0.7364 1.7372 0.2456 -0.8001 1.8271 0.5042 -0.8361 1.8790 0.7751 -0.8476 1.8908 1.0508 -0.8377 1.8624 1.3241 -0.8096 1.7951 1.5884 -0.7661 1.6915 1.8381 -0.7095 1.5548 2.0685 -0.6420 1.3885 2.2754 -0.5656 1.1966 2.4556 -0.4818 0.9832 2.6064 -0.3921 0.7526 2.7258 -0.2979 0.5090 2.8121 -0.2004 0.2567 2.8644 -0.1008 0.0000 2.8819 0.0000 -0.2567 2.8644 0.1008 -0.5090 2.8121 0.2004 -0.7526 2.7258 0.2979 -0.9832 2.6064 0.3921 -1.1966 2.4556 0.4818 -1.3885 2.2754 0.5656 -1.5548 2.0685 0.6420 -1.6915 1.8381 0.7095 -1.7951 1.5884 0.7661 -1.8624 1.3241 0.8096 -1.8908 1.0508 0.8377 -1.8790 0.7751 0.8476 -1.8271 0.5042 0.8361 -1.7372 0.2456 0.8001 -1.6145 0.0066 0.7364 -1.4668 -0.2071 0.6425 -1.3053 -0.3931 0.5178 -1.1415 -0.5544 0.3644 -0.9850 -0.6991 0.1885 -0.8391 -0.8391 0.0000 -0.6991 -0.9850 -0.1885 -0.5544 -1.1415 -0.3644 -0.3931 -1.3053 -0.5178 -0.2071 -1.4668 -0.6425 0.0066 -1.6145 -0.7364 0.2456 -1.7372 -0.8001 0.5042 -1.8271 -0.8361 0.7751 -1.8790 -0.8476 1.0508 -1.8908 -0.8377 1.3241 -1.8624 -0.8096 1.5884 -1.7951 -0.7661 1.8381 -1.6915 -0.7095 2.0685 -1.5548 -0.6420 2.2754 -1.3885 -0.5656 2.4556 -1.1966 -0.4818 2.6064 -0.9832 -0.3921 2.7258 -0.7526 -0.2979 2.8121 -0.5090 -0.2004 2.8644 -0.2567 -0.1008))
    ("8_20" 8 0.2551 (-0.5719 1.6625 0.9666 -0.4875 1.8139 1.1790 -0.3589 1.9304 1.3912 -0.1926 2.0078 1.5949 0.0038 2.0431 1.7829 0.2216 2.0342 1.9491 0.4518 1.9802 2.0878 0.6847 1.8820 2.1940 0.9103 1.7428 2.2635 1.1196 1.5683 2.2940 1.3059 1.3672 2.2859 1.4665 1.1488 2.2440 1.6037 0.9211 2.1761 1.7233 0.6892 2.0906 1.8315 0.4560 1.9943 1.9328 0.2228 1.8906 2.0282 -0.0093 1.7790 2.1155 -0.2383 1.6553 2.1893 -0.4611 1.5131 2.2418 -0.6722 1.3459 2.2654 -0.8640 1.1513 2.2540 -1.0279 0.9319 2.2052 -1.1556 0.6943 2.1202 -1.2401 0.4478 2.0039 -1.2753 0.2021 1.8650 -1.2576 -0.0335 1.7152 -1.1869 -0.2519 1.5671 -1.0695 -0.4506 1.4311 -0.9172 -0.6340 1.3111 -0.7461 -0.8120 1.2044 -0.5732 -0.9966 1.1048 -0.4128 -1.1959 1.0062 -0.2729 -1.4105 0.9041 -0.1527 -1.6352 0.7939 -0.0450 -1.8624 0.6697 0.0591 -2.0841 0.5250 0.1671 -2.2907 0.3541 0.2829 -2.4714 0.1553 0.4060 -2.6145 -0.0683 0.5321 -2.7108 -0.3091 0.6555 -2.7543 -0.5577 0.7705 -2.7434 -0.8042 0.8719 -2.6794 -1.0392 0.9554 -2.5655 -1.2539 1.0170 -2.4065 -1.4404 1.0534 -2.2089 -1.5921 1.0615 -1.9807 -1.7039 1.0386 -1.7315 -1.7728 0.9822 -1.4722 -1.7987 0.8904 -1.2152 -1.7858 0.7618 -0.9735 -1.7427 0.5970 -0.7586 -1.6821 0.3996 -0.5783 -1.6189 0.1760 -0.4323 -1.5663 -0.0651 -0.3122 -1.5340 -0.3146 -0.2024 -1.5264 -0.5624 -0.0846 -1.5416 -0.7966 0.0574 -1.5727 -1.0044 0.2336 -1.6091 -1.1745 0.4455 -1.6389 -1.2993 0.6877 -1.6515 -1.3759 0.9506 -1.6391 -1.4046 1.2229 -1.5973 -1.3872 1.4933 -1.5248 -1.3268 1.7507 -1.4231 -1.2271 1.9850 -1.2956 -1.0926 2.1870 -1.1468 -0.9289 2.3489 -0.9826 -0.7422 2.4642 -0.8088 -0.5399 2.5279 -0.6319 -0.3307 2.5370 -0.4577 -0.1241 2.4913 -0.2908 0.0709 2.3948 -0.1336 0.2474 2.2555 0.0141 0.4031 2.0846 0.1547 0.5405 1.8930 0.2905 0.6661 1.6901 0.4223 0.7876 1.4820 0.5478 0.9099 1.2706 0.6612 1.0323 1.0526 0.7544 1.1479 0.8219 0.8190 1.2472 0.5744 0.8465 1.3219 0.3120 0.8317 1.3667 0.0420 0.7732 1.3791 -0.2255 0.6733 1.3579 -0.4799 0.5373 1.3027 -0.7115 0.3733 1.2136 -0.9123 0.1916 1.0916 -1.0775 0.0040 0.9394 -1.2074 -0.1795 0.7617 -1.3077 -0.3541 0.5658 -1.3883 -0.5232 0.3612 -1.4588 -0.6971 0.1591 -1.5241 -0.8875 -0.0299 -1.5823 -1.1015 -0.1960 -1.6255 -1.3389 -0.3320 -1.6430 -1.5923 -0.4351 -1.6248 -1.8502 -0.5058 -1.5644 -2.1000 -0.5471 -1.4592 -2.3299 -0.5622 -1.3106 -2.5298 -0.5539 -1.1232 -2.6912 -0.5250 -0.9036 -2.8073 -0.4785 -0.6596 -2.8732 -0.4179 -0.4005 -2.8858 -0.3471 -0.1360 -2.8446 -0.2705 0.1240 -2.7506 -0.1930 0.3696 -2.6075 -0.1199 0.5917 -2.4210 -0.0578 0.7827 -2.1986 -0.0138 0.9369 -1.9501 0.0039 1.0514 -1.6872 -0.0117 1.1273 -1.4214 -0.0643 1.1702 -1.1618 -0.1511 1.1889 -0.9110 -0.2625 1.1928 -0.6646 -0.3838 1.1889 -0.4147 -0.4968 1.1789 -0.1548 -0.5822 1.1580 0.1132 -0.6223 1.1171 0.3782 -0.6077 1.0489 0.6267 -0.5418 0.9538 0.8534 -0.4380 0.8393 1.0631 -0.3127 0.7141 1.2665 -0.1820 0.5840 1.4736 -0.0621 0.4495 1.6882 0.0306 0.3057 1.9053 0.0828 0.1465 2.1130 0.0879 -0.0323 2.2974 0.0463 -0.2308 2.4465 -0.0362 -0.4455 2.5519 -0.1521 -0.6705 2.6083 -0.2929 -0.8988 2.6133 -0.4507 -1.1229 2.5665 -0.6182 -1.3348 2.4698 -0.7881 -1.5270 2.3268 -0.9539 -1.6921 2.1433 -1.1091 -1.8238 1.9262 -1.2482 -1.9170 1.6839 -1.3659 -1.9681 1.4257 -1.4577 -1.9753 1.1611 -1.5194 -1.9388 0.8999 -1.5476 -1.8603 0.6521 -1.5399 -1.7432 0.4278 -1.4955 -1.5921 0.2367 -1.4154 -1.4127 0.0870 -1.3021 -1.2130 -0.0167 -1.1585 -1.0037 -0.0762 -0.9882 -0.7972 -0.1008 -0.7942 -0.6048 -0.1062 -0.5798 -0.4336 -0.1113 -0.3487 -0.2856 -0.1331 -0.1065 -0.1583 -0.1825 0.1392 -0.0466 -0.2600 0.3812 0.0573 -0.3560 0.6157 0.1629 -0.4550 0.8436 0.2798 -0.5399 1.0658 0.4166 -0.5949 1.2806 0.5780 -0.6077 1.4822 0.7633))
    ("8_21" 8 0.2293 (-0.5194 0.5885 0.9833 -0.4949 0.3519 1.0768 -0.4594 0.1056 1.1340 -0.4029 -0.1429 1.1510 -0.3197 -0.3829 1.1257 -0.2097 -0.6030 1.0581 -0.0782 -0.7927 0.9491 0.0646 -0.9443 0.8017 0.2068 -1.0557 0.6213 0.3398 -1.1312 0.4166 0.4629 -1.1812 0.1982 0.5838 -1.2180 -0.0240 0.7156 -1.2510 -0.2406 0.8715 -1.2831 -0.4405 1.0590 -1.3104 -0.6116 1.2771 -1.3242 -0.7435 1.5169 -1.3160 -0.8305 1.7661 -1.2795 -0.8717 2.0123 -1.2121 -0.8688 2.2440 -1.1142 -0.8254 2.4509 -0.9880 -0.7453 2.6244 -0.8380 -0.6333 2.7572 -0.6697 -0.4947 2.8438 -0.4899 -0.3355 2.8805 -0.3060 -0.1623 2.8662 -0.1258 0.0179 2.8013 0.0434 0.1977 2.6886 0.1948 0.3696 2.5326 0.3228 0.5260 2.3392 0.4228 0.6592 2.1159 0.4912 0.7622 1.8719 0.5253 0.8288 1.6180 0.5234 0.8544 1.3660 0.4869 0.8368 1.1265 0.4218 0.7767 0.9058 0.3392 0.6782 0.7033 0.2530 0.5484 0.5120 0.1772 0.3967 0.3222 0.1249 0.2338 0.1272 0.1083 0.0696 -0.0716 0.1362 -0.0882 -0.2679 0.2092 -0.2343 -0.4590 0.3182 -0.3642 -0.6497 0.4488 -0.4733 -0.8495 0.5846 -0.5568 -1.0658 0.7093 -0.6108 -1.3005 0.8072 -0.6338 -1.5489 0.8653 -0.6268 -1.8015 0.8763 -0.5924 -2.0470 0.8384 -0.5338 -2.2744 0.7540 -0.4541 -2.4739 0.6277 -0.3572 -2.6376 0.4654 -0.2477 -2.7592 0.2736 -0.1311 -2.8340 0.0598 -0.0133 -2.8591 -0.1675 0.1001 -2.8336 -0.3991 0.2043 -2.7583 -0.6257 0.2948 -2.6365 -0.8378 0.3678 -2.4731 -1.0269 0.4199 -2.2750 -1.1854 0.4481 -2.0506 -1.3071 0.4497 -1.8101 -1.3878 0.4218 -1.5648 -1.4254 0.3620 -1.3276 -1.4210 0.2681 -1.1109 -1.3802 0.1395 -0.9237 -1.3126 -0.0205 -0.7676 -1.2294 -0.2048 -0.6349 -1.1390 -0.4038 -0.5126 -1.0426 -0.6065 -0.3877 -0.9353 -0.8021 -0.2526 -0.8088 -0.9783 -0.1074 -0.6563 -1.1228 0.0402 -0.4753 -1.2256 0.1792 -0.2686 -1.2812 0.2992 -0.0434 -1.2881 0.3932 0.1904 -1.2476 0.4586 0.4221 -1.1627 0.4978 0.6413 -1.0377 0.5181 0.8396 -0.8781 0.5301 1.0126 -0.6905 0.5440 1.1606 -0.4825 0.5637 1.2893 -0.2625 0.5843 1.4075 -0.0367 0.5935 1.5232 0.1911 0.5771 1.6398 0.4179 0.5230 1.7547 0.6395 0.4243 1.8604 0.8499 0.2810 1.9475 1.0424 0.0988 2.0073 1.2109 -0.1133 2.0339 1.3503 -0.3451 2.0243 1.4568 -0.5859 1.9777 1.5274 -0.8253 1.8953 1.5603 -1.0527 1.7796 1.5544 -1.2582 1.6346 1.5105 -1.4322 1.4657 1.4310 -1.5671 1.2792 1.3207 -1.6585 1.0821 1.1866 -1.7071 0.8810 1.0368 -1.7193 0.6813 0.8778 -1.7059 0.4867 0.7125 -1.6805 0.2998 0.5399 -1.6578 0.1227 0.3569 -1.6505 -0.0432 0.1626 -1.6655 -0.2000 -0.0387 -1.7011 -0.3559 -0.2382 -1.7472 -0.5233 -0.4258 -1.7879 -0.7121 -0.5930 -1.8062 -0.9248 -0.7332 -1.7880 -1.1551 -0.8417 -1.7257 -1.3910 -0.9164 -1.6183 -1.6188 -0.9573 -1.4702 -1.8265 -0.9653 -1.2890 -2.0048 -0.9419 -1.0843 -2.1480 -0.8893 -0.8661 -2.2555 -0.8113 -0.6426 -2.3313 -0.7134 -0.4186 -2.3829 -0.6015 -0.1957 -2.4182 -0.4814 0.0266 -2.4419 -0.3573 0.2494 -2.4544 -0.2324 0.4734 -2.4513 -0.1093 0.6984 -2.4244 0.0090 0.9210 -2.3642 0.1189 1.1344 -2.2634 0.2165 1.3291 -2.1197 0.2975 1.4952 -1.9356 0.3581 1.6239 -1.7182 0.3938 1.7097 -1.4779 0.3998 1.7516 -1.2277 0.3717 1.7555 -0.9805 0.3079 1.7334 -0.7450 0.2114 1.7013 -0.5221 0.0904 1.6738 -0.3055 -0.0426 1.6608 -0.0859 -0.1728 1.6656 0.1423 -0.2878 1.6847 0.3792 -0.3820 1.7094 0.6223 -0.4574 1.7283 0.8694 -0.5199 1.7295 1.1191 -0.5750 1.7019 1.3682 -0.6247 1.6369 1.6114 -0.6677 1.5301 1.8411 -0.6998 1.3816 2.0481 -0.7163 1.1963 2.2237 -0.7132 0.9823 2.3607 -0.6887 0.7491 2.4536 -0.6428 0.5067 2.4992 -0.5768 0.2657 2.4958 -0.4928 0.0365 2.4438 -0.3931 -0.1704 2.3457 -0.2803 -0.3450 2.2067 -0.1565 -0.4790 2.0349 -0.0235 -0.5676 1.8411 0.1172 -0.6115 1.6368 0.2640 -0.6183 1.4309 0.4153 -0.6002 1.2270 0.5683 -0.5714 1.0225 0.7192 -0.5432 0.8115 0.8608))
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
