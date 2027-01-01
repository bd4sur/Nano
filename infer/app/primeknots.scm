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
;;     由于原始 Fourier 数据含 512 点折线拟合的微小高频曲率波纹，烘焙前先做弧长域
;;     四阶低通正则化（截止 28 阶，最大位移 < 1% 半径）以去除小曲率扭动；
;;     torus 纽结 5_1/7_1/8_19 的数据库构型是随机 SONO 得到的破缺对称局部极小，
;;     改用精确旋转对称的环面结参数（T(2,5)、T(2,7)、T(3,4)，按理想厚度归一化），
;;     使 5_1 五重、7_1 七重、8_19 四重旋转对称；3_1 保留原理想三叶结构型。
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
    ("3_1" 3 0.3156 (2.1555 1.4601 0.5532 2.2829 1.3622 0.4738 2.3971 1.2526 0.3897 2.4968 1.1323 0.3018 2.5810 1.0027 0.2111 2.6489 0.8650 0.1185 2.6997 0.7208 0.0250 2.7328 0.5717 -0.0687 2.7479 0.4193 -0.1619 2.7449 0.2653 -0.2537 2.7236 0.1115 -0.3431 2.6843 -0.0407 -0.4294 2.6275 -0.1895 -0.5115 2.5538 -0.3337 -0.5884 2.4639 -0.4716 -0.6592 2.3589 -0.6021 -0.7230 2.2398 -0.7239 -0.7788 2.1079 -0.8358 -0.8259 1.9647 -0.9368 -0.8635 1.8117 -1.0261 -0.8911 1.6506 -1.1028 -0.9079 1.4831 -1.1663 -0.9135 1.3110 -1.2162 -0.9076 1.1363 -1.2522 -0.8898 0.9610 -1.2742 -0.8598 0.7870 -1.2824 -0.8175 0.6164 -1.2770 -0.7627 0.4514 -1.2586 -0.6952 0.2942 -1.2279 -0.6148 0.1475 -1.1862 -0.5206 0.0147 -1.1364 -0.4111 -0.1012 -1.0841 -0.2848 -0.2007 -1.0380 -0.1431 -0.2919 -1.0054 0.0078 -0.3877 -0.9864 0.1581 -0.4985 -0.9734 0.2983 -0.6264 -0.9561 0.4226 -0.7669 -0.9272 0.5300 -0.9144 -0.8841 0.6223 -1.0646 -0.8260 0.7009 -1.2148 -0.7534 0.7665 -1.3625 -0.6669 0.8195 -1.5058 -0.5670 0.8601 -1.6426 -0.4548 0.8884 -1.7713 -0.3311 0.9046 -1.8902 -0.1970 0.9090 -1.9978 -0.0539 0.9020 -2.0929 0.0970 0.8840 -2.1743 0.2542 0.8555 -2.2409 0.4160 0.8170 -2.2921 0.5810 0.7692 -2.3271 0.7476 0.7129 -2.3455 0.9139 0.6488 -2.3471 1.0785 0.5778 -2.3316 1.2397 0.5008 -2.2993 1.3958 0.4189 -2.2504 1.5452 0.3328 -2.1854 1.6865 0.2437 -2.1050 1.8181 0.1524 -2.0100 1.9387 0.0598 -1.9016 2.0469 -0.0333 -1.7808 2.1414 -0.1261 -1.6492 2.2212 -0.2179 -1.5080 2.2855 -0.3077 -1.3589 2.3336 -0.3948 -1.2033 2.3650 -0.4780 -1.0428 2.3793 -0.5565 -0.8790 2.3765 -0.6293 -0.7135 2.3568 -0.6953 -0.5480 2.3203 -0.7537 -0.3841 2.2677 -0.8037 -0.2234 2.1995 -0.8444 -0.0676 2.1166 -0.8753 0.0820 2.0200 -0.8958 0.2238 1.9108 -0.9054 0.3565 1.7903 -0.9036 0.4788 1.6599 -0.8901 0.5896 1.5213 -0.8646 0.6879 1.3763 -0.8269 0.7731 1.2268 -0.7768 0.8444 1.0747 -0.7143 0.9012 0.9223 -0.6389 0.9432 0.7723 -0.5502 0.9707 0.6286 -0.4468 0.9862 0.4963 -0.3269 0.9958 0.3805 -0.1905 1.0096 0.2808 -0.0422 1.0364 0.1881 0.1089 1.0773 0.0894 0.2528 1.1260 -0.0247 0.3821 1.1735 -0.1560 0.4944 1.2134 -0.3017 0.5909 1.2423 -0.4582 0.6733 1.2588 -0.6227 0.7426 1.2622 -0.7927 0.7993 1.2519 -0.9661 0.8436 1.2276 -1.1407 0.8755 1.1893 -1.3147 0.8953 1.1370 -1.4860 0.9034 1.0711 -1.6526 0.9000 0.9919 -1.8128 0.8854 0.9003 -1.9647 0.8602 0.7969 -2.1068 0.8249 0.6826 -2.2375 0.7801 0.5587 -2.3554 0.7264 0.4262 -2.4591 0.6648 0.2863 -2.5477 0.5961 0.1405 -2.6201 0.5211 -0.0098 -2.6756 0.4408 -0.1632 -2.7135 0.3562 -0.3181 -2.7335 0.2682 -0.4729 -2.7354 0.1778 -0.6258 -2.7190 0.0858 -0.7754 -2.6847 -0.0069 -0.9198 -2.6328 -0.0995 -1.0575 -2.5638 -0.1913 -1.1868 -2.4786 -0.2814 -1.3066 -2.3780 -0.3690 -1.4154 -2.2631 -0.4532 -1.5122 -2.1351 -0.5330 -1.5960 -1.9952 -0.6074 -1.6662 -1.8450 -0.6755 -1.7220 -1.6859 -0.7364 -1.7631 -1.5196 -0.7892 -1.7891 -1.3477 -0.8330 -1.7999 -1.1721 -0.8672 -1.7955 -0.9945 -0.8912 -1.7763 -0.8168 -0.9044 -1.7426 -0.6408 -0.9064 -1.6950 -0.4682 -0.8967 -1.6343 -0.3010 -0.8752 -1.5614 -0.1407 -0.8415 -1.4775 0.0108 -0.7954 -1.3840 0.1521 -0.7368 -1.2826 0.2815 -0.6655 -1.1751 0.3974 -0.5810 -1.0646 0.4982 -0.4822 -0.9560 0.5826 -0.3674 -0.8563 0.6522 -0.2357 -0.7720 0.7137 -0.0901 -0.7022 0.7791 0.0615 -0.6381 0.8581 0.2092 -0.5678 0.9527 0.3441 -0.4831 1.0573 0.4624 -0.3822 1.1645 0.5645 -0.2658 1.2689 0.6522 -0.1357 1.3673 0.7265 0.0063 1.4578 0.7880 0.1585 1.5387 0.8370 0.3194 1.6086 0.8736 0.4874 1.6664 0.8979 0.6605 1.7111 0.9102 0.8371 1.7419 0.9109 1.0152 1.7583 0.9001 1.1932 1.7600 0.8785 1.3690 1.7466 0.8464 1.5410 1.7183 0.8044 1.7072 1.6750 0.7534 1.8662 1.6173 0.6939 2.0161 1.5454 0.6269))
    ("4_1" 4 0.3011 (-0.8419 0.0554 1.4271 -0.8208 0.2035 1.2663 -0.7674 0.3454 1.1074 -0.6822 0.4826 0.9585 -0.5713 0.6202 0.8281 -0.4441 0.7648 0.7225 -0.3076 0.9188 0.6456 -0.1649 1.0786 0.5967 -0.0157 1.2374 0.5676 0.1421 1.3881 0.5419 0.3090 1.5256 0.5028 0.4820 1.6462 0.4413 0.6573 1.7476 0.3562 0.8315 1.8284 0.2494 1.0016 1.8874 0.1236 1.1650 1.9238 -0.0187 1.3188 1.9369 -0.1750 1.4604 1.9264 -0.3427 1.5873 1.8926 -0.5187 1.6975 1.8360 -0.7002 1.7889 1.7576 -0.8839 1.8599 1.6588 -1.0668 1.9091 1.5414 -1.2459 1.9355 1.4076 -1.4182 1.9388 1.2598 -1.5806 1.9188 1.1004 -1.7305 1.8759 0.9322 -1.8651 1.8108 0.7582 -1.9823 1.7248 0.5811 -2.0798 1.6198 0.4036 -2.1556 1.4983 0.2282 -2.2079 1.3635 0.0568 -2.2346 1.2189 -0.1086 -2.2344 1.0672 -0.2651 -2.2070 0.9103 -0.4094 -2.1539 0.7493 -0.5376 -2.0770 0.5858 -0.6467 -1.9790 0.4215 -0.7339 -1.8621 0.2584 -0.7970 -1.7291 0.0986 -0.8340 -1.5829 -0.0560 -0.8430 -1.4271 -0.2042 -0.8216 -1.2665 -0.3461 -0.7679 -1.1077 -0.4834 -0.6825 -0.9590 -0.6208 -0.5713 -0.8286 -0.7652 -0.4437 -0.7231 -0.9190 -0.3069 -0.6464 -1.0787 -0.1641 -0.5976 -1.2375 -0.0150 -0.5686 -1.3885 0.1426 -0.5428 -1.5262 0.3092 -0.5034 -1.6471 0.4820 -0.4418 -1.7486 0.6572 -0.3565 -1.8294 0.8312 -0.2497 -1.8886 1.0013 -0.1238 -1.9251 1.1645 0.0187 -1.9384 1.3182 0.1751 -1.9281 1.4596 0.3429 -1.8944 1.5864 0.5191 -1.8380 1.6963 0.7008 -1.7599 1.7874 0.8848 -1.6613 1.8582 1.0679 -1.5440 1.9074 1.2470 -1.4101 1.9339 1.4192 -1.2621 1.9374 1.5815 -1.1025 1.9176 1.7311 -0.9340 1.8750 1.8655 -0.7597 1.8102 1.9824 -0.5823 1.7245 2.0796 -0.4046 1.6198 2.1552 -0.2290 1.4984 2.2073 -0.0575 1.3637 2.2339 0.1078 1.2191 2.2337 0.2644 1.0674 2.2064 0.4086 0.9104 2.1533 0.5369 0.7495 2.0765 0.6460 0.5860 1.9784 0.7333 0.4218 1.8615 0.7965 0.2589 1.7283 0.8337 0.0993 1.5820 0.8428 -0.0551 1.4260 0.8215 -0.2032 1.2652 0.7678 -0.3452 1.1065 0.6824 -0.4826 0.9579 0.5713 -0.6203 0.8278 0.4438 -0.7649 0.7225 0.3070 -0.9187 0.6459 0.1639 -1.0782 0.5973 0.0145 -1.2368 0.5685 -0.1434 -1.3876 0.5429 -0.3102 -1.5251 0.5038 -0.4831 -1.6459 0.4423 -0.6584 -1.7474 0.3572 -0.8326 -1.8282 0.2505 -1.0028 -1.8873 0.1248 -1.1662 -1.9237 -0.0174 -1.3200 -1.9369 -0.1737 -1.4617 -1.9265 -0.3413 -1.5886 -1.8928 -0.5174 -1.6988 -1.8364 -0.6989 -1.7901 -1.7581 -0.8827 -1.8610 -1.6595 -1.0658 -1.9102 -1.5423 -1.2450 -1.9367 -1.4086 -1.4172 -1.9401 -1.2608 -1.5797 -1.9202 -1.1014 -1.7296 -1.8774 -0.9332 -1.8643 -1.8123 -0.7592 -1.9816 -1.7263 -0.5822 -2.0792 -1.6211 -0.4050 -2.1553 -1.4994 -0.2298 -2.2079 -1.3643 -0.0587 -2.2349 -1.2195 0.1065 -2.2350 -1.0676 0.2629 -2.2080 -0.9105 0.4070 -2.1551 -0.7494 0.5353 -2.0785 -0.5858 0.6444 -1.9806 -0.4214 0.7317 -1.8638 -0.2584 0.7948 -1.7308 -0.0988 0.8321 -1.5845 0.0554 0.8414 -1.4284 0.2034 0.8204 -1.2675 0.3451 0.7670 -1.1084 0.4822 0.6818 -0.9594 0.6197 0.5708 -0.8289 0.7642 0.4436 -0.7232 0.9182 0.3072 -0.6463 1.0782 0.1648 -0.5974 1.2375 0.0161 -0.5683 1.3887 -0.1413 -0.5425 1.5266 -0.3078 -0.5032 1.6474 -0.4806 -0.4416 1.7490 -0.6558 -0.3565 1.8299 -0.8299 -0.2497 1.8892 -0.9999 -0.1239 1.9258 -1.1631 0.0186 1.9392 -1.3168 0.1749 1.9289 -1.4584 0.3426 1.8952 -1.5854 0.5187 1.8387 -1.6956 0.7002 1.7604 -1.7869 0.8840 1.6618 -1.8578 1.0670 1.5447 -1.9069 1.2463 1.4111 -1.9334 1.4187 1.2634 -1.9366 1.5812 1.1040 -1.9167 1.7312 0.9358 -1.8740 1.8658 0.7616 -1.8091 1.9829 0.5842 -1.7235 2.0802 0.4065 -1.6188 2.1558 0.2309 -1.4976 2.2080 0.0595 -1.3628 2.2348 -0.1058 -1.2181 2.2348 -0.2622 -1.0662 2.2078 -0.4065 -0.9092 2.1548 -0.5349 -0.7484 2.0781 -0.6442 -0.5850 1.9800 -0.7317 -0.4210 1.8629 -0.7952 -0.2583 1.7297 -0.8325 -0.0989 1.5832))
    ("5_1" 5 0.2571 (2.8630 0.0000 0.0000 2.8473 0.1868 0.1167 2.8004 0.3700 0.2308 2.7230 0.5459 0.3397 2.6164 0.7108 0.4406 2.4823 0.8615 0.5306 2.3233 0.9945 0.6066 2.1426 1.1071 0.6651 1.9445 1.1970 0.7027 1.7341 1.2629 0.7157 1.5180 1.3051 0.7008 1.3030 1.3259 0.6551 1.0965 1.3303 0.5772 0.9049 1.3259 0.4675 0.7324 1.3227 0.3297 0.5794 1.3315 0.1706 0.4424 1.3614 0.0000 0.3139 1.4178 -0.1706 0.1850 1.5006 -0.3297 0.0473 1.6046 -0.4675 -0.1052 1.7207 -0.5772 -0.2748 1.8386 -0.6551 -0.4610 1.9481 -0.7008 -0.6607 2.0410 -0.7157 -0.8695 2.1113 -0.7027 -1.0827 2.1550 -0.6651 -1.2950 2.1702 -0.6066 -1.5019 2.1560 -0.5306 -1.6989 2.1130 -0.4406 -1.8821 2.0422 -0.3397 -2.0481 1.9454 -0.2308 -2.1937 1.8247 -0.1167 -2.3162 1.6828 0.0000 -2.4133 1.5224 0.1167 -2.4830 1.3467 0.2308 -2.5238 1.1590 0.3397 -2.5345 0.9628 0.4406 -2.5146 0.7621 0.5306 -2.4641 0.5610 0.6066 -2.3841 0.3637 0.6651 -2.2766 0.1746 0.7027 -2.1452 -0.0024 0.7157 -1.9952 -0.1636 0.7008 -1.8335 -0.3068 0.6551 -1.6690 -0.4317 0.5772 -1.5114 -0.5408 0.4675 -1.3700 -0.6397 0.3297 -1.2514 -0.7367 0.1706 -1.1581 -0.8414 0.0000 -1.0873 -0.9625 -0.1706 -1.0317 -1.1053 -0.3297 -0.9814 -1.2703 -0.4675 -0.9263 -1.4539 -0.5772 -0.8584 -1.6489 -0.6551 -0.7721 -1.8470 -0.7008 -0.6652 -2.0395 -0.7157 -0.5375 -2.2192 -0.7027 -0.3908 -2.3798 -0.6651 -0.2279 -2.5169 -0.6066 -0.0522 -2.6271 -0.5306 0.1325 -2.7080 -0.4406 0.3223 -2.7584 -0.3397 0.5135 -2.7777 -0.2308 0.7022 -2.7656 -0.1167 0.8847 -2.7228 0.0000 1.0575 -2.6502 0.1167 1.2172 -2.5490 0.2308 1.3606 -2.4211 0.3397 1.4846 -2.2687 0.4406 1.5864 -2.0946 0.5306 1.6638 -1.9023 0.6066 1.7150 -1.6956 0.6651 1.7392 -1.4794 0.7027 1.7369 -1.2590 0.7157 1.7103 -1.0404 0.7008 1.6637 -0.8295 0.6551 1.6040 -0.6317 0.5772 1.5406 -0.4509 0.4675 1.4843 -0.2878 0.3297 1.4454 -0.1396 0.1706 1.4315 0.0000 0.0000 1.4454 0.1396 -0.1706 1.4843 0.2878 -0.3297 1.5406 0.4509 -0.4675 1.6040 0.6317 -0.5772 1.6637 0.8295 -0.6551 1.7103 1.0404 -0.7008 1.7369 1.2590 -0.7157 1.7392 1.4794 -0.7027 1.7150 1.6956 -0.6651 1.6638 1.9023 -0.6066 1.5864 2.0946 -0.5306 1.4846 2.2687 -0.4406 1.3606 2.4211 -0.3397 1.2172 2.5490 -0.2308 1.0575 2.6502 -0.1167 0.8847 2.7228 0.0000 0.7022 2.7656 0.1167 0.5135 2.7777 0.2308 0.3223 2.7584 0.3397 0.1325 2.7080 0.4406 -0.0522 2.6271 0.5306 -0.2279 2.5169 0.6066 -0.3908 2.3798 0.6651 -0.5375 2.2192 0.7027 -0.6652 2.0395 0.7157 -0.7721 1.8470 0.7008 -0.8584 1.6489 0.6551 -0.9263 1.4539 0.5772 -0.9814 1.2703 0.4675 -1.0317 1.1053 0.3297 -1.0873 0.9625 0.1706 -1.1581 0.8414 0.0000 -1.2514 0.7367 -0.1706 -1.3700 0.6397 -0.3297 -1.5114 0.5408 -0.4675 -1.6690 0.4317 -0.5772 -1.8335 0.3068 -0.6551 -1.9952 0.1636 -0.7008 -2.1452 0.0024 -0.7157 -2.2766 -0.1746 -0.7027 -2.3841 -0.3637 -0.6651 -2.4641 -0.5610 -0.6066 -2.5146 -0.7621 -0.5306 -2.5345 -0.9628 -0.4406 -2.5238 -1.1590 -0.3397 -2.4830 -1.3467 -0.2308 -2.4133 -1.5224 -0.1167 -2.3162 -1.6828 0.0000 -2.1937 -1.8247 0.1167 -2.0481 -1.9454 0.2308 -1.8821 -2.0422 0.3397 -1.6989 -2.1130 0.4406 -1.5019 -2.1560 0.5306 -1.2950 -2.1702 0.6066 -1.0827 -2.1550 0.6651 -0.8695 -2.1113 0.7027 -0.6607 -2.0410 0.7157 -0.4610 -1.9481 0.7008 -0.2748 -1.8386 0.6551 -0.1052 -1.7207 0.5772 0.0473 -1.6046 0.4675 0.1850 -1.5006 0.3297 0.3139 -1.4178 0.1706 0.4424 -1.3614 0.0000 0.5794 -1.3315 -0.1706 0.7324 -1.3227 -0.3297 0.9049 -1.3259 -0.4675 1.0965 -1.3303 -0.5772 1.3030 -1.3259 -0.6551 1.5180 -1.3051 -0.7008 1.7341 -1.2629 -0.7157 1.9445 -1.1970 -0.7027 2.1426 -1.1071 -0.6651 2.3233 -0.9945 -0.6066 2.4823 -0.8615 -0.5306 2.6164 -0.7108 -0.4406 2.7230 -0.5459 -0.3397 2.8004 -0.3700 -0.2308 2.8473 -0.1868 -0.1167))
    ("5_2" 5 0.2396 (0.1933 2.1941 -0.9784 0.0364 2.1747 -0.8474 -0.1087 2.1264 -0.7105 -0.2372 2.0518 -0.5688 -0.3449 1.9538 -0.4242 -0.4279 1.8352 -0.2786 -0.4825 1.6999 -0.1342 -0.5046 1.5531 0.0074 -0.4902 1.4024 0.1460 -0.4384 1.2582 0.2824 -0.3553 1.1318 0.4211 -0.2524 1.0325 0.5683 -0.1389 0.9645 0.7253 -0.0173 0.9227 0.8854 0.1141 0.8899 1.0399 0.2539 0.8449 1.1834 0.3965 0.7740 1.3130 0.5355 0.6740 1.4261 0.6667 0.5477 1.5208 0.7870 0.3989 1.5951 0.8939 0.2316 1.6474 0.9857 0.0502 1.6759 1.0609 -0.1408 1.6791 1.1183 -0.3366 1.6566 1.1564 -0.5326 1.6090 1.1740 -0.7242 1.5375 1.1705 -0.9069 1.4440 1.1458 -1.0764 1.3308 1.1001 -1.2287 1.2010 1.0341 -1.3606 1.0583 0.9483 -1.4694 0.9067 0.8439 -1.5528 0.7509 0.7221 -1.6091 0.5956 0.5845 -1.6371 0.4459 0.4319 -1.6365 0.3087 0.2645 -1.6102 0.1929 0.0830 -1.5672 0.1073 -0.1098 -1.5243 0.0514 -0.3086 -1.4968 0.0074 -0.5050 -1.4854 -0.0511 -0.6895 -1.4766 -0.1405 -0.8548 -1.4554 -0.2602 -0.9982 -1.4138 -0.4010 -1.1187 -1.3495 -0.5542 -1.2157 -1.2629 -0.7131 -1.2885 -1.1554 -0.8720 -1.3366 -1.0287 -1.0262 -1.3594 -0.8851 -1.1711 -1.3570 -0.7276 -1.3027 -1.3300 -0.5595 -1.4174 -1.2792 -0.3846 -1.5122 -1.2061 -0.2070 -1.5845 -1.1124 -0.0308 -1.6328 -1.0003 0.1396 -1.6559 -0.8723 0.3001 -1.6534 -0.7315 0.4469 -1.6256 -0.5811 0.5763 -1.5731 -0.4239 0.6847 -1.4976 -0.2630 0.7681 -1.4012 -0.1025 0.8235 -1.2860 0.0519 0.8527 -1.1539 0.1952 0.8660 -1.0073 0.3274 0.8832 -0.8511 0.4537 0.9232 -0.6942 0.5761 0.9951 -0.5459 0.6879 1.0983 -0.4083 0.7764 1.2276 -0.2757 0.8315 1.3738 -0.1427 0.8498 1.5264 -0.0068 0.8329 1.6763 0.1324 0.7840 1.8169 0.2738 0.7060 1.9431 0.4156 0.6020 2.0513 0.5556 0.4755 2.1380 0.6921 0.3305 2.1997 0.8237 0.1716 2.2330 0.9493 0.0037 2.2359 1.0673 -0.1690 2.2085 1.1749 -0.3428 2.1524 1.2685 -0.5151 2.0704 1.3443 -0.6828 1.9653 1.3989 -0.8425 1.8402 1.4303 -0.9904 1.6981 1.4378 -1.1231 1.5423 1.4212 -1.2373 1.3767 1.3807 -1.3304 1.2050 1.3175 -1.4001 1.0313 1.2330 -1.4448 0.8599 1.1293 -1.4632 0.6946 1.0090 -1.4549 0.5393 0.8750 -1.4196 0.3976 0.7307 -1.3580 0.2733 0.5795 -1.2713 0.1695 0.4250 -1.1630 0.0879 0.2709 -1.0390 0.0256 0.1195 -0.9063 -0.0248 -0.0290 -0.7692 -0.0716 -0.1748 -0.6283 -0.1219 -0.3156 -0.4850 -0.1839 -0.4491 -0.3472 -0.2647 -0.5782 -0.2270 -0.3657 -0.7104 -0.1333 -0.4878 -0.8461 -0.0672 -0.6324 -0.9759 -0.0248 -0.7978 -1.0897 -0.0015 -0.9804 -1.1806 0.0065 -1.1752 -1.2447 0.0023 -1.3775 -1.2795 -0.0123 -1.5822 -1.2839 -0.0358 -1.7844 -1.2578 -0.0667 -1.9794 -1.2016 -0.1035 -2.1626 -1.1166 -0.1444 -2.3297 -1.0047 -0.1878 -2.4769 -0.8682 -0.2321 -2.6006 -0.7105 -0.2756 -2.6982 -0.5352 -0.3171 -2.7672 -0.3464 -0.3556 -2.8060 -0.1486 -0.3902 -2.8136 0.0536 -0.4204 -2.7898 0.2553 -0.4455 -2.7350 0.4515 -0.4645 -2.6508 0.6378 -0.4768 -2.5392 0.8096 -0.4820 -2.4028 0.9630 -0.4794 -2.2451 1.0944 -0.4687 -2.0699 1.2007 -0.4496 -1.8814 1.2796 -0.4219 -1.6841 1.3294 -0.3852 -1.4831 1.3487 -0.3395 -1.2833 1.3375 -0.2845 -1.0899 1.2963 -0.2200 -0.9080 1.2262 -0.1451 -0.7433 1.1294 -0.0573 -0.6011 1.0102 0.0472 -0.4865 0.8758 0.1721 -0.4012 0.7371 0.3158 -0.3410 0.6033 0.4692 -0.2990 0.4734 0.6211 -0.2682 0.3385 0.7658 -0.2420 0.1951 0.9052 -0.2170 0.0461 1.0417 -0.1904 -0.1051 1.1747 -0.1570 -0.2581 1.2994 -0.1078 -0.4137 1.4096 -0.0356 -0.5711 1.5003 0.0619 -0.7274 1.5689 0.1827 -0.8785 1.6138 0.3236 -1.0208 1.6345 0.4810 -1.1510 1.6306 0.6511 -1.2658 1.6020 0.8298 -1.3627 1.5497 1.0129 -1.4392 1.4748 1.1962 -1.4935 1.3794 1.3754 -1.5240 1.2657 1.5462 -1.5300 1.1365 1.7046 -1.5114 0.9947 1.8468 -1.4687 0.8433 1.9691 -1.4033 0.6850 2.0679 -1.3179 0.5219 2.1400 -1.2162 0.3567 2.1826 -1.1020))
    ("6_1" 6 0.2264 (1.2105 1.4197 1.5245 1.2891 1.2123 1.5158 1.3502 1.0033 1.4722 1.3917 0.7993 1.3949 1.4122 0.6067 1.2864 1.4109 0.4317 1.1498 1.3876 0.2803 0.9891 1.3432 0.1571 0.8098 1.2816 0.0624 0.6185 1.2090 -0.0105 0.4215 1.1299 -0.0728 0.2233 1.0436 -0.1318 0.0271 0.9456 -0.1905 -0.1636 0.8368 -0.2515 -0.3476 0.7303 -0.3215 -0.5297 0.6434 -0.4104 -0.7137 0.5812 -0.5295 -0.8904 0.5343 -0.6829 -1.0437 0.4898 -0.8651 -1.1624 0.4387 -1.0659 -1.2422 0.3766 -1.2752 -1.2824 0.3017 -1.4842 -1.2840 0.2144 -1.6852 -1.2484 0.1160 -1.8713 -1.1778 0.0083 -2.0362 -1.0754 -0.1064 -2.1745 -0.9449 -0.2253 -2.2816 -0.7909 -0.3447 -2.3543 -0.6184 -0.4610 -2.3903 -0.4327 -0.5706 -2.3886 -0.2397 -0.6707 -2.3490 -0.0455 -0.7586 -2.2723 0.1435 -0.8328 -2.1607 0.3205 -0.8923 -2.0169 0.4788 -0.9376 -1.8447 0.6114 -0.9707 -1.6490 0.7108 -0.9979 -1.4367 0.7693 -1.0307 -1.2176 0.7834 -1.0832 -1.0028 0.7629 -1.1602 -0.7962 0.7351 -1.2468 -0.5918 0.7287 -1.3159 -0.3824 0.7548 -1.3469 -0.1682 0.8037 -1.3329 0.0460 0.8599 -1.2758 0.2543 0.9111 -1.1803 0.4509 0.9504 -1.0517 0.6303 0.9741 -0.8951 0.7876 0.9808 -0.7157 0.9180 0.9697 -0.5192 1.0171 0.9405 -0.3117 1.0808 0.8939 -0.1008 1.1080 0.8300 0.1059 1.1065 0.7486 0.3051 1.0968 0.6505 0.4981 1.1059 0.5410 0.6836 1.1517 0.4280 0.8527 1.2369 0.3121 0.9931 1.3527 0.1851 1.0961 1.4852 0.0399 1.1588 1.6206 -0.1245 1.1829 1.7477 -0.3049 1.1711 1.8591 -0.4965 1.1267 1.9492 -0.6946 1.0535 2.0129 -0.8943 0.9561 2.0453 -1.0912 0.8394 2.0437 -1.2800 0.7073 2.0082 -1.4549 0.5628 1.9415 -1.6097 0.4084 1.8472 -1.7385 0.2479 1.7293 -1.8366 0.0857 1.5919 -1.9007 -0.0733 1.4395 -1.9287 -0.2242 1.2769 -1.9198 -0.3623 1.1091 -1.8741 -0.4831 0.9413 -1.7932 -0.5826 0.7784 -1.6797 -0.6577 0.6255 -1.5373 -0.7058 0.4873 -1.3704 -0.7250 0.3683 -1.1839 -0.7141 0.2726 -0.9839 -0.6736 0.2034 -0.7768 -0.6077 0.1593 -0.5693 -0.5247 0.1313 -0.3650 -0.4330 0.1041 -0.1644 -0.3374 0.0638 0.0322 -0.2421 0.0066 0.2247 -0.1561 -0.0575 0.4194 -0.0961 -0.1132 0.6257 -0.0770 -0.1556 0.8427 -0.1028 -0.1919 1.0602 -0.1701 -0.2305 1.2682 -0.2739 -0.2763 1.4590 -0.4091 -0.3314 1.6262 -0.5701 -0.3964 1.7646 -0.7511 -0.4702 1.8700 -0.9457 -0.5516 1.9392 -1.1473 -0.6394 1.9703 -1.3491 -0.7317 1.9623 -1.5444 -0.8265 1.9157 -1.7268 -0.9215 1.8322 -1.8906 -1.0142 1.7143 -2.0303 -1.1021 1.5658 -2.1416 -1.1823 1.3913 -2.2209 -1.2526 1.1961 -2.2656 -1.3109 0.9866 -2.2741 -1.3559 0.7694 -2.2460 -1.3866 0.5513 -2.1821 -1.4025 0.3392 -2.0841 -1.4039 0.1400 -1.9547 -1.3918 -0.0401 -1.7976 -1.3674 -0.1950 -1.6173 -1.3326 -0.3198 -1.4189 -1.2903 -0.4101 -1.2082 -1.2438 -0.4624 -0.9913 -1.1981 -0.4734 -0.7748 -1.1607 -0.4414 -0.5659 -1.1425 -0.3687 -0.3689 -1.1556 -0.2672 -0.1806 -1.2046 -0.1602 0.0092 -1.2820 -0.0750 0.2084 -1.3692 -0.0306 0.4169 -1.4453 -0.0306 0.6294 -1.4965 -0.0688 0.8397 -1.5167 -0.1370 1.0418 -1.5038 -0.2281 1.2300 -1.4576 -0.3364 1.3994 -1.3792 -0.4567 1.5454 -1.2703 -0.5837 1.6642 -1.1333 -0.7118 1.7526 -0.9716 -0.8356 1.8081 -0.7898 -0.9504 1.8293 -0.5934 -1.0517 1.8158 -0.3886 -1.1364 1.7679 -0.1819 -1.2019 1.6874 0.0202 -1.2460 1.5768 0.2115 -1.2674 1.4390 0.3856 -1.2658 1.2774 0.5359 -1.2418 1.0967 0.6566 -1.1962 0.9047 0.7463 -1.1297 0.7111 0.8149 -1.0448 0.5240 0.8849 -0.9474 0.3491 0.9792 -0.8482 0.1936 1.1079 -0.7560 0.0670 1.2678 -0.6683 -0.0212 1.4480 -0.5735 -0.0677 1.6344 -0.4623 -0.0750 1.8136 -0.3315 -0.0483 1.9757 -0.1822 0.0072 2.1142 -0.0178 0.0866 2.2239 0.1581 0.1847 2.3003 0.3421 0.2954 2.3391 0.5306 0.4131 2.3384 0.7189 0.5336 2.2983 0.9010 0.6553 2.2213 1.0700 0.7769 2.1105 1.2191 0.8965 1.9701 1.3427 1.0109 1.8046 1.4366 1.1167 1.6192 1.4978))
    ("6_2" 6 0.2273 (1.5254 0.6776 1.8995 1.6878 0.5291 1.8572 1.8298 0.3733 1.7811 1.9453 0.2140 1.6742 2.0306 0.0562 1.5399 2.0843 -0.0937 1.3823 2.1061 -0.2296 1.2055 2.0963 -0.3465 1.0146 2.0557 -0.4406 0.8154 1.9851 -0.5091 0.6140 1.8864 -0.5494 0.4170 1.7618 -0.5595 0.2312 1.6148 -0.5385 0.0634 1.4512 -0.4901 -0.0819 1.2782 -0.4256 -0.2093 1.1033 -0.3631 -0.3351 0.9361 -0.3184 -0.4775 0.7900 -0.2932 -0.6454 0.6750 -0.2737 -0.8367 0.5869 -0.2460 -1.0411 0.5052 -0.2061 -1.2461 0.4053 -0.1578 -1.4409 0.2742 -0.1070 -1.6153 0.1118 -0.0584 -1.7617 -0.0762 -0.0141 -1.8753 -0.2826 0.0245 -1.9534 -0.5006 0.0566 -1.9940 -0.7232 0.0813 -1.9958 -0.9435 0.0984 -1.9588 -1.1544 0.1088 -1.8838 -1.3490 0.1138 -1.7728 -1.5209 0.1137 -1.6292 -1.6650 0.1072 -1.4578 -1.7772 0.0921 -1.2644 -1.8541 0.0664 -1.0555 -1.8935 0.0290 -0.8382 -1.8940 -0.0211 -0.6198 -1.8554 -0.0858 -0.4089 -1.7800 -0.1689 -0.2151 -1.6759 -0.2763 -0.0484 -1.5601 -0.4122 0.0869 -1.4537 -0.5719 0.2028 -1.3652 -0.7376 0.3253 -1.2844 -0.8852 0.4732 -1.1949 -0.9978 0.6448 -1.0862 -1.0718 0.8262 -0.9534 -1.1101 1.0025 -0.7964 -1.1172 1.1620 -0.6191 -1.0962 1.2974 -0.4283 -1.0488 1.4048 -0.2312 -0.9758 1.4824 -0.0344 -0.8791 1.5283 0.1564 -0.7622 1.5408 0.3357 -0.6299 1.5182 0.4982 -0.4871 1.4598 0.6379 -0.3388 1.3667 0.7510 -0.1895 1.2436 0.8420 -0.0414 1.1019 0.9277 0.1079 0.9582 1.0277 0.2630 0.8309 1.1442 0.4279 0.7336 1.2568 0.6094 0.6660 1.3400 0.8108 0.6139 1.3813 1.0246 0.5615 1.3795 1.2399 0.4996 1.3383 1.4475 0.4263 1.2616 1.6405 0.3422 1.1529 1.8125 0.2484 1.0158 1.9565 0.1451 0.8559 2.0666 0.0334 0.6800 2.1388 -0.0850 0.4955 2.1713 -0.2080 0.3095 2.1637 -0.3326 0.1275 2.1169 -0.4546 -0.0463 2.0332 -0.5687 -0.2076 1.9151 -0.6699 -0.3521 1.7661 -0.7541 -0.4755 1.5904 -0.8183 -0.5734 1.3933 -0.8599 -0.6420 1.1807 -0.8768 -0.6780 0.9597 -0.8680 -0.6826 0.7379 -0.8368 -0.6652 0.5184 -0.7939 -0.6426 0.2983 -0.7574 -0.6317 0.0747 -0.7454 -0.6435 -0.1479 -0.7666 -0.6867 -0.3622 -0.8157 -0.7693 -0.5615 -0.8757 -0.8918 -0.7418 -0.9269 -1.0466 -0.9012 -0.9552 -1.2235 -1.0387 -0.9538 -1.4132 -1.1530 -0.9203 -1.6078 -1.2426 -0.8549 -1.8001 -1.3063 -0.7590 -1.9830 -1.3431 -0.6351 -2.1504 -1.3529 -0.4865 -2.2964 -1.3361 -0.3174 -2.4161 -1.2940 -0.1327 -2.5052 -1.2284 0.0621 -2.5608 -1.1417 0.2611 -2.5809 -1.0367 0.4580 -2.5650 -0.9168 0.6466 -2.5136 -0.7860 0.8211 -2.4282 -0.6485 0.9760 -2.3116 -0.5086 1.1065 -2.1673 -0.3710 1.2085 -1.9995 -0.2403 1.2792 -1.8134 -0.1214 1.3167 -1.6142 -0.0188 1.3202 -1.4077 0.0628 1.2905 -1.1997 0.1194 1.2294 -0.9961 0.1470 1.1401 -0.8030 0.1430 1.0266 -0.6260 0.1057 0.8945 -0.4697 0.0340 0.7509 -0.3363 -0.0732 0.6064 -0.2249 -0.2172 0.4760 -0.1340 -0.3937 0.3725 -0.0612 -0.5903 0.2927 0.0041 -0.7930 0.2224 0.0791 -0.9894 0.1443 0.1750 -1.1671 0.0473 0.2935 -1.3165 -0.0703 0.4304 -1.4321 -0.2047 0.5803 -1.5113 -0.3512 0.7379 -1.5522 -0.5052 0.8983 -1.5537 -0.6616 1.0569 -1.5156 -0.8152 1.2097 -1.4389 -0.9600 1.3531 -1.3261 -1.0900 1.4834 -1.1809 -1.2001 1.5962 -1.0079 -1.2870 1.6871 -0.8128 -1.3491 1.7521 -0.6016 -1.3861 1.7881 -0.3807 -1.3980 1.7925 -0.1571 -1.3860 1.7633 0.0625 -1.3522 1.7005 0.2709 -1.2991 1.6061 0.4613 -1.2282 1.4844 0.6279 -1.1408 1.3401 0.7650 -1.0381 1.1779 0.8677 -0.9226 1.0037 0.9315 -0.7971 0.8257 0.9549 -0.6630 0.6549 0.9456 -0.5182 0.4997 0.9253 -0.3576 0.3616 0.9233 -0.1811 0.2456 0.9576 0.0073 0.1634 1.0227 0.2052 0.1225 1.0986 0.4119 0.1232 1.1681 0.6249 0.1632 1.2217 0.8387 0.2387 1.2543 1.0471 0.3452 1.2633 1.2440 0.4779 1.2473 1.4238 0.6319 1.2058 1.5811 0.8018 1.1397 1.7114 0.9818 1.0507 1.8107 1.1663 0.9416 1.8761 1.3494 0.8161 1.9059))
    ("6_3" 6 0.2471 (1.5355 -0.8212 2.1196 1.3163 -0.9353 2.1249 1.0891 -1.0268 2.0927 0.8619 -1.0946 2.0230 0.6426 -1.1375 1.9174 0.4387 -1.1548 1.7788 0.2574 -1.1470 1.6111 0.1052 -1.1156 1.4189 -0.0116 -1.0634 1.2075 -0.0877 -0.9940 0.9829 -0.1194 -0.9124 0.7519 -0.1047 -0.8263 0.5207 -0.0444 -0.7484 0.2942 0.0579 -0.6952 0.0757 0.1938 -0.6759 -0.1297 0.3519 -0.6868 -0.3195 0.5224 -0.7136 -0.4969 0.7005 -0.7351 -0.6672 0.8850 -0.7296 -0.8317 1.0725 -0.6838 -0.9860 1.2573 -0.5949 -1.1238 1.4334 -0.4664 -1.2401 1.5955 -0.3034 -1.3310 1.7382 -0.1117 -1.3938 1.8570 0.1025 -1.4266 1.9483 0.3321 -1.4280 2.0097 0.5696 -1.3977 2.0397 0.8073 -1.3373 2.0372 1.0386 -1.2500 2.0012 1.2566 -1.1393 1.9312 1.4536 -1.0076 1.8287 1.6210 -0.8576 1.6986 1.7523 -0.6936 1.5477 1.8442 -0.5208 1.3820 1.8959 -0.3448 1.2066 1.9061 -0.1711 1.0257 1.8740 -0.0058 0.8443 1.7999 0.1448 0.6682 1.6850 0.2746 0.5041 1.5321 0.3782 0.3567 1.3483 0.4529 0.2232 1.1464 0.5040 0.0886 0.9434 0.5473 -0.0660 0.7584 0.6018 -0.2490 0.6077 0.6714 -0.4537 0.4879 0.7414 -0.6668 0.3754 0.7974 -0.8762 0.2502 0.8387 -1.0771 0.1097 0.8720 -1.2726 -0.0389 0.9029 -1.4660 -0.1908 0.9301 -1.6582 -0.3460 0.9434 -1.8459 -0.5060 0.9273 -2.0229 -0.6692 0.8714 -2.1822 -0.8308 0.7735 -2.3181 -0.9855 0.6369 -2.4266 -1.1281 0.4668 -2.5047 -1.2537 0.2688 -2.5507 -1.3575 0.0493 -2.5634 -1.4357 -0.1848 -2.5425 -1.4854 -0.4260 -2.4884 -1.5059 -0.6662 -2.4014 -1.4979 -0.8974 -2.2824 -1.4639 -1.1113 -2.1336 -1.4071 -1.3002 -1.9591 -1.3302 -1.4574 -1.7657 -1.2348 -1.5780 -1.5616 -1.1217 -1.6593 -1.3552 -0.9919 -1.6998 -1.1548 -0.8474 -1.6988 -0.9681 -0.6909 -1.6568 -0.8035 -0.5255 -1.5756 -0.6693 -0.3540 -1.4589 -0.5740 -0.1793 -1.3126 -0.5243 -0.0036 -1.1462 -0.5236 0.1744 -0.9749 -0.5699 0.3604 -0.8191 -0.6538 0.5563 -0.6939 -0.7597 0.7551 -0.5917 -0.8694 0.9502 -0.4862 -0.9646 1.1369 -0.3552 -1.0327 1.3093 -0.1918 -1.0693 1.4610 -0.0002 -1.0761 1.5868 0.2124 -1.0559 1.6815 0.4398 -1.0103 1.7412 0.6752 -0.9389 1.7639 0.9107 -0.8410 1.7496 1.1371 -0.7174 1.7006 1.3454 -0.5711 1.6204 1.5276 -0.4060 1.5141 1.6777 -0.2275 1.3868 1.7918 -0.0421 1.2419 1.8673 0.1431 1.0821 1.9025 0.3216 0.9113 1.8958 0.4869 0.7343 1.8466 0.6329 0.5573 1.7550 0.7541 0.3867 1.6237 0.8491 0.2264 1.4611 0.9260 0.0726 1.2832 1.0018 -0.0876 1.1106 1.0872 -0.2665 0.9630 1.1727 -0.4689 0.8498 1.2337 -0.6928 0.7649 1.2527 -0.9286 0.6935 1.2247 -1.1634 0.6220 1.1519 -1.3854 0.5415 1.0396 -1.5844 0.4475 0.8940 -1.7529 0.3404 0.7209 -1.8856 0.2244 0.5254 -1.9797 0.1060 0.3127 -2.0337 -0.0077 0.0885 -2.0467 -0.1108 -0.1405 -2.0186 -0.1993 -0.3669 -1.9500 -0.2706 -0.5833 -1.8424 -0.3224 -0.7818 -1.6983 -0.3519 -0.9545 -1.5217 -0.3587 -1.0969 -1.3199 -0.3478 -1.2155 -1.1033 -0.3336 -1.3299 -0.8840 -0.3358 -1.4587 -0.6757 -0.3692 -1.6007 -0.4875 -0.4429 -1.7337 -0.3168 -0.5621 -1.8336 -0.1563 -0.7209 -1.8882 0.0002 -0.9041 -1.8956 0.1553 -1.0963 -1.8579 0.3090 -1.2862 -1.7776 0.4606 -1.4640 -1.6574 0.6090 -1.6208 -1.5014 0.7514 -1.7491 -1.3154 0.8837 -1.8436 -1.1057 1.0010 -1.9016 -0.8796 1.0985 -1.9221 -0.6440 1.1716 -1.9066 -0.4062 1.2175 -1.8575 -0.1731 1.2342 -1.7770 0.0480 1.2202 -1.6676 0.2495 1.1748 -1.5320 0.4233 1.0987 -1.3737 0.5636 0.9962 -1.1979 0.6740 0.8775 -1.0111 0.7734 0.7579 -0.8186 0.8886 0.6536 -0.6263 1.0371 0.5791 -0.4436 1.2181 0.5429 -0.2795 1.4176 0.5407 -0.1333 1.6199 0.5565 0.0083 1.8120 0.5679 0.1636 1.9831 0.5570 0.3416 2.1244 0.5165 0.5402 2.2311 0.4470 0.7519 2.3005 0.3517 0.9691 2.3311 0.2345 1.1845 2.3224 0.0989 1.3910 2.2747 -0.0510 1.5815 2.1899 -0.2107 1.7499 2.0701 -0.3746 1.8909 1.9184 -0.5356 2.0010 1.7385 -0.6867 2.0777))
    ("7_1" 7 0.2154 (2.9110 0.0000 0.0000 2.8868 0.1986 0.1444 2.8148 0.3907 0.2815 2.6974 0.5699 0.4039 2.5391 0.7306 0.5039 2.3463 0.8678 0.5736 2.1282 0.9785 0.6053 1.8967 1.0627 0.5923 1.6661 1.1244 0.5302 1.4514 1.1729 0.4190 1.2649 1.2225 0.2651 1.1133 1.2897 0.0824 0.9942 1.3889 -0.1096 0.8973 1.5275 -0.2893 0.8076 1.7030 -0.4377 0.7108 1.9044 -0.5421 0.5964 2.1158 -0.5971 0.4594 2.3209 -0.6034 0.2998 2.5052 -0.5658 0.1206 2.6575 -0.4912 -0.0729 2.7701 -0.3876 -0.2745 2.8380 -0.2627 -0.4776 2.8586 -0.1240 -0.6755 2.8312 0.0208 -0.8616 2.7568 0.1646 -1.0300 2.6376 0.3001 -1.1750 2.4779 0.4197 -1.2921 2.2832 0.5159 -1.3785 2.0614 0.5806 -1.4336 1.8223 0.6063 -1.4605 1.5780 0.5865 -1.4672 1.3413 0.5172 -1.4666 1.1246 0.3994 -1.4759 0.9362 0.2404 -1.5125 0.7774 0.0551 -1.5889 0.6419 -0.1365 -1.7084 0.5172 -0.3128 -1.8639 0.3895 -0.4555 -2.0407 0.2478 -0.5530 -2.2208 0.0862 -0.6009 -2.3874 -0.0956 -0.6005 -2.5269 -0.2944 -0.5572 -2.6299 -0.5041 -0.4780 -2.6903 -0.7180 -0.3709 -2.7050 -0.9288 -0.2435 -2.6733 -1.1295 -0.1036 -2.5962 -1.3136 0.0416 -2.4763 -1.4749 0.1846 -2.3174 -1.6082 0.3183 -2.1250 -1.7092 0.4351 -1.9058 -1.7750 0.5272 -1.6683 -1.8047 0.5868 -1.4224 -1.8007 0.6064 -1.1792 -1.7692 0.5796 -0.9496 -1.7216 0.5033 -0.7419 -1.6740 0.3789 -0.5597 -1.6449 0.2151 -0.3995 -1.6511 0.0276 -0.2513 -1.7020 -0.1631 -0.1023 -1.7965 -0.3356 0.0591 -1.9233 -0.4724 0.2395 -2.0651 -0.5629 0.4398 -2.2031 -0.6037 0.6561 -2.3214 -0.5968 0.8818 -2.4082 -0.5479 1.1089 -2.4560 -0.4643 1.3294 -2.4611 -0.3537 1.5358 -2.4223 -0.2241 1.7210 -2.3408 -0.0830 1.8791 -2.2191 0.0623 2.0048 -2.0614 0.2045 2.0940 -1.8728 0.3362 2.1439 -1.6597 0.4499 2.1535 -1.4294 0.5379 2.1243 -1.1905 0.5922 2.0613 -0.9524 0.6055 1.9737 -0.7243 0.5718 1.8758 -0.5139 0.4883 1.7854 -0.3252 0.3576 1.7213 -0.1566 0.1893 1.6981 0.0000 0.0000 1.7213 0.1566 -0.1893 1.7854 0.3252 -0.3576 1.8758 0.5139 -0.4883 1.9737 0.7243 -0.5718 2.0613 0.9524 -0.6055 2.1243 1.1905 -0.5922 2.1535 1.4294 -0.5379 2.1439 1.6597 -0.4499 2.0940 1.8728 -0.3362 2.0048 2.0614 -0.2045 1.8791 2.2191 -0.0623 1.7210 2.3408 0.0830 1.5358 2.4223 0.2241 1.3294 2.4611 0.3537 1.1089 2.4560 0.4643 0.8818 2.4082 0.5479 0.6561 2.3214 0.5968 0.4398 2.2031 0.6037 0.2395 2.0651 0.5629 0.0591 1.9233 0.4724 -0.1023 1.7965 0.3356 -0.2513 1.7020 0.1631 -0.3995 1.6511 -0.0276 -0.5597 1.6449 -0.2151 -0.7419 1.6740 -0.3789 -0.9496 1.7216 -0.5033 -1.1792 1.7692 -0.5796 -1.4224 1.8007 -0.6064 -1.6683 1.8047 -0.5868 -1.9058 1.7750 -0.5272 -2.1250 1.7092 -0.4351 -2.3174 1.6082 -0.3183 -2.4763 1.4749 -0.1846 -2.5962 1.3136 -0.0416 -2.6733 1.1295 0.1036 -2.7050 0.9288 0.2435 -2.6903 0.7180 0.3709 -2.6299 0.5041 0.4780 -2.5269 0.2944 0.5572 -2.3874 0.0956 0.6005 -2.2208 -0.0862 0.6009 -2.0407 -0.2478 0.5530 -1.8639 -0.3895 0.4555 -1.7084 -0.5172 0.3128 -1.5889 -0.6419 0.1365 -1.5125 -0.7774 -0.0551 -1.4759 -0.9362 -0.2404 -1.4666 -1.1246 -0.3994 -1.4672 -1.3413 -0.5172 -1.4605 -1.5780 -0.5865 -1.4336 -1.8223 -0.6063 -1.3785 -2.0614 -0.5806 -1.2921 -2.2832 -0.5159 -1.1750 -2.4779 -0.4197 -1.0300 -2.6376 -0.3001 -0.8616 -2.7568 -0.1646 -0.6755 -2.8312 -0.0208 -0.4776 -2.8586 0.1240 -0.2745 -2.8380 0.2627 -0.0729 -2.7701 0.3876 0.1206 -2.6575 0.4912 0.2998 -2.5052 0.5658 0.4594 -2.3209 0.6034 0.5964 -2.1158 0.5971 0.7108 -1.9044 0.5421 0.8076 -1.7030 0.4377 0.8973 -1.5275 0.2893 0.9942 -1.3889 0.1096 1.1133 -1.2897 -0.0824 1.2649 -1.2225 -0.2651 1.4514 -1.1729 -0.4190 1.6661 -1.1244 -0.5302 1.8967 -1.0627 -0.5923 2.1282 -0.9785 -0.6053 2.3463 -0.8678 -0.5736 2.5391 -0.7306 -0.5039 2.6974 -0.5699 -0.4039 2.8148 -0.3907 -0.2815 2.8868 -0.1986 -0.1444))
    ("7_2" 7 0.2184 (0.2291 2.1330 1.5852 0.1226 2.2806 1.4274 0.0238 2.3928 1.2385 -0.0647 2.4648 1.0263 -0.1419 2.4926 0.7999 -0.2072 2.4738 0.5688 -0.2579 2.4087 0.3425 -0.2888 2.3014 0.1291 -0.2944 2.1581 -0.0645 -0.2690 1.9867 -0.2317 -0.2074 1.7974 -0.3672 -0.1045 1.6050 -0.4690 0.0414 1.4280 -0.5423 0.2253 1.2841 -0.6009 0.4359 1.1810 -0.6565 0.6595 1.1076 -0.7093 0.8853 1.0354 -0.7541 1.1024 0.9362 -0.7868 1.2983 0.7974 -0.8054 1.4630 0.6217 -0.8092 1.5907 0.4178 -0.7979 1.6776 0.1947 -0.7710 1.7200 -0.0387 -0.7292 1.7151 -0.2733 -0.6749 1.6611 -0.4999 -0.6136 1.5581 -0.7093 -0.5544 1.4104 -0.8946 -0.5116 1.2302 -1.0541 -0.5020 1.0397 -1.1982 -0.5338 0.8601 -1.3484 -0.5918 0.6955 -1.5176 -0.6406 0.5345 -1.6965 -0.6485 0.3658 -1.8630 -0.6061 0.1861 -1.9989 -0.5211 -0.0023 -2.0944 -0.4054 -0.1945 -2.1449 -0.2693 -0.3844 -2.1487 -0.1211 -0.5656 -2.1057 0.0316 -0.7318 -2.0174 0.1820 -0.8770 -1.8865 0.3226 -0.9972 -1.7170 0.4445 -1.0905 -1.5149 0.5363 -1.1611 -1.2901 0.5856 -1.2229 -1.0573 0.5857 -1.2968 -0.8307 0.5493 -1.3941 -0.6135 0.5103 -1.4998 -0.3971 0.5017 -1.5840 -0.1737 0.5328 -1.6238 0.0565 0.5914 -1.6112 0.2871 0.6596 -1.5475 0.5102 0.7242 -1.4380 0.7178 0.7779 -1.2885 0.9025 0.8178 -1.1052 1.0567 0.8426 -0.8944 1.1729 0.8519 -0.6648 1.2454 0.8450 -0.4272 1.2775 0.8211 -0.1896 1.2888 0.7806 0.0443 1.3110 0.7265 0.2690 1.3707 0.6634 0.4728 1.4755 0.5896 0.6437 1.6150 0.4931 0.7748 1.7707 0.3645 0.8650 1.9246 0.2027 0.9160 2.0631 0.0124 0.9311 2.1764 -0.1997 0.9139 2.2570 -0.4260 0.8689 2.2987 -0.6589 0.7999 2.2980 -0.8897 0.7093 2.2557 -1.1088 0.5985 2.1755 -1.3071 0.4699 2.0620 -1.4763 0.3277 1.9203 -1.6094 0.1772 1.7561 -1.7011 0.0243 1.5759 -1.7476 -0.1248 1.3867 -1.7474 -0.2638 1.1957 -1.7004 -0.3872 1.0102 -1.6086 -0.4900 0.8380 -1.4753 -0.5682 0.6864 -1.3052 -0.6186 0.5620 -1.1052 -0.6406 0.4686 -0.8842 -0.6377 0.4029 -0.6523 -0.6165 0.3530 -0.4172 -0.5795 0.3056 -0.1836 -0.5271 0.2526 0.0459 -0.4680 0.1929 0.2720 -0.4239 0.1311 0.5009 -0.4193 0.0733 0.7347 -0.4667 0.0183 0.9642 -0.5639 -0.0405 1.1766 -0.7025 -0.1090 1.3612 -0.8734 -0.1896 1.5105 -1.0676 -0.2824 1.6188 -1.2758 -0.3858 1.6819 -1.4887 -0.4973 1.6979 -1.6971 -0.6138 1.6662 -1.8921 -0.7320 1.5886 -2.0654 -0.8482 1.4682 -2.2098 -0.9586 1.3102 -2.3192 -1.0596 1.1208 -2.3887 -1.1478 0.9077 -2.4154 -1.2205 0.6796 -2.3974 -1.2761 0.4459 -2.3351 -1.3136 0.2163 -2.2307 -1.3322 0.0000 -2.0882 -1.3319 -0.1942 -1.9129 -1.3136 -0.3585 -1.7116 -1.2790 -0.4861 -1.4917 -1.2304 -0.5716 -1.2616 -1.1713 -0.6113 -1.0298 -1.1064 -0.6028 -0.8051 -1.0419 -0.5451 -0.5961 -0.9862 -0.4393 -0.4101 -0.9509 -0.2905 -0.2493 -0.9489 -0.1111 -0.1069 -0.9901 0.0787 0.0307 -1.0777 0.2559 0.1752 -1.2052 0.4002 0.3318 -1.3587 0.4997 0.4999 -1.5235 0.5503 0.6760 -1.6879 0.5517 0.8550 -1.8423 0.5055 1.0312 -1.9791 0.4146 1.1986 -2.0919 0.2831 1.3514 -2.1753 0.1166 1.4844 -2.2254 -0.0779 1.5928 -2.2397 -0.2925 1.6731 -2.2169 -0.5185 1.7223 -2.1576 -0.7467 1.7389 -2.0637 -0.9679 1.7232 -1.9382 -1.1729 1.6764 -1.7856 -1.3533 1.6011 -1.6113 -1.5016 1.5009 -1.4221 -1.6119 1.3805 -1.2248 -1.6796 1.2455 -1.0265 -1.7017 1.1020 -0.8346 -1.6769 0.9573 -0.6557 -1.6058 0.8193 -0.4955 -1.4904 0.6962 -0.3591 -1.3346 0.5971 -0.2502 -1.1441 0.5328 -0.1692 -0.9267 0.5143 -0.1115 -0.6936 0.5457 -0.0654 -0.4593 0.6139 -0.0168 -0.2332 0.6923 0.0418 -0.0126 0.7582 0.1081 0.2097 0.8044 0.1772 0.4362 0.8367 0.2474 0.6647 0.8603 0.3245 0.8921 0.8730 0.4207 1.1128 0.8685 0.5475 1.3176 0.8430 0.7073 1.4961 0.7964 0.8948 1.6398 0.7306 1.1021 1.7433 0.6485 1.3206 1.8029 0.5535 1.5416 1.8164 0.4491 1.7561 1.7836 0.3394 1.9559 1.7055))
    ("7_3" 7 0.1969 (0.4228 -0.2191 0.1997 0.4197 -0.4308 0.2495 0.4367 -0.6303 0.3339 0.4836 -0.8077 0.4502 0.5649 -0.9578 0.5845 0.6802 -1.0781 0.7241 0.8260 -1.1665 0.8588 0.9972 -1.2213 0.9809 1.1874 -1.2418 1.0840 1.3894 -1.2280 1.1633 1.5954 -1.1816 1.2145 1.7977 -1.1049 1.2351 1.9886 -1.0016 1.2236 2.1607 -0.8761 1.1803 2.3072 -0.7335 1.1066 2.4224 -0.5796 1.0052 2.5017 -0.4205 0.8802 2.5421 -0.2628 0.7362 2.5421 -0.1130 0.5787 2.5021 0.0224 0.4135 2.4239 0.1375 0.2465 2.3113 0.2267 0.0834 2.1691 0.2857 -0.0700 2.0037 0.3106 -0.2087 1.8228 0.2984 -0.3285 1.6362 0.2459 -0.4267 1.4568 0.1504 -0.5033 1.3000 0.0131 -0.5646 1.1773 -0.1555 -0.6259 1.0858 -0.3348 -0.7079 1.0085 -0.5001 -0.8259 0.9246 -0.6311 -0.9775 0.8202 -0.7188 -1.1466 0.6918 -0.7636 -1.3160 0.5419 -0.7693 -1.4732 0.3747 -0.7402 -1.6089 0.1953 -0.6803 -1.7161 0.0096 -0.5942 -1.7891 -0.1758 -0.4865 -1.8244 -0.3541 -0.3623 -1.8201 -0.5186 -0.2273 -1.7762 -0.6630 -0.0870 -1.6942 -0.7816 0.0528 -1.5775 -0.8699 0.1867 -1.4308 -0.9238 0.3097 -1.2600 -0.9398 0.4175 -1.0719 -0.9159 0.5054 -0.8747 -0.8542 0.5704 -0.6766 -0.7662 0.6156 -0.4828 -0.6725 0.6532 -0.2900 -0.5958 0.6987 -0.0916 -0.5513 0.7651 0.1105 -0.5444 0.8586 0.3065 -0.5792 0.9719 0.4885 -0.6574 1.0904 0.6531 -0.7760 1.2005 0.7981 -0.9297 1.2922 0.9213 -1.1112 1.3585 1.0209 -1.3121 1.3949 1.0952 -1.5241 1.3990 1.1430 -1.7385 1.3698 1.1634 -1.9466 1.3077 1.1565 -2.1403 1.2148 1.1230 -2.3116 1.0945 1.0647 -2.4538 0.9513 0.9841 -2.5613 0.7908 0.8844 -2.6296 0.6194 0.7695 -2.6561 0.4441 0.6438 -2.6398 0.2716 0.5126 -2.5814 0.1085 0.3815 -2.4830 -0.0393 0.2561 -2.3485 -0.1666 0.1423 -2.1829 -0.2689 0.0456 -1.9926 -0.3432 -0.0284 -1.7850 -0.3882 -0.0742 -1.5686 -0.4047 -0.0866 -1.3531 -0.3964 -0.0606 -1.1483 -0.3714 0.0077 -0.9644 -0.3409 0.1191 -0.8088 -0.3121 0.2681 -0.6834 -0.2806 0.4430 -0.5765 -0.2439 0.6290 -0.4643 -0.2058 0.8115 -0.3268 -0.1713 0.9763 -0.1589 -0.1431 1.1114 0.0337 -0.1215 1.2096 0.2427 -0.1060 1.2674 0.4592 -0.0965 1.2829 0.6748 -0.0937 1.2554 0.8805 -0.0997 1.1855 1.0673 -0.1178 1.0760 1.2260 -0.1539 0.9322 1.3505 -0.2167 0.7655 1.4431 -0.3133 0.5943 1.5220 -0.4392 0.4354 1.6126 -0.5726 0.2893 1.7250 -0.6844 0.1406 1.8470 -0.7552 -0.0247 1.9588 -0.7817 -0.2090 2.0462 -0.7696 -0.4076 2.1012 -0.7258 -0.6132 2.1201 -0.6564 -0.8182 2.1012 -0.5665 -1.0152 2.0450 -0.4614 -1.1969 1.9532 -0.3461 -1.3567 1.8294 -0.2255 -1.4884 1.6780 -0.1045 -1.5868 1.5048 0.0115 -1.6481 1.3159 0.1168 -1.6703 1.1184 0.2057 -1.6529 0.9193 0.2728 -1.5973 0.7257 0.3128 -1.5069 0.5445 0.3206 -1.3873 0.3811 0.2909 -1.2473 0.2384 0.2194 -1.0998 0.1154 0.1049 -0.9621 0.0077 -0.0474 -0.8508 -0.0852 -0.2264 -0.7696 -0.1573 -0.4213 -0.7051 -0.2114 -0.6215 -0.6389 -0.2617 -0.8173 -0.5583 -0.3244 -0.9988 -0.4564 -0.4089 -1.1553 -0.3314 -0.5153 -1.2782 -0.1872 -0.6395 -1.3626 -0.0301 -0.7755 -1.4056 0.1339 -0.9167 -1.4058 0.2991 -1.0567 -1.3631 0.4598 -1.1898 -1.2791 0.6097 -1.3107 -1.1571 0.7427 -1.4152 -1.0019 0.8534 -1.4995 -0.8197 0.9367 -1.5612 -0.6179 0.9888 -1.5983 -0.4046 1.0065 -1.6113 -0.1886 0.9865 -1.6046 0.0197 0.9250 -1.5886 0.2091 0.8198 -1.5796 0.3723 0.6766 -1.5907 0.5170 0.5144 -1.6164 0.6657 0.3576 -1.6313 0.8351 0.2223 -1.6107 1.0210 0.1118 -1.5457 1.2074 0.0212 -1.4382 1.3799 -0.0557 -1.2942 1.5284 -0.1222 -1.1205 1.6462 -0.1788 -0.9246 1.7285 -0.2244 -0.7143 1.7718 -0.2582 -0.4980 1.7741 -0.2793 -0.2843 1.7351 -0.2875 -0.0819 1.6562 -0.2832 0.1015 1.5407 -0.2666 0.2584 1.3932 -0.2375 0.3826 1.2199 -0.1954 0.4684 1.0279 -0.1405 0.5120 0.8253 -0.0752 0.5159 0.6199 -0.0039 0.4928 0.4150 0.0657 0.4621 0.2076 0.1242 0.4376 -0.0046 0.1660))
    ("7_4" 7 0.2102 (1.2640 -0.3637 -0.2387 1.4676 -0.4337 -0.1495 1.6857 -0.4553 -0.0701 1.9029 -0.4255 0.0092 2.1064 -0.3480 0.0926 2.2863 -0.2286 0.1807 2.4351 -0.0740 0.2720 2.5466 0.1086 0.3646 2.6161 0.3113 0.4565 2.6406 0.5257 0.5450 2.6189 0.7427 0.6274 2.5516 0.9535 0.7011 2.4415 1.1494 0.7636 2.2931 1.3224 0.8126 2.1122 1.4656 0.8464 1.9061 1.5732 0.8637 1.6829 1.6410 0.8641 1.4517 1.6661 0.8479 1.2214 1.6473 0.8162 1.0012 1.5848 0.7718 0.7997 1.4803 0.7183 0.6251 1.3372 0.6602 0.4842 1.1605 0.6025 0.3829 0.9571 0.5505 0.3247 0.7349 0.5105 0.3097 0.5030 0.4914 0.3344 0.2717 0.5048 0.3912 0.0523 0.5596 0.4725 -0.1492 0.6448 0.5669 -0.3417 0.7373 0.6568 -0.5422 0.8160 0.7255 -0.7594 0.8657 0.7637 -0.9890 0.8794 0.7690 -1.2210 0.8569 0.7422 -1.4457 0.8004 0.6846 -1.6540 0.7130 0.5969 -1.8379 0.5995 0.4806 -1.9897 0.4662 0.3394 -2.1032 0.3193 0.1808 -2.1739 0.1637 0.0133 -2.1993 0.0035 -0.1546 -2.1786 -0.1570 -0.3145 -2.1124 -0.3133 -0.4581 -2.0030 -0.4609 -0.5780 -1.8547 -0.5952 -0.6696 -1.6738 -0.7102 -0.7314 -1.4676 -0.7999 -0.7626 -1.2441 -0.8587 -0.7622 -1.0123 -0.8832 -0.7291 -0.7818 -0.8711 -0.6648 -0.5628 -0.8234 -0.5774 -0.3606 -0.7465 -0.4831 -0.1675 -0.6548 -0.4002 0.0333 -0.5694 -0.3411 0.2517 -0.5135 -0.3139 0.4827 -0.4990 -0.3260 0.7148 -0.5177 -0.3814 0.9378 -0.5573 -0.4800 1.1426 -0.6091 -0.6187 1.3211 -0.6662 -0.7919 1.4665 -0.7230 -0.9924 1.5738 -0.7748 -1.2121 1.6395 -0.8170 -1.4424 1.6616 -0.8462 -1.6741 1.6399 -0.8599 -1.8982 1.5754 -0.8571 -2.1056 1.4707 -0.8374 -2.2883 1.3303 -0.8014 -2.4388 1.1597 -0.7502 -2.5510 0.9656 -0.6861 -2.6205 0.7558 -0.6117 -2.6446 0.5390 -0.5293 -2.6224 0.3241 -0.4416 -2.5549 0.1201 -0.3510 -2.4450 -0.0643 -0.2599 -2.2973 -0.2212 -0.1709 -2.1179 -0.3435 -0.0857 -1.9146 -0.4244 -0.0053 -1.6970 -0.4579 0.0712 -1.4776 -0.4400 0.1479 -1.2719 -0.3729 0.2346 -1.0938 -0.2710 0.3453 -0.9490 -0.1601 0.4905 -0.8357 -0.0612 0.6687 -0.7428 0.0204 0.8668 -0.6473 0.0911 1.0678 -0.5264 0.1593 1.2553 -0.3708 0.2271 1.4152 -0.1837 0.2925 1.5379 0.0265 0.3529 1.6187 0.2507 0.4060 1.6548 0.4794 0.4505 1.6453 0.7035 0.4846 1.5906 0.9142 0.5053 1.4929 1.1019 0.5111 1.3547 1.2560 0.5059 1.1799 1.3681 0.5019 0.9756 1.4377 0.5168 0.7536 1.4789 0.5628 0.5286 1.5213 0.6315 0.3095 1.5881 0.6931 0.0946 1.6774 0.7160 -0.1195 1.7709 0.6864 -0.3310 1.8506 0.6067 -0.5350 1.9060 0.4853 -0.7262 1.9317 0.3309 -0.8990 1.9253 0.1514 -1.0477 1.8865 -0.0449 -1.1675 1.8157 -0.2493 -1.2546 1.7140 -0.4524 -1.3070 1.5833 -0.6448 -1.3244 1.4279 -0.8177 -1.3065 1.2550 -0.9650 -1.2536 1.0732 -1.0820 -1.1663 0.8910 -1.1648 -1.0466 0.7168 -1.2089 -0.8982 0.5577 -1.2115 -0.7277 0.4166 -1.1763 -0.5453 0.2856 -1.1193 -0.3605 0.1489 -1.0672 -0.1785 0.0000 -1.0468 -0.0001 -0.1487 -1.0700 0.1781 -0.2851 -1.1245 0.3596 -0.4163 -1.1830 0.5437 -0.5578 -1.2187 0.7258 -0.7165 -1.2156 0.8965 -0.8896 -1.1703 1.0460 -1.0702 -1.0861 1.1671 -1.2507 -0.9679 1.2554 -1.4231 -0.8201 1.3087 -1.5787 -0.6474 1.3265 -1.7097 -0.4553 1.3089 -1.8112 -0.2520 1.2565 -1.8811 -0.0470 1.1700 -1.9187 0.1501 1.0512 -1.9239 0.3303 0.9034 -1.8975 0.4851 0.7311 -1.8420 0.6064 0.5398 -1.7629 0.6855 0.3353 -1.6713 0.7143 0.1230 -1.5846 0.6904 -0.0921 -1.5211 0.6279 -0.3077 -1.4818 0.5585 -0.5272 -1.4430 0.5118 -0.7525 -1.3753 0.4957 -0.9750 -1.2649 0.4984 -1.1803 -1.1123 0.5024 -1.3564 -0.9258 0.4956 -1.4963 -0.7160 0.4741 -1.5957 -0.4924 0.4395 -1.6519 -0.2638 0.3950 -1.6628 -0.0392 0.3426 -1.6279 0.1719 0.2841 -1.5482 0.3603 0.2205 -1.4264 0.5175 0.1544 -1.2674 0.6403 0.0889 -1.0802 0.7376 0.0219 -0.8788 0.8316 -0.0553 -0.6795 0.9447 -0.1509 -0.4993 1.0881 -0.2607 -0.3517))
    ("7_5" 7 0.2170 (1.1483 0.8894 0.6641 1.3844 0.9543 0.6714 1.6235 1.0061 0.6640 1.8642 1.0331 0.6297 2.0991 1.0263 0.5622 2.3182 0.9836 0.4623 2.5119 0.9073 0.3340 2.6723 0.8019 0.1825 2.7929 0.6727 0.0135 2.8686 0.5256 -0.1666 2.8962 0.3668 -0.3506 2.8749 0.2020 -0.5300 2.8059 0.0359 -0.6956 2.6925 -0.1271 -0.8383 2.5397 -0.2818 -0.9502 2.3541 -0.4212 -1.0271 2.1431 -0.5376 -1.0685 1.9143 -0.6239 -1.0754 1.6765 -0.6743 -1.0492 1.4389 -0.6849 -0.9924 1.2112 -0.6522 -0.9095 1.0031 -0.5738 -0.8080 0.8231 -0.4497 -0.6987 0.6759 -0.2827 -0.5977 0.5596 -0.0804 -0.5252 0.4672 0.1443 -0.4973 0.3954 0.3781 -0.5062 0.3413 0.6161 -0.5273 0.2909 0.8552 -0.5439 0.2236 1.0905 -0.5511 0.1211 1.3125 -0.5478 -0.0229 1.5097 -0.5348 -0.2042 1.6723 -0.5129 -0.4143 1.7939 -0.4833 -0.6439 1.8699 -0.4472 -0.8834 1.8976 -0.4066 -1.1231 1.8761 -0.3631 -1.3529 1.8062 -0.3169 -1.5625 1.6910 -0.2664 -1.7428 1.5350 -0.2119 -1.8863 1.3447 -0.1574 -1.9883 1.1275 -0.1100 -2.0451 0.8920 -0.0772 -2.0546 0.6479 -0.0678 -2.0193 0.4074 -0.0926 -1.9527 0.1826 -0.1620 -1.8811 -0.0229 -0.2738 -1.8283 -0.2229 -0.4047 -1.7942 -0.4364 -0.5194 -1.7564 -0.6666 -0.5927 -1.6898 -0.9001 -0.6209 -1.5818 -1.1192 -0.6132 -1.4340 -1.3111 -0.5801 -1.2542 -1.4682 -0.5275 -1.0513 -1.5852 -0.4571 -0.8343 -1.6578 -0.3708 -0.6116 -1.6821 -0.2727 -0.3920 -1.6564 -0.1684 -0.1840 -1.5829 -0.0627 0.0070 -1.4707 0.0414 0.1836 -1.3347 0.1427 0.3536 -1.1886 0.2416 0.5207 -1.0387 0.3396 0.6813 -0.8854 0.4429 0.8268 -0.7305 0.5645 0.9466 -0.5820 0.7175 1.0293 -0.4459 0.9030 1.0650 -0.3180 1.1083 1.0500 -0.1880 1.3149 0.9867 -0.0472 1.5044 0.8813 0.1063 1.6628 0.7404 0.2671 1.7814 0.5718 0.4280 1.8553 0.3848 0.5832 1.8820 0.1893 0.7286 1.8609 -0.0057 0.8599 1.7934 -0.1936 0.9715 1.6835 -0.3688 1.0573 1.5361 -0.5257 1.1121 1.3567 -0.6580 1.1321 1.1520 -0.7593 1.1144 0.9302 -0.8241 1.0589 0.7011 -0.8523 0.9726 0.4739 -0.8541 0.8725 0.2503 -0.8508 0.7822 0.0228 -0.8656 0.7221 -0.2139 -0.9147 0.6999 -0.4523 -1.0087 0.7057 -0.6778 -1.1505 0.7205 -0.8764 -1.3333 0.7275 -1.0386 -1.5453 0.7158 -1.1598 -1.7741 0.6804 -1.2383 -2.0083 0.6195 -1.2733 -2.2371 0.5334 -1.2654 -2.4503 0.4243 -1.2164 -2.6389 0.2953 -1.1291 -2.7946 0.1507 -1.0080 -2.9108 -0.0037 -0.8583 -2.9827 -0.1619 -0.6862 -3.0072 -0.3175 -0.4991 -2.9832 -0.4643 -0.3051 -2.9117 -0.5968 -0.1124 -2.7955 -0.7098 0.0708 -2.6394 -0.7993 0.2364 -2.4496 -0.8624 0.3770 -2.2334 -0.8980 0.4856 -1.9994 -0.9063 0.5562 -1.7572 -0.8886 0.5846 -1.5168 -0.8467 0.5689 -1.2883 -0.7840 0.5084 -1.0811 -0.7066 0.4043 -0.9032 -0.6241 0.2583 -0.7618 -0.5502 0.0731 -0.6627 -0.4995 -0.1445 -0.6044 -0.4700 -0.3803 -0.5702 -0.4411 -0.6211 -0.5296 -0.3953 -0.8581 -0.4566 -0.3285 -1.0817 -0.3412 -0.2462 -1.2810 -0.1871 -0.1550 -1.4474 -0.0023 -0.0584 -1.5753 0.2042 0.0419 -1.6595 0.4238 0.1430 -1.6959 0.6473 0.2412 -1.6817 0.8648 0.3322 -1.6168 1.0669 0.4115 -1.5042 1.2460 0.4734 -1.3497 1.3970 0.5113 -1.1612 1.5163 0.5177 -0.9479 1.6024 0.4842 -0.7216 1.6597 0.4023 -0.4986 1.7054 0.2706 -0.2977 1.7648 0.1019 -0.1310 1.8504 -0.0855 0.0010 1.9492 -0.2816 0.1094 2.0347 -0.4851 0.2154 2.0842 -0.6921 0.3358 2.0865 -0.8932 0.4749 2.0405 -1.0783 0.6278 1.9497 -1.2397 0.7875 1.8189 -1.3711 0.9470 1.6539 -1.4674 1.0996 1.4615 -1.5246 1.2392 1.2493 -1.5403 1.3599 1.0264 -1.5137 1.4567 0.8018 -1.4461 1.5259 0.5846 -1.3405 1.5643 0.3827 -1.2026 1.5688 0.2036 -1.0391 1.5374 0.0551 -0.8567 1.4707 -0.0551 -0.6610 1.3740 -0.1209 -0.4578 1.2549 -0.1390 -0.2543 1.1205 -0.1080 -0.0575 0.9787 -0.0272 0.1305 0.8450 0.1020 0.3108 0.7426 0.2701 0.4781 0.6836 0.4671 0.6207 0.6568 0.6850 0.7317 0.6491 0.9144 0.8172 0.6537))
    ("7_6" 7 0.2406 (2.0093 1.8009 -0.2080 2.0405 1.6086 -0.0173 2.0349 1.3881 0.1428 1.9920 1.1488 0.2660 1.9119 0.9012 0.3469 1.7968 0.6566 0.3813 1.6527 0.4254 0.3702 1.4906 0.2107 0.3248 1.3242 0.0024 0.2656 1.1695 -0.2161 0.2131 1.0458 -0.4570 0.1817 0.9679 -0.7181 0.1795 0.9293 -0.9845 0.2210 0.9049 -1.2367 0.3210 0.8694 -1.4575 0.4766 0.8080 -1.6368 0.6722 0.7162 -1.7703 0.8913 0.5953 -1.8562 1.1200 0.4484 -1.8940 1.3465 0.2785 -1.8841 1.5594 0.0886 -1.8278 1.7465 -0.1156 -1.7283 1.8970 -0.3256 -1.5911 2.0037 -0.5313 -1.4227 2.0637 -0.7227 -1.2291 2.0774 -0.8903 -1.0164 2.0460 -1.0259 -0.7924 1.9707 -1.1224 -0.5664 1.8530 -1.1752 -0.3493 1.6969 -1.1876 -0.1488 1.5124 -1.1766 0.0392 1.3148 -1.1684 0.2332 1.1230 -1.1773 0.4499 0.9576 -1.1852 0.6914 0.8315 -1.1572 0.9461 0.7384 -1.0754 1.1939 0.6598 -0.9401 1.4153 0.5769 -0.7607 1.5952 0.4786 -0.5502 1.7235 0.3626 -0.3221 1.7957 0.2323 -0.0883 1.8107 0.0930 0.1405 1.7683 -0.0488 0.3556 1.6702 -0.1844 0.5505 1.5241 -0.3070 0.7261 1.3478 -0.4190 0.8950 1.1673 -0.5350 1.0702 1.0105 -0.6731 1.2440 0.8911 -0.8458 1.3888 0.7982 -1.0571 1.4831 0.7099 -1.2970 1.5217 0.6101 -1.5477 1.5069 0.4907 -1.7922 1.4433 0.3476 -2.0152 1.3364 0.1816 -2.2029 1.1933 -0.0014 -2.3453 1.0212 -0.1917 -2.4372 0.8270 -0.3788 -2.4774 0.6173 -0.5527 -2.4676 0.3993 -0.7057 -2.4099 0.1808 -0.8318 -2.3066 -0.0295 -0.9254 -2.1606 -0.2222 -0.9820 -1.9764 -0.3883 -0.9985 -1.7610 -0.5210 -0.9758 -1.5239 -0.6216 -0.9216 -1.2762 -0.7040 -0.8486 -1.0264 -0.7900 -0.7666 -0.7806 -0.9027 -0.6797 -0.5479 -1.0584 -0.5924 -0.3421 -1.2580 -0.5147 -0.1736 -1.4872 -0.4531 -0.0390 -1.7261 -0.3988 0.0816 -1.9550 -0.3329 0.2146 -2.1551 -0.2420 0.3758 -2.3119 -0.1238 0.5647 -2.4182 0.0170 0.7724 -2.4713 0.1741 0.9887 -2.4701 0.3409 1.2043 -2.4145 0.5101 1.4106 -2.3062 0.6730 1.6004 -2.1489 0.8207 1.7668 -1.9488 0.9456 1.9033 -1.7149 1.0438 2.0032 -1.4579 1.1138 2.0609 -1.1888 1.1554 2.0729 -0.9188 1.1681 2.0382 -0.6589 1.1518 1.9576 -0.4203 1.1079 1.8334 -0.2132 1.0400 1.6698 -0.0469 0.9533 1.4721 0.0706 0.8537 1.2473 0.1336 0.7476 1.0043 0.1399 0.6417 0.7533 0.0905 0.5469 0.5026 -0.0095 0.4840 0.2572 -0.1486 0.4782 0.0233 -0.3100 0.5297 -0.1903 -0.4867 0.6033 -0.3849 -0.6773 0.6560 -0.5727 -0.8766 0.6579 -0.7586 -1.0786 0.6011 -0.9323 -1.2788 0.4914 -1.0812 -1.4715 0.3369 -1.1964 -1.6496 0.1452 -1.2727 -1.8049 -0.0760 -1.3079 -1.9292 -0.3185 -1.3021 -2.0157 -0.5730 -1.2569 -2.0613 -0.8285 -1.1738 -2.0665 -1.0732 -1.0539 -2.0340 -1.2956 -0.8997 -1.9658 -1.4859 -0.7170 -1.8638 -1.6367 -0.5141 -1.7311 -1.7424 -0.3008 -1.5723 -1.7991 -0.0866 -1.3935 -1.8045 0.1190 -1.2020 -1.7577 0.3072 -1.0061 -1.6589 0.4688 -0.8156 -1.5118 0.5965 -0.6386 -1.3271 0.6913 -0.4748 -1.1235 0.7702 -0.3135 -0.9242 0.8633 -0.1429 -0.7550 0.9920 0.0454 -0.6369 1.1495 0.2602 -0.5749 1.3051 0.5025 -0.5611 1.4288 0.7638 -0.5827 1.5027 1.0321 -0.6267 1.5202 1.2958 -0.6833 1.4807 1.5440 -0.7455 1.3870 1.7673 -0.8081 1.2437 1.9572 -0.8662 1.0570 2.1069 -0.9142 0.8344 2.2104 -0.9464 0.5843 2.2635 -0.9593 0.3173 2.2637 -0.9517 0.0449 2.2112 -0.9256 -0.2213 2.1077 -0.8852 -0.4702 1.9569 -0.8356 -0.6917 1.7637 -0.7806 -0.8758 1.5360 -0.7212 -1.0132 1.2865 -0.6517 -1.0980 1.0331 -0.5582 -1.1359 0.7940 -0.4281 -1.1518 0.5803 -0.2618 -1.1833 0.4038 -0.0684 -1.2579 0.2781 0.1437 -1.3736 0.2072 0.3729 -1.5030 0.1897 0.6179 -1.6209 0.2243 0.8721 -1.7129 0.3069 1.1252 -1.7711 0.4307 1.3671 -1.7909 0.5879 1.5887 -1.7700 0.7700 1.7819 -1.7083 0.9679 1.9398 -1.6072 1.1715 2.0573 -1.4693 1.3701 2.1309 -1.2977 1.5532 2.1583 -1.0977 1.7125 2.1382 -0.8775 1.8433 2.0705 -0.6482 1.9429 1.9568 -0.4214))
    ("7_7" 7 0.2362 (0.2834 0.6198 0.4782 0.1791 0.3743 0.4547 0.0740 0.1288 0.4693 -0.0207 -0.1097 0.5438 -0.0812 -0.3367 0.6712 -0.0921 -0.5530 0.8281 -0.0480 -0.7566 0.9956 0.0498 -0.9424 1.1611 0.1969 -1.1044 1.3149 0.3865 -1.2371 1.4490 0.6103 -1.3359 1.5568 0.8591 -1.3978 1.6330 1.1224 -1.4212 1.6736 1.3894 -1.4068 1.6755 1.6493 -1.3571 1.6366 1.8910 -1.2755 1.5565 2.1043 -1.1657 1.4383 2.2804 -1.0310 1.2888 2.4121 -0.8753 1.1157 2.4940 -0.7043 0.9271 2.5227 -0.5246 0.7311 2.4969 -0.3437 0.5359 2.4169 -0.1695 0.3495 2.2845 -0.0102 0.1804 2.1051 0.1260 0.0363 1.8908 0.2350 -0.0812 1.6601 0.3237 -0.1845 1.4337 0.4101 -0.2982 1.2332 0.5122 -0.4428 1.0762 0.6370 -0.6196 0.9606 0.7781 -0.8155 0.8603 0.9215 -1.0184 0.7409 1.0527 -1.2188 0.5820 1.1590 -1.4058 0.3828 1.2325 -1.5682 0.1526 1.2708 -1.6988 -0.0977 1.2751 -1.7931 -0.3580 1.2470 -1.8475 -0.6184 1.1872 -1.8590 -0.8677 1.0959 -1.8267 -1.0942 0.9747 -1.7525 -1.2872 0.8274 -1.6404 -1.4378 0.6598 -1.4964 -1.5397 0.4792 -1.3276 -1.5887 0.2933 -1.1417 -1.5828 0.1116 -0.9457 -1.5257 -0.0550 -0.7443 -1.4350 -0.1974 -0.5365 -1.3444 -0.3182 -0.3154 -1.2918 -0.4287 -0.0777 -1.2988 -0.5269 0.1708 -1.3580 -0.5940 0.4227 -1.4498 -0.6131 0.6731 -1.5584 -0.5768 0.9147 -1.6717 -0.4852 1.1389 -1.7799 -0.3428 1.3377 -1.8755 -0.1568 1.5044 -1.9525 0.0643 1.6335 -2.0061 0.3112 1.7213 -2.0316 0.5737 1.7660 -2.0242 0.8410 1.7674 -1.9813 1.1018 1.7267 -1.9043 1.3446 1.6455 -1.7987 1.5595 1.5264 -1.6721 1.7379 1.3725 -1.5320 1.8728 1.1889 -1.3852 1.9589 0.9826 -1.2375 1.9925 0.7623 -1.0942 1.9717 0.5374 -0.9608 1.8967 0.3182 -0.8428 1.7700 0.1143 -0.7439 1.5996 -0.0666 -0.6620 1.3992 -0.2241 -0.5888 1.1836 -0.3652 -0.5154 0.9624 -0.4973 -0.4381 0.7412 -0.6270 -0.3647 0.5260 -0.7686 -0.3141 0.3264 -0.9393 -0.2953 0.1439 -1.1343 -0.2922 -0.0395 -1.3295 -0.2786 -0.2428 -1.5030 -0.2373 -0.4693 -1.6389 -0.1649 -0.7106 -1.7285 -0.0672 -0.9563 -1.7685 0.0478 -1.1975 -1.7575 0.1741 -1.4247 -1.6948 0.3088 -1.6264 -1.5824 0.4508 -1.7914 -1.4271 0.5979 -1.9110 -1.2385 0.7464 -1.9800 -1.0271 0.8906 -1.9969 -0.8024 1.0228 -1.9624 -0.5725 1.1354 -1.8780 -0.3451 1.2220 -1.7463 -0.1291 1.2772 -1.5716 0.0656 1.2985 -1.3619 0.2302 1.2903 -1.1307 0.3648 1.2656 -0.8937 0.4873 1.2406 -0.6666 0.6268 1.2190 -0.4657 0.8021 1.1807 -0.2997 1.0083 1.0994 -0.1625 1.2230 0.9653 -0.0411 1.4197 0.7841 0.0737 1.5794 0.5683 0.1850 1.6913 0.3304 0.2918 1.7503 0.0825 0.3919 1.7543 -0.1635 0.4832 1.7026 -0.3957 0.5621 1.5963 -0.6044 0.6236 1.4408 -0.7864 0.6643 1.2488 -0.9539 0.6858 1.0409 -1.1323 0.6966 0.8416 -1.3409 0.7030 0.6744 -1.5775 0.6911 0.5502 -1.8232 0.6346 0.4614 -2.0551 0.5224 0.3900 -2.2565 0.3606 0.3213 -2.4178 0.1604 0.2475 -2.5317 -0.0669 0.1645 -2.5921 -0.3097 0.0705 -2.5958 -0.5564 -0.0326 -2.5428 -0.7951 -0.1408 -2.4367 -1.0151 -0.2497 -2.2839 -1.2082 -0.3542 -2.0916 -1.3683 -0.4485 -1.8671 -1.4904 -0.5273 -1.6183 -1.5694 -0.5857 -1.3550 -1.6014 -0.6200 -1.0883 -1.5838 -0.6274 -0.8302 -1.5170 -0.6072 -0.5897 -1.4080 -0.5641 -0.3653 -1.2712 -0.5121 -0.1449 -1.1241 -0.4737 0.0812 -0.9812 -0.4726 0.3117 -0.8559 -0.5239 0.5385 -0.7626 -0.6302 0.7543 -0.7051 -0.7775 0.9597 -0.6629 -0.9442 1.1615 -0.6025 -1.1094 1.3624 -0.5013 -1.2541 1.5565 -0.3545 -1.3648 1.7354 -0.1688 -1.4355 1.8916 0.0464 -1.4643 2.0192 0.2810 -1.4509 2.1140 0.5248 -1.3954 2.1732 0.7672 -1.2991 2.1940 0.9980 -1.1656 2.1730 1.2084 -1.0020 2.1089 1.3913 -0.8177 2.0043 1.5397 -0.6213 1.8645 1.6471 -0.4202 1.6961 1.7084 -0.2217 1.5068 1.7205 -0.0333 1.3046 1.6827 0.1376 1.0979 1.5965 0.2839 0.8954 1.4651 0.3988 0.7057 1.2933 0.4763 0.5379 1.0882 0.5117 0.3983 0.8601 0.5070))
    ("8_1" 8 0.2013 (0.0118 2.1419 1.0664 0.1102 1.9926 1.2358 0.2241 1.8143 1.3619 0.3482 1.6158 1.4386 0.4761 1.4066 1.4623 0.6018 1.1970 1.4317 0.7192 0.9972 1.3482 0.8226 0.8173 1.2155 0.9061 0.6669 1.0393 0.9633 0.5527 0.8287 0.9902 0.4734 0.5969 0.9904 0.4146 0.3573 0.9763 0.3536 0.1186 0.9690 0.2708 -0.1136 0.9936 0.1595 -0.3320 1.0591 0.0183 -0.5228 1.1479 -0.1579 -0.6700 1.2322 -0.3682 -0.7663 1.2901 -0.6028 -0.8134 1.3095 -0.8482 -0.8175 1.2862 -1.0913 -0.7850 1.2197 -1.3198 -0.7217 1.1124 -1.5233 -0.6335 0.9676 -1.6917 -0.5271 0.7891 -1.8160 -0.4116 0.5816 -1.8886 -0.3008 0.3518 -1.9084 -0.2148 0.1098 -1.8898 -0.1732 -0.1355 -1.8646 -0.1764 -0.3816 -1.8606 -0.1935 -0.6273 -1.8753 -0.1819 -0.8649 -1.8817 -0.1177 -1.0825 -1.8541 -0.0060 -1.2709 -1.7821 0.1352 -1.4243 -1.6659 0.2889 -1.5384 -1.5107 0.4425 -1.6099 -1.3235 0.5858 -1.6367 -1.1126 0.7100 -1.6183 -0.8865 0.8059 -1.5576 -0.6547 0.8626 -1.4642 -0.4270 0.8678 -1.3586 -0.2112 0.8138 -1.2681 -0.0063 0.7109 -1.2044 0.2005 0.5925 -1.1485 0.4202 0.4954 -1.0656 0.6445 0.4369 -0.9338 0.8507 0.4107 -0.7530 1.0174 0.4016 -0.5357 1.1332 0.3977 -0.2989 1.2015 0.3935 -0.0561 1.2457 0.3868 0.1837 1.3020 0.3756 0.4091 1.3992 0.3553 0.6059 1.5413 0.3137 0.7650 1.7112 0.2337 0.8850 1.8850 0.1071 0.9688 2.0418 -0.0632 1.0214 2.1675 -0.2684 1.0476 2.2518 -0.4984 1.0516 2.2878 -0.7420 1.0360 2.2718 -0.9873 1.0012 2.2055 -1.2219 0.9460 2.0940 -1.4345 0.8698 1.9444 -1.6148 0.7747 1.7649 -1.7541 0.6646 1.5644 -1.8455 0.5449 1.3527 -1.8846 0.4214 1.1402 -1.8696 0.3000 0.9371 -1.8010 0.1875 0.7534 -1.6816 0.0902 0.5985 -1.5167 0.0126 0.4796 -1.3154 -0.0452 0.3961 -1.0907 -0.0888 0.3372 -0.8551 -0.1236 0.2876 -0.6158 -0.1467 0.2382 -0.3751 -0.1481 0.1879 -0.1336 -0.1253 0.1450 0.1083 -0.0941 0.1256 0.3522 -0.0815 0.1457 0.5973 -0.1098 0.2091 0.8335 -0.1879 0.3031 1.0472 -0.3141 0.4100 1.2297 -0.4825 0.5155 1.3751 -0.6851 0.6098 1.4786 -0.9121 0.6859 1.5368 -1.1525 0.7385 1.5477 -1.3948 0.7639 1.5115 -1.6273 0.7601 1.4304 -1.8389 0.7266 1.3089 -2.0195 0.6641 1.1534 -2.1604 0.5748 0.9721 -2.2548 0.4623 0.7744 -2.2984 0.3317 0.5701 -2.2891 0.1889 0.3697 -2.2277 0.0401 0.1832 -2.1173 -0.1084 0.0206 -1.9638 -0.2503 -0.1096 -1.7750 -0.3804 -0.1996 -1.5612 -0.4947 -0.2430 -1.3346 -0.5908 -0.2344 -1.1105 -0.6696 -0.1696 -0.9072 -0.7369 -0.0484 -0.7415 -0.8052 0.1205 -0.6209 -0.8929 0.3166 -0.5422 -1.0181 0.5134 -0.4962 -1.1883 0.6853 -0.4706 -1.3966 0.8139 -0.4547 -1.6302 0.8904 -0.4414 -1.8752 0.9116 -0.4268 -2.1187 0.8777 -0.4087 -2.3485 0.7910 -0.3861 -2.5534 0.6561 -0.3587 -2.7233 0.4798 -0.3268 -2.8500 0.2710 -0.2910 -2.9272 0.0399 -0.2522 -2.9512 -0.2022 -0.2113 -2.9207 -0.4432 -0.1691 -2.8373 -0.6711 -0.1264 -2.7053 -0.8745 -0.0846 -2.5311 -1.0436 -0.0452 -2.3234 -1.1701 -0.0089 -2.0924 -1.2475 0.0237 -1.8495 -1.2719 0.0532 -1.6068 -1.2419 0.0810 -1.3767 -1.1584 0.1101 -1.1719 -1.0248 0.1459 -1.0048 -0.8475 0.1967 -0.8867 -0.6376 0.2728 -0.8230 -0.4123 0.3838 -0.8059 -0.1931 0.5371 -0.8139 -0.0006 0.7331 -0.8204 0.1481 0.9587 -0.8036 0.2450 1.1947 -0.7516 0.2925 1.4238 -0.6615 0.2965 1.6328 -0.5354 0.2633 1.8105 -0.3776 0.1985 1.9478 -0.1939 0.1087 2.0370 0.0086 0.0005 2.0734 0.2209 -0.1191 2.0549 0.4329 -0.2431 1.9830 0.6343 -0.3653 1.8610 0.8145 -0.4805 1.6943 0.9631 -0.5845 1.4909 1.0708 -0.6721 1.2624 1.1363 -0.7371 1.0218 1.1755 -0.7746 0.7798 1.2211 -0.7874 0.5478 1.3041 -0.7843 0.3403 1.4351 -0.7647 0.1675 1.6030 -0.7138 0.0329 1.7863 -0.6194 -0.0642 1.9641 -0.4795 -0.1272 2.1201 -0.2996 -0.1607 2.2418 -0.0881 -0.1694 2.3197 0.1454 -0.1565 2.3478 0.3897 -0.1227 2.3251 0.6327 -0.0666 2.2548 0.8620))
    ("8_2" 8 0.1999 (1.8624 -0.2693 -1.4839 2.0195 -0.3835 -1.3333 2.1469 -0.4748 -1.1439 2.2363 -0.5408 -0.9246 2.2808 -0.5810 -0.6863 2.2769 -0.5944 -0.4409 2.2264 -0.5793 -0.2008 2.1341 -0.5341 0.0225 2.0051 -0.4593 0.2179 1.8449 -0.3578 0.3742 1.6608 -0.2358 0.4821 1.4628 -0.1028 0.5422 1.2599 0.0332 0.5739 1.0590 0.1701 0.6125 0.8725 0.3120 0.6872 0.7174 0.4689 0.7958 0.5906 0.6448 0.9124 0.4644 0.8296 1.0150 0.3108 1.0048 1.0936 0.1204 1.1519 1.1439 -0.0997 1.2591 1.1649 -0.3371 1.3224 1.1559 -0.5789 1.3408 1.1162 -0.8131 1.3138 1.0465 -1.0278 1.2408 0.9517 -1.2123 1.1213 0.8420 -1.3582 0.9560 0.7335 -1.4635 0.7512 0.6479 -1.5409 0.5220 0.6041 -1.6182 0.2883 0.5976 -1.7163 0.0626 0.5938 -1.8267 -0.1530 0.5521 -1.9210 -0.3587 0.4565 -1.9752 -0.5531 0.3163 -1.9787 -0.7335 0.1495 -1.9297 -0.8957 -0.0286 -1.8309 -1.0345 -0.2058 -1.6872 -1.1446 -0.3721 -1.5048 -1.2216 -0.5177 -1.2910 -1.2635 -0.6314 -1.0554 -1.2733 -0.7003 -0.8102 -1.2629 -0.7125 -0.5682 -1.2544 -0.6697 -0.3327 -1.2669 -0.5992 -0.0950 -1.2956 -0.5422 0.1497 -1.3111 -0.5231 0.3933 -1.2821 -0.5367 0.6214 -1.1950 -0.5636 0.8205 -1.0531 -0.5868 0.9811 -0.8673 -0.5970 1.1002 -0.6522 -0.5918 1.1897 -0.4234 -0.5745 1.2778 -0.1943 -0.5546 1.3886 0.0253 -0.5471 1.5145 0.2356 -0.5688 1.6226 0.4493 -0.6248 1.6843 0.6739 -0.7032 1.6885 0.9046 -0.7877 1.6357 1.1315 -0.8661 1.5297 1.3442 -0.9286 1.3773 1.5333 -0.9662 1.1887 1.6908 -0.9724 0.9764 1.8113 -0.9439 0.7523 1.8906 -0.8813 0.5271 1.9254 -0.7891 0.3101 1.9131 -0.6743 0.1103 1.8526 -0.5444 -0.0628 1.7450 -0.4071 -0.2001 1.5937 -0.2704 -0.2943 1.4065 -0.1421 -0.3458 1.1959 -0.0257 -0.3669 0.9768 0.0846 -0.3776 0.7627 0.2057 -0.3927 0.5687 0.3561 -0.4199 0.4111 0.5427 -0.4664 0.3012 0.7575 -0.5436 0.2411 0.9829 -0.6602 0.2243 1.1985 -0.8169 0.2407 1.3871 -1.0082 0.2804 1.5362 -1.2252 0.3352 1.6378 -1.4577 0.3982 1.6868 -1.6946 0.4632 1.6813 -1.9248 0.5255 1.6217 -2.1374 0.5805 1.5112 -2.3222 0.6241 1.3551 -2.4705 0.6535 1.1612 -2.5749 0.6664 0.9391 -2.6305 0.6617 0.6997 -2.6348 0.6385 0.4551 -2.5882 0.5969 0.2173 -2.4934 0.5383 -0.0017 -2.3552 0.4646 -0.1913 -2.1812 0.3784 -0.3419 -1.9804 0.2820 -0.4459 -1.7638 0.1781 -0.4978 -1.5436 0.0689 -0.4941 -1.3343 -0.0450 -0.4341 -1.1521 -0.1649 -0.3211 -1.0126 -0.2955 -0.1667 -0.9238 -0.4447 0.0073 -0.8800 -0.6219 0.1719 -0.8662 -0.8311 0.3000 -0.8649 -1.0653 0.3744 -0.8620 -1.3105 0.3900 -0.8494 -1.5525 0.3491 -0.8229 -1.7787 0.2566 -0.7805 -1.9778 0.1189 -0.7221 -2.1403 -0.0561 -0.6488 -2.2584 -0.2588 -0.5628 -2.3263 -0.4788 -0.4678 -2.3407 -0.7051 -0.3684 -2.3008 -0.9263 -0.2698 -2.2088 -1.1318 -0.1767 -2.0691 -1.3114 -0.0932 -1.8888 -1.4561 -0.0223 -1.6768 -1.5584 0.0343 -1.4438 -1.6125 0.0763 -1.2017 -1.6145 0.1039 -0.9628 -1.5633 0.1177 -0.7398 -1.4610 0.1188 -0.5442 -1.3121 0.1110 -0.3865 -1.1237 0.1021 -0.2753 -0.9048 0.1027 -0.2173 -0.6660 0.1214 -0.2171 -0.4210 0.1557 -0.2736 -0.1843 0.1929 -0.3739 0.0373 0.2288 -0.4922 0.2504 0.2753 -0.5982 0.4676 0.3459 -0.6676 0.6926 0.4444 -0.6883 0.9168 0.5659 -0.6581 1.1283 0.7028 -0.5797 1.3168 0.8482 -0.4580 1.4732 0.9964 -0.2999 1.5894 1.1427 -0.1147 1.6579 1.2824 0.0868 1.6739 1.4087 0.2944 1.6364 1.5131 0.4990 1.5489 1.5874 0.6932 1.4179 1.6250 0.8698 1.2511 1.6211 1.0222 1.0582 1.5731 1.1439 0.8501 1.4821 1.2292 0.6384 1.3529 1.2721 0.4338 1.1952 1.2674 0.2454 1.0248 1.2132 0.0765 0.8629 1.1171 -0.0819 0.7273 1.0015 -0.2515 0.6296 0.8963 -0.4509 0.5840 0.8136 -0.6777 0.5971 0.7399 -0.9117 0.6645 0.6555 -1.1325 0.7775 0.5524 -1.3249 0.9267 0.4316 -1.4784 1.1022 0.2969 -1.5853 1.2937 0.1530 -1.6405 1.4908 0.0061 -1.6415 1.6833 -0.1371 -1.5883))
    ("8_3" 8 0.2075 (0.9027 1.5209 0.9204 0.8361 1.7051 0.7580 0.7623 1.8460 0.5595 0.6824 1.9365 0.3355 0.5989 1.9722 0.0978 0.5149 1.9512 -0.1415 0.4338 1.8751 -0.3703 0.3596 1.7474 -0.5775 0.2967 1.5745 -0.7533 0.2497 1.3643 -0.8887 0.2226 1.1271 -0.9764 0.2164 0.8753 -1.0128 0.2249 0.6208 -1.0056 0.2344 0.3677 -0.9762 0.2304 0.1139 -0.9535 0.2104 -0.1395 -0.9668 0.1817 -0.3828 -1.0351 0.1377 -0.6005 -1.1589 0.0640 -0.7808 -1.3224 -0.0484 -0.9179 -1.5048 -0.2001 -1.0098 -1.6872 -0.3863 -1.0570 -1.8540 -0.5989 -1.0611 -1.9936 -0.8285 -1.0245 -2.0972 -1.0643 -0.9512 -2.1582 -1.2956 -0.8461 -2.1729 -1.5114 -0.7153 -2.1401 -1.7014 -0.5655 -2.0613 -1.8564 -0.4042 -1.9402 -1.9691 -0.2402 -1.7816 -2.0344 -0.0842 -1.5915 -2.0502 0.0505 -1.3764 -2.0199 0.1481 -1.1435 -1.9580 0.1935 -0.9010 -1.8905 0.1869 -0.6555 -1.8402 0.1565 -0.4075 -1.8036 0.1462 -0.1557 -1.7535 0.1825 0.0911 -1.6653 0.2620 0.3160 -1.5311 0.3661 0.5052 -1.3547 0.4774 0.6509 -1.1455 0.5843 0.7485 -0.9141 0.6793 0.7952 -0.6723 0.7580 0.7886 -0.4324 0.8170 0.7277 -0.2068 0.8536 0.6158 -0.0006 0.8662 0.4668 0.1961 0.8575 0.3049 0.4026 0.8399 0.1567 0.6291 0.8377 0.0407 0.8698 0.8726 -0.0338 1.1137 0.9415 -0.0550 1.3513 1.0234 -0.0158 1.5744 1.0966 0.0819 1.7756 1.1459 0.2295 1.9480 1.1621 0.4159 2.0858 1.1408 0.6287 2.1841 1.0811 0.8557 2.2397 0.9844 1.0844 2.2507 0.8548 1.3031 2.2173 0.6983 1.5009 2.1413 0.5222 1.6681 2.0267 0.3345 1.7961 1.8800 0.1433 1.8776 1.7104 -0.0442 1.9062 1.5306 -0.2217 1.8768 1.3585 -0.3862 1.7874 1.2153 -0.5402 1.6443 1.1135 -0.6945 1.4692 1.0370 -0.8617 1.2927 0.9464 -1.0390 1.1337 0.8120 -1.2021 0.9921 0.6335 -1.3239 0.8582 0.4276 -1.3895 0.7240 0.2129 -1.3953 0.5877 0.0044 -1.3431 0.4516 -0.1861 -1.2369 0.3206 -0.3490 -1.0821 0.2012 -0.4757 -0.8858 0.1004 -0.5606 -0.6591 0.0219 -0.6058 -0.4163 -0.0403 -0.6257 -0.1701 -0.1033 -0.6427 0.0725 -0.1798 -0.6776 0.3113 -0.2617 -0.7475 0.5480 -0.3239 -0.8635 0.7729 -0.3480 -1.0255 0.9688 -0.3389 -1.2261 1.1227 -0.3108 -1.4556 1.2267 -0.2754 -1.7027 1.2761 -0.2404 -1.9553 1.2693 -0.2108 -2.2012 1.2072 -0.1903 -2.4285 1.0931 -0.1816 -2.6263 0.9332 -0.1866 -2.7852 0.7354 -0.2060 -2.8974 0.5095 -0.2396 -2.9577 0.2668 -0.2863 -2.9628 0.0190 -0.3441 -2.9128 -0.2215 -0.4105 -2.8101 -0.4428 -0.4829 -2.6602 -0.6339 -0.5585 -2.4704 -0.7852 -0.6350 -2.2505 -0.8889 -0.7100 -2.0118 -0.9394 -0.7820 -1.7667 -0.9329 -0.8500 -1.5297 -0.8676 -0.9154 -1.3174 -0.7451 -0.9831 -1.1456 -0.5758 -1.0636 -1.0189 -0.3831 -1.1713 -0.9190 -0.1993 -1.3164 -0.8119 -0.0526 -1.4945 -0.6701 0.0439 -1.6822 -0.4865 0.0939 -1.8508 -0.2686 0.1074 -1.9814 -0.0283 0.0943 -2.0640 0.2223 0.0622 -2.0935 0.4715 0.0174 -2.0677 0.7070 -0.0354 -1.9873 0.9176 -0.0919 -1.8561 1.0930 -0.1484 -1.6807 1.2250 -0.2013 -1.4697 1.3070 -0.2481 -1.2334 1.3347 -0.2870 -0.9835 1.3058 -0.3175 -0.7326 1.2207 -0.3391 -0.4938 1.0859 -0.3507 -0.2782 0.9175 -0.3503 -0.0870 0.7380 -0.3347 0.0933 0.5661 -0.3030 0.2788 0.4073 -0.2666 0.4749 0.2567 -0.2534 0.6799 0.1179 -0.2912 0.8896 0.0076 -0.3842 1.0991 -0.0592 -0.5197 1.3038 -0.0745 -0.6822 1.4989 -0.0362 -0.8583 1.6785 0.0546 -1.0361 1.8362 0.1938 -1.2051 1.9658 0.3748 -1.3557 2.0623 0.5889 -1.4794 2.1223 0.8260 -1.5694 2.1435 1.0745 -1.6209 2.1256 1.3225 -1.6311 2.0695 1.5578 -1.5992 1.9781 1.7690 -1.5265 1.8561 1.9457 -1.4164 1.7100 2.0797 -1.2736 1.5474 2.1645 -1.1043 1.3775 2.1965 -0.9157 1.2097 2.1744 -0.7159 1.0537 2.0995 -0.5130 0.9196 1.9760 -0.3150 0.8185 1.8126 -0.1283 0.7631 1.6261 0.0446 0.7654 1.4425 0.2096 0.8272 1.2867 0.3836 0.9286 1.1701 0.5852 1.0310 1.0869 0.8170 1.0944 1.0224 1.0629 1.0969 0.9635 1.3028 1.0364))
    ("8_4" 8 0.1974 (0.5405 -0.8686 0.1943 0.4771 -0.6420 0.2549 0.4495 -0.4251 0.3606 0.4500 -0.2361 0.5131 0.4721 -0.0802 0.6984 0.5088 0.0610 0.8934 0.5448 0.2157 1.0777 0.5647 0.4007 1.2340 0.5607 0.6148 1.3487 0.5324 0.8467 1.4152 0.4807 1.0835 1.4322 0.4060 1.3126 1.4009 0.3097 1.5217 1.3232 0.1961 1.6999 1.2032 0.0728 1.8388 1.0466 -0.0511 1.9332 0.8601 -0.1659 1.9802 0.6511 -0.2626 1.9786 0.4282 -0.3336 1.9288 0.2013 -0.3748 1.8334 -0.0183 -0.3862 1.6965 -0.2188 -0.3698 1.5241 -0.3893 -0.3274 1.3239 -0.5202 -0.2609 1.1053 -0.6027 -0.1754 0.8799 -0.6332 -0.0807 0.6560 -0.6221 0.0122 0.4323 -0.5976 0.0974 0.2045 -0.5969 0.1740 -0.0201 -0.6481 0.2311 -0.2308 -0.7547 0.2515 -0.4228 -0.9021 0.2234 -0.5933 -1.0728 0.1434 -0.7390 -1.2499 0.0144 -0.8577 -1.4182 -0.1570 -0.9483 -1.5646 -0.3621 -1.0097 -1.6795 -0.5906 -1.0409 -1.7559 -0.8313 -1.0417 -1.7895 -1.0723 -1.0125 -1.7787 -1.3019 -0.9551 -1.7236 -1.5089 -0.8728 -1.6266 -1.6828 -0.7704 -1.4914 -1.8146 -0.6552 -1.3229 -1.8966 -0.5380 -1.1265 -1.9251 -0.4343 -0.9088 -1.9058 -0.3634 -0.6773 -1.8611 -0.3371 -0.4397 -1.8224 -0.3411 -0.1995 -1.8039 -0.3365 0.0431 -1.7906 -0.2881 0.2808 -1.7576 -0.1887 0.4999 -1.6896 -0.0519 0.6888 -1.5824 0.1043 0.8409 -1.4381 0.2653 0.9518 -1.2632 0.4204 1.0179 -1.0663 0.5616 1.0360 -0.8573 0.6811 1.0038 -0.6470 0.7714 0.9222 -0.4451 0.8304 0.8003 -0.2517 0.8686 0.6574 -0.0566 0.9097 0.5178 0.1435 0.9807 0.3995 0.3358 1.0924 0.3010 0.5160 1.2286 0.2100 0.6999 1.3585 0.1176 0.9025 1.4541 0.0234 1.1236 1.4986 -0.0668 1.3529 1.4875 -0.1464 1.5778 1.4230 -0.2119 1.7862 1.3088 -0.2624 1.9668 1.1502 -0.2981 2.1103 0.9551 -0.3180 2.2106 0.7338 -0.3189 2.2643 0.4978 -0.2978 2.2695 0.2589 -0.2534 2.2262 0.0296 -0.1858 2.1371 -0.1774 -0.0949 2.0094 -0.3487 0.0205 1.8573 -0.4724 0.1637 1.7036 -0.5462 0.3369 1.5689 -0.5896 0.5348 1.4502 -0.6382 0.7417 1.3219 -0.7139 0.9338 1.1622 -0.8086 1.0905 0.9660 -0.8981 1.2022 0.7413 -0.9616 1.2689 0.5012 -0.9899 1.2932 0.2589 -0.9821 1.2764 0.0266 -0.9401 1.2190 -0.1841 -0.8661 1.1232 -0.3619 -0.7626 0.9940 -0.4969 -0.6346 0.8378 -0.5856 -0.4899 0.6637 -0.6388 -0.3352 0.4835 -0.6834 -0.1706 0.3097 -0.7480 0.0068 0.1566 -0.8485 0.1939 0.0386 -0.9888 0.3773 -0.0367 -1.1676 0.5374 -0.0740 -1.3786 0.6573 -0.0847 -1.6114 0.7265 -0.0798 -1.8536 0.7409 -0.0681 -2.0928 0.7002 -0.0554 -2.3172 0.6074 -0.0454 -2.5157 0.4673 -0.0410 -2.6788 0.2872 -0.0441 -2.7987 0.0762 -0.0556 -2.8695 -0.1554 -0.0758 -2.8878 -0.3960 -0.1043 -2.8525 -0.6337 -0.1405 -2.7655 -0.8565 -0.1831 -2.6314 -1.0534 -0.2307 -2.4570 -1.2146 -0.2823 -2.2513 -1.3320 -0.3366 -2.0246 -1.3997 -0.3919 -1.7883 -1.4143 -0.4467 -1.5546 -1.3747 -0.5001 -1.3360 -1.2823 -0.5521 -1.1458 -1.1406 -0.6043 -0.9975 -0.9571 -0.6619 -0.9014 -0.7463 -0.7349 -0.8538 -0.5306 -0.8361 -0.8267 -0.3318 -0.9735 -0.7792 -0.1622 -1.1409 -0.6828 -0.0233 -1.3152 -0.5344 0.0904 -1.4702 -0.3449 0.1860 -1.5884 -0.1281 0.2697 -1.6590 0.1024 0.3449 -1.6756 0.3331 0.4105 -1.6373 0.5524 0.4633 -1.5468 0.7491 0.4996 -1.4090 0.9131 0.5169 -1.2305 1.0351 0.5129 -1.0205 1.1105 0.4889 -0.7907 1.1468 0.4539 -0.5526 1.1676 0.4260 -0.3117 1.2038 0.4236 -0.0713 1.2781 0.4518 0.1583 1.3998 0.4911 0.3649 1.5641 0.5084 0.5430 1.7529 0.4803 0.6931 1.9457 0.3996 0.8168 2.1259 0.2694 0.9148 2.2810 0.0969 0.9869 2.4019 -0.1090 1.0325 2.4817 -0.3377 1.0514 2.5160 -0.5781 1.0441 2.5022 -0.8186 1.0123 2.4407 -1.0473 0.9580 2.3343 -1.2530 0.8846 2.1880 -1.4256 0.7959 2.0091 -1.5566 0.6965 1.8063 -1.6396 0.5915 1.5894 -1.6705 0.4864 1.3687 -1.6481 0.3872 1.1546 -1.5734 0.3000 0.9566 -1.4504 0.2314 0.7836 -1.2856 0.1875 0.6432 -1.0878 0.1736))
    ("8_5" 8 0.2318 (0.7635 -0.6895 0.1498 0.6576 -0.6377 -0.1131 0.5926 -0.6360 -0.3934 0.5888 -0.6743 -0.6787 0.6528 -0.7289 -0.9540 0.7816 -0.7802 -1.2062 0.9666 -0.8160 -1.4240 1.1957 -0.8281 -1.5979 1.4553 -0.8116 -1.7214 1.7309 -0.7644 -1.7901 2.0080 -0.6869 -1.8018 2.2722 -0.5814 -1.7568 2.5098 -0.4523 -1.6579 2.7087 -0.3052 -1.5106 2.8587 -0.1466 -1.3227 2.9520 0.0161 -1.1042 2.9836 0.1756 -0.8666 2.9518 0.3249 -0.6224 2.8580 0.4573 -0.3845 2.7066 0.5672 -0.1655 2.5052 0.6507 0.0225 2.2633 0.7053 0.1689 1.9927 0.7309 0.2640 1.7070 0.7304 0.2996 1.4214 0.7108 0.2695 1.1521 0.6844 0.1715 0.9137 0.6711 0.0108 0.7147 0.6961 -0.1957 0.5519 0.7731 -0.4205 0.4053 0.8890 -0.6402 0.2431 1.0128 -0.8441 0.0438 1.1114 -1.0272 -0.1929 1.1632 -1.1826 -0.4542 1.1618 -1.3034 -0.7255 1.1093 -1.3843 -0.9938 1.0111 -1.4206 -1.2459 0.8725 -1.4077 -1.4677 0.6997 -1.3459 -1.6457 0.4981 -1.2430 -1.7669 0.2722 -1.1122 -1.8207 0.0263 -0.9726 -1.8074 -0.2342 -0.8507 -1.7522 -0.5045 -0.7673 -1.6986 -0.7827 -0.7131 -1.6744 -1.0621 -0.6464 -1.6735 -1.3244 -0.5278 -1.6720 -1.5492 -0.3482 -1.6506 -1.7244 -0.1208 -1.5997 -1.8452 0.1356 -1.5155 -1.9103 0.4031 -1.3973 -1.9203 0.6655 -1.2477 -1.8766 0.9077 -1.0751 -1.7816 1.1177 -0.8905 -1.6389 1.2864 -0.7053 -1.4535 1.4057 -0.5307 -1.2333 1.4681 -0.3761 -0.9904 1.4688 -0.2426 -0.7409 1.4138 -0.1147 -0.4977 1.3260 0.0339 -0.2653 1.2420 0.2166 -0.0468 1.2000 0.4156 0.1601 1.2220 0.5906 0.3736 1.3039 0.7091 0.6088 1.4198 0.7586 0.8660 1.5390 0.7402 1.1353 1.6392 0.6609 1.4034 1.7079 0.5291 1.6575 1.7388 0.3541 1.8860 1.7291 0.1464 2.0788 1.6776 -0.0813 2.2282 1.5841 -0.3151 2.3280 1.4489 -0.5412 2.3740 1.2766 -0.7478 2.3636 1.0763 -0.9265 2.2969 0.8606 -1.0711 2.1762 0.6427 -1.1755 2.0066 0.4347 -1.2343 1.7957 0.2477 -1.2428 1.5535 0.0923 -1.1992 1.2935 -0.0235 -1.1088 1.0314 -0.1022 -0.9857 0.7784 -0.1656 -0.8491 0.5387 -0.2496 -0.7189 0.3190 -0.3827 -0.6133 0.1299 -0.5722 -0.5515 -0.0252 -0.8066 -0.5505 -0.1544 -1.0638 -0.6172 -0.2686 -1.3195 -0.7486 -0.3746 -1.5527 -0.9350 -0.4757 -1.7475 -1.1643 -0.5722 -1.8925 -1.4232 -0.6631 -1.9798 -1.6978 -0.7463 -2.0047 -1.9737 -0.8192 -1.9660 -2.2367 -0.8794 -1.8655 -2.4734 -0.9248 -1.7079 -2.6717 -0.9540 -1.5011 -2.8213 -0.9663 -1.2554 -2.9144 -0.9620 -0.9829 -2.9462 -0.9422 -0.6974 -2.9149 -0.9087 -0.4131 -2.8219 -0.8640 -0.1442 -2.6718 -0.8118 0.0958 -2.4714 -0.7564 0.2951 -2.2305 -0.7031 0.4436 -1.9605 -0.6587 0.5333 -1.6750 -0.6328 0.5595 -1.3895 -0.6388 0.5239 -1.1201 -0.6927 0.4381 -0.8797 -0.8065 0.3280 -0.6736 -0.9786 0.2239 -0.4961 -1.1901 0.1409 -0.3248 -1.4124 0.0737 -0.1307 -1.6153 0.0089 0.0997 -1.7729 -0.0619 0.3597 -1.8696 -0.1389 0.6347 -1.9016 -0.2182 0.9106 -1.8701 -0.2945 1.1747 -1.7772 -0.3617 1.4136 -1.6253 -0.4141 1.6126 -1.4202 -0.4489 1.7585 -1.1730 -0.4703 1.8412 -0.8980 -0.4908 1.8565 -0.6131 -0.5290 1.8167 -0.3379 -0.6039 1.7586 -0.0802 -0.7196 1.7207 0.1742 -0.8501 1.7110 0.4441 -0.9502 1.7078 0.7296 -0.9865 1.6856 1.0147 -0.9533 1.6303 1.2820 -0.8620 1.5357 1.5179 -0.7267 1.3997 1.7104 -0.5613 1.2253 1.8497 -0.3794 1.0208 1.9296 -0.1932 0.7979 1.9468 -0.0117 0.5705 1.8983 0.1581 0.3531 1.7864 0.3102 0.1559 1.6262 0.4465 -0.0234 1.4468 0.5840 -0.1949 1.2830 0.7477 -0.3547 1.1590 0.9527 -0.4750 1.0681 1.1980 -0.5309 0.9826 1.4671 -0.5181 0.8785 1.7351 -0.4454 0.7453 1.9797 -0.3247 0.5833 2.1848 -0.1668 0.3988 2.3395 0.0184 0.2010 2.4369 0.2211 -0.0004 2.4731 0.4295 -0.1974 2.4461 0.6290 -0.3845 2.3561 0.8041 -0.5570 2.2062 0.9429 -0.7080 2.0041 1.0399 -0.8287 1.7614 1.0941 -0.9099 1.4905 1.1045 -0.9444 1.2048 1.0698 -0.9280 0.9195 0.9924 -0.8654 0.6491 0.8836 -0.7757 0.3975))
    ("8_6" 8 0.2108 (1.7574 1.3479 -0.7625 1.6312 1.5497 -0.8752 1.4592 1.7321 -0.9556 1.2502 1.8861 -0.9996 1.0147 2.0038 -1.0048 0.7647 2.0793 -0.9710 0.5127 2.1087 -0.9005 0.2706 2.0898 -0.7987 0.0494 2.0218 -0.6731 -0.1399 1.9057 -0.5317 -0.2861 1.7473 -0.3805 -0.3796 1.5582 -0.2230 -0.4149 1.3531 -0.0618 -0.3897 1.1469 0.1000 -0.3056 0.9570 0.2618 -0.1686 0.8066 0.4287 0.0071 0.7145 0.6015 0.2073 0.6806 0.7691 0.4232 0.6964 0.9193 0.6484 0.7483 1.0462 0.8831 0.8118 1.1484 1.1319 0.8577 1.2223 1.3923 0.8653 1.2607 1.6527 0.8269 1.2590 1.8992 0.7444 1.2170 2.1193 0.6242 1.1366 2.3021 0.4739 1.0213 2.4388 0.3019 0.8762 2.5221 0.1172 0.7080 2.5481 -0.0705 0.5252 2.5150 -0.2519 0.3372 2.4241 -0.4189 0.1551 2.2788 -0.5662 -0.0076 2.0855 -0.6911 -0.1354 1.8568 -0.7964 -0.2118 1.6130 -0.8947 -0.2293 1.3746 -1.0047 -0.2052 1.1455 -1.1333 -0.1819 0.9149 -1.2598 -0.1967 0.6743 -1.3497 -0.2543 0.4256 -1.3789 -0.3352 0.1786 -1.3424 -0.4186 -0.0548 -1.2459 -0.4929 -0.2627 -1.0960 -0.5533 -0.4329 -0.8998 -0.5961 -0.5570 -0.6684 -0.6156 -0.6410 -0.4188 -0.6070 -0.7111 -0.1664 -0.5755 -0.8033 0.0783 -0.5420 -0.9405 0.3027 -0.5338 -1.1242 0.4893 -0.5594 -1.3446 0.6256 -0.6058 -1.5900 0.7057 -0.6576 -1.8483 0.7270 -0.7040 -2.1067 0.6896 -0.7381 -2.3522 0.5960 -0.7555 -2.5723 0.4516 -0.7536 -2.7563 0.2645 -0.7311 -2.8952 0.0452 -0.6869 -2.9828 -0.1943 -0.6214 -3.0150 -0.4414 -0.5362 -2.9904 -0.6833 -0.4351 -2.9102 -0.9075 -0.3228 -2.7784 -1.1026 -0.2049 -2.6019 -1.2585 -0.0872 -2.3900 -1.3670 0.0254 -2.1539 -1.4222 0.1281 -1.9063 -1.4206 0.2176 -1.6607 -1.3612 0.2916 -1.4316 -1.2453 0.3499 -1.2343 -1.0770 0.3954 -1.0839 -0.8650 0.4366 -0.9914 -0.6241 0.4879 -0.9570 -0.3755 0.5673 -0.9679 -0.1404 0.6856 -1.0023 0.0748 0.8341 -1.0320 0.2840 0.9920 -1.0312 0.5048 1.1358 -0.9861 0.7397 1.2457 -0.8962 0.9783 1.3110 -0.7679 1.2075 1.3295 -0.6086 1.4156 1.3033 -0.4251 1.5923 1.2364 -0.2239 1.7280 1.1342 -0.0138 1.8151 1.0015 0.1933 1.8489 0.8424 0.3846 1.8271 0.6629 0.5485 1.7496 0.4720 0.6722 1.6214 0.2783 0.7430 1.4584 0.0840 0.7524 1.2859 -0.1145 0.7012 1.1312 -0.3213 0.5991 1.0129 -0.5331 0.4584 0.9264 -0.7386 0.2925 0.8501 -0.9290 0.1157 0.7676 -1.1066 -0.0645 0.6765 -1.2764 -0.2507 0.5770 -1.4346 -0.4503 0.4660 -1.5663 -0.6655 0.3416 -1.6533 -0.8895 0.2066 -1.6840 -1.1110 0.0673 -1.6547 -1.3187 -0.0692 -1.5679 -1.5017 -0.1973 -1.4284 -1.6492 -0.3096 -1.2415 -1.7530 -0.3933 -1.0147 -1.8158 -0.4302 -0.7618 -1.8590 -0.4104 -0.5027 -1.9133 -0.3504 -0.2517 -1.9899 -0.2920 -0.0062 -2.0679 -0.2741 0.2447 -2.1125 -0.3072 0.5019 -2.1020 -0.3780 0.7552 -2.0324 -0.4679 0.9926 -1.9073 -0.5612 1.2047 -1.7330 -0.6453 1.3832 -1.5181 -0.7110 1.5204 -1.2743 -0.7548 1.6097 -1.0145 -0.7778 1.6460 -0.7519 -0.7817 1.6267 -0.4998 -0.7683 1.5518 -0.2713 -0.7385 1.4245 -0.0789 -0.6930 1.2506 0.0672 -0.6334 1.0398 0.1654 -0.5619 0.8060 0.2284 -0.4798 0.5633 0.2779 -0.3884 0.3208 0.3321 -0.2959 0.0797 0.3988 -0.2271 -0.1658 0.4722 -0.2109 -0.4181 0.5481 -0.2603 -0.6652 0.6319 -0.3695 -0.8896 0.7298 -0.5262 -1.0772 0.8438 -0.7175 -1.2175 0.9721 -0.9308 -1.3033 1.1103 -1.1533 -1.3304 1.2533 -1.3720 -1.2979 1.3960 -1.5742 -1.2080 1.5329 -1.7487 -1.0661 1.6588 -1.8857 -0.8797 1.7681 -1.9778 -0.6587 1.8560 -2.0200 -0.4140 1.9181 -2.0098 -0.1583 1.9514 -1.9476 0.0953 1.9545 -1.8364 0.3340 1.9279 -1.6816 0.5453 1.8743 -1.4903 0.7181 1.7986 -1.2714 0.8432 1.7070 -1.0347 0.9134 1.6072 -0.7913 0.9237 1.5101 -0.5521 0.8722 1.4313 -0.3264 0.7619 1.3907 -0.1197 0.6042 1.4049 0.0680 0.4202 1.4762 0.2393 0.2331 1.5865 0.3985 0.0541 1.7050 0.5581 -0.1194 1.7995 0.7329 -0.2925 1.8448 0.9282 -0.4632 1.8305 1.1370 -0.6228))
    ("8_7" 8 0.1990 (1.0356 0.7873 -0.5627 0.8611 0.7549 -0.3899 0.7004 0.6952 -0.2107 0.5503 0.6332 -0.0234 0.4142 0.5937 0.1797 0.3048 0.5946 0.4017 0.2382 0.6365 0.6362 0.2250 0.7027 0.8743 0.2687 0.7764 1.1064 0.3675 0.8461 1.3223 0.5156 0.9035 1.5120 0.7044 0.9427 1.6672 0.9234 0.9595 1.7812 1.1611 0.9513 1.8497 1.4053 0.9166 1.8701 1.6434 0.8548 1.8424 1.8629 0.7677 1.7685 2.0529 0.6603 1.6518 2.2042 0.5401 1.4971 2.3098 0.4153 1.3113 2.3648 0.2929 1.1033 2.3663 0.1797 0.8832 2.3131 0.0820 0.6622 2.2063 0.0054 0.4526 2.0516 -0.0478 0.2669 1.8631 -0.0836 0.1101 1.6616 -0.1192 -0.0299 1.4707 -0.1765 -0.1770 1.3154 -0.2693 -0.3457 1.2056 -0.3936 -0.5295 1.1206 -0.5341 -0.7154 1.0245 -0.6744 -0.8957 0.8904 -0.7985 -1.0627 0.7123 -0.8941 -1.2053 0.4989 -0.9557 -1.3144 0.2630 -0.9823 -1.3843 0.0172 -0.9732 -1.4118 -0.2254 -0.9275 -1.3957 -0.4512 -0.8437 -1.3388 -0.6466 -0.7202 -1.2507 -0.7998 -0.5551 -1.1485 -0.9032 -0.3506 -1.0554 -0.9664 -0.1185 -0.9974 -1.0233 0.1222 -0.9852 -1.1123 0.3521 -1.0071 -1.2525 0.5533 -1.0390 -1.4396 0.7139 -1.0589 -1.6586 0.8288 -1.0539 -1.8939 0.8968 -1.0183 -2.1312 0.9178 -0.9515 -2.3578 0.8930 -0.8549 -2.5614 0.8250 -0.7319 -2.7316 0.7185 -0.5871 -2.8594 0.5797 -0.4270 -2.9383 0.4157 -0.2593 -2.9641 0.2350 -0.0921 -2.9353 0.0470 0.0663 -2.8534 -0.1384 0.2084 -2.7226 -0.3115 0.3273 -2.5492 -0.4633 0.4178 -2.3419 -0.5851 0.4763 -2.1106 -0.6696 0.5013 -1.8668 -0.7109 0.4929 -1.6225 -0.7048 0.4540 -1.3900 -0.6491 0.3901 -1.1809 -0.5436 0.3101 -1.0059 -0.3894 0.2277 -0.8741 -0.1918 0.1590 -0.7904 0.0361 0.1107 -0.7499 0.2777 0.0733 -0.7310 0.5225 0.0383 -0.6986 0.7665 0.0095 -0.6257 1.0027 -0.0037 -0.5044 1.2181 0.0053 -0.3406 1.4007 0.0380 -0.1448 1.5418 0.0931 0.0719 1.6353 0.1672 0.2990 1.6775 0.2563 0.5259 1.6662 0.3546 0.7427 1.6013 0.4547 0.9398 1.4839 0.5475 1.1060 1.3182 0.6258 1.2291 1.1130 0.6886 1.3003 0.8827 0.7448 1.3193 0.6455 0.8128 1.3014 0.4197 0.9127 1.2726 0.2162 1.0511 1.2441 0.0302 1.2126 1.2055 -0.1565 1.3710 1.1420 -0.3574 1.5011 1.0481 -0.5700 1.5858 0.9279 -0.7839 1.6184 0.7897 -0.9883 1.5993 0.6416 -1.1744 1.5310 0.4909 -1.3335 1.4158 0.3448 -1.4557 1.2579 0.2104 -1.5328 1.0650 0.0939 -1.5597 0.8483 -0.0010 -1.5352 0.6211 -0.0714 -1.4619 0.3954 -0.1129 -1.3441 0.1817 -0.1207 -1.1867 -0.0091 -0.0945 -0.9972 -0.1661 -0.0434 -0.7874 -0.2877 0.0152 -0.5699 -0.3912 0.0653 -0.3575 -0.5087 0.1027 -0.1697 -0.6654 0.1217 -0.0234 -0.8639 0.1078 0.0783 -1.0890 0.0493 0.1397 -1.3214 -0.0572 0.1669 -1.5431 -0.2087 0.1664 -1.7387 -0.3982 0.1450 -1.8964 -0.6164 0.1096 -2.0077 -0.8527 0.0658 -2.0667 -1.0955 0.0178 -2.0707 -1.3326 -0.0313 -2.0197 -1.5524 -0.0791 -1.9163 -1.7436 -0.1236 -1.7657 -1.8967 -0.1618 -1.5750 -2.0034 -0.1893 -1.3534 -2.0583 -0.1987 -1.1124 -2.0601 -0.1793 -0.8658 -2.0172 -0.1185 -0.6299 -1.9531 -0.0115 -0.4160 -1.8977 0.1253 -0.2168 -1.8608 0.2564 -0.0097 -1.8240 0.3480 0.2172 -1.7611 0.3881 0.4531 -1.6580 0.3829 0.6779 -1.5143 0.3433 0.8754 -1.3366 0.2778 1.0347 -1.1337 0.1923 1.1477 -0.9165 0.0908 1.2089 -0.6966 -0.0226 1.2154 -0.4843 -0.1417 1.1700 -0.2819 -0.2556 1.0837 -0.0826 -0.3523 0.9725 0.1199 -0.4273 0.8506 0.3256 -0.4956 0.7301 0.5295 -0.5885 0.6244 0.7214 -0.7226 0.5438 0.9013 -0.8804 0.4790 1.0830 -1.0321 0.4053 1.2751 -1.1514 0.3045 1.4729 -1.2218 0.1736 1.6655 -1.2384 0.0192 1.8426 -1.2031 -0.1501 1.9954 -1.1200 -0.3262 2.1162 -0.9931 -0.5010 2.1974 -0.8265 -0.6649 2.2338 -0.6282 -0.8083 2.2247 -0.4096 -0.9240 2.1724 -0.1826 -1.0079 2.0797 0.0417 -1.0562 1.9510 0.2529 -1.0658 1.7926 0.4406 -1.0351 1.6125 0.5953 -0.9652 1.4198 0.7087 -0.8592 1.2242 0.7739 -0.7224))
    ("8_8" 8 0.2159 (2.3150 -0.6287 -0.7597 2.2592 -0.6349 -0.4951 2.1486 -0.6195 -0.2488 1.9868 -0.5839 -0.0351 1.7825 -0.5310 0.1340 1.5513 -0.4666 0.2593 1.3113 -0.3969 0.3643 1.0805 -0.3249 0.4863 0.8795 -0.2463 0.6493 0.7250 -0.1524 0.8505 0.6159 -0.0423 1.0725 0.5335 0.0790 1.3004 0.4551 0.2112 1.5236 0.3618 0.3615 1.7287 0.2434 0.5367 1.8974 0.1006 0.7342 2.0147 -0.0588 0.9447 2.0731 -0.2259 1.1575 2.0714 -0.3926 1.3621 2.0120 -0.5530 1.5476 1.8977 -0.7017 1.7021 1.7329 -0.8319 1.8151 1.5246 -0.9360 1.8789 1.2834 -1.0065 1.8901 1.0226 -1.0363 1.8516 0.7566 -1.0180 1.7730 0.4985 -0.9440 1.6705 0.2595 -0.8106 1.5693 0.0472 -0.6287 1.5014 -0.1410 -0.4245 1.4859 -0.3180 -0.2166 1.5106 -0.4900 -0.0034 1.5379 -0.6550 0.2201 1.5301 -0.8074 0.4498 1.4680 -0.9359 0.6751 1.3512 -1.0291 0.8842 1.1875 -1.0802 1.0641 0.9858 -1.0870 1.2006 0.7550 -1.0527 1.2812 0.5048 -0.9892 1.2994 0.2444 -0.9187 1.2625 -0.0190 -0.8690 1.2008 -0.2825 -0.8629 1.1502 -0.5459 -0.9003 1.1131 -0.8077 -0.9596 1.0624 -1.0683 -1.0133 0.9724 -1.3220 -1.0406 0.8354 -1.5549 -1.0316 0.6578 -1.7536 -0.9857 0.4508 -1.9087 -0.9067 0.2257 -2.0137 -0.7995 -0.0059 -2.0634 -0.6689 -0.2315 -2.0530 -0.5202 -0.4402 -1.9787 -0.3653 -0.6279 -1.8430 -0.2258 -0.8017 -1.6606 -0.1273 -0.9778 -1.4610 -0.0779 -1.1713 -1.2734 -0.0503 -1.3758 -1.1038 0.0016 -1.5623 -0.9377 0.1053 -1.7019 -0.7605 0.2543 -1.7809 -0.5665 0.4253 -1.7968 -0.3571 0.5957 -1.7519 -0.1389 0.7490 -1.6507 0.0776 0.8757 -1.4983 0.2796 0.9711 -1.3006 0.4539 1.0313 -1.0682 0.5907 1.0519 -0.8183 0.6932 1.0331 -0.5683 0.7861 0.9854 -0.3319 0.9065 0.9316 -0.1282 1.0794 0.8909 0.0242 1.2998 0.8550 0.1199 1.5470 0.8015 0.1588 1.8010 0.7175 0.1428 2.0441 0.6001 0.0774 2.2607 0.4520 -0.0296 2.4386 0.2786 -0.1693 2.5686 0.0870 -0.3319 2.6439 -0.1157 -0.5061 2.6596 -0.3220 -0.6801 2.6133 -0.5238 -0.8443 2.5072 -0.7107 -0.9931 2.3478 -0.8707 -1.1227 2.1444 -0.9931 -1.2284 1.9078 -1.0705 -1.3054 1.6500 -1.0986 -1.3491 1.3841 -1.0756 -1.3562 1.1238 -1.0027 -1.3249 0.8826 -0.8844 -1.2581 0.6707 -0.7299 -1.1649 0.4882 -0.5528 -1.0557 0.3242 -0.3667 -0.9365 0.1684 -0.1797 -0.8122 0.0169 0.0076 -0.6987 -0.1331 0.2026 -0.6236 -0.2873 0.4119 -0.6077 -0.4524 0.6254 -0.6539 -0.6335 0.8207 -0.7518 -0.8310 0.9774 -0.8871 -1.0401 1.0826 -1.0459 -1.2541 1.1292 -1.2151 -1.4646 1.1147 -1.3829 -1.6630 1.0399 -1.5389 -1.8409 0.9088 -1.6739 -1.9902 0.7281 -1.7802 -2.1037 0.5068 -1.8514 -2.1765 0.2562 -1.8826 -2.2057 -0.0108 -1.8710 -2.1909 -0.2806 -1.8159 -2.1342 -0.5393 -1.7193 -2.0395 -0.7735 -1.5856 -1.9126 -0.9714 -1.4213 -1.7604 -1.1231 -1.2338 -1.5917 -1.2208 -1.0309 -1.4171 -1.2595 -0.8206 -1.2485 -1.2370 -0.6115 -1.0980 -1.1547 -0.4122 -0.9771 -1.0177 -0.2295 -0.8976 -0.8349 -0.0672 -0.8722 -0.6201 0.0742 -0.9108 -0.3930 0.1980 -1.0106 -0.1741 0.3121 -1.1487 0.0292 0.4328 -1.2901 0.2263 0.5738 -1.4000 0.4295 0.7363 -1.4543 0.6387 0.9117 -1.4448 0.8442 1.0897 -1.3735 1.0350 1.2605 -1.2460 1.2015 1.4156 -1.0694 1.3354 1.5482 -0.8531 1.4290 1.6538 -0.6084 1.4754 1.7289 -0.3487 1.4705 1.7687 -0.0868 1.4155 1.7675 0.1649 1.3165 1.7215 0.3949 1.1818 1.6318 0.5918 1.0196 1.5041 0.7451 0.8369 1.3468 0.8461 0.6415 1.1674 0.8881 0.4436 0.9723 0.8680 0.2574 0.7701 0.7907 0.0951 0.5738 0.6733 -0.0500 0.3969 0.5427 -0.2080 0.2509 0.4296 -0.4055 0.1514 0.3476 -0.6431 0.1104 0.2863 -0.9033 0.1330 0.2314 -1.1671 0.2182 0.1750 -1.4175 0.3602 0.1137 -1.6393 0.5494 0.0457 -1.8202 0.7739 -0.0297 -1.9507 1.0211 -0.1111 -2.0246 1.2777 -0.1954 -2.0382 1.5309 -0.2786 -1.9916 1.7676 -0.3573 -1.8871 1.9751 -0.4302 -1.7296 2.1409 -0.4970 -1.5267 2.2556 -0.5556 -1.2889 2.3141 -0.6012 -1.0288))
    ("8_9" 8 0.1986 (0.2846 0.5770 -0.0499 0.3163 0.7787 -0.1901 0.3569 1.0071 -0.2771 0.4164 1.2454 -0.3087 0.5021 1.4770 -0.2886 0.6162 1.6870 -0.2234 0.7572 1.8632 -0.1210 0.9199 1.9963 0.0102 1.0971 2.0795 0.1619 1.2807 2.1089 0.3258 1.4619 2.0827 0.4928 1.6319 2.0023 0.6541 1.7824 1.8717 0.8014 1.9054 1.6974 0.9274 1.9942 1.4882 1.0261 2.0446 1.2548 1.0924 2.0546 1.0091 1.1224 2.0242 0.7633 1.1140 1.9560 0.5299 1.0665 1.8550 0.3207 0.9802 1.7281 0.1472 0.8570 1.5862 0.0192 0.6994 1.4461 -0.0582 0.5104 1.3300 -0.0903 0.2939 1.2590 -0.0971 0.0566 1.2409 -0.1031 -0.1905 1.2626 -0.1203 -0.4371 1.2936 -0.1496 -0.6817 1.2991 -0.1900 -0.9263 1.2557 -0.2402 -1.1650 1.1573 -0.2979 -1.3849 1.0100 -0.3607 -1.5740 0.8241 -0.4268 -1.7239 0.6101 -0.4952 -1.8287 0.3784 -0.5641 -1.8834 0.1396 -0.6299 -1.8831 -0.0944 -0.6871 -1.8252 -0.3106 -0.7298 -1.7123 -0.4983 -0.7530 -1.5522 -0.6495 -0.7539 -1.3559 -0.7575 -0.7334 -1.1338 -0.8148 -0.6936 -0.8961 -0.8176 -0.6370 -0.6549 -0.7747 -0.5679 -0.4205 -0.7131 -0.4937 -0.1917 -0.6682 -0.4260 0.0427 -0.6661 -0.3824 0.2865 -0.7177 -0.3706 0.5285 -0.8233 -0.3806 0.7523 -0.9777 -0.3996 0.9451 -1.1726 -0.4182 1.0970 -1.3973 -0.4308 1.2006 -1.6398 -0.4334 1.2514 -1.8873 -0.4228 1.2476 -2.1271 -0.3973 1.1905 -2.3470 -0.3562 1.0839 -2.5359 -0.3002 0.9337 -2.6842 -0.2312 0.7476 -2.7843 -0.1520 0.5352 -2.8311 -0.0672 0.3071 -2.8222 0.0183 0.0747 -2.7581 0.0997 -0.1503 -2.6421 0.1741 -0.3563 -2.4801 0.2394 -0.5320 -2.2803 0.2944 -0.6678 -2.0529 0.3390 -0.7556 -1.8101 0.3751 -0.7890 -1.5657 0.4070 -0.7640 -1.3352 0.4425 -0.6808 -1.1340 0.4937 -0.5458 -0.9744 0.5732 -0.3740 -0.8589 0.6836 -0.1844 -0.7732 0.8148 0.0081 -0.6857 0.9524 0.1953 -0.5660 1.0807 0.3704 -0.4021 1.1848 0.5241 -0.1993 1.2550 0.6480 0.0299 1.2872 0.7363 0.2729 1.2811 0.7844 0.5172 1.2403 0.7863 0.7506 1.1751 0.7351 0.9628 1.1045 0.6284 1.1527 1.0492 0.4788 1.3364 1.0130 0.3157 1.5325 0.9721 0.1695 1.7384 0.8951 0.0552 1.9341 0.7679 -0.0275 2.1007 0.5939 -0.0852 2.2260 0.3835 -0.1232 2.3029 0.1490 -0.1449 2.3274 -0.0975 -0.1526 2.2976 -0.3434 -0.1481 2.2145 -0.5763 -0.1325 2.0825 -0.7843 -0.1062 1.9084 -0.9568 -0.0691 1.7010 -1.0837 -0.0221 1.4707 -1.1564 0.0331 1.2307 -1.1720 0.0927 0.9911 -1.1436 0.1509 0.7515 -1.1033 0.2022 0.5077 -1.0928 0.2457 0.2676 -1.1397 0.2840 0.0410 -1.2349 0.3184 -0.1806 -1.3434 0.3455 -0.4128 -1.4290 0.3612 -0.6577 -1.4662 0.3630 -0.9043 -1.4453 0.3516 -1.1387 -1.3683 0.3288 -1.3489 -1.2414 0.2959 -1.5237 -1.0707 0.2546 -1.6515 -0.8633 0.2103 -1.7249 -0.6291 0.1769 -1.7505 -0.3827 0.1745 -1.7533 -0.1375 0.2125 -1.7649 0.1035 0.2707 -1.7977 0.3465 0.3072 -1.8365 0.5905 0.2898 -1.8575 0.8254 0.2140 -1.8443 1.0408 0.0925 -1.7890 1.2286 -0.0594 -1.6919 1.3811 -0.2288 -1.5590 1.4916 -0.4064 -1.3976 1.5546 -0.5836 -1.2155 1.5669 -0.7512 -1.0215 1.5281 -0.9003 -0.8258 1.4397 -1.0240 -0.6401 1.3048 -1.1172 -0.4756 1.1292 -1.1763 -0.3401 0.9230 -1.1995 -0.2325 0.6998 -1.1887 -0.1403 0.4730 -1.1478 -0.0480 0.2532 -1.0789 0.0489 0.0437 -0.9875 0.1434 -0.1649 -0.8918 0.2242 -0.3888 -0.8225 0.2836 -0.6286 -0.8030 0.3240 -0.8730 -0.8185 0.3536 -1.1192 -0.8288 0.3805 -1.3638 -0.7992 0.4087 -1.5950 -0.7147 0.4391 -1.7991 -0.5777 0.4728 -1.9667 -0.3983 0.5113 -2.0904 -0.1870 0.5536 -2.1628 0.0461 0.5943 -2.1779 0.2900 0.6254 -2.1348 0.5319 0.6414 -2.0383 0.7596 0.6418 -1.8958 0.9623 0.6297 -1.7140 1.1303 0.6086 -1.5008 1.2547 0.5803 -1.2659 1.3285 0.5453 -1.0213 1.3471 0.5042 -0.7800 1.3092 0.4585 -0.5540 1.2184 0.4100 -0.3503 1.0854 0.3604 -0.1675 0.9251 0.3126 -0.0015 0.7468 0.2733 0.1454 0.5508 0.2532 0.2758 0.3405 0.2594 0.4115 0.1330))
    ("8_10" 8 0.2022 (1.0704 0.0928 -1.0673 0.9633 -0.1044 -0.9480 0.8539 -0.2759 -0.7953 0.7645 -0.4457 -0.6284 0.7122 -0.6403 -0.4739 0.7123 -0.8612 -0.3489 0.7721 -1.0856 -0.2462 0.8890 -1.2900 -0.1513 1.0550 -1.4578 -0.0576 1.2582 -1.5777 0.0365 1.4849 -1.6431 0.1302 1.7214 -1.6515 0.2226 1.9540 -1.6029 0.3124 2.1694 -1.4998 0.3989 2.3550 -1.3472 0.4811 2.5003 -1.1527 0.5557 2.5985 -0.9266 0.6170 2.6467 -0.6807 0.6581 2.6440 -0.4272 0.6738 2.5912 -0.1790 0.6622 2.4904 0.0510 0.6241 2.3460 0.2507 0.5627 2.1643 0.4087 0.4819 1.9554 0.5174 0.3868 1.7313 0.5779 0.2832 1.5014 0.6036 0.1771 1.2695 0.6124 0.0726 1.0363 0.6163 -0.0292 0.8048 0.6263 -0.1346 0.5847 0.6604 -0.2571 0.3888 0.7397 -0.3978 0.2232 0.8719 -0.5377 0.0800 1.0427 -0.6603 -0.0645 1.2266 -0.7604 -0.2361 1.3960 -0.8407 -0.4439 1.5280 -0.9031 -0.6804 1.6096 -0.9464 -0.9319 1.6371 -0.9686 -1.1846 1.6112 -0.9679 -1.4255 1.5344 -0.9435 -1.6423 1.4110 -0.8958 -1.8242 1.2480 -0.8260 -1.9612 1.0538 -0.7364 -2.0456 0.8373 -0.6340 -2.0722 0.6069 -0.5305 -2.0387 0.3715 -0.4417 -1.9504 0.1399 -0.3868 -1.8278 -0.0825 -0.3811 -1.7029 -0.3012 -0.4164 -1.5951 -0.5284 -0.4554 -1.4966 -0.7626 -0.4561 -1.3857 -0.9847 -0.4029 -1.2458 -1.1731 -0.3060 -1.0747 -1.3142 -0.1824 -0.8806 -1.4018 -0.0439 -0.6754 -1.4331 0.1024 -0.4705 -1.4068 0.2502 -0.2760 -1.3238 0.3909 -0.0995 -1.1875 0.5123 0.0543 -1.0056 0.6002 0.1856 -0.7927 0.6453 0.3017 -0.5668 0.6603 0.4150 -0.3399 0.6811 0.5297 -0.1221 0.7438 0.6311 0.0787 0.8617 0.6929 0.2679 1.0194 0.6975 0.4550 1.1910 0.6414 0.6428 1.3524 0.5309 0.8280 1.4865 0.3750 1.0029 1.5845 0.1827 1.1587 1.6417 -0.0352 1.2886 1.6540 -0.2656 1.3889 1.6174 -0.4938 1.4591 1.5306 -0.7057 1.4986 1.3964 -0.8900 1.5065 1.2218 -1.0378 1.4817 1.0167 -1.1429 1.4227 0.7932 -1.2000 1.3297 0.5639 -1.2048 1.2068 0.3417 -1.1606 1.0641 0.1360 -1.0854 0.9153 -0.0562 -1.0089 0.7730 -0.2528 -0.9618 0.6489 -0.4694 -0.9656 0.5487 -0.7027 -1.0308 0.4645 -0.9331 -1.1547 0.3817 -1.1386 -1.3246 0.2891 -1.3031 -1.5247 0.1820 -1.4169 -1.7400 0.0605 -1.4753 -1.9564 -0.0724 -1.4766 -2.1611 -0.2125 -1.4219 -2.3427 -0.3539 -1.3146 -2.4912 -0.4906 -1.1604 -2.5983 -0.6162 -0.9674 -2.6586 -0.7246 -0.7457 -2.6686 -0.8103 -0.5068 -2.6280 -0.8692 -0.2631 -2.5385 -0.8988 -0.0273 -2.4044 -0.8984 0.1884 -2.2321 -0.8689 0.3727 -2.0296 -0.8130 0.5155 -1.8062 -0.7360 0.6087 -1.5721 -0.6451 0.6462 -1.3383 -0.5482 0.6249 -1.1161 -0.4545 0.5454 -0.9145 -0.3754 0.4126 -0.7404 -0.3255 0.2348 -0.5987 -0.3201 0.0242 -0.4958 -0.3622 -0.2041 -0.4304 -0.4433 -0.4359 -0.3819 -0.5548 -0.6594 -0.3168 -0.6860 -0.8673 -0.2091 -0.8224 -1.0525 -0.0520 -0.9500 -1.2058 0.1469 -1.0599 -1.3193 0.3751 -1.1471 -1.3887 0.6206 -1.2081 -1.4124 0.8718 -1.2391 -1.3904 1.1169 -1.2356 -1.3239 1.3429 -1.1949 -1.2155 1.5364 -1.1186 -1.0699 1.6856 -1.0124 -0.8940 1.7821 -0.8872 -0.6953 1.8219 -0.7576 -0.4805 1.8045 -0.6424 -0.2549 1.7388 -0.5647 -0.0223 1.6506 -0.5429 0.2149 1.5709 -0.5753 0.4540 1.5039 -0.6417 0.6903 1.4269 -0.7138 0.9218 1.3175 -0.7648 1.1454 1.1689 -0.7788 1.3509 0.9870 -0.7527 1.5261 0.7805 -0.6912 1.6606 0.5587 -0.6011 1.7454 0.3330 -0.4885 1.7748 0.1169 -0.3576 1.7489 -0.0760 -0.2111 1.6725 -0.2342 -0.0531 1.5520 -0.3476 0.1108 1.3947 -0.4074 0.2752 1.2106 -0.4076 0.4380 1.0157 -0.3508 0.6051 0.8331 -0.2541 0.7898 0.6880 -0.1430 0.9955 0.5882 -0.0235 1.2076 0.5140 0.1145 1.4053 0.4330 0.2743 1.5692 0.3231 0.4485 1.6853 0.1794 0.6239 1.7480 0.0068 0.7874 1.7562 -0.1873 0.9281 1.7110 -0.3939 1.0407 1.6145 -0.6001 1.1256 1.4701 -0.7910 1.1851 1.2830 -0.9522 1.2200 1.0621 -1.0725 1.2287 0.8191 -1.1456 1.2082 0.5670 -1.1688 1.1552 0.3201 -1.1423))
    ("8_11" 8 0.1904 (1.4602 1.7509 0.6809 1.6762 1.6548 0.6457 1.8639 1.5154 0.5957 2.0137 1.3399 0.5334 2.1178 1.1375 0.4603 2.1704 0.9196 0.3772 2.1688 0.6983 0.2869 2.1134 0.4846 0.1952 2.0064 0.2891 0.1090 1.8517 0.1226 0.0350 1.6583 -0.0051 -0.0236 1.4413 -0.0946 -0.0702 1.2172 -0.1651 -0.1168 1.0012 -0.2503 -0.1749 0.8103 -0.3773 -0.2420 0.6563 -0.5489 -0.3054 0.5359 -0.7485 -0.3595 0.4283 -0.9581 -0.4030 0.3076 -1.1628 -0.4310 0.1565 -1.3481 -0.4356 -0.0268 -1.4997 -0.4126 -0.2333 -1.6088 -0.3615 -0.4510 -1.6708 -0.2848 -0.6687 -1.6835 -0.1867 -0.8754 -1.6455 -0.0729 -1.0590 -1.5568 0.0518 -1.2046 -1.4225 0.1852 -1.2997 -1.2591 0.3314 -1.3471 -1.0939 0.4978 -1.3733 -0.9466 0.6847 -1.4149 -0.8099 0.8768 -1.4893 -0.6589 1.0465 -1.5846 -0.4785 1.1708 -1.6777 -0.2703 1.2420 -1.7503 -0.0435 1.2629 -1.7901 0.1909 1.2389 -1.7922 0.4211 1.1746 -1.7576 0.6351 1.0737 -1.6903 0.8217 0.9403 -1.5945 0.9711 0.7801 -1.4754 1.0755 0.6011 -1.3390 1.1292 0.4123 -1.1922 1.1288 0.2237 -1.0429 1.0741 0.0452 -0.8981 0.9712 -0.1149 -0.7585 0.8341 -0.2528 -0.6175 0.6796 -0.3694 -0.4695 0.5193 -0.4683 -0.3212 0.3567 -0.5628 -0.1900 0.1933 -0.6783 -0.0899 0.0418 -0.8336 -0.0121 -0.0737 -1.0277 0.0647 -0.1336 -1.2458 0.1558 -0.1320 -1.4666 0.2668 -0.0754 -1.6705 0.3976 0.0251 -1.8435 0.5448 0.1587 -1.9763 0.7045 0.3146 -2.0618 0.8722 0.4818 -2.0945 1.0416 0.6489 -2.0717 1.2047 0.8059 -1.9949 1.3523 0.9452 -1.8686 1.4751 1.0621 -1.7001 1.5650 1.1534 -1.4983 1.6160 1.2158 -1.2733 1.6240 1.2459 -1.0363 1.5878 1.2404 -0.8001 1.5109 1.1997 -0.5774 1.4058 1.1303 -0.3739 1.2941 1.0428 -0.1809 1.2018 0.9479 0.0185 1.1462 0.8583 0.2332 1.1168 0.7892 0.4605 1.0769 0.7488 0.6929 0.9948 0.7307 0.9167 0.8621 0.7206 1.1151 0.6862 0.7042 1.2760 0.4795 0.6712 1.3915 0.2558 0.6178 1.4565 0.0278 0.5471 1.4686 -0.1934 0.4666 1.4270 -0.3969 0.3848 1.3322 -0.5719 0.3089 1.1882 -0.7137 0.2433 1.0070 -0.8344 0.1892 0.8074 -0.9626 0.1447 0.6101 -1.1228 0.1055 0.4370 -1.3191 0.0642 0.3072 -1.5381 0.0069 0.2307 -1.7600 -0.0783 0.2068 -1.9668 -0.1960 0.2289 -2.1441 -0.3448 0.2885 -2.2817 -0.5193 0.3767 -2.3720 -0.7122 0.4850 -2.4104 -0.9152 0.6054 -2.3949 -1.1186 0.7300 -2.3262 -1.3126 0.8516 -2.2076 -1.4875 0.9633 -2.0454 -1.6343 1.0595 -1.8477 -1.7454 1.1354 -1.6250 -1.8152 1.1869 -1.3885 -1.8405 1.2110 -1.1503 -1.8207 1.2053 -0.9227 -1.7580 1.1685 -0.7172 -1.6568 1.1000 -0.5446 -1.5239 1.0016 -0.4140 -1.3674 0.8767 -0.3323 -1.1973 0.7301 -0.3031 -1.0258 0.5661 -0.3269 -0.8688 0.3876 -0.3999 -0.7448 0.1970 -0.5129 -0.6660 0.0016 -0.6534 -0.6187 -0.1864 -0.8040 -0.5711 -0.3664 -0.9407 -0.4972 -0.5483 -1.0408 -0.3895 -0.7367 -1.0923 -0.2533 -0.9263 -1.0929 -0.0969 -1.1071 -1.0447 0.0733 -1.2678 -0.9511 0.2510 -1.3974 -0.8173 0.4274 -1.4873 -0.6502 0.5920 -1.5333 -0.4579 0.7340 -1.5362 -0.2484 0.8435 -1.5007 -0.0298 0.9117 -1.4320 0.1888 0.9295 -1.3372 0.3981 0.8894 -1.2293 0.5910 0.7897 -1.1298 0.7672 0.6418 -1.0655 0.9320 0.4691 -1.0534 1.0850 0.2878 -1.0853 1.2196 0.0948 -1.1293 1.3332 -0.1147 -1.1494 1.4247 -0.3340 -1.1232 1.4916 -0.5498 -1.0454 1.5332 -0.7492 -0.9203 1.5506 -0.9207 -0.7547 1.5449 -1.0543 -0.5566 1.5154 -1.1434 -0.3368 1.4588 -1.1853 -0.1084 1.3720 -1.1817 0.1143 1.2562 -1.1356 0.3183 1.1184 -1.0492 0.4935 0.9691 -0.9250 0.6328 0.8180 -0.7672 0.7298 0.6723 -0.5839 0.7776 0.5356 -0.3881 0.7700 0.4094 -0.1947 0.7077 0.2975 -0.0073 0.6093 0.2026 0.1879 0.5083 0.1269 0.4037 0.4386 0.0790 0.6368 0.4171 0.0726 0.8749 0.4358 0.1170 1.1058 0.4789 0.2136 1.3174 0.5337 0.3578 1.4996 0.5899 0.5416 1.6440 0.6397 0.7553 1.7445 0.6770 0.9876 1.7968 0.6973 1.2267 1.7989 0.6987))
    ("8_12" 8 0.2164 (1.3567 1.1697 0.4239 1.6252 1.2286 0.4397 1.9002 1.2296 0.4295 2.1669 1.1719 0.3934 2.4110 1.0598 0.3330 2.6196 0.9000 0.2510 2.7819 0.7013 0.1511 2.8893 0.4740 0.0391 2.9364 0.2291 -0.0775 2.9207 -0.0219 -0.1895 2.8428 -0.2668 -0.2881 2.7070 -0.4926 -0.3676 2.5207 -0.6864 -0.4271 2.2936 -0.8366 -0.4674 2.0369 -0.9335 -0.4899 1.7642 -0.9695 -0.4968 1.4906 -0.9395 -0.4935 1.2331 -0.8428 -0.4898 1.0062 -0.6874 -0.5020 0.8181 -0.4929 -0.5518 0.6682 -0.2870 -0.6561 0.5520 -0.0885 -0.8078 0.4595 0.1010 -0.9856 0.3771 0.2868 -1.1722 0.2921 0.4749 -1.3551 0.1911 0.6713 -1.5201 0.0623 0.8782 -1.6484 -0.0967 1.0898 -1.7241 -0.2793 1.2952 -1.7399 -0.4750 1.4837 -1.6960 -0.6733 1.6465 -1.5961 -0.8640 1.7764 -1.4459 -1.0384 1.8664 -1.2528 -1.1897 1.9085 -1.0267 -1.3120 1.8952 -0.7806 -1.3992 1.8234 -0.5297 -1.4434 1.6987 -0.2884 -1.4364 1.5360 -0.0665 -1.3708 1.3578 0.1327 -1.2464 1.1925 0.3144 -1.0789 1.0681 0.4941 -0.8969 0.9936 0.6872 -0.7137 0.9503 0.8888 -0.5211 0.9046 1.0808 -0.3114 0.8305 1.2431 -0.0876 0.7192 1.3585 0.1392 0.5748 1.4169 0.3555 0.4046 1.4139 0.5464 0.2177 1.3484 0.6958 0.0222 1.2255 0.7876 -0.1808 1.0638 0.8173 -0.3981 0.8975 0.7996 -0.6355 0.7589 0.7551 -0.8870 0.6552 0.7001 -1.1431 0.5685 0.6409 -1.3977 0.4802 0.5704 -1.6451 0.3808 0.4724 -1.8743 0.2635 0.3349 -2.0697 0.1267 0.1584 -2.2174 -0.0243 -0.0483 -2.3091 -0.1812 -0.2738 -2.3416 -0.3359 -0.5060 -2.3141 -0.4812 -0.7320 -2.2269 -0.6120 -0.9375 -2.0823 -0.7244 -1.1085 -1.8862 -0.8141 -1.2349 -1.6495 -0.8752 -1.3121 -1.3865 -0.8997 -1.3430 -1.1138 -0.8785 -1.3364 -0.8495 -0.8022 -1.3095 -0.6131 -0.6642 -1.2911 -0.4194 -0.4697 -1.3138 -0.2684 -0.2408 -1.3925 -0.1535 -0.0033 -1.5136 -0.0666 0.2286 -1.6506 0.0145 0.4538 -1.7771 0.1204 0.6746 -1.8719 0.2705 0.8850 -1.9237 0.4653 1.0724 -1.9302 0.6939 1.2254 -1.8935 0.9433 1.3361 -1.8171 1.2003 1.3987 -1.7046 1.4513 1.4102 -1.5602 1.6823 1.3712 -1.3884 1.8796 1.2857 -1.1960 2.0311 1.1599 -0.9938 2.1289 1.0008 -0.7946 2.1696 0.8151 -0.6115 2.1531 0.6103 -0.4560 2.0812 0.3948 -0.3384 1.9582 0.1784 -0.2679 1.7917 -0.0291 -0.2514 1.5925 -0.2183 -0.2931 1.3754 -0.3822 -0.3936 1.1589 -0.5193 -0.5521 0.9677 -0.6377 -0.7622 0.8290 -0.7485 -1.0063 0.7484 -0.8470 -1.2695 0.7024 -0.9144 -1.5398 0.6534 -0.9355 -1.8007 0.5689 -0.9117 -2.0345 0.4364 -0.8527 -2.2273 0.2594 -0.7673 -2.3695 0.0490 -0.6613 -2.4546 -0.1819 -0.5379 -2.4782 -0.4192 -0.4004 -2.4387 -0.6488 -0.2538 -2.3379 -0.8578 -0.1057 -2.1819 -1.0364 0.0341 -1.9791 -1.1785 0.1543 -1.7394 -1.2798 0.2441 -1.4749 -1.3375 0.2936 -1.2000 -1.3512 0.2941 -0.9318 -1.3245 0.2391 -0.6877 -1.2685 0.1252 -0.4826 -1.2053 -0.0470 -0.3249 -1.1656 -0.2688 -0.2087 -1.1642 -0.5186 -0.1088 -1.1838 -0.7750 0.0081 -1.1950 -1.0244 0.1623 -1.1757 -1.2516 0.3536 -1.1178 -1.4408 0.5698 -1.0227 -1.5822 0.7969 -0.8945 -1.6703 1.0215 -0.7385 -1.7013 1.2313 -0.5626 -1.6725 1.4148 -0.3773 -1.5845 1.5632 -0.1946 -1.4418 1.6717 -0.0277 -1.2517 1.7387 0.1098 -1.0229 1.7659 0.2029 -0.7653 1.7633 0.2364 -0.4922 1.7554 0.2023 -0.2193 1.7752 0.1113 0.0398 1.8375 -0.0127 0.2778 1.9219 -0.1555 0.4982 1.9891 -0.3126 0.7145 2.0057 -0.4773 0.9344 1.9569 -0.6386 1.1520 1.8442 -0.7858 1.3555 1.6759 -0.9110 1.5337 1.4624 -1.0080 1.6778 1.2150 -1.0718 1.7804 0.9468 -1.0993 1.8362 0.6718 -1.0897 1.8416 0.4042 -1.0453 1.7950 0.1582 -0.9701 1.6969 -0.0529 -0.8679 1.5529 -0.2181 -0.7419 1.3723 -0.3288 -0.5966 1.1663 -0.3789 -0.4393 0.9460 -0.3659 -0.2775 0.7237 -0.2909 -0.1123 0.5167 -0.1594 0.0643 0.3520 0.0151 0.2528 0.2541 0.2154 0.4388 0.2210 0.4293 0.6121 0.2345 0.6489 0.7733 0.2776 0.8726 0.9251 0.3329 1.1058 1.0625 0.3855))
    ("8_13" 8 0.1973 (0.9106 0.7468 -0.9738 0.7320 0.7300 -0.8038 0.5841 0.6693 -0.6150 0.4649 0.5801 -0.4170 0.3586 0.4903 -0.2120 0.2498 0.4326 0.0026 0.1454 0.4332 0.2265 0.0692 0.4910 0.4545 0.0396 0.5861 0.6808 0.0641 0.7008 0.8984 0.1434 0.8229 1.0983 0.2730 0.9427 1.2715 0.4462 1.0526 1.4097 0.6536 1.1459 1.5067 0.8848 1.2169 1.5585 1.1283 1.2600 1.5638 1.3721 1.2700 1.5240 1.6041 1.2440 1.4425 1.8121 1.1833 1.3233 1.9854 1.0935 1.1713 2.1149 0.9818 0.9927 2.1941 0.8549 0.7958 2.2188 0.7191 0.5906 2.1865 0.5805 0.3884 2.0969 0.4466 0.2009 1.9557 0.3242 0.0389 1.7788 0.2143 -0.0950 1.5903 0.1059 -0.2140 1.4180 -0.0184 -0.3409 1.2871 -0.1654 -0.4905 1.2045 -0.3271 -0.6588 1.1472 -0.4953 -0.8315 1.0779 -0.6678 -0.9951 0.9693 -0.8391 -1.1365 0.8149 -0.9988 -1.2452 0.6222 -1.1364 -1.3165 0.4019 -1.2438 -1.3497 0.1652 -1.3153 -1.3439 -0.0754 -1.3480 -1.2973 -0.3062 -1.3424 -1.2088 -0.5138 -1.3010 -1.0809 -0.6864 -1.2285 -0.9195 -0.8149 -1.1299 -0.7326 -0.8923 -1.0102 -0.5306 -0.9150 -0.8727 -0.3263 -0.8900 -0.7206 -0.1326 -0.8428 -0.5553 0.0458 -0.8106 -0.3794 0.2171 -0.8235 -0.2069 0.3939 -0.8930 -0.0559 0.5767 -1.0173 0.0693 0.7499 -1.1882 0.1714 0.8965 -1.3957 0.2532 1.0034 -1.6276 0.3156 1.0621 -1.8710 0.3588 1.0684 -2.1126 0.3834 1.0214 -2.3393 0.3911 0.9230 -2.5395 0.3836 0.7779 -2.7026 0.3626 0.5933 -2.8204 0.3298 0.3783 -2.8866 0.2874 0.1439 -2.8980 0.2376 -0.0981 -2.8538 0.1831 -0.3353 -2.7562 0.1273 -0.5555 -2.6101 0.0737 -0.7477 -2.4230 0.0258 -0.9022 -2.2045 -0.0121 -1.0115 -1.9654 -0.0361 -1.0701 -1.7183 -0.0412 -1.0755 -1.4764 -0.0208 -1.0287 -1.2537 0.0331 -0.9359 -1.0627 0.1293 -0.8119 -0.9104 0.2731 -0.6807 -0.7950 0.4594 -0.5661 -0.7063 0.6721 -0.4754 -0.6220 0.8916 -0.3971 -0.5157 1.0991 -0.3139 -0.3729 1.2765 -0.2174 -0.1946 1.4101 -0.1102 0.0104 1.4927 0.0006 0.2309 1.5199 0.1091 0.4540 1.4893 0.2113 0.6656 1.4012 0.3039 0.8503 1.2591 0.3864 0.9933 1.0734 0.4648 1.0874 0.8632 0.5551 1.1425 0.6549 0.6768 1.1816 0.4698 0.8364 1.2161 0.3066 1.0195 1.2402 0.1415 1.2026 1.2440 -0.0473 1.3625 1.2214 -0.2630 1.4811 1.1719 -0.4954 1.5495 1.0995 -0.7314 1.5655 1.0109 -0.9594 1.5292 0.9139 -1.1695 1.4420 0.8151 -1.3516 1.3069 0.7173 -1.4945 1.1304 0.6200 -1.5877 0.9231 0.5219 -1.6247 0.6992 0.4252 -1.6047 0.4725 0.3366 -1.5296 0.2541 0.2645 -1.4024 0.0548 0.2143 -1.2304 -0.1157 0.1816 -1.0287 -0.2556 0.1511 -0.8178 -0.3820 0.1101 -0.6198 -0.5249 0.0658 -0.4500 -0.6995 0.0335 -0.2990 -0.8933 0.0074 -0.1457 -1.0862 -0.0350 0.0224 -1.2629 -0.1136 0.2046 -1.4105 -0.2343 0.3911 -1.5190 -0.3918 0.5707 -1.5830 -0.5769 0.7338 -1.6000 -0.7793 0.8725 -1.5697 -0.9882 0.9805 -1.4932 -1.1924 1.0531 -1.3739 -1.3805 1.0875 -1.2172 -1.5423 1.0826 -1.0302 -1.6699 1.0371 -0.8233 -1.7592 0.9495 -0.6100 -1.8097 0.8180 -0.4069 -1.8267 0.6432 -0.2330 -1.8263 0.4320 -0.1044 -1.8321 0.2008 -0.0158 -1.8562 -0.0317 0.0661 -1.8819 -0.2512 0.1776 -1.8787 -0.4488 0.3262 -1.8250 -0.6215 0.4946 -1.7164 -0.7686 0.6610 -1.5593 -0.8873 0.8107 -1.3638 -0.9730 0.9354 -1.1402 -1.0209 1.0297 -0.9002 -1.0281 1.0885 -0.6560 -0.9939 1.1068 -0.4211 -0.9204 1.0825 -0.2055 -0.8164 1.0198 -0.0063 -0.7012 0.9281 0.1928 -0.6016 0.8196 0.4052 -0.5438 0.7068 0.6299 -0.5456 0.6041 0.8555 -0.6071 0.5236 1.0736 -0.7064 0.4612 1.2864 -0.8131 0.3925 1.4970 -0.8985 0.2947 1.6995 -0.9433 0.1600 1.8826 -0.9410 -0.0061 2.0364 -0.8935 -0.1938 2.1536 -0.8050 -0.3928 2.2294 -0.6797 -0.5921 2.2603 -0.5230 -0.7809 2.2436 -0.3431 -0.9497 2.1782 -0.1516 -1.0918 2.0674 0.0405 -1.2013 1.9174 0.2239 -1.2723 1.7368 0.3905 -1.3001 1.5353 0.5328 -1.2821 1.3234 0.6437 -1.2193 1.1116 0.7169 -1.1148))
    ("8_14" 8 0.2097 (2.5992 -0.0932 0.6276 2.4819 -0.3188 0.5477 2.3140 -0.5085 0.4648 2.1039 -0.6511 0.3838 1.8641 -0.7404 0.3091 1.6095 -0.7817 0.2408 1.3526 -0.7921 0.1683 1.1035 -0.7894 0.0727 0.8736 -0.7845 -0.0625 0.6780 -0.7855 -0.2436 0.5366 -0.7994 -0.4687 0.4631 -0.8180 -0.7240 0.4507 -0.8182 -0.9903 0.4896 -0.7848 -1.2518 0.5739 -0.7139 -1.4945 0.6955 -0.6049 -1.7052 0.8437 -0.4597 -1.8724 1.0085 -0.2850 -1.9880 1.1826 -0.0918 -2.0465 1.3591 0.1079 -2.0447 1.5303 0.3025 -1.9824 1.6876 0.4814 -1.8627 1.8227 0.6352 -1.6920 1.9283 0.7561 -1.4792 1.9992 0.8375 -1.2355 2.0312 0.8747 -0.9735 2.0216 0.8639 -0.7075 1.9701 0.8045 -0.4529 1.8828 0.7036 -0.2219 1.7746 0.5801 -0.0112 1.6652 0.4609 0.2012 1.5694 0.3752 0.4348 1.4828 0.3455 0.6851 1.3799 0.3768 0.9289 1.2398 0.4523 1.1426 1.0567 0.5466 1.3117 0.8348 0.6368 1.4284 0.5852 0.7078 1.4891 0.3227 0.7534 1.4924 0.0628 0.7741 1.4372 -0.1788 0.7727 1.3247 -0.3927 0.7534 1.1665 -0.5883 0.7227 0.9871 -0.7924 0.6901 0.8183 -1.0255 0.6671 0.6912 -1.2826 0.6601 0.6210 -1.5480 0.6603 0.5913 -1.8135 0.6475 0.5657 -2.0709 0.6047 0.5109 -2.3054 0.5259 0.4118 -2.5022 0.4151 0.2704 -2.6511 0.2801 0.0953 -2.7455 0.1298 -0.1035 -2.7809 -0.0274 -0.3159 -2.7554 -0.1843 -0.5299 -2.6702 -0.3354 -0.7322 -2.5297 -0.4755 -0.9102 -2.3412 -0.5975 -1.0538 -2.1148 -0.6925 -1.1577 -1.8625 -0.7526 -1.2192 -1.5973 -0.7725 -1.2366 -1.3331 -0.7497 -1.2099 -1.0841 -0.6842 -1.1411 -0.8640 -0.5779 -1.0348 -0.6851 -0.4344 -0.8991 -0.5569 -0.2572 -0.7468 -0.4848 -0.0476 -0.5990 -0.4668 0.1922 -0.4846 -0.4874 0.4498 -0.4189 -0.5274 0.7116 -0.3842 -0.5801 0.9704 -0.3445 -0.6471 1.2166 -0.2673 -0.7294 1.4350 -0.1385 -0.8242 1.6111 0.0375 -0.9271 1.7360 0.2493 -1.0324 1.8040 0.4846 -1.1342 1.8121 0.7308 -1.2268 1.7599 0.9752 -1.3061 1.6503 1.2049 -1.3706 1.4890 1.4071 -1.4189 1.2843 1.5709 -1.4479 1.0460 1.6867 -1.4525 0.7868 1.7485 -1.4290 0.5214 1.7550 -1.3784 0.2640 1.7077 -1.3047 0.0280 1.6081 -1.2123 -0.1727 1.4592 -1.1065 -0.3253 1.2680 -0.9937 -0.4280 1.0491 -0.8792 -0.5019 0.8194 -0.7640 -0.5889 0.5949 -0.6501 -0.7261 0.3971 -0.5410 -0.9176 0.2475 -0.4334 -1.1404 0.1477 -0.3127 -1.3688 0.0804 -0.1610 -1.5796 0.0192 0.0279 -1.7519 -0.0562 0.2461 -1.8709 -0.1523 0.4799 -1.9305 -0.2655 0.7160 -1.9304 -0.3892 0.9433 -1.8733 -0.5164 1.1520 -1.7628 -0.6402 1.3326 -1.6025 -0.7531 1.4754 -1.3982 -0.8474 1.5716 -1.1591 -0.9151 1.6149 -0.8985 -0.9496 1.6006 -0.6324 -0.9503 1.5261 -0.3776 -0.9279 1.3940 -0.1473 -0.9041 1.2145 0.0497 -0.9041 1.0047 0.2085 -0.9462 0.7826 0.3275 -1.0333 0.5598 0.4127 -1.1531 0.3372 0.4774 -1.2858 0.1070 0.5301 -1.4105 -0.1391 0.5698 -1.5055 -0.4005 0.5920 -1.5533 -0.6669 0.5941 -1.5449 -0.9244 0.5753 -1.4788 -1.1583 0.5353 -1.3574 -1.3538 0.4747 -1.1869 -1.4980 0.3925 -0.9785 -1.5842 0.2833 -0.7513 -1.6222 0.1381 -0.5309 -1.6418 -0.0476 -0.3405 -1.6754 -0.2641 -0.1884 -1.7265 -0.4949 -0.0641 -1.7688 -0.7299 0.0555 -1.7719 -0.9604 0.1896 -1.7199 -1.1727 0.3420 -1.6132 -1.3540 0.5056 -1.4605 -1.4959 0.6719 -1.2720 -1.5918 0.8342 -1.0570 -1.6354 0.9855 -0.8242 -1.6227 1.1147 -0.5847 -1.5544 1.2091 -0.3518 -1.4361 1.2619 -0.1380 -1.2771 1.2729 0.0464 -1.0867 1.2443 0.1915 -0.8734 1.1773 0.2874 -0.6477 1.0732 0.3310 -0.4229 0.9365 0.3358 -0.2082 0.7779 0.3300 0.0028 0.6142 0.3388 0.2278 0.4711 0.3749 0.4736 0.3749 0.4465 0.7273 0.3361 0.5607 0.9677 0.3472 0.7193 1.1764 0.3950 0.9173 1.3397 0.4668 1.1454 1.4484 0.5514 1.3924 1.4979 0.6387 1.6460 1.4868 0.7200 1.8942 1.4169 0.7875 2.1254 1.2925 0.8336 2.3280 1.1203 0.8525 2.4909 0.9096 0.8440 2.6044 0.6705 0.8123 2.6620 0.4149 0.7632 2.6602 0.1558 0.7005))
    ("8_15" 8 0.1964 (1.1933 -0.3936 -1.0496 1.1742 -0.6407 -1.0745 1.1197 -0.8830 -1.0535 1.0309 -1.1066 -0.9888 0.9086 -1.2976 -0.8859 0.7581 -1.4445 -0.7523 0.5902 -1.5406 -0.5953 0.4159 -1.5838 -0.4224 0.2444 -1.5735 -0.2419 0.0837 -1.5091 -0.0627 -0.0585 -1.3914 0.1047 -0.1768 -1.2246 0.2469 -0.2709 -1.0193 0.3525 -0.3471 -0.7929 0.4248 -0.4141 -0.5620 0.4920 -0.4761 -0.3406 0.5887 -0.5230 -0.1392 0.7279 -0.5336 0.0444 0.8962 -0.4924 0.2181 1.0701 -0.3961 0.3835 1.2296 -0.2495 0.5353 1.3620 -0.0616 0.6669 1.4592 0.1567 0.7734 1.5149 0.3930 0.8520 1.5237 0.6339 0.9010 1.4828 0.8660 0.9177 1.3940 1.0774 0.8986 1.2635 1.2561 0.8413 1.0997 1.3944 0.7502 0.9134 1.4988 0.6403 0.7150 1.5944 0.5347 0.5100 1.7078 0.4587 0.3013 1.8386 0.4335 0.0908 1.9575 0.4659 -0.1257 2.0352 0.5433 -0.3493 2.0578 0.6455 -0.5754 2.0221 0.7551 -0.7962 1.9292 0.8582 -1.0031 1.7840 0.9438 -1.1865 1.5952 1.0044 -1.3374 1.3745 1.0359 -1.4486 1.1344 1.0380 -1.5155 0.8872 1.0131 -1.5347 0.6447 0.9645 -1.5041 0.4196 0.8949 -1.4230 0.2253 0.8082 -1.2934 0.0715 0.7122 -1.1225 -0.0456 0.6196 -0.9226 -0.1493 0.5462 -0.7077 -0.2704 0.5060 -0.4936 -0.4277 0.5072 -0.3006 -0.6183 0.5421 -0.1437 -0.8265 0.5848 -0.0126 -1.0388 0.6156 0.1152 -1.2481 0.6320 0.2503 -1.4547 0.6358 0.3904 -1.6613 0.6183 0.5294 -1.8669 0.5629 0.6591 -2.0638 0.4584 0.7705 -2.2411 0.3056 0.8560 -2.3894 0.1130 0.9104 -2.5023 -0.1083 0.9301 -2.5747 -0.3461 0.9130 -2.6036 -0.5879 0.8598 -2.5866 -0.8212 0.7740 -2.5226 -1.0347 0.6626 -2.4122 -1.2180 0.5350 -2.2601 -1.3616 0.3997 -2.0758 -1.4579 0.2623 -1.8717 -1.5013 0.1261 -1.6602 -1.4885 -0.0051 -1.4546 -1.4188 -0.1273 -1.2689 -1.2944 -0.2373 -1.1180 -1.1217 -0.3345 -1.0162 -0.9125 -0.4234 -0.9750 -0.6854 -0.5168 -0.9942 -0.4640 -0.6295 -1.0532 -0.2585 -0.7583 -1.1222 -0.0537 -0.8833 -1.1735 0.1682 -0.9847 -1.1903 0.4084 -1.0488 -1.1691 0.6559 -1.0690 -1.1118 0.8971 -1.0443 -1.0193 1.1184 -0.9769 -0.8930 1.3058 -0.8722 -0.7395 1.4482 -0.7372 -0.5702 1.5396 -0.5789 -0.3963 1.5783 -0.4046 -0.2266 1.5636 -0.2226 -0.0688 1.4949 -0.0425 0.0702 1.3731 0.1246 0.1853 1.2027 0.2652 0.2775 0.9949 0.3673 0.3532 0.7672 0.4362 0.4205 0.5360 0.5021 0.4827 0.3150 0.5994 0.5284 0.1142 0.7398 0.5359 -0.0696 0.9081 0.4909 -0.2439 1.0804 0.3906 -0.4094 1.2373 0.2407 -0.5611 1.3662 0.0504 -0.6923 1.4592 -0.1695 -0.7978 1.5104 -0.4065 -0.8745 1.5151 -0.6474 -0.9205 1.4709 -0.8791 -0.9327 1.3802 -1.0895 -0.9073 1.2493 -1.2667 -0.8432 1.0864 -1.4031 -0.7461 0.9016 -1.5055 -0.6318 0.7047 -1.5995 -0.5233 0.5005 -1.7118 -0.4453 0.2920 -1.8416 -0.4188 0.0810 -1.9597 -0.4507 -0.1359 -2.0372 -0.5285 -0.3595 -2.0600 -0.6320 -0.5850 -2.0246 -0.7435 -0.8049 -1.9318 -0.8487 -1.0108 -1.7864 -0.9366 -1.1931 -1.5975 -0.9998 -1.3426 -1.3765 -1.0344 -1.4525 -1.1361 -1.0399 -1.5180 -0.8885 -1.0183 -1.5358 -0.6455 -0.9730 -1.5039 -0.4200 -0.9063 -1.4216 -0.2254 -0.8213 -1.2914 -0.0713 -0.7251 -1.1208 0.0464 -0.6310 -0.9219 0.1511 -0.5556 -0.7083 0.2737 -0.5137 -0.4953 0.4323 -0.5139 -0.3033 0.6239 -0.5478 -0.1474 0.8331 -0.5887 -0.0174 1.0461 -0.6165 0.1098 1.2557 -0.6292 0.2450 1.4618 -0.6292 0.3859 1.6673 -0.6091 0.5262 1.8712 -0.5521 0.6579 2.0661 -0.4466 0.7719 2.2412 -0.2930 0.8603 2.3875 -0.0995 0.9174 2.4984 0.1225 0.9393 2.5694 0.3609 0.9242 2.5970 0.6031 0.8725 2.5790 0.8367 0.7878 2.5142 1.0504 0.6772 2.4030 1.2336 0.5501 2.2506 1.3770 0.4149 2.0666 1.4727 0.2767 1.8633 1.5153 0.1391 1.6531 1.5017 0.0060 1.4489 1.4312 -0.1181 1.2645 1.3063 -0.2297 1.1146 1.1332 -0.3279 1.0136 0.9236 -0.4168 0.9729 0.6959 -0.5089 0.9926 0.4737 -0.6199 1.0523 0.2683 -0.7483 1.1223 0.0650 -0.8753 1.1748 -0.1548 -0.9807))
    ("8_16" 8 0.2315 (-0.0014 2.2938 0.0117 0.1884 2.4991 -0.0759 0.4178 2.6517 -0.1755 0.6742 2.7446 -0.2826 0.9440 2.7733 -0.3933 1.2120 2.7355 -0.5052 1.4620 2.6322 -0.6177 1.6784 2.4686 -0.7281 1.8497 2.2542 -0.8306 1.9684 2.0009 -0.9178 2.0305 1.7220 -0.9824 2.0335 1.4314 -1.0196 1.9763 1.1442 -1.0271 1.8610 0.8758 -1.0045 1.6969 0.6382 -0.9547 1.5003 0.4319 -0.8848 1.2877 0.2458 -0.8049 1.0674 0.0683 -0.7266 0.8406 -0.1076 -0.6652 0.6130 -0.2908 -0.6405 0.4058 -0.4969 -0.6621 0.2396 -0.7313 -0.7201 0.1093 -0.9829 -0.7966 -0.0078 -1.2416 -0.8712 -0.1337 -1.5021 -0.9197 -0.2807 -1.7556 -0.9187 -0.4481 -1.9879 -0.8570 -0.6274 -2.1855 -0.7361 -0.8075 -2.3395 -0.5638 -0.9767 -2.4452 -0.3492 -1.1242 -2.4998 -0.1020 -1.2408 -2.5008 0.1668 -1.3206 -2.4443 0.4429 -1.3620 -2.3293 0.7090 -1.3677 -2.1602 0.9481 -1.3429 -1.9458 1.1462 -1.2907 -1.6980 1.2935 -1.2106 -1.4306 1.3823 -1.1027 -1.1594 1.4073 -0.9718 -0.8991 1.3747 -0.8253 -0.6526 1.3120 -0.6721 -0.4071 1.2635 -0.5265 -0.1531 1.2707 -0.4001 0.1020 1.3408 -0.2839 0.3533 1.4386 -0.1561 0.6048 1.5191 -0.0040 0.8533 1.5492 0.1711 1.0856 1.5150 0.3585 1.2884 1.4175 0.5464 1.4520 1.2634 0.7232 1.5687 1.0610 0.8763 1.6323 0.8196 0.9902 1.6413 0.5500 1.0474 1.6048 0.2652 1.0356 1.5486 -0.0221 0.9623 1.5118 -0.3034 0.8623 1.5272 -0.5784 0.7675 1.5966 -0.8472 0.6738 1.6893 -1.1095 0.5571 1.7661 -1.3674 0.4031 1.7983 -1.6146 0.2139 1.7749 -1.8369 0.0008 1.6971 -2.0222 -0.2228 1.5702 -2.1625 -0.4433 1.3996 -2.2528 -0.6463 1.1917 -2.2896 -0.8199 0.9565 -2.2712 -0.9556 0.7075 -2.1978 -1.0493 0.4601 -2.0718 -1.1007 0.2302 -1.8977 -1.1113 0.0332 -1.6812 -1.0848 -0.1150 -1.4300 -1.0306 -0.1980 -1.1545 -0.9678 -0.2050 -0.8686 -0.9249 -0.1415 -0.5860 -0.9347 -0.0308 -0.3151 -1.0162 0.0973 -0.0647 -1.1562 0.2193 0.1622 -1.3231 0.3194 0.3819 -1.4809 0.3884 0.6192 -1.5983 0.4228 0.8854 -1.6582 0.4218 1.1721 -1.6567 0.3869 1.4629 -1.5970 0.3210 1.7420 -1.4842 0.2281 1.9961 -1.3239 0.1140 2.2132 -1.1218 -0.0156 2.3811 -0.8876 -0.1555 2.4875 -0.6351 -0.2991 2.5250 -0.3792 -0.4384 2.4939 -0.1332 -0.5664 2.3995 0.0911 -0.6769 2.2467 0.2808 -0.7626 2.0407 0.4238 -0.8174 1.7909 0.5163 -0.8427 1.5139 0.5754 -0.8532 1.2266 0.6376 -0.8752 0.9407 0.7365 -0.9345 0.6714 0.8735 -1.0352 0.4325 1.0251 -1.1531 0.2104 1.1676 -1.2560 -0.0244 1.2810 -1.3194 -0.2870 1.3503 -1.3334 -0.5712 1.3679 -1.2995 -0.8616 1.3331 -1.2208 -1.1416 1.2504 -1.1001 -1.3954 1.1288 -0.9407 -1.6089 0.9801 -0.7473 -1.7712 0.8162 -0.5274 -1.8740 0.6470 -0.2911 -1.9111 0.4819 -0.0514 -1.8785 0.3287 0.1765 -1.7765 0.1887 0.3792 -1.6177 0.0486 0.5553 -1.4292 -0.1147 0.7180 -1.2479 -0.3178 0.8755 -1.1073 -0.5641 1.0065 -1.0185 -0.8429 1.0793 -0.9669 -1.1334 1.0784 -0.9301 -1.4144 1.0054 -0.8917 -1.6695 0.8695 -0.8441 -1.8861 0.6816 -0.7838 -2.0534 0.4534 -0.7079 -2.1610 0.1981 -0.6127 -2.2017 -0.0685 -0.4985 -2.1736 -0.3313 -0.3723 -2.0792 -0.5780 -0.2455 -1.9235 -0.7971 -0.1292 -1.7134 -0.9766 -0.0322 -1.4621 -1.1077 0.0421 -1.1887 -1.1967 0.1009 -0.9124 -1.2741 0.1628 -0.6535 -1.3833 0.2458 -0.4320 -1.5442 0.3504 -0.2421 -1.7344 0.4683 -0.0522 -1.9163 0.5986 0.1629 -2.0569 0.7394 0.4060 -2.1356 0.8825 0.6662 -2.1466 1.0167 0.9303 -2.0936 1.1319 1.1861 -1.9811 1.2199 1.4192 -1.8130 1.2762 1.6138 -1.5954 1.3009 1.7567 -1.3397 1.2974 1.8407 -1.0604 1.2705 1.8636 -0.7722 1.2229 1.8253 -0.4898 1.1545 1.7277 -0.2283 1.0655 1.5745 -0.0028 0.9586 1.3722 0.1727 0.8400 1.1343 0.2919 0.7172 0.8779 0.3687 0.5967 0.6175 0.4399 0.4813 0.3648 0.5456 0.3770 0.1354 0.7100 0.2993 -0.0491 0.9322 0.2515 -0.1735 1.1952 0.2182 -0.2307 1.4805 0.1844 -0.2188 1.7699 0.1411 -0.1402 2.0463 0.0842))
    ("8_17" 8 0.2096 (0.6067 -0.8184 0.1319 0.6434 -0.8719 -0.1287 0.7313 -0.9670 -0.3639 0.8777 -1.0694 -0.5645 1.0768 -1.1503 -0.7256 1.3137 -1.1931 -0.8447 1.5711 -1.1899 -0.9218 1.8322 -1.1382 -0.9586 2.0820 -1.0391 -0.9573 2.3063 -0.8954 -0.9217 2.4917 -0.7120 -0.8570 2.6274 -0.4977 -0.7683 2.7065 -0.2653 -0.6591 2.7264 -0.0292 -0.5322 2.6870 0.1962 -0.3913 2.5911 0.3979 -0.2418 2.4435 0.5643 -0.0911 2.2514 0.6854 0.0525 2.0245 0.7534 0.1792 1.7756 0.7688 0.2794 1.5162 0.7495 0.3484 1.2508 0.7305 0.3893 0.9834 0.7494 0.4102 0.7277 0.8308 0.4167 0.5030 0.9778 0.4133 0.3147 1.1697 0.4026 0.1425 1.3757 0.3821 -0.0447 1.5661 0.3487 -0.2631 1.7155 0.3018 -0.5083 1.8073 0.2419 -0.7664 1.8344 0.1725 -1.0221 1.7962 0.0994 -1.2615 1.6957 0.0301 -1.4732 1.5401 -0.0264 -1.6476 1.3388 -0.0617 -1.7759 1.1029 -0.0701 -1.8492 0.8452 -0.0497 -1.8635 0.5803 -0.0066 -1.8281 0.3183 0.0434 -1.7701 0.0577 0.0782 -1.7245 -0.2073 0.0769 -1.7090 -0.4701 0.0234 -1.7079 -0.7130 -0.0912 -1.6911 -0.9220 -0.2593 -1.6355 -1.0918 -0.4599 -1.5290 -1.2211 -0.6699 -1.3710 -1.3081 -0.8690 -1.1713 -1.3501 -1.0437 -0.9450 -1.3438 -1.1885 -0.7075 -1.2872 -1.3009 -0.4728 -1.1814 -1.3779 -0.2531 -1.0313 -1.4154 -0.0599 -0.8446 -1.4092 0.0968 -0.6332 -1.3553 0.2121 -0.4136 -1.2519 0.2926 -0.2001 -1.1092 0.3567 0.0113 -0.9552 0.4275 0.2369 -0.8271 0.5192 0.4793 -0.7565 0.6301 0.7237 -0.7363 0.7521 0.9631 -0.7191 0.8750 1.1952 -0.6616 0.9866 1.4101 -0.5452 1.0792 1.5949 -0.3736 1.1511 1.7396 -0.1588 1.2002 1.8355 0.0873 1.2219 1.8758 0.3520 1.2103 1.8595 0.6199 1.1641 1.7918 0.8759 1.0865 1.6787 1.1070 0.9829 1.5254 1.3019 0.8593 1.3383 1.4500 0.7228 1.1261 1.5425 0.5813 0.8998 1.5725 0.4426 0.6725 1.5365 0.3114 0.4589 1.4395 0.1812 0.2675 1.3022 0.0343 0.0942 1.1578 -0.1448 -0.0698 1.0425 -0.3593 -0.2187 0.9799 -0.6013 -0.3350 0.9741 -0.8561 -0.4098 1.0161 -1.1126 -0.4475 1.0881 -1.3711 -0.4609 1.1622 -1.6366 -0.4609 1.2056 -1.9049 -0.4524 1.1938 -2.1624 -0.4368 1.1188 -2.3943 -0.4152 0.9847 -2.5882 -0.3896 0.8005 -2.7343 -0.3625 0.5766 -2.8249 -0.3357 0.3250 -2.8551 -0.3098 0.0592 -2.8233 -0.2834 -0.2063 -2.7310 -0.2531 -0.4568 -2.5833 -0.2167 -0.6783 -2.3882 -0.1762 -0.8586 -2.1562 -0.1382 -0.9888 -1.8994 -0.1113 -1.0632 -1.6313 -0.1030 -1.0786 -1.3668 -0.1190 -1.0343 -1.1217 -0.1637 -0.9337 -0.9107 -0.2419 -0.7871 -0.7449 -0.3613 -0.6127 -0.6304 -0.5292 -0.4372 -0.5622 -0.7394 -0.2841 -0.5160 -0.9749 -0.1625 -0.4537 -1.2189 -0.0675 -0.3453 -1.4514 0.0125 -0.1822 -1.6524 0.0844 0.0276 -1.8079 0.1477 0.2702 -1.9109 0.2000 0.5318 -1.9579 0.2401 0.7987 -1.9461 0.2695 1.0564 -1.8731 0.2901 1.2894 -1.7398 0.3017 1.4836 -1.5542 0.3006 1.6304 -1.3299 0.2813 1.7246 -1.0819 0.2385 1.7626 -0.8260 0.1659 1.7458 -0.5819 0.0552 1.6897 -0.3714 -0.1018 1.6270 -0.2081 -0.3057 1.5869 -0.0901 -0.5439 1.5656 -0.0054 -0.7986 1.5318 0.0661 -1.0559 1.4583 0.1448 -1.3023 1.3349 0.2395 -1.5214 1.1652 0.3481 -1.6991 0.9568 0.4620 -1.8248 0.7201 0.5704 -1.8907 0.4690 0.6660 -1.8929 0.2200 0.7469 -1.8324 -0.0120 0.8134 -1.7143 -0.2150 0.8644 -1.5457 -0.3784 0.8964 -1.3347 -0.4939 0.9049 -1.0922 -0.5621 0.8861 -0.8327 -0.5995 0.8399 -0.5702 -0.6322 0.7743 -0.3111 -0.6795 0.7133 -0.0532 -0.7463 0.6903 0.2063 -0.8261 0.7125 0.4623 -0.9021 0.7477 0.7183 -0.9547 0.7577 0.9818 -0.9708 0.7207 1.2474 -0.9485 0.6312 1.4997 -0.8937 0.4925 1.7232 -0.8113 0.3131 1.9055 -0.7006 0.1070 2.0376 -0.5598 -0.1085 2.1149 -0.3924 -0.3177 2.1353 -0.2081 -0.5097 2.0984 -0.0193 -0.6768 2.0054 0.1612 -0.8127 1.8599 0.3224 -0.9107 1.6686 0.4543 -0.9644 1.4408 0.5476 -0.9699 1.1889 0.5971 -0.9320 0.9274 0.6089 -0.8718 0.6653 0.6032 -0.8231 0.4006))
    ("8_18" 8 0.2526 (1.2955 1.3539 1.7748 1.2063 1.6648 1.7391 1.0750 1.9491 1.6505 0.9056 2.1908 1.5136 0.7069 2.3738 1.3325 0.4951 2.4869 1.1130 0.2892 2.5273 0.8643 0.1045 2.4971 0.5982 -0.0498 2.3982 0.3293 -0.1677 2.2319 0.0758 -0.2484 2.0062 -0.1442 -0.3048 1.7413 -0.3255 -0.3668 1.4650 -0.4871 -0.4660 1.2104 -0.6640 -0.6128 1.0124 -0.8760 -0.7954 0.8760 -1.1087 -1.0043 0.7663 -1.3336 -1.2316 0.6357 -1.5268 -1.4607 0.4556 -1.6715 -1.6728 0.2244 -1.7571 -1.8548 -0.0443 -1.7813 -1.9975 -0.3348 -1.7468 -2.0932 -0.6330 -1.6583 -2.1342 -0.9243 -1.5194 -2.1150 -1.1910 -1.3342 -2.0389 -1.4141 -1.1101 -1.9177 -1.5794 -0.8574 -1.7639 -1.6792 -0.5885 -1.5848 -1.7083 -0.3185 -1.3849 -1.6639 -0.0657 -1.1703 -1.5534 0.1526 -0.9452 -1.4038 0.3349 -0.7077 -1.2584 0.5043 -0.4624 -1.1627 0.6955 -0.2292 -1.1424 0.9213 -0.0136 -1.1847 1.1618 0.2092 -1.2555 1.3889 0.4652 -1.3168 1.5805 0.7582 -1.3413 1.7198 1.0733 -1.3193 1.7972 1.3914 -1.2520 1.8117 1.6950 -1.1439 1.7667 1.9691 -0.9997 1.6669 2.1980 -0.8246 1.5158 2.3654 -0.6275 1.3186 2.4610 -0.4233 1.0841 2.4839 -0.2293 0.8238 2.4368 -0.0582 0.5511 2.3213 0.0822 0.2813 2.1392 0.1864 0.0326 1.9014 0.2543 -0.1790 1.6305 0.3023 -0.3537 1.3544 0.3624 -0.5162 1.1078 0.4640 -0.7026 0.9234 0.6124 -0.9256 0.7993 0.7960 -1.1642 0.6969 1.0087 -1.3891 0.5701 1.2420 -1.5774 0.3932 1.4786 -1.7137 0.1668 1.6997 -1.7890 -0.0956 1.8916 -1.8017 -0.3796 2.0437 -1.7557 -0.6719 2.1470 -1.6567 -0.9581 2.1935 -1.5091 -1.2201 2.1787 -1.3169 -1.4390 2.1068 -1.0872 -1.6005 1.9894 -0.8304 -1.6970 1.8376 -0.5591 -1.7236 1.6583 -0.2890 -1.6776 1.4560 -0.0384 -1.5649 1.2378 0.1752 -1.4097 1.0096 0.3484 -1.2520 0.7695 0.5027 -1.1366 0.5180 0.6740 -1.0959 0.2718 0.8823 -1.1277 0.0436 1.1124 -1.2032 -0.1825 1.3348 -1.2841 -0.4344 1.5247 -1.3364 -0.7231 1.6654 -1.3421 -1.0378 1.7472 -1.2985 -1.3596 1.7684 -1.2092 -1.6704 1.7318 -1.0778 -1.9544 1.6426 -0.9080 -2.1956 1.5052 -0.7089 -2.3780 1.3239 -0.4967 -2.4904 1.1044 -0.2905 -2.5299 0.8559 -0.1053 -2.4989 0.5901 0.0495 -2.3990 0.3220 0.1680 -2.2317 0.0694 0.2490 -2.0053 -0.1499 0.3055 -1.7399 -0.3304 0.3678 -1.4632 -0.4912 0.4674 -1.2082 -0.6673 0.6148 -1.0097 -0.8784 0.7979 -0.8727 -1.1103 1.0074 -0.7622 -1.3343 1.2350 -0.6309 -1.5268 1.4639 -0.4501 -1.6706 1.6758 -0.2182 -1.7555 1.8574 0.0507 -1.7787 2.0000 0.3411 -1.7428 2.0959 0.6388 -1.6528 2.1368 0.9295 -1.5127 2.1173 1.1955 -1.3264 2.0408 1.4178 -1.1016 1.9194 1.5822 -0.8485 1.7653 1.6809 -0.5794 1.5858 1.7089 -0.3095 1.3855 1.6635 -0.0572 1.1703 1.5523 0.1602 0.9446 1.4023 0.3413 0.7065 1.2566 0.5097 0.4608 1.1605 0.7001 0.2273 1.1396 0.9255 0.0112 1.1811 1.1658 -0.2120 1.2511 1.3929 -0.4683 1.3117 1.5842 -0.7616 1.3359 1.7228 -1.0770 1.3138 1.7994 -1.3951 1.2468 1.8129 -1.6987 1.1388 1.7670 -1.9725 0.9948 1.6662 -2.2011 0.8201 1.5142 -2.3681 0.6236 1.3161 -2.4632 0.4202 1.0807 -2.4856 0.2270 0.8198 -2.4380 0.0567 0.5466 -2.3219 -0.0831 0.2768 -2.1392 -0.1867 0.0284 -1.9009 -0.2541 -0.1830 -1.6297 -0.3014 -0.3573 -1.3533 -0.3609 -0.5197 -1.1064 -0.4617 -0.7060 -0.9217 -0.6094 -0.9292 -0.7972 -0.7924 -1.1681 -0.6944 -1.0045 -1.3933 -0.5674 -1.2373 -1.5821 -0.3904 -1.4736 -1.7188 -0.1639 -1.6944 -1.7945 0.0987 -1.8862 -1.8075 0.3827 -2.0384 -1.7614 0.6747 -2.1420 -1.6621 0.9606 -2.1890 -1.5141 1.2222 -2.1750 -1.3213 1.4406 -2.1039 -1.0909 1.6018 -1.9873 -0.8334 1.6978 -1.8364 -0.5616 1.7241 -1.6577 -0.2910 1.6777 -1.4561 -0.0399 1.5647 -1.2386 0.1741 1.4092 -1.0108 0.3477 1.2512 -0.7712 0.5023 1.1353 -0.5202 0.6742 1.0941 -0.2746 0.8830 1.1255 -0.0470 1.1139 1.2007 0.1783 1.3370 1.2816 0.4296 1.5278 1.3337 0.7178 1.6695 1.3391 1.0322 1.7525))
    ("8_19" 8 0.2338 (2.8819 0.0000 0.0000 2.8644 0.2567 0.1008 2.8121 0.5090 0.2004 2.7258 0.7526 0.2979 2.6064 0.9832 0.3921 2.4556 1.1966 0.4818 2.2754 1.3885 0.5656 2.0685 1.5548 0.6420 1.8381 1.6915 0.7095 1.5884 1.7951 0.7661 1.3241 1.8624 0.8096 1.0508 1.8908 0.8377 0.7751 1.8790 0.8476 0.5042 1.8271 0.8361 0.2456 1.7372 0.8001 0.0066 1.6145 0.7364 -0.2071 1.4668 0.6425 -0.3931 1.3053 0.5178 -0.5544 1.1415 0.3644 -0.6991 0.9850 0.1885 -0.8391 0.8391 0.0000 -0.9850 0.6991 -0.1885 -1.1415 0.5544 -0.3644 -1.3053 0.3931 -0.5178 -1.4668 0.2071 -0.6425 -1.6145 -0.0066 -0.7364 -1.7372 -0.2456 -0.8001 -1.8271 -0.5042 -0.8361 -1.8790 -0.7751 -0.8476 -1.8908 -1.0508 -0.8377 -1.8624 -1.3241 -0.8096 -1.7951 -1.5884 -0.7661 -1.6915 -1.8381 -0.7095 -1.5548 -2.0685 -0.6420 -1.3885 -2.2754 -0.5656 -1.1966 -2.4556 -0.4818 -0.9832 -2.6064 -0.3921 -0.7526 -2.7258 -0.2979 -0.5090 -2.8121 -0.2004 -0.2567 -2.8644 -0.1008 0.0000 -2.8819 0.0000 0.2567 -2.8644 0.1008 0.5090 -2.8121 0.2004 0.7526 -2.7258 0.2979 0.9832 -2.6064 0.3921 1.1966 -2.4556 0.4818 1.3885 -2.2754 0.5656 1.5548 -2.0685 0.6420 1.6915 -1.8381 0.7095 1.7951 -1.5884 0.7661 1.8624 -1.3241 0.8096 1.8908 -1.0508 0.8377 1.8790 -0.7751 0.8476 1.8271 -0.5042 0.8361 1.7372 -0.2456 0.8001 1.6145 -0.0066 0.7364 1.4668 0.2071 0.6425 1.3053 0.3931 0.5178 1.1415 0.5544 0.3644 0.9850 0.6991 0.1885 0.8391 0.8391 0.0000 0.6991 0.9850 -0.1885 0.5544 1.1415 -0.3644 0.3931 1.3053 -0.5178 0.2071 1.4668 -0.6425 -0.0066 1.6145 -0.7364 -0.2456 1.7372 -0.8001 -0.5042 1.8271 -0.8361 -0.7751 1.8790 -0.8476 -1.0508 1.8908 -0.8377 -1.3241 1.8624 -0.8096 -1.5884 1.7951 -0.7661 -1.8381 1.6915 -0.7095 -2.0685 1.5548 -0.6420 -2.2754 1.3885 -0.5656 -2.4556 1.1966 -0.4818 -2.6064 0.9832 -0.3921 -2.7258 0.7526 -0.2979 -2.8121 0.5090 -0.2004 -2.8644 0.2567 -0.1008 -2.8819 0.0000 0.0000 -2.8644 -0.2567 0.1008 -2.8121 -0.5090 0.2004 -2.7258 -0.7526 0.2979 -2.6064 -0.9832 0.3921 -2.4556 -1.1966 0.4818 -2.2754 -1.3885 0.5656 -2.0685 -1.5548 0.6420 -1.8381 -1.6915 0.7095 -1.5884 -1.7951 0.7661 -1.3241 -1.8624 0.8096 -1.0508 -1.8908 0.8377 -0.7751 -1.8790 0.8476 -0.5042 -1.8271 0.8361 -0.2456 -1.7372 0.8001 -0.0066 -1.6145 0.7364 0.2071 -1.4668 0.6425 0.3931 -1.3053 0.5178 0.5544 -1.1415 0.3644 0.6991 -0.9850 0.1885 0.8391 -0.8391 0.0000 0.9850 -0.6991 -0.1885 1.1415 -0.5544 -0.3644 1.3053 -0.3931 -0.5178 1.4668 -0.2071 -0.6425 1.6145 0.0066 -0.7364 1.7372 0.2456 -0.8001 1.8271 0.5042 -0.8361 1.8790 0.7751 -0.8476 1.8908 1.0508 -0.8377 1.8624 1.3241 -0.8096 1.7951 1.5884 -0.7661 1.6915 1.8381 -0.7095 1.5548 2.0685 -0.6420 1.3885 2.2754 -0.5656 1.1966 2.4556 -0.4818 0.9832 2.6064 -0.3921 0.7526 2.7258 -0.2979 0.5090 2.8121 -0.2004 0.2567 2.8644 -0.1008 0.0000 2.8819 0.0000 -0.2567 2.8644 0.1008 -0.5090 2.8121 0.2004 -0.7526 2.7258 0.2979 -0.9832 2.6064 0.3921 -1.1966 2.4556 0.4818 -1.3885 2.2754 0.5656 -1.5548 2.0685 0.6420 -1.6915 1.8381 0.7095 -1.7951 1.5884 0.7661 -1.8624 1.3241 0.8096 -1.8908 1.0508 0.8377 -1.8790 0.7751 0.8476 -1.8271 0.5042 0.8361 -1.7372 0.2456 0.8001 -1.6145 0.0066 0.7364 -1.4668 -0.2071 0.6425 -1.3053 -0.3931 0.5178 -1.1415 -0.5544 0.3644 -0.9850 -0.6991 0.1885 -0.8391 -0.8391 0.0000 -0.6991 -0.9850 -0.1885 -0.5544 -1.1415 -0.3644 -0.3931 -1.3053 -0.5178 -0.2071 -1.4668 -0.6425 0.0066 -1.6145 -0.7364 0.2456 -1.7372 -0.8001 0.5042 -1.8271 -0.8361 0.7751 -1.8790 -0.8476 1.0508 -1.8908 -0.8377 1.3241 -1.8624 -0.8096 1.5884 -1.7951 -0.7661 1.8381 -1.6915 -0.7095 2.0685 -1.5548 -0.6420 2.2754 -1.3885 -0.5656 2.4556 -1.1966 -0.4818 2.6064 -0.9832 -0.3921 2.7258 -0.7526 -0.2979 2.8121 -0.5090 -0.2004 2.8644 -0.2567 -0.1008))
    ("8_20" 8 0.2538 (-0.5905 1.6551 0.9543 -0.5026 1.8070 1.1681 -0.3724 1.9252 1.3816 -0.2047 2.0052 1.5865 -0.0064 2.0432 1.7756 0.2140 2.0367 1.9424 0.4471 1.9846 2.0820 0.6824 1.8876 2.1902 0.9102 1.7490 2.2636 1.1216 1.5741 2.2985 1.3091 1.3709 2.2916 1.4668 1.1488 2.2438 1.5953 0.9172 2.1631 1.7040 0.6827 2.0636 1.8055 0.4474 1.9583 1.9070 0.2119 1.8535 2.0091 -0.0234 1.7489 2.1071 -0.2569 1.6367 2.1908 -0.4843 1.5028 2.2486 -0.6973 1.3359 2.2722 -0.8866 1.1357 2.2581 -1.0453 0.9097 2.2060 -1.1681 0.6674 2.1180 -1.2504 0.4184 1.9987 -1.2879 0.1717 1.8545 -1.2766 -0.0640 1.6950 -1.2122 -0.2805 1.5348 -1.0925 -0.4713 1.3929 -0.9230 -0.6375 1.2807 -0.7241 -0.7941 1.1889 -0.5269 -0.9654 1.0975 -0.3594 -1.1657 0.9980 -0.2319 -1.3903 0.8923 -0.1335 -1.6266 0.7820 -0.0451 -1.8649 0.6623 0.0485 -2.0964 0.5222 0.1562 -2.3095 0.3524 0.2782 -2.4906 0.1513 0.4080 -2.6291 -0.0759 0.5381 -2.7185 -0.3200 0.6626 -2.7558 -0.5712 0.7772 -2.7399 -0.8198 0.8774 -2.6718 -1.0563 0.9593 -2.5540 -1.2718 1.0191 -2.3912 -1.4585 1.0531 -2.1901 -1.6100 1.0584 -1.9587 -1.7212 1.0330 -1.7068 -1.7888 0.9758 -1.4447 -1.8121 0.8865 -1.1840 -1.7944 0.7639 -0.9367 -1.7432 0.6064 -0.7153 -1.6702 0.4132 -0.5313 -1.5907 0.1879 -0.3920 -1.5241 -0.0615 -0.2921 -1.4885 -0.3230 -0.2088 -1.4892 -0.5815 -0.1099 -1.5179 -0.8201 0.0269 -1.5616 -1.0255 0.2068 -1.6076 -1.1892 0.4249 -1.6441 -1.3074 0.6723 -1.6608 -1.3791 0.9389 -1.6496 -1.4051 1.2141 -1.6065 -1.3872 1.4867 -1.5313 -1.3272 1.7460 -1.4263 -1.2282 1.9819 -1.2953 -1.0942 2.1854 -1.1435 -0.9304 2.3485 -0.9766 -0.7432 2.4650 -0.8009 -0.5398 2.5304 -0.6229 -0.3284 2.5419 -0.4490 -0.1177 2.4987 -0.2846 0.0829 2.4025 -0.1326 0.2635 2.2584 0.0083 0.4166 2.0759 0.1419 0.5418 1.8682 0.2743 0.6494 1.6500 0.4104 0.7595 1.4353 0.5470 0.8885 1.2319 0.6710 1.0317 1.0298 0.7701 1.1649 0.8085 0.8357 1.2676 0.5602 0.8605 1.3350 0.2931 0.8415 1.3702 0.0195 0.7794 1.3752 -0.2500 0.6770 1.3504 -0.5058 0.5384 1.2955 -0.7388 0.3689 1.2105 -0.9402 0.1762 1.0959 -1.1022 -0.0272 0.9507 -1.2207 -0.2230 0.7725 -1.3009 -0.3937 0.5629 -1.3605 -0.5416 0.3370 -1.4221 -0.6937 0.1174 -1.4952 -0.8758 -0.0774 -1.5690 -1.0943 -0.2373 -1.6252 -1.3409 -0.3601 -1.6494 -1.6022 -0.4490 -1.6326 -1.8647 -0.5096 -1.5696 -2.1157 -0.5459 -1.4593 -2.3446 -0.5596 -1.3047 -2.5423 -0.5513 -1.1114 -2.7009 -0.5220 -0.8867 -2.8137 -0.4744 -0.6387 -2.8756 -0.4127 -0.3763 -2.8836 -0.3416 -0.1092 -2.8372 -0.2658 0.1528 -2.7382 -0.1897 0.3995 -2.5904 -0.1176 0.6219 -2.3996 -0.0546 0.8119 -2.1732 -0.0059 0.9632 -1.9203 0.0220 1.0717 -1.6518 0.0193 1.1380 -1.3803 -0.0247 1.1669 -1.1193 -0.1162 1.1686 -0.8768 -0.2493 1.1587 -0.6455 -0.4016 1.1531 -0.4051 -0.5388 1.1568 -0.1440 -0.6298 1.1564 0.1293 -0.6624 1.1316 0.3977 -0.6405 1.0694 0.6452 -0.5711 0.9680 0.8620 -0.4612 0.8359 1.0521 -0.3215 0.6909 1.2366 -0.1679 0.5528 1.4391 -0.0269 0.4274 1.6637 0.0721 0.3000 1.8943 0.1164 0.1539 2.1107 0.1089 -0.0180 2.2985 0.0576 -0.2145 2.4482 -0.0301 -0.4298 2.5536 -0.1481 -0.6567 2.6099 -0.2895 -0.8876 2.6146 -0.4476 -1.1145 2.5671 -0.6155 -1.3291 2.4692 -0.7859 -1.5237 2.3246 -0.9520 -1.6910 2.1387 -1.1073 -1.8246 1.9191 -1.2464 -1.9190 1.6743 -1.3646 -1.9702 1.4140 -1.4577 -1.9761 1.1476 -1.5212 -1.9369 0.8848 -1.5502 -1.8557 0.6349 -1.5406 -1.7377 0.4072 -1.4918 -1.5885 0.2113 -1.4079 -1.4122 0.0558 -1.2946 -1.2135 -0.0523 -1.1561 -0.9999 -0.1092 -0.9932 -0.7838 -0.1187 -0.8045 -0.5819 -0.0978 -0.5901 -0.4081 -0.0751 -0.3549 -0.2639 -0.0777 -0.1057 -0.1436 -0.1239 0.1468 -0.0403 -0.2181 0.3892 0.0542 -0.3423 0.6173 0.1503 -0.4678 0.8384 0.2602 -0.5678 1.0582 0.3953 -0.6247 1.2733 0.5596 -0.6321 1.4750 0.7486))
    ("8_21" 8 0.2284 (-0.4881 0.6103 0.9958 -0.4919 0.3703 1.0912 -0.4786 0.1176 1.1433 -0.4327 -0.1362 1.1547 -0.3513 -0.3798 1.1275 -0.2380 -0.6030 1.0639 -0.0983 -0.7967 0.9658 0.0591 -0.9530 0.8336 0.2189 -1.0656 0.6651 0.3616 -1.1323 0.4606 0.4768 -1.1624 0.2312 0.5744 -1.1799 -0.0077 0.6812 -1.2086 -0.2414 0.8245 -1.2530 -0.4515 1.0122 -1.2983 -0.6227 1.2350 -1.3271 -0.7500 1.4793 -1.3283 -0.8337 1.7323 -1.2969 -0.8749 1.9822 -1.2321 -0.8747 2.2183 -1.1353 -0.8348 2.4303 -1.0094 -0.7581 2.6092 -0.8587 -0.6486 2.7475 -0.6890 -0.5115 2.8394 -0.5071 -0.3530 2.8810 -0.3200 -0.1798 2.8708 -0.1360 0.0011 2.8092 0.0368 0.1828 2.6989 0.1912 0.3580 2.5443 0.3211 0.5190 2.3514 0.4229 0.6572 2.1276 0.4950 0.7640 1.8822 0.5362 0.8331 1.6258 0.5437 0.8625 1.3693 0.5149 0.8530 1.1242 0.4506 0.8034 0.9017 0.3590 0.7098 0.7083 0.2580 0.5716 0.5355 0.1670 0.4022 0.3577 0.1011 0.2265 0.1571 0.0722 0.0664 -0.0580 0.0903 -0.0753 -0.2661 0.1610 -0.2109 -0.4518 0.2793 -0.3460 -0.6239 0.4275 -0.4696 -0.8076 0.5824 -0.5646 -1.0181 0.7213 -0.6201 -1.2536 0.8254 -0.6384 -1.5048 0.8844 -0.6284 -1.7608 0.8951 -0.5961 -2.0108 0.8576 -0.5433 -2.2441 0.7749 -0.4695 -2.4503 0.6515 -0.3751 -2.6206 0.4922 -0.2641 -2.7483 0.3025 -0.1441 -2.8291 0.0890 -0.0234 -2.8602 -0.1401 0.0918 -2.8401 -0.3750 0.1971 -2.7693 -0.6058 0.2889 -2.6510 -0.8229 0.3635 -2.4900 -1.0176 0.4171 -2.2931 -1.1820 0.4469 -2.0687 -1.3097 0.4505 -1.8264 -1.3958 0.4265 -1.5771 -1.4377 0.3739 -1.3322 -1.4344 0.2919 -1.1049 -1.3885 0.1785 -0.9093 -1.3083 0.0304 -0.7568 -1.2105 -0.1536 -0.6438 -1.1149 -0.3655 -0.5451 -1.0288 -0.5885 -0.4323 -0.9398 -0.8034 -0.2924 -0.8287 -0.9899 -0.1328 -0.6854 -1.1336 0.0289 -0.5095 -1.2313 0.1784 -0.3056 -1.2841 0.3065 -0.0816 -1.2929 0.4070 0.1538 -1.2582 0.4755 0.3908 -1.1817 0.5094 0.6191 -1.0659 0.5119 0.8279 -0.9140 0.4973 1.0072 -0.7285 0.4920 1.1516 -0.5144 0.5167 1.2660 -0.2840 0.5644 1.3691 -0.0516 0.6042 1.4802 0.1785 0.6064 1.6035 0.4055 0.5577 1.7303 0.6251 0.4581 1.8476 0.8325 0.3130 1.9431 1.0236 0.1299 2.0088 1.1934 -0.0828 2.0396 1.3366 -0.3155 2.0331 1.4483 -0.5582 1.9887 1.5246 -0.8004 1.9077 1.5630 -1.0319 1.7931 1.5623 -1.2427 1.6494 1.5228 -1.4241 1.4823 1.4460 -1.5682 1.2988 1.3354 -1.6694 1.1054 1.1974 -1.7248 0.9065 1.0420 -1.7360 0.7048 0.8809 -1.7105 0.5026 0.7218 -1.6641 0.3036 0.5632 -1.6187 0.1136 0.3937 -1.5960 -0.0571 0.2012 -1.6101 -0.2017 -0.0124 -1.6610 -0.3322 -0.2297 -1.7328 -0.4786 -0.4302 -1.7973 -0.6618 -0.6003 -1.8293 -0.8794 -0.7354 -1.8165 -1.1163 -0.8372 -1.7564 -1.3570 -0.9085 -1.6514 -1.5891 -0.9512 -1.5060 -1.8020 -0.9656 -1.3263 -1.9870 -0.9516 -1.1207 -2.1370 -0.9080 -0.8987 -2.2465 -0.8344 -0.6707 -2.3159 -0.7345 -0.4436 -2.3549 -0.6171 -0.2189 -2.3797 -0.4914 0.0049 -2.4021 -0.3635 0.2288 -2.4244 -0.2359 0.4545 -2.4389 -0.1103 0.6829 -2.4292 0.0104 0.9108 -2.3784 0.1209 1.1297 -2.2798 0.2160 1.3292 -2.1353 0.2935 1.5000 -1.9508 0.3526 1.6343 -1.7338 0.3920 1.7263 -1.4931 0.4086 1.7722 -1.2393 0.3970 1.7720 -0.9856 0.3492 1.7340 -0.7473 0.2576 1.6791 -0.5338 0.1228 1.6344 -0.3359 -0.0375 1.6158 -0.1295 -0.1919 1.6249 0.0983 -0.3133 1.6549 0.3415 -0.3955 1.6945 0.5908 -0.4517 1.7290 0.8426 -0.4999 1.7424 1.0958 -0.5509 1.7215 1.3475 -0.6055 1.6586 1.5926 -0.6578 1.5514 1.8239 -0.6992 1.4019 2.0333 -0.7218 1.2159 2.2124 -0.7216 1.0011 2.3538 -0.6974 0.7668 2.4517 -0.6505 0.5227 2.5022 -0.5831 0.2790 2.5033 -0.4977 0.0461 2.4550 -0.3971 -0.1659 2.3597 -0.2846 -0.3476 2.2218 -0.1635 -0.4909 2.0484 -0.0367 -0.5885 1.8488 0.0950 -0.6353 1.6358 0.2332 -0.6307 1.4232 0.3799 -0.5864 1.2216 0.5356 -0.5307 1.0292 0.6992 -0.4947 0.8298 0.8598))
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
