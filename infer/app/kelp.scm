;@id=kelp
;@title=发光水草
;@version=2026-12-18
;; ============================================================================
;; 发光水草（kelp）—— 灵机 App：640 根「草叶/发丝」铺满整屏，随风摆动、可用手指搅动
;;
;; 一、模型：悬臂梁的单模弯曲（不再是逐节点 Verlet 链）
;;   上一版是 34 根 × 22 节点 = 748 节点的位置型 Verlet 链，实测 **9.4µs/节点**
;;   （4 读 + 4 写列表、3 次三角函数、1 次 sqrt、1 次除法、2 次 native 画线）。
;;   要"草地/毛皮"的密度（几千节点）根本不够。而草地/毛皮的力学其实是**弯曲刚度
;;   主导**（不是链条张力主导），所以换成：
;;     · 每根只维护**一个弯曲自由度** b（根到梢的总转角，弧度）+ 速度 bv，
;;           b'' = K1·(b* − b) − K2·b'     （K1 弹簧、K2 阻尼 ⇒ 带惯性的回弹摆动）
;;       b* 是该根所在位置的流场平衡弯角（两条低频正弦 + 逐根相位/增益）。
;;     · 形状由**沿弧长行走**生成：每节点把方向角加一点（曲率向梢部增大 ⇒ 草叶的弧线），
;;       位置一步步走出来 —— 不存任何节点状态、没有长度约束要解。
;;   结果：每节点约 2.4µs（含 1 次画线调用），比 Verlet 版快约 4 倍；
;;   每根还有 ~5µs 的"根级"开销（2 次三角函数求流场 + 6 读 2 写列表 + 调色分支）。
;;   本轮把其中三处压掉，换来更多根数：
;;     · 倾斜角 lean0 = 0.22sin(ph) 挪到 build 里预计算（省 1 次 trig/根），
;;       并把它折进流场相位里保住"逐根不同"；
;;     · 调色抖动改成按编号的低价散列（省 1 次 trig/根）；
;;     · 循环改成"行外层、列内层"，根的 y 每行只取一次（省 1 次列表读/根）。
;;   现行配置 50 列 × 25 行 = **1250 根**，每根 4~5 节（L0=4.5）⇒ 约 **5600 段/帧**。
;;   本轮又压掉两处根级开销：
;;     · 画线改成"先画再推进"，上一落笔点就是 (x,y) ⇒ 去掉 lx2/ly2 两个变量；
;;     · 弯曲积分改成半步欧拉（bv 先更新、b 再用新 bv）⇒ 去掉 nb/nv 两个变量。
;;
;; 二、宿主时间片（**性能上的硬墙，必须先知道**）
;;   宿主每帧只驱动解释器**一个时间片**（ui_scheme_app.c 的 MB_TIMESLICE_TICKS，
;;   默认 312500 条 VM 指令）。本 App 约 125 条指令/节点 ⇒ 默认预算只够 ~2500 节点；
;;   超出不会被"稍微拖慢"，而是整帧被拆到后续帧：实测节点数 2400 → 2900 时每拍
;;   耗时从 6.5ms **跳到 19ms**（一帧跨了三帧），帧率断崖。
;;   ⇒ 启动时 `(App.set_timeslice 900000)` 把本 App 的单帧预算提到 2.2 倍
;;     （夹取范围 [31250, 1250000]，只影响本 App 的运行时），钳住 ~5200 节点的上限。
;;   `(Diag.timeslice)` 会随诊断行一起打印，方便复核。
;;
;; 三、观感（"草地/毛皮"）
;;   根节点铺满整屏（50 列 × 25 行，行内/列内都带抖动），按**从上到下**顺序绘制，于是
;;   下方的叶压住上方的 ⇒ 层次；长度 4~5 节（L0=4.5 ⇒ 18~22px，短毛最像毛皮），
;;   **柔软**：曲率沿叶身额外叠一个 S 形调制 (0.55+0.9u) ⇒ 同一根上"先弯后回"，
;;   加上平衡弯角幅值 BMAX=0.95、静态下垂 DROOP=0.16，看起来是软的毛而不是硬弧；
;;   色相沿 x 从青到洋红，亮度沿叶从根到梢递增；相位/增益/倾角逐根不同，
;;   整片像被风扫过的草地。每根两根参数（b、bv）就够 —— 数量上去了，成本没崩。
;;
;; 四、交互（Touch）
;;   ① 拖动 = 搅棒：按手指到**根节点**的距离衰减，把该根的平衡弯角推向"离开手指"
;;      的方向并略微抬升；b 是二阶系统，所以松手后会带惯性弹回。
;;   ② 点按 = 激波：扩张光环扫过时，环带内的根获得一次同向弯角冲击。
;;   两种交互都是 O(根数)，不是 O(节点数)。
;;
;; 五、画法（沿用上一版的结论）
;;   mode 1（按覆盖率不透明混合）避免"接缝亮点"：加色（mode 3）下粗线路径的实心圆帽
;;   会在每个接缝叠加成精确 2 倍亮（探针 joint/mid = 2.00），mode 1 的 alpha 就是覆盖率、
;;   重叠不叠加（1.00）。走吴小林路径（w=1.0，浮点几何），每段两端各延伸 0.6px 消掉
;;   端点 0.5 覆盖率造成的 25% 暗缝。加色只留给水面波光与激波光环。
;;
;; 六、两种模式（左上角按钮切换，两套都保留）
;;   MODE 0 = **草地**：本文件的单模弯曲模型（640 根 × 5~8 节）。
;;   MODE 1 = **水草**：上一版的位置型 Verlet 链（34 根 × 22 节），**实现在本文件
;;     下方**（build_kelp / step_kelp），常量加 K 前缀区分；手指与激波状态作为参数
;;     传入（(step_kelp t dt ft fx fy fvx fvy pa px0 py0 pr)）。
;;   两套模型的内部状态都常驻，切换只改一个开关，下一拍就换过来（各自的摆动相位
;;   继续演进，切回去不会"从头开始"）。按钮用 app/lib/button.scm：它在按下沿就把
;;   落在按钮内的手势吞掉（Touch.take_press），所以点按钮不会同时触发激波。
;;   实测：草地 15.0ms/拍（**54.0~54.6fps**，1250 根 / 5615 段）；水草 8.5ms/拍（~52~57fps）。
;;
;; 七、可断言量（诊断行，每 60 拍）
;;   mode 当前模式名；nodes 本帧绘制的段数（草地=实际、水草=714）；
;;   bend 平均 |b|、sway 平均 |bv|（仅草地有意义，被搅时上升）；
;;   stir 手指按住拍数；hit 窗口内落在手指半径内的根数；slice 当前时间片；ms 每拍耗时。
;;
;; 解释器约束（manual.md + doc/AGENTS.md）：算术恒二元（`(+ a b c)` 是编译期错误）；
;; 无 list/let/map/append；局部量在 lambda 体首部一次声明、循环里 set!；cond 子句只容
;; 一个表达式（多句用 {}）；只有 #f 是假；一元取负写 (- 0.0 x)；热路径不写 define；
;; 运行期不造字符串（颜色走全局寄存器）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native Diag)
(native App)
(native System)
(native Touch)

(import EX "app/lib/exit.scm")
(import BTN "app/lib/button.scm")

(define DW 320.0)                  ; 设计基准宽
(define DH 240.0)                  ; 设计基准高
(define SW 320)                    ; 画布宽（layout_init 现测）
(define SH 240)                    ; 画布高
(define SX 1.0)                    ; SW / 320
(define SY 1.0)                    ; SH / 240
(define SC 1.0)                    ; min(SX, SY)：图元/物理视觉比例
(define KS 1.0)                    ; PM / 12（字号比例）
(define K 1.0)                     ; min(max(SC, KS), SY)：边距/厚度比例
(define PMW 12)                    ; 宿主语义中号字号（诊断用）
(define PM 12)                     ; 有效中号字号（极端字号下逐 px 收小）
(define LH 16)                     ; 中号行高（现问宿主）
(define IH 11)                     ; 中号墨高（「中」基线上高 + 下深）
(define TICK_MS 16)                ; 60fps 节拍（dt 实测，物理与帧率无关）

;; ---- 虚拟顶栏 / 底栏与控件（初值 = 320x240 基准；layout_init 现算）--------
;; 两栏只作叠加内容的纵向锚点（不画空白底色条），高度 = round(1.6 × 中号行高)
(define BAR_H 26)
(define TOP_H 26)
(define BOT_H 26)
(define BOT_Y 214)
(define EXL 270)
(define MB_X 6)                    ; 左上角模式切换按钮
(define MB_Y 5)
(define MB_W 56)
(define MB_H 16)
(define HINT_X 68)                 ; 顶栏提示文字（模式按钮右侧）
(define HINT_TY 7)
(define HINT_TW 96)
(define HINT_MAXW 198)
(define HINT_S "拖动搅水 · 点按激波")
(define HUD_X 6)                   ; 底栏标题
(define HUD_TY 221)
(define HUD_TW 48)
(define HUD_MAXW 308)
(define HUD_S "发光水草")

;; ---- 版面小工具（任意分辨率 / 任意字号）----------------------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))

;; 设计 px → 屏幕 px（边距/厚度用；0 仍为 0，其余下限 1）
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
;; 按像素宽裁剪（放得下原样返回，只在 layout 时调用）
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

;; ---- 布局 / 几何参数（初值 = 320x240 基准；layout_init 现算）---------------
(define NCOL 50)                   ; 列数（根数固定，保性能预算）
(define NROW 25)                   ; 行数（根节点铺满整屏）
(define NS (* NCOL NROW))
(define L0 4.5)                    ; 每节步长（px，按 SC）
(define NMIN 4)                    ; 每根最少节数
(define NMAX 5)                    ; 每根最多节数
(define FUR_MX 4)                  ; 草地根节点左右边距
(define FUR_MY 8)                  ; 草地根节点上下边距
(define FUR_JY 5.0)                ; 草地行抖动幅度
(define FFX 0.017)                 ; 草地流场 x 空间频率
(define FFY 0.011)                 ; 草地流场 y 空间频率（低频）
(define FFY2 0.023)                ; 草地流场 y 空间频率（高频）
(define RING_W 2.0)                ; 激波光环线宽
(define GLOW_R 26.0)               ; 手指柔光半径

;; ---- 弯曲动力学 ----------------------------------------------------------
(define K1 24.0)                   ; 弹簧（1/s²）⇒ 固有角频 ~4.9 rad/s（周期 ~1.3s）
(define K2 4.6)                    ; 阻尼（1/s）
(define BMAX 0.95)                 ; 平衡弯角幅值（弧度，越大越软）
(define DROOP 0.16)                ; 静态下垂（弧度，整根的总转角）

;; ---- 交互 ----------------------------------------------------------------
(define FR 64.0)                   ; 手指影响半径（px，按 SC）
(define FR2I (/ 1.0 (* FR FR)))
(define FVMAX 700.0)               ; 手指速度上限（按 SC）
(define FKICK 1.9)                 ; 平衡弯角被手指推开的幅度
(define FLIFT 0.55)                ; 同时把下垂"抬"起来
(define PW 22.0)                   ; 激波环半宽（按 SC）
(define PWI (/ 1.0 PW))
(define PRMAX 240.0)               ; 激波最大半径（按 SC）
(define PSPD 250.0)                ; 激波扩散速度（按 SC）
(define PKICK 1.6)

;; ---- 状态 ----------------------------------------------------------------
;; 模式：0 = 草地（单模弯曲，本轮新模型）；1 = 水草（Verlet 链，上一版保留）
(define MODE 0)
(define MB '())                    ; 模式切换按钮（app/lib/button.scm）
(define MNAME "草地")

(define T 0.0)
(define LASTMS 0)
(define FRAMES 0)
(define TICKS 0)
(define ACC 0.0)
(define NODES 0)                   ; 本帧段数（诊断）
(define BEND 0.0)                  ; 平均 |b|
(define SWAY 0.0)                  ; 平均 |bv|
(define STIR 0)
(define HITMAX 0)                  ; 窗口内命中根数峰值
(define HIT 0)

(define RX '())                    ; 根 x
(define RY '())                    ; 根 y
(define RN '())                    ; 节数
(define RP '())                    ; 预计算的倾斜角 lean0（一根一个 float）
(define RB '())                    ; 弯曲角 b
(define RV '())                    ; 弯曲角速度 bv

;; 手指
(define FT #f)
(define FPV #f)
(define FX 0.0)
(define FY 0.0)
(define PFX 0.0)
(define PFY 0.0)
(define FVX 0.0)
(define FVY 0.0)

;; 激波
(define PA 0)
(define PX0 0.0)
(define PY0 0.0)
(define PR 0.0)
(define PLO 0.0)
(define PHI 0.0)

;; ---- 颜色寄存器 ----------------------------------------------------------
(define HR 0.0)
(define HG 0.0)
(define HB 0.0)
(define _h6 0.0)
(define _hi 0.0)
(define _hf 0.0)
(define _p 0.0)
(define _q 0.0)
(define _w 0.0)
(define _i 0)
(define _x 0.0)
(define _y 0.0)
(define _y2 0.0)

(define hsv
  (lambda (h s v)
    (set! _h6 (* (mod (+ h 64.0) 1.0) 6.0))
    (set! _hi (Math.floor _h6))
    (set! _hf (- _h6 _hi))
    (set! _p (* v (- 1.0 s)))
    (set! _q (* v (- 1.0 (* s _hf))))
    (set! _w (* v (- 1.0 (* s (- 1.0 _hf)))))
    (cond ((< _hi 1.0) { (set! HR (* v 255.0)) (set! HG (* _w 255.0)) (set! HB (* _p 255.0)) })
          ((< _hi 2.0) { (set! HR (* _q 255.0)) (set! HG (* v 255.0)) (set! HB (* _p 255.0)) })
          ((< _hi 3.0) { (set! HR (* _p 255.0)) (set! HG (* v 255.0)) (set! HB (* _w 255.0)) })
          ((< _hi 4.0) { (set! HR (* _p 255.0)) (set! HG (* _q 255.0)) (set! HB (* v 255.0)) })
          ((< _hi 5.0) { (set! HR (* _w 255.0)) (set! HG (* _p 255.0)) (set! HB (* v 255.0)) })
          (else       { (set! HR (* v 255.0)) (set! HG (* _p 255.0)) (set! HB (* _q 255.0)) }))))

;; 加色抗锯齿线（mode 3）：水面波光、激波光环
(define seg
  (lambda (x1 y1 x2 y2 w k)
    (Gfx.draw_line_aa x1 y1 x2 y2 w (* HR k) (* HG k) (* HB k))))

;; 发丝本体：mode 1（按覆盖率不透明混合）+ 吴小林路径（w=1.0）
;;   —— 加色（mode 3）下粗线路径的实心圆帽会在每个接缝叠加成精确 2 倍的亮点（"链条感"）；
;;   mode 1 的 alpha 就是覆盖率，重叠不叠加，接缝消失（探针实测 joint/mid：2.00 → 1.00）。
;;   吴小林两端点各只有 0.5 覆盖率、相邻两段合成 0.75 会留 25% 暗缝，所以画的时候
;;   两端各延伸 0.6px（调用处已做）。
(define segm
  (lambda (x1 y1 x2 y2 w k)
    (Gfx.draw_line_aa_mode x1 y1 x2 y2 w (* HR k) (* HG k) (* HB k) 1)))

;; ---- 初始化：根节点铺满整屏（行内抖动），按从上到下顺序 ⇒ 下层压住上层 -----
(define build_fur
  (lambda ()
    (define lrx (cons 0 '()))
    (define lry (cons 0 '()))
    (define lrn (cons 0 '()))
    (define lrp (cons 0 '()))
    (define lrb (cons 0 '()))
    (define lrv (cons 0 '()))
    (pop lrx) (pop lry) (pop lrn) (pop lrp) (pop lrb) (pop lrv)
    (define row 0)
    (define col 0)
    (define sx 0.0)
    (define sy 0.0)
    (define ph 0.0)
    (while (< row NROW) {
      (set! sy (+ (+ (+ 0.0 FUR_MY)
                     (* row (/ (- SH (* 2 FUR_MY)) (- NROW 1))))
                  (* FUR_JY (- (Math.random) 0.5))))
      (set! col 0)
      (while (< col NCOL) {
        (set! sx (+ (+ (+ 0.0 FUR_MX)
                       (* col (/ (- SW (* 2 FUR_MX)) (- NCOL 1))))
                    (* (/ (- SW (* 2 FUR_MX)) (- NCOL 1)) (- (Math.random) 0.5))))
        (set! ph (* 6.2831853 (Math.random)))
        (push lrx sx)
        (push lry sy)
        (push lrn (Math.floor (+ NMIN (* (- (+ NMAX 1) NMIN) (Math.random)))))
        (push lrp (* 0.22 (Math.sin ph)))
        (push lrb (* 0.12 (Math.sin ph)))
        (push lrv 0.0)
        (set! col (+ col 1))
      })
      (set! row (+ row 1))
    })
    (set! RX lrx) (set! RY lry) (set! RN lrn) (set! RP lrp)
    (set! RB lrb) (set! RV lrv)))

;; ===========================================================================
;; 「水草」模式（MODE 1）—— 上一版的实现，原样保留在同一文件里
;;
;; 模型：34 条 × 22 节的位置型 Verlet 链（段长 KL0=9px，末梢停在 y≈47），受力 =
;;   两层流场正弦 + 浮力（它就是链的张力）+ 抗弯刚度（拉回根部竖直线的弱弹簧）；
;; 约束：从根向梢**单向解**（只动上端点，对根固定的链是精确解），修正量同时写进
;;   x_prev；两条数值保护（不许深度折叠、不许穿过海底）。
;; 画法：mode 1 + 吴小林路径 + 每段两端各延伸 0.6px（避免接缝亮点与 25% 暗缝）。
;;
;; 与草地模型的差异只在"每根的自由度"：这里是 22 个节点各带位置/前一帧位置，
;; 那里是每根 1 个弯曲角。两套状态都常驻，切换只改 MODE。
;; 常量加了 K 前缀（KFR、KL0、KPACC…）以免与草地模型的同名量冲突。
;; ===========================================================================

(native Gfx)

(native Math)

(native Touch)

(define NB 34)

(define NN 22)

(define KL0 9.0)                    ; 段长（按 SC）
(define KELP_MX 10)                ; 水草根部左右边距
(define KELP_MY 4)                 ; 水草根部距底边
(define FLOOR_H 4)                 ; 海底底边厚度
(define FLOOR_CLAMP 237.0)         ; 节点不穿过海底的 y 上限

(define DR 5.0)

(define HST (/ 1.0 (- NB 1)))

(define INVN (/ 1.0 (- NN 1)))

(define FA 150.0)                  ; 流场/浮力加速度尺度（按 SC）

(define FB 360.0)                  ; 浮力（按 SC）

(define KFR 56.0)                  ; 水草手指影响半径（按 SC）

(define KFR2I (/ 1.0 (* KFR KFR)))

(define DTX 0.004)

(define DTY 0.0016)

(define DPK 0.030)

(define DSW 0.010)

(define DUP 0.22)                  ; 手指上抬位移（按 SC）

(define KR 9.0)

(define KPACC 1800.0)              ; 激波冲击加速度（按 SC）

(define KBIAS 34.0)                ; 逐链水流偏置（按 SC）

(define KF_YS 0.021)               ; 水草流场空间频率（x/y 各自按屏比例）
(define KF_XS 0.013)
(define KF_YH 0.058)
(define KF_XB 0.017)

(define PX '())

(define PY '())

(define OX '())

(define OY '())

(define build_kelp
  (lambda ()
    (define lx (cons 0 '()))
    (define ly (cons 0 '()))
    (define lox (cons 0 '()))
    (define loy (cons 0 '()))
    (pop lx) (pop ly) (pop lox) (pop loy)
    (define b 0)
    (define n 0)
    (define rx 0.0)
    (define sx 0.0)
    (define sy 0.0)
    (define ry 0.0)
    (while (< b NB) {
      ;; 根部沿一条浅浅起伏的海床铺开（带抖动，避免机械感）
      (set! rx (+ (+ (+ 0.0 KELP_MX)
                     (* b (/ (- SW (* 2 KELP_MX)) (- NB 1))))
                  (* (* 5.0 SC) (- (Math.random) 0.5))))
      (set! ry (+ (- SH KELP_MY) (* (* 3.0 SC) (Math.sin (* b 0.7)))))
      (set! n 0)
      (while (< n NN) {
        (set! sx (+ rx (* (* 2.0 SC) (- (Math.random) 0.5))))
        (set! sy (- ry (* n KL0)))
        (push lx sx)
        (push ly sy)
        (push lox sx)
        (push loy sy)
        (set! n (+ n 1))
      })
      (set! b (+ b 1))
    })
    (set! PX lx) (set! PY ly) (set! OX lox) (set! OY loy)))

(define KIACT 0)

(define step_kelp
  (lambda (t dt ft fx fy fvx fvy pa px0 py0 pr)
    (define b 0)
    (define n 0)
    (define plo 0.0)
    (define phi 0.0)
    (define i 0)
    (define x 0.0)
    (define y 0.0)
    (define ox 0.0)
    (define oy 0.0)
    (define ax 0.0)
    (define ay 0.0)
    (define nx 0.0)
    (define ny 0.0)
    (define xp 0.0)
    (define yp 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (define d 0.0)
    (define fr 0.0)
    (define hf 0.0)
    (define gb 0.0)
    (define bb 0.0)
    (define xr 0.0)
    (define iv 0.0)
    (define ex 0.0)
    (define ey 0.0)
    (define sex 0.0)
    (define sey 0.0)
    (define dt2 0.0)
    (define dmp 0.0)
    (define tv 0.0)
    (define tvx 0.0)
    (define tvy 0.0)
    (define kk 0.0)
    (define ddx 0.0)
    (define ddy 0.0)
    (define rr2 0.0)
    (define f 0.0)
    (define sg 0.0)
    (define srr 0.0)
    (define irr 0.0)
    (define ncnt 0)
    (set! plo (- pr PW))
    (set! plo (* plo plo))
    (set! phi (+ pr PW))
    (set! phi (* phi phi))
    ;; 交互开关：原来由 App 的 interact 维护，搬进模块后这里自己算
    (set! KIACT 0)
    (if ft (set! KIACT 1) #f)
    (if (== pa 1) (set! KIACT 1) #f)
    (set! dt2 (* dt dt))
    (set! dmp (Math.exp (* (- 0.0 DR) dt)))
    (set! ncnt 0)
    ;; ---- ①+② 一遍遍历：积分 → 约束（只动上端）→ 画 ---------------------
    ;; 单向解只依赖「下一端点」的最终位置，因此可以与积分**融进同一次遍历**：
    ;; 省掉一遍全链遍历，以及 8 次列表访问/节点（实测 ~1ms/拍）。
    (set! tv 0.0)
    (set! b 0)
    (while (< b NB) {
      (set! i (* b NN))
      ;; 调色：一条链一次，直接写颜色寄存器 HR/HG/HB（青 → 蓝紫 → 洋红）。
      ;; 不用 hsv 是因为蓝紫段在 RGB 里天然偏暗，34 条铺开时中段会"看着发灰"。
      (set! hf (* b HST))
      (if (< hf 0.5)
          { (set! HR (+ 60.0 (* 120.0 hf)))
            (set! HG (+ 235.0 (* (- 0.0 190.0) hf)))
            (set! HB 255.0) }
          { (set! hf (- (* 2.0 hf) 1.0))
            (set! HR (+ 130.0 (* 125.0 hf)))
            (set! HG (+ 140.0 (* (- 0.0 45.0) hf)))
            (set! HB (+ 255.0 (* (- 0.0 40.0) hf))) })
      (set! gb (* FA (+ 0.35 (* 0.85 (Math.abs (Math.sin (+ (* b 0.9) (* t 0.45))))))))
      (set! bb (* KBIAS (Math.sin (+ (* b 1.7) (* t 0.23)))))   ; 逐链的水流偏置
      (set! xp (get_item PX i))            ; 根节点：链的起点
      (set! yp (get_item PY i))
      (set! xr xp)                         ; 根节点的 x：抗弯弹簧的基准线
      (set! n 1)
      (while (< n NN) {
        (set! i (+ i 1))
        (set! x (get_item PX i))
        (set! y (get_item PY i))
        (set! ox (get_item OX i))
        (set! oy (get_item OY i))
        ;; 流场拖拽（两条低频谱正弦）+ 向上浮力 + 逐链相位差
        ;; 低频（大弯）+ 高频（草身多处小弯）两层流场
        (set! ax (+ (* (+ (Math.sin (+ (* y KF_YS) (* t 1.10)))
                          (+ (Math.cos (+ (* x KF_XS) (- (* t 0.80) (* b 0.42))))
                             (* 0.85 (Math.sin (+ (* y KF_YH) (- (* b 0.29) (* t 1.70)))))))
                        gb)
                     bb))
        (set! ay (- (* (Math.cos (+ (* x KF_XB) (+ (* t 0.95) (* b 0.31)))) (* FA 0.6)) FB))
        ;; ---- 交互：手指搅水 / 激波环 ------------------------------------
        (if (== KIACT 1)
            {
              (if (== pa 1)
                  {
                    (set! ddx (- x px0))
                    (set! ddy (- y py0))
                    (set! rr2 (+ (* ddx ddx) (* ddy ddy)))
                    (if (and (> rr2 plo) (< rr2 phi))
                        {
                          (set! srr (Math.sqrt rr2))
                          (set! f (* (- 1.0 (* (Math.abs (- srr pr)) PWI)) KPACC))
                          (set! irr (/ 1.0 (+ srr 0.001)))
                          (set! ax (+ ax (* (* ddx irr) f)))
                          (set! ay (+ ay (* (* ddy irr) f)))
                          (set! ay (- ay (* f 0.25)))
                        }
                        #f)
                  }
                  #f)
            }
            #f)
        ;; 抗弯刚度：偏离根节点竖直线越远，回正力越大（真实水草有刚度，不是无矩绳）
        (set! ax (- ax (* (- x xr) KR)))
        ;; Verlet 步
        (set! nx (+ (+ x (* (- x ox) dmp)) (* ax dt2)))
        (set! ny (+ (+ y (* (- y oy) dmp)) (* ay dt2)))
        ;; ---- 手指 = 水里的搅棒：按**位移**把附近的水（和草）带走 -----------------
        ;; 不用力（加速度）：加速度会在一秒多的拖动里累积成巨大速度，把整片草按平；
        ;; 位移是自限的 —— 手指停，节点就跟上停下来。
        (if ft
            {
              (set! ddx (- x fx))
              (set! ddy (- y fy))
              (set! f (- 1.0 (* (+ (* ddx ddx) (* ddy ddy)) KFR2I)))
              (if (> f 0.0)
                  {
                    (set! nx (+ nx (* (* fvx f) DTX)))      ; 顺着手指的运动方向带走
                    (set! ny (+ ny (* (* fvy f) DTY)))
                    (set! nx (+ nx (* (* ddx f) DPK)))      ; 轻轻推开
                    (set! nx (- nx (* (* ddy f) DSW)))      ; 切向卷一下
                    (set! ny (+ ny (* (* ddx f) DSW)))
                    (set! ny (- ny (* f DUP)))              ; 略微上抬（不往下压）
                    (set! ncnt (+ ncnt 1))
                  }
                  #f)
            }
            #f)
        ;; 折叠保护：浮力把草拉直，所以「上端点跑到下端点下方很多」是不稳定的中间态，
        ;; 直接钳住（不加这条，被手指扫一下整条链会翻折到海底以下，画面就空了）。
        (if (> ny (+ yp (* 0.05 KL0))) (set! ny (+ yp (* 0.05 KL0))) #f)
        ;; 地板：节点不许穿过海底
        (if (> ny FLOOR_CLAMP) (set! ny FLOOR_CLAMP) #f)
        ;; 约束 (n−1, n)：把段长拉回 KL0，只移动上端点（单向解）
        ;; 修正量同时写进 x_prev，否则下一拍 Verlet 会把它当成速度。
        (set! dx (- nx xp))
        (set! dy (- ny yp))
        (set! d (+ (Math.sqrt (+ (* dx dx) (* dy dy))) 0.0001))
        (set! fr (/ (- d KL0) d))
        (set! nx (- nx (* dx fr)))
        (set! ny (- ny (* dy fr)))
        (set_item! PX i nx)
        (set_item! PY i ny)
        (set_item! OX i (- x (* dx fr)))
        (set_item! OY i (- y (* dy fr)))
        ;; 画这一段：梢部更亮，被拉伸处更亮（加法混合下加亮即趋白 = "绷紧"）
        (set! kk (+ (+ 0.58 (* 0.42 (* n INVN))) (* 3.0 (Math.abs fr))))
        (if (> kk 1.0) (set! kk 1.0) #f)
        ;; mode 1（覆盖率不透明混合）下画水草本体：
        ;;  · 走 **吴小林路径（w=1.0）**：粗线路径的距离计算把端点坐标截断成整数
        ;;    （graphics.c 的 `int32_t px = x - x1`），近竖直的段会横向错位 1~2px；
        ;;    additive 时两段的晕还能互相糊住，mode 1 就露成虚线（实测截图）。
        ;;  · 吴小林两端点各只有 0.5 覆盖率，相邻两段合成 0.75，会留 25% 的暗缝；
        ;;    所以每段两端各**延伸 0.6px** 让它们完全重叠（mode 1 重叠=取后者，不叠加）。
        (set! iv (/ 1.0 (+ d 0.0001)))
        (set! ex (* dx iv))
        (set! ey (* dy iv))
        (set! sex (* ex 0.6))
        (set! sey (* ey 0.6))
        (segm (- xp sex) (- yp sey) (+ nx sex) (+ ny sey) 1.0 kk)
        ;; 第二笔：**固定的 (0.5,0) 横偏**（不是"垂直偏移"）。垂直偏移要按每段的
        ;; 方向算，相邻两段在接缝处的偏移方向不一致 ⇒ mode 1 下叠成锯齿暗缝（实测
        ;; 出虚线）；固定横偏则不随方向变化，两段的带子在接缝处是对齐的。
        (segm (- (+ xp 0.5) sex) (- yp sey) (+ (+ nx 0.5) sex) (+ ny sey) 1.0 kk)
        (if (== n (- NN 1))
            { (set! tvx (- nx x)) (set! tvy (- ny y))
              (set! tv (+ tv (Math.sqrt (+ (* tvx tvx) (* tvy tvy))))) }
            #f)
        (set! xp nx)
        (set! yp ny)
        (set! n (+ n 1))
      })
      (set! b (+ b 1))
    })
    ;; 海底：一条极暗的底边（"水草扎根"这件事有着落）
    ;; 光环与手指光斑留给 kelp.scm 统一画（两种模式共用）
    (Gfx.fill_rect 0.0 (- SH FLOOR_H) SW FLOOR_H 14.0 30.0 38.0)))

;; ---- 背景：纯黑（不带水面折线；发光草本身就是全部画面）-------------------
(define bg
  (lambda (t)
    (Gfx.clear)))

;; ---- 每拍 ----------------------------------------------------------------
(define draw_fur
  (lambda (t dt)
    (define i 0)
    (define r 0)
    (define c 0)
    (define n 0)
    (define ni 0)
    (define x 0.0)
    (define y 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (define ndx 0.0)
    (define ndy 0.0)
    (define xm 0.0)
    (define ym 0.0)
    (define b 0.0)
    (define bv 0.0)
    (define bt 0.0)
    (define dth 0.0)
    (define cc 0.0)
    (define ss 0.0)
    (define th 0.0)
    (define invn 0.0)
    (define kk 0.0)
    (define ks 0.0)
    (define ph 0.0)
    (define lean 0.0)
    (define rg 0.0)
    (define rx 0.0)
    (define ry 0.0)
    (define ddx 0.0)
    (define ddy 0.0)
    (define f 0.0)
    (define sgn 0.0)
    (define tt 0.0)
    (define hf 0.0)
    (define sumb 0.0)
    (define sumv 0.0)
    (define cnt 0.0)
    (define nseg 0)
    (define hit 0)
    (set! sumb 0.0)
    (set! sumv 0.0)
    (set! cnt 0.0)
    (set! nseg 0)
    (set! hit 0)
    (set! r 0)
    (set! i -1)
    (while (< r NROW) {
      (set! ry (get_item RY (* r NCOL)))        ; 同一行的根 y 相同：每行取一次
      (set! c 0)
      (while (< c NCOL) {
      (set! i (+ i 1))
      (set! rx (get_item RX i))
      (set! ni (get_item RN i))
      (set! ph (get_item RP i))                 ; 这里存的是预计算的倾斜角 lean0
      (set! b (get_item RB i))
      (set! bv (get_item RV i))
      ;; ---- 平衡弯角：流场（低频正弦）+ 逐根相位（折进相位里，不再额外一次 trig）----
      (set! bt (* BMAX (Math.sin (+ (* rx FFX) (+ (* ry FFY) (+ (* t 0.9) ph))))))
      (set! bt (+ bt (* (* 0.45 BMAX) (Math.cos (+ (* ry FFY2) (+ (- 0.0 (* t 1.35)) (* ph 2.0)))))))
      (if FT
          {
            (set! ddx (- rx FX))
            (set! ddy (- ry FY))
            (set! f (- 1.0 (* (+ (* ddx ddx) (* ddy ddy)) FR2I)))
            (if (> f 0.0)
                {
                  (if (< ddx 0.0) (set! sgn (- 0.0 1.0)) (set! sgn 1.0))
                  (set! bt (- bt (* sgn (* f FKICK))))
                  (set! bt (+ bt (* f FLIFT)))
                  (set! hit (+ hit 1))
                }
                #f)
          }
          #f)
      (if (== PA 1)
          {
            (set! ddx (- rx PX0))
            (set! ddy (- ry PY0))
            (set! rg (+ (* ddx ddx) (* ddy ddy)))
            (if (and (> rg PLO) (< rg PHI))
                {
                  (if (< ddx 0.0) (set! sgn (- 0.0 1.0)) (set! sgn 1.0))
                  (set! bt (- bt (* sgn PKICK)))
                }
                #f)
          }
          #f)
      ;; ---- 二阶弯曲动力学（带惯性的回弹）---------------------------------
      (set! bv (+ bv (* (- (* K1 (- bt b)) (* K2 bv)) dt)))   ; 半步欧拉
      (set! b (+ b (* bv dt)))
      ;; ---- 沿弧长"走"出这根发丝，边走边画 --------------------------------
      (set! invn (/ 1.0 ni))
      (set! lean (+ ph (* 0.45 b)))
      (set! th lean)
      (set! dx (Math.sin lean))
      (set! dy (- 0.0 (Math.cos lean)))
      (set! x rx)
      (set! y ry)
      ;; 调色：色相随 x 位置（青 → 蓝紫 → 洋红），逐根再加一点相位抖动
      (set! tt (+ (/ rx SW) (* 0.012 (- (mod i 5.0) 2.0))))   ; 调色抖动（省一次 trig/根）
      (if (< tt 0.5)
          { (set! HR (+ 60.0 (* 120.0 tt)))
            (set! HG (+ 235.0 (* (- 0.0 190.0) tt)))
            (set! HB 255.0) }
          { (set! hf (- (* 2.0 tt) 1.0))
            (set! HR (+ 130.0 (* 125.0 hf)))
            (set! HG (+ 140.0 (* (- 0.0 45.0) hf)))
            (set! HB (+ 255.0 (* (- 0.0 40.0) hf))) })
      (set! kk 0.30)
      (set! ks (* 0.78 invn))
      (set! n 0)
      (while (< n ni) {
        ;; 曲率沿叶身：梢部更大（0.4+1.2u），再叠一个 S 形调制 (1+0.45(2u−1))
        ;; ⇒ 同一根上先弯后回，视觉上"软"，而且不增加任何状态
        (set! th (+ th (* (+ b DROOP)
                           (* (* (+ 0.4 (* 1.2 (* n invn)))
                                 (+ 0.55 (* 0.9 (* n invn))))
                              invn))))
        (set! dx (Math.sin th))
        (set! dy (- 0.0 (Math.cos th)))
        (set! xm (+ x (* dx L0)))
        (set! ym (- y (* dy L0)))
        (set! kk (+ kk ks))
        ;; 先画（起点=更新前的 x,y），再推进：省掉上一落笔点两个变量
        ;; 两端各延伸 0.6px：消掉吴小林端点 0.5 覆盖率造成的 25% 暗缝
        (Gfx.draw_line_aa_mode (- x (* dx 0.6)) (- y (* dy 0.6))
              (+ xm (* dx 0.6)) (- ym (* dy 0.6)) 1.0
              (* HR kk) (* HG kk) (* HB kk) 1)
        (set! x xm)
        (set! y ym)
        (set! n (+ n 1))
      })
      (set_item! RB i b)
      (set_item! RV i bv)
      (set! sumb (+ sumb (Math.abs b)))
      (set! sumv (+ sumv (Math.abs bv)))
      (set! cnt (+ cnt 1.0))
      (set! nseg (+ nseg ni))
      (set! c (+ c 1))
      })
      (set! r (+ r 1))
    })
    (set! NODES nseg)
    (set! BEND (/ sumb cnt))
    (set! SWAY (/ sumv cnt))
    (if (> hit HITMAX) (set! HITMAX hit) #f)
    (set! HIT hit)
    #f))

;; 两种模式共用的交互反馈：激波光环 + 手指柔光
(define overlay
  (lambda ()
    (define kk 0.0)
    (if (== PA 1)
        {
          (set! kk (* 0.9 (- 1.0 (/ PR PRMAX))))
          (ring PX0 PY0 PR kk)
          (ring PX0 PY0 (* PR 0.88) (* 0.45 kk))
        }
        #f)
    (if FT
        (Gfx.fill_glow_aa_add FX FY GLOW_R 110.0 210.0 255.0 0.22)
        #f)))

;; 每拍：背景 → 当前模式的草/发 → 共享反馈 → 模式按钮
(define draw
  (lambda (t dt)
    (bg t)
    (if (== MODE 0)
        (draw_fur t dt)
        (step_kelp t dt FT FX FY FVX FVY PA PR PX0 PY0))
    (overlay)
    (BTN.draw_state MB (BTN.armed MB))))

;; 切模式：两套模型的内部状态都常驻，切换只改一个开关（下一拍就换过来）
(define toggle_mode
  (lambda ()
    (if (== MODE 0) (set! MODE 1) (set! MODE 0))
    (if (== MODE 0) (set! MNAME "草地") (set! MNAME "水草"))
    (BTN.set_label MB (if (== MODE 0) "水草" "草地"))
    (BTN.reset MB)))

;; 一个会淡出的光环（24 段 AA 加色线）
(define ring
  (lambda (cx cy r kk)
    (define k 0)
    (define a 0.0)
    (define a2 0.0)
    (hsv 0.52 0.35 1.0)
    (set! k 0)
    (while (< k 24) {
      (set! a (* k 0.26179939))
      (set! a2 (+ a 0.26179939))
      (seg (+ cx (* r (Math.cos a))) (+ cy (* r (Math.sin a)))
           (+ cx (* r (Math.cos a2))) (+ cy (* r (Math.sin a2))) RING_W kk)
      (set! k (+ k 1))
    })))

;; ---- 版面现算（以 320x240 + 中号 12px 为设计基准；启动/恢复时重排）------
(define layout_calc
  (lambda ()
    {
      (define ok 1)
      (define lmax 0.0)
      (set! KS (/ (+ 0.0 PM) 12.0))
      (set! K (min2 (max2 SC KS) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (metrics)

      ;; 顶栏 / 底栏：高 = round(1.6 × 中号行高)，下限容下墨高与「退出」按钮
      (set! BAR_H (max2 (rnd (* 1.6 LH))
                        (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h))))
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- SH BOT_H))

      ;; 几何/物理尺度按 SC 缩放（320x240 下与原值逐值相同）
      (set! L0 (* 4.5 SC))
      (set! FR (* 64.0 SC))
      (if (< FR 1.0) (set! FR 1.0) #f)
      (set! FR2I (/ 1.0 (* FR FR)))
      (set! PW (* 22.0 SC))
      (if (< PW 1.0) (set! PW 1.0) #f)
      (set! PWI (/ 1.0 PW))
      (set! PRMAX (* 240.0 SC))
      (set! PSPD (* 250.0 SC))
      (set! FVMAX (* 700.0 SC))
      (set! RING_W (max2 1.0 (* 2.0 SC)))
      (set! GLOW_R (* 26.0 SC))
      (set! FUR_MX (u 4))
      (set! FUR_MY (u 8))
      (set! FUR_JY (* 5.0 SC))
      ;; 空间频率随画布比例缩放，保持屏幕上的相对纹样
      (set! FFX (/ 0.017 (max2 0.01 SX)))
      (set! FFY (/ 0.011 (max2 0.01 SY)))
      (set! FFY2 (/ 0.023 (max2 0.01 SY)))

      ;; 水草模式几何
      (set! KL0 (* 9.0 SC))
      (set! KELP_MX (u 10))
      (set! KELP_MY (u 4))
      (set! FLOOR_H (u 4))
      (set! FLOOR_CLAMP (- (+ 0.0 SH) (* 3.0 SC)))
      (set! FA (* 150.0 SC))
      (set! FB (* 360.0 SC))
      (set! KFR (* 56.0 SC))
      (if (< KFR 1.0) (set! KFR 1.0) #f)
      (set! KFR2I (/ 1.0 (* KFR KFR)))
      (set! DUP (* 0.22 SC))
      (set! KPACC (* 1800.0 SC))
      (set! KBIAS (* 34.0 SC))
      (set! KF_YS (/ 0.021 (max2 0.01 SY)))
      (set! KF_XS (/ 0.013 (max2 0.01 SX)))
      (set! KF_YH (/ 0.058 (max2 0.01 SY)))
      (set! KF_XB (/ 0.017 (max2 0.01 SX)))

      ;; 顶栏：左上角模式按钮 + 右侧提示文字（都在顶栏内垂直居中）
      (set! MB_X (u 6))
      (set! MB_H (max2 1 (min2 BAR_H (max2 (u 16) LH))))
      (set! lmax (max2 (tw "水草") (tw "草地")))
      (set! MB_W (max2 1 (max2 (u 56) (+ (rnd lmax) (* 2 (u 4))))))
      (set! MB_Y (+ 0 (Math.floor (/ (- BAR_H MB_H) 2.0))))
      (set! EXL (rnd (EX.bx)))
      (set! HINT_X (+ (+ MB_X MB_W) (u 6)))
      (set! HINT_MAXW (max2 1 (- (- EXL (u 4)) HINT_X)))
      (set! HINT_S (clip_px "拖动搅水 · 点按激波" HINT_MAXW))
      (set! HINT_TW (rnd (tw HINT_S)))
      (set! HINT_TY (vcen 0 TOP_H))

      ;; 底栏：左下角标题（按墨迹盒在底栏内垂直居中）
      (set! HUD_X (u 6))
      (set! HUD_MAXW (max2 1 (- SW (* 2 HUD_X))))
      (set! HUD_S (clip_px "发光水草" HUD_MAXW))
      (set! HUD_TW (rnd (tw HUD_S)))
      (set! HUD_TY (vcen BOT_Y BOT_H))

      ;; 放得下吗？放不下就逐 px 收小有效字号（下限 8）
      (if (> (* 2 BAR_H) (* SH 0.70)) (set! ok 0) #f)
      (if (> (+ MB_X MB_W) SW) (set! ok 0) #f)
      (if (> HINT_X (- EXL (u 4))) (set! ok 0) #f)
      (if (> (+ HINT_X (tw "拖动搅水 · 点按激波")) (- EXL (u 4))) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) SW) (set! ok 0) #f)
      (if (> BAR_H SH) (set! ok 0) #f)
      ok
    }))

(define upd_mb
  (lambda ()
    {
      (BTN.set_font MB (+ 512 PM))
      (BTN.set_radius MB (u 6))
      (BTN.set_rect MB MB_X MB_Y MB_W MB_H)
      (BTN.reset MB)
      #t
    }))

(define layout_init
  (lambda ()
    {
      (define done 0)
      (set! SW (max2 1 (rnd (Gfx.width))))
      (set! SH (max2 1 (rnd (Gfx.height))))
      (set! SX (/ (+ 0.0 SW) DW))
      (set! SY (/ (+ 0.0 SH) DH))
      (set! SC (max2 0.01 (min2 SX SY)))
      (set! PMW (clampv (rnd (Gfx.font_role_px 1)) 8 48))
      (set! PM PMW)
      ;; 先让 exit.scm 按当前字号重算按钮几何（btn_h 是栏高下限）
      (EX.set_bar_h 0)
      (set! done 0)
      (while (== done 0)
        {
          (set! done (layout_calc))
          (if (== done 1)
              #f
              (if (> PM 8)
                  (set! PM (- PM 1))
                  (set! done 1)))
        })
      (EX.set_bar_h BAR_H)
      (if (not (null? MB)) (upd_mb) #f)
      (layout_log)
      #t
    }))

(define layout_log
  (lambda () {
    (display "[kelp] layout screen=") (display SW) (display "x") (display SH)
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
    (display " mb=") (display MB_X) (display ",") (display MB_Y)
    (display ",") (display MB_W) (display ",") (display MB_H)
    (display " hint=") (display HINT_X) (display ",") (display HINT_TY)
    (display ",") (display HINT_TW) (display ",") (display HINT_MAXW)
    (display " hud=") (display HUD_X) (display ",") (display HUD_TY)
    (display ",") (display HUD_TW) (display ",") (display HUD_MAXW)
    (display " geo=") (display (Math.to_fixed L0 3)) (display ",")
    (display (Math.to_fixed FR 3)) (display ",")
    (display (Math.to_fixed PW 3)) (display ",")
    (display (Math.to_fixed PRMAX 3)) (display ",")
    (display (Math.to_fixed PSPD 3)) (display ",")
    (display (Math.to_fixed KL0 3)) (display ",")
    (display (Math.to_fixed KFR 3)) (display ",")
    (display (Math.to_fixed FA 3)) (display ",")
    (display (Math.to_fixed FB 3)) (display ",")
    (display FUR_MX) (display ",") (display FUR_MY)
    (newline)
    #t
  }))

(define relayout
  (lambda ()
    {
      (layout_init)
      (build_fur)
      (build_kelp)
      #t
    }))

(define hud
  (lambda ()
    (Gfx.draw_text_px PM HINT_S HINT_X HINT_TY 84 150 170)
    (Gfx.draw_text_px PM HUD_S HUD_X HUD_TY 150 255 215)))

;; ---- 手指 / 激波状态推进 -------------------------------------------------
(define interact
  (lambda (t dt)
    (define idt 0.0)
    (if (Touch.take_press)
        { (set! PA 1) (set! PX0 (Touch.x)) (set! PY0 (Touch.y)) (set! PR 0.0) }
        #f)
    (set! FT (Touch.is_pressed))
    (if FT
        {
          (set! FX (Touch.x))
          (set! FY (Touch.y))
          (if FPV
              {
                (set! idt (/ 1.0 (+ dt 0.0001)))
                (set! FVX (* (- FX PFX) idt))
                (set! FVY (* (- FY PFY) idt))
                (if (> FVX FVMAX) (set! FVX FVMAX) #f)
                (if (< FVX (- 0.0 FVMAX)) (set! FVX (- 0.0 FVMAX)) #f)
                (if (> FVY FVMAX) (set! FVY FVMAX) #f)
                (if (< FVY (- 0.0 FVMAX)) (set! FVY (- 0.0 FVMAX)) #f)
              }
              { (set! FVX 0.0) (set! FVY 0.0) })
          (set! PFX FX)
          (set! PFY FY)
          (set! STIR (+ STIR 1))
        }
        #f)
    (set! FPV FT)
    (if (== PA 1)
        {
          (set! PR (+ PR (* PSPD dt)))
          (set! PLO (- PR PW))
          (set! PLO (* PLO PLO))
          (set! PHI (+ PR PW))
          (set! PHI (* PHI PHI))
          (if (> PR PRMAX) (set! PA 0) #f)
        }
        #f)))

;; ---- 每拍 ----------------------------------------------------------------
(define tick
  (lambda ()
    (define now 0)
    (define dt 0.0)
    (define w0 0)
    (set! w0 (Diag.ms))
    (set! now w0)
    (set! dt (/ (- now LASTMS) 1000.0))
    (set! LASTMS now)
    (if (> dt 0.2) (set! dt 0.0167) #f)
    (if (< dt 0.0001) (set! dt 0.0167) #f)
    (set! T (+ T dt))
    (if (BTN.track MB) (toggle_mode) #f)
    (interact T dt)
    (EX.check)
    (draw T dt)
    (hud)
    (EX.draw_button)
    (Gfx.refresh)
    (set! TICKS (+ TICKS 1))
    (set! ACC (+ ACC (- (Diag.ms) w0)))
    (set! FRAMES (+ FRAMES 1))
    (if (>= FRAMES 60)
        {
          (display "[fx] kelp mode=") (display MNAME)
          (if (== MODE 0)
              { (display " nodes=") (display NODES)
                (display " bend=") (display BEND)
                (display " sway=") (display SWAY)
                (display " hit=") (display HITMAX) }
              { (display " nodes=714") (display " hit=") (display HITMAX) })
          (display " stir=") (display STIR)
          (display " slice=") (display (Diag.timeslice))
          (display " ms=") (display (/ ACC 60.0))
          (newline)
          (set! FRAMES 0)
          (set! ACC 0.0)
          (set! HITMAX 0)
        }
        #f)))

;; ---- 启动 ----------------------------------------------------------------
(define _timer 0)

;; 本 App 是整屏几何密集型的：一帧要发 ~2400~2900 次画线 + 同样多的算术。
;; 宿主每帧只驱动解释器**一个时间片**（ui_scheme_app.c 的 MB_TIMESLICE_TICKS，默认
;; 312500 条 VM 指令）；超出就会被拆到下一帧 —— 实测节点数从 2400 加到 2900 时
;; 每拍耗时从 6.5ms 直接跳到 19ms（不是线性变慢，是一帧跨了三帧）。
;; 所以这里把本 App 的预算提到 470000（约 1.5 倍），给足余量后仍留 ~20% 空间。
(App.set_timeslice 900000)
(EX.install)
;; 左上角的模式按钮：标签写"能切过去的那一种"（草地 ↔ 水草）
(set! MB (BTN.make "水草" 6 5 56 16))
(BTN.set_font MB 1)
(layout_init)
(build_fur)
(build_kelp)
(EX.on_resume relayout)
(set! LASTMS (Diag.ms))
(set! T 0.0)
(interact T 0.0167)
(draw T 0.0167)
(hud)
(EX.draw_button)
(Gfx.refresh)
(set! _timer (System.set_interval TICK_MS tick))
