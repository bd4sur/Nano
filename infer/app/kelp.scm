;@id=kelp
;@title=发光水草
;@version=2026-12-04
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
(native Diag)
(native App)
(native System)
(native Touch)

(import EX "app/lib/exit.scm")
(import BTN "app/lib/button.scm")

(define SW (Gfx.width))            ; 320
(define SH (Gfx.height))           ; 240
(define TICK_MS 16)                ; 60fps 节拍（dt 实测，物理与帧率无关）

;; ---- 布局 ----------------------------------------------------------------
(define NCOL 50)                   ; 列数
(define NROW 25)                   ; 行数（根节点铺满整屏）
(define NS (* NCOL NROW))          ; 总根数（390）
(define L0 4.5)                    ; 每节步长（px）
(define NMIN 4)                    ; 每根最少节数
(define NMAX 5)                   ; 每根最多节数

;; ---- 弯曲动力学 ----------------------------------------------------------
(define K1 24.0)                   ; 弹簧（1/s²）⇒ 固有角频 ~4.9 rad/s（周期 ~1.3s）
(define K2 4.6)                    ; 阻尼（1/s）
(define BMAX 0.95)                 ; 平衡弯角幅值（弧度，越大越软）
(define DROOP 0.16)                ; 静态下垂（弧度，整根的总转角）

;; ---- 交互 ----------------------------------------------------------------
(define FR 64.0)                   ; 手指影响半径（px）
(define FR2I (/ 1.0 (* FR FR)))
(define FKICK 1.9)                 ; 平衡弯角被手指推开的幅度
(define FLIFT 0.55)                ; 同时把下垂"抬"起来
(define PW 22.0)                   ; 激波环半宽
(define PWI (/ 1.0 PW))
(define PRMAX 240.0)
(define PSPD 250.0)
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
      (set! sy (+ (+ 8.0 (* row (/ (- SH 16.0) (- NROW 1))))
                  (* 5.0 (- (Math.random) 0.5))))
      (set! col 0)
      (while (< col NCOL) {
        (set! sx (+ (+ 4.0 (* col (/ (- SW 8.0) (- NCOL 1))))
                    (* (/ (- SW 8.0) (- NCOL 1)) (- (Math.random) 0.5))))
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

(define KL0 9.0)

(define DR 5.0)

(define HST (/ 1.0 (- NB 1)))

(define INVN (/ 1.0 (- NN 1)))

(define FA 150.0)

(define FB 360.0)

(define KFR 56.0)

(define KFR2I (/ 1.0 (* KFR KFR)))

(define DTX 0.004)

(define DTY 0.0016)

(define DPK 0.030)

(define DSW 0.010)

(define DUP 0.22)

(define KR 9.0)

(define KPACC 1800.0)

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
      (set! rx (+ (+ 10.0 (* b (/ 300.0 (- NB 1)))) (* 5.0 (- (Math.random) 0.5))))
      (set! ry (+ (- SH 4.0) (* 3.0 (Math.sin (* b 0.7)))))
      (set! n 0)
      (while (< n NN) {
        (set! sx (+ rx (* 2.0 (- (Math.random) 0.5))))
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
      (set! bb (* 34.0 (Math.sin (+ (* b 1.7) (* t 0.23)))))   ; 逐链的水流偏置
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
        (set! ax (+ (* (+ (Math.sin (+ (* y 0.021) (* t 1.10)))
                          (+ (Math.cos (+ (* x 0.013) (- (* t 0.80) (* b 0.42))))
                             (* 0.85 (Math.sin (+ (* y 0.058) (- (* b 0.29) (* t 1.70)))))))
                        gb)
                     bb))
        (set! ay (- (* (Math.cos (+ (* x 0.017) (+ (* t 0.95) (* b 0.31)))) (* FA 0.6)) FB))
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
        (if (> ny (- SH 3.0)) (set! ny (- SH 3.0)) #f)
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
    (Gfx.fill_rect 0.0 (- SH 4.0) SW 4.0 14.0 30.0 38.0)))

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
      (set! bt (* BMAX (Math.sin (+ (* rx 0.017) (+ (* ry 0.011) (+ (* t 0.9) ph))))))
      (set! bt (+ bt (* (* 0.45 BMAX) (Math.cos (+ (* ry 0.023) (+ (- 0.0 (* t 1.35)) (* ph 2.0)))))))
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
        (Gfx.fill_glow_aa_add FX FY 26.0 110.0 210.0 255.0 0.22)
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
           (+ cx (* r (Math.cos a2))) (+ cy (* r (Math.sin a2))) 2.0 kk)
      (set! k (+ k 1))
    })))

(define hud
  (lambda ()
    (Gfx.draw_text "发光水草" 6 222 150 255 215)
    (Gfx.draw_text "拖动搅水 · 点按激波" 6 24 84 150 170)))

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
                (if (> FVX 700.0) (set! FVX 700.0) #f)
                (if (< FVX (- 0.0 700.0)) (set! FVX (- 0.0 700.0)) #f)
                (if (> FVY 700.0) (set! FVY 700.0) #f)
                (if (< FVY (- 0.0 700.0)) (set! FVY (- 0.0 700.0)) #f)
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
(build_fur)
(build_kelp)
;; 左上角的模式按钮：标签写"能切过去的那一种"（草地 ↔ 水草）
(set! MB (BTN.make "水草" 6 4 56 16))
(BTN.set_font MB 1)
(set! LASTMS (Diag.ms))
(set! T 0.0)
(interact T 0.0167)
(draw T 0.0167)
(hud)
(EX.draw_button)
(Gfx.refresh)
(set! _timer (System.set_interval TICK_MS tick))
