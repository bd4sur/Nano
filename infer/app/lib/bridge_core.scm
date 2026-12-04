;; ============================================================================
;; bridge_core.scm —— 造桥模拟的力学内核（纯 Scheme，**不依赖 Gfx/Touch**，可桌面单跑）
;;
;; 模型（详见 doc/AGENTS.md 的「造桥模拟」条目）：
;;   · 节点：位置/上一位置/质量/逆质量/固定标志/外加集中力（NLF，单位 N）
;;   · 单元：BAR（木/钢，拉压）、BEAM（路面 = BAR + 角度约束）、ROPE（只受拉）
;;            + LINK（卡车刚体连杆，kind=4，不显示不破坏）
;;   · 求解：XPBD，多子步（DT=4ms）+ 每子步 1 迭代 + 对称 Gauss–Seidel（奇偶反向）
;;       轴向：Δλ = −C/(wA+wB+α̃)，α̃ = α/dt²，α = L0/(EA)  ← **物理柔度**
;;       弯曲：C = θ−θ0，Δλ = −C/(wA/r1²+wC/r2²+α̃_θ)，α_θ = 1/(k_θ)，k_θ = EI/h
;;   · 力的读取：**胡克定律**（P = (EA/L0)·(d−L0)），不用乘子 —— 与迭代次数无关
;;   · 破坏：u = max(|P|/P_y, |P_comp|/P_cr)，P_cr = π²EI/L0²；累积损伤 → 断
;;   · 绳索：按 ≤1 m 细分，内部节点自由下垂（悬链线自然涌现），ε ≤ 0 时退出约束
;;
;; 单位一律 SI（米/秒/千克/牛顿/帕）；屏幕像素只在 App 层出现（1 m = 10 px）。
;; 世界坐标原点在屏幕中心（160,120）→ 坐标量级 ≤16 m，float32 有效位够用。
;;
;; 解释器约束（manual.md）：算术恒二元、无一元取负、无 let/list/map/append、
;;   define 只能 (define f (lambda ...))、while 体不是词法区域（局部量一律
;;   lambda 体顶层 define + set!）、/ 与 mod 恒浮点、Math 无 min/max。
;;   热循环只碰形参与 lambda 局部 —— 模块级变量是自由变量（读 ~150ns）。
;; ============================================================================

(native Math)

;; ---- 数值常量 --------------------------------------------------------------
(define PPM 20.0)                 ; 1 m = 20 px（10 → 16 → 20：手指触屏越做越大）
(define DT 0.004)                 ; 物理子步（固定）
(define DT2 0.000016)             ; DT²
(define G 9.81)                   ; 重力加速度 m/s²（世界 y 轴向下为正）
(define AIR 0.9990)               ; 每子步的速度衰减（≈0.25 /s 空气阻尼）
(define VMAX 6.0)                 ; 节点速度上限 m/s
(define MINM 4.0)                 ; 节点质量下限 kg（防"极轻节点被重卡挤压"抖动）
(define PI2 9.86960440)           ; π²
(define EMA 0.12)                 ; 杆力的帧间平滑系数
(define DMG_RATE 0.03)            ; 损伤阈值（u−1 的积分）
(define BREAK_HARD 1.6)           ; 瞬时利用率上限（超过立即断）
(define MUFRIC 0.9)               ; 轮胎-路面摩擦系数
(define VDRIVE 4.0)               ; 卡车最高速度 m/s
(define TRUCK_M 2000.0)           ; 卡车整车质量 kg
(define EISCALE 1.0)             ; 路面弯曲刚度缩放（标定值：见 selftest 的简支梁基准）
(define BENDSOFT 1.0)             ; 弯曲柔度缩放（1 = 按 EI/h 计算）

;; ---- 世界状态（扁平列表，帧内零分配）--------------------------------------
;; 节点
(define NPX (cdr '(0)))           ; x (m)
(define NPY (cdr '(0)))           ; y (m)
(define NQX (cdr '(0)))           ; 上一位置
(define NQY (cdr '(0)))
(define NM  (cdr '(0)))           ; 质量 kg
(define NW  (cdr '(0)))           ; 逆质量 1/kg（固定点 = 0）
(define NKEY (cdr '(0)))          ; 设计节点键（内部/卡车轮节点为 -1）
(define NFIX (cdr '(0)))          ; 1 = 锚点
(define NLF (cdr '(0)))           ; 外加集中力（N，世界 y 方向，向下为正）

;; 单元
(define MA (cdr '(0)))            ; 端点 a
(define MB (cdr '(0)))            ; 端点 b
(define MKIND (cdr '(0)))         ; 0 木 1 钢 2 路面 3 绳索 4 卡车连杆
(define ML0 (cdr '(0)))           ; 静长 m
(define MKA (cdr '(0)))           ; EA/L0  (N/m)
(define MINV (cdr '(0)))          ; 1/(wA+wB+α̃)
(define MPY (cdr '(0)))           ; 屈服力 A·σy (N)
(define MPCR (cdr '(0)))          ; 欧拉屈曲力 π²EI/L0² (N)，0 = 无
(define MROP (cdr '(0)))          ; 1 = 只受拉
(define MSUM (cdr '(0)))          ; 本帧 ΣC（用于取平均应变 → 力）
(define MMAX (cdr '(0)))          ; 本帧 max|C|（用于破坏判据）
(define MF (cdr '(0)))            ; 平滑后的轴力 N（+拉 −压）
(define MU (cdr '(0)))            ; 利用率（0..∞）
(define MBRK (cdr '(0)))          ; 1 = 已断
(define MDMG (cdr '(0)))          ; 累积损伤

;; 弯曲（角度）约束：三点 ia-ib-ic
(define BIA (cdr '(0)))
(define BIB (cdr '(0)))
(define BIC (cdr '(0)))
(define BT0 (cdr '(0)))           ; 静角（弧度）
(define BINV (cdr '(0)))          ; 1/(wA/r1²+wC/r2²+α̃θ)
(define BSUM (cdr '(0)))          ; 本帧 Σλθ（用于算弯矩）
(define BMA (cdr '(0)))           ; 左邻单元下标
(define BMC (cdr '(0)))           ; 右邻单元下标
(define BMY (cdr '(0)))           ; 屈服弯矩 σy·Z
(define MBEND (cdr '(0)))         ; 每根单元的弯曲利用率（帧内临时）
(define BMAXC (cdr '(0)))         ; 每个弯头本帧 max|Δθ|（rad，用于"折角过限"判据）

;; 地形（折线，米）
(define GTX (cdr '(0)))
(define GTY (cdr '(0)))

;; 卡车节点下标（第二辆 = 双车载试验；-1 = 本场没有第二辆）
(define TRUCK -1)
(define TRUCKF -1)
(define TRUCKC -1)
(define TRUCK2 -1)
(define TRUCKF2 -1)
(define TRUCKC2 -1)

;; 诊断
(define SUMN 0)                   ; 最近一次 step 的子步数
(define AMAX 0.0)                 ; 诊断：本轮最大接头折角（rad）

;; ---- 小工具 ---------------------------------------------------------------

(define clear_all
  (lambda ()
    (while (> (length NPX) 0) (pop NPX))
    (while (> (length NPY) 0) (pop NPY))
    (while (> (length NQX) 0) (pop NQX))
    (while (> (length NQY) 0) (pop NQY))
    (while (> (length NM) 0) (pop NM))
    (while (> (length NW) 0) (pop NW))
    (while (> (length NKEY) 0) (pop NKEY))
    (while (> (length NFIX) 0) (pop NFIX))
    (while (> (length NLF) 0) (pop NLF))
    (while (> (length MA) 0) (pop MA))
    (while (> (length MB) 0) (pop MB))
    (while (> (length MKIND) 0) (pop MKIND))
    (while (> (length ML0) 0) (pop ML0))
    (while (> (length MKA) 0) (pop MKA))
    (while (> (length MINV) 0) (pop MINV))
    (while (> (length MPY) 0) (pop MPY))
    (while (> (length MPCR) 0) (pop MPCR))
    (while (> (length MROP) 0) (pop MROP))
    (while (> (length MSUM) 0) (pop MSUM))
    (while (> (length MMAX) 0) (pop MMAX))
    (while (> (length MF) 0) (pop MF))
    (while (> (length MU) 0) (pop MU))
    (while (> (length MBRK) 0) (pop MBRK))
    (while (> (length MDMG) 0) (pop MDMG))
    (while (> (length BIA) 0) (pop BIA))
    (while (> (length BIB) 0) (pop BIB))
    (while (> (length BIC) 0) (pop BIC))
    (while (> (length BT0) 0) (pop BT0))
    (while (> (length BINV) 0) (pop BINV))
    (while (> (length BSUM) 0) (pop BSUM))
    (while (> (length BMA) 0) (pop BMA))
    (while (> (length BMC) 0) (pop BMC))
    (while (> (length BMY) 0) (pop BMY))
    (while (> (length BMAXC) 0) (pop BMAXC))
    (while (> (length GTX) 0) (pop GTX))
    (while (> (length GTY) 0) (pop GTY))
    (while (> (length MBEND) 0) (pop MBEND))
    #undefined))

;; 屏幕像素 → 世界米（x/y 各自独立，原点在屏幕中心）
(define wx (lambda (px) (/ (- px 160.0) PPM)))
(define wy (lambda (py) (/ (- py 120.0) PPM)))

(define add_node
  (lambda (x y key fix)
    (push NPX x) (push NPY y) (push NQX x) (push NQY y)
    (push NM 0.0) (push NW 0.0) (push NKEY key) (push NFIX fix) (push NLF 0.0)
    (- (length NPX) 1)))

(define find_node
  (lambda (key n)
    (define i 0) (define r -1)
    (while (< i n) {
      (if (== (get_item NKEY i) key) (set! r i) #f)
      (set! i (+ i 1)) })
    r))

;; 设计节点：同键复用，否则新建（屏幕像素坐标，须为 10 的整数倍）
(define node_at
  (lambda (px py fix)
    (define key (+ (* px 1000) py))
    (define i (find_node key (length NKEY)))
    (if (< i 0) (add_node (wx px) (wy py) key fix) i)))

;; 细分出来的内部节点（路面/绳索的 1 m 分节点）：键与设计端点同一口径（四舍五入到像素），
;; 键已存在就**复用**那个节点（位置仍取已有节点的）。
;; 为什么要复用：端点可以跨 4 格之后，一根木/钢梁的内部格点很可能先被别的构件占了；
;; 若内部节点一律 add_node，就会出现“两个重合节点各连一半结构”（坑 4）。
(define node_soft
  (lambda (fx fy)
    (define key (+ (* (Math.round fx) 1000) (Math.round fy)))
    (define i (find_node key (length NKEY)))
    (if (< i 0) (add_node (wx fx) (wy fy) key 0) i)))

(define add_member
  (lambda (ia ib kind l0)
    (push MA ia) (push MB ib) (push MKIND kind) (push ML0 l0)
    (push MKA 0.0) (push MINV 0.0) (push MPY 0.0) (push MPCR 0.0)
    (push MROP (if (== kind 3) 1 0))
    (push MSUM 0.0) (push MMAX 0.0) (push MF 0.0) (push MU 0.0)
    (push MBRK 0) (push MDMG 0.0) (push MBEND 0.0)
    (- (length MA) 1)))

;; 一条设计边：路面/绳索按 ≤1 m 自动细分（内部节点不可编辑、不可作为吸附目标）
(define build_edge
  (lambda (ax ay bx by kind)
    (define dx 0.0) (define dy 0.0) (define lpx 0.0)
    (define nseg 1) (define s 0) (define ia 0) (define ib 0) (define prev 0)
    (define nb 0)
    (define fx 0.0) (define fy 0.0) (define sl 0.0)
    (set! dx (- (+ bx 0.0) ax)) (set! dy (- (+ by 0.0) ay))
    (set! lpx (Math.sqrt (+ (* dx dx) (* dy dy))))
    (if (< lpx 1.0) (set! lpx 1.0))
    (if (or (== kind 2) (== kind 3))
        (set! nseg (Math.round (/ lpx PPM)))
        (set! nseg 1))
    (if (< nseg 1) (set! nseg 1))
    (set! sl (/ (/ lpx PPM) nseg))           ; 每段长度（米）
    (set! ia (node_at ax ay 0))
    (set! ib (node_at bx by 0))
    (if (== nseg 1)
        (add_member ia ib kind sl)
        {
          (set! prev ia)
          (set! s 0)
          (while (< s nseg) {
            (if (== s (- nseg 1))
                (add_member prev ib kind sl)
                {
                  (set! fx (+ (+ ax 0.0) (* dx (/ (+ s 1.0) nseg))))
                  (set! fy (+ (+ ay 0.0) (* dy (/ (+ s 1.0) nseg))))
                  ;; 细分出来的内部节点也登记键：设计端点若正好落在这里（网格对齐的
                  ;; 路面每 1 m 一个），会复用它而不是另建一个重合节点（否则桥面与
                  ;; 桁架被"看不见的重复节点"分成两半 —— 实测直接炸出 1.3 MN）。
                  ;; 反过来（端点先建、细分在后）同样复用（node_soft）。
                  (set! nb (node_soft fx fy))
                  (add_member prev nb kind sl)
                  (set! prev nb)
                })
            (set! s (+ s 1)) })
        })
    #undefined))

;; ---- 材料表（SI，量级参照真实材料）----------------------------------------
;;   kind: 0 木 1 钢 2 路面 3 绳索 4 卡车连杆
(define mat_E
  (lambda (k)
    (cond ((== k 0) 1.0e10)      ; 木：10 GPa
          ((== k 1) 2.1e11)      ; 钢：210 GPa
          ((== k 2) 1.0e10)      ; 路面（木桥面）：10 GPa
          ((== k 3) 1.0e11)      ; 钢索（等效）
          (else 1.0e14))))       ; 卡车连杆（近似刚性）
(define mat_A
  (lambda (k)
    (cond ((== k 0) 0.0025)      ; 5×5 cm
          ((== k 1) 0.0015)      ; 空心 5×5 cm
          ((== k 2) 0.0300)      ; 30×10 cm 桥面板
          ((== k 3) 0.0003)      ; φ2 cm 钢索
          (else 0.0100))))
(define mat_I
  (lambda (k)
    (cond ((== k 0) 5.2e-7)      ; 5×5 cm 实心
          ((== k 1) 4.5e-7)      ; 5×5 cm 空心
          ((== k 2) 1.3e-5)      ; 30×8 cm 板（I = b·h³/12）
          ((== k 3) 0.0)
          (else 1.0))))
(define mat_SY
  (lambda (k)
    (cond ((== k 0) 3.0e7)       ; 木：30 MPa
          ((== k 1) 2.5e8)       ; 钢：250 MPa
          ((== k 2) 8.7e5)       ; 木桥面：接头处抗拉很弱（轴向），弯曲另算
          ((== k 3) 8.0e8)       ; 钢索破断
          (else 1.0e12))))
(define mat_LIN                        ; 线密度 kg/m
  (lambda (k)
    (cond ((== k 0) 1.25)
          ((== k 1) 6.0)
          ((== k 2) 12.0)
          ((== k 3) 2.4)
          (else 0.0))))

;; ---- 构建 -----------------------------------------------------------------
;;  edges   : list of (ax ay bx by kind)  屏幕像素（10 的倍数）
;;  anchors : list of (px py)             固定锚点（屏幕像素）
;;  ground  : list of (px py)             地形折线（屏幕像素，x 递增）
;;  sx sy   : 卡车后轴出生点（屏幕像素）；sx < 0 表示不放卡车
(define build
  (lambda (edges anchors ground sx sy)
    (build_impl edges anchors ground sx sy -1.0 -1.0)))

;; 双车载：两辆同样的卡车一前一后（间距由 App 给），用于测试桥对双车荷载的响应。
;;  sx2 sy2 : 第二辆卡车的后轴出生点；< 0 表示只放一辆
(define build2
  (lambda (edges anchors ground sx sy sx2 sy2)
    (build_impl edges anchors ground sx sy sx2 sy2)))

(define build_impl
  (lambda (edges anchors ground sx sy sx2 sy2)
    (define i 0) (define n 0) (define e 0)
    (define ia 0) (define ib 0) (define nn 0) (define nk 0)
    (define L 0.0) (define x1 0.0) (define x2 0.0) (define y1 0.0) (define y2 0.0)
    (define p 0) (define q 0) (define mh 0.0) (define eakind 0)

    (clear_all)
    (set! AMAX 0.0)
    (set! TRUCK -1) (set! TRUCKF -1) (set! TRUCKC -1)
    (set! TRUCK2 -1) (set! TRUCKF2 -1) (set! TRUCKC2 -1)

    ;; 地形
    (set! i 0)
    (set! n (length ground))
    (while (< i n) {
      (push GTX (wx (get_item (get_item ground i) 0)))
      (push GTY (wy (get_item (get_item ground i) 1)))
      (set! i (+ i 1)) })

    ;; 锚点
    (set! i 0)
    (set! n (length anchors))
    (while (< i n) {
      (node_at (get_item (get_item anchors i) 0) (get_item (get_item anchors i) 1) 1)
      (set! i (+ i 1)) })

    ;; 设计边
    (set! i 0)
    (set! n (length edges))
    (while (< i n) {
      (set! e (get_item edges i))
      (build_edge (get_item e 0) (get_item e 1) (get_item e 2) (get_item e 3) (get_item e 4))
      (set! i (+ i 1)) })

    ;; 路面弯曲约束：任意两根路面单元共享一个节点 → 三点角度约束
    ;;  （同一段路面的相邻小段，以及不同路面边在接头处，都覆盖）
    (set! nk (length MA))
    (set! i 0)
    (while (< i nk) {
      (if (== (get_item MKIND i) 2)
          {
            (set! p (+ i 1))
            (while (< p nk) {
              (if (== (get_item MKIND p) 2)
                  {
                    (set! ia (get_item MA i)) (set! ib (get_item MB i))
                    (set! x1 (get_item MA p)) (set! y1 (get_item MB p))
                    (if (== ib x1) (add_bend ia ib (get_item MB p) i p) #f)
                    (if (== ib y1) (add_bend ia ib (get_item MA p) i p) #f)
                    (if (== ia x1) (add_bend ib ia (get_item MB p) p i) #f)
                    (if (== ia y1) (add_bend ib ia (get_item MA p) p i) #f)
                  }
                  #f)
              (set! p (+ p 1)) })
          }
          #f)
      (set! i (+ i 1)) })

    ;; 卡车（三质点刚体：后轴 / 前轴 / 质心）
    (if (>= sx 0)
        {
          (set! TRUCK (place_truck sx sy))
          (set! TRUCKF (+ TRUCK 1))
          (set! TRUCKC (+ TRUCK 2))
        }
        #f)
    (if (>= sx2 0)
        {
          (set! TRUCK2 (place_truck sx2 sy2))
          (set! TRUCKF2 (+ TRUCK2 1))
          (set! TRUCKC2 (+ TRUCK2 2))
        }
        #f)

    ;; 质量集总：每根单元的质量一半给两端
    (set! nk (length MA))
    (set! i 0)
    (while (< i nk) {
      (set! eakind (get_item MKIND i))
      (set! mh (* 0.5 (* (mat_LIN eakind) (get_item ML0 i))))
      (if (> mh 0.0)
          {
            (set! p (get_item MA i)) (set! q (get_item MB i))
            (set_item! NM p (+ (get_item NM p) mh))
            (set_item! NM q (+ (get_item NM q) mh))
          }
          #f)
      (set! i (+ i 1)) })

    ;; 逆质量（锚点 = 0；其余钳到 MINM）
    (set! nn (length NPX))
    (set! i 0)
    (while (< i nn) {
      (if (== (get_item NFIX i) 1)
          (set_item! NW i 0.0)
          {
            (set! mh (get_item NM i))
            (if (< mh MINM) (set! mh MINM))
            (set_item! NM i mh)
            (set_item! NW i (/ 1.0 mh))
          })
      (set! i (+ i 1)) })

    ;; 单元常数
    (set! i 0)
    (while (< i nk) {
      (finish_member i)
      (set! i (+ i 1)) })

    ;; 弯曲约束常数
    (set! i 0)
    (set! n (length BIA))
    (while (< i n) {
      (finish_bend i)
      (set! i (+ i 1)) })
    #undefined))

;; 放一辆卡车（后轴 / 前轴 / 质心三个质点），返回后轴节点下标。
;; 三个节点按下标连续追加（后轴、前轴、质心），调用方据此推出其余两个下标。
(define place_truck
  (lambda (sx sy)
    (define a 0)
    (set! a (add_node (wx sx) (wy sy) -1 0))
    (add_node (wx (+ sx (* 2.0 PPM))) (wy sy) -1 0)
    (add_node (wx (+ sx (* 1.0 PPM))) (wy (- sy (* 0.6 PPM))) -1 0)
    (set_item! NM a (* 0.35 TRUCK_M))
    (set_item! NM (+ a 1) (* 0.35 TRUCK_M))
    (set_item! NM (+ a 2) (* 0.30 TRUCK_M))
    (truck_link a (+ a 1))
    (truck_link a (+ a 2))
    (truck_link (+ a 1) (+ a 2))
    a))

(define truck_link
  (lambda (a b)
    (define dx (- (get_item NPX b) (get_item NPX a)))
    (define dy (- (get_item NPY b) (get_item NPY a)))
    (add_member a b 4 (Math.sqrt (+ (* dx dx) (* dy dy))))))

(define finish_member
  (lambda (i)
    (define k 0) (define l0 0.0) (define ea 0.0) (define ka 0.0)
    (define wa 0.0) (define wb 0.0) (define ia 0) (define ib 0)
    (set! k (get_item MKIND i))
    (set! l0 (get_item ML0 i))
    (if (< l0 0.01) (set! l0 0.01))
    (set! ea (* (mat_E k) (mat_A k)))
    (set! ka (/ ea l0))
    (set! ia (get_item MA i)) (set! ib (get_item MB i))
    (set! wa (get_item NW ia)) (set! wb (get_item NW ib))
    (set_item! MKA i ka)
    (set_item! MINV i (/ 1.0 (+ (+ wa wb) (/ 1.0 (* ka DT2)))))
    (set_item! MPY i (* (mat_A k) (mat_SY k)))
    (if (== k 3)
        (set_item! MPCR i 0.0)
        (set_item! MPCR i (/ (* PI2 (* (mat_E k) (mat_I k))) (* l0 l0))))
    #undefined))

(define add_bend
  (lambda (ia ib ic mi mc)
    (define ax 0.0) (define ay 0.0) (define bx 0.0) (define by 0.0)
    (define cx 0.0) (define cy 0.0) (define e1x 0.0) (define e1y 0.0)
    (define e2x 0.0) (define e2y 0.0)
    (set! ax (get_item NPX ia)) (set! ay (get_item NPY ia))
    (set! bx (get_item NPX ib)) (set! by (get_item NPY ib))
    (set! cx (get_item NPX ic)) (set! cy (get_item NPY ic))
    (set! e1x (- ax bx)) (set! e1y (- ay by))
    (set! e2x (- cx bx)) (set! e2y (- cy by))
    (if (or (< (+ (* e1x e1x) (* e1y e1y)) 0.001)
            (< (+ (* e2x e2x) (* e2y e2y)) 0.001))
        #undefined
        {
          (push BIA ia) (push BIB ib) (push BIC ic)
          (push BT0 (Math.atan2 (- (* e1x e2y) (* e1y e2x))
                                (+ (* e1x e2x) (* e1y e2y))))
          (push BINV 0.0)
          (push BSUM 0.0)
          (push BMA mi)
          (push BMC mc)
          (push BMY 0.0)
          (push BMAXC 0.0)
          #undefined
        })))

(define finish_bend
  (lambda (i)
    (define ia (get_item BIA i)) (define ib (get_item BIB i)) (define ic (get_item BIC i))
    (define e1x 0.0) (define e1y 0.0) (define e2x 0.0) (define e2y 0.0)
    (define r1 0.0) (define r2 0.0) (define h 0.0) (define kt 0.0)
    (define wa 0.0) (define wc 0.0)
    (set! e1x (- (get_item NPX ia) (get_item NPX ib)))
    (set! e1y (- (get_item NPY ia) (get_item NPY ib)))
    (set! e2x (- (get_item NPX ic) (get_item NPX ib)))
    (set! e2y (- (get_item NPY ic) (get_item NPY ib)))
    (set! r1 (Math.sqrt (+ (* e1x e1x) (* e1y e1y))))
    (set! r2 (Math.sqrt (+ (* e2x e2x) (* e2y e2y))))
    (if (< r1 0.05) (set! r1 0.05))
    (if (< r2 0.05) (set! r2 0.05))
    (set! h (* 0.5 (+ r1 r2)))
    ;; k_θ = EI/h  (N·m/rad)，柔度 α = 1/k_θ，α̃ = α/dt²
    (set! kt (/ (* (* EISCALE (mat_E 2)) (mat_I 2)) h))
    (set! wa (get_item NW ia)) (set! wc (get_item NW ic))
    (set_item! BINV i
      (/ 1.0 (+ (+ (/ wa (* r1 r1)) (/ wc (* r2 r2)))
                (* BENDSOFT (/ 1.0 (* kt DT2))))))
    ;; 屈服弯矩 M_y = σy·Z，Z = I/(h/2)，路面梁高取 0.12 m
    (set_item! BMY i (* 2.5e7 (/ (mat_I 2) 0.04)))   ; 桥面抗弯强度 σ=25 MPa
    #undefined))

;; ---- 积分 ---------------------------------------------------------------
(define integrate
  (lambda (px py qx qy w lf nn)
    (define i 0) (define x 0.0) (define y 0.0) (define vx 0.0) (define vy 0.0)
    (define wi 0.0) (define ax 0.0)
    (set! i 0)
    (while (< i nn) {
      (set! wi (get_item w i))
      (if (> wi 0.0)
          {
            (set! x (get_item px i)) (set! y (get_item py i))
            (set! vx (* AIR (- x (get_item qx i))))
            (set! vy (* AIR (- y (get_item qy i))))
            (if (> vx (* VMAX DT)) (set! vx (* VMAX DT)) #f)
            (if (< vx (- 0.0 (* VMAX DT))) (set! vx (- 0.0 (* VMAX DT))) #f)
            (if (> vy (* VMAX DT)) (set! vy (* VMAX DT)) #f)
            (if (< vy (- 0.0 (* VMAX DT))) (set! vy (- 0.0 (* VMAX DT))) #f)
            (set! ax 0.0)
            (set_item! qx i x)
            (set_item! qy i y)
            (set_item! px i (+ (+ x vx) ax))
            (set_item! py i (+ (+ (+ y vy) (* G DT2)) (* (get_item lf i) (* wi DT2))))
          }
          #f)
      (set! i (+ i 1)) })))

;; ---- 轴向约束求解（XPBD，一次投影）--------------------------------------
;; 注意：C = d − L0 的符号即"拉正压负"；只受拉单元在 C<0 时整体跳过。
(define solve
  (lambda (px py w ma mb l0 inv rop sum mx nk fwd)
    (define k 0) (define idx 0) (define ia 0) (define ib 0)
    (define ax 0.0) (define ay 0.0) (define bx 0.0) (define by 0.0)
    (define dx 0.0) (define dy 0.0) (define d 0.0) (define c 0.0)
    (define corr 0.0) (define wa 0.0) (define wb 0.0) (define s 0.0)
    (set! k 0)
    (while (< k nk) {
      (if (== fwd 1)
          (set! idx k)
          (set! idx (- (- nk 1) k)))
      (set! ia (get_item ma idx))
      (set! ib (get_item mb idx))
      (set! ax (get_item px ia)) (set! ay (get_item py ia))
      (set! bx (get_item px ib)) (set! by (get_item py ib))
      (set! dx (- bx ax)) (set! dy (- by ay))
      (set! d (Math.sqrt (+ (* dx dx) (* dy dy))))
      (if (< d 0.000001) (set! d 0.000001))
      (set! c (- d (get_item l0 idx)))
      (if (and (== (get_item rop idx) 1) (< c 0.0)) (set! c 0.0) #f)
      (if (> (Math.abs c) (get_item mx idx))
          (set_item! mx idx (Math.abs c))
          #f)
      (set! corr (* c (get_item inv idx)))
      (set_item! sum idx (+ (get_item sum idx) corr))
      (if (== corr 0.0)
          #f
          {
            (set! s (/ corr d))
            (set! wa (* (get_item w ia) s))
            (set! wb (* (get_item w ib) s))
            (set_item! px ia (+ ax (* dx wa)))
            (set_item! py ia (+ ay (* dy wa)))
            (set_item! px ib (- bx (* dx wb)))
            (set_item! py ib (- by (* dy wb)))
          })
      (set! k (+ k 1)) })))

;; ---- 弯曲（角度）约束：三点 ia-ib-ic ------------------------------------
(define bend_solve
  (lambda (px py w bia bib bic bt0 binv bsum bmax nb fwd)
    (define j 0) (define idx 0) (define ia 0) (define ib 0) (define ic 0)
    (define e1x 0.0) (define e1y 0.0) (define e2x 0.0) (define e2y 0.0)
    (define cr 0.0) (define dt0 0.0) (define ang 0.0) (define c 0.0)
    (define dl 0.0) (define wa 0.0) (define wc 0.0) (define wb 0.0)
    (define k1 0.0) (define k2 0.0)
    (define gax 0.0) (define gay 0.0) (define gcx 0.0) (define gcy 0.0)
    (define gbx 0.0) (define gby 0.0)
    (set! j 0)
    (while (< j nb) {
      (if (== fwd 1)
          (set! idx j)
          (set! idx (- (- nb 1) j)))
      (set! ia (get_item bia idx))
      (set! ib (get_item bib idx))
      (set! ic (get_item bic idx))
      (set! e1x (- (get_item px ia) (get_item px ib)))
      (set! e1y (- (get_item py ia) (get_item py ib)))
      (set! e2x (- (get_item px ic) (get_item px ib)))
      (set! e2y (- (get_item py ic) (get_item py ib)))
      (set! k1 (+ (* e1x e1x) (* e1y e1y)))
      (set! k2 (+ (* e2x e2x) (* e2y e2y)))
      (if (or (< k1 0.0025) (< k2 0.0025))
          #f
          {
            (set! cr (- (* e1x e2y) (* e1y e2x)))
            (set! dt0 (+ (* e1x e2x) (* e1y e2y)))
            (set! ang (Math.atan2 cr dt0))
            (set! c (- ang (get_item bt0 idx)))
            (if (> c 3.14159265) (set! c (- c 6.28318531)) #f)
            (if (< c -3.14159265) (set! c (+ c 6.28318531)) #f)
            ;; ∇_A C = (e1y, −e1x)/k1 ；∇_C C = (−e2y, e2x)/k2 ；∇_B C = −(∇_A+∇_C)
            (set! gax (/ e1y k1)) (set! gay (/ (- 0.0 e1x) k1))
            (set! gcx (/ (- 0.0 e2y) k2)) (set! gcy (/ e2x k2))
            (set! gbx (- 0.0 (+ gax gcx))) (set! gby (- 0.0 (+ gay gcy)))
            (set! wa (get_item w ia)) (set! wb (get_item w ib)) (set! wc (get_item w ic))
            (set! dl (/ (- 0.0 c)
                        (+ (get_item binv idx)
                           (+ (* wb (+ (* gbx gbx) (* gby gby))) 0.0))))
            (set_item! bsum idx (+ (get_item bsum idx) dl))
            (if (> (Math.abs c) (get_item bmax idx))
                (set_item! bmax idx (Math.abs c))
                #f)
            (set_item! px ia (+ (get_item px ia) (* dl (* wa gax))))
            (set_item! py ia (+ (get_item py ia) (* dl (* wa gay))))
            (set_item! px ib (+ (get_item px ib) (* dl (* wb gbx))))
            (set_item! py ib (+ (get_item py ib) (* dl (* wb gby))))
            (set_item! px ic (+ (get_item px ic) (* dl (* wc gcx))))
            (set_item! py ic (+ (get_item py ic) (* dl (* wc gcy))))
          })
      (set! j (+ j 1)) })))

;; ---- 地形：返回某 x 处的地面 y（米）；不在范围内返回 1e9 ------------------
(define ground_y
  (lambda (x)
    (define i 0) (define n 0) (define x1 0.0) (define y1 0.0) (define x2 0.0) (define y2 0.0)
    (define r 1.0e9) (define hit 0)
    (set! n (length GTX))
    (set! i 0)
    (while (< i (- n 1)) {
      (if (== hit 0)
          {
            (set! x1 (get_item GTX i)) (set! y1 (get_item GTY i))
            (set! x2 (get_item GTX (+ i 1))) (set! y2 (get_item GTY (+ i 1)))
            (if (and (>= x x1) (<= x x2))
                {
                  (set! hit 1)
                  (if (< (- x2 x1) 0.0001)
                      (set! r y1)
                      (set! r (+ y1 (* (- y2 y1) (/ (- x x1) (- x2 x1))))))
                }
                #f)
          }
          #f)
      (set! i (+ i 1)) })
    r))

;; ---- 车轮接触：圆 vs 路面单元 / 地形 -------------------------------------
;; 位置投影（按逆质量分摊）+ 沿法向的库仑摩擦（驱动只作用于后轮）。
(define contact
  (lambda (px py qx qy w nk)
    (wheel_pair px py qx qy w nk TRUCK TRUCKF)
    (if (>= TRUCK2 0)
        (wheel_pair px py qx qy w nk TRUCK2 TRUCKF2)
        #f)
    #undefined))

;; 一辆车的两个轮子（后轮驱动、前轮从动）
(define wheel_pair
  (lambda (px py qx qy w nk a f)
    (wheel_on_members px py qx qy w nk a 0.4 1)
    (wheel_on_members px py qx qy w nk f 0.4 0)
    (wheel_ground px py qx qy w a 0.4 1)
    (wheel_ground px py qx qy w f 0.4 0)))

(define wheel_on_members
  (lambda (px py qx qy w nk wi r driven)
    (define k 0) (define ia 0) (define ib 0)
    (define ax 0.0) (define ay 0.0) (define bx 0.0) (define by 0.0)
    (define dx 0.0) (define dy 0.0) (define t 0.0) (define cx 0.0) (define cy 0.0)
    (define ex 0.0) (define ey 0.0) (define d 0.0) (define nx 0.0) (define ny 0.0)
    (define push 0.0) (define wa 0.0) (define wb 0.0) (define ww 0.0)
    (define den 0.0) (define sc 0.0)
    (define wx0 0.0) (define wy0 0.0)
    (set! wx0 (get_item px wi)) (set! wy0 (get_item py wi))
    (set! k 0)
    (while (< k nk) {
      (if (== (get_item MKIND k) 2)
          {
            (set! ia (get_item MA k)) (set! ib (get_item MB k))
            (set! ax (get_item px ia)) (set! ay (get_item py ia))
            (set! bx (get_item px ib)) (set! by (get_item py ib))
            (set! dx (- bx ax)) (set! dy (- by ay))
            (set! t (/ (+ (* (- wx0 ax) dx) (* (- wy0 ay) dy))
                       (+ (+ (* dx dx) (* dy dy)) 0.0000001)))
            (if (< t 0.0) (set! t 0.0) #f)
            (if (> t 1.0) (set! t 1.0) #f)
            (set! cx (+ ax (* dx t))) (set! cy (+ ay (* dy t)))
            (set! ex (- wx0 cx)) (set! ey (- wy0 cy))
            (set! d (Math.sqrt (+ (* ex ex) (* ey ey))))
            (if (< d r)
                {
                  (if (< d 0.0001) (set! d 0.0001) #f)
                  (set! nx (/ ex d)) (set! ny (/ ey d))
                  (set! push (- r d))
                  (set! ww (get_item w wi))
                  (set! wa (get_item w ia)) (set! wb (get_item w ib))
                  (set! den (+ ww (+ (* (- 1.0 t) (* (- 1.0 t) wa))
                                     (* t (* t wb)))))
                  (if (< den 0.0000001) (set! den 0.0000001) #f)
                  (set! sc (/ push den))
                  (set_item! px wi (+ (get_item px wi) (* (* ww sc) nx)))
                  (set_item! py wi (+ (get_item py wi) (* (* ww sc) ny)))
                  (set_item! px ia (- (get_item px ia) (* (* (- 1.0 t) (* wa sc)) nx)))
                  (set_item! py ia (- (get_item py ia) (* (* (- 1.0 t) (* wa sc)) ny)))
                  (set_item! px ib (- (get_item px ib) (* (* t (* wb sc)) nx)))
                  (set_item! py ib (- (get_item py ib) (* (* t (* wb sc)) ny)))
                  (tire_friction px py qx qy wi nx ny push driven)
                  (set! wx0 (get_item px wi)) (set! wy0 (get_item py wi))
                }
                #f)
          }
          #f)
      (set! k (+ k 1)) })))

(define wheel_ground
  (lambda (px py qx qy w wi r driven)
    (define x 0.0) (define y 0.0) (define gy 0.0) (define push 0.0)
    (set! x (get_item px wi)) (set! y (get_item py wi))
    (set! gy (ground_y x))
    (if (> gy 1000.0)
        #undefined
        {
          (if (> (+ y r) gy)
              {
                (set! push (- (+ y r) gy))
                (if (> push 0.5) (set! push 0.5) #f)
                (set_item! py wi (- gy r))
                (tire_friction px py qx qy wi 0.0 -1.0 push driven)
                #undefined
              }
              #undefined)
        })))

;; 轮胎摩擦：用"法向冲量"估计可用的切向冲量上限（μ·N），驱动只加在后轮。
(define tire_friction
  (lambda (px py qx qy wi nx ny push driven)
    (define vx 0.0) (define vy 0.0) (define tx 0.0) (define ty 0.0)
    (define vt 0.0) (define lim 0.0) (define dv 0.0)
    (set! vx (/ (- (get_item px wi) (get_item qx wi)) DT))
    (set! vy (/ (- (get_item py wi) (get_item qy wi)) DT))
    (set! tx (- 0.0 ny)) (set! ty nx)
    (set! vt (+ (* vx tx) (* vy ty)))
    ;; 摩擦上限 μ·N：N 用"这一子步的法向修正量"估计。**必须钳住 push**，否则出生
    ;; 瞬间的初始穿透（零点几像素）会折算出几 m/s 的牵引速度，卡车一落地就窜出去。
    (if (> push 0.005) (set! push 0.005) #f)
    (set! lim (* MUFRIC (/ push DT)))
    (if (== driven 1)
        (if (< vx VDRIVE)
            {
              (set! dv (- VDRIVE vt))
              (if (> dv lim) (set! dv lim) #f)
              (if (< dv (- 0.0 lim)) (set! dv (- 0.0 lim)) #f)
              (set_item! px wi (+ (get_item px wi) (* (* tx dv) DT)))
              (set_item! py wi (+ (get_item py wi) (* (* ty dv) DT)))
            }
            #f)
        #f)
    #undefined))

;; ---- 帧末：应变 → 力 → 利用率 → 损伤/断裂 ---------------------------------
(define frame_end
  (lambda (nsub)
    (define i 0) (define n 0) (define cbar 0.0) (define f 0.0) (define u 0.0)
    (define uy 0.0) (define ub 0.0) (define kind 0) (define py 0.0) (define pcr 0.0)
    ;; 先算弯曲：每根路面单元的弯曲利用率 = |M|/M_y（M = λθ/dt²，相邻两个节点约束取大）
    (set! n (length MA))
    (set! i 0)
    (while (< i n) { (set_item! MBEND i 0.0) (set! i (+ i 1)) })
    (set! i 0)
    (set! n (length BIA))
    (while (< i n) {
      ;; 桥面板是**分段接头**的：接头折角超过 ~14°（0.25 rad）就崩（等价于板材/连接件断裂）。
      ;; 这条判据同时是"只铺一条路走 8 m 大跨"会失败的原因 —— 悬垂成悬链线后
      ;; 接头必然折过头。
      (if (> (get_item BMAXC i) AMAX) (set! AMAX (get_item BMAXC i)) #f)
      (if (> (get_item BMAXC i) 0.55)
          {
            (set_item! MBEND (get_item BMA i) 2.0)
            (set_item! MBEND (get_item BMC i) 2.0)
          }
          #f)
      (set! i (+ i 1)) })
    (set! n (length MA))
    (set! i 0)
    (while (< i n) {
      (set! kind (get_item MKIND i))
      (if (== (get_item MBRK i) 1)
          #f
          {
            ;; XPBD：约束乘子 λ 累积 → 约束力 = λ/dt²（与迭代次数/柔度无关）
            (set! cbar (/ (/ (get_item MSUM i) nsub) DT2))
            (set! f cbar)
            (if (== kind 3) (if (< f 0.0) (set! f 0.0) #f) #f)
            (set_item! MF i (+ (get_item MF i)
                               (* EMA (- f (get_item MF i)))))
            (if (== kind 4)
                (set! u 0.0)
                {
                  (set! py (get_item MPY i))
                  (set! pcr (get_item MPCR i))
                  (set! uy (/ (Math.abs (get_item MF i)) py))
                  (set! ub 0.0)
                  (if (and (> pcr 0.0) (< (get_item MF i) 0.0))
                      (set! ub (/ (- 0.0 (get_item MF i)) pcr))
                      #f)
                  (if (> ub uy) (set! u ub) (set! u uy))
                  ;; 弯曲项只来自"接头折角过限"（见上面 BMAXC 判据）；不用 λθ 当弯矩：
                  ;; 角度约束的柔度远大于质量项，单迭代下 λθ 会随抖动放大一个量级。
                  (if (> (get_item MBEND i) u) (set! u (get_item MBEND i)) #f)
                })
            (set_item! MU i (+ (get_item MU i) (* 0.3 (- u (get_item MU i)))))
            (if (> u 1.0)
                {
                  (set_item! MDMG i (+ (get_item MDMG i)
                                       (* (* (- u 1.0) DT) nsub)))
                  (if (or (> u BREAK_HARD)
                          (> (get_item MDMG i) DMG_RATE))
                      {
                        (set_item! MBRK i 1)
                        (set_item! MINV i 0.0)
                        (set_item! MKA i 0.0)
                      }
                      #f)
                }
                #f)
          })
      (set! i (+ i 1)) })
    #undefined))

;; ---- 每拍推进 -------------------------------------------------------------
(define step
  (lambda (nsub)
    (define s 0) (define i 0)
    (define px NPX) (define py NPY) (define qx NQX) (define qy NQY)
    (define w NW) (define lf NLF)
    (define nn (length NPX)) (define nk (length MA)) (define nb (length BIA))
    (define sum MSUM) (define mx MMAX)
    (define ma MA) (define mb MB) (define l0 ML0) (define inv MINV)
    (define rop MROP) (define bia BIA) (define bib BIB) (define bic BIC)
    (define bt0 BT0) (define binv BINV) (define bsum BSUM) (define bmax BMAXC)
    (set! SUMN nsub)
    (set! i 0)
    (while (< i nk) { (set_item! sum i 0.0) (set_item! mx i 0.0) (set! i (+ i 1)) })
    (set! i 0)
    (while (< i nb) { (set_item! bsum i 0.0) (set_item! bmax i 0.0) (set! i (+ i 1)) })
    (set! s 0)
    (while (< s nsub) {
      (integrate px py qx qy w lf nn)
      (if (== (mod s 2) 0)
          {
            (solve px py w ma mb l0 inv rop sum mx nk 1)
            (bend_solve px py w bia bib bic bt0 binv bsum bmax nb 1)
          }
          {
            (solve px py w ma mb l0 inv rop sum mx nk 0)
            (bend_solve px py w bia bib bic bt0 binv bsum bmax nb 0)
          })
      (if (>= TRUCK 0) (contact px py qx qy w nk) #f)
      (set! s (+ s 1)) })
    (frame_end nsub)
    #undefined))

;; ---- 只读查询（供 App 渲染/判定）------------------------------------------
(define node_px (lambda (i) (+ 160.0 (* (get_item NPX i) PPM))))
(define node_py (lambda (i) (+ 120.0 (* (get_item NPY i) PPM))))
(define node_key (lambda (i) (get_item NKEY i)))     ; <0 = 卡车节点
(define node_fixed (lambda (i) (get_item NFIX i)))
(define truck_px (lambda () (node_px TRUCK)))
(define truck_py (lambda () (node_py TRUCK)))
;; 第二辆卡车（<=0 表示本场只有一辆）
(define has_truck2 (lambda () (if (>= TRUCK2 0) 1 0)))
(define truck2_px (lambda () (if (>= TRUCK2 0) (node_px TRUCK2) -999.0)))
(define truck2_py (lambda () (if (>= TRUCK2 0) (node_py TRUCK2) -999.0)))
;; 车队最前 / 最后一辆车的关键点（判定「卡住」「到达终点」「掉下去」都按整队算）
(define truck_lead_px (lambda () (if (>= TRUCK2 0) (node_px TRUCK2) (node_px TRUCK))))
(define truck_last_px (lambda () (node_px TRUCK)))
(define truck_last_fx (lambda () (if (>= TRUCK2 0) (node_px TRUCKF2) (node_px TRUCKF))))
(define truck_last_py (lambda () (if (>= TRUCK2 0) (node_py TRUCK2) (node_py TRUCK))))
;; 任意一辆车掉到 y 以下即算坠落
(define truck_fallen
  (lambda (ylim)
    (if (> (truck_py) ylim) #t
        (if (>= TRUCK2 0) (> (truck2_py) ylim) #f))))
(define member_force (lambda (k) (get_item MF k)))
(define member_util (lambda (k) (get_item MU k)))
(define member_broken (lambda (k) (get_item MBRK k)))

;; 结构统计：最大利用率、已断根数
(define max_util
  (lambda ()
    (define i 0) (define n (length MA)) (define r 0.0) (define u 0.0)
    (set! i 0)
    (while (< i n) {
      (if (not (== (get_item MKIND i) 4))
          {
            (set! u (get_item MU i))
            (if (> u r) (set! r u) #f)
          }
          #f)
      (set! i (+ i 1)) })
    r))

(define broken_count
  (lambda ()
    (define i 0) (define n (length MA)) (define r 0)
    (set! i 0)
    (while (< i n) {
      (if (== (get_item MBRK i) 1) (set! r (+ r 1)) #f)
      (set! i (+ i 1)) })
    r))
