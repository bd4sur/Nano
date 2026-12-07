;; ============================================================================
;; 大气散射算法库（Atmos）—— 灵机（Animac）模块
;;
;; 提供 5 种大气散射算法，供 sky.scm（天象仪 UI）与 ephemeris.scm（天空页背景）
;; 共用；只依赖 Math，不依赖 Gfx / 时钟 / 文件系统 / UI。
;;
;; 用法：
;;   (Atmos.setup model radius sun_x sun_y sun_z sun_alt_deg)
;;   (Atmos.shade dx dy)          ; dx/dy 为相对天顶投影中心的像素偏移
;;   (Atmos.get_r) (Atmos.get_g) (Atmos.get_b)   ; 0..255
;;
;; 模型编号与算法：
;;   0 瑞利-米氏解析散射(Kasten-Young 大气质量)
;;   1 Nishita 单次散射(4x4 路径积分)
;;   2 Nishita 一阶+二阶多次散射(9 方向)
;;   3 Bruneton/Hillaire 透射率+多重散射 LUT(ACES)
;;   4 Hillaire 天空视图 LUT(AgX)
;; ============================================================================

(native Math)

(define PI 3.141592653589793)
(define K_THETA 1.0)
(define K_DEG 1.0)
(define a_model 0)
(define a_radius 60.0)
(define sun_x 0.0) (define sun_y 0.0) (define sun_z 1.0)
(define sun_alt_deg 90.0)
(define pad_grid
  (lambda (acc n) {
    (define i 0)
    (while (< i n) { (push acc 0.0) (set! i (+ i 1)) })
    acc
  }))


;; ---- 模型 1（解析模型，scatter_model_1）------------------------------------
;; 常数与 celestial.c scatter_model_1 一致，Rayleigh 参考波长 550nm：
;;   β_R = 0.3×(550/680)⁴ ≈ 0.128392    β_G = 0.3    β_B = 0.3×(550/450)⁴ ≈ 0.669455
;;   Mie 相函数 g=0.9 → (1+g²-2g·cosθ)^-1.5；密度因子 exp(-v_z/8.5)；
;;   Kasten_Young 大气质量 AM=1/(cos z+0.50572·(96.07995-z_°)^-1.6364)；
;;   臭氧吸收 {0.005,0.040,0.025}×0.8；高度衰减 exp(-(alt/20)⁴)+0.01；增益 2。

(define sun_am 1.0)                 ; 太阳方向大气质量
(define attn_sc 1.0)                ; 太阳高度衰减尺度
(define oz_r 1.0)                   ; 臭氧透射（模型 1/2 共用这三个槽，按当前模型重算）
(define oz_g 1.0)
(define oz_b 1.0)
(define night_attr 1.0)             ; 太阳低于地平线时的额外衰减

(define model1_setup
  (lambda () {
    (if (>= sun_alt_deg 0.0)
        { ;; Kasten-Young：z_° = 90-alt → 96.07995 - z_° = 6.07995 + alt
          (set! sun_am (/ 1.0 (+ sun_z (* 0.50572 (Math.pow (+ 6.07995 sun_alt_deg) -1.6364)))))
          (set! attn_sc (+ (Math.exp (- 0.0 (Math.pow (/ sun_alt_deg 20.0) 4.0))) 0.01))
          (set! night_attr 1.0) }
        { (set! sun_am 40.0)
          (set! attn_sc 1.0)
          (define na (Math.exp (* 0.016 sun_alt_deg)))
          (if (< na 0.0) { (set! na 0.0) })
          (set! night_attr na) })
    (set! oz_r (Math.exp (* -0.004 sun_am)))
    (set! oz_g (Math.exp (* -0.032 sun_am)))
    (set! oz_b (Math.exp (* -0.020 sun_am)))
  }))

;; ---- 模型 2（Nishita 单次散射，scatter_model_2）----------------------------
;; 瑞利系数 β_c = 0.04·(550/λ_c)⁴，λ = {680,550,450}nm：
;;   β_R ≈ 0.0171189   β_G = 0.04   β_B ≈ 0.0892608
;; 米氏系数 β_Mie = 0.05，相函数 g = 0.76：3(1-g²)/(8π(2+g²)) ≈ 0.0195609
;; 臭氧吸收 {0.005,0.040,0.025} × 0.16；大气标高 H = 8；分层数 S = 4；
;; 全局增益 2.0（×255 → 510）。
;; 积分核常量表 PC_i / PS_i（i = 0..3；i=0 的 PC 为 0，故只存 1..3）：
;;   PC = {0, 0.0486750489, 0.1244913814, 0.2130601100}
;;   PS = {0.7144244989, 0.4506483840, 0.2538775826, 0.1077863443}
(define BETA_R 0.0171189)
(define BETA_G 0.04)
(define BETA_B 0.0892608)
(define TAU_R 0.0721189)            ; β_R + 1.1·β_Mie
(define TAU_G 0.095)                ; β_G + 1.1·β_Mie
(define TAU_B 0.1442608)            ; β_B + 1.1·β_Mie

(define PC1 0.0486750489)
(define PC2 0.1244913814)
(define PC3 0.2130601100)
(define PS1 0.4506483840)
(define PS2 0.2538775826)
(define PS3 0.1077863443)

;; 帧级预计算（与 celestial.c scatter_model_2 一致）：
;;   R = (3000-300)·e^{-0.1·alt} + 300（alt≥0）；(3000-60)·e^{0.2·alt} + 60（alt<0）
;;   L_sun = √(R² - (R-H)²cos²alt) - (R-H)sin(alt)；臭氧透射 exp(-吸收×L_sun×0.16)
(define r_atm 300.0)
(define r_atm2 90000.0)
(define r_rm 292.0)
(define r_rm2 85264.0)
(define l_sun 0.0)

(define model2_setup
  (lambda () {
    (if (>= sun_alt_deg 0.0)
        { (set! r_atm (+ (* 2700.0 (Math.exp (* -0.1 sun_alt_deg))) 300.0)) }
        { (set! r_atm (+ (* 2940.0 (Math.exp (* 0.2 sun_alt_deg))) 60.0)) })
    (set! r_atm2 (* r_atm r_atm))
    (set! r_rm (- r_atm 8.0))
    (set! r_rm2 (* r_rm r_rm))
    ;; cos²(alt) = sun_x² + sun_y²（一般方位）
    (set! l_sun (- (Math.sqrt (- r_atm2 (* r_rm2 (+ (* sun_x sun_x) (* sun_y sun_y)))))
                   (* r_rm sun_z)))
    (set! oz_r (Math.exp (* -0.0008 l_sun)))
    (set! oz_g (Math.exp (* -0.0064 l_sun)))
    (set! oz_b (Math.exp (* -0.004 l_sun)))
  }))


;; ---- 模型 1 的颜色（由 shade1 的散射部分抽出）----------------------------
(define color1
  (lambda (r vx vy vz) {
    (define vam (/ 1.0 (+ vz (* 0.50572 (Math.pow (- 96.07995 (* r K_DEG)) -1.6364)))))
    (define cos_t (+ (* vx sun_x) (+ (* vy sun_y) (* vz sun_z))))
    (define mie_b (* 0.001 vam))
    (if (> mie_b 0.1) (set! mie_b 0.1))
    (define mie_p (Math.pow (- 1.81 (* 1.8 cos_t)) -1.5))
    (define ray_p (* 0.75 (+ 1.0 (* cos_t cos_t))))
    (define q (* vam attn_sc))
    (define vzd (/ vz 8.5))
    (define e_r (Math.exp (- 0.0 (+ (* (+ 0.128392 mie_b) q) vzd))))
    (define e_g (Math.exp (- 0.0 (+ (* (+ 0.3 mie_b) q) vzd))))
    (define e_b (Math.exp (- 0.0 (+ (* (+ 0.669455 mie_b) q) vzd))))
    (define g (* 510.0 night_attr))
    (set! out_r (* g (* (+ (* 0.128392 ray_p) (* mie_b mie_p)) (* e_r oz_r))))
    (set! out_g (* g (* (+ (* 0.3 ray_p) (* mie_b mie_p)) (* e_g oz_g))))
    (set! out_b (* g (* (+ (* 0.669455 ray_p) (* mie_b mie_p)) (* e_b oz_b))))
  }))


;; ---- 模型 2 的颜色（由 shade2 的散射部分抽出）----------------------------
(define color2
  (lambda (sin_t vx vy vz) {
    (define l_ray (- (Math.sqrt (- r_atm2 (* r_rm2 (* sin_t sin_t)))) (* r_rm vz)))
    (define cos_t (+ (* vx sun_x) (+ (* vy sun_y) (* vz sun_z))))
    (define one_c2 (+ 1.0 (* cos_t cos_t)))
    (define ray_p (* 0.75 one_c2))
    (define mie_p (* 0.0195609 (* one_c2 (Math.pow (- 1.5776 (* 1.52 cos_t)) -1.5))))
    (define a1 (+ (* l_ray PC1) (* l_sun PS1)))
    (define a2 (+ (* l_ray PC2) (* l_sun PS2)))
    (define a3 (+ (* l_ray PC3) (* l_sun PS3)))
    (define acc_r (+ (* (Math.exp (- 0.0 (* TAU_R a1))) PC1)
                     (+ (* (Math.exp (- 0.0 (* TAU_R a2))) PC2)
                        (* (Math.exp (- 0.0 (* TAU_R a3))) PC3))))
    (define acc_g (+ (* (Math.exp (- 0.0 (* TAU_G a1))) PC1)
                     (+ (* (Math.exp (- 0.0 (* TAU_G a2))) PC2)
                        (* (Math.exp (- 0.0 (* TAU_G a3))) PC3))))
    (define acc_b (+ (* (Math.exp (- 0.0 (* TAU_B a1))) PC1)
                     (+ (* (Math.exp (- 0.0 (* TAU_B a2))) PC2)
                        (* (Math.exp (- 0.0 (* TAU_B a3))) PC3))))
    (set! out_r (* 510.0 (* l_ray (* (* acc_r (+ (* BETA_R ray_p) (* 0.05 mie_p))) oz_r))))
    (set! out_g (* 510.0 (* l_ray (* (* acc_g (+ (* BETA_G ray_p) (* 0.05 mie_p))) oz_g))))
    (set! out_b (* 510.0 (* l_ray (* (* acc_b (+ (* BETA_B ray_p) (* 0.05 mie_p))) oz_b))))
  }))

;; ---- 模型 3（Nishita 一阶 + 二阶多次散射，scatter_model_3）------------------
;; 全部物理常数与积分分辨率均与原实现一致：
;;   Re=6360km  Ra=6420km  Hr=7994m  Hm=1200m
;;   βR={5.8,13.5,33.1}e_6   β_Mie=16e-6   β_Mie消光=1.6e-6   g=0.76   SUN=20
;;   一阶步进 NV=36/NL=1；二阶视线采样 V2=2；二阶步进 NV2=2/NL2=2；9 个环境方向
;;   臭氧 {0.020,0.040,0.000}×90；夜天光 {0.05,0.06,0.12}；HDR ε=0.2
(define Re 6360000.0)               ; 地球半径 (m)
(define Ra 6420000.0)               ; 大气层外边界半径 (m)
(define Hr 7994.0)                  ; Rayleigh 标高 (m)
(define Hm 1200.0)                  ; Mie 标高 (m)
(define bR0 0.0000058)              ; Rayleigh 散射系数（R）
(define bR1 0.0000135)              ; Rayleigh 散射系数（G）
(define bR2 0.0000331)              ; Rayleigh 散射系数（B）
(define bM 0.000016)                ; Mie 散射系数
(define bMe 0.0000016)              ; Mie 消光系数（= 0.1·bM）
(define Re1 6360001.0)              ; 观测点半径（海平面 + 1m）
(define SUNF 20.0)                  ; 太阳强度归一化系数
(define V2 2)                       ; 二阶多次散射的视线采样数（B2 优化，原为 3）

;; 相位函数参考实现（热路径已手工内联，见 scatter_v）：
;; phaseR(μ) = 3/(16π)·(1+μ²)
;; phaseM(μ) = 3/(8π)·(1-g²)(1+μ²) / ((2+g²)·(1+g²-2gμ)^1.5)，g=0.76
(define phase_r (lambda (mu) (* 0.05968310365946075 (+ 1.0 (* mu mu)))))
(define phase_m
  (lambda (mu) {
    (define base (- 1.5776 (* 1.52 mu)))
    (if (< base 0.0000000001) { (set! base 0.0000000001) })
    (* 0.1193662073189215
       (/ (* 0.4224 (+ 1.0 (* mu mu))) (* 2.5776 (Math.pow base 1.5))))
  }))

;; HDR 色调映射：((√(1+ε))/2)·(√((1+x)²+ε) - √((1-x)²+ε))，ε=0.2
(define hdr_map
  (lambda (x) {
    (define v (* 0.5477225575051661
                 (- (Math.sqrt (+ (* (+ 1.0 x) (+ 1.0 x)) 0.2))
                    (Math.sqrt (+ (* (- 1.0 x) (- 1.0 x)) 0.2)))))
    (if (> v 1.0) { (set! v 1.0) })
    (if (< v 0.0) { (set! v 0.0) })
    v
  }))

;; ---- 射线-球面求交参考实现 ------------------------------------------------
;; 热路径均已内联；本函数与 rt0/rt1 仅作为参考/文档保留。
(define rt0 0.0)
(define rt1 0.0)
(define rsi
  (lambda (ox oy oz dx dy dz rad) {
    (define p (+ (* ox dx) (+ (* oy dy) (* oz dz))))
    (define c (- (+ (* ox ox) (+ (* oy oy) (* oz oz))) (* rad rad)))
    (define disc (- (* p p) c))
    (if (< disc 0.0)
        { (set! rt0 0.0) (set! rt1 0.0) 0 }
        { (define sq (Math.sqrt disc))
          (set! rt0 (- (- 0.0 p) sq))
          (set! rt1 (- sq p))
          1 })
  }))

;; ---- 路径积分（Nishita 公式 4/5）：沿 o+t·d 求 Rayleigh/Mie 加权光学深度 --
;; nV 个主采样点，每点向太阳方向再取 nL 个采样点做地球遮蔽检测与透射率累积。
;; 结果写入 m_r0..m_r2（Rayleigh 三通道）与 m_m0..m_m2（Mie 三通道）。
(define m_r0 0.0)
(define m_r1 0.0)
(define m_r2 0.0)
(define m_m0 0.0)
(define m_m1 0.0)
(define m_m2 0.0)

(define march
  (lambda (ox oy oz dx dy dz t0 t1 nV nL) {
    (define seg (/ (- t1 t0) nV))
    (define i 0)
    (define j 0)
    (define t 0.0)
    (define wx 0.0) (define wy 0.0) (define wz 0.0) (define h 0.0)
    (define dR 0.0) (define dM 0.0) (define odR 0.0) (define odM 0.0)
    (define lSeg 0.0) (define lR 0.0) (define lM 0.0) (define blocked 0)
    (define lt 0.0) (define lx 0.0) (define ly 0.0) (define lz 0.0) (define lh 0.0)
    (define r2 0.0) (define sp 0.0) (define sdisc 0.0) (define st1 0.0)
    (define oR 0.0) (define oM 0.0)
    (define sr0 0.0) (define sr1 0.0) (define sr2 0.0)
    (define sm0 0.0) (define sm1 0.0) (define sm2 0.0)
    (set! odR 0.0) (set! odM 0.0)
    (set! sr0 0.0) (set! sr1 0.0) (set! sr2 0.0)
    (set! sm0 0.0) (set! sm1 0.0) (set! sm2 0.0)
    (while (< i nV) {
      (set! t (+ t0 (* (+ i 0.5) seg)))
      (set! wx (+ ox (* dx t)))
      (set! wy (+ oy (* dy t)))
      (set! wz (+ oz (* dz t)))
      (set! r2 (+ (* wx wx) (+ (* wy wy) (* wz wz))))
      (set! h (- (Math.sqrt r2) Re))
      (set! dR (* (Math.exp (- 0.0 (/ h Hr))) seg))
      (set! dM (* (Math.exp (- 0.0 (/ h Hm))) seg))
      (set! odR (+ odR dR))
      (set! odM (+ odM dM))
      (set! sp (+ (* wx sun_x) (+ (* wy sun_y) (* wz sun_z))))
      (set! sdisc (- (* sp sp) (- r2 (* Ra Ra))))
      (if (>= sdisc 0.0)
          { (set! st1 (- (Math.sqrt sdisc) sp))
            (if (> st1 0.0)
                {
                  (set! lSeg (/ st1 nL))
                  (set! lR 0.0) (set! lM 0.0) (set! blocked 0) (set! j 0)
                  (while (< j nL) {
                    (set! lt (* (+ j 0.5) lSeg))
                    (set! lx (+ wx (* sun_x lt)))
                    (set! ly (+ wy (* sun_y lt)))
                    (set! lz (+ wz (* sun_z lt)))
                    (set! lh (- (Math.sqrt (+ (* lx lx) (+ (* ly ly) (* lz lz)))) Re))
                    (if (< lh 0.0)
                        { (set! blocked 1) (set! j nL) }
                        { (set! lR (+ lR (* (Math.exp (- 0.0 (/ lh Hr))) lSeg)))
                          (set! lM (+ lM (* (Math.exp (- 0.0 (/ lh Hm))) lSeg)))
                          (set! j (+ j 1)) })
                  })
                  (if (== blocked 0)
                      {
                        (set! oR (+ odR lR))
                        (set! oM (+ odM lM))
                        (define e0 (Math.exp (- 0.0 (+ (* bR0 oR) (* bMe oM)))))
                        (define e1 (Math.exp (- 0.0 (+ (* bR1 oR) (* bMe oM)))))
                        (define e2 (Math.exp (- 0.0 (+ (* bR2 oR) (* bMe oM)))))
                        (set! sr0 (+ sr0 (* e0 dR)))
                        (set! sr1 (+ sr1 (* e1 dR)))
                        (set! sr2 (+ sr2 (* e2 dR)))
                        (set! sm0 (+ sm0 (* e0 dM)))
                        (set! sm1 (+ sm1 (* e1 dM)))
                        (set! sm2 (+ sm2 (* e2 dM)))
                      })
                })
          })
      (set! i (+ i 1))
    })
    (set! m_r0 sr0) (set! m_r1 sr1) (set! m_r2 sr2)
    (set! m_m0 sm0) (set! m_m1 sm1) (set! m_m2 sm2)
  }))

;; ---- 上半球 9 个固定采样方向（归一化；天顶、偏东/西/北/南上、四个斜向）----
(define amb_x '(0.0 0.8944272 -0.8944272 0.0 0.0 0.6666667 -0.6666667 0.6666667 -0.6666667))
(define amb_y '(0.0 0.0 0.0 0.8944272 -0.8944272 0.6666667 0.6666667 -0.6666667 -0.6666667))
(define amb_z '(1.0 0.4472136 0.4472136 0.4472136 0.4472136 0.3333333 0.3333333 0.3333333 0.3333333))

;; 每帧常量：太阳位置一变就要重算，但与视线/采样点无关的东西全部预先算好。
;;   dom_g                    二阶多次散射的全球照射度（只依赖太阳高度）
;;   akr0/akr1/akr2/akm[k]   第 k 个环境方向的 "SUNF·β·相位·dom_g" 系数
(define dom_g 0.0)
(define akr0 '())
(define akr1 '())
(define akr2 '())
(define akm '())

(define frame_setup
  (lambda () {
    (define sal (* (/ sun_alt_deg 10.0) (/ sun_alt_deg 10.0)))
    (set! dom_g (* (* 2.0 (/ PI 9.0)) (+ (* 14.0 (Math.exp (- 0.0 sal))) 2.0)))
    ;; 新建列表：模块级 '() 字面量是静态槽，反复 push 会跨帧累积
    (define l0 (cdr (cons 0.0 '())))
    (define l1 (cdr (cons 0.0 '())))
    (define l2 (cdr (cons 0.0 '())))
    (define lm (cdr (cons 0.0 '())))
    (define k 0)
    (while (< k 9) {
      (define adx (get_item amb_x k))
      (define ady (get_item amb_y k))
      (define adz (get_item amb_z k))
      (define mu (+ (* adx sun_x) (+ (* ady sun_y) (* adz sun_z))))
      (define m1 (+ 1.0 (* mu mu)))
      (define p_r (* 0.05968310365946075 m1))
      (define base (- 1.5776 (* 1.52 mu)))
      (if (< base 0.0000000001) { (set! base 0.0000000001) })
      (define p_m (* 0.1193662073189215
                    (/ (* 0.4224 m1) (* 2.5776 (* base (Math.sqrt base))))))
      (push l0 (* (* SUNF bR0) (* p_r dom_g)))
      (push l1 (* (* SUNF bR1) (* p_r dom_g)))
      (push l2 (* (* SUNF bR2) (* p_r dom_g)))
      (push lm (* (* SUNF bM) (* p_m dom_g)))
      (set! k (+ k 1))
    })
    (set! akr0 l0)
    (set! akr1 l1)
    (set! akr2 l2)
    (set! akm lm)
  }))

;; ---- 单视线方向的散射颜色（模型 3，对应 scatter_model_3 主体）-------------
;; 输入视线单位向量 (vx,vy,vz) 与视线仰角 elev_deg；结果写入 out_r/out_g/out_b。
(define out_r 0.0)
(define out_g 0.0)
(define out_b 0.0)

(define scatter_v
  (lambda (vx vy vz elev_deg) {
    (define tmin 0.0)
    (define tmax 0.0)
    (define c0 0.0) (define c1 0.0) (define c2 0.0)
    (define seg_v 0.0)
    (define od_r 0.0) (define od_m 0.0)
    (define dR2 0.0) (define dM2 0.0)
    (define i 0) (define k 0)
    (define t 0.0) (define wx 0.0) (define wy 0.0) (define wz 0.0) (define h 0.0)
    (define tv0 0.0) (define tv1 0.0) (define tv2 0.0)
    (define adx 0.0) (define ady 0.0) (define adz 0.0)
    (define mu_s 0.0)
    (define r2 0.0) (define ap 0.0) (define sdisc 0.0) (define st1 0.0)
    (define p_rs 0.0) (define p_ms 0.0)
    (define sg0 0.0) (define sg1 0.0) (define sg2 0.0)
    (define mu1 0.0)
    ;; B1 内联临时量：phase_m 的 (1+g²−2gμ) 底数、HDR 映射中间值
    (define pmb 0.0) (define hq 0.0)
    ;; 观测点在大气内部：入射根 t0<0，故积分起点 tMin=0；终点为大气出射根
    ;; 内联 rsi（o=(0,0,Re1)）：p=Re1·vz、c=Re1²-R² ⇒ t=p∓√(p²+c的相反数)
    (define cz (* Re1 vz))
    (define cz2 (* cz cz))
    (set! tmin 0.0)
    (set! tmax (- (Math.sqrt (+ cz2 (- (* Ra Ra) (* Re1 Re1)))) cz))
    ;; 地球遮挡（朝天顶的视线不会命中，保留与原实现一致的判据）
    (define dE (+ cz2 (- (* Re Re) (* Re1 Re1))))
    (if (>= dE 0.0)
        { (define rt0v (- (- 0.0 cz) (Math.sqrt dE)))
          (if (> rt0v 1.0) { (if (< rt0v tmax) { (set! tmax rt0v) }) }) })
    (if (<= tmax tmin)
        { (set! out_r 0.0) (set! out_g 0.0) (set! out_b 0.0) }
        {
          ;; ---- 一阶单次散射 ----
          (set! mu1 (+ (* vx sun_x) (+ (* vy sun_y) (* vz sun_z))))
          ;; B1：phase_r / phase_m 内联（表达式与函数体逐字一致）
          (define m1_1 (+ 1.0 (* mu1 mu1)))
          (define p_r1 (* 0.05968310365946075 m1_1))
          (set! pmb (- 1.5776 (* 1.52 mu1)))
          (if (< pmb 0.0000000001) { (set! pmb 0.0000000001) })
          (define p_m1 (* 0.1193662073189215
                         (/ (* 0.4224 m1_1)
                            (* 2.5776 (* pmb (Math.sqrt pmb))))))
          (march 0.0 0.0 Re1 vx vy vz tmin tmax 36 1)
          (set! c0 (* SUNF (+ (* (* m_r0 bR0) p_r1) (* (* m_m0 bM) p_m1))))
          (set! c1 (* SUNF (+ (* (* m_r1 bR1) p_r1) (* (* m_m1 bM) p_m1))))
          (set! c2 (* SUNF (+ (* (* m_r2 bR2) p_r1) (* (* m_m2 bM) p_m1))))
          ;; ---- 二阶多次散射：视线路径 V2 个采样点 × 上半球 9 个方向 ----
          (set! seg_v (/ (- tmax tmin) V2))
          (set! od_r 0.0) (set! od_m 0.0) (set! i 0)
          (while (< i V2) {
            (set! t (+ tmin (* (+ i 0.5) seg_v)))
            (set! wx (* vx t))
            (set! wy (* vy t))
            (set! wz (+ Re1 (* vz t)))
            (set! r2 (+ (* wx wx) (+ (* wy wy) (* wz wz))))
            (set! h (- (Math.sqrt r2) Re))
            (if (>= h 0.0)
                {
                  (set! dR2 (* (Math.exp (- 0.0 (/ h Hr))) seg_v))
                  (set! dM2 (* (Math.exp (- 0.0 (/ h Hm))) seg_v))
                  (set! od_r (+ od_r dR2))
                  (set! od_m (+ od_m dM2))
                  (set! tv0 (Math.exp (- 0.0 (+ (* bR0 od_r) (* bMe od_m)))))
                  (set! tv1 (Math.exp (- 0.0 (+ (* bR1 od_r) (* bMe od_m)))))
                  (set! tv2 (Math.exp (- 0.0 (+ (* bR2 od_r) (* bMe od_m)))))
                  (set! k 0)
                  (while (< k 9) {
                    (set! adx (get_item amb_x k))
                    (set! ady (get_item amb_y k))
                    (set! adz (get_item amb_z k))
                    (set! ap (+ (* wx adx) (+ (* wy ady) (* wz adz))))
                    (set! sdisc (- (* ap ap) (- r2 (* Ra Ra))))
                    (if (>= sdisc 0.0)
                        { (set! st1 (- (Math.sqrt sdisc) ap))
                          (if (> st1 0.0)
                              {
                                (march wx wy wz adx ady adz 0.0 st1 2 2)
                                ;; 方向相位项与其 SUNF·β 系数已由 frame_setup 预算好
                                (define la0 (+ (* m_r0 (get_item akr0 k)) (* m_m0 (get_item akm k))))
                                (define la1 (+ (* m_r1 (get_item akr1 k)) (* m_m1 (get_item akm k))))
                                (define la2 (+ (* m_r2 (get_item akr2 k)) (* m_m2 (get_item akm k))))
                                ;; 相位函数方向约定：入射光子 −ω、出射光子 −d ⇒ μ=dot(ω,d)
                                (set! mu_s (+ (* adx vx) (+ (* ady vy) (* adz vz))))
                                (define ms1 (+ 1.0 (* mu_s mu_s)))
                                (set! p_rs (* 0.05968310365946075 ms1))
                                (set! pmb (- 1.5776 (* 1.52 mu_s)))
                                (if (< pmb 0.0000000001) { (set! pmb 0.0000000001) })
                                (set! p_ms (* 0.1193662073189215
                                             (/ (* 0.4224 ms1)
                                                (* 2.5776 (* pmb (Math.sqrt pmb))))))
                                (define sgm (* (* bM p_ms) dM2))
                                (set! sg0 (+ (* (* bR0 p_rs) dR2) sgm))
                                (set! sg1 (+ (* (* bR1 p_rs) dR2) sgm))
                                (set! sg2 (+ (* (* bR2 p_rs) dR2) sgm))
                                (set! c0 (+ c0 (* (* la0 sg0) tv0)))
                                (set! c1 (+ c1 (* (* la1 sg1) tv1)))
                                (set! c2 (+ c2 (* (* la2 sg2) tv2)))
                              })
                        })
                    (set! k (+ k 1))
                  })
                })
            (set! i (+ i 1))
          })
          ;; ---- 臭氧吸收 ----
          (define oz (* 90.0 (/ (- tmax tmin) Ra)))
          (set! c0 (* c0 (Math.exp (- 0.0 (* 0.020 oz)))))
          (set! c1 (* c1 (Math.exp (- 0.0 (* 0.040 oz)))))
          ;; ---- 夜天光 ----
          (define nl (- 1.0 (/ elev_deg 120.0)))
          (set! c0 (+ c0 (* 0.05 nl)))
          (set! c1 (+ c1 (* 0.06 nl)))
          (set! c2 (+ c2 (* 0.12 nl)))
          ;; ---- HDR 映射 + 钳位（min(1, ·) × 255）----
          ;; B1：hdr_map 内联
          (set! hq (* 0.5477225575051661
                      (- (Math.sqrt (+ (* (+ 1.0 c0) (+ 1.0 c0)) 0.2))
                         (Math.sqrt (+ (* (- 1.0 c0) (- 1.0 c0)) 0.2)))))
          (if (> hq 1.0) { (set! hq 1.0) })
          (if (< hq 0.0) { (set! hq 0.0) })
          (set! out_r (* 255.0 hq))
          (set! hq (* 0.5477225575051661
                      (- (Math.sqrt (+ (* (+ 1.0 c1) (+ 1.0 c1)) 0.2))
                         (Math.sqrt (+ (* (- 1.0 c1) (- 1.0 c1)) 0.2)))))
          (if (> hq 1.0) { (set! hq 1.0) })
          (if (< hq 0.0) { (set! hq 0.0) })
          (set! out_g (* 255.0 hq))
          (set! hq (* 0.5477225575051661
                      (- (Math.sqrt (+ (* (+ 1.0 c2) (+ 1.0 c2)) 0.2))
                         (Math.sqrt (+ (* (- 1.0 c2) (- 1.0 c2)) 0.2)))))
          (if (> hq 1.0) { (set! hq 1.0) })
          (if (< hq 0.0) { (set! hq 0.0) })
          (set! out_b (* 255.0 hq))
        })
  }))

;; ---- 模型 4/5：LUT 大气散射（cloud.c / celestial_ocean.c 的 Scheme 移植）----
;; 模型 4「Bruneton/Hillaire LUT」参照 cloud.c 的 Bruneton/Hillaire 大气：球面大气、臭氧层、
;;   Rayleigh/Mie 密度剖面、地面反照率、透射率 LUT + 多重散射 LUT、ACES 色调映射。
;; 模型 5「Hillaire 天空 LUT」参照 celestial_ocean.c 的 Hillaire 天空视图 LUT：相同的
;;   Rayleigh/臭氧介质（默认清透空气、Mie=0）、多重散射 LUT、AgX 色调映射。
;; 两者共用本节的 LUT/球面求交/介质/相位/色调映射代码；逐模型只切换参数。
;; 为控制 Scheme 侧成本，LUT 分辨率取 32×8（透射率）与 8×8（多重散射），
;; 逐采样点做 20 步积分；圆半径 60、SS3=4 时一帧约 700 个采样点，开销可控。
;; ---- 模型 4/5：LUT 大气散射（cloud.c / celestial_ocean.c 移植）---------
(define lk_theta 0.0)
(define msun_x 0.0) (define msun_y 0.0) (define msun_z 1.0)
(define msun_alt 90.0)

(define LUT_W 32)
(define LUT_H 8)
(define LMS_N 8)
(define LMS_SQ 4)
(define LMS_STEPS 8)
(define LUT_VIEW_STEPS 20)
(define LUT_TRANS_STEPS 24)

(define tr_lut (pad_grid '() (* 3 (* LUT_W LUT_H))))
(define ms_lut (pad_grid '() (* 3 (* LMS_N LMS_N))))

;; 当前模型的介质/色调映射参数（setup4 / setup5 设置）
(define cf_rg 6360.0)
(define cf_rt 6420.0)
(define cf_ray0 0.005802) (define cf_ray1 0.013558) (define cf_ray2 0.033100)
(define cf_mie_s 0.003996) (define cf_mie_e 0.004440)
(define cf_ozo0 0.000650) (define cf_ozo1 0.001881) (define cf_ozo2 0.000085)
(define cf_hr 8.0) (define cf_hm 1.2)
(define cf_haze 1.0)
(define cf_ground 0.3)
(define cf_sun_scale 48.0)
(define cf_phase_g 0.8)
(define cf_ozone_mode 0)
(define cf_tonemap 0)
(define cf_ms_phase 0.07957747154594767)
(define cf_night 0.012)

;; 介质（medium_set 写这些全局；积分器逐样本读取）
(define md_sr 0.0) (define md_sg 0.0) (define md_sb 0.0)
(define md_mie_s 0.0)
(define md_ext_r 0.0) (define md_ext_g 0.0) (define md_ext_b 0.0)

;; 球面求交 / LUT 坐标的临时量
(define rs_t0 0.0) (define rs_t1 0.0)
(define lt_u 0.0) (define lt_v 0.0)
(define lt_r 0.0) (define lt_mu 0.0)
(define ls_r 0.0) (define ls_g 0.0) (define ls_b 0.0)

(define clamp01
  (lambda (x) (if (< x 0.0) 0.0 (if (> x 1.0) 1.0 x))))

(define clamp_range
  (lambda (x a b) (if (< x a) a (if (> x b) b x))))

(define medium_set
  (lambda (h) {
    (define hh (if (< h 0.0) 0.0 h))
    (define dr (Math.exp (- 0.0 (/ hh cf_hr))))
    (define dm (* cf_haze (Math.exp (- 0.0 (/ hh cf_hm)))))
    (define dO 0.0)
    (if (== cf_ozone_mode 0)
        { (if (< hh 25.0)
              { (set! dO (- (/ hh 15.0) (/ 2.0 3.0))) }
              { (set! dO (+ (- 0.0 (/ hh 15.0)) (/ 8.0 3.0))) })
          (set! dO (clamp01 dO)) }
        { (set! dO (- 1.0 (/ (Math.abs (- hh 25.0)) 15.0)))
          (if (< dO 0.0) (set! dO 0.0)) })
    (set! md_sr (* cf_ray0 dr))
    (set! md_sg (* cf_ray1 dr))
    (set! md_sb (* cf_ray2 dr))
    (set! md_mie_s (* cf_mie_s dm))
    (set! md_ext_r (+ md_sr (+ (* cf_mie_e dm) (* cf_ozo0 dO))))
    (set! md_ext_g (+ md_sg (+ (* cf_mie_e dm) (* cf_ozo1 dO))))
    (set! md_ext_b (+ md_sb (+ (* cf_mie_e dm) (* cf_ozo2 dO))))
  }))

(define ray_sphere
  (lambda (ox oy oz dx dy dz rad) {
    (define b (+ (* ox dx) (+ (* oy dy) (* oz dz))))
    (define c (- (+ (* ox ox) (+ (* oy oy) (* oz oz))) (* rad rad)))
    (define d (- (* b b) c))
    (if (< d 0.0)
        { (set! rs_t0 -1.0) (set! rs_t1 -1.0) }
        { (define s (Math.sqrt d))
          (set! rs_t0 (- (- 0.0 b) s))
          (set! rs_t1 (- s b)) })
  }))

(define trans_uv
  (lambda (r mu) {
    (define H (Math.sqrt (- (* cf_rt cf_rt) (* cf_rg cf_rg))))
    (define rho (Math.sqrt (if (> r cf_rg) (- (* r r) (* cf_rg cf_rg)) 0.0)))
    (define disc (+ (* (* r r) (- (* mu mu) 1.0)) (* cf_rt cf_rt)))
    (define d (if (< disc 0.0) 0.0 (- (Math.sqrt disc) (* r mu))))
    (if (< d 0.0) (set! d 0.0))
    (define dmin (- cf_rt r))
    (define dmax (+ rho H))
    (set! lt_u (/ (- d dmin) (- dmax dmin)))
    (set! lt_v (/ rho H))
  }))

(define trans_rmu
  (lambda (u v) {
    (define H (Math.sqrt (- (* cf_rt cf_rt) (* cf_rg cf_rg))))
    (define rho (* H v))
    (define rr (Math.sqrt (+ (* rho rho) (* cf_rg cf_rg))))
    (define dmin (- cf_rt rr))
    (define dmax (+ rho H))
    (define d (+ dmin (* u (- dmax dmin))))
    (define m (if (> d 0.0)
                  (/ (- (* H H) (+ (* rho rho) (* d d))) (* (* 2.0 rr) d))
                  1.0))
    (set! lt_r rr)
    (set! lt_mu (clamp_range m -1.0 1.0))
  }))

(define sun_below
  (lambda (r mu) {
    (define rho (Math.sqrt (if (> r cf_rg) (- (* r r) (* cf_rg cf_rg)) 0.0)))
    (if (< mu (- 0.0 (/ rho r))) 1 0)
  }))

(define from_sub_uv
  (lambda (u res) (* (- u (/ 0.5 res)) (/ res (- res 1.0)))))
(define to_sub_uv
  (lambda (u res) (* (+ u (/ 0.5 res)) (/ res (+ res 1.0)))))

;; 三通道双线性 LUT 采样（RGB 交错列表，u/v 为 0..1）
(define lut_sample3
  (lambda (lst w h u v) {
    (define uu (clamp01 u))
    (define vv (clamp01 v))
    (define x (- (* uu w) 0.5))
    (define y (- (* vv h) 0.5))
    (define x0 (Math.floor x))
    (define y0 (Math.floor y))
    (define fx (- x x0))
    (define fy (- y y0))
    (define ix0 (clamp_range x0 0.0 (- w 2.0)))
    (define iy0 (clamp_range y0 0.0 (- h 2.0)))
    (define ix1 (+ ix0 1.0))
    (define iy1 (+ iy0 1.0))
    (define i00 (* (+ (* iy0 w) ix0) 3.0))
    (define i10 (* (+ (* iy0 w) ix1) 3.0))
    (define i01 (* (+ (* iy1 w) ix0) 3.0))
    (define i11 (* (+ (* iy1 w) ix1) 3.0))
    (define w00 (* (- 1.0 fx) (- 1.0 fy)))
    (define w10 (* fx (- 1.0 fy)))
    (define w01 (* (- 1.0 fx) fy))
    (define w11 (* fx fy))
    (set! ls_r (+ (* w00 (get_item lst i00))
                  (+ (* w10 (get_item lst i10))
                     (+ (* w01 (get_item lst i01))
                        (* w11 (get_item lst i11))))))
    (set! ls_g (+ (* w00 (get_item lst (+ i00 1.0)))
                  (+ (* w10 (get_item lst (+ i10 1.0)))
                     (+ (* w01 (get_item lst (+ i01 1.0)))
                        (* w11 (get_item lst (+ i11 1.0)))))))
    (set! ls_b (+ (* w00 (get_item lst (+ i00 2.0)))
                  (+ (* w10 (get_item lst (+ i10 2.0)))
                     (+ (* w01 (get_item lst (+ i01 2.0)))
                        (* w11 (get_item lst (+ i11 2.0)))))))
  }))

;; 透射率 LUT：行 = 视角高度，列 = 光学路径长度；存 exp(-optical depth)
(define build_trans_lut
  (lambda () {
    (define y 0)
    (while (< y LUT_H) {
      (define x 0)
      (while (< x LUT_W) {
        (trans_rmu (/ (+ x 0.5) LUT_W) (/ (+ y 0.5) LUT_H))
        (define r lt_r)
        (define mu lt_mu)
        (define dx (Math.sqrt (if (< 1.0 (* mu mu)) 0.0 (- 1.0 (* mu mu)))))
        (define dy mu)
        (ray_sphere 0.0 r 0.0 dx dy 0.0 cf_rt)
        (define tmax (if (> rs_t1 0.0) rs_t1 0.0))
        (define dt (/ tmax LUT_TRANS_STEPS))
        (define od_r 0.0) (define od_g 0.0) (define od_b 0.0)
        (define i 0)
        (while (< i LUT_TRANS_STEPS) {
          (define t (* (+ i 0.5) dt))
          (define px (* dx t))
          (define py (+ r (* dy t)))
          (define pz 0.0)
          (define pr (Math.sqrt (+ (* px px) (+ (* py py) (* pz pz)))))
          (medium_set (- pr cf_rg))
          (set! od_r (+ od_r (* md_ext_r dt)))
          (set! od_g (+ od_g (* md_ext_g dt)))
          (set! od_b (+ od_b (* md_ext_b dt)))
          (set! i (+ i 1))
        })
        (define idx (* (+ (* y LUT_W) x) 3))
        (set_item! tr_lut idx (Math.exp (- 0.0 od_r)))
        (set_item! tr_lut (+ idx 1) (Math.exp (- 0.0 od_g)))
        (set_item! tr_lut (+ idx 2) (Math.exp (- 0.0 od_b)))
        (set! x (+ x 1))
      })
      (set! y (+ y 1))
    })
  }))

;; 多重散射 LUT：一个方向一个方向积分，再用 1/(1-F) 做多次散射级数求和
(define build_ms_lut
  (lambda () {
    (define y 0)
    (while (< y LMS_N) {
      (define x 0)
      (while (< x LMS_N) {
        (define uvx (from_sub_uv (/ (+ x 0.5) LMS_N) LMS_N))
        (define uvy (from_sub_uv (/ (+ y 0.5) LMS_N) LMS_N))
        (define cos_sun (- (* uvx 2.0) 1.0))
        (define h (* uvy (- cf_rt cf_rg)))
        (if (< h 0.01) (set! h 0.01))
        (define r (+ cf_rg h))
        (define sunx (Math.sqrt (if (< 1.0 (* cos_sun cos_sun)) 0.0 (- 1.0 (* cos_sun cos_sun)))))
        (define suny cos_sun)
        (define sunz 0.0)
        (define lsum_r 0.0) (define lsum_g 0.0) (define lsum_b 0.0)
        (define fsum_r 0.0) (define fsum_g 0.0) (define fsum_b 0.0)
        (define a 0)
        (while (< a LMS_SQ) {
          (define b 0)
          (while (< b LMS_SQ) {
            (define ct (- 1.0 (* 2.0 (/ (+ b 0.5) LMS_SQ))))
            (define st (Math.sqrt (if (< 1.0 (* ct ct)) 0.0 (- 1.0 (* ct ct)))))
            (define ph (* (* 2.0 PI) (/ (+ a 0.5) LMS_SQ)))
            (define dx (* st (Math.cos ph)))
            (define dy ct)
            (define dz (* st (Math.sin ph)))
            (ray_sphere 0.0 r 0.0 dx dy dz cf_rt)
            (define ttop rs_t1)
            (ray_sphere 0.0 r 0.0 dx dy dz cf_rg)
            (define tgr rs_t0)
            (define hit (if (> tgr 0.0) 1 0))
            (define tmax (if (== hit 1) tgr ttop))
            (define tr0 1.0) (define tg0 1.0) (define tb0 1.0)
            (define lr 0.0) (define lg 0.0) (define lb 0.0)
            (define fr 0.0) (define fg 0.0) (define fb 0.0)
            (if (> tmax 0.0)
                {
                  (define dt (/ tmax LMS_STEPS))
                  (define s 0)
                  (while (< s LMS_STEPS) {
                    (define t (* (+ s 0.5) dt))
                    (define px (* dx t))
                    (define py (+ r (* dy t)))
                    (define pz (* dz t))
                    (define pr (Math.sqrt (+ (* px px) (+ (* py py) (* pz pz)))))
                    (medium_set (- pr cf_rg))
                    (define scat_r (+ md_sr md_mie_s))
                    (define scat_g (+ md_sg md_mie_s))
                    (define scat_b (+ md_sb md_mie_s))
                    (define tsr (Math.exp (- 0.0 (* md_ext_r dt))))
                    (define tsg (Math.exp (- 0.0 (* md_ext_g dt))))
                    (define tsb (Math.exp (- 0.0 (* md_ext_b dt))))
                    (define smu (/ (+ (* px sunx) (+ (* py suny) (* pz sunz))) pr))
                    (trans_uv pr smu)
                    (lut_sample3 tr_lut LUT_W LUT_H lt_u lt_v)
                    (define sr (if (== (sun_below pr smu) 1) 0.0 ls_r))
                    (define sg (if (== (sun_below pr smu) 1) 0.0 ls_g))
                    (define sb (if (== (sun_below pr smu) 1) 0.0 ls_b))
                    (define S0 (* (* scat_r sr) (/ 1.0 (* 4.0 PI))))
                    (define S1 (* (* scat_g sg) (/ 1.0 (* 4.0 PI))))
                    (define S2 (* (* scat_b sb) (/ 1.0 (* 4.0 PI))))
                    (define er (if (< md_ext_r 0.000000001) 0.000000001 md_ext_r))
                    (define eg (if (< md_ext_g 0.000000001) 0.000000001 md_ext_g))
                    (define eb (if (< md_ext_b 0.000000001) 0.000000001 md_ext_b))
                    (set! lr (+ lr (* tr0 (/ (- S0 (* S0 tsr)) er))))
                    (set! lg (+ lg (* tg0 (/ (- S1 (* S1 tsg)) eg))))
                    (set! lb (+ lb (* tb0 (/ (- S2 (* S2 tsb)) eb))))
                    (set! fr (+ fr (* tr0 (/ (- scat_r (* scat_r tsr)) er))))
                    (set! fg (+ fg (* tg0 (/ (- scat_g (* scat_g tsg)) eg))))
                    (set! fb (+ fb (* tb0 (/ (- scat_b (* scat_b tsb)) eb))))
                    (set! tr0 (* tr0 tsr))
                    (set! tg0 (* tg0 tsg))
                    (set! tb0 (* tb0 tsb))
                    (set! s (+ s 1))
                  })
                })
            (if (== hit 1)
                {
                  (define gx (* dx tmax))
                  (define gy (+ r (* dy tmax)))
                  (define gz (* dz tmax))
                  (define gr (Math.sqrt (+ (* gx gx) (+ (* gy gy) (* gz gz)))))
                  (define gsmu (/ (+ (* gx sunx) (+ (* gy suny) (* gz sunz))) gr))
                  (trans_uv cf_rg gsmu)
                  (lut_sample3 tr_lut LUT_W LUT_H lt_u lt_v)
                  (define gw (* (if (> gsmu 0.0) gsmu 0.0) (/ 0.06 PI)))
                  (set! lr (+ lr (* (* tr0 ls_r) gw)))
                  (set! lg (+ lg (* (* tg0 ls_g) gw)))
                  (set! lb (+ lb (* (* tb0 ls_b) gw)))
                })
            (set! lsum_r (+ lsum_r lr)) (set! lsum_g (+ lsum_g lg)) (set! lsum_b (+ lsum_b lb))
            (set! fsum_r (+ fsum_r fr)) (set! fsum_g (+ fsum_g fg)) (set! fsum_b (+ fsum_b fb))
            (set! b (+ b 1))
          })
          (set! a (+ a 1))
        })
        (define inv (/ 1.0 (* LMS_SQ LMS_SQ)))
        (define l2r (* lsum_r inv)) (define l2g (* lsum_g inv)) (define l2b (* lsum_b inv))
        (define fmsr (* fsum_r inv)) (define fmsg (* fsum_g inv)) (define fmsb (* fsum_b inv))
        (define d0 (- 1.0 (* fmsr cf_ms_phase)))
        (define d1 (- 1.0 (* fmsg cf_ms_phase)))
        (define d2 (- 1.0 (* fmsb cf_ms_phase)))
        (if (< d0 0.0001) (set! d0 0.0001))
        (if (< d1 0.0001) (set! d1 0.0001))
        (if (< d2 0.0001) (set! d2 0.0001))
        (define idx (* (+ (* y LMS_N) x) 3))
        (set_item! ms_lut idx (/ l2r d0))
        (set_item! ms_lut (+ idx 1) (/ l2g d1))
        (set_item! ms_lut (+ idx 2) (/ l2b d2))
        (set! x (+ x 1))
      })
      (set! y (+ y 1))
    })
  }))

;; 模型 4：cloud.c 的 Bruneton 大气参数（Mie 强、地面反照率、ACES）
(define setup4
  (lambda (ktheta sx sy sz salt) {
    (set! lk_theta ktheta)
    (set! msun_x sx) (set! msun_y sy) (set! msun_z sz) (set! msun_alt salt)
    (set! cf_rg 6360.0) (set! cf_rt 6420.0)
    (set! cf_ray0 0.005802) (set! cf_ray1 0.013558) (set! cf_ray2 0.033100)
    (set! cf_mie_s 0.003996) (set! cf_mie_e 0.004440)
    (set! cf_ozo0 0.000650) (set! cf_ozo1 0.001881) (set! cf_ozo2 0.000085)
    (set! cf_hr 8.0) (set! cf_hm 1.2) (set! cf_haze 1.0)
    (set! cf_ground 0.3) (set! cf_sun_scale 48.0) (set! cf_phase_g 0.8)
    (set! cf_ozone_mode 0) (set! cf_tonemap 0)
    (set! cf_ms_phase 0.07957747154594767) (set! cf_night 0.012)
    (build_trans_lut)
    (build_ms_lut)
  }))

;; 模型 5：celestial_ocean.c 的 Hillaire 天空参数（清透空气、AgX）
(define setup5
  (lambda (ktheta sx sy sz salt) {
    (set! lk_theta ktheta)
    (set! msun_x sx) (set! msun_y sy) (set! msun_z sz) (set! msun_alt salt)
    (set! cf_rg 6360.0) (set! cf_rt 6460.0)
    (set! cf_ray0 0.005802) (set! cf_ray1 0.013558) (set! cf_ray2 0.033100)
    (set! cf_mie_s 0.003996) (set! cf_mie_e 0.004440)
    (set! cf_ozo0 0.000650) (set! cf_ozo1 0.001881) (set! cf_ozo2 0.000085)
    (set! cf_hr 8.0) (set! cf_hm 1.2) (set! cf_haze 0.0)
    (set! cf_ground 0.0) (set! cf_sun_scale 14.0) (set! cf_phase_g 0.84)
    (set! cf_ozone_mode 1) (set! cf_tonemap 1)
    (set! cf_ms_phase 1.0) (set! cf_night 0.007)
    (build_trans_lut)
    (build_ms_lut)
  }))

(define aces_map
  (lambda (x) {
    (define v (/ (* x (+ (* 2.51 x) 0.03))
                  (+ (* x (+ (* 2.43 x) 0.59)) 0.14)))
    (clamp01 v)
  }))

(define agx_contrast
  (lambda (x) {
    (define x2 (* x x))
    (define x4 (* x2 x2))
    (+ (* (* 15.5 x4) x2)
       (+ (* (* -40.14 x4) x)
          (+ (* 31.96 x4)
             (+ (* (* -6.868 x2) x)
                (+ (* 0.4298 x2)
                   (+ (* 0.1191 x) -0.00232))))))
  }))

(define pow106
  (lambda (x) (if (<= x 0.0) 0.0 (Math.pow x 1.06))))

(define smoothstep
  (lambda (a b x) {
    (define t (clamp01 (/ (- x a) (- b a))))
    (* t (* t (- 3.0 (* 2.0 t))))
  }))

;; AgX（celestial_ocean.c 的 wo_agx_tonemap，输出写入 out_r/g/b，0..1）
(define agx_tonemap
  (lambda (r g b) {
    (define c0 (* r (* 1.35 0.81)))
    (define c1 (* g 1.35))
    (define c2 (* b (* 1.35 1.19)))
    (define lum (+ (* 0.2126 c0) (+ (* 0.7152 c1) (* 0.0722 c2))))
    (define ds (* (smoothstep 0.7 6.0 lum) 0.55))
    (set! c0 (+ c0 (* ds (- lum c0))))
    (set! c1 (+ c1 (* ds (- lum c1))))
    (set! c2 (+ c2 (* ds (- lum c2))))
    (define min_ev -12.47393)
    (define max_ev 4.026069)
    (define y0 (+ (* 0.842479062253094 (if (< c0 1e-10) 1e-10 c0))
                  (+ (* 0.0784335999999992 (if (< c1 1e-10) 1e-10 c1))
                     (* 0.0792237451477643 (if (< c2 1e-10) 1e-10 c2)))))
    (define y1 (+ (* 0.0423282422610123 (if (< c0 1e-10) 1e-10 c0))
                  (+ (* 0.878468636469772 (if (< c1 1e-10) 1e-10 c1))
                     (* 0.0791661274605434 (if (< c2 1e-10) 1e-10 c2)))))
    (define y2 (+ (* 0.0423756549057051 (if (< c0 1e-10) 1e-10 c0))
                  (+ (* 0.0784336 (if (< c1 1e-10) 1e-10 c1))
                     (* 0.879142973793104 (if (< c2 1e-10) 1e-10 c2)))))
    (set! y0 (clamp_range (Math.log2 y0) min_ev max_ev))
    (set! y1 (clamp_range (Math.log2 y1) min_ev max_ev))
    (set! y2 (clamp_range (Math.log2 y2) min_ev max_ev))
    (set! y0 (/ (- y0 min_ev) (- max_ev min_ev)))
    (set! y1 (/ (- y1 min_ev) (- max_ev min_ev)))
    (set! y2 (/ (- y2 min_ev) (- max_ev min_ev)))
    (set! y0 (agx_contrast y0))
    (set! y1 (agx_contrast y1))
    (set! y2 (agx_contrast y2))
    (define l (+ (* 0.2126 y0) (+ (* 0.7152 y1) (* 0.0722 y2))))
    (define o0 (+ l (* 1.05 (- (pow106 y0) l))))
    (define o1 (+ l (* 1.05 (- (pow106 y1) l))))
    (define o2 (+ l (* 1.05 (- (pow106 y2) l))))
    (set! out_r (clamp01 (+ (* 1.19687900512017 o0) (+ (* -0.0980208811401368 o1) (* -0.0990297440797205 o2)))))
    (set! out_g (clamp01 (+ (* -0.0528968517574562 o0) (+ (* 1.15190312990417 o1) (* -0.0989611768448433 o2)))))
    (set! out_b (clamp01 (+ (* -0.0529716355144438 o0) (+ (* -0.0980434501171241 o1) (* 1.15107367264116 o2)))))
  }))

;; 单视线方向：LUT 透射率 + LUT 多重散射 + 逐点单次散射积分
(define scatter_lut
  (lambda (vx vy vz) {
    ;; 页面地平系（x 东 / y 北 / z 上）→ 大气系（x 东 / y 上 / z 北）
    (define dx vx) (define dy vz) (define dz vy)
    (define sx msun_x) (define sy msun_z) (define sz msun_y)
    (define oy (+ cf_rg 0.005))     ; 观察者 5m
    (ray_sphere 0.0 oy 0.0 dx dy dz cf_rt)
    (define ttop rs_t1)
    (ray_sphere 0.0 oy 0.0 dx dy dz cf_rg)
    (define tgr rs_t0)
    (define hit (if (> tgr 0.0) 1 0))
    (define tmax (if (== hit 1) tgr ttop))
    (if (<= tmax 0.0)
        { (set! out_r 0.0) (set! out_g 0.0) (set! out_b 0.0) }
        {
          (define cos_t (+ (* dx sx) (+ (* dy sy) (* dz sz))))
          (define pR (* 0.05968310365946075 (+ 1.0 (* cos_t cos_t))))
          (define g2 (* cf_phase_g cf_phase_g))
          (define denom (+ 1.0 (+ g2 (- 0.0 (* 2.0 (* cf_phase_g cos_t))))))
          (if (< denom 0.0001) (set! denom 0.0001))
          (define pM (* (/ (- 1.0 g2) (* 4.0 PI))
                        (/ 1.0 (* denom (Math.sqrt denom)))))
          (define L0 0.0) (define L1 0.0) (define L2 0.0)
          (define T0 1.0) (define T1 1.0) (define T2 1.0)
          (define tprev 0.0)
          (define i 0)
          (while (< i LUT_VIEW_STEPS) {
            (define fa (/ (+ i 1.0) LUT_VIEW_STEPS))
            (define tn (* tmax (* fa fa)))
            (define dt (- tn tprev))
            (define t (+ tprev (* dt 0.3)))
            (set! tprev tn)
            (define px (* dx t))
            (define py (+ oy (* dy t)))
            (define pz (* dz t))
            (define pr (Math.sqrt (+ (* px px) (+ (* py py) (* pz pz)))))
            (medium_set (- pr cf_rg))
            (define smu (/ (+ (* px sx) (+ (* py sy) (* pz sz))) pr))
            (trans_uv pr smu)
            (lut_sample3 tr_lut LUT_W LUT_H lt_u lt_v)
            (define sb (sun_below pr smu))
            (define sr (if (== sb 1) 0.0 ls_r))
            (define sg (if (== sb 1) 0.0 ls_g))
            (define sblue (if (== sb 1) 0.0 ls_b))
            (define hh (/ (clamp01 (/ (- pr cf_rg) (- cf_rt cf_rg))) 1.0))
            (define msu (to_sub_uv (clamp01 (+ (* smu 0.5) 0.5)) LMS_N))
            (define msv (to_sub_uv hh LMS_N))
            (lut_sample3 ms_lut LMS_N LMS_N msu msv)
            (define S0 (+ (* sr (+ (* md_sr pR) (* md_mie_s pM)))
                          (* ls_r (+ md_sr md_mie_s))))
            (define S1 (+ (* sg (+ (* md_sg pR) (* md_mie_s pM)))
                          (* ls_g (+ md_sg md_mie_s))))
            (define S2 (+ (* sblue (+ (* md_sb pR) (* md_mie_s pM)))
                          (* ls_b (+ md_sb md_mie_s))))
            (define tsr (Math.exp (- 0.0 (* md_ext_r dt))))
            (define tsg (Math.exp (- 0.0 (* md_ext_g dt))))
            (define tsb (Math.exp (- 0.0 (* md_ext_b dt))))
            (define er (if (< md_ext_r 0.000000001) 0.000000001 md_ext_r))
            (define eg (if (< md_ext_g 0.000000001) 0.000000001 md_ext_g))
            (define eb (if (< md_ext_b 0.000000001) 0.000000001 md_ext_b))
            (set! L0 (+ L0 (* T0 (/ (- S0 (* S0 tsr)) er))))
            (set! L1 (+ L1 (* T1 (/ (- S1 (* S1 tsg)) eg))))
            (set! L2 (+ L2 (* T2 (/ (- S2 (* S2 tsb)) eb))))
            (set! T0 (* T0 tsr)) (set! T1 (* T1 tsg)) (set! T2 (* T2 tsb))
            (set! i (+ i 1))
          })
          ;; 地面反照率回弹（模型 4；模型 5 的 cf_ground=0）
          (if (and (== hit 1) (> cf_ground 0.0))
              {
                (define gx (* dx tmax))
                (define gy (+ oy (* dy tmax)))
                (define gz (* dz tmax))
                (define gr (Math.sqrt (+ (* gx gx) (+ (* gy gy) (* gz gz)))))
                (define ux (/ gx gr)) (define uy (/ gy gr)) (define uz (/ gz gr))
                (define gsmu (+ (* ux sx) (+ (* uy sy) (* uz sz))))
                (trans_uv cf_rg gsmu)
                (lut_sample3 tr_lut LUT_W LUT_H lt_u lt_v)
                (define nd (if (> gsmu 0.0) gsmu 0.0))
                (define term (* nd (/ cf_ground PI)))
                (set! L0 (+ L0 (* T0 (* ls_r term))))
                (set! L1 (+ L1 (* T1 (* ls_g term))))
                (set! L2 (+ L2 (* T2 (* ls_b term))))
              })
          (set! L0 (* L0 cf_sun_scale))
          (set! L1 (* L1 cf_sun_scale))
          (set! L2 (* L2 cf_sun_scale))
          ;; 夜天光：按太阳高度淡入（方向无关的等效微光），在太阳定标之后叠加
          (define nk (if (< msun_alt -1.5)
                          (if (< msun_alt -12.0) 1.0
                              (/ (- -1.5 msun_alt) 10.5))
                          0.0))
          (if (> nk 0.0)
              { (set! L0 (+ L0 (* cf_night nk)))
                (set! L1 (+ L1 (* cf_night nk)))
                (set! L2 (+ L2 (* cf_night nk))) })
          (if (== cf_tonemap 0)
              {
                (define r (aces_map L0)) (define g (aces_map L1)) (define b (aces_map L2))
                (define lum (+ (* 0.2126 r) (+ (* 0.7152 g) (* 0.0722 b))))
                (define r2 (clamp01 (+ lum (* 1.25 (- r lum)))))
                (define gg2 (clamp01 (+ lum (* 1.25 (- g lum)))))
                (define b2 (clamp01 (+ lum (* 1.25 (- b lum)))))
                (set! out_r (* 255.0 (Math.pow r2 (/ 1.0 2.2))))
                (set! out_g (* 255.0 (Math.pow gg2 (/ 1.0 2.2))))
                (set! out_b (* 255.0 (Math.pow b2 (/ 1.0 2.2))))
              }
              { (agx_tonemap L0 L1 L2)
                (set! out_r (* 255.0 out_r))
                (set! out_g (* 255.0 out_g))
                (set! out_b (* 255.0 out_b)) })
        })
  }))

;; ---- 公共 API --------------------------------------------------------------
(define setup
  (lambda (model radius sx sy sz salt) {
    (set! a_model model)
    (set! a_radius radius)
    (set! K_THETA (/ PI (* 2.0 radius)))
    (set! K_DEG (/ 90.0 radius))
    (set! sun_x sx) (set! sun_y sy) (set! sun_z sz) (set! sun_alt_deg salt)
    (if (== model 0)
        { (model1_setup) }
        { (if (== model 1)
              { (model2_setup) }
              { (if (== model 2)
                    { (frame_setup) }
                    { (if (== model 3)
                          { (setup4 K_THETA sx sy sz salt) }
                          { (setup5 K_THETA sx sy sz salt) }) }) }) })
  }))

(define shade
  (lambda (dx dy) {
    (define r (Math.sqrt (+ (* dx dx) (* dy dy))))
    (define sin_t 0.0)
    (define vz 1.0)
    (define vx 0.0)
    (define vy 0.0)
    (if (> r 0.001)
        { (set! sin_t (Math.sin (* r K_THETA)))
          (set! vz (Math.cos (* r K_THETA)))
          (define inv_r (/ 1.0 r))
          (set! vx (* (- 0.0 sin_t) (* dx inv_r)))
          (set! vy (* (- 0.0 sin_t) (* dy inv_r))) })
    (if (== a_model 0)
        { (color1 r vx vy vz) }
        { (if (== a_model 1)
              { (color2 sin_t vx vy vz) }
              { (if (== a_model 2)
                    { (scatter_v vx vy vz (- 90.0 (* r K_DEG))) }
                    { (scatter_lut vx vy vz) }) }) })
  }))

(define get_r (lambda () out_r))
(define get_g (lambda () out_g))
(define get_b (lambda () out_b))
