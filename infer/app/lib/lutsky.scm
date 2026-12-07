;; ============================================================================
;; LUT 大气散射库（LUT / Plan C）—— 灵机（Animac）模块
;;
;; 移植自 infer/cloud.c（模型 4：Bruneton/Hillaire 大气，ACES）与
;; infer/celestial_ocean.c（模型 5：Hillaire 天空，AgX）的散射核心：
;;   · 球面大气：Rayleigh/Mie 密度剖面 + 臭氧吸收；
;;   · 透射率 LUT（32×8）+ 多重散射 LUT（8×8）；
;;   · 逐视线 20 步积分（太阳透射率/多重散射查表）+ 地面反照率回弹；
;;   · 模型 4 用 ACES + 饱和度提升，模型 5 用 AgX。
;; 为控制 Scheme 侧成本，LUT 分辨率低于 C 实现；云/海洋表面不在本模块内。
;;
;; 宿主（app/sky.scm）在模型切换/太阳移动时调用 setup4/setup5，
;; 之后逐采样点调用 shade(dx,dy)，再取 get_r/get_g/get_b。
;; ============================================================================

(native Math)

(define PI 3.141592653589793)
(define lk_theta 0.0)
(define msun_x 0.0) (define msun_y 0.0) (define msun_z 1.0)
(define msun_alt 90.0)
(define out_r 0.0) (define out_g 0.0) (define out_b 0.0)

(define pad_grid
  (lambda (acc n) {
    (define i 0)
    (while (< i n) { (push acc 0.0) (set! i (+ i 1)) })
    acc
  }))

(define LUT_W 32)
(define LUT_H 8)
(define LMS_N 8)
(define LMS_SQ 4)
(define LMS_STEPS 8)
(define LUT_VIEW_STEPS 20)
(define LUT_TRANS_STEPS 24)

(define tr_lut (pad_grid '() (* 3 (* LUT_W LUT_H))))
(define ms_lut (pad_grid '() (* 3 (* LMS_N LMS_N))))

;; 当前模型的介质/色调映射参数（model4_setup / model5_setup 设置）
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

;; 模型 4/5 的采样点：视线方向 → scatter_lut
(define shade
  (lambda (dx dy) {
    (define r (Math.sqrt (+ (* dx dx) (* dy dy))))
    (define sin_t 0.0)
    (define vz 1.0)
    (define vx 0.0)
    (define vy 0.0)
    (if (> r 0.001)
        { (set! sin_t (Math.sin (* r lk_theta)))
          (set! vz (Math.cos (* r lk_theta)))
          (define inv_r (/ 1.0 r))
          (set! vx (* (- 0.0 sin_t) (* dx inv_r)))
          (set! vy (* (- 0.0 sin_t) (* dy inv_r))) })
    (scatter_lut vx vy vz)
  }))

(define get_r (lambda () out_r))
(define get_g (lambda () out_g))
(define get_b (lambda () out_b))
