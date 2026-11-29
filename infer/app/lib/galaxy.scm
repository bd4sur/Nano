;; ============================================================================
;; galaxy.scm —— 「百鸟园」的星图乐队（band）：参考实现 src/galaxy.cpp 的忠实移植
;;
;; 画面是什么（引自参考实现的注释，逐条保留其意图）：
;;   相机坐在语料库内部，**跟着正在鸣唱的那只鸟走**。每只鸟开始一首歌，就从它在
;;   语料库里的位置长出一条"臂"：弯（音高 → 沿半径方向外推/内收）、拧（麻花，给透视
;;   一点可抓的东西），越唱越长，停下后挂着淡出。什么歌都没在唱时整块是黑的——
;;   那是"什么都没发生"的正确画面。
;;
;;   为什么不做"整库铺点 / 淡色底纹 / 名册点阵"：参考实现试过三种，都被否掉
;;   （一万多个点在这块屏幕上只是一层噪声底纹，真正在唱的那四五个像素会被淹掉）。
;;   本文件照抄这个结论：**不唱的鸟不画**。
;;
;;   网格（strike）也一样：每首新歌在它开始的地方"敲"出一个沿三条世界坐标轴的
;;   虚线十字，随音符亮起、随歌声散掉；它的**长度用像素**、不用世界单位，
;;   所以相机推进退出时它在屏幕上一样长（GridBurst 的 reachOfView）。
;;
;; 与参考实现的差异（只有"语料库坐标"这一项，因为鸟种集合不同）：
;;   galaxy.cpp 的每鸟坐标来自 GALAXY[]（由工具从 2423 种鸟的相似度降维而来）。
;;   本 App 只有 100 种鸟，故用**黄金角螺旋**在半径为 1.05 的球内确定性地铺点
;;   （见 SYN.anchor 使用处 / GX.anchor）：同一鸟号每次启动都在同一处，
;;   臂从各自的锚点长出、相机跟着走——与参考实现的"每鸟一个语料库位置"同构。
;;
;; 逐函数对应关系：
;;   project()        → GX.project      armFrame()  → GX.arm
;;   hash01()         → GX.hash01       pitchNorm() → GX.pitch_norm
;;   dimColour()      → 由 (r g b) 直接乘系数（我们用 RGB888，不需要 565 往返）
;;   uiVoiceColor()   → GX.voice_color  （hue = 0.06 + 0.21·(tag&3)，卫星按 sqrt(env) 调亮度）
;;   trailHead/Direction → GX.trail_head / GX.trail_dir
;;   galaxyFrame()    → GX.frame        galaxyReset() → GX.reset
;;
;; 解释器约束（manual.md）：算术/比较恒二参数；没有一元取负 → (- 0 x)；
;;   没有 let/list/map；define 只写在模块顶层或 lambda 体顶部；0 是真值；
;;   空表用 (cdr '(0)) 现造；cons 是"往列表头加元素"。
;; ============================================================================

(native Gfx)
(native Math)

;; ---- 相机（逐个取自 galaxy.cpp）----
(define CAM_DIST_NEAR 1.5)
(define CAM_DIST_FAR 6.0)
(define CAM_DIST_IDLE 2.2)
(define FIT_FRAC 0.80)
(define FRAME_HOLD_MS 1200)
(define CAM_F 2.0)
(define DOLLY_EASE 0.035)
(define ZOOM 145.0)
(define STRETCH_X 1.3)
(define CAM_EASE 0.06)
(define FOCUS_HOLD_MS 1500)
(define TURN_X_S 197.0)
(define TURN_Y_S 131.0)
(define YAW_EASE 0.020)
(define GESTURE_SPAN 10)

;; ---- 手势（一条臂的形状）----
(define GROW 0.10)
(define WIGGLE 0.55)
(define TWIST_AMP 0.15)
(define TWIST_RATE 0.16)

;; ---- 网格 strike ----
(define STRIKES 6)
(define STRIKE_REACH 1.0)
(define STRIKE_DASH 2)
(define STRIKE_GAP 7)
(define STRIKE_AMP 0.30)
(define STRIKE_ATTACK 4)
(define STRIKE_LIFE 45)

;; ---- 笔触 ----
(define DOT_R_QUIET 0.55)
(define DOT_R_LOUD 3.0)
(define BEAD_R 3.4)
(define HALO_RINGS 3)
(define HALO_STEP 0.85)
(define HALO_AMP 0.22)
(define TRAIL_TAGS 32)
(define TRAIL_LEN 72)
(define SONG_GAP_MS 500)

;; ============================================================================
;; 小工具
;; ============================================================================

(define min2f (lambda (a b) (if (< a b) a b)))
(define max2f (lambda (a b) (if (> a b) a b)))
(define clampf (lambda (v lo hi) (max2f lo (min2f hi v))))
(define absf (lambda (x) (if (< x 0.0) (- 0 x) x)))

;; 确定性 [0,1)：同参考实现的 hash01（整数换成浮点混合，避开本解释器 27 位整数）
(define hash01
  (lambda (n salt)
    (define h (mod (+ (* (+ n 1.0) 0.7548776662) (* salt 0.5698402910)) 1.0))
    (set! h (mod (* (* h h) 97.0) 1.0))
    (set! h (mod (+ (* h 71.0) (* salt 0.37)) 1.0))
    h))

;; 对数音高轴：250Hz..10kHz → 0..1（参考实现同 pitchNorm）
(define pitch_norm
  (lambda (f0)
    (if (<= f0 250.0) 0.0
        (clampf (/ (Math.log (/ f0 250.0)) 3.6888795) 0.0 1.0))))

;; hsv → rgb（h/s/v 都是 0..1）
(define hsv_rgb
  (lambda (h s v)
    (define i 0) (define f 0.0) (define p 0.0) (define q 0.0) (define t 0.0)
    (set! h (mod (* (+ h 1.0) 1.0) 1.0))
    (set! i (Math.floor (* h 6.0)))
    (if (>= i 6) (set! i 5) #f)
    (set! f (- (* h 6.0) i))
    (set! p (* v (- 1.0 s)))
    (set! q (* v (- 1.0 (* s f))))
    (set! t (* v (- 1.0 (* s (- 1.0 f)))))
    (if (== i 0) (cons (* v 255.0) (cons (* t 255.0) (cons (* p 255.0) (cdr '(0)))))
        (if (== i 1) (cons (* q 255.0) (cons (* v 255.0) (cons (* p 255.0) (cdr '(0)))))
            (if (== i 2) (cons (* p 255.0) (cons (* v 255.0) (cons (* t 255.0) (cdr '(0)))))
                (if (== i 3) (cons (* p 255.0) (cons (* q 255.0) (cons (* v 255.0) (cdr '(0)))))
                    (if (== i 4) (cons (* t 255.0) (cons (* p 255.0) (cons (* v 255.0) (cdr '(0)))))
                        (cons (* v 255.0) (cons (* p 255.0) (cons (* q 255.0) (cdr '(0))))))))))))

;; uiVoiceColor：个体决定色相，包络决定亮度（参考实现同；单鸟种模式 hue=0.06+0.21·(tag&3)）
(define voice_color
  (lambda (tag env)
    (define hue (+ 0.06 (* 0.21 (mod tag 4))))
    (define e (clampf env 0.0 1.0))
    (define val (* 0.25 (+ 0.75 (Math.sqrt e))))
    (hsv_rgb hue 0.85 val)))

;; 颜色 × 系数（参考实现的 dimColour；我们用 RGB888 直接乘）
(define dim
  (lambda (col amp)
    (define a (clampf amp 0.0 1.0))
    (cons (* (get_item col 0) a)
          (cons (* (get_item col 1) a)
                (cons (* (get_item col 2) a) (cdr '(0)))))))

;; 语料库锚点：黄金角螺旋（本仓自己的"语料库"，因为鸟种集合与参考实现不同）
(define anchor
  (lambda (sp n)
    (define t (/ (+ sp 0.5) (max2f 1.0 n)))
    (define r (* 1.05 (Math.pow t 0.3333)))
    (define ang (* sp 2.39996323))
    (define z (- (* 2.0 t) 1.0))
    (define rr (Math.sqrt (max2f 0.0 (- 1.0 (* z z)))))
    (define jx (* 0.12 (- (hash01 sp 1.0) 0.5)))
    (define jy (* 0.12 (- (hash01 sp 2.0) 0.5)))
    (cons (+ (* r (* (Math.cos ang) rr)) jx)
          (cons (+ (* r (* (Math.sin ang) rr)) jy)
                (cons (* r z) (cdr '(0)))))))

;; ============================================================================
;; 状态
;; ============================================================================

;; 每条臂（每个个体 tag 一条）：(x 表 y 表 z 表 born 表 env 表 brk 表 n head songAge lastMs)
;;   表都是 TRAIL_LEN 长的环缓冲
(define s_trail (cdr '(0)))
(define s_strike (cdr '(0)))
(define s_sang (cdr '(0)))
(define s_frame 0)
(define s_added 0)     ; 累计生长过的点数（诊断用）
(define s_camX 0.0) (define s_camY 0.0) (define s_camZ 0.0)
(define s_camDist CAM_DIST_IDLE)
(define s_yaw 0.0) (define s_pitch 0.0)
(define s_cax 1.0) (define s_sax 0.0) (define s_cay 1.0) (define s_say 0.0)
(define s_band_x 0) (define s_band_y 0) (define s_band_w 320) (define s_band_h 172)
(define s_pixel_scale 1.0)

(define reset
  (lambda ()
    (define i 0)
    (define z 0)
    (define row (cdr '(0)))
    (set! s_trail (cdr '(0)))
    (set! s_sang (cdr '(0)))
    (while (< i TRAIL_TAGS)
      {
        ;; (x y z born env brk) 各一张表 + 3 个标量
        (set! row (cdr '(0)))
        (set! z 0)
        (while (< z TRAIL_LEN) { (push row 0.0) (set! z (+ z 1)) })   ; x
        (push s_trail (cons row (cdr '(0))))
        (set! row (cdr '(0)))
        (set! z 0)
        (while (< z TRAIL_LEN) { (push row 0.0) (set! z (+ z 1)) })   ; y
        (push (get_item s_trail i) row)
        (set! row (cdr '(0)))
        (set! z 0)
        (while (< z TRAIL_LEN) { (push row 0.0) (set! z (+ z 1)) })   ; z
        (push (get_item s_trail i) row)
        (set! row (cdr '(0)))
        (set! z 0)
        (while (< z TRAIL_LEN) { (push row 0) (set! z (+ z 1)) })     ; born
        (push (get_item s_trail i) row)
        (set! row (cdr '(0)))
        (set! z 0)
        (while (< z TRAIL_LEN) { (push row 0) (set! z (+ z 1)) })     ; env
        (push (get_item s_trail i) row)
        (set! row (cdr '(0)))
        (set! z 0)
        (while (< z TRAIL_LEN) { (push row 0) (set! z (+ z 1)) })     ; brk
        (push (get_item s_trail i) row)
        (push (get_item s_trail i) 0)      ; 6 n
        (push (get_item s_trail i) 0)      ; 7 head
        (push (get_item s_trail i) 0)      ; 8 songAge
        (push (get_item s_trail i) 0)      ; 9 lastMs
        (push s_sang 0)
        (set! i (+ i 1)) })
    (set! s_strike (cdr '(0)))
    (set! i 0)
    (while (< i STRIKES)
      { (push s_strike (cons 0 (cons 0 (cons 0 (cons 0 (cdr '(0)))))))   ; (tag born rgb live)
        (set! i (+ i 1)) })
    (set! s_frame 0)
    (set! s_added 0)
    (set! s_yaw 0.0) (set! s_pitch 0.0)
    (set! s_camX 0.0) (set! s_camY 0.0) (set! s_camZ 0.0)
    (set! s_camDist CAM_DIST_IDLE)
    #t))

;; 绑定绘制区域（参考实现 galaxyInit 的 s_x/s_y/s_w/s_h + pixelScale）
(define bind
  (lambda (x y w h)
    (set! s_band_x x) (set! s_band_y y)
    (set! s_band_w w) (set! s_band_h h)
    (set! s_pixel_scale (min2f (/ (* 1.0 w) 310.0) (/ (* 1.0 h) 147.0)))
    #t))

;; 语料库锚点与它的三个轴（对应 armFrame）：(锚点 生长方向 半径方向 拧方向)
(define arm
  (lambda (sp total)
    (define a (anchor sp total))
    (define ax (get_item a 0)) (define ay (get_item a 1)) (define az (get_item a 2))
    (define len 0.0)
    (define ox 0.0) (define oy 0.0) (define oz 0.0)
    (define gx 0.0) (define gy 0.0) (define gz 0.0)
    (define tx 0.0) (define ty 0.0) (define tz 0.0)
    (define th 0.0) (define ct 0.0) (define st 0.0)
    (define g0 0.0) (define g1 0.0) (define g2 0.0)
    (set! len (Math.sqrt (+ (* ax ax) (+ (* ay ay) (* az az)))))
    (if (< len 1.0e-4)
        { (set! ox 0.0) (set! oy 1.0) (set! oz 0.0) }
        { (set! ox (/ ax len)) (set! oy (/ ay len)) (set! oz (/ az len)) })
    ;; grow 是切向：臂绕着语料库转，不是射出去
    (set! gx oz) (set! gy 0.0) (set! gz (- 0 ox))
    (set! len (Math.sqrt (+ (* gx gx) (* gz gz))))
    (if (< len 1.0e-4)
        { (set! gx 1.0) (set! gy 0.0) (set! gz 0.0) }
        { (set! gx (/ gx len)) (set! gz (/ gz len)) })
    ;; twist = out × grow
    (set! tx (- (* oy gz) (* oz gy)))
    (set! ty (- (* oz gx) (* ox gz)))
    (set! tz (- (* ox gy) (* oy gx)))
    ;; 每鸟种一个角度：两只鸟不要用同一种扫法
    (set! th (* (hash01 sp 11.0) 6.283185))
    (set! ct (Math.cos th)) (set! st (Math.sin th))
    (set! g0 (+ (* gx ct) (* tx st)))
    (set! g1 (+ (* gy ct) (* ty st)))
    (set! g2 (+ (* gz ct) (* tz st)))
    (set! tx (+ (* (- 0 gx) st) (* tx ct)))
    (set! ty (+ (* (- 0 gy) st) (* ty ct)))
    (set! tz (+ (* (- 0 gz) st) (* tz ct)))
    ;; 参考实现：twist = -grow·st + twist·ct（重新赋回 grow/twist）
    (set! gx g0) (set! gy g1) (set! gz g2)
    (cons a (cons (cons gx (cons gy (cons gz (cdr '(0)))))
             (cons (cons ox (cons oy (cons oz (cdr '(0)))))
              (cons (cons tx (cons ty (cons tz (cdr '(0))))) (cdr '(0))))))))

;; 透视投影（对应 project）：返回 (屏幕x 屏幕y 透视系数)
(define project
  (lambda (x y z)
    (define dx (- x s_camX))
    (define dy (- y s_camY))
    (define dz (- z s_camZ))
    (define x1 (+ (* dx s_cay) (* dz s_say)))
    (define z1 (+ (* (- 0 dx) s_say) (* dz s_cay)))
    (define y2 (- (* dy s_cax) (* z1 s_sax)))
    (define z2 (+ (* dy s_sax) (* z1 s_cax)))
    (define denom (+ s_camDist z2))
    (define k 0.0)
    (if (< denom 0.25) (set! denom 0.25) #f)
    (set! k (/ CAM_F denom))
    (cons (+ (* s_band_w 0.5) (* (* (* (* x1 ZOOM) s_pixel_scale) STRETCH_X) k))
      (cons (- (* s_band_h 0.5) (* (* (* y2 ZOOM) s_pixel_scale) k))
        (cons k (cdr '(0)))))))

;; 把角度差折到 [-pi, pi]
(define wrap_pi
  (lambda (a)
    (define v a)
    (while (> v 3.14159265) (set! v (- v 6.28318531)))
    (while (< v -3.14159265) (set! v (+ v 6.28318531)))
    v))

;; 线段裁剪（Liang–Barsky，对 band 矩形 [0,w]×[0,h]）：
;;   返回 (x0 y0 x1 y1) 或 ()。为什么不用 (Gfx.set_clip)：实测它只作用于
;;   fill_rect 一类（draw_line_aa_mode / fill_dot_aa 不认裁剪矩形）。
(define clip_seg
  (lambda (x0 y0 x1 y1)
    (define t0 0.0) (define t1 1.0)
    (define dx (- x1 x0)) (define dy (- y1 y0))
    (define p 0.0) (define q 0.0) (define r 0.0)
    (define ok #t) (define i 0)
    (while (and ok (< i 4))
      {
        (if (== i 0) { (set! p (- 0 dx)) (set! q x0) }
            (if (== i 1) { (set! p dx) (set! q (- s_band_w x0)) }
                (if (== i 2) { (set! p (- 0 dy)) (set! q y0) }
                    { (set! p dy) (set! q (- s_band_h y0)) })))
        (if (== p 0.0)
            (if (< q 0.0) (set! ok #f) #f)
            {
              (set! r (/ q p))
              (if (< p 0.0)
                  (if (> r t1) (set! ok #f) (if (> r t0) (set! t0 r) #f))
                  (if (< r t0) (set! ok #f) (if (< r t1) (set! t1 r) #f)))
            })
        (set! i (+ i 1))
      })
    (if ok
        (cons (+ x0 (* t0 dx))
          (cons (+ y0 (* t0 dy))
            (cons (+ x0 (* t1 dx))
              (cons (+ y0 (* t1 dy)) (cdr '(0))))))
        (cdr '(0)))))

;; 点是否在带内（含一点余量，够半径用）
(define inband
  (lambda (x y m)
    (and (>= x (- 0 m)) (<= x (+ s_band_w m)) (>= y (- 0 m)) (<= y (+ s_band_h m)))))

;; 环缓冲下标
(define ri (lambda (i) (mod (+ (mod i TRAIL_LEN) TRAIL_LEN) TRAIL_LEN)))

(define trail_head
  (lambda (tag)
    (define tr (get_item s_trail tag))
    (define n (get_item tr 6))
    (define k 0)
    (if (== n 0) (cdr '(0))
        {
          (set! k (ri (- (get_item tr 7) 1)))
          (cons (get_item (get_item tr 0) k)
            (cons (get_item (get_item tr 1) k)
              (cons (get_item (get_item tr 2) k) (cdr '(0)))))
        })))

(define trail_dir
  (lambda (tag)
    (define tr (get_item s_trail tag))
    (define n (get_item tr 6))
    (define head (get_item tr 7))
    (define span 0)
    (define a 0) (define b 0)
    (define dx 0.0) (define dy 0.0) (define dz 0.0)
    (define len 0.0)
    (if (< n 3) (cdr '(0))
        {
          (set! span (if (< (- n 1) GESTURE_SPAN) (- n 1) GESTURE_SPAN))
          (set! a (ri (- head 1)))
          (set! b (ri (- (- head 1) span)))
          (set! dx (- (get_item (get_item tr 0) a) (get_item (get_item tr 0) b)))
          (set! dy (- (get_item (get_item tr 1) a) (get_item (get_item tr 1) b)))
          (set! dz (- (get_item (get_item tr 2) a) (get_item (get_item tr 2) b)))
          (set! len (Math.sqrt (+ (* dx dx) (+ (* dy dy) (* dz dz)))))
          (if (< len 1.0e-3) (cdr '(0))
              (cons (/ dx len) (cons (/ dy len) (cons (/ dz len) (cdr '(0))))))
        })))

;; ============================================================================
;; 一帧（对应 galaxyFrame）：snap = ((tag f0 env) ...)，total = 鸟种数，now = 毫秒
;; ============================================================================

(define frame
  (lambda (snap total now x0 y0)
    (define loud (cdr '(0)))       ; 每 tag 的最响包络
    (define pit (cdr '(0)))        ; 每 tag 的音高（0..1）
    (define i 0)
    (define tag 0)
    (define e (cdr '(0)))
    (define f0 0.0)
    (define env 0.0)
    (define loudest_tag -1)
    (define loudest_env 0.0)
    (define tr (cdr '(0)))
    (define fresh #f)
    (define ar (cdr '(0)))
    (define sp 0)
    (define len 0.0) (define w 0.0) (define tw 0.0)
    (define k 0)
    (define gx 0.0) (define gy 0.0) (define gz 0.0)
    (define ox 0.0) (define oy 0.0) (define oz 0.0)
    (define tx 0.0) (define ty 0.0) (define tz 0.0)
    (define ax 0.0) (define ay 0.0) (define az 0.0)
    (define slot -1) (define oldest -1) (define oldestAge 0) (define age 0)
    (define shot 0) (define sumx 0.0) (define sumy 0.0) (define sumz 0.0)
    (define head (cdr '(0)))
    (define d (cdr '(0)))
    (define fill 0.0)
    (define pr (cdr '(0)))
    (define want 0.0)
    (define reach 0.0)
    (define rise 0.0) (define fall 0.0) (define amp 0.0)
    (define col (cdr '(0)))
    (define axis 0)
    (define eps 0.05)
    (define px 0.0) (define py 0.0) (define pk 0.0)
    (define dx 0.0) (define dy 0.0) (define dlen 0.0)
    (define side 0) (define dist 0.0)
    (define x1 0) (define y1 0) (define x2 0) (define y2 0)
    (define prevX 0.0) (define prevY 0.0) (define prevR 0.0) (define havePrev #f)
    (define X 0.0) (define Y 0.0) (define persp 1.0)
    (define fade 0.0) (define rr 0.0) (define envv 0.0) (define alive 0)
    (define kk 0)
    (define seg (cdr '(0)))
    (define bandx (+ x0 s_band_x)) (define bandy (+ y0 s_band_y))

    (set! s_frame (+ s_frame 1))
    ;; 时钟的漂移（参考实现按 25Hz 帧率写的 0.04 秒/帧）
    (set! s_pitch (+ s_pitch (* (/ 6.28318531 TURN_X_S) 0.04)))
    (set! s_yaw (+ s_yaw (* (/ 6.28318531 TURN_Y_S) 0.04)))

    ;; ---- 谁在唱 ----
    (set! loud (cdr '(0)))
    (set! pit (cdr '(0)))
    (set! i 0)
    (while (< i TRAIL_TAGS) { (push loud 0.0) (push pit 0.0) (set! i (+ i 1)) })
    (set! i 0)
    (while (< i (length snap))
      {
        (set! e (get_item snap i))
        (set! tag (get_item e 0))
        (set! f0 (get_item e 1))
        (set! env (get_item e 2))
        (if (and (< tag TRAIL_TAGS) (> env 0.004))
            (if (> env (get_item loud tag))
                {
                  (set_item! loud tag env)
                  (set_item! pit tag (pitch_norm f0))
                }
                #f)
            #f)
        (set! i (+ i 1)) })

    ;; ---- 让它们的臂继续长 ----
    (set! tag 0)
    (while (< tag TRAIL_TAGS)
      {
        (if (> (get_item loud tag) 0.0)
            {
              (set! tr (get_item s_trail tag))
              (set! fresh (if (> (- now (get_item tr 9)) SONG_GAP_MS) #t #f))
              (if fresh (set_item! tr 8 0) #f)
              (set_item! tr 9 now)
              (set! ar (arm tag total))
              (set! ax (get_item (get_item ar 0) 0))
              (set! ay (get_item (get_item ar 0) 1))
              (set! az (get_item (get_item ar 0) 2))
              (set! gx (get_item (get_item ar 1) 0))
              (set! gy (get_item (get_item ar 1) 1))
              (set! gz (get_item (get_item ar 1) 2))
              (set! ox (get_item (get_item ar 2) 0))
              (set! oy (get_item (get_item ar 2) 1))
              (set! oz (get_item (get_item ar 2) 2))
              (set! tx (get_item (get_item ar 3) 0))
              (set! ty (get_item (get_item ar 3) 1))
              (set! tz (get_item (get_item ar 3) 2))
              (set! len (* (get_item tr 8) GROW))
              (set! w (* (- (get_item pit tag) 0.5) WIGGLE))
              (set! tw (* (Math.sin (* (get_item tr 8) TWIST_RATE)) TWIST_AMP))
              (set! k (get_item tr 7))
              (set_item! (get_item tr 0) k (+ (+ (+ ax (* gx len)) (* ox w)) (* tx tw)))
              (set_item! (get_item tr 1) k (+ (+ (+ ay (* gy len)) (* oy w)) (* ty tw)))
              (set_item! (get_item tr 2) k (+ (+ (+ az (* gz len)) (* oz w)) (* tz tw)))
              (set_item! (get_item tr 3) k s_frame)
              (set_item! (get_item tr 4) k (Math.floor (+ 0.5 (* (get_item loud tag) 255.0))))
              (set_item! (get_item tr 5) k (if fresh 1 0))
              (set_item! tr 7 (ri (+ k 1)))
              (if (< (get_item tr 6) TRAIL_LEN)
                  (set_item! tr 6 (+ (get_item tr 6) 1))
                  #f)
              (set_item! tr 8 (+ (get_item tr 8) 1))
              (set! s_added (+ s_added 1))
              (set_item! s_sang tag now)
              ;; 新歌 → 在它开始处敲一个十字（同一只鸟重复唱则刷新它自己那个）
              (if fresh
                  {
                    (set! slot -1)
                    (set! oldest -1)
                    (set! oldestAge 0)
                    (set! kk 0)
                    (while (< kk STRIKES)
                      {
                        (set! e (get_item s_strike kk))
                        (if (and (> (get_item e 3) 0) (== (get_item e 0) tag))
                            { (set! slot kk) (set! kk STRIKES) }
                            (if (== (get_item e 3) 0)
                                (if (< slot 0) (set! slot kk) #f)
                                {
                                  (set! age (- s_frame (get_item e 1)))
                                  (if (>= age oldestAge)
                                      { (set! oldestAge age) (set! oldest kk) }
                                      #f)
                                }))
                        (set! kk (+ kk 1)) })
                    (if (< slot 0) (set! slot (if (< oldest 0) 0 oldest)) #f)
                    (set! e (get_item s_strike slot))
                    (set_item! e 0 tag)
                    (set_item! e 1 s_frame)
                    (set_item! e 2 (voice_color tag 1.0))
                    (set_item! e 3 1)
                  }
                  #f)
            }
            #f)
        (set! tag (+ tag 1)) })

    ;; ---- 谁最响、哪些鸟在画面里 ----
    (set! tag 0)
    (set! shot 0)
    (set! sumx 0.0) (set! sumy 0.0) (set! sumz 0.0)
    (while (< tag TRAIL_TAGS)
      {
        (if (> (get_item loud tag) loudest_env)
            { (set! loudest_env (get_item loud tag)) (set! loudest_tag tag) }
            #f)
        (if (and (> (get_item s_sang tag) 0)
                 (<= (- now (get_item s_sang tag)) FRAME_HOLD_MS))
            {
              (set! head (trail_head tag))
              (if (> (length head) 0)
                  {
                    (set! sumx (+ sumx (get_item head 0)))
                    (set! sumy (+ sumy (get_item head 1)))
                    (set! sumz (+ sumz (get_item head 2)))
                    (set! shot (+ shot 1))
                  }
                  #f)
            }
            #f)
        (set! tag (+ tag 1)) })

    ;; ---- 把偏航角拉向"侧看这条臂"（参考实现 YAW_EASE）----
    (if (>= loudest_tag 0)
        {
          (set! d (trail_dir loudest_tag))
          (if (> (length d) 0)
              (if (> (+ (* (get_item d 0) (get_item d 0)) (* (get_item d 2) (get_item d 2))) 0.02)
                  {
                    (set! want (Math.atan2 (get_item d 2) (get_item d 0)))
                    (set! k (wrap_pi (- want s_yaw)))
                    (set! amp (wrap_pi (- (+ want 3.14159265) s_yaw)))
                    (if (< (absf amp) (absf k)) (set! k amp) #f)
                    (set! s_yaw (+ s_yaw (* k YAW_EASE)))
                  }
                  #f)
              #f)
        }
        #f)
    (set! s_cax (Math.cos s_pitch))
    (set! s_sax (Math.sin s_pitch))
    (set! s_cay (Math.cos s_yaw))
    (set! s_say (Math.sin s_yaw))

    ;; ---- 平移到歌手，再按它占画面的比例进退 ----
    (if (> shot 0)
        {
          (set! s_camX (+ s_camX (* (- (/ sumx shot) s_camX) CAM_EASE)))
          (set! s_camY (+ s_camY (* (- (/ sumy shot) s_camY) CAM_EASE)))
          (set! s_camZ (+ s_camZ (* (- (/ sumz shot) s_camZ) CAM_EASE)))
          (set! fill 0.0)
          (set! tag 0)
          (while (< tag TRAIL_TAGS)
            {
              (if (> (get_item s_sang tag) 0)
                  (if (<= (- now (get_item s_sang tag)) FRAME_HOLD_MS)
                      {
                        (set! tr (get_item s_trail tag))
                        (set! kk 0)
                        (while (< kk (get_item tr 6))
                          {
                            (set! k (ri (- (- (get_item tr 7) 1) kk)))
                            (set! pr (project (get_item (get_item tr 0) k)
                                              (get_item (get_item tr 1) k)
                                              (get_item (get_item tr 2) k)))
                            (set! dx (absf (/ (- (get_item pr 0) (* s_band_w 0.5)) (* s_band_w 0.5))))
                            (set! dy (absf (/ (- (get_item pr 1) (* s_band_h 0.5)) (* s_band_h 0.5))))
                            (if (> dx fill) (set! fill dx) #f)
                            (if (> dy fill) (set! fill dy) #f)
                            (if (> (get_item (get_item tr 5) k) 0)
                                (set! kk TRAIL_LEN)            ; 遇到 brk：这是本歌起点，再往后是上一首
                                (set! kk (+ kk 1)))
                          })
                      }
                      #f)
                  #f)
              (set! tag (+ tag 1)) })
          (set! want (if (> fill 0.01) (/ (* s_camDist fill) FIT_FRAC) CAM_DIST_NEAR))
          (set! want (clampf want CAM_DIST_NEAR CAM_DIST_FAR))
          (set! s_camDist (+ s_camDist (* (- want s_camDist) DOLLY_EASE)))
        }
        (set! s_camDist (+ s_camDist (* (- CAM_DIST_IDLE s_camDist) DOLLY_EASE))))

    ;; ---- 画：先十字，再臂（臂压在十字上）----
    (set! reach (* STRIKE_REACH (Math.sqrt (+ (* s_band_w s_band_w) (* s_band_h s_band_h)))))
    (set! kk 0)
    (while (< kk STRIKES)
      {
        (set! e (get_item s_strike kk))
        (if (> (get_item e 3) 0)
            {
              (set! age (- s_frame (get_item e 1)))
              (set! head (trail_head (get_item e 0)))
              (if (or (>= age STRIKE_LIFE) (== (length head) 0))
                  (set_item! e 3 0)
                  {
                    (set! pr (project (get_item head 0) (get_item head 1) (get_item head 2)))
                    (set! X (get_item pr 0)) (set! Y (get_item pr 1))
                    (set! rise (if (< age STRIKE_ATTACK) (/ (* 1.0 age) STRIKE_ATTACK) 1.0))
                    (set! fall (- 1.0 (/ (* 1.0 age) STRIKE_LIFE)))
                    (set! amp (* (* (* rise fall) fall) STRIKE_AMP))
                    (if (> amp 0.015)
                        {
                          (set! col (dim (get_item e 2) amp))
                          (set! axis 0)
                          (while (< axis 3)
                            {
                              (set! ax (get_item head 0))
                              (set! ay (get_item head 1))
                              (set! az (get_item head 2))
                              (if (== axis 0) (set! ax (+ ax eps))
                                  (if (== axis 1) (set! ay (+ ay eps))
                                      (set! az (+ az eps))))
                              (set! px (get_item (project ax ay az) 0))
                              (set! py (get_item (project ax ay az) 1))
                              (set! dx (- px X)) (set! dy (- py Y))
                              (set! dlen (Math.sqrt (+ (* dx dx) (* dy dy))))
                              (if (> dlen 1.0e-3)
                                  {
                                    (set! dx (/ dx dlen)) (set! dy (/ dy dlen))
                                    (set! side -1)
                                    (while (<= side 1)
                                      {
                                        (set! dist 0.0)
                                        (while (< dist reach)
                                          {
                                            (set! x1 (+ X (* (* dx dist) side)))
                                            (set! y1 (+ Y (* (* dy dist) side)))
                                            (if (or (< x1 -8.0) (< y1 -8.0)
                                                    (> x1 (+ s_band_w 8.0)) (> y1 (+ s_band_h 8.0)))
                                                (set! dist reach)
                                                {
                                                  (set! x2 (+ X (* (* dx (+ dist STRIKE_DASH)) side)))
                                                  (set! y2 (+ Y (* (* dy (+ dist STRIKE_DASH)) side)))
                                                  (set! seg (clip_seg x1 y1 x2 y2))
                                                  (if (> (length seg) 0)
                                                      (Gfx.draw_line_aa_mode
                                                       (+ bandx (get_item seg 0)) (+ bandy (get_item seg 1))
                                                       (+ bandx (get_item seg 2)) (+ bandy (get_item seg 3)) 1
                                                       (get_item col 0) (get_item col 1) (get_item col 2) 1)
                                                      #f)
                                                  (set! dist (+ dist (+ STRIKE_DASH STRIKE_GAP)))
                                                })
                                          })
                                        (set! side (+ side 2)) })
                                  }
                                  #f)
                              (set! axis (+ axis 1)) })
                        }
                        #f)
                  })
            }
            #f)
        (set! kk (+ kk 1)) })

    ;; 每条臂：一串"被拉长的小点"（参考实现 drawWedgeLine：两端各有自己的半径）
    (set! tag 0)
    (while (< tag TRAIL_TAGS)
      {
        (set! tr (get_item s_trail tag))
        (if (> (get_item tr 6) 0)
            {
              (set! havePrev #f)
              (set! alive 0)
              (set! i 0)
              (while (< i (get_item tr 6))
                {
                  (set! k (ri (- (+ (get_item tr 7) (- TRAIL_LEN (get_item tr 6))) (- 0 i))))
                  (set! age (- s_frame (get_item (get_item tr 3) k)))
                  (if (>= age TRAIL_LEN)
                      (set! havePrev #f)
                      {
                        (set! alive (+ alive 1))
                        (set! pr (project (get_item (get_item tr 0) k)
                                          (get_item (get_item tr 1) k)
                                          (get_item (get_item tr 2) k)))
                        (set! X (get_item pr 0))
                        (set! Y (get_item pr 1))
                        (set! persp (get_item pr 2))
                        ;; 点的"分量" = 当时有多响 × 衰减 × 远近
                        (set! fade (- 1.0 (/ (* 1.0 age) TRAIL_LEN)))
                        (set! envv (/ (* 1.0 (get_item (get_item tr 4) k)) 255.0))
                        (set! col (voice_color tag (* fade fade)))
                        (set! rr (* (* (* (+ DOT_R_QUIET (* (- DOT_R_LOUD DOT_R_QUIET) envv)) s_pixel_scale) fade) persp))
                        (if (< rr 0.35) (set! rr 0.35) #f)
                        (set! seg (cdr '(0)))
                        (if havePrev
                            (if (== (get_item (get_item tr 5) k) 0)
                                {
                                  (set! seg (clip_seg prevX prevY X Y))
                                  (if (> (length seg) 0)
                                      (Gfx.draw_line_aa_mode
                                       (+ bandx (get_item seg 0)) (+ bandy (get_item seg 1))
                                       (+ bandx (get_item seg 2)) (+ bandy (get_item seg 3))
                                       (max2f 1.0 (/ (+ prevR rr) 2.0))
                                       (get_item col 0) (get_item col 1) (get_item col 2) 1)
                                      #f)
                                }
                                (if (inband X Y 4.0)
                                    (Gfx.fill_dot_aa (+ bandx X) (+ bandy Y) rr
                                                     (get_item col 0) (get_item col 1) (get_item col 2))
                                    #f))
                            (if (inband X Y 4.0)
                                (Gfx.fill_dot_aa (+ bandx X) (+ bandy Y) rr
                                                 (get_item col 0) (get_item col 1) (get_item col 2))
                                #f))
                        (set! prevX X) (set! prevY Y) (set! prevR rr)
                        (set! havePrev #t)
                        ;; 头部那颗珠：音符"现在"在哪；外面套三圈更暗的光晕
                        (if (and (== i (- (get_item tr 6) 1)) (< age 2) (inband X Y 12.0))
                            {
                              (set! kk HALO_RINGS)
                              (while (>= kk 1)
                                {
                                  (set! col (dim (voice_color tag 1.0) (/ HALO_AMP kk)))
                                  (Gfx.fill_glow_aa_add (+ bandx X) (+ bandy Y)
                                                        (* (* BEAD_R s_pixel_scale) (* persp (+ 1.0 (* HALO_STEP kk))))
                                                        (get_item col 0) (get_item col 1) (get_item col 2) 0.5)
                                  (set! kk (- kk 1)) })
                              (set! col (voice_color tag 1.0))
                              (Gfx.fill_dot_aa (+ bandx X) (+ bandy Y) (* (* BEAD_R s_pixel_scale) persp)
                                               (get_item col 0) (get_item col 1) (get_item col 2))
                            }
                            #f)
                      })
                  (set! i (+ i 1)) })
              ;; 这条臂一个点都不剩了：让位给下一首歌
              (if (== alive 0) (set_item! tr 6 0) #f)
            }
            #f)
        (set! tag (+ tag 1)) })
    #t))

;; 诊断：(帧号 相机距离 活动臂数)
(define stats
  (lambda ()
    (define n 0) (define i 0)
    (while (< i TRAIL_TAGS)
      { (if (> (get_item (get_item s_trail i) 6) 0) (set! n (+ n 1)) #f)
        (set! i (+ i 1)) })
    (cons s_frame (cons s_camDist (cons n (cons s_added (cdr '(0))))))))
