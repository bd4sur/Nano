;; ============================================================================
;; 海岸场景渲染库（Shore）—— 灵机（Animac）共享模块
;;
;; 从原 app/shore.scm 提炼的**纯背景渲染库**：不做独立 App、不注册定时器、不画退出
;; 按钮、不读系统时间。调用方（如 app/shoreclock.scm）负责：
;;   · 启动/分辨率或字号变化时调用 (SH.setup) / (SH.relayout)；
;;   · 每次重绘先按本地民用时算出分钟数 t（0..1439）与动画相位 phase，然后调用
;;     (SH.render t phase) 把整幅海岸场景画到当前 Gfx 帧缓冲上。
;;
;; 视觉逻辑与美术设计参考来源：ShoreUI（https://github.com/terry65536/ShoreUI），
;; 依据其海岸场景渲染逻辑（shore_art / 潮汐模型）移植为纯 Scheme 实现：
;;   · 参考项目：https://github.com/terry65536/ShoreUI
;; 视觉逻辑完整保留原 shore-scene.html 的移植内容：
;;   · 10 个关键帧的 13 色色板（按分钟线性插值）
;;   · 潮汐模型（正弦 + 二次/三次谐波）与低水位沙洲
;;   · 三个可选海岸地点（(SH.set_bay 0/1/2) / (SH.next_bay)）：
;;     0 白屿湾（小屋 + 灯塔/夜间旋转光束）、1 松岬港（双屋 + 风车）、
;;     2 月牙岛（双松 + 亭）；各地点的随机地形种子、潮汐相位/振幅均独立
;;   · 天空垂直渐变、太阳/月亮光晕、横向压暗与抖动、星星闪烁、流星
;;   · 远山/近山、海面反光条与太阳倒影、帆船、海鸥、前景坡地/松树/礁石浪花
;;
;; 多分辨率适配：读取 Gfx.width/height，按 ART_PIXELS=42000 上限选择整数最近邻
;; 放大倍率 sc，内部渲染纹理取 ceil(W/sc) × ceil(H/sc)，再以 sc×sc 块铺满屏幕；
;; 内部几何全部按纹理宽高相对计算，适配 320×240、480×360、480×480、640×480、
;; 960×720 及不同宽高比。
;;
;; 解释器约束：算术/比较恒二参数；无 let/list/map/append；取负写 (- 0 x)；
;; 块内不 define；cond 每子句单个表达式；/ 与 mod 恒浮点。
;; ============================================================================

(native Gfx)
(native Math)

;; ---- 常量 ---------------------------------------------------------------
(define DW 320)
(define DH 240)
(define BAY_COUNT 3)
(define BAY_NAMES '("白屿湾" "松岬港" "月牙岛"))
(define TIDE_OFFSETS '(120 270 35))
(define TIDE_AMPLITUDES '(116 87 132))
(define CUR_BAY 0)
(define ART_PIXELS 42000)

(define KT '(0 270 365 490 740 940 1060 1125 1205 1440))
(define KR '(
  12 35 112 228 62 37 49 10 118 36 88 36 16 17 50 171 255 105 55 58 18 199 49 119 49 11
  85 227 255 255 188 103 200 27 255 73 214 89 35 33 80 255 255 134 60 60 10 168 87 227 102 32
  23 64 170 255 112 50 36 9 195 85 211 93 19 50 121 255 255 159 65 67 19 255 104 243 123 37
  55 239 255 255 190 117 229 27 255 103 246 119 41 23 153 255 255 152 73 166 22 255 58 188 73 23
  16 55 151 255 102 57 89 14 193 36 103 41 17 12 35 112 228 62 37 49 10 118 36 88 36 16
))
(define KG '(
  18 53 138 251 80 47 102 29 222 85 131 41 24 21 73 137 232 92 53 98 36 217 83 93 50 20
  63 133 204 243 111 77 129 60 222 119 138 65 40 93 182 228 246 179 112 189 67 244 154 176 89 54
  69 159 246 241 187 130 183 66 255 171 177 97 55 85 173 223 246 151 109 180 61 240 151 179 87 48
  51 119 192 239 103 70 134 49 220 109 153 66 30 25 69 121 192 65 47 80 31 179 83 105 49 23
  22 55 124 237 89 48 84 32 166 68 105 41 22 18 53 138 251 80 47 102 29 222 85 131 41 24
))
(define KB '(
  55 117 218 255 143 98 160 58 238 119 172 71 48 56 130 189 210 149 102 149 61 255 113 119 86 43
  130 145 134 189 129 118 135 96 162 106 105 91 64 163 214 191 207 186 134 203 94 236 98 114 118 75
  140 222 249 174 207 162 210 107 241 101 124 128 91 153 227 164 186 186 146 195 97 190 83 108 112 73
  111 134 120 171 117 102 112 86 134 73 89 89 60 67 132 98 130 99 91 119 73 147 100 103 83 49
  56 119 187 223 148 94 144 60 233 99 144 73 46 55 117 218 255 143 98 160 58 238 119 172 71 48
))

;; ---- 小工具 ---------------------------------------------------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define absv (lambda (x) (if (< x 0) (- 0 x) x)))
(define bound
  (lambda (v a b)
    (if (< v a) a (if (> v b) b v))))
(define trunc
  (lambda (v)
    (if (>= v 0.0) (Math.floor v) (Math.ceil v))))
(define idiv
  (lambda (a b)
    (define q (/ a b))
    (if (>= q 0.0) (Math.floor q) (Math.ceil q))))

;; 24 位颜色分通道
(define c24r
  (lambda (c) (Math.bit_and (Math.bit_lshr c 16) 255)))
(define c24g
  (lambda (c) (Math.bit_and (Math.bit_lshr c 8) 255)))
(define c24b
  (lambda (c) (Math.bit_and c 255)))

;; 单通道定点插值（m=0..256）
(define mix_ch
  (lambda (a b m)
    (define t (if (< m 0) 0 (if (> m 256) 256 m)))
    (Math.floor (/ (+ (* a (- 256 t)) (* b t)) 256.0))))

;; ---- 全局渲染状态 ---------------------------------------------------------
(define SW 320)
(define SH 240)
(define TSW 160)
(define TSH 120)
(define TSC 2)

(define PR '())
(define PG '())
(define PB '())
(define SHADEX '())
(define DITH '())
(define RAND '())
(define QR '())
(define QG '())

(define mklist
  (lambda (n v)
    (define r (cdr '(0)))
    (define i 0)
    (while (< i n) {
      (push r v)
      (set! i (+ i 1))
    })
    r))

(set! PR (mklist 13 0))
(set! PG (mklist 13 0))
(set! PB (mklist 13 0))
(set! QR (mklist 256 0))
(set! QG (mklist 256 0))

;; 随机表：4093 个 0..4092 的伪随机数（16 位内，wasm32 浮点精确）
(define build_rand
  (lambda ()
    (define l (cdr '(0)))
    (define s 17)
    (define i 0)
    (while (< i 4093) {
      (set! s (mod (+ (* s 53) 1234) 4093))
      (push l s)
      (set! i (+ i 1))
    })
    l))

;; 565 量化查表
(define build_q
  (lambda (five)
    (define l (cdr '(0)))
    (define v 0)
    (define q 0)
    (while (< v 256) {
      (if (== five 1)
          (set! q (Math.floor (/ v 8.0)))
          (set! q (Math.floor (/ v 4.0))))
      (if (== five 1)
          (push l (+ (* q 8) (Math.floor (/ q 4.0))))
          (push l (+ (* q 4) (Math.floor (/ q 16.0)))))
      (set! v (+ v 1))
    })
    l))

(define init_tables
  (lambda ()
    {
      (set! RAND (build_rand))
      (set! QR (build_q 1))
      (set! QG (build_q 0))
      #t
    }))

(define rnd_at
  (lambda (idx)
    (define m (mod idx 4093))
    (if (< m 0)
        (get_item RAND (+ m 4093))
        (get_item RAND m))))

;; ---- 版面（多分辨率：纹理尺寸 + 最近邻放大倍率）---------------------------

(define layout_init
  (lambda ()
    (define w0 0)
    (define h0 0)
    (define sc 1)
    (define tw 0)
    (define th 0)
    (define len 0)
    (define d '())
    (define st 0)
    (define i 0)
    (define sxlist '())
    (define step 0.0)
    (define delta 0.0)
    (define halfw 0.0)
    (define v 0.0)
    (set! w0 (Gfx.width))
    (set! h0 (Gfx.height))
    (if (< w0 1) (set! w0 320) #f)
    (if (< h0 1) (set! h0 240) #f)
    (set! SW w0)
    (set! SH h0)
    (set! sc 1)
    (while (> (* (Math.floor (/ (+ w0 (- sc 1)) sc))
                 (Math.floor (/ (+ h0 (- sc 1)) sc)))
              ART_PIXELS)
      (set! sc (+ sc 1)))
    (set! TSC sc)
    (set! TSW (Math.floor (/ (+ w0 (- sc 1)) sc)))
    (set! TSH (Math.floor (/ (+ h0 (- sc 1)) sc)))
    (set! tw TSW)
    (set! th TSH)
    ;; 横向压暗梯度（与 HTML 的 step/gradient 定点算法等价）
    (set! step (Math.floor (/ (* 410 65536) tw)))
    (set! delta (/ step 65536.0))
    (set! halfw (Math.floor (/ tw 2.0)))
    (set! sxlist (cdr '(0)))
    (set! i 0)
    (while (< i tw) {
      (set! v (* (- halfw i) delta))
      (push sxlist (trunc v))
      (set! i (+ i 1))
    })
    (set! SHADEX sxlist)
    ;; 抖动表（每个纹理像素 0..6）
    (set! len (* tw th))
    (set! d (cdr '(0)))
    (set! st 7)
    (set! i 0)
    (while (< i len) {
      (set! st (mod (+ (* st 53) 97) 4096))
      (push d (mod st 7))
      (set! i (+ i 1))
    })
    (set! DITH d)
    #t))

;; ---- 时间色板与潮汐 -------------------------------------------------------

(define palette_for
  (lambda (t)
    (define i 1)
    (define ta 0)
    (define tb 0)
    (define kk 0)
    (define c 0)
    (define idx 0)
    (define na 0)
    (define nb 0)
    (while (> t (get_item KT i)) (set! i (+ i 1)))
    (set! ta (get_item KT (- i 1)))
    (set! tb (get_item KT i))
    (set! kk (idiv (* (- t ta) 256) (- tb ta)))
    (set! c 0)
    (while (< c 13) {
      (set! idx (+ (* (- i 1) 13) c))
      (set! na (* (- i 1) 13))
      (set! nb (* i 13))
      (set! na (+ na c))
      (set! nb (+ nb c))
      (set_item! PR c (mix_ch (get_item KR na) (get_item KR nb) kk))
      (set_item! PG c (mix_ch (get_item KG na) (get_item KG nb) kk))
      (set_item! PB c (mix_ch (get_item KB na) (get_item KB nb) kk))
      (set! c (+ c 1))
    })
    #t))

(define norm_bay
  (lambda (b)
    (define v (mod (Math.floor b) BAY_COUNT))
    (if (< v 0) (set! v (+ v BAY_COUNT)) #f)
    v))

(define shore_level_cm
  (lambda (t bay)
    (define b (norm_bay bay))
    (define off (get_item TIDE_OFFSETS b))
    (define amp (get_item TIDE_AMPLITUDES b))
    (define p (* (- t off) (/ 6.28318530718 1440.0)))
    (define c (Math.cos p))
    (define c2 (* c c))
    (trunc (+ 161.5 (+ (* amp (- (* 2.0 c2) 1.0))
                       (* 18.0 (* c2 c)))))))

(define normalized_level
  (lambda (t bay)
    (define lvl (shore_level_cm t bay))
    (define v (Math.floor (* lvl (/ 1000.0 312.0))))
    (bound v 0 1000)))

;; ---- 绘制原语（纹理坐标 → 屏幕坐标）--------------------------------------

(define fill_tx
  (lambda (x y ww hh r g b)
    (if (and (> ww 0) (> hh 0))
        (Gfx.fill_rect (* x TSC) (* y TSC) (* ww TSC) (* hh TSC) r g b)
        #f)))

(define dot_tx
  (lambda (x y r g b)
    (fill_tx x y 1 1 r g b)))

(define orb_tx
  (lambda (cx cy r cr0 cg0 cb0)
    (define i (- 0 r))
    (define dx 0)
    (while (<= i r) {
      (set! dx (Math.floor (Math.sqrt (- (* r r) (* i i)))))
      (fill_tx (- cx dx) (+ cy i) (+ (* dx 2) 1) 1 cr0 cg0 cb0)
      (set! i (+ i 1))
    })))

(define crescent_tx
  (lambda (cx cy r ox oy r2 cr0 cg0 cb0)
    (define i (- 0 r))
    (define dx 0)
    (define left 0)
    (define right 0)
    (define j 0)
    (define cut 0)
    (define cl 0)
    (define cr 0)
    (define ar 0)
    (define bl 0)
    (while (<= i r) {
      (set! dx (Math.floor (Math.sqrt (- (* r r) (* i i)))))
      (set! left (- cx dx))
      (set! right (+ cx dx))
      (set! j (- i oy))
      (if (and (>= j (- 0 r2)) (<= j r2))
          {
            (set! cut (Math.floor (Math.sqrt (- (* r2 r2) (* j j)))))
            (set! cl (- (+ cx ox) cut))
            (set! cr (+ (+ cx ox) cut))
            (set! ar (min2 right (- cl 1)))
            (if (<= left ar)
                (fill_tx left (+ cy i) (+ (- ar left) 1) 1 cr0 cg0 cb0)
                #f)
            (set! bl (max2 left (+ cr 1)))
            (if (<= bl right)
                (fill_tx bl (+ cy i) (+ (- right bl) 1) 1 cr0 cg0 cb0)
                #f)
          }
          (fill_tx left (+ cy i) (+ (- right left) 1) 1 cr0 cg0 cb0))
      (set! i (+ i 1))
    })))

;; 对已有画面叠色（流星、灯塔光束）：读屏幕中心像素后混色写回纹理块
(define tint_tx
  (lambda (x y cr0 cg0 cb0 amt)
    (if (and (>= x 0) (< x TSW) (>= y 0) (< y TSH) (> amt 0))
        {
          (define sx0 (+ (* x TSC) (Math.floor (/ TSC 2.0))))
          (define sy0 (+ (* y TSC) (Math.floor (/ TSC 2.0))))
          (define px (Gfx.get_pixel sx0 sy0))
          (define rr 0)
          (define gg 0)
          (define bb 0)
          (define m amt)
          (if (list? px)
              {
                (set! rr (get_item px 0))
                (set! gg (get_item px 1))
                (set! bb (get_item px 2))
                (if (> m 256) (set! m 256) #f)
                (set! rr (get_item QR (mix_ch rr cr0 m)))
                (set! gg (get_item QG (mix_ch gg cg0 m)))
                (set! bb (get_item QR (mix_ch bb cb0 m)))
                (Gfx.fill_rect (* x TSC) (* y TSC) TSC TSC rr gg bb)
              }
              #f)
        }
        #f)))

;; 山脊噪声（与 HTML ridge 结构一致，随机源换成内置表）
(define ridge
  (lambda (x scale seed)
    (define i (idiv x scale))
    (define f (- x (* i scale)))
    (define a 0)
    (define b 0)
    (set! a (mod (rnd_at (+ seed i)) 256))
    (set! b (mod (rnd_at (+ (+ seed i) 1)) 256))
    (idiv (+ (* a (- scale f)) (* b f)) scale)))

;; 漂移三角波
(define drift
  (lambda (ph amp)
    (define u (mod ph (* 2 amp)))
    (- amp (absv (- amp u)))))

;; ---- 地景元素 -------------------------------------------------------------

(define pine_tx
  (lambda (x y h)
    (define sr (get_item PR 12)) (define sg (get_item PG 12)) (define sb (get_item PB 12))
    (define gr (get_item PR 9))  (define gg (get_item PG 9))  (define gb (get_item PB 9))
    (define mr 0) (define mg 0) (define mb 0)
    (define i 1)
    (define d 0)
    (set! mr (mix_ch sr gr 90))
    (set! mg (mix_ch sg gg 90))
    (set! mb (mix_ch sb gb 90))
    (fill_tx x (- y h) 1 h sr sg sb)
    (set! i 1)
    (while (< i (- h 1)) {
      (set! d (idiv (+ i (* (mod i 4) 2)) 5))
      (fill_tx (- x d) (+ (- y h) i) (+ d 1) 1 mr mg mb)
      (fill_tx x (+ (- y h) i) (+ d 1) 1 sr sg sb)
      (if (== (mod i 3) 0)
          (dot_tx (- x d) (+ (- y h) i) gr gg gb)
          #f)
      (set! i (+ i 1))
    })))

(define house_tx
  (lambda (x y u lit)
    (define sr (get_item PR 12)) (define sg (get_item PG 12)) (define sb (get_item PB 12))
    (define hr (get_item PR 2))  (define hg (get_item PG 2))  (define hb (get_item PB 2))
    (define rr (get_item PR 11)) (define rg (get_item PG 11)) (define rb (get_item PB 11))
    (define er (get_item PR 10)) (define eg (get_item PG 10)) (define eb (get_item PB 10))
    (define wr 0) (define wg 0) (define wb 0)
    (define lr 255) (define lg 207) (define lb 108)
    (define dr 197) (define dg 73) (define db 56)
    (define i 0)
    (define xx 0)
    (set! wr (mix_ch hr rr 120))
    (set! wg (mix_ch hg rg 120))
    (set! wb (mix_ch hb rb 120))
    (fill_tx (- x (* 7 u)) (- y (* 7 u)) (* 14 u) (* 7 u) sr sg sb)
    (fill_tx (- x (* 6 u)) (- y (* 5 u)) (* 11 u) (* 5 u) wr wg wb)
    (fill_tx (+ x u) (- y (* 5 u)) (* 5 u) (* 5 u) rr rg rb)
    (if lit
        (fill_tx (- x (* 4 u)) (- y (* 4 u)) (* 2 u) (* 3 u) lr lg lb)
        (fill_tx (- x (* 4 u)) (- y (* 4 u)) (* 2 u) (* 3 u) sr sg sb))
    (fill_tx (+ x (* 2 u)) (- y (* 4 u)) (* 2 u) (* 4 u) sr sg sb)
    (fill_tx (- x (* 5 u)) (- y (* 10 u)) (* 2 u) (* 5 u) sr sg sb)
    (set! i 0)
    (while (< i (* 4 u)) {
      (set! xx (- (* 4 u) i))
      (fill_tx (- x xx) (+ (- y (* 9 u)) i) (+ (* 8 u) (* i 2)) 1 sr sg sb)
      (fill_tx (- x xx) (+ (- y (* 9 u)) i) (* 7 u) 1 dr dg db)
      (set! i (+ i 1))
    })
    (fill_tx (- x (* 4 u)) (- y (* 9 u)) (* 7 u) 1 er eg eb)))

(define tower_tx
  (lambda (x y h lit phase)
    (define u (max2 1 (idiv h 32)))
    (define top (- y (idiv (* h 3) 4)))
    (define sr (get_item PR 12)) (define sg (get_item PG 12)) (define sb (get_item PB 12))
    (define lr (get_item PR 3))  (define lg (get_item PG 3))  (define lb (get_item PB 3))
    (define er (get_item PR 10)) (define eg (get_item PG 10)) (define eb (get_item PB 10))
    (define hr (get_item PR 2))  (define hg (get_item PG 2))  (define hb (get_item PB 2))
    (define redr 0) (define redg 0) (define redb 0)
    (define wr 0) (define wg 0) (define wb 0)
    (define tr 0) (define tg 0) (define tb 0)
    (define i 0) (define d 0) (define band 0)
    (define wallr 0) (define wallg 0) (define wallb 0)
    (define a 0) (define dx 0) (define dd 0)
    (define vr 0) (define vg 0) (define vb 0)
    (define lampR 0) (define lampG 0) (define lampB 0)
    (if lit
        { (set! redr 184) (set! redg 66) (set! redb 72) }
        { (set! redr 227) (set! redg 72) (set! redb 53) })
    (if lit
        { (set! tr 169) (set! tg 154) (set! tb 179) }
        { (set! tr 255) (set! tg 228) (set! tb 196) })
    (set! i 0)
    (while (<= i (- y top)) {
      (set! d (max2 3 (idiv (+ (* h 10) (* 12 i)) 100)))
      (set! band (mod (idiv (* i 5) (+ (- y top) 1)) 2))
      (if (== band 0)
          { (set! wallr tr) (set! wallg tg) (set! wallb tb) }
          { (set! wallr redr) (set! wallg redg) (set! wallb redb) })
      (fill_tx (- (- x d) 1) (+ top i) (+ (* 2 d) 3) 1 sr sg sb)
      (fill_tx (- x d) (+ top i) (* 2 d) 1 wallr wallg wallb)
      (set! wr (mix_ch wallr sr 130))
      (set! wg (mix_ch wallg sg 130))
      (set! wb (mix_ch wallb sb 130))
      (fill_tx (+ x (idiv d 3)) (+ top i) (- d (idiv d 3)) 1 wr wg wb)
      (if (== band 0)
          (dot_tx (- x d) (+ top i) lr lg lb)
          #f)
      (set! i (+ i 1))
    })
    (fill_tx (- x u) (- y (* 5 u)) (+ (* u 2) 1) (* 5 u) sr sg sb)
    (fill_tx (- x u) (+ top (* 2 u)) (+ u 1) (* 2 u) sr sg sb)
    (fill_tx (- x u) (+ top (* 9 u)) (+ u 1) (* 2 u) sr sg sb)
    (set! a (max2 3 (idiv h 9)))
    (fill_tx (- x a) (- (- top a) 2) (+ (* 2 a) 1) (+ a 3) sr sg sb)
    (if lit
        (fill_tx (+ (- x a) 1) (- (- top a) 1) (- (* a 2) 1) a 255 191 66)
        (fill_tx (+ (- x a) 1) (- (- top a) 1) (- (* a 2) 1) a hr hg hb))
    (fill_tx (+ x 1) (- (- top a) 1) u a sr sg sb)
    (fill_tx (- (- x a) 2) top (+ (* 2 a) 5) 2 sr sg sb)
    (fill_tx (- (- x a) 2) (- top (* 3 u)) (+ (* 2 a) 5) 1 sr sg sb)
    (set! i (- (- 0 a) 2))
    (while (<= i (+ a 2)) {
      (fill_tx (+ x i) (- top (* 3 u)) 1 (* 3 u) sr sg sb)
      (set! i (+ i (* u 2)))
    })
    (set! i 0)
    (while (<= i (+ a 1)) {
      (fill_tx (- x i) (+ (- (- top (* 2 a)) 3) i) (+ (* 2 i) 1) 1 sr sg sb)
      (if (> i 1)
          (fill_tx (+ (- x i) 1) (+ (- (- top (* 2 a)) 3) i) (+ i 1) 1 redr redg redb)
          #f)
      (set! i (+ i 1))
    })
    (fill_tx x (- (- top (* 2 a)) 6) 1 5 sr sg sb)
    (if lit
        (dot_tx x (- (- top (* 2 a)) 6) 255 132 79)
        (dot_tx x (- (- top (* 2 a)) 6) er eg eb))
    (if (and lit (< (mod phase 24) 15))
        {
          (set! lampR 255) (set! lampG 196) (set! lampB 80)
          (orb_tx (- x 1) (- (- top 1) (idiv a 2)) (+ u 1) lampR lampG lampB)
          (orb_tx (- x 1) (- (- top 1) (idiv a 2)) u 255 249 193)
        }
        #f)))

(define mill_tx
  (lambda (x y h lit phase)
    (define r (max2 6 (idiv (* h 39) 100)))
    (define cy (- y (idiv (* h 57) 100)))
    (define u (max2 1 (idiv h 24)))
    (define sr (get_item PR 12)) (define sg (get_item PG 12)) (define sb (get_item PB 12))
    (define lr (get_item PR 3))  (define lg (get_item PG 3))  (define lb (get_item PB 3))
    (define er (get_item PR 10)) (define eg (get_item PG 10)) (define eb (get_item PB 10))
    (define rr (get_item PR 11)) (define rg (get_item PG 11)) (define rb (get_item PB 11))
    (define stR 0) (define stG 0) (define stB 0)
    (define mr 0) (define mg 0) (define mb 0)
    (define j 0) (define i 0) (define d 0)
    (define angle 0.0) (define dx 0) (define dy 0)
    (define blade 0) (define width 0) (define px 0) (define py 0)
    (define tmp 0)
    (if lit
        { (set! stR 199) (set! stG 169) (set! stB 161) }
        { (set! stR 255) (set! stG 230) (set! stB 190) })
    (set! mr (mix_ch stR rr 155))
    (set! mg (mix_ch stG rg 155))
    (set! mb (mix_ch stB rb 155))
    (set! j 0)
    (while (<= j (- y cy)) {
      (set! d (idiv (+ h j) 7))
      (fill_tx (- (- x d) 1) (+ cy j) (+ (* 2 d) 3) 1 sr sg sb)
      (fill_tx (- x d) (+ cy j) (* 2 d) 1 stR stG stB)
      (fill_tx (+ x 1) (+ cy j) d 1 mr mg mb)
      (set! j (+ j 1))
    })
    (set! i 0)
    (while (<= i (idiv h 5)) {
      (fill_tx (- x i) (+ (- cy (idiv h 5)) i) (+ (* 2 i) 1) 1 sr sg sb)
      (if (> i 1)
          (fill_tx (+ (- x i) 1) (+ (- cy (idiv h 5)) i) (+ i 1) 1 181 74 53)
          #f)
      (set! i (+ i 1))
    })
    (fill_tx (- x u) (- y (idiv h 5)) (+ (* 2 u) 1) (idiv h 5) sr sg sb)
    (if lit
        (fill_tx (- x (* 2 u)) (+ cy (idiv h 4)) (* 2 u) (max2 1 (idiv h 13)) 255 211 117)
        (fill_tx (- x (* 2 u)) (+ cy (idiv h 4)) (* 2 u) (max2 1 (idiv h 13)) rr rg rb))
    (set! angle (+ (* (mod phase 96) 0.06544984695) 0.60))
    (set! dx (trunc (* (Math.cos angle) 256.0)))
    (set! dy (trunc (* (Math.sin angle) 256.0)))
    (set! blade 0)
    (while (< blade 4) {
      (set! i 1)
      (while (<= i r) {
        (if (< i (idiv r 3))
            (set! width 0)
            (set! width (+ 2 (idiv i 6))))
        (set! j (- 0 1))
        (while (<= j width) {
          (set! px (+ x (idiv (- (* dx i) (* dy j)) 256)))
          (set! py (+ cy (idiv (+ (* dy i) (* dx j)) 256)))
          (if (or (or (< j 0) (== j width)) (== i r))
              (fill_tx px py 2 2 sr sg sb)
              (fill_tx px py 2 2 lr lg lb))
          (set! j (+ j 1))
        })
        (set! i (+ i 1))
      })
      (set! tmp dx)
      (set! dx (- 0 dy))
      (set! dy tmp)
      (set! blade (+ blade 1))
    })
    (orb_tx x cy (+ u 1) sr sg sb)
    (orb_tx x cy u er eg eb)))

(define pavilion_tx
  (lambda (x y h lit)
    (define u (max2 1 (idiv h 32)))
    (define sr (get_item PR 12)) (define sg (get_item PG 12)) (define sb (get_item PB 12))
    (define hr (get_item PR 2))  (define hg (get_item PG 2))  (define hb (get_item PB 2))
    (define lr (get_item PR 3))  (define lg (get_item PG 3))  (define lb (get_item PB 3))
    (define er (get_item PR 10)) (define eg (get_item PG 10)) (define eb (get_item PB 10))
    (define nr (get_item PR 5))  (define ng (get_item PG 5))  (define nb (get_item PB 5))
    (define wr 0) (define wg 0) (define wb 0)
    (define eaveR 0) (define eaveG 0) (define eaveB 0)
    (define base y) (define storey 0)
    (define half 0) (define rise 0) (define roof 0) (define span 0)
    (define post 0) (define j 0) (define a 0) (define curve 0) (define inset 0)
    (if lit
        { (set! wr 190) (set! wg 81) (set! wb 64) }
        { (set! wr 195) (set! wg 71) (set! wb 46) })
    (set! eaveR (mix_ch er nr 96))
    (set! eaveG (mix_ch eg ng 96))
    (set! eaveB (mix_ch eb nb 96))
    (set! storey 0)
    (while (< storey 3) {
      (set! half (+ (idiv (* h (- 28 (* storey 5))) 100) 1))
      (set! rise (idiv (* h (- 23 (* storey 4))) 100))
      (set! roof (- base rise))
      (set! span (idiv (* half 3) 4))
      (fill_tx (- x span) roof (+ (* span 2) 1) rise wr wg wb)
      (if lit
          (fill_tx (+ (- x span) u) roof (+ (- (* span 2) (* 2 u)) 1) (- rise u)
                   255 188 94)
          (fill_tx (+ (- x span) u) roof (+ (- (* span 2) (* 2 u)) 1) (- rise u)
                   hr hg hb))
      (set! post (- 0 1))
      (while (<= post 1) {
        (fill_tx (+ x (idiv (* post span) 2)) roof u rise sr sg sb)
        (set! post (+ post 1))
      })
      (fill_tx (+ (- x half) u) (- base u) (+ (- (* 2 half) (* 2 u)) 1) u sr sg sb)
      (set! j (- 0 half))
      (while (<= j half) {
        (set! a (absv j))
        (set! curve (- roof (idiv (* (- half a) (- half a)) (* 2 half))))
        (if (> a (idiv (* half 3) 4))
            (set! curve (- curve (idiv (- a (idiv (* half 3) 4)) 2)))
            #f)
        (fill_tx (+ x j) curve 1 (+ (- roof curve) (* u 2)) sr sg sb)
        (dot_tx (+ x j) curve eaveR eaveG eaveB)
        (set! j (+ j 1))
      })
      (if lit
          {
            (orb_tx (+ (- x half) u) (+ roof (* 2 u)) u 255 144 74)
            (orb_tx (- (+ x half) u) (+ roof (* 2 u)) u 255 144 74)
          }
          #f)
      (if (< storey 2)
          {
            (set! inset (idiv half 3))
            (fill_tx (- x inset) (- roof (idiv half 2)) (+ (* 2 inset) 1)
                     (+ (idiv half 2) 1) sr sg sb)
            (fill_tx (- x inset) (- roof (idiv half 2)) 1 (idiv half 2) wr wg wb)
          }
          #f)
      (set! base (- roof (idiv half 2)))
      (set! storey (+ storey 1))
    })
    (fill_tx x (- base (idiv h 9)) 1 (+ (idiv h 8) 1) sr sg sb)
    (if lit
        (dot_tx x (- base (idiv h 9)) lr lg lb)
        (dot_tx x (- base (idiv h 9)) er eg eb))))

;; ---- 场景主渲染（对应 shoreArt）-------------------------------------------

(define render
  (lambda (t phase)
    (define w TSW)
    (define h TSH)
    (define sc TSC)
    (define pr PR) (define pg PG) (define pb PB)
    (define shad SHADEX) (define dith DITH) (define rand RAND)
    (define qr QR) (define qg QG)
    (define bay 0) (define level 0) (define night 0) (define lit 0)
    (define sea 0) (define tx 0) (define ty 0) (define ht 0)
    (define center 0) (define progress 0) (define period 0)
    (define sx 0) (define sy 0) (define radius 0) (define altitude 0)
    (define seed 0) (define unit 0)
    (define f 0) (define m 0) (define uu 0)
    (define rowr 0) (define rowg 0) (define rowb 0)
    (define cr 0) (define cg 0) (define cb 0)
    (define dist 0) (define dyst 0) (define shade 0) (define idx 0)
    (define prevr -1) (define prevg -1) (define prevb -1)
    (define runx 0) (define runn 0)
    (define r 0) (define g 0) (define b 0)
    (define x 0) (define y 0) (define i 0) (define j 0)
    (define n 0) (define a 0) (define d 0) (define z 0)
    (define z1 0) (define z2 0) (define z3 0)
    (define px 0) (define py 0) (define ww 0) (define hh 0)
    (define wr 0) (define wg 0) (define wb 0)
    (define vr 0) (define vg 0) (define vb 0)
    (define age 0) (define tail 0) (define power 0)
    (define amp 0) (define temp 0) (define count 0) (define basez 0)
    (define k 0) (define sweep 0) (define glow 0)
    (define opening 0) (define cy 0) (define amount 0) (define lamp 0)
    (define bx 0) (define by 0) (define up 0)
    (define noise 0) (define lip 0) (define foot 0) (define grass 0)
    (define base 0) (define depth 0) (define valley 0)
    (define dh 0) (define near 0) (define dh2 0)

    (palette_for t)

    (set! bay CUR_BAY)
    (set! night (if (or (< t 330) (> t 1140)) 1 0))
    (set! lit (if (or (< t 390) (>= t 1030)) 1 0))
    (set! level (normalized_level t bay))

    (set! seed (* bay 361))
    (set! unit (max2 1 (min2 (idiv w 205) (idiv h 90))))
    (set! sea (- (idiv (* h 65) 100) (idiv (* level h) 12000)))
    (set! tx (idiv (* w 73) 100))
    (set! ty (idiv (* h 70) 100))
    (set! ht (min2 (idiv (* h 43) 100) (idiv w 4)))
    (if (and (< w 230) (< h 110))
        (set! ht (min2 ht (max2 20 (- ty 27))))
        #f)
    (if (and (< w 180) (< h 100))
        (set! tx (idiv (* w 68) 100))
        #f)

    ;; 太阳 / 月亮轨迹
    (if (== night 1)
        (if (< t 330)
            (set! progress (+ t 300))
            (set! progress (- t 1140)))
        (set! progress (- t 330)))
    (set! period (if (== night 1) 630 810))
    (set! center (idiv (* w 55) 100))
    (set! sx (+ center (idiv (* (- (* progress 2) period) w) (* period 30))))
    (set! radius (max2 3 (min2 (idiv w 16) (idiv h 7))))
    (set! altitude (Math.floor (/ (* (* 4.0 (* progress (- period progress))) 1000.0)
                                 (* period period))))
    (set! sy (- (- sea (idiv radius 3)) (idiv (* altitude h) 2080)))
    (if (< w 210)
        {
          (set! n (- sea (idiv radius 3)))
          (set! a (min2 (- n 3) (+ (+ (idiv h 6) radius) 12)))
          (set! sy (- n (idiv (* altitude (- n a)) 1000)))
        }
        #f)
    (set! sy (max2 sy (+ radius 3)))

    ;; 天空：垂直渐变 + 太阳光晕 + 横向压暗 + 抖动
    (set! y 0)
    (while (< y sea) {
      (set! f (idiv (* y 256) sea))
      (if (< f 158)
          {
            (set! m (idiv (* f 256) 158))
            (set! rowr (mix_ch (get_item pr 0) (get_item pr 1) m))
            (set! rowg (mix_ch (get_item pg 0) (get_item pg 1) m))
            (set! rowb (mix_ch (get_item pb 0) (get_item pb 1) m))
          }
          {
            (set! m (idiv (* (- f 158) 256) 98))
            (set! rowr (mix_ch (get_item pr 1) (get_item pr 2) m))
            (set! rowg (mix_ch (get_item pg 1) (get_item pg 2) m))
            (set! rowb (mix_ch (get_item pb 1) (get_item pb 2) m))
          })
      (set! dyst (absv (- y sy)))
      (set! idx (* y w))
      (set! prevr -1) (set! prevg -1) (set! prevb -1)
      (set! runx 0) (set! runn 0)
      (set! x 0)
      (while (< x w) {
        (set! cr rowr) (set! cg rowg) (set! cb rowb)
        (if (< x sx)
            (set! dist (- sx x))
            (set! dist (- x sx)))
        (set! dist (+ dist dyst))
        (if (< dist (* radius 4))
            {
              (set! m (- 110 (Math.floor (/ (* dist 28) radius))))
              (if (> m 0)
                  {
                    (set! uu (- 256 m))
                    (set! cr (Math.floor (/ (+ (* cr uu) (* (get_item pr 3) m)) 256.0)))
                    (set! cg (Math.floor (/ (+ (* cg uu) (* (get_item pg 3) m)) 256.0)))
                    (set! cb (Math.floor (/ (+ (* cb uu) (* (get_item pb 3) m)) 256.0)))
                  }
                  #f)
            }
            #f)
        (set! shade (get_item shad x))
        (if (> shade -3)
            {
              (set! shade (+ shade (- (get_item dith idx) 3)))
              (if (> shade 0)
                  {
                    (set! uu (- 256 shade))
                    (set! cr (Math.floor (/ (+ (* cr uu) (* 18 shade)) 256.0)))
                    (set! cg (Math.floor (/ (+ (* cg uu) (* 31 shade)) 256.0)))
                    (set! cb (Math.floor (/ (+ (* cb uu) (* 67 shade)) 256.0)))
                  }
                  #f)
            }
            #f)
        (set! r (get_item qr cr))
        (set! g (get_item qg cg))
        (set! b (get_item qr cb))
        (if (and (== r prevr) (== g prevg) (== b prevb))
            (set! runn (+ runn 1))
            {
              (if (> runn 0)
                  (Gfx.fill_rect (* runx sc) (* y sc) (* runn sc) sc prevr prevg prevb)
                  #f)
              (set! prevr r) (set! prevg g) (set! prevb b)
              (set! runx x) (set! runn 1)
            })
        (set! idx (+ idx 1))
        (set! x (+ x 1))
      })
      (if (> runn 0)
          (Gfx.fill_rect (* runx sc) (* y sc) (* runn sc) sc prevr prevg prevb)
          #f)
      (set! y (+ y 1))
    })

    ;; 星星
    (if (or (== night 1) (> t 1080) (< t 360))
        {
          (set! n (idiv w 3))
          (set! i 0)
          (while (< i n) {
            (set! x (mod (rnd_at (+ 102 i)) w))
            (set! y (mod (rnd_at (+ 1700 i)) (idiv (* sea 4) 5)))
            (set! temp (mod (rnd_at (+ i (idiv phase 6))) 160))
            (set! a (+ 90 temp))
            (set! cr (mix_ch (get_item pr 1) (get_item pr 3) a))
            (set! cg (mix_ch (get_item pg 1) (get_item pg 3) a))
            (set! cb (mix_ch (get_item pb 1) (get_item pb 3) a))
            (dot_tx x y cr cg cb)
            (if (== (mod i 17) 0)
                {
                  (fill_tx (- x 1) y 3 1 (get_item pr 2) (get_item pg 2) (get_item pb 2))
                  (fill_tx x (- y 1) 1 3 (get_item pr 3) (get_item pg 3) (get_item pb 3))
                }
                #f)
            (set! i (+ i 1))
          })
        }
        #f)

    ;; 流星
    (set! age (mod (+ phase (* 11 bay)) 83))
    (if (and (== night 1) (>= age 12) (< age 23))
        {
          (set! n (- age 12))
          (set! x (- (idiv (* w 68) 100) (idiv (* n w) 44)))
          (set! y (idiv (* sea (+ 18 (* 3 n))) 100))
          (set! tail (max2 6 (idiv w 9)))
          (set! power (* (min2 5 (min2 (+ n 1) (- 11 n))) 49))
          (set! j 0)
          (while (< j tail) {
            (set! a (idiv (* power (- tail j)) tail))
            (tint_tx (+ x j) (- y (idiv j 2)) 255 250 218 a)
            (tint_tx (+ x j) (+ (- y (idiv j 2)) 1) 136 217 255 (idiv a 2))
            (set! j (+ j 1))
          })
          (tint_tx x (+ y 1) 255 250 218 power)
        }
        #f)

    ;; 日 / 月
    (if (== night 1)
        (crescent_tx sx sy radius (idiv radius 2) (- 0 (idiv radius 3))
                     (- radius 1)
                     (get_item pr 3) (get_item pg 3) (get_item pb 3))
        (orb_tx sx sy radius
                (get_item pr 3) (get_item pg 3) (get_item pb 3)))

    ;; 风纹
    (set! i 0)
    (while (< i 16) {
      (set! x (- (mod (+ (rnd_at (+ (+ 242 i) seed)) (idiv phase 6))
                      (+ w (idiv w 3)))
                 (idiv w 5)))
      (set! y (idiv (* (+ 30 (mod (rnd_at (+ (+ i seed) 73)) 63)) sea) 100))
      (if (< x (idiv (* w 32) 100))
          #f
          {
            (set! n (+ (idiv w 20)
                       (mod (rnd_at (+ i 17)) (max2 1 (idiv w 7)))))
            (set! wr (mix_ch (get_item pr 1) (get_item pr 2) 155))
            (set! wg (mix_ch (get_item pg 1) (get_item pg 2) 155))
            (set! wb (mix_ch (get_item pb 1) (get_item pb 2) 155))
            (fill_tx x y n 1 wr wg wb)
            (fill_tx (+ x (idiv n 4)) (- y 1) (idiv n 3) 1 wr wg wb)
            (if (== (mod i 2) 1)
                {
                  (set! wr (mix_ch (get_item pr 2) (get_item pr 3) 66))
                  (set! wg (mix_ch (get_item pg 2) (get_item pg 3) 66))
                  (set! wb (mix_ch (get_item pb 2) (get_item pb 3) 66))
                  (fill_tx (- x (idiv n 3)) (+ y 2) (idiv (* n 2) 3) 1 wr wg wb)
                }
                #f)
          })
      (set! i (+ i 1))
    })

    ;; 远山与近山
    (set! x 0)
    (while (< x w) {
      (set! valley (bound (idiv (* (absv (- x center)) 340) w) 12 180))
      (set! basez (+ seed 11))
      (set! z (+ (ridge x (idiv w 8) basez)
                 (+ (idiv (ridge x (idiv w 22) (+ basez 33)) 2)
                    (idiv (ridge x 3 (+ basez 2)) 5))))
      (set! dh (idiv (* z (* h valley)) 230000))
      (fill_tx x (- sea dh) 1 dh
               (get_item pr 4) (get_item pg 4) (get_item pb 4))
      (set! near (bound (- (idiv (* (absv (- x center)) 360) w) 76) 0 128))
      (set! dh2 (idiv (* (+ (ridge x (idiv w 9) (+ basez 51))
                            (idiv (ridge x 4 (+ basez 67)) 4))
                         (* h near))
                      196000))
      (fill_tx x (- sea dh2) 1 dh2
               (get_item pr 5) (get_item pg 5) (get_item pb 5))
      (set! x (+ x 1))
    })

    ;; 海面：渐变 + 哈希反光条 + 太阳倒影
    (set! y sea)
    (while (< y h) {
      (set! f (idiv (* (- y sea) 256) (- h sea)))
      (set! m (min2 256 (idiv (* f 5) 4)))
      (set! wr (mix_ch (get_item pr 6) (get_item pr 7) m))
      (set! wg (mix_ch (get_item pg 6) (get_item pg 7) m))
      (set! wb (mix_ch (get_item pb 6) (get_item pb 7) m))
      (Gfx.fill_rect 0 (* y sc) (* w sc) sc wr wg wb)
      (set! i 0)
      (while (< i 13) {
        (set! basez (+ (+ (* y 21) i) seed))
        (set! z1 (rnd_at basez))
        (set! z2 (rnd_at (+ basez 300)))
        (set! z3 (rnd_at (+ basez 600)))
        (set! d (+ 1 (mod i 4)))
        (set! x (mod (+ z1 (Math.floor (/ phase d))) w))
        (set! n (+ 1 (mod z2 (idiv w 14))))
        (set! amount (mod z3 95))
        (if (== (mod i 4) 0)
            {
              (set! cr (mix_ch wr (get_item pr 8) amount))
              (set! cg (mix_ch wg (get_item pg 8) amount))
              (set! cb (mix_ch wb (get_item pb 8) amount))
            }
            {
              (set! cr (mix_ch wr (get_item pr 5) amount))
              (set! cg (mix_ch wg (get_item pg 5) amount))
              (set! cb (mix_ch wb (get_item pb 5) amount))
            })
        (fill_tx x y n 1 cr cg cb)
        (set! i (+ i 1))
      })
      (set! a (+ radius (idiv f 16)))
      (set! count (if (< f 155) 4 2))
      (set! j 0)
      (while (< j count) {
        (set! basez (+ 4000 (+ (* y 16) (* j 2))))
        (set! z1 (rnd_at basez))
        (set! z2 (rnd_at (+ basez 1)))
        (set! x (- (+ sx (- 0 a)) (mod z1 (* a 2))))
        (set! n (+ 1 (mod z2 a)))
        (set! amount (- (- 242 (idiv (* f 4) 5)) (* j 21)))
        (if (> amount 0)
            {
              (set! cr (mix_ch wr (get_item pr 3) amount))
              (set! cg (mix_ch wg (get_item pg 3) amount))
              (set! cb (mix_ch wb (get_item pb 3) amount))
              (fill_tx (- x (idiv n 2)) y n 1 cr cg cb)
            }
            #f)
        (set! j (+ j 1))
      })
      (set! y (+ y 1))
    })

    ;; 帆船
    (set! bx (+ (idiv (* w 37) 100) (drift (idiv phase 5) (idiv w 11))))
    (set! by (+ (+ sea (idiv h 9)) (mod (idiv phase 3) 2)))
    (fill_tx (- bx (* 5 unit)) by (* 10 unit) unit
             (get_item pr 12) (get_item pg 12) (get_item pb 12))
    (fill_tx (- bx (* 4 unit)) (+ by unit) (* 7 unit) unit
             (get_item pr 12) (get_item pg 12) (get_item pb 12))
    (fill_tx bx (- by (* 11 unit)) 1 (* 11 unit)
             (get_item pr 12) (get_item pg 12) (get_item pb 12))
    (set! i 0)
    (while (< i (* 9 unit)) {
      (if (== night 1)
          {
            (fill_tx (- bx (idiv i 2)) (+ (- by (* 10 unit)) i) (idiv i 2) 1
                     (get_item pr 2) (get_item pg 2) (get_item pb 2))
          }
          {
            (fill_tx (- bx (idiv i 2)) (+ (- by (* 10 unit)) i) (idiv i 2) 1
                     255 237 203)
          })
      (fill_tx (+ bx 1) (+ (- by (* 10 unit)) i) (idiv i 3) 1
               (get_item pr 10) (get_item pg 10) (get_item pb 10))
      (set! i (+ i 1))
    })

    ;; 海鸥
    (set! i 0)
    (while (< i 3) {
      (set! x (- (+ (idiv (* w (- 46 (* i 2))) 100)
                       (drift (idiv phase 4) 10)) 5))
      (if (== i 0)
          (set! n 42)
          (if (== i 1)
              (set! n 33)
              (set! n 55)))
      (set! y (idiv (* sea n) 100))
      (set! up (mod (+ (idiv phase 3) i) 3))
      (set! j (- 0 3))
      (while (<= j 3) {
        (set! d (absv j))
        (set! px (+ x j))
        (set! py (- y (+ (idiv (* d up) 3) (if (== d 2) 1 0))))
        (dot_tx px py (get_item pr 12) (get_item pg 12) (get_item pb 12))
        (set! j (+ j 1))
      })
      (set! i (+ i 1))
    })

    ;; 低水位时的沙洲
    (if (< level 475)
        {
          (set! depth (+ (idiv (* (- 475 level) h) 4000) 1))
          (set! x 0)
          (while (< x tx) {
            (set! y (+ (- (- h 2) (idiv (* (- (- h ty) 6) x) tx))
                       (idiv (* (ridge x (idiv w 7) 36) h) 3900)))
            (set! d (idiv (* depth (+ 110 (ridge x (idiv w 10) (+ 61 seed)))) 245))
            (fill_tx x (- y d) 1 (+ (* d 2) 1)
                     (get_item pr 8) (get_item pg 8) (get_item pb 8))
            (set! cr (mix_ch (get_item pr 10) (get_item pr 2) 92))
            (set! cg (mix_ch (get_item pg 10) (get_item pg 2) 92))
            (set! cb (mix_ch (get_item pb 10) (get_item pb 2) 92))
            (fill_tx x (+ (- y d) 1) 1 (* d 2) cr cg cb)
            (if (== (mod (rnd_at x) 4) 1)
                (fill_tx x (+ y 1) 3 1
                         (get_item pr 11) (get_item pg 11) (get_item pb 11))
                #f)
            (set! x (+ x 1))
          })
        }
        #f)

    ;; 前景陆地
    (set! base (idiv w 5))
    (set! x (- tx base))
    (while (< x w) {
      (set! a (+ (- x tx) base))
      (set! noise (+ (idiv (ridge a 5 (+ 90 seed)) 30)
                     (idiv (ridge a 13 31) 23)))
      (if (< x tx)
          (set! temp (idiv (* (* (- tx x) (- tx x)) h) (* (* base base) 6)))
          (set! temp 0))
      (set! lip (+ (+ ty temp) (idiv (* (- noise 8) h) 300)))
      (set! foot (+ (+ ty (idiv h 9)) (idiv (* noise h) 300)))
      (if (> x (- tx (idiv base 2)))
          (set! grass (idiv h 22))
          (set! grass 1))
      (fill_tx x lip 1 (- foot lip)
               (get_item pr 12) (get_item pg 12) (get_item pb 12))
      (fill_tx x lip 1 grass
               (get_item pr 9) (get_item pg 9) (get_item pb 9))
      (fill_tx x lip 1 1
               (get_item pr 10) (get_item pg 10) (get_item pb 10))
      (if (< (mod (rnd_at (idiv a 3)) 5) 3)
          (fill_tx x (+ lip grass) 1 (idiv (* (- (- foot lip) grass) 2) 3)
                   (get_item pr 11) (get_item pg 11) (get_item pb 11))
          #f)
      (if (== (mod (rnd_at a) 3) 1)
          (fill_tx x foot 3 1
                   (get_item pr 8) (get_item pg 8) (get_item pb 8))
          #f)
      (set! x (+ x 1))
    })

    ;; 松树
    (set! i 0)
    (while (< i 9) {
      (set! x (+ (+ tx (idiv (* ht 2) 3))
                 (mod (rnd_at (+ (+ i seed) 49)) (idiv w 4))))
      (set! n (+ (idiv ht 4)
                 (mod (rnd_at (+ (+ i seed) 4)) (max2 1 (idiv ht 2)))))
      (pine_tx x (+ ty 2) n)
      (set! i (+ i 1))
    })

    ;; 三个海湾的地标：0 白屿湾（小屋+灯塔）/ 1 松岬港（双屋+风车）/ 2 月牙岛（双松+亭）
    (if (== bay 1)
        {
          (house_tx (- tx (idiv ht 3)) (+ ty 2) unit lit)
          (house_tx (+ tx (idiv ht 3)) (+ ty 1) unit lit)
          (mill_tx tx (+ ty 1) ht lit phase)
        }
        (if (== bay 2)
            {
              (pine_tx (- tx (idiv ht 3)) (+ ty 2) (idiv ht 2))
              (pine_tx (+ tx (idiv ht 3)) (+ ty 1) (idiv (* ht 3) 4))
              (pavilion_tx tx (+ ty 2) ht lit)
            }
            {
              (house_tx (+ tx (idiv ht 3)) (+ ty 1) unit lit)
              (if (== night 1)
                  {
                    (set! sweep (drift phase 24))
                    (set! glow (absv (- 24 (mod phase 48))))
                    (set! lamp (- (- ty (idiv (* ht 3) 4))
                                  (idiv (max2 3 (idiv ht 9)) 2)))
                    (set! px 0)
                    (while (< px (- w tx)) {
                      (set! opening (+ 1 (idiv px 9)))
                      (set! cy (+ lamp (idiv (* px (- sweep 16)) 52)))
                      (set! j (- 0 opening))
                      (while (<= j opening) {
                        (set! temp (idiv (* (+ (* glow 4) 24) (- (- w tx) px)) (- w tx)))
                        (set! amount (idiv (* temp (- (* 2 opening) (absv j))) (* 2 opening)))
                        (tint_tx (+ tx px) (+ cy j) 255 222 148 amount)
                        (set! j (+ j 1))
                      })
                      (set! px (+ px 1))
                    })
                  }
                  #f)
              (tower_tx tx (+ ty 1) ht lit phase)
            }))

    ;; 前景礁石与浪花
    (set! i 0)
    (while (< i 18) {
      (set! z1 (rnd_at (+ (+ i 81) seed)))
      (if (not (== (mod i 3) 0))
          (set! x (mod z1 (idiv w 4)))
          (set! x (- w (mod z1 (idiv w 7)))))
      (set! z2 (rnd_at (+ (+ i 181) seed)))
      (set! y (- (- h 1) (mod (rnd_at (+ i 9)) (idiv h 9))))
      (set! d (+ 1 (mod z2 (idiv w 15))))
      (set! j (- 0 d))
      (while (<= j d) {
        (set! a (+ (idiv (* (- d (absv j)) 2) 5)
                   (mod (rnd_at (+ (+ 2000 (* i 30)) j)) 3)))
        (fill_tx (+ x j) (- y a) 1 (+ a 1)
                 (get_item pr 12) (get_item pg 12) (get_item pb 12))
        (if (> j 0)
            (fill_tx (+ x j) (- y a) 1 (idiv a 2)
                     (get_item pr 11) (get_item pg 11) (get_item pb 11))
            #f)
        (if (and (> j 0) (< j (idiv d 2)))
            (dot_tx (+ x j) (- y a)
                    (get_item pr 10) (get_item pg 10) (get_item pb 10))
            #f)
        (set! j (+ j 1))
      })
      (fill_tx (- (- x d) 2) (+ y 1) (+ d 2) 1
               (get_item pr 8) (get_item pg 8) (get_item pb 8))
      (set! i (+ i 1))
    })

    #t))

;; ---- 地点选择接口 ---------------------------------------------------------
(define bay_count (lambda () BAY_COUNT))
(define get_bay (lambda () CUR_BAY))
(define bay_name
  (lambda (n)
    (get_item BAY_NAMES (norm_bay n))))
(define set_bay
  (lambda (n)
    (set! CUR_BAY (norm_bay n))
    CUR_BAY))
(define next_bay
  (lambda ()
    (set_bay (+ CUR_BAY 1))))

;; ---- 对外接口 -------------------------------------------------------------
;; 启动时调用一次（建随机表/量化表/版面与抖动表）；从后台恢复或字号/分辨率变化时
;; 调用 relayout 重建版面表；每帧调用 render 画整幅场景。
(define setup
  (lambda ()
    {
      (init_tables)
      (layout_init)
      #t
    }))

(define relayout
  (lambda ()
    {
      (layout_init)
      #t
    }))
