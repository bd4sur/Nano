;@id=raindrop
;@title=雨滴
;@version=2026-12-07
;; ============================================================================
;; 雨滴（Raindrops）—— 灵机应用程序（纯 Scheme，无新增 C）
;;
;; 运行环境：灵机（Animac）解释器 + Nano Gfx / Math / String / System / Touch /
;;           Imu / Diag 本地库
;;
;; 画面：一块玻璃上的雨滴。每颗水珠都是一枚小凸透镜——珠内底图被放大、珠缘被
;;       压缩；左上有一道高光，右下有一道暗边；水珠会吸收水汽慢慢长大，大到一定
;;       程度就顺着重力（(Imu.gravity_*)）往下滑，滑过的地方留下一条湿痕；两颗
;;       水珠相遇会按体积合并成一颗更大的珠子。倾斜设备，整片雨珠往低处跑。
;;
;; 交互（沿用 app/glass.scm 的参数面板/底图选择/右上角退出）：
;;   · 拖动 = 擦玻璃：手指一路上的水珠被擦掉（留下干净的底图）。
;;   · 点按 = 加一滴：在触点凝出一颗新水珠。
;;   · 底部「参数」打开 6 个滑块；「底图」调用 app/lib/filepicker.scm 换壁纸；
;;     「新雨」清空重下一场。
;;
;; 算法（为什么纯 Scheme 也能 30fps）：
;;   ① 每颗水珠盖进一张 80×60 的高度场（每格 4×4 px）。珠面取**抛物面**
;;      h = H·(1 − q)，q = ((x−cx)/rx)² + ((y−cy)/ry)²；这是薄透镜的经典形状，
;;      梯度线性、边缘有限，不会像球冠那样在珠缘发散。
;;   ② 整幅折射交给宿主 (Gfx.draw_image_refract)：它按高度场梯度做逐像素
;;      双线性位移采样（与 app/ripple.scm 同一个原语）。Scheme 只维护 4800 个
;;      格子的场，不碰像素。
;;   ③ 高光/暗边是水珠级的图元：一颗珠子 1 个加色亮点 + 一圈很淡的暗边
;;      + 右下的一段重暗弧；几十颗的总开销约 1~2ms。
;;   ④ 水珠物理、合并、擦除、生灭都在 Scheme，每拍只动 30~60 个粒子。
;;
;; 成本（WASM 目标，320×240）：清 4800 格高度场 + 盖 30~60 颗珠子约 5~9ms；
;;   (Gfx.draw_image_refract) 全屏约 2~4ms；高光/暗边 1~2ms。目标 30fps。
;;   如果某台机器偏慢，第一优先级是把 GW/GH 降到 64×48（改 CELL 即可），
;;   第二优先级是减少 MAXD/TARGET 上限。
;;
;; 解释器约束（manual.md + doc/AGENTS.md，逐条遵守）：
;;   · 算术/比较恒二元；没有一元取负（写 (- 0 x)）、没有 max/min/abs；
;;   · 没有 let/list/map/append；块内 define 会被提升，循环里只 set!；
;;   · 只有 #f 是假；Math.PI 是函数；列表下标按四舍五入；
;;   · 顶层 '() 是模块级静态槽：建表一律 (cons 0 '()) 后 pop 掉哑元素；
;;   · 热路径不写 define、运行期不造字符串（诊断行与参数面板除外）。
;;
;; 诊断行（每 400ms 一条，供端到端脚本断言/测速）：
;;   [rain] n=<水珠数> ms=<本拍毫秒> p=<雨量>/<珠径>/<折射>/<重力>/<高光>/<阻尼>
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Imu)
(native Diag)

(import EX "app/lib/exit.scm")
(import FP "app/lib/filepicker.scm")

;; ---- 画布 / 底图 / 节拍 ------------------------------------------------------

(define IMG "wallpaper/wp.png")
(define SW (Gfx.width))
(define SH (Gfx.height))
(define TICK_MS 33)
(define IMG_EXTS "png,jpg,jpeg,bmp,gif,tga")

;; ---- 高度场几何 --------------------------------------------------------------
;; 80×60 格，每格 4×4 px。高度场只存"水珠有多鼓"，不是像素；折射由宿主完成。
(define CELL 4)
(define GW (Math.floor (/ SW CELL)))
(define GH (Math.floor (/ SH CELL)))
(define NCELL (* GW GH))

;; ---- 水珠上限与状态 ----------------------------------------------------------
;; MAXD 要 >= 雨量滑块上限（60），留一点余量给"合并前的一瞬"。
(define MAXD 64)
(define ND 0)                    ; 当前活跃水珠数（0..MAXD）
(define HF '())                  ; 高度场，长度 NCELL
(define DX '())                  ; 水珠 x（px）
(define DY '())                  ; 水珠 y（px）
(define DR '())                  ; 水珠半径（px）；<=0 表示死珠
(define DVX '())                 ; 水平速度（px/拍）
(define DVY '())                 ; 垂直速度（px/拍）
(define DLIFE '())               ; 剩余寿命（秒）
(define DSH '())                 ; 形状比（rx = r·dsh，ry = r/dsh；0.8~1.25）

;; ---- 参数（滑块：雨量/珠径/折射/重力/高光/阻尼）----------------------------

(define SLIDER_N 6)
(define PV '())
(define SMIN '())
(define SMAX '())
(define SSTEP '())
(define SNAME '())
(define SPREC '())
(define SEL -1)                  ; 正在拖的滑块下标；-1 = 没在拖

;; 派生参数
(define TARGET 36.0)             ; 目标水珠数
(define RSCALE 1.0)              ; 珠径倍率
(define STRENGTH 0.08)           ; 折射强度（像素 / 高度单位）
(define GRAVK 1.0)               ; 重力响应
(define SHINE 0.9)               ; 高光强度
(define DAMP 0.88)               ; 每拍速度保留（越小越黏）
(define MAXR 26.0)               ; 最大珠半径（px）
(define HSCALE 34.0)             ; 高度 = HSCALE × 平均半径

;; ---- UI / 交互状态 -----------------------------------------------------------

(define PANEL 0)                 ; 1 = 参数面板打开
(define GRAB 0)                  ; 1 = 正在擦玻璃/手势中
(define WIPE 0)                  ; 1 = 本次手势已进入"擦"模式
(define TPREV 0)                 ; 上一拍触屏电平
(define TX 0.0)                  ; 当前触点
(define TY 0.0)
(define STARTX 0.0)              ; 按下点（判断点按/拖动）
(define STARTY 0.0)
(define WIPE_R 22.0)             ; 擦除半径（px）

;; 提示条
(define MSG "")
(define MSGT 0.0)

;; 计时 / 诊断
(define FRAMES 0)
(define MS0 0)
(define MST 0)
(define TKPREV 0)
(define DMS0 0)
(define _timer 0)
(define tick_now TICK_MS)

;; ---- 小工具 -----------------------------------------------------------------

(define mx (lambda (a b) (if (> a b) a b)))
(define mn (lambda (a b) (if (< a b) a b)))
(define absf (lambda (x) (if (< x 0.0) (- 0 x) x)))
(define cl01 (lambda (x) (if (< x 0.0) 0.0 (if (> x 1.0) 1.0 x))))
(define clampg
  (lambda (v lo hi)
    (if (< v lo) lo (if (> v hi) hi v))))

;; 定小数位格式化（与 app/glass.scm 同款；Math.to_fixed 在 32 位宿主上会印出
;; 0.549999 这类尾巴，所以自己拼字符串）。
(define fmt_num
  (lambda (v prec)
    (if (== prec 0)
        (String.atom_to_string (Math.round v))
        {
          (define sc (if (== prec 1) 10.0 100.0))
          (define pad (if (== prec 1) 10.0 100.0))
          (define neg (if (< v 0.0) 1 0))
          (define av (if (== neg 1) (- 0 v) v))
          (define n (Math.round (* av sc)))
          (define ip (Math.floor (/ n sc)))
          (define fp (- n (* ip sc)))
          (String.concat (if (== neg 1) "-" "")
                         (String.concat (String.atom_to_string ip)
                                        (String.concat
                                          "."
                                          (String.slice (String.atom_to_string (+ fp pad))
                                                       1 (+ 1 prec)))))
        })))

;; 文本宽度估算（12px 字模：半角 7px / 全角 12px；只用于提示条）
(define txt_w
  (lambda (s)
    {
      (define n (String.length s))
      (define i 0)
      (define w 0)
      (while (< i n) {
        (define cp (String.charCodeAt i s))
        (set! w (+ w (if (>= cp 11904) 12 7)))
        (set! i (+ i 1))
      })
      w
    }))

;; 建一张长度 n 的浮点表：先 (cons 0 '()) 再 pop 掉哑元素，然后逐项 push。
(define make_zeros
  (lambda (n)
    {
      (define l (cons 0 '()))
      (pop l)
      (define i 0)
      (while (< i n) {
        (push l 0.0)
        (set! i (+ i 1))
      })
      l
    }))

;; ---- 参数 → 派生量 ----------------------------------------------------------

(define pv (lambda (i) (get_item PV i)))

(define apply_params
  (lambda () {
    (set! TARGET (Math.round (pv 0)))
    (set! RSCALE (pv 1))
    (set! STRENGTH (pv 2))
    (set! GRAVK (pv 3))
    (set! SHINE (pv 4))
    (set! DAMP (pv 5))
    (set! MAXR (mn 36.0 (* 26.0 RSCALE)))
  }))

;; ---- 状态初始化 -------------------------------------------------------------

(define init_state
  (lambda () {
    (set! HF (make_zeros NCELL))
    (set! DX (make_zeros MAXD))
    (set! DY (make_zeros MAXD))
    (set! DR (make_zeros MAXD))
    (set! DVX (make_zeros MAXD))
    (set! DVY (make_zeros MAXD))
    (set! DLIFE (make_zeros MAXD))
    (set! DSH (make_zeros MAXD))
    (set! ND 0)
  }))

;; ---- 水珠生成 / 清空 --------------------------------------------------------

(define spawn_drop
  (lambda (x y r)
    (if (> r MAXR) (set! r MAXR) #f)
    (if (< ND MAXD)
        {
          (set_item! DX ND x)
          (set_item! DY ND y)
          (set_item! DR ND r)
          (set_item! DVX ND 0.0)
          (set_item! DVY ND 0.0)
          (set_item! DLIFE ND (+ 10.0 (* 22.0 (Math.random))))
          (set_item! DSH ND (+ 0.80 (* 0.45 (Math.random))))
          (set! ND (+ ND 1))
        }
        #f)))

;; 清空重下一场：新珠随机分布，大小随机；目标数由「雨量」滑块决定。
(define seed_rain
  (lambda () {
    (set! ND 0)
    (define n 0)
    (define nt (Math.round TARGET))
    (while (< n nt) {
      (define x (+ 12.0 (* (- SW 24.0) (Math.random))))
      (define y (+ 12.0 (* (- SH 24.0) (Math.random))))
      ;; 二次分布：多数是小雨珠，少量大珠（rand² 让大珠稀有）
      (define r (* (+ 6.0 (* 10.0 (* (Math.random) (Math.random)))) RSCALE))
      (if (> r MAXR) (set! r MAXR) #f)
      (spawn_drop x y r)
      (set! n (+ n 1))
    })
  }))

;; ---- 高度场：清空 + 盖一颗抛物面水珠 ---------------------------------------
;; 坐标系：格 (i,j) 的中心 = ((i+0.5)·CELL, (j+0.5)·CELL)。
;; 只访问珠子包围盒内的格子；h 取 max（重叠时不叠加，避免尖峰）。
;; 所有临时量都在 lambda 体首部 define，循环里只 set!（解释器约束）。

(define stamp_drop
  (lambda (cx cy rx ry amp)
    (define i0 0)
    (define i1 0)
    (define j0 0)
    (define j1 0)
    (define invx 0.0)
    (define invy 0.0)
    (define du 0.0)
    (define j 0)
    (define i 0)
    (define cyc 0.0)
    (define v 0.0)
    (define v2 0.0)
    (define u 0.0)
    (define q 0.0)
    (define h 0.0)
    (define idx 0)

    (set! i0 (Math.floor (/ (- cx rx) CELL)))
    (set! i1 (Math.floor (/ (+ cx rx) CELL)))
    (set! j0 (Math.floor (/ (- cy ry) CELL)))
    (set! j1 (Math.floor (/ (+ cy ry) CELL)))
    (if (< i0 0) (set! i0 0) #f)
    (if (< j0 0) (set! j0 0) #f)
    (if (> i1 (- GW 1)) (set! i1 (- GW 1)) #f)
    (if (> j1 (- GH 1)) (set! j1 (- GH 1)) #f)

    (if (and (<= i0 i1) (<= j0 j1))
        {
          (set! invx (/ 1.0 rx))
          (set! invy (/ 1.0 ry))
          (set! du (* CELL invx))
          (set! j j0)
          (while (<= j j1) {
            (set! cyc (* (+ j 0.5) CELL))
            (set! v (* (- cyc cy) invy))
            (set! v2 (* v v))
            (set! i i0)
            (set! u (* (- (* (+ i 0.5) CELL) cx) invx))
            (while (<= i i1) {
              (set! q (+ (* u u) v2))
              (if (<= q 1.0)
                  {
                    (set! h (* amp (- 1.0 q)))
                    (set! idx (+ (* j GW) i))
                    (if (> h (get_item HF idx))
                        (set_item! HF idx h)
                        #f)
                  }
                  #f)
              (set! u (+ u du))
              (set! i (+ i 1))
            })
            (set! j (+ j 1))
          })
        }
        #f)))

(define clear_hf
  (lambda ()
    (define i 0)
    (while (< i NCELL) {
      (set_item! HF i 0.0)
      (set! i (+ i 1))
    })))

;; 用当前水珠重建整张高度场。移动快的水珠被拉成竖椭圆，并在身后留一小段湿痕。
(define rebuild_hf
  (lambda ()
    (define i 0)
    (define r 0.0)
    (define x 0.0)
    (define y 0.0)
    (define vx 0.0)
    (define vy 0.0)
    (define sp 0.0)
    (define st 0.0)
    (define dsh 1.0)
    (define rx 0.0)
    (define ry 0.0)
    (define amp 0.0)
    (clear_hf)
    (while (< i ND) {
      (set! r (get_item DR i))
      (if (> r 0.0)
          {
            (set! x (get_item DX i))
            (set! y (get_item DY i))
            (set! vx (get_item DVX i))
            (set! vy (get_item DVY i))
            (set! sp (Math.sqrt (+ (* vx vx) (* vy vy))))
            (set! st (mn 1.2 (* 0.35 sp)))
            (set! dsh (get_item DSH i))
            (set! rx (* (* r dsh) (- 1.0 (* 0.25 st))))
            (set! ry (* (/ r dsh) (+ 1.0 (* 0.55 st))))
            (set! amp (* HSCALE (* 0.5 (+ rx ry))))
            (stamp_drop x y rx ry amp)
            (if (> sp 0.35)
                (stamp_drop x (- y (* ry 0.75)) (* rx 0.45) (* ry 0.55) (* amp 0.18))
                #f)
          }
          #f)
      (set! i (+ i 1))
    })))

;; ---- 水珠物理：生长 / 重力滑落 / 边界 / 合并 / 生灭 ------------------------

(define compact_drops
  (lambda ()
    (define i 0)
    (define n 0)
    (while (< i ND) {
      (if (> (get_item DR i) 0.0)
          {
            (if (not (== i n))
                {
                  (set_item! DX n (get_item DX i))
                  (set_item! DY n (get_item DY i))
                  (set_item! DR n (get_item DR i))
                  (set_item! DVX n (get_item DVX i))
                  (set_item! DVY n (get_item DVY i))
                  (set_item! DLIFE n (get_item DLIFE i))
                  (set_item! DSH n (get_item DSH i))
                }
                #f)
            (set! n (+ n 1))
          }
          #f)
      (set! i (+ i 1))
    })
    (set! ND n)))

;; 两两合并：距离 < 0.72·(ri+rj) 时按体积合并到 i，j 标记死亡。
;; 30~60 颗的 O(n²) 最多 1770 次距离判定，完全可接受。
(define merge_drops
  (lambda ()
    (define i 0)
    (define j 0)
    (define ri 0.0)
    (define rj 0.0)
    (define xi 0.0)
    (define yi 0.0)
    (define xj 0.0)
    (define yj 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (define lim 0.0)
    (define ri2 0.0)
    (define rj2 0.0)
    (define rt 0.0)
    (define w 0.0)
    (define dshm 1.0)
    (while (< i ND) {
      (set! ri (get_item DR i))
      (if (> ri 0.0)
          {
            (set! xi (get_item DX i))
            (set! yi (get_item DY i))
            (set! j (+ i 1))
            (while (< j ND) {
              (set! rj (get_item DR j))
              (if (> rj 0.0)
                  {
                    (set! xj (get_item DX j))
                    (set! yj (get_item DY j))
                    (set! dx (- xi xj))
                    (set! dy (- yi yj))
                    (set! lim (* 0.72 (+ ri rj)))
                    (if (< (+ (* dx dx) (* dy dy)) (* lim lim))
                        {
                          (set! ri2 (* ri ri))
                          (set! rj2 (* rj rj))
                          (set! rt (Math.sqrt (+ ri2 rj2)))
                          (if (> rt MAXR) (set! rt MAXR) #f)
                          (set! w (+ ri2 rj2))
                          (set! xi (/ (+ (* xi ri2) (* xj rj2)) w))
                          (set! yi (/ (+ (* yi ri2) (* yj rj2)) w))
                          (set_item! DX i xi)
                          (set_item! DY i yi)
                          (set_item! DR i rt)
                          (set_item! DVX i (/ (+ (* (get_item DVX i) ri2)
                                                 (* (get_item DVX j) rj2)) w))
                          (set_item! DVY i (/ (+ (* (get_item DVY i) ri2)
                                                 (* (get_item DVY j) rj2)) w))
                          (set_item! DLIFE i (mx (get_item DLIFE i) (get_item DLIFE j)))
                          (set! dshm (/ (+ (get_item DSH i) (get_item DSH j)) 2.0))
                          (set_item! DSH i dshm)
                          (set_item! DR j -1.0)
                          (set! ri rt)
                        }
                        #f)
                  }
                  #f)
              (set! j (+ j 1))
            })
          }
          #f)
      (set! i (+ i 1))
    })))

(define step_drops
  (lambda (dt)
    (define dtf (* dt 30.0))
    (define gx (Imu.gravity_x))
    (define gy (Imu.gravity_y))
    (define i 0)
    (define r 0.0)
    (define x 0.0)
    (define y 0.0)
    (define vx 0.0)
    (define vy 0.0)
    (define life 0.0)
    (define sf 0.0)
    (define ax 0.0)
    (define ay 0.0)
    (while (< i ND) {
      (set! r (get_item DR i))
      (if (> r 0.0)
          {
            (set! x (get_item DX i))
            (set! y (get_item DY i))
            (set! vx (get_item DVX i))
            (set! vy (get_item DVY i))
            (set! life (- (get_item DLIFE i) dt))

            ;; 吸收水汽慢慢长大；越接近上限越慢
            (if (< r MAXR)
                (set! r (+ r (* 0.35 (* dt (- 1.0 (/ r MAXR))))))
                #f)

            ;; 小珠黏住，大珠才滑：半径 14px 左右达到满重力响应
            (set! sf (cl01 (/ r 14.0)))
            (set! ax (* (* gx 0.020) (* GRAVK (* sf dtf))))
            (set! ay (* (* gy 0.020) (* GRAVK (* sf dtf))))
            (set! vx (+ (* vx DAMP) ax))
            (set! vy (+ (* vy DAMP) ay))

            ;; 一点横向抖动，避免所有珠子笔直下落
            (if (> r 8.0)
                (set! vx (+ vx (* (* (- (Math.random) 0.5) 0.06) dtf)))
                #f)

            (if (< r 7.5)
                {
                  (set! vx 0.0)
                  (set! vy 0.0)
                }
                #f)

            (set! x (+ x (* vx dtf)))
            (set! y (+ y (* vy dtf)))

            ;; 左右边界：轻弹；底边：算"流出玻璃"，直接消失
            (if (< x r)
                {
                  (set! x r)
                  (set! vx (- 0 (* vx 0.35)))
                }
                #f)
            (if (> x (- SW r))
                {
                  (set! x (- SW r))
                  (set! vx (- 0 (* vx 0.35)))
                }
                #f)
            (if (< y r)
                {
                  (set! y r)
                  (set! vy (- 0 (* vy 0.35)))
                }
                #f)

            (if (or (<= life 0.0)
                    (> r MAXR)
                    (> y (- SH (+ r 5.0))))
                (set! r -1.0)
                #f)

            (set_item! DX i x)
            (set_item! DY i y)
            (set_item! DR i r)
            (set_item! DVX i vx)
            (set_item! DVY i vy)
            (set_item! DLIFE i life)

            ;; 用户把「雨量」调低后，多余的小珠慢慢蒸发
            (if (and (> ND TARGET) (< r 12.0) (< (Math.random) 0.002))
                (set_item! DR i -1.0)
                #f)
          }
          #f)
      (set! i (+ i 1))
    })
    (merge_drops)
    (compact_drops)
    ;; 雨量不足时补水：缺口越大补得越快（调整滑块后 1~2 秒内见效）
    (if (and (< ND TARGET)
             (< (Math.random) (* dtf (+ 0.08 (* 0.02 (- TARGET ND))))))
        (spawn_drop (+ 12.0 (* (- SW 24.0) (Math.random)))
                    (+ 12.0 (* (- SH 24.0) (Math.random)))
                    (* (+ 6.0 (* 10.0 (* (Math.random) (Math.random)))) RSCALE))
        #f)
  ))

;; ---- 擦玻璃 / 点按加水珠 ----------------------------------------------------

(define wipe_at
  (lambda (px py)
    (define i 0)
    (define r 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (define lim 0.0)
    (while (< i ND) {
      (set! r (get_item DR i))
      (if (> r 0.0)
          {
            (set! dx (- (get_item DX i) px))
            (set! dy (- (get_item DY i) py))
            (set! lim (+ WIPE_R r))
            (if (< (+ (* dx dx) (* dy dy)) (* lim lim))
                (set_item! DR i -1.0)
                #f)
          }
          #f)
      (set! i (+ i 1))
    })
    (compact_drops)))

;; ---- 画水珠高光：加色亮点 + 上亮下暗两段弧 --------------------------------

;; 画一段椭圆弧（抗锯齿线，mode >= 4 = 定值 alpha）。seg 段折线足够圆。
(define draw_arc
  (lambda (cx cy rx ry a0 a1 seg red green blue alpha)
    (define step (/ (- a1 a0) seg))
    (define i 0)
    (define a a0)
    (define b (+ a0 step))
    (define x1 0.0)
    (define y1 0.0)
    (define x2 0.0)
    (define y2 0.0)
    (while (< i seg) {
      (set! x1 (+ cx (* rx (Math.cos a))))
      (set! y1 (+ cy (* ry (Math.sin a))))
      (set! x2 (+ cx (* rx (Math.cos b))))
      (set! y2 (+ cy (* ry (Math.sin b))))
      (Gfx.draw_line_aa_mode x1 y1 x2 y2 1.0 red green blue alpha)
      (set! a b)
      (set! b (+ b step))
      (set! i (+ i 1))
    })))

(define draw_highlights
  (lambda ()
    (define i 0)
    (define r 0.0)
    (define x 0.0)
    (define y 0.0)
    (define dsh 1.0)
    (define rx 0.0)
    (define ry 0.0)
    (define rad 0.0)
    (define cr 0.0)
    (define cg 0.0)
    (define cb 0.0)
    (define a_ring 0)
    (define a_dk 0)
    (while (< i ND) {
      (set! r (get_item DR i))
      (if (> r 4.0)
          {
            (set! x (get_item DX i))
            (set! y (get_item DY i))
            (set! dsh (get_item DSH i))
            (set! rx (* r dsh))
            (set! ry (/ r dsh))
            (set! rad (mx 1.0 (* r 0.11)))
            (set! cr (mn 240.0 (* 240.0 SHINE)))
            (set! cg cr)
            (set! cb cr)

            ;; 先把暗边画在底下：整圈很淡（定义珠缘），右下再重一点（体积感）。
            ;; 暗边是雨珠在亮天空前“看得见”的关键；只画高光会像肥皂泡。
            (set! a_ring (clampg (Math.round (* 24.0 SHINE)) 0.0 80.0))
            (if (and (> a_ring 0.0) (> r 10.0))
                (draw_arc x y (* rx 0.92) (* ry 0.92) 0.0 6.283 8 8 12 18 a_ring)
                #f)
            (set! a_dk (clampg (Math.round (* 40.0 SHINE)) 0.0 120.0))
            (if (and (> a_dk 0.0) (> r 8.0))
                (draw_arc x y (* rx 0.90) (* ry 0.90) 0.35 1.92 3 0 0 0 a_dk)
                #f)

            ;; 左上高光点（加色）+ 很小的柔光晕。**不要画整圈亮弧**：
            ;; 那会让水珠看起来像肥皂泡；真实雨珠只有一点镜面反射。
            (Gfx.fill_dot_aa (- x (* rx 0.30)) (- y (* ry 0.34)) rad cr cg cb)
            (Gfx.fill_glow_aa (- x (* rx 0.30)) (- y (* ry 0.34))
                              (* rad 2.2) 255 255 255 (* 0.14 SHINE))
          }
          #f)
      (set! i (+ i 1))
    })))

;; ---- 画布 -------------------------------------------------------------------

(define draw_title
  (lambda () {
    (Gfx.set_font 2)
    (Gfx.draw_text "雨滴" 6 3 235 240 250)
    (Gfx.set_font 1)
  }))

(define draw
  (lambda () {
    ;; 整幅折射一次完成；失败（图坏了）就退回普通底图，界面仍然可操作。
    (if (Gfx.draw_image_refract IMG 0 0 SW SH GW GH HF STRENGTH)
        #t
        (Gfx.draw_image IMG 0 0 SW SH))
    (draw_highlights)
    (draw_title)
    (if (== PANEL 1) (draw_panel) (draw_buttons))
    (draw_msg)
  }))

;; ---- 底部按钮条（参数 / 底图 / 新雨）---------------------------------------

(define BTN_N 3)
(define BTN_GAP 4)
(define BTN_MX 4)
(define BTN_MY 5)
(define BTN_FONT 1)
(define FI (Gfx.font_info BTN_FONT))
(define BTN_LH (if (null? FI) 15.0 (get_item FI 2)))
(define BTN_FA (if (null? FI) 12.0 (get_item FI 1)))
(define BTN_H (+ BTN_LH 4.0))
(define BTN_Y (- SH (+ BTN_H BTN_MY)))
(define BTN_W
  (mn (+ (* 2.0 BTN_FA) 22.0)
      (Math.floor (/ (- SW (+ (* 2.0 BTN_MX) (* BTN_GAP (- BTN_N 1)))) BTN_N))))
(define BTN_CY (+ BTN_Y (* BTN_H 0.5)))
(define BTN_TY -1.0)
(define MSG_Y (- BTN_Y 26.0))

(define btn_x (lambda (i) (+ BTN_MX (* i (+ BTN_W BTN_GAP)))))

(define btn_label
  (lambda (i)
    (if (== i 0) "参数" (if (== i 1) "底图" "新雨"))))

(define hit_button
  (lambda (tx ty)
    (if (or (< ty BTN_Y) (>= ty (+ BTN_Y BTN_H)))
        -1
        {
          (define i 0)
          (define hit -1)
          (while (< i BTN_N) {
            (if (and (>= tx (btn_x i)) (< tx (+ (btn_x i) BTN_W))) (set! hit i) #f)
            (set! i (+ i 1))
          })
          hit
        })))

(define draw_buttons
  (lambda () {
    (define i 0)
    (while (< i BTN_N) {
      (Gfx.rounded_rect (btn_x i) BTN_Y BTN_W BTN_H 6 6 6 6 0 0 0 120)
      (Gfx.draw_text_centered BTN_FONT (btn_label i)
                              (Math.round (+ (btn_x i) (* BTN_W 0.5)))
                              (Math.round (+ BTN_CY BTN_TY))
                              235 240 248 1)
      (set! i (+ i 1))
    })
  }))

;; ---- 参数面板（6 个滑块）----------------------------------------------------

(define PANEL_Y 112)
(define ROW_Y0 130)
(define ROW_H 15)
(define TX0 84.0)
(define TX1 236.0)

(define draw_slider
  (lambda (i y)
    {
      (define v (pv i))
      (define lo (get_item SMIN i))
      (define hi (get_item SMAX i))
      (define f (cl01 (/ (- v lo) (- hi lo))))
      (define kx (+ TX0 (* f (- TX1 TX0))))
      (Gfx.draw_text (get_item SNAME i) 8 (+ y 1) 210 216 226)
      (Gfx.draw_line TX0 (+ y 8) TX1 (+ y 8) 76 82 96)
      (Gfx.draw_line TX0 (+ y 8) kx (+ y 8) 118 176 236)
      (Gfx.fill_dot_aa_mode kx (+ y 8) 4.0 226 236 250 255)
      (Gfx.draw_text (fmt_num v (get_item SPREC i)) 244 (+ y 1) 226 232 244)
    }))

(define draw_panel
  (lambda () {
    (Gfx.rounded_rect 0 PANEL_Y SW (- SH PANEL_Y) 8 8 0 0 12 14 18 226)
    (Gfx.draw_text "雨滴 · 参数" 8 (+ PANEL_Y 2) 150 196 240)
    (Gfx.rounded_rect 268 (+ PANEL_Y 1) 46 15 4 4 4 4 60 62 74 255)
    (Gfx.draw_text "收起" 277 (+ PANEL_Y 2) 225 228 235)
    (define i 0)
    (while (< i SLIDER_N) {
      (draw_slider i (+ ROW_Y0 (* i ROW_H)))
      (set! i (+ i 1))
    })
  }))

;; 滑块 x → 值（按 step 量化）
(define slider_set
  (lambda (i tx)
    {
      (define lo (get_item SMIN i))
      (define hi (get_item SMAX i))
      (define st (get_item SSTEP i))
      (define f (cl01 (/ (- tx TX0) (- TX1 TX0))))
      (define v (+ lo (* f (- hi lo))))
      (define q (* st (Math.round (/ v st))))
      (if (< q lo) (set! q lo) #f)
      (if (> q hi) (set! q hi) #f)
      (if (not (== q (pv i)))
          {
            (set_item! PV i q)
            (apply_params)
          }
          #f)
    }))

;; 滑块行命中（面板内）
(define row_of
  (lambda (y)
    (if (< y (- ROW_Y0 2))
        -1
        {
          (define i (Math.floor (/ (- y ROW_Y0) ROW_H)))
          (if (and (>= i 0) (< i SLIDER_N)) i -1)
        })))

;; ---- 提示条 -----------------------------------------------------------------

(define draw_msg
  (lambda ()
    (if (and (> MSGT 0.0) (< (Diag.ms) MSGT))
        {
          (define w (+ 8 (txt_w MSG)))
          (define bw (if (> w SW) (- SW 4) w))
          (define bx (/ (- SW bw) 2))
          (Gfx.rounded_rect bx MSG_Y bw 17 5 5 5 5 0 0 0 200)
          (Gfx.draw_text MSG (+ bx 5) (+ MSG_Y 3) 235 240 250)
        }
        #f)))

;; ---- 底图选择（复用 app/lib/filepicker.scm）--------------------------------

(define dir_of
  (lambda (p) {
    (define n (String.length p))
    (define i (- n 1))
    (define k -1)
    (while (>= i 0) {
      (if (== (String.charCodeAt i p) 47)
          { (set! k i) break }
          #f)
      (set! i (- i 1))
    })
    (if (== k 0) "/" (if (< k 0) "." (String.slice p 0 k)))
  }))

(define start_picker
  (lambda () {
    (set! PANEL 0)
    (set! SEL -1)
    (set! GRAB 0)
    (set! WIPE 0)
    (FP.start_at "选择底图" IMG_EXTS (dir_of IMG))
    (set_tick (FP.tick_ms))
  }))

;; 选中一张图：只校验能否解码；雨滴场保留，底图立刻换掉。
(define set_base_image
  (lambda (p) {
    (if (null? (Gfx.image_size p))
        {
          (set! MSG (String.concat "无法解码：" p))
          (set! MSGT (+ (Diag.ms) 2200))
        }
        {
          (set! IMG p)
          (set! MSG (String.concat "底图已换为 " p))
          (set! MSGT (+ (Diag.ms) 1600))
        })
  }))

;; 选择器收尾：触屏状态重新同步，并取走残留边沿。
(define after_picker
  (lambda () {
    (Touch.take_press)
    (Touch.take_release)
    (set! TPREV (if (Touch.is_pressed) 1 0))
    (set! SEL -1)
    (set! GRAB 0)
    (set! WIPE 0)
  }))

;; 选择器每拍：0 进行中 / 1 已选中 / 2 已取消
(define tick_picker
  (lambda () {
    (define r (FP.step))
    (if (== r 1)
        {
          (define picked (FP.result))
          (FP.reset)
          (set_tick TICK_MS)
          (set_base_image picked)
          (after_picker)
        }
        #f)
    (if (== r 2)
        {
          (FP.reset)
          (set_tick TICK_MS)
          (after_picker)
        }
        #f)
  }))

;; ---- 触屏：面板 / 按钮 / 擦玻璃 / 点按加水珠 --------------------------------

(define handle_touch
  (lambda () {
    (define tx (Touch.x))
    (define ty (Touch.y))
    (define lvl (Touch.is_pressed))
    (define pe (Touch.take_press))
    (define re (Touch.take_release))
    (define press_edge (or pe (and lvl (== TPREV 0))))
    (define release_edge (or re (and (not lvl) (== TPREV 1))))
    (define dx 0.0)
    (define dy 0.0)
    (if press_edge { (set! TX tx) (set! TY ty) } #f)

    ;; ---- 按下沿 ----
    (if press_edge
        (if (== PANEL 1)
            (if (>= ty PANEL_Y)
                (if (and (>= tx 268) (< tx 314) (< ty (+ PANEL_Y 18)))
                    { (set! PANEL 0) (set! SEL -1) }
                    {
                      (set! SEL (row_of ty))
                      (if (>= SEL 0) (slider_set SEL tx) #f)
                    })
                { (set! PANEL 0) (set! SEL -1) })
            { (define bi (hit_button tx ty))
              (if (== bi 0)
                  {
                    (set! PANEL 1)
                    (set! SEL -1)
                    (set! GRAB 0)
                  }
                  #f)
              (if (== bi 1)
                  {
                    (set! PANEL 0)
                    (set! SEL -1)
                    (set! GRAB 0)
                    (start_picker)
                  }
                  #f)
              (if (== bi 2)
                  {
                    (set! PANEL 0)
                    (set! SEL -1)
                    (set! GRAB 0)
                    (seed_rain)
                    (set! MSG "新雨")
                    (set! MSGT (+ (Diag.ms) 900))
                  }
                  #f)
              (if (== bi -1)
                  {
                    (set! GRAB 1)
                    (set! WIPE 0)
                    (set! STARTX tx)
                    (set! STARTY ty)
                    (set! TX tx)
                    (set! TY ty)
                  }
                  #f) })
        #f)

    ;; ---- 按住：拖滑块 / 擦拭 ----
    (if lvl
        (if (>= SEL 0)
            (slider_set SEL tx)
            (if (== GRAB 1)
                {
                  (set! TX tx)
                  (set! TY ty)
                  (set! dx (- tx STARTX))
                  (set! dy (- ty STARTY))
                  (if (> (+ (* dx dx) (* dy dy)) 36.0)
                      (set! WIPE 1)
                      #f)
                  (if (== WIPE 1)
                      (wipe_at tx ty)
                      #f)
                }
                #f))
        #f)

    ;; ---- 松开沿：没擦过 = 点按，加水珠 ----
    (if release_edge
        {
          (if (and (== GRAB 1) (== WIPE 0))
              (spawn_drop tx ty
                          (* (mn MAXR (+ 6.0 (* 10.0 (Math.random)))) RSCALE))
              #f)
          (set! GRAB 0)
          (set! WIPE 0)
          (set! SEL -1)
          (set! TPREV 0)
        }
        (set! TPREV (if lvl 1 0)))
  }))

;; ---- 节拍 -------------------------------------------------------------------

;; 常规 33ms；文件选择器活动期间 16ms。一个定时器、两套周期。
(define on_tick
  (lambda ()
    (if (FP.active)
        (tick_picker)
        (tick))))

(define set_tick
  (lambda (ms)
    (if (== ms tick_now)
        #f
        {
          (System.clear_interval _timer)
          (set! _timer (System.set_interval ms on_tick))
          (set! tick_now ms)
        })))

(define tick
  (lambda () {
    (set! MS0 (Diag.ms))
    (define dnow (Diag.ms))
    (define dt (mx 0.001 (mn 0.08 (* 0.001 (- dnow TKPREV)))))
    (set! TKPREV dnow)

    (EX.check)
    (handle_touch)

    ;; 提示条到点：清掉；下一拍重绘时自然擦掉
    (if (and (> MSGT 0.0) (> (Diag.ms) MSGT))
        (set! MSGT 0.0)
        #f)

    (step_drops dt)
    (rebuild_hf)
    (draw)
    (EX.draw_button)
    (Gfx.refresh)

    (set! MST (- (Diag.ms) MS0))
    (set! FRAMES (+ FRAMES 1))
    (if (> (- (Diag.ms) DMS0) 400)
        {
          (set! DMS0 (Diag.ms))
          (display "[rain] n=") (display ND)
          (display " ms=") (display MST)
          (display " p=") (display (Math.round (pv 0)))
          (display "/") (display (fmt_num (pv 1) 2))
          (display "/") (display (fmt_num (pv 2) 3))
          (display "/") (display (fmt_num (pv 3) 2))
          (display "/") (display (fmt_num (pv 4) 2))
          (display "/") (display (fmt_num (pv 5) 2))
          (newline)
        }
        #f)
  }))

;; ---- 底图读不到时的错误画面 -------------------------------------------------

(define draw_error
  (lambda () {
    (Gfx.clear)
    (Gfx.set_font 2)
    (Gfx.draw_text "雨滴" 6 2 255 255 255)
    (Gfx.set_font 1)
    (Gfx.draw_text (String.concat "读取 " (String.concat IMG " 失败")) 6 100 255 80 80)
    (Gfx.draw_text "请将图片放入资源根目录" 6 120 180 180 180)
    (Gfx.draw_text "A返回" 6 220 180 180 180)
    (EX.draw_button)
    (Gfx.refresh)
  }))

(define error_tick
  (lambda () {
    (EX.check)
    (draw_error)
  }))

;; ---- 启动 -------------------------------------------------------------------

(define sliders_init
  (lambda () {
    (define lo (cons 0 '()))
    (define hi (cons 0 '()))
    (define st (cons 0 '()))
    (define nm (cons 0 '()))
    (define pr (cons 0 '()))
    (define vv (cons 0 '()))
    (pop lo) (pop hi) (pop st) (pop nm) (pop pr) (pop vv)
    ;;        雨量             珠径             折射             重力             高光             阻尼
    (push lo 0.0)   (push hi 60.0) (push st 2.0)   (push nm "雨量") (push pr 0.0) (push vv 36.0)
    (push lo 0.55)  (push hi 1.8)  (push st 0.05)  (push nm "珠径") (push pr 2.0) (push vv 1.0)
    (push lo 0.01)  (push hi 0.22) (push st 0.005) (push nm "折射") (push pr 3.0) (push vv 0.08)
    (push lo 0.0)   (push hi 2.5)  (push st 0.05)  (push nm "重力") (push pr 2.0) (push vv 1.0)
    (push lo 0.0)   (push hi 1.5)  (push st 0.05)  (push nm "高光") (push pr 2.0) (push vv 0.9)
    (push lo 0.75)  (push hi 0.97) (push st 0.01)  (push nm "阻尼") (push pr 2.0) (push vv 0.88)
    (set! SMIN lo) (set! SMAX hi) (set! SSTEP st) (set! SNAME nm) (set! SPREC pr) (set! PV vv)
  }))

(EX.install)

(if (null? (Gfx.image_size IMG))
    {
      (draw_error)
      (set! tick_now 200)
      (set! _timer (System.set_interval 200 error_tick))
    }
    {
      (sliders_init)
      (apply_params)
      (init_state)
      (seed_rain)
      (rebuild_hf)
      (draw)
      (EX.draw_button)
      (Gfx.refresh)
      (set! TKPREV (Diag.ms))
      (set! DMS0 (Diag.ms))
      (set! tick_now TICK_MS)
      (set! _timer (System.set_interval TICK_MS on_tick))
    })
