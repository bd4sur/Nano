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
;; **任意分辨率 / 任意字号**（2026-12-17 改造）：原实现按 320x240 固定分辨率 +
;;   固定 12px/16px 字模写死全部几何与物理尺度。现在以 320x240 为设计基准，由
;;   「现测画布尺寸 + 宿主语义字号」在 layout_init 现算全部屏幕几何：
;;   · 顶栏（标题 + 右上角「退出」）与底栏（底部按钮）布局高度都 = round(1.6 ×
;;     中号行高)（下限容下墨高与退出按钮），栏内文字按墨迹盒、按钮按矩形垂直居中；
;;     右上角「退出」经 (EX.set_bar_h 栏高) 与顶栏中线对齐；
;;   · 参数面板页眉同高；6 行滑块行高 = 中号行高；轨道 x 按 320 基准屏宽比例；
;;   · 水珠/擦除/生成/速度/高度场格子按 SC=min(W/320,H/240) 等比缩放，雨量仍按
;;     颗数计（相对覆盖率不变），高度场格数仍约 80×60（960x720 仍 80×60）；
;;   · 文字一律 (Gfx.draw_text_px PM/PL) 显式字号 + text_width_px 实测；极端字号下
;;     layout_init 逐 px 收小有效 PM（下限 8）。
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
(define TICK_MS 33)
(define IMG_EXTS "png,jpg,jpeg,bmp,gif,tga")

;; ---- 设计基准 / 版面与画布比例 ------------------------------------------------
;; 设计基准 320×240（中号 12px / 行高 15 / 墨高 11）。layout_init 每次启动/恢复现算。
(define DW 320.0)
(define DH 240.0)
(define SW 320)                  ; 画布宽（px）
(define SH 240)                  ; 画布高（px）
(define SX 1.0)                  ; SW / 320
(define SY 1.0)                  ; SH / 240
(define SC 1.0)                  ; min(SX, SY)：水珠/高度场等视觉比例
(define KS 1.0)                  ; PM / 12（字号比例）
(define K 1.0)                   ; min(max(SC, KS), SY)：控件厚度/边距比例
(define PMW 12)                  ; 宿主语义中号字号
(define PM 12)                   ; 有效中号字号（极端字号下逐 px 收小，下限 8）
(define PLW 16)                  ; 宿主语义大号字号（标题）
(define PL 16)                   ; 有效大号字号（按顶栏高/可用宽收小）
(define LHM 15)                  ; 中号行高（现问宿主）
(define INKM 11)                 ; 中号墨高（「中」基线上高 + 下深）
(define INKL 13)                 ; 大号墨高（标题居中用）

;; 版面（初值 = 320×240 基准；layout_calc 按画布/字号现算）
(define BAR_H 24)                ; 顶栏 / 底栏 / 面板页眉高 = round(1.6 × LHM)
(define TOP_H 24)                ; 顶栏布局高
(define BOT_H 24)                ; 底栏布局高
(define BOT_Y 216)               ; 底栏布局上沿（贴屏底）
(define TITLE_X 6)               ; 顶栏标题左缘
(define TITLE_TY 6)              ; 顶栏标题墨迹顶（按墨迹盒居中）
(define TITLE_TW 32)             ; 顶栏标题实测宽（诊断用）
(define BTN_N 3)                 ; 底部按钮数（参数 / 底图 / 新雨）
(define BTN_GAP 4)               ; 按钮间距
(define BTN_MX 4)                ; 左边距
(define BTN_PAD 11)              ; 按钮标签左右留白
(define BTN_LBL_MAX 24)          ; 最长按钮标签实测宽
(define BTN_W 46)                ; 按钮宽
(define BTN_H 19)                ; 按钮高
(define BTN_Y 217)               ; 按钮上沿（底栏内垂直居中）
(define MSG_PADX 5)              ; 提示文字左留白
(define MSG_EXTRA 8)             ; 提示条左右内边距合计
(define MSG_PADY 3)              ; 提示条上下留白
(define MSG_H 17)                ; 提示条高
(define MSG_Y 188)               ; 提示条上沿（底栏上沿 − 26 设计 px）
(define PANEL_Y 113)             ; 参数面板上沿
(define PANEL_H 127)             ; 参数面板高
(define PANEL_PAD_B 5)           ; 面板底部留白
(define ROW_Y0 139)              ; 首个滑块行上沿
(define ROW_H 16)                ; 滑块行高
(define TX0 84)                  ; 滑轨左端
(define TX1 236)                 ; 滑轨右端
(define VALUE_X 244)             ; 数值文字左端
(define LABEL_X 8)               ; 滑块标签左端
(define TITLE_PANEL_X 8)         ; 面板标题左端
(define KNOB_R 4.0)              ; 滑块旋钮半径
(define TRACK_TH 1)              ; 滑轨线宽
(define COL_X 268)               ; 「收起」按钮矩形
(define COL_Y 118)
(define COL_W 46)
(define COL_H 16)
(define COL_PAD 11)              ; 「收起」标签左右留白
(define DRAG_T2 36.0)            ; 点按/擦拭位移阈值平方（u(6)^2）

;; ---- 高度场几何 --------------------------------------------------------------
;; 高度场只存"水珠有多鼓"，不是像素；折射由宿主完成。CELL 随 SC 等比缩放，
;; 标准五档下格数约 80×60（480×480 为 80×80）。
(define CELL 4)
(define GW 80)
(define GH 60)
(define NCELL 4800)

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

;; ---- 版面工具：设计 px 缩放 / 字模度量 / 文本宽 / 墨迹垂直居中 / 裁剪 --------
(define rnd (lambda (x) (Math.round x)))
;; 设计 px → 屏幕 px：厚度/边距/圆角按 K 缩放（0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (mx 1 (rnd (* n K))))))
;; 文本像素宽度：交给宿主按当前有效字号实测（不再按 12px 等宽字模估算）
(define tw (lambda (s) (Gfx.text_width_px PM s)))
(define line_h_of
  (lambda (px fb)
    {
      (define fi (Gfx.font_info_px px))
      (if (list? fi) (mx 1 (rnd (get_item fi 2))) fb)
    }))
(define ink_h_of
  (lambda (px fb)
    {
      (define gm (Gfx.glyph_metrics (+ 512 px) 20013))   ; U+4E2D「中」
      (if (list? gm) (mx 1 (rnd (+ (get_item gm 1) (get_item gm 2)))) fb)
    }))
(define metrics
  (lambda ()
    {
      (set! LHM (line_h_of PM 15))
      (set! INKM (ink_h_of PM 11))
    }))
;; 在 [y, y+h) 内按墨迹盒垂直居中 → draw_text_px 的墨迹顶
(define vcen
  (lambda (y h)
    (+ y (mx 0 (Math.floor (/ (- h INKM) 2.0))))))
(define vcen_l
  (lambda (y h)
    (+ y (mx 0 (Math.floor (/ (- h INKL) 2.0))))))
;; 按像素宽裁剪（放得下原样返回，不分配）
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
    (set! MAXR (* SC (mn 36.0 (* 26.0 RSCALE))))
    (if (< MAXR 1.0) (set! MAXR 1.0) #f)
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
    (define sm (* 12.0 SC))
    (define spanx (- SW (* 2.0 sm)))
    (define spany (- SH (* 2.0 sm)))
    (while (< n nt) {
      (define x (+ sm (* spanx (Math.random))))
      (define y (+ sm (* spany (Math.random))))
      ;; 二次分布：多数是小雨珠，少量大珠（rand² 让大珠稀有）
      (define r (* (* (+ 6.0 (* 10.0 (* (Math.random) (Math.random)))) SC) RSCALE))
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
    (define invs 1.0)
    (set! invs (/ 1.0 SC))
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
            (set! st (mn 1.2 (* (* 0.35 invs) sp)))
            (set! dsh (get_item DSH i))
            (set! rx (* (* r dsh) (- 1.0 (* 0.25 st))))
            (set! ry (* (/ r dsh) (+ 1.0 (* 0.55 st))))
            (set! amp (* HSCALE (* 0.5 (+ rx ry))))
            (stamp_drop x y rx ry amp)
            (if (> sp (* 0.35 SC))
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
    (define s SC)
    (define r14 (* 14.0 s))
    (define r8 (* 8.0 s))
    (define r75 (* 7.5 s))
    (define r12 (* 12.0 s))
    (define outm (* 5.0 s))
    (define m12 (* 12.0 s))
    (define spanx (- SW (* 2.0 m12)))
    (define spany (- SH (* 2.0 m12)))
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
                (set! r (+ r (* (* 0.35 s) (* dt (- 1.0 (/ r MAXR))))))
                #f)

            ;; 小珠黏住，大珠才滑：半径 14*SC 左右达到满重力响应
            (set! sf (cl01 (/ r r14)))
            (set! ax (* s (* (* gx 0.020) (* GRAVK (* sf dtf)))))
            (set! ay (* s (* (* gy 0.020) (* GRAVK (* sf dtf)))))
            (set! vx (+ (* vx DAMP) ax))
            (set! vy (+ (* vy DAMP) ay))

            ;; 一点横向抖动，避免所有珠子笔直下落
            (if (> r r8)
                (set! vx (+ vx (* (* (* (- (Math.random) 0.5) 0.06) dtf) s)))
                #f)

            (if (< r r75)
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
                    (> y (- SH (+ r outm))))
                (set! r -1.0)
                #f)

            (set_item! DX i x)
            (set_item! DY i y)
            (set_item! DR i r)
            (set_item! DVX i vx)
            (set_item! DVY i vy)
            (set_item! DLIFE i life)

            ;; 用户把「雨量」调低后，多余的小珠慢慢蒸发
            (if (and (> ND TARGET) (< r r12) (< (Math.random) 0.002))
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
        (spawn_drop (+ m12 (* spanx (Math.random)))
                    (+ m12 (* spany (Math.random)))
                    (* (* (+ 6.0 (* 10.0 (* (Math.random) (Math.random)))) s) RSCALE))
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
    (define r4 (* 4.0 SC))
    (define r8 (* 8.0 SC))
    (define r10 (* 10.0 SC))
    (while (< i ND) {
      (set! r (get_item DR i))
      (if (> r r4)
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
            (if (and (> a_ring 0.0) (> r r10))
                (draw_arc x y (* rx 0.92) (* ry 0.92) 0.0 6.283 8 8 12 18 a_ring)
                #f)
            (set! a_dk (clampg (Math.round (* 40.0 SHINE)) 0.0 120.0))
            (if (and (> a_dk 0.0) (> r r8))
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
    (Gfx.draw_text_px PL "雨滴" TITLE_X TITLE_TY 235 240 250)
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
    (define lab "")
    (define lw 0)
    (while (< i BTN_N) {
      (set! lab (btn_label i))
      (set! lw (tw lab))
      (Gfx.rounded_rect (btn_x i) BTN_Y BTN_W BTN_H (u 6) (u 6) (u 6) (u 6) 0 0 0 120)
      (Gfx.draw_text_px PM lab
          (rnd (+ (btn_x i) (mx 0 (Math.floor (/ (- BTN_W lw) 2.0)))))
          (vcen BTN_Y BTN_H)
          235 240 248)
      (set! i (+ i 1))
    })
  }))

;; ---- 参数面板（6 个滑块）----------------------------------------------------

(define draw_slider
  (lambda (i y)
    {
      (define v (pv i))
      (define lo (get_item SMIN i))
      (define hi (get_item SMAX i))
      (define f (cl01 (/ (- v lo) (- hi lo))))
      (define kx (+ TX0 (* f (- TX1 TX0))))
      (define ky (+ y (rnd (* ROW_H 0.5))))
      (define kxi (rnd kx))
      (define thi (Math.floor (/ TRACK_TH 2.0)))
      (Gfx.draw_text_px PM (get_item SNAME i) LABEL_X (vcen y ROW_H) 210 216 226)
      (Gfx.fill_rect TX0 (- ky thi) (mx 1 (- TX1 TX0)) TRACK_TH 76 82 96)
      (if (> kxi TX0)
          (Gfx.fill_rect TX0 (- ky thi) (mx 1 (- kxi TX0)) TRACK_TH 118 176 236)
          #f)
      (Gfx.fill_dot_aa_mode kx ky KNOB_R 226 236 250 255)
      (Gfx.draw_text_px PM (fmt_num v (get_item SPREC i)) VALUE_X (vcen y ROW_H) 226 232 244)
    }))

(define draw_panel
  (lambda () {
    (define cw (tw "收起"))
    (define i 0)
    (define avail (mx 1 (- (- COL_X (u 6)) TITLE_PANEL_X)))
    (Gfx.rounded_rect 0 PANEL_Y SW PANEL_H (u 8) (u 8) 0 0 12 14 18 226)
    (Gfx.draw_text_px PM (clip_px "雨滴 · 参数" avail) TITLE_PANEL_X (vcen PANEL_Y BAR_H) 150 196 240)
    (Gfx.rounded_rect COL_X COL_Y COL_W COL_H (u 4) (u 4) (u 4) (u 4) 60 62 74 255)
    (Gfx.draw_text_px PM "收起"
        (rnd (+ COL_X (mx 0 (Math.floor (/ (- COL_W cw) 2.0)))))
        (vcen COL_Y COL_H)
        225 228 235)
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
    (if (< y (- ROW_Y0 (u 2)))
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
          (define w (+ (tw MSG) MSG_EXTRA))
          (define bw (rnd (mn w (mx 1 (- SW (u 4))))))
          (define bx (Math.floor (/ (- SW bw) 2.0)))
          (define maxw (mx 1 (- bw MSG_EXTRA)))
          (define show (clip_px MSG maxw))
          (Gfx.rounded_rect bx MSG_Y bw MSG_H (u 5) (u 5) (u 5) (u 5) 0 0 0 200)
          (Gfx.draw_text_px PM show (+ bx MSG_PADX) (vcen MSG_Y MSG_H) 235 240 250)
        }
        #f)))

;; ---- 版面现算（启动 / 从后台或设置页恢复时；分辨率是编译期常量，字号可变）----
;; 以 320×240 + 中号 12px / 行高 15 的版面比例为设计基准：
;;   顶栏 / 底栏 / 面板页眉高 = round(1.6 × 中号行高)（下限容下墨高与「退出」按钮）；
;;   顶栏标题按大号墨迹盒居中、右上角「退出」经 EX.set_bar_h 同栏居中；
;;   底栏 3 枚按钮矩形在栏内垂直居中、标签在按钮内按墨迹盒居中；
;;   参数面板 6 行滑块（行高 = 中号行高），轨道 x = 84/320..236/320，数值 x = 244/320；
;;   提示条在底栏上沿 − 26 设计 px。极端字号下逐 px 收小有效 PM（下限 8）。
(define layout_calc
  (lambda ()
    {
      (define exl 0)
      (define slot 0)
      (define lmax 0)
      (define vmax 0)
      (define title_pw 0)
      (define plw2 0)
      (define dragv 0)
      (define ok 1)
      (set! KS (/ (+ 0.0 PM) 12.0))
      (set! K (mn (mx SC KS) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (metrics)

      ;; 顶栏 / 底栏 / 面板页眉：高 = round(1.6 × 中号行高)，下限容下墨高与退出按钮
      (set! BAR_H (mx (rnd (* 1.6 LHM))
                      (mx (+ INKM (* 2 (u 2))) (rnd EX.btn_h))))
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- SH BOT_H))

      ;; 顶栏标题：语义大号（16px@320）；按栏高与「退出」按钮左侧可用宽收小
      (set! TITLE_X (u 6))
      (set! plw2 (mx 8 (mn PLW 48)))
      (set! PL plw2)
      (set! INKL (ink_h_of PL 13))
      (set! exl (rnd (EX.bx)))
      (set! TITLE_TW (mx 1 (rnd (Gfx.text_width_px PL "雨滴"))))
      (while (and (> PL 8)
                  (or (> INKL BAR_H)
                      (> (+ (+ TITLE_X TITLE_TW) (u 4)) exl)))
        {
          (set! PL (- PL 1))
          (set! INKL (ink_h_of PL 13))
          (set! TITLE_TW (mx 1 (rnd (Gfx.text_width_px PL "雨滴"))))
        })
      (set! TITLE_TY (mx 0 (Math.floor (/ (- BAR_H INKL) 2.0))))

      ;; 底栏按钮：矩形在底栏内垂直居中，标签墨迹再在按钮内居中
      (set! BTN_GAP (u 4))
      (set! BTN_MX (u 4))
      (set! BTN_PAD (u 11))
      (set! lmax (mx (tw "参数") (mx (tw "底图") (tw "新雨"))))
      (set! BTN_LBL_MAX (rnd lmax))
      (set! slot (Math.floor (/ (- (- SW (* 2 BTN_MX)) (* BTN_GAP (- BTN_N 1))) BTN_N)))
      (if (< slot 1) (set! slot 1) #f)
      (set! BTN_W (mx 1 (rnd (mn (+ BTN_LBL_MAX (* 2 BTN_PAD)) slot))))
      (set! BTN_H (mx 1 (rnd (mn BAR_H (+ LHM (u 4))))))
      (set! BTN_Y (+ BOT_Y (Math.floor (/ (- BAR_H BTN_H) 2.0))))

      ;; 提示条：底栏上沿 − 26 设计 px；高 = 墨高 + 上下各 3 设计 px
      (set! MSG_PADX (u 5))
      (set! MSG_EXTRA (u 8))
      (set! MSG_PADY (u 3))
      (set! MSG_H (mx 1 (+ INKM (* 2 MSG_PADY))))
      (set! MSG_Y (mx TOP_H (- BOT_Y (u 26))))

      ;; 参数面板：页眉（= 栏高）+ 6 行滑块（行高 = 中号行高）+ 底部留白
      (set! ROW_H (mx 1 (mx LHM (+ INKM (* 2 (u 1))))))
      (set! PANEL_PAD_B (u 5))
      (set! PANEL_H (+ (+ BAR_H (* ROW_H SLIDER_N)) PANEL_PAD_B))
      (set! PANEL_Y (- SH PANEL_H))
      (set! ROW_Y0 (+ PANEL_Y BAR_H))

      ;; 面板横向：轨道/数值按 320 基准的屏宽比例；标签/标题左边距按 K
      (set! LABEL_X (u 8))
      (set! TITLE_PANEL_X (u 8))
      (set! TX0 (rnd (* (* 1.0 SW) (/ 84.0 320.0))))
      (set! TX1 (rnd (* (* 1.0 SW) (/ 236.0 320.0))))
      (set! VALUE_X (rnd (* (* 1.0 SW) (/ 244.0 320.0))))
      (set! KNOB_R (mx 1.5 (* 4.0 K)))
      (set! TRACK_TH (mx 1 (rnd K)))

      ;; 面板页眉右上的「收起」按钮（矩形在页眉内垂直居中）
      (set! COL_PAD (u 11))
      (set! COL_W (mx 1 (rnd (+ (tw "收起") (* 2 COL_PAD)))))
      (set! COL_H (mx 1 LHM))
      (set! COL_X (- (- SW (u 6)) COL_W))
      (set! COL_Y (+ PANEL_Y (Math.floor (/ (- BAR_H COL_H) 2.0))))

      ;; 点按/擦拭手势阈值（u(6)）
      (set! dragv (u 6))
      (set! DRAG_T2 (* dragv dragv))

      ;; ---- 放得下吗？放不下就逐 px 收小有效字号（下限 8，见 layout_init）----
      (set! title_pw (tw "雨滴 · 参数"))
      (set! vmax (mx (tw "60") (mx (tw "1.80") (mx (tw "0.220")
                    (mx (tw "2.50") (mx (tw "1.50") (tw "0.97")))))))
      (if (> (+ (+ TITLE_X TITLE_TW) (u 4)) exl) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) SW) (set! ok 0) #f)
      (if (> (+ BTN_LBL_MAX (* 2 BTN_PAD)) slot) (set! ok 0) #f)
      (if (> (+ (+ TITLE_PANEL_X title_pw) (u 6)) COL_X) (set! ok 0) #f)
      (if (> (+ (+ LABEL_X lmax) (u 6)) TX0) (set! ok 0) #f)
      (if (> (+ VALUE_X vmax) (- SW (u 4))) (set! ok 0) #f)
      (if (< PANEL_Y (+ TOP_H (u 4))) (set! ok 0) #f)
      (if (< COL_X 0) (set! ok 0) #f)
      (if (< TX1 (+ TX0 1)) (set! ok 0) #f)
      (if (> BAR_H SH) (set! ok 0) #f)
      ok
    }))

;; 版面诊断行（供端到端脚本核对几何；原 [rain] 周期行保持不变）
(define diag_layout
  (lambda () {
    (display "[rain] layout screen=") (display SW) (display "x") (display SH)
    (display " sx=") (display (Math.to_fixed SX 3))
    (display " sy=") (display (Math.to_fixed SY 3))
    (display " sc=") (display (Math.to_fixed SC 3))
    (display " ks=") (display (Math.to_fixed KS 3))
    (display " k=") (display (Math.to_fixed K 3))
    (display " pmw=") (display PMW) (display " pm=") (display PM)
    (display " pl=") (display PL) (display " ihl=") (display INKL)
    (display " lh=") (display LHM) (display " ih=") (display INKM)
    (display " bar=") (display BAR_H)
    (display " top=") (display TOP_H) (display " bot=") (display BOT_H)
    (display " boty=") (display BOT_Y)
    (display " ex=") (display (rnd (EX.bx))) (display ",")
    (display (rnd EX.btn_y)) (display ",")
    (display (rnd EX.btn_w)) (display ",") (display (rnd EX.btn_h))
    (display " title=") (display TITLE_X) (display ",") (display TITLE_TY)
    (display ",") (display TITLE_TW)
    (display " btn=") (display BTN_Y) (display ",") (display BTN_H)
    (display ",") (display BTN_W) (display ",") (display BTN_LBL_MAX)
    (display " msg=") (display MSG_Y) (display ",") (display MSG_H)
    (display " panel=") (display PANEL_Y) (display ",") (display PANEL_H)
    (display " row=") (display ROW_Y0) (display ",") (display ROW_H)
    (display " track=") (display TX0) (display ",") (display TX1)
    (display " col=") (display COL_X) (display ",") (display COL_Y)
    (display ",") (display COL_W) (display ",") (display COL_H)
    (display " cell=") (display CELL) (display ",") (display GW) (display ",") (display GH)
    (newline)
    #t
  }))

;; 版面初始化（启动 / 从后台或设置页恢复时重算；分辨率是编译期常量，字号可变）
(define layout_init
  (lambda () {
    (define done 0)
    (set! SW (mx 1 (rnd (Gfx.width))))
    (set! SH (mx 1 (rnd (Gfx.height))))
    (set! SX (/ (+ 0.0 SW) DW))
    (set! SY (/ (+ 0.0 SH) DH))
    (set! SC (mx 0.01 (mn SX SY)))
    (set! PMW (clampg (rnd (Gfx.font_role_px 1)) 8 48))
    (set! PLW (clampg (rnd (Gfx.font_role_px 2)) 8 48))
    (set! PM PMW)
    (set! WIPE_R (* 22.0 SC))
    ;; 高度场格子随 SC 等比缩放（标准五档约 80×60；480×480 为 80×80）
    (set! CELL (mx 1 (rnd (* 4.0 SC))))
    (set! GW (mx 1 (Math.floor (/ (+ 0.0 SW) CELL))))
    (set! GH (mx 1 (Math.floor (/ (+ 0.0 SH) CELL))))
    (set! NCELL (* GW GH))
    ;; 先让 exit.scm 用当前字号算好按钮几何（btn_h 是栏高下限），再迭代收字号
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

;; 从后台/设置页恢复：字号可能变过 → 重排版面（下一拍重绘）
(define relayout
  (lambda () {
    (layout_init)
    (apply_params)
    #t
  }))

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
                (if (and (>= tx COL_X) (< tx (+ COL_X COL_W))
                         (< ty (+ (+ PANEL_Y BAR_H) (u 2))))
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
                  (if (> (+ (* dx dx) (* dy dy)) DRAG_T2)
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
                          (* (mn MAXR (* (+ 6.0 (* 10.0 (Math.random))) SC)) RSCALE))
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
    (define x0 (u 6))
    (define maxw (mx 1 (- SW (* 2 x0))))
    (define y1 (rnd (* (* 1.0 SH) (/ 100.0 240.0))))
    (define y2 (rnd (* (* 1.0 SH) (/ 120.0 240.0))))
    (define err_s (String.concat "读取 " (String.concat IMG " 失败")))
    (Gfx.clear)
    (Gfx.draw_text_px PL "雨滴" TITLE_X TITLE_TY 255 255 255)
    (Gfx.draw_text_px PM (clip_px err_s maxw) x0 y1 255 80 80)
    (Gfx.draw_text_px PM (clip_px "请将图片放入资源根目录" maxw) x0 y2 180 180 180)
    (Gfx.draw_text_px PM "A返回" x0 (vcen BOT_Y BOT_H) 180 180 180)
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


;; ============================================================================
;; 库接口（filter.scm 共用外壳调用；雨滴物理/渲染算法与参数保持不变）
;; ============================================================================

(define set_metrics
  (lambda (swv shv sxv syv scv kv pmv) {
    (set! SW swv) (set! SH shv)
    (set! SX sxv) (set! SY syv) (set! SC scv)
    (set! PM pmv) (set! K kv)
    (set! KS (/ (+ 0.0 PM) 12.0))
    (set! WIPE_R (* 22.0 SC))
    (set! CELL (mx 1 (rnd (* 4.0 SC))))
    (set! GW (mx 1 (Math.floor (/ (+ 0.0 SW) CELL))))
    (set! GH (mx 1 (Math.floor (/ (+ 0.0 SH) CELL))))
    (set! NCELL (* GW GH))
    (set! DRAG_T2 (* (u 6) (u 6)))
  }))

(define init
  (lambda () {
    (sliders_init)
    (apply_params)
    (init_state)
    (seed_rain)
    (rebuild_hf)
    (set! TKPREV (Diag.ms))
    (set! DMS0 (Diag.ms))
  }))

(define set_image (lambda (p) (set! IMG p)))

(define param_n (lambda () SLIDER_N))
(define param_name (lambda (i) (get_item SNAME i)))
(define param_min (lambda (i) (get_item SMIN i)))
(define param_max (lambda (i) (get_item SMAX i)))
(define param_step (lambda (i) (get_item SSTEP i)))
(define param_prec (lambda (i) (get_item SPREC i)))
(define param_value (lambda (i) (get_item PV i)))
(define param_set
  (lambda (i v) {
    (set_item! PV i v)
    (apply_params)
  }))

(define reset_action (lambda () (seed_rain)))

;; 触屏画布交互（擦玻璃 / 点按加水珠）；面板、滑块、按钮由外壳消费
(define touch
  (lambda (tx ty lvl pe re active)
    {
      (define press_edge (or (and pe #t) (and lvl (== TPREV 0))))
      (define release_edge (or (and re #t) (and (not lvl) (== TPREV 1))))
      (define dx 0.0)
      (define dy 0.0)
      (if (== active 1)
          {
            (if press_edge
                {
                  (set! GRAB 1)
                  (set! WIPE 0)
                  (set! STARTX tx)
                  (set! STARTY ty)
                  (set! TX tx)
                  (set! TY ty)
                }
                #f)
            (if lvl
                (if (== GRAB 1)
                    {
                      (set! TX tx)
                      (set! TY ty)
                      (set! dx (- tx STARTX))
                      (set! dy (- ty STARTY))
                      (if (> (+ (* dx dx) (* dy dy)) DRAG_T2)
                          (set! WIPE 1)
                          #f)
                      (if (== WIPE 1) (wipe_at tx ty) #f)
                    }
                    #f)
                #f)
            (if release_edge
                {
                  (if (and (== GRAB 1) (== WIPE 0))
                      (spawn_drop tx ty
                                  (* (mn MAXR (* (+ 6.0 (* 10.0 (Math.random))) SC)) RSCALE))
                      #f)
                  (set! GRAB 0)
                  (set! WIPE 0)
                  (set! TPREV 0)
                }
                (set! TPREV (if lvl 1 0)))
          }
          (set! TPREV 0))
    }))

(define step
  (lambda () {
    (define now (Diag.ms))
    (define dt (mx 0.001 (mn 0.08 (* 0.001 (- now TKPREV)))))
    (set! TKPREV now)
    (step_drops dt)
    (rebuild_hf)
  }))

(define render
  (lambda () {
    (if (Gfx.draw_image_refract IMG 0 0 SW SH GW GH HF STRENGTH)
        #t
        (Gfx.draw_image IMG 0 0 SW SH))
    (draw_highlights)
  }))

(define want_redraw (lambda () 1))
(define mark_drawn (lambda () #t))
(define end_tick (lambda () #t))

(define print_diag
  (lambda () {
    (display "[rain] n=") (display ND)
    (display " p=") (display (Math.round (pv 0)))
    (display "/") (display (fmt_num (pv 1) 2))
    (display "/") (display (fmt_num (pv 2) 3))
    (display "/") (display (fmt_num (pv 3) 2))
    (display "/") (display (fmt_num (pv 4) 2))
    (display "/") (display (fmt_num (pv 5) 2))
    (newline)
  }))
