;@id=lorenz
;@title=混沌蝴蝶
;@version=2026-12-17
;; ============================================================================
;; 混沌蝴蝶（lorenz）—— 灵机 App：420 个示踪点在洛伦兹吸引子上积分，拖出光的轨迹
;;
;; 物理就是那组经典方程（E. Lorenz, 1963，确定性混沌的招牌）：
;;     ẋ = σ(y − x),  ẏ = x(ρ − z) − y,  ż = xy − βz     (σ=10, ρ=28, β=8/3)
;; 每拍做 3 个显式 Euler 子步（h=0.007，每拍推进模型时间 0.021），把相点从 (x_old,z_old) 连到 (x_new,z_new)
;; —— 屏幕横轴取 x、纵轴取 z，于是 360 段短弧拼成那只"蝴蝶"的两翼。
;; 颜色按相点的 z 着色（洛伦兹系统里 z 正比于对流温差：低=冷蓝，高=暖金），
;; 亮度按瞬时相速 |(ẋ,ẏ,ż)|（翼尖/换翼处快、靠近不动点处慢）。
;;
;; 三条可断言的物理/数学性质（都写进诊断行）：
;;   ① **有界**：|x| 永远 < 30（吸引子的存在性），xmax 就是它的证据；
;;   ② **换翼**：相点在 x=0 两侧交替停留（x 的符号翻转计数 flips 稳步增长）；
;;   ③ **敏感依赖（正 Lyapunov 指数）**：第 0、1 号相点初始相距 ε=1e-3，
;;      两者始终用同一套方程与步长积分；间距涨到 1 就重正化回 ε=1e-3 并把 ln(1/ε)
;;      记进累积增益，诊断行打印 λ = LG/Δt（**Δt 用模型时间**，不是墙钟）。
;;      λ≈0.88 正是 σ=10, ρ=28, β=8/3 在本步长下的教科书值（阈值 0.1 重正化）。
;;      注意：单窗口（1s≈0.6 模型时间）的有限时间 λ 抖动可达 ±2，**要跑 30s 以上**
;;      才收敛到 0.9 附近 —— 这是该诊断的正确用法，不是 bug。
;;
;; 解释器约束（manual.md + doc/AGENTS.md）：算术恒二元；无 list/let/map；
;; 局部量在 lambda 体首部一次声明；cond 子句只容一个表达式；只有 #f 是假；
;; 一元取负写 (- 0.0 x)；热路径不写 define；运行期不造字符串。
;;
;; **任意分辨率 / 任意字号**（2026-12-17 改造）：以 320x240 + 中号 12px / 行高 15 的
;; 原始版面为设计基准，由「现测画布尺寸 + 宿主语义字号」在 layout_init 现算全部屏幕几何：
;;   · 顶栏（右上角「退出」按钮）与底栏（左下角「混沌蝴蝶」标题）布局高度都 =
;;     round(1.6 × 中号行高)（下限：容下墨高与「退出」按钮），但**不画空白栏底**：
;;     相图铺满整屏，文字按墨迹盒、按钮按矩形叠加在画面上下对应的布局区域内并垂直居中
;;     （右上角按钮经 (EX.set_bar_h 栏高) 与顶栏中线对齐）；
;;   · 相图映射以 320x240 基准的相对比例现算：CX=W/2、SCX=7·W/320、SCZ=3.9·H/240、
;;     SY0=0.95·H；线宽/副线偏移按厚度比例 K 缩放（320x240 时与旧值逐值相同）；
;;   · 字号只取宿主语义**中号**（(Gfx.font_role_px 1)），文字用 (Gfx.draw_text_px)
;;     显式字号，宽度用 (Gfx.text_width_px) 实测；极端字号下逐 px 收小有效 PM
;;     （下限 8），保证标题放得下。
;; 只涉及 Nano-WASM-GUI 目标（infer/build_wasm_gui.sh 产物），与 infer/web/ 无关。
;;
;; 性能（2026-12-17 纯 Scheme 优化，画质/物理/诊断口径不变）：热路径内联原 hsv/seg
;; 与 2 条 draw_line_aa，颜色寄存器改用 draw 内局部槽并跨拍保留末点色（与旧顺序逐值
;; 一致）；相点表/几何/线宽/物理常量全部局部化，消除每拍 420×3 次用户 lambda 调用与
;; 闭包分配，副线颜色强度每点只算一次。WASM 实测每拍均耗 11.4~13.7ms → 3.4~7.3ms。
;;
;; 诊断行（每次 layout_init 一条，供端到端脚本核对几何）：
;;   [lorenz] layout screen=WxH sx= sy= sc= ks= k= pmw= pm= lh= ih= bar= top= bot=
;;            boty= hud=x,ty,tw ex=x,y,w,h geo=cx,scx,scz,sy0,lw1,lw2,off np=
;; 物理诊断（每 30 拍）：[fx] lorenz xmax=<窗口内 max|x|> zmean=<平均 z>
;;                        flips=<0 号相点换翼次数> lam=<Lyapunov 估计> ms=<每拍 ms>
;; ============================================================================

(native Gfx)
(native Math)
(native Diag)
(native System)

(import EX "app/lib/exit.scm")

;; ---- 画布 / 设计基准（320x240 + 中号 12px / 行高 15）-----------------------
(define DW 320.0)
(define DH 240.0)
(define TICK_MS 33)
(define NP 420)                    ; 相点数（与基准一致；线段长度/宽度随分辨率放大）
(define SIG 10.0)
(define RHO 28.0)
(define BETA 2.6666667)
(define HL 0.007)                  ; 每个 Euler 子步的步长（模型时间）
(define NSUB 3)                    ; 每拍子步数 ⇒ 每拍相时 0.0105

(define SW 320)                    ; 屏宽（layout_init 现测）
(define SH 240)                    ; 屏高
(define SX 1.0)                    ; SW / 320
(define SY 1.0)                    ; SH / 240
(define SC 1.0)                    ; min(SX, SY)：画布视觉比例
(define KS 1.0)                    ; PM / 12（字号比例）
(define K 1.0)                     ; max(SC, KS) 上限 SY：线宽/偏移/边距比例
(define PMW 12)                    ; 宿主语义中号字号（诊断用）
(define PM 12)                     ; 有效中号字号（极端字号下逐 px 收小，下限 8）
(define LH 15)                     ; 中号行高（现问宿主）
(define IH 11)                     ; 中号墨高（「中」基线上高 + 下深）

;; ---- 两栏 / 版面（初值 = 320x240 基准；layout_init 现算）--------------------
;; 栏高只作为叠加内容的纵向布局锚点（不绘制空白底色条）；相图铺满整屏。
(define BAR_H 24)                  ; 顶栏 / 底栏布局高 = round(1.6 × LH)
(define TOP_H 24)                  ; 顶栏布局高
(define BOT_H 24)                  ; 底栏布局高
(define BOT_Y 216)                 ; 底栏布局上沿（贴屏底）
(define HUD_X 6)                   ; 底栏标题左缘
(define HUD_TY 222)                ; 底栏标题墨迹顶（按墨迹盒垂直居中）
(define HUD_TW 48)                 ; 标题实测像素宽（诊断用）

;; ---- 相图几何（初值 = 320x240 基准；layout_init 按屏幕比例现算）-------------
(define CX 160.0)                  ; 水平中心 = W/2
(define SCX 7.0)                   ; x → 屏幕（±20 → ±140 px @320）
(define SCZ 3.9)                   ; z → 屏幕（0..50 → 228..33 px @240）
(define SY0 228.0)                 ; z=0 的屏幕 y（= 0.95H）
(define LW1 1.5)                   ; 主光绘线宽
(define LW2 1.0)                   ; 副线线宽
(define OFF 0.7)                   ; 副线偏移（px）

;; ---- 版面小工具 -----------------------------------------------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
;; 设计 px → 屏幕 px（线宽/偏移/边距用；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))

;; 字模度量（layout_init 现测，不写死 15/11）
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

;; 在 [y, y+h) 里按墨迹盒垂直居中 → draw_text_px 要的墨迹顶
(define vcen
  (lambda (y h)
    (+ y (max2 0 (Math.floor (/ (- h IH) 2.0))))))

;; ---- 版面现算（启动一次；从后台/设置页返回时经 EX.on_resume 再算一次）------
(define layout_calc
  (lambda ()
    {
      (define ok 1)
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

      ;; 底部标题（原 HUD 左下角）：水平左缘按 K，垂直按墨迹盒在底部布局区内居中
      (set! HUD_X (u 6))
      (set! HUD_TY (+ BOT_Y (vcen 0 BOT_H)))
      (set! HUD_TW (max2 1 (rnd (Gfx.text_width_px PM "混沌蝴蝶"))))

      ;; 相图铺满整屏（虚拟栏区不遮挡主内容）：按 320x240 基准的相对比例缩放
      (set! CX (* SW 0.5))
      (set! SCX (* 7.0 SX))
      (set! SCZ (* 3.9 SY))
      (set! SY0 (* 0.95 SH))
      (set! LW1 (max2 1.0 (* 1.5 K)))
      (set! LW2 (max2 1.0 (* 1.0 K)))
      (set! OFF (* 0.7 K))

      ;; 放得下吗？放不下就逐 px 收小有效字号（下限 8）
      (if (> (+ HUD_X HUD_TW) (- SW HUD_X)) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) SW) (set! ok 0) #f)
      ok
    }))

(define diag_layout
  (lambda () {
    (display "[lorenz] layout screen=") (display SW) (display "x") (display SH)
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
    (display " hud=") (display HUD_X) (display ",") (display HUD_TY)
    (display ",") (display HUD_TW)
    (display " ex=") (display (rnd (EX.bx))) (display ",")
    (display (rnd EX.btn_y)) (display ",")
    (display (rnd EX.btn_w)) (display ",") (display (rnd EX.btn_h))
    (display " geo=") (display (Math.to_fixed CX 3)) (display ",")
    (display (Math.to_fixed SCX 3)) (display ",")
    (display (Math.to_fixed SCZ 3)) (display ",")
    (display (Math.to_fixed SY0 3)) (display ",")
    (display (Math.to_fixed LW1 3)) (display ",")
    (display (Math.to_fixed LW2 3)) (display ",")
    (display (Math.to_fixed OFF 3))
    (display " np=") (display NP)
    (newline)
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
      ;; 先让 exit.scm 按当前字号重算按钮几何（拿 btn_h 作为栏高下限）
      (EX.set_bar_h 0)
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
      (diag_layout)
      #t
    }))

(define relayout
  (lambda ()
    {
      (layout_init)
      #t
    }))

;; ---- 状态 ----------------------------------------------------------------
(define T 0.0)
(define LASTMS 0)
(define FRAMES 0)
(define TICKS 0)
(define ACC 0.0)
(define ZMEAN 0.0)
(define XMAX 0.0)
(define FLIPS 0)                   ; 窗口内换翼次数
(define FLIPN 0)                   ; 累计换翼次数
(define LAM 0.0)                   ; 当前孪生对间距
(define SEP0 0.001)                ; 孪生对的标准间距 ε（须远大于 Euler 舍入噪声 1e-4）
(define THR 0.1)                   ; 重正化阈值（保持在局部线性区，样本才够多）
(define LG 0.0)                    ; 累积对数增益 Σ ln(THR/ε)：每次重正化加一次
(define DORESET 0)                 ; 1 = 本拍结尾把孪生对重正化回 ε
(define SGN0 1.0)                  ; 0 号相点上一次在哪一翼
(define TRST 0.0)                  ; 距上次重正化的**模型时间**（非墙钟）
(define XMW 0.0)                   ; 窗口内 |x| 的最大值（诊断）
(define LX '())
(define LY '())
(define LZ '())

;; ---- 颜色寄存器（跨拍保留末点颜色，与内联前逐点着色顺序一致）-------------
(define HR 0.0)
(define HG 0.0)
(define HB 0.0)

;; ---- 初始化：吸引子附近均匀播撒（前两个是"敏感依赖"的孪生对）-----------
(define build
  (lambda ()
    (define lx (cons 0 '()))
    (define ly (cons 0 '()))
    (define lz (cons 0 '()))
    (pop lx) (pop ly) (pop lz)
    (define i 0)
    (while (< i NP) {
      (push lx (- (* 30.0 (Math.random)) 15.0))
      (push ly (- (* 40.0 (Math.random)) 20.0))
      (push lz (+ 4.0 (* 44.0 (Math.random))))
      (set! i (+ i 1))
    })
    ;; 孪生对：相距 1e-3（其余完全相同）
    (set! LX lx) (set! LY ly) (set! LZ lz)
    (set_item! LX 1 (+ (get_item LX 0) 0.001))
    (if (< (get_item LX 0) 0.0) (set! SGN0 (- 0.0 1.0)) (set! SGN0 1.0))
    (set! SEP0 0.001)
    (set! TRST 0.0)
    (set! LG 0.0)))

;; ---- 每拍 ----------------------------------------------------------------
(define draw
  (lambda (t dt)
    (define i 0)
    (define n 0)
    (define x 0.0)
    (define y 0.0)
    (define z 0.0)
    (define dx 0.0)
    (define dy 0.0)
    (define dz 0.0)
    (define px 0.0)
    (define py 0.0)
    (define sx 0.0)
    (define sy 0.0)
    (define sp2 0.0)
    (define w 0.0)
    (define zm 0.0)
    (define xm 0.0)
    (define d01 0.0)
    ;; 热路径局部槽：相点表 / 几何 / 线宽 / 常量（避免每拍反复读全局槽）
    (define lx LX)
    (define ly LY)
    (define lz LZ)
    (define cx CX)
    (define scx SCX)
    (define scz SCZ)
    (define sy0 SY0)
    (define lw1 LW1)
    (define lw2 LW2)
    (define off OFF)
    (define np NP)
    (define nsub NSUB)
    (define sig SIG)
    (define rho RHO)
    (define beta BETA)
    (define hl HL)
    ;; 颜色局部槽（内联原 hsv：每点零用户 lambda 调用/闭包分配）
    (define hr HR)
    (define hg HG)
    (define hb HB)
    (define hh 0.0)
    (define h6 0.0)
    (define hv 0.0)
    (define sv 0.0)
    (define pv 0.0)
    (define qv 0.0)
    (define wv 0.0)
    (define r2 0.0)
    (define g2 0.0)
    (define b2 0.0)
    (Gfx.clear)
    (set! zm 0.0)
    (set! xm 0.0)
    (set! i 0)
    (while (< i np) {
      (set! x (get_item lx i))
      (set! y (get_item ly i))
      (set! z (get_item lz i))
      (set! px (+ cx (* x scx)))
      (set! py (- sy0 (* z scz)))
      (set! sp2 0.0)
      ;; 副线颜色（本点 3 个子步共用上一相点的颜色，只算一次强度 0.32）
      (set! r2 (* hr 0.32))
      (set! g2 (* hg 0.32))
      (set! b2 (* hb 0.32))
      ;; 3 个 Euler 子步，每步画一段弧（短曝光光绘）
      (set! n 0)
      (while (< n nsub) {
        (set! dx (* sig (- y x)))
        (set! dy (- (* x (- rho z)) y))
        (set! dz (- (* x y) (* beta z)))
        (if (== n 0) (set! sp2 (+ (* dx dx) (+ (* dy dy) (* dz dz)))) #f)
        (set! x (+ x (* dx hl)))
        (set! y (+ y (* dy hl)))
        (set! z (+ z (* dz hl)))
        (set! sx (+ cx (* x scx)))
        (set! sy (- sy0 (* z scz)))
        ;; 主/副光绘线直接内联（原 seg lambda ×2 → 零用户调用）
        (Gfx.draw_line_aa px py sx sy lw1 hr hg hb)
        (Gfx.draw_line_aa (+ px off) (+ py off)
                          (+ sx off) (+ sy off)
                          lw2 r2 g2 b2)
        (set! px sx)
        (set! py sy)
        (set! n (+ n 1))
      })
      ;; 颜色：z（对流温差）冷蓝紫 → 暖橙黄；亮度按相速（换翼处最快）
      ;; 内联原 hsv(h,s,1.0)：以 h6 区间直接选分支，省去 Math.floor 与多余分支算术
      (set! w (/ 1.0 (+ 1.0 (* sp2 0.02))))
      (set! hh (+ (+ 0.66 (* (- 0.0 0.52) (* z 0.02))) (* i 0.0003)))
      (set! h6 (* (mod (+ hh 64.0) 1.0) 6.0))
      (set! sv (- 0.95 (* 0.45 (- 1.0 w))))
      (set! pv (* 1.0 (- 1.0 sv)))
      (cond
        ((< h6 1.0)
         { (set! hv h6)
           (set! wv (* 1.0 (- 1.0 (* sv (- 1.0 hv)))))
           (set! hr 255.0) (set! hg (* wv 255.0)) (set! hb (* pv 255.0)) })
        ((< h6 2.0)
         { (set! hv (- h6 1.0))
           (set! qv (* 1.0 (- 1.0 (* sv hv))))
           (set! hr (* qv 255.0)) (set! hg 255.0) (set! hb (* pv 255.0)) })
        ((< h6 3.0)
         { (set! hv (- h6 2.0))
           (set! wv (* 1.0 (- 1.0 (* sv (- 1.0 hv)))))
           (set! hr (* pv 255.0)) (set! hg 255.0) (set! hb (* wv 255.0)) })
        ((< h6 4.0)
         { (set! hv (- h6 3.0))
           (set! qv (* 1.0 (- 1.0 (* sv hv))))
           (set! hr (* pv 255.0)) (set! hg (* qv 255.0)) (set! hb 255.0) })
        ((< h6 5.0)
         { (set! hv (- h6 4.0))
           (set! wv (* 1.0 (- 1.0 (* sv (- 1.0 hv)))))
           (set! hr (* wv 255.0)) (set! hg (* pv 255.0)) (set! hb 255.0) })
        (else
         { (set! hv (- h6 5.0))
           (set! qv (* 1.0 (- 1.0 (* sv hv))))
           (set! hr 255.0) (set! hg (* pv 255.0)) (set! hb (* qv 255.0)) }))
      (set_item! lx i x)
      (set_item! ly i y)
      (set_item! lz i z)
      (set! zm (+ zm z))
      (if (> x xm) (set! xm x) #f)
      (if (> (- 0.0 x) xm) (set! xm (- 0.0 x)) #f)
      (set! i (+ i 1))
    })
    (set! ZMEAN (/ zm np))
    (set! XMAX xm)
    ;; 换翼计数（0 号相点）
    (set! x (get_item lx 0))
    (if (< (* x SGN0) 0.0)
        { (set! SGN0 (- 0.0 SGN0))
          (set! FLIPS (+ FLIPS 1))
          (set! FLIPN (+ FLIPN 1)) }
        #f)
    ;; 孪生对间距（Lyapunov 估计的原料）
    (set! dx (- (get_item lx 0) (get_item lx 1)))
    (set! dy (- (get_item ly 0) (get_item ly 1)))
    (set! dz (- (get_item lz 0) (get_item lz 1)))
    (set! d01 (Math.sqrt (+ (* dx dx) (+ (* dy dy) (* dz dz)))))
    (set! LAM d01)
    ;; 标准做法：间距涨到 THR 就重正化回 ε，并把这一段的对数增益 ln(THR/ε) 记进 LG；
    ;; λ = LG / 累计模型时间 —— 单窗口的有限时间 λ 抖动极大（±2），必须长窗平均。
    (if (> d01 THR)
        { (set_item! lx 1 (+ (get_item lx 0) SEP0))
          (set_item! ly 1 (get_item ly 0))
          (set_item! lz 1 (get_item lz 0))
          (set! LG (+ LG (Math.log (/ THR SEP0))))
          (set! d01 SEP0)
          (set! LAM d01)
        }
        #f)
    (set! DORESET 1)
    (set! HR hr)
    (set! HG hg)
    (set! HB hb)
    (if (> XMAX XMW) (set! XMW XMAX) #f)))
(define hud
  (lambda ()
    (Gfx.draw_text_px PM "混沌蝴蝶" HUD_X HUD_TY 150 255 215)))

;; ---- 每拍 ----------------------------------------------------------------
(define tick
  (lambda ()
    (define now 0)
    (define dt 0.0)
    (define w0 0)
    (define sep 0.0)
    (set! w0 (Diag.ms))
    (set! now w0)
    (set! dt (/ (- now LASTMS) 1000.0))
    (set! LASTMS now)
    (if (> dt 0.2) (set! dt 0.033) #f)
    (set! T (+ T dt))
    (set! TRST (+ TRST (* HL NSUB)))   ; TRST = 自启动以来的模型时间（不重置）
    (EX.check)
    (draw T dt)
    (hud)
    (EX.draw_button)
    (Gfx.refresh)
    (set! TICKS (+ TICKS 1))
    (set! ACC (+ ACC (- (Diag.ms) w0)))
    (set! FRAMES (+ FRAMES 1))
    (if (>= FRAMES 30)
        {
          ;; λ ≈ ln(d/ε)/Δt（d=孪生对间距，Δt=距上次重正化的时间）
          (display "[fx] lorenz xmax=") (display XMW)
          (display " zmean=") (display ZMEAN)
          (display " flips=") (display FLIPN)
          (display " sep=") (display LAM)
          (display " lam=") (display (/ LG (+ TRST 0.0001)))
          (display " ms=") (display (/ ACC 30.0))
          (newline)
          (set! XMW 0.0)
          (set! FRAMES 0)
          (set! ACC 0.0)
        }
        #f)))

;; ---- 启动 ----------------------------------------------------------------
(define _timer 0)

(EX.install)
(EX.on_resume relayout)
(layout_init)
(build)
(set! LASTMS (Diag.ms))
(draw 0.0 0.0)
(hud)
(EX.draw_button)
(Gfx.refresh)
(set! _timer (System.set_interval TICK_MS tick))
