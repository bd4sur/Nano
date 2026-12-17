;@id=mandelbrot
;@title=曼德博集
;@version=2026-12-17
;; ============================================================================
;; 曼德博集（Mandelbrot Set）—— 灵机应用程序（可缩放/可拖动/渐进细化）
;;
;; 运行环境：灵机（Animac）Scheme 解释器 + Nano Gfx 本地库
;;
;; 原理：逃逸时间算法。对屏幕每一点对应的复常数 c，从 z=0 开始迭代
;; z <- z^2 + c；|z|^2 超过 4 即视为逃逸，迭代次数映射为调色板颜色；
;; 始终未逃逸的点属于曼德博集，着深色。
;;
;; ---------------------------------------------------------------------------
;; 交互（触屏优先；浏览器里键盘也可用）
;;
;;   · 点按画面           → 以该点为不动点放大 2 倍（手指下的细节留在原处）
;;   · 按住拖动           → 平移视野（画面跟手）；拖动期间只跑最粗的一档预览
;;   · 底栏「－」「＋」    → 以画布中心缩小/放大 2 倍
;;   · 底栏「复位」        → 回到初始视野（复平面中心 -0.65、实轴宽 3.4）
;;   · 底栏迭代数按钮      → 手动循环 48/96/192/384（自动模式下随缩放自动给值）
;;   · 底栏「草稿/标准/精细」→ 最终块尺寸 4/2/1px（分别 1/3/4 档细化）
;;   · 右上角「退出」      → 全局退出确认（app/lib/exit.scm）
;;   · 键盘：方向键平移、+/- 缩放、空格放大、r 复位、i 切迭代数
;;
;; ---------------------------------------------------------------------------
;; 性能（本版重做的部分，按收益从大到小；实测数字见本节末）
;;
;; 1) **热循环只用 lambda 局部变量**（收益最大的一条）。本解释器把 lambda 体内的局部
;;    变量编译成 load_slot/store_slot（按槽下标直取），而**模块级变量在 lambda 内是
;;    自由变量**：每次读要沿闭包链做绑定表线性扫描，每次写还要复制闭包对象（见
;;    vendor/Animac 的 op_load/op_set/am_closure_set_*）。实测一次自由变量读 ≈150ns、
;;    写 ≈700ns，槽读写 ≈4ns。本版把游标与常量先取进局部槽、循环里只碰槽，并把
;;    "色块冲出"的绘制代码内联（热路径里不调用任何 Scheme 闭包——一次普通调用本身
;;    就是一次自由变量解引用加一次闭包帧分配）。
;; 2) **调色板预算 + 查表**：旧版每个像素要调 3 次 (Math.pow) 与 3 个调色板闭包。
;;    本地库调用是最贵的一档（每次 callnative 都要按变量名查表、分配名字缓冲，
;;    实测 ≈100ns，约等于 30 条 IL 指令）。现在启动时（以及迭代数变化时）把 it_max
;;    个颜色的 r/g/b 预算进三个列表，热循环里只剩 (get_item) 这个内建指令。表长恰为
;;    it_max，于是**下标就是迭代次数 n 本身**：整数下标同时充当"同色合并"的判等键，
;;    还省掉一次乘法。
;; 3) **内联迭代 + do-while**：旧版每像素一次 (iter-count x0 y0) 闭包调用。现在迭代
;;    循环内联在渲染循环里，逃逸判定放在循环尾部（每轮 38 条 IL，也不必在条件里写
;;    and 组合）。
;; 4) **心形/二阶球内部判定**：集合主体（初始视野 1/4 以上面积）必然不逃逸，旧版对
;;    它们跑满迭代上限。现在用两个二次不等式直接判内部（≈15 IL），且同一行内 y0²
;;    与判据右端项只算一次。
;; 5) **渐进细化 + 跨拍续跑**：按 8→4→2(→1) 分档由粗到细，每档按行推进，行内同色的
;;    相邻块**合并成一条 fill_rect**（初始视野整幅图只有 ~2000 条 fill_rect，旧版是
;;    76800 次 set_pixel）。每拍只干 BUDGET 毫秒就交还控制权，下一拍从游标继续 ——
;;    于是首拍就能推出整屏粗图，之后逐档变清晰，期间界面始终可交互。
;; 6) **上下对称复用**：cim == 0（初始视野、以中心缩放）时集合关于实轴对称，只算
;;    上半屏、每个色块顺带画到镜像行，计算量直接减半。
;; 7) **更省的坐标计算**：块中心 x0 用加法递增（xinc = 块宽×像素步长），行首 y0
;;    每行只算一次，不再每像素做一次 (/ px W) 除法。
;; 8) **精致度可降**：标准档最终块是 2x2（旧版 1x1），绘制调用数与计算量都只有 1/4；
;;    真正要 1:1 时切「精细」。
;;
;; 实测（本机无头 Chromium + 真 wasm32 产物 + 真触屏事件，320x240，初始视野）：
;;   · 首屏：进入后第 1 拍（≈16ms）就推出整屏 8px 块粗图；
;;   · 标准（8→4→2）整幅细化完成 ≈0.31s 墙钟 / ≈0.14s 计算；
;;   · 精细（8→4→2→1）≈1.27s / ≈0.63s；放大 2 倍（迭代上限 40→64）≈0.75s / ≈0.36s；
;;   · 旧版在同一台机器/浏览器上逐行刷出、全部画完 ≈2.2s，且期间完全不能交互。
;; 即整幅完成约快 7 倍，而点按放大、拖动平移随时可用（旧版要等两秒画完才有反应）。
;; 每拍计算量受宿主时间片上限制约（MB_TIMESLICE_TICKS = 312500 条 IL ≈7ms），本程序
;; 正好吃满它：浏览器仍稳定 60fps，交互不卡。完成后控制台会打一行诊断：
;;   [mb] zoom=1 it=40 q=1 npass=3 wall=311 cpu=141
;; （zoom 缩放倍数、it 迭代上限、q 质量档、npass 细化档数、wall 整轮墙钟、cpu 计算耗时；
;;   端到端回归与性能探针按它断言，也方便用户在自己机器上看一看）。
;; 文件末尾的 BUDGET 是每拍计算预算，若要更省电/更跟手可调小（进度会变慢）。
;;
;; ---------------------------------------------------------------------------
;; 精度上限：wasm32 目标的 am_float_t 是 float 且再截掉 5 位尾数（≈19 位尾数、
;; ≈6 位有效数字，见 doc/AGENTS.md），再往深处缩放只会看到量化噪声。故视野宽度
;; 下限取 SPAN_MIN=2e-4（相对初始视野 ≈ 17000 倍）；到限后继续点按不再变化，
;; 底栏的倍数文字就停在上限值上。
;;
;; 解释器约束（manual.md，逐条遵守）：算术恒二参数；无 let/case/do/for；
;; 无 list/append/map；cond 每个子句只接受单个表达式；define 只能写在 lambda 体顶层
;; （块内不 define）、同一区域不得重名；while 体不是独立词法区域；and/or 结果恒为
;; 布尔；0 是真值；取负写 (- 0 x)。语句型 native 调用（Gfx.fill_rect 等）弹完参数后
;; 压 1 个 #undefined，写在语句位置即净零，可直接当语句用。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Key)
(import EX "app/lib/exit.scm")     ; 硬 A/ESC → 全局退出确认框
(import BTN "app/lib/button.scm")  ; 通用按钮控件（圆角底 + 居中标签 + 按下高亮）

;; ---- 画布与版面（任意分辨率 / 任意字号适配）--------------------------------
;; 以 320x240 + 中号 12px / 行高 16 的原始版面为设计基准，由「现测画布尺寸 + 宿主
;; 语义中号字号」在 layout_init 现算全部屏幕几何。主内容（曼德博画布）铺满整屏；
;; 顶栏（右上角「退出」按钮）与底栏（5 枚按钮 + 状态文字 + 进度条）只是叠加的
;; 虚拟布局区，不画整条空白底色，也不缩减画布高度（CH = H）。
;; 顶栏、底栏布局高度都 = round(1.6 × 中号行高)（下限：容下墨高与「退出」按钮），
;; 栏内文字按墨迹盒、按钮按矩形在栏内垂直居中。

(define DW 320.0)
(define DH 240.0)
(define SW 320)                ; 屏宽（layout_init 现测）
(define SH 240)                ; 屏高
(define W 320)                 ; 同 SW（热路径直接用）
(define H 240)                 ; 同 SH
(define SX 1.0)                ; SW / 320
(define SY 1.0)                ; SH / 240
(define SC 1.0)                ; min(SX, SY)：画布/图元比例
(define KS 1.0)                ; PM / 12（字号比例）
(define K 1.0)                 ; 控件厚度/边距比例（受屏高上限约束）
(define PMW 12)                ; 宿主语义中号字号（诊断用）
(define PM 12)                 ; 有效中号字号（极端字号下逐 px 收小，下限 8）
(define LH 16)                 ; 中号行高（现问宿主）
(define IH 11)                 ; 中号墨高（「中」基线上高 + 下深）

(define BAR_H 26)              ; 顶栏 / 底栏布局高 = round(1.6 × LH)
(define TOP_H 26)              ; 顶栏布局高
(define BOT_H 26)              ; 底栏布局高
(define BOT_Y 214)             ; 底栏布局上沿（贴屏底）

(define W2 160.0)              ; 屏宽一半（复平面中心）
(define CH 240)                ; 画布高 = 整屏高
(define CH2 120.0)             ; 画布中心纵坐标
(define MIRROR 0)              ; 1 = 本档启用上下对称镜像绘制
(define SB 1.0)                ; 块尺寸比例（= SC）
(define BLK8 8) (define BLK4 4) (define BLK2 2) (define BLK1 1)

(define PH 2)                  ; 进度条厚度（设计 2px → u(2)）
(define BTN_PAD 4)             ; 按钮标签左右留白（u(4)）
(define BTN_RAD 3)             ; 按钮圆角（u(3)）
(define BTN_GAP 2)             ; 按钮间距（u(2)）
(define BTN_MX 2)              ; 左边距（u(2)）
(define BH 13)                 ; 按钮高
(define BTN_Y 220)             ; 按钮上沿（在底栏内垂直居中）
(define BX0 2) (define BW0 24)
(define BX1 28) (define BW1 24)
(define BX2 54) (define BW2 40)
(define BX3 96) (define BW3 40)
(define BX4 138) (define BW4 40)
(define HUD_X 184)             ; 状态文字左缘（最后一枚按钮 + u(6)）
(define HUD_TY 221)            ; 状态文字墨迹顶（按墨迹盒在底栏内居中）
(define HUD_TW 64)             ; 初始状态文字实测宽（诊断用）
(define HUD_MAXW 134)          ; 状态文字可用宽（超出按像素裁剪）
(define DRAG_T 6)              ; 拖动/点按阈值（设计 6px → u(6)）

;; ---- 版面小工具 -----------------------------------------------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
;; 设计 px → 屏幕 px（0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))
;; 文本像素宽度（按有效中号字号现测）
(define tw (lambda (s) (rnd (Gfx.text_width_px PM s))))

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
      (set! LH (line_h_of PM 16))
      (set! IH (ink_h_of PM 11))
    }))
;; 在 [y, y+h) 内按墨迹盒垂直居中 → draw_text_px 要的墨迹顶
(define vcen
  (lambda (y h)
    (+ y (max2 0 (Math.floor (/ (- h IH) 2.0))))))
;; 按像素宽裁剪（放得下原样返回，不分配）
(define clip_px
  (lambda (s maxw)
    {
      (define n (String.length s))
      (define i 0)
      (define acc "")
      (define keep 1)
      (if (<= maxw 0)
          ""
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
              }))
    }))

;; ---- 视野 ------------------------------------------------------------------
;; 每个像素对应的复平面步长在实/虚两轴相同（= span/W），于是画面是等比而非拉伸的。

(define SPAN0 3.4)             ; 初始视野：实轴宽度
(define SPAN_MIN 0.0002)       ; 缩放上限（wasm32 浮点精度，见文件头）
(define CRE0 -0.65)            ; 初始视野中心（实部）
(define CIM0 0.0)              ; 初始视野中心（虚部）

(define cre CRE0)
(define cim CIM0)
(define span SPAN0)
(define sym 1)                 ; 1 = 视野关于实轴对称（cim == 0），可只算上半屏

;; ---- 每档绘制的几何常量（pass_geom 里按当前 blk 重算）----------------------

(define pdx 0.0)               ; 复平面单位 / 像素
(define cx0 0.0)               ; 块中心 x0 的基址：x0 = cx0 + bx*pdx
(define cy0 0.0)               ; 行中心 y0 的基址：y0 = cy0 - by*pdx

;; ---- 迭代上限 --------------------------------------------------------------
;; 自动模式（it_auto=1）下按缩放倍率给值；按下迭代按钮转手动循环。

(define IT_MIN 32)
(define IT_MAX 384)
(define it_max 40)             ; 会被 update_iter 重新赋值
(define it_auto 1)
(define it_list '(48 96 192 384))

;; ---- 质量档（块尺寸序列；块越大越快、越粗糙）-------------------------------

;; 质量档的块尺寸序列在 layout_init 里按分辨率比例 SB=SC 现建（320x240 下仍是
;; 8/4/2/1；480x360 → 12/6/3/2；640x480 → 16/8/4/2；960x720 → 24/12/6/3）。
(define q_list (cons '(8 4) (cons '(8 4 2) (cons '(8 4 2 1) (cdr '(0))))))
(define q_name (cons "草稿" (cons "标准" (cons "精细" (cdr '(0))))))
(define qi 1)                  ; 默认「标准」：8→4→2
(define passes '(8 4 2))
(define npass 3)

(define mk2 (lambda (a b) (cons a (cons b (cdr '(0))))))
(define mk3 (lambda (a b c) (cons a (cons b (cons c (cdr '(0)))))))
(define mk4 (lambda (a b c d) (cons a (cons b (cons c (cons d (cdr '(0))))))))
(define build_quality
  (lambda ()
    {
      (set! q_list (cons (mk2 BLK8 BLK4)
                    (cons (mk3 BLK8 BLK4 BLK2)
                      (cons (mk4 BLK8 BLK4 BLK2 BLK1) (cdr '(0))))))
      #t
    }))

;; ---- 渲染状态 --------------------------------------------------------------
;; pass/blk/by/bx 是**可跨拍续跑**的游标：每拍算 BUDGET 毫秒就交还控制权，
;; 下一拍从 by/bx 继续（解释器的时间片抢占只保证不卡界面，进度的推进由本程序自控）。

(define pass 0)
(define blk 8)
(define row_max CH2)           ; 本档要算到的行数（对称时只算上半屏）
(define by 0)
(define bx 0)
(define rendering 0)           ; 1 = 还有待画的档
(define coarse 0)              ; 1 = 拖动预览：只跑最粗一档
(define run_x -1)              ; 当前同色色块的起点（-1 = 无）
(define run_n -1)              ; 当前同色色块的迭代次数
(define t_start 0)             ; 本轮绘制起始时刻
(define t_last 0)              ; 上一轮完整绘制的墙钟耗时（ms，含帧间等待）
(define cpu_ms 0)              ; 上一轮完整绘制的**计算**耗时（ms，不含帧间等待）
(define progress 0.0)
(define BUDGET 7)              ; 每拍用于计算的时间预算（ms；宿主每帧时间片 ≈7ms）
(define CHUNK 32)              ; 每段处理的块数（段间检查时间预算）
(define hud_dirty 1)
(define cap_dirty 1)           ; 画布重绘过底栏/状态文字变化 → 静态时需重画一次状态文字
(define cap "")                ; 底栏右侧状态文字（只在变化时重建字符串）

;; ---- 调色板 ----------------------------------------------------------------
;; 经典 Bernstein 多项式配色：t ∈ [0,1] 映射为 黑→蓝→黄→红 的暖色序列。
;; 表长恰为 it_max：热循环里 palette 下标就是迭代次数 n 本身（整数），既省一次
;; 乘法，也让「同色合并」按整数 n 判等（不需要四舍五入后的下标）。

(define IN_R 8) (define IN_G 10) (define IN_B 20)   ; 集合内部颜色
(define palr (cdr '(0)))
(define palg (cdr '(0)))
(define palb (cdr '(0)))

(define build_pal
  (lambda ()
    (while (> (length palr) 0) (pop palr))
    (while (> (length palg) 0) (pop palg))
    (while (> (length palb) 0) (pop palb))
    (define i 0)
    (define t 0.0)
    (define u 0.0)
    (define den (- it_max 1.0))
    (while (< i it_max) {
      (set! t (/ i den))
      (set! u (- 1.0 t))
      ;; 本解释器的多元乘法只发射一次 mul，乘法一律写成二元嵌套
      (push palr (* 255.0 (* 9.0 (* u (* t (* t t))))))
      (push palg (* 255.0 (* 15.0 (* (* u u) (* t t)))))
      (push palb (* 255.0 (* 8.5 (* (* u (* u u)) t))))
      (set! i (+ i 1))
    })))

;; ---- 绘制几何 --------------------------------------------------------------

(define pass_geom
  (lambda ()
    (define s (/ span W))
    (set! pdx s)
    (set! cx0 (+ cre (* (- (* blk 0.5) W2) s)))
    (set! cy0 (- cim (* (- (* blk 0.5) CH2) s)))
    ;; 关于实轴对称（cim==0）且屏高为偶数时只算上半屏并镜像到下半屏；
    ;; 任意分辨率的奇/非整除高度走整屏绘制，行末由 seg 按 row_max 裁剪。
    (if (and (== sym 1) (== (mod CH 2) 0))
        {
          (set! MIRROR 1)
          (set! row_max (Math.floor (/ CH 2.0)))
        }
        {
          (set! MIRROR 0)
          (set! row_max CH)
        })))

;; ---- 一段渲染（至多 CHUNK 个块；返回 1 = 本行结束）------------------------
;; **热循环纪律**（实测结论，改这段前务必读）：
;;   · 本解释器里 lambda 体内的局部变量编译为 load_slot/store_slot（按槽下标直取），
;;     而模块级变量在 lambda 内是"自由变量"：每次读要沿闭包链做**绑定表线性扫描**，
;;     每次写还要复制闭包对象（见 vendor/Animac 的 op_load/op_set/am_closure_set_*）。
;;     实测一次自由变量读 ≈ 150ns、写 ≈ 700ns，而槽读写 ≈ 4ns —— 热循环里差 40~170 倍。
;;     故本段把游标与常量全部先取进局部槽（每段一次），循环里只碰局部变量。
;;   · 同理，热循环里**不调用任何 Scheme 闭包**（简单调用本身就是一次自由变量解引用
;;     加一次闭包帧分配）。所以"冲出同色色块"的绘制代码在这里出现了两遍（行内一处、
;;     段末一处）：宁可重复这几行，也不每换一种颜色付一次调用开销。
;;   · native 调用（(Gfx.fill_rect)）同样是贵的一档（按名字查表 + 分配），所以同色的
;;     相邻块要合并成一条 fill_rect：初始视野整幅图只有 ~2400 条 fill_rect。

(define seg
  (lambda ()
    (define lbx bx)
    (define lby by)
    (define lrunx run_x)
    (define lrunn run_n)
    (define lstep pdx)
    (define lax cx0)
    (define lay cy0)
    (define lw W)
    (define lch CH)
    (define lm MIRROR)
    (define lrowmax row_max)
    (define lblk blk)
    (define lh 0)
    (define limax it_max)
    (define lir IN_R)
    (define lig IN_G)
    (define lib IN_B)
    (define lpr palr)
    (define lpg palg)
    (define lpb palb)
    (define k 0)
    (define done 0)
    (define fr 0)
    (define fg 0)
    (define fb 0)
    (define y0 0.0)
    (define yy 0.0)
    (define q25 0.0)
    (define x0 0.0)
    (define xinc 0.0)
    (define xm 0.0)
    (define xp 0.0)
    (define q 0.0)
    (define x 0.0)
    (define y 0.0)
    (define x2 0.0)
    (define y2 0.0)
    (define i 0)
    (define n 0)
    (if (< (- lrowmax lby) lblk)
        (set! lh (- lrowmax lby))
        (set! lh lblk))
    (if (< lh 1) (set! lh 1) #f)
    (set! y0 (- lay (* lby lstep)))
    ;; y0 在同一行内不变：y0² 与心形判定的右端项提前算好（每块省两次乘法）
    (set! yy (* y0 y0))
    (set! q25 (* 0.25 yy))
    (set! x0 (+ lax (* lbx lstep)))
    ;; 块中心横向步进（块宽 × 像素步长）——每块一次加法代替一次乘加
    (set! xinc (* lblk lstep))
    (while (and (== done 0) (< k CHUNK))
      {
        (set! xm (- x0 0.25))
        (set! q (+ (* xm xm) yy))
        (if (<= (* q (+ q xm)) q25)
            ;; 主心形内部：必然不逃逸
            (set! n limax)
            {
              (set! xp (+ x0 1.0))
              (if (<= (+ (* xp xp) yy) 0.0625)
                  ;; 周期 2 圆盘内部
                  (set! n limax)
                  {
                    (set! x 0.0) (set! y 0.0) (set! x2 0.0) (set! y2 0.0) (set! i 0)
                    (while (< i limax)
                      {
                        (set! y (+ (* 2.0 (* x y)) y0))
                        (set! x (+ (- x2 y2) x0))
                        (set! x2 (* x x))
                        (set! y2 (* y y))
                        (set! i (+ i 1))
                        (if (> (+ x2 y2) 4.0) break)
                      })
                    (set! n i)
                  })
            })
        ;; 与上一块同色（同迭代次数）→ 延长色块；否则先冲出上一色块。
        ;; 无待冲色块时 lrunn 为 -1，而 n 恒 ≥ 0，故一个判等即可
        (if (== n lrunn)
            #f
            {
              (if (>= lrunx 0)
                  {
                    (if (>= lrunn limax)
                        { (set! fr lir) (set! fg lig) (set! fb lib) }
                        {
                          (set! fr (get_item lpr lrunn))
                          (set! fg (get_item lpg lrunn))
                          (set! fb (get_item lpb lrunn))
                        })
                    (Gfx.fill_rect lrunx lby (- lbx lrunx) lh fr fg fb)
                    (if (== lm 1)
                        (Gfx.fill_rect lrunx (- lch (+ lby lh)) (- lbx lrunx) lh fr fg fb)
                        #f)
                  }
                  #f)
              (set! lrunn n)
              (set! lrunx lbx)
            })
        (set! lbx (+ lbx lblk))
        (set! x0 (+ x0 xinc))
        (if (>= lbx lw) { (set! lbx lw) (set! done 1) })
        (set! k (+ k 1))
      })
    ;; 段末/行末：冲出尾部色块（同上，重复一遍以省一次调用）
    (if (>= lrunx 0)
        {
          (if (>= lrunn limax)
              { (set! fr lir) (set! fg lig) (set! fb lib) }
              {
                (set! fr (get_item lpr lrunn))
                (set! fg (get_item lpg lrunn))
                (set! fb (get_item lpb lrunn))
              })
          (Gfx.fill_rect lrunx lby (- lbx lrunx) lh fr fg fb)
          (if (== lm 1)
              (Gfx.fill_rect lrunx (- lch (+ lby lh)) (- lbx lrunx) lh fr fg fb)
              #f)
          (set! lrunx -1)
          (set! lrunn -1)
        }
        #f)
    (if (== done 1) (set! lbx 0) #f)
    (set! bx lbx)
    (set! by lby)
    (set! run_x lrunx)
    (set! run_n lrunn)
    done))

;; ---- 一拍渲染：按时间预算跑若干段，跑完一档就换下一档 ----------------------

(define render_tick
  (lambda ()
    (define t0 (System.timestamp))
    (define stop 0)
    ;; 本拍会向满屏画布写块（含底栏虚拟区），状态文字需在静态后干净重画一次
    (set! cap_dirty 1)
    (while (and (== rendering 1) (== stop 0))
      {
        (if (== (seg) 1)
            {
              (set! by (+ by blk))
              (if (>= by row_max)
                  {
                    (set! by 0)
                    (set! pass (+ pass 1))
                    (if (or (>= pass npass) (and (== coarse 1) (>= pass 1)))
                        {
                          (set! rendering 0)
                          (if (== coarse 0)
                              { (set! t_last (- (System.timestamp) t_start)) (cap_build t_last) (report) }
                              #f)
                          (set! hud_dirty 1)
                        }
                        {
                          (set! blk (get_item passes pass))
                          (pass_geom)
                          (set! run_x -1)
                          (set! run_n -1)
                        })
                  }
                  #f)
            }
            #f)
        (if (> (- (System.timestamp) t0) BUDGET) (set! stop 1))
      })
    (set! cpu_ms (+ cpu_ms (- (System.timestamp) t0)))))

;; ---- 视野操作 --------------------------------------------------------------

;; 重新从头绘制（视野/质量/迭代数变化时调用）
(define restart
  (lambda ()
    (set! pass 0)
    (set! blk (get_item passes 0))
    (set! by 0)
    (set! bx 0)
    (set! run_x -1)
    (set! run_n -1)
    (set! rendering 1)
    (set! t_start (System.timestamp))
    (set! cpu_ms 0)
    (pass_geom)
    (set! hud_dirty 1)))

;; 平移：手指往右拖（dx>0）→ 画面内容跟手右移 → 视野中心左移
(define pan_by
  (lambda (dx dy)
    (define s (/ span W))
    (set! cre (- cre (* dx s)))
    (set! cim (+ cim (* dy s)))
    (set! sym (if (== cim 0.0) 1 0))))

;; 以画面上的 (px,py) 为不动点缩放 f 倍（f>1 放大）。
;; 已顶到缩放上/下限时直接返回：否则每点一次都会白重绘一整幅（上限处尤其烦人）。
(define zoom_at
  (lambda (px py f)
    (define s (/ span W))
    (define pr (+ cre (* (- px W2) s)))
    (define pi (- cim (* (- py CH2) s)))
    (define ns (/ span f))
    (define kk 0.0)
    (if (< ns SPAN_MIN) (set! ns SPAN_MIN) #f)
    (if (> ns SPAN0) (set! ns SPAN0) #f)
    (if (== ns span)
        #f
        {
          (set! kk (/ ns span))
          (set! cre (+ pr (* (- cre pr) kk)))
          (set! cim (+ pi (* (- cim pi) kk)))
          (set! span ns)
          (set! sym (if (== cim 0.0) 1 0))
          (update_iter)
          (restart)
        })))

;; ---- 迭代上限 / 质量 ------------------------------------------------------

(define set_iter
  (lambda (v)
    (if (== v it_max)
        #f
        {
          (set! it_max v)
          (build_pal)
          (cap_build -1)
          (set! hud_dirty 1)
        })))

;; 自动模式：迭代数随缩放倍率增长（每放大一档多给一点，上限 IT_MAX）
(define update_iter
  (lambda ()
    (define z 1.0)
    (define v 40.0)
    (if (== it_auto 1)
        {
          (set! z (/ SPAN0 span))
          (set! v (+ 40.0 (* 24.0 (Math.log2 z))))
          (if (< v IT_MIN) (set! v IT_MIN) #f)
          (if (> v IT_MAX) (set! v IT_MAX) #f)
          (set_iter (Math.floor (+ v 0.5)))
        }
        #f)))

;; 手动循环迭代数（转到手动模式后不再随缩放自动变化）：
;; 取预设表里**第一个大于当前值**的档（已到顶则回到表首），比固定轮转更符合直觉
(define cycle_iter
  (lambda ()
    (define i 0)
    (define found 0)
    (define v 0)
    (set! it_auto 0)
    (while (< i (length it_list))
      {
        (set! v (get_item it_list i))
        (if (and (== found 0) (> v it_max)) { (set! found 1) (set_iter v) } #f)
        (set! i (+ i 1))
      })
    (if (== found 0) (set_iter (get_item it_list 0)) #f)
    (restart)))

(define reset_view
  (lambda ()
    (set! cre CRE0)
    (set! cim CIM0)
    (set! span SPAN0)
    (set! sym 1)
    (set! it_auto 1)
    (update_iter)
    (restart)))

(define set_quality
  (lambda (i)
    (set! qi (mod i 3))
    (set! passes (get_item q_list qi))
    (set! npass (length passes))
    (restart)))

;; ---- 底栏（虚拟布局区：按钮/状态文字叠加在满屏画布上，不画整条底色）-------

;; 按钮控件只借用 BTN.track 的按下/松开边沿与命中逻辑；绘制在本文件按显式 PM
;; 字号与当前按钮矩形完成（支持任意字号，且标签墨迹在按钮内垂直居中）。
(define b_out (BTN.make "－" 2 220 24 13))
(define b_in (BTN.make "＋" 28 220 24 13))
(define b_rst (BTN.make "复位" 54 220 40 13))
(define b_it (BTN.make "40" 96 220 40 13))
(define b_q (BTN.make "标准" 138 220 40 13))

;; ---- 版面现算（启动一次；从后台/设置页返回时经 EX.on_resume 再算一次）------
(define layout_calc
  (lambda ()
    {
      (define ok 1)
      (define wout 0)
      (define win 0)
      (define wrest 0)
      (define wit 0)
      (define wq 0)
      (define endx 0)
      (define bhraw 0)
      (set! KS (/ (+ 0.0 PM) 12.0))
      (set! K (min2 (max2 SC KS) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (metrics)

      ;; 顶栏 / 底栏等高 = round(1.6 × 中号行高)，下限容下墨高与「退出」按钮
      (set! BAR_H (max2 (rnd (* 1.6 LH))
                        (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h))))
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- SH BOT_H))

      ;; 画布铺满整屏（虚拟栏区不缩减/遮挡主内容）
      (set! W2 (/ (+ 0.0 SW) 2.0))
      (set! CH SH)
      (set! CH2 (/ (+ 0.0 CH) 2.0))

      (set! PH (max2 1 (u 2)))
      (set! BTN_PAD (u 4))
      (set! BTN_RAD (max2 1 (rnd (* 3.0 K))))
      (set! BTN_GAP (u 2))
      (set! BTN_MX (u 2))
      (set! DRAG_T (max2 1 (rnd (* 6.0 K))))

      ;; 按钮宽 = max(320x240 基准比例宽, 标签实测宽 + 两侧留白)；高 = max(基准高, 墨高+上下 1px)
      (set! wout (max2 (u 24) (+ (tw "－") (* 2 BTN_PAD))))
      (set! win (max2 (u 24) (+ (tw "＋") (* 2 BTN_PAD))))
      (set! wrest (max2 (u 40) (+ (tw "复位") (* 2 BTN_PAD))))
      (set! wit (max2 (u 40) (+ (tw "40") (* 2 BTN_PAD))))
      (set! wq (max2 (u 40) (+ (tw "标准") (* 2 BTN_PAD))))
      (set! bhraw (max2 (u 13) (+ IH (* 2 (max2 1 (u 1))))))
      (set! BH (min2 bhraw (max2 1 (- BAR_H (* 2 (max2 1 (u 1)))))))
      (if (< BH 1) (set! BH 1) #f)

      (set! BX0 BTN_MX)
      (set! BW0 wout)
      (set! BX1 (+ (+ BX0 BW0) BTN_GAP))
      (set! BW1 win)
      (set! BX2 (+ (+ BX1 BW1) BTN_GAP))
      (set! BW2 wrest)
      (set! BX3 (+ (+ BX2 BW2) BTN_GAP))
      (set! BW3 wit)
      (set! BX4 (+ (+ BX3 BW3) BTN_GAP))
      (set! BW4 wq)
      (set! endx (+ BX4 BW4))
      (set! BTN_Y (+ BOT_Y (Math.floor (/ (- BAR_H BH) 2.0))))

      (set! HUD_X (+ endx (u 6)))
      (set! HUD_MAXW (- (- SW HUD_X) (u 2)))
      (if (< HUD_MAXW 0) (set! HUD_MAXW 0) #f)
      (set! HUD_TY (vcen BOT_Y BOT_H))
      (set! HUD_TW (max2 1 (tw "×1 40it")))

      ;; 同步控件命中矩形（BTN.track 用）
      (BTN.set_pos b_out BX0 BTN_Y) (BTN.set_size b_out BW0 BH)
      (BTN.set_pos b_in BX1 BTN_Y) (BTN.set_size b_in BW1 BH)
      (BTN.set_pos b_rst BX2 BTN_Y) (BTN.set_size b_rst BW2 BH)
      (BTN.set_pos b_it BX3 BTN_Y) (BTN.set_size b_it BW3 BH)
      (BTN.set_pos b_q BX4 BTN_Y) (BTN.set_size b_q BW4 BH)

      ;; 放得下吗？放不下就逐 px 收小有效字号（下限 8，见 layout_init）
      (if (> endx (- SW (u 2))) (set! ok 0) #f)
      (if (< HUD_MAXW HUD_TW) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) SW) (set! ok 0) #f)
      (if (> BAR_H SH) (set! ok 0) #f)
      ok
    }))

(define diag_layout
  (lambda () {
    (display "[mb] layout screen=") (display SW) (display "x") (display SH)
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
    (display " hud=") (display HUD_X) (display ",") (display HUD_TY)
    (display ",") (display HUD_TW) (display ",") (display HUD_MAXW)
    (display " btn=") (display BTN_Y) (display ",") (display BH)
    (display ",") (display BTN_RAD)
    (display " btns=")
    (display BX0) (display ",") (display BTN_Y) (display ",") (display BW0) (display ",") (display BH) (display ";")
    (display BX1) (display ",") (display BTN_Y) (display ",") (display BW1) (display ",") (display BH) (display ";")
    (display BX2) (display ",") (display BTN_Y) (display ",") (display BW2) (display ",") (display BH) (display ";")
    (display BX3) (display ",") (display BTN_Y) (display ",") (display BW3) (display ",") (display BH) (display ";")
    (display BX4) (display ",") (display BTN_Y) (display ",") (display BW4) (display ",") (display BH)
    (display " prog=") (display PH)
    (display " blocks=")
    (display BLK8) (display ",") (display BLK4) (display ",")
    (display BLK2) (display ",") (display BLK1)
    (display " drag=") (display DRAG_T)
    (newline)
    #t
  }))

(define layout_init
  (lambda ()
    {
      (define done 0)
      (set! SW (max2 1 (rnd (Gfx.width))))
      (set! SH (max2 1 (rnd (Gfx.height))))
      (set! W SW)
      (set! H SH)
      (set! SX (/ (+ 0.0 SW) DW))
      (set! SY (/ (+ 0.0 SH) DH))
      (set! SC (max2 0.01 (min2 SX SY)))
      (set! PMW (clampv (rnd (Gfx.font_role_px 1)) 8 48))
      (set! PM PMW)
      ;; 质量档块尺寸随画布等比缩放（保持相对视觉粒度与块数量级）
      (set! SB (max2 0.05 SC))
      (set! BLK8 (max2 1 (rnd (* 8.0 SB))))
      (set! BLK4 (max2 1 (rnd (* 4.0 SB))))
      (set! BLK2 (max2 1 (rnd (* 2.0 SB))))
      (set! BLK1 (max2 1 (rnd (* 1.0 SB))))
      (build_quality)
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
      (set! passes (get_item q_list qi))
      (set! npass (length passes))
      (diag_layout)
      #t
    }))

(define cap_build
  (lambda (ms)
    (define z (/ SPAN0 span))
    (define s (String.concat "×" (String.atom_to_string z)))
    (if (>= ms 0)
        (set! s (String.concat s (String.concat " " (String.concat (String.atom_to_string ms) "ms"))))
        #f)
    (set! cap (String.concat s (String.concat " " (String.concat (String.atom_to_string it_max) "it"))))))

;; 诊断行（端到端回归/性能探针按它断言，也便于用户在浏览器控制台看本机多快）：
;;   zoom 缩放倍数、it 迭代上限、q 质量档、npass 细化档数、wall 整轮墙钟、cpu 整轮计算
(define report
  (lambda ()
    {
      (display "[mb] zoom=") (display (/ SPAN0 span))
      (display " it=") (display it_max)
      (display " q=") (display qi)
      (display " npass=") (display npass)
      (display " wall=") (display t_last)
      (display " cpu=") (display cpu_ms)
      (newline)
    }))

;; 自绘按钮：圆角底板 + 显式 PM 字号标签（墨迹在按钮内垂直/水平居中）
(define draw_btn
  (lambda (b label x y w h)
    (define maxw (- w (* 2 BTN_PAD)))
    (define shown "")
    (define tww 0)
    (if (BTN.armed b)
        (Gfx.rounded_rect x y w h BTN_RAD BTN_RAD BTN_RAD BTN_RAD 96 156 226 1)
        (Gfx.rounded_rect x y w h BTN_RAD BTN_RAD BTN_RAD BTN_RAD 24 26 34 1))
    (if (< maxw 1)
        (set! shown "")
        (set! shown (clip_px label maxw)))
    (if (> (String.length shown) 0)
        {
          (set! tww (tw shown))
          (Gfx.draw_text_px PM shown
              (+ x (max2 0 (Math.floor (/ (- w tww) 2.0))))
              (vcen y h)
              225 228 235)
        }
        #f)
    #t))

;; 底栏整绘（虚拟布局区，不画整条底色；只画按钮与状态文字）
(define draw_hud
  (lambda ()
    (draw_btn b_out "－" BX0 BTN_Y BW0 BH)
    (draw_btn b_in "＋" BX1 BTN_Y BW1 BH)
    (draw_btn b_rst "复位" BX2 BTN_Y BW2 BH)
    (draw_btn b_it (String.atom_to_string it_max) BX3 BTN_Y BW3 BH)
    (draw_btn b_q (get_item q_name qi) BX4 BTN_Y BW4 BH)
    ;; 状态文字直接叠加在满屏画布上，没有底栏底色可擦除：绝不在同一背景上反复叠画，
    ;; 只在画布绘制结束（rendering=0）后、且画布/文字刚被改写（cap_dirty=1）时画一次。
    (if (and (== rendering 0) (== cap_dirty 1))
        {
          (if (> HUD_MAXW 0)
              (if (> (String.length cap) 0)
                  (Gfx.draw_text_px PM (clip_px cap HUD_MAXW) HUD_X HUD_TY 150 168 200)
                  #f)
              #f)
          (set! cap_dirty 0)
        }
        #f)))

;; 进度条（屏幕底边，厚度随 K 缩放）：绘制中每拍更新；不覆盖底栏按钮
(define draw_progress
  (lambda ()
    (set! progress (/ (+ pass (/ by row_max)) npass))
    (Gfx.fill_rect 0 (- H PH) (* W progress) PH 96 156 226)))

;; ---- 输入：底栏按钮 + 画布手势 --------------------------------------------

(define drag 0)                ; 1 = 画布手势进行中
(define moved 0)               ; 手指累计移动量（像素）
(define lx 0) (define ly 0)    ; 上一拍的触点

(define handle_touch
  (lambda ()
    (define dx 0)
    (define dy 0)
    ;; 底栏按钮：(BTN.track) 会吞掉落在按钮上的按下/松开沿，画布手势就收不到那一下
    (if (BTN.track b_out) (zoom_at W2 CH2 0.5) #f)
    (if (BTN.track b_in) (zoom_at W2 CH2 2.0) #f)
    (if (BTN.track b_rst) (reset_view) #f)
    (if (BTN.track b_it) (cycle_iter) #f)
    (if (BTN.track b_q) (set_quality (+ qi 1)) #f)
    ;; 画布手势
    (if (Touch.take_press)
        (if (< (Touch.y) CH)
            {
              (set! drag 1)
              (set! moved 0)
              (set! lx (Touch.x))
              (set! ly (Touch.y))
            }
            #f)
        #f)
    (if (== drag 1)
        (if (Touch.is_pressed)
            {
              (set! dx (- (Touch.x) lx))
              (set! dy (- (Touch.y) ly))
              (set! moved (+ moved (+ (Math.abs dx) (Math.abs dy))))
              (if (>= moved DRAG_T)
                  {
                    (set! lx (Touch.x))
                    (set! ly (Touch.y))
                    (pan_by dx dy)
                    (set! coarse 1)
                    (restart)
                  }
                  #f)
            }
            {
              (Touch.take_release)
              (set! drag 0)
              (if (>= moved DRAG_T)
                  { (set! coarse 0) (restart) }
                  (zoom_at (Touch.x) (Touch.y) 2.0))
            })
        #f)))

;; ---- 输入：键盘（浏览器物理键盘 / Nano-Pod 十六键）------------------------

(define handle_keys
  (lambda ()
    (define k 0)
    (define stop 0)
    (define s 16.0)
    (set! s (* 16.0 SC))
    (while (== stop 0)
      {
        (set! k (Key.take_press))
        (if (== k 0)
            (set! stop 1)
            {
              (if (or (== k 43) (== k 61) (== k 32)) (zoom_at W2 CH2 2.0) #f)
              (if (or (== k 45) (== k 95)) (zoom_at W2 CH2 0.5) #f)
              (if (or (== k 114) (== k 82)) (reset_view) #f)
              (if (or (== k 105) (== k 73)) (cycle_iter) #f)
              (if (== k 1) { (pan_by 0.0 s) (restart) } #f)
              (if (== k 2) { (pan_by 0.0 (- 0.0 s)) (restart) } #f)
              (if (== k 3) { (pan_by s 0.0) (restart) } #f)
              (if (== k 4) { (pan_by (- 0.0 s) 0.0) (restart) } #f)
            })
      })))

;; ---- 每拍 ----------------------------------------------------------------

(define has_key 0)

;; "留下"/恢复后的整屏重绘（退出确认框是宿主画的，关闭后要自己盖回去）。
;; 同时丢掉在途手势：确认框打开期间手指已抬起，若还留着 drag=1，下一拍会把那次
;; 迟到松开当成一次点按（= 凭空放大一次）。与 (Touch.drop_inflight) 同一哲学。
(define redraw
  (lambda ()
    {
      (set! drag 0)
      (set! moved 0)
      (set! coarse 0)
      (restart)
      (render_tick)
      (draw_hud)
      (EX.draw_button)
      (Gfx.refresh)
      (set! hud_dirty 0)
    }))

;; 从后台/设置页恢复（字号可能已变）：重算版面并整屏重绘
(define relayout
  (lambda ()
    {
      (layout_init)
      (redraw)
    }))

(define prev_tp #f)

(define tick
  (lambda () {
    (define tp #f)
    (define drew 0)
    (EX.check)
    (if (== has_key 1) (handle_keys) #f)
    (handle_touch)
    ;; 按下/松开会让按钮高亮变化 → 底栏需要重画
    (set! tp (Touch.is_pressed))
    (if (== tp prev_tp)
        #f
        { (set! prev_tp tp) (set! hud_dirty 1) })
    (if (== rendering 1) (render_tick) #f)
    ;; 画布铺满整屏，底栏控件/文字与右上角「退出」按钮都叠加在画布上，细化绘制期间
    ;; 会被新画的色块盖住 → 绘制中每拍都补画底栏（整轮画完/交互变化时也会补一次）。
    (if (or (== hud_dirty 1) (== rendering 1))
        { (draw_hud) (set! hud_dirty 0) (set! drew 1) }
        #f)
    (if (== rendering 1) { (draw_progress) (set! drew 1) } #f)
    (if (== drew 1)
        {
          (EX.draw_button)
          (Gfx.refresh)
        }
        #f)
  }))

;; ---- 启动 ----------------------------------------------------------------

(define _timer 0)

;; 先安装退出按钮（记录屏幕尺寸/字号并定文案），再算版面（拿 EX.btn_h 作栏高下限）
;; 退出语义：硬 A/ESC → 宿主全局退出确认框（见 app/lib/exit.scm）；确认 → 销毁本 App，
;; 留下 → 调 redraw 擦掉对话框残影。
(EX.install_with redraw)
(EX.on_resume relayout)
(layout_init)
(Gfx.clear)
(update_iter)                  ; 按初始视野定迭代数（并建表）
(build_pal)
(cap_build -1)
(set! has_key (if (Key.is_available) 1 0))
(restart)
(render_tick)                  ; 首拍先给出最粗的一整张图
(draw_hud)
(EX.draw_button)
(Gfx.refresh)
(set! hud_dirty 0)
(set! _timer (System.set_interval 16 (lambda () (tick))))
