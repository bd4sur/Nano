;@id=mandelbrot
;@title=曼德博集
;@version=2026-12-04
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

;; ---- 画布与布局 ------------------------------------------------------------
;; 画布高度 CH 取 224：既给底栏留 16px，又能被 2*8=16 整除（上下对称的镜像行需要
;; 半屏 112 行被各档块尺寸（8/4/2/1）整除）。

(define W (Gfx.width))
(define H (Gfx.height))
(define HUD_H 16)
(define CH (- H HUD_H))
(define CH2 (/ CH 2))
(define W2 (/ W 2))
(define HUD_Y CH)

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

(define q_list (cons '(8 4) (cons '(8 4 2) (cons '(8 4 2 1) (cdr '(0))))))
(define q_name (cons "草稿" (cons "标准" (cons "精细" (cdr '(0))))))
(define qi 1)                  ; 默认「标准」：8→4→2
(define passes '(8 4 2))
(define npass 3)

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
    (set! row_max (if (== sym 1) CH2 CH))))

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
    (define lsym sym)
    (define lblk blk)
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
                    (Gfx.fill_rect lrunx lby (- lbx lrunx) lblk fr fg fb)
                    (if (== lsym 1)
                        (Gfx.fill_rect lrunx (- lch (+ lby lblk)) (- lbx lrunx) lblk fr fg fb)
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
          (Gfx.fill_rect lrunx lby (- lbx lrunx) lblk fr fg fb)
          (if (== lsym 1)
              (Gfx.fill_rect lrunx (- lch (+ lby lblk)) (- lbx lrunx) lblk fr fg fb)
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
          (BTN.set_label b_it (String.atom_to_string v))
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
    (BTN.set_label b_q (get_item q_name qi))
    (restart)))

;; ---- 底栏 ----------------------------------------------------------------

(define BH 13)
(define BY (+ HUD_Y 1))

(define b_out (BTN.make "－" 2 BY 24 BH))
(define b_in (BTN.make "＋" 28 BY 24 BH))
(define b_rst (BTN.make "复位" 54 BY 40 BH))
(define b_it (BTN.make "40" 96 BY 40 BH))
(define b_q (BTN.make "标准" 138 BY 40 BH))

(define style_btn
  (lambda (b)
    {
      (BTN.set_font b 1)
      (BTN.set_text_color b 225 228 235)
      (BTN.set_bg b 24 26 34)
      (BTN.set_active_bg b 96 156 226)
      (BTN.set_radius b 3)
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

;; 底栏整绘（只在"需要变"时调用：按住的按钮高亮、缩放/迭代/质量变了、整轮画完）
(define draw_hud
  (lambda ()
    (Gfx.fill_rect 0 HUD_Y W HUD_H 12 14 20)
    (BTN.draw_state b_out (BTN.armed b_out))
    (BTN.draw_state b_in (BTN.armed b_in))
    (BTN.draw_state b_rst (BTN.armed b_rst))
    (BTN.draw_state b_it (BTN.armed b_it))
    (BTN.draw_state b_q (BTN.armed b_q))
    (Gfx.draw_text cap 184 (+ HUD_Y 2) 150 168 200)))

;; 进度条（底边 2px）：绘制中每拍只更新它，不再重画整条底栏（省 ~120 次 native 调用/拍）
(define draw_progress
  (lambda ()
    (set! progress (/ (+ pass (/ by row_max)) npass))
    (Gfx.fill_rect 0 (- H 2) (* W progress) 2 96 156 226)))

;; ---- 输入：底栏按钮 + 画布手势 --------------------------------------------

(define drag 0)                ; 1 = 画布手势进行中
(define moved 0)               ; 手指累计移动量（像素）
(define lx 0) (define ly 0)    ; 上一拍的触点
(define DRAG_T 6)              ; 超过这个位移算拖动，否则松手算点按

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
    ;; 底栏整绘只在需要时做；绘制期间每拍只更新进度条。
    ;; 「退出」按钮压在画布右上角，绘制过程中会被色块盖掉，所以每拍都要补画。
    (if (== hud_dirty 1) { (draw_hud) (set! hud_dirty 0) (set! drew 1) } #f)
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

(Gfx.set_font 1)
(Gfx.clear)
(style_btn b_out)
(style_btn b_in)
(style_btn b_rst)
(style_btn b_it)
(style_btn b_q)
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

;; ---- 退出：硬 A/ESC → 宿主全局退出确认框（见 app/lib/exit.scm）----
;;  确认 → 宿主本帧末销毁本 App；留下 → 继续运行（并调 redraw 擦掉对话框残影）
(EX.install_with redraw)
