;; ============================================================================
;; 液态玻璃（Liquid Glass）—— 灵机应用程序（唯一入口，双算法）
;;
;; 运行环境：灵机（Animac）解释器 + Nano Gfx / Math / String / Touch / Fs / System 本地库
;; 玻璃区域：圆形圆盘，触屏可拖动；底图同 app/ripple.scm（wallpaper/wp.png）。
;; 可调参数（面板七个滑块）：尺寸 / 斜面 / 弯曲 / 色散 / 放大 / 磨砂 / 受光。
;;
;; 本 App 是**唯一入口**（原 app/glass.scm 的逐像素实现与 app/glass_fast.scm 的加速实现
;; 已合并为这一个文件），底部「算法」按钮在两套等价实现间切换：
;;   · 加速（默认）：逐像素内层循环在 C 侧，(native Glass) 的 (Glass.lens …)；
;;   · 参考：逐像素内层循环在 Scheme 侧，库 app/lib/glass_ref.scm 的 (draw_lens) ——
;;     即原 app/glass.scm 的整份实现（2026-12-07 原样搬迁；着色器、参数、UI、交互、
;;     诊断行一字未改）。
;; 两者输出**逐像素相同**（同状态帧缓冲逐字节一致，见"二"）。参考实现一拍 ~1s
;;（WASM），只作对照/验收，不适合日常拖动；切换时界面给一条提示。
;;
;; 分工：本文件负责底图与 5 级 mip 链、七个参数与派生量、几何、UI/参数面板/选图、
;; 物理与交互、诊断行、加速版渲染，以及把同一拍的场景量交给参考实现（见"五"）；
;; app/lib/glass_ref.scm 只提供参考实现的着色器原语与 (draw_lens)（其余同名定义
;; 随原文件一并保存在那里，不参与运行）。
;;
;; ----------------------------------------------------------------------------
;; 一、为什么要把逐像素内层循环搬到 C 侧（实测数据）
;;
;;   WASM-GUI 目标（headless Chromium + llos_gui.wasm，320×240，默认参数）：
;;
;;     参考实现（原 app/glass.scm，逐像素照抄着色器）        1086 ms/拍 ≈ 0.8 fps
;;     本 App 的**纯 Scheme 版**（已把模块级全局读、22 次/像素
;;       lambda 调用、取来即丢的通道全部消掉之后的极限）      730 ms/拍 ≈ 1.4 fps
;;     本版（内层循环在 (native Glass)）                   5~6 ms/拍 → 拖动实测 29 fps
;;                                                        （上屏节奏受 33ms 定时器限制）
;;
;;   纯 Scheme 那 730 ms 的账：灵机逐指令成本 ≈ 72 ns（空循环 50000 次 18 ms 实测），
;;   而着色器每像素 ~350 次标量浮点运算会被编成 ~1000 条 IL ⇒ 每像素 ~72 µs、
;;   整盘 8820 像素 ~630 ms。10 fps 的预算是 100 ms/拍 ⇒ 整盘只能花 ~1.4M 条 IL，
;;   即约 140 条 IL/像素；而"逐像素一致"要求的 7 点 × 3 通道三线性采样，光取值
;;   与双线性加权就 ≥120 条 IL/像素。**"逐像素一致 + ≥10fps"在纯 Scheme 里不可兼得**，
;;   这是算术事实（历史上十四轮/十七轮用"近似"换到了 27fps / 11.7fps，代价是镜内
;;   平均差 0.8~3.8/255）。
;;
;;   所以本版按项目既有的分工把它做成"薄 C / 重 Scheme"（与 (native Raster) 水池
;;   软光栅、(native Audio) 声谱 FFT 同一取舍：**只有内层循环**进 C）：
;;     · C 侧（infer/am_native_Glass.c，一个函数 (Glass.lens …)）：逐像素的三线性
;;       采样、色散三角窗加权、受光/薄雾/边缘 alpha、与底图合成、写像素；
;;     · Scheme 侧（本文件）：底图与 5 级 mip 链的构建、七个参数与派生量、几何、
;;       UI/参数面板/选图、物理与交互、诊断行——与参考实现（app/lib/glass_ref.scm）
;;       一行不差。
;;
;; ----------------------------------------------------------------------------
;; 二、逐像素一致的保证（改这里之前务必读）
;;
;;   灵机的浮点值每次存进操作数栈都被截掉低 5 位尾数（低 5 位是类型标签），
;;   即"每次算术都被量化"。C 侧用同一个量化（gl_q）逐值复刻，并照抄：
;;     · 表达式树与运算顺序（浮点不可结合）；
;;     · 常量字面量（0.6667 / 0.3333 / 0.7071 / 0.45 …——它们在灵机里也是量化的）；
;;     · Math.* 的算法（double 求值后转 am_float_t）；mip 取整口径（行先取整再乘
;;       行跨度，列的小数交给 (get_item) 四舍五入）；四次 clamp；与底图合成后的
;;       (Math.floor (+ 0.5 …))。
;;   本文件的职责因此只剩下"把同样的实参交给后端"。
;;
;; ----------------------------------------------------------------------------
;; 三、成本与边界
;;
;;   · 5~6 ms/拍，与圆盘位置/参数无关（每像素的 C 工作量固定）；实测拖动 29 fps
;;     （App 的节拍是 33ms，即 30fps 上限，所以继续压每拍耗时也不会更快）；
;;   · 静止画面仍零开销：只有圆心/参数/面板/触摸状态变化才重画（redraw 条件与原版一致）；
;;   · 几何类滑块拖动时每拍仍是 ~20 ms（纯 Scheme 版曾因"参数变要重建定表"而变慢，
;;     本版没有定表——表只在启动/换底图时建一次）。
;;
;; ----------------------------------------------------------------------------
;; 四、解释器约束（manual.md + doc/AGENTS.md，逐条遵守）
;;   · 算术运算符**恒二元**；没有一元取负（写 (- 0 x)）、没有 max/min/abs；
;;   · 没有 let/list/map/append；块内 define 提升到 lambda 体首部；
;;   · 只有 #f 是假；Math.PI 是函数；列表下标按四舍五入；
;;   · 顶层 '() 是模块级静态槽：建表一律 (cons 0 '()) 后 pop 掉哑元素；
;;   · 一维扁平下标取整的陷阱：底图表是行优先一维表，下标 = 列 + 行·w。
;;
;; ----------------------------------------------------------------------------
;; 五、算法切换（两套等价实现，底部「算法」按钮）
;;
;;   ALGO = 0（默认，加速）：(Glass.lens …) —— 逐像素着色器在 C 侧；
;;   ALGO = 1（参考）      ：(GR.scene …) 把**同一拍**的场景实参与 mip 链注入
;;                           app/lib/glass_ref.scm，再 (GR.draw_lens) 逐像素在 Scheme 侧。
;;   实参顺序与 (Glass.lens …) 完全一致（同一个 GX/GY/RAD/DEPTH/…），因此两条路径的
;;   输出逐像素相同：切换只换执行者，不换算式、不换参数、也不换 UI/交互。
;;   参考实现一拍 ~1s（WASM），只作对照/验收；切回加速版即恢复正常帧率。
;;
;; 诊断行（每 400ms 一条，供端到端脚本断言；末位 a= 为当前算法 0=加速 / 1=参考）：
;;   [glass] x=.. y=.. r=.. pr=.. k=.. ms=.. p=尺寸/斜面/弯曲/色散/放大/磨砂/受光 a=..
;; ============================================================================

;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Diag)
(native Glass)

(import EX "app/lib/exit.scm")   ; 硬 A/ESC / 右上角按钮 → 全局退出确认
(import FP "app/lib/filepicker.scm")   ; 可复用文件选择器（左下「底图」按钮 → 选底图）
(import GR "app/lib/glass_ref.scm")    ; 参考实现（原 app/glass.scm 原样搬迁；「算法」按钮切到它）

;; ---- 画布 / 路径 ------------------------------------------------------------

;; 底图（默认与 app/ripple.scm 同一个文件；左下「底图」按钮可换成资源根下任意图片）
(define IMG "wallpaper/wp.png")
(define SW (Gfx.width))
(define SH (Gfx.height))
(define TICK_MS 33)

;; ---- 版面：320×240 + 中号 12px / 行高 15 为设计基准，layout_init 现算 ----------
;; 320×240 基准上的几何（其余量均为相对于屏宽/屏高或字体行高的比例）：
;;   顶栏 / 底栏 / 参数面板页眉高 = round(1.6 × 中号行高)（下限：容下退出按钮），栏内文字按墨迹盒、
;;     按钮按矩形垂直居中；右上角「退出」经 (EX.set_bar_h) 同栏居中；
;;   底栏三枚按钮：高 = 行高 + 4 设计 px（基准 19）、宽 = 标签宽 + 左右各 11 设计 px
;;     （基准 46）、左边距/间距 4、贴底、在底栏内垂直居中；
;;   参数面板：页眉 + 七行滑块（行高 = 中号行高）+ 底部 5 设计 px；轨道 x 按屏宽
;;     84..236 / 320 与 236/320 比例，标签 x=8、数值 x=244 同比例；旋钮半径 4 设计 px；
;;   提示条：按钮条上方 26 设计 px，高 = 墨高 + 上下 3 设计 px，文字墨迹居中；
;;   玻璃圆盘与物理边界按分辨率比例 SC=min(W/320,H/240) 缩放（参数表仍存设计值）。
(define DW 320.0)
(define DH 240.0)
(define SX 1.0)                  ; SW / 320
(define SY 1.0)                  ; SH / 240
(define SC 1.0)                  ; min(SX, SY)：画布/玻璃视觉几何比例
(define K 1.0)                   ; max(SC, PM/12) 上限 SY：控件厚度比例
(define KS 1.0)                  ; PM / 12（字号比例）
(define PMW 12)                  ; 宿主语义中号 px
(define PM 12)                   ; 有效中号 px（极端字号下逐 px 收小，下限 8）
(define PLW 16)                  ; 宿主语义大号 px
(define PL 16)                   ; 有效大号 px（错误页标题）
(define LHM 15)                  ; 中号行高
(define INKM 11)                 ; 中号墨高（「中」基线上高 + 下深）
(define LHL 18)                  ; 大号行高
(define INKL 13)                 ; 大号墨高
(define BAR_H 24)                ; 顶栏 / 底栏 / 面板页眉高 = round(1.6 × LHM)，下限 EX.btn_h
(define TOP_H 24)                ; 顶栏高（= BAR_H）
(define BOT_H 24)                ; 底栏高（= BAR_H）
(define BOT_Y 216)               ; 底栏上沿
(define PANEL_Y 106)             ; 参数面板上沿
(define PANEL_H 134)             ; 参数面板高
(define PANEL_PAD_B 5)           ; 面板底部留白
(define ROW_Y0 130)              ; 首个滑块行上沿
(define ROW_H 15)                ; 滑块行高
(define TX0 84.0)                ; 滑轨左端
(define TX1 236.0)               ; 滑轨右端
(define VALUE_X 244.0)           ; 数值文字左端
(define LABEL_X 8.0)             ; 滑块标签左端
(define TITLE_X 8.0)             ; 面板标题左端
(define KNOB_R 4.0)              ; 滑块旋钮半径
(define TRACK_TH 1)              ; 滑轨线宽
(define COL_X 268)               ; 「收起」按钮矩形
(define COL_Y 110)
(define COL_W 46)
(define COL_H 15)
(define COL_PAD 11)              ; 按钮标签左右留白
(define BTN_N 3)                 ; 底部按钮数（参数 / 底图 / 算法）
(define BTN_GAP 4)               ; 按钮间距
(define BTN_MX 4)                ; 左边距
(define BTN_PAD 11)              ; 按钮标签左右留白
(define BTN_W 46)                ; 按钮宽
(define BTN_H 19)                ; 按钮高
(define BTN_Y 218)               ; 按钮上沿（底栏内垂直居中）
(define MSG_Y 190)               ; 提示条上沿（底栏上沿 − 26 设计 px）
(define MSG_H 17)                ; 提示条高（墨高 + 上下各 3 设计 px）
(define MSG_PADX 5)              ; 提示文字左留白
(define MSG_EXTRA 8)             ; 提示条左右内边距合计（基准 8）
(define MSG_PADY 3)              ; 提示条上下留白
(define INIT_POS 0)              ; 1 = 初始圆心已按分辨率设过

;; 可选的底图扩展名（stb_image 能解码的常见格式，与 app/album.scm 的 ext_ok 同口径）。
;; 文件选择器的过滤串是"逗号分隔、不带点"（见 app/lib/fsx.scm 的 ext_match）。
(define IMG_EXTS "png,jpg,jpeg,bmp,gif,tga")

;; 轻量提示（换底图的结果，底部一行文字），到 MSGT 后自动消失
(define MSG "")
(define MSGT 0.0)

;; ---- 小工具 -----------------------------------------------------------------

(define mx (lambda (a b) (if (> a b) a b)))
(define mn (lambda (a b) (if (< a b) a b)))
(define absf (lambda (x) (if (< x 0.0) (- 0 x) x)))
(define cl01 (lambda (x) (if (< x 0.0) 0.0 (if (> x 1.0) 1.0 x))))

;; 定小数位格式化（Math.to_fixed 在 32 位宿主上会把 0.55 印成 0.549999）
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

(define smoothstep
  (lambda (t)
    (if (< t 0.0) 0.0 (if (> t 1.0) 1.0 (* t (* t (- 3.0 (* 2.0 t))))))))

;; ---- 版面工具（文本度量 / 设计 px 比例 / 墨迹垂直居中 / 按宽裁剪） -------------

;; 设计 px → 屏幕 px：厚度/边距/圆角按 K 缩放（0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (mx 1 (Math.round (* n K))))))
;; 文本像素宽（向宿主实测；非基准分辨率下是比例字体，不能按 7/12 估算）
(define tw (lambda (s) (Gfx.text_width_px PM s)))
;; 字模行高 / 墨高（「中」U+4E2D 的基线上高 + 下深）
(define line_h_of
  (lambda (px fb)
    {
      (define fi (Gfx.font_info_px px))
      (if (list? fi) (mx 1 (Math.round (get_item fi 2))) fb)
    }))
(define ink_h_of
  (lambda (px fb)
    {
      (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
      (if (list? gm) (mx 1 (Math.round (+ (get_item gm 1) (get_item gm 2)))) fb)
    }))
(define metrics
  (lambda ()
    {
      (set! LHM (line_h_of PM 15))
      (set! INKM (ink_h_of PM 11))
      (set! LHL (line_h_of PL 18))
      (set! INKL (ink_h_of PL 13))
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

;; ---- mip 链（5 级）：每级的行跨度 / 行数 / 采样缩放 / 三张通道表 -----------------

(define NLV 5)
(define SR 0.0)                  ; seen() 的输出寄存器
(define SG 0.0)
(define SB 0.0)
(define R0 0.0)                  ; 前半段暂存（两级 mip 线性插值用）
(define G0 0.0)
(define B0 0.0)

;; ---- 参数（滑块：尺寸/斜面/弯曲/色散/放大/磨砂 + 受光）----------------------
;; 列表顺序：尺寸 / 斜面 / 弯曲 / 色散 / 放大 / 磨砂 / 受光

(define SLIDER_N 7)
(define PV '())
(define SMIN '())
(define SMAX '())
(define SSTEP '())
(define SNAME '())
(define SPREC '())
(define SEL -1)                  ; 正在拖的滑块下标（-1 = 没在拖）

;; ---- 派生参数（apply_params 重算）-------------------------------------------

(define RAD 52.0)                ; 玻璃半径 R
(define DEPTH 28.6)              ; 斜面宽度 depth（px）
(define REACH 24.3)              ; 着色器的 bend（= 边缘最大内拉位移，px）
(define ZOOM 1.29)
(define DISP 1.4)
(define SPLIT 0.28)              ; 0.2·dispersion
(define SOFT 0.0)                ; log2(max(1, 2.5·frost))
(define FROST 0.0)
(define SHINE 0.8)               ; 边缘受光强度（默认 0.8，按住 1.0）
(define TINT (/ 8.0 255.0))      ; 玻璃薄雾：3% 白
(define LX 1.5)                  ; light.x
(define LZ 7.28)                 ; light.z = max(1.5, 0.07·直径)

;; ---- 状态 -------------------------------------------------------------------

(define GX 120.0)
(define GY 128.0)
(define X0 120.0)                ; 上一拍圆心（算拖动速度）
(define Y0 128.0)
(define DGX -9999.0)             ; 上次**画**下来时的圆心/半径（判断是否需要重画）
(define DGY -9999.0)
(define DRAD -1.0)
(define VX 0.0)
(define VY 0.0)
(define GRAB 0)
(define OFFX 0.0)
(define OFFY 0.0)
(define GLD 0)                   ; 1 = 正在滑向 TGX/TGY
(define TGX 0.0)
(define TGY 0.0)
(define TPREV 0)
(define PPRESS 0)
(define PRESS 0.0)
(define TX 0.0)
(define TY 0.0)
(define PANEL 0)                 ; 1 = 参数面板打开
(define FORCE 1)                 ; 1 = 下一拍强制整幅重画
(define ALGO 0)                  ; 0 = 加速（native Glass）/ 1 = 参考（lib/glass_ref.scm 逐像素）
(define bgok 0)                  ; 1 = mip 链可用
(define FRAMES 0)
(define MS0 0)
(define MST 0)
(define TK0 0)                   ; 上一拍起点（算 dt）
(define TKPREV 0)
(define DMS0 0)                  ; 诊断行的时间节流
(define LCOMP 0)                 ; 本拍是否重画（诊断用）

;; ============================================================================
;; 一、参数 → 派生量
;; ============================================================================

(define pv (lambda (i) (get_item PV i)))

(define apply_params
  (lambda () {
    (define size (pv 0))
    ;; 参数表存 320×240 基准下的设计值，屏幕 px 几何按分辨率比例 SC 缩放
    (set! RAD (* (* size 0.5) SC))
    (set! DEPTH (mn (* (pv 1) RAD) (* 36.0 SC)))
    (set! REACH (* 0.5 (* (pv 2) DEPTH)))
    (set! DISP (pv 3))
    (set! SPLIT (* 0.2 DISP))
    (set! ZOOM (pv 4))
    (set! FROST (pv 5))
    (set! SOFT (Math.log2 (mx 1.0 (* 2.5 FROST))))
    (set! SHINE (* (pv 6) (+ 1.0 (* 0.25 PRESS))))
    (set! LX (* 1.5 SC))
    (set! LZ (* (mx 1.5 (* 0.07 size)) SC))
  }))

;; ============================================================================
;; 二、渲染：整幅一次性交给逐像素后端（加速版 = native Glass / 参考版 = lib/glass_ref.scm）
;;
;; 后端签名（见 infer/am_native_Glass.h）：
;;   (Glass.lens lvw lvh lvsc lvr lvg lvb gx gy rad depth reach zoom split soft shine
;;               lx lz tint sw sh)
;; 全部实参就是 app/glass.scm（现 app/lib/glass_ref.scm）里同名的那些量与表——逐像素
;; 的算式、取整口径、clamp 语义一字未改，只是执行者从解释器换成了 C。
;; 参考实现走同一个实参列表（先是 (GR.scene …) 注入，再 (GR.draw_lens)），因此两套
;; 算法的输入逐值相同（见头部“五”）。
;; ============================================================================

(define draw
  (lambda () {
    (Gfx.draw_image IMG 0 0 SW SH)     ; 底图（玻璃外的区域 + 边缘 1px 由它托底）
    (if (== bgok 1)
        (if (== ALGO 0)
            (Glass.lens LVW LVH LVSC LVR LVG LVB
                        GX GY RAD DEPTH REACH ZOOM SPLIT SOFT SHINE LX LZ TINT SW SH)
            { (GR.scene LVW LVH LVSC LVR LVG LVB
                        GX GY RAD DEPTH REACH ZOOM SPLIT SOFT SHINE LX LZ TINT SW SH)
              (GR.draw_lens) })
        #f)
    (if (== PANEL 1) (draw_panel) (draw_buttons))
    (draw_msg)
  }))


;; ============================================================================
;; 五、底图 mip 链：画上屏 → 用 (Gfx.read_row) 读回 → 逐级 2×2 盒式平均
;;
;; 不再依赖任何"底图像素数据文件"：图形层提供帧缓冲读回后，App 自己把底图先画到
;; 屏幕上（(Gfx.draw_image)），再按行读回像素，随后在 Scheme 里建出 5 级 mip。
;; 逐级平均用**四舍五入到整数**（(sum+2)/4），这样参考实现（tools/glass_ref.py）
;; 用同样的整数平均就能逐位对齐。
;;
;; 级尺寸：320×240 → 160×120 → 80×60 → 40×30 → 20×15（共 102,300 像素）。
;; ============================================================================

(define LVW '())         ; 每级列数（第 0 项 = L0）
(define LVH '())         ; 每级行数
(define LVSC '())        ; 每级采样缩放（1, 1/2, …）
(define LVR '())         ; 每级的 R 通道表（列表套列表）
(define LVG '())
(define LVB '())
(define DNR '())         ; box_down 的输出（三张新表）
(define DNG '())
(define DNB '())

;; 从某一级的三张通道表做 2×2 盒式平均，结果写进 DNR/DNG/DNB
(define box_down
  (lambda (srcR srcG srcB w h)
    {
      (define nw (Math.floor (/ w 2.0)))
      (define nh (Math.floor (/ h 2.0)))
      (define dr (cons 0 '()))
      (define dg (cons 0 '()))
      (define db (cons 0 '()))
      (pop dr) (pop dg) (pop db)
      (define y 0)
      (while (< y nh) {
        (define x 0)
        (define i0 (* (* 2.0 y) w))
        (define i1 (+ i0 w))
        (while (< x nw) {
          (define c0 (* 2.0 x))
          (define c1 (+ c0 1.0))
          (define p00 (+ i0 c0))
          (define p01 (+ i0 c1))
          (define p10 (+ i1 c0))
          (define p11 (+ i1 c1))
          ;; 四舍五入到整数（(sum+2)/4 的等价写法），保证与参考实现逐位一致
          (push dr (Math.floor (+ 0.5 (* 0.25 (+ (+ (get_item srcR p00) (get_item srcR p01))
                                                 (+ (get_item srcR p10) (get_item srcR p11)))))))
          (push dg (Math.floor (+ 0.5 (* 0.25 (+ (+ (get_item srcG p00) (get_item srcG p01))
                                                 (+ (get_item srcG p10) (get_item srcG p11)))))))
          (push db (Math.floor (+ 0.5 (* 0.25 (+ (+ (get_item srcB p00) (get_item srcB p01))
                                                 (+ (get_item srcB p10) (get_item srcB p11)))))))
          (set! x (+ x 1))
        })
        (set! y (+ y 1))
      })
      (set! DNR dr)
      (set! DNG dg)
      (set! DNB db)
    }))

;; 建链：底图 1:1 画上屏 → 逐行读回像素（L0）→ 逐级盒式平均出 L1..L4
(define build_mips
  (lambda () {
    (Gfx.draw_image IMG 0 0 SW SH)
    (define r0 (cons 0 '()))
    (define g0 (cons 0 '()))
    (define b0 (cons 0 '()))
    (pop r0) (pop g0) (pop b0)
    (define y 0)
    (define ok 1)
    (while (and (< y SH) (== ok 1)) {
      (define row (Gfx.read_row y))
      (if (null? row)
          (set! ok 0)
          {
            (define x 0)
            (while (< x SW) {
              (define o (* x 3))
              (push r0 (get_item row o))
              (push g0 (get_item row (+ o 1)))
              (push b0 (get_item row (+ o 2)))
              (set! x (+ x 1))
            })
          })
      (set! y (+ y 1))
    })
    (if (== ok 0)
        (set! bgok 0)
        {
          (set! LVR (cons r0 '()))
          (set! LVG (cons g0 '()))
          (set! LVB (cons b0 '()))
          (set! LVW (cons SW '()))
          (set! LVH (cons SH '()))
          (set! LVSC (cons 1.0 '()))
          (define w SW)
          (define h SH)
          (define sc 1.0)
          (while (< (length LVR) NLV) {
            (define lv (- (length LVR) 1))
            (box_down (get_item LVR lv) (get_item LVG lv) (get_item LVB lv) w h)
            (set! w (Math.floor (/ w 2.0)))
            (set! h (Math.floor (/ h 2.0)))
            (set! sc (* sc 0.5))
            (push LVR DNR)
            (push LVG DNG)
            (push LVB DNB)
            (push LVW w)
            (push LVH h)
            (push LVSC sc)
          })
          (set! bgok 1)
        })
  }))

;; ============================================================================
;; 六、版面现算 + 参数面板 / 底部按钮 / 提示条
;;
;; 以 320×240 + 中号 12px / 行高 15 的版面比例为设计基准：宽度方向按 SW/320、竖向
;; 行量跟中号行高、厚度/边距按 K=max(SC,PM/12)（上限 SH/240）。极端字号下 layout_init
;; 逐 px 收小有效 PM（下限 8），保证面板、按钮与右上角「退出」都放得下。
;; ============================================================================

;; 对当前 PM 计算一遍全部几何；返回 1 = 放得下，0 = 需要 layout_init 收小字号
(define layout_calc
  (lambda ()
    {
      (define title_w 0)
      (define lmax 0)
      (define vmax 0)
      (define slot 0)
      (define ok 1)
      (set! KS (/ (+ 0.0 PM) 12.0))
      (set! K (mn (mx SC KS) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (metrics)

      ;; ---- 顶栏 / 底栏 / 面板页眉：高 = round(1.6 × 中号行高)（下限：容下退出按钮）----
      (set! BAR_H (mx (Math.round (* 1.6 LHM)) (Math.round EX.btn_h)))
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- SH BOT_H))

      ;; ---- 底栏按钮：在底栏内矩形垂直居中，标签再在按钮内墨迹居中 ----
      (set! BTN_GAP (u 4))
      (set! BTN_MX (u 4))
      (set! BTN_PAD (u 11))
      (set! lmax (mx (tw "参数") (mx (tw "底图") (mx (tw "加速") (tw "参考")))))
      (set! slot (Math.floor (/ (- (- SW (* 2 BTN_MX)) (* BTN_GAP (- BTN_N 1))) BTN_N)))
      (if (< slot 1) (set! slot 1) #f)
      (set! BTN_W (Math.round (mn (+ lmax (* 2 BTN_PAD)) slot)))
      (set! BTN_H (Math.round (mn BAR_H (+ LHM (u 4)))))
      (if (< BTN_H 1) (set! BTN_H 1) #f)
      (set! BTN_Y (+ BOT_Y (Math.floor (/ (- BAR_H BTN_H) 2))))

      ;; ---- 提示条：底栏上沿 − 26 设计 px；高 = 墨高 + 上下各 3 设计 px ----
      (set! MSG_PADX (u 5))
      (set! MSG_EXTRA (u 8))
      (set! MSG_PADY (u 3))
      (set! MSG_H (+ INKM (* 2 MSG_PADY)))
      (set! MSG_Y (mx TOP_H (- BOT_Y (u 26))))

      ;; ---- 参数面板：页眉（= 栏高）+ 七行滑块（行高 = 中号行高）+ 底部留白 ----
      (set! PANEL_PAD_B (u 5))
      (set! ROW_H (mx LHM (+ INKM (* 2 (u 1)))))
      (set! PANEL_H (+ (+ BAR_H (* ROW_H SLIDER_N)) PANEL_PAD_B))
      (set! PANEL_Y (- SH PANEL_H))
      (set! ROW_Y0 (+ PANEL_Y BAR_H))

      ;; ---- 面板横向：轨道/数值按 320 基准的屏宽比例，边距按 K ----
      (set! LABEL_X (u 8))
      (set! TITLE_X (u 8))
      (set! TX0 (Math.round (* (* 1.0 SW) (/ 84.0 320.0))))
      (set! TX1 (Math.round (* (* 1.0 SW) (/ 236.0 320.0))))
      (set! VALUE_X (Math.round (* (* 1.0 SW) (/ 244.0 320.0))))
      (set! KNOB_R (mx 1.5 (* 4.0 K)))
      (set! TRACK_TH (mx 1 (Math.round K)))

      ;; ---- 面板页眉右上的「收起」按钮（矩形在页眉内垂直居中）----
      (set! COL_PAD (u 11))
      (set! COL_W (Math.round (+ (tw "收起") (* 2 COL_PAD))))
      (set! COL_H LHM)
      (set! COL_X (- (- SW (u 6)) COL_W))
      (set! COL_Y (+ PANEL_Y (Math.floor (/ (- BAR_H COL_H) 2))))

      ;; ---- 放得下吗？ ----
      (set! title_w (tw "液态玻璃 · 参数"))
      (set! vmax (mx (tw "120") (mx (tw "3.00") (mx (tw "12.0") (tw "0.80")))))
      (if (> (+ (+ TITLE_X title_w) (u 6)) COL_X) (set! ok 0) #f)
      (if (> (+ lmax (* 2 (u 4))) slot) (set! ok 0) #f)
      (if (> (+ (+ LABEL_X lmax) (u 6)) TX0) (set! ok 0) #f)
      (if (> (+ VALUE_X vmax) (- SW (u 4))) (set! ok 0) #f)
      (if (< PANEL_Y (+ TOP_H (u 4))) (set! ok 0) #f)
      (if (< COL_X 0) (set! ok 0) #f)
      (if (< TX1 (+ TX0 1)) (set! ok 0) #f)
      ok
    }))

;; 版面诊断行（e2e / 宿主回归据此核对几何，不写死基准坐标）
(define diag_layout
  (lambda () {
    (display "[glass] layout screen=") (display SW) (display "x") (display SH)
    (display " sc=") (display (Math.to_fixed SC 3))
    (display " k=") (display (Math.to_fixed K 3))
    (display " pmw=") (display PMW) (display " pm=") (display PM)
    (display " pl=") (display PL)
    (display " lh=") (display LHM) (display " ih=") (display INKM)
    (display " bar=") (display BAR_H) (display " top=") (display TOP_H)
    (display " bot=") (display BOT_H) (display " boty=") (display BOT_Y)
    (display " ex=") (display (Math.round EX.btn_w)) (display ",")
    (display (Math.round EX.btn_h)) (display ",") (display (Math.round EX.btn_y))
    (display " panel=") (display PANEL_Y) (display ",") (display PANEL_H)
    (display " row=") (display ROW_Y0) (display ",") (display ROW_H)
    (display " track=") (display TX0) (display ",") (display TX1)
    (display " col=") (display COL_X) (display ",") (display COL_Y)
    (display ",") (display COL_W) (display ",") (display COL_H)
    (display " btn=") (display BTN_Y) (display ",") (display BTN_H)
    (display ",") (display BTN_W)
    (display " msg=") (display MSG_Y) (display ",") (display MSG_H)
    (newline)
    #t
  }))

;; 版面初始化（启动 / 从后台或设置页恢复时重算；分辨率是编译期常量，字号可变）
(define layout_init
  (lambda () {
    (define done 0)
    (set! SW (mx 1 (Math.round (Gfx.width))))
    (set! SH (mx 1 (Math.round (Gfx.height))))
    (set! SX (/ (+ 0.0 SW) 320.0))
    (set! SY (/ (+ 0.0 SH) 240.0))
    (set! SC (mx 0.01 (mn SX SY)))
    (set! PMW (mx 8 (mn 48 (Math.round (Gfx.font_role_px 1)))))
    (set! PLW (mx 8 (mn 48 (Math.round (Gfx.font_role_px 2)))))
    (set! PM PMW)
    (set! PL (mx PLW PMW))
    ;; 先让 exit.scm 以当前宿主字号算好按钮几何（btn_h 是栏高下限）
    (EX.set_bar_h 0)
    (while (== done 0)
      {
        (set! done (layout_calc))
        (if (== done 1)
            #f
            (if (> PM 8)
                { (set! PM (- PM 1)) (set! PL (mx PL PM)) }
                (set! done 1)))
      })
    (EX.set_bar_h BAR_H)
    ;; 首次初始化：圆心按 320×240 基准的相对位置（120/320, 128/240）落到实际屏幕
    (if (== INIT_POS 0)
        {
          (set! INIT_POS 1)
          (set! GX (* 120.0 SX))
          (set! GY (* 128.0 SY))
          (set! X0 GX)
          (set! Y0 GY)
          (set! TGX GX)
          (set! TGY GY)
        }
        #f)
    (set! LX (* 1.5 SC))
    (diag_layout)
    #t
  }))

;; 第 i 枚按钮的左边界
(define btn_x (lambda (i) (+ BTN_MX (* i (+ BTN_W BTN_GAP)))))

;; 第 i 枚按钮的文字（第 3 枚显示**当前**算法）
(define btn_label
  (lambda (i)
    (if (== i 0) "参数" (if (== i 1) "底图" (if (== ALGO 0) "加速" "参考")))))

;; 触点命中的按钮下标（-1 = 没命中）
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
    (define s "")
    (define tw1 0)
    (while (< i BTN_N) {
      (set! s (btn_label i))
      (set! tw1 (tw s))
      (Gfx.rounded_rect (btn_x i) BTN_Y BTN_W BTN_H (u 6) (u 6) (u 6) (u 6) 0 0 0 120)
      (Gfx.draw_text_px PM s
          (Math.round (+ (btn_x i) (mx 0 (Math.floor (/ (- BTN_W tw1) 2.0)))))
          (vcen BTN_Y BTN_H)
          235 240 248)
      (set! i (+ i 1))
    })
  }))

;; 算法切换（底部「算法」按钮）：0 = 加速（native Glass）/ 1 = 参考（lib/glass_ref.scm）。
;; **只换执行者**：状态、参数、几何、mip 链一概不动，所以切过去仍是同一幅画面。
(define toggle_algo
  (lambda () {
    (set! ALGO (if (== ALGO 0) 1 0))
    (set! PANEL 0)
    (set! SEL -1)
    (set! GRAB 0)
    (set! MSG (if (== ALGO 0) "算法：加速版（C 内层循环）" "算法：参考实现（逐像素 Scheme，较慢）"))
    (set! MSGT (+ (Diag.ms) 2000))
    (set! FORCE 1)
  }))

;; 底部提示行（换底图/切算法的结果，约 2s 后自动消失；未激活时不画）
;; y 由底栏上沿推算（MSG_Y = BOT_Y − 26 设计 px），换分辨率时不会飘到屏幕中间。
(define draw_msg
  (lambda ()
    (if (and (> MSGT 0.0) (< (Diag.ms) MSGT))
        {
          (define w (+ (tw MSG) MSG_EXTRA))
          (define bw (Math.round (mn w (mx 1 (- SW (u 4))))))
          (define bx (Math.floor (/ (- SW bw) 2.0)))
          (define maxw (mx 1 (- bw MSG_EXTRA)))
          (define show (clip_px MSG maxw))
          (Gfx.rounded_rect bx MSG_Y bw MSG_H (u 5) (u 5) (u 5) (u 5) 0 0 0 200)
          (Gfx.draw_text_px PM show (+ bx MSG_PADX) (vcen MSG_Y MSG_H) 235 240 250)
        }
        #f)))

(define draw_slider
  (lambda (i y)
    {
      (define v (pv i))
      (define lo (get_item SMIN i))
      (define hi (get_item SMAX i))
      (define f (cl01 (/ (- v lo) (- hi lo))))
      (define kx (+ TX0 (* f (- TX1 TX0))))
      (define ky (+ y (Math.round (* ROW_H 0.5))))
      (define kxi (Math.round kx))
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
    (Gfx.rounded_rect 0 PANEL_Y SW PANEL_H (u 8) (u 8) 0 0 12 14 18 226)
    (Gfx.draw_text_px PM "液态玻璃 · 参数" TITLE_X (vcen PANEL_Y BAR_H) 150 196 240)
    (Gfx.rounded_rect COL_X COL_Y COL_W COL_H (u 4) (u 4) (u 4) (u 4) 60 62 74 255)
    (Gfx.draw_text_px PM "收起"
        (+ COL_X (mx 0 (Math.floor (/ (- COL_W cw) 2.0))))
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
            (set! FORCE 1)
          }
          #f)
    }))

;; ============================================================================
;; 七、输入：拖玻璃 / 点空白滑过去 / 参数面板
;; ============================================================================

(define dist2
  (lambda (px py)
    (+ (* (- px GX) (- px GX)) (* (- py GY) (- py GY)))))

(define row_of
  (lambda (y)
    (if (< y ROW_Y0)
        -1
        {
          (define i (Math.floor (/ (- y ROW_Y0) ROW_H)))
          (if (and (>= i 0) (< i SLIDER_N)) i -1)
        })))

;; 触屏：**边沿用锁存**（Touch.take_press / take_release），电平用于"按住拖动"。
;; 这一拍很贵（逐像素着色器 0.2~0.4s），一次快速点按的按下+松开可能落在两拍之间：
;; 只看电平会整拍漏掉（早期实测"点了没反应"就是这个）。take_press/take_release 是
;; 宿主在两次采样之间锁存的沿，读后清零，所以亚帧点按也能被这一拍吃到。
(define handle_touch
  (lambda () {
    (define tx (Touch.x))
    (define ty (Touch.y))
    (define lvl (Touch.is_pressed))
    (define pe (Touch.take_press))
    (define re (Touch.take_release))
    (define press_edge (or pe (and lvl (== TPREV 0))))
    (define release_edge (or re (and (not lvl) (== TPREV 1))))
    (if press_edge { (set! TX tx) (set! TY ty) } #f)

    ;; ---- 按下沿 ----
    (if press_edge
        (if (== PANEL 1)
            (if (>= ty PANEL_Y)
                (if (and (>= tx COL_X) (< tx (+ COL_X COL_W)) (< ty (+ (+ PANEL_Y BAR_H) (u 2))))
                    { (set! PANEL 0) (set! SEL -1) }
                    {
                      (set! SEL (row_of ty))
                      (if (>= SEL 0) (slider_set SEL tx) #f)
                    })
                { (set! PANEL 0) (set! SEL -1) })
            { (define bi (hit_button tx ty))     ;; 点底部的哪枚按钮（-1 = 不是按钮）
              ;; ① 参数：开面板（玻璃太靠下时先把它顶上去）
              (if (== bi 0)
                  {
                    (set! PANEL 1)
                    (set! SEL -1)
                    (set! GRAB 0)
                    (if (> (+ GY RAD) (- PANEL_Y (* 4.0 SC)))
                        { (set! TGX GX) (set! TGY (- PANEL_Y (+ RAD (* 6.0 SC)))) (set! GLD 1) }
                        #f)
                  }
                  #f)
              ;; ② 底图：选图（选择器活动期间本 App 让出节拍）
              (if (== bi 1)
                  { (set! PANEL 0) (set! SEL -1) (set! GRAB 0) (start_picker) }
                  #f)
              ;; ③ 算法：加速 / 参考两套实现切换
              (if (== bi 2) (toggle_algo) #f)
              ;; ④ 不是按钮：盘内 → 拖动，盘外 → 滑过去
              (if (== bi -1)
                  (if (< (dist2 tx ty) (* (+ RAD (* 10.0 SC)) (+ RAD (* 10.0 SC))))
                      {
                        (set! GRAB 1)
                        (set! OFFX (- GX tx))
                        (set! OFFY (- GY ty))
                        (set! GLD 0)
                        (set! VX 0.0)
                        (set! VY 0.0)
                        (set! GX tx)
                        (set! GY ty)
                      }
                      {
                        (set! GRAB 0)
                        (set! TGX tx)
                        (set! TGY ty)
                        (set! GLD 1)
                      })
                  #f) })
        #f)

    ;; ---- 按住：跟手 / 拖滑块 ----
    (if lvl
        (if (== SEL -1)
            (if (== GRAB 1) { (set! GX (+ tx OFFX)) (set! GY (+ ty OFFY)) } #f)
            (slider_set SEL tx))
        #f)

    ;; ---- 松开沿 ----
    (if release_edge
        {
          (if (== GRAB 1) { (set! VX (* VX 0.7)) (set! VY (* VY 0.7)) } #f)
          (set! GRAB 0)
          (set! SEL -1)
          (set! TPREV 0)
        }
        (set! TPREV (if lvl 1 0)))
  }))

(define physics
  (lambda () {
    ;; 一拍可能 0.3~0.6s（逐像素着色器），所以滑行/惯性按**真实毫秒**推进而不是按拍：
    ;; 滑行用 60ms 时间常数做指数逼近，惯性按 dt/33ms 缩放速度，衰减也按时间。
    (define dms (mx 1.0 (mn 120.0 (- (Diag.ms) TK0))))
    (define kk (Math.exp (* -0.0166667 dms)))       ; e^(-dt/60ms)
    (define sk (* 0.0333333 dms))
    (define damp (Math.pow 0.9 sk))
    (if (== TPREV 0)
        {
          (if (== GLD 1)
              {
                (define ddx (- TGX GX))
                (define ddy (- TGY GY))
                (if (and (< (absf ddx) (* 0.7 SC)) (< (absf ddy) (* 0.7 SC)))
                    { (set! GX TGX) (set! GY TGY) (set! GLD 0) }
                    {
                      (set! GX (+ GX (* ddx (- 1.0 kk))))
                      (set! GY (+ GY (* ddy (- 1.0 kk))))
                    })
              }
              #f)
          (if (or (> (absf VX) (* 0.35 SC)) (> (absf VY) (* 0.35 SC)))
              {
                (set! GX (+ GX (* VX sk)))
                (set! GY (+ GY (* VY sk)))
                (set! VX (* VX damp))
                (set! VY (* VY damp))
              }
              { (set! VX 0.0) (set! VY 0.0) })
        }
        #f)
    ;; 速度归一到"每 33ms 的像素数"（本实现一拍可能几百毫秒，直接用 px/拍 会得到巨大的
    ;; 甩出速度：松手一甩圆盘就飞出屏幕）。
    (if (== GRAB 1)
        {
          (define vr (/ 33.0 dms))
          (set! VX (+ (* VX 0.55) (* 0.45 (* (- GX X0) vr))))
          (set! VY (+ (* VY 0.55) (* 0.45 (* (- GY Y0) vr))))
        }
        #f)
    (define m (* 14.0 SC))
    (if (< GX m) { (set! GX m) (set! VX 0.0) } #f)
    (if (> GX (- SW m)) { (set! GX (- SW m)) (set! VX 0.0) } #f)
    (if (< GY m) { (set! GY m) (set! VY 0.0) } #f)
    (if (> GY (- SH m)) { (set! GY (- SH m)) (set! VY 0.0) } #f)
    (define pt (if (and (== TPREV 1) (== SEL -1) (== GRAB 1)) 1.0 0.0))
    (set! PRESS (+ PRESS (* (- pt PRESS) (- 1.0 kk))))
    (if (< (absf (- pt PRESS)) 0.01) (set! PRESS pt) #f)
  }))

;; ============================================================================
;; 七点五、底图选择（可复用组件 app/lib/filepicker.scm，做法同 app/album.scm /
;;         app/markdown.scm）
;;
;;   左下「底图」按钮 → (FP.start_at 标题 扩展名 起始目录) 浏览、按扩展名过滤（目录照常
;;   可进）→ 选中即换底图并**重建 mip 链**；取消则原样返回。
;;   组件是"状态机 + 每拍 step"，所以选择器活动期间本 App 的一拍完全让给它：
;;   不采触屏、不物理、不画镜片、**也不调 (EX.check)**（返回请求归组件当"取消"）。
;;   组件不装定时器，活动期间由调用方把节拍从 33ms 提到 (FP.tick_ms) = 16ms
;;   （拖动滚动才跟手），结束后恢复。
;; ============================================================================

;; 路径的目录部分（没有 "/" 时返回 "."）——选择器从**当前底图所在目录**开始浏览
;; （与 app/album.scm 被拉起时"从当前图片所在目录开始"同一取舍）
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
    (FP.start_at "选择底图" IMG_EXTS (dir_of IMG))
    (set_tick (FP.tick_ms))
  }))

;; 选中一张图：换路径 + 重建 mip 链（build_mips 会先把新底图画上屏再读回）。
;; 解不开的文件（错扩展名/坏图）不动原图，只给一条提示。
(define set_base_image
  (lambda (p) {
    (if (null? (Gfx.image_size p))
        {
          (set! MSG (String.concat "无法解码：" p))
          (set! MSGT (+ (Diag.ms) 2200))
        }
        {
          (set! IMG p)
          (build_mips)
          (set! MSG (String.concat "底图已换为 " p))
          (set! MSGT (+ (Diag.ms) 1600))
        })
    (set! FORCE 1)
    (set! DGX -9999.0)
  }))

;; 选择器收尾：触屏电平重新同步给本 App 的状态机，并**取走残留的按下/松开锁存**。
;; 否则"在选择器里按下、回来时才松开"会被当成界面上的一次新生点按（表现为松手后
;; 圆盘莫名滑到刚才点选择器的那一点）。
(define after_picker
  (lambda () {
    (Touch.take_press)
    (Touch.take_release)
    (set! TPREV (if (Touch.is_pressed) 1 0))
    (set! PPRESS TPREV)
    (set! SEL -1)
    (set! GRAB 0)
    (set! FORCE 1)
    (set! DGX -9999.0)
  }))

;; 选择器每拍：0 进行中 / 1 已选中 / 2 已取消
(define tick_picker
  (lambda () {
    (define r (FP.step))
    (if (== r 1)
        {
          (define picked (FP.result))
          (FP.reset)
          (set_tick TICK_MS)          ;; 选择器结束：回到常规节拍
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


;; ============================================================================
;; 八、一拍
;;
;; 逐像素着色器很贵（见头部"成本"），所以**只在画面可能变化时重画**：
;; 触摸中 / 按下量动画 / 滑行 / 惯性 / 圆心或半径变了 / 参数或面板变了（FORCE）。
;; 静止时一拍只做输入采样与 EX.check，开销可以忽略。
;; ============================================================================

(define force_redraw (lambda () (set! FORCE 1)))

;; ---- 节拍：常规 33ms；文件选择器活动期间 16ms（见"七点五"）------------------
;; 一个定时器、两套周期：set_tick 幂等（值没变就不重装定时器）。
(define _timer 0)
(define tick_now TICK_MS)
(define set_tick
  (lambda (ms)
    (if (== ms tick_now)
        #f
        {
          (System.clear_interval _timer)
          (set! _timer (System.set_interval ms on_tick))
          (set! tick_now ms)
        })))

(define on_tick
  (lambda ()
    (if (FP.active)
        (tick_picker)
        (tick))))

(define tick
  (lambda () {
    (set! MS0 (Diag.ms))
    (define dnow (Diag.ms))
    (set! TK0 TKPREV)
    (set! TKPREV dnow)
    (EX.check)
    (set! X0 GX)
    (set! Y0 GY)
    (handle_touch)
    (physics)
    (apply_params)
    ;; 提示条到点：清掉并再画一帧（把它从屏幕上擦掉）
    (if (and (> MSGT 0.0) (> (Diag.ms) MSGT))
        { (set! MSGT 0.0) (set! FORCE 1) }
        #f)
    (define touched TPREV)
    (if (or (== FORCE 1)
            (== touched 1)
            (== PPRESS 1)
            (> PRESS 0.004)
            (== GLD 1)
            (> (absf VX) 0.001)
            (> (absf VY) 0.001)
            (not (== GX DGX))
            (not (== GY DGY))
            (not (== RAD DRAD)))
        {
          (draw)
          (EX.draw_button)
          (Gfx.refresh)
          (set! DGX GX)
          (set! DGY GY)
          (set! DRAD RAD)
          (set! FORCE 0)
        }
        #f)
    (set! PPRESS touched)
    (set! MST (- (Diag.ms) MS0))
    (set! FRAMES (+ FRAMES 1))
    (if (> (- (Diag.ms) DMS0) 400)
        {
          (set! DMS0 (Diag.ms))
          (display "[glass] x=") (display (Math.round GX))
          (display " y=") (display (Math.round GY))
          (display " r=") (display (Math.round RAD))
          (display " pr=") (display (Math.round (* 100.0 PRESS)))
          (display " k=") (display PANEL)
          (display " ms=") (display MST)
          (display " p=") (display (Math.round (pv 0)))
          (display "/") (display (fmt_num (pv 1) 2))
          (display "/") (display (fmt_num (pv 2) 2))
          (display "/") (display (fmt_num (pv 3) 2))
          (display "/") (display (fmt_num (pv 4) 2))
          (display "/") (display (fmt_num (pv 5) 1))
          (display "/") (display (fmt_num (pv 6) 2))
          (display " a=") (display ALGO)
          (newline)
        }
        #f)
  }))

;; ============================================================================
;; 九、底图读不到时的错误画面（文案风格同 ripple）
;; ============================================================================

(define draw_error
  (lambda () {
    (define x0 (u 6))
    (define maxw (mx 1 (- SW (* 2 x0))))
    (define y1 (Math.round (* (* 1.0 SH) (/ 100.0 240.0))))
    (define y2 (Math.round (* (* 1.0 SH) (/ 120.0 240.0))))
    (define y3 (Math.round (* (* 1.0 SH) (/ 220.0 240.0))))
    (define err_s (String.concat "读取 " (String.concat IMG " 失败")))
    (Gfx.clear)
    (Gfx.draw_text_px PL "液态玻璃" x0 (vcen_l 0 BAR_H) 255 255 255)
    (Gfx.draw_text_px PM (clip_px err_s maxw) x0 y1 255 80 80)
    (Gfx.draw_text_px PM (clip_px "请将图片放入资源根目录" maxw) x0 y2 180 180 180)
    (Gfx.draw_text_px PM "A返回" x0 y3 180 180 180)
    (EX.draw_button)
    (Gfx.refresh)
  }))

(define error_tick
  (lambda () {
    (EX.check)
    (draw_error)
  }))

;; ============================================================================
;; 十、启动
;; ============================================================================

(define sliders_init
  (lambda () {
    (define lo (cons 0 '()))
    (define hi (cons 0 '()))
    (define st (cons 0 '()))
    (define nm (cons 0 '()))
    (define pr (cons 0 '()))
    (define vv (cons 0 '()))
    (pop lo) (pop hi) (pop st) (pop nm) (pop pr) (pop vv)
    ;;          尺寸            斜面            弯曲             色散            放大             磨砂            受光
    (push lo 60.0)  (push hi 120.0) (push st 2.0)  (push nm "尺寸") (push pr 0.0) (push vv 104.0)
    (push lo 0.05)  (push hi 1.0)   (push st 0.01) (push nm "斜面") (push pr 2.0) (push vv 0.55)
    (push lo -1.0)  (push hi 3.0)   (push st 0.05) (push nm "弯曲") (push pr 2.0) (push vv 1.7)
    (push lo 0.0)   (push hi 3.0)   (push st 0.05) (push nm "色散") (push pr 2.0) (push vv 1.4)
    (push lo 1.0)   (push hi 2.0)   (push st 0.01) (push nm "放大") (push pr 2.0) (push vv 1.29)
    (push lo 0.0)   (push hi 12.0)  (push st 0.5)  (push nm "磨砂") (push pr 1.0) (push vv 0.0)
    (push lo 0.0)   (push hi 1.0)   (push st 0.05) (push nm "受光") (push pr 2.0) (push vv 0.8)
    (set! SMIN lo) (set! SMAX hi) (set! SSTEP st) (set! SNAME nm) (set! SPREC pr) (set! PV vv)
  }))

;; 从后台/设置页恢复：字号可能变过 → 重排版面并强制重画（分辨率是编译期常量）
(define relayout
  (lambda () {
    (layout_init)
    (apply_params)
    (set! FORCE 1)
    (set! DGX -9999.0)
    #t
  }))


;; ============================================================================
;; 十二、滤镜 App 库接口（filter.scm 共用外壳调用；不改变上面的算法/物理/参数）
;; ============================================================================

(define set_metrics
  (lambda (swv shv sxv syv scv pmv plv) {
    (set! SW swv) (set! SH shv)
    (set! SX sxv) (set! SY syv) (set! SC scv)
    (set! PM pmv) (set! PL plv)
    (set! LX (* 1.5 SC))
    (set! K (mn (mx SC (/ (+ 0.0 PM) 12.0)) SY))
    (if (== INIT_POS 0)
        {
          (set! INIT_POS 1)
          (set! GX (* 120.0 SX))
          (set! GY (* 128.0 SY))
          (set! X0 GX) (set! Y0 GY)
          (set! TGX GX) (set! TGY GY)
        }
        #f)
    (set! FORCE 1)
    (set! DGX -9999.0)
  }))

(define init
  (lambda () {
    (sliders_init)
    (apply_params)
    (set! FORCE 1)
    (set! DGX -9999.0)
  }))

(define set_image
  (lambda (p) {
    (set! IMG p)
    (build_mips)
    (set! FORCE 1)
    (set! DGX -9999.0)
  }))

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
    (set! FORCE 1)
  }))

;; 只画底图 + 玻璃（参数面板/底图/提示条/退出按钮由 filter.scm 共用外壳统一绘制）
(define render
  (lambda () {
    (Gfx.draw_image IMG 0 0 SW SH)
    (if (== bgok 1)
        (if (== ALGO 0)
            (Glass.lens LVW LVH LVSC LVR LVG LVB
                        GX GY RAD DEPTH REACH ZOOM SPLIT SOFT SHINE LX LZ TINT SW SH)
            { (GR.scene LVW LVH LVSC LVR LVG LVB
                        GX GY RAD DEPTH REACH ZOOM SPLIT SOFT SHINE LX LZ TINT SW SH)
              (GR.draw_lens) })
        #f)
  }))

;; 触屏画布交互（拖动玻璃 / 点空白滑过去）。面板、滑块、按钮由外壳消费，
;; 只有 active=1（触点归属画布）时本函数才更新玻璃状态。
(define begin_tick
  (lambda () {
    (set! X0 GX)
    (set! Y0 GY)
  }))

(define touch
  (lambda (tx ty lvl pe re active)
    {
      (if (== active 1)
          {
            (define press_edge (or (and pe #t) (and lvl (== TPREV 0))))
            (define release_edge (or (and re #t) (and (not lvl) (== TPREV 1))))
            (if press_edge
                (if (< (dist2 tx ty) (* (+ RAD (* 10.0 SC)) (+ RAD (* 10.0 SC))))
                    {
                      (set! GRAB 1)
                      (set! OFFX (- GX tx))
                      (set! OFFY (- GY ty))
                      (set! GLD 0)
                      (set! VX 0.0)
                      (set! VY 0.0)
                      (set! GX tx)
                      (set! GY ty)
                    }
                    {
                      (set! GRAB 0)
                      (set! TGX tx)
                      (set! TGY ty)
                      (set! GLD 1)
                    })
                #f)
            (if lvl
                (if (== GRAB 1)
                    { (set! GX (+ tx OFFX)) (set! GY (+ ty OFFY)) }
                    #f)
                #f)
            (if release_edge
                {
                  (if (== GRAB 1) { (set! VX (* VX 0.7)) (set! VY (* VY 0.7)) } #f)
                  (set! GRAB 0)
                  (set! TPREV 0)
                }
                (set! TPREV (if lvl 1 0)))
          }
          (set! TPREV 0))
    }))

(define step
  (lambda () {
    (define now (Diag.ms))
    (set! TK0 TKPREV)
    (set! TKPREV now)
    (physics)
    (apply_params)
  }))

(define want_redraw
  (lambda ()
    (if (or (== FORCE 1)
            (== TPREV 1)
            (== PPRESS 1)
            (> PRESS 0.004)
            (== GLD 1)
            (> (absf VX) 0.001)
            (> (absf VY) 0.001)
            (not (== GX DGX))
            (not (== GY DGY))
            (not (== RAD DRAD)))
        1 0)))

(define mark_drawn
  (lambda () {
    (set! DGX GX) (set! DGY GY) (set! DRAD RAD)
    (set! FORCE 0)
  }))

(define end_tick
  (lambda () (set! PPRESS (if (== TPREV 1) 1 0))))

(define algo (lambda () ALGO))

(define fit_above
  (lambda (py) {
    (if (> (+ GY RAD) (- py (* 4.0 SC)))
        {
          (set! TGX GX)
          (set! TGY (- py (+ RAD (* 6.0 SC))))
          (set! GLD 1)
        }
        #f)
    (set! FORCE 1)
  }))

(define print_diag
  (lambda () {
    (display "[glass] x=") (display (Math.round GX))
    (display " y=") (display (Math.round GY))
    (display " r=") (display (Math.round RAD))
    (display " pr=") (display (Math.round (* 100.0 PRESS)))
    (display " k=") (display PANEL)
    (display " p=") (display (Math.round (pv 0)))
    (display "/") (display (fmt_num (pv 1) 2))
    (display "/") (display (fmt_num (pv 2) 2))
    (display "/") (display (fmt_num (pv 3) 2))
    (display "/") (display (fmt_num (pv 4) 2))
    (display "/") (display (fmt_num (pv 5) 1))
    (display "/") (display (fmt_num (pv 6) 2))
    (display " a=") (display ALGO)
    (newline)
  }))
