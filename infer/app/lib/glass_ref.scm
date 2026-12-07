;; ============================================================================
;; 液态玻璃 · 参考实现（Liquid Glass, reference）—— 灵机 App 库（app/lib/glass_ref.scm）
;;
;; 来源：原 App `infer/app/glass.scm`（2026-12-02 版）**整文件原样搬迁**，着色器、参数、
;; 交互与 UI 逻辑一字未改。它现在是 `infer/app/glass_fast.scm`（唯一入口）的**参考实现**，
;; 由该 App 底部的「算法」按钮切换：
;;   · 加速版（默认）：逐像素内层循环在 C 侧，即 (native Glass) 的 (Glass.lens …)；
;;   · 参考实现（本库）：逐像素内层循环在 Scheme 侧，即下文"一、着色器"的逐条复刻。
;; 两者输出**逐像素相同**（同状态帧缓冲逐字节一致，见 app/glass_fast.scm 头部"二"）。
;;
;; 与原 app/glass.scm 的全部差别（都只为"成为库"所必需，不涉及任何算术/取整/UI 语义）：
;;   1. 元数据三行（;@id= / ;@title= / ;@version=）去掉——本库不是 App，不进主菜单；
;;   2. 原文件的启动段（(EX.install_with …) + 底图检查 + 定时器）包进 (ref_boot)，
;;      **不再自动执行**：App 的节拍、状态机、参数面板、触屏、物理与选图全部由
;;      app/glass_fast.scm 承担（那边的同名定义与本文件逐字相同），本库只提供
;;      "把一拍画出来"的逐像素路径 (draw_lens)；
;;   3. 文件末尾新增 (scene …)，见"十一、库接口"——这是本文件**唯一新增的代码**。
;;
;; 换言之：本文件里的模块级状态/参数面板/触屏/物理/tick/错误页等定义**不参与运行**，
;; 随原文件一并保留，作为参考实现的完整上下文（对照阅读用），可随时整体替换。
;;
;; —— 以下为原 app/glass.scm 的文档块，原样保留 ——

;; 运行环境：灵机（Animac）解释器 + Nano Gfx / Math / String / Touch / Fs / System 本地库
;; 玻璃区域：圆形圆盘，触屏可拖动；底图同 app/ripple.scm（wallpaper/wp.png）。
;; 可调参数（面板七个滑块）：尺寸 / 斜面 / 弯曲 / 色散 / 放大 / 磨砂 / 受光。
;;
;; ----------------------------------------------------------------------------
;; 一、着色器（逐像素，逐条如下）
;;
;;   from   = P − C                     （圆心到该点的向量）
;;   out_   = normalize(from)           （圆盘：径向朝外单位向量）
;;   edge   = |from| − R                （内负外正）
;;   x      = clamp(−edge / depth, 0, 1)                     depth = min(depth参数·R, 36)
;;   pull   = bend · (1 − √((2−x)·x))                        bend = bend参数·depth·0.5
;;   base   = C + from/zoom − out_·pull
;;   spread = out_·pull·split                                split = 0.2·dispersion
;;   wide   = max(soft, log2(max(|spread|/3, 1)))            soft = log2(max(1, 2.5·frost))
;;   7 点采样（间距 1/3 个 spread）：
;;       a=base+spread  b=+2/3  c=+1/3  d=base  e=−1/3  f=−2/3  g=−spread
;;       R = (a.r + b.r·2/3 + c.r/3)·½
;;       G = (b.g/3 + c.g·2/3 + d.g + e.g·2/3 + f.g/3) / 3
;;       B = (e.b/3 + f.b·2/3 + g.b)·½
;;   shown.rgb = min(rgb·gain, 1)  （gain = 1，饱和度系数 1 ⇒ 两者均为恒等）
;;   tint      ：叠一层 3% 白 ⇒ rgb = rgb·0.97 + 255·0.03
;;   light     ：light = (1.5, rim-shine, max(1.5, 0.07·直径))  ⇒ 见 light_at
;;   alpha     = clamp(0.5 − edge, 0, 1)                      （圆盘边缘 1px 抗锯齿）
;;   输出      = shown·alpha + 底图·(1−alpha)
;;
;; 每个采样点都用 **trilinear**（bilinear × 两级 mip 线性插值）读取底图，纹理坐标钳位到
;; 边缘。底图的 5 级 mip 链（L0 320×240、L1 160×120、L2 80×60、L3 40×30、L4 20×15，
;; 逐级 2×2 盒式平均）是**启动时自建**的：先把底图用 (Gfx.draw_image) 画上屏，再用
;; (Gfx.read_row) 把像素读回，然后在 Scheme 里逐级平均 —— 不需要任何外部像素数据文件。
;;
;; 为什么整幅都逐像素算：**色散要求同一像素的三通道按不同位移采样**，而宿主图形层的
;; (Gfx.draw_image_refract) 只做单一位移、帧缓冲也没有逐通道位移原语；要让 Scheme 结果
;; 与参考实现一致，就只能让 Scheme 自己取底图像素、自己合成、自己写像素（(Gfx.set_pixel)）。
;; 代价很大（见"七、成本"），但这是"逐像素一致"的充要条件。
;;
;; ----------------------------------------------------------------------------
;; 二、与参考实现的差异（只有两处，都可消除）
;;   · **边缘受光**按着色器 light 段计算，默认 0.8（按住时升到 1.0）。所以玻璃周围那圈
;;     亮边是**算出来的**（线宽 1.5px + 辉光 max(1.5, 0.07·直径)，按与主光（左上）/补光
;;     （右下）的夹角衰减），不是画的弧线。
;;   · **按住不放大的动画**（接近参考行为时按住会放大 6%、zoom +0.16）未实现：它会让几何量
;;     每帧变化（本实现下每次变化都要重算整幅），按下只做"受光增强"。
;;
;; ----------------------------------------------------------------------------
;; 三、成本（务必了解）
;;   逐像素三线性采样：每像素最多 7 个采样点 × 3 通道 × 2 级 mip × 4 邻域 ≈ 168 次取值，
;;   实测约 1.5k 指令/像素；直径 104 的圆盘约 8500 像素 ⇒ 每拍 ~13M 指令（约 0.4s）。
;;   **静态画面零开销**：只有圆心/参数/面板/触摸状态变化时才重画（见 tick 的 redraw 条件），
;;   所以静止时 30fps、拖动时约 2~3fps。要实时只能把这段着色器放到 C 侧（native），
;;   这与"滤镜算法完全由 Scheme 实现"的要求冲突，故此处不做。
;;
;; 四、参考实现与逐像素验收
;;   · tools/glass_ref.py —— 同一着色器的 CPU 复刻（numpy float32、同一份 mip 链数据、
;;     同样 bilinear/trilinear 规则），**并且按灵机的浮点语义量化每个中间值**（灵机把浮点
;;     低 5 位尾数当类型标签用 ⇒ 32 位宿主有效尾数 18 位，见 animac_core.h 的
;;     am_make_value_of_float；不模拟这一步，参考与 App 会差 ±1 级）。
;;   · tools/glass_diff.py —— 求差工具：App 帧缓冲 vs 参考渲染，打印镜片区域（r ≤ R+1）
;;     的残差统计，输出 /tmp/diff_lens.png（×16 放大的残差图）与 /tmp/side_lens.png（并排图）。
;;   · tools/e2e/browser/grab_glass.js —— 从浏览器抓 App 的帧缓冲（RGBA）。
;;   验收结果（320×240、默认参数 size104/depth.55/bend1.7/disp1.4/zoom1.29/frost0/shine0.8）：
;;     镜片区域 8820 像素中 **8818 个逐字节相同**；剩 2 个像素各差 1 级（(155,156) 绿、
;;     (92,166) 红）—— 它们的着色结果恰好落在 +0.5 的取整边界上，两侧相差约 1 个 18 位
;;     量化步长（解释器把浮点低 5 位尾数当类型标签，32 位宿主有效尾数只有 18 位）。
;;
;; 五、解释器约束（manual.md + doc/AGENTS.md，逐条遵守）
;;   · 算术运算符**恒二元**；没有一元取负（写 (- 0 x)）、没有 max/min/abs；
;;   · 没有 let/list/map/append；块内 define 提升到 lambda 体首部；
;;   · 只有 #f 是假；Math.PI 是函数；列表下标按四舍五入；
;;   · 顶层 '() 是模块级静态槽：建表一律 (cons 0 '()) 后 pop 掉哑元素；
;;   · **一维扁平下标取整的陷阱**：底图表是行优先一维表，下标 = 列 + 行·w。必须先把
;;     行取整再乘行跨度，只让列的小数交给 get_item 四舍五入（否则行的小数部分会变成
;;     整列偏移，取样点被甩到几十个 texel 之外——这是"贴边彩色噪点"的根因）。
;;
;; 诊断行（每 30 拍一条，供端到端脚本断言）：
;;   [glass] x=.. y=.. r=.. pr=.. k=.. ms=.. p=尺寸/斜面/弯曲/色散/放大/磨砂/受光
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Diag)

(import EX "app/lib/exit.scm")   ; 硬 A/ESC / 右上角按钮 → 全局退出确认
(import FP "app/lib/filepicker.scm")   ; 可复用文件选择器（左下「底图」按钮 → 选底图）

;; ---- 画布 / 路径 ------------------------------------------------------------

;; 底图（默认与 app/ripple.scm 同一个文件；左下「底图」按钮可换成资源根下任意图片）
(define IMG "wallpaper/wp.png")
(define SW (Gfx.width))
(define SH (Gfx.height))
(define TICK_MS 33)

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
    (set! RAD (* size 0.5))
    (set! DEPTH (mn (* (pv 1) RAD) 36.0))
    (set! REACH (* 0.5 (* (pv 2) DEPTH)))
    (set! DISP (pv 3))
    (set! SPLIT (* 0.2 DISP))
    (set! ZOOM (pv 4))
    (set! FROST (pv 5))
    (set! SOFT (Math.log2 (mx 1.0 (* 2.5 FROST))))
    (set! SHINE (* (pv 6) (+ 1.0 (* 0.25 PRESS))))
    (set! LZ (mx 1.5 (* 0.07 size)))
  }))

;; ============================================================================
;; 二、着色器的两级采样原语
;;
;;   lvl_sample(lvl, px, py) —— 在某一级 mip 上做 bilinear（行/列分开取整！），
;;                              结果写进 SR/SG/SB 三个寄存器。
;;   seen(px, py, lod)       —— trilinear：floor(lod) 与 floor(lod)+1 两级按小数混合。
;;
;; 纹理约定：屏幕像素坐标 (px,py)（0..320/0..240）就是 L0 的纹素坐标；第 k 级缩放
;; 1/2^k。bilinear 在纹素中心采样（tx = px·sc − 0.5），坐标钳位到边缘（CLAMP_TO_EDGE）。
;; ============================================================================

(define lvl_sample
  (lambda (lvl px py)
    {
      (define w (get_item LVW lvl))
      (define h (get_item LVH lvl))
      (define sc (get_item LVSC lvl))
      (define tx (- (* px sc) 0.5))
      (define ty (- (* py sc) 0.5))
      (define ix (Math.floor tx))
      (define iy (Math.floor ty))
      (define fx (- tx ix))
      (define fy (- ty iy))
      (define x0 ix)
      (if (< x0 0.0) (set! x0 0.0) #f)
      (if (> x0 (- w 1.0)) (set! x0 (- w 1.0)) #f)
      (define y0 iy)
      (if (< y0 0.0) (set! y0 0.0) #f)
      (if (> y0 (- h 1.0)) (set! y0 (- h 1.0)) #f)
      (define x1 x0)
      (if (< x0 (- w 1.0)) (set! x1 (+ x0 1.0)) #f)
      (define y1 y0)
      (if (< y0 (- h 1.0)) (set! y1 (+ y0 1.0)) #f)
      ;; 行先取整、再乘行跨度（行优先一维表，见头部"一维扁平下标取整的陷阱"）
      (define i00 (+ (* y0 w) x0))
      (define i10 (+ i00 1.0))
      (define i01 (+ i00 w))
      (define i11 (+ i01 1.0))
      (define w00 (* (- 1.0 fx) (- 1.0 fy)))
      (define w10 (* fx (- 1.0 fy)))
      (define w01 (* (- 1.0 fx) fy))
      (define w11 (* fx fy))
      (define tr (get_item LVR lvl))
      (define tg (get_item LVG lvl))
      (define tb (get_item LVB lvl))
      (set! SR (+ (* (get_item tr i00) w00)
                  (+ (* (get_item tr i10) w10)
                     (+ (* (get_item tr i01) w01) (* (get_item tr i11) w11)))))
      (set! SG (+ (* (get_item tg i00) w00)
                  (+ (* (get_item tg i10) w10)
                     (+ (* (get_item tg i01) w01) (* (get_item tg i11) w11)))))
      (set! SB (+ (* (get_item tb i00) w00)
                  (+ (* (get_item tb i10) w10)
                     (+ (* (get_item tb i01) w01) (* (get_item tb i11) w11)))))
    }))

(define seen
  (lambda (px py lod)
    {
      (define l0 (Math.floor lod))
      (if (< l0 0.0) (set! l0 0.0) #f)
      (if (> l0 (- NLV 1)) (set! l0 (- NLV 1.0)) #f)
      (define l1 l0)
      (if (< l0 (- NLV 1)) (set! l1 (+ l0 1.0)) #f)
      (define f (- lod l0))
      (lvl_sample l0 px py)
      (if (or (< f 0.000001) (== l1 l0))
          #f
          {
            (set! R0 SR)
            (set! G0 SG)
            (set! B0 SB)
            (lvl_sample l1 px py)
            (set! SR (+ (* R0 (- 1.0 f)) (* SR f)))
            (set! SG (+ (* G0 (- 1.0 f)) (* SG f)))
            (set! SB (+ (* B0 (- 1.0 f)) (* SB f)))
          })
    }))

;; ============================================================================
;; 三、把一格像素算出来（着色器主体）
;;
;;   寄存器：TA_R/TA_G/TA_B���a 点三通道）… 共 11 个通道取值，见头部公式。
;;   结果写进 QCR/QCG/QCB 与 ALPHA，由 draw_lens 负责与底图合成并写像素。
;; ============================================================================

(define QCR 0.0)
(define QCG 0.0)
(define QCB 0.0)
(define ALPHA 0.0)

(define shade_pixel
  (lambda (dx dy r2 px py)
    {
      (define r (Math.sqrt r2))
      (define edge (- r RAD))
      (define ex (cl01 (/ (- 0.0 edge) DEPTH)))
      (define pull (* REACH (- 1.0 (Math.sqrt (* (- 2.0 ex) ex)))))
      (define ox 0.0)
      (define oy 0.0)
      (if (> r 0.0001) { (set! ox (/ dx r)) (set! oy (/ dy r)) } #f)
      (define box (+ GX (- (/ dx ZOOM) (* ox pull))))
      (define boy (+ GY (- (/ dy ZOOM) (* oy pull))))
      (define sp (* pull SPLIT))
      (define sx (* ox sp))
      (define sy (* oy sp))
      (define wide (mx SOFT (Math.log2 (mx (/ (absf sp) 3.0) 1.0))))
      (if (< (* sp sp) 0.04)
          (seen box boy SOFT)
          {
            (define ar 0.0) (define br 0.0) (define cr 0.0)
            (define bg 0.0) (define cg 0.0) (define dg 0.0) (define eg 0.0) (define fg 0.0)
            (define eb 0.0) (define fb 0.0) (define gb 0.0)
            (seen (+ box (* sx 1.0)) (+ boy (* sy 1.0)) wide)
            (set! ar SR)
            (seen (+ box (* sx 0.6667)) (+ boy (* sy 0.6667)) wide)
            (set! br SR) (set! bg SG)
            (seen (+ box (* sx 0.3333)) (+ boy (* sy 0.3333)) wide)
            (set! cr SR) (set! cg SG)
            (seen box boy wide)
            (set! dg SG)
            (seen (- box (* sx 0.3333)) (- boy (* sy 0.3333)) wide)
            (set! eg SG) (set! eb SB)
            (seen (- box (* sx 0.6667)) (- boy (* sy 0.6667)) wide)
            (set! fg SG) (set! fb SB)
            (seen (- box (* sx 1.0)) (- boy (* sy 1.0)) wide)
            (set! gb SB)
            (set! SR (* 0.5 (+ ar (+ (* br 0.6667) (* cr 0.3333)))))
            (set! SG (/ (+ (* bg 0.3333)
                           (+ (* cg 0.6667)
                              (+ dg (+ (* eg 0.6667) (* fg 0.3333)))))
                        3.0))
            (set! SB (* 0.5 (+ (* eb 0.3333) (+ (* fb 0.6667) gb))))
          })
      ;; 边缘受光（着色器 light 段；SHINE=0 时为恒等）
      (if (> SHINE 0.0)
          {
            (define line (cl01 (+ 1.0 (/ edge LX))))
            (define glow (cl01 (+ 1.0 (/ edge LZ))))
            (define key (cl01 (* (- 0.0 0.7071) (+ ox oy))))
            (define fil (cl01 (* 0.7071 (+ ox oy))))
            (define lit (* SHINE (* (+ 0.3 (* 0.7 (mx key (* 0.6 fil))))
                                    (mx (* line line) (* 0.45 (* glow glow))))))
            ;; 通道是 0..255（着色器里是 0..1），所以"加白光"要乘 255
            (set! SR (+ (* SR (- 1.0 lit)) (* 255.0 lit)))
            (set! SG (+ (* SG (- 1.0 lit)) (* 255.0 lit)))
            (set! SB (+ (* SB (- 1.0 lit)) (* 255.0 lit)))
          }
          #f)
      ;; tint：叠 3% 白
      (set! SR (+ (* SR (- 1.0 TINT)) (* 255.0 TINT)))
      (set! SG (+ (* SG (- 1.0 TINT)) (* 255.0 TINT)))
      (set! SB (+ (* SB (- 1.0 TINT)) (* 255.0 TINT)))
      (set! ALPHA (cl01 (- 0.5 edge)))
      (set! QCR SR)
      (set! QCG SG)
      (set! QCB SB)
    }))

;; 底图（L0 表）某像素的三通道值 → 写进 SR/SG/SB（用于与 alpha 合成）
(define base_pixel
  (lambda (x y)
    {
      (define i (+ (* y SW) x))
      (set! SR (get_item (get_item LVR 0) i))
      (set! SG (get_item (get_item LVG 0) i))
      (set! SB (get_item (get_item LVB 0) i))
    }))

;; ============================================================================
;; 四、整幅渲染：底图 + 逐像素玻璃
;; ============================================================================

(define draw_lens
  (lambda () {
    (define y0 (Math.floor (- GY (+ RAD 1.0))))
    (define y1 (Math.floor (+ GY (+ RAD 1.0))))
    (if (< y0 0.0) (set! y0 0.0) #f)
    (if (> y1 (- SH 1.0)) (set! y1 (- SH 1.0)) #f)
    (define lim (* (+ RAD 1.0) (+ RAD 1.0)))
    (define y y0)
    (while (<= y y1) {
      (define py (+ y 0.5))
      (define dy (- py GY))
      (define dy2 (* dy dy))
      (define x0 (Math.floor (- GX (+ RAD 1.0))))
      (define x1 (Math.floor (+ GX (+ RAD 1.0))))
      (if (< x0 0.0) (set! x0 0.0) #f)
      (if (> x1 (- SW 1.0)) (set! x1 (- SW 1.0)) #f)
      (define x x0)
      (while (<= x x1) {
        (define px (+ x 0.5))
        (define dx (- px GX))
        (define r2 (+ (* dx dx) dy2))
        (if (<= r2 lim)
            {
              (shade_pixel dx dy r2 px py)
              (base_pixel x y)
              (define br SR) (define bg SG) (define bb SB)
              (Gfx.set_pixel x y
                             (Math.floor (+ 0.5 (+ (* QCR ALPHA) (* br (- 1.0 ALPHA)))))
                             (Math.floor (+ 0.5 (+ (* QCG ALPHA) (* bg (- 1.0 ALPHA)))))
                             (Math.floor (+ 0.5 (+ (* QCB ALPHA) (* bb (- 1.0 ALPHA))))))
            }
            #f)
        (set! x (+ x 1))
      })
      (set! y (+ y 1))
    })
  }))

(define draw
  (lambda () {
    (Gfx.draw_image IMG 0 0 SW SH)     ; 底图（玻璃外的区域 + 边缘 1px 由它托底）
    (if (== bgok 1) (draw_lens) #f)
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
;; 六、参数面板（七个滑块）
;; ============================================================================

(define PANEL_Y 112)
(define ROW_Y0 130)
(define ROW_H 15)
(define TX0 84.0)
(define TX1 236.0)

;; 底部左下角的两枚按钮（同一排：参数 / 底图）
(define draw_buttons
  (lambda () {
    (Gfx.rounded_rect 4 216 46 19 6 6 6 6 0 0 0 120)
    (Gfx.draw_text "参数" 12 220 235 240 248)
    (Gfx.rounded_rect 54 216 46 19 6 6 6 6 0 0 0 120)
    (Gfx.draw_text "底图" 62 220 235 240 248)
  }))

;; 文本宽度估算（12px 字模：半角 7px / 全角 12px；只用于提示条，精度要求低）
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

;; 底部提示行（换底图的结果，约 2s 后自动消失；未激活时不画）
(define draw_msg
  (lambda ()
    (if (and (> MSGT 0.0) (< (Diag.ms) MSGT))
        {
          (define w (+ 8 (txt_w MSG)))
          (define bw (if (> w SW) (- SW 4) w))
          (define bx (/ (- SW bw) 2))
          (Gfx.rounded_rect bx 190 bw 17 5 5 5 5 0 0 0 200)
          (Gfx.draw_text MSG (+ bx 5) 193 235 240 250)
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
      (Gfx.draw_text (get_item SNAME i) 8 (+ y 1) 210 216 226)
      (Gfx.draw_line TX0 (+ y 8) TX1 (+ y 8) 76 82 96)
      (Gfx.draw_line TX0 (+ y 8) kx (+ y 8) 118 176 236)
      (Gfx.fill_dot_aa_mode kx (+ y 8) 4.0 226 236 250 255)
      (Gfx.draw_text (fmt_num v (get_item SPREC i)) 244 (+ y 1) 226 232 244)
    }))

(define draw_panel
  (lambda () {
    (Gfx.rounded_rect 0 PANEL_Y SW (- SH PANEL_Y) 8 8 0 0 12 14 18 226)
    (Gfx.draw_text "液态玻璃 · 参数" 8 (+ PANEL_Y 2) 150 196 240)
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
    (if (< y (- ROW_Y0 2))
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
                (if (and (>= tx 268) (< tx 314) (< ty (+ PANEL_Y 18)))
                    { (set! PANEL 0) (set! SEL -1) }
                    {
                      (set! SEL (row_of ty))
                      (if (>= SEL 0) (slider_set SEL tx) #f)
                    })
                { (set! PANEL 0) (set! SEL -1) })
            (if (and (>= tx 4) (< tx 50) (>= ty 216) (< ty 235))
                {
                  (set! PANEL 1)
                  (set! SEL -1)
                  (set! GRAB 0)
                  (if (> (+ GY RAD) (- PANEL_Y 4.0))
                      { (set! TGX GX) (set! TGY (- PANEL_Y (+ RAD 6.0))) (set! GLD 1) }
                      #f)
                }
                (if (and (>= tx 54) (< tx 100) (>= ty 216) (< ty 235))
                    { (set! PANEL 0) (set! SEL -1) (set! GRAB 0) (start_picker) }
                    (if (< (dist2 tx ty) (* (+ RAD 10.0) (+ RAD 10.0)))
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
                    }))))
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
                (if (and (< (absf ddx) 0.7) (< (absf ddy) 0.7))
                    { (set! GX TGX) (set! GY TGY) (set! GLD 0) }
                    {
                      (set! GX (+ GX (* ddx (- 1.0 kk))))
                      (set! GY (+ GY (* ddy (- 1.0 kk))))
                    })
              }
              #f)
          (if (or (> (absf VX) 0.35) (> (absf VY) 0.35))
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
    (define m 14.0)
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
          (newline)
        }
        #f)
  }))

;; ============================================================================
;; 九、底图读不到时的错误画面（文案风格同 ripple）
;; ============================================================================

(define draw_error
  (lambda () {
    (Gfx.clear)
    (Gfx.set_font 2)
    (Gfx.draw_text "液态玻璃" 6 2 255 255 255)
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

;; ============================================================================
;; 十、启动（原样保留；作为库**不再自动执行**——见头部第 2 条；
;;      入口 app/glass_fast.scm 自己完成这段启动，本库只被它的「算法」按钮调用）
;; ============================================================================

(define ref_boot
  (lambda () {

(EX.install_with force_redraw)

(if (null? (Gfx.image_size IMG))
    {
      (draw_error)
      (set! tick_now 200)
      (set! _timer (System.set_interval 200 error_tick))
    }
    {
      (sliders_init)
      (apply_params)
      (build_mips)
      (draw)
      (EX.draw_button)
      (Gfx.refresh)
      (set! DGX GX) (set! DGY GY) (set! DRAD RAD)
      (set! tick_now TICK_MS)
      (set! _timer (System.set_interval TICK_MS on_tick))
    })

  }))

;; ============================================================================
;; 十一、库接口（本文件唯一新增的代码）
;;
;; 入口 app/glass_fast.scm 的「算法」按钮切到参考实现时，**每拍**先调用
;;     (GR.scene 底图 mip 链… 场景实参…)
;; 把同一拍的场景量注入本模块的同名模块级变量，再调用 (GR.draw_lens) 逐像素计算并写
;; 帧缓冲（底图由入口先画好，与加速版路径完全一致）。
;;
;; 实参顺序与 (native Glass) 后端的 (Glass.lens …) 一致，便于并排核对：
;;   lvw lvh lvsc lvr lvg lvb gx gy rad depth reach zoom split soft shine lx lz tint sw sh
;;
;; 5 级 mip 链（LVW/LVH/LVSC/LVR/LVG/LVB）传**引用**：灵机的列表是堆对象，赋值即共享
;; 同一份表，因此参考实现与加速版共用同一条 mip 链，不复制那 102300 个像素。
;; ============================================================================

(define scene
  (lambda (lvw lvh lvsc lvr lvg lvb
           gx gy rad depth reach zoom split soft shine lx lz tint sw sh)
    {
      (set! LVW lvw) (set! LVH lvh) (set! LVSC lvsc)
      (set! LVR lvr) (set! LVG lvg) (set! LVB lvb)
      (set! GX gx) (set! GY gy) (set! RAD rad)
      (set! DEPTH depth) (set! REACH reach) (set! ZOOM zoom) (set! SPLIT split)
      (set! SOFT soft) (set! SHINE shine)
      (set! LX lx) (set! LZ lz) (set! TINT tint)
      (set! SW sw) (set! SH sh)
    }))
