;@id=pathtracer
;@title=光线追踪
;@version=2026-12-19
;; ============================================================================
;; 渐进路径追踪（Progressive Path Tracer）—— 灵机应用程序
;;
;; 运行环境：灵机（Animac）解释器 + Gfx/Diag 本地库（宿主 ui_scheme_app）
;;
;; 做法：**76×57** 中低分辨率路径追踪，**每 tick 为每个像素追加 1 个采样**
;; （4332 采样/帧），累积缓冲 acc[] 取平均后经 色调映射（曝光 → Reinhard →
;; gamma 2.2）上屏 —— 画面从噪声开始，像胶片显影一样逐渐收敛成照片。与
;; sdfprog 的"逐行显影"同哲学（重活摊到多帧的解释器协作调度），但观感不同：
;; 这里是整幅画面同步地"从噪声里长出来"。
;;
;; 上屏布局（**320×240 为设计基准，任意分辨率/字号自适应**）：基准下 1 个画面
;; 像素 = 3×3 画布像素，76×57 的画面占 **228×171**（左右各留 46、上下各留 34），
;; **整幅居中**放在顶栏与底栏之间（偏移与方块边长在 layout_init 按画布尺寸和宿主
;; 语义中号字号现算；见上方“画布 / 设计基准 / 版面”段）。
;; **精细度与舞台分开调**：视场放大到能装下任意视角的整个房间（见相机段），
;; 像素数按同一比例放大（40×30 → 76×57），每像素的角分辨率仍是 0.030 rad
;;（1.72°/px）；320 基准下方块边长保持 3，于是内容在屏幕上的尺度也仍是 100 px/rad。
;; 虚拟顶栏（HUD + 右上角退出按钮）与虚拟底栏（操作提示）等高 = round(1.6×中号
;; 行高)，栏内文字按墨迹盒、按钮按矩形垂直居中，都不压画面。
;;
;; 交互：**拖动画面 = 环绕观察**（轨道相机）。相机在"目标点为中心的球面"上跑：
;; 拖动既移动了机位、也改变了相机在空间中的三维指向（始终看向目标），于是可以
;; 从任意方位看这个场景——上方/侧面/背面看进去是"剖切"效果（平面求交按射线方向
;; 符号判定：向下才求地板、向上才求天花板、朝 +z 才求后墙，所以外部的墙不会挡住
;; 视线，直接看进盒内）。水平无限制（绕一圈都行），俯仰限 ±1.35 rad。
;; 视角一变就**累积缓冲清零重新显影**（不同视角的采样不能混在一张图上）；
;; 首次拖动前，底部留白显示一行操作提示。
;;
;; 场景（Cornell box 简版）：单位盒子 [0,1]^3（前口 z=0 敞开，相机在盒外
;; 向内看），左墙黄、右墙蓝、地板/天花板/后墙白，天花板上有一块 0.24×0.24
;; 的矩形面光源（暖色）；盒内三个落在地板上的球（两个中性色 + 一个淡钢蓝）。
;;
;; 收敛快的关键：**NEE（Next-Event Estimation，直接光采样）**——每次命中
;; 非光源表面时，在光源矩形上均匀采一个点并算解析直接光（可见性用阴影射线
;; 只对 3 个球测试：盒子是凸的，墙不可能遮挡盒内点到光源的连线）；然后按
;; 余弦加权半球采样继续弹射（Lambertian：BRDF/pdf 相消，吞吐量只乘反照率）。
;; 弹射深度固定 3（无俄罗斯轮盘）；弹射射线命中光源不再重复计发射项
;; （该连接已由上一次命中点的 NEE 采样过）；射线从前口逸出记 0 贡献。
;;
;; ---------------------------------------------------------------------------
;; 性能（热循环的七条硬约束，改代码前请先读这一段）
;;
;; 解释器里每条 IL 指令都要按"值栈 + 帧槽"搬运，一次本地库调用还要按名字查表，
;; 所以**每 tick 的耗时几乎全等于热循环执行了多少条指令**。本版据此做了七件事：
;;
;;   ① **热循环只用局部槽**：trace_sample 内联进 tick_fn，场景/相机/光照常量在
;;      进入循环前全部快照成 lambda 局部变量（k 前缀），累积结果也用局部量
;;      （rr/rg/rb）承接、循环外才写回 acc —— 模块级变量在 lambda 里是自由变量，
;;      读比槽读贵，被 set! 过的更是走通用路径（每次写要扫闭包链）。
;;   ② **不调本地库**：Math.random 换成**预生成的 Halton 低差异序列**（QJ/QL/QD
;;      三张表，热循环里只剩 get_item）；余弦加权采样所需的 sqrt/cos/sin 在建表
;;      时一次算好（表里直接存切平面系数 cu/cv/cw）；|nx|>0.1 用两次比较代替
;;      Math.abs。剩下的 Math.sqrt 每采样只剩 1~2 次（几何求交的判别式）。
;;   ③ **几何早退**：三个球先测一次**联合包围球**（BX,BY,BZ,BR2 已含全部三球），
;;      未穿过就跳过三个二次方程——相机射线/弹射射线/阴影射线都一样。
;;      阴影射线多数空过，这一条省掉的正是 NEE 里最贵的一段。
;;   ④ **NEE 不归一化**：直接光方向用**未归一化的 L**（指向光源点），于是不必求
;;      dist 与三次除法；g = ndotl·cosl·(A/π)/d² 化成 ndl·Ly·(A/π)/d⁴（ndl=n·L，
;;      Ly=L.y>0 恒成立）；遮挡判据也从"t < dist-0.001"变成 **0 < t < 1**（t 是
;;      "着色点→光源点"之间的比例），更省且更直观。
;;   ⑤ **低差异采样**：Halton(2,3)/(5,7)/(11,13) 分别用于像素抖动、光源采样、
;;      半球采样，按 (spp + 像素相位) 取表；相邻像素相位步进 37（与表长 1024 互质）
;;      打散相关性。六维基底两两不同，否则两处采样会同值相关（画面上表现为结块
;;      的假纹理）。表长 1024：前 1024 个采样严格分层（噪点随 spp 单调下降）。
;;
;; ⑥ **隔拍交错采样**：相位 A = 偶数行、相位 B = 奇数行，每拍只采**一半行**、
;;    也只重绘本拍那一半（另一半数据没变）。一整层（两拍）的总开销与"每拍整帧"
;;    相同，但**单拍墙钟减半** —— 拖动/退出按钮的响应延迟减半、画面刷新频率翻倍。
;;    视角一变（restart_view）或首帧时 full=1：那一拍整帧采样 + 整帧重绘，
;;    不会出现"只画了一半行"的斑马纹。每行的均值分母取它所在相位的采样数
;;    （nsA/nsB 最多差 1），所以两半的亮度严格一致。
;;  ⑦ **上屏省钱**：把 inv×EXPOS 合成一个每行常数（逐像素少一次乘法）；夹取
;;    （<0 / >255）经证明不需要（acc≥0 且 t∈［0,1］ ⇒ floor 必落 0..254）；整块
;;    擦黑只在整帧拍做；HUD 文案只在 spp 变化时重建（隔拍交错时有一半的拍省掉
;;    4 次 String.concat + 2 次 atom_to_string）。
;;
;; 【查表为什么没上】试过把 gamma 的 Math.pow+Math.floor 换成查表：实测本解释器
;; get_item ≈230ns，而 Math.pow 67ns + Math.floor 67ns 只要 134ns —— 查表反而更慢，
;; 故放弃。同理不要指望用表替换小的本地库调用。
;;
;; 成本实测（整层 4332 采样；"拍" = 隔拍交错后的单拍）：
;;   · host x86-64：采样 21ms + 上屏 16ms = 37ms/拍（改造前）
;;     → **采样 10~11ms + 上屏 6~7ms = 17ms/拍**；整帧拍（视角刚变）≈ 34ms。
;;     一整层的总墙钟 10.0s → 8.7s（同样跑到 spp 272）。
;;   · 浏览器 wasm32：采样 150ms → **68ms**、单拍 ~175ms → **~96ms**，
;;     刷屏（=采样拍）频率 5.7 → **10.4 次/秒**；显影层速 5.2~5.7 层/秒（基本不变，
;;     交错本来就是为了换延迟，不是换吞吐）。
;;   · 仍占大头的还是采样本身（≈60%）：想再快只能动算法（少一次弹射 / 末弹不做
;;     NEE / 降分辨率），或提升解释器吞吐。
;;
;; 书写约定（本解释器的坑，详见手册与 app/sdfprog.scm 头部；写前已对照）：
;;   算术一律二元嵌套（三操作数会被错误编译且静默算错，可用
;;   infer/tools/e2e/host/check_multi_operand.py 静态检查）；无一元取负，
;;   写 (- 0.0 x)；/ 与 mod 恒返回浮点；Math.PI 是函数（这里直接硬编码 π/τ）；
;;   Math 库没有 min/max；cond 子句只能带一个表达式 → 一律平铺 if；
;;   '() 字面量是模块级静态槽，累积表用 (cdr '(0.0)) 取新对象再 push；
;;   while 循环体内不写 define，局部量全部在 lambda 体顶部 define；
;;   if 的真值只有 #f 是假，数值标志一律 (== f 1) 判断；
;;   语句位置调用产值函数会泄漏操作数栈 → 本文件产值调用全部接 set! 或
;;   位于尾位置（Gfx.* / set_item! / push 等本身是语句型，安全）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Diag)
(native Touch)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC / 右上角按钮 → 全局退出确认

;; ---- 渲染/调度常量 ---------------------------------------------------------

;; 渲染分辨率（画面像素）：**每像素的角分辨率与改造前严格相同**
;;（2·U_MAX/RW = 2·V_MAX/RH = 0.030 rad ≈ 1.72°/px），像素数随视场同比放大
;;（40×30 → 76×57），所以"内容的精细度不变、舞台变大"。
(define RW 76)
(define RH 57)
(define RWF 76.0)
(define RHF 57.0)

;; ---- 画布 / 设计基准 / 版面（320x240 → 任意分辨率 / 任意字号）--------------
;; 设计基准：320×240 + 中号 12px。所有屏幕几何由 layout_init 现算：
;;   SX=CW/320、SY=CH/240、SC=min(SX,SY)、KS=PM/12、
;;   K=min(max(SC,KS),SY) —— 边距/厚度/控件缩放（与其它灵机 App 同一口径）；
;;   BAR_H = max(round(1.6×LH), IH+2u(2), round(EX.btn_h))。
;; 虚拟顶栏（HUD）与底栏（操作提示）等高，底栏贴底 BOT_Y=CH-BAR_H；栏内文字按
;; 墨迹盒垂直居中，右上角「退出」按钮经 (EX.set_bar_h BAR_H) 按矩形垂直居中。
;; 画面区（RW×RH 画面像素）仍按方块边长等比放大，居中放在顶/底栏之间：
;; 320×240 下 PXW=3、画面 228×171 @(46,34) 与旧版逐像素一致；RW/RH、相机、
;; 追踪算法与累积缓冲完全不改，只改上屏与控件的相对几何。
(define DW 320.0)
(define DH 240.0)
(define CW 320)                   ; 画布（屏幕）宽度（layout_init 现测）
(define CH 240)                   ; 画布（屏幕）高度
(define SX 1.0)                   ; CW / 320
(define SY 1.0)                   ; CH / 240
(define SC 1.0)                   ; min(SX, SY)
(define KS 1.0)                   ; PM / 12
(define K 1.0)                    ; min(max(SC, KS), SY)
(define PMW 12)                   ; 宿主语义中号字号（诊断）
(define PM 12)                    ; 有效中号字号（极端字号下逐 px 收小，下限 8）
(define LH 16)                    ; 中号行高（现问宿主）
(define IH 12)                    ; 中号墨高（「中」基线上高 + 下深）
(define BAR_H 26)                 ; 虚拟顶栏 / 底栏高 = max(round(1.6×LH), ...)
(define TOP_H 26)
(define BOT_H 26)
(define BOT_Y 214)
(define PXW 3)                    ; 画面像素上屏方块边长（layout_init 现算）
(define PWW 228)                  ; 画面宽 = RW × PXW
(define PHH 171)                  ; 画面高 = RH × PXW
(define OX 46)                    ; 画面区左上角 x
(define OY 34)                    ; 画面区左上角 y
(define HUD_W 200)                ; 顶栏 HUD 底板宽（随字号/屏宽伸缩）
(define HUD_X 4)                  ; HUD 文字左缘
(define HUD_TY 7)                 ; HUD 文字墨迹顶（顶栏内按墨迹盒居中）
(define HUD_OFF 0)                ; HUD 文本含拉丁下伸部（spp）的视觉补偿
(define HUD_MAXW 196)             ; HUD 可用文字宽
(define PROG_H 2)                 ; 显影进度条厚度（贴顶栏底边）
(define HUD_SAMPLE_A "路径追踪 · spp 4096 · 9999ms")
(define HUD_SAMPLE_B "路径追踪 · spp 4096 · 显影完成")
(define HINT_S "拖动画面 · 环绕观察")
(define HINT_TX 94)               ; 底栏提示文字左缘（水平居中）
(define HINT_TY 221)              ; 底栏提示文字墨迹顶（底栏内按墨迹盒居中）
(define HINT_MAXW 308)            ; 底栏提示可用宽
(define SPP_MAX 4096)             ; 累积上限（浮点有效位与时长双保险）
(define TICK_MS 40)
(define MAXD 3)                   ; 弹射深度（相机命中 + 2 次间接弹射）
(define EPS_T 0.0001)             ; 求交 t 下限（防自交）
(define EPS_O 0.0002)             ; 弹射原点沿法线偏移
(define TAU 6.28318530717959)
(define EXPOS 1.9)                ; 曝光
(define GAMMA 0.4545)             ; 1/2.2

;; ---- 版面小工具 / 现算（启动与从后台恢复时各跑一次）------------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))
(define tw (lambda (s) (Gfx.text_width_px PM s)))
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
(define desc_of
  (lambda (px cp fb)
    {
      (define gm (Gfx.glyph_metrics (+ 512 px) cp))
      (if (list? gm) (rnd (get_item gm 2)) fb)
    }))
(define metrics
  (lambda ()
    {
      (set! LH (line_h_of PM 16))
      (set! IH (ink_h_of PM 12))
      ;; HUD 文案固定含 "spp"（拉丁下伸部）：按「p 下深 − 中 下深」的一半上移，
      ;; 使整行实际墨迹框（含下伸部）也在顶栏内垂直居中。
      (set! HUD_OFF (max2 0 (Math.floor (/ (max2 0 (- (desc_of PM 112 2) (desc_of PM 20013 1))) 2.0))))
    }))
;; 在 [y, y+h) 内按墨迹盒垂直居中 → draw_text_px 要的墨迹顶
(define vcen
  (lambda (y h)
    (+ y (max2 0 (Math.floor (/ (- h IH) 2.0))))))

(define layout_calc
  (lambda ()
    {
      (define ok 1)
      (define mx 0)
      (define aw 0)
      (define ah 0)
      (define wcap 0)
      (define hcap 0)
      (define need_w 0)
      (define exit_x 0)
      (define hud_cap 0)
      (set! KS (/ (+ 0.0 PM) 12.0))
      (set! K (min2 (max2 (max2 SC KS) 0.05) SY))
      (if (< K 0.05) (set! K 0.05) #f)
      (metrics)

      ;; 顶栏 / 底栏：高 = round(1.6 × 中号行高)，下限容下墨高与「退出」按钮
      (set! BAR_H (max2 (rnd (* 1.6 LH))
                        (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h))))
      (if (< BAR_H 1) (set! BAR_H 1) #f)
      (set! TOP_H BAR_H)
      (set! BOT_H BAR_H)
      (set! BOT_Y (- CH BOT_H))
      (if (< BOT_Y 1) (set! BOT_Y 1) #f)

      ;; 画面区：左右各留 u(4)，上下放在顶/底栏之间；方块边长取宽/高约束的较小者
      (set! mx (u 4))
      (set! aw (- CW (* 2 mx)))
      (set! ah (- BOT_Y TOP_H))
      (if (< aw 1) (set! aw 1) #f)
      (if (< ah 1) (set! ah 1) #f)
      (set! wcap (Math.floor (/ aw RW)))
      (set! hcap (Math.floor (/ ah RH)))
      (set! PXW (if (< wcap hcap) wcap hcap))
      (if (< PXW 1) (set! PXW 1) #f)
      (set! PWW (* RW PXW))
      (set! PHH (* RH PXW))
      (set! OX (Math.floor (/ (- CW PWW) 2.0)))
      (if (< OX 0.0) (set! OX 0.0) #f)
      (set! OY (+ TOP_H (max2 0 (Math.floor (/ (- ah PHH) 2.0)))))
      (if (< OY 0.0) (set! OY 0.0) #f)

      ;; 顶栏 HUD：底板高 = TOP_H、宽 = max(u(200), 最长样本文字宽 + 2u(4))，不碰退出按钮
      (set! HUD_X (u 4))
      (set! PROG_H (max2 1 (u 2)))
      (set! exit_x (rnd (EX.bx)))
      (set! hud_cap (- exit_x (u 4)))
      (if (< hud_cap 1) (set! hud_cap 1) #f)
      (set! need_w (max2 (tw HUD_SAMPLE_A) (tw HUD_SAMPLE_B)))
      (set! HUD_W (max2 (u 200) (+ (rnd need_w) (* 2 (u 4)))))
      (if (> HUD_W hud_cap) { (set! HUD_W hud_cap) })
      (if (< HUD_W 1) (set! HUD_W 1) #f)
      (set! HUD_MAXW (max2 1 (- HUD_W (* 2 HUD_X))))
      (set! HUD_TY (max2 0 (- (vcen 0 TOP_H) HUD_OFF)))

      ;; 底栏提示：水平居中，按墨迹盒在底栏内垂直居中
      (set! HINT_MAXW (max2 1 (- CW (* 2 (u 6)))))
      (set! need_w (tw HINT_S))
      (set! HINT_TX (max2 0 (Math.floor (/ (- CW need_w) 2.0))))
      (set! HINT_TY (vcen BOT_Y BOT_H))

      ;; 拖动灵敏度：拖过同样的屏幕比例 → 转同样的角度（320 基准 0.006 rad/px）
      (set! TURN_K (/ 0.006 (max2 0.01 SC)))

      ;; 放不下就逐 px 收小有效字号（下限 8，见 layout_init）
      (if (> (tw HUD_SAMPLE_A) HUD_MAXW) (set! ok 0) #f)
      (if (> (tw HUD_SAMPLE_B) HUD_MAXW) (set! ok 0) #f)
      (if (> (tw HINT_S) HINT_MAXW) (set! ok 0) #f)
      (if (> (u 200) hud_cap) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) CW) (set! ok 0) #f)
      (if (< aw RW) (set! ok 0) #f)
      (if (> (* 2 BAR_H) (- CH RH)) (set! ok 0) #f)
      ok
    }))

(define diag_layout
  (lambda ()
    {
      (display "[pathtracer] layout screen=") (display CW) (display "x") (display CH)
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
      (display ",") (display HUD_W) (display ",") (display HUD_MAXW)
      (display ",") (display PROG_H)
      (display " hint=") (display HINT_TX) (display ",") (display HINT_TY)
      (display ",") (display (rnd (tw HINT_S))) (display ",") (display HINT_MAXW)
      (display " pic=") (display PXW) (display ",") (display PWW)
      (display ",") (display PHH) (display ",") (display OX)
      (display ",") (display OY)
      (display " turn=") (display (Math.to_fixed TURN_K 5))
      (newline)
      #t
    }))

(define layout_init
  (lambda ()
    {
      (define done 0)
      (set! CW (max2 1 (rnd (Gfx.width))))
      (set! CH (max2 1 (rnd (Gfx.height))))
      (set! SX (/ (+ 0.0 CW) DW))
      (set! SY (/ (+ 0.0 CH) DH))
      (set! SC (max2 0.01 (min2 SX SY)))
      (set! PMW (clampv (rnd (Gfx.font_role_px 1)) 8 48))
      (set! PM PMW)
      (set! done 0)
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
      (set! drag 0)
      (redraw_all)
      (EX.draw_button)
      (Gfx.refresh)
      #t
    }))

;; ---- 场景常量（球：心/半径/半径平方/半径倒数/反照率）------------------------

(define S0X 0.30) (define S0Y 0.25) (define S0Z 0.38)
(define S0R2 0.0625) (define S0RI 4.0)
(define S0AR 0.78) (define S0AG 0.78) (define S0AB 0.76)

(define S1X 0.68) (define S1Y 0.17) (define S1Z 0.62)
(define S1R2 0.0289) (define S1RI 5.88235294117647)
(define S1AR 0.76) (define S1AG 0.74) (define S1AB 0.70)

(define S2X 0.55) (define S2Y 0.10) (define S2Z 0.20)
(define S2R2 0.01) (define S2RI 10.0)
(define S2AR 0.60) (define S2AG 0.68) (define S2AB 0.82)

;; 三球**联合包围球**（早退用）：|c-Si|+ri ≤ 0.46 对三球都成立（最紧的是球 0/1，
;; 各差 0.011），R² = 0.2116。只用于"一定打不到"的判定，故留 1% 余量。
(define BX 0.49) (define BY 0.21) (define BZ 0.42) (define BR2 0.2116)

;; 面光源：天花板（y=1）上的矩形 [LX0,LX1]×[LZ0,LZ1]，法线 (0,-1,0)，暖色
(define LX0 0.38) (define LZ0 0.38) (define LSZ 0.24)
(define LX1 0.62) (define LZ1 0.62)
(define L_AOPI 0.0183341)          ; 面积/π = 0.24×0.24/π
(define LE_R 24.0) (define LE_G 22.0) (define LE_B 16.5)

;; 墙面反照率：白（地板/天花板/后墙）/ 左黄 / 右蓝
(define WA 0.80)
(define LR_R 0.62) (define LR_G 0.50) (define LR_B 0.12)
(define RR_R 0.10) (define RR_G 0.20) (define RR_B 0.58)

;; ---- 相机（轨道相机：机位在目标点的球面上跑，朝向恒指目标）--------------------
;;   eye = T + R·(cos p·sin y, sin p, −cos p·cos y)
;;   fwd = −(cos p·sin y, sin p, −cos p·cos y)      （已单位化，指回 T）
;; 初始 (yaw, pitch) 由下面的 EYE0_* 反解得到，球面式即旧版固定机位：
;; eye=(0.5,0.58,−1.05)，看向 (0.5,0.42,0.55)，所以开场画面不变。
;;
;; 视场（U_MAX/V_MAX）的定法：把盒子的 8 个角与三个球的包围盒在**所有**可达到的
;; (yaw, pitch) 上投影一遍，最坏情况下切空间里的坐标是 |u|≤0.722、|v|≤0.724
;;（发生在 yaw≈−38°、pitch≈77°）——即半视场至少 ±35.9°。取 U_MAX=1.14/V_MAX=0.855
;;（±48.7°/±40.5°，载荷 1.58×/1.18×；比值仍是 RW/RH=4:3，像素是方的），竖直方向
;; 是约束项，18% 余量用来给拖动过程中的"接近最坏角度"留空间。

(define tx 0.5) (define ty 0.42) (define tz 0.55)   ; 环绕中心 = 旧版的注视点
(define EYE0_X 0.5) (define EYE0_Y 0.58) (define EYE0_Z -1.05)   ; 初始机位（旧版）
;; 半径与初始俯仰由“目标点 + 初始机位”反解，开场画面因此与旧版固定机位一致。
;; Math 库没有 asin，用 atan2 算：pitch = atan2(高差, 水平距离)，yaw = atan2(横差, 水平距离)。
(define edy (- EYE0_Y ty))                     ; 0.16（机位比目标高）
(define edz (- tz EYE0_Z))                     ; 1.60（机位在目标前方 -z 的距离）
(define edx (- EYE0_X tx))                     ; 0.0
(define orbit_r (Math.sqrt (+ (* edy edy) (* edz edz))))
(define cam_pitch (Math.atan2 edy edz))        ; ≈0.0997（机位在目标上方）
(define cam_yaw (Math.atan2 edx edz))          ; = 0（正对盒前口）
(define PITCH_LIM 1.35)           ; 俯仰限位（±，弧度）：再往上就跨极点，右手基退化
(define TURN_K 0.006)             ; 拖动灵敏度（弧度/像素；layout_init 按 SC 缩放）

(define eye_x EYE0_X) (define eye_y EYE0_Y) (define eye_z EYE0_Z)
(define fwd_x 0.0) (define fwd_y 0.0) (define fwd_z 0.0)
(define rgt_x 1.0) (define rgt_y 0.0) (define rgt_z 0.0)
(define up_x 0.0) (define up_y 1.0) (define up_z 0.0)
(define U_MAX 1.14)               ; 半幅视场（水平切空间）：±48.7°（需求 0.722，留 1.58×）
(define V_MAX 0.855)              ; 竖直 = ×0.75（= RW/RH 的比例，像素是方的；需求 0.724，留 1.18×）
                                  ; 2·U_MAX/RW = 2·V_MAX/RH = 0.030 rad/px（与改造前一致）

(define setup_camera
  (lambda ()
    (define cl 0.0)
    (define sx 0.0) (define cz 0.0)
    ;; 机位：目标 + R·(cos p·sin y, sin p, −cos p·cos y)
    (set! sx (* (Math.cos cam_pitch) (Math.sin cam_yaw)))
    (set! cz (* (Math.cos cam_pitch) (Math.cos cam_yaw)))
    (set! eye_x (+ tx (* orbit_r sx)))
    (set! eye_y (+ ty (* orbit_r (Math.sin cam_pitch))))
    (set! eye_z (- tz (* orbit_r cz)))
    ;; 朝向：恒看向目标（上面那个球面方向已单位化，取反即可）
    (set! fwd_x (- 0.0 sx))
    (set! fwd_y (- 0.0 (Math.sin cam_pitch)))
    (set! fwd_z cz)
    ;; right = normalize(cross((0,1,0), fwd)) = normalize((fwd_z, 0, -fwd_x))
    (set! rgt_x fwd_z)
    (set! rgt_y 0.0)
    (set! rgt_z (- 0.0 fwd_x))
    (set! cl (Math.sqrt (+ (* rgt_x rgt_x) (* rgt_z rgt_z))))
    ;; 极点（pitch=±90°）时 right 退化——限位到不了，仍兜一下
    (if (< cl 0.000001) { (set! rgt_x 1.0) (set! rgt_z 0.0) (set! cl 1.0) })
    (set! rgt_x (/ rgt_x cl))
    (set! rgt_z (/ rgt_z cl))
    ;; up = cross(fwd, right)
    (set! up_x (- (* fwd_y rgt_z) (* fwd_z rgt_y)))
    (set! up_y (- (* fwd_z rgt_x) (* fwd_x rgt_z)))
    (set! up_z (- (* fwd_x rgt_y) (* fwd_y rgt_x)))))

;; ---- 低差异采样序列表（启动时一次生成，热循环只 get_item）-------------------
;;
;; 三张表各 QN 项，扁平存放、每项 2~3 个浮点：
;;   QJ —— 像素内抖动 (j1,j2)（抗锯齿；胶片颗粒的来源）      Halton(2,3)
;;   QL —— 光源矩形上的采样点参数 (u,v)                     Halton(5,7)
;;   QD —— 余弦加权半球采样在切平面内的系数 (cu,cv,cw)       Halton(11,13)
;; QD 里直接存好 cos/sin/sqrt 的结果，热循环因此不再需要三角函数与开方。
;; 六维基两两不同（2,3,5,7,11,13）：同一下标取出的联合点才是低差异的整点，
;; 两处采样若共用基底就会彼此相关（例如光源 u 与抖动 j2 完全相同），画面会出现
;; 结块的假纹理。

(define QN 1024)                   ; 每张表的点数：显影前 1024 个采样是严格分层的（之后
                                   ; 序列按 1024 周期复用，画面基本冻结）。1024×7 个浮点
                                   ; ≈几十 KB，启动时生成约 1~2 ms

(define rad_inv
  (lambda (k base)
    (define kk 0) (define f 0.0) (define r 0.0) (define dg 0.0)
    (set! kk k)
    (set! f (/ 1.0 base))
    (while (> kk 0) {
      (set! dg (mod kk base))
      (set! r (+ r (* f dg)))
      (set! kk (Math.floor (/ (- kk dg) base)))
      (set! f (/ f base))
    })
    r))

(define QJ (cdr '(0.0)))
(define QL (cdr '(0.0)))
(define QD (cdr '(0.0)))

(define build_tables
  (lambda ()
    (define k 0) (define r1 0.0) (define r2 0.0) (define rr 0.0) (define phi 0.0)
    (while (< k QN) {
      (push QJ (rad_inv k 2))
      (push QJ (rad_inv k 3))
      (push QL (rad_inv k 5))
      (push QL (rad_inv k 7))
      (set! r1 (rad_inv k 11))
      (set! r2 (rad_inv k 13))
      (set! rr (Math.sqrt r1))
      (set! phi (* TAU r2))
      (push QD (* rr (Math.cos phi)))
      (push QD (* rr (Math.sin phi)))
      (push QD (Math.sqrt (- 1.0 r1)))
      (set! k (+ k 1))
    })))

;; ---- 上屏（色调映射 + 3×3 方块、画面居中）-----------------------------------

(define NC (* RW (* RH 3)))        ; 累积缓冲项数（RW×RH 个 rgb，320×240 上 12996）
(define NCROW (* RW 3))            ; 一行（RW 个 rgb）在累积缓冲里的项数
(define acc (cdr '(0.0)))          ; 扁平 rgb 交错的累积缓冲
(define last_ms 0)
(define hint_on 1)                 ; 1 = 底栏显示操作提示（首次拖动后关掉）

;; ---- 隔拍交错采样（相位 A = 偶数行，相位 B = 奇数行）------------------------
;; 每拍只采一半的行、并且**只重绘这一半**（另一半的数据没变，没必要重画）：
;; 一整层（两拍）的总开销与"每拍整帧"完全相同，但单拍耗时减半 —— 于是交互
;; （退出按钮、拖动的响应）延迟减半、画面刷新频率翻倍，吞吐不变。
;; 视角一变（restart_view）或首帧时 full=1：那一拍整帧采样 + 整帧重绘，避免
;; 出现"只画了一半行"的斑马纹。
(define nsA 0)                     ; 相位 A（偶数行）已采样次数
(define nsB 0)                     ; 相位 B（奇数行）已采样次数
(define spp 0)                     ; 完整层数 = min(nsA, nsB)（HUD/进度条的 spp）
(define phase 0)                   ; 下一拍采哪个相位（0=A 偶数行，1=B 奇数行）
(define full 1)                    ; 1 = 本拍整帧（采样 + 重绘）
(define sqA 0.0)                   ; 相位 A 的序列相位（各相位独立推进）
(define sqB 0.0)                   ; 相位 B 的序列相位

;; 视角变了就把累积清零重新显影：不同视角的采样混在一张图上会出"鬼影"。
;; 一次拖动拍只需 NC 次 set_item!（≈0.4ms），比一拍采样便宜得多。
(define restart_view
  (lambda ()
    (define k 0)
    (while (< k NC) { (set_item! acc k 0.0) (set! k (+ k 1)) })
    (set! nsA 0) (set! nsB 0) (set! spp 0) (set! phase 0) (set! full 1)))

;; ---- 输入：拖动画面 = 环绕观察 -------------------------------------------
;; 跟手：手指往右拖 → 场景跟着向右转（机位绕到左侧，yaw 减小）；往下拖 → 场景
;; 往下倒 → 机位升到上方俯视（pitch 增大）。两者都只改**球的方位**，机位与朝向
;; 同时在三维中变化。只看位移不看点按，所以不需要"点按/拖动"阈值。
;; 落在右上角「退出」按钮上的按下沿已被 (EX.check)/BTN.track 吞掉，这里收不到。

(define drag 0)                    ; 1 = 手指正按着
(define lx 0) (define ly 0)        ; 上一拍的触点（像素）

(define turn_view
  (lambda (dx dy)
    (define ny 0.0) (define np 0.0)
    ;; 水平不设限：绕场景一整圈都行（平面的求交按射线方向符号判定，任何方位
    ;; 都能"望进去"看到盒内，外部的墙不会遮挡）。
    (set! ny (- cam_yaw (* TURN_K dx)))
    (set! np (+ cam_pitch (* TURN_K dy)))
    (if (> np PITCH_LIM) { (set! np PITCH_LIM) })
    (if (< np (- 0.0 PITCH_LIM)) { (set! np (- 0.0 PITCH_LIM)) })
    ;; 只有真的转过才重建基向量并清零累积（手指不动时不要白花这一拍的清表）
    (if (or (not (== ny cam_yaw)) (not (== np cam_pitch)))
        {
          (set! cam_yaw ny)
          (set! cam_pitch np)
          (set! hint_on 0)
          (setup_camera)
          (restart_view)
        }
        #f)))

(define handle_touch
  (lambda ()
    (define dx 0) (define dy 0)
    (if (Touch.take_press)
        {
          (set! drag 1)
          (set! lx (Touch.x))
          (set! ly (Touch.y))
        }
        #f)
    (if (== drag 1)
        (if (Touch.is_pressed)
            {
              (set! dx (- (Touch.x) lx))
              (set! dy (- (Touch.y) ly))
              (if (or (not (== dx 0)) (not (== dy 0)))
                  {
                    (set! lx (Touch.x))
                    (set! ly (Touch.y))
                    (turn_view dx dy)
                  }
                  #f)
            }
            {
              ;; 松手：只消费松开沿（无惯性、无点按语义）
              (Touch.take_release)
              (set! drag 0)
            })
        #f)))

;; 画画面区的一批行：py 从 ry0 起、步进 ryst。每行的分母取它所在相位的采样数
;; （nsA/nsB 最多差 1），乘上曝光后合成一个常数 kk，逐像素只剩一次乘法。
;; 夹取已可证明不需要：acc≥0、kk>0 ⇒ t=lr/（1+lr）∈［0,1］ ⇒
;; 255·t^γ ∈［0,255］ ⇒ floor 必然落在 0..254。
(define draw_picture
  (lambda (ry0 ryst)
    (define i 0) (define px 0) (define py 0)
    (define lr 0.0) (define lg 0.0) (define lb 0.0)
    (define cr 0) (define cg 0) (define cb 0)
    (define kA 0.0) (define kB 0.0) (define kk 0.0)
    (define sx 0.0) (define sy 0.0)
    (if (> nsA 0) { (set! kA (/ EXPOS nsA)) })
    (if (> nsB 0) { (set! kB (/ EXPOS nsB)) })
    (set! py ry0)
    (while (< py RH) {
      ;; 本行的分母：偶数行属相位 A、奇数行属相位 B
      (set! kk (if (== (mod py 2.0) 0.0) kA kB))
      (if (> kk 0.0)
          {
            (set! i (* py NCROW))
            (set! px 0)
            (set! sy (+ OY (* py PXW)))
            (while (< px RW) {
              ;; 均值（inv×曝光已合进 kk）→ Reinhard → gamma 2.2 → 0..254
              (set! lr (* (get_item acc i) kk))
              (set! lg (* (get_item acc (+ i 1)) kk))
              (set! lb (* (get_item acc (+ i 2)) kk))
              (set! lr (/ lr (+ 1.0 lr)))
              (set! lg (/ lg (+ 1.0 lg)))
              (set! lb (/ lb (+ 1.0 lb)))
              (set! cr (Math.floor (* 255.0 (Math.pow lr GAMMA))))
              (set! cg (Math.floor (* 255.0 (Math.pow lg GAMMA))))
              (set! cb (Math.floor (* 255.0 (Math.pow lb GAMMA))))
              (set! sx (+ OX (* px PXW)))
              (Gfx.fill_rect sx sy PXW PXW cr cg cb)
              (set! i (+ i 3))
              (set! px (+ px 1))
            })
          }
          #f)
      (set! py (+ py ryst))
    })))

;; 画面区之外的叠加层：首次拖动前的操作提示 + HUD（每拍都要重画）
(define draw_overlay
  (lambda ()
    (if (== hint_on 1)
        {
          ;; 抗锯齿字模的"覆盖率"是当 alpha 用的：同一位置反复叠画会越画越糊
          ;; （实测几拍后笔画发胖、相邻笔画黏连）。所以每拍先把底栏擦黑再画。
          (Gfx.fill_rect 0 BOT_Y CW BOT_H 0 0 0)
          (Gfx.draw_text_px PM HINT_S HINT_TX HINT_TY 96 104 122)
        }
        #f)
    (draw_hud)))

;; 整帧重绘（启动首帧、退出确认框关掉之后）：擦黑 + 全部行 + 叠加层
(define redraw_all
  (lambda ()
    (Gfx.fill_rect 0 0 CW CH 0 0 0)
    (draw_picture 0 1)
    (draw_overlay)))

;; ---- HUD -------------------------------------------------------------------

(define cat3 (lambda (a b c) (String.concat a (String.concat b c))))
(define cat5 (lambda (a b c d e) (String.concat a (String.concat b (cat3 c d e)))))

(define hud_s "")
(define hud_at -1)                 ; 上次重建 HUD 文案时的 spp（文案节流用）

(define draw_hud
  (lambda ()
    (define pw 0)
    (Gfx.fill_rect 0 0 HUD_W TOP_H 8 10 14)
    ;; 文案节流：只在 spp 变化时重建。隔拍交错时 spp 两拍才 +1，于是有一半的拍
    ;; 完全省掉 4 次 String.concat 与 2 次 atom_to_string（它们都是要分配字符串的
    ;; 本地库调用）；ms 读数最多滞后一层，肉眼无差别。
    (if (not (== spp hud_at))
        {
          (set! hud_at spp)
          (if (< spp SPP_MAX)
              (set! hud_s (cat5 "路径追踪 · spp " (String.atom_to_string spp) " · "
                                (String.atom_to_string last_ms) "ms"))
              (set! hud_s (cat3 "路径追踪 · spp " (String.atom_to_string spp) " · 显影完成")))
        }
        #f)
    (Gfx.draw_text_px PM hud_s HUD_X HUD_TY 228 224 208)
    ;; 显影进度条（贴顶栏底边）
    (set! pw (Math.floor (/ (* (+ 0.0 HUD_W) spp) (+ 0.0 SPP_MAX))))
    (if (> pw HUD_W) { (set! pw HUD_W) })
    (Gfx.fill_rect 0 (- TOP_H PROG_H) pw PROG_H 215 178 92)
    (Gfx.fill_rect pw (- TOP_H PROG_H) (- HUD_W pw) PROG_H 40 42 50)))

;; ---- 主流程：一个 tick = 全画面各加 1 个采样 ---------------------------------
;;
;; 路径追踪整体内联在 tick_render 里（原 trace_sample 闭包已去掉）：每个采样一次
;; 闭包调用要分配一整帧槽（~50 项），而且槽外的东西都退化成自由变量访问；内联后
;; 一个 tick 只分配一次帧，常量全部通过局部槽访问。k 前缀 = 常量快照（场景/光照/
;; 相机/ε），其余为工作寄存器；所有名字在本 lambda 内唯一（同一区域不得重名）。
;;
;; tick_fn 只做两件事：取输入（退出按钮/拖动改变视角）、再交给 tick_render。
;; 相机基向量在 tick_render 开头快照，所以拖动必须发生在那之前（否则本拍仍用旧朝向）。

(define tick_fn
  (lambda ()
    (EX.check)
    (handle_touch)
    (tick_render)))

(define tick_render
  (lambda ()
    (define t0 0.0)
    ;; ---- 常量快照 ----
    (define kS0X S0X) (define kS0Y S0Y) (define kS0Z S0Z)
    (define kS0R2 S0R2) (define kS0RI S0RI)
    (define kS0AR S0AR) (define kS0AG S0AG) (define kS0AB S0AB)
    (define kS1X S1X) (define kS1Y S1Y) (define kS1Z S1Z)
    (define kS1R2 S1R2) (define kS1RI S1RI)
    (define kS1AR S1AR) (define kS1AG S1AG) (define kS1AB S1AB)
    (define kS2X S2X) (define kS2Y S2Y) (define kS2Z S2Z)
    (define kS2R2 S2R2) (define kS2RI S2RI)
    (define kS2AR S2AR) (define kS2AG S2AG) (define kS2AB S2AB)
    (define kBX BX) (define kBY BY) (define kBZ BZ) (define kBR2 BR2)
    (define kLX0 LX0) (define kLZ0 LZ0) (define kLSZ LSZ)
    (define kLX1 LX1) (define kLZ1 LZ1)
    (define kLAOPI L_AOPI) (define kLER LE_R) (define kLEG LE_G) (define kLEB LE_B)
    (define kWA WA) (define kLRR LR_R) (define kLRG LR_G) (define kLRB LR_B)
    (define kRRR RR_R) (define kRRG RR_G) (define kRRB RR_B)
    (define kMD MAXD) (define kET EPS_T) (define kEO EPS_O)
    (define kRW RWF) (define kRH RHF) (define kUM U_MAX) (define kVM V_MAX)
    (define kEX eye_x) (define kEY eye_y) (define kEZ eye_z)
    (define kFX fwd_x) (define kFY fwd_y) (define kFZ fwd_z)
    (define kRX rgt_x) (define kRY rgt_y) (define kRZ rgt_z)
    (define kUX up_x) (define kUY up_y) (define kUZ up_z)
    ;; ---- 表 / 画布 ----
    (define tJ QJ) (define tL QL) (define tD QD)
    (define ac acc)
    (define nrw RW) (define nrh RH)
    ;; ---- 循环状态 ----
    (define i 0) (define px 0) (define py 0) (define ry0 0) (define ryst 1) (define dofull 0)
    (define sq 0.0) (define poff 0) (define qi 0.0) (define q2 0.0) (define q3 0.0)
    (define j1 0.0) (define j2 0.0) (define u 0.0) (define v 0.0)
    (define dx 0.0) (define dy 0.0) (define dz 0.0) (define dl 0.0)
    ;; ---- 追踪寄存器 ----
    (define rr 0.0) (define rg 0.0) (define rb 0.0)
    (define depth 0) (define thr 1.0) (define thg 1.0) (define thb 1.0)
    (define ox 0.0) (define oy 0.0) (define oz 0.0)
    (define tb 0.0) (define tobj 0) (define ocx 0.0) (define ocy 0.0) (define ocz 0.0)
    (define bq 0.0) (define cq 0.0) (define disc 0.0) (define dst 0.0) (define tt 0.0)
    (define hx 0.0) (define hy 0.0) (define hz 0.0)
    (define nx 0.0) (define ny 1.0) (define nz 0.0)
    (define ar 0.73) (define ag 0.73) (define ab 0.73)
    (define islit 0) (define lx 0.0) (define lz 0.0)
    (define Lx 0.0) (define Ly 0.0) (define Lz 0.0) (define d2 0.0) (define ndl 0.0)
    (define blk 0) (define gg 0.0)
    (define cu 0.0) (define cv 0.0) (define cw 0.0)
    (define ux 0.0) (define uy 0.0) (define uz 0.0) (define ul 0.0)
    (define vx 0.0) (define vy 0.0) (define vz 0.0)
    (if (< spp SPP_MAX)
        {
          (set! t0 (Diag.ms))
          ;; ---- 本拍采哪些行：平时隔拍交错（只采一半行），整帧拍（full）全采 ----
          (set! dofull full)
          (set! ry0 phase)
          (set! ryst 2)
          (if (== dofull 1) { (set! ry0 0) (set! ryst 1) })
          ;; 序列相位：两个相位各用各的计数器，保证每个像素每采一次下标 +1
          (set! sq (if (== phase 0) sqA sqB))
          (if (== dofull 1) { (set! sq sqA) })
          (set! poff 0)
          (set! py ry0)
          (while (< py nrh) {
            (set! i (* py NCROW))
            (set! px 0)
            (while (< px nrw) {
              ;; ===== 序列相位（每像素步进 37，与表长 1024 互质，打散相邻像素相关性）=====
              (set! poff (+ poff 37))
              (if (>= poff QN) { (set! poff (- poff QN)) })
              (set! qi (+ sq poff))
              (if (>= qi QN) { (set! qi (- qi QN)) })
              (set! q2 (* qi 2))
              ;; ===== 像素内抖动 → 相机射线 =====
              (set! j1 (get_item tJ q2))
              (set! j2 (get_item tJ (+ q2 1)))
              (set! u (* (- (* 2.0 (/ (+ px j1) kRW)) 1.0) kUM))
              (set! v (* (- 1.0 (* 2.0 (/ (+ py j2) kRH))) kVM))
              (set! dx (+ kFX (+ (* kRX u) (* kUX v))))
              (set! dy (+ kFY (+ (* kRY u) (* kUY v))))
              (set! dz (+ kFZ (+ (* kRZ u) (* kUZ v))))
              (set! dl (Math.sqrt (+ (+ (* dx dx) (* dy dy)) (* dz dz))))
              (set! dx (/ dx dl))
              (set! dy (/ dy dl))
              (set! dz (/ dz dl))
              ;; ===== 路径追踪（内联）=====
              (set! ox kEX) (set! oy kEY) (set! oz kEZ)
              (set! thr 1.0) (set! thg 1.0) (set! thb 1.0)
              (set! rr 0.0) (set! rg 0.0) (set! rb 0.0)
              (set! depth 0)
              (while (< depth kMD) {
                ;; ---- 最近求交 ----
                (set! tb 1.0e9)
                (set! tobj -1)
                ;; 三球联合包围球：线未穿过它 → 三个二次方程全部跳过
                (set! ocx (- ox kBX))
                (set! ocy (- oy kBY))
                (set! ocz (- oz kBZ))
                (set! bq (+ (+ (* ocx dx) (* ocy dy)) (* ocz dz)))
                (set! cq (- (+ (+ (* ocx ocx) (* ocy ocy)) (* ocz ocz)) kBR2))
                (if (> (- (* bq bq) cq) 0.0) {
                  ;; 球 0（d 已单位化：t = -b ± sqrt(b²-c)，b=oc·d，c=|oc|²-r²）
                  (set! ocx (- ox kS0X))
                  (set! ocy (- oy kS0Y))
                  (set! ocz (- oz kS0Z))
                  (set! bq (+ (+ (* ocx dx) (* ocy dy)) (* ocz dz)))
                  (set! cq (- (+ (+ (* ocx ocx) (* ocy ocy)) (* ocz ocz)) kS0R2))
                  (set! disc (- (* bq bq) cq))
                  (if (> disc 0.0) {
                    (set! dst (Math.sqrt disc))
                    (set! tt (- (- 0.0 bq) dst))
                    (if (<= tt kET) { (set! tt (+ (- 0.0 bq) dst)) })
                    (if (and (> tt kET) (< tt tb)) { (set! tb tt) (set! tobj 0) })
                  })
                  ;; 球 1
                  (set! ocx (- ox kS1X))
                  (set! ocy (- oy kS1Y))
                  (set! ocz (- oz kS1Z))
                  (set! bq (+ (+ (* ocx dx) (* ocy dy)) (* ocz dz)))
                  (set! cq (- (+ (+ (* ocx ocx) (* ocy ocy)) (* ocz ocz)) kS1R2))
                  (set! disc (- (* bq bq) cq))
                  (if (> disc 0.0) {
                    (set! dst (Math.sqrt disc))
                    (set! tt (- (- 0.0 bq) dst))
                    (if (<= tt kET) { (set! tt (+ (- 0.0 bq) dst)) })
                    (if (and (> tt kET) (< tt tb)) { (set! tb tt) (set! tobj 1) })
                  })
                  ;; 球 2
                  (set! ocx (- ox kS2X))
                  (set! ocy (- oy kS2Y))
                  (set! ocz (- oz kS2Z))
                  (set! bq (+ (+ (* ocx dx) (* ocy dy)) (* ocz dz)))
                  (set! cq (- (+ (+ (* ocx ocx) (* ocy ocy)) (* ocz ocz)) kS2R2))
                  (set! disc (- (* bq bq) cq))
                  (if (> disc 0.0) {
                    (set! dst (Math.sqrt disc))
                    (set! tt (- (- 0.0 bq) dst))
                    (if (<= tt kET) { (set! tt (+ (- 0.0 bq) dst)) })
                    (if (and (> tt kET) (< tt tb)) { (set! tb tt) (set! tobj 2) })
                  })
                })
                ;; ---- 地板 y=0（仅向下时相交；墙是有限平面，须做边界检查）----
                (if (< dy 0.0) {
                  (set! tt (/ (- 0.0 oy) dy))
                  (if (and (> tt kET) (< tt tb)) {
                    (set! hx (+ ox (* tt dx)))
                    (if (and (>= hx 0.0) (<= hx 1.0)) {
                      (set! hz (+ oz (* tt dz)))
                      (if (and (>= hz 0.0) (<= hz 1.0)) { (set! tb tt) (set! tobj 3) })
                    })
                  })
                })
                ;; ---- 天花板 y=1（含光源矩形）----
                (if (> dy 0.0) {
                  (set! tt (/ (- 1.0 oy) dy))
                  (if (and (> tt kET) (< tt tb)) {
                    (set! hx (+ ox (* tt dx)))
                    (if (and (>= hx 0.0) (<= hx 1.0)) {
                      (set! hz (+ oz (* tt dz)))
                      (if (and (>= hz 0.0) (<= hz 1.0)) { (set! tb tt) (set! tobj 4) })
                    })
                  })
                })
                ;; ---- 后墙 z=1 ----
                (if (> dz 0.0) {
                  (set! tt (/ (- 1.0 oz) dz))
                  (if (and (> tt kET) (< tt tb)) {
                    (set! hx (+ ox (* tt dx)))
                    (if (and (>= hx 0.0) (<= hx 1.0)) {
                      (set! hy (+ oy (* tt dy)))
                      (if (and (>= hy 0.0) (<= hy 1.0)) { (set! tb tt) (set! tobj 5) })
                    })
                  })
                })
                ;; ---- 左墙 x=0（黄）----
                (if (< dx 0.0) {
                  (set! tt (/ (- 0.0 ox) dx))
                  (if (and (> tt kET) (< tt tb)) {
                    (set! hy (+ oy (* tt dy)))
                    (if (and (>= hy 0.0) (<= hy 1.0)) {
                      (set! hz (+ oz (* tt dz)))
                      (if (and (>= hz 0.0) (<= hz 1.0)) { (set! tb tt) (set! tobj 6) })
                    })
                  })
                })
                ;; ---- 右墙 x=1（蓝）----
                (if (> dx 0.0) {
                  (set! tt (/ (- 1.0 ox) dx))
                  (if (and (> tt kET) (< tt tb)) {
                    (set! hy (+ oy (* tt dy)))
                    (if (and (>= hy 0.0) (<= hy 1.0)) {
                      (set! hz (+ oz (* tt dz)))
                      (if (and (>= hz 0.0) (<= hz 1.0)) { (set! tb tt) (set! tobj 7) })
                    })
                  })
                })
                (if (< tobj 0) break)              ; 从前口逸出：0 贡献
                ;; ---- 命中点 / 法线 / 材质 ----
                (set! hx (+ ox (* tb dx)))
                (set! hy (+ oy (* tb dy)))
                (set! hz (+ oz (* tb dz)))
                (set! islit 0)
                (if (== tobj 0) {
                  (set! nx (* (- hx kS0X) kS0RI)) (set! ny (* (- hy kS0Y) kS0RI)) (set! nz (* (- hz kS0Z) kS0RI))
                  (set! ar kS0AR) (set! ag kS0AG) (set! ab kS0AB) })
                (if (== tobj 1) {
                  (set! nx (* (- hx kS1X) kS1RI)) (set! ny (* (- hy kS1Y) kS1RI)) (set! nz (* (- hz kS1Z) kS1RI))
                  (set! ar kS1AR) (set! ag kS1AG) (set! ab kS1AB) })
                (if (== tobj 2) {
                  (set! nx (* (- hx kS2X) kS2RI)) (set! ny (* (- hy kS2Y) kS2RI)) (set! nz (* (- hz kS2Z) kS2RI))
                  (set! ar kS2AR) (set! ag kS2AG) (set! ab kS2AB) })
                (if (== tobj 3) { (set! nx 0.0) (set! ny 1.0) (set! nz 0.0)
                                  (set! ar kWA) (set! ag kWA) (set! ab kWA) })
                (if (== tobj 5) { (set! nx 0.0) (set! ny 0.0) (set! nz -1.0)
                                  (set! ar kWA) (set! ag kWA) (set! ab kWA) })
                (if (== tobj 6) { (set! nx 1.0) (set! ny 0.0) (set! nz 0.0)
                                  (set! ar kLRR) (set! ag kLRG) (set! ab kLRB) })
                (if (== tobj 7) { (set! nx -1.0) (set! ny 0.0) (set! nz 0.0)
                                  (set! ar kRRR) (set! ag kRRG) (set! ab kRRB) })
                (if (== tobj 4) {
                  (if (and (>= hx kLX0) (and (<= hx kLX1) (and (>= hz kLZ0) (<= hz kLZ1))))
                      { (set! islit 1) }
                      { (set! nx 0.0) (set! ny -1.0) (set! nz 0.0)
                        (set! ar kWA) (set! ag kWA) (set! ab kWA) })
                })
                ;; 相机直接看见光源：计发射项；弹射射线命中光源：NEE 已采样过，不加
                (if (== islit 1) {
                  (if (== depth 0) {
                    (set! rr (* thr kLER))
                    (set! rg (* thg kLEG))
                    (set! rb (* thb kLEB)) })
                  break
                })
                ;; ===== NEE 直接光（L 不归一化：省一次开方与三次除法）=====
                (set! ox (+ hx (* nx kEO)))
                (set! oy (+ hy (* ny kEO)))
                (set! oz (+ hz (* nz kEO)))
                (set! lx (+ kLX0 (* kLSZ (get_item tL q2))))
                (set! lz (+ kLZ0 (* kLSZ (get_item tL (+ q2 1)))))
                (set! Lx (- lx ox))
                (set! Ly (- 1.0 oy))
                (set! Lz (- lz oz))
                (set! d2 (+ (+ (* Lx Lx) (* Ly Ly)) (* Lz Lz)))
                ;; ndl = n·L（= ndotl·|L|，符号与 ndotl 相同）；Ly>0 在本场景恒成立
                (set! ndl (+ (+ (* nx Lx) (* ny Ly)) (* nz Lz)))
                (if (> ndl 0.0) {
                  (set! blk 0)
                  ;; 三球联合包围球：阴影射线多数空过，一次测试省掉三个二次方程
                  (set! ocx (- ox kBX))
                  (set! ocy (- oy kBY))
                  (set! ocz (- oz kBZ))
                  (set! bq (+ (+ (* ocx Lx) (* ocy Ly)) (* ocz Lz)))
                  (set! cq (- (+ (+ (* ocx ocx) (* ocy ocy)) (* ocz ocz)) kBR2))
                  (if (> (- (* bq bq) (* d2 cq)) 0.0) {
                    ;; t∈(0,1) 即交点落在"着色点→光源点"之间（L 未归一化，无需 dist）
                    (set! ocx (- ox kS0X))
                    (set! ocy (- oy kS0Y))
                    (set! ocz (- oz kS0Z))
                    (set! bq (+ (+ (* ocx Lx) (* ocy Ly)) (* ocz Lz)))
                    (set! cq (- (+ (+ (* ocx ocx) (* ocy ocy)) (* ocz ocz)) kS0R2))
                    (set! disc (- (* bq bq) (* d2 cq)))
                    (if (> disc 0.0) {
                      (set! dst (Math.sqrt disc))
                      (set! tt (/ (- (- 0.0 bq) dst) d2))
                      (if (< tt 0.0002) { (set! tt (/ (+ (- 0.0 bq) dst) d2)) })
                      (if (and (> tt 0.0002) (< tt 0.9998)) { (set! blk 1) })
                    })
                    (set! ocx (- ox kS1X))
                    (set! ocy (- oy kS1Y))
                    (set! ocz (- oz kS1Z))
                    (set! bq (+ (+ (* ocx Lx) (* ocy Ly)) (* ocz Lz)))
                    (set! cq (- (+ (+ (* ocx ocx) (* ocy ocy)) (* ocz ocz)) kS1R2))
                    (set! disc (- (* bq bq) (* d2 cq)))
                    (if (> disc 0.0) {
                      (set! dst (Math.sqrt disc))
                      (set! tt (/ (- (- 0.0 bq) dst) d2))
                      (if (< tt 0.0002) { (set! tt (/ (+ (- 0.0 bq) dst) d2)) })
                      (if (and (> tt 0.0002) (< tt 0.9998)) { (set! blk 1) })
                    })
                    (set! ocx (- ox kS2X))
                    (set! ocy (- oy kS2Y))
                    (set! ocz (- oz kS2Z))
                    (set! bq (+ (+ (* ocx Lx) (* ocy Ly)) (* ocz Lz)))
                    (set! cq (- (+ (+ (* ocx ocx) (* ocy ocy)) (* ocz ocz)) kS2R2))
                    (set! disc (- (* bq bq) (* d2 cq)))
                    (if (> disc 0.0) {
                      (set! dst (Math.sqrt disc))
                      (set! tt (/ (- (- 0.0 bq) dst) d2))
                      (if (< tt 0.0002) { (set! tt (/ (+ (- 0.0 bq) dst) d2)) })
                      (if (and (> tt 0.0002) (< tt 0.9998)) { (set! blk 1) })
                    })
                  })
                  (if (== blk 0) {
                    ;; g = ndotl·cosl·(A/π)/d² = ndl·Ly·(A/π)/d⁴
                    (set! gg (* ndl (* Ly (/ kLAOPI (* d2 d2)))))
                    (set! rr (+ rr (* thr (* ar (* kLER gg)))))
                    (set! rg (+ rg (* thg (* ag (* kLEG gg)))))
                    (set! rb (+ rb (* thb (* ab (* kLEB gg)))))
                  })
                })
                ;; ===== 余弦加权半球弹射（切平面系数由序列表预生成）=====
                ;; Lambertian：BRDF/pdf 相消，吞吐量只乘反照率
                (set! thr (* thr ar))
                (set! thg (* thg ag))
                (set! thb (* thb ab))
                ;; 最后一弹的方向不再使用（循环即结束），跳过采样
                (if (< depth (- kMD 1)) {
                  (set! q3 (* qi 3))
                  (set! cu (get_item tD q3))
                  (set! cv (get_item tD (+ q3 1)))
                  (set! cw (get_item tD (+ q3 2)))
                  ;; 局部标架（smallpt 技巧，|nx|>0.1 时取 (0,1,0)×n 否则 (1,0,0)×n）
                  (if (or (< nx -0.1) (> nx 0.1))
                      { (set! ux nz) (set! uy 0.0) (set! uz (- 0.0 nx)) }
                      { (set! ux 0.0) (set! uy (- 0.0 nz)) (set! uz ny) })
                  (set! ul (Math.sqrt (+ (+ (* ux ux) (* uy uy)) (* uz uz))))
                  (set! ux (/ ux ul))
                  (set! uy (/ uy ul))
                  (set! uz (/ uz ul))
                  ;; v = cross(n, u)
                  (set! vx (- (* ny uz) (* nz uy)))
                  (set! vy (- (* nz ux) (* nx uz)))
                  (set! vz (- (* nx uy) (* ny ux)))
                  ;; d = u·cu + v·cv + n·cw（标架正交，结果已单位化）
                  (set! dx (+ (+ (* ux cu) (* vx cv)) (* nx cw)))
                  (set! dy (+ (+ (* uy cu) (* vy cv)) (* ny cw)))
                  (set! dz (+ (+ (* uz cu) (* vz cv)) (* nz cw)))
                })
                (set! depth (+ depth 1))
              })
              ;; ===== 累积（局部槽承接，循环外写回 acc）=====
              (set_item! ac i (+ (get_item ac i) rr))
              (set_item! ac (+ i 1) (+ (get_item ac (+ i 1)) rg))
              (set_item! ac (+ i 2) (+ (get_item ac (+ i 2)) rb))
              (set! i (+ i 3))
              (set! px (+ px 1))
            })
            (set! py (+ py ryst))
          })
          (set! last_ms (Math.floor (- (Diag.ms) t0)))
          ;; ---- 计数 / 相位推进 / 完整层数 ----
          (if (== dofull 1)
              {
                (set! nsA (+ nsA 1))
                (set! nsB (+ nsB 1))
                (set! sqA (+ sqA 1)) (if (>= sqA QN) { (set! sqA 0) })
                (set! sqB (+ sqB 1)) (if (>= sqB QN) { (set! sqB 0) })
                (set! full 0)
                (set! phase 0)
              }
              {
                (if (== phase 0)
                    {
                      (set! nsA (+ nsA 1))
                      (set! sqA (+ sqA 1)) (if (>= sqA QN) { (set! sqA 0) })
                    }
                    {
                      (set! nsB (+ nsB 1))
                      (set! sqB (+ sqB 1)) (if (>= sqB QN) { (set! sqB 0) })
                    })
                (set! phase (- 1 phase))
              })
          (set! spp (if (< nsA nsB) nsA nsB))
          ;; ---- 上屏：整帧拍要擦黑后整帧重画，交错拍只重画本拍那半行 ----
          (if (== dofull 1) { (Gfx.fill_rect 0 0 CW CH 0 0 0) })
          (draw_picture ry0 ryst)
          (draw_overlay)
          (EX.draw_button)
          (Gfx.refresh)
        }
        { })))

;; ---- 启动 ------------------------------------------------------------------

(define init_i 0)
(while (< init_i NC) { (push acc 0.0) (set! init_i (+ init_i 1)) })

;; ---- 退出：硬 A/ESC / 右上角「退出」按钮 → 宿主全局确认框 ------------------
;;  确认 → 宿主本帧末销毁本 App；留下 → 重绘当前显影进度（累积缓冲仍在）。
;;  同时丢掉在途手势：确认框打开期间手指已抬起，若还留着 drag=1，下一拍会把那次
;;  迟到的松开当成拖动起点（触点跳变 → 视角凭空转一下）。

(define stay_redraw
  (lambda ()
    (set! drag 0)
    (redraw_all)))

(EX.install_with stay_redraw)
(EX.on_resume relayout)
(layout_init)
(setup_camera)
(build_tables)
(Gfx.clear)
(redraw_all)
(EX.draw_button)
(Gfx.refresh)

(define _timer 0)
(set! _timer (System.set_interval TICK_MS tick_fn))
