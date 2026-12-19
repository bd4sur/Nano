;@id=plume
;@title=热羽流
;@version=2026-12-19
;; ============================================================================
;; 热羽流（plume）—— 灵机 App：热浮力羽流 / 余烬（Rayleigh–Bénard 的粗糙版）
;;
;; 物理：每颗粒子带一个温度 T（0..1 的无量纲"超温"），受三件事支配：
;;   ① **浮力**：a_y = −(T − T_amb)·g   —— 热的上浮、冷的下沉（这就是羽流的唯一驱动）；
;;   ② **牛顿冷却**：T ← T − (T − T_amb)·k·dt —— 上升过程中被环境卷吸（entrainment）降温，
;;      于是羽流越往上越"散"、越暗，最后变成飘落的余烬；
;;   ③ **剪切 + 卷曲**：环境水平风随高度/时间变化（低频谱），并有一个指向源轴的
;;      弱回复力 —— 两者合起来把羽流搓成蘑菇云的卷边（真实羽流的涡环特征）。
;; 源在屏幕底部中央：粒子烧尽（T→T_amb）或飞出画面就在源头重投，热源持续供料。
;;
;; 观感：温度着色的加色丝 —— 高温黄白、中温橙、低温橙红（火焰色盘，整体提亮），
;; 并叠一层逐颗相位不同的闪烁（余烬的"明灭"）。丝长 ∝ 速度（快的地方拉得长）。
;;
;; 可断言量（诊断行）：**浮力通量** flux = mean(T·(−v_y)) 恒为正（羽流确实在上升）、
;; 平均高度 ymean 与平均温度 Tmean 趋于定常（稳态羽流）。
;;
;; **任意分辨率 / 任意字号**（2026-12-19 改造）：原实现按 320×240 固定分辨率 +
;; 固定 12px 字模写死源宽（60/96）、浮力/剪切（330/260）、重投速度（40/26/30/55）、
;; 底边余量（3px）、热源光斑（34px @ y=SH-6）、丝宽（1.5/1.0）与偏移（0.8）以及
;; HUD 文字 (6,222)。现以 320×240 + 中号 12px 为设计基准，由「现测画布尺寸 +
;; 宿主语义中号字号」在 layout_init 现算全部几何：
;;   · 顶栏（右上角「退出」按钮）与底栏（左下角「热羽流」标题）布局高度都 =
;;     round(1.6 × 中号行高)（下限：容下墨高与「退出」按钮），但**不画空白栏底**：
;;     羽流铺满整屏，文字按墨迹盒、按钮按矩形叠加在上下布局区内并垂直居中
;;     （右上角按钮经 (EX.set_bar_h 栏高) 与顶栏中线对齐）；
;;   · 物理位置/速度/加速度与热源光斑按 SC=min(W/320,H/240) 等比缩放，剪切空间频率
;;     按 1/SC 缩放（320×240 下与原值逐值相同）；粒子数保持 NP=560（不随面积膨胀）；
;;   · 字号只取宿主语义**中号**（(Gfx.font_role_px 1)），文字用 (Gfx.draw_text_px)
;;     显式字号，宽度用 (Gfx.text_width_px) 实测；极端字号下逐 px 收小有效 PM
;;     （下限 8），保证标题放得下。
;; 只涉及 Nano-WASM-GUI 目标（infer/build_wasm_gui.sh 产物），与 infer/web/ 无关。
;;
;; **性能优化**（2026-12-19，画质/物理口径不变）：热路径内联原 hsv/seg（去掉
;; 每颗 3 次用户 lambda 调用与闭包分配）、去掉未使用的 Math.sqrt、温度→RGB 走
;; 启动时预计算的 512 级颜色表、剪切 sin 走 2048 项共享正弦表、余烬闪烁相位用
;; 复数旋转递推（每颗省一次 Math.sin）、每拍常量与表句柄局部槽化；节拍 33→16ms
;; （最高 60fps，dt 仍按墙钟实测，物理速度不变）。
;;
;; 解释器约束（manual.md + doc/AGENTS.md）：算术恒二元；无 list/let/map；
;; 局部量在 lambda 体首部一次声明；cond 子句只容一个表达式；只有 #f 是假；
;; 一元取负写 (- 0.0 x)；热路径不写 define；运行期不造字符串。
;;
;; 诊断行（每次 layout_init 一条）：
;;   [plume] layout screen=WxH sx= sy= sc= ks= k= pmw= pm= lh= ih= bar= top= bot=
;;           boty= hud=x,ty,tw,maxw ex=x,y,w,h
;;           geo=cx,spread_i,spread_r,gb,wa,botm,topm,initvy,spawnvx,spawnvy0,spawnvy1,
;;               shear,seg,glowx,glowy,glowr,lw1,lw2,off np=560
;; 物理诊断行（每 30 拍）：[fx] plume flux=<浮力通量> Tmean=<平均温度> ymean=<平均高度>
;;                        ms=<每拍 ms>
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native Diag)
(native System)

(import EX "app/lib/exit.scm")

;; ---- 画布 / 设计基准 / 版面（320x240 + 中号 12px）-------------------------
(define DW 320.0)
(define DH 240.0)
(define SW 320)                    ; 画布宽（layout_init 现测）
(define SH 240)                    ; 画布高
(define SX 1.0)                    ; SW / 320
(define SY 1.0)                    ; SH / 240
(define SC 1.0)                    ; min(SX, SY)：物理/图元视觉比例
(define KS 1.0)                    ; PM / 12（字号比例）
(define K 1.0)                     ; min(max(SC, KS), SY)：线宽/偏移/边距比例
(define PMW 12)                    ; 宿主语义中号字号（诊断用）
(define PM 12)                     ; 有效中号字号（极端字号下逐 px 收小，下限 8）
(define LH 16)                     ; 中号行高（现问宿主）
(define IH 11)                     ; 中号墨高（「中」基线上高 + 下深）

;; ---- 两栏 / 版面（初值 = 320x240 基准；layout_init 现算）------------------
;; 栏高只作为叠加内容的纵向布局锚点（不绘制空白底色条）；羽流铺满整屏。
(define BAR_H 26)                  ; 顶栏 / 底栏布局高 = round(1.6 × LH)
(define TOP_H 26)                  ; 顶栏布局高
(define BOT_H 26)                  ; 底栏布局高
(define BOT_Y 214)                 ; 底栏布局上沿（贴屏底）
(define HUD_X 6)                   ; 底栏标题左缘
(define HUD_TY 221)                ; 底栏标题墨迹顶（按墨迹盒垂直居中）
(define HUD_TW 48)                 ; 标题实测像素宽（诊断用）
(define HUD_MAXW 308)              ; 标题可用宽
(define HUD_S "热羽流")

;; ---- 羽流几何/物理（初值 = 320x240 基准；layout_init 按 SC 现算）----------
(define CX 160.0)                  ; 源轴 / 屏幕水平中心
(define SPREAD_I 60.0)             ; 初始散布全宽（±半宽）
(define SPREAD_R 96.0)             ; 重投源散布全宽
(define GB 330.0)                  ; 浮力加速度（px/s² 每单位超温）
(define WA 260.0)                  ; 环境剪切加速度（px/s²）
(define BOT_M 3.0)                 ; 重投点距屏底
(define TOP_M 1.0)                 ; 飞出上边界判据
(define INIT_VY 40.0)              ; 初速度向下随机幅度
(define SPAWN_VX 26.0)             ; 重投横向随机速度幅度
(define SPAWN_VY0 30.0)            ; 重投上抛速度基数
(define SPAWN_VY1 55.0)            ; 重投上抛速度随机幅度
(define SHEAR_K 0.021)             ; 剪切空间频率（屏幕坐标下 /SC）
(define SEG_T 0.16)                ; 丝长 = 速度 × 该曝光时间
(define GLOW_X 160.0)              ; 炉口光斑中心
(define GLOW_Y 234.0)
(define GLOW_R 34.0)               ; 炉口光斑半径
(define LW1 1.5)                   ; 主丝线宽
(define LW2 1.0)                   ; 副丝线宽
(define OFF 0.8)                   ; 副丝偏移

(define TICK_MS 16)                ; 60fps 节拍（dt 实测，物理与帧率无关）
(define NP 560)                    ; 粒子（余烬）数（与基准一致，不随面积膨胀）
(define AMB 0.06)                  ; 环境温度（无量纲）
(define KC 1.10)                   ; 冷却系数（1/s）
(define DRAG 0.85)                 ; 阻尼（1/s）

;; ---- 版面小工具（本解释器没有 min/max/let；算术恒二元）--------------------
(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))
;; 设计 px → 屏幕 px（边距/厚度用；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 1 (rnd (* n K))))))
;; 文本像素宽（按当前有效 PM 实测）
(define tw (lambda (s) (Gfx.text_width_px PM s)))
;; 字模度量：行高 / 墨高（墨高 = CJK「中」的基线上高 + 基线下深）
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
;; 按像素宽裁剪（放得下原样返回，只在 layout 时调用）
(define clip_px
  (lambda (s maxw)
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
        })))

;; ---- 版面现算（启动一次；从后台/设置页返回时经 EX.on_resume 再算一次）-----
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
      (if (< BOT_Y 1) (set! BOT_Y 1) #f)

      ;; 底部标题（原 HUD 左下角）：水平左缘按 K，垂直按墨迹盒在底栏内居中
      (set! HUD_X (u 6))
      (set! HUD_MAXW (max2 1 (- SW (* 2 HUD_X))))
      (set! HUD_S (clip_px "热羽流" HUD_MAXW))
      (set! HUD_TW (max2 1 (rnd (tw HUD_S))))
      (set! HUD_TY (+ BOT_Y (vcen 0 BOT_H)))

      ;; 羽流几何/物理按 SC 等比缩放（320x240 下与原值逐值相同）
      (set! CX (* (+ 0.0 SW) 0.5))
      (set! SPREAD_I (* 60.0 SC))
      (set! SPREAD_R (* 96.0 SC))
      (set! GB (* 330.0 SC))
      (set! WA (* 260.0 SC))
      (set! BOT_M (* 3.0 SC))
      (set! TOP_M (* 1.0 SC))
      (set! INIT_VY (* 40.0 SC))
      (set! SPAWN_VX (* 26.0 SC))
      (set! SPAWN_VY0 (* 30.0 SC))
      (set! SPAWN_VY1 (* 55.0 SC))
      (set! SHEAR_K (/ 0.021 (max2 0.01 SC)))
      (set! LW1 (max2 1.0 (* 1.5 K)))
      (set! LW2 (max2 1.0 (* 1.0 K)))
      (set! OFF (* 0.8 K))
      (set! GLOW_X CX)
      (set! GLOW_Y (- (+ 0.0 SH) (* 6.0 SC)))
      (set! GLOW_R (* 34.0 SC))

      ;; 放得下吗？放不下就逐 px 收小有效字号（下限 8）
      (if (> (tw "热羽流") HUD_MAXW) (set! ok 0) #f)
      (if (> (rnd EX.btn_w) SW) (set! ok 0) #f)
      (if (> BAR_H SH) (set! ok 0) #f)
      ok
    }))

(define diag_layout
  (lambda () {
    (display "[plume] layout screen=") (display SW) (display "x") (display SH)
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
    (display ",") (display HUD_TW) (display ",") (display HUD_MAXW)
    (display " ex=") (display (rnd (EX.bx))) (display ",")
    (display (rnd EX.btn_y)) (display ",")
    (display (rnd EX.btn_w)) (display ",") (display (rnd EX.btn_h))
    (display " geo=") (display (Math.to_fixed CX 3)) (display ",")
    (display (Math.to_fixed SPREAD_I 3)) (display ",")
    (display (Math.to_fixed SPREAD_R 3)) (display ",")
    (display (Math.to_fixed GB 3)) (display ",")
    (display (Math.to_fixed WA 3)) (display ",")
    (display (Math.to_fixed BOT_M 3)) (display ",")
    (display (Math.to_fixed TOP_M 3)) (display ",")
    (display (Math.to_fixed INIT_VY 3)) (display ",")
    (display (Math.to_fixed SPAWN_VX 3)) (display ",")
    (display (Math.to_fixed SPAWN_VY0 3)) (display ",")
    (display (Math.to_fixed SPAWN_VY1 3)) (display ",")
    (display (Math.to_fixed SHEAR_K 5)) (display ",")
    (display (Math.to_fixed SEG_T 3)) (display ",")
    (display (Math.to_fixed GLOW_X 3)) (display ",")
    (display (Math.to_fixed GLOW_Y 3)) (display ",")
    (display (Math.to_fixed GLOW_R 3)) (display ",")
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
      (build)
      (set! LASTMS (Diag.ms))
      #t
    }))

;; ---- 状态 ----------------------------------------------------------------
(define T 0.0)
(define LASTMS 0)
(define FRAMES 0)
(define TICKS 0)
(define ACC 0.0)
(define FLUX 0.0)
(define TMEAN 0.0)
(define YMEAN 0.0)
(define PX '())
(define PY '())
(define VX '())
(define VY '())
(define PT '())                    ; 温度

;; ---- 颜色寄存器 ----------------------------------------------------------
(define HR 0.0)
(define HG 0.0)
(define HB 0.0)
(define _h6 0.0)
(define _hi 0.0)
(define _hf 0.0)
(define _p 0.0)
(define _q 0.0)
(define _w 0.0)

;; ---- 预计算表（启动时一次；热路径零闭包分配 / 零三角函数）-----------------
(define RT '())                    ; 温度→RGB 颜色表（512 级，按 tf 取最近格）
(define GT '())
(define BT '())
(define SINT '())                  ; 正弦表（2048+1 项，剪切空间风）
(define SIN_K 0.0)                 ; 2048 / (2π)
(define S17 0.0)                   ; sin(1.7)（逐颗闪烁相位递推步进）
(define C17 1.0)                   ; cos(1.7)
(define TWO_PI 6.283185307)

(define hsv
  (lambda (h s v)
    (set! _h6 (* (mod (+ h 64.0) 1.0) 6.0))
    (set! _hi (Math.floor _h6))
    (set! _hf (- _h6 _hi))
    (set! _p (* v (- 1.0 s)))
    (set! _q (* v (- 1.0 (* s _hf))))
    (set! _w (* v (- 1.0 (* s (- 1.0 _hf)))))
    (cond ((< _hi 1.0) { (set! HR (* v 255.0)) (set! HG (* _w 255.0)) (set! HB (* _p 255.0)) })
          ((< _hi 2.0) { (set! HR (* _q 255.0)) (set! HG (* v 255.0)) (set! HB (* _p 255.0)) })
          ((< _hi 3.0) { (set! HR (* _p 255.0)) (set! HG (* v 255.0)) (set! HB (* _w 255.0)) })
          ((< _hi 4.0) { (set! HR (* _p 255.0)) (set! HG (* _q 255.0)) (set! HB (* v 255.0)) })
          ((< _hi 5.0) { (set! HR (* _w 255.0)) (set! HG (* _p 255.0)) (set! HB (* v 255.0)) })
          (else       { (set! HR (* v 255.0)) (set! HG (* _p 255.0)) (set! HB (* _q 255.0)) }))))

(define build_tables
  (lambda ()
    (define i 0)
    (define n 0)
    (define step 0.0)
    (define tfn 0.0)
    (set! RT (cons 0.0 '())) (pop RT)
    (set! GT (cons 0.0 '())) (pop GT)
    (set! BT (cons 0.0 '())) (pop BT)
    (set! n 512)
    (set! i 0)
    (while (< i n) {
      (set! tfn (/ (+ 0.0 i) 511.0))
      (hsv (+ 0.02 (* 0.15 tfn)) (- 0.88 (* 0.42 tfn)) 1.0)
      (push RT HR) (push GT HG) (push BT HB)
      (set! i (+ i 1))
    })
    (set! SINT (cons 0.0 '())) (pop SINT)
    (set! n 2048)
    (set! step (/ TWO_PI (+ 0.0 n)))
    (set! i 0)
    (while (<= i n) {
      (push SINT (Math.sin (* (+ 0.0 i) step)))
      (set! i (+ i 1))
    })
    (set! SIN_K (/ (+ 0.0 n) TWO_PI))
    (set! S17 (Math.sin 1.7))
    (set! C17 (Math.cos 1.7))
    #t))

;; ---- 初始化：均匀散布（第一拍就会被源重投成羽流）------------------------
(define build
  (lambda ()
    (define lx (cons 0 '()))
    (define ly (cons 0 '()))
    (define lvx (cons 0 '()))
    (define lvy (cons 0 '()))
    (define lt (cons 0 '()))
    (pop lx) (pop ly) (pop lvx) (pop lvy) (pop lt)
    (define i 0)
    (while (< i NP) {
      (push lx (+ CX (* SPREAD_I (- (Math.random) 0.5))))
      (push ly (* (Math.random) SH))
      (push lvx 0.0)
      (push lvy (- 0.0 (* INIT_VY (Math.random))))
      (push lt (+ AMB (* (- 1.0 AMB) (Math.random))))
      (set! i (+ i 1))
    })
    (set! PX lx) (set! PY ly) (set! VX lvx) (set! VY lvy) (set! PT lt)))

;; ---- 每拍 ----------------------------------------------------------------
(define draw
  (lambda (t dt)
    (define i 0)
    (define x 0.0)
    (define y 0.0)
    (define vx 0.0)
    (define vy 0.0)
    (define tf 0.0)
    (define nx 0.0)
    (define ny 0.0)
    (define fl 0.0)
    (define tm 0.0)
    (define ym 0.0)
    (define kk 0.0)
    (define k2 0.0)
    (define shx 0.0)
    (define shs 0.0)
    (define cidx 0.0)
    (define hr 0.0)
    (define hg 0.0)
    (define hb 0.0)
    (define r1 0.0)
    (define g1 0.0)
    (define b1 0.0)
    (define r2 0.0)
    (define g2 0.0)
    (define b2 0.0)
    (define fsi 0.0)
    (define fci 0.0)
    (define fsi0 0.0)
    (define fci0 0.0)
    ;; 热路径局部槽（几何/常量/表句柄每拍读一次）
    (define lpx PX) (define lpy PY) (define lvx VX)
    (define lvy VY) (define lpt PT)
    (define rt RT) (define gt GT) (define bt BT)
    (define sint SINT) (define sink SIN_K)
    (define s17 S17) (define c17 C17)
    (define np NP) (define cx CX) (define sh SH)
    (define gb GB) (define wa WA) (define sk SHEAR_K)
    (define segt SEG_T) (define lw1 LW1) (define lw2 LW2)
    (define off OFF)
    (define spread_r SPREAD_R) (define bot_m BOT_M) (define top_m TOP_M)
    (define spawn_vx SPAWN_VX) (define spawn_vy0 SPAWN_VY0)
    (define spawn_vy1 SPAWN_VY1)
    (define amb AMB) (define kc KC)
    (define shrink_i (- 1.0 (* DRAG dt)))
    (define cool_k (* kc dt))
    (define gbdt (* gb dt))
    (define wadt (* wa dt))
    (define rest_k (* 0.30 dt))
    (set! fsi (Math.sin (* t 9.0)))
    (set! fci (Math.cos (* t 9.0)))
    (Gfx.clear)
    (set! fl 0.0)
    (set! tm 0.0)
    (set! ym 0.0)
    (set! i 0)
    (while (< i np) {
      (set! x (get_item lpx i))
      (set! y (get_item lpy i))
      (set! vx (get_item lvx i))
      (set! vy (get_item lvy i))
      (set! tf (get_item lpt i))
      ;; ① 牛顿冷却（环境卷吸）
      (set! tf (- tf (* (- tf amb) cool_k)))
      ;; ② 浮力：热上升、冷下沉
      (set! vy (- vy (* (- tf amb) gbdt)))
      ;; ③ 环境剪切（随高度与时间变化的低频谱，查共享正弦表）+ 指向源轴弱回复
      (set! shx (mod (+ (+ (* y sk) (* t 0.90)) TWO_PI) TWO_PI))
      (set! shs (get_item sint (* shx sink)))
      (set! vx (+ vx (* shs wadt)))
      (set! vx (- vx (* (- x cx) rest_k)))
      ;; ④ 阻尼
      (set! vx (* vx shrink_i))
      (set! vy (* vy shrink_i))
      (set! x (+ x (* vx dt)))
      (set! y (+ y (* vy dt)))
      ;; ---- 温度着色：查预计算表 + 余烬明灭（相位递推，零三角函数）--------
      (set! cidx (* tf 511.0))
      (set! hr (get_item rt cidx))
      (set! hg (get_item gt cidx))
      (set! hb (get_item bt cidx))
      (set! kk (* (+ 1.05 (* 0.85 tf))
                  (+ 0.85 (* 0.15 fsi))))
      (set! r1 (* hr kk))
      (set! g1 (* hg kk))
      (set! b1 (* hb kk))
      (set! k2 (* 0.50 kk))
      (set! r2 (* hr k2))
      (set! g2 (* hg k2))
      (set! b2 (* hb k2))
      (set! nx (+ x (* vx segt)))
      (set! ny (+ y (* vy segt)))
      (Gfx.draw_line_aa x y nx ny lw1 r1 g1 b1)
      (Gfx.draw_line_aa (+ x off) (+ y off) (+ nx off) (+ ny off) lw2 r2 g2 b2)
      ;; 下一颗的闪烁相位（+1.7 rad，复数旋转递推）
      (set! fsi0 (+ (* fsi c17) (* fci s17)))
      (set! fci0 (- (* fci c17) (* fsi s17)))
      (set! fsi fsi0)
      (set! fci fci0)
      ;; ---- 诊断累加 ------------------------------------------------------
      (set! fl (+ fl (* tf (- 0.0 vy))))
      (set! tm (+ tm tf))
      (set! ym (+ ym y))
      ;; ---- 烧尽 / 飞出画面 → 在源头重投（热源供料）-----------------------
      (if (< tf 0.10)
          { (set! x (+ cx (* spread_r (- (Math.random) 0.5))))
            (set! y (- (+ 0.0 sh) bot_m))
            (set! vx (* spawn_vx (- (Math.random) 0.5)))
            (set! vy (- 0.0 (+ spawn_vy0 (* spawn_vy1 (Math.random)))))
            (set! tf (+ 0.80 (* 0.20 (Math.random))))
          }
          #f)
      (if (< y top_m)
          { (set! x (+ cx (* spread_r (- (Math.random) 0.5))))
            (set! y (- (+ 0.0 sh) bot_m))
            (set! vx (* spawn_vx (- (Math.random) 0.5)))
            (set! vy (- 0.0 (+ spawn_vy0 (* spawn_vy1 (Math.random)))))
            (set! tf (+ 0.80 (* 0.20 (Math.random))))
          }
          #f)
      (set_item! lpx i x)
      (set_item! lpy i y)
      (set_item! lvx i vx)
      (set_item! lvy i vy)
      (set_item! lpt i tf)
      (set! i (+ i 1))
    })
    (set! FLUX (/ fl np))
    (set! TMEAN (/ tm np))
    (set! YMEAN (/ ym np))
    ;; 热源本体：底边中央一条柔光（羽流的"炉口"）
    (Gfx.fill_glow_aa GLOW_X GLOW_Y GLOW_R 255.0 170.0 70.0 0.30)))

(define hud
  (lambda ()
    (Gfx.draw_text_px PM HUD_S HUD_X HUD_TY 150 255 215)))

;; ---- 每拍 ----------------------------------------------------------------
(define tick
  (lambda ()
    (define now 0)
    (define dt 0.0)
    (define w0 0)
    (set! w0 (Diag.ms))
    (set! now w0)
    (set! dt (/ (- now LASTMS) 1000.0))
    (set! LASTMS now)
    (if (> dt 0.2) (set! dt 0.033) #f)
    (set! T (+ T dt))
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
          (display "[fx] plume flux=") (display FLUX)
          (display " Tmean=") (display TMEAN)
          (display " ymean=") (display YMEAN)
          (display " ms=") (display (/ ACC 30.0))
          (newline)
          (set! FRAMES 0)
          (set! ACC 0.0)
        }
        #f)))

;; ---- 启动 ----------------------------------------------------------------
(define _timer 0)

(EX.install)
(EX.on_resume relayout)
(layout_init)
(build_tables)
(build)
(set! LASTMS (Diag.ms))
(draw 0.0 0.0)
(hud)
(EX.draw_button)
(Gfx.refresh)
(set! _timer (System.set_interval TICK_MS tick))
