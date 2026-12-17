;@id=touchgravity
;@title=重力小球
;@version=2026-12-17
;; ============================================================================
;; 触屏重力球（Touch + Gravity）—— Nano「灵机应用程序」示例
;;
;; 运行环境：灵机（Animac）解释器 + Nano Gfx / Touch / Imu 本地库
;;
;; 本 App 是 Touch / Imu 两个输入本地库的**用法示范兼验收程序**：
;;   · Touch —— 手指按住时小球被"抓"在指尖，松手可甩出（速度即手指速度）；
;;               绿色十字准星画在触点上，实时反映触点坐标。
;;   · Imu   —— 重力向量 (Imu.gravity_x, Imu.gravity_y) 直接驱动小球物理；
;;               右上角罗盘黄点指向 yaw（磁航向），右侧洋红点表示 pitch（仰角）。
;;
;; **任意分辨率 / 任意字号**（2026-12-17 改造）：原实现按 320x240 固定分辨率 +
;;   固定 12px 字模写死全部几何（顶栏 30px 两行读数、罗盘 CX=W-36/CY=52/CR=18、
;;   仰角条 PX=W-12/PBASE=52/PSPAN=18、球半径 6、准星 ±9/半径 13 等）。现在以
;;   320x240 的版面比例为设计基准，由「现测画布尺寸 + 宿主语义中号字号」在
;;   layout_init 现算全部屏幕几何：
;;   · 顶栏（touch 读数 + 重力读数 + 右上角「退出」按钮）与底栏（roll/pitch +
;;     yaw 读数）高度都 = round(1.6 × 中号字体行高)（下限容下墨高与退出按钮）；
;;     栏内文字一律按墨迹盒在栏内垂直居中，右上角「退出」经 (EX.set_bar_h 栏高)
;;     与顶栏共用同一条中线；
;;   · 罗盘/仰角条/小球/准星随 SC=min(W/320,H/240) 等比缩放，水平定位按屏宽比例；
;;     顶/底栏底色之外，主画面仍是整屏重力球演示，物理边界沿用整屏（与 320x240
;;     基准一致）；重力量纲随 SC 缩放，使小球跨屏耗时/轨迹比例不随分辨率漂移；
;;   · 文字一律 (Gfx.draw_text_px PM) 显式字号 + (Gfx.text_width_px) 实测并裁剪，
;;     不再依赖 (Gfx.set_font) 的进程级单例；极端字号下 layout_init 逐 px 收小
;;     有效 PM（下限 8），保证读数/按钮与两栏都放得下；
;;   · (EX.on_resume relayout) 在从后台/设置页恢复（字号可能变化）时重排。
;; 只涉及 Nano-WASM-GUI 目标（infer/build_wasm_gui.sh 产物），与 infer/web/ 无关。
;;
;; 说明（坐标与符号，见 am_native_Imu.h）：
;;   gravity_x = -9.8·sin(roll)，gravity_y = +9.8·cos(roll)
;;   是**屏幕像素坐标系**（x 向右、y 向下为正）下的重力分量，可直接累加到
;;   Gfx 坐标里的速度：直立时小球向下落，右缘下沉时小球向右侧滚。
;;
;; 解释器约束（编写本 App 时逐条遵守，详见 manual.md 与 doc/AGENTS.md）：
;;   · 算术运算符固定二参数，多元必须嵌套（多传的参数会污染操作数栈）；
;;   · 没有一元取负 —— 负数常量直接写成 -0.72 这样的字面量；
;;   · 没有 let/case/do/for/list/append/map；define 无过程简写；
;;   · cond 每个子句只接受单个表达式，多分支一律平铺 if；
;;   · / 与 mod 恒返回浮点 —— 列表下标与绘图坐标一律 Math.round/floor 收口；
;;   · Math.PI 是函数，须写 (Math.PI)；
;;   · 顶层 '() 字面量是模块级静态槽，本 App 不使用列表，规避该坑；
;;   · 定时器回调即一帧：解释器由宿主 GUI 按时间片驱动，节奏由 set_interval 决定。
;;
;; 交互提示：随手点按即可操作小球（触屏不派生任何按键事件，右上角早先那个 esc 格
;; 已不存在）。
;; 退出：硬 A/ESC → 宿主全局「是否退出？」确认框（见 app/lib/exit.scm）。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Imu)
(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 全局退出确认

;; ---- 设计基准 / 版面与画布比例 ---------------------------------------------

(define DW 320.0)
(define DH 240.0)
(define SW 320)                         ; 画布宽（layout_init 现测）
(define SH 240)                         ; 画布高
(define SX 1.0)                         ; SW / 320
(define SY 1.0)                         ; SH / 240
(define SC 1.0)                         ; min(SX, SY)：图元/物理视觉比例
(define KS 1.0)                         ; PM / 12（字号比例）
(define K 1.0)                          ; min(max(SC, KS), SY)：边距/厚度比例
(define PMW 12)                         ; 宿主语义中号字号（诊断用）
(define PM 12)                          ; 有效中号字号（极端字号下逐 px 收小）
(define LH 16)                          ; 中号行高（现问宿主）
(define IH 11)                          ; 中号墨高（「中」基线上高+下深）

;; 两条栏（初值 = 320×240 基准；layout_init 现算）
(define BAR_H 26)                       ; 顶栏/底栏高 = max(round(1.6×LH), ...)
(define TOP_H 26)
(define BOT_H 26)
(define BOT_Y 214)
(define PADX 4)                         ; 栏内文字左边距
(define COLX 200)                       ; 右侧读数起始 x（= 0.625 × 屏宽）
(define TOP_TY 7)                       ; 顶栏文字墨迹顶（按墨迹盒居中）
(define BOT_TY 221)                     ; 底栏文字墨迹顶（按墨迹盒居中）
(define EXL 270)                        ; 右上角「退出」按钮左缘
(define TOUCH_MAXW 192)
(define GRAV_MAXW 66)
(define YAW_MAXW 116)

;; ---- 物理参数（每帧步长，33ms/帧 ≈ 30fps） -------------------------------

(define R 6)                            ; 小球半径（px）
(define RIN 2)                          ; 小球内高光半径
(define GF 0.025)                       ; 重力缩放（320 基准）
(define GFE 0.025)                      ; 当前分辨率的有效重力缩放 = GF × SC
(define DAMP 0.97)                      ; 每帧速度阻尼
(define MBOUNCE -0.72)                  ; 碰壁反弹系数（取负 = 反向）
(define GRAB 0.60)                      ; 抓取时的速度跟随系数
(define PULL 0.55)                      ; 抓取时的位置跟随系数

;; ---- 图元几何（初值 = 320×240 基准；layout_init 现算） --------------------

(define CX 284)                         ; 罗盘圆心
(define CY 52)
(define CR 18)                          ; 罗盘半径
(define PX 308)                         ; 仰角指示条（竖直）
(define PBASE 52)
(define PSPAN 18)                       ; ±90° 对应的像素跨度
(define DOT_R 3)                        ; yaw/pitch 指示点半径
(define DOT_OFF 16)                     ; 罗盘黄点距圆心
(define CDOT 2)                         ; 罗盘中心点尺寸
(define PB_W 3)                         ; 仰角条宽
(define PB_TH 1)                        ; 仰角条纵向厚度（+1 基准）
(define MKR_L 9)                        ; 触点十字半长
(define MKR_R 13)                       ; 触点圆环半径

;; ---- 状态 -----------------------------------------------------------------

(define bx 160.0)
(define by 70.0)
(define vx 0.0)
(define vy 0.0)
(define gx 0.0)
(define gy 9.8)
(define pressed 0)
(define tx 0)
(define ty 0)
(define BALL_INIT 0)
;; 模块级临时量（解释器对"块内 define / 嵌套词法区域"存在布局敏感的槽位问题，
;; 见 doc/AGENTS.md：热路径局部量一律在模块/函数级 define，块内只用 set!）
(define tmp_a 0.0)
(define tmp_b 0.0)
(define roll 0.0)
(define pitch 0.0)
(define yaw 0.0)
(define _timer 0)

;; ---- 版面小工具 -----------------------------------------------------------

(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))
(define clampv (lambda (v lo hi) (if (< v lo) lo (if (> v hi) hi v))))

;; 设计 px → 屏幕 px（厚度/边距用；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 (rnd (* n K)) 1))))

;; 文本像素宽度：交给宿主按当前有效字号实测
(define tw (lambda (s) (Gfx.text_width_px PM s)))

;; 字模度量：行高 / 墨高（「中」U+4E2D 的基线上高 + 下深）
(define line_h_of
  (lambda (px fb)
    {
      (define fi (Gfx.font_info_px px))
      (if (list? fi) (max2 (rnd (get_item fi 2)) 1) fb)
    }))
(define ink_h_of
  (lambda (px fb)
    {
      (define gm (Gfx.glyph_metrics (+ 512 px) 20013))
      (if (list? gm) (max2 (rnd (+ (get_item gm 1) (get_item gm 2))) 1) fb)
    }))
(define metrics
  (lambda ()
    {
      (set! LH (line_h_of PM 15))
      (set! IH (ink_h_of PM 11))
    }))

;; 在 [y, y+h) 内按墨迹盒垂直居中 → draw_text_px 的墨迹顶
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

;; ---- 版面现算（启动一次；从后台/设置页返回时经 relayout 再算一次） ---------

(define layout_init
  (lambda () {
    (define done 0)
    (define ok 0)
    (define availL 0)
    (define availG 0)
    (define availY 0)
    (define wRoll 0)

    ;; ---- ① 画布尺寸 / 比例 / 宿主语义字号 ----
    (set! SW (max2 1 (rnd (Gfx.width))))
    (set! SH (max2 1 (rnd (Gfx.height))))
    (set! SX (/ (+ 0.0 SW) DW))
    (set! SY (/ (+ 0.0 SH) DH))
    (set! SC (max2 0.01 (min2 SX SY)))
    (set! PMW (clampv (rnd (Gfx.font_role_px 1)) 8 48))
    (set! PM PMW)
    ;; 先让 exit.scm 用当前宿主字号算好按钮几何（EX.btn_h 是栏高下限）
    (EX.set_bar_h 0)

    ;; ---- ② 逐 px 收小有效字号（仅极端字号触发；正常五档一次都不收缩） ----
    (set! done 0)
    (while (== done 0)
      {
        (set! KS (/ (+ 0.0 PM) 12.0))
        (set! K (min2 (max2 SC KS) SY))
        (if (< K 0.05) (set! K 0.05) #f)
        (metrics)

        ;; 顶栏 / 底栏同高：round(1.6 × 中号行高)，下限容下墨高与退出按钮
        (set! BAR_H (max2 (rnd (* 1.6 LH))
                          (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h))))
        (if (< BAR_H 1) (set! BAR_H 1) #f)
        (set! TOP_H BAR_H)
        (set! BOT_H BAR_H)
        (set! BOT_Y (- SH BOT_H))

        (set! PADX (u 4))
        (set! COLX (rnd (* SW 0.625)))
        (set! EXL (rnd (EX.bx)))
        (set! availL (- (- COLX PADX) (u 4)))
        (set! availG (- (- EXL (u 4)) COLX))
        (set! availY (- (- SW PADX) COLX))
        (set! wRoll (tw "roll ----  (无姿态数据)"))

        ;; 栏内文字按墨迹盒垂直居中
        (set! TOP_TY (vcen 0 TOP_H))
        (set! BOT_TY (vcen BOT_Y BOT_H))

        ;; ---- ③ 罗盘 / 仰角条 / 球 / 准星（按 SC 与屏宽比例现算） ----
        (set! CX (rnd (* SW (/ 284.0 320.0))))
        (set! PX (rnd (* SW (/ 308.0 320.0))))
        (set! CR (max2 4 (rnd (* 18.0 SC))))
        (set! PSPAN CR)
        (set! DOT_R (max2 1 (rnd (* 3.0 SC))))
        (set! DOT_OFF (max2 1 (rnd (* 16.0 SC))))
        (set! CDOT (max2 1 (rnd (* 2.0 SC))))
        (set! PB_W (max2 1 (rnd (* 3.0 SC))))
        (set! PB_TH (max2 1 (rnd (* 1.0 SC))))
        (set! R (max2 2 (rnd (* 6.0 SC))))
        (set! RIN (max2 1 (rnd (* 2.0 SC))))
        (set! MKR_L (max2 1 (rnd (* 9.0 SC))))
        (set! MKR_R (max2 2 (rnd (* 13.0 SC))))
        (set! GFE (* GF SC))

        (set! CY (rnd (* SH (/ 52.0 240.0))))
        ;; 顶栏变高（大字号）时把罗盘/仰角条推到栏下，避免被顶栏盖住
        (if (< CY (+ (+ TOP_H CR) (u 4)))
            (set! CY (+ (+ TOP_H CR) (u 4)))
            #f)
        (if (> CY (- (- BOT_Y CR) (u 4)))
            (set! CY (- (- BOT_Y CR) (u 4)))
            #f)
        (set! PBASE CY)

        ;; ---- ④ 放得下吗？放不下就继续收小有效字号（下限 8） ----
        (set! ok 1)
        (if (> (tw "touch 100,150") availL) (set! ok 0) #f)
        (if (> (tw "g 0.0,9.8") availG) (set! ok 0) #f)
        (if (> wRoll availL) (set! ok 0) #f)
        (if (> (tw "yaw 120.0") availY) (set! ok 0) #f)
        (if (> (* 2 BAR_H) (* SH 0.65)) (set! ok 0) #f)
        (if (== ok 1)
            (set! done 1)
            (if (> PM 8)
                (set! PM (- PM 1))
                (set! done 1)))
      })

    ;; 让「退出」按钮在顶栏内垂直居中（与顶栏文字同一条中线）
    (EX.set_bar_h BAR_H)

    ;; 首次初始化小球位置：320 基准 (160,70) → 按屏宽/屏高比例
    (if (== BALL_INIT 0)
        {
          (set! bx (* SW 0.5))
          (set! by (* SH (/ 70.0 240.0)))
          (if (< by (+ (+ TOP_H R) (u 4)))
              (set! by (+ (+ TOP_H R) (u 4)))
              #f)
          (set! BALL_INIT 1)
        }
        #f)

    (layout_log)
    #t
  }))

;; 从后台/设置页返回（可能改过字号）→ 重算版面并重绘
(define relayout
  (lambda () {
    (layout_init)
    (render)
    #t
  }))

;; 版面诊断行（e2e 探针据此断言）
(define layout_log
  (lambda () {
    (display "[touchgravity] layout screen=")
    (display SW) (display "x") (display SH)
    (display " sx=") (display (Math.to_fixed SX 3))
    (display " sy=") (display (Math.to_fixed SY 3))
    (display " sc=") (display (Math.to_fixed SC 3))
    (display " ks=") (display (Math.to_fixed KS 3))
    (display " k=") (display (Math.to_fixed K 3))
    (display " pmw=") (display PMW)
    (display " pm=") (display PM)
    (display " lh=") (display LH)
    (display " ih=") (display IH)
    (display " bar=") (display BAR_H)
    (display " top=") (display TOP_H)
    (display " bot=") (display BOT_H)
    (display " boty=") (display BOT_Y)
    (display " ex=") (display EXL) (display ",") (display (rnd EX.btn_y))
                     (display ",") (display (rnd EX.btn_w))
                     (display ",") (display (rnd EX.btn_h))
    (display " col=") (display COLX)
    (display " padx=") (display PADX)
    (display " touch=") (display PADX) (display ",") (display TOP_TY)
    (display " grav=") (display COLX) (display ",") (display TOP_TY)
    (display " roll=") (display PADX) (display ",") (display BOT_TY)
    (display " yaw=") (display COLX) (display ",") (display BOT_TY)
    (display " compass=") (display CX) (display ",") (display CY)
                          (display ",") (display CR)
    (display " pitch=") (display PX) (display ",") (display PBASE)
                        (display ",") (display PSPAN)
    (display " ball=") (display R)
    (display " gfe=") (display (Math.to_fixed GFE 4))
    (newline)
    #t }))

;; ---- 小数 → 字符串（HUD 用，保留 1 位小数） ------------------------------
;; 不用 Math.to_fixed + atom_to_string：VM 的浮点载荷位宽有限（见 am_native_Time.h），
;; 9.8 实际存为 9.79999…，%g 会原样打印出来；这里按"×10 取整 → 拼整数/小数两段"生成。

(define s_i 0)
(define s_w 0)
(define s_f 0)

(define f1
  (lambda (x) {
    (set! s_i (Math.round (* x 10.0)))
    (set! s_w (if (< s_i 0) (Math.ceil (/ s_i 10.0)) (Math.floor (/ s_i 10.0))))
    (set! s_f (Math.abs (mod s_i 10.0)))
    (String.concat (String.atom_to_string s_w)
                   (String.concat "." (String.atom_to_string s_f)))
  }))

(define i2s (lambda (x) (String.atom_to_string x)))

(define draw_text_clip
  (lambda (s x maxw y r g b)
    (Gfx.draw_text_px PM (clip_px s maxw) x y r g b)))

;; ---- 顶栏 / 底栏读数 -----------------------------------------------------

(define draw_hud
  (lambda (roll pitch yaw) {
    ;; 顶栏第一行：左 touch 坐标、右重力分量（右端避让「退出」按钮）
    (if (== pressed 1)
        (draw_text_clip
          (String.concat "touch " (String.concat (i2s tx) (String.concat "," (i2s ty))))
          PADX TOUCH_MAXW TOP_TY 120 255 140)
        (draw_text_clip "touch ---" PADX TOUCH_MAXW TOP_TY 90 110 120))
    (draw_text_clip
      (String.concat "g " (String.concat (f1 gx) (String.concat "," (f1 gy))))
      COLX GRAV_MAXW TOP_TY 150 150 170)
    ;; 底栏第二行：左 roll/pitch、右 yaw（均在底栏内按墨迹盒垂直居中）
    (if (number? roll)
        (draw_text_clip
          (String.concat "roll " (String.concat (f1 roll)
                          (String.concat "  pitch " (f1 pitch))))
          PADX TOUCH_MAXW BOT_TY 130 180 235)
        (draw_text_clip "roll ----  (无姿态数据)" PADX TOUCH_MAXW BOT_TY 120 120 130))
    (if (number? yaw)
        (draw_text_clip
          (String.concat "yaw " (f1 yaw)) COLX YAW_MAXW BOT_TY 200 200 140)
        (draw_text_clip "yaw ----" COLX YAW_MAXW BOT_TY 120 120 130))
  }))

;; ---- 罗盘（yaw）：黄点指向磁航向 -----------------------------------------

(define draw_compass
  (lambda (yaw) {
    (Gfx.draw_circle CX CY CR 55 70 95)
    (set! tmp_a (Math.floor (/ CDOT 2.0)))
    (Gfx.fill_rect (- CX tmp_a) (- CY tmp_a) CDOT CDOT 55 70 95)
    (if (number? yaw) {
      (set! tmp_a (* (/ yaw 180.0) (Math.PI)))
      (Gfx.fill_circle (+ CX (Math.round (* DOT_OFF (Math.sin tmp_a))))
                       (- CY (Math.round (* DOT_OFF (Math.cos tmp_a))))
                       DOT_R 255 240 0)
    })
  }))

;; ---- 仰角条（pitch）：洋红点表示屏幕法向仰角 -----------------------------

(define draw_pitch_bar
  (lambda (pitch) {
    (Gfx.fill_rect (Math.round (- PX (/ PB_W 2.0)))
                   (- PBASE PSPAN)
                   PB_W (+ PB_TH (* 2 PSPAN))
                   45 50 70)
    (if (number? pitch) {
      (set! tmp_b (- PBASE (Math.round (* (/ pitch 90.0) PSPAN))))
      (if (< tmp_b (- PBASE PSPAN)) (set! tmp_b (- PBASE PSPAN)))
      (if (> tmp_b (+ PBASE PSPAN)) (set! tmp_b (+ PBASE PSPAN)))
      (Gfx.fill_circle PX (Math.round tmp_b) DOT_R 235 60 235)
    })
  }))

;; ---- 小球与准星 ----------------------------------------------------------

(define draw_ball
  (lambda () {
    (Gfx.fill_circle (Math.round bx) (Math.round by) R 255 0 0)
    (Gfx.fill_circle (Math.round bx) (Math.round by) RIN 255 190 190)
  }))

(define draw_marker
  (lambda () {
    (if (== pressed 1) {
      (Gfx.draw_line (- tx MKR_L) ty (+ tx MKR_L) ty 0 255 0)
      (Gfx.draw_line tx (- ty MKR_L) tx (+ ty MKR_L) 0 255 0)
      (Gfx.draw_circle tx ty MKR_R 0 160 0)
    })
  }))

;; ---- 一帧绘制（清屏 → 背景 → 装饰 → 球与准星 → 读数 → 退出按钮） ----------

(define render
  (lambda () {
    (Gfx.clear)
    (Gfx.fill_rect 0 0 SW SH 10 12 22)
    ;; 顶栏 / 底栏底色先画，保证屏幕下方的球仍可见（物理边界沿用整屏基准）
    (Gfx.fill_rect 0 0 SW TOP_H 8 10 18)
    (Gfx.fill_rect 0 BOT_Y SW BOT_H 8 10 18)
    (if (> (- BOT_Y TOP_H) 2)
        (Gfx.draw_rect 0 TOP_H (max2 1 (- SW 1))
                       (max2 1 (- (- BOT_Y TOP_H) 1)) 26 30 46)
        #f)

    (draw_compass yaw)
    (draw_pitch_bar pitch)
    (draw_ball)
    (draw_marker)
    (draw_hud roll pitch yaw)
    (EX.draw_button)
    (Gfx.refresh)
  }))

;; ---- 一帧：采样输入 → 物理 → 绘制 ----------------------------------------

(define tick
  (lambda () {
    (EX.check)
    ;; 输入采样（每帧一次；Touch 为电平语义，边沿由本 App 自行判定）
    (set! pressed (if (Touch.is_pressed) 1 0))
    (set! tx (Touch.x))
    (set! ty (Touch.y))
    (set! gx (Imu.gravity_x))
    (set! gy (Imu.gravity_y))

    ;; 物理：拖动期随手（位移即甩出速度），松手后受重力 + 阻尼 + 碰壁
    (if (== pressed 1)
        {
          (set! vx (* GRAB (+ (* 0.4 vx) (- tx bx))))
          (set! vy (* GRAB (+ (* 0.4 vy) (- ty by))))
          (set! bx (+ bx (* PULL (- tx bx))))
          (set! by (+ by (* PULL (- ty by))))
        }
        {
          (set! vx (* DAMP (+ vx (* gx GFE))))
          (set! vy (* DAMP (+ vy (* gy GFE))))
          (set! bx (+ bx vx))
          (set! by (+ by vy))
          (if (< bx R) { (set! bx R) (set! vx (* MBOUNCE vx)) })
          (if (> bx (- SW R)) { (set! bx (- SW R)) (set! vx (* MBOUNCE vx)) })
          (if (< by R) { (set! by R) (set! vy (* MBOUNCE vy)) })
          (if (> by (- SH R)) { (set! by (- SH R)) (set! vy (* MBOUNCE vy)) })
        })

    (set! roll (Imu.roll))
    (set! pitch (Imu.pitch))
    (set! yaw (Imu.yaw))

    (render)
    #t
  }))

;; ---- 启动：安装退出/重排钩子 → 现算版面 → 首帧 → 33ms 周期（≈30fps） ----

(EX.install_with render)
(EX.on_resume relayout)
(layout_init)
(tick)
(set! _timer (System.set_interval 33 tick))

;; ---- 退出：硬 A/ESC → 宿主全局退出确认框（见 app/lib/exit.scm）----
;;  确认 → 宿主本帧末销毁本 App；留下 → 继续运行
