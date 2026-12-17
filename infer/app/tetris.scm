;@id=tetris
;@title=俄罗斯方块
;@version=2026-12-17
;; ============================================================================
;; 俄罗斯方块（Tetris）—— Nano「灵机应用程序」Scheme App
;;
;; **任意分辨率 / 任意字号**（2026-12-17 改造）：原实现按 320×240 固定分辨率 +
;;   固定 12px 字模写死场地/侧栏/虚拟按键/AI 按钮全部几何。现在以 320×240 的
;;   版面比例为设计基准，由「现测画布尺寸 + 宿主语义中号字号」在 layout_init
;;   现算全部屏幕几何：
;;     · 顶栏（速降键高）与底栏（左移/旋转/右移）高度按基准比例与中号行高取大，
;;       保证任意字号下标签放得下；栏内文字按墨迹盒垂直居中；
;;     · 场地保持 10×20 方格，格子尺寸按可用宽高与两侧侧栏留白现算；
;;       左侧标题/得分/行数/关卡/下一个按设计基准的纵向比例定位并按侧栏宽裁剪；
;;     · 右侧 AI 开关、顶部「速降」、底部三等分键、右上角「退出」按钮均按
;;       相对比例定位/定尺寸，命中判定与绘制共用同一套变量；
;;     · 文字一律 (Gfx.draw_text_px) 显式字号、宽度用 (Gfx.text_width_px) 实测；
;;       极端字号下逐 px 收小有效 PM（下限 8）直到所有文字/控件都放得下。
;;   只涉及 Nano-WASM-GUI 目标（infer/build_wasm_gui.sh 产物），与 infer/web/ 无关。
;;   诊断行（每次 layout_init 一条）：
;;     [tetris] layout screen=WxH sx= sy= sc= ks= k= pmw= pm= lh= ih=
;;              top= bot= boty= panel=y0,y1,y2,y3,y4 cell= field=x,y,w,h pv=x,y,c
;;              vk=w vb=w ai=x,y,w,h ex=x,y,w,h margin= avail=
;;
;; 参照实现：infer/ui_tetris.c（C 版，STATE_TETRIS）。本 App 由两部分组成：
;;   · app/lib/tetris_core.scm —— 纯游戏逻辑（场地/方块/碰撞/旋转/消行/计分/重力），
;;     逐条对照 C 版 trs_* 函数，可脱离界面单独回归（tools/e2e/native/tetris_logic.scm）；
;;   · 本文件 —— 布局、绘制与触屏交互（对照 C 版 trs_layout / trs_draw_* / 事件处理）。
;;
;; 规则与 C 版完全一致：10x20 场地、7 种方块、简单踢墙、消行 100/300/500/800 × 关卡、
;; 每 10 行升一关、下落间隔 max(800-70*(level-1),100) ms、无法入场即结束；左面板
;; （标题/得分/行数/关卡/下一个）与虚拟按键同款。
;;
;; 与 C 版的三处**平台差异**（源于"Scheme App 没有键盘通道，且运行在宿主 GUI 里"）：
;;   1) 输入只有触屏（本地库 Touch）：C 版的 ←/→/1/2/D 硬按键动作全部由虚拟按键提供。
;;   2) 「速降」留在顶部左侧：场地横向居中（320 宽时从 x=110 起），顶部四分之一
;;      落在场地左侧，不会遮住入场中的方块。
;;   3) 退出确认框不自绘：走宿主的全局组件（(App.exit) 内部即 (Ui.confirm) 的那套
;;      ui_confirm_modal_* 绘制/命中），确认后 (App.exit_now) 真正退出。
;;      历史上 Scheme App 改不了宿主 STATE，只能冻结游戏等宿主 A 返回；2026-10 的
;;      (native App) 接口改造解决了这一点（infer/am_native_App.h）。
;;
;; 虚拟按键交互（同 C 版）：左移/右移/速降 按下沿武装、松手沿结算，按住满 500ms 后
;; 每拍反复触发；旋转只在松手沿单次触发。退出统一走右上角「退出」按钮
;; （app/lib/exit.scm 的 EX.draw_button/EX.check：硬 A/ESC 与触屏按钮同一条通道），
;; 确认框一开，本进程即 BLOCKED（定时器暂停）= 游戏自动暂停。
;;
;; 自动游玩（AI，本 App 独有，C 版没有）：右侧「AI 手动 / AI 自动」按钮切换。
;;   打开后由 app/lib/tetris_ai.scm 接管：每块算一次最优落点（4 个旋转态 × 全部
;;   合法横位的全枚举 + 六特征线性评估），随后每拍做一个动作（旋转 → 逐格横移 →
;;   硬降），于是落子过程看得见；临近落点时当拍做完剩余动作，免得被重力抢先锁定。
;;   在别处按下手指 = 立刻交还手动（同弹幕陨石的约定），按下的那个虚拟键照常生效。
;;
;; 解释器约束（manual.md）：算术固定二参数、无一元取负、无 list/let/map、
;; cond 每子句单个表达式、/ 与 mod 恒浮点、Math.PI 是函数、while 体非独立词法区域
;; → 所有局部量都用模块级 define + set!。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native App)      ; (App.exit_now)：App 自己确认后直接关闭（不再“冻结等 A”）

(import T "app/lib/tetris_core.scm")
(import EX "app/lib/exit.scm")   ; 硬 A/ESC → 全局退出确认
(import AI "app/lib/tetris_ai.scm")  ; 自动游玩（AI 每块算一次落点，每拍做一个动作）

;; ---- 节奏参数 ------------------------------------------------------------
;; 定时器周期只是"希望多久跑一拍"；真正的物理步长用 System.timestamp 的实测
;; 间隔（同 C 版按帧时间戳累计，并钳到 TRS_DT_MAX = 50ms 防卡顿跳变）——
;; 宿主对过期的定时器按"当前时刻 + 周期"重新排期，实测周期会略大于设定值，
;; 若按固定步长累计，游戏速度就会随宿主的定时器节奏漂移。

(define TICK_MS 33)                     ; 定时器周期（ms）
(define DT_MAX 50)                      ; 单拍最大物理步长（ms，同 C 版）
(define HOLD_MS 500)                    ; 长按反复阈值（ms，同 C 版）

;; ---- 版面：设计基准 320×240 / 中号 12px（行高 15、墨高 11）----------------
;; 所有屏幕几何都由 layout_init 现算；默认 320×240 下各值与原实现逐项一致：
;;   TOP_H=24, BOT_H=30, CELL=10, FIELD=(110,0,100,200), PANEL_Y=4/33/63/92/126,
;;   VK_W=80, VB_W=106, AI=(214,28,96,20), 预览格 6px。

(define DW 320.0)
(define DH 240.0)
(define SW 320)                 ; 画布宽（layout_init 现测）
(define SH 240)                 ; 画布高
(define SX 1.0)                 ; SW / 320
(define SY 1.0)                 ; SH / 240
(define SC 1.0)                 ; min(SX, SY)：分辨率比例
(define KS 1.0)                 ; PM / 12：字号比例
(define K 1.0)                  ; min(max(SC, KS), SY)：厚度/边距比例
(define PMW 12)                 ; 宿主语义中号字号（诊断）
(define PM 12)                  ; 有效中号字号（极端字号下逐 px 收小）
(define LH 15)                  ; 中号行高（现问宿主）
(define IH 11)                  ; 中号墨高（「中」基线上高 + 下深）
(define LAYOUT_OK 1)
(define MET_TMP 0)

(define TOP_H 24)               ; 顶部「速降」键高 = max(设计比例, 行高, 退出按钮高)
(define BOT_H 30)               ; 底部按键栏高
(define BOT_Y 210)              ; 底部按键栏上沿
(define PANEL_SPAN 210)         ; 侧栏纵向跨度 = SH - BOT_H
(define SIDE 96)                ; 单侧侧栏设计留白（基准 96px）
(define CELL_H 10)
(define CELL_W 12)
(define CELL_W0 10)
(define CELL 10)
(define CELL_GAP 1)             ; 格子间缝隙
(define CELL_STRIP 2)           ; 格子底部暗条厚
(define FIELD_X 110)
(define FIELD_Y 0)
(define FIELD_W 100)
(define FIELD_H 200)
(define FIELD_B2 2)             ; 场地外框厚
(define FIELD_B1 1)             ; 场地内框厚
(define PV_CELL0 6)
(define PV_CELL 6)
(define PV_GAP 1)
(define PREV_X 12)              ; 预览起点 x
(define PREV_DY 20)             ; 「下一个」到预览的纵向偏移
(define PREV_Y 146)
(define GO_INSET 2)             ; 游戏结束面板内缩
(define LINE_DY 22)             ; 游戏结束两行文字间距

;; 侧栏各行 y（C 版 S_LINE_FR = {0.02,0.16,0.30,0.44,0.60}）
(define PANEL_Y0 4)
(define PANEL_Y1 33)
(define PANEL_Y2 63)
(define PANEL_Y3 92)
(define PANEL_Y4 126)
(define MARGIN_X 8)             ; 左侧栏文字左边距
(define LEFT_AVAIL 98)          ; 左侧栏文字最大可用宽

;; ---- 虚拟按键几何（命中判定与绘制共用）-----------------------------------

(define VK_W 80)                ; 顶部「速降」宽（设计 SW/4）
(define VB_W 106)               ; 底部三等分（设计 SW/3）

;; ---- AI（自动游玩）按钮 ----
;; 放在场地右侧空列里（场地下沿到右缘）：右上角统一「退出」按钮占住顶行，
;; 故 AI 按钮在顶栏下沿再让 u(4)。不能放左上角：宿主在屏幕最左上角那一小片
;; 区域的点按走别的分支，Touch 到不了 App。

(define AI_X 214)
(define AI_Y 28)
(define AI_W 96)
(define AI_H 20)
(define AI_RM 10)               ; AI 按钮距屏右缘
(define AI_PADX 6)              ; AI 标签左边距
(define AI_TY 32)               ; AI 标签墨迹顶
(define ai_on 0)        ; 0 = 手动（默认） 1 = AI 自动游玩
(define last_lines 0)   ; 行数变化时打印一行诊断（只在自动模式下，供 tools/e2e 断言）

(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))

;; 设计 px → 屏幕 px（边距/线宽；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 (rnd (* n K)) 1))))

;; 文本像素宽度：交给宿主按当前字号实测
(define tw (lambda (s) (Gfx.text_width_px PM s)))

;; 字模度量：行高 / 墨高（「中」U+4E2D 的基线上高 + 下深）
(define line_h_of
  (lambda (px fb) {
    (set! MET_TMP (Gfx.font_info_px px))
    (if (list? MET_TMP) (max2 (rnd (get_item MET_TMP 2)) 1) fb)
  }))
(define ink_h_of
  (lambda (px fb) {
    (set! MET_TMP (Gfx.glyph_metrics (+ 512 px) 20013))
    (if (list? MET_TMP) (max2 (rnd (+ (get_item MET_TMP 1) (get_item MET_TMP 2))) 1) fb)
  }))
(define metrics
  (lambda () {
    (set! LH (line_h_of PM 15))
    (set! IH (ink_h_of PM 11))
  }))

(define vcen
  (lambda (y h)
    (+ y (max2 0 (Math.floor (/ (- h IH) 2.0))))))

;; 按像素宽裁剪（放得下原样返回，不分配）
(define clip_px
  (lambda (s maxw) {
    (set! CL_SCR s)
    (set! CL_MAXW maxw)
    (if (<= (tw s) maxw)
        s
        {
          (set! CL_N (String.length s))
          (set! CL_I 0)
          (set! CL_ACC "")
          (set! CL_KEEP 1)
          (while (and (< CL_I CL_N) (== CL_KEEP 1)) {
            (if (<= (tw (String.concat CL_ACC (String.charAt s CL_I))) CL_MAXW)
                (set! CL_ACC (String.concat CL_ACC (String.charAt s CL_I)))
                (set! CL_KEEP 0))
            (set! CL_I (+ CL_I 1))
          })
          CL_ACC
        })
  }))
(define CL_SCR "") (define CL_MAXW 0) (define CL_N 0) (define CL_I 0)
(define CL_ACC "") (define CL_KEEP 1)

;; ---- 界面状态 ------------------------------------------------------------

(define hold_key 0)     ; 按住跟踪中的虚拟键号（0 无 / 1 左移 / 3 右移 / 4 速降）
(define hold_ms 0)      ; 按下时刻（ms）
(define now_ms 0)       ; 本拍时间戳
(define last_ms 0)      ; 上一拍时间戳
(define dt 0)           ; 本拍物理步长（ms）
(define repeating 0)
(define press_x 0)      ; 本触摸序列按下点（松手沿据此判定命中的键）
(define press_y 0)
(define tp 0)           ; 本拍有按下沿
(define tr 0)           ; 本拍有松开沿
(define _timer 0)

;; 模块级临时量（避免块内 define 与嵌套作用域的槽位问题）
(define dc_x 0) (define dc_y 0) (define dc_c 0) (define dc_w 0) (define dc_sh 0)
(define dp_i 0) (define dp_x 0) (define dp_y 0)
(define dk_i 0) (define dk_x 0) (define dk_y 0) (define dk_w 0) (define dk_h 0)
(define vh 0)

;; ============================================================================
;; 版面现算（启动时一次；从后台/设置页返回时经 EX.on_resume 再算一次）
;; 一切屏幕 px 几何都在这里定下来，draw_* / 输入命中只读这些模块级变量。
;; ============================================================================

(define compute_layout
  (lambda () {
    (set! KS (/ (* 1.0 PM) 12.0))
    (set! K (min2 (max2 SC KS) SY))
    (if (< K 0.05) (set! K 0.05) #f)
    (metrics)
    ;; 顶部「速降」键高：320×240 基准 24 (=1.6×行高)，随分辨率/字号放大，
    ;; 且至少容得下一行墨高与右上角「退出」按钮
    (set! TOP_H (max2 (rnd (* 24.0 K))
                  (max2 (rnd (* 1.6 LH))
                    (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h)))))
    ;; 底部按键栏高：320×240 基准 30 (=2×行高=SH/8)
    (set! BOT_H (max2 (rnd (* 30.0 K))
                  (max2 (rnd (* 2.0 LH)) (+ IH (* 2 (u 4))))))
    (if (< BOT_H 1) (set! BOT_H 1) #f)
    (set! BOT_Y (- SH BOT_H))
    (set! PANEL_SPAN (- SH BOT_H))
    ;; 场地：10×20 方格；两侧各留 96×K 设计侧栏（基准 96px），格子受宽高共同约束
    (set! SIDE (rnd (* 96.0 K)))
    (set! CELL_H (Math.floor (/ PANEL_SPAN 20.0)))
    (set! CELL_W (Math.floor (/ (- SW (* 2 SIDE)) 10.0)))
    (set! CELL_W0 (min2 CELL_H CELL_W))
    (set! CELL (max2 1 CELL_W0))
    (set! FIELD_W (* T.COLS CELL))
    (set! FIELD_H (* T.ROWS CELL))
    (set! FIELD_X (Math.floor (/ (- SW FIELD_W) 2.0)))
    (set! FIELD_Y 0)
    ;; 厚度/缝隙按 K 缩放（320×240 基准下逐项与原实现相同）
    (set! CELL_GAP (max2 1 (rnd K)))
    (set! CELL_STRIP (max2 1 (rnd (* 2.0 K))))
    (set! FIELD_B2 (max2 1 (rnd (* 2.0 K))))
    (set! FIELD_B1 (max2 1 (rnd K)))
    (set! GO_INSET (max2 1 (rnd (* 2.0 K))))
    (set! LINE_DY (max2 (u 22) (rnd (* 1.4 LH))))
    ;; 下一个方块预览
    (set! PV_CELL0 (Math.floor (/ (* CELL 2) 3.0)))
    (set! PV_CELL (max2 PV_CELL0 (max2 1 (rnd (* 5.0 K)))))
    (set! PV_GAP (max2 1 (rnd K)))
    ;; 侧栏各行 y（C 版 S_LINE_FR = {0.02,0.16,0.30,0.44,0.60}；整数比避免浮点取整误差）
    (set! PANEL_Y0 (Math.floor (/ (* PANEL_SPAN 2) 100.0)))
    (set! PANEL_Y1 (Math.floor (/ (* PANEL_SPAN 16) 100.0)))
    (set! PANEL_Y2 (Math.floor (/ (* PANEL_SPAN 30) 100.0)))
    (set! PANEL_Y3 (Math.floor (/ (* PANEL_SPAN 44) 100.0)))
    (set! PANEL_Y4 (Math.floor (/ (* PANEL_SPAN 60) 100.0)))
    (set! MARGIN_X (u 8))
    (set! PREV_X (u 12))
    (set! PREV_DY (max2 (u 20) (rnd (* 1.3 LH))))
    (set! PREV_Y (+ PANEL_Y4 PREV_DY))
    ;; 虚拟按键：顶部四分之一 / 底部三等分
    (set! VK_W (Math.floor (/ SW 4.0)))
    (set! VB_W (Math.floor (/ SW 3.0)))
    ;; AI 按钮：场地右侧空列，顶栏下沿再让 u(4)，右缘留 u(10)
    (set! AI_X (+ (+ FIELD_X FIELD_W) (u 4)))
    (set! AI_Y (+ TOP_H (u 4)))
    (set! AI_RM (u 10))
    (set! AI_W (- (- SW AI_RM) AI_X))
    (set! AI_H (max2 (u 20) (+ LH (* 2 (u 2)))))
    (set! AI_PADX (u 6))
    (set! AI_TY (vcen AI_Y AI_H))
    (set! LEFT_AVAIL (- (- FIELD_X MARGIN_X) (u 4)))

    ;; ---- 可行域检查：极端字号/小屏时 layout_init 逐 px 收小 PM ----
    (set! LAYOUT_OK 1)
    (if (> (+ TOP_H BOT_H) (* SH 0.55)) (set! LAYOUT_OK 0) #f)
    (if (< (- SH BOT_H) (* SH 0.40)) (set! LAYOUT_OK 0) #f)
    (if (< CELL 2) (set! LAYOUT_OK 0) #f)
    (if (< VK_W 1) (set! LAYOUT_OK 0) #f)
    (if (< VB_W 1) (set! LAYOUT_OK 0) #f)
    ;; 虚拟按键/AI 标签放得下（高由上面的公式保证）
    (if (> (tw "速降") (- VK_W (* 2 (u 4)))) (set! LAYOUT_OK 0) #f)
    (if (> (tw "左移") (- VB_W (* 2 (u 4)))) (set! LAYOUT_OK 0) #f)
    (if (< LEFT_AVAIL 1) (set! LAYOUT_OK 0) #f)
    ;; 左侧栏文字放得下
    (if (> (tw "俄罗斯方块") LEFT_AVAIL) (set! LAYOUT_OK 0) #f)
    (if (> (tw "得分 999999") LEFT_AVAIL) (set! LAYOUT_OK 0) #f)
    (if (> (tw "行数 99999") LEFT_AVAIL) (set! LAYOUT_OK 0) #f)
    (if (> (tw "关卡 99999") LEFT_AVAIL) (set! LAYOUT_OK 0) #f)
    (if (> (tw "下一个:") LEFT_AVAIL) (set! LAYOUT_OK 0) #f)
    ;; 侧栏行距至少容得下一行字，预览不冲出左侧栏
    (if (< (- PANEL_Y1 PANEL_Y0) (+ IH (u 1))) (set! LAYOUT_OK 0) #f)
    (if (> (+ PREV_X (* 4 PV_CELL)) (- FIELD_X (u 4))) (set! LAYOUT_OK 0) #f)
    ;; AI 按钮标签与垂直位置
    (if (< AI_W 1) (set! LAYOUT_OK 0) #f)
    (if (> (tw "AI 自动") (- (- AI_W AI_PADX) (u 4))) (set! LAYOUT_OK 0) #f)
    (if (> (+ AI_Y AI_H) BOT_Y) (set! LAYOUT_OK 0) #f)
    ;; 游戏结束浮层两行文字放得下
    (if (< (- (* CELL 6) (* 2 (u 2))) (+ LINE_DY IH)) (set! LAYOUT_OK 0) #f)
    #t
  }))

;; 版面诊断行（e2e 探针据此断言，不必自己重算公式）
(define layout_log
  (lambda () {
    (display "[tetris] layout screen=")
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
    (display " top=") (display TOP_H)
    (display " bot=") (display BOT_H)
    (display " boty=") (display BOT_Y)
    (display " panel=") (display PANEL_Y0) (display ",")
                       (display PANEL_Y1) (display ",")
                       (display PANEL_Y2) (display ",")
                       (display PANEL_Y3) (display ",")
                       (display PANEL_Y4)
    (display " cell=") (display CELL)
    (display " field=") (display FIELD_X) (display ",")
                        (display FIELD_Y) (display ",")
                        (display FIELD_W) (display ",")
                        (display FIELD_H)
    (display " pv=") (display PREV_X) (display ",")
                     (display PREV_Y) (display ",")
                     (display PV_CELL)
    (display " vk=") (display VK_W)
    (display " vb=") (display VB_W)
    (display " ai=") (display AI_X) (display ",")
                     (display AI_Y) (display ",")
                     (display AI_W) (display ",")
                     (display AI_H)
    (display " ex=") (display (rnd (EX.bx))) (display ",")
                     (display (rnd EX.btn_y)) (display ",")
                     (display (rnd EX.btn_w)) (display ",")
                     (display (rnd EX.btn_h))
    (display " margin=") (display MARGIN_X)
    (display " avail=") (display LEFT_AVAIL)
    (newline)
    #t }))

(define layout_init
  (lambda () {
    (set! SW (max2 (rnd (Gfx.width)) 1))
    (set! SH (max2 (rnd (Gfx.height)) 1))
    (set! SX (/ (* 1.0 SW) DW))
    (set! SY (/ (* 1.0 SH) DH))
    (set! SC (max2 (min2 SX SY) 0.05))
    (set! PMW (max2 (min2 (rnd (Gfx.font_role_px 1)) 48) 8))
    (set! PM PMW)
    ;; 先让 exit.scm 用当前宿主字号重算按钮几何（拿到 EX.btn_h）
    (EX.set_bar_h 0)
    (set! LAYOUT_OK 0)
    (while (== LAYOUT_OK 0) {
      (compute_layout)
      (if (== LAYOUT_OK 0)
          (if (> PM 8)
              (set! PM (- PM 1))
              (set! LAYOUT_OK 1))
          #f)
    })
    ;; 右上角「退出」按钮在顶栏内垂直居中
    (EX.set_bar_h TOP_H)
    (layout_log)
    #t }))

;; 从后台/设置页返回（可能改过字号）→ 重算版面并重绘
(define relayout
  (lambda ()
    (layout_init)
    (render)
  ))

;; ============================================================================
;; 虚拟按键：命中判定与动作
;;   顶部左侧四分之一：速降(4)
;;   底部三等分：左移(1) / 旋转(2) / 右移(3)
;; ============================================================================

;; ============================================================================
;; 虚拟按键：命中判定与动作
;;   顶部左侧四分之一：速降(4)
;;   底部三等分：左移(1) / 旋转(2) / 右移(3)
;; ============================================================================

(define vkey_hit
  (lambda (x y) {
    (if (< y TOP_H)
        (if (< x VK_W) 4 0)          ; 顶部左侧：速降
        (if (>= y BOT_Y)
            (if (< x VB_W)           ; 底部三等分：左移 / 旋转 / 右移
                1
                (if (< x (* VB_W 2)) 2 3))
            0))                      ; 其余区域无虚拟键（退出在右上角的统一按钮上）
  }))

;; 左移/右移/速降（短按单次与长按反复共用）
(define vkey_action
  (lambda (hit) {
    (if (== hit 1) (T.move -1))
    (if (== hit 3) (T.move 1))
    (if (== hit 4) {
      (T.step_down)
      (T.reset_fall)
    })
  }))

;; ============================================================================
;; 绘制
;; ============================================================================

;; 居中文字：按当前字号实测宽度与墨高，让墨迹盒中心落在 (cx,cy)
(define draw_text_c
  (lambda (s cx cy r g b)
    (Gfx.draw_text_px PM s
      (- cx (Math.floor (/ (tw s) 2.0)))
      (- cy (Math.floor (/ IH 2.0)))
      r g b)))

;; 点 (x,y) 是否落在矩形内（触屏命中，同弹幕陨石的 hit_rect）
(define hit_rect
  (lambda (x y rx ry rw rh)
    (if (>= x rx)
        (if (< x (+ rx rw))
            (if (>= y ry) (if (< y (+ ry rh)) 1 0) 0)
            0)
        0)))

(define draw_button
  (lambda (x y w h label r g b) {
    (Gfx.fill_rect x y w h r g b)
    (Gfx.draw_rect x y w h 12 12 16)
    (draw_text_c (clip_px label (- w (* 2 (u 2))))
      (+ x (Math.floor (/ w 2))) (+ y (Math.floor (/ h 2))) 240 240 240)
  }))

(define draw_vkeys
  (lambda () {
    (draw_button 0 0 VK_W TOP_H "速降" 46 46 50)

    (draw_button 0 BOT_Y VB_W BOT_H "左移" 46 46 50)
    (draw_button VB_W BOT_Y VB_W BOT_H "旋转" 46 46 50)
    (draw_button (* VB_W 2) BOT_Y (- SW (* VB_W 2)) BOT_H "右移" 46 46 50)
  }))

;; AI 开关按钮：手动 = 石板灰，自动 = 绿底（同弹幕陨石的「手动/自动」配色）
(define draw_ai_button
  (lambda () {
    (if (== ai_on 1)
        {
          (Gfx.fill_rect AI_X AI_Y AI_W AI_H 40 110 74)
          (Gfx.draw_rect AI_X AI_Y AI_W AI_H 96 190 140)
        }
        {
          (Gfx.fill_rect AI_X AI_Y AI_W AI_H 46 46 50)
          (Gfx.draw_rect AI_X AI_Y AI_W AI_H 12 12 16)
        })
    (Gfx.draw_text_px PM
      (clip_px (if (== ai_on 1) "AI 自动" "AI 手动") (- (- AI_W AI_PADX) (u 4)))
      (+ AI_X AI_PADX) AI_TY 235 244 250)
  }))

;; 一个场地格子：填色 + 底部 2px 暗条（同 C 版 trs_draw_cell）
(define draw_cell
  (lambda (fx fy ci) {
    (set! dc_x (+ FIELD_X (* fx CELL)))
    (set! dc_y (+ FIELD_Y (* fy CELL)))
    (set! dc_c (* (- ci 1) 3))
    (set! dc_w (- CELL CELL_GAP))
    (set! dc_sh (min2 CELL_STRIP dc_w))
    (Gfx.fill_rect dc_x dc_y dc_w dc_w
                   (get_item T.COLORS dc_c)
                   (get_item T.COLORS (+ dc_c 1))
                   (get_item T.COLORS (+ dc_c 2)))
    (Gfx.fill_rect dc_x (+ dc_y (- dc_w dc_sh)) dc_w dc_sh
                   (Math.floor (/ (get_item T.COLORS dc_c) 2))
                   (Math.floor (/ (get_item T.COLORS (+ dc_c 1)) 2))
                   (Math.floor (/ (get_item T.COLORS (+ dc_c 2)) 2)))
  }))

(define draw_field_box
  (lambda () {
    (Gfx.fill_rect (- FIELD_X FIELD_B2) FIELD_Y
                   (+ FIELD_W (* 2 FIELD_B2)) (+ FIELD_H FIELD_B2) 40 40 48)
    (Gfx.fill_rect (- FIELD_X FIELD_B1) FIELD_Y
                   (+ FIELD_W (* 2 FIELD_B1)) (+ FIELD_H FIELD_B1) 18 18 24)
  }))

(define draw_panel
  (lambda () {
    (Gfx.draw_text_px PM (clip_px "俄罗斯方块" LEFT_AVAIL) MARGIN_X PANEL_Y0 255 255 255)
    (Gfx.draw_text_px PM
      (clip_px (String.concat "得分 " (String.atom_to_string T.score)) LEFT_AVAIL)
      MARGIN_X PANEL_Y1 220 220 220)
    (Gfx.draw_text_px PM
      (clip_px (String.concat "行数 " (String.atom_to_string T.lines)) LEFT_AVAIL)
      MARGIN_X PANEL_Y2 220 220 220)
    (Gfx.draw_text_px PM
      (clip_px (String.concat "关卡 " (String.atom_to_string T.level)) LEFT_AVAIL)
      MARGIN_X PANEL_Y3 220 220 220)
    (Gfx.draw_text_px PM (clip_px "下一个:" LEFT_AVAIL) MARGIN_X PANEL_Y4 180 180 180)
    (T.fill_cells T.next_piece 0)
    (set! dk_i 0)
    (while (< dk_i 4) {
      (set! dk_x (+ PREV_X (* (get_item T.cells_x dk_i) PV_CELL)))
      (set! dk_y (+ PREV_Y (* (get_item T.cells_y dk_i) PV_CELL)))
      (set! dk_w (- PV_CELL PV_GAP))
      (set! dk_h (- PV_CELL PV_GAP))
      (Gfx.fill_rect dk_x dk_y dk_w dk_h
                     (get_item T.COLORS (* T.next_piece 3))
                     (get_item T.COLORS (+ (* T.next_piece 3) 1))
                     (get_item T.COLORS (+ (* T.next_piece 3) 2)))
      (set! dk_i (+ dk_i 1))
    })
  }))

(define draw_board
  (lambda () {
    ;; 已锁定方块
    (set! dp_y 0)
    (while (< dp_y T.ROWS) {
      (set! dp_x 0)
      (while (< dp_x T.COLS) {
        (set! dp_i (T.field_at dp_x dp_y))
        (if (not (== dp_i 0)) (draw_cell dp_x dp_y dp_i))
        (set! dp_x (+ dp_x 1))
      })
      (set! dp_y (+ dp_y 1))
    })
    ;; 当前方块（y<0 的格子在场地之上，不画）
    (if (== T.game_over 0) {
      (T.fill_cells T.piece T.rot)
      (set! dp_i 0)
      (while (< dp_i 4) {
        (set! dp_x (+ T.px (get_item T.cells_x dp_i)))
        (set! dp_y (+ T.py (get_item T.cells_y dp_i)))
        (if (>= dp_y 0) (draw_cell dp_x dp_y (+ T.piece 1)))
        (set! dp_i (+ dp_i 1))
      })
    })
  }))

(define draw_game_over
  (lambda () {
    (set! dk_h (* CELL 6))
    (set! dk_y (+ FIELD_Y (Math.floor (/ (* (- FIELD_H dk_h) 2) 5))))
    (Gfx.fill_rect (+ FIELD_X GO_INSET) dk_y (- FIELD_W (* 2 GO_INSET)) dk_h 0 0 0)
    (draw_text_c (clip_px "游戏结束" (- FIELD_W (* 2 GO_INSET)))
      (+ FIELD_X (Math.floor (/ FIELD_W 2))) (+ dk_y (Math.floor (/ dk_h 2))) 255 80 80)
    (draw_text_c (clip_px (String.concat "得分 " (String.atom_to_string T.score))
                          (- FIELD_W (* 2 GO_INSET)))
                 (+ FIELD_X (Math.floor (/ FIELD_W 2)))
                 (+ (+ dk_y (Math.floor (/ dk_h 2))) LINE_DY) 255 255 255)
  }))

;; 行数变化时打印一次进度（只在自动模式下）：宿主无头回归台靠这行断言"AI 真的在玩"
(define report_progress
  (lambda () {
    (if (not (== T.lines last_lines)) {
      (set! last_lines T.lines)
      (if (== ai_on 1) {
        (display "[tetris] lines=") (display T.lines)
        (display " score=") (display T.score)
        (display " level=") (display T.level)
        (newline)
      })
    })
  }))

(define render
  (lambda () {
    (Gfx.clear)
    (draw_field_box)
    (draw_board)
    (draw_panel)
    (draw_vkeys)
    (draw_ai_button)
    (if (== T.game_over 1) (draw_game_over))
      (EX.draw_button)
      (Gfx.refresh)
  }))

;; ============================================================================
;; 输入
;; ============================================================================

(define game_input
  (lambda () {
    ;; 按下沿：AI 按钮 → 切换自动/手动；其它位置按下 → 交还手动（同弹幕陨石的约定），
    ;; 且该次按下照常交给虚拟按键（于是「一按即接管，且这一下就生效」）。
    (if (== tp 1)
        (if (== tr 0) {
          (if (== (hit_rect (Touch.x) (Touch.y) AI_X AI_Y AI_W AI_H) 1)
              { (set! ai_on (if (== ai_on 1) 0 1))
                (AI.reset)      ; 换模式必清计划：避免沿用上一块的落点
                (display "[tetris] ai=") (display ai_on) (newline) }
              {
                (if (== ai_on 1)
                    { (set! ai_on 0)
                      (AI.reset)
                      (display "[tetris] ai=0") (newline) }
                    #f)
                (set! vh (vkey_hit (Touch.x) (Touch.y)))
                (if (or (== vh 1) (or (== vh 3) (== vh 4))) {
                  (set! hold_key vh)
                  (set! hold_ms now_ms)
                  (set! repeating 0)
                })
              })
        }))

    (if (> hold_key 0)
        ;; 按住跟踪中（独占本触摸序列）
        (if (== tr 1)
            { ; 松手：未进入反复则单次触发
              (if (== repeating 0) (vkey_action hold_key))
              (set! hold_key 0)
              (set! repeating 0)
            }
            { ; 按住：满 HOLD_MS 进入反复，此后每拍一次
              (if (and (== repeating 0) (>= (- now_ms hold_ms) HOLD_MS)) (set! repeating 1))
              (if (== repeating 1) (vkey_action hold_key))
            })
        ;; 无按住跟踪：松手沿单次触发 旋转 / 速降
        (if (== tr 1) {
          (set! vh (vkey_hit press_x press_y))
          (if (== vh 2) (T.rotate_piece))
          (if (== vh 4) {
            (T.step_down)
            (T.reset_fall)
          })

        }))
  }))

;; ============================================================================
;; 主循环：一拍 = 采样输入 → 逻辑推进 → 整帧重绘
;; ============================================================================

(define tick
  (lambda () {
    (EX.check)
    ;; 实测步长（钳到 [0, DT_MAX]）
    (set! now_ms (System.timestamp))
    (set! dt (- now_ms last_ms))
    (set! last_ms now_ms)
    (if (< dt 0) (set! dt 0))
    (if (> dt DT_MAX) (set! dt DT_MAX))

    (set! tp (if (Touch.take_press) 1 0))
    (set! tr (if (Touch.take_release) 1 0))
    (if (== tp 1) {
      (set! press_x (Touch.x))
      (set! press_y (Touch.y))
    })

    (game_input)

    ;; AI 自动游玩：每拍一个动作（旋转 → 横移 → 硬降），计划每块只算一次
    (if (== ai_on 1) (AI.tick))

    ;; 重力（游戏结束由 advance 内部判定）
    (T.advance dt)

    (report_progress)
    (render)
  }))

;; ============================================================================
;; 启动
;; ============================================================================

;; ---- 退出：硬 A/ESC → 宿主全局退出确认框（见 app/lib/exit.scm）----
;;  确认 → 宿主本帧末销毁本 App；留下 → 继续运行（并调 render 擦掉对话框残影）
;;  先 install：scale_geom 用当前字号算好 EX.btn_h，layout_init 才能把顶栏高
;;  抬到至少装得下它，并让按钮在栏内垂直居中。
(EX.install_with render)
(EX.on_resume relayout)

(layout_init)
(T.reset)
(set! last_ms (System.timestamp))
(tick)
(set! _timer (System.set_interval TICK_MS tick))
