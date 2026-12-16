;@id=flappy
;@title=像素鸟
;@version=2026-12-17
;; ============================================================================
;; Flappy Bird（像素鸟）+ 强化学习 AI —— Nano「灵机应用程序」Scheme App
;;
;; **任意分辨率 / 任意字号**（2026-12-17 改造）：原版按 320x240 固定分辨率 + 固定
;;   12px 字模写死全部几何（HUD 200x30 / 地面条 y=208 高 32 / 按钮 64x24 @y=212 /
;;   小鸟 r9 / 管道宽 46 · 缝隙 120 · 间距 170）。现在以 320x240 的版面比例为基准，
;;   由「现测画布尺寸 + 宿主语义字号」现算屏幕几何；顶栏（HUD）与底栏（地面+按钮）高
;;   都 = round(1.6 × 中号行高)（至少装得下右上角「退出」按钮），栏内文字与按钮按
;;   墨迹盒/矩形在栏内垂直居中。游戏内核仍以 320x208 的逻辑场地运行（物理、Q 表、
;;   模型格式完全不变），绘制时经 SX/SY 映射到「顶栏下沿 ~ 底栏上沿」的飞行区。
;;
;; 三个模块（分工同 tetris / 2048 的惯例）：
;;   · app/lib/flappy_core.scm —— 纯游戏逻辑（鸟的竖直物理、三根管道滚动/回收、
;;     碰撞、计分、随机缝隙、给强化学习用的离散观测索引）。不依赖 Gfx/Touch。
;;   · app/lib/flappy_q.scm    —— 表格型 Q 学习智能体（ε-贪心、Q 更新、位势奖励塑形、
;;     模型文本的序列化/反序列化、单步 train_step/play_step）。
;;   · 本文件 —— 布局、绘制、触屏/键盘、节拍、训练调度、模型文件读写、退出。
;;
;; 三种模式（底部按钮切换）：
;;   手动 —— 点屏幕任意位置（或空格/↑/W）扇翅，撞管道/地面/天花板即结束；
;;   AI   —— 用学到的 Q 表贪心飞行（正常速度，能一直飞）；
;;   训练 —— **加速训练**：每拍连续推进若干个决策（每决策 = 3 个物理步），ε-贪心
;;           一边探索一边更新 Q 表，死了立刻开新局；画面同步显示"训练中的那一局"。
;;           训练到几百局就能看到鸟开始稳定穿缝隙；约 1000 局（浏览器里 20 秒）AI 能过
;;           十几根；练到 3000~5000 局（1~2 分钟）基本能一直飞下去。
;;
;; 「模型保存下来」：
;;   · 模型就是 Q 表（112 状态 × 2 动作 = 224 个定点整数，纯文本约 1.6KB），
;;     写到业务资源根的 data/flappy_q.txt；WASM 目标下 (Fs.write) 还会同步进
;;     浏览器 IndexedDB，刷新页面后自动读回（见 am_native_Fs.h 的持久化说明）。
;;   · 训练中每次刷新"历史最高分"都会存一份**最佳快照**（Q 表整体，224 个数），
;;     存盘与 AI 游玩都用这份快照——这样即使训练后期 Q 表在局部最优附近抖动，
;;     落盘的也始终是表现最好的那一版（等价于"保留最优 checkpoint"）。
;;   · 启动时自动 (Fs.read) 载入；载不上就从零开始（界面提示"未训练"）。
;;
;; 解释器约束（manual.md，逐条遵守）：算术/比较恒二参数；没有一元取负 → (- 0 x)；
;; 没有 let/list/map/append；块内不 define（define 只写在模块顶层或 lambda 体顶层）；
;; cond 每子句单个表达式；/ 与 mod 恒浮点；while 循环体不是独立词法区域。
;; ============================================================================

(native Gfx)
(native Math)
(native String)
(native System)
(native Touch)
(native Key)
(native App)
(native Fs)
(native Ui)

(import FL "app/lib/flappy_core.scm")
(import Q  "app/lib/flappy_q.scm")
(import EX "app/lib/exit.scm")     ; 硬 A/ESC 与右上角「退出」按钮 → 全局退出确认框

;; ---- 节奏参数 -------------------------------------------------------------

(define TICK_MS 16)         ; 定时器周期（≈60 拍/s：与浏览器 rAF 同拍，训练吞吐最大）
(define PHYS_MS 17)         ; 一个物理步对应的毫秒数（60Hz；整数化避免累加误差）
(define PLAY_MAX_STEPS 6)   ; 一拍最多补几步物理（防止卡顿后跳变）
(define TRAIN_PER_TICK 150) ; 训练态每拍推进的**决策**数（≈ 一个时间片的量级，见下）
(define DEAD_HOLD_MS 900)   ; 撞死后停留多久再开新局（ms）
(define SAVE_EVERY_EP 20)   ; 训练中每多少局尝试存一次盘（有进步才真写）

;; TRAIN_PER_TICK 的依据：宿主给每个进程的默认时间片是 312500 条 VM 指令/帧，
;; 一个训练决策（3 个物理步 + 一次 Q 更新 + 一次观测）实测约 1.5k 条指令，
;; 故 ~200 决策就把一帧的时间片吃满。取 150 留出渲染与输入的余量，
;; 这样每拍（30 拍/s）推进 4500 个决策，1000 局（≈3~4 万决策）十秒内完成。

;; ---- 布局 ---------------------------------------------------------------
;; 设计基准 320x240（中号 12px / 行高 15 / 墨高 11）：
;;   顶栏（HUD）高 = round(1.6×中号行高)，全宽，含左「分数/最佳」与右模式状态，
;;     右上角「退出」按钮由 exit.scm 在同一栏内垂直居中；
;;   底栏（地面 + 5 个按钮）同高、贴屏底；按钮均分整宽，按钮矩形与标签均在栏内垂直居中；
;;   飞行区 = 顶栏下沿 ~ 底栏上沿：把核心 320×208 的逻辑场地按 SX/SY 映射进去
;;     （物理/碰撞/Q 表/模型完全沿用内核坐标，不改 RL 语义）。
(define DW 320)
(define DH 240)
(define D_PLAY_H 208)
(define SW 320)              ; 屏宽（layout_init 现测）
(define SH 240)              ; 屏高
(define K 1.0)               ; min(SW/320, SH/240)：厚度量（边距/线宽）比例
(define PMW 12)              ; 宿主语义中号字号（诊断用）
(define PM 12)               ; 有效中号字号（极端字号下逐 px 收小）
(define LH 15)               ; 中号行高（现问宿主）
(define IH 11)               ; 中号墨高（「中」基线上高+下深）
(define TOP_H 24)            ; 顶栏高 = max(round(1.6×LH), 墨高+2u(2), 退出按钮高)
(define BOT_H 24)            ; 底栏高（与顶栏等高）
(define BOT_Y 216)           ; 底栏上沿 / 地面线（屏幕 px）
(define GROUND_Y 216)        ; 同上（输入判定用）
(define PLAY_H 192)          ; 飞行区高度 = BOT_Y - TOP_H
(define SX 1.0)              ; 逻辑场地 x → 屏幕 x
(define SY 0.923)            ; 逻辑场地 y → 屏幕 y
(define GB 0.962)            ; 小鸟等圆形图元的统一半径比例（SX/SY 均值）
(define TOP_TY 6)            ; 顶栏文字墨迹顶
(define BTN_Y 220)           ; 底栏按钮矩形上沿
(define BTN_H 16)            ; 底栏按钮矩形高
(define BTN_TY 222)          ; 底栏按钮文字墨迹顶
(define BTN_CW 64.0)         ; 底栏单格宽（SW/5）
(define HUD_X 6)             ; 顶栏文字左缘
(define EXL 270)             ; 右上角「退出」按钮左缘
(define HUD_R 266)           ; 顶栏内容右缘（退出按钮左缘 - u(4)）

;; ---- 模式 ---------------------------------------------------------------

(define MODE_MANUAL 0)
(define MODE_AI 1)
(define MODE_TRAIN 2)
(define mode MODE_MANUAL)

;; ---- 运行状态 -----------------------------------------------------------

(define now_ms 0)
(define last_ms 0)
(define acc_ms 0)          ; 手动/AI 模式的物理步时间累加器
(define dead_at 0)         ; 本局死亡时刻（0 = 未死）
(define press_x 0)
(define press_y 0)
(define arm_btn -1)        ; 按下时命中的按钮号（-1 = 无）
(define toast "")          ; 一行提示（"已保存"之类），显示 1.2s
(define toast_at 0)
(define best_play 0)       ; 手动/AI 模式的历史最高分
(define last_save_ep 0)    ; 上次存盘时的训练局数
(define saved_best -1)     ; 上次存盘时的最佳分
(define loaded_ok 0)       ; 启动时是否读到了模型
(define timer_id 0)

;; 绘制用临时量
(define d_i 0) (define d_x 0) (define d_y 0) (define d_w 0) (define d_h 0)
(define d_g 0.0) (define d_t 0.0)
(define hud_s "")
(define hud_stat "")
(define hud_r 235) (define hud_g 240) (define hud_b 250)
(define hud_sx 0)
(define btn_s "")
(define btn_tw 0)
;; 管道绘制临时量
(define q_x0 0) (define q_x1 0) (define q_g0 0) (define q_g1 0)
(define q_edge 0) (define q_off 0) (define q_h 0)

(define MODEL_PATH "data/flappy_q.txt")

;; ============================================================================
;; 小工具
;; ============================================================================

(define max2 (lambda (a b) (if (> a b) a b)))
(define min2 (lambda (a b) (if (< a b) a b)))
(define rnd (lambda (x) (Math.round x)))

;; 设计 px → 屏幕 px（厚度/边距/线宽；0 仍为 0，其余下限 1）
(define u (lambda (n) (if (<= n 0) 0 (max2 (rnd (* n K)) 1))))

;; 文本像素宽度：交给宿主按当前字号实测（不按 12px 等宽字模估算）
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

;; 逻辑场地坐标（320×208）→ 屏幕 px
(define gx (lambda (x) (Math.round (* x SX))))
(define gy (lambda (y) (+ TOP_H (Math.round (* y SY)))))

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

;; 带 1px 黑色阴影的文字（压在天空/管道上也看得清）
(define text_sh
  (lambda (s x y r g b)
    {
      (Gfx.draw_text_px PM s (+ x 1) (+ y 1) 0 0 0)
      (Gfx.draw_text_px PM s x y r g b)
    }))

;; 居中对齐画文字（cx = 水平中心，y = 墨迹顶）
(define text_c
  (lambda (s cx y r g b)
    (Gfx.draw_text_px PM s (- cx (Math.floor (/ (tw s) 2))) y r g b)))

;; 三位定点格式（wasm32 的 %g 会打出 0.135000005 之类，见 am_native_Time.h 的精度说明）
;; 只用于把 ε 显示成 "0.35" 这种两位小数：整数化后自己拼。
(define fmt2
  (lambda (v)
    {
      (define k (Math.round (* v 100)))
      (define a (Math.floor (/ k 100)))
      (define b (- k (* a 100)))
      (String.concat (String.atom_to_string a)
                     (String.concat "."
                                    (if (< b 10)
                                        (String.concat "0" (String.atom_to_string b))
                                        (String.atom_to_string b))))
    }))

;; 点是否在矩形内
(define in_rect
  (lambda (x y rx ry rw rh)
    (if (and (>= x rx) (< x (+ rx rw))) (if (and (>= y ry) (< y (+ ry rh))) 1 0) 0)))

;; ============================================================================
;; 绘制
;; ============================================================================

;; ============================================================================
;; 版面现算（启动一次；从后台/设置页返回时经 (EX.on_resume) 再算一次）
;; 一切屏幕 px 几何都在这里定下来，draw_* / 输入命中只读这些模块级变量。
;; ============================================================================

(define layout_init
  (lambda ()
    {
      (define kx 0.0)
      (define ky 0.0)
      (define done 0)
      (define inner 0)
      (define maxlbl 0)
      (define playh 0)
      ;; ---- ① 画布尺寸 / 比例 K / 宿主语义字号 ----
      (set! SW (max2 (rnd (Gfx.width)) 1))
      (set! SH (max2 (rnd (Gfx.height)) 1))
      (set! kx (/ (* 1.0 SW) (* 1.0 DW)))
      (set! ky (/ (* 1.0 SH) (* 1.0 DH)))
      (set! K (max2 (min2 kx ky) 0.01))
      (set! PMW (max2 (min2 (rnd (Gfx.font_role_px 1)) 48) 8))
      (set! PM PMW)
      ;; 先让 exit.scm 用**当前字号**重算按钮几何（拿到 btn_h），再定栏高
      (EX.set_bar_h 0)

      ;; ---- ② 顶/底栏高 = max(round(1.6×中号行高), 墨高+2u(2), 退出按钮高) ----
      ;; 极端「字号远大于屏」时逐 px 收小有效字号（下限 8px），保证底栏按钮标签
      ;; 放得下、飞行区仍占屏高 ≥35%；正常五档预设字号一次都不收缩。
      (set! done 0)
      (while (== done 0)
        {
          (metrics)
          (set! TOP_H (max2 (rnd (* 1.6 LH))
                            (max2 (+ IH (* 2 (u 2))) (rnd EX.btn_h))))
          (set! BOT_H TOP_H)
          (set! BTN_CW (/ (* 1.0 SW) 5.0))
          (set! inner (- BTN_CW (+ (u 1) (u 2))))
          (set! maxlbl (max2 (tw "手动")
                        (max2 (tw "AI")
                         (max2 (tw "训练")
                          (max2 (tw "存盘") (tw "清零"))))))
          (set! playh (- SH (* 2 TOP_H)))
          (if (and (> PM 8)
                   (or (> (+ maxlbl (* 2 (u 2))) inner)
                       (< playh (* SH 0.35))))
              (set! PM (- PM 1))
              (set! done 1))
        })

      ;; ---- ③ 两条栏 / 飞行区 / 场地映射 ----
      (set! BOT_Y (- SH BOT_H))
      (set! GROUND_Y BOT_Y)
      (set! PLAY_H (max2 1 (- BOT_Y TOP_H)))
      (set! SX (/ (* 1.0 SW) (* 1.0 DW)))
      (set! SY (/ (* 1.0 PLAY_H) (* 1.0 D_PLAY_H)))
      (set! GB (/ (+ SX SY) 2.0))
      (if (< GB 0.01) (set! GB 0.01) #f)
      (EX.set_bar_h TOP_H)

      ;; ---- ④ 顶栏文字 / 底栏按钮几何 ----
      (set! HUD_X (u 6))
      (set! TOP_TY (vcen 0 TOP_H))
      (set! EXL (rnd (EX.bx)))
      (set! HUD_R (- EXL (u 4)))
      (set! BTN_Y (+ BOT_Y (u 4)))
      (set! BTN_H (- BOT_H (* 2 (u 4))))
      (if (< BTN_H 1) (set! BTN_H 1) #f)
      (set! BTN_TY (vcen BTN_Y BTN_H))

      (layout_log)
      #t }))

;; 版面诊断行（e2e 探针据此断言，不必自己重算公式）
(define layout_log
  (lambda ()
    {
      (display "[flappy] layout=")
      (display SW) (display "x") (display SH)
      (display " k=") (display (Math.to_fixed K 3))
      (display " pm=") (display PM)
      (display " pmw=") (display PMW)
      (display " lh=") (display LH)
      (display " ih=") (display IH)
      (display " top=") (display TOP_H)
      (display " bot=") (display BOT_H)
      (display " boty=") (display BOT_Y)
      (display " ex=") (display (rnd EX.btn_w)) (display ",") (display (rnd EX.btn_h))
      (display " exl=") (display EXL)
      (display " hud=") (display HUD_X) (display ",") (display HUD_R)
      (display " play=") (display TOP_H) (display ",") (display BOT_Y) (display ",") (display PLAY_H)
      (display " sx=") (display (Math.to_fixed SX 3))
      (display " sy=") (display (Math.to_fixed SY 3))
      (display " btn=") (display BTN_Y) (display ",") (display BTN_H) (display ",")
                       (display (Math.to_fixed BTN_CW 2))
      (display " tty=") (display TOP_TY)
      (display " bty=") (display BTN_TY)
      (newline)
      #t }))

;; 从后台/设置页返回（可能改过字号）→ 重算版面并重绘
(define relayout
  (lambda ()
    {
      (layout_init)
      (render)
    }))

;; 一根管道（上下两段 + 管口）。核心坐标（320×208 场地）经 SX/SY 映射到
;; 「顶栏下沿 ~ 底栏上沿」的飞行区；x 可能为负（正在移出屏幕）→ 先裁剪再画，
;; 因为 Gfx 的坐标是 uint32，负值会被当成天文数字（见 svm 的同一处踩坑记录）。
(define draw_pipe
  (lambda (pxx pgg)
    {
      (set! q_g0 (gy (- pgg FL.GAP_HH)))    ; 缝隙上沿（屏幕 y）
      (set! q_g1 (gy (+ pgg FL.GAP_HH)))    ; 缝隙下沿（屏幕 y）
      (set! q_x0 (gx pxx))
      (set! q_x1 (gx (+ pxx FL.PIPE_W)))
      (set! d_x (max2 q_x0 0))
      (set! d_w (- (min2 q_x1 SW) d_x))
      (set! q_edge (max2 1 (rnd (* 6.0 SX))))
      ;; 上段：从飞行区顶到缝隙上沿
      (if (> d_w 0)
          (if (> (- q_g0 TOP_H) 0)
              {
                (Gfx.fill_rect d_x TOP_H d_w (- q_g0 TOP_H) 62 150 62)
                (Gfx.fill_rect d_x TOP_H (min2 q_edge d_w) (- q_g0 TOP_H) 46 122 48)
                (set! q_h (- d_w q_edge))
                (if (> q_h 0)
                    (Gfx.fill_rect (+ d_x q_h) TOP_H q_edge (- q_g0 TOP_H) 88 176 88)
                    #f)
              }
              #f)
          #f)
      ;; 下段：从缝隙下沿到地面线
      (if (> d_w 0)
          (if (> (- BOT_Y q_g1) 0)
              {
                (Gfx.fill_rect d_x q_g1 d_w (- BOT_Y q_g1) 62 150 62)
                (Gfx.fill_rect d_x q_g1 (min2 q_edge d_w) (- BOT_Y q_g1) 46 122 48)
                (set! q_h (- d_w q_edge))
                (if (> q_h 0)
                    (Gfx.fill_rect (+ d_x q_h) q_g1 q_edge (- BOT_Y q_g1) 88 176 88)
                    #f)
              }
              #f)
          #f)
      ;; 管口（略宽一点，视觉上像"管子的沿"）：宽 PIPE_W+4、高 10（逻辑场地 px）
      (set! q_x0 (gx (- pxx 2.0)))
      (set! q_x1 (gx (+ pxx (+ FL.PIPE_W 2.0))))
      (set! d_x (max2 q_x0 0))
      (set! d_w (- (min2 q_x1 SW) d_x))
      (set! q_off (max2 1 (rnd (* 10.0 SY))))
      (if (> d_w 0)
          {
            (set! q_h (- q_g0 q_off))
            (if (< q_h TOP_H) (set! q_h TOP_H) #f)
            (set! q_h (- q_g0 q_h))
            (if (> q_h 0) (Gfx.fill_rect d_x (- q_g0 q_h) d_w q_h 88 176 88) #f)
            (set! q_h (min2 (+ q_g1 q_off) BOT_Y))
            (set! q_h (- q_h q_g1))
            (if (> q_h 0) (Gfx.fill_rect d_x q_g1 d_w q_h 88 176 88) #f)
          }
          #f)
    }))

;; 小鸟（程序化绘制：身体 + 翅膀 + 眼 + 喙），逻辑坐标经 SX/SY 映射
(define draw_bird
  (lambda ()
    {
      (set! d_t FL.bird_y)
      (set! d_x (gx FL.BIRD_X))
      (Gfx.fill_circle d_x (gy (+ d_t 1.0)) (max2 1 (rnd (* 9.0 GB))) 214 168 34)
      (Gfx.fill_circle (gx (- FL.BIRD_X 3.0)) (gy (+ d_t 3.0))
                       (max2 1 (rnd (* 4.0 GB))) 250 214 96)
      (Gfx.fill_circle (gx (+ FL.BIRD_X 4.0)) (gy (- d_t 3.0))
                       (max2 1 (rnd (* 3.0 GB))) 255 255 255)
      (Gfx.fill_circle (gx (+ FL.BIRD_X 5.0)) (gy (- d_t 3.0))
                       (max2 1 (rnd (* 2.0 GB))) 24 26 34)
      (Gfx.fill_rect (gx (+ FL.BIRD_X 7.0)) (gy (+ d_t 1.0))
                     (max2 1 (rnd (* 7.0 SX)))
                     (max2 1 (rnd (* 4.0 SY)))
                     240 132 40)
    }))

(define draw_ground
  (lambda ()
    {
      (Gfx.fill_rect 0 GROUND_Y SW BOT_H 96 158 72)
      (Gfx.fill_rect 0 GROUND_Y SW (min2 BOT_H (u 3)) 132 196 104)
    }))

;; 顶栏（全宽 HUD）：左侧「分数/最佳」、右侧模式状态，均按墨迹盒在栏内垂直居中；
;; 右上角「退出」按钮由 exit.scm 经 (EX.set_bar_h TOP_H) 在同一条栏中线居中。
(define draw_hud
  (lambda ()
    {
      (Gfx.fill_rect 0 0 SW TOP_H 16 20 30)
      (set! d_h (max2 1 (rnd K)))
      (if (< d_h TOP_H)
          (Gfx.fill_rect 0 (- TOP_H d_h) SW d_h 44 52 70)
          #f)
      ;; 左：分数 / 最佳
      (set! hud_s (String.concat "分数 " (String.atom_to_string FL.score)))
      (set! hud_s (String.concat hud_s " 最佳 "))
      (set! hud_s (String.concat hud_s
                   (String.atom_to_string (if (> Q.best best_play) Q.best best_play))))
      (set! d_w (- HUD_R HUD_X))
      (if (< d_w 0) (set! d_w 0) #f)
      (set! hud_s (clip_px hud_s (Math.floor (* d_w 0.55))))
      (Gfx.draw_text_px PM hud_s HUD_X TOP_TY 235 240 250)
      ;; 右：当前模式 / 训练进度
      (if (== mode MODE_TRAIN)
          {
            (set! hud_stat "训练 局")
            (set! hud_stat (String.concat hud_stat (String.atom_to_string Q.episodes)))
            (set! hud_stat (String.concat hud_stat " ε"))
            (set! hud_stat (String.concat hud_stat (fmt2 Q.eps)))
            (set! hud_r 150)
            (set! hud_g 230)
            (set! hud_b 170)
          }
          (if (== mode MODE_AI)
              (if (> Q.episodes 0)
                  {
                    (set! hud_stat "AI 自动飞行")
                    (set! hud_r 140)
                    (set! hud_g 200)
                    (set! hud_b 255)
                  }
                  {
                    (set! hud_stat "AI：还没训练")
                    (set! hud_r 250)
                    (set! hud_g 190)
                    (set! hud_b 120)
                  })
              (if (> Q.episodes 0)
                  {
                    (set! hud_stat "手动：点屏幕扇翅")
                    (set! hud_r 200)
                    (set! hud_g 200)
                    (set! hud_b 210)
                  }
                  {
                    (set! hud_stat "未训练：先按「训练」")
                    (set! hud_r 250)
                    (set! hud_g 190)
                    (set! hud_b 120)
                  })))
      (set! d_w (- (- HUD_R HUD_X) (+ (tw hud_s) (u 8))))
      (if (> d_w 0)
          {
            (set! hud_stat (clip_px hud_stat d_w))
            (if (> (String.length hud_stat) 0)
                {
                  (set! hud_sx (- HUD_R (tw hud_stat)))
                  (Gfx.draw_text_px PM hud_stat hud_sx TOP_TY hud_r hud_g hud_b)
                }
                #f)
          }
          #f)
    }))

;; 底部 5 个按钮：手动 / AI / 训练 / 存盘 / 清零
(define btn_label
  (lambda (i)
    (if (== i 0) "手动"
        (if (== i 1) "AI"
            (if (== i 2) "训练"
                (if (== i 3) "存盘" "清零"))))))

(define btn_active
  (lambda (i)
    (if (== i 0) (== mode MODE_MANUAL)
        (if (== i 1) (== mode MODE_AI)
            (if (== i 2) (== mode MODE_TRAIN) #f)))))

(define draw_buttons
  (lambda ()
    {
      (set! d_i 0)
      (while (< d_i 5)
        {
          (set! d_x (Math.floor (* d_i BTN_CW)))
          (set! d_w (- (Math.floor (* (+ d_i 1) BTN_CW)) d_x))
          (set! d_x (+ d_x (u 1)))
          (set! d_w (- d_w (+ (u 1) (u 2))))
          (if (< d_w 1) (set! d_w 1) #f)
          (if (btn_active d_i)
              {
                (Gfx.fill_rect d_x BTN_Y d_w BTN_H 34 118 78)
                (Gfx.draw_rect d_x BTN_Y d_w BTN_H 96 210 150)
              }
              {
                (Gfx.fill_rect d_x BTN_Y d_w BTN_H 52 56 68)
                (Gfx.draw_rect d_x BTN_Y d_w BTN_H 24 26 34)
              })
          (set! btn_s (clip_px (btn_label d_i) (- d_w (* 2 (u 1)))))
          (set! btn_tw (tw btn_s))
          (Gfx.draw_text_px PM btn_s
            (+ d_x (max2 0 (Math.floor (/ (- d_w btn_tw) 2.0))))
            BTN_TY 232 236 244)
          (set! d_i (+ d_i 1))
        })
    }))

(define render
  (lambda ()
    {
      ;; 天空：四条横向色带（映射到飞行区；比逐像素渐变便宜得多）
      (set! d_y (gy 60.0))
      (if (> (- d_y TOP_H) 0)
          (Gfx.fill_rect 0 TOP_H SW (- d_y TOP_H) 92 164 226)
          #f)
      (set! d_g (gy 115.0))
      (if (> (- d_g d_y) 0)
          (Gfx.fill_rect 0 d_y SW (- d_g d_y) 116 186 236)
          #f)
      (set! d_t (gy 165.0))
      (if (> (- d_t d_g) 0)
          (Gfx.fill_rect 0 d_g SW (- d_t d_g) 148 206 244)
          #f)
      (if (> (- BOT_Y d_t) 0)
          (Gfx.fill_rect 0 d_t SW (- BOT_Y d_t) 176 222 248)
          #f)
      ;; 云（三团，装饰；位置随时间缓慢右移，视觉上不那么死板）
      (set! d_x (- 300 (Math.floor (* 20 (mod (/ now_ms 40) 12)))))
      (Gfx.fill_circle (gx d_x) (gy 40.0)
                       (max2 1 (rnd (* 12.0 GB))) 236 244 252)
      (Gfx.fill_circle (gx (+ d_x 14.0)) (gy 40.0)
                       (max2 1 (rnd (* 9.0 GB))) 236 244 252)
      (Gfx.fill_circle (gx (- d_x 30.0)) (gy 74.0)
                       (max2 1 (rnd (* 10.0 GB))) 236 244 252)
      ;; 管道 + 鸟
      (draw_pipe FL.px0 FL.pg0)
      (draw_pipe FL.px1 FL.pg1)
      (draw_pipe FL.px2 FL.pg2)
      (draw_bird)
      (draw_ground)
      (draw_buttons)
      (draw_hud)
      ;; 提示条（存盘反馈等，显示在顶栏下方居中）
      (if (> (String.length toast) 0)
          (if (< (- now_ms toast_at) 1200)
              {
                (set! d_x (max2 HUD_X (Math.floor (/ (- SW (tw toast)) 2.0))))
                (text_sh toast d_x (+ TOP_H (u 4)) 250 230 140)
              }
              (set! toast ""))
          #f)
      (EX.draw_button)
      (Gfx.refresh)
    }))

;; ============================================================================
;; 模型读写
;; ============================================================================

(define save_model
  (lambda ()
    {
      (define txt (Q.serialize))
      (if (Fs.write MODEL_PATH txt)
          {
            (set! saved_best Q.best)
            (set! toast "已保存")
            (set! toast_at now_ms)
            (display "[flappy] saved bytes=") (display (String.length txt))
            (display " ep=") (display Q.episodes)
            (display " best=") (display Q.best)
            (newline)
          }
          {
            (set! toast "保存失败")
            (set! toast_at now_ms)
          })
    }))

(define load_model
  (lambda ()
    {
      (set! loaded_ok (Q.load_text (Fs.read MODEL_PATH)))
      (display "[flappy] loaded ok=") (display loaded_ok)
      (display " ep=") (display Q.episodes)
      (display " best=") (display Q.best)
      (newline)
    }))

;; ============================================================================
;; 模式切换
;; ============================================================================

(define start_round
  (lambda ()
    {
      (FL.reset)
      (Q.reset_play)
      (set! dead_at 0)
      (set! acc_ms 0)
    }))

(define set_mode
  (lambda (m)
    {
      ;; 离开训练态：把最佳快照定为游玩策略，并落盘
      (if (and (== mode MODE_TRAIN) (not (== m MODE_TRAIN)))
          {
            (Q.use_best)
            (save_model)
          }
          #f)
      (set! mode m)
      (start_round)
      (display "[flappy] mode=") (display mode)
      (display " ep=") (display Q.episodes)
      (display " best=") (display Q.best)
      (newline)
    }))

;; ============================================================================
;; 一局结束（手动 / AI）
;; ============================================================================

(define on_play_dead
  (lambda ()
    {
      (if (> FL.score best_play) (set! best_play FL.score) #f)
      (set! dead_at now_ms)
      (display "[flappy] score=") (display FL.score)
      (display " best=") (display best_play)
      (display " mode=") (display mode)
      (newline)
    }))

;; 推进一个物理步（手动 / AI 共用）
(define play_step_once
  (lambda ()
    {
      (if (== mode MODE_AI)
          (Q.play_step)
          (FL.step))
      (if (== FL.dead 1)
          (if (== dead_at 0) (on_play_dead) #f)
          #f)
    }))

;; ============================================================================
;; 训练：一拍跑 TRAIN_PER_TICK 个决策
;; ============================================================================

(define train_tick
  (lambda ()
    {
      (define n 0)
      (while (< n TRAIN_PER_TICK)
        {
          (if (== FL.dead 1)
              {
                ;; 一局结束：内核里已经由 Q.train_step 结算（episodes/best/ε），
                ;; 这里只负责开新局（训练态用随机开局高度，见 flappy_core.scm）
                (FL.reset)
                (FL.randomize_start)
                (Q.reset_play)
                ;; 有进步 + 到节流间隔 → 存盘
                (if (>= (- Q.episodes last_save_ep) SAVE_EVERY_EP)
                    {
                      (set! last_save_ep Q.episodes)
                      (if (> Q.best saved_best) (save_model) #f)
                    }
                    #f)
                (if (== (mod Q.episodes 50) 0)
                    {
                      (display "[flappy] ep=") (display Q.episodes)
                      (display " best=") (display Q.best)
                      (display " eps=") (display (fmt2 Q.eps))
                      (display " steps=") (display Q.env_steps)
                      (newline)
                    }
                    #f)
              }
              #f)
          (Q.train_step)
          (set! n (+ n 1))
        })
    }))

;; ============================================================================
;; 输入
;; ============================================================================

;; 按钮动作
(define do_button
  (lambda (i)
    {
      (if (== i 0) (set_mode MODE_MANUAL) #f)
      (if (== i 1) (set_mode MODE_AI) #f)
      (if (== i 2)
          (if (== mode MODE_TRAIN)
              (set_mode MODE_AI)          ; 再点一次 = 停止训练、看它飞
              (set_mode MODE_TRAIN))
          #f)
      (if (== i 3) (save_model) #f)
      (if (== i 4)
          (if (Ui.confirm "清零学习成果？" "将删除已保存的模型并从头学起")
              {
                (Q.reset_model)
                (Q.reset_play)
                (set! best_play 0)
                (set! saved_best -1)
                (set! last_save_ep 0)
                (Fs.remove MODEL_PATH)
                (start_round)
                (display "[flappy] cleared") (newline)
              }
              #f)
          #f)
    }))

;; 命中哪个按钮（-1 = 不在按钮条内）；按钮均分整宽，纵向只在按钮矩形内有效
(define hit_button
  (lambda (x y)
    (if (< y BTN_Y) -1
        (if (>= y (+ BTN_Y BTN_H))
            -1
            (if (< x 0) -1
                (if (>= x SW)
                    -1
                    (min2 4 (Math.floor (/ x BTN_CW)))))))))

(define handle_input
  (lambda ()
    {
      ;; ---- 触屏：按下沿武装、松开沿结算（可滑出取消，同项目各 App 的范式）----
      (if (Touch.take_press)
          {
            (set! press_x (Touch.x))
            (set! press_y (Touch.y))
            (set! arm_btn (hit_button press_x press_y))
            ;; 飞行区的按下沿：手动模式立即扇翅（即时反馈；顶栏/底栏不触发）
            (if (== arm_btn -1)
                (if (== mode MODE_MANUAL)
                    (if (>= press_y TOP_H)
                        (if (< press_y GROUND_Y) (FL.flap) #f)
                        #f)
                    #f)
                #f)
          }
          #f)
      (if (Touch.take_release)
          {
            (if (>= arm_btn 0)
                (if (== (hit_button (Touch.x) (Touch.y)) arm_btn)
                    (do_button arm_btn)
                    #f)
                #f)
            (set! arm_btn -1)
          }
          #f)
      ;; ---- 键盘：空格 / ↑ / W / Enter 扇翅（桌面与掌机都能玩）----
      (set! d_i (Key.take_press))
      (while (> d_i 0)
        {
          (if (or (== d_i 32) (or (== d_i 1) (or (== d_i 119) (== d_i 87))))
              (if (== mode MODE_MANUAL) (FL.flap) #f)
              #f)
          (set! d_i (Key.take_press))
        })
    }))

;; ============================================================================
;; 主循环
;; ============================================================================

(define tick
  (lambda ()
    {
      (EX.check)                     ; 硬 A/ESC / 右上角退出按钮（可能阻塞）
      (set! now_ms (System.timestamp))
      (handle_input)
      (if (== mode MODE_TRAIN)
          (train_tick)
          {
            ;; 物理步按**实测流逝时间**推进（定时器周期会有抖动，不能按拍计步）
            (set! acc_ms (+ acc_ms (- now_ms last_ms)))
            (if (> acc_ms 200) (set! acc_ms 200) #f)     ; 卡顿兜底
            (set! d_i 0)
            (while (and (>= acc_ms PHYS_MS) (< d_i PLAY_MAX_STEPS))
              {
                (set! acc_ms (- acc_ms PHYS_MS))
                (if (== dead_at 0) (play_step_once) #f)
                (set! d_i (+ d_i 1))
              })
            ;; 撞死后停留一会儿再开新局
            (if (> dead_at 0)
                (if (>= (- now_ms dead_at) DEAD_HOLD_MS) (start_round) #f)
                #f)
          })
      (set! last_ms now_ms)
      (render)
    }))

;; ============================================================================
;; 启动
;; ============================================================================

;; ---- 退出：确认后先落盘，再销毁（见 app/lib/exit.scm）----
;; 先安装退出模块：scale_geom 会用当前字号算好 EX.btn_h，layout_init 才能把
;; 顶栏高抬到至少装得下它，并让按钮在栏内垂直居中。
(EX.install_with render)
(EX.on_resume relayout)
(EX.on_exit save_model)

(layout_init)
(load_model)
(FL.reset)
(Q.reset_play)
(set! last_ms (System.timestamp))
(set! now_ms last_ms)
(set! best_play Q.best)
(set! saved_best Q.best)
(display "[flappy] start ep=") (display Q.episodes)
(display " best=") (display Q.best) (newline)
(render)
(set! timer_id (System.set_interval TICK_MS tick))
